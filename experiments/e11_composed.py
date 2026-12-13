"""E11: the composed pipeline measured as one system. Draft and target are two vLLM engines in one process on one GPU.

Per request: the draft (e.g. Qwen2.5-Coder-1.5B) loads its whole stored context through IndexKVConnector, generates
G tokens, and scores the context pages by its own attention inside vLLM (ikv.vllm_page_scores, the same quantity as
e7_scores.py's attn_order); the fixed region plus the top pages up to the budget are then loaded for the target
(e.g. the 7B) at their original positions (e8's sparse mode). Nothing is precomputed: the page order of every
request comes from this process.

Passes: `latency` sends one request at a time (end-to-end TTFT = target's first token minus the moment the request
reached the draft); `burst` submits every request to the draft at once and steps the two engines in turn, handing
each finished draft request to the target at once (throughput, and TTFT from the common arrival time).
Checks per request: the hook scored every layer at every step (else the run stops), the page set overlaps the one
from the HF draft scores (--hf-scores, e7 output for the same draft and G), exact match of the first code line.

VLLM_ENABLE_V1_MULTIPROCESSING=0 VLLM_USE_V2_MODEL_RUNNER=0 VLLM_USE_FLASHINFER_SAMPLER=0 IKV_YARN=4 \
    .venv-vllm/bin/python experiments/e11_composed.py --target Qwen/Qwen2.5-Coder-7B-Instruct \
    --draft Qwen/Qwen2.5-Coder-1.5B-Instruct --target-stores R/lca7b/kv --draft-stores R/lca15b/kv --data data/lca \
    --subset inproject --hf-scores R/lca15b_g8/draft_scores.jsonl --gen 8 --budget 0.1 --n 24 --kv-gb 4.1 --run R/e11
"""
import argparse
import difflib
import json
import os
import random
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def first_code_line(ans):
    for line in ans.splitlines():
        if line.strip() and not line.strip().startswith("```"):
            return line
    return ""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", required=True)
    ap.add_argument("--draft", required=True)
    ap.add_argument("--target-stores", required=True)
    ap.add_argument("--draft-stores", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--subset", default="")
    ap.add_argument("--hf-scores", required=True, help="e7 draft scores: the request set (as e8) and the page-set check")
    ap.add_argument("--gen", type=int, default=8, help="draft tokens the page scores come from (as e7 --max-new)")
    ap.add_argument("--budget", type=float, default=0.1)
    ap.add_argument("--n", type=int, default=24)
    ap.add_argument("--per-doc", type=int, default=2)
    ap.add_argument("--max-new", type=int, default=48)
    ap.add_argument("--max-doc-tokens", type=int, default=48000)
    ap.add_argument("--max-q-tokens", type=int, default=8192)
    ap.add_argument("--kv-gb", type=float, default=4.1, help="target's GPU KV pool (GiB); 0 = the smallest that holds its "
                    "longest request")
    ap.add_argument("--draft-kv-gb", type=float, default=4.1, help="draft's GPU KV pool (GiB); 0 = the smallest that holds its "
                    "longest request (one whole context + question)")
    ap.add_argument("--burst-reps", type=int, default=1)
    ap.add_argument("--dry", action="store_true", help="print the requests' longest prompts and the pools they need, then stop")
    ap.add_argument("--draft-mem", type=float, default=0.30, help="gpu_memory_utilization the draft engine asks for")
    ap.add_argument("--target-mem", type=float, default=0.55)
    ap.add_argument("--passes", default="latency,burst", help="validate (draft prefill only, all requests batched: hook "
                    "scores vs e7's attnq_order), latency, burst; or orders (draft only: page orders after each number of "
                    "generated tokens in --orders-gens, one e7-style file per number, then stop)")
    ap.add_argument("--draft-fp8", action="store_true", help="with --pin-stores (or in the orders pass): the draft's stores "
                    "are pinned as fp8 transfer copies (per-channel scales; converted back to bf16 on the GPU)")
    ap.add_argument("--split", action="store_true", help="run the draft engine in its own process (draft_worker): the two "
                    "engines then step concurrently instead of in turn in one thread; page orders come back over a pipe")
    ap.add_argument("--cosched", action="store_true", help="burst: skip an engine's step while it only waits for async loads")
    ap.add_argument("--orders-gens", default="0,1,2,4,8", help="orders pass: generated-token counts to write orders for")
    ap.add_argument("--pin-stores", action="store_true", help="hold every store this run reads in page-locked host memory "
                    "(ikv.vllm_connector.pin_store) before the passes; loads then DMA contiguous page runs")
    ap.add_argument("--qids", default="", help="serve exactly these questions: a serving.jsonl / composed.jsonl whose qids "
                    "to take (the selection logic then runs over them only)")
    ap.add_argument("--run", required=True)
    a = ap.parse_args()
    assert os.environ.get("VLLM_ENABLE_V1_MULTIPROCESSING") == "0", "set VLLM_ENABLE_V1_MULTIPROCESSING=0 (hooks in-process)"
    import torch
    from ikv import vllm_page_scores as vps
    from ikv import vllm_rope_offset
    from ikv.data import Dataset, append_jsonl, read_jsonl
    from ikv.kvstore import Store, vllm_overrides
    from ikv.pages import fixed_pages, question_ids, stop_ids, template_parts
    from ikv.select import fill, variable_budget
    vllm_rope_offset.install()
    vps.install()
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams
    from vllm.config import KVTransferConfig
    from vllm.inputs import TokensPrompt
    from vllm.sampling_params import RequestOutputKind

    tok = AutoTokenizer.from_pretrained(a.target)
    dtok = AutoTokenizer.from_pretrained(a.draft)
    ds = Dataset(a.data)
    hf = {r["qid"]: r for r in read_jsonl(a.hf_scores)}
    # ---- workload: e8's selection (same seed, filters and round-robin order), so the requests match e8's runs
    keep = None
    if a.qids:
        keep = {json.loads(x)["qid"] for x in Path(a.qids).read_text().splitlines() if x.strip()}
    by_doc = {}
    for q in ds.questions(subset=a.subset or None):
        if keep is not None and q["qid"] not in keep:
            continue
        if (Path(a.target_stores) / q["doc_id"] / "meta.json").exists() and q["qid"] in hf:
            by_doc.setdefault(q["doc_id"], []).append(q)
    docs = sorted(by_doc)
    random.Random(0).shuffle(docs)
    tst, dst, picked = {}, {}, []
    for d in docs:
        st = Store(Path(a.target_stores) / d)
        if st.layout.L > a.max_doc_tokens:
            continue
        tst[d] = st
        picked += [(d, q) for q in by_doc[d][: a.per_doc]]
    rr = []
    for i in range(a.per_doc):
        rr += [x for j, x in enumerate(picked) if sum(1 for y in picked[:j] if y[0] == x[0]) == i]
    work = rr[: a.n] if "orders" not in a.passes else picked      # orders: every question (up to --per-doc per context)
    stop = sorted(stop_ids(tok))
    assert stop == sorted(stop_ids(dtok)), "draft and target must share the tokenizer"
    reqs = []
    for d, q in work:
        lay = tst[d].layout
        assert (lay.mid_text, lay.post_text) == tuple(template_parts(tok)[1:]), \
            f"{d}: the target store's question template differs from {a.target}'s (IKV_NO_THINK?)"
        qi = question_ids(tok, lay, q["question"])
        if len(qi) > a.max_q_tokens:
            continue
        if d not in dst:
            dst[d] = Store(Path(a.draft_stores) / d)
        dl = dst[d].layout
        assert dl.L == lay.L and dl.context_ids() == lay.context_ids(), f"{d}: draft and target layouts differ"
        dqi = question_ids(dtok, dl, q["question"])   # the draft's own template (= qi unless only the target is Qwen3
                                                      # in non-thinking mode, whose prompt ends with an empty think block)
        fixed = fixed_pages(lay, 512)
        bud = variable_budget(lay, a.budget)
        hf_pages, hf_chosen = fill(fixed, list(hf[q["qid"]]["attn_order"]), bud)
        reqs.append(dict(d=d, q=q, qi=qi, lay=lay, fixed=fixed, budget_pages=bud, hf_chosen=hf_chosen,
                         draft_ids=lay.context_ids() + dqi, n_sparse=len(set(fixed)) + bud))
    ps = next(iter(tst.values())).layout.page_size
    max_draft = max(len(r["draft_ids"]) for r in reqs) + a.gen + 64
    max_target = max(r["n_sparse"] * ps + len(r["qi"]) for r in reqs) + a.max_new + 64
    from transformers import AutoConfig

    def per_token(model):          # KV bytes per token (bf16)
        c = AutoConfig.from_pretrained(model)
        return c.num_hidden_layers * 2 * getattr(c, "num_key_value_heads", c.num_attention_heads) * \
            (getattr(c, "head_dim", None) or c.hidden_size // c.num_attention_heads) * 2

    def min_gb(model, max_len):    # whole blocks for one request of max_len tokens, plus one spare block
        return ((max_len + ps - 1) // ps + 1) * ps * per_token(model) / 2**30

    draft_gb = a.draft_kv_gb or min_gb(a.draft, max_draft)
    target_gb = a.kv_gb or min_gb(a.target, max_target)
    print(f"longest draft request {max_draft} tokens (min pool {min_gb(a.draft, max_draft):.3f} GiB), longest target request "
          f"{max_target} tokens (min pool {min_gb(a.target, max_target):.3f} GiB); pools used: draft {draft_gb:.3f} GiB, "
          f"target {target_gb:.3f} GiB", flush=True)
    if a.dry:
        return
    kv_cfg = KVTransferConfig(kv_connector="IndexKVConnector", kv_role="kv_both", kv_connector_module_path="ikv.vllm_connector")
    if "orders" in a.passes:
        return orders_pass(a, reqs, dst, max_draft, ps, stop)
    t0 = time.perf_counter()
    child = None
    if a.split:
        assert "validate" not in a.passes and not a.draft_fp8 and not a.cosched, "--split: latency and burst passes only"
        import multiprocessing as mp
        cfg = dict(draft=a.draft, max_draft=max_draft, draft_mem=a.draft_mem, draft_gb=draft_gb, ps=ps, gen=a.gen, stop=stop,
                   pin=a.pin_stores, reqs=[dict(draft_ids=r["draft_ids"], store=str(dst[r["d"]].path), n_pages=r["lay"].n_pages,
                                                L=r["lay"].L, fixed=sorted(r["fixed"]), qid=r["q"]["qid"]) for r in reqs])
        pipe, child_end = mp.get_context("spawn").Pipe()
        child = mp.get_context("spawn").Process(target=draft_worker, args=(child_end, cfg))   # not daemonic: inductor may fork
        child.start()
        child_end.close()                     # so a dead child shows as EOF / its sentinel, never as a silent hang
        import atexit
        from multiprocessing.connection import wait as mp_wait

        def crecv(timeout=None):
            """Next message from the draft process (None on timeout); raises if the process has exited."""
            ready = mp_wait([pipe, child.sentinel], timeout)
            if pipe in ready:
                return pipe.recv()
            if child.sentinel in ready:
                raise RuntimeError(f"draft process exited (code {child.exitcode})")
            return None

        def stop_child():                     # runs on every exit path, before multiprocessing joins its children
            if child.is_alive():
                try:
                    pipe.send(("stop",))
                except Exception:
                    pass
                child.join(30)
                if child.is_alive():
                    child.kill()
        atexit.register(stop_child)
        msg = crecv()                         # the draft allocates its memory before the target engine starts
        if msg[0] != "ready":
            raise RuntimeError(f"draft process: {msg}")
        split_pool, n_layers_d = msg[1], msg[2]
    draft = None if a.split else LLM(model=a.draft, dtype="bfloat16", block_size=ps, max_model_len=max_draft, gpu_memory_utilization=a.draft_mem,
                enable_prefix_caching=False, distributed_executor_backend="uni", disable_log_stats=False,
                hf_overrides=vllm_overrides(a.draft), kv_transfer_config=kv_cfg, seed=0,
                kv_cache_memory_bytes=int(draft_gb * 2**30),
                compilation_config={"cudagraph_mode": "PIECEWISE"})      # decode attention must run eagerly (the hook)
    target = LLM(model=a.target, dtype="bfloat16", block_size=ps, max_model_len=max_target, gpu_memory_utilization=a.target_mem,
                 enable_prefix_caching=False, distributed_executor_backend="uni", disable_log_stats=False,
                 hf_overrides=vllm_overrides(a.target), kv_transfer_config=kv_cfg, seed=0,
                 kv_cache_memory_bytes=int(target_gb * 2**30))
    load_s = time.perf_counter() - t0
    pools = {}
    for name, e in (("draft", draft), ("target", target)):
        if e is None:
            pools[name] = split_pool
            continue
        cc = e.llm_engine.vllm_config.cache_config
        pools[name] = (cc.num_gpu_blocks or 0) * cc.block_size
    n_layers = n_layers_d if a.split else draft.llm_engine.vllm_config.model_config.hf_config.num_hidden_layers
    print("split" if a.split else "one process", "async scheduling: draft",
          None if a.split else draft.llm_engine.vllm_config.scheduler_config.async_scheduling,
          "target", target.llm_engine.vllm_config.scheduler_config.async_scheduling, flush=True)
    print(f"{len(reqs)} requests over {len({r['d'] for r in reqs})} contexts; engines up in {load_s:.0f}s; KV pools "
          f"draft {pools['draft']} / target {pools['target']} tokens; GPU memory used {torch.cuda.memory_allocated() / 2**30:.1f} GiB "
          f"(allocator), {(torch.cuda.mem_get_info()[1] - torch.cuda.mem_get_info()[0]) / 2**30:.1f} GiB (device)", flush=True)
    run = Path(a.run)
    run.mkdir(parents=True, exist_ok=True)
    out = run / "composed.jsonl"
    tags = iter(range(10**9))

    def draft_params(r):
        r["tag"] = f"t{next(tags)}"
        lay = r["lay"]
        p = dict(ikv=True, store=str(dst[r["d"]].path), pages=list(range(lay.n_pages)), n_loaded=lay.L, rope_offset=0,
                 ikv_score=True, ikv_tag=r["tag"], n_ctx_pages=lay.n_pages)
        return SamplingParams(max_tokens=a.gen + 1, temperature=0.0, stop_token_ids=stop, extra_args={"kv_transfer_params": p},
                              output_kind=RequestOutputKind.FINAL_ONLY)

    def hook_order(r, od):
        """Page order from the hook's scores (e7's rule: fixed pages excluded), after checking every step was scored."""
        toks = list(od.outputs[0].token_ids)
        stopped = od.outputs[0].finish_reason == "stop"
        # forwards that sampled a token = e7's probed forwards (a sampled stop token counts; vLLM may drop it from token_ids)
        n_gen = len(toks) + (1 if stopped and (not toks or toks[-1] not in stop) else 0)
        s, steps, calls = vps.take(r["tag"], n_gen)
        # one extra step is legal only after a stop token (async scheduling ran one forward past it)
        if s is None or not (steps == n_gen or (stopped and steps == n_gen + 1)) or calls != steps * n_layers:
            raise RuntimeError(f"{r['q']['qid']}: scored {steps} steps / {calls} layer calls for {n_gen} tokens x {n_layers} layers "
                               f"(finish {od.outputs[0].finish_reason})")
        if od.metrics is not None and od.metrics.num_preemptions:
            raise RuntimeError(f"{r['q']['qid']}: draft request preempted")
        s[list(r["fixed"])] = -1
        return [int(g) for g in torch.argsort(s, descending=True) if s[g] >= 0], steps - n_gen

    def select(r, od, ho=None):
        """Hook order -> fixed + top pages, and the target's sparse request (ho: (order, extra steps) from the draft process)."""
        order, extra_steps = ho if ho is not None else hook_order(r, od)
        n_gen = len(od.outputs[0].token_ids)
        pages, chosen = fill(r["fixed"], order, r["budget_pages"])
        lay = r["lay"]
        S = len(pages) * lay.page_size
        ctx = lay.context_ids()
        ids = [t for g in pages for t in ctx[g * lay.page_size:(g + 1) * lay.page_size]] + r["qi"]
        p = dict(ikv=True, store=str(tst[r["d"]].path), pages=pages, n_loaded=S, rope_offset=lay.L - S)
        sp = SamplingParams(max_tokens=a.max_new, temperature=0.0, stop_token_ids=stop, extra_args={"kv_transfer_params": p},
                            output_kind=RequestOutputKind.FINAL_ONLY)
        hc = set(r["hf_chosen"])
        overlap = len(hc & set(chosen)) / max(1, len(hc))
        dm = od.metrics
        return ids, sp, dict(n_gen_draft=n_gen, extra_steps_dropped=extra_steps, draft_text=od.outputs[0].text[:120], pages_loaded=len(pages),
                             overlap_hf=round(overlap, 4), _dm=dm,
                             draft_ttft_s=round(dm.first_token_ts - dm.queued_ts, 4),
                             draft_decode_s_per_token=round((dm.last_token_ts - dm.first_token_ts) / max(1, n_gen - 1), 5))

    def record(pas, r, ot, t_arrive, t_draft_done, t_target_in, extra, rep=0, write=True):
        m = ot.metrics
        extra = dict(extra)
        dm = extra.pop("_dm")
        # one clock: vLLM's engine timestamps (time.monotonic() in this process; checked against the driver's clock)
        ok = (abs(dm.queued_ts - t_arrive) < 1.0 and dm.queued_ts <= dm.first_token_ts <= dm.last_token_ts <= m.queued_ts
              <= m.first_token_ts <= m.last_token_ts and t_target_in <= m.queued_ts + 1e-3)
        if not ok:
            raise RuntimeError(f"{r['q']['qid']}: timestamps out of order (clock mismatch?)")
        # a preempted target request has its pages reloaded by the connector on resume (counted in target_preemptions);
        # a preempted draft request stops the run in hook_order (its recompute would add steps the probe never sees)
        text = ot.outputs[0].text
        pred, gold = first_code_line(text).strip(), r["q"]["answers"][0].strip()
        n_gen = len(ot.outputs[0].token_ids)
        row = dict(pass_=pas, qid=r["q"]["qid"], doc_id=r["d"], budget=a.budget, gen=a.gen, draft=a.draft, target=a.target,
                   draft_prompt_tokens=len(r["draft_ids"]), target_prompt_tokens=len(ot.prompt_token_ids), n_gen=n_gen,
                   em=float(pred == gold), es=round(difflib.SequenceMatcher(None, pred, gold).ratio(), 4), answer=text[:300],
                   draft_s=round(t_draft_done - t_arrive, 4), select_s=round(t_target_in - t_draft_done, 4),
                   target_ttft_s=round(m.first_token_ts - m.queued_ts, 4), ttft_s=round(m.first_token_ts - dm.queued_ts, 4),
                   decode_s_per_token=round((m.last_token_ts - m.first_token_ts) / max(1, n_gen - 1), 5),
                   e2e_s=round(m.last_token_ts - dm.queued_ts, 4), kv_pool_draft=pools["draft"], kv_pool_target=pools["target"], rep=rep,
                   target_preemptions=int(m.num_preemptions),
                   **extra)
        if write:
            append_jsonl(out, row)
        return row

    if a.pin_stores:
        from ikv.vllm_connector import pin_store
        tp = time.perf_counter()
        used = {r["d"] for r in reqs}                  # only the stores this run's requests read
        nb = sum(pin_store(str(tst[d].path)) for d in used)
        if not a.split:                                # the draft process pins the draft's stores itself
            nb += sum(pin_store(str(dst[d].path), fp8=a.draft_fp8) for d in used)
        print(f"[composed] pinned {nb / 2**30:.1f} GiB of stores in {time.perf_counter() - tp:.1f} s", flush=True)
    # warm-up of both engines (CUDA graphs, allocator), not recorded
    from types import SimpleNamespace

    def from_child(msg):
        """('done', k, payload, t_draft_done) -> (k, a stand-in for the draft's RequestOutput, (order, extra steps), td)."""
        if msg[0] != "done":
            raise RuntimeError(f"draft process: {msg}")
        _, k, d, td = msg
        od = SimpleNamespace(outputs=[SimpleNamespace(token_ids=d["token_ids"], text=d["text"], finish_reason=d["finish"])],
                             metrics=SimpleNamespace(**d["metrics"]))
        return k, od, (d["order"], d["extra_steps"]), td

    def draft_one(k):
        """Latency pass: the draft for request k, here or in the draft process; returns (od, hook order or None, td)."""
        r = reqs[k]
        if a.split:
            pipe.send(("one", k))
            _, od, ho, td = from_child(crecv())
            return od, ho, td
        od = draft.generate([TokensPrompt(prompt_token_ids=r["draft_ids"])], draft_params(r), use_tqdm=False)[0]
        return od, None, time.monotonic()

    r = reqs[0]
    od, ho, _ = draft_one(0)
    ids, sp, _ = select(r, od, ho)
    target.generate([TokensPrompt(prompt_token_ids=ids)], sp, use_tqdm=False)
    if "validate" in a.passes:      # prefill only, every request in one batch: the hook vs e7's question-only order
        sps = []
        for r in reqs:
            sp = draft_params(r)
            sp.max_tokens = 1
            sps.append(sp)
        outs = draft.generate([TokensPrompt(prompt_token_ids=r["draft_ids"]) for r in reqs], sps, use_tqdm=False)
        for r, od in zip(reqs, outs):
            order, extra = hook_order(r, od)
            _, mine = fill(r["fixed"], order, r["budget_pages"])
            _, ref = fill(r["fixed"], list(hf[r["q"]["qid"]]["attnq_order"]), r["budget_pages"])
            ov = len(set(mine) & set(ref)) / max(1, len(ref))
            top = len(set(order[:10]) & set(hf[r["q"]["qid"]]["attnq_order"][:10])) / 10
            append_jsonl(run / "validate.jsonl", dict(qid=r["q"]["qid"], extra_steps_dropped=extra, overlap_q_budget=round(ov, 4), overlap_q_top10=top))
            print(f"  validate {r['q']['qid'][:56]:56s} question-only pages shared with HF {ov:.3f}, top-10 {top:.1f}", flush=True)
    if "latency" in a.passes:
        for k, r in enumerate(reqs):
            ta = time.monotonic()       # vLLM's request timestamps are time.monotonic() (one clock for both processes)
            od, ho, td = draft_one(k)
            ids, sp, extra = select(r, od, ho)
            tt = time.monotonic()
            ot = target.generate([TokensPrompt(prompt_token_ids=ids)], sp, use_tqdm=False)[0]
            row = record("latency", r, ot, ta, td, tt, extra)
            print(f"  latency {r['q']['qid'][:56]:56s} draft {row['draft_s']:.3f}s target {row['target_ttft_s']:.3f}s "
                  f"ttft {row['ttft_s']:.3f}s overlap {extra['overlap_hf']:.2f} em {row['em']:.0f}", flush=True)
    from vllm.distributed.kv_transfer import get_kv_transfer_group
    from vllm.v1.request import RequestStatus
    conn = get_kv_transfer_group()

    def needs_step(eng):
        """Co-scheduler: step an engine only when a step can do something. An engine whose requests all wait for async
        page loads still in flight would only poll (a few ms each); skip it until one of its loads has completed."""
        sched = eng.engine_core.engine_core.scheduler
        if sched.running or sched.finished_recving_kv_req_ids:
            return True
        for q in (sched.waiting, sched.skipped_waiting):
            for r in q:
                if r.status != RequestStatus.WAITING_FOR_REMOTE_KVS:
                    return True
        key = id(eng.vllm_config.compilation_config.static_forward_context)
        mine = [ev for (e, ev) in getattr(conn, "_inflight", {}).values() if e == key]
        return not mine or any(ev.query() for ev in mine)

    for rep in range(a.burst_reps if "burst" in a.passes and a.split else 0):
        te = target.llm_engine
        meta, n_done, rows, n_in = {}, 0, [], 0
        st_t, n_t = 0.0, 0
        ta = time.monotonic()
        pipe.send(("burst", rep))
        while n_done < len(reqs):
            # hand every finished draft request to the target as soon as it arrives; block only when the target is idle
            while n_in < len(reqs):
                msg = crecv(0 if te.has_unfinished_requests() else 0.05)
                if msg is None:
                    break
                k, od, ho, td = from_child(msg)
                r = reqs[k]
                ids, sp, extra = select(r, od, ho)
                tt = time.monotonic()
                te.add_request(f"t{rep}_{k}", TokensPrompt(prompt_token_ids=ids), sp)
                meta[f"t{rep}_{k}"] = (r, td, tt, extra)
                n_in += 1
            if te.has_unfinished_requests():
                t_s = time.monotonic()
                outs = te.step()
                st_t += time.monotonic() - t_s
                n_t += 1
                for o in outs:
                    if o.finished:
                        r, td, tt, extra = meta[o.request_id]
                        rows.append(record("burst", r, o, ta, td, tt, extra, rep=rep, write=False))
                        n_done += 1
        wall = time.monotonic() - ta
        end = crecv()
        if end[0] != "burst_end":
            raise RuntimeError(f"draft process: {end}")
        st_d, n_d = end[1], end[2]
        for row in rows:
            append_jsonl(out, row)
        import numpy as np
        summary = dict(n=len(reqs), budget=a.budget, gen=a.gen, draft=a.draft, target=a.target, split=True, burst_wall_s=round(wall, 2),
                       req_per_s=round(len(reqs) / wall, 3), ttft_p50=round(float(np.median([x["ttft_s"] for x in rows])), 3),
                       em=round(100 * float(np.mean([x["em"] for x in rows])), 1), kv_pool_draft=pools["draft"],
                       kv_pool_target=pools["target"], engine_load_s=round(load_s, 1), rep=rep, draft_step_s=round(st_d, 2),
                       target_step_s=round(st_t, 2), draft_steps=n_d, target_steps=n_t,
                       device_used_gib=round((torch.cuda.mem_get_info()[1] - torch.cuda.mem_get_info()[0]) / 2**30, 2))
        append_jsonl(run / "burst_summary.jsonl", summary)
        print(f"[composed split] burst of {len(reqs)}: {wall:.1f}s, {summary['req_per_s']} req/s, TTFT p50 {summary['ttft_p50']} s; "
              f"draft steps {n_d} ({st_d:.1f}s, own process), target steps {n_t} ({st_t:.1f}s)", flush=True)
    if child is not None:
        pipe.send(("stop",))
        child.join(timeout=120)
        if child.exitcode != 0:
            raise RuntimeError(f"draft process ended with code {child.exitcode}")
    for rep in range(a.burst_reps if "burst" in a.passes and not a.split else 0):
        de, te = draft.llm_engine, target.llm_engine
        meta, n_done, rows = {}, 0, []
        st_d = st_t = 0.0                      # wall time inside each engine's step() (both run in this one thread)
        n_d = n_t = 0
        ta = time.monotonic()
        for k, r in enumerate(reqs):
            de.add_request(f"d{rep}_{k}", TokensPrompt(prompt_token_ids=r["draft_ids"]), draft_params(r))
            meta[f"d{rep}_{k}"] = r
        while n_done < len(reqs):
            if de.has_unfinished_requests() and (not a.cosched or needs_step(de)):
                t_s = time.monotonic()
                outs = de.step()
                st_d += time.monotonic() - t_s
                n_d += 1
                for o in outs:
                    if o.finished:
                        r = meta[o.request_id]
                        td = time.monotonic()
                        ids, sp, extra = select(r, o)
                        tt = time.monotonic()
                        te.add_request("t" + o.request_id[1:], TokensPrompt(prompt_token_ids=ids), sp)
                        meta["t" + o.request_id[1:]] = (r, td, tt, extra)
            if te.has_unfinished_requests() and (not a.cosched or needs_step(te)):
                t_s = time.monotonic()
                outs = te.step()
                st_t += time.monotonic() - t_s
                n_t += 1
                for o in outs:
                    if o.finished:
                        r, td, tt, extra = meta[o.request_id]
                        rows.append(record("burst", r, o, ta, td, tt, extra, rep=rep, write=False))
                        n_done += 1
        wall = time.monotonic() - ta
        for row in rows:
            append_jsonl(out, row)
        import numpy as np
        summary = dict(n=len(reqs), budget=a.budget, gen=a.gen, draft=a.draft, target=a.target, burst_wall_s=round(wall, 2),
                       req_per_s=round(len(reqs) / wall, 3), ttft_p50=round(float(np.median([x["ttft_s"] for x in rows])), 3),
                       em=round(100 * float(np.mean([x["em"] for x in rows])), 1), kv_pool_draft=pools["draft"],
                       kv_pool_target=pools["target"], engine_load_s=round(load_s, 1), rep=rep, draft_step_s=round(st_d, 2),
                       target_step_s=round(st_t, 2), draft_steps=n_d, target_steps=n_t,
                       device_used_gib=round((torch.cuda.mem_get_info()[1] - torch.cuda.mem_get_info()[0]) / 2**30, 2))
        append_jsonl(run / "burst_summary.jsonl", summary)
        print(f"[composed] burst of {len(reqs)}: {wall:.1f}s, {summary['req_per_s']} req/s, TTFT p50 {summary['ttft_p50']} s; "
              f"draft steps {n_d} ({st_d:.1f}s), target steps {n_t} ({st_t:.1f}s)", flush=True)
    if os.environ.get("IKV_ASYNC_VERIFY"):
        from vllm.distributed.kv_transfer import get_kv_transfer_group
        c = get_kv_transfer_group()
        print(f"[composed] async-load verify: {getattr(c, 'verify_checked', 0)} loads checked, {getattr(c, 'verify_bad', 0)} bad", flush=True)


def draft_worker(pipe, cfg):
    """--split: the draft engine in its own process. Scores pages with the hook as e11 does in one process and sends back
    each request's page order (e7's rule: fixed pages excluded) with its outputs and timestamps. Messages in: ('one', k),
    ('burst', rep), ('stop',). Out: ('ready', pool tokens, layers), ('done', k, payload, t_done), ('burst_end', step s, steps),
    ('error', traceback)."""
    import traceback
    try:
        import torch
        from ikv import vllm_page_scores as vps
        from ikv import vllm_rope_offset
        from ikv.kvstore import vllm_overrides
        vllm_rope_offset.install()
        vps.install()
        from vllm import LLM, SamplingParams
        from vllm.config import KVTransferConfig
        from vllm.inputs import TokensPrompt
        from vllm.sampling_params import RequestOutputKind
        kv_cfg = KVTransferConfig(kv_connector="IndexKVConnector", kv_role="kv_both", kv_connector_module_path="ikv.vllm_connector")
        draft = LLM(model=cfg["draft"], dtype="bfloat16", block_size=cfg["ps"], max_model_len=cfg["max_draft"],
                    gpu_memory_utilization=cfg["draft_mem"], enable_prefix_caching=False, distributed_executor_backend="uni",
                    disable_log_stats=False, hf_overrides=vllm_overrides(cfg["draft"]), kv_transfer_config=kv_cfg, seed=0,
                    kv_cache_memory_bytes=int(cfg["draft_gb"] * 2**30), compilation_config={"cudagraph_mode": "PIECEWISE"})
        cc = draft.llm_engine.vllm_config.cache_config
        n_layers = draft.llm_engine.vllm_config.model_config.hf_config.num_hidden_layers
        reqs, stop = cfg["reqs"], cfg["stop"]
        if cfg["pin"]:
            from ikv.vllm_connector import pin_store
            for st in sorted({r["store"] for r in reqs}):
                pin_store(st)
        tags = iter(range(10**9))

        def params(r):
            r["tag"] = f"t{next(tags)}"
            p = dict(ikv=True, store=r["store"], pages=list(range(r["n_pages"])), n_loaded=r["L"], rope_offset=0,
                     ikv_score=True, ikv_tag=r["tag"], n_ctx_pages=r["n_pages"])
            return SamplingParams(max_tokens=cfg["gen"] + 1, temperature=0.0, stop_token_ids=stop,
                                  extra_args={"kv_transfer_params": p}, output_kind=RequestOutputKind.FINAL_ONLY)

        def pack(k, od):
            """The same checks and order as e11's hook_order, done here; plain data for the pipe."""
            r = reqs[k]
            toks = list(od.outputs[0].token_ids)
            stopped = od.outputs[0].finish_reason == "stop"
            n_gen = len(toks) + (1 if stopped and (not toks or toks[-1] not in stop) else 0)
            s, steps, calls = vps.take(r["tag"], n_gen)
            if s is None or not (steps == n_gen or (stopped and steps == n_gen + 1)) or calls != steps * n_layers:
                raise RuntimeError(f"{r['qid']}: scored {steps} steps / {calls} layer calls for {n_gen} tokens x {n_layers} layers")
            m = od.metrics
            if m is not None and m.num_preemptions:
                raise RuntimeError(f"{r['qid']}: draft request preempted")
            s[r["fixed"]] = -1
            order = [int(g) for g in torch.argsort(s, descending=True) if s[g] >= 0]
            return dict(order=order, extra_steps=steps - n_gen, token_ids=toks, text=od.outputs[0].text,
                        finish=od.outputs[0].finish_reason,
                        metrics=dict(queued_ts=m.queued_ts, first_token_ts=m.first_token_ts, last_token_ts=m.last_token_ts,
                                     num_preemptions=m.num_preemptions))

        pipe.send(("ready", (cc.num_gpu_blocks or 0) * cc.block_size, n_layers))
        de = draft.llm_engine
        while True:
            msg = pipe.recv()
            if msg[0] == "stop":
                break
            if msg[0] == "one":
                k = msg[1]
                od = draft.generate([TokensPrompt(prompt_token_ids=reqs[k]["draft_ids"])], params(reqs[k]), use_tqdm=False)[0]
                pipe.send(("done", k, pack(k, od), time.monotonic()))
            elif msg[0] == "burst":
                rep = msg[1]
                for k, r in enumerate(reqs):
                    de.add_request(f"d{rep}_{k}", TokensPrompt(prompt_token_ids=r["draft_ids"]), params(r))
                st_d, n_d = 0.0, 0
                while de.has_unfinished_requests():
                    t_s = time.monotonic()
                    outs = de.step()
                    st_d += time.monotonic() - t_s
                    n_d += 1
                    for o in outs:
                        if o.finished:
                            k = int(o.request_id.split("_")[1])
                            pipe.send(("done", k, pack(k, o), time.monotonic()))
                pipe.send(("burst_end", round(st_d, 3), n_d))
    except Exception:
        pipe.send(("error", traceback.format_exc()))
        raise


def orders_pass(a, reqs, dst, max_draft, ps, stop):
    """Draft only: for every request, the page order (e7's rule: fixed pages excluded) after G generated tokens for each G
    in --orders-gens, from one generation of max(G) + 1 forwards (step 0 = the question's last token, as e7's attnq).
    Writes RUN/orders_g{G}.jsonl with e7's fields (qid, doc_id, attn_order) so e8 --draft-scores reads them."""
    import torch
    from ikv import vllm_page_scores as vps
    from ikv.data import append_jsonl
    from ikv.kvstore import vllm_overrides
    from vllm import LLM, SamplingParams
    from vllm.config import KVTransferConfig
    from vllm.inputs import TokensPrompt
    gens = sorted(int(x) for x in a.orders_gens.split(","))
    draft = LLM(model=a.draft, dtype="bfloat16", block_size=ps, max_model_len=max_draft + max(gens) + 64,
                gpu_memory_utilization=0.85, enable_prefix_caching=False, distributed_executor_backend="uni",
                hf_overrides=vllm_overrides(a.draft), seed=0, compilation_config={"cudagraph_mode": "PIECEWISE"},
                kv_transfer_config=KVTransferConfig(kv_connector="IndexKVConnector", kv_role="kv_both",
                                                    kv_connector_module_path="ikv.vllm_connector"))
    n_layers = draft.llm_engine.vllm_config.model_config.hf_config.num_hidden_layers
    if a.draft_fp8:                     # orders from fp8 transfer copies of the draft's stores
        from ikv.vllm_connector import pin_store
        tp = time.perf_counter()
        nb = sum(pin_store(str(st.path), fp8=True) for st in dst.values())
        print(f"[orders] pinned {nb / 2**30:.1f} GiB of fp8 draft stores in {time.perf_counter() - tp:.1f} s", flush=True)
    run = Path(a.run)
    run.mkdir(parents=True, exist_ok=True)
    for k, r in enumerate(reqs):
        lay = r["lay"]
        tag = f"o{k}"
        p = dict(ikv=True, store=str(dst[r["d"]].path), pages=list(range(lay.n_pages)), n_loaded=lay.L, rope_offset=0,
                 ikv_score=True, ikv_tag=tag, n_ctx_pages=lay.n_pages)
        od = draft.generate([TokensPrompt(prompt_token_ids=r["draft_ids"])],
                            SamplingParams(max_tokens=max(gens) + 1, temperature=0.0, stop_token_ids=stop,
                                           extra_args={"kv_transfer_params": p}), use_tqdm=False)[0]
        per_step, steps, calls = vps.take_steps(tag)
        toks = list(od.outputs[0].token_ids)
        stopped = od.outputs[0].finish_reason == "stop"
        n_samp = len(toks) + (1 if stopped and (not toks or toks[-1] not in stop) else 0)
        if not (steps == n_samp or (stopped and steps == n_samp + 1)) or calls != steps * n_layers:
            raise RuntimeError(f"{r['q']['qid']}: scored {steps} steps / {calls} calls for {n_samp} samples")
        for G in gens:
            kept = [per_step[j] for j in sorted(per_step) if j < min(G + 1, n_samp)]
            sc = torch.stack(kept).sum(0)
            sc[list(r["fixed"])] = -1
            order = [int(x) for x in torch.argsort(sc, descending=True) if sc[x] >= 0][:300]
            append_jsonl(run / f"orders_g{G}.jsonl", dict(qid=r["q"]["qid"], doc_id=r["d"], gen=G, steps_used=len(kept),
                                                          attn_order=order, draft_answer=od.outputs[0].text[:120]))
        print(f"  orders {r['q']['qid'][:60]:60s} {n_samp} samples", flush=True)


if __name__ == "__main__":
    main()
