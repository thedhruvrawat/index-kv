"""E8: serving a shared-context workload in vLLM 0.30 (V1 engine), one mode per process.

Modes (same requests, same model, same GPU):
  recompute  prompt = whole context + question, no prefix caching (every request prefills the repository)
  apc        the same prompts with vLLM's automatic prefix caching (contexts stay resident while they fit)
  fullload   IndexKVConnector loads every page of the stored context from host memory; only the question is computed
  sparse     IndexKVConnector loads the fixed region + the pages a selector chose (budget b); keys keep their original
             RoPE and the RoPE-offset plugin puts the question at its true position (ours)
  text       the selected pages' tokens re-prefilled as text, compact positions (RAG-style, same content as sparse)
  draft      the draft model in fullload mode generating its own answer: the cost of choosing the pages
Two passes per mode: `latency` sends the requests one at a time (TTFT and decode with an idle engine), `burst`
submits them all at once (throughput and TTFT under load, with queueing). Quality: exact match of the first code line.

VLLM_ENABLE_V1_MULTIPROCESSING=0 VLLM_USE_V2_MODEL_RUNNER=0 IKV_YARN=4 .venv-vllm/bin/python experiments/e8_vllm_serving.py \
    --mode sparse --model Qwen/Qwen2.5-Coder-7B-Instruct --stores R/lca7b/kv --data data/lca --subset inproject \
    --draft-scores R/lca3b/draft_scores.jsonl --budget 0.1 --n 48 --run R/e8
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
    ap.add_argument("--mode", required=True, choices=["recompute", "apc", "fullload", "sparse", "text", "draft", "lmcache", "offload"])
    ap.add_argument("--model", required=True)
    ap.add_argument("--stores", required=True, help="the served model's page stores (the draft's own stores for --mode draft)")
    ap.add_argument("--data", required=True)
    ap.add_argument("--subset", default="")
    ap.add_argument("--draft-scores", default="", help="page orders of the selector (e7_scores output)")
    ap.add_argument("--budget", type=float, default=0.1)
    ap.add_argument("--n", type=int, default=48, help="requests, spread round-robin over the contexts")
    ap.add_argument("--per-doc", type=int, default=2)
    ap.add_argument("--order", default="rr", choices=["rr", "grouped"],
                    help="rr: q0 of every context, then q1 (prefix caching's worst case); grouped: a context's questions back to back")
    ap.add_argument("--max-new", type=int, default=48)
    ap.add_argument("--max-doc-tokens", type=int, default=48000, help="full-context modes need one whole request in the KV pool")
    ap.add_argument("--max-q-tokens", type=int, default=8192, help="skip questions whose prompt (code prefix) is longer")
    ap.add_argument("--gpu-mem", type=float, default=0.90)
    ap.add_argument("--offload-gb", type=float, default=64, help="offload mode: size of vLLM's native CPU KV offloading buffer (GiB)")
    ap.add_argument("--engine-args", default="{}", help="extra vLLM LLM() keyword arguments as JSON, e.g. "
                    "'{\"cpu_offload_gb\": 9, \"max_num_batched_tokens\": 2048, \"enforce_eager\": true}'")
    ap.add_argument("--kv-gb", type=float, default=0, help="fixed GPU KV pool (GiB) for every mode, instead of what is left "
                    "under --gpu-mem (engines whose profile shows more non-torch memory otherwise get a smaller pool)")
    ap.add_argument("--passes", default="latency,burst", help="latency, burst, sweep (waves of c requests for each c in --sweep)")
    ap.add_argument("--sweep", default="1,2,4,8,16")
    ap.add_argument("--burst-reps", type=int, default=1, help="repeat the burst pass (rows carry rep)")
    ap.add_argument("--pin-stores", action="store_true", help="hold every store this run reads in page-locked host memory "
                    "(ikv.vllm_connector.pin_store) before the passes; loads then DMA contiguous page runs")
    ap.add_argument("--qids", default="", help="serve exactly these questions: a serving.jsonl / composed.jsonl whose qids "
                    "to take (the selection logic then runs over them only)")
    ap.add_argument("--run", required=True)
    a = ap.parse_args()
    assert os.environ.get("VLLM_ENABLE_V1_MULTIPROCESSING") == "0", "set VLLM_ENABLE_V1_MULTIPROCESSING=0 (connector + plugin in-process)"
    from ikv import vllm_rope_offset
    from ikv.data import Dataset, append_jsonl, read_jsonl
    from ikv.kvstore import Store, vllm_overrides
    from ikv.pages import fixed_pages, question_ids, stop_ids, template_parts
    from ikv.select import fill, variable_budget
    vllm_rope_offset.install()
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams
    from vllm.config import KVTransferConfig
    from vllm.inputs import TokensPrompt

    tok = AutoTokenizer.from_pretrained(a.model)
    _, tmid, tpost = template_parts(tok)
    ds = Dataset(a.data)
    draft = {r["qid"]: r for r in read_jsonl(a.draft_scores)} if a.draft_scores else {}
    # ---- workload: up to per_doc questions per context, contexts in a fixed shuffled order, round-robin
    keep = None
    if a.qids:
        keep = {json.loads(x)["qid"] for x in Path(a.qids).read_text().splitlines() if x.strip()}
    by_doc = {}
    for q in ds.questions(subset=a.subset or None):
        if keep is not None and q["qid"] not in keep:
            continue
        sdir = Path(a.stores) / q["doc_id"]
        if (sdir / "meta.json").exists() and (q["qid"] in draft or a.mode not in ("sparse", "text")):
            by_doc.setdefault(q["doc_id"], []).append(q)
    docs = sorted(by_doc)
    random.Random(0).shuffle(docs)
    stores, picked = {}, []
    for d in docs:
        st = Store(Path(a.stores) / d)
        if st.layout.L > a.max_doc_tokens:
            continue
        stores[d] = st
        picked += [(d, q) for q in by_doc[d][: a.per_doc]]
    rr = []
    for i in range(a.per_doc):                       # round-robin: q0 of every context, then q1 of every context
        rr += [x for j, x in enumerate(picked) if sum(1 for y in picked[:j] if y[0] == x[0]) == i]
    work = (rr if a.order == "rr" else picked)[: a.n]
    stop = sorted(stop_ids(tok))
    reqs = []
    for d, q in work:
        st = stores[d]
        lay = st.layout
        if (lay.mid_text, lay.post_text) != (tmid, tpost):    # the question's template is not stored: only modes that
            if a.mode not in ("recompute", "apc"):            # prefill the whole prompt may take the served model's own
                raise SystemExit(f"{d}: the store's question template differs from {a.model}'s (IKV_NO_THINK?)")
            lay.mid_text, lay.post_text = tmid, tpost
        qi = question_ids(tok, lay, q["question"])
        if len(qi) > a.max_q_tokens:
            continue
        ctx = lay.context_ids()
        p = {}
        if a.mode in ("recompute", "apc", "lmcache", "offload"):
            ids = ctx + qi
        elif a.mode in ("fullload", "draft"):
            ids = ctx + qi
            p = dict(ikv=True, store=str(st.path), pages=list(range(lay.n_pages)), n_loaded=lay.L, rope_offset=0)
        else:
            fixed = fixed_pages(lay, 512)
            pages, _ = fill(fixed, list(draft[q["qid"]]["attn_order"]), variable_budget(lay, a.budget))
            S = len(pages) * lay.page_size
            ids = [t for g in pages for t in ctx[g * lay.page_size:(g + 1) * lay.page_size]] + qi
            if a.mode == "sparse":
                p = dict(ikv=True, store=str(st.path), pages=pages, n_loaded=S, rope_offset=lay.L - S)
        reqs.append((d, q, ids, p))
    max_len = max(len(ids) for _, _, ids, _ in reqs) + a.max_new + 64
    page_size = next(iter(stores.values())).layout.page_size
    kv_cfg = KVTransferConfig(kv_connector="IndexKVConnector", kv_role="kv_both", kv_connector_module_path="ikv.vllm_connector") \
        if a.mode in ("fullload", "sparse", "draft") else None
    if a.mode == "lmcache":      # LMCache offloads whole-context KV to CPU memory (sizes from LMCACHE_* variables)
        kv_cfg = KVTransferConfig(kv_connector="LMCacheConnectorV1", kv_role="kv_both")
        # LMCache 0.5.6 imports helpers that vLLM 0.30 moved out of vllm.utils: re-export them before it loads
        import vllm.utils as vu
        from vllm.utils import math_utils, network_utils, torch_utils
        for mod, names in ((math_utils, ("cdiv", "round_down")), (torch_utils, ("get_kv_cache_torch_dtype",)),
                           (network_utils, ("make_zmq_socket",))):
            for name in names:
                if not hasattr(vu, name):
                    setattr(vu, name, getattr(mod, name))
    t0 = time.perf_counter()
    llm = LLM(model=a.model, dtype="bfloat16", block_size=page_size, max_model_len=max_len, gpu_memory_utilization=a.gpu_mem,
              enable_prefix_caching=(a.mode == "apc"), distributed_executor_backend="uni", disable_log_stats=False,
              hf_overrides=vllm_overrides(a.model), kv_transfer_config=kv_cfg, seed=0,
              # offload: vLLM's own CPU KV offloading (OffloadingConnector), whole-context KV kept in host memory
              **({"kv_offloading_size": a.offload_gb, "kv_offloading_backend": "native"} if a.mode == "offload" else {}),
              **({"kv_cache_memory_bytes": int(a.kv_gb * 2**30)} if a.kv_gb else {}),
              **json.loads(a.engine_args))
    load_s = time.perf_counter() - t0
    cc = llm.llm_engine.vllm_config.cache_config
    pool_tokens = (cc.num_gpu_blocks or 0) * cc.block_size
    print(f"[{a.mode}] {len(reqs)} requests over {len({d for d, *_ in reqs})} contexts; engine up in {load_s:.0f}s; "
          f"KV pool {pool_tokens} tokens; prompt tokens median {sorted(len(r[2]) for r in reqs)[len(reqs) // 2]}", flush=True)
    run = Path(a.run)
    run.mkdir(parents=True, exist_ok=True)
    out = run / "serving.jsonl"

    def sampling(p):
        return SamplingParams(max_tokens=a.max_new, temperature=0.0, stop_token_ids=stop,
                              extra_args={"kv_transfer_params": p} if p else None)

    def record(pas, d, q, ids, o, wall=None, rep=0):
        m = o.metrics
        text = o.outputs[0].text
        pred, gold = first_code_line(text).strip(), q["answers"][0].strip()
        n_gen = len(o.outputs[0].token_ids)
        row = dict(mode=a.mode, pass_=pas, order=a.order, model=a.model, budget=a.budget if a.mode in ("sparse", "text") else 1.0,
                   qid=q["qid"], doc_id=d, prompt_tokens=len(ids), n_gen=n_gen, num_cached_tokens=o.num_cached_tokens,
                   em=float(pred == gold), es=round(difflib.SequenceMatcher(None, pred, gold).ratio(), 4), answer=text[:300],
                   kv_pool_tokens=pool_tokens, rep=rep)
        if m is not None and m.first_token_ts:
            row.update(queue_s=round(m.scheduled_ts - m.queued_ts, 4), ttft_s=round(m.first_token_ts - m.queued_ts, 4),
                       decode_s_per_token=round((m.last_token_ts - m.first_token_ts) / max(1, n_gen - 1), 5),
                       e2e_s=round(m.last_token_ts - m.queued_ts, 4), preemptions=m.num_preemptions)
        if wall is not None:
            row["wall_s"] = round(wall, 4)
        append_jsonl(out, row)
        return row

    if a.pin_stores:
        from ikv.vllm_connector import pin_store
        tp = time.perf_counter()
        nb = sum(pin_store(str(stores[d].path)) for d in {r[0] for r in reqs})      # only the stores the requests read
        print(f"[{a.mode}] pinned {nb / 2**30:.1f} GiB of stores in {time.perf_counter() - tp:.1f} s", flush=True)
    # warm-up (CUDA graphs, allocator, page cache of the first store), not recorded
    llm.generate([TokensPrompt(prompt_token_ids=reqs[0][2])], sampling(reqs[0][3]), use_tqdm=False)
    if a.mode in ("lmcache", "offload"):   # store every context in host memory once, with a dummy question so that
        #                                     only the context's blocks are reused later (the real question is always computed)
        dummy = tok.encode("Warm-up request.", add_special_tokens=False)
        seen = set()
        for d, q, ids, _ in reqs:
            if d not in seen:
                seen.add(d)
                ctx_len = stores[d].layout.L
                llm.generate([TokensPrompt(prompt_token_ids=ids[:ctx_len] + dummy)], SamplingParams(max_tokens=1, temperature=0.0), use_tqdm=False)
        print(f"[{a.mode}] stored {len(seen)} contexts", flush=True)
    if "latency" in a.passes:
        for d, q, ids, p in reqs:
            t1 = time.perf_counter()
            o = llm.generate([TokensPrompt(prompt_token_ids=ids)], sampling(p), use_tqdm=False)[0]
            r = record("latency", d, q, ids, o, time.perf_counter() - t1)
            print(f"  latency {q['qid'][:60]:60s} prompt {len(ids):6d} ttft {r.get('ttft_s', 0):.3f}s em {r['em']:.0f}", flush=True)
    if "sweep" in a.passes:          # closed-loop concurrency: the workload in waves of c simultaneous requests
        for c in [int(x) for x in a.sweep.split(",")]:
            t1 = time.perf_counter()
            ttfts, e2es, n_tok = [], [], 0
            for w in range(0, len(reqs), c):
                wave = reqs[w:w + c]
                outs = llm.generate([TokensPrompt(prompt_token_ids=ids) for _, _, ids, _ in wave], [sampling(p) for *_, p in wave], use_tqdm=False)
                for o in outs:
                    m = o.metrics
                    n_tok += len(o.outputs[0].token_ids)
                    if m is not None and m.first_token_ts:
                        ttfts.append(m.first_token_ts - m.queued_ts)
                        e2es.append(m.last_token_ts - m.queued_ts)
            wall = time.perf_counter() - t1
            import numpy as np
            row = dict(mode=a.mode, order=a.order, model=a.model, budget=a.budget, concurrency=c, n=len(reqs), wall_s=round(wall, 2),
                       req_per_s=round(len(reqs) / wall, 3), gen_tok_per_s=round(n_tok / wall, 1),
                       ttft_p50=round(float(np.median(ttfts)), 3) if ttfts else None, ttft_p90=round(float(np.percentile(ttfts, 90)), 3) if ttfts else None,
                       e2e_p50=round(float(np.median(e2es)), 3) if e2es else None, kv_pool_tokens=pool_tokens)
            append_jsonl(run / "sweep_summary.jsonl", row)
            print(f"[{a.mode}] concurrency {c:3d}: {row['req_per_s']} req/s, TTFT p50 {row['ttft_p50']} s, e2e p50 {row['e2e_p50']} s", flush=True)
    for rep in range(a.burst_reps if "burst" in a.passes else 0):
        t1 = time.perf_counter()
        outs = llm.generate([TokensPrompt(prompt_token_ids=ids) for _, _, ids, _ in reqs], [sampling(p) for *_, p in reqs], use_tqdm=False)
        wall = time.perf_counter() - t1
        for (d, q, ids, p), o in zip(reqs, outs):
            record("burst", d, q, ids, o, rep=rep)
        n_tok = sum(len(o.outputs[0].token_ids) for o in outs)
        summary = dict(mode=a.mode, order=a.order, model=a.model, budget=a.budget, n=len(reqs), burst_wall_s=round(wall, 2),
                       req_per_s=round(len(reqs) / wall, 3), gen_tok_per_s=round(n_tok / wall, 1), kv_pool_tokens=pool_tokens,
                       engine_load_s=round(load_s, 1), rep=rep)
        append_jsonl(run / "burst_summary.jsonl", summary)
        print(f"[{a.mode}] burst of {len(reqs)}: {wall:.1f}s, {summary['req_per_s']} req/s, {summary['gen_tok_per_s']} gen tok/s", flush=True)


if __name__ == "__main__":
    main()
