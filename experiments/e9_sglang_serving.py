"""E9: the E8 serving workload in SGLang 0.5.23, one mode per process, to test whether page-selective KV loading carries
over to a second engine. The selected pages enter SGLang through its HiCache storage interface (ikv/sglang_storage.py):
the backend serves registered pages with keys re-rotated to their compact positions, so the engine itself is unchanged.

Modes: recompute (radix cache off), apc (radix cache on), hicache (SGLang's own host-memory KV tier holding every whole
context, written once by a warm-up request), fullload (every page from the store through HiCache),
sparse (fixed region + the selector's pages through HiCache, compact positions), text (the same pages re-prefilled).
Passes: latency (one request at a time, streamed: TTFT and decode) and burst (all at once: throughput).

IKV_YARN=4 .venv-sglang/bin/python experiments/e9_sglang_serving.py --mode sparse --model Qwen/Qwen2.5-Coder-7B-Instruct \
    --stores R/lca7b/kv --data data/lca --subset inproject --draft-scores R/lca3b/draft_scores.jsonl --budget 0.1 --n 48 --run R/e9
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
    ap.add_argument("--mode", required=True, choices=["recompute", "apc", "hicache", "fullload", "sparse", "text"])
    ap.add_argument("--model", required=True)
    ap.add_argument("--stores", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--subset", default="")
    ap.add_argument("--draft-scores", default="")
    ap.add_argument("--budget", type=float, default=0.1)
    ap.add_argument("--n", type=int, default=48)
    ap.add_argument("--per-doc", type=int, default=2)
    ap.add_argument("--order", default="rr", choices=["rr", "grouped"])
    ap.add_argument("--max-new", type=int, default=48)
    ap.add_argument("--max-doc-tokens", type=int, default=48000)
    ap.add_argument("--max-q-tokens", type=int, default=8192)
    ap.add_argument("--mem-frac", type=float, default=0.85)
    ap.add_argument("--hicache-gb", type=int, default=24)
    ap.add_argument("--passes", default="latency,burst")
    ap.add_argument("--run", required=True)
    a = ap.parse_args()
    from ikv.data import Dataset, append_jsonl, read_jsonl
    from ikv.kvstore import Store
    from ikv.pages import fixed_pages, question_ids, stop_ids
    from ikv.select import fill, variable_budget
    from transformers import AutoConfig, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(a.model)
    ds = Dataset(a.data)
    draft = {r["qid"]: r for r in read_jsonl(a.draft_scores)} if a.draft_scores else {}
    by_doc = {}
    for q in ds.questions(subset=a.subset or None):
        if (Path(a.stores) / q["doc_id"] / "meta.json").exists() and (q["qid"] in draft or a.mode not in ("sparse", "text")):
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
    for i in range(a.per_doc):
        rr += [x for j, x in enumerate(picked) if sum(1 for y in picked[:j] if y[0] == x[0]) == i]
    work = (rr if a.order == "rr" else picked)[: a.n]
    stop = sorted(stop_ids(tok))
    run = Path(a.run)
    run.mkdir(parents=True, exist_ok=True)
    registry = run / f"registry_{a.mode}_{os.getpid()}.jsonl"
    registry.write_text("")
    reqs, regs = [], []
    for d, q in work:
        st = stores[d]
        lay = st.layout
        qi = question_ids(tok, lay, q["question"])
        if len(qi) > a.max_q_tokens:
            continue
        ctx = lay.context_ids()
        if a.mode in ("recompute", "apc", "hicache"):
            ids, pages = ctx + qi, None
        elif a.mode == "fullload":
            ids, pages = ctx + qi, list(range(lay.n_pages))
        else:
            fixed = fixed_pages(lay, 512)
            pages, _ = fill(fixed, list(draft[q["qid"]]["attn_order"]), variable_budget(lay, a.budget))
            ids = [t for g in pages for t in ctx[g * lay.page_size:(g + 1) * lay.page_size]] + qi
            if a.mode == "text":
                pages = None
        reqs.append((d, q, ids, pages))
    page_size = next(iter(stores.values())).layout.page_size
    if a.mode in ("fullload", "sparse"):                 # register the compacted page sequences under SGLang's keys
        from sglang.srt.mem_cache.utils import get_storage_hash_str
        with open(registry, "w") as f:
            for d, q, ids, pages in reqs:
                keys = get_storage_hash_str(ids[: len(pages) * page_size], None, page_size=page_size)
                for slot, (key, g) in enumerate(zip(keys, pages)):
                    f.write(json.dumps(dict(key=key, store=str(stores[d].path), page=int(g), slot=slot)) + "\n")
    yarn = float(os.environ.get("IKV_YARN", "0") or 0)
    overrides = None
    if yarn > 1:
        cfg = AutoConfig.from_pretrained(a.model)
        rp = dict(getattr(cfg, "rope_parameters", None) or {})
        rp.update(rope_type="yarn", factor=yarn, original_max_position_embeddings=cfg.max_position_embeddings)
        overrides = json.dumps({"rope_parameters": rp, "max_position_embeddings": int(cfg.max_position_embeddings * yarn)})
    import sglang as sgl
    kw = dict(model_path=a.model, page_size=page_size, mem_fraction_static=a.mem_frac, random_seed=0, log_level="warning",
              attention_backend="triton", sampling_backend="pytorch", context_length=max(len(r[2]) for r in reqs) + a.max_new + 64,
              disable_radix_cache=(a.mode in ("recompute", "text")))
    if overrides:
        kw["json_model_override_args"] = overrides
    if a.mode == "hicache":      # radix cache on the GPU backed by SGLang's host-memory tier (write-through)
        kw.update(enable_hierarchical_cache=True, hicache_size=a.hicache_gb)
    if a.mode in ("fullload", "sparse"):
        kw.update(enable_hierarchical_cache=True, hicache_size=a.hicache_gb, hicache_mem_layout="layer_first",
                  hicache_storage_backend="dynamic", hicache_storage_prefetch_policy="wait_complete",
                  hicache_storage_backend_extra_config=json.dumps(dict(
                      backend_name="ikv", module_path="ikv.sglang_storage", class_name="IndexKVStorage", interface_v1=1,
                      registry=str(registry), model=a.model, yarn=yarn)))
    t0 = time.perf_counter()
    engine = sgl.Engine(**kw)
    load_s = time.perf_counter() - t0
    print(f"[{a.mode}] {len(reqs)} requests over {len({r[0] for r in reqs})} contexts; engine up in {load_s:.0f}s", flush=True)
    sp = dict(max_new_tokens=a.max_new, temperature=0.0, stop_token_ids=stop)
    out = run / "serving.jsonl"

    def record(pas, d, q, ids, text, meta, ttft=None, e2e=None):
        pred, gold = first_code_line(text).strip(), q["answers"][0].strip()
        n_gen = int(meta.get("completion_tokens", 0))
        row = dict(engine="sglang", mode=a.mode, pass_=pas, order=a.order, model=a.model,
                   budget=a.budget if a.mode in ("sparse", "text") else 1.0, qid=q["qid"], doc_id=d, prompt_tokens=len(ids),
                   n_gen=n_gen, cached_tokens=meta.get("cached_tokens"), em=float(pred == gold),
                   es=round(difflib.SequenceMatcher(None, pred, gold).ratio(), 4), answer=text[:300])
        if ttft is not None:
            row.update(ttft_s=round(ttft, 4), e2e_s=round(e2e, 4), decode_s_per_token=round((e2e - ttft) / max(1, n_gen - 1), 5))
        append_jsonl(out, row)
        return row

    engine.generate(input_ids=reqs[0][2], sampling_params=sp)          # warm-up, not recorded
    if a.mode == "hicache":      # write every context to the host tier once, with a dummy question so that only the
        #                          context's pages are reused later (the real question is always computed)
        dummy = tok.encode("Warm-up request.", add_special_tokens=False)
        seen = set()
        for d, q, ids, _ in reqs:
            if d not in seen:
                seen.add(d)
                engine.generate(input_ids=ids[: stores[d].layout.L] + dummy, sampling_params=dict(max_new_tokens=1, temperature=0.0))
        print(f"[hicache] wrote {len(seen)} contexts", flush=True)
    if "latency" in a.passes:
        for d, q, ids, _ in reqs:
            t1 = time.perf_counter()
            ttft, text, meta = None, "", {}
            for chunk in engine.generate(input_ids=ids, sampling_params=sp, stream=True):
                if ttft is None:
                    ttft = time.perf_counter() - t1
                text, meta = chunk.get("text", text), chunk.get("meta_info", meta)
            r = record("latency", d, q, ids, text, meta, ttft, time.perf_counter() - t1)
            print(f"  latency {q['qid'][:60]:60s} prompt {len(ids):6d} cached {meta.get('cached_tokens')} ttft {ttft:.3f}s em {r['em']:.0f}", flush=True)
    if "burst" in a.passes:
        t1 = time.perf_counter()
        outs = engine.generate(input_ids=[ids for _, _, ids, _ in reqs], sampling_params=sp)
        wall = time.perf_counter() - t1
        for (d, q, ids, _), o in zip(reqs, outs):
            record("burst", d, q, ids, o["text"], o["meta_info"])
        n_tok = sum(int(o["meta_info"].get("completion_tokens", 0)) for o in outs)
        summary = dict(engine="sglang", mode=a.mode, order=a.order, model=a.model, budget=a.budget, n=len(reqs),
                       burst_wall_s=round(wall, 2), req_per_s=round(len(reqs) / wall, 3), gen_tok_per_s=round(n_tok / wall, 1),
                       engine_load_s=round(load_s, 1))
        append_jsonl(run / "burst_summary.jsonl", summary)
        print(f"[{a.mode}] burst of {len(reqs)}: {wall:.1f}s, {summary['req_per_s']} req/s, {summary['gen_tok_per_s']} gen tok/s", flush=True)
    engine.shutdown()


if __name__ == "__main__":
    main()
