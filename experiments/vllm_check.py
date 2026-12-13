"""Cross-validate the vLLM loading path against the HF reference on the same pages (CPU or GPU).

VLLM_ENABLE_V1_MULTIPROCESSING=0 VLLM_USE_V2_MODEL_RUNNER=0 python experiments/vllm_check.py \
    --model Qwen/Qwen2.5-Coder-1.5B-Instruct --stores runs/lca15b/kv --data data/lca --doc <doc_id> --dtype bfloat16
"""
import argparse
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--stores", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--doc", required=True)
    ap.add_argument("--n-questions", type=int, default=3)
    ap.add_argument("--max-new", type=int, default=16)
    ap.add_argument("--dtype", default="float32")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--prov-dir", default="runs/prov")
    ap.add_argument("--gpu-mem", type=float, default=0.45, help="vLLM's share of GPU memory (the HF reference shares the GPU)")
    ap.add_argument("--max-q", type=int, default=16384, help="room for the question and answer beyond the context (code prefixes are long)")
    a = ap.parse_args()
    assert os.environ.get("VLLM_ENABLE_V1_MULTIPROCESSING") == "0", "set VLLM_ENABLE_V1_MULTIPROCESSING=0"
    from ikv import vllm_rope_offset
    from ikv.data import Dataset, read_jsonl
    from ikv.decode import greedy
    from ikv.kvstore import Store, load_model, prefill, vllm_overrides
    from ikv.pages import fixed_pages, question_ids, stop_ids
    from ikv.routers import Index, LexicalRouter
    from ikv.select import Provenance, fill, order_index, order_random, variable_budget
    vllm_rope_offset.install()
    from vllm import LLM, SamplingParams
    from vllm.config import KVTransferConfig
    from vllm.inputs import TokensPrompt

    model, tok = load_model(a.model, a.dtype, None, a.device)
    st = Store(Path(a.stores) / a.doc)
    lay = st.layout
    ds = Dataset(a.data)
    fixed = fixed_pages(lay, 512)
    stop = sorted(stop_ids(tok))
    index = Index(ds.index(a.doc)) if ds.has_index(a.doc) else None
    prov = Provenance(index.entries, read_jsonl(Path(a.prov_dir) / f"{a.doc}.jsonl")) if index else None
    router = LexicalRouter()
    if index:
        router.prepare(index)
    llm = LLM(model=a.model, dtype=a.dtype, block_size=lay.page_size, max_model_len=lay.L + a.max_q,
              enable_prefix_caching=False, enforce_eager=True, distributed_executor_backend="uni",
              gpu_memory_utilization=a.gpu_mem, hf_overrides=vllm_overrides(a.model),
              kv_transfer_config=KVTransferConfig(kv_connector="IndexKVConnector", kv_role="kv_both",
                                                  kv_connector_module_path="ikv.vllm_connector"))
    ctx = lay.context_ids()
    n_ok = n_all = 0
    worst = 0.0
    for q in ds.questions(a.doc)[: a.n_questions]:
        qi = question_ids(tok, lay, q["question"])
        sels = {"random@10%": fill(fixed, order_random(lay, fixed, q["qid"]), variable_budget(lay, 0.10))[0]}
        if index:
            ranked, _ = router.rank(q["question"])
            sels["index@5%"] = fill(fixed, order_index(lay, ranked, prov, "precise+refined"), variable_budget(lay, 0.05))[0]
        for name, pages in sels.items():
            S = len(pages) * lay.page_size
            sel_ids = [t for g in pages for t in ctx[g * lay.page_size:(g + 1) * lay.page_size]]
            for scheme, offset in (("true", lay.L - S), ("bug", 0), ("text", 0)):
                if scheme == "text":   # noise floor: no connector, both engines prefill the same tokens from scratch
                    cache = prefill(model, sel_ids, chunk=2048)
                else:
                    cache, _ = st.cache_for_pages(pages, model.dtype, a.device)
                hf, _, hf_lp, _ = greedy(model, cache, qi, S + offset, a.max_new, set(stop))
                kvp = None if scheme == "text" else {"kv_transfer_params": dict(ikv=True, store=str(st.path), pages=pages,
                                                                               n_loaded=S, rope_offset=offset)}
                sp = SamplingParams(max_tokens=a.max_new, temperature=0.0, stop_token_ids=stop, logprobs=1, extra_args=kvp)
                out = llm.generate([TokensPrompt(prompt_token_ids=sel_ids + qi)], sp, use_tqdm=False)
                o = out[0].outputs[0]
                v = [t for t in o.token_ids if t not in stop]
                v_lp = [o.logprobs[i][t].logprob for i, t in enumerate(o.token_ids) if t not in stop]
                dlp = max((abs(x - y) for x, y in zip(hf_lp, v_lp)), default=0.0)
                worst = max(worst, dlp)
                tol = 1e-3 if a.dtype == "float32" else 5e-2
                ok = v == hf and dlp < tol
                n_ok += ok; n_all += 1
                print(f"{q['qid']:28s} {name:11s} positions={scheme:4s} S={S:6d} {'MATCH' if ok else 'DIFFER'} "
                      f"max|dlogprob|={dlp:.2e} hf={hf[:5]} vllm={v[:5]}", flush=True)
    print(f"\n{n_ok}/{n_all} HF-vs-vLLM pairs identical (worst |dlogprob| {worst:.2e})")
    sys.exit(0 if n_ok == n_all else 1)


if __name__ == "__main__":
    main()
