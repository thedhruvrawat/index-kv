"""E0 in vLLM: build page stores with the serving engine itself (for models the HF path cannot run, such as 4-bit AWQ
checkpoints). Each context is sent once as a request whose kv_transfer_params ask IndexKVConnector to save its first L
tokens; the connector copies the KV each prefill step computes out of vLLM's paged buffer into pages.npy (created
here), layer by layer. The stores have the same layout, meta and Quest metadata as e0_prefill.py's, so e8's sparse /
fullload modes read them unchanged.

VLLM_ENABLE_V1_MULTIPROCESSING=0 VLLM_USE_V2_MODEL_RUNNER=0 VLLM_USE_FLASHINFER_SAMPLER=0 IKV_YARN=4 \
    .venv-vllm/bin/python experiments/e0v_vllm_prefill.py --data data/lca --subset inproject \
    --model Qwen/Qwen2.5-Coder-14B-Instruct-AWQ --run R/lca14b --max-doc-tokens 32000
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--run", required=True)
    ap.add_argument("--subset", default="")
    ap.add_argument("--docs", default="")
    ap.add_argument("--max-doc-tokens", type=int, default=0)
    ap.add_argument("--page-size", type=int, default=64)
    ap.add_argument("--gpu-mem", type=float, default=0.90)
    ap.add_argument("--engine-args", default="{}", help="extra vLLM LLM() keyword arguments as JSON, e.g. "
                    "'{\"cpu_offload_gb\": 9, \"max_num_batched_tokens\": 2048, \"enforce_eager\": true}'")
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    assert os.environ.get("VLLM_ENABLE_V1_MULTIPROCESSING") == "0", "set VLLM_ENABLE_V1_MULTIPROCESSING=0 (connector in-process)"
    import torch
    from ikv.data import Dataset, append_jsonl
    from ikv.kvstore import sha, vllm_overrides
    from ikv.pages import build_layout
    from transformers import AutoConfig, AutoTokenizer
    from vllm import LLM, SamplingParams
    from vllm.config import KVTransferConfig
    from vllm.inputs import TokensPrompt

    tok = AutoTokenizer.from_pretrained(a.model)
    cfg = AutoConfig.from_pretrained(a.model)
    n_layers = cfg.num_hidden_layers
    kv_heads = getattr(cfg, "num_key_value_heads", cfg.num_attention_heads)
    head_dim = getattr(cfg, "head_dim", None) or cfg.hidden_size // cfg.num_attention_heads
    ov = vllm_overrides(a.model)
    rp = dict((ov or {}).get("rope_parameters") or getattr(cfg, "rope_parameters", None) or {})
    rope = dict(rope_type=rp.get("rope_type", "default"), factor=rp.get("factor"), theta=rp.get("rope_theta"))
    ds, run = Dataset(a.data), Path(a.run)
    docs = [d for d in a.docs.split(",") if d] or ds.doc_ids()
    if a.subset:
        with_q = {q["doc_id"] for q in ds.questions(subset=a.subset)}
        docs = [d for d in docs if d in with_q]
    work = []
    for d in docs:
        out = run / "kv" / d
        if (out / "meta.json").exists() and not a.force:
            continue
        lay = build_layout(tok, ds.doc_text(d), a.page_size)
        if a.max_doc_tokens and lay.L > a.max_doc_tokens:
            continue
        work.append((d, lay, out))
    if not work:
        print("nothing to build")
        return
    print(f"{len(work)} stores to build, L up to {max(w[1].L for w in work)} tokens", flush=True)
    llm = LLM(model=a.model, block_size=a.page_size, max_model_len=max(w[1].L for w in work) + 64,
              gpu_memory_utilization=a.gpu_mem, enable_prefix_caching=False, distributed_executor_backend="uni",
              hf_overrides=ov, seed=0, **json.loads(a.engine_args),
              kv_transfer_config=KVTransferConfig(kv_connector="IndexKVConnector", kv_role="kv_both",
                                                  kv_connector_module_path="ikv.vllm_connector"))
    dtype = str(llm.llm_engine.vllm_config.model_config.dtype).replace("torch.", "")
    for d, lay, out in work:
        out.mkdir(parents=True, exist_ok=True)
        n_pages = lay.L // a.page_size
        pages = np.lib.format.open_memmap(out / "pages.npy", mode="w+", dtype=np.int16 if dtype != "float32" else np.float32,
                                          shape=(n_pages, n_layers, 2, kv_heads, a.page_size, head_dim))
        del pages                                             # the connector opens it r+ and fills it
        t0 = time.perf_counter()
        llm.generate([TokensPrompt(prompt_token_ids=lay.context_ids())],
                     SamplingParams(max_tokens=1, temperature=0.0,
                                    extra_args={"kv_transfer_params": dict(ikv_save=True, store=str(out), n_save=lay.L)}),
                     use_tqdm=False)
        el = time.perf_counter() - t0
        pages = np.load(out / "pages.npy", mmap_mode="r")
        kmm = np.zeros((n_pages, n_layers, 2, kv_heads, head_dim), dtype=np.float32)
        for i in range(n_layers):                              # Quest metadata, as save_store computes it
            k = torch.from_numpy(np.ascontiguousarray(pages[:, i, 0]))
            k = k.view(torch.bfloat16 if dtype == "bfloat16" else torch.float16).float() if k.dtype == torch.int16 else k
            kmm[:, i, 0] = k.amin(2).numpy()
            kmm[:, i, 1] = k.amax(2).numpy()
        np.save(out / "kminmax.npy", kmm)
        (out / "layout.json").write_text(json.dumps(lay.to_json()))
        meta = dict(model=a.model, dtype=dtype, page_size=a.page_size, n_pages=n_pages, L=lay.L, P=lay.P, D=lay.D,
                    n_doc_real=lay.n_doc_real, n_layers=n_layers, kv_heads=kv_heads, head_dim=head_dim,
                    bytes_per_page=int(pages[0].nbytes), context_sha=sha(lay.context_ids()), prefill_s=round(el, 2),
                    rope=rope, tokens_per_s=round(lay.L / el, 1), device="cuda", compute_dtype=dtype, source="clean",
                    engine="vllm", time=time.strftime("%Y-%m-%d %H:%M:%S"))
        (out / "meta.json").write_text(json.dumps(meta, indent=1))
        append_jsonl(run / "prefill_summary.jsonl", dict(doc_id=d, **meta))
        print(f"[{d}] L={lay.L}: {el:.1f}s ({lay.L / el:.0f} tok/s), {n_pages * meta['bytes_per_page'] / 2**30:.2f} GiB", flush=True)


if __name__ == "__main__":
    main()
