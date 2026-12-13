"""E5: serving microbenchmarks at the HF level (one GPU): what it costs to make a document's KV usable.

Per document and budget: (a) load the full cache host->GPU (pinned memory, PCIe); (b) load only the selected
pages; (c) recompute the full document (prefill); (d) RAG-style prefill of the selected pages' text;
(e) question prefill + decode step time with the resident sparse vs full cache; (f) NVMe cold read of the
selected pages. Also reports GPU bytes per document for each budget (capacity argument).
python experiments/e5_serving.py --stores runs/l8b/kv --model meta-llama/Llama-3.1-8B-Instruct --run runs/l8b
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ikv.data import append_jsonl  # noqa: E402
from ikv.decode import greedy  # noqa: E402
from ikv.kvstore import Store, load_model, prefill  # noqa: E402
from ikv.pages import fixed_pages, question_ids, stop_ids, text_prompt_ids  # noqa: E402
from ikv.select import fill, order_random, variable_budget  # noqa: E402
from ikv.kvstore import cache_from_tensors  # noqa: E402


def sync():
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def timed(fn, reps=3):
    ts, r = [], None
    for _ in range(reps):
        r = None
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        sync(); t0 = time.perf_counter(); r = fn(); sync(); ts.append(time.perf_counter() - t0)
    return float(np.median(ts)), r


def drop_file_cache(path):
    try:
        fd = os.open(path, os.O_RDONLY)
        os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
        os.close(fd)
    except Exception:
        pass


def mem(tag):
    if torch.cuda.is_available():
        print(f"    [mem] {tag}: allocated {torch.cuda.memory_allocated()/2**30:.2f} GiB, reserved {torch.cuda.memory_reserved()/2**30:.2f} GiB", flush=True)


@torch.inference_mode()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stores", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--run", required=True)
    ap.add_argument("--dtype", default="bfloat16")
    ap.add_argument("--budgets", default="0.02,0.05,0.1,0.2")
    ap.add_argument("--docs", default="")
    ap.add_argument("--question", default="What does the main character want?")
    ap.add_argument("--tail", type=int, default=512)
    a = ap.parse_args()
    dev = "cuda"
    model, tok = load_model(a.model, a.dtype, None, dev)
    stop = stop_ids(tok)
    out = Path(a.run) / "serving.jsonl"
    docs = [d for d in a.docs.split(",") if d] or sorted(p.name for p in Path(a.stores).iterdir() if (p / "meta.json").exists())
    for doc_id in docs:
        st = Store(Path(a.stores) / doc_id)
        lay = st.layout
        fixed = fixed_pages(lay, a.tail)
        q_ids = question_ids(tok, lay, a.question)
        bytes_page = st.meta["bytes_per_page"]
        # host copy of the whole store (pinned) = the "KV in host DRAM" tier
        host = torch.from_numpy(np.array(st.pages[:])).pin_memory()
        n_layers, g, ps, d = st.meta["n_layers"], st.meta["kv_heads"], lay.page_size, st.meta["head_dim"]

        def to_cache(t):
            t = t.to(dev, non_blocking=True)
            if st.dtype != "float32":          # stores keep fp16/bf16 as an int16 view
                t = t.view(torch.float16 if st.dtype == "float16" else torch.bfloat16)
            data = []
            for i in range(n_layers):
                k = t[:, i, 0].permute(1, 0, 2, 3).reshape(1, g, -1, d)
                v = t[:, i, 1].permute(1, 0, 2, 3).reshape(1, g, -1, d)
                data.append((k.contiguous(), v.contiguous()))
            from transformers import DynamicCache
            return cache_from_tensors(data)

        # (c) recompute: taken from the prefill stage's log (E0 records tokens_per_s per document); eager attention
        # over 4K-token chunks against a 30K+ cache materialises ~20 GB of scores on a V100, so it is not timed here.
        t_prefill = float(st.meta.get("prefill_s", 0.0))
        row = dict(doc_id=doc_id, model=a.model, L=lay.L, n_pages=lay.n_pages, bytes_per_page=bytes_page,
                   full_bytes=lay.n_pages * bytes_page, prefill_full_s=round(t_prefill, 3), prefill_source="e0")
        # (a) full load
        mem("before full load")
        t_full, cache_full = timed(lambda: to_cache(host), reps=2)
        row["load_full_s"] = round(t_full, 4)
        mem("after full load")
        t_q_full, _ = timed(lambda: greedy(model, cache_full, q_ids, lay.L, 1, stop), reps=3)
        row["q_prefill_full_s"] = round(t_q_full, 4)
        mem("after full q-prefill")
        tt, _ = timed(lambda: model(input_ids=torch.tensor([[13]], device=dev), position_ids=torch.tensor([[lay.L + 20]], device=dev),
                                    past_key_values=cache_full, use_cache=True), reps=5)
        row["decode_step_full_s"] = round(tt, 5)
        del cache_full; torch.cuda.empty_cache()
        for b in [float(x) for x in a.budgets.split(",")]:
            pages, var = fill(fixed, order_random(lay, fixed, doc_id), variable_budget(lay, b))
            idx = torch.as_tensor(pages)
            # (b) selected pages: host (pinned) -> GPU
            t_sel, cache = timed(lambda: to_cache(host[idx]), reps=3)
            t_q, _ = timed(lambda: greedy(model, cache, q_ids, lay.L, 1, stop), reps=3)
            tt, _ = timed(lambda: model(input_ids=torch.tensor([[13]], device=dev), position_ids=torch.tensor([[lay.L + 20]], device=dev),
                                        past_key_values=cache, use_cache=True), reps=5)
            # (f) NVMe cold read of the pages
            drop_file_cache(str(st.path / "pages.npy"))
            t0 = time.perf_counter(); _ = st.read_pages(pages); t_nvme_cold = time.perf_counter() - t0
            t0 = time.perf_counter(); _ = st.read_pages(pages); t_nvme_warm = time.perf_counter() - t0
            # (d) RAG-style text prefill of the same pages
            text_ctx = tok.decode([t for gpg in pages if lay.page_char_range(gpg) is not None
                                   for t in lay.doc_ids[(gpg - lay.n_prefix_pages) * ps:(gpg - lay.n_prefix_pages + 1) * ps]],
                                  skip_special_tokens=True)
            ids = text_prompt_ids(tok, text_ctx, a.question)
            t_text, _tmp = timed(lambda: prefill(model, ids, chunk=4096), reps=2)
            del _tmp
            torch.cuda.empty_cache()
            append_jsonl(out, dict(row, budget=b, n_sel_pages=len(pages), sel_bytes=len(pages) * bytes_page,
                                   load_sel_s=round(t_sel, 4), q_prefill_sel_s=round(t_q, 4), decode_step_sel_s=round(tt, 5),
                                   nvme_cold_s=round(t_nvme_cold, 4), nvme_warm_s=round(t_nvme_warm, 4),
                                   text_prefill_s=round(t_text, 4), text_tokens=len(ids)))
            del cache; torch.cuda.empty_cache()
            print(f"[{doc_id}] b={b}: load_sel {t_sel*1e3:.1f} ms vs load_full {t_full*1e3:.1f} ms vs prefill {t_prefill:.2f} s "
                  f"vs text-prefill {t_text*1e3:.0f} ms; decode step {tt*1e3:.2f} ms", flush=True)
        del host


if __name__ == "__main__":
    main()
