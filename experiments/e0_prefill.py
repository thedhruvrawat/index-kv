"""E0: one-pass prefill of each document into a page store, with a replay check.

IKV_YARN=4 python experiments/e0_prefill.py --data data/lca --run runs/lca7b --model Qwen/Qwen2.5-Coder-7B-Instruct \
    --dtype bfloat16 --device cuda --subset inproject --replay 2 --chunk 2048
The replay check decodes one question from the stored cache (question at its true position) and compares
with ordinary HF generate() over the same full prompt (or with the in-memory cache for prompts longer than
--generate-max tokens). Exact token agreement is expected in float32; bf16 may differ by rounding.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ikv.data import Dataset, append_jsonl  # noqa: E402
from ikv.decode import greedy, reference_generate  # noqa: E402
from ikv.kvstore import Store, load_model, prefill, prefill_blocks, rope_signature, save_store, truncate_cache  # noqa: E402
from ikv.pages import build_layout, question_ids, stop_ids  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--run", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--dtype", default="bfloat16")
    ap.add_argument("--store-dtype", default="")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--chunk", type=int, default=2048)
    ap.add_argument("--page-size", type=int, default=64)
    ap.add_argument("--docs", default="")
    ap.add_argument("--subset", default="", help="only docs that have questions in this subset")
    ap.add_argument("--replay", type=int, default=1, help="questions per doc to replay-check (0 = skip)")
    ap.add_argument("--generate-max", type=int, default=8000, help="use HF generate() as the replay reference only below this prompt length (its one-shot prefill allocates full-length logits)")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--max-doc-tokens", type=int, default=0, help="skip documents whose padded context exceeds this (GPU memory)")
    ap.add_argument("--block-files", action="store_true",
                    help="encode each '# file: ' block independently (attends to the prompt prefix and itself only)")
    a = ap.parse_args()
    store_dtype = a.store_dtype or a.dtype
    model, tok = load_model(a.model, a.dtype, a.threads or None, a.device)
    ds, run = Dataset(a.data), Path(a.run)
    stop = stop_ids(tok)
    docs = [d for d in a.docs.split(",") if d] or ds.doc_ids()
    if a.subset:
        with_q = {q["doc_id"] for q in ds.questions(subset=a.subset)}
        docs = [d for d in docs if d in with_q]
    for doc_id in docs:
        out = run / "kv" / doc_id
        if (out / "meta.json").exists() and not a.force:
            print(f"[{doc_id}] store exists, skipping")
            continue
        text = ds.doc_text(doc_id)
        lay = build_layout(tok, text, a.page_size)
        if a.max_doc_tokens and lay.L > a.max_doc_tokens:
            print(f"[{doc_id}] L={lay.L} > --max-doc-tokens {a.max_doc_tokens}: skipped")
            continue
        print(f"[{doc_id}] {len(text)} chars -> {lay.n_doc_real} doc tokens, L={lay.L}, {lay.n_pages} pages", flush=True)
        t0 = time.time()
        if a.block_files:
            import re
            starts = [lay.char_span_to_doc_tokens(m.start(), m.start() + 1)[0] for m in re.finditer(r"(?m)^# file: ", text)]
            cache = prefill_blocks(model, lay, starts, chunk=a.chunk, log=True)
        else:
            cache = prefill(model, lay.context_ids(), chunk=a.chunk, log_every=10)
        el = time.time() - t0
        if a.device == "cuda":
            torch.cuda.synchronize()
        meta = save_store(cache, lay, out, a.model, store_dtype,
                          extra_meta=dict(prefill_s=round(el, 2), block_files=bool(a.block_files), rope=rope_signature(model), tokens_per_s=round(lay.L / el, 1), device=a.device,
                                          compute_dtype=a.dtype, source="clean", time=time.strftime("%Y-%m-%d %H:%M:%S")))
        append_jsonl(run / "prefill_summary.jsonl", dict(doc_id=doc_id, **meta))
        print(f"  prefill {el:.0f}s ({lay.L / el:.0f} tok/s); store {out} ({meta['n_pages'] * meta['bytes_per_page'] / 2**30:.2f} GiB)", flush=True)
        # replay check
        qs = ds.questions(doc_id)[: a.replay]
        mem = {}
        for q in qs:                       # answers from the in-memory cache first, then free it
            q_ids = question_ids(tok, lay, q["question"])
            truncate_cache(cache, lay.L)
            mem[q["qid"]], _, _, _ = greedy(model, cache, q_ids, lay.L, 24, stop)
        truncate_cache(cache, lay.L)
        del cache
        if a.device == "cuda":
            torch.cuda.empty_cache()
        if qs:
            st = Store(out)
            sc, _ = st.cache_for_pages(range(lay.n_pages), model.dtype, a.device)
            for q in qs:
                q_ids = question_ids(tok, lay, q["question"])
                truncate_cache(sc, lay.L)
                gen_store, _, _, _ = greedy(model, sc, q_ids, lay.L, 24, stop)
                gen_mem = mem[q["qid"]]
                mode = "generate" if lay.L + len(q_ids) <= a.generate_max else "memory"
                ref = reference_generate(model, lay.context_ids() + q_ids, 24, stop) if mode == "generate" else gen_mem
                row = dict(doc_id=doc_id, qid=q["qid"], ref_mode=mode, match_store_vs_ref=(gen_store == ref),
                           match_memory_vs_ref=(gen_mem == ref), ref=ref, store=gen_store, memory=gen_mem,
                           store_dtype=store_dtype, dtype=a.dtype)
                append_jsonl(run / "replay_check.jsonl", row)
                print(f"  replay {q['qid']} vs {mode}: store {'MATCH' if row['match_store_vs_ref'] else 'DIFFER'} "
                      f"('{tok.decode(gen_store, skip_special_tokens=True).strip()[:50]}')", flush=True)
            del sc
        if a.device == "cuda":
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
