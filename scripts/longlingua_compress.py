"""LongLLMLingua contexts computed before the reader is loaded (the compressor's full-vocabulary logits do not fit on
the A30 next to an 8B reader). For every question and budget: the document's 8-page chunks are scored against the
question by a small causal LM and compressed to the same reader-token count as the page arms at that budget (fixed
region + selected pages); e4 --longlingua-file reads the contexts for its `longlingua` arm.

    .venv/bin/python scripts/longlingua_compress.py --data data/narrativeqa --stores R/nqa8b/kv \
        --reader unsloth/Meta-Llama-3.1-8B-Instruct --budgets 0.05,0.1,0.2 --out R/nqa8b/longlingua_ctx.jsonl
"""
import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from experiments.e4_text_vs_kv import legacy_cache  # noqa: E402
from ikv.data import Dataset, append_jsonl, read_jsonl  # noqa: E402
from ikv.kvstore import Store  # noqa: E402
from ikv.pages import fixed_pages  # noqa: E402
from ikv.select import fill, variable_budget  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--stores", required=True)
    ap.add_argument("--subset", default="")
    ap.add_argument("--docs", default="")
    ap.add_argument("--max-doc-tokens", type=int, default=0)
    ap.add_argument("--limit-q", type=int, default=0)
    ap.add_argument("--budgets", default="0.05,0.1,0.2")
    ap.add_argument("--tail", type=int, default=512)
    ap.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct", help="LongLLMLingua's small causal LM")
    ap.add_argument("--reader", required=True, help="the reader's tokenizer counts the budget")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    from llmlingua import PromptCompressor
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(a.reader)
    comp = PromptCompressor(model_name=a.model, device_map=a.device)
    legacy_cache(comp.model)
    ds, out = Dataset(a.data), Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    done = {(r["qid"], r["budget"]) for r in read_jsonl(out)} if out.exists() else set()
    budgets = [float(b) for b in a.budgets.split(",")]
    for d in [d for d in a.docs.split(",") if d] or ds.doc_ids():
        sdir = Path(a.stores) / d
        if not (sdir / "meta.json").exists():
            continue
        lay = Store(sdir).layout
        if a.max_doc_tokens and lay.L > a.max_doc_tokens:
            continue
        qs = ds.questions(d, a.subset or None)
        qs = qs[: a.limit_q] if a.limit_q else qs
        text = ds.doc_text(d)
        fixed = fixed_pages(lay, a.tail)
        dp = [g for g in range(lay.n_prefix_pages, lay.n_pages) if lay.page_char_range(g) is not None]
        # stripped: llmlingua asserts that the question prefix and the first chunk tokenize apart, which fails when the
        # chunk starts with whitespace that merges with the "\n\n" separator
        chunks = [text[lay.page_char_range(c[0])[0]:lay.page_char_range(c[-1])[1]].strip() for c in (dp[i:i + 8] for i in range(0, len(dp), 8))]
        chunks = [c for c in chunks if c]
        failed = 0
        for b in budgets:
            pages, _ = fill(fixed, dp, variable_budget(lay, b))      # the page count does not depend on the order
            budget_tokens = sum(1 for g in pages if lay.page_char_range(g) is not None) * lay.page_size
            for q in qs:
                if (q["qid"], b) in done:
                    continue
                t0, target, c = time.perf_counter(), budget_tokens, None
                for _ in range(2):                                     # the compressor counts its own tokens: correct once
                    try:
                        c = comp.compress_prompt(chunks, question=q["question"], target_token=target, rank_method="longllmlingua",
                                                 condition_in_question="after_condition", reorder_context="sort",
                                                 dynamic_context_compression_ratio=0.3, condition_compare=True,
                                                 context_budget="+100", concate_question=False)["compressed_prompt"]
                    except AssertionError:                             # llmlingua's prefix/tokenization check
                        break
                    got = len(tok.encode(c, add_special_tokens=False))
                    if abs(got - budget_tokens) <= 0.15 * budget_tokens:
                        break
                    target = max(64, int(target * budget_tokens / max(got, 1)))
                if c is None:
                    failed += 1
                    continue
                append_jsonl(out, dict(qid=q["qid"], doc_id=d, budget=b, ctx=c, tokens=got, budget_tokens=budget_tokens,
                                       compress_s=round(time.perf_counter() - t0, 3)))
        print(f"[{d}] {len(qs)} q x {len(budgets)} budgets, {failed} failed", flush=True)


if __name__ == "__main__":
    main()
