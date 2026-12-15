"""E4: the same content as text (re-prefilled from scratch) vs as whole-document KV pages.

Arms per question and budget b (pages chosen by the index_lexical router at budget b):
  kv        the pages' KV from the whole-document cache, true positions (as in E3)
  text      the pages' text, in document order, prefilled fresh after the fixed prefix ("Document excerpts")
  summaries the index text pipeline: router-ranked subject page texts, packed until the token count matches
            the kv arm's resident document tokens (no source text, no KV reuse)
Metrics: token-F1 vs gold, agreement with full-cache answer (from E3 rows if present), TTFT, prompt tokens.
"""
import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ikv.data import Dataset, append_jsonl, read_jsonl  # noqa: E402
from ikv.decode import greedy  # noqa: E402
from ikv.kvstore import Store, check_rope, gather_cache, load_model, prefill  # noqa: E402
from ikv.pages import fixed_pages, question_ids, stop_ids, text_prompt_ids  # noqa: E402
from ikv.routers import Index, LexicalRouter  # noqa: E402
from ikv.score import best_f1  # noqa: E402
from ikv.select import Provenance, fill, order_index, variable_budget  # noqa: E402


def key(r):
    return "|".join(str(r[k]) for k in ("qid", "arm", "budget"))


def legacy_cache(model):
    """llmlingua 0.2.2 slices and re-feeds the model's cache as a list of (key, value) per layer; transformers 5 returns
    and expects Cache objects. Convert on the way in and out of the compressor model's forward."""
    from transformers.cache_utils import Cache
    from ikv.kvstore import cache_from_tensors
    orig = model.forward

    def forward(*args, past_key_values=None, **kw):
        if past_key_values is not None and not isinstance(past_key_values, Cache):
            past_key_values = cache_from_tensors((k, v) for k, v in past_key_values)
        out = orig(*args, past_key_values=past_key_values, **kw)
        pkv = getattr(out, "past_key_values", None)
        if isinstance(pkv, Cache):
            out.past_key_values = [(layer.keys, layer.values) for layer in pkv.layers]
        return out
    model.forward = forward


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--stores", required=True)
    ap.add_argument("--run", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--dtype", default="bfloat16")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--subset", default="")
    ap.add_argument("--docs", default="")
    ap.add_argument("--limit-q", type=int, default=0)
    ap.add_argument("--budgets", default="0.05,0.1")
    ap.add_argument("--arms", default="kv,text,summaries", help="kv, text, summaries, kvrt1 (kv + the top-ranked unit re-encoded as text), lingua (LLMLingua-2 compressed document)")
    ap.add_argument("--prov-dir", default="runs/prov")
    ap.add_argument("--tail", type=int, default=512)
    ap.add_argument("--max-new", type=int, default=16)
    ap.add_argument("--flat", action="store_true", help="flat lexical search over all index leaves instead of the tree descent")
    ap.add_argument("--lingua-model", default="microsoft/llmlingua-2-xlm-roberta-large-meetingbank",
                    help="arm lingua: LLMLingua-2 compresses the whole document text to the budget rate, then prefill")
    ap.add_argument("--longlingua-model", default="Qwen/Qwen2.5-1.5B-Instruct",
                    help="arm longlingua: LongLLMLingua (question-aware; this small causal LM scores the document's 8-page "
                         "chunks against the question, then drops tokens) to the page arms' token budget, then prefill")
    ap.add_argument("--longlingua-file", default="", help="contexts precomputed by a separate compression pass (the "
                    "compressor does not fit next to an 8B reader); the arm then only prefills them")
    a = ap.parse_args()
    model, tok = load_model(a.model, a.dtype, None, a.device)
    ds, run = Dataset(a.data), Path(a.run)
    out = run / "text_vs_kv.jsonl"
    done = {key(r) for r in read_jsonl(out)}
    full_rows = {(r["qid"]): r["answer"] for r in read_jsonl(run / "fidelity.jsonl") if r.get("arm") == "full"}
    ll_ctx = {(r["qid"], r["budget"]): r["ctx"] for r in read_jsonl(a.longlingua_file)} if a.longlingua_file else {}
    stop = stop_ids(tok)
    budgets = [float(b) for b in a.budgets.split(",")]
    arms = a.arms.split(",")
    run_id = hashlib.sha1(json.dumps(dict(model=a.model, tail=a.tail), sort_keys=True).encode()).hexdigest()[:8]
    compressor = compressor_ll = None
    docs = [d for d in a.docs.split(",") if d] or ds.doc_ids()
    for doc_id in docs:
        sdir = Path(a.stores) / doc_id
        has_index = ds.has_index(doc_id)     # the text compressors (lingua, longlingua) only need the page count
        if not (sdir / "meta.json").exists() or not (has_index or set(arms) <= {"lingua", "longlingua"}):
            continue
        qs = ds.questions(doc_id, a.subset or None)
        qs = qs[: a.limit_q] if a.limit_q else qs
        st = Store(sdir)
        check_rope(model, st.meta)
        lay = st.layout
        text = ds.doc_text(doc_id)
        fixed = fixed_pages(lay, a.tail)
        index = prov = router = None
        if has_index:
            index = Index(ds.index(doc_id))
            prov = Provenance(index.entries, read_jsonl(Path(a.prov_dir) / f"{doc_id}.jsonl"))
            router = LexicalRouter(); router.prepare(index)
        full = st.cache_for_pages(range(lay.n_pages), model.dtype, a.device)[0] if any(x.startswith("kv") for x in arms) else None
        print(f"[{doc_id}] {len(qs)} q", flush=True)
        lingua_ctx = {}                      # budget -> compressed document text (one compression per document and rate)
        for q in qs:
            if router is not None:
                ranked, _ = router.rank(q["question"], hierarchical=not a.flat)
                ordered = order_index(lay, ranked, prov, "precise+refined")
            else:                            # no index: document pages in order (only their count is used)
                ranked, ordered = [], [g for g in range(lay.n_prefix_pages, lay.n_pages) if lay.page_char_range(g) is not None]
            for b in budgets:
                pages, var = fill(fixed, ordered, variable_budget(lay, b))
                doc_pages = [g for g in pages if lay.page_char_range(g) is not None]
                n_doc_tokens = len(doc_pages) * lay.page_size
                for arm in arms:
                    row = dict(run=run_id, qid=q["qid"], doc_id=doc_id, arm=arm, budget=b)
                    if key(row) in done:
                        continue
                    t0 = time.perf_counter()
                    if arm in ("kv", "kvrt1"):
                        idx = st.token_positions(pages)
                        cache = gather_cache(full, idx)
                        qtext = q["question"]
                        if arm == "kvrt1":   # same KV pages, plus the top-ranked unit's text re-encoded before the question
                            unit = next((text[s:e] for s, e in prov.intervals(ranked[0], "precise+refined")), "") if ranked else ""
                            qtext = "Most relevant code from the repository:\n" + unit.strip() + "\n\n" + qtext
                        q_ids = question_ids(tok, lay, qtext)
                        gen, timing, _, _ = greedy(model, cache, q_ids, lay.L, a.max_new, stop)
                        prompt_tokens = len(idx) + len(q_ids)
                        del cache
                    else:
                        if arm == "text":
                            parts = [text[s:e] for s, e in (lay.page_char_range(g) for g in doc_pages)]
                            ctx = "\n[...]\n".join(parts)
                        elif arm == "lingua":
                            if b not in lingua_ctx:
                                if compressor is None:
                                    from llmlingua import PromptCompressor
                                    compressor = PromptCompressor(model_name=a.lingua_model, use_llmlingua2=True, device_map=a.device)
                                # same reader-token budget as the page arms (n_doc_tokens): LLMLingua-2's rate counts its
                                # own tokens over the document only, so correct the rate up to twice; drop_consecutive
                                # keeps runs of forced newlines from eating the budget
                                n_all = lingua_ctx.setdefault("n_all", len(tok.encode(text, add_special_tokens=False)))
                                rate = min(0.99, n_doc_tokens / n_all)
                                for _ in range(3):
                                    c = compressor.compress_prompt(text, rate=rate, force_tokens=["\n"], drop_consecutive=True)["compressed_prompt"]
                                    got = len(tok.encode(c, add_special_tokens=False))
                                    if abs(got - n_doc_tokens) <= 0.1 * n_doc_tokens or rate >= 0.99:
                                        break
                                    rate = min(0.99, rate * n_doc_tokens / max(got, 1))
                                lingua_ctx[b] = c
                                print(f"  lingua @{b}: {got} tokens for a budget of {n_doc_tokens} (rate {rate:.3f})", flush=True)
                            ctx = lingua_ctx[b]
                        elif arm == "longlingua" and ll_ctx:
                            if (q["qid"], b) not in ll_ctx:
                                continue
                            ctx = ll_ctx[(q["qid"], b)]
                        elif arm == "longlingua":
                            if compressor_ll is None:
                                from llmlingua import PromptCompressor
                                compressor_ll = PromptCompressor(model_name=a.longlingua_model, device_map=a.device)
                                legacy_cache(compressor_ll.model)
                            dp = [g for g in range(lay.n_prefix_pages, lay.n_pages) if lay.page_char_range(g) is not None]
                            chunks = [text[lay.page_char_range(c[0])[0]:lay.page_char_range(c[-1])[1]]
                                      for c in (dp[i:i + 8] for i in range(0, len(dp), 8))]
                            target = n_doc_tokens
                            for _ in range(2):        # the compressor counts its own tokens: correct once
                                c = compressor_ll.compress_prompt(
                                    chunks, question=q["question"], target_token=target, rank_method="longllmlingua",
                                    condition_in_question="after_condition", reorder_context="sort",
                                    dynamic_context_compression_ratio=0.3, condition_compare=True, context_budget="+100",
                                    concate_question=False)["compressed_prompt"]
                                got = len(tok.encode(c, add_special_tokens=False))
                                if abs(got - n_doc_tokens) <= 0.15 * n_doc_tokens:
                                    break
                                target = max(64, int(target * n_doc_tokens / max(got, 1)))
                            ctx = c
                        else:   # summaries: index subject texts in rank order, token-matched to the kv arm
                            ctx, used = [], 0
                            for sid in ranked:
                                t = index.by_id[sid]["text"]
                                n = len(tok.encode(t, add_special_tokens=False))
                                if used + n > n_doc_tokens:
                                    continue
                                ctx.append(t); used += n
                                if used >= n_doc_tokens * 0.95:
                                    break
                            ctx = "\n\n".join(ctx)
                        ids = text_prompt_ids(tok, ctx, q["question"],
                                              header={"text": "Document excerpts:\n", "lingua": "Document (compressed):\n",
                                                      "longlingua": "Document (compressed):\n"}.get(arm, "Index entries:\n"))
                        tp = time.perf_counter()
                        cache = prefill(model, ids[:-1], chunk=2048)
                        gen, timing, _, _ = greedy(model, cache, ids[-1:], len(ids) - 1, a.max_new, stop)
                        timing["question_prefill_s"] = round(time.perf_counter() - tp, 4)
                        prompt_tokens = len(ids)
                        del cache
                    ans = tok.decode(gen, skip_special_tokens=True).strip()
                    row.update(answer=ans, prompt_tokens=prompt_tokens, doc_tokens=n_doc_tokens, n_pages=len(pages),
                               f1_gold=round(best_f1(ans, q["answers"]), 4), wall_s=round(time.perf_counter() - t0, 3),
                               agree_full=(float(ans.lower() == full_rows[q["qid"]].lower()) if q["qid"] in full_rows else None),
                               **timing)
                    append_jsonl(out, row); done.add(key(row))
            print(f"  {q['qid']}", flush=True)
        del full
        if a.device == "cuda":
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
