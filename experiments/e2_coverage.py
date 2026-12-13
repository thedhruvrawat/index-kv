"""E2: evidence coverage vs budget for every selector, without running a model.

python experiments/e2_coverage.py --data data/repoqa --run runs/repoqa --selectors index_lexical,index_embedding,bm25_pages,embed_pages,random
Writes runs/<run>/coverage.jsonl (one row per question x selector x budget) and coverage_summary.json.
"""
import argparse
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ikv.data import Dataset, dump_json, read_jsonl, write_jsonl  # noqa: E402
from ikv.pages import build_layout, fixed_pages  # noqa: E402
from ikv.routers import EmbeddingRouter, Index, LexicalRouter, PageRetriever  # noqa: E402
from ikv.select import Provenance, coverage, fill, fuse_orders, order_index, order_random, order_spans, variable_budget  # noqa: E402
from ikv.sentences import sentence_units  # noqa: E402

PROV_MODES = ["precise", "precise+refined", "all"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--run", required=True)
    ap.add_argument("--tokenizer", default="meta-llama/Llama-3.2-1B-Instruct")
    ap.add_argument("--selectors", default="index_lexical,index_embedding,bm25_pages,embed_pages,random")
    ap.add_argument("--budgets", default="0.02,0.05,0.1,0.2")
    ap.add_argument("--prov-modes", default=",".join(PROV_MODES))
    ap.add_argument("--prov-method", default="lexical")
    ap.add_argument("--subset", default="")
    ap.add_argument("--docs", default="")
    ap.add_argument("--beam", type=int, default=3)
    ap.add_argument("--tail", type=int, default=512)
    ap.add_argument("--page-size", type=int, default=64)
    ap.add_argument("--embed-model", default="BAAI/bge-small-en-v1.5")
    a = ap.parse_args()
    ds = Dataset(a.data)
    run = Path(a.run)
    run.mkdir(parents=True, exist_ok=True)
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(a.tokenizer)
    selectors = a.selectors.split(",")
    budgets = [float(b) for b in a.budgets.split(",")]
    evid = ds.evidence()
    encoder = None
    if any(s in ("index_embedding", "embed_pages") for s in selectors):
        import torch
        from sentence_transformers import SentenceTransformer
        torch.set_num_threads(4)
        encoder = SentenceTransformer(a.embed_model, device="cpu")
    docs = [d for d in a.docs.split(",") if d] or ds.doc_ids()
    out_rows = []
    for doc_id in docs:
        qs = [q for q in ds.questions(doc_id, a.subset or None) if q["qid"] in evid]
        if not qs:
            continue
        text = ds.doc_text(doc_id)
        lay = build_layout(tok, text, a.page_size)
        fixed = fixed_pages(lay, a.tail)
        has_index = ds.has_index(doc_id)
        index = Index(ds.index(doc_id)) if has_index else None
        prov_rows = read_jsonl(run / "prov" / f"{doc_id}.jsonl") if has_index else []
        prov = Provenance(index.entries, prov_rows, method=a.prov_method) if has_index else None
        routers, retrievers = {}, {}
        t_prep = {}
        need = list(selectors) + (["index_lexical", "bm25_pages"] if "hybrid" in selectors else [])
        for s in dict.fromkeys(need):
            t0 = time.perf_counter()
            if s == "index_lexical" and has_index:
                routers[s] = LexicalRouter(); routers[s].prepare(index)
            elif s == "index_embedding" and has_index:
                routers[s] = EmbeddingRouter(a.embed_model, encoder); routers[s].prepare(index)
            elif s == "bm25_pages":
                retrievers[s] = PageRetriever("bm25"); retrievers[s].prepare(lay, text)
            elif s == "embed_pages":
                retrievers[s] = PageRetriever("embed", a.embed_model, encoder); retrievers[s].prepare(lay, text)
            elif s == "bm25_units":
                retrievers[s] = PageRetriever("bm25", unit="unit"); retrievers[s].prepare(lay, text, sentence_units(text))
            elif s == "embed_units":
                retrievers[s] = PageRetriever("embed", a.embed_model, encoder, unit="unit"); retrievers[s].prepare(lay, text, sentence_units(text))
            t_prep[s] = time.perf_counter() - t0
        print(f"[{doc_id}] {len(qs)} q, {lay.n_doc_pages} doc pages, {len(fixed)} fixed; prep " +
              " ".join(f"{k}={v:.1f}s" for k, v in t_prep.items()), flush=True)
        for q in qs:
            spans = evid[q["qid"]]["spans"]
            base = dict(qid=q["qid"], doc_id=doc_id, n_doc_pages=lay.n_doc_pages, n_fixed=len(fixed),
                        evidence_tokens=sum(lay.char_span_to_doc_tokens(s, e)[1] - lay.char_span_to_doc_tokens(s, e)[0] for s, e in spans),
                        fixed_cov=round(coverage(lay, fixed, spans), 4))
            orders = {}
            for s in selectors:
                if s in routers:
                    ranked, rt = routers[s].rank(q["question"], beam=a.beam)
                    for mode in a.prov_modes.split(","):
                        orders[f"{s}/{mode}"] = (order_index(lay, ranked, prov, mode), rt)
                    ranked_flat, rt2 = routers[s].rank(q["question"], hierarchical=False)
                    orders[f"{s}_flat/precise+refined"] = (order_index(lay, ranked_flat, prov, "precise+refined"), rt2)
                elif s in retrievers:
                    orders[s] = retrievers[s].rank_pages(q["question"])
                elif s == "random":
                    orders[s] = (order_random(lay, fixed, q["qid"]), 0.0)
                elif s == "hybrid" and "index_lexical" in routers and "bm25_pages" in retrievers:
                    ranked, rt = routers["index_lexical"].rank(q["question"], beam=a.beam)
                    o2, rt2 = retrievers["bm25_pages"].rank_pages(q["question"])
                    orders[s] = (fuse_orders([order_index(lay, ranked, prov, "precise+refined"), o2]), rt + rt2)
                elif s == "oracle":
                    orders[s] = (order_spans(lay, spans), 0.0)
            for name, (ordered, rt) in orders.items():
                for b in budgets:
                    nb = variable_budget(lay, b)
                    pages, var = fill(fixed, ordered, nb)
                    row = dict(base, selector=name, budget=b, n_var=len(var), n_pages=len(pages),
                               kv_frac=round(len(pages) / lay.n_pages, 4), cov=round(coverage(lay, pages, spans), 4),
                               route_s=round(rt, 4))
                    out_rows.append(row)
        write_jsonl(run / "coverage.jsonl", out_rows)      # checkpoint after every document
    write_jsonl(run / "coverage.jsonl", out_rows)
    # summary: mean coverage by selector x budget, plus share of questions fully covered
    agg = defaultdict(list)
    for r in out_rows:
        agg[(r["selector"], r["budget"])].append(r["cov"])
    summ = {f"{s}@{b}": dict(n=len(v), mean_cov=round(float(np.mean(v)), 4), full=round(float(np.mean([x >= 0.999 for x in v])), 4),
                            any=round(float(np.mean([x > 0 for x in v])), 4)) for (s, b), v in sorted(agg.items())}
    fixed_only = [r["fixed_cov"] for r in out_rows if r["selector"] == out_rows[0]["selector"] and r["budget"] == budgets[0]]
    summ["fixed_only"] = dict(n=len(fixed_only), mean_cov=round(float(np.mean(fixed_only)), 4),
                              full=round(float(np.mean([x >= 0.999 for x in fixed_only])), 4))
    dump_json(run / "coverage_summary.json", summ)
    print(f"{'selector':40s} {'budget':>6s} {'n':>5s} {'mean':>6s} {'full':>6s} {'any':>6s}")
    for k, v in summ.items():
        if k == "fixed_only":
            print(f"{'fixed regions only':40s} {'-':>6s} {v['n']:5d} {v['mean_cov']:6.3f} {v['full']:6.3f}")
        else:
            s, b = k.rsplit("@", 1)
            print(f"{s:40s} {b:>6s} {v['n']:5d} {v['mean_cov']:6.3f} {v['full']:6.3f} {v['any']:6.3f}")


if __name__ == "__main__":
    main()
