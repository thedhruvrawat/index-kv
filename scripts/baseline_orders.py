"""Page orders of the standard baselines, written as e7-style score rows (field attn_order) so e8's sparse mode can serve
them (--draft-scores): bm25 (the question's `query` over 64-token pages), tail (recency: the newest pages first) and
obsmask (agent observation masking: system prompt and issue, the agent's own turns newest first, then tool outputs).

    .venv/bin/python scripts/baseline_orders.py --data data/agent --stores R/agent14b/kv --kind bm25 --out R/agent14b/orders_bm25.jsonl
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from experiments.e3_fidelity import obsmask_order  # noqa: E402
from ikv.data import Dataset  # noqa: E402
from ikv.kvstore import Store  # noqa: E402
from ikv.pages import fixed_pages  # noqa: E402
from ikv.routers import PageRetriever  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--stores", required=True)
    ap.add_argument("--subset", default="")
    ap.add_argument("--kind", required=True, choices=["bm25", "tail", "obsmask"])
    ap.add_argument("--tail-tokens", type=int, default=512)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    ds = Dataset(a.data)
    n = 0
    with open(a.out, "w") as f:
        for d in ds.doc_ids():
            sdir = Path(a.stores) / d
            if not (sdir / "meta.json").exists():
                continue
            lay = Store(sdir).layout
            text = ds.doc_text(d)
            fixed = fixed_pages(lay, a.tail_tokens)
            r = None
            if a.kind == "bm25":
                r = PageRetriever("bm25")
                r.prepare(lay, text)
            for q in ds.questions(d, a.subset or None):
                if a.kind == "bm25":
                    order, _ = r.rank_pages(q.get("query") or q["question"])
                elif a.kind == "tail":
                    order = [g for g in range(lay.n_pages - 1, lay.n_prefix_pages - 1, -1) if g not in fixed]
                else:
                    order = obsmask_order(lay, text, fixed)
                f.write(json.dumps(dict(qid=q["qid"], doc_id=d, attn_order=[int(g) for g in order])) + "\n")
                n += 1
    print(n, "orders ->", a.out)


if __name__ == "__main__":
    main()
