"""Accuracy per arm and budget for the code benchmarks with exact scoring (LongCodeBench QA: mc; Long Code Arena
completion: em, es), with 95% CIs clustered by repository context and
paired differences on the same questions.

    .venv/bin/python scripts/analyze_lcb.py --runs runs        -> <runs>/analysis/lcb_report.txt, lcb_summary.json
"""
import argparse
import collections
import glob
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from experiments.report import ci  # noqa: E402

ARMS = ["full", "index_embedding_flat/precise", "index_embedding2_flat/precise", "index_lexical_flat/precise", "refs/precise", "draft_attn", "d15_attn", "d05_attn", "dquote_attn", "dletter_attn",
        "keysum", "d15g8_attn", "d15g16_attn", "snapkv_pages", "snapkv", "quest", "embed8_pages", "rerank8_pages", "embed2_pages", "embed_pages", "bm25_pages", "lingua", "random"]
BUDGETS = (0.0, 0.05, 0.1, 0.2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="runs")
    ap.add_argument("--glob", default="lcb7b/*/fidelity.jsonl")
    ap.add_argument("--block-glob", default="lcb7b_block/fidelity.jsonl", help="per-file KV run, compared with the whole context")
    ap.add_argument("--metric", default="mc", help="row field scored as correct (mc, em) or averaged (es)")
    ap.add_argument("--name", default="lcb", help="report name: <runs>/analysis/<name>_report.txt")
    ap.add_argument("--title", default="LongCodeBench QA")
    a = ap.parse_args()
    runs = Path(a.runs).expanduser()

    def load(pattern):
        t = collections.defaultdict(dict)    # (arm, budget) -> qid -> (correct, doc)
        for f in sorted(glob.glob(str(runs / pattern))):
            for line in open(f):
                r = json.loads(line)
                if r.get(a.metric) is not None and r.get("positions", "true") == "true":
                    t[(r["arm"], r["budget"])].setdefault(r["qid"], (r[a.metric], r["doc_id"]))
        return t
    t, tb = load(a.glob), load(a.block_glob)
    F = t[("full", 1.0)]
    lines, out = [], {"accuracy": {}, "paired": {}}
    lines.append(f"{a.title} ({a.metric}): {len(F)} questions, {len({d for _, d in F.values()})} repository contexts")
    lines.append(f"{'arm':32s} " + " ".join(f"{int(100 * b):>13d}%" for b in BUDGETS))
    for arm in ARMS:
        cells = []
        for b in ((1.0,) if arm == "full" else BUDGETS):
            x = t.get((arm, b))
            if not x:
                cells.append(f"{'--':>14s}")
                continue
            qs = sorted(x)
            m, lo, hi = ci([x[q][0] for q in qs], [x[q][1] for q in qs])
            cells.append(f"{100 * m:5.1f} (n={len(qs):3d})")
            out["accuracy"][f"{arm}@{b}"] = dict(n=len(qs), acc=round(100 * m, 1), lo=round(100 * lo, 1), hi=round(100 * hi, 1))
        lines.append(f"{arm:32s} " + " ".join(cells))

    def paired(label, x, y):
        qs = sorted(set(x) & set(y))
        if len(qs) < 10:
            return
        m, lo, hi = ci([x[q][0] - y[q][0] for q in qs], [x[q][1] for q in qs])
        sig = "significant" if (lo > 0 or hi < 0) else "not significant"
        lines.append(f"{label:52s} n={len(qs):4d}  diff {100 * m:+5.1f} [{100 * lo:+5.1f},{100 * hi:+5.1f}]  {sig}")
        out["paired"][label] = dict(n=len(qs), diff=round(100 * m, 1), lo=round(100 * lo, 1), hi=round(100 * hi, 1))

    lines.append("\n=== paired differences in accuracy (95% CI clustered by repository context)")
    idx = "index_embedding_flat/precise"
    for b in BUDGETS[1:]:
        p = int(100 * b)
        for arm, lab in ((idx, "symbol index"), ("draft_attn", "3B draft"), ("d15_attn", "1.5B draft"), ("dquote_attn", "3B draft (quotes)"), ("keysum", "key summaries"), ("snapkv_pages", "SnapKV pages"),
                         ("snapkv", "SnapKV"), ("quest", "Quest"), ("bm25_pages", "BM25 pages")):
            paired(f"{lab} minus full @{p}%", t.get((arm, b), {}), F)
        for other, lab in (("draft_attn", "3B draft"), ("snapkv", "SnapKV"), ("snapkv_pages", "SnapKV pages"), ("keysum", "key summaries"), ("quest", "Quest"), ("bm25_pages", "BM25 pages"),
                           ("embed_pages", "embedding pages"), ("random", "random")):
            paired(f"symbol index minus {lab} @{p}%", t.get((idx, b), {}), t.get((other, b), {}))
        paired(f"3B draft (quotes) minus 3B draft (letter) @{p}%", t.get(("dquote_attn", b), {}), t.get(("dletter_attn", b), {}))
        for other, lab in (("snapkv_pages", "SnapKV pages"), ("snapkv", "SnapKV"), ("quest", "Quest"), ("bm25_pages", "BM25 pages")):
            paired(f"3B draft minus {lab} @{p}%", t.get(("draft_attn", b), {}), t.get((other, b), {}))
        paired(f"1.5B draft minus 3B draft @{p}%", t.get(("d15_attn", b), {}), t.get(("draft_attn", b), {}))
        e2 = t.get(("embed2_pages", b), {})
        paired(f"Qwen3-Embedding pages minus full @{p}%", e2, F)
        paired(f"3B draft minus Qwen3-Embedding pages @{p}%", t.get(("draft_attn", b), {}), e2)
        paired(f"symbol index (Qwen3-Embedding) minus full @{p}%", t.get(("index_embedding2_flat/precise", b), {}), F)
        paired(f"3B draft minus symbol index (Qwen3-Embedding) @{p}%", t.get(("draft_attn", b), {}), t.get(("index_embedding2_flat/precise", b), {}))
        for g in (8, 16):
            dg = t.get((f"d15g{g}_attn", b), {})
            paired(f"1.5B draft with {g} generated tokens minus full @{p}%", dg, F)
            paired(f"1.5B draft with {g} minus 48 generated tokens @{p}%", dg, t.get(("d15_attn", b), {}))
        r8 = t.get(("rerank8_pages", b), {})
        paired(f"Qwen3 8B embed + rerank pages minus full @{p}%", r8, F)
        paired(f"3B draft minus Qwen3 8B embed + rerank pages @{p}%", t.get(("draft_attn", b), {}), r8)
        paired(f"Qwen3 8B rerank minus BM25 pages @{p}%", r8, t.get(("bm25_pages", b), {}))
        paired(f"LLMLingua-2 text minus full @{p}%", t.get(("lingua", b), {}), F)
        paired(f"3B draft minus LLMLingua-2 text @{p}%", t.get(("draft_attn", b), {}), t.get(("lingua", b), {}))
        paired(f"0.5B draft minus 3B draft @{p}%", t.get(("d05_attn", b), {}), t.get(("draft_attn", b), {}))
        paired(f"0.5B draft minus full @{p}%", t.get(("d05_attn", b), {}), F)
    paired("full minus fixed region only", F, t.get(("random", 0.0), {}))
    if tb:
        lines.append("\n=== per-file KV (each file attends to the prompt prefix and itself) vs the whole-context cache")
        paired("per-file full minus whole-context full", tb.get(("full", 1.0), {}), F)
        for b in BUDGETS[1:]:
            p = int(100 * b)
            for arm, lab in ((idx, "symbol index"), ("bm25_pages", "BM25 pages"), ("draft_attn", "3B draft")):
                paired(f"per-file {lab} minus whole-context {lab} @{p}%", tb.get((arm, b), {}), t.get((arm, b), {}))
            paired(f"per-file symbol index @{p}% minus whole-context full", tb.get((idx, b), {}), F)
            paired(f"per-file 3B draft @{p}% minus whole-context full", tb.get(("draft_attn", b), {}), F)
    (runs / "analysis").mkdir(exist_ok=True)
    (runs / "analysis" / f"{a.name}_report.txt").write_text("\n".join(lines) + "\n")
    (runs / "analysis" / f"{a.name}_summary.json").write_text(json.dumps(out, indent=1))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
