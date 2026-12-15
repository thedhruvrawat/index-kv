"""Judged accuracy of the prose runs (NarrativeQA, Llama-3.1-8B reader, local judge) per arm and budget, with
paired differences and 95% CIs clustered by document. Reads <runs>/<run>/fidelity.jsonl and judged.jsonl (the judge's
output for those rows).

    .venv/bin/python scripts/analyze_prose.py --runs runs     -> <runs>/analysis/prose_report.txt, prose_summary.json
"""
import argparse
import collections
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from experiments.report import ci  # noqa: E402

ARMS = ["full", "snapkv", "snapkv_pages", "keysum", "keysum_mean", "keysum_exact", "keysum_fullq", "keysum_fullq_mean", "keysum_2r", "embed2_pages", "embed8_pages", "rerank8_pages", "lingua", "longlingua", "quest", "draft_attn", "draft_attnq", "bm25_pages",
        "index_lexical/precise+refined", "random"]
BUDGETS = (0.02, 0.05, 0.1, 0.2)


def key(r):
    return f"{r['qid']}|{r['arm']}|{r['budget']}|{r.get('positions', 'true')}|{r.get('model', '')}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="runs")
    ap.add_argument("--run", default="nqa8b/merged")
    a = ap.parse_args()
    runs = Path(a.runs).expanduser()
    d = runs / a.run
    verdict = {}
    for line in open(d / "judged.jsonl"):
        j = json.loads(line)
        verdict[j["key"]] = j["verdict"]
    t = collections.defaultdict(dict)       # (arm, budget) -> qid -> (correct, doc)
    for line in open(d / "fidelity.jsonl"):
        r = json.loads(line)
        if r.get("positions", "true") == "true" and key(r) in verdict:
            t[(r["arm"], r["budget"])][r["qid"]] = (1.0 if verdict[key(r)] == "correct" else 0.0, r["doc_id"])
    F = t[("full", 1.0)]
    lines, out = [], {"accuracy": {}, "paired": {}}
    lines.append(f"prose: {len(F)} questions, {len({doc for _, doc in F.values()})} documents, local judge")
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
        lines.append(f"{label:56s} n={len(qs):4d}  diff {100 * m:+5.1f} [{100 * lo:+5.1f},{100 * hi:+5.1f}]  {sig}")
        out["paired"][label] = dict(n=len(qs), diff=round(100 * m, 1), lo=round(100 * lo, 1), hi=round(100 * hi, 1))

    lines.append("\n=== paired differences in judged accuracy (95% CI clustered by document)")
    for b in BUDGETS:
        p = int(100 * b)
        for arm, lab in (("snapkv", "SnapKV"), ("snapkv_pages", "SnapKV pages"), ("keysum", "key summaries"), ("quest", "Quest"),
                         ("draft_attn", "3B draft")):
            paired(f"{lab} minus full @{p}%", t.get((arm, b), {}), F)
        for other, lab in (("snapkv", "SnapKV"), ("snapkv_pages", "SnapKV pages"), ("draft_attn", "3B draft"), ("bm25_pages", "BM25 pages")):
            paired(f"key summaries minus {lab} @{p}%", t.get(("keysum", b), {}), t.get((other, b), {}))
        # key-summary diagnostic: where do the queries come from (fixed region or full cache) and what represents a page
        for arm, lab in (("keysum_mean", "fixed-region queries, mean keys"), ("keysum_exact", "fixed-region queries, exact keys"),
                         ("keysum_fullq", "full-cache queries, min/max bounds"), ("keysum_fullq_mean", "full-cache queries, mean keys"),
                         ("keysum_2r", "two-round key summaries")):
            paired(f"{lab} minus SnapKV pages @{p}%", t.get((arm, b), {}), t.get(("snapkv_pages", b), {}))
        paired(f"SnapKV pages minus SnapKV @{p}%", t.get(("snapkv_pages", b), {}), t.get(("snapkv", b), {}))
        paired(f"3B draft minus SnapKV @{p}%", t.get(("draft_attn", b), {}), t.get(("snapkv", b), {}))
        paired(f"3B draft minus SnapKV pages @{p}%", t.get(("draft_attn", b), {}), t.get(("snapkv_pages", b), {}))
        paired(f"3B draft minus BM25 pages @{p}%", t.get(("draft_attn", b), {}), t.get(("bm25_pages", b), {}))
        e2 = t.get(("embed2_pages", b), {})
        paired(f"Qwen3-Embedding pages minus full @{p}%", e2, F)
        paired(f"3B draft minus Qwen3-Embedding pages @{p}%", t.get(("draft_attn", b), {}), e2)
        paired(f"SnapKV pages minus Qwen3-Embedding pages @{p}%", t.get(("snapkv_pages", b), {}), e2)
        r8 = t.get(("rerank8_pages", b), {})
        paired(f"Qwen3 8B embed + rerank pages minus full @{p}%", r8, F)
        paired(f"3B draft minus Qwen3 8B embed + rerank pages @{p}%", t.get(("draft_attn", b), {}), r8)
        paired(f"SnapKV pages minus Qwen3 8B embed + rerank pages @{p}%", t.get(("snapkv_pages", b), {}), r8)
        paired(f"Qwen3 8B rerank minus Qwen3 8B embed only @{p}%", r8, t.get(("embed8_pages", b), {}))
        paired(f"LLMLingua-2 text minus full @{p}%", t.get(("lingua", b), {}), F)
        paired(f"3B draft minus LLMLingua-2 text @{p}%", t.get(("draft_attn", b), {}), t.get(("lingua", b), {}))
        paired(f"LongLLMLingua text minus full @{p}%", t.get(("longlingua", b), {}), F)
        paired(f"3B draft minus LongLLMLingua text @{p}%", t.get(("draft_attn", b), {}), t.get(("longlingua", b), {}))
        paired(f"Qwen3 8B embed + rerank pages minus LongLLMLingua text @{p}%", t.get(("rerank8_pages", b), {}), t.get(("longlingua", b), {}))
    (runs / "analysis").mkdir(exist_ok=True)
    (runs / "analysis" / "prose_report.txt").write_text("\n".join(lines) + "\n")
    (runs / "analysis" / "prose_summary.json").write_text(json.dumps(out, indent=1))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
