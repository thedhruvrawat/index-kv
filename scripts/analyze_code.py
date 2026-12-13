"""Code (RepoQA) analysis.

Reads every code run under R and writes R/analysis/code_report.txt and code_summary.json:
  1. per experiment, arm and budget: n, pass at 0.8 and 0.5 similarity, exact copy (similarity 1.0), mean similarity,
     each with a 95% bootstrap interval clustered by repository, and the ratio to the full cache on the same questions
  2. paired differences with clustered intervals: symbol index vs SnapKV, symbol index vs BM25 pages, 3B draft vs full,
     symbol index vs full (whole-context stores), and per-file vs whole-context stores for the same arm
  3. breakdowns of pass@0.8 at 10% by language and by context length (tertiles)
python scripts/analyze_code.py --runs runs
"""
import argparse
import glob
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from experiments.report import ci  # noqa: E402

EXPERIMENTS = {  # name -> glob of fidelity files (relative to runs)
    "whole-context 7B": ["code7b/s[0-9]/fidelity.jsonl", "code7b/quest_s[0-9]/fidelity.jsonl"],
    "per-file KV 7B": ["code7b_block/s[0-9]/fidelity.jsonl"],
    "1.5B draft on 7B": ["code7b/d15_s[0-9]/fidelity.jsonl"],
    "positions ablation 7B": ["code7b/ablate/fidelity.jsonl"],
    "page size 32": ["code7b_p32/fidelity.jsonl"],
    "page size 128": ["code7b_p128/fidelity.jsonl"],
    "Llama-3.1-8B": ["codellama/fidelity.jsonl"],
    "Llama-3.1-8B per-file KV": ["codellama_block/fidelity.jsonl"],
    "3B reader": ["code3b_reader/s[0-9]/fidelity.jsonl"],
}


def load(runs, pats):
    rows = []
    for pat in pats:
        for f in sorted(glob.glob(str(runs / pat))):
            rows += [json.loads(l) for l in open(f) if l.strip()]
    return rows


def table(rows):
    """(arm, budget, positions) -> {qid: row}; first row per key wins (shards may repeat the full arm)."""
    t = defaultdict(dict)
    for r in rows:
        if r.get("code_sim") is None:
            continue
        t[(r["arm"], r["budget"], r.get("positions", "true"))].setdefault(r["qid"], r)
    return t


def stat(vals, docs):
    m, lo, hi = ci(vals, docs)
    return round(100 * m, 1), round(100 * lo, 1), round(100 * hi, 1)


def summarize(name, rows, out, lines):
    t = table(rows)
    full = t.get(("full", 1.0, "true"), {})
    lines.append(f"\n=== {name}: {len(full)} questions with a full-cache answer")
    lines.append(f"{'arm':32s} {'budget':>6s} {'pos':>8s} {'n':>4s} {'pass@0.8 [95% CI]':>22s} {'pass@0.5':>9s} "
                 f"{'exact':>6s} {'mean sim':>9s} {'ratio to full':>13s}")
    res = {}
    for (arm, b, pos), qs in sorted(t.items(), key=lambda kv: (kv[0][0] != "full", kv[0][1], kv[0][0])):
        ids = sorted(qs)
        docs = [qs[q]["doc_id"] for q in ids]
        sims = [qs[q]["code_sim"] for q in ids]
        p8 = stat([float(s >= 0.8) for s in sims], docs)
        p5 = stat([float(s >= 0.5) for s in sims], docs)
        ex = stat([float(s >= 0.999) for s in sims], docs)
        ms = stat(sims, docs)
        common = [q for q in ids if q in full]
        ratio = None
        if common and arm != "full":
            pa = np.mean([qs[q]["code_sim"] >= 0.8 for q in common]); pf = np.mean([full[q]["code_sim"] >= 0.8 for q in common])
            ratio = round(float(pa / pf), 3) if pf > 0 else None
        res[f"{arm}|{b}|{pos}"] = dict(n=len(ids), pass08=p8, pass05=p5, exact=ex, mean_sim=ms, ratio_to_full=ratio)
        lines.append(f"{arm:32s} {b:6} {pos:>8s} {len(ids):4d} {p8[0]:6.1f} [{p8[1]:5.1f},{p8[2]:5.1f}] {p5[0]:9.1f} "
                     f"{ex[0]:6.1f} {ms[0]:9.1f} {'' if ratio is None else ratio:>13}")
    out[name] = res
    return t


def paired(lines, out, label, a, b):
    """a, b: {qid: row}. Clustered CI of the difference in pass@0.8 (a minus b) on common questions."""
    common = sorted(set(a) & set(b))
    if len(common) < 10:
        return
    d = [float(a[q]["code_sim"] >= 0.8) - float(b[q]["code_sim"] >= 0.8) for q in common]
    m, lo, hi = ci(d, [a[q]["doc_id"] for q in common])
    sig = "significant" if (lo > 0 or hi < 0) else "not significant"
    lines.append(f"{label:58s} n={len(common):4d}  diff {100*m:+5.1f} [{100*lo:+5.1f},{100*hi:+5.1f}]  {sig}")
    out.setdefault("paired", {})[label] = dict(n=len(common), diff=round(100 * m, 1), lo=round(100 * lo, 1), hi=round(100 * hi, 1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="runs")
    a = ap.parse_args()
    runs = Path(a.runs).expanduser()
    out, lines, tabs = {}, [], {}
    for name, pats in EXPERIMENTS.items():
        rows = load(runs, pats)
        if rows:
            tabs[name] = summarize(name, rows, out, lines)
    w = tabs.get("whole-context 7B")
    if w:
        lines.append("\n=== paired differences in pass@0.8 (95% CI clustered by repository)")
        F = w.get(("full", 1.0, "true"), {})
        for b in (0.02, 0.05, 0.1, 0.2):
            idx = w.get(("index_embedding_flat/precise", b, "true"), {})
            for other, lab in (("snapkv", "SnapKV"), ("bm25_pages", "BM25 pages"), ("embed_pages", "embedding pages"), ("quest", "Quest")):
                paired(lines, out, f"symbol index minus {lab} @{int(100*b)}%", idx, w.get((other, b, "true"), {}))
            paired(lines, out, f"symbol index minus full @{int(100*b)}%", idx, F)
            paired(lines, out, f"3B draft minus full @{int(100*b)}%", w.get(("draft_attn", b, "true"), {}), F)
            paired(lines, out, f"Quest minus full @{int(100*b)}%", w.get(("quest", b, "true"), {}), F)
            # SnapKV's own scores turned into whole pages: separates page granularity from who chooses
            sp = w.get(("snapkv_pages", b, "true"), {})
            paired(lines, out, f"SnapKV pages minus SnapKV @{int(100*b)}%", sp, w.get(("snapkv", b, "true"), {}))
            paired(lines, out, f"symbol index minus SnapKV pages @{int(100*b)}%", idx, sp)
            paired(lines, out, f"3B draft minus SnapKV pages @{int(100*b)}%", w.get(("draft_attn", b, "true"), {}), sp)
            ksum = w.get(("keysum", b, "true"), {})
            paired(lines, out, f"key summaries minus full @{int(100*b)}%", ksum, F)
            paired(lines, out, f"key summaries minus SnapKV pages @{int(100*b)}%", ksum, sp)
            paired(lines, out, f"symbol index minus key summaries @{int(100*b)}%", idx, ksum)
            e2p, e2i = w.get(("embed2_pages", b, "true"), {}), w.get(("index_embedding2_flat/precise", b, "true"), {})
            paired(lines, out, f"Qwen3-Embedding pages minus full @{int(100*b)}%", e2p, F)
            paired(lines, out, f"symbol index minus Qwen3-Embedding pages @{int(100*b)}%", idx, e2p)
            paired(lines, out, f"symbol index (Qwen3-Embedding) minus full @{int(100*b)}%", e2i, F)
            paired(lines, out, f"symbol index (Qwen3-Embedding) minus symbol index (bge) @{int(100*b)}%", e2i, idx)
        blk = tabs.get("per-file KV 7B")
        if blk:
            for arm in ("full", "index_embedding_flat/precise", "draft_attn", "bm25_pages"):
                for b in ((1.0,) if arm == "full" else (0.05, 0.1, 0.2)):
                    paired(lines, out, f"per-file minus whole-context, {arm} @{int(100*b)}%",
                           blk.get((arm, b, "true"), {}), w.get((arm, b, "true"), {}))
            for b in (0.05, 0.1, 0.2):
                paired(lines, out, f"per-file symbol index @{int(100*b)}% minus whole-context full cache",
                       blk.get(("index_embedding_flat/precise", b, "true"), {}), F)
        lw, lb = tabs.get("Llama-3.1-8B"), tabs.get("Llama-3.1-8B per-file KV")
        if lw:
            for b in (0.1, 0.2):
                li = lw.get(("index_embedding_flat/precise", b, "true"), {})
                for other, lab in (("snapkv", "SnapKV"), ("bm25_pages", "BM25 pages")):
                    paired(lines, out, f"Llama symbol index minus {lab} @{int(100*b)}%", li, lw.get((other, b, "true"), {}))
                paired(lines, out, f"Llama symbol index minus full @{int(100*b)}%", li, lw.get(("full", 1.0, "true"), {}))
        if lw and lb:
            LF = lw.get(("full", 1.0, "true"), {})
            for arm, b in (("full", 1.0), ("index_embedding_flat/precise", 0.1), ("bm25_pages", 0.1)):
                paired(lines, out, f"Llama per-file minus whole-context, {arm} @{int(100*b)}%",
                       lb.get((arm, b, "true"), {}), lw.get((arm, b, "true"), {}))
            paired(lines, out, "Llama per-file symbol index @10% minus whole-context full cache",
                   lb.get(("index_embedding_flat/precise", 0.1, "true"), {}), LF)
            # pooled over both model families: question ids are prefixed per model, clusters stay repositories
            blk7 = tabs.get("per-file KV 7B")
            if blk7:
                def pool(pairs):
                    a, b = {}, {}
                    for tag, x, y in pairs:
                        for q in set(x) & set(y):
                            a[f"{tag}:{q}"], b[f"{tag}:{q}"] = x[q], y[q]
                    return a, b
                for arm, b_, ref in (("index_embedding_flat/precise", 0.1, "same arm"), ("full", 1.0, "same arm"),
                                     ("index_embedding_flat/precise", 0.1, "full cache")):
                    ra = ("full", 1.0, "true") if ref == "full cache" else (arm, b_, "true")
                    a, b = pool([("qwen", blk7.get((arm, b_, "true"), {}), w.get(ra, {})),
                                 ("llama", lb.get((arm, b_, "true"), {}), lw.get(ra, {}))])
                    paired(lines, out, f"POOLED per-file {arm} @{int(100*b_)}% minus whole-context {ref}", a, b)
        # breakdowns at 10%
        L = {}
        for f in glob.glob(str(runs / "code7b/s[0-9]/prefill_summary.jsonl")):
            for l in open(f):
                r = json.loads(l); L[r["doc_id"]] = r.get("L")
        lines.append("\n=== pass@0.8 at 10% by language and by context length (whole-context 7B)")
        arms = ["full", "index_embedding_flat/precise", "draft_attn", "snapkv", "bm25_pages", "embed_pages"]
        groups = {}
        for arm in arms:
            qs = w.get((arm, 1.0 if arm == "full" else 0.1, "true"), {})
            for q, r in qs.items():
                groups.setdefault(("lang", r["doc_id"].split("__")[0]), {}).setdefault(arm, []).append(r)
        lens = sorted({L[d] for d in L if L[d]})
        if lens:
            t1, t2 = np.percentile(lens, [33.3, 66.7])
            def lb(x): return "short" if x <= t1 else ("medium" if x <= t2 else "long")
            for arm in arms:
                qs = w.get((arm, 1.0 if arm == "full" else 0.1, "true"), {})
                for q, r in qs.items():
                    if L.get(r["doc_id"]):
                        groups.setdefault(("length", lb(L[r["doc_id"]])), {}).setdefault(arm, []).append(r)
        lines.append(f"{'group':22s} " + " ".join(f"{x.split('/')[0][:14]:>15s}" for x in arms))
        bd = {}
        for g in sorted(k for k in groups if k[0] in ("lang", "length")):
            cells = []
            for arm in arms:
                rs = groups[g].get(arm, [])
                v = round(100 * float(np.mean([r["code_sim"] >= 0.8 for r in rs])), 1) if rs else None
                cells.append(f"{'' if v is None else v:>15}")
                bd.setdefault(f"{g[0]}:{g[1]}", {})[arm] = v
            lines.append(f"{g[0] + ' ' + g[1]:22s} " + " ".join(cells))
        out["breakdowns"] = bd
    # text vs KV on code: e4 rows carry answers only, so score them here against the gold functions
    for tag, pats in (("ablation subset, tree descent", ["code7b/ablate/text_vs_kv.jsonl"]),
                      ("all repositories, flat symbol index", ["code7b/e4/s[0-9]/text_vs_kv.jsonl"])):
      tv = load(runs, pats)
      if tv:
        from ikv.score import code_similarity
        gold = {}
        for l in open(Path(__file__).resolve().parents[1] / "data/repoqa/questions.jsonl"):
            q = json.loads(l); gold[q["qid"]] = q["answers"]
        by = defaultdict(dict)
        for r in tv:
            if r["qid"] in gold:
                r["code_sim"] = max(code_similarity(r["answer"], g) for g in gold[r["qid"]])
                by[(r["arm"], r["budget"])].setdefault(r["qid"], r)
        lines.append(f"\n=== text vs KV on code, {tag} (same selected pages; KV keeps original positions, text is re-prefilled)")
        for (arm, b), qs in sorted(by.items()):
            ids = sorted(qs); docs = [qs[q]["doc_id"] for q in ids]
            p8 = stat([float(qs[q]["code_sim"] >= 0.8) for q in ids], docs)
            ttft = float(np.median([qs[q]["question_prefill_s"] for q in ids]))
            lines.append(f"{arm:6s} @{int(100*b):2d}%  n={len(ids):3d}  pass@0.8 {p8[0]:5.1f} [{p8[1]:5.1f},{p8[2]:5.1f}]  median TTFT {1000*ttft:7.1f} ms")
            out.setdefault("text_vs_kv", {}).setdefault(tag, {})[f"{arm}|{b}"] = dict(n=len(ids), pass08=p8, ttft_ms=round(1000 * ttft, 1))
        for b in sorted({b for _, b in by}):
            paired(lines, out, f"KV minus text @{int(100*b)}% ({tag})", by.get(("kv", b), {}), by.get(("text", b), {}))
            paired(lines, out, f"KV + top unit as text minus text @{int(100*b)}% ({tag})", by.get(("kvrt1", b), {}), by.get(("text", b), {}))
            paired(lines, out, f"KV + top unit as text minus KV @{int(100*b)}% ({tag})", by.get(("kvrt1", b), {}), by.get(("kv", b), {}))
    od = runs / "analysis"; od.mkdir(parents=True, exist_ok=True)
    (od / "code_summary.json").write_text(json.dumps(out, indent=1))
    (od / "code_report.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
