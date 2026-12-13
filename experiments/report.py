"""Paper tables from a GPU run: judge accuracy, fidelity, bytes, per arm x budget (document-clustered CIs).

python experiments/report.py --run runs/<run> [--positions true] [--prov precise+refined] [--out <run>/report.md]
Reads <run>/fidelity.jsonl, <run>/judged.jsonl (optional), <run>/text_vs_kv.jsonl (optional), <run>/judged_text_vs_kv.jsonl.
"""
import argparse
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ikv.data import read_jsonl  # noqa: E402


def ci(vals, docs, reps=1000, seed=0):
    by = defaultdict(list)
    for v, d in zip(vals, docs):
        by[d].append(v)
    keys = list(by)
    if len(keys) < 2:
        return float(np.mean(vals)), float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    ms = []
    for _ in range(reps):
        pick = rng.choice(len(keys), len(keys), replace=True)
        ms.append(np.mean([x for i in pick for x in by[keys[i]]]))
    return float(np.mean(vals)), float(np.percentile(ms, 2.5)), float(np.percentile(ms, 97.5))


def fmt(m, lo, hi, pct=True):
    if pct:
        return f"{100*m:.1f} [{100*lo:.0f},{100*hi:.0f}]" if not np.isnan(lo) else f"{100*m:.1f}"
    return f"{m:.3f} [{lo:.2f},{hi:.2f}]" if not np.isnan(lo) else f"{m:.3f}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--positions", default="true")
    ap.add_argument("--prov", default="precise+refined")
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    run = Path(a.run)
    rows = read_jsonl(run / "fidelity.jsonl")
    judged = {r["key"]: r for r in read_jsonl(run / "judged.jsonl")}
    model = rows[0].get("model", "") if rows else ""

    def jkey(r):
        return f"{r['qid']}|{r['arm']}|{r['budget']}|{r.get('positions', 'true')}|{r.get('model', '')}"

    groups = defaultdict(list)
    for r in rows:
        if r["arm"] != "full" and r.get("positions", "true") != a.positions:
            continue
        if "/" in r["arm"] and not r["arm"].endswith("/" + a.prov):
            continue
        groups[(r["arm"], r["budget"])].append(r)
    lines = [f"# {run.name} ({model})", "", f"questions: {len({r['qid'] for r in rows})}, docs: {len({r['doc_id'] for r in rows})}, judged rows: {len(judged)}", "",
             "| arm | budget | n | judge acc | F1 gold | agree 1st tok | F1 vs full | KL first | lp full ans | ev cov | KV frac | MiB/tok |",
             "|---|---:|---:|---|---|---|---|---|---|---|---:|---:|"]
    for (arm, b), rs in sorted(groups.items(), key=lambda kv: (kv[0][0] != "full", kv[0][0], kv[0][1])):
        docs = [r["doc_id"] for r in rs]
        jv = [(1.0 if judged[jkey(r)]["verdict"] == "correct" else 0.0) for r in rs if jkey(r) in judged]
        jd = [r["doc_id"] for r in rs if jkey(r) in judged]
        cells = [arm, f"{b:g}", str(len(rs)),
                 fmt(*ci(jv, jd)) if jv else "-",
                 fmt(*ci([r["f1_gold"] for r in rs], docs)),
                 fmt(*ci([r.get("agree_first", 1.0) for r in rs], docs)) if arm != "full" else "-",
                 fmt(*ci([r.get("f1_vs_full", 1.0) for r in rs], docs)) if arm != "full" else "-",
                 fmt(*ci([r["kl_first"] for r in rs if r.get("kl_first") is not None], [r["doc_id"] for r in rs if r.get("kl_first") is not None]), pct=False) if arm != "full" else "-",
                 fmt(*ci([r["lp_full_answer"] for r in rs if r.get("lp_full_answer") is not None],
                         [r["doc_id"] for r in rs if r.get("lp_full_answer") is not None]), pct=False)
                 if arm != "full" and any(r.get("lp_full_answer") is not None for r in rs) else "-",
                 fmt(*ci([r["evidence_cov"] for r in rs if r.get("evidence_cov") is not None],
                         [r["doc_id"] for r in rs if r.get("evidence_cov") is not None])) if any(r.get("evidence_cov") is not None for r in rs) else "-",
                 f"{np.mean([r['kv_frac'] for r in rs]):.3f}", f"{np.mean([r['doc_kv_bytes_per_token'] for r in rs]) / 2**20:.0f}"]
        lines.append("| " + " | ".join(cells) + " |")
    full = [r for r in rows if r["arm"] == "full"]
    if full and "attn_gen_pages_for_50" in full[0]:
        lines += ["", f"attention over document pages (full cache): pages for 50% of generation mass median {np.median([r['attn_gen_pages_for_50'] for r in full]):.0f}, "
                  f"for 90%: {np.median([r['attn_gen_pages_for_90'] for r in full]):.0f}; fixed-region share {np.mean([r['attn_gen_fixed_share'] for r in full]):.2f}; "
                  f"full-cache TTFT {np.median([r['question_prefill_s'] for r in full])*1000:.0f} ms, decode {np.median([r['decode_s_per_token'] for r in full])*1000:.1f} ms/tok"]
    tv = read_jsonl(run / "text_vs_kv.jsonl")
    if tv:
        jt = {r["key"]: r for r in read_jsonl(run / "judged_text_vs_kv.jsonl")}
        lines += ["", "## E4 same content as text vs KV", "", "| arm | budget | n | judge acc | F1 gold | agree full | prompt tok | TTFT ms |", "|---|---:|---:|---|---|---|---:|---:|"]
        g = defaultdict(list)
        for r in tv:
            g[(r["arm"], r["budget"])].append(r)
        for (arm, b), rs in sorted(g.items()):
            docs = [r["doc_id"] for r in rs]
            k = [f"{r['qid']}|{r['arm']}|{r['budget']}|true|" for r in rs]
            jv = [(1.0 if jt[x]["verdict"] == "correct" else 0.0) for x in k if x in jt]
            lines.append(f"| {arm} | {b:g} | {len(rs)} | {fmt(*ci(jv, [d for d, x in zip(docs, k) if x in jt])) if jv else '-'} | "
                         f"{fmt(*ci([r['f1_gold'] for r in rs], docs))} | "
                         f"{fmt(*ci([r['agree_full'] for r in rs if r.get('agree_full') is not None], [r['doc_id'] for r in rs if r.get('agree_full') is not None])) if any(r.get('agree_full') is not None for r in rs) else '-'} | "
                         f"{np.mean([r['prompt_tokens'] for r in rs]):.0f} | {np.median([r['question_prefill_s'] for r in rs])*1000:.0f} |")
    text = "\n".join(lines)
    print(text)
    if a.out:
        Path(a.out).write_text(text + "\n")


if __name__ == "__main__":
    main()
