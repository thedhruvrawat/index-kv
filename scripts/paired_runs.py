"""Exact match of sparse runs in several e8 run directories against a whole-context e8 run, paired by question, with
95% bootstrap CIs clustered by repository context (latency-pass rows).

python scripts/paired_runs.py --full R/e8_14b_sel_full "1.5B draft (8 tokens)=R/e8_14b_sel_draft" "BM25 pages=R/e8_14b_sel_bm25"
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from experiments.report import ci  # noqa: E402


def rows(run, mode):
    return {r["qid"]: r for r in map(json.loads, open(Path(run) / "serving.jsonl")) if r["mode"] == mode and r["pass_"] == "latency"}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--full", required=True, help="e8 run dir with the whole-context rows")
    ap.add_argument("--full-mode", default="fullload", help="mode of the whole-context rows (fullload or recompute)")
    ap.add_argument("--mode", default="sparse", help="mode of the compared rows")
    ap.add_argument("runs", nargs="+", help="NAME=RUN_DIR")
    a = ap.parse_args()
    full = rows(a.full, a.full_mode)
    print(f"whole context: em {100 * sum(r['em'] for r in full.values()) / len(full):.1f} (n={len(full)})")
    for spec in a.runs:
        name, run = spec.split("=", 1)
        sp = rows(run, a.mode)
        qs = sorted(set(sp) & set(full))
        m, lo, hi = ci([sp[q]["em"] - full[q]["em"] for q in qs], [full[q]["doc_id"] for q in qs])
        print(f"{name:28s} em {100 * sum(sp[q]['em'] for q in qs) / len(qs):5.1f}  minus whole {100 * m:+.1f} [{100 * lo:+.1f}, {100 * hi:+.1f}] n={len(qs)}")


if __name__ == "__main__":
    main()
