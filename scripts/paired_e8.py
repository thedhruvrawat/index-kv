"""Paired exact-match differences between serving modes of an e8 run (latency-pass rows, same questions), with 95% CIs
clustered by repository context (experiments/report.ci).

    .venv/bin/python scripts/paired_e8.py --run R/e8_14b --pairs sparse:recompute,text:recompute,sparse:text
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from experiments.report import ci  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--pairs", default="sparse:recompute,text:recompute,sparse:text")
    a = ap.parse_args()
    by = {}
    for line in open(Path(a.run) / "serving.jsonl"):
        r = json.loads(line)
        if r["pass_"] == "latency":
            by.setdefault(r["mode"], {})[r["qid"]] = (r["em"], r["doc_id"])
    lines = [f"exact match by mode (latency pass): " + ", ".join(f"{m} {100 * sum(v[0] for v in d.values()) / len(d):.1f} (n={len(d)})"
                                                              for m, d in sorted(by.items()))]
    for pair in a.pairs.split(","):
        x, y = pair.split(":")
        if x not in by or y not in by:
            continue
        qs = sorted(set(by[x]) & set(by[y]))
        m, lo, hi = ci([by[x][q][0] - by[y][q][0] for q in qs], [by[x][q][1] for q in qs])
        sig = "significant" if (lo > 0 or hi < 0) else "not significant"
        lines.append(f"{x} minus {y}: n={len(qs)} diff {100 * m:+.1f} [{100 * lo:+.1f}, {100 * hi:+.1f}] {sig}")
    (Path(a.run) / "paired_em.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
