"""How many draft tokens does page selection need? (scripts/repro/11_composed.sh, draftlen step)

RUN/full (7B, whole context loaded) and RUN/g{G} (7B, 10% pages from the 1.5B draft's order after G generated tokens),
latency-pass rows of e8. Prints exact match (first code line) and edit similarity per arm on the questions every arm
answered, and paired differences (G minus full, G minus 8 tokens) with 95% bootstrap intervals clustered by repository.
python scripts/analyze_draftlen.py --run R/draftlen
"""
import argparse
import json
import random
from pathlib import Path

import numpy as np


def rows(path):
    return {r["qid"]: r for r in (json.loads(x) for x in Path(path).read_text().splitlines() if x.strip()) if r["pass_"] == "latency"}


def repo(qid):
    return qid.split("__")[1] + "__" + qid.split("__")[2]


def paired(a, b, qs, key, reps=2000):
    """Mean of a - b over qs and a 95% bootstrap interval resampling repositories."""
    by = {}
    for q in qs:
        by.setdefault(repo(q), []).append(a[q][key] - b[q][key])
    groups = list(by.values())
    mean = float(np.mean([x for g in groups for x in g]))
    rng = random.Random(0)
    boots = []
    for _ in range(reps):
        s = [x for _ in groups for x in rng.choice(groups)]
        boots.append(np.mean(s))
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return 100 * mean, 100 * lo, 100 * hi


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    a = ap.parse_args()
    R = Path(a.run)
    arms = {"full": rows(R / "full/serving.jsonl")}
    def order_key(p):
        n = p.parent.name[1:]
        num = "".join(c for c in n if c.isdigit())
        return (int(num) if num else 99, n)
    for d in sorted(R.glob("g*/serving.jsonl"), key=order_key):   # g0..g8, then variants such as g8fp8, g8hf
        arms[d.parent.name] = rows(d)
    qs = sorted(set.intersection(*(set(v) for v in arms.values())))
    print(f"{len(qs)} questions answered by every arm, {len({repo(q) for q in qs})} repositories; "
          + ", ".join(f"{n} {len(v)}" for n, v in arms.items()))
    print("\narm      EM     ES    TTFT p50 (s)")
    for n, v in arms.items():
        print(f"{n:6s} {100 * np.mean([v[q]['em'] for q in qs]):5.1f}  {100 * np.mean([v[q]['es'] for q in qs]):5.1f}  "
              f"{np.median([v[q]['ttft_s'] for q in qs]):.3f}")
    print("\npaired EM difference, points [95% CI, clustered by repository]")
    for n in arms:
        if n == "full":
            continue
        m, lo, hi = paired(arms[n], arms["full"], qs, "em")
        line = f"  {n} minus full {m:+5.1f} [{lo:+5.1f}, {hi:+5.1f}]" + ("  sig" if lo > 0 or hi < 0 else "  ns")
        if "g8" in arms and n != "g8":
            m, lo, hi = paired(arms[n], arms["g8"], qs, "em")
            line += f";  minus g8 {m:+5.1f} [{lo:+5.1f}, {hi:+5.1f}]" + ("  sig" if lo > 0 or hi < 0 else "  ns")
        print(line)
    orders = {}
    for G in (int(n[1:]) for n in arms if n != "full" and n[1:].isdigit()):
        orders[G] = {json.loads(x)["qid"]: json.loads(x) for x in (R / f"orders_g{G}.jsonl").read_text().splitlines() if x.strip()}
    if 8 in orders:
        print("\nshare of the 8-token order's top 50 pages also in this order's top 50")
        for G in sorted(orders):
            ov = [len(set(orders[8][q]["attn_order"][:50]) & set(orders[G][q]["attn_order"][:50])) / 50 for q in qs]
            print(f"  g{G}: mean {np.mean(ov):.3f}, p10 {np.percentile(ov, 10):.3f}")


if __name__ == "__main__":
    main()
