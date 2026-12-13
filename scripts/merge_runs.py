"""Merge the per-GPU shard outputs of a sharded run into one run directory (dedup by row key), e.g.
python scripts/merge_runs.py --shards runs/code7b/s0,runs/code7b/s1 --out runs/code7b
"""
import argparse
import json
from pathlib import Path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--shards", required=True, help="comma list of shard run dirs")
    ap.add_argument("--out", required=True)
    ap.add_argument("--files", default="fidelity.jsonl,text_vs_kv.jsonl,prefill_summary.jsonl,replay_check.jsonl,draft_scores.jsonl")
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    for name in a.files.split(","):
        seen, rows = set(), []
        for sh in a.shards.split(","):
            p = Path(sh) / name
            if not p.exists():
                continue
            for line in open(p):
                line = line.strip()
                if not line:
                    continue
                r = json.loads(line)
                key = "|".join(str(r.get(k, "")) for k in ("qid", "doc_id", "arm", "budget", "positions", "model", "selector"))
                if key in seen:
                    continue
                seen.add(key); rows.append(line)
        if rows:
            (out / name).write_text("\n".join(rows) + "\n")
            print(f"{name}: {len(rows)} rows from {a.shards.count(',') + 1} shards -> {out / name}")


if __name__ == "__main__":
    main()
