"""Turn E4 text-arm rows (text_vs_kv.jsonl) into E3-style fidelity rows so the shared analyses and the judge read them:
positions "true", and for next-line completion the em / es metrics against the gold line.

    .venv/bin/python scripts/e4_to_fidelity.py --e4 R/lca7b/lingua_e4/text_vs_kv.jsonl --out R/lca7b/inproject_lingua/fidelity.jsonl \
        --data data/lca --line-metric
"""
import argparse
import difflib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from experiments.e3_fidelity import first_code_line  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--e4", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--line-metric", action="store_true")
    a = ap.parse_args()
    gold = {}
    for l in open(Path(a.data) / "questions.jsonl"):
        q = json.loads(l); gold[q["qid"]] = q["answers"]
    out = Path(a.out); out.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with open(out, "w") as f:
        for l in open(a.e4):
            r = json.loads(l)
            r["positions"] = "true"
            if a.line_metric and r["qid"] in gold:
                pred, g = first_code_line(r["answer"]).strip(), gold[r["qid"]][0].strip()
                r["em"] = float(pred == g)
                r["es"] = round(difflib.SequenceMatcher(None, pred, g).ratio(), 4)
            f.write(json.dumps(r) + "\n"); n += 1
    print(n, "rows ->", out)


if __name__ == "__main__":
    main()
