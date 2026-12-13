"""Agent replay served in vLLM (e8 rows): same next action as the full history (tool + command + path, the parser of
analyze_agent.py) for sparse runs at several budgets against a whole-history run, with 95% CIs clustered by repository.

    .venv/bin/python scripts/agent_e8.py --full R/e8_agent14b_full --sparse 0.1=R/e8_agent14b_b10,0.2=R/e8_agent14b_b20
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from experiments.report import ci  # noqa: E402
from scripts.analyze_agent import action  # noqa: E402


def rows(run, mode):
    return {r["qid"]: r for r in map(json.loads, open(Path(run) / "serving.jsonl")) if r["mode"] == mode and r["pass_"] == "latency"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--full", required=True)
    ap.add_argument("--full-mode", default="fullload")
    ap.add_argument("--sparse", required=True, help="budget=run dir, comma separated")
    ap.add_argument("--data", default=str(Path(__file__).resolve().parents[1] / "data/agent"))
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    repo = {q["qid"]: q["repo"] for q in map(json.loads, open(Path(a.data) / "questions.jsonl"))}
    full = rows(a.full, a.full_mode)
    lines = [f"agent replay in vLLM: {len(full)} cut points, {len({repo[q] for q in full})} repositories; whole history "
             f"emits a parseable tool call {100 * sum(action(r['answer']) is not None for r in full.values()) / len(full):.1f}%"]
    for spec in a.sparse.split(","):
        b, run = spec.split("=", 1)
        sp = rows(run, "sparse")
        qs = sorted(set(sp) & set(full))
        same = [float(action(sp[q]["answer"]) is not None and action(sp[q]["answer"]) == action(full[q]["answer"])) for q in qs]
        m, lo, hi = ci(same, [repo[q] for q in qs])
        lines.append(f"sparse @{float(b):.0%}: n={len(qs)} same next action as the whole history {100 * m:.1f} [{100 * lo:.1f}, {100 * hi:.1f}]")
    Path(a.out).write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
