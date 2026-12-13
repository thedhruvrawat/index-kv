"""Agent replay (E10): does the next action survive when only some pages of the agent's history are loaded?
Per arm and budget: same tool call as the full-history prediction (tool name + main argument), same first token,
token F1 against the full-history turn, first-token KL, and the same checks against the recorded turn. 95% CIs clustered
by repository.

    .venv/bin/python scripts/analyze_agent.py --runs runs        -> <runs>/analysis/agent_report.txt
"""
import argparse
import collections
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from experiments.report import ci  # noqa: E402

CALL = re.compile(r'<tool_call name="([^"]+)">\s*(.*)', re.S)
FIELD = r'"%s"\s*:\s*"((?:[^"\\]|\\.)*)'


def action(text):
    """(tool, main argument) of the first tool call in a turn, or None. Tolerates a call cut off at the token limit:
    only the tool name, the command and the path are compared."""
    m = CALL.search(text or "")
    if not m:
        return None
    name, body = m.group(1), m.group(2)
    cmd, path = re.search(FIELD % "command", body), re.search(FIELD % "path", body)
    return (name, (cmd.group(1)[:200] if cmd else None), (path.group(1) if path else None))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="runs")
    ap.add_argument("--run", default="agent7b/grid")
    ap.add_argument("--data", default=str(Path(__file__).resolve().parents[1] / "data/agent"))
    a = ap.parse_args()
    runs = Path(a.runs).expanduser()
    repo = {}
    gold = {}
    for l in open(Path(a.data) / "questions.jsonl"):
        q = json.loads(l); repo[q["qid"]] = q["repo"]; gold[q["qid"]] = q["answers"][0]
    rows = [json.loads(l) for l in open(runs / a.run / "fidelity.jsonl")]
    full = {r["qid"]: r for r in rows if r["arm"] == "full"}
    t = collections.defaultdict(dict)
    for r in rows:
        if r["arm"] != "full" and r["qid"] in full:
            t[(r["arm"], r["budget"])].setdefault(r["qid"], r)
    lines = [f"agent replay: {len(full)} cut points, {len(set(repo[q] for q in full))} repositories"]
    fa = [float(action(full[q]["answer"]) is not None and action(full[q]["answer"]) == action(gold[q])) for q in full]
    lines.append(f"full history: emits a parseable tool call {100 * sum(action(full[q]['answer']) is not None for q in full) / len(full):.1f}%, "
                 f"same action as the recorded turn {100 * sum(fa) / len(fa):.1f}%")
    lines.append(f"{'arm':22s} {'budget':>6s} {'n':>4s} | same action as full [95% CI] | first token | F1 vs full | KL first | same action as recorded")
    for (arm, b) in sorted(t, key=lambda k: (k[1], k[0])):
        x = t[(arm, b)]
        qs = sorted(x)
        same = [float(action(x[q]["answer"]) is not None and action(x[q]["answer"]) == action(full[q]["answer"])) for q in qs]
        m, lo, hi = ci(same, [repo[q] for q in qs])
        first = sum(x[q].get("agree_first", 0) for q in qs) / len(qs)
        f1 = sum(x[q].get("f1_vs_full", 0) for q in qs) / len(qs)
        kl = sum(x[q].get("kl_first", 0) or 0 for q in qs) / len(qs)
        rec = sum(float(action(x[q]["answer"]) is not None and action(x[q]["answer"]) == action(gold[q])) for q in qs) / len(qs)
        lines.append(f"{arm:22s} {int(100 * b):5d}% {len(qs):4d} | {100 * m:5.1f} [{100 * lo:5.1f},{100 * hi:5.1f}]       | {100 * first:6.1f}      | "
                     f"{100 * f1:6.1f}     | {kl:7.3f}  | {100 * rec:5.1f}")
    (runs / "analysis").mkdir(exist_ok=True)
    (runs / "analysis" / "agent_report.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
