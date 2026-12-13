"""Coding-agent histories -> normalized layout for the agent replay (E10). Source: nvidia/SWE-Hero-openhands-trajectories
(CC BY 4.0; OpenHands with Qwen3-Coder-480B on SWE-Gym / R2E-Gym / SWE-rebench issues). Each trajectory is rendered as a
plain transcript ([SYSTEM] / [USER] / [ASSISTANT] with <tool_call name=...>{json}</tool_call> / [TOOL] observations) and
cut before an assistant turn whose history holds between --min-tokens and --max-tokens Qwen tokens; the history up to the
cut is the context (one KV store), the question asks for the agent's next action (one tool call in the transcript's format), and the
recorded turn is the reference answer. The routers search with `query` = the last two messages.

python scripts/import_agent.py --out data/agent --n-traj 40 --cuts 2 --min-tokens 16000 --max-tokens 44000
"""
import argparse
import ast
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ikv.data import dump_json, write_jsonl  # noqa: E402

ASK_ACTION = ("Above is the transcript of a software-engineering agent working on an issue in a repository. Write only the "
              "agent's next action: exactly one tool call in the transcript's format, <tool_call name=\"TOOL\">{JSON "
              "arguments}</tool_call>, with no other text.")
ASK = ("Above is the transcript of a software-engineering agent working on an issue in a repository. Write the agent's "
       "next turn in the transcript's [ASSISTANT] format: one or two sentences of reasoning, then exactly one tool call "
       "as <tool_call name=\"TOOL\">{JSON arguments}</tool_call>.")


def render(m):
    role = m["role"].upper()
    text = m.get("content")
    text = "" if text in (None, "None") else (text if isinstance(text, str) else json.dumps(text))
    calls = m.get("tool_calls")
    if isinstance(calls, str):                       # JSON or a printed Python list, depending on the row
        raw, calls = calls.strip(), None
        if raw and raw not in ("None", "null", "[]"):
            for parse in (json.loads, ast.literal_eval):
                try:
                    calls = parse(raw)
                    break
                except (ValueError, SyntaxError):
                    pass
    parts = [f"[{role}]", text.strip()]
    for c in calls if isinstance(calls, list) else []:
        f = c.get("function", {})
        parts.append(f"<tool_call name=\"{f.get('name')}\">{f.get('arguments')}</tool_call>")
    return "\n".join(p for p in parts if p) + "\n\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/agent")
    ap.add_argument("--dataset", default="nvidia/SWE-Hero-openhands-trajectories")
    ap.add_argument("--tokenizer", default="Qwen/Qwen2.5-Coder-7B-Instruct")
    ap.add_argument("--n-traj", type=int, default=40)
    ap.add_argument("--cuts", type=int, default=2)
    ap.add_argument("--min-tokens", type=int, default=16000)
    ap.add_argument("--max-tokens", type=int, default=44000)
    ap.add_argument("--scan", type=int, default=1500, help="trajectories to stream at most")
    a = ap.parse_args()
    from datasets import load_dataset
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(a.tokenizer)
    out = Path(a.out)
    (out / "docs").mkdir(parents=True, exist_ok=True)
    ds = load_dataset(a.dataset, split="train", streaming=True).shuffle(seed=0, buffer_size=256)
    questions, report, seen_repo = [], {}, {}
    for i, row in enumerate(ds):
        if i >= a.scan or len(report) >= a.n_traj * a.cuts:
            break
        if seen_repo.get(row["repo"], 0) >= 2:       # at most two trajectories per repository (spread the clusters)
            continue
        msgs = row["trajectory"]
        texts = [render(m) for m in msgs]
        lens = [len(x) for x in tok(texts, add_special_tokens=False)["input_ids"]]
        cum, cands = 0, []
        for j, (m, n) in enumerate(zip(msgs, lens)):
            if m["role"] == "assistant" and a.min_tokens <= cum <= a.max_tokens and "<tool_call" in texts[j]:
                cands.append((j, cum))
            cum += n
        if not cands:
            continue
        picks = [cands[round(k * (len(cands) - 1) / max(1, a.cuts - 1))] for k in range(min(a.cuts, len(cands)))]
        picks = sorted(set(picks))
        seen_repo[row["repo"]] = seen_repo.get(row["repo"], 0) + 1
        for j, n_hist in picks:
            slug = f"agent__{row['repo'].replace('/', '__')}__{row['trajectory_id'][:8]}__t{j:03d}"
            (out / "docs" / f"{slug}.txt").write_text("".join(texts[:j]), encoding="utf-8")
            prev = "".join(texts[max(0, j - 2):j])
            questions.append(dict(qid=slug, doc_id=slug, question=ASK_ACTION, question_reason=ASK, query=prev[-4000:], answers=[texts[j].strip()],
                                  subsets=["agent"], repo=row["repo"], instance_id=row["instance_id"], turn=j))
            report[slug] = dict(repo=row["repo"], instance_id=row["instance_id"], dataset=row.get("dataset"),
                                turn=j, history_tokens=n_hist, chars=len("".join(texts[:j])))
            print(f"{slug:80s} history {n_hist:6d} tokens", flush=True)
    write_jsonl(out / "questions.jsonl", questions)
    write_jsonl(out / "evidence.jsonl", [])
    dump_json(out / "import_report.json", report)
    print(len(questions), "contexts from", len(seen_repo), "repositories")


if __name__ == "__main__":
    main()
