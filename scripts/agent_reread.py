"""How much of a coding agent's input is repository text, and how much of that is re-read?

Streams OpenHands trajectories (nvidia/SWE-Hero-openhands-trajectories, CC BY 4.0; Qwen3-Coder-480B agent on SWE-Gym /
R2E-Gym / SWE-rebench issues), counts Qwen2.5-Coder tokens per message and classifies them: prompt (system + issue),
assistant (text + tool calls), file views (the `cat -n` observations of str_replace_editor view), directory listings,
other tool output (bash, edits, tests). For file views it parses the numbered lines and measures which share of the
file-view tokens was already viewed earlier in the same trajectory (a re-read at a new position: prefix caching cannot
serve it, a page store can), and which share was viewed by another trajectory on the same issue or the same repository
(a cross-request page store serves it). Also the prefill volume without prefix caching (sum of prefixes) vs with it.

python scripts/agent_reread.py --n 1500 --out runs/agent_reread
"""
import argparse
import hashlib
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ikv.data import dump_json  # noqa: E402

VIEW_RE = re.compile(r"^Here's the result of running `cat -n` on (\S+):\n", re.S)
LINE_RE = re.compile(r"^\s*(\d+)\t(.*)$")
LIST_RE = re.compile(r"^Here's the files and directories")
WS_RE = re.compile(r"^/workspace/[^/]+/")


def classify(msg):
    role, content = msg["role"], msg.get("content") or ""
    if role in ("system", "user"):
        return "prompt"
    if role == "assistant":
        return "assistant"
    if VIEW_RE.match(content):
        return "file_view"
    if LIST_RE.match(content):
        return "listing"
    return "other_tool"


def parse_view(content):
    m = VIEW_RE.match(content)
    path = WS_RE.sub("", m.group(1))
    lines = []
    for ln in content[m.end():].split("\n"):
        lm = LINE_RE.match(ln)
        if lm:
            lines.append((int(lm.group(1)), lm.group(2)))
    return path, lines


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=1500)
    ap.add_argument("--dataset", default="nvidia/SWE-Hero-openhands-trajectories")
    ap.add_argument("--tokenizer", default="Qwen/Qwen2.5-Coder-7B-Instruct")
    ap.add_argument("--out", default="runs/agent_reread")
    ap.add_argument("--shuffle", action="store_true")
    a = ap.parse_args()
    from datasets import load_dataset
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(a.tokenizer)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)

    def ntok(texts):
        return [len(x) for x in tok(texts, add_special_tokens=False)["input_ids"]]

    ds = load_dataset(a.dataset, split="train", streaming=True)
    if a.shuffle:
        ds = ds.shuffle(seed=0, buffer_size=256)   # shuffles shard order too, so the sample spans many repositories
    trajs = []
    for i, row in enumerate(ds):
        if i >= a.n:
            break
        msgs = row["trajectory"]
        texts = []
        for m in msgs:
            t = m.get("content")
            t = "" if t in (None, "None") else (t if isinstance(t, str) else json.dumps(t))
            m["content"] = t
            tc = m.get("tool_calls")
            if isinstance(tc, (list, dict)):
                tc = json.dumps(tc)
            if tc and tc not in ("None", "null", "[]"):
                t = t + "\n" + tc
            texts.append(t)
        toks = ntok(texts)
        classes = [classify(m) for m in msgs]
        by_class = Counter()
        for c, n in zip(classes, toks):
            by_class[c] += n
        # prefill volume: without prefix caching every assistant turn re-prefills its whole prefix
        prefix = 0; quadratic = 0
        for m, n in zip(msgs, toks):
            if m["role"] == "assistant":
                quadratic += prefix
            prefix += n
        # file views: lines seen; re-read share within the trajectory
        seen = set(); view_tokens = 0; reread_tokens = 0; files = set(); line_keys = set(); win_keys = set()
        for m, c, n in zip(msgs, classes, toks):
            if c != "file_view":
                continue
            path, lines = parse_view(m["content"])
            files.add(path)
            if not lines:
                continue
            chars = sum(len(t) + 1 for _, t in lines)
            re_chars = 0
            for j, (no, text) in enumerate(lines):
                key = (path, no, hashlib.md5(text.encode()).hexdigest()[:12])
                if key in seen:
                    re_chars += len(text) + 1
                seen.add(key)
                line_keys.add(key)
                # content-window key: position independent (survives line shifts between commits), 3-line window
                win = (lines[j - 1][1] if j > 0 else "") + "\n" + text + "\n" + (lines[j + 1][1] if j + 1 < len(lines) else "")
                win_keys.add((path, hashlib.md5(win.encode()).hexdigest()[:12]))
            view_tokens += n
            reread_tokens += n * re_chars / max(1, chars)
        trajs.append(dict(idx=i, instance=row["instance_id"], repo=row["repo"], n_msgs=len(msgs),
                          n_turns=sum(1 for m in msgs if m["role"] == "assistant"), tokens=sum(toks), quadratic=quadratic,
                          by_class=dict(by_class), view_tokens=view_tokens, reread_tokens=reread_tokens, n_files=len(files),
                          line_keys=line_keys, win_keys=win_keys, line_chars={k: len(k[2]) for k in ()}))
        if (i + 1) % 100 == 0:
            print(f"  {i+1} trajectories, {len({t['repo'] for t in trajs})} repos", flush=True)
    # cross-trajectory sharing: lines (path, lineno, text hash) seen by another trajectory on the same issue / repo
    by_inst = defaultdict(list); by_repo = defaultdict(list)
    for t in trajs:
        by_inst[t["instance"]].append(t); by_repo[t["repo"]].append(t)
    for t in trajs:
        others_inst = set().union(*[o["line_keys"] for o in by_inst[t["instance"]] if o is not t]) if len(by_inst[t["instance"]]) > 1 else set()
        others_repo = set().union(*[o["line_keys"] for o in by_repo[t["repo"]] if o is not t]) if len(by_repo[t["repo"]]) > 1 else set()
        n = max(1, len(t["line_keys"]))
        t["share_lines_seen_other_attempt"] = len(t["line_keys"] & others_inst) / n
        t["share_lines_seen_other_repo_traj"] = len(t["line_keys"] & others_repo) / n
        others_repo_w = set().union(*[o["win_keys"] for o in by_repo[t["repo"]] if o is not t]) if len(by_repo[t["repo"]]) > 1 else set()
        t["share_content_seen_other_repo_traj"] = len(t["win_keys"] & others_repo_w) / max(1, len(t["win_keys"]))
        t["has_other_attempt"] = len(by_inst[t["instance"]]) > 1
        t["has_other_repo_traj"] = len(by_repo[t["repo"]]) > 1
    # warm-up curve: share of a trajectory's viewed lines already viewed by EARLIER trajectories on the same repository
    # (stream order), by the number of earlier trajectories; this is the hit rate of a per-repository page store that
    # fills as tasks arrive
    import gzip, pickle
    with gzip.open(out / "line_keys.pkl.gz", "wb") as f:
        pickle.dump([(t["idx"], t["instance"], t["repo"], sorted(t["line_keys"])) for t in trajs], f)
    warm = defaultdict(list); warm_w = defaultdict(list); seen_by_repo = defaultdict(set); seen_w_by_repo = defaultdict(set)
    for t in trajs:   # stream order
        k = len([1 for o in by_repo[t["repo"]] if o["idx"] < t["idx"]])
        if t["line_keys"]:
            warm[k].append(len(t["line_keys"] & seen_by_repo[t["repo"]]) / len(t["line_keys"]))
            warm_w[k].append(len(t["win_keys"] & seen_w_by_repo[t["repo"]]) / max(1, len(t["win_keys"])))
        seen_by_repo[t["repo"]] |= t["line_keys"]; seen_w_by_repo[t["repo"]] |= t["win_keys"]
    buckets = [(0, 0), (1, 1), (2, 4), (5, 9), (10, 19), (20, 49), (50, 99), (100, 10**9)]
    warmup, warmup_content = [], []
    for lo, hi in buckets:
        vals = [v for k, vs in warm.items() if lo <= k <= hi for v in vs]
        vals_w = [v for k, vs in warm_w.items() if lo <= k <= hi for v in vs]
        if vals:
            warmup.append(dict(prior_min=lo, prior_max=hi, n=len(vals), mean_share=float(sum(vals) / len(vals))))
            warmup_content.append(dict(prior_min=lo, prior_max=hi, n=len(vals_w), mean_share=float(sum(vals_w) / len(vals_w))))
    tot = Counter()
    for t in trajs:
        for k, v in t["by_class"].items():
            tot[k] += v
    T = sum(tot.values())
    V = sum(t["view_tokens"] for t in trajs); R = sum(t["reread_tokens"] for t in trajs)
    import numpy as np
    summ = dict(n_traj=len(trajs), n_repos=len(by_repo), n_instances=len(by_inst),
                token_share={k: v / T for k, v in tot.items()}, total_tokens=T,
                file_view_share=V / T, reread_share_of_views=R / max(1, V),
                quadratic_over_unique=sum(t["quadratic"] for t in trajs) / T,
                median_tokens=float(np.median([t["tokens"] for t in trajs])), median_turns=float(np.median([t["n_turns"] for t in trajs])),
                median_files_viewed=float(np.median([t["n_files"] for t in trajs])),
                mean_share_lines_seen_other_attempt=float(np.mean([t["share_lines_seen_other_attempt"] for t in trajs if t["has_other_attempt"]] or [0])),
                n_with_other_attempt=sum(t["has_other_attempt"] for t in trajs),
                mean_share_lines_seen_other_repo_traj=float(np.mean([t["share_lines_seen_other_repo_traj"] for t in trajs if t["has_other_repo_traj"]] or [0])),
                n_with_other_repo_traj=sum(t["has_other_repo_traj"] for t in trajs),
                warmup=warmup, warmup_content=warmup_content,
                mean_share_content_seen_other_repo_traj=float(np.mean([t["share_content_seen_other_repo_traj"] for t in trajs if t["has_other_repo_traj"]] or [0])),
                top_repos=by_repo and sorted(((r, len(v)) for r, v in by_repo.items()), key=lambda x: -x[1])[:15])
    dump_json(out / "summary.json", summ)
    with open(out / "trajectories.jsonl", "w") as f:
        for t in trajs:
            del t["line_keys"]; del t["win_keys"]; del t["line_chars"]
            f.write(json.dumps(t) + "\n")
    print(json.dumps(summ, indent=1))


if __name__ == "__main__":
    main()
