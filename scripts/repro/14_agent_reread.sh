#!/usr/bin/env bash
# 14 Repository reuse in agent trajectories (Figure 3, Section 2, Appendix B): 1,500 OpenHands trajectories from SWE-Hero
# (nvidia/SWE-Hero-openhands-trajectories, CC BY 4.0), streamed in a seeded shuffle (seed 0, buffer 256), tokens counted
# with the Qwen2.5-Coder tokenizer. Writes R/agent_reread/summary.json and prints the numbers the report uses:
#   token_share (Fig. 3a), reread_share_of_views (9.5%), mean_share_lines_seen_other_attempt (75.0%, n=46),
#   mean_share_lines_seen_other_repo_traj (24.6%, by position) and mean_share_content_seen_other_repo_traj (41.1%, by
#   content, n=1,160), warmup / warmup_content (Fig. 3c: share of viewed lines covered by earlier tasks on the repository).
# Needs: no GPU; internet (Hugging Face streaming); ~7 GB of RAM (it holds every trajectory's line keys; run it alone on a
# small machine); disk < 1 GB; ~1-2 h on 4 CPU cores.
set -euo pipefail
source "$(dirname "$0")/env.sh"
O=$R/agent_reread
$PY scripts/agent_reread.py --n 1500 --shuffle --out $O > $O.log 2>&1 || { tail -20 $O.log; exit 1; }
$PY - $O/summary.json <<'PY'
import json, sys
s = json.load(open(sys.argv[1]))
print(f"{s['n_traj']} trajectories, {s['n_repos']} repositories, {s['total_tokens'] / 1e6:.1f}M prefilled tokens")
print("token share (%): " + ", ".join(f"{k} {100 * v:.1f}" for k, v in sorted(s["token_share"].items())))
print(f"median: {s['median_turns']:.0f} turns, {s['median_tokens'] / 1e3:.0f}K tokens, {s['median_files_viewed']:.0f} files viewed")
print(f"re-read within a trajectory: {100 * s['reread_share_of_views']:.1f}% of file-view tokens")
print(f"same issue, other attempt: {100 * s['mean_share_lines_seen_other_attempt']:.1f}% of viewed lines (n={s['n_with_other_attempt']})")
print(f"same repository, other task: {100 * s['mean_share_lines_seen_other_repo_traj']:.1f}% by position, "
      f"{100 * s['mean_share_content_seen_other_repo_traj']:.1f}% by content (n={s['n_with_other_repo_traj']})")
for name in ("warmup", "warmup_content"):
    print(name + ": " + ", ".join(f"{b['prior_min']}-{b['prior_max'] if b['prior_max'] < 10**6 else '+'} {100 * b['mean_share']:.1f}% (n={b['n']})"
                               for b in s[name] if b["prior_min"] > 0))
PY
echo AGENT_REREAD_DONE
