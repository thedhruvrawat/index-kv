#!/usr/bin/env bash
# 01 Import the public benchmarks into data/ (normalized layout: docs/<id>.txt, index/<id>.jsonl, questions.jsonl).
#   data/lca        Long Code Arena project-level completion, medium_context (Apache-2.0): 168 contexts,
#                   598 next-line questions (415 "inproject", 183 "infile" controls)
#   data/lca_large  the large_context split (inproject lines only), for 09_beyond_memory.sh
#   data/repoqa     RepoQA needle functions (50 repositories, 5 languages, 482 questions), via the `repoqa` package
#   data/agent      SWE-Hero OpenHands trajectories (nvidia/SWE-Hero-openhands-trajectories, CC BY 4.0):
#                   80 trajectories x 2 cut points = 160 agent histories of 16K-44K tokens
# Needs: internet (Hugging Face, GitHub), ~10 GB of disk for downloads and data, ~8 GB of RAM, no GPU, no /dev/shm.
# ~30-60 min.
# Usage: bash scripts/repro/01_data.sh [lca] [lca_large] [repoqa] [agent]     (no argument: all four)
set -euo pipefail
source "$(dirname "$0")/env.sh"
SETS=${*:-"lca lca_large repoqa agent"}
for s in $SETS; do
  case $s in
    lca)       $PY scripts/import_lca.py --out data/lca --config medium_context --inproject 3 --infile 1 ;;
    lca_large) $PY scripts/import_lca.py --out data/lca_large --config large_context --inproject 3 --infile 0 ;;
    repoqa)    $PY scripts/import_repoqa.py --out data/repoqa ;;
    agent)     $PY scripts/import_agent.py --out data/agent --n-traj 80 --cuts 2 --min-tokens 16000 --max-tokens 44000 ;;
    *) echo "unknown set $s"; exit 1 ;;
  esac
done
echo DATA_DONE
