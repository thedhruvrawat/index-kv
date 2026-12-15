#!/usr/bin/env bash
# 03 Draft page orders (e7, HF transformers): the small model reads its own whole stored cache, generates G tokens, and
# ranks the context pages by the attention mass of its question and generated tokens (field attn_order).
#   R/lca15b_g8/draft_scores.jsonl   1.5B draft, 8 generated tokens: the paper's selector (04, 10, 11)
#   R/lca3b/draft_scores.jsonl       3B draft, 48 tokens: the precomputed page lists of the A30 serving runs (07, 08)
# EXTRA=1 also writes the ablations: 1.5B at 16 and 48 tokens (R/lca15b_g16, R/lca15b) and the 0.5B draft at 48 tokens
# (R/lca05b, its stores are built here).
# Needs: 02's draft stores; GPU >= 24 GB (A30 measured); host RAM >= 32 GB; /dev/shm: not used; disk: a few MB of
# orders (EXTRA=1: ~70 GB of 0.5B stores); ~1-2 GPU-hours (EXTRA=1: +2 h).
set -euo pipefail
source "$(dirname "$0")/env.sh"
source scripts/lca_env.sh
need $R/lca15b/kv $R/lca3b/kv
$PY experiments/e7_scores.py --data data/lca --stores $R/lca15b/kv --run $R/lca15b_g8 --model $M15 --dtype $DT --subset inproject --max-new 8 --no-infl
$PY experiments/e7_scores.py --data data/lca --stores $R/lca3b/kv --run $R/lca3b --model $M3 --dtype $DT --subset inproject --max-new 48 --no-infl
if [ "${EXTRA:-0}" = 1 ]; then
  $PY experiments/e7_scores.py --data data/lca --stores $R/lca15b/kv --run $R/lca15b_g16 --model $M15 --dtype $DT --subset inproject --max-new 16 --no-infl
  $PY experiments/e7_scores.py --data data/lca --stores $R/lca15b/kv --run $R/lca15b --model $M15 --dtype $DT --subset inproject --max-new 48 --no-infl
  mkdir -p $R/lca05b
  $PY experiments/e0_prefill.py --max-doc-tokens 90000 --data data/lca --model $M05 --dtype $DT --device cuda --run $R/lca05b --subset inproject --replay 0 --chunk 2048
  $PY experiments/e7_scores.py --data data/lca --stores $R/lca05b/kv --run $R/lca05b --model $M05 --dtype $DT --subset inproject --max-new 48 --no-infl
fi
echo ORDERS_DONE
