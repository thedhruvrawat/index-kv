#!/usr/bin/env bash
# 02 Prefill every LCA context once into a page store (64-token pages, page-major pages.npy + layout and meta).
#   R/lca7b/kv    target Qwen2.5-Coder-7B, HF transformers (e0), contexts <= 90K tokens (127 contexts with inproject q)
#   R/lca15b/kv   1.5B draft stores (read by the draft in 03)
#   R/lca3b/kv    3B draft stores (03; its orders feed 04 and the A30 serving runs 07-08)
# The replay check decodes questions from the stored cache at their true position and compares with HF generate().
# Needs: one NVIDIA GPU with >= 24 GB (A30 measured; the 7B in bf16 plus a 90K-token cache), ~64 GB host RAM,
# /dev/shm: not used.
# Disk: 7B ~300 GB, 1.5B ~150 GB, 3B ~190 GB (KV per token: 56 / 28 / 36 KiB in bf16). ~3-4 GPU-hours on an A30.
# VLLM_STORES=1 builds the 7B stores with vLLM instead (e0v; needed for AWQ models, see 10 and 11). Both writers give
# the same layout; on 3 contexts the vLLM-built pages matched the HF ones (layer 0 identical; at every fourth layer the minimum page cosine was 0.988-0.995 for keys and 0.908-0.937 for values).
set -euo pipefail
source "$(dirname "$0")/env.sh"
source scripts/lca_env.sh                  # the system prompt is part of every store's fixed region
CAP="--max-doc-tokens 90000"
SMALL5=$($PY -c "import json; r=json.load(open('data/lca/import_report.json')); print(','.join(sorted(r, key=lambda k: r[k]['chars'])[:5]))")
mkdir -p $R/lca7b $R/lca15b $R/lca3b
if [ "${VLLM_STORES:-0}" = 1 ]; then
  ( vllm_env; $VPY experiments/e0v_vllm_prefill.py --data data/lca --subset inproject --model $M7 --run $R/lca7b $CAP )
else
  $PY experiments/e0_prefill.py $CAP --data data/lca --model $M7 --dtype $DT --device cuda --run $R/lca7b --docs $SMALL5 --replay 2 --chunk 2048
  $PY experiments/e0_prefill.py $CAP --data data/lca --model $M7 --dtype $DT --device cuda --run $R/lca7b --subset inproject --replay 0 --chunk 2048
fi
$PY experiments/e0_prefill.py $CAP --data data/lca --model $M15 --dtype $DT --device cuda --run $R/lca15b --subset inproject --replay 0 --chunk 2048
$PY experiments/e0_prefill.py $CAP --data data/lca --model $M3 --dtype $DT --device cuda --run $R/lca3b --subset inproject --replay 0 --chunk 2048
df -h "$R" | tail -1
echo STORES_DONE
