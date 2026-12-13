#!/usr/bin/env bash
# 12 Quality with the orders the composed system really uses (the 1.5B draft scored inside vLLM after G generated tokens)
# on 291 LCA inproject questions over 53 repositories (contexts <= 40K tokens, up to 10 questions per context).
#   7B   whole context (our full load) vs 10% pages from orders after G = 0 / 1 / 2 / 4 / 8 tokens, and from the HF
#        8-token orders of 03 (g8hf)                                          -> R/draftlen/report.txt
#   14B AWQ   whole context (recompute) vs 10% and 20% with the vLLM 8-token orders -> R/q14/report.txt
#   32B AWQ   whole context (our full load) vs 10% and 20%                    -> R/q32/report.txt
#   Qwen3-32B AWQ (non-thinking)                                                -> R/qq3/report.txt
# This is the caveat to the 04 numbers: at 10% the 8-token draft costs ~4-5 exact-match points here.
# Needs: GPU A100 40 GB (measured); host RAM >= 64 GB; /dev/shm: not used (no offload here); 03 (R/lca15b_g8);
# disk ~150 GB at a time (14B / 32B stores are built in batches of
# BATCH_GIB and deleted after each batch). ~12 GPU-hours. TARGETS="7b 14b 32b q3".
set -euo pipefail
source "$(dirname "$0")/env.sh"
source scripts/lca_env.sh
vllm_env
TARGETS=${TARGETS:-"7b 14b 32b q3"}
POOL7=${POOL7:-4.1}; POOL14=${POOL14:-9.0}; POOL32=${POOL32:-13.0}   # GPU KV pools (GiB)
V7=$R/v_lca7b; V15=$R/v_lca15b; DL=$R/draftlen
need $R/lca15b_g8/draft_scores.jsonl
$VPY experiments/e0v_vllm_prefill.py --data data/lca --subset inproject --model $M7 --run $V7 --max-doc-tokens 40000
$VPY experiments/e0v_vllm_prefill.py --data data/lca --subset inproject --model $M15 --run $V15 --max-doc-tokens 40000
if [ ! -e $DL/orders_g8.jsonl ]; then
  $VPY experiments/e11_composed.py --target $M7 --draft $M15 --target-stores $V7/kv --draft-stores $V15/kv --data data/lca \
      --subset inproject --hf-scores $R/lca15b_g8/draft_scores.jsonl --max-doc-tokens 40000 --per-doc 10 \
      --passes orders --orders-gens 0,1,2,4,8 --run $DL
fi
E8="$VPY experiments/e8_vllm_serving.py --data data/lca --subset inproject --n 1000 --per-doc 10 --max-doc-tokens 40000 --passes latency"

if [[ " $TARGETS " == *" 7b "* ]]; then
  $E8 --kv-gb $POOL7 --mode fullload --model $M7 --stores $V7/kv --run $DL/full --draft-scores $DL/orders_g8.jsonl
  for G in 0 1 2 4 8; do $E8 --kv-gb $POOL7 --mode sparse --model $M7 --stores $V7/kv --run $DL/g$G --draft-scores $DL/orders_g$G.jsonl; done
  $E8 --kv-gb $POOL7 --mode sparse --model $M7 --stores $V7/kv --run $DL/g8hf --draft-scores $R/lca15b_g8/draft_scores.jsonl
  $PY scripts/analyze_draftlen.py --run $DL | tee $DL/report.txt
fi
need $DL/full/serving.jsonl

scale() {  # scale <tag> <model> <KiB per token> <pool GiB> <whole-context mode>
  local tag=$1 m=$2 kib=$3 pool=$4 whole=$5 D=$R/$1 B i
  mkdir -p $D
  local E="$E8 --kv-gb $pool --qids $DL/full/serving.jsonl"
  $PY - $DL/full/serving.jsonl $V15/kv $D $kib ${BATCH_GIB:-100} <<'PY'
import json, sys
from pathlib import Path
rows, st, D, kib, cap = sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3]), float(sys.argv[4]), float(sys.argv[5])
docs = sorted({json.loads(l)["doc_id"] for l in open(rows)})
L = {d: json.load(open(st / d / "meta.json"))["L"] for d in docs}
batches, cur, tot = [], [], 0
for d in docs:
    gib = L[d] * kib / 2**20
    if cur and tot + gib > cap:
        batches.append(cur); cur, tot = [], 0
    cur.append(d); tot += gib
batches.append(cur)
for i, b in enumerate(batches):
    (D / f"batch{i}.txt").write_text(",".join(b))
print(len(docs), "contexts in", len(batches), "batches")
PY
  if [ $whole = recompute ]; then $E --mode recompute --model $m --stores $V15/kv --run $D/full; fi
  for B in $D/batch*.txt; do
    i=$(basename $B .txt)
    $VPY experiments/e0v_vllm_prefill.py --data data/lca --subset inproject --model $m --run $D/stores --docs $(cat $B) --max-doc-tokens 40000
    [ $whole = fullload ] && $E --mode fullload --model $m --stores $D/stores/kv --run $D/full_$i
    for b in 0.1 0.2; do $E --mode sparse --model $m --stores $D/stores/kv --run $D/sp${b}_$i --draft-scores $DL/orders_g8.jsonl --budget $b; done
    rm -rf $D/stores/kv
  done
  mkdir -p $D/full $D/g8 $D/g8b20; ln -sf $DL/orders_g8.jsonl $D/orders_g8.jsonl
  [ $whole = fullload ] && cat $D/full_batch*/serving.jsonl > $D/full/serving.jsonl
  cat $D/sp0.1_batch*/serving.jsonl > $D/g8/serving.jsonl
  cat $D/sp0.2_batch*/serving.jsonl > $D/g8b20/serving.jsonl
  $PY scripts/analyze_draftlen.py --run $D | tee $D/report.txt
}
[[ " $TARGETS " == *" 14b "* ]] && scale q14 $M14 192 $POOL14 recompute
[[ " $TARGETS " == *" 32b "* ]] && scale q32 $M32 256 $POOL32 fullload
if [[ " $TARGETS " == *" q3 "* ]]; then
  export IKV_NO_THINK=1 IKV_YARN_ORIG=32768
  scale qq3 $MQ3 256 $POOL32 fullload
fi
echo QUALITY_SCALE_DONE
