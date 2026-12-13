#!/usr/bin/env bash
# 10 Larger targets on one 24 GB GPU (A30 measured), target path with precomputed 1.5B draft orders (8 tokens, 03).
#   14B: Qwen2.5-Coder-14B-Instruct-AWQ (KV 192 KiB/token), every engine a 9.0 GiB pool; 10 contexts whose whole KV fits
#        a 56 GiB offload buffer: our 10% pages vs vLLM native offload -> R/e8_14b_off/e8_report.txt
#   32B: Qwen2.5-Coder-32B-Instruct-AWQ: whole contexts only fit when half the weights are offloaded to host memory
#        (vLLM prefetch offloader); our 10% pages keep every weight on the GPU -> R/e8_32b_off/e8_report.txt
#   agent replay at 14B: 103 cut points <= 38K tokens, whole history (our full load) vs 10/20/30% pages from the 1.5B
#        draft (96 tokens, 05), BM25, recency and observation masking -> R/analysis/agent14b_report.txt
# Stores for AWQ models come from vLLM itself (e0v). CAVEAT: the 14B offload burst follows its latency pass in the same
# engine (cached question blocks), as in 07.
# Needs: 03 (R/lca15b_g8) and 05 (R/agent15b/act); one GPU >= 24 GB; disk ~220 GB (14B LCA <= 32K), ~205 GB (32B <= 28K),
# ~390 GB (14B agent); delete each store set after its step if disk is short. GPU 24 GB (A30 measured); host RAM
# >= 96 GB (32B weights half offloaded + the 56 GiB offload buffer); /dev/shm >= 56 GiB. ~8 GPU-hours.
set -euo pipefail
source "$(dirname "$0")/env.sh"
DS=$R/lca15b_g8/draft_scores.jsonl
need $DS $R/agent15b/act/draft_scores.jsonl
POOL14=${POOL14:-9.0}; OFFGB=${OFFGB:-56}                 # 14B GPU KV pool and offload buffer (GiB)
MEM32_OFF=${MEM32_OFF:-0.93}; MEM32_RES=${MEM32_RES:-0.95}   # gpu_memory_utilization: 32B with half the weights offloaded / all resident

# 14B
( source scripts/lca_env.sh; vllm_env
  $VPY experiments/e0v_vllm_prefill.py --data data/lca --subset inproject --model $M14 --run $R/lca14b --max-doc-tokens 32000 )
B="--n 10 --max-doc-tokens 32000 --kv-gb $POOL14 --draft-scores $DS --passes latency,burst"
D=$R/e8_14b_off; rm -rf $D
e8 offload $M14 $R/lca14b/kv $D $B --offload-gb $OFFGB
warm_stores $D/serving.jsonl $R/lca14b/kv
for m in sparse fullload recompute; do e8 $m $M14 $R/lca14b/kv $D $B; done
$PY scripts/analyze_e8.py --run $D

# 32B
OFF='{"offload_group_size": 4, "offload_num_in_group": 2, "offload_prefetch_step": 1}'
RES='{"max_num_batched_tokens": 2048, "enforce_eager": true}'
( source scripts/lca_env.sh; vllm_env
  $VPY experiments/e0v_vllm_prefill.py --data data/lca --subset inproject --model $M32 --run $R/lca32b --max-doc-tokens 28000 --engine-args "$OFF" )
D=$R/e8_32b_off; rm -rf $D
B="--n 24 --max-doc-tokens 28000 --max-q-tokens 4096 --draft-scores $DS --passes latency,burst"
e8 fullload $M32 $R/lca32b/kv $D $B --gpu-mem $MEM32_OFF --engine-args "$OFF"
e8 sparse $M32 $R/lca32b/kv $D $B --gpu-mem $MEM32_RES --engine-args "$RES"
$PY scripts/analyze_e8.py --run $D

# agent replay at 14B
( source scripts/agent_env.sh; vllm_env
  $VPY experiments/e0v_vllm_prefill.py --data data/agent --model $M14 --run $R/agent14b --max-doc-tokens 38000 )
A="--data data/agent --subset agent --per-doc 1 --n 1000 --max-doc-tokens 38000 --max-new 96 --kv-gb $POOL14 --passes latency"
e8 fullload $M14 $R/agent14b/kv $R/e8_agent14b_full $A --draft-scores $R/agent15b/act/draft_scores.jsonl
for b in 10 20 30; do
  e8 sparse $M14 $R/agent14b/kv $R/e8_agent14b_b$b $A --draft-scores $R/agent15b/act/draft_scores.jsonl --budget 0.$b
done
for k in bm25 tail obsmask; do
  $PY scripts/baseline_orders.py --data data/agent --stores $R/agent14b/kv --kind $k --out $R/agent14b/orders_$k.jsonl
  for b in 10 20 30; do
    e8 sparse $M14 $R/agent14b/kv $R/e8_agent14b_${k}_b$b $A --draft-scores $R/agent14b/orders_$k.jsonl --budget 0.$b
  done
done
mkdir -p $R/analysis
{ $PY scripts/agent_e8.py --full $R/e8_agent14b_full --sparse 0.1=$R/e8_agent14b_b10,0.2=$R/e8_agent14b_b20,0.3=$R/e8_agent14b_b30 --out /dev/stdout | sed "s/^sparse/1.5B draft/"
  for k in bm25 tail obsmask; do
    $PY scripts/agent_e8.py --full $R/e8_agent14b_full --sparse 0.1=$R/e8_agent14b_${k}_b10,0.2=$R/e8_agent14b_${k}_b20,0.3=$R/e8_agent14b_${k}_b30 --out /dev/stdout | grep "^sparse" | sed "s/^sparse/$k/"
  done; } > $R/analysis/agent14b_report.txt
cat $R/e8_14b_off/e8_report.txt $R/e8_32b_off/e8_report.txt $R/analysis/agent14b_report.txt
