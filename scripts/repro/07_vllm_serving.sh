#!/usr/bin/env bash
# 07 vLLM 0.30 serving of the target path (page lists precomputed by the 3B draft in 03; the selector's own time is not
# included), Qwen2.5-Coder-7B, 24 LCA requests over 24 contexts <= 48K tokens, every engine with the same 4.1 GiB GPU KV
# pool. Modes: offload (vLLM's native CPU KV offloading holds every whole context in host memory), sparse (ours: fixed
# region + 10% pages loaded from the store at their original positions), fullload (ours, every page), text (the same
# pages re-prefilled), recompute. Passes: latency (one request at a time: idle TTFT, decode) and burst (all 24 at once).
#   R/e8_off_eq/e8_report.txt      idle TTFT, burst req/s, decode, requests resident
#   R/e8_sweep2/sweep_summary.jsonl  closed-loop waves of c = 1, 2, 4, 8, 16
#   R/e8_kvtext_b{05,10}/          KV pages vs the same pages as text on all inproject questions (quality, paired)
#   R/analysis/pcie_bw.json        raw pinned / pageable host-to-device bandwidth
# CAVEAT: as measured, the offload engine runs its burst after its latency pass in the same engine, so its CPU buffer
# already holds the questions' blocks; this favours the baseline. 11_composed.sh uses fresh offload engines instead.
# Needs: 02 (R/lca7b/kv) and 03 (R/lca3b orders); one GPU >= 24 GB (A30 measured); /dev/shm >= 56 GiB and >= 96 GB host
# RAM (vLLM's offload buffer lives in /dev/shm; `df -h /dev/shm`); ~4 GPU-hours.
set -euo pipefail
source "$(dirname "$0")/env.sh"
need $R/lca7b/kv $DS3
POOL=${POOL:-4.1}; OFFGB=${OFFGB:-56}            # GPU KV pool for every engine (GiB); offload buffer in /dev/shm (GiB)
D=$R/e8_off_eq; rm -rf $D
e8 offload $M7 $R/lca7b/kv $D --n 24 --passes latency,burst --offload-gb $OFFGB --kv-gb $POOL
warm_stores $D/serving.jsonl $R/lca7b/kv
for m in sparse fullload text recompute; do e8 $m $M7 $R/lca7b/kv $D --n 24 --passes latency,burst --kv-gb $POOL; done
$PY scripts/analyze_e8.py --run $D

D=$R/e8_sweep2; rm -rf $D
e8 offload $M7 $R/lca7b/kv $D --n 24 --passes sweep --sweep 1,2,4,8,16 --offload-gb $OFFGB --kv-gb $POOL
for m in sparse text fullload; do e8 $m $M7 $R/lca7b/kv $D --n 24 --passes sweep --sweep 1,2,4,8,16 --kv-gb $POOL; done
cat $D/sweep_summary.jsonl

for b in 05 10; do      # quality: KV vs text on every inproject question (up to 3 per context), latency pass only
  D=$R/e8_kvtext_b$b; rm -rf $D
  for m in sparse text; do e8 $m $M7 $R/lca7b/kv $D --n 1000 --per-doc 3 --max-doc-tokens 90000 --budget 0.$b --passes latency; done
  $PY scripts/paired_e8.py --run $D --pairs sparse:text
done

mkdir -p $R/analysis
$PY scripts/pcie_bw.py --out $R/analysis/pcie_bw.json
cat $R/e8_off_eq/e8_report.txt
