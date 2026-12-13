#!/usr/bin/env bash
# 08 The same 24 requests in SGLang 0.5.23 with no engine change: the selected pages enter through SGLang's HiCache
# storage interface (ikv/sglang_storage.py re-rotates keys to compact positions on the GPU). Compared with SGLang's own
# host-memory KV tier (hicache: whole contexts written once by a warm-up), our full load through the same interface, and
# recompute. Latency and burst always run in separate (fresh) engines: SGLang's host cache would otherwise keep every
# page from the latency pass.
# Output: R/e9_hc/e8_report.txt (idle TTFT, burst req/s, decode ms/token per mode).
# Needs: 02, 03, 00 with SGLang; GPU >= 24 GB (A30 measured); >= 96 GB host RAM (64 GB HiCache host pool);
# /dev/shm: size not checked (63 GiB on the measured machine); disk: only results (MB); ~3 GPU-hours.
set -euo pipefail
source "$(dirname "$0")/env.sh"
need $R/lca7b/kv $DS3
HCGB=${HCGB:-64}; HCGB_OURS=${HCGB_OURS:-24}   # SGLang host pool (GiB): its own tier / our storage backend
D=$R/e9_hc; rm -rf $D
e9 hicache $R/e9_hc_test --n 4 --passes latency --hicache-gb 16        # smoke test of the engine and the JIT build
for m in hicache sparse fullload recompute; do
  G=$HCGB_OURS; [ $m = hicache ] && G=$HCGB
  e9 $m $D --n 24 --passes latency --hicache-gb $G
  e9 $m $D --n 24 --passes burst --hicache-gb $G
done
$PY scripts/analyze_e8.py --run $D
cat $D/e8_report.txt
