#!/usr/bin/env bash
# 16 Two follow-ups to the composed system of 11 (Section 5.1, "Throughput under load"), A100 40 GB, same requests and pools.
#   R/e11_32b/split_b10 (and split_b20)  the draft engine in its own process (e11 --split): the two engines step
#        concurrently instead of in turn. Measured at 32B: 0.742-0.748 req/s vs 0.753-0.756 in one process (10%); the
#        latency-pass answers equal the one-process run's. In split rows draft_s / select_s include waiting for the
#        other process: compare ttft_s, e2e_s and burst req/s only.
#   R/e11_32b/apc_grouped  GPU prefix caching alone: whole contexts resident in vLLM's pool with automatic prefix caching,
#        a context's two questions back to back (grouped order), at the 32B equal-memory offload pool of 11. Measured: the
#        pool holds one context; hits 0.746 s, misses 19.7 s (recompute), 0.098 req/s in a burst.
# SPLIT_TARGETS="32b 14b" also runs the split at 14B (measured 1.375-1.389 vs 1.356-1.371 req/s at 10%).
# Needs: 11 run first (its vLLM-built stores R/v_lca15b, R/v_lca14b, R/v_lca32b, request sets R/e11_14b/qids*.jsonl and
# R/e11_32b/pools.txt); one A100 40 GB; pinned stores in host RAM; /dev/shm: not used; ~2 GPU-hours.
set -euo pipefail
source "$(dirname "$0")/env.sh"
source scripts/lca_env.sh
vllm_env
export IKV_ASYNC_LOAD=1
DS=$R/lca15b_g8/draft_scores.jsonl
DRAFT_GB=${DRAFT_GB:-4.1}; TARGET_GB=${TARGET_GB:-6.0}
need $DS $R/v_lca15b/kv $R/e11_14b/qids.jsonl $R/e11_14b/qids22.jsonl $R/e11_32b/pools.txt
same() {  # latency answers of a split run vs the one-process run, by question
  $PY - "$1" "$2" <<'PY'
import json, sys
a = {x["qid"]: x for x in map(json.loads, open(sys.argv[1])) if x.get("pass_") == "latency"}
b = {x["qid"]: x for x in map(json.loads, open(sys.argv[2])) if x.get("pass_") == "latency"}
q = sorted(set(a) & set(b))
print(f"same answer as the one-process run {sum(a[k]['answer'] == b[k]['answer'] for k in q)}/{len(q)}")
PY
}
for t in ${SPLIT_TARGETS:-32b}; do
  case $t in 32b) M=$M32; Q=$R/e11_14b/qids22.jsonl ;; 14b) M=$M14; Q=$R/e11_14b/qids.jsonl ;; *) echo "unknown $t"; exit 1 ;; esac
  D=$R/e11_$t; need $R/v_lca$t/kv
  for b in 10 20; do
    rm -rf $D/split_b$b
    $VPY experiments/e11_composed.py --target $M --draft $M15 --target-stores $R/v_lca$t/kv --draft-stores $R/v_lca15b/kv \
      --data data/lca --subset inproject --hf-scores $DS --gen 8 --budget 0.$b --n 24 --per-doc 2 --burst-reps 3 --pin-stores \
      --kv-gb $TARGET_GB --draft-kv-gb $DRAFT_GB --qids $Q --passes latency,burst --split --run $D/split_b$b
    same $D/split_b$b/composed.jsonl $D/composed_b$b/composed.jsonl
    $PY -c "import json,sys; print('$t split $b% burst req/s', [round(json.loads(l)['req_per_s'], 3) for l in open(sys.argv[1])])" $D/split_b$b/burst_summary.jsonl
  done
done

# GPU prefix caching alone at 32B, at the equal-memory offload pool of 11
D=$R/e11_32b
POOL=$(grep -oE "pool [0-9.]+ GiB" $D/pools.txt | head -1 | grep -oE "[0-9.]+")
rm -rf $D/apc_grouped
$VPY experiments/e8_vllm_serving.py --data data/lca --subset inproject --n 24 --per-doc 2 --passes latency,burst --burst-reps 3 \
    --draft-scores $DS --qids $R/e11_14b/qids22.jsonl --mode apc --order grouped --model $M32 --stores $R/v_lca15b/kv \
    --kv-gb $POOL --run $D/apc_grouped
$PY - $D/apc_grouped <<'PY'
import json, sys, numpy as np
from pathlib import Path
d = Path(sys.argv[1])
lat = [r for r in map(json.loads, open(d / "serving.jsonl")) if r["pass_"] == "latency"]
hit = [r["ttft_s"] for r in lat if r.get("num_cached_tokens", 0) > r["prompt_tokens"] / 2]
miss = [r["ttft_s"] for r in lat if r.get("num_cached_tokens", 0) <= r["prompt_tokens"] / 2]
print(f"32B prefix caching, grouped order: idle TTFT p50 hits {np.median(hit):.3f} s (n={len(hit)}), misses {np.median(miss):.3f} s (n={len(miss)})")
print("burst req/s", [round(json.loads(l)["req_per_s"], 3) for l in open(d / "burst_summary.jsonl")])
PY
echo SPLIT_APC_DONE
