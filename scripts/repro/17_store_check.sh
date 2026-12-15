#!/usr/bin/env bash
# 17 Store writers agree (Section 3, "Page store"): the 7B stores written by vLLM (e0v, the connector's save mode) vs the
# stores written by HF transformers (e0, step 02) for 3 contexts (the first 3, sorted, of 07's 24 requests).
#   scripts/compare_stores.py: every 4th layer, minimum page cosine of keys and values (measured: K 0.988-0.995,
#   V 0.908-0.937 over the 3 contexts), and the same sparse answers from both store sets (e8, 10% pages, 3 requests).
# The 14B check of the same section (our full load = recompute on 152 questions) is in 15_larger_quality.sh.
# Needs: 02 (R/lca7b/kv) and 07 (R/e8_off_eq/serving.jsonl); one GPU >= 24 GB; disk ~10 GB; < 1 GPU-hour.
set -euo pipefail
source "$(dirname "$0")/env.sh"
need $R/lca7b/kv $R/e8_off_eq/serving.jsonl $DS3
T=$R/store_check; rm -rf $T $R/e8_store_check_hf $R/e8_store_check_v
DOCS=$($PY -c "import json,sys; print(','.join(sorted({json.loads(l)['doc_id'] for l in open(sys.argv[1])})[:3]))" $R/e8_off_eq/serving.jsonl)
( source scripts/lca_env.sh; vllm_env
  $VPY experiments/e0v_vllm_prefill.py --data data/lca --subset inproject --model $M7 --run $T/v7 --docs $DOCS )
$PY scripts/compare_stores.py --a $T/v7/kv --b $R/lca7b/kv --docs $DOCS | tee $T/compare.txt
mkdir -p $T/hf7/kv; for d in ${DOCS//,/ }; do ln -s "$(realpath $R/lca7b/kv/$d)" $T/hf7/kv/$d; done
e8 sparse $M7 $T/hf7/kv $R/e8_store_check_hf --n 3 --passes latency
e8 sparse $M7 $T/v7/kv $R/e8_store_check_v --n 3 --passes latency
$PY - $R/e8_store_check_hf/serving.jsonl $R/e8_store_check_v/serving.jsonl <<'PY' | tee -a $T/compare.txt
import json, sys
a = {r["qid"]: r for r in map(json.loads, open(sys.argv[1]))}
for r in map(json.loads, open(sys.argv[2])):
    print(r["qid"][:60], "same answer from both store sets:", r["answer"] == a[r["qid"]]["answer"])
PY
echo STORE_CHECK_DONE
