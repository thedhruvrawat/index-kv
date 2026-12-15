#!/usr/bin/env bash
# 15 Quality with larger targets on the A30 (Figure 12, Table 12, the 32B offload row of Table 8), target path in vLLM
# with precomputed page orders (no selection time), LCA inproject questions, up to 5 per context, 10% budget.
#   14B AWQ, contexts <= 32K (152 questions over 50 contexts), every engine a 9.0 GiB pool:
#     R/e8_14b          recompute (= whole-context reference), our full load, sparse (1.5B draft, 8 tokens), text
#                       -> paired_em.txt (also "our full load minus whole": identical answers, +0.0)
#     R/e8_14b_sel_*    whole context (our full load) vs draft, BM25 pages and Qwen3-Embedding-8B + Qwen3-Reranker-8B
#                       pages (the 7B's orders from 04: the Qwen2.5 tokenizer is shared) -> R/analysis/lca14b_selectors.txt
#   32B AWQ, contexts <= 28K (109 questions over 38 contexts): R/e8_32b whole context (our full load, half the weights
#     offloaded) vs sparse and text (weights resident) -> paired_em.txt
#   R/e8_32b_off8     vLLM native KV offload with half the weights offloaded, 8 contexts (Table 8, 32B offload row; as
#                     measured, its request set comes from the 3B orders of 03, so it differs from the 24-request set)
# Needs: 03 (R/lca15b_g8), 04 (R/lca7b/orders_q8b.jsonl); one GPU 24 GB (A30 measured); host RAM >= 96 GB;
# /dev/shm >= 48 GiB (32B offload); disk ~220 GB (14B stores <= 32K) and ~205 GB (32B <= 28K), shared with 10 (stores
# that exist are reused; delete each set after its part if disk is short). ~10 GPU-hours.
set -euo pipefail
source "$(dirname "$0")/env.sh"
DS=$R/lca15b_g8/draft_scores.jsonl
need $DS $DS3 $R/lca7b/orders_q8b.jsonl
POOL14=${POOL14:-9.0}
mkdir -p $R/analysis

# 14B
( source scripts/lca_env.sh; vllm_env
  $VPY experiments/e0v_vllm_prefill.py --data data/lca --subset inproject --model $M14 --run $R/lca14b --max-doc-tokens 32000 )
A="--n 1000 --per-doc 5 --max-doc-tokens 32000 --kv-gb $POOL14 --draft-scores $DS"
D=$R/e8_14b; rm -rf $D
e8 recompute $M14 $R/lca14b/kv $D $A --passes latency
for m in sparse text fullload; do e8 $m $M14 $R/lca14b/kv $D $A --passes latency,burst; done
$PY scripts/analyze_e8.py --run $D
$PY scripts/paired_e8.py --run $D --pairs sparse:recompute,text:recompute,fullload:recompute,sparse:text

( source scripts/lca_env.sh
  $PY scripts/baseline_orders.py --data data/lca --subset inproject --stores $R/lca14b/kv --kind bm25 --out $R/lca14b/orders_bm25.jsonl )
$PY - $R/lca7b/orders_q8b.jsonl $R/lca14b/orders_rerank8.jsonl <<'PY'
import json, sys
with open(sys.argv[2], "w") as f:
    for l in open(sys.argv[1]):
        r = json.loads(l)
        f.write(json.dumps(dict(qid=r["qid"], doc_id=r["doc_id"], attn_order=r.get("rerank_order") or r["embed_order"])) + "\n")
PY
S="--n 1000 --per-doc 5 --max-doc-tokens 32000 --kv-gb $POOL14 --passes latency"
rm -rf $R/e8_14b_sel_full $R/e8_14b_sel_draft $R/e8_14b_sel_bm25 $R/e8_14b_sel_rerank8
e8 fullload $M14 $R/lca14b/kv $R/e8_14b_sel_full $S --draft-scores $DS
e8 sparse $M14 $R/lca14b/kv $R/e8_14b_sel_draft $S --draft-scores $DS
e8 sparse $M14 $R/lca14b/kv $R/e8_14b_sel_bm25 $S --draft-scores $R/lca14b/orders_bm25.jsonl
e8 sparse $M14 $R/lca14b/kv $R/e8_14b_sel_rerank8 $S --draft-scores $R/lca14b/orders_rerank8.jsonl
$PY scripts/paired_runs.py --full $R/e8_14b_sel_full "1.5B draft (8 tokens)=$R/e8_14b_sel_draft" "BM25 pages=$R/e8_14b_sel_bm25" \
    "Qwen3 8B embed + rerank=$R/e8_14b_sel_rerank8" | tee $R/analysis/lca14b_selectors.txt

# 32B
OFF='{"offload_group_size": 4, "offload_num_in_group": 2, "offload_prefetch_step": 1}'
RES='{"max_num_batched_tokens": 2048, "enforce_eager": true}'
( source scripts/lca_env.sh; vllm_env
  $VPY experiments/e0v_vllm_prefill.py --data data/lca --subset inproject --model $M32 --run $R/lca32b --max-doc-tokens 28000 --engine-args "$OFF" )
A="--n 1000 --per-doc 5 --max-doc-tokens 28000 --max-q-tokens 4096 --draft-scores $DS"
D=$R/e8_32b; rm -rf $D
e8 fullload $M32 $R/lca32b/kv $D $A --passes latency --gpu-mem 0.93 --engine-args "$OFF"
for m in sparse text; do e8 $m $M32 $R/lca32b/kv $D $A --passes latency,burst --gpu-mem 0.95 --engine-args "$RES"; done
$PY scripts/analyze_e8.py --run $D
$PY scripts/paired_e8.py --run $D --pairs sparse:fullload,text:fullload,sparse:text
D=$R/e8_32b_off8; rm -rf $D
e8 offload $M32 $R/lca32b/kv $D --n 8 --max-doc-tokens 28000 --max-q-tokens 4096 --passes latency,burst \
    --offload-gb 48 --gpu-mem 0.93 --engine-args "$OFF"
$PY scripts/analyze_e8.py --run $D
cat $R/e8_14b/paired_em.txt $R/analysis/lca14b_selectors.txt $R/e8_32b/paired_em.txt $R/e8_32b_off8/e8_report.txt
echo LARGER_QUALITY_DONE
