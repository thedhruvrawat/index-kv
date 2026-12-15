#!/usr/bin/env bash
# 04 Quality on Long Code Arena completion (414 inproject questions over 127 contexts <= 90K tokens), Qwen2.5-Coder-7B in
# HF transformers: exact match of the first generated code line, full cache vs each selector at 5 / 10 / 20% of the
# context pages (plus the fixed region), keys at their original positions.
#   arms (Table 2): full (always), d15g8_attn (1.5B draft, 8 tokens), draft_attn (3B draft, 48 tokens), snapkv_pages,
#   snapkv (tokens) and quest (resident references: they need the whole 7B cache on the GPU), bm25_pages, embed_pages
#   (bge-small), embed2_pages (Qwen3-Embedding-0.6B), symbol index searched with BM25 / bge-small / Qwen3-Embedding-0.6B
#   (index_lexical_flat, index_embedding_flat, index_embedding2_flat), random, random at 0% (= fixed region only),
#   Qwen3-Embedding-8B pages + Qwen3-Reranker-8B (embed8_pages, rerank8_pages), LLMLingua-2 at the same token budget.
#   EXTRA=1 (with 03 EXTRA=1): the 1.5B draft at 16 and 48 tokens and the 0.5B draft (Table 2, Figure 13).
# Output: R/analysis/lca_em_report.txt (per arm and budget with 95% CIs clustered by context, and paired differences).
# Needs: 02 and 03; GPU >= 24 GB (A30 measured); host RAM >= 64 GB; /dev/shm: not used; disk: ~1 GB of results
# beyond 02's stores; ~20-25 GPU-hours on an A30 (Quest's full-cache decode dominates; drop quest from
# ARMS to save about a third). The 8B encoders run before the reader (they do not fit next to it).
set -euo pipefail
source "$(dirname "$0")/env.sh"
source scripts/lca_env.sh
need $R/lca7b/kv $R/lca15b_g8/draft_scores.jsonl $R/lca3b/draft_scores.jsonl
L=$R/lca7b
E3="$PY experiments/e3_fidelity.py --max-doc-tokens 90000 --data data/lca --model $M7 --dtype $DT --device cuda --stores $L/kv
    --subset inproject --prov-modes precise --positions true --max-new 48 --line-metric --no-probe --no-tf"
ARMS=${ARMS:-index_embedding_flat,index_lexical_flat,bm25_pages,embed_pages,snapkv,snapkv_pages,quest,random}
Q8="Given the code before the cursor, retrieve repository code that the next line will use"

$E3 --run $L/inproject_grid --budgets 0.05,0.1,0.2 --arms $ARMS
$E3 --run $L/inproject_grid --budgets 0.0 --arms random
$E3 --run $L/inproject_grid --budgets 0.05,0.1,0.2 --arms embed2_pages,index_embedding2_flat --embed2-query-prompt "Instruct: $Q8
Query: "
$E3 --run $L/inproject_d15g --budgets 0.05,0.1,0.2 --arms d15g8_attn --given d15g8_attn=$R/lca15b_g8/draft_scores.jsonl:attn_order
$E3 --run $L/inproject_draft --budgets 0.05,0.1,0.2 --arms draft_attn --draft-scores $R/lca3b/draft_scores.jsonl
if [ "${EXTRA:-0}" = 1 ]; then    # 03 EXTRA=1 orders: 1.5B at 16 and 48 tokens, 0.5B draft
  $E3 --run $L/inproject_d15g --budgets 0.05,0.1,0.2 --arms d15g16_attn --given d15g16_attn=$R/lca15b_g16/draft_scores.jsonl:attn_order
  $E3 --run $L/inproject_d15 --budgets 0.05,0.1,0.2 --arms d15_attn --draft-prefix d15 --draft-scores $R/lca15b/draft_scores.jsonl
  $E3 --run $L/inproject_d05 --budgets 0.05,0.1,0.2 --arms d05_attn --draft-prefix d05 --draft-scores $R/lca05b/draft_scores.jsonl
fi

# strongest text retrieval: dense pages from Qwen3-Embedding-8B, top 50 reranked by Qwen3-Reranker-8B
$PY scripts/embed_orders.py --data data/lca --subset inproject --stores $L/kv --max-doc-tokens 90000 \
    --embed-model Qwen/Qwen3-Embedding-8B --query-prompt "Instruct: $Q8
Query: " --reranker Qwen/Qwen3-Reranker-8B --instruction "$Q8" --rerank-top 50 --rerank-max-len 1024 --out $L/orders_q8b.jsonl
$E3 --run $L/inproject_q8b --budgets 0.05,0.1,0.2 --arms embed8_pages,rerank8_pages \
    --given embed8_pages=$L/orders_q8b.jsonl:embed_order --given rerank8_pages=$L/orders_q8b.jsonl:rerank_order

# LLMLingua-2: the whole context compressed to the page arms' token budget, then prefilled as text
$PY experiments/e4_text_vs_kv.py --data data/lca --subset inproject --model $M7 --dtype $DT --device cuda --stores $L/kv \
    --run $L/lingua_e4 --budgets 0.05,0.1,0.2 --max-new 48 --arms lingua --prov-dir /nonexistent
$PY scripts/e4_to_fidelity.py --e4 $L/lingua_e4/text_vs_kv.jsonl --out $L/inproject_lingua/fidelity.jsonl --data data/lca --line-metric

for m in em es; do
  $PY scripts/analyze_lcb.py --runs $R --metric $m --name lca_$m --title "Long Code Arena completion, inproject lines" \
      --glob "lca7b/inproject*/fidelity.jsonl" --block-glob none
done
cat $R/analysis/lca_em_report.txt
