#!/usr/bin/env bash
# 05 Agent replay: 160 cut points of OpenHands trajectories (SWE-Hero; 67 repositories; histories 16K-44K tokens). The
# history is one KV store; the question asks for the agent's next action only (one tool call). Metric: the 7B's next tool
# call (tool + command + path) from the selected pages equals its call from the whole history (fidelity to the model's
# own decision for one step, not task success). Budgets 10 / 20 / 30 / 50% of the history's pages.
#   arms: d15g8_attn (1.5B draft, 8 tokens), d15_attn (1.5B draft, 96 tokens), snapkv_pages (resident reference),
#   bm25_pages (query = last two messages), tail (recency), obsmask (observation masking), random,
#   Qwen3-Embedding-0.6B pages (embed2_pages), Qwen3-Embedding-8B pages and + Qwen3-Reranker-8B.
# Output: R/analysis/agent_report.txt. The 14B target version is in 10_larger_targets.sh.
# Needs: data/agent (01); GPU >= 24 GB (A30 measured); host RAM >= 64 GB; /dev/shm: not used; disk ~130 GB (7B stores)
# + ~65 GB (1.5B); ~6-8 GPU-hours.
set -euo pipefail
source "$(dirname "$0")/env.sh"
source scripts/agent_env.sh                # the agent system prompt is part of the stores' fixed region
A7=$R/agent7b; A15=$R/agent15b
mkdir -p $A7 $A15
$PY experiments/e0_prefill.py --max-doc-tokens 48000 --data data/agent --model $M7 --dtype $DT --device cuda --run $A7 --replay 0 --chunk 2048
$PY experiments/e0_prefill.py --max-doc-tokens 48000 --data data/agent --model $M15 --dtype $DT --device cuda --run $A15 --replay 0 --chunk 2048
$PY experiments/e7_scores.py --data data/agent --stores $A15/kv --run $A15/act --model $M15 --dtype $DT --max-new 96 --no-infl
$PY experiments/e7_scores.py --data data/agent --stores $A15/kv --run $A15/act_g8 --model $M15 --dtype $DT --max-new 8 --no-infl

E3="$PY experiments/e3_fidelity.py --max-doc-tokens 48000 --data data/agent --model $M7 --dtype $DT --device cuda --stores $A7/kv
    --run $A7/grid_act --prov-modes precise --positions true --max-new 96 --no-probe --no-tf --budgets 0.1,0.2,0.3,0.5"
QA="Given the latest steps of a software-engineering agent, retrieve the parts of its history needed for its next action"
$E3 --arms d15_attn,tail,bm25_pages,snapkv_pages,random --draft-prefix d15 --draft-scores $A15/act/draft_scores.jsonl
$E3 --arms d15g8_attn --given d15g8_attn=$A15/act_g8/draft_scores.jsonl:attn_order
$E3 --arms obsmask,embed2_pages --embed2-query-prompt "Instruct: $QA
Query: "
$PY scripts/embed_orders.py --data data/agent --stores $A7/kv --max-doc-tokens 48000 --embed-model Qwen/Qwen3-Embedding-8B \
    --query-prompt "Instruct: $QA
Query: " --reranker Qwen/Qwen3-Reranker-8B --instruction "$QA" --rerank-top 100 --rerank-max-len 1024 --rerank-batch 8 \
    --out $A7/orders_q8b.jsonl
$E3 --arms embed8_pages,rerank8_pages --given embed8_pages=$A7/orders_q8b.jsonl:embed_order --given rerank8_pages=$A7/orders_q8b.jsonl:rerank_order
$PY scripts/analyze_agent.py --runs $R --run agent7b/grid_act
cat $R/analysis/agent_report.txt
