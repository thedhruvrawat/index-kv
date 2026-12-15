#!/usr/bin/env bash
# 13 NarrativeQA prose (Figure 4, Figure 11a, Table 7): 7 screenplays of <= 46K tokens, 209 questions, reader
# Llama-3.1-8B-Instruct (bf16, native Llama RoPE, no YaRN), draft Llama-3.2-3B-Instruct (12 generated tokens), answers
# judged by a local Qwen2.5-7B-Instruct (answer equivalence against the two gold answers).
#   data/narrativeqa         rebuilt from the public dataset by scripts/import_narrativeqa.py (01 does not do this)
#   R/nqa8b/kv, R/nqa3b/kv   8B reader and 3B draft stores (default system prompt: no IKV_SYSTEM)
#   R/nqa8b/grid             e3 arms: full, snapkv (tokens) and quest (resident references), snapkv_pages, bm25_pages,
#                            random, draft_attn (3B draft), key summaries (keysum: fixed-region queries + per-page min/max
#                            keys; the Figure 4 diagnostic keysum_exact, keysum_fullq and the mean-key variants),
#                            embed8_pages / rerank8_pages (Qwen3-Embedding-8B, + Qwen3-Reranker-8B over the top 150 pages)
#   R/nqa8b/lingua, longlingua   LLMLingua-2 and LongLLMLingua (Qwen2.5-1.5B compressor) at the page arms' token budget
#   R/nqa8b/merged           all rows + judged.jsonl;  R/analysis/prose_report.txt (accuracy and paired differences)
# Figure 4 reads 10%: keysum 18.7, keysum_exact 23.0, keysum_fullq 26.3, snapkv_pages 31.6 (whole-context queries, exact
# keys), draft_attn 29.7, full 34.4.
# The public story text is slightly longer than the copy we used (page header and footer, ~1% of the characters), so
# the numbers can shift a little (see import_narrativeqa.py).
# Optional judge calibration: CALIB=<verdicts.jsonl> (format in experiments/judge_local.py). The report's calibration
# used GPT-5 verdicts that are not public.
# Needs: GPU >= 24 GB (A30 measured; the 8B in bf16 plus a 46K-token cache); host RAM >= 64 GB; /dev/shm: not used;
# disk ~45 GB (8B stores, 128 KiB/token) + ~40 GB (3B, 112 KiB/token); ~10-12 GPU-hours (Quest dominates).
set -euo pipefail
source "$(dirname "$0")/env.sh"
unset IKV_YARN IKV_SYSTEM               # prose: native Llama RoPE, the default system prompt
M8=${M8:-unsloth/Meta-Llama-3.1-8B-Instruct}; M3L=${M3L:-unsloth/Llama-3.2-3B-Instruct}; JUDGE=${JUDGE:-Qwen/Qwen2.5-7B-Instruct}
D=${NQA_DATA:-data/narrativeqa}
[ -e $D/import_report.json ] || $PY scripts/import_narrativeqa.py --out $D
N=$R/nqa8b; N3=$R/nqa3b; mkdir -p $N $N3
CAP="--max-doc-tokens 46000"
$PY experiments/e0_prefill.py $CAP --data $D --run $N --model $M8 --dtype $DT --device cuda --replay 1
$PY experiments/e0_prefill.py $CAP --data $D --run $N3 --model $M3L --dtype $DT --device cuda --replay 0
$PY experiments/e7_scores.py --data $D --stores $N3/kv --run $N3 --model $M3L --dtype $DT --max-new 12 --no-infl
I="Given a question about a story, retrieve the passages that answer it"
$PY scripts/embed_orders.py --data $D --stores $N/kv $CAP --embed-model Qwen/Qwen3-Embedding-8B --query-prompt "Instruct: $I
Query: " --reranker Qwen/Qwen3-Reranker-8B --instruction "$I" --rerank-top 150 --out $N/orders_q8b.jsonl

E3="$PY experiments/e3_fidelity.py $CAP --data $D --model $M8 --dtype $DT --device cuda --stores $N/kv --run $N/grid
    --prov-modes precise --positions true --max-new 16 --no-probe --no-tf"
$E3 --budgets 0.02,0.05,0.1,0.2 --arms bm25_pages,random,quest,snapkv,snapkv_pages,keysum
$E3 --budgets 0.02,0.05,0.1,0.2 --arms embed8_pages,rerank8_pages \
    --given embed8_pages=$N/orders_q8b.jsonl:embed_order --given rerank8_pages=$N/orders_q8b.jsonl:rerank_order
$E3 --budgets 0.05,0.1,0.2 --arms draft_attn --draft-scores $N3/draft_scores.jsonl
$E3 --budgets 0.05,0.1,0.2 --arms keysum_exact,keysum_fullq,keysum_mean,keysum_fullq_mean      # Figure 4 diagnostic

E4="$PY experiments/e4_text_vs_kv.py --data $D --model $M8 --dtype $DT --device cuda --stores $N/kv --budgets 0.05,0.1,0.2
    --max-new 16 --prov-dir /nonexistent"
$E4 --run $N/lingua_e4 --arms lingua
$PY scripts/e4_to_fidelity.py --e4 $N/lingua_e4/text_vs_kv.jsonl --out $N/lingua/fidelity.jsonl --data $D
# LongLLMLingua: contexts first with only the compressor loaded (its logits do not fit next to the 8B), then the reader
$PY scripts/longlingua_compress.py --data $D --stores $N/kv $CAP --budgets 0.05,0.1,0.2 --reader $M8 --out $N/longlingua_ctx.jsonl
$E4 --run $N/longlingua_e4 --arms longlingua --longlingua-file $N/longlingua_ctx.jsonl
$PY scripts/e4_to_fidelity.py --e4 $N/longlingua_e4/text_vs_kv.jsonl --out $N/longlingua/fidelity.jsonl --data $D

$PY scripts/merge_runs.py --shards $N/grid,$N/lingua,$N/longlingua --out $N/merged --files fidelity.jsonl
$PY experiments/judge_local.py --model $JUDGE --device cuda --data $D --answers $N/merged/fidelity.jsonl --out $N/merged/judged.jsonl
$PY scripts/analyze_prose.py --runs $R --run nqa8b/merged
if [ -n "${CALIB:-}" ]; then
  $PY experiments/judge_local.py --model $JUDGE --device cuda --calibrate "$CALIB" --out $R/analysis/judge_calibration.jsonl
fi
echo PROSE_DONE
