#!/usr/bin/env bash
# CPU smoke test of the whole pipeline in minutes, no GPU: Qwen2.5-Coder-0.5B as the target AND as its own draft, on the
# two smallest Long Code Arena contexts (~15K tokens each), one inproject question each.
#   import (data/lca) -> e0 prefill into a page store (with a replay check) -> e7 draft page orders (8 tokens) ->
#   e3 full cache vs 10% pages (draft orders, BM25, random) -> analyze_lcb report.
# The numbers mean nothing (0.5B, 2 questions); the point is that every stage runs and writes its outputs.
# Needs: `CPU=1 bash scripts/repro/00_install.sh` (or any .venv with .[code]), ~6 GB free RAM, ~2 GB disk, internet
# for the model and dataset downloads. Took ~26 min on 4 CPU cores (prefill ~4 min, draft scoring ~10 min, e3 ~10 min).
set -euo pipefail
source "$(dirname "$0")/env.sh"
R=${SMOKE_R:-$REPO/runs/smoke}; mkdir -p $R
M=${SMOKE_MODEL:-$M05}
T=${THREADS:-4}
CPU="--dtype float32 --device cpu"
source scripts/lca_env.sh
[ -e data/lca/import_report.json ] || $PY scripts/import_lca.py --out data/lca --config medium_context --inproject 3 --infile 1
DOCS=$($PY -c "
import json; r=json.load(open('data/lca/import_report.json')); qs=[json.loads(l) for l in open('data/lca/questions.jsonl')]
inp={q['doc_id'] for q in qs if 'inproject' in q['subsets']}
print(','.join(sorted([k for k in r if k in inp], key=lambda k: r[k]['chars'])[:2]))")
echo "smoke contexts: $DOCS"
t0=$(date +%s)
$PY experiments/e0_prefill.py --data data/lca --model $M $CPU --threads $T --run $R/lca05b --docs $DOCS --subset inproject --replay 1 --chunk 1024
$PY experiments/e7_scores.py --data data/lca --stores $R/lca05b/kv --run $R/lca05b_g8 --model $M $CPU --subset inproject --docs $DOCS --max-new 8 --no-infl
$PY experiments/e3_fidelity.py --data data/lca --stores $R/lca05b/kv --run $R/lca05b/inproject --model $M $CPU --threads $T \
    --subset inproject --docs $DOCS --limit-q 1 --prov-modes precise --positions true --max-new 16 --line-metric --no-probe --no-tf \
    --budgets 0.1 --arms d05_attn,bm25_pages,random --draft-prefix d05 --draft-scores $R/lca05b_g8/draft_scores.jsonl
$PY scripts/analyze_lcb.py --runs $R --metric em --name smoke_em --title "CPU smoke test (0.5B, 2 questions)" \
    --glob "lca05b/inproject/fidelity.jsonl" --block-glob none
echo "smoke test finished in $(( $(date +%s) - t0 )) s; report: $R/analysis/smoke_em_report.txt"
echo SMOKE_OK
