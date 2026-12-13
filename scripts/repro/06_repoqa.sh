#!/usr/bin/env bash
# 06 RepoQA (needle functions: reproduce a described function verbatim; pass = similarity >= 0.8), Qwen2.5-Coder-7B,
# repositories <= 64K tokens (46 of 50, 444 questions), processed in 8 shards by size (as measured; shards 0-3 hold the
# 223 questions of the 5% comparisons).
#   symbol index: tree-sitter functions searched with Qwen3-Embedding-0.6B (index_embedding2_flat) vs the full cache
#   whole pages vs per-head tokens: SnapKV scores summed per page (snapkv_pages) vs per-head SnapKV (shards 0-3, 5%)
#   positions (2 repositories per language, 57 q, 10%): true positions, compact positions with re-rotated keys,
#   and packing without re-rotation (mismatch)
#   stored KV vs re-prefilled text of the same pages (e4, flat symbol index), and KV + the top unit as text (kvrt1)
# Output: R/analysis/code_report.txt.
# Needs: data/repoqa (01); GPU >= 24 GB (A30 measured); host RAM >= 64 GB; /dev/shm: not used; disk ~100 GB;
# ~12-15 GPU-hours (640-token answers).
set -euo pipefail
source "$(dirname "$0")/env.sh"
source scripts/code_env.sh
C=$R/code7b; mkdir -p $C/kv
mapfile -t SH8 < <($PY -c "
import json; r=json.load(open('data/repoqa/import_report.json')); d=sorted(r, key=lambda k: -r[k]['chars'])
[print(','.join(d[i::8])) for i in range(8)]")
SUB=$($PY -c "
import json; r=json.load(open('data/repoqa/import_report.json')); docs=sorted(r, key=lambda k: -r[k]['chars']); by={}
[by.setdefault(d.split('__')[0], []).append(d) for d in docs]
print(','.join(d for l in by for d in by[l][:2]))")
E3="$PY experiments/e3_fidelity.py --max-doc-tokens 64000 --data data/repoqa --model $M7 --dtype $DT --device cuda
    --prov-modes precise --max-new 640 --code-metric --no-probe --no-tf"
QR="Instruct: Given a description of a function, retrieve the code of that function
Query: "
for i in 0 1 2 3 4 5 6 7; do
  S=$C/s$i; mkdir -p $S
  $PY experiments/e0_prefill.py --max-doc-tokens 64000 --data data/repoqa --model $M7 --dtype $DT --device cuda --run $S --docs ${SH8[$i]} --replay 0 --chunk 2048
  for d in $S/kv/*; do ln -sfn "$(realpath $d)" $C/kv/; done
  $E3 --positions true --stores $S/kv --run $S --docs ${SH8[$i]} --budgets 0.05,0.1 --arms embed2_pages,index_embedding2_flat --embed2-query-prompt "$QR"
  $E3 --positions true --stores $S/kv --run $S --docs ${SH8[$i]} --budgets 0.1,0.2 --arms index_embedding_flat,bm25_pages,random,snapkv
  if [ $i -le 3 ]; then
    $E3 --positions true --stores $S/kv --run $S --docs ${SH8[$i]} --budgets 0.05 --arms snapkv,snapkv_pages
  fi
  $PY experiments/e4_text_vs_kv.py --data data/repoqa --model $M7 --dtype $DT --device cuda --stores $S/kv --run $C/e4/s$i \
      --docs ${SH8[$i]} --budgets 0.05,0.1 --max-new 640 --arms kv,text,kvrt1 --prov-dir /nonexistent --flat
done
$E3 --stores $C/kv --run $C/ablate --docs $SUB --budgets 0.1 --positions true,compact,mismatch --arms index_lexical_flat
$PY scripts/analyze_code.py --runs $R
cat $R/analysis/code_report.txt
