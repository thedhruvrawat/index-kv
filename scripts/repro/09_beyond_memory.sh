#!/usr/bin/env bash
# 09 Contexts larger than the GPU (and the host buffers): Long Code Arena large_context, contexts <= 120K tokens.
# Quality (HF, 7B, 10%): full cache vs the 1.5B draft (48 tokens), tail (keep the newest 10% = truncation), BM25 pages,
# random -> R/analysis/lcalarge_em_report.txt and, split at 97K tokens, R/analysis/lcalarge_by_length.txt.
# Serving (vLLM, every engine a 4.8 GiB pool, one 85K-token request fits): our 10% pages on all 81 contexts (232
# requests); whole-context modes only on the 31 contexts <= 85K (88 requests), whose KV (111 GiB) exceeds the 56 GiB host
# buffers, in round-robin order (the worst case for an LRU host tier) -> R/e8_large2, R/e9_large2.
# Needs: data/lca_large (01); one GPU >= 24 GB; disk ~390 GB (7B stores) + ~190 GB (1.5B); /dev/shm >= 56 GiB;
# >= 128 GB host RAM; ~10 GPU-hours.
set -euo pipefail
source "$(dirname "$0")/env.sh"
source scripts/lca_env.sh
L7=$R/lcalarge7b; L15=$R/lcalarge15b; mkdir -p $L7 $L15
DS=$L15/draft_scores.jsonl
POOL=${POOL:-4.8}; OFFGB=${OFFGB:-56}; HCGB=${HCGB:-56}   # GPU KV pool, vLLM offload buffer, SGLang host pool (GiB)
$PY experiments/e0_prefill.py --max-doc-tokens 120000 --data data/lca_large --model $M7 --dtype $DT --device cuda --run $L7 --subset inproject --replay 0 --chunk 2048
$PY experiments/e0_prefill.py --max-doc-tokens 120000 --data data/lca_large --model $M15 --dtype $DT --device cuda --run $L15 --subset inproject --replay 0 --chunk 2048
$PY experiments/e7_scores.py --data data/lca_large --stores $L15/kv --run $L15 --model $M15 --dtype $DT --subset inproject --max-new 48 --no-infl
$PY experiments/e3_fidelity.py --max-doc-tokens 120000 --data data/lca_large --model $M7 --dtype $DT --device cuda --stores $L7/kv \
    --run $L7/inproject --subset inproject --prov-modes precise --positions true --max-new 48 --line-metric --no-probe --no-tf \
    --budgets 0.1 --arms d15_attn,tail,bm25_pages,random --draft-prefix d15 --draft-scores $DS
$PY scripts/analyze_lcb.py --runs $R --metric em --name lcalarge_em --title "Long Code Arena large contexts (<= 120K tokens), 7B reader, 1.5B draft" \
    --glob "lcalarge7b/inproject/fidelity.jsonl" --block-glob none
# by context length: <= 97K tokens (fits vLLM's ~97K-token pool on the A30) vs longer; 10% arms minus full, paired
$PY - $L7/inproject/fidelity.jsonl $L7/prefill_summary.jsonl <<'PY' | tee $R/analysis/lcalarge_by_length.txt
import json, sys
from pathlib import Path
sys.path.insert(0, ".")
from experiments.report import ci
rows = [json.loads(l) for l in open(sys.argv[1])]
L = {}
for p in sys.argv[2:]:
    for l in open(p):
        m = json.loads(l); L[m["doc_id"]] = m["L"]
t = {}
for r in rows:
    if r.get("positions", "true") == "true":
        t.setdefault((r["arm"], r["budget"]), {})[r["qid"]] = r
F = t[("full", 1.0)]
for name, keep in (("contexts <= 97K tokens", lambda d: L[d] <= 97000), ("contexts > 97K tokens", lambda d: L[d] > 97000)):
    qs = [q for q, r in F.items() if keep(r["doc_id"])]
    cells = [f"full {100 * sum(F[q]['em'] for q in qs) / len(qs):.1f}"]
    for arm in ("d15_attn", "tail", "bm25_pages", "random"):
        x = t.get((arm, 0.1), {})
        qa = [q for q in qs if q in x]
        if qa:
            m, lo, hi = ci([x[q]["em"] - F[q]["em"] for q in qa], [F[q]["doc_id"] for q in qa])
            cells.append(f"{arm} {100 * sum(x[q]['em'] for q in qa) / len(qa):.1f} ({100 * m:+.1f} [{100 * lo:+.1f}, {100 * hi:+.1f}])")
    print(f"{name} ({len(qs)} q): " + "; ".join(cells))
PY

D=$R/e8_large2; rm -rf $D
for m in sparse text; do
  e8 $m $M7 $L7/kv $D --data data/lca_large --draft-scores $DS --n 1000 --per-doc 3 --max-doc-tokens 120000 --budget 0.1 --passes latency,burst --kv-gb $POOL
done
e8 fullload $M7 $L7/kv $D --data data/lca_large --draft-scores $DS --n 1000 --per-doc 3 --max-doc-tokens 85000 --passes latency,burst --kv-gb $POOL
e8 offload $M7 $L7/kv $D --data data/lca_large --draft-scores $DS --n 1000 --per-doc 3 --max-doc-tokens 85000 --passes latency,burst --kv-gb $POOL --offload-gb $OFFGB
$PY scripts/analyze_e8.py --run $D
D9=$R/e9_large2; rm -rf $D9
for p in latency burst; do
  e9 sparse $D9 --data data/lca_large --stores $L7/kv --draft-scores $DS --n 1000 --per-doc 3 --max-doc-tokens 120000 --budget 0.1 --passes $p
done
for p in latency burst; do
  e9 hicache $D9 --data data/lca_large --stores $L7/kv --draft-scores $DS --n 1000 --per-doc 3 --max-doc-tokens 85000 --passes $p --hicache-gb $HCGB
done
$PY scripts/analyze_e8.py --run $D9
# idle TTFT p50 of every mode on the requests the whole-context modes could admit (contexts <= 85K tokens)
$PY - $D/serving.jsonl $D9/serving.jsonl <<'PY'
import json, sys, numpy as np
rows = [dict(json.loads(l), file=f) for f in sys.argv[1:] for l in open(f)]
lat = [r for r in rows if r["pass_"] == "latency" and "ttft_s" in r]
fit = {r["qid"] for r in lat if r["mode"] == "fullload"}
for (f, m) in sorted({(r["file"], r["mode"]) for r in lat}):
    t = [r["ttft_s"] for r in lat if r["file"] == f and r["mode"] == m and r["qid"] in fit]
    if t:
        print(f"{'sglang' if 'e9_' in f else 'vllm':6s} {m:9s} on the {len(t)} requests <= 85K: idle TTFT p50 {np.median(t):.3f} s")
PY
cat $R/analysis/lcalarge_em_report.txt $D/e8_report.txt $D9/e8_report.txt
