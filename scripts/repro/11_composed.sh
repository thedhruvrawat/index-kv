#!/usr/bin/env bash
# 11 The composed system measured end to end (E11): the 1.5B draft and the target as two vLLM engines in ONE process on
# one GPU. Per request the draft loads its whole stored context, generates 8 tokens, and scores pages by its own attention
# inside vLLM; the fixed region + the top 10% (or 20%) pages are then loaded for the target at their original positions.
# Nothing is precomputed. Baseline: vLLM native CPU offload of whole contexts with the SAME device memory (its pool is the
# composed run's peak minus the offload engine's own non-pool footprint, both measured with nvidia-smi).
# Offload protocol: idle TTFT from one latency pass; bursts in FRESH engines (one burst per process, 3 processes) whose
# CPU buffer holds only the contexts, so the burst's questions are new (as for the composed system, which never caches).
#   7B           the 24 requests of 07 (R/e8_off_eq/serving.jsonl; copy it here if 07 ran on another machine)
#   14B AWQ      12 of those contexts (every other by length) x 2 questions = 24 requests, at 10% and 20%
#   32B AWQ      the 14B set minus its largest context (22 requests): their whole KV must fit the offload buffer
#   Qwen3-32B    the same 22 requests (non-thinking mode, Qwen3's YaRN recipe), same 1.5B Qwen2.5-Coder draft
# Outputs per target under R/e11_<t>/: composed_b{10,20}/ and offload_latency/, offload_fresh_{0,1,2}/ (serving.jsonl,
# burst_summary.jsonl), *.peak.txt (MiB), pools.txt; summary in R/e11_summary.txt (idle TTFT, burst req/s, and for
# Figure 8 the median draft / selection / target stage times and the overlap of the chosen pages with the HF orders).
# Needs: one NVIDIA A100 40 GB (measured: A100-PCIE 40 GB); vLLM env (00); R/lca15b_g8/draft_scores.jsonl (03, HF orders:
# they define the request set and give the page-overlap check); /dev/shm >= 100 GiB for the 32B baselines (the measured
# machine had 126 GiB; populating 106 GiB failed there) and enough host RAM for the pinned stores on top; disk ~250 GB.
# ~10 GPU-hours. TARGETS="7b 14b 32b q3" selects targets.
set -euo pipefail
source "$(dirname "$0")/env.sh"
source scripts/lca_env.sh
vllm_env
export IKV_ASYNC_LOAD=1                     # asynchronous page loads (WAITING_FOR_REMOTE_KVS) for the connector
DS=$R/lca15b_g8/draft_scores.jsonl
Q7=${Q7:-$R/e8_off_eq/serving.jsonl}
need $DS $Q7
TARGETS=${TARGETS:-"7b 14b 32b q3"}
DRAFT_GB=${DRAFT_GB:-4.1}; TARGET_GB=${TARGET_GB:-6.0}   # composed pools (GiB): draft / target (7B target: 4.1)
PROBE7=${PROBE7:-4.1}; PROBE14=${PROBE14:-9.0}; PROBE32=${PROBE32:-14.0}   # offload probe pools (GiB)
OFF7=${OFF7:-56}; OFF14=${OFF14:-90}; OFF32=${OFF32:-100}                  # offload buffers in /dev/shm (GiB)
DOCS24=$($PY -c "import json,sys; print(','.join(sorted({json.loads(l)['doc_id'] for l in open(sys.argv[1])})))" $Q7)
V7=$R/v_lca7b; V15=$R/v_lca15b                       # stores built by vLLM (e0v) for these contexts
$VPY experiments/e0v_vllm_prefill.py --data data/lca --subset inproject --model $M7 --run $V7 --docs $DOCS24 --max-doc-tokens 48000
$VPY experiments/e0v_vllm_prefill.py --data data/lca --subset inproject --model $M15 --run $V15 --docs $DOCS24 --max-doc-tokens 48000

E8="$VPY experiments/e8_vllm_serving.py --data data/lca --subset inproject --n 24 --per-doc 2 --draft-scores $DS"
e11() {  # e11 <target> <target stores> <qids> <budget> <passes> <run> [extra]
  local t=$1 ts=$2 q=$3 b=$4 p=$5 run=$6; shift 6
  $VPY experiments/e11_composed.py --target $t --draft $M15 --target-stores $ts --draft-stores $V15/kv --data data/lca \
    --subset inproject --hf-scores $DS --gen 8 --budget $b --n 24 --per-doc 2 --burst-reps 3 --pin-stores \
    --kv-gb ${TGT_GB:-$TARGET_GB} --draft-kv-gb $DRAFT_GB --qids $q --passes $p --run $run "$@"
}
eqpool() {  # equal-memory offload pool (GiB) = composed peak - (offload probe peak - probe pool)
  $PY -c "import sys; p=lambda f: float(open(f).read())/1024; print(round(p(sys.argv[1]) - (p(sys.argv[2]) - float(sys.argv[3])), 3))" "$@"
}
compare() {  # compare <tag> <model> <stores> <qids> <probe pool> <offload GiB> <composed peak file>
  local tag=$1 m=$2 st=$3 q=$4 probe=$5 off=$6 cpeak=$7 D=$R/e11_$1 pool
  mem_start $D/offprobe; $E8 --mode offload --model $m --stores $st --qids $q --run $D/offprobe --offload-gb $off --kv-gb $probe --passes latency,burst --burst-reps 1; mem_stop $D/offprobe
  pool=$(eqpool $cpeak $D/offprobe.peak.txt $probe)
  echo "$tag equal-memory offload pool $pool GiB (composed peak $(cat $cpeak) MiB, probe peak $(cat $D/offprobe.peak.txt) MiB at a $probe GiB pool)" | tee -a $D/pools.txt
  $E8 --mode offload --model $m --stores $st --qids $q --run $D/offload_latency --offload-gb $off --kv-gb $pool --passes latency
  for i in 0 1 2; do
    mem_start $D/offload_fresh_$i
    $E8 --mode offload --model $m --stores $st --qids $q --run $D/offload_fresh_$i --offload-gb $off --kv-gb $pool --passes burst --burst-reps 1
    mem_stop $D/offload_fresh_$i
  done
  $PY scripts/offload_hits.py $D/offload_latency/serving.jsonl $st || echo "WARNING $tag: some offload rows did not get their whole context from the buffer"
}

if [[ " $TARGETS " == *" 7b "* ]]; then
  D=$R/e11_7b; mkdir -p $D
  mem_start $D/composed_b10; TGT_GB=$DRAFT_GB e11 $M7 $V7/kv $Q7 0.1 latency,burst $D/composed_b10; mem_stop $D/composed_b10
  compare 7b $M7 $V7/kv $Q7 $PROBE7 $OFF7 $D/composed_b10.peak.txt
fi

if [[ " $TARGETS " == *" 14b "* || " $TARGETS " == *" 32b "* || " $TARGETS " == *" q3 "* ]]; then
  D=$R/e11_14b; mkdir -p $D
  # 12 of the 24 contexts (every other one by length, each with >= 2 inproject questions in the HF orders) x 2 questions
  $PY - $DS $V15/kv $D $DOCS24 <<'PY'
import json, sys
from pathlib import Path
ds, st, D, docs = sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3]), sys.argv[4].split(",")
qs = [json.loads(l) for l in open("data/lca/questions.jsonl")]
hf = {json.loads(l)["qid"] for l in open(ds)}
by = {}
for q in qs:
    if "inproject" in q.get("subsets", []) and q["qid"] in hf:
        by.setdefault(q["doc_id"], []).append(q["qid"])
L = {d: json.load(open(st / d / "meta.json"))["L"] for d in docs}
two = sorted([d for d in docs if len(by.get(d, [])) >= 2], key=lambda d: -L[d])[::2][:12]
assert len(two) == 12, len(two)
rows = [{"qid": qid, "doc_id": d, "L": L[d]} for d in two for qid in by[d][:2]]
(D / "qids.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
(D / "docs12.txt").write_text(",".join(two))
big = max(two, key=lambda d: L[d])           # 32B / Qwen3: drop the largest context so the whole KV fits the buffer
(D / "qids22.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows if r["doc_id"] != big))
print("contexts", [L[d] for d in two], "14B KV GiB", round(sum(L[d] for d in two) * 192 / 2**20, 1))
PY
fi
DOCS12=$(cat $R/e11_14b/docs12.txt 2>/dev/null || true)

if [[ " $TARGETS " == *" 14b "* ]]; then
  D=$R/e11_14b; Q=$D/qids.jsonl
  $VPY experiments/e0v_vllm_prefill.py --data data/lca --subset inproject --model $M14 --run $R/v_lca14b --docs $DOCS12 --max-doc-tokens 48000
  mem_start $D/composed_b10; e11 $M14 $R/v_lca14b/kv $Q 0.1 validate,latency,burst $D/composed_b10; mem_stop $D/composed_b10
  mem_start $D/composed_b20; e11 $M14 $R/v_lca14b/kv $Q 0.2 latency,burst $D/composed_b20; mem_stop $D/composed_b20
  compare 14b $M14 $R/v_lca14b/kv $Q $PROBE14 $OFF14 $D/composed_b10.peak.txt
fi

for t in 32b q3; do
  [[ " $TARGETS " == *" $t "* ]] || continue
  D=$R/e11_$t; mkdir -p $D; Q=$R/e11_14b/qids22.jsonl
  if [ $t = q3 ]; then M=$MQ3; export IKV_NO_THINK=1 IKV_YARN_ORIG=32768; else M=$M32; fi   # Qwen3: no think blocks, YaRN over 32K
  $VPY experiments/e0v_vllm_prefill.py --data data/lca --subset inproject --model $M --run $R/v_lca$t --docs $DOCS12 --max-doc-tokens 48000
  mem_start $D/composed_b10; e11 $M $R/v_lca$t/kv $Q 0.1 validate,latency,burst $D/composed_b10; mem_stop $D/composed_b10
  mem_start $D/composed_b20; e11 $M $R/v_lca$t/kv $Q 0.2 latency,burst $D/composed_b20; mem_stop $D/composed_b20
  compare $t $M $R/v_lca$t/kv $Q $PROBE32 $OFF32 $D/composed_b10.peak.txt
  unset IKV_NO_THINK IKV_YARN_ORIG
done

# summary: idle TTFT p50 (latency pass) and burst req/s per repetition, composed vs fresh-engine offload
$PY - $R $TARGETS <<'PY' | tee $R/e11_summary.txt
import json, sys, numpy as np
from pathlib import Path
R = Path(sys.argv[1])
def rows(d, f): p = d / f; return [json.loads(l) for l in open(p)] if p.exists() else []
for t in sys.argv[2:]:
    D = R / f"e11_{t}"
    for name in ("composed_b10", "composed_b20", "offload_latency"):
        lat = [r["ttft_s"] for r in rows(D / name, "serving.jsonl" if name.startswith("offload") else "composed.jsonl")
               if r.get("pass_", "latency") == "latency" and "ttft_s" in r]
        if lat:
            print(f"{t:4s} {name:16s} idle TTFT p50 {np.median(lat):.3f} s (n={len(lat)})")
        if name.startswith("composed"):      # Figure 8 stage times and the page overlap with the offline (HF) orders
            st = [r for r in rows(D / name, "composed.jsonl") if r.get("pass_") == "latency" and "draft_s" in r]
            if st:
                med = lambda k: np.median([r[k] for r in st])
                ov = [r["overlap_hf"] for r in st if r.get("overlap_hf") is not None]
                print(f"{t:4s} {name:16s} stages p50: draft {med('draft_s'):.3f} s, selection {1000 * med('select_s'):.1f} ms, "
                      f"target {med('target_ttft_s'):.3f} s; pages shared with the HF orders {100 * np.mean(ov) if ov else float('nan'):.1f}%")
    for name in ("composed_b10", "composed_b20", "offload_fresh_0", "offload_fresh_1", "offload_fresh_2"):
        b = [r.get("req_per_s") for r in rows(D / name, "burst_summary.jsonl")]
        if b:
            print(f"{t:4s} {name:16s} burst req/s {', '.join(f'{x:.3f}' for x in b if x is not None)}")
PY
echo COMPOSED_DONE
