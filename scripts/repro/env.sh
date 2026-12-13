# Shared settings for the reproduction scripts. Every scripts/repro/NN_*.sh sources this file.
# Override any variable from the environment, e.g. `R=/data/ikv-runs bash scripts/repro/04_lca_quality.sh`.

REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
cd "$REPO"

# Where KV stores and results go. Stores are large (hundreds of GB): put R on a big local NVMe disk.
R=${R:-$REPO/runs}
mkdir -p "$R"

# Python environments made by 00_install.sh
PY=${PY:-$REPO/.venv/bin/python}             # HF transformers experiments (e0, e3, e4, e7) and every analysis script
VPY=${VPY:-$REPO/.venv-vllm/bin/python}      # vLLM 0.30.0 (e0v, e8, e11)
SPY=${SPY:-$REPO/.venv-sglang/bin/python}    # SGLang 0.5.23 (e9)

# Models (Hugging Face ids; all public)
M05=${M05:-Qwen/Qwen2.5-Coder-0.5B-Instruct}
M15=${M15:-Qwen/Qwen2.5-Coder-1.5B-Instruct}
M3=${M3:-Qwen/Qwen2.5-Coder-3B-Instruct}
M7=${M7:-Qwen/Qwen2.5-Coder-7B-Instruct}
M14=${M14:-Qwen/Qwen2.5-Coder-14B-Instruct-AWQ}
M32=${M32:-Qwen/Qwen2.5-Coder-32B-Instruct-AWQ}
MQ3=${MQ3:-Qwen/Qwen3-32B-AWQ}
DT=${DT:-bfloat16}

export TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=${PYTORCH_CUDA_ALLOC_CONF-expandable_segments:True}

# Qwen2.5-Coder's native window is 32,768 tokens and many contexts are longer: every run applies YaRN x4 (the stores
# record their RoPE settings and readers refuse a store built with different ones).
export IKV_YARN=${IKV_YARN:-4}

# vLLM settings every vLLM run needs: the connector and the RoPE-offset plugin run in-process, the V1 model runner,
# and no FlashInfer sampler (it JIT-compiles with nvcc).
vllm_env() {
  unset PYTORCH_CUDA_ALLOC_CONF
  export VLLM_ENABLE_V1_MULTIPROCESSING=0 VLLM_USE_V2_MODEL_RUNNER=0 VLLM_USE_FLASHINFER_SAMPLER=0
}

# SGLang JIT-compiles kernels: it needs the pip CUDA toolkit that its wheels bring (see 00_install.sh).
sglang_env() {
  unset PYTORCH_CUDA_ALLOC_CONF
  local cu
  cu=$("$SPY" -c "import sysconfig; print(sysconfig.get_paths()['purelib'] + '/nvidia/cu13')")
  export CUDA_HOME=$cu PATH="$cu/bin:$REPO/.venv-sglang/bin:$PATH"
}

# e8 / e9 wrappers with the defaults the measured runs used: LCA inproject questions, the LCA system prompt, and
# page orders from the 3B draft (48 generated tokens). Later arguments override earlier ones (argparse keeps the last).
DS3=${DS3:-$R/lca3b/draft_scores.jsonl}
e8() {  # e8 <mode> <model> <stores> <run> [extra e8 args]
  local mode=$1 model=$2 stores=$3 run=$4; shift 4
  ( source scripts/lca_env.sh; vllm_env
    "$VPY" experiments/e8_vllm_serving.py --mode "$mode" --model "$model" --stores "$stores" --data data/lca \
      --subset inproject --draft-scores "$DS3" --run "$run" "$@" )
}
e9() {  # e9 <mode> <run> [extra e9 args]
  local mode=$1 run=$2; shift 2
  ( source scripts/lca_env.sh; sglang_env
    "$SPY" experiments/e9_sglang_serving.py --mode "$mode" --model "$M7" --stores "$R/lca7b/kv" --data data/lca \
      --subset inproject --draft-scores "$DS3" --run "$run" "$@" )
}

# Read a run's stores into the page cache, so a store-backed mode competes with an in-RAM offload buffer fairly.
warm_stores() {  # warm_stores <serving.jsonl> <stores dir>...
  local rows=$1; shift
  for d in $("$PY" -c "import json,sys; print(' '.join(sorted({json.loads(l)['doc_id'] for l in open(sys.argv[1])})))" "$rows"); do
    for s in "$@"; do cat "$s/$d/pages.npy" > /dev/null; done
  done
}

# Peak device memory of a run (nvidia-smi sampled every 250 ms), for the equal-memory comparisons.
MEMPID=""
mem_start() { nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -lms 250 > "$1.mem.txt" & MEMPID=$!; }
mem_stop() { kill "$MEMPID" 2>/dev/null || true; MEMPID=""; sort -n "$1.mem.txt" | tail -1 > "$1.peak.txt"; }
trap '[ -n "$MEMPID" ] && kill $MEMPID 2>/dev/null || true' EXIT

need() {  # need <file>...: stop with a hint when an earlier step's output is missing
  for f in "$@"; do [ -e "$f" ] || { echo "missing $f: run the earlier step that writes it first" >&2; exit 1; }; done
}
