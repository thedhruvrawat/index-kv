#!/usr/bin/env bash
# 00 Install three uv-managed Python 3.12 environments (they cannot share one, since vLLM and SGLang pin their own torch):
#   .venv          HF transformers experiments and every analysis script (torch 2.14.1, transformers 5.22.1 as measured)
#   .venv-vllm     vLLM 0.30.0 (e0v, e8, e11)         SKIP_VLLM=1 to skip
#   .venv-sglang   SGLang 0.5.23 (e9)                 SKIP_SGLANG=1 to skip
# Needs: Linux, an NVIDIA driver recent enough for CUDA 13 wheels (we used driver 595 with CUDA 13.2 torch wheels),
# uv (https://docs.astral.sh/uv/), ~25 GB of disk for the three environments. No sudo, except libssl-dev for SGLang.
# CPU only (smoke test): CPU=1 bash scripts/repro/00_install.sh   (installs .venv with CPU torch, skips vLLM and SGLang)
set -euo pipefail
cd "$(dirname "$0")/../.."
TORCH_BACKEND=${TORCH_BACKEND:-auto}       # uv picks the CUDA wheel for your driver; e.g. cu132 to force CUDA 13.2
PINS=${PINS:-"torch==2.14.1 transformers==5.22.1"}
if [ "${CPU:-0}" = 1 ]; then TORCH_BACKEND=cpu; SKIP_VLLM=1; SKIP_SGLANG=1; fi

uv python install 3.12
[ -d .venv ] || uv venv --python 3.12 .venv
# .[code]: tree-sitter grammars, pyarrow and datasets for the importers; llmlingua for the LLMLingua-2 baseline
uv pip install --python .venv/bin/python -e ".[code]" $PINS "llmlingua==0.2.2" --torch-backend "$TORCH_BACKEND"
# RepoQA's data loader (scripts/import_repoqa.py); kept out of pyproject because it pulls API-client packages
uv pip install --python .venv/bin/python "repoqa==0.1.2"
.venv/bin/python -c "import torch, transformers; print('torch', torch.__version__, 'cuda', torch.cuda.is_available(), 'transformers', transformers.__version__)"

if [ "${SKIP_VLLM:-0}" != 1 ]; then
  [ -d .venv-vllm ] || uv venv --python 3.12 .venv-vllm
  uv pip install --python .venv-vllm/bin/python -e . "vllm==0.30.0" --torch-backend auto
  .venv-vllm/bin/python -c "import vllm, torch; print('vllm', vllm.__version__, 'torch', torch.__version__, torch.cuda.is_available())"
fi

if [ "${SKIP_SGLANG:-0}" != 1 ]; then
  # SGLang JIT-compiles kernels (fused RoPE, a C++ page hash) at start-up. On a machine with only the NVIDIA driver
  # (no system CUDA toolkit) it needs: ninja, libssl-dev (apt: `sudo apt-get install libssl-dev`), and the pip CUDA
  # toolkit its wheels bring (nvidia-cuda-nvcc 13.4 with matching nvvm/crt). Do not downgrade nvcc to torch's 13.2:
  # a mixed toolchain fails with "ptxas Unsupported .version".
  [ -d .venv-sglang ] || uv venv --python 3.12 .venv-sglang
  uv pip install --python .venv-sglang/bin/python -e . "sglang==0.5.23" ninja
  CU=$(.venv-sglang/bin/python -c "import sysconfig; print(sysconfig.get_paths()['purelib'] + '/nvidia/cu13')")
  # the linker looks for lib64/ and an unversioned libcudart.so ("cannot find -lcudart" otherwise)
  [ -e "$CU/lib64" ] || ln -s lib "$CU/lib64"
  [ -e "$CU/lib/libcudart.so" ] || ln -s libcudart.so.13 "$CU/lib/libcudart.so"
  dpkg -s libssl-dev > /dev/null 2>&1 || echo "WARNING: libssl-dev is not installed; SGLang's JIT build will fail without it"
  .venv-sglang/bin/python -c "import sglang, torch; print('sglang', sglang.__version__, 'torch', torch.__version__)"
fi
echo INSTALL_DONE
