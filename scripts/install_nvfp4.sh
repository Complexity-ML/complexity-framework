#!/usr/bin/env bash
# Install NVIDIA Transformer Engine for NVFP4 training against the PyTorch that
# is already installed, then run the real NVFP4 forward/backward probe.
#
#   bash scripts/install_nvfp4.sh            # build for the detected GPU
#   NVTE_CUDA_ARCHS="100;120" bash scripts/install_nvfp4.sh
#
# Why not just `pip install -e '.[nvfp4]'`:
#   * Transformer Engine ships no prebuilt torch extension for every PyTorch
#     release, so pip falls back to a source build;
#   * pip's default build isolation then compiles against a throwaway torch,
#     not the CUDA torch of this machine (missing c10d/NCCL headers);
#   * the build and the runtime need cuDNN >= 9.12, while many images ship an
#     older system cuDNN. The pip cuDNN wheel is used instead (nvfp4_env.sh).
# PYTHON selects the interpreter; PIP_FLAGS passes optional pip flags.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
PYTHON="${PYTHON:-python}"
export PYTHON
PIP_EXTRA=()
if [[ -n "${PIP_FLAGS:-}" ]]; then read -r -a PIP_EXTRA <<< "$PIP_FLAGS"; fi
pip_install() { "$PYTHON" -m pip install ${PIP_EXTRA[@]+"${PIP_EXTRA[@]}"} "$@"; }

if ! command -v nvcc >/dev/null 2>&1 && [[ -x /usr/local/cuda/bin/nvcc ]]; then
  export PATH="/usr/local/cuda/bin:$PATH"
fi
command -v nvcc >/dev/null 2>&1 || {
  echo "[nvfp4] nvcc not found: install the CUDA toolkit (or set CUDA_HOME)" >&2; exit 2;
}

# PyTorch's own CUDA major selects the matching wheels (cu12 / cu13).
CUDA_MAJOR="$("$PYTHON" -c 'import torch; v = torch.version.cuda; print(v.split(".")[0] if v else "")')"
[[ -n "$CUDA_MAJOR" ]] || { echo "[nvfp4] this PyTorch has no CUDA support" >&2; exit 2; }
echo "[nvfp4] torch $("$PYTHON" -c 'import torch; print(torch.__version__)') (CUDA $CUDA_MAJOR), $(nvcc --version | tail -1)"

# 1. cuDNN >= 9.12 from pip, matching torch's CUDA major.
pip_install "nvidia-cudnn-cu${CUDA_MAJOR}>=9.12" ninja pybind11
# shellcheck source=scripts/nvfp4_env.sh
source "$ROOT/scripts/nvfp4_env.sh"
[[ -n "${CUDNN_HOME:-}" ]] || { echo "[nvfp4] pip cuDNN not found after install" >&2; exit 1; }
echo "[nvfp4] cuDNN: $CUDNN_HOME"

# 2. Build only for the GPUs present unless NVTE_CUDA_ARCHS is given.
if [[ -z "${NVTE_CUDA_ARCHS:-}" ]]; then
  NVTE_CUDA_ARCHS="$("$PYTHON" - <<'PY'
import torch
archs = sorted({"%d%d" % torch.cuda.get_device_capability(i) for i in range(torch.cuda.device_count())})
print(";".join(archs))
PY
)"
fi
export NVTE_CUDA_ARCHS NVTE_FRAMEWORK=pytorch
export MAX_JOBS="${MAX_JOBS:-$(nproc)}"
echo "[nvfp4] building Transformer Engine for CUDA archs: ${NVTE_CUDA_ARCHS:-default}"

# 3. Transformer Engine against this torch (no build isolation), then the
#    framework extra so pip records it as satisfied.
pip_install --no-build-isolation "transformer-engine[pytorch]>=2.21.0"
pip_install --no-build-isolation -e ".[nvfp4]"

# 4. Real NVFP4 forward + backward on the first GPU.
"$PYTHON" -m complexity.training.nvfp4 --device cuda:0
echo "[nvfp4] ready"
