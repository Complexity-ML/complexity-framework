# shellcheck shell=bash
# Source this file (do not execute it) before an NVFP4 run or a Transformer
# Engine build. It points CUDNN_HOME at the pip cuDNN wheel and puts that
# library first on LD_LIBRARY_PATH.
#
# Transformer Engine needs cuDNN >= 9.12, while Vast/NGC images often ship an
# older system cuDNN. CUDNN_HOME alone is not enough: the runtime library must
# also win the dynamic-loader search, or torch loads the system cuDNN first.
# The wheel is located through Python, so this works for any interpreter
# (python3.12, 3.13, ...) and any venv, not one hard-coded site-packages path.
#   PYTHON     interpreter to inspect (default: python)
#   CUDNN_HOME set it yourself to use another cuDNN; it is then left alone.

nvfp4_pip_cudnn() {
  "${PYTHON:-python}" - <<'PY' 2>/dev/null
import importlib.util
spec = importlib.util.find_spec("nvidia.cudnn")
if spec and spec.submodule_search_locations:
    print(list(spec.submodule_search_locations)[0])
PY
}

if [[ -z "${CUDNN_HOME:-}" ]]; then
  NVFP4_PIP_CUDNN="$(nvfp4_pip_cudnn || true)"
  if [[ -n "$NVFP4_PIP_CUDNN" && -d "$NVFP4_PIP_CUDNN/lib" ]]; then
    export CUDNN_HOME="$NVFP4_PIP_CUDNN"
  fi
fi
if [[ -n "${CUDNN_HOME:-}" && -d "$CUDNN_HOME/lib" && ":${LD_LIBRARY_PATH:-}:" != *":$CUDNN_HOME/lib:"* ]]; then
  export LD_LIBRARY_PATH="$CUDNN_HOME/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
fi
if [[ -n "${CUDNN_HOME:-}" && -d "$CUDNN_HOME/include" ]]; then
  # Header search path for a Transformer Engine source build.
  export CUDNN_PATH="$CUDNN_HOME"
  if [[ ":${CPATH:-}:" != *":$CUDNN_HOME/include:"* ]]; then
    export CPATH="$CUDNN_HOME/include${CPATH:+:$CPATH}"
  fi
fi

# Fail fast, before a launcher spends minutes loading datasets, when the NVFP4
# backend cannot even be imported. Returns non-zero with the fix on stderr.
nvfp4_preflight() {
  if ! "${PYTHON:-python}" -c 'import transformer_engine.pytorch' >/dev/null 2>&1; then
    echo "[error] NVFP4=1 but Transformer Engine cannot be imported." >&2
    echo "[error] Install it with: bash scripts/install_nvfp4.sh  (or run with NVFP4=0)" >&2
    return 1
  fi
}
