# Shared settings for the benchmark environments on the GPU machine. Source this file.
#
# Every rival is pinned to the head of its main branch on the day of the run (2026-12-14), so a rerun builds the same
# code; set the *_REF variables to measure another commit.
set -euo pipefail
BENCH_ROOT=${BENCH_ROOT:-$HOME/bench}
UV=${UV:-$BENCH_ROOT/bin/uv}
PY=${PY:-3.14}
GFX=${GFX:-gfx1201}
ROCM_INDEX=https://stable.repo.amd.com/rocm/whl-next/
# PyPI, or a mirror of it where pypi.org is slow (the same files; uv checks their hashes)
PYPI_INDEX=${PYPI_INDEX:-https://pypi.org/simple}
export UV_HTTP_TIMEOUT=${UV_HTTP_TIMEOUT:-300}
# AMD's ROCm builds of flash-attn, aiter and Triton (the vLLM wheel there is older than vLLM main: vLLM is built here)
VLLM_INDEX=https://rocm.frameworks.amd.com/whl-multi-arch/vllm/
ROCM_VERSION=10.2.0
TORCH_VERSION=${TORCH_VERSION:-2.15.0}          # per-graph baseline and ComfyUI: the newest ROCm 10.2 PyTorch
TORCH_SERVE_VERSION=${TORCH_SERVE_VERSION:-2.14.0}  # vLLM / SGLang: vLLM main pins torch 2.14
COMFY_REF=${COMFY_REF:-893424f101fb7ad328aa286b6ac5a57630a5fd5b}        # ComfyUI master
COMFY_GGUF_REF=${COMFY_GGUF_REF:-6ea2651e7df66d7585f6ffee804b20e92fb38b8a}  # city96/ComfyUI-GGUF main
CALCUIS_GGUF_REF=${CALCUIS_GGUF_REF:-98e433ad74cf96aa3aa8539a9c27f8f99cadd4cd}  # calcuis/gguf main
VLLM_REF=${VLLM_REF:-2a675107f64e47bc8e95c0f6e6040da0e7166747}          # vLLM main
SGLANG_REF=${SGLANG_REF:-c160755a3cd24e2d88081249fb37d025122cf62e}      # SGLang main
mkdir -p "$BENCH_ROOT"/{bin,venv,logs,src}
if [ ! -x "$UV" ]; then
  echo "uv not found at $UV (copy a uv binary there or set UV)" >&2; exit 1
fi
export UV_CACHE_DIR=${UV_CACHE_DIR:-$BENCH_ROOT/.uv-cache}
export UV_PYTHON_INSTALL_DIR=${UV_PYTHON_INSTALL_DIR:-$BENCH_ROOT/python}
# Venvs use a uv-managed CPython: Triton JIT-compiles a C helper against Python.h (and so do extension builds), and a
# distribution python3.x without its -dev package has no headers. A venv on a header-less interpreter is recreated.
mkvenv() {
  local v=$1
  if [ -x "$v/bin/python" ] && ! "$v/bin/python" -c \
      'import os, sys, sysconfig; sys.exit(not os.path.exists(os.path.join(sysconfig.get_paths()["include"], "Python.h")))'; then
    rm -rf "$v"
  fi
  "$UV" python install "$PY"
  [ -d "$v" ] || "$UV" venv --managed-python --python "$PY" "$v"
}
# uv pip install into the venv $1: PyPI (PYPI_INDEX first when it is a mirror, pypi.org behind it for files the mirror
# has not synced yet) and the indexes the call names; the best version across all of them wins.
uvi() {
  local v=$1; shift
  local idx=(--extra-index-url "$PYPI_INDEX")
  [ "$PYPI_INDEX" = https://pypi.org/simple ] || idx+=(--extra-index-url https://pypi.org/simple)
  "$UV" pip install --python "$v/bin/python" --index-strategy unsafe-best-match "${idx[@]}" "$@"
}
# A git checkout of <url> at <ref> in <dir> (fetching the ref when the clone does not have it).
checkout() {
  local url=$1 ref=$2 dir=$3
  [ -d "$dir/.git" ] || git clone -q --filter=blob:none "$url" "$dir"
  git -C "$dir" cat-file -e "$ref^{commit}" 2>/dev/null || git -C "$dir" fetch -q origin "$ref"
  git -C "$dir" checkout -q --force "$ref"
}
# The ROCm 10.2 SDK of a venv (rocm[devel]): hipcc and headers ahead of the system's HIP 7.1 ones.
rocm_sdk_env() {
  local v=$1
  "$v/bin/rocm-sdk" init >/dev/null
  ROCM_ROOT=$("$v/bin/rocm-sdk" path --root)
  export ROCM_HOME=$ROCM_ROOT ROCM_PATH=$ROCM_ROOT PATH=$ROCM_ROOT/bin:$v/bin:$PATH PYTORCH_ROCM_ARCH=$GFX
  # clang's HIP driver adds the SDK include dir with -idirafter (after /usr/include) and drops torch's -I copy of it
  # as a duplicate, so the system ROCm 7.1 headers in /usr/include/hip would win; this puts the SDK's first.
  export CPLUS_INCLUDE_PATH=$ROCM_ROOT/include${CPLUS_INCLUDE_PATH:+:$CPLUS_INCLUDE_PATH}
}
