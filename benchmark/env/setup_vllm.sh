#!/usr/bin/env bash
# vLLM main built from source for gfx1201 on ROCm 10.2 (AMD's newest ROCm vLLM wheel is older than main). vLLM main
# pins PyTorch 2.14, so this venv runs torch 2.14.0+rocm10.2.0 with the ROCm 10.2 SDK's hipcc, plus AMD's ROCm builds
# of flash-attn (Triton backend) and aiter, as AMD's vLLM image carries them.
. "$(dirname "$0")/common.sh"
V=$BENCH_ROOT/venv/vllm-main
S=$BENCH_ROOT/src/vllm
mkvenv "$V"
P="--python $V/bin/python"
uvi "$V" --index-url "$ROCM_INDEX" \
  "rocm[libraries,devel,device-$GFX]==$ROCM_VERSION" \
  "torch[device-$GFX]==$TORCH_SERVE_VERSION+rocm$ROCM_VERSION" "torchvision[device-$GFX]==0.29.0+rocm$ROCM_VERSION" \
  "torchaudio==2.11.0.3+rocm$ROCM_VERSION" \
  "cmake>=3.26.1" ninja "packaging>=24.2" "setuptools>=77.0.3,<80" "setuptools-scm>=8" "setuptools-rust>=1.9" wheel jinja2
# Triton: the ROCm 10.2 build AMD's vLLM wheels pin (torch 2.14's own triton 3.9 dropped tl.make_block_ptr, which the
# FLA / GatedDeltaNet kernels of vLLM and SGLang use)
OVR=$BENCH_ROOT/venv/vllm-main-overrides.txt
printf 'torch==%s+rocm%s\ntriton==3.8.0+git669b31ac\n' "$TORCH_SERVE_VERSION" "$ROCM_VERSION" > "$OVR"
uvi "$V" --extra-index-url "$VLLM_INDEX" --override "$OVR" \
  "triton==3.8.0+git669b31ac" "flash-attn==2.8.3" "amd-aiter==0.1.24.post1"
rocm_sdk_env "$V"
hipcc --version | head -2
checkout https://github.com/vllm-project/vllm "$VLLM_REF" "$S"
cd "$S"
# runtime requirements, less what only other deployments use and has no cp314 wheel (object-store model streaming,
# KV transfer between machines, Quark / TileLang checkpoints, tensorizer)
grep -vE '^(runai-model-streamer|mooncake-transfer-engine|tensorizer|amd-quark|tilelang|apache-tvm-ffi|fastsafetensors|conch-triton-kernels|datasets|peft|pytest)' \
  requirements/rocm.txt > requirements/bench-rocm.txt  # (next to the common.txt it includes)
uvi "$V" --override "$OVR" --extra-index-url "$ROCM_INDEX" -r requirements/bench-rocm.txt
export VLLM_TARGET_DEVICE=rocm MAX_JOBS=${MAX_JOBS:-6}
SETUPTOOLS_SCM_PRETEND_VERSION=$(git describe --tags --abbrev=0 2>/dev/null | sed 's/^v//').dev0+g$(git rev-parse --short=9 HEAD) \
  uvi "$V" --no-build-isolation --no-deps -e . -v 2>&1 | tail -40
cat > "$V/env.sh" <<EOT
# vLLM main ($VLLM_REF, source build, gfx1201). Source before vllm serve.
export ROCM_HOME=$ROCM_ROOT ROCM_PATH=$ROCM_ROOT PATH=$V/bin:$ROCM_ROOT/bin:\$PATH
export CPLUS_INCLUDE_PATH=$ROCM_ROOT/include
export PYTHONPATH=$V/lib/python$PY/site-packages/_rocm_sdk_core/share/amd_smi
export FLASH_ATTENTION_TRITON_AMD_ENABLE=TRUE
export TRITON_CACHE_DIR=$BENCH_ROOT/cache/triton-vllm-main
EOT
. "$V/env.sh"
"$V/bin/python" -c "import vllm, torch; from vllm.platforms import current_platform as p; print(vllm.__version__, torch.__version__, p.is_rocm())"
