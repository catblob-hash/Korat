#!/usr/bin/env bash
# SGLang main built from source for gfx1201, following upstream's RDNA recipe (docker/rocm-gfx1151.Dockerfile +
# docker/patches/sgl-kernel-gfx1151.sh) with gfx1201 in place of gfx1151, on the same torch 2.14 / ROCm 10.2 stack as
# vLLM main (setup_vllm.sh).
. "$(dirname "$0")/common.sh"
V=$BENCH_ROOT/venv/sglang-main
S=$BENCH_ROOT/src/sglang-main
checkout https://github.com/sgl-project/sglang "$SGLANG_REF" "$S"
# The AOT kernels need Python.h; the system python3.14 has no dev headers, so the venv uses a uv-managed CPython
# (python-build-standalone ships them), kept under $BENCH_ROOT. A venv on a header-less interpreter is recreated.
export UV_PYTHON_INSTALL_DIR=${UV_PYTHON_INSTALL_DIR:-$BENCH_ROOT/python}
SGL_PY=${SGL_PY:-3.14}
if [ -x "$V/bin/python" ] && ! "$V/bin/python" -c \
    'import os, sys, sysconfig; sys.exit(not os.path.exists(os.path.join(sysconfig.get_paths()["include"], "Python.h")))'; then
  rm -rf "$V"
fi
"$UV" python install "$SGL_PY"
[ -d "$V" ] || "$UV" venv --managed-python --python "$SGL_PY" "$V"
P="--python $V/bin/python"
uvi "$V" --index-url "$ROCM_INDEX" \
  "rocm[libraries,devel,device-$GFX]==$ROCM_VERSION" \
  "torch[device-$GFX]==$TORCH_SERVE_VERSION+rocm$ROCM_VERSION" "torchvision[device-$GFX]==0.29.0+rocm$ROCM_VERSION" "torchaudio==2.11.0.3+rocm$ROCM_VERSION" \
  setuptools wheel ninja packaging cmake
# torch 2.14's triton 3.9 removed tl.make_block_ptr, which SGLang's FLA / GDN kernels use (16 files); switch to the
# ROCm 10.2 triton 3.8 build that vLLM's ROCm 10.2 wheels pin, and keep it pinned in every later step
OVR=$BENCH_ROOT/venv/sglang-main-overrides.txt
printf 'torch==%s+rocm%s\ntriton==3.8.0+git669b31ac\n' "$TORCH_SERVE_VERSION" "$ROCM_VERSION" > "$OVR"
uvi "$V" --extra-index-url "$VLLM_INDEX" --override "$OVR" \
  "triton==3.8.0+git669b31ac"
rocm_sdk_env "$V"
hipcc --version | head -2

# pyproject swap as in the upstream image
cd "$S"
[ -f python/pyproject_other.toml ] && { rm -f python/pyproject.toml; cp python/pyproject_other.toml python/pyproject.toml; }

# sgl-kernel (AOT kernels) for gfx1201: lift the target allowlist, pin wave32 on both compiler passes
K=$S/python/sglang/kernels/aot
cd "$K"
[ -f pyproject_rocm.toml ] && { rm -f pyproject.toml; cp pyproject_rocm.toml pyproject.toml; }
"$V/bin/python" - "$K/setup_rocm.py" "$K/include/utils.h" "$GFX" <<'PY'
import sys
setup, utils, gfx = sys.argv[1:4]
s = open(setup).read()
gate_old = 'if amdgpu_target not in ["gfx942", "gfx950", "gfx1250"]:'
flags_old = '    f"-DSGL_TOPK_DYNAMIC_SMEM_BYTES={topk_dynamic_smem_bytes}",'
if 'SGL_ROCM_WARP_SIZE' not in s:
    assert gate_old in s and flags_old in s, "setup_rocm.py changed upstream"
    s = s.replace(gate_old, 'if amdgpu_target not in ["gfx942", "gfx950", "gfx1250", "%s"]:' % gfx)
    s = s.replace(flags_old, flags_old + '\n    *(["-DSGL_ROCM_WARP_SIZE=32"] if amdgpu_target.startswith("gfx1") '
                  'and amdgpu_target != "gfx1250" else []),', 1)
    open(setup, "w").write(s)
# torch 2.14 headers require C++20 (std::string_view::starts_with, <=>, requires); setup_rocm.py pins C++17
s = open(setup).read()
if '"-std=c++17",' in s:
    s = s.replace('"-std=c++17",', '"-std=c++20",', 1)
    open(setup, "w").write(s)
assert '"-std=c++20",' in s, "setup_rocm.py: -std flag changed upstream"
u = open(utils).read()
warp_old = '#if defined(__GFX9__) || !defined(__HIP_DEVICE_COMPILE__)\n#define WARP_SIZE 64'
if 'SGL_ROCM_WARP_SIZE' not in u:
    assert warp_old in u, "utils.h changed upstream"
    u = u.replace(warp_old, '#if defined(SGL_ROCM_WARP_SIZE)\n#define WARP_SIZE SGL_ROCM_WARP_SIZE\n#elif defined(__GFX9__) '
                  '|| !defined(__HIP_DEVICE_COMPILE__)\n#define WARP_SIZE 64', 1)
    open(utils, "w").write(u)
print("patched for", gfx)
PY
AMDGPU_TARGET=$GFX MAX_JOBS=${MAX_JOBS:-6} "$V/bin/python" setup_rocm.py install

# Online FP8 (--quantization fp8 on a bf16 checkpoint) allocates every linear weight in bf16 on the GPU and quantizes
# only after the whole model is loaded, so a 9B model peaks at ~18 GB and cannot load on a 16 GB card. With
# BENCH_FP8_HOST_STAGE=1 those bf16 weights are created in host memory instead and each layer is moved to the GPU and
# quantized in process_weights_after_loading, so VRAM peaks at the fp8 size. Kernels and numerics are unchanged.
"$V/bin/python" - "$S/python/sglang/srt/layers/quantization/fp8.py" "$S/python/sglang/srt/model_loader/loader.py" <<'PY'
import sys
fp8, loader = sys.argv[1:3]
s = open(fp8).read()
if "BENCH_FP8_HOST_STAGE" not in s:
    imp_old = "import logging\n"
    w_old = ("        weight = ModelWeightParameter(\n"
             "            data=torch.empty(\n"
             "                output_size_per_partition, input_size_per_partition, dtype=weight_dtype\n"
             "            ),\n")
    p_old = ("        else:\n"
             "            layer.weight = Parameter(layer.weight.data, requires_grad=False)\n\n"
             "            # If checkpoint not serialized fp8, quantize the weights.\n")
    assert s.count(w_old) == 1 and s.count(p_old) == 1 and imp_old in s, "fp8.py changed upstream"
    s = s.replace(imp_old, "import logging\nimport os\n", 1)
    s = s.replace(w_old,
        "        # BENCH_FP8_HOST_STAGE: stage online-quantized bf16 weights in host memory (moved to GPU per layer)\n"
        "        layer._bench_host_stage = (os.environ.get(\"BENCH_FP8_HOST_STAGE\") == \"1\"\n"
        "                                and not is_checkpoint_fp8_serialized and not block_quant and not use_mxfp8)\n"
        "        weight = ModelWeightParameter(\n"
        "            data=torch.empty(\n"
        "                output_size_per_partition, input_size_per_partition, dtype=weight_dtype,\n"
        "                **({\"device\": \"cpu\"} if layer._bench_host_stage else {}),\n"
        "            ),\n", 1)
    s = s.replace(p_old,
        "        else:\n"
        "            w = layer.weight.data\n"
        "            if getattr(layer, \"_bench_host_stage\", False):\n"
        "                w = w.to(torch.device(\"cuda\", torch.cuda.current_device()))\n"
        "            layer.weight = Parameter(w, requires_grad=False)\n\n"
        "            # If checkpoint not serialized fp8, quantize the weights.\n", 1)
    open(fp8, "w").write(s)
l = open(loader).read()
if "_bench_host_stage" not in l:
    old = ("        for module, quant_method in _modules_with_quant_method(model):\n"
           "            # When quant methods need to process weights after loading\n")
    assert l.count(old) == 1, "loader.py changed upstream"
    l = l.replace(old,
        "        for module, quant_method in _modules_with_quant_method(model):\n"
        "            if getattr(module, \"_bench_host_stage\", False):\n"
        "                # host-staged online FP8 weight: the quant method moves it to the GPU itself\n"
        "                quant_method.process_weights_after_loading(module)\n"
        "                continue\n"
        "            # When quant methods need to process weights after loading\n", 1)
    open(loader, "w").write(l)
print("fp8 host-stage patch ok")
PY

# runtime dependencies (no diffusion extras), then sglang itself without deps
cd "$S"
"$V/bin/python" - > "$BENCH_ROOT/venv/sglang-main-reqs.txt" <<'PY'
import tomllib
from pathlib import Path
p = tomllib.loads(Path("python/pyproject.toml").read_text())["project"]
ex = p["optional-dependencies"]
req = list(p["dependencies"])
for g in ("runtime_base", "runtime_common", "srt_hip"):
    req += [r for r in ex.get(g, []) if not r.startswith("sglang[") and r != "torch"]
print("\n".join(dict.fromkeys(req)))
PY
# no cp314 wheels, not used here: petit_kernel (MI300/MI350 FP4 kernels), wave-lang (--attention-backend wave only),
# outlines (outlines-core 0.1.26 is Rust sdist-only for cp314; only for --grammar-backend outlines, default is xgrammar)
grep -vE '^(torch|torchvision|torchaudio|triton|petit_kernel|wave-lang|outlines)([=<>~ ]|$)' "$BENCH_ROOT/venv/sglang-main-reqs.txt" > "$BENCH_ROOT/venv/sglang-main-reqs2.txt"
uvi "$V" -r "$BENCH_ROOT/venv/sglang-main-reqs2.txt" \
  --override "$OVR" --extra-index-url "$ROCM_INDEX"
# no Rust toolchain on PATH: skip the sglang-mm PyO3 extension (only the Inkling / DeepSeek-V4.1 image processors use it)
SGLANG_BUILD_RUST_EXTS=none uvi "$V" --no-deps -e python
uvi "$V" --extra-index-url "$VLLM_INDEX" "amd-aiter==0.1.24.post1" \
  --override "$OVR"
cat > "$V/env.sh" <<EOT
# SGLang main $SGLANG_REF (source build, gfx1201). Source before python -m sglang.launch_server; see sglang_launch.md.
export ROCM_HOME=$ROCM_ROOT ROCM_PATH=$ROCM_ROOT PATH=$V/bin:$ROCM_ROOT/bin:\$PATH
export CPLUS_INCLUDE_PATH=$ROCM_ROOT/include
export PYTHONPATH=$V/lib/python$PY/site-packages/_rocm_sdk_core/share/amd_smi
export TRITON_CACHE_DIR=$BENCH_ROOT/cache/triton-sglang-main
export SGLANG_USE_AITER=0 SGLANG_ROCM_FUSED_DECODE_MLA=0
export BENCH_FP8_HOST_STAGE=1
# smoke-tested launch (Qwen3.5-9B bf16 checkpoint, online FP8, text only):
# python -m sglang.launch_server --model-path ~/bench/models/qwen3.5-9b --served-model-name qwen3.5-9b \\
#   --quantization fp8 --context-length 32768 --mem-fraction-static 0.80 --attention-backend triton \\
#   --json-model-override-args '{"language_model_only": true}' --host 127.0.0.1 --port 30010
EOT
. "$V/env.sh"
"$V/bin/python" -c "import sglang, torch; print(sglang.__version__, torch.__version__)"
