# SGLang main on gfx1201 (RX 9070 XT, ROCm 10.2)

Source build: `setup_sglang.sh` (venv `$BENCH_ROOT/venv/sglang-main`, uv-managed CPython 3.14, torch
2.14.0+rocm10.2.0, triton 3.8.0+git669b31ac, AOT kernels built for gfx1201 wave32), following upstream's RDNA recipe
(`docker/rocm-gfx1151.Dockerfile` + `docker/patches/sgl-kernel-gfx1151.sh`) with gfx1201 in place of gfx1151.

triton is 3.8 (the build AMD's vLLM ROCm 10.2 wheels pin), not torch 2.14's 3.9: 3.9 removed `tl.make_block_ptr`,
which SGLang's FLA / GatedDeltaNet prefill kernels use.

## Launch

```sh
. ~/bench/venv/sglang-main/env.sh
python -m sglang.launch_server --model-path ~/bench/models/qwen3.5-9b --served-model-name m \
  --quantization fp8 --context-length 32768 --mem-fraction-static 0.90 --attention-backend triton \
  --max-running-requests 32 --chunked-prefill-size 2048 \
  --json-model-override-args '{"language_model_only": true}' --host 127.0.0.1 --port 8401
```

`llm/run.py` builds the exact command per scenario (context length, running requests, radix cache on or off).

`env.sh` sets:

| var | why |
|---|---|
| `ROCM_HOME`, `ROCM_PATH`, `PATH` | the venv's ROCm 10.2 SDK (`rocm-sdk path --root`), not the system ROCm |
| `CPLUS_INCLUDE_PATH=<sdk>/include` | runtime JIT compiles must see the SDK headers before `/usr/include/hip` |
| `PYTHONPATH=<sdk core>/share/amd_smi` | `amdsmi` Python module |
| `TRITON_CACHE_DIR` | keep the Triton cache in the bench tree |
| `SGLANG_USE_AITER=0`, `SGLANG_ROCM_FUSED_DECODE_MLA=0` | AMD's Radeon guidance (AITER's SGLang kernels are CDNA-only); hence `--attention-backend triton` |
| `BENCH_FP8_HOST_STAGE=1` | local patch: online FP8 stages the bf16 weights in host RAM, so the bf16 model never has to fit in VRAM |

## Notes

- `--json-model-override-args '{"language_model_only": true}'`: the checkpoint is `Qwen3_5ForConditionalGeneration`
  without a preprocessor config; this builds the text model only (no vision tower, no image processor).
- Without `BENCH_FP8_HOST_STAGE=1`, `--quantization fp8` on the bf16 checkpoint allocates all 17.9 GB of bf16
  weights on the GPU before quantizing, which does not fit in 16 GB. The patch changes where the bf16 copy lives
  during loading, not the fp8 weights or kernels the server runs.
- SGLang sizes its Mamba (recurrent-state) pool from `--max-running-requests` and reserves extra state slots per
  request for the radix cache, so on 16 GB the running requests are capped (see `results/llm.md`).
- Not installed (no cp314 wheels, unused here): `petit_kernel`, `wave-lang`, `outlines`; the Rust `sglang-mm`
  extension is not built (`SGLANG_BUILD_RUST_EXTS=none`).
- Expected log noise: `visual.* not found in params_dict` warnings (vision weights skipped), missing
  `causal_conv1d_fn` / `cutlass` import notes for unrelated models, `tl.make_block_ptr is deprecated`.
