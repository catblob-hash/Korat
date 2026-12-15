# Test conditions

Recorded by `env/versions.sh` before the run (`env.start.json`) and after it (`env.end.json`).

## Machine

| | |
|---|---|
| GPU | AMD Radeon RX 9070 XT (gfx1201), 15.9 GiB VRAM, PCIe 5.0 (32 GT/s) x16 |
| GPU power cap | 304 W (default 304 W) |
| GPU clocks | performance level `auto` (driver default; no clock pinning) |
| CPU | AMD Ryzen 7 7700 8-Core Processor, 16 threads |
| RAM | 29.9 GiB |
| disk | BIWIN X570 2TB (NVMe) |
| OS | Ubuntu 26.04.1 LTS, kernel 7.0.0-48-generic, in-tree amdgpu |

## Implementations

| | version |
|---|---|
| korat | Korat 1.0.0 (commit 9dc7c32, release packages: trunk + GPU module "RDNA 4 Korat1.0+HIP7.1.0") |
| rocm | PyTorch 2.15.0+rocm10.2.0 on ROCm 10.2.0 (AMD's wheels: hipBLASLt, MIOpen, AOTriton) |
| comfyui | ComfyUI master 893424f10 (2026-12-14), comfy_kitchen 0.2.44, same PyTorch |
| vllm | vLLM main 2a675107f (2026-12-14, built from source for gfx1201), PyTorch 2.14.0+rocm10.2.0, Triton 3.8.0+git669b31ac, aiter 0.1.24.post1, flash-attn 2.8.3+rocm10.1.0 |
| sglang | SGLang main c160755a3 (2026-12-14, built from source for gfx1201), PyTorch 2.14.0+rocm10.2.0 |

Pins (the setup scripts check out exactly these):

- ComfyUI `893424f101fb7ad328aa286b6ac5a57630a5fd5b`, ComfyUI-GGUF `6ea2651e7df66d7585f6ffee804b20e92fb38b8a`, calcuis/gguf `98e433ad74cf96aa3aa8539a9c27f8f99cadd4cd`
- vLLM `2a675107f64e47bc8e95c0f6e6040da0e7166747`
- SGLang `c160755a3cd24e2d88081249fb37d025122cf62e`
- Python 3.14 (uv-managed CPython) for every venv

Packages per venv:

- rocm (PyTorch, ComfyUI): comfy-kitchen 0.2.44, comfyui-frontend-package 1.61.17, rocm 10.2.0, rocm-sdk-core 10.2.0, torch 2.15.0+rocm10.2.0, torchaudio 2.11.1+rocm10.2.0, torchvision 0.29.2+rocm10.2.0, triton 3.9.0+git0a6e13e6.rocm10.2.0
- vllm-main: amd-aiter 0.1.24.post1, flash_attn 2.8.3+rocm10.1.0, rocm-sdk-core 10.2.0, torch 2.14.0+rocm10.2.0, triton 3.8.0+git669b31ac, vllm 0.35.0rc0.dev0+g2a675107f.rocm102
- sglang-main: amd-aiter 0.1.24.post1, rocm-sdk-core 10.2.0, sglang 1.0.1.dev2191+gc160755a3, torch 2.14.0+rocm10.2.0, triton 3.8.0+git669b31ac
