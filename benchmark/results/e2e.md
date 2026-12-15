# End to end: Korat vs ComfyUI

Korat 1.0.0 (commit c4663fa, release packages: trunk + GPU module "RDNA 4 Korat1.0+HIP7.1.0"), `korat-serve serve <model>` with its OpenAI images / videos API; ComfyUI master 893424f10 (2026-12-14), comfy_kitchen 0.2.44, same PyTorch, its API with the workflow of each case (`e2e/cases.py`). Both with default flags. Same model files, size, steps, CFG, sampler and seed; matched per-stage precision. A fresh server per case with the model files dropped from the page cache. start = server launch to the first result (process start, model load from NVMe, first job); cold = that first request alone; warm = median of 3 further requests (new prompt and seed each). Seconds, wall clock at the client. VRAM = peak device memory in use.

- qwen: Qwen-Image 2.1, 1024x1024, 25 steps, text encoder Qwen3-VL 8B int8
- moss: MOSS-Image SFT, 1024x1024, 25 steps, CFG 2.5 with a negative prompt, text encoder Qwen3.5 9B W4A8
- krea: Krea 2 Turbo, 1024x1024, 8 steps, text encoder Qwen3-VL 4B
- h3: MiniMax H3 image, 1024x1024 or 2048x2048, 6 steps, text encoder Qwen3-VL 32B int8
- h3v: MiniMax H3 text-to-video with audio (a pruned turbo community merge, int8), 832x480, 124 frames (5.2 s at 24 fps), 8 steps
- ideogram: Ideogram 4.6 dev, 1024x1024, 12 steps, its own schedule (mu 1.25, std 2.25, alpha 0.25), text encoder Qwen3-VL 8B int8 (ComfyUI's official template, magic-prompt LoRA bypassed)
- ksr: Kandinsky ImageSR 2.0, 1024x1024 to x2 / x4
- Suffix: DiT checkpoint format (int8 / int4 = ComfyUI convrot int8 / int4 files, bf16, GGUF quant type).

| case | ComfyUI start | Korat start | ComfyUI warm | Korat warm | warm speedup | ComfyUI VRAM | Korat VRAM |
|---|---|---|---|---|---|---|---|
| qwen/int8 | 23.4 | 13.0 | 13.1 | 9.89 | 1.33x | 15.7 GB | 15.5 GB |
| qwen/int4 | 21.9 | 9.48 | 12.9 | 6.80 | 1.89x | 15.6 GB | 14.7 GB |
| qwen/bf16 | 27.7 | 19.3 | 18.9 | 14.8 | 1.27x | 15.7 GB | 15.7 GB |
| qwen/gguf-q4km | 36.9 | 18.1 | 25.5 | 14.9 | 1.71x | 15.5 GB | 15.6 GB |
| moss/int8 | 26.4 | 19.0 | 17.1 | 14.8 | 1.16x | 11.7 GB | 15.1 GB |
| moss/int4 | 32.3 | 15.0 | 23.4 | 10.9 | 2.15x | 9.4 GB | 12.8 GB |
| moss/bf16 | 38.5 | 25.8 | 28.7 | 21.8 | 1.31x | 15.6 GB | 15.8 GB |
| krea/int8 | 17.7 | 8.19 | 8.95 | 5.49 | 1.63x | 15.8 GB | 15.2 GB |
| krea/bf16 | 24.2 | 15.0 | 14.7 | 8.22 | 1.79x | 15.8 GB | 15.2 GB |
| krea/gguf-iq4xs | 30.6 | 11.0 | 18.4 | 8.09 | 2.27x | 15.8 GB | 11.5 GB |
| h3/int8-1024 | 22.3 | 9.39 | 13.9 | 4.01 | 3.48x | 15.8 GB | 14.4 GB |
| h3/int8-2048 | 27.2 | 15.1 | 18.6 | 9.68 | 1.92x | 15.8 GB | 14.6 GB |
| h3/gguf-q3km-1024 | failed | 20.2 | failed | 5.44 | - | - | 11.6 GB |
| ideogram/int8 | 16.6 | 9.12 | 7.57 | 6.52 | 1.16x | 15.7 GB | 15.8 GB |
| h3v/int8-480p-5s | 87.1 | 65.1 | 79.0 | 59.3 | 1.33x | 15.8 GB | 15.7 GB |
| ksr/int8-x4 | n/a | 17.3 | n/a | 15.5 | - | - | 8.0 GB |
| ksr/int8-x2 | n/a | 6.80 | n/a | 5.08 | - | - | 7.8 GB |
| ksr/bf16-x4 | n/a | 19.8 | n/a | 17.8 | - | - | 11.4 GB |

Cold request alone (s, model files not in the page cache):

| case | ComfyUI | Korat |
|---|---|---|
| qwen/int8 | 18.8 | 12.8 |
| qwen/int4 | 17.6 | 9.28 |
| qwen/bf16 | 24.1 | 19.0 |
| qwen/gguf-q4km | 32.7 | 17.9 |
| moss/int8 | 22.8 | 18.8 |
| moss/int4 | 28.7 | 14.8 |
| moss/bf16 | 34.9 | 25.6 |
| krea/int8 | 14.1 | 7.98 |
| krea/bf16 | 20.6 | 14.8 |
| krea/gguf-iq4xs | 27.0 | 10.8 |
| h3/int8-1024 | 18.6 | 9.19 |
| h3/int8-2048 | 23.6 | 14.9 |
| h3/gguf-q3km-1024 | - | 20.0 |
| ideogram/int8 | 13.0 | 8.92 |
| h3v/int8-480p-5s | 83.4 | 64.9 |
| ksr/int8-x4 | - | 17.1 |
| ksr/int8-x2 | - | 6.59 |
| ksr/bf16-x4 | - | 19.6 |

Failures:

- h3/gguf-q3km-1024 (comfyui): LoaderGGUF: TypeError: MiniMaxH3ImageModel.__init__() missing 1 required positional argument: 'pdd_sigmas'


Notes:

- Precision per stage (ComfyUI's, matched on Korat with the request's `precision` field): int8 convrot DiTs W8A8, int4 convrot W4A4, bf16 W16A16, GGUF dequantised to 16-bit activations; text encoders W8A8 for int8 files, W4A8 for the MOSS GPTQ file, bf16 for Krea's; VAE fp16; attention bf16 on both.
- The H3 int8 image checkpoint asks ComfyUI for comfy_kitchen int8 attention in every block; comfy_kitchen has no int8 attention kernel for gfx1201, so ComfyUI runs PyTorch SDPA in bf16 there, like Korat.
- Outputs: `e2e/outputs.jpg` puts the first picture of every case side by side (videos: the middle frame). Same prompt and seed; the pictures differ where the two implementations draw their initial noise differently.
- ksr (Kandinsky ImageSR 2.0 super-resolution, input = the krea/int8 output): no ComfyUI implementation, Korat only.
- h3/gguf: ComfyUI reads the H3 image model's PDD sigma grid from the safetensors config metadata, which a GGUF file does not carry, so it cannot build the model.
- VRAM is device memory in use, caches included (ComfyUI keeps loaded models resident while VRAM allows), not the minimum a job needs.
