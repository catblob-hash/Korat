# Precision (per-stage W / A)

The user chooses the precision of each stage, and the engine runs what was chosen. Performance work only makes every combination as fast as possible. It never changes the precision for the user. Each request's `precision` field (it can list only the stages to change) selects each stage's W / A. `[defaults.precision]` in the instance file can change the defaults. In the UI, the "Precision & LoRA (精度与 LoRA)" card has two options per stage (one set is stored per backend; "Restore defaults (恢复默认)" returns to the defaults). Changing only A needs no reload. Changing W for a 16-bit model reloads the DiT (in concurrent mode, after the running requests finish). Defaults:

| Stage | Used in | Default W / A |
| --- | --- | --- |
| Text encoder | all models | int8 / bf16 (W8A16: the middle layers have activations in the tens of thousands, see item 5 of [Corrected ComfyUI deviations](models.md#corrected-comfyui-deviations)) |
| Vision tower | Qwen-Image reference images, MOSS-Image ai-toolkit format (the text encoder looks at the images) | Follow activation (跟随激活) / Follow weight format (按权重格式) |
| DiT (+ attention bf16 / int8 Q·K) | all models | Follow activation / Follow weight format; H3 image int8 / bf16, H3 audio-video int8 / Follow weight format |
| VAE | H3's ViT VAE (image, video) | fp16 / fp16 |
| Built-in PE | PE card | int8 / bf16 |

- **W** (weight storage) only applies to 16-bit (bf16 / fp16) checkpoints. They are converted at load time (int8 / int4 are Hadamard-rotated first, as in ComfyUI convrot). Quantized checkpoints (int8 / fp8 / int4) keep their original format. "Follow activation" = if a quantized activation type is chosen, convert to that same type; otherwise stay 16-bit. H3's official bf16 file is 66 GB. At 16 bits it fits neither in VRAM nor in RAM, so H3 defaults to W int8.
- **A** (GEMM activation / compute type): "Follow weight format" = the checkpoint's native combination (W8A8 for int8 models, W4A4 for int4 models, W16A16 for bf16 models). Combinations without a hardware instruction fall back as shown in the table below. The combination actually run is written in each image's info bar (`te_mode` / `dit_mode` / `vae_mode`).
- The Qwen-Image / MOSS-Image VAE is a convolutional network with only bf16 kernels, so there is no option. The H3 audio VAE is fixed at fp32.
- With fp16 activations in H3, the SwiGLU intermediate values exceed the fp16 range at 2048² (they reach 65504 at block 39). So the fc2 input is computed in bf16 (the info bar shows "fc2 bf16"). This is the same kind of fallback as in the table below: fp16 cannot represent this layer.
- Engine protocol: `"precision": {"te": {"w": "int8", "a": "bf16"}, "vision": {...}, "dit": {"w": "auto", "a": "auto", "attn": "bf16"}, "vae": {...}}`, and for the PE task `{"pe": {...}, "vision": {...}}`. The old single-field forms (`"dit": "int8"`, `"dit_weights"`, `"attn"`, `"te": "w8a16"`) are still accepted.

| Weights \ activations | bf16 | fp16 | int8 | fp8 | int4 |
| --- | --- | --- | --- | --- | --- |
| bf16 | W16A16 | (computed as bf16: there is no bf16×fp16 WMMA) | — | — | — |
| fp16 | (computed as fp16) | W16A16 | — | — | — |
| int8 | W8A16 | W8A16 | **W8A8** | (falls back to int8) | (falls back to int8) |
| fp8 | W8A16 | W8A16 | (falls back to fp8) | **W8A8** | (falls back to fp8) |
| int4 | W4A16 | W4A16 | **W4A8** | **W4A8** | **W4A4** |

"W8 + A4" has no matching WMMA on RDNA4 (there is no 8×4 mixed instruction). A real W8A4 would have to widen the int4 activations to int8: the same speed as W8A8 and worse precision, so it is pointless. The useful counterpart is **W4A8** (int4 weights are widened to int8 / fp8 while they are moved into LDS, and the 8-bit WMMA is used).

## Speed of each combination

Combinations whose weights are narrower than the compute type (W8A16, W4A16, W4A8) widen the weights while moving them into LDS. The widening VALU instructions compete with WMMA for issue on the same SIMD (a WMMA holds the issue port until it finishes). So the widening for each combination is cut separately to the fewest instructions, with results bit-identical to before (checked with `test_kernels wxadump`):

- fp8 → fp16 / bf16: one `v_cvt_pk_f32_fp8` produces two fp32 values, which are then packed.
- int4 → fp16: u = n ^ 8 is put into the mantissa of fp16 0x6400 (1024 + u; for the high nibble, left in place, it is 1024 + 16u), and one packed fma with a different constant per half-word restores the value.
- int4 → fp8: two byte-permute table lookups, then an XOR (the two tables are solved so that the 0x00 / 0xFF that out-of-range selectors produce cancel each other out).
- int4 → int8: the nibble is left in the high 4 bits of the byte (= 16n), and the epilogue scaling multiplies by 1/16 (a power of 2, so the result is exactly the same).
- bf16 activations × int8 weights use a 256×128 tile (this halves the widening cost per WMMA).

`test_kernels wxa` measures all combinations for each model's blocks, with random data of a realistic distribution, alternating several rounds and taking the median (one H3 block at 1024², sum of the four GEMMs in ms):

| Activations / weights | Before | Now | Reference (same compute type, no widening) |
| --- | --- | --- | --- |
| fp16 / fp8 (W8A16) | 27.97 | 25.90 | fp16 / fp16 25.93 |
| bf16 / fp8 (W8A16) | 26.51 | 25.94 | bf16 / bf16 25.63 |
| fp16 / int4 (W4A16) | 28.28 | 25.37 | fp16 / fp16 25.93 |
| bf16 / int4 (W4A16) | 26.93 | 26.44 | bf16 / bf16 25.63 |
| bf16 / int8 (W8A16) | 27.24 | 26.48 | bf16 / bf16 25.63 |
| fp16 / int8 (W8A16) | 25.96 | 25.86 | fp16 / fp16 25.93 |
| int8 / int4 (W4A8) | 14.69 | 13.72 | int8 / int8 13.43 |
| fp8 / int4 (W4A8) | 16.57 | 14.77 | fp8 / fp8 13.74 |

Whole sampling runs (same task and precision as the engine before the change, byte-identical output; Qwen-Image 896×1184 edit, 8 steps; MOSS-Image 1024², 8 steps; seconds):

| Combination | Qwen-Image | MOSS-Image |
| --- | --- | --- |
| W8A16 fp8 → fp16 | 5.82 → 5.55 | 3.70 → 3.51 |
| W4A16 fp16 | 5.94 → 5.51 | 3.81 → 3.54 |
| W4A8 int8 | 3.89 → 3.75 | 2.43 → 2.33 |
| W4A8 fp8 | 4.20 → 3.95 | 2.64 → 2.47 |
| W8A16 bf16 (int8 weights) | 5.79 → 5.71 | 3.70 → 3.67 |

H3-Image at 1024² streams 21/50 blocks from RAM. Each block's PCIe transfer (about 8 ms) takes longer than its compute, so faster GEMMs do not show at this size.

Remaining gaps: widening bf16 activations with int8 weights takes at least 2.5 instructions per weight (the bf16 mantissa is too short for the fp16 mantissa trick), and fp8 activations with int4 weights also need table lookups. For the int8 Q·K attention path, the same LDS fragment ring prefetch as in the bf16 path was tried. It was 3–5% slower (an int8 WMMA takes only half as long, and P·V dominates), so the path was left as it is.

Downloaded quantized versions (in `~/Korat-data/models/diffusion_models/`; resumable download script `~/Korat-data/models/download.sh`):

| File | Source | Format |
| --- | --- | --- |
| `qwen_image_2.1_int8_convrot.safetensors` | Comfy-Org/Qwen-Image-2.1 | int8 per-row + Hadamard rotation (ComfyUI convrot) |
| `Qwen-Image-2.1-FP8.safetensors` | unsloth/Qwen-Image-2.1-FP8 | fp8 e4m3 per-row (torchao Float8Tensor) |
| `qwen_image_2.1_int4_convrot.safetensors` | toxicdog/Qwen-Image-2.1-INT4ConvRot-ComfyUI | int4 per-row + rotation (convrot_w4a4) |

The bf16 original is the `Qwen_Image_2.1_bf16.safetensors` already in the ComfyUI folder.

Measured (cosine: the velocity field for the same inputs, compared with official diffusers bf16; per step: average over a 896×1184 edit with 1 reference image, 20 steps):

| Mode | Model | Cosine | Per step |
| --- | --- | --- | --- |
| W16A16 bf16 | bf16 (8/32 blocks streamed) | 0.99989 | 763 ms |
| W16A16 fp16 | bf16 → fp16 | 0.99989 | 764 ms |
| W8A16 int8 | int8 convrot | 0.99986 | 753 ms |
| W8A8 int8 | int8 convrot | 0.99976 | 519 ms |
| W8A8 int8 + int8 attention | int8 convrot | 0.99967 | 487 ms |
| W8A16 fp8 | unsloth fp8 | 0.99928 | 725 ms |
| W8A8 fp8 | unsloth fp8 | 0.99876 | 520 ms |
| W4A16 | int4 convrot | 0.98438 | 730 ms |
| W4A8 int8 | int4 convrot | 0.98450 | 510 ms |
| W4A4 | int4 convrot | 0.95098 | 378 ms |
| W4A4 + int8 attention | int4 convrot | 0.93981 | 345 ms |

The W16 cosine does not reach 1 because the reference implementation is itself bf16. The error of the int4 rows comes from the per-row int4 format itself (the same algorithm as ComfyUI). The images look normal, but details change. The bf16 / fp16 full model is 13.3 GiB, and together with the prefix KV it does not fit in 16 GB of VRAM. The blocks that do not fit are kept in pinned memory and moved ahead of time into two VRAM slots on a separate copy stream (PCIe 5.0 x16 measured at 55 GB/s: 8 ms per block, while computing a block takes over ten milliseconds, so it costs almost no time).
