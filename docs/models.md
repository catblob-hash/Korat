# Models

How each supported model is implemented, how it aligns with the official implementation, and where it deviates from ComfyUI.

## MOSS-Image

OpenMOSS's 5B single-stream DiT (42 blocks, width 3072). The text encoder is the original Qwen3.5-9B, and the VAE is FLUX.2's. The implementation follows the official `pipeline_moss_image.py` (remote code; diffusers has no such class):

- **Text encoder**: the Qwen3.5 hybrid architecture. Of its 32 layers, 24 are Gated DeltaNet (causal convolution + recurrent delta rule, fp32 state, gated RMSNorm) and 8 are full attention with a sigmoid output gate (head 256, RoPE only on the first 64 dims, MRoPE 11/11/10). Template: `<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n<think>\n`. All tokens of the last layer, after the final norm, are taken. It shares one class with Qwen3-VL (the same vision tower, only without DeepStack), so the built-in PE can also run Qwen3.5-family models directly (including fine-tunes such as the official Qwen-Image-2.1-PE). It reads bf16 (converted to int8 at load time), ComfyUI int8 convrot, and `asym_w4a8_int8` (`qwen3.5_9b_w4a8_gptq`: at load time, the 4-bit codebook × fp8 group scales are decoded on the GPU to the int8 grid, which gives exactly the weights ComfyUI's kernel sees).
- **DiT**: shared AdaLN (shift / scale / gate), with RMSNorm·w·(1+scale)+shift fused into the quantization prologue. The situ gated FFN (4·tanh(g/4)·σ(g)·25·tanh(h/25), in a fast form with 2 exp + 1 reciprocal, relative error ≤1e-6) is fused into the GEMM epilogue. The per-head RMSNorm of q/k, the 4-axis (r, f, h, w) rotate-half RoPE and the transpose of V are fused into the QKV GEMM epilogue (the [M, 9216] intermediate is no longer written). For ffn_down (K = 8192), the row strides of the weights and activations are padded by 128 bytes, to avoid the cache/channel conflicts of power-of-2 strides. Runtime LoRA on quantized weights is accumulated in fp32 inside the main GEMM as a low-rank tail (rank extra K). The two text refiner blocks do not depend on the timestep, so they are computed once per condition and cached. All precisions, block streaming and LoRA (merge / runtime branch) work the same as in the Qwen DiT.
- **Scheduling**: `moss` = the official `MOSSImageScheduler` (shift 5, aligned to the 1/1000 training grid and deduplicated; matches the official values to 6e-8). Other schedulers can also be chosen (the static shift is replaced by mu = ln shift). Official defaults: 50 steps, CFG 3, and **the negative pass skips block 22**. Skip-layer guidance (SLG) is optional.
- **VAE**: FLUX.2, 2×2-packed into 128 channels (c, dy, dx order) + BatchNorm-statistics normalization. Channel widths are read from the weights, so both the official small decoder (`flux2-vae_small`, diffusers naming) and ComfyUI's full decoder (`flux2-vae`, LDM naming) work.

### Image inputs (every form that is allowed in principle)

| Input | LoRA needed | How |
| --- | --- | --- |
| Reference image · Moss-Image-Edit format | `moss_image_edit_lora_rank_64_bf16` (chinoll/Moss-Image-Edit) | Reference images at t=0, RoPE (i+1, 0, centered); they attend only to each other; K/V is computed once (shared by cond / uncond). The text encoder does not see the images. Long side capped at 1024 by default (the publisher's default is 512) |
| Reference image · ai-toolkit (kv_cache on) | MOSS edit LoRAs trained with ai-toolkit | Reference images placed at the image's f position; they attend only to each other; K/V is cached. The text encoder also sees each reference image as `Picture N:` (≤384² pixels), with an adjustable "image attention strength (看图强度)" (a log bias added to attention on these tokens) |
| Reference image · ai-toolkit (kv_cache off) | same as above | Reference images at t=0 stay in the sequence and take part in full attention; recomputed every step |
| Color / depth control | `moss_image_color_depth_control` (replaces video_embedder with a 384-channel one) | Input [noise \| color latent \| depth latent] × strength; an active range can be set (ComfyUI's percent→sigma) |
| Layout | none | Draw boxes on the canvas; the server generates a JSON prompt in the official `abs_centralized` / `yxyx` format |

The edit LoRA's results depend heavily on wording. Write the prompt as in the official workflow: "Change only …. Keep the character, face, hair, pose, background and composition unchanged.".

### Precision (DiT)

1024×1024 (4096 image tokens) + 77 text tokens, one forward pass. The velocity field is compared with an **fp32** reference that uses the official bf16 weights (the official torch bf16 pipeline itself scores 0.99925). Each step = 2 forwards (CFG; the negative pass has one block fewer):

| Mode | Model | Cosine | Per forward |
| --- | --- | --- | --- |
| W16A16 bf16 | `moss_image_sft_bf16` | 0.99990 | 432 ms |
| W16A16 fp16 | bf16 → fp16 | 0.99993 | 434 ms |
| W8A16 int8 | `moss_image_sft_int8_convrot` | 0.99814 | 468 ms |
| W8A8 int8 | same as above | 0.99717 | 300 ms |
| W8A8 int8 + int8 attention | same as above | 0.99691 | 284 ms |
| W8A8 int8 | bf16 converted to int8 at load time | 0.99717 | 299 ms |
| W8A16 fp8 | unsloth `MOSS-Image-SFT-FP8` | 0.98639 | 441 ms |
| W8A8 fp8 | same as above | 0.97911 | 298 ms |
| W4A16 | toxicdog `moss_image_sft_int4_convrot` | 0.77410 | 464 ms |
| W4A8 int8 / fp8 | same as above | 0.774 / 0.772 | 308 / 327 ms |
| W4A4 | same as above | 0.68278 | 219 ms |
| W4A4 + int8 attention | same as above | 0.67840 | 203 ms |

MOSS is much more sensitive to weight noise than Qwen-Image (the later layers amplify the error; even the official bf16 residual stream drifts). So the per-row-scaled int4 file itself (about 11% relative weight error per layer) clearly loses quality: W4A16 / W4A8 images are usable but details change, and W4A4 degrades clearly and is not recommended. Whole sampling at 1024², 30 steps, CFG 3: bf16 25.7 s, int8 18.1 s, int4 W4A4 12.9 s. With the 8-step DMD LoRA (lodestones, CFG 1), int8 takes 2.7 s. In each forward (int8 W8A8), attention takes about 97 ms, GEMMs about 184 ms and normalization/quantization about 18 ms. A runtime LoRA (rank 64–128) adds 25–40 ms per forward.

Model download script `~/Korat-data/models/download_moss.sh` (resumable): Comfy-Org/MOSS-Image's bf16 / int8 DiT, Qwen3.5-9B bf16, flux2-vae_small, the edit and color/depth control LoRAs, unsloth's fp8, toxicdog's int4, lodestones' 8-step DMD LoRA, and the Qwen3.5 tokenizer.

### Alignment (comparison scripts `engine/tools/ref/moss_*.py`, `qwen35_te_ref.py`, `flux2_vae_ref.py`)

| Module | Result |
| --- | --- |
| VAE encode | Latent cosine vs diffusers fp32 0.99995; reconstruction PSNR 41.20 dB (official 41.29, full decoder 41.52) |
| VAE decode | Same latent: PSNR vs official 53.9 dB |
| Text encoder (W8A16) | Vs transformers' official Qwen3_5Model (same weights): per-token cosine mean 0.99991, min 0.99936. With images, text tokens min 0.995; image tokens are unstable in every bf16-level implementation (official bf16 vs fp32 has a min of only 0.25) |
| DiT | See the table above. The three reference image formats vs the MossEditModel / ai-toolkit implementations: 0.9967–0.9971 (bf16 reference) |
| LoRA | Edit LoRA: bf16 merge 0.99929, runtime branch 0.99919, int8 branch 0.99862. Color/depth control LoRA: bf16 vs fp32 0.99825 (official bf16 only 0.979) |
| Full sampling | Edit, 24 steps: final latent cosine vs official MossEditModel sampling 0.986 |

## Krea 2

Krea's 12B single-stream DiT (28 blocks, width 6144, 48 query heads / 12 KV heads (GQA), SwiGLU 16384). The text encoder is the original Qwen3-VL-4B. The VAE is Qwen-Image's (the first version: Wan2.1 structure, 8×, 16 channels). The implementation follows the official code (`mmdit.py` / `sampling.py` / `encoder.py` in github krea-ai/krea-2; diffusers 0.43's `Krea2Pipeline` is the same):

- **Text**: the official template (a system prompt describing the task + user + assistant suffix). The hidden states of Qwen3-VL layers 2, 5, …, 35 are taken (12 of them), and the 34 tokens of the system prefix are dropped. The official code pads the prompt to 512 before appending the suffix, and uses cumulative positions and an attention mask to skip the padding. The engine simply does not insert padding (the result is the same: against HF's original padded layout, cos ≥ 0.99993 for all 12 taps). In the DiT, "text fusion" runs first: 2 attention blocks across each token's own 12 layer states (one call, with key ranges grouped per token), a 12 → 1 projection, then 2 refiner blocks, and finally RMSNorm → Linear → GELU → Linear. It depends only on the prompt and is computed once per condition.
- **DiT**: [image; text] single-stream joint attention, q / k RMSNorm (1 + w), interleaved-pair RoPE (θ 1000, head dims 32 / 48 / 48 for (0, row, column), text at the origin), and the attention output multiplied by sigmoid(gate linear layer). Per-block modulation = the shared tproj(GELU(t)) + a per-block bias. As in the official code, the timestep is first cast to bf16, then multiplied by 1000.
- **Scheduling**: `krea` = the official exponential time-shift Euler (linspace(1, 1/n, n); mu: fixed at 1.15 for Turbo; for Raw, linear from 0.5 to 1.15 as the image token count goes from 256 → 6400). Turbo (distilled): 8 steps, no CFG. Raw: 28 steps, CFG 5.5. `cfg` uses the standard convention: the official guidance_scale g corresponds to cfg = g + 1 (official formula v = c + g (c − u)). Other schedulers can also be chosen.
- **Image-to-image / inpainting**: Qwen-Image VAE encode (RGB, alpha composited onto white), one token per 16 px, and the same init / mask protocol as Qwen / MOSS.
- **LoRA**: both the official naming (`diffusion_model.blocks.N.attn.wq`) and the diffusers naming (`transformer.transformer_blocks.N.attn.to_q`, `text_fusion.*`), with lora_A/B or lora_down/up. A LoRA on the 12 → 1 projection is merged on the host.

- **Alignment**: text fusion output vs the fp32 official module: cos 0.999999. A single velocity field vs fp32 is only 0.969 (engine bf16) — official bf16 itself is only 0.972; this model is very sensitive to bf16-level noise. Running the full 8-step Turbo with the same noise, the final latent / image vs the fp32 official loop: official bf16 0.957 / 22.8 dB, engine bf16 0.963 / 23.7 dB, engine int8 W8A8 0.946 / 21.9 dB (same composition and subject; detail positions drift). On a small random model with the official structure (`krea_ref.py tiny`), the velocity field scores 0.999996, and LoRA (random, covering all linear layers, diffusers naming) merge / runtime branch / int8 all score 0.99999.
- **Speed** (int8 Turbo, W8A8): at 1024², about 580 ms per step (attention 131, GEMM 422; the latter includes the QKV epilogue. q / k normalization, RoPE and the V transpose are merged into the QKV GEMM epilogue, and the sigmoid gate is applied when attention writes its output; previously 590–600 ms per step). 8 steps take 4.7 s. A whole image takes about 5.7 s with the model already loaded (text encoder streamed from the file 0.9 s, VAE 0.15 s). At 2048², 3.6 s per step (7/28 blocks streamed), 37 s per image. The bf16 file at 1024² takes about 1.0 s per step (half the blocks streamed). The int8 DiT takes 12.2 GiB. LoRA on int8 weights uses the runtime branch; a style LoRA (264 modules) adds 6%.

Weights: Comfy-Org/Krea-2 (no Hugging Face access request needed): `krea2_turbo_int8_convrot` / `krea2_turbo_bf16` / fp8 and others, `qwen3vl_4b_bf16`, `qwen_image_vae`. Download script: `~/Korat-data/models/download_krea_ksr.sh`. Comparison scripts: `engine/tools/ref/krea_ref.py` (`ids` / `taps` / `vae` / `dit` / `e2e`; the DiT reference streams blocks to the GPU and runs the official modules in fp32) and `krea_job.py`; on the engine side, `build/krea_test dit|te|vae`.

## Kandinsky ImageSR 2.0 (super-resolution)

Kandinsky 5's visual DiT (50 blocks, width 2560, 20×128 heads, GELU FFN 10240) does one-step flow-matching super-resolution. The input image is cut into 1024 px output tiles (low-res tile = 1024 / scale, 25% overlap). Each tile is upscaled bicubically to 1024 (torch's bicubic, A = −0.75), encoded with the FLUX.1 VAE (mode × 0.3611), updated in one step x0 = lq − t·v at a baked timestep t, and decoded. The tiles are blended with a border-aware Hann window and converted to 8 bits. There is no text encoder: the official release baked the "zero text" conditions (time embedding, per-block modulation, cross-attention output) into weight tables for 26 timesteps, and the engine reads the tables directly.

- **Task** `upscale`: `inputs.image`, with family parameters `scale` (1 = same-size enhancement, 2, 4), `creativity` (0…8, default 4, mapped to the official preset t for each scale) or `t` (one of the 26 baked values), and `overlap` (default 0.25). Output = input × scale (at most 8192 per side). Alpha is dropped, as in the official code.
- **Weights**: official bf16 (diffusers file, 7.9 GB) and official INT8 ConvRot / W4A8 ConvRot (ComfyUI format), all in `upscale_models` (the backend also lists this folder as a diffusion_models folder). The VAE is the FLUX.1-schnell VAE shipped with the model (diffusers format; the engine's FLUX VAE class gained a FLUX.1 mode without BN and without quant conv).
- **Alignment** (`engine/tools/ref/ksr_ref.py`, `ksr_job.py`, `build/ksr_test dit|vae`): DiT velocity field cos vs the fp32 reference: engine bf16 0.99997 (official bf16 autocast path 0.99982), INT8 ConvRot 0.99977, W4A8 0.9941. VAE decode vs diffusers: 60.9 dB. For encode, both sides' bf16 are about 3% from fp32 (the engine slightly closer). Whole pipeline vs the official `KandinskyImageSRPipeline`: ×1 (2 tiles) 52.6 dB, ×2 47.9 dB, ×4 (4 tiles) 42.9 dB. The differences are noise scattered over details, with no seams.
- **Speed** (9070 XT): per 1024² tile, DiT 264 ms (int8) / 360 ms (bf16), VAE encode about 66 ms, decode about 112 ms. 1024² → 4096² (25 tiles) with int8: 11.6 s (previously 22.0 s). Each tile's bicubic upscale, VAE input / output, one-step update, Hann blending and the final 8-bit conversion all run on the GPU (`kern::ksr_*`; this file is built without fast-math and without FMA contraction, so results are bit-identical to the old host loops), so the 64 MB padded image no longer goes back and forth. The DiT's q / k normalization, RoPE and V transpose are merged into the QKV GEMM epilogue. The baked cross-attention output is added in the output projection's epilogue. The FFN's GELU(erf) is replaced by a branch-free erfc fit (relative error ≤ 1.5e-6; more accurate on the negative half-axis than fp32's 0.5x(1+erf)).

## MiniMax H3 (image + audio-video)

MiniMax's 33B single-stream DiT (50 blocks, width 5376, 56×128 heads; about 13B of it is AdaLN). The image model MiniMax-H3-Image and the audio-video model share the same Transformer. The text encoder is Qwen3-VL-32B truncated to 50 layers. The implementation follows the official port in diffusers 0.43 (`transformer_minimax_h3*.py`, `autoencoder_kl_minimax_h3*.py`, `modular_pipelines/minimax_h3*`). Specs are collected in `ubuntu:~/korat-ref/h3/spec_*.md`.

- **Text encoder**: Qwen3-VL-32B, layer 50 output (without the final norm). The prompt is tokenized as is, with no chat template and no special tokens. The 24 GB of int8 layers are all streamed layer by layer from the file into VRAM (two layers in flight; reading the next layer overlaps computing the current one), so a loaded DiT does not have to make room. The vision tower is loaded only when there are images.
- **DiT**: AdaLN depends only on the timestep t (plus 3 modality rows), so it is computed once per distinct t (from the 1025×8 time curve + [96768, 8] projection of ComfyUI "pruned" files, or from the full projection of the official files, precomputed at load time). It is folded into the quantization prologue and no longer computed in the blocks. RoPE rotates only the first 96 of each head's 128 dims. At load time, the in-head dims of q/k are reordered to the pairing used by the fused QKV epilogue (v is untouched; attention results do not change). The FFN is chunked by 8192 rows (video sequences are 30–40 thousand rows). The two text refiner blocks do not depend on t; they are computed once per prompt, and their weights are freed after use. The input projection and output head use fp32, as in the official code.
- **Two weight layouts**: the official bf16 file (66 GB) has qkv interleaved per head, `[q k v]`, and complete PDD heads. Files converted by ComfyUI have stacked `[q; k; v]`, and PDD heads 1–5 are stored as differences from head 0. Both are unified at load time.
- **MiniMax-H3-Image (text-to-image)**: CFG is distilled away. Fixed 6-step PDD grid (one output head per step), velocity-form Euler. When the canvas is smaller than 2048², it generates at a larger size and scales back down, as in the official code. The VAE is a 24-layer, 1024-wide ViT decoder. It decodes in 256 px tiles (overlap ≥64 px) and blends them linearly, as in the official code; the tiling itself is part of the official output.
- **Audio-video (text-to-video + audio)**: sequence `[text | stereo audio 2×Ta rows | video]`. Two schedules, video shift 12 / audio shift 3 (same linspace), blend-form Euler, no CFG. 24 fps, frame count 17n+5, audio 40 latents/s. The video VAE is a 36-layer, 2048-wide ViT (3-axis RoPE): 7 latents per window, stride 5, 256 px tiles, with the official cross-fade between windows. The audio VAE is a BigVGAN decoder (fp32; SNR 95.8 dB per sample vs official; 5 s of stereo in 57 ms). The server muxes the result into an H.264 + AAC mp4 with ffmpeg.

Alignment (the reference implementations are written independently from the official code and run in fp32, block by block on the GPU: `engine/tools/ref/h3_dit_ref.py`, `h3_te_ref.py`, `h3_vae_ref.py`, `h3_audio_ref.py`):

| Check | Result |
| --- | --- |
| Text encoder layer 50 output (int8 file) | Cosine 1.000000 (worst token 0.999988) |
| DiT first-step velocity, pruned int8 file, bf16 activations / int8 activations | 0.99997 / 0.9975 |
| DiT first-step velocity, official bf16 file (converted to int8 at load time, int8 activations) | 0.9994 |
| Latent after 6 steps, bf16 activations / int8 activations | 0.9975 / 0.9875 |
| Image VAE (official tiled decode) | PSNR 57.6 dB |
| Audio VAE | SNR 95.8 dB |

The int8 activation error is amplified mostly in blocks 30–39 (switching only these blocks to bf16 activations gives 0.9928 after 6 steps; switching 20 blocks to bf16 gives 0.9937). So the UI defaults H3-Image to bf16 activations (W8A16): at 2048², a step goes from 1.04 s → 1.71 s, 4 s more over 6 steps. fp16 activations (fc2 still in bf16, see [Precision](precision.md)) have slightly lower error on the step-0 velocity field and are faster; they can be chosen in the UI. The audio-video model defaults to Follow weight format (按权重格式) (int8 activations: with many steps and long sequences, time is the main cost). Choose bf16 when needed. `KORAT_H3_A16="30-39"` makes only the given blocks use bf16 activations (experimental).

Measured (9070 XT, int8 pruned file, bf16 attention; image W8A16, video W8A8):

| Task | Size | Per step | Other |
| --- | --- | --- | --- |
| H3-Image text-to-image | 2048² | 1.71 s × 6 steps (int8 activations 1.04 s) | |
| H3-Image text-to-image | 1024² | 280 ms × 6 steps (int8 activations) | VAE 83 ms |
| Audio-video | 832×480, 5.2 s (124 frames) | 5.9 s × 8 steps | video VAE 11.3 s, audio VAE 57 ms |

When the prompt changes, the text encoder streams 24 GB of layer weights (about 2.5 s, essentially the NVMe sequential read speed). A DiT cold load takes about 2.5 s (int8 file, 21 GB; see "Weight loading" in [Engine](engine.md)). The video VAE needs 4.5 GB of VRAM. The DiT is unloaded before decoding, and the next task reloads the DiT in about 2.5 s.

Not done yet: H3-Image editing (reference images), first/last-frame and reference-to-video (fl2va / ref2va, which need the video VAE encoder and an audio encoder), the official PE model (Qwen3.8-27B), LoRA, preview.

## Qwen-Image 2.1: alignment with the official implementation

Reference implementation: diffusers 0.43 `QwenImage21Transformer2DModel` / `AutoencoderKLQwenImage21` / `QwenImage21Pipeline`, transformers 5.16 `Qwen3VLForConditionalGeneration`. The comparison scripts are in `engine/tools/ref/`.

| Module | Result |
| --- | --- |
| VAE encode | Latent cosine vs official 0.99986; reconstruction PSNR 42.16 dB (official 42.12 dB) |
| VAE decode | Decoding the same latent: PSNR vs official 55.9 dB |
| DiT | Velocity field cosine vs official bf16: W16A16 0.99989, W8A8 0.99976 (every mode is in the table in [Precision](precision.md)) |
| Text encoder (W8A16) | With the fp32 reference as ground truth: text token cosine min 0.9993, mean 0.9999. The official bf16 pipeline itself has a min of only 0.889 |
| Tokenization | The Rust side matches the official processor token by token |

### Corrected ComfyUI deviations

1. **Scheduler**: the official scheduler is an exponential dynamic shift. mu varies linearly with the target token count, from 0.5 (256) to 0.9 (8192), and the tail is stretched to `shift_terminal = 0.02`. ComfyUI hard-codes shift 0.69 and does not stretch the tail. The `flowmatch` scheduler here matches the official one (mu can be overridden manually).
2. **Default canvas**: the official code sets the output size from the aspect ratio of the **last** reference image. ComfyUI uses the first one.
3. **Reference image RoPE**: the official code uses an integer grid. ComfyUI adds an extra half-cell offset when the parities differ.
4. **conv3d degeneration**: the VAE's causal conv3d (all temporal kernels are 1) and the vision tower's Conv3d patch embed take MIOpen's slow 3D path on ROCm. Here they run as a 2D implicit-GEMM convolution and a plain GEMM respectively, and upsampling is fused directly into the convolution's loads.
5. **int8 text encoder precision**: Qwen3-VL's middle layers have "attention sink" activations with magnitudes in the tens of thousands. Per-token int8 activation quantization (ComfyUI's approach) quantizes almost every other value in the same row to 0. Here the text encoder defaults to **W8A16** (int8 weights are converted to bf16 while being moved into LDS; activations only get the Hadamard rotation, with no quantization). It is only a few tens of milliseconds slower. DiT activations do not have this problem: with Follow weight format, int8 models run W8A8. Every stage can be changed in the UI (see [Precision](precision.md)).
6. The residual stream is fp32 throughout (official: bf16). Normalization and RoPE angles are computed in high precision.
