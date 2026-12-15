# arch: operator layer (RDNA4 / gfx12 generic)

All GPU operators and their assembly tricks live in this layer, and they apply to every RDNA4 card. The tricks used include:

- WMMA operand layouts;
- barriers that wait only on LDS;
- LDS XOR swizzling;
- instruction sequences that widen narrow weights as they move into LDS (W8A16 / W4A16 / W4A8);
- fused dequantization, epilogues and GLU;
- implicit GEMM convolution;
- the S^T layout for FlashAttention;
- gfx12's `global_load_tr_b128` (per-lane addresses, 8×8 transposed load; gathered key rows become the WMMA operands of V^T directly);
- convrot rotation quantization;
- whole inline asm loops written by generators (hand-allocated registers; `kf asmx` checks counters, hazards and registers), bit-identical to the compiled loops.

Kernels are written per block (attention, DiT block, MoE, DeepSeek decode layer), fusing in the normalization, quantization, RoPE, gating and residuals before and after within the block. Which variant runs and how the work is split is the launch plan, which belongs to `runtime/sched/`; models call in through entry points such as `runtime/ops.h`; moving data belongs to `runtime/datapath/`. This layer depends only on `device/` (and uses only its types), not on runtime.

| File | Contents |
| --- | --- |
| `kcommon.h`, `gemm_common.h` | Device-side common pieces (wave32, WMMA fragments, type conversion) |
| `kernels.h` | Host-side launch interface for all operators of the image engine (`kern`); launch functions with several variants take plan parameters (`GemmPlan` etc.) |
| `gemm.hip` | Generic WMMA GEMM: all W×A combinations of bf16 / fp16 / int8 / fp8 / int4 / block-scaled fp8 (`FP8B`: E4M3 + 32×32 E8M0), LoRA branch, residual gating / GLU epilogues, implicit GEMM convolution, grouped GEMM |
| `attention.hip` | FlashAttention (bf16 / int8 Q·K, block-causal mask, KV segments, V transposed per head) |
| `gen_gemm_kloop.py` → `gemm_kloop.inc` | Asm K loops for GEMM: dense GEMMs where weights and compute are the same type (bf16 / f16 / int8 / fp8 / int4), implicit GEMM convolution, MoE grouped GEMM. Each variant is one whole inline asm block; K advances through SGPR offsets, with no VALU; bit-identical to the compiled loops. `KORAT_GEMM_ASM` / `KORAT_CONV_ASM` = 0 / 1 force them off / on |
| `gen_dit_ring.py` → `dit_attn_ring.inc` | Asm tile loop for DiT attention (head dim 128, V transposed); K / V^T are read from a copy laid out by fragment; bit-identical to `k_attn_vt`; `KORAT_DIT_RING` |
| `gen_dit_ring256.py` → `dit_attn_ring256.inc` | The same ring for head dim 256 (Ideogram 4.6, T5Gemma): two 16-key halves per 32-key tile, the plain `k_attn<256>` softmax reproduced exactly; kernel 0.35× the plain kernel's time, bit-identical; `QKNormArgs::k_tiles` lets the QK-norm-RoPE producer write K tiled so only V^T is copied per call (`attention_ring_tile`, `rt::attention_ktiled`) |
| `gen_attn_ring.py` → `llm_attn_ring.inc` | The ring for LLM prefill attention (see `llm/README.md`) |
| `gen_gdn_chunk.py` → `gdn_chunk.inc` | The sequential inter-chunk loop after the Gated DeltaNet prefill preprocessing, two inline asm blocks, bit-identical; `KORAT_GDN_NOASM=1` switches back to the compiled version |
| `vae_flash.hip` | Flash kernel for VAE mid-block attention (single head, head dim 384 / 512); scores stay on chip. Its rounding differs from the default path (GEMM → softmax → GEMM), so it is used only with `KORAT_VAE_FLASH=1` (`vae_flash` in `runtime/ops.h`); 1024² decode is 4–5 ms faster and just as close to the reference decode. Two layouts: shared Q (default: the waves of one query block split Q by dims in pairs and add partial scores through LDS, so head dim 512 can also do 128 queries per group; FLUX decode is another 2.5 ms faster) and the original layout (`KORAT_VAE_FLASH_SQ=0`); the plan is `vae_flash_plan` in `sched/attn` |
| `conv.hip` | The original direct convolution `conv2d_ref` (for comparison, with `KORAT_CONV=old`) |
| `quant.hip` | Per-row activation quantization + grouped regular Hadamard rotation (ComfyUI convrot). `QuantArgs::wave_rows`: one wave a row for rows of at most 512 values (the MoE SwiGLU rows), set only by paths that have no earlier result to match, because under fast math its rotation may round a scale differently by one ulp |
| `misc.hip`, `hybrid.hip`, `h3.hip`, `h3_audio.hip`, `krea.hip` | Normalization, RoPE, VAE helpers, softmax (rows with N ≤ 16384 are held whole in registers and read once, bit-identical to the old three-pass kernel; `KORAT_SOFTMAX_3PASS=1` switches back); the Qwen3.5 hybrid model (Gated DeltaNet), MOSS situ activation, FLUX.2 GroupNorm; H3 / H3 audio VAE; Krea 2 |
| `ksr_tile.hip` | Kandinsky ImageSR tile flow (no fast-math, `-ffp-contract=off`; bit-identical to the original host loop) |
| `llm.hip`, `llm_kernels.h` | LLM engine: decode GEMVs for each weight format (including fp8 × fp8), per-key decode attention (for QSA) / Gated DeltaNet, paged K/V writes and gathers, MoE routing, MoE GEMV entries (bf16 activations, or quantized activations: int8 × int8 / int4, fp8 × fp8 / int4, int4 × int4 with `v_dot4` / `v_dot8`), the MoE combine (fp32 expert outputs, or bf16 ones for the opt-in `--lossy moe-bf16`: the same per-column sum order) |
| `llm_seg.hip` | Resident decode segments (experimental, off by default, see `runtime/README.md`): a chain of single-row GEMVs + activation quantization prologues in one launch, grid barriers, weight prefetch workgroups |
| `llm_gemv.h`, `quant_row.h` | The unit body of `k_gemv` (`gemv_unit`) and the row body of `k_quant` (`load_norm`, `hadamard`), shared by `llm.hip` / `quant.hip` and `llm_seg.hip`, so resident segments are bit-identical to separate launches |
| `llm_skinny.hip` | LLM batched-decode linear layers (M ≤ 64) and MoE experts with ≤ 64 routed rows (one entry per expert, rows gathered by index): the weights are read directly from VRAM as the WMMA A operand, the waves in a block split K, and the reduction in LDS has a fixed order. Block shapes (rows split over blocks, or 64 columns a block) keep each output tile's WMMA order and K split, so they give the same bits and are chosen by speed (`sched::skinny_shape`). MoE entries also take quantized activations (int4 weights widened in registers to int8 / fp8, or int4 × int4 WMMA) |
| `gemm_grouped_q.hip` | The MoE grouped GEMM with quantized activations (`k_gemm` GR from `gemm.hip`, 64 × 128 tiles), in its own translation unit; each problem's per-row activation scales come with it (`GemmProb::sx`, taken by `xrow` when rows are gathered). Same-type pairs run the hand-scheduled K loop (`gen_gemm_kloop.py` grouped variants, bit-identical to the compiled loop). With integer activations the expert GEMV, skinny and grouped GEMM paths give the same bits (`korat-llm test-moe-act`) |
| `llm_attn.hip` | LLM paged attention: prefill causal GQA flash (two waves per head, each taking half the dims, exchanging partial logits through LDS), decode WMMA (G heads as 16 columns, P split into high and low parts, long segments of consecutive pages) |
| `ds4.hip`, `ds4_dec.hip`, `ds4_common.h`, `ds4_kernels.h` | DeepSeek-V4.1: FP8 / MXFP4 GEMV, sparse attention (WMMA for prefill), indexer, mHC; `ds4_dec.hip` holds the fused kernels for single-token decode (grouped GEMV + epilogue, single-kernel hc, two-stage attention). None of them use fast-math; the numeric conventions are in the headers |
| `mx4v2_gemv.hip` | Fused mx4v2 decode + GEMV (see below) |

## Division of work with the runtime layer

This layer provides variants and makes no choices: wherever one of several available variants has to be picked, the launch function takes it as a plan parameter, and `runtime/sched/` decides by shape (and by GPU). Launch functions that take plans:

| Launch function | Plan | Chooser (`runtime/sched/`) |
| --- | --- | --- |
| `gemm`, `gemm_glu`, `gemm_qkv` | `GemmPlan`: tile config, single LDS buffer, raster grouping | `gemm.h` `gemm_tile` / `glu_tile` / `qkv_tile` |
| `conv_gemm` | `GemmPlan`: convolution tile, raster grouping | `gemm.h` `conv_tile` |
| `gemm_grouped`, `gemm_grouped_tiles` | `GemmPlan` / tile config | `moe.h` `grouped_plan` |
| `attention` | Number of waves × key tile (changes rounding, by shape only) | `attn.h` `dit_attn_cfg` |
| `attn_prefill` | `AttnPrePlan`: ring / pre3 / v1, workgroup shape, stagger | `attn.h` `attn_pre_plan` |
| `attn_decode`, `attn_decode_scratch` | `AttnDecPlan`: WMMA kernel or per-key kernel, number of segments (changes rounding, by shape only), pages per segment | `attn.h` `attn_dec_plan` |
| `gdn_decode` | Prep + per-head update, or the fused one-launch step at 32 / 64 / 128 columns a block | `attn.h` `gdn_dec_path` |
| `ds4::gemv_group` | `GemvPlan`: rows per wave, blocks in flight, non-temporal loads (the per-lane fp32 chain of each row and the wave sum do not depend on them) | `ds4.h` `ds4_gemv_plan` |
| `bf16_rows_to_f32`, `dequant_rows_g4` | Workgroup cap for grid-stride | `common.h` `fill_workgroups` |

This layer keeps only the instantiations determined by the shape itself (which register tile M rows fall into, which template a head dim uses) and capability checks (`gemm_post_fused`, `attn_decode_w_ok`; an error or a fallback to 2 × 2 when a plan does not match an instantiation). Constants inside a single kernel that determine rounding are fixed in this layer and are the same on all GPUs: the split-K of decode GEMVs, the attention kernels' own key blocking.

Choices not yet moved out: the threshold for 4 rows per wave with single-row activations in the GGUF GEMV (`gguf_gemv.inc` `KORAT_GG_R4`), and the old-path switch of the DeepSeek FP8 GEMV (`ds4.hip` `DS4_GEMV_OLD`).

## Fused operators belong to this layer

Fusions such as dequantization, rotation and epilogues are common to all RDNA4 cards, so they are written here; for example, the int8 → bf16 widening is fused into the GEMM's LDS load.

`mx4v2_gemv.hip` is also a fused operator: the GEMV mode of the mx4v2 decoder, which multiplies the decoded FP4 weights directly with the activations without writing the expert out. Its kernel template `runtime/datapath/codec/mx4v2/mx4v2_dec.inc` belongs to the codec, so this file only includes that template, instantiates it in arch and provides `mx4v2_gemv`. The engine itself does not use it (`decode_raw` + the FP4 GEMV in `ds4.hip` is faster); the codec's `mx4v2_test` verifies it.

## Build

CMake target `korat_arch`; the HIP options are in `engine/CMakeLists.txt`:

- default `-O3 -ffast-math`;
- `ds4.hip`, `ds4_dec.hip` and `mx4v2_gemv.hip` are built without fast-math;
- `ksr_tile.hip` additionally gets `-ffp-contract=off`.

Before and after the layer split, the gfx1201 machine code of every kernel is byte-identical, with one exception: the call offset from the `k_mx4` decode kernel to `raw_chunk` changed, because the GEMV kernel moved to another compilation unit; the callee itself is the same.
