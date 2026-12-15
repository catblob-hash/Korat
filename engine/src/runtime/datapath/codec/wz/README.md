# wz: offline numerically lossless compression for all weight quantization formats

wz compresses a whole model file (safetensors / GGUF) tensor by tensor into one `.wz` archive. It unpacks to the original file (`--exact`, bit-identical) or to a file where only the signed zeros
are normalized (the default "value" mode; all values equal the original file). All formats share one encoder and one GPU decoder: ggz's rANS over byte units (`../ggz`).
GGUF block types use the ggml block as the unit; the other formats (fp32/fp16/bf16/fp8/int8/packed int4/fp4/scales...) use a 68-byte "element unit".
**Not yet wired into the engine** (neither the loader nor the data path uses it); see "Not done" at the end.

## Conclusions

- All common formats can be compressed. CPU and GPU decodes were checked byte by byte (every row below), and whole-file pack → unpack → `cmp` is byte-identical too.
- Floating-point weights save the most: bf16 / fp16 about **0.66**, fp32 0.84, fp8 e4m3 0.82–0.83, e5m2 0.71. Integer and 4-bit formats are close to full entropy:
  int8 0.54–0.89, packed int4 0.74–0.99, fp4 (NVFP4 / MXFP4) 0.94–0.99, GGUF i-quant / K-quant 0.94–0.97 (same as ggz).
  e8m0 / e4m3 block scales compress very hard: 0.13–0.50.
- Value mode only helps for fp4: 7–12% of the codes in DS4 / gpt-oss / NVFP4 are −0 (E2M1 code 8), and normalizing them saves another 2–3% (one DS4 shard
  0.9163 → 0.8893). In fp16 / bf16 / fp8, −0 is under 0.003%, and both modes give the same size.
- Almost always better than or equal to zstd -19 (zstd adapts per 128 KB block and also has LZ matching): bf16 0.665 vs 0.767, fp16 0.790 vs 0.913,
  fp8 0.825 vs 0.838, GGUF IQ3_S 0.971 vs 1.000, e5m2 0.7058 vs 0.7055. The two places where zstd wins: Qwen-Image int4 convrot by 0.3%
  (0.7367 vs 0.7337; runs of zero codes, which favour LZ) and bnb's u8 absmax by 1.4% (20 MB, 0.9088 vs 0.8952).
- GPU decode (RX 9070 XT, tensors of the same kind in one launch, 0.25 s warm-up, raw-equivalent): 1-byte codes (fp8 / int8 / packed int4 / fp4) **206–241 GB/s**
  (single model, 12-bit table), bf16 / fp16 / fp32 165–232 GB/s, DS4 mxfp4 codes (9 context models) 173 GB/s, small tensors (< 1 MB, for example the e8m0 scales of each
  expert) 27–105 GB/s. All are far faster than NVMe (12.5 GB/s).
- Compared with dedicated encoders: bf16 ties with x16 (0.6653 vs 66.6%); DS4 MXFP4 is worse than mx4v2 (whole shard 0.9163 / 0.8893 vs about 0.889 / 0.862),
  because mx4v2 uses the same expert's e8m0 scales as context for the codes, while wz's tables are per tensor and take no context across tensors.

## Two things added to ggz this time (`ggz.h` / `ggz_gpu.hip`)

1. **LDS bank conflicts**: on the GPU, each lane's units are strided by bsz in LDS. Element units were first 128 bytes = 32 dwords, so the same position in all 32 lanes fell on
   the same bank, and the fp16 VAE ran at only 70 GB/s. With 68 bytes (17 dwords, odd) it runs at 278 GB/s with the same compression ratio (each block's L is scaled up by 128 / 68,
   so block size and state overhead do not change). 8-byte elements can only use 72 (18 dwords, 2-way conflicts).
2. **12-bit probabilities**: the byte distributions of fp8 / int8 use more than 200 symbols and have long tails, so 10-bit probabilities (at least 1/1024 per symbol) cost 2–5% over the entropy
   (Qwen-Image FP8: order-0 entropy of a single tensor about 0.818, measured 0.840 with 10 bits, 0.825 with 12 bits). `Models::pbits` can now be 10 or 12, and `choose_plan(..., 0)` picks
   the cheaper one by estimate; a 12-bit table is 16 KB per model and is used only for tensors with ≤ 2 models (LDS still fits 8 waves). The kernel is templated on precision
   (`k_ggz<MQ, PB>`); GGUF stays at 10 bits: re-measured IQ2_S / IQ3_S / IQ4_XS / Q4_K / Q8_0 full 231 / 218 / 173 / 167 / 268 GB/s,
   light 271 / 268 / 268 / 273 GB/s, matching the ggz README.

In addition, `spec()` gained NVFP4, TQ1_0, TQ2_0, Q1_0 and Q2_0; `spec_elem()` / `spec_bytes_prev()` are the class layouts for element formats.

## Formats and detection (`detect.cpp`)

Each tensor is identified by dtype, name, sibling tensors with the same prefix, and `comfy_quant` / `_quantization_metadata`. This gives a label, an element width (0 = ggml block),
whether it is a scale, and how to normalize it in value mode. Candidate plans (`candidates()`) are all estimated from statistics and the cheapest is chosen; a plan with more models must save 0.2% more to be chosen.

| Label | Detection rule | Encoding candidates | Value mode |
|---|---|---|---|
| fp64 / fp32 / fp16 / bf16 (incl. "scales") | dtype; a leaf name in the scale set (`scale`, `weight_scale`, `weight_s_rel`, `absmax` ...) adds "scales" | Byte channels; bits of the highest channel as context for the next-highest channel (none / 2 bits / 3 bits) | −0 → +0 |
| fp8 e4m3 (ComfyUI / torchao `_weight_qdata`) | F8_E4M3, not one of the kinds below | Single byte; or the high bits of the previous byte as context | 0x80 → 0 |
| fp8 e4m3 (128x128 block scales) / (e8m0 block scales) | Has `weight_scale_inv` / has an F8_E8M0 `.scale` (DS4 non-expert) | Same as above | Same as above |
| fp8 e5m2 | F8_E5M2 | Same as above | Same as above |
| mxfp8 codes / scales | F8_E4M3 weight + F8_E8M0 (or U8) `weight_scale`, or comfy_quant mxfp8 | Codes as fp8; scales: previous-byte context | Codes 0x80 → 0 |
| nvfp4 codes / block scales | U8 `weight` + F8_E4M3 `weight_scale` (ComfyUI, interleaved layout); `weight_packed` (compressed-tensors) | Codes: single byte / previous-byte context; scales: previous-byte context | Code nibble 8 → 0 |
| mxfp4 codes (DS4) | I8 `weight` + F8_E8M0 `.scale`, element count × 16 matches | Same as above | Nibble 8 → 0 |
| mxfp4 codes (gpt-oss) / scales | U8 `*_blocks` + `*_scales` | Same as above | Nibble 8 → 0 |
| int8 / int8 convrot / int8 (torchao) | I8, comfy_quant int8_tensorwise (convrot) | Single byte / previous-byte context | Unchanged |
| int4 convrot (packed) | I8 + comfy_quant convrot_w4a4 | Same as above | Unchanged (int4's 8 is −8) |
| w4a8 / w6a8 packed codes, e4m3 scales | I8 `weight` + `weight_s_rel` (asym_w4a8_int8 / w6a8_int8) | Same as above | Unchanged / scales 0x80 → 0 |
| gptq / awq int4 qweight, int4 qzeros | I32 `qweight` (with `g_idx` = GPTQ) / `qzeros` | Single byte (nibble pairs) | Unchanged |
| nf4 / fp4 codes (bnb), bnb absmax | U8 `weight` + `quant_state.bitsandbytes__nf4/fp4`; `*.absmax` (U8 from double quantization) | Same as above / scales | fp4 nibble 8 → 0, nf4 unchanged |
| int16 / int32 / int64 / bool / other dtypes | dtype | Byte channels / single byte | Unchanged |
| gguf \<TYPE\> | GGUF tensors; block types use ggz's `spec()`, F32/F16/BF16/I8.. use element formats | ggz class layout | −0 codes in MXFP4 / NVFP4 blocks; F32/F16/BF16 −0 |
| metadata | JSON bytes such as `comfy_quant` | As-is | — |

Tensors under 64 KB, tensors that save less than 0.5%, and bytes outside tensors (file header, alignment padding) are stored as-is.

## Measurements

All run on the box (`wz test`: CPU encode + CPU decode check + GPU decode check + timing). "subset" means only the first ~2.5 GB of each label. zstd -19 is run on the first ~200 MB of raw bytes
of the same label in the same file (`wz dump`). The GPU column is the total over all batches of this label (raw bytes / decode time).

| Label | Test source | MB | Exact | Value | −0 share | zstd -19 | GPU GB/s |
|---|---|---:|---:|---:|---:|---:|---:|
| bf16 | Qwen-Image 2.1 bf16 (subset) | 2520 | 0.6653 | 0.6653 | 0 | 0.7670 | 177 |
| bf16 | Qwen3.5-9B bf16 (embed + lm_head) | 4069 | 0.6615 | 0.6615 | 0 | — | 187 |
| fp16 | MiniMax H3 image VAE (whole file) | 1169 | 0.7900 | 0.7900 | 0.0001% | 0.9133 | 232 |
| fp16 | embed of Qwen2.5-1.5B GPTQ / AWQ | 467 / 934 | 0.6653 / 0.6652 | same | 0.0006% | — | 185 |
| fp32 | MiniMax H3 audio VAE fp32 (whole file) | 605 | 0.8382 | 0.8382 | 0 | 0.9308 | 210 |
| fp8 e4m3 (torchao) | Qwen-Image 2.1 FP8 (subset) | 2517 | 0.8248 | 0.8247 | 0.0004% | 0.8378 | 236 |
| fp8 e4m3 (torchao) | MOSS-Image SFT FP8 (subset) | 2517 | 0.8208 | 0.8207 | 0.0004% | — | 235 |
| fp8 e4m3 (ComfyUI float8_e4m3fn) | synthetic ¹ | 638 | 0.8264 | 0.8264 | 0.003% | — | 230 |
| fp8 e4m3 (e8m0 block scales) | DS4.1 shard 6, non-expert | 162 | 0.8198 | 0.8198 | 0.0005% | — | 210 |
| fp8 e5m2 | synthetic ¹ | 638 | 0.7058 | 0.7057 | 0 | 0.7055 | 232 |
| mxfp8 codes / scales (e8m0) | synthetic ¹ | 638 / 20 | 0.8271 / 0.1496 | 0.8270 / 0.1496 | 0.0003% | 0.8330 / 0.1593 | 229 / 27 |
| int8 convrot | Qwen-Image 2.1 int8 convrot (subset) | 2567 | 0.8893 | 0.8893 | — | 0.8961 | 235 |
| int8 convrot (per row) | embed / lm_head of Qwen3.5-9B w4a8 | 2034 | 0.8895 | 0.8895 | — | — | 241 |
| int8 (int8_tensorwise, no rotation) | synthetic ¹ | 638 | 0.5394 | 0.5394 | — | 0.5482 | 234 |
| int4 convrot (packed) | Qwen-Image 2.1 int4 (subset) | 2517 | 0.7367 | 0.7367 | — | 0.7337 | 236 |
| int4 convrot (packed) | MOSS-Image SFT int4 (whole file) | 2378 | 0.8819 | 0.8819 | — | 0.8842 | 229 |
| w4a8 packed codes | Qwen3.5-9B w4a8 gptq (whole file) / Kandinsky ImageSR 2.0 W4A8 (whole file) | 3456 / 1966 | 0.9877 / 0.9878 | same | — | 0.9996 | 230 / 218 |
| e4m3 scales (weight_s_rel) | the same two files | 432 / 246 | 0.4468 / 0.4490 | same | 0 | 0.4530 | 192 / 124 |
| mxfp4 codes (DS4) | DS4.1 shard 6 (whole file) | 6795 | 0.9678 | **0.9385** | 11.69% | 0.9748 | 153–173 ² |
| mxfp4 scales (e8m0) (DS4) | same as above (1152 tensors of 0.37 MB) | 425 | 0.1313 | 0.1313 | 0 | 0.1330 | 102 |
| mxfp4 codes / scales (gpt-oss) | synthetic ¹ | 319 / 20 | 0.9840 / 0.1361 | **0.9609** / 0.1361 | 9.26% | 0.9877 | 215 / 27 |
| nvfp4 codes / block scales | synthetic ¹ (ComfyUI layout; compressed-tensors layout the same ±0.001) | 319 / 40 | 0.9945 / 0.4978 | **0.9756** / 0.4978 | 7.43% | 1.0000 / 0.5230 | 212 / 60 |
| gptq int4 qweight | Qwen2.5-1.5B-Instruct-GPTQ-Int4 (whole file) | 655 | 0.8572 | 0.8572 | — | 0.8604 | 208 |
| awq int4 qweight | Qwen2.5-1.5B-Instruct-AWQ (whole file) | 655 | 0.9161 | 0.9161 | — | 0.9175 | 211 |
| fp16 scales (GPTQ / AWQ) | same as above | 20 | 0.69 | 0.69 | 0 | 0.7279 | 28–73 |
| nf4 codes (bnb) / absmax (u8) | unsloth Qwen2.5-1.5B-Instruct-bnb-4bit (whole file) | 655 / 20 | 0.9664 / 0.9088 | same | — | 0.9686 / 0.8952 | 207 / 51 |
| gguf IQ3_S / IQ3_XXS / IQ4_XS / IQ2_S | RVN-Qwen3.8-27B IQ3_S-mtp (whole file, 12.2 GB) | 3643 / 2075 / 3022 / 800 | 0.9707 / 0.9716 / 0.9662 / 0.9604 | same | 0 | 1.0000 / 0.9950 / 0.9920 / — | 225 / 215 / 186 / 231 |
| gguf Q4_K / Q8_0 / Q2_K | same as above | 1582 / 451 / 241 | 0.9499 / 0.9420 / 0.9393 | same | 0 | 0.9776 / 0.9591 / — | 164 / 265 / 178 |
| gguf F32 / BF16 | same as above (norms, small tensors) | 58 / 24 | 0.3774 / 0.6721 | same | 0 | 0.4072 / — | 56 / 36 |
| gguf BF16 / F32 | qwem-3.8-27B mmproj BF16 (whole file) | 912 / 19 | 0.6638 / 0.4007 | same | 0 | — | 165 / 27 |

Whole files: DS4.1 shard 6 exact 0.9163 / value 0.8893; IQ3_S GGUF 0.9613 (0.9646 when ggz compressed only the block types; F32 / BF16 are now compressed too);
mmproj 0.6584; Kandinsky W4A8 0.9196; MOSS int4 0.8350; Qwen3.5-9B w4a8 0.8664; GPTQ 0.7772; AWQ 0.7684; bnb 0.8412.

Each ggml type (synthetic ¹: the same 83.9 million Qwen-Image weights, ggml's own quantizers, an imatrix of all 1s for the IQ types, `tools/ggmk.cpp`):

| Type | Exact | Type | Exact | Type | Exact |
|---|---:|---|---:|---|---:|
| F16 | 0.6710 | Q2_K | 0.9239 | IQ2_XXS | 0.9698 |
| BF16 | 0.6676 | Q3_K | 0.9856 | IQ2_XS | 0.9654 |
| Q4_0 | 0.9023 | Q4_K | 0.9478 | IQ2_S | 0.9589 |
| Q4_1 | 0.8885 | Q5_K | 0.9821 | IQ3_XXS | 0.9698 |
| Q5_0 | 0.9632 | Q6_K | 0.9701 | IQ3_S | 0.9683 |
| Q5_1 | 0.9285 | MXFP4 | 0.9213 | IQ4_NL | 0.9562 |
| Q8_0 | 0.9416 | NVFP4 | 0.9198 | IQ4_XS | 0.9653 |
| Q1_0 | 0.9704 | TQ1_0 ³ | 0.4219 | IQ1_S | 0.9713 |
| Q2_0 ³ | 0.4673 | TQ2_0 ³ | 0.3295 | IQ1_M | 0.9656 |

ggml's MXFP4 / NVFP4 quantizers do not produce −0 (the nearest-code search reaches +0 first), so both modes are the same. The synthetic file has only 5 tensors of 10–90 MB per type,
and the GPU runs at 110–260 GB/s (too few blocks per launch, so this is low; see the table above for the numbers on the whole IQ3_S file).

¹ Synthetic: `tools/synth_quant.py` takes 17 linear layers (1.28 GB) of Qwen-Image 2.1 bf16 and quantizes them with each format's reference quantizer (eager nvfp4 / mxfp8 from ComfyUI comfy_kitchen;
per-tensor scaling for fp8 / int8; a few self-written lines following the spec for gpt-oss MXFP4 and compressed-tensors NVFP4), then writes them in the layout each format's loader reads.
² For the same tensors, most batches run at 173 GB/s and a few at 37–130 GB/s (the same data differed 4x between two runs; it looks like other GPU activity on the box; not investigated).
³ The ternary / 2-bit formats quantize weights that were not trained as ternary, so the codes use almost only a few values; the ratios are not representative.

CPU: encode 0.7–1.3 GB/s (12 threads, including statistics for all candidates), CPU decode + compare 1.1–1.9 GB/s; `unpack` 1.3–2.0 GB/s.

### Whole-file round trip (`tools/roundtrip.sh`: pack → `wz verify --gpu` → unpack → compare)

| File | Mode | Raw → archive | Result |
|---|---|---|---|
| MiniMax H3 image VAE fp16 | exact / value | 1168.5 → 924.2 MB (0.7909) | `cmp` identical / only the sign bits of 347 −0 values cleared (`tools/zdiff.py`) |
| qwem-3.8-27B mmproj BF16 GGUF | exact | 931.1 → 614.1 MB (0.6595) | `cmp` identical |
| Synthetic GGUF (27 types) | exact | 1316.0 → 1120.5 MB (0.8515) | `cmp` identical |
| Kandinsky ImageSR 2.0 W4A8 | exact | 2282.3 → 2104.3 MB (0.9220) | `cmp` identical |
| Qwen2.5-1.5B GPTQ-Int4 | exact | 1149.9 → 895.7 MB (0.7790) | `cmp` identical |
| Synthetic fp8 e4m3 | exact | 637.5 → 527.1 MB (0.8267) | `cmp` identical |
| Synthetic NVFP4 / gpt-oss MXFP4 | value | 358.6 → 331.1 / 338.7 → 309.1 MB | Only 23.68 million / 29.51 million −0 values cleared, matching the counts recorded in the archive |
| Qwen2.5-1.5B AWQ | value | 1614.6 → 1242.4 MB (0.7695) | Only 2674 −0 values cleared |

Each one was run through `wz verify --gpu`: the CPU decode of every tensor matches the source (value mode: the normalized source, and the number of normalized elements matches the archive's record), and the GPU
decode of every encoded tensor is byte-identical. pack runs at 0.35–0.67 GB/s (single process, including the CPU check).

## Tiers

Reuses ggz's `tier_plan()` (`--tier`). Blocks of element formats scale L up by 128 / 68, so block size is the same as for ggml blocks. Measured (Qwen-Image bf16 / FP8, DS4
shard, about 800 MB per label):

| Tier | bf16 | fp8 | DS4 mxfp4 codes | Notes |
|---|---:|---:|---:|---|
| nvme (default, L 32) | 0.6658 | 0.8415 | 0.9679 | Full encoding |
| stream (L 16) | 0.6670 | 0.8431 | 0.9691 | Blocks half the size, 0.1% more state overhead; same GPU speed |
| busy (budget 0.1) | 1.0000 | 0.9937 | 1.0000 | One class is a whole byte channel, which exceeds the budget of 0.1 steps / byte, so it barely compresses |
| vram / ondemand | as-is | as-is | as-is | Same as ggz |

(This table was measured before 12-bit probabilities were added; fp8 nvme is now 0.8248. The differences between tiers are unchanged.)

## File format

See the top of `wz.h`: a 4 KB file header; one 4 KiB-aligned region per tensor (one O_DIRECT read gets one tensor), either as-is or
`RegHdr | Step[bsz] | u16 freq[nmodels][256] | u64 block offsets | ggz blocks | tail bytes`; then the bytes outside tensors and the directory. `unpack` writes each segment back at its original
offset. The blocks in a region are ggz blocks and are decoded directly by `ggz::decode()` (`gpu_batch()` in `wz_main.hip` is a usage example).

## Usage

```
./build.sh                                   # build on the box (not under the GPU lock): build/wz
build/wz scan M.safetensors                  # label and encoding of each tensor
~/kforge/scripts/gpu.sh -t 900 build/wz test M.safetensors --gpu --bench 10 [--max-mb 2500] [--mode exact|value|both]
build/wz pack M.safetensors M.wz [--exact] [--tier nvme|stream|busy]
~/kforge/scripts/gpu.sh -t 600 build/wz verify M.wz M.safetensors --gpu
build/wz unpack M.wz M.out
build/wz stats M.wz
build/wz dump M.safetensors d.bin --label "fp8 e4m3 (torchao)" --max-mb 200 && zstd -19 -T12 d.bin   # baseline
tools/roundtrip.sh build/wz OUTDIR exact|value FILES...       # whole-file round trip
python tools/synth_quant.py SRC_bf16.safetensors OUTDIR --mb 1200   # synthetic nvfp4 / mxfp8 / e5m2 / e4m3 / int8 / gpt-oss mxfp4 / CT nvfp4
g++ -O2 -std=c++17 tools/ggmk.cpp -I $LLAMA/ggml/include $BUILD/ggml/src/libggml-base.a -lpthread -lm -fopenmp -o ggmk
./ggmk OUTDIR synth_ggml.gguf --max-elems 1e8                     # every ggml type
```

Logs on the box: `~/wz/logs/` (real.log, synth_res.log, zstd.log, roundtrip.log, ggzbench*.log, tiers.log).

## Not done

- **Wiring into the engine** (out of scope this time): the loader reads the region of each tensor (4 KiB aligned), and the data path launches `ggz::decode()` after H2D; value mode's −0 has
  no effect on kernels. safetensors / GGUF parsing has its own copy in `detect.cpp` (GGUF supports >4 dimensions and unknown types); the engine's `core/gguf` was not changed.
- Cross-tensor context: using each block's own scale as context for fp4 / MXFP4 codes (what mx4v2 does) could save another 2–3%; with per-tensor tables and context only within a unit, this is not possible.
- In the busy tier, element formats barely compress (one class = one byte channel); channels would have to be split further into subclasses to make use of a small budget.
- Tables are static per tensor: tensors whose rows differ widely in magnitude (per-tensor-scaled fp8 / int8) could use separate tables per row segment, and the 0.3% that zstd wins on int4 convrot is just
  runs of zero codes. Not done.
- Not tested on real files: bnb fp4, compressed-tensors int4 `weight_packed`, MX variants other than F8_E8M0, w6a8, torchao int8, GGUF I/F64.
  The detection rules are written, but they were not tested on synthetic or real files.
- The CPU decoder is a scalar reference implementation (1–2 GB/s, 12 threads), used only for checks and `unpack`.
