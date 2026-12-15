# ggz: offline lossless compression of GGUF quantized weights, with a decode budget per data path tier

ggz compresses GGUF (ggml) block-quantized tensors offline. They decode to the tensor's original GGUF bytes (bit-identical), so the existing GGUF kernels need no changes.
At encode time, the plan is chosen by the tier where the tensor is expected to reside (VRAM / RAM over PCIe / NVMe): the tighter the decode budget, the fewer byte classes are encoded, and when it is tight enough nothing is compressed at all.
The format is defined in the comment at the top of `ggz.h`; the GPU decoder is in `ggz_gpu.hip` (gfx1201). **Not yet wired into the engine** (neither the loader nor the data path uses it).

## Conclusions

- GGUF quantization codes are already almost at full entropy. The whole RVN-Qwen3.8-27B IQ3_S-mtp (12.15 GB, 10 quantization types) compresses to at best **0.9646**
  (3.5% saved); the light plan (about 0.06 rANS steps per raw byte) saves only 1.1–1.3%.
- GPU decode (RX 9070 XT, the several tensors of a whole layer in one launch): full encoding 167–232 GB/s raw-equivalent, light 255–272 GB/s. The light plan already hits VRAM bandwidth
  (read compressed + write raw ≈ 530 GB/s), so it is not much faster than full encoding.
- Decode latency of a single block (L = 8, 256 ggml blocks): light 23–42 µs, full 43–96 µs. For on-demand reads, this tail latency is longer than the PCIe time saved.
- So the conclusion per tier is: neither the VRAM tier nor "fetch from RAM on demand" is compressed; prefetch / streaming and NVMe / one-time loading use full encoding. See the table below.

## Tier policy (`tier_plan()`)

Reading S bytes at once from a link with bandwidth W, compression saves (1 − c)·S/W, at the cost of the decode latency t of the last block (earlier blocks overlap with the transfer). It pays off only when
S ≫ t·W/(1 − c).

| Tier | Plan | Reason (measured) |
|---|---|---|
| VRAM (GEMV reads it every token) | None | Any decode is added to every token |
| RAM, fetched only once routed to (latency-sensitive) | None | W = 52 GB/s: full c ≈ 0.966, t ≈ 60 µs → S must exceed about 90 MB; light c ≈ 0.989, t ≈ 30 µs → S must exceed about 140 MB |
| RAM, prefetch / streaming (GPU has idle time) | Full, L = 16 | 3.4% of PCIe time saved; at 52 GB/s inflow, decoding takes about 25–30% of GPU time |
| RAM, streaming but the GPU is the bottleneck | Light (budget 0.1), L = 16 | 1.1% saved; decoding runs at the VRAM bandwidth limit (255–272 GB/s), about 20% |
| NVMe / one-time loading | Full, L = 32 | 3.5% saved; decoding is more than 13x faster than the 12.5 GB/s disk. On-demand reads of single tensors have the same tail latency problem (at L = 8 it pays off only when S > about 30 MB) |

Tensors that save less than 0.5% (`kMinGain`) are stored as-is. Example: IQ1_M under budget 0.03 encodes no class at all, and the state in the block headers actually makes it larger (1.0023).

## Measurements

### Compression ratio (whole file, encoded / raw; CPU and GPU decodes both checked byte by byte)

| Type | MB | Full L=16 | Full L=32 | Light 0.1 L=16 | Light 0.1 L=32 |
|---|---:|---:|---:|---:|---:|
| IQ1_M | 19.5 | 0.9737 | 0.9705 | 0.9958 | 0.9930 |
| IQ2_XXS | 98.7 | 0.9753 | 0.9727 | 0.9937 | 0.9912 |
| IQ2_XS | 221.3 | 0.9696 | 0.9671 | 0.9943 | 0.9920 |
| IQ2_S | 800.2 | 0.9627 | 0.9604 | 0.9951 | 0.9931 |
| IQ3_XXS | 2075.3 | 0.9734 | 0.9716 | 0.9903 | 0.9879 |
| IQ3_S | 3642.8 | 0.9723 | 0.9707 | 0.9897 | 0.9882 |
| IQ4_XS | 3022.0 | 0.9673 | 0.9662 | 0.9898 | 0.9883 |
| Q2_K | 240.8 | 0.9416 | 0.9392 | 0.9872 | 0.9850 |
| Q4_K | 1582.2 | 0.9510 | 0.9499 | 0.9809 | 0.9795 |
| Q8_0 | 451.2 | 0.9467 | 0.9420 | 0.9875 | 0.9820 |
| **Total** | 12154 | **0.9662** | **0.9646** | **0.9890** | **0.9872** |

Larger L is better, because each block has a fixed 32 lanes × 4 32-bit states; the states can carry 3 bytes of payload along the way (see `ggz.h`), and the remaining overhead is amortized over the block.
The 6 tensors of layer 1 are 0.9738 / 0.9944 at L = 8 and 0.9681 / 0.9882 at L = 32.

### GPU decode throughput (5–8 tensors of the same type in one launch, L = 16, 0.25 s warm-up first, raw-equivalent GB/s)

| Type | Full | Light 0.1 |
|---|---:|---:|
| IQ2_XS | 170 | 260 |
| IQ2_S | 232 | 271 |
| IQ3_XXS | 208 | 267 |
| IQ3_S | 217 | 268 |
| IQ4_XS | 173 | 269 |
| Q2_K | 167 | 255 |
| Q4_K | 168 | 273 |
| Q8_0 | 269 | 271 |

The tensors of IQ1_M (19.5 MB) and IQ2_XXS (98.7 MB) are small enough to land in the 64 MB Infinity Cache, so their numbers are inflated and not listed. The whole of layer 1
(6 tensors, 5 types) at L = 8: full 167 GB/s, light 263 GB/s; at L = 32 it is 137 / 235 (fewer blocks, so the last round does not fill the GPU).

CPU reference decoder (scalar, not optimized): full 0.29 GB/s/thread, 2.7 GB/s on 14 threads, slower than NVMe; used only for checks.

## Why it saves only this much (entropy analysis, conclusions of `ggan.py`)

`python3 ggan.py M.gguf [max_rows] [types]` splits blocks into fields by type and computes the conditional entropy of each field under various contexts.

- Sign bits are exactly 1 bit; grid indices are close to uniformly distributed; only the sub-block scale bytes and the high byte of the fp16 `d` have clear redundancy.
- The only useful context is the scales / high bits in the same block (for example, IQ3_S indices look at their bit of qh, IQ2_S at 2 bits of qh, IQ1_M at 3 bits of qh).
  Context across blocks, across columns or from the previous row does not help.
- Achievable limit: about 96–97% for i-quants, about 94–95% for K-quants, matching the full plan measured above.

## Format and decoder notes

- Each ggml type splits the bytes within a block into several "classes" (indices, signs, scales, high / low bytes of `d`, ..., `spec()`). Each class is either copied as-is or coded as one
  rANS symbol per byte (10-bit probabilities, optional in-block context). `choose_plan()` sorts classes by bits saved per step and picks classes within the budget (coding steps per raw byte).
- One block = up to 32·L ggml blocks. On the GPU one wave decodes one block, and lane j handles the j-th ggml block of each group. Each lane has 4 interleaved rANS states.
- Raw bytes are stored interleaved by "rank": dword j of lane l = raw bytes 4j..4j+3 of that lane's block, so loads are coalesced; they are loaded into registers one group ahead, overlapping with the previous group's
  rANS steps.
- Pitfalls hit while tuning this kernel (all recorded in kforge `ops/weight-decode-rans.yaml`):
  - Without warm-up the GPU stays at 600 MHz, and throughput is less than half.
  - If a load's result is used only inside a conditional branch, waitcnt inserts `s_wait_loadcnt 0` before every load of the next group, and the 27 loads are fully serialized (3–5 µs more per group).
    The fix is to "use" the register once unconditionally before the branch (an empty `asm volatile`).
  - Loads through generic (flat) pointers are also counted on the LDS counter, so every LDS wait in the rANS chain also waits for the global prefetches. Use `address_space(1)`.
  - LDS supports unaligned `ds_store_b32` (the driver enables unaligned mode), but switching to it here was not faster.

## Tools

```
./build.sh                                     # build on the box (do not build under the GPU lock)
~/kforge/scripts/gpu.sh -t 600 build/ggz_test M.gguf --budget 0,0.1 --L 16 --gpu        # CPU + GPU check of every tensor
~/kforge/scripts/gpu.sh -t 300 build/ggz_test M.gguf --names blk.1. --budget 0,0.1 --bench 20 --lat   # single-tensor throughput + latency
~/kforge/scripts/gpu.sh -t 300 build/ggz_test M.gguf --types IQ3_S --max 8 --budget 0,0.1 --batch 20  # many tensors in one launch
EXTRA=-DGGZ_PROF ./build.sh                    # per-stage timing inside the kernel (A raw / B rANS / C+D write-out); --bench / --lat print it
```

## Extensions brought in by wz (2026-12-08, see `../wz/README.md`)

- New ggml types: `spec()` gained NVFP4 (4 UE4M3 scales + 32 code bytes), TQ1_0, TQ2_0, Q1_0 and Q2_0.
- Element formats: `spec_elem(width, ...)` classifies fp32 / fp16 / bf16 / fp8 / int8 and so on by byte channel; `spec_bytes_prev()` uses "the previous byte" as context for 1-byte codes /
  scales. The unit is 68 bytes (17 dwords, odd): on the GPU each lane's units are strided by bsz in LDS, and with 128 bytes = 32 dwords
  all 32 lanes fall on the same bank and throughput is only 70 GB/s (278 GB/s with 68 bytes).
- Probability precision can be 12 bits (`Models::pbits`; `choose_plan(..., pbits = 0)` picks automatically): for distributions like fp8 / int8, which use more than 200 symbols and have long tails,
  10-bit probabilities cost 2–5% more. A 12-bit table is 16 KB per model, so it is used only for tensors with ≤ 2 models (8 waves still fit). The kernel is templated on precision
  (`k_ggz<MQ, PB>`); the GGUF path stays at 10 bits with the same code: re-measured light plan IQ2_S / IQ3_S / IQ4_XS / Q4_K 268–273 GB/s, matching the table above.

## Not done

- Wiring into the engine: the loader calls `tier_plan()` by each tensor's tier, and the data path launches `decode()` after H2D (pipelined by block).
- The rANS chain of the full plan (stage B about 5 µs per group): 8 states, or choosing the state count per tensor, could be faster, but it is already enough for streaming, so this was not done.
- Using sub-block scales as context for the indices would save an estimated 0.4–0.5% more.
- Only one GGUF was tested (the box's disk is 96% full, so no others were downloaded).
