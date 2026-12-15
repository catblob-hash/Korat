# mx4v2: value-lossless codec + GPU decoder for DeepSeek-V4.1-Flash MXFP4 routed experts

A routed expert stores w1, w3 `[2304][5120]` and w2 `[5120][2304]` as MXFP4: E2M1 codes (2 per byte, low nibble = even
column) plus one E8M0 scale per 32 columns. That is 18,800,640 bytes per expert, 7.219 GB per layer (384 experts).
mx4v2 stores this in about 88% of the space and decodes it on the GPU (RX 9070 XT, gfx1201) at 170–200 GB/s
raw-equivalent; one expert alone decodes in 0.15 ms (format version 2, column segments). The GPU can write the exact codes and scales into the engine's slot layout, or run a fused GEMV that
never writes the expert out. Everything is reproduced exactly except -0 (code 8), which comes back as +0.

## Format (full spec: header comment of `mx4v2.h`)
- **Chunk** = 32 rows × one column segment of one matrix (version 2: w1 / w3 rows in 5 segments of 1024 columns, w2
  rows in 3 of 768; a segment starts like a row). GPU lane *l* decodes row *l*. Each lane has its own 32-bit rANS
  state (16-bit renormalisation). The 32 lanes share one word stream, consumed in lane order (ballot + mbcnt).
- **Per 32-element block:** one *side symbol* = (scale − min scale) × 2 + (block max == 7), with 12-bit probabilities
  and 9 contexts (previous scale), then 32 *magnitudes* (3 bits each). Magnitudes use 8-bit probabilities (`--pb 8`)
  and 8 contexts (scale bucket × max). *Signs* are one raw bit per nonzero magnitude, in per-lane bit streams.
- **Models:** one per (layer, matrix kind). A matrix that doesn't fit the model (block max outside {6, 7} or scale
  range > 8) is stored raw. This never happens in layers 3, 20 or 37, but the path is tested.
- **File:** `FileHdr | ModelV2[] | ExpertDir[] | expert blobs`. Each blob is 4 KiB aligned and self-contained
  (`ExpertHdr`, chunk offset table, chunks; matrices in w1, w3, w2 order), so one O_DIRECT read loads one expert.

## Files
| file | what |
|---|---|
| `mx4v2.h` | format structs + spec, CPU reference tables (used by the encoder) |
| `mx4v2enc.cpp` | encoder: trains the per-kind models on the layer, encodes, then decodes every chunk again on the CPU with the GPU algorithm and compares |
| `mx4v2_gpu.h`, `mx4v2_gpu.hip` | **engine API** (data path layer): depends only on HIP + `mx4v2.h`. Compiles cleanly with `hipcc -x hip --offload-arch=gfx1201 -O3` (no fast-math; `-Wall -Wextra` clean) |
| `mx4v2_dec.inc` | the decoder kernel template and its launcher, shared by `mx4v2_gpu.hip` (decode modes) and `../../../arch/mx4v2_gemv.hip` (the fused decode + GEMV, which lives in the arch layer because it is operator fusion) |
| `mx4v2_test.hip` | verification + benchmarks of the API against a source shard |
| `build.sh` | builds `build/mx4v2enc`, `build/mx4v2_test` (`mx4v2_gpu.o` and `arch/mx4v2_gemv.o` are compiled separately, the way the engine builds them) |
| `work/` | `l03_p8.mx4v2` (layer 3), `rawtest.mx4v2` (8 experts, 13 matrices forced raw), logs: `enc_*.log`, `verify_*.txt`, `bench_*.txt`, `old/bench_old_l03.txt` |
| `scratch/old/mx4v2dec.hip` | earlier prototype decoder (8-byte tables). Superseded; it no longer builds against `mx4v2.h` |

## Commands
```sh
./build.sh                                                     # no GPU; never under the lock
~/llm/venv/bin/python -I ~/ds41/tools/mkidx.py SHARD SHARD.idx # text index of the shard's expert tensors
choom -n 1000 -- build/mx4v2enc SHARD SHARD.idx work/lNN_p8.mx4v2 --layer NN --threads 10   # --pb 8 is the default
G="$HOME/kforge/scripts/gpu.sh -t 300"
$G build/mx4v2_test FILE SHARD SHARD.idx --verify raw,bf16
$G build/mx4v2_test FILE SHARD SHARD.idx --verify gemv --m 8 --gemv-sub 1:384,4:64   # M rows; extra runs as M:experts
$G build/mx4v2_test FILE SHARD SHARD.idx --bench raw,gemv --m 8                       # benches M=1 and M=--m
$G build/mx4v2_test FILE SHARD SHARD.idx --experts 16 --mix OTHER1.mx4v2,OTHER2.mx4v2 # mixed-layer launches
```
Layer → shard: layer 3 = `model-00006`, layer 20 = `model-00023`, layer 37 = `model-00040`. The indexes are in
`~/ds41/work/s000NN.idx`. The encoder runs at 458 MB/s raw on 10 threads (about 16 s per layer), including the full
CPU decode check.

## Engine API (`mx4v2_gpu.h`)
```c++
struct Mx4v2Job     { const void* blob; void* slot; };                       // device array
struct Mx4v2GemvJob { const void* blob; const uint16_t* x; void* y; uint32_t rows, ldx, ldy, pad; };
struct Mx4v2Head    { mx4v2::FileHdr fh; std::vector<mx4v2::ModelV2> models; std::vector<mx4v2::ExpertDir> dir; };
struct Mx4v2Models;                                                           // device tables, all loaded layers

bool       mx4v2_read_head(int fd, Mx4v2Head*, std::string* err);           // aligned preads, O_DIRECT fd ok
bool       mx4v2_parse_head(const void* buf, size_t len, Mx4v2Head*, std::string* err);
bool       mx4v2_check_blob(const void* host_blob, size_t bytes, std::string* err);   // optional
hipError_t mx4v2_models_add(Mx4v2Models&, const Mx4v2Head&);                 // once per file (layer)
uint32_t   mx4v2_get_error(const Mx4v2Models&);  void mx4v2_clear_error(const Mx4v2Models&);
hipError_t mx4v2_decode_raw (const Mx4v2Job* jobs, int n, const Mx4v2Models&, hipStream_t);
hipError_t mx4v2_decode_bf16(const Mx4v2Job* jobs, int n, const Mx4v2Models&, hipStream_t);  // test / debug
hipError_t mx4v2_gemv(const Mx4v2GemvJob* jobs, int n, int part /*MX4V2_W13 | MX4V2_W2*/, int M /*1..8*/,
                      const Mx4v2Models&, hipStream_t, uint32_t flags = 0 /*MX4V2_OUT_F32*/);
```
- **Slot layout** (`decode_raw`, 18,800,640 bytes): `[0, 11796480)` w1 codes `[2304][2560]`, then w3 codes. Together
  that is one `[4608][5120]` FP4 matrix. Next `[11796480, +5898240)` w2 codes `[5120][1152]`, then w1 scales
  `[2304][160]` and w3 scales (737,280 bytes), then w2 scales `[5120][72]` (368,640 bytes). Codes are as in
  safetensors; scales are raw E8M0 bytes. The offsets are the `MX4V2_SLOT_*` constants.
- **GEMV:** `y[r][n] = Σ_k W[n][k] · x[r][k]` for `r < job.rows`. `MX4V2_W13` has K = 5120 and N = 4608 (rows below
  2304 come from w1, the rest from w3). `MX4V2_W2` has K = 2304 and N = 5120. Within each 32-column block, `fmaf`
  accumulates `e2m1 · x` in column order in fp32. Then `y = fmaf(block_sum, 2^(s−127), y)` over the blocks in order.
  The result is stored as bf16 (RNE) or as fp32. x is bf16 `[rows][K]`, 16-byte aligned, `ldx % 8 == 0`. y is
  strided by `ldy` elements. Rows ≥ `job.rows` and columns ≥ N are never written. Launch M is rounded up to
  1/2/4/8 internally, and `rows` may differ per job.
- **Blob buffers:** pass device pointers to the blobs exactly as read from the file. Every buffer region must have
  `MX4V2_BLOB_SLACK` (4 KiB) of readable memory after the last blob, because the decoder reads up to 1.5 KiB past
  the end of a chunk.
- **Job arrays live in device memory.** A launch may mix experts of any loaded layers. Tables reload per workgroup
  when the layer changes. A blob with a bad magic, shape or unloaded layer is skipped and sets a bit in the error
  word (1 = magic, 2 = shape, 4 = layer).
- **Concurrency:** launches may run on any streams at once. Each takes a scheduling counter from a pool of 1024 that
  reset themselves when the kernel ends. Don't run `mx4v2_models_add` while launches that use the same models are in
  flight.

## Version 2: column segments (2026-12-07)
Version 1 coded whole rows, so a lane's dependent chain was 5280 steps for w1 / w3 (2376 for w2), and one expert took
0.38 ms to decode however idle the GPU was. In the engine that is the tail of every layer with a miss: the last
expert to arrive decodes alone. Version 2 cuts rows into segments of at most 1024 columns (multiples of 256 for the
8-block RAW staging), so the longest chain is 1056 steps and a lone expert has 1200 chunks instead of 304.

| layer 1, `korat-ds4 bench-path` (decode only) | v1 | v2 |
|---|---|---|
| file / raw | 87.11% | 88.27% (+1.3% bytes: 4× the chunk headers) |
| 1 expert per launch | 0.381 ms | **0.151 ms** |
| 2 / 4 / 12 experts per launch, per expert | 0.207 / 0.145 / 0.117 ms | 0.125 / 0.119 / 0.110 ms |

Verified on layer 1 (all 384 experts) and a forced-raw file: RAW byte-identical, BF16 bit-exact, GEMV M = 1 / 4 / 8
bit-identical to the host fp32 emulation (GEMV tasks are row groups that decode their segments in column order, so the
fp32 summation order is the same as in version 1). Version 1 files are refused at load; re-encode them. The tables
below were measured with version 1.

## Verified, version 1 (full layers 3, 20, 37: all 384 experts each)
| layer | raw → file | ratio | bits/weight | per-expert ratio min / median / max |
|---|---|---|---|---|
| 3  | 7.2194 → 6.2824 GB | **87.021%** | 3.6984 | 86.80 / 86.99 / 87.91% |
| 20 | 7.2194 → 6.2922 GB | **87.156%** | 3.7041 | 86.75 / 87.10 / 88.85% |
| 37 | 7.2194 → 6.2928 GB | **87.165%** | 3.7045 | 86.84 / 87.10 / 89.89% |

For layer 3 the bits/weight split as: side info 0.043, magnitudes 2.755 (the model is within 0.0001 of the empirical
entropy), signs 0.883, and headers, rANS flush and padding 0.017. The old v1 value-lossless codec reached 86.11%
(layer 3) and 86.28% (layer 37), so v2 gives up 0.9 points of ratio for 4.7× decode speed.

- **RAW:** for each layer, 7,219,445,760 bytes (codes + scales) are byte-identical to the shard, with −0 → +0. Device
  error word 0.
- **BF16:** for each layer, all 13,589,544,960 weights are bit-equal to the host's exact `e2m1 · 2^(s−127)`. Scales
  are 118–126, so every value is bf16-exact.
- **GEMV:** run with M = 8 and M = 1 on all 384 experts of every layer, plus M = 2–7 on subsets of layer 3 (M = 4 also
  on 20 and 37). That is 26.1 M + 3.7 M outputs per layer, with job rows varying between M and M−2.
  - The fp32 output is **bit-identical** to a host fp32 emulation of the documented operation order (0 mismatches).
  - Against an fp64 host reference, the largest |err| / Σ|terms| is 1.96e-7, about 3.3 × 2^-24, i.e. fp32 rounding
    level. The largest relative error on outputs with condition number ≤ 128 is 6.3e-6.
  - The bf16 output equals RNE(fp32 output) everywhere. It differs from RNE(fp64) by one ulp on about 5.4e-5 of the
    outputs; these are values that sit within fp32 rounding of a bf16 rounding midpoint.
  - Padding columns and unused rows are never written.
  - Relative error over *all* outputs is not bounded, because some outputs cancel to near 0.
- **Uncoded-matrix path** (`rawtest.mx4v2`, 13 forced-raw matrices): RAW, BF16 and GEMV (M = 1/4/8) all pass.
- **Mixed layers:** with 16 experts each from layers 3, 20 and 37 interleaved in one launch, RAW and GEMV results are
  identical to one launch per layer. An expert whose layer is not loaded sets error 4 and leaves the other jobs
  intact.

## Throughput (layer 3; layers 20 and 37 within 0.3%)
Raw-equivalent counts 18.8 MB per decoded expert (for GEMV, both parts). Inputs rotate over the whole 6.3 GB layer, so
they are not cache resident, and outputs rotate over 32 slots (600 MB). Every row has warm-up launches first.
Back-to-back time is shown; isolated-launch medians are within 3% (see `work/bench_*.txt`). "GPU fraction" = 52 / raw-eq GB/s: the share of
the GPU the decoder needs to supply 52 GB/s raw-equivalent.

| mode | (a) whole layer, 1 launch | (b) decode step: 6 experts / launch | (c) 1 expert / launch |
|---|---|---|---|
| RAW (slot layout) | 36.6 ms · 171.7 GB/s comp · **197.3 GB/s raw-eq** · **26.3%** | 689 µs · 142.4 · **163.7** · **31.8%** | 360 µs · 45.5 · 52.3 · 99.5% |
| GEMV M=1 (w1+w3 then w2) | 30.3 ms · 207.6 · **238.6** · **21.8%** | 717 µs · 137.0 · **157.4** · **33.0%** | 559 µs · 29.3 · 33.7 · 154.5% |
| GEMV M=4 | 44.3 ms · 141.7 · 162.8 · 31.9% | 871 µs · 112.7 · 129.5 · 40.2% | 643 µs · 25.4 · 29.2 · 177.8% |
| GEMV M=8 | 60.0 ms · 104.7 · 120.4 · 43.2% | 1170 µs · 83.9 · 96.4 · 54.0% | 795 µs · 20.6 · 23.6 · 220% |
| old v1 decoder (`~/ds41/tools/mx4dec.hip`, value mode, same layer 3) | 170.3 ms · 36.5 · **42.4** · 122.6% | – | – |

The decoder draws the full 304 W board power cap and runs at about 2.81 GHz while doing so.

## What limits it
- **VALU issue.** A RAW symbol step costs about 17 VALU ops: 13 in the dependent rANS chain (table address, freq/offset
  extract, mad24, ballot compare, mbcnt, ring address, merge, cndmask) plus 4 to assemble the nibble and sign, as well
  as 3 SALU ops and 2 LDS loads. At 12 waves/SIMD it runs at about 30 cycles per wave-step per SIMD. Injection tests
  point to the VALU: 4 extra multiply-add chains per step (8–12 VALU ops) made the whole-layer decode 30% slower, and
  8 chains made it 58% slower, while 4 `s_nop` per step changed nothing. Trimming 2 VALU ops per step was within
  noise, so a second limit (LDS throughput or latency) is close behind. The ring pointer stays scalar on purpose,
  because SALU work runs in parallel with the VALU; a variant that kept it in a VGPR (`v_bcnt`) was no faster.
- **Occupancy (VGPRs and LDS).** Workgroups are 16 waves. With all three tables resident (25 KB) plus 16 × 1 KB word
  rings, a workgroup uses 42,960 B of LDS, so 3 fit per WGP (128 KiB; measured: 43,008 B fits 3 per WGP, 43,024 B
  only 2). Combined with
  112 VGPRs that gives 12 waves/SIMD. Going from 8 to 12 waves/SIMD gained only 3.7%, so latency is hidden. GEMV
  M ≥ 4 is capped at 192 VGPRs (2 workgroups per WGP); M = 8 still spills about 23 VGPRs and adds 8 FMAs per symbol.
- **LDS latency in the chain.** Each step makes 2 dependent LDS round trips: the table lookup, with random-address
  bank conflicts, and the ring word. A single wave therefore needs about 190 cycles per step. This sets the
  1-expert floor: a w1/w3 chunk is 160 blocks × 33 serial steps, about 360 µs, however idle the GPU is.
- **Granularity / tail.** A decode step of 6 experts has 864 long chunks (160 blocks) and 960 short ones (72 blocks)
  for 1,536 wave slots. Long chunks are scheduled first, but the step still takes 689 µs, against the 572 µs that
  whole-layer throughput would give.

## Caveats
- Only gfx1201 (RX 9070 XT, ROCm 7.1) was tested. The 3-workgroups-per-WGP sizing assumes 128 KiB of LDS per WGP; set
  `MX4V2_WGS` to override.
- Files must be encoded with `--pb 8` (the default; it is checked at load).
- BF16 mode needs every scale to be 2–252. All data seen so far is 118–126.
- GEMV products `e2m1 · x` are exact in fp32 for any bf16 x. Summation order is fixed, so results are deterministic
  and independent of launch shape.
- For M ≥ 4, `decode_raw` into the slot followed by the engine's own FP4 GEMM may beat the fused GEMV. M = 8 fused runs
  at 120 GB/s raw-eq.
- Batch a whole decode step's experts into one launch where possible (version 1: 1 expert per launch was 52 GB/s
  raw-eq using the whole GPU; version 2's column segments cut the 1-expert latency 2.5×).
- The GPU fractions assume the decoder runs alone. Alongside inference it competes for VALU issue and the power cap.
