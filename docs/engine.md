# Engine

## Engine layers (`engine/src`)

The inference engine (C++ / HIP) has three layers. Above them are the models, the pipelines and the LLM / DeepSeek engines (`models/`, `pipeline/`, `llm/`, `ds4/`):

| Layer | Folder | Responsible for |
| --- | --- | --- |
| device | `engine/src/device/` | The keys for per-GPU branching: the card as HIP reports it (gfx, WGP count, L2, VRAM) and the judgements derived from it (`rdna4`, `tuned_here`, `lds_per_wgp`). It does not store card parameter tables or measured numbers (those are in kforge hwdb) |
| arch | `engine/src/arch/` | Per-block kernels and assembly tricks (generic RDNA4): WMMA GEMM, attention, convolution, fused dequant / epilogues, per-model kernels, mx4v2 decode + GEMV fusion. It only provides variants. Launch functions that have several variants take plan parameters; they do not choose by themselves |
| runtime | `engine/src/runtime/` | Op scheduling and the data path. `sched/` holds the launch plans (which variant, how to split, which path by row count; one file per block family; measured on the 9070 XT, derived by rules for other cards). `ops.h` and others are the entry points that models call (get a plan first, then call arch). `runtime.{h,cpp}` handles GPU selection, streams and the VRAM allocator. `datapath/` moves data NVMe → RAM → VRAM (pinned memory, `Uploader`, IO threads), and handles MoE expert placement and caching (`moe/tiers`, `moe/cache`) and the lossless codecs (x16, mx4v2) |

Dependencies only point down: arch → device; runtime → arch, device; models and engines → runtime. MoE models (`llm/moe.cpp`, `ds4/experts.cpp`) only compute: routing, GEMV / GEMM, CPU expert kernels, combining. Which kernel an expert uses is decided by `runtime/sched` from the row count. Where the expert bytes come from, and how they reach VRAM, is decided by the schedulers in `runtime/datapath`. Plans come in two kinds. Choices between bit-identical variants may branch per card. Choices that change rounding (decode attention split count, DiT attention key tile, kernel choice by row count) look only at shapes and are the same on every card, so the same model computes the same numbers on different RDNA4 cards. Rounding constants inside a single kernel (decode GEMV split-K, the attention kernel's key blocking) are fixed in arch. See each folder's README for details ([device](../engine/src/device/README.md), [arch](../engine/src/arch/README.md), [runtime](../engine/src/runtime/README.md), [runtime/datapath](../engine/src/runtime/datapath/README.md)).

At build time these layers are split into two halves (see "Trunk and device modules" in [Backend home](backend-home.md)). device, arch, `runtime/sched` and the GPU decode kernels of the codecs are compiled into the device module `libkorat-gpu.so`, one build per GPU class. The rest of `runtime` (GPU selection, streams, VRAM allocator, `datapath/`), the models, the pipelines and the engine program are the trunk. The trunk is compiled as host code only, one build per OS.

## Korat's kernels vs ROCm libraries

Measured on the 9070 XT (DiT shapes, M=4096, random data, best value after warm-up):

| Op | This engine | PyTorch (hipBLASLt default heuristics) |
| --- | --- | --- |
| bf16 GEMM | 135–140 TFLOPS | 100–114 |
| fp16 GEMM | 132–136 TFLOPS | 128–133 |
| int8 GEMM (with per-row × per-column scaling, fused residual gating / SwiGLU) | 249–271 TOPS | `_int_mm` 209–231 (int32 output only) |
| fp8 GEMM | 245–260 TFLOPS | `_scaled_mm` 214–235 |
| W8A16 / W4A16 (weights widened to bf16 / fp16 while being moved into LDS) | 120–138 TFLOPS | — |
| W4A8 (int8 / fp8 activations) | 217–268 TOPS | — |
| W4A4 int4 GEMM | 480–563 TOPS | — |
| FlashAttention bf16 (block-causal mask, KV segments, V transposed per head) | 103 TFLOPS | — |
| FlashAttention int8 Q·K | 124 TFLOPS equivalent | — |
| Rotation + quantization | 538 GB/s (close to bandwidth) | — |

The previous version measured these best values with exhaustive hipBLASLt tuning: int8 251–273 TOPS, bf16 130–142 TFLOPS. This engine now matches them, while keeping fusions that hipBLASLt cannot do. The 9070 XT's default power limit is 304 W, and GEMMs at full load stay at the limit all the time (int8 about 2.47 GHz, int4 about 2.56 GHz, bf16 about 2.7 GHz). So no type reaches its nominal peak (peaks measured with register-only tests: bf16 about 165, fp16 about 190, int8 / fp8 about 395, int4 about 750 T(FL)OPS). Throughput also depends on the data: for the same shape, full-range random int8 is about 15–20% slower (it uses more power) than test data with only small positive numbers. The table above uses the latter.

Key points of the GEMM kernel:

- Buffer loads (out-of-range rows and the K tail read 0, with no branches).
- Barriers that wait only for LDS (inline `s_wait_dscnt` + `s_barrier`). An LDS-scoped workgroup fence on gfx12 still waits for all global loads, which leaves only half a round for prefetch.
- Global loads run 3 K slices ahead, with the first two slices in flight at once. LDS fragment reads run half a slice ahead (after the barrier, the second half of the previous slice is computed first).
- LDS rows have no padding and are XOR-swizzled by (row>>1)&3, so both fragment reads and writes are free of bank conflicts.
- The epilogue first reorders rows in LDS, then writes back, so each store instruction covers a whole 128–256-byte row segment (bf16 is staged directly; fp32 output and the residual read-modify-write are staged in half rows; GLU is staged per wave). Residual-gated outputs are 15–20% faster as a result.
- Large shapes use 128×256 tiles (the lowest L2 traffic and energy per multiply-add, which matters most under the power limit). 4-bit GLU uses 128×128.
- When activation rows are no more than about 8 KB (normal and GLU epilogues), the K loop uses a single LDS buffer (two barriers per slice) and limits VGPRs to 240. Then 6 waves stay resident per SIMD instead of 4, which hides each tile's initial load and epilogue. A single GEMM gets 1–4% faster. (Long-row bf16 gets slower, because more tiles are resident at once and the cache working set grows, so it is not enabled there. `KORAT_GEMM_SB=0/1` forces it off / on.)
- For weight widening, see [Speed of each combination](precision.md#speed-of-each-combination).

Attention stores V transposed per head (the prefix cache too), so tiles are copied into LDS as they are, instead of being transposed again for every query block. VAE convolutions use the same GEMM kernel (template parameter CV). X rows are output pixels, and the K axis is (tap, input channel). A 64-byte K slice does not cross taps. Each block computes its addresses from pixel coordinates and the tap; out-of-range (padding) reads give 0, and upsampling is fused into the loads. Tap / channel slices are stepped in load order, without division. WMMA operands and accumulation order are exactly the same as in the old direct convolution kernel, so outputs are bit-identical (`test_kernels convx`; `KORAT_CONV=old` uses the old kernel). 128-channel layers use 256×128 tiles, 1×1 and stride-2 layers use 128×128, and the rest use 128×256, all single-buffered.

1024×1024 edit with 1 reference image at 1024², int8 W8A8: about 0.475 s/step (previously 0.62 s), of which attention is 180 ms (previously 268 ms) and GEMMs about 248 ms. See the precision tables in [Precision](precision.md) for each mode. When only the seed changes, text encoding, reference image encoding and the prefix KV all hit the cache.

## Weight loading: NVMe → RAM → VRAM

Measured on this machine: NVMe O_DIRECT parallel reads burst at 13 GB/s and sustain 11–12 GB/s over a whole file. Pinned memory to VRAM (PCIe 5.0 x16, SDMA) runs at 55 GB/s, fully overlapped with compute. Before, single-threaded copying through mmap page faults reached only 2.7 GB/s on a cold read.

- **Reading files** (`Uploader` in `runtime/datapath/uploader.cpp`; the block size and parallelism are set there): 8 reader threads, 8 MB per read, each with double-buffered pinned staging. Pages already in the page cache are copied out with `preadv2(RWF_NOWAIT)`. The rest use O_DIRECT: the NVMe DMAs them directly into staging. The CPU does not touch the data, and the page cache is neither crowded nor polluted.
- **Read requests carry the target layout**: each tensor's final layout (row map + row pitch) is computed first from metadata, and SDMA 2D copies put the staging blocks straight into their final position. q/k/v concatenation, SwiGLU 16-row interleaving, H3 per-head qkv reordering and row-end padding no longer need temporary VRAM or GPU reordering (`load_linear_placed`). Formats that still need conversion (bf16 → int8 / int4 / fp8, grouped int decode) go through the GPU and are then gathered into place by rows.
- **The whole model is queued at once**: weight reads do not depend on each other. So when a DiT / text encoder / ViT VAE loads, all of the model's read requests are queued at once (`UploadBatch`). The loading thread only handles metadata and small tensors, and waits once at the end. Small tensors (scale, norm, bias, quantization metadata) are read into RAM in one parallel pass when they are first used, instead of faulting in one by one behind the 8 MB large requests.
- **Streamed blocks**: DiT blocks that do not fit in VRAM are read directly into a pinned host mirror (no longer first into VRAM and then copied back). Pinned memory uses transparent huge pages + `hipHostRegister` (allocation is about 4× faster and freeing about 40× faster than with `hipHostMalloc`). It is allocated in a background thread, overlapping the reads.
- **Text encoder**: when only encoding is needed, the DiT is already in VRAM, and the whole text encoder does not fit, the DiT is no longer unloaded (it would have to be reloaded for the next step). Instead, the text encoder streams through once, layer by layer, from the file: two layers in flight, with the next layer's read overlapping the current layer's compute. At NVMe speed this is about as fast as loading it whole. MiniMax H3's 32B text encoder always runs this way.

Whole-task time on a cold start (page cache dropped), with output byte-identical to before the change:

| Task | Before | Now |
| --- | --- | --- |
| Qwen-Image edit int8 (DiT 7.3 GB + TE 9.4 GB) | 22.9 s | 7.7 s |
| Qwen-Image bf16 (14 GB, some blocks streamed) | 42.3 s | 11.4 s |
| Qwen-Image bf16 converted to int8 at load time | 37.4 s | 8.9 s |
| MOSS-Image int8 | 17.4 s | 4.2 s |
| MOSS-Image bf16 | 23.3 s | 5.8 s |
| MiniMax H3-Image int8 (DiT 21 GB, 21/50 blocks streamed; TE 27 GB streamed) | 60.1 s | 8.1 s |
| MiniMax H3-Image official bf16 (66 GB, converted to int8 at load time) | 117.5 s | 13.8 s |
| MiniMax H3 video 832×480, 22 frames, 2 steps + audio (the 4.5 GB video VAE pushes out the DiT) | 69.9 s | 8.9 s |

H3's TE takes 2.5 s each time, which is basically the time this NVMe needs to read 24 GB of layer weights sequentially. The 21 GB DiT takes 2.5 s (a raw read of the whole file takes 1.8 s). Qwen-Image edit with changing prompts (same engine process) goes from 7.8 → 5.8 s per task: the text encoder streams in 0.74 s, and the DiT stays in VRAM without a reload.

`engine/tools/load_test <file>` reads every 2D tensor in a file with each placement (as is, row padding, row-group interleaving, per-head reordering, random permutation; VRAM / pinned memory) and compares the result row by row against the mapped file.

## Known limitations / next steps

- The built-in PE supports Qwen3-VL and Qwen3.5 (including the Gated DeltaNet hybrid architecture). A 27B-class PE (such as Qwen3.8 27B) does not fit in 16 GB of VRAM after conversion to int8, so it is not in the built-in list. Connect llama.cpp / vLLM through an OpenAI-compatible backend instead.
- MOSS-Image: int4 only comes as per-row-scaled files, with clearly lower quality (see [MOSS-Image](models.md#moss-image)). Group-scaled int4 would improve this clearly; it is not done yet. The Qwen3.5 vision tower is slightly less accurate than the bf16 reference in its last block, where activations in the tens of thousands appear.
- There is still room for performance. Attention's P·V is still bf16 (fp8 P·V would be noticeably faster, at a precision cost). Attention and GEMMs both sit at the 304 W power limit (attention at about 2.55 GHz, 64% of per-clock peak; bf16 GEMM at about 2.3 GHz, 86%), so raising IPC further mostly turns into lower clocks. VAE convolutions now run as implicit GEMM on the GEMM pipeline (80–127 TFLOPS, previously 31–34). Both GroupNorm passes run at bandwidth.
- LoRA on quantized weights (int8 / fp8 / int4) is a runtime low-rank branch: about 130 ms extra per step for Qwen-Image W8A8. MOSS-Image computes it inside the main GEMM: 25–40 ms extra per forward at 1024². On bf16 / fp16 weights in single-concurrency mode, LoRAs are merged into the weights, with no per-step cost. But after merging, changing LoRAs or their strength requires reloading the DiT (bf16: about 8–10 s) to restore the weights. In concurrent mode all LoRAs are runtime branches (unused ones are also in the low-rank tail, zeroed by the per-request strength; MOSS 8 steps is about 6% slower).
- int4 only has per-row scaling (that is how the downloaded checkpoints are). Group-scaled W4A16 would clearly improve int4 precision; it is not done yet.
- One image per request (different requests can be computed together in concurrent mode).
- In concurrent mode, text encoding handles one prompt at a time (streamed from the file when it does not fit). Combining several prompts into one text encoder forward, and splitting the TE and DiT across two GPUs, are not done yet. MiniMax H3 and the built-in PE run exclusively and do not take part in batching.
- The full `flux2-vae` in the ComfyUI folder (512-wide decoder) occasionally decodes slightly different images across repeated runs of the same task (the latents are byte-identical and only the decode differs, mostly for the first image after another GPU task; the old engine does the same; `flux2-vae_small` does not have this problem). Which op reads uninitialized VRAM has not been found yet.
- LoRA applies to q/k/v/out/MLP in the DiT blocks. LoRA keys for other layers are skipped and logged. bf16 / fp16 weights are merged when the LoRAs are set (`W + s·B·A` is computed in fp32 and rounded only once, as in ComfyUI; resident blocks are merged in VRAM, and streamed blocks are merged into the host memory copy). Quantized weights use the runtime low-rank branch, and the quantized weights are not changed. The environment variable `KORAT_LORA_MERGE=0` forces the runtime branch.
