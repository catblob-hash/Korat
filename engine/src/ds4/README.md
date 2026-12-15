# DeepSeek-V4.1-Flash engine (`src/ds4`, `korat-ds4`)

Runs the official mixed-quantization weights (experts MXFP4, the rest FP8 E4M3 + 32×32 E8M0 block scales,
small tensors bf16 / fp32) on an RX 9070 XT (16 GB) + 32 GB RAM + one PCIe 5.0 NVMe. The numerics follow the official `inference/model.py` + `kernel.py`:

- Activations fed into FP8 / FP4 linear layers first go through `act_quant` (E4M3 fake quantization with one power-of-two scale per 32 values). Products of FP8 / FP4 weights × quantized activations are exact
  in fp32, and GEMV / GEMM accumulate in fp32 (only the summation order differs from the official per-32 promotion). The bf16 rounding points, the indexer's bf16 scores, the FP4 of the compressed KV (E4M3/16) and
  the FP4 of the index K (E8M0/32) are all copied as-is. Attention's P is also rounded as in the official kernel: online softmax over the 64-slot blocks of the official index table (prompt = the layout of one prefill call; each later token = the layout of a decode
  call: the window is a ring buffer, ordered oldest first, with unfilled slots first), with fp32 P for the sum and bf16 P for PV. `arch/ds4.hip` is built without fast-math (IEEE division: ties in FP4 fake quantization must round to nearest even).
- mHC (4 residual streams, 20 Sinkhorn iterations), CSA compressed sparse attention (window 128 + compressed KV top-512, KV / index shared from source layers, layer-20 candidate blocks),
  Engram (layers 1 / 14, n-gram hashes computed on the CPU, table rows read from NVMe), 384 experts with top-6 sqrt-softplus routing + shared expert, bf16 output head.
- Not done: the vision tower, DSpark speculative decoding (the weights exist; the reference implementation also has only the forward pass).

## Expert data path (`runtime/datapath/moe/cache.{h,cpp}`)

Scheduling (caching, reading, promotion, decoding, prefetch) is in datapath's `ExpertCache`. `experts.{h,cpp}` only computes: arranging (token, expert) pairs, FP4 GEMV / MXF4 GEMM, SwiGLU, merging by expert number, plus the callback that reads experts from checkpoint shards for layers that have no store.

One expert is 18.8 MB (MXFP4); 40 layers × 384 = 289 GB, which only fits on NVMe. Three tiers:

| Tier | Contents | Capacity (this machine's default) |
|---|---|---|
| VRAM slots | Raw MXFP4 (slot layout `[w1|w3 codes][w2 codes][w1|w3 scales][w2 scales]`), computed directly by FP4 GEMV / MXF4 GEMM | Remaining VRAM, ~190 |
| Pinned RAM slots | mx4v2 compressed blocks (88%, value-lossless: -0 → +0; format v2: rows cut into segments of ≤1024 columns, single-expert decode 0.15 ms) | `MemAvailable − max(8 GB, total/4) − 2 GB`, ~16 GB ≈ 950 |
| NVMe | `<store>/L<l>.mx4v2` (one block per expert, 4 KiB aligned) | All |

- Reads: 64 IO threads; each expert is split into 512 KB O_DIRECT reads (NVMe needs ~32 MB in flight to reach 12.9 GB/s; 4.5% faster than 2 MB × 16). For missing experts in a decode step, each block goes
  H2D into the VRAM staging area on the copy stream as soon as it is read, so after the reads finish only the last block's copy + one batched GPU decode remain (`mx4v2_decode_raw`; one layer's misses are combined into one launch).
- Order: compute VRAM hits first, then promote the batch already in RAM (one decode), then handle NVMe misses in arrival order. Each token's expert outputs are merged in expert-number order
  (independent of cache state, so results are deterministic).
- Replacement: LRFU (decay λ = 0.97 / token, scores kept across evictions). The RAM tier is "shadow-first": RAM copies of experts that are also in VRAM are evicted first, but not the few that are about to
  be pushed out of VRAM (those scoring below the 8th-lowest score in VRAM).
- Pipeline within a layer: misses are read in 2 MB blocks and copied into the VRAM staging area as they arrive; experts that arrive first are decoded and computed first while later ones are still being read. Only the head (routing sync + NVMe latency of the first
  block) and the tail (copy of the last block + decode + compute of the last expert) are exposed. In the tail, single-expert decode used to take 0.38 ms (a serial chain of one whole row, 5280 steps, per
  lane); with format v2's column segments it takes 0.15 ms.
- Decode step compute: the hit experts (and each batch of arriving misses) are computed in one launch (`gemv_batch` + `swiglu_quant_segs`, bit-identical to per-expert results);
  the shared expert is computed on the GPU while the host waits for the routing result (one pinned D2H). With all hits, 1.31 → 1.10 ms per layer.
- Idle-window prefetch: after this layer's misses are read, read the 1 expert that ranks highest by the next layer's router applied to this layer's ffn input and that is in no tier (top-1 prediction accuracy
  0.78–0.98).
- Layer-by-layer prefill for long prompts: the whole prompt goes through one layer at a time (attention in `--chunk` chunks, MoE once over all tokens), so each expert is read at most once per layer;
  when T ≥ 256 and RAM can hold two layers, the whole layer is read ahead.

`KORAT_DS4_TIMELINE=1` records, for each decode layer with NVMe reads: routing done → first block read → last block read → GPU done (synchronizes at the end of each layer; for measurement only).
First 3 layers, a miss scenario with the cache scaled to a 40-layer budget (2.4 new reads per layer on average, 39 MB): all read requests are issued within 0.1 ms, the last block is read at 3.6 ms (at the 12.9 GB/s
peak it would be 3.05 ms: a burst from idle NVMe only reaches ~11 GB/s), and then the GPU finishes in 0.22 ms.

Environment variables: `KORAT_DS4_PART_KB`, `KORAT_DS4_IO_THREADS`, `KORAT_DS4_POLICY=lru|lrfu`, `KORAT_DS4_LRFU=λ`, `KORAT_DS4_SHADOW=0|1`, `KORAT_DS4_PREFETCH=N` (number of idle-window prefetches, 0 off),
`KORAT_PROFILE=1` (per-section timing, synchronizes; `=2` uses events, no sync), `KORAT_DS4_SUBDUMP=dir` (sub-layer inputs and outputs), `DS4_CAND_BLOCKS` / `DS4_INDEX_TOPK` (testing: shrink the number of candidate blocks / the index top-k; keep candidate blocks × 8 ≥ top-k, otherwise the official top-k has to pick among -inf
scores in torch's undefined tie order).

## GPU operators (`arch/ds4.hip`, `arch/ds4_dec.hip`)

GPU only (`KORAT_DS4_FIXED_EXPERTS=1`: every token goes to experts 0..5, experts resident in VRAM; `KORAT_PROFILE=2` per section):

| | Before | Now |
|---|---|---|
| decode (p2, 64 tokens) | 39.4 ms/token | 31.6 ms/token (experts 8.4 + the rest 23.0; the floor for reading the dense weights + bf16 head at ~480 GB/s is ~18 ms) |
| 4k prefill | 5.85 s (cold 6.6 s) | 2.07 s |

With real routing, this machine (32 GB RAM) is NVMe-bound at both ends: decode 5.14 → 5.31 tok/s; 4k prefill 21.5 s / 21.8 s (almost every expert of every layer is touched,
255 GB read, ~11.7 GB/s). The GPU time saved turned into IO waits; it will only show once RAM is larger and misses are fewer.

decode (one token, squeezing latency): fused launches in `ds4_dec.hip`; the rounding points are the same as with the separate kernels, and results are bit-identical to the old path (`KORAT_DS4_DEC=old` takes the old path for comparison).

- A single launch by itself takes ~4 µs of GPU time, so one layer went from ~40 kernels to ~12. A grouped M=1 GEMV handles up to 8 matrices at once: the activations' `act_quant`
  is done on the fly as each workgroup loads LDS; outputs can fold SwiGLU / RoPE directly; the last workgroup to finish does the epilogue (q / kv rmsnorm + rope +
  quantize and write to the ring, routing top-k, `act_quant` of the SwiGLU output). Rows per wave, blocks in flight and non-temporal loads are chosen by `ds4_gemv_plan` in `runtime/sched/ds4.h`; none of them changes results.
- hc is one kernel per step (~40 → ~17 µs); the Sinkhorn finish goes into one extra workgroup alongside the next group of GEMVs, off the critical path.
  `KORAT_DS4_HC_SLICES`: 20 = bit-identical; 40 / 80 change the summation order and are not faster.
- Single-query attention in two launches (all scores / softmax + PV), 68 → 27 µs per layer.
- What remains: attn.out, qb, the shared expert and the head are already at 450–600 GB/s of weight bandwidth; the non-bandwidth parts per token are about hc 1.6, routing 1.3, attention kernel 1.0,
  index 0.85, engram 1.4 ms.

Prefill (pure throughput):

- Attention `k_sparse_attn_mma` (per block 2 head tiles × 4 dim slices, 8 waves) computes S^T = K·Q^T and O^T = V^T·P^T with WMMA. The C layout of P^T
  is directly the B operand; V^T is loaded straight into the A operand from the gathered key rows with gfx12's `global_load_tr_b128`. The 64-slot softmax blocking and all rounding points are unchanged;
  only the fp32 summation order of the dot products and row sums changed: about 0.25% of outputs differ by 1 ulp, and the rms error against fp64 is the same. `KORAT_DS4_ATTN=scalar` goes back to the per-lane
  fp32 chain (`k_sparse_attn`). In 4k prefill the attention kernel went ~3 s → 0.24 s.
- FP8 linear layers go directly through `DT::FP8B` of `kern::gemm` (E4M3 + one E8M0 per 32×32, expanded to bf16 when loaded into LDS). Bit-identical to a GEMM on a dequantized bf16 copy,
  with half the weight reads and no more 512 MB dequantization cache. `KORAT_DS4_DQ=1` goes back to the dequantization path (when the cache is full it reuses a buffer of the same size instead of calling `hipFree`:
  that waits for the whole queue to drain).
- The 8 groups of wo_a are combined into one `kern::gemm_grouped` (problem descriptors generated on the device: `grouped_probs`), bit-identical.
- A small GEMM runs once at construction: the first call to `kern::gemm` lazily loads the code object, ~246 ms.
- `--chunk` defaults to 512 (was 256), so attention chunks and the M of the other GEMMs are larger; 1024 is only 3% faster again. Results do not depend on chunk (256 / 512 / 1024 bit-identical).
- The output head takes at most 128 rows at a time (`kHeadRows`), cut into a few segments of roughly equal length.
- 4k prefill by section (ms): moe.experts 735, attn.out 366, attn.core 243, hc 166, moe.shared 153, attn.qb 118, attn.index 93,
  attn.qrope 50, attn.qa 41, attn.qkv 38, engram 24.

An old bug that was fixed (it only affected layer-by-layer prefill with prompts longer than one chunk): for each chunk, the index source layer wrote only `min(512, compressed rows at that point)` top-k indices,
but the later layers that reuse it read as many as the last chunk had, so they read stale indices left over from the previous round (possibly pointing to compressed rows not yet produced). Now `k_topk` fills the whole row
with -1, and the whole block is memset when there is no compressed KV. The output for such prompts changed as a result; after the fix, chunk 256 / 512 / 1024 and the per-token path give bit-identical logits.

## Store

```bash
~/llm/store/ds41mx/convert.sh          # wait until the shards are downloaded and verified, then encode L<l>.mx4v2 layer by layer (~20 s/layer, full CPU verification)
tools/ref/ds4_rawstore.py <dir> <l>...  # uncompressed contiguous expert store experts_L<l>.raw (comparison / fallback)
```

## Commands

```bash
korat-ds4 [options] <hf_dir> <shard_dir> logits <ids.json> <split> <out_dir>   # prefill the first split tokens, decode the rest one by one (teacher forcing)
korat-ds4 [options] <hf_dir> <shard_dir> gen <ids.json> <n> [--temp T --top-p P --seed S]
korat-ds4 bench-gemv | bench-gemm | bench-path <L.mx4v2> [batch...]
```

Options: `--store DIR`, `--ctx N`, `--chunk N`, `--max-prefill N`, `--expert-vram-gb G`, `--expert-ram-gb G`, `--layers N`,
`--first-layer F --input <prefix>` (run only layers F.., with the input residual streams / pre-mix taken from files), `--no-engram`, `--engram-json F`, `--dump DIR`, `--trace F`.
`KORAT_DS4_LM_PREFILL=1` makes `logits` use layer-by-layer prefill too. `KORAT_DS4_REPEAT=N`: `gen` first runs N untimed prefills (reset each time),
then one timed run (the experts are already in cache, so only the GPU is measured). `KORAT_DS4_FIXED_EXPERTS=1`: every token is routed to experts 0..k-1 (for timing only).

## Verification and analysis tools (`tools/ref/`)

- `ds4_ref.py`: a torch port of the official model.py (tilelang kernels replaced with torch), streaming layer by layer from the original shards; `--trace`, `--dump-layers`,
  `--first-layer/--input`, `DS4_PERTURB=1` (another valid fp32 summation order = the noise floor), `export-engram` (hash table for the engine).
- `ds4_cmp.py`, `ds4_prompt.py` (official encoding.py), `ds4_chat.py` (one chat turn), `ds4_trace.py` / `ds4_sim.py` / `ds4_report.py`
  (routing locality, cache policies, tier simulation, a per-token time model from measured constants), `ds4_trace_conv.py` (engine `--trace` → route.npy).
