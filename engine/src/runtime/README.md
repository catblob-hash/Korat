# runtime: operator scheduling and data path

This layer is where the inference engine learns from mainstream engines (vLLM, SGLang): which variant each kernel runs, how work is split, which path a range of shapes takes, and how bytes move between storage, RAM and VRAM. The kernels themselves (assembly tricks, operators fused per block) are in `arch/`; the keys for per-GPU branching are in `device/`.

Dependencies only point down: `device` ← `arch` ← `runtime` ← models / pipelines / engines (`models/`, `pipeline/`, `llm/`, `ds4/`).

| File | Contents |
| --- | --- |
| `runtime.{h,cpp}` | `Device` (id, name, gfx, VRAM, compute stream / copy stream), `device_init` (GPU selection), its own caching VRAM allocator (`DBuf`, `dalloc`, `scratch_*`, `device_trim`). The hipMallocAsync pool has produced nondeterministic wrong results on this machine, so it uses its own allocator |
| `sched/` | Launch plans (`korat::sched`), one file per block family, see below |
| `ops.h`, `llm_ops.h`, `ds4_ops.h` | Entry points that models call (`korat::rt`): the same parameters as the arch entry points, minus the plan; they first ask `sched` for the plan for this shape, then call arch with the plan. `ops.h`: linear layers, convolution, DiT / vision attention; `llm_ops.h`: paged attention, Gated DeltaNet decode, MoE grouped GEMM, grid-stride helper kernels; `ds4_ops.h`: DeepSeek-V4.1 single-token grouped GEMV |
| `seg.{h,cpp}` | Resident decode segments (experimental, `KORAT_SEG=1` turns them on, off by default): in single-row decode, GEMVs and the activation quantizations that feed them are queued; the quantization becomes a per-workgroup prologue of the GEMV, and up to 12 GEMVs go out as one resident launch, with grid barriers in between. Any other use of the main stream (`st_main()`, synchronization, copies, the allocator) flushes the queue first. See below |
| `datapath/` | Data path: moving NVMe → RAM → VRAM, placement and caching of MoE experts, lossless codecs (see the README there) |

## arch only provides variants; all choices are in sched

arch kernels are written per block (attention, DiT block, MoE, DeepSeek decode layer), and one kernel often has several variants, bit-identical or not. For every choice of "pick one of several available variants", the arch launch function takes it as a parameter (the plan) and does not pick by itself; arch keeps only the instantiations determined by the shape itself (for example, which register tile M rows fall into) and capability checks (whether this shape has this variant).

| Block family | File | Plans | arch entry points |
| --- | --- | --- | --- |
| Linear layers, convolution (used by every block) | `sched/gemm.{h,cpp}` | `gemm_tile` / `glu_tile` / `qkv_tile` (tile config, single LDS buffer, raster grouping; `gemm_plan` computes them by shape), `conv_tile` (`conv_plan`), `conv_ref` (`KORAT_CONV=old`), `gg_dense_min` (the row count at which GGUF takes the throughput path), `lin_skinny` (which row counts of LLM linear layers use the batched-decode kernel), `skinny_shape` (that kernel's block shape; every shape gives the same bits) | `kern::gemm`, `gemm_glu`, `gemm_qkv`, `conv_gemm` |
| Attention | `sched/attn.{h,cpp}` | `dit_attn_cfg` (number of waves × key tile for DiT / vision attention), `attn_pre_plan` (LLM prefill: ring / pre3 / v1, workgroup shape, stagger), `attn_dec_plan` (LLM decode: WMMA kernel or per-key kernel, number of segments, pages per segment), `attn_dec_splits_max` (scratch size), `gdn_dec_path` (GDN decode: prep + per-head update, or the fused one-launch step at 32 / 64 / 128 columns a block), `vae_flash_plan` (VAE flash attention: shared Q layout, 8 / 4 16-query blocks per group) | `kern::attention`, `attn_prefill`, `attn_decode`, `gdn_decode`, `vae_flash_attn` |
| MoE | `sched/moe.{h,cpp}` | `moe_paths` (by routed row count, experts take a GEMV entry / the batched-decode kernel / the grouped GEMM), `grouped_plan` (grouped GEMM tile) | `kern::gemm_grouped`, `gemm_grouped_tiles` |
| DeepSeek-V4.1 decode layer | `sched/ds4.{h,cpp}` | `ds4_gemv_plan` (rows per wave, blocks in flight, non-temporal loads) | `kern::ds4::gemv_group` |
| Grid-stride helper kernels | `sched/common.{h,cpp}` | `fill_workgroups` | `kern::bf16_rows_to_f32`, `dequant_rows_g4` |
| Opt-in speed-ups that change rounding | `sched/common.{h,cpp}` | `lossy()` / `set_lossy` (`korat-llm --lossy`, env `KORAT_LOSSY`): `moe_bf16`, `gdn_fp16`; all off by default, read by `llm/moe.cpp` and `llm/model.cpp` | — |

## Two kinds of plans

- **(a) Picking among bit-identical variants**: tile shape, single / double LDS buffer, raster order, workgroup shape, the grid size of grid-stride loops, GDN decode slicing. These only affect speed and may branch per GPU (`device/gpu.h`).
- **(b) Choices that change rounding**: the number of segments in decode attention, the key tile of DiT attention (where online softmax rescales), which kernel LLM linear layers and MoE experts use by row count. These look only at the shape, are the same on every GPU and never branch per GPU, so the same model computes the same numbers on different RDNA4 cards.

Constants inside a single kernel that determine rounding (the split-K of decode GEMVs, the attention kernels' own key blocking, the per-lane chain of the DeepSeek GEMV) are not plans; they stay in arch.

## Per-GPU branching

`measured()` in `sched/common.cpp`: `tuned_here()` (gfx1201, 32 WGPs) takes the values measured on the box's 9070 XT; other GPUs derive their values from the resources HIP reports and from `device::mall()` (never run on those GPUs; they can be emulated on the 9070 XT with `KORAT_EMU_GPU`, see device/README).

| Choice | 9070 XT (measured) | Other GPUs (derived) |
| --- | --- | --- |
| M threshold for large tiles (128×256 / 256×128) | 1024: at M = 1024, N = 2048 the 128×256 grid is exactly one tile per CU; halved to 512 for 8-bit activations with 8-bit weights and for bf16 activations with int8 weights (LLM prefill chunks, 2–10% faster at N 4096–24576, K ≥ 4096) | Also 1024 on all RDNA4 cards (re-measured on the 9070 XT masked to 28 / 24 / 16 WGPs at locked clocks: shrinking the threshold by WGP count was equal or 0.4–0.8% slower, kforge ledger 2026-12-12-rdna4-gemm-tile-crossover); other GPUs scale with CU count: `max(128, roundup(1024 · WGP / 32, 128))`. The types above are halved the same way; the N threshold is 2048 in all cases |
| Max activation row length for a single LDS buffer | 6144 bytes for 16-bit, 8448 bytes for 8-bit and below | Scaled down by the L2 share per WGP (256 KiB / WGP on the 9070 XT); only shrinks, never grows; rounded to 256 |
| Raster grouping | 8 | 8 |
| Workgroup count of grid-stride kernels | 4096 / 8192 (heavy ones) | 128 / 256 per WGP |
| Workgroup shape and stagger of LLM prefill attention | With g query heads per kv head: 8×2 when g is a multiple of 8, 4×4 for a multiple of 4, 2×8 for a multiple of 2, otherwise 3×4. Stagger (half of the waves do PV one tile later) is on for all except 3×4: with the clock fixed at 2390 MHz, 2–6% fewer cycles for each shape | Same as left (same VGPR / LDS per WGP; not measured) |
| DeepSeek grouped GEMV | FP8: K ≤ 1280 8 rows per wave × 1 block, K ≥ 8192 4 × 2, otherwise 2 × 2; MXFP4 1 × 4 (SwiGLU 2 × 2); bf16 routing 1 × 2 | Same as left; rows per wave are halved when the whole launch has fewer than 16 waves per WGP |

## The criterion for choices: cycle count, not wall-clock time under the power cap

Measurements are made with fixed clocks (kforge obs `--perf pin`: gfx 2390 MHz, fclk / VRAM / SoC clocks at the highest level, not touching the 304 W power cap), and compare the cycles per call (useful work per cycle). Higher-IPC variants draw more power and get clocked down under the power cap, so their wall-clock time can even be slightly slower; that is a power budget issue, so choices go by cycle count.

## Test and comparison switches

- Forcing variants (for `test_kernels` and kforge graph sweeps): `sched::gemm_set_override(cfg, group)`, `conv2d_set_override(cfg)`, `attention_set_override(cfg)`, `gemm_grouped_set_cfg(cfg)`. A nonzero `AttnPreA::kernel` forces which kernel prefill uses.
- Environment variables (A/B): `KORAT_GEMM_SB`, `KORAT_CONV=old`, `KORAT_ATTN_PRE` (3 pre3, 1 v1) / `KORAT_ATTN_PRE_OLD`, `KORAT_ATTN_PRE_SHIFT=0`, `KORAT_ATTN_DEC_OLD`, `KORAT_ATTN_DEC_WAVES`, `KORAT_GDN_DEC`, `KORAT_SKINNY_MAX`, `KORAT_MOE_GEMM_MIN` / `KORAT_MOE_SK_MIN`.

## Verification

`build/test_tune` (needs no GPU) keeps the old logic from before the layer split as-is (the decisions in `gemm.hip` / `llm.hip`, and `derive()`, which derived values from the old per-GPU parameter table). It sweeps M / N / K / bit width / epilogue combinations and convolution shapes for 8 RDNA4 cards and runs a reference comparison against the choices of `sched`. Its old logic stops before 12-09: on 12-09 the large-tile threshold for bf16 × int8 and 8-bit × 8-bit was halved (M from 512), so those cells report mismatches (2026-12-10: 85379 out of 35.63 million choices, all on this rule); the rest match.

When the runtime layer was split out on 2026-12-10, the builds before and after the split were compared byte by byte: `test_tune` output, `test_kernels wxadump` (the output of every GEMM combination and every attention config), LLM (Qwen3.5-9B, Qwen4-35B-A3B at each precision, including `KORAT_ATTN_PRE=3/1` and `KORAT_ATTN_DEC_OLD`), three layers of DeepSeek-V4.1, image engine jobs (including `KORAT_CONV=old`), and all GPU code on both sides.

## Resident decode segments (`seg.{h,cpp}`, `arch/llm_seg.hip`)

Consecutive GEMVs in single-row decode (those with 16-bit activations and no split K) and the normalization / Hadamard rotation in front of them are merged into one resident kernel: 144 compute workgroups do the segments in order, with grid barriers between segments; 16 workgroups read the weights of the next few segments ahead into L2 / MALL (right behind the compute front, at most 32 MB ahead); the rotation is recomputed into LDS in every workgroup (workgroup 0 also writes the global copy that k_quant would write). GDN, attention, the qkv cache write, top-k and narrow GEMVs with split K are still launched separately; they are the cut points between segments. The number of segments and the workgroup split are in `seg_split` in `sched/common` (`KORAT_SEG_NC / _PF / _WIN`).

Bit-identical to separate launches: the GEMV unit shares `arch/llm_gemv.h` with k_gemv, and the prologue shares `arch/quant_row.h` with k_quant, keeping k_quant's code exactly as written and not inlined (the arch layer uses fast-math; written another way, the compiler changes the summation order, and about one in ten thousand elements differs by 1 bf16 ulp). `korat-llm test-seg` compares the prologue with k_quant row by row; Qwen3.5-9B W8A16 logits (2600 prefill + 100 decode) are byte-identical with the switch on and off.

Off by default because it is slower (2026-12-10, 9B W8A16, 2700 context, batch 1): 16.72 ms/step, against 16.48–16.55 with separate launches. Of the 34 resident launches per step, barriers take 0.03 ms in total, GEMV units 14.6 ms (large segments 620–680 GB/s, the first segment after a cut point 450–540), prologues 1.3 ms (7–15 µs per segment: the 20–30 KB of prologue code is cold after the weight stream; warm, it takes only 1.4–4.6 µs), and the gaps between segments 0.8 ms. Tried: a rolled-up compact prologue (prologue 0.87 ms, but it changes k_quant's bits), prefetching the prologue code with s_prefetch_inst (prologue 0.6–0.8 ms, but the GEMV units slow down to 16.6 ms), a dedicated workgroup for the prologue (the prologue is on the critical path, 17.3 ms), removing the barrier's acquire fence (no change). `KORAT_SEG_TRACE=<step number> KORAT_SEG_TRACE_OUT=<prefix>` writes per-workgroup timestamps; `KORAT_SEG_STATS=1` prints how each step is cut.

## Adding things

- **A new GPU**: no table is added. It falls outside `tuned_here()` and takes the derived branch automatically. After it has been measured and tuned on, add a branch for it (identified by gfx and WGP count), with the measured values written in the branch and the facts recorded in kforge hwdb.
- **A new variant choice**: the arch launch function takes a plan parameter, the matching block family file in `sched/` gets a function, and the entry point in the `ops` header connects the two; models only call `rt::`. First decide whether it is (a) or (b): (b) must not branch per GPU.
- **Block-level scheduling across several kernels** (whole-step HIP graphs, MoE over sorted tokens, fewer launches per block) also belongs to this layer, done per block, not per single operator.
