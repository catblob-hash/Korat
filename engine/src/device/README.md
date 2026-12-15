# device: keys for per-GPU branching

This layer only answers "which GPU are we running on now": the GPU that HIP reports at run time (gfx, WGP count, L2, VRAM), and a few judgments derived from it. It stores no device resource data: no table of GPU parameters and no table of measured numbers. The public parameters of each GPU and the measured facts of the 9070 XT are all in kforge hwdb (`~/Desktop/kforge/hwdb`: `boards/7550-148c-2435.yaml`, `arch/gfx1201/{facts,arch,isa}.yaml`); only the judgments derived from them stay here, with comments naming the fact ids they rely on.

Choices made from these judgments (tiles, grid sizes, workgroup shapes, ...) are all launch plans, in `runtime/sched/`; GPU selection, streams and the VRAM allocator are in `runtime/runtime.{h,cpp}`; kernels are in `arch/`. This layer depends on no other layer.

| File | Contents |
| --- | --- |
| `gpu.{h,cpp}` | `Gpu` (the gfx, WGP count, L2 and VRAM that HIP reports), `gpu()` (the selected GPU), `select` (called by `device_init` when it selects a GPU; tests can pretend to run on another GPU), four judgments: `rdna4()`, `tuned_here()`, `lds_per_wgp()`, `mall()`, and the emulation switch `emu()` (`KORAT_EMU_GPU`, see below) |

## Judgments

| Judgment | Condition | Used in |
| --- | --- | --- |
| `tuned_here()` | gfx1201 with 32 WGPs (full Navi 48: RX 9070 XT, AI PRO R9700) | `runtime/sched` takes the values measured and tuned on the 9070 XT in the box; other GPUs derive values by rule and have never been run on hardware |
| `rdna4()` | gfx12 | Single-LDS-buffer variants: they need 6 waves of 240 VGPRs per SIMD and LDS for three workgroups per WGP; every RDNA4 WGP has 1536 VGPRs / lane and 128 KiB |
| `lds_per_wgp()` | gfx12 → 128 KiB, others → 64 KiB | The mx4v2 decoder uses it to set how many workgroups fit per WGP. HIP's `sharedMemPerMultiprocessor` reports 2 MiB on the 9070 XT, which is not the per-WGP amount, so it cannot be used directly |
| `mall()` | gfx1200 → 32 MiB; gfx1201 → 64 MiB, 48 MiB for the 24-WGP models (RX 9070 GRE, AI PRO R9600D); others → 0 (unknown). HIP does not report the MALL size; the data comes from AMD's ROCm spec tables (hwdb `rdna4-parts`) | Whether the DiT attention ring pays off (`ring_pays` in `sched/attn`: whether K / V tiles can stay in MALL), the prefetch window of resident decode segments (`seg_split` in `sched/common`: half of MALL) |

## GPU selection

`device_init(arch)` (`runtime/runtime.cpp`): when `arch` is given (e.g. `--arch gfx1201`), it picks the first GPU whose gcnArchName starts with it; when it is empty, it picks the first GPU that this build has code for. CMake's `GPU_ARCH` is a list, default `gfx12-generic`: one code object that runs on all RDNA4 (gfx1200, gfx1201), and `built_for` treats it as both of these processors. Its instructions are byte-identical to separate gfx1200 / gfx1201 builds (2026-12-12, clang 21, all arch/*.hip); only layout offsets in the code object differ. It needs code object v6 (the default here). After selection, `device::select` records the gfx, WGP count, L2 and VRAM that HIP reports, and all later branches look at it. The log states whether the launch choices are "measured on this configuration" or "derived".

## Emulating other RDNA4 GPUs (for development)

Mask off some WGPs on a full Navi 48 (the 9070 XT in the box) to pretend to be a smaller RDNA4 GPU, for checking and tuning the derived branch:

```
KORAT_EMU_GPU="wgps=16,ses=2,gfx=gfx1200,l2=4,vram=8" korat-engine ...
```

- `wgps`: run on only this many WGPs. `device_init` sets `HSA_CU_MASK` before HIP starts (WGP k = CUs 2k, 2k+1, in SE k % 4; `ses=2` uses only the two complete SEs SE0 + SE2, which is the Navi 44 layout), then counts the WGPs that actually get work with `kern::active_wgps`, and reports an error if the count does not match.
- `gfx`, `l2` (MiB), `vram` (GiB): the values reported to all branches. A placeholder allocation takes up the VRAM that the emulated GPU does not have.
- What cannot be emulated: the L2 and MALL capacity that kernels actually see, VRAM bandwidth (the mclk level has to be locked from outside), the power limit.
- The parameters of each GPU are in kforge hwdb, not listed here.
- How to check: run the same set of jobs (`test_kernels` wxadump / postx / gatex / convx / gasm / dring, korat-llm Qwen3.5-9B and Qwen4-35B-A3B logits, Qwen-Image, MOSS-Image, Krea 2 and ImageSR images) under emulation; the output must be byte-identical to that on the full 9070 XT, because everything that branches per GPU is a variant with the same result (class (a) in `runtime/sched/common.h`). On 2026-12-12 all four tiers (9070, GRE, 9060 XT, 9060) matched, including the 12 GB / 8 GB VRAM tiers.
- Re-measuring scheduling rules: run at locked clocks (kforge `obs.py run --perf pin`) and compare cycles. The GEMM large-tile threshold was set this way (kforge ledger 2026-12-12-rdna4-gemm-tile-crossover, `test_kernels tilex`).

## Adding things

- **A new GPU**: no table is added. Once it has been measured on and a new judgment is needed, add a judgment here that identifies it by gfx and WGP count, and record the facts in kforge hwdb; the choices based on it go in `runtime/sched/`.
