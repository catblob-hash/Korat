// Runtime layer, sched: the launch plans. The arch layer's kernels are built per block (attention, DiT block, MoE,
// DeepSeek decode layer) and offer variants; which variant runs, how the work is split and which path a shape takes is
// decided here, per block family: gemm.h (the linears and convolutions every block runs), attn.h, moe.h, ds4.h.
// runtime/ops.h, llm_ops.h and ds4_ops.h are the entry points that ask for a plan and launch with it.
//
// Rule: a plan is one of two kinds.
//   (a) A choice among variants that give bit-identical results: tile shapes, single vs double LDS buffer, raster
//       order, workgroup shapes, grid sizes of grid-stride loops. These may branch on the GPU (device/gpu.h).
//   (b) A choice that changes rounding: the decode attention's split count, the DiT attention's key tiles, which path
//       an LLM linear or a MoE expert takes by its rows. These depend on the shape only and are the same on every
//       device, so a model's numbers never depend on which RDNA4 card runs it.
// Rounding constants inside one kernel (a GEMV's split-K, a kernel's own key blocking) stay in arch.
//
// GPU branches: tuned_here() (gfx1201, 32 WGPs) takes the values measured on the box's RX 9070 XT; every other GPU
// gets them derived from what HIP reports about it (WGP count, L2), untested on the hardware.
#pragma once
#include "device/gpu.h"

namespace korat::sched {

// the values measured on the RX 9070 XT apply here (also when HIP reports no WGP count to derive from)
bool measured();
// share of this GPU's L2 per WGP relative to the 9070 XT's 256 KiB, capped at 1 (a larger share is unmeasured); 1 when
// HIP reports no L2
double l2_share();

// ---- opt-in speedups that change rounding (kind (b) choices the user makes; every one off by default) ----
// Set once before the first forward: korat-llm --lossy LIST, else env KORAT_LOSSY=LIST (LIST: comma-separated names).
struct Lossy {
  bool moe_bf16 = false;     // "moe-bf16": MoE expert outputs kept in bf16 until their weighted sum (llm/moe.cpp)
  bool gdn_fp16 = false;     // "gdn-fp16": Gated DeltaNet chunked recurrence's three large products on fp16 WMMA
                             // (kern::DeltaArgs::chunk_impl 2)
};
const Lossy& lossy();
// replaces the set with the names in `list` ("" = none); false (nothing changed) on an unknown name
bool set_lossy(const char* list);

// ---- grid-stride elementwise kernels (arch/llm.hip bf16_rows_to_f32, dequant_rows_g4) ----
// workgroups that keep every SIMD busy (heavy: more work per element)
int fill_workgroups(bool heavy);

// ---- persistent decode segments (arch/llm_seg.hip; kind (a): every split gives the same bits) ----
// resident: k_seg workgroups resident at once with the segment's LDS. compute / stream workgroups and the streamer's
// window (32 KB chunks). Measured on the 9070 XT (kforge 2026-12-10-decode-step-megakernel-lab): 144 compute + 16
// streamers, 32 MB window; elsewhere 90% / 10% of the resident workgroups and half the MALL. Env KORAT_SEG_NC / _PF /
// _WIN (MB).
struct SegSplit { int compute, stream, win_chunks; };
SegSplit seg_split(int resident);

}  // namespace korat::sched
