// Runtime layer: persistent decode segments (arch/llm_seg.hip).
//
// While a SegScope is open (one-row decode passes), the one-row GEMVs the segment kernel takes (kern::seg_gemv_ok)
// and the activation quant that feeds them (kern::seg_quant_ok) are queued instead of launched. The first other use
// of the main stream launches the queue first: st_main() (every launch site passes it), sync(), the host <-> device
// copies and the allocator all go through it. A queued quant becomes the prologue of the GEMV that reads its output;
// each run of up to kSegMaxStages queued GEMVs is one persistent launch. The stream order of all work is the order of
// the calls, so results are the bits of the separate launches; what changes is the number of launches, barriers
// instead of kernel boundaries, and the weight streamer.
//
// Cut points are wherever the model calls something the segment kernel does not take (GDN / attention steps, the
// split-K GEMVs of narrow linears, top-k, host syncs): those keep their own kernels.
//
// Off by default (2026-12-10, Qwen3.5-9B W8A16, 2700-token context, batch 1): byte-identical logits, but 17.05 ms per
// decode step against 16.5 with separate launches. Each stage's quant prologue runs on every compute workgroup and
// costs 7-15 us there (cold instruction fetch of a 20-30 KB body after the weight stream; warm it is 1.4-4.6 us);
// rolled / prefetched bodies cut that by a third but either change the quant's bits under -ffast-math or slow the
// GEMV units. KORAT_SEG_TRACE=<scope> (+ KORAT_SEG_TRACE_OUT) writes per-workgroup stamps for the breakdown.
#pragma once
#include "arch/llm_kernels.h"

namespace korat::rt {

bool seg_enabled();                          // KORAT_SEG=1 turns the queueing on (off by default: slower, see above)
bool seg_quant(const kern::QuantArgs& a);    // true: queued, do not launch
bool seg_gemv(const kern::GemvA& a);         // true: queued, do not launch

// queueing on for the lifetime of the scope (when `on` and enabled); the destructor launches what is queued
class SegScope {
 public:
  explicit SegScope(bool on);
  ~SegScope();
  SegScope(const SegScope&) = delete;
  SegScope& operator=(const SegScope&) = delete;

 private:
  bool on_ = false;
};

}  // namespace korat::rt
