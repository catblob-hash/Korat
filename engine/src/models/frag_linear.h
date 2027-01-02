// A matrix of 16-bit rows made here (padded, cut, stacked) in the layout the assembly GEMM reads: in rows, as a loader leaves it, it runs the compiled one. The short rows of an encoder's
// linears are allowed (sched::weight_layout). Waited for
#pragma once
#include <vector>
#include "models/layers.h"

namespace korat {

inline Linear frag_linear(const std::vector<uint16_t>& rows, WT wt, int N, int K) {
  Linear l;
  l.N = N, l.K = K, l.wt = wt, l.w = upload(rows, false);
  if (N % 16 || K % 16 || sched::weight_layout(sched::WeightUse::Encoder, wt, (int64_t)K * 2, wt) != kern::Layout::Frag) return l;
  DBuf f((size_t)kern::lay_bytes(kern::Layout::Frag, N, (int64_t)K * 2), false);
  kern::rows_to_frag_bf16(l.w.as<bf16_t>(), N, K, K, f.as<bf16_t>(), N, st_main());
  sync();
  l.w = std::move(f), l.wl = kern::Layout::Frag, l.use = sched::WeightUse::Encoder;
  return l;
}

}  // namespace korat
