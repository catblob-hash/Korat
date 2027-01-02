// A small layer of a DiT (embeddings, modulation, output) on bf16 rows, its LoRA as the low-rank tail of the same launch.
#pragma once
#include <memory>
#include <vector>
#include "models/layers.h"
#include "runtime/datapath/shape.h"
#include "runtime/sched/layout.h"

namespace korat {

inline void small_rows(const Linear& lin, const bf16_t* x, int64_t ldx, int M, const kern::GemmOut& o) {
  if (!lin.lora_active()) return linear_any(lin, x, ldx, M, o);
  QAct qa;
  quant_act(qa, x, ldx, M, lin.K, kern::Pro::BF16, nullptr, 0.f, lin, WT::BF16, true);
  DBuf s;
  linear_rows(lin, qa, 0, M, o, lora_extra(lin, qa.xbp, qa.ldb, M, s));
}

// linear_of_rows, its rows laid as a checkpoint's are by the loader: as the assembly GEMM reads them
inline Linear small_linear(const std::vector<uint16_t>& rows, int N, int K) {
  Linear x = linear_of_rows(rows.data(), false, N, K, WConv{WT::BF16});
  x.use = sched::WeightUse::Encoder;
  const size_t rb = (size_t)K * 2;
  const kern::Layout l = sched::weight_layout(x.use, x.wt, (int64_t)rb, WT::BF16);
  if (l == kern::Layout::Rows || !datapath::can_shape(l, N, rb, nullptr)) return x;
  DBuf g((size_t)kern::lay_bytes(l, N, (int64_t)rb), false);
  datapath::shape_device(g.get(), l, x.w.get(), N, rb, nullptr, st_main());
  sync();
  x.w = std::move(g);
  x.wl = l;
  return x;
}

// `rows` rows of one request's LoRA strengths (null: LoRAs of a fixed strength, or none)
inline std::unique_ptr<LoraRun> uniform_lora_run(const std::vector<float>& strengths, int rows) {
  if (strengths.empty() || rows <= 0) return nullptr;
  auto r = std::make_unique<LoraRun>();
  r->add(0, rows, strengths);
  r->upload_all();
  return r;
}

}  // namespace korat
