// GEMMs whose results are fp16 (kernels.h OutMode::StoreF16, AddF16): the asm tile kernels round to it themselves (gemm_tile.h gemm_half_ok); elsewhere (KORAT_HIP, weights
// in rows) an fp32 output and arch/half.h behind it, the same bits
#pragma once
#include "arch/half.h"
#include "arch/gemm_tile.h"
#include "runtime/runtime.h"
#include "runtime/sched/gemm.h"

namespace korat::rt {
inline bool half_out(const kern::GemmOut& o) { return o.mode == kern::OutMode::StoreF16 || o.mode == kern::OutMode::AddF16; }
inline void gemm_half(const kern::GemmA& a, const kern::GemmOut& o, hipStream_t st) {
  if (a.M <= 0) return;
  if (sched::gemm_use_asm() && kern::gemm_half_ok(a, o)) {
    const kern::GemmPlan p = sched::gemm_tile(a, o);
    return kern::gemm_asm(a, o, p.group, st, 0, 0, p.shape);
  }
  DBuf t((size_t)a.M * a.N * 4);
  kern::GemmOut f = o;
  f.out = t.get(); f.ldo = a.N; f.mode = kern::OutMode::StoreF32; f.ol = kern::Layout::Rows; f.or0 = 0;
  kern::gemm(a, f, sched::gemm_tile(a, f), st);
  kern::HalfRows h;
  h.v = t.as<float>(); h.ldv = a.N; h.M = a.M; h.N = a.N; h.out = o.out; h.ldo = o.ldo; h.add = o.mode == kern::OutMode::AddF16; h.ol = o.ol; h.or0 = o.or0;
  kern::hip::half_rows(h, st);
}
}  // namespace korat::rt
