#include "runtime/sched/moe.h"
#include <cstdlib>
#include "arch/llm_kernels.h"
#include "runtime/sched/gemm.h"

namespace korat::sched {

namespace {
int g_grouped_cfg = 0;
}

int grouped_cfg(kern::DT xt) { return kern::dt_quantized(xt) ? 0 : g_grouped_cfg; }

kern::GemmPlan grouped_plan(kern::DT xt) {
  kern::GemmPlan p;
  p.cfg = grouped_cfg(xt);
  p.group = gemm_group();
  // asm K loop for cfg 0 (bf16 / int8 / fp8 weights; kern::gemm_grouped falls back to the compiled loop elsewhere).
  // kforge graph qwen4-35b-a3b moe T2048 / T4096, 2026-12-10: bf16 grouped GEMMs 0.82x, int8 / fp8 0.95x; bit-identical
  p.as = gemm_use_asm();
  return p;
}

void gemm_grouped_set_cfg(int cfg) { g_grouped_cfg = cfg; }

MoePaths moe_paths(kern::DT wt, bool skinny, kern::DT xt) {
  // One skinny entry per expert from 1 row for 8-bit weights / 9 for 16-bit (below, bf16 GEMV entries of 8 rows are
  // faster) up to kSkinnyMaxM, the grouped GEMM (gather / scatter) beyond. kforge graph moe cases, Qwen4-35B-A3B fp8 /
  // int8 / bf16 (ms): T512 3.40 / 3.45 / 3.41 -> 1.51 / 1.51 / 2.82, T64 1.42 / 1.43 / 2.33 -> 1.20 / 1.20 / 2.33,
  // T2048 2.93 / 2.93 / 4.85 -> 2.59 / 2.62 / 4.31 (GEMV entries below 24 rows, GEMM from 24 before). Without the
  // skinny path (int4 g64): GEMV entries below 24 rows, the grouped GEMM from there.
  static const int gmin_env = getenv("KORAT_MOE_GEMM_MIN") ? atoi(getenv("KORAT_MOE_GEMM_MIN")) : -1;
  static const int skmin_env = getenv("KORAT_MOE_SK_MIN") ? atoi(getenv("KORAT_MOE_SK_MIN")) : -1;
  MoePaths p;
  p.gemm_min = gmin_env >= 0 ? gmin_env : skinny ? kern::kSkinnyMaxM + 1 : 24;
  p.sk_min = skmin_env >= 0 ? skmin_env : (wt == kern::DT::I8 || wt == kern::DT::FP8 || kern::dt_quantized(xt) ? 1 : 9);
  return p;
}

}  // namespace korat::sched
