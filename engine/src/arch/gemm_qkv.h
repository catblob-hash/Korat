

#pragma once
#include <algorithm>
#include "arch/kernels.h"

namespace kern {

constexpr bool gemm_qkv_mixed(DT xt, DT wt) {
  return ((xt == DT::BF16 || xt == DT::F16) && (wt == DT::I8 || wt == DT::FP8)) || (xt == DT::I8 && wt == DT::I4);
}

inline bool gemm_two_gates(const GemmA& a) { return a.r1 && a.w1 == a.w && a.sw1 == a.sw; }
inline bool gemm_two_ok(const GemmA& a) {
  if (a.r1 == 0) return true;
  if (a.r1 < 0 || a.r1 >= a.M || !a.w1) return false;
  return gemm_two_gates(a) || (a.r1 % kFragRows == 0 && a.lr == 0 && (a.sw1 != nullptr) == (a.sw != nullptr));
}
inline bool gemm_qkv_operands_ok(const GemmA& a) {
  const int64_t rb = (int64_t)a.K * dt_bits(a.xt) / 8;
  if (a.wl != Layout::Frag || a.lr % 16 || rb < 96 || !gemm_two_ok(a)) return false;
  if (gemm_qkv_mixed(a.xt, a.wt)) return a.sw && dt_quantized(a.xt) == (a.sx != nullptr) && rb % 64 == 0;
  return a.xt == a.wt && (dt_bits(a.xt) == 16 || a.xt == DT::I8 || a.xt == DT::FP8 || a.xt == DT::I4) && rb % 32 == 0 &&
         dt_quantized(a.xt) == (a.sx && a.sw);
}

constexpr bool gemm_qkv_vis(const QKVEpi& q) { return q.hd == 64 && (q.qb || !q.qw || !q.cs || q.rope_il > 1); }
inline bool gemm_qkv_vis_ok(const GemmA& a, const QKVEpi& q) {
  const int hk = q.Hk ? q.Hk : q.H;
  const int64_t k4G = int64_t(1) << 32, rows = (int64_t)a.M + 64;
  if (q.f16 && (a.xt != DT::F16 || q.qw || q.cs)) return false;
  return gemm_qkv_operands_ok(a) && q.H > 0 && a.r1 == 0 && !q.q_only && !q.ss && !q.tiles && !q.rest && !q.q8 && a.N == (q.H + 2 * hk) * 64 &&
         !q.qw == !q.kw && !q.qb == !q.kb && (!q.qb || q.qw) && (!q.qw || q.eps > 1e-30f) &&
         (!q.cs || (q.rope_il >= 0 && q.rope_il <= 3 && (!q.qw || (q.qb ? q.rope_il != 3 : q.rope_il == 2)))) && q.vt && q.q && q.k &&
         (a.xr0 + rows) * (a.xl == Layout::Frag ? a.K : a.ldx) * dt_bits(a.xt) / 8 < k4G && rows * std::max(q.ldq, q.ldk) * 2 < k4G &&
         rows * 512 < k4G && q.vt_hs * 2 < k4G && q.vt_ds * 128 + rows * 2 < k4G;
}

inline bool gemm_qkv_asm_ok(const GemmA& a, const QKVEpi& q) {
  if (gemm_qkv_vis(q)) return gemm_qkv_vis_ok(a, q);
  if (q.qb || q.kb || q.f16 || (q.rope_il > 1 && (q.rope_il != 4 || q.hd != 128 || q.ss || q.wh || q.q_only || !q.cs || !q.qw))) return false;
  const int bits = dt_bits(a.xt), hk = q.q_only ? 0 : q.Hk ? q.Hk : q.H;
  if (!gemm_qkv_operands_ok(a) || q.H <= 0 || (a.r1 && (a.r1 % kFragRows || !q.qw1 || (!q.kw1 && !q.q_only)))) return false;
  if (!q.qw || (!q.kw && !q.q_only) || (!q.cs && !q.ss && !q.wh && !q.q_only) || !(q.eps > 1e-30f)) return false;
  if (q.wh && (q.hd != 128 || q.ss || a.r1)) return false;
  if (q.ss ? q.hd != 128 || q.rest || ((int64_t)a.M + 64) * (q.H + hk) * 4 >= int64_t(1) << 32 : q.q_only && q.hd != 128 && (q.hd != 64 || !q.cs)) return false;

  const int64_t k4G = int64_t(1) << 32, rows = (int64_t)a.M + 64, es = q.q8 ? 1 : 2;
  if ((a.xr0 + rows) * (a.xl == Layout::Frag ? a.K : a.ldx) * bits / 8 >= k4G || rows * q.ldq * es >= k4G || rows * 4 * q.hd >= k4G) return false;
  if (q.hd == 256)
    return hk == q.H && a.N == 3 * q.H * 256 && q.q && !q.q8 && !q.rope_il && q.tiles && q.nt == (a.M + RING256_BK - 1) / RING256_BK &&
           (int64_t)q.nt * RING256_TBT < k4G;
  if ((q.hd != 128 && q.hd != 64) || a.N % q.hd || a.N < (q.H + 2 * hk) * q.hd) return false;
  if (q.hd == 64 && q.tiles) return false;
  if (q.q8 ? !q.sq : !q.q) return false;
  if (q.q_only) return a.N == q.H * q.hd;
  if (!q.tiles && (!q.vt || (q.q8 ? !q.k8 || !q.sk : !q.k))) return false;
  if (a.N > (q.H + 2 * hk) * q.hd && !q.rest) return false;
  if (q.rest && rows * q.ld_rest * 2 >= k4G) return false;
  if (q.tiles)
    return q.ring_S > 0 && q.ring_S % 8 == 0 && q.ring_r0 >= 0 && q.ring_r0 % 8 == 0 && q.ring_r0 + rows < (1 << 24) &&
           ((q.ring_r0 + a.M - 1) / q.ring_S + 1) * q.ring_item < k4G;
  return rows * q.ldk * es < k4G && q.vt_hs * 2 < k4G && q.vt_ds * 256 + rows * 2 < k4G;
}

inline bool gemm_qkv_free_ok(const GemmA& a, const QKVEpi& q) { return a.xt != DT::F16 && a.wt != DT::F16 && !gemm_qkv_vis(q) && q.rope_il != 4; }
void gemm_qkv_asm(const GemmA& a, const float* bias, const QKVEpi& q, int heads, int rows, int group, int wgps, hipStream_t st, bool free = false);

bool gemm_qkv_sums_ok(const GemmA& a, const QKVEpi& q);
void gemm_qkv_sums(const float* s, int64_t lds, const GemmA& a, const float* bias, const QKVEpi& q, int heads, int rows, int wgps, hipStream_t st);

}
