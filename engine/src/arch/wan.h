

#pragma once
#include "arch/gemm_qkv.h"
#include "arch/kernels.h"

namespace kern {

inline bool gemm_kv_ok(const GemmA& a, const QKVEpi& q) {
  if (q.H || q.Hk <= 0 || q.hd != 128 || !q.ss || !q.kw || q.q_only || q.rest || a.r1 || a.N != 2 * q.Hk * 128) return false;
  QKVEpi w = q;
  w.H = w.Hk; w.Hk = 0; w.qw = q.kw; w.q_only = true; w.tiles = nullptr; w.q = (bf16_t*)q.kw; w.q8 = nullptr; w.sq = nullptr; w.ldq = q.tiles ? 0 : q.ldk;
  GemmA b = a;
  b.N = q.Hk * 128;
  if (!gemm_qkv_asm_ok(b, w)) return false;
  const int64_t k4G = int64_t(1) << 32, rows = (int64_t)a.M + 64;
  if (q.tiles)
    return q.ring_S > 0 && q.ring_S % 8 == 0 && q.ring_r0 >= 0 && q.ring_r0 % 8 == 0 && q.ring_r0 + rows < (1 << 24) && ((q.ring_r0 + a.M - 1) / q.ring_S + 1) * q.ring_item < k4G;
  return q.vt && (q.q8 ? q.k8 && q.sk : q.k != nullptr) && rows * q.ldk * 2 < k4G && q.vt_hs * 2 < k4G && q.vt_ds * 256 + rows * 2 < k4G;
}
void gemm_kv_asm(const GemmA& a, const float* bias, const QKVEpi& q, int heads, int rows, int group, int wgps, hipStream_t st);

struct RingFrames { int nf = 1, first = 0; int64_t item = 0; };
void attention_frames(const AttnArgs& a, const RingKV& ta, const RingKV& tb, const RingFrames& f, int plan, hipStream_t st);

void attention_pair(const AttnArgs& a, const RingKV& ta, const RingKV& tb, int plan, hipStream_t st);

void add_row_groups(float* x, const float* r, int M, int D, int g, hipStream_t st);

void add_bf16_rows(float* x, const bf16_t* y, int64_t n, hipStream_t st);

}
