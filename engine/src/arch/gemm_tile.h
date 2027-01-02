

#pragma once
#include "arch/gemm_qkv.h"
#include <algorithm>
#include "arch/kernels.h"

namespace kern {

inline bool gemm_lx_ok(const GemmA& a) {
  const int64_t rb = (int64_t)a.K * dt_bits(a.xt) / 8;
  return a.xl == Layout::Rows && (rb % 128 == 0 || (rb % 32 == 0 && a.wl == Layout::Frag && a.ldw == a.K && a.lr == 0 &&
                                                    (a.xt == DT::I8 || a.xt == DT::I4 || (a.xt == DT::FP8 && a.wt == DT::FP8 && a.ldx == a.K) || (a.xt == DT::BF16 && a.wt == DT::BF16 && a.ldx == a.K && !a.sx && !a.sw))));
}

inline bool gemm_lx_only(const GemmA& a) { return (int64_t)a.K * dt_bits(a.xt) / 8 < 96 && a.xt == DT::BF16 && gemm_lx_ok(a) && gemm_two_ok(a); }

inline bool gemm_lxf_ok(const GemmA& a) {
  return a.xl == Layout::Frag && a.xr0 % kFragRows == 0 && (int64_t)a.K * dt_bits(a.xt) / 8 % 128 == 0;
}
constexpr bool gemm_lxf_waves_ok(int nwv) { return nwv == 4 || nwv == 8; }

constexpr bool gemm_tile_w4a16(DT xt, DT wt) { return (xt == DT::BF16 || xt == DT::F16) && wt == DT::I4; }
inline bool gemm_tile_operands_ok(const GemmA& a) {
  if (!gemm_tile_w4a16(a.xt, a.wt)) return gemm_qkv_operands_ok(a) || gemm_lx_only(a);
  return a.wl == Layout::Frag && a.lr % 16 == 0 && a.sw && !a.sx && a.K >= 64 && gemm_lx_ok(a) && gemm_two_ok(a);
}
inline bool gemm_asm_ok(const GemmA& a) {

  const int64_t k4G = int64_t(1) << 32, rb = a.ldx * dt_bits(a.xt) / 8;
  return gemm_tile_operands_ok(a) && a.N % 8 == 0 && ((int64_t)a.xr0 + a.M + 64) * rb < k4G && (int64_t)a.K * 64 < k4G;
}

inline bool gemm_pack_ok(const GemmA& a) {
  const int64_t k4G = int64_t(1) << 32, rb = a.ldx * 2;
  return a.wl == Layout::Pack12 && a.xt == DT::BF16 && a.wt == DT::BF16 && a.sw && !a.sx && a.ldw == a.K && Pack12::ok(a.N, a.K) && a.xl == Layout::Frag &&
         a.xr0 % kFragRows == 0 && lay_ok(Layout::Frag, rb) && a.lr % 16 == 0 && gemm_two_ok(a) && (a.r1 == 0 || gemm_two_gates(a)) &&
         ((int64_t)a.xr0 + a.M + 64) * rb < k4G;
}

bool gemm_blocks_ok(const GemmA& a);
bool gemm_blocks_out(const GemmA& a, const GemmOut& o);
bool gemm_blocks_glu(int N, Glu kind, Layout ol, const float* bias, int lr);
void gemm_blocks_asm(const GemmA& a, const GemmOut& o, int group, hipStream_t st, bool free = false);
bool gemm_blocks_few(const GemmA& a, const GemmOut& o, hipStream_t st);
void gemm_blocks_glu_asm(const GemmA& a, void* out, int64_t ldo, bool out_f16, Glu kind, const float* bias, Layout ol, int or0, int group, hipStream_t st, bool free = false);

inline bool gemm_half_ok(const GemmA& a, const GemmOut& o) {
  return a.xt == DT::F16 && (a.wt == DT::F16 || a.wt == DT::I8 || a.wt == DT::FP8 || a.wt == DT::I4) && gemm_asm_ok(a) && !a.r1 && !o.gate && !o.post &&
         (o.mode == OutMode::StoreF16 || (o.mode == OutMode::AddF16 && o.ol == Layout::Rows)) &&
         (o.ol == Layout::Rows || (a.N % 16 == 0 && lay_ok(o.ol, o.ldo * 2)));
}

constexpr bool gemm_lx_waves_ok(int nwv) { return nwv == 0 || nwv == 2 || nwv == 4 || nwv == 8; }

inline bool gemm_lx_split_ok(const GemmA& a, bool glu, int cs, int nwv) {
  if (cs == 0) return a.xl == Layout::Rows || nwv == 0 || (gemm_lxf_ok(a) && gemm_lxf_waves_ok(nwv));
  return a.r1 % kFragRows == 0 && (cs == 2 || (cs == 4 && !glu)) && (nwv == 0 || nwv == 4 || nwv == 8) && (gemm_lx_ok(a) || gemm_lxf_ok(a)) && a.xt != DT::F16 &&
         a.wt != DT::F16;
}

constexpr int gemm_shape(int rows, int cols, int wgps = 0) { return rows | cols << 8 | wgps << 16; }
constexpr int gemm_shape_rows(int shape) { return shape & 0xff; }
constexpr int gemm_shape_cols(int shape) { return shape >> 8 & 0xff; }
constexpr bool gemm_shape_ok(int shape) {
  return gemm_shape_rows(shape) >= 1 && gemm_shape_cols(shape) >= 1 && gemm_shape_rows(shape) * gemm_shape_cols(shape) <= GEMM_WG_WAVES;
}

constexpr int gemm_pieces(int rows, int ks = 1, int wgps = 0) { return rows | ks << 8 | wgps << 16; }
constexpr int gemm_pieces_k(int pieces) { return pieces >> 8 & 255 ? pieces >> 8 & 255 : 1; }
struct EvenBuild { int cs, nwv, rows, ks; };
const EvenBuild* gemm_even_builds(int* n);

bool gemm_pieces_ok(const GemmA& a, bool glu, int cs, int nwv, int pieces);

constexpr bool gemm_sums_exact(DT xt) { return xt == DT::I8 || xt == DT::I4; }

inline bool gemm_free_ok(const GemmA& a, int nwv, int cs, int pieces) {
  return (a.wl == Layout::Frag || a.wl == Layout::Rows) && a.xt != DT::F16 && a.wt != DT::F16 && !cs && !pieces && (nwv == 0 || nwv == 4 || nwv == 8);
}
void gemm_asm(const GemmA& a, const GemmOut& o, int group, hipStream_t st, int nwv = 0, int cs = 0, int shape = 0, int pieces = 0, bool free = false);

void gemm_glu_asm(const GemmA& a, void* out, int64_t ldo, bool out_f16, Glu kind, const float* bias, Layout ol, int or0, int group,
                   hipStream_t st, int nwv = 0, int cs = 0, int shape = 0, int pieces = 0, bool free = false);

inline bool gemm_grouped_asm_ok(const GemmA& a, bool swiglu, const GemmOut& o) {
  const int64_t rb = (int64_t)a.K * 2, pitch = a.ldw * dt_bits(a.wt) / 8, k4G = int64_t(1) << 32;
  if (a.xt != DT::BF16 || (a.wt != DT::BF16 && a.wt != DT::I8 && a.wt != DT::FP8 && a.wt != DT::I4)) return false;
  if (a.wl != Layout::Frag || a.xl != Layout::Rows || a.lr > 0 || a.r1 || rb < 128 || rb % 128 || !lay_ok(Layout::Frag, pitch)) return false;
  if (a.N <= 0 || a.N % (swiglu ? 32 : 8) || pitch * 64 >= k4G || a.ldx * 2 * 64 >= k4G || o.ldo * 4 * 64 >= k4G) return false;
  return swiglu || ((o.mode == OutMode::StoreBF16 || o.mode == OutMode::StoreF32) && !o.bias && !o.gate && !o.post);
}
void gemm_grouped_asm(const GemmA& a, const GemmProb* dev, int nprob, int tiles, bool swiglu, const GemmOut& o, int nwv, hipStream_t st);

bool gemm_grouped8_ok(const GemmA& a, bool swiglu, const GemmOut& o, int cs);
void gemm_grouped8(const GemmA& a, const GemmProb* dev, int nprob, int tiles, bool swiglu, const GemmOut& o, int nwv, int cs, hipStream_t st);

}
