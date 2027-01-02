

#pragma once
#include "arch/kernels.h"

namespace kern {

struct LtxEpi {
  int hd = 128;
  int H = 0, Hk = 0, ng = 0;
  const float* qw = nullptr; const float* kw = nullptr;
  const float* rope = nullptr;
  const uint32_t* ax = nullptr;
  float* ss = nullptr;
  bf16_t* q = nullptr; int64_t ldq = 0;
  int8_t* q8 = nullptr; float* sq = nullptr;
  bool k8 = false;
  void* k = nullptr; int64_t ldk = 0; float* sk = nullptr;
  bf16_t* vt = nullptr; int64_t vt_hs = 0, vt_ds = 0;
  uint8_t* tiles = nullptr; int64_t hs = 0;

  bf16_t* gate = nullptr; int64_t ldg = 0;
};
constexpr int ltx_cols(const LtxEpi& e) { return (e.H + 2 * e.Hk) * e.hd + (e.ng ? e.hd : 0); }

bool gemm_ltx_ok(const GemmA& a, const LtxEpi& e);
void gemm_ltx(const GemmA& a, const float* bias, const LtxEpi& e, int heads, int rows, int group, int wgps, hipStream_t st);

void ltx_epi(const bf16_t* x, int64_t ldx, int M, const LtxEpi& e, hipStream_t st);

struct HeadGate {
  bf16_t* o = nullptr; int64_t ldo = 0; Layout ol = Layout::Rows; int or0 = 0;
  const bf16_t* g = nullptr; int64_t ldg = 0;
  int M = 0, H = 0, hd = 128;
};
void head_gate(const HeadGate& a, hipStream_t st);

void row_affine(const bf16_t* x, int64_t ldx, int M, int K, const float* a, const float* b, bf16_t* y, int64_t ldy, hipStream_t st);

namespace hip {
void ltx_epi(const bf16_t* x, int64_t ldx, int M, const LtxEpi& e, hipStream_t st);
void head_gate(const HeadGate& a, hipStream_t st);
void row_affine(const bf16_t* x, int64_t ldx, int M, int K, const float* a, const float* b, bf16_t* y, int64_t ldy, hipStream_t st);
}

}
