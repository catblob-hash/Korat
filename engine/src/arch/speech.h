

#pragma once
#include "arch/kernels.h"

namespace kern {

constexpr int kRelPad = 64;
struct RelAttn {
  const bf16_t* q = nullptr; int64_t q_ts = 0;
  const bf16_t* k = nullptr; int64_t k_ts = 0;
  const bf16_t* vt = nullptr; int64_t vds = 0;
  const bf16_t* p = nullptr; const float* c = nullptr; int rows = 0;
  int zero = 0;
  const int* lo = nullptr; const int* hi = nullptr;
  int Mq = 0, len = 0, q0 = 0;
  int heads = 0, d = 0;
  float scale = 0.f;
  bf16_t* o = nullptr; int64_t o_ts = 0;
  Layout ol = Layout::Rows; int or0 = 0;
  int nw = 0;
};
constexpr bool rel_attn_dim_ok(int d) { return d == 64 || d == 96 || d == 128 || d == 160; }
void attention_rel(const RelAttn& a, hipStream_t st);

void rel_table(const float* r, int rows, int heads, int d, const float* dv, bf16_t* p, float* c, hipStream_t st);

struct QkvTurn {
  const bf16_t* x = nullptr; int64_t ldx = 0; int M = 0, heads = 0, d = 0;
  const float* qw = nullptr; const float* kw = nullptr; float eps = 1e-6f;
  const float* cs = nullptr;
  bf16_t* q = nullptr; int64_t ldq = 0; bf16_t* k = nullptr; int64_t ldk = 0;
  bf16_t* vt = nullptr; int64_t vds = 0;
};
constexpr bool qkv_turn_dim_ok(int d) { return d == 96 || d == 160; }
void qkv_turn(const QkvTurn& a, hipStream_t st);

struct ConvMid {
  const bf16_t* x = nullptr; int64_t ldx = 0; bool glu = true;
  int M = 0, C = 0, taps = 9, pad = 4;
  const float* w = nullptr; const float* b = nullptr;
  const float* nw = nullptr; const float* nb = nullptr; float eps = 1e-5f;
  const int* lo = nullptr; const int* hi = nullptr;
  bf16_t* y = nullptr; int64_t ldy = 0; Layout ol = Layout::Rows;
  int run = 0, waves = 0;
};
constexpr int kConvMidTaps = 31;
void conv_mid(const ConvMid& a, hipStream_t st);

struct NormPair {
  float* x = nullptr; int64_t ldx = 0; int M = 0, C = 0;
  const float *w1 = nullptr, *b1 = nullptr, *w2 = nullptr, *b2 = nullptr; float eps = 1e-5f;
  bf16_t* y = nullptr; int64_t ldy = 0; Layout ol = Layout::Rows;
  int run = 0, waves = 0;
};
void norm_pair(const NormPair& a, hipStream_t st);

struct MelConv {
  const float* x = nullptr; int n = 1, H = 0, W = 0;
  const float* w = nullptr; const float* b = nullptr; int C = 0;
  int pad = 1; Act fn = Act::Relu;
  const int* len = nullptr;
  bf16_t* y = nullptr; int Ho = 0, Wo = 0;
};
void mel_conv(const MelConv& a, hipStream_t st);

void argmax_rows(const float* x, int64_t ldx, int M, int V, int* idx, hipStream_t st);

void mask_rows(void* x, int n, int H, int64_t row, const int* len, hipStream_t st);

namespace hip {
void attention_rel(const RelAttn& a, hipStream_t st);
void qkv_turn(const QkvTurn& a, hipStream_t st);
void conv_mid(const ConvMid& a, hipStream_t st);
void norm_pair(const NormPair& a, hipStream_t st);
void mel_conv(const MelConv& a, hipStream_t st);
void argmax_rows(const float* x, int64_t ldx, int M, int V, int* idx, hipStream_t st);
void mask_rows(void* x, int n, int H, int64_t row, const int* len, hipStream_t st);
}

}
