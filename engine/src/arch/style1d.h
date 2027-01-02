

#pragma once
#include "arch/audio1d.h"

namespace kern {

enum class StyleAct : int { None = 0, Snake = 1, Leaky = 2 };
struct StyleNorm1d {
  const float* x = nullptr; float* y = nullptr;
  const float* g = nullptr; const float* b = nullptr;
  const float* ab = nullptr;
  int C = 0, T = 0;
  float eps = 1e-5f;
  int act = 0; float a = 0.f;
};
void style_norm1d(const StyleNorm1d& a, hipStream_t st);

struct LstmUnit {
  int first, n, back, w;
  int64_t y, ldy;
};
struct Lstm1d {
  const float* g = nullptr; int64_t ldg = 0;
  const float* w = nullptr;
  const LstmUnit* units = nullptr;
  int U = 0, H = 0;
  float* y = nullptr;
  float* h = nullptr;
  int rows = 0;
  int groups = 0;
  bool free = false;
};
size_t lstm_scratch(const Lstm1d& a);
void lstm1d(const Lstm1d& a, hipStream_t st);

constexpr int kSrcH = 9, kSrcRow = 20, kSrcTaps = 20, kSrcHop = 5, kSrcBins = 11;
struct HarmonicSource {
  const float* p = nullptr;
  const float* z = nullptr;
  const float* win = nullptr;
  float w[kSrcH] = {}; float bias = 0.f;
  float s0 = 0.f, s1 = 0.f;
  int F = 0, hop = 300;
  uint32_t seed[2] = {0, 0};
  float* y = nullptr; int64_t ldy = 0;
};
void harmonic_source(const HarmonicSource& a, hipStream_t st);

void dw_up2(const float* x, int C, int L, const float* w, const float* b, float* y, hipStream_t st);

void take1d(const float* x, int C, int T, const int* idx, int N, float* y, hipStream_t st);

void mirror_add1d(const float* x, const float* r, int C, int L, float* y, hipStream_t st);

void sum3_leaky1d(const float* a, const float* b, const float* c, float slope, float* y, int64_t n, hipStream_t st);

void gelu_tanh1d(const float* x, float* y, int64_t n, hipStream_t st);

void gelu_rows(const float* x, int64_t ldx, const float* b, int M, int N, bf16_t* y, int64_t ldy, hipStream_t st);

struct SineIstft { const float* x = nullptr; int T = 0; const float* tab = nullptr; const float* ends = nullptr; float* y = nullptr; };
void sine_istft1d(const SineIstft& a, hipStream_t st);

namespace hip {
void style_norm1d(const StyleNorm1d& a, hipStream_t st);
void lstm1d(const Lstm1d& a, hipStream_t st);
void harmonic_source(const HarmonicSource& a, hipStream_t st);
void dw_up2(const float* x, int C, int L, const float* w, const float* b, float* y, hipStream_t st);
void take1d(const float* x, int C, int T, const int* idx, int N, float* y, hipStream_t st);
void mirror_add1d(const float* x, const float* r, int C, int L, float* y, hipStream_t st);
void sum3_leaky1d(const float* a, const float* b, const float* c, float slope, float* y, int64_t n, hipStream_t st);
void gelu_tanh1d(const float* x, float* y, int64_t n, hipStream_t st);
void gelu_rows(const float* x, int64_t ldx, const float* b, int M, int N, bf16_t* y, int64_t ldy, hipStream_t st);
void sine_istft1d(const SineIstft& a, hipStream_t st);
}

}
