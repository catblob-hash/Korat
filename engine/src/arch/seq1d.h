

#pragma once
#include "arch/kernels.h"

namespace kern {

void chan_norm1d(const float* x, int C, int T, const float* w, const float* b, float eps, bool gelu, float* y, hipStream_t st);

void rope1d(float* x, int N, int d, int T, const float* cs, hipStream_t st);

struct Attn1d {
  const float* q = nullptr; const float* k = nullptr; const float* v = nullptr; float* o = nullptr;
  int T = 0, H = 0, d = 64, back = 1 << 30, ahead = 1 << 30;
  float scale = 0.f;
  int chunk = 0;
  bool free = false;
};
void attn1d(const Attn1d& a, hipStream_t st);

void swiglu1d(const float* x, int F, int T, float* y, hipStream_t st);

void pad1d(const float* x, int C, int T, int left, int right, bool reflect, float* y, hipStream_t st);

void chan_stats1d(const float* x, const float* a, int C, int T, float* out, hipStream_t st);

struct RvqSearch1d {
  const float* y = nullptr; const float* books = nullptr; const float* half = nullptr; const float* cross = nullptr; int* codes = nullptr;
  int T = 0, Q = 0, V = 0, k = 0, ys = 0;
};
void rvq_search1d(const RvqSearch1d& a, hipStream_t st);

void chan_scale1d(const float* x, const float* s, const float* r, int C, int T, float* y, hipStream_t st);

void gelu1d(const float* x, float* y, int64_t n, hipStream_t st);

}
