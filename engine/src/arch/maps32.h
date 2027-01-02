

#pragma once
#include <hip/hip_runtime.h>
#include <cstdint>

namespace kern {

struct ConvF32Args {
  const float* x = nullptr; int H = 0, W = 0, C = 0;
  const float* w = nullptr;
  const float* bias = nullptr;
  const float* resid = nullptr;
  float* y = nullptr; int Ho = 0, Wo = 0, Cout = 0;
  int k = 3, stride = 1, pad = 1;
  int replicate = 0, relu = 0;
  int relu_in = 0;
  const float* resid2 = nullptr;

  int tile = 0;
  int wgps = 0;
};
void conv_f32(const ConvF32Args& a, hipStream_t st);
namespace hip { void conv_f32(const ConvF32Args& a, hipStream_t st); }

void gemv_f32(const float* x, int64_t ldx, const float* w, const float* bias, float* y, int64_t ldy, int M, int N, int K, bool add, hipStream_t st);
namespace hip { void gemv_f32(const float* x, int64_t ldx, const float* w, const float* bias, float* y, int64_t ldy, int M, int N, int K, bool add, hipStream_t st); }

struct ResizeF32Args {
  const float* x = nullptr; int H = 0, W = 0, C = 0;
  float* y = nullptr; int Ho = 0, Wo = 0;
  int align = 1;
};
void resize_f32(const ResizeF32Args& a, hipStream_t st);

struct NormF32Args {
  const float* x = nullptr; int64_t ldx = 0;
  int M = 0, D = 0;
  const float *w = nullptr, *b = nullptr; float eps = 1e-5f;
  float* y = nullptr; int64_t ldy = 0;
};
void layernorm_f32(const NormF32Args& a, hipStream_t st);

struct GroupNormF32Args {
  const float* x = nullptr; int64_t P = 0; int C = 0, Cp = 0, G = 1;
  const float *w = nullptr, *b = nullptr; float eps = 1e-5f;
  int relu = 0;
  float* y = nullptr;
  double* sums = nullptr;
  static int64_t sums_of(int64_t P) { return (P + 255) / 256 + 1; }
};
void groupnorm_f32(const GroupNormF32Args& a, hipStream_t st);

void ray_points(const float* xy, int64_t sx, const float* z, int64_t sz, float most, int64_t n, float* q, hipStream_t st);

void world_points(float* q, const float (&c)[12], float k, int64_t n, float* depth, hipStream_t st);

void sigmoid_f32(const float* x, int64_t s, int64_t n, float* y, hipStream_t st);

void append_uv_f32(const float* x, int H, int W, int C, int Cx, const float* u, const float* v, float* y, int Cy, hipStream_t st);

void ada_f32(const float* t, const float* m, int M, int D, float eps, float* y, hipStream_t st);

struct AttnF32Args {
  const float *q = nullptr, *k = nullptr, *v = nullptr; int64_t ldq = 0, ldk = 0;
  int M = 0, n = 0, H = 0, D = 0;
  const int* hi = nullptr;
  float* y = nullptr; int64_t ldy = 0;
};
void attention_f32(const AttnF32Args& a, hipStream_t st);

void add_f32(const float* a, const float* b, float* y, int64_t n, hipStream_t st);

struct CopyRowsArgs {
  const float* x = nullptr; int64_t ldx = 0, bx = 0;
  float* y = nullptr; int64_t ldy = 0, by = 0;
  int n = 0, r = 0, D = 0;
};
void copy_rows(const CopyRowsArgs& a, hipStream_t st);
namespace hip { void copy_rows(const CopyRowsArgs& a, hipStream_t st); }

}
