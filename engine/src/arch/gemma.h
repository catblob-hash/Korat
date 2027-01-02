

#pragma once
#include "arch/llm_kernels.h"

namespace kern {

void glu_gelu(const float* gu, int64_t ld, int M, int F, bf16_t* out, int64_t ldo, hipStream_t st);

void post_norm_add(float* x, const float* o, int64_t ldo, const float* w, float s, int M, int H, float eps, hipStream_t st);

struct PleMixA {
  const float* p = nullptr; const bf16_t* e = nullptr; const float* w = nullptr;
  int M = 0, L = 0, D = 0;
  float c = 1.f, g = 1.f, r = 1.f, eps = 1e-6f;
  float* out = nullptr;
};
void ple_mix(const PleMixA& a, hipStream_t st);
void ple_gate_gelu(const float* g, int64_t ldg, const float* p, int64_t ldp, int M, int D, bf16_t* out, int64_t ldo, hipStream_t st);

void rms_rows(const float* x, const float* w, int M, int H, float eps, bf16_t* y, hipStream_t st);

void norm_add_rows(const float* a, const float* wa, const float* b, const float* wb, int M, int H, float eps, float* out, hipStream_t st);

void rows_scaled(const bf16_t* x, const float* s, int M, int N, float* y, hipStream_t st);

void combine_scaled(const float* y, const float* w, const float* c, int M, int k, int H, float* out, hipStream_t st);

void soft_cap(float* l, int64_t ld, int M, int V, float c, hipStream_t st);

bool seg_x_soft_cap(SegX& x, float* l, int64_t ld, int M, int V, float c);
bool seg_x_rows_scaled(SegX& x, const bf16_t* in, const float* s, int M, int N, float* y);
bool seg_x_post_norm_add(SegX& x, float* r, const float* o, const float* w, float s, int M, int H, float eps);
bool seg_x_ple_mix(SegX& x, const PleMixA& a);
bool seg_x_ple_gate(SegX& x, const float* g, const float* p, int64_t ldp, int M, int D, bf16_t* out);
bool seg_x_combine_scaled(SegX& x, const float* y, const float* w, const float* c, int M, int k, int H, float* out);
bool seg_x_rms_rows(SegX& x, const float* in, const float* w, int M, int H, float eps, bf16_t* y);
bool seg_x_norm_add_rows(SegX& x, const float* a, const float* wa, const float* b, const float* wb, int M, int H, float eps, float* out);

namespace hip {
void glu_gelu(const float* gu, int64_t ld, int M, int F, bf16_t* out, int64_t ldo, hipStream_t st);
void post_norm_add(float* x, const float* o, int64_t ldo, const float* w, float s, int M, int H, float eps, hipStream_t st);
void ple_mix(const PleMixA& a, hipStream_t st);
void ple_gate_gelu(const float* g, int64_t ldg, const float* p, int64_t ldp, int M, int D, bf16_t* out, int64_t ldo, hipStream_t st);
void rms_rows(const float* x, const float* w, int M, int H, float eps, bf16_t* y, hipStream_t st);
void norm_add_rows(const float* a, const float* wa, const float* b, const float* wb, int M, int H, float eps, float* out, hipStream_t st);
void rows_scaled(const bf16_t* x, const float* s, int M, int N, float* y, hipStream_t st);
void combine_scaled(const float* y, const float* w, const float* c, int M, int k, int H, float* out, hipStream_t st);
void soft_cap(float* l, int64_t ld, int M, int V, float c, hipStream_t st);
}

}
