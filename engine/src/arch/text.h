
#pragma once
#include "arch/kernels.h"

namespace kern {

constexpr int kSpanRows = 64;
struct SpanSums {
  const float* x = nullptr; int64_t ldx = 0;
  int M = 0, D = 0;
  const int* units = nullptr; int U = 0;
  bool layer_norm = false;
  float eps = 1e-6f;
  float* ms = nullptr;
  float* out = nullptr;
};
void span_sums(const SpanSums& a, hipStream_t st);

struct SpanBest {
  const float* x = nullptr; int64_t ld = 0;
  const int* rows = nullptr; int n = 0;
  float* thr = nullptr;
  int K = 0;
  const int* units = nullptr; int U = 0;
  float* out = nullptr;
};
void row_kth(const SpanBest& a, hipStream_t st);
void span_max(const SpanBest& a, hipStream_t st);

void text_gate(const float* g, const float* p, int64_t ldp, int M, int D, bf16_t* out, hipStream_t st);

namespace hip {
void span_sums(const SpanSums& a, hipStream_t st);
void row_kth(const SpanBest& a, hipStream_t st);
void span_max(const SpanBest& a, hipStream_t st);

void glu_gelu_erf(const float* gu, int64_t ld, int M, int F, void* out, int64_t ldo, bool f16, hipStream_t st);
}

}
