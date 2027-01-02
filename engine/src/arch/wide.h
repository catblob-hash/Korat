

#pragma once
#include "arch/llm_kernels.h"

namespace kern {

struct GateRowsA {
  bf16_t* x = nullptr; int64_t ldx = 0;
  const bf16_t* g = nullptr; int64_t ldg = 0;
  int M = 0, N = 0, span = 1;
  bool softplus = false;
};
void gate_rows(const GateRowsA& a, hipStream_t st);

struct GluRowsA {
  const float* gu = nullptr; int64_t ld = 0;
  const float* up = nullptr;
  int M = 0, F = 0;
  bool erf = false; float limit = 0.f;
  bf16_t* out = nullptr; int64_t ldo = 0;
};
void glu_rows(const GluRowsA& a, hipStream_t st);

struct TurnRowsA {
  bf16_t* x = nullptr; int64_t ldx = 0;
  int M = 0, heads = 0, D = 0, P = 0;
  const float* cs = nullptr;
};
void turn_rows(const TurnRowsA& a, hipStream_t st);

void sum_experts(const float* y, const float* w, int M, int k, int H, float* out, bool init, hipStream_t st);

bool seg_x_gate_rows(SegX& x, const GateRowsA& a);
bool seg_x_glu_rows(SegX& x, const GluRowsA& a);
bool seg_x_turn_rows(SegX& x, const TurnRowsA& a);
bool seg_x_sum_experts(SegX& x, const float* y, const float* w, int M, int k, int H, float* out, bool init);

namespace hip {
void gate_rows(const GateRowsA& a, hipStream_t st);
void glu_rows(const GluRowsA& a, hipStream_t st);
void turn_rows(const TurnRowsA& a, hipStream_t st);
void sum_experts(const float* y, const float* w, int M, int k, int H, float* out, bool init, hipStream_t st);
}

}
