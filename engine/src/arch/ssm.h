

#pragma once
#include "arch/layout.h"
#include "arch/llm_kernels.h"

namespace kern {

struct SsmDims {
  int H = 0, P = 0, N = 0, G = 1;
  constexpr int D() const { return H * P; }
  constexpr int C() const { return H * P + 2 * G * N; }
  constexpr int row() const { return 2 * H * P + 2 * G * N + H; }
  constexpr int64_t state() const { return (int64_t)H * P * N; }
};
bool ssm_dims_ok(const SsmDims& d);

struct SsmStepA {
  SsmDims d;
  const bf16_t* x = nullptr; int64_t ldx = 0;
  const float* conv = nullptr; const float* head = nullptr;
  bf16_t* ring = nullptr; float* state = nullptr;
  const int* slot = nullptr; const int* pos = nullptr;
  int slot0 = 0;
  int M = 0;
  bf16_t* y = nullptr;
};
void ssm_step(const SsmStepA& a, hipStream_t st);

KORAT_HD constexpr int ssm_gate_parts(int D, int groups) {
  int g = groups > 0 ? groups : 1;
  while (groups <= 0 && D / g > 2048 && D % (16 * g) == 0) g *= 2;
  return D < 8 || D % g || D / g % 8 || D / g > 2048 ? 0 : g;
}
struct SsmGateA {
  const bf16_t* y = nullptr; int64_t ldy = 0;
  const bf16_t* z = nullptr; int64_t ldz = 0;
  int M = 0, D = 0;
  int groups = 0;
  const float* w = nullptr; float eps = 1e-5f;
  bf16_t* out = nullptr; int64_t ldo = 0;
  Layout ol = Layout::Rows; int or0 = 0;
  float inv = 0.f;
};
void ssm_gate(const SsmGateA& a, hipStream_t st);

struct SsmRunA {
  SsmDims d;
  const bf16_t* x = nullptr; int64_t ldx = 0; int n = 0, start = 0;
  const float* conv = nullptr; const float* head = nullptr;
  bf16_t* ring = nullptr; float* state = nullptr;
  void* scr = nullptr;
  bf16_t* y = nullptr; int64_t ldy = 0;
};

struct SsmScr {
  int64_t b, c, k, f, bytes;
  constexpr SsmScr(const SsmDims& d, int n)
      : b(0), c((int64_t)((n + 15) / 16) * d.G * d.N * 32), k(2 * c), f(k + (int64_t)((n + 15) / 16) * d.H * 512), bytes(f + (int64_t)((n + 15) / 16) * d.H * 128) {}
};
inline size_t ssm_scratch(const SsmDims& d, int n) { return (size_t)SsmScr(d, n).bytes; }
void ssm_prep(const SsmRunA& a, hipStream_t st);
void ssm_scan(const SsmRunA& a, hipStream_t st);

struct Relu2A {
  const float* x = nullptr; int64_t ldx = 0;
  int M = 0, N = 0;
  bf16_t* out = nullptr; int64_t ldo = 0;
};
void relu2_rows(const Relu2A& a, hipStream_t st);

bool seg_x_ssm_step(SegX& x, const SsmStepA& a);
bool seg_x_ssm_gate(SegX& x, const SsmGateA& a);
bool seg_x_relu2_rows(SegX& x, const Relu2A& a);

namespace hip {
void ssm_step(const SsmStepA& a, hipStream_t st);
void ssm_gate(const SsmGateA& a, hipStream_t st);
void ssm_prep(const SsmRunA& a, hipStream_t st);
void ssm_scan(const SsmRunA& a, hipStream_t st);
void relu2_rows(const Relu2A& a, hipStream_t st);
}

}
