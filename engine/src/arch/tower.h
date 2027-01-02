

#pragma once
#include "arch/kernels.h"

namespace kern {

struct Clip { float lo = -INFINITY, hi = INFINITY; bool on() const { return lo > -INFINITY || hi < INFINITY; } bool operator==(const Clip& o) const { return lo == o.lo && hi == o.hi; } };

struct TowerTurn {
  const bf16_t* x = nullptr; int64_t ldx = 0; int M = 0, heads = 0, d = 0;
  const float* qw = nullptr; const float* kw = nullptr; float eps = 1e-6f;
  Clip cq, ck, cv;
  const float* cs = nullptr;
  bf16_t* q = nullptr; int64_t ldq = 0; bf16_t* k = nullptr; int64_t ldk = 0;
  bf16_t* vt = nullptr; int64_t vds = 0;
};
constexpr bool tower_turn_ok(int d, bool norm) { return d == 72 || (d == 64 && norm); }
void tower_turn(const TowerTurn& a, hipStream_t st);

struct TowerStep {
  float* x = nullptr; int64_t ldx = 0; int M = 0, C = 0;
  const float* y = nullptr; int64_t ldy = 0; const float* w2 = nullptr; Clip cy;
  const float* wo = nullptr;
  const float* w1 = nullptr; Clip cz; bf16_t* z = nullptr; int64_t ldz = 0; Layout ol = Layout::Rows;
  float eps = 1e-6f;
  int run = 0, waves = 0;
};
void tower_step(const TowerStep& a, hipStream_t st);

struct ClipArgs { const bf16_t* x = nullptr; bf16_t* y = nullptr; int64_t n = 0; Clip c1, c2; bool silu = false; };
void clip_values(const ClipArgs& a, hipStream_t st);

struct GluClip {
  const bf16_t* x = nullptr; int64_t ldx = 0; int M = 0, F = 0;
  Clip cg, cu, cy;
  bf16_t* y = nullptr; int64_t ldy = 0; Layout ol = Layout::Rows;
  int run = 0, waves = 0;
};
void glu_clip(const GluClip& a, hipStream_t st);

struct PoolRows {
  const float* x = nullptr; int64_t ldx = 0; int M = 0, n = 0, C = 0;
  float s = 1.f; const float* b = nullptr; const float* g = nullptr;
  bool norm = false; float eps = 1e-6f;
  void* y = nullptr; int64_t ldy = 0; bool y32 = false;
};
void pool_rows(const PoolRows& a, hipStream_t st);

void norm_relu(const float* x, const float* w, float* y, int M, int C, float eps, hipStream_t st);

struct LocalAtt {
  const bf16_t* x = nullptr; int64_t ldx = 0; int M = 0, heads = 0, past = 11;
  Clip cq, ck, cv;
  const float* f = nullptr; float sk = 1.f; const float* r = nullptr; float cap = 50.f;
  Clip co;
  bf16_t* o = nullptr; int64_t ldo = 0; Layout ol = Layout::Rows;
};
constexpr int kLocalPast = 11;
void local_att(const LocalAtt& a, hipStream_t st);

struct UsmConv {
  const bf16_t* x = nullptr; int64_t ldx = 0; int M = 0, C = 0;
  Clip c1, c2;
  const float* w = nullptr; const float* nw = nullptr; float eps = 1e-6f;
  bf16_t* y = nullptr; int64_t ldy = 0; Layout ol = Layout::Rows;
};
constexpr int kUsmTaps = 5;
void usm_conv(const UsmConv& a, hipStream_t st);

namespace hip {
void tower_turn(const TowerTurn& a, hipStream_t st);
void tower_step(const TowerStep& a, hipStream_t st);
void clip_values(const ClipArgs& a, hipStream_t st);
void glu_clip(const GluClip& a, hipStream_t st);
void pool_rows(const PoolRows& a, hipStream_t st);
void norm_relu(const float* x, const float* w, float* y, int M, int C, float eps, hipStream_t st);
void local_att(const LocalAtt& a, hipStream_t st);
void usm_conv(const UsmConv& a, hipStream_t st);
}

}
