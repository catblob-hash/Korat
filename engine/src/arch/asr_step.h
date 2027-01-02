

#pragma once
#include "arch/llm_kernels.h"

namespace kern {

struct LnRows {
  float* x = nullptr; int64_t ldx = 0; const float* add = nullptr;
  const float* w = nullptr; const float* b = nullptr; float eps = 1e-5f;
  int M = 0, H = 0;
  void* y = nullptr; int64_t ldy = 0; bool y32 = false;
};
void ln_rows(const LnRows& a, hipStream_t st);

struct ActRows {
  const float* x = nullptr; int64_t ldx = 0; const float* b = nullptr; Act fn = Act::None;
  int M = 0, N = 0;
  bf16_t* y = nullptr; int64_t ldy = 0;
  float levels = 0.f;
};
void act_rows(const ActRows& a, hipStream_t st);

struct PickRow { int lo = 0, hi = 0, a = 0, b = 0, bias = -1, probe = -1; };
struct Picked { int first = -1; float vfirst = 0; int second = -1; float vsecond = 0, lse_second = 0, lse_all = 0, vprobe = 0; int pad = 0; };
static_assert(sizeof(PickRow) == 24 && sizeof(Picked) == 32);
struct PickRows {
  const float* x = nullptr; int64_t ldx = 0; int n = 0, V = 0;
  const float* bias = nullptr;
  const PickRow* row = nullptr; Picked* out = nullptr;
};
void pick_rows(const PickRows& a, hipStream_t st);

struct CrossWeights {
  const bf16_t* q = nullptr; int64_t ldq = 0; int M = 0, D = 0;
  KvPages kv; const int* slot = nullptr; int len = 0;
  const int* pick = nullptr; int n = 0; float scale = 0;
  float* out = nullptr;
};
void cross_weights(const CrossWeights& a, hipStream_t st);

bool seg_x_ln_rows(SegX& x, const LnRows& a);
bool seg_x_act_rows(SegX& x, const ActRows& a);
bool seg_x_pick_rows(SegX& x, const PickRows& a);

namespace hip {
void ln_rows(const LnRows& a, hipStream_t st);
void act_rows(const ActRows& a, hipStream_t st);
void pick_rows(const PickRows& a, hipStream_t st);
}

}
