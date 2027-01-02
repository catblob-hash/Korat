

#pragma once
#include "arch/kernels.h"

namespace kern {

struct MoeArrays { uint8_t *w1 = nullptr, *w2 = nullptr, *s1 = nullptr, *s2 = nullptr; };

struct MoePassA {

  const int* idx = nullptr;
  const uint8_t* const* at = nullptr;
  MoeArrays arr;
  int M = 0, k = 0, E = 0, H = 0, I = 0;
  DT wt = DT::I8, xt = DT::BF16; int gs = 0;
  bool capped = false;
  int turn = 0;

  const void* x = nullptr; const float* sx = nullptr;
  const float* w = nullptr;
  const float *src = nullptr, *g = nullptr;
  float* out = nullptr; bool init = false;
  bool free = false;

  uint8_t *host = nullptr, *dev = nullptr; size_t room = 0;
};

struct MoePack { int64_t dn = 0, sgu = 0, sdn = 0, bytes = 0; int64_t n1 = 0, n2 = 0, m1 = 0, m2 = 0; };

bool moe_pass_ok(DT wt, DT xt, int gs, int H, int I, int k, bool capped);
size_t moe_pass_room(int M, int k, int E);

size_t moe_pass_memory(const MoePassA& a);
void moe_pass(const MoePassA& a, hipStream_t st);
MoePack moe_pack_plan(DT wt, DT xt, int gs, int H, int I, bool capped);

void moe_pack(const void* w, const float* s, const uint8_t* ws, DT wt, DT xt, int gs, int N, int K, bool down, void* dw, float* ds, hipStream_t st);

struct MoeBlocksA {
  const int* idx = nullptr; const uint8_t* const* at = nullptr;
  int M = 0, k = 0, E = 0, H = 0, I = 0;
  int fg = 0, fd = 0; int64_t dn = 0;
  bool capped = false;
  const uint8_t* x = nullptr;
  const float *w = nullptr, *src = nullptr, *g = nullptr;
  float* out = nullptr; bool init = false;
  uint8_t *host = nullptr, *dev = nullptr; size_t room = 0;
  int bits = 8;
};
bool moe_blocks_ok(int fg, int fd, int H, int I, int k);
bool moe_blocks(const MoeBlocksA& a, hipStream_t st);
size_t moe_blocks_memory(int M, int k, int H, int I, int bits);

namespace hip {
void moe_pass(const MoePassA& a, hipStream_t st);
}
}
