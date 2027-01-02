

#pragma once
#include "arch/llm_dims.h"

namespace kern {

constexpr int DASH_D = 128, DASH_BLOCK = 32, DASH_BEST = 16, DASH_KEEP = 12;

struct DashRowsA {
  const bf16_t* x = nullptr; int64_t ldx = 0;
  int M = 0;
  const float* w = nullptr;
  float eps = 1e-6f;
  const float* cs = nullptr;
  bf16_t* q_out = nullptr; bf16_t* k_out = nullptr;
  bf16_t* tail = nullptr; const int* t = nullptr;
};
void dash_rows(const DashRowsA& a, hipStream_t st);

constexpr int DASH_TILE = 16, DASH_TILE_BYTES = 8192;
constexpr int dash_key_at(int b, int d, bool lo) { return ((b >> 4) * 16 + (d >> 4) + (lo ? 8 : 0)) * 256 + ((b & 15) + ((d >> 3) & 1) * 16) * 8 + (d & 7); }

struct DashKeysA {
  const bf16_t* k = nullptr;
  const bf16_t* tail = nullptr;
  const float* hc = nullptr;
  const int* ent = nullptr; int n = 0;
  bf16_t* keys = nullptr; int64_t per = 0;
};
void dash_keys(const DashKeysA& a, hipStream_t st);

constexpr uint32_t DASH_NEAR = 0x80000000u;
constexpr int dash_cap(int rows, int window) { return rows * DASH_KEEP + (window + 15 + 31) / 32 + 1; }
struct DashChooseA {
  const bf16_t* q = nullptr;
  const bf16_t* keys = nullptr; int64_t per = 0;
  const int* of = nullptr;
  const int* unit = nullptr; int U = 0;
  float scale = 1.f, floor = 1e-4f, rsigma = 1.f;
  int window = 128, cap = 0;
  uint32_t* list = nullptr; float* term = nullptr;
};
void dash_choose(const DashChooseA& a, hipStream_t st);

struct DashAttnA {
  const bf16_t* q = nullptr; int64_t ldq = 0;
  KvPages kv; int heads = 0;
  const int* unit = nullptr; int U = 0;
  int window = 128, cap = 0;
  const uint32_t* list = nullptr; const float* term = nullptr;
  bf16_t* out = nullptr; int64_t ldo = 0;
};
void dash_attn(const DashAttnA& a, hipStream_t st);

bool seg_x_dash_rows(SegX& x, const DashRowsA& a);
bool seg_x_dash_keys(SegX& x, const DashKeysA& a);
bool seg_x_dash_choose(SegX& x, const DashChooseA& a);
bool seg_x_dash_attn(SegX& x, const DashAttnA& a);

namespace hip {
void dash_rows(const DashRowsA& a, hipStream_t st);
void dash_keys(const DashKeysA& a, hipStream_t st);
void dash_choose(const DashChooseA& a, hipStream_t st);
void dash_attn(const DashAttnA& a, hipStream_t st);
}

}
