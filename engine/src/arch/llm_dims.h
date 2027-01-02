

#pragma once
#include "arch/llm_kernels.h"

namespace kern {

#ifdef KORAT_NVIDIA
constexpr int kvd_k_at(int D, int j, int d) { return j * D + d; }
constexpr int kvd_v_at(int D, int j, int d) { return j * D + d; }
#else
constexpr int kvd_k_at(int D, int j, int d) {
  return ((j >> 4) * (D >> 4) + (d >> 4)) * 256 + ((j & 15) + ((d >> 3) & 1) * 16) * 8 + (d & 7);
}
constexpr int kvd_v_at(int D, int j, int d) {
  return ((j >> 4) * (D >> 4) + (d >> 4)) * 256 + ((d & 15) + ((j >> 3) & 1) * 16) * 8 + (j & 7);
}
#endif
bool llm_dim_ok(int D);

struct QkvD {
  const bf16_t* x = nullptr;
  const float* xf = nullptr; const float* bias = nullptr;
  int64_t ld = 0;
  int M = 0, heads = 0, kv_heads = 0, D = 0, rot = 0;
  const float* qw = nullptr; const float* kw = nullptr;
  float eps = 1e-6f;
  const float* cs = nullptr;
  const int* slot = nullptr; const int* pos = nullptr;
  bf16_t* q_out = nullptr; int64_t ldq = 0;
  KvPages kv;
};
void qkv_cache_d(const QkvD& a, hipStream_t st);

struct AttnPreD {
  const bf16_t* q = nullptr; int64_t ldq = 0;
  KvPages kv; int slot = 0;
  int start = 0, n = 0, heads = 0, D = 0;
  float scale = 0.f;
  bf16_t* out = nullptr; int64_t ldo = 0;
  int qt = 0, nw = 0;
};

bool attn_ring_d_has(int D, int qt);
bool attn_ring_d_ok(const AttnPreD& a);
int attn_ring_d_waves(int D, int qt);
void attn_prefill_d(const AttnPreD& a, hipStream_t st);

struct AttnDecD {
  const bf16_t* q = nullptr; int64_t ldq = 0;
  KvPages kv;
  const int* slot = nullptr; const int* len = nullptr;
  int items = 0, heads = 0, D = 0, max_len = 0;
  float scale = 0.f;
  bf16_t* out = nullptr; int64_t ldo = 0;
  float* scratch = nullptr;
  int ns = 1, ppw = 1;
};
size_t attn_dec_d_scratch(int items, int heads, int D, int ns);
void attn_decode_d(const AttnDecD& a, hipStream_t st);

void gather_rows_d(const void* src, void* dst, const int* idx, int n, int64_t rb, hipStream_t st);
void scatter_i32_d(int* dst, const int* idx, const int* val, int n, hipStream_t st);

bool seg_x_qkv_d(SegX& x, const QkvD& a);
bool seg_x_attn_d(SegX& x, const AttnDecD& a);
bool seg_x_attn_merge_d(SegX& x, const AttnDecD& a);

namespace hip {
void qkv_cache_d(const QkvD& a, hipStream_t st);
void attn_prefill_d(const AttnPreD& a, hipStream_t st);
void attn_decode_d(const AttnDecD& a, hipStream_t st);
}

}
