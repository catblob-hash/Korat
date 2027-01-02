

#pragma once
#include "arch/llm_dims.h"

namespace kern {

struct MlaCacheA {
  const float* x = nullptr; int64_t ld = 0;
  int M = 0, DV = 0, rot = 0;
  const float* w = nullptr; float eps = 1e-6f;
  const float* cs = nullptr;
  bool pairs = true;
  const int* slot = nullptr; const int* pos = nullptr;
  KvPages kv;
};
bool mla_cache_ok(int DV, int rot);
void mla_cache(const MlaCacheA& a, hipStream_t st);

struct MlaRopeA {
  const bf16_t* x = nullptr; int64_t ldx = 0;
  int M = 0, heads = 0, nope = 0, rot = 0;
  const float* cs = nullptr; bool pairs = true;
  bf16_t* out = nullptr; int64_t ldo = 0; int ohs = 0, oat = 0;
};
void mla_rope(const MlaRopeA& a, hipStream_t st);

struct MlaHeadA {
  bool up = false;
  const bf16_t* x = nullptr; int64_t ldx = 0; int xhs = 0;
  int M = 0, heads = 0;
  const void* w = nullptr; int nope = 0, v = 0, DV = 0;
  DT wt = DT::BF16; const float* sw = nullptr;
  bf16_t* out = nullptr; int64_t ldo = 0; int ohs = 0;
  const bf16_t* gate = nullptr; int64_t ldg = 0;
};
bool mla_head_ok(const MlaHeadA& a);
void mla_head(const MlaHeadA& a, hipStream_t st);

struct MlaAttA {
  const bf16_t* q = nullptr; int64_t ldq = 0;
  KvPages kv; const int* slot = nullptr; const int* len = nullptr;
  int items = 0, heads = 0, DV = 0, rot = 0, max_len = 0;
  float scale = 0.f;
  bf16_t* out = nullptr; int64_t ldo = 0;
  float* scratch = nullptr;
  int ns = 1, ppw = 1;
};
bool mla_att_ok(int DV, int rot);
size_t mla_att_scratch(int items, int heads, int DV, int ns);
void mla_att(const MlaAttA& a, hipStream_t st);

struct MlaExpandA {
  KvPages kv; int slot = 0, T = 0;
  const void* w = nullptr; int heads = 0, nope = 0, rot = 0, v = 0, DV = 0;
  DT wt = DT::BF16; const float* sw = nullptr;
  int h0 = 0;
  bf16_t* k = nullptr; bf16_t* v_out = nullptr;
  float kf = 1.f;
};
bool mla_expand_ok(const MlaExpandA& a);
void mla_expand(const MlaExpandA& a, hipStream_t st);

struct RouteSigA {
  const float* logits = nullptr; const float* bias = nullptr;
  int M = 0, E = 0, k = 0, groups = 1, keep = 1;
  bool renorm = true; float scale = 1.f;
  int* idx = nullptr; float* w = nullptr;
};
bool moe_route_sig_ok(int E, int k, int groups);
void moe_route_sig(const RouteSigA& a, hipStream_t st);

bool seg_x_mla_cache(SegX& x, const MlaCacheA& a);
bool seg_x_mla_rope(SegX& x, const MlaRopeA& a);
bool seg_x_mla_head(SegX& x, const MlaHeadA& a);
bool seg_x_mla_att(SegX& x, const MlaAttA& a);
bool seg_x_mla_merge(SegX& x, const MlaAttA& a);
bool seg_x_route_sig(SegX& x, const RouteSigA& a);
bool seg_x_mla_copy(SegX& x, const float* s, float* d, int64_t n);

bool seg_x_combine(SegX& x, const float* y, const float* yb, const uint8_t* sel, const float* w, int M, int k, int H, float* out, bool init);

bool moe_combine_any(const float* y, const float* yb, const uint8_t* sel, const float* w, int M, int k, int H, float* out, bool init, hipStream_t st);

struct MoeG4A {
  const MoeEntry* ents = nullptr; int ne = 0;
  const bf16_t* x = nullptr; int64_t ldx = 0;
  int N = 0, K = 0; bool swiglu = false;
  void* out = nullptr; int64_t ldo = 0;
};
bool moe_gemv_g4(const MoeG4A& a, hipStream_t st);
bool seg_x_moe_g4(SegX& x, const MoeG4A& a);

bool dequant_g4(const uint8_t* q, const float* s, int N, int K, int gs, bf16_t* out, int max_wg, hipStream_t st);

bool dequant_g4_frag_ok(int N, int K, int gs);
void dequant_g4_frag(const uint8_t* q, const float* s, int N, int K, bf16_t* out, int max_wg, hipStream_t st);

void mla_copy(const float* x, float* y, int64_t n, hipStream_t st);

namespace hip {
void mla_copy(const float* x, float* y, int64_t n, hipStream_t st);
void mla_cache(const MlaCacheA& a, hipStream_t st);
void mla_rope(const MlaRopeA& a, hipStream_t st);
void mla_head(const MlaHeadA& a, hipStream_t st);
void mla_att(const MlaAttA& a, hipStream_t st);
void mla_expand(const MlaExpandA& a, hipStream_t st);
void moe_route_sig(const RouteSigA& a, hipStream_t st);
}

}
