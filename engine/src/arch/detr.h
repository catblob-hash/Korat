

#pragma once
#include <hip/hip_runtime.h>
#include <cstdint>
#include "arch/layout.h"

typedef uint16_t bf16_t;

namespace kern {

struct AttnBiasArgs {
  const bf16_t* q = nullptr; int64_t q_ts = 0, q_hs = 0;
  const bf16_t* k = nullptr; const bf16_t* v = nullptr;
  int64_t k_ts = 0, k_hs = 0, v_ts = 0, v_hs = 0;
  int Mq = 0, Mk = 0, heads = 0, d = 0;
  float scale = 1.f;
  const bf16_t* by = nullptr; const bf16_t* bx = nullptr;
  int kh = 0, kw = 0, q0 = 0;
  int64_t ldb = 0;
  bf16_t* o = nullptr; int64_t o_ts = 0, o_hs = 0;
};
constexpr int kBiasSide = 160;
void attention_bias(const AttnBiasArgs& a, hipStream_t st);

struct AttnNarrowArgs {
  const bf16_t *q = nullptr, *k = nullptr, *v = nullptr;
  int64_t q_ld = 0, k_ld = 0, v_ld = 0;
  int qc = 0, kc = 0, vc = 0;
  int Mq = 0, Mk = 0, heads = 0, d = 0;
  const bf16_t* by = nullptr; const bf16_t* bx = nullptr;
  int kh = 0, kw = 0, q0 = 0;
  int64_t ldb = 0;
  bf16_t* o = nullptr; int64_t o_ts = 0;
};

struct NarrowPlan { int qt = 0, nw = 0, wgps = 0; bool free = false; };
bool attention_narrow_ok(const AttnNarrowArgs& a);
constexpr int narrow_waves(int qt, bool bias) { return bias ? 2 : qt == 1 ? 16 : qt == 2 ? 20 : 18; }
void attention_narrow(const AttnNarrowArgs& a, const NarrowPlan& p, hipStream_t st);

struct NormRowsArgs {
  const float* x = nullptr; int64_t ldx = 0;
  const bf16_t* x16 = nullptr;
  int M = 0, D = 0;
  const float* w = nullptr; const float* b = nullptr; float eps = 1e-5f;
  const int* idx = nullptr;
  const bf16_t* add = nullptr; int64_t lda = 0;
  const float* add32 = nullptr;
  bool gelu = false;
  const bf16_t* pos = nullptr; const float* pos32 = nullptr; int64_t ldp = 0;
  float* z = nullptr; int64_t ldz = 0;
  bf16_t* y = nullptr; int64_t ldy = 0;
  bf16_t* yp = nullptr; int64_t ldyp = 0;
};
void norm_rows(const NormRowsArgs& a, hipStream_t st);

struct BoxStepArgs {
  float* box = nullptr;
  const bf16_t* d = nullptr; int64_t ld = 0;
  int Q = 0;
  bf16_t* sine = nullptr; int64_t lds = 0;
  bf16_t* dy = nullptr; bf16_t* dx = nullptr;
  int kh = 0, kw = 0, ldd = 0;
};
void box_step(const BoxStepArgs& a, hipStream_t st);

struct PyramidArgs {
  const void* x = nullptr; int64_t ldx = 0; bool x32 = false;
  int H = 0, W = 0, C = 0, u = 1;
  const float* sc = nullptr; const float* sh = nullptr;
  const bf16_t* add = nullptr;
  bf16_t* y = nullptr;
};
void pyramid_step(const PyramidArgs& a, hipStream_t st);

struct MaskArgs {
  const float* x = nullptr; int64_t ldx = 0;
  int H = 0, W = 0, c = 0, Ho = 0, Wo = 0;
  float at = 0.f;
  uint8_t* y = nullptr; float* yf = nullptr;
  int n = 1;
};
constexpr int64_t mask_bytes(int Ho, int Wo) { return ((int64_t)Ho * Wo + 3) / 4 * 4; }
void mask_resize(const MaskArgs& a, hipStream_t st);

struct RopeMapArgs {
  bf16_t* x = nullptr; int64_t ldx = 0;
  int64_t M = 0; int D = 0, copies = 1;
  const float* cs = nullptr;
  int H = 0, W = 0;
};
void rope_map(const RopeMapArgs& a, hipStream_t st);

struct MemoryRowsArgs {
  struct Map { const bf16_t* x; const float* when; };
  bf16_t* in = nullptr; bf16_t* raw = nullptr;
  const bf16_t* pos = nullptr;
  int n = 0, M = 0;
  Map map[16];
};
constexpr int kMemoryMaps = 16;
void memory_rows(const MemoryRowsArgs& a, hipStream_t st);

struct KvMapArgs {
  enum Kind { Queries = 1, Keys = 2, Values = 3 };
  struct Part { const bf16_t* x; const bf16_t* w; const float* b; void* out; Kind kind; };
  Part part[3];
  int parts = 0;
  const float* cs = nullptr; int H = 0, W = 0;
  int objects = 1; int64_t x_obj = 0, q_obj = 0;
  int64_t ldx = 0, ldo = 0;
  int M = 0, turned = 0, K = 0;
};
bool kv_map_ok(const KvMapArgs& a);
void kv_map(const KvMapArgs& a, hipStream_t st);

struct MemoryMaskArgs {
  const float* x = nullptr;
  int n = 1, c = 0, S = 0, T = 0, N = 0;
  bool hard = false;
  float cap = 1e30f;
  float scale = 20.f, bias = -10.f;
  bf16_t* y = nullptr;
};
void memory_mask(const MemoryMaskArgs& a, hipStream_t st);

struct MaskAreasArgs {
  const float* x = nullptr;
  int n = 0, S = 0, N = 0;
  uint32_t* area = nullptr;
};
constexpr int kAreaMaps = 128;
void mask_areas(const MaskAreasArgs& a, hipStream_t st);

struct SmallConvArgs {
  const bf16_t* x = nullptr;
  int H = 0, W = 0, C = 0, Co = 0, Cp = 0;
  const bf16_t* w = nullptr;
  const float *b = nullptr, *lw = nullptr, *lb = nullptr; float eps = 1e-6f;
  bf16_t* y = nullptr;
};
void small_conv(const SmallConvArgs& a, hipStream_t st);

}
