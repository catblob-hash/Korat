// Internal to the GGUF kernels (gguf.hip, gguf_gemm_*.hip, gguf_gemv_*.hip): launch arguments and the epilogues.
#pragma once
#include "arch/gguf.h"
#include "kcommon.h"

namespace kern::gg {

// one part through the GEMM / GEMV
struct GmArgs {
  const uint8_t* w = nullptr;  // row 0 of the part
  int64_t rb = 0;
  int type = 0, N = 0, K = 0;
  int xt = 0;                  // 0 bf16, 1 fp16, 2 int8 codes (I8 / I4)
  const void* x = nullptr;
  int64_t ldx = 0;
  const float* xs = nullptr;
  const float* xh = nullptr;
  int M = 0;
  void* out = nullptr;         // column 0 of this part's outputs
  int64_t ldo = 0;
  int mode = 0;                // OutMode
  const float* bias = nullptr; // this part's [N]
  int act = 0;
  const float* gate = nullptr; // glu: fp32 gate values [M][ldg] (column 0 of this part)
  int64_t ldg = 0;
  int glu = 0;                 // 0 off, 1 silu(gate) * v, 2 situ(gate, v)
  int out_f16 = 0;             // glu output type
  const float* rgate = nullptr;  // ResidGateF32: this part's gate [N]
  const float* post = nullptr;   // ResidGateF32: added after the gated sum (GemmOut::post), this part's [N] or null
};

// ResidGateF32 (+ post) on one fp32 output: the rounding of kern::gemm's epilogue (gated sum, then + post)
__device__ __forceinline__ void resid_gate(const GmArgs& a, float* o, int n, float v) {
#pragma clang fp reassociate(off)
  float t = *o;
  t += a.rgate[n] * v;
  if (a.post) t += a.post[n];
  *o = t;
}

__device__ __forceinline__ float act_fn(float v, int act) {
  switch (act) {
    case 1: return gelu_tanh(v);
    case 2: return gelu_erf_nr(v);  // as kern::gemm's epilogue
    case 3: return silu(v);
  }
  return v;
}

__device__ __forceinline__ uint16_t to_f16_bits(float v) {
  const _Float16 h = (_Float16)fminf(65504.f, fmaxf(-65504.f, v));
  uint16_t u;
  __builtin_memcpy(&u, &h, 2);
  return u;
}

// outputs (m, n .. n + cnt - 1)
__device__ __forceinline__ void epi8(const GmArgs& a, int m, int n, const float* v, int cnt) {
  if (a.glu) {
    const float* g = a.gate + (int64_t)m * a.ldg + n;
    uint16_t* o = (uint16_t*)a.out + (int64_t)m * a.ldo + n;
    for (int e = 0; e < cnt; e++) {
      const float r = a.glu == 1 ? silu(g[e]) * v[e] : situ(g[e], v[e]);
      o[e] = a.out_f16 ? to_f16_bits(r) : f2bf(r);
    }
    return;
  }
  float r[8];
  for (int e = 0; e < 8; e++) r[e] = act_fn(v[e] + (a.bias && e < cnt ? a.bias[n + e] : 0.f), a.act);
  switch (a.mode) {
    case (int)OutMode::StoreBF16: {
      bf16_t* o = (bf16_t*)a.out + (int64_t)m * a.ldo + n;
      if (cnt == 8 && ((uintptr_t)o & 15) == 0) store8_bf(o, r);
      else for (int e = 0; e < cnt; e++) o[e] = f2bf(r[e]);
    } break;
    case (int)OutMode::StoreF32: {
      float* o = (float*)a.out + (int64_t)m * a.ldo + n;
      if (cnt == 8 && ((uintptr_t)o & 15) == 0) {
        *(float4*)o = float4{r[0], r[1], r[2], r[3]};
        *(float4*)(o + 4) = float4{r[4], r[5], r[6], r[7]};
      } else {
        for (int e = 0; e < cnt; e++) o[e] = r[e];
      }
    } break;
    case (int)OutMode::AddBF16: {
      bf16_t* o = (bf16_t*)a.out + (int64_t)m * a.ldo + n;
      for (int e = 0; e < cnt; e++) o[e] = f2bf(bf2f(o[e]) + r[e]);
    } break;
    case (int)OutMode::AddF32: {
      float* o = (float*)a.out + (int64_t)m * a.ldo + n;
      for (int e = 0; e < cnt; e++) o[e] += r[e];
    } break;
    case (int)OutMode::ResidGateF32: {
      float* o = (float*)a.out + (int64_t)m * a.ldo + n;
      for (int e = 0; e < cnt; e++) resid_gate(a, o + e, n + e, r[e]);
    } break;
  }
}

// output (m, n) of the GEMV
__device__ __forceinline__ void epi1(const GmArgs& a, int m, int n, float v) {
  if (a.glu) {
    const float g = a.gate[(int64_t)m * a.ldg + n];
    const float r = a.glu == 1 ? silu(g) * v : situ(g, v);
    uint16_t* o = (uint16_t*)a.out + (int64_t)m * a.ldo + n;
    *o = a.out_f16 ? to_f16_bits(r) : f2bf(r);
    return;
  }
  const float r = act_fn(v + (a.bias ? a.bias[n] : 0.f), a.act);
  switch (a.mode) {
    case (int)OutMode::StoreBF16: ((bf16_t*)a.out)[(int64_t)m * a.ldo + n] = f2bf(r); break;
    case (int)OutMode::StoreF32: ((float*)a.out)[(int64_t)m * a.ldo + n] = r; break;
    case (int)OutMode::AddBF16: {
      bf16_t* o = (bf16_t*)a.out + (int64_t)m * a.ldo + n;
      *o = f2bf(bf2f(*o) + r);
    } break;
    case (int)OutMode::AddF32: ((float*)a.out)[(int64_t)m * a.ldo + n] += r; break;
    case (int)OutMode::ResidGateF32: resid_gate(a, (float*)a.out + (int64_t)m * a.ldo + n, n, r); break;
  }
}

// GEMM of one part (gguf_gemm_a/b/c.hip, one group of types each): false if the type is not in that file's group
bool gemm_part_a(const GmArgs& a, hipStream_t st);
bool gemm_part_b(const GmArgs& a, hipStream_t st);
bool gemm_part_c(const GmArgs& a, hipStream_t st);
// GEMV (M <= kGemvMax) of one part (gguf_gemv_a/b/c.hip, same groups)
bool gemv_part_a(const GmArgs& a, hipStream_t st);
bool gemv_part_b(const GmArgs& a, hipStream_t st);
bool gemv_part_c(const GmArgs& a, hipStream_t st);

}  // namespace kern::gg
