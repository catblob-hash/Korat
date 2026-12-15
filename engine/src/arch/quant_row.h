// One activation row of the per-row quant kernel (quant.hip k_quant): load, normalisation prologue, grouped
// regular-Hadamard rotation. Shared by k_quant and the persistent decode segments (llm_seg.hip), so both compute the
// same bits. Thread layout: 256 threads per row, 16 contiguous elements per thread per 4096-wide pass.
#pragma once
#include "kcommon.h"
#include "kernels.h"

namespace kern {
namespace qrow {

constexpr int NTH = 256;
constexpr int PER = 16;
constexpr int PASS = NTH * PER;  // 4096
constexpr int MAXP = 4;          // K <= 16384
constexpr int MAXP_BIG = 7;      // K <= 28672 (activations only)
constexpr int MAXP_HUGE = 13;    // K <= 53248 (activations only; plain bf16 / fp32 rows: Ideogram's text features)

__device__ __forceinline__ void h4_inthread(float* v, int stride) {
  // apply H4 along the in-thread digit with the given stride (1 or 4) for all 16 values
#pragma unroll
  for (int base = 0; base < 16; base++) {
    if ((base / stride) % 4 != 0) continue;
    const float x0 = v[base], x1 = v[base + stride], x2 = v[base + 2 * stride], x3 = v[base + 3 * stride];
    const float s = x0 + x1 + x2 + x3;
    v[base] = s - 2.f * x3;
    v[base + stride] = s - 2.f * x2;
    v[base + 2 * stride] = s - 2.f * x1;
    v[base + 3 * stride] = s - 2.f * x0;
  }
}

template <int M1, int M2, int M3>
__device__ __forceinline__ void h4_crosslane(float* v) {
#pragma unroll
  for (int e = 0; e < 16; e++) {
    const float x = v[e];
    const float a = x + xor16<M1>(x);
    const float s = a + xor16<M2>(a);
    v[e] = s - 2.f * xor16<M3>(x);
  }
}

// group: 16 -> digits d0,d1 ; 64 -> + d2 ; 256 -> + d3
template <int G>
__device__ __forceinline__ void hadamard(float* v) {
  h4_inthread(v, 1);
  h4_inthread(v, 4);
  if constexpr (G >= 64) h4_crosslane<1, 2, 3>(v);
  if constexpr (G >= 256) h4_crosslane<4, 8, 12>(v);
  constexpr float norm = G == 16 ? 0.25f : (G == 64 ? 0.125f : 0.0625f);
#pragma unroll
  for (int e = 0; e < 16; e++) v[e] *= norm;
}

// load row `row` of a.x and apply the normalisation prologue of PRO (k_quant up to the optional copies)
template <Pro PRO, int NP>
__device__ __forceinline__ void load_norm(const QuantArgs& a, int row, int t, int np, float (&v)[NP][PER], float* red) {
  // ---- load ----
#pragma unroll
  for (int p = 0; p < NP; p++) {
    if (p >= np) break;
    const int k = p * PASS + t * PER;
    if (k < a.K) {
      if constexpr (PRO == Pro::BF16) {
        const bf16_t* x = (const bf16_t*)a.x + (int64_t)row * a.ldx + k;
        load8_bf(x, v[p]);
        load8_bf(x + 8, v[p] + 8);
      } else if constexpr (PRO == Pro::F16) {
        const bf16_t* x = (const bf16_t*)a.x + (int64_t)row * a.ldx + k;
        load8_h(x, v[p]);
        load8_h(x + 8, v[p] + 8);
      } else {
        const float* x = (const float*)a.x + (int64_t)row * a.ldx + k;
#pragma unroll
        for (int e = 0; e < PER; e += 4) {
          const float4 q = *(const float4*)(x + e);
          v[p][e] = q.x; v[p][e + 1] = q.y; v[p][e + 2] = q.z; v[p][e + 3] = q.w;
        }
      }
    } else {
#pragma unroll
      for (int e = 0; e < PER; e++) v[p][e] = 0.f;
    }
  }

  // ---- prologue: normalisation ----
  if constexpr (PRO == Pro::LayerNormMod || PRO == Pro::RMSNormW || PRO == Pro::ZCRMSNorm || PRO == Pro::RMSNormAB ||
                PRO == Pro::LayerNormAB) {
    float s1 = 0.f, s2 = 0.f;
#pragma unroll
    for (int p = 0; p < NP; p++) {
      if (p >= np) break;
#pragma unroll
      for (int e = 0; e < PER; e++) { s1 += v[p][e]; s2 += v[p][e] * v[p][e]; }
    }
    float mean = 0.f, rstd;
    if constexpr (PRO == Pro::LayerNormMod || PRO == Pro::LayerNormAB) {
      mean = block_sum<NTH / 32>(s1, red) / a.K;
      // two-pass variance for accuracy
      float s3 = 0.f;
#pragma unroll
      for (int p = 0; p < NP; p++) {
        if (p >= np) break;
        const int k = p * PASS + t * PER;
        if (k < a.K)
#pragma unroll
          for (int e = 0; e < PER; e++) { const float d = v[p][e] - mean; s3 += d * d; }
      }
      rstd = rsqrtf(block_sum<NTH / 32>(s3, red) / a.K + a.eps);
    } else {
      rstd = rsqrtf(block_sum<NTH / 32>(s2, red) / a.K + a.eps);
    }
#pragma unroll
    for (int p = 0; p < NP; p++) {
      if (p >= np) break;
      const int k = p * PASS + t * PER;
      if (k < a.K) {
#pragma unroll
        for (int e = 0; e < PER; e++) {
          float y = (v[p][e] - mean) * rstd;
          const float w = a.vec[k + e];
          if constexpr (PRO == Pro::LayerNormMod) y *= (1.f + w);
          else if constexpr (PRO == Pro::RMSNormW) y *= w;
          else if constexpr (PRO == Pro::RMSNormAB || PRO == Pro::LayerNormAB) y = y * w + a.vec2[k + e];
          else y *= (w + 1.f);
          v[p][e] = y;
        }
      }
    }
  }
}

}  // namespace qrow
}  // namespace kern
