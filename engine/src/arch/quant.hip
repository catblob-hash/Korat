// Per-row activation quantization with grouped regular-Hadamard rotation (ComfyUI "convrot").
//
// The regular Hadamard H4 = J - 2R (J all-ones, R anti-diagonal) and H_{4^n} = H4 (x) ... (x) H4,
// normalised by 1/sqrt(G). It is symmetric and orthogonal, so x*H applied to activations and W*H to
// weights preserves x * W^T. y = x * H4 along one base-4 digit is y_a = sum_b x_b - 2 x_{a^3}.
//
// Thread layout: 256 threads per row, each thread owns 16 contiguous elements per 4096-wide pass.
// Within a 256-group (16 lanes) element index = lane16*16 + e: digits d0 = e&3, d1 = e>>2 (in-thread),
// d2 = lane&3, d3 = (lane>>2)&3 (cross-lane, DPP row_xmask).
#include "kcommon.h"
#include "kernels.h"
#include "quant_row.h"
#include <cstdio>
#include <cstdlib>

namespace kern {
namespace {

using namespace qrow;

// codes of the 16 values of one thread (columns k .. k + 15 of the row), per-row scale 1 / inv
__device__ __forceinline__ void store_codes(const QuantArgs& a, int row, int k, const float* v, float inv) {
  uint8_t* qrow = (uint8_t*)a.q;
  if (a.qt == DT::I4) {
    uint32_t w[2] = {0, 0};
#pragma unroll
    for (int e = 0; e < PER; e++) {
      const int q = max(-7, min(7, (int)rintf(v[e] * inv)));
      w[e / 8] |= ((uint32_t)(q & 0xf)) << (4 * (e % 8));
    }
    *(uint2*)(qrow + ((int64_t)row * a.ldq + k) / 2) = uint2{w[0], w[1]};
  } else if (a.qt == DT::FP8) {
    uint32_t w[4];
#pragma unroll
    for (int j = 0; j < 4; j++) {
      const float f0 = fminf(448.f, fmaxf(-448.f, v[j * 4] * inv));
      const float f1 = fminf(448.f, fmaxf(-448.f, v[j * 4 + 1] * inv));
      const float f2 = fminf(448.f, fmaxf(-448.f, v[j * 4 + 2] * inv));
      const float f3 = fminf(448.f, fmaxf(-448.f, v[j * 4 + 3] * inv));
      int r = __builtin_amdgcn_cvt_pk_fp8_f32(f0, f1, 0, false);
      r = __builtin_amdgcn_cvt_pk_fp8_f32(f2, f3, r, true);
      w[j] = (uint32_t)r;
    }
    *(uint4*)(qrow + (int64_t)row * a.ldq + k) = uint4{w[0], w[1], w[2], w[3]};
  } else {
    uint32_t w[4];
#pragma unroll
    for (int j = 0; j < 4; j++) {
      uint32_t packed = 0;
#pragma unroll
      for (int b = 0; b < 4; b++) {
        const int q = max(-128, min(127, (int)rintf(v[j * 4 + b] * inv)));
        packed |= ((uint32_t)(q & 0xff)) << (8 * b);
      }
      w[j] = packed;
    }
    *(uint4*)(qrow + (int64_t)row * a.ldq + k) = uint4{w[0], w[1], w[2], w[3]};
  }
}

template <int G, Pro PRO, int NP>  // NP passes of 4096 values: K <= NP * 4096
__global__ void __launch_bounds__(NTH) k_quant(QuantArgs a) {
  __shared__ float red[NTH / 32];
  const int row = blockIdx.x;
  const int t = threadIdx.x;
  float v[NP][PER];
  const int np = (a.K + PASS - 1) / PASS;

  qrow::load_norm<PRO, NP>(a, row, t, np, v, red);

  // ---- optional bf16 copy of the (normalised) input ----
  if (a.xo) {
#pragma unroll
    for (int p = 0; p < NP; p++) {
      if (p >= np) break;
      const int k = p * PASS + t * PER;
      if (k < a.K) {
        bf16_t* o = a.xo + (int64_t)row * a.ldxo + k;
        store8_bf(o, v[p]);
        store8_bf(o + 8, v[p] + 8);
      }
    }
  }
  if (!a.q && !a.xr) return;

  // ---- rotation ----
  if constexpr (G > 0) {
#pragma unroll
    for (int p = 0; p < NP; p++) {
      if (p >= np) break;
      hadamard<G>(v[p]);
    }
  }
  if (a.xr) {
#pragma unroll
    for (int p = 0; p < NP; p++) {
      if (p >= np) break;
      const int k = p * PASS + t * PER;
      if (k < a.K) {
        bf16_t* o = a.xr + (int64_t)row * a.ldxr + k;
        if (a.xr_f16) {
          store8_h(o, v[p]);
          store8_h(o + 8, v[p] + 8);
        } else {
          store8_bf(o, v[p]);
          store8_bf(o + 8, v[p] + 8);
        }
      }
    }
  }
  if (!a.q) return;

  // ---- GGUF activations: per-32-column absmax (this thread's 16 columns and its neighbour's), int8 codes ----
  if (a.qblk) {
    const float qmax = a.qt == DT::I4 ? 7.f : 127.f;
    const int64_t nb = a.ldq / 32, nh = a.ldq / 16;
#pragma unroll
    for (int p = 0; p < NP; p++) {
      if (p >= np) break;
      const int k = p * PASS + t * PER;  // 16 columns; threads t, t ^ 1 share a 32-column block
      float am = 0.f;
#pragma unroll
      for (int e = 0; e < PER; e++) am = fmaxf(am, fabsf(v[p][e]));
      am = fmaxf(am, xor16<1>(am));
      if (k >= a.K) continue;
      const float scale = am / qmax;
      const float inv = scale > 0.f ? 1.f / scale : 0.f;
      uint32_t w[4] = {0, 0, 0, 0};
      int sum = 0;
#pragma unroll
      for (int e = 0; e < PER; e++) {
        const int q = max(-(int)qmax, min((int)qmax, (int)rintf(v[p][e] * inv)));
        sum += q;
        w[e / 4] |= ((uint32_t)(q & 0xff)) << (8 * (e % 4));
      }
      *(uint4*)((int8_t*)a.q + (int64_t)row * a.ldq + k) = uint4{w[0], w[1], w[2], w[3]};
      a.hs[(int64_t)row * nh + k / 16] = scale * (float)sum;
      if (!(t & 1)) a.sq[(int64_t)row * nb + k / 32] = scale;
    }
    return;
  }

  // ---- per-row absmax, quantise ----
  float amax = 0.f;
#pragma unroll
  for (int p = 0; p < NP; p++) {
    if (p >= np) break;
#pragma unroll
    for (int e = 0; e < PER; e++) amax = fmaxf(amax, fabsf(v[p][e]));
  }
  amax = block_max<NTH / 32>(amax, red);
  const float qmax = a.qt == DT::FP8 ? 448.f : (a.qt == DT::I4 ? 7.f : 127.f);
  const float scale = fmaxf(amax / qmax, 1e-30f);
  const float inv = 1.f / scale;
  if (t == 0) a.sq[row] = scale;
#pragma unroll
  for (int p = 0; p < NP; p++) {
    if (p >= np) break;
    const int k = p * PASS + t * PER;
    if (k < a.K) store_codes(a, row, k, v[p], inv);
  }
}

// QuantArgs::wave_rows: rows of at most 512 values without a normalisation prologue or extra outputs (the MoE SwiGLU
// rows before down): one wave per row, 8 rows a block, instead of a 256-thread block of which one wave holds the row.
// Lane layout (16 values a lane; a Hadamard group of 256 on 16 lanes) and arithmetic as k_quant's first pass, but
// compiled separately: under fast math the rotation's sums may be ordered differently (an ulp in rare scales).
template <int G, Pro PRO>
__global__ void __launch_bounds__(NTH) k_quant_short(QuantArgs a) {
  const int row = blockIdx.x * (NTH / 32) + (threadIdx.x >> 5), t = threadIdx.x & 31;
  if (row >= a.M) return;  // (whole waves)
  float v[1][PER];
  qrow::load_norm<PRO, 1>(a, row, t, 1, v, nullptr);
  if constexpr (G > 0) hadamard<G>(v[0]);
  float amax = 0.f;
#pragma unroll
  for (int e = 0; e < PER; e++) amax = fmaxf(amax, fabsf(v[0][e]));
  amax = wave_max(amax);
  const float qmax = a.qt == DT::FP8 ? 448.f : (a.qt == DT::I4 ? 7.f : 127.f);
  const float scale = fmaxf(amax / qmax, 1e-30f);
  const float inv = 1.f / scale;
  if (t == 0) a.sq[row] = scale;
  const int k = t * PER;
  if (k < a.K) store_codes(a, row, k, v[0], inv);
}
bool quant_short_ok(const QuantArgs& a) {
  return a.wave_rows && a.K <= 32 * PER && (a.pro == Pro::BF16 || a.pro == Pro::F32) && a.q && !a.xo && !a.xr &&
         !a.qblk;
}
template <int G>
void launch_short(const QuantArgs& a, hipStream_t st) {
  const dim3 grid((a.M + NTH / 32 - 1) / (NTH / 32)), block(NTH);
  if (a.pro == Pro::BF16) hipLaunchKernelGGL((k_quant_short<G, Pro::BF16>), grid, block, 0, st, a);
  else hipLaunchKernelGGL((k_quant_short<G, Pro::F32>), grid, block, 0, st, a);
}

template <int G, int NP>
void launch_pro_np(const QuantArgs& a, hipStream_t st) {
  switch (a.pro) {
    case Pro::BF16: hipLaunchKernelGGL((k_quant<G, Pro::BF16, NP>), dim3(a.M), dim3(NTH), 0, st, a); break;
    case Pro::F32: hipLaunchKernelGGL((k_quant<G, Pro::F32, NP>), dim3(a.M), dim3(NTH), 0, st, a); break;
    case Pro::LayerNormMod: hipLaunchKernelGGL((k_quant<G, Pro::LayerNormMod, NP>), dim3(a.M), dim3(NTH), 0, st, a); break;
    case Pro::RMSNormW: hipLaunchKernelGGL((k_quant<G, Pro::RMSNormW, NP>), dim3(a.M), dim3(NTH), 0, st, a); break;
    case Pro::ZCRMSNorm: hipLaunchKernelGGL((k_quant<G, Pro::ZCRMSNorm, NP>), dim3(a.M), dim3(NTH), 0, st, a); break;
    case Pro::F16: hipLaunchKernelGGL((k_quant<G, Pro::F16, NP>), dim3(a.M), dim3(NTH), 0, st, a); break;
    case Pro::RMSNormAB: hipLaunchKernelGGL((k_quant<G, Pro::RMSNormAB, NP>), dim3(a.M), dim3(NTH), 0, st, a); break;
    case Pro::LayerNormAB: hipLaunchKernelGGL((k_quant<G, Pro::LayerNormAB, NP>), dim3(a.M), dim3(NTH), 0, st, a); break;
  }
}

template <int G>
void launch_pro(const QuantArgs& a, hipStream_t st) {
  if (a.K <= MAXP * PASS) launch_pro_np<G, MAXP>(a, st);
  else if (a.K <= MAXP_BIG * PASS) launch_pro_np<G, MAXP_BIG>(a, st);  // e.g. Qwen3-VL-32B down_proj, K = 25600
  else if (a.pro == Pro::BF16) hipLaunchKernelGGL((k_quant<G, Pro::BF16, MAXP_HUGE>), dim3(a.M), dim3(NTH), 0, st, a);
  else if (a.pro == Pro::F32) hipLaunchKernelGGL((k_quant<G, Pro::F32, MAXP_HUGE>), dim3(a.M), dim3(NTH), 0, st, a);
  else {
    fprintf(stderr, "quant_rows: K=%d needs a bf16 / fp32 input without a norm prologue\n", a.K);
    abort();
  }
}

// ---- weight quantisation (load time): row-wise int8 / fp8 / int4 with optional per-row rotation ----
template <int G>
__global__ void __launch_bounds__(NTH) k_quant_weight(const bf16_t* w, int K, DT qt, uint8_t* q, float* s) {
  __shared__ float red[NTH / 32];
  const int row = blockIdx.x, t = threadIdx.x;
  const int np = (K + PASS - 1) / PASS;
  float amax = 0.f;
  float v[MAXP][PER];
#pragma unroll
  for (int p = 0; p < MAXP; p++) {
    if (p >= np) break;
    const int k = p * PASS + t * PER;
    if (k < K) { load8_bf(w + (int64_t)row * K + k, v[p]); load8_bf(w + (int64_t)row * K + k + 8, v[p] + 8); }
    else for (int e = 0; e < PER; e++) v[p][e] = 0.f;
    if constexpr (G > 0) hadamard<G>(v[p]);
    for (int e = 0; e < PER; e++) amax = fmaxf(amax, fabsf(v[p][e]));
  }
  amax = block_max<NTH / 32>(amax, red);
  const float qmax = qt == DT::FP8 ? 448.f : (qt == DT::I4 ? 7.f : 127.f);
  const float scale = fmaxf(amax / qmax, 1e-30f);
  if (t == 0) s[row] = scale;
#pragma unroll
  for (int p = 0; p < MAXP; p++) {
    if (p >= np) break;
    const int k = p * PASS + t * PER;
    if (k >= K) continue;
    for (int e = 0; e < PER; e++) {
      const float x = v[p][e] / scale;
      const int64_t idx = (int64_t)row * K + k + e;
      if (qt == DT::I4) {
        const int qv = max(-7, min(7, (int)rintf(x)));
        if (e % 2 == 0) q[idx / 2] = (uint8_t)(qv & 0xf);
        else q[idx / 2] |= (uint8_t)((qv & 0xf) << 4);
      } else if (qt == DT::FP8) {
        q[idx] = (uint8_t)(__builtin_amdgcn_cvt_pk_fp8_f32(fminf(448.f, fmaxf(-448.f, x)), 0.f, 0, false) & 0xff);
      } else {
        q[idx] = (uint8_t)(int8_t)max(-128, min(127, (int)rintf(x)));
      }
    }
  }
}

__global__ void k_decode_grouped(const uint8_t* packed, int64_t ldp, const float* s_rel, const float* cb, int N, int K,
                                 int gs, int bits, int8_t* q) {
  const int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= (int64_t)N * K) return;
  const int n = (int)(i / K), k = (int)(i % K);
  const uint8_t* row = packed + (int64_t)n * ldp;
  int code = (row[k >> 1] >> ((k & 1) * 4)) & 15;
  if (bits == 6) code |= ((row[K / 2 + (k >> 2)] >> (2 * (k & 3))) & 3) << 4;
  const float v = cb ? cb[code] : (float)(code - (1 << (bits - 1)));
  const float x = rintf(v * s_rel[(int64_t)n * (K / gs) + k / gs]);
  q[i] = (int8_t)fmaxf(-127.f, fminf(127.f, x));
}

__global__ void k_gather_rows(const uint8_t* src, uint8_t* dst, const int* idx, int64_t rb) {
  const int r = blockIdx.x;
  const uint8_t* s = src + (int64_t)idx[r] * rb;
  uint8_t* d = dst + (int64_t)r * rb;
  if (rb % 16 == 0) {
    for (int64_t i = threadIdx.x * 16; i < rb; i += blockDim.x * 16) *(uint4*)(d + i) = *(const uint4*)(s + i);
  } else {
    for (int64_t i = threadIdx.x; i < rb; i += blockDim.x) d[i] = s[i];
  }
}

// W[n, k] = round(W[n, k] + sum_r B[n, r] A[r, k]): 64x64 tile per block, 4x4 outputs per thread.
template <bool F16>
__global__ void __launch_bounds__(256) k_lora_merge(uint16_t* w, int64_t ldw, int N, int K, const float* B,
                                                    const float* A, int R) {
  constexpr int T = 64, RC = 16;
  __shared__ float bs[RC][T + 1], as[RC][T];
  const int tx = threadIdx.x & 15, ty = threadIdx.x >> 4;
  const int k0 = blockIdx.x * T, n0 = blockIdx.y * T;
  float acc[4][4] = {};
  for (int r0 = 0; r0 < R; r0 += RC) {
    for (int i = threadIdx.x; i < RC * T; i += 256) {
      const int rb = i % RC, nb = i / RC;  // B: consecutive threads read consecutive r of a row
      bs[rb][nb] = (n0 + nb < N && r0 + rb < R) ? B[(int64_t)(n0 + nb) * R + r0 + rb] : 0.f;
      const int ka = i % T, ra = i / T;    // A: consecutive threads read consecutive k
      as[ra][ka] = (k0 + ka < K && r0 + ra < R) ? A[(int64_t)(r0 + ra) * K + k0 + ka] : 0.f;
    }
    __syncthreads();
#pragma unroll
    for (int r = 0; r < RC; r++) {
      float b[4], a[4];
#pragma unroll
      for (int i = 0; i < 4; i++) { b[i] = bs[r][ty + 16 * i]; a[i] = as[r][tx + 16 * i]; }
#pragma unroll
      for (int i = 0; i < 4; i++)
#pragma unroll
        for (int j = 0; j < 4; j++) acc[i][j] += b[i] * a[j];
    }
    __syncthreads();
  }
#pragma unroll
  for (int i = 0; i < 4; i++) {
    const int n = n0 + ty + 16 * i;
    if (n >= N) continue;
#pragma unroll
    for (int j = 0; j < 4; j++) {
      const int k = k0 + tx + 16 * j;
      if (k >= K) continue;
      uint16_t* p = w + (int64_t)n * ldw + k;
      if constexpr (F16) {
        _Float16 h;
        __builtin_memcpy(&h, p, 2);
        h = (_Float16)fminf(65504.f, fmaxf(-65504.f, (float)h + acc[i][j]));
        __builtin_memcpy(p, &h, 2);
      } else {
        *p = f2bf(bf2f(*p) + acc[i][j]);
      }
    }
  }
}

// bitsandbytes' dDequantizeNF4 code book (fp32 constants, as its decision tree returns them)
__constant__ float kNF4[16] = {-1.0f, -0.6961928009986877f, -0.5250730514526367f, -0.39491748809814453f,
                               -0.28444138169288635f, -0.18477343022823334f, -0.09105003625154495f, 0.0f,
                               0.07958029955625534f, 0.16093020141124725f, 0.24611230194568634f, 0.33791524171829224f,
                               0.44070982933044434f, 0.5626170039176941f, 0.7229568362236023f, 1.0f};

// one thread per 8 elements (4 code bytes): product in fp32, one round-to-nearest-even to 16 bits (bnb: the float
// product assigned to the bf16 output)
template <bool F16>
__global__ void __launch_bounds__(256) k_nf4_dequant(const uint8_t* __restrict__ w, int64_t ldwb, const float* __restrict__ absmax,
                                                     int bs, int K, int64_t total, uint16_t* __restrict__ y, int64_t ldy) {
  const int64_t i = (int64_t)blockIdx.x * 256 + threadIdx.x;
  if (i >= total) return;
  const int per = K >> 3;
  const int64_t n = i / per;
  const int c = (int)(i - n * per);
  const uint32_t q = *(const uint32_t*)(w + n * ldwb + (int64_t)c * 4);
  const float a = absmax[n * (K / bs) + (c * 8) / bs];
  uint32_t o[4];
#pragma unroll
  for (int b = 0; b < 4; b++) {
    const float e = kNF4[(q >> (8 * b + 4)) & 15u] * a, f = kNF4[(q >> (8 * b)) & 15u] * a;
    if constexpr (F16) {
      const _Float16 he = (_Float16)e, hf = (_Float16)f;
      uint16_t ue, uf;
      __builtin_memcpy(&ue, &he, 2);
      __builtin_memcpy(&uf, &hf, 2);
      o[b] = (uint32_t)ue | ((uint32_t)uf << 16);
    } else {
      o[b] = pack_bf2(e, f);
    }
  }
  *(uint4*)(y + n * ldy + (int64_t)c * 8) = make_uint4(o[0], o[1], o[2], o[3]);
}

}  // namespace

void nf4_dequant(const uint8_t* w, int64_t ldwb, const float* absmax, int bs, int N, int K, bool f16, void* y, int64_t ldy,
                 hipStream_t st) {
  if (N <= 0 || K <= 0) return;
  if (K % 8 || bs % 8 || K % bs || ldwb % 4 || ldy % 8) {
    fprintf(stderr, "nf4_dequant: unsupported K=%d bs=%d ldwb=%" PRId64 " ldy=%" PRId64 "\n", K, bs, ldwb, ldy);
    abort();
  }
  const int64_t total = (int64_t)N * (K / 8);
  const unsigned g = (unsigned)((total + 255) / 256);
  if (f16) hipLaunchKernelGGL((k_nf4_dequant<true>), dim3(g), dim3(256), 0, st, w, ldwb, absmax, bs, K, total, (uint16_t*)y, ldy);
  else hipLaunchKernelGGL((k_nf4_dequant<false>), dim3(g), dim3(256), 0, st, w, ldwb, absmax, bs, K, total, (uint16_t*)y, ldy);
}

void quant_rows(const QuantArgs& a, hipStream_t st) {
  if (a.M <= 0) return;
  if (a.K % PER != 0 || a.K > MAXP_HUGE * PASS) {
    fprintf(stderr, "quant_rows: unsupported K=%d\n", a.K);
    abort();
  }
  if (quant_short_ok(a)) {
    switch (a.group) {
      case 0: launch_short<0>(a, st); return;
      case 16: launch_short<16>(a, st); return;
      case 64: launch_short<64>(a, st); return;
      case 256: launch_short<256>(a, st); return;
      default: break;
    }
  }
  switch (a.group) {
    case 0: launch_pro<0>(a, st); break;
    case 16: launch_pro<16>(a, st); break;
    case 64: launch_pro<64>(a, st); break;
    case 256: launch_pro<256>(a, st); break;
    default: fprintf(stderr, "quant_rows: unsupported group %d\n", a.group); abort();
  }
}

void quant_weight_rows(const bf16_t* w, int N, int K, int group, DT qt, void* q, float* s, hipStream_t st) {
  if (K % PER != 0 || K > MAXP * PASS || (group && K % group)) {
    fprintf(stderr, "quant_weight_rows: unsupported K=%d group=%d\n", K, group);
    abort();
  }
  switch (group) {
    case 0: hipLaunchKernelGGL((k_quant_weight<0>), dim3(N), dim3(NTH), 0, st, w, K, qt, (uint8_t*)q, s); break;
    case 16: hipLaunchKernelGGL((k_quant_weight<16>), dim3(N), dim3(NTH), 0, st, w, K, qt, (uint8_t*)q, s); break;
    case 64: hipLaunchKernelGGL((k_quant_weight<64>), dim3(N), dim3(NTH), 0, st, w, K, qt, (uint8_t*)q, s); break;
    case 256: hipLaunchKernelGGL((k_quant_weight<256>), dim3(N), dim3(NTH), 0, st, w, K, qt, (uint8_t*)q, s); break;
    default: fprintf(stderr, "quant_weight_rows: unsupported group %d\n", group); abort();
  }
}

void decode_grouped_int(const uint8_t* packed, int64_t ldp, const float* s_rel, const float* codebook, int N, int K, int gs,
                        int bits, int8_t* q, hipStream_t st) {
  const int64_t n = (int64_t)N * K;
  if (n <= 0) return;
  hipLaunchKernelGGL(k_decode_grouped, dim3((unsigned)((n + 255) / 256)), dim3(256), 0, st, packed, ldp, s_rel, codebook, N,
                     K, gs, bits, q);
}

void gather_rows(const void* src, void* dst, const int* idx, int rows, int64_t rb, hipStream_t st) {
  if (rows <= 0) return;
  hipLaunchKernelGGL(k_gather_rows, dim3(rows), dim3(256), 0, st, (const uint8_t*)src, (uint8_t*)dst, idx, rb);
}

void lora_merge(void* w, DT wt, int64_t ldw, int N, int K, const float* B, const float* A, int R, hipStream_t st) {
  if (N <= 0 || K <= 0 || R <= 0) return;
  const dim3 g((K + 63) / 64, (N + 63) / 64);
  if (wt == DT::BF16)
    hipLaunchKernelGGL((k_lora_merge<false>), g, dim3(256), 0, st, (uint16_t*)w, ldw, N, K, B, A, R);
  else if (wt == DT::F16)
    hipLaunchKernelGGL((k_lora_merge<true>), g, dim3(256), 0, st, (uint16_t*)w, ldw, N, K, B, A, R);
  else {
    fprintf(stderr, "lora_merge: weights must be bf16 or fp16\n");
    abort();
  }
}

}  // namespace kern
