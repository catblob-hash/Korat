// GGUF linears: launch logic of the fused dequantising GEMV (gguf_gemv.inc, M <= kGemvMax) and GEMM (gguf_gemm.inc),
// GLU, the dequantisation to 16 bits of the throughput path (dense GEMM on the result) and one to fp32 for tests.
// See arch/gguf.h.
#include "arch/gguf.h"
#include "arch/gguf_dec.h"
#include "arch/gguf_kern.h"
#include <cinttypes>
#include <cstdio>
#include <cstdlib>

namespace kern::gg {
namespace {

// destination row of stacked [gate (F); up (F)] row r in the dense GEMM's [16 gate | 16 up] groups
__device__ __forceinline__ int64_t glu_dest(int r, int F) {
  return r < F ? int64_t(32) * (r / 16) + r % 16 : int64_t(32) * ((r - F) / 16) + 16 + (r - F) % 16;
}

// two weights as 16-bit codes, rounded as the fused GEMM rounds them (gguf_gemm.inc pack16): ggml's fp32 value
// fma(d, code, m), then RNE to bf16 (R = 1) / fp16 (R = 2)
template <int R>
__device__ __forceinline__ uint32_t pack2(float a, float b) {
  if constexpr (R == 1) {
    return (__float_as_uint(round_to<1>(a)) >> 16) | (__float_as_uint(round_to<1>(b)) & 0xffff0000u);
  } else {
    asm("" : "+v"(a), "+v"(b));
    const _Float16 x = (_Float16)a, y = (_Float16)b;
    uint16_t ux, uy;
    __builtin_memcpy(&ux, &x, 2);
    __builtin_memcpy(&uy, &y, 2);
    return (uint32_t)ux | ((uint32_t)uy << 16);
  }
}

// one 32-column granule per thread: 64 bytes of bf16 / fp16 at row dest(n0 + r)
template <int T, int R>
__global__ void k_dequant16(Part p, int K, uint16_t* out, int64_t ldo, int F) {
  const int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
  const int ng = K / 32;
  if (i >= (int64_t)p.n * ng) return;
  const int r = (int)(i / ng), gi = (int)(i % ng);
  uint32_t c[8];
  float d[2], m[2];
  dec<T>(p.w + (int64_t)r * p.rb + (int64_t)(gi / Tr<T>::gpb) * Tr<T>::bytes, gi % Tr<T>::gpb, c, d, m);
  uint32_t w[16];
#pragma unroll
  for (int j = 0; j < 8; j++) {
    const float dd = d[j >> 2], mm = m[j >> 2];
    w[2 * j] = pack2<R>(fmaf(dd, sbyte<0>(c[j]), mm), fmaf(dd, sbyte<1>(c[j]), mm));
    w[2 * j + 1] = pack2<R>(fmaf(dd, sbyte<2>(c[j]), mm), fmaf(dd, sbyte<3>(c[j]), mm));
  }
  const int row = p.n0 + r;
  uint4* o = (uint4*)(out + (F ? glu_dest(row, F) : row) * ldo + (int64_t)gi * 32);
#pragma unroll
  for (int q = 0; q < 4; q++) o[q] = uint4{w[4 * q], w[4 * q + 1], w[4 * q + 2], w[4 * q + 3]};
}

// rows of [gate (F); up (F)] into the [16 gate | 16 up] order, `rb` bytes each (a multiple of 4)
__global__ void k_glu_rows(const uint8_t* src, int64_t lds, uint8_t* dst, int64_t ldd, int F, int rb) {
  const int r = blockIdx.x;
  const uint16_t* s = (const uint16_t*)(src + (int64_t)r * lds);
  uint16_t* d = (uint16_t*)(dst + glu_dest(r, F) * ldd);
  for (int j = threadIdx.x; j < rb / 2; j += blockDim.x) d[j] = s[j];
}

template <int T>
__global__ void k_dequant(Part p, int K, float* out) {
  const int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;  // granule
  const int ng = K / 32;
  if (i >= (int64_t)p.n * ng) return;
  const int r = (int)(i / ng), gi = (int)(i % ng);
  uint32_t c[8];
  float d[2], m[2];
  dec<T>(p.w + (int64_t)r * p.rb + (int64_t)(gi / Tr<T>::gpb) * Tr<T>::bytes, gi % Tr<T>::gpb, c, d, m);
  float* o = out + (int64_t)r * K + gi * 32;
#pragma unroll
  for (int j = 0; j < 8; j++)
#pragma unroll
    for (int b = 0; b < 4; b++) o[4 * j + b] = fmaf(d[j >> 2], sbyte(c[j], b), m[j >> 2]);
}

int xt_code(DT t) { return t == DT::BF16 ? 0 : (t == DT::F16 ? 1 : 2); }

void check(const Part* parts, int np, const GAct& a) {
  if (np < 1 || np > kMaxParts) { fprintf(stderr, "gguf gemm: %d parts\n", np); abort(); }
  if (!act_ok(a.xt) || a.K % 32 || a.ldx % 32) {
    fprintf(stderr, "gguf gemm: activation %d, K %d, ldx %" PRId64 "\n", (int)a.xt, a.K, a.ldx);
    abort();
  }
  for (int i = 0; i < np; i++) {
    if (!supported(parts[i].type) || parts[i].rb % 16 || (i && parts[i].n0 != parts[i - 1].n0 + parts[i - 1].n)) {
      fprintf(stderr, "gguf gemm: part %d (type %d, rb %" PRId64 ", n0 %d)\n", i, parts[i].type, parts[i].rb, parts[i].n0);
      abort();
    }
  }
}

GmArgs gm_args(const Part& p, const GAct& a) {
  GmArgs g;
  g.w = p.w; g.rb = p.rb; g.type = p.type; g.N = p.n; g.K = a.K;
  g.xt = xt_code(a.xt); g.x = a.x; g.ldx = a.ldx; g.xs = a.xs; g.xh = a.xh; g.M = a.M;
  return g;
}

// one part: GEMV for up to kGemvMax activation rows, else GEMM
void run_part(const GmArgs& g, hipStream_t st) {
  if (g.M <= kGemvMax ? (gemv_part_a(g, st) || gemv_part_b(g, st) || gemv_part_c(g, st))
                      : (gemm_part_a(g, st) || gemm_part_b(g, st) || gemm_part_c(g, st)))
    return;
  fprintf(stderr, "gguf gemm: no kernel for type %d\n", g.type);
  abort();
}

// q / k of the GGUF QKV path from the bf16 projection y (bias included, as kern::gemm_qkv's tile holds it): per
// (row, head) the RMSNorm, RoPE and store of kern::gemm_qkv's fused epilogue (gemm.hip, EPI 2 step 2a), copied with
// its lane layout (16 lanes per row and head, lane j holding dims 8j .. 8j + 7) and its order of operations, so that
// the fused GGUF GEMM and the dense path give the same bits. Keep the two in step.
__global__ void __launch_bounds__(256) k_qkv16(const bf16_t* __restrict__ y, int64_t ldy, int M, QKVEpi qe) {
  constexpr int HD = 128;
  const int Hk = qe.Hk ? qe.Hk : qe.H, nh = qe.H + Hk;
  const int64_t it = ((int64_t)blockIdx.x * 256 + threadIdx.x) >> 4;  // (row, head): one 16-lane row of the wave
  if (it >= (int64_t)M * nh) return;                               // whole 16-lane rows leave together
  const int m = (int)(it / nh), hh = (int)(it % nh), j = threadIdx.x & 15;
  const int region = hh < qe.H ? 0 : 1, h = region == 0 ? hh : hh - qe.H;
  const float* wn_ = region == 0 ? qe.qw : qe.kw;
  float wv[8];
#pragma unroll
  for (int i = 0; i < 8; i++) wv[i] = wn_ ? wn_[8 * j + i] : 1.f;
  bf16_t* yb = region == 0 ? qe.q : qe.k;
  int8_t* y8 = region == 0 ? qe.q8 : qe.k8;
  float* ys = region == 0 ? qe.sq : qe.sk;
  const int64_t ldo = region == 0 ? qe.ldq : qe.ldk;
  float x[8];
  load8_bf(y + (int64_t)m * ldy + (int64_t)hh * HD + 8 * j, x);
  float ss = 0.f;
#pragma unroll
  for (int i = 0; i < 8; i++) ss += x[i] * x[i];
  ss += xor16<1>(ss); ss += xor16<2>(ss); ss += xor16<4>(ss); ss += xor16<8>(ss);
  if (wn_) {
    const float rs = rsqrtf(ss / HD + qe.eps);
#pragma unroll
    for (int i = 0; i < 8; i++) x[i] *= rs * wv[i];
  }
  float o[8];
  if (qe.cs && qe.rope_il) {
    const float* cp = qe.cs + ((int64_t)m * (HD / 2) + 4 * j) * 2;
#pragma unroll
    for (int i = 0; i < 8; i += 2) {
      const float2 c = *(const float2*)(cp + i);
      o[i] = x[i] * c.x - x[i + 1] * c.y;
      o[i + 1] = x[i + 1] * c.x + x[i] * c.y;
    }
  } else if (qe.cs) {
    const float* cp = qe.cs + ((int64_t)m * (HD / 2) + (j & 7) * 8) * 2;
#pragma unroll
    for (int i = 0; i < 8; i++) {
      const float yv = xor16<8>(x[i]);
      const float2 c = *(const float2*)(cp + 2 * i);
      o[i] = j < 8 ? x[i] * c.x - yv * c.y : x[i] * c.x + yv * c.y;
    }
  } else {
#pragma unroll
    for (int i = 0; i < 8; i++) o[i] = x[i];
  }
  const int64_t off = (int64_t)m * ldo + (int64_t)h * HD + 8 * j;
  if (y8) {  // int8 with one scale per (row, head)
    float am = 0.f;
#pragma unroll
    for (int i = 0; i < 8; i++) am = fmaxf(am, fabsf(o[i]));
    am = fmaxf(am, xor16<1>(am)); am = fmaxf(am, xor16<2>(am)); am = fmaxf(am, xor16<4>(am)); am = fmaxf(am, xor16<8>(am));
    const float sc = fmaxf(am / 127.f, 1e-30f), inv = 1.f / sc;
    uint32_t w2[2] = {0, 0};
#pragma unroll
    for (int i = 0; i < 8; i++) w2[i >> 2] |= (uint32_t)(uint8_t)(int8_t)max(-127, min(127, (int)rintf(o[i] * inv))) << (8 * (i & 3));
    *(uint2*)(y8 + off) = uint2{w2[0], w2[1]};
    if (j == 0) ys[(int64_t)m * (region == 0 ? qe.H : Hk) + h] = sc;
  } else {
    store8_bf(yb + off, o);
  }
}

// runtime LoRA tail onto fp32 sums: acc[m][n] continues as a WMMA accumulator over the low-rank columns, A = lw rows
// (the weight side), B = lx rows, 32 columns per step as two 16-column WMMAs, columns past lr zero by 8-column
// chunks: kern::gemm's LT tail after its K loop, so that sums plus tail round as there. One wave per 16 x 16 tile.
__global__ void __launch_bounds__(256) k_lora_acc(float* __restrict__ acc, int64_t lda, const bf16_t* __restrict__ lx,
                                                  int64_t ldx, const bf16_t* __restrict__ lw, int64_t ldw, int M, int N, int lr) {
  const int lane = threadIdx.x & 31;
  const int tnc = (N + 15) / 16;
  const int64_t tile = (int64_t)blockIdx.x * 8 + (threadIdx.x >> 5);
  if (tile >= (int64_t)tnc * ((M + 15) / 16)) return;
  const int n0 = (int)(tile % tnc) * 16, m0 = (int)(tile / tnc) * 16;
  const int m = m0 + (lane & 15), nb = n0 + (lane >> 4) * 8, wr = n0 + (lane & 15);
  v8f c;
#pragma unroll
  for (int e = 0; e < 8; e++) c[e] = m < M && nb + e < N ? acc[(int64_t)m * lda + nb + e] : 0.f;
  for (int k0 = 0; k0 < lr; k0 += 32) {
#pragma unroll
    for (int hh = 0; hh < 2; hh++) {
      const int k = k0 + hh * 16 + (lane >> 4) * 8;
      const uint4 fa = wr < N && k < lr ? *(const uint4*)(lw + (int64_t)wr * ldw + k) : uint4{0, 0, 0, 0};
      const uint4 fb = m < M && k < lr ? *(const uint4*)(lx + (int64_t)m * ldx + k) : uint4{0, 0, 0, 0};
      v8s av, bv;
      __builtin_memcpy(&av, &fa, 16);
      __builtin_memcpy(&bv, &fb, 16);
      c = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(av, bv, c);
    }
  }
#pragma unroll
  for (int e = 0; e < 8; e++)
    if (m < M && nb + e < N) acc[(int64_t)m * lda + nb + e] = c[e];
}

}  // namespace

bool supported(int type) {
  switch (type) {
#define X(T) case T: return true;
    GG_TYPES(X)
#undef X
  }
  return false;
}
bool act_ok(DT xt) { return xt == DT::BF16 || xt == DT::F16 || xt == DT::I8 || xt == DT::I4; }

namespace {
// GemmOut -> the epilogue fields of a part starting at output column n0
void set_out(GmArgs& g, const GemmOut& o, int n0) {
  if (o.mode != OutMode::StoreBF16 && o.mode != OutMode::StoreF32 && o.mode != OutMode::AddBF16 &&
      o.mode != OutMode::AddF32 && o.mode != OutMode::ResidGateF32) {
    fprintf(stderr, "gguf gemm: output mode %d not supported\n", (int)o.mode);
    abort();
  }
  if ((o.mode == OutMode::ResidGateF32) != (o.gate != nullptr) || (o.post && o.mode != OutMode::ResidGateF32)) {
    fprintf(stderr, "gguf gemm: gate / post need ResidGateF32\n");
    abort();
  }
  const int es = (o.mode == OutMode::StoreBF16 || o.mode == OutMode::AddBF16) ? 2 : 4;
  g.out = (uint8_t*)o.out + (size_t)n0 * es;
  g.ldo = o.ldo; g.mode = (int)o.mode; g.bias = o.bias ? o.bias + n0 : nullptr; g.act = (int)o.act;
  g.rgate = o.gate ? o.gate + n0 : nullptr;
  g.post = o.post ? o.post + n0 : nullptr;
}

__global__ void k_epilogue(GmArgs g, const float* __restrict__ acc, int64_t lda, int N) {
  const int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= (int64_t)g.M * N) return;
  const int m = (int)(i / N), n = (int)(i % N);
  epi1(g, m, n, acc[(int64_t)m * lda + n]);
}

__global__ void k_glu_f32(GmArgs g, const float* __restrict__ acc, int64_t lda, int F) {
  const int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= (int64_t)g.M * F) return;
  const int m = (int)(i / F), n = (int)(i % F);
  epi1(g, m, n, acc[(int64_t)m * lda + F + n]);  // g.gate = acc (the gate half), ldg = lda
}

}  // namespace

void gemm(const Part* parts, int np, const GAct& a, const GemmOut& o, hipStream_t st) {
  check(parts, np, a);
  GmArgs probe;
  set_out(probe, o, 0);
  if (a.M <= 0) return;
  for (int i = 0; i < np; i++) {
    GmArgs g = gm_args(parts[i], a);
    set_out(g, o, parts[i].n0);
    run_part(g, st);
  }
}

void epilogue(const float* acc, int64_t lda, int M, int N, const GemmOut& o, hipStream_t st) {
  GmArgs g;
  set_out(g, o, 0);
  g.M = M; g.N = N;
  const int64_t n = (int64_t)M * N;
  if (n <= 0) return;
  hipLaunchKernelGGL(k_epilogue, dim3((unsigned)((n + 255) / 256)), dim3(256), 0, st, g, acc, lda, N);
}

void glu_f32(const float* acc, int64_t lda, int M, int F, void* out, int64_t ldo, bool out_f16, Glu kind, hipStream_t st) {
  GmArgs g;
  g.M = M; g.N = F;
  g.out = out; g.ldo = ldo; g.out_f16 = out_f16;
  g.gate = acc; g.ldg = lda; g.glu = kind == Glu::Silu ? 1 : 2;
  const int64_t n = (int64_t)M * F;
  if (n <= 0) return;
  hipLaunchKernelGGL(k_glu_f32, dim3((unsigned)((n + 255) / 256)), dim3(256), 0, st, g, acc, lda, F);
}


void glu(const Part* parts, int np, int F, const GAct& a, void* out, int64_t ldo, bool out_f16, Glu kind, float* scratch,
         hipStream_t st) {
  check(parts, np, a);
  if (parts[np - 1].n0 + parts[np - 1].n != 2 * F) {
    fprintf(stderr, "gguf glu: parts cover %d rows, not 2 x %d\n", parts[np - 1].n0 + parts[np - 1].n, F);
    abort();
  }
  if (a.M <= 0) return;
  const int gk = kind == Glu::Silu ? 1 : 2;
  if (!scratch) {
    fprintf(stderr, "gguf glu: no scratch for the gate values\n");
    abort();
  }
  for (int i = 0; i < np; i++) {
    const Part& p = parts[i];
    if (p.n0 < F && p.n0 + p.n > F) {
      fprintf(stderr, "gguf glu: a part straddles the gate / up boundary\n");
      abort();
    }
    if (p.n0 >= F) continue;
    GmArgs g = gm_args(p, a);
    g.out = scratch + p.n0; g.ldo = F; g.mode = (int)OutMode::StoreF32;
    run_part(g, st);
  }
  for (int i = 0; i < np; i++) {
    const Part& p = parts[i];
    if (p.n0 < F) continue;
    GmArgs g = gm_args(p, a);
    g.out = (uint16_t*)out + (p.n0 - F); g.ldo = ldo;
    g.gate = scratch + (p.n0 - F); g.ldg = F; g.glu = gk; g.out_f16 = out_f16;
    run_part(g, st);
  }
}

void dequant(const Part& p, int K, float* out, hipStream_t st) {
  const int64_t n = (int64_t)p.n * (K / 32);
  const dim3 grid((unsigned)((n + 255) / 256));
  switch (p.type) {
#define X(T)                                                               \
  case T:                                                                  \
    hipLaunchKernelGGL((k_dequant<T>), grid, dim3(256), 0, st, p, K, out); \
    return;
    GG_TYPES(X)
#undef X
  }
  fprintf(stderr, "gguf dequant: type %d\n", p.type);
  abort();
}

void dequant16(const Part* parts, int np, int K, void* out, int64_t ldo, bool f16, bool glu, int N, hipStream_t st) {
  if (K % 32 || ldo % 8 || ((uintptr_t)out & 15) || (glu && N % 32)) {
    fprintf(stderr, "gguf dequant16: K %d, ldo %" PRId64 ", N %d\n", K, ldo, N);
    abort();
  }
  const int F = glu ? N / 2 : 0;
  for (int i = 0; i < np; i++) {
    const Part& p = parts[i];
    const int64_t n = (int64_t)p.n * (K / 32);
    const dim3 grid((unsigned)((n + 255) / 256));
    bool done = false;
    switch (p.type) {
#define X(T)                                                                                                          \
  case T:                                                                                                             \
    if (f16) hipLaunchKernelGGL((k_dequant16<T, 2>), grid, dim3(256), 0, st, p, K, (uint16_t*)out, ldo, F);          \
    else hipLaunchKernelGGL((k_dequant16<T, 1>), grid, dim3(256), 0, st, p, K, (uint16_t*)out, ldo, F);              \
    done = true;                                                                                                      \
    break;
      GG_TYPES(X)
#undef X
    }
    if (!done) {
      fprintf(stderr, "gguf dequant16: type %d\n", p.type);
      abort();
    }
  }
}

void lora_acc(float* acc, int64_t lda, const bf16_t* lx, int64_t ldx, const bf16_t* lw, int64_t ldw, int M, int N, int lr,
              hipStream_t st) {
  if (M <= 0 || lr <= 0) return;
  if (lr % 8 || ldx % 8 || ldw % 8 || ((uintptr_t)lx & 15) || ((uintptr_t)lw & 15)) {
    fprintf(stderr, "gguf lora_acc: rank %d / strides not in 8-column chunks\n", lr);
    abort();
  }
  const int64_t tiles = (int64_t)((N + 15) / 16) * ((M + 15) / 16);
  hipLaunchKernelGGL(k_lora_acc, dim3((unsigned)((tiles + 7) / 8)), dim3(256), 0, st, acc, lda, lx, ldx, lw, ldw, M, N, lr);
}
void qkv_epi16(const bf16_t* y, int64_t ldy, int M, const QKVEpi& e, hipStream_t st) {
  if (M <= 0) return;
  if (ldy % 8 || ((uintptr_t)y & 15) || (e.q && (e.ldq % 8 || ((uintptr_t)e.q & 15))) || (e.k && (e.ldk % 8 || ((uintptr_t)e.k & 15)))) {
    fprintf(stderr, "gguf qkv_epi16: rows not 16-byte aligned\n");
    abort();
  }
  const int64_t groups = (int64_t)M * (e.H + (e.Hk ? e.Hk : e.H));
  hipLaunchKernelGGL(k_qkv16, dim3((unsigned)((groups * 16 + 255) / 256)), dim3(256), 0, st, y, ldy, M, e);
}
void glu_rows(const void* src, int64_t lds, void* dst, int64_t ldd, int N, int rb, hipStream_t st) {
  if (N % 32 || rb % 2 || lds % 2 || ldd % 2) {
    fprintf(stderr, "gguf glu_rows: N %d, rb %d\n", N, rb);
    abort();
  }
  hipLaunchKernelGGL(k_glu_rows, dim3(N), dim3(64), 0, st, (const uint8_t*)src, lds, (uint8_t*)dst, ldd, N / 2, rb);
}

}  // namespace kern::gg
