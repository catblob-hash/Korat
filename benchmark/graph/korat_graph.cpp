// korat_graph: times the Korat engine kernels on the per-graph cases (cases.py).
// Usage: korat_graph cases.json [id-substring] > results.jsonl
// Method (same as rocm_graph.py): inputs are N(0,1)-like random data; inputs are rotated over enough copies that
// the working set exceeds 256 MiB (no cache-resident reuse across calls); ~0.3 s warm-up, then 7 batches of >= 25 ms;
// per-call time = median batch time / calls.
#include <hip/hip_runtime.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <functional>
#include <map>
#include <nlohmann/json.hpp>
#include <random>
#include <string>
#include <vector>
#include "arch/kernels.h"
#include "arch/llm_kernels.h"
#include "runtime/llm_ops.h"

using json = nlohmann::json;
using kern::DT;

#define CK(x)                                                                                           \
  do {                                                                                                  \
    hipError_t e_ = (x);                                                                                \
    if (e_ != hipSuccess) {                                                                             \
      fprintf(stderr, "HIP %s at %s:%d\n", hipGetErrorString(e_), __FILE__, __LINE__);                  \
      exit(1);                                                                                          \
    }                                                                                                   \
  } while (0)

// ---------------------------------------------------------------- data
__device__ inline uint32_t hash32(uint64_t x) {
  x ^= x >> 33; x *= 0xff51afd7ed558ccdULL; x ^= x >> 33; x *= 0xc4ceb9fe1a85ec53ULL; x ^= x >> 33;
  return (uint32_t)x;
}
__device__ inline float gauss(uint64_t seed, size_t i) {
  const float u1 = (hash32(seed * 0x9E3779B97F4A7C15ULL + 2 * i) + 1.f) * 2.3283064e-10f;
  const float u2 = hash32(seed * 0x9E3779B97F4A7C15ULL + 2 * i + 1) * 2.3283064e-10f;
  return sqrtf(-2.f * logf(u1)) * cosf(6.2831853f * u2);
}
__device__ inline uint8_t e4m3(float f) {
  uint8_t s = f < 0 ? 0x80 : 0;
  f = fabsf(f);
  if (!(f >= 0.0019531f)) return s;
  if (f >= 448.f) return s | 0x7E;
  int e;
  float m = frexpf(f, &e);
  int E = e - 1 + 7;
  if (E <= 0) return s | (uint8_t)min((int)rintf(f * 512.f), 7);
  int mant = (int)rintf((m * 2.f - 1.f) * 8.f);
  if (mant == 8) { mant = 0; E++; }
  if (E > 15 || (E == 15 && mant == 7)) return s | 0x7E;
  return s | (uint8_t)(E << 3 | mant);
}
// kind 0: bf16 N(0, sigma)  1: f32 N(0, sigma)  2: random bytes (int8 / int4)  3: e4m3 of N(0, sigma)
__global__ void k_fill(void* p, size_t n, int kind, float sigma, float mean, uint64_t seed) {
  for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x) {
    if (kind == 0) {
      float f = mean + sigma * gauss(seed, i);
      uint32_t u = __float_as_uint(f);
      ((uint16_t*)p)[i] = (uint16_t)((u + 0x7fff + ((u >> 16) & 1)) >> 16);
    } else if (kind == 1) {
      ((float*)p)[i] = mean + sigma * gauss(seed, i);
    } else if (kind == 2) {
      ((uint8_t*)p)[i] = (uint8_t)hash32(seed * 77 + i);
    } else {
      ((uint8_t*)p)[i] = e4m3(sigma * gauss(seed, i));
    }
  }
}

static std::vector<void*> g_allocs;
static uint64_t g_seed = 1;
static void* dalloc(size_t bytes) {
  void* p = nullptr;
  CK(hipMalloc(&p, std::max<size_t>(bytes, 256)));
  CK(hipMemset(p, 0, std::max<size_t>(bytes, 256)));
  g_allocs.push_back(p);
  return p;
}
static void free_all() {
  CK(hipDeviceSynchronize());
  for (void* p : g_allocs) CK(hipFree(p));
  g_allocs.clear();
}
// elements of type t (int4: n = elements, two per byte)
static size_t dt_bytes(DT t, size_t n) { return t == DT::I4 ? (n + 1) / 2 : n * (kern::dt_bits(t) / 8); }
static void* dfill(DT t, size_t n, float sigma = 1.f, float mean = 0.f) {
  const size_t b = dt_bytes(t, n);
  void* p = dalloc(b);
  int kind = t == DT::BF16 ? 0 : t == DT::FP8 ? 3 : 2;
  size_t cnt = kind == 0 ? n : b;
  hipLaunchKernelGGL(k_fill, dim3(1024), dim3(256), 0, 0, p, cnt, kind, sigma, mean, g_seed++);
  return p;
}
static float* dfillf(size_t n, float sigma, float mean = 0.f) {
  float* p = (float*)dalloc(n * 4);
  hipLaunchKernelGGL(k_fill, dim3(1024), dim3(256), 0, 0, (void*)p, n, 1, sigma, mean, g_seed++);
  return p;
}
static DT parse_dt(const std::string& s) {
  if (s == "bf16") return DT::BF16;
  if (s == "i8") return DT::I8;
  if (s == "fp8") return DT::FP8;
  if (s == "i4") return DT::I4;
  throw std::runtime_error("dtype " + s);
}
// copies needed so that `bytes` of rotated inputs exceed 256 MiB (at most 32)
static int rot_count(size_t bytes) {
  // KORAT_GRAPH_ROT=n forces n input copies (1 = warm caches, as rivals' own timers such as CK's run)
  if (getenv("KORAT_GRAPH_ROT")) return std::max(1, atoi(getenv("KORAT_GRAPH_ROT")));
  return (int)std::max<size_t>(1, std::min<size_t>(32, ((size_t)256 << 20) / std::max<size_t>(bytes, 1) + 1));
}

// ---------------------------------------------------------------- timing
struct Timing { double ms, min_ms; int calls; };
// every case launches on g_st; a timed batch of calls is captured in a HIP graph and replayed, as rocm_graph.py does
// for the rivals (torch.cuda.graph), so both sides are timed without per-launch dispatch from the host.
// KORAT_GRAPH_NOGRAPH=1 times plain stream launches; a case whose calls cannot be captured falls back to them.
// Each result says which ("graphed").
static hipStream_t g_st = nullptr;
static bool g_graphed = false;
// OBS_WIN=1: "@obs win <case> <t0> <t1>" (CLOCK_MONOTONIC ns) around the timed batches, so a clock sampler can report
// the gfx clock of exactly that window (cycles per call = ms x clock); off in the benchmark runs
static std::string g_case;
static long long mono_ns() {
  return std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch()).count();
}
static Timing time_fn(const std::function<void(int)>& f, int nrot) {
  hipEvent_t a, b;
  CK(hipEventCreate(&a)); CK(hipEventCreate(&b));
  g_graphed = false;
  if (const char* nc = getenv("KORAT_GRAPH_CALLS")) {  // a fixed number of plain launches inside one window: for
    // per-dispatch counters (obs --pmc serializes and records every dispatch, so the timed loops below are too many)
    const int calls = std::max(1, atoi(nc));
    for (int i = 0; i < std::max(2 * nrot, 4); i++) f(i % nrot);
    CK(hipStreamSynchronize(g_st));
    const long long w0 = mono_ns();
    CK(hipEventRecord(a, g_st));
    for (int i = 0; i < calls; i++) f(i % nrot);
    CK(hipEventRecord(b, g_st));
    CK(hipEventSynchronize(b));
    const long long w1 = mono_ns();
    float ms;
    CK(hipEventElapsedTime(&ms, a, b));
    if (getenv("OBS_WIN")) {
      const char* tag = getenv("KORAT_GRAPH_TAG");
      printf("@obs win %s%s%s %lld %lld\n", g_case.c_str(), tag ? ":" : "", tag ? tag : "", w0, w1);
      fflush(stdout);
    }
    CK(hipEventDestroy(a)); CK(hipEventDestroy(b));
    return {ms / calls, ms / calls, calls};
  }
  if (getenv("KORAT_GRAPH_SINGLE")) {  // latency of one call between events (no back-to-back pipelining)
    // KORAT_GRAPH_DIRTY=MB: each call after a memset of MB (outside the events), so it meets the dirty L2 / MALL lines
    // a decode step leaves (the Gated DeltaNet state write before the projections; kforge 2026-12-09-dirty-fill-small-m-gemm)
    static void* dirty = nullptr;
    const size_t dmb = getenv("KORAT_GRAPH_DIRTY") ? (size_t)atoi(getenv("KORAT_GRAPH_DIRTY")) : 0;
    if (dmb && !dirty) CK(hipMalloc(&dirty, dmb << 20));
    for (int i = 0; i < 20; i++) f(i % nrot);
    std::vector<double> t;
    for (int i = 0; i < 101; i++) {
      if (dmb) CK(hipMemsetAsync(dirty, i & 0xff, dmb << 20, g_st));
      CK(hipEventRecord(a, g_st));
      f(i % nrot);
      CK(hipEventRecord(b, g_st));
      CK(hipEventSynchronize(b));
      float ms;
      CK(hipEventElapsedTime(&ms, a, b));
      t.push_back(ms);
    }
    std::sort(t.begin(), t.end());
    CK(hipEventDestroy(a)); CK(hipEventDestroy(b));
    return {t[50], t[0], 101};
  }
  for (int r = 0; r < nrot; r++) f(r);
  CK(hipStreamSynchronize(g_st));
  CK(hipEventRecord(a, g_st));
  for (int r = 0; r < nrot; r++) f(r);
  CK(hipEventRecord(b, g_st));
  CK(hipEventSynchronize(b));
  float one;
  CK(hipEventElapsedTime(&one, a, b));
  one = std::max(one / nrot, 1e-4f);
  int n = std::max(nrot, (int)std::ceil(25.0 / one));
  n = (n + nrot - 1) / nrot * nrot;
  hipGraphExec_t ge = nullptr;
  if (!getenv("KORAT_GRAPH_NOGRAPH")) {
    hipGraph_t g = nullptr;
    if (hipStreamBeginCapture(g_st, hipStreamCaptureModeRelaxed) == hipSuccess) {
      for (int i = 0; i < n; i++) f(i % nrot);
      if (hipStreamEndCapture(g_st, &g) != hipSuccess || !g || hipGraphInstantiate(&ge, g, nullptr, nullptr, 0) != hipSuccess)
        ge = nullptr;
      if (g) (void)hipGraphDestroy(g);
    }
    (void)hipGetLastError();  // a failed capture leaves an error: the plain loop below is the fallback
    CK(hipStreamSynchronize(g_st));
  }
  g_graphed = ge != nullptr;
  auto batch = [&] {
    if (ge) CK(hipGraphLaunch(ge, g_st));
    else for (int i = 0; i < n; i++) f(i % nrot);
  };
  const int warm = std::max(1, (int)(300.0 / (one * n)));
  for (int w = 0; w < warm; w++) batch();
  std::vector<double> t;
  const long long w0 = mono_ns();
  for (int r = 0; r < 7; r++) {
    CK(hipEventRecord(a, g_st));
    batch();
    CK(hipEventRecord(b, g_st));
    CK(hipEventSynchronize(b));
    float ms;
    CK(hipEventElapsedTime(&ms, a, b));
    t.push_back(ms / n);
  }
  const long long w1 = mono_ns();
  if (getenv("OBS_WIN")) {
    const char* tag = getenv("KORAT_GRAPH_TAG");
    printf("@obs win %s%s%s %lld %lld\n", g_case.c_str(), tag ? ":" : "", tag ? tag : "", w0, w1);
    fflush(stdout);
  }
  CK(hipEventDestroy(a)); CK(hipEventDestroy(b));
  if (ge) CK(hipGraphExecDestroy(ge));
  std::sort(t.begin(), t.end());
  return {t[3], t[0], n};
}

// ---------------------------------------------------------------- cases
// the engine pads weight rows of a multiple of 4 KiB by 128 bytes (RowPlace::pad); activations follow
static long padded(long K, DT t) { return dt_bytes(t, K) % 4096 == 0 ? K + (long)(128 * 8 / kern::dt_bits(t)) : K; }

// rows from which batched-decode linears take the skinny kernel (as the engine, llm/model.cpp use_skinny: 5 with
// 16-bit activations, 9 with 8-bit ones); KORAT_SKINNY_MIN to experiment
static int skinny_min(DT xt) {
  static const int v = getenv("KORAT_SKINNY_MIN") ? atoi(getenv("KORAT_SKINNY_MIN")) : 0;
  return v > 0 ? v : (xt == DT::I8 || xt == DT::FP8) ? 9 : 5;
}

static json run_gemm(const json& c, bool gemv) {
  const int M = c["M"], N = c["N"], K = c["K"];
  const DT xt = parse_dt(c["xt"]), wt = parse_dt(c["wt"]);
  const long ldw = padded(K, wt), ldx = padded(K, xt);
  const size_t xb = dt_bytes(xt, (size_t)M * ldx), wb = dt_bytes(wt, (size_t)N * ldw);
  const int nrot = rot_count(xb + wb);
  std::vector<void*> X(nrot), W(nrot);
  std::vector<float*> SX(nrot), SW(nrot);
  const float xs = xt == DT::FP8 ? 8.f : 1.f;
  for (int r = 0; r < nrot; r++) {
    X[r] = dfill(xt, (size_t)M * ldx, xs);
    W[r] = dfill(wt, (size_t)N * ldw, wt == DT::FP8 ? 8.f : 0.02f);
    SX[r] = dfillf(M, 0.f, 0.01f);
    SW[r] = dfillf(N, 0.f, 0.001f);
  }
  void* out = dalloc((size_t)M * N * 4);
  std::string path;
  std::function<void(int)> f;
  if (gemv && M < skinny_min(xt) && kern::gemv_supported(xt, wt, M, K)) {
    path = "gemv";
    f = [&](int r) {
      kern::GemvA g;
      g.x = X[r]; g.ldx = ldx; g.xt = xt; g.sx = SX[r];
      g.w = W[r]; g.ldw = ldw; g.wt = wt; g.sw = SW[r];
      g.M = M; g.N = N; g.K = K; g.out = out; g.ldo = N;
      kern::gemv(g, g_st);
    };
  } else if (gemv && M >= skinny_min(xt) && kern::skinny_supported(xt, wt, M, N, K, false) && !getenv("KORAT_SKINNY_MAX")) {
    path = "skinny";  // batched decode rows, as the LLM engine runs them
    f = [&](int r) {
      kern::GemvA g;
      g.x = X[r]; g.ldx = ldx; g.xt = xt; g.sx = SX[r];
      g.w = W[r]; g.ldw = ldw; g.wt = wt; g.sw = SW[r];
      g.M = M; g.N = N; g.K = K; g.out = out; g.ldo = N;
      kern::gemm_skinny(g, g_st, korat::sched::skinny_shape(xt, wt, M, N, K));
    };
  } else {
    // optional "epi": "glu" (paired SwiGLU rows, bf16 [M, N / 2]) or "add" (fp32 residual add), as the LLM's FFN
    const std::string epi = c.value("epi", std::string());
    path = epi.empty() ? "gemm" : "gemm+" + epi;
    f = [&](int r) {
      kern::GemmA g{X[r], ldx, xt, SX[r], W[r], ldw, wt, SW[r], M, N, K};
      if (epi == "glu") {
        korat::rt::gemm_swiglu(g, out, N / 2, false, g_st);
        return;
      }
      kern::GemmOut o;
      o.out = out; o.ldo = N;
      if (epi == "add") o.mode = kern::OutMode::AddF32;
      korat::rt::gemm(g, o, g_st);
    };
  }
  Timing t = time_fn(f, nrot);
  const double flop = 2.0 * M * N * K;
  return {{"ms", t.ms}, {"min_ms", t.min_ms}, {"tflops", flop / t.ms / 1e9},
          {"gbps", (double)(xb + wb + (size_t)M * N * 2) / t.ms / 1e6}, {"path", path}, {"rot", nrot}};
}

static json run_attn(const json& c) {
  const int Mq = c["Mq"], Nk = c["Nk"], H = c["H"], Hkv = c["Hkv"], D = c["D"];
  const bool causal = c["causal"].get<int>(), vt = c["vt"].get<int>();
  const size_t qn = (size_t)Mq * H * D, kn = (size_t)Nk * Hkv * D;
  const int nrot = rot_count((qn + 2 * kn) * 2);
  const int pad = (Nk + 63) / 64 * 64;
  std::vector<bf16_t*> Q(nrot), Kc(nrot), V(nrot);
  for (int r = 0; r < nrot; r++) {
    Q[r] = (bf16_t*)dfill(DT::BF16, qn);
    Kc[r] = (bf16_t*)dfill(DT::BF16, kn);
    V[r] = (bf16_t*)dfill(DT::BF16, vt ? (size_t)Hkv * D * pad : kn);  // V^T per head, keys padded to 64
  }
  bf16_t* O = (bf16_t*)dalloc(qn * 2);
  std::vector<int> lo(Mq, 0), hi(Mq);
  for (int q = 0; q < Mq; q++) hi[q] = causal ? std::min(Nk, q + 1 + (Nk - Mq)) : Nk;
  int* dlo = (int*)dalloc(Mq * 4);
  int* dhi = (int*)dalloc(Mq * 4);
  CK(hipMemcpy(dlo, lo.data(), Mq * 4, hipMemcpyHostToDevice));
  CK(hipMemcpy(dhi, hi.data(), Mq * 4, hipMemcpyHostToDevice));
  // KORAT_GRAPH_ATTN8=1 (DiT cases, V^T): int8 Q / K with per-(token, head) scales, the engine's "attn": "int8" path
  const bool qk8 = vt && getenv("KORAT_GRAPH_ATTN8") && atoi(getenv("KORAT_GRAPH_ATTN8"));
  std::vector<int8_t*> Q8(qk8 ? nrot : 0), K8(qk8 ? nrot : 0);
  std::vector<float*> SQ(qk8 ? nrot : 0), SK(qk8 ? nrot : 0);
  for (int r = 0; qk8 && r < nrot; r++) {
    Q8[r] = (int8_t*)dfill(DT::I8, qn);
    K8[r] = (int8_t*)dfill(DT::I8, kn);
    SQ[r] = dfillf((size_t)Mq * H, 1e-3f, 1e-2f);
    SK[r] = dfillf((size_t)Nk * Hkv, 1e-3f, 1e-2f);
  }
  auto f = [&](int r) {
    kern::AttnArgs a;
    a.q = Q[r]; a.q_ts = (long)H * D; a.q_hs = D;
    a.ka = Kc[r]; a.va = V[r]; a.a_ts = (long)Hkv * D; a.a_hs = D; a.lenA = Nk;
    a.kb = Kc[r]; a.vb = V[r]; a.b_ts = (long)Hkv * D; a.b_hs = D; a.lenB = 0;
    a.o = O; a.o_ts = (long)H * D; a.o_hs = D;
    a.Mq = Mq; a.heads = H; a.heads_per_kv = H / Hkv; a.d = D; a.scale = 1.f / std::sqrt((float)D);
    if (vt) { a.v_trans = true; a.a_vhs = a.b_vhs = (long)D * pad; a.a_vds = a.b_vds = pad; }
    if (causal) a.kv_hi = dhi;
    if (qk8) {
      a.qk8 = true; a.kv_heads = Hkv;
      a.q8 = Q8[r]; a.sq = SQ[r]; a.ka8 = a.kb8 = K8[r]; a.ska = a.skb = SK[r];
    }
    korat::rt::attention(a, g_st);
  };
  // causal GQA (the LLM's prefill): the engine's paged kernel reads K / V from pages of kern::KV_PAGE tokens
  // (identity page table here; the K / V buffers above are the pools, sized to whole pages)
  const bool paged = causal && Nk >= Mq && kern::attn_prefill_supported(H, Hkv, D) && !getenv("KORAT_GRAPH_FLAT_ATTN");
  const int maxp = (Nk + kern::KV_PAGE - 1) / kern::KV_PAGE;
  int* dptab = nullptr;
  std::vector<bf16_t*> KP, VP;
  if (paged) {
    std::vector<int> ptab(maxp);
    for (int i = 0; i < maxp; i++) ptab[i] = i;
    dptab = (int*)dalloc(maxp * 4);
    CK(hipMemcpy(dptab, ptab.data(), maxp * 4, hipMemcpyHostToDevice));
    for (int r = 0; r < nrot; r++) {
      KP.push_back((bf16_t*)dfill(DT::BF16, (size_t)maxp * kern::KV_PAGE * Hkv * D));
      VP.push_back((bf16_t*)dfill(DT::BF16, (size_t)maxp * kern::KV_PAGE * Hkv * D));
    }
  }
  auto fp = [&](int r) {
    kern::AttnPreA a;
    a.q = Q[r]; a.ldq = (long)H * D;
    a.kv.k = KP[r]; a.kv.v = VP[r]; a.kv.ptab = dptab; a.kv.maxp = maxp; a.kv.kv_heads = Hkv;
    a.slot = 0; a.start = Nk - Mq; a.n = Mq; a.heads = H; a.scale = 1.f / std::sqrt((float)D);
    a.out = O; a.ldo = (long)H * D;
    korat::rt::attn_prefill(a, g_st);
  };
  Timing t = paged ? time_fn(fp, nrot) : time_fn(f, nrot);
  // causal: count only the unmasked half
  const double flop = 4.0 * Mq * (double)Nk * H * D * (causal ? 0.5 : 1.0);
  return {{"ms", t.ms}, {"min_ms", t.min_ms}, {"tflops", flop / t.ms / 1e9}, {"rot", nrot},
          {"path", paged ? "attn_prefill (paged)" : qk8 ? "attention (int8 QK)" : "attention"}};
}

static json run_attn_dec(const json& c) {
  const int items = c["items"], ctx = c["ctx"], H = c["H"], Hkv = c["Hkv"], D = c["D"];
  // paged pools (pages of kern::KV_PAGE tokens; item i owns pages [i maxp, (i + 1) maxp)): traffic counts ctx tokens
  const int maxp = (ctx + kern::KV_PAGE - 1) / kern::KV_PAGE;
  const size_t kv = (size_t)items * ctx * Hkv * D, pool = (size_t)items * maxp * kern::KV_PAGE * Hkv * D;
  const int nrot = rot_count(pool * 4);
  std::vector<bf16_t*> Kc(nrot), V(nrot), Q(nrot);
  for (int r = 0; r < nrot; r++) {
    Kc[r] = (bf16_t*)dfill(DT::BF16, pool);
    V[r] = (bf16_t*)dfill(DT::BF16, pool);
    Q[r] = (bf16_t*)dfill(DT::BF16, (size_t)items * H * D);
  }
  std::vector<int> ptab((size_t)items * maxp);
  for (size_t i = 0; i < ptab.size(); i++) ptab[i] = (int)i;
  int* dptab = (int*)dalloc(ptab.size() * 4);
  CK(hipMemcpy(dptab, ptab.data(), ptab.size() * 4, hipMemcpyHostToDevice));
  bf16_t* O = (bf16_t*)dalloc((size_t)items * H * D * 2);
  std::vector<int> slot(items), len(items, ctx);
  for (int i = 0; i < items; i++) slot[i] = i;
  int* dslot = (int*)dalloc(items * 4);
  int* dlen = (int*)dalloc(items * 4);
  CK(hipMemcpy(dslot, slot.data(), items * 4, hipMemcpyHostToDevice));
  CK(hipMemcpy(dlen, len.data(), items * 4, hipMemcpyHostToDevice));
  float* scr = (float*)dalloc(korat::rt::attn_decode_scratch(items, H, ctx, Hkv));
  // split-merge counters as the engine passes them (llm/model.cpp: one launch); KORAT_ATTN_DEC_COMB = separate merge
  int* sync = (int*)dalloc((size_t)items * Hkv * 4);
  CK(hipMemset(sync, 0, (size_t)items * Hkv * 4));
  const bool comb2 = getenv("KORAT_ATTN_DEC_COMB") != nullptr;
  auto f = [&](int r) {
    kern::AttnDecA a;
    a.q = Q[r]; a.ldq = (long)H * D;
    a.kv.k = Kc[r]; a.kv.v = V[r]; a.kv.ptab = dptab; a.kv.maxp = maxp; a.kv.kv_heads = Hkv;
    a.slot = dslot; a.len = dlen; a.items = items; a.heads = H; a.kv_heads = Hkv; a.max_len = ctx;
    a.scale = 1.f / std::sqrt((float)D); a.out = O; a.ldo = (long)H * D; a.scratch = scr;
    if (!comb2) a.sync = sync;
    korat::rt::attn_decode(a, g_st);
  };
  Timing t = time_fn(f, nrot);
  return {{"ms", t.ms}, {"min_ms", t.min_ms}, {"gbps", (double)kv * 4 / t.ms / 1e6}, {"rot", nrot}};
}

static json run_gdn(const json& c) {
  const int M = c["M"], nk = c["nk"], nv = c["nv"], dk = c["dk"], dv = c["dv"];
  const bool decode = c["mode"] == "decode";
  const int C = 2 * nk * dk + nv * dv, VD = nv * dv;
  // decode: M sequences (one token each, own states); prefill: one sequence of M tokens
  const int seqs = decode ? M : 1;
  const size_t in_b = (size_t)M * (C + VD + 2 * nv) * 2, st_b = (size_t)seqs * ((size_t)nv * dk * dv + 3 * C) * 4;
  const int nrot = rot_count(in_b + st_b);
  std::vector<bf16_t*> MZ(nrot), AB(nrot);
  std::vector<float*> REC(nrot), CONV(nrot);
  for (int r = 0; r < nrot; r++) {
    MZ[r] = (bf16_t*)dfill(DT::BF16, (size_t)M * (C + VD));
    AB[r] = (bf16_t*)dfill(DT::BF16, (size_t)M * 2 * nv);
    REC[r] = dfillf((size_t)seqs * nv * dk * dv, 0.01f);
    CONV[r] = dfillf((size_t)seqs * 3 * C, 0.1f);
  }
  float* conv_w = dfillf((size_t)C * 4, 0.3f);
  float* A_log = dfillf(nv, 0.5f);
  float* dt_bias = dfillf(nv, 0.5f);
  float* norm_w = dfillf(dv, 0.1f, 1.f);
  bf16_t* out = (bf16_t*)dalloc((size_t)M * VD * 2);
  std::function<void(int)> f;
  float *dq = nullptr, *dk_ = nullptr, *dvv = nullptr, *dqk = nullptr, *dg = nullptr, *dor = nullptr, *scr = nullptr;
  int* dslot = nullptr;
  if (decode) {
    scr = (float*)dalloc(kern::gdn_decode_scratch(M, nk, nv, dk, dv) * 4);
    std::vector<int> slot(M);
    for (int i = 0; i < M; i++) slot[i] = i;
    dslot = (int*)dalloc(M * 4);
    CK(hipMemcpy(dslot, slot.data(), M * 4, hipMemcpyHostToDevice));
    // slice / conv-state counters as the engine passes them (llm/model.cpp); KORAT_GDN_NOSYNC: none (path 0 always)
    int* gsync = nullptr;
    if (!getenv("KORAT_GDN_NOSYNC")) {
      gsync = (int*)dalloc((size_t)M * (nv + nk) * 4);
      CK(hipMemset(gsync, 0, (size_t)M * (nv + nk) * 4));
    }
    f = [&, gsync](int r) {
      kern::GdnDecA g;
      g.mixed = MZ[r]; g.ldm = C + VD; g.ab = AB[r]; g.ldab = 2 * nv; g.z = MZ[r] + C; g.ldz = C + VD;
      g.conv_w = conv_w; g.A_log = A_log; g.dt_bias = dt_bias; g.norm_w = norm_w;
      g.conv_state = CONV[r]; g.conv_stride = 3L * C; g.rec_state = REC[r]; g.rec_stride = (long)nv * dk * dv;
      g.slot = dslot; g.M = M; g.nk = nk; g.nv = nv; g.dk = dk; g.dv = dv; g.scratch = scr; g.out = out; g.ldo = VD;
      g.sync = gsync;
      korat::rt::gdn_decode(g, g_st);
    };
  } else {
    dq = (float*)dalloc((size_t)M * nk * dk * 4); dk_ = (float*)dalloc((size_t)M * nk * dk * 4);
    dvv = (float*)dalloc((size_t)M * VD * 4); dqk = (float*)dalloc((size_t)M * nk * 4);
    dg = (float*)dalloc((size_t)M * nv * 2 * 4); dor = (float*)dalloc((size_t)M * VD * 4);
    f = [&](int r) {
      kern::DeltaArgs d;
      d.mixed = MZ[r]; d.ldm = C + VD; d.ab = AB[r]; d.ldab = 2 * nv; d.z = MZ[r] + C; d.ldz = C + VD;
      d.conv_w = conv_w; d.conv_state = CONV[r]; d.A_log = A_log; d.dt_bias = dt_bias; d.norm_w = norm_w;
      d.state = REC[r]; d.q = dq; d.k = dk_; d.v = dvv; d.qk = dqk; d.gates = dg; d.o = dor; d.out = out; d.ldo = VD;
      d.M = M; d.nk = nk; d.nv = nv; d.dk = dk; d.dv = dv; d.chunked = true;
      kern::delta_rule(d, g_st);
    };
  }
  Timing t = time_fn(f, nrot);
  return {{"ms", t.ms}, {"min_ms", t.min_ms}, {"tok_per_s", M / t.ms * 1e3}, {"rot", nrot}};
}

// Expert compute of one MoE layer for T tokens with a fixed random routing (k distinct experts per token): the
// engine's GPU work after routing reaches the host (GEMV entries for experts with < 24 rows, gathered grouped GEMMs
// for the rest, scatter, weighted combine).
static json run_moe(const json& c) {
  const int T = c["T"], E = c["E"], k = c["k"], H = c["H"], I = c["I"];
  const DT wt = parse_dt(c["wt"]);
  // xt (optional, default bf16): quantised expert activations as the engine runs them (llm/moe.cpp): the token rows'
  // codes once per call, the SwiGLU rows' codes per path before down; int8 / int4 weights with Hadamard groups
  const DT xt = c.contains("xt") ? parse_dt(c["xt"]) : DT::BF16;
  const bool qa = xt != DT::BF16;
  auto rot_group = [](int K) { return K % 256 == 0 ? 256 : K % 64 == 0 ? 64 : K % 16 == 0 ? 16 : 0; };
  const int rgu = qa && (wt == DT::I8 || wt == DT::I4) ? rot_group(H) : 0;
  const int rdn = qa && (wt == DT::I8 || wt == DT::I4) ? rot_group(I) : 0;
  const size_t xbits = kern::dt_bits(xt);
  std::mt19937 rng(1234);
  std::vector<std::vector<int>> pairs(E);  // pair p = token * k + j
  std::vector<float> wts((size_t)T * k);
  for (int t = 0; t < T; t++) {
    std::vector<int> ex(E);
    for (int e = 0; e < E; e++) ex[e] = e;
    std::shuffle(ex.begin(), ex.end(), rng);
    for (int j = 0; j < k; j++) { pairs[ex[j]].push_back(t * k + j); wts[(size_t)t * k + j] = 1.f / k; }
  }
  // all E experts resident (the routed set is what is read)
  const size_t egu = (size_t)2 * I * H, edn = (size_t)H * I;
  // routed weights cold in MALL / L2, as in a model, where each layer reads other experts: call r routes through
  // permutation r % nws of the experts (same row counts per used expert, other weights). Default: enough permutations
  // that the routed weights of the rotation pass 256 MiB (at most 32; 2026-12-15, before: one routing, so T1's 8
  // experts stayed resident in MALL across calls, which no model sees); KORAT_MOE_WSETS=N forces N (1 = warm)
  int used0 = 0;
  for (int e = 0; e < E; e++) used0 += !pairs[e].empty();
  const double rbytes = (double)used0 * dt_bytes(wt, egu + edn);
  const int nws = getenv("KORAT_MOE_WSETS") ? std::max(1, atoi(getenv("KORAT_MOE_WSETS")))
                                            : (int)std::max(1.0, std::min(32.0, std::ceil(268435456.0 / rbytes)));
  std::vector<void*> wgu(E), wdn(E);
  std::vector<float*> sgu(E), sdn(E);
  for (int e = 0; e < E; e++) {
    wgu[e] = dfill(wt, egu, wt == DT::FP8 ? 8.f : 0.02f);
    wdn[e] = dfill(wt, edn, wt == DT::FP8 ? 8.f : 0.02f);
    sgu[e] = dfillf(2 * I, 0.f, 0.001f);
    sdn[e] = dfillf(H, 0.f, 0.001f);
  }
  std::vector<std::vector<int>> perm(nws, std::vector<int>(E));
  for (int s = 0; s < nws; s++) {
    for (int e = 0; e < E; e++) perm[s][e] = e;
    if (s) std::shuffle(perm[s].begin(), perm[s].end(), rng);
  }
  const int nrot = std::max(2, nws);
  std::map<const void*, int> widx;  // weight / scale pointer -> kind * E + expert
  for (int e = 0; e < E; e++) { widx[wgu[e]] = e; widx[wdn[e]] = e + E; widx[sgu[e]] = e + 2 * E; widx[sdn[e]] = e + 3 * E; }
  auto wset = [&](const void* p, int s) -> void* {
    if (!p || s == 0) return (void*)p;
    const int i = widx.at(p), kind = i / E, e = perm[s][i % E];
    return kind == 0 ? wgu[e] : kind == 1 ? wdn[e] : kind == 2 ? (void*)sgu[e] : (void*)sdn[e];
  };
  std::vector<bf16_t*> X(nrot);
  for (int r = 0; r < nrot; r++) X[r] = (bf16_t*)dfill(DT::BF16, (size_t)T * H);
  const int P = T * k;
  bf16_t* hbuf = (bf16_t*)dalloc((size_t)P * I * 2);  // SwiGLU rows by slot (as the engine: GEMV, skinny, GEMM paths in turn)
  // y: fp32 pair rows, or bf16 with the opt-in KORAT_LOSSY=moe-bf16 (as llm/moe.cpp; fused path only)
  const bool yb = korat::sched::lossy().moe_bf16;
  const kern::OutMode ymode = yb ? kern::OutMode::StoreBF16 : kern::OutMode::StoreF32;
  float* y = (float*)dalloc((size_t)P * H * (yb ? 2 : 4));
  float* outf = (float*)dalloc((size_t)T * H * 4);
  float* dw = (float*)dalloc(wts.size() * 4);
  CK(hipMemcpy(dw, wts.data(), wts.size() * 4, hipMemcpyHostToDevice));
  void* xq = qa ? dalloc((size_t)T * H * xbits / 8) : nullptr;
  float* xs = qa ? (float*)dalloc((size_t)T * 4) : nullptr;
  void* hq = qa ? dalloc((size_t)P * I * xbits / 8) : nullptr;
  float* hs = qa ? (float*)dalloc((size_t)P * 4) : nullptr;
  const void* xd = qa ? hq : (const void*)hbuf;  // down input rows (by slot) and their scales
  const size_t xdrb = (size_t)I * (qa ? xbits : 16) / 8;
  // plan (host), as the engine (llm/moe.cpp, runtime/sched/moe.cpp moe_paths): experts by routed rows into GEMV
  // entries / skinny entries by row tiles / grouped GEMM problems, h slots assigned path by path
  const bool sk_ok = kern::moe_skinny_supported(wt, 2 * I, H, xt) && kern::moe_skinny_supported(wt, H, I, xt);
  const korat::sched::MoePaths mp = korat::sched::moe_paths(wt, sk_ok, xt);
  std::vector<int> gvx, skx[3], gexp;
  for (int e = 0; e < E; e++) {
    const int n = (int)pairs[e].size();
    if (!n) continue;
    if (n >= mp.gemm_min) gexp.push_back(e);
    else if (sk_ok && n >= mp.sk_min && n <= kern::kSkinnyMaxM) skx[n <= 16 ? 0 : n <= 32 ? 1 : 2].push_back(e);
    else gvx.push_back(e);
  }
  int slot = 0;
  std::vector<kern::MoeEntry> ent, ent2;
  const int gv0 = slot;
  for (int e : gvx) {
    const int n = (int)pairs[e].size();
    for (int i0 = 0; i0 < n; i0 += 8) {
      kern::MoeEntry g{}, d{};
      g.w = wgu[e]; g.sw = sgu[e]; d.w = wdn[e]; d.sw = sdn[e];
      g.n = d.n = std::min(8, n - i0);
      for (int i = 0; i < g.n; i++) {
        g.row[i] = pairs[e][i0 + i] / k;
        g.out[i] = d.row[i] = slot++;
        d.out[i] = pairs[e][i0 + i];
      }
      ent.push_back(g);
      ent2.push_back(d);
    }
  }
  const int ngv = slot - gv0, sk0 = slot;
  std::vector<kern::MoeSkEntry> sk[3][2];  // [class][gate_up, down]
  for (int cl = 0; cl < 3; cl++)
    for (int e : skx[cl]) {
      const int n = (int)pairs[e].size();
      kern::MoeSkEntry a{}, b{};
      a.w = wgu[e]; a.sw = sgu[e]; a.n = n;
      b.w = wdn[e]; b.sw = sdn[e]; b.n = n;
      for (int i = 0; i < n; i++) { a.row[i] = pairs[e][i] / k; a.out[i] = b.row[i] = slot++; b.out[i] = pairs[e][i]; }
      sk[cl][0].push_back(a);
      sk[cl][1].push_back(b);
    }
  const int nskr = slot - sk0, gm0 = slot;
  std::vector<int> rows, prs;
  for (int e : gexp)
    for (int p : pairs[e]) { rows.push_back(p / k); prs.push_back(p); }
  slot += (int)rows.size();
  std::vector<kern::MoeEntry*> dents(nws, nullptr);
  if (!ent.empty()) {
    ent.insert(ent.end(), ent2.begin(), ent2.end());
    for (int s = 0; s < nws; s++) {
      std::vector<kern::MoeEntry> q = ent;
      for (auto& x : q) { x.w = wset(x.w, s); x.sw = (const float*)wset(x.sw, s); }
      dents[s] = (kern::MoeEntry*)dalloc(q.size() * sizeof(kern::MoeEntry));
      CK(hipMemcpy(dents[s], q.data(), q.size() * sizeof(kern::MoeEntry), hipMemcpyHostToDevice));
    }
  }
  const int nent = (int)ent.size() / 2, ng = (int)rows.size();
  int *drows = nullptr, *dprs = nullptr;
  bf16_t* xg = nullptr;
  float* yg = nullptr;
  std::vector<kern::GemmProb*> dpds(nws, nullptr);
  int tg = 0, td = 0;
  const bool fuse = !getenv("KORAT_MOE_FUSE") || atoi(getenv("KORAT_MOE_FUSE"));
  if (qa && !fuse) { fprintf(stderr, "moe: KORAT_MOE_FUSE=0 has 16-bit activations only\n"); exit(2); }
  if (yb && !fuse) { fprintf(stderr, "moe: KORAT_LOSSY=moe-bf16 needs the fused path\n"); exit(2); }
  if (getenv("KORAT_GROUPED_CFG")) korat::sched::gemm_grouped_set_cfg(atoi(getenv("KORAT_GROUPED_CFG")));  // tile experiment knob
  std::vector<kern::GemmProb> pg0;  // fused: gate / up problems of rotation 0 (X[r] per call is patched in dpgr[r])
  std::vector<kern::GemmProb*> dpgr(nrot, nullptr);
  if (ng) {
    drows = (int*)dalloc(ng * 4); dprs = (int*)dalloc(ng * 4);
    CK(hipMemcpy(drows, rows.data(), ng * 4, hipMemcpyHostToDevice));
    CK(hipMemcpy(dprs, prs.data(), ng * 4, hipMemcpyHostToDevice));
    if (!fuse) { xg = (bf16_t*)dalloc((size_t)ng * H * 2); yg = (float*)dalloc((size_t)ng * H * 4); }
    std::vector<kern::GemmProb> pg, pd;
    long off = gm0;
    const bool qz = kern::dt_quantized(wt);
    for (int e : gexp) {
      const int n = (int)pairs[e].size();
      // as the engine (llm/moe.cpp): gate / up gather their token rows of X by index, down scatters to the pair rows
      // of y by index; KORAT_MOE_FUSE=0: the earlier gather / contiguous GEMMs / scatter passes
      if (fuse) {
        pg.push_back({qa ? xq : (const void*)X[0], wgu[e], qz ? sgu[e] : nullptr, hbuf + off * I, n, tg});
        pg.back().xrow = drows + (off - gm0);
        pg.back().sx = xs;
        pd.push_back({(const uint8_t*)xd + off * xdrb, wdn[e], qz ? sdn[e] : nullptr, y, n, td});
        pd.back().orow = dprs + (off - gm0);
        pd.back().sx = qa ? hs + off : nullptr;
      } else {
        pg.push_back({xg + (off - gm0) * H, wgu[e], qz ? sgu[e] : nullptr, hbuf + off * I, n, tg});
        pd.push_back({hbuf + off * I, wdn[e], qz ? sdn[e] : nullptr, yg + (off - gm0) * H, n, td});
      }
      tg += korat::rt::gemm_grouped_tiles(n, 2 * I, xt);
      td += korat::rt::gemm_grouped_tiles(n, H, xt);
      off += n;
    }
    pg0 = pg;
    for (int s = 0; s < nws; s++) {
      std::vector<kern::GemmProb> q = pd;
      for (auto& p : q) { p.w = wset(p.w, s); p.sw = (const float*)wset(p.sw, s); }
      dpds[s] = (kern::GemmProb*)dalloc(q.size() * sizeof(kern::GemmProb));
      CK(hipMemcpy(dpds[s], q.data(), q.size() * sizeof(kern::GemmProb), hipMemcpyHostToDevice));
    }
    for (int r = 0; r < nrot; r++) {
      std::vector<kern::GemmProb> q = pg0;
      for (auto& p : q) { if (fuse && !qa) p.x = X[r]; p.w = wset(p.w, r % nws); p.sw = (const float*)wset(p.sw, r % nws); }
      dpgr[r] = (kern::GemmProb*)dalloc(q.size() * sizeof(kern::GemmProb));
      CK(hipMemcpy(dpgr[r], q.data(), q.size() * sizeof(kern::GemmProb), hipMemcpyHostToDevice));
    }
  }
  const int ngemm = (int)gexp.size();
  std::vector<kern::MoeSkEntry*> dskv(nws * 6, nullptr);  // [set][class][gate_up, down]
  int nsk = 0;
  for (int cl = 0; cl < 3; cl++)
    for (int p = 0; p < 2; p++)
      if (!sk[cl][p].empty()) {
        for (int s = 0; s < nws; s++) {
          std::vector<kern::MoeSkEntry> q = sk[cl][p];
          for (auto& x : q) { x.w = wset(x.w, s); x.sw = (const float*)wset(x.sw, s); }
          kern::MoeSkEntry*& d = dskv[s * 6 + cl * 2 + p];
          d = (kern::MoeSkEntry*)dalloc(q.size() * sizeof(kern::MoeSkEntry));
          CK(hipMemcpy(d, q.data(), q.size() * sizeof(kern::MoeSkEntry), hipMemcpyHostToDevice));
        }
        nsk += p == 0 ? (int)sk[cl][p].size() : 0;
      }
  // KORAT_MOE_PARTS=mask (timing of one stage): 1 gate / up (with the input rows' codes), 2 down (with h's codes),
  // 4 combine (default 7)
  const int parts = getenv("KORAT_MOE_PARTS") ? atoi(getenv("KORAT_MOE_PARTS")) : 7;
  auto quant_h = [&](int r0, int n) {
    if (!qa || n <= 0 || !(parts & 2)) return;
    kern::QuantArgs q;
    q.x = hbuf + (size_t)r0 * I; q.ldx = I; q.M = n; q.K = I; q.pro = kern::Pro::BF16; q.group = rdn;
    q.q = (uint8_t*)hq + (size_t)r0 * I * xbits / 8; q.ldq = I; q.qt = xt; q.sq = hs + r0;
    q.wave_rows = true;  // as llm/moe.cpp
    kern::quant_rows(q, g_st);
  };
  auto f = [&](int r) {
    kern::MoeSkEntry* const* dsk3 = dskv.data() + (r % nws) * 6;
    auto dsk = [&](int cl, int p) { return dsk3[cl * 2 + p]; };
    kern::MoeEntry* dent = dents[r % nws];
    kern::GemmProb* dpd = dpds.empty() ? nullptr : dpds[r % nws];
    if (qa && (parts & 1)) {
      kern::QuantArgs q;
      q.x = X[r]; q.ldx = H; q.M = T; q.K = H; q.pro = kern::Pro::BF16; q.group = rgu;
      q.q = xq; q.ldq = H; q.qt = xt; q.sq = xs;
      kern::quant_rows(q, g_st);
    }
    const void* xgu = qa ? xq : (const void*)X[r];
    if (nent) {
      if (parts & 1) kern::moe_gemv(dent, nent, xgu, H, wt, 2 * I, H, true, hbuf, I, kern::OutMode::StoreBF16, g_st, 0, xt, xs);
      quant_h(gv0, ngv);
      if (parts & 2) kern::moe_gemv(dent + nent, nent, xd, I, wt, H, I, false, y, H, ymode, g_st, 0, xt, hs);
    }
    for (int cl = 0; cl < 3; cl++)
      if (dsk(cl, 0) && (parts & 1))
        kern::moe_skinny(dsk(cl, 0), (int)sk[cl][0].size(), 16 << cl, xgu, H, wt, 2 * I, H, true, hbuf, I,
                         kern::OutMode::StoreBF16, g_st, xt, xs);
    quant_h(sk0, nskr);
    for (int cl = 0; cl < 3; cl++)
      if (dsk(cl, 1) && (parts & 2))
        kern::moe_skinny(dsk(cl, 1), (int)sk[cl][1].size(), 16 << cl, xd, I, wt, H, I, false, y, H, ymode, g_st, xt, hs);
    if (ng) {
      if (!fuse) kern::gather_bf16(X[r], H, drows, ng, H, xg, H, g_st);
      kern::GemmA a{};
      a.xt = xt; a.ldx = H; a.wt = wt; a.ldw = H; a.N = 2 * I; a.K = H;
      kern::GemmOut og;
      og.ldo = I;
      if (parts & 1) korat::rt::gemm_grouped(a, dpgr[r], ngemm, tg, true, og, g_st);
      quant_h(gm0, ng);
      kern::GemmA b{};
      b.xt = xt; b.ldx = I; b.wt = wt; b.ldw = I; b.N = H; b.K = I;
      kern::GemmOut od;
      od.ldo = H; od.mode = ymode;
      if (parts & 2) korat::rt::gemm_grouped(b, dpd, ngemm, td, false, od, g_st);
      if (!fuse) kern::scatter_rows(yg, H, dprs, ng, y, H, H, g_st);
    }
    if (parts & 4) {
      if (yb) kern::moe_combine2((const bf16_t*)y, nullptr, nullptr, H, dw, T, k, H, outf, H, g_st);
      else kern::moe_combine(y, H, dw, T, k, H, outf, H, g_st);
    }
  };
  // KORAT_MOE_HASH=1: one call on zeroed y / out, FNV-1a of the pair outputs y and the combined out (bit compare of paths)
  std::string hy, ho;
  if (getenv("KORAT_MOE_HASH") && atoi(getenv("KORAT_MOE_HASH"))) {
    CK(hipMemset(y, 0, (size_t)P * H * (yb ? 2 : 4)));
    CK(hipMemset(outf, 0, (size_t)T * H * 4));
    f(0);
    CK(hipDeviceSynchronize());
    auto fnv = [](const float* d, size_t n) {
      std::vector<uint32_t> h(n);
      CK(hipMemcpy(h.data(), d, n * 4, hipMemcpyDeviceToHost));
      uint64_t v = 1469598103934665603ull;
      for (uint32_t u : h) { v ^= u; v *= 1099511628211ull; }
      char b[24];
      snprintf(b, sizeof b, "%016llx", (unsigned long long)v);
      return std::string(b);
    };
    hy = fnv(y, (size_t)P * H / (yb ? 2 : 1));
    ho = fnv(outf, (size_t)T * H);
  }
  Timing t = time_fn(f, nrot);
  int used = 0;
  for (int e = 0; e < E; e++) used += !pairs[e].empty();
  const double wbytes = (double)used * dt_bytes(wt, egu + edn);
  json r = {{"ms", t.ms}, {"min_ms", t.min_ms}, {"experts_used", used}, {"wsets", nws}, {"xt", kern::dt_name(xt)}, {"gemm_experts", ngemm}, {"skinny_experts", nsk},
            {"tflops", 2.0 * P * (egu + edn) / t.ms / 1e9}, {"weight_gbps", wbytes / t.ms / 1e6}, {"fused", fuse}};
  if (!hy.empty()) { r["hash_y"] = hy; r["hash_out"] = ho; }
  return r;
}

// FNV-1a over a device buffer (bit compare of kernel versions)
static std::string fnv_dev(const void* d, size_t bytes) {
  std::vector<uint8_t> h(bytes);
  CK(hipMemcpy(h.data(), d, bytes, hipMemcpyDeviceToHost));
  uint64_t v = 1469598103934665603ull;
  for (uint8_t u : h) { v ^= u; v *= 1099511628211ull; }
  char b[24];
  snprintf(b, sizeof b, "%016llx", (unsigned long long)v);
  return std::string(b);
}

static json run_conv(const json& c) {
  const int H = c["H"], W = c["W"], Cin = c["Cin"], Cout = c["Cout"], kk = c["k"], stride = c["stride"], pad = c["pad"],
            ups = c["ups"];
  const int Cinp = (Cin + 31) / 32 * 32, Coutp = (Cout + 15) / 16 * 16;
  const int Hi = ups ? 2 * H : H, Wi = ups ? 2 * W : W;
  const int Ho = (Hi + 2 * pad - kk) / stride + 1, Wo = (Wi + 2 * pad - kk) / stride + 1;
  const size_t inb = (size_t)H * W * Cinp * 2, wb = (size_t)Coutp * kk * kk * Cinp * 2;
  const int nrot = rot_count(inb);
  std::vector<bf16_t*> X(nrot);
  for (int r = 0; r < nrot; r++) X[r] = (bf16_t*)dfill(DT::BF16, (size_t)H * W * Cinp);
  bf16_t* w = (bf16_t*)dfill(DT::BF16, wb / 2, 0.02f);
  float* bias = dfillf(Coutp, 0.01f);
  bf16_t* out = (bf16_t*)dalloc((size_t)Ho * Wo * Coutp * 2);
  auto f = [&](int r) {
    kern::ConvParams p{};
    p.in = X[r]; p.H = H; p.W = W; p.Cin = Cinp; p.w = w; p.Cout = Coutp; p.kh = kk; p.kw = kk; p.stride = stride;
    p.pad_t = pad; p.pad_l = pad; p.upsample = ups; p.Ho = Ho; p.Wo = Wo; p.bias = bias; p.resid = nullptr; p.out = out;
    korat::rt::conv2d(p, g_st);
  };
  std::string hash;  // KORAT_GRAPH_HASH=1: output of one call on input rotation 0
  if (getenv("KORAT_GRAPH_HASH") && atoi(getenv("KORAT_GRAPH_HASH"))) {
    CK(hipMemset(out, 0, (size_t)Ho * Wo * Coutp * 2));
    f(0);
    CK(hipDeviceSynchronize());
    hash = fnv_dev(out, (size_t)Ho * Wo * Coutp * 2);
  }
  Timing t = time_fn(f, nrot);
  const double flop = 2.0 * Ho * Wo * (double)Cout * Cin * kk * kk;
  json r = {{"ms", t.ms}, {"min_ms", t.min_ms}, {"tflops", flop / t.ms / 1e9}, {"rot", nrot}};
  if (!hash.empty()) r["hash"] = hash;
  return r;
}

int main(int argc, char** argv) {
  if (argc < 2) {
    fprintf(stderr, "usage: korat_graph cases.json [id-substring]\n");
    return 2;
  }
  int n = 0;
  CK(hipGetDeviceCount(&n));
  CK(hipStreamCreate(&g_st));  // blocking stream: orders after the null-stream fills of the inputs
  // KORAT_GRAPH_ATTN_CFG=n: DiT attention tile config override (korat::sched::attention_set_override; sweeps only)
  if (getenv("KORAT_GRAPH_ATTN_CFG")) korat::sched::attention_set_override(atoi(getenv("KORAT_GRAPH_ATTN_CFG")));
  int dev = -1;
  for (int d = 0; d < n; d++) {
    hipDeviceProp_t p;
    CK(hipGetDeviceProperties(&p, d));
    if (strncmp(p.gcnArchName, "gfx1201", 7) == 0) { dev = d; break; }
  }
  if (dev < 0) { fprintf(stderr, "no gfx1201 device\n"); return 1; }
  CK(hipSetDevice(dev));
  if (getenv("KORAT_CONV_CFG")) korat::sched::conv2d_set_override(atoi(getenv("KORAT_CONV_CFG")));  // conv tile (conv_gemm)
  // experiment knobs: KORAT_GEMM_CFG (tile shape, arch/gemm.hip launch) / KORAT_GEMM_GROUP (raster group)
  if (getenv("KORAT_GEMM_CFG") || getenv("KORAT_GEMM_GROUP"))
    korat::sched::gemm_set_override(getenv("KORAT_GEMM_CFG") ? atoi(getenv("KORAT_GEMM_CFG")) : -1,
                            getenv("KORAT_GEMM_GROUP") ? atoi(getenv("KORAT_GEMM_GROUP")) : -1);
  std::ifstream in(argv[1]);
  json cases = json::parse(in);
  const char* filt = argc > 2 ? argv[2] : nullptr;
  for (auto& c : cases) {
    const std::string id = c["id"], kind = c["kind"];
    g_case = id;
    if (filt && id.find(filt) == std::string::npos) continue;
    json r;
    try {
      if (kind == "gemm") r = run_gemm(c, false);
      else if (kind == "gemv") r = run_gemm(c, true);
      else if (kind == "attn") r = run_attn(c);
      else if (kind == "attn_dec") r = run_attn_dec(c);
      else if (kind == "gdn") r = run_gdn(c);
      else if (kind == "moe") r = run_moe(c);
      else if (kind == "conv") r = run_conv(c);
      else continue;
    } catch (const std::exception& e) {
      r = {{"error", e.what()}};
    }
    hipError_t le = hipGetLastError();
    if (le != hipSuccess) r["error"] = hipGetErrorString(le);
    free_all();
    r["id"] = id;
    r["impl"] = "korat";
    r["graphed"] = g_graphed;
    printf("%s\n", r.dump().c_str());
    fflush(stdout);
  }
  return 0;
}
