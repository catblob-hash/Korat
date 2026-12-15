// Kernel correctness tests (vs CPU reference) and throughput benchmarks.
#include <hip/hip_runtime.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>
#include "arch/kernels.h"
#include "arch/kcommon.h"
#include "runtime/ops.h"
#include "runtime/sched/attn.h"
#include "runtime/sched/gemm.h"
#include "runtime/sched/moe.h"

#define CK(x)                                                                                  \
  do {                                                                                         \
    hipError_t e_ = (x);                                                                       \
    if (e_ != hipSuccess) { fprintf(stderr, "HIP %s at %s:%d\n", hipGetErrorString(e_), __FILE__, __LINE__); exit(1); } \
  } while (0)

static float bf2f(uint16_t v) { uint32_t u = (uint32_t)v << 16; float f; memcpy(&f, &u, 4); return f; }
static uint16_t f2bf(float f) { uint32_t u; memcpy(&u, &f, 4); u += 0x7fff + ((u >> 16) & 1); return (uint16_t)(u >> 16); }

template <class T>
T* dnew(size_t n) { T* p; CK(hipMalloc(&p, n * sizeof(T))); return p; }
template <class T>
T* dup(const std::vector<T>& v) { T* p = dnew<T>(v.size()); CK(hipMemcpy(p, v.data(), v.size() * sizeof(T), hipMemcpyHostToDevice)); return p; }
template <class T>
std::vector<T> down(const T* p, size_t n) { std::vector<T> v(n); CK(hipMemcpy(v.data(), p, n * sizeof(T), hipMemcpyDeviceToHost)); return v; }

static std::mt19937 rng(123);
static float urand() { return std::uniform_real_distribution<float>(-1.f, 1.f)(rng); }

static int fails = 0;
static void report(const char* name, double maxerr, double tol) {
  bool ok = maxerr <= tol;
  if (!ok) fails++;
  printf("%-40s max_rel_err=%.3e %s\n", name, maxerr, ok ? "OK" : "FAIL");
}

// ---------------- GEMM int8 ----------------
static void test_gemm_i8(int M, int N, int K, kern::OutMode mode) {
  std::vector<int8_t> X(size_t(M) * K), W(size_t(N) * K);
  std::vector<float> sx(M), sw(N), gate(N), base(size_t(M) * N);
  for (auto& v : X) v = (int8_t)(rng() % 255 - 127);
  for (auto& v : W) v = (int8_t)(rng() % 255 - 127);
  for (auto& v : sx) v = 0.001f + 0.01f * fabsf(urand());
  for (auto& v : sw) v = 0.001f + 0.01f * fabsf(urand());
  for (auto& v : gate) v = urand();
  for (auto& v : base) v = urand();
  auto dX = dup(X); auto dW = dup(W); auto dsx = dup(sx); auto dsw = dup(sw); auto dg = dup(gate);
  float* dout = dup(base);
  uint16_t* dob = dnew<uint16_t>(size_t(M) * N);
  kern::GemmOut o;
  o.mode = mode; o.ldo = N; o.gate = dg;
  o.out = (mode == kern::OutMode::StoreBF16) ? (void*)dob : (void*)dout;
  korat::rt::gemm_i8(dX, K, dsx, dW, K, dsw, M, N, K, o, 0);
  CK(hipDeviceSynchronize());
  std::vector<float> got(size_t(M) * N);
  if (mode == kern::OutMode::StoreBF16) { auto b = down(dob, got.size()); for (size_t i = 0; i < got.size(); i++) got[i] = bf2f(b[i]); }
  else got = down(dout, got.size());
  double maxerr = 0;
  for (int m = 0; m < M; m += std::max(1, M / 37))
    for (int n = 0; n < N; n++) {
      int64_t acc = 0;
      for (int k = 0; k < K; k++) acc += (int64_t)X[size_t(m) * K + k] * W[size_t(n) * K + k];
      double v = (double)acc * sx[m] * sw[n];
      double ref = mode == kern::OutMode::ResidGateF32 ? base[size_t(m) * N + n] + gate[n] * v : v;
      double scale = fabs(sx[m] * sw[n]) * sqrt((double)K) * 127 * 127 * 0.6 + 1e-6;
      maxerr = std::max(maxerr, fabs(got[size_t(m) * N + n] - ref) / scale);
    }
  char name[128];
  snprintf(name, sizeof name, "gemm_i8 M=%d N=%d K=%d mode=%d", M, N, K, (int)mode);
  report(name, maxerr, 1e-2);
  hipFree(dX); hipFree(dW); hipFree(dsx); hipFree(dsw); hipFree(dg); hipFree(dout); hipFree(dob);
}

static void test_swiglu(int M, int N, int K) {
  std::vector<int8_t> X(size_t(M) * K), W(size_t(N) * K);
  std::vector<float> sx(M), sw(N);
  for (auto& v : X) v = (int8_t)(rng() % 255 - 127);
  for (auto& v : W) v = (int8_t)(rng() % 255 - 127);
  for (auto& v : sx) v = 0.0005f + 0.001f * fabsf(urand());
  for (auto& v : sw) v = 0.0005f + 0.001f * fabsf(urand());
  auto dX = dup(X); auto dW = dup(W); auto dsx = dup(sx); auto dsw = dup(sw);
  uint16_t* dout = dnew<uint16_t>(size_t(M) * N / 2);
  korat::rt::gemm_i8_swiglu(dX, K, dsx, dW, K, dsw, M, N, K, dout, N / 2, 0);
  CK(hipDeviceSynchronize());
  auto got = down(dout, size_t(M) * N / 2);
  double maxerr = 0;
  for (int m = 0; m < M; m += std::max(1, M / 17))
    for (int f = 0; f < N / 2; f++) {
      int grp = f / 16, w = f % 16;
      int rg = grp * 32 + w, ru = grp * 32 + 16 + w;
      int64_t ag = 0, au = 0;
      for (int k = 0; k < K; k++) { ag += (int64_t)X[size_t(m) * K + k] * W[size_t(rg) * K + k]; au += (int64_t)X[size_t(m) * K + k] * W[size_t(ru) * K + k]; }
      double g = ag * (double)sx[m] * sw[rg], u = au * (double)sx[m] * sw[ru];
      double ref = g / (1 + exp(-g)) * u;
      maxerr = std::max(maxerr, fabs(bf2f(got[size_t(m) * N / 2 + f]) - ref) / (fabs(ref) + 0.05));
    }
  report("gemm_i8_swiglu", maxerr, 2e-2);
  hipFree(dX); hipFree(dW); hipFree(dsx); hipFree(dsw); hipFree(dout);
}

// ---------------- GEMM bf16 ----------------
static void test_gemm_bf16(int M, int N, int K, kern::Act act, bool bias) {
  std::vector<uint16_t> X(size_t(M) * K), W(size_t(N) * K);
  std::vector<float> b(N);
  for (auto& v : X) v = f2bf(urand());
  for (auto& v : W) v = f2bf(urand());
  for (auto& v : b) v = urand();
  auto dX = dup(X); auto dW = dup(W); auto db = dup(b);
  float* dout = dnew<float>(size_t(M) * N);
  kern::GemmOut o;
  o.out = dout; o.ldo = N; o.mode = kern::OutMode::StoreF32; o.act = act; o.bias = bias ? db : nullptr;
  korat::rt::gemm_bf16(dX, K, dW, K, M, N, K, o, 0);
  CK(hipDeviceSynchronize());
  auto got = down(dout, size_t(M) * N);
  double maxerr = 0;
  for (int m = 0; m < M; m += std::max(1, M / 29))
    for (int n = 0; n < N; n++) {
      double acc = 0;
      for (int k = 0; k < K; k++) acc += (double)bf2f(X[size_t(m) * K + k]) * bf2f(W[size_t(n) * K + k]);
      if (bias) acc += b[n];
      if (act == kern::Act::GeluTanh) acc = 0.5 * acc * (1 + tanh(0.7978845608 * (acc + 0.044715 * acc * acc * acc)));
      maxerr = std::max(maxerr, fabs(got[size_t(m) * N + n] - acc) / (sqrt((double)K) * 0.4 + 1e-3));
    }
  char name[128];
  snprintf(name, sizeof name, "gemm_bf16 M=%d N=%d K=%d act=%d b=%d", M, N, K, (int)act, bias);
  report(name, maxerr, 1e-4);
  hipFree(dX); hipFree(dW); hipFree(db); hipFree(dout);
}

static void test_w8a16(int M, int N, int K, bool swiglu) {
  std::vector<uint16_t> X(size_t(M) * K);
  std::vector<int8_t> W(size_t(N) * K);
  std::vector<float> sw(N);
  for (auto& v : X) v = f2bf(urand());
  for (auto& v : W) v = (int8_t)(rng() % 255 - 127);
  for (auto& v : sw) v = 0.001f + 0.01f * fabsf(urand());
  auto dX = dup(X); auto dW = dup(W); auto dsw = dup(sw);
  const int No = swiglu ? N / 2 : N;
  float* dout = dnew<float>(size_t(M) * No);
  uint16_t* dob = dnew<uint16_t>(size_t(M) * No);
  if (swiglu) korat::rt::gemm_w8a16_swiglu(dX, K, dW, K, dsw, M, N, K, dob, No, 0);
  else { kern::GemmOut o; o.out = dout; o.ldo = N; o.mode = kern::OutMode::StoreF32; korat::rt::gemm_w8a16(dX, K, dW, K, dsw, M, N, K, o, 0); }
  CK(hipDeviceSynchronize());
  std::vector<float> got(size_t(M) * No);
  if (swiglu) { auto b = down(dob, got.size()); for (size_t i = 0; i < got.size(); i++) got[i] = bf2f(b[i]); }
  else got = down(dout, got.size());
  auto dotr = [&](int m, int n) { double a = 0; for (int k = 0; k < K; k++) a += (double)bf2f(X[size_t(m) * K + k]) * W[size_t(n) * K + k]; return a * sw[n]; };
  double maxerr = 0;
  for (int m = 0; m < M; m += std::max(1, M / 13))
    for (int f = 0; f < No; f++) {
      double ref;
      if (swiglu) { int g = f / 16, w = f % 16; double gv = dotr(m, g * 32 + w), uv = dotr(m, g * 32 + 16 + w); ref = gv / (1 + exp(-gv)) * uv; }
      else ref = dotr(m, f);
      double sc = swiglu ? fabs(ref) + 0.05 : sqrt((double)K) * 127 * 0.6 * sw[f] + 1e-6;
      maxerr = std::max(maxerr, fabs(got[size_t(m) * No + f] - ref) / sc);
    }
  char name[128];
  snprintf(name, sizeof name, "gemm_w8a16 M=%d N=%d K=%d swiglu=%d", M, N, K, swiglu);
  report(name, maxerr, swiglu ? 2e-2 : 1e-4);
  hipFree(dX); hipFree(dW); hipFree(dsw); hipFree(dout); hipFree(dob);
}

// ---------------- generic GEMM (all type combos) ----------------
static float fp8_dec(uint8_t c) {
  const int s = c >> 7, e = (c >> 3) & 15, m = c & 7;
  float v = e == 0 ? ldexpf((float)m, -9) : ldexpf(1.f + m / 8.f, e - 7);
  return s ? -v : v;
}
static uint16_t f2h(float f) {  // round-to-nearest fp16 (normal range)
  _Float16 h = (_Float16)f;
  uint16_t u;
  memcpy(&u, &h, 2);
  return u;
}
static float h2f(uint16_t u) { _Float16 h; memcpy(&h, &u, 2); return (float)h; }
static int bits_of(kern::DT t) { return kern::dt_bits(t); }
// random matrix of `t` [R, K]; returns raw bytes and dequantised (unscaled) values
static std::vector<uint8_t> rnd_mat(kern::DT t, int R, int K, std::vector<float>& val) {
  std::vector<uint8_t> raw((size_t)R * K * bits_of(t) / 8, 0);
  val.assign((size_t)R * K, 0.f);
  for (size_t i = 0; i < (size_t)R * K; i++) {
    float v;
    switch (t) {
      case kern::DT::BF16: { uint16_t b = f2bf(urand()); memcpy(&raw[i * 2], &b, 2); v = bf2f(b); break; }
      case kern::DT::F16: { uint16_t b = f2h(urand()); memcpy(&raw[i * 2], &b, 2); v = h2f(b); break; }
      case kern::DT::I8: { int8_t q = (int8_t)(rng() % 255 - 127); raw[i] = (uint8_t)q; v = q; break; }
      case kern::DT::FP8: { uint8_t c = rng() % 256; if ((c & 0x7f) == 0x7f) c ^= 1; raw[i] = c; v = fp8_dec(c); break; }
      default: { int q = (int)(rng() % 15) - 7; raw[i / 2] |= (uint8_t)((q & 0xf) << (4 * (i % 2))); v = q; break; }
    }
    val[i] = v;
  }
  return raw;
}
static void test_gemm_any(int M, int N, int K, kern::DT xt, kern::DT wt, bool swiglu) {
  std::vector<float> xv, wv;
  auto X = rnd_mat(xt, M, K, xv);
  auto W = rnd_mat(wt, N, K, wv);
  const bool qx = xt == kern::DT::I8 || xt == kern::DT::FP8 || xt == kern::DT::I4;
  const bool qw = wt == kern::DT::I8 || wt == kern::DT::FP8 || wt == kern::DT::I4;
  std::vector<float> sx(M, 1.f), sw(N, 1.f);
  if (qx) for (auto& v : sx) v = 0.002f + 0.01f * fabsf(urand());
  if (qw) for (auto& v : sw) v = 0.002f + 0.01f * fabsf(urand());
  auto dX = dup(X); auto dW = dup(W); auto dsx = dup(sx); auto dsw = dup(sw);
  const int No = swiglu ? N / 2 : N;
  float* dout = dnew<float>(size_t(M) * No);
  uint16_t* dob = dnew<uint16_t>(size_t(M) * No);
  kern::GemmA a{dX, K, xt, qx ? dsx : nullptr, dW, K, wt, qw ? dsw : nullptr, M, N, K};
  if (swiglu) korat::rt::gemm_swiglu(a, dob, No, false, 0);
  else { kern::GemmOut o; o.out = dout; o.ldo = N; o.mode = kern::OutMode::StoreF32; korat::rt::gemm(a, o, 0); }
  CK(hipDeviceSynchronize());
  std::vector<float> got(size_t(M) * No);
  if (swiglu) { auto b = down(dob, got.size()); for (size_t i = 0; i < got.size(); i++) got[i] = bf2f(b[i]); }
  else got = down(dout, got.size());
  auto dotr = [&](int m, int n) { double acc = 0; for (int k = 0; k < K; k++) acc += (double)xv[size_t(m) * K + k] * wv[size_t(n) * K + k]; return acc * sx[m] * sw[n]; };
  double maxerr = 0;
  for (int m = 0; m < M; m += std::max(1, M / 11))
    for (int f = 0; f < No; f++) {
      double ref, sc;
      if (swiglu) { int g = f / 16, w = f % 16; double gv = dotr(m, g * 32 + w), uv = dotr(m, g * 32 + 16 + w); ref = gv / (1 + exp(-gv)) * uv; sc = fabs(ref) + 0.05; }
      else {
        double mag = 0; for (int k = 0; k < K; k++) mag += fabs((double)xv[size_t(m) * K + k] * wv[size_t(f) * K + k]);
        ref = dotr(m, f); sc = mag * sx[m] * sw[f] / sqrt((double)K) + 1e-9;
      }
      maxerr = std::max(maxerr, fabs(got[size_t(m) * No + f] - ref) / sc);
    }
  const char* tn[] = {"bf16", "f16", "i8", "fp8", "i4"};
  char name[128];
  snprintf(name, sizeof name, "gemm x=%s w=%s M=%d N=%d K=%d%s", tn[(int)xt], tn[(int)wt], M, N, K, swiglu ? " swiglu" : "");
  report(name, maxerr, swiglu ? 3e-2 : 1e-2);
  hipFree(dX); hipFree(dW); hipFree(dsx); hipFree(dsw); hipFree(dout); hipFree(dob);
}

static void test_quant_fmt(int M, int K, kern::DT qt) {
  std::vector<float> X(size_t(M) * K);
  for (auto& v : X) v = urand() * 3;
  auto dX = dup(X);
  uint8_t* dq = dnew<uint8_t>(size_t(M) * K);
  float* ds = dnew<float>(M);
  kern::QuantArgs a;
  a.x = dX; a.ldx = K; a.M = M; a.K = K; a.pro = kern::Pro::F32; a.group = 0; a.q = dq; a.ldq = K; a.qt = qt; a.sq = ds;
  kern::quant_rows(a, 0);
  CK(hipDeviceSynchronize());
  auto q = down(dq, size_t(M) * K * bits_of(qt) / 8);
  auto s = down(ds, M);
  double maxerr = 0;
  for (int m = 0; m < M; m++) {
    double amax = 0;
    for (int k = 0; k < K; k++) amax = std::max(amax, (double)fabsf(X[size_t(m) * K + k]));
    for (int k = 0; k < K; k++) {
      size_t i = size_t(m) * K + k;
      double deq = qt == kern::DT::FP8 ? fp8_dec(q[i]) : (qt == kern::DT::I4 ? (double)((int8_t)(q[i / 2] << (4 * (1 - i % 2))) >> 4) : (double)(int8_t)q[i]);
      deq *= s[m];
      double step = qt == kern::DT::FP8 ? fabs(X[i]) / 16 + amax / 448 / 64 : (qt == kern::DT::I4 ? amax / 7 : amax / 127);
      maxerr = std::max(maxerr, fabs(deq - X[i]) / step);
    }
  }
  const char* tn[] = {"bf16", "f16", "i8", "fp8", "i4"};
  char name[64];
  snprintf(name, sizeof name, "quant fmt %s", tn[(int)qt]);
  report(name, maxerr, qt == kern::DT::FP8 ? 1.01 : 0.51);
  hipFree(dX); hipFree(dq); hipFree(ds);
}


// ---------------- quant ----------------
static std::vector<double> hadamard(int G) {
  double h4[16] = {1, 1, 1, -1, 1, 1, -1, 1, 1, -1, 1, 1, -1, 1, 1, 1};
  std::vector<double> h(h4, h4 + 16);
  int n = 4;
  while (n < G) {
    std::vector<double> o(size_t(n) * 4 * n * 4);
    for (int i = 0; i < n; i++)
      for (int j = 0; j < n; j++)
        for (int a = 0; a < 4; a++)
          for (int b = 0; b < 4; b++) o[size_t(i * 4 + a) * (n * 4) + (j * 4 + b)] = h[size_t(i) * n + j] * h4[a * 4 + b];
    h = o;
    n *= 4;
  }
  double s = 1.0 / sqrt((double)G);
  for (auto& v : h) v *= s;
  return h;
}

static void test_quant(int M, int K, kern::Pro pro, int G) {
  std::vector<float> X(size_t(M) * K), vec(K);
  for (auto& v : X) v = urand() * 3 + 0.5f;
  for (auto& v : vec) v = urand() * 0.5f;
  auto dX = dup(X); auto dv = dup(vec);
  int8_t* dq = dnew<int8_t>(size_t(M) * K);
  float* ds = dnew<float>(M);
  kern::QuantArgs a;
  a.x = dX; a.ldx = K; a.M = M; a.K = K; a.pro = pro; a.vec = dv; a.group = G; a.q = dq; a.ldq = K; a.sq = ds;
  kern::quant_rows(a, 0);
  CK(hipDeviceSynchronize());
  auto q = down(dq, size_t(M) * K);
  auto s = down(ds, M);
  auto H = hadamard(G);
  double maxerr = 0;
  for (int m = 0; m < M; m++) {
    std::vector<double> y(K);
    double mean = 0, var = 0;
    for (int k = 0; k < K; k++) mean += X[size_t(m) * K + k];
    mean /= K;
    for (int k = 0; k < K; k++) { double d = X[size_t(m) * K + k] - mean; var += d * d; }
    var /= K;
    for (int k = 0; k < K; k++) {
      double x = X[size_t(m) * K + k];
      if (pro == kern::Pro::LayerNormMod) x = (x - mean) / sqrt(var + 1e-6) * (1 + vec[k]);
      y[k] = x;
    }
    std::vector<double> r(K);
    for (int g0 = 0; g0 < K; g0 += G)
      for (int j = 0; j < G; j++) {
        double acc = 0;
        for (int i = 0; i < G; i++) acc += y[g0 + i] * H[size_t(i) * G + j];
        r[g0 + j] = acc;
      }
    double amax = 0;
    for (double v : r) amax = std::max(amax, fabs(v));
    double sc = amax / 127;
    maxerr = std::max(maxerr, fabs(s[m] - sc) / sc);
    for (int k = 0; k < K; k++) {
      double deq = q[size_t(m) * K + k] * (double)s[m];
      maxerr = std::max(maxerr, fabs(deq - r[k]) / (sc * 0.5 + 1e-9) * 0.5);  // <= half a step
    }
  }
  char name[128];
  snprintf(name, sizeof name, "quant M=%d K=%d pro=%d G=%d", M, K, (int)pro, G);
  report(name, maxerr, 0.51);
  hipFree(dX); hipFree(dv); hipFree(dq); hipFree(ds);
}

// ---------------- attention ----------------
static void test_attn(int Mq, int N, int H, int HKV, int D, bool causal, int lenA, bool vt = false, int cfg = -1,
                      bool q8 = false) {
  // q [Mq][H][D], kv [N][HKV][D]
  std::vector<uint16_t> Q(size_t(Mq) * H * D), K(size_t(N) * HKV * D), V(size_t(N) * HKV * D);
  for (auto& v : Q) v = f2bf(urand() * 2);
  for (auto& v : K) v = f2bf(urand() * 2);
  for (auto& v : V) v = f2bf(urand());
  // int8 Q / K per (token, head); the reference then uses the dequantised values
  std::vector<int8_t> Q8, K8;
  std::vector<float> SQ, SK;
  auto quant8 = [&](std::vector<uint16_t>& X, int rows, int heads, std::vector<int8_t>& X8, std::vector<float>& S) {
    X8.resize(X.size()); S.resize(size_t(rows) * heads);
    for (int r = 0; r < rows; r++)
      for (int hh = 0; hh < heads; hh++) {
        uint16_t* x = &X[(size_t(r) * heads + hh) * D];
        float am = 0;
        for (int d = 0; d < D; d++) am = std::max(am, fabsf(bf2f(x[d])));
        const float sc = std::max(am / 127.f, 1e-30f);
        S[size_t(r) * heads + hh] = sc;
        for (int d = 0; d < D; d++) {
          const int qv = std::max(-127, std::min(127, (int)lrintf(bf2f(x[d]) / sc)));
          X8[(size_t(r) * heads + hh) * D + d] = (int8_t)qv;
          x[d] = f2bf(qv * sc);  // exact enough: |qv| <= 127 fits bf16's 8-bit mantissa up to the scale rounding
        }
      }
  };
  if (q8) { quant8(Q, Mq, H, Q8, SQ); quant8(K, N, HKV, K8, SK); }
  auto dQ = dup(Q); auto dK = dup(K); auto dV = dup(V);
  uint16_t* dO = dnew<uint16_t>(size_t(Mq) * H * D);
  std::vector<int> lo(Mq), hi(Mq);
  for (int q = 0; q < Mq; q++) { lo[q] = 0; hi[q] = causal ? std::min(N, q + 1 + (N - Mq)) : N; }
  auto dlo = dup(lo); auto dhi = dup(hi);
  kern::AttnArgs a;
  a.q = dQ; a.q_ts = H * D; a.q_hs = D;
  a.ka = dK; a.va = dV; a.a_ts = HKV * D; a.a_hs = D; a.lenA = lenA;
  a.kb = dK + size_t(lenA) * HKV * D; a.vb = dV + size_t(lenA) * HKV * D; a.b_ts = HKV * D; a.b_hs = D; a.lenB = N - lenA;
  a.o = dO; a.o_ts = H * D; a.o_hs = D;
  a.Mq = Mq; a.heads = H; a.heads_per_kv = H / HKV; a.d = D; a.scale = 1.f / sqrtf((float)D);
  if (causal) { a.kv_lo = dlo; a.kv_hi = dhi; }
  uint16_t *dVa = nullptr, *dVb = nullptr;
  if (vt) {  // V^T per head, keys padded to 64
    auto mk = [&](int j0, int n, int64_t& vhs, int64_t& vds) {
      const int pad = std::max(64, (n + 63) / 64 * 64);
      std::vector<uint16_t> T(size_t(HKV) * D * pad, 0);
      for (int j = 0; j < n; j++)
        for (int kh = 0; kh < HKV; kh++)
          for (int d = 0; d < D; d++) T[(size_t(kh) * D + d) * pad + j] = V[(size_t(j0 + j) * HKV + kh) * D + d];
      vhs = (int64_t)D * pad; vds = pad;
      return dup(T);
    };
    dVa = mk(0, lenA, a.a_vhs, a.a_vds);
    dVb = mk(lenA, N - lenA, a.b_vhs, a.b_vds);
    a.va = dVa; a.vb = dVb; a.v_trans = true;
  }
  int8_t *dQ8 = nullptr, *dK8 = nullptr;
  float *dSQ = nullptr, *dSK = nullptr;
  if (q8) {
    dQ8 = dup(Q8); dK8 = dup(K8); dSQ = dup(SQ); dSK = dup(SK);
    a.qk8 = true; a.q8 = dQ8; a.sq = dSQ; a.kv_heads = HKV;
    a.ka8 = dK8; a.ska = dSK; a.kb8 = dK8 + size_t(lenA) * HKV * D; a.skb = dSK + size_t(lenA) * HKV;
  }
  korat::sched::attention_set_override(cfg);
  korat::rt::attention(a, 0);
  korat::sched::attention_set_override(-1);
  CK(hipDeviceSynchronize());
  auto O = down(dO, Q.size());
  double maxerr = 0;
  for (int q = 0; q < Mq; q += std::max(1, Mq / 23))
    for (int h = 0; h < H; h++) {
      int kh = h / (H / HKV);
      std::vector<double> s(N);
      double mx = -1e30;
      for (int j = lo[q]; j < hi[q]; j++) {
        double acc = 0;
        for (int d = 0; d < D; d++) acc += (double)bf2f(Q[(size_t(q) * H + h) * D + d]) * bf2f(K[(size_t(j) * HKV + kh) * D + d]);
        s[j] = acc / sqrt((double)D);
        mx = std::max(mx, s[j]);
      }
      double sum = 0;
      for (int j = lo[q]; j < hi[q]; j++) { s[j] = exp(s[j] - mx); sum += s[j]; }
      for (int d = 0; d < D; d++) {
        double acc = 0;
        for (int j = lo[q]; j < hi[q]; j++) acc += s[j] * bf2f(V[(size_t(j) * HKV + kh) * D + d]);
        acc /= sum;
        maxerr = std::max(maxerr, fabs(bf2f(O[(size_t(q) * H + h) * D + d]) - acc));
      }
    }
  char name[128];
  snprintf(name, sizeof name, "attn%s Mq=%d N=%d H=%d/%d D=%d causal=%d cfg=%d", q8 ? "_q8" : vt ? "_vt" : "", Mq, N, H, HKV, D, causal, cfg);
  report(name, maxerr, 2e-2);
  hipFree(dQ); hipFree(dK); hipFree(dV); hipFree(dO); hipFree(dlo); hipFree(dhi);
  if (dVa) { hipFree(dVa); hipFree(dVb); }
  if (dQ8) { hipFree(dQ8); hipFree(dK8); hipFree(dSQ); hipFree(dSK); }
}

template <class F>
static double timeit(F f, int iters = 20);

// ---------------- conv ----------------
// implicit-GEMM conv (every tile config) vs the original direct kernel: bit-identical outputs, then timing
static int convx_case(int H, int W, int Cin, int Cout, int k, int stride, int pad, int ups, bool resid, bool timing) {
  const int Hs = ups ? 2 * H : H, Ws = ups ? 2 * W : W;
  const int Ho = stride == 2 ? Hs / 2 : Hs + 2 * pad - k + 1, Wo = stride == 2 ? Ws / 2 : Ws + 2 * pad - k + 1;
  std::vector<uint16_t> X(size_t(H) * W * Cin), Wt(size_t(Cout) * k * k * Cin), R(size_t(Ho) * Wo * Cout);
  std::vector<float> b(Cout);
  std::normal_distribution<float> nd(0.f, 1.f);
  for (auto& v : X) v = f2bf(nd(rng));
  for (auto& v : Wt) v = f2bf(nd(rng) * 0.05f);
  for (auto& v : R) v = f2bf(nd(rng));
  for (auto& v : b) v = nd(rng) * 0.1f;
  auto dX = dup(X); auto dW = dup(Wt); auto db = dup(b); auto dR = dup(R);
  uint16_t* dA = dnew<uint16_t>(size_t(Ho) * Wo * Cout);
  uint16_t* dB = dnew<uint16_t>(size_t(Ho) * Wo * Cout);
  kern::ConvParams p{};
  p.in = dX; p.H = H; p.W = W; p.Cin = Cin; p.w = dW; p.Cout = Cout; p.kh = k; p.kw = k; p.stride = stride;
  p.pad_t = pad; p.pad_l = pad; p.upsample = ups; p.Ho = Ho; p.Wo = Wo; p.bias = db; p.resid = resid ? dR : nullptr;
  p.out = dA;
  kern::conv2d_ref(p, 0);
  CK(hipDeviceSynchronize());
  auto A = down(dA, size_t(Ho) * Wo * Cout);
  int bad = 0;
  char line[256];
  int n = snprintf(line, sizeof line, "convx %4dx%-4d %3d->%3d k%d s%d p%d up%d r%d:", H, W, Cin, Cout, k, stride, pad, ups, resid);
  for (int cfg = 1; cfg <= 8; cfg++) {  // 8: 192 x 96 (ragged last column tile where Cout % 96)
    if ((cfg == 5 || cfg == 6) && resid) continue;
    korat::sched::conv2d_set_override(cfg);
    p.out = dB;
    CK(hipMemset(dB, 0xff, size_t(Ho) * Wo * Cout * 2));
    korat::rt::conv_gemm(p, 0);
    CK(hipDeviceSynchronize());
    auto B = down(dB, size_t(Ho) * Wo * Cout);
    size_t diff = 0;
    for (size_t i = 0; i < A.size(); i++)
      if (A[i] != B[i] && !((A[i] | B[i]) == 0x8000)) diff++;  // +0 / -0 count as equal
    if (diff) bad++;
    n += snprintf(line + n, sizeof line - n, " c%d%s", cfg, diff ? "!" : "=");
    if (diff) n += snprintf(line + n, sizeof line - n, "(%zu)", diff);
  }
  korat::sched::conv2d_set_override(-1);
  printf("%s %s\n", line, bad ? "MISMATCH" : "ok");
  if (timing) {
    p.out = dB;
    const double fl = 2.0 * Ho * Wo * Cout * k * k * Cin;
    const double t0 = timeit([&] { kern::conv2d_ref(p, 0); }, 10), t1 = timeit([&] { korat::rt::conv_gemm(p, 0); }, 10);
    printf("   old %.3f ms %.1f TF | default %.3f ms %.1f TF (x%.2f) |", t0, fl / t0 / 1e9, t1, fl / t1 / 1e9, t0 / t1);
    for (int cfg = 1; cfg <= 7; cfg++) {
      if ((cfg == 5 || cfg == 6) && resid) continue;
      korat::sched::conv2d_set_override(cfg);
      const double t = timeit([&] { korat::rt::conv_gemm(p, 0); }, 10);
      printf(" c%d %.1f", cfg, fl / t / 1e9);
    }
    korat::sched::conv2d_set_override(-1);
    printf("\n");
  }
  hipFree(dX); hipFree(dW); hipFree(db); hipFree(dR); hipFree(dA); hipFree(dB);
  return bad;
}

static void test_conv(int H, int W, int Cin, int Cout, int k, int stride, int pad, int ups) {
  const int Cip = (Cin + 31) / 32 * 32, Cop = (Cout + 15) / 16 * 16;
  const int Hs = ups ? 2 * H : H, Ws = ups ? 2 * W : W;
  const int Ho = (Hs + 2 * pad - k) / stride + 1 + (stride == 2 ? 0 : 0), Wo = (Ws + 2 * pad - k) / stride + 1;
  std::vector<uint16_t> X(size_t(H) * W * Cip, 0), Wt(size_t(Cop) * k * k * Cip, 0);
  std::vector<float> b(Cop, 0.f);
  for (int p = 0; p < H * W; p++) for (int c = 0; c < Cin; c++) X[size_t(p) * Cip + c] = f2bf(urand());
  for (int o = 0; o < Cout; o++) for (int t = 0; t < k * k; t++) for (int c = 0; c < Cin; c++) Wt[(size_t(o) * k * k + t) * Cip + c] = f2bf(urand() * 0.2f);
  for (int o = 0; o < Cout; o++) b[o] = urand();
  auto dX = dup(X); auto dW = dup(Wt); auto db = dup(b);
  uint16_t* dY = dnew<uint16_t>(size_t(Ho) * Wo * Cop);
  kern::ConvParams p{};
  p.in = dX; p.H = H; p.W = W; p.Cin = Cip; p.w = dW; p.Cout = Cop; p.kh = k; p.kw = k; p.stride = stride;
  p.pad_t = pad; p.pad_l = pad; p.upsample = ups; p.Ho = Ho; p.Wo = Wo; p.bias = db; p.resid = nullptr; p.out = dY;
  korat::rt::conv2d(p, 0);
  CK(hipDeviceSynchronize());
  auto Y = down(dY, size_t(Ho) * Wo * Cop);
  double maxerr = 0;
  for (int oy = 0; oy < Ho; oy += std::max(1, Ho / 7))
    for (int ox = 0; ox < Wo; ox++)
      for (int o = 0; o < Cout; o++) {
        double acc = b[o];
        for (int ky = 0; ky < k; ky++)
          for (int kx = 0; kx < k; kx++) {
            int sy = oy * stride - pad + ky, sx = ox * stride - pad + kx;
            if (sy < 0 || sy >= Hs || sx < 0 || sx >= Ws) continue;
            int iy = ups ? sy / 2 : sy, ix = ups ? sx / 2 : sx;
            for (int c = 0; c < Cin; c++)
              acc += (double)bf2f(X[(size_t(iy) * W + ix) * Cip + c]) * bf2f(Wt[(size_t(o) * k * k + ky * k + kx) * Cip + c]);
          }
        maxerr = std::max(maxerr, fabs(bf2f(Y[(size_t(oy) * Wo + ox) * Cop + o]) - acc) / (fabs(acc) + 1.0));
      }
  char name[128];
  snprintf(name, sizeof name, "conv H=%d W=%d %d->%d k=%d s=%d p=%d up=%d", H, W, Cin, Cout, k, stride, pad, ups);
  report(name, maxerr, 1e-2);
  hipFree(dX); hipFree(dW); hipFree(db); hipFree(dY);
}

// ---------------- situ activation vs float64 ----------------
// fp32 reference attention for a few query rows (one block per query): o = softmax(scale q.K^T) V
__device__ __forceinline__ float vfa_bf(uint16_t v) { return __uint_as_float((uint32_t)v << 16); }
__global__ void k_vfa_ref(const bf16_t* qkv, int P, int D, float scale, const int* qs, float* sc, float* out) {
  const int qi = qs[blockIdx.x];
  const bf16_t* qr = qkv + (int64_t)qi * 3 * D;
  float* s = sc + (int64_t)blockIdx.x * P;
  __shared__ float red[8];
  float mx = -INFINITY;
  for (int j = threadIdx.x; j < P; j += 256) {
    const bf16_t* kr = qkv + (int64_t)j * 3 * D + D;
    float acc = 0.f;
    for (int d = 0; d < D; d++) acc += vfa_bf(qr[d]) * vfa_bf(kr[d]);
    s[j] = acc * scale;
    mx = fmaxf(mx, s[j]);
  }
  mx = block_max<8>(mx, red);
  float l = 0.f;
  for (int j = threadIdx.x; j < P; j += 256) {
    s[j] = expf(s[j] - mx);
    l += s[j];
  }
  l = block_sum<8>(l, red);
  for (int d = threadIdx.x; d < D; d += 256) {
    double acc = 0.;
    for (int j = 0; j < P; j++) acc += (double)s[j] * vfa_bf(qkv[(int64_t)j * 3 * D + 2 * D + d]);
    out[(int64_t)blockIdx.x * D + d] = (float)(acc / l);
  }
}

__global__ void k_situ_test(const float* g, const float* h, float* y, int n) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) y[i] = situ(g[i], h[i]);
}
static void test_situ() {
  std::vector<float> g, h;
  for (int i = -4000; i <= 4000; i++) {  // log-spaced magnitudes 1e-8 .. 1e3, both signs, plus 0
    const float mag = i == 0 ? 0.f : powf(10.f, -8.f + 11.f * (abs(i) - 1) / 3999.f);
    g.push_back(i < 0 ? -mag : mag);
  }
  const size_t ng = g.size();
  std::vector<float> G, H;
  for (size_t i = 0; i < ng; i += 7)
    for (size_t j = 0; j < ng; j += 13) { G.push_back(g[i]); H.push_back(g[j]); }
  const int n = (int)G.size();
  auto dg = dup(G); auto dh = dup(H);
  float* dy = dnew<float>(n);
  hipLaunchKernelGGL(k_situ_test, dim3((n + 255) / 256), dim3(256), 0, 0, dg, dh, dy, n);
  auto y = down(dy, n);
  double maxrel = 0, maxabs = 0;
  int worst = 0;
  for (int i = 0; i < n; i++) {
    const double gd = G[i], hd = H[i];
    const double ref = 4.0 * tanh(gd / 4) / (1.0 + exp(-gd)) * 25.0 * tanh(hd / 25);
    const double err = fabs(y[i] - ref);
    maxabs = std::max(maxabs, err);
    if (fabs(ref) >= 1e-6 && err / fabs(ref) > maxrel) { maxrel = err / fabs(ref); worst = i; }  // below: __expf's large-argument error
  }
  char name[96];
  snprintf(name, sizeof name, "situ (%d pts, worst g=%.3g h=%.3g)", n, G[worst], H[worst]);
  report(name, maxrel, 5e-6);
  hipFree(dg); hipFree(dh); hipFree(dy);
}

// ---------------- fused QKV epilogue vs gemm + qkv_norm_rope + transpose ----------------
static void test_qkv_fused(int M, int H, int K, kern::DT xt, kern::DT wt, bool i8out, int lr = 0) {
  using kern::DT;
  const int N = 3 * H * 128, D = 128, HD = H * 128;
  auto gen = [&](size_t rows, DT t) {
    std::vector<uint8_t> v(rows * K * bits_of(t) / 8);
    if (t == DT::BF16) { auto* p = (uint16_t*)v.data(); for (size_t i = 0; i < v.size() / 2; i++) p[i] = f2bf(urand()); }
    else if (t == DT::F16) { auto* p = (_Float16*)v.data(); for (size_t i = 0; i < v.size() / 2; i++) p[i] = (_Float16)urand(); }
    else if (t == DT::I8) { for (auto& b : v) b = (uint8_t)(int8_t)(rng() % 255 - 127); }
    else { for (auto& b : v) b = rng() & 0x77; }
    return v;
  };
  auto hx = gen(M, xt), hw = gen(N, wt);
  std::vector<float> sx(M), sw(N), qw(D), kw(D), cs((size_t)M * 64 * 2);
  for (auto& v : sx) v = 0.01f + 0.02f * fabsf(urand());
  for (auto& v : sw) v = 0.01f + 0.02f * fabsf(urand());
  for (auto& v : qw) v = 0.5f + urand();
  for (auto& v : kw) v = 0.5f + urand();
  for (size_t i = 0; i < cs.size() / 2; i++) { const float a = 3.f * urand(); cs[2 * i] = cosf(a); cs[2 * i + 1] = sinf(a); }
  auto dX = dup(hx); auto dW = dup(hw); auto dsx = dup(sx); auto dsw = dup(sw);
  auto dqw = dup(qw); auto dkw = dup(kw); auto dcs = dup(cs);
  const bool qx = xt == DT::I8 || xt == DT::FP8 || xt == DT::I4, qwt = wt == DT::I8 || wt == DT::FP8 || wt == DT::I4;
  kern::GemmA a{dX, K, xt, qx ? dsx : nullptr, dW, K, wt, qwt ? dsw : nullptr, M, N, K};
  uint16_t *dlx = nullptr, *dlw = nullptr;
  if (lr) {  // low-rank tail
    std::vector<uint16_t> lx((size_t)M * lr), lw((size_t)N * lr);
    for (auto& v : lx) v = f2bf(urand());
    for (auto& v : lw) v = f2bf(0.1f * urand());
    dlx = dup(lx); dlw = dup(lw);
    a.lx = dlx; a.lw = dlw; a.lr = lr;
  }
  const int pad = (M + 63) / 64 * 64;
  // reference
  uint16_t* qkv = dnew<uint16_t>((size_t)M * N);
  kern::GemmOut o; o.out = qkv; o.ldo = N; o.mode = kern::OutMode::StoreBF16;
  korat::rt::gemm(a, o, 0);
  uint16_t *rq = dnew<uint16_t>((size_t)M * HD), *rk = dnew<uint16_t>((size_t)M * HD), *rv = dnew<uint16_t>((size_t)M * HD);
  int8_t *rq8 = dnew<int8_t>((size_t)M * HD), *rk8 = dnew<int8_t>((size_t)M * HD);
  float *rsq = dnew<float>((size_t)M * H), *rsk = dnew<float>((size_t)M * H);
  uint16_t* rvt = dnew<uint16_t>((size_t)HD * pad);
  CK(hipMemset(rvt, 0, (size_t)HD * pad * 2));
  kern::QKVArgs qk;
  qk.qkv = qkv; qk.ld = N; qk.M = M; qk.Hq = H; qk.Hk = H; qk.D = D; qk.qw = dqw; qk.kw = dkw; qk.eps = 1e-6f; qk.cs = dcs;
  qk.rope_half = 1; qk.q = rq; qk.ldq = HD; qk.k = rk; qk.ldk = HD; qk.v = rv; qk.ldv = HD;
  if (i8out) { qk.q8 = rq8; qk.sq = rsq; qk.k8 = rk8; qk.sk = rsk; }
  kern::qkv_norm_rope(qk, 0);
  kern::transpose_bf16(rv, M, HD, HD, rvt, pad, 0);
  // fused
  uint16_t *fq = dnew<uint16_t>((size_t)M * HD), *fk = dnew<uint16_t>((size_t)M * HD), *fvt = dnew<uint16_t>((size_t)HD * pad);
  int8_t *fq8 = dnew<int8_t>((size_t)M * HD), *fk8 = dnew<int8_t>((size_t)M * HD);
  float *fsq = dnew<float>((size_t)M * H), *fsk = dnew<float>((size_t)M * H);
  CK(hipMemset(fvt, 0, (size_t)HD * pad * 2));
  kern::QKVEpi e;
  e.H = H; e.qw = dqw; e.kw = dkw; e.eps = 1e-6f; e.cs = dcs; e.ldq = HD; e.ldk = HD;
  if (i8out) { e.q8 = fq8; e.sq = fsq; e.k8 = fk8; e.sk = fsk; } else { e.q = fq; e.k = fk; }
  e.vt = fvt; e.vt_hs = (int64_t)D * pad; e.vt_ds = pad;
  korat::rt::gemm_qkv(a, nullptr, e, 0);
  CK(hipDeviceSynchronize());
  double maxerr = 0;  // q / k: relative to the row's head amax; v: exact
  auto cmp_bf = [&](uint16_t* r, uint16_t* f) {
    auto R = down(r, (size_t)M * HD), F = down(f, (size_t)M * HD);
    for (int m = 0; m < M; m++)
      for (int h = 0; h < H; h++) {
        double am = 1e-30;
        for (int d = 0; d < D; d++) am = std::max(am, (double)fabsf(bf2f(R[(size_t)m * HD + h * D + d])));
        for (int d = 0; d < D; d++) {
          const size_t i = (size_t)m * HD + h * D + d;
          maxerr = std::max(maxerr, fabs(bf2f(R[i]) - bf2f(F[i])) / am);
        }
      }
  };
  auto cmp_i8 = [&](int8_t* r, float* rs, int8_t* f, float* fs) {
    auto R = down(r, (size_t)M * HD), F = down(f, (size_t)M * HD);
    auto RS = down(rs, (size_t)M * H), FS = down(fs, (size_t)M * H);
    for (int m = 0; m < M; m++)
      for (int h = 0; h < H; h++) {
        const double am = 127.0 * RS[(size_t)m * H + h] + 1e-30;
        for (int d = 0; d < D; d++) {
          const size_t i = (size_t)m * HD + h * D + d;
          maxerr = std::max(maxerr, fabs((double)R[i] * RS[(size_t)m * H + h] - (double)F[i] * FS[(size_t)m * H + h]) / am);
        }
      }
  };
  if (i8out) { cmp_i8(rq8, rsq, fq8, fsq); cmp_i8(rk8, rsk, fk8, fsk); }
  else { cmp_bf(rq, fq); cmp_bf(rk, fk); }
  {
    auto R = down(rvt, (size_t)HD * pad), F = down(fvt, (size_t)HD * pad);
    size_t bad = 0, ulp1 = 0;  // fast-math may round acc * sx * sw differently by an fp32 ulp: allow 1 bf16 ulp
    for (size_t i = 0; i < R.size(); i++)
      if (R[i] != F[i]) {
        if (fabsf(bf2f(R[i]) - bf2f(F[i])) <= fabsf(bf2f(R[i])) * (1.f / 128)) ulp1++;
        else bad++;
      }
    if (bad || ulp1 * 1000 > R.size()) { printf("  v^T: %zu bad, %zu 1-ulp of %zu\n", bad, ulp1, R.size()); maxerr = std::max(maxerr, 1.0); }
  }
  const char* tn[] = {"bf16", "f16", "i8", "fp8", "i4"};
  char name[128];
  snprintf(name, sizeof name, "gemm_qkv x=%s w=%s M=%d H=%d K=%d%s%s", tn[(int)xt], tn[(int)wt], M, H, K, i8out ? " i8out" : "",
           lr ? " +tail" : "");
  report(name, maxerr, i8out ? 1.5 / 127 : 1e-2);
  for (void* p : std::initializer_list<void*>{dX, dW, dsx, dsw, dqw, dkw, dcs, qkv, rq, rk, rv, rq8, rk8, rsq, rsk, rvt, fq, fk, fvt, fq8, fk8, fsq, fsk})
    hipFree(p);
  if (dlx) { hipFree(dlx); hipFree(dlw); }
}

// ---------------- low-rank tail (runtime LoRA branch): plain store and GLU ----------------
static void test_gemm_tail(int M, int N, int K, kern::DT xt, kern::DT wt, bool glu, int lr) {
  using kern::DT;
  auto gen = [&](size_t rows, DT t) {
    std::vector<uint8_t> v(rows * K * bits_of(t) / 8);
    if (t == DT::BF16) { auto* p = (uint16_t*)v.data(); for (size_t i = 0; i < v.size() / 2; i++) p[i] = f2bf(urand()); }
    else if (t == DT::I8) { for (auto& b : v) b = (uint8_t)(int8_t)(rng() % 255 - 127); }
    else { for (auto& b : v) b = rng() & 0x77; }
    return v;
  };
  auto hx = gen(M, xt), hw = gen(N, wt);
  std::vector<float> sx(M), sw(N);
  for (auto& v : sx) v = 0.002f + 0.004f * fabsf(urand());
  for (auto& v : sw) v = 0.002f + 0.004f * fabsf(urand());
  auto dX = dup(hx); auto dW = dup(hw); auto dsx = dup(sx); auto dsw = dup(sw);
  const bool qx = xt != DT::BF16 && xt != DT::F16, qw = wt != DT::BF16 && wt != DT::F16;
  kern::GemmA a{dX, K, xt, qx ? dsx : nullptr, dW, K, wt, qw ? dsw : nullptr, M, N, K};
  float* ref = dnew<float>((size_t)M * N);
  kern::GemmOut o; o.out = ref; o.ldo = N; o.mode = kern::OutMode::StoreF32;
  korat::rt::gemm(a, o, 0);
  CK(hipDeviceSynchronize());
  auto R = down(ref, (size_t)M * N);
  // the reference gets the low-rank term in float64 (R then holds the pre-activation values)
  std::vector<uint16_t> lx((size_t)M * lr), lw((size_t)N * lr);
  for (auto& v : lx) v = f2bf(urand());
  for (auto& v : lw) v = f2bf(0.3f * urand());
  for (int m = 0; m < M; m++)
    for (int n = 0; n < N; n++) {
      double t = 0;
      for (int k = 0; k < lr; k++) t += (double)bf2f(lx[(size_t)m * lr + k]) * bf2f(lw[(size_t)n * lr + k]);
      R[(size_t)m * N + n] += (float)t;
    }
  auto dlx = dup(lx); auto dlw = dup(lw);
  a.lx = dlx; a.lw = dlw; a.lr = lr;
  double maxerr = 0;
  if (!glu) {
    float* got = dnew<float>((size_t)M * N);
    o.out = got;
    korat::rt::gemm(a, o, 0);
    CK(hipDeviceSynchronize());
    auto G = down(got, (size_t)M * N);
    for (int m = 0; m < M; m++)
      for (int n = 0; n < N; n++) {
        const double want = (double)R[(size_t)m * N + n];
        maxerr = std::max(maxerr, fabs(G[(size_t)m * N + n] - want) / (fabs(want) + 1.0));
      }
    hipFree(got);
  } else {  // rows [16 gate | 16 hidden], out [M, N/2] bf16
    uint16_t* got = dnew<uint16_t>((size_t)M * N / 2);
    korat::rt::gemm_glu(a, got, N / 2, false, kern::Glu::Situ, 0);
    CK(hipDeviceSynchronize());
    auto G = down(got, (size_t)M * N / 2);
    for (int m = 0; m < M; m++)
      for (int f = 0; f < N / 2; f++) {
        const int gr = (f / 16) * 32 + f % 16, hr = gr + 16;
        const double g = R[(size_t)m * N + gr], hv = R[(size_t)m * N + hr];
        const double want = 4.0 * tanh(g / 4) / (1.0 + exp(-g)) * 25.0 * tanh(hv / 25);
        maxerr = std::max(maxerr, fabs(bf2f(G[(size_t)m * N / 2 + f]) - want) / (fabs(want) + 0.1));
      }
    hipFree(got);
  }
  const char* tn[] = {"bf16", "f16", "i8", "fp8", "i4"};
  char name[128];
  snprintf(name, sizeof name, "gemm%s +tail r=%d x=%s w=%s M=%d N=%d K=%d", glu ? "_glu situ" : "", lr, tn[(int)xt],
           tn[(int)wt], M, N, K);
  report(name, maxerr, glu ? 8e-3 : 1e-5);
  hipFree(dX); hipFree(dW); hipFree(dsx); hipFree(dsw); hipFree(ref); hipFree(dlx); hipFree(dlw);
}

// ---------------- benchmarks ----------------
// ---------------- FP4 weights (NVF4 / MXF4) ----------------
static const float E2M1[16] = {0.f, .5f, 1.f, 1.5f, 2.f, 3.f, 4.f, 6.f, -0.f, -.5f, -1.f, -1.5f, -2.f, -3.f, -4.f, -6.f};
struct Fp4W { std::vector<uint8_t> q, sc; int64_t ldsc; };
// random FP4 weights [N][K]: nibbles uniform over all 16 codes; NVF4 scales = random e4m3 codes in [2^-6, 2^4) (or the
// full e4m3 range with wide = true), MXF4 = relative exponents 127 + [-13, 13] (wide) or [-4, 4]
static Fp4W rnd_fp4(kern::DT wt, int N, int K, bool wide) {
  Fp4W w;
  w.q.resize((size_t)N * K / 2);
  for (auto& b : w.q) b = (uint8_t)rng();
  const int blk = kern::dt_block(wt);
  w.ldsc = (int64_t)N * (32 / blk);  // group-major: [K / 32][N][32 / blk]
  w.sc.resize((size_t)(K / 32) * w.ldsc);
  for (auto& b : w.sc) {
    if (wt == kern::DT::NVF4) {
      if (wide) { b = (uint8_t)(rng() % 127); if (b == 0x7f) b = 0x7e; }  // positive e4m3 incl. subnormals, no NaN
      else b = (uint8_t)(0x08 + rng() % (0x58 - 0x08));                  // 2^-6 .. < 2^4
    } else {
      b = (uint8_t)(127 + (int)(rng() % (wide ? 27 : 9)) - (wide ? 13 : 4));
    }
  }
  return w;
}
static float fp4_val(const Fp4W& w, kern::DT wt, int K, int n, int k) {
  const uint8_t b = w.q[((size_t)n * K + k) / 2];
  const float v = E2M1[(k & 1) ? b >> 4 : b & 15];
  const int sb = 32 / kern::dt_block(wt);
  const uint8_t s = w.sc[(size_t)(k / 32) * w.ldsc + (size_t)n * sb + (k % 32) / kern::dt_block(wt)];
  return wt == kern::DT::NVF4 ? v * fp8_dec(s) : ldexpf(v, (int)s - 127);
}
// The FP4 GEMM must equal the same GEMM on the exactly dequantised weights: bit-identical for 16-bit compute (same
// widened values, same WMMA order); fp8 compute (bf8 weights x fp8 activations) against fp16 x fp16 of the same values
static void test_fp4(int M, int N, int K, kern::DT xt, kern::DT wt, bool wide, bool swiglu) {
  using kern::DT;
  std::vector<float> xv;
  auto X = rnd_mat(xt, M, K, xv);
  Fp4W w = rnd_fp4(wt, N, K, wide);
  const DT rt = xt == DT::FP8 ? DT::F16 : xt;  // reference compute type
  std::vector<uint16_t> Xr((size_t)M * K), Wr((size_t)N * K);
  for (size_t i = 0; i < Xr.size(); i++) Xr[i] = rt == DT::BF16 ? f2bf(xv[i]) : f2h(xv[i]);
  for (int n = 0; n < N; n++)
    for (int k = 0; k < K; k++) {
      const float v = fp4_val(w, wt, K, n, k);
      uint16_t u = rt == DT::BF16 ? f2bf(v) : f2h(v);
      if ((rt == DT::BF16 ? bf2f(u) : h2f(u)) != v) { fprintf(stderr, "fp4 test: value %g not exact in the 16-bit type\n", v); exit(1); }
      Wr[(size_t)n * K + k] = u;
    }
  std::vector<float> sx(M, 1.f);
  auto dX = dup(X); auto dXr = dup(Xr); auto dWq = dup(w.q); auto dSc = dup(w.sc); auto dWr = dup(Wr); auto dsx = dup(sx);
  const int No = swiglu ? N / 2 : N;
  float* d1 = dnew<float>((size_t)M * No); float* d2 = dnew<float>((size_t)M * No);
  uint16_t* b1 = dnew<uint16_t>((size_t)M * No); uint16_t* b2 = dnew<uint16_t>((size_t)M * No);
  kern::GemmA a{dX, K, xt, xt == DT::FP8 ? dsx : nullptr, dWq, K, wt, nullptr, M, N, K};
  a.wsc = dSc; a.ldsc = w.ldsc;
  kern::GemmA r{dXr, K, rt, nullptr, dWr, K, rt, nullptr, M, N, K};
  kern::GemmOut o; o.ldo = N; o.mode = kern::OutMode::StoreF32;
  if (swiglu) { korat::rt::gemm_swiglu(a, b1, No, false, 0); korat::rt::gemm_swiglu(r, b2, No, false, 0); }
  else { o.out = d1; korat::rt::gemm(a, o, 0); o.out = d2; korat::rt::gemm(r, o, 0); }
  CK(hipDeviceSynchronize());
  std::vector<float> g1((size_t)M * No), g2((size_t)M * No);
  if (swiglu) { auto u1 = down(b1, g1.size()), u2 = down(b2, g2.size()); for (size_t i = 0; i < g1.size(); i++) { g1[i] = bf2f(u1[i]); g2[i] = bf2f(u2[i]); } }
  else { g1 = down(d1, g1.size()); g2 = down(d2, g2.size()); }
  size_t ndiff = 0; double maxrel = 0, mag = 0;
  for (size_t i = 0; i < g1.size(); i++) mag = std::max(mag, (double)fabsf(g2[i]));
  for (size_t i = 0; i < g1.size(); i++) {
    if (memcmp(&g1[i], &g2[i], 4)) ndiff++;
    maxrel = std::max(maxrel, fabs((double)g1[i] - g2[i]) / (mag + 1e-30));
  }
  const char* tn[] = {"bf16", "f16", "i8", "fp8", "i4", "nvfp4", "mxfp4"};
  char name[160];
  snprintf(name, sizeof name, "fp4 x=%s w=%s M=%d N=%d K=%d%s%s: %zu/%zu differ from the dequantised %s GEMM", tn[(int)xt],
           tn[(int)wt], M, N, K, wide ? " wide" : "", swiglu ? " swiglu" : "", ndiff, g1.size(), tn[(int)rt]);
  // 16-bit compute must be bit-identical; fp8 compute only differs by fp32 accumulation order inside the WMMA
  report(name, xt == DT::FP8 ? maxrel : (double)ndiff, xt == DT::FP8 ? 1e-5 : 0.5);
  hipFree(dX); hipFree(dXr); hipFree(dWq); hipFree(dSc); hipFree(dWr); hipFree(dsx); hipFree(d1); hipFree(d2); hipFree(b1); hipFree(b2);
}

template <class F>
static double timeit(F f, int iters) {
  // warm the clocks up (~100 ms), then best of 5 batches
  hipEvent_t a, b;
  hipEventCreate(&a); hipEventCreate(&b);
  f();
  CK(hipDeviceSynchronize());
  hipEventRecord(a, 0);
  f();
  hipEventRecord(b, 0);
  hipEventSynchronize(b);
  float one;
  hipEventElapsedTime(&one, a, b);
  const int warm = std::max(2, std::min(2000, (int)(100.f / std::max(one, 1e-3f))));
  for (int i = 0; i < warm; i++) f();
  double best = 1e30;
  for (int r = 0; r < 5; r++) {
    hipEventRecord(a, 0);
    for (int i = 0; i < iters; i++) f();
    hipEventRecord(b, 0);
    hipEventSynchronize(b);
    float ms;
    hipEventElapsedTime(&ms, a, b);
    best = std::min(best, (double)ms / iters);
  }
  hipEventDestroy(a); hipEventDestroy(b);
  return best;
}

static void bench_gemm(int M, int N, int K) {
  int8_t* X = dnew<int8_t>(size_t(M) * K); int8_t* W = dnew<int8_t>(size_t(N) * K);
  float* sx = dnew<float>(M); float* sw = dnew<float>(N);
  uint16_t* out = dnew<uint16_t>(size_t(M) * N);
  CK(hipMemset(X, 1, size_t(M) * K)); CK(hipMemset(W, 1, size_t(N) * K));
  CK(hipMemset(sx, 0, M * 4)); CK(hipMemset(sw, 0, N * 4));
  kern::GemmOut o; o.out = out; o.ldo = N;
  double ms = timeit([&] { korat::rt::gemm_i8(X, K, sx, W, K, sw, M, N, K, o, 0); });
  printf("bench gemm_i8   M=%5d N=%5d K=%5d : %7.3f ms  %6.1f TOPS\n", M, N, K, ms, 2.0 * M * N * K / ms / 1e9);
  uint16_t* Xb = dnew<uint16_t>(size_t(M) * K); uint16_t* Wb = dnew<uint16_t>(size_t(N) * K);
  CK(hipMemset(Xb, 0, size_t(M) * K * 2)); CK(hipMemset(Wb, 0, size_t(N) * K * 2));
  ms = timeit([&] { korat::rt::gemm_bf16(Xb, K, Wb, K, M, N, K, o, 0); });
  printf("bench gemm_bf16 M=%5d N=%5d K=%5d : %7.3f ms  %6.1f TFLOPS\n", M, N, K, ms, 2.0 * M * N * K / ms / 1e9);
  hipFree(X); hipFree(W); hipFree(sx); hipFree(sw); hipFree(out); hipFree(Xb); hipFree(Wb);
}

static void bench_attn(int Mq, int N, int H, int D) {
  uint16_t* q = dnew<uint16_t>(size_t(Mq) * H * D);
  uint16_t* kv = dnew<uint16_t>(size_t(N) * H * D);
  uint16_t* o = dnew<uint16_t>(size_t(Mq) * H * D);
  CK(hipMemset(q, 0, size_t(Mq) * H * D * 2)); CK(hipMemset(kv, 0, size_t(N) * H * D * 2));
  kern::AttnArgs a;
  a.q = q; a.q_ts = H * D; a.q_hs = D;
  a.ka = kv; a.va = kv; a.a_ts = H * D; a.a_hs = D; a.lenA = N;
  a.kb = kv; a.vb = kv; a.b_ts = H * D; a.b_hs = D; a.lenB = 0;
  a.o = o; a.o_ts = H * D; a.o_hs = D; a.Mq = Mq; a.heads = H; a.heads_per_kv = 1; a.d = D; a.scale = 0.088f;
  double ms = timeit([&] { korat::rt::attention(a, 0); }, 10);
  printf("bench attn Mq=%d N=%d H=%d D=%d : %7.3f ms  %6.1f TFLOPS\n", Mq, N, H, D, ms, 4.0 * Mq * N * H * D / ms / 1e9);
  hipFree(q); hipFree(kv); hipFree(o);
}

static void bench_quant(int M, int K) {
  float* x = dnew<float>(size_t(M) * K); int8_t* q = dnew<int8_t>(size_t(M) * K); float* s = dnew<float>(M);
  float* v = dnew<float>(K);
  CK(hipMemset(x, 0, size_t(M) * K * 4)); CK(hipMemset(v, 0, K * 4));
  kern::QuantArgs a; a.x = x; a.ldx = K; a.M = M; a.K = K; a.pro = kern::Pro::LayerNormMod; a.vec = v; a.q = q; a.ldq = K; a.sq = s;
  double ms = timeit([&] { kern::quant_rows(a, 0); });
  printf("bench quant(LN+mod+rot) M=%d K=%d : %7.3f ms  %6.1f GB/s\n", M, K, ms, (double)M * K * 5 / ms / 1e6);
  hipFree(x); hipFree(q); hipFree(s); hipFree(v);
}

static double bench_any(int M, int N, int K, kern::DT xt, kern::DT wt, bool swiglu, bool quiet = false,
                        kern::Glu glu = kern::Glu::Silu) {
  const size_t xb = size_t(M) * K * bits_of(xt) / 8, wb = size_t(N) * K * bits_of(wt) / 8;
  std::vector<uint8_t> hx(xb), hw(wb);
  for (auto& v : hx) v = rng() & 0x77;  // keeps fp8 finite and values varied
  for (auto& v : hw) v = rng() & 0x77;
  auto dX = dup(hx); auto dW = dup(hw);
  std::vector<float> ones(std::max(M, N), 1.f);
  auto ds = dup(ones);
  uint16_t* out = dnew<uint16_t>(size_t(M) * N);
  kern::GemmA a{dX, K, xt, ds, dW, K, wt, ds, M, N, K};
  kern::GemmOut o; o.out = out; o.ldo = N;
  double ms = timeit([&] { if (swiglu) korat::rt::gemm_glu(a, out, N / 2, false, glu, 0); else korat::rt::gemm(a, o, 0); }, 20);
  const char* tn[] = {"bf16", "f16", "i8", "fp8", "i4"};
  if (!quiet)
    printf("bench x=%-4s w=%-4s M=%5d N=%5d K=%5d%s : %7.3f ms %6.1f T(FL)OPS\n", tn[(int)xt], tn[(int)wt], M, N, K,
           swiglu ? " swiglu" : "       ", ms, 2.0 * M * N * K / ms / 1e9);
  hipFree(dX); hipFree(dW); hipFree(ds); hipFree(out);
  return 2.0 * M * N * K / ms / 1e9;
}
static kern::DT parse_dt(const char* s) {
  using kern::DT;
  if (!strcmp(s, "bf16")) return DT::BF16;
  if (!strcmp(s, "f16")) return DT::F16;
  if (!strcmp(s, "i8")) return DT::I8;
  if (!strcmp(s, "fp8")) return DT::FP8;
  return DT::I4;
}

// ---- every activation x weight combination on real model shapes, realistic data ----
// Data: 16-bit = N(0, 1), int8 = uniform bytes, fp8 = e4m3 of N(0, 1) * 8, int4 = uniform nibbles (full-range data
// draws the most power; at the 304 W cap that sets the clocks). Times: median of interleaved rounds.
static uint8_t to_e4m3(float f) {
  const uint32_t s = f < 0 ? 0x80 : 0;
  f = fabsf(f);
  if (!(f >= 0.0019531f)) return s;          // below half the smallest subnormal (2^-9)
  if (f >= 448.f) return s | 0x7E;
  int e;
  float m = frexpf(f, &e);                    // f = m 2^e, m in [0.5, 1)
  int E = e - 1 + 7;                          // biased exponent of 1.xxx form
  if (E <= 0) {                               // subnormal: units of 2^-9
    const int q = (int)lrintf(f * 512.f);
    return s | (uint8_t)std::min(q, 7);
  }
  int mant = (int)lrintf((m * 2.f - 1.f) * 8.f);
  if (mant == 8) { mant = 0; E++; }
  if (E > 15 || (E == 15 && mant == 7)) return s | 0x7E;
  return s | (uint8_t)(E << 3 | mant);
}
static void fill_dt(std::vector<uint8_t>& v, kern::DT t) {
  using kern::DT;
  std::normal_distribution<float> nd(0.f, 1.f);
  if (t == DT::BF16 || t == DT::F16) {
    uint16_t* h = (uint16_t*)v.data();
    for (size_t i = 0; i < v.size() / 2; i++) {
      const float f = nd(rng);
      if (t == DT::BF16) { uint32_t u; memcpy(&u, &f, 4); h[i] = (uint16_t)((u + 0x8000u) >> 16); }
      else { const _Float16 x = (_Float16)f; memcpy(&h[i], &x, 2); }
    }
  } else if (t == DT::FP8) {
    for (auto& b : v) b = to_e4m3(nd(rng) * 8.f);
  } else {
    for (auto& b : v) b = (uint8_t)rng();
  }
}
struct WxaShape { const char* name; int N, K; int glu; };  // glu: 0 plain, 1 silu, 2 situ
static void bench_wxa(const char* title, int M, const std::vector<WxaShape>& shapes, int rounds) {
  using kern::DT;
  struct Combo { DT x, w; };
  const Combo all[] = {{DT::BF16, DT::BF16}, {DT::F16, DT::F16}, {DT::BF16, DT::I8}, {DT::F16, DT::I8},
                       {DT::BF16, DT::FP8},  {DT::F16, DT::FP8}, {DT::BF16, DT::I4}, {DT::F16, DT::I4},
                       {DT::I8, DT::I8},     {DT::FP8, DT::FP8}, {DT::I8, DT::I4},   {DT::FP8, DT::I4}, {DT::I4, DT::I4},
                       {DT::BF16, DT::NVF4}, {DT::F16, DT::NVF4}, {DT::BF16, DT::MXF4}, {DT::F16, DT::MXF4},
                       {DT::FP8, DT::MXF4}};
  const char* tn[] = {"bf16", "f16", "i8", "fp8", "i4", "nvf4", "mxf4"};
  // WXA_COMBOS="bf16/i8,f16/i4" restricts the combinations; WXA_CFGS="-1,2" compares tile configs (-1 = heuristic)
  std::vector<Combo> cl;
  const char* ce = getenv("WXA_COMBOS");
  for (auto& c : all)
    if (!ce || strstr(ce, (std::string(tn[(int)c.x]) + "/" + tn[(int)c.w]).c_str())) cl.push_back(c);
  std::vector<int> cfgs;
  if (const char* e = getenv("WXA_CFGS")) { for (const char* q = e; *q;) { cfgs.push_back(atoi(q)); while (*q && *q != ',') q++; if (*q) q++; } }
  if (cfgs.empty()) cfgs.push_back(-1);
  // entries: combo x cfg
  std::vector<Combo> combos;
  std::vector<int> ccfg;
  for (auto& c : cl) for (int f : cfgs) { combos.push_back(c); ccfg.push_back(f); }
  const int NC = (int)combos.size(), NS = (int)shapes.size();
  // one buffer set per combo (weights / activations of the largest shape)
  size_t maxx = 0, maxw = 0, maxn = 0;
  for (auto& s : shapes) { maxx = std::max(maxx, (size_t)M * (s.K + 512) * 2); maxw = std::max(maxw, (size_t)s.N * (s.K + 512) * 2); maxn = std::max(maxn, (size_t)s.N); }
  std::vector<void*> X(NC), Wt(NC);
  std::vector<uint8_t*> Sc(NC, nullptr);  // FP4 block scales [maxn][maxk / 16]
  size_t maxk = 0;
  for (auto& s : shapes) maxk = std::max(maxk, (size_t)s.K);
  const int64_t ldsc = (int64_t)maxn * 2;  // group-major block scales [K / 32][N][2]
  for (int c = 0; c < NC; c++) {
    if (c > 0 && combos[c].x == combos[c - 1].x && combos[c].w == combos[c - 1].w) { X[c] = X[c - 1]; Wt[c] = Wt[c - 1]; Sc[c] = Sc[c - 1]; continue; }
    std::vector<uint8_t> hx(maxx * bits_of(combos[c].x) / 16), hw(maxw * bits_of(combos[c].w) / 16);
    fill_dt(hx, combos[c].x); fill_dt(hw, combos[c].w);
    X[c] = dup(hx); Wt[c] = dup(hw);
    if (kern::dt_fp4(combos[c].w)) {  // NVF4: e4m3 codes around 1, MXF4: relative exponents 127 +- 3
      std::vector<uint8_t> hs((size_t)(maxk / 32) * ldsc);
      for (auto& b : hs) b = combos[c].w == DT::NVF4 ? (uint8_t)(0x30 + rng() % 16) : (uint8_t)(124 + rng() % 7);
      Sc[c] = dup(hs);
    }
  }
  std::vector<float> sc(std::max((size_t)M, maxn), 0.01f);
  float* ds = dup(sc);
  uint16_t* out = dnew<uint16_t>((size_t)M * maxn);
  std::vector<std::vector<std::vector<double>>> t(NS, std::vector<std::vector<double>>(NC));
  hipEvent_t a, b;
  hipEventCreate(&a); hipEventCreate(&b);
  for (int r = 0; r < rounds; r++)
    for (int si = 0; si < NS; si++)
      for (int c = 0; c < NC; c++) {
        const WxaShape& s = shapes[si];
        // as the engine's padded layers (RowPlace::pad): weight rows of a multiple of 4 KiB get 128 more bytes, and
        // the activation rows with them
        const bool pad = (int64_t)s.K * bits_of(combos[c].w) / 8 % 4096 == 0;
        const int64_t ldw = pad ? s.K + 128 * 8 / bits_of(combos[c].w) : s.K, ldx = pad ? s.K + 128 * 8 / bits_of(combos[c].x) : s.K;
        kern::GemmA g{X[c], ldx, combos[c].x, ds, Wt[c], ldw, combos[c].w, ds, M, s.N, s.K};
        g.wsc = Sc[c]; g.ldsc = ldsc;
        kern::GemmOut o; o.out = out; o.ldo = s.N;
        korat::sched::gemm_set_override(ccfg[c], -1);
        auto f = [&] {
          if (s.glu) korat::rt::gemm_glu(g, out, s.N / 2, false, s.glu == 2 ? kern::Glu::Situ : kern::Glu::Silu, 0);
          else korat::rt::gemm(g, o, 0);
        };
        f();
        hipEventRecord(a, 0);
        f();
        hipEventRecord(b, 0);
        hipEventSynchronize(b);
        float one;
        hipEventElapsedTime(&one, a, b);
        const int n = std::max(2, std::min(200, (int)(6.f / std::max(one, 1e-3f))));  // ~6 ms batches
        hipEventRecord(a, 0);
        for (int i = 0; i < n; i++) f();
        hipEventRecord(b, 0);
        hipEventSynchronize(b);
        float ms;
        hipEventElapsedTime(&ms, a, b);
        t[si][c].push_back(ms / n);
        korat::sched::gemm_set_override(-1, -1);
      }
  printf("\n%s, M = %d: T(FL)OPS per shape (median of %d interleaved rounds), right: total ms of the shapes\n", title, M, rounds);
  printf("x/w      ");
  for (auto& s : shapes) printf(" %14s", s.name);
  printf("   total ms\n");
  for (int c = 0; c < NC; c++) {
    printf("%-4s/%-4s", tn[(int)combos[c].x], tn[(int)combos[c].w]);
    if (cfgs.size() > 1 || cfgs[0] >= 0) printf(" c%-2d", ccfg[c]);
    double tot = 0;
    for (int si = 0; si < NS; si++) {
      auto v = t[si][c];
      std::sort(v.begin(), v.end());
      const double ms = v[v.size() / 2];
      tot += ms;
      printf(" %14.1f", 2.0 * M * shapes[si].N * shapes[si].K / ms / 1e9);
    }
    printf("   %8.3f\n", tot);
  }
  for (int c = 0; c < NC; c++)
    if (!(c > 0 && X[c] == X[c - 1])) { hipFree(X[c]); hipFree(Wt[c]); if (Sc[c]) hipFree(Sc[c]); }
  hipFree(ds); hipFree(out);
}

static void sweep_gemm(int M, int N, int K) {
  int8_t* X = dnew<int8_t>(size_t(M) * K); int8_t* W = dnew<int8_t>(size_t(N) * K);
  float* sx = dnew<float>(M); float* sw = dnew<float>(N);
  uint16_t* out = dnew<uint16_t>(size_t(M) * N);
  uint16_t* Xb = dnew<uint16_t>(size_t(M) * K); uint16_t* Wb = dnew<uint16_t>(size_t(N) * K);
  CK(hipMemset(X, 1, size_t(M) * K)); CK(hipMemset(W, 1, size_t(N) * K));
  CK(hipMemset(Xb, 0, size_t(M) * K * 2)); CK(hipMemset(Wb, 0, size_t(N) * K * 2));
  CK(hipMemset(sx, 0, M * 4)); CK(hipMemset(sw, 0, N * 4));
  kern::GemmOut o; o.out = out; o.ldo = N;
  for (int cfg : {0, 1, 2})
    for (int g : {4, 8, 16, 32, 64}) {
      korat::sched::gemm_set_override(cfg, g);
      double ms = timeit([&] { korat::rt::gemm_i8(X, K, sx, W, K, sw, M, N, K, o, 0); });
      double ms2 = timeit([&] { korat::rt::gemm_bf16(Xb, K, Wb, K, M, N, K, o, 0); });
      printf("M=%5d N=%5d K=%5d cfg=%d group=%2d : i8 %6.1f TOPS  bf16 %6.1f TFLOPS\n", M, N, K, cfg, g,
             2.0 * M * N * K / ms / 1e9, 2.0 * M * N * K / ms2 / 1e9);
    }
  korat::sched::gemm_set_override(-1, -1);
  hipFree(X); hipFree(W); hipFree(sx); hipFree(sw); hipFree(out); hipFree(Xb); hipFree(Wb);
}

int main(int argc, char** argv) {
  korat::device_init();  // the first GPU this build has code for (and KORAT_EMU_GPU's CU mask, before HIP starts)
  if (argc > 2 && strcmp(argv[1], "wxadump") == 0) {  // wxadump <dir>: GEMM outputs of every combo (bit-exactness A/B)
    using kern::DT;
    const DT all[][2] = {{DT::BF16, DT::BF16}, {DT::F16, DT::F16}, {DT::BF16, DT::I8}, {DT::F16, DT::I8}, {DT::BF16, DT::FP8},
                         {DT::F16, DT::FP8},   {DT::BF16, DT::I4}, {DT::F16, DT::I4}, {DT::I8, DT::I8},   {DT::FP8, DT::FP8},
                         {DT::I8, DT::I4},     {DT::FP8, DT::I4},  {DT::I4, DT::I4}};
    const char* tn[] = {"bf16", "f16", "i8", "fp8", "i4"};
    struct Sh { int M, N, K, glu; } shapes[] = {{300, 512, 1024, 0}, {300, 512, 1024, 1}, {1100, 2304, 3072, 0}, {1100, 2304, 3072, 1}, {40, 256, 4096, 0}};
    for (auto& c : all)
      for (auto& s : shapes) {
        rng.seed(77);
        std::vector<uint8_t> hx((size_t)s.M * s.K * bits_of(c[0]) / 8), hw((size_t)s.N * s.K * bits_of(c[1]) / 8);
        fill_dt(hx, c[0]); fill_dt(hw, c[1]);
        std::vector<float> sx(s.M), sw(s.N);
        for (auto& v : sx) v = 0.01f + 0.001f * (rng() % 100);
        for (auto& v : sw) v = 0.01f + 0.001f * (rng() % 100);
        auto dX = dup(hx); auto dW = dup(hw); auto dsx = dup(sx); auto dsw = dup(sw);
        const size_t on = s.glu ? (size_t)s.M * s.N / 2 * 2 : (size_t)s.M * s.N * 4;
        uint8_t* out = dnew<uint8_t>(on);
        kern::GemmA g{dX, s.K, c[0], dsx, dW, s.K, c[1], dsw, s.M, s.N, s.K};
        if (s.glu) korat::rt::gemm_glu(g, out, s.N / 2, c[0] == DT::F16, kern::Glu::Silu, 0);
        else { kern::GemmOut o; o.out = out; o.ldo = s.N; o.mode = kern::OutMode::StoreF32; korat::rt::gemm(g, o, 0); }
        CK(hipDeviceSynchronize());
        std::vector<uint8_t> h(on);
        CK(hipMemcpy(h.data(), out, on, hipMemcpyDeviceToHost));
        char fn[512];
        snprintf(fn, sizeof fn, "%s/%s_%s_%d_%d_%d_%d.bin", argv[2], tn[(int)c[0]], tn[(int)c[1]], s.M, s.N, s.K, s.glu);
        FILE* f = fopen(fn, "wb"); fwrite(h.data(), 1, on, f); fclose(f);
        hipFree(dX); hipFree(dW); hipFree(dsx); hipFree(dsw); hipFree(out);
      }
    for (int q8 = 0; q8 < 2; q8++)  // attention, bf16 and int8 Q.K, two key segments
      for (int M : {1000, 300}) {
        rng.seed(5);
        const int H = 4, D = 128, lenA = 700, lenB = M, pad = (lenA + 63) / 64 * 64, padb = (lenB + 63) / 64 * 64;
        std::vector<uint16_t> hq((size_t)M * H * D), hka((size_t)lenA * H * D), hkb((size_t)lenB * H * D);
        for (auto& v : hq) v = f2bf(urand() * 2);
        for (auto& v : hka) v = f2bf(urand() * 2);
        for (auto& v : hkb) v = f2bf(urand() * 2);
        auto q = dup(hq); auto ka = dup(hka); auto kb = dup(hkb);
        uint16_t* va = dnew<uint16_t>((size_t)H * D * pad); uint16_t* vb = dnew<uint16_t>((size_t)H * D * padb);
        CK(hipMemset(va, 0, (size_t)H * D * pad * 2)); CK(hipMemset(vb, 0, (size_t)H * D * padb * 2));
        kern::transpose_bf16(ka, lenA, H * D, H * D, va, pad, 0);
        kern::transpose_bf16(kb, lenB, H * D, H * D, vb, padb, 0);
        uint16_t* o = dnew<uint16_t>((size_t)M * H * D);
        kern::AttnArgs a;
        a.q = q; a.q_ts = H * D; a.q_hs = D;
        a.ka = ka; a.va = va; a.a_ts = H * D; a.a_hs = D; a.lenA = lenA;
        a.kb = kb; a.vb = vb; a.b_ts = H * D; a.b_hs = D; a.lenB = lenB;
        a.v_trans = true; a.a_vhs = (int64_t)D * pad; a.a_vds = pad; a.b_vhs = (int64_t)D * padb; a.b_vds = padb;
        a.o = o; a.o_ts = H * D; a.o_hs = D; a.Mq = M; a.heads = H; a.heads_per_kv = 1; a.d = D; a.scale = 0.088f;
        std::vector<int8_t> q8h(hq.size()), ka8h(hka.size()), kb8h(hkb.size());
        for (auto& v : q8h) v = (int8_t)(rng() % 255 - 127);
        for (auto& v : ka8h) v = (int8_t)(rng() % 255 - 127);
        for (auto& v : kb8h) v = (int8_t)(rng() % 255 - 127);
        std::vector<float> sq((size_t)M * H), ska((size_t)lenA * H), skb((size_t)lenB * H);
        for (auto& v : sq) v = 0.005f + 0.0001f * (rng() % 100);
        for (auto& v : ska) v = 0.005f + 0.0001f * (rng() % 100);
        for (auto& v : skb) v = 0.005f + 0.0001f * (rng() % 100);
        auto dq8 = dup(q8h); auto dka8 = dup(ka8h); auto dkb8 = dup(kb8h); auto dsq = dup(sq); auto dska = dup(ska); auto dskb = dup(skb);
        if (q8) { a.qk8 = true; a.q8 = dq8; a.sq = dsq; a.kv_heads = H; a.ka8 = dka8; a.ska = dska; a.kb8 = dkb8; a.skb = dskb; }
        for (int cfg : {-1, 0, 1, 2, 3}) {
          korat::sched::attention_set_override(cfg);
          korat::rt::attention(a, 0);
          CK(hipDeviceSynchronize());
          std::vector<uint16_t> h((size_t)M * H * D);
          CK(hipMemcpy(h.data(), o, h.size() * 2, hipMemcpyDeviceToHost));
          char fn[512];
          snprintf(fn, sizeof fn, "%s/attn_q%d_M%d_cfg%d.bin", argv[2], q8, M, cfg);
          FILE* f = fopen(fn, "wb"); fwrite(h.data(), 2, h.size(), f); fclose(f);
        }
        korat::sched::attention_set_override(-1);
      }
    return 0;
  }
  if (argc > 1 && strcmp(argv[1], "gasm") == 0) {  // asm K loop (GemmPlan::as) vs the compiled loop: byte-exact outputs
    using kern::DT;
    const DT types[] = {DT::BF16, DT::F16, DT::I8, DT::FP8, DT::I4};
    const char* tn[] = {"bf16", "f16", "i8", "fp8", "i4"};
    int bad = 0, n = 0;
    // run(f): outputs of f() with the asm loop off and on (each output buffer poisoned first), compared byte for byte
    auto both = [&](const char* what, std::vector<std::pair<void*, size_t>> outs, auto&& f) {
      std::vector<std::vector<uint8_t>> res[2];
      for (int as = 0; as < 2; as++) {
        korat::sched::gemm_set_asm_override(as);
        for (auto& o : outs) CK(hipMemset(o.first, 0x5A, o.second));
        f();
        CK(hipDeviceSynchronize());
        for (auto& o : outs) res[as].push_back(down((const uint8_t*)o.first, o.second));
      }
      korat::sched::gemm_set_asm_override(-1);
      n++;
      if (res[0] != res[1]) { bad++; printf("FAIL %s\n", what); }
    };
    for (DT t : types) {
      const int bits = kern::dt_bits(t), epr = 512 / bits;  // K elements per 64-byte K tile
      // K tiles: 2..3 (single buffer only / compiled fallback for the double buffer), 5, 9, 17, 70 (double buffer)
      struct Sh { int M, N, kt; } shapes[] = {{300, 544, 2}, {129, 288, 3}, {700, 1056, 5}, {1000, 2080, 9}, {1100, 2304, 17}, {520, 2048, 70}, {1300, 4096, 40}, {600, 2304, 150}};
      for (const auto& sh : shapes) {
        const int M = sh.M, N = sh.N, K = sh.kt * epr;
        rng.seed(11);
        std::vector<uint8_t> hx((size_t)M * K * bits / 8), hw((size_t)N * K * bits / 8);
        fill_dt(hx, t); fill_dt(hw, t);
        std::vector<float> sx(M), sw(N), bias(N), gate(N), post(N);
        for (auto& v : sx) v = 0.01f + 0.001f * (rng() % 100);
        for (auto& v : sw) v = 0.01f + 0.001f * (rng() % 100);
        for (auto& v : bias) v = urand();
        for (auto& v : gate) v = urand();
        for (auto& v : post) v = urand();
        auto dX = dup(hx); auto dW = dup(hw); auto dsx = dup(sx); auto dsw = dup(sw); auto db = dup(bias); auto dg = dup(gate); auto dp = dup(post);
        const bool q = bits < 16;
        kern::GemmA g{dX, K, t, q ? dsx : nullptr, dW, K, t, q ? dsw : nullptr, M, N, K};
        float* out = dnew<float>((size_t)M * N);
        char what[160];
        for (int cfg : {-1, 0, 1, 2}) {
          korat::sched::gemm_set_override(cfg, -1);
          for (int mode : {0, 1, 3, 4}) {  // StoreBF16, StoreF32, AddF32, ResidGateF32 (+ post: EPI 3 where fused)
            kern::GemmOut o; o.out = out; o.ldo = N; o.mode = (kern::OutMode)mode; o.bias = mode == 1 ? db : nullptr;
            if (mode == 4) { o.gate = dg; o.post = dp; }
            snprintf(what, sizeof what, "%s M=%d N=%d K=%d cfg=%d mode=%d", tn[(int)t], M, N, K, cfg, mode);
            both(what, {{out, (size_t)M * N * 4}}, [&] {
              if (mode >= 3) CK(hipMemset(out, 0, (size_t)M * N * 4));
              korat::rt::gemm(g, o, 0);
            });
          }
          snprintf(what, sizeof what, "%s M=%d N=%d K=%d cfg=%d glu", tn[(int)t], M, N, K, cfg);
          both(what, {{out, (size_t)M * N}}, [&] { korat::rt::gemm_glu(g, out, N / 2, t == DT::F16, kern::Glu::Silu, 0); });
        }
        korat::sched::gemm_set_override(-1, -1);
        hipFree(dX); hipFree(dW); hipFree(dsx); hipFree(dsw); hipFree(db); hipFree(dg); hipFree(dp); hipFree(out);
      }
      // fused QKV epilogue (128 x 256 double buffer): 2 query + 2 key / value heads, a trailing gate block
      for (int kt : {5, 24}) {
        const int M = 777, H = 2, D = 128, N = 3 * H * D + 256, K = kt * epr, pad = (M + 63) / 64 * 64;
        rng.seed(13);
        std::vector<uint8_t> hx((size_t)M * K * bits / 8), hw((size_t)N * K * bits / 8);
        fill_dt(hx, t); fill_dt(hw, t);
        std::vector<float> sx(M), sw(N), qw(D), kw(D), cs((size_t)M * D);
        for (auto& v : sx) v = 0.01f + 0.001f * (rng() % 100);
        for (auto& v : sw) v = 0.01f + 0.001f * (rng() % 100);
        for (auto& v : qw) v = 1.f + 0.1f * urand();
        for (auto& v : kw) v = 1.f + 0.1f * urand();
        for (auto& v : cs) v = urand();
        auto dX = dup(hx); auto dW = dup(hw); auto dsx = dup(sx); auto dsw = dup(sw); auto dqw = dup(qw); auto dkw = dup(kw); auto dcs = dup(cs);
        const bool q = bits < 16;
        kern::GemmA g{dX, K, t, q ? dsx : nullptr, dW, K, t, q ? dsw : nullptr, M, N, K};
        uint16_t *fq = dnew<uint16_t>((size_t)M * H * D), *fk = dnew<uint16_t>((size_t)M * H * D), *fvt = dnew<uint16_t>((size_t)H * D * pad);
        uint16_t* rest = dnew<uint16_t>((size_t)M * 256);
        kern::QKVEpi e;
        e.H = H; e.qw = dqw; e.kw = dkw; e.eps = 1e-6f; e.cs = dcs; e.ldq = H * D; e.ldk = H * D; e.q = fq; e.k = fk;
        e.vt = fvt; e.vt_hs = (int64_t)D * pad; e.vt_ds = pad; e.rest = rest; e.ld_rest = 256;
        char what[160];
        snprintf(what, sizeof what, "%s qkv M=%d K=%d", tn[(int)t], M, K);
        both(what, {{fq, (size_t)M * H * D * 2}, {fk, (size_t)M * H * D * 2}, {fvt, (size_t)H * D * pad * 2}, {rest, (size_t)M * 512}},
             [&] { korat::rt::gemm_qkv(g, nullptr, e, 0); });
        hipFree(dX); hipFree(dW); hipFree(dsx); hipFree(dsw); hipFree(dqw); hipFree(dkw); hipFree(dcs);
        hipFree(fq); hipFree(fk); hipFree(fvt); hipFree(rest);
      }
    }
    // grouped (MoE) GEMM: ragged problems, gathered X rows / scattered fp32 output rows, SwiGLU gate / up and fp32
    // down; K tiles 32 / 8 (asm loop, deep8) and 7 / 6 (compiled fallback); int4: compiled only
    {
      const DT gts[] = {DT::BF16, DT::I8, DT::FP8, DT::I4};
      const char* gtn[] = {"bf16", "i8", "fp8", "i4"};
      const int prow[] = {1, 15, 17, 64, 65, 100, 129, 200, 300, 31};
      const int np = 10, T = 400;
      struct GS { int N, K; bool glu, gather; } gss[] = {
          {512, 1024, true, true}, {1024, 256, false, true}, {512, 256, true, false}, {448, 224, true, true}, {256, 192, false, false}};
      for (int wi = 0; wi < 4; wi++) {
        const DT wt = gts[wi];
        const int wb = kern::dt_bits(wt);
        for (const auto& gs : gss) {
          const int N = gs.N, K = gs.K;
          rng.seed(17 + N + K + wi);
          int tot = 0;
          for (int r : prow) tot += r;
          std::vector<uint8_t> hx((size_t)std::max(T, tot) * K * 2);
          fill_dt(hx, DT::BF16);
          auto dX = dup(hx);
          std::vector<int> xr(tot), orr(tot);
          for (auto& v : xr) v = rng() % T;
          for (int i = 0; i < tot; i++) orr[i] = i;
          std::shuffle(orr.begin(), orr.end(), rng);
          auto dxr = dup(xr); auto dor = dup(orr);
          const int ldo = gs.glu ? N / 2 : N;
          void* out = dnew<float>((size_t)tot * N);
          std::vector<kern::GemmProb> pr;
          std::vector<void*> keep;
          int t0 = 0, off = 0;
          for (int p = 0; p < np; p++) {
            const int m = prow[p];
            std::vector<uint8_t> hw((size_t)N * K * wb / 8);
            fill_dt(hw, wt);
            std::vector<float> sw(N);
            for (auto& v : sw) v = 0.01f + 0.001f * (rng() % 100);
            auto dw = dup(hw); auto dsw = dup(sw);
            keep.push_back(dw); keep.push_back(dsw);
            kern::GemmProb g{};
            g.x = gs.gather ? (const void*)dX : (const void*)((const uint16_t*)dX + (size_t)off * K);
            g.w = dw; g.sw = wt == DT::BF16 ? nullptr : dsw; g.M = m; g.t0 = t0;
            if (gs.gather) g.xrow = dxr + off;
            if (gs.glu) g.out = (uint16_t*)out + (size_t)off * ldo;
            else if (gs.gather) { g.out = out; g.orow = dor + off; }
            else g.out = (float*)out + (size_t)off * ldo;
            pr.push_back(g);
            t0 += kern::gemm_grouped_tiles(m, N, korat::sched::grouped_cfg());
            off += m;
          }
          auto dpr = dup(pr);
          kern::GemmA a{};
          a.xt = DT::BF16; a.ldx = K; a.wt = wt; a.ldw = K; a.N = N; a.K = K;
          kern::GemmOut o;
          o.ldo = ldo;
          if (!gs.glu) o.mode = kern::OutMode::StoreF32;
          char what[160];
          snprintf(what, sizeof what, "grouped %s N=%d K=%d %s%s", gtn[wi], N, K, gs.glu ? "glu" : "f32", gs.gather ? " gather/scatter" : "");
          both(what, {{out, (size_t)tot * N * 4}},
               [&] { kern::gemm_grouped(a, dpr, np, t0, gs.glu, o, korat::sched::grouped_plan(), 0); });
          for (void* k : keep) hipFree(k);
          hipFree(dX); hipFree(dxr); hipFree(dor); hipFree(out); hipFree(dpr);
        }
      }
    }
    printf("gasm: %d / %d failing\n", bad, n);
    return bad != 0;
  }
  if (argc > 1 && strcmp(argv[1], "dring") == 0) {  // DiT attention ring kernel vs k_attn_vt (cfg 1 / 0 / 2): bit-exact
    struct Case { int M, H, G, lenA, lenB; bool q8, gate; int win; float scale; };
    // win: 0 none, 1 block-causal prefix (Qwen-style kv_hi), 2 random windows incl. empty rows, 3 sliding window
    const Case cases[] = {
        {1000, 4, 1, 700, 1000, false, false, 0, 0.088f}, {300, 4, 1, 700, 300, false, false, 0, 0.5f},
        {50, 4, 1, 0, 50, false, false, 0, 0.088f},       {1000, 8, 2, 700, 1000, false, false, 1, 0.088f},
        {777, 6, 3, 333, 777, false, true, 2, 0.4f},      {1500, 4, 1, 0, 1500, false, false, 3, 0.088f},
        {1000, 4, 1, 700, 1000, true, false, 0, 0.088f},  {300, 4, 1, 700, 300, true, false, 0, 0.5f},
        {1000, 8, 2, 700, 1000, true, true, 1, 0.088f},   {777, 6, 3, 333, 777, true, false, 2, 0.4f},
        {1500, 4, 1, 0, 1500, true, false, 3, 0.088f},    {4096, 4, 1, 0, 4096, false, false, 0, 0.088f}};
    int bad = 0;
    for (const Case& c : cases) {
      rng.seed(11 + c.M + c.H);
      const int H = c.H, HK = H / c.G, D = 128, M = c.M, lenA = c.lenA, lenB = c.lenB, ntot = lenA + lenB;
      const int pad = (std::max(lenA, 1) + 63) / 64 * 64, padb = (lenB + 63) / 64 * 64;
      std::vector<uint16_t> hq((size_t)M * H * D), hka((size_t)std::max(lenA, 1) * HK * D), hkb((size_t)lenB * HK * D), hg((size_t)M * H * D);
      for (auto& v : hq) v = f2bf(urand() * 2);
      for (auto& v : hka) v = f2bf(urand() * 2);
      for (auto& v : hkb) v = f2bf(urand() * 2);
      for (auto& v : hg) v = f2bf(urand() * 3);
      auto q = dup(hq); auto ka = dup(hka); auto kb = dup(hkb); auto gt = dup(hg);
      uint16_t* va = dnew<uint16_t>((size_t)HK * D * pad); uint16_t* vb = dnew<uint16_t>((size_t)HK * D * padb);
      CK(hipMemset(va, 0, (size_t)HK * D * pad * 2)); CK(hipMemset(vb, 0, (size_t)HK * D * padb * 2));
      if (lenA) kern::transpose_bf16(ka, lenA, HK * D, HK * D, va, pad, 0);
      kern::transpose_bf16(kb, lenB, HK * D, HK * D, vb, padb, 0);
      std::vector<int> lo(M, 0), hi(M, ntot);
      for (int i = 0; i < M; i++) {
        if (c.win == 1) hi[i] = std::min(ntot, lenA + (i / 97 + 1) * 97);
        if (c.win == 2) { lo[i] = rng() % ntot; hi[i] = i % 13 == 0 ? lo[i] : lo[i] + rng() % (ntot - lo[i] + 1); }
        if (c.win == 3) { lo[i] = std::max(0, lenA + i - 300); hi[i] = std::min(ntot, lenA + i + 300); }
      }
      auto dlo = dup(lo); auto dhi = dup(hi);
      uint16_t* o = dnew<uint16_t>((size_t)M * H * D);
      kern::AttnArgs a;
      a.q = q; a.q_ts = H * D; a.q_hs = D;
      a.ka = ka; a.va = va; a.a_ts = HK * D; a.a_hs = D; a.lenA = lenA;
      a.kb = kb; a.vb = vb; a.b_ts = HK * D; a.b_hs = D; a.lenB = lenB;
      a.v_trans = true; a.a_vhs = (int64_t)D * pad; a.a_vds = pad; a.b_vhs = (int64_t)D * padb; a.b_vds = padb;
      a.o = o; a.o_ts = H * D; a.o_hs = D; a.Mq = M; a.heads = H; a.heads_per_kv = c.G; a.d = D; a.scale = c.scale;
      if (c.win) { a.kv_lo = dlo; a.kv_hi = dhi; }
      if (c.gate) { a.gate = gt; a.g_ts = H * D; a.g_hs = D; }
      std::vector<int8_t> q8h(hq.size()), ka8h(hka.size()), kb8h(hkb.size());
      for (auto& v : q8h) v = (int8_t)(rng() % 255 - 127);
      for (auto& v : ka8h) v = (int8_t)(rng() % 255 - 127);
      for (auto& v : kb8h) v = (int8_t)(rng() % 255 - 127);
      std::vector<float> sq((size_t)M * H), ska((size_t)std::max(lenA, 1) * HK), skb((size_t)lenB * HK);
      for (auto& v : sq) v = 0.005f + 0.0001f * (rng() % 100);
      for (auto& v : ska) v = 0.005f + 0.0001f * (rng() % 100);
      for (auto& v : skb) v = 0.005f + 0.0001f * (rng() % 100);
      auto dq8 = dup(q8h); auto dka8 = dup(ka8h); auto dkb8 = dup(kb8h); auto dsq = dup(sq); auto dska = dup(ska); auto dskb = dup(skb);
      if (c.q8) { a.qk8 = true; a.q8 = dq8; a.sq = dsq; a.kv_heads = HK; a.ka8 = dka8; a.ska = dska; a.kb8 = dkb8; a.skb = dskb; }
      auto run = [&](int cfg, int ring) {
        CK(hipMemset(o, 0xAB, (size_t)M * H * D * 2));
        korat::sched::attention_set_override(cfg);
        korat::sched::attention_ring_set_override(ring);
        korat::rt::attention(a, 0);
        CK(hipDeviceSynchronize());
        std::vector<uint16_t> h((size_t)M * H * D);
        CK(hipMemcpy(h.data(), o, h.size() * 2, hipMemcpyDeviceToHost));
        return h;
      };
      for (int cfg : c.q8 ? std::vector<int>{2} : (M <= 64 ? std::vector<int>{0} : std::vector<int>{1, 0})) {
        const auto ref = run(cfg, -1);
        for (int v = 0; v < kern::attention_ring_variants(c.q8); v++) {
          const auto got = run(cfg, v);
          size_t d = 0, first = SIZE_MAX;
          for (size_t i = 0; i < ref.size(); i++)
            if (ref[i] != got[i]) { d++; if (first == SIZE_MAX) first = i; }
          printf("dring M=%d H=%d G=%d A=%d B=%d q8=%d gate=%d win=%d scale=%.3f cfg %d ring %d: %zu of %zu differ", M, H,
                 c.G, lenA, lenB, c.q8, c.gate, c.win, c.scale, cfg, v, d, ref.size());
          if (d) printf(" (first at q %zu h %zu d %zu: %04x vs %04x)", first / (H * D), first / D % H, first % D, ref[first], got[first]);
          printf("\n");
          bad += d != 0;
        }
      }
      korat::sched::attention_set_override(-1);
      korat::sched::attention_ring_set_override(-2);
      for (void* p : std::initializer_list<void*>{q, ka, kb, gt, va, vb, dlo, dhi, o, dq8, dka8, dkb8, dsq, dska, dskb}) hipFree(p);
    }
    printf("dring: %d failing\n", bad);
    return bad != 0;
  }
  if (argc > 1 && strcmp(argv[1], "dring256") == 0) {  // head-dim-256 ring vs the plain k_attn<256, 4, 16>: bit-exact
    // dist: 0 uniform, 1 logits rising along the keys (rescales inside the second 16-key half), 2 wide logits (exp2f
    // range reduction, x < -126), 3 a NaN key and an inf query, 4 Ideogram-like (normal q / k, |x| ~ 3)
    struct Case { int M, H, G, n; float scale; int dist; };
    const Case cases[] = {{4352, 2, 1, 4352, 0.0625f, 4}, {1000, 3, 1, 1000, 0.0625f, 0}, {77, 2, 1, 77, 0.0625f, 0},
                          {16, 1, 1, 16, 0.0625f, 0},     {17, 1, 1, 17, 0.0625f, 0},     {33, 2, 1, 33, 0.5f, 0},
                          {48, 1, 1, 48, 0.0625f, 1},     {300, 4, 2, 300, 0.0625f, 0},   {640, 2, 1, 640, 0.0625f, 1},
                          {500, 2, 1, 500, 2.f, 2},       {200, 2, 1, 200, 30.f, 2},      {130, 2, 1, 130, 0.0625f, 3},
                          {100, 2, 1, 700, 0.0625f, 4},   {700, 6, 3, 100, 0.25f, 4},     {1, 1, 1, 1, 0.0625f, 0},
                          {4113, 2, 1, 4113, 0.0625f, 4}};
    std::normal_distribution<float> nd(0.f, 1.f);
    int bad = 0;
    for (const Case& c : cases) {
      rng.seed(29 + c.M + c.H + c.dist);
      const int H = c.H, HK = H / c.G, D = 256, M = c.M, n = c.n;
      std::vector<uint16_t> hq((size_t)M * H * D), hk((size_t)n * HK * D), hv((size_t)n * HK * D);
      auto gen = [&](std::vector<uint16_t>& v, bool isk) {
        for (size_t i = 0; i < v.size(); i++) {
          float x = urand() * 2;
          if (c.dist == 4) x = nd(rng) * 3;
          if (c.dist == 2) x = nd(rng) * 4;
          if (c.dist == 1 && isk) x = urand() * 0.2f + 0.05f * (float)(i / (HK * D)) / 16.f;  // grows along the keys
          if (c.dist == 1 && !isk) x = 0.5f + 0.1f * urand();
          v[i] = f2bf(x);
        }
      };
      gen(hq, false); gen(hk, true); gen(hv, false);
      if (c.dist == 3) {
        hk[(size_t)37 * HK * D + 5] = 0x7fc1;            // a NaN in key 37 (kv head 0)
        hq[(size_t)9 * H * D + 3] = 0x7f80;              // +inf in query 9 (head 0)
        hv[(size_t)50 * HK * D + 7] = 0xff80;            // -inf in value 50
      }
      auto q = dup(hq); auto k = dup(hk); auto v = dup(hv);
      uint16_t* o = dnew<uint16_t>((size_t)M * H * D);
      kern::AttnArgs a;
      a.q = q; a.q_ts = H * D; a.q_hs = D;
      a.ka = k; a.va = v; a.a_ts = HK * D; a.a_hs = D; a.lenA = n;
      a.kb = k; a.vb = v; a.b_ts = HK * D; a.b_hs = D; a.lenB = 0;
      a.o = o; a.o_ts = H * D; a.o_hs = D; a.Mq = M; a.heads = H; a.heads_per_kv = c.G; a.d = D; a.scale = c.scale;
      auto run = [&](int ring) {
        CK(hipMemset(o, 0xAB, (size_t)M * H * D * 2));
        korat::sched::attention_ring_set_override(ring);
        korat::rt::attention(a, 0);
        CK(hipDeviceSynchronize());
        std::vector<uint16_t> h((size_t)M * H * D);
        CK(hipMemcpy(h.data(), o, h.size() * 2, hipMemcpyDeviceToHost));
        return h;
      };
      auto cmp = [&](const std::vector<uint16_t>& ref, const std::vector<uint16_t>& got, const char* what) {
        size_t d = 0, first = SIZE_MAX, nan = 0;
        for (size_t i = 0; i < ref.size(); i++) {
          if ((ref[i] & 0x7fff) > 0x7f80) nan++;
          if (ref[i] != got[i]) { d++; if (first == SIZE_MAX) first = i; }
        }
        printf("dring256 M=%d H=%d G=%d n=%d scale=%.4f dist=%d %s: %zu of %zu differ (%zu NaN)", M, H, c.G, n, c.scale,
               c.dist, what, d, ref.size(), nan);
        if (d) printf(" (first at q %zu h %zu d %zu: %04x vs %04x)", first / (H * D), first / D % H, first % D, ref[first], got[first]);
        printf("\n");
        bad += d != 0;
      };
      const auto ref = run(-1);
      for (int var = 0; var < kern::attention_ring_variants(false, 256); var++) {
        const auto got = run(var);
        cmp(ref, got, ("ring " + std::to_string(var)).c_str());
      }
      korat::sched::attention_ring_set_override(-2);
      for (void* p : std::initializer_list<void*>{q, k, v, o}) hipFree(p);
    }
    {  // the producer path (Ideogram): q / k norm + RoPE in place + plain kernel vs the norm writing K tiles + the ring
      const int M = 1101, H = 3, D = 256, NQ = 3 * H * D;
      rng.seed(7);
      std::vector<uint16_t> hx((size_t)M * NQ);
      for (auto& v : hx) v = f2bf(nd(rng) * 2);
      std::vector<float> qw(D), kw(D), cs((size_t)M * D);
      for (auto& v : qw) v = 0.5f + urand() * 0.4f;
      for (auto& v : kw) v = 0.5f + urand() * 0.4f;
      for (int m = 0; m < M; m++)
        for (int j = 0; j < D / 2; j++) {
          const float ang = (float)m * powf(5e6f, -(float)j / (D / 2));
          cs[((size_t)m * (D / 2) + j) * 2] = bf2f(f2bf(cosf(ang)));
          cs[((size_t)m * (D / 2) + j) * 2 + 1] = bf2f(f2bf(sinf(ang)));
        }
      auto x0 = dup(hx); auto x1 = dup(hx); auto dqw = dup(qw); auto dkw = dup(kw); auto dcs = dup(cs);
      uint16_t* o0 = dnew<uint16_t>((size_t)M * H * D); uint16_t* o1 = dnew<uint16_t>((size_t)M * H * D);
      auto setup = [&](uint16_t* x, uint16_t* o, kern::QKNormArgs& qn, kern::AttnArgs& at) {
        qn.q_in = x; qn.ldq_in = NQ; qn.q_hs_in = D; qn.k_in = x + H * D; qn.ldk_in = NQ;
        qn.M = M; qn.Hq = H; qn.Hk = H; qn.D = D; qn.rot = D; qn.qw = dqw; qn.kw = dkw; qn.eps = 1e-5f; qn.cs = dcs;
        qn.q = x; qn.ldq = NQ; qn.k = x + H * D; qn.ldk = NQ;
        at.q = x; at.q_ts = NQ; at.q_hs = D; at.ka = x + H * D; at.va = x + 2 * H * D; at.a_ts = NQ; at.a_hs = D; at.lenA = M;
        at.kb = at.ka; at.vb = at.va; at.b_ts = NQ; at.b_hs = D; at.lenB = 0;
        at.o = o; at.o_ts = H * D; at.o_hs = D; at.Mq = M; at.heads = H; at.heads_per_kv = 1; at.d = D; at.scale = 0.0625f;
      };
      kern::QKNormArgs qa, qb; kern::AttnArgs aa, ab;
      setup(x0, o0, qa, aa); setup(x1, o1, qb, ab);
      kern::qk_norm_rope(qa, 0);
      korat::sched::attention_ring_set_override(-1);
      korat::rt::attention(aa, 0);
      korat::sched::attention_ring_set_override(-2);
      const int ring = korat::rt::attention_ring_ktiled(ab);
      korat::DBuf tiles(kern::attention_ring_scratch(ab));
      CK(hipMemset(tiles.get(), 0xFF, tiles.size()));  // NaN everywhere the producer / V^T copy leave untouched
      qb.k_tiles = tiles.as<uint8_t>(); qb.k_nt = (M + kern::RING256_BK - 1) / kern::RING256_BK;
      kern::qk_norm_rope(qb, 0);
      if (ring >= 0) korat::rt::attention_ktiled(ab, tiles.get(), ring, 0);
      CK(hipDeviceSynchronize());
      std::vector<uint16_t> r0((size_t)M * H * D), r1(r0.size()), xa((size_t)M * NQ), xb(xa.size());
      CK(hipMemcpy(r0.data(), o0, r0.size() * 2, hipMemcpyDeviceToHost));
      CK(hipMemcpy(r1.data(), o1, r1.size() * 2, hipMemcpyDeviceToHost));
      CK(hipMemcpy(xa.data(), x0, xa.size() * 2, hipMemcpyDeviceToHost));
      CK(hipMemcpy(xb.data(), x1, xb.size() * 2, hipMemcpyDeviceToHost));
      size_t d = 0, dq = 0;
      for (size_t i = 0; i < r0.size(); i++) d += r0[i] != r1[i];
      for (int m = 0; m < M; m++)
        for (int i = 0; i < H * D; i++) dq += xa[(size_t)m * NQ + i] != xb[(size_t)m * NQ + i];
      printf("dring256 producer (k_tiles) M=%d H=%d ring %d: q %zu differ, out %zu of %zu differ\n", M, H, ring, dq, d, r0.size());
      bad += (d != 0) + (dq != 0) + (ring < 0);
      for (void* p : std::initializer_list<void*>{x0, x1, dqw, dkw, dcs, o0, o1}) hipFree(p);
    }
    printf("dring256: %d failing\n", bad);
    return bad != 0;
  }
  if (argc > 1 && strcmp(argv[1], "dring256t") == 0) {  // dring256t [rounds]: plain head-dim-256 kernel vs the ring
    const int rounds = argc > 2 ? atoi(argv[2]) : 3;
    struct Sh { const char* name; int M, H; } shs[] = {{"ideo1024", 4352, 18}, {"ideo2048", 16640, 18}, {"ideo512", 1280, 18},
                                                       {"m512", 512, 8}, {"m256", 256, 8}, {"m128", 128, 8}, {"m64", 64, 8},
                                                       {"m32", 32, 8}};
    std::normal_distribution<float> nd(0.f, 1.f);
    for (const Sh& s : shs) {
      const int H = s.H, D = 256, M = s.M, NQ = 3 * H * D;
      std::vector<uint16_t> hx((size_t)M * NQ);
      for (auto& v : hx) v = f2bf(nd(rng) * 3);
      auto x = dup(hx);
      uint16_t* o = dnew<uint16_t>((size_t)M * H * D);
      kern::AttnArgs a;
      a.q = x; a.q_ts = NQ; a.q_hs = D; a.ka = x + H * D; a.va = x + 2 * H * D; a.a_ts = NQ; a.a_hs = D; a.lenA = M;
      a.kb = a.ka; a.vb = a.va; a.b_ts = NQ; a.b_hs = D; a.lenB = 0;
      a.o = o; a.o_ts = H * D; a.o_hs = D; a.Mq = M; a.heads = H; a.heads_per_kv = 1; a.d = D; a.scale = 0.0625f;
      const double fl = 4.0 * M * M * H * D;
      const int nv = kern::attention_ring_variants(false, 256);
      std::vector<double> best(nv + 1, 1e30);
      for (int r = 0; r < rounds; r++)
        for (int v = -1; v < nv; v++) {
          korat::sched::attention_ring_set_override(v);
          const auto t0 = std::chrono::steady_clock::now();
          const double ms = timeit([&] { korat::rt::attention(a, 0); }, v < 0 ? 3 : 10);
          const auto t1 = std::chrono::steady_clock::now();
          printf("@obs win %s_v%d %lld %lld\n", s.name, v, (long long)std::chrono::duration_cast<std::chrono::nanoseconds>(t0.time_since_epoch()).count(),
                 (long long)std::chrono::duration_cast<std::chrono::nanoseconds>(t1.time_since_epoch()).count());
          best[v + 1] = std::min(best[v + 1], ms);
        }
      for (int v = -1; v < nv; v++)
        printf("dring256t %s %s: %7.3f ms %6.1f TFLOPS  %.4fx\n", s.name, v < 0 ? "plain" : ("ring " + std::to_string(v)).c_str(),
               best[v + 1], fl / best[v + 1] / 1e9, best[v + 1] / best[0]);
      korat::DBuf tb(kern::attention_ring_scratch(a));
      kern::attention_ring(a, tb.get(), -1, 0, true);
      for (int v = 0; v < nv; v++) {
        double b = 1e30;
        for (int r = 0; r < rounds; r++) b = std::min(b, timeit([&] { kern::attention_ring(a, tb.get(), v, 0, false); }, 10));
        printf("dring256t %s ring %d kernel only: %7.3f ms %6.1f TFLOPS  %.4fx\n", s.name, v, b, fl / b / 1e9, b / best[0]);
      }
      for (int kv = 0; kv < 2; kv++) {
        double b = 1e30;
        for (int r = 0; r < rounds; r++) b = std::min(b, timeit([&] { kern::attention_ring_tile(a, tb.get(), kv == 0, true, 0); }, 10));
        const double by = (kv == 0 ? 2.0 : 1.0) * 2.0 * kern::attention_ring_scratch(a) / 2;
        printf("dring256t %s tile %s: %7.3f ms  %.4fx  %.0f GB/s\n", s.name, kv == 0 ? "K + V^T" : "V^T", b, b / best[0], by / b / 1e6);
      }
      korat::sched::attention_ring_set_override(-2);
      hipFree(x); hipFree(o);
    }
    return 0;
  }
  if (argc > 1 && strcmp(argv[1], "dringt") == 0) {  // dringt [rounds]: DiT attention, k_attn_vt vs the ring variants
    const int rounds = argc > 2 ? atoi(argv[2]) : 3;
    struct Sh { const char* name; int M, H, G, lenA, lenB; } shs[] = {
        {"qwen", 4096, 32, 1, 4196, 4096}, {"moss", 4173, 24, 1, 4173, 0}, {"krea", 4352, 48, 4, 4352, 0}};
    for (const Sh& s : shs) {
      const int H = s.H, HK = H / s.G, D = 128, M = s.M, lenA = s.lenA, lenB = s.lenB;
      const int padA = (lenA + 63) / 64 * 64, padB = (std::max(lenB, 1) + 63) / 64 * 64;
      std::vector<uint16_t> hq((size_t)M * H * D), hk((size_t)(lenA + lenB) * HK * D);
      for (auto& v : hq) v = f2bf(urand() * 2);
      for (auto& v : hk) v = f2bf(urand() * 2);
      auto q = dup(hq); auto kv = dup(hk);
      uint16_t* vta = dnew<uint16_t>((size_t)HK * D * padA); uint16_t* vtb = dnew<uint16_t>((size_t)HK * D * padB);
      CK(hipMemset(vta, 0, (size_t)HK * D * padA * 2)); CK(hipMemset(vtb, 0, (size_t)HK * D * padB * 2));
      kern::transpose_bf16(kv, lenA, HK * D, HK * D, vta, padA, 0);
      if (lenB) kern::transpose_bf16(kv + (size_t)lenA * HK * D, lenB, HK * D, HK * D, vtb, padB, 0);
      uint16_t* o = dnew<uint16_t>((size_t)M * H * D);
      kern::AttnArgs a;
      a.q = q; a.q_ts = H * D; a.q_hs = D;
      a.ka = kv; a.va = vta; a.a_ts = HK * D; a.a_hs = D; a.lenA = lenA;
      a.kb = kv + (size_t)lenA * HK * D; a.vb = vtb; a.b_ts = HK * D; a.b_hs = D; a.lenB = lenB;
      a.v_trans = true; a.a_vhs = (int64_t)D * padA; a.a_vds = padA; a.b_vhs = (int64_t)D * padB; a.b_vds = padB;
      a.o = o; a.o_ts = H * D; a.o_hs = D; a.Mq = M; a.heads = H; a.heads_per_kv = s.G; a.d = D; a.scale = 0.088f;
      std::vector<int8_t> h8(hk.size()), hq8(hq.size());
      for (auto& v : h8) v = (int8_t)(rng() % 255 - 127);
      for (auto& v : hq8) v = (int8_t)(rng() % 255 - 127);
      std::vector<float> sc((size_t)std::max(M, lenA + lenB) * H, 0.01f);
      auto q8 = dup(hq8); auto k8 = dup(h8); auto ds = dup(sc);
      const double fl = 4.0 * M * (lenA + lenB) * H * D;
      for (int q8on = 0; q8on < 2; q8on++) {
        if (q8on) {
          a.qk8 = true; a.q8 = q8; a.sq = ds; a.kv_heads = HK;
          a.ka8 = k8; a.ska = ds; a.kb8 = k8 + (size_t)lenA * HK * D; a.skb = ds + (size_t)lenA * HK;
        }
        const int cfg = q8on ? 2 : 1, nv = kern::attention_ring_variants(q8on);
        korat::sched::attention_set_override(cfg);
        std::vector<double> best(nv + 1, 1e30);
        for (int r = 0; r < rounds; r++)
          for (int v = -1; v < nv; v++) {
            korat::sched::attention_ring_set_override(v);
            const auto t0 = std::chrono::steady_clock::now();
            const double ms = timeit([&] { korat::rt::attention(a, 0); }, 20);
            const auto t1 = std::chrono::steady_clock::now();
            printf("@obs win %s_q%d_v%d %lld %lld\n", s.name, q8on, v, (long long)std::chrono::duration_cast<std::chrono::nanoseconds>(t0.time_since_epoch()).count(),
                   (long long)std::chrono::duration_cast<std::chrono::nanoseconds>(t1.time_since_epoch()).count());
            best[v + 1] = std::min(best[v + 1], ms);
          }
        for (int v = -1; v < nv; v++)
          printf("dringt %s q8=%d %s: %7.3f ms %6.1f TFLOPS  %.4fx\n", s.name, q8on, v < 0 ? "k_attn_vt" : ("ring " + std::to_string(v)).c_str(),
                 best[v + 1], fl / best[v + 1] / 1e9, best[v + 1] / best[0]);
        {  // the ring kernel alone (tiles made once) and the relayout alone
          korat::DBuf tb(kern::attention_ring_scratch(a));
          kern::attention_ring(a, tb.get(), 0, 0, true);
          for (int v = 0; v < nv; v++) {
            double b = 1e30;
            for (int r = 0; r < rounds; r++) b = std::min(b, timeit([&] { kern::attention_ring(a, tb.get(), v, 0, false); }, 20));
            printf("dringt %s q8=%d ring %d kernel only: %7.3f ms  %.4fx\n", s.name, q8on, v, b, b / best[0]);
          }
          double b = 1e30;
          for (int r = 0; r < rounds; r++) b = std::min(b, timeit([&] { kern::attention_ring(a, tb.get(), -1, 0, true); }, 20));
          const double by = 2.0 * kern::attention_ring_scratch(a);
          printf("dringt %s q8=%d relayout only: %7.3f ms  %.4fx  %.0f GB/s\n", s.name, q8on, b, b / best[0], by / b / 1e6);
        }
      }
      korat::sched::attention_set_override(-1);
      korat::sched::attention_ring_set_override(-2);
      for (void* p : std::initializer_list<void*>{q, kv, vta, vtb, o, q8, k8, ds}) hipFree(p);
    }
    return 0;
  }
  if (argc > 1 && strcmp(argv[1], "postx") == 0) {  // ResidGateF32 + post (EPI 3) vs the GEMM + add_row_vec
    int bad = 0;
    for (int sh = 0; sh < 3; sh++) {
      const int M = sh == 2 ? 100 : 1500, N = sh == 1 ? 1024 : 2560, K = 2560;  // 128x256 tiles, 128x128, fallback
      std::normal_distribution<float> nd(0.f, 1.f);
      std::vector<int8_t> x((size_t)M * K), w((size_t)N * K);
      for (auto& v : x) v = (int8_t)(rng() & 0xff);
      for (auto& v : w) v = (int8_t)(rng() & 0xff);
      std::vector<float> sx(M), sw(N), gate(N), post(N), base((size_t)M * N);
      for (auto& v : sx) v = 0.001f + 0.01f * fabsf(urand());
      for (auto& v : sw) v = 0.001f + 0.01f * fabsf(urand());
      for (auto& v : gate) v = urand();
      for (auto& v : post) v = urand();
      for (auto& v : base) v = nd(rng);
      auto dx = dup(x); auto dw = dup(w); auto dsx = dup(sx); auto dsw = dup(sw); auto dg = dup(gate); auto dp = dup(post);
      float* o1 = dup(base); float* o2 = dup(base);
      kern::GemmA a{dx, K, kern::DT::I8, dsx, dw, K, kern::DT::I8, dsw, M, N, K};
      kern::GemmOut o;
      o.out = o1; o.ldo = N; o.mode = kern::OutMode::ResidGateF32; o.gate = dg;
      korat::rt::gemm(a, o, 0);
      kern::add_row_vec(o1, N, M, N, dp, 0);
      o.out = o2; o.post = dp;
      korat::rt::gemm(a, o, 0);
      CK(hipDeviceSynchronize());
      auto A = down(o1, base.size()), B = down(o2, base.size());
      size_t d = 0;
      for (size_t i = 0; i < A.size(); i++) d += A[i] != B[i];
      printf("postx M=%d N=%d: %zu of %zu differ\n", M, N, d, A.size());
      bad += d != 0;
    }
    return bad ? 1 : 0;
  }
  if (argc > 1 && strcmp(argv[1], "gatex") == 0) {  // attention with the output gate vs attention + sigmoid_gate
    const int M = 333, H = 8, HK = 2, D = 128, mpad = (M + 63) / 64 * 64, NQ = 3 * H * D;
    std::normal_distribution<float> nd(0.f, 1.f);
    std::vector<uint16_t> q((size_t)M * H * D), k((size_t)M * HK * D), vt((size_t)HK * D * mpad, 0), g((size_t)M * NQ);
    for (auto& v : q) v = f2bf(nd(rng));
    for (auto& v : k) v = f2bf(nd(rng));
    for (int h = 0; h < HK; h++) for (int d = 0; d < D; d++) for (int j = 0; j < M; j++) vt[((size_t)h * D + d) * mpad + j] = f2bf(nd(rng));
    for (auto& v : g) v = f2bf(nd(rng) * 3.f);
    auto dq = dup(q); auto dk = dup(k); auto dv = dup(vt); auto dg = dup(g);
    uint16_t* o1 = dnew<uint16_t>((size_t)M * H * D); uint16_t* o2 = dnew<uint16_t>((size_t)M * H * D);
    int bad = 0;
    for (int q8 = 0; q8 < 1; q8++) {
      kern::AttnArgs at{};
      at.q = dq; at.q_ts = H * D; at.q_hs = D; at.v_trans = true;
      at.ka = dk; at.va = dv; at.a_ts = HK * D; at.a_hs = D; at.lenA = M; at.a_vhs = (int64_t)D * mpad; at.a_vds = mpad;
      at.kb = dk; at.vb = dv; at.b_ts = HK * D; at.b_hs = D; at.lenB = 0; at.b_vhs = at.a_vhs; at.b_vds = at.a_vds;
      at.o = o1; at.o_ts = H * D; at.o_hs = D; at.Mq = M; at.heads = H; at.heads_per_kv = H / HK; at.d = D;
      at.scale = 1.f / sqrtf((float)D);
      korat::rt::attention(at, 0);
      kern::sigmoid_gate(o1, H * D, dg + 2 * H * D, NQ, D, M, H, D, 0);
      at.o = o2; at.gate = dg + 2 * H * D; at.g_ts = NQ; at.g_hs = D;
      korat::rt::attention(at, 0);
      CK(hipDeviceSynchronize());
      auto A = down(o1, (size_t)M * H * D), B = down(o2, (size_t)M * H * D);
      size_t dd = 0;
      for (size_t i = 0; i < A.size(); i++) dd += A[i] != B[i];
      printf("gatex: %zu of %zu differ\n", dd, A.size());
      bad += dd != 0;
    }
    return bad ? 1 : 0;
  }
  if (argc > 1 && strcmp(argv[1], "ksrx") == 0) {  // ImageSR tile kernels vs the host loops they replace (bit-exact)
    const int lq = 256, tile = 1024, Wp = 300, zc = 16, Cp = 32, lat = 128;
    std::uniform_real_distribution<float> u01(0.f, 1.f);
    std::vector<float> img((size_t)300 * Wp * 3);
    for (auto& v : img) v = (float)(int)(u01(rng) * 255.f) / 255.f;
    // bicubic taps (as engine_ksr bicubic_taps) and the host bicubic + clamp
    const float A = -0.75f;
    auto cc1 = [&](float x) { return ((A + 2.f) * x - (A + 3.f)) * x * x + 1.f; };
    auto cc2 = [&](float x) { return ((A * x - 5.f * A) * x + 8.f * A) * x - 4.f * A; };
    std::vector<int> ti(tile * 4);
    std::vector<float> tw(tile * 4);
    const float sc = (float)lq / (float)tile;
    for (int x = 0; x < tile; x++) {
      const float s0 = sc * ((float)x + 0.5f) - 0.5f, f = floorf(s0), t = s0 - f;
      tw[x * 4] = cc2(t + 1.f); tw[x * 4 + 1] = cc1(t); tw[x * 4 + 2] = cc1(1.f - t); tw[x * 4 + 3] = cc2(2.f - t);
      for (int k = 0; k < 4; k++) ti[x * 4 + k] = std::min(lq - 1, std::max(0, (int)f - 1 + k));
    }
    const int top = 17, left = 23;
    std::vector<uint16_t> ref((size_t)tile * tile * Cp, 0);
    for (int y = 0; y < tile; y++)
      for (int x = 0; x < tile; x++)
        for (int c = 0; c < 3; c++) {
          float r[4];
          for (int i = 0; i < 4; i++) {
            const float* row = &img[((size_t)(top + ti[y * 4 + i]) * Wp + left) * 3];
            r[i] = row[ti[x * 4] * 3 + c] * tw[x * 4] + row[ti[x * 4 + 1] * 3 + c] * tw[x * 4 + 1] +
                   row[ti[x * 4 + 2] * 3 + c] * tw[x * 4 + 2] + row[ti[x * 4 + 3] * 3 + c] * tw[x * 4 + 3];
          }
          float v = r[0] * tw[y * 4] + r[1] * tw[y * 4 + 1] + r[2] * tw[y * 4 + 2] + r[3] * tw[y * 4 + 3];
          v = std::min(1.f, std::max(0.f, v)) * 2.f - 1.f;
          ref[((size_t)y * tile + x) * Cp + c] = f2bf(v);
        }
    auto dimg = dup(img); auto dti = dup(ti); auto dtw = dup(tw);
    uint16_t* dout = dnew<uint16_t>(ref.size());
    kern::ksr_prep(dimg, Wp, top, left, tile, dti, dtw, dti, dtw, dout, 0);
    CK(hipDeviceSynchronize());
    auto got = down(dout, ref.size());
    size_t d1 = 0;
    for (size_t i = 0; i < ref.size(); i++) d1 += got[i] != ref[i];
    printf("ksrx prep: %zu of %zu differ\n", d1, ref.size());
    // x0 update
    std::normal_distribution<float> nd(0.f, 1.f);
    std::vector<float> z((size_t)lat * lat * zc), v(z.size());
    for (auto& x : z) x = nd(rng) * 0.4f;
    for (auto& x : v) x = nd(rng);
    const float t = 0.244f, sf = 0.3611f;
    std::vector<uint16_t> r2((size_t)lat * lat * Cp, 0);
    for (size_t p = 0; p < (size_t)lat * lat; p++)
      for (int c = 0; c < zc; c++) r2[p * Cp + c] = f2bf((z[p * zc + c] - t * v[p * zc + c]) / sf);
    auto dz = dup(z); auto dv = dup(v);
    uint16_t* dx0 = dnew<uint16_t>(r2.size());
    kern::ksr_x0(dz, dv, (int64_t)lat * lat, zc, t, sf, Cp, dx0, 0);
    CK(hipDeviceSynchronize());
    auto g2 = down(dx0, r2.size());
    size_t d2 = 0;
    for (size_t i = 0; i < r2.size(); i++) d2 += g2[i] != r2[i];
    printf("ksrx x0: %zu of %zu differ\n", d2, r2.size());
    // blend + final
    const int OW = 1300, OH = 1100;
    std::vector<uint16_t> o((size_t)tile * tile * 16);
    for (auto& x : o) x = f2bf(nd(rng) * 0.7f);
    std::vector<float> hy(tile), hx(tile);
    for (int i = 0; i < tile; i++) hy[i] = (float)(0.5 - 0.5 * cos(2.0 * M_PI * i / tile));
    for (int i = 0; i < tile; i++) hx[i] = i < tile / 2 ? 1.f : hy[i];
    std::vector<float> acc((size_t)OH * OW * 3, 0.f), ws((size_t)OH * OW, 0.f);
    auto dacc = dup(acc); auto dws = dup(ws); auto dO = dup(o); auto dhy = dup(hy); auto dhx = dup(hx);
    for (int rep = 0; rep < 2; rep++) {
      const int oy = rep * 50, ox = rep * 200;
      for (int y = 0; y < tile; y++)
        for (int x = 0; x < tile; x++) {
          const float w = hy[y] * hx[x];
          const size_t d = (size_t)(oy + y) * OW + ox + x;
          for (int k = 0; k < 3; k++) {
            const float sv = fminf(1.f, fmaxf(-1.f, bf2f(o[((size_t)y * tile + x) * 16 + k])));
            acc[d * 3 + k] += (sv + 1.f) * 0.5f * w;
          }
          ws[d] += w;
        }
      kern::ksr_blend(dO, 16, tile, dhy, dhx, oy, ox, OW, dacc, dws, 0);
    }
    const int FW = 1250, FH = 1050;
    std::vector<uint8_t> r3((size_t)FW * FH * 4);
    for (int y = 0; y < FH; y++)
      for (int x = 0; x < FW; x++) {
        const size_t s0 = (size_t)y * OW + x;
        const float w = std::max(ws[s0], 1e-6f);
        for (int k = 0; k < 3; k++) r3[((size_t)y * FW + x) * 4 + k] = (uint8_t)std::min(255.f, std::max(0.f, acc[s0 * 3 + k] / w * 255.f));
        r3[((size_t)y * FW + x) * 4 + 3] = 255;
      }
    uint8_t* dfin = dnew<uint8_t>(r3.size());
    kern::ksr_final(dacc, dws, OW, FW, FH, dfin, 0);
    CK(hipDeviceSynchronize());
    auto gacc = down(dacc, acc.size());
    auto g3 = down(dfin, r3.size());
    size_t d3 = 0, d4 = 0;
    for (size_t i = 0; i < acc.size(); i++) d3 += gacc[i] != acc[i];
    for (size_t i = 0; i < r3.size(); i++) d4 += g3[i] != r3[i];
    printf("ksrx blend: %zu of %zu differ; final: %zu of %zu differ\n", d3, acc.size(), d4, r3.size());
    return (d1 || d2 || d3 || d4) ? 1 : 0;
  }
  if (argc > 1 && strcmp(argv[1], "vfa") == 0) {
    // vfa [D] [P] [time]: VAE flash attention vs the GEMM + softmax path, both against an fp32 reference on 256 rows
    const int D = argc > 2 ? atoi(argv[2]) : 384, P = argc > 3 ? atoi(argv[3]) : 16384;
    const bool tm = argc > 4;
    const float scale = 1.f / sqrtf((float)D);
    const int Pv = (P + 63) / 64 * 64;
    std::vector<uint16_t> qkv((size_t)P * 3 * D);
    {
      std::normal_distribution<float> nd(0.f, 1.f);
      std::vector<float> dir(D);   // a shared direction so some keys dominate (peaked rows, like a real mid block)
      for (auto& v : dir) v = nd(rng);
      for (int i = 0; i < P; i++) {
        const float a = 0.6f * nd(rng);
        for (int d = 0; d < 3 * D; d++) qkv[(size_t)i * 3 * D + d] = f2bf(1.3f * nd(rng) + (d < 2 * D ? a * dir[d % D] : 0.f));
      }
    }
    bf16_t* dq = (bf16_t*)dup(qkv);
    bf16_t* dvt = dnew<bf16_t>((size_t)D * Pv);
    CK(hipMemset(dvt, 0, (size_t)D * Pv * 2));
    kern::transpose_bf16(dq + 2 * D, P, D, 3 * D, dvt, Pv, 0);
    // the flash path's V^T as models/vae.cpp makes it: rows padded to 8 keys only (the last key tile reads the next
    // row's keys, masked, and zeros past the buffer)
    const int P8 = (P + 7) / 8 * 8;
    bf16_t* dvt8 = dnew<bf16_t>((size_t)D * P8);
    CK(hipMemset(dvt8, 0, (size_t)D * P8 * 2));
    kern::transpose_bf16(dq + 2 * D, P, D, 3 * D, dvt8, P8, 0);
    bf16_t* dof = dnew<bf16_t>((size_t)P * D);
    bf16_t* dog = dnew<bf16_t>((size_t)P * D);
    auto flash = [&] { korat::rt::vae_flash_attn(dq, dq + D, 3 * D, dvt8, P8, P, D, scale, dof, D, 0); };
    const int chunk = std::max(64, std::min(P, (int)((256ull << 20) / ((size_t)P * 6)) / 64 * 64));
    float* ds = dnew<float>((size_t)chunk * P);
    bf16_t* dpm = dnew<bf16_t>((size_t)chunk * P);
    auto gpath = [&] {   // models/vae.cpp attn_fwd
      for (int r0 = 0; r0 < P; r0 += chunk) {
        const int n = std::min(chunk, P - r0);
        kern::GemmOut so;
        so.out = ds; so.ldo = P; so.mode = kern::OutMode::StoreF32;
        korat::rt::gemm_bf16(dq + (size_t)r0 * 3 * D, 3 * D, dq + D, 3 * D, n, P, D, so, 0);
        kern::softmax_rows(ds, n, P, P, scale, dpm, P, 0);
        kern::GemmOut ao;
        ao.out = dog + (size_t)r0 * D; ao.ldo = D; ao.mode = kern::OutMode::StoreBF16;
        korat::rt::gemm_bf16(dpm, P, dvt, Pv, n, D, P, ao, 0);
      }
    };
    flash();
    gpath();
    const int NQ = 256;
    std::vector<int> qs(NQ);
    for (int i = 0; i < NQ; i++) qs[i] = (int)((int64_t)i * (P - 1) / (NQ - 1));
    int* dqs = dup(qs);
    float* dsc = dnew<float>((size_t)NQ * P);
    float* dref = dnew<float>((size_t)NQ * D);
    hipLaunchKernelGGL(k_vfa_ref, dim3(NQ), dim3(256), 0, 0, dq, P, D, scale, dqs, dsc, dref);
    CK(hipDeviceSynchronize());
    auto ref = down(dref, (size_t)NQ * D);
    auto of = down((uint16_t*)dof, (size_t)P * D), og = down((uint16_t*)dog, (size_t)P * D);
    double ef = 0, eg = 0, er = 0, mf = 0, mg = 0, mr = 0, efg = 0;
    for (int i = 0; i < NQ; i++)
      for (int d = 0; d < D; d++) {
        const double r = ref[(size_t)i * D + d], f = bf2f(of[(size_t)qs[i] * D + d]), g = bf2f(og[(size_t)qs[i] * D + d]);
        ef += (f - r) * (f - r); eg += (g - r) * (g - r); er += r * r;
        mf = std::max(mf, fabs(f - r)); mg = std::max(mg, fabs(g - r)); mr = std::max(mr, fabs(r));
        efg += (f - g) * (f - g);
      }
    size_t nan = 0;
    for (auto v : of) nan += (v & 0x7f80) == 0x7f80;
    printf("vfa D=%d P=%d: rms err vs fp32  flash %.3e  gemm path %.3e  (flash-gemm %.3e; max abs %.3e / %.3e of %.3e)%s\n",
           D, P, sqrt(ef / er), sqrt(eg / er), sqrt(efg / er), mf, mg, mr, nan ? "  NON-FINITE" : "");
    const bool bad = nan || sqrt(ef / er) > 2 * sqrt(eg / er) + 1e-3;
    if (tm) {
      const double tf = timeit(flash, 10), tg = timeit(gpath, 5);
      const double fl = 4.0 * P * (double)P * D;
      printf("vfa D=%d P=%d: flash %.3f ms (%.0f TFLOPS)  gemm path %.3f ms (%.0f TFLOPS)\n", D, P, tf, fl / tf / 1e9, tg,
             fl / tg / 1e9);
    }
    if (const char* e = getenv("VFA_SECS")) {  // sustained: each path back to back for N s, "@obs win" marked
      const double secs = atof(e);
      for (int w = 0; w < 2; w++) {
        auto t0 = std::chrono::steady_clock::now();
        auto el = [&] { return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count(); };
        int64_t n = 0;
        while (el() < secs) {
          for (int i = 0; i < 8; i++) w ? gpath() : flash();
          HIP_CHECK(hipDeviceSynchronize());
          n += 8;
        }
        const double t = el();
        printf("@obs win vfa%d_%s %lld %lld\n", D, w ? "gemm" : "flash",
               (long long)std::chrono::duration_cast<std::chrono::nanoseconds>(t0.time_since_epoch()).count(),
               (long long)std::chrono::duration_cast<std::chrono::nanoseconds>(
                   std::chrono::steady_clock::now().time_since_epoch()).count());
        printf("vfa D=%d P=%d sustained %s: %.3f ms per call (%" PRId64 " calls)\n", D, P, w ? "gemm path" : "flash",
               t * 1e3 / n, n);
      }
    }
    return bad ? 1 : 0;
  }
  if (argc > 2 && strcmp(argv[1], "smx") == 0) {
    // smx <out.bin>: softmax_rows / softmax_bias_rows over edge shapes, outputs written for a byte compare of two runs
    // (KORAT_SOFTMAX_3PASS=1 selects the three-read kernels), then the VAE-size timing
    FILE* f = fopen(argv[2], "wb");
    const int Ns[] = {1, 7, 255, 256, 257, 1000, 4095, 4096, 4097, 9999, 16383, 16384};
    for (int N : Ns)
      for (int bias = 0; bias < 2; bias++) {
        const int M = 37;
        const int64_t ld = N + 5;
        std::vector<float> X((size_t)M * ld), B(N);
        for (auto& v : X) v = 40.f * urand() * urand() * urand();   // heavy-tailed scores
        for (auto& v : B) v = rng() % 7 == 0 ? -INFINITY : 2.f * urand();
        float* dX = dup(X); float* dB = dup(B);
        uint16_t* dY = dnew<uint16_t>((size_t)M * N);
        CK(hipMemset(dY, 0xff, (size_t)M * N * 2));
        if (bias) kern::softmax_bias_rows(dX, M, N, ld, 0.051f, N % 2 ? nullptr : dB, (bf16_t*)dY, N, 0);
        else kern::softmax_rows(dX, M, N, ld, 0.051f, (bf16_t*)dY, N, 0);
        CK(hipDeviceSynchronize());
        auto Y = down(dY, (size_t)M * N);
        fwrite(Y.data(), 2, Y.size(), f);
        CK(hipFree(dX)); CK(hipFree(dB)); CK(hipFree(dY));
      }
    fclose(f);
    const int M = 2688, N = 16384;
    float* dX = dnew<float>((size_t)M * N);
    uint16_t* dY = dnew<uint16_t>((size_t)M * N);
    {
      std::vector<float> X((size_t)M * N);
      for (auto& v : X) v = 40.f * urand();
      CK(hipMemcpy(dX, X.data(), X.size() * 4, hipMemcpyHostToDevice));
    }
    const double t0 = timeit([&] { kern::softmax_rows(dX, M, N, N, 0.051f, (bf16_t*)dY, N, 0); }, 20);
    const double t1 = timeit([&] { kern::softmax_bias_rows(dX, M, N, N, 0.051f, nullptr, (bf16_t*)dY, N, 0); }, 20);
    printf("smx %dx%d: softmax_rows %.3f ms (%.0f GB/s), softmax_bias_rows %.3f ms\n", M, N, t0,
           (double)M * N * 6 / t0 / 1e6, t1);
    return 0;
  }
  if (argc > 1 && strcmp(argv[1], "convx") == 0) {  // convx [time]: implicit-GEMM conv vs the direct kernel
    const bool tm = argc > 2;
    int bad = 0;
    // small shapes: tails in M and N, every padding / stride / upsampling mode, residual
    bad += convx_case(19, 23, 32, 96, 3, 1, 1, 0, false, false);
    bad += convx_case(16, 20, 96, 96, 3, 2, 0, 0, false, false);
    bad += convx_case(9, 11, 64, 144, 3, 1, 1, 1, true, false);
    bad += convx_case(12, 12, 288, 576, 1, 1, 0, 0, true, false);
    bad += convx_case(13, 17, 128, 16, 3, 1, 1, 0, false, false);
    bad += convx_case(13, 17, 512, 32, 3, 1, 1, 0, false, false);
    bad += convx_case(21, 15, 96, 288, 3, 1, 1, 1, true, false);
    // VAE shapes (FLUX.1 encoder / decoder at 1024^2, Qwen-Image VAE widths)
    bad += convx_case(1024, 1024, 32, 128, 3, 1, 1, 0, false, tm);
    bad += convx_case(1024, 1024, 128, 128, 3, 1, 1, 0, true, tm);
    bad += convx_case(1024, 1024, 128, 128, 3, 2, 0, 0, false, tm);
    bad += convx_case(512, 512, 256, 256, 3, 1, 1, 0, true, tm);
    bad += convx_case(512, 512, 256, 256, 3, 1, 1, 1, false, tm);
    bad += convx_case(256, 256, 512, 512, 3, 1, 1, 0, true, tm);
    bad += convx_case(128, 128, 512, 512, 3, 1, 1, 0, false, tm);
    bad += convx_case(1024, 1024, 128, 16, 3, 1, 1, 0, false, tm);
    bad += convx_case(1024, 1024, 256, 128, 1, 1, 0, 0, false, tm);
    bad += convx_case(512, 512, 192, 192, 3, 1, 1, 0, true, tm);
    bad += convx_case(256, 256, 384, 384, 3, 1, 1, 0, true, tm);
    bad += convx_case(1024, 1024, 96, 96, 3, 1, 1, 0, true, tm);
    printf("convx: %d mismatching cases\n", bad);
    return bad ? 1 : 0;
  }
  if (argc > 1 && strcmp(argv[1], "fp4") == 0) {  // fp4: exactness of the NVF4 / MXF4 GEMM paths
    using kern::DT;
    const DT xs[] = {DT::BF16, DT::F16};
    for (DT wt : {DT::NVF4, DT::MXF4})
      for (DT xt : xs)
        for (bool wide : {false, true}) {
          test_fp4(300, 512, 1024, xt, wt, wide, false);
          test_fp4(4100, 2304, 2304, xt, wt, wide, false);
          test_fp4(77, 640, 4096, xt, wt, wide, true);
        }
    for (bool wide : {false, true}) { test_fp4(300, 512, 1024, DT::FP8, DT::MXF4, wide, false); test_fp4(2000, 2304, 1152, DT::FP8, DT::MXF4, wide, false); }
    printf(fails ? "FAILED: %d\n" : "all fp4 tests passed\n", fails);
    return fails ? 1 : 0;
  }
  if (argc > 1 && strcmp(argv[1], "wxa") == 0) {  // wxa [rounds] [only: moss|h3|te|qwen|ink]
    const int rounds = argc > 2 ? atoi(argv[2]) : 7;
    const char* only = argc > 3 ? argv[3] : "";
    auto want = [&](const char* k) { return !*only || !strcmp(only, k); };
    if (want("moss"))
      bench_wxa("MOSS-Image block, 1024^2", 4173,
                {{"qkv", 9216, 3072, 0}, {"out", 3072, 3072, 0}, {"up_gate situ", 16384, 3072, 2}, {"down", 3072, 8192, 0}}, rounds);
    if (want("qwen"))
      bench_wxa("Qwen-Image block, 1024^2 edit", 8192,
                {{"qkv", 9216, 3072, 0}, {"out", 3072, 3072, 0}, {"gate_up silu", 24576, 3072, 1}, {"down", 3072, 12288, 0}}, rounds);
    if (want("h3"))
      bench_wxa("MiniMax H3 block, 1024^2", 4224,
                {{"qkv", 21504, 5376, 0}, {"out", 5376, 7168, 0}, {"fc1 silu", 28672, 5376, 1}, {"fc2", 5376, 14336, 0}}, rounds);
    if (want("ink")) {  // Inkling-2-Mini (hidden 2304, 24 + 2 x 8 heads of 128, 128 experts of 1152), 4096-token prefill
      bench_wxa("Inkling-2-Mini attention, 4096 tokens", 4096, {{"qkv", 5120, 2304, 0}, {"o", 2304, 3072, 0}}, rounds);
      bench_wxa("Inkling-2-Mini expert, 256 rows", 256, {{"gate_up silu", 2304, 2304, 1}, {"down", 2304, 1152, 0}}, rounds);
    }
    if (want("te"))
      bench_wxa("Qwen3.5-9B text encoder layer, 256 tokens", 256,
                {{"qkv", 12288, 4096, 0}, {"o", 4096, 4096, 0}, {"gate_up silu", 24576, 4096, 1}, {"down", 4096, 12288, 0}}, rounds);
    return 0;
  }
  if (argc > 1 && strcmp(argv[1], "bench2") == 0) {
    using kern::DT;
    const DT combos[][2] = {{DT::BF16, DT::BF16}, {DT::F16, DT::F16}, {DT::BF16, DT::I8}, {DT::BF16, DT::FP8},
                            {DT::BF16, DT::I4}, {DT::F16, DT::I8}, {DT::I8, DT::I8}, {DT::FP8, DT::FP8},
                            {DT::I8, DT::I4}, {DT::FP8, DT::I4}, {DT::I4, DT::I4}};
    for (auto& c : combos) {
      bench_any(4096, 12288, 4096, c[0], c[1], false);
      bench_any(4096, 24576, 4096, c[0], c[1], true);
      bench_any(4096, 4096, 12288, c[0], c[1], false);
    }
    return 0;
  }
  if (argc > 1 && strcmp(argv[1], "dit") == 0) {  // Qwen-Image DiT shapes, M = image tokens
    using kern::DT;
    const int M = argc > 2 ? atoi(argv[2]) : 4096;
    const DT combos[][2] = {{DT::BF16, DT::BF16}, {DT::F16, DT::F16}, {DT::BF16, DT::I8}, {DT::BF16, DT::FP8},
                            {DT::BF16, DT::I4}, {DT::F16, DT::I8}, {DT::F16, DT::FP8}, {DT::F16, DT::I4}, {DT::I8, DT::I8}, {DT::FP8, DT::FP8},
                            {DT::I8, DT::I4}, {DT::FP8, DT::I4}, {DT::I4, DT::I4}};
    const char* tn[] = {"bf16", "f16", "i8", "fp8", "i4"};
    printf("x/w        qkv(12288x4096) out(4096x4096) gate_up(24576x4096) down(4096x12288)  [T(FL)OPS], block ms\n");
    for (auto& c : combos) {
      const double a = bench_any(M, 12288, 4096, c[0], c[1], false, true), b = bench_any(M, 4096, 4096, c[0], c[1], false, true),
                   d = bench_any(M, 24576, 4096, c[0], c[1], true, true), e = bench_any(M, 4096, 12288, c[0], c[1], false, true);
      const double fl = 2.0 * M * 4096;
      const double ms = fl * 12288 / a / 1e9 + fl * 4096 / b / 1e9 + fl * 24576 / d / 1e9 + fl * 12288 / e / 1e9;
      printf("%-4s/%-4s  %8.1f %14.1f %16.1f %16.1f     %.3f\n", tn[(int)c[0]], tn[(int)c[1]], a, b, d, e, ms);
    }
    return 0;
  }
  if (argc > 1 && strcmp(argv[1], "moss") == 0) {  // MOSS-Image DiT shapes, M = 4096 image + 77 text tokens at 1024^2
    using kern::DT;
    const int M = argc > 2 ? atoi(argv[2]) : 4173;
    const DT combos[][2] = {{DT::BF16, DT::BF16}, {DT::F16, DT::F16}, {DT::BF16, DT::I8}, {DT::I8, DT::I8},
                            {DT::FP8, DT::FP8}, {DT::I8, DT::I4}, {DT::I4, DT::I4}};
    const char* tn[] = {"bf16", "f16", "i8", "fp8", "i4"};
    printf("x/w        qkv(9216x3072) out(3072x3072) up_gate situ(16384x3072) silu  down(3072x8192)  [T(FL)OPS], 42 blocks ms\n");
    for (auto& c : combos) {
      const double a = bench_any(M, 9216, 3072, c[0], c[1], false, true), b = bench_any(M, 3072, 3072, c[0], c[1], false, true),
                   d = bench_any(M, 16384, 3072, c[0], c[1], true, true, kern::Glu::Situ),
                   d2 = bench_any(M, 16384, 3072, c[0], c[1], true, true, kern::Glu::Silu),
                   e = bench_any(M, 3072, 8192, c[0], c[1], false, true);
      const double fl = 2.0 * M * 3072;
      const double ms = fl * 9216 / a / 1e9 + fl * 3072 / b / 1e9 + fl * 16384 / d / 1e9 + fl * 8192 / e / 1e9;
      printf("%-4s/%-4s  %8.1f %14.1f %16.1f %12.1f %12.1f     %.1f\n", tn[(int)c[0]], tn[(int)c[1]], a, b, d, d2, e, 42 * ms);
    }
    return 0;
  }
  if (argc > 7 && strcmp(argv[1], "ldpad") == 0) {  // ldpad xt wt M N K: row-stride padding effect
    const kern::DT xt = parse_dt(argv[2]), wt = parse_dt(argv[3]);
    const int M = atoi(argv[4]), N = atoi(argv[5]), K = atoi(argv[6]);
    for (int px : {0, 64, 256})
      for (int pw : {0, 64, 256}) {
        const int lx = K + px, lw = K + pw;
        const size_t xb = size_t(M) * lx * bits_of(xt) / 8, wb = size_t(N) * lw * bits_of(wt) / 8;
        std::vector<uint8_t> hx(xb), hw(wb);
        for (auto& v : hx) v = rng() & 0x77;
        for (auto& v : hw) v = rng() & 0x77;
        auto dX = dup(hx); auto dW = dup(hw);
        std::vector<float> ones(std::max(M, N), 1.f);
        auto ds = dup(ones);
        uint16_t* out = dnew<uint16_t>(size_t(M) * N);
        kern::GemmA a{dX, lx, xt, ds, dW, lw, wt, ds, M, N, K};
        kern::GemmOut o; o.out = out; o.ldo = N;
        double ms = timeit([&] { korat::rt::gemm(a, o, 0); }, 20);
        printf("padx %3d padw %3d : %6.1f\n", px, pw, 2.0 * M * N * K / ms / 1e9);
        hipFree(dX); hipFree(dW); hipFree(ds); hipFree(out);
      }
    return 0;
  }
  if (argc > 1 && strcmp(argv[1], "mattn") == 0) {  // MOSS-Image joint attention: M queries = keys, 24 heads of 128
    const int M = argc > 2 ? atoi(argv[2]) : 4173, H = 24, D = 128;
    const int pad = (M + 63) / 64 * 64;
    std::vector<uint16_t> hq(size_t(M) * H * D), hk(size_t(M) * H * D);
    for (auto& v : hq) v = f2bf(urand() * 2);
    for (auto& v : hk) v = f2bf(urand() * 2);
    auto q = dup(hq); auto kv = dup(hk);
    uint16_t* vt = dnew<uint16_t>(size_t(H) * D * pad);
    CK(hipMemset(vt, 0, size_t(H) * D * pad * 2));
    kern::transpose_bf16(kv, M, H * D, H * D, vt, pad, 0);
    uint16_t* o = dnew<uint16_t>(size_t(M) * H * D);
    kern::AttnArgs a;
    a.q = q; a.q_ts = H * D; a.q_hs = D;
    a.ka = kv; a.va = vt; a.a_ts = H * D; a.a_hs = D; a.lenA = M;
    a.kb = kv; a.vb = vt; a.b_ts = H * D; a.b_hs = D; a.lenB = 0;
    a.v_trans = true; a.a_vhs = (int64_t)D * pad; a.a_vds = pad; a.b_vhs = a.a_vhs; a.b_vds = pad;
    a.o = o; a.o_ts = H * D; a.o_hs = D; a.Mq = M; a.heads = H; a.heads_per_kv = 1; a.d = D; a.scale = 0.088f;
    const double fl = 4.0 * M * M * H * D;
    const int cfgs[] = {-1, 0, 1, 2, 3, 5};
    for (int c : cfgs) {
      korat::sched::attention_set_override(c);
      double ms = timeit([&] { korat::rt::attention(a, 0); }, 10);
      printf("attnVT cfg %2d : %7.3f ms %6.1f TFLOPS  (x42 = %.1f ms)\n", c, ms, fl / ms / 1e9, 42 * ms);
    }
    {  // int8 Q / K
      std::vector<int8_t> h8(hk.size());
      for (auto& v : h8) v = (int8_t)(rng() % 255 - 127);
      std::vector<float> sc(size_t(M) * H, 0.01f);
      auto q8 = dup(h8); auto k8 = dup(h8); auto ds = dup(sc);
      a.qk8 = true; a.q8 = q8; a.sq = ds; a.kv_heads = H;
      a.ka8 = k8; a.ska = ds; a.kb8 = k8; a.skb = ds;
      for (int c : cfgs) {
        korat::sched::attention_set_override(c);
        double ms = timeit([&] { korat::rt::attention(a, 0); }, 10);
        printf("attnQ8 cfg %2d : %7.3f ms %6.1f TFLOPS  (x42 = %.1f ms)\n", c, ms, fl / ms / 1e9, 42 * ms);
      }
    }
    korat::sched::attention_set_override(-1);
    return 0;
  }
  if (argc > 1 && strcmp(argv[1], "attn") == 0) {  // DiT step attention: 4096 queries, prefix 4196 + 4096 keys
    const int Mq = 4096, lenA = argc > 2 ? atoi(argv[2]) : 4196, lenB = 4096, H = 32, D = 128;
    std::vector<uint16_t> hq(size_t(Mq) * H * D), hk(size_t(lenA + lenB) * H * D);
    for (auto& v : hq) v = f2bf(urand() * 2);
    for (auto& v : hk) v = f2bf(urand() * 2);
    auto q = dup(hq); auto kv = dup(hk);
    const int padA = (lenA + 63) / 64 * 64, padB = (lenB + 63) / 64 * 64;
    uint16_t* vta = dnew<uint16_t>(size_t(H) * D * padA); uint16_t* vtb = dnew<uint16_t>(size_t(H) * D * padB);
    CK(hipMemset(vta, 0, size_t(H) * D * padA * 2)); CK(hipMemset(vtb, 0, size_t(H) * D * padB * 2));
    kern::transpose_bf16(kv, lenA, H * D, H * D, vta, padA, 0);
    kern::transpose_bf16(kv + size_t(lenA) * H * D, lenB, H * D, H * D, vtb, padB, 0);
    uint16_t* o = dnew<uint16_t>(size_t(Mq) * H * D);
    kern::AttnArgs a;
    a.q = q; a.q_ts = H * D; a.q_hs = D;
    a.ka = kv; a.va = kv; a.a_ts = H * D; a.a_hs = D; a.lenA = lenA;
    a.kb = kv + size_t(lenA) * H * D; a.vb = a.kb; a.b_ts = H * D; a.b_hs = D; a.lenB = lenB;
    a.o = o; a.o_ts = H * D; a.o_hs = D; a.Mq = Mq; a.heads = H; a.heads_per_kv = 1; a.d = D; a.scale = 0.088f;
    const double fl = 4.0 * Mq * (lenA + lenB) * H * D;
    for (int c = 0; c < 4; c++) {
      korat::sched::attention_set_override(c);
      double ms = timeit([&] { korat::rt::attention(a, 0); }, 10);
      printf("attn   cfg %d : %7.3f ms %6.1f TFLOPS\n", c, ms, fl / ms / 1e9);
    }
    a.va = vta; a.vb = vtb; a.v_trans = true;
    a.a_vhs = (int64_t)D * padA; a.a_vds = padA; a.b_vhs = (int64_t)D * padB; a.b_vds = padB;
    for (int c : {0, 1}) {
      korat::sched::attention_set_override(c);
      double ms = timeit([&] { korat::rt::attention(a, 0); }, 10);
      printf("attnVT cfg %d : %7.3f ms %6.1f TFLOPS\n", c, ms, fl / ms / 1e9);
    }
    {  // int8 Q / K
      std::vector<int8_t> h8(hk.size());
      for (auto& v : h8) v = (int8_t)(rng() % 255 - 127);
      std::vector<float> sc(size_t(Mq + lenA + lenB) * H, 0.01f);
      auto q8 = dup(h8); auto k8 = dup(h8); auto ds = dup(sc);
      a.qk8 = true; a.q8 = q8; a.sq = ds; a.kv_heads = H;
      a.ka8 = k8; a.ska = ds; a.kb8 = k8 + size_t(lenA) * H * D; a.skb = ds + size_t(lenA) * H;
      for (int c : {0, 1, 2, 3, 5}) {
        korat::sched::attention_set_override(c);
        double ms = timeit([&] { korat::rt::attention(a, 0); }, 10);
        printf("attnQ8 cfg %d : %7.3f ms %6.1f TFLOPS\n", c, ms, fl / ms / 1e9);
      }
    }
    korat::sched::attention_set_override(-1);
    return 0;
  }
  if (argc > 2 && strcmp(argv[1], "tilex") == 0) {
    // tilex xt/wt[,xt/wt...] [rounds]: the GEMM tile configs 128 x 128 (0), 128 x 256 (1), 256 x 128 (2) across M on
    // LLM-prefill and DiT shapes, realistic data, interleaved rounds (median), raster group 8, next to the plan's choice
    // (sched::gemm_tile): where the gemm_big crossover lies on this GPU; under KORAT_EMU_GPU, on other RDNA4 WGP counts.
    // Run it at pinned clocks (kforge obs --perf pin): the target is cycles.
    using kern::DT;
    const int rounds = argc > 3 ? atoi(argv[3]) : 5;
    std::vector<std::pair<DT, DT>> combos;
    for (const char* c = argv[2]; *c;) {
      const char* e = strchr(c, ',');
      const std::string t(c, e ? (size_t)(e - c) : strlen(c));
      const size_t sl = t.find('/');
      combos.push_back({parse_dt(t.substr(0, sl).c_str()), parse_dt(t.substr(sl + 1).c_str())});
      c = e ? e + 1 : c + strlen(c);
    }
    const int NK[][2] = {{4096, 4096}, {12288, 4096}, {4096, 12288}, {3072, 3072}};
    const int Ms[] = {256, 384, 512, 640, 768, 896, 1024, 1280, 1536, 2048};
    const char* tn[] = {"bf16", "f16", "i8", "fp8", "i4"};
    printf("%-9s %6s %6s %5s  %8s %8s %8s  best plan\n", "x/w", "N", "K", "M", "cfg0 ms", "cfg1 ms", "cfg2 ms");
    for (auto [xt, wt] : combos)
      for (auto& nk : NK) {
        const int N = nk[0], K = nk[1], Mmax = 2048;
        std::vector<uint8_t> hx(size_t(Mmax) * K * bits_of(xt) / 8), hw(size_t(N) * K * bits_of(wt) / 8);
        fill_dt(hx, xt);
        fill_dt(hw, wt);
        auto dX = dup(hx); auto dW = dup(hw);
        std::vector<float> ones(std::max(Mmax, N), 1.f);
        auto ds = dup(ones);
        uint16_t* out = dnew<uint16_t>(size_t(Mmax) * N);
        for (int M : Ms) {
          kern::GemmA a{dX, K, xt, ds, dW, K, wt, ds, M, N, K};
          kern::GemmOut o; o.out = out; o.ldo = N;
          std::vector<double> t[3];
          for (int r = 0; r < rounds; r++)
            for (int c = 0; c < 3; c++) {
              korat::sched::gemm_set_override(c, 8);
              t[c].push_back(timeit([&] { korat::rt::gemm(a, o, 0); }, 10));
            }
          korat::sched::gemm_set_override(-1, -1);
          double med[3];
          int best = 0;
          for (int c = 0; c < 3; c++) {
            std::sort(t[c].begin(), t[c].end());
            med[c] = t[c][t[c].size() / 2];
            if (med[c] < med[best]) best = c;
          }
          printf("%4s/%-4s %6d %6d %5d  %8.4f %8.4f %8.4f  %d    %d\n", tn[(int)xt], tn[(int)wt], N, K, M, med[0], med[1],
                 med[2], best, korat::sched::gemm_tile(a, o).cfg);
          fflush(stdout);
        }
        hipFree(dX); hipFree(dW); hipFree(ds); hipFree(out);
      }
    return 0;
  }
  if (argc > 7 && strcmp(argv[1], "tune") == 0) {  // tune xt wt M N K swiglu
    const kern::DT xt = parse_dt(argv[2]), wt = parse_dt(argv[3]);
    const int M = atoi(argv[4]), N = atoi(argv[5]), K = atoi(argv[6]);
    const bool sw = atoi(argv[7]);
    for (int cfg : {0, 1, 2, 3})
      for (int g : {2, 4, 8, 16, 32}) {
        korat::sched::gemm_set_override(cfg, g);
        printf("cfg=%d group=%2d : %6.1f\n", cfg, g, bench_any(M, N, K, xt, wt, sw, true));
      }
    korat::sched::gemm_set_override(-1, -1);
    return 0;
  }
  if (argc > 1 && strcmp(argv[1], "sweep") == 0) {
    sweep_gemm(4096, 4096, 4096);
    sweep_gemm(4096, 24576, 4096);
    sweep_gemm(4096, 4096, 12288);
    return 0;
  }
  bool bench = argc > 1 && strcmp(argv[1], "bench") == 0;
  if (!bench || argc > 2) {
    test_gemm_i8(77, 136, 256, kern::OutMode::StoreF32);
    test_gemm_i8(300, 1024, 512, kern::OutMode::StoreBF16);
    test_gemm_i8(5, 256, 4096, kern::OutMode::ResidGateF32);
    test_gemm_i8(1, 64, 128, kern::OutMode::StoreF32);
    // 128x256 tiles with partial M / N tiles and a K tail, every staged write-back path
    test_gemm_i8(1100, 2312, 336, kern::OutMode::StoreBF16);
    test_gemm_i8(1100, 2312, 336, kern::OutMode::StoreF32);
    test_gemm_i8(1100, 2312, 336, kern::OutMode::ResidGateF32);
    test_situ();
    {
      using kern::DT;
      test_qkv_fused(333, 2, 256, DT::BF16, DT::BF16, false);
      test_qkv_fused(130, 4, 512, DT::BF16, DT::I8, false);
      test_qkv_fused(300, 2, 256, DT::I8, DT::I8, false);
      test_qkv_fused(300, 2, 256, DT::I8, DT::I8, true);
      test_qkv_fused(77, 2, 256, DT::I4, DT::I4, true);
      test_qkv_fused(200, 6, 384, DT::FP8, DT::FP8, false);
      test_qkv_fused(129, 2, 256, DT::F16, DT::F16, false);
      test_gemm_tail(300, 384, 256, DT::BF16, DT::BF16, false, 64);
      test_gemm_tail(2000, 2048, 256, DT::I8, DT::I8, false, 40);
      test_gemm_tail(77, 256, 512, DT::I4, DT::I4, false, 128);
      test_gemm_tail(200, 64, 512, DT::FP8, DT::FP8, false, 8);
      test_gemm_tail(1500, 4096, 256, DT::I8, DT::I8, true, 64);
      test_gemm_tail(300, 512, 256, DT::BF16, DT::I8, true, 16);
      test_qkv_fused(300, 2, 256, DT::I8, DT::I8, false, 64);
      test_qkv_fused(150, 2, 256, DT::BF16, DT::BF16, true, 72);
    }
    test_swiglu(70, 256, 256);
    test_swiglu(400, 2048, 256);
    {
      using kern::DT;
      const DT combos[][2] = {{DT::BF16, DT::BF16}, {DT::BF16, DT::I8}, {DT::BF16, DT::FP8}, {DT::BF16, DT::I4},
                              {DT::F16, DT::F16}, {DT::F16, DT::I8}, {DT::F16, DT::FP8}, {DT::F16, DT::I4},
                              {DT::I8, DT::I8}, {DT::I8, DT::I4}, {DT::FP8, DT::FP8}, {DT::FP8, DT::I4}, {DT::I4, DT::I4}};
      for (auto& c : combos) {
        test_gemm_any(150, 256, 512, c[0], c[1], false);
        test_gemm_any(5, 128, 256, c[0], c[1], false);
        test_gemm_any(130, 512, 256, c[0], c[1], true);
      }
      test_gemm_any(1030, 2080, 512, DT::I4, DT::I4, true);    // 128x128 GLU tiles, partial N tile
      test_gemm_any(1030, 2080, 512, DT::BF16, DT::BF16, true);  // 128x256 GLU tiles
      test_gemm_any(1030, 2056, 384, DT::BF16, DT::I8, false);
      test_quant_fmt(3, 4096, DT::I8);
      test_quant_fmt(3, 4096, DT::FP8);
      test_quant_fmt(3, 4096, DT::I4);
    }
    test_w8a16(77, 136, 256, false);
    test_w8a16(300, 1024, 4096, false);
    test_w8a16(1, 4096, 1024, false);
    test_w8a16(130, 512, 512, true);
    test_gemm_bf16(33, 72, 64, kern::Act::None, false);
    test_gemm_bf16(260, 1152, 1152, kern::Act::GeluTanh, true);
    test_gemm_bf16(64, 1152, 4304, kern::Act::None, true);
    test_gemm_bf16(3, 96, 32, kern::Act::None, true);
    test_quant(3, 4096, kern::Pro::F32, 256);
    test_quant(5, 12288, kern::Pro::LayerNormMod, 256);
    test_quant(2, 1152, kern::Pro::F32, 64);
    test_quant(2, 512, kern::Pro::F32, 16);
    test_attn(100, 100, 4, 4, 128, false, 40);
    test_attn(130, 130, 4, 2, 128, true, 130);
    test_attn(70, 200, 3, 3, 72, false, 0);
    test_attn(1, 37, 8, 2, 128, true, 37);
    test_attn(65, 300, 2, 1, 64, false, 299);
    test_conv(19, 23, 4, 96, 3, 1, 1, 0);
    test_conv(16, 20, 96, 96, 3, 2, 0, 0);
    test_conv(9, 11, 64, 144, 3, 1, 1, 1);
    test_conv(12, 12, 288, 576, 1, 1, 0, 0);
    for (int c = 0; c < 4; c++) {
      korat::sched::attention_set_override(c);
      test_attn(300, 333, 2, 2, 128, true, 100);
      test_attn(200, 150, 2, 1, 72, false, 7);
    }
    korat::sched::attention_set_override(-1);
    for (int c = 0; c <= 6; c++) {
      test_attn(300, 333, 2, 2, 128, true, 100, true, c);
      test_attn(200, 150, 2, 1, 72, false, 7, true, c);
      test_attn(130, 260, 3, 3, 128, false, 130, true, c);
      test_attn(65, 300, 2, 1, 64, false, 299, true, c);
      test_attn(1, 37, 8, 2, 128, true, 37, true, c);
    }
    for (int c : {0, 1}) {
      test_attn(300, 333, 2, 2, 128, true, 100, true, c, true);
      test_attn(130, 260, 3, 3, 128, false, 130, true, c, true);
      test_attn(65, 300, 2, 1, 64, false, 299, true, c, true);
      test_attn(1, 37, 8, 2, 128, true, 37, true, c, true);
    }
    printf("%s (%d failures)\n", fails ? "SOME TESTS FAILED" : "ALL TESTS PASSED", fails);
  }
  if (bench) {
    bench_gemm(4096, 4096, 4096);
    bench_gemm(4096, 12288, 4096);
    bench_gemm(4096, 24576, 4096);
    bench_gemm(4096, 4096, 12288);
    bench_gemm(8192, 12288, 4096);
    bench_gemm(1, 4096, 4096);
    bench_gemm(1, 24576, 4096);
    bench_quant(4096, 4096);
    {
      const int H = 512, W = 512, C = 288;
      uint16_t* x = dnew<uint16_t>(size_t(H) * W * C); uint16_t* w = dnew<uint16_t>(size_t(C) * 9 * C);
      uint16_t* y = dnew<uint16_t>(size_t(2 * H) * 2 * W * C);
      CK(hipMemset(x, 0, size_t(H) * W * C * 2)); CK(hipMemset(w, 0, size_t(C) * 9 * C * 2));
      kern::ConvParams p{};
      p.in = x; p.H = H; p.W = W; p.Cin = C; p.w = w; p.Cout = C; p.kh = 3; p.kw = 3; p.stride = 1; p.pad_t = 1; p.pad_l = 1;
      p.upsample = 1; p.Ho = 2 * H; p.Wo = 2 * W; p.out = y;
      double ms = timeit([&] { korat::rt::conv2d(p, 0); }, 5);
      printf("bench conv3x3 up2 %dx%d->%dx%d C=%d : %7.3f ms %6.1f TFLOPS\n", H, W, 2 * H, 2 * W, C, ms, 2.0 * 4 * H * W * C * C * 9 / ms / 1e9);
      hipFree(x); hipFree(w); hipFree(y);
    }
    for (int c = 0; c < 4; c++) {
      korat::sched::attention_set_override(c);
      printf("attn cfg %d\n", c);
      bench_attn(4096, 8448, 32, 128);
    }
    korat::sched::attention_set_override(-1);
  }
  return fails ? 1 : 0;
}
