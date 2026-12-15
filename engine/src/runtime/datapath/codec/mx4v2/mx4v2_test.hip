// mx4v2_test: verifies and benchmarks the engine API (mx4v2_gpu.h) on one .mx4v2 file against its source shard.
//   mx4v2_test <file.mx4v2> <shard.safetensors> <shard.idx> [--verify raw,bf16,gemv] [--bench raw,gemv]
//              [--experts E] [--m 8] [--gemv-sub M:N,...] [--iters 5] [--threads 10]
// --verify raw   every expert decoded into the engine slot layout, compared byte for byte with the shard (-0 -> +0)
// --verify bf16  every weight compared with the exact host dequant e2m1 * 2^(s - 127) (must be a bf16-exact value)
// --verify gemv  every expert, both parts, M = --m rows (job rows vary M, M-1, M-2), fp32 and bf16 outputs:
//                fp32 output bit-identical to a host fp32 emulation of the documented order; error vs host fp64;
//                bf16 output == RNE(fp32 output); padding / unused rows untouched. --gemv-sub M:N adds runs with M rows
//                on the first N experts.
// --bench raw|gemv  (a) all experts in one launch, (b) 6 experts per launch, (c) 1 expert per launch; inputs rotate
//                over the whole layer (6+ GB, not cache resident), warm-up launches first.
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <mutex>
#include <string>
#include <thread>
#include <vector>
#include "mx4v2_gpu.h"

using namespace mx4v2;
#define CK(x) do { hipError_t e_ = (x); if (e_ != hipSuccess) { fprintf(stderr, "%s:%d %s\n", __FILE__, __LINE__, hipGetErrorString(e_)); exit(1); } } while (0)
#define DIE(...) do { fprintf(stderr, __VA_ARGS__); fputc('\n', stderr); exit(1); } while (0)

struct Src { int R = 0, C = 0; uint64_t woff = 0, soff = 0; };
static const uint8_t* g_base;
static int g_threads = 10;

template <class F> static void parallel(int n, F f) {
  std::atomic<int> next{0};
  std::vector<std::thread> th;
  for (int t = 0; t < std::min(g_threads, n); t++)
    th.emplace_back([&] { for (int i; (i = next++) < n;) f(i); });
  for (auto& t : th) t.join();
}

static float bf2f(uint16_t h) { uint32_t u = (uint32_t)h << 16; float f; memcpy(&f, &u, 4); return f; }
static uint16_t f2bf_rne(float f) {
  uint32_t u;
  memcpy(&u, &f, 4);
  if ((u & 0x7FFFFFFFu) > 0x7F800000u) return (uint16_t)((u >> 16) | 0x40);
  return (uint16_t)((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
}
static float e8m0f(int s) { return s == 0 ? std::ldexp(1.0f, -127) : s == 255 ? NAN : std::ldexp(1.0f, s - 127); }

// float -> e4m3fn value (round to nearest even, saturate to 448)
static float to_e4m3(float v) {
  static std::vector<float> pos;
  if (pos.empty())
    for (int e = 0; e < 16; e++)
      for (int m = 0; m < 8; m++) {
        if (e == 15 && m == 7) continue;
        pos.push_back(e == 0 ? m / 8.0f * std::ldexp(1.0f, -6) : (1 + m / 8.0f) * std::ldexp(1.0f, e - 7));
      }
  const float a = std::fabs(v);
  if (a >= 448.f) return std::copysign(448.f, v);
  auto it = std::lower_bound(pos.begin(), pos.end(), a);
  size_t i = it - pos.begin();
  float r = pos[i];
  if (i > 0) {
    const float lo = pos[i - 1], hi = pos[i], dl = a - lo, dh = hi - a;
    r = dl < dh ? lo : dh < dl ? hi : ((i - 1) % 2 == 0 ? lo : hi);
  }
  return std::copysign(r, v);
}
// M x K bf16 activations that are FP8 (e4m3) fake-quantised with a power-of-two scale per 32 columns
static std::vector<uint16_t> make_x(int M, int K, uint64_t seed) {
  uint64_t rng = seed;
  auto urand = [&]() { rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17; return (rng >> 11) * (1.0 / 9007199254740992.0); };
  std::vector<uint16_t> x((size_t)M * K);
  for (int m = 0; m < M; m++)
    for (int b = 0; b < K / 32; b++) {
      float a[32], amax = 0;
      const double blk = std::exp((urand() - 0.5) * 6.0);
      for (int i = 0; i < 32; i++) {
        const double u1 = std::max(urand(), 1e-12), u2 = urand();
        double g = std::sqrt(-2 * std::log(u1)) * std::cos(6.283185307179586 * u2) * blk;
        if (urand() < 0.01) g *= 20;
        a[i] = (float)g;
        amax = std::max(amax, std::fabs(a[i]));
      }
      const float sc = std::ldexp(1.0f, (int)std::ceil(std::log2(std::max(amax, 1e-4f) / 448.0f)));
      for (int i = 0; i < 32; i++) {
        const float v = to_e4m3(a[i] / sc) * sc;
        uint32_t u;
        memcpy(&u, &v, 4);
        if (u & 0xFFFF) DIE("x not bf16-exact");
        x[(size_t)m * K + b * 32 + i] = (uint16_t)(u >> 16);
      }
    }
  return x;
}

int main(int argc, char** argv) {
  if (argc < 4) DIE("usage: mx4v2_test file.mx4v2 shard idx [--verify raw,bf16,gemv] [--bench raw,gemv] [--experts E] [--m 8] [--gemv-sub M:N,..] [--iters 5]");
  std::string verify, bench, gsub, mix;
  int E = 1 << 30, gm = 8, iters = 5;
  for (int i = 4; i < argc; i++) {
    if (!strcmp(argv[i], "--verify")) verify = argv[++i];
    else if (!strcmp(argv[i], "--bench")) bench = argv[++i];
    else if (!strcmp(argv[i], "--experts")) E = atoi(argv[++i]);
    else if (!strcmp(argv[i], "--m")) gm = atoi(argv[++i]);
    else if (!strcmp(argv[i], "--gemv-sub")) gsub = argv[++i];
    else if (!strcmp(argv[i], "--iters")) iters = atoi(argv[++i]);
    else if (!strcmp(argv[i], "--threads")) g_threads = atoi(argv[++i]);
    else if (!strcmp(argv[i], "--mix")) mix = argv[++i];
    else DIE("unknown arg %s", argv[i]);
  }
  auto has = [](const std::string& l, const char* w) { return ("," + l + ",").find("," + std::string(w) + ",") != std::string::npos; };
  // ---- file head + models
  const int ffd = open(argv[1], O_RDONLY);
  if (ffd < 0) DIE("open %s", argv[1]);
  Mx4v2Head head;
  std::string err;
  if (!mx4v2_read_head(ffd, &head, &err)) DIE("head: %s", err.c_str());
  Mx4v2Models models;
  CK(mx4v2_models_add(models, head));
  const auto& dir = head.dir;
  E = std::min<int>(E, dir.size());
  printf("%s: %u layer(s) [%u], %u experts, pb %u, raw %.4f GB -> file %.4f GB = %.3f%%\n", argv[1], head.fh.nlayers,
         head.fh.layer_id[0], head.fh.nexperts, head.fh.pb, head.fh.raw_bytes / 1e9, head.fh.file_size / 1e9,
         100.0 * head.fh.file_size / head.fh.raw_bytes);
  // ---- shard
  const int sfd = open(argv[2], O_RDONLY);
  if (sfd < 0) DIE("open %s", argv[2]);
  struct stat st;
  fstat(sfd, &st);
  g_base = (const uint8_t*)mmap(nullptr, st.st_size, PROT_READ, MAP_SHARED, sfd, 0);
  std::map<int, std::array<Src, 3>> srcm;  // expert -> kind (0 w1, 1 w2, 2 w3)
  {
    FILE* f = fopen(argv[3], "r");
    if (!f) DIE("open %s", argv[3]);
    int kind, ex, R, C;
    unsigned long long wo, so;
    while (fscanf(f, "%d %d %d %d %llu %llu", &kind, &ex, &R, &C, &wo, &so) == 6) srcm[ex][kind] = Src{R, C, wo, so};
    fclose(f);
  }
  // ---- blobs of experts [0, E) -> one device buffer (+ slack)
  const uint64_t blob0 = dir[0].off;
  uint64_t blob_bytes = 0;
  for (int i = 0; i < E; i++) blob_bytes += dir[i].bytes;
  if (dir[E - 1].off + dir[E - 1].bytes - blob0 != blob_bytes) DIE("blobs not contiguous");
  uint8_t* dblob;
  CK(hipMalloc(&dblob, blob_bytes + MX4V2_BLOB_SLACK));
  CK(hipMemset(dblob + blob_bytes, 0, MX4V2_BLOB_SLACK));
  {
    const size_t CH = 256 << 20;
    uint8_t* buf;
    CK(hipHostMalloc(&buf, CH));
    for (int i0 = 0; i0 < E;) {  // whole blobs per read
      int i1 = i0;
      uint64_t n = 0;
      while (i1 < E && (n + dir[i1].bytes <= CH || i1 == i0)) n += dir[i1++].bytes;
      if (n > CH) DIE("blob larger than the staging buffer");
      const uint64_t o = dir[i0].off - blob0;
      if (pread(ffd, buf, n, dir[i0].off) != (ssize_t)n) DIE("read blobs");
      for (int i = i0; i < i1; i++)
        if (!mx4v2_check_blob(buf + (dir[i].off - dir[i0].off), dir[i].bytes, &err)) DIE("blob %d: %s", i, err.c_str());
      CK(hipMemcpy(dblob + o, buf, n, hipMemcpyHostToDevice));
      i0 = i1;
    }
    CK(hipHostFree(buf));
  }
  auto blob_of = [&](int i) { return (const void*)(dblob + (dir[i].off - blob0)); };
  auto src_of = [&](int i, int kind) -> const Src& { return srcm.at(dir[i].expert)[kind]; };
  int rc = 0;

  // ================= RAW verify
  if (has(verify, "raw")) {
    const int S = 32;
    uint8_t *dslot, *hslot;
    CK(hipMalloc(&dslot, S * MX4V2_SLOT_BYTES));
    CK(hipHostMalloc(&hslot, S * MX4V2_SLOT_BYTES));
    Mx4v2Job* djob;
    CK(hipMalloc(&djob, S * sizeof(Mx4v2Job)));
    std::atomic<uint64_t> bad{0}, checked{0};
    const auto t0 = std::chrono::steady_clock::now();
    for (int e0 = 0; e0 < E; e0 += S) {
      const int n = std::min(S, E - e0);
      std::vector<Mx4v2Job> J(n);
      for (int i = 0; i < n; i++) J[i] = Mx4v2Job{blob_of(e0 + i), dslot + (size_t)i * MX4V2_SLOT_BYTES};
      CK(hipMemcpy(djob, J.data(), n * sizeof(Mx4v2Job), hipMemcpyHostToDevice));
      CK(hipMemset(dslot, 0xEE, n * MX4V2_SLOT_BYTES));
      CK(mx4v2_decode_raw(djob, n, models, 0));
      CK(hipDeviceSynchronize());
      CK(hipMemcpy(hslot, dslot, n * MX4V2_SLOT_BYTES, hipMemcpyDeviceToHost));
      parallel(n * 3, [&](int t) {
        const int i = t / 3, j = t % 3, kind = j == 0 ? 0 : j == 1 ? 2 : 1;
        const Src& m = src_of(e0 + i, kind);
        const uint8_t* sl = hslot + (size_t)i * MX4V2_SLOT_BYTES;
        const uint8_t* oc = sl + (j == 0 ? 0 : j == 1 ? MX4V2_SLOT_W13 + (size_t)MX4V2_R13 * MX4V2_C13 / 2 : MX4V2_SLOT_W2);
        const uint8_t* os = sl + (j == 0 ? MX4V2_SLOT_S13 : j == 1 ? MX4V2_SLOT_S13 + (size_t)MX4V2_R13 * MX4V2_C13 / 32 : MX4V2_SLOT_S2);
        const uint64_t nc = (uint64_t)m.R * m.C / 2, ns = (uint64_t)m.R * m.C / 32;
        const uint8_t* w = g_base + m.woff;
        const uint8_t* s = g_base + m.soff;
        uint64_t b = 0;
        for (uint64_t k = 0; k < nc; k++) {
          uint8_t v = w[k], d = oc[k];
          if ((v & 15) == 8) v &= 0xf0;
          if ((v >> 4) == 8) v &= 0x0f;
          if ((d & 15) == 8) d &= 0xf0;
          if ((d >> 4) == 8) d &= 0x0f;
          b += v != d;
        }
        for (uint64_t k = 0; k < ns; k++) b += s[k] != os[k];
        bad += b;
        checked += nc + ns;
      });
    }
    const uint32_t ef = mx4v2_get_error(models);
    printf("verify RAW: %d experts, %llu bytes (codes + scales) checked, %llu mismatches, device error %u%s (%.1f s)\n", E,
           (unsigned long long)checked.load(), (unsigned long long)bad.load(), ef,
           bad || ef ? "  <-- FAIL" : "  (identical up to -0 -> +0)",
           std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
    if (bad || ef) rc = 2;
    CK(hipFree(dslot));
    CK(hipHostFree(hslot));
    CK(hipFree(djob));
  }

  // ================= BF16 verify
  if (has(verify, "bf16")) {
    const int S = 8;
    uint8_t *dslot, *hslot;
    CK(hipMalloc(&dslot, S * MX4V2_BF16_SLOT_BYTES));
    CK(hipHostMalloc(&hslot, S * MX4V2_BF16_SLOT_BYTES));
    Mx4v2Job* djob;
    CK(hipMalloc(&djob, S * sizeof(Mx4v2Job)));
    std::atomic<uint64_t> bad{0}, checked{0}, inexact{0};
    std::atomic<int> smin{255}, smax{0};
    const auto t0 = std::chrono::steady_clock::now();
    for (int e0 = 0; e0 < E; e0 += S) {
      const int n = std::min(S, E - e0);
      std::vector<Mx4v2Job> J(n);
      for (int i = 0; i < n; i++) J[i] = Mx4v2Job{blob_of(e0 + i), dslot + (size_t)i * MX4V2_BF16_SLOT_BYTES};
      CK(hipMemcpy(djob, J.data(), n * sizeof(Mx4v2Job), hipMemcpyHostToDevice));
      CK(hipMemset(dslot, 0xEE, n * MX4V2_BF16_SLOT_BYTES));
      CK(mx4v2_decode_bf16(djob, n, models, 0));
      CK(hipDeviceSynchronize());
      CK(hipMemcpy(hslot, dslot, n * MX4V2_BF16_SLOT_BYTES, hipMemcpyDeviceToHost));
      parallel(n * 3 * 8, [&](int t) {  // (expert, matrix, row eighth)
        const int i = t / 24, j = (t / 8) % 3, part = t % 8, kind = j == 0 ? 0 : j == 1 ? 2 : 1;
        const Src& m = src_of(e0 + i, kind);
        const uint16_t* o = (const uint16_t*)(hslot + (size_t)i * MX4V2_BF16_SLOT_BYTES + (size_t)j * 2 * MX4V2_R13 * MX4V2_C13);
        const int nb = m.C / 32;
        uint64_t b = 0, ix = 0;
        int lo = 255, hi = 0;
        for (int r = part * m.R / 8; r < (part + 1) * m.R / 8; r++)
          for (int bb = 0; bb < nb; bb++) {
            const int s = g_base[m.soff + (size_t)r * nb + bb];
            lo = std::min(lo, s);
            hi = std::max(hi, s);
            uint16_t lut[16];
            for (int cd = 0; cd < 16; cd++) {
              const float v = (cd & 8 ? -1.f : 1.f) * e2m1(cd & 7) * e8m0f(s);
              uint32_t u;
              memcpy(&u, &v, 4);
              ix += (u & 0xFFFF) != 0;  // reference must be bf16-exact
              lut[cd] = (uint16_t)(u >> 16);
              if (lut[cd] == 0x8000) lut[cd] = 0;
            }
            const uint8_t* w = g_base + m.woff + (size_t)r * m.C / 2 + bb * 16;
            const uint16_t* g = o + (size_t)r * m.C + bb * 32;
            for (int q = 0; q < 32; q++) {
              uint16_t got = g[q];
              if (got == 0x8000) got = 0;
              b += got != lut[(w[q >> 1] >> (4 * (q & 1))) & 15];
            }
          }
        bad += b;
        inexact += ix;
        checked += (uint64_t)(m.R / 8) * m.C;
        int c;
        while (lo < (c = smin.load()) && !smin.compare_exchange_weak(c, lo)) {}
        while (hi > (c = smax.load()) && !smax.compare_exchange_weak(c, hi)) {}
      });
    }
    const uint32_t ef = mx4v2_get_error(models);
    printf("verify BF16: %d experts, %llu weights checked against host e2m1 * 2^(s-127), %llu mismatches, %llu inexact "
           "references, scales %d..%d, device error %u%s (%.1f s)\n", E, (unsigned long long)checked.load(),
           (unsigned long long)bad.load(), (unsigned long long)inexact.load(), smin.load(), smax.load(), ef,
           bad || ef || inexact ? "  <-- FAIL" : "  (bit-exact, +-0 equal)",
           std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
    if (bad || ef || inexact) rc = 2;
    CK(hipFree(dslot));
    CK(hipHostFree(hslot));
    CK(hipFree(djob));
  }

  // ================= GEMV verify
  if (has(verify, "gemv")) {
    std::vector<std::pair<int, int>> runs{{gm, E}};
    for (size_t p = 0; p < gsub.size();) {
      int a, b, nn;
      if (sscanf(gsub.c_str() + p, "%d:%d%n", &a, &b, &nn) != 2) DIE("--gemv-sub M:N,...");
      runs.push_back({a, std::min(b, E)});
      p += nn + 1;
    }
    for (const auto& run : runs) {
      const int M = run.first, NE = run.second;
      const int S = 32;
      const int K13 = MX4V2_C13, N13 = 2 * MX4V2_R13, K2 = MX4V2_C2, N2 = MX4V2_R2;
      const int ld13 = N13 + 40, ld2 = N2 + 24;  // strided outputs: the gaps must stay untouched
      const std::vector<uint16_t> x13 = make_x(M, K13, 0x9E3779B97F4A7C15ull + M), x2 = make_x(M, K2, 0x1234567ull + M);
      uint16_t *dx13, *dx2;
      CK(hipMalloc(&dx13, x13.size() * 2));
      CK(hipMalloc(&dx2, x2.size() * 2));
      CK(hipMemcpy(dx13, x13.data(), x13.size() * 2, hipMemcpyHostToDevice));
      CK(hipMemcpy(dx2, x2.data(), x2.size() * 2, hipMemcpyHostToDevice));
      const size_t yb = (size_t)8 * (ld13 + ld2) * 4;  // per expert: f32-sized y13 then y2
      uint8_t *dy32, *dy16;
      CK(hipMalloc(&dy32, S * yb));
      CK(hipMalloc(&dy16, S * yb));
      std::vector<uint8_t> hy32(S * yb), hy16(S * yb);
      Mx4v2GemvJob* djob;
      CK(hipMalloc(&djob, 4 * S * sizeof(Mx4v2GemvJob)));
      std::atomic<uint64_t> outs{0}, bad_emu{0}, bad_bf{0}, bad_pad{0}, bf_vs_ref{0};
      std::vector<double> e_norm(NE, 0), e_rel(NE, 0), e_relc(NE, 0);
      const auto t0 = std::chrono::steady_clock::now();
      for (int e0 = 0; e0 < NE; e0 += S) {
        const int n = std::min(S, NE - e0);
        std::vector<Mx4v2GemvJob> J;
        for (int f32 = 1; f32 >= 0; f32--)
          for (int part = 0; part < 2; part++)
            for (int i = 0; i < n; i++) {
              uint8_t* y = (f32 ? dy32 : dy16) + (size_t)i * yb + (part ? (size_t)8 * ld13 * 4 : 0);
              const uint32_t rows = std::max(1, M - (e0 + i) % 3);
              J.push_back(Mx4v2GemvJob{blob_of(e0 + i), part ? dx2 : dx13, y, rows, (uint32_t)(part ? K2 : K13),
                                       (uint32_t)(part ? ld2 : ld13), 0});
            }
        CK(hipMemcpy(djob, J.data(), J.size() * sizeof(Mx4v2GemvJob), hipMemcpyHostToDevice));
        CK(hipMemset(dy32, 0xEE, n * yb));
        CK(hipMemset(dy16, 0xEE, n * yb));
        CK(mx4v2_gemv(djob, n, MX4V2_W13, M, models, 0, MX4V2_OUT_F32));
        CK(mx4v2_gemv(djob + n, n, MX4V2_W2, M, models, 0, MX4V2_OUT_F32));
        CK(mx4v2_gemv(djob + 2 * n, n, MX4V2_W13, M, models, 0));
        CK(mx4v2_gemv(djob + 3 * n, n, MX4V2_W2, M, models, 0));
        CK(hipDeviceSynchronize());
        CK(hipMemcpy(hy32.data(), dy32, n * yb, hipMemcpyDeviceToHost));
        CK(hipMemcpy(hy16.data(), dy16, n * yb, hipMemcpyDeviceToHost));
        parallel(n * 2 * 16, [&](int t) {  // (expert, part, 1/16 of the output columns)
          const int i = t / 32, part = (t / 16) % 2, sl = t % 16, e = e0 + i;
          const int rows = std::max(1, M - e % 3), K = part ? K2 : K13, N = part ? N2 : N13, ld = part ? ld2 : ld13;
          const uint16_t* X = part ? x2.data() : x13.data();
          const float* y32 = (const float*)(hy32.data() + (size_t)i * yb + (part ? (size_t)8 * ld13 * 4 : 0));
          const uint16_t* y16 = (const uint16_t*)(hy16.data() + (size_t)i * yb + (part ? (size_t)8 * ld13 * 4 : 0));
          std::vector<float> xf((size_t)rows * K);
          for (size_t q = 0; q < xf.size(); q++) xf[q] = bf2f(X[q]);
          std::vector<float> w(K);
          uint64_t be = 0, bb = 0, bp = 0, br = 0, no = 0;
          double en = 0, er = 0, erc = 0;
          for (int nn = sl * N / 16; nn < (sl + 1) * N / 16; nn++) {
            const int kind = part ? 1 : nn < MX4V2_R13 ? 0 : 2, r = part ? nn : nn % MX4V2_R13;
            const Src& m = src_of(e, kind);
            const uint8_t* wr = g_base + m.woff + (size_t)r * K / 2;
            const uint8_t* sr = g_base + m.soff + (size_t)r * K / 32;
            for (int k = 0; k < K; k++) {
              const int cd = (wr[k >> 1] >> (4 * (k & 1))) & 15;
              w[k] = cd & 8 ? -e2m1(cd & 7) : e2m1(cd & 7);
            }
            for (int rr = 0; rr < rows; rr++) {
              const float* xr = xf.data() + (size_t)rr * K;
              float y = 0.f;
              double ref = 0, mag = 0;
              for (int b = 0; b < K / 32; b++) {
                float acc = 0.f;
                double a64 = 0, m64 = 0;
                for (int q = 0; q < 32; q++) {
                  acc = std::fmaf(w[b * 32 + q], xr[b * 32 + q], acc);
                  const double p = (double)w[b * 32 + q] * xr[b * 32 + q];
                  a64 += p;
                  m64 += std::fabs(p);
                }
                const float sw = e8m0f(sr[b]);
                y = std::fmaf(acc, sw, y);
                ref += a64 * sw;
                mag += m64 * sw;
              }
              const float got = y32[(size_t)rr * ld + nn];
              uint32_t ug, uy;
              memcpy(&ug, &got, 4);
              memcpy(&uy, &y, 4);
              be += ug != uy;
              bb += y16[(size_t)rr * ld + nn] != f2bf_rne(got);
              br += y16[(size_t)rr * ld + nn] != f2bf_rne((float)ref);
              const double d = std::fabs((double)got - ref);
              if (mag > 0) en = std::max(en, d / mag);
              if (ref != 0) er = std::max(er, d / std::fabs(ref));
              if (std::fabs(ref) >= mag / 128) erc = std::max(erc, d / std::fabs(ref));  // condition number <= 128
              no++;
            }
          }
          // untouched: rows >= rows (this slice's columns) and the row gaps [N, ld) (checked by slice 15)
          auto chk = [&](int rr, int n0, int n1) {
            for (int nn = n0; nn < n1; nn++) {
              uint32_t u;
              memcpy(&u, y32 + (size_t)rr * ld + nn, 4);
              bp += u != 0xEEEEEEEEu;
              bp += y16[(size_t)rr * ld + nn] != 0xEEEE;
            }
          };
          for (int rr = 0; rr < 8; rr++) {
            if (rr >= rows) chk(rr, sl * N / 16, (sl + 1) * N / 16);
            if (sl == 15) chk(rr, N, ld);
          }
          bad_emu += be;
          bad_bf += bb;
          bad_pad += bp;
          bf_vs_ref += br;
          outs += no;
          static std::mutex mu;
          std::lock_guard<std::mutex> g(mu);
          e_norm[e] = std::max(e_norm[e], en);
          e_rel[e] = std::max(e_rel[e], er);
          e_relc[e] = std::max(e_relc[e], erc);
        });
      }
      const uint32_t ef = mx4v2_get_error(models);
      double mn = 0, mr = 0, mrc = 0;
      for (int e = 0; e < NE; e++) { mn = std::max(mn, e_norm[e]); mr = std::max(mr, e_rel[e]); mrc = std::max(mrc, e_relc[e]); }
      const bool fail = bad_emu || bad_bf || bad_pad || ef;
      printf("verify GEMV M=%d: %d experts x (w1+w3, w2), %llu outputs (job rows M..M-2): fp32 out vs host fp32 emulation "
             "%llu mismatches; vs host fp64: max |err|/sum|terms| %.3e, max rel err %.3e (outputs with condition <= 128) / "
             "%.3e (all); bf16 out != RNE(fp32 out) %llu, != RNE(fp64 ref) %llu (%.2e); padding/unused rows touched %llu; "
             "device error %u%s (%.1f s)\n", M, NE,
             (unsigned long long)outs.load(), (unsigned long long)bad_emu.load(), mn, mrc, mr, (unsigned long long)bad_bf.load(),
             (unsigned long long)bf_vs_ref.load(), (double)bf_vs_ref.load() / std::max<uint64_t>(1, outs.load()),
             (unsigned long long)bad_pad.load(), ef, fail ? "  <-- FAIL" : "",
             std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
      if (fail) rc = 2;
      CK(hipFree(dx13));
      CK(hipFree(dx2));
      CK(hipFree(dy32));
      CK(hipFree(dy16));
      CK(hipFree(djob));
    }
  }

  // ================= mixed layers: jobs from several files (layers) interleaved in one launch, vs per-file launches
  if (!mix.empty()) {
    const int NX = 16;
    struct F { Mx4v2Head h; uint8_t* d = nullptr; std::vector<const void*> blobs; };
    std::vector<F> fs(1);
    for (int i = 0; i < NX; i++) fs[0].blobs.push_back(blob_of(i));
    for (size_t p0 = 0; p0 < mix.size();) {
      size_t p1 = mix.find(',', p0);
      if (p1 == std::string::npos) p1 = mix.size();
      const std::string fn = mix.substr(p0, p1 - p0);
      p0 = p1 + 1;
      F f;
      const int fd = open(fn.c_str(), O_RDONLY);
      if (fd < 0 || !mx4v2_read_head(fd, &f.h, &err)) DIE("mix %s: %s", fn.c_str(), err.c_str());
      uint64_t nb = 0;
      for (int i = 0; i < NX; i++) nb += f.h.dir[i].bytes;
      std::vector<uint8_t> hb(nb);
      if (pread(fd, hb.data(), nb, f.h.dir[0].off) != (ssize_t)nb) DIE("read mix blobs");
      close(fd);
      CK(hipMalloc(&f.d, nb + MX4V2_BLOB_SLACK));
      CK(hipMemcpy(f.d, hb.data(), nb, hipMemcpyHostToDevice));
      for (int i = 0; i < NX; i++) f.blobs.push_back(f.d + (f.h.dir[i].off - f.h.dir[0].off));
      fs.push_back(std::move(f));
    }
    Mx4v2Models all;
    CK(mx4v2_models_add(all, head));
    for (size_t k = 1; k < fs.size(); k++) CK(mx4v2_models_add(all, fs[k].h));
    const int nj = NX * (int)fs.size();
    uint8_t *dmix, *dsep;
    CK(hipMalloc(&dmix, (size_t)nj * MX4V2_SLOT_BYTES));
    CK(hipMalloc(&dsep, (size_t)nj * MX4V2_SLOT_BYTES));
    CK(hipMemset(dmix, 0x11, (size_t)nj * MX4V2_SLOT_BYTES));
    CK(hipMemset(dsep, 0x22, (size_t)nj * MX4V2_SLOT_BYTES));
    std::vector<Mx4v2Job> jm, js;
    for (int i = 0; i < NX; i++)
      for (size_t k = 0; k < fs.size(); k++) jm.push_back(Mx4v2Job{fs[k].blobs[i], dmix + (size_t)(i * fs.size() + k) * MX4V2_SLOT_BYTES});
    for (size_t k = 0; k < fs.size(); k++)
      for (int i = 0; i < NX; i++) js.push_back(Mx4v2Job{fs[k].blobs[i], dsep + (size_t)(i * fs.size() + k) * MX4V2_SLOT_BYTES});
    Mx4v2Job *djm, *djs;
    CK(hipMalloc(&djm, nj * sizeof(Mx4v2Job)));
    CK(hipMalloc(&djs, nj * sizeof(Mx4v2Job)));
    CK(hipMemcpy(djm, jm.data(), nj * sizeof(Mx4v2Job), hipMemcpyHostToDevice));
    CK(hipMemcpy(djs, js.data(), nj * sizeof(Mx4v2Job), hipMemcpyHostToDevice));
    CK(mx4v2_decode_raw(djm, nj, all, 0));                               // all layers interleaved
    for (size_t k = 0; k < fs.size(); k++) CK(mx4v2_decode_raw(djs + k * NX, NX, all, 0));  // one layer per launch
    CK(hipDeviceSynchronize());
    std::vector<uint8_t> a((size_t)nj * MX4V2_SLOT_BYTES), b(a.size());
    CK(hipMemcpy(a.data(), dmix, a.size(), hipMemcpyDeviceToHost));
    CK(hipMemcpy(b.data(), dsep, b.size(), hipMemcpyDeviceToHost));
    const bool same_raw = a == b;
    const uint32_t e1 = mx4v2_get_error(all);
    // GEMV M=1 interleaved vs per layer (fp32 out, must be bit-identical)
    const std::vector<uint16_t> xx = make_x(1, MX4V2_C13, 99);
    uint16_t* dxx;
    CK(hipMalloc(&dxx, xx.size() * 2));
    CK(hipMemcpy(dxx, xx.data(), xx.size() * 2, hipMemcpyHostToDevice));
    float *dg1, *dg2;
    CK(hipMalloc(&dg1, (size_t)nj * 2 * MX4V2_R13 * 4));
    CK(hipMalloc(&dg2, (size_t)nj * 2 * MX4V2_R13 * 4));
    std::vector<Mx4v2GemvJob> gm1, gm2;
    for (int i = 0; i < NX; i++)
      for (size_t k = 0; k < fs.size(); k++) {
        const size_t o = (i * fs.size() + k) * 2 * MX4V2_R13;
        gm1.push_back(Mx4v2GemvJob{fs[k].blobs[i], dxx, dg1 + o, 1, MX4V2_C13, 2 * MX4V2_R13, 0});
      }
    for (size_t k = 0; k < fs.size(); k++)
      for (int i = 0; i < NX; i++) {
        const size_t o = (i * fs.size() + k) * 2 * MX4V2_R13;
        gm2.push_back(Mx4v2GemvJob{fs[k].blobs[i], dxx, dg2 + o, 1, MX4V2_C13, 2 * MX4V2_R13, 0});
      }
    Mx4v2GemvJob *dgj1, *dgj2;
    CK(hipMalloc(&dgj1, nj * sizeof(Mx4v2GemvJob)));
    CK(hipMalloc(&dgj2, nj * sizeof(Mx4v2GemvJob)));
    CK(hipMemcpy(dgj1, gm1.data(), nj * sizeof(Mx4v2GemvJob), hipMemcpyHostToDevice));
    CK(hipMemcpy(dgj2, gm2.data(), nj * sizeof(Mx4v2GemvJob), hipMemcpyHostToDevice));
    CK(mx4v2_gemv(dgj1, nj, MX4V2_W13, 1, all, 0, MX4V2_OUT_F32));
    for (size_t k = 0; k < fs.size(); k++) CK(mx4v2_gemv(dgj2 + k * NX, NX, MX4V2_W13, 1, all, 0, MX4V2_OUT_F32));
    CK(hipDeviceSynchronize());
    std::vector<float> g1((size_t)nj * 2 * MX4V2_R13), g2(g1.size());
    CK(hipMemcpy(g1.data(), dg1, g1.size() * 4, hipMemcpyDeviceToHost));
    CK(hipMemcpy(g2.data(), dg2, g2.size() * 4, hipMemcpyDeviceToHost));
    const bool same_gemv = !memcmp(g1.data(), g2.data(), g1.size() * 4);
    const uint32_t e2 = mx4v2_get_error(all);
    // a layer that is not loaded: error bit 4, the other jobs still decode
    uint32_t e3 = 0;
    bool others_ok = true;
    if (fs.size() > 1) {
      CK(hipMemset(dmix, 0x33, (size_t)nj * MX4V2_SLOT_BYTES));
      CK(mx4v2_decode_raw(djm, nj, models, 0));  // `models` holds only this file's layer
      CK(hipDeviceSynchronize());
      e3 = mx4v2_get_error(models);
      mx4v2_clear_error(models);
      CK(hipMemcpy(a.data(), dmix, a.size(), hipMemcpyDeviceToHost));
      for (int i = 0; i < NX; i++) {
        const size_t o = (size_t)(i * fs.size()) * MX4V2_SLOT_BYTES;
        others_ok &= !memcmp(a.data() + o, b.data() + o, MX4V2_SLOT_BYTES);
      }
    }
    const bool fail = !same_raw || !same_gemv || e1 || e2 || (fs.size() > 1 && (e3 != 4 || !others_ok));
    printf("verify MIX: %zu layers x %d experts interleaved in one launch vs one launch per layer: RAW %s, GEMV %s, "
           "device error %u/%u; unloaded layer -> error %u (expect 4), loaded layer's jobs %s%s\n", fs.size(), NX,
           same_raw ? "identical" : "DIFFERENT", same_gemv ? "identical" : "DIFFERENT", e1, e2, e3,
           others_ok ? "intact" : "WRONG", fail ? "  <-- FAIL" : "");
    if (fail) rc = 2;
    for (auto* p : {(void*)dmix, (void*)dsep, (void*)djm, (void*)djs, (void*)dxx, (void*)dg1, (void*)dg2, (void*)dgj1, (void*)dgj2}) CK(hipFree(p));
    for (size_t k = 1; k < fs.size(); k++) CK(hipFree(fs[k].d));
  }

  // ================= benchmarks
  if (!bench.empty()) {
    hipEvent_t ea, eb;
    CK(hipEventCreate(&ea));
    CK(hipEventCreate(&eb));
    const int S = 32;
    uint8_t* dslot;
    CK(hipMalloc(&dslot, S * MX4V2_SLOT_BYTES));
    uint64_t comp_all = 0;
    for (int i = 0; i < E; i++) comp_all += dir[i].bytes;
    // launch sets: (a) all E, (b) 6 per launch, (c) 1 per launch
    struct Set { int per, nl; };
    auto timeit = [&](const char* what, int per, int nl, auto&& launch_l, double raw_per_expert) {
      // back-to-back over rotating sets, after warm-up
      for (int i = 0; i < std::min(nl, 8); i++) launch_l(i);
      CK(hipDeviceSynchronize());
      const int N = per == E ? iters : std::max(nl, 200);
      CK(hipEventRecord(ea));
      for (int i = 0; i < N; i++) launch_l(i % nl);
      CK(hipEventRecord(eb));
      CK(hipEventSynchronize(eb));
      float ms;
      CK(hipEventElapsedTime(&ms, ea, eb));
      ms /= N;
      std::vector<float> iso;
      for (int i = 0; i < (per == E ? 3 : 50); i++) {
        CK(hipDeviceSynchronize());
        CK(hipEventRecord(ea));
        launch_l((i * 7) % nl);
        CK(hipEventRecord(eb));
        CK(hipEventSynchronize(eb));
        float t;
        CK(hipEventElapsedTime(&t, ea, eb));
        iso.push_back(t);
      }
      std::sort(iso.begin(), iso.end());
      const double comp = (double)comp_all / E * per, raw = raw_per_expert * per;
      const double rawgbs = raw / (ms * 1e6);
      printf("  %-6s %3d expert%s/launch (%3d sets rotating): back-to-back %9.1f us = %6.1f GB/s compressed, %6.1f GB/s "
             "raw-eq; isolated median %9.1f us (min %.1f); GPU fraction for 52 GB/s raw-eq %5.1f%%\n", what, per,
             per > 1 ? "s" : " ", nl, ms * 1e3, comp / (ms * 1e6), rawgbs, iso[iso.size() / 2] * 1e3, iso[0] * 1e3,
             100.0 * 52.0 / rawgbs);
    };
    std::vector<int> pers{E, 6, 1};
    if (has(bench, "raw")) {
      printf("bench RAW (engine slot layout, raw-eq = %zu B/expert = codes + scales):\n", MX4V2_SLOT_BYTES);
      for (int per : pers) {
        const int nl = std::max(1, E / per);
        std::vector<Mx4v2Job> J;
        for (int l = 0; l < nl; l++)
          for (int k = 0; k < per; k++) {
            const int i = (l * per + k) % E;
            J.push_back(Mx4v2Job{blob_of(i), dslot + (size_t)(i % S) * MX4V2_SLOT_BYTES});
          }
        Mx4v2Job* dj;
        CK(hipMalloc(&dj, J.size() * sizeof(Mx4v2Job)));
        CK(hipMemcpy(dj, J.data(), J.size() * sizeof(Mx4v2Job), hipMemcpyHostToDevice));
        timeit("raw", per, nl, [&](int l) { CK(mx4v2_decode_raw(dj + (size_t)l * per, per, models, 0)); }, (double)MX4V2_SLOT_BYTES);
        CK(hipFree(dj));
      }
    }
    if (has(bench, "gemv")) {
      for (int M : {1, gm}) {
        const std::vector<uint16_t> x13 = make_x(M, MX4V2_C13, 7), x2 = make_x(M, MX4V2_C2, 8);
        uint16_t *dx13, *dx2;
        float* dy;
        CK(hipMalloc(&dx13, x13.size() * 2));
        CK(hipMalloc(&dx2, x2.size() * 2));
        CK(hipMemcpy(dx13, x13.data(), x13.size() * 2, hipMemcpyHostToDevice));
        CK(hipMemcpy(dx2, x2.data(), x2.size() * 2, hipMemcpyHostToDevice));
        CK(hipMalloc(&dy, (size_t)S * 8 * (2 * MX4V2_R13 + MX4V2_R2) * 2));
        printf("bench GEMV M=%d (decode + GEMV, w1+w3 launch then w2 launch, bf16 out):\n", M);
        for (int per : pers) {
          const int nl = std::max(1, E / per);
          std::vector<Mx4v2GemvJob> J;
          for (int l = 0; l < nl; l++)
            for (int part = 0; part < 2; part++)
              for (int k = 0; k < per; k++) {
                const int i = (l * per + k) % E;
                uint16_t* y = (uint16_t*)dy + (size_t)(i % S) * 8 * (2 * MX4V2_R13 + MX4V2_R2) + (part ? (size_t)8 * 2 * MX4V2_R13 : 0);
                J.push_back(Mx4v2GemvJob{blob_of(i), part ? dx2 : dx13, y, (uint32_t)M, (uint32_t)(part ? MX4V2_C2 : MX4V2_C13),
                                         (uint32_t)(part ? MX4V2_R2 : 2 * MX4V2_R13), 0});
              }
          Mx4v2GemvJob* dj;
          CK(hipMalloc(&dj, J.size() * sizeof(Mx4v2GemvJob)));
          CK(hipMemcpy(dj, J.data(), J.size() * sizeof(Mx4v2GemvJob), hipMemcpyHostToDevice));
          timeit("gemv", per, nl, [&](int l) {
            CK(mx4v2_gemv(dj + (size_t)l * 2 * per, per, MX4V2_W13, M, models, 0));
            CK(mx4v2_gemv(dj + (size_t)l * 2 * per + per, per, MX4V2_W2, M, models, 0));
          }, (double)MX4V2_SLOT_BYTES);
          CK(hipFree(dj));
        }
        CK(hipFree(dx13));
        CK(hipFree(dx2));
        CK(hipFree(dy));
        if (gm == 1) break;
      }
    }
    const uint32_t ef = mx4v2_get_error(models);
    if (ef) { printf("device error %u during bench\n", ef); rc = 2; }
    CK(hipFree(dslot));
  }
  CK(hipFree(dblob));
  return rc;
}
