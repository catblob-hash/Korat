// korat-llm: command-line driver of the LLM engine (validation and benchmarks; serving comes later).
//   korat-llm <model> [options] logits <ids.json> <split> <out.f32>
//       teacher forcing: prefill ids[0, split) (all rows' logits), then decode the remaining ids one by one;
//       writes every row's logits (fp32, len(ids) x vocab)
//   korat-llm <model> [options] gen <ids.json> <n_new> [batch]
//       greedy generation (batch copies of the prompt as concurrent sequences), prints tokens and speed
//   options: --config <config.json> --dense W[/A] --experts W[/A] --head W[/A] --slots N --ctx N --chunk N
//            --kv-tokens N (paged K / V pool size; default: the VRAM left)
//            --decode-chunk N (serve: prompt tokens per pass while sequences decode, default 512; 0 = --chunk)
//            --lossy LIST (opt-in speedups that change rounding, comma-separated: moe-bf16, gdn-fp16;
//                          runtime/sched/common.h Lossy)
//       W / A: bf16 f16 i8 fp8 i4
#include <cinttypes>
#include <cstdlib>
#include <chrono>
#include <thread>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <nlohmann/json.hpp>
#include "core/os.h"
#include "runtime/runtime.h"
#include "runtime/datapath/datapath.h"
#include "llm/model.h"
#include "llm/moe.h"
#include "llm/cpu.h"
#include "llm/serve.h"
#include "runtime/llm_ops.h"
#include <random>

using namespace korat;
using namespace korat::llm;
using json = nlohmann::json;

static WT parse_wt(const std::string& s) {
  if (s == "bf16") return WT::BF16;
  if (s == "f16" || s == "fp16") return WT::F16;
  if (s == "i8" || s == "int8") return WT::I8;
  if (s == "fp8") return WT::FP8;
  if (s == "i4" || s == "int4") return WT::I4;
  FAIL("bad type %s", s.c_str());
}
static StagePrec parse_prec(const std::string& s) {
  StagePrec p;
  auto sl = s.find('/');
  p.w = parse_wt(s.substr(0, sl));
  if (sl != std::string::npos) p.a = parse_wt(s.substr(sl + 1));
  else p.a = kern::dt_bits(*p.w) == 16 ? *p.w : WT::BF16;  // weight-only quantisation by default
  return p;
}
static std::vector<int> read_ids(const std::string& path) {
  std::ifstream f(path);
  if (!f) FAIL("cannot open %s", path.c_str());
  json j = json::parse(f);
  return j.get<std::vector<int>>();
}

// CPU expert kernels and PCIe copies on synthetic experts (H = 2048, I = 512): the MoE cost-model constants
static int bench_moe() {
  device_init();
  const int H = 2048, I = 512;
  CpuPool pool(8);
  std::mt19937 rng(1);
  const std::pair<WT, int> cfgs[] = {{WT::BF16, 0}, {WT::I8, 0}, {WT::FP8, 0}, {WT::I4, 0}, {WT::I4, 64}};
  for (auto [wt, gs] : cfgs) {
    const size_t rgu = (size_t)H * kern::dt_bits(wt) / 8, rdn = (size_t)I * kern::dt_bits(wt) / 8;
    const size_t wb = 2 * I * rgu + H * rdn;
    const size_t ngu = (size_t)2 * I * (gs ? H / gs : 1), ndn = (size_t)H * (gs ? I / gs : 1);
    const int NE = 64;  // distinct experts (cold caches)
    std::vector<uint8_t> w((size_t)NE * wb);
    for (auto& b : w) b = (uint8_t)(rng() & (wt == WT::BF16 ? 0x3f : 0xff));
    if (wt == WT::BF16)
      for (size_t i = 1; i < w.size(); i += 2) w[i] = 0x3c;  // finite bf16 values
    std::vector<float> sgu(NE * ngu, 0.01f), sdn(NE * ndn, 0.01f);  // per expert (g64 scales are 12% of the bytes)
    std::vector<bf16_t> x((size_t)64 * H, f2bf(0.5f)), h((size_t)64 * I);
    std::vector<float> y((size_t)64 * H);
    for (int n : {1, 2, 4, 8, 16, 32, 64}) {
      int reps = 0;
      Timer t;
      while (t.ms() < 400) {
        const uint8_t* e = w.data() + (size_t)(reps % NE) * wb;
        const float* s1 = kern::dt_quantized(wt) ? sgu.data() + (size_t)(reps % NE) * ngu : nullptr;
        const float* s2 = kern::dt_quantized(wt) ? sdn.data() + (size_t)(reps % NE) * ndn : nullptr;
        pool.run(I / 64, [&](int i) { cpu_swiglu(e, wt, s1, H, i * 64, i * 64 + 64, x.data(), H, n, h.data(), I, gs); });
        pool.run(H / 256, [&](int i) {
          cpu_matvec(e + 2 * I * rgu, wt, s2, I, i * 256, i * 256 + 256, h.data(), I, n, y.data(), H, gs);
        });
        reps++;
      }
      const double us = t.ms() * 1000 / reps;
      const double bytes = wb + (kern::dt_quantized(wt) ? 4.0 * (ngu + ndn) : 0.0);
      printf("cpu %-4s%s tokens %2d: %7.1f us/expert  %5.1f GB/s  %6.3f TFLOPS\n", kern::dt_name(wt), gs ? " g64" : "", n, us,
             bytes / us / 1e3, 6.0 * I * H * n / us / 1e6);
    }
    // pinned H2D of one expert blob
    void* hp = pinned_alloc(wb * 32);
    DBuf d(wb * 32);
    Timer t;
    int reps = 0;
    while (t.ms() < 300) {
      for (int i = 0; i < 32; i++)
        HIP_CHECK(hipMemcpyAsync(d.as<uint8_t>() + i * wb, (uint8_t*)hp + i * wb, wb, hipMemcpyHostToDevice, st_main()));
      korat::sync();
      reps++;
    }
    const double us = t.ms() * 1000 / reps / 32;
    printf("pcie %-4s %.2f MB: %.1f us/expert (%.1f GB/s)\n", kern::dt_name(wt), wb / 1e6, us, wb / us / 1e3);
    pinned_free(hp);
  }
  return 0;
}

// int4 g64 kernels against a double-precision reference on the dequantized weights: GPU GEMV (plain and SwiGLU
// rows), CPU matvec / SwiGLU
static int test_i4g() {
  device_init();
  const int N = 1024, K = 2048, T = 8, GS = 64;
  std::mt19937 rng(7);
  std::normal_distribution<float> nd(0.f, 0.02f);
  std::vector<bf16_t> w((size_t)N * K), x((size_t)T * K);
  for (auto& v : w) v = f2bf(nd(rng) * (1.f + 3.f * (rng() % 16 == 0)));
  for (auto& v : x) v = f2bf(nd(rng) * 50.f);
  DBuf dw = upload(w), dx = upload(x), dq((size_t)N * K / 2), ds((size_t)N * K / GS * 4), dd((size_t)N * K * 2);
  kern::quant_rows_g4(dw.as<bf16_t>(), N, K, GS, dq.as<uint8_t>(), ds.as<float>(), st_main());
  rt::dequant_rows_g4(dq.as<uint8_t>(), ds.as<float>(), N, K, GS, dd.as<bf16_t>(), st_main());
  std::vector<uint8_t> q((size_t)N * K / 2);
  std::vector<float> s((size_t)N * K / GS);
  std::vector<bf16_t> deq((size_t)N * K);
  d2h(q.data(), dq.get(), q.size());
  d2h(s.data(), ds.get(), s.size() * 4);
  d2h(deq.data(), dd.get(), deq.size() * 2);
  // reference from nibbles * scale (exact), and the bf16 dequant check
  std::vector<double> ref((size_t)T * N);
  double werr = 0, wmax = 0;
  for (int n = 0; n < N; n++)
    for (int k = 0; k < K; k++) {
      const int b = q[((size_t)n * K + k) / 2];
      const int v = k & 1 ? (int8_t)(b & 0xf0) >> 4 : (int8_t)(b << 4) >> 4;
      const double wv = (double)v * s[(size_t)n * (K / GS) + k / GS];
      werr = std::max(werr, std::fabs(wv - bf2f(w[(size_t)n * K + k])));
      wmax = std::max(wmax, (double)std::fabs(bf2f(w[(size_t)n * K + k])));
      if (std::fabs(bf2f(deq[(size_t)n * K + k]) - wv) > std::fabs(wv) * 0.004 + 1e-12) {
        printf("dequant mismatch at %d,%d\n", n, k);
        return 1;
      }
      for (int t = 0; t < T; t++) ref[(size_t)t * N + n] += wv * bf2f(x[(size_t)t * K + k]);
    }
  printf("quant: max |w - deq| %.4g (max |w| %.4g)\n", werr, wmax);
  auto cmp = [&](const char* name, const std::vector<float>& y, int rows) {
    double e = 0, m = 0;
    for (int t = 0; t < T; t++)
      for (int n = 0; n < rows; n++) {
        e = std::max(e, std::fabs(y[(size_t)t * rows + n] - ref[(size_t)t * N + n]));
        m = std::max(m, std::fabs(ref[(size_t)t * N + n]));
      }
    printf("%-14s max err %.3g (max |y| %.3g) %s\n", name, e, m, e < 1e-4 * m ? "ok" : "MISMATCH");
  };
  // GPU GEMV, plain
  kern::MoeEntry en{};
  en.w = dq.get();
  en.sw = ds.as<float>();
  en.n = T;
  for (int t = 0; t < T; t++) en.row[t] = en.out[t] = t;
  DBuf de = upload(std::vector<kern::MoeEntry>{en}), dy((size_t)T * N * 4);
  kern::moe_gemv(de.as<kern::MoeEntry>(), 1, dx.get(), K, kern::DT::I4, N, K, false, dy.get(), N, kern::OutMode::StoreF32,
                 st_main(), GS);
  std::vector<float> y((size_t)T * N);
  HIP_CHECK(hipGetLastError());
  d2h(y.data(), dy.get(), y.size() * 4);
  if (getenv("KORAT_TEST_VERBOSE"))
    for (int i : {0, 1, 2, 17, N - 1, N + 5, 7 * N + 3})
      printf("  y[%d] gpu %.6f ref %.6f\n", i, y[i], ref[i]);
  cmp("gpu gemv", y, N);
  // CPU matvec
  std::fill(y.begin(), y.end(), 0.f);
  cpu_matvec(q.data(), kern::DT::I4, s.data(), K, 0, N, x.data(), K, T, y.data(), N, GS);
  cmp("cpu matvec", y, N);
  // SwiGLU: rows grouped [16 gate | 16 up]
  std::vector<double> href((size_t)T * N / 2);
  for (int t = 0; t < T; t++)
    for (int f = 0; f < N / 2; f++) {
      const int rg = (f / 16) * 32 + f % 16;
      const double g = ref[(size_t)t * N + rg], u = ref[(size_t)t * N + rg + 16];
      href[(size_t)t * N / 2 + f] = g / (1 + std::exp(-g)) * u;
    }
  auto cmph = [&](const char* name, const std::vector<bf16_t>& h) {
    double e = 0, m = 0;
    for (size_t i = 0; i < h.size(); i++) {
      e = std::max(e, std::fabs(bf2f(h[i]) - href[i]));
      m = std::max(m, std::fabs(href[i]));
    }
    printf("%-14s max err %.3g (max |h| %.3g) %s\n", name, e, m, e < 8e-3 * m ? "ok" : "MISMATCH");
  };
  DBuf dh((size_t)T * N / 2 * 2);
  kern::moe_gemv(de.as<kern::MoeEntry>(), 1, dx.get(), K, kern::DT::I4, N, K, true, dh.get(), N / 2,
                 kern::OutMode::StoreBF16, st_main(), GS);
  std::vector<bf16_t> h((size_t)T * N / 2);
  d2h(h.data(), dh.get(), h.size() * 2);
  cmph("gpu swiglu", h);
  std::fill(h.begin(), h.end(), f2bf(0.f));
  cpu_swiglu(q.data(), kern::DT::I4, s.data(), K, 0, N / 2, x.data(), K, T, h.data(), N / 2, GS);
  cmph("cpu swiglu", h);
  return 0;
}

// Waits for the compute stream with a deadline (a hung kernel exits the process with a message instead of blocking)
static void wait_or_die(const char* what, double sec = 20) {
  Timer t;
  for (;;) {
    const hipError_t e = hipStreamQuery(st_main());
    if (e == hipSuccess) return;
    if (e != hipErrorNotReady) {
      fprintf(stderr, "GPU error after %s: %s\n", what, hipGetErrorString(e));
      fflush(stderr);
      std::_Exit(4);
    }
    if (t.ms() > sec * 1000) {
      fprintf(stderr, "GPU still busy %.0f s after %s: hang\n", sec, what);
      fflush(stderr);
      std::_Exit(3);
    }
    std::this_thread::sleep_for(std::chrono::microseconds(500));
  }
}

// int4 g64 experts through the prefill path of the MoE (dequantize to bf16 in batches of 16, grouped GEMMs for
// gate/up SwiGLU and down) with small and odd row counts, against a double-precision reference
static int test_gemmg() {
  device_init();
  const int H = 2048, I = 512, GS = 64, BATCH = 16;
  const std::vector<int> Ms = {1, 1, 2, 3, 5, 7, 8, 9, 16, 23, 24, 31, 33, 63, 64, 65, 100, 130};
  const int G = (int)Ms.size();
  int tot = 0;
  for (int m : Ms) tot += m;
  std::mt19937 rng(11);
  std::normal_distribution<float> nd(0.f, 0.02f);
  std::vector<DBuf> qgu, sgu, qdn, sdn;
  for (int g = 0; g < G; g++) {
    std::vector<bf16_t> w((size_t)3 * I * H);
    for (auto& v : w) v = f2bf(nd(rng));
    DBuf dw = upload(w);
    qgu.emplace_back((size_t)2 * I * H / 2);
    sgu.emplace_back((size_t)2 * I * (H / GS) * 4);
    qdn.emplace_back((size_t)H * I / 2);
    sdn.emplace_back((size_t)H * (I / GS) * 4);
    kern::quant_rows_g4(dw.as<bf16_t>(), 2 * I, H, GS, qgu[g].as<uint8_t>(), sgu[g].as<float>(), st_main());
    kern::quant_rows_g4(dw.as<bf16_t>() + (size_t)2 * I * H, H, I, GS, qdn[g].as<uint8_t>(), sdn[g].as<float>(), st_main());
    wait_or_die("quant");
  }
  std::vector<bf16_t> x((size_t)tot * H);
  for (auto& v : x) v = f2bf(nd(rng) * 50.f);
  DBuf xg = upload(x), hg((size_t)tot * I * 2), yg((size_t)tot * H * 4);
  const size_t ebf = (size_t)3 * I * H;
  DBuf deq((size_t)BATCH * ebf * 2, false), all((size_t)G * ebf * 2);
  int64_t off = 0;
  for (int g0 = 0; g0 < G; g0 += BATCH) {
    const int g1 = std::min(G, g0 + BATCH);
    std::vector<kern::GemmProb> pg, pd;
    int tg = 0, td = 0;
    for (int g = g0; g < g1; g++) {
      bf16_t* d = deq.as<bf16_t>() + (size_t)(g - g0) * ebf;
      rt::dequant_rows_g4(qgu[g].as<uint8_t>(), sgu[g].as<float>(), 2 * I, H, GS, d, st_main());
      rt::dequant_rows_g4(qdn[g].as<uint8_t>(), sdn[g].as<float>(), H, I, GS, d + (size_t)2 * I * H, st_main());
      HIP_CHECK(hipMemcpyAsync(all.as<bf16_t>() + (size_t)g * ebf, d, ebf * 2, hipMemcpyDeviceToDevice, st_main()));
      const int n = Ms[g];
      pg.push_back({xg.as<bf16_t>() + off * H, d, nullptr, hg.as<bf16_t>() + off * I, n, tg});
      pd.push_back({hg.as<bf16_t>() + off * I, d + (size_t)2 * I * H, nullptr, yg.as<float>() + off * H, n, td});
      tg += rt::gemm_grouped_tiles(n, 2 * I);
      td += rt::gemm_grouped_tiles(n, H);
      off += n;
    }
    wait_or_die("dequant");
    DBuf dpg = upload(pg), dpd = upload(pd);
    kern::GemmA a{};
    a.xt = kern::DT::BF16; a.ldx = H; a.wt = kern::DT::BF16; a.ldw = H; a.N = 2 * I; a.K = H;
    kern::GemmOut og;
    og.ldo = I;
    rt::gemm_grouped(a, dpg.as<kern::GemmProb>(), (int)pg.size(), tg, true, og, st_main());
    wait_or_die("gate/up grouped GEMM");
    kern::GemmA b{};
    b.xt = kern::DT::BF16; b.ldx = I; b.wt = kern::DT::BF16; b.ldw = I; b.N = H; b.K = I;
    kern::GemmOut od;
    od.ldo = H; od.mode = kern::OutMode::StoreF32;
    rt::gemm_grouped(b, dpd.as<kern::GemmProb>(), (int)pd.size(), td, false, od, st_main());
    wait_or_die("down grouped GEMM");
    printf("batch %d..%d: %d problems, %d + %d tiles ok\n", g0, g1 - 1, g1 - g0, tg, td);
  }
  std::vector<bf16_t> W((size_t)G * ebf), h((size_t)tot * I);
  std::vector<float> y((size_t)tot * H);
  d2h(W.data(), all.get(), W.size() * 2);
  d2h(h.data(), hg.get(), h.size() * 2);
  d2h(y.data(), yg.get(), y.size() * 4);
  double eh = 0, mh = 0, ey = 0, my = 0;
  int worst_g = -1;
  off = 0;
  for (int g = 0; g < G; g++) {
    const bf16_t* wg = W.data() + (size_t)g * ebf;
    const bf16_t* wd = wg + (size_t)2 * I * H;
    for (int m = 0; m < Ms[g]; m++, off++) {
      const bf16_t* xr = x.data() + off * H;
      for (int f = 0; f < I; f++) {
        const int rg = (f / 16) * 32 + f % 16;
        double gs = 0, us = 0;
        for (int k = 0; k < H; k++) {
          gs += (double)bf2f(wg[(size_t)rg * H + k]) * bf2f(xr[k]);
          us += (double)bf2f(wg[(size_t)(rg + 16) * H + k]) * bf2f(xr[k]);
        }
        const double r = gs / (1 + std::exp(-gs)) * us, e = std::fabs(bf2f(h[off * I + f]) - r);
        if (e > eh) { eh = e; worst_g = g; }
        mh = std::max(mh, std::fabs(r));
      }
      for (int n = 0; n < H; n++) {  // down from the GPU's bf16 hidden row
        double s = 0;
        for (int k = 0; k < I; k++) s += (double)bf2f(wd[(size_t)n * I + k]) * bf2f(h[off * I + k]);
        ey = std::max(ey, std::fabs(y[off * H + n] - s));
        my = std::max(my, std::fabs(s));
      }
    }
  }
  printf("swiglu  max err %.3g (max |h| %.3g, worst expert %d M=%d) %s\n", eh, mh, worst_g, worst_g >= 0 ? Ms[worst_g] : 0,
         eh < 8e-3 * mh ? "ok" : "MISMATCH");
  printf("down    max err %.3g (max |y| %.3g) %s\n", ey, my, ey < 1e-4 * my ? "ok" : "MISMATCH");
  return 0;
}


// ---- kernel checks against fp64 references ----
static double fp8_val(uint8_t b) {  // OCP e4m3fn
  const int sg = b >> 7, e = (b >> 3) & 15, m = b & 7;
  double v = e == 0 ? std::ldexp((double)m, -9) : std::ldexp(1.0 + m / 8.0, e - 7);
  if (e == 15 && m == 7) v = NAN;
  return sg ? -v : v;
}

// test-gemv8: W8A8 fp8 GEMV (decode) and the WMMA GEMM against sums of the same quantised values
static int test_gemv8() {
  device_init();
  std::mt19937 rng(5);
  std::normal_distribution<float> nd(0.f, 1.f);
  int bad = 0;
  for (auto [N, K] : std::vector<std::pair<int, int>>{{4096, 4096}, {2048, 12288}, {1024, 4096}}) {
    for (int M : {1, 3, 8}) {
      std::vector<bf16_t> w((size_t)N * K), x((size_t)M * K);
      for (auto& v : w) v = f2bf(nd(rng) * 0.02f * (rng() % 64 == 0 ? 6.f : 1.f));
      for (int k = 0; k < K; k++) {
        const float ch = k % 97 == 0 ? 20.f : 1.f;  // outlier channels
        for (int m = 0; m < M; m++) x[(size_t)m * K + k] = f2bf(nd(rng) * ch);
      }
      DBuf dw = upload(w), dx = upload(x), wq((size_t)N * K), ws((size_t)N * 4), xq((size_t)M * K), xs((size_t)M * 4);
      kern::quant_weight_rows(dw.as<bf16_t>(), N, K, 0, kern::DT::FP8, wq.get(), ws.as<float>(), st_main());
      kern::QuantArgs qa;
      qa.x = dx.get(); qa.ldx = K; qa.M = M; qa.K = K; qa.pro = kern::Pro::BF16; qa.group = 0;
      qa.q = xq.get(); qa.ldq = K; qa.qt = kern::DT::FP8; qa.sq = xs.as<float>();
      kern::quant_rows(qa, st_main());
      DBuf o1((size_t)M * N * 4), o2((size_t)M * N * 4);
      kern::GemvA g;
      g.x = xq.get(); g.ldx = K; g.xt = kern::DT::FP8; g.sx = xs.as<float>();
      g.w = wq.get(); g.ldw = K; g.wt = kern::DT::FP8; g.sw = ws.as<float>();
      g.M = M; g.N = N; g.K = K; g.out = o1.get(); g.ldo = N; g.mode = kern::OutMode::StoreF32;
      kern::gemv(g, st_main());
      kern::GemmOut go;
      go.out = o2.get(); go.ldo = N; go.mode = kern::OutMode::StoreF32;
      rt::gemm(kern::GemmA{xq.get(), K, kern::DT::FP8, xs.as<float>(), wq.get(), K, kern::DT::FP8, ws.as<float>(), M, N, K}, go, st_main());
      auto hw = download<uint8_t>(wq.get(), (size_t)N * K);
      auto hx = download<uint8_t>(xq.get(), (size_t)M * K);
      auto hsw = download<float>(ws.get(), N), hsx = download<float>(xs.get(), M);
      auto r1 = download<float>(o1.get(), (size_t)M * N), r2 = download<float>(o2.get(), (size_t)M * N);
      double e1 = 0, e2 = 0, mx = 0;
      std::vector<double> xv((size_t)M * K);
      for (size_t i = 0; i < xv.size(); i++) xv[i] = fp8_val(hx[i]);
      for (int n = 0; n < N; n++) {
        const uint8_t* wr = &hw[(size_t)n * K];
        for (int m = 0; m < M; m++) {
          double acc = 0;
          for (int k = 0; k < K; k++) acc += xv[(size_t)m * K + k] * fp8_val(wr[k]);
          const double ref = acc * hsx[m] * hsw[n];
          mx = std::max(mx, std::fabs(ref));
          e1 = std::max(e1, std::fabs(r1[(size_t)m * N + n] - ref));
          e2 = std::max(e2, std::fabs(r2[(size_t)m * N + n] - ref));
        }
      }
      const bool ok = e1 < 1e-5 * mx * std::sqrt((double)K);
      bad += !ok;
      printf("N %5d K %5d M %d: max |ref| %.4g  gemv err %.3g  gemm err %.3g %s\n", N, K, M, mx, e1, e2, ok ? "ok" : "MISMATCH");
    }
  }
  return bad ? 1 : 0;
}

// test-skinny: batched-decode linears (gemm_skinny, M 5-64) against the GEMV run 8 rows at a time, every type pair and
// output mode (int8 x int8 must match exactly except the add mode's rounding; float sums differ only in order)
static int test_skinny() {
  using kern::DT;
  device_init();
  std::mt19937 rng(11);
  std::normal_distribution<float> nd(0.f, 1.f);
  auto fp8_ok = [&]() { uint8_t b; do b = (uint8_t)rng(); while ((b & 0x7f) == 0x7f); return b; };
  auto f16 = [](float v) { _Float16 h = (_Float16)v; uint16_t u; memcpy(&u, &h, 2); return u; };
  auto gen = [&](DT t, size_t n, std::vector<uint8_t>& out) {
    const int b = kern::dt_bits(t);
    out.resize(n * b / 8);
    for (size_t i = 0; i < out.size(); i += (b >= 16 ? 2 : 1)) {
      if (t == DT::BF16) { bf16_t v = f2bf(nd(rng) * 0.05f); memcpy(&out[i], &v, 2); }
      else if (t == DT::F16) { uint16_t v = f16(nd(rng) * 0.05f); memcpy(&out[i], &v, 2); }
      else if (t == DT::FP8) out[i] = fp8_ok();
      else out[i] = (uint8_t)rng();
    }
  };
  struct Pair { DT x, w; };
  int bad = 0;
  for (Pair pr : std::vector<Pair>{{DT::BF16, DT::BF16}, {DT::BF16, DT::I8}, {DT::BF16, DT::FP8}, {DT::BF16, DT::I4},
                                   {DT::F16, DT::F16}, {DT::I8, DT::I8}, {DT::FP8, DT::FP8}}) {
    for (auto [N, K] : std::vector<std::pair<int, int>>{{1024, 4096}, {512, 12288}, {96, 2048}}) {
      std::vector<uint8_t> hw, hx;
      gen(pr.w, (size_t)N * K, hw);
      std::vector<float> sw(N), sx(64);
      for (auto& v : sw) v = 0.001f + 0.01f * (rng() % 1000) / 1000.f;
      for (auto& v : sx) v = 0.01f + 0.1f * (rng() % 1000) / 1000.f;
      DBuf dw = upload(hw), dsw = upload(sw), dsx = upload(sx);
      for (int M : {5, 8, 9, 16, 17, 32, 33, 40, 64}) {
        gen(pr.x, (size_t)M * K, hx);
        DBuf dx = upload(hx);
        for (int mode = 0; mode < 4; mode++) {
          const bool sg = mode == 3;
          const int No = sg ? N / 2 : N;
          const size_t ob = (size_t)M * No * 4;
          DBuf o1(ob), o2(ob);
          std::vector<float> init((size_t)M * No, 0.5f);
          if (mode == 2) {
            HIP_CHECK(hipMemcpy(o1.get(), init.data(), ob, hipMemcpyHostToDevice));
            HIP_CHECK(hipMemcpy(o2.get(), init.data(), ob, hipMemcpyHostToDevice));
          }
          kern::GemvA g;
          g.xt = pr.x; g.sx = dsx.as<float>(); g.ldx = K;
          g.w = dw.get(); g.ldw = K; g.wt = pr.w; g.sw = dsw.as<float>();
          g.N = N; g.K = K; g.ldo = No; g.swiglu = sg;
          g.mode = mode == 0 ? kern::OutMode::StoreBF16 : mode == 1 ? kern::OutMode::StoreF32 : kern::OutMode::AddF32;
          const size_t ob1 = (mode == 0 || sg) ? 2 : 4, xrb = (size_t)K * kern::dt_bits(pr.x) / 8;
          for (int m0 = 0; m0 < M; m0 += 8) {  // reference: GEMV on 8-row slices
            kern::GemvA s = g;
            s.x = (const uint8_t*)dx.get() + m0 * xrb;
            s.sx = dsx.as<float>() + m0;
            s.M = std::min(8, M - m0);
            s.out = (uint8_t*)o1.get() + (size_t)m0 * No * ob1;
            kern::gemv(s, st_main());
          }
          g.x = dx.get(); g.M = M; g.out = o2.get();
          kern::gemm_skinny(g, st_main());
          for (int ms = 1; ms <= 3; ms++) {  // the other block shapes (kern::gemm_skinny): the same bytes
            DBuf o3(ob);
            if (mode == 2) HIP_CHECK(hipMemcpy(o3.get(), init.data(), ob, hipMemcpyHostToDevice));
            kern::GemvA h = g;
            h.out = o3.get();
            kern::gemm_skinny(h, st_main(), ms);
            HIP_CHECK(hipStreamSynchronize(st_main()));
            const size_t nb = (size_t)M * No * ob1;
            const auto b2 = download<uint8_t>(o2.get(), nb), b3 = download<uint8_t>(o3.get(), nb);
            if (memcmp(b2.data(), b3.data(), nb)) {
              printf("x %d w %d N %5d K %5d M %2d mode %d: block shape %d differs\n", (int)pr.x, (int)pr.w, N, K, M, mode,
                     ms);
              bad++;
            }
          }
          HIP_CHECK(hipStreamSynchronize(st_main()));
          std::vector<float> r1((size_t)M * No), r2((size_t)M * No);
          if (ob1 == 2) {
            auto a1 = download<bf16_t>(o1.get(), r1.size()), a2 = download<bf16_t>(o2.get(), r2.size());
            for (size_t i = 0; i < r1.size(); i++) { r1[i] = bf2f(a1[i]); r2[i] = bf2f(a2[i]); }
          } else {
            r1 = download<float>(o1.get(), r1.size());
            r2 = download<float>(o2.get(), r2.size());
          }
          double mx = 0, err = 0;
          int64_t diff = 0;
          for (size_t i = 0; i < r1.size(); i++) {
            mx = std::max(mx, (double)std::fabs(r1[i]));
            const double e = std::fabs((double)r1[i] - r2[i]);
            err = std::max(err, ob1 == 2 ? e / (std::fabs(r1[i]) + 1e-3 * mx + 1e-30) : e);
            diff += r1[i] != r2[i];
          }
          const bool exact = pr.x == DT::I8 && mode != 2;  // (out += v: fma contraction may differ by an ulp)
          const bool ok = std::isfinite(err) && (exact ? diff == 0 : ob1 == 2 ? err <= 1.6e-2 : err <= 1e-4 * mx);
          bad += !ok;
          if (!ok || (M == 17 && mode == 1))
            printf("x %d w %d N %5d K %5d M %2d mode %d: max |ref| %.4g  err %.3g  differing %" PRId64 " / %zu %s\n", (int)pr.x,
                   (int)pr.w, N, K, M, mode, mx, err, diff, r1.size(), ok ? "ok" : "MISMATCH");
        }
      }
    }
  }
  // MoE entries (moe_skinny) against moe_gemv on 8-row entries: experts of 3-64 gathered rows, in one launch at 64 row
  // tiles and in launches grouped by size (each against the reference)
  for (DT wt : {DT::BF16, DT::I8, DT::FP8}) {
    for (int pass = 0; pass < 2; pass++) {  // 0: gate_up SwiGLU -> bf16, 1: down -> f32
      const bool sg = pass == 0;
      const int N = sg ? 1024 : 2048, K = sg ? 2048 : 512, No = sg ? N / 2 : N, T = 80;
      const std::vector<int> ns = {9, 16, 17, 33, 64, 3, 40};
      int P = 0;
      for (int n : ns) P += n;
      std::vector<uint8_t> hx;
      gen(DT::BF16, (size_t)T * K, hx);
      DBuf dx = upload(hx);
      std::vector<DBuf> dws, dss;
      std::vector<kern::MoeSkEntry> sk;
      std::vector<kern::MoeEntry> ref;
      int p = 0;
      for (size_t e = 0; e < ns.size(); e++) {
        std::vector<uint8_t> hw;
        gen(wt, (size_t)N * K, hw);
        std::vector<float> sw(N);
        for (auto& v : sw) v = 0.001f + 0.01f * (rng() % 1000) / 1000.f;
        dws.push_back(upload(hw));
        dss.push_back(upload(sw));
        kern::MoeSkEntry s{};
        s.w = dws.back().get(); s.sw = dss.back().as<float>(); s.n = ns[e];
        for (int i = 0; i < ns[e]; i++) { s.row[i] = (int)(rng() % T); s.out[i] = p++; }
        sk.push_back(s);
        for (int i0 = 0; i0 < s.n; i0 += 8) {
          kern::MoeEntry r{};
          r.w = s.w; r.sw = s.sw; r.n = std::min(8, s.n - i0);
          for (int i = 0; i < r.n; i++) { r.row[i] = s.row[i0 + i]; r.out[i] = s.out[i0 + i]; }
          ref.push_back(r);
        }
      }
      const size_t eb = sg ? 2 : 4, ob = (size_t)P * No * eb;
      const auto mode = sg ? kern::OutMode::StoreBF16 : kern::OutMode::StoreF32;
      DBuf o1(ob), o2(ob), o3(ob), dref = upload(ref), dsk = upload(sk);
      kern::moe_gemv(dref.as<kern::MoeEntry>(), (int)ref.size(), dx.get(), K, wt, N, K, sg, o1.get(), No, mode, st_main());
      kern::moe_skinny(dsk.as<kern::MoeSkEntry>(), (int)sk.size(), 64, dx.as<bf16_t>(), K, wt, N, K, sg, o2.get(), No,
                       mode, st_main());
      std::vector<kern::MoeSkEntry> by[3];
      for (auto& s : sk) by[s.n <= 16 ? 0 : s.n <= 32 ? 1 : 2].push_back(s);
      std::vector<DBuf> dby;
      for (int cl = 0; cl < 3; cl++) {
        dby.push_back(upload(by[cl]));
        kern::moe_skinny(dby.back().as<kern::MoeSkEntry>(), (int)by[cl].size(), 16 << cl, dx.as<bf16_t>(), K, wt, N, K,
                         sg, o3.get(), No, mode, st_main());
      }
      HIP_CHECK(hipStreamSynchronize(st_main()));
      auto get = [&](DBuf& o) {
        std::vector<float> r((size_t)P * No);
        if (sg) {
          auto a = download<bf16_t>(o.get(), r.size());
          for (size_t i = 0; i < r.size(); i++) r[i] = bf2f(a[i]);
        } else {
          r = download<float>(o.get(), r.size());
        }
        return r;
      };
      const auto r1 = get(o1), r2 = get(o2), r3 = get(o3);
      double mx = 0, e2 = 0, e3 = 0;
      for (size_t i = 0; i < r1.size(); i++) mx = std::max(mx, (double)std::fabs(r1[i]));
      for (size_t i = 0; i < r1.size(); i++) {
        const double d = sg ? 1.0 / (std::fabs(r1[i]) + 1e-3 * mx + 1e-30) : 1.0;
        e2 = std::max(e2, std::fabs((double)r1[i] - r2[i]) * d);
        e3 = std::max(e3, std::fabs((double)r1[i] - r3[i]) * d);
      }
      const double tol = sg ? 1.6e-2 : 1e-4 * mx;
      // (grouped launches split K over more waves for <= 32 rows: same tolerance, not the same bits)
      const bool ok = std::isfinite(e2) && std::isfinite(e3) && e2 <= tol && e3 <= tol;
      bad += !ok;
      printf("moe w %d %s N %d K %d rows %d: max |ref| %.4g  err %.3g / grouped %.3g  %s\n", (int)wt,
             sg ? "swiglu" : "f32", N, K, P, mx, e2, e3, ok ? "ok" : "MISMATCH");
    }
  }
  printf("%s\n", bad ? "FAILED" : "all ok");
  return bad ? 1 : 0;
}

// test-attn: paged prefill attention (attn_prefill) and the gathered generic flash kernel against an fp64 reference
static int test_attn() {
  device_init();
  constexpr int D = 256, P = kern::KV_PAGE;
  std::mt19937 rng(9);
  std::normal_distribution<float> nd(0.f, 1.f);
  int bad = 0;
  struct Case { int heads, kvh, start, n; float qs; };
  for (const Case& cs : std::vector<Case>{{16, 4, 0, 200, 1.f}, {16, 4, 1000, 130, 1.f}, {16, 4, 453, 37, 4.f},
                                         {16, 4, 2048, 64, 8.f}, {24, 4, 700, 90, 2.f}, {16, 2, 300, 50, 2.f},
                                         {12, 4, 333, 77, 2.f}}) {
    const int L = cs.start + cs.n, np = (L + P - 1) / P, kvts = cs.kvh * D, nq = cs.heads * D, G = cs.heads / cs.kvh;
    const int pool = np + 5, maxp = np + 2;
    std::vector<int> perm(pool);
    for (int i = 0; i < pool; i++) perm[i] = i;
    std::shuffle(perm.begin(), perm.end(), rng);
    // logical K / V [L][kvh][D]
    std::vector<bf16_t> K((size_t)L * kvts), V((size_t)L * kvts), Q((size_t)cs.n * nq);
    for (auto& v : K) v = f2bf(nd(rng));
    for (auto& v : V) v = f2bf(nd(rng));
    for (auto& v : Q) v = f2bf(nd(rng) * cs.qs);
    std::vector<bf16_t> kp((size_t)pool * kvts * P, f2bf(0.f)), vp((size_t)pool * kvts * P, f2bf(0.f));
    for (int j = 0; j < L; j++)
      for (int h = 0; h < cs.kvh; h++)
        for (int d = 0; d < D; d++) {
          const size_t pb = ((size_t)perm[j / P] * cs.kvh + h) * P * D;
          kp[pb + kern::kv_k_at(j % P, d)] = K[((size_t)j * cs.kvh + h) * D + d];
          vp[pb + kern::kv_v_at(j % P, d)] = V[((size_t)j * cs.kvh + h) * D + d];
        }
    std::vector<int> tab(maxp, 0);
    for (int i = 0; i < np; i++) tab[i] = perm[i];
    DBuf dk = upload(kp), dv = upload(vp), dt = upload(tab), dq = upload(Q);
    DBuf o1((size_t)cs.n * nq * 2), o2((size_t)cs.n * nq * 2);
    kern::KvPages kv;
    kv.k = dk.as<bf16_t>(); kv.v = dv.as<bf16_t>(); kv.ptab = dt.as<int>(); kv.maxp = maxp; kv.kv_heads = cs.kvh;
    const float scale = 1.f / 16.f;
    kern::AttnPreA ap;
    ap.q = dq.as<bf16_t>(); ap.ldq = nq; ap.kv = kv; ap.slot = 0; ap.start = cs.start; ap.n = cs.n; ap.heads = cs.heads;
    ap.scale = scale; ap.out = o1.as<bf16_t>(); ap.ldo = nq;
    hipMemsetAsync(o1.get(), 0xff, (size_t)cs.n * nq * 2, st_main());  // NaN: every output row must be written
    rt::attn_prefill(ap, st_main());
    {  // the ring kernel (default) must give pre3's bits
      DBuf o3((size_t)cs.n * nq * 2);
      hipMemsetAsync(o3.get(), 0xff, (size_t)cs.n * nq * 2, st_main());
      kern::AttnPreA a3 = ap;
      a3.out = o3.as<bf16_t>(); a3.kernel = 3;
      rt::attn_prefill(a3, st_main());
      const bool same = download<bf16_t>(o3.get(), (size_t)cs.n * nq) == download<bf16_t>(o1.get(), (size_t)cs.n * nq);
      printf("  ring vs pre3: %s\n", same ? "identical" : "DIFFERENT");
      if (!same) bad++;
    }
    {  // output gate inside the kernel = the separate sigmoid_gate pass, bit for bit (gate rows of stride 2 nq)
      std::vector<bf16_t> G((size_t)cs.n * 2 * nq);
      for (auto& v : G) v = f2bf(nd(rng) * 2.f);
      DBuf dg = upload(G), og((size_t)cs.n * nq * 2), os((size_t)cs.n * nq * 2);
      kern::AttnPreA g2 = ap;
      g2.out = og.as<bf16_t>(); g2.gate = dg.as<bf16_t>() + 64; g2.ldg = int64_t(2) * nq; g2.ghs = int64_t(2) * D;
      rt::attn_prefill(g2, st_main());
      hipMemcpyAsync(os.get(), o1.get(), (size_t)cs.n * nq * 2, hipMemcpyDeviceToDevice, st_main());
      kern::sigmoid_gate(os.as<bf16_t>(), nq, dg.as<bf16_t>() + 64, int64_t(2) * nq, int64_t(2) * D, cs.n, cs.heads, D, st_main());
      const bool same = download<bf16_t>(og.get(), (size_t)cs.n * nq) == download<bf16_t>(os.get(), (size_t)cs.n * nq);
      printf("  fused output gate: %s\n", same ? "identical" : "DIFFERENT");
      if (!same) bad++;
    }
    DBuf kg((size_t)L * kvts * 2), vg((size_t)L * kvts * 2);
    kern::kv_gather(kv, 0, L, kg.as<bf16_t>(), vg.as<bf16_t>(), st_main());
    std::vector<int> hi(cs.n);
    for (int i = 0; i < cs.n; i++) hi[i] = cs.start + i + 1;
    DBuf dhi = upload(hi);
    kern::AttnArgs at;
    at.q = dq.as<bf16_t>(); at.q_ts = nq; at.q_hs = D;
    at.ka = kg.as<bf16_t>(); at.va = vg.as<bf16_t>(); at.a_ts = kvts; at.a_hs = D; at.lenA = L;
    at.kb = at.ka; at.vb = at.va; at.b_ts = kvts; at.b_hs = D; at.lenB = 0;
    at.o = o2.as<bf16_t>(); at.o_ts = nq; at.o_hs = D;
    at.Mq = cs.n; at.heads = cs.heads; at.heads_per_kv = G; at.d = D; at.scale = scale; at.kv_hi = dhi.as<int>();
    rt::attention(at, st_main());
    auto g1 = download<bf16_t>(o1.get(), (size_t)cs.n * nq), g2 = download<bf16_t>(o2.get(), (size_t)cs.n * nq);
    // gathered copy must equal the logical K / V
    auto hk = download<bf16_t>(kg.get(), (size_t)L * kvts), hv = download<bf16_t>(vg.get(), (size_t)L * kvts);
    if (hk != K || hv != V) { printf("kv_gather mismatch\n"); bad++; }
    double e1 = 0, e2 = 0, s1 = 0, s2 = 0, mx = 0;
    int64_t cnt = 0;
    std::vector<double> sc(L), o(D);
    for (int i = 0; i < cs.n; i++)
      for (int h = 0; h < cs.heads; h++) {
        const int kh = h / G, len = cs.start + i + 1;
        double m = -1e300;
        for (int j = 0; j < len; j++) {
          double a = 0;
          for (int d = 0; d < D; d++)
            a += (double)bf2f(Q[(size_t)i * nq + h * D + d]) * bf2f(K[((size_t)j * cs.kvh + kh) * D + d]);
          sc[j] = a * scale;
          m = std::max(m, sc[j]);
        }
        double den = 0;
        std::fill(o.begin(), o.end(), 0.0);
        for (int j = 0; j < len; j++) {
          const double p = std::exp(sc[j] - m);
          den += p;
          for (int d = 0; d < D; d++) o[d] += p * bf2f(V[((size_t)j * cs.kvh + kh) * D + d]);
        }
        for (int d = 0; d < D; d++) {
          const double r = o[d] / den;
          const size_t idx = (size_t)i * nq + h * D + d;
          const double a1 = std::fabs(bf2f(g1[idx]) - r), a2 = std::fabs(bf2f(g2[idx]) - r);
          e1 = std::max(e1, a1); e2 = std::max(e2, a2); s1 += a1; s2 += a2; cnt++;
          mx = std::max(mx, std::fabs(r));
        }
      }
    const bool ok = e1 <= std::max(2.0 * e2, 0.02 * mx) && std::isfinite(e1);
    bad += !ok;
    printf("heads %2d/%d start %5d n %4d q x%.0f: max |ref| %.3f  paged err max %.4g mean %.3g | gathered err max %.4g mean %.3g %s\n",
           cs.heads, cs.kvh, cs.start, cs.n, cs.qs, mx, e1, s1 / cnt, e2, s2 / cnt, ok ? "ok" : "MISMATCH");
  }
  return bad ? 1 : 0;
}

// test-attn-dec: paged decode attention (WMMA kernel) and the per-key kernel (forced through an identity kv_idx list)
// against an fp64 reference; several items with shuffled pages and partial last pages
static int test_attn_dec() {
  device_init();
  constexpr int D = 256, P = kern::KV_PAGE;
  std::mt19937 rng(11);
  std::normal_distribution<float> nd(0.f, 1.f);
  int bad = 0;
  struct Case { int heads, kvh; std::vector<int> lens; float qs; };
  for (const Case& cs : std::vector<Case>{{16, 4, {1}, 1.f}, {16, 4, {64}, 1.f}, {16, 4, {65}, 4.f}, {16, 4, {1000, 4097, 30}, 2.f},
                                         {24, 4, {700, 3000}, 2.f}, {16, 2, {130, 2000, 5, 64, 129, 9000}, 8.f},
                                         {16, 4, {40000}, 1.f}, {16, 4, std::vector<int>(32, 2100), 2.f}}) {
    const int items = (int)cs.lens.size(), kvts = cs.kvh * D, nq = cs.heads * D, G = cs.heads / cs.kvh;
    int maxl = 0, totp = 0;
    for (int l : cs.lens) { maxl = std::max(maxl, l); totp += (l + P - 1) / P; }
    const int maxp = (maxl + P - 1) / P + 1, pool = totp + 3;
    std::vector<int> perm(pool);
    for (int i = 0; i < pool; i++) perm[i] = i;
    std::shuffle(perm.begin(), perm.end(), rng);
    std::vector<bf16_t> kp((size_t)pool * kvts * P), vp((size_t)pool * kvts * P), Q((size_t)items * nq);
    for (auto& v : kp) v = f2bf(nd(rng));
    for (auto& v : vp) v = f2bf(nd(rng));
    for (auto& v : Q) v = f2bf(nd(rng) * cs.qs);
    std::vector<int> tab((size_t)items * maxp, 0), slot(items), idx((size_t)items * maxl, 0);
    int used = 0;
    for (int i = 0; i < items; i++) {
      slot[i] = i;
      for (int p = 0; p < (cs.lens[i] + P - 1) / P; p++) tab[(size_t)i * maxp + p] = perm[used++];
      for (int j = 0; j < cs.lens[i]; j++) idx[(size_t)i * maxl + j] = j;
    }
    DBuf dk = upload(kp), dv = upload(vp), dt = upload(tab), dq = upload(Q), ds = upload(slot), dl = upload(cs.lens),
         di = upload(idx);
    DBuf o1((size_t)items * nq * 2), o2((size_t)items * nq * 2), scr(rt::attn_decode_scratch(items, cs.heads, maxl, cs.kvh));
    kern::AttnDecA a;
    a.q = dq.as<bf16_t>(); a.ldq = nq;
    a.kv.k = dk.as<bf16_t>(); a.kv.v = dv.as<bf16_t>(); a.kv.ptab = dt.as<int>(); a.kv.maxp = maxp; a.kv.kv_heads = cs.kvh;
    a.slot = ds.as<int>(); a.len = dl.as<int>(); a.items = items; a.heads = cs.heads; a.kv_heads = cs.kvh; a.max_len = maxl;
    a.scale = 1.f / 16.f; a.out = o1.as<bf16_t>(); a.ldo = nq; a.scratch = scr.as<float>();
    rt::attn_decode(a, st_main());
    kern::AttnDecA b = a;
    b.out = o2.as<bf16_t>(); b.kv_idx = di.as<int>(); b.kv_ld = maxl;
    rt::attn_decode(b, st_main());
    {  // in-kernel split merge (AttnDecA::sync) must give the separate merge kernel's bits, also on a second launch
      DBuf sy((size_t)items * cs.kvh * 4), o3((size_t)items * nq * 2);
      sy.zero();
      kern::AttnDecA c3 = a;
      c3.out = o3.as<bf16_t>(); c3.sync = sy.as<int>();
      bool same = true;
      for (int rep = 0; rep < 2; rep++) {
        hipMemsetAsync(o3.get(), 0xff, (size_t)items * nq * 2, st_main());
        rt::attn_decode(c3, st_main());
        same = same && download<bf16_t>(o3.get(), (size_t)items * nq) == download<bf16_t>(o1.get(), (size_t)items * nq);
      }
      const bool zeroed = download<int>(sy.get(), (size_t)items * cs.kvh) == std::vector<int>((size_t)items * cs.kvh, 0);
      printf("  in-kernel merge: %s, counters %s\n", same ? "identical" : "DIFFERENT", zeroed ? "zero" : "NOT ZERO");
      if (!same || !zeroed) bad++;
      // output gate in both merge paths = the separate sigmoid_gate pass
      std::vector<bf16_t> G((size_t)items * 2 * nq);
      for (auto& v : G) v = f2bf(nd(rng) * 2.f);
      DBuf dg = upload(G), os((size_t)items * nq * 2), o4((size_t)items * nq * 2);
      hipMemcpyAsync(os.get(), o1.get(), (size_t)items * nq * 2, hipMemcpyDeviceToDevice, st_main());
      kern::sigmoid_gate(os.as<bf16_t>(), nq, dg.as<bf16_t>() + 32, int64_t(2) * nq, int64_t(2) * D, items, cs.heads, D, st_main());
      const auto ref = download<bf16_t>(os.get(), (size_t)items * nq);
      kern::AttnDecA g3 = c3, g4 = a;
      g3.gate = g4.gate = dg.as<bf16_t>() + 32; g3.ldg = g4.ldg = int64_t(2) * nq; g3.ghs = g4.ghs = int64_t(2) * D;
      g4.out = o4.as<bf16_t>();
      rt::attn_decode(g3, st_main());
      rt::attn_decode(g4, st_main());
      const bool s3 = download<bf16_t>(o3.get(), (size_t)items * nq) == ref, s4 = download<bf16_t>(o4.get(), (size_t)items * nq) == ref;
      printf("  fused output gate: in-kernel merge %s, merge kernel %s\n", s3 ? "identical" : "DIFFERENT", s4 ? "identical" : "DIFFERENT");
      if (!s3 || !s4) bad++;
    }
    auto g1 = download<bf16_t>(o1.get(), (size_t)items * nq), g2 = download<bf16_t>(o2.get(), (size_t)items * nq);
    double e1 = 0, e2 = 0, s1 = 0, s2 = 0, mx = 0;
    int64_t cnt = 0;
    std::vector<double> sc(maxl), o(D);
    for (int it = 0; it < items; it++)
      for (int h = 0; h < cs.heads; h++) {
        const int kh = h / G, len = cs.lens[it];
        auto kat = [&](int j, int d) { const size_t pg = tab[(size_t)it * maxp + j / P];
                                       return bf2f(kp[(pg * cs.kvh + kh) * P * D + kern::kv_k_at(j % P, d)]); };
        auto vat = [&](int j, int d) { const size_t pg = tab[(size_t)it * maxp + j / P];
                                       return bf2f(vp[(pg * cs.kvh + kh) * P * D + kern::kv_v_at(j % P, d)]); };
        double m = -1e300;
        for (int j = 0; j < len; j++) {
          double acc = 0;
          for (int d = 0; d < D; d++) acc += (double)bf2f(Q[(size_t)it * nq + h * D + d]) * kat(j, d);
          sc[j] = acc / 16.0;
          m = std::max(m, sc[j]);
        }
        double den = 0;
        std::fill(o.begin(), o.end(), 0.0);
        for (int j = 0; j < len; j++) {
          const double p = std::exp(sc[j] - m);
          den += p;
          for (int d = 0; d < D; d++) o[d] += p * vat(j, d);
        }
        for (int d = 0; d < D; d++) {
          const double r = o[d] / den;
          const size_t k = (size_t)it * nq + h * D + d;
          const double a1 = std::fabs(bf2f(g1[k]) - r), a2 = std::fabs(bf2f(g2[k]) - r);
          e1 = std::max(e1, a1); e2 = std::max(e2, a2); s1 += a1; s2 += a2; cnt++;
          mx = std::max(mx, std::fabs(r));
        }
      }
    const bool ok = e1 <= std::max(2.0 * e2, 0.02 * mx) && std::isfinite(e1);
    bad += !ok;
    printf("heads %2d/%d items %2d max len %5d q x%.0f: max |ref| %.3f  wmma err max %.4g mean %.3g | per-key err max %.4g mean %.3g %s\n",
           cs.heads, cs.kvh, items, maxl, cs.qs, mx, e1, s1 / cnt, e2, s2 / cnt, ok ? "ok" : "MISMATCH");
  }
  return bad ? 1 : 0;
}

// test-topk: the multi-workgroup top-K against the one-block kernel (identical values and indices, same order) on
// random rows with bf16-rounded ties, masked rows (-inf), equal rows (candidate overflow -> fallback), NaN / +-0, and
// the vocabulary sizes in use; then times both
static int test_topk() {
  device_init();
  std::mt19937 rng(11);
  std::normal_distribution<float> nd(0.f, 1.f);
  int bad = 0;
  struct Case { int V, R, K, kind; };
  const std::vector<Case> cases = {
      {248320, 1, 256, 0}, {248320, 4, 256, 0}, {248320, 3, 1, 0}, {248320, 2, 1024, 0}, {248320, 2, 20, 1},
      {151936, 5, 256, 0}, {4096, 2, 256, 0}, {4097, 3, 300, 0}, {1000, 2, 1000, 0}, {100, 1, 7, 0},
      {248320, 2, 256, 2}, {248320, 2, 1024, 3}, {248320, 1, 256, 4}, {65536, 3, 512, 5}, {248320, 17, 256, 0}};
  for (const auto& c : cases) {
    const int64_t ld = c.V + (c.kind == 1 ? 3 : 0);
    std::vector<float> x((size_t)c.R * ld, 0.f);
    for (int r = 0; r < c.R; r++)
      for (int i = 0; i < c.V; i++) {
        float v = bf2f(f2bf(nd(rng) * 3.f + (rng() % 5000 == 0 ? 12.f : 0.f)));  // ties from bf16 rounding
        if (c.kind == 2) v = 1.5f;                                               // one value: overflow
        if (c.kind == 3) v = i % 997 == 0 ? v : -INFINITY;                        // masked: T = -inf
        if (c.kind == 4) v = i % 3 == 0 ? 0.f : (i % 3 == 1 ? -0.f : (i % 1001 == 0 ? NAN : v));
        if (c.kind == 5) v = (float)(i % 50);                                     // heavy ties, 1311 per value
        x[(size_t)r * ld + i] = v;
      }
    DBuf dx = upload(x), v1((size_t)c.R * c.K * 4), i1((size_t)c.R * c.K * 4), v2((size_t)c.R * c.K * 4),
        i2((size_t)c.R * c.K * 4), sc(std::max<size_t>(4, kern::topk_scratch_bytes(c.R, c.V)));
    hipMemsetAsync(v2.get(), 0xff, v2.size(), st_main());
    hipMemsetAsync(i2.get(), 0xff, i2.size(), st_main());
    kern::topk_rows_ref(dx.as<float>(), ld, c.R, c.V, c.K, v1.as<float>(), i1.as<int>(), st_main());
    kern::topk_rows(dx.as<float>(), ld, c.R, c.V, c.K, v2.as<float>(), i2.as<int>(), sc.get(), st_main());
    auto a1 = download<uint32_t>(v1.get(), (size_t)c.R * c.K), a2 = download<uint32_t>(v2.get(), (size_t)c.R * c.K);
    auto b1 = download<int>(i1.get(), (size_t)c.R * c.K), b2 = download<int>(i2.get(), (size_t)c.R * c.K);
    const bool ok = a1 == a2 && b1 == b2;
    bad += !ok;
    hipEvent_t e0, e1;
    hipEventCreate(&e0);
    hipEventCreate(&e1);
    float t1 = 0, t2 = 0;
    for (int rep = 0; rep < 2; rep++) {
      hipEventRecord(e0, st_main());
      for (int k = 0; k < 20; k++)
        kern::topk_rows_ref(dx.as<float>(), ld, c.R, c.V, c.K, v1.as<float>(), i1.as<int>(), st_main());
      hipEventRecord(e1, st_main());
      hipEventSynchronize(e1);
      hipEventElapsedTime(&t1, e0, e1);
      hipEventRecord(e0, st_main());
      for (int k = 0; k < 20; k++)
        kern::topk_rows(dx.as<float>(), ld, c.R, c.V, c.K, v2.as<float>(), i2.as<int>(), sc.get(), st_main());
      hipEventRecord(e1, st_main());
      hipEventSynchronize(e1);
      hipEventElapsedTime(&t2, e0, e1);
    }
    printf("V %6d R %2d K %4d kind %d: %s  one-block %8.1f us  multi %7.1f us\n", c.V, c.R, c.K, c.kind,
           ok ? "identical" : "MISMATCH", t1 * 1e3f / 20, t2 * 1e3f / 20);
    if (!ok)
      for (size_t j = 0; j < a1.size(); j++)
        if (a1[j] != a2[j] || b1[j] != b2[j]) {
          printf("  first diff at %zu: ref %08x @%d  new %08x @%d\n", j, a1[j], b1[j], a2[j], b2[j]);
          break;
        }
  }
  return bad ? 1 : 0;
}

// test-seg: the persistent segments' row prologue (arch/llm_seg.hip) against k_quant (M = 1, q = null):
// identical xr / xo bits for every prologue kind, rotation group and the row lengths in use
static int test_seg() {
  device_init();
  std::mt19937 rng(getenv("KORAT_TEST_SEED") ? atoi(getenv("KORAT_TEST_SEED")) : 5);
  std::normal_distribution<float> nd(0.f, 1.f);
  int bad = 0;
  for (kern::Pro pro : {kern::Pro::BF16, kern::Pro::F32, kern::Pro::RMSNormW})
    for (int g : {0, 16, 64, 256})
      for (int K : {256, 2816, 4096, 5120, 12288, 16384}) {
        std::vector<float> xf(K), vec(K);
        std::vector<uint16_t> xb(K);
        for (int i = 0; i < K; i++) {
          xf[i] = nd(rng) * (rng() % 97 == 0 ? 40.f : 2.f);
          xb[i] = f2bf(xf[i]);
          vec[i] = 1.f + 0.3f * nd(rng);
        }
        DBuf dx = pro == kern::Pro::BF16 ? upload(xb) : upload(xf), dv = upload(vec);
        DBuf r1((size_t)K * 2), r2((size_t)K * 2), o1((size_t)K * 2), o2((size_t)K * 2);
        kern::QuantArgs a;
        a.x = dx.get(); a.ldx = K; a.M = 1; a.K = K; a.pro = pro; a.vec = dv.as<float>(); a.eps = 1e-6f; a.group = g;
        a.xr = r1.as<bf16_t>(); a.ldxr = K; a.xo = o1.as<bf16_t>(); a.ldxo = K;
        if (!kern::seg_quant_ok(a)) continue;
        hipMemsetAsync(r2.get(), 0xff, r2.size(), st_main());
        hipMemsetAsync(o2.get(), 0xff, o2.size(), st_main());
        kern::quant_rows(a, st_main());
        kern::QuantArgs b = a;
        b.xr = r2.as<bf16_t>(); b.xo = o2.as<bf16_t>();
        kern::seg_row_test(b, st_main());
        auto h1 = download<uint16_t>(r1.get(), K), h2 = download<uint16_t>(r2.get(), K);
        auto p1 = download<uint16_t>(o1.get(), K), p2 = download<uint16_t>(o2.get(), K);
        const bool ok = h1 == h2 && p1 == p2;
        bad += !ok;
        int first = -1;
        for (int i = 0; i < K && first < 0; i++)
          if (h1[i] != h2[i] || p1[i] != p2[i]) first = i;
        if (!ok || getenv("KORAT_TEST_V"))
          printf("pro %d group %3d K %5d: %s", (int)pro, g, K, ok ? "identical\n" : "MISMATCH");
        if (!ok) {
          int nd = 0;
          for (int i = 0; i < K; i++) nd += h1[i] != h2[i] || p1[i] != p2[i];
          printf(" %d elements, first at %d: xr %04x / %04x  xo %04x / %04x\n", nd, first, h1[first], h2[first], p1[first],
                 p2[first]);
          const int t0 = first / 16 * 16;
          printf("  in :");
          for (int i = 0; i < 16; i++) {
            uint32_t u;
            const float f = pro == kern::Pro::BF16 ? bf2f(xb[t0 + i]) : xf[t0 + i];
            memcpy(&u, &f, 4);
            printf(" %08x", u);
          }
          printf("\n  vec:");
          for (int i = 0; i < 16; i++) {
            uint32_t u;
            memcpy(&u, &vec[t0 + i], 4);
            printf(" %08x", u);
          }
          printf("\n  xr1:");
          for (int i = 0; i < 16; i++) printf(" %04x", h1[t0 + i]);
          printf("\n  xr2:");
          for (int i = 0; i < 16; i++) printf(" %04x", h2[t0 + i]);
          printf("\n");
        }
      }
  printf("test-seg: %s\n", bad ? "FAILED" : "all identical");
  return bad ? 1 : 0;
}

// test-gdn-dec: the GDN decode paths (0 prep + per-head update, 1 / 2 / 3 fused one launch at 32 / 64 / 128 columns a
// block) give the same output, recurrent state and conv state bits; rows in permuted slots; times per path
static int test_gdn_dec() {
  device_init();
  std::mt19937 rng(5);
  std::normal_distribution<float> nd(0.f, 1.f);
  int bad = 0;
  struct Case { int M, nk, nv; };
  const std::vector<Case> cases = {{1, 16, 32}, {2, 16, 32}, {3, 16, 48}, {1, 16, 48}, {8, 16, 32}, {5, 16, 64},
                                   {32, 16, 32}, {17, 16, 48}};
  for (const auto& c : cases) {
    const int dk = 128, dv = 128, KD = c.nk * dk, VD = c.nv * dv, C = 2 * KD + VD, S = c.M + 3;
    auto rb = [&](size_t n, float sc, float mu = 0.f) {
      std::vector<uint16_t> v(n);
      for (auto& x : v) x = f2bf(nd(rng) * sc + mu);
      return v;
    };
    auto rf = [&](size_t n, float sc, float mu = 0.f) {
      std::vector<float> v(n);
      for (auto& x : v) x = nd(rng) * sc + mu;
      return v;
    };
    const int64_t ldm = C + VD + 8, ldab = 2 * c.nv + 4;
    DBuf mz = upload(rb((size_t)c.M * ldm, 1.f)), ab = upload(rb((size_t)c.M * ldab, 1.f));
    DBuf cw = upload(rf((size_t)C * 4, 0.3f)), al = upload(rf(c.nv, 0.5f)), dtb = upload(rf(c.nv, 0.5f)),
         nw = upload(rf(dv, 0.1f, 1.f));
    const auto conv0 = rf((size_t)S * 3 * C, 0.1f), rec0 = rf((size_t)S * c.nv * dk * dv, 0.01f);
    std::vector<int> perm(S);
    for (int i = 0; i < S; i++) perm[i] = i;
    std::shuffle(perm.begin(), perm.end(), rng);
    std::vector<int> slot(perm.begin(), perm.begin() + c.M);
    DBuf dslot = upload(slot);
    DBuf sync((size_t)c.M * (c.nv + c.nk) * 4), scr(kern::gdn_decode_scratch(c.M, c.nk, c.nv, dk, dv));
    hipMemsetAsync(sync.get(), 0, sync.size(), st_main());
    constexpr int NP = 4;  // 0 prep + scan, 1 / 2 / 3 fused at 32 / 64 / 128 columns a block
    std::vector<uint16_t> out[NP];
    std::vector<uint32_t> rec[NP], cst[NP];
    float ms[NP] = {};
    for (int p = 0; p < NP; p++) {
      DBuf conv = upload(conv0), recs = upload(rec0), o((size_t)c.M * VD * 2);
      kern::GdnDecA g;
      g.mixed = mz.as<bf16_t>(); g.ldm = ldm; g.ab = ab.as<bf16_t>(); g.ldab = ldab;
      g.z = mz.as<bf16_t>() + C; g.ldz = ldm;
      g.conv_w = cw.as<float>(); g.A_log = al.as<float>(); g.dt_bias = dtb.as<float>(); g.norm_w = nw.as<float>();
      g.conv_state = conv.as<float>(); g.conv_stride = 3L * C;
      g.rec_state = recs.as<float>(); g.rec_stride = (int64_t)c.nv * dk * dv;
      g.slot = dslot.as<int>(); g.M = c.M; g.nk = c.nk; g.nv = c.nv; g.dk = dk; g.dv = dv; g.eps = 1e-6f;
      g.gate_sigmoid = c.nv == 64;
      g.scratch = scr.as<float>(); g.out = o.as<bf16_t>(); g.ldo = VD;
      g.sync = p ? sync.as<int>() : nullptr;
      kern::gdn_decode(g, p, st_main());
      out[p] = download<uint16_t>(o.get(), (size_t)c.M * VD);
      rec[p] = download<uint32_t>(recs.get(), rec0.size());
      cst[p] = download<uint32_t>(conv.get(), conv0.size());
      // time: repeated steps on the same buffers (the states keep evolving)
      hipEvent_t e0, e1;
      hipEventCreate(&e0);
      hipEventCreate(&e1);
      for (int k = 0; k < 20; k++) kern::gdn_decode(g, p, st_main());
      hipEventRecord(e0, st_main());
      for (int k = 0; k < 200; k++) kern::gdn_decode(g, p, st_main());
      hipEventRecord(e1, st_main());
      hipEventSynchronize(e1);
      hipEventElapsedTime(&ms[p], e0, e1);
      ms[p] /= 200;
      hipEventDestroy(e0);
      hipEventDestroy(e1);
    }
    auto sync_left = download<int>(sync.get(), (size_t)c.M * (c.nv + c.nk));
    bool zero = true;
    for (int v : sync_left) zero &= v == 0;
    // every path must give path 0's bits (the engine picks a path by batch size: a sequence's bits may not depend
    // on how many sequences share its step)
    int cb = 0;
    for (int p = 1; p < NP; p++) {
      const bool ok = out[p] == out[0] && rec[p] == rec[0] && cst[p] == cst[0];
      cb += !ok;
      if (!ok) {
        size_t no = 0, nr = 0, nc = 0;
        for (size_t i = 0; i < out[0].size(); i++) no += out[p][i] != out[0][i];
        for (size_t i = 0; i < rec[0].size(); i++) nr += rec[p][i] != rec[0][i];
        for (size_t i = 0; i < cst[0].size(); i++) nc += cst[p][i] != cst[0][i];
        printf("M %2d nk %d nv %d path %d vs 0: MISMATCH out %zu rec %zu conv %zu\n", c.M, c.nk, c.nv, p, no, nr, nc);
      }
    }
    bad += cb + !zero;
    printf("M %2d nk %d nv %2d: paths 1-3 vs 0 %s, counters %s; us per step:", c.M, c.nk, c.nv,
           cb ? "SOME DIFFER" : "identical", zero ? "zero" : "LEFT SET");
    for (int p = 0; p < NP; p++) printf(" %.2f", ms[p] * 1e3);
    printf("\n");
  }
  printf("test-gdn-dec: %s\n", bad ? "FAILED" : "all identical");
  return bad ? 1 : 0;
}

// test-moe-act: MoE experts with quantised activations (int8 x int8 | int4, fp8 x fp8 | int4, int4 x int4) on the three
// expert paths (GEMV entries of <= 8 rows, skinny entries grouped by row tiles, the grouped GEMM with gathered input /
// scattered output rows) against an fp64 sum of the same codes; with integer activations the paths must agree bit for
// bit. Pass 0: gate / up (SwiGLU -> bf16, input rows gathered from token rows), pass 1: down (f32, rows in slot order,
// outputs scattered).
static int test_moe_act() {
  using kern::DT;
  device_init();
  std::mt19937 rng(17);
  auto code = [&](DT t) -> uint8_t {
    uint8_t b;
    do b = (uint8_t)rng(); while (t == DT::FP8 && (b & 0x7f) == 0x7f);
    return b;
  };
  auto val = [](DT t, const uint8_t* row, int k) -> double {
    if (t == DT::I8) return (double)(int8_t)row[k];
    if (t == DT::FP8) return fp8_val(row[k]);
    const int nb = (row[k / 2] >> (k % 2 * 4)) & 15;
    return (double)(nb >= 8 ? nb - 16 : nb);
  };
  int bad = 0;
  // quant_rows of rows <= 512 wide, one wave a row (wave_rows) against the 256-thread kernel: the same codes; a
  // scale may differ by an ulp (the rotation's sums are ordered by the compiler under fast math), reported not failed
  int wdq = 0, wds = 0;
  for (DT qt : {DT::I8, DT::FP8, DT::I4})
    for (int g : {0, 16, 64, 256})
      for (int K : {256, 384, 512}) {
        if (g && K % g) continue;
        const int M = 333;
        std::normal_distribution<float> nd(0.f, 1.f);
        std::vector<bf16_t> x((size_t)M * K);
        for (auto& v : x) v = f2bf(nd(rng) * (rng() % 50 == 0 ? 30.f : 1.f));
        DBuf dx = upload(x), xo((size_t)M * K * 2);
        DBuf q[2] = {DBuf((size_t)M * K), DBuf((size_t)M * K)}, sq[2] = {DBuf((size_t)M * 4), DBuf((size_t)M * 4)};
        for (int i = 0; i < 2; i++) {
          kern::QuantArgs a;
          a.x = dx.get(); a.ldx = K; a.M = M; a.K = K; a.pro = kern::Pro::BF16; a.group = g;
          a.q = q[i].get(); a.ldq = K; a.qt = qt; a.sq = sq[i].as<float>();
          if (i) { a.xo = xo.as<bf16_t>(); a.ldxo = K; }
          a.wave_rows = !i;
          kern::quant_rows(a, st_main());
        }
        HIP_CHECK(hipStreamSynchronize(st_main()));
        const size_t qb = (size_t)M * K * kern::dt_bits(qt) / 8;
        const auto q0 = download<uint8_t>(q[0].get(), qb), q1 = download<uint8_t>(q[1].get(), qb);
        const auto s0 = download<float>(sq[0].get(), M), s1 = download<float>(sq[1].get(), M);
        int dq = 0, ds = 0;
        for (size_t i = 0; i < qb; i++) dq += q0[i] != q1[i];
        for (int i = 0; i < M; i++) {
          ds += memcmp(&s0[i], &s1[i], 4) != 0;
          if (std::fabs(s0[i] / s1[i] - 1.f) > 3e-7f) dq++;  // more than an ulp: wrong
        }
        wdq += dq;
        wds += ds;
      }
  printf("quant_rows wave_rows: codes differing %d, scales differing by an ulp %d %s\n", wdq, wds, wdq ? "MISMATCH" : "ok");
  bad += wdq != 0;
  {  // time: the MoE SwiGLU rows at T 2048 (16384 rows of 512), 256-thread kernel (xo forced) vs one wave a row
    const int M = 16384, K = 512;
    DBuf dx((size_t)M * K * 2), xo((size_t)M * K * 2), q((size_t)M * K), sq((size_t)M * 4);
    HIP_CHECK(hipMemset(dx.get(), 0x3c, (size_t)M * K * 2));
    hipEvent_t e0, e1;
    HIP_CHECK(hipEventCreate(&e0)); HIP_CHECK(hipEventCreate(&e1));
    for (int i = 0; i < 2; i++) {
      kern::QuantArgs a;
      a.x = dx.get(); a.ldx = K; a.M = M; a.K = K; a.pro = kern::Pro::BF16; a.group = 256;
      a.q = q.get(); a.ldq = K; a.qt = DT::I8; a.sq = sq.as<float>();
      if (i) { a.xo = xo.as<bf16_t>(); a.ldxo = K; }
      a.wave_rows = !i;
      for (int w = 0; w < 5; w++) kern::quant_rows(a, st_main());
      HIP_CHECK(hipEventRecord(e0, st_main()));
      for (int w = 0; w < 50; w++) kern::quant_rows(a, st_main());
      HIP_CHECK(hipEventRecord(e1, st_main()));
      HIP_CHECK(hipEventSynchronize(e1));
      float ms = 0;
      HIP_CHECK(hipEventElapsedTime(&ms, e0, e1));
      printf("quant_rows %d x %d: %s %.1f us\n", M, K, i ? "256-thread (+ bf16 copy)" : "one wave a row", ms * 1e3f / 50);
    }
  }
  struct Pair { DT x, w; };
  const std::vector<int> ns = {1, 3, 8, 9, 16, 17, 33, 64, 65, 130, 2, 40};
  for (Pair pr : std::vector<Pair>{{DT::I8, DT::I8}, {DT::I8, DT::I4}, {DT::FP8, DT::FP8}, {DT::FP8, DT::I4}, {DT::I4, DT::I4}}) {
    const bool ia = pr.x != DT::FP8;
    for (int pass = 0; pass < 2; pass++) {
      const bool sg = pass == 0;
      const int N = sg ? 1024 : 2048, K = sg ? 2048 : 512, No = sg ? N / 2 : N;
      int P = 0;
      for (int n : ns) P += n;
      const int T = sg ? 97 : P;  // source rows: tokens (gathered) or slots (in order)
      const size_t xrb = (size_t)K * kern::dt_bits(pr.x) / 8, wrb = (size_t)K * kern::dt_bits(pr.w) / 8;
      std::vector<uint8_t> hx((size_t)T * xrb);
      for (auto& b : hx) b = code(pr.x);
      std::vector<float> sx(T);
      for (auto& v : sx) v = 0.01f + 0.1f * (rng() % 1000) / 1000.f;
      DBuf dx = upload(hx), dsx = upload(sx);
      std::vector<int> perm(P);
      for (int i = 0; i < P; i++) perm[i] = i;
      std::shuffle(perm.begin(), perm.end(), rng);
      struct Ex { std::vector<uint8_t> w; std::vector<float> sw; DBuf dw, dsw; std::vector<int> rows, outs; };
      std::vector<Ex> ex(ns.size());
      int p = 0;
      for (size_t e = 0; e < ns.size(); e++) {
        Ex& x = ex[e];
        x.w.resize((size_t)N * wrb);
        for (auto& b : x.w) b = code(pr.w);
        x.sw.resize(N);
        for (auto& v : x.sw) v = 0.001f + 0.01f * (rng() % 1000) / 1000.f;
        x.dw = upload(x.w);
        x.dsw = upload(x.sw);
        for (int i = 0; i < ns[e]; i++, p++) {
          x.rows.push_back(sg ? (int)(rng() % T) : p);
          x.outs.push_back(sg ? p : perm[p]);
        }
      }
      const auto mode = sg ? kern::OutMode::StoreBF16 : kern::OutMode::StoreF32;
      const size_t ob = (size_t)P * No * (sg ? 2 : 4);
      DBuf o[3] = {DBuf(ob), DBuf(ob), DBuf(ob)};
      for (auto& b : o) HIP_CHECK(hipMemsetAsync(b.get(), 0xff, ob, st_main()));
      // GEMV entries
      std::vector<kern::MoeEntry> ge;
      for (auto& x : ex)
        for (size_t i0 = 0; i0 < x.rows.size(); i0 += 8) {
          kern::MoeEntry r{};
          r.w = x.dw.get(); r.sw = x.dsw.as<float>(); r.n = (int)std::min<size_t>(8, x.rows.size() - i0);
          for (int i = 0; i < r.n; i++) { r.row[i] = x.rows[i0 + i]; r.out[i] = x.outs[i0 + i]; }
          ge.push_back(r);
        }
      DBuf dge = upload(ge);
      kern::moe_gemv(dge.as<kern::MoeEntry>(), (int)ge.size(), dx.get(), K, pr.w, N, K, sg, o[0].get(), No, mode, st_main(), 0,
                     pr.x, dsx.as<float>());
      // skinny entries (experts of <= 64 rows) by row tiles; the rest through the GEMV so every row is written
      std::vector<kern::MoeSkEntry> by[3];
      std::vector<kern::MoeEntry> rest;
      for (auto& x : ex) {
        const int n = (int)x.rows.size();
        if (n > kern::kSkinnyMaxM) {
          for (int i0 = 0; i0 < n; i0 += 8) {
            kern::MoeEntry r{};
            r.w = x.dw.get(); r.sw = x.dsw.as<float>(); r.n = std::min(8, n - i0);
            for (int i = 0; i < r.n; i++) { r.row[i] = x.rows[i0 + i]; r.out[i] = x.outs[i0 + i]; }
            rest.push_back(r);
          }
          continue;
        }
        kern::MoeSkEntry s{};
        s.w = x.dw.get(); s.sw = x.dsw.as<float>(); s.n = n;
        for (int i = 0; i < n; i++) { s.row[i] = x.rows[i]; s.out[i] = x.outs[i]; }
        by[n <= 16 ? 0 : n <= 32 ? 1 : 2].push_back(s);
      }
      std::vector<DBuf> dby;
      for (int cl = 0; cl < 3; cl++) {
        if (by[cl].empty()) continue;
        dby.push_back(upload(by[cl]));
        kern::moe_skinny(dby.back().as<kern::MoeSkEntry>(), (int)by[cl].size(), 16 << cl, dx.get(), K, pr.w, N, K, sg,
                         o[1].get(), No, mode, st_main(), pr.x, dsx.as<float>());
      }
      DBuf drest = upload(rest);
      kern::moe_gemv(drest.as<kern::MoeEntry>(), (int)rest.size(), dx.get(), K, pr.w, N, K, sg, o[1].get(), No, mode, st_main(),
                     0, pr.x, dsx.as<float>());
      // grouped GEMM: gate / up gathers its rows (xrow) and writes in order (here: outs are in order); down reads rows in
      // order (x + off, sx + off) and scatters (orow)
      std::vector<int> rows, outs;
      for (auto& x : ex) {
        rows.insert(rows.end(), x.rows.begin(), x.rows.end());
        outs.insert(outs.end(), x.outs.begin(), x.outs.end());
      }
      DBuf drows = upload(rows), douts = upload(outs);
      std::vector<kern::GemmProb> pg;
      int tiles = 0, off = 0;
      for (auto& x : ex) {
        const int n = (int)x.rows.size();
        kern::GemmProb q{};
        q.w = x.dw.get(); q.sw = x.dsw.as<float>(); q.M = n; q.t0 = tiles;
        if (sg) {
          q.x = dx.get(); q.xrow = drows.as<int>() + off; q.sx = dsx.as<float>();
          q.out = o[2].as<bf16_t>() + (size_t)off * No;
        } else {
          q.x = dx.as<uint8_t>() + (size_t)off * xrb; q.sx = dsx.as<float>() + off;
          q.out = o[2].get(); q.orow = douts.as<int>() + off;
        }
        pg.push_back(q);
        tiles += rt::gemm_grouped_tiles(n, N, pr.x);
        off += n;
      }
      DBuf dpg = upload(pg);
      kern::GemmA a{};
      a.xt = pr.x; a.ldx = K; a.wt = pr.w; a.ldw = K; a.N = N; a.K = K;
      kern::GemmOut og;
      og.ldo = No; og.mode = mode;
      rt::gemm_grouped(a, dpg.as<kern::GemmProb>(), (int)pg.size(), tiles, sg, og, st_main());
      HIP_CHECK(hipStreamSynchronize(st_main()));
      if (pr.x == pr.w) {  // same-type pairs: the asm K loop and the compiled one give the same bytes (stores, not adds)
        const auto b0 = download<uint8_t>(o[2].get(), ob);
        sched::gemm_set_asm_override(sched::gemm_use_asm() ? 0 : 1);
        rt::gemm_grouped(a, dpg.as<kern::GemmProb>(), (int)pg.size(), tiles, sg, og, st_main());
        HIP_CHECK(hipStreamSynchronize(st_main()));
        sched::gemm_set_asm_override(-1);
        const auto b1 = download<uint8_t>(o[2].get(), ob);
        const bool same = !memcmp(b0.data(), b1.data(), ob);
        printf("x %-5s w %-5s %s grouped GEMM asm K loop vs compiled: %s\n", kern::dt_name(pr.x), kern::dt_name(pr.w),
               sg ? "swiglu" : "f32   ", same ? "identical" : "DIFFERENT");
        bad += !same;
      }
      std::vector<float> r[3];
      for (int i = 0; i < 3; i++) {
        r[i].resize((size_t)P * No);
        if (sg) {
          auto b = download<bf16_t>(o[i].get(), r[i].size());
          for (size_t j = 0; j < b.size(); j++) r[i][j] = bf2f(b[j]);
        } else {
          r[i] = download<float>(o[i].get(), r[i].size());
        }
      }
      // fp64 reference
      std::vector<double> ref((size_t)P * No);
      double mx = 0;
      for (auto& x : ex)
        for (size_t i = 0; i < x.rows.size(); i++) {
          const uint8_t* xr = &hx[(size_t)x.rows[i] * xrb];
          std::vector<double> xv(K);
          for (int k = 0; k < K; k++) xv[k] = val(pr.x, xr, k);
          auto dot = [&](int n) {
            const uint8_t* wr = &x.w[(size_t)n * wrb];
            double acc = 0;
            for (int k = 0; k < K; k++) acc += xv[k] * val(pr.w, wr, k);
            return acc * sx[x.rows[i]] * x.sw[n];
          };
          for (int f = 0; f < No; f++) {
            double v;
            if (sg) {
              const int rg = (f / 16) * 32 + f % 16;
              const double g = dot(rg), u = dot(rg + 16);
              v = g / (1 + std::exp(-g)) * u;
            } else {
              v = dot(f);
            }
            ref[(size_t)x.outs[i] * No + f] = v;
            mx = std::max(mx, std::fabs(v));
          }
        }
      double err[3] = {};
      for (int i = 0; i < 3; i++)
        for (size_t j = 0; j < ref.size(); j++) {
          const double d = sg ? 1.0 / (std::fabs(ref[j]) + 1e-3 * mx) : 1.0 / mx;
          const double e = std::fabs(r[i][j] - ref[j]) * d;
          err[i] = std::isfinite(r[i][j]) ? std::max(err[i], e) : INFINITY;
        }
      int64_t d01 = 0, d02 = 0;
      for (size_t j = 0; j < ref.size(); j++) {
        d01 += memcmp(&r[0][j], &r[1][j], 4) != 0;
        d02 += memcmp(&r[0][j], &r[2][j], 4) != 0;
      }
      // bf16 outputs: one rounding (plus silu's) relative; f32: sums exact (integer) or fp32 sums of up to K products
      const double tol = sg ? 1e-2 : (ia ? 1e-6 : 1e-5);
      const bool ok = err[0] <= tol && err[1] <= tol && err[2] <= tol && (!ia || (d01 == 0 && d02 == 0));
      bad += !ok;
      printf("x %-5s w %-5s %-6s N %4d K %4d rows %d: max |ref| %.4g  err gemv %.3g skinny %.3g gemm %.3g  "
             "bits differ skinny %" PRId64 " gemm %" PRId64 "  %s\n",
             kern::dt_name(pr.x), kern::dt_name(pr.w), sg ? "swiglu" : "f32", N, K, P, mx, err[0], err[1], err[2], d01, d02,
             ok ? "ok" : "MISMATCH");
    }
  }
  // opt-in bf16 expert outputs (sched::lossy().moe_bf16): the bf16 combine on bf16 rows = the fp32 combine on the
  // same values widened (same per-column sum order), CPU rows (sel) from b in both
  {
    const int M = 37, k = 8, N = 2048, P = M * k;
    std::normal_distribution<float> nd(0.f, 1.f);
    std::vector<bf16_t> yb((size_t)P * N);
    std::vector<float> yf((size_t)P * N), yc((size_t)P * N), w(P), o0((size_t)M * N);
    std::vector<uint8_t> sel(P);
    for (size_t i = 0; i < yb.size(); i++) {
      yb[i] = f2bf(nd(rng));
      yf[i] = bf2f(yb[i]);
      yc[i] = nd(rng);
    }
    for (int p = 0; p < P; p++) { w[p] = nd(rng) * 0.3f; sel[p] = rng() % 5 == 0; }
    for (auto& v : o0) v = nd(rng);
    DBuf dyb(yb.size() * 2), dyf(yf.size() * 4), dyc(yc.size() * 4), dw(P * 4), dsel(P), da((size_t)M * N * 4), db((size_t)M * N * 4);
    HIP_CHECK(hipMemcpy(dyb.get(), yb.data(), yb.size() * 2, hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(dyf.get(), yf.data(), yf.size() * 4, hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(dyc.get(), yc.data(), yc.size() * 4, hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(dw.get(), w.data(), P * 4, hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(dsel.get(), sel.data(), P, hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(da.get(), o0.data(), o0.size() * 4, hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(db.get(), o0.data(), o0.size() * 4, hipMemcpyHostToDevice));
    kern::moe_combine2(dyf.as<float>(), dyc.as<float>(), dsel.as<uint8_t>(), N, dw.as<float>(), M, k, N, da.as<float>(), N, nullptr);
    kern::moe_combine2(dyb.as<bf16_t>(), dyc.as<float>(), dsel.as<uint8_t>(), N, dw.as<float>(), M, k, N, db.as<float>(), N, nullptr);
    std::vector<float> ra(o0.size()), rb(o0.size());
    HIP_CHECK(hipMemcpy(ra.data(), da.get(), ra.size() * 4, hipMemcpyDeviceToHost));
    HIP_CHECK(hipMemcpy(rb.data(), db.get(), rb.size() * 4, hipMemcpyDeviceToHost));
    const bool same = memcmp(ra.data(), rb.data(), ra.size() * 4) == 0;
    bad += !same;
    printf("moe_combine2 bf16 rows vs fp32 rows of the same values: %s\n", same ? "identical" : "MISMATCH");
  }
  printf("test-moe-act: %s\n", bad ? "FAILED" : "all ok");
  return bad ? 1 : 0;
}

int main(int argc, char** argv) {
  korat::os::init();
  try {
    if (argc >= 2 && !strcmp(argv[1], "test-seg")) return test_seg();
    if (argc >= 2 && !strcmp(argv[1], "bench-moe")) return bench_moe();
    if (argc >= 2 && !strcmp(argv[1], "test-i4g")) return test_i4g();
    if (argc >= 2 && !strcmp(argv[1], "test-gemmg")) return test_gemmg();
    if (argc >= 2 && !strcmp(argv[1], "test-gemv8")) return test_gemv8();
    if (argc >= 2 && !strcmp(argv[1], "test-skinny")) return test_skinny();
    if (argc >= 2 && !strcmp(argv[1], "test-attn")) return test_attn();
    if (argc >= 2 && !strcmp(argv[1], "test-attn-dec")) return test_attn_dec();
    if (argc >= 2 && !strcmp(argv[1], "test-topk")) return test_topk();
    if (argc >= 2 && !strcmp(argv[1], "test-gdn-dec")) return test_gdn_dec();
    if (argc >= 2 && !strcmp(argv[1], "test-moe-act")) return test_moe_act();
    if (argc < 3) {
      fprintf(stderr, "usage: korat-llm <model> [options] logits|gen ...\n");
      return 2;
    }
    std::string model = argv[1], cfg;
    LoadOpts o;
    o.dense = parse_prec("bf16");
    o.experts = parse_prec("bf16");
    o.head = parse_prec("bf16");
    // decode_chunk 512: a pass with decoding sequences carries ~512 prompt tokens (rounded up to whole 256-row tiles,
    // serve.cpp), so their inter-token gap p99 is 80-95 ms (fp8) / 120-130 ms (W8A16) instead of 180-200 / 290-310
    // (Qwen3.5-9B, kforge LLM bench sweep c16-c64 / mixed) for 0.7-1.6% (fp8) / 0-0.4% (W8A16) of closed-loop
    // throughput and none in the open-loop mixed load; 0 = throughput first (--chunk only)
    int chunk = 2048, decode_chunk = 512;
    std::string save_usage;
    int i = 2;
    for (; i < argc && !strncmp(argv[i], "--", 2); i += 2) {
      std::string k = argv[i], v = i + 1 < argc ? argv[i + 1] : "";
      if (k == "--config") cfg = v;
      else if (k == "--dense") o.dense = parse_prec(v);
      else if (k == "--experts") o.experts = parse_prec(v);
      else if (k == "--head") o.head = parse_prec(v);
      else if (k == "--slots") o.max_seqs = atoi(v.c_str());
      else if (k == "--ctx") o.max_ctx = atoi(v.c_str());
      else if (k == "--chunk") chunk = atoi(v.c_str());
      else if (k == "--decode-chunk") decode_chunk = atoi(v.c_str());
      else if (k == "--kv-tokens") o.kv_tokens = atoll(v.c_str());
      else if (k == "--prefix-ram-gb") o.prefix_ram = (int64_t)(atof(v.c_str()) * (int64_t(1) << 30));
      else if (k == "--expert-ram-gb") o.expert_ram = (size_t)(atof(v.c_str()) * (1 << 30));
      else if (k == "--dense-vram-gb") o.dense_vram = (size_t)(atof(v.c_str()) * (1 << 30));
      else if (k == "--stream-layers") o.stream_layers = atoi(v.c_str());
      else if (k == "--save-usage") save_usage = v;
      else if (k == "--lossy") {
        if (!sched::set_lossy(v.c_str())) FAIL("--lossy %s: names are moe-bf16, gdn-fp16", v.c_str());
      }
      else FAIL("unknown option %s", k.c_str());
    }
    if (i >= argc) FAIL("missing command");
    std::string cmd = argv[i++];
    device_init();
    Model m;
    m.load(model, cfg, o);
    const int V = m.cfg().vocab;
    if (cmd == "logits") {
      if (i + 3 > argc) FAIL("logits <ids.json> <split> <out.f32>");
      auto ids = read_ids(argv[i]);
      const int split = atoi(argv[i + 1]);
      FILE* fo = fopen(argv[i + 2], "wb");
      if (!fo) FAIL("cannot write %s", argv[i + 2]);
      const int s = m.alloc_slot();
      Timer t;
      for (int p = 0; p < split; p += chunk) {
        Item it;
        it.slot = s;
        it.tokens.assign(ids.begin() + p, ids.begin() + std::min(split, p + chunk));
        it.logits = 2;
        auto lg = m.forward({it});
        fwrite(lg.data(), 4, lg.size(), fo);
      }
      const double tp = t.ms();
      if (m.moe() && getenv("KORAT_MOE_STATS")) {
        LOGI("moe (prefill): %s", m.moe()->stats().str().c_str());
        m.moe()->stats() = MoeStats();
      }
      t.reset();
      for (int p = split; p < (int)ids.size(); p++) {
        Item it;
        it.slot = s;
        it.tokens = {ids[p]};
        it.logits = 1;
        auto lg = m.forward({it});
        fwrite(lg.data(), 4, lg.size(), fo);
      }
      fclose(fo);
      LOGI("prefill %d tokens %.1f ms, decode %d tokens %.1f ms (%.2f ms/token)", split, tp, (int)ids.size() - split,
           t.ms(), t.ms() / std::max(1, (int)ids.size() - split));
      if (m.moe() && getenv("KORAT_MOE_STATS")) LOGI("moe (decode): %s", m.moe()->stats().str().c_str());
    } else if (cmd == "gen") {
      if (i + 2 > argc) FAIL("gen <ids.json> <n_new> [batch]");
      auto ids = read_ids(argv[i]);
      const int n_new = atoi(argv[i + 1]);
      const int B = i + 2 < argc ? atoi(argv[i + 2]) : 1;
      std::vector<int> slots;
      for (int b = 0; b < B; b++) slots.push_back(m.alloc_slot());
      Timer t;
      std::vector<int> last(B);
      for (int b = 0; b < B; b++) {
        int next = 0;
        for (int p = 0; p < (int)ids.size(); p += chunk) {
          Item it;
          it.slot = slots[b];
          it.tokens.assign(ids.begin() + p, ids.begin() + std::min((int)ids.size(), p + chunk));
          it.logits = p + chunk >= (int)ids.size() ? 1 : 0;
          auto lg = m.forward({it});
          if (!lg.empty()) next = (int)(std::max_element(lg.begin(), lg.end()) - lg.begin());
        }
        last[b] = next;
      }
      const double tp = t.ms();
      if (m.moe()) m.moe()->stats() = MoeStats();
      if (getenv("KORAT_PROFILE")) fprintf(stderr, "profile (prefill):\n%s", m.prof_report().c_str());
      std::vector<std::vector<int>> out(B);
      for (int b = 0; b < B; b++) out[b].push_back(last[b]);
      t.reset();
      for (int s = 1; s < n_new; s++) {
        std::vector<Item> items;
        for (int b = 0; b < B; b++) {
          Item it;
          it.slot = slots[b];
          it.tokens = {last[b]};
          items.push_back(it);
        }
        auto lg = m.forward(items);
        for (int b = 0; b < B; b++) {
          const float* r = lg.data() + (size_t)b * V;
          last[b] = (int)(std::max_element(r, r + V) - r);
          out[b].push_back(last[b]);
        }
      }
      const double td = t.ms();
      json j = out[0];
      printf("%s\n", j.dump().c_str());
      fflush(stdout);
      LOGI("prefill %d x %zu tokens %.1f ms (%.0f tok/s); decode %d steps x %d seqs %.1f ms: %.2f ms/step, %.1f tok/s",
           B, ids.size(), tp, B * ids.size() / tp * 1000, n_new - 1, B, td, td / std::max(1, n_new - 1),
           (n_new - 1) * B / td * 1000);
      if (m.moe()) LOGI("moe: %s", m.moe()->stats().str().c_str());
      if (getenv("KORAT_PROFILE")) fprintf(stderr, "profile (decode):\n%s", m.prof_report().c_str());
    } else if (cmd == "bench") {
      // bench <ids.json> <reps> [decode_steps] [batch]: warm prefill timing (fresh slots) + decode steps per batch
      if (i + 2 > argc) FAIL("bench <ids.json> <reps> [decode_steps] [batch]");
      auto ids = read_ids(argv[i]);
      const int reps = atoi(argv[i + 1]);
      const int nd = i + 2 < argc ? atoi(argv[i + 2]) : 0;
      const int B = i + 3 < argc ? atoi(argv[i + 3]) : 1;
      std::vector<double> tp;
      for (int r = 0; r < reps; r++) {
        if (m.moe()) m.moe()->stats() = MoeStats();
        m.prof_report();
        const int s = m.alloc_slot();
        Timer t;
        for (int p = 0; p < (int)ids.size(); p += chunk) {
          Item it;
          it.slot = s;
          it.tokens.assign(ids.begin() + p, ids.begin() + std::min((int)ids.size(), p + chunk));
          it.logits = p + chunk >= (int)ids.size() ? 1 : 0;
          m.forward({it});
        }
        tp.push_back(t.ms());
        m.free_slot(s);
      }
      if (getenv("KORAT_PROFILE")) fprintf(stderr, "profile (last prefill):\n%s", m.prof_report().c_str());
      if (m.moe()) LOGI("moe (last prefill): %s", m.moe()->stats().str().c_str());
      std::sort(tp.begin(), tp.end());
      LOGI("prefill %zu tokens: best %.1f ms (%.0f tok/s), median %.1f ms", ids.size(), tp[0], ids.size() / tp[0] * 1000,
           tp[tp.size() / 2]);
      if (nd > 0) {
        std::vector<int> slots;
        for (int b = 0; b < B; b++) {
          slots.push_back(m.alloc_slot());
          Item it;
          it.slot = slots.back();
          it.tokens.assign(ids.begin(), ids.begin() + std::min<size_t>(ids.size(), 64));
          it.logits = 0;
          m.forward({it});
        }
        if (m.moe()) m.moe()->stats() = MoeStats();
        m.prof_report();
        Timer t;
        for (int k = 0; k < nd; k++) {
          std::vector<Item> items;
          for (int b = 0; b < B; b++) {
            Item it;
            it.slot = slots[b];
            it.tokens = {ids[(k + b * 7) % ids.size()]};
            items.push_back(it);
          }
          m.forward_topk(items, 256);  // as serve samples (the full logits rows would time a PCIe download)
        }
        const double td = t.ms();
        if (getenv("KORAT_PROFILE")) fprintf(stderr, "profile (decode):\n%s", m.prof_report().c_str());
        if (m.moe()) LOGI("moe (decode): %s", m.moe()->stats().str().c_str());
        LOGI("decode batch %d: %.2f ms/step, %.1f tok/s per seq, %.1f tok/s total", B, td / nd, nd / td * 1000,
             nd * B / td * 1000);
      }
    } else if (cmd == "serve") {
      if (!save_usage.empty()) FAIL("--save-usage is for gen / logits");
      return serve(m, chunk, decode_chunk);
    } else {
      FAIL("unknown command %s", cmd.c_str());
    }
    if (!save_usage.empty() && m.moe()) {
      m.moe()->save_usage(save_usage);
      LOGI("expert usage written to %s", save_usage.c_str());
    }
    return 0;
  } catch (const std::exception& e) {
    fprintf(stderr, "error: %s\n", e.what());
    return 1;
  }
}
