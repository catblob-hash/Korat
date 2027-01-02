
//   korat-llm <model> [options] logits <ids.json> <split> <out.f32>
//       teacher forcing: prefill ids[0, split) (all rows' logits), then decode the remaining ids one by one;
//       writes every row's logits (fp32, len(ids) x vocab)
//   korat-llm <model> [options] gen <ids.json> <n_new> [batch]
//       greedy generation (batch copies of the prompt as concurrent sequences), prints tokens and speed
//   options: --config <config.json> --dense W[/A] --experts W[/A] --head W[/A] --slots N --ctx N --chunk N
//            --kv-tokens N (paged K / V pool size; default: the VRAM left)
//            --kv T (NemoChonk: fp8 or bf16; Muse Glimmer: bf16, or int4 / nvfp4 for its layers without a window; ram | vram: where attention that chooses its keys has them)
//            --decode-chunk N (serve: prompt tokens per pass while sequences decode, default 512; 0 = --chunk)
//            --vision W[/A] (the encoder of pictures, default bf16), --vision-vram-gb G (VRAM for their blocks, the rest streams from RAM; default: what the
//            language model leaves)
//            --lossy LIST (opt-in speedups that change rounding, comma-separated: rounding = every kernel that only adds or rounds in another order;
//                          moe-bf16, gdn-fp16, gemm-split by themselves; runtime/sched/common.h Lossy)
//            --loops N (rounds of a looped model's middle layers: ACE-Music V1 Flash 1, 2 or 3; default: as its files say)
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
#include <map>
#include <optional>
#include <set>
#include <nlohmann/json.hpp>
#include "core/os.h"
#include "runtime/runtime.h"
#include "runtime/datapath/datapath.h"
#include "runtime/datapath/shape.h"
#include "llm/gemma_encoder.h"
#include "llm/media.h"
#include "llm/mmproj.h"
#include "llm/share.h"
#include "runtime/datapath/vram.h"
#include "llm/model.h"
#include "llm/network.h"
#include "llm/sight.h"
#include "llm/moe.h"
#include "llm/cpu.h"
#include "llm/serve.h"
#include "llm/stages.h"
#include "llm/spec.h"
#include "runtime/llm_ops.h"
#include "runtime/seg.h"
#include "device/gpu.h"
#include <random>

using namespace korat;
using namespace korat::llm;
using json = nlohmann::json;

constexpr int kStreamedChunk = 8192;            // rows a pass of `serve` where a NemoChonk's experts come from RAM and the disk
constexpr size_t kChonkRow = (size_t)240 << 10;  // working memory of one row of its passes, ten experts' inputs and outputs for the most part (measured: 483, 949, 1899 MB for 2048, 4096, 8192 rows)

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
  p.file = s.substr(0, sl) == "file";  // a GGUF file's own format (any other file: bf16)
  p.w = p.file ? WT::BF16 : parse_wt(s.substr(0, sl));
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

// random weights for the stage tests: 32 KB pieces from random places of a pool drawn once (a big matrix drawn anew for every case
// was most of these tests' time, which holds the GPU)
static void random_weights(std::vector<uint8_t>& w, WT wt, std::mt19937& rng) {
  constexpr size_t kPool = 16 << 20, kPiece = 32 << 10;
  static std::map<int, std::vector<uint8_t>> pools;
  std::vector<uint8_t>& p = pools[(int)wt];
  if (p.empty()) {
    p.resize(kPool);
    std::normal_distribution<float> nd(0.f, 1.f);
    if (wt == WT::BF16) {
      for (size_t i = 0; i < kPool / 2; i++) ((uint16_t*)p.data())[i] = f2bf(nd(rng) * 0.05f);
    } else {
      for (auto& v : p) { v = (uint8_t)rng(); if (wt == WT::FP8 && (v & 0x7f) == 0x7f) v = 0x35; }
    }
  }
  for (size_t o = 0; o < w.size(); o += kPiece) {
    const size_t n = std::min(kPiece, w.size() - o);
    memcpy(w.data() + o, p.data() + rng() % ((kPool - n) / 2) * 2, n);
  }
}

// KORAT_TEST_PART=i/n: a test's cases i, i + n, .. alone (test-seg-rows takes minutes); of: is this one left out, no case: does it run in parts
static bool test_part(bool of = true) {
  static int i = 0, n = 0, at = 0;
  if (!n && (!getenv("KORAT_TEST_PART") || sscanf(getenv("KORAT_TEST_PART"), "%d/%d", &i, &n) != 2 || n < 1)) n = 1;
  return of ? at++ % n != i : n > 1;
}

// the weights that run on 8-bit activations (KORAT_TEST_W48=1: int4 alone), and those activations' type
static std::vector<WT> a8_weights() { return getenv("KORAT_TEST_W48") ? std::vector<WT>{WT::I4} : std::vector<WT>{WT::I8, WT::FP8, WT::I4}; }
static WT codes_for(WT wt) { return wt == WT::I4 ? WT::I8 : wt; }


// launch: identical rows (xr, xo) and outputs for every prologue kind, rotation group, weight type, output mode and
// layout, at the row lengths in use
static int test_seg() {
  device_init();
  std::mt19937 rng(getenv("KORAT_TEST_SEED") ? atoi(getenv("KORAT_TEST_SEED")) : 5);
  std::normal_distribution<float> nd(0.f, 1.f);
  DBuf bar(4096, false), err(64, false);
  HIP_CHECK(hipMemsetAsync(bar.get(), 0, 4096, st_main()));
  HIP_CHECK(hipMemsetAsync(err.get(), 0, 64, st_main()));
  unsigned base = 0, seq = 0;
  int bad = 0, cases = 0;
  const auto a8 = a8_weights();
  const int na = (int)a8.size();
  // x8: 8-bit activations (k_quant's codes + scale, k_gemv<wt, wt>): the codes, the scale and the outputs, also from the
  // row in LDS and from codes in memory
  auto run = [&](kern::Pro pro, int g, int K, int N, WT wt, int mode, kern::Layout wl, int pd = 0, int cl = 0, bool x8 = false) {
    const bool glu = mode == 3;
    std::vector<float> xf(K), vec(K), sw(N), o0(N);
    std::vector<uint16_t> xb(K);
    for (int i = 0; i < K; i++) {
      xf[i] = nd(rng) * (rng() % 97 == 0 ? 40.f : 2.f);
      xb[i] = f2bf(xf[i]);
      vec[i] = 1.f + 0.3f * nd(rng);
    }
    for (int i = 0; i < N; i++) sw[i] = std::exp(nd(rng)) * 1e-2f, o0[i] = nd(rng);
    const int64_t rb = (int64_t)K * kern::dt_bits(wt) / 8;
    std::vector<uint8_t> w(kern::lay_bytes(wl, N, rb));
    random_weights(w, wt, rng);
    DBuf dx = pro == kern::Pro::BF16 ? upload(xb) : upload(xf), dv = upload(vec), dw = upload(w), ds = upload(sw);
    DBuf r1((size_t)K * 2), r2((size_t)K * 2), o1((size_t)K * 2), o2((size_t)K * 2), y1 = upload(o0), y2 = upload(o0);
    DBuf y3 = upload(o0), y4 = upload(o0), s1(64), s2(64);
    kern::QuantArgs a;
    a.x = dx.get(); a.ldx = K; a.M = 1; a.K = K; a.pro = pro; a.vec = dv.as<float>(); a.eps = 1e-6f; a.group = g;
    a.xr = r1.as<bf16_t>(); a.ldxr = K; a.xo = o1.as<bf16_t>(); a.ldxo = K;
    if (x8) { a.xr = nullptr; a.q = r1.get(); a.ldq = K; a.qt = codes_for(wt); a.sq = s1.as<float>(); }
    kern::GemvA v;
    v.x = r1.get(); v.ldx = K; v.xt = x8 ? codes_for(wt) : WT::BF16; v.w = dw.get(); v.ldw = K; v.wt = wt; v.sw = ds.as<float>(); v.wl = wl;
    if (x8) v.sx = s1.as<float>();
    v.M = 1; v.N = N; v.K = K; v.out = y1.get(); v.ldo = N; v.swiglu = glu;
    v.mode = mode == 1 ? kern::OutMode::StoreF32 : mode == 2 ? kern::OutMode::AddF32 : kern::OutMode::StoreBF16;
    if (!kern::seg_quant_ok(a) || !kern::seg_gemv_ok(v)) return;
    kern::quant_rows(a, st_main());
    kern::gemv(v, st_main());
    kern::SegStage S;
    S.g = v; S.g.out = y2.get();
    S.pro = (int)pro; S.group = g; S.px = a.x; S.pK = K; S.vec = a.vec; S.eps = a.eps; S.xr = r2.as<bf16_t>(); S.xo = o2.as<bf16_t>();
    if (x8) { S.xr = nullptr; S.xq = r2.get(); S.xs = s2.as<float>(); }
    S.pd = pd;  // (1, 4 or 8 steps in flight a wave, the same sums)
    S.cl = cl;  // (units by stride, or claimed 1 / 2 / 8 at a time)
    kern::SegPlan p;
    p.compute = 1 + (int)(rng() % 60); p.stream = (int)(rng() % 5); p.win_chunks = 64;
    // a second stage behind a barrier (claimed units need one after them): the same GEMV from the row in LDS, by stride
    kern::SegStage SS[3] = {S, S, S};
    SS[1].pro = -1; SS[1].row = 0; SS[1].bar = true; SS[1].g.out = y3.get(); SS[1].pd = 0; SS[1].cl = 0;
    // (8-bit activations) a third: the reference's codes and scale from memory
    SS[2].pro = kern::kSegProCodes; SS[2].px = r1.get(); SS[2].xs = s1.as<float>(); SS[2].xq = nullptr; SS[2].xo = nullptr;
    SS[2].bar = true; SS[2].g.out = y4.get(); SS[2].pd = (int)(rng() % 3); SS[2].cl = 0;
    kern::seg_run(SS, x8 ? 3 : 2, p, bar.as<unsigned>(), err.as<int>(), base, seq++, st_main());
    const int nb = glu ? N : mode == 0 ? N * 2 : N * 4;
    auto eq = [&](DBuf& x, DBuf& y, size_t n) { return download<uint8_t>(x.get(), n) == download<uint8_t>(y.get(), n); };
    const bool ok1 = eq(r1, r2, (size_t)K * (x8 ? 1 : 2)) && eq(o1, o2, (size_t)K * 2) && (!x8 || eq(s1, s2, 4));
    const bool ok2 = eq(y1, y2, nb) && eq(y1, y3, nb) && (!x8 || eq(y1, y4, nb));
    cases++;
    bad += !(ok1 && ok2);
    if (!(ok1 && ok2) || getenv("KORAT_TEST_V"))
      printf("pro %d group %3d K %5d N %5d w %d mode %d layout %d pd %d cl %d x8 %d: rows %s, output %s\n", (int)pro, g, K, N,
             (int)wt, mode, (int)wl, pd, cl, (int)x8, ok1 ? "identical" : "MISMATCH", ok2 ? "identical" : "MISMATCH");
  };
  for (kern::Pro pro : {kern::Pro::BF16, kern::Pro::F32, kern::Pro::RMSNormW})
    for (int g : {0, 16, 64, 256})
      for (int K : {256, 512, 2816, 4096, 5120, 12288, 16384, 17408, 20480}) run(pro, g, K, 64, WT::BF16, 0, kern::Layout::Rows);
  for (WT wt : {WT::BF16, WT::I8, WT::FP8, WT::I4})
    for (int mode = 0; mode < 4; mode++)
      for (kern::Layout wl : {kern::Layout::Rows, kern::Layout::Frag})
        for (int K : {1024, 2048, 4096, 8192, 17408})
          for (int N : {32, 64, 1056, 4096})
            for (int pd = 0; pd < 3; pd++) run(kern::Pro::RMSNormW, 256, K, N, wt, mode, wl, pd, (int[]){0, 1, 2, 8}[cases % 4]);

  if (kern::seg_has(0x210)) {
    const int before = cases;
    for (WT wt : {WT::BF16, WT::I8, WT::FP8, WT::I4})
      for (int mode = 0; mode < 4; mode++)
        for (kern::Layout wl : {kern::Layout::Rows, kern::Layout::Frag})
          for (int K : {64, 128, 256, 768, 2304, 2560, 3072, 6144})
            for (int N : {32, 64, 1056, 4096}) run(kern::Pro::BF16, 0, K, N, wt, mode, wl, cases % 3, (int[]){0, 1, 2, 8}[cases % 4]);
    if (cases - before != 4 * 4 * 2 * 8 * 4) { printf("row tails: %d of %d cases ran\n", cases - before, 4 * 4 * 2 * 8 * 4); bad++; }
  }
  // 8-bit activations: every prologue kind, rotation group and row length; every output mode, layout and loop depth
  if (kern::seg_has(0x110)) {
    for (WT wt : a8)
      for (kern::Pro pro : {kern::Pro::BF16, kern::Pro::F32, kern::Pro::RMSNormW})
        for (int g : {0, 16, 64, 256})
          for (int K : {256, 512, 2816, 4096, 5120, 12288, 16384, 17408, 20480}) run(pro, g, K, 64, wt, 0, kern::Layout::Rows, 0, 0, true);
    for (WT wt : a8)
      for (int mode = 0; mode < 4; mode++)
        for (kern::Layout wl : {kern::Layout::Rows, kern::Layout::Frag})
          for (int K : {1024, 2048, 4096, 8192, 12288, 17408})
            for (int N : {32, 64, 1056, 4096})
              for (int pd = 0; pd < 3; pd++)
                run((kern::Pro[]){kern::Pro::RMSNormW, kern::Pro::BF16, kern::Pro::F32}[cases % 3], (int[]){256, 0, 64}[cases % 3], K, N, wt,
                    mode, wl, pd, (int[]){0, 1, 2, 8}[cases % 4], true);
    // ... on rows that end inside a loop step (H_KT | H_XQ | H_G1)
    if (kern::seg_has(0x310)) {
      const int before = cases;
      for (WT wt : a8)
        for (int mode = 0; mode < 4; mode++)
          for (kern::Layout wl : {kern::Layout::Rows, kern::Layout::Frag})
            for (int K : {64, 256, 768, 2304, 2560, 3072, 6144, 9728})
              for (int N : {32, 64, 1056, 4096}) run(kern::Pro::BF16, 0, K, N, wt, mode, wl, cases % 3, (int[]){0, 1, 2, 8}[cases % 4], true);
      if (cases - before != na * 4 * 2 * 8 * 4) { printf("row tails, 8-bit activations: %d of %d cases ran\n", cases - before, na * 4 * 2 * 8 * 4); bad++; }
    }
  }
  // one row of codes read by int4 and by int8 weights in turn (a file of several types): they lie in LDS in another form for each, so the queue (runtime/seg.cpp) has to load them again
  if (kern::seg_has(0x110))
    for (int K : {512, 4096, 17408})
      for (int first : {0, 1}) {
        const int N = 1056;
        std::vector<float> xf(K), sw(N);
        for (auto& v : xf) v = nd(rng);
        for (auto& v : sw) v = std::exp(nd(rng)) * 1e-2f;
        DBuf dx = upload(xf), ds = upload(sw), dw[2], q[2], s[2], y[2][3];
        for (int t = 0; t < 2; t++) {
          std::vector<uint8_t> w((size_t)N * K / (t ? 1 : 2));
          random_weights(w, t ? WT::I8 : WT::I4, rng);
          dw[t] = upload(w);
        }
        for (int way = 0; way < 2; way++) {
          q[way] = DBuf(K); s[way] = DBuf(64);
          std::optional<rt::SegScope> sc;
          if (way) sc.emplace(true);
          kern::QuantArgs a;
          a.x = dx.get(); a.ldx = K; a.M = 1; a.K = K; a.pro = kern::Pro::F32; a.q = q[way].get(); a.ldq = K; a.qt = WT::I8; a.sq = s[way].as<float>();
          if (!way) kern::quant_rows(a, st_main());
          else if (!rt::seg_quant(a)) { printf("codes not queued\n"); bad++; }
          for (int i = 0; i < 3; i++) {
            const int t = (i + first) % 2;
            y[way][i] = DBuf((size_t)N * 4);
            kern::GemvA v;
            v.x = q[way].get(); v.ldx = K; v.xt = WT::I8; v.sx = s[way].as<float>(); v.w = dw[t].get(); v.ldw = K; v.wt = t ? WT::I8 : WT::I4; v.sw = ds.as<float>();
            v.M = 1; v.N = N; v.K = K; v.out = y[way][i].get(); v.ldo = N; v.mode = kern::OutMode::StoreF32;
            if (!way) kern::gemv(v, st_main());
            else if (!rt::seg_gemv(v)) { printf("int4 / int8 weights on codes not queued\n"); bad++; }
          }
        }
        for (int i = 0; i < 3; i++) {
          const bool ok = download<uint8_t>(y[0][i].get(), (size_t)N * 4) == download<uint8_t>(y[1][i].get(), (size_t)N * 4);
          cases++;
          bad += !ok;
          if (!ok) printf("codes of %d read by %s weights, number %d: MISMATCH\n", K, (i + first) % 2 ? "int8" : "int4", i);
        }
      }
  printf("test-seg: %d cases, %s\n", cases, bad ? "FAILED" : "all identical");
  return bad ? 1 : 0;
}

// test-seg-rows: the persistent decode kernel's M-row stages against k_quant + k_gemv / k_skinny: a prologue stage
// (M workgroups, one row each) and a GEMV (M <= 8 bf16 / 4 other weights) or skinny (M 2-16) stage behind a barrier
// give the same rows (xr, xo) and outputs, at padded row strides, for every prologue, weight type, mode and layout
static int test_seg_rows() {  // KORAT_TEST_K: rows of that many numbers alone
  static const int only_k = getenv("KORAT_TEST_K") ? atoi(getenv("KORAT_TEST_K")) : 0;
  device_init();
  std::mt19937 rng(getenv("KORAT_TEST_SEED") ? atoi(getenv("KORAT_TEST_SEED")) : 7);
  std::normal_distribution<float> nd(0.f, 1.f);
  DBuf bar(4096, false), err(64, false);
  HIP_CHECK(hipMemsetAsync(bar.get(), 0, 4096, st_main()));
  HIP_CHECK(hipMemsetAsync(err.get(), 0, 64, st_main()));
  unsigned base = 0, seq = 0;
  int bad = 0, cases = 0;
  const auto a8 = a8_weights();
  const int na = (int)a8.size();
  // x8: 8-bit activations (the prologue's codes and scales, the GEMV units on them: k_quant, k_gemv<wt, wt>)
  auto run = [&](kern::Pro pro, int g, int M, int K, int N, WT wt, int mode, kern::Layout wl, bool sk, bool sq = false, bool x8 = false) {
    if (only_k && K != only_k) return;
    if (test_part()) return;
    const bool glu = mode == 3;
    const int64_t ldx = K + 16, ldr = x8 ? K + 16 : K + 8, ldo = (glu ? N / 2 : N) + 8;
    const int eb = pro == kern::Pro::BF16 ? 2 : 4, ob = glu || mode == 0 ? 2 : 4;
    std::vector<float> xf((size_t)M * ldx), vec(K), sw(N), o0((size_t)M * ldo);
    std::vector<uint16_t> xb((size_t)M * ldx);
    for (size_t i = 0; i < xf.size(); i++) {
      xf[i] = nd(rng) * (rng() % 97 == 0 ? 40.f : 2.f);
      xb[i] = f2bf(xf[i]);
    }
    for (int i = 0; i < K; i++) vec[i] = 1.f + 0.3f * nd(rng);
    for (int i = 0; i < N; i++) sw[i] = std::exp(nd(rng)) * 1e-2f;
    for (auto& v : o0) v = nd(rng);
    const int64_t rb = (int64_t)K * kern::dt_bits(wt) / 8;
    std::vector<uint8_t> w(kern::lay_bytes(wl, N, rb));
    random_weights(w, wt, rng);
    DBuf dx = pro == kern::Pro::BF16 ? upload(xb) : upload(xf), dv = upload(vec), dw = upload(w), ds = upload(sw);
    const size_t rbytes = (size_t)M * ldr * 2;
    DBuf r1(rbytes), r2(rbytes), x1(rbytes), x2(rbytes);
    HIP_CHECK(hipMemsetAsync(r1.get(), 0, rbytes, st_main())); HIP_CHECK(hipMemsetAsync(r2.get(), 0, rbytes, st_main()));
    HIP_CHECK(hipMemsetAsync(x1.get(), 0, rbytes, st_main())); HIP_CHECK(hipMemsetAsync(x2.get(), 0, rbytes, st_main()));
    DBuf y1 = upload(o0), y2 = upload(o0), y3 = upload(o0), s1(256), s2(256);
    HIP_CHECK(hipMemsetAsync(s1.get(), 0, 256, st_main())); HIP_CHECK(hipMemsetAsync(s2.get(), 0, 256, st_main()));
    kern::QuantArgs a;
    a.x = dx.get(); a.ldx = ldx; a.M = M; a.K = K; a.pro = pro; a.vec = dv.as<float>(); a.eps = 1e-6f; a.group = g;
    a.xr = r1.as<bf16_t>(); a.ldxr = ldr; a.xo = g ? x1.as<bf16_t>() : nullptr; a.ldxo = ldr;
    if (x8) { a.xr = nullptr; a.ldxr = 0; a.q = r1.get(); a.ldq = ldr; a.qt = codes_for(wt); a.sq = s1.as<float>(); }
    kern::GemvA v;
    v.x = r1.get(); v.ldx = ldr; v.xt = x8 ? codes_for(wt) : WT::BF16; v.w = dw.get(); v.ldw = K; v.wt = wt; v.sw = sq ? nullptr : ds.as<float>(); v.wl = wl;
    if (x8) v.sx = s1.as<float>();
    v.M = M; v.N = N; v.K = K; v.out = y1.get(); v.ldo = ldo; v.swiglu = glu;
    v.mode = mode == 1 ? kern::OutMode::StoreF32 : mode == 2 ? kern::OutMode::AddF32 : kern::OutMode::StoreBF16;
    if (!kern::seg_quant_ok(a) || !(sq ? kern::seg_gemm16_ok(v) : sk ? kern::seg_skinny_ok(v) : kern::seg_gemv_ok(v))) return;
    kern::quant_rows(a, st_main());
    if (sq) {  // the general GEMM, as a bf16 linear of more than 8 rows takes it (linear_any)
      kern::GemmA ga{v.x, v.ldx, WT::BF16, nullptr, v.w, v.ldw, wt, nullptr, M, N, K};
      ga.wl = wl;
      kern::GemmOut go;
      go.out = v.out; go.ldo = v.ldo; go.mode = v.mode;
      rt::gemm(ga, go, st_main());
    } else if (sk) kern::gemm_skinny(v, st_main(), 0);
    else kern::gemv(v, st_main());
    kern::SegStage S[3];
    S[0].mrows = M; S[0].pro = (int)pro; S[0].group = g; S[0].q = a; S[0].q.xr = r2.as<bf16_t>();
    if (x8) { S[0].q.xr = nullptr; S[0].q.q = r2.get(); S[0].q.sq = s2.as<float>(); }
    S[0].q.xo = g ? x2.as<bf16_t>() : nullptr;
    S[1].mrows = M; S[1].sk = sk; S[1].sq = sq; S[1].g = v; S[1].g.x = r2.get(); S[1].g.out = y2.get(); S[1].bar = true;
    if (x8) S[1].g.sx = s2.as<float>();
    S[1].pd = (int)(rng() % 3);  // (skinny: 1, 2 or 4 chunk pairs in flight a wave, the same sums)
    kern::SegPlan p;
    p.compute = 16 + (int)(rng() % 137); p.stream = (int)(rng() % 9); p.win_chunks = 64;

    const int res = kern::seg_resident(kern::seg_lds(S, 3), device::gpu().wgps);
    p.stream = std::min(p.stream, res / 20);
    p.compute = std::min(p.compute, res - p.stream);
    S[1].na = rng() % 3 ? -1 : (int)(rng() % (p.compute + 1));  // (its own workgroup count: the same sums)
    S[1].nostream = rng() % 4 == 0;
    S[1].cl = (int)(rng() % 2);  // (GEMV / skinny units claimed; they need a barrier after them: the stage again, by stride)
    S[1].su = (int)(rng() % 3);  // (skinny: one / four tiles a unit where the stage can take them)
    S[2] = S[1];
    S[2].g.out = y3.get(); S[2].cl = 0; S[2].na = -1; S[2].su = (S[1].su + 1 + (int)(rng() % 2)) % 3;
    kern::seg_run(S, 3, p, bar.as<unsigned>(), err.as<int>(), base, seq++, st_main());
    auto eq = [&](DBuf& x, DBuf& y, size_t n) { return download<uint8_t>(x.get(), n) == download<uint8_t>(y.get(), n); };
    const bool ok1 = eq(r1, r2, rbytes) && eq(x1, x2, rbytes) && eq(s1, s2, 256);
    const bool ok2 = eq(y1, y2, (size_t)M * ldo * ob) && eq(y1, y3, (size_t)M * ldo * ob);
    const bool to = download<int>(err.get(), 1)[0] != 0;
    cases++;
    bad += !(ok1 && ok2) || to;
    if (!(ok1 && ok2) || to || getenv("KORAT_TEST_V"))
      printf("%s M %2d pro %d group %3d K %5d N %5d w %d mode %d layout %d x8 %d: rows %s, output %s%s\n", sq ? "gemm16" : sk ? "skinny" : "gemv  ", M,
             (int)pro, g, K, N, (int)wt, mode, (int)wl, (int)x8, ok1 ? "identical" : "MISMATCH", ok2 ? "identical" : "MISMATCH",
             to ? " (barrier timed out)" : "");
  };
  // 8-bit activations: every prologue kind, rotation group and row length; then every output mode, layout and row count
  if (kern::seg_has(0x120)) {
    for (WT wt : a8)
      for (kern::Pro pro : {kern::Pro::BF16, kern::Pro::F32, kern::Pro::RMSNormW})
        for (int g : {0, 16, 64, 256})
          for (int K : {256, 4096, 5120, 12288, 17408})
            for (int M : {2, 5, 8}) run(pro, g, M, K, 64, wt, 0, kern::Layout::Rows, false, false, true);
    for (WT wt : a8)
      for (int mode = 0; mode < 4; mode++)
        for (kern::Layout wl : {kern::Layout::Rows, kern::Layout::Frag})
          for (int K : {1024, 2048, 4096, 12288, 17408})
            for (int N : {32, 64, 1056, 4096}) {
              for (int M : {2, 3, 4, 6, 8}) run(kern::Pro::RMSNormW, 256, M, K, N, wt, mode, wl, false, false, true);
              for (int M : {2, 5, 9, 11, 16, 24, 48}) run(kern::Pro::RMSNormW, 256, M, K, N, wt, mode, wl, true, false, true);
            }
  }
  for (kern::Pro pro : {kern::Pro::BF16, kern::Pro::F32, kern::Pro::RMSNormW})
    for (int g : {0, 16, 64, 256})
      for (int K : {256, 4096, 5120, 12288, 17408})
        for (int M : {2, 7, 16}) run(pro, g, M, K, 64, WT::BF16, 0, kern::Layout::Rows, true);
  for (WT wt : {WT::BF16, WT::I8, WT::FP8, WT::I4})
    for (int mode = 0; mode < 4; mode++)
      for (kern::Layout wl : {kern::Layout::Rows, kern::Layout::Frag})
        for (int K : {1024, 2048, 4096, 12288, 17408})
          for (int N : {32, 64, 1056, 4096}) {
            for (int M : {2, 3, 4, 6, 8}) run(kern::Pro::RMSNormW, 256, M, K, N, wt, mode, wl, false);
            for (int M : {2, 5, 8, 11, 16}) run(kern::Pro::RMSNormW, 256, M, K, N, wt, mode, wl, true);
            // (a prologue stage of more rows than 16 in front of a skinny stage of several row tiles: H_RT builds)
            for (int M : {17, 40, 64}) run(kern::Pro::RMSNormW, 256, M, K, N, wt, mode, wl, true);
          }

  if (kern::seg_has(0x220)) {
    const int before = cases;
    for (WT wt : {WT::BF16, WT::I8, WT::FP8, WT::I4})
      for (int mode = 0; mode < 4; mode++)
        for (kern::Layout wl : {kern::Layout::Rows, kern::Layout::Frag})
          for (int K : {64, 128, 256, 768, 2304, 2560, 3072, 6144})
            for (int N : {32, 64, 1056, 4096})
              for (int M : {2, 3, 4, 6, 8}) run(kern::Pro::BF16, 0, M, K, N, wt, mode, wl, false);
    const int want = 4 * 2 * 8 * 4 * (5 + 3 * 3);  // (8 rows a unit with bf16 weights, 4 with the others)
    if (!test_part(false) && cases - before != want) { printf("row tails: %d of %d cases ran\n", cases - before, want); bad++; }
  }
  if (kern::seg_has(0x320)) {  // ... with 8-bit activations (H_KT | H_XQ | H_MR)
    const int before = cases;
    for (WT wt : a8)
      for (int mode = 0; mode < 4; mode++)
        for (kern::Layout wl : {kern::Layout::Rows, kern::Layout::Frag})
          for (int K : {64, 256, 768, 2304, 2560, 3072, 6144, 9728})
            for (int N : {32, 64, 1056, 4096})
              for (int M : {2, 3, 4, 6, 8}) run(kern::Pro::BF16, 0, M, K, N, wt, mode, wl, false, false, true);
    const int want = na * 4 * 2 * 8 * 4 * 5;
    if (!test_part(false) && cases - before != want) { printf("row tails, 8-bit activations: %d of %d cases ran\n", cases - before, want); bad++; }
  }
  // the general GEMM's 16 x 64 tile (M <= 16 rows of bf16 weights) as a stage: plain outputs
  const int before = cases;
  for (int mode = 0; mode < 3; mode++)
    for (int K : {256, 1024, 4096, 12288, 17408})
      for (int N : {32, 64, 96, 1056, 4096})
        for (int M : {2, 5, 9, 12, 13, 16})
          for (kern::Layout wl : {kern::Layout::Rows, kern::Layout::Frag}) run(kern::Pro::RMSNormW, 256, M, K, N, WT::BF16, mode, wl, true, true);
  if (!test_part(false) && cases - before != 2 * 3 * 4 * 5 * 6) { printf("gemm16: %d of %d cases ran\n", cases - before, 2 * 3 * 4 * 5 * 6); bad++; }
  // 17-32 rows as two row blocks, a stage each (runtime/seg.cpp m_lin_blocks: a short prefill's linears), against the one
  // launch of all the rows: k_skinny at any of its shapes (8 waves split K up to 32 rows), the general GEMM
  auto blocks = [&](int M, int K, int N, WT wt, int mode, kern::Layout wl, bool sq, bool x8) {
    if (test_part()) return;
    const bool glu = mode == 3;
    const int64_t ldr = K + 16, ldo = (glu ? N / 2 : N) + 8;
    const int ob = glu || mode == 0 ? 2 : 4, xb = x8 ? 1 : 2;
    std::vector<uint8_t> xr((size_t)M * ldr * xb);
    if (x8) {
      for (auto& v : xr) { v = (uint8_t)rng(); if (wt == WT::FP8 && (v & 0x7f) == 0x7f) v = 0x35; }
    } else {
      auto* q = (uint16_t*)xr.data();
      for (size_t i = 0; i < xr.size() / 2; i++) q[i] = f2bf(nd(rng) * (rng() % 97 == 0 ? 40.f : 2.f));
    }
    std::vector<float> sx(M), sw(N), o0((size_t)M * ldo);
    for (auto& v : sx) v = std::exp(nd(rng)) * 1e-2f;
    for (auto& v : sw) v = std::exp(nd(rng)) * 1e-2f;
    for (auto& v : o0) v = nd(rng);
    const int64_t rb = (int64_t)K * kern::dt_bits(wt) / 8;
    std::vector<uint8_t> w(kern::lay_bytes(wl, N, rb));
    random_weights(w, wt, rng);
    DBuf dx = upload(xr), dw = upload(w), ds = upload(sw), dsx = upload(sx), y1 = upload(o0), y2 = upload(o0);
    kern::GemvA v;
    v.x = dx.get(); v.ldx = ldr; v.xt = x8 ? codes_for(wt) : WT::BF16; v.w = dw.get(); v.ldw = K; v.wt = wt; v.sw = sq ? nullptr : ds.as<float>(); v.wl = wl;
    if (x8) v.sx = dsx.as<float>();
    v.M = M; v.N = N; v.K = K; v.out = y1.get(); v.ldo = ldo; v.swiglu = glu;
    v.mode = mode == 1 ? kern::OutMode::StoreF32 : mode == 2 ? kern::OutMode::AddF32 : kern::OutMode::StoreBF16;
    const int m0 = M - kern::kSegMaxRows >= 2 ? kern::kSegMaxRows : M - 2;
    kern::SegStage S[2];
    for (int i = 0; i < 2; i++) {
      kern::GemvA& g = S[i].g;
      g = v;
      g.M = i ? M - m0 : m0;
      g.x = dx.as<uint8_t>() + (size_t)(i ? m0 : 0) * ldr * xb;
      g.out = y2.as<uint8_t>() + (size_t)(i ? m0 : 0) * ldo * ob;
      if (x8) g.sx = dsx.as<float>() + (i ? m0 : 0);
      if (!(sq ? kern::seg_gemm16_ok(g) : kern::seg_skinny_ok(g))) return;
      S[i].mrows = g.M; S[i].sk = true; S[i].sq = sq;
      S[i].pd = (int)(rng() % 3); S[i].su = (int)(rng() % 3); S[i].cl = (int)(rng() % 2);
    }
    S[1].bar = S[0].cl || rng() % 2;  // (claimed units need a barrier after them)
    if (sq) {
      kern::GemmA ga{v.x, v.ldx, WT::BF16, nullptr, v.w, v.ldw, wt, nullptr, M, N, K};
      ga.wl = wl;
      kern::GemmOut go;
      go.out = v.out; go.ldo = v.ldo; go.mode = v.mode;
      rt::gemm(ga, go, st_main());
    } else {
      kern::gemm_skinny(v, st_main(), (int)(rng() % 4));
    }
    kern::SegPlan pl;
    pl.compute = 16 + (int)(rng() % 137); pl.stream = (int)(rng() % 9); pl.win_chunks = 64;
    const int res = kern::seg_resident(kern::seg_lds(S, 2), device::gpu().wgps);
    pl.stream = std::min(pl.stream, res / 20);
    pl.compute = std::min(pl.compute, res - pl.stream);
    kern::seg_run(S, 2, pl, bar.as<unsigned>(), err.as<int>(), base, seq++, st_main());
    const size_t ny = (size_t)M * ldo * ob;
    const bool ok = download<uint8_t>(y1.get(), ny) == download<uint8_t>(y2.get(), ny);
    const bool to = download<int>(err.get(), 1)[0] != 0;
    cases++;
    bad += !ok || to;
    if (!ok || to || getenv("KORAT_TEST_V"))
      printf("%s M %2d as %d + %d rows, K %5d N %5d w %d mode %d layout %d x8 %d: output %s%s\n", sq ? "gemm16" : "skinny", M, m0, M - m0, K, N,
             (int)wt, mode, (int)wl, (int)x8, ok ? "identical" : "MISMATCH", to ? " (barrier timed out)" : "");
  };
  const int before2 = cases;
  for (int M : {17, 18, 21, 27, 32}) {
    for (WT wt : {WT::BF16, WT::I8, WT::FP8, WT::I4})
      for (int mode = 0; mode < 4; mode++)
        for (kern::Layout wl : {kern::Layout::Rows, kern::Layout::Frag})
          for (int K : {1024, 4096, 12288, 17408})
            for (int N : {64, 1056, 4096}) blocks(M, K, N, wt, mode, wl, false, false);
    if (kern::seg_has(0x120))
      for (WT wt : a8)
        for (int mode = 0; mode < 4; mode++)
          for (kern::Layout wl : {kern::Layout::Rows, kern::Layout::Frag})
            for (int K : {1024, 4096, 12288, 17408})
              for (int N : {64, 1056, 4096}) blocks(M, K, N, wt, mode, wl, false, true);
    for (int mode = 0; mode < 3; mode++)
      for (int K : {256, 4096})
        for (int N : {64, 96, 4096})
          for (kern::Layout wl : {kern::Layout::Rows, kern::Layout::Frag}) blocks(M, K, N, WT::BF16, mode, wl, true, false);
  }
  printf("row blocks (17-32 rows): %d cases\n", cases - before2);

  // waves) against k_skinny at a random shape; the same stage again with other claims / workgroups
  auto tiles = [&](int M, int K, int N, WT wt, int mode, kern::Layout wl, bool x8) {
    if (test_part()) return;
    const bool glu = mode == 3;
    const int64_t ldr = K + 16, ldo = (glu ? N / 2 : N) + 8;
    const int ob = glu || mode == 0 ? 2 : 4, xb = x8 ? 1 : 2;
    std::vector<uint8_t> xr((size_t)M * ldr * xb);
    if (x8) {
      for (auto& v : xr) { v = (uint8_t)rng(); if (wt == WT::FP8 && (v & 0x7f) == 0x7f) v = 0x35; }
    } else {
      auto* q = (uint16_t*)xr.data();
      for (size_t i = 0; i < xr.size() / 2; i++) q[i] = f2bf(nd(rng) * (rng() % 97 == 0 ? 40.f : 2.f));
    }
    std::vector<float> sx(M), sw(N), o0((size_t)M * ldo);
    for (auto& v : sx) v = std::exp(nd(rng)) * 1e-2f;
    for (auto& v : sw) v = std::exp(nd(rng)) * 1e-2f;
    for (auto& v : o0) v = nd(rng);
    const int64_t rb = (int64_t)K * kern::dt_bits(wt) / 8;
    std::vector<uint8_t> w(kern::lay_bytes(wl, N, rb));
    random_weights(w, wt, rng);
    DBuf dx = upload(xr), dw = upload(w), ds = upload(sw), dsx = upload(sx), y1 = upload(o0), y2 = upload(o0), y3 = upload(o0);
    kern::GemvA v;
    v.x = dx.get(); v.ldx = ldr; v.xt = x8 ? codes_for(wt) : WT::BF16; v.w = dw.get(); v.ldw = K; v.wt = wt; v.sw = ds.as<float>(); v.wl = wl;
    if (x8) v.sx = dsx.as<float>();
    v.M = M; v.N = N; v.K = K; v.out = y1.get(); v.ldo = ldo; v.swiglu = glu;
    v.mode = mode == 1 ? kern::OutMode::StoreF32 : mode == 2 ? kern::OutMode::AddF32 : kern::OutMode::StoreBF16;
    if (!kern::seg_skinny_ok(v)) return;
    kern::gemm_skinny(v, st_main(), (int)(rng() % 4));
    kern::SegStage S[2];
    for (int i = 0; i < 2; i++) {
      S[i].g = v;
      S[i].g.out = i ? y3.get() : y2.get();
      S[i].mrows = M; S[i].sk = true;
      S[i].pd = (int)(rng() % 3); S[i].su = (int)(rng() % 3);
    }
    S[0].cl = (int)(rng() % 2);
    S[1].cl = 0; S[1].bar = true;
    kern::SegPlan pl;
    pl.compute = 16 + (int)(rng() % 137); pl.stream = (int)(rng() % 9); pl.win_chunks = 64;
    const int res = kern::seg_resident(kern::seg_lds(S, 2), device::gpu().wgps);
    pl.stream = std::min(pl.stream, res / 20);
    pl.compute = std::min(pl.compute, res - pl.stream);
    S[1].na = rng() % 3 ? -1 : (int)(rng() % (pl.compute + 1));
    S[1].nostream = rng() % 4 == 0;
    kern::seg_run(S, 2, pl, bar.as<unsigned>(), err.as<int>(), base, seq++, st_main());
    const size_t ny = (size_t)M * ldo * ob;
    const auto r1 = download<uint8_t>(y1.get(), ny);
    const bool ok = r1 == download<uint8_t>(y2.get(), ny) && r1 == download<uint8_t>(y3.get(), ny);
    const bool to = download<int>(err.get(), 1)[0] != 0;
    cases++;
    bad += !ok || to;
    if (!ok || to || getenv("KORAT_TEST_V"))
      printf("skinny M %2d (row tiles), K %5d N %5d w %d mode %d layout %d x8 %d: output %s%s\n", M, K, N, (int)wt, mode, (int)wl, (int)x8,
             ok ? "identical" : "MISMATCH", to ? " (barrier timed out)" : "");
  };
  const int before3 = cases;
  if (kern::seg_has(0x840)) {
    for (int M : {17, 20, 31, 32, 33, 40, 49, 63, 64}) {
      for (WT wt : {WT::BF16, WT::I8, WT::FP8, WT::I4})
        for (int mode = 0; mode < 4; mode++)
          for (kern::Layout wl : {kern::Layout::Rows, kern::Layout::Frag})
            for (int K : {1024, 4096, 12288, 17408})
              for (int N : {64, 1056, 4096}) tiles(M, K, N, wt, mode, wl, false);
      if (kern::seg_has(0x940))
        for (WT wt : a8)
          for (int mode = 0; mode < 4; mode++)
            for (kern::Layout wl : {kern::Layout::Rows, kern::Layout::Frag})
              for (int K : {1024, 4096, 12288, 17408})
                for (int N : {64, 1056, 4096}) tiles(M, K, N, wt, mode, wl, true);
    }
    printf("row tiles (17-64 rows): %d cases\n", cases - before3);
    // (four row tiles: not int4 weights, and N a multiple of 64 - 2 of the 3 here)
    const int want = 4 * (4 * 4 * 2 * 3 * 3) + 5 * (3 * 4 * 2 * 3 * 2) + (kern::seg_has(0x940) ? 4 * (na * 4 * 2 * 3 * 3) + 5 * (na * 4 * 2 * 3 * 2) : 0);
    if (!test_part(false) && cases - before3 != want) { printf("row tiles: %d of %d cases ran\n", cases - before3, want); bad++; }
  }
  if (!test_part(false) && cases - before2 < 5 * (4 * 4 * 2 * 3 * 3 + 3 * 2 * 3 * 2)) { printf("row blocks: cases missing\n"); bad++; }
  printf("test-seg-rows: %d cases, %s\n", cases, bad ? "FAILED" : "all identical");
  return bad ? 1 : 0;
}

// test-pack12: bf16 weights in 12 bits (kern::Layout::Pack12, no loss). Unpacked they are the weights that were packed; the decode
// kernel's units on them give the sums of k_gemv / k_skinny on the plain weights: 1 row (behind its prologue and from the row in
// LDS), 2-64 rows, every output mode, few and many weights that no code says (zeros of both signs, denormals, large ones). A matrix
// with more of them than a tile's table or list takes is refused
static int test_pack12() {
  device_init();
  std::mt19937 rng(getenv("KORAT_TEST_SEED") ? atoi(getenv("KORAT_TEST_SEED")) : 11);
  std::normal_distribution<float> nd(0.f, 1.f);
  DBuf bar(4096, false), err(64, false);
  HIP_CHECK(hipMemsetAsync(bar.get(), 0, 4096, st_main()));
  HIP_CHECK(hipMemsetAsync(err.get(), 0, 64, st_main()));
  unsigned base = 0, seq = 0;
  int bad = 0, cases = 0, sums = 0;
  auto same = [&](DBuf& x, DBuf& y, size_t n) { return download<uint8_t>(x.get(), n) == download<uint8_t>(y.get(), n); };
  auto note = [&](bool ok, const char* what, int M, int K, int N, int mode, kern::Layout wl, int odd) {
    cases++;
    bad += !ok;
    if (!ok || getenv("KORAT_TEST_V"))
      printf("%s M %2d K %5d N %5d mode %d layout %d odd %d: %s\n", what, M, K, N, mode, (int)wl, odd, ok ? "identical" : "MISMATCH");
  };
  // odd: distinct weights a tile gets at random places on top of the plain ones, one in `every`
  auto weights = [&](int K, int N, kern::Layout wl, int odd, int every = 1500) {
    std::vector<uint16_t> w(kern::lay_bytes(wl, N, (int64_t)K * 2) / 2);
    for (int r0 = 0; r0 < N; r0 += 16) {
      std::vector<uint16_t> t(odd);
      for (int i = 0; i < odd; i++)
        t[i] = i == 0 ? 0 : i == 1 ? 0x8000 : i % 3 == 0 ? (uint16_t)(1 + rng() % 127) : i % 3 == 1 ? f2bf(nd(rng) * 3e4f) : f2bf(nd(rng) * 1e-9f);
      for (int r = r0; r < r0 + 16; r++) {
        const float s = std::exp2(-(float)(rng() % 9)) * 0.1f;  // (every row its own size: its own base)
        for (int k = 0; k < K; k++)
          w[(kern::lay_row(wl, r, (int64_t)K * 2) + kern::lay_col(wl, k / 8)) / 2 + k % 8] =
              odd && rng() % every == 0 ? t[rng() % odd] : f2bf(nd(rng) * s);
      }
    }
    return w;
  };
  // tiles whose table or list cannot hold what no code says, counted here from the format's description: a row's base b is the one that leaves
  // the fewest of its weights out (the lowest of equals), exponents 2 b + 1 .. 2 b + 15 have codes, equal weights share an entry of the
  // table, the list has one for each pair of weights with an escape
  auto refused = [&](const std::vector<uint16_t>& w, int K, int N, kern::Layout wl) {
    int n = 0;
    for (int r0 = 0; r0 < N; r0 += 16) {
      std::set<uint16_t> t;
      int pairs = 0;
      for (int r = r0; r < r0 + 16; r++) {
        int h[256] = {}, best = -1, B = 0;
        auto at = [&](int k) { return w[(kern::lay_row(wl, r, (int64_t)K * 2) + kern::lay_col(wl, k / 8)) / 2 + k % 8]; };
        for (int k = 0; k < K; k++) h[at(k) >> 7 & 255]++;
        for (int b = 0; b <= 120; b++) {
          int in = 0;
          for (int e = 2 * b + 1; e <= 2 * b + 15; e++) in += h[e];
          if (in > best) best = in, B = 2 * b;
        }
        auto out = [&](int k) { const int e = at(k) >> 7 & 255; return e <= B || e > B + 15; };
        for (int k = 0; k < K; k++)
          if (out(k)) t.insert(at(k));
        for (int k = 0; k < K; k += 2) pairs += out(k) || out(k + 1);
      }
      n += (int)t.size() > kern::Pack12::kEsc || pairs > kern::Pack12::list(K);
    }
    return n;
  };
  auto pack = [&](DBuf& pk, const void* w, kern::Layout wl, int N, int K) {
    DBuf over(4);
    over.zero();
    pk = DBuf((size_t)kern::Pack12::size(N, K));
    datapath::pack12_device(pk.get(), pk.as<uint8_t>() + kern::Pack12::bytes(N, K), w, wl, N, K, over.as<int>(), st_main());
    return download<int>(over.get(), 1)[0];
  };
  for (kern::Layout wl : {kern::Layout::Rows, kern::Layout::Frag})
    for (int K : {512, 1024, 4096, 12288, 17408})
      for (int N : {64, 1088, 4096}) {
        if (N * (int64_t)K > 4096 * 4096) continue;
        for (int odd : {0, 2, 60, 90}) {
          const std::vector<uint16_t> hw = weights(K, N, wl, odd);
          DBuf dw = upload(hw), pk, back((size_t)kern::lay_bytes(wl, N, (int64_t)K * 2));
          const int over = pack(pk, dw.get(), wl, N, K), want = refused(hw, K, N, wl);
          note(over == want, "tiles refused", 0, K, N, 0, wl, odd);
          if (want) {  // (its matrix stays plain)
            printf("K %d N %d layout %d odd %d: %d tiles refused, %d expected\n", K, N, (int)wl, odd, over, want);
            continue;
          }
          const float* const head = (const float*)(pk.as<uint8_t>() + kern::Pack12::bytes(N, K));
          datapath::unpack12_device(back.get(), wl, pk.get(), head, 0, N, K, st_main());
          note(over == 0 && same(dw, back, dw.size()), "round trip", 0, K, N, 0, wl, odd);
          if (N > 64) {  // (from the second fragment on)
            datapath::unpack12_device(back.get(), wl, pk.get(), head, 64, N - 64, K, st_main());
            const size_t o = (size_t)64 * K * 2;
            note(download<uint8_t>(dw.as<uint8_t>() + o, dw.size() - o) == download<uint8_t>(back.get(), dw.size() - o), "slice", 0, K, N, 0, wl, odd);
          }
          for (int M : {1, 2, 3, 4, 5, 8, 11, 16, 17, 24, 32, 33, 48, 64})
            for (int sk = 0; sk < 2; sk++)
              for (int mode = 0; mode < 4; mode++) {
                const bool glu = mode == 3;
                if (sk ? M < 2 : M > 4) continue;
                if (M > 4 && (cases + mode) % 2) continue;  // (every other one: the rest differs by the mode alone)
                const int64_t ldx = M == 1 ? K : K + 16, ldo = (glu ? N / 2 : N) + (M == 1 ? 0 : 8);
                std::vector<uint16_t> x((size_t)M * ldx);
                for (auto& v : x) v = f2bf(nd(rng) * (rng() % 97 == 0 ? 40.f : 2.f));
                std::vector<float> o0((size_t)M * ldo);
                for (auto& v : o0) v = nd(rng);
                DBuf dx = upload(x), y1 = upload(o0), y2 = upload(o0), y3 = upload(o0), xr((size_t)K * 2);
                kern::GemvA v;
                v.x = dx.get(); v.ldx = ldx; v.w = dw.get(); v.ldw = K; v.wl = wl; v.M = M; v.N = N; v.K = K; v.ldo = ldo; v.swiglu = glu;
                v.mode = mode == 1 ? kern::OutMode::StoreF32 : mode == 2 ? kern::OutMode::AddF32 : kern::OutMode::StoreBF16;
                kern::GemvA p = v;
                p.w = pk.get(); p.wl = kern::Layout::Pack12; p.sw = head;
                v.out = y1.get();
                p.out = y2.get();
                if (!(sk ? kern::seg_skinny_ok(p) : kern::seg_gemv_ok(p))) continue;
                if (sk) kern::gemm_skinny(v, st_main(), 0);
                else kern::gemv(v, st_main());
                kern::SegStage S[2];
                S[0].g = p;
                if (M == 1) {
                  S[0].pro = (int)kern::Pro::BF16; S[0].px = dx.get(); S[0].pK = K; S[0].xr = xr.as<bf16_t>();
                } else {
                  S[0].mrows = M; S[0].sk = sk;
                }
                S[0].cl = (int)(rng() % 2);
                S[1] = S[0];
                if (M == 1) S[1].pro = -1, S[1].row = 0;
                S[1].g.out = y3.get(); S[1].bar = true; S[1].cl = 0;
                kern::SegPlan pl;
                pl.compute = 16 + (int)(rng() % 100); pl.stream = (int)(rng() % 9); pl.win_chunks = 64;
                const int res = kern::seg_resident(kern::seg_lds(S, 2), device::gpu().wgps);
                pl.stream = std::min(pl.stream, res / 20);
                pl.compute = std::min(pl.compute, res - pl.stream);
                kern::seg_run(S, 2, pl, bar.as<unsigned>(), err.as<int>(), base, seq++, st_main());
                const size_t ny = (size_t)M * ldo * (glu || mode == 0 ? 2 : 4);
                const bool to = download<int>(err.get(), 1)[0] != 0;
                sums++;
                note(!to && same(y1, y2, ny) && same(y1, y3, ny), to ? "barrier timed out" : sk ? "skinny" : "gemv", M, K, N, mode, wl, odd);
              }
        }
        const std::vector<uint16_t> hw = weights(K, N, wl, 400, 61);
        DBuf dw = upload(hw), pk;
        const int over = pack(pk, dw.get(), wl, N, K), want = refused(hw, K, N, wl);
        note(over == want && (want > 0 || K < 1024), "tiles refused", 0, K, N, 0, wl, 400);
      }
  if (sums < 2 * 11 * 3 * 40) { printf("only %d cases with units ran\n", sums); bad++; }
  printf("test-pack12: %d cases (%d launches of units), %s\n", cases, sums, bad ? "FAILED" : "all identical");
  return bad ? 1 : 0;
}

// test-seg-x: the step stages of the persistent decode kernel against the kernels they replace: rows bf16 -> fp32
// (k_bf16_rows_to_f32), the row gather (k_gather_rows), q / k norm + RoPE + K / V cache writes (k_qkv_cache), decode
// attention (k_attn_dec_w + k_attn_dec_comb), top-k (k_topk_rows). Every
// output buffer byte for byte, with 1-60 compute workgroups.
static int test_seg_x() {
  device_init();
  std::mt19937 rng(getenv("KORAT_TEST_SEED") ? atoi(getenv("KORAT_TEST_SEED")) : 7);
  std::normal_distribution<float> nd(0.f, 1.f);
  DBuf bar(4096, false), err(64, false);
  HIP_CHECK(hipMemsetAsync(bar.get(), 0, 4096, st_main()));
  HIP_CHECK(hipMemsetAsync(err.get(), 0, 64, st_main()));
  unsigned base = 0, seq = 0;
  int bad = 0, cases = 0;
  auto launch = [&](kern::SegStage& S) {
    kern::SegPlan p;
    p.compute = 1 + (int)(rng() % 60); p.stream = (int)(rng() % 3); p.win_chunks = 64;
    kern::seg_run(&S, 1, p, bar.as<unsigned>(), err.as<int>(), base, seq++, st_main());
  };
  auto same = [&](DBuf& x, DBuf& y, size_t n) { return download<uint8_t>(x.get(), n) == download<uint8_t>(y.get(), n); };
  auto report = [&](bool ok, const char* what, int a, int b, int c) {
    cases++;
    bad += !ok;
    if (!ok || getenv("KORAT_TEST_V")) printf("%s %d %d %d: %s\n", what, a, b, c, ok ? "identical" : "MISMATCH");
  };
  auto bfrow = [&](size_t n) {  // bf16 values, some of them NaN, inf, zeros and denormals
    std::vector<uint16_t> v(n);
    for (auto& e : v) {
      const unsigned k = rng() % 400;
      e = k == 0 ? 0x7fc1 : k == 1 ? 0xff81 : k == 2 ? 0x7f80 : k == 3 ? 0x8000 : k == 4 ? 0x0001 : f2bf(nd(rng) * (k < 12 ? 30.f : 1.f));
    }
    return v;
  };
  // rows bf16 -> fp32
  for (int M : {1, 2, 5, 16})
    for (int N : {8, 1024, 2048, 4096, 5120, 6152})
      for (int rep : {1, 4}) {
        DBuf dx = upload(bfrow((size_t)M * N));
        const size_t nb = (size_t)M * rep * N * 4;
        std::vector<uint8_t> junk(nb);
        for (auto& e : junk) e = (uint8_t)rng();
        DBuf y1 = upload(junk), y2 = upload(junk);
        kern::bf16_rows_to_f32(dx.as<bf16_t>(), M, N, rep, y1.as<float>(), 64, st_main());
        kern::SegStage S;
        if (!kern::seg_x_rows_f32(S.x, dx.as<bf16_t>(), M, N, rep, y2.as<float>())) { report(false, "rows_f32 refused", M, N, rep); continue; }
        launch(S);
        report(same(y1, y2, nb), "rows_f32", M, N, rep);
      }
  // row gather
  for (int n : {1, 3, 16})
    for (int rb : {16, 4096, 16384, 20480, 16400})
      for (int rows : {16, 100}) {
        std::vector<uint8_t> src((size_t)rows * rb), junk((size_t)n * rb);
        for (auto& e : src) e = (uint8_t)rng();
        for (auto& e : junk) e = (uint8_t)rng();
        std::vector<int> idx(n);
        for (auto& e : idx) e = (int)(rng() % rows);
        DBuf ds = upload(src), di = upload(idx), y1 = upload(junk), y2 = upload(junk);
        kern::gather_rows(ds.get(), y1.get(), di.as<int>(), n, rb, st_main());
        kern::SegStage S;
        if (!kern::seg_x_gather(S.x, ds.get(), y2.get(), di.as<int>(), n, rb)) { report(false, "gather refused", n, rb, rows); continue; }
        launch(S);
        report(same(y1, y2, junk.size()), "gather", n, rb, rows);
      }
  // q / k norm + RoPE + cache writes
  for (int M : {1, 2, 7, 16})
    for (int heads : {16, 8, 24})
      for (int kvh : {4, 2, 8})
        for (int rot : {64, 0, 32, 256}) {
          if (heads % kvh) continue;
          const int D = 256, ld = 2 * heads * D + 2 * kvh * D + 16 * (int)(rng() % 3), ldq = heads * D + 16 * (int)(rng() % 3);
          const int slots = 20, maxp = 6, pages = slots * maxp;
          std::vector<float> qw(D), kw(D), cs((size_t)M * std::max(rot / 2, 1) * 2);
          for (auto& e : qw) e = 1.f + 0.3f * nd(rng);
          for (auto& e : kw) e = 1.f + 0.3f * nd(rng);
          for (size_t i = 0; i < cs.size() / 2; i++) {
            const float a = (float)(rng() % 100000) * 1e-3f;
            cs[2 * i] = std::cos(a); cs[2 * i + 1] = std::sin(a);
          }
          std::vector<int> ptab(pages), slot(M), pos(M);
          for (int i = 0; i < pages; i++) ptab[i] = i;
          std::shuffle(ptab.begin(), ptab.end(), rng);
          std::vector<int> sl(slots);
          for (int i = 0; i < slots; i++) sl[i] = i;
          std::shuffle(sl.begin(), sl.end(), rng);
          for (int m = 0; m < M; m++) slot[m] = sl[m], pos[m] = (int)(rng() % (maxp * kern::KV_PAGE));
          const size_t pool = (size_t)pages * kvh * kern::KV_PAGE * D * 2;
          std::vector<uint8_t> junk(pool), qj((size_t)M * ldq * 2);
          for (auto& e : junk) e = (uint8_t)rng();
          for (auto& e : qj) e = (uint8_t)rng();
          std::vector<uint16_t> x = bfrow((size_t)M * ld);
          if (rng() % 3 == 0)  // a row of tiny values: the reciprocal square root's denormal path
            for (int i = 0; i < ld; i++) x[i] = f2bf(nd(rng) * 1e-22f);
          DBuf dx = upload(x), dqw = upload(qw), dkw = upload(kw), dcs = upload(cs), dpt = upload(ptab), dsl = upload(slot), dpo = upload(pos);
          DBuf k1 = upload(junk), v1 = upload(junk), k2 = upload(junk), v2 = upload(junk), q1 = upload(qj), q2 = upload(qj);
          kern::QKVCacheA a;
          a.qkv = dx.as<bf16_t>(); a.ld = ld; a.M = M; a.heads = heads; a.kv_heads = kvh; a.D = D; a.rot = rot;
          a.qw = dqw.as<float>(); a.kw = dkw.as<float>(); a.eps = 1e-6f; a.cs = dcs.as<float>();
          a.slot = dsl.as<int>(); a.pos = dpo.as<int>(); a.ldq = ldq;
          a.kv.ptab = dpt.as<int>(); a.kv.maxp = maxp; a.kv.kv_heads = kvh;
          a.q_out = q1.as<bf16_t>(); a.kv.k = k1.as<bf16_t>(); a.kv.v = v1.as<bf16_t>();
          kern::qkv_cache(a, st_main());
          a.q_out = q2.as<bf16_t>(); a.kv.k = k2.as<bf16_t>(); a.kv.v = v2.as<bf16_t>();
          kern::SegStage S;
          if (!kern::seg_x_qkv(S.x, a)) { report(false, "qkv refused", M, heads, rot); continue; }
          launch(S);
          const bool okq = same(q1, q2, qj.size()), okk = same(k1, k2, pool), okv = same(v1, v2, pool);
          if (!(okq && okk && okv)) printf("  q %s, K %s, V %s (kv heads %d)\n", okq ? "ok" : "MISMATCH", okk ? "ok" : "MISMATCH", okv ? "ok" : "MISMATCH", kvh);
          report(okq && okk && okv, "qkv", M, heads, rot);
        }
  // decode attention: the splits' partials and the merged rows against k_attn_dec_w + k_attn_dec_comb
  for (int items : {1, 3, 16})
    for (auto hk : {std::pair<int, int>{16, 4}, {8, 8}, {16, 1}, {24, 8}})
      for (auto pl : {std::pair<int, int>{1, 5}, {2, 3}, {5, 1}, {3, 2}, {8, 1}})
        for (int gated = 0; gated < 2; gated++) {
          const int heads = hk.first, kvh = hk.second, D = 256, slots = 20, maxp = 5, pages = slots * maxp;
          const int ldq = heads * D + 16 * (int)(rng() % 3), ldo = heads * D + 16 * (int)(rng() % 3), ldg = heads * 2 * D + 16 * (int)(rng() % 3);
          const size_t pool = (size_t)pages * kvh * kern::KV_PAGE * D;
          std::vector<uint16_t> kp(pool), vp(pool), q((size_t)items * ldq), g((size_t)items * ldg);
          const bool big = rng() % 2;  // some pages with much larger keys: the running max moves by more than 8
          for (size_t i = 0; i < pool; i++) {
            const float sc = big && (i / ((size_t)kern::KV_PAGE * D * kvh)) % 3 == 1 ? 9.f : 1.f;
            kp[i] = f2bf(nd(rng) * sc); vp[i] = f2bf(nd(rng));
          }
          for (auto& e : q) e = f2bf(nd(rng) * 1.5f);
          for (auto& e : g) e = f2bf(nd(rng) * 2.f);
          std::vector<int> ptab(pages), slot(items), len(items), sl(slots);
          for (int i = 0; i < pages; i++) ptab[i] = i;
          std::shuffle(ptab.begin(), ptab.end(), rng);
          for (int i = 0; i < slots; i++) sl[i] = i;
          std::shuffle(sl.begin(), sl.end(), rng);
          int max_len = 0;
          for (int i = 0; i < items; i++) {
            slot[i] = sl[i];
            len[i] = rng() % 4 == 0 ? maxp * kern::KV_PAGE : 1 + (int)(rng() % (maxp * kern::KV_PAGE));
            max_len = std::max(max_len, len[i]);
          }
          kern::AttnDecPlan p;
          p.w = true; p.ns = pl.first; p.ppw = pl.second;
          const size_t sb = kern::attn_decode_scratch(items, heads, p.ns), ob = (size_t)items * ldo * 2;
          std::vector<uint8_t> sj(sb), oj(ob);
          for (auto& e : sj) e = (uint8_t)rng();
          for (auto& e : oj) e = (uint8_t)rng();
          DBuf dk = upload(kp), dv = upload(vp), dq = upload(q), dg = upload(g), dpt = upload(ptab), dsl = upload(slot), dln = upload(len);
          DBuf s1 = upload(sj), s2 = upload(sj), o1 = upload(oj), o2 = upload(oj);
          kern::AttnDecA a;
          a.q = dq.as<bf16_t>(); a.ldq = ldq;
          a.kv.k = dk.as<bf16_t>(); a.kv.v = dv.as<bf16_t>(); a.kv.ptab = dpt.as<int>(); a.kv.maxp = maxp; a.kv.kv_heads = kvh;
          a.slot = dsl.as<int>(); a.len = dln.as<int>();
          a.items = items; a.heads = heads; a.kv_heads = kvh; a.max_len = max_len; a.scale = 1.f / 16.f;
          a.ldo = ldo;
          if (gated) a.gate = dg.as<bf16_t>(), a.ldg = ldg, a.ghs = 2 * D;
          a.out = o1.as<bf16_t>(); a.scratch = s1.as<float>();
          kern::attn_decode(a, p, st_main());
          a.out = o2.as<bf16_t>(); a.scratch = s2.as<float>();
          kern::SegStage S[2];
          if (!kern::seg_x_attn(S[0].x, a, p.ns, p.ppw) || !kern::seg_x_attn_merge(S[1].x, a, p.ns)) { report(false, "attention refused", items, heads, p.ns); continue; }
          kern::SegPlan sp;
          sp.compute = 1 + (int)(rng() % 60); sp.stream = (int)(rng() % 3); sp.win_chunks = 64;
          kern::seg_run(S, 2, sp, bar.as<unsigned>(), err.as<int>(), base, seq++, st_main());
          const size_t used = (size_t)items * heads * p.ns * 1032;
          const bool oks = same(s1, s2, used), oko = same(o1, o2, ob);
          if (!(oks && oko)) printf("  partials %s, rows %s (kv heads %d, %d x %d pages, gate %d, wg %d)\n", oks ? "ok" : "MISMATCH", oko ? "ok" : "MISMATCH", kvh, p.ns, p.ppw, gated, sp.compute);
          report(oks && oko, "attention", items, heads, p.ns);
        }
  // top-k of logits rows against the one-block kernel (test-topk's rows: bf16 ties, unaligned rows, one value, masked
  // rows, zeros / NaN, heavy ties), every J; one scratch for all, which every case must leave zeroed (histogram, counters)
  {
    DBuf tks(kern::seg_topk_scratch(kern::kSegMaxRows), false);
    HIP_CHECK(hipMemsetAsync(tks.get(), 0, tks.size(), st_main()));
    struct Case { int V, R, K, kind; };
    const std::vector<Case> tc = {
        {248320, 1, 256, 0}, {248320, 4, 256, 0}, {248320, 3, 1, 0}, {248320, 2, 1024, 0}, {248320, 2, 20, 1},
        {151936, 5, 256, 0}, {4096, 2, 256, 0}, {4097, 3, 300, 0}, {1000, 2, 1000, 0}, {100, 1, 7, 0},
        {248320, 2, 256, 2}, {248320, 2, 1024, 3}, {248320, 1, 256, 4}, {65536, 3, 512, 5}, {248320, 16, 256, 0},
        {5000, 7, 1, 2}, {262144, 1, 64, 0}};
    for (const Case& c : tc) {
      const int64_t ld = c.V + (c.kind == 1 ? 3 : 0);
      std::vector<float> x((size_t)c.R * ld, 0.f);
      for (int r = 0; r < c.R; r++)
        for (int i = 0; i < c.V; i++) {
          float v = bf2f(f2bf(nd(rng) * 3.f + (rng() % 5000 == 0 ? 12.f : 0.f)));
          if (c.kind == 2) v = 1.5f;
          if (c.kind == 3) v = i % 997 == 0 ? v : -INFINITY;
          if (c.kind == 4) v = i % 3 == 0 ? 0.f : (i % 3 == 1 ? -0.f : (i % 1001 == 0 ? NAN : v));
          if (c.kind == 5) v = (float)(i % 50);
          x[(size_t)r * ld + i] = v;
        }
      DBuf dx = upload(x);
      const size_t ob = (size_t)c.R * c.K * 4;
      DBuf v1(ob, false), i1(ob, false);
      kern::topk_rows_ref(dx.as<float>(), ld, c.R, c.V, c.K, v1.as<float>(), i1.as<int>(), st_main());
      for (int J : {1, 2, 4}) {
        DBuf v2(ob, false), i2(ob, false);
        HIP_CHECK(hipMemsetAsync(v2.get(), 0xff, ob, st_main()));
        HIP_CHECK(hipMemsetAsync(i2.get(), 0xff, ob, st_main()));
        kern::SegStage S[3];
        kern::SegX xs[3];
        if (!kern::seg_x_topk(xs, dx.as<float>(), ld, c.R, c.V, c.K, v2.as<float>(), i2.as<int>(), tks.get(), J)) {
          report(false, "topk refused", c.V, c.R, J);
          continue;
        }
        for (int i = 0; i < 3; i++) S[i].x = xs[i];
        kern::SegPlan sp;
        sp.compute = 1 + (int)(rng() % 60); sp.stream = (int)(rng() % 3); sp.win_chunks = 64;
        kern::seg_run(S, 3, sp, bar.as<unsigned>(), err.as<int>(), base, seq++, st_main());
        const bool okv = same(v1, v2, ob), oki = same(i1, i2, ob);
        auto sc = download<uint8_t>(tks.get(), tks.size());
        bool clean = true;
        for (int r = 0; r < kern::kSegMaxRows && clean; r++)
          for (size_t b = 0; b < 16400 && clean; b++) clean = sc[(size_t)r * kern::seg_topk_scratch(1) + b] == 0;
        if (!(okv && oki && clean))
          printf("  topk V %d R %d K %d kind %d J %d wg %d: values %s, indices %s, scratch %s\n", c.V, c.R, c.K, c.kind, J,
                 sp.compute, okv ? "ok" : "MISMATCH", oki ? "ok" : "MISMATCH", clean ? "zero" : "NOT ZERO");
        if (!clean) HIP_CHECK(hipMemsetAsync(tks.get(), 0, tks.size(), st_main()));
        report(okv && oki && clean, "topk", c.V, c.R, c.K);
      }
    }
  }
  if (download<int>(err.get(), 1)[0]) printf("a barrier wait timed out\n"), bad++;
  printf("test-seg-x: %d cases, %s\n", cases, bad ? "FAILED" : "all identical");
  return bad ? 1 : 0;
}

// test-seg-hc: the hyper-connection as segment stages (rt::seg_hc + rt::seg_inject in a scope) against k_hc_down +
// k_hc_up_mix + k_hc_inject: d, rs, mixed, inj and the updated streams, byte for byte, one row and M rows; and, for the
// shapes the fused kernels do not take, the stages of rt::seg_hc's chain against k_hc_norm + k_gemv + k_hc_act +
// k_gemv + k_hc_mix + k_hc_inject
static int test_seg_hc() {
  device_init();
  std::mt19937 rng(11);
  std::normal_distribution<float> nd(0.f, 1.f);
  int bad = 0, cases = 0;
  const int S = 4, H = 2048, R = 256, SH = S * H;
  auto weights = [&](WT wt, size_t bytes, float sd) {
    std::vector<uint8_t> w(bytes);
    if (wt == WT::BF16) {
      auto* p = (uint16_t*)w.data();
      for (size_t i = 0; i < w.size() / 2; i++) p[i] = f2bf(nd(rng) * sd);
    } else {
      for (auto& v : w) { v = (uint8_t)rng(); if (wt == WT::FP8 && (v & 0x7f) == 0x7f) v = 0x35; }
    }
    return w;
  };
  // chain: the reference is the chain of launches, the stages are rt::seg_hc's chain; else the fused kernels
  auto run = [&](WT wd, WT wu, int M, int inj, int Nd, bool chain) {
    std::vector<float> x((size_t)M * SH), wn(SH), swd(Nd), swu(SH), o((size_t)M * H);
    for (auto& v : x) v = nd(rng) * (rng() % 61 == 0 ? 30.f : 1.f);
    for (auto& v : wn) v = 1.f + 0.2f * nd(rng);
    for (auto& v : swd) v = std::exp(nd(rng)) * 1e-2f;
    for (auto& v : swu) v = std::exp(nd(rng)) * 1e-2f;
    for (auto& v : o) v = nd(rng);
    const std::vector<uint8_t> w1 = weights(wd, (size_t)Nd * SH * kern::dt_bits(wd) / 8, 0.02f);
    const std::vector<uint8_t> w2 = weights(wu, (size_t)SH * R * kern::dt_bits(wu) / 8, 0.05f);
    DBuf dwn = upload(wn), dsw = upload(swd), dsu = upload(swu), dw1 = upload(w1), dw2 = upload(w2), dox = upload(o);
    struct Out { std::vector<uint8_t> d, rs, mixed, inj, x; };
    Out res[2];
    for (int path = 0; path < 2; path++) {
      DBuf dx = upload(x), d((size_t)M * Nd * 4), rs((size_t)M * S * 4), mixed((size_t)M * H * 4), dinj((size_t)M * S * 4);
      for (DBuf* b : {&d, &rs, &mixed, &dinj}) HIP_CHECK(hipMemsetAsync(b->get(), 0x7f, b->size(), st_main()));
      kern::HcFusedA f;
      f.x = dx.as<float>(); f.M = M; f.S = S; f.H = H; f.wn = dwn.as<float>(); f.eps = 1e-6f;
      f.wd = dw1.get(); f.wtd = wd; f.swd = dsw.as<float>(); f.Nd = Nd;
      f.wu = dw2.get(); f.wtu = wu; f.swu = wu == WT::BF16 ? nullptr : dsu.as<float>(); f.R = R;
      f.d = d.as<float>(); f.rs = rs.as<float>(); f.mixed = mixed.as<float>(); f.inj = inj ? dinj.as<float>() : nullptr;
      if (!chain && !kern::hc_fused_supported(f.wtd, f.wtu, M, S, H, R)) return;
      if (chain && (!kern::seg_hc_ok(f) || !kern::gemv_supported(WT::BF16, wd, M, SH) || !kern::gemv_supported(WT::BF16, wu, M, R))) return;
      if (path == 0 && chain) {
        DBuf nb((size_t)M * SH * 2), a((size_t)M * R * 2), u((size_t)M * SH * 4);
        kern::hc_norm(f.x, M, S, H, f.wn, f.eps, nb.as<bf16_t>(), f.rs, st_main());
        kern::GemvA g;
        g.x = nb.get(); g.ldx = SH; g.xt = WT::BF16; g.w = f.wd; g.ldw = SH; g.wt = wd; g.sw = f.swd;
        g.M = M; g.N = Nd; g.K = SH; g.out = f.d; g.ldo = Nd; g.mode = kern::OutMode::StoreF32;
        kern::gemv(g, st_main());
        kern::hc_act(f.d, Nd, M, R, S, a.as<bf16_t>(), f.inj, st_main());
        kern::GemvA h;
        h.x = a.get(); h.ldx = R; h.xt = WT::BF16; h.w = f.wu; h.ldw = R; h.wt = wu; h.sw = f.swu;
        h.M = M; h.N = SH; h.K = R; h.out = u.get(); h.ldo = SH; h.mode = kern::OutMode::StoreF32;
        kern::gemv(h, st_main());
        kern::hc_mix(f.x, u.as<float>(), f.rs, f.wn, M, S, H, f.mixed, st_main());
        if (inj) kern::hc_inject(dx.as<float>(), dox.as<float>(), dinj.as<float>(), M, S, H, st_main());
        HIP_CHECK(hipStreamSynchronize(st_main()));  // (nb, a, u live until here)
      } else if (path == 0) {
        kern::hc_down(f, st_main());
        kern::hc_up_mix(f, st_main());
        if (inj) kern::hc_inject(dx.as<float>(), dox.as<float>(), dinj.as<float>(), M, S, H, st_main());
      } else {
        if (!kern::seg_hc_ok(f)) {  // (M rows: up to 4 with quantised weights)
          if (wd == WT::BF16 || M <= 4) { printf("w %d M %d: seg_hc_ok refuses\n", (int)wd, M); bad++; }
          return;
        }
        DBuf scr(kern::seg_hc_scratch(f));
        {
          rt::SegScope sc(true);
          bool q = rt::seg_hc(f, scr.get(), chain);
          if (inj) q &= rt::seg_inject(dx.as<float>(), dox.as<float>(), dinj.as<float>(), M, S, H);
          if (!q) { printf("w %d M %d: not queued\n", (int)wd, M); bad++; }
        }
      }
      res[path] = {download<uint8_t>(d.get(), d.size()), download<uint8_t>(rs.get(), rs.size()),
                   download<uint8_t>(mixed.get(), mixed.size()), download<uint8_t>(dinj.get(), dinj.size()),
                   download<uint8_t>(dx.get(), dx.size())};
      if (path == 1) {
        cases++;
        const Out& a = res[0];
        const Out& b = res[1];
        const bool ok = a.d == b.d && a.rs == b.rs && a.mixed == b.mixed && (!inj || (a.inj == b.inj && a.x == b.x));
        bad += !ok;
        if (!ok || getenv("KORAT_TEST_V"))
          printf("%s w %d / %d M %d inj %d Nd %d: d %s rs %s mixed %s inj %s x %s\n", chain ? "chain" : "fused", (int)wd, (int)wu, M, inj, Nd,
                 a.d == b.d ? "ok" : "DIFF", a.rs == b.rs ? "ok" : "DIFF", a.mixed == b.mixed ? "ok" : "DIFF",
                 a.inj == b.inj ? "ok" : "DIFF", a.x == b.x ? "ok" : "DIFF");
      }
    }
  };
  for (WT wd : {WT::BF16, WT::I8, WT::FP8, WT::I4})
    for (int M : {1, 2, 3, 4, 5, 8})
      for (int inj : {1, 0}) run(wd, WT::BF16, M, inj, 288, false);
  const int fused = cases;

  if (kern::seg_has(0x200)) {
    for (WT wd : {WT::BF16, WT::I8, WT::FP8, WT::I4})
      for (WT wu : {WT::I8, WT::FP8, WT::I4, WT::BF16})
        for (int M : {1, 2, 3, 4, 8})
          for (int inj : {1, 0})
            for (int Nd : {260, 288}) run(wd, wu, M, inj, Nd, true);
    const int want = 4 * 4 * 4 * 2 * 2 + 2 * 2;  // (M 8: bf16 weights on both sides)
    if (cases - fused != want) { printf("chain: %d of %d cases ran\n", cases - fused, want); bad++; }
  }
  // the chain's own steps as stages (rt::seg_hc_norm / seg_hc_act / seg_hc_mix), its linears and their rotations (group)
  // queued between them as the model queues them: GEMV units up to 8 rows where the kernel takes them (else k_gemv), skinny
  // units above. a8: the linears with 8-bit weights on 8-bit activations, whose stages are in other builds of the kernel
  // than the chain's, so the queue has to cut between them (runtime/seg.cpp seg_room)
  auto steps = [&](WT wd, WT wu, int M, int inj, int Nd, int group, bool a8) {
    const bool sk = M > 8;
    std::vector<float> x((size_t)M * SH), wn(SH), swd(Nd), swu(SH), o((size_t)M * H);
    for (auto& v : x) v = nd(rng) * (rng() % 61 == 0 ? 30.f : 1.f);
    for (auto& v : wn) v = 1.f + 0.2f * nd(rng);
    for (auto& v : swd) v = std::exp(nd(rng)) * 1e-2f;
    for (auto& v : swu) v = std::exp(nd(rng)) * 1e-2f;
    for (auto& v : o) v = nd(rng);
    const std::vector<uint8_t> w1 = weights(wd, (size_t)Nd * SH * kern::dt_bits(wd) / 8, 0.02f);
    const std::vector<uint8_t> w2 = weights(wu, (size_t)SH * R * kern::dt_bits(wu) / 8, 0.05f);
    DBuf dwn = upload(wn), dsw = upload(swd), dsu = upload(swu), dw1 = upload(w1), dw2 = upload(w2), dox = upload(o);
    struct Out { std::vector<uint8_t> d, rs, mixed, inj, x; };
    Out res[2];
    bool all = true;  // (every step queued)
    for (int path = 0; path < 2; path++) {
      DBuf dx = upload(x), d((size_t)M * Nd * 4), rs((size_t)M * S * 4), mixed((size_t)M * H * 4), dinj((size_t)M * S * 4);
      DBuf nb((size_t)M * SH * 2), r1((size_t)M * SH * 2), ac((size_t)M * R * 2), r2((size_t)M * R * 2), u((size_t)M * SH * 4);
      for (DBuf* b : {&d, &rs, &mixed, &dinj, &nb, &r1, &ac, &r2, &u}) HIP_CHECK(hipMemsetAsync(b->get(), 0x7f, b->size(), st_main()));
      float* const pinj = inj ? dinj.as<float>() : nullptr;
      const bool seg = path == 1;
      DBuf sx((size_t)M * 4 * 2);  // (the scales of both linears' codes)
      struct Act { const void* x; WT t; const float* s; };
      auto quant = [&](const void* in, int K, DBuf& out, WT wt, int at) -> Act {
        const bool q8 = a8 && (wt == WT::I8 || wt == WT::FP8);
        if (!group && !q8) return {in, WT::BF16, nullptr};
        kern::QuantArgs q;
        q.x = in; q.ldx = K; q.M = M; q.K = K; q.pro = kern::Pro::BF16; q.group = group;
        if (q8) { q.q = out.get(); q.ldq = K; q.qt = wt; q.sq = sx.as<float>() + (size_t)at * M; }
        else { q.xr = out.as<bf16_t>(); q.ldxr = K; }
        if (!(seg && rt::seg_quant(q))) kern::quant_rows(q, st_main());
        return {out.get(), q8 ? wt : WT::BF16, q8 ? q.sq : nullptr};
      };
      auto linear = [&](const Act& in, int K, const void* w, WT wt, const float* sw, int N, void* out) {
        kern::GemvA g;
        g.x = in.x; g.ldx = K; g.xt = in.t; g.sx = in.s; g.w = w; g.ldw = K; g.wt = wt; g.sw = wt == WT::BF16 ? nullptr : sw;
        g.M = M; g.N = N; g.K = K; g.out = out; g.ldo = N; g.mode = kern::OutMode::StoreF32;
        if (sk) { if (!(seg && rt::seg_skinny(g))) kern::gemm_skinny(g, st_main(), 0); }
        else if (!(seg && rt::seg_gemv(g))) kern::gemv(g, st_main());
      };
      {
        rt::SegScope sc(seg);
        if (!(seg && rt::seg_hc_norm(dx.as<float>(), M, S, H, dwn.as<float>(), 1e-6f, nb.as<bf16_t>(), rs.as<float>()))) {
          all &= !seg;
          kern::hc_norm(dx.as<float>(), M, S, H, dwn.as<float>(), 1e-6f, nb.as<bf16_t>(), rs.as<float>(), st_main());
        }
        linear(quant(nb.get(), SH, r1, wd, 0), SH, dw1.get(), wd, dsw.as<float>(), Nd, d.get());
        if (!(seg && rt::seg_hc_act(d.as<float>(), Nd, M, R, S, ac.as<bf16_t>(), pinj))) {
          all &= !seg;
          kern::hc_act(d.as<float>(), Nd, M, R, S, ac.as<bf16_t>(), pinj, st_main());
        }
        linear(quant(ac.get(), R, r2, wu, 1), R, dw2.get(), wu, dsu.as<float>(), SH, u.get());
        if (!(seg && rt::seg_hc_mix(dx.as<float>(), u.as<float>(), rs.as<float>(), dwn.as<float>(), M, S, H, mixed.as<float>()))) {
          all &= !seg;
          kern::hc_mix(dx.as<float>(), u.as<float>(), rs.as<float>(), dwn.as<float>(), M, S, H, mixed.as<float>(), st_main());
        }
        if (inj && !(seg && rt::seg_inject(dx.as<float>(), dox.as<float>(), dinj.as<float>(), M, S, H))) {
          all &= !seg;
          kern::hc_inject(dx.as<float>(), dox.as<float>(), dinj.as<float>(), M, S, H, st_main());
        }
      }
      res[path] = {download<uint8_t>(d.get(), d.size()), download<uint8_t>(rs.get(), rs.size()),
                   download<uint8_t>(mixed.get(), mixed.size()), download<uint8_t>(dinj.get(), dinj.size()),
                   download<uint8_t>(dx.get(), dx.size())};
    }
    cases++;
    const Out& a = res[0];
    const Out& b = res[1];
    const bool ok = all && a.d == b.d && a.rs == b.rs && a.mixed == b.mixed && (!inj || (a.inj == b.inj && a.x == b.x));
    bad += !ok;
    if (!ok || getenv("KORAT_TEST_V"))
      printf("steps w %d / %d M %d inj %d Nd %d group %d a8 %d: %sd %s rs %s mixed %s inj %s x %s\n", (int)wd, (int)wu, M, inj, Nd, group, (int)a8,
             all ? "" : "a step was not queued, ", a.d == b.d ? "ok" : "DIFF", a.rs == b.rs ? "ok" : "DIFF",
             a.mixed == b.mixed ? "ok" : "DIFF", a.inj == b.inj ? "ok" : "DIFF", a.x == b.x ? "ok" : "DIFF");
  };
  if (kern::seg_has(0x200))
    for (WT wd : {WT::BF16, WT::I8, WT::FP8, WT::I4})
      for (WT wu : {WT::I8, WT::FP8, WT::I4, WT::BF16})
        for (int M : {1, 2, 3, 4, 7, 8, 11, 16})
          for (int inj : {1, 0})
            for (int group : {0, 256})
              for (bool a8 : {false, true})
                if (!a8 || wd == WT::I8 || wd == WT::FP8 || wu == WT::I8 || wu == WT::FP8)
                  steps(wd, wu, M, inj, M > 8 ? 288 : 260, group, a8);
  printf("test-seg-hc: %d cases, %s\n", cases, bad ? "FAILED" : "all identical");
  return bad ? 1 : 0;
}

// test-seg-moe: the MoE segment stages (routing, combine, shared-expert gate, skinny over entries) give the bits of
// k_moe_route / k_moe_combine2 (+ the memset it adds onto) / k_add_sig / moe_skinny
static int test_seg_moe() {
  device_init();
  std::mt19937 rng(17);
  std::normal_distribution<float> nd(0.f, 1.f);
  int bad = 0, cases = 0;
  auto same = [&](const char* what, const std::vector<uint8_t>& a, const std::vector<uint8_t>& b, const std::string& c) {
    cases++;
    if (a != b) { bad++; printf("%s %s: DIFF\n", what, c.c_str()); }
    else if (getenv("KORAT_TEST_V")) printf("%s %s: ok\n", what, c.c_str());
  };
  // routing: ties (coarse logits), exact zeros (very negative logits), renormalised or not
  for (int M : {1, 2, 3, 8, 9, 16})
    for (int E : {256, 96, 512})
      for (int k : {8, 1, 16})
        for (int rn : {1, 0})
          for (int kind : {0, 1, 2}) {
            std::vector<float> lg((size_t)M * E);
            for (auto& v : lg) {
              v = nd(rng) * 3.f;
              if (kind == 1) v = std::round(v);
              if (kind == 2 && rng() % 3 == 0) v = -200.f;
            }
            DBuf dl = upload(lg);
            std::vector<uint8_t> res[2][2];
            for (int path = 0; path < 2; path++) {
              DBuf di((size_t)M * k * 4), dw((size_t)M * k * 4);
              HIP_CHECK(hipMemsetAsync(di.get(), 0x7f, di.size(), st_main()));
              HIP_CHECK(hipMemsetAsync(dw.get(), 0x7f, dw.size(), st_main()));
              if (path == 0) kern::moe_route(dl.as<float>(), M, E, k, rn, di.as<int>(), dw.as<float>(), st_main());
              else {
                rt::SegScope sc(true);
                if (!rt::seg_route(dl.as<float>(), M, E, k, rn, di.as<int>(), dw.as<float>())) { printf("route not queued\n"); bad++; }
              }
              res[path][0] = download<uint8_t>(di.get(), di.size());
              res[path][1] = download<uint8_t>(dw.get(), dw.size());
            }
            const std::string c = strf("M %d E %d k %d renorm %d kind %d", M, E, k, rn, kind);
            same("route idx", res[0][0], res[1][0], c);
            same("route w", res[0][1], res[1][1], c);
          }
  // routing into pinned host memory (as Moe::forward has it)
  for (int M : {1, 4}) {
    const int E = 256, k = 8;
    std::vector<float> lg((size_t)M * E);
    for (auto& v : lg) v = nd(rng) * 3.f;
    DBuf dl = upload(lg), di((size_t)M * k * 4), dw0((size_t)M * k * 4), dw1((size_t)M * k * 4);
    int* hi = nullptr;
    HIP_CHECK(hipHostMalloc((void**)&hi, (size_t)M * k * 4));
    memset(hi, 0x7f, (size_t)M * k * 4);
    kern::moe_route(dl.as<float>(), M, E, k, true, di.as<int>(), dw0.as<float>(), st_main());
    {
      rt::SegScope sc(true);
      if (!rt::seg_route(dl.as<float>(), M, E, k, true, hi, dw1.as<float>())) { printf("route not queued\n"); bad++; }
    }
    HIP_CHECK(hipStreamSynchronize(st_main()));
    const auto a0 = download<uint8_t>(di.get(), di.size());
    same("route idx (host)", a0, std::vector<uint8_t>((uint8_t*)hi, (uint8_t*)hi + (size_t)M * k * 4), strf("M %d", M));
    same("route w (host case)", download<uint8_t>(dw0.get(), dw0.size()), download<uint8_t>(dw1.get(), dw1.size()), strf("M %d", M));
    (void)hipHostFree(hi);
  }
  // copy from pinned host memory (sizes rounded up to 16 bytes) and the host signal behind it
  for (int M : {1, 4})
    for (size_t bytes : {(size_t)16, (size_t)536, (size_t)4096, (size_t)4112, (size_t)536 * 33, (size_t)70000}) {
      const size_t n = (bytes + 15) / 16 * 16;
      uint8_t* hs = nullptr;
      unsigned* hf = nullptr;
      HIP_CHECK(hipHostMalloc((void**)&hs, n + 64));
      HIP_CHECK(hipHostMalloc((void**)&hf, 64));
      for (size_t i = 0; i < n + 64; i++) hs[i] = (uint8_t)(rng() >> 7);
      *hf = 0;
      DBuf d(n + 64);
      HIP_CHECK(hipMemsetAsync(d.get(), 0xa5, n + 64, st_main()));
      {
        rt::SegScope sc(true);
        if (!rt::seg_copy_h2d(d.get(), hs, bytes, M) || !rt::seg_signal(hf, 77u + (unsigned)M, M)) {
          printf("copy / signal not queued\n");
          bad++;
        }
      }
      HIP_CHECK(hipStreamSynchronize(st_main()));
      std::vector<uint8_t> want(hs, hs + n + 64);
      for (size_t i = n; i < n + 64; i++) want[i] = 0xa5;
      same("h2d copy", want, download<uint8_t>(d.get(), n + 64), strf("M %d bytes %zu", M, bytes));
      if (*hf != 77u + (unsigned)M) { printf("signal M %d: %u\n", M, *hf); bad++; }
      (void)hipHostFree(hs);
      (void)hipHostFree(hf);
    }
  // combine (all rows from a, or by sel from a / b; onto out or onto zero) and the shared-expert gate
  for (int M : {1, 2, 5, 16})
    for (int k : {8, 16})
      for (int H : {2048, 1024})
        for (int sel : {0, 1})
          for (int init : {0, 1}) {
            const int P = M * k;
            std::vector<float> a((size_t)P * H), b((size_t)P * H), w(P), o((size_t)M * H);
            std::vector<uint8_t> sl(P);
            for (auto& v : a) v = nd(rng);
            for (auto& v : b) v = nd(rng) * 2.f;
            for (auto& v : w) v = std::fabs(nd(rng)) * 0.2f;
            for (auto& v : o) v = rng() % 7 == 0 ? -0.f : nd(rng);
            for (auto& v : sl) v = sel && rng() % 3 == 0;
            if (M > 1) a[5] = -0.f, w[0] = -0.f;
            DBuf da = upload(a), db = upload(b), dw = upload(w), ds = upload(sl);
            std::vector<uint8_t> res[2];
            for (int path = 0; path < 2; path++) {
              DBuf dout = upload(o);
              if (path == 0) {
                if (init) HIP_CHECK(hipMemsetAsync(dout.get(), 0, dout.size(), st_main()));
                kern::moe_combine2(da.as<float>(), sel ? db.as<float>() : da.as<float>(), ds.as<uint8_t>(), H, dw.as<float>(), M, k, H,
                                   dout.as<float>(), H, st_main());
              } else {
                rt::SegScope sc(true);
                if (!rt::seg_combine(da.as<float>(), sel ? db.as<float>() : nullptr, sel ? ds.as<uint8_t>() : nullptr, dw.as<float>(),
                                     M, k, H, dout.as<float>(), init)) { printf("combine not queued\n"); bad++; }
              }
              res[path] = download<uint8_t>(dout.get(), dout.size());
            }
            same("combine", res[0], res[1], strf("M %d k %d H %d sel %d init %d", M, k, H, sel, init));
            if (sel || init || k != 8) continue;
            for (int ldg : {1, 3}) {
              std::vector<float> g((size_t)M * ldg);
              for (auto& v : g) v = nd(rng) * 4.f;
              DBuf dg = upload(g);
              for (int path = 0; path < 2; path++) {
                DBuf dout = upload(o);
                if (path == 0) kern::add_sigmoid_scaled(da.as<float>(), H, dg.as<float>(), ldg, M, H, dout.as<float>(), H, st_main());
                else {
                  rt::SegScope sc(true);
                  if (!rt::seg_add_sig(da.as<float>(), dg.as<float>(), ldg, M, H, dout.as<float>())) { printf("add_sig not queued\n"); bad++; }
                }
                res[path] = download<uint8_t>(dout.get(), dout.size());
              }
              same("add_sig", res[0], res[1], strf("M %d H %d ldg %d", M, H, ldg));
            }
          }
  // skinny over entries: gate / up (SwiGLU to bf16 rows) and down (fp32 rows), rows gathered / scattered; parts 2, 3: the
  // same on 8-bit activations (codes and a scale a row of x)
  const int Hd = 2048, I = 512;
  for (WT wt : {WT::I8, WT::FP8, WT::BF16, WT::I4})
    for (kern::Layout wl : {kern::Layout::Rows, kern::Layout::Frag})
      for (int ne : {1, 8, 13})
        for (int M : {1, 4}) {
          for (int part = 0; part < 4; part++) {
            const bool glu = part % 2 == 0, a8 = part >= 2;
            const int N = glu ? 2 * I : Hd, K = glu ? Hd : I;
            if (a8 && wt == WT::BF16) continue;
            const WT xt = a8 ? codes_for(wt) : WT::BF16;
            if (!kern::moe_skinny_supported(wt, N, K, xt)) continue;
            const int64_t pitch = (int64_t)K * kern::dt_bits(wt) / 8;
            const size_t wbytes = (size_t)kern::lay_bytes(wl, N, pitch);
            std::vector<uint8_t> wq(wbytes * ne);
            if (wt == WT::BF16) {
              auto* q = (uint16_t*)wq.data();
              for (size_t i = 0; i < wq.size() / 2; i++) q[i] = f2bf(nd(rng) * 0.03f);
            } else {
              for (auto& v : wq) { v = (uint8_t)rng(); if (wt == WT::FP8 && (v & 0x7f) == 0x7f) v = 0x35; }
            }
            std::vector<float> sw((size_t)N * ne);
            for (auto& v : sw) v = std::exp(nd(rng)) * 1e-2f;
            // rows of the pools they gather from / scatter to; every output row has one writer, as in Moe::forward (two
            // entries on one row race: which write lands last differs from run to run, in either path)
            const int xr = 40, orr = 13 * 16;
            std::vector<uint16_t> x((size_t)xr * K);
            for (auto& v : x) v = f2bf(nd(rng));
            std::vector<uint8_t> xq((size_t)xr * K);
            for (auto& v : xq) { v = (uint8_t)rng(); if (wt == WT::FP8 && (v & 0x7f) == 0x7f) v = 0x35; }
            std::vector<float> sxv(xr);
            for (auto& v : sxv) v = std::exp(nd(rng)) * 1e-2f;
            DBuf dwq = upload(wq), dsw = upload(sw), dx = a8 ? upload(xq) : upload(x), dsx = upload(sxv);
            const float* sx = a8 ? dsx.as<float>() : nullptr;
            std::vector<kern::MoeSkEntry> en(ne);
            std::vector<int> perm(orr);
            for (int i = 0; i < orr; i++) perm[i] = i;
            std::shuffle(perm.begin(), perm.end(), rng);
            int used = 0, maxn = 0;
            for (int e = 0; e < ne; e++) {
              kern::MoeSkEntry& t = en[e];
              memset(&t, 0, sizeof t);
              t.w = dwq.as<uint8_t>() + (size_t)e * wbytes;
              t.sw = wt == WT::BF16 ? nullptr : dsw.as<float>() + (size_t)e * N;
              t.n = M == 1 ? 1 : 1 + (int)(rng() % 16);
              maxn = std::max(maxn, t.n);
              for (int i = 0; i < t.n; i++) { t.row[i] = (int)(rng() % xr); t.out[i] = perm[used + i]; }
              used += t.n;
            }
            DBuf de = upload(en);
            const int ob = glu ? 2 : 4, oN = glu ? I : Hd;
            std::vector<uint8_t> res[2];
            for (int path = 0; path < 2; path++) {
              DBuf dout((size_t)orr * oN * ob);
              HIP_CHECK(hipMemsetAsync(dout.get(), 0x7f, dout.size(), st_main()));
              if (path == 0) {
                kern::moe_skinny(de.as<kern::MoeSkEntry>(), ne, 16, dx.get(), K, wt, N, K, glu, dout.get(), oN,
                                 kern::OutMode::StoreF32, st_main(), xt, sx, wl);
              } else {
                kern::GemvA g;
                g.M = 16; g.x = dx.get(); g.ldx = K; g.xt = xt; g.sx = sx; g.wt = wt; g.ldw = K; g.N = N; g.K = K; g.wl = wl;
                g.swiglu = glu; g.mode = kern::OutMode::StoreF32; g.out = dout.get(); g.ldo = oN;
                rt::SegScope sc(true);
                if (!rt::seg_moe_skinny(g, de.as<kern::MoeSkEntry>(), ne, xr, orr, M)) { printf("moe skinny not queued\n"); bad++; }
              }
              res[path] = download<uint8_t>(dout.get(), dout.size());
            }
            same("moe skinny", res[0], res[1], strf("w %d layout %d ne %d M %d %s rows<=%d a8 %d", (int)wt, (int)wl, ne, M, glu ? "glu" : "down", maxn, (int)a8));
          }
        }
  // GEMV entries (bf16 experts with fewer rows than the skinny path takes): moe_gemv's launch against the M-row GEMV
  // stage over the entries. Up to 8 rows an entry, gathered / scattered; K with and without a row tail; every mode
  for (kern::Layout wl : {kern::Layout::Rows, kern::Layout::Frag})
    for (int ne : {1, 6, 13})
      for (int M : {1, 4})
        for (int K : {2048, 1024, 1056})
          for (int part = 0; part < 4; part++) {
            const bool glu = part == 0;
            const kern::OutMode mode = part == 2 ? kern::OutMode::StoreBF16 : part == 3 ? kern::OutMode::AddF32 : kern::OutMode::StoreF32;
            const int N = 512;
            kern::GemvA g;
            g.M = 8; g.ldx = K; g.xt = WT::BF16; g.wt = WT::BF16; g.ldw = K; g.N = N; g.K = K; g.wl = wl; g.swiglu = glu; g.mode = mode;
            const int64_t pitch = (int64_t)K * 2;
            const size_t wbytes = (size_t)kern::lay_bytes(wl, N, pitch);
            std::vector<uint16_t> wq(wbytes / 2 * ne);
            for (auto& v : wq) v = f2bf(nd(rng) * 0.03f);
            const int xr = 40, orr = 13 * 8;
            std::vector<uint16_t> x((size_t)xr * K);
            for (auto& v : x) v = f2bf(nd(rng));
            DBuf dwq = upload(wq), dx = upload(x);
            std::vector<kern::MoeEntry> en(ne + (ne & 1));
            std::vector<int> perm(orr);
            for (int i = 0; i < orr; i++) perm[i] = i;
            std::shuffle(perm.begin(), perm.end(), rng);
            int used = 0, maxn = 0;
            for (int e = 0; e < ne; e++) {
              kern::MoeEntry& t = en[e];
              memset(&t, 0, sizeof t);
              t.w = dwq.as<uint8_t>() + (size_t)e * wbytes;
              t.n = M == 1 ? 1 : 1 + (int)(rng() % 8);
              maxn = std::max(maxn, t.n);
              for (int i = 0; i < t.n; i++) { t.row[i] = (int)(rng() % xr); t.out[i] = perm[used + i]; }
              used += t.n;
            }
            DBuf de = upload(en);
            const int ob = glu || mode == kern::OutMode::StoreBF16 ? 2 : 4, oN = glu ? N / 2 : N;
            std::vector<float> init((size_t)orr * oN);
            for (auto& v : init) v = nd(rng);
            g.x = dx.get(); g.ldo = oN;
            if (!kern::seg_moe_gemv_ok(g, ne)) { printf("moe gemv K %d: the kernel has no stage for it\n", K); bad++; continue; }
            std::vector<uint8_t> res[2];
            for (int path = 0; path < 2; path++) {
              DBuf dout((size_t)orr * oN * 4);
              HIP_CHECK(hipMemcpyAsync(dout.get(), init.data(), dout.size(), hipMemcpyHostToDevice, st_main()));
              HIP_CHECK(hipStreamSynchronize(st_main()));
              g.out = dout.get();
              if (path == 0) {
                kern::moe_gemv(de.as<kern::MoeEntry>(), ne, dx.get(), K, WT::BF16, N, K, glu, dout.get(), oN, mode, st_main(), 0, WT::BF16,
                               nullptr, wl);
              } else {
                rt::SegScope sc(true);
                if (!rt::seg_moe_gemv(g, de.as<kern::MoeEntry>(), ne, xr, orr, M)) { printf("moe gemv not queued\n"); bad++; }
              }
              res[path] = download<uint8_t>(dout.get(), (size_t)orr * oN * ob);
            }
            same("moe gemv", res[0], res[1], strf("layout %d ne %d M %d K %d %s rows<=%d", (int)wl, ne, M, K,
                                                  glu ? "glu" : part == 1 ? "f32" : part == 2 ? "bf16" : "add", maxn));
          }
  printf("test-seg-moe: %d cases, %s\n", cases, bad ? "FAILED" : "all identical");
  return bad ? 1 : 0;
}

// test-gdn-dec: the GDN decode paths (0 prep + per-head update, 1 the fused launch, 2 a segment's stage) give the same output, recurrent state and conv state bits; rows in permuted slots; times per path
static int test_gdn_dec() {
  device_init();
  std::mt19937 rng(5);
  std::normal_distribution<float> nd(0.f, 1.f);
  int bad = 0;
  struct Case { int M, nk, nv; bool pad = true; };  // pad: rows of mixed / ab further apart than the kernel's strides
  const std::vector<Case> cases = {{1, 16, 32}, {2, 16, 32}, {3, 16, 48}, {1, 16, 48}, {8, 16, 32}, {5, 16, 64},
                                   {32, 16, 32}, {17, 16, 48}, {2, 16, 32, false}, {3, 16, 48, false},
                                   {8, 16, 32, false}, {5, 16, 64, false}, {16, 16, 48, false}, {11, 8, 32, false}};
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
    const int64_t ldm = C + VD + (c.pad ? 8 : 0), ldab = 2 * c.nv + (c.pad ? 4 : 0);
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
    constexpr int NP = 3;  // 0 prep + scan, 1 fused, 2 a persistent segment's stage
    std::vector<uint16_t> out[NP];
    std::vector<uint32_t> rec[NP], cst[NP];
    float ms[NP] = {};
    DBuf bar(4096, false), err(64, false);
    HIP_CHECK(hipMemsetAsync(bar.get(), 0, 4096, st_main()));
    unsigned base = 0, seq = 0;
    for (int p = 0; p < NP; p++) {
      DBuf conv = upload(conv0), recs = upload(rec0), o((size_t)c.M * VD * 2);
      kern::GdnDecA g;
      g.mixed = mz.as<bf16_t>(); g.ldm = ldm; g.ab = ab.as<bf16_t>(); g.ldab = ldab;
      g.z = mz.as<bf16_t>() + C; g.ldz = ldm;
      g.conv_w = cw.as<float>(); g.A_log = al.as<float>(); g.dt_bias = dtb.as<float>(); g.norm_w = nw.as<float>();
      g.conv_state = conv.as<float>(); g.conv_stride = 3L * C;
      g.rec_state = recs.as<float>(); g.rec_stride = (int64_t)c.nv * dk * dv;
      g.slot = dslot.as<int>(); g.slot0 = slot[0]; g.M = c.M; g.nk = c.nk; g.nv = c.nv; g.dk = dk; g.dv = dv; g.eps = 1e-6f;
      g.gate_sigmoid = c.nv == 64;
      g.scratch = scr.as<float>(); g.out = o.as<bf16_t>(); g.ldo = VD;
      g.sync = p ? sync.as<int>() : nullptr;
      if (p == 2 && !kern::seg_gdn_ok(g)) { out[2] = out[0]; rec[2] = rec[0]; cst[2] = cst[0]; continue; }
      auto step = [&] {
        if (p < 2) return kern::gdn_decode(g, p == 1, st_main());
        kern::SegStage S;
        S.gdn = true; S.d = g;
        S.mrows = c.M > 1 ? c.M : 0;
        kern::SegPlan pl;
        pl.compute = std::max(c.nv, 144); pl.stream = 16; pl.win_chunks = 1024;
        kern::seg_run(&S, 1, pl, bar.as<unsigned>(), err.as<int>(), base, seq++, st_main());
      };
      step();
      out[p] = download<uint16_t>(o.get(), (size_t)c.M * VD);
      rec[p] = download<uint32_t>(recs.get(), rec0.size());
      cst[p] = download<uint32_t>(conv.get(), conv0.size());
      // time: repeated steps on the same buffers (the states keep evolving)
      hipEvent_t e0, e1;
      hipEventCreate(&e0);
      hipEventCreate(&e1);
      for (int k = 0; k < 20; k++) step();
      hipEventRecord(e0, st_main());
      for (int k = 0; k < 200; k++) step();
      hipEventRecord(e1, st_main());
      hipEventSynchronize(e1);
      hipEventElapsedTime(&ms[p], e0, e1);
      ms[p] /= 200;
      hipEventDestroy(e0);
      hipEventDestroy(e1);
    }
    // the segment's stage again with fewer compute workgroups than value heads (a launch that shares the card runs with
    // those it gets): one step on fresh states must give path 0's bits
    int few = 0;
    for (int nc : {1, 5, 20}) {
      DBuf conv = upload(conv0), recs = upload(rec0), o((size_t)c.M * VD * 2);
      kern::GdnDecA g;
      g.mixed = mz.as<bf16_t>(); g.ldm = ldm; g.ab = ab.as<bf16_t>(); g.ldab = ldab;
      g.z = mz.as<bf16_t>() + C; g.ldz = ldm;
      g.conv_w = cw.as<float>(); g.A_log = al.as<float>(); g.dt_bias = dtb.as<float>(); g.norm_w = nw.as<float>();
      g.conv_state = conv.as<float>(); g.conv_stride = 3L * C;
      g.rec_state = recs.as<float>(); g.rec_stride = (int64_t)c.nv * dk * dv;
      g.slot = dslot.as<int>(); g.slot0 = slot[0]; g.M = c.M; g.nk = c.nk; g.nv = c.nv; g.dk = dk; g.dv = dv; g.eps = 1e-6f;
      g.gate_sigmoid = c.nv == 64;
      g.scratch = scr.as<float>(); g.out = o.as<bf16_t>(); g.ldo = VD;
      g.sync = sync.as<int>();
      if (!kern::seg_gdn_ok(g)) break;
      kern::SegStage S;
      S.gdn = true; S.d = g;
      S.mrows = c.M > 1 ? c.M : 0;
      kern::SegPlan pl;
      pl.compute = nc; pl.stream = 2; pl.win_chunks = 1024;
      kern::seg_run(&S, 1, pl, bar.as<unsigned>(), err.as<int>(), base, seq++, st_main());
      const bool ok = download<uint16_t>(o.get(), (size_t)c.M * VD) == out[0] && download<uint32_t>(recs.get(), rec0.size()) == rec[0] &&
                      download<uint32_t>(conv.get(), conv0.size()) == cst[0];
      if (!ok) printf("M %2d nk %d nv %d segment stage with %d compute workgroups: MISMATCH\n", c.M, c.nk, c.nv, nc);
      few += !ok;
    }
    bad += few;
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
    printf("M %2d nk %d nv %2d: paths 1-2 vs 0 %s, counters %s; us per step:", c.M, c.nk, c.nv,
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


static int dump_rope(const char* config, const char* positions, const char* out) {
  const Config c = load_config(config);
  std::ifstream f(positions);
  const nlohmann::json j = nlohmann::json::parse(f);
  std::vector<int> pos;
  for (const auto& p : j)
    for (int a = 0; a < (c.mrope.on() ? 3 : 1); a++) pos.push_back(p.is_array() ? p.at(a).get<int>() : p.get<int>());
  float ms = 1.f;
  const std::vector<float> inv = rope_inv_freq(c, &ms);
  std::vector<float> cs(j.size() * inv.size() * 2), x = inv;
  rope_turns(c, inv, ms, pos.data(), (int)j.size(), cs.data());
  x.push_back(ms);
  x.insert(x.end(), cs.begin(), cs.end());
  std::ofstream(out, std::ios::binary).write((const char*)x.data(), (std::streamsize)(x.size() * 4));
  return 0;
}

namespace korat::llm { int x16_test(int reps); }  // x16_test.cpp

// The network (network.h) of each config.json or GGUF file, a line of JSON each; what it says is read back and has to say the same
static int networks(int n, char** files) {
  int bad = 0;
  for (int i = 0; i < n; i++) {
    const std::string f = files[i];
    nlohmann::json out = {{"file", f}};
    try {
      const bool gguf = f.size() > 5 && f.compare(f.size() - 5, 5, ".gguf") == 0;
      const size_t slash = f.rfind('/');
      const std::string dir = slash == std::string::npos ? "." : f.substr(0, slash);
      std::unique_ptr<korat::SafeTensors> st;
      if (gguf) st = std::make_unique<korat::SafeTensors>(f);
      Config c = load_config(gguf ? gguf_config(*st) : f);
      loop_config(dir, [&](const char* n) { return st && st->has(n); }, c);
      const nlohmann::json a = network_of(c), b = network_of(load_config(a.dump()));
      if (a != b) out["error"] = "it reads back as another one", bad++;
      out["network"] = a;
      // how it sees, by its configuration alone (or the encoder's file beside a GGUF file)
      const auto eyes = gguf ? find_mmproj(f) : std::nullopt;
      if (const auto s = gguf && !eyes ? std::nullopt : sight_beside(gguf ? eyes->config : f, dir)) {
        out["sight"] = sight_says(*s);
        nlohmann::json n = a;
        n["sight"] = out["sight"];
        if (const auto t = sight_of(n.dump()); !t || sight_says(*t) != out["sight"]) out["error"] = "its sight reads back as another one", bad++;
      }
    } catch (const std::exception& e) {
      out["error"] = e.what();
      bad++;
    }
    printf("%s\n", out.dump(-1, ' ', false, nlohmann::json::error_handler_t::replace).c_str());
  }
  return bad ? 1 : 0;
}

int main(int argc, char** argv) {
  korat::os::init();
  korat::sched::set_enc_asm(false);
  try {
    if (argc == 5 && !strcmp(argv[1], "rope")) return dump_rope(argv[2], argv[3], argv[4]);
    if (argc >= 2 && !strcmp(argv[1], "test-x16")) return korat::llm::x16_test(argc > 2 ? atoi(argv[2]) : 0);
    if (argc >= 2 && !strcmp(argv[1], "test-seg")) return test_seg();
    if (argc >= 2 && !strcmp(argv[1], "test-seg-rows")) return test_seg_rows();
    if (argc >= 2 && !strcmp(argv[1], "test-pack12")) return test_pack12();
    if (argc >= 2 && !strcmp(argv[1], "test-seg-hc")) return test_seg_hc();
    if (argc >= 2 && !strcmp(argv[1], "test-seg-x")) return test_seg_x();
    if (argc >= 2 && !strcmp(argv[1], "test-seg-moe")) return test_seg_moe();
    if (argc >= 2 && !strcmp(argv[1], "bench-moe")) return bench_moe();
    if (argc >= 2 && !strcmp(argv[1], "test-i4g")) return test_i4g();
    if (argc >= 2 && !strcmp(argv[1], "test-gemmg")) return test_gemmg();
    if (argc >= 2 && !strcmp(argv[1], "test-gemv8")) return test_gemv8();
    if (argc >= 2 && !strcmp(argv[1], "test-skinny")) return test_skinny();
    if (argc >= 2 && !strcmp(argv[1], "test-attn")) return test_attn();
    if (argc >= 2 && !strcmp(argv[1], "test-attn-dec")) return test_attn_dec();
    if (argc >= 2 && !strcmp(argv[1], "test-topk")) return test_topk();
    if (argc >= 3 && !strcmp(argv[1], "network")) return networks(argc - 2, argv + 2);
    if (argc >= 4 && !strcmp(argv[1], "chonk-names")) return chonk_names(argv[2], argv[3]);
    if (argc >= 2 && !strcmp(argv[1], "test-gdn-dec")) return test_gdn_dec();
    if (argc >= 2 && !strcmp(argv[1], "test-moe-act")) return test_moe_act();
    if (argc < 3) {
      fprintf(stderr, "usage: korat-llm <model> [options] logits|gen ...\n");
      return 2;
    }
    std::string model = argv[1], cfg;
    LoadOpts o;
    o.dense = parse_prec("file");
    o.experts = parse_prec("file");
    o.head = parse_prec("file");
    // decode_chunk 512: a pass with decoding sequences carries ~512 prompt tokens (rounded up to whole 256-row tiles,
    // serve.cpp), so their inter-token gap p99 is 80-95 ms (fp8) / 120-130 ms (W8A16) instead of 180-200 / 290-310

    // throughput and none in the open-loop mixed load; 0 = throughput first (--chunk only)
    int chunk = 2048, decode_chunk = 512;
    bool said = false;            // --chunk or --decode-chunk
    std::string save_usage;
    SpecOpts spec;                // (`serve` guesses on its own unless told otherwise)
    bool spec_said = false;
    std::string mmproj;
    StagePrec vision;             // the encoder of pictures (Media): bf16 weights and activations but for what the user says
    double vision_gb = -1;        // VRAM their blocks may take; the rest comes from RAM with every picture. -1: whatever the language model's weights leave
    int i = 2;
    for (; i < argc && !strncmp(argv[i], "--", 2); i += 2) {
      std::string k = argv[i], v = i + 1 < argc ? argv[i + 1] : "";
      if (k == "--config") cfg = v;
      else if (k == "--dense") o.dense = parse_prec(v);
      else if (k == "--experts") o.experts = parse_prec(v);
      else if (k == "--head") o.head = parse_prec(v);
      else if (k == "--vision") vision = parse_prec(v);
      else if (k == "--vision-vram-gb") vision_gb = atof(v.c_str());
      else if (k == "--slots") o.max_seqs = atoi(v.c_str());
      else if (k == "--ctx") o.max_ctx = atoi(v.c_str());
      else if (k == "--chunk") chunk = atoi(v.c_str()), said = true;
      else if (k == "--decode-chunk") decode_chunk = atoi(v.c_str()), said = true;
      else if (k == "--kv-tokens") o.kv_tokens = atoll(v.c_str());
      else if (k == "--prefix-ram-gb") o.prefix_ram = (int64_t)(atof(v.c_str()) * (int64_t(1) << 30));
      else if (k == "--expert-ram-gb") o.expert_ram = (size_t)(atof(v.c_str()) * (1 << 30));
      else if (k == "--dense-vram-gb") o.dense_vram = (size_t)(atof(v.c_str()) * (1 << 30));
      else if (k == "--stream-layers") o.stream_layers = atoi(v.c_str());
      else if (k == "--loops") o.loops = atoi(v.c_str());  // rounds of a looped model's middle layers (llm/loop.cpp)
      else if (k == "--save-usage") save_usage = v;
      else if (k == "--spec") { const std::string f = spec.file; spec = parse_spec(v); spec.file = f; spec_said = true; }
      else if (k == "--spec-file") spec.file = v;
      else if (k == "--lora") o.loras.push_back(parse_lora(v));
      else if (k == "--kv") {
        // (NemoChonk: fp8 as its makers run it, or bf16; Muse Glimmer: bf16, or int4 / nvfp4 as its makers run those files, model.h full_kv_fmt)
        if (v != "ram" && v != "vram") o.kv_nvfp4 = v == "nvfp4", o.kv = o.kv_nvfp4 ? WT::I4 : parse_wt(v);
        else o.kv_ram = v == "ram";
      }
      else if (k == "--mmproj") mmproj = v;  // the encoder of a GGUF model's pictures (none named: the one beside it that fits)
      else if (k == "--lossy") {
        if (!sched::set_lossy(v.c_str())) FAIL("--lossy %s: names are rounding, moe-bf16, gdn-fp16, gemm-split", v.c_str());
      }
      else FAIL("unknown option %s", k.c_str());
    }
    if (i >= argc) FAIL("missing command");
    std::string cmd = argv[i++];
    device_init();
    if (cmd == "hidden") {

      if (i + 2 > argc) FAIL("hidden <ids.json> <out.f32> [pos0]");
      const auto ids = read_ids(argv[i]);
      GemmaEncoder te;
      te.load(model, o.dense, o.dense_vram ? o.dense_vram : SIZE_MAX, std::max(1024, (int)ids.size()));
      FILE* fo = fopen(argv[i + 1], "wb");
      if (!fo) FAIL("cannot write %s", argv[i + 1]);
      te.encode(ids, i + 2 < argc ? atoi(argv[i + 2]) : 0, [&](int, const float* x, int n) {
        const auto h = download<float>(x, (size_t)n * te.hidden());
        fwrite(h.data(), 4, h.size(), fo);
      });
      fclose(fo);
      double best = 1e9;
      for (int r = 0; r < 5; r++) {
        Timer t;
        const DBuf all = te.encode(ids);
        sync();
        best = std::min(best, t.ms());
      }
      LOGI("hidden: %zu tokens x %d states of %d; all as bf16 rows in %.2f ms; %s", ids.size(), te.layers(), te.hidden(), best, te.mode_desc().c_str());
      return 0;
    }
    const int chonk = chonk_kind(model, cfg);
    // Experts from the disk: a pass over some hundred tokens reads nearly all of them, and takes seconds however many tokens it has. So few passes, also beside sequences that decode,
    // which wait for one long pass instead of many. LoadOpts::vram_reserve is for passes of 2048
    // (a card of 8 GB has no room for the longer ones beside the dense weights)
    if (chonk == 2 && !said && cmd == "serve" && device_free_mem() >= (size_t)11000 << 20) chunk = kStreamedChunk, decode_chunk = 0;
    if (chonk) o.vram_reserve = ((size_t)1536 << 20) + (size_t)std::max(0, chunk - 2048) * kChonkRow;
    if (cmd == "serve" && !spec_said) spec = parse_spec("auto");
    if (!spec.file.empty() && is_draft_file(spec.file)) {  // (a drafter's file says what it is)
      if (spec.mtp() && !spec.any) FAIL("%s: a block drafter (--spec dflash)", spec.file.c_str());
      if (spec.kind != SpecOpts::Off) spec.kind = SpecOpts::Block;
    }
    o.mtp = spec.mtp();
    o.draft = spec.kind == SpecOpts::Block ? 2 : spec.any && spec.file.empty() ? 1 : 0;
    (o.draft ? o.draft_file : o.mtp_file) = spec.file;
    if (chonk && (spec_said || cmd == "serve")) o.drafts = !spec.mtp() ? 0 : spec.k ? std::min(spec.k, 3) : -1, o.mtp = false;  // (its layer is chonk.cpp's)
    const std::unique_ptr<Media> media = Media::open(model, cfg, vision, mmproj, [&](SafeTensors& st) { tower_loras(o.loras, st); });
    o.chunk = chunk;
    const VramShare vs = share_vram(model, cfg, o, media ? &media->tower()->cfg() : nullptr, vision, vision_gb, said || chonk || cmd != "serve");
    o.chunk = chunk = vs.chunk;
    if (media && !vs.later) media->come(vs.keep);
    Model m;
    m.load(model, cfg, o);
    // A picture's pass is a phase of its own: what it works in is not kept free all the time (a large one takes more than a prompt), the layers lend it and stream meanwhile
    datapath::VramGov gov;
    gov.add(datapath::VramGov::Model{"lm", "the language model", [] { return true; }, [&] { return m.weights().vram_bytes(); }, [&] { return &m.weights(); }, false, nullptr, nullptr});
    sync();
    const size_t home = device_free_mem();  // what lies free as the model was placed
    const int out0 = m.weights().n_streamed();
    if (media) {
      media->lend = [&](size_t bytes) {
        static const size_t more = getenv("KORAT_TEST_LEND") ? (size_t)atoll(getenv("KORAT_TEST_LEND")) << 20 : 0;  // (tests: so much on top)
        sync();
        gov.phase_room(bytes + more, "", "pictures");
      };
      media->give_back = [&] {
        if (m.weights().n_streamed() <= out0) return;
        sync();
        const datapath::WeightStream& ws = m.weights();
        const size_t f = device_free_mem(), room = f > home ? f - home : 0;
        size_t out = 0;
        for (int u = 0; u < ws.units(); u++)
          if (ws.streamed(u)) out += ws.image_bytes(u);
        const size_t slots = out0 ? 0 : ws.slot_bytes() + (128ull << 20);  // (all of them back: nobody needs the two slots any more; and what the runtime took since is part of what a pass has free, work_room)
        m.weights().promote(out <= room + slots ? out : room);
      };
    }
    const int V = m.cfg().vocab;
    if (cmd == "speed") {
      if (i + 3 > argc) FAIL("speed <ids.json> <prefix> <reps>");
      return speed_test(m, read_ids(argv[i]), chunk, atoi(argv[i + 1]), atoi(argv[i + 2]));
    }
    if (cmd == "runs" || cmd == "guess") {  // (spec_test.cpp)
      if (i + (cmd == "runs" ? 3 : 5) > argc) FAIL("runs <ids.json> <prefix> <steps> [sequences]; guess <ids.json> <prefix> <steps> <k> <out.json>");
      const auto ids = read_ids(argv[i]);
      const int P = atoi(argv[i + 1]), N = atoi(argv[i + 2]);
      return cmd == "runs" ? runs_test(m, ids, chunk, P, N, i + 3 < argc ? atoi(argv[i + 3]) : 1) : guess_test(m, ids, chunk, P, N, atoi(argv[i + 3]), argv[i + 4]);
    }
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
        m.moe()->reset_stats();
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
      if (m.moe()) m.moe()->reset_stats();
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
    } else if (cmd == "plogits") {
      // plogits <ids.json> <batch> <rows> <out.f32>: the prompts of `batch` sequences (rotations of ids; rows, rows - 37, ... tokens) in one
      // pass, every row's logits (KORAT_HIP=all against the default: the same bits)
      if (i + 4 > argc) FAIL("plogits <ids.json> <batch> <rows> <out.f32>");
      auto ids = read_ids(argv[i]);
      const int B = atoi(argv[i + 1]), n0 = atoi(argv[i + 2]);
      FILE* fo = fopen(argv[i + 3], "wb");
      if (!fo) FAIL("cannot write %s", argv[i + 3]);
      std::vector<Item> items;
      for (int b = 0; b < B; b++) {
        Item it;
        it.slot = m.alloc_slot();
        for (int k = 0; k < std::max(1, n0 - 37 * b); k++) it.tokens.push_back(ids[(k + 11 * b) % ids.size()]);
        it.logits = 2;
        items.push_back(it);
      }
      auto lg = m.forward(items);
      fwrite(lg.data(), 4, lg.size(), fo);
      fclose(fo);
      LOGI("plogits: %d sequences, %zu logits", B, lg.size());
    } else if (cmd == "blogits") {
      // blogits <ids.json> <steps> <batch> <out.f32>: `batch` sequences with different prompts (rotations of ids of
      // different lengths) in slots out of row order, then `steps` greedy decode steps of all of them together; every
      // row's logits of every step (KORAT_SEG=0 against the default: the same bits)
      if (i + 4 > argc) FAIL("blogits <ids.json> <steps> <batch> <out.f32>");
      auto ids = read_ids(argv[i]);
      const int steps = atoi(argv[i + 1]), B = atoi(argv[i + 2]);
      FILE* fo = fopen(argv[i + 3], "wb");
      if (!fo) FAIL("cannot write %s", argv[i + 3]);
      std::vector<int> all, slots;
      for (int b = 0; b < 2 * B; b++) all.push_back(m.alloc_slot());
      for (int b = 0; b < B; b++) slots.push_back(all[2 * B - 1 - 2 * b]);
      std::vector<int> last(B);
      for (int b = 0; b < B; b++) {
        const int n = std::min((int)ids.size(), 24 + 37 * b);
        std::vector<int> pr;
        for (int k = 0; k < n; k++) pr.push_back(ids[(k + 11 * b) % ids.size()]);
        for (int p = 0; p < n; p += chunk) {
          Item it;
          it.slot = slots[b];
          it.tokens.assign(pr.begin() + p, pr.begin() + std::min(n, p + chunk));
          it.logits = p + chunk >= n ? 1 : 0;
          auto lg = m.forward({it});
          if (!lg.empty()) last[b] = (int)(std::max_element(lg.begin(), lg.end()) - lg.begin());
        }
      }
      Timer t;
      for (int s = 0; s < steps; s++) {
        std::vector<Item> items;
        for (int b = 0; b < B; b++) {
          Item it;
          it.slot = slots[b];
          it.tokens = {last[b]};
          items.push_back(it);
        }
        auto lg = m.forward(items);
        fwrite(lg.data(), 4, lg.size(), fo);
        for (int b = 0; b < B; b++) {
          const float* r = lg.data() + (size_t)b * V;
          last[b] = (int)(std::max_element(r, r + V) - r);
        }
      }
      fclose(fo);
      LOGI("blogits: %d steps x %d rows, %.2f ms/step (logits downloaded)", steps, B, t.ms() / std::max(1, steps));
    } else if (cmd == "tails") {
      // tails <ids.json> <batch> <prefix> <rows,rows..> [steps]: `batch` sequences behind `prefix` tokens each: their next `rows` tokens (rows, rows - 1, ..
      // a sequence with `rows` below 0), then `steps` decode steps, three ways: one sequence a pass; all in one pass; the same with every neighbour's tokens
      // changed and the order turned round. The last two have to give the same bits (exit 1: no: a neighbour got in). The first differs by rounding where the
      // passes run on other kernels, which add in another order: how far, and in how many rows
      if (i + 4 > argc) FAIL("tails <ids.json> <batch> <prefix> <rows,rows..> [steps]");
      auto ids = read_ids(argv[i]);
      const int B = atoi(argv[i + 1]), P = atoi(argv[i + 2]), steps = i + 4 < argc ? atoi(argv[i + 4]) : 3;
      int bad = 0;
      auto tok = [&](int b, int k) { return ids[(k + 101 * b) % ids.size()]; };
      for (const char* c = argv[i + 3]; c && *c; c = strchr(c, ',') ? strchr(c, ',') + 1 : nullptr) {
        const int n0 = atoi(c);
        auto count = [&](int b, int s) { return s ? 1 : n0 < 0 ? std::max(1, -n0 - b) : n0; };
        // who[x]: whose tokens place x of the pass has, len[x]: whose number of rows. -> logits of each place, a step behind the other
        auto run = [&](const std::vector<int>& who, const std::vector<int>& len) {
          std::vector<int> slot;
          for (int w : who) {
            slot.push_back(m.alloc_slot());
            for (int k = 0; k < P; k += chunk) {
              Item it;
              it.slot = slot.back();
              for (int j = k; j < std::min(P, k + chunk); j++) it.tokens.push_back(tok(w, j));
              m.forward({it});
            }
          }
          std::vector<std::vector<float>> out(who.size());
          for (int s = 0; s <= steps; s++) {
            std::vector<Item> all;
            for (size_t x = 0; x < who.size(); x++) {
              Item it;
              it.slot = slot[x];
              for (int j = 0, from = s ? P + std::abs(n0) + s : P; j < count(len[x], s); j++) it.tokens.push_back(tok(who[x], from + j));
              it.logits = 2;
              all.push_back(it);
            }
            const auto lg = m.forward(all);
            size_t r = 0;
            for (size_t x = 0; x < who.size(); x++) {
              const size_t n = (size_t)count(len[x], s) * V;
              out[x].insert(out[x].end(), lg.begin() + r, lg.begin() + r + n);
              r += n;
            }
          }
          for (int k : slot) m.free_slot(k);
          return out;
        };
        std::vector<int> all(B);
        for (int b = 0; b < B; b++) all[b] = b;
        const auto beside = run(all, all);
        for (int b = 0; b < B; b++) {
          const auto alone = run({b}, {b})[0];
          std::vector<int> who, len;
          for (int x = B - 1; x >= 0; x--) who.push_back(x == b ? b : B + 3 + x), len.push_back(x);
          const auto other = run(who, len)[B - 1 - b];
          const auto& y = beside[b];
          const size_t rows = y.size() / V;
          std::vector<double> off;
          size_t apart = 0;
          for (size_t r = 0; r < rows; r++) {
            double d = 0, q = 0;
            for (size_t k = r * V; k < (r + 1) * V; k++) d += (double)(alone[k] - y[k]) * (alone[k] - y[k]), q += (double)alone[k] * alone[k];
            off.push_back(std::sqrt(d / q));
            apart += memcmp(&other[r * V], &y[r * V], V * 4) != 0;
          }
          bad += apart > 0;
          auto o = off;
          std::sort(o.begin(), o.end());
          const size_t w = std::max_element(off.begin(), off.end()) - off.begin();
          printf("%d rows behind %d, sequence %d of %d: neighbours changed: %s; alone: %zu of %zu rows apart, median %.1e, worst %.1e (row %zu)\n", n0, P, b, B,
                 apart ? strf("%zu ROWS DIFFER", apart).c_str() : "same", (size_t)(o.end() - std::upper_bound(o.begin(), o.end(), 0.)), rows, o[rows / 2], o.back(), w);
        }
      }
      printf("tails: %d sequences changed with their neighbours\n", bad);
      if (bad) return 1;
    } else if (cmd == "bench") {

      // tokens a sequence (64)
      if (i + 2 > argc) FAIL("bench <ids.json> <reps> [decode_steps] [batch] [prompt]");
      auto ids = read_ids(argv[i]);
      const int reps = atoi(argv[i + 1]);
      const int nd = i + 2 < argc ? atoi(argv[i + 2]) : 0;
      const int B = i + 3 < argc ? atoi(argv[i + 3]) : 1;
      const size_t prompt = i + 4 < argc ? atoi(argv[i + 4]) : 64;
      std::vector<double> tp;
      int64_t stopped = os::gpu_stopped_ms();
      auto held = [&](const char* what) {  // time the driver kept our queues off the card (os.h): such numbers do not count
        const int64_t now = os::gpu_stopped_ms();
        if (now != stopped) LOGW("the driver stopped the GPU's queues for %lld ms during the %s", (long long)(now - stopped), what);
        stopped = now;
      };

      const int ctx = getenv("KORAT_BENCH_CTX") ? atoi(getenv("KORAT_BENCH_CTX")) : 0, run = getenv("KORAT_BENCH_RUN") ? atoi(getenv("KORAT_BENCH_RUN")) : 0;
      auto far = [&](int s) {
        Item it;
        it.slot = s;
        for (int k = 0; k < 2048; k++) it.tokens.push_back(ids[k % ids.size()]);
        it.logits = 0;
        m.forward({it});
        m.stretch(s, ctx);
        sync();
      };
      // (what the pools have pages for, in whole pages, as `serve` cuts a prompt)
      auto fitting = [&](int s, int n) {
        while (n > kern::KV_PAGE && !m.fits(s, n)) n = (n - 1) / kern::KV_PAGE * kern::KV_PAGE;
        return n;
      };
      scratch_peak_reset();
      for (int r = 0; r < reps; r++) {
        if (m.moe()) m.moe()->reset_stats();
        m.prof_report();
        const int s = m.alloc_slot();
        if (ctx) far(s);
        Timer t;
        for (int p = 0; p < (int)ids.size();) {
          Item it;
          it.slot = s;
          it.tokens.assign(ids.begin() + p, ids.begin() + p + fitting(s, std::min((int)ids.size() - p, chunk)));
          p += (int)it.tokens.size();
          it.logits = p >= (int)ids.size() ? 1 : 0;
          m.forward({it});
        }
        tp.push_back(t.ms());
        m.free_slot(s);
      }
      if (getenv("KORAT_PROFILE")) fprintf(stderr, "profile (last prefill):\n%s", m.prof_report().c_str());
      if (m.moe()) LOGI("moe (last prefill): %s", m.moe()->stats().str().c_str());
      std::sort(tp.begin(), tp.end());
      LOGI("prefill %zu tokens: best %.2f ms (%.0f tok/s), median %.2f ms; working memory at most %.0f MB of %.0f kept free", ids.size(), tp[0], ids.size() / tp[0] * 1000,
           tp[tp.size() / 2], scratch_peak_reset() / 1048576.0, m.reserve() / 1048576.0);
      held("prefills");
      if (nd > 0) {
        std::vector<int> slots;
        for (int b = 0; b < B; b++) {
          slots.push_back(m.alloc_slot());
          if (ctx) {
            far(slots.back());
            continue;
          }
          const size_t n = std::min<size_t>(ids.size(), prompt), pass = n > 8192 ? (size_t)chunk : n;
          for (size_t p = 0; p < n;) {
            Item it;
            it.slot = slots.back();
            it.tokens.assign(ids.begin() + p, ids.begin() + p + fitting(slots.back(), (int)std::min(n - p, pass)));
            p += it.tokens.size();
            it.logits = 0;
            m.forward({it});
          }
        }
        if (m.moe()) m.moe()->reset_stats();
        m.prof_report();
        Timer t;
        std::vector<double> ts;  // every step's own
        uint64_t hash = 1469598103934665603ull;  // FNV-1a over every step's top-k values and indices: two runs' bits
        for (int k = 0; k < nd; k++) {
          std::vector<Item> items;
          for (int b = 0; b < B; b++) {
            Item it;
            it.slot = slots[b];
            it.tokens = {ids[(k + b * 7) % ids.size()]};
            items.push_back(it);
          }
          Timer t1;
          const auto cs = m.forward_topk(items, 256);  // as serve samples (the full logits rows would time a PCIe download)
          ts.push_back(t1.ms());
          for (const auto& c : cs) {
            auto mix = [&](const void* p, size_t n) { for (size_t i = 0; i < n; i++) hash = (hash ^ ((const uint8_t*)p)[i]) * 1099511628211ull; };
            mix(c.val.data(), c.val.size() * sizeof(float));
            mix(c.idx.data(), c.idx.size() * sizeof(int));
          }
        }
        const double td = t.ms();
        if (getenv("KORAT_PROFILE")) fprintf(stderr, "profile (decode):\n%s", m.prof_report().c_str());
        if (m.moe()) LOGI("moe (decode): %s", m.moe()->stats().str().c_str());
        std::sort(ts.begin(), ts.end());
        LOGI("decode batch %d: %.2f ms/step, %.1f tok/s per seq, %.1f tok/s total; top-k hash %016llx; median step %.2f ms, best %.2f", B, td / nd, nd / td * 1000,
             nd * B / td * 1000, (unsigned long long)hash, ts[ts.size() / 2], ts[0]);
        held("decode steps");
        if (run > 1) {
          std::vector<double> tr;
          for (int k = 0; k < std::max(4, nd / 4); k++) {
            std::vector<Item> items(B);
            for (int b = 0; b < B; b++) {
              items[b].slot = slots[b], items[b].run = true, items[b].logits = 2;
              for (int q = 0; q < run; q++) items[b].tokens.push_back(ids[(k + b * 7 + q) % ids.size()]);
            }
            Timer t1;
            m.forward_topk(items, 256);
            tr.push_back(t1.ms());
            for (int b = 0; b < B; b++) m.accept(slots[b], 1);
          }
          std::sort(tr.begin(), tr.end());
          LOGI("runs of %d rows, batch %d: median %.2f ms, best %.2f", run, B, tr[tr.size() / 2], tr[0]);
        }
        if (m.has_mtp()) {  // what guessing costs: k guesses a sequence, then a pass over them, of which one stands
          for (int k = 1; k < m.most_run(); k++) {
            double tg = 0, tr = 0;
            const int n = std::max(4, nd / 4);
            for (int q = 0; q < n; q++) {
              std::vector<Model::Guess> g;
              std::vector<Item> items;
              for (int b = 0; b < B; b++) g.push_back({slots[b], ids[(q + b * 7) % ids.size()]});
              Timer t1;
              const auto v = m.guess(g, k);
              sync();
              tg += t1.ms();
              for (int b = 0; b < B; b++) {
                Item it;
                it.slot = slots[b];
                it.tokens = {g[b].token};
                it.tokens.insert(it.tokens.end(), v[b].begin(), v[b].end());
                it.run = true;
                it.logits = 2;
                items.push_back(it);
              }
              Timer t2;
              m.forward_topk(items, 256);
              tr += t2.ms();
              for (int b = 0; b < B; b++) m.accept(slots[b], 1);
            }
            LOGI("batch %d, %d guesses: %.2f ms, the pass over them %.2f ms", B, k, tg / n, tr / n);
          }
        }
      }
    } else if (cmd == "stages") {
      if (i + 2 > argc) FAIL("stages <ids.json> <dir>");
      return stages(m, read_ids(argv[i]), argv[i + 1]);
    } else if (cmd == "long") {
      if (i + 3 > argc) FAIL("long <ids.json> <dir> <rows,rows..>");
      std::vector<int> lens;
      for (const char* p = argv[i + 2]; p; p = strchr(p, ',') ? strchr(p, ',') + 1 : nullptr) lens.push_back(atoi(p));
      return long_passes(m, read_ids(argv[i]), lens, argv[i + 1]);
    } else if (cmd == "drafts") {
      if (i + 3 > argc) FAIL("drafts <ids.json> <out> <place> ..");
      std::vector<int> at;
      for (int j = i + 2; j < argc; j++) at.push_back(atoi(argv[j]));
      return chonk_drafts(m, read_ids(argv[i]), argv[i + 1], at);
    } else if (cmd == "serve") {
      if (!save_usage.empty()) FAIL("--save-usage is for gen / logits");
      return serve(m, chunk, decode_chunk, media.get(), spec);
    } else if (cmd == "media") {
      if (i + 2 > argc || !media) FAIL("media <plan.json> <dir>, for a model that takes pictures");
      return media_run(m, *media, argv[i], argv[i + 1]);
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
