// GGUF weight path checks (core/gguf.h, arch/gguf.h):
//   gguf_test types [seed]         random blocks of every decodable ggml type: GPU decode == CPU dequant_row (bitwise),
//                                  fused GEMV / GEMM / GLU per activation (bf16, fp16, int8, int4) against an fp64
//                                  reference, a 3-type stacked linear; writes /dev/shm/gg_blocks/<type>.{bin,f32} for
//                                  tools/ref/gguf_ref.py (gguf-py's dequantize as a second reference)
//   gguf_test file <model.gguf>    real tensors, one per type in the file: decode bitwise + GEMV / GEMM checks
//   gguf_test bench <model.gguf>   per type in the file: fused GEMV (M 1 / 4 / 8) and GEMM (M 512) speed, per activation
//   gguf_test model <model.gguf> [M]  every quantised decoder weight + the head on the GPU: the GEMVs of one decode
//                                  step (M rows), per activation, time and effective bandwidth (weights read once)
//   gguf_test synth <type> <N> <K> [out_prefix]  bench's timings on random blocks of one type (types no file at hand
//                                  has); with out_prefix, writes each output (<prefix>_<act>_M<M>.bin) for A/B compares
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <map>
#include <random>
#include <filesystem>
#include <vector>
#include "core/os.h"
#include "arch/gguf.h"
#include "core/gguf.h"
#include "core/safetensors.h"
#include "runtime/datapath/copy.h"
#include "runtime/runtime.h"

using namespace korat;
namespace G = korat::gguf;

namespace {

int g_fail = 0;

uint16_t rand_half(std::mt19937& r, bool allow_sub) {
  // weight-like magnitudes (2^-14 .. 2), now and then a subnormal: decoded values stay inside fp16's range
  const int e = allow_sub && r() % 16 == 0 ? 0 : 1 + (int)(r() % 15);
  return (uint16_t)(((r() & 1) << 15) | (e << 10) | (r() & 0x3ff));
}

void put16(uint8_t* p, uint16_t v) { memcpy(p, &v, 2); }

// random block of type t with sane scales
void fill_block(int t, uint8_t* b, std::mt19937& r) {
  const int bytes = G::info(t).bytes;
  for (int i = 0; i < bytes; i++) b[i] = (uint8_t)r();
  switch (t) {
    case G::Q4_1: case G::Q5_1: case G::Q4_K: case G::Q5_K:
      put16(b, rand_half(r, true)); put16(b + 2, rand_half(r, true)); break;
    case G::Q2_K: put16(b + 80, rand_half(r, true)); put16(b + 82, rand_half(r, true)); break;
    case G::Q3_K: put16(b + 108, rand_half(r, true)); break;
    case G::Q6_K: put16(b + 208, rand_half(r, true)); break;
    case G::TQ1_0: put16(b + 52, rand_half(r, true)); break;
    case G::TQ2_0: put16(b + 64, rand_half(r, true)); break;
    case G::MXFP4: b[0] = (uint8_t)(110 + r() % 30); break;
    case G::NVFP4: break;  // ue4m3 scales: every byte is finite
    case G::IQ1_M: {       // fp16 scale spread over the top nibbles of the four scale words
      const uint16_t h = rand_half(r, true);
      for (int i = 0; i < 4; i++) {
        uint16_t s;
        memcpy(&s, b + 48 + 2 * i, 2);
        s = (uint16_t)((s & 0x0fff) | (((h >> (4 * i)) & 0xf) << 12));
        memcpy(b + 48 + 2 * i, &s, 2);
      }
    } break;
    default: put16(b, rand_half(r, true)); break;  // d first
  }
}

float round_act(float v, kern::DT xt) {
  if (xt == kern::DT::BF16) return bf2f(f2bf(v));
  if (xt == kern::DT::F16) return (float)(_Float16)v;
  return v;
}

struct Case {
  std::vector<int> types;  // per part
  std::vector<int> rows;
  int K = 0;
};

// weights of a stacked linear: host bytes (row pitch rb per part, parts 256-aligned) + fp32 values
struct HostW {
  std::vector<uint8_t> bytes;
  std::vector<size_t> off;
  std::vector<int64_t> rb;
  std::vector<float> f;  // [N][K]
  int N = 0, K = 0;
};

HostW make_weights(const Case& c, std::mt19937& r, const std::vector<const uint8_t*>* src = nullptr) {
  HostW h;
  h.K = c.K;
  size_t tot = 0;
  for (size_t p = 0; p < c.types.size(); p++) {
    const int64_t rb = (int64_t)align_up(G::row_bytes(c.types[p], c.K), 16);
    tot = align_up(tot, 256);
    h.off.push_back(tot);
    h.rb.push_back(rb);
    tot += (size_t)rb * c.rows[p];
    h.N += c.rows[p];
  }
  h.bytes.assign(tot, 0);
  h.f.resize((size_t)h.N * c.K);
  int n0 = 0;
  for (size_t p = 0; p < c.types.size(); p++) {
    const int t = c.types[p];
    const size_t raw = G::row_bytes(t, c.K);
    for (int i = 0; i < c.rows[p]; i++) {
      uint8_t* row = h.bytes.data() + h.off[p] + (size_t)i * h.rb[p];
      if (src) memcpy(row, (*src)[p] + raw * i, raw);
      else
        for (size_t o = 0; o < raw; o += G::info(t).bytes) fill_block(t, row + o, r);
      G::dequant_row(t, row, h.f.data() + (size_t)(n0 + i) * c.K, c.K);
    }
    n0 += c.rows[p];
  }
  return h;
}

std::vector<kern::gg::Part> parts_of(const Case& c, const HostW& h, const DBuf& w) {
  std::vector<kern::gg::Part> ps;
  int n0 = 0;
  for (size_t p = 0; p < c.types.size(); p++) {
    kern::gg::Part q;
    q.w = w.as<uint8_t>() + h.off[p];
    q.rb = h.rb[p];
    q.type = c.types[p];
    q.n0 = n0;
    q.n = c.rows[p];
    ps.push_back(q);
    n0 += q.n;
  }
  return ps;
}

// GPU decode vs CPU, bitwise (+0 / -0 equal)
bool check_decode(const Case& c, const HostW& h, const DBuf& w, const char* what) {
  auto ps = parts_of(c, h, w);
  size_t bad = 0, tot = 0;
  for (auto& p : ps) {
    DBuf o((size_t)p.n * c.K * 4);
    kern::gg::dequant(p, c.K, o.as<float>(), st_main());
    auto g = download<float>(o.get(), (size_t)p.n * c.K);
    const float* ref = h.f.data() + (size_t)p.n0 * c.K;
    for (size_t i = 0; i < g.size(); i++) {
      const bool eq = g[i] == ref[i] || (std::isnan(g[i]) && std::isnan(ref[i]));
      if (!eq && bad++ < 4)
        fprintf(stderr, "  %s %s: row %zu col %zu gpu %.9g cpu %.9g\n", what, G::name(p.type), i / c.K, i % c.K, g[i], ref[i]);
    }
    tot += g.size();
  }
  if (bad) g_fail++;
  printf("  decode %-34s %s (%zu values%s)\n", what, bad ? "MISMATCH" : "bit-exact", tot,
         bad ? strf(", %zu differ", bad).c_str() : "");
  return !bad;
}

// activations: random rows, device copy in the requested form; xv = values the kernel multiplies by (for the reference)
struct Act {
  kern::gg::GAct a;
  DBuf x, q, s, h;
  std::vector<float> xv;  // [M][K]
};

Act make_act(int M, int K, kern::DT xt, std::mt19937& r) {
  Act A;
  std::normal_distribution<float> nd(0.f, 1.f);
  std::vector<float> x((size_t)M * K);
  for (auto& v : x) v = nd(r) * (r() % 64 == 0 ? 8.f : 1.f);  // a few outliers
  A.a.M = M;
  A.a.K = K;
  A.a.ldx = K;
  A.a.xt = xt;
  if (xt == kern::DT::BF16 || xt == kern::DT::F16) {
    std::vector<uint16_t> b(x.size());
    A.xv.resize(x.size());
    for (size_t i = 0; i < x.size(); i++) {
      A.xv[i] = round_act(x[i], xt);
      if (xt == kern::DT::BF16) b[i] = f2bf(x[i]);
      else {
        const _Float16 hh = (_Float16)x[i];
        memcpy(&b[i], &hh, 2);
      }
    }
    A.x = upload(b);
    A.a.x = A.x.get();
    return A;
  }
  // int8 / int4 codes through the activation quantiser (kern::QuantArgs::qblk)
  std::vector<float> xf(x);
  DBuf xd = upload(xf);
  A.q = DBuf((size_t)M * K);
  A.s = DBuf((size_t)M * K / 32 * 4);
  A.h = DBuf((size_t)M * K / 16 * 4);
  kern::QuantArgs qa;
  qa.x = xd.get(); qa.ldx = K; qa.M = M; qa.K = K; qa.pro = kern::Pro::F32;
  qa.q = A.q.get(); qa.ldq = K; qa.qt = xt; qa.sq = A.s.as<float>(); qa.hs = A.h.as<float>(); qa.qblk = 32; qa.group = 0;
  kern::quant_rows(qa, st_main());
  auto q = download<int8_t>(A.q.get(), (size_t)M * K);
  auto s = download<float>(A.s.get(), (size_t)M * K / 32);
  auto hs = download<float>(A.h.get(), (size_t)M * K / 16);
  const int qmax = xt == kern::DT::I4 ? 7 : 127;
  A.xv.resize(x.size());
  size_t bad = 0;
  for (int m = 0; m < M; m++)
    for (int k = 0; k < K; k++) {
      const size_t i = (size_t)m * K + k;
      const float sc = s[(size_t)m * K / 32 + k / 32];
      A.xv[i] = q[i] * sc;
      if (std::abs(q[i]) > qmax || std::fabs(A.xv[i] - x[i]) > 0.5001f * sc + 1e-30f) bad++;
    }
  for (int m = 0; m < M; m++)
    for (int j = 0; j < K / 16; j++) {
      int sum = 0;
      for (int k = 0; k < 16; k++) sum += q[(size_t)m * K + j * 16 + k];
      const float want = s[(size_t)m * K / 32 + j / 2] * sum;
      if (std::fabs(hs[(size_t)m * K / 16 + j] - want) > 1e-6f * std::fabs(want) + 1e-30f) bad++;
    }
  if (bad) {
    g_fail++;
    printf("  activation quantiser %s: %zu bad values\n", kern::dt_name(xt), bad);
  }
  A.a.x = A.q.get();
  A.a.xs = A.s.as<float>();
  A.a.xh = A.h.as<float>();
  return A;
}

// fp64 reference: sum_k w[n][k] * x[m][k] (+ bias), and the scale sum_k |w x| for the error bound
void reference(const HostW& h, const Act& A, kern::DT xt, const std::vector<float>& bias, std::vector<double>& ref,
               std::vector<double>& mag) {
  const int M = A.a.M, K = h.K, N = h.N;
  ref.assign((size_t)M * N, 0.0);
  mag.assign((size_t)M * N, 0.0);
  std::vector<float> wr((size_t)K);
  for (int n = 0; n < N; n++) {
    // A16 GEMM: weights decoded to bf16 / fp16 for WMMA; the GEMV takes ggml's values as they are
    for (int k = 0; k < K; k++) wr[k] = M > kern::gg::kGemvMax ? round_act(h.f[(size_t)n * K + k], xt) : h.f[(size_t)n * K + k];
    for (int m = 0; m < M; m++) {
      double s = bias.empty() ? 0.0 : bias[n], a = bias.empty() ? 0.0 : std::fabs(bias[n]);
      const float* x = A.xv.data() + (size_t)m * K;
      for (int k = 0; k < K; k++) {
        const double p = (double)wr[k] * x[k];
        s += p;
        a += std::fabs(p);
      }
      ref[(size_t)m * N + n] = s;
      mag[(size_t)m * N + n] = a;
    }
  }
}

double check_out(const std::vector<float>& g, const std::vector<double>& ref, const std::vector<double>& mag, double tol,
                 const std::string& what) {
  double worst = 0;
  size_t bad = 0, at = 0, nan = 0;
  for (size_t i = 0; i < g.size(); i++) {
    const double e = std::fabs(g[i] - ref[i]) / (mag[i] + 1e-30);
    if (std::isnan(e)) {
      nan++;
      continue;
    }
    if (!(e <= tol)) bad++;
    if (e > worst) worst = e, at = i;
  }
  if (bad || nan) {
    g_fail++;
    printf("  %-44s FAIL: %zu outputs off, %zu NaN, worst %.3g (gpu %.9g ref %.9g at %zu)\n", what.c_str(), bad, nan, worst,
           g[at], ref[at], at);
  }
  return worst;
}

const kern::DT kActs[] = {kern::DT::BF16, kern::DT::F16, kern::DT::I8, kern::DT::I4};

// GEMV / GEMM (StoreF32 + bias) and StoreBF16 checks of one stacked linear for each activation and M
void check_linear(const Case& c, const HostW& h, const DBuf& w, std::mt19937& r, const std::string& name,
                  const std::vector<int>& Ms) {
  auto ps = parts_of(c, h, w);
  std::vector<float> bias(h.N);
  for (auto& b : bias) b = (float)((int)(r() % 2001) - 1000) / 4000.f;
  DBuf db = upload(bias);
  for (kern::DT xt : kActs) {
    double worst = 0;
    for (int M : Ms) {
      Act A = make_act(M, c.K, xt, r);
      std::vector<double> ref, mag;
      reference(h, A, xt, bias, ref, mag);
      DBuf o((size_t)M * h.N * 4);
      kern::GemmOut go;
      go.out = o.get(); go.ldo = h.N; go.mode = kern::OutMode::StoreF32; go.bias = db.as<float>();
      kern::gg::gemm(ps.data(), (int)ps.size(), A.a, go, st_main());
      auto g = download<float>(o.get(), (size_t)M * h.N);
      worst = std::max(worst, check_out(g, ref, mag, 2e-5, strf("%s %s M=%d f32", name.c_str(), kern::dt_name(xt), M)));
      // bf16 out, no bias: rounding of the fp32 result
      DBuf ob((size_t)M * h.N * 2);
      go.out = ob.get(); go.mode = kern::OutMode::StoreBF16; go.bias = nullptr;
      kern::gg::gemm(ps.data(), (int)ps.size(), A.a, go, st_main());
      auto gb = download<uint16_t>(ob.get(), (size_t)M * h.N);
      std::vector<float> gf(gb.size());
      std::vector<double> rb(ref), mb(mag);
      for (size_t i = 0; i < gb.size(); i++) {
        gf[i] = bf2f(gb[i]);
        const int n = (int)(i % h.N);
        rb[i] -= bias[n];
        mb[i] = std::max(mb[i] - std::fabs(bias[n]), std::fabs(rb[i]) * 0.0079);  // bf16 half-ulp relative 2^-8
      }
      check_out(gf, rb, mb, 1.0001, strf("%s %s M=%d bf16", name.c_str(), kern::dt_name(xt), M));
    }
    printf("  %-28s %-5s M %-14s worst |err| / sum|w x| = %.2e\n", name.c_str(), kern::dt_name(xt),
           [&] { std::string s; for (int m : Ms) s += (s.empty() ? "" : ",") + std::to_string(m); return s; }().c_str(), worst);
  }
}

// GLU over [gate parts; up parts] (F rows each)
void check_glu(const Case& c, const HostW& h, const DBuf& w, int F, std::mt19937& r, const std::string& name) {
  auto ps = parts_of(c, h, w);
  for (kern::DT xt : kActs)
    for (int M : {3, 70}) {
      Act A = make_act(M, c.K, xt, r);
      std::vector<double> ref, mag;
      reference(h, A, xt, {}, ref, mag);
      DBuf o((size_t)M * F * 2), scratch((size_t)M * F * 4);
      kern::gg::glu(ps.data(), (int)ps.size(), F, A.a, o.get(), F, false, kern::Glu::Silu, scratch.as<float>(), st_main());
      auto g = download<uint16_t>(o.get(), (size_t)M * F);
      size_t bad = 0;
      double worst = 0;
      for (int m = 0; m < M; m++)
        for (int j = 0; j < F; j++) {
          const double gt = ref[(size_t)m * h.N + j], up = ref[(size_t)m * h.N + F + j];
          const double gm = mag[(size_t)m * h.N + j], um = mag[(size_t)m * h.N + F + j];
          const double want = gt / (1.0 + std::exp(-gt)) * up;
          // error bound: bf16 rounding of the result + fp32 sums of gate and up (silu' <= 1.1)
          const double bound = std::fabs(want) * 0.0079 + 1.1 * 2e-5 * gm * std::fabs(up) + 2e-5 * um * std::fabs(gt) + 1e-30;
          const double e = std::fabs(bf2f(g[(size_t)m * F + j]) - want) / bound;
          worst = std::max(worst, e);
          if (!(e <= 1.0)) bad++;
        }
      if (bad) g_fail++;
      printf("  %-28s glu %-5s M=%-3d %s (worst %.2f of bound)\n", name.c_str(), kern::dt_name(xt), M, bad ? "FAIL" : "ok", worst);
    }
}

int run_types(unsigned seed) {
  std::mt19937 r(seed);
  const int K = 768;
  {
    std::error_code ec;
    std::filesystem::create_directory("/dev/shm/gg_blocks", ec);
  }
  int ntypes = 0;
  for (int t = 0; t < G::COUNT; t++) {
    if (!G::quant_type(t) || !kern::gg::supported(t)) continue;
    ntypes++;
    Case c{{t}, {200}, K};
    HostW h = make_weights(c, r);
    // blocks + CPU values for the gguf-py cross-check
    {
      const size_t raw = G::row_bytes(t, K);
      FILE* fb = fopen(strf("/dev/shm/gg_blocks/%s.bin", G::name(t)).c_str(), "wb");
      for (int i = 0; i < 200; i++) fwrite(h.bytes.data() + h.off[0] + (size_t)i * h.rb[0], 1, raw, fb);
      fclose(fb);
      FILE* ff = fopen(strf("/dev/shm/gg_blocks/%s.f32", G::name(t)).c_str(), "wb");
      fwrite(h.f.data(), 4, h.f.size(), ff);
      fclose(ff);
    }
    DBuf w = upload(h.bytes);
    printf("%s\n", G::name(t));
    check_decode(c, h, w, G::name(t));
    check_linear(c, h, w, r, G::name(t), {1, 5, 8, 40, 130});
  }
  printf("stacked linear (3 types)\n");
  {
    Case c{{G::IQ3_S, G::IQ4_XS, G::Q4_K}, {200, 72, 100}, 1024};
    HostW h = make_weights(c, r);
    DBuf w = upload(h.bytes);
    check_decode(c, h, w, "IQ3_S+IQ4_XS+Q4_K");
    check_linear(c, h, w, r, "IQ3_S+IQ4_XS+Q4_K", {1, 7, 33, 200});
  }
  printf("GLU (gate IQ3_S | up IQ4_XS, and gate Q2_K+IQ1_M | up Q6_K)\n");
  {
    Case c{{G::IQ3_S, G::IQ4_XS}, {160, 160}, 768};
    HostW h = make_weights(c, r);
    DBuf w = upload(h.bytes);
    check_glu(c, h, w, 160, r, "IQ3_S|IQ4_XS");
    Case c2{{G::Q2_K, G::IQ1_M, G::Q6_K}, {96, 64, 160}, 768};
    HostW h2 = make_weights(c2, r);
    DBuf w2 = upload(h2.bytes);
    check_glu(c2, h2, w2, 160, r, "Q2_K+IQ1_M|Q6_K");
  }
  printf("%d types, %s\n", ntypes, g_fail ? strf("%d FAILED checks", g_fail).c_str() : "all checks passed");
  return g_fail ? 1 : 0;
}

// one tensor per quantised type of the file: its first rows
std::map<int, const TInfo*> per_type(const SafeTensors& st) {
  std::map<int, const TInfo*> m;
  for (auto& [n, t] : st.all())
    if (t.gg >= 0 && G::quant_type(t.gg) && t.shape.size() == 2 && n.rfind("blk.", 0) == 0 && !m.count(t.gg)) m[t.gg] = &t;
  return m;
}

int run_file(const std::string& path) {
  SafeTensors st(path);
  std::mt19937 r(7);
  for (auto& [t, ti] : per_type(st)) {
    const int K = (int)ti->shape[1], N = std::min<int>(256, (int)ti->shape[0]);
    printf("%s (%s [%lld, %d], first %d rows)\n", G::name(t), ti->name.c_str(), (long long)ti->shape[0], K, N);
    Case c{{t}, {N}, K};
    std::vector<const uint8_t*> src{st.data(*ti)};
    HostW h = make_weights(c, r, &src);
    DBuf w = upload(h.bytes);
    check_decode(c, h, w, ti->name.c_str());
    check_linear(c, h, w, r, G::name(t), {1, 64});
  }
  printf("%s\n", g_fail ? strf("%d FAILED checks", g_fail).c_str() : "all checks passed");
  return g_fail ? 1 : 0;
}

// fused GEMV (M 1 / 4 / 8) and GEMM (M 512) speed of one [N, K] tensor of type t (rows rb bytes apart in hb), per
// activation; dump: write each output to <dump>_<act>_M<M>.bin
void bench_tensor(int t, const char* name, int N, int K, int64_t rb, const std::vector<uint8_t>& hb, std::mt19937& r,
                  const char* dump = nullptr) {
  const int64_t raw = (int64_t)G::row_bytes(t, K);
  {
    // copies totalling >= 256 MB, cycled: every GEMV reads its weights from memory, not the 64 MB last-level cache
    const int nc = std::max(2, (int)((256u << 20) / hb.size()) + 1);
    std::vector<DBuf> cp;
    for (int c = 0; c < nc; c++) {
      cp.emplace_back(hb.size(), false);
      h2d(cp.back().get(), hb.data(), hb.size());
    }
    for (kern::DT xt : kActs) {
      double res[4];
      const int Ms[4] = {1, 4, 8, 512};
      for (int i = 0; i < 4; i++) {
        const int M = Ms[i];
        Act A = make_act(M, K, xt, r);
        DBuf o((size_t)M * N * 2);
        kern::GemmOut go;
        go.out = o.get(); go.ldo = N; go.mode = kern::OutMode::StoreBF16;
        auto run = [&](int c) {
          kern::gg::Part p;
          p.w = cp[c % nc].as<uint8_t>(); p.rb = rb; p.type = t; p.n0 = 0; p.n = N;
          kern::gg::gemm(&p, 1, A.a, go, st_main());
        };
        for (int j = 0; j < nc; j++) run(j);
        sync();
        const int it = M == 512 ? 20 : std::max(200, 2 * nc);
        double best = 1e30;
        for (int rep = 0; rep < 3; rep++) {
          Timer tm;
          for (int j = 0; j < it; j++) run(j);
          sync();
          best = std::min(best, tm.ms() / 1e3 / it);
        }
        res[i] = M == 512 ? 2.0 * M * N * K / best / 1e12 : (double)raw * N / best / 1e9;
        if (dump) {
          const std::string f = strf("%s_%s_M%d.bin", dump, kern::dt_name(xt), M);
          auto g = download<uint16_t>(o.get(), (size_t)M * N);
          FILE* fo = fopen(f.c_str(), "wb");
          if (!fo) throw std::runtime_error("cannot write " + f);
          fwrite(g.data(), 2, g.size(), fo);
          fclose(fo);
        }
      }
      printf("%-8s %-34s %8.1f | %-5s %9.0f %9.0f %9.0f %12.1f\n", G::name(t), name, (double)raw * N / 1e6,
             kern::dt_name(xt), res[0], res[1], res[2], res[3]);
    }
  }
}

void bench_header() {
  printf("%-8s %-34s %8s | %-5s %9s %9s %9s %12s\n", "type", "tensor", "MB", "act", "M=1 GB/s", "M=4", "M=8", "M=512 TFLOPS");
}

int run_bench(const std::string& path) {
  SafeTensors st(path);
  std::mt19937 r(9);
  bench_header();
  for (auto& [t, ti] : per_type(st)) {
    const int N = (int)ti->shape[0], K = (int)ti->shape[1];
    const int64_t raw = (int64_t)G::row_bytes(t, K), rb = (int64_t)align_up(raw, 16);
    std::vector<uint8_t> hb((size_t)rb * N);
    const uint8_t* s = st.data(*ti);
    for (int i = 0; i < N; i++) memcpy(hb.data() + (size_t)rb * i, s + (size_t)raw * i, raw);
    bench_tensor(t, ti->name.c_str(), N, K, rb, hb, r);
  }
  return 0;
}

int run_synth(const std::string& type, int N, int K, const char* dump) {
  int t = -1;
  for (int i = 0; i < G::COUNT; i++)
    if (G::quant_type(i) && type == G::name(i)) t = i;
  if (t < 0 || !kern::gg::supported(t)) throw std::runtime_error("no decodable ggml type " + type);
  if (K % G::info(t).blck) throw std::runtime_error(strf("K must be a multiple of %d", G::info(t).blck));
  std::mt19937 r(9);
  const int64_t raw = (int64_t)G::row_bytes(t, K), rb = (int64_t)align_up(raw, 16);
  std::vector<uint8_t> hb((size_t)rb * N, 0);
  for (int i = 0; i < N; i++)
    for (int64_t o = 0; o < raw; o += G::info(t).bytes) fill_block(t, hb.data() + (size_t)rb * i + o, r);
  bench_header();
  bench_tensor(t, strf("random [%d, %d]", N, K).c_str(), N, K, rb, hb, r, dump);
  return 0;
}

int run_model(const std::string& path, int M) {
  SafeTensors st(path);
  std::mt19937 r(11);
  struct W {
    DBuf buf;
    kern::gg::Part p;
    int K;
  };
  std::vector<W> ws;
  size_t bytes = 0, nmax = 0;
  for (auto& [n, t] : st.all()) {
    const bool head = n == "lm_head.weight";
    if (!(head || n.rfind("model.", 0) == 0) || t.gg < 0 || !G::quant_type(t.gg) || t.shape.size() != 2) continue;
    const int N = (int)t.shape[0], K = (int)t.shape[1];
    const int64_t raw = (int64_t)G::row_bytes(t.gg, K), rb = (int64_t)align_up(raw, 16);
    std::vector<uint8_t> hb((size_t)rb * N);
    const uint8_t* s = st.data(t);
    for (int i = 0; i < N; i++) memcpy(hb.data() + (size_t)rb * i, s + (size_t)raw * i, raw);
    W w;
    w.buf = DBuf(hb.size(), false);
    h2d(w.buf.get(), hb.data(), hb.size());
    w.p.w = w.buf.as<uint8_t>(); w.p.rb = rb; w.p.type = t.gg; w.p.n0 = 0; w.p.n = N;
    w.K = K;
    bytes += (size_t)raw * N;
    nmax = std::max(nmax, (size_t)N);
    ws.push_back(std::move(w));
  }
  printf("%zu quantised tensors, %.2f GB\n", ws.size(), bytes / 1e9);
  DBuf o(nmax * M * 4);
  for (kern::DT xt : kActs) {
    std::map<int, Act> acts;  // per K
    for (auto& w : ws)
      if (!acts.count(w.K)) acts.emplace(w.K, make_act(M, w.K, xt, r));
    auto sweep = [&] {
      for (auto& w : ws) {
        kern::GemmOut go;
        go.out = o.get(); go.ldo = w.p.n; go.mode = kern::OutMode::StoreBF16;
        kern::gg::gemm(&w.p, 1, acts.at(w.K).a, go, st_main());
      }
    };
    sweep();
    sync();
    double best = 1e30;
    for (int it = 0; it < 5; it++) {
      Timer tm;
      sweep();
      sync();
      best = std::min(best, tm.ms());
    }
    printf("  %-5s M=%d: %.2f ms per step, %.0f GB/s\n", kern::dt_name(xt), M, best, bytes / (best / 1e3) / 1e9);
  }
  return 0;
}

}  // namespace

int main(int argc, char** argv) {
  korat::os::init();
  if (argc < 2) {
    fprintf(stderr, "usage: gguf_test types [seed] | file model.gguf | bench model.gguf | model model.gguf [M] | "
                    "synth TYPE N K [out_prefix]\n");
    return 2;
  }
  try {
    device_init();
    const std::string mode = argv[1];
    if (mode == "types") return run_types(argc > 2 ? (unsigned)atoi(argv[2]) : 1);
    if (mode == "file" && argc > 2) return run_file(argv[2]);
    if (mode == "bench" && argc > 2) return run_bench(argv[2]);
    if (mode == "model" && argc > 2) return run_model(argv[2], argc > 3 ? atoi(argv[3]) : 1);
    if (mode == "synth" && argc > 4) return run_synth(argv[2], atoi(argv[3]), atoi(argv[4]), argc > 5 ? argv[5] : nullptr);
    fprintf(stderr, "unknown mode\n");
    return 2;
  } catch (const std::exception& e) {
    fprintf(stderr, "error: %s\n", e.what());
    return 1;
  }
}
