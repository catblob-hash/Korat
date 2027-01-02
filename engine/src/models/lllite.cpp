#include "models/lllite.h"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <map>
#include <regex>
#include <thread>
#include "arch/lite.h"
#include "runtime/ops.h"

namespace korat {

static void on_threads(int n, const std::function<void(int, int)>& f) {
  const int T = std::max(1, std::min({n, (int)std::thread::hardware_concurrency() / 2, 8}));
  std::vector<std::thread> th;
  for (int t = 1; t < T; t++) th.emplace_back([&, t] { f((int)((int64_t)n * t / T), (int)((int64_t)n * (t + 1) / T)); });
  f(0, n / T);
  for (auto& t : th) t.join();
}

static const char* cond_prefix(const SafeTensors& st) {
  for (const char* p : {"lllite_conditioning1.", "moss_lllite.conditioner.", "krea2_lllite.conditioner.", "conditioner."})
    if (st.has(std::string(p) + "conv1.weight")) return p;
  return nullptr;
}
bool Lllite::is(const SafeTensors& st) { return cond_prefix(st) != nullptr; }

Lllite::Lllite(const std::string& path) : path_(path) {
  const SafeTensors st(path);
  const char* cp = cond_prefix(st);
  if (!cp) FAIL("%s is not a ControlNet-LLLite file", path.c_str());
  if (const std::string v = st.meta("lllite.version"); !v.empty() && v != "2") FAIL("%s: LLLite of version %s (2 is what runs)", path.c_str(), v.c_str());
  masked_ = st.meta("lllite.inpaint_masked_input") == "true" || st.meta("lllite.inpaint_masked_input") == "True";
  const std::string C = cp;
  auto conv = [&](const std::string& name, int stride, int dil) {
    const TInfo& t = st.info(name + ".weight");
    if (t.shape.size() != 4 || t.shape[2] != t.shape[3]) FAIL("%s: %s is not a square convolution", path.c_str(), name.c_str());
    Conv c;
    c.out = (int)t.shape[0], c.in = (int)t.shape[1], c.k = (int)t.shape[2], c.stride = stride, c.dil = dil;
    const std::vector<float> w = st.to_f32(name + ".weight");
    c.w.resize(w.size());
    for (int o = 0; o < c.out; o++)
      for (int i = 0; i < c.in; i++)
        for (int y = 0; y < c.k; y++)
          for (int x = 0; x < c.k; x++) c.w[(((size_t)y * c.k + x) * c.in + i) * c.out + o] = w[(((size_t)o * c.in + i) * c.k + y) * c.k + x];
    c.b = st.to_f32(name + ".bias");
    return c;
  };
  auto norm = [&](const std::string& name) { return Norm{st.to_f32(name + ".weight"), st.to_f32(name + ".bias")}; };
  stem_ = {conv(C + "conv1", 4, 1), conv(C + "conv2", 1, 1), conv(C + "conv3", 4, 1)};
  stem_n_ = {norm(C + "norm1"), norm(C + "norm2"), norm(C + "norm3")};
  cin_ = stem_[0].in;
  for (int i = 0; st.has(C + strf("resblocks.%d.conv1.weight", i)); i++) {
    const std::string r = C + strf("resblocks.%d.", i);
    res_.push_back({{conv(r + "conv1", 1, 1), conv(r + "conv2", 1, 1)}, {norm(r + "norm1"), norm(r + "norm2")}});
  }
  if (st.has(C + "aspp.proj.0.weight")) {
    std::vector<int> dil;
    std::string d = st.meta("lllite.aspp_dilations");
    if (d.empty()) d = st.meta("moss_lllite.aspp_dilations");
    if (d.empty()) d = st.meta("krea2_lllite.aspp_dilations");
    if (d.empty()) d = "1,2,4,8";
    for (const char* p = d.c_str(); *p;) {
      dil.push_back(atoi(p));
      while (*p && *p != ',') p++;
      if (*p) p++;
    }
    for (size_t i = 0; i < dil.size(); i++) {
      const std::string b = C + strf("aspp.branches.%zu.", i);
      aspp_.push_back({conv(b + "0", 1, dil[i]), norm(b + "1")});
    }
    aspp_.push_back({conv(C + "aspp.global_conv.0", 1, 1), norm(C + "aspp.global_conv.1")});
    aspp_.push_back({conv(C + "aspp.proj.0", 1, 1), norm(C + "aspp.proj.1")});
  }
  proj_ = conv(C + "proj", 1, 1);
  out_ = norm(C + "out_norm");
  E_ = proj_.out;

  static const std::regex ra(R"(^lllite_dit_blocks_(\d+)_(self_attn_[qkv]_proj|cross_attn_q_proj|mlp_layer1)\.down\.weight$)");
  static const std::regex rm(R"(^(?:\w+_lllite\.)?blocks\.(\d+)\.(q|k|v|[\w.]+)\.down\.weight$)");
  for (auto& kv : st.all()) {
    std::smatch m;
    const std::string& k = kv.first;
    if (k.size() < 12 || k.compare(k.size() - 12, 12, ".down.weight")) continue;
    Module o;
    if (std::regex_match(k, m, ra)) {
      const std::string t = m[2];
      o.target = t == "mlp_layer1" ? "mlp.layer1" : t.substr(0, t.find("_attn") + 5) + "." + t.substr(t.find("_attn") + 6);
    } else if (std::regex_match(k, m, rm)) {
      o.target = m[2];
    } else {
      FAIL("%s: a module of an unknown name, %s", path.c_str(), k.c_str());
    }
    o.block = std::stoi(m[1]);
    const std::string p = k.substr(0, k.size() - 11);
    const TInfo& t = st.info(k);
    o.n = (int)t.shape[0];
    if (!K_) K_ = (int)t.shape[1];
    o.down = st.to_f32(k), o.bd = st.to_f32(p + "down.bias"), o.mid = st.to_f32(p + "mid.weight"), o.bm = st.to_f32(p + "mid.bias");
    o.film = st.to_f32(p + "cond_to_film.weight"), o.bf = st.to_f32(p + "cond_to_film.bias"), o.up = st.to_f32(p + "up.weight"), o.bu = st.to_f32(p + "up.bias");
    o.depth = st.to_f32(p + "depth_embed");
    const size_t n = o.n, E = E_, K = K_;
    if (n % 16 || n > 128 || t.shape[1] != K_ || o.bd.size() != n || o.mid.size() != n * (n + E) || o.bm.size() != n || o.film.size() != 2 * n * E || o.bf.size() != 2 * n || o.up.size() != K * n ||
        o.bu.size() != K || o.depth.size() != E)
      FAIL("%s: %s has another shape than LLLite's modules", path.c_str(), p.c_str());
    blocks_ = std::max(blocks_, o.block + 1);
    mods_.push_back(std::move(o));
  }
  if (mods_.empty()) FAIL("%s: no LLLite modules", path.c_str());
  LOGI("LLLite %s: %zu modules of %d blocks (%d hidden values), a condition of %d channels%s", path.c_str(), mods_.size(), blocks_, mods_[0].n, cin_, masked_ ? ", its picture blanked under the mask" : "");
}

// o[co] += the ci values of a pixel times their rows of w, four rows at a time
static inline __attribute__((always_inline)) void taps(float* __restrict o, const float* __restrict w, const float* __restrict in, int ci, int co) {
  int k = 0;
  for (; k + 4 <= ci; k += 4, w += 4 * co)
    for (int n = 0; n < co; n++) o[n] += in[k] * w[n] + in[k + 1] * w[co + n] + in[k + 2] * w[2 * co + n] + in[k + 3] * w[3 * co + n];
  for (; k < ci; k++, w += co)
    for (int n = 0; n < co; n++) o[n] += in[k] * w[n];
}
using Taps = void (*)(float*, const float*, const float*, int, int);
static void taps_any(float* o, const float* w, const float* in, int ci, int co) { taps(o, w, in, ci, co); }
#if defined(__x86_64__)
__attribute__((target("avx2,fma"))) static void taps_avx2(float* o, const float* w, const float* in, int ci, int co) { taps(o, w, in, ci, co); }
static Taps best_taps() { return __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma") ? taps_avx2 : taps_any; }
#else
static Taps best_taps() { return taps_any; }
#endif

Lllite::Map Lllite::run(const Conv& c, const Map& x) {
  static const Taps add = best_taps();
  if (x.C != c.in) FAIL("LLLite: %d channels into a convolution of %d", x.C, c.in);
  Map y;
  const int pad = c.stride > 1 ? 0 : c.dil * (c.k / 2);
  y.H = (x.H + 2 * pad - c.dil * (c.k - 1) - 1) / c.stride + 1, y.W = (x.W + 2 * pad - c.dil * (c.k - 1) - 1) / c.stride + 1, y.C = c.out;
  y.v.resize((size_t)y.H * y.W * y.C);
  on_threads(y.H, [&](int a, int b) {
    for (int i = a; i < b; i++)
      for (int j = 0; j < y.W; j++) {
        float* o = &y.v[((size_t)i * y.W + j) * y.C];
        std::copy(c.b.begin(), c.b.end(), o);
        for (int u = 0; u < c.k; u++) {
          const int r = i * c.stride - pad + u * c.dil;
          if (r < 0 || r >= x.H) continue;
          for (int v = 0; v < c.k; v++) {
            const int q = j * c.stride - pad + v * c.dil;
            if (q < 0 || q >= x.W) continue;
            const float* in = &x.v[((size_t)r * x.W + q) * x.C];
            add(o, &c.w[((size_t)u * c.k + v) * c.in * c.out], in, c.in, c.out);
          }
        }
      }
  });
  return y;
}

// GroupNorm (8 groups, fewer where they do not divide the channels), then SiLU
void Lllite::norm(const Norm& n, Map& x, bool silu) {
  int G = 8;
  while (G > 1 && x.C % G) G /= 2;
  const int per = x.C / G;
  const size_t px = (size_t)x.H * x.W;
  std::vector<double> s(G, 0), q(G, 0);
  for (size_t p = 0; p < px; p++)
    for (int g = 0; g < G; g++)
      for (int c = g * per; c < (g + 1) * per; c++) {
        const double v = x.v[p * x.C + c];
        s[g] += v, q[g] += v * v;
      }
  std::vector<float> mean(G), f(G);
  for (int g = 0; g < G; g++) {
    const double N = (double)px * per, m = s[g] / N;
    mean[g] = (float)m;
    f[g] = (float)(1 / sqrt(std::max(0., q[g] / N - m * m) + 1e-5));
  }
  on_threads(x.H, [&](int a, int b) {
    for (size_t p = (size_t)a * x.W; p < (size_t)b * x.W; p++)
      for (int c = 0; c < x.C; c++) {
        float& v = x.v[p * x.C + c];
        v = (v - mean[c / per]) * f[c / per] * n.w[c] + n.b[c];
        if (silu) v = v / (1.f + expf(-v));
      }
  });
}

std::vector<float> Lllite::condition(const std::vector<float>& picture, int H, int W) const {
  if (H % 16 || W % 16 || picture.size() != (size_t)H * W * cin_) FAIL("LLLite: a condition of %zu values for %d x %d, %d channels", picture.size(), W, H, cin_);
  Map x{H, W, cin_, picture};
  for (int i = 0; i < 3; i++) x = run(stem_[i], x), norm(stem_n_[i], x, true);
  for (const Res& r : res_) {
    Map h = x;
    for (int i = 0; i < 2; i++) norm(r.n[i], h, true), h = run(r.c[i], h);
    for (size_t k = 0; k < x.v.size(); k++) x.v[k] += h.v[k];
  }
  if (!aspp_.empty()) {
    const size_t B = aspp_.size() - 1, px = (size_t)x.H * x.W;  // the branches: the dilated ones and the pooled one
    Map all{x.H, x.W, (int)B * x.C, std::vector<float>(px * B * x.C)};
    for (size_t b = 0; b < B; b++) {
      const bool pool = b + 1 == B;
      Map y;
      if (pool) {
        Map one{1, 1, x.C, std::vector<float>(x.C, 0.f)};
        std::vector<double> s(x.C, 0);
        for (size_t p = 0; p < px; p++)
          for (int c = 0; c < x.C; c++) s[c] += x.v[p * x.C + c];
        for (int c = 0; c < x.C; c++) one.v[c] = (float)(s[c] / px);
        y = run(aspp_[b].c, one);
      } else {
        y = run(aspp_[b].c, x);
      }
      norm(aspp_[b].n, y, true);
      for (size_t p = 0; p < px; p++) std::copy_n(&y.v[pool ? 0 : p * y.C], y.C, &all.v[p * all.C + b * x.C]);
    }
    x = run(aspp_[B].c, all);
    norm(aspp_[B].n, x, true);
  }
  x = run(proj_, x);
  for (size_t p = 0; p < (size_t)x.H * x.W; p++) {  // LayerNorm
    float* v = &x.v[p * E_];
    double s = 0, q = 0;
    for (int c = 0; c < E_; c++) s += v[c], q += (double)v[c] * v[c];
    const double m = s / E_, f = 1 / sqrt(std::max(0., q / E_ - m * m) + 1e-5);
    for (int c = 0; c < E_; c++) v[c] = (float)((v[c] - m) * f) * out_.w[c] + out_.b[c];
  }
  return x.v;
}

size_t LiteCond::bytes() const {
  size_t n = 0;
  for (auto& b : g) n += 2 * b.size();
  return n;
}

std::shared_ptr<LiteCond> lite_condition(const Lllite& f, const std::vector<float>& emb, int T) {
  const int E = (int)(emb.size() / T);
  auto out = std::make_shared<LiteCond>();
  out->T = T;
  for (const Lllite::Module& m : f.modules()) {
    const int n = m.n;
    std::vector<uint16_t> g((size_t)T * n), c((size_t)T * n);
    on_threads(T, [&](int a, int b) {
      std::vector<float> l(E), o(3 * n);
      for (int t = a; t < b; t++) {
        for (int e = 0; e < E; e++) l[e] = emb[(size_t)t * E + e] + m.depth[e];
        for (int j = 0; j < 2 * n; j++) {
          float s = m.bf[j];
          for (int e = 0; e < E; e++) s += m.film[(size_t)j * E + e] * l[e];
          o[j] = s;
        }
        for (int j = 0; j < n; j++) {
          float s = m.bm[j];
          for (int e = 0; e < E; e++) s += m.mid[(size_t)j * (E + n) + e] * l[e];
          const float k = 1.f + o[j];
          g[(size_t)t * n + j] = f2bf(k);
          c[(size_t)t * n + j] = f2bf(s * k + o[n + j]);
        }
      }
    });
    out->g.push_back(upload(g));
    out->c.push_back(upload(c));
  }
  return out;
}

static thread_local const LiteRun* t_lite = nullptr;
LiteRun::Use::Use(const LiteRun* r) : prev(t_lite) { t_lite = r; }
LiteRun::Use::~Use() { t_lite = prev; }
const LiteRun* lite_run() { return t_lite; }

void lite_tail(const LoraPart& p, bf16_t* h, int M) {
  const LiteRun* run = lite_run();
  for (const LoraPart::Lite& l : p.lites) {
    kern::LiteArgs a;
    a.ldh = p.r;
    a.w = l.w.as<uint32_t>();
    a.n = l.n;
    a.np = l.np;
    a.cr = l.np ? l.cr.as<uint32_t>() : nullptr;
    auto rows = [&](int r0, int n, const LiteJob* job, float sigma) {
      if (n <= 0) return;
      a.h = h + (size_t)r0 * p.r + l.c0;
      a.p = l.np ? h + (size_t)r0 * p.r + l.p0 : nullptr;
      a.M = n;
      a.g = a.c = nullptr;
      if (job) {
        const LiteJob::One& o = job->files.at(l.file);
        if (o.cond->T != n) FAIL("LLLite: a condition of %d tokens for %d", o.cond->T, n);
        a.g = o.cond->g[l.module].as<bf16_t>();
        a.c = o.cond->c[l.module].as<bf16_t>();
        a.s = sigma <= o.from && sigma >= o.to ? o.strength : 0.f;
      }
      kern::lite_rows(a, st_main());
    };
    int at = 0;
    if (run)
      for (auto& r : run->rows) {
        rows(at, r.r0 - at, nullptr, 0.f);
        rows(r.r0, r.n, r.job, r.sigma);
        at = r.r0 + r.n;
      }
    rows(at, M - at, nullptr, 0.f);
  }
}

// [n][np] -> [np / 2][n]: the pair of two inputs of every output (arch/lite.h)
static DBuf pairs(const std::vector<float>& w, int n, int np) {
  std::vector<uint32_t> p((size_t)np / 2 * n);
  for (int j = 0; j < n; j++)
    for (int k = 0; k < np / 2; k++) p[(size_t)k * n + j] = (uint32_t)f2bf(w[(size_t)j * np + 2 * k]) | (uint32_t)f2bf(w[(size_t)j * np + 2 * k + 1]) << 16;
  return upload(p);
}

void attach_lites(Linear& lin, const std::vector<LiteOn>& on, int one_slot) {
  if (on.empty()) return;
  if (lin.glu_split || lin.loras.size() > 1) FAIL("LLLite: a linear of this kind takes none");
  const int K = lin.K, N = lin.N;
  const std::shared_ptr<const LoraPart::Host> had = lin.loras.empty() ? nullptr : lin.loras[0].host;
  if (!lin.loras.empty() && !had) FAIL("LLLite: the LoRA's matrices are not kept");
  const int R0 = had ? (had->R + 15) / 16 * 16 : 0;
  int R = R0;
  for (auto& o : on) R += o.m->n + 16;
  std::vector<float> A((size_t)R * K, 0.f), B((size_t)N * R, 0.f), bias(R, 0.f);
  std::vector<int> slot;
  std::vector<std::pair<int, int>> span(R, {-1, -1});
  if (had) {
    for (int r = 0; r < had->R; r++) std::copy_n(&had->A[(size_t)r * K], K, &A[(size_t)r * K]);
    for (int n = 0; n < N; n++) std::copy_n(&had->B[(size_t)n * had->R], had->R, &B[(size_t)n * R]);
  }
  if (one_slot >= 0) {
    slot.assign(R, one_slot);
    for (int r = 0; r < R0; r++) slot[r] = had && r < had->R && !had->slot.empty() ? had->slot[r] : -1;
  }
  // W up (and W bu) by the linear itself, with what LoRAs change of it: the rows of the product with up's columns
  DBuf keep = std::move(lin.bias);
  lin.bias = DBuf();
  int at = R0;
  std::vector<int> first;
  for (auto& o : on) {
    const Lllite::Module& m = *o.m;
    if ((int)m.bu.size() != K) FAIL("LLLite: rows of %zu values for a linear of %d", m.bu.size(), K);
    std::vector<uint16_t> x((size_t)(m.n + 1) * K);
    for (int k = 0; k < K; k++) {
      for (int c = 0; c < m.n; c++) x[(size_t)c * K + k] = f2bf(m.up[(size_t)k * m.n + c]);
      x[(size_t)m.n * K + k] = f2bf(m.bu[k]);
    }
    const int M = m.n + 1;
    DBuf dx = upload(x), y((size_t)M * N * 4), s;
    QAct qa;
    quant_act(qa, dx.get(), K, M, K, kern::Pro::BF16, nullptr, 0.f, lin, WT::BF16, lin.lora_active());
    kern::GemmOut g;
    g.out = y.get(); g.ldo = N; g.mode = kern::OutMode::StoreF32;
    linear_rows(lin, qa, 0, M, g, lora_extra(lin, qa.xbp, qa.ldb, M, s));
    const std::vector<float> v = download<float>(y.get(), (size_t)M * N);
    first.push_back(at);
    for (int c = 0; c < m.n; c++) {
      std::copy_n(&m.down[(size_t)c * K], K, &A[(size_t)(at + c) * K]);
      bias[at + c] = m.bd[c];
    }
    bias[at + m.n] = 1.f;
    for (int c = 0; c < M; c++)
      for (int n = o.row0; n < o.row0 + o.rows; n++) B[(size_t)n * R + at + c] = v[(size_t)c * N + n];
    for (int c = 0; c < m.n + 16; c++) span[at + c] = {o.row0, o.row0 + o.rows - 1};
    at += m.n + 16;
  }
  lin.bias = std::move(keep);
  std::vector<int> pos;
  LoraPart p = make_lora_part(A, B, R, N, K, slot, false, &span, &pos);
  std::vector<float> b(p.r, 0.f);
  for (int c = 0; c < R; c++)
    if (pos[c] >= 0) b[pos[c]] = bias[c];
  p.abias = upload(b);
  for (size_t i = 0; i < on.size(); i++) {
    const Lllite::Module& m = *on[i].m;
    LoraPart::Lite l;
    l.n = m.n, l.file = on[i].file, l.module = on[i].module, l.c0 = pos[first[i]];
    for (int c = 0; c < m.n + 16; c++)
      if (pos[first[i] + c] != l.c0 + c) FAIL("LLLite: a module's columns are apart");
    const int E = (int)m.depth.size(), n = m.n;
    std::vector<float> w((size_t)n * n);
    for (int j = 0; j < n; j++) std::copy_n(&m.mid[(size_t)j * (E + n) + E], n, &w[(size_t)j * n]);
    l.w = pairs(w, n, n);
    // the files before it on the same rows: what they add to x comes through its down projection
    size_t f = i;
    while (f > 0 && on[f - 1].row0 == on[i].row0) f--;
    if (f < i) {
      l.p0 = pos[first[f]];
      l.np = first[i] - first[f];
      std::vector<float> cr((size_t)n * l.np, 0.f);
      for (size_t q = f; q < i; q++) {
        const Lllite::Module& e = *on[q].m;
        for (int j = 0; j < n; j++)
          for (int c = 0; c <= e.n; c++) {
            double s = 0;
            for (int k = 0; k < K; k++) s += (double)m.down[(size_t)j * K + k] * (c < e.n ? e.up[(size_t)k * e.n + c] : e.bu[k]);
            cr[(size_t)j * l.np + first[q] - first[f] + c] = (float)s;
          }
      }
      l.cr = pairs(cr, n, l.np);
    }
    p.lites.push_back(std::move(l));
  }
  p.host = had;  // (another set of files goes onto the LoRA alone)
  lin.loras.clear();
  lin.loras.push_back(std::move(p));
}

void detach_lites(Linear& lin) {
  if (lin.loras.empty() || lin.loras[0].lites.empty()) return;
  const std::shared_ptr<const LoraPart::Host> h = lin.loras[0].host;
  lin.loras.clear();
  if (!h) return;
  lin.loras.push_back(make_lora_part(h->A, h->B, h->R, lin.N, lin.K, h->slot, lin.glu_split));
  lin.loras.back().host = h;
}

std::shared_ptr<const Lllite> lllite_file(const std::string& path) {
  static std::vector<std::pair<std::string, std::shared_ptr<const Lllite>>> known;  // (the GPU's thread)
  std::error_code e;
  const std::string key = path + "|" + std::to_string(std::filesystem::last_write_time(path, e).time_since_epoch().count());
  for (size_t i = 0; i < known.size(); i++)
    if (known[i].first == key) {
      std::rotate(known.begin(), known.begin() + i, known.begin() + i + 1);
      return known[0].second;
    }
  known.insert(known.begin(), {key, std::make_shared<const Lllite>(path)});
  if (known.size() > 4) known.pop_back();
  return known[0].second;
}

void LiteSet::set(const std::vector<std::string>& paths, const std::string& key, int K, int one_slot, const Place& place, const std::function<void(int, bool)>& hold) {
  for (Linear* l : on_) detach_lites(*l);
  drop();
  if (paths.empty()) return;
  Timer t;
  for (auto& p : paths) {
    files_.push_back(lllite_file(p));
    if (files_.back()->K() != K) {
      const int k = files_.back()->K();
      files_.clear();
      FAIL("%s is made for a model of width %d, this one has %d", p.c_str(), k, K);
    }
  }
  // by linear: targets in the order of their rows, the files one after the other
  std::map<int, std::map<Linear*, std::vector<LiteOn>>> per;  // block -> ..
  int n = 0, off = 0;
  for (size_t f = 0; f < files_.size(); f++)
    for (size_t i = 0; i < files_[f]->modules().size(); i++) {
      const Lllite::Module& m = files_[f]->modules()[i];
      LitePlace p = place(m, files_[f]->blocks());
      if (!p.lin) {
        off++;
        continue;
      }
      per[p.block][p.lin].push_back({&m, (int)f, (int)i, p.row0, p.rows});
      n++;
    }
  if (!n) FAIL("%s: none of its modules has a place in this model", paths[0].c_str());
  for (auto& [b, lins] : per) {
    hold(b, true);
    for (auto& [lin, l] : lins) {
      std::stable_sort(l.begin(), l.end(), [](const LiteOn& x, const LiteOn& y) { return x.row0 < y.row0; });
      attach_lites(*lin, l, one_slot);
      on_.push_back(lin);
    }
    hold(b, false);
  }
  paths_ = paths;
  key_ = key;
  LOGI("LLLite: %zu file%s, %d modules in front of %zu linears%s, %.0f ms", paths.size(), paths.size() > 1 ? "s" : "", n, on_.size(), off ? strf(" (%d without a place)", off).c_str() : "", t.ms());
}

std::vector<float> fit_picture(const std::vector<float>& in, int h0, int w0, int C, int H, int W, bool nearest) {
  // of the side that is too long only a part stays, its middle. (In this order of operations: an exact half goes the way the nets' own programs round it)
  const double was = (double)w0 / h0, now = (double)W / H;
  auto spare = [](int side, double part) { return (int)nearbyint((side - side * std::min(part, 1.0)) / 2); };
  const int x = spare(w0, now / was), y = spare(h0, was / now), h = h0 - 2 * y, w = w0 - 2 * x;
  if (h == H && w == W) {
    if (!x && !y) return in;
  }
  struct Taps { int i[4]; float w[4]; };
  auto taps = [&](int n, int m) {
    std::vector<Taps> t(m);
    const float A = -0.75f, sc = (float)n / (float)m;
    auto c1 = [&](float v) { return ((A + 2.f) * v - (A + 3.f)) * v * v + 1.f; };
    auto c2 = [&](float v) { return ((A * v - 5.f * A) * v + 8.f * A) * v - 4.f * A; };
    for (int o = 0; o < m; o++) {
      if (nearest) {
        t[o] = {{std::min(n - 1, (int)floorf((o + 0.5f) * sc)), 0, 0, 0}, {1.f, 0.f, 0.f, 0.f}};
        continue;
      }
      const float s = sc * (o + 0.5f) - 0.5f, f = floorf(s), d = s - f;
      const float k[4] = {c2(d + 1.f), c1(d), c1(1.f - d), c2(2.f - d)};
      for (int q = 0; q < 4; q++) t[o].i[q] = std::min(n - 1, std::max(0, (int)f - 1 + q)), t[o].w[q] = k[q];
    }
    return t;
  };
  const std::vector<Taps> ty = taps(h, H), tx = taps(w, W);
  std::vector<float> out((size_t)H * W * C);
  on_threads(H, [&](int a, int b) {
    for (int r = a; r < b; r++)
      for (int c = 0; c < W; c++)
        for (int k = 0; k < C; k++) {
          float s = 0;
          for (int u = 0; u < 4; u++) {
            if (ty[r].w[u] == 0.f) continue;
            float l = 0;
            for (int v = 0; v < 4; v++) l += tx[c].w[v] * in[((size_t)(y + ty[r].i[u]) * w0 + x + tx[c].i[v]) * C + k];
            s += ty[r].w[u] * l;
          }
          out[((size_t)r * W + c) * C + k] = s;
        }
  });
  return out;
}

}  // namespace korat
