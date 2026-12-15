// GGUF linears at the layer level (models/layers.h): gguf_layers_test [seed]
// Writes small GGUF files of random weights (one ggml type for all parts, mixed types, a stack with an F16 part) and
// runs every GGUF path of a linear against the same weights dequantised into a 16-bit linear (set_gguf_dequant: the
// fallback of stacks the fused kernels can't run), with the same bf16 activations:
//   stacked q|k|v|rest with bias -> ResidGateF32 + post; gate / up pairs (two tensors, one fused tensor, MOSS-Image's
//   [hidden; gate]) -> GLU silu / situ; a row gather; the QKV epilogue (norm, RoPE both pairings, V transpose, rest
//   columns); runtime LoRA tails (GemmExtra) on all of them.
// M = 600 rows runs the throughput path (dequant16 + the dense GEMM: same weights and kernel as the reference, so
// equal), M = 300 the fused GEMM (bf16-rounded weights, as the dense GEMM: only accumulation order differs), M = 6
// the GEMV (exact ggml weights: differs from the bf16-rounded dense weights by ~2^-9 relative).
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <sstream>
#include <string>
#include <vector>
#include "core/os.h"
#include "core/gguf.h"
#include "core/safetensors.h"
#include "runtime/datapath/copy.h"
#include "runtime/runtime.h"
#include "models/layers.h"

using namespace korat;
namespace G = korat::gguf;

namespace {

int g_fail = 0;

uint16_t rand_half(std::mt19937& r) {  // weight-like scale: 2^-10 .. 2^-4
  const int e = 5 + (int)(r() % 7);
  return (uint16_t)(((r() & 1) << 15) | (e << 10) | (r() & 0x3ff));
}
void put16(uint8_t* p, uint16_t v) { memcpy(p, &v, 2); }

// random block with sane scales (the types used here)
void fill_block(int t, uint8_t* b, std::mt19937& r) {
  const int bytes = G::info(t).bytes;
  for (int i = 0; i < bytes; i++) b[i] = (uint8_t)r();
  switch (t) {
    case G::Q4_K: case G::Q5_K: put16(b, rand_half(r)); put16(b + 2, rand_half(r)); break;
    case G::Q6_K: put16(b + 208, rand_half(r)); break;
    case G::Q3_K: put16(b + 108, rand_half(r)); break;
    case G::Q2_K: put16(b + 80, rand_half(r)); put16(b + 82, rand_half(r)); break;
    default: put16(b, rand_half(r)); break;  // Q8_0, Q4_0, Q5_0, IQ4_XS, IQ4_NL: d first
  }
}

struct TSpec {
  std::string name;
  int type;
  int N, K;
};

// a GGUF file of random tensors (F32 biases for every *.weight with a matching *.bias spec of type F32)
void write_gguf(const std::string& path, const std::vector<TSpec>& ts, std::mt19937& r) {
  FILE* f = fopen(path.c_str(), "wb");
  if (!f) FAIL("cannot write %s", path.c_str());
  auto raw = [&](const void* p, size_t n) { fwrite(p, 1, n, f); };
  auto u32 = [&](uint32_t v) { raw(&v, 4); };
  auto u64 = [&](uint64_t v) { raw(&v, 8); };
  auto str = [&](const std::string& s) { u64(s.size()); raw(s.data(), s.size()); };
  raw("GGUF", 4); u32(3); u64(ts.size()); u64(1);
  str("general.architecture"); u32(8); str("test");
  std::vector<size_t> off, sz;
  size_t o = 0;
  for (auto& t : ts) {
    str(t.name);
    const bool vec = t.K == 0;
    u32(vec ? 1 : 2);
    if (vec) u64(t.N);
    else { u64(t.K); u64(t.N); }
    u32(t.type);
    o = (o + 31) / 32 * 32;
    off.push_back(o);
    sz.push_back(vec ? (size_t)t.N * 4 : G::row_bytes(t.type, t.K) * t.N);
    u64(o);
    o += sz.back();
  }
  const int64_t pos = os::tell(f);
  static const char z[32] = {};
  raw(z, (32 - pos % 32) % 32);
  const int64_t d0 = os::tell(f);
  std::normal_distribution<float> nd(0.f, 1.f);
  for (size_t i = 0; i < ts.size(); i++) {
    std::vector<uint8_t> b(sz[i]);
    const TSpec& t = ts[i];
    if (t.K == 0) {
      for (int n = 0; n < t.N; n++) { const float v = 0.05f * nd(r); memcpy(b.data() + 4 * n, &v, 4); }
    } else if (t.type == G::F16 || t.type == G::BF16 || t.type == G::F32) {
      for (size_t e = 0; e < (size_t)t.N * t.K; e++) {
        const float v = 0.02f * nd(r);
        if (t.type == G::F32) memcpy(b.data() + 4 * e, &v, 4);
        else put16(b.data() + 2 * e, t.type == G::BF16 ? f2bf(v) : f2half(v));
      }
    } else {
      for (size_t p = 0; p < sz[i]; p += G::info(t.type).bytes) fill_block(t.type, b.data() + p, r);
    }
    os::seek(f, d0 + (int64_t)off[i]);
    raw(b.data(), b.size());
  }
  fclose(f);
}

std::vector<float> rand_vec(size_t n, std::mt19937& r, float s = 1.f, float m = 0.f) {
  std::normal_distribution<float> nd(0.f, 1.f);
  std::vector<float> v(n);
  for (auto& x : v) x = m + s * nd(r);
  return v;
}
std::vector<uint16_t> to_bf(const std::vector<float>& v) {
  std::vector<uint16_t> o(v.size());
  for (size_t i = 0; i < v.size(); i++) o[i] = f2bf(v[i]);
  return o;
}
template <class T>
std::vector<T> down(const DBuf& d, size_t n) {
  sync();
  std::vector<T> v(n);
  d2h(v.data(), d.get(), n * sizeof(T));
  return v;
}
std::vector<double> as_d(const std::vector<float>& v) { return std::vector<double>(v.begin(), v.end()); }
std::vector<double> as_d(const std::vector<uint16_t>& v) {
  std::vector<double> o(v.size());
  for (size_t i = 0; i < v.size(); i++) o[i] = bf2f(v[i]);
  return o;
}

void compare(const std::string& what, const std::vector<double>& a, const std::vector<double>& b, double tol) {
  double num = 0, den = 0, mx = 0;
  bool fin = true;
  for (size_t i = 0; i < a.size(); i++) {
    if (!std::isfinite(a[i]) || !std::isfinite(b[i])) fin = false;
    num += (a[i] - b[i]) * (a[i] - b[i]);
    den += b[i] * b[i];
    mx = std::max(mx, std::fabs(a[i] - b[i]));
  }
  const double rel = std::sqrt(num / std::max(den, 1e-300));
  const bool ok = fin && rel <= tol;
  if (!ok) g_fail++;
  printf("  %-48s relL2 %.2e  max %.2e  %s\n", what.c_str(), rel, mx, ok ? "ok" : "FAIL");
}

// random LoRA (rank 16, strength folded) on lin; B rows of gate / up pairs placed per glu_row
void add_lora(Linear& lin, int R, std::mt19937& r, int kind = -1) {
  std::vector<float> A = rand_vec((size_t)R * lin.K, r, 0.02f), Bs = rand_vec((size_t)lin.N * R, r, 0.05f);
  std::vector<float> B((size_t)lin.N * R);
  for (int row = 0; row < lin.N; row++) {
    const int dst = kind < 0 ? row : glu_row(lin, (RowPlace::Kind)kind, row);
    for (int c = 0; c < R; c++) B[(size_t)dst * R + c] = Bs[(size_t)row * R + c];
  }
  LoraPart p;
  p.r = R;
  p.a = upload(to_bf(A), false);
  p.b = upload(to_bf(B), false);
  lin.loras.push_back(std::move(p));
}

struct Pair {
  Linear g, d;  // GGUF (native unless the stack falls back) and dequantised 16-bit
};
Pair load_pair(const SafeTensors& st, const std::vector<std::string>& names, bool bias, const RowPlace& pl) {
  Pair p;
  set_gguf_dequant(0);
  p.g = load_linear_placed(st, names, WConv{}, bias, pl);
  set_gguf_dequant(1);
  p.d = load_linear_placed(st, names, WConv{}, bias, pl);
  set_gguf_dequant(0);
  Uploader::get().flush();
  sync();
  return p;
}

void run_set(const std::string& label, int tq, int tk, int tv, int tr, int tgate, int tup, int tfused, std::mt19937& r) {
  const int K = 512, H = 4, Hk = 2, F = 384, Ko = 768;
  const std::string path = "/dev/shm/gguf_layers_test.gguf";
  std::vector<TSpec> ts = {
      {"a.q.weight", tq, H * 128, K}, {"a.k.weight", tk, Hk * 128, K}, {"a.v.weight", tv, Hk * 128, K},
      {"a.r.weight", tr, 256, K},     {"a.q.bias", G::F32, H * 128, 0}, {"a.k.bias", G::F32, Hk * 128, 0},
      {"a.v.bias", G::F32, Hk * 128, 0}, {"a.r.bias", G::F32, 256, 0},
      {"m.gate.weight", tgate, F, K}, {"m.up.weight", tup, F, K}, {"m.gu.weight", tfused, 2 * F, K},
      {"o.weight", tq, K, Ko},        {"o.bias", G::F32, K, 0},     {"p.weight", tfused, 512, K},
  };
  write_gguf(path, ts, r);
  SafeTensors st(path);
  printf("%s\n", label.c_str());
  for (int M : {600, 300, 6}) {
    const double tol = M > 8 ? 4e-3 : 1.5e-2;  // bf16 outputs differ by an ulp here and there; GEMV: exact weights
    const std::string m = strf(" M=%d", M);
    const std::vector<float> xf = rand_vec((size_t)M * Ko, r);
    DBuf x = upload(to_bf(xf));
    auto act = [&](const Linear& lin, QAct& qa) {
      quant_act(qa, x.get(), lin.K, M, lin.K, kern::Pro::BF16, nullptr, 0.f, lin, WT::BF16, true);
    };
    // --- stacked q|k|v|r, bias, ResidGateF32 + post (+ LoRA tail) ---
    {
      Pair p = load_pair(st, {"a.q", "a.k", "a.v", "a.r"}, true, {});
      const int N = p.g.N;
      const std::vector<float> x0 = rand_vec((size_t)M * N, r), gate = rand_vec(N, r, 0.5f), post = rand_vec(N, r);
      DBuf dg = upload(gate), dp = upload(post);
      std::vector<double> out[2];
      for (int lora = 0; lora < 2; lora++) {
        for (int i = 0; i < 2; i++) {
          Linear& L = i ? p.d : p.g;
          if (lora && L.loras.empty()) { std::mt19937 rr(99); add_lora(L, 16, rr); }
          QAct qa;
          act(L, qa);
          DBuf o = upload(x0);
          kern::GemmOut go;
          go.out = o.get(); go.ldo = N; go.mode = kern::OutMode::ResidGateF32; go.gate = dg.as<float>(); go.post = dp.as<float>();
          DBuf ls;
          const GemmExtra ex = lora ? lora_extra(L, qa.xbp, qa.ldb, M, ls) : GemmExtra{};
          linear_rows(L, qa, 0, M, go, ex, !lora);
          out[i] = as_d(down<float>(o, (size_t)M * N));
        }
        compare(std::string("qkvr bias ResidGate+post") + (lora ? " +LoRA" : "") + m, out[0], out[1], tol);
      }
      // --- QKV epilogue (norm + RoPE + V transpose + rest), both RoPE pairings, with and without LoRA ---
      const std::vector<float> qw = rand_vec(128, r, 0.1f, 1.f), kw = rand_vec(128, r, 0.1f, 1.f);
      std::vector<float> cs((size_t)M * 128);
      for (int t = 0; t < M; t++)
        for (int i = 0; i < 64; i++) {
          const float a = t * std::pow(10000.f, -i / 64.f);
          cs[(size_t)t * 128 + 2 * i] = std::cos(a);
          cs[(size_t)t * 128 + 2 * i + 1] = std::sin(a);
        }
      DBuf dqw = upload(qw), dkw = upload(kw), dcs = upload(cs);
      const int Mp = (M + 63) / 64 * 64;
      for (int lora = 0; lora < 2; lora++)
        for (int il = 0; il < 2; il++) {
          std::vector<double> res[2][4];
          for (int i = 0; i < 2; i++) {
            Linear& L = i ? p.d : p.g;
            QAct qa;
            act(L, qa);
            DBuf q((size_t)M * H * 128 * 2), k((size_t)M * Hk * 128 * 2), vt((size_t)Hk * 128 * Mp * 2), rest((size_t)M * 256 * 2);
            HIP_CHECK(hipMemsetAsync(vt.get(), 0, vt.size(), st_main()));
            kern::QKVEpi e;
            e.H = H; e.Hk = Hk; e.qw = dqw.as<float>(); e.kw = dkw.as<float>(); e.eps = 1e-6f; e.cs = dcs.as<float>();
            e.rope_il = il;
            e.q = q.as<bf16_t>(); e.ldq = H * 128; e.k = k.as<bf16_t>(); e.ldk = Hk * 128;
            e.vt = vt.as<bf16_t>(); e.vt_hs = int64_t(128) * Mp; e.vt_ds = Mp;
            e.rest = rest.as<bf16_t>(); e.ld_rest = 256;
            DBuf ls;
            const GemmExtra ex = lora ? lora_extra(L, qa.xbp, qa.ldb, M, ls) : GemmExtra{};
            if (lora) linear_qkv(L, qa, e, ex);
            else {  // no LoRA: the rows entry point with an empty tail (the LoRA branch must not be active)
              auto saved = std::move(L.loras);
              L.loras.clear();
              linear_qkv_rows(L, qa, 0, M, e, {});
              L.loras = std::move(saved);
            }
            res[i][0] = as_d(down<uint16_t>(q, (size_t)M * H * 128));
            res[i][1] = as_d(down<uint16_t>(k, (size_t)M * Hk * 128));
            res[i][2] = as_d(down<uint16_t>(vt, (size_t)Hk * 128 * Mp));
            res[i][3] = as_d(down<uint16_t>(rest, (size_t)M * 256));
          }
          const char* nm[4] = {"q", "k", "vt", "rest"};
          for (int j = 0; j < 4; j++)
            compare(strf("qkv epilogue rope_il=%d %s%s", il, nm[j], lora ? " +LoRA" : "") + m, res[0][j], res[1][j], tol);
        }
    }
    // --- gate / up pairs -> GLU (+ LoRA) ---
    struct GluCase {
      const char* what;
      std::vector<std::string> names;
      RowPlace::Kind kind;
      kern::Glu glu;
    };
    for (const GluCase& c : {GluCase{"glu two tensors silu", {"m.gate", "m.up"}, RowPlace::Swiglu, kern::Glu::Silu},
                             GluCase{"glu fused tensor silu", {"m.gu"}, RowPlace::Swiglu, kern::Glu::Silu},
                             GluCase{"glu [hidden; gate] situ", {"m.gu"}, RowPlace::SwigluUpFirst, kern::Glu::Situ}}) {
      RowPlace pl;
      pl.kind = c.kind;
      Pair p = load_pair(st, c.names, false, pl);
      for (int lora = 0; lora < 2; lora++) {
        std::vector<double> out[2];
        for (int i = 0; i < 2; i++) {
          Linear& L = i ? p.d : p.g;
          if (lora && L.loras.empty()) { std::mt19937 rr(77); add_lora(L, 16, rr, (int)c.kind); }
          QAct qa;
          act(L, qa);
          DBuf h((size_t)M * F * 2);
          DBuf ls;
          const GemmExtra ex = lora ? lora_extra(L, qa.xbp, qa.ldb, M, ls) : GemmExtra{};
          linear_glu_rows(L, qa, 0, M, h.get(), F, false, c.glu, ex);
          out[i] = as_d(down<uint16_t>(h, (size_t)M * F));
        }
        compare(std::string(c.what) + (lora ? " +LoRA" : "") + m, out[0], out[1], tol);
      }
    }
    // --- row gather (128-row chunks reversed, rows inside each chunk rotated) -> StoreF32; AddBF16 ---
    {
      std::vector<int> idx(512);
      for (int i = 0; i < 512; i++) idx[i] = (3 - i / 128) * 128 + (i % 128 + 5) % 128;
      Pair p = load_pair(st, {"p"}, false, place_gather(idx));
      std::vector<double> out[2];
      for (int i = 0; i < 2; i++) {
        Linear& L = i ? p.d : p.g;
        QAct qa;
        act(L, qa);
        DBuf o((size_t)M * 512 * 4);
        kern::GemmOut go;
        go.out = o.get(); go.ldo = 512; go.mode = kern::OutMode::StoreF32; go.act = kern::Act::GeluTanh;
        linear(L, qa, go);
        out[i] = as_d(down<float>(o, (size_t)M * 512));
      }
      compare("row gather StoreF32 gelu" + m, out[0], out[1], tol);
    }
    // --- K = 768 projection with bias into a bf16 residual (AddBF16) ---
    {
      Pair p = load_pair(st, {"o"}, true, {});
      const std::vector<float> x0 = rand_vec((size_t)M * K, r);
      std::vector<double> out[2];
      for (int i = 0; i < 2; i++) {
        Linear& L = i ? p.d : p.g;
        QAct qa;
        act(L, qa);
        DBuf o = upload(to_bf(x0));
        kern::GemmOut go;
        go.out = o.get(); go.ldo = K; go.mode = kern::OutMode::AddBF16;
        linear(L, qa, go);
        out[i] = as_d(down<uint16_t>(o, (size_t)M * K));
      }
      compare("out proj bias AddBF16" + m, out[0], out[1], tol);
    }
  }
}

// real <gguf> <M> <spec>...: linears of a real file with random bf16 rows, fused GEMM vs the dense path
// (set_gguf_dense 1 / 2); prints whether the outputs are bit-identical. spec: a prefix (plain epilogues),
// qkv:<p>[,<p>...] (QKV epilogue, 128-wide heads, H = Hk = N / 384), glu:<p>[,<p>] / gluup:<p> (silu pair /
// MOSS-Image [hidden; gate] situ)
size_t ndiff(const std::vector<double>& a, const std::vector<double>& b) {
  size_t d = 0;
  for (size_t k = 0; k < a.size() && k < b.size(); k++) d += a[k] != b[k];
  return d;
}
std::vector<std::string> split_names(const std::string& s) {
  std::vector<std::string> v;
  std::stringstream ss(s);
  std::string t;
  while (std::getline(ss, t, ',')) v.push_back(t);
  return v;
}
void run_real(const std::string& path, int M, const std::vector<std::string>& specs, std::mt19937& r) {
  SafeTensors st(path);
  for (auto& spec : specs) {
    const size_t c = spec.find(':');
    const std::string kind = c == std::string::npos ? "" : spec.substr(0, c);
    const std::vector<std::string> names = split_names(c == std::string::npos ? spec : spec.substr(c + 1));
    RowPlace pl;
    if (kind == "glu") pl.kind = RowPlace::Swiglu;
    if (kind == "gluup") pl.kind = RowPlace::SwigluUpFirst;
    Linear L = load_linear_placed(st, names, WConv{}, true, pl);
    Uploader::get().flush();
    sync();
    const int N = L.N, K = L.K;
    printf("%s: N %d K %d %s, %zu part(s)\n", spec.c_str(), N, K, L.bias ? "bias" : "", L.gg.size());
    const std::vector<float> xf = rand_vec((size_t)M * K, r), x0 = rand_vec((size_t)M * N, r);
    const std::vector<float> g = rand_vec(N, r, 0.5f), pv = rand_vec(N, r);
    DBuf x = upload(to_bf(xf)), dg = upload(g), dp = upload(pv);
    auto act = [&](QAct& qa) { quant_act(qa, x.get(), K, M, K, kern::Pro::BF16, nullptr, 0.f, L, WT::BF16, true); };
    if (kind == "qkv") {
      const int H = N / 384;
      const std::vector<float> qw = rand_vec(128, r, 0.1f, 1.f), kw = rand_vec(128, r, 0.1f, 1.f);
      std::vector<float> cs((size_t)M * 128);
      for (int t = 0; t < M; t++)
        for (int i = 0; i < 64; i++) {
          const float a = t * std::pow(10000.f, -i / 64.f);
          cs[(size_t)t * 128 + 2 * i] = std::cos(a);
          cs[(size_t)t * 128 + 2 * i + 1] = std::sin(a);
        }
      DBuf dqw = upload(qw), dkw = upload(kw), dcs = upload(cs);
      const int Mp = (M + 63) / 64 * 64;
      for (int il = 0; il < 4; il++) {  // il & 1: RoPE pairing, il & 2: with a rank-16 LoRA tail
        if (il == 2) {
          std::mt19937 rr(11);
          add_lora(L, 16, rr);
          sync();
        }
        std::vector<double> res[2][3];
        for (int i = 0; i < 2; i++) {
          set_gguf_dense(i ? 2 : 1);
          QAct qa;
          act(qa);
          DBuf ls;
          const GemmExtra ex = il & 2 ? lora_extra(L, qa.xbp, qa.ldb, M, ls) : GemmExtra{};
          DBuf q((size_t)M * H * 128 * 2), k((size_t)M * H * 128 * 2), vt((size_t)H * 128 * Mp * 2);
          HIP_CHECK(hipMemsetAsync(vt.get(), 0, vt.size(), st_main()));
          kern::QKVEpi e;
          e.H = H; e.Hk = H; e.qw = dqw.as<float>(); e.kw = dkw.as<float>(); e.eps = 1e-6f; e.cs = dcs.as<float>();
          e.rope_il = il & 1;
          e.q = q.as<bf16_t>(); e.ldq = H * 128; e.k = k.as<bf16_t>(); e.ldk = H * 128;
          e.vt = vt.as<bf16_t>(); e.vt_hs = int64_t(128) * Mp; e.vt_ds = Mp;
          linear_qkv_rows(L, qa, 0, M, e, ex);
          sync();
          res[i][0] = as_d(down<uint16_t>(q, (size_t)M * H * 128));
          res[i][1] = as_d(down<uint16_t>(k, (size_t)M * H * 128));
          res[i][2] = as_d(down<uint16_t>(vt, (size_t)H * 128 * Mp));
        }
        set_gguf_dense(-1);
        const char* nm[3] = {"q", "k", "vt"};
        for (int j = 0; j < 3; j++)
          compare(strf("  qkv rope_il=%d%s %-4s fused vs dense (%zu differ)", il & 1, il & 2 ? " +LoRA" : "", nm[j],
                       ndiff(res[0][j], res[1][j])),
                  res[0][j], res[1][j], 1e9);
      }
      continue;
    }
    if (kind == "glu" || kind == "gluup") {
      const int F = N / 2;
      std::vector<double> out[2];
      for (int i = 0; i < 2; i++) {
        set_gguf_dense(i ? 2 : 1);
        QAct qa;
        act(qa);
        DBuf h((size_t)M * F * 2);
        linear_glu_rows(L, qa, 0, M, h.get(), F, false, kind == "glu" ? kern::Glu::Silu : kern::Glu::Situ, {});
        sync();
        out[i] = as_d(down<uint16_t>(h, (size_t)M * F));
      }
      set_gguf_dense(-1);
      compare(strf("  glu fused vs dense (%zu differ)", ndiff(out[0], out[1])), out[0], out[1], 1e9);
      continue;
    }
    {  // fp32 sums with a runtime LoRA tail (rank 16 and 40), and QKV with it
      for (int R : {16, 40}) {
        Linear LL = load_linear_placed(st, names, WConv{}, true, pl);
        Uploader::get().flush();
        std::mt19937 rr(7);
        add_lora(LL, R, rr);
        sync();
        std::vector<double> out[2];
        for (int i = 0; i < 2; i++) {
          set_gguf_dense(i ? 2 : 1);
          QAct qa;
          quant_act(qa, x.get(), K, M, K, kern::Pro::BF16, nullptr, 0.f, LL, WT::BF16, true);
          DBuf ls;
          const GemmExtra ex = lora_extra(LL, qa.xbp, qa.ldb, M, ls);
          DBuf o((size_t)M * N * 4);
          kern::GemmOut go;
          go.out = o.get(); go.ldo = N; go.mode = kern::OutMode::StoreF32;
          linear_rows(LL, qa, 0, M, go, ex, true);
          sync();
          out[i] = as_d(down<float>(o, (size_t)M * N));
        }
        set_gguf_dense(-1);
        compare(strf("  StoreF32 +LoRA r%-2d fused vs dense (%zu differ)", R, ndiff(out[0], out[1])), out[0], out[1], 1e9);
      }
    }
    struct Case { const char* what; kern::OutMode mode; kern::Act act; bool post; int r0, n; };
    for (const Case& c : {Case{"StoreF32", kern::OutMode::StoreF32, kern::Act::None, false, 0, M},
                          Case{"StoreF32 gelu", kern::OutMode::StoreF32, kern::Act::GeluTanh, false, 0, M},
                          Case{"StoreBF16", kern::OutMode::StoreBF16, kern::Act::None, false, 0, M},
                          Case{"StoreBF16 gelu-erf", kern::OutMode::StoreBF16, kern::Act::GeluErf, false, 0, M},
                          Case{"AddBF16", kern::OutMode::AddBF16, kern::Act::None, false, 0, M},
                          Case{"ResidGateF32", kern::OutMode::ResidGateF32, kern::Act::None, false, 0, M},
                          Case{"ResidGateF32 + post", kern::OutMode::ResidGateF32, kern::Act::None, true, 0, M},
                          Case{"ResidGateF32 rows [M/2, M)", kern::OutMode::ResidGateF32, kern::Act::None, false, M / 2, M - M / 2}}) {
      const bool f32 = c.mode == kern::OutMode::StoreF32 || c.mode == kern::OutMode::ResidGateF32;
      std::vector<double> out[2];
      for (int i = 0; i < 2; i++) {
        set_gguf_dense(i ? 2 : 1);
        QAct qa;
        act(qa);
        DBuf o = f32 ? upload(x0) : upload(to_bf(x0));
        kern::GemmOut go;
        go.out = (uint8_t*)o.get() + (size_t)c.r0 * N * (f32 ? 4 : 2);
        go.ldo = N; go.mode = c.mode; go.act = c.act;
        if (c.mode == kern::OutMode::ResidGateF32) go.gate = dg.as<float>();
        if (c.post) go.post = dp.as<float>();
        linear_rows(L, qa, c.r0, c.n, go, {}, true);
        sync();
        out[i] = f32 ? as_d(down<float>(o, (size_t)M * N)) : as_d(down<uint16_t>(o, (size_t)M * N));
      }
      set_gguf_dense(-1);
      compare(strf("  %-28s fused vs dense (%zu values differ)", c.what, ndiff(out[0], out[1])), out[0], out[1], 1e9);
    }
  }
}

}  // namespace

int main(int argc, char** argv) {
  korat::os::init();
  try {
    device_init();
    if (argc > 3 && std::string(argv[1]) == "real") {
      std::mt19937 r(5);
      std::vector<std::string> pre(argv + 4, argv + argc);
      run_real(argv[2], atoi(argv[3]), pre, r);
      return 0;
    }
    std::mt19937 r(argc > 1 ? (unsigned)atoi(argv[1]) : 1);
    run_set("one type (Q4_K)", G::Q4_K, G::Q4_K, G::Q4_K, G::Q4_K, G::Q4_K, G::Q4_K, G::Q4_K, r);
    run_set("mixed types (Q4_K / Q6_K / IQ4_XS / Q8_0)", G::Q4_K, G::Q6_K, G::IQ4_XS, G::Q8_0, G::Q5_K, G::IQ4_XS, G::Q3_K, r);
    run_set("with F16 parts (fallback on both sides)", G::Q4_K, G::F16, G::Q8_0, G::Q4_K, G::F16, G::Q4_K, G::Q2_K, r);
    printf("%s (%d failures)\n", g_fail ? "FAILED" : "all ok", g_fail);
    return g_fail ? 1 : 0;
  } catch (const std::exception& e) {
    fprintf(stderr, "error: %s\n", e.what());
    return 1;
  }
}
