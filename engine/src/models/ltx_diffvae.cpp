#include "models/ltx_diffvae.h"
#include "runtime/ops.h"
#include "runtime/sched/kplan.h"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <fstream>
#include <numeric>

namespace korat {


static void dump(const char* name, const DBuf& b, int64_t n) {
  const char* d = getenv("KORAT_DUMP_DIR");
  if (!d) return;
  const auto v = download<uint16_t>(b.get(), (size_t)n);
  std::vector<float> f(v.size());
  for (size_t i = 0; i < v.size(); i++) f[i] = bf2f(v[i]);
  std::ofstream(strf("%s/%s.f32", d, name), std::ios::binary).write((const char*)f.data(), f.size() * 4);
}

static constexpr int kChunk = 65536;  // rows of a linear's launch: what lies between two of them stays small

// ---------------- names ----------------
static std::string find_prefix(const SafeTensors& st, bool& orig) {
  for (const char* p : {"", "vae."})
    if (st.has(std::string(p) + "decoder.det_stages.0.0.norm1.weight") && st.has(std::string(p) + "decoder.diff_blocks.0.norm1.weight")) {
      orig = st.has(std::string(p) + "decoder.det_stages.0.0.attn.qkv.weight") || st.has(std::string(p) + "decoder.det_stages.0.0.attn.q_norm.weight");
      return p;
    }
  return "?";
}
bool LtxDiffVAE::is_diffusion_decoder(const SafeTensors& st) {
  bool o;
  return find_prefix(st, o) != "?";
}
std::string LtxDiffVAE::nm(const std::string& d) const {
  std::string n = d + ".";
  if (orig_)
    for (auto& [a, b] : {std::pair<const char*, const char*>{"t_embedder.timestep_embedder.linear_1.", "t_embedder.mlp.0."}, {"t_embedder.timestep_embedder.linear_2.", "t_embedder.mlp.2."},
                         {".attn.to_out.0.", ".attn.proj."}, {".attn.norm_q.", ".attn.q_norm."}, {".attn.norm_k.", ".attn.k_norm."}})
      if (const size_t i = n.find(a); i != std::string::npos) n = n.substr(0, i) + b + n.substr(i + strlen(a));
  n.pop_back();
  return pre_ + "decoder." + n;
}

// ---------------- load ----------------
// a linear of the file (gate: a value a row folded into it, or ""), its output rows in the order `perm`
Linear LtxDiffVAE::load_l(const SafeTensors& st, const std::string& name, const std::string& gate, const std::vector<int>* perm) {
  const TInfo& t = st.info(nm(name + ".weight"));
  Conv c;
  c.cout = (int)t.shape[0];
  c.cin = (int)t.shape[1];
  c.cout_p = pad32(c.cout);
  c.cin_p = c.cin < 64 ? 128 : pad32(c.cin);  // (the noise's 48 values a patch: K in the asm GEMM's steps of 256 bytes)
  const std::vector<float> w = st.to_f32(nm(name + ".weight"));
  std::vector<float> g(c.cout, 1.f);
  if (!gate.empty() && st.has(nm(gate))) g = st.to_f32(nm(gate));
  if ((int)g.size() != c.cout || (perm && (int)perm->size() != c.cout)) FAIL("%s: unexpected gate of %s", path_.c_str(), name.c_str());
  auto src = [&](int o) { return perm ? (*perm)[o] : o; };
  conv_weights(c, true, [&](int o, uint16_t* d) {
    const int r = src(o);
    for (int i = 0; i < c.cin; i++) d[i] = f2bf(w[(size_t)r * c.cin + i] * g[r]);
  });
  if (st.has(nm(name + ".bias"))) {
    const std::vector<float> b = st.to_f32(nm(name + ".bias"));
    std::vector<float> v(c.cout_p, 0.f);
    for (int o = 0; o < c.cout; o++) v[o] = b[src(o)] * g[src(o)];
    c.b = upload(v, false);
  }
  Linear l = conv_linear(std::move(c));
  l.use = sched::WeightUse::Dit;
  bytes_ += l.bytes();
  return l;
}

// rows [N][K] of a bf16 matrix, given in fp32, as fragments
static DBuf frag_rows(const std::vector<float>& w, int N, int K) {
  std::vector<uint16_t> o((size_t)kern::lay_bytes(kern::Layout::Frag, N, K * 2) / 2, 0);
  for (int n = 0; n < N; n++)
    for (int k = 0; k < K; k++) o[(size_t)(kern::lay_row(kern::Layout::Frag, n, K * 2) + kern::lay_col(kern::Layout::Frag, k / 8)) / 2 + k % 8] = f2bf(w[(size_t)n * K + k]);
  return upload(o, false);
}

LtxDiffVAE::Block LtxDiffVAE::load_block(const SafeTensors& st, const std::string& p, bool pixel) {
  Block b;
  std::vector<float> n1 = st.to_f32(nm(p + "norm1.weight")), n2 = st.to_f32(nm(p + "norm2.weight"));
  const int C = (int)n1.size();
  const bool fused = pixel && C == 256;
  {  // q | k | v
    Conv c;
    c.cin = c.cin_p = C;
    c.cout = c.cout_p = 3 * C;
    std::vector<float> w, bias;
    if (st.has(nm(p + "attn.qkv.weight"))) {
      w = st.to_f32(nm(p + "attn.qkv.weight"));
      bias = st.to_f32(nm(p + "attn.qkv.bias"));
    } else {
      for (const char* n : {"q", "k", "v"}) {
        const std::vector<float> a = st.to_f32(nm(p + "attn.to_" + n + ".weight")), d = st.to_f32(nm(p + "attn.to_" + n + ".bias"));
        w.insert(w.end(), a.begin(), a.end());
        bias.insert(bias.end(), d.begin(), d.end());
      }
    }
    if (w.size() != (size_t)3 * C * C || bias.size() != (size_t)3 * C) FAIL("%s: unexpected attention of %s", path_.c_str(), p.c_str());
    if (fused) {
      b.wq = frag_rows(w, 3 * C, C);
      b.bq = upload(bias, false);
    } else {
      conv_weights(c, true, [&](int o, uint16_t* d) { for (int i = 0; i < C; i++) d[i] = f2bf(w[(size_t)o * C + i]); });
      c.b = upload(bias, false);
      b.qkv = conv_linear(std::move(c));
      b.qkv.use = sched::WeightUse::Dit;
      bytes_ += b.qkv.bytes();
    }
  }
  if (fused) {
    auto gated = [&](const std::string& n, const std::string& g, DBuf& w, DBuf* bias, int K) {
      std::vector<float> v = st.to_f32(nm(p + n + ".weight")), s(C, 1.f);
      if (st.has(nm(p + g))) s = st.to_f32(nm(p + g));
      if (v.size() != (size_t)C * K || (int)s.size() != C) FAIL("%s: unexpected size of %s", path_.c_str(), (p + n).c_str());
      for (int o = 0; o < C; o++)
        for (int k = 0; k < K; k++) v[(size_t)o * K + k] *= s[o];
      w = frag_rows(v, C, K);
      if (bias) {
        std::vector<float> d = st.to_f32(nm(p + n + ".bias"));
        for (int o = 0; o < C; o++) d[o] *= s[o];
        *bias = upload(d, false);
      }
    };
    gated("attn.to_out.0", "gate_msa", b.wo, &b.bo, C);
    gated("mlp.w_down", "gate_mlp", b.wd, nullptr, 4 * C);
    gated("context_proj", "gate_ctx", b.wc, &b.bc, C);
    const std::vector<float> g = st.to_f32(nm(p + "mlp.w_gate.weight")), u = st.to_f32(nm(p + "mlp.w_up.weight"));
    if (g.size() != (size_t)4 * C * C || u.size() != g.size()) FAIL("%s: unexpected feed-forward of a pixel block", path_.c_str());
    std::vector<float> v(2 * g.size());
    for (int o = 0; o < 8 * C; o++) std::copy_n((o / 16 % 2 ? u : g).data() + (size_t)(o / 32 * 16 + o % 16) * C, C, v.data() + (size_t)o * C);
    b.wu = frag_rows(v, 8 * C, C);
    for (const DBuf* d : {&b.wq, &b.wo, &b.wu, &b.wd, &b.wc}) bytes_ += d->size();
  } else {
    b.out = load_l(st, p + "attn.to_out.0", p + "gate_msa");
    {  // [16 gate | 16 up]
      const std::vector<float> g = st.to_f32(nm(p + "mlp.w_gate.weight")), u = st.to_f32(nm(p + "mlp.w_up.weight"));
      const int F = (int)(g.size() / C);
      Conv c;
      c.cin = c.cin_p = C;
      c.cout = c.cout_p = 2 * F;
      if (F % 32) FAIL("%s: a feed-forward of %d", path_.c_str(), F);
      conv_weights(c, true, [&](int o, uint16_t* d) {
        const float* s = (o / 16 % 2 ? u : g).data() + (size_t)(o / 32 * 16 + o % 16) * C;
        for (int i = 0; i < C; i++) d[i] = f2bf(s[i]);
      });
      b.up = conv_linear(std::move(c));
      b.up.use = sched::WeightUse::Dit;
      bytes_ += b.up.bytes();
    }
    b.down = load_l(st, p + "mlp.w_down", p + "gate_mlp");
  }
  std::vector<float> qw = st.to_f32(nm(p + "attn.norm_q.weight")), kw = st.to_f32(nm(p + "attn.norm_k.weight"));
  if (qw.size() != 64 || kw.size() != 64) FAIL("%s: heads of %zu", path_.c_str(), qw.size());
  auto top = [](const std::vector<float>& v) { float m = 0.f; for (float x : v) m = std::max(m, fabsf(x)); return m; };
  if (!kern::na3d_range_ok(top(qw), top(kw))) FAIL("%s: gains of q and k up to %.3g and %.3g: beyond what the attention's sums hold", path_.c_str(), top(qw), top(kw));
  for (float& x : qw) x *= 0.125f * 1.4426950408889634f;
  b.qw = upload(qw, false);
  b.kw = upload(kw, false);
  if (pixel) {
    if (!fused) b.ctx = load_l(st, p + "context_proj", p + "gate_ctx");
    b.table = st.to_f32(nm(p + "scale_shift_table"));
    b.n1h = std::move(n1);
    b.n2h = std::move(n2);
  } else {
    b.n1 = upload(n1, false);
    b.n2 = upload(n2, false);
  }
  return b;
}

void LtxDiffVAE::load(const std::string& path) {
  if (loaded_ && path == path_) return;
  unload();
  Timer tm;
  SafeTensors st(path);
  path_ = path;
  pre_ = find_prefix(st, orig_);
  if (pre_ == "?") FAIL("%s is not the diffusion decoder of LTX-2.5", path.c_str());
  const bool d = st.has(pre_ + "latents_mean");
  mean_ = st.to_f32(pre_ + (d ? "latents_mean" : "per_channel_statistics.mean-of-means"));
  std_ = st.to_f32(pre_ + (d ? "latents_std" : "per_channel_statistics.std-of-means"));
  if (mean_.size() != ZC || std_.size() != ZC) FAIL("%s: unexpected latent statistics", path.c_str());
  tag_ = st.has(nm("type_emb")) ? st.to_f32(nm("type_emb")) : std::vector<float>();  // (a file of before the keyframes, or diffusers': none)
  if (!tag_.empty() && tag_.size() != ZC) FAIL("%s: unexpected type_emb", path.c_str());
  in_ = load_l(st, "conv_in", "");
  static constexpr int kWin[4][3] = {{3, 7, 7}, {3, 7, 7}, {3, 5, 5}, {3, 5, 5}}, kUp[4][2] = {{1, 2}, {2, 1}, {2, 2}, {2, 2}};
  int C = in_.N;
  for (int s = 0; s < 4; s++) {
    Stage g;
    g.C = C;
    std::copy_n(kWin[s], 3, g.win);
    g.st = kUp[s][0];
    g.ss = kUp[s][1];
    for (int j = 0; st.has(nm(strf("det_stages.%d.%d.norm1.weight", s, j))); j++) g.b.push_back(load_block(st, strf("det_stages.%d.%d.", s, j), false));
    if (g.b.empty()) FAIL("%s: stage %d is missing", path.c_str(), s);
    // channel ((c st + t) ss + y) ss + x -> place (t, y, x) of the row, then c
    const int N = (int)st.info(nm(strf("upsamples.%d.proj.weight", s))).shape[0], P = g.st * g.ss * g.ss, co = N / P;
    std::vector<int> perm;
    for (int p = 0; p < P; p++)
      for (int c = 0; c < co; c++) perm.push_back(c * P + p);
    g.up = load_l(st, strf("upsamples.%d.proj", s), "", &perm);
    C = co;
    stages_.push_back(std::move(g));
  }
  xt_ = load_l(st, "conv_in_x_t", "");
  end_ = load_l(st, "conv_out", "");
  for (int j = 0; st.has(nm(strf("diff_blocks.%d.norm1.weight", j))); j++) pix_.push_back(load_block(st, strf("diff_blocks.%d.", j), true));
  endn_ = st.to_f32(nm("norm_out.weight"));
  if (pix_.empty() || (int)endn_.size() != C || xt_.N != C || end_.N != 64) FAIL("%s: unexpected pixel blocks", path.c_str());
  {  // the time's part of the scales and shifts: one step, at 1
    const WConv keep{WT::BF16};
    const Linear a = load_linear(st, nm("t_embedder.timestep_embedder.linear_1"), keep), b = load_linear(st, nm("t_embedder.timestep_embedder.linear_2"), keep),
                 m = load_linear(st, nm("shared_adaln.proj"), keep);
    std::vector<float> s(a.K);
    for (int i = 0; i < a.K / 2; i++) {
      const float w = expf(-logf(10000.f) * (float)i / (float)(a.K / 2)) * 1000.f;
      s[i] = cosf(w);
      s[a.K / 2 + i] = sinf(w);
    }
    tmod_ = linear_vec(m, linear_vec(b, linear_vec(a, s, false), true), true);
    if (tmod_.size() != (size_t)7 * C) FAIL("%s: unexpected modulation", path.c_str());
  }
  for (Block& b : pix_) {  // norm (1 + scale) + shift, the gain folded in: [scale | shift] of the attention, of the feed-forward
    if (b.table.size() != (size_t)7 * C) FAIL("%s: unexpected modulation of a pixel block", path.c_str());
    auto at = [&](int r, int i) { return tmod_[r * C + i] + b.table[r * C + i]; };
    std::vector<float> v(2 * C), u(2 * C);
    for (int i = 0; i < C; i++) {
      v[i] = b.n1h[i] * (1.f + at(0, i));
      v[C + i] = at(1, i);
      u[i] = b.n2h[i] * (1.f + at(3, i));
      u[C + i] = at(4, i);
    }
    b.n1 = upload(v, false);
    b.n2 = upload(u, false);
  }
  sync();
  loaded_ = true;
  LOGI("LTX diffusion decoder loaded from %s: %zu pixel blocks of %d, %.2f GiB, %.0f ms", path.c_str(), pix_.size(), C, bytes_ / 1073741824.0, tm.ms());
}

void LtxDiffVAE::unload() {
  sync();
  stages_.clear();
  pix_.clear();
  for (Linear* l : {&in_, &xt_, &end_}) *l = Linear();
  loaded_ = false;
  bytes_ = 0;
  path_.clear();
}

// ---------------- blocks ----------------
LtxDiffVAE::Rope LtxDiffVAE::rope(const Vol& v, const std::vector<float>& times) const {
  Rope r;
  const int n[3] = {v.frames(), v.H, v.W}, dim[3] = {16, 24, 24};
  for (int a = 0; a < 3; a++) {
    std::vector<float> t;
    for (int p = 0; p < n[a]; p++)
      for (int i = 0; i < dim[a]; i += 2) {
        const float at = a || p < v.T ? (float)p : p >= v.first() && p < v.first() + v.P ? times[p - v.first()] : 0.f;
        const float g = at * (float)(1.0 / pow(10000.0, (double)i / dim[a]));
        t.push_back(cosf(g));
        t.push_back(sinf(g));
      }
    r.t[a] = upload(t, false);
  }
  if (!v.P) return r;

  auto near = [](float q, int n, auto&& at) {
    int a = 0;
    for (int i = 1; i < n; i++)
      if (fabsf(at(i) - q) < fabsf(at(a) - q)) a = i;
    int b = -1;
    for (int i = 0; i < n; i++)
      if (i != a && (b < 0 || fabsf(at(i) - q) < fabsf(at(b) - q))) b = i;
    return b < 0 ? a : std::min(a, b);
  };
  r.layers = v.frames() / 2;
  auto layer = [&](int frame) {  // of the frames `frame` and the next one
    if (frame % 2 == 0) return frame / 2;
    const auto it = std::find(r.twice.begin(), r.twice.end(), frame);
    if (it != r.twice.end()) return v.frames() / 2 + (int)(it - r.twice.begin());
    r.twice.push_back(frame);
    return r.layers++;
  };
  std::vector<uint32_t> more, own;
  for (int t = 0; t < v.T; t++) more.push_back(kern::na_more(layer(v.first() + near((float)t, v.P, [&](int i) { return times[i]; })), true, v.P > 1));
  for (int p = 0; p < v.P; p++) {
    own.push_back(kern::na_more((v.first() + p) / 2, p % 2 == 0, p % 2));
    own.push_back(kern::na_more(layer(near(times[p], v.T, [](int i) { return (float)i; })), true, true));
  }
  more.push_back(0), own.push_back(0);
  r.more = upload(more), r.own = upload(own);
  return r;
}


std::vector<float> LtxDiffVAE::times(const Keys& k, int stride, float origin) {
  auto at = [&](int f) { return f ? ((float)f + (float)(stride - 1) / 2.f) / (float)stride : 0.f; };
  std::vector<float> t;
  for (int f : k.at) t.push_back(at(f) - at(k.start) - origin);
  return t;
}
std::vector<int> LtxDiffVAE::keys_near(const std::vector<int>& at, int lo, int hi) {
  std::vector<int> o;
  for (int i = 0; i < (int)at.size(); i++)
    if ((at[i] >= lo || i + 1 == (int)at.size() || at[i + 1] >= lo) && (at[i] <= hi || !i || at[i - 1] <= hi)) o.push_back(i);
  return o;
}

// x += attention(norm1 x), x += mlp(norm2 x); ctx: first x += of it (pixel blocks)
// the plan table's knobs (sched/kplan.h), lines `k_na_tail M<rows> nw=`, `k_na_head M<rows> nw=`, `k_na_attn M<rows> H<heads> S<box along h> wg=<bricks along h>x<along w>`
static int na_nw(const char* k, int64_t rows) {
  const sched::KKnobs* p = sched::kplan_empty() ? nullptr : sched::kplan(k, (int)rows);
  return p ? p->nw : 0;
}
static void attend(kern::NaAttn& a, const kern::NaJoint* j = nullptr) {
  // (the free kernels' time, 9070 XT, 2026-12-27, 16 x 34 x 60 places, 16 heads: boxes of 11 x 11 x 11 0.952, of 3 x 7 x 7 1.023 alone and 0.980 with planes beside them)
  a.free = sched::free_rounding(sched::Free::Attn) && (j || a.g.win[1] > 7);
  if (!sched::kplan_empty())
    if (const sched::KKnobs* p = sched::kplan(strf("k_na_attn H%d S%d", a.g.heads, a.g.win[1]), (int)a.g.rows()); p && p->shape) {
      a.gh = p->shape & 255;
      a.gw = p->shape >> 8;
    }
  if (!j) return kern::na_attn(a, st_main());
  kern::NaJoint k = *j;
  k.a = a;
  kern::na_joint(k, st_main());
}

// The attention of a volume whose q, k and v are made: f(o, r0, r1) with rows [r0, r1) of what came out, a few frames (`most` rows) at a time. planes: theirs too
template <class F>
void LtxDiffVAE::attention(const Vol& v, const int* win, const Rope& r, const kern::NaEpi& e, int64_t most, bool planes, F&& f) const {
  const int C = v.C, per = (int)std::max<int64_t>(1, most / (2 * v.plane()));
  DBuf o((size_t)std::min<int64_t>(v.rows(), per * 2 * v.plane()) * C * 2);
  for (int part = 0; part < (v.P && planes ? 2 : 1); part++) {
    kern::NaJoint j;
    j.box = !part; j.layers = r.layers; j.n_more = part ? 2 : 1; j.more = (part ? r.own : r.more).template as<uint32_t>();
    kern::NaAttn a;
    a.g = {part ? v.P : v.T, v.H, v.W, C / 64, {part ? 1 : win[0], win[1], win[2]}};
    const int64_t at = part ? v.first() * v.plane() : 0;
    a.q = e.q + at * C; a.ldq = C; a.kv = e.kv; a.ldo = C;
    const int nb = a.g.bricks(0);
    for (int b0 = 0; b0 < nb; b0 += per) {
      const int b1 = std::min(nb, b0 + per);
      const int64_t r0 = kern::na_plane(a.g, b0) * v.plane(), r1 = kern::na_plane(a.g, b1) * v.plane();
      a.o = o.as<bf16_t>() - r0 * C; a.b0 = b0; a.b1 = b1;
      attend(a, v.P ? &j : nullptr);
      f(o.as<bf16_t>(), at + r0, at + r1);
    }
  }
}
// The layers of cubes that are made twice (two planes from an odd one on): e as if frame `from` were the layer's first, d frames further back
static kern::NaEpi moved(const kern::NaEpi& e, int64_t d) {
  kern::NaEpi m = e;
  m.q -= d * e.g.H * e.g.W * e.ldq;
  m.rope[0] -= d * 16;
  return m;
}

void LtxDiffVAE::block(const Block& b, Vol& v, const int* win, const Rope& r, const bf16_t* ctx, bool pixel) const {
  const int C = v.C, heads = C / 64;
  const int64_t N = v.rows();
  bf16_t* x = v.x.as<bf16_t>();
  kern::NaEpi e;
  e.g = {v.P ? 2 * r.layers : v.T, v.H, v.W, heads, {win[0], win[1], win[2]}};
  e.qw = b.qw.as<float>(); e.kw = b.kw.as<float>(); e.ldq = C;
  for (int a = 0; a < 3; a++) e.rope[a] = r.t[a].as<float>();
  QAct qa;
  kern::GemmOut go;
  auto chunks = [&](auto&& f) { for (auto [at, n] : v.runs()) for (int64_t r0 = at; r0 < at + n; r0 += kChunk) f(r0, (int)std::min<int64_t>(kChunk, at + n - r0)); };
  auto norm = [&](DBuf& y, int64_t r0, int m, const DBuf& w, const Linear& next) {
    kern::RowNorm16 n;
    n.x = x + r0 * C; n.ldx = C; n.M = m; n.K = C; n.a = w.as<float>(); n.b = pixel ? w.as<float>() + C : nullptr;
    n.ol = act_in_layout(next, WT::BF16, WT::BF16, false);
    n.y = y.as<bf16_t>(); n.ldy = C;
    kern::row_norm16(n, st_main());
    quant_act(qa, y.get(), C, m, C, kern::Pro::BF16, nullptr, 0.f, next, WT::BF16, false, n.ol);
  };
  const int64_t two = (int64_t)2 * v.H * v.W, layers = std::max<int64_t>(1, kChunk / two) * two;  // whole layers of cubes for na_epi
  const int cm = (int)std::min<int64_t>(kChunk, N), cq = (int)std::min<int64_t>(layers, N);
  DBuf y(act_in_bytes(std::max(cm, cq), C));
  if (ctx) {
    chunks([&](int64_t r0, int m) {
      quant_act(qa, ctx + r0 * C, C, m, C, kern::Pro::BF16, nullptr, 0.f, b.ctx, WT::BF16);
      go.out = x + r0 * C; go.ldo = C; go.mode = kern::OutMode::AddBF16;
      linear(b.ctx, qa, go);
    });
  }
  {
    DBuf q((size_t)N * C * 2), kv(e.g.kv_bytes());
    if (v.T % 2 || v.H % 2 || v.W % 2) kv.zero();
    e.q = q.as<bf16_t>(); e.kv = kv.as<uint8_t>();
    {
      DBuf p((size_t)cq * 3 * C * 2);
      auto qkv = [&](int64_t r0, int m, int64_t to, const kern::NaEpi& f) {  // of rows r0 .. as the grid's rows `to` ..
        norm(y, r0, m, b.n1, b.qkv);
        go.out = p.get(); go.ldo = 3 * C; go.mode = kern::OutMode::StoreBF16;
        linear(b.qkv, qa, go);
        kern::na_epi(p.as<bf16_t>(), 3 * C, to, m, f, st_main());
      };
      for (int64_t r0 = 0; r0 < N; r0 += layers) qkv(r0, (int)std::min<int64_t>(layers, N - r0), r0, e);
      for (size_t i = 0; i < r.twice.size(); i++) {
        const int64_t to = v.frames() + 2 * (int64_t)i;
        qkv(r.twice[i] * v.plane(), (int)two, to * v.plane(), moved(e, to - r.twice[i]));
      }
    }
    // a few planes of queries at a time: their rows go through the projection onto x, whose q, k and v are all taken by now
    attention(v, win, r, e, 4 * (int64_t)kChunk, true, [&](const bf16_t* o, int64_t r0, int64_t r1) {
      for (int64_t s = r0; s < r1; s += kChunk) {
        const int m = (int)std::min<int64_t>(kChunk, r1 - s);
        quant_act(qa, o + (s - r0) * C, C, m, C, kern::Pro::BF16, nullptr, 0.f, b.out, WT::BF16);
        go.out = x + s * C; go.ldo = C; go.mode = kern::OutMode::AddBF16;
        linear(b.out, qa, go);
      }
    });
  }
  const int F = b.up.N / 2;
  const kern::Layout fh = act_in_layout(b.down, WT::BF16, WT::BF16, false, &b.up);
  DBuf h(act_in_bytes(cm, F));
  QAct qh;
  chunks([&](int64_t r0, int m) {
    norm(y, r0, m, b.n2, b.up);
    linear_glu(b.up, qa, h.get(), F, false, kern::Glu::Silu, {}, fh);
    quant_act(qh, h.get(), F, m, F, kern::Pro::BF16, nullptr, 0.f, b.down, WT::BF16, false, fh);
    go.out = x + r0 * C; go.ldo = C; go.mode = kern::OutMode::AddBF16;
    linear(b.down, qh, go);
  });
}

void LtxDiffVAE::pixels(Vol& v, const Rope& r, const bf16_t* ctx) const {
  if (!pix_[0].wq) {
    for (const Block& b : pix_) block(b, v, pwin_, r, ctx, true);
    return;
  }
  const int C = v.C, heads = C / 64;
  const int64_t N = v.rows();
  bf16_t* x = v.x.as<bf16_t>();
  auto tail = [&](const Block* b, const Block* next, const bf16_t* o, int64_t r0, int64_t m) {
    kern::NaTail t;
    t.x = x + r0 * C; t.M = (int)m; t.nw = na_nw("k_na_tail", m); t.free = sched::free_rounding(sched::Free::Gemm);
    if (b) { t.o = o; t.wo = b->wo.as<bf16_t>(); t.bo = b->bo.as<float>(); t.a = b->n2.as<float>(); t.b = t.a + C; t.wu = b->wu.as<bf16_t>(); t.wd = b->wd.as<bf16_t>(); }
    if (next) { t.c = ctx + r0 * C; t.wc = next->wc.as<bf16_t>(); t.bc = next->bc.as<float>(); }
    kern::na_tail(t, st_main());
  };
  for (auto [at, n] : v.runs())
    for (int64_t r0 = at; r0 < at + n; r0 += 1 << 24) tail(nullptr, &pix_[0], nullptr, r0, std::min<int64_t>(1 << 24, at + n - r0));  // (the first block's share of the context)
  kern::NaHead h;
  h.e.g = {v.P ? 2 * r.layers : v.T, v.H, v.W, heads, {pwin_[0], pwin_[1], pwin_[2]}};
  const kern::NaGrid& g = h.e.g;
  DBuf q((size_t)N * C * 2), kv(g.kv_bytes());
  if (v.T % 2 || v.H % 2 || v.W % 2) kv.zero();
  h.e.q = q.as<bf16_t>(); h.e.ldq = C; h.e.kv = kv.as<uint8_t>();
  for (int a = 0; a < 3; a++) h.e.rope[a] = r.t[a].as<float>();
  h.x = x; h.nt = v.frames(); h.nw = na_nw("k_na_head", N); h.free = sched::free_rounding(sched::Free::Gemm);
  for (size_t i = 0; i < pix_.size(); i++) {
    const Block& b = pix_[i];
    h.e.qw = b.qw.as<float>(); h.e.kw = b.kw.as<float>();
    h.a = b.n1.as<float>(); h.b = h.a + C; h.w = b.wq.as<bf16_t>(); h.bias = b.bq.as<float>();
    kern::na_head(h, st_main());
    for (size_t k = 0; k < r.twice.size(); k++) {
      kern::NaHead m = h;
      m.t0 = v.frames() + 2 * (int)k; m.nt = 2;
      m.e = moved(h.e, m.t0 - r.twice[k]);
      m.x -= (m.t0 - r.twice[k]) * v.plane() * C;
      kern::na_head(m, st_main());
    }
    const bool last = i + 1 == pix_.size();  // (what the planes become behind the last block nobody reads)
    attention(v, pwin_, r, h.e, 8 * (int64_t)kChunk, !last, [&](const bf16_t* o, int64_t r0, int64_t r1) { tail(&b, last ? nullptr : &pix_[i + 1], o, r0, r1 - r0); });  // (512k rows of its output at a time: 256 MB)
  }
}

LtxDiffVAE::Vol LtxDiffVAE::raise(const Stage& s, const Vol& v, bool drop) const {
  const int P = s.st * s.ss * s.ss, co = s.up.N / P;
  Vol o;
  o.T = v.T * s.st - (drop ? s.st - 1 : 0); o.H = v.H * s.ss; o.W = v.W * s.ss; o.C = co; o.P = v.P;
  o.x = volume(o);
  DBuf t((size_t)std::min<int64_t>(kChunk, v.rows()) * s.up.N * 2);
  QAct qa;
  auto up = [&](int64_t at, int T, bool less, bf16_t* y) {  // T frames from row `at` on
    const int64_t N = T * v.plane();
    for (int64_t r0 = 0; r0 < N; r0 += kChunk) {
      const int m = (int)std::min<int64_t>(kChunk, N - r0);
      quant_act(qa, v.x.as<bf16_t>() + (at + r0) * v.C, v.C, m, v.C, kern::Pro::BF16, nullptr, 0.f, s.up, WT::BF16);
      kern::GemmOut go;
      go.out = t.get(); go.ldo = s.up.N; go.mode = kern::OutMode::StoreBF16;
      linear(s.up, qa, go);
      kern::NaShuffle a;
      a.x = t.as<bf16_t>(); a.T = T; a.H = v.H; a.W = v.W; a.C = co; a.st = s.st; a.ss = s.ss; a.drop = less; a.r0 = r0; a.M = m; a.y = y;
      kern::na_shuffle(a, st_main());
    }
  };
  up(0, v.T, drop, o.x.as<bf16_t>());
  if (v.P) {  // a plane is a clip of one frame: of the two that come out in time the first one goes
    const size_t frame = (size_t)o.plane() * co * 2;
    uint8_t* to = o.x.as<uint8_t>() + o.first() * frame;
    if (s.st == 1) {
      up(v.first() * v.plane(), v.P, false, (bf16_t*)to);
    } else {
      DBuf two((size_t)v.P * 2 * frame);
      up(v.first() * v.plane(), v.P, false, two.as<bf16_t>());
      HIP_CHECK(hipMemcpy2DAsync(to, frame, two.as<uint8_t>() + frame, 2 * frame, frame, (size_t)v.P, hipMemcpyDeviceToDevice, st_main()));
    }
  }
  return o;
}
// room for a volume, the frames nobody writes 0 (their keys and values are made with the others' and have to be numbers)
DBuf LtxDiffVAE::volume(const Vol& v) {
  const size_t frame = (size_t)v.plane() * v.C * 2;
  DBuf x((size_t)v.frames() * frame);
  auto none = [&](int t) { HIP_CHECK(hipMemsetAsync(x.as<uint8_t>() + (size_t)t * frame, 0, frame, st_main())); };
  if (v.T < v.first()) none(v.T);
  if (v.first() + v.P < v.frames()) none(v.first() + v.P);
  return x;
}

// ---------------- decode ----------------
namespace {
// overlapping [start, end) tiles over [0, n), starts `step` apart; a rest shorter than `least` goes to the tile before it
std::vector<std::pair<int, int>> spans(int n, int size, int step, int least) {
  if (n <= size) return {{0, n}};
  std::vector<int> s;
  for (int a = 0; a < n; a += step) s.push_back(a);
  while (s.size() > 1 && n - s.back() < least) s.pop_back();
  std::vector<std::pair<int, int>> r;
  for (size_t i = 0; i + 1 < s.size(); i++) r.push_back({s[i], std::min(s[i] + size, n)});
  r.push_back({s.back(), n});
  return r;
}
constexpr int kGhost = 2;  // the last latent frame again behind the clip: the boxes' border lies past what is kept
constexpr int kLeast = 3;  // latent frames the boxes need: the last one again, what comes out of it is left out
constexpr int kSide = 7;   // ... and rows and columns: the outer ones again on both sides (ltx-core's ensure_min_latent_shape), their pixels left out
}  // namespace

size_t LtxDiffVAE::decode_bytes(int f, int h, int w, const Tiles& t, int planes) const {
  f = std::max(f, kLeast), h = std::max(h, kSide), w = std::max(w, kSide);
  const int even = planes ? (planes + 3) / 2 * 2 : 0;  // (planes and what is left to even numbers)
  const size_t feat = (size_t)(4 * (f + kGhost) - 3 + even) * (4 * h) * (4 * w) * stages_[3].C * 2;
  const int T = 1 + 8 * (f - 1), big = t.on && (f > t.t / 8 || h > t.h / 32 || w > t.w / 32);
  const size_t rows = (size_t)((big ? std::min(T + 16, t.t + 16) : T + 16) + 2 * even) * (big ? std::min(8 * h, t.h / 4) : 8 * h) * (big ? std::min(8 * w, t.w / 4) : 8 * w);
  return feat + rows * 256 * 2 * 5 + (size_t)std::min(T, t.t) * h * w * 1024 * 3 * (big ? 3 : 1) + (size_t(1) << 30);
}

size_t LtxDiffVAE::tile_bytes(int f, int h, int w, const Tiles& t, int planes, bool values) const {
  f = std::max(f, kLeast), h = std::max(h, kSide), w = std::max(w, kSide);
  const int T = 1 + 8 * (f - 1);
  const bool big = t.on && (f > t.t / 8 || h > t.h / 32 || w > t.w / 32);
  const size_t F = big ? std::min(T, t.t) : T, beside = planes ? 2 * ((planes + 3) / 2 * 2) : 0;
  const size_t plane = (size_t)(big ? std::min(8 * h, t.h / 4) : 8 * h) * (big ? std::min(8 * w, t.w / 4) : 8 * w), frame = (size_t)h * w * 1024 * 3;
  const bool more = big && T > t.t;
  size_t n = ((F + beside) * 4 + F + 16 + beside) * plane * 512 + (size_t(256) << 20);     // rows, queries, keys and values; the context; a piece of the attention's output
  n += (more ? t.dt : F) * frame * (values ? 5 : 1) + (more ? 2 * (t.t - t.dt) * frame * 4 : 0);  // the frames that are ready, the ends of two tiles in time
  if (big) n += F * (32 * w + t.h) * 64 * 3 * 4;                                             // the strips that tiles beside and below one another share
  return n + n / 20 + (size_t(128) << 20);
}

LtxDiffVAE::Tiles LtxDiffVAE::fitting(int f, int h, int w, int planes, bool values, size_t room) const {
  Tiles t;
  static constexpr std::pair<int, int> kSizes[] = {{768, 80}, {768, 64}, {640, 64}, {640, 48}, {512, 48}, {384, 48}, {320, 48}};
  for (auto [px, frames] : kSizes) {
    t.h = t.w = px, t.dh = t.dw = px - 64, t.t = frames, t.dt = frames - 24;
    if (tile_bytes(f, h, w, t, planes, values) <= room) break;
  }
  return t;
}

void LtxDiffVAE::decode_rgb(const float* lat, int f, int h, int w, uint64_t seed, const Tiles& tl, const std::function<void(const uint8_t*, int)>& on_frames,
                            std::vector<float>* values, const Noise& noise, const Keys& keys) {
  if (!loaded_) FAIL("the diffusion decoder is not loaded");
  if (f < 1 || h < 1 || w < 1) FAIL("LTX diffusion decoder: latents of %d x %d x %d", f, h, w);
  if (keys.lat.size() != keys.at.size() * h * w * ZC) FAIL("LTX diffusion decoder: %zu latents for %zu keyframes of %d x %d", keys.lat.size(), keys.at.size(), h, w);
  if (h < kSide || w < kSide) {
    const int H = std::max(h, kSide), W = std::max(w, kSide), y0 = (H - h) / 2, x0 = (W - w) / 2;
    auto wider = [&](const float* z, int n) {
      std::vector<float> o((size_t)n * H * W * ZC);
      for (int t = 0; t < n; t++)
        for (int y = 0; y < H; y++)
          for (int x = 0; x < W; x++)
            std::copy_n(z + (((size_t)t * h + std::clamp(y - y0, 0, h - 1)) * w + std::clamp(x - x0, 0, w - 1)) * ZC, ZC, o.begin() + (((size_t)t * H + y) * W + x) * ZC);
      return o;
    };
    auto cut = [&](const auto* px, int n, auto& o) {  // frames of W x H cells -> their middle
      o.resize((size_t)n * h * w * SPACE * SPACE * 3);
      const size_t row = (size_t)w * SPACE * 3, all = (size_t)W * SPACE * 3;
      for (int t = 0; t < n; t++)
        for (int y = 0; y < h * SPACE; y++) std::copy_n(px + ((size_t)t * H * SPACE + y0 * SPACE + y) * all + (size_t)x0 * SPACE * 3, row, o.begin() + ((size_t)t * h * SPACE + y) * row);
    };
    Keys k = keys;
    k.lat = wider(keys.lat.data(), (int)keys.at.size());
    std::vector<uint8_t> a;
    std::vector<float> b, whole;
    const auto told = on_values;
    if (told) on_values = [&](const float* v, int n) { cut(v, n, b), told(b.data(), n); };
    struct Back { std::function<void(const float*, int)>&to; const std::function<void(const float*, int)>& was; ~Back() { to = was; } } back{on_values, told};
    decode_rgb(wider(lat, f).data(), f, H, W, seed, tl, [&](const uint8_t* px, int n) { cut(px, n, a), on_frames(a.data(), n); }, values ? &whole : nullptr, noise, k);
    if (values) cut(whole.data(), 1 + 8 * (f - 1), *values);
    return;
  }
  for (size_t i = 0; i < keys.at.size(); i++)
    if (keys.at[i] < 0 || (i && keys.at[i] <= keys.at[i - 1])) FAIL("LTX diffusion decoder: keyframes stand in order, each at a picture frame of its own");
  const int asked = 1 + 8 * (f - 1), given = f;  // (what is behind them goes)
  f = std::max(f, kLeast);
  // ---- the first three stages over the whole clip ----
  static constexpr int kStride[5] = {8, 8, 4, 2, 1};  // picture frames a stage's frame stands for
  Vol v;
  v.T = f + kGhost; v.H = h; v.W = w; v.C = in_.N; v.P = (int)keys.at.size();
  {
    const size_t fr = (size_t)h * w * ZC;
    std::vector<uint16_t> z((size_t)v.rows() * ZC, 0);
    for (int t = 0; t < v.T; t++)
      for (size_t i = 0; i < fr; i++) z[t * fr + i] = f2bf(lat[std::min(t, given - 1) * fr + i] * std_[i % ZC] + mean_[i % ZC]);
    for (int p = 0; p < v.P; p++)
      for (size_t i = 0; i < fr; i++) z[(v.first() + p) * fr + i] = f2bf(keys.lat[p * fr + i] * std_[i % ZC] + mean_[i % ZC] + (tag_.empty() ? 0.f : tag_[i % ZC]));
    DBuf zb = upload(z);
    v.x = volume(v);
    kern::GemmOut go;
    go.ldo = v.C; go.mode = kern::OutMode::StoreBF16;
    QAct qa;
    for (auto [at, n] : v.runs()) {
      go.out = v.x.as<bf16_t>() + at * v.C;
      quant_act(qa, zb.as<bf16_t>() + at * ZC, ZC, (int)n, ZC, kern::Pro::BF16, nullptr, 0.f, in_, WT::BF16);
      linear(in_, qa, go);
    }
  }
  for (int s = 0; s < 3; s++) {
    const Rope r = rope(v, times(keys, kStride[s], 0.f));
    dump(strf("s%d_in", s).c_str(), v.x, v.rows() * v.C);
    for (const Block& b : stages_[s].b) block(b, v, stages_[s].win, r, nullptr, false);
    dump(strf("s%d_out", s).c_str(), v.x, v.rows() * v.C);
    v = raise(stages_[s], v, stages_[s].st == 2);
  }
  // ---- the last one and the pixels, a tile at a time (cells of 2 frames x 8 x 8 pixels) ----
  const Stage& last = stages_[3];
  const int ghost = 4 * kGhost, nt = v.T - ghost;
  const bool cut = tl.on && (f > tl.t / 8 || h > tl.h / 32 || w > tl.w / 32);
  const auto ts = cut ? spans(nt, tl.t / 2, tl.dt / 2, 6) : spans(nt, nt, nt, 1), hs = cut ? spans(v.H, tl.h / 8, tl.dh / 8, 6) : spans(v.H, v.H, v.H, 1),
             ws = cut ? spans(v.W, tl.w / 8, tl.dw / 8, 6) : spans(v.W, v.W, v.W, 1);
  // The features of the whole clip wait in RAM where the card has no room for them beside a tile (4K on 12 GB), each tile then takes its part from there
  struct Away {
    std::vector<uint16_t> x;
    ~Away() { if (!x.empty()) sync(); }
  } away;
  static const char* always = getenv("KORAT_LTX_AWAY");  // (tests)
  sync();
  device_trim();
  if (const size_t need = tile_bytes(f, h, w, tl, v.P, values || on_values); always || need > device_free_mem()) {
    LOGI("LTX diffusion decoder: %.2f GB of features wait in RAM (a tile takes %.2f, %.2f are free)", v.x.size() / 1e9, need / 1e9, device_free_mem() / 1e9);
    away.x = download<uint16_t>(v.x.get(), v.rows() * v.C);
    v.x.reset();
    device_trim();
  }
  const uint8_t* feats = away.x.empty() ? v.x.as<uint8_t>() : (const uint8_t*)away.x.data();
  const int ET = tl.t - tl.dt, EH = tl.h - tl.dh, EW = tl.w - tl.dw;
  const int PH = 8 * v.H, PW = 8 * v.W;
  const size_t frame = (size_t)PH * PW * 3;
  if (values) values->clear();
  DBuf tail;
  int tail_n = 0, made = 0, out_n = 0, tile_no = 0;
  for (size_t k = 0; k < ts.size(); k++) {
    const auto [t0, t1] = ts[k];
    const bool first = t0 == 0, end = t1 == nt, more_t = k + 1 < ts.size();
    const int F = 2 * (t1 - t0) - (first ? 1 : 0), keep_t = more_t ? tl.dt - (first ? 1 : 0) : F, et = k ? std::min({F, tail_n + (tl.dt - (k == 1 ? 1 : 0)), ET}) : 0;
    DBuf out((size_t)keep_t * frame), val(values || on_values ? (size_t)keep_t * frame * 4 : 0), tail2((size_t)(F - keep_t) * frame * 4);
    // the keyframes this tile goes by, and where the tile begins: a frame of the last stage's stands for two pictures, the video's first one for one
    const int px0 = first ? 0 : 2 * t0 - 1;
    const std::vector<int> near = keys_near(keys.at, keys.start + px0, keys.start + px0 + F - 1);
    Keys here;
    here.start = keys.start;
    for (int p : near) here.at.push_back(keys.at[p]);
    const std::vector<float> at4 = times(here, kStride[3], (float)t0), at5 = times(here, kStride[4], (float)px0);
    std::vector<DBuf> ups(ws.size());        // the bottom strips of the row of tiles above, a column each
    std::vector<int> up_n(ws.size(), 0);
    for (size_t i = 0; i < hs.size(); i++) {
      DBuf left;
      int left_n = 0;
      for (size_t j = 0; j < ws.size(); j++, tile_no++) {
        const auto [h0, h1] = hs[i];
        const auto [w0, w1] = ws[j];
        Vol c;
        c.T = (end ? v.T : t1) - t0; c.H = h1 - h0; c.W = w1 - w0; c.C = v.C; c.P = (int)near.size();
        c.x = volume(c);
        const size_t rb = (size_t)c.W * c.C * 2;
        auto cut_out = [&](int to, int from) {
          HIP_CHECK(hipMemcpy2DAsync(c.x.as<uint8_t>() + (size_t)to * c.H * rb, rb, feats + (((size_t)from * v.H + h0) * v.W + w0) * v.C * 2, (size_t)v.W * v.C * 2, rb, c.H,
                                     away.x.empty() ? hipMemcpyDeviceToDevice : hipMemcpyHostToDevice, st_main()));
        };
        for (int t = 0; t < c.T; t++) cut_out(t, t0 + t);
        for (int p = 0; p < c.P; p++) cut_out(c.first() + p, v.first() + near[p]);
        {
          const Rope r = rope(c, at4);
          for (const Block& b : last.b) block(b, c, last.win, r, nullptr, false);
        }
        Vol ctx = raise(last, c, first);
        c.x.reset();
        Vol x;
        x.T = F; x.H = ctx.H; x.W = ctx.W; x.C = ctx.C; x.P = ctx.P;
        if (x.first() < ctx.first()) {  // the ghosts go: the planes move up behind what is left
          const size_t frame = (size_t)x.plane() * x.C * 2;
          for (int p = 0; p < x.P; p++) HIP_CHECK(hipMemcpyAsync(ctx.x.as<uint8_t>() + (x.first() + p) * frame, ctx.x.as<uint8_t>() + (ctx.first() + p) * frame, frame, hipMemcpyDeviceToDevice, st_main()));
        }
        ctx.T = F;
        dump("ctx", ctx.x, ctx.rows() * ctx.C);
        const int64_t N = F * x.plane();
        x.x = volume(x);
        QAct qa;
        kern::GemmOut go;
        const int PC = xt_.K;  // 48 values a patch, padded
        DBuf nz((size_t)std::min<int64_t>(x.rows(), kChunk) * PC * 2);
        for (auto [at, n] : x.runs()) {  // the tile's noise, and that of its planes
          std::vector<float> given;
          if (noise) given = noise(tile_no, (size_t)n);
          for (int64_t r0 = 0; r0 < n; r0 += kChunk) {
            const int m = (int)std::min<int64_t>(kChunk, n - r0);
            if (noise) {
              std::vector<uint16_t> n16((size_t)m * PC, 0);
              for (int a = 0; a < m; a++)
                for (int b = 0; b < 48; b++) n16[(size_t)a * PC + b] = f2bf(given[(size_t)(r0 + a) * 48 + b]);
              h2d(nz.get(), n16.data(), n16.size() * 2);
            } else {  // (the padding's weights are 0)
              kern::noise_bf16(seed + 0x9E3779B97F4A7C15ull * (uint64_t)(tile_no + 1) + (at ? 0xC2B2AE3D27D4EB4Full : 0), r0 * PC, (int64_t)m * PC, nz.as<bf16_t>(), st_main());
            }
            quant_act(qa, nz.get(), PC, m, PC, kern::Pro::BF16, nullptr, 0.f, xt_, WT::BF16);
            go.out = x.x.as<bf16_t>() + (at + r0) * x.C; go.ldo = x.C; go.mode = kern::OutMode::StoreBF16;
            linear(xt_, qa, go);
          }
        }
        nz.reset();
        {
          const Rope r = rope(x, at5);
          dump("px_in", x.x, x.rows() * x.C);
          pixels(x, r, ctx.x.as<bf16_t>());
          dump("px_out", x.x, x.rows() * x.C);
        }
        ctx.x.reset();
        // ---- the last norm and projection, over x itself where it fits: 64 of its 256 columns ----
        DBuf px((size_t)N * 64 * 2), gain = upload(endn_), y(act_in_bytes((int)std::min<int64_t>(kChunk, N), x.C));
        for (int64_t r0 = 0; r0 < N; r0 += kChunk) {
          const int m = (int)std::min<int64_t>(kChunk, N - r0);
          kern::RowNorm16 n;
          n.x = x.x.as<bf16_t>() + r0 * x.C; n.ldx = x.C; n.M = m; n.K = x.C; n.a = gain.as<float>(); n.y = y.as<bf16_t>(); n.ldy = x.C;
          n.ol = act_in_layout(end_, WT::BF16, WT::BF16, false);
          kern::row_norm16(n, st_main());
          quant_act(qa, y.get(), x.C, m, x.C, kern::Pro::BF16, nullptr, 0.f, end_, WT::BF16, false, n.ol);
          go.out = px.as<bf16_t>() + r0 * 64; go.ldo = 64; go.mode = kern::OutMode::StoreBF16;
          linear(end_, qa, go);
        }
        x.x.reset();
        // ---- onto the frames ----
        const bool below = i + 1 < hs.size(), beside = j + 1 < ws.size();
        const int Ht = 4 * x.H, Wt = 4 * x.W;
        kern::NaCompose a;
        a.x = px.as<bf16_t>(); a.ldx = 64; a.T = F; a.h = x.H; a.w = x.W;
        a.y0 = 8 * h0; a.x0 = 8 * w0; a.H = PH; a.W = PW;
        a.ky = below ? tl.dh : Ht; a.kx = beside ? tl.dw : Wt; a.kt = keep_t;
        if (i) {
          a.ey = std::min({EH, Ht, tl.dh + up_n[j]});
          a.up = ups[j].as<float>(); a.up_rows = up_n[j]; a.up_at = up_n[j] - a.ey;
        }
        if (j) {
          a.ex = std::min({EW, Wt, tl.dw + left_n});
          a.left = left.as<float>(); a.left_cols = left_n; a.left_at = left_n - a.ex;
        }
        if (et) { a.et = et; a.tail = tail.as<float>(); a.tail_at = tail_n - et; }
        DBuf dn, rt;
        if (below) dn = DBuf((size_t)F * (Ht - a.ky) * Wt * 3 * 4);
        if (beside) rt = DBuf((size_t)F * Ht * (Wt - a.kx) * 3 * 4);
        a.down = dn.as<float>(); a.right = rt.as<float>(); a.tail_out = tail2.as<float>();
        a.out = out.as<uint8_t>(); a.val = val.as<float>();
        kern::na_compose(a, st_main());
        ups[j] = std::move(dn);
        up_n[j] = below ? Ht - a.ky : 0;
        left = std::move(rt);
        left_n = beside ? Wt - a.kx : 0;
      }
    }
    tail = std::move(tail2);
    tail_n = F - keep_t;
    const int give = std::min(keep_t, asked - out_n);
    if (give > 0) {
      const auto o = download<uint8_t>(out.get(), (size_t)give * frame);
      for (int t = 0; t < give; t++) on_frames(o.data() + (size_t)t * frame, 1);
      if (values || on_values) {
        const auto u = download<float>(val.get(), (size_t)give * frame);
        if (values) values->insert(values->end(), u.begin(), u.end());
        if (on_values) on_values(u.data(), give);
      }
      out_n += give;
    }
    made += keep_t;
  }
  if (made != 1 + 8 * (f - 1)) FAIL("LTX diffusion decoder: %d frames where %d were to come", made, 1 + 8 * (f - 1));
}

}  // namespace korat
