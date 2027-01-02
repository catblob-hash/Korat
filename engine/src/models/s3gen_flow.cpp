// The flow of S3Gen, see s3gen.h.
#include <cmath>
#include "arch/free1d.h"
#include "device/gpu.h"
#include "runtime/sched/free1d.h"
#include "models/s3gen_parts.h"

namespace korat {
using namespace s3;

struct S3Flow::Loader {
  const SafeTensors& st;
  S3Flow& f;
  bool low;  // the blocks are S3Low's
  std::vector<std::string>& names;
  template <class T> T keep(T x) const { f.bytes_ += x.bytes(); return x; }
  Layer layer(const std::string& p) const {
    Layer l;
    const std::vector<float> u = st.to_f32(p + "self_attn.pos_bias_u"), v = st.to_f32(p + "self_attn.pos_bias_v");
    f.H_ = (int)st.info(p + "self_attn.pos_bias_u").shape[0];
    f.D_ = (int)u.size();
    if (f.D_ != 64 * f.H_) FAIL("%s: heads of %d values (64 expected)", p.c_str(), f.D_ / std::max(1, f.H_));
    l.n1 = keep(norm(st, p + "norm_mha", 1e-12f)); l.n2 = keep(norm(st, p + "norm_ff", 1e-12f));
    l.qkv = keep(linears(st, {p + "self_attn.linear_q", p + "self_attn.linear_k", p + "self_attn.linear_v"}, u));
    l.pos = keep(linear(st, p + "self_attn.linear_pos"));
    std::vector<float> d((size_t)f.H_ * f.D_, 0.f);
    for (int h = 0; h < f.H_; h++) for (int i = 0; i < 64; i++) d[(size_t)h * f.D_ + h * 64 + i] = v[h * 64 + i] - u[h * 64 + i];
    l.bias = keep(make_linear1d(d, {}, f.H_, f.D_));
    l.out = keep(linear(st, p + "self_attn.linear_out"));
    l.f1 = keep(linear(st, p + "feed_forward.w_1", true)); l.f2 = keep(linear(st, p + "feed_forward.w_2"));
    return l;
  }
  std::vector<Layer> layers(const std::string& p) const {
    std::vector<Layer> v;
    for (int i = 0; st.has(p + strf("%d.norm_ff.weight", i)); i++) v.push_back(layer(p + strf("%d.", i)));
    if (v.empty()) FAIL("%s: no layers at %s", st.path().c_str(), p.c_str());
    return v;
  }
  Stage stage(const std::string& p, bool conv) const {
    Stage s;
    s.res.c1 = keep(load_conv1d(st, p + "0.block1.block.0", 1, true)); s.res.c2 = keep(load_conv1d(st, p + "0.block2.block.0", 1, true));
    s.res.sc = keep(load_conv1d(st, p + "0.res_conv"));
    s.res.n1 = keep(norm(st, p + "0.block1.block.2", 1e-5f)); s.res.n2 = keep(norm(st, p + "0.block2.block.2", 1e-5f));
    s.res.tw = st.to_f32(p + "0.mlp.1.weight"); s.res.tb = st.to_f32(p + "0.mlp.1.bias");
    for (int i = 0; st.has(p + strf("1.%d.norm1.weight", i)); i++) {
      const std::string b = p + strf("1.%d.", i);
      if (!i) s.low = names.size();
      s.n++;
      names.push_back(b);
      if (low) continue;
      Block k;
      k.n1 = keep(norm(st, b + "norm1", 1e-5f)); k.n2 = keep(norm(st, b + "norm3", 1e-5f));
      k.qkv = keep(linears(st, {b + "attn1.to_q", b + "attn1.to_k", b + "attn1.to_v"}, {}, !sched::free1d(1, 1536, 1, 256, 1).var));  // (packed for the kept kernels alone)
      k.out = keep(linear(st, b + "attn1.to_out.0"));
      k.f1 = keep(linear(st, b + "ff.net.0.proj")); k.f2 = keep(linear(st, b + "ff.net.2"));
      s.blocks.push_back(std::move(k));
    }
    if (conv) s.conv = keep(load_conv1d(st, p + "2", 1, true));
    return s;
  }
};

void S3Flow::load(const SafeTensors& st, const std::string& p, const StagePrec& blocks) {
  *this = S3Flow();
  std::vector<std::string> names;
  const Loader l{st, *this, blocks.w || blocks.a, names};
  const sched::Free1dRooms room({192, 512, 512});  // (35 convolutions of 3 taps and 256 channels, too short for blocks of 4 to pay)
  const std::string e = p + "encoder.", d = p + "decoder.estimator.";
  const auto& es = st.info(p + "input_embedding.weight").shape;
  V_ = (int)es[0];
  emb_ = upload(st.to_f32(p + "input_embedding.weight"), false);
  bytes_ += emb_.size();
  enc_ = l.layers(e + "encoders.");
  up_ = l.layers(e + "up_encoders.");
  if ((int)es[1] != D_) FAIL("%s: tokens of %d values for an encoder of %d", st.path().c_str(), (int)es[1], D_);
  const float by = std::sqrt((float)D_);
  in1_ = l.keep(linear(st, e + "embed.out.0")); e1_ = l.keep(norm(st, e + "embed.out.1", 1e-5f, by));
  in2_ = l.keep(linear(st, e + "up_embed.out.0")); e2_ = l.keep(norm(st, e + "up_embed.out.1", 1e-5f, by));
  const std::string a = e + "pre_lookahead_layer.";
  const int ahead = (int)st.info(a + "conv1.weight").shape[2] - 1;
  look1_ = l.keep(load_sconv1d(st, a + "conv1", 1, 0, ahead)); look2_ = l.keep(load_conv1d(st, a + "conv2", 1, true));
  upc_ = l.keep(load_conv1d(st, e + "up_layer.conv", 1, true));
  after_ = l.keep(norm(st, e + "after_norm", 1e-5f));
  proj_ = l.keep(linear(st, p + "encoder_proj"));
  sw_ = st.to_f32(p + "spk_embed_affine_layer.weight"); sb_ = st.to_f32(p + "spk_embed_affine_layer.bias");
  t1w_ = st.to_f32(d + "time_mlp.linear_1.weight"); t1b_ = st.to_f32(d + "time_mlp.linear_1.bias");
  t2w_ = st.to_f32(d + "time_mlp.linear_2.weight"); t2b_ = st.to_f32(d + "time_mlp.linear_2.bias");
  if (st.has(d + "time_embed_mixer.weight")) mix_ = st.to_f32(d + "time_embed_mixer.weight");
  if (st.has(d + "down_blocks.1.0.res_conv.weight") || !st.has(d + "down_blocks.0.0.res_conv.weight")) FAIL("%s: a U-Net of another shape than CosyVoice 2's", st.path().c_str());
  net_.push_back(l.stage(d + "down_blocks.0.", true));
  for (int i = 0; st.has(d + strf("mid_blocks.%d.0.res_conv.weight", i)); i++) net_.push_back(l.stage(d + strf("mid_blocks.%d.", i), false));
  net_.push_back(l.stage(d + "up_blocks.0.", true));
  if (net_.size() < 3) FAIL("%s: a U-Net without a middle", st.path().c_str());
  fc_ = l.keep(load_conv1d(st, d + "final_block.block.0", 1, true)); fn_ = l.keep(norm(st, d + "final_block.block.2", 1e-5f));
  out_ = l.keep(load_conv1d(st, d + "final_proj"));
  C_ = fc_.cout;
  if (l.low) { low_.load(st, names, blocks); bytes_ += low_.bytes; }
  const int inner = l.low ? low_.v.at(0).qkv.N : net_[0].blocks.at(0).qkv.cout;
  h_ = inner / (3 * 64);
  at_ = up_to(C_, 64) + kern::kConv1dPad;
  if (inner % (3 * 64) || out_.cout != kMel || (int)net_[0].res.sc.cin != 4 * kMel) FAIL("%s: a U-Net of other sizes than CosyVoice 2's", st.path().c_str());
}

// ---------------- the encoder ----------------
// p and c for rows up to `most` apart: the sinusoids of every distance through a layer's own linear
const S3Flow::Tables& S3Flow::positions(bool up, int T) const {
  Tables& k = up ? upper_ : lower_;
  if (T <= k.most) return k;
  k = Tables();
  k.most = up_to(std::max(T, up ? 1024 : 512), 256);
  k.zero = k.most + kern::kHeadRelPad + 15;  // (so that the keys' and the distances' loads both begin at multiples of 64 bytes)
  const int R = up_to(k.zero + k.most + kern::kHeadRelPad, 16);
  std::vector<float> e((size_t)D_ * R);
  for (int i = 0; i < D_ / 2; i++) {
    const double w = std::exp(-2.0 * i * std::log(10000.0) / D_);
    for (int r = 0; r < R; r++) {
      const double a = (k.zero - r) * w;
      e[(size_t)(2 * i) * R + r] = (float)std::sin(a);
      e[(size_t)(2 * i + 1) * R + r] = (float)std::cos(a);
    }
  }
  const DBuf pe = upload(e);
  for (const Layer& l : up ? up_ : enc_) {
    Table t;
    t.R = R;
    t.p = DBuf((size_t)D_ * R * 4 + 64, false); t.c = DBuf((size_t)H_ * R * 4 + 64, false);
    s3::run(l.pos, pe.as<float>(), 1, R, t.p.as<float>());
    s3::run(l.bias, t.p.as<float>(), 1, R, t.c.as<float>());
    k.t.push_back(std::move(t));
  }
  return k;
}

void S3Flow::layer(const Layer& l, const Table& t, int zero, DBuf& x, int T, int L) const {
  const int64_t n = (int64_t)D_ * L;
  DBuf h = floats(n), y = floats(n);
  {
    DBuf qkv = floats(3 * n + 16);
    layer_norm(l.n1, x.as<float>(), 1, L, h.as<float>());
    s3::run(l.qkv, h.as<float>(), 1, L, qkv.as<float>());
    kern::HeadAttn1d a;
    a.qkv = qkv.as<float>(); a.o = h.as<float>(); a.H = H_; a.T = L; a.n = T; a.zero = zero; a.p = t.p.as<float>(); a.c = t.c.as<float>(); a.R = t.R;
    kern::head_attn1d(a, st_main());
  }
  s3::run(l.out, h.as<float>(), 1, L, y.as<float>(), x.as<float>());
  layer_norm(l.n2, y.as<float>(), 1, L, h.as<float>());
  DBuf f = floats((int64_t)l.f1.cout * L);
  s3::run(l.f1, h.as<float>(), 1, L, f.as<float>(), kern::Act1d::Silu);
  s3::run(l.f2, f.as<float>(), 1, L, x.as<float>(), y.as<float>());
}

// T tokens -> planes [80][L] of 2 T rows (what lies behind them is a row like the last)
void S3Flow::encode(const std::vector<int>& tokens, int T, int L, float* mu) const {
  hipStream_t st = st_main();
  const int L0 = up_to(T, 16);
  DBuf ids = upload(tokens), x = floats((int64_t)D_ * T), h = floats((int64_t)D_ * T), y = floats((int64_t)D_ * T);
  kern::CodeSum c;
  c.codes = ids.as<int>(); c.T = T; c.Q = 1; c.table = emb_.as<float>(); c.V = V_; c.D = D_; c.out = x.as<float>(); c.ldo = T; c.planes = true;
  kern::code_sum(c, st);
  s3::run(in1_, x.as<float>(), 1, T, h.as<float>());
  layer_norm(e1_, h.as<float>(), 1, T, x.as<float>());
  s3::run(look1_, x.as<float>(), 1, T, h.as<float>(), kern::Act1d::Leaky, 0.01f);
  s3::run(look2_, h.as<float>(), 1, T, y.as<float>(), x.as<float>());
  if (tap) tap("look", y.as<float>(), D_, T, T);
  std::vector<int> at(L0 + L);
  for (int i = 0; i < L0; i++) at[i] = std::min(i, T - 1);
  for (int i = 0; i < L; i++) at[L0 + i] = std::min(i / 2, T - 1);  // each row twice
  const DBuf idx = upload(at);
  x = floats((int64_t)D_ * L0);
  kern::take1d(y.as<float>(), D_, T, idx.as<int>(), L0, x.as<float>(), st);
  const Tables& low = positions(false, L0);
  for (size_t i = 0; i < enc_.size(); i++) {
    layer(enc_[i], low.t[i], low.zero, x, T, L0);
    if (tap && !i) tap("enc0", x.as<float>(), D_, T, L0);
  }
  y = floats((int64_t)D_ * L); h = floats((int64_t)D_ * L);
  kern::take1d(x.as<float>(), D_, L0, idx.as<int>() + L0, L, y.as<float>(), st);
  s3::run(upc_, y.as<float>(), 1, L, h.as<float>());
  s3::run(in2_, h.as<float>(), 1, L, y.as<float>());
  x = floats((int64_t)D_ * L);
  layer_norm(e2_, y.as<float>(), 1, L, x.as<float>());
  const Tables& high = positions(true, L);
  for (size_t i = 0; i < up_.size(); i++) layer(up_[i], high.t[i], high.zero, x, 2 * T, L);
  layer_norm(after_, x.as<float>(), 1, L, h.as<float>());
  s3::run(proj_, h.as<float>(), 1, L, mu);
}

// ---------------- the U-Net ----------------
void S3Flow::res(const Res& r, const float* e, const float* x, int B, int L, float* y) const {
  const int64_t n = (int64_t)B * C_ * L;
  DBuf a = floats(n), b = floats(n);
  s3::run(r.c1, x, B, L, a.as<float>());
  layer_norm(r.n1, a.as<float>(), B, L, b.as<float>(), kern::NormAct::Mish, e);
  s3::run(r.c2, b.as<float>(), B, L, a.as<float>());
  layer_norm(r.n2, a.as<float>(), B, L, b.as<float>(), kern::NormAct::Mish);
  s3::run(r.sc, x, B, L, y, b.as<float>());
}

void S3Flow::block(const Block& b, const float* x, int B, int T, int L, const std::vector<float*>& y) const {
  const int64_t n = (int64_t)C_ * L, N = B * n;
  const int I = 64 * h_;
  DBuf h = floats(N), m = floats(N);
  {
    DBuf o = floats((int64_t)B * I * L);
    layer_norm(b.n1, x, B, L, h.as<float>());
    if (b.qkv.wf || device::nvidia()) {  // sums in another order (arch/free1d.h); NVIDIA's kernels read plain planes
      DBuf qkv = floats((int64_t)B * 3 * I * L);
      s3::run(b.qkv, h.as<float>(), B, L, qkv.as<float>());
      kern::FreeAttn1d a;
      a.qkv = qkv.as<float>(); a.o = o.as<float>(); a.B = B; a.H = h_; a.T = L; a.n = T;
      kern::free_attn1d(a, st_main());
    } else {
      const int pack = kern::packed_block1d(B * 3 * I);
      DBuf qkv((size_t)(L / 16) * pack);
      kern::Conv1dStep c = b.qkv.step(h.as<float>(), B, L);
      c.y = qkv.as<float>(); c.pack = pack;
      kern::conv1d_step(c, st_main());  // (its own two builds, by the length)
      kern::PackedAttn1d a;
      a.qkv = qkv.as<float>(); a.o = o.as<float>(); a.B = B; a.H = h_; a.T = L; a.n = T; a.pack = pack;
      kern::packed_attn1d(a, st_main());
    }
    s3::run(b.out, o.as<float>(), B, L, m.as<float>(), x);
  }
  layer_norm(b.n2, m.as<float>(), B, L, h.as<float>());
  DBuf f = floats((int64_t)B * b.f1.cout * L);
  s3::run(b.f1, h.as<float>(), B, L, f.as<float>(), kern::Act1d::Gelu);
  if (y.size() == 1) return s3::run(b.f2, f.as<float>(), B, L, y[0], m.as<float>());
  for (int i = 0; i < B; i++) s3::run(b.f2, f.as<float>() + i * (int64_t)b.f1.cout * L, 1, L, y[i], m.as<float>() + i * n);
}

// x [B][320][L] -> v [B][80][L]; e [stages][at_]
void S3Flow::estimate(const float* x, const float* e, int B, int T, int L, float* v) const {
  const int64_t n = (int64_t)C_ * L, N = B * n;
  DBuf a = floats(N), c = floats(N), both = floats(2 * N);  // both: what the last stage reads, the last but one's result and the first's side by side
  std::vector<float*> up(B), skip(B);
  for (int i = 0; i < B; i++) { up[i] = both.as<float>() + 2 * i * n; skip[i] = up[i] + n; }
  auto stage = [&](size_t s, const float* in, const std::vector<float*>& to) {
    const Stage& k = net_[s];
    res(k.res, e + s * at_, in, B, L, a.as<float>());
    if (tap && !s) tap("res0", a.as<float>(), C_, T, L);
    if (!low_.v.empty()) {
      kern::Turn1d t;
      DBuf r = floats(N);
      t.x = a.as<float>(); t.y = r.as<float>(); t.C = t.ld = C_; t.T = L; t.B = B; t.xs = t.ys = n;
      kern::rows_of_planes1d(t, st_main());
      low_.open(B, T, L);
      for (size_t i = 0; i < k.n; i++) {
        low_.run(k.low + i, r.as<float>());
        if (tap && !s && !i) { t.x = r.as<float>(); t.y = c.as<float>(); kern::planes_of_rows1d(t, st_main()); tap("tr0", c.as<float>(), C_, T, L); }
      }
      t.x = r.as<float>(); t.y = to[0]; t.ys = B > 1 && to.size() > 1 ? to[1] - to[0] : n;
      return kern::planes_of_rows1d(t, st_main());
    }
    for (size_t i = 0; i < k.blocks.size(); i++) {
      if (i + 1 == k.blocks.size()) { block(k.blocks[i], a.as<float>(), B, T, L, to); return; }
      block(k.blocks[i], a.as<float>(), B, T, L, {c.as<float>()});
      std::swap(a, c);
      if (tap && !s && !i) tap("tr0", a.as<float>(), C_, T, L);
    }
  };
  DBuf y = floats(N);
  stage(0, x, skip);
  for (int i = 0; i < B; i++) s3::run(net_[0].conv, skip[i], 1, L, y.as<float>() + i * n);
  for (size_t s = 1; s + 2 < net_.size(); s++) stage(s, y.as<float>(), {y.as<float>()});
  stage(net_.size() - 2, y.as<float>(), up);
  stage(net_.size() - 1, both.as<float>(), {y.as<float>()});
  s3::run(net_.back().conv, y.as<float>(), B, L, a.as<float>());
  s3::run(fc_, a.as<float>(), B, L, c.as<float>());
  layer_norm(fn_, c.as<float>(), B, L, a.as<float>(), kern::NormAct::Mish);
  s3::run(out_, a.as<float>(), B, L, v);
}

namespace {
double when(int i, int steps, bool plain) { const double t = (double)i / steps; return plain ? t : 1 - std::cos(t * 0.5 * 3.14159265358979323846); }
}  // namespace

// what the times of a run add behind the first half of every residual block: the same in every run
const DBuf& S3Flow::times(int steps) const {
  DBuf& to = times_[steps];
  if (to) return to;
  auto at = [&](int i) {
    const double t = 1000 * when(i, steps, mean_flow());
    const int H = (int)(t1w_.size() / t1b_.size()) / 2;
    std::vector<float> s(2 * H);
    for (int k = 0; k < H; k++) {
      const double a = t * std::exp(-k * std::log(10000.0) / (H - 1));
      s[k] = (float)std::sin(a); s[H + k] = (float)std::cos(a);
    }
    s = s3::times(t1w_, t1b_, s);
    for (float& v : s) v = (float)(v / (1 + std::exp(-(double)v)));
    return s3::times(t2w_, t2b_, s);
  };
  std::vector<float> all((size_t)steps * net_.size() * at_, 0.f), now = at(0);
  for (int i = 0; i < steps; i++) {
    const std::vector<float> next = i + 1 < steps || mean_flow() ? at(i + 1) : std::vector<float>();
    std::vector<float> e = now;
    if (mean_flow()) {
      e.insert(e.end(), next.begin(), next.end());
      e = s3::times(mix_, {}, e);
    }
    for (float& v : e) v = (float)(v * std::tanh(std::log1p(std::exp((double)v))));
    for (size_t s = 0; s < net_.size(); s++) {
      const std::vector<float> r = s3::times(net_[s].res.tw, net_[s].res.tb, e);
      std::copy(r.begin(), r.end(), all.begin() + ((size_t)i * net_.size() + s) * at_);
    }
    now = next;
  }
  to = upload(all, false);
  return to;
}

size_t S3Flow::work(int tokens) const {
  const int64_t L = up_to(2 * tokens, 32), B = mean_flow() ? 1 : 2;
  const int64_t enc = (int64_t)D_ * L * (2 + 4), net = B * L * ((int64_t)C_ * 8 + 4 * kMel * 2 + 64 * h_ * 4 + 4 * C_);
  // (and the tables of positions, which stay)
  const int64_t rows = (int64_t)enc_.size() * up_to(std::max(tokens, 512), 256) + (int64_t)up_.size() * up_to(std::max(2 * tokens, 1024), 256);
  return (size_t)(std::max(enc, net) + 2 * D_ * rows) * 4 + (64ull << 20);
}

DBuf S3Flow::run(const std::vector<int>& prompt, const std::vector<int>& tokens, const std::vector<float>& mel, const std::vector<float>& speaker, const std::vector<float>& z, int steps, int& frames) const {
  if (!loaded()) FAIL("S3Gen is not loaded");
  std::vector<int> all = prompt;
  all.insert(all.end(), tokens.begin(), tokens.end());
  for (int t : all) if (t < 0 || t >= V_) FAIL("speech token %d of a table of %d", t, V_);
  const int n = (int)all.size(), T = 2 * n, M = (int)(mel.size() / kMel), L = up_to(T, 32), B = mean_flow() ? 1 : 2;
  frames = T - M;
  if (tokens.empty() || frames < 1) FAIL("%zu speech tokens behind a recording of %zu tokens and %d mel rows: nothing to say", tokens.size(), prompt.size(), M);
  if (speaker.size() != sw_.size() / sb_.size()) FAIL("a speaker of %zu numbers, the model reads %zu", speaker.size(), sw_.size() / sb_.size());
  if (z.size() != (size_t)kMel * T) FAIL("noise of %zu values for 80 x %d", z.size(), T);
  if (steps < 1) FAIL("%d steps", steps);
  // what the net reads: x | the encoder's rows | the speaker | the recording's own rows, and all but x of the other half 0
  double q = 0;
  for (float v : speaker) q += (double)v * v;
  std::vector<float> spk = speaker;
  for (float& v : spk) v = (float)(v / std::max(std::sqrt(q), 1e-12));
  spk = s3::times(sw_, sb_, spk);
  const int64_t P = (int64_t)kMel * L;
  std::vector<float> in((size_t)(4 * P), 0.f);
  for (int c = 0; c < kMel; c++) {
    std::copy_n(&z[(size_t)c * T], T, &in[(size_t)c * L]);
    std::fill_n(&in[(size_t)(2 * P + (int64_t)c * L)], L, spk[c]);
    for (int t = 0; t < M; t++) in[(size_t)(3 * P + (int64_t)c * L + t)] = mel[(size_t)t * kMel + c];
  }
  DBuf x = floats(B * 4 * P), v = floats(B * P);
  h2d(x.get(), in.data(), in.size() * 4);
  float* x0 = x.as<float>();
  if (B == 2) {
    HIP_CHECK(hipMemsetAsync(x0 + 4 * P, 0, (size_t)(4 * P) * 4, st_main()));
    s3::copy(x0 + 4 * P, x0, P);
  }
  encode(all, n, L, x0 + P);
  if (tap) tap("mu", x0 + P, kMel, T, L);
  const DBuf& e = times(steps);
  for (int i = 0; i < steps; i++) {
    estimate(x0, e.as<float>() + (size_t)i * net_.size() * at_, B, T, L, v.as<float>());
    kern::FlowStep1d s;
    s.x = x0; s.v = v.as<float>(); s.n = P;
    s.dt = (float)(when(i + 1, steps, mean_flow()) - when(i, steps, mean_flow()));
    if (B == 2) { s.x2 = x0 + 4 * P; s.u = v.as<float>() + P; s.g1 = 1.7f; s.g = 0.7f; }
    if (tap && !i) {
      tap("v_c", v.as<float>(), kMel, T, L);
      if (B == 2) tap("v_u", v.as<float>() + P, kMel, T, L);
      DBuf d = floats(P);
      HIP_CHECK(hipMemsetAsync(d.get(), 0, (size_t)P * 4, st_main()));
      kern::FlowStep1d o = s;
      o.x = d.as<float>(); o.x2 = nullptr; o.dt = 1.f;
      kern::flow_step1d(o, st_main());
      tap("v0", d.as<float>(), kMel, T, L);
    }
    kern::flow_step1d(s, st_main());
  }
  std::vector<int> at(frames);
  for (int i = 0; i < frames; i++) at[i] = M + i;
  const DBuf idx = upload(at);
  DBuf y = floats((int64_t)kMel * frames);
  kern::take1d(x0, kMel, L, idx.as<int>(), frames, y.as<float>(), st_main());
  return y;
}

}  // namespace korat
