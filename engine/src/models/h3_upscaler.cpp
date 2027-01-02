#include "models/h3_upscaler.h"
#include "models/h3_vae.h"
#include "runtime/ops.h"
#include <cmath>
#include <cstring>

namespace korat {

static std::string net_of(const SafeTensors& st) { return st.has("resizer.conv_in.weight") ? "resizer." : ""; }
bool H3Upscaler::is(const SafeTensors& st) {
  const std::string P = net_of(st);
  const TInfo* t = st.find(P + "conv_in.weight");
  return t && t->shape.size() >= 4 && t->shape[1] == ZC && st.has(P + "in_blocks.0.emb_layers.1.weight") && st.has(P + "out_blocks.0.in_layers.2.weight");
}

void H3Upscaler::load(const std::string& path) {
  if (loaded_ && path == path_) return;
  unload();
  Timer tm;
  SafeTensors st(path);
  if (!is(st)) FAIL("%s is no latent upscaler of MiniMax H3", path.c_str());
  const std::string P = net_of(st);
  flat_ = !P.empty();
  // a convolution [Co][Ci](kt)[k][k], the frames' taps side by side
  auto conv = [&](const std::string& n) {
    const TInfo& t = st.info(n + ".weight");
    const int Co = (int)t.shape[0], Ci = (int)t.shape[1], k = (int)t.shape.back(), kt = t.shape.size() == 5 ? (int)t.shape[2] : 1;
    if ((k != 1 && k != 3) || (kt != 1 && kt != 3)) FAIL("%s: unexpected convolution %s", path.c_str(), n.c_str());
    const int Cp = pad32(Ci);
    Conv c;
    c.cout = Co; c.cout_p = pad32(Co);
    c.cin = kt * Ci; c.cin_p = kt * Cp;
    c.k = k;
    const std::vector<float> w = st.to_f32(n + ".weight"), b = st.to_f32(n + ".bias");
    conv_weights(c, false, [&](int o, uint16_t* d) {
      if (o >= Co) return;
      for (int tp = 0; tp < k * k; tp++)
        for (int dt = 0; dt < kt; dt++, d += Cp)
          for (int i = 0; i < Ci; i++) d[i] = f2bf(w[(((size_t)o * Ci + i) * kt + dt) * k * k + tp]);
    });
    std::vector<float> v(c.cout_p, 0.f);
    std::copy(b.begin(), b.end(), v.begin());
    c.b = upload(v, false);
    bytes_ += c.w.size() + c.wf.size() + c.wz.size() + c.b.size();
    return c;
  };
  auto norm = [&](const std::string& n) {
    Norm x;
    x.wh = st.to_f32(n + ".weight"), x.bh = st.to_f32(n + ".bias");
    x.w = upload(x.wh, false), x.b = upload(x.bh, false);
    return x;
  };
  auto time = [&](const std::string& n) {
    Time t;
    t.n = norm(n + "norm");
    const TInfo& d = st.info(n + "dwconv.weight");  // [C][1][taps][1][1]
    const int C = (int)d.shape[0], K = (int)d.shape[2];
    const std::vector<float> w = st.to_f32(n + "dwconv.weight");
    std::vector<uint16_t> v((size_t)K * C);
    for (int c = 0; c < C; c++)
      for (int k = 0; k < K; k++) v[(size_t)k * C + c] = f2bf(w[(size_t)c * K + k]);
    t.dw = upload(v, false);
    t.db = load_vec_f32(st, n + "dwconv.bias");
    t.taps = K;
    t.pw = conv(n + "pwconv");
    return t;
  };
  if (const std::string s = P + "spatial_residual."; st.has(s + "depthwise.weight")) {  // [C][1][1][3][3]
    const TInfo& d = st.info(s + "depthwise.weight");
    const int C = (int)d.shape[0];
    if (d.numel() != (int64_t)C * 9) FAIL("%s: unexpected convolution %s", path.c_str(), d.name.c_str());
    const std::vector<float> w = st.to_f32(d.name);
    std::vector<uint16_t> v((size_t)9 * C);
    for (int c = 0; c < C; c++)
      for (int k = 0; k < 9; k++) v[(size_t)k * C + c] = f2bf(w[(size_t)c * 9 + k]);
    side_.dw = upload(v, false);
    side_.db = load_vec_f32(st, s + "depthwise.bias");
    side_.pw = conv(s + "pointwise");
    side_.taps = 3;
  }
  auto half = [&](const char* name, std::vector<Block>& blocks, std::vector<Time>& times) {
    for (int i = 0;; i++) {
      const std::string p = P + strf("%s.%d.", name, i);
      if (st.has(p + "in_layers.2.weight")) {
        Block b;
        b.n1 = norm(p + "in_layers.0"), b.c1 = conv(p + "in_layers.2"), b.n2 = norm(p + "out_norm"), b.c2 = conv(p + "out_layers.2");
        b.ew = st.to_f32(p + "emb_layers.1.weight"), b.eb = st.to_f32(p + "emb_layers.1.bias");
        blocks.push_back(std::move(b));
      } else if (st.has(p + "dwconv.weight")) {
        if (blocks.size() != 2 * times.size() + 1) FAIL("%s: a convolution over time behind %zu blocks", path.c_str(), blocks.size());
        times.push_back(time(p));
      } else {
        break;
      }
    }
  };
  for (const char* odd : {"coord_conv", "learned_up", "post_up", "in_blocks.0.se", "in_blocks.0.q", "in_blocks.1.q"})
    for (auto& kv : st.all())
      if (kv.first.rfind(P + odd, 0) == 0) FAIL("%s: a latent upscaler of another kind (%s)", path.c_str(), kv.first.c_str());
  in_ = conv(P + "conv_in");
  C_ = in_.cout;
  if (C_ % 32) FAIL("%s: %d channels", path.c_str(), C_);
  half("in_blocks", pre_, tpre_);
  half("out_blocks", post_, tpost_);
  n_ = norm(P + "norm_out");
  out_ = conv(P + "conv_out");
  const std::string e = P + (flat_ ? "embed.linear." : "embed.");
  e1w_ = st.to_f32(e + "0.weight"), e1b_ = st.to_f32(e + "0.bias"), e2w_ = st.to_f32(e + "2.weight"), e2b_ = st.to_f32(e + "2.bias");
  const int ein = (int)(e1w_.size() / e1b_.size());
  if (flat_ ? ein != 64 && ein != 96 : ein != 1) FAIL("%s: %d values tell it the scale", path.c_str(), ein);
  tiers_ = ein == 96;
  if (flat_) {
    if (!st.has("temporal_blocks.0.dwconv.weight") || !st.has("temporal_blocks.1.dwconv.weight")) FAIL("%s: a latent upscaler of another kind", path.c_str());
    tpre_.push_back(time("temporal_blocks.0."));
    tpost_.push_back(time("temporal_blocks.1."));
  }
  sync();
  path_ = path;
  loaded_ = true;
  LOGI("H3 latent upscaler loaded from %s: %s, %d wide, %zu + %zu blocks%s, %.2f GiB, %.0f ms", path.c_str(), flat_ ? "2-D" : "3-D", C_, pre_.size(), post_.size(), tiers_ ? ", tiers" : "",
       bytes_ / 1073741824.0, tm.ms());
}

void H3Upscaler::unload() {
  if (!loaded_ && pre_.empty()) return;
  sync();
  pre_.clear(), post_.clear(), tpre_.clear(), tpost_.clear();
  in_ = Conv(), out_ = Conv(), n_ = Norm(), side_ = Time();
  loaded_ = flat_ = tiers_ = false;
  bytes_ = 0;
  path_.clear();
}

size_t H3Upscaler::work_bytes(int T, int h, int w, int ho, int wo) const {  // the residual and two more of the larger size, frames beside one another for a convolution
  const size_t C = C_ ? C_ : 640, P = (size_t)std::max(h * w, ho * wo);
  return ((size_t)3 * T + 8) * P * C * 2 + (256ull << 20);
}

// a launch a frame over it and the ones beside it; a frame past an end: zeros
H3Upscaler::Vol H3Upscaler::conv(const Conv& c, const Vol& x) const {
  const int kt = c.cin_p / x.C;
  Vol y;
  y.T = x.T; y.H = x.H; y.W = x.W; y.C = c.cout_p;
  y.b = DBuf((size_t)y.px() * y.C * 2);
  DBuf zero, stk;
  if (kt == 3) {
    zero = DBuf((size_t)x.H * x.W * x.C * 2);
    zero.zero();
  }
  for (int t = 0; t < x.T; t++) {
    kern::ConvParams p{};
    p.H = p.Ho = x.H; p.W = p.Wo = x.W; p.Cin = c.cin_p;
    p.w = c.w.as<bf16_t>(); p.wf = c.wf.as<bf16_t>(); p.wz = c.wz.as<uint16_t>(); p.Cout = c.cout_p; p.kh = p.kw = c.k; p.stride = 1; p.pad_t = p.pad_l = c.k / 2; p.bias = c.b.as<float>();
    p.out = y.f(t);
    p.in = x.f(t);
    if (kt == 3) {
      const bf16_t* f[3] = {t ? x.f(t - 1) : zero.as<bf16_t>(), x.f(t), t + 1 < x.T ? x.f(t + 1) : zero.as<bf16_t>()};
      p.frames = 3; p.in = f[0]; p.more[0] = f[1]; p.more[1] = f[2];
      if (!sched::conv_takes(p)) {
        if (!stk) stk = DBuf((size_t)3 * x.H * x.W * x.C * 2);
        kern::VaeStack s;
        for (int i = 0; i < 3; i++) s.src[i] = f[i];
        s.T = 1; s.stride = 1; s.taps = 3; s.P = (int64_t)x.H * x.W; s.Cp = x.C; s.out = stk.as<bf16_t>();
        kern::vae_stack(s, st_main());
        p.in = stk.as<bf16_t>(); p.more[0] = p.more[1] = nullptr; p.frames = 1;
      }
    }
    rt::conv2d(p, st_main());
  }
  return y;
}

void H3Upscaler::norm(const DBuf& w, const DBuf& b, const Vol& x, Vol& y) const {
  const int n = flat_ ? x.T : 1;                 // statistics a frame, or over the clip
  const int64_t P = x.px() / n;
  DBuf s(kern::group_norm_scratch(P, x.C));
  for (int i = 0; i < n; i++)
    kern::group_norm(x.b.as<bf16_t>() + i * P * x.C, P, x.C, x.C, 32, w.as<float>(), b.as<float>(), 1e-5f, true, y.b.as<bf16_t>() + i * P * x.C, s.as<float>(), st_main());
}


H3Upscaler::Vol H3Upscaler::block(const Block& b, Vol x, const std::vector<float>& e) const {
  Vol h;
  h.T = x.T, h.H = x.H, h.W = x.W, h.C = x.C;
  h.b = DBuf((size_t)x.px() * x.C * 2);
  norm(b.n1.w, b.n1.b, x, h);
  h = conv(b.c1, h);
  // the scale's say goes into the norm's: (g w + b)(1 + scale) + shift
  std::vector<float> w(C_), c(C_);
  const int E = (int)e.size();
  for (int i = 0; i < C_; i++) {
    double sc = b.eb[i], sh = b.eb[C_ + i];
    for (int k = 0; k < E; k++) sc += (double)b.ew[(size_t)i * E + k] * e[k], sh += (double)b.ew[(size_t)(C_ + i) * E + k] * e[k];
    w[i] = (float)(b.n2.wh[i] * (1.0 + sc));
    c[i] = (float)(b.n2.bh[i] * (1.0 + sc) + sh);
  }
  const DBuf dw = upload(w, false), dc = upload(c, false);
  norm(dw, dc, h, h);
  h = conv(b.c2, h);
  kern::add_bf16(h.b.as<bf16_t>(), x.b.as<bf16_t>(), h.b.as<bf16_t>(), h.px() * h.C, st_main());
  return h;
}

H3Upscaler::Vol H3Upscaler::time(const Time& t, Vol x) const {
  Vol h, d;
  h.T = d.T = x.T, h.H = d.H = x.H, h.W = d.W = x.W, h.C = d.C = x.C;
  h.b = DBuf((size_t)x.px() * x.C * 2);
  d.b = DBuf((size_t)x.px() * x.C * 2);
  norm(t.n.w, t.n.b, x, h);
  kern::GConvArgs g;  // frames as rows, a frame's pixels as columns
  g.x = h.b.as<bf16_t>(); g.H = g.Ho = x.T; g.W = g.Wo = x.H * x.W; g.C = g.Cp = g.Cout = g.Coutp = g.groups = x.C;
  g.w = t.dw.as<bf16_t>(); g.bias = t.db.as<float>(); g.kh = t.taps; g.kw = 1; g.pad_t = t.taps / 2; g.pad_l = 0;
  g.y = d.b.as<bf16_t>();
  rt::conv_grouped(g, st_main());
  h = conv(t.pw, d);
  kern::add_bf16(h.b.as<bf16_t>(), x.b.as<bf16_t>(), h.b.as<bf16_t>(), h.px() * h.C, st_main());
  return h;
}

H3Upscaler::Vol H3Upscaler::beside(const Vol& x) const {
  Vol d;
  d.T = x.T, d.H = x.H, d.W = x.W, d.C = x.C;
  d.b = DBuf((size_t)x.px() * x.C * 2);
  kern::GConvArgs g;
  g.x = x.b.as<bf16_t>(); g.n = x.T; g.H = g.Ho = x.H; g.W = g.Wo = x.W; g.C = g.Cp = g.Cout = g.Coutp = g.groups = x.C;
  g.w = side_.dw.as<bf16_t>(); g.bias = side_.db.as<float>(); g.fn = (int)kern::Fn::Silu;
  g.y = d.b.as<bf16_t>();
  rt::conv_grouped(g, st_main());
  Vol h = conv(side_.pw, d);
  kern::add_bf16(h.b.as<bf16_t>(), x.b.as<bf16_t>(), h.b.as<bf16_t>(), h.px() * h.C, st_main());
  return h;
}

H3Upscaler::Vol H3Upscaler::half(const std::vector<Block>& blocks, const std::vector<Time>& times, Vol x, const std::vector<float>& e) const {
  for (size_t i = 0; i < blocks.size(); i++) {
    x = block(blocks[i], std::move(x), e);
    if (i % 2 == 0) x = time(times[flat_ ? 0 : i / 2], std::move(x));
  }
  return x;
}

std::vector<float> H3Upscaler::run(const std::vector<float>& z, int T, int h, int w, int ho, int wo, int tier) const {
  if (!loaded_) FAIL("the latent upscaler is not loaded");
  if (z.size() != (size_t)ZC * T * h * w) FAIL("latent upscaler: %zu values for %d x %d x %d", z.size(), T, h, w);
  if (ho == h && wo == w) return z;
  if (tier < 1 || tier > 6) FAIL("the latent upscaler's sharpness goes from 1 to 6");
  Timer tm;
  // ---- the embedding of the scale, SiLU behind it (the blocks' first) ----
  std::vector<float> in;
  if (flat_) {
    auto waves = [&](float v) {
      for (int f = 0; f < 2; f++)
        for (int k = 0; k < 16; k++) in.push_back(f ? std::cos(v * std::ldexp(1.f, k)) : std::sin(v * std::ldexp(1.f, k)));
    };
    waves((float)((double)ho / h)), waves((float)((double)wo / w));
    if (tiers_) waves((float)(tier - 1));
  } else {
    in.push_back((float)(((double)wo / w + (double)ho / h) / 2 - 1));
  }
  auto silu = [](float v) { return v / (1.f + std::exp(-v)); };
  auto dense = [&](const std::vector<float>& W, const std::vector<float>& b, const std::vector<float>& v) {
    std::vector<float> o(b.size());
    for (size_t i = 0; i < b.size(); i++) {
      double s = b[i];
      for (size_t k = 0; k < v.size(); k++) s += (double)W[i * v.size() + k] * v[k];
      o[i] = silu((float)s);
    }
    return o;
  };
  const std::vector<float> e = dense(e2w_, e2b_, dense(e1w_, e1b_, in));
  // ---- the network, channels last ----
  Vol x;
  x.T = T; x.H = h; x.W = w; x.C = pad32(ZC);
  {
    std::vector<uint16_t> b((size_t)x.px() * x.C, 0);
    const size_t P = (size_t)x.px();
    for (int c = 0; c < ZC; c++)
      for (size_t i = 0; i < P; i++) b[i * x.C + c] = f2bf((z[c * P + i] - kH3LatMean[c]) / kH3LatStd[c]);
    x.b = upload(b);
  }
  x = half(pre_, tpre_, conv(in_, x), e);
  {
    Vol y;
    y.T = T; y.H = ho; y.W = wo; y.C = C_;
    y.b = DBuf((size_t)y.px() * C_ * 2);
    kern::ResizeArgs r;
    r.x = x.b.as<bf16_t>(); r.n = T; r.H = h; r.W = w; r.C = r.Cp = C_; r.y = y.b.as<bf16_t>(); r.Ho = ho; r.Wo = wo;
    rt::resize(r, st_main());
    x = side_.taps ? beside(y) : std::move(y);
  }
  x = half(post_, tpost_, std::move(x), e);
  norm(n_.w, n_.b, x, x);
  x = conv(out_, x);
  const auto v = download<uint16_t>(x.b.get(), (size_t)x.px() * x.C);
  const size_t P = (size_t)x.px();
  std::vector<float> o(ZC * P);
  for (int c = 0; c < ZC; c++)
    for (size_t i = 0; i < P; i++) o[c * P + i] = bf2f(v[i * x.C + c]) * kH3LatStd[c] + kH3LatMean[c];
  LOGI("H3 latent upscaler: %d x %d x %d -> %d x %d in %.1f ms", T, h, w, ho, wo, tm.ms());
  return o;
}

}  // namespace korat
