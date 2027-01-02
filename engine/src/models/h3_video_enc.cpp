#include "models/h3_video_enc.h"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <map>
#include <memory>
#include <nlohmann/json.hpp>
#include "arch/mirror.h"
#include "core/torch_rng.h"
#include "models/h3_vae.h"
#include "runtime/ops.h"

namespace korat {

// ---------------- load ----------------
// [Co][Ci][3][3][3] -> [Co_p][9][3 Ci_p], the three frames' channels side by side. parts: an input channel's weights twice, 3 apart (its two bf16 parts)
H3VideoEncoder::Conv3 H3VideoEncoder::load3(const SafeTensors& st, const std::string& n, bool parts) {
  const TInfo& t = st.info(n + ".weight");
  if (t.shape.size() != 5 || t.shape[2] != 3 || t.shape[3] != 3 || t.shape[4] != 3) FAIL("%s: unexpected convolution", n.c_str());
  const int Co = (int)t.shape[0], Ci = (int)t.shape[1];
  Conv3 c;
  c.cin = Ci;
  c.cin_p = pad32(parts ? 2 * Ci : Ci);
  c.c.cout = Co;
  c.c.cout_p = pad32(Co);
  c.c.cin = c.c.cin_p = 3 * c.cin_p;
  c.c.k = 3;
  const std::vector<float> w = st.to_f32(n + ".weight");
  conv_weights(c.c, false, [&](int o, uint16_t* d) {
    for (int tp = 0; tp < 9; tp++)
      for (int dt = 0; dt < 3; dt++, d += c.cin_p)
        for (int i = 0; i < Ci; i++) {
          d[i] = f2bf(w[(((size_t)o * Ci + i) * 3 + dt) * 9 + tp]);
          if (parts) d[Ci + i] = d[i];
        }
  }, n);
  std::vector<float> b = st.to_f32(n + ".bias");
  b.resize(c.c.cout_p, 0.f);
  c.c.b = upload(b, false);
  bytes_ += c.c.w.size() + c.c.wf.size() + c.c.wz.size() + c.c.b.size();
  return c;
}
H3VideoEncoder::Norm H3VideoEncoder::load_norm(const SafeTensors& st, const std::string& n) {
  Norm m;
  const std::vector<float> w = st.to_f32(n + ".weight"), b = st.to_f32(n + ".bias");
  m.C = (int)w.size();
  if (m.C % 32) FAIL("%s: %d channels in 32 groups", n.c_str(), m.C);
  m.w = upload(w, false);
  m.b = upload(b, false);
  bytes_ += m.w.size() + m.b.size();
  return m;
}

void H3VideoEncoder::load(const std::string& path) {
  if (loaded() && path == path_) return;
  unload();
  Timer t;
  SafeTensors st(path);
  if (!st.has("encoder.conv_in.weight") || !st.has("quant_conv.weight")) FAIL("%s has no encoder of MiniMax H3's video VAE", path.c_str());
  const bool hf = st.has("encoder.down_blocks.0.resnets.0.conv1.weight");
  static const int kT[6] = {1, 2, 2, 1, 1, 1};
  std::vector<WinoConv> wc{{"encoder.conv_in", 1.}, {"encoder.conv_out", std::ldexp(1., -8)}};  // (roundings free, NVIDIA: RDNA4's kernels for it were never tried here)
  for (int l = 0; l < 6; l++)
    for (int b = 0; b < 2; b++)
      for (const char* k : {"conv1", "conv2"}) wc.push_back({strf(hf ? "encoder.down_blocks.%d.resnets.%d.%s" : "encoder.down.%d.block.%d.%s", l, b, k), std::ldexp(1., -2 * std::min(l, 4))});
  const WinoWeights wino(device::nvidia() && sched::free_rounding(), "wino_v", st, 3, wc);
  in_ = load3(st, "encoder.conv_in", true);
  for (int l = 0;; l++) {
    const std::string p = strf(hf ? "encoder.down_blocks.%d." : "encoder.down.%d.", l);
    const char* unit = hf ? "resnets.%d." : "block.%d.";
    auto conv1 = [&](int b) { return st.has(p + strf(unit, b) + "conv1.weight"); };
    if (!conv1(0) && !conv1(1)) break;
    if (l == 6) FAIL("%s: six levels expected", path.c_str());
    Level L;
    for (int b = 0;; b++) {
      const std::string q = p + strf(unit, b), sc = q + (hf ? "conv_shortcut" : "nin_shortcut");
      Res r;
      if ((r.whole = conv1(b))) {
        r.n1 = load_norm(st, q + "norm1");
        r.c1 = load3(st, q + "conv1");
        r.n2 = load_norm(st, q + "norm2");
        r.c2 = load3(st, q + "conv2");
      } else if (b >= 2) {
        break;
      }
      if ((r.has_sc = st.has(sc + ".weight"))) {
        r.sc = load_conv(st, sc, true);
        bytes_ += r.sc.w.size() + r.sc.wf.size() + r.sc.wz.size() + r.sc.b.size();
      }
      if (r.whole || r.has_sc) L.res.push_back(std::move(r));  // (LightVAE's encoder has only one block a level: of the others their shortcuts are left, which are nothing where the channels stay)
    }
    const std::string d = p + (hf ? "downsamplers.0.conv" : "downsample.conv");
    if ((L.has_down = st.has(d + ".weight"))) L.down = load3(st, d), L.st = kT[l];
    if (L.has_down != (l < 4)) FAIL("%s: a halving in space behind the first four levels expected", path.c_str());
    levels_.push_back(std::move(L));
  }
  if (levels_.size() != 6) FAIL("%s: %zu levels, not 6", path.c_str(), levels_.size());
  nout_ = load_norm(st, "encoder.norm_out");
  out_ = load3(st, "encoder.conv_out");
  qw_ = st.to_f32("quant_conv.weight");
  qb_ = st.to_f32("quant_conv.bias");
  if (qw_.size() != 48 * 48 || qb_.size() != 48) FAIL("%s: quant_conv", path.c_str());
  mean_.assign(kH3LatMean, kH3LatMean + 24);
  std_.assign(kH3LatStd, kH3LatStd + 24);
  const auto& md = st.metadata();
  if (md.count("minimax_h3_video_vae")) {  // (the tensors of the fp16 file are rounded)
    const auto j = nlohmann::json::parse(md.at("minimax_h3_video_vae"), nullptr, false);
    if (!j.is_discarded() && j.contains("latents_mean") && j["latents_mean"].size() == 24 && j.contains("latents_std") && j["latents_std"].size() == 24)
      mean_ = j["latents_mean"].get<std::vector<float>>(), std_ = j["latents_std"].get<std::vector<float>>();
    else FAIL("%s: latent statistics", path.c_str());
  } else if (st.has("latents_mean") && st.info("latents_mean").numel() == 24 && st.info("latents_mean").dt == DT::F32) {
    mean_ = st.to_f32("latents_mean"), std_ = st.to_f32("latents_std");
  }
  Uploader::get().flush();
  sync();
  path_ = path;
  LOGI("H3 video VAE's encoder loaded from %s (%.2f GiB) in %.0f ms", path.c_str(), bytes_ / 1073741824.0, t.ms());
}

void H3VideoEncoder::unload() {
  levels_.clear();
  in_ = Conv3();
  out_ = Conv3();
  nout_ = Norm();
  qw_.clear(); qb_.clear();
  path_.clear();
  bytes_ = 0;
}

// ---------------- the network, a frame at a time ----------------
namespace {
using Conv3 = H3VideoEncoder::Conv3;
using Norm = H3VideoEncoder::Norm;
struct Ctx {
  DBuf zero, scratch;        // frames before the clip's first; the norms' sums
  std::map<int, DBuf> none;  // by channels: scales 0 and shifts whose SiLU is nought, for those frames
};
using Map = std::shared_ptr<FMap>;
Map held(FMap x) { return std::make_shared<FMap>(std::move(x)); }
// A frame as a convolution reads it: a map, or, where its launch does the norm in front of it as well (rt::conv_groups), that norm's input with its scales [C] and shifts [C]
struct Frame { Map m; DBuf turn; };

// NVIDIA's convolution mirrors its borders itself (ConvParams::mirror): maps go to it as they are
bool bordered() { return !device::nvidia(); }
FMap mirrored(const FMap& x, int t, int b, int l, int r) {
  FMap y = fmap(t + x.H + b, l + x.W + r, x.C, x.Cp);
  kern::MirrorArgs a;
  a.x = x.p(); a.y = y.p(); a.H = x.H; a.W = x.W; a.Cp = x.Cp; a.t = t; a.b = b; a.l = l; a.r = r;
  kern::mirror_pad(a, st_main());
  return y;
}
// the launch of k over frames as large as x (borders included: bordered), but for its memory; H, W: what comes out
kern::ConvParams launch_of(const Conv3& k, const FMap& x, int stride, int H, int W) {
  kern::ConvParams p{};
  p.H = x.H; p.W = x.W; p.Ho = H; p.Wo = W; p.Cin = 3 * k.cin_p; p.frames = 3;
  p.w = k.c.w.as<bf16_t>(); p.wf = k.c.wf.as<bf16_t>(); p.wz = k.c.wz.as<uint16_t>(); p.Cout = k.c.cout_p; p.kh = p.kw = 3; p.stride = stride;
  if (!bordered()) p.mirror = true, p.pad_t = p.pad_l = stride == 1;
  p.bias = k.c.b.as<float>();
  return p;
}
// x behind its norm n and SiLU, bordered, for the convolution k
Frame normed(const Map& x, const Norm& n, const Conv3& k, Ctx& c) {
  Frame f;
  const float *w = n.w.as<float>(), *b = n.b.as<float>();
  const bool inside = !bordered() && x->Cp == n.C && rt::conv_groups(launch_of(k, *x, 1, x->H, x->W), true, false);
  const size_t s = kern::group_norm_scratch(x->px(), n.C);
  if (c.scratch.size() < s) c.scratch = DBuf(s);
  if (!inside && !x->tiles) {
    FMap y = fmap(x->H, x->W, x->C, x->Cp);
    kern::group_norm(x->p(), x->px(), n.C, x->Cp, 32, w, b, 1e-6f, true, y.p(), c.scratch.as<float>(), st_main());
    f.m = held(bordered() ? mirrored(y, 1, 1, 1, 1) : std::move(y));
    return f;
  }
  const size_t two = (size_t)n.C * 8;
  f.turn = DBuf(two);
  if (x->tiles) {  // (the convolution that made it has summed it up)
    kern::group_norm_join(x->sums.as<float>(), x->tiles, x->px(), n.C, 32, w, b, 1e-6f, f.turn.as<float>(), st_main());
    x->sums.reset();
    x->tiles = 0;
  } else {
    kern::group_norm_stats(x->p(), x->px(), n.C, x->Cp, 32, w, b, 1e-6f, c.scratch.as<float>(), st_main());
    HIP_CHECK(hipMemcpyAsync(f.turn.get(), c.scratch.as<uint8_t>() + s - two, two, hipMemcpyDeviceToDevice, st_main()));
  }
  f.m = x;
  if (inside) return f;
  f.m = held(fmap(x->H, x->W, x->C, x->Cp));
  kern::group_norm_apply(x->p(), x->px(), 0, n.C, x->Cp, true, f.m->p(), f.turn.as<float>(), st_main());
  f.turn.reset();
  return f;
}
// the frames a convolution meets: the two before (none: zeros) and this one; next: a group norm reads the result, whose sums it leaves with it where it can
FMap conv3(const Conv3& k, const Frame& fa, const Frame& fb, const Frame& f, int stride, int H, int W, const bf16_t* resid, Ctx& c, bool next = false) {
  const FMap& x = *f.m;
  const size_t n = (size_t)x.px() * x.Cp * 2;
  if (x.Cp != k.cin_p) FAIL("H3 video VAE: %d channels where a convolution reads %d", x.Cp, k.cin_p);
  if ((!fa.m || !fb.m) && c.zero.size() < n) c.zero = DBuf(n), c.zero.zero();
  auto at = [&](const Frame& m) { return m.m ? m.m->p() : c.zero.as<bf16_t>(); };
  FMap y = fmap(H, W, k.c.cout, k.c.cout_p);
  kern::ConvParams p = launch_of(k, x, stride, H, W);
  p.in = at(fa); p.more[0] = at(fb); p.more[1] = x.p();
  p.resid = resid;
  p.out = y.p();
  DBuf turn;
  if (f.turn) {
    const size_t two = (size_t)x.Cp * 8;
    DBuf& none = c.none[x.Cp];
    if (!none) {
      std::vector<float> v(2 * (size_t)x.Cp, 0.f);
      std::fill(v.begin() + x.Cp, v.end(), -200.f);
      none = upload(v, false);
    }
    turn = DBuf(3 * two);
    int i = 0;
    for (const Frame* m : {&fa, &fb, &f}) HIP_CHECK(hipMemcpyAsync(turn.as<uint8_t>() + two * i++, (m->m ? m->turn : none).get(), two, hipMemcpyDeviceToDevice, st_main()));
    p.pro = turn.as<float>();
  }
  if (next && !bordered() && k.c.cout == k.c.cout_p && (y.tiles = rt::conv_groups(p, (bool)f.turn, true))) {
    y.sums = DBuf((size_t)y.tiles * y.Cp * 8);
    p.sums = y.sums.as<float>();
  }
  DBuf stk;
  if (!sched::conv_takes(p)) {
    stk = DBuf(3 * n);
    kern::VaeStack s;
    s.src[0] = p.in; s.src[1] = p.more[0]; s.src[2] = p.more[1];
    s.T = 1; s.stride = 1; s.taps = 3; s.P = x.px(); s.Cp = x.Cp; s.out = stk.as<bf16_t>();
    kern::vae_stack(s, st_main());
    p.in = stk.as<bf16_t>(); p.more[0] = p.more[1] = nullptr; p.frames = 1;
  }
  rt::conv2d(p, st_main());
  return y;
}
struct Window {  // the two frames before
  Frame a, b;
  void next(Frame x) { a = std::move(b); b = std::move(x); }
};
using Sink = std::function<void(FMap)>;
struct Step {
  virtual ~Step() = default;
  virtual void push(FMap x, Ctx& c, const Sink& out) = 0;
};
struct First : Step {
  const Conv3& k;
  const bool next;  // a group norm reads what it makes
  Window w;
  First(const Conv3& k_, bool next_) : k(k_), next(next_) {}
  void push(FMap x, Ctx& c, const Sink& out) override {
    const int H = x.H, W = x.W;
    Frame p{held(bordered() ? mirrored(x, 1, 1, 1, 1) : std::move(x)), {}};
    FMap y = conv3(k, w.a, w.b, p, 1, H, W, nullptr, c, next);
    w.next(std::move(p));
    out(std::move(y));
  }
};
struct Last : Step {
  const Norm& n;
  const Conv3& k;
  Window w;
  Last(const Norm& n_, const Conv3& k_) : n(n_), k(k_) {}
  void push(FMap x, Ctx& c, const Sink& out) override {
    const int H = x.H, W = x.W;
    Frame p = normed(held(std::move(x)), n, k, c);
    FMap y = conv3(k, w.a, w.b, p, 1, H, W, nullptr, c);
    w.next(std::move(p));
    out(std::move(y));
  }
};
struct ResStep : Step {
  const H3VideoEncoder::Res& r;
  const bool next;
  Window w1, w2;
  ResStep(const H3VideoEncoder::Res& r_, bool next_) : r(r_), next(next_) {}
  void push(FMap x_, Ctx& c, const Sink& out) override {
    const Map in = held(std::move(x_));
    const FMap& x = *in;
    FMap s;
    Frame q;
    if (r.whole) {
      Frame p = normed(in, r.n1, r.c1, c);
      const Map h = held(conv3(r.c1, w1.a, w1.b, p, 1, x.H, x.W, nullptr, c, true));
      w1.next(std::move(p));
      q = normed(h, r.n2, r.c2, c);
    }
    if (r.has_sc) {
      s = fmap(x.H, x.W, r.sc.cout, r.sc.cout_p);
      kern::ConvParams a{};
      a.in = x.p(); a.H = a.Ho = x.H; a.W = a.Wo = x.W; a.Cin = r.sc.cin_p; a.w = r.sc.w.as<bf16_t>(); a.wf = r.sc.wf.as<bf16_t>(); a.wz = r.sc.wz.as<uint16_t>(); a.Cout = r.sc.cout_p;
      a.kh = a.kw = a.stride = 1; a.bias = r.sc.b.as<float>(); a.out = s.p();
      rt::conv2d(a, st_main());
    }
    if (!r.whole) return out(std::move(s));
    FMap y = conv3(r.c2, w2.a, w2.b, q, 1, x.H, x.W, (r.has_sc ? s : x).p(), c, next);
    w2.next(std::move(q));
    out(std::move(y));
  }
};
struct Halve : Step {  // space by 2, time by st: every st-th frame from the first on
  const Conv3& k;
  const int st;
  int i = 0;
  Window w;
  Halve(const Conv3& k_, int st_) : k(k_), st(st_) {}
  void push(FMap x, Ctx& c, const Sink& out) override {
    const int H = x.H / 2, W = x.W / 2;
    Frame p{held(bordered() ? mirrored(x, 0, 1, 0, 1) : std::move(x)), {}};
    FMap y;
    if (i++ % st == 0) y = conv3(k, w.a, w.b, p, 2, H, W, nullptr, c);
    w.next(std::move(p));
    if (y.buf) out(std::move(y));
  }
};
}  // namespace

// moments of one tile, [48][T'][h / 16][w / 16] behind quant_conv: its clips of 17 frames one after the other
std::vector<float> H3VideoEncoder::tile(const std::function<const uint8_t*(int)>& frame, int F, int W, int y0, int x0, int h, int w) {
  static const float kMean[3] = {0.485f, 0.456f, 0.406f}, kStd[3] = {0.229f, 0.224f, 0.225f};
  const int clips = F == 1 ? 1 : (F + 16) / 17, len = F == 1 ? 1 : 17, per = F == 1 ? 1 : 5, lh = h / 16, lw = w / 16, T = clips * per;
  std::vector<float> m((size_t)48 * T * lh * lw);
  Ctx ctx;
  std::vector<uint16_t> px((size_t)h * w * 32);
  uint16_t part[2][3][256];  // the two parts of every value a pixel can have
  for (int c = 0; c < 3; c++)
    for (int v = 0; v < 256; v++) {
      const float x = ((float)v / 255.f - kMean[c]) / kStd[c];
      part[0][c][v] = f2bf(x);
      part[1][c][v] = f2bf(x - bf2f(part[0][c][v]));
    }
  int done = 0;
  for (int k = 0; k < clips; k++) {
    std::vector<std::unique_ptr<Step>> net;
    auto norm_first = [&](size_t l, size_t r) {  // what stands at block r of level l: does it begin with a norm
      for (; l < levels_.size(); l++, r = 0) {
        if (r < levels_[l].res.size()) return levels_[l].res[r].whole;
        if (levels_[l].has_down) return false;
      }
      return true;
    };
    net.push_back(std::make_unique<First>(in_, norm_first(0, 0)));
    for (size_t l = 0; l < levels_.size(); l++) {
      const Level& L = levels_[l];
      for (size_t r = 0; r < L.res.size(); r++) net.push_back(std::make_unique<ResStep>(L.res[r], norm_first(l, r + 1)));
      if (L.has_down) net.push_back(std::make_unique<Halve>(L.down, L.st));
    }
    net.push_back(std::make_unique<Last>(nout_, out_));
    std::vector<FMap> got;
    std::function<void(size_t, FMap)> run = [&](size_t i, FMap x) {
      if (i == net.size()) return got.push_back(std::move(x));
      net[i]->push(std::move(x), ctx, [&](FMap y) { run(i + 1, std::move(y)); });
    };
    for (int f = 0; f < len; f++) {
      const uint8_t *s = frame(std::min(k * 17 + f, F - 1)), *no = holes_ ? holes_(std::min(k * 17 + f, F - 1)) : nullptr;
      std::fill(px.begin(), px.end(), 0);
      for (int y = 0; y < h; y++)
        for (int x = 0; x < w; x++)
          for (int c = 0; c < 3; c++) {
            const uint8_t v = s[((size_t)(y0 + y) * W + x0 + x) * 3 + c];
            uint16_t* o = &px[((size_t)y * w + x) * 32];
            if (no && no[(size_t)(y0 + y) * W + x0 + x]) continue;
            o[c] = part[0][c][v];
            o[3 + c] = part[1][c][v];
          }
      FMap x = fmap(h, w, 3, 32);
      h2d(x.buf.get(), px.data(), px.size() * 2);
      run(0, std::move(x));
    }
    if ((int)got.size() != per) FAIL("internal: %zu latent frames of a clip", got.size());
    for (const FMap& g : got) {
      const std::vector<uint16_t> z = download<uint16_t>(g.p(), (size_t)g.px() * g.Cp);
      for (int i = 0; i < lh * lw; i++)
        for (int o = 0; o < 48; o++) {
          float v = qb_[o];
          for (int c = 0; c < 48; c++) v += qw_[o * 48 + c] * bf2f(z[(size_t)i * g.Cp + c]);
          m[((size_t)o * T + done) * lh * lw + i] = v;
        }
      done++;
    }
  }
  return m;
}

std::vector<float> H3VideoEncoder::moments(const std::function<const uint8_t*(int)>& frame, int F, int H, int W) {
  if (!loaded()) FAIL("H3 video VAE's encoder is not loaded");
  if ((F != 1 && F % 17 != 5) || H < 32 || W < 32 || H % 16 || W % 16) FAIL("H3 video VAE: %d frames of %d x %d (1 or 17 n + 5 frames, sides multiples of 16)", F, W, H);
  const H3Tiles ty = h3_split_tiles(H), tx = h3_split_tiles(W);
  const int ny = (int)ty.start.size(), nx = (int)tx.start.size(), lh = H / 16, lw = W / 16, Tm = F == 1 ? 1 : (F + 16) / 17 * 5, T = latents_for(F), th = ty.len[0] / 16, tw = tx.len[0] / 16;
  std::vector<std::vector<float>> raw((size_t)ny * nx);
  std::vector<float> m((size_t)48 * T * lh * lw);
  for (int i = 0; i < ny; i++)
    for (int j = 0; j < nx; j++) {
      std::vector<float>& R = raw[(size_t)i * nx + j] = tile(frame, F, W, ty.start[i], tx.start[j], ty.len[i], tx.len[j]);
      // blended against the neighbours as they came out (the released result has it so), then the part that is this tile's
      const float *U = i ? raw[(size_t)(i - 1) * nx + j].data() : nullptr, *L = j ? raw[(size_t)i * nx + j - 1].data() : nullptr;
      const int Ey = i ? ty.ov[i - 1] / 16 : 0, Ex = j ? tx.ov[j - 1] / 16 : 0, yn = i + 1 < ny ? th - ty.ov[i] / 16 : th, xn = j + 1 < nx ? tw - tx.ov[j] / 16 : tw;
      for (int c = 0; c < 48; c++)
        for (int t = 0; t < T; t++) {
          const size_t b = ((size_t)c * Tm + t) * th * tw;
          for (int y = 0; y < yn; y++)
            for (int x = 0; x < xn; x++) {
              float v = R[b + (size_t)y * tw + x];
              if (y < Ey) v = U[b + (size_t)(th - Ey + y) * tw + x] * (1.f - (float)y / Ey) + v * ((float)y / Ey);
              if (x < Ex) v = L[b + (size_t)y * tw + tw - Ex + x] * (1.f - (float)x / Ex) + v * ((float)x / Ex);
              m[(((size_t)c * T + t) * lh + ty.start[i] / 16 + y) * lw + tx.start[j] / 16 + x] = v;
            }
        }
      if (i) raw[(size_t)(i - 1) * nx + j].clear();
    }
  if (const char* dd = getenv("KORAT_DUMP_DIR"))
    if (FILE* f = fopen(strf("%s/h3_moments.f32", dd).c_str(), "wb")) fwrite(m.data(), 4, m.size(), f), fclose(f);
  return m;
}

std::vector<float> H3VideoEncoder::mode(const std::function<const uint8_t*(int)>& frame, int F, int H, int W, const std::function<const uint8_t*(int)>& holes) {
  holes_ = holes;
  std::vector<float> m = moments(frame, F, H, W);
  holes_ = nullptr;
  const size_t n = m.size() / 48;
  m.resize(24 * n);
  for (int c = 0; c < 24; c++)
    for (size_t i = 0; i < n; i++) m[c * n + i] = (m[c * n + i] - mean_[c]) / std_[c];
  return m;
}

std::vector<float> H3VideoEncoder::encode(const std::function<const uint8_t*(int)>& frame, int F, int H, int W) {
  const std::vector<float> m = moments(frame, F, H, W);
  // the posterior under its own seed, as fp16, normalised
  const size_t n = (size_t)latents_for(F) * (H / 16) * (W / 16);
  const std::vector<float> e = torch_randn(42, 24 * n);
  std::vector<float> z(24 * n);
  for (int c = 0; c < 24; c++)
    for (size_t i = 0; i < n; i++) {
      const float lv = std::clamp(m[(24 + c) * n + i], -30.f, 20.f);
      const float v = m[c * n + i] + std::exp(0.5f * lv) * e[c * n + i];
      z[c * n + i] = ((float)(_Float16)v - mean_[c]) / std_[c];
    }
  return z;
}

}  // namespace korat
