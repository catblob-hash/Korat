#include "models/ltx_vae.h"
#include "runtime/ops.h"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <numeric>

namespace korat {

// ---------------- names ----------------
bool LtxVideoVAE::is_ltx_vae(const SafeTensors& st) {
  for (const char* p : {"", "vae."})
    if (st.has(std::string(p) + "encoder.down_blocks.0.res_blocks.0.conv1.conv.weight") || st.has(std::string(p) + "encoder.down_blocks.0.resnets.0.conv1.conv.weight") ||
        st.has(std::string(p) + "decoder.up_blocks.1.conv.conv.weight") || st.has(std::string(p) + "decoder.up_blocks.0.upsamplers.0.conv.conv.weight"))
      return true;
  return false;
}
// "<encoder|decoder>.<n>.<rest>" of the original file's flat list of blocks (residual ones at even places) -> the name in this file
std::string LtxVideoVAE::name(const std::string& f) const {
  const size_t a = f.find('.'), b = f.find('.', a + 1);
  const std::string part = f.substr(0, a), rest = f.substr(b + 1);
  const int n = atoi(f.c_str() + a + 1);
  const bool enc = part == "encoder";
  if (!diffusers_) return pre_ + part + (enc ? ".down_blocks." : ".up_blocks.") + std::to_string(n) + "." + (n % 2 ? "conv." : "res_blocks.") + rest;
  std::string s = pre_ + part + ".";
  if (enc) {
    if (n % 2) s += strf("down_blocks.%d.downsamplers.0.conv.", n / 2);
    else s += n == 2 * levels_ ? std::string("mid_block.resnets.") : strf("down_blocks.%d.resnets.", n / 2);
  } else {
    s += n == 0 ? "mid_block.resnets." : n % 2 ? strf("up_blocks.%d.upsamplers.0.conv.", n / 2) : strf("up_blocks.%d.resnets.", n / 2 - 1);
  }
  return s + rest;
}

// ---------------- load ----------------
// [Co][Ci][3][3][3], its output rows `rows` -> [Co_p][9][3 Ci_p]
LtxVideoVAE::Conv3 LtxVideoVAE::load3(const SafeTensors& st, const std::string& n, const std::vector<int>& rows) {
  const TInfo& t = st.info(n + ".weight");
  if (t.shape.size() != 5 || t.shape[2] != 3 || t.shape[3] != 3 || t.shape[4] != 3) FAIL("%s: unexpected convolution", n.c_str());
  const int Co = (int)t.shape[0], Ci = (int)t.shape[1];
  std::vector<int> r = rows;
  if (r.empty()) {
    r.resize(Co);
    std::iota(r.begin(), r.end(), 0);
  }
  Conv3 c;
  c.cin = Ci;
  c.cin_p = pad32(Ci);
  c.c.cout = (int)r.size();
  c.c.cout_p = pad32(c.c.cout);
  c.c.cin = c.c.cin_p = 3 * c.cin_p;
  c.c.k = 3;
  const std::vector<float> w = st.to_f32(n + ".weight"), bb = st.to_f32(n + ".bias");
  conv_weights(c.c, false, [&](int o, uint16_t* d) {
    for (int tp = 0; tp < 9; tp++)
      for (int dt = 0; dt < 3; dt++, d += c.cin_p)
        for (int i = 0; i < Ci; i++) d[i] = f2bf(w[(((size_t)r[o] * Ci + i) * 3 + dt) * 9 + tp]);
  }, n);
  std::vector<float> b(c.c.cout_p, 0.f);
  for (int o = 0; o < c.c.cout; o++) b[o] = bb[r[o]];
  c.c.b = upload(b, false);
  bytes_ += c.c.w.size() + c.c.wf.size() + c.c.wz.size() + c.c.b.size();
  return c;
}

void LtxVideoVAE::load(const std::string& path, bool encoder, bool decoder) {
  if (serves(path) && enc_ >= encoder && dec_ >= decoder) return;
  unload();
  free_ = sched::free_rounding();
  Timer tm;
  SafeTensors st(path);
  if (!is_ltx_vae(st)) FAIL("%s is not an LTX-2 video VAE", path.c_str());
  pre_ = st.has("vae.per_channel_statistics.mean-of-means") || st.has("vae.encoder.conv_in.conv.weight") || st.has("vae.decoder.conv_in.conv.weight") ? "vae." : "";
  diffusers_ = st.has(pre_ + "latents_mean") || st.has(pre_ + "encoder.mid_block.resnets.0.conv1.conv.weight") || st.has(pre_ + "decoder.mid_block.resnets.0.conv1.conv.weight");
  mean_ = st.to_f32(pre_ + (diffusers_ ? "latents_mean" : "per_channel_statistics.mean-of-means"));
  std_ = st.to_f32(pre_ + (diffusers_ ? "latents_std" : "per_channel_statistics.std-of-means"));
  if (mean_.size() != ZC || std_.size() != ZC) FAIL("%s: unexpected latent statistics", path.c_str());
  auto shape = [&](const std::string& n, int i) { return (int)st.info(n + ".weight").shape[i]; };
  auto res_at = [&](const std::string& part, int n) {
    std::vector<Res> v;
    for (int j = 0; st.has(name(strf("%s.%d.%d.conv1.conv.weight", part.c_str(), n, j))); j++) {
      const std::string p = name(strf("%s.%d.%d.", part.c_str(), n, j));
      if (st.has(p + "conv_shortcut.weight") || shape(p + "conv1.conv", 0) != shape(p + "conv1.conv", 1)) FAIL("%s: a residual block that changes its width (LTX-2.0's decoder?)", path.c_str());
      v.push_back({load3(st, p + "conv1.conv", {}), load3(st, p + "conv2.conv", {})});
    }
    return v;
  };
  // the stride of a change of size from the channels around it: all three axes, space, time
  auto stride = [&](int prod, Move& m) {
    m.st = prod == 8 || prod == 2 ? 2 : 1;
    m.ss = prod == 8 || prod == 4 ? 2 : 1;
    if (prod != 8 && prod != 4 && prod != 2) FAIL("%s: unexpected change of size", path.c_str());
  };
  if (encoder) {
    int last = 0;
    while (st.has(diffusers_ ? pre_ + strf("encoder.down_blocks.%d.resnets.0.conv1.conv.weight", last) : pre_ + strf("encoder.down_blocks.%d.res_blocks.0.conv1.conv.weight", 2 * last))) last++;
    levels_ = diffusers_ ? last : last - 1;  // (changes of size)
  }
  std::vector<WinoConv> wc;
  for (const bool enc : {true, false}) {
    if (!(enc ? encoder : decoder)) continue;
    const char* part = enc ? "encoder" : "decoder";
    const size_t first = wc.size();
    double s = 1.;  // (the decoder: in its smallest map, and put right behind it)
    wc.push_back({pre_ + part + ".conv_in.conv", s});
    for (int i = 0; i <= (enc ? levels_ : 4); i++) {
      const std::string m = name(strf("%s.%d.conv", part, enc ? 2 * i + 1 : 2 * i - 1));
      const std::string a = strf("%s.%d.0.conv1.conv", part, 2 * i), b = strf("%s.%d.0.conv1.conv", part, 2 * i + 2);
      if (!enc && i) {  // (it runs in front of the change: its channels become pixels)
        wc.push_back({m, s});
        if (st.has(m + ".weight") && st.has(name(a) + ".weight")) s *= (double)shape(m, 0) / shape(name(a), 1);
      }
      for (int j = 0; st.has(name(strf("%s.%d.%d.conv1.conv", part, 2 * i, j)) + ".weight"); j++)
        for (int c = 1; c <= 2; c++) wc.push_back({name(strf("%s.%d.%d.conv%d.conv", part, 2 * i, j, c)), s});
      if (enc && i < levels_) {
        wc.push_back({m, s});
        if (st.has(m + ".weight") && st.has(name(b) + ".weight")) s *= (double)shape(m, 0) / shape(name(b), 1);
      }
    }
    wc.push_back({pre_ + part + ".conv_out.conv", s});
    if (!enc) for (size_t k = first; k < wc.size(); k++) wc[k].share /= s;
  }
  const WinoWeights wino(free_, "wino_v", st, 3, wc);
  int widest = 0;
  if (encoder) {
    e_in_ = load3(st, pre_ + "encoder.conv_in.conv", {});
    for (int i = 0; i <= levels_; i++) {
      Level L;
      L.res = res_at("encoder", 2 * i);
      if (L.res.empty()) FAIL("%s: encoder block %d is missing", path.c_str(), 2 * i);
      if (i < levels_) {
        const std::string n = name(strf("encoder.%d.conv", 2 * i + 1));
        const std::string next = name(strf("encoder.%d.0.conv1.conv", 2 * i + 2));
        L.move = std::make_unique<Move>();
        L.move->c.push_back(load3(st, n, {}));
        L.move->cin = shape(n, 1);
        L.move->cout = shape(next, 1);
        stride(L.move->cout / shape(n, 0), *L.move);
      }
      widest = std::max(widest, L.res[0].c1.cin);
      e_.push_back(std::move(L));
    }
    e_out_ = load3(st, pre_ + "encoder.conv_out.conv", {});
  }
  if (decoder) {
    if (st.has(diffusers_ ? pre_ + "decoder.up_blocks.3.upsamplers.0.conv.conv.weight" : pre_ + "decoder.up_blocks.7.conv.conv.weight") == false)
      FAIL("%s: only the decoder of LTX-2.3 and 2.5 is supported (four changes of size)", path.c_str());
    d_in_ = load3(st, pre_ + "decoder.conv_in.conv", {});
    for (int i = 0; i <= 4; i++) {
      Level L;
      if (i) {
        const std::string n = name(strf("decoder.%d.conv", 2 * i - 1));
        L.move = std::make_unique<Move>();
        Move& m = *L.move;
        m.cin = shape(n, 1);
        m.cout = shape(name(strf("decoder.%d.0.conv1.conv", 2 * i)), 1);
        const int all = shape(n, 0);
        stride(all / m.cout, m);
        // channel ((c st + t) ss + y) ss + x of the convolution is pixel (y, x) of frame t: a convolution a frame, its rows as depth_to_space
        // has them, (y ss + x) cout + c
        for (int t = 0; t < m.st; t++) {
          std::vector<int> r;
          for (int q = 0; q < m.ss * m.ss; q++)
            for (int c = 0; c < m.cout; c++) r.push_back((c * m.st + t) * m.ss * m.ss + q);
          m.c.push_back(load3(st, n, r));
        }
      }
      L.res = res_at("decoder", 2 * i);
      if (L.res.empty()) FAIL("%s: decoder block %d is missing", path.c_str(), 2 * i);
      widest = std::max(widest, L.res[0].c1.cin);
      d_.push_back(std::move(L));
    }
    d_out_ = load3(st, pre_ + "decoder.conv_out.conv", {});
  }
  ones_ = upload(std::vector<float>(pad32(widest), 1.f), false);
  sync();
  path_ = path;
  enc_ = encoder;
  dec_ = decoder;
  loaded_ = true;
  LOGI("LTX video VAE loaded from %s: %s%s%s, %.2f GiB, %.0f ms", path.c_str(), encoder ? "encoder" : "", encoder && decoder ? " + " : "", decoder ? "decoder" : "",
       bytes_ / 1073741824.0, tm.ms());
}

void LtxVideoVAE::unload() {
  sync();
  e_.clear();
  d_.clear();
  for (Conv3* c : {&e_in_, &e_out_, &d_in_, &d_out_}) *c = Conv3();
  ones_.reset();
  loaded_ = enc_ = dec_ = false;
  bytes_ = 0;
  path_.clear();
}

// ---------------- a frame at a time ----------------
using Img = LtxVideoVAE::Img;
namespace {
Img make(int H, int W, int C, int Cp) {
  Img y;
  y.H = H; y.W = W; y.C = C; y.Cp = Cp;
  y.b = std::make_shared<DBuf>((size_t)H * W * Cp * 2);
  return y;
}
// what a convolution writes: its result, that with the norm and SiLU of the next one, or both
struct Out { Img raw, act; };

// one frame of a 3 x 3 x 3 convolution over the frames a, b, c (+ resid); ones: also its norm + SiLU, `raw` false: only that
Out conv3(const LtxVideoVAE::Conv3& k, const Img& a, const Img& b, const Img& c, const Img* resid, const float* ones, bool raw) {
  if (b.Cp != k.cin_p) FAIL("LTX VAE: %d channels where a convolution reads %d", b.Cp, k.cin_p);
  Out o;
  kern::ConvParams p{};
  p.H = p.Ho = b.H; p.W = p.Wo = b.W; p.Cin = 3 * k.cin_p; p.frames = 3;
  p.in = a.p(); p.more[0] = b.p(); p.more[1] = c.p();
  p.w = k.c.w.as<bf16_t>(); p.wf = k.c.wf.as<bf16_t>(); p.wz = k.c.wz.as<uint16_t>(); p.Cout = k.c.cout_p; p.kh = p.kw = 3; p.stride = 1; p.pad_t = p.pad_l = 1;
  p.bias = k.c.b.as<float>();
  p.resid = resid ? resid->p() : nullptr;
  DBuf stk;
  if (!sched::conv_takes(p)) {
    stk = DBuf((size_t)3 * b.px() * b.Cp * 2);
    kern::VaeStack s;
    s.src[0] = a.p(); s.src[1] = b.p(); s.src[2] = c.p();
    s.T = 1; s.stride = 1; s.taps = 3; s.P = b.px(); s.Cp = b.Cp; s.out = stk.as<bf16_t>();
    kern::vae_stack(s, st_main());
    p.in = stk.as<bf16_t>(); p.more[0] = p.more[1] = nullptr; p.frames = 1;
  }
  if (ones) o.act = make(b.H, b.W, k.c.cout, k.c.cout_p);
  if (raw || !ones) o.raw = make(b.H, b.W, k.c.cout, k.c.cout_p);
  p.out = o.raw ? o.raw.p() : nullptr;
  if (!ones) {
    rt::conv2d(p, st_main());
    return o;
  }
  bf16_t* r = p.out;
  if (rt::conv_norm(p, ones, k.c.cout, r)) {
    p.out = o.act.p();
    rt::conv2d(p, st_main());
    return o;
  }
  DBuf t;
  if (!r) {
    t = DBuf((size_t)b.px() * k.c.cout_p * 2);
    p.out = t.as<bf16_t>();
  }
  rt::conv2d(p, st_main());
  kern::vae_norm(p.out, (int)b.px(), k.c.cout, k.c.cout_p, ones, true, o.act.p(), st_main());
  return o;
}
Img normed(const Img& x, const float* ones) {
  Img y = make(x.H, x.W, x.C, x.Cp);
  kern::vae_norm(x.p(), (int)x.px(), x.C, x.Cp, ones, true, y.p(), st_main());
  return y;
}
}  // namespace

// A step of the network: takes a frame's result (act: with norm and SiLU, where whoever made it could do that as well), hands its own on
struct LtxVideoVAE::Node {
  const float* ones = nullptr;
  Node* next = nullptr;
  bool wants_act = false;  // reads x normed (Res, the last convolution)
  virtual ~Node() = default;
  virtual void push(Img x, Img act) = 0;
  virtual void end() = 0;
  void out(Out o) { next->push(std::move(o.raw), std::move(o.act)); }
};
namespace {
// the frames around a convolution's: f(before, this, after) for every frame, causal: (two before, before, this)
struct Window {
  bool causal;
  Img a, b;
  template <class F> void push(Img x, F&& f) {
    if (causal) {
      if (!b) a = b = x;
      f(a, b, x);
      a = b;
      b = std::move(x);
      return;
    }
    if (b) {
      f(a, b, x);
      a = b;
    } else {
      a = x;
    }
    b = std::move(x);
  }
  template <class F> void end(F&& f) {
    if (!causal && b) f(a, b, b);
    a = b = Img();
  }
};
}  // namespace

struct ConvNode : LtxVideoVAE::Node {
  const LtxVideoVAE::Conv3& k;
  bool act;  // behind a norm and SiLU
  Window w;
  ConvNode(const LtxVideoVAE::Conv3& k_, bool act_, bool causal) : k(k_), act(act_), w{causal, {}, {}} { wants_act = act_; }
  void one(const Img& a, const Img& b, const Img& c) {
    const bool n = next && next->wants_act;
    out(conv3(k, a, b, c, nullptr, n ? ones : nullptr, true));
  }
  void push(Img x, Img a) override {
    if (act && !a) a = normed(x, ones);
    w.push(act ? std::move(a) : std::move(x), [&](auto& p, auto& q, auto& r) { one(p, q, r); });
  }
  void end() override {
    w.end([&](auto& p, auto& q, auto& r) { one(p, q, r); });
    next->end();
  }
};
struct ResNode : LtxVideoVAE::Node {
  const LtxVideoVAE::Res& r;
  Window w1, w2;
  std::vector<Img> xs;  // the frames whose results are still to come
  ResNode(const LtxVideoVAE::Res& r_, bool causal) : r(r_), w1{causal, {}, {}}, w2{causal, {}, {}} { wants_act = true; }
  void second(const Img& a, const Img& b, const Img& c) {
    const Img x = std::move(xs.front());
    xs.erase(xs.begin());
    out(conv3(r.c2, a, b, c, &x, next->wants_act ? ones : nullptr, true));
  }
  void first(const Img& a, const Img& b, const Img& c) {
    w2.push(conv3(r.c1, a, b, c, nullptr, ones, false).act, [&](auto& p, auto& q, auto& s) { second(p, q, s); });
  }
  void push(Img x, Img a) override {
    if (!a) a = normed(x, ones);
    xs.push_back(std::move(x));
    w1.push(std::move(a), [&](auto& p, auto& q, auto& s) { first(p, q, s); });
  }
  void end() override {
    w1.end([&](auto& p, auto& q, auto& s) { first(p, q, s); });
    w2.end([&](auto& p, auto& q, auto& s) { second(p, q, s); });
    next->end();
  }
};
// a convolution to st frames of ss x ss pixels each; the clip's first of them is dropped
struct UpNode : LtxVideoVAE::Node {
  const LtxVideoVAE::Move& m;
  Window w{false, {}, {}};
  bool begun = false;
  explicit UpNode(const LtxVideoVAE::Move& m_) : m(m_) {}
  void one(const Img& a, const Img& b, const Img& c) {
    for (int t = 0; t < m.st; t++) {
      if (!begun && t < m.st - 1) continue;
      const LtxVideoVAE::Conv3& k = m.c[t];
      if (m.ss == 1) {
        out(conv3(k, a, b, c, nullptr, next->wants_act ? ones : nullptr, true));
        continue;
      }
      Out o;
      o.raw = make(b.H * m.ss, b.W * m.ss, m.cout, pad32(m.cout));
      kern::ConvParams p{};
      p.H = p.Ho = b.H; p.W = p.Wo = b.W; p.Cin = 3 * k.cin_p; p.frames = 3;
      p.in = a.p(); p.more[0] = b.p(); p.more[1] = c.p();
      p.w = k.c.w.as<bf16_t>(); p.wf = k.c.wf.as<bf16_t>(); p.wz = k.c.wz.as<uint16_t>(); p.Cout = k.c.cout_p; p.kh = p.kw = 3; p.stride = 1; p.pad_t = p.pad_l = 1;
      p.bias = k.c.b.as<float>();
      kern::D2SArgs d;
      d.H = b.H; d.W = b.W; d.C = m.cout; d.r = m.ss; d.y = o.raw.p(); d.Cp = o.raw.Cp;
      if (sched::conv_takes(p) && rt::conv_d2s(p, d)) {
        rt::conv2d(p, st_main());
      } else {
        const Img y = conv3(k, a, b, c, nullptr, nullptr, true).raw;
        d.x = y.p(); d.ldx = y.Cp;
        rt::depth_to_space(d, st_main());
      }
      out(std::move(o));
    }
    begun = true;
  }
  void push(Img x, Img) override {
    w.push(std::move(x), [&](auto& p, auto& q, auto& s) { one(p, q, s); });
  }
  void end() override {
    w.end([&](auto& p, auto& q, auto& s) { one(p, q, s); });
    next->end();
  }
};
// st frames of ss x ss pixels into one: of the convolution's channels, plus the frames' own in groups averaged down to as many. The first frame comes st times
struct DownNode : LtxVideoVAE::Node {
  const LtxVideoVAE::Move& m;
  Window w{true, {}, {}};
  std::vector<Img> xs, ys;
  explicit DownNode(const LtxVideoVAE::Move& m_) : m(m_) {}
  Img fold(const std::vector<Img>& f) {  // channel ((c st + t) ss + y) ss + x, groups of neighbours averaged
    const Img& a = f[0];
    Img o = make(a.H / m.ss, a.W / m.ss, m.cout, pad32(m.cout));
    DBuf t;
    const bf16_t* s = a.p();
    if (m.st > 1) {
      const size_t n = (size_t)a.px() * a.Cp * 2;
      t = DBuf(n * m.st);
      for (int i = 0; i < m.st; i++) HIP_CHECK(hipMemcpyAsync(t.as<uint8_t>() + i * n, f[i].p(), n, hipMemcpyDeviceToDevice, st_main()));
      s = t.as<bf16_t>();
    }
    kern::vae_avgdown_t(s, m.st, a.H, a.W, a.C, a.Cp, m.cout, o.Cp, m.st, m.ss, o.p(), st_main());
    return o;
  }
  void push(Img x, Img) override {
    const bool first = !w.b;
    for (int i = first ? 1 - m.st : 0; i <= 0; i++) {
      xs.push_back(x);
      w.push(x, [&](auto& a, auto& b, auto& c) { ys.push_back(conv3(m.c[0], a, b, c, nullptr, nullptr, true).raw); });
      if ((int)xs.size() < m.st) continue;
      Out o;
      o.raw = fold(ys);
      const Img r = fold(xs);
      kern::add_bf16(o.raw.p(), r.p(), o.raw.p(), o.raw.px() * o.raw.Cp, st_main());
      xs.clear();
      ys.clear();
      out(std::move(o));
    }
  }
  void end() override {
    if (!xs.empty()) FAIL("LTX VAE: a clip of this many frames cannot be halved in time");
    next->end();
  }
};
struct Sink : LtxVideoVAE::Node {
  std::function<void(const Img&)> f;
  void push(Img x, Img) override { f(x); }
  void end() override {}
};

namespace {
struct Net {
  std::vector<std::unique_ptr<LtxVideoVAE::Node>> n;
  const float* ones;
  template <class T, class... A> void add(A&&... a) {
    n.push_back(std::make_unique<T>(std::forward<A>(a)...));
    n.back()->ones = ones;
    if (n.size() > 1) n[n.size() - 2]->next = n.back().get();
  }
};
}  // namespace

std::vector<float> LtxVideoVAE::encode(const std::function<const float*(int)>& frame, int T, int H, int W) {
  if (!enc_) FAIL("the video VAE's encoder is not loaded");
  if (T < 1 || (T - 1) % TIME || H % SPACE || W % SPACE || H <= 0 || W <= 0) FAIL("LTX VAE: %d frames of %d x %d (1 + 8 k frames, sides multiples of 32)", T, W, H);
  Net net{{}, ones_.as<float>()};
  net.add<ConvNode>(e_in_, false, true);
  for (auto& L : e_) {
    for (auto& r : L.res) net.add<ResNode>(r, true);
    if (L.move) net.add<DownNode>(*L.move);
  }
  net.add<ConvNode>(e_out_, true, true);
  const int h = H / SPACE, w = W / SPACE, f = 1 + (T - 1) / TIME;
  std::vector<float> lat;
  lat.reserve((size_t)f * h * w * ZC);
  net.add<Sink>();
  static_cast<Sink&>(*net.n.back()).f = [&](const Img& y) {
    const auto v = download<uint16_t>(y.p(), y.px() * y.Cp);
    for (int64_t p = 0; p < y.px(); p++)
      for (int c = 0; c < ZC; c++) lat.push_back((bf2f(v[p * y.Cp + c]) - mean_[c]) / std_[c]);
  };
  const int h4 = H / 4, w4 = W / 4;
  for (int t = 0; t < T; t++) {
    const float* s = frame(t);
    std::vector<uint16_t> hb((size_t)h4 * w4 * 64, 0);
    for (int y = 0; y < H; y++)
      for (int x = 0; x < W; x++)
        for (int c = 0; c < 3; c++) hb[((size_t)(y / 4) * w4 + x / 4) * 64 + (c * 4 + x % 4) * 4 + y % 4] = f2bf(s[((size_t)y * W + x) * 3 + c]);
    Img i = make(h4, w4, 48, 64);
    h2d(i.p(), hb.data(), hb.size() * 2);
    net.n[0]->push(i, {});
  }
  net.n[0]->end();
  if (lat.size() != (size_t)f * h * w * ZC) FAIL("LTX VAE: %zu latent values", lat.size());
  return lat;
}

size_t LtxVideoVAE::decode_bytes(int h, int w) {
  // frames alive at the four sizes (channels x frames; measured: 0.68 GiB at 16 x 24, 3.63 at 34 x 60, 1.11 of the sum): a residual block keeps two frames and two
  // normed ones of each convolution
  return (size_t)h * w * 2 * (1024 * 24 + 4 * 512 * 24 + 16 * 512 * 32 + 16 * 256 * 48 + 64 * 128 * 40) / 6 * 7;
}

void LtxVideoVAE::decode_rgb(const float* lat, int f, int h, int w, const std::function<void(const uint8_t*, int)>& on_frames, std::vector<float>* values) {
  if (!dec_) FAIL("the video VAE's decoder is not loaded");
  if (f < 1 || h < 1 || w < 1) FAIL("empty latents");
  Net net{{}, ones_.as<float>()};
  net.add<ConvNode>(d_in_, false, false);
  for (auto& L : d_) {
    if (L.move) net.add<UpNode>(*L.move);
    for (auto& r : L.res) net.add<ResNode>(r, false);
  }
  net.add<ConvNode>(d_out_, true, false);
  net.add<Sink>();
  const int T = 1 + (f - 1) * TIME;
  const size_t fpx = (size_t)h * w * SPACE * SPACE * 3;
  constexpr int kRing = 8;  // frames on their way out
  PinnedStage::Use host(stage_, kRing * fpx, st_main());
  struct Ev {
    hipEvent_t e = nullptr;
    Ev() { HIP_CHECK(hipEventCreate(&e)); }
    ~Ev() { if (e) (void)hipEventDestroy(e); }
  } ready[kRing];
  int made = 0, given = 0;
  auto give = [&] {
    HIP_CHECK(hipEventSynchronize(ready[given % kRing].e));
    on_frames(host.get() + (given % kRing) * fpx, 1);
    given++;
  };
  DBuf px(fpx);
  if (values) values->clear();
  static_cast<Sink&>(*net.n.back()).f = [&](const Img& y) {
    if ((size_t)y.px() * 16 * 3 != fpx) FAIL("LTX VAE: a frame of %d x %d patches", y.W, y.H);
    if (made - given == kRing) give();
    kern::vae_rgb(y.p(), 1, y.H, y.W, y.Cp, 4, px.get(), false, st_main());
    HIP_CHECK(hipMemcpyAsync(host.get() + (made % kRing) * fpx, px.get(), fpx, hipMemcpyDeviceToHost, st_main()));
    HIP_CHECK(hipEventRecord(ready[made % kRing].e, st_main()));
    made++;
    if (values || on_values) {
      DBuf v(fpx * 4);
      kern::vae_rgb(y.p(), 1, y.H, y.W, y.Cp, 4, v.get(), true, st_main());
      const auto o = download<float>(v.get(), fpx);
      if (values) values->insert(values->end(), o.begin(), o.end());
      if (on_values) on_values(o.data(), 1);
    }
  };
  std::vector<uint16_t> zb((size_t)h * w * ZC);
  for (int i = 0; i < f; i++) {
    const float* s = lat + (size_t)i * h * w * ZC;
    for (size_t p = 0; p < (size_t)h * w; p++)
      for (int c = 0; c < ZC; c++) zb[p * ZC + c] = f2bf(s[p * ZC + c] * std_[c] + mean_[c]);
    Img z = make(h, w, ZC, ZC);
    h2d(z.p(), zb.data(), zb.size() * 2);
    net.n[0]->push(z, {});
  }
  net.n[0]->end();
  while (given < made) give();
  if (made != T) FAIL("LTX VAE: %d frames where %d were to come", made, T);
}

}  // namespace korat
