// The Wan2.1 video VAE, see wan_video_vae.h.
#include "models/wan_video_vae.h"
#include "models/bands.h"
#include "models/wan_names.h"
#include "models/vae.h"
#include "runtime/ops.h"
#include <algorithm>
#include <cmath>
#include <cstring>

namespace korat {

namespace {
inline float bfr(float v) { return bf2f(f2bf(v)); }
}  // namespace

bool WanVideoVAE::is_wan21(const SafeTensors& st) {
  const TInfo* t = st.find("encoder.conv1.weight");
  return t && t->shape.size() == 5 && t->shape[1] == 3 && st.has("encoder.downsamples.0.residual.0.gamma") && st.has("decoder.upsamples.0.residual.0.gamma");
}

// [Co][Ci][kt][kh][kw] (or [Co][Ci][kh][kw]) rows [r0, r0 + nr) -> [Co_p][kh * kw][kt * Ci_p] bf16 (the kt frames a
// causal kernel meets side by side), fp32 bias
WanVideoVAE::TConv WanVideoVAE::load_tconv(const SafeTensors& st, const std::string& name, int r0, int nr, bool linear, int stride) {
  const TInfo& t = st.info(name + ".weight");
  if (t.shape.size() != 4 && t.shape.size() != 5) FAIL("%s: unexpected convolution weight", name.c_str());
  const int Co = (int)t.shape[0], Ci = (int)t.shape[1];
  const int kt = t.shape.size() == 5 ? (int)t.shape[2] : 1;
  const int kh = (int)t.shape[t.shape.size() - 2], kw = (int)t.shape.back();
  if (kh != kw) FAIL("%s: non-square kernel", name.c_str());
  if (nr < 0) nr = Co - r0;
  TConv c;
  c.kt = kt;
  c.cin = Ci;
  c.cin_p = pad32(Ci);
  c.c.cout = nr;
  c.c.cout_p = pad32(nr);
  c.c.cin = c.c.cin_p = kt * c.cin_p;
  c.c.k = kh;
  c.c.stride = stride;
  const int taps = kh * kw;
  const std::vector<float> w = st.to_f32(name + ".weight");
  conv_weights(c.c, linear, [&](int o, uint16_t* d) {
    for (int tp = 0; tp < taps; tp++)
      for (int dt = 0; dt < kt; dt++, d += c.cin_p)
        for (int i = 0; i < Ci; i++) d[i] = f2bf(w[(((size_t)(r0 + o) * Ci + i) * kt + dt) * taps + tp]);
  }, name);
  std::vector<float> b(c.c.cout_p, 0.f);
  if (st.has(name + ".bias")) {
    const std::vector<float> bb = st.to_f32(name + ".bias");
    for (int o = 0; o < nr; o++) b[o] = bfr(bb[r0 + o]);  // the bf16 module's bias
  }
  c.c.b = upload(b, false);
  bytes_ += c.c.w.size() + c.c.wf.size() + c.c.wz.size() + c.c.wt.size() + c.c.b.size();
  return c;
}

Conv WanVideoVAE::load_c(const SafeTensors& st, const std::string& name, bool linear, int stride) {
  TConv c = load_tconv(st, name, 0, -1, linear, stride);
  if (c.kt != 1) FAIL("%s: temporal kernel where a 2D one was expected", name.c_str());
  return std::move(c.c);
}

DBuf WanVideoVAE::vec(const SafeTensors& st, const std::string& name, int pad) {
  std::vector<float> v = st.to_f32(name);
  for (auto& x : v) x = bfr(x);
  v.resize(std::max<size_t>(v.size(), (size_t)pad), 0.f);
  bytes_ += v.size() * 4;
  return upload(v, false);
}

WanVideoVAE::Res WanVideoVAE::load_res(const SafeTensors& st, const std::string& p, int& nst) {
  Res r;
  r.c1 = load_tconv(st, p + ".residual.2");
  r.c2 = load_tconv(st, p + ".residual.6");
  r.cin = r.c1.cin;
  r.cout = r.c1.c.cout;
  r.g1 = vec(st, p + ".residual.0.gamma", pad32(r.cin));
  r.g2 = vec(st, p + ".residual.3.gamma", pad32(r.cout));
  if (st.has(p + ".shortcut.weight")) {
    r.sc = load_c(st, p + ".shortcut");
    r.has_sc = true;
  }
  r.s1 = nst++;
  r.s2 = nst++;
  return r;
}

WanVideoVAE::Attn WanVideoVAE::load_attn(const SafeTensors& st, const std::string& p) {
  Attn a;
  auto mk = [&](const std::string& name) {
    return conv_linear(load_c(st, name, true));
  };
  a.qkv = mk(p + ".to_qkv");
  a.proj = mk(p + ".proj");
  a.c = a.proj.N;
  a.g = vec(st, p + ".norm.gamma", pad32(a.c));
  return a;
}

// Flat lists, the residual blocks of a level and then its resample
void WanVideoVAE::load21(const SafeTensors& st, int& nst, int& ncache, bool encoder) {
  const std::string b = encoder ? "encoder.downsamples." : "decoder.upsamples.";
  for (int i = 0; st.has(b + strf("%d.residual.0.gamma", i));) {
    std::vector<Res> res;
    for (; st.has(b + strf("%d.residual.0.gamma", i)); i++) res.push_back(load_res(st, b + strf("%d", i), nst));
    const bool rs = st.has(b + strf("%d.resample.1.weight", i)), tc = rs && st.has(b + strf("%d.time_conv.weight", i));
    if (encoder) {
      Down L;
      L.down = rs;
      L.tdown = tc;
      if (rs) L.rs = load_c(st, b + strf("%d.resample.1", i), false, 2);
      if (tc) {
        L.tc = load_tconv(st, b + strf("%d.time_conv", i)).c;
        L.cache = ncache++;
      }
      L.res = std::move(res);
      e_down.push_back(std::move(L));
    } else {
      Up L;
      L.up = rs;
      L.tup = tc;
      if (rs) L.rs = load_c(st, b + strf("%d.resample.1", i));
      if (tc) {
        const int C = (int)st.info(b + strf("%d.time_conv.weight", i)).shape[0] / 2;
        L.tc0 = load_tconv(st, b + strf("%d.time_conv", i), 0, C).c;
        L.tc1 = load_tconv(st, b + strf("%d.time_conv", i), C, C).c;
        L.ts = nst++;
      }
      L.res = std::move(res);
      L.cout = L.res.back().cout;
      d_up.push_back(std::move(L));
    }
    if (rs) i++;
  }
}

void WanVideoVAE::load(const std::string& vae, bool encoder, bool decoder) {
  if (serves(vae) && enc_ == encoder && dec_ == decoder) return;
  unload();
  free_ = sched::free_rounding();
  Timer tm;
  SafeTensors st(vae);
  wan21_names(st);
  if (!is_wan21(st)) FAIL("%s is not the Wan2.1 video VAE", vae.c_str());
  const WinoWeights wino(free_, "wino_v", st, 3, wan21_convs(st, encoder, decoder, true));
  path_ = vae;
  enc_ = encoder;
  dec_ = decoder;
  if (encoder) {
    int nst = 0, ncache = 0;
    e_conv1 = load_tconv(st, "encoder.conv1");
    nst++;  // state 0
    load21(st, nst, ncache, true);
    e_mid0 = load_res(st, "encoder.middle.0", nst);
    e_attn = load_attn(st, "encoder.middle.1");
    e_mid1 = load_res(st, "encoder.middle.2", nst);
    e_head_g = vec(st, "encoder.head.0.gamma", pad32(e_mid1.cout));
    e_head = load_tconv(st, "encoder.head.2");
    nst++;  // head state: e_nst - 1
    e_quant = load_c(st, "conv1");
    e_nst = nst;
    e_ncache = ncache;
  }
  if (decoder) {
    int nst = 0, nts = 0;
    d_pq = load_c(st, "conv2");
    d_conv1 = load_tconv(st, "decoder.conv1");
    nst++;  // state 0
    d_mid0 = load_res(st, "decoder.middle.0", nst);
    d_attn = load_attn(st, "decoder.middle.1");
    d_mid1 = load_res(st, "decoder.middle.2", nst);
    load21(st, nst, nts, false);
    d_head_g = vec(st, "decoder.head.0.gamma", pad32(d_up.back().cout));
    d_head = load_tconv(st, "decoder.head.2");
    nst++;
    d_nst = nst;
  }
  sync();
  loaded_ = true;
  LOGI("Wan2.1 VAE loaded from %s: %s, %.2f GiB, %.0f ms", vae.c_str(), desc().c_str(), bytes_ / 1073741824.0, tm.ms());
}

std::string WanVideoVAE::desc() const {
  std::string s;
  if (enc_) s += "encoder";
  if (dec_) s += std::string(s.empty() ? "" : " + ") + "decoder";
  return s + " (bf16)";
}

void WanVideoVAE::unload() {
  sync();
  e_down.clear();
  d_up.clear();
  for (TConv* c : {&e_conv1, &e_head, &d_conv1, &d_head}) *c = TConv();
  for (Res* r : {&e_mid0, &e_mid1, &d_mid0, &d_mid1}) *r = Res();
  for (Attn* a : {&e_attn, &d_attn}) *a = Attn();
  e_head_g.reset();
  d_head_g.reset();
  for (Conv* c : {&e_quant, &d_pq}) *c = Conv();
  dcd_ = Coder();
  decoding_ = false;
  loaded_ = enc_ = dec_ = false;
  bytes_ = 0;
  path_.clear();
}

// ---------------- building blocks ----------------
WanVideoVAE::Frames WanVideoVAE::make(int T, int H, int W, int C, int Cp) const {
  Frames y;
  y.T = T; y.H = H; y.W = W; y.C = C; y.Cp = Cp;
  y.buf = std::make_shared<DBuf>((size_t)T * H * W * Cp * 2);
  return y;
}

// causal temporal convolution: frame t meets [t - 2, t - 1, t] of [state ; x]; the state keeps the last two
static void state_push(DBuf& prev, int64_t n, const bf16_t* const* frames, int T) {
  bf16_t* p0 = prev.as<bf16_t>();
  bf16_t* p1 = p0 + n;
  if (T >= 2) {
    HIP_CHECK(hipMemcpyAsync(p0, frames[T - 2], n * 2, hipMemcpyDeviceToDevice, st_main()));
    HIP_CHECK(hipMemcpyAsync(p1, frames[T - 1], n * 2, hipMemcpyDeviceToDevice, st_main()));
  } else {
    HIP_CHECK(hipMemcpyAsync(p0, p1, n * 2, hipMemcpyDeviceToDevice, st_main()));
    HIP_CHECK(hipMemcpyAsync(p1, frames[0], n * 2, hipMemcpyDeviceToDevice, st_main()));
  }
}

// The frames of a chunk as a causal convolution reads them, frame t meets [t - 2, t - 1, t] of [state ; chunk]: who makes a frame (the norm
// or the convolution before) writes it to place(t). The last two stay where they are for the next chunk, nothing is copied:
//   Ring   levels with one or two frames a chunk: the state is a ring with room for a chunk more
//   Over   longer chunks: over the state's two, which the chunk's first two frames were the last to read. So the chunk comes in parts,
//          [a, end(a)): written, convolved
//   Swap   ... whole, where the convolution before has written all of it: into two frames' memory that a level's convolutions share (Coder::
//          spare), which then trades places with the state's
//   Copy   the first chunk (one frame) of such a level, or frames that lie somewhere already
struct WanVideoVAE::Feed {
  enum Kind { Ring, Over, Swap, Copy };
  const TConv& c;
  State& s;
  const DBuf* g;  // the norm that makes them
  int T, H, W, Cp, first;
  int64_t n;
  Kind kind = Copy;
  Frames h;       // the first frames
  DBuf* spare = nullptr;
  // the input of c: T frames [H][W][C, padded Cp]; whole: written before any of them is read
  Feed(WanVideoVAE& v, const TConv& c_, const DBuf* g_, Coder& cd, int si, int T_, int H_, int W_, int C, int Cp_, bool whole, const Frames* x = nullptr)
      : c(c_), s(cd.st[si]), g(g_), T(T_), H(H_), W(W_), Cp(Cp_), first(T_), n((int64_t)H_ * W_ * Cp_) {
    if (Cp != c.cin_p) FAIL("wan vae tconv: channel mismatch %d vs %d", Cp, c.cin_p);
    if (c.kt != 1) {
      if (!s.prev || s.P != (int64_t)H * W) {
        s.cap = 2 + (g && cd.tl <= 2 ? cd.tl : 0);
        s.i0 = 0;
        s.prev = DBuf((size_t)s.cap * n * 2, false);
        s.prev.zero();
        s.P = (int64_t)H * W;
      }
      if (s.cap > 2 && T <= s.cap - 2) kind = Ring;
      else if (s.cap > 2) FAIL("wan vae: %d frames where %d were to come", T, s.cap - 2);
      else if (g && T >= 4) kind = whole ? Swap : Over;
      if (kind == Over || kind == Swap) first = T - 2;
      if (kind == Swap) {
        spare = &cd.spare[n];
        if (!*spare) *spare = DBuf((size_t)2 * n * 2, false);
      }
    }
    if (x) h = *x;
    else if (kind != Ring) h = v.make(first, H, W, C, Cp);
  }
  int end(int a) const { return kind == Over && a < first ? first : T; }
  bf16_t* place(int t) const {
    return kind == Ring ? s.at(2 + t, n) : t < first ? h.f(t) : kind == Swap ? spare->as<bf16_t>() + (t - first) * n : s.at(t - first, n);
  }
  // frame t - k, k <= 2, for the convolution of frame t
  const bf16_t* before(int t, int k) const { return t < k ? s.at(2 + t - k, n) : place(t - k); }
  // all of it convolved
  void done() {
    if (kind == Ring) s.i0 = (s.i0 + T) % s.cap;
    else if (kind == Swap) std::swap(s.prev, *spare);
    else if (kind == Copy && c.kt != 1) {
      std::vector<const bf16_t*> f;
      for (int t = 0; t < T; t++) f.push_back(h.f(t));
      state_push(s.prev, n, f.data(), T);
    }
  }
  // its frames [a, b) from x, by a norm of its own
  void fill(const Frames& x, int a, int b) const {
    for (int t = a, m; t < b; t += m) {   // (frames that lie one behind the other at once)
      for (m = 1; t + m < b && place(t + m) == place(t) + m * n; m++) {}
      kern::vae_norm(x.f(t), (int)(m * x.px()), x.C, x.Cp, g->as<float>(), true, place(t), st_main());
    }
  }
};

namespace {
// p; g: its result's channel norm + SiLU -> nout as well, in the same launch where that takes it (p.out: null, only the normed one is wanted)
void conv_normed(kern::ConvParams p, const float* g, int C, bf16_t* nout) {
  if (!g) return rt::conv2d(p, st_main());
  DBuf raw;
  if (rt::conv_norm(p, g, C, p.out)) {
    p.out = nout;
    return rt::conv2d(p, st_main());
  }
  const int64_t P = (int64_t)p.Ho * p.Wo;
  if (!p.out) {
    raw = DBuf((size_t)P * p.Cout * 2);
    p.out = raw.as<bf16_t>();
  }
  rt::conv2d(p, st_main());
  kern::vae_norm(p.out, (int)P, C, p.Cout, g, true, nout, st_main());
}
// two frames of a convolution (one: out1, nout1 null), g: their channel norm + SiLU -> nout0, nout1, the results themselves -> a.out, out1 where these are not null
void pair_normed(kern::ConvPair q, const float* g, int C, bf16_t* nout0, bf16_t* nout1) {
  if (!g) return rt::conv_pair(q, st_main());
  kern::ConvPair n = q;
  n.a.gamma = g; n.a.gC = C; n.a.raw = q.a.out; n.raw1 = q.out1; n.a.out = nout0; n.out1 = nout1;
  if (sched::conv_pair(n).var) return rt::conv_pair(n, st_main());
  const int64_t P = (int64_t)q.a.Ho * q.a.Wo;
  DBuf t0, t1;
  if (!q.a.out) t0 = DBuf((size_t)P * q.a.Cout * 2), q.a.out = t0.as<bf16_t>();
  if (!q.out1 && nout1) t1 = DBuf((size_t)P * q.a.Cout * 2), q.out1 = t1.as<bf16_t>();
  rt::conv_pair(q, st_main());
  kern::vae_norm(q.a.out, (int)P, C, q.a.Cout, g, true, nout0, st_main());
  if (nout1) kern::vae_norm(q.out1, (int)P, C, q.a.Cout, g, true, nout1, st_main());
}
// c over an image [Ho][Wo] norms its result in its own launch (else what it feeds norms a part of the chunk at a time, in less memory)
bool norms(const Conv& c, int frames, bool ups, int Ho, int Wo) {
  if (c.wt) {
    kern::ConvPair q;
    q.w = c.wt.as<uint16_t>();
    q.a.Cin = c.cin_p; q.a.frames = 3; q.a.Cout = c.cout_p; q.a.kh = q.a.kw = c.k; q.a.stride = 1; q.a.pad_t = q.a.pad_l = c.k / 2; q.a.H = q.a.Ho = Ho; q.a.W = q.a.Wo = Wo; q.a.gamma = c.b.as<float>(); q.a.gC = c.cout;
    return sched::conv_pair(q).var != 0;
  }
  if (!c.wf && !c.wz) return false;
  kern::ConvParams p{};
  p.wf = c.wf.as<bf16_t>(); p.wz = c.wz.as<uint16_t>(); p.in = p.out = (bf16_t*)(c.wf ? c.wf.get() : c.wz.get());
  p.Cin = c.cin_p; p.frames = frames; p.Cout = c.cout_p; p.kh = p.kw = c.k; p.stride = 1; p.pad_t = p.pad_l = c.k / 2; p.upsample = ups;
  p.Ho = Ho; p.Wo = Wo; p.H = ups ? Ho / 2 : Ho; p.W = ups ? Wo / 2 : Wo;
  return rt::conv_norm(p, c.b.as<float>(), c.cout, nullptr);
}
// The three frames a causal convolution meets, as its input channels one behind the other: read where they lie, or (the LDS kernel) from
// one image with the channels of all three
struct Meets {
  const bf16_t* f[3];
  int64_t P;
  int Cp;
  DBuf stk;
  void conv(kern::ConvParams p, const float* g = nullptr, int C = 0, bf16_t* nout = nullptr) {
    p.Cin = 3 * Cp; p.in = f[0]; p.more[0] = f[1]; p.more[1] = f[2]; p.frames = 3;
    if (!sched::conv_takes(p)) {
      if (!stk) {
        stk = DBuf((size_t)3 * P * Cp * 2);
        kern::VaeStack a;
        for (int d = 0; d < 3; d++) a.src[d] = f[d];
        a.T = 1; a.stride = 1; a.taps = 3; a.P = P; a.Cp = Cp; a.out = stk.as<bf16_t>();
        kern::vae_stack(a, st_main());
      }
      p.in = stk.as<bf16_t>(); p.more[0] = p.more[1] = nullptr; p.frames = 1;
    }
    conv_normed(p, g, C, nout);
  }
};
}  // namespace

WanVideoVAE::Frames WanVideoVAE::conv(const Frames& x, const Conv& c, int stride, int pad, bool upsample,
                                      const Frames* resid, const Feed* next) {
  if (x.Cp != c.cin_p) FAIL("wan vae conv: channel mismatch %d vs %d", x.Cp, c.cin_p);
  const int Hs = upsample ? 2 * x.H : x.H, Ws = upsample ? 2 * x.W : x.W;
  const int Ho = stride == 2 ? Hs / 2 : Hs + 2 * pad - c.k + 1, Wo = stride == 2 ? Ws / 2 : Ws + 2 * pad - c.k + 1;
  Frames y = make(x.T, Ho, Wo, c.cout, c.cout_p);
  for (int t = 0; t < x.T; t++) {
    kern::ConvParams p{};
    p.in = x.f(t); p.H = x.H; p.W = x.W; p.Cin = x.Cp;
    p.w = c.w.as<bf16_t>(); p.wf = c.wf.as<bf16_t>(); p.wz = c.wz.as<uint16_t>(); p.Cout = c.cout_p; p.kh = c.k; p.kw = c.k;
    p.stride = stride; p.pad_t = pad; p.pad_l = pad; p.upsample = upsample ? 1 : 0;
    p.Ho = Ho; p.Wo = Wo; p.bias = c.b.as<float>();
    p.resid = resid ? resid->f(t) : nullptr;
    p.out = y.f(t);
    if (next) conv_normed(p, next->g->as<float>(), c.cout, next->place(t));
    else rt::conv2d(p, st_main());
  }
  return y;
}

// the convolution of the frames t and t + 1, or of t alone (two false), as tframe has it
void WanVideoVAE::tpair(const Feed& f, int t, bool two, const bf16_t* const* resid, bf16_t* const* out, const DBuf* g, bf16_t* const* nout) {
  const Conv& c = f.c.c;
  const int pad = c.k / 2;
  kern::ConvPair q;
  kern::ConvParams& p = q.a;
  p.H = f.H; p.W = f.W; p.Cin = 3 * f.Cp; p.frames = 3; p.Cout = c.cout_p; p.kh = p.kw = c.k; p.stride = 1; p.pad_t = p.pad_l = pad;
  p.Ho = f.H + 2 * pad - c.k + 1; p.Wo = f.W + 2 * pad - c.k + 1; p.bias = c.b.as<float>();
  p.in = f.before(t, 2); p.more[0] = f.before(t, 1); p.more[1] = f.before(t, 0); q.next = two ? f.before(t + 1, 0) : p.more[1];
  q.w = c.wt.as<uint16_t>();
  p.resid = resid ? resid[0] : nullptr; q.resid1 = resid && two ? resid[1] : nullptr;
  p.out = out ? out[0] : nullptr; q.out1 = out && two ? out[1] : nullptr;
  pair_normed(q, g ? g->as<float>() : nullptr, c.cout, nout ? nout[0] : nullptr, nout && two ? nout[1] : nullptr);
}
// the frames [a, b) of the convolution (+ resid(t)) -> out(t), or null; g: their norm + SiLU -> nout(t)
void WanVideoVAE::tframes(const Feed& f, int a, int b, const std::function<const bf16_t*(int)>& resid, const std::function<bf16_t*(int)>& out, const DBuf* g, const std::function<bf16_t*(int)>& nout) {
  for (int t = a; t < b;) {
    const bool two = f.c.c.wt && t + 1 < b;
    const bf16_t* r[2] = {resid ? resid(t) : nullptr, resid && two ? resid(t + 1) : nullptr};
    bf16_t *o[2] = {out ? out(t) : nullptr, out && two ? out(t + 1) : nullptr}, *n[2] = {g ? nout(t) : nullptr, g && two ? nout(t + 1) : nullptr};
    if (f.c.c.wt) tpair(f, t, two, r, o, g, n);
    else tframe(f, t, r[0], o[0], g, n[0]);
    t += two ? 2 : 1;
  }
}

// the convolution of frame t (+ resid) -> out; g: its norm + SiLU -> nout (out: or null)
void WanVideoVAE::tframe(const Feed& f, int t, const bf16_t* resid, bf16_t* out, const DBuf* g, bf16_t* nout) {
  const Conv& c = f.c.c;
  const int pad = c.k / 2;
  kern::ConvParams p{};
  p.H = f.H; p.W = f.W;
  p.w = c.w.as<bf16_t>(); p.wf = c.wf.as<bf16_t>(); p.wz = c.wz.as<uint16_t>(); p.Cout = c.cout_p; p.kh = c.k; p.kw = c.k;
  p.stride = 1; p.pad_t = pad; p.pad_l = pad; p.upsample = 0;
  p.Ho = f.H + 2 * pad - c.k + 1; p.Wo = f.W + 2 * pad - c.k + 1; p.bias = c.b.as<float>();
  p.resid = resid;
  p.out = out;
  const float* w = g ? g->as<float>() : nullptr;
  if (f.c.kt == 1) {
    p.in = f.place(t);
    p.Cin = f.Cp;
    return conv_normed(p, w, c.cout, nout);
  }
  Meets{{f.before(t, 2), f.before(t, 1), f.before(t, 0)}, (int64_t)f.H * f.W, f.Cp, {}}.conv(p, w, c.cout, nout);
}

WanVideoVAE::Frames WanVideoVAE::tconv(const Frames& x, const TConv& c, int si, Coder& cd) {
  Feed f(*this, c, nullptr, cd, si, x.T, x.H, x.W, x.C, x.Cp, false, &x);
  return tconv(f);
}
// (x: f is filled from it)
WanVideoVAE::Frames WanVideoVAE::tconv(Feed& f, const Frames* x) {
  const int pad = 2 * (f.c.c.k / 2) - f.c.c.k + 1;
  Frames y = make(f.T, f.H + pad, f.W + pad, f.c.c.cout, f.c.c.cout_p);
  for (int a = 0, b; a < f.T; a = b) {
    b = f.end(a);
    if (x) f.fill(*x, a, b);
    tframes(f, a, b, {}, [&](int t) { return y.f(t); }, nullptr, {});
  }
  f.done();
  return y;
}

WanVideoVAE::Frames WanVideoVAE::norm(const Frames& x, const DBuf& g, bool silu) {
  Frames y = make(x.T, x.H, x.W, x.C, x.Cp);
  kern::vae_norm(x.f(0), (int)(x.T * x.px()), x.C, x.Cp, g.as<float>(), silu, y.f(0), st_main());
  return y;
}

// in: the block's normed input, if whoever made x made it as well (else null); next: whose normed input the result is (or null), raw: the
// result itself is wanted too
WanVideoVAE::Frames WanVideoVAE::res(const Frames& x, const Res& r, Coder& cd, std::unique_ptr<Feed> in, const Feed* next, bool raw) {
  Frames sc;
  const Frames* resid = &x;
  if (r.has_sc) {
    sc = conv(x, r.sc, 1, 0, false, nullptr);
    resid = &sc;
  }
  // both convolutions a part of the chunk at a time: the first one's launch norms its result and writes it to the second one's place for it
  const Conv &c1 = r.c1.c, &c2 = r.c2.c;
  const bool had = in != nullptr;
  if (!had) in = std::make_unique<Feed>(*this, r.c1, &r.g1, cd, r.s1, x.T, x.H, x.W, x.C, x.Cp, false);
  Feed f2(*this, r.c2, &r.g2, cd, r.s2, x.T, x.H, x.W, c1.cout, c1.cout_p, false);
  Frames y;
  if (raw || !next) y = r.has_sc ? sc : make(x.T, x.H, x.W, c2.cout, c2.cout_p);  // (the result over its shortcut)
  else y.T = x.T, y.H = x.H, y.W = x.W, y.C = c2.cout, y.Cp = c2.cout_p;
  for (int a = 0, b; a < x.T; a = b) {
    b = std::min(in->end(a), f2.end(a));
    if (!had) in->fill(x, a, b);
    tframes(*in, a, b, {}, {}, &r.g2, [&](int t) { return f2.place(t); });
    if (b == x.T) {
      in->done();
      in.reset();
    }
    tframes(f2, a, b, [&](int t) { return resid->f(t); }, [&](int t) { return y.buf ? y.f(t) : nullptr; }, next ? next->g : nullptr, [&](int t) { return next->place(t); });
  }
  f2.done();
  return y;
}

// the blocks one after the other; in: the first one's normed input (or null). last: whose normed input the result is, and the result is then
// not wanted itself
WanVideoVAE::Frames WanVideoVAE::blocks(Frames x, const std::vector<Res>& rs, Coder& cd, std::unique_ptr<Feed> in, const Feed* last) {
  for (size_t j = 0; j < rs.size(); j++) {
    std::unique_ptr<Feed> next;
    const bool more = j + 1 < rs.size();
    if (more) next = feed(rs[j + 1], cd, x.T, x.H, x.W, rs[j].c2.c, rs[j].c2.kt, false);
    x = res(x, rs[j], cd, std::move(in), more ? next.get() : last, more);
    in = std::move(next);
  }
  return x;
}
// the normed input of block r, T frames of H x W, for the convolution c that makes them (over kt frames; upsampled first); null: r norms them
std::unique_ptr<WanVideoVAE::Feed> WanVideoVAE::feed(const Res& r, Coder& cd, int T, int H, int W, const Conv& c, int kt, bool ups) {
  if (!norms(c, kt, ups, H, W)) return nullptr;
  return std::make_unique<Feed>(*this, r.c1, &r.g1, cd, r.s1, T, H, W, c.cout, c.cout_p, true);
}

// single-head attention over each frame's pixels; x + proj(attention). Keys are padded to 64 (zero rows, left out
// of the softmax) for the GEMMs' shapes
WanVideoVAE::Frames WanVideoVAE::attn(Frames x, const Attn& a) {
  const int P = (int)x.px(), C = a.c, Pp = (P + 63) / 64 * 64;
  const Frames n = norm(x, a.g, false);
  DBuf qkv((size_t)Pp * 3 * C * 2), att((size_t)P * C * 2);
  if (Pp != P) qkv.zero();
  const int chunk = std::max(64, std::min(P, (int)((256ull << 20) / ((size_t)Pp * 6)) / 64 * 64));
  // the keys as fragments where the scheduler says so (sched::vae_keys_frag), else in place
  const kern::Layout kl = sched::vae_keys_frag(C, false) ? kern::Layout::Frag : kern::Layout::Rows;
  const bool ring = rt::mid_ring(C, P);
  DBuf kf, tiles;
  if (ring) tiles = DBuf(kern::mid_ring_bytes(P, C));
  else if (kl == kern::Layout::Frag) kf = DBuf((size_t)kern::lay_bytes(kl, Pp, (int64_t)C * 2));
  for (int t = 0; t < x.T; t++) {
    kern::GemmOut o;
    o.out = qkv.get(); o.ldo = 3 * C; o.mode = kern::OutMode::StoreBF16;
    linear_any(a.qkv, n.f(t), x.Cp, P, o);
    const bf16_t* q = qkv.as<bf16_t>();
    if (ring) {
      rt::mid_ring_attn(q, 3 * C, P, C, tiles.get(), att.as<bf16_t>(), C, st_main());
    } else {
      const bf16_t* kk = q + C;
      const bf16_t* v = q + 2 * C;
      const AttnValues vt(v, P, C, 3 * C, Pp);
      if (kl == kern::Layout::Frag) kern::rows_to_frag_bf16(kk, P, C, 3 * C, kf.as<bf16_t>(), Pp, st_main());
      for (int r0 = 0; r0 < P; r0 += chunk) {
        const int m = std::min(chunk, P - r0);
        DBuf s((size_t)m * Pp * 4);
        kern::GemmOut so;
        so.out = s.get(); so.ldo = Pp; so.mode = kern::OutMode::StoreF32;
        if (kl == kern::Layout::Frag) rt::gemm_bf16(q + (size_t)r0 * 3 * C, 3 * C, kf.as<bf16_t>(), C, m, Pp, C, so, st_main(), kl);
        else rt::gemm_bf16(q + (size_t)r0 * 3 * C, 3 * C, kk, 3 * C, m, Pp, C, so, st_main());
        DBuf pm((size_t)m * Pp * 2);
        if (Pp != P) pm.zero();
        kern::softmax_rows(s.as<float>(), m, P, Pp, 1.f / sqrtf((float)C), pm.as<bf16_t>(), Pp, st_main());
        kern::GemmOut ao;
        ao.out = att.as<bf16_t>() + (size_t)r0 * C; ao.ldo = C; ao.mode = kern::OutMode::StoreBF16;
        rt::gemm_bf16(pm.as<bf16_t>(), Pp, vt.t.as<bf16_t>(), Pp, m, C, Pp, ao, st_main(), vt.l);
      }
    }
    kern::GemmOut po;
    po.out = x.f(t); po.ldo = x.Cp; po.mode = kern::OutMode::AddBF16;
    linear_any(a.proj, att.as<bf16_t>(), C, P, po);
  }
  return x;
}

// ---------------- encoder ----------------
WanVideoVAE::Frames WanVideoVAE::enc_chunk(const Frames& in, Coder& cd) {
  cd.tl = 4;
  Frames x = tconv(in, e_conv1, 0, cd);
  for (const Down& L : e_down) {
    Frames h = blocks(std::move(x), L.res, cd, nullptr, nullptr);
    if (L.down) {
      h = conv(h, L.rs, 2, 0, false, nullptr);  // ZeroPad2d((0, 1, 0, 1)) + 3 x 3 stride 2
      if (L.tdown) {
        DBuf& c = cd.cache[L.cache];
        const int64_t n = h.px() * h.Cp;
        if (!c) {  // first chunk: kept, no temporal convolution
          c = DBuf((size_t)n * 2, false);
          HIP_CHECK(hipMemcpyAsync(c.get(), h.f(h.T - 1), n * 2, hipMemcpyDeviceToDevice, st_main()));
        } else {  // (3, 1, 1) stride 2 over [cache ; frames]
          const int To = (h.T - 2) / 2 + 1;
          Frames o = make(To, h.H, h.W, L.tc.cout, L.tc.cout_p);
          for (int t = 0; t < To; t++) {
            Meets in{{t ? h.f(2 * t - 1) : c.as<bf16_t>(), h.f(2 * t), h.f(2 * t + 1)}, h.px(), h.Cp, {}};
            kern::ConvParams p{};
            p.H = h.H; p.W = h.W;
            p.w = L.tc.w.as<bf16_t>(); p.wf = L.tc.wf.as<bf16_t>(); p.wz = L.tc.wz.as<uint16_t>(); p.Cout = L.tc.cout_p; p.kh = 1; p.kw = 1; p.stride = 1;
            p.Ho = h.H; p.Wo = h.W; p.bias = L.tc.b.as<float>();
            p.out = o.f(t);
            in.conv(p);
          }
          HIP_CHECK(hipMemcpyAsync(c.get(), h.f(h.T - 1), n * 2, hipMemcpyDeviceToDevice, st_main()));
          h = std::move(o);
        }
        cd.tl /= 2;
      }
    }
    x = std::move(h);
  }
  x = res(x, e_mid0, cd, nullptr, nullptr, true);
  x = attn(std::move(x), e_attn);
  Feed head(*this, e_head, &e_head_g, cd, e_nst - 1, x.T, x.H, x.W, e_mid1.c2.c.cout, e_mid1.c2.c.cout_p, true);
  res(x, e_mid1, cd, nullptr, &head, false);
  return conv(tconv(head), e_quant, 1, 0, false, nullptr);
}

std::vector<uint16_t> WanVideoVAE::encode_raw(const std::function<const float*(int)>& frame, int T, int W, int x0, int y0,
                                              int th, int tw) {
  const int zc = channels();
  Coder cd;
  cd.st.resize(e_nst);
  cd.cache.resize(e_ncache);
  std::vector<uint16_t> out;
  const int hl = th / factor(), wl = tw / factor();
  for (int f0 = 0; f0 < T;) {
    const int n = f0 == 0 ? 1 : std::min(4, T - f0);
    const Frames in = make(n, th, tw, 3, 32);
    for (int t = 0; t < n; t++) {
      const float* fr = frame(f0 + t);  // (good until the next one is asked for)
      host_pixels(in.f(t), th, tw, 32, [&](int64_t i, uint16_t* d) {
        const float* s = fr + ((size_t)(y0 + i / tw) * W + (x0 + i % tw)) * 3;
        for (int c = 0; c < 3; c++) d[c] = f2bf(s[c]);
      });
    }
    Frames z = enc_chunk(in, cd);
    if (z.H != hl || z.W != wl) FAIL("wan vae: latent %dx%d for a %dx%d tile", z.W, z.H, tw, th);
    const std::vector<uint16_t> zb = download<uint16_t>(z.f(0), (size_t)z.T * z.px() * z.Cp);
    for (int t = 0; t < z.T; t++)
      for (int64_t p = 0; p < z.px(); p++) {
        const uint16_t* r = zb.data() + ((size_t)t * z.px() + p) * z.Cp;
        out.insert(out.end(), r, r + zc);
      }
    f0 += n;
  }
  return out;
}

std::vector<float> WanVideoVAE::encode_whole(const std::function<const float*(int)>& frames, int T, int H, int W) {
  if (!loaded_ || !enc_) FAIL("Wan VAE encoder not loaded");
  if (H % factor() || W % factor()) FAIL("Wan VAE encode: %dx%d not a multiple of %d", W, H, factor());
  if ((T - 1) % 4) FAIL("Wan VAE encode: %d frames (1 + 4k expected)", T);
  const std::vector<uint16_t> z = encode_raw(frames, T, W, 0, 0, H, W);
  const float *mean = VAE::kMean21, *std = VAE::kStd21;
  const int C = channels();
  std::vector<float> out(z.size());
  for (size_t i = 0; i < z.size(); i++) out[i] = (bf2f(z[i]) - mean[i % C]) / std[i % C];
  return out;
}

// ---------------- streaming decoder ----------------
void WanVideoVAE::decode_begin() {
  if (!loaded_ || !dec_) FAIL("Wan VAE decoder not loaded");
  dcd_ = Coder();
  dcd_.st.resize(d_nst);
  dcd_.first = true;
  decoding_ = true;
}

void WanVideoVAE::decode_end() {
  dcd_ = Coder();
  decoding_ = false;
}

WanVideoVAE::Frames WanVideoVAE::dec_frame(const Frames& z, Coder& cd) {
  cd.tl = 1;
  Frames x = conv(z, d_pq, 1, 0, false, nullptr);
  x = tconv(x, d_conv1, 0, cd);
  x = res(x, d_mid0, cd, nullptr, nullptr, true);
  x = attn(std::move(x), d_attn);
  std::unique_ptr<Feed> in = feed(d_up[0].res[0], cd, x.T, x.H, x.W, d_mid1.c2.c, d_mid1.c2.kt, false);  // the next block's normed input
  x = res(x, d_mid1, cd, nullptr, in.get(), true);
  for (size_t i = 0; i < d_up.size(); i++) {
    const Up& L = d_up[i];
    if (!L.up) {
      const Conv& c = L.res.back().c2.c;
      if (i + 1 < d_up.size() || !norms(c, L.res.back().c2.kt, false, x.H, x.W)) {
        x = blocks(std::move(x), L.res, cd, std::move(in), nullptr);
        continue;
      }
      // the last level: only the head reads its result, normed
      Feed head(*this, d_head, &d_head_g, cd, d_nst - 1, x.T, x.H, x.W, c.cout, c.cout_p, true);
      blocks(std::move(x), L.res, cd, std::move(in), &head);
      return tconv(head);
    }
    Frames h = blocks(std::move(x), L.res, cd, std::move(in), nullptr);
    {
      if (L.tup && !cd.first) {  // (3, 1, 1) over [state ; frames] -> 2C channels = frames 2t, 2t + 1
        State& s = cd.st[L.ts];
        const int64_t n = h.px() * h.Cp;
        if (!s.prev || s.P != h.px()) {
          s.prev = DBuf((size_t)2 * n * 2, false);
          s.prev.zero();
          s.P = h.px();
          s.cap = 2;
        }
        Frames o = make(2 * h.T, h.H, h.W, L.tc0.cout, L.tc0.cout_p);
        std::vector<const bf16_t*> src = {s.prev.as<bf16_t>(), s.prev.as<bf16_t>() + n};
        for (int t = 0; t < h.T; t++) src.push_back(h.f(t));
        for (int t = 0; t < h.T; t++) {
          Meets in{{src[t], src[t + 1], src[t + 2]}, h.px(), h.Cp, {}};
          for (int half = 0; half < 2; half++) {
            const Conv& tc = half ? L.tc1 : L.tc0;
            kern::ConvParams p{};
            p.H = h.H; p.W = h.W;
            p.w = tc.w.as<bf16_t>(); p.wf = tc.wf.as<bf16_t>(); p.wz = tc.wz.as<uint16_t>(); p.Cout = tc.cout_p; p.kh = 1; p.kw = 1; p.stride = 1;
            p.Ho = h.H; p.Wo = h.W; p.bias = tc.b.as<float>();
            p.out = o.f(2 * t + half);
            in.conv(p);
          }
        }
        state_push(s.prev, n, src.data() + 2, h.T);
        h = std::move(o);
      }
      if (L.tup) cd.tl *= 2;
      if (i + 1 < d_up.size()) in = feed(d_up[i + 1].res[0], cd, h.T, 2 * h.H, 2 * h.W, L.rs, 1, true);
      h = conv(h, L.rs, 1, 1, true, nullptr, in.get());
    }
    x = std::move(h);
  }
  Feed head(*this, d_head, &d_head_g, cd, d_nst - 1, x.T, x.H, x.W, x.C, x.Cp, false);
  return tconv(head, &x);
}

WanVideoVAE::Frames WanVideoVAE::latents(const float* lat, int n, int h, int w) {
  const int C = channels(), Cp = pad32(C);
  // z * std + mean in fp32
  const size_t px = (size_t)n * h * w;
  std::vector<uint16_t> zb(px * Cp, 0);
  for (size_t p = 0; p < px; p++)
    for (int c = 0; c < C; c++) {
      const float v = lat[p * C + c];
      zb[p * Cp + c] = f2bf(v * VAE::kStd21[c] + VAE::kMean21[c]);
    }
  Frames z = make(n, h, w, C, Cp);
  h2d(z.f(0), zb.data(), zb.size() * 2);
  return z;
}

int WanVideoVAE::decode_chunk(const float* lat, int n, int h, int w, std::vector<float>& out) {
  if (!decoding_) decode_begin();
  const Frames z = latents(lat, n, h, w);
  int m = 0;
  for (int i = 0; i < n; i++) {
    const Frames y = dec_frame(z.part(i, 1), dcd_);
    dcd_.first = false;
    const int up = 1;
    const size_t base = out.size(), v = (size_t)y.T * y.px() * up * up * 3;
    DBuf px(v * 4);
    kern::vae_rgb(y.f(0), y.T, y.H, y.W, y.Cp, up, px.get(), true, st_main());
    out.resize(base + v);
    d2h(out.data() + base, px.get(), v * 4);
    m += y.T;
  }
  return m;
}

int WanVideoVAE::decode_rgb(const float* lat, int n, int h, int w, const std::function<void(const uint8_t*, int)>& on_frames,
                            std::vector<float>* last) {
  if (!decoding_) decode_begin();
  const int f = factor();
  const size_t fpx = (size_t)f * f * h * w * 3, slot = 4 * fpx;
  const Frames z = latents(lat, n, h, w);
  // a latent frame's pictures are copied out behind its kernels and handed on while the GPU works on the next one's
  PinnedStage::Use host(stage_, 2 * slot, st_main());
  DBuf px(slot), lastf;
  struct Ev {
    hipEvent_t e = nullptr;
    int m = 0;
    Ev() { HIP_CHECK(hipEventCreate(&e)); }
    ~Ev() { if (e) (void)hipEventDestroy(e); }
  } ready[2];
  auto emit = [&](int i) {
    HIP_CHECK(hipEventSynchronize(ready[i & 1].e));
    on_frames(host.get() + (i & 1) * slot, ready[i & 1].m);
  };
  int frames = 0;
  for (int i = 0; i < n; i++) {
    const Frames y = dec_frame(z.part(i, 1), dcd_);
    dcd_.first = false;
    const int up = 1;
    if (y.T > 4 || (size_t)y.px() * up * up * 3 != fpx) FAIL("wan vae: %d frames of %dx%d", y.T, y.W * up, y.H * up);
    kern::vae_rgb(y.f(0), y.T, y.H, y.W, y.Cp, up, px.get(), false, st_main());
    HIP_CHECK(hipMemcpyAsync(host.get() + (i & 1) * slot, px.get(), y.T * fpx, hipMemcpyDeviceToHost, st_main()));
    if (last && i + 1 == n) {
      lastf = DBuf(fpx * 4);
      kern::vae_rgb(y.f(y.T - 1), 1, y.H, y.W, y.Cp, up, lastf.get(), true, st_main());
    }
    HIP_CHECK(hipEventRecord(ready[i & 1].e, st_main()));
    ready[i & 1].m = y.T;
    frames += y.T;
    if (i) emit(i - 1);
  }
  if (n) emit(n - 1);
  if (lastf) *last = download<float>(lastf.get(), fpx);
  return frames;
}

}  // namespace korat
