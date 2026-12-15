// Wan2.2 video VAE + LightVAE decoder, see wan_video_vae.h.
#include "models/wan_video_vae.h"
#include "runtime/ops.h"
#include <algorithm>
#include <cmath>
#include <cstring>

namespace korat {

namespace {
// official latent statistics (bf16 tensors; inv_std = 1 / std computed on them, rounded to bf16)
const float kMean[48] = {-0.2289f, -0.0052f, -0.1323f, -0.2339f, -0.2799f, 0.0174f, 0.1838f, 0.1557f, -0.1382f, 0.0542f,
                         0.2813f, 0.0891f, 0.157f, -0.0098f, 0.0375f, -0.1825f, -0.2246f, -0.1207f, -0.0698f, 0.5109f,
                         0.2665f, -0.2108f, -0.2158f, 0.2502f, -0.2055f, -0.0322f, 0.1109f, 0.1567f, -0.0729f, 0.0899f,
                         -0.2799f, -0.123f, -0.0313f, -0.1649f, 0.0117f, 0.0723f, -0.2839f, -0.2083f, -0.052f, 0.3748f,
                         0.0152f, 0.1957f, 0.1433f, -0.2944f, 0.3573f, -0.0548f, -0.1681f, -0.0667f};
const float kStd[48] = {0.4765f, 1.0364f, 0.4514f, 1.1677f, 0.5313f, 0.499f, 0.4818f, 0.5013f, 0.8158f, 1.0344f,
                        0.5894f, 1.0901f, 0.6885f, 0.6165f, 0.8454f, 0.4978f, 0.5759f, 0.3523f, 0.7135f, 0.6804f,
                        0.5833f, 1.4146f, 0.8986f, 0.5659f, 0.7069f, 0.5338f, 0.4889f, 0.4917f, 0.4069f, 0.4999f,
                        0.6866f, 0.4093f, 0.5709f, 0.6065f, 0.6415f, 0.4944f, 0.5726f, 1.2042f, 0.5458f, 1.6887f,
                        0.3971f, 1.06f, 0.3943f, 0.5537f, 0.5444f, 0.4089f, 0.7468f, 0.7744f};
inline float bfr(float v) { return bf2f(f2bf(v)); }
constexpr int kTile = 256, kStride = 192, kRatio = 16;
constexpr int64_t kImageWhole = int64_t(1376) * 224;  // _IMAGE_CHUNK_MAX_PIXELS

// torch.linspace(0, 1, n, dtype=bfloat16) as the CUDA kernel computes it (fp32, symmetric halves), rounded
std::vector<float> blend_weights(int n) {
  std::vector<float> w(n);
  if (n == 1) { w[0] = 0.f; return w; }
  const float step = 1.f / (float)(n - 1);
  for (int i = 0; i < n; i++) w[i] = bfr(i < n / 2 ? step * (float)i : 1.f - step * (float)(n - i - 1));
  return w;
}

struct Tile {  // [T][h][w][48] floats holding bf16 values
  int T = 0, h = 0, w = 0;
  std::vector<float> v;
  float& at(int t, int y, int x, int c) { return v[(((size_t)t * h + y) * w + x) * 48 + c]; }
};
// the official _blend_v / _blend_h, in place in bf16 arithmetic
void blend_v(Tile& a, Tile& b, int ext) {
  ext = std::min({a.h, b.h, ext});
  if (ext <= 0) return;
  const std::vector<float> w = blend_weights(ext);
  for (int t = 0; t < b.T; t++)
    for (int y = 0; y < ext; y++)
      for (int x = 0; x < b.w; x++)
        for (int c = 0; c < 48; c++) {
          float& o = b.at(t, y, x, c);
          o = bfr(bfr(a.at(t, a.h - ext + y, x, c) * bfr(1.f - w[y])) + bfr(o * w[y]));
        }
}
void blend_h(Tile& a, Tile& b, int ext) {
  ext = std::min({a.w, b.w, ext});
  if (ext <= 0) return;
  const std::vector<float> w = blend_weights(ext);
  for (int t = 0; t < b.T; t++)
    for (int y = 0; y < b.h; y++)
      for (int x = 0; x < ext; x++)
        for (int c = 0; c < 48; c++) {
          float& o = b.at(t, y, x, c);
          o = bfr(bfr(a.at(t, y, a.w - ext + x, c) * bfr(1.f - w[x])) + bfr(o * w[x]));
        }
}
}  // namespace

bool WanVideoVAE::is_wan22(const SafeTensors& st) {
  const TInfo* t = st.find("encoder.conv1.weight");
  return t && t->shape.size() == 5 && t->shape[1] == 12 && st.has("encoder.downsamples.0.downsamples.0.residual.0.gamma");
}

std::string WanVideoVAE::k(const std::string& name) const {
  if (!light_ || !(name.rfind("decoder.", 0) == 0 || name.rfind("conv2.", 0) == 0)) return name;
  std::string s = "model_ema.aestudent";
  for (char c : name)
    if (c != '.') s += c;
  return s;
}

// [Co][Ci][kt][kh][kw] (or [Co][Ci][kh][kw]) rows [r0, r0 + nr) -> [Co_p][kh * kw][kt * Ci_p] bf16 (the kt frames a
// causal kernel meets side by side), fp32 bias
WanVideoVAE::TConv WanVideoVAE::load_tconv(const SafeTensors& st, const std::string& name, int r0, int nr) {
  const TInfo& t = st.info(k(name + ".weight"));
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
  const int taps = kh * kw;
  const std::vector<float> w = st.to_f32(k(name + ".weight"));
  std::vector<uint16_t> h((size_t)c.c.cout_p * taps * c.c.cin_p, 0);
  for (int o = 0; o < nr; o++)
    for (int tp = 0; tp < taps; tp++)
      for (int dt = 0; dt < kt; dt++) {
        uint16_t* d = h.data() + ((size_t)o * taps + tp) * c.c.cin_p + (size_t)dt * c.cin_p;
        for (int i = 0; i < Ci; i++) d[i] = f2bf(w[(((size_t)(r0 + o) * Ci + i) * kt + dt) * taps + tp]);
      }
  c.c.w = upload(h, false);
  std::vector<float> b(c.c.cout_p, 0.f);
  if (st.has(k(name + ".bias"))) {
    const std::vector<float> bb = st.to_f32(k(name + ".bias"));
    for (int o = 0; o < nr; o++) b[o] = bfr(bb[r0 + o]);  // the bf16 module's bias
  }
  c.c.b = upload(b, false);
  bytes_ += c.c.w.size() + c.c.b.size();
  return c;
}

Conv WanVideoVAE::load_c(const SafeTensors& st, const std::string& name) {
  TConv c = load_tconv(st, name);
  if (c.kt != 1) FAIL("%s: temporal kernel where a 2D one was expected", name.c_str());
  return std::move(c.c);
}

DBuf WanVideoVAE::vec(const SafeTensors& st, const std::string& name, int pad) {
  std::vector<float> v = st.to_f32(k(name));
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
  if (st.has(k(p + ".shortcut.weight"))) {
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
    Conv c = load_c(st, name);
    Linear L;
    L.N = c.cout_p;
    L.K = c.cin_p;
    L.w = std::move(c.w);
    L.bias = std::move(c.b);
    return L;
  };
  a.qkv = mk(p + ".to_qkv");
  a.proj = mk(p + ".proj");
  a.c = a.proj.N;
  a.g = vec(st, p + ".norm.gamma", pad32(a.c));
  return a;
}

void WanVideoVAE::load(const std::string& vae, const std::string& light, bool encoder, bool decoder) {
  if (loaded_ && vae == path_ && light == light_path_ && enc_ == encoder && dec_ == decoder) return;
  unload();
  Timer tm;
  SafeTensors st(vae);
  if (!is_wan22(st)) FAIL("%s is not a Wan2.2 VAE", vae.c_str());
  path_ = vae;
  light_path_ = light;
  enc_ = encoder;
  dec_ = decoder;
  if (encoder) {
    light_ = false;
    int nst = 0, ncache = 0;
    e_conv1 = load_tconv(st, "encoder.conv1");
    nst++;  // state 0
    for (int i = 0; st.has(strf("encoder.downsamples.%d.downsamples.0.residual.0.gamma", i)); i++) {
      Down L;
      const std::string b = strf("encoder.downsamples.%d.downsamples.", i);
      int j = 0;
      for (; st.has(b + strf("%d.residual.0.gamma", j)); j++) L.res.push_back(load_res(st, b + strf("%d", j), nst));
      if (st.has(b + strf("%d.resample.1.weight", j))) {
        L.down = true;
        L.rs = load_c(st, b + strf("%d.resample.1", j));
        if (st.has(b + strf("%d.time_conv.weight", j))) {
          L.tdown = true;
          L.tc = load_tconv(st, b + strf("%d.time_conv", j)).c;
          L.cache = ncache++;
        }
      }
      L.cin = L.res.front().cin;
      L.cout = L.res.back().cout;
      L.ft = L.tdown ? 2 : 1;
      L.fs = L.down ? 2 : 1;
      e_down.push_back(std::move(L));
    }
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
    if (!light.empty()) dst_ = std::make_unique<SafeTensors>(light);
    light_ = !light.empty();
    const SafeTensors& ds = light_ ? *dst_ : st;
    int nst = 0, nts = 0;
    d_pq = load_c(ds, "conv2");
    d_conv1 = load_tconv(ds, "decoder.conv1");
    nst++;  // state 0
    d_mid0 = load_res(ds, "decoder.middle.0", nst);
    d_attn = load_attn(ds, "decoder.middle.1");
    d_mid1 = load_res(ds, "decoder.middle.2", nst);
    for (int i = 0; ds.has(k(strf("decoder.upsamples.%d.upsamples.0.residual.0.gamma", i))); i++) {
      Up L;
      const std::string b = strf("decoder.upsamples.%d.upsamples.", i);
      int j = 0;
      for (; ds.has(k(b + strf("%d.residual.0.gamma", j))); j++) L.res.push_back(load_res(ds, b + strf("%d", j), nst));
      if (ds.has(k(b + strf("%d.resample.1.weight", j)))) {
        L.up = true;
        L.rs = load_c(ds, b + strf("%d.resample.1", j));
        if (ds.has(k(b + strf("%d.time_conv.weight", j)))) {
          L.tup = true;
          const int C = L.rs.cout;
          L.tc0 = load_tconv(ds, b + strf("%d.time_conv", j), 0, C).c;
          L.tc1 = load_tconv(ds, b + strf("%d.time_conv", j), C, C).c;
          L.ts = nst++;
          nts++;
        }
      }
      L.cin = L.res.front().cin;
      L.cout = L.res.back().cout;
      L.ft = L.tup ? 2 : 1;
      L.fs = L.up ? 2 : 1;
      d_up.push_back(std::move(L));
    }
    d_head_g = vec(ds, "decoder.head.0.gamma", pad32(d_up.back().cout));
    d_head = load_tconv(ds, "decoder.head.2");
    nst++;
    d_nst = nst;
    d_nts = nts;
    dst_.reset();
  }
  sync();
  loaded_ = true;
  LOGI("Wan2.2 VAE loaded from %s%s%s: %s, %.2f GiB, %.0f ms", vae.c_str(), light_ ? " + " : "", light.c_str(),
       desc().c_str(), bytes_ / 1073741824.0, tm.ms());
}

std::string WanVideoVAE::desc() const {
  std::string s;
  if (enc_) s += "encoder";
  if (dec_) s += std::string(s.empty() ? "" : " + ") + (light_ ? "LightVAE decoder" : "decoder");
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
  dst_.reset();
  loaded_ = enc_ = dec_ = light_ = false;
  bytes_ = 0;
  path_.clear();
  light_path_.clear();
}

// ---------------- building blocks ----------------
WanVideoVAE::Frames WanVideoVAE::make(int T, int H, int W, int C, int Cp) const {
  Frames y;
  y.T = T; y.H = H; y.W = W; y.C = C; y.Cp = Cp;
  y.buf = DBuf((size_t)T * H * W * Cp * 2);
  return y;
}

WanVideoVAE::Frames WanVideoVAE::conv(const Frames& x, const Conv& c, int stride, int pad, bool upsample,
                                      const Frames* resid, int) {
  if (x.Cp != c.cin_p) FAIL("wan vae conv: channel mismatch %d vs %d", x.Cp, c.cin_p);
  const int Hs = upsample ? 2 * x.H : x.H, Ws = upsample ? 2 * x.W : x.W;
  const int Ho = stride == 2 ? Hs / 2 : Hs + 2 * pad - c.k + 1, Wo = stride == 2 ? Ws / 2 : Ws + 2 * pad - c.k + 1;
  Frames y = make(x.T, Ho, Wo, c.cout, c.cout_p);
  for (int t = 0; t < x.T; t++) {
    kern::ConvParams p{};
    p.in = x.f(t); p.H = x.H; p.W = x.W; p.Cin = x.Cp;
    p.w = c.w.as<bf16_t>(); p.Cout = c.cout_p; p.kh = c.k; p.kw = c.k;
    p.stride = stride; p.pad_t = pad; p.pad_l = pad; p.upsample = upsample ? 1 : 0;
    p.Ho = Ho; p.Wo = Wo; p.bias = c.b.as<float>();
    p.resid = resid ? resid->f(t) : nullptr;
    p.out = y.f(t);
    rt::conv2d(p, st_main());
  }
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

WanVideoVAE::Frames WanVideoVAE::tconv(const Frames& x, const TConv& c, State& s, const Frames* resid) {
  if (x.Cp != c.cin_p) FAIL("wan vae tconv: channel mismatch %d vs %d", x.Cp, c.cin_p);
  const int64_t n = x.px() * x.Cp;
  if (!s.prev || s.P != x.px()) {
    s.prev = DBuf((size_t)2 * n * 2, false);
    s.prev.zero();
    s.P = x.px();
  }
  if (c.kt == 1) return conv(x, c.c, 1, c.c.k / 2, false, resid);
  const int Ho = x.H + 2 * (c.c.k / 2) - c.c.k + 1, Wo = x.W + 2 * (c.c.k / 2) - c.c.k + 1;
  Frames y = make(x.T, Ho, Wo, c.c.cout, c.c.cout_p);
  std::vector<const bf16_t*> src = {s.prev.as<bf16_t>(), s.prev.as<bf16_t>() + n};
  for (int t = 0; t < x.T; t++) src.push_back(x.f(t));
  DBuf stk((size_t)3 * n * 2);
  for (int t = 0; t < x.T; t++) {
    kern::VaeStack a;
    for (int d = 0; d < 3; d++) a.src[d] = src[t + d];
    a.T = 1; a.stride = 1; a.taps = 3; a.P = x.px(); a.Cp = x.Cp; a.out = stk.as<bf16_t>();
    kern::vae_stack(a, st_main());
    kern::ConvParams p{};
    p.in = stk.as<bf16_t>(); p.H = x.H; p.W = x.W; p.Cin = 3 * x.Cp;
    p.w = c.c.w.as<bf16_t>(); p.Cout = c.c.cout_p; p.kh = c.c.k; p.kw = c.c.k;
    p.stride = 1; p.pad_t = c.c.k / 2; p.pad_l = c.c.k / 2; p.upsample = 0;
    p.Ho = Ho; p.Wo = Wo; p.bias = c.c.b.as<float>();
    p.resid = resid ? resid->f(t) : nullptr;
    p.out = y.f(t);
    rt::conv2d(p, st_main());
  }
  state_push(s.prev, n, src.data() + 2, x.T);
  return y;
}

WanVideoVAE::Frames WanVideoVAE::norm(const Frames& x, const DBuf& g, bool silu) {
  Frames y = make(x.T, x.H, x.W, x.C, x.Cp);
  kern::vae_norm(x.f(0), (int)(x.T * x.px()), x.C, x.Cp, g.as<float>(), silu, y.f(0), st_main());
  return y;
}

WanVideoVAE::Frames WanVideoVAE::res(const Frames& x, const Res& r, Coder& cd) {
  Frames sc;
  const Frames* resid = &x;
  if (r.has_sc) {
    sc = conv(x, r.sc, 1, 0, false, nullptr);
    resid = &sc;
  }
  Frames h = norm(x, r.g1, true);
  h = tconv(h, r.c1, cd.st[r.s1], nullptr);
  h = norm(h, r.g2, true);
  return tconv(h, r.c2, cd.st[r.s2], resid);
}

// single-head attention over each frame's pixels; x + proj(attention). Keys are padded to 64 (zero rows, left out
// of the softmax) for the GEMMs' shapes
WanVideoVAE::Frames WanVideoVAE::attn(const Frames& x, const Attn& a) {
  const int P = (int)x.px(), C = a.c, Pp = (P + 63) / 64 * 64;
  Frames n = norm(x, a.g, false);
  Frames y = make(x.T, x.H, x.W, x.C, x.Cp);
  HIP_CHECK(hipMemcpyAsync(y.f(0), x.f(0), (size_t)x.T * P * x.Cp * 2, hipMemcpyDeviceToDevice, st_main()));
  DBuf qkv((size_t)Pp * 3 * C * 2), att((size_t)P * C * 2), vt((size_t)C * Pp * 2);
  if (Pp != P) qkv.zero();
  const int chunk = std::max(64, std::min(P, (int)((256ull << 20) / ((size_t)Pp * 6)) / 64 * 64));
  for (int t = 0; t < x.T; t++) {
    kern::GemmOut o;
    o.out = qkv.get(); o.ldo = 3 * C; o.mode = kern::OutMode::StoreBF16;
    linear_any(a.qkv, n.f(t), x.Cp, P, o);
    const bf16_t* q = qkv.as<bf16_t>();
    const bf16_t* kk = q + C;
    const bf16_t* v = q + 2 * C;
    kern::transpose_bf16(v, Pp, C, 3 * C, vt.as<bf16_t>(), Pp, st_main());
    for (int r0 = 0; r0 < P; r0 += chunk) {
      const int m = std::min(chunk, P - r0);
      DBuf s((size_t)m * Pp * 4);
      kern::GemmOut so;
      so.out = s.get(); so.ldo = Pp; so.mode = kern::OutMode::StoreF32;
      rt::gemm_bf16(q + (size_t)r0 * 3 * C, 3 * C, kk, 3 * C, m, Pp, C, so, st_main());
      DBuf pm((size_t)m * Pp * 2);
      if (Pp != P) pm.zero();
      kern::softmax_rows(s.as<float>(), m, P, Pp, 1.f / sqrtf((float)C), pm.as<bf16_t>(), Pp, st_main());
      kern::GemmOut ao;
      ao.out = att.as<bf16_t>() + (size_t)r0 * C; ao.ldo = C; ao.mode = kern::OutMode::StoreBF16;
      rt::gemm_bf16(pm.as<bf16_t>(), Pp, vt.as<bf16_t>(), Pp, m, C, Pp, ao, st_main());
    }
    kern::GemmOut po;
    po.out = y.f(t); po.ldo = x.Cp; po.mode = kern::OutMode::AddBF16;
    linear_any(a.proj, att.as<bf16_t>(), C, P, po);
  }
  return y;
}

// ---------------- encoder ----------------
WanVideoVAE::Frames WanVideoVAE::enc_chunk(const Frames& in, Coder& cd) {
  Frames x = tconv(in, e_conv1, cd.st[0], nullptr);
  for (const Down& L : e_down) {
    Frames copy = std::move(x);
    Frames h = res(copy, L.res[0], cd);
    for (size_t j = 1; j < L.res.size(); j++) h = res(h, L.res[j], cd);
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
          DBuf stk((size_t)3 * n * 2);
          for (int t = 0; t < To; t++) {
            kern::VaeStack a;
            for (int d = 0; d < 3; d++) {
              const int f = 2 * t + d - 1;
              a.src[d] = f < 0 ? c.as<bf16_t>() : h.f(f);
            }
            a.T = 1; a.taps = 3; a.P = h.px(); a.Cp = h.Cp; a.out = stk.as<bf16_t>();
            kern::vae_stack(a, st_main());
            kern::ConvParams p{};
            p.in = stk.as<bf16_t>(); p.H = h.H; p.W = h.W; p.Cin = 3 * h.Cp;
            p.w = L.tc.w.as<bf16_t>(); p.Cout = L.tc.cout_p; p.kh = 1; p.kw = 1; p.stride = 1;
            p.Ho = h.H; p.Wo = h.W; p.bias = L.tc.b.as<float>();
            p.out = o.f(t);
            rt::conv2d(p, st_main());
          }
          HIP_CHECK(hipMemcpyAsync(c.get(), h.f(h.T - 1), n * 2, hipMemcpyDeviceToDevice, st_main()));
          h = std::move(o);
        }
      }
    }
    // AvgDown3D shortcut
    const int pad = (L.ft - copy.T % L.ft) % L.ft;
    Frames sc = make((copy.T + pad) / L.ft, copy.H / L.fs, copy.W / L.fs, h.C, h.Cp);
    if (sc.T != h.T || sc.H != h.H || sc.W != h.W) FAIL("wan vae: shortcut %dx%dx%d vs %dx%dx%d", sc.T, sc.H, sc.W, h.T, h.H, h.W);
    kern::vae_avgdown_t(copy.f(0), copy.T, copy.H, copy.W, copy.C, copy.Cp, h.C, h.Cp, L.ft, L.fs, sc.f(0), st_main());
    kern::add_bf16(h.f(0), sc.f(0), h.f(0), (int64_t)h.T * h.px() * h.Cp, st_main());
    x = std::move(h);
  }
  x = res(x, e_mid0, cd);
  x = attn(x, e_attn);
  x = res(x, e_mid1, cd);
  x = norm(x, e_head_g, true);
  x = tconv(x, e_head, cd.st[e_nst - 1], nullptr);
  return conv(x, e_quant, 1, 0, false, nullptr);
}

std::vector<uint16_t> WanVideoVAE::encode_tile(const float* px, int T, int H, int W, int x0, int y0, int th, int tw) {
  (void)H;
  const int h2 = th / 2, w2 = tw / 2;
  Coder cd;
  cd.st.resize(e_nst);
  cd.cache.resize(e_ncache);
  std::vector<uint16_t> out;
  const int hl = th / kRatio, wl = tw / kRatio;
  for (int f0 = 0; f0 < T;) {
    const int n = f0 == 0 ? 1 : std::min(4, T - f0);
    // patchify 2: channel c * 4 + dx * 2 + dy
    std::vector<uint16_t> hb((size_t)n * h2 * w2 * 32, 0);
    for (int t = 0; t < n; t++)
      for (int y = 0; y < th; y++)
        for (int x = 0; x < tw; x++) {
          const float* s = px + (((size_t)(f0 + t) * H + (y0 + y)) * W + (x0 + x)) * 3;
          uint16_t* d = hb.data() + (((size_t)t * h2 + y / 2) * w2 + x / 2) * 32;
          for (int c = 0; c < 3; c++) d[c * 4 + (x & 1) * 2 + (y & 1)] = f2bf(s[c]);
        }
    Frames in = make(n, h2, w2, 12, 32);
    h2d(in.f(0), hb.data(), hb.size() * 2);
    Frames z = enc_chunk(in, cd);
    if (z.H != hl || z.W != wl) FAIL("wan vae: latent %dx%d for a %dx%d tile", z.W, z.H, tw, th);
    const std::vector<uint16_t> zb = download<uint16_t>(z.f(0), (size_t)z.T * z.px() * z.Cp);
    for (int t = 0; t < z.T; t++)
      for (int64_t p = 0; p < z.px(); p++)
        for (int c = 0; c < ZC; c++) {
          // (mu - mean) * inv_std, each in bf16
          const float mean = bfr(kMean[c]), inv = bfr(1.f / bfr(kStd[c]));
          out.push_back(f2bf(bfr(bf2f(zb[((size_t)t * z.px() + p) * z.Cp + c]) - mean) * inv));
        }
    f0 += n;
  }
  return out;
}

std::vector<float> WanVideoVAE::encode(const float* px, int T, int H, int W, bool single_image) {
  if (!loaded_ || !enc_) FAIL("Wan2.2 VAE encoder not loaded");
  if (H % kRatio || W % kRatio) FAIL("Wan2.2 VAE encode: %dx%d not a multiple of 16", W, H);
  if ((T - 1) % 4) FAIL("Wan2.2 VAE encode: %d frames (1 + 4k expected)", T);
  const int Tz = 1 + (T - 1) / 4, hl = H / kRatio, wl = W / kRatio;
  std::vector<float> out((size_t)Tz * hl * wl * ZC);
  if (single_image && T == 1 && (int64_t)H * W <= kImageWhole) {
    const std::vector<uint16_t> z = encode_tile(px, T, H, W, 0, 0, H, W);
    for (size_t i = 0; i < z.size(); i++) out[i] = bf2f(z[i]);
    return out;
  }
  // the official _tiled_encode
  const int tl = kTile / kRatio, sl = kStride / kRatio, blend = tl - sl;
  std::vector<std::vector<Tile>> rows;
  for (int i = 0; i < H; i += kStride) {
    std::vector<Tile> row;
    for (int j = 0; j < W; j += kStride) {
      const int th = std::min(kTile, H - i), tw = std::min(kTile, W - j);
      Tile tile;
      tile.T = Tz; tile.h = th / kRatio; tile.w = tw / kRatio;
      const std::vector<uint16_t> z = encode_tile(px, T, H, W, j, i, th, tw);
      tile.v.resize(z.size());
      for (size_t q = 0; q < z.size(); q++) tile.v[q] = bf2f(z[q]);
      row.push_back(std::move(tile));
    }
    rows.push_back(std::move(row));
  }
  int oy = 0;
  for (size_t i = 0; i < rows.size(); i++) {
    int ox = 0, rh = 0;
    for (size_t j = 0; j < rows[i].size(); j++) {
      Tile& tile = rows[i][j];
      if (i > 0) blend_v(rows[i - 1][j], tile, blend);
      if (j > 0) blend_h(rows[i][j - 1], tile, blend);
      const int ch = std::min(tile.h, sl), cw = std::min(tile.w, sl);
      for (int t = 0; t < Tz; t++)
        for (int y = 0; y < ch && oy + y < hl; y++)
          for (int x = 0; x < cw && ox + x < wl; x++)
            memcpy(&out[(((size_t)t * hl + oy + y) * wl + ox + x) * ZC], &tile.at(t, y, x, 0), ZC * 4);
      ox += cw;
      rh = ch;
    }
    oy += rh;
  }
  return out;
}

// ---------------- streaming decoder ----------------
void WanVideoVAE::decode_begin() {
  if (!loaded_ || !dec_) FAIL("Wan2.2 VAE decoder not loaded");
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
  Frames x = conv(z, d_pq, 1, 0, false, nullptr);
  x = tconv(x, d_conv1, cd.st[0], nullptr);
  x = res(x, d_mid0, cd);
  x = attn(x, d_attn);
  x = res(x, d_mid1, cd);
  for (const Up& L : d_up) {
    Frames copy = std::move(x);
    Frames h = res(copy, L.res[0], cd);
    for (size_t j = 1; j < L.res.size(); j++) h = res(h, L.res[j], cd);
    if (L.up) {
      if (L.tup && !cd.first) {  // (3, 1, 1) over [state ; frames] -> 2C channels = frames 2t, 2t + 1
        State& s = cd.st[L.ts];
        const int64_t n = h.px() * h.Cp;
        if (!s.prev || s.P != h.px()) {
          s.prev = DBuf((size_t)2 * n * 2, false);
          s.prev.zero();
          s.P = h.px();
        }
        Frames o = make(2 * h.T, h.H, h.W, L.tc0.cout, L.tc0.cout_p);
        std::vector<const bf16_t*> src = {s.prev.as<bf16_t>(), s.prev.as<bf16_t>() + n};
        for (int t = 0; t < h.T; t++) src.push_back(h.f(t));
        DBuf stk((size_t)3 * n * 2);
        for (int t = 0; t < h.T; t++) {
          kern::VaeStack a;
          for (int d = 0; d < 3; d++) a.src[d] = src[t + d];
          a.T = 1; a.taps = 3; a.P = h.px(); a.Cp = h.Cp; a.out = stk.as<bf16_t>();
          kern::vae_stack(a, st_main());
          for (int half = 0; half < 2; half++) {
            const Conv& tc = half ? L.tc1 : L.tc0;
            kern::ConvParams p{};
            p.in = stk.as<bf16_t>(); p.H = h.H; p.W = h.W; p.Cin = 3 * h.Cp;
            p.w = tc.w.as<bf16_t>(); p.Cout = tc.cout_p; p.kh = 1; p.kw = 1; p.stride = 1;
            p.Ho = h.H; p.Wo = h.W; p.bias = tc.b.as<float>();
            p.out = o.f(2 * t + half);
            rt::conv2d(p, st_main());
          }
        }
        state_push(s.prev, n, src.data() + 2, h.T);
        h = std::move(o);
      }
      h = conv(h, L.rs, 1, 1, true, nullptr);  // nearest 2x + 3 x 3
      const int drop = cd.first ? L.ft - 1 : 0;
      Frames sc = make(copy.T * L.ft - drop, copy.H * L.fs, copy.W * L.fs, h.C, h.Cp);
      if (sc.T != h.T || sc.H != h.H || sc.W != h.W) FAIL("wan vae: up shortcut %dx%dx%d vs %dx%dx%d", sc.T, sc.H, sc.W, h.T, h.H, h.W);
      kern::vae_dupup_t(copy.f(0), copy.T, copy.H, copy.W, copy.C, copy.Cp, h.C, h.Cp, L.ft, L.fs, drop, sc.f(0), st_main());
      kern::add_bf16(h.f(0), sc.f(0), h.f(0), (int64_t)h.T * h.px() * h.Cp, st_main());
    }
    x = std::move(h);
  }
  x = norm(x, d_head_g, true);
  return tconv(x, d_head, cd.st[d_nst - 1], nullptr);
}

int WanVideoVAE::decode_chunk(const float* lat, int n, int h, int w, std::vector<float>& out) {
  if (!decoding_) decode_begin();
  int m = 0;
  for (int i = 0; i < n; i++) {
    // z / inv_std + mean in bf16
    std::vector<uint16_t> zb((size_t)h * w * 64, 0);
    for (int64_t p = 0; p < (int64_t)h * w; p++)
      for (int c = 0; c < ZC; c++) {
        const float mean = bfr(kMean[c]), inv = bfr(1.f / bfr(kStd[c]));
        const float z = bfr(lat[((size_t)i * h * w + p) * ZC + c]);
        zb[p * 64 + c] = f2bf(bfr(z / inv) + mean);
      }
    Frames z = make(1, h, w, ZC, 64);
    h2d(z.f(0), zb.data(), zb.size() * 2);
    Frames y = dec_frame(z, dcd_);
    dcd_.first = false;
    const std::vector<uint16_t> yb = download<uint16_t>(y.f(0), (size_t)y.T * y.px() * y.Cp);
    const int H2 = 2 * y.H, W2 = 2 * y.W;
    const size_t base = out.size();
    out.resize(base + (size_t)y.T * H2 * W2 * 3);
    for (int t = 0; t < y.T; t++)
      for (int yy = 0; yy < y.H; yy++)
        for (int xx = 0; xx < y.W; xx++) {
          const uint16_t* s = yb.data() + (((size_t)t * y.H + yy) * y.W + xx) * y.Cp;
          for (int dy = 0; dy < 2; dy++)
            for (int dx = 0; dx < 2; dx++)
              for (int c = 0; c < 3; c++) {
                const float v = std::min(1.f, std::max(-1.f, bf2f(s[c * 4 + dx * 2 + dy])));
                out[base + (((size_t)t * H2 + 2 * yy + dy) * W2 + 2 * xx + dx) * 3 + c] = v;
              }
        }
    m += y.T;
  }
  return m;
}

}  // namespace korat
