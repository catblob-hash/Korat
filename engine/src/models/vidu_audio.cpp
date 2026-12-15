// Vidu S3 Avatar audio conditioning, see vidu_audio.h.
#include "core/os.h"
#include "models/vidu_audio.h"
#include "runtime/ops.h"
#include <cinttypes>
#include <algorithm>
#include <cmath>
#include <fstream>
#include <nlohmann/json.hpp>

namespace korat {

namespace kv = kern::vidu;
static inline float bfr(float v) { return bf2f(f2bf(v)); }

static bool is_dir(const std::string& p) { return os::is_dir(p); }

// ---------------- DAC encoder (fp32) ----------------
// weight-normed Conv1d: w = g * v / ||v|| per output channel (legacy weight_g / weight_v or parametrizations)
DacEncoder::C1 DacEncoder::load_conv(const SafeTensors& st, const std::string& p, int stride, int pad, int dil) {
  std::vector<float> v, g;
  std::vector<int64_t> shape;
  if (st.has(p + ".weight_v")) {
    v = st.to_f32(p + ".weight_v");
    g = st.to_f32(p + ".weight_g");
    shape = st.info(p + ".weight_v").shape;
  } else if (st.has(p + ".parametrizations.weight.original1")) {
    v = st.to_f32(p + ".parametrizations.weight.original1");
    g = st.to_f32(p + ".parametrizations.weight.original0");
    shape = st.info(p + ".parametrizations.weight.original1").shape;
  } else {
    v = st.to_f32(p + ".weight");
    shape = st.info(p + ".weight").shape;
  }
  C1 c;
  c.cout = (int)shape[0];
  c.cin = (int)shape[1];
  c.kw = (int)shape[2];
  c.stride = stride;
  c.pad = pad;
  c.dil = dil;
  const size_t per = (size_t)c.cin * c.kw;
  std::vector<float> wk(per * c.cout);
  for (int o = 0; o < c.cout; o++) {
    float scale = 1.f;
    if (!g.empty()) {
      float ss = 0.f;  // torch norm_except_dim in fp32
      for (size_t i = 0; i < per; i++) ss += v[o * per + i] * v[o * per + i];
      scale = g[o] / std::sqrt(ss);
    }
    for (int ci = 0; ci < c.cin; ci++)
      for (int k = 0; k < c.kw; k++) wk[((size_t)k * c.cin + ci) * c.cout + o] = v[o * per + (size_t)ci * c.kw + k] * scale;
  }
  c.w = upload(wk, false);
  std::vector<float> b(c.cout, 0.f);
  if (st.has(p + ".bias")) b = st.to_f32(p + ".bias");
  c.b = upload(b, false);
  bytes_ += c.w.size() + c.b.size();
  return c;
}

void DacEncoder::load(const std::string& path) {
  unload();
  const std::string dir = is_dir(path) ? path : path.substr(0, os::last_sep(path));
  const std::string file = is_dir(path) ? path + "/model.safetensors" : path;
  nlohmann::json cfg = nlohmann::json::object();
  if (std::ifstream f(dir + "/config.json"); f) cfg = nlohmann::json::parse(f);
  if (cfg.value("sample_rate", 48000) != 48000 || cfg.value("downsampling_ratio", 960) != 960)
    FAIL("%s: the 48 kHz / 960 DAC expected", path.c_str());
  latent_ = cfg.value("latent_dim", 64);
  SafeTensors st(file);
  const std::vector<int> strides = cfg.contains("encoder") ? cfg["encoder"].value("strides", std::vector<int>{4, 5, 6, 8})
                                                           : std::vector<int>{4, 5, 6, 8};
  const std::string e = "encoder.encoder.block.";
  convs_.push_back(load_conv(st, e + "0", 1, 3, 1));
  auto alpha = [&](const std::string& n) {
    Op o;
    o.alpha = upload(st.to_f32(n + ".alpha"), false);
    return o;
  };
  for (size_t b = 0; b < strides.size(); b++) {
    const std::string p = e + std::to_string(b + 1) + ".block.";
    const int dils[3] = {1, 3, 9};
    for (int u = 0; u < 3; u++) {
      const std::string q = p + std::to_string(u) + ".block.";
      Op a = alpha(q + "0");
      a.conv = (int)convs_.size();
      a.res_begin = true;
      convs_.push_back(load_conv(st, q + "1", 1, 3 * dils[u], dils[u]));
      ops_.push_back(std::move(a));
      Op c = alpha(q + "2");
      c.conv = (int)convs_.size();
      c.res_end = true;
      convs_.push_back(load_conv(st, q + "3", 1, 0, 1));
      ops_.push_back(std::move(c));
    }
    Op d = alpha(p + "3");
    d.conv = (int)convs_.size();
    const int s = strides[b];
    convs_.push_back(load_conv(st, p + "4", s, (s + 1) / 2, 1));
    ops_.push_back(std::move(d));
  }
  Op f = alpha(e + std::to_string(strides.size() + 1));
  f.conv = (int)convs_.size();
  convs_.push_back(load_conv(st, e + std::to_string(strides.size() + 2), 1, 1, 1));
  ops_.push_back(std::move(f));
  convs_.push_back(load_conv(st, "encoder.proj_out", 1, 0, 1));
  mean_.assign(latent_, 0.f);
  std_.assign(latent_, 1.f);
  if (cfg.value("norm_latents", false)) {
    const std::vector<float> m = cfg["latents_mean"].get<std::vector<float>>(), var = cfg["latents_var"].get<std::vector<float>>();
    for (int i = 0; i < latent_; i++) {
      mean_[i] = m[i];
      std_[i] = std::sqrt(var[i]);  // torch.tensor(var).sqrt() in fp32
    }
  }
  sync();
  LOGI("DAC audio encoder loaded from %s: %zu convolutions, %.0f MiB", file.c_str(), convs_.size(), bytes_ / 1048576.0);
}

void DacEncoder::unload() {
  convs_.clear();
  ops_.clear();
  bytes_ = 0;
}

void DacEncoder::run(const C1& c, const float* x, int64_t L, float* y, int64_t& Lout, bool add) {
  kern::vidu::Conv1d a;
  a.x = x; a.L = L; a.ldx = c.cin; a.Cin = c.cin;
  a.w = c.w.as<float>(); a.b = c.b.as<float>();
  a.Cout = c.cout; a.kw = c.kw; a.stride = c.stride; a.pad = c.pad; a.dil = c.dil;
  Lout = (L + 2 * c.pad - c.dil * (c.kw - 1) - 1) / c.stride + 1;
  a.Lout = Lout; a.ldy = c.cout; a.add = add ? 1 : 0; a.y = y;
  kv::conv1d(a, st_main());
}

std::vector<float> DacEncoder::encode(const float* wave, int64_t L, int64_t stride) {
  if (!loaded()) FAIL("DAC encoder not loaded");
  std::vector<float> in((size_t)L * 2);
  for (int64_t i = 0; i < L; i++) {
    in[i * 2] = wave[i];
    in[i * 2 + 1] = wave[stride + i];
  }
  DBuf x0 = upload(in);
  int64_t Lc = L, Ln = 0;
  int C = convs_[0].cout;
  DBuf x((size_t)L * C * 4);
  run(convs_[0], x0.as<float>(), L, x.as<float>(), Ln);
  size_t op = 0;
  DBuf t, u;
  while (op < ops_.size()) {
    const Op& o = ops_[op];
    const C1& c = convs_[o.conv];
    t = DBuf((size_t)Lc * C * 4);
    kv::snake(x.as<float>(), Lc, C, o.alpha.as<float>(), t.as<float>(), st_main());
    if (o.res_begin) {  // residual unit: x + conv1(snake(conv7(snake(x))))
      const Op& o2 = ops_[op + 1];
      const C1& c2 = convs_[o2.conv];
      u = DBuf((size_t)Lc * c.cout * 4);
      run(c, t.as<float>(), Lc, u.as<float>(), Ln);
      kv::snake(u.as<float>(), Lc, c.cout, o2.alpha.as<float>(), u.as<float>(), st_main());
      run(c2, u.as<float>(), Lc, x.as<float>(), Ln, true);
      op += 2;
      continue;
    }
    DBuf y((size_t)((Lc + 2 * c.pad) / c.stride + 2) * c.cout * 4);
    run(c, t.as<float>(), Lc, y.as<float>(), Ln);
    x = std::move(y);
    Lc = Ln;
    C = c.cout;
    op++;
  }
  const C1& pj = convs_.back();
  DBuf z((size_t)Lc * pj.cout * 4);
  run(pj, x.as<float>(), Lc, z.as<float>(), Ln);
  const std::vector<float> h = download<float>(z.as<float>(), (size_t)Lc * pj.cout);
  std::vector<float> out((size_t)Lc * latent_);
  for (int64_t i = 0; i < Lc; i++)
    for (int c = 0; c < latent_; c++) out[i * latent_ + c] = (h[i * pj.cout + c] - mean_[c]) / std_[c];
  return out;
}

// ---------------- wav2vec2 (bf16 module) ----------------
void Wav2Vec2::load(const std::string& path) {
  unload();
  const std::string file = is_dir(path) ? path + "/model.safetensors" : path;
  SafeTensors st(file);
  const std::string pre = st.has("wav2vec2.feature_projection.projection.weight") ? "wav2vec2." : "";
  // the bf16 model: every parameter rounded to bf16
  auto f32b = [&](const std::string& n) {
    std::vector<float> v = st.to_f32(n);
    for (auto& x : v) x = bfr(x);
    return v;
  };
  auto dev = [&](const std::vector<float>& v) {
    bytes_ += v.size() * 4;
    return upload(v, false);
  };
  for (int i = 0; st.has(pre + strf("feature_extractor.conv_layers.%d.conv.weight", i)); i++) {
    const std::string n = pre + strf("feature_extractor.conv_layers.%d.conv.weight", i);
    const TInfo& t = st.info(n);
    const int Co = (int)t.shape[0], Ci = (int)t.shape[1], kw = (int)t.shape[2];
    const std::vector<float> w = f32b(n);
    std::vector<float> wk((size_t)Co * Ci * kw);
    for (int o = 0; o < Co; o++)
      for (int c = 0; c < Ci; c++)
        for (int k = 0; k < kw; k++) wk[((size_t)k * Ci + c) * Co + o] = w[((size_t)o * Ci + c) * kw + k];
    fw_.push_back(dev(wk));
    fk_.push_back(kw);
    fs_.push_back(i == 0 ? 5 : 2);
  }
  if (fw_.size() != 7) FAIL("%s: 7 feature convolutions expected", file.c_str());
  gn_w_ = dev(f32b(pre + "feature_extractor.conv_layers.0.layer_norm.weight"));
  gn_b_ = dev(f32b(pre + "feature_extractor.conv_layers.0.layer_norm.bias"));
  fp_lnw_ = dev(f32b(pre + "feature_projection.layer_norm.weight"));
  fp_lnb_ = dev(f32b(pre + "feature_projection.layer_norm.bias"));
  const WConv keep{WT::BF16};
  proj_ = load_linear(st, pre + "feature_projection.projection", keep);
  D_ = proj_.N;
  // positional convolution: weight norm over dim 2, computed in bf16 (g / ||v|| rounded, then v * it rounded)
  {
    const std::string n = pre + "encoder.pos_conv_embed.conv.";
    std::vector<float> v = f32b(n + "weight_v"), g = f32b(n + "weight_g");
    const TInfo& t = st.info(n + "weight_v");
    const int Co = (int)t.shape[0], Cig = (int)t.shape[1], kw = (int)t.shape[2], G = Co / Cig;
    std::vector<float> wk((size_t)Co * Cig * kw);
    for (int k = 0; k < kw; k++) {
      double ss = 0;
      for (int o = 0; o < Co; o++)
        for (int c = 0; c < Cig; c++) ss += (double)v[((size_t)o * Cig + c) * kw + k] * v[((size_t)o * Cig + c) * kw + k];
      const float ratio = bfr(g[k] / bfr((float)std::sqrt(ss)));
      for (int o = 0; o < Co; o++)
        for (int c = 0; c < Cig; c++) {
          const int gi = o / (Co / G), oo = o % (Co / G);
          wk[(((size_t)gi * kw + k) * Cig + c) * (Co / G) + oo] = bfr(v[((size_t)o * Cig + c) * kw + k] * ratio);
        }
    }
    pos_w_ = dev(wk);
    pos_b_ = dev(f32b(n + "bias"));
  }
  enc_lnw_ = dev(f32b(pre + "encoder.layer_norm.weight"));
  enc_lnb_ = dev(f32b(pre + "encoder.layer_norm.bias"));
  for (int l = 0; st.has(pre + strf("encoder.layers.%d.attention.q_proj.weight", l)); l++) {
    const std::string b = pre + strf("encoder.layers.%d.", l);
    Layer L;
    L.q = load_linear(st, b + "attention.q_proj", keep);
    L.k = load_linear(st, b + "attention.k_proj", keep);
    L.v = load_linear(st, b + "attention.v_proj", keep);
    L.o = load_linear(st, b + "attention.out_proj", keep);
    L.ff1 = load_linear(st, b + "feed_forward.intermediate_dense", keep);
    L.ff2 = load_linear(st, b + "feed_forward.output_dense", keep);
    L.ln1w = dev(f32b(b + "layer_norm.weight"));
    L.ln1b = dev(f32b(b + "layer_norm.bias"));
    L.ln2w = dev(f32b(b + "final_layer_norm.weight"));
    L.ln2b = dev(f32b(b + "final_layer_norm.bias"));
    bytes_ += L.q.bytes() * 4 + L.ff1.bytes() * 2;
    layers_.push_back(std::move(L));
  }
  F_ = layers_.empty() ? 0 : layers_[0].ff1.N;
  H_ = D_ / 64;
  sync();
  LOGI("wav2vec2 loaded from %s: %zu layers x %d, %.0f MiB", file.c_str(), layers_.size(), D_, bytes_ / 1048576.0);
}

void Wav2Vec2::unload() {
  fw_.clear();
  fk_.clear();
  fs_.clear();
  layers_.clear();
  proj_ = Linear();
  bytes_ = 0;
}

// official sinc_resample (torch-only windowed sinc), 48 kHz -> 16 kHz, fp32
static std::vector<float> sinc_resample_3to1(const std::vector<float>& x) {
  const int orig = 3, nw = 1, lpw = 6;
  const double rolloff = 0.99;
  const float base = (float)(std::min(orig, nw) * rolloff);
  const int width = (int)std::ceil(lpw * orig / (double)base);
  std::vector<float> ker;
  for (int i = -width; i < width + orig; i++) {
    float t = ((float)0 / (float)nw + (float)i / (float)orig) * base;
    t = std::min((float)lpw, std::max(-(float)lpw, t));
    const float c = std::cos(t * (float)(M_PI / lpw / 2));  // python scalars fold in double, then one fp32 multiply
    const float window = c * c;
    t = t * (float)M_PI;
    const float scale = (float)(std::min(orig, nw) * rolloff / orig);
    const float k = t == 0.f ? 1.f : std::sin(t) / t;
    ker.push_back(k * window * scale);
  }
  const int64_t L = (int64_t)x.size(), Lout = (int64_t)std::ceil((double)nw * L / orig);
  std::vector<float> out(Lout);
  for (int64_t o = 0; o < Lout; o++) {
    float s = 0.f;
    for (size_t j = 0; j < ker.size(); j++) {
      const int64_t p = o * orig + (int64_t)j - width;
      if (p >= 0 && p < L) s += x[p] * ker[j];
    }
    out[o] = s;
  }
  return out;
}

static int64_t feature_len(int64_t n, const std::vector<int>& k, const std::vector<int>& s) {
  for (size_t i = 0; i < k.size(); i++) n = (n - k[i]) / s[i] + 1;
  return std::max(n, int64_t(0));
}

std::vector<float> Wav2Vec2::encode(const float* wave, int64_t L, int64_t stride) {
  if (!loaded()) FAIL("wav2vec2 not loaded");
  std::vector<float> mono(L);
  for (int64_t i = 0; i < L; i++) mono[i] = (wave[i] + wave[stride + i]) / 2.f;
  const int64_t target = std::max(int64_t(1), (int64_t)std::nearbyint((double)L / 48000.0 * 50));
  std::vector<float> a = sinc_resample_3to1(mono);
  // just enough zero samples for the feature convolutions to emit `target` frames
  if (feature_len((int64_t)a.size(), fk_, fs_) < target) {
    int64_t lo = (int64_t)a.size(), hi = lo + (target - feature_len(lo, fk_, fs_)) * fs_[0];
    while (feature_len(hi, fk_, fs_) < target) hi += fs_[0];
    while (lo + 1 < hi) {
      const int64_t mid = (lo + hi) / 2;
      if (feature_len(mid, fk_, fs_) >= target) hi = mid;
      else lo = mid;
    }
    a.resize(hi, 0.f);
  }
  // Wav2Vec2FeatureExtractor: zero mean, unit variance (+1e-7), then bf16
  {
    double m = 0;
    for (float v : a) m += v;
    m /= (double)a.size();
    double var = 0;
    for (float v : a) var += ((double)v - m) * ((double)v - m);
    var /= (double)a.size();
    const float mf = (float)m, sd = (float)std::sqrt(var + 1e-7);
    for (auto& v : a) v = bfr((v - mf) / sd);
  }
  DBuf x = upload(a);
  int64_t Lc = (int64_t)a.size();
  int C = 1;
  for (size_t i = 0; i < fw_.size(); i++) {
    kern::vidu::Conv1d c;
    c.x = x.as<float>(); c.L = Lc; c.ldx = C; c.Cin = C;
    c.w = fw_[i].as<float>(); c.Cout = 512; c.kw = fk_[i]; c.stride = fs_[i];
    c.Lout = (Lc - fk_[i]) / fs_[i] + 1; c.ldy = 512; c.round_bf16 = 1;
    DBuf y((size_t)c.Lout * 512 * 4);
    c.y = y.as<float>();
    kv::conv1d(c, st_main());
    if (i == 0) kv::chan_norm(y.as<float>(), c.Lout, 512, gn_w_.as<float>(), gn_b_.as<float>(), 1e-5f, true, y.as<float>(), st_main());
    else kv::gelu_f32(y.as<float>(), c.Lout * 512, st_main());
    x = std::move(y);
    Lc = c.Lout;
    C = 512;
  }
  const int T = (int)Lc, D = D_;
  // feature projection: LayerNorm -> Linear
  DBuf n((size_t)T * 512 * 2), h((size_t)T * D * 2);
  kern::layernorm(x.as<float>(), false, 512, T, 512, fp_lnw_.as<float>(), fp_lnb_.as<float>(), 1e-5f, n.as<bf16_t>(), 512, st_main());
  auto lin = [&](const Linear& l, const bf16_t* in, int64_t ldi, int M, bf16_t* out, int64_t ldo, bool add) {
    kern::GemmOut o;
    o.out = out; o.ldo = ldo; o.mode = add ? kern::OutMode::AddBF16 : kern::OutMode::StoreBF16;
    linear_any(l, in, ldi, M, o, WT::BF16);
  };
  lin(proj_, n.as<bf16_t>(), 512, T, h.as<bf16_t>(), D, false);
  // positional convolution (grouped, k 128, pad 64, last frame dropped) -> GELU, added
  {
    DBuf hf((size_t)T * D * 4), pf((size_t)(T + 1) * D * 4);
    kern::bf16_to_f32(h.as<bf16_t>(), hf.as<float>(), (int64_t)T * D, st_main());
    kern::vidu::Conv1d c;
    c.x = hf.as<float>(); c.L = T; c.ldx = D; c.Cin = D;
    c.w = pos_w_.as<float>(); c.b = pos_b_.as<float>(); c.Cout = D; c.groups = 16; c.kw = 128; c.stride = 1; c.pad = 64;
    c.Lout = T + 1; c.ldy = D; c.round_bf16 = 1; c.y = pf.as<float>();
    kv::conv1d(c, st_main());
    kv::gelu_f32(pf.as<float>(), (int64_t)T * D, st_main());
    // hidden + pos (bf16 add)
    DBuf pb((size_t)T * D * 2);
    kern::f32_to_bf16(pf.as<float>(), pb.as<bf16_t>(), (int64_t)T * D, st_main());
    kern::add_bf16(h.as<bf16_t>(), pb.as<bf16_t>(), h.as<bf16_t>(), (int64_t)T * D, st_main());
  }
  DBuf h2((size_t)T * D * 2);
  kern::layernorm(h.as<bf16_t>(), true, D, T, D, enc_lnw_.as<float>(), enc_lnb_.as<float>(), 1e-5f, h2.as<bf16_t>(), D, st_main());
  std::swap(h, h2);
  DBuf qkv((size_t)T * 3 * D * 2), att((size_t)T * D * 2), ff((size_t)T * F_ * 2);
  for (const Layer& Ly : layers_) {
    lin(Ly.q, h.as<bf16_t>(), D, T, qkv.as<bf16_t>(), 3 * D, false);
    lin(Ly.k, h.as<bf16_t>(), D, T, qkv.as<bf16_t>() + D, 3 * D, false);
    lin(Ly.v, h.as<bf16_t>(), D, T, qkv.as<bf16_t>() + 2 * D, 3 * D, false);
    kern::AttnArgs at;
    const bf16_t* b = qkv.as<bf16_t>();
    at.q = b; at.q_ts = 3 * D; at.q_hs = 64;
    at.ka = b + D; at.va = b + 2 * D; at.a_ts = 3 * D; at.a_hs = 64; at.lenA = T;
    at.kb = b + D; at.vb = b + 2 * D; at.b_ts = 3 * D; at.b_hs = 64; at.lenB = 0;
    at.o = att.as<bf16_t>(); at.o_ts = D; at.o_hs = 64;
    at.Mq = T; at.heads = H_; at.heads_per_kv = 1; at.d = 64; at.scale = 0.125f;
    rt::attention(at, st_main());
    lin(Ly.o, att.as<bf16_t>(), D, T, h.as<bf16_t>(), D, true);  // residual
    kern::layernorm(h.as<bf16_t>(), true, D, T, D, Ly.ln1w.as<float>(), Ly.ln1b.as<float>(), 1e-5f, h2.as<bf16_t>(), D, st_main());
    lin(Ly.ff1, h2.as<bf16_t>(), D, T, ff.as<bf16_t>(), F_, false);
    kv::gelu(ff.as<bf16_t>(), F_, T, F_, ff.as<bf16_t>(), F_, st_main());
    lin(Ly.ff2, ff.as<bf16_t>(), F_, T, h2.as<bf16_t>(), D, true);  // residual
    kern::layernorm(h2.as<bf16_t>(), true, D, T, D, Ly.ln2w.as<float>(), Ly.ln2b.as<float>(), 1e-5f, h.as<bf16_t>(), D, st_main());
  }
  if (T < target) FAIL("wav2vec2: %d frames < %" PRId64 "", T, target);
  const std::vector<uint16_t> hb = download<uint16_t>(h.as<bf16_t>(), (size_t)target * D);
  std::vector<float> out(hb.size());
  for (size_t i = 0; i < hb.size(); i++) out[i] = bf2f(hb[i]);
  return out;
}

// ---------------- _build_avatar_audio ----------------
std::vector<float> vidu_avatar_audio(DacEncoder& dac, Wav2Vec2& w2v, const float* wave, int64_t L, double duration) {
  if (std::fabs(duration * 2 - std::round(duration * 2)) > 1e-6) FAIL("Vidu Avatar: the duration must be in 0.5 s steps");
  constexpr int64_t kChunk = 24000, kHead = 8000, kRatio = 960, kTok = 25, kOv = 5;
  int64_t target = std::max(int64_t(1), (int64_t)(duration * 48000));
  target = (target + kChunk - 1) / kChunk * kChunk;
  // [2][head + body]: silent head, the body clamped to [-1, 1], cut or zero-padded
  const int64_t N = kHead + target;
  std::vector<float> all((size_t)2 * N, 0.f);
  for (int c = 0; c < 2; c++)
    for (int64_t i = 0; i < std::min(L, target); i++) all[(size_t)c * N + kHead + i] = std::min(1.f, std::max(-1.f, wave[(size_t)c * L + i]));
  std::vector<float> lat = dac.encode(all.data(), kHead, N);  // the head alone
  const float* body = all.data() + kHead;
  const int64_t bt = target / kRatio;
  for (int64_t s = 0; s < bt; s += kTok) {
    const int64_t e = std::min(bt, s + kTok);
    const int64_t left = std::max(int64_t(0), (s - kOv) * kRatio), right = std::min(target, (e + kOv) * kRatio);
    const std::vector<float> z = dac.encode(body + left, right - left, N);
    const int64_t drop = s - left / kRatio;
    lat.insert(lat.end(), z.begin() + drop * 64, z.begin() + (drop + e - s) * 64);
  }
  const std::vector<float> sp = w2v.encode(all.data(), N, N);
  const int64_t T = (int64_t)lat.size() / 64;
  if ((int64_t)sp.size() / 768 != T) FAIL("Vidu Avatar audio: %" PRId64 " DAC tokens vs %zu speech frames", T, sp.size() / 768);
  std::vector<float> out((size_t)T * 832);
  for (int64_t t = 0; t < T; t++) {
    std::copy(lat.begin() + t * 64, lat.begin() + (t + 1) * 64, out.begin() + t * 832);
    std::copy(sp.begin() + t * 768, sp.begin() + (t + 1) * 768, out.begin() + t * 832 + 64);
  }
  return out;
}

}  // namespace korat
