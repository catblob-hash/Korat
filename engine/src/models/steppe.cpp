#include "models/steppe.h"
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <nlohmann/json.hpp>
#include "arch/steppe.h"
#include "core/parallel.h"
#include "runtime/ops.h"

namespace korat {

static constexpr float kLog2e = 1.4426950408889634f, kEps = 1e-6f;
static constexpr int kFreq = 256;
// tokens at a time: in the attention, the feed forward, through all blocks (clips). KORAT_STEPPE_ROWS (tests): one number for all of them
static int64_t rows_at_a_time(int64_t n) { static const char* e = getenv("KORAT_STEPPE_ROWS"); return e ? atoll(e) : n; }
static const int64_t kAttnRows = rows_at_a_time(65536), kFfnRows = rows_at_a_time(16384), kStream = rows_at_a_time(131072);


static const float kWanSpace[16] = {0.129f, 0.221f, 0.170f, 0.153f, 0.334f, 0.249f, 0.156f, 0.212f, 0.141f, 0.161f, 0.131f, 0.228f, 0.207f, 0.338f, 0.140f, 0.214f};
static const float kWanTime[16] = {0.211f, 0.360f, 0.248f, 0.285f, 0.417f, 0.349f, 0.236f, 0.299f, 0.222f, 0.302f, 0.218f, 0.387f, 0.375f, 0.469f, 0.244f, 0.300f};


struct SteppeFile { std::string from, to, kind, config; };
static SteppeFile file_info(const SafeTensors& st) {
  const auto& md = st.metadata();
  auto get = [&](const char* k) { auto it = md.find(k); return it == md.end() ? std::string() : it->second; };
  SteppeFile f;
  if (!get("steppe.format").empty()) {
    f.to = get("steppe.latent_space"); f.from = get("steppe.source_latent_space"); f.kind = get("steppe.kind"); f.config = get("steppe.model_config");
    if (f.from.empty()) f.from = f.to;
    return f;
  }
  const std::string vae = get("vae"), a = get("architecture");
  f.config = get("model_config");
  if (f.config.empty()) return {};
  struct { const char *arch, *from, *to, *kind; } known[] = {{"WanUpscalerTransformer", "wan_2_1", "wan_2_1", "flow"}, {"WanStudentTransformer", "wan_2_1", "wan_2_1", "single_step"},
    {"FluxUpscalerTransformer", "flux_2", "flux_2", "flow"}, {"FluxStudentTransformer", "flux_2", "flux_2", "single_step"},
    {"H3TranslatorTransformer", "h3_image", "flux_2", "flow"}, {"H3StudentTransformer", "h3_image", "flux_2", "single_step"}};
  for (auto& k : known)
    if ((a.empty() ? "WanUpscalerTransformer" : a) == k.arch && vae == k.from) return {k.from, k.to, k.kind, f.config};
  return {};
}
bool Steppe::is(const SafeTensors& st) {
  const SteppeFile f = file_info(st);
  return (f.to == "flux_2" && (f.from == "flux_2" || f.from == "h3_image")) || (f.to == "wan_2_1" && f.from == f.to);
}

Steppe::Dense Steppe::dense(const SafeTensors& st, const std::string& p) {
  Dense d;
  const auto& s = st.info(p + ".weight").shape;
  d.n = (int)s[0]; d.k = (int)s[1];
  const std::vector<float> w = st.to_f32(p + ".weight");
  d.w.resize(w.size());  // by columns: a column times a number at a time
  for (int n = 0; n < d.n; n++) for (int k = 0; k < d.k; k++) d.w[(size_t)k * d.n + n] = w[(size_t)n * d.k + k];
  d.b = st.to_f32(p + ".bias");
  return d;
}
std::vector<float> Steppe::apply(const Dense& d, const std::vector<float>& x) {
  if ((int)x.size() != d.k) FAIL("steppe: a layer of %d inputs gets %zu", d.k, x.size());
  std::vector<float> y = d.b;
  float* o = y.data();
  for (int k = 0; k < d.k; k++) {
    const float v = x[k], *w = d.w.data() + (size_t)k * d.n;
    for (int n = 0; n < d.n; n++) o[n] += v * w[n];
  }
  return y;
}
std::vector<float> Steppe::silu(std::vector<float> v) {
  for (float& x : v) x = (float)(x / (1. + std::exp(-(double)x)));
  return v;
}
// sines and cosines of v x scale, then a layer, SiLU, a layer
std::vector<float> Steppe::embed(const Dense* mlp, float v, float scale) const {
  std::vector<float> e(kFreq);
  for (int i = 0; i < kFreq / 2; i++) {
    const double a = (double)(v * scale) * std::exp(-std::log(10000.) * i / (kFreq / 2));
    e[i] = (float)std::sin(a);
    e[i + kFreq / 2] = (float)std::cos(a);
  }
  return apply(mlp[1], silu(apply(mlp[0], e)));
}
std::vector<float> Steppe::unit(std::vector<float> c) {
  double s = 0;
  for (float v : c) s += (double)v * v;
  const double r = 1. / std::sqrt(s / c.size() + 1.1920928955078125e-07);  // (torch rms_norm: the type's own eps)
  for (float& v : c) v = (float)(v * r);
  return c;
}
std::vector<float> Steppe::condition(float sigma, float sharpness, float guidance) const {
  std::vector<float> c = embed(sigma_, sigma, 1000.f);
  const std::vector<float> h = sharpness >= 0 ? embed(hff_, sharpness, 1000.f) : null_;
  for (int i = 0; i < E_; i++) c[i] += h[i];
  if (guided_) {
    const std::vector<float> g = embed(guide_, guidance - 1.f, 500.f);
    for (int i = 0; i < E_; i++) c[i] += g[i];
  }
  return unit(std::move(c));
}

const Steppe::Mods& Steppe::mods(const std::vector<float>& cond) {
  if (cond == mods_of_ && mods_.v) return mods_;
  const std::vector<float> c = silu(cond);
  const int parts = time_ ? 3 : 2, L = (int)blocks_.size();
  std::vector<float> v((size_t)L * 9 * D_);
  parallel_for(L, 0, [&](int64_t l) {
    const std::vector<float> m = apply(blocks_[l].mod, c);  // shift, scale, gate of each part
    for (int p = 0; p < parts; p++) {
      const int to = p == parts - 1 ? 2 : p;                // attention, frames, feed forward
      float* o = v.data() + ((size_t)l * 3 + to) * 3 * D_;
      const float* s = m.data() + (size_t)p * 3 * D_;
      for (int d = 0; d < D_; d++) o[d] = 1.f + s[D_ + d], o[D_ + d] = s[d], o[2 * D_ + d] = s[2 * D_ + d];
    }
  });
  const std::vector<float> o = apply(outmod_, c);
  std::vector<float> a(D_), b(o.begin(), o.begin() + D_);
  for (int d = 0; d < D_; d++) a[d] = 1.f + o[D_ + d];
  mods_.v = upload(v, false); mods_.af = upload(a, false); mods_.bf = upload(b, false);
  mods_of_ = cond;
  return mods_;
}

Conv Steppe::load_up(const SafeTensors& st, const std::string& n, int S) {  // its channels c 4 + place become pixels: the rows as depth_to_space reads them, place first
  const std::vector<float> w = st.to_f32(n + ".weight"), b = st.to_f32(n + ".bias");
  Conv c;
  c.cin = c.cin_p = S; c.cout = c.cout_p = 4 * S; c.k = 3;
  if (w.size() != (size_t)4 * S * S * 9 || S % 32) FAIL("%s: unexpected %s", st.path().c_str(), n.c_str());
  auto src = [&](int o) { return (size_t)(o % S * 4 + o / S); };
  conv_weights(c, false, [&](int o, uint16_t* d) {
    const float* r = w.data() + src(o) * S * 9;
    for (int t = 0; t < 9; t++)
      for (int i = 0; i < S; i++) *d++ = f2bf(r[i * 9 + t]);
  });
  std::vector<float> v(4 * S);
  for (int o = 0; o < 4 * S; o++) v[o] = b[src(o)];
  c.b = upload(v, false);
  return c;
}

void Steppe::load(const std::string& path, const StagePrec& prec) {
  if (loaded_ && path == path_ && prec == prec_) return;
  unload();
  Timer tm;
  SafeTensors st(path);
  if (!is(st)) FAIL("%s is no Steppe upscaler of FLUX.2's or Wan 2.1's latents", path.c_str());
  const SteppeFile f = file_info(st);
  from_ = f.from; to_ = f.to;
  guided_ = f.kind == "single_step";
  time_ = to_ == "wan_2_1";
  C_ = time_ ? 16 : 32;
  Cs_ = from_ == "h3_image" ? 24 : C_;
  prec_ = prec;
  std::vector<float> std1(C_, 1.f);
  try {
    const auto j = nlohmann::json::parse(f.config);
    if (j.contains("residual_std")) std1 = j["residual_std"].get<std::vector<float>>();
    if (j.value("base_mlp_hidden", 0)) FAIL("%s: base_mlp_hidden is not supported", path.c_str());
    if (j.value("head_dim", 64) != 64) FAIL("%s: heads of %d", path.c_str(), j.value("head_dim", 64));
  } catch (nlohmann::json::exception& e) { FAIL("%s: its configuration: %s", path.c_str(), e.what()); }
  if (time_) std1.assign(kWanSpace, kWanSpace + 16);
  if ((int)std1.size() != C_) FAIL("%s: %zu numbers for %d channels", path.c_str(), std1.size(), C_);
  std_ = std1;
  std_time_.assign(kWanTime, kWanTime + 16);
  mean_.assign(C_, 0.f);
  if (Cs_ != C_) {  // the translator: a fixed convolution in place of the bilinear enlargement, and the residual's own statistics
    base_w_ = st.to_f32("linear_base.weight"); base_b_ = st.to_f32("linear_base.bias");
    mean_ = st.to_f32("residual_mean"); std_ = st.to_f32("residual_std");
    if (base_w_.size() != (size_t)4 * C_ * Cs_ * 9 || base_b_.size() != (size_t)4 * C_ || (int)mean_.size() != C_ || (int)std_.size() != C_) FAIL("%s: unexpected linear base", path.c_str());
  }
  const WConv conv = prec.conv();
  const std::string qkv = time_ ? "spatial_qkv" : "qkv", out = time_ ? "spatial_output" : "attention_output";
  D_ = linear_nk(st, "output").second;
  H_ = D_ / 64;
  auto pair = [&](Dense* d, const std::string& p) { d[0] = dense(st, p + ".0"); d[1] = dense(st, p + ".2"); };
  pair(sigma_, "conditioning.sigma_projection");
  pair(hff_, "conditioning.hff_projection");
  if (guided_) pair(guide_, "conditioning.guidance_projection");
  if (time_) pair(frame_, "frame_projection");
  null_ = st.to_f32("conditioning.null_hff");
  E_ = (int)null_.size();
  outmod_ = dense(st, "output_modulation.1");
  if (D_ % 256 || outmod_.n != 2 * D_ || sigma_[1].n != E_ || (guided_ && guide_[1].n != E_)) FAIL("%s: unexpected shapes", path.c_str());
  auto count = [&](const Conv& c) { bytes_ += c.w.size() + c.wf.size() + c.wz.size() + c.b.size(); };
  auto nrm = [&](const std::string& n) { return Norm{load_vec_f32(st, n + ".weight"), load_vec_f32(st, n + ".bias")}; };
  RowPlace dit;
  dit.use = sched::WeightUse::Dit;
  UploadBatch batch;
  {
    UploadBatch::Use use(batch);
    in_ = load_conv(st, "input_conv");
    const std::string s = "source_encoder.";
    src_in_ = load_conv(st, s + "input_conv");
    S_ = src_in_.cout;
    for (int i = 0; st.has(s + strf("blocks.%d.conv_first.weight", i)); i++) {
      const std::string p = s + strf("blocks.%d.", i);
      src_.push_back({nrm(p + "norm_first"), nrm(p + "norm_second"), load_conv(st, p + "conv_first"), load_conv(st, p + "conv_second")});
      count(src_.back().c1), count(src_.back().c2);
    }
    src_n_ = nrm(s + (time_ ? "spatial_norm" : "upsample_norm"));
    src_up_ = load_up(st, s + (time_ ? "spatial_upsample" : "upsample"), S_);
    src_out_ = conv_linear(load_conv(st, s + "output", false, true));
    if (time_) src_ph_ = conv_linear(load_conv(st, s + "temporal_phases", false, true));
    count(in_), count(src_in_), count(src_up_);
    last_ = load_linear(st, "output", WConv{WT::BF16});
    for (int l = 0; st.has(strf("blocks.%d.", l) + qkv + ".weight"); l++) {
      const std::string p = strf("blocks.%d.", l);
      Block b;
      b.qkv = load_linear_placed(st, {p + qkv}, conv, true, dit);
      b.out = load_linear_placed(st, {p + out}, conv, true, dit);
      b.up = load_linear_placed(st, {p + "feed_forward_input"}, conv, true, dit);
      b.down = load_linear_placed(st, {p + "feed_forward_output"}, conv, true, dit);
      std::vector<float> nw = st.to_f32(p + "query_norm.weight"), kw = st.to_f32(p + "key_norm.weight"), t = st.to_f32(p + "relative_bias");
      if (nw.size() != 64 || kw.size() != 64 || t.size() != (size_t)H_ * 225 || b.qkv.N != 3 * D_) FAIL("%s: unexpected attention in block %d", path.c_str(), l);
      nw.insert(nw.end(), kw.begin(), kw.end());
      b.nw = upload(nw, false);
      std::vector<float> tab((size_t)H_ * kern::kWindow8Table);
      for (int h = 0; h < H_; h++)
        for (int q = 0; q < 64; q++)
          for (int k = 0; k < 64; k++) tab[(size_t)h * kern::kWindow8Table + kern::window8_place(q, k)] = t[(size_t)h * 225 + (q / 8 - k / 8 + 7) * 15 + q % 8 - k % 8 + 7] * kLog2e;
      b.table = upload(tab, false);
      F_ = b.down.K;
      const std::vector<float> dw = st.to_f32(p + "feed_forward_conv.weight");
      if (dw.size() != (size_t)F_ * 9 || F_ % 16) FAIL("%s: unexpected feed forward in block %d", path.c_str(), l);
      std::vector<uint16_t> dv((size_t)9 * F_);
      for (int c = 0; c < F_; c++) for (int i = 0; i < 9; i++) dv[(size_t)i * F_ + c] = f2bf(dw[(size_t)c * 9 + i]);
      b.dw = upload(dv, false);
      b.db = load_vec_f32(st, p + "feed_forward_conv.bias");
      if (time_) {
        b.tin = load_linear_placed(st, {p + "temporal_input"}, conv, true, dit);
        b.tout = load_linear_placed(st, {p + "temporal_output"}, conv, true, dit);
        const std::vector<float> w = st.to_f32(p + "temporal_weight");  // [0]: the frame's own, [1]: the one before
        if (w.size() != (size_t)2 * D_) FAIL("%s: a mixture of %zu frames", path.c_str(), w.size() / D_);
        std::vector<float> v(w.begin() + D_, w.end());
        v.insert(v.end(), w.begin(), w.begin() + D_);
        b.tw = upload(v, false);
      }
      b.mod = dense(st, p + "modulation.1");
      if (b.mod.n != (time_ ? 9 : 6) * D_ || b.mod.k != E_) FAIL("%s: unexpected modulation in block %d", path.c_str(), l);
      bytes_ += b.qkv.bytes() + b.out.bytes() + b.up.bytes() + b.down.bytes() + b.tin.bytes() + b.tout.bytes() + b.table.size() + b.dw.size();
      blocks_.push_back(std::move(b));
    }
    std::vector<float> m((size_t)3 * kern::kWindow8Table);  // places from opposite sides of the map share a moved window at its end: they do not see each other
    for (int e = 1; e <= 3; e++)
      for (int q = 0; q < 64; q++)
        for (int k = 0; k < 64; k++)
          m[(size_t)(e - 1) * kern::kWindow8Table + kern::window8_place(q, k)] = ((e & 1) && (q / 8 >= 4) != (k / 8 >= 4)) || ((e & 2) && (q % 8 >= 4) != (k % 8 >= 4)) ? -INFINITY : 0.f;
    mask_ = upload(m, false);
  }
  batch.wait();
  sync();
  path_ = path;
  loaded_ = true;
  LOGI("Steppe loaded from %s: %s%s, %s, %d blocks of %d, %s, %.2f GiB, %.0f ms", path.c_str(), from_.c_str(), from_ == to_ ? "" : (" -> " + to_).c_str(), guided_ ? "one step" : "flow",
       (int)blocks_.size(), D_, mode_desc().c_str(), bytes_ / 1073741824.0, tm.ms());
}

size_t Steppe::work_bytes(int T, int h, int w, const Settings& s) const {
  const int64_t P = (int64_t)(s.space ? 2 * h + 8 : h + 8) * (s.space ? 2 * w + 8 : w + 8), To = s.time ? 2 * T - 1 : T;
  const int64_t M = std::min(To * P, std::max(kStream, 2 * P)), a = std::min(M, std::max(kAttnRows, (int64_t)8 * (2 * w + 8)));
  size_t n = (size_t)M * D_ * 4 + (size_t)a * D_ * 10 + (size_t)std::min(M, 2 * kFfnRows) * F_ * 4;
  if (time_ && To > 1) n += (size_t)M * D_ * 8 + (To * P > M ? (size_t)blocks_.size() * P * D_ * 2 : 0);
  n += (size_t)P * S_ * 12 + (size_t)(T * (P / 4)) * S_ * 2;
  return n + (64ull << 20);
}

// ---------------------------------------------------------------- the source
// the latent at the other size: frames by the causal rule (frame j from (j + 1) / 2), pixels bilinear with the half-pixel rule; the translator's own convolution
std::vector<float> Steppe::larger(const std::vector<float>& z, int T, int h, int w, int To, bool space) const {
  const int H = space ? 2 * h : h, W = space ? 2 * w : w;
  std::vector<float> y((size_t)To * H * W * C_);
  if (Cs_ != C_) {
    parallel_for((int64_t)To * h, 0, [&](int64_t i) {
      const int t = (int)(i / h), r = (int)(i % h);
      std::vector<double> s(4 * C_);
      for (int c = 0; c < w; c++) {
        for (int o = 0; o < 4 * C_; o++) s[o] = base_b_[o];
        for (int u = 0; u < 3; u++)
          for (int v = 0; v < 3; v++) {
            const float* p = z.data() + (((size_t)t * h + std::clamp(r + u - 1, 0, h - 1)) * w + std::clamp(c + v - 1, 0, w - 1)) * Cs_;
            for (int o = 0; o < 4 * C_; o++)
              for (int k = 0; k < Cs_; k++) s[o] += (double)base_w_[((size_t)o * Cs_ + k) * 9 + u * 3 + v] * p[k];
          }
        for (int o = 0; o < 4 * C_; o++) y[(((size_t)t * H + 2 * r + (o % 4 >> 1)) * W + 2 * c + (o & 1)) * C_ + o / 4] = (float)s[o];
      }
    });
    return y;
  }
  parallel_for((int64_t)To * H, 0, [&](int64_t i) {
    const int t = (int)(i / H), r = (int)(i % H), ts = To == T ? t : (t + 1) / 2;
    const float* src = z.data() + (size_t)ts * h * w * C_;
    float* d = y.data() + (size_t)i * W * C_;
    if (!space) { std::copy_n(src + (size_t)r * w * C_, (size_t)w * C_, d); return; }
    auto side = [](int i, int n, int& a, int& b, float& f) {  // (i + 0.5) / 2 - 0.5
      a = std::clamp((i + 1) / 2 - 1, 0, n - 1); b = std::clamp((i + 1) / 2, 0, n - 1);
      f = i & 1 ? 0.25f : 0.75f;
    };
    int y0, y1, x0, x1;
    float fy, fx;
    side(r, h, y0, y1, fy);
    for (int c = 0; c < W; c++) {
      side(c, w, x0, x1, fx);
      const float *a = src + ((size_t)y0 * w + x0) * C_, *b = src + ((size_t)y0 * w + x1) * C_, *e = src + ((size_t)y1 * w + x0) * C_, *g = src + ((size_t)y1 * w + x1) * C_;
      for (int k = 0; k < C_; k++) d[(size_t)c * C_ + k] = (1 - fy) * ((1 - fx) * a[k] + fx * b[k]) + fy * ((1 - fx) * e[k] + fx * g[k]);
    }
  });
  return y;
}

void Steppe::norm(const Norm& n, const bf16_t* x, int64_t P, bf16_t* y) const {
  DBuf s(kern::group_norm_scratch(P, S_));
  kern::group_norm(x, P, S_, S_, 32, n.w.as<float>(), n.b.as<float>(), kEps, true, y, s.as<float>(), st_main());
}
void Steppe::conv(const Conv& c, const bf16_t* x, int H, int W, bf16_t* y, const float* bias, const bf16_t* resid) const {
  kern::ConvParams p{};
  p.H = p.Ho = H; p.W = p.Wo = W; p.Cin = c.cin_p; p.Cout = c.cout_p;
  p.w = c.w.as<bf16_t>(); p.wf = c.wf.as<bf16_t>(); p.wz = c.wz.as<uint16_t>(); p.kh = p.kw = 3; p.stride = 1; p.pad_t = p.pad_l = 1; p.bias = bias ? bias : c.b.as<float>();
  p.in = x; p.out = y; p.resid = resid;
  rt::conv2d(p, st_main());
}

void Steppe::enlarge(const bf16_t* x, int h, int w, bf16_t* y) const {
  kern::ConvParams p{};
  p.H = p.Ho = h; p.W = p.Wo = w; p.Cin = S_; p.Cout = 4 * S_; p.w = src_up_.w.as<bf16_t>(); p.wf = src_up_.wf.as<bf16_t>(); p.wz = src_up_.wz.as<uint16_t>(); p.kh = p.kw = 3; p.stride = 1; p.pad_t = p.pad_l = 1;
  p.bias = src_up_.b.as<float>(); p.in = x;
  kern::D2SArgs d;
  d.H = h; d.W = w; d.C = S_; d.y = y; d.Cp = S_;
  DBuf up((size_t)4 * h * w * S_ * 2);
  p.out = up.as<bf16_t>(); d.x = up.as<bf16_t>();
  const bool one = rt::conv_d2s(p, d);
  rt::conv2d(p, st_main());
  if (!one) rt::depth_to_space(d, st_main());
}

// what does not change from step to step: the latent at the new size, each source frame's features at the old one
Steppe::Source Steppe::source(const std::vector<float>& z, int T, int h, int w, int To, bool space) const {
  Source s;
  s.To = To; s.H = space ? 2 * h : h; s.W = space ? 2 * w : w;
  s.base = larger(z, T, h, w, To, space);
  const int64_t P = (int64_t)h * w;
  const int Cp = src_in_.cin_p;
  std::vector<uint16_t> b((size_t)T * P * Cp);
  for (int64_t i = 0; i < T * P; i++) for (int c = 0; c < Cs_; c++) b[(size_t)i * Cp + c] = f2bf(z[(size_t)i * Cs_ + c]);
  const DBuf d = upload(b);
  DBuf t1((size_t)P * S_ * 2);
  for (int t = 0; t < T; t++) {
    DBuf x((size_t)P * S_ * 2);
    conv(src_in_, d.as<bf16_t>() + (size_t)t * P * Cp, h, w, x.as<bf16_t>());
    for (const Res& r : src_) {
      norm(r.n1, x.as<bf16_t>(), P, t1.as<bf16_t>());
      DBuf y((size_t)P * S_ * 2);
      conv(r.c1, t1.as<bf16_t>(), h, w, y.as<bf16_t>());
      norm(r.n2, y.as<bf16_t>(), P, t1.as<bf16_t>());
      conv(r.c2, t1.as<bf16_t>(), h, w, y.as<bf16_t>(), nullptr, x.as<bf16_t>());
      x = std::move(y);
    }
    if (space) norm(src_n_, x.as<bf16_t>(), P, x.as<bf16_t>());
    s.f.push_back(std::move(x));
  }
  return s;
}

// ---------------------------------------------------------------- blocks. m: scale + 1, shift, gate
void Steppe::attention(const Block& b, float* x, int T, int H, int W, int sy, int sx, const float* m) const {
  const int64_t P = (int64_t)H * W;
  const WT act = prec_.act(b.qkv.wt), acto = prec_.act(b.out.wt);
  QAct qa, qo;
  DBuf qkv, o;
  kern::Window8Args a;
  a.W = W; a.heads = H_; a.ld = 3 * D_; a.sx = sx; a.nw = b.nw.as<float>(); a.eps = kEps; a.table = b.table.as<float>(); a.mask = mask_.as<float>(); a.rope = rope_.as<float>();
  kern::GemmOut g;
  auto project = [&](const float* from, int64_t rows, int64_t to) {  // rows of q, k, v
    quant_act_seg(qa, from, D_, (int)rows, D_, 0, (int)rows, kern::Pro::LayerNormAB, m, m + D_, kEps, b.qkv, act);
    g = {};
    g.out = qkv.as<bf16_t>() + to * 3 * D_; g.ldo = 3 * D_; g.mode = kern::OutMode::StoreBF16;
    linear(b.qkv, qa, g);
  };
  auto add = [&](const QAct& q, int r0, int64_t rows, float* to) {
    g = {};
    g.out = to; g.ldo = D_; g.mode = kern::OutMode::ResidGateF32; g.gate = m + 2 * D_;
    linear_rows(b.out, q, r0, (int)rows, g);
  };
  if (P <= kAttnRows) {  // whole frames, some at a time: the kernel moves the windows
    const int n = (int)std::max<int64_t>(1, std::min<int64_t>(T, kAttnRows / P));
    qkv = DBuf((size_t)n * P * 3 * D_ * 2);
    const kern::Layout ol = act_in_layout(b.out, acto, WT::BF16, false);
    o = DBuf(act_in_bytes((int)(n * P), D_));
    for (int t = 0; t < T; t += n) {
      const int k = std::min(n, T - t);
      float* y = x + (size_t)t * P * D_;
      project(y, k * P, 0);
      a.T = k; a.H = H; a.sy = sy; a.edge = rope_ ? 0 : (sy ? 1 : 0) + (sx ? 2 : 0); a.qkv = qkv.as<bf16_t>(); a.o = o.get(); a.ldo = D_; a.ol = ol;
      kern::window8(a, st_main());
      quant_act(qo, o.get(), D_, (int)(k * P), D_, kern::Pro::BF16, nullptr, 0.f, b.out, acto, false, ol);
      add(qo, 0, k * P, y);
    }
    return;
  }
  // a large picture: bands of whole rows of windows, the last one's rows from both ends of it
  const int band = (int)std::max<int64_t>(8, kAttnRows / W / 8 * 8);
  qkv = DBuf((size_t)band * W * 3 * D_ * 2);
  o = DBuf((size_t)band * W * D_ * 2);
  for (int t = 0; t < T; t++)
    for (int s = 0; s < H; s += band) {
      const int n = std::min(band, H - s), first = std::min(s + sy + n, H) - (s + sy);  // rows in front of the lower edge
      float* y = x + (size_t)t * P * D_;
      project(y + (size_t)(s + sy) * W * D_, (int64_t)first * W, 0);
      if (first < n) project(y, (int64_t)(n - first) * W, (int64_t)first * W);
      a.T = 1; a.H = n; a.sy = 0; a.edge = rope_ ? 0 : (sy && s + n == H ? 1 : 0) + (sx ? 2 : 0); a.qkv = qkv.as<bf16_t>(); a.o = o.get(); a.ldo = D_; a.ol = kern::Layout::Rows;
      kern::window8(a, st_main());
      for (int part = 0; part < (first < n ? 2 : 1); part++) {
        const int64_t rows = (int64_t)(part ? n - first : first) * W;
        quant_act(qo, o.as<bf16_t>() + (part ? (size_t)first * W * D_ : 0), D_, (int)rows, D_, kern::Pro::BF16, nullptr, 0.f, b.out, acto);
        add(qo, 0, rows, part ? y : y + (size_t)(s + sy) * W * D_);
      }
    }
}

// a gate and a value of every place, its value and the frame's before mixed. prev: the values of the frame in front of these (null: the clip's first), left there for the next ones
void Steppe::frames(const Block& b, float* x, int T, int64_t P, const float* m, DBuf* prev, bool more) const {
  const int M = (int)(T * P);
  const WT act = prec_.act(b.tin.wt), acto = prec_.act(b.tout.wt);
  QAct qa, qo;
  quant_act_seg(qa, x, D_, M, D_, 0, M, kern::Pro::LayerNormAB, m, m + D_, kEps, b.tin, act);
  DBuf gv((size_t)M * 2 * D_ * 2), o(act_in_bytes(M, D_));
  kern::GemmOut g;
  g.out = gv.get(); g.ldo = 2 * D_; g.mode = kern::OutMode::StoreBF16;
  linear(b.tin, qa, g);
  const kern::Layout ol = act_in_layout(b.tout, acto, WT::BF16, false);
  kern::TimeMixArgs a;
  a.x = gv.as<bf16_t>(); a.ldx = 2 * D_; a.prev = prev->as<bf16_t>(); a.w = b.tw.as<float>(); a.T = T; a.D = D_; a.P = P; a.y = o.get(); a.ldy = D_; a.ol = ol;
  kern::time_mix(a, st_main());
  if (more) {
    DBuf keep((size_t)P * D_ * 2);
    HIP_CHECK(hipMemcpy2DAsync(keep.get(), (size_t)D_ * 2, gv.as<bf16_t>() + ((size_t)(T - 1) * P * 2 + 1) * D_, (size_t)D_ * 4, (size_t)D_ * 2, (size_t)P, hipMemcpyDeviceToDevice, st_main()));
    *prev = std::move(keep);
  }
  quant_act(qo, o.get(), D_, M, D_, kern::Pro::BF16, nullptr, 0.f, b.tout, acto, false, ol);
  g = {};
  g.out = x; g.ldo = D_; g.mode = kern::OutMode::ResidGateF32; g.gate = m + 2 * D_;
  linear(b.tout, qo, g);
}

void Steppe::feed_forward(const Block& b, float* x, int T, int H, int W, const float* m) const {
  const int64_t P = (int64_t)H * W;
  const WT act = prec_.act(b.up.wt), actd = prec_.act(b.down.wt);
  const kern::Layout hl = act_in_layout(b.down, actd, WT::BF16, false);
  QAct qa, qd;
  kern::GemmOut g;
  DBuf h, o;
  auto up = [&](const float* from, int64_t rows, int64_t to) {
    if (rows <= 0) return;
    quant_act_seg(qa, from, D_, (int)rows, D_, 0, (int)rows, kern::Pro::LayerNormAB, m, m + D_, kEps, b.up, act);
    g = {};
    g.out = h.as<bf16_t>() + to * F_; g.ldo = F_; g.mode = kern::OutMode::StoreBF16;
    linear(b.up, qa, g);
  };
  auto down = [&](float* to, int64_t rows) {
    quant_act(qd, o.get(), F_, (int)rows, F_, kern::Pro::BF16, nullptr, 0.f, b.down, actd, false, hl);
    g = {};
    g.out = to; g.ldo = D_; g.mode = kern::OutMode::ResidGateF32; g.gate = m + 2 * D_;
    linear(b.down, qd, g);
  };
  kern::DwGeluArgs a;
  a.W = W; a.C = F_; a.w = b.dw.as<bf16_t>(); a.bias = b.db.as<float>(); a.ldy = F_; a.ol = hl;
  if (P <= kFfnRows) {
    const int n = (int)std::max<int64_t>(1, std::min<int64_t>(T, kFfnRows / P));
    h = DBuf((size_t)n * P * F_ * 2);
    o = DBuf(act_in_bytes((int)(n * P), F_));
    a.x = h.as<bf16_t>(); a.H = a.Ho = H; a.y = o.get();
    for (int t = 0; t < T; t += n) {
      const int k = std::min(n, T - t);
      float* y = x + (size_t)t * P * D_;
      up(y, k * P, 0);
      a.T = k;
      kern::dw_gelu(a, st_main());
      down(y, k * P);
    }
    return;
  }
  // bands of rows, each with the row above and below it: made before the rows change, those the last band had are kept
  const int band = (int)std::max<int64_t>(4, kFfnRows / W);
  const size_t rb = (size_t)W * F_ * 2;
  h = DBuf((size_t)(band + 2) * rb);
  o = DBuf(act_in_bytes(band * W, F_));
  a.x = h.as<bf16_t>(); a.y = o.get();
  for (int t = 0; t < T; t++) {
    float* y = x + (size_t)t * P * D_;
    int lo = 0, have = 0;  // the rows in h
    for (int s = 0; s < H; s += band) {
      const int e = std::min(H, s + band), from = std::max(0, s - 1), to = std::min(H, e + 1);
      if (s) HIP_CHECK(hipMemcpyDtoDAsync((hipDeviceptr_t)h.get(), (hipDeviceptr_t)((uint8_t*)h.get() + (size_t)(from - lo) * rb), (size_t)(have - from) * rb, st_main()));
      if (!s) have = 0;
      up(y + (size_t)have * W * D_, (int64_t)(to - have) * W, (int64_t)(have - from) * W);
      lo = from, have = to;
      a.H = to - from; a.pt = s ? 0 : 1; a.Ho = e - s;
      kern::dw_gelu(a, st_main());
      down(y + (size_t)s * W * D_, (int64_t)(e - s) * W);
    }
    a.pt = 1;
  }
}

// rows [above, above + core) of maps of H rows, x as it is: their answers onto y [T][core][W][D]. Behind the last row, and in front of the first where nothing is above, the map ends
void Steppe::feed_rows(const Block& b, const float* x, float* y, int T, int H, int W, int above, int core, const float* m) const {
  const int64_t P = (int64_t)H * W, Q = (int64_t)core * W;
  const int n = (int)std::clamp<int64_t>(kFfnRows / P, 1, T);
  const WT act = prec_.act(b.up.wt), actd = prec_.act(b.down.wt);
  const kern::Layout hl = act_in_layout(b.down, actd, WT::BF16, false);
  QAct qa, qd;
  DBuf h((size_t)n * P * F_ * 2), o(act_in_bytes((int)(n * Q), F_));
  for (int t = 0; t < T; t += n) {
    const int k = std::min(n, T - t);
    quant_act_seg(qa, x + (size_t)t * P * D_, D_, (int)(k * P), D_, 0, (int)(k * P), kern::Pro::LayerNormAB, m, m + D_, kEps, b.up, act);
    kern::GemmOut g;
    g.out = h.get(); g.ldo = F_; g.mode = kern::OutMode::StoreBF16;
    linear(b.up, qa, g);
    kern::DwGeluArgs a;
    a.x = h.as<bf16_t>(); a.T = k; a.H = H; a.W = W; a.C = F_; a.w = b.dw.as<bf16_t>(); a.bias = b.db.as<float>(); a.pt = above ? 0 : 1; a.Ho = core; a.y = o.get(); a.ldy = F_; a.ol = hl;
    kern::dw_gelu(a, st_main());
    quant_act(qd, o.get(), F_, (int)(k * Q), F_, kern::Pro::BF16, nullptr, 0.f, b.down, actd, false, hl);
    g = {};
    g.out = y + (size_t)t * Q * D_; g.ldo = D_; g.mode = kern::OutMode::ResidGateF32; g.gate = m + 2 * D_;
    linear(b.down, qd, g);
  }
}

// ---------------------------------------------------------------- one evaluation: x [To][H][W][C] -> the velocity
std::vector<float> Steppe::pass(const std::vector<float>& x, const Mods& m, const Source& s, int T, int h, int w, bool space) const {
  const int H = s.H, W = s.W, To = s.To;
  const int64_t P = (int64_t)H * W;
  static const bool timed = getenv("KORAT_STEPPE_TIME") != nullptr;
  Timer tm;
  auto lap = [&](const char* what) { if (timed) { sync(); LOGI("steppe %s %.2f ms", what, tm.ms()); tm.reset(); } };
  if (H % 8 || W % 8) FAIL("steppe: a grid of %d x %d", W, H);
  const bool later = To != T;                                               // frames double
  const int per = later ? 2 : 1, chunk = (int)std::max<int64_t>(1, kStream / (P * per));  // source frames at a time
  std::vector<float> out((size_t)To * P * C_);
  std::vector<DBuf> prev(blocks_.size());
  for (int first = 0; first < T; first += chunk) {
    const int last = std::min(T, first + chunk), t0 = later ? std::max(0, 2 * first - 1) : first, t1 = later ? 2 * last - 1 : last, n = t1 - t0;
    const int M = (int)(n * P);
    DBuf tk((size_t)M * D_ * 4);
    {
      const int Cp = in_.cin_p;
      DBuf pair, mix, both, in((size_t)P * D_ * 2);
      // a source frame's features at the new size, the frame's own or the one kept
      auto features = [&](int f, DBuf& to) {
        if (!space) return s.f[f].as<bf16_t>();
        if (!to) to = DBuf((size_t)P * S_ * 2);
        enlarge(s.f[f].as<bf16_t>(), h, w, to.as<bf16_t>());
        return to.as<bf16_t>();
      };
      DBuf ring[2];
      int held[2] = {-1, -1};
      auto feature = [&](int f) {
        DBuf& b = ring[f & 1];
        if (!space) return features(f, b);
        if (held[f & 1] != f) features(f, b), held[f & 1] = f;
        return b.as<bf16_t>();
      };
      for (int t = t0; t < t1; t++) {
        std::vector<uint16_t> v((size_t)P * Cp);
        const float *a = x.data() + (size_t)t * P * C_, *b = s.base.data() + (size_t)t * P * C_;
        parallel_ranges(P, 4096, [&](int64_t i0, int64_t i1) { for (int64_t i = i0; i < i1; i++) for (int c = 0; c < C_; c++) v[(size_t)i * Cp + c] = f2bf(a[i * C_ + c]), v[(size_t)i * Cp + C_ + c] = f2bf(b[i * C_ + c]); });
        const DBuf d = upload(v);
        conv(in_, d.as<bf16_t>(), H, W, in.as<bf16_t>());
        float* y = tk.as<float>() + (size_t)(t - t0) * P * D_;
        kern::bf16_to_f32(in.as<bf16_t>(), y, P * D_, st_main());
        if (time_) {  // the frame's place in the clip
          const DBuf e = upload(embed(frame_, (float)t, 1.f), false);
          kern::add_row_vec(y, D_, (int)P, D_, e.as<float>(), st_main());
        }
        kern::GemmOut g;
        g.out = y; g.ldo = D_; g.mode = kern::OutMode::AddF32;
        const int f = later ? (t + 1) / 2 : t;
        const bf16_t* own = feature(f);
        if (!later || !t) {
          linear_any(src_out_, own, S_, (int)P, g);
          continue;
        }
        // frames 2 k - 1 and 2 k: the source's k and a correction made of it and the one before, each its own half of the layer
        if (t & 1 || !mix) {
          if (!pair) pair = DBuf((size_t)P * 2 * S_ * 2), mix = DBuf((size_t)P * 2 * S_ * 4), both = DBuf((size_t)P * 2 * S_ * 2);
          auto lay = [&](DBuf& to, const bf16_t* l, const bf16_t* r) {
            for (int k = 0; k < 2; k++)
              HIP_CHECK(hipMemcpy2DAsync(to.as<bf16_t>() + k * S_, (size_t)S_ * 4, k ? r : l, (size_t)S_ * 2, (size_t)S_ * 2, (size_t)P, hipMemcpyDeviceToDevice, st_main()));
          };
          lay(both, own, own);
          lay(pair, own, feature(f - 1));
          kern::bf16_to_f32(both.as<bf16_t>(), mix.as<float>(), P * 2 * S_, st_main());
          kern::GemmOut c;
          c.out = mix.get(); c.ldo = 2 * S_; c.mode = kern::OutMode::AddF32;
          linear_any(src_ph_, pair.as<bf16_t>(), 2 * S_, (int)P, c);
          kern::f32_to_bf16(mix.as<float>(), both.as<bf16_t>(), P * 2 * S_, st_main());
        }
        linear_any(src_out_, both.as<bf16_t>() + (t & 1 ? 0 : S_), 2 * S_, (int)P, g);
      }
    }
    auto dump = [&](const char* what, int l) {
      static const char* d = getenv("KORAT_DUMP_DIR");
      if (!d || first) return;
      const auto v = download<float>(tk.get(), (size_t)M * D_);
      if (FILE* f = fopen(strf("%s/%s%d.f32", d, what, l).c_str(), "wb")) { fwrite(v.data(), 4, v.size(), f); fclose(f); }
    };
    dump("embed", 0);
    lap("embedding");
    for (size_t l = 0; l < blocks_.size(); l++) {
      const float* v = m.v.as<float>() + l * 9 * D_;
      attention(blocks_[l], tk.as<float>(), n, H, W, l % 2 ? 4 : 0, v);
      dump("attn", (int)l);
      if (To > 1) frames(blocks_[l], tk.as<float>(), n, P, v + 3 * D_, &prev[l], last < T), dump("frames", (int)l);
      feed_forward(blocks_[l], tk.as<float>(), n, H, W, v + 6 * D_);
      dump("block", (int)l);
    }
    lap("blocks");
    DBuf xn((size_t)M * D_ * 2), vo((size_t)M * C_ * 4);
    kern::QuantArgs q;
    q.x = tk.get(); q.ldx = D_; q.M = M; q.K = D_; q.pro = kern::Pro::LayerNormAB; q.vec = m.af.as<float>(); q.vec2 = m.bf.as<float>(); q.eps = kEps; q.group = 0; q.q = nullptr;
    q.xo = xn.as<bf16_t>(); q.ldxo = D_;
    kern::quant_rows(q, st_main());
    kern::GemmOut g;
    g.out = vo.get(); g.ldo = C_; g.mode = kern::OutMode::StoreF32;
    linear_any(last_, xn.as<bf16_t>(), D_, M, g);
    const std::vector<float> r = download<float>(vo.get(), (size_t)M * C_);
    std::copy(r.begin(), r.end(), out.begin() + (size_t)t0 * P * C_);
  }
  return out;
}

std::vector<float> Steppe::velocity(const std::vector<float>& x, float sigma, const std::vector<float>& z, int T, int h, int w, int To, bool space, float sharpness, float guidance) {
  const Source s = source(z, T, h, w, To, space);
  return pass(x, mods(condition(sigma, sharpness, guidance)), s, T, h, w, space);
}

// ---------------------------------------------------------------- the sampler
Steppe::Out Steppe::stretch(const std::vector<float>& z, const std::vector<float>& noise, int T, int h, int w, int To, const Settings& s, const std::function<void()>& step,
                            const std::atomic<bool>& cancel) {
  const Source src = source(z, T, h, w, To, s.space);
  std::vector<float> x = noise;
  const int n = steps(s);
  const float shift = s.shift > 0 ? s.shift : time_ ? 4.f : 2.f;
  for (int i = 0; i < n; i++) {
    if (cancel.load()) return {};
    auto at = [&](int k) { const float u = 1.f - (float)k / (float)n; return guided_ ? 1.f - (float)k : shift * u / (1.f + (shift - 1.f) * u); };
    const float a = at(i), b = at(i + 1);
    std::vector<float> v = pass(x, mods(condition(a, s.sharpness, s.guidance)), src, T, h, w, s.space);
    if (!guided_ && s.guidance != 1.f) {
      const std::vector<float> u = pass(x, mods(condition(a, s.negative, 1.f)), src, T, h, w, s.space);
      for (size_t k = 0; k < v.size(); k++) v[k] = u[k] + s.guidance * (v[k] - u[k]);
    }
    for (size_t k = 0; k < x.size(); k++) x[k] = x[k] + (b - a) * v[k];
    step();
  }
  const std::vector<float>& sd = !s.space && time_ ? std_time_ : std_;
  for (size_t k = 0; k < x.size(); k++) x[k] = src.base[k] + mean_[k % C_] + sd[k % C_] * x[k];
  if (!s.space) std::copy_n(z.begin(), (size_t)h * w * C_, x.begin());  // (its first frame stays)
  return {std::move(x), To, src.H, src.W};
}

Steppe::Padded Steppe::padded(const std::vector<float>& z, int T, int h, int w, bool space) const {
  Padded p;
  const int mult = space ? 4 : 8, up = space ? 2 : 1;
  p.h = (h + mult - 1) / mult * mult; p.w = (w + mult - 1) / mult * mult; p.H = up * p.h; p.W = up * p.w;
  p.z.resize((size_t)T * p.h * p.w * Cs_);
  for (int t = 0; t < T; t++)
    for (int y = 0; y < p.h; y++)
      for (int x = 0; x < p.w; x++) std::copy_n(z.data() + (((size_t)t * h + std::min(y, h - 1)) * w + std::min(x, w - 1)) * Cs_, Cs_, p.z.data() + (((size_t)t * p.h + y) * p.w + x) * Cs_);
  return p;
}
std::vector<float> Steppe::drawn(const std::function<void(float*, size_t)>& randn, int To, int H, int W, float size) const {
  std::vector<float> noise((size_t)To * H * W * C_), g(noise.size());  // (drawn [C][T][H][W])
  randn(g.data(), g.size());
  const size_t N = (size_t)To * H * W;
  parallel_ranges((int64_t)N, 4096, [&](int64_t i0, int64_t i1) { for (int64_t i = i0; i < i1; i++) for (int c = 0; c < C_; c++) noise[(size_t)i * C_ + c] = size * g[(size_t)c * N + i]; });
  return noise;
}
Steppe::Out Steppe::cut(const std::vector<float>& z, int To, const Padded& p, int h, int w) const {
  Out o{{}, To, h, w};
  o.z.resize((size_t)To * h * w * C_);
  for (int t = 0; t < To; t++)
    for (int y = 0; y < h; y++) std::copy_n(z.data() + ((size_t)t * p.H + y) * p.W * C_, (size_t)w * C_, o.z.data() + ((size_t)t * h + y) * w * C_);
  return o;
}

Steppe::Out Steppe::run(const std::vector<float>& z, int T, int h, int w, const Settings& s, const std::function<void(float*, size_t)>& randn, const std::function<void(int, int)>& step,
                         const std::atomic<bool>& cancel) {
  if (!loaded_) FAIL("steppe: not loaded");
  if (z.size() != (size_t)T * h * w * Cs_) FAIL("steppe: %zu numbers for %d x %d x %d of %d channels", z.size(), T, h, w, Cs_);
  if (!s.space && !s.time) FAIL("steppe: neither the size nor the frame rate is to grow");
  if (s.time && !time_) FAIL("this upscaler takes pictures alone, not the frame rate");
  if ((s.time || T > 1) && !time_ && T > 1) FAIL("this upscaler takes pictures, not clips");
  if (s.time && T < 2) FAIL("a clip of one frame has no frame rate");
  Timer tm;
  // whole windows: the last row and column over again (the makers' replicate padding)
  const Padded pz = padded(z, T, h, w, s.space);
  const std::vector<float>& zp = pz.z;
  const int To = s.time ? 2 * T - 1 : T, hp = pz.h, wp = pz.w, H = pz.H, W = pz.W, up = s.space ? 2 : 1;
  const std::vector<float> noise = drawn(randn, To, H, W, s.noise >= 0 ? s.noise : s.space ? 1.f : 0.8f);
  // stretches of the clip, each with some frames in front of it that are seen again and dropped
  struct Part { int a, b, ta, tb, keep; };
  std::vector<Part> parts;
  if (s.window <= 0 || T <= s.window) {
    parts.push_back({0, T, 0, To, 0});
  } else {
    int before = 0, out = 0;
    for (int e = s.window;; e += s.window) {
      const int end = std::min(e, T), a = std::max(0, before - std::max(1, s.context)), k = s.time ? 2 : 1, tb = s.time ? 2 * end - 1 : end;
      parts.push_back({a, end, k * a, tb, out - k * a});
      before = end; out = tb;
      if (end == T) break;
    }
  }
  const size_t Pi = (size_t)hp * wp * Cs_, Po = (size_t)H * W * C_;
  const int all = (int)parts.size() * steps(s);
  int done = 0;
  std::vector<float> whole;
  for (const Part& p : parts) {
    Out r = stretch({zp.begin() + p.a * Pi, zp.begin() + p.b * Pi}, {noise.begin() + p.ta * Po, noise.begin() + p.tb * Po}, p.b - p.a, hp, wp, p.tb - p.ta, s, [&] { step(++done, all); }, cancel);
    if (r.z.empty()) return {};
    whole.insert(whole.end(), r.z.begin() + p.keep * Po, r.z.end());
  }
  Out o = cut(whole, To, pz, up * h, up * w);
  LOGI("Steppe: %d x %d x %d -> %d x %d x %d in %.1f ms", T, h, w, To, o.h, o.w, tm.ms());
  return o;
}

}  // namespace korat
