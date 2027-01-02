#include "models/steppe_film.h"
#include <cmath>
#include <cstdlib>
#include <memory>
#include "runtime/datapath/hostmem.h"
#include "runtime/datapath/pinned.h"
#include <nlohmann/json.hpp>
#include "arch/steppe.h"
#include "arch/vsr.h"
#include "core/parallel.h"
#include "runtime/ops.h"

namespace korat {

static constexpr float kEps = 1e-6f;
static constexpr int kC = 24, kEnd = 32;
// tokens a launch: the mixture of frames, attention over all frames, the ends of the network. KORAT_STEPPE_ROWS (tests): one number for all of them
static int64_t rows_at_a_time(int64_t n) { static const char* e = getenv("KORAT_STEPPE_ROWS"); return e ? atoll(e) : n; }
static const int64_t kMixRows = rows_at_a_time(131072), kWholeRows = rows_at_a_time(65536), kEndRows = rows_at_a_time(131072);

static bool film_file(const SafeTensors& st, bool& steps4) {
  const auto& md = st.metadata();
  auto get = [&](const char* k) { auto it = md.find(k); return it == md.end() ? std::string() : it->second; };
  if (!get("steppe.format").empty()) {
    steps4 = get("steppe.kind") == "multistep_student";
    return get("steppe.latent_space") == "h3_video" && get("steppe.source_latent_space").empty() && (steps4 || get("steppe.kind") == "flow");
  }
  const std::string a = get("architecture");
  steps4 = a == "H3VideoMultistepStudentTransformer";
  return get("vae") == "h3_video" && !get("model_config").empty() && (steps4 || a == "H3VideoUpscalerTransformer");
}
bool SteppeFilm::is(const SafeTensors& st) { bool b; return film_file(st, b); }

void SteppeFilm::load(const std::string& path, const StagePrec& prec) {
  if (loaded_ && path == path_ && prec == prec_) return;
  unload();
  Timer tm;
  SafeTensors st(path);
  if (!film_file(st, guided_)) FAIL("%s is no Steppe upscaler of MiniMax H3's video latents", path.c_str());
  from_ = to_ = "h3_video";
  time_ = true;
  C_ = Cs_ = kC;
  prec_ = prec;
  try {
    const auto& md = st.metadata();
    const auto j = nlohmann::json::parse(md.count("steppe.model_config") ? md.at("steppe.model_config") : md.at("model_config"));
    if (j.value("head_dim", 64) != 64) FAIL("%s: heads of %d", path.c_str(), j.value("head_dim", 64));
  } catch (nlohmann::json::exception& e) { FAIL("%s: its configuration: %s", path.c_str(), e.what()); }
  const WConv conv = prec.conv();
  D_ = linear_nk(st, "output").second;
  H_ = D_ / 64;
  auto pair = [&](Dense* d, const std::string& p) { d[0] = dense(st, p + ".0"); d[1] = dense(st, p + ".2"); };
  pair(sigma_, "conditioning.sigma_projection");
  pair(hff_, "conditioning.hff_projection");
  if (guided_) pair(guide_, "conditioning.guidance_projection");
  null_ = st.to_f32("conditioning.null_hff");
  E_ = (int)null_.size();
  modes_ = st.to_f32("conditioning.mode_embedding.weight");
  rmean_ = st.to_f32("residual_mean"); rstd_ = st.to_f32("residual_std");
  outmod_ = dense(st, "output_modulation.1");
  if (D_ % 256 || outmod_.n != 2 * D_ || sigma_[1].n != E_ || (guided_ && guide_[1].n != E_) || modes_.size() != (size_t)3 * E_ || rmean_.size() != 3 * kC || rstd_.size() != 3 * kC)
    FAIL("%s: unexpected shapes", path.c_str());
  auto count = [&](const Conv& c) { bytes_ += c.w.size() + c.wf.size() + c.wz.size() + c.b.size(); };
  auto nrm = [&](const std::string& n) { return Norm{load_vec_f32(st, n + ".weight"), load_vec_f32(st, n + ".bias")}; };
  RowPlace dit, qkv;
  dit.use = sched::WeightUse::Dit;
  qkv.use = sched::WeightUse::DitQkv;
  UploadBatch batch;
  {
    UploadBatch::Use use(batch);
    in_ = load_conv(st, "input_conv");
    phase_ = load_vec_f32(st, "phase_embedding.weight");
    const std::string s = "source_encoder.";
    src_in_ = load_conv(st, s + "input_conv");
    S_ = src_in_.cout;
    if (S_ != D_ || phase_.size() != (size_t)5 * D_ * 4) FAIL("%s: unexpected source encoder", path.c_str());
    for (int i = 0; st.has(s + strf("blocks.%d.conv_first.weight", i)); i++) {
      const std::string p = s + strf("blocks.%d.", i);
      src_.push_back({nrm(p + "norm_first"), nrm(p + "norm_second"), load_conv(st, p + "conv_first"), load_conv(st, p + "conv_second")});
      count(src_.back().c1), count(src_.back().c2);
    }
    src_n_ = nrm(s + "upsample_norm");
    src_up_ = load_up(st, s + "upsample", S_);
    src_out_ = conv_linear(load_conv(st, s + "output", false, true));
    src_ph_ = conv_linear(load_conv(st, s + "temporal_correction", false, true));
    if (src_ph_.K != 2 * S_ || src_ph_.N != S_) FAIL("%s: unexpected source encoder", path.c_str());
    count(in_), count(src_in_), count(src_up_);
    {
      RowPlace p = dit;
      p.to_n = kEnd;  // (24 rows are no whole fragments: noughts behind them)
      last_ = load_linear_placed(st, {"output"}, WConv{WT::BF16}, true, p);
    }
    for (int l = 0; st.has(strf("blocks.%d.qkv.weight", l)); l++) {
      const std::string p = strf("blocks.%d.", l), a = p + "spatiotemporal.";
      Block b;
      Whole o;
      auto norms = [&](const std::string& p) {
        std::vector<float> q = st.to_f32(p + "query_norm.weight"), k = st.to_f32(p + "key_norm.weight");
        if (q.size() != 64 || k.size() != 64) FAIL("%s: unexpected attention in block %d", path.c_str(), l);
        return std::make_pair(q, k);
      };
      b.qkv = load_linear_placed(st, {p + "qkv"}, conv, true, dit);
      b.out = load_linear_placed(st, {p + "attention_output"}, conv, true, dit);
      b.tin = load_linear_placed(st, {p + "temporal.input"}, conv, true, dit);
      b.tout = load_linear_placed(st, {p + "temporal.output"}, conv, true, dit);
      b.up = load_linear_placed(st, {p + "feed_forward_input"}, conv, true, dit);
      b.down = load_linear_placed(st, {p + "feed_forward_output"}, conv, true, dit);
      auto [q, k] = norms(p);
      q.insert(q.end(), k.begin(), k.end());
      b.nw = upload(q, false);
      F_ = b.down.K;
      const std::vector<float> dw = st.to_f32(p + "feed_forward_conv.weight"), tw = st.to_f32(p + "temporal.weight");  // tw: the frame before, the frame, the one behind
      if (b.qkv.N != 3 * D_ || b.tin.N != 2 * D_ || dw.size() != (size_t)F_ * 9 || F_ % 16 || tw.size() != (size_t)3 * D_) FAIL("%s: unexpected shapes in block %d", path.c_str(), l);
      std::vector<uint16_t> dv((size_t)9 * F_);
      for (int c = 0; c < F_; c++) for (int i = 0; i < 9; i++) dv[(size_t)i * F_ + c] = f2bf(dw[(size_t)c * 9 + i]);
      b.dw = upload(dv, false);
      b.db = load_vec_f32(st, p + "feed_forward_conv.bias");
      b.tw = upload(tw, false);
      b.mod = dense(st, p + "modulation.1");
      if (st.has(a + "qkv.weight")) {
        if (l % 2 == 0) FAIL("%s: attention over all frames in block %d, whose windows are not moved", path.c_str(), l);
        o.qkv = load_linear_placed(st, {a + "qkv"}, conv, true, qkv);
        o.out = load_linear_placed(st, {a + "output"}, conv, true, dit);
        auto [q, k] = norms(a);
        o.qw = upload(q, false); o.kw = upload(k, false);
        if (o.qkv.N != 3 * D_) FAIL("%s: unexpected shapes in block %d", path.c_str(), l);
      }
      if (b.mod.n != (o.qkv.N ? 12 : 9) * D_ || b.mod.k != E_) FAIL("%s: unexpected modulation in block %d", path.c_str(), l);
      for (const Linear* n : {&b.qkv, &b.out, &b.tin, &b.tout, &b.up, &b.down, &o.qkv, &o.out}) bytes_ += n->bytes();
      bytes_ += b.dw.size();
      blocks_.push_back(std::move(b));
      whole_.push_back(std::move(o));
    }
    std::vector<float> t(8 * 16 * 2);  // [place of a window's row or column][frequency]
    for (int p = 0; p < 8; p++)
      for (int i = 0; i < 16; i++) {
        const double a = p * std::pow(100., -i / 16.);
        t[(p * 16 + i) * 2] = (float)std::cos(a); t[(p * 16 + i) * 2 + 1] = (float)std::sin(a);
      }
    rope_ = upload(t, false);
  }
  batch.wait();
  sync();
  path_ = path;
  loaded_ = true;
  LOGI("Steppe loaded from %s: MiniMax H3's videos, %s, %d blocks of %d, %s, %.2f GiB, %.0f ms", path.c_str(), guided_ ? "four steps" : "flow", (int)blocks_.size(), D_, mode_desc().c_str(),
       bytes_ / 1073741824.0, tm.ms());
}

std::vector<float> SteppeFilm::condition(float sigma, float sharpness, float guidance, int mode) const {
  std::vector<float> c = embed(sigma_, sigma, 1000.f);
  const std::vector<float> h = sharpness >= 0 ? embed(hff_, sharpness, 1000.f) : null_;
  for (int i = 0; i < E_; i++) c[i] += h[i] + modes_[(size_t)mode * E_ + i];
  if (guided_) {
    const std::vector<float> g = embed(guide_, guidance - 1.f, 500.f);
    for (int i = 0; i < E_; i++) c[i] += g[i];
  }
  return unit(std::move(c));
}

// [L][4 parts: window, frames, feed forward, all frames][scale + 1 | shift | gate][D]
const Steppe::Mods& SteppeFilm::film_mods(const std::vector<float>& cond) {
  if (cond == mods_of_ && mods_.v) return mods_;
  const std::vector<float> c = silu(cond);
  std::vector<float> v(blocks_.size() * 12 * D_);
  parallel_for((int64_t)blocks_.size(), 0, [&](int64_t l) {
    const std::vector<float> m = apply(blocks_[l].mod, c);  // shift, scale, gate of each part
    for (int p = 0; p < blocks_[l].mod.n / (3 * D_); p++) {
      float* o = v.data() + ((size_t)l * 4 + p) * 3 * D_;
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

// ---------------------------------------------------------------- the source
// the mean time of the pictures a latent frame stands for: 1, 4, 4, 4, 4 of 17 (the last ones, that a clip's end cuts off, are the last picture)
static std::vector<double> centers(int T, double step) {
  const int F = T < 2 ? 1 : 5 + 17 * ((T - 2) / 5);
  std::vector<double> c;
  for (int k = 0; k < T; k++) {
    const int s = k / 5 * 17, g = k % 5, f = g ? s + 1 + 4 * (g - 1) : s, n = g ? 4 : 1;
    double t = 0;
    for (int i = 0; i < n; i++) t += std::min(f + i, F - 1);
    c.push_back(t / n * step);
  }
  return c;
}
SteppeFilm::Times SteppeFilm::times(int T, int To) {
  Times r;
  if (T == To) {
    for (int t = 0; t < T; t++) r.a.push_back(t), r.b.push_back(t), r.w.push_back(0.f);
    return r;
  }
  const std::vector<double> s = centers(T, 2), o = centers(To, 1);
  for (double t : o) {
    int b = 0;
    while (b < T - 1 && s[b] < t) b++;
    const int a = s[b] > t ? std::max(0, b - 1) : b;
    r.a.push_back(a); r.b.push_back(b);
    r.w.push_back(s[b] == s[a] ? 0.f : (float)std::clamp((t - s[a]) / (s[b] - s[a]), 0., 1.));
  }
  return r;
}

SteppeFilm::Clip SteppeFilm::clip(const std::vector<float>& z, int T, int h, int w, int To, bool space) const {
  Clip c;
  c.T = T; c.h = h; c.w = w; c.To = To; c.space = space;
  c.H = space ? 2 * h : h; c.W = space ? 2 * w : w;
  c.z = z;
  c.at = times(T, To);
  const size_t Pi = (size_t)h * w * kC;
  std::vector<float> y(To * Pi);
  parallel_for(To, 0, [&](int64_t t) {
    const float *a = z.data() + c.at.a[t] * Pi, *b = z.data() + c.at.b[t] * Pi, f = c.at.w[t];
    for (size_t i = 0; i < Pi; i++) y[t * Pi + i] = a[i] * (1 - f) + b[i] * f;
  });
  c.base = larger(y, To, h, w, To, space);
  if (c.H % 8 || c.W % 8) FAIL("steppe: a grid of %d x %d", c.W, c.H);
  // ---- windows over all frames
  const int L = To * 64;
  c.per = (int)std::clamp<int64_t>(kWholeRows / L, 1, c.H * c.W / 64);
  std::vector<float> cs((size_t)c.per * L * 64);
  double f[10];
  for (int i = 0; i < 10; i++) f[i] = std::pow(100., -i / 10.);
  for (int r = 0; r < L; r++) {
    const int at[3] = {r / 64, r / 8 % 8, r % 8};
    for (int p = 0; p < 32; p++) {
      const double a = p < 30 ? at[p / 10] * f[p % 10] : 0;
      cs[((size_t)r * 32 + p) * 2] = p < 30 ? (float)std::cos(a) : 1.f;
      cs[((size_t)r * 32 + p) * 2 + 1] = p < 30 ? (float)std::sin(a) : 0.f;
    }
  }
  for (int n = 1; n < c.per; n++) std::copy_n(cs.begin(), (size_t)L * 64, cs.begin() + (size_t)n * L * 64);
  c.turns = upload(cs);
  return c;
}
// [window][frame][8][8]
SteppeFilm::Rows SteppeFilm::rows_of(const Clip& c, int H, int sy) const {
  const int nx = c.W / 8, all = H / 8 * nx, L = c.To * 64;
  std::vector<int> idx((size_t)all * L);
  parallel_for(all, 0, [&](int64_t n) {
    const int y0 = (int)(n / nx) * 8 + sy, x0 = (int)(n % nx) * 8 + 4;
    int* p = idx.data() + (size_t)n * L;
    for (int t = 0; t < c.To; t++)
      for (int k = 0; k < 64; k++) *p++ = (t * H + (y0 + k / 8) % H) * c.W + (x0 + k % 8) % c.W;
  });
  Rows r;
  r.idx = upload(idx); r.H = H; r.sy = sy;
  return r;
}
SteppeFilm::Ram::Ram(size_t bytes) {
  datapath::HostMem& ram = datapath::HostMem::get();
  ram.ask(bytes);  // (another model's blocks in RAM give way first)
  if (ram.mem_available() > bytes) p = pinned_try_alloc(bytes);
  if (!p) FAIL("steppe: %.1f GB of RAM for a clip that does not fit the card are not to be had: make it in parts (window_frames)", bytes / 1e9);
}
SteppeFilm::Ram::~Ram() { if (p) { sync(); pinned_free(p); } }

// a source frame's features at the new size (two are kept: the ones a new frame lies between)
const bf16_t* SteppeFilm::feature(const Clip& c, Feat& k, int f) const {
  DBuf& to = k.f[f & 1];
  if (k.held[f & 1] == f) return to.as<bf16_t>();
  const int64_t P = (int64_t)c.h * c.w;
  const int Cp = src_in_.cin_p;
  std::vector<uint16_t> b((size_t)P * Cp);
  const float* z = c.z.data() + (size_t)f * P * kC;
  for (int64_t i = 0; i < P; i++) for (int j = 0; j < kC; j++) b[(size_t)i * Cp + j] = f2bf(z[(size_t)i * kC + j]);
  const DBuf d = upload(b);
  DBuf t1((size_t)P * S_ * 2), x((size_t)P * S_ * 2);
  conv(src_in_, d.as<bf16_t>(), c.h, c.w, x.as<bf16_t>());
  for (const Res& r : src_) {
    norm(r.n1, x.as<bf16_t>(), P, t1.as<bf16_t>());
    DBuf y((size_t)P * S_ * 2);
    conv(r.c1, t1.as<bf16_t>(), c.h, c.w, y.as<bf16_t>());
    norm(r.n2, y.as<bf16_t>(), P, t1.as<bf16_t>());
    conv(r.c2, t1.as<bf16_t>(), c.h, c.w, y.as<bf16_t>(), nullptr, x.as<bf16_t>());
    x = std::move(y);
  }
  if (!c.space) {
    to = std::move(x);
  } else {
    norm(src_n_, x.as<bf16_t>(), P, x.as<bf16_t>());
    if (!to) to = DBuf((size_t)4 * P * S_ * 2);
    enlarge(x.as<bf16_t>(), c.h, c.w, to.as<bf16_t>());
  }
  k.held[f & 1] = f;
  return to.as<bf16_t>();
}

void SteppeFilm::encode(const Clip& c, Feat& f, int t0, int n, bf16_t* out) const {
  const int64_t P = (int64_t)c.H * c.W;
  for (int t = t0; t < t0 + n; t++) {
    kern::GemmOut g;
    g.out = out + (size_t)(t - t0) * P * D_; g.ldo = D_; g.mode = kern::OutMode::StoreBF16;
    if (c.To == c.T) { linear_any(src_out_, feature(c, f, t), S_, (int)P, g); continue; }
    if (!f.pair) f.pair = DBuf((size_t)P * 2 * S_ * 2), f.sum = DBuf((size_t)P * S_ * 4);
    kern::FilmBlendArgs b;
    b.a = feature(c, f, c.at.a[t]); b.b = feature(c, f, c.at.b[t]); b.pair = f.pair.as<bf16_t>(); b.y = f.sum.as<float>(); b.w = c.at.w[t]; b.D = S_; b.P = P;
    kern::film_blend(b, st_main());
    kern::GemmOut s;
    s.out = f.sum.get(); s.ldo = S_; s.mode = kern::OutMode::AddF32;
    linear_any(src_ph_, f.pair.as<bf16_t>(), 2 * S_, (int)P, s);
    kern::f32_to_bf16(f.sum.as<float>(), f.pair.as<bf16_t>(), P * S_, st_main());
    linear_any(src_out_, f.pair.as<bf16_t>(), S_, (int)P, g);
  }
}

// ---------------------------------------------------------------- blocks. m: scale + 1, shift, gate
// a gate and a value of every place, its value and those of the frames on both sides mixed
void SteppeFilm::three_frames(const Block& b, float* x, int T, int64_t P, const float* m) const {
  const int n = (int)std::clamp<int64_t>(kMixRows / P, 1, T);
  const WT act = prec_.act(b.tin.wt), acto = prec_.act(b.tout.wt);
  const kern::Layout ol = act_in_layout(b.tout, acto, WT::BF16, false);
  const size_t frame = (size_t)P * 2 * D_;
  QAct qa, qo;
  DBuf gv((n + 1) * frame * 2), o(act_in_bytes((int)(n * P), D_)), prev;
  int have = 0;  // frames made so far
  for (int t = 0; t < T; t += n) {
    const int k = std::min(n, T - t), to = std::min(T, t + k + 1);
    if (t) {     // the value of the frame before these and the first of them, which the ones before have read already
      if (!prev) prev = DBuf((size_t)P * D_ * 2);
      HIP_CHECK(hipMemcpy2DAsync(prev.get(), (size_t)D_ * 2, gv.as<bf16_t>() + (n - 1) * frame + D_, (size_t)D_ * 4, (size_t)D_ * 2, (size_t)P, hipMemcpyDeviceToDevice, st_main()));
      HIP_CHECK(hipMemcpyDtoDAsync((hipDeviceptr_t)gv.get(), (hipDeviceptr_t)(gv.as<bf16_t>() + n * frame), frame * 2, st_main()));
    }
    if (have < to) {
      const int M = (int)((to - have) * P);
      quant_act_seg(qa, x + (size_t)have * P * D_, D_, M, D_, 0, M, kern::Pro::LayerNormAB, m, m + D_, kEps, b.tin, act);
      kern::GemmOut g;
      g.out = gv.as<bf16_t>() + (have - t) * frame; g.ldo = 2 * D_; g.mode = kern::OutMode::StoreBF16;
      linear(b.tin, qa, g);
      have = to;
    }
    kern::TimeMixArgs a;
    a.x = gv.as<bf16_t>(); a.ldx = 2 * D_; a.prev = t ? prev.as<bf16_t>() : nullptr; a.w = b.tw.as<float>(); a.taps = 3; a.first = -1; a.T = k; a.behind = to - t - k; a.D = D_; a.P = P;
    a.y = o.get(); a.ldy = D_; a.ol = ol;
    kern::time_mix(a, st_main());
    quant_act(qo, o.get(), D_, (int)(k * P), D_, kern::Pro::BF16, nullptr, 0.f, b.tout, acto, false, ol);
    kern::GemmOut g;
    g.out = x + (size_t)t * P * D_; g.ldo = D_; g.mode = kern::OutMode::ResidGateF32; g.gate = m + 2 * D_;
    linear(b.tout, qo, g);
  }
}

// the 8 x 8 places of a window (moved by 4) in all frames see each other
void SteppeFilm::whole(const Whole& b, float* x, const Clip& c, const Rows& at, const float* m) const {
  const int L = c.To * 64, all = at.H * c.W / 64, most = std::min(c.per, all) * L;
  const WT act = prec_.act(b.qkv.wt), acto = prec_.act(b.out.wt);
  QAct qa, qo;
  DBuf y((size_t)most * D_ * 4), q((size_t)most * D_ * 2), k((size_t)most * D_ * 2), vt((size_t)most * D_ * 2), o(act_in_bytes(most, D_));
  std::vector<int> lo(most), hi(most);
  for (int r = 0; r < most; r++) lo[r] = r / L * L, hi[r] = lo[r] + L;
  const DBuf dlo = upload(lo), dhi = upload(hi);
  for (int w = 0; w < all; w += c.per) {
    const int M = std::min(c.per, all - w) * L;
    const int* idx = at.idx.as<int>() + (size_t)w * L;
    kern::take_rows(x, y.get(), idx, M, (int64_t)D_ * 4, st_main());
    quant_act_seg(qa, y.as<float>(), D_, M, D_, 0, M, kern::Pro::LayerNormAB, m, m + D_, kEps, b.qkv, act);
    kern::QKVEpi e;
    e.hd = 64; e.H = H_; e.qw = b.qw.as<float>(); e.kw = b.kw.as<float>(); e.eps = kEps; e.cs = c.turns.as<float>(); e.rope_il = 1;
    e.q = q.as<bf16_t>(); e.ldq = D_; e.k = k.as<bf16_t>(); e.ldk = D_; e.vt = vt.as<bf16_t>(); e.vt_hs = (int64_t)64 * M; e.vt_ds = M;
    linear_qkv(b.qkv, qa, e);
    kern::AttnArgs a{};
    a.q = q.as<bf16_t>(); a.q_ts = D_; a.q_hs = 64;
    a.ka = k.as<bf16_t>(); a.va = vt.as<bf16_t>(); a.a_ts = D_; a.a_hs = 64; a.lenA = M;
    a.kb = a.ka; a.vb = a.va; a.b_ts = D_; a.b_hs = 64;
    a.v_trans = true; a.a_vhs = a.b_vhs = (int64_t)64 * M; a.a_vds = a.b_vds = M;
    a.Mq = M; a.heads = a.kv_heads = H_; a.heads_per_kv = 1; a.d = 64; a.scale = 0.125f;
    a.kv_lo = dlo.as<int>(); a.kv_hi = dhi.as<int>();
    const kern::Layout ol = act_in_layout(b.out, acto, WT::BF16, false, nullptr, M);
    attn_out(a, o, D_, 64, 0, ol);
    rt::attention(a, st_main());
    quant_act(qo, o.get(), D_, M, D_, kern::Pro::BF16, nullptr, 0.f, b.out, acto, false, ol);
    kern::GemmOut g;
    g.out = y.get(); g.ldo = D_; g.mode = kern::OutMode::ResidGateF32; g.gate = m + 2 * D_;
    linear(b.out, qo, g);
    kern::scatter_rows(y.as<float>(), D_, idx, M, x, D_, D_, st_main());
  }
}

// ---------------------------------------------------------------- tokens in RAM
// rows [y, y + n) of all frames between a map in RAM [T][H] and one on the card [T][Hd], from its row yd on
static void move_rows(float* host, float* dev, bool up, int T, int H, int y, int Hd, int yd, int n, size_t row) {
  for (int t = 0; t < T; t++) {
    float *h = host + ((size_t)t * H + y) * row, *d = dev + ((size_t)t * Hd + yd) * row;
    if (up) HIP_CHECK(hipMemcpyAsync(d, h, n * row * 4, hipMemcpyHostToDevice, st_main()));
    else HIP_CHECK(hipMemcpyAsync(h, d, n * row * 4, hipMemcpyDeviceToHost, st_main()));
  }
}
static void copy_rows(const float* from, int Hf, int yf, float* to, int Ht, int yt, int T, int n, size_t row) {
  HIP_CHECK(hipMemcpy2DAsync(to + yt * row, Ht * row * 4, from + yf * row, Hf * row * 4, n * row * 4, (size_t)T, hipMemcpyDeviceToDevice, st_main()));
}
// The feed forward sees the row above and the one below: the rows come from the first on, some at a time, as the attentions left them; each leaves once the one below it is there
struct SteppeFilm::Tail {
  const SteppeFilm& s;
  const Block& b;
  const Clip& c;
  float* host;
  const float* m;
  DBuf held;              // [T][have][W][D]: the last rows that came, the row that leaves next and the one above it
  int have = 0, next = 0; // rows in it; the row that leaves next
  size_t row;
  Tail(const SteppeFilm& s_, const Block& b_, const Clip& c_, float* h, const float* m_) : s(s_), b(b_), c(c_), host(h), m(m_), row((size_t)c_.W * s_.D_) {}
  // rows [yf, yf + n) of `from` [T][Hf], which is let go behind that if it is `done` with
  void push(DBuf& from, int Hf, int yf, int n, bool last, bool done) {
    const int T = c.To, all = have + n, above = next ? 1 : 0, core = all - above - (last ? 0 : 1);
    DBuf y((size_t)T * all * row * 4);
    if (have) copy_rows(held.as<float>(), have, 0, y.as<float>(), all, 0, T, have, row);
    copy_rows(from.as<float>(), Hf, yf, y.as<float>(), all, have, T, n, row);
    if (done) from.reset();
    have = last ? 0 : std::min(2, all);
    if (have && !held) held = DBuf((size_t)T * 2 * row * 4);
    if (have) copy_rows(y.as<float>(), all, all - have, held.as<float>(), have, 0, T, have, row);
    DBuf o((size_t)T * core * row * 4);
    copy_rows(y.as<float>(), all, above, o.as<float>(), core, 0, T, core, row);
    s.feed_rows(b, y.as<float>(), o.as<float>(), T, all, c.W, above, core, m);
    move_rows(host, o.as<float>(), false, T, c.H, next, core, 0, core, row);
    next += core;
  }
};

// block l on tokens in RAM: the band that is made of both ends of the map first, then from its upper edge down
void SteppeFilm::banded(size_t l, float* host, const Clip& c, const Rows& all, const Rows& last, const Rows& one, const float* v) const {
  const int T = c.To, H = c.H, W = c.W, sh = l % 2 ? 4 : 0;
  const size_t row = (size_t)W * D_;
  const Block& b = blocks_[l];
  auto mix = [&](float* x, int n) {
    attention(b, x, T, n, W, 0, sh, v);
    three_frames(b, x, T, (int64_t)n * W, v + 3 * D_);
    if (whole_[l].qkv.N) whole(whole_[l], x, c, n == all.H ? all : n == last.H ? last : one, v + 9 * D_);
  };
  Tail tail(*this, b, c, host, v + 6 * D_);
  DBuf ends;
  if (sh) {
    ends = DBuf((size_t)T * 8 * row * 4);
    move_rows(host, ends.as<float>(), true, T, H, H - 4, 8, 0, 4, row);
    move_rows(host, ends.as<float>(), true, T, H, 0, 8, 4, 4, row);
    mix(ends.as<float>(), 8);
    tail.push(ends, 8, 4, 4, false, false);
  }
  const int end = sh ? H - 4 : H;
  for (int y = sh; y < end; y += c.band) {
    const int n = std::min(c.band, end - y);
    DBuf x((size_t)T * n * row * 4);
    move_rows(host, x.as<float>(), true, T, H, y, n, 0, n, row);
    mix(x.as<float>(), n);
    tail.push(x, n, 0, n, !sh && y + n == end, true);
  }
  if (sh) tail.push(ends, 8, 0, 4, true, true);
}
// what a block works in: M tokens of P a frame, windows of L
size_t SteppeFilm::mix_bytes(int64_t M, int64_t P, int64_t L) const {
  const int64_t mix = std::min(M, std::max(kMixRows, P) + P), all = std::min(M, std::max(kWholeRows, L));
  return std::max({(size_t)mix * D_ * 10, (size_t)all * D_ * 14, (size_t)std::min<int64_t>(M, 32768) * F_ * 4}) + (128ull << 20);
}
int SteppeFilm::band_of(int T, int H, int W, size_t room) const {
  static const int forced = getenv("KORAT_STEPPE_BAND") ? atoi(getenv("KORAT_STEPPE_BAND")) : 0;  // (tests)
  if (forced) return std::min(forced, H);
  int n = 8;
  const size_t row = (size_t)T * W * D_ * 4;
  for (int k = 16; k <= H; k += 8) {  // the two ends, the band and what is held; then the band with two rows more and what leaves of it
    if (std::max((k + 10) * row + mix_bytes((int64_t)T * k * W, (int64_t)k * W, T * 64), (2 * k + 13) * row + (size_t)32768 * F_ * 4 + ((size_t)128 << 20)) <= room) n = k;
  }
  return n;
}

// ---------------------------------------------------------------- one evaluation: x [To][H][W][24] -> the velocity
std::vector<float> SteppeFilm::pass(const std::vector<float>& x, const Mods& m, const Clip& c) const {
  const int64_t P = (int64_t)c.H * c.W;
  const int n = (int)std::clamp<int64_t>(kEndRows / P, 1, c.To);
  static const bool timed = getenv("KORAT_STEPPE_TIME") != nullptr;
  Timer tm;
  auto lap = [&](const char* what) { if (timed) { sync(); LOGI("steppe %s %.2f ms", what, tm.ms()); tm.reset(); } };
  const size_t frame = (size_t)P * D_;
  DBuf tk((c.band ? n : c.To) * frame * 4);                                // all tokens, or as many frames of them as the two ends of the network take at a time
  float* host = c.ram ? c.ram->f() : nullptr;
  auto at = [&](int t) { return tk.as<float>() + (c.band ? 0 : t * frame); };
  static const char* d = getenv("KORAT_DUMP_DIR");
  auto put = [&](const std::string& name, const std::vector<float>& v) {
    if (FILE* f = fopen(strf("%s/%s.f32", d, name.c_str()).c_str(), "wb")) { fwrite(v.data(), 4, v.size(), f); fclose(f); }
  };
  auto dump = [&](const char* what, int l) {
    if (d && !host) put(strf("%s%d", what, l), download<float>(tk.get(), (size_t)c.To * P * D_));
  };
  if (d) put("turns_window", download<float>(rope_.get(), 8 * 16 * 2)), put("turns_frames", download<float>(c.turns.get(), (size_t)c.To * 64 * 64));
  {
    const int Cp = in_.cin_p;
    DBuf in((size_t)n * P * D_ * 2), enc;
    if (!c.enc) enc = DBuf((size_t)n * P * D_ * 2);
    Feat f;
    std::vector<uint16_t> v((size_t)n * P * Cp);
    for (int t = 0; t < c.To; t += n) {
      const int k = std::min(n, c.To - t);
      const float *a = x.data() + (size_t)t * P * kC, *b = c.base.data() + (size_t)t * P * kC;
      parallel_ranges(k * P, 4096, [&](int64_t i0, int64_t i1) { for (int64_t i = i0; i < i1; i++) for (int j = 0; j < kC; j++) v[(size_t)i * Cp + j] = f2bf(a[i * kC + j]), v[(size_t)i * Cp + kC + j] = f2bf(b[i * kC + j]); });
      const DBuf d = upload(v);
      for (int i = 0; i < k; i++) conv(in_, d.as<bf16_t>() + (size_t)i * P * Cp, c.H, c.W, in.as<bf16_t>() + (size_t)i * P * D_);
      if (!c.enc) encode(c, f, t, k, enc.as<bf16_t>());
      kern::FilmLayArgs l;
      l.a = in.as<bf16_t>(); l.b = c.enc ? c.enc.as<bf16_t>() + (size_t)t * P * D_ : enc.as<bf16_t>(); l.v = phase_.as<float>(); l.y = at(t);
      l.T = k; l.t0 = t; l.D = D_; l.P = P;
      kern::film_lay(l, st_main());
      if (host) HIP_CHECK(hipMemcpyAsync(host + t * frame, at(t), k * frame * 4, hipMemcpyDeviceToHost, st_main()));
    }
  }
  dump("embed", 0);
  lap("embedding");
  Rows all, last, one;  // (moved blocks alone have attention over all frames)
  bool wide = false;
  for (const Whole& w : whole_) wide |= w.qkv.N > 0;
  if (host) {
    tk.reset();
    if (wide) one = rows_of(c, 8, 0), all = rows_of(c, std::min(c.band, c.H), 0), last = rows_of(c, std::max(8, (c.H - 8) % c.band ? (c.H - 8) % c.band : c.band), 0);
  } else if (wide) {
    all = rows_of(c, c.H, 4);
  }
  for (size_t l = 0; l < blocks_.size(); l++) {
    const float* v = m.v.as<float>() + l * 12 * D_;
    if (host) { banded(l, host, c, all, last, one, v); continue; }
    attention(blocks_[l], tk.as<float>(), c.To, c.H, c.W, l % 2 ? 4 : 0, v);
    dump("attn", (int)l);
    three_frames(blocks_[l], tk.as<float>(), c.To, P, v + 3 * D_);
    dump("frames", (int)l);
    if (whole_[l].qkv.N) whole(whole_[l], tk.as<float>(), c, all, v + 9 * D_), dump("whole", (int)l);
    feed_forward(blocks_[l], tk.as<float>(), c.To, c.H, c.W, v + 6 * D_);
    dump("block", (int)l);
  }
  lap("blocks");
  if (host) tk = DBuf(n * frame * 4);
  std::vector<float> out((size_t)c.To * P * kC);
  DBuf vo((size_t)n * P * kEnd * 4);
  QAct qa;
  for (int t = 0; t < c.To; t += n) {
    const int M = (int)(std::min(n, c.To - t) * P);
    if (host) HIP_CHECK(hipMemcpyAsync(at(t), host + t * frame, (size_t)M * D_ * 4, hipMemcpyHostToDevice, st_main()));
    quant_act_seg(qa, at(t), D_, M, D_, 0, M, kern::Pro::LayerNormAB, m.af.as<float>(), m.bf.as<float>(), kEps, last_, WT::BF16);
    kern::GemmOut g;
    g.out = vo.get(); g.ldo = kEnd; g.mode = kern::OutMode::StoreF32;
    linear(last_, qa, g);
    const std::vector<float> r = download<float>(vo.get(), (size_t)M * kEnd);
    parallel_ranges(M, 4096, [&](int64_t i0, int64_t i1) { for (int64_t i = i0; i < i1; i++) std::copy_n(r.data() + i * kEnd, kC, out.data() + (size_t)(t * P + i) * kC); });
  }
  lap("the end");
  return out;
}

std::vector<float> SteppeFilm::velocity(const std::vector<float>& x, float sigma, const std::vector<float>& z, int T, int h, int w, int To, bool space, float sharpness, float guidance) {
  Clip c = clip(z, T, h, w, To, space);
  if (getenv("KORAT_STEPPE_BAND")) c.band = band_of(To, c.H, c.W, 0), c.ram = std::make_shared<Ram>((size_t)To * c.H * c.W * D_ * 4);
  return pass(x, film_mods(condition(sigma, sharpness, guidance, mode_of(space, To != T))), c);
}

size_t SteppeFilm::work_bytes(int T, int h, int w, const Settings& s) const {
  if (s.window > 0) T = std::min(T, s.window / 5 * 5 + 5 + (std::max(1, s.context) + 4) / 5 * 5 + 2);
  const int64_t P = (int64_t)(s.space ? 2 * h + 8 : h + 8) * (s.space ? 2 * w + 8 : w + 8), To = frames_out(T, s.time), M = To * P;
  return (size_t)M * (D_ * 4 + 4) + mix_bytes(M, P, To * 64);
}

// ---------------------------------------------------------------- the sampler
Steppe::Out SteppeFilm::stretch(const std::vector<float>& z, const std::vector<float>& noise, int T, int h, int w, int To, const Settings& s, const std::function<void()>& step,
                                const std::atomic<bool>& cancel) {
  Clip c = clip(z, T, h, w, To, s.space);
  const int mode = mode_of(s.space, To != T), n = steps(s);
  {
    const size_t need = (size_t)To * c.H * c.W * D_ * 2, work = work_bytes(T, h, w, {s.space, To != T});
    device_trim();
    const size_t room = device_free_mem();
    if (room < work || getenv("KORAT_STEPPE_BAND")) {
      c.band = band_of(To, c.H, c.W, room > (256ull << 20) ? room - (256ull << 20) : 0);
      c.ram = std::make_shared<Ram>(2 * need);
      LOGI("Steppe: %d x %d x %d tokens in RAM (%.1f GB), %d rows at a time", To, c.H, c.W, 2 * need / 1e9, c.band);
    } else if (n > 1 && room > need + work + (256ull << 20)) {
      c.enc = DBuf(need);
      Feat f;
      encode(c, f, 0, To, c.enc.as<bf16_t>());
    }
  }
  std::vector<float> x = noise;
  const float shift = guided_ ? 1.f : s.shift > 0 ? s.shift : 2.f;
  for (int i = 0; i < n; i++) {
    if (cancel.load()) return {};
    auto at = [&](int k) { const float u = 1.f - (float)k / (float)n; return shift * u / (1.f + (shift - 1.f) * u); };
    const float a = at(i), b = at(i + 1);
    std::vector<float> v = pass(x, film_mods(condition(a, s.sharpness, s.guidance, mode)), c);
    if (!guided_ && s.guidance != 1.f) {
      const std::vector<float> u = pass(x, film_mods(condition(a, s.negative, 1.f, mode)), c);
      parallel_ranges((int64_t)v.size(), 65536, [&](int64_t i0, int64_t i1) { for (int64_t k = i0; k < i1; k++) v[k] = u[k] + s.guidance * (v[k] - u[k]); });
    }
    parallel_ranges((int64_t)x.size(), 65536, [&](int64_t i0, int64_t i1) { for (int64_t k = i0; k < i1; k++) x[k] = x[k] + (b - a) * v[k]; });
    step();
  }
  const float *mean = rmean_.data() + mode * kC, *sd = rstd_.data() + mode * kC;
  for (size_t k = 0; k < x.size(); k++) x[k] = c.base[k] + mean[k % kC] + sd[k % kC] * x[k];
  return {std::move(x), To, c.H, c.W};
}

Steppe::Out SteppeFilm::run(const std::vector<float>& z, int T, int h, int w, const Settings& s, const std::function<void(float*, size_t)>& randn, const std::function<void(int, int)>& step,
                            const std::atomic<bool>& cancel) {
  if (!loaded_) FAIL("steppe: not loaded");
  if (z.size() != (size_t)T * h * w * kC) FAIL("steppe: %zu numbers for %d x %d x %d of %d channels", z.size(), T, h, w, kC);
  if (!s.space && !s.time) FAIL("steppe: neither the size nor the frame rate is to grow");
  if (T != 1 && T % 5 != 2) FAIL("a clip of MiniMax H3's has 2 + 5 n latent frames, not %d", T);
  if (s.time && T < 7) FAIL("the frame rate doubles from 22 frames on");
  if (guided_ && (s.steps > 4 || (s.shift > 0 && s.shift != 1.f))) FAIL("this upscaler was distilled for 1 to 4 steps without a shift (its base file takes any)");
  Timer tm;
  const int To = frames_out(T, s.time);
  const Padded p = padded(z, T, h, w, s.space);
  const std::vector<float> noise = drawn(randn, To, p.H, p.W, s.noise >= 0 ? s.noise : 1.f);
  // stretches of the clip: whole groups of five latent frames (the phases go by them), each with some in front that are seen again and dropped
  struct Part { int a, b, ta, tb, keep; };
  std::vector<Part> parts;
  if (s.window <= 0 || T <= s.window) {
    parts.push_back({0, T, 0, To, 0});
  } else {
    const int stride = std::max(1, s.window / 5) * 5, k = s.time ? 2 : 1;
    int before = 0, out = 0;
    for (int e = 2 + stride;; e += stride) {
      const int end = std::min(e, T), a = std::max(0, before - std::max(1, s.context)) / 5 * 5, tb = frames_out(end, s.time);
      parts.push_back({a, end, k * a, tb, out - k * a});
      before = end; out = tb;
      if (end == T) break;
    }
  }
  const size_t Pi = (size_t)p.h * p.w * kC, Po = (size_t)p.H * p.W * kC;
  const int all = (int)parts.size() * steps(s);
  int done = 0;
  std::vector<float> whole;
  for (const Part& q : parts) {
    Out r = stretch({p.z.begin() + q.a * Pi, p.z.begin() + q.b * Pi}, {noise.begin() + q.ta * Po, noise.begin() + q.tb * Po}, q.b - q.a, p.h, p.w, q.tb - q.ta, s, [&] { step(++done, all); }, cancel);
    if (r.z.empty()) return {};
    whole.insert(whole.end(), r.z.begin() + q.keep * Po, r.z.end());
  }
  Out o = cut(whole, To, p, (s.space ? 2 : 1) * h, (s.space ? 2 : 1) * w);
  LOGI("Steppe: %d x %d x %d -> %d x %d x %d in %.1f ms", T, h, w, To, o.h, o.w, tm.ms());
  return o;
}

}  // namespace korat
