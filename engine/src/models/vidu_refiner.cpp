// Vidu S3 Refiner, see vidu_refiner.h.
#include "core/os.h"
#include "models/vidu_refiner.h"
#include "pipeline/sampling.h"
#include "runtime/ops.h"
#include <algorithm>
#include <climits>
#include <cmath>
#include <fstream>
#include <nlohmann/json.hpp>

namespace korat {

namespace kv = kern::vidu;
using vidu::RopeMode;

static inline float bf16r(float v) { return bf2f(f2bf(v)); }
static void grow(DBuf& b, size_t bytes) {
  if (b.size() < bytes) b = DBuf(bytes);
}

bool ViduRefiner::is_vidu_refiner(const SafeTensors& st) {
  return st.has("upscaler.initial_conv.weight") && st.has("vidu_blocks.0.x_adamod.modulate_proj.weight");
}

static nlohmann::json read_config(const std::string& path) {
  const size_t sl = os::last_sep(path);
  const std::string dir = sl == std::string::npos ? "." : path.substr(0, sl);
  std::ifstream f(dir + "/config.json");
  if (!f) return nlohmann::json::object();
  try {
    return nlohmann::json::parse(f);
  } catch (...) {
    return nlohmann::json::object();
  }
}

// ---------------- loading ----------------
void ViduRefiner::load_stream(const SafeTensors& st, const std::string& b, const char* p, Stream& s) {
  const bool x = *p == 'x';
  s.qkv = vidu::load_i8lin(st, b + strf("self_attention.%s_qkv", p), conv_);
  s.proj = vidu::load_i8lin(st, b + strf("self_attention.%s_proj", p), conv_);
  s.fc1 = vidu::load_i8lin(st, b + strf("%s_mlp.linear_fc1", p), conv_);
  s.fc2 = vidu::load_i8lin(st, b + strf("%s_mlp.linear_fc2", p), conv_);
  s.qn = load_vec_f32(st, b + "self_attention." + (x ? std::string("q_layernorm") : strf("%s_q_layernorm", p)) + ".weight");
  s.kn = load_vec_f32(st, b + "self_attention." + (x ? std::string("k_layernorm") : strf("%s_k_layernorm", p)) + ".weight");
}

ViduRefiner::Conv ViduRefiner::load_conv(const SafeTensors& st, const std::string& name, int kt) {
  Conv c;
  const TInfo& t = st.info(name + ".weight");
  if (t.shape.size() != (kt == 3 ? 5u : 4u)) FAIL("%s: unexpected convolution weight", name.c_str());
  c.cout = (int)t.shape[0];
  c.cin = (int)t.shape[1];
  c.kt = kt;
  DBuf w = st.upload_f32(name + ".weight");
  c.wk = DBuf((size_t)c.cout * c.cin * kt * 9 * 4, false);
  kv::conv_wt(w.as<float>(), c.cout, c.cin, kt, c.wk.as<float>(), st_main());
  c.b = st.upload_f32(name + ".bias");
  sync();
  return c;
}

ViduRefiner::Norm ViduRefiner::load_norm(const SafeTensors& st, const std::string& name) {
  Norm n;
  n.w = st.upload_f32(name + ".weight");
  n.b = st.upload_f32(name + ".bias");
  return n;
}

void ViduRefiner::load(const std::string& path, const WConv& conv, WT act, size_t reserve) {
  if (loaded_ && path == path_ && conv == conv_ && act == act_) return;
  unload();
  (void)reserve;
  Timer t;
  SafeTensors st(path);
  if (!is_vidu_refiner(st)) FAIL("%s is not a Vidu S3 Refiner", path.c_str());
  const nlohmann::json cfg = read_config(path);
  conv_ = conv;
  act_ = act == WT::BF16 ? WT::BF16 : WT::I8;
  const TInfo& pe = st.info("patch_embed.0.weight");
  D_ = (int)pe.shape[0];
  if (pe.shape[1] != CH || D_ % HD) FAIL("%s: unexpected patch_embed", path.c_str());
  H_ = D_ / HD;
  L_ = 0;
  while (st.has(strf("vidu_blocks.%d.x_adamod.modulate_proj.weight", L_))) L_++;
  const bool has_a = st.has("a_embed.0.weight");
  task_ = cfg.value("task", has_a ? "avatar" : "editing") == "avatar" ? Task::Avatar : Task::Editing;
  if (task_ == Task::Avatar && !has_a) FAIL("%s: an Avatar refiner without the audio stream", path.c_str());
  interp_ = task_ == Task::Avatar ? cfg.value("rope_interpolate_factor", 8.333333333333334) : 1.0;
  const WConv keepc{WT::BF16};
  patch_ = load_linear(st, "patch_embed.0", keepc);
  patch_n_ = load_vec_f32(st, "patch_embed.1.weight");
  fin_ = load_linear(st, "final_layer.linear", keepc);
  if (task_ == Task::Avatar) {
    a_embed_ = load_linear(st, "a_embed.0", keepc);
    a_embed_n_ = load_vec_f32(st, "a_embed.1.weight");
    AD_ = a_embed_.K;
  }
  blocks_.resize(L_);
  for (int l = 0; l < L_; l++) {
    const std::string b = strf("vidu_blocks.%d.", l);
    load_stream(st, b, "x", blocks_[l].x);
    if (task_ == Task::Avatar) load_stream(st, b, "a", blocks_[l].a);
  }
  F_ = blocks_[0].x.fc1.N / 2;
  // upscaler
  up_in_ = load_conv(st, "upscaler.initial_conv", 3);
  up_in_n_ = load_norm(st, "upscaler.initial_norm");
  UC_ = up_in_.cout;
  for (int i = 0; st.has(strf("upscaler.res_blocks.%d.conv1.weight", i)); i++) {
    UpBlock u;
    const std::string b = strf("upscaler.res_blocks.%d.", i);
    u.c1 = load_conv(st, b + "conv1", 3); u.n1 = load_norm(st, b + "norm1");
    u.c2 = load_conv(st, b + "conv2", 3); u.n2 = load_norm(st, b + "norm2");
    up_lr_.push_back(std::move(u));
  }
  up_shuffle_ = load_conv(st, "upscaler.upsampler.conv", 1);
  for (int i = 0; st.has(strf("upscaler.post_upsample_res_blocks.%d.conv1.weight", i)); i++) {
    UpBlock u;
    const std::string b = strf("upscaler.post_upsample_res_blocks.%d.", i);
    u.c1 = load_conv(st, b + "conv1", 3); u.n1 = load_norm(st, b + "norm1");
    u.c2 = load_conv(st, b + "conv2", 3); u.n2 = load_norm(st, b + "norm2");
    up_hr_.push_back(std::move(u));
  }
  up_out_ = load_conv(st, "upscaler.final_conv", 3);
  if (UC_ % 32 || up_shuffle_.cout != 4 * UC_ || up_out_.cout != CH) FAIL("%s: unexpected upscaler", path.c_str());
  precompute_mod(st);
  bytes_ = patch_.bytes() + fin_.bytes() + a_embed_.bytes();
  for (auto& B : blocks_)
    for (const Stream* s : {&B.x, &B.a}) bytes_ += s->qkv.bytes() + s->proj.bytes() + s->fc1.bytes() + s->fc2.bytes();
  path_ = path;
  loaded_ = true;
  reset();
  LOGI("Vidu S3 Refiner %s loaded from %s: %d blocks (%d x %d heads), ffn %d, upscaler %d ch x %zu + %zu blocks, %s, %.2f GiB "
       "on GPU, %.0f ms",
       task_ == Task::Avatar ? "Avatar" : "Editing", path.c_str(), L_, D_, H_, F_, UC_, up_lr_.size(), up_hr_.size(),
       mode_desc().c_str(), bytes_ / 1073741824.0, t.ms());
}

std::string ViduRefiner::mode_desc() const {
  if (blocks_.empty()) return "";
  const vidu::I8Lin& l = blocks_[0].x.qkv;
  if (l.G) return strf("W int8 g%d-%d / A %s / attn bf16, upscaler fp32", l.G, blocks_[0].x.fc1.G, act_ == WT::I8 ? "int8" : "bf16");
  return strf("W %s%s / A %s / attn bf16, upscaler fp32", kern::dt_name(l.lin.wt),
              l.lin.group ? strf("+rot%d", l.lin.group).c_str() : "", kern::dt_name(act_for(l.lin.wt, act_)));
}

void ViduRefiner::unload() {
  sync();
  blocks_.clear();
  up_lr_.clear();
  up_hr_.clear();
  up_in_ = Conv(); up_shuffle_ = Conv(); up_out_ = Conv(); up_in_n_ = Norm();
  for (Linear* l : {&patch_, &a_embed_, &fin_}) *l = Linear();
  patch_n_.reset(); a_embed_n_.reset(); fin_scale_.reset();
  lsc_ = vidu::LinScratch();
  for (DBuf* b : {&t1_, &t2_, &t3_, &t4_, &qkv_, &aqkv_, &o_, &ao_, &stats_, &ak_, &av_}) b->reset();
  reset();
  loaded_ = false;
  path_.clear();
  bytes_ = 0;
}

void ViduRefiner::reset() {
  prev_lr_.reset();
  dac_tail_.reset();
  have_prev_ = false;
  next_start_ = 0;
  ph_ = pw_ = 0;
}

// times (0, 0.5): x modulation fp32 [2][4][D] (bf16 AdaLN outputs, + 1 on the scales in fp32), audio at t = 0, final
// scale 1 + linear(silu(temb)) in fp32
void ViduRefiner::precompute_mod(const SafeTensors& st) {
  const int n = 2, D = D_;
  const float ts[2] = {0.f, 0.5f};
  std::vector<bf16_t> feat((size_t)n * 256);
  const float c = (float)(-std::log(10000.0));
  for (int s = 0; s < n; s++) {
    const float ph = bf16r(bf16r(ts[s]) * 1000.f);
    for (int i = 0; i < 128; i++) {
      const float a = ph * std::exp(c * (float)i / 128.f);
      feat[(size_t)s * 256 + i] = f2bf((float)std::cos((double)a));
      feat[(size_t)s * 256 + 128 + i] = f2bf((float)std::sin((double)a));
    }
  }
  const WConv keepc{WT::BF16};
  DBuf fd = upload(feat), h1((size_t)n * D * 2), h2((size_t)n * D * 2);
  {
    Linear l1 = load_linear(st, "timestep_embed.linear1", keepc), l2 = load_linear(st, "timestep_embed.linear2", keepc);
    small(l1, fd.as<bf16_t>(), 256, n, h1.as<bf16_t>(), D);
    std::vector<bf16_t> h = download<bf16_t>(h1.get(), (size_t)n * D);
    for (auto& v : h) {
      const float x = bf2f(v);
      v = f2bf(x / (1.f + std::exp(-x)));
    }
    h2d(h1.get(), h.data(), h.size() * 2);
    small(l2, h1.as<bf16_t>(), D, n, h2.as<bf16_t>(), D);
  }
  std::vector<bf16_t> temb = download<bf16_t>(h2.get(), (size_t)n * D);
  for (auto& v : temb) {
    const float x = bf2f(v);
    v = f2bf(x / (1.f + std::exp(-x)));
  }
  DBuf sin_ = upload(temb), out((size_t)n * 4 * D * 2);
  auto adaln = [&](const std::string& name, int rows, DBuf& dst) {
    Linear m = load_linear(st, name, keepc);
    if (m.N != 4 * D || m.K != D) FAIL("%s: unexpected AdaLN shape", name.c_str());
    small(m, sin_.as<bf16_t>(), D, rows, out.as<bf16_t>(), 4 * D);
    std::vector<bf16_t> h = download<bf16_t>(out.get(), (size_t)rows * 4 * D);
    std::vector<float> f(h.size());
    for (int r = 0; r < rows; r++)
      for (int j = 0; j < 4; j++)
        for (int k = 0; k < D; k++) {
          const size_t i = ((size_t)r * 4 + j) * D + k;
          const float x = bf2f(h[i]);
          f[i] = (j & 1) ? bf16r(std::tanh(x)) : x + 1.f;
        }
    dst = upload(f, false);
  };
  for (int l = 0; l < L_; l++) {
    const std::string b = strf("vidu_blocks.%d.", l);
    adaln(b + "x_adamod.modulate_proj", n, blocks_[l].xmod);
    if (task_ == Task::Avatar) adaln(b + "a_adamod.modulate_proj", 1, blocks_[l].amod);
  }
  {
    Linear m = load_linear(st, "final_layer.adaln_modulation.1", keepc);
    small(m, sin_.as<bf16_t>(), D, n, out.as<bf16_t>(), D);
    std::vector<bf16_t> h = download<bf16_t>(out.get(), (size_t)n * D);
    std::vector<float> f(h.size());
    for (size_t i = 0; i < h.size(); i++) f[i] = 1.f + bf2f(h[i]);
    fin_scale_ = upload(f, false);
  }
  sync();
}

// ---------------- building blocks ----------------
void ViduRefiner::small(const Linear& lin, const bf16_t* x, int64_t ldx, int M, bf16_t* out, int64_t ldo) {
  if (M <= 0) return;
  kern::GemmOut o;
  o.out = out; o.ldo = ldo; o.mode = kern::OutMode::StoreBF16;
  linear_any(lin, x, ldx, M, o, WT::BF16);
}

void ViduRefiner::lin(const vidu::I8Lin& L, const bf16_t* x, int64_t ldx, int M, bf16_t* out, int64_t ldo) {
  vidu::i8lin(L, x, ldx, M, out, ldo, act_, lsc_);
}

void ViduRefiner::conv(const Conv& c, const float* x, int T, int H, int W, float* y) {
  kv::conv_f32(x, T, H, W, c.cin, c.wk.as<float>(), c.b.as<float>(), c.cout, c.kt, y, st_main());
}

void ViduRefiner::gnorm(const Norm& n, const float* x, int64_t P, int C, const float* res, bool silu, float* y) {
  grow(stats_, 64 * 4);
  kv::group_norm_f32(x, P, C, 32, n.w.as<float>(), n.b.as<float>(), 1e-5f, res, silu, stats_.as<float>(), y, st_main());
}

// LatentUpscaler.forward on channels-last frames
void ViduRefiner::upscale(const float* x, int T, int h, int w, float* y) {
  const int64_t P = (int64_t)T * h * w, P2 = 4 * P;
  const int C = UC_;
  DBuf a((size_t)P2 * C * 4), b((size_t)P2 * C * 4), c((size_t)P2 * C * 4);
  conv(up_in_, x, T, h, w, a.as<float>());
  gnorm(up_in_n_, a.as<float>(), P, C, nullptr, true, a.as<float>());
  auto blocks = [&](const std::vector<UpBlock>& bs, int H, int W) {
    const int64_t n = (int64_t)T * H * W;
    for (const UpBlock& u : bs) {
      conv(u.c1, a.as<float>(), T, H, W, b.as<float>());
      gnorm(u.n1, b.as<float>(), n, C, nullptr, true, b.as<float>());
      conv(u.c2, b.as<float>(), T, H, W, c.as<float>());
      gnorm(u.n2, c.as<float>(), n, C, a.as<float>(), true, a.as<float>());
    }
  };
  blocks(up_lr_, h, w);
  // per frame 2D conv to 4C, pixel shuffle
  conv(up_shuffle_, a.as<float>(), T, h, w, b.as<float>());
  kv::pixel_shuffle2(b.as<float>(), T, h, w, C, a.as<float>(), st_main());
  blocks(up_hr_, 2 * h, 2 * w);
  conv(up_out_, a.as<float>(), T, 2 * h, 2 * w, y);
  kv::bilinear2_add(x, T, h, w, CH, y, st_main());
}

void ViduRefiner::embed(const Linear& l, const DBuf& nw, const float* in, int M, int K, DBuf& out) {
  DBuf xb((size_t)M * K * 2), yb((size_t)M * D_ * 2);
  kern::f32_to_bf16(in, xb.as<bf16_t>(), (int64_t)M * K, st_main());
  small(l, xb.as<bf16_t>(), K, M, yb.as<bf16_t>(), D_);
  grow(out, (size_t)M * D_ * 2);
  kv::norm_mod(yb.as<bf16_t>(), D_, M, D_, nw.as<float>(), nullptr, 1e-6f, out.as<bf16_t>(), D_, st_main());
}

// q and k of qkv rows in place: RMSNorm (fp32) and RoPE, rounded once
void ViduRefiner::heads(DBuf& qkv, int M, const DBuf& qn, const DBuf& kn, const Rope& r, bool audio) {
  for (int which = 0; which < 2; which++) {
    kv::HeadRope a;
    bf16_t* p = qkv.as<bf16_t>() + which * HD;
    a.x = p; a.ts = 3 * D_; a.hs = 3 * HD;
    a.M = M; a.H = H_; a.D = HD;
    a.nw = (which ? kn : qn).as<float>(); a.eps = 1e-6f; a.f32norm = true;
    a.cos = r.cos.as<float>(); a.sin = r.sin.as<float>(); a.tab_ts = r.half;
    a.axes = audio ? 1 : 3;
    a.rw = audio ? HD / 4 : 0;
    a.y = p; a.yts = a.ts; a.yhs = a.hs;
    kv::head_rope(a, st_main());
  }
}

// o [M][D] = attention of q (rows 3D apart, heads 3 * 128 apart) over [video keys ; audio keys] (both qkv layouts)
void ViduRefiner::attend(const bf16_t* q, int M, const DBuf& vk, int Mv, const DBuf* ak, int Ma, bf16_t* o) {
  if (M <= 0) return;
  kern::AttnArgs at;
  at.q = q; at.q_ts = 3 * D_; at.q_hs = 3 * HD;
  const bf16_t* v0 = vk.as<bf16_t>() + HD;
  at.ka = v0; at.va = v0 + HD; at.a_ts = 3 * D_; at.a_hs = 3 * HD; at.lenA = Mv;
  if (ak && Ma) {
    const bf16_t* a0 = ak->as<bf16_t>() + HD;
    at.kb = a0; at.vb = a0 + HD; at.b_ts = 3 * D_; at.b_hs = 3 * HD; at.lenB = Ma;
  } else {
    at.kb = v0; at.vb = v0 + HD; at.b_ts = 3 * D_; at.b_hs = 3 * HD; at.lenB = 0;
  }
  at.o = o; at.o_ts = D_; at.o_hs = HD;
  at.Mq = M; at.heads = H_; at.heads_per_kv = 1; at.d = HD; at.scale = 1.f / std::sqrt((float)HD);
  rt::attention(at, st_main());
}

// out = fc2(swiglu(fc1(x)))
void ViduRefiner::mlp(const Stream& s, const bf16_t* x, int M, bf16_t* out) {
  const int F = s.fc1.N / 2;
  grow(t3_, (size_t)M * 2 * F * 2);
  grow(t4_, (size_t)M * F * 2);
  lin(s.fc1, x, D_, M, t3_.as<bf16_t>(), 2 * F);
  kv::swiglu(t3_.as<bf16_t>(), 2 * F, M, F, t4_.as<bf16_t>(), F, st_main());
  lin(s.fc2, t4_.as<bf16_t>(), F, M, out, D_);
}

void ViduRefiner::forward(const float* state, int T, int Hh, int Ww, int first1, const float* dac, int A, float* vel) {
  const int M = T * Hh * Ww;
  const bool av = task_ == Task::Avatar && A > 0;
  const Rope vr = vidu::video_rope(RopeMode::Exp, {{T, Hh, Ww}}, 0, false, HD);
  Rope ar;
  DBuf x, a;
  embed(patch_, patch_n_, state, M, CH, x);
  if (av) {
    ar = vidu::temporal_rope(RopeMode::Exp, 0, A, HD / 4, interp_);
    embed(a_embed_, a_embed_n_, dac, A, AD_, a);
  }
  grow(t1_, (size_t)std::max(M, A) * D_ * 2);
  grow(t2_, (size_t)std::max(M, A) * D_ * 2);
  grow(qkv_, (size_t)M * 3 * D_ * 2);
  grow(o_, (size_t)M * D_ * 2);
  if (av) {
    grow(aqkv_, (size_t)A * 3 * D_ * 2);
    grow(ao_, (size_t)A * D_ * 2);
  }
  const int64_t xts = int64_t(4) * D_;  // rows of the x modulation table between the two times
  for (int l = 0; l < L_; l++) {
    const Block& B = blocks_[l];
    const float* xm = B.xmod.as<float>();
    kv::ref_affine(x.as<bf16_t>(), D_, M, D_, xm, xts, first1, nullptr, 0, t1_.as<bf16_t>(), D_, st_main());
    lin(B.x.qkv, t1_.as<bf16_t>(), D_, M, qkv_.as<bf16_t>(), 3 * D_);
    heads(qkv_, M, B.x.qn, B.x.kn, vr, false);
    const float* am = av ? B.amod.as<float>() : nullptr;
    if (av) {
      kv::ref_affine(a.as<bf16_t>(), D_, A, D_, am, 0, INT_MAX, nullptr, 0, t1_.as<bf16_t>(), D_, st_main());
      lin(B.a.qkv, t1_.as<bf16_t>(), D_, A, aqkv_.as<bf16_t>(), 3 * D_);
      heads(aqkv_, A, B.a.qn, B.a.kn, ar, true);
    }
    attend(qkv_.as<bf16_t>(), M, qkv_, M, av ? &aqkv_ : nullptr, A, o_.as<bf16_t>());
    if (av) attend(aqkv_.as<bf16_t>(), A, qkv_, M, &aqkv_, A, ao_.as<bf16_t>());
    // video: x = x + mod(proj); x = x + mod(mlp(mod(x)))
    lin(B.x.proj, o_.as<bf16_t>(), D_, M, t2_.as<bf16_t>(), D_);
    kv::ref_affine(t2_.as<bf16_t>(), D_, M, D_, xm + D_, xts, first1, x.as<bf16_t>(), D_, x.as<bf16_t>(), D_, st_main());
    kv::ref_affine(x.as<bf16_t>(), D_, M, D_, xm + 2 * D_, xts, first1, nullptr, 0, t1_.as<bf16_t>(), D_, st_main());
    mlp(B.x, t1_.as<bf16_t>(), M, t2_.as<bf16_t>());
    kv::ref_affine(t2_.as<bf16_t>(), D_, M, D_, xm + 3 * D_, xts, first1, x.as<bf16_t>(), D_, x.as<bf16_t>(), D_, st_main());
    if (av) {
      lin(B.a.proj, ao_.as<bf16_t>(), D_, A, t2_.as<bf16_t>(), D_);
      kv::ref_affine(t2_.as<bf16_t>(), D_, A, D_, am + D_, 0, INT_MAX, a.as<bf16_t>(), D_, a.as<bf16_t>(), D_, st_main());
      kv::ref_affine(a.as<bf16_t>(), D_, A, D_, am + 2 * D_, 0, INT_MAX, nullptr, 0, t1_.as<bf16_t>(), D_, st_main());
      mlp(B.a, t1_.as<bf16_t>(), A, t2_.as<bf16_t>());
      kv::ref_affine(t2_.as<bf16_t>(), D_, A, D_, am + 3 * D_, 0, INT_MAX, a.as<bf16_t>(), D_, a.as<bf16_t>(), D_, st_main());
    }
  }
  // final: linear(bf16(norm(x) * scale[row]))
  DBuf y((size_t)M * CH * 2);
  kv::ref_affine(x.as<bf16_t>(), D_, M, D_, fin_scale_.as<float>(), D_, first1, nullptr, 0, t1_.as<bf16_t>(), D_, st_main());
  small(fin_, t1_.as<bf16_t>(), D_, M, y.as<bf16_t>(), CH);
  kern::bf16_to_f32(y.as<bf16_t>(), vel, (int64_t)M * CH, st_main());
}

// ---------------- one window ----------------

int ViduRefiner::refine(const float* lr, int F, int h, int w, const float* ref, const float* dac, int A, const float* noise,
                        uint64_t seed, float* out) {
  if (!loaded_) FAIL("Vidu Refiner not loaded");
  const bool avatar = task_ == Task::Avatar, first = !have_prev_;
  if (!first && (h != ph_ || w != pw_)) FAIL("Vidu Refiner: the latent size changed within a video");
  if (avatar) {
    const int body = F - (first ? 1 : 0);
    if (body < 1 || body > 3) FAIL("Vidu Refiner Avatar: the head and 1..3 body frames first, then 1..3 body frames");
    if (A != (int)std::lround(25.0 * body / 3)) FAIL("Vidu Refiner Avatar: %d DAC rows for %d body frames", A, body);
  } else if (F != 1) {
    FAIL("Vidu Refiner Editing: one frame per call");
  }
  const int prefix = (avatar || !first) ? 1 : 0;
  if (prefix && !ref) FAIL("Vidu Refiner: a 2x reference latent is required");
  const int64_t hw = (int64_t)h * w, HW = 4 * hw;
  // window: [previous LR frame ;] the new LR frames
  const int T = F + (first ? 0 : 1);
  DBuf win((size_t)T * hw * CH * 4);
  if (!first) HIP_CHECK(hipMemcpyAsync(win.get(), prev_lr_.get(), (size_t)hw * CH * 4, hipMemcpyDeviceToDevice, st_main()));
  HIP_CHECK(hipMemcpyAsync(win.as<float>() + (first ? 0 : hw * CH), lr, (size_t)F * hw * CH * 4, hipMemcpyDeviceToDevice,
                           st_main()));
  DBuf state((size_t)T * HW * CH * 4), vel((size_t)T * HW * CH * 4);
  upscale(win.as<float>(), T, h, w, state.as<float>());
  if (ref) HIP_CHECK(hipMemcpyAsync(state.get(), ref, (size_t)HW * CH * 4, hipMemcpyDeviceToDevice, st_main()));
  const int nn = T - prefix;
  const int64_t nb = (int64_t)nn * HW * CH;
  float* nw = state.as<float>() + (int64_t)prefix * HW * CH;
  DBuf nz;
  if (!noise) {
    std::vector<float> hn((size_t)nb);
    const int first_new = next_start_ + (avatar && first ? 1 : 0);
    for (int f = 0; f < nn; f++) {
      Rng rng(seed * 0x9E3779B97F4A7C15ull + (uint64_t)(first_new + f) + 1);
      rng.normal(hn.data() + (size_t)f * HW * CH, (size_t)HW * CH);
    }
    nz = upload(hn);
    noise = nz.as<float>();
  }
  kv::ref_mix(nw, noise, nb, st_main());
  // audio: the previous window's last two DAC rows, then this window's
  DBuf ad;
  int Aw = 0;
  if (avatar) {
    Aw = A + (dac_tail_.size() ? 2 : 0);
    ad = DBuf((size_t)Aw * AD_ * 4);
    size_t off = 0;
    if (dac_tail_.size()) {
      HIP_CHECK(hipMemcpyAsync(ad.get(), dac_tail_.get(), (size_t)2 * AD_ * 4, hipMemcpyDeviceToDevice, st_main()));
      off = (size_t)2 * AD_;
    }
    HIP_CHECK(hipMemcpyAsync(ad.as<float>() + off, dac, (size_t)A * AD_ * 4, hipMemcpyDeviceToDevice, st_main()));
  }
  const int first1 = (int)((avatar ? 1 : T - 1) * HW);
  forward(state.as<float>(), T, 2 * h, 2 * w, first1, ad.as<float>(), Aw, vel.as<float>());
  kv::ref_step(nw, vel.as<float>() + (int64_t)prefix * HW * CH, nb, st_main());
  // keep the stream state
  prev_lr_ = DBuf((size_t)hw * CH * 4, false);
  HIP_CHECK(hipMemcpyAsync(prev_lr_.get(), lr + (int64_t)(F - 1) * hw * CH, (size_t)hw * CH * 4, hipMemcpyDeviceToDevice, st_main()));
  if (avatar) {
    dac_tail_ = DBuf((size_t)2 * AD_ * 4, false);
    HIP_CHECK(hipMemcpyAsync(dac_tail_.get(), dac + (int64_t)(A - 2) * AD_, (size_t)2 * AD_ * 4, hipMemcpyDeviceToDevice, st_main()));
  }
  const int n_out = avatar && first ? T : nn;
  const float* src = avatar && first ? state.as<float>() : nw;
  HIP_CHECK(hipMemcpyAsync(out, src, (size_t)n_out * HW * CH * 4, hipMemcpyDeviceToDevice, st_main()));
  next_start_ += F;
  have_prev_ = true;
  ph_ = h;
  pw_ = w;
  sync();
  return n_out;
}

}  // namespace korat
