// Vidu S3 Mini backbone, see vidu_mini.h.
#include "core/os.h"
#include "models/vidu_mini.h"
#include "runtime/ops.h"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <nlohmann/json.hpp>

namespace korat {

namespace kv = kern::vidu;

static inline float bf16r(float v) { return bf2f(f2bf(v)); }

bool ViduMini::is_vidu_mini(const SafeTensors& st) {
  return st.has("vidu_blocks.0.x_adamod.modulate_proj.weight") && st.has("patch_embed.0.weight") &&
         st.has("c_embed.y_proj.weight") && st.has("vidu_blocks.0.x_mlp.linear_fc1.weight") &&
         !st.has("vidu_blocks.1.x_moe.router.weight");
}

// ---------------- loading ----------------
ViduMini::VLin ViduMini::load_vlin(const SafeTensors& st, const std::string& name, bool conv_ok) {
  return vidu::load_i8lin(st, name, conv_ok ? conv_ : WConv{WT::BF16});
}

void ViduMini::load_stream(const SafeTensors& st, const std::string& b, const char* p, Stream& s, bool proj, bool mlp,
                           bool conv_ok) {
  s.qkv = load_vlin(st, b + strf("self_attention.%s_qkv", p), conv_ok);
  s.has_proj = proj;
  s.has_mlp = mlp;
  if (proj) s.proj = load_vlin(st, b + strf("self_attention.%s_proj", p), conv_ok);
  if (mlp) {
    s.fc1 = load_vlin(st, b + strf("%s_mlp.linear_fc1", p), conv_ok);
    s.fc2 = load_vlin(st, b + strf("%s_mlp.linear_fc2", p), conv_ok);
  }
  const std::string q = *p == 'x' ? "q_layernorm" : strf("%s_q_layernorm", p);
  const std::string k = *p == 'x' ? "k_layernorm" : strf("%s_k_layernorm", p);
  s.qn = load_vec_f32(st, b + "self_attention." + q + ".weight");
  s.kn = load_vec_f32(st, b + "self_attention." + k + ".weight");
}

size_t ViduMini::unit_bytes(const SafeTensors& st, const std::string& b, const char* p) const {
  size_t n = 0;
  for (const std::string& name : {b + strf("self_attention.%s_qkv", p), b + strf("self_attention.%s_proj", p),
                                  b + strf("%s_mlp.linear_fc1", p), b + strf("%s_mlp.linear_fc2", p)}) {
    const TInfo& w = st.info(name + ".weight");
    n += (w.dt == DT::I8 ? w.nbytes : placed_bytes(st, {name}, conv_, RowPlace{})) + 256;
  }
  return n;
}

// one stream kind (x / a) of every block: a unit = its weight matrices, back to back in the image
struct ViduMini::UnitSrc : datapath::UnitSource {
  ViduMini* m;
  const SafeTensors* st;  // the load's (no re-read source: streamed units keep a RAM image or go to the spill file)
  bool audio;
  UnitSrc(ViduMini* m, const SafeTensors* st, bool audio) : m(m), st(st), audio(audio) {}
  Stream& s(int u) { return audio ? m->blocks_[u].a : m->blocks_[u].x; }
  int units() const override { return m->L_; }
  bool can_reload() const override { return false; }
  std::vector<datapath::WeightStream::Part> parts(int u) override {
    Stream& x = s(u);
    VLin* ps[4] = {&x.qkv, x.has_proj ? &x.proj : nullptr, x.has_mlp ? &x.fc1 : nullptr, x.has_mlp ? &x.fc2 : nullptr};
    std::vector<datapath::WeightStream::Part> p;
    for (VLin* v : ps)
      if (v) p.push_back({&v->big(), v->G ? &v->wext : &v->lin.wext, 0, 0});
    return p;
  }
  void load(int u, uint8_t*, const std::vector<size_t>&) override {
    m->load_stream(*st, strf("vidu_blocks.%d.", u), audio ? "a" : "x", s(u), true, true, true);
  }
};

void ViduMini::acquire(int l, bool audio) { (audio ? sa_ : sx_).acquire(l); }

void ViduMini::release(int l, bool audio) { (audio ? sa_ : sx_).release(l); }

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

void ViduMini::load(const std::string& path, const WConv& conv, WT act, size_t reserve) {
  if (loaded_ && path == path_ && conv == conv_ && act == act_) return;
  unload();
  (void)reserve;
  Timer t;
  SafeTensors st(path);
  if (!is_vidu_mini(st)) FAIL("%s is not a Vidu S3 Mini backbone", path.c_str());
  const nlohmann::json cfg = read_config(path);
  conv_ = conv;
  const TInfo& pe = st.info("patch_embed.0.weight");
  D_ = (int)pe.shape[0];
  if (pe.shape[1] != CH || D_ % HD) FAIL("%s: unexpected patch_embed", path.c_str());
  H_ = D_ / HD;
  L_ = 0;
  while (st.has(strf("vidu_blocks.%d.x_adamod.modulate_proj.weight", L_))) L_++;
  const bool has_a = st.has("vidu_blocks.0.self_attention.a_qkv.weight");
  const std::string tk = cfg.value("task", has_a ? "avatar" : "editing");
  task_ = tk == "avatar" ? Task::Avatar : Task::Editing;
  if (task_ == Task::Avatar && !has_a) FAIL("%s: an Avatar checkpoint without the audio stream", path.c_str());
  TD_ = (int)st.info("c_embed.y_proj.weight").shape[1];
  const bool avatar = task_ == Task::Avatar;
  ts_ = avatar ? std::vector<float>{0.f, 0.75f, 0.953125f, 1.f} : std::vector<float>{0.f, 0.75f, 1.f};
  const int sink = avatar ? 4 : 1, keep = avatar ? 19 : 7, cf = avatar ? 3 : 1;
  sink_chunks_ = 1 + (sink - 1) / cf;
  window_chunks_ = (keep - sink) / cf;
  interp_ = cfg.value("rope_interpolate_factor", 8.333333333333334);
  // INT8 exports run natively (int8 activations) unless bf16 was asked for; bf16 exports at `act`
  const bool int8_ckpt = st.info("vidu_blocks.0.self_attention.x_qkv.weight").dt == DT::I8;
  act_ = int8_ckpt ? (act == WT::BF16 ? WT::BF16 : WT::I8) : act;
  const WConv keepc{WT::BF16};
  patch_ = load_linear(st, "patch_embed.0", keepc);
  patch_n_ = load_vec_f32(st, "patch_embed.1.weight");
  c_embed_ = load_linear(st, "c_embed.y_proj", keepc);
  fin_ = load_linear(st, "final_layer.linear", keepc);
  if (avatar) {
    a_embed_ = load_linear(st, "a_embed.0", keepc);
    a_embed_n_ = load_vec_f32(st, "a_embed.1.weight");
    AD_ = a_embed_.K;
  }
  RE_ = 0;
  if (const TInfo* r = st.find("vidu_blocks.0.self_attention.r_embed.weight")) RE_ = (int)r->shape[0];
  // ---- what stays in VRAM: when the blocks' x / a linears do not fit next to `reserve`, units (one stream's linears
  // of a block) go to pinned host memory and stream through two slots per kind: audio units first (one pass per
  // chunk, a few dozen rows), then video units (3 or 4 passes per chunk overlap their copies)
  std::vector<size_t> ux(L_), ua(L_, 0);
  for (int l = 0; l < L_; l++) {
    const std::string b = strf("vidu_blocks.%d.", l);
    ux[l] = unit_bytes(st, b, "x");
    if (avatar) ua[l] = unit_bytes(st, b, "a");
  }
  sync();
  device_trim();
  datapath::UnitStack::Fit fit;
  fit.free = device_free_mem();
  fit.reserve = reserve + ((size_t)512 << 20);
  if (const char* e = std::getenv("KORAT_VIDU_WEIGHTS_MB")) {  // testing: as on a smaller card
    fit.free = (size_t)atoll(e) << 20;
    fit.reserve = 0;
  }
  fit.what = "Vidu Mini";
  std::vector<int> px, pa;
  if (avatar) {
    auto g = datapath::UnitStack::plan_group({ua, ux}, {1.0, 3.0}, fit);
    pa = g[0];
    px = g[1];
  } else {
    px = datapath::UnitStack::plan(ux, fit);
  }
  blocks_.resize(L_);
  sx_.begin(std::make_shared<UnitSrc>(this, &st, false), px, true);
  if (avatar) sa_.begin(std::make_shared<UnitSrc>(this, &st, true), pa, true);
  for (int l = 0; l < L_; l++) {
    const std::string b = strf("vidu_blocks.%d.", l);
    Block& B = blocks_[l];
    sx_.load(l);
    if (avatar) sa_.load(l);
    if (RE_) B.remb = st.upload_bf16(b + "self_attention.r_embed.weight");
  }
  sx_.finish();
  if (avatar) sa_.finish();
  F_ = blocks_[0].x.fc1.N / 2;
  precompute_mod(st);
  bytes_ = patch_.bytes() + c_embed_.bytes() + fin_.bytes() + a_embed_.bytes() + sx_.slot_bytes() + sa_.slot_bytes();
  for (auto& B : blocks_)
    for (Stream* s : {&B.x, &B.a}) bytes_ += s->qkv.bytes() + s->proj.bytes() + s->fc1.bytes() + s->fc2.bytes();
  path_ = path;
  loaded_ = true;
  reset();
  LOGI("Vidu S3 Mini %s loaded from %s: %d blocks (%d x %d heads), ffn %d, %s, %.2f GiB on GPU, %.0f ms",
       avatar ? "Avatar" : "Editing", path.c_str(), L_, D_, H_, F_, mode_desc().c_str(), bytes_ / 1073741824.0, t.ms());
}

std::string ViduMini::mode_desc() const {
  if (blocks_.empty()) return "";
  const VLin& q = blocks_[0].x.qkv;
  const int ns = sx_.n_streamed() + sa_.n_streamed();
  const std::string sm = ns ? strf(", %d/%d units streamed", ns, L_ * (task_ == Task::Avatar ? 2 : 1)) : "";
  if (q.G)
    return strf("W int8 g%d-%d / A %s / attn bf16%s", q.G, blocks_[0].x.fc2.G, act_ == WT::I8 ? "int8 (grouped)" : "bf16",
                sm.c_str());
  const Linear& g = q.lin;
  return strf("W %s%s / A %s / attn bf16%s", kern::dt_name(g.wt), g.group ? strf("+rot%d", g.group).c_str() : "",
              kern::dt_name(act_for(g.wt, act_)), sm.c_str());
}

void ViduMini::unload() {
  sx_.clear();
  sa_.clear();
  blocks_.clear();
  for (Linear* l : {&patch_, &a_embed_, &c_embed_, &fin_}) *l = Linear();
  patch_n_.reset(); a_embed_n_.reset(); fin_scale_.reset();
  qbuf_.reset(); sbuf_.reset(); wbuf_.reset();
  reset();
  loaded_ = false;
  path_.clear();
  bytes_ = 0;
}

void ViduMini::reset() {
  gh_ = gw_ = 0;
  chunk_ = 0;
  cap_.clear();
  ref_.clear();
  cache_.clear();
  acache_.clear();
  cache_frames_.clear();
}

// ---------------- linears ----------------
void ViduMini::vlin(const VLin& L, const bf16_t* x, int64_t ldx, int M, bf16_t* out, int64_t ldo) {
  vidu::LinScratch sc{std::move(qbuf_), std::move(sbuf_), std::move(wbuf_)};
  vidu::i8lin(L, x, ldx, M, out, ldo, act_, sc);
  qbuf_ = std::move(sc.q); sbuf_ = std::move(sc.s); wbuf_ = std::move(sc.w);
}

void ViduMini::small(const Linear& lin, const bf16_t* x, int64_t ldx, int M, bf16_t* out, int64_t ldo) {
  if (M <= 0) return;
  kern::GemmOut o;
  o.out = out; o.ldo = ldo; o.mode = kern::OutMode::StoreBF16;
  linear_any(lin, x, ldx, M, o, WT::BF16);
}

// ---------------- timestep modulation (precomputed per Euler timestep, as precompute_adaln) ----------------
void ViduMini::precompute_mod(const SafeTensors& st) {
  const int n = (int)ts_.size(), D = D_;
  // TimestepEmbedding: phase = bf16(t * 1000) * exp(-ln(1e4) i / 128), [cos | sin] -> bf16 -> linear1 -> silu -> linear2
  std::vector<bf16_t> feat((size_t)n * 256);
  const float c = (float)(-std::log(10000.0));
  for (int s = 0; s < n; s++) {
    const float ph = bf16r(bf16r(ts_[s]) * 1000.f);
    for (int i = 0; i < 128; i++) {
      const float f = std::exp(c * (float)i / 128.f);
      const float a = ph * f;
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
  // silu(temb) feeds every AdaLN (bf16)
  std::vector<bf16_t> temb = download<bf16_t>(h2.get(), (size_t)n * D);
  for (auto& v : temb) {
    const float x = bf2f(v);
    v = f2bf(x / (1.f + std::exp(-x)));
  }
  DBuf st_in = upload(temb);
  DBuf out((size_t)n * 4 * D * 2);
  // AdaLN: (1 + scale, tanh(gate), 1 + mlp scale, tanh(mlp gate)), bf16
  auto adaln = [&](const std::string& name, int rows, DBuf& dst) {
    Linear m = load_linear(st, name, keepc);
    if (m.N != 4 * D || m.K != D) FAIL("%s: unexpected AdaLN shape", name.c_str());
    small(m, st_in.as<bf16_t>(), D, rows, out.as<bf16_t>(), 4 * D);
    std::vector<bf16_t> h = download<bf16_t>(out.get(), (size_t)rows * 4 * D);
    for (int r = 0; r < rows; r++)
      for (int j = 0; j < 4; j++)
        for (int k = 0; k < D; k++) {
          bf16_t& v = h[((size_t)r * 4 + j) * D + k];
          const float x = bf2f(v);
          v = (j & 1) ? f2bf(std::tanh(x)) : f2bf(1.f + x);
        }
    dst = upload(h, false);
  };
  for (int l = 0; l < L_; l++) {
    const std::string b = strf("vidu_blocks.%d.", l);
    adaln(b + "x_adamod.modulate_proj", n, blocks_[l].xmod);
    if (task_ == Task::Avatar) adaln(b + "a_adamod.modulate_proj", 1, blocks_[l].amod);
    adaln(b + "c_adamod.modulate_proj", 1, blocks_[l].cmod);
  }
  {  // final: 1 + linear(silu(temb))
    Linear m = load_linear(st, "final_layer.adaln_modulation.1", keepc);
    small(m, st_in.as<bf16_t>(), D, n, out.as<bf16_t>(), D);
    std::vector<bf16_t> h = download<bf16_t>(out.get(), (size_t)n * D);
    for (auto& v : h) v = f2bf(1.f + bf2f(v));
    fin_scale_ = upload(h, false);
  }
  sync();
}

// ---------------- RoPE tables (vidu_common) ----------------
ViduMini::Rope ViduMini::video_rope(const std::vector<std::array<int, 3>>& grids, int start, bool pinned) const {
  return vidu::video_rope(task_ == Task::Avatar ? vidu::RopeMode::Exp2 : vidu::RopeMode::Pow, grids, start, pinned, HD);
}

ViduMini::Rope ViduMini::temporal_rope(int start, int len) const {
  return vidu::temporal_rope(vidu::RopeMode::Exp2, start, len, HD / 4, interp_);
}

void ViduMini::seg_rope(int p, DBuf& out) const { out = vidu::seg_rope(vidu::RopeMode::Pow, p, HD); }

// ---------------- building blocks ----------------
// tokens fp32 [M][K] -> bf16 -> Linear (+ bias) -> RMSNorm(weight) -> bf16 [M][D] (embedding rounded once more by
// the bf16 cast of the input: callers pass values the official code holds in bf16)
void ViduMini::embed(const Linear& lin, const DBuf& nw, const float* in, int M, int K, DBuf& out) {
  DBuf xb((size_t)M * K * 2), y((size_t)M * D_ * 2);
  kern::f32_to_bf16(in, xb.as<bf16_t>(), (int64_t)M * K, st_main());
  small(lin, xb.as<bf16_t>(), K, M, y.as<bf16_t>(), D_);
  if (out.size() < (size_t)M * D_ * 2) out = DBuf((size_t)M * D_ * 2);
  kv::norm_mod(y.as<bf16_t>(), D_, M, D_, nw.as<float>(), nullptr, 1e-6f, out.as<bf16_t>(), D_, st_main());
}

static const bf16_t* modv(const DBuf& m, int row, int j, int D) { return m.as<bf16_t>() + ((size_t)row * 4 + j) * D; }

// rows of one stream -> qkv [M][3D] (per head [q | k | v]) of norm(x) * scale
void ViduMini::qkv_rows(const VLin& qkv, const DBuf& x, int M, const bf16_t* scale, DBuf& out) {
  if (t1_.size() < (size_t)M * D_ * 2) t1_ = DBuf((size_t)M * D_ * 2);
  if (out.size() < (size_t)M * 3 * D_ * 2) out = DBuf((size_t)M * 3 * D_ * 2);
  kv::norm_mod(x.as<bf16_t>(), D_, M, D_, nullptr, scale, 1e-6f, t1_.as<bf16_t>(), D_, st_main());
  vlin(qkv, t1_.as<bf16_t>(), D_, M, out.as<bf16_t>(), 3 * D_);
}

// q / k of qkv rows in place: per-head RMSNorm, rope (rows of r, or none), segment rotation, additive embedding;
// raw: the normalised, unrotated k (k_raw [M][H][D]) when given
void ViduMini::norm_rope(DBuf& qkv, int r0, int M, const DBuf& qn, const DBuf& kn, const Rope* r, int rt0, const DBuf* seg,
                         const bf16_t* add, int64_t add_ts, bf16_t* k_raw, bool do_q, bool audio) {
  for (int which = do_q ? 0 : 1; which < 2; which++) {
    kv::HeadRope a;
    bf16_t* p = qkv.as<bf16_t>() + (size_t)r0 * 3 * D_ + which * HD;
    a.x = p; a.ts = 3 * D_; a.hs = 3 * HD;
    a.M = M; a.H = H_; a.D = HD;
    a.nw = (which ? kn : qn).as<float>(); a.eps = 1e-6f;
    const int half = audio ? HD / 8 : HD / 2;
    if (r) { a.cos = r->cos.as<float>() + (size_t)rt0 * half; a.sin = r->sin.as<float>() + (size_t)rt0 * half; a.tab_ts = half; }
    a.axes = audio ? 1 : 3;
    a.rw = audio ? HD / 4 : 0;
    if (seg) { a.scos = seg->as<bf16_t>(); a.ssin = seg->as<bf16_t>() + HD / 2; }
    a.add = add; a.add_ts = add_ts;
    a.y = p; a.yts = a.ts; a.yhs = a.hs;
    if (which == 1 && k_raw) { a.raw = k_raw; a.rts = D_; a.rhs = HD; }
    kv::head_rope(a, st_main());
  }
}

// K / V of qkv rows (k already rotated in place) -> compact [M][H][D] copies
void ViduMini::take_kv(const DBuf& qkv, int M, KV& out, bool k_too) {
  out.n = M;
  if (k_too) {
    out.k = DBuf((size_t)M * D_ * 2, false);
    kv::copy_heads(qkv.as<bf16_t>() + HD, 3 * D_, 3 * HD, M, H_, HD, out.k.as<bf16_t>(), D_, HD, st_main());
  }
  out.v = DBuf((size_t)M * D_ * 2, false);
  kv::copy_heads(qkv.as<bf16_t>() + 2 * HD, 3 * D_, 3 * HD, M, H_, HD, out.v.as<bf16_t>(), D_, HD, st_main());
}

// attention of the q rows of qkv over [A segment (n_a compact rows of ka / va) ; B (the k / v of qkv rows b0 .. b0 + nb)]
void ViduMini::attend(const DBuf& qkv, int q0, int M, const bf16_t* ka, const bf16_t* va, int n_a, int b0, int nb, DBuf& o) {
  if (o.size() < (size_t)(q0 + M) * D_ * 2) FAIL("internal: attention output too small");
  kern::AttnArgs at;
  const bf16_t* base = qkv.as<bf16_t>();
  at.q = base + (size_t)q0 * 3 * D_; at.q_ts = 3 * D_; at.q_hs = 3 * HD;
  at.ka = n_a ? ka : base + (size_t)b0 * 3 * D_ + HD; at.va = n_a ? va : base + (size_t)b0 * 3 * D_ + 2 * HD;
  at.a_ts = n_a ? D_ : 3 * D_; at.a_hs = n_a ? HD : 3 * HD; at.lenA = n_a;
  at.kb = base + (size_t)b0 * 3 * D_ + HD; at.vb = base + (size_t)b0 * 3 * D_ + 2 * HD; at.b_ts = 3 * D_; at.b_hs = 3 * HD;
  at.lenB = nb;
  at.o = o.as<bf16_t>() + (size_t)q0 * D_; at.o_ts = D_; at.o_hs = HD;
  at.Mq = M; at.heads = H_; at.heads_per_kv = 1; at.d = HD; at.scale = 1.f / std::sqrt((float)HD);
  rt::attention(at, st_main());
}

// x += norm(proj(o)) * gate
void ViduMini::proj_resid(const VLin& proj, const DBuf& o, int r0, int M, DBuf& x, const bf16_t* gate) {
  if (t2_.size() < (size_t)M * D_ * 2) t2_ = DBuf((size_t)M * D_ * 2);
  vlin(proj, o.as<bf16_t>() + (size_t)r0 * D_, D_, M, t2_.as<bf16_t>(), D_);
  kv::resid_gate(x.as<bf16_t>(), D_, t2_.as<bf16_t>(), D_, M, D_, gate, 1e-6f, st_main());
}

// x += norm(fc2(swiglu(fc1(norm(x) * scale)))) * gate
void ViduMini::mlp(const Stream& s, DBuf& x, int M, const bf16_t* scale, const bf16_t* gate) {
  const int F = s.fc1.N / 2;
  if (t1_.size() < (size_t)M * D_ * 2) t1_ = DBuf((size_t)M * D_ * 2);
  if (t3_.size() < (size_t)M * 2 * F * 2) t3_ = DBuf((size_t)M * 2 * F * 2);
  if (t4_.size() < (size_t)M * F * 2) t4_ = DBuf((size_t)M * F * 2);
  if (t2_.size() < (size_t)M * D_ * 2) t2_ = DBuf((size_t)M * D_ * 2);
  kv::norm_mod(x.as<bf16_t>(), D_, M, D_, nullptr, scale, 1e-6f, t1_.as<bf16_t>(), D_, st_main());
  vlin(s.fc1, t1_.as<bf16_t>(), D_, M, t3_.as<bf16_t>(), 2 * F);
  kv::swiglu(t3_.as<bf16_t>(), 2 * F, M, F, t4_.as<bf16_t>(), F, st_main());
  vlin(s.fc2, t4_.as<bf16_t>(), F, M, t2_.as<bf16_t>(), D_);
  kv::resid_gate(x.as<bf16_t>(), D_, t2_.as<bf16_t>(), D_, M, D_, gate, 1e-6f, st_main());
}

// velocity rows: final linear of norm(x) * scale[step] (bf16) -> fp32
void ViduMini::final_out(const DBuf& x, int M, int step, float* v) {
  if (t1_.size() < (size_t)M * D_ * 2) t1_ = DBuf((size_t)M * D_ * 2);
  DBuf y((size_t)M * CH * 2);
  kv::norm_mod(x.as<bf16_t>(), D_, M, D_, nullptr, fin_scale_.as<bf16_t>() + (size_t)step * D_, 1e-6f, t1_.as<bf16_t>(), D_,
               st_main());
  small(fin_, t1_.as<bf16_t>(), D_, M, y.as<bf16_t>(), CH);
  kern::bf16_to_f32(y.as<bf16_t>(), v, (int64_t)M * CH, st_main());
}

// [parts...] -> one compact K / V buffer (n rows); the attention's A segment
void ViduMini::gather(const std::vector<std::pair<const bf16_t*, int>>& ks, const std::vector<const bf16_t*>& vs, int& n) {
  n = 0;
  for (auto& p : ks) n += p.second;
  const size_t need = (size_t)(n + 64) * D_ * 2;
  if (ak_.size() < need) { ak_ = DBuf(need); av_ = DBuf(need); ak_.zero(); av_.zero(); }
  size_t r = 0;
  for (size_t i = 0; i < ks.size(); i++) {
    const size_t b = (size_t)ks[i].second * D_ * 2;
    if (!b) continue;
    if (ks[i].first != ak_.as<bf16_t>() + r * D_)
      HIP_CHECK(hipMemcpyAsync(ak_.as<bf16_t>() + r * D_, ks[i].first, b, hipMemcpyDefault, st_main()));
    HIP_CHECK(hipMemcpyAsync(av_.as<bf16_t>() + r * D_, vs[i], b, hipMemcpyDefault, st_main()));
    r += ks[i].second;
  }
}

// rotate stored raw keys (n rows) by r (rows r0..) + add into dst (compact)
void ViduMini::rotate_keys(const bf16_t* src, int n, const Rope& r, int r0, const bf16_t* add, bf16_t* dst) {
  if (!n) return;
  kv::HeadRope a;
  a.x = src; a.ts = D_; a.hs = HD;
  a.M = n; a.H = H_; a.D = HD;
  a.cos = r.cos.as<float>() + (size_t)r0 * (HD / 2); a.sin = r.sin.as<float>() + (size_t)r0 * (HD / 2); a.tab_ts = HD / 2;
  a.axes = 3;
  a.add = add; a.add_ts = 0;
  a.y = dst; a.yts = D_; a.yhs = HD;
  kv::head_rope(a, st_main());
}

// ---------------- caption (shared by Avatar and Editing) ----------------
// caption tokens through every block: K / V per layer (normalised, no rope); the residual stream updated by the
// caption self-attention and c_mlp except after the last block
void ViduMini::caption_pass(const float* caption, int Lc) {
  SafeTensors st(path_);
  cap_.clear(); cap_.resize(L_);
  DBuf xb((size_t)Lc * TD_ * 2), c((size_t)Lc * D_ * 2);
  kern::f32_to_bf16(caption, xb.as<bf16_t>(), (int64_t)Lc * TD_, st_main());
  small(c_embed_, xb.as<bf16_t>(), TD_, Lc, c.as<bf16_t>(), D_);
  DBuf qkv, o((size_t)Lc * D_ * 2);
  for (int l = 0; l < L_; l++) {
    const std::string b = strf("vidu_blocks.%d.", l);
    Block& B = blocks_[l];
    const bool last = !st.has(b + "self_attention.c_proj.weight");
    Stream s;
    load_stream(st, b, "c", s, !last, !last, false);
    qkv_rows(s.qkv, c, Lc, modv(B.cmod, 0, 0, D_), qkv);
    norm_rope(qkv, 0, Lc, s.qn, s.kn, nullptr, 0, nullptr, nullptr, 0, nullptr, true, false);
    take_kv(qkv, Lc, cap_[l], true);
    if (!last) {
      attend(qkv, 0, Lc, nullptr, nullptr, 0, 0, Lc, o);
      proj_resid(s.proj, o, 0, Lc, c, modv(B.cmod, 0, 1, D_));
      mlp(s, c, Lc, modv(B.cmod, 0, 2, D_), modv(B.cmod, 0, 3, D_));
    }
    sync();  // the stream's weights are freed with s
  }
}

// ---------------- Editing ----------------
void ViduMini::edit_prefill(const float* caption, int Lc, const std::vector<const float*>& refs,
                            const std::vector<std::pair<int, int>>& ref_grids, int gh, int gw) {
  if (!loaded_ || task_ != Task::Editing) FAIL("Vidu Mini Editing not loaded");
  if (refs.empty() || refs.size() > 2 || refs.size() != ref_grids.size()) FAIL("Vidu Mini Editing takes one or two references");
  reset();
  gh_ = gh; gw_ = gw;
  caption_pass(caption, Lc);
  // references: patch embedding, then every block with the t = 0 modulation; rope from T = 0 (pinned with two), then
  // the segment-2 rotation; queries attend to [reference ; caption]
  int R = 0;
  std::vector<std::array<int, 3>> grids;
  for (auto& g : ref_grids) { grids.push_back({1, g.first, g.second}); R += g.first * g.second; }
  DBuf rin((size_t)R * CH * 4);
  {
    size_t off = 0;
    for (size_t i = 0; i < refs.size(); i++) {
      const size_t n = (size_t)ref_grids[i].first * ref_grids[i].second * CH;
      HIP_CHECK(hipMemcpyAsync(rin.as<float>() + off, refs[i], n * 4, hipMemcpyDeviceToDevice, st_main()));
      off += n;
    }
  }
  DBuf x;
  embed(patch_, patch_n_, rin.as<float>(), R, CH, x);
  const Rope rr = video_rope(grids, 0, refs.size() > 1);
  DBuf seg2;
  seg_rope(2, seg2);
  ref_.clear(); ref_.resize(L_);
  DBuf qkv, o((size_t)R * D_ * 2);
  for (int l = 0; l < L_; l++) {
    const Block& B = blocks_[l];
    acquire(l, false);
    qkv_rows(B.x.qkv, x, R, modv(B.xmod, 0, 0, D_), qkv);
    norm_rope(qkv, 0, R, B.x.qn, B.x.kn, &rr, 0, &seg2, nullptr, 0, nullptr, true, false);
    take_kv(qkv, R, ref_[l], true);
    {  // keys [reference ; caption]: the reference's own rows as segment A (compact copy), the caption as B
      kern::AttnArgs at;
      const bf16_t* base = qkv.as<bf16_t>();
      at.q = base; at.q_ts = 3 * D_; at.q_hs = 3 * HD;
      at.ka = ref_[l].k.as<bf16_t>(); at.va = ref_[l].v.as<bf16_t>(); at.a_ts = D_; at.a_hs = HD; at.lenA = R;
      at.kb = cap_[l].k.as<bf16_t>(); at.vb = cap_[l].v.as<bf16_t>(); at.b_ts = D_; at.b_hs = HD; at.lenB = cap_[l].n;
      at.o = o.as<bf16_t>(); at.o_ts = D_; at.o_hs = HD;
      at.Mq = R; at.heads = H_; at.heads_per_kv = 1; at.d = HD; at.scale = 1.f / std::sqrt((float)HD);
      rt::attention(at, st_main());
    }
    proj_resid(B.x.proj, o, 0, R, x, modv(B.xmod, 0, 1, D_));
    mlp(B.x, x, R, modv(B.xmod, 0, 2, D_), modv(B.xmod, 0, 3, D_));
    release(l, false);
  }
  sync();
}

void ViduMini::edit_chunk(const float* source, const float* noise, float* out) {
  if (!loaded_ || task_ != Task::Editing || ref_.empty()) FAIL("Vidu Mini Editing: no prefill");
  const int T = gh_ * gw_, nc = (int)cache_.size(), sink = std::min(sink_chunks_, nc);
  const bool cache_sink = chunk_ < sink_chunks_;
  const Rope pv = video_rope({{1, gh_, gw_}}, nc, false);
  const Rope pw = video_rope({{nc - sink, gh_, gw_}}, sink, false);
  room(2 * T);
  DBuf seg1;
  seg_rope(1, seg1);
  // the source frame: its path does not depend on the target, so its K / V per layer are computed once per chunk
  std::vector<KV> src(L_);
  {
    DBuf xs, qkv, o((size_t)T * D_ * 2);
    embed(patch_, patch_n_, source, T, CH, xs);
    for (int l = 0; l < L_; l++) {
      const Block& B = blocks_[l];
      acquire(l, false);
      qkv_rows(B.x.qkv, xs, T, modv(B.xmod, 0, 0, D_), qkv);
      norm_rope(qkv, 0, T, B.x.qn, B.x.kn, &pv, 0, &seg1, nullptr, 0, nullptr, true, false);
      take_kv(qkv, T, src[l], true);
      attend(qkv, 0, T, nullptr, nullptr, 0, 0, T, o);
      proj_resid(B.x.proj, o, 0, T, xs, modv(B.xmod, 0, 1, D_));
      mlp(B.x, xs, T, modv(B.xmod, 0, 2, D_), modv(B.xmod, 0, 3, D_));
      release(l, false);
    }
  }
  // the target: Euler over the timesteps; K / V of the last evaluation (step 1) go to the cache
  DBuf video((size_t)T * CH * 4), vel((size_t)T * CH * 4), vin((size_t)T * CH * 4);
  HIP_CHECK(hipMemcpyAsync(video.get(), noise, (size_t)T * CH * 4, hipMemcpyDeviceToDevice, st_main()));
  std::vector<KV> cur(L_);
  const int ns = (int)ts_.size();
  for (int step = ns - 1; step >= 1; step--) {
    const float s = ts_[step - 1], t = ts_[step];
    const bool write = step == 1;
    // the model input is video.to(bf16)
    HIP_CHECK(hipMemcpyAsync(vin.get(), video.get(), (size_t)T * CH * 4, hipMemcpyDeviceToDevice, st_main()));
    kv::round_bf16(vin.as<float>(), (int64_t)T * CH, st_main());
    DBuf x, qkv, o((size_t)T * D_ * 2);
    embed(patch_, patch_n_, vin.as<float>(), T, CH, x);
    for (int l = 0; l < L_; l++) {
      const Block& B = blocks_[l];
      acquire(l, false);
      qkv_rows(B.x.qkv, x, T, modv(B.xmod, step, 0, D_), qkv);
      bf16_t* raw = nullptr;
      if (write) {
        cur[l].n = T;
        cur[l].k = DBuf((size_t)T * D_ * 2, false);
        if (!cache_sink) raw = cur[l].k.as<bf16_t>();
      }
      norm_rope(qkv, 0, T, B.x.qn, B.x.kn, &pv, 0, nullptr, nullptr, 0, raw, true, false);
      if (write) {
        if (cache_sink) kv::copy_heads(qkv.as<bf16_t>() + HD, 3 * D_, 3 * HD, T, H_, HD, cur[l].k.as<bf16_t>(), D_, HD, st_main());
        cur[l].v = DBuf((size_t)T * D_ * 2, false);
        kv::copy_heads(qkv.as<bf16_t>() + 2 * HD, 3 * D_, 3 * HD, T, H_, HD, cur[l].v.as<bf16_t>(), D_, HD, st_main());
      }
      // keys: [sinks (rotated) ; window (re-rotated in place after the sinks) ; reference ; caption ; source] + current
      std::vector<std::pair<const bf16_t*, int>> ks;
      std::vector<const bf16_t*> vs;
      int r0 = 0, wn = 0;
      datapath::Offload::Read rd(kvout_);  // K / V of chunks that left VRAM, for the gather's copies
      for (int c = 0; c < nc; c++) {
        ks.push_back({cache_[c][l].kp(rd), cache_[c][l].n});
        vs.push_back(cache_[c][l].vp(rd));
        (c < sink ? r0 : wn) += cache_[c][l].n;
      }
      ks.push_back({ref_[l].k.as<bf16_t>(), ref_[l].n}); vs.push_back(ref_[l].v.as<bf16_t>());
      ks.push_back({cap_[l].k.as<bf16_t>(), cap_[l].n}); vs.push_back(cap_[l].v.as<bf16_t>());
      ks.push_back({src[l].k.as<bf16_t>(), src[l].n}); vs.push_back(src[l].v.as<bf16_t>());
      int na = 0;
      gather(ks, vs, na);
      rd.end();
      rotate_keys(ak_.as<bf16_t>() + (size_t)r0 * D_, wn, pw, 0, nullptr, ak_.as<bf16_t>() + (size_t)r0 * D_);
      attend(qkv, 0, T, ak_.as<bf16_t>(), av_.as<bf16_t>(), na, 0, T, o);
      proj_resid(B.x.proj, o, 0, T, x, modv(B.xmod, step, 1, D_));
      mlp(B.x, x, T, modv(B.xmod, step, 2, D_), modv(B.xmod, step, 3, D_));
      release(l, false);
    }
    final_out(x, T, step, vel.as<float>());
    kv::euler(video.as<float>(), vel.as<float>(), (int64_t)T * CH, s - t, false, st_main());
  }
  HIP_CHECK(hipMemcpyAsync(out, video.get(), (size_t)T * CH * 4, hipMemcpyDeviceToDevice, st_main()));
  push_chunk(std::move(cur), std::vector<KV>(), 1);
  sync();
}

// ---------------- Avatar ----------------
void ViduMini::avatar_prompt(const float* caption, int Lc) {
  if (!loaded_ || task_ != Task::Avatar) FAIL("Vidu Mini Avatar not loaded");
  caption_pass(caption, Lc);
}

// identity references: each through every block with the t = 0 modulation, rope from T = 0 (pinned), the identity
// embedding of its index (1-based) added to q / k; they attend to themselves only
void ViduMini::avatar_refs(const std::vector<const float*>& refs, const std::vector<std::pair<int, int>>& grids) {
  if (!loaded_ || task_ != Task::Avatar) FAIL("Vidu Mini Avatar not loaded");
  if (refs.size() > 3 || refs.size() != grids.size()) FAIL("Vidu Mini Avatar takes at most three references");
  if (!refs.empty() && RE_ < 4) FAIL("this Vidu Mini Avatar checkpoint has no identity embeddings for references");
  ref_.clear();
  if (refs.empty()) return;
  int R = 0;
  std::vector<std::array<int, 3>> g3;
  std::vector<int> r0s;
  for (auto& g : grids) { r0s.push_back(R); g3.push_back({1, g.first, g.second}); R += g.first * g.second; }
  DBuf rin((size_t)R * CH * 4);
  for (size_t i = 0; i < refs.size(); i++)
    HIP_CHECK(hipMemcpyAsync(rin.as<float>() + (size_t)r0s[i] * CH, refs[i], (size_t)grids[i].first * grids[i].second * CH * 4,
                             hipMemcpyDeviceToDevice, st_main()));
  DBuf x;
  embed(patch_, patch_n_, rin.as<float>(), R, CH, x);
  const Rope rr = video_rope(g3, 0, true);
  ref_.clear(); ref_.resize(L_);
  DBuf qkv, o((size_t)R * D_ * 2);
  for (int l = 0; l < L_; l++) {
    const Block& B = blocks_[l];
    acquire(l, false);
    qkv_rows(B.x.qkv, x, R, modv(B.xmod, 0, 0, D_), qkv);
    for (size_t i = 0; i < refs.size(); i++)
      norm_rope(qkv, r0s[i], grids[i].first * grids[i].second, B.x.qn, B.x.kn, &rr, r0s[i], nullptr,
                B.remb.as<bf16_t>() + (i + 1) * HD, 0, nullptr, true, false);
    take_kv(qkv, R, ref_[l], true);
    attend(qkv, 0, R, ref_[l].k.as<bf16_t>(), ref_[l].v.as<bf16_t>(), R, 0, 0, o);
    proj_resid(B.x.proj, o, 0, R, x, modv(B.xmod, 0, 1, D_));
    mlp(B.x, x, R, modv(B.xmod, 0, 2, D_), modv(B.xmod, 0, 3, D_));
    release(l, false);
  }
  sync();
}

// the audio rows of a chunk through every block: rotated K / V per layer for the video (aud), raw K / V for the cache
void ViduMini::audio_pass(const float* audio, int A, std::vector<KV>& aud, std::vector<KV>& raw) {
  int ha = 0;
  for (auto& c : acache_) ha += c[0].n;
  const Rope ar = temporal_rope(ha, A), hr = temporal_rope(0, ha);
  DBuf x, qkv, o((size_t)A * D_ * 2);
  embed(a_embed_, a_embed_n_, audio, A, AD_, x);
  aud.clear(); aud.resize(L_);
  raw.clear(); raw.resize(L_);
  for (int l = 0; l < L_; l++) {
    const Block& B = blocks_[l];
    acquire(l, true);
    qkv_rows(B.a.qkv, x, A, modv(B.amod, 0, 0, D_), qkv);
    raw[l].n = A;
    raw[l].k = DBuf((size_t)A * D_ * 2, false);
    norm_rope(qkv, 0, A, B.a.qn, B.a.kn, &ar, 0, nullptr, nullptr, 0, raw[l].k.as<bf16_t>(), true, true);
    take_kv(qkv, A, aud[l], true);
    raw[l].v = DBuf((size_t)A * D_ * 2, false);
    HIP_CHECK(hipMemcpyAsync(raw[l].v.get(), aud[l].v.get(), (size_t)A * D_ * 2, hipMemcpyDeviceToDevice, st_main()));
    // keys: [history audio (re-rotated from 0) ; caption] + the current audio
    std::vector<std::pair<const bf16_t*, int>> ks;
    std::vector<const bf16_t*> vs;
    if (ha) {
      const size_t need = (size_t)(ha + 64) * D_ * 2;
      if (wk_.size() < need) wk_ = DBuf(need);
      int r = 0;
      for (auto& c : acache_) {
        kv::HeadRope a;
        a.x = c[l].k.as<bf16_t>(); a.ts = D_; a.hs = HD; a.M = c[l].n; a.H = H_; a.D = HD;
        a.cos = hr.cos.as<float>() + (size_t)r * (HD / 8); a.sin = hr.sin.as<float>() + (size_t)r * (HD / 8); a.tab_ts = HD / 8;
        a.axes = 1; a.rw = HD / 4;
        a.y = wk_.as<bf16_t>() + (size_t)r * D_; a.yts = D_; a.yhs = HD;
        kv::head_rope(a, st_main());
        ks.push_back({wk_.as<bf16_t>() + (size_t)r * D_, c[l].n});
        vs.push_back(c[l].v.as<bf16_t>());
        r += c[l].n;
      }
    }
    ks.push_back({cap_[l].k.as<bf16_t>(), cap_[l].n}); vs.push_back(cap_[l].v.as<bf16_t>());
    int na = 0;
    gather(ks, vs, na);
    attend(qkv, 0, A, ak_.as<bf16_t>(), av_.as<bf16_t>(), na, 0, A, o);
    proj_resid(B.a.proj, o, 0, A, x, modv(B.amod, 0, 1, D_));
    mlp(B.a, x, A, modv(B.amod, 0, 2, D_), modv(B.amod, 0, 3, D_));
    release(l, true);
  }
}

// video rows (bf16 values as fp32, F frames after the history) through every block at `step`: velocity (bf16 values)
// into vel when given; write: their raw K / V per layer into cur
void ViduMini::avatar_forward(const float* video, int F, int step, const std::vector<KV>& aud, std::vector<KV>* cur,
                              float* vel) {
  const int T = gh_ * gw_, M = F * T;
  int hf = 0;
  for (int f : cache_frames_) hf += f;
  const Rope pv = video_rope({{F, gh_, gw_}}, hf, false);
  const Rope ph = video_rope({{hf, gh_, gw_}}, 0, false);
  DBuf x, qkv, o((size_t)M * D_ * 2);
  embed(patch_, patch_n_, video, M, CH, x);
  if (cur) { cur->clear(); cur->resize(L_); }
  for (int l = 0; l < L_; l++) {
    const Block& B = blocks_[l];
    acquire(l, false);
    const bf16_t* ident = RE_ ? B.remb.as<bf16_t>() : nullptr;
    qkv_rows(B.x.qkv, x, M, modv(B.xmod, step, 0, D_), qkv);
    bf16_t* raw = nullptr;
    if (cur) {
      (*cur)[l].n = M;
      (*cur)[l].k = DBuf((size_t)M * D_ * 2, false);
      raw = (*cur)[l].k.as<bf16_t>();
    }
    norm_rope(qkv, 0, M, B.x.qn, B.x.kn, &pv, 0, nullptr, ident, 0, raw, true, false);
    if (cur) {
      (*cur)[l].v = DBuf((size_t)M * D_ * 2, false);
      kv::copy_heads(qkv.as<bf16_t>() + 2 * HD, 3 * D_, 3 * HD, M, H_, HD, (*cur)[l].v.as<bf16_t>(), D_, HD, st_main());
    }
    // keys: [references ; history (rotated from 0, + identity) ; audio ; caption] + the current frames
    std::vector<std::pair<const bf16_t*, int>> ks;
    std::vector<const bf16_t*> vs;
    int r0 = 0, hn = 0;
    if (!ref_.empty()) { ks.push_back({ref_[l].k.as<bf16_t>(), ref_[l].n}); vs.push_back(ref_[l].v.as<bf16_t>()); r0 = ref_[l].n; }
    datapath::Offload::Read rd(kvout_);  // K / V of chunks that left VRAM, for the gather's copies
    for (auto& c : cache_) {  // history: rotated (from 0, + identity) in place below
      ks.push_back({c[l].kp(rd), c[l].n});
      vs.push_back(c[l].vp(rd));
      hn += c[l].n;
    }
    ks.push_back({aud[l].k.as<bf16_t>(), aud[l].n}); vs.push_back(aud[l].v.as<bf16_t>());
    ks.push_back({cap_[l].k.as<bf16_t>(), cap_[l].n}); vs.push_back(cap_[l].v.as<bf16_t>());
    int na = 0;
    gather(ks, vs, na);
    rd.end();
    rotate_keys(ak_.as<bf16_t>() + (size_t)r0 * D_, hn, ph, 0, ident, ak_.as<bf16_t>() + (size_t)r0 * D_);
    attend(qkv, 0, M, ak_.as<bf16_t>(), av_.as<bf16_t>(), na, 0, M, o);
    proj_resid(B.x.proj, o, 0, M, x, modv(B.xmod, step, 1, D_));
    mlp(B.x, x, M, modv(B.xmod, step, 2, D_), modv(B.xmod, step, 3, D_));
    release(l, false);
  }
  if (vel) final_out(x, M, step, vel);
}

void ViduMini::room(int M) {
  int keys = M + 512;
  for (auto& c : cache_) keys += c.empty() ? 0 : c[0].n;
  if (!cap_.empty()) keys += cap_[0].n;
  if (!ref_.empty()) keys += ref_[0].n;
  const size_t row = (size_t)D_ * 2 * 10 + (size_t)F_ * 2 * 4;  // streams, qkv, SwiGLU, quantised rows
  const size_t need = (size_t)M * D_ * 4 * L_ + (size_t)(((size_t)2 * M * row + (size_t)keys * D_ * 4) * 1.25) + (512ull << 20);
  std::vector<std::vector<KV>*> order;
  for (auto& c : cache_) order.push_back(&c);
  vidu::make_room(kvout_, order, need);
}

void ViduMini::push_chunk(std::vector<KV>&& video, std::vector<KV>&& audio, int frames) {
  cache_.push_back(std::move(video));
  acache_.push_back(std::move(audio));
  cache_frames_.push_back(frames);
  if ((int)cache_.size() > sink_chunks_ + window_chunks_) {
    cache_.erase(cache_.begin() + sink_chunks_);
    acache_.erase(acache_.begin() + sink_chunks_);
    cache_frames_.erase(cache_frames_.begin() + sink_chunks_);
  }
  chunk_++;
}

void ViduMini::avatar_prefill(const float* head, int gh, int gw, const float* audio) {
  if (!loaded_ || task_ != Task::Avatar) FAIL("Vidu Mini Avatar not loaded");
  if (cap_.empty()) FAIL("Vidu Mini Avatar: no prompt");
  cache_.clear(); acache_.clear(); cache_frames_.clear();
  chunk_ = 0;
  gh_ = gh; gw_ = gw;
  std::vector<KV> aud, raw, cur;
  audio_pass(audio, 8, aud, raw);
  const int T = gh * gw;
  DBuf hb((size_t)T * CH * 4);
  HIP_CHECK(hipMemcpyAsync(hb.get(), head, (size_t)T * CH * 4, hipMemcpyDeviceToDevice, st_main()));
  kv::round_bf16(hb.as<float>(), (int64_t)T * CH, st_main());
  avatar_forward(hb.as<float>(), 1, 0, aud, &cur, nullptr);
  push_chunk(std::move(cur), std::move(raw), 1);
  sync();
}

void ViduMini::avatar_chunk(const float* audio, const float* noise, float* out) {
  if (!loaded_ || task_ != Task::Avatar || cache_.empty()) FAIL("Vidu Mini Avatar: no prefill");
  const int T = gh_ * gw_, F = 3, M = F * T;
  room(M);
  std::vector<KV> aud, raw, cur;
  audio_pass(audio, 25, aud, raw);
  // the noise is cast to bf16 and back; each update is bf16(velocity * (s - t)) added in fp32
  DBuf video((size_t)M * CH * 4), vin((size_t)M * CH * 4), vel((size_t)M * CH * 4);
  HIP_CHECK(hipMemcpyAsync(video.get(), noise, (size_t)M * CH * 4, hipMemcpyDeviceToDevice, st_main()));
  kv::round_bf16(video.as<float>(), (int64_t)M * CH, st_main());
  const bool clean_sink = chunk_ < sink_chunks_;
  const int ns = (int)ts_.size();
  for (int step = ns - 1; step >= 1; step--) {
    const float s = ts_[step - 1], t = ts_[step];
    HIP_CHECK(hipMemcpyAsync(vin.get(), video.get(), (size_t)M * CH * 4, hipMemcpyDeviceToDevice, st_main()));
    kv::round_bf16(vin.as<float>(), (int64_t)M * CH, st_main());
    avatar_forward(vin.as<float>(), F, step, aud, !clean_sink && step == 1 ? &cur : nullptr, vel.as<float>());
    kv::euler(video.as<float>(), vel.as<float>(), (int64_t)M * CH, s - t, true, st_main());
  }
  kv::round_bf16(video.as<float>(), (int64_t)M * CH, st_main());
  if (clean_sink) avatar_forward(video.as<float>(), F, 0, aud, &cur, nullptr);
  HIP_CHECK(hipMemcpyAsync(out, video.get(), (size_t)M * CH * 4, hipMemcpyDeviceToDevice, st_main()));
  push_chunk(std::move(cur), std::move(raw), F);
  sync();
}

}  // namespace korat
