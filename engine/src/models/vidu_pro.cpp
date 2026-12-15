// Vidu S3 Pro backbone, see vidu_pro.h.
#include "core/os.h"
#include "models/vidu_pro.h"
#include "runtime/datapath/uploader.h"
#include "runtime/ops.h"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <fstream>
#include <nlohmann/json.hpp>

namespace korat {

namespace kv = kern::vidu;
using vidu::RopeMode;

static inline float bf16r(float v) { return bf2f(f2bf(v)); }
static const bf16_t* modv(const DBuf& m, int row, int j, int D) { return m.as<bf16_t>() + ((size_t)row * 4 + j) * D; }
static void grow(DBuf& b, size_t bytes) {
  if (b.size() < bytes) b = DBuf(bytes);
}

struct ViduPro::Slot {
  DBuf buf;
  int layer = -1;
  bool ready = false;
  std::unique_ptr<UploadBatch> batch;
  hipEvent_t used = nullptr;
};

ViduPro::ViduPro() {
  for (auto& s : slot_) s = std::make_unique<Slot>();
}

ViduPro::~ViduPro() {
  unload();
  for (auto& s : slot_)
    if (s && s->used) (void)hipEventDestroy(s->used);
}

bool ViduPro::is_vidu_pro(const SafeTensors& st) {
  return st.has("patch_embed.0.weight") && st.has("vidu_blocks.0.x_adamod.modulate_proj.weight") &&
         st.has("vidu_blocks.1.x_mlp.router.gate.weight");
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
ViduPro::W4 ViduPro::load_w4(const SafeTensors& st, const std::string& name) {
  W4 L;
  const TInfo& w = st.info(name + ".weight");
  if (w.dt == DT::U8) {
    const TInfo& g = st.info(name + ".group_scale");
    const TInfo& c = st.info(name + ".channel_scale");
    const TInfo& v = st.info(name + ".inv_smooth");
    L.N = (int)w.shape[0];
    L.Kp = (int)w.shape[1] * 2;
    if (L.Kp % 128 || g.shape[1] * 16 != L.Kp || c.numel() != L.N || v.numel() != L.Kp || g.dt != DT::U8 || c.dt != DT::F32 ||
        v.dt != DT::F32)
      FAIL("%s: unexpected W4A8 layout", name.c_str());
    // the true input width: the last column of the smoothing that is not padding
    const std::vector<float> iv = st.to_f32(name + ".inv_smooth");
    int K = L.Kp;
    while (K > L.Kp - 128 && iv[K - 1] == 0.f) K--;
    L.K = K;
    L.w = st.upload_raw(name + ".weight");
    L.gs = st.upload_raw(name + ".group_scale");
    L.cs = st.upload_raw(name + ".channel_scale");
    L.inv = upload(iv, false);
    return L;
  }
  L.lin = load_linear(st, name, conv_, false);
  L.N = L.lin.N;
  L.K = L.Kp = L.lin.K;
  return L;
}

void ViduPro::load_c(const SafeTensors& st, int l, CStream& c) {
  const std::string b = strf("vidu_blocks.%d.", l);
  c.qkv = load_w4(st, b + "self_attention.c_qkv");
  c.qn = load_vec_f32(st, b + "self_attention.c_q_layernorm.weight");
  c.kn = load_vec_f32(st, b + "self_attention.c_k_layernorm.weight");
  if (!blocks_[l].last) {
    c.proj = load_w4(st, b + "self_attention.c_proj");
    c.mlp.fc1 = load_w4(st, b + "c_mlp.linear_fc1");
    c.mlp.fc2 = load_w4(st, b + "c_mlp.linear_fc2");
  }
}

void ViduPro::load(const std::string& path, const WConv& conv, WT act, size_t reserve) {
  if (loaded_ && path == path_ && conv == conv_ && act == act_) return;
  unload();
  (void)reserve;
  Timer t;
  st_ = std::make_unique<SafeTensors>(path);
  const SafeTensors& st = *st_;
  if (!is_vidu_pro(st)) FAIL("%s is not a Vidu S3 Pro backbone", path.c_str());
  const nlohmann::json cfg = read_config(path);
  conv_ = conv;
  act_ = WT::I8;  // the W4A8 export's activations are int8 by construction
  const TInfo& pe = st.info("patch_embed.0.weight");
  D_ = (int)pe.shape[0];
  if (pe.shape[1] != CH || D_ % HD) FAIL("%s: unexpected patch_embed", path.c_str());
  H_ = D_ / HD;
  L_ = 0;
  while (st.has(strf("vidu_blocks.%d.x_adamod.modulate_proj.weight", L_))) L_++;
  const bool has_a = st.has("vidu_blocks.0.self_attention.a_qkv.weight");
  task_ = cfg.value("task", has_a ? "avatar" : "editing") == "avatar" ? Task::Avatar : Task::Editing;
  if (task_ == Task::Avatar && !has_a) FAIL("%s: an Avatar checkpoint without the audio stream", path.c_str());
  const bool avatar = task_ == Task::Avatar;
  TD_ = (int)st.info("c_embed.y_proj.weight").shape[1];
  ts_ = avatar ? std::vector<float>{0.f, 0.75f, 0.953125f, 1.f} : std::vector<float>{0.f, 0.75f, 1.f};
  const int sink = avatar ? 4 : 1, keep = avatar ? 19 : 7, cf = avatar ? 3 : 1;
  sink_chunks_ = 1 + (sink - 1) / cf;
  window_chunks_ = (keep - sink) / cf;
  interp_ = cfg.value("rope_interpolate_factor", avatar ? 8.333333333333334 : 1.0);
  TOPK_ = cfg.value("top_k", 8);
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
  blocks_.resize(L_);
  for (int l = 0; l < L_; l++) {
    const std::string b = strf("vidu_blocks.%d.", l);
    Block& B = blocks_[l];
    B.last = !st.has(b + "self_attention.c_proj.weight");
    B.xqkv = load_w4(st, b + "self_attention.x_qkv");
    B.xproj = load_w4(st, b + "self_attention.x_proj");
    B.qn = load_vec_f32(st, b + "self_attention.q_layernorm.weight");
    B.kn = load_vec_f32(st, b + "self_attention.k_layernorm.weight");
    B.moe = st.has(b + "x_mlp.router.gate.weight");
    if (B.moe) {
      B.router.proj = load_linear(st, b + "x_mlp.router.proj", keepc, false);
      B.router.gate = st.upload_bf16(b + "x_mlp.router.gate.weight");
      B.router.bias = st.upload_f32(b + "x_mlp.router.expert_bias");
      const char* names[8] = {"linear_fc1.weight", "linear_fc1.group_scale", "linear_fc1.channel_scale", "linear_fc1.inv_smooth",
                              "linear_fc2.weight", "linear_fc2.group_scale", "linear_fc2.channel_scale", "linear_fc2.inv_smooth"};
      for (int i = 0; i < 8; i++) B.ex[i] = st.info(b + "x_mlp.experts." + names[i]);
      if (B.ex[0].dt != DT::U8) FAIL("%s: only the W4A8 Pro export is supported", path.c_str());
    } else {
      B.dense.fc1 = load_w4(st, b + "x_mlp.linear_fc1");
      B.dense.fc2 = load_w4(st, b + "x_mlp.linear_fc2");
    }
    if (avatar) {
      B.aqkv = load_w4(st, b + "self_attention.a_qkv");
      B.aproj = load_w4(st, b + "self_attention.a_proj");
      B.amlp.fc1 = load_w4(st, b + "a_mlp.linear_fc1");
      B.amlp.fc2 = load_w4(st, b + "a_mlp.linear_fc2");
      B.aqn = load_vec_f32(st, b + "self_attention.a_q_layernorm.weight");
      B.akn = load_vec_f32(st, b + "self_attention.a_k_layernorm.weight");
      B.remb = st.upload_bf16(b + "self_attention.r_embed.weight");
    }
  }
  // the expert slot layout (every MoE layer the same)
  int first = -1;
  for (int l = 0; l < L_; l++)
    if (blocks_[l].moe) {
      if (first < 0) {
        first = l;
        size_t off = 0;
        for (int i = 0; i < 8; i++) {
          ex_off_[i] = off;
          off += (blocks_[l].ex[i].nbytes + 255) / 256 * 256;
        }
        ex_bytes_ = off;
        const TInfo& w1 = blocks_[l].ex[0];
        E_ = (int)w1.shape[0];
        FX_ = (int)w1.shape[1];
        ex_kp1_ = (int)w1.shape[2] * 2;
        ex_kp2_ = (int)blocks_[l].ex[4].shape[2] * 2;
        if (ex_kp1_ != D_ || blocks_[l].ex[4].shape[1] != D_ || ex_kp2_ % 128 || ex_kp2_ - FX_ >= 128 || ex_kp2_ < FX_)
          FAIL("%s: unexpected expert shapes", path.c_str());
      }
      for (int i = 0; i < 8; i++)
        if (blocks_[l].ex[i].shape != blocks_[first].ex[i].shape) FAIL("%s: expert shapes differ across layers", path.c_str());
    }
  if (first < 0) FAIL("%s: no MoE layer", path.c_str());
  if (TOPK_ < 1 || TOPK_ > 16 || E_ > 256) FAIL("%s: %d experts top %d (at most 256, top 16)", path.c_str(), E_, TOPK_);
  precompute_mod(st);
  bytes_ = patch_.bytes() + c_embed_.bytes() + fin_.bytes() + a_embed_.bytes();
  for (auto& B : blocks_)
    bytes_ += B.xqkv.bytes() + B.xproj.bytes() + B.aqkv.bytes() + B.aproj.bytes() + B.amlp.fc1.bytes() + B.amlp.fc2.bytes() +
              B.dense.fc1.bytes() + B.dense.fc2.bytes() + B.router.proj.bytes() + B.router.gate.size() + B.xmod.size() +
              B.amod.size() + B.cmod.size();
  for (auto& s : slot_) {
    s->buf = DBuf(ex_bytes_, false);
    s->layer = -1;
    s->ready = false;
    if (!s->used) HIP_CHECK(hipEventCreateWithFlags(&s->used, hipEventDisableTiming));
  }
  bytes_ += 2 * ex_bytes_;
  path_ = path;
  loaded_ = true;
  reset();
  fetch(first);
  LOGI("Vidu S3 Pro %s loaded from %s: %d blocks (%d x %d heads), %d experts of %d (top %d), %s, %.2f GiB on GPU, %.0f ms",
       avatar ? "Avatar" : "Editing", path.c_str(), L_, D_, H_, E_, FX_, TOPK_, mode_desc().c_str(), bytes_ / 1073741824.0, t.ms());
}

std::string ViduPro::mode_desc() const {
  return strf("W4A8 (int4 g16, smoothed) / A int8 / attn bf16, experts read per pass (%.2f GiB x %d layers)",
              ex_bytes_ / 1073741824.0, L_ - 1);
}

void ViduPro::unload() {
  for (auto& s : slot_)
    if (s) {
      if (s->batch) {
        try {
          s->batch->wait();
        } catch (...) {
        }
        s->batch.reset();
      }
      s->buf.reset();
      s->layer = -1;
      s->ready = false;
    }
  sync();
  blocks_.clear();
  st_.reset();
  for (Linear* l : {&patch_, &a_embed_, &c_embed_, &fin_}) *l = Linear();
  patch_n_.reset(); a_embed_n_.reset(); fin_scale_.reset();
  qbuf_.reset(); sbuf_.reset(); t1_.reset(); t2_.reset(); t3_.reset(); t4_.reset(); t5_.reset();
  ak_.reset(); av_.reset(); wk_.reset(); rbuf_.reset();
  reset();
  loaded_ = false;
  path_.clear();
  bytes_ = 0;
}

void ViduPro::reset() {
  gh_ = gw_ = 0;
  chunk_ = 0;
  cap_.clear();
  ref_.clear();
  cache_.clear();
  ref_tokens_.reset();
  ref_grids_.clear();
  refs_pending_ = false;
}

// ---------------- timestep modulation (as ViduMini; Pro's SiLUs are bf16 tensors computed in fp32) ----------------
void ViduPro::precompute_mod(const SafeTensors& st) {
  const int n = (int)ts_.size(), D = D_;
  std::vector<bf16_t> feat((size_t)n * 256);
  const float c = (float)(-std::log(10000.0));
  for (int s = 0; s < n; s++) {
    const float ph = bf16r(bf16r(ts_[s]) * 1000.f);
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
  DBuf sin_ = upload(temb);
  DBuf out((size_t)n * 4 * D * 2);
  auto adaln = [&](const std::string& name, int rows, DBuf& dst) {
    Linear m = load_linear(st, name, keepc);
    if (m.N != 4 * D || m.K != D) FAIL("%s: unexpected AdaLN shape", name.c_str());
    small(m, sin_.as<bf16_t>(), D, rows, out.as<bf16_t>(), 4 * D);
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
  {
    Linear m = load_linear(st, "final_layer.adaln_modulation.1", keepc);
    small(m, sin_.as<bf16_t>(), D, n, out.as<bf16_t>(), D);
    std::vector<bf16_t> h = download<bf16_t>(out.get(), (size_t)n * D);
    for (auto& v : h) v = f2bf(1.f + bf2f(v));
    fin_scale_ = upload(h, false);
  }
  sync();
}

// ---------------- linears ----------------
void ViduPro::small(const Linear& lin, const bf16_t* x, int64_t ldx, int M, bf16_t* out, int64_t ldo) {
  if (M <= 0) return;
  kern::GemmOut o;
  o.out = out; o.ldo = ldo; o.mode = kern::OutMode::StoreBF16;
  linear_any(lin, x, ldx, M, o, WT::BF16);
}

void ViduPro::w4(const W4& L, const bf16_t* x, int64_t ldx, int M, bf16_t* out, int64_t ldo) {
  if (M <= 0) return;
  if (!L.w.size()) {
    kern::GemmOut o;
    o.out = out; o.ldo = ldo; o.mode = kern::OutMode::StoreBF16;
    linear_any(L.lin, x, ldx, M, o, WT::BF16);
    return;
  }
  grow(qbuf_, (size_t)M * L.Kp);
  grow(sbuf_, (size_t)M * 4);
  kv::quant_smooth(x, ldx, M, nullptr, nullptr, L.inv.as<float>(), L.K, L.Kp, qbuf_.as<int8_t>(), sbuf_.as<float>(), st_main());
  kv::gemm_w4a8(qbuf_.as<int8_t>(), sbuf_.as<float>(), M, L.w.as<uint8_t>(), L.gs.as<uint8_t>(), L.cs.as<float>(), 0, 0, 0, L.N,
                L.Kp, nullptr, 0, out, ldo, st_main());
}

// out = fc2(gelu(fc1(x))), rows of D
void ViduPro::mlp_dense(const Mlp& m, const bf16_t* x, int M, bf16_t* out) {
  const int F = m.fc1.N;
  grow(t3_, (size_t)M * F * 2);
  w4(m.fc1, x, D_, M, t3_.as<bf16_t>(), F);
  kv::gelu(t3_.as<bf16_t>(), F, M, F, t3_.as<bf16_t>(), F, st_main());
  w4(m.fc2, t3_.as<bf16_t>(), F, M, out, D_);
}

void ViduPro::x_mlp(int l, const bf16_t* x, int M, bf16_t* out) {
  if (blocks_[l].moe) moe(l, x, M, out);
  else mlp_dense(blocks_[l].dense, x, M, out);
}

int ViduPro::next_moe(int l) const {
  for (int i = 1; i <= L_; i++) {
    const int j = (l + i) % L_;
    if (blocks_[j].moe) return j;
  }
  return -1;
}

// ---------------- experts: two VRAM slots, read from the checkpoint one MoE layer ahead ----------------
void ViduPro::fetch(int l) {
  Slot& S = *slot_[l & 1];
  if (S.layer == l) return;
  if (S.batch) {  // an earlier read into this slot that nobody used
    S.batch->wait();
    S.batch.reset();
  }
  HIP_CHECK(hipEventSynchronize(S.used));  // its last reader is done (a never-recorded event is complete)
  S.batch = std::make_unique<UploadBatch>();
  {
    UploadBatch::Use u(*S.batch);
    for (int i = 0; i < 8; i++) {
      const TInfo& t = blocks_[l].ex[i];
      const size_t rb = (size_t)t.shape.back() * dt_size(t.dt);  // rows of the last dimension
      const int64_t rows = (int64_t)(t.nbytes / rb);
      RowDst d;
      d.base = S.buf.as<uint8_t>() + ex_off_[i];
      d.device = true;
      d.pitch = rb;
      Uploader::get().read_rows(st_->file(t), st_->file_offset(t), rows, rb, d);
    }
  }
  S.layer = l;
  S.ready = false;
}

const uint8_t* ViduPro::acquire(int l) {
  fetch(l);
  Slot& S = *slot_[l & 1];
  if (!S.ready) {
    Timer t;
    S.batch->wait();
    S.batch.reset();
    io_wait_s_ += t.ms() / 1000.0;
    S.ready = true;
  }
  return S.buf.as<uint8_t>();
}

void ViduPro::release(int l) { HIP_CHECK(hipEventRecord(slot_[l & 1]->used, st_main())); }

// MoE (modules/moe.py MoE.forward): router gelu(proj(x)) -> fp32 logits -> sigmoid top-k (+ bias) -> grouped W4A8
// experts fc2(gelu(fc1(x))) -> weighted combine in slot order
void ViduPro::moe(int l, const bf16_t* x, int M, bf16_t* out) {
  const Block& B = blocks_[l];
  const int E = E_, k = TOPK_, F = FX_, R = M * k;
  grow(t4_, (size_t)M * D_ * 2);
  small(B.router.proj, x, D_, M, t4_.as<bf16_t>(), D_);
  kv::gelu(t4_.as<bf16_t>(), D_, M, D_, t4_.as<bf16_t>(), D_, st_main());
  DBuf logits((size_t)M * E * 4), wts((size_t)M * k * 4), idx((size_t)M * k * 4);
  {
    kern::GemmA g{t4_.get(), D_, kern::DT::BF16, nullptr, B.router.gate.get(), D_, kern::DT::BF16, nullptr, M, E, D_};
    kern::GemmOut o;
    o.out = logits.get(); o.ldo = E; o.mode = kern::OutMode::StoreF32;
    rt::gemm(g, o, st_main());
  }
  kv::route(logits.as<float>(), B.router.bias.as<float>(), M, E, k, wts.as<float>(), idx.as<int>(), st_main());
  const std::vector<int> hidx = download<int>(idx.get(), (size_t)R);  // the GPU is past layer l - 1's experts now
  const int nx = next_moe(l);
  if (nx >= 0 && nx != l) fetch(nx);
  // dispatch: rows grouped by expert, by token then slot within one
  std::vector<int> start(E + 1, 0);
  for (int v : hidx) {
    if (v < 0 || v >= E) FAIL("Vidu Pro: router picked expert %d", v);
    start[v + 1]++;
  }
  for (int e = 0; e < E; e++) start[e + 1] += start[e];
  std::vector<int> pos(start.begin(), start.end() - 1), tok(R), ex(R), rev(R);
  for (int i = 0; i < R; i++) {
    const int e = hidx[i], r = pos[e]++;
    tok[r] = i / k;
    ex[r] = e;
    rev[i] = r;
  }
  std::vector<int4> tiles;
  for (int e = 0; e < E; e++)
    for (int r0 = start[e]; r0 < start[e + 1]; r0 += 128) tiles.push_back(make_int4(e, r0, std::min(start[e + 1], r0 + 128), 0));
  DBuf dtok = upload(tok), dex = upload(ex), drev = upload(rev), dtiles = upload(tiles);
  const uint8_t* base = acquire(l);
  const int Kp1 = ex_kp1_, Kp2 = ex_kp2_;
  grow(qbuf_, (size_t)R * std::max(Kp1, Kp2));
  grow(sbuf_, (size_t)R * 4);
  grow(t3_, (size_t)R * F * 2);
  grow(t5_, (size_t)R * D_ * 2);
  const uint8_t* w1 = base + ex_off_[0];
  const uint8_t* g1 = base + ex_off_[1];
  const float* c1 = (const float*)(base + ex_off_[2]);
  const float* i1 = (const float*)(base + ex_off_[3]);
  const uint8_t* w2 = base + ex_off_[4];
  const uint8_t* g2 = base + ex_off_[5];
  const float* c2 = (const float*)(base + ex_off_[6]);
  const float* i2 = (const float*)(base + ex_off_[7]);
  kv::quant_smooth(x, D_, R, dtok.as<int>(), dex.as<int>(), i1, D_, Kp1, qbuf_.as<int8_t>(), sbuf_.as<float>(), st_main());
  kv::gemm_w4a8(qbuf_.as<int8_t>(), sbuf_.as<float>(), R, w1, g1, c1, (int64_t)F * Kp1 / 2, (int64_t)F * Kp1 / 16, F, F, Kp1,
                dtiles.as<int4>(), (int)tiles.size(), t3_.as<bf16_t>(), F, st_main());
  kv::gelu(t3_.as<bf16_t>(), F, R, F, t3_.as<bf16_t>(), F, st_main());
  kv::quant_smooth(t3_.as<bf16_t>(), F, R, nullptr, dex.as<int>(), i2, F, Kp2, qbuf_.as<int8_t>(), sbuf_.as<float>(), st_main());
  kv::gemm_w4a8(qbuf_.as<int8_t>(), sbuf_.as<float>(), R, w2, g2, c2, (int64_t)D_ * Kp2 / 2, (int64_t)D_ * Kp2 / 16, D_, D_, Kp2,
                dtiles.as<int4>(), (int)tiles.size(), t5_.as<bf16_t>(), D_, st_main());
  release(l);
  kv::moe_combine(t5_.as<bf16_t>(), drev.as<int>(), wts.as<float>(), M, k, D_, out, D_, st_main());
}

// ---------------- building blocks ----------------
// fp32 tokens [M][K] -> bf16 -> Linear (+ bias) -> Pro RMSNorm (bf16 weight product) -> bf16 [M][D]
void ViduPro::embed(const Linear& lin, const DBuf& nw, const float* in, int M, int K, DBuf& out) {
  DBuf xb((size_t)M * K * 2), y((size_t)M * D_ * 2);
  kern::f32_to_bf16(in, xb.as<bf16_t>(), (int64_t)M * K, st_main());
  small(lin, xb.as<bf16_t>(), K, M, y.as<bf16_t>(), D_);
  grow(out, (size_t)M * D_ * 2);
  kv::norm_mod(y.as<bf16_t>(), D_, M, D_, nw.as<float>(), nullptr, 1e-6f, out.as<bf16_t>(), D_, st_main(), true);
}

// q (which 0) or k (1) of qkv rows r0 .. r0 + M in place: Pro RMSNorm, rope (table rows from rt0), segment rotation,
// + add rows; raw: the normalised, unrotated heads (compact [M][H][D])
void ViduPro::head(DBuf& qkv, int r0, int M, const DBuf& nw, const Rope* r, int rt0, bool fused, const DBuf* seg,
                   const bf16_t* add, int64_t add_ts, bf16_t* raw, int which, bool audio) {
  kv::HeadRope a;
  bf16_t* p = qkv.as<bf16_t>() + (size_t)r0 * 3 * D_ + which * HD;
  a.x = p; a.ts = 3 * D_; a.hs = 3 * HD;
  a.M = M; a.H = H_; a.D = HD;
  a.nw = nw.as<float>(); a.eps = 1e-6f; a.wbf16 = true;
  if (r) {
    a.cos = r->cos.as<float>() + (size_t)rt0 * r->half;
    a.sin = r->sin.as<float>() + (size_t)rt0 * r->half;
    a.tab_ts = r->half;
  }
  a.axes = audio ? 1 : 3;
  a.rw = audio ? HD / 4 : 0;
  a.fused = fused;
  if (seg) { a.scos = seg->as<bf16_t>(); a.ssin = seg->as<bf16_t>() + HD / 2; }
  a.add = add; a.add_ts = add_ts;
  a.y = p; a.yts = a.ts; a.yhs = a.hs;
  if (raw) { a.raw = raw; a.rts = D_; a.rhs = HD; }
  kv::head_rope(a, st_main());
}

// stored keys (compact) -> [Pro RMSNorm (nw non-empty)] -> rope rows r0.. (Avatar: unfused; Editing window: fused) -> + add
void ViduPro::keys_from_raw(const bf16_t* src, int n, const DBuf& nw, const Rope& r, int r0, bool audio, const bf16_t* add,
                            bf16_t* dst) {
  if (!n) return;
  kv::HeadRope a;
  a.x = src; a.ts = D_; a.hs = HD;
  a.M = n; a.H = H_; a.D = HD;
  if (nw.size()) { a.nw = nw.as<float>(); a.eps = 1e-6f; a.wbf16 = true; }
  a.cos = r.cos.as<float>() + (size_t)r0 * r.half; a.sin = r.sin.as<float>() + (size_t)r0 * r.half; a.tab_ts = r.half;
  a.axes = audio ? 1 : 3;
  a.rw = audio ? HD / 4 : 0;
  a.fused = task_ == Task::Editing;
  a.add = add; a.add_ts = 0;
  a.y = dst; a.yts = D_; a.yhs = HD;
  kv::head_rope(a, st_main());
}

// o [M][D] = attention of q (rows q_ts apart, heads 3 x 128 apart) over [A (na compact rows) ; B (nb rows b_ts apart)]
void ViduPro::attend(const bf16_t* q, int64_t q_ts, int M, const bf16_t* ka, const bf16_t* va, int na, const bf16_t* kb,
                     const bf16_t* vb, int64_t b_ts, int nb, bf16_t* o) {
  if (M <= 0) return;
  kern::AttnArgs at;
  at.q = q; at.q_ts = q_ts; at.q_hs = q_ts == 3 * D_ ? 3 * HD : HD;
  const int64_t b_hs = b_ts == 3 * D_ ? 3 * HD : HD;
  if (!na) {  // a single segment: B as A
    at.ka = kb; at.va = vb; at.a_ts = b_ts; at.a_hs = b_hs; at.lenA = nb;
    at.kb = kb; at.vb = vb; at.b_ts = b_ts; at.b_hs = b_hs; at.lenB = 0;
  } else {
    at.ka = ka; at.va = va; at.a_ts = D_; at.a_hs = HD; at.lenA = na;
    at.kb = nb ? kb : ka; at.vb = nb ? vb : va; at.b_ts = nb ? b_ts : D_; at.b_hs = nb ? b_hs : HD; at.lenB = nb;
  }
  at.o = o; at.o_ts = D_; at.o_hs = HD;
  at.Mq = M; at.heads = H_; at.heads_per_kv = 1; at.d = HD; at.scale = 1.f / std::sqrt((float)HD);
  rt::attention(at, st_main());
}

void ViduPro::gather(const std::vector<std::pair<const bf16_t*, int>>& ks, const std::vector<const bf16_t*>& vs, int& n) {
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

// x[r0 ..] += norm(y) * g
void ViduPro::resid(DBuf& x, int r0, int M, const bf16_t* y, const bf16_t* g) {
  kv::resid_gate(x.as<bf16_t>() + (size_t)r0 * D_, D_, y, D_, M, D_, g, 1e-6f, st_main());
}

void ViduPro::final_out(const DBuf& x, int M, int step, float* v) {
  grow(t1_, (size_t)M * D_ * 2);
  DBuf y((size_t)M * CH * 2);
  kv::norm_mod(x.as<bf16_t>(), D_, M, D_, nullptr, fin_scale_.as<bf16_t>() + (size_t)step * D_, 1e-6f, t1_.as<bf16_t>(), D_,
               st_main());
  small(fin_, t1_.as<bf16_t>(), D_, M, y.as<bf16_t>(), CH);
  kern::bf16_to_f32(y.as<bf16_t>(), v, (int64_t)M * CH, st_main());
}

void ViduPro::push(Chunk&& c) {
  cache_.push_back(std::move(c));
  if ((int)cache_.size() > sink_chunks_ + window_chunks_) cache_.erase(cache_.begin() + sink_chunks_);
  chunk_++;
}

void ViduPro::room(int M) {
  int keys = M + 512;
  for (auto& c : cache_) keys += (c.v.empty() ? 0 : c.v[0].n) + (c.a.empty() ? 0 : c.a[0].n);
  if (!cap_.empty()) keys += cap_[0].n;
  if (!ref_.empty()) keys += ref_[0].n;
  int Rr = 0;
  for (auto& g : ref_grids_) Rr += g.first * g.second;
  const size_t rows = (size_t)M + (refs_pending_ ? Rr : 0);
  const int fd = blocks_[0].moe ? 0 : blocks_[0].dense.fc1.N;
  const size_t row = (size_t)D_ * 2 * 12 + (size_t)fd * 2 +
                     (size_t)TOPK_ * (std::max(ex_kp1_, ex_kp2_) + (size_t)FX_ * 2 + (size_t)D_ * 2 + 16);
  const size_t need = (size_t)M * D_ * 4 * L_ + (size_t)((rows * row + (size_t)keys * D_ * 4) * 1.25) + (512ull << 20);
  std::vector<std::vector<KV>*> order;
  for (auto& c : cache_) order.push_back(&c.v);
  vidu::make_room(kvout_, order, need);
}

static void copy_k(const DBuf& qkv, int r0, int M, int D, int H, int which, DBuf& dst) {
  dst = DBuf((size_t)M * D * 2, false);
  kv::copy_heads(qkv.as<bf16_t>() + (size_t)r0 * 3 * D + which * 128, 3 * D, 3 * 128, M, H, 128, dst.as<bf16_t>(), D, 128,
                 st_main());
}

// ---------------- caption (both tasks): K / V per layer; c_mlp / c_proj except in the last block ----------------
void ViduPro::caption_pass(const float* caption, int Lc, bool) {
  const SafeTensors& st = *st_;
  cap_.clear();
  cap_.resize(L_);
  DBuf xb((size_t)Lc * TD_ * 2), c((size_t)Lc * D_ * 2), qkv((size_t)Lc * 3 * D_ * 2), o((size_t)Lc * D_ * 2),
      y((size_t)Lc * D_ * 2);
  kern::f32_to_bf16(caption, xb.as<bf16_t>(), (int64_t)Lc * TD_, st_main());
  small(c_embed_, xb.as<bf16_t>(), TD_, Lc, c.as<bf16_t>(), D_);
  grow(t1_, (size_t)Lc * D_ * 2);
  for (int l = 0; l < L_; l++) {
    const Block& B = blocks_[l];
    CStream cs;
    load_c(st, l, cs);
    kv::norm_mod(c.as<bf16_t>(), D_, Lc, D_, nullptr, modv(B.cmod, 0, 0, D_), 1e-6f, t1_.as<bf16_t>(), D_, st_main());
    w4(cs.qkv, t1_.as<bf16_t>(), D_, Lc, qkv.as<bf16_t>(), 3 * D_);
    head(qkv, 0, Lc, cs.qn, nullptr, 0, false, nullptr, nullptr, 0, nullptr, 0, false);
    head(qkv, 0, Lc, cs.kn, nullptr, 0, false, nullptr, nullptr, 0, nullptr, 1, false);
    cap_[l].n = Lc;
    copy_k(qkv, 0, Lc, D_, H_, 1, cap_[l].k);
    copy_k(qkv, 0, Lc, D_, H_, 2, cap_[l].v);
    if (!B.last) {
      const bf16_t* k = qkv.as<bf16_t>() + HD;
      attend(qkv.as<bf16_t>(), 3 * D_, Lc, nullptr, nullptr, 0, k, k + HD, 3 * D_, Lc, o.as<bf16_t>());
      w4(cs.proj, o.as<bf16_t>(), D_, Lc, y.as<bf16_t>(), D_);
      resid(c, 0, Lc, y.as<bf16_t>(), modv(B.cmod, 0, 1, D_));
      kv::norm_mod(c.as<bf16_t>(), D_, Lc, D_, nullptr, modv(B.cmod, 0, 2, D_), 1e-6f, t1_.as<bf16_t>(), D_, st_main());
      mlp_dense(cs.mlp, t1_.as<bf16_t>(), Lc, y.as<bf16_t>());
      resid(c, 0, Lc, y.as<bf16_t>(), modv(B.cmod, 0, 3, D_));
    }
    sync();  // the block's caption weights are freed with cs
  }
}

// ---------------- Editing ----------------
void ViduPro::edit_prefill(const float* caption, int Lc, const std::vector<const float*>& refs,
                           const std::vector<std::pair<int, int>>& ref_grids, int gh, int gw) {
  if (!loaded_ || task_ != Task::Editing) FAIL("Vidu Pro Editing not loaded");
  if (refs.empty() || refs.size() > 2 || refs.size() != ref_grids.size()) FAIL("Vidu Pro Editing takes one or two references");
  reset();
  gh_ = gh; gw_ = gw;
  caption_pass(caption, Lc, true);
  // references (prefill_editing): rope "pow" from T = 0 per reference (fused), then the segment-2 rotation; queries
  // attend to [references ; caption]; their stream runs the video MLP (MoE) except in the last block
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
  const Rope rr = vidu::video_rope(RopeMode::Pow, grids, 0, true, HD);
  const DBuf seg2 = vidu::seg_rope(RopeMode::Pow, 2, HD);
  ref_.clear();
  ref_.resize(L_);
  DBuf qkv((size_t)R * 3 * D_ * 2), o((size_t)R * D_ * 2), y((size_t)R * D_ * 2);
  grow(t1_, (size_t)R * D_ * 2);
  for (int l = 0; l < L_; l++) {
    const Block& B = blocks_[l];
    kv::norm_mod(x.as<bf16_t>(), D_, R, D_, nullptr, modv(B.xmod, 0, 0, D_), 1e-6f, t1_.as<bf16_t>(), D_, st_main());
    w4(B.xqkv, t1_.as<bf16_t>(), D_, R, qkv.as<bf16_t>(), 3 * D_);
    head(qkv, 0, R, B.qn, &rr, 0, true, &seg2, nullptr, 0, nullptr, 0, false);
    head(qkv, 0, R, B.kn, &rr, 0, true, &seg2, nullptr, 0, nullptr, 1, false);
    ref_[l].n = R;
    copy_k(qkv, 0, R, D_, H_, 1, ref_[l].k);
    copy_k(qkv, 0, R, D_, H_, 2, ref_[l].v);
    if (B.last) continue;
    attend(qkv.as<bf16_t>(), 3 * D_, R, ref_[l].k.as<bf16_t>(), ref_[l].v.as<bf16_t>(), R, cap_[l].k.as<bf16_t>(),
           cap_[l].v.as<bf16_t>(), D_, cap_[l].n, o.as<bf16_t>());
    w4(B.xproj, o.as<bf16_t>(), D_, R, y.as<bf16_t>(), D_);
    resid(x, 0, R, y.as<bf16_t>(), modv(B.xmod, 0, 1, D_));
    kv::norm_mod(x.as<bf16_t>(), D_, R, D_, nullptr, modv(B.xmod, 0, 2, D_), 1e-6f, t1_.as<bf16_t>(), D_, st_main());
    x_mlp(l, t1_.as<bf16_t>(), R, y.as<bf16_t>());
    resid(x, 0, R, y.as<bf16_t>(), modv(B.xmod, 0, 3, D_));
  }
  sync();
}

void ViduPro::edit_chunk(const float* source, const float* noise, float* out) {
  if (!loaded_ || task_ != Task::Editing || ref_.empty()) FAIL("Vidu Pro Editing: no prefill");
  const int T = gh_ * gw_, nc = (int)cache_.size(), sink = std::min(sink_chunks_, nc);
  const bool cache_sink = chunk_ < sink_chunks_;
  const Rope pv = vidu::video_rope(RopeMode::Pow, {{1, gh_, gw_}}, nc, false, HD);
  const Rope pw = vidu::video_rope(RopeMode::Pow, {{std::max(0, nc - sink_chunks_), gh_, gw_}}, sink_chunks_, false, HD);
  const DBuf seg1 = vidu::seg_rope(RopeMode::Pow, 1, HD);
  const DBuf none;
  room(2 * T);
  DBuf video((size_t)T * CH * 4), vin((size_t)T * CH * 4), vel((size_t)T * CH * 4);
  HIP_CHECK(hipMemcpyAsync(video.get(), noise, (size_t)T * CH * 4, hipMemcpyDeviceToDevice, st_main()));
  std::vector<KV> src(L_);
  Chunk cur;
  cur.frames = 1;
  cur.v.resize(L_);
  DBuf xs, qx((size_t)T * 3 * D_ * 2), qs((size_t)T * 3 * D_ * 2), o((size_t)T * D_ * 2), y((size_t)2 * T * D_ * 2),
      rows((size_t)2 * T * D_ * 2);
  const int ns = (int)ts_.size();
  for (int step = ns - 1; step >= 1; step--) {
    const bool first = step == ns - 1, write = step == 1;
    const float s = ts_[step - 1], t = ts_[step];
    HIP_CHECK(hipMemcpyAsync(vin.get(), video.get(), (size_t)T * CH * 4, hipMemcpyDeviceToDevice, st_main()));
    kv::round_bf16(vin.as<float>(), (int64_t)T * CH, st_main());
    DBuf x;
    embed(patch_, patch_n_, vin.as<float>(), T, CH, x);
    if (first) embed(patch_, patch_n_, source, T, CH, xs);
    grow(t1_, (size_t)T * D_ * 2);
    for (int l = 0; l < L_; l++) {
      const Block& B = blocks_[l];
      const bool with_src = first;
      kv::norm_mod(x.as<bf16_t>(), D_, T, D_, nullptr, modv(B.xmod, step, 0, D_), 1e-6f, t1_.as<bf16_t>(), D_, st_main());
      w4(B.xqkv, t1_.as<bf16_t>(), D_, T, qx.as<bf16_t>(), 3 * D_);
      head(qx, 0, T, B.qn, &pv, 0, true, nullptr, nullptr, 0, nullptr, 0, false);
      bf16_t* raw = nullptr;
      if (write) {
        cur.v[l].n = T;
        cur.v[l].k = DBuf((size_t)T * D_ * 2, false);
        if (!cache_sink) raw = cur.v[l].k.as<bf16_t>();
      }
      head(qx, 0, T, B.kn, &pv, 0, true, nullptr, nullptr, 0, raw, 1, false);
      if (write) {
        if (cache_sink) kv::copy_heads(qx.as<bf16_t>() + HD, 3 * D_, 3 * HD, T, H_, HD, cur.v[l].k.as<bf16_t>(), D_, HD, st_main());
        copy_k(qx, 0, T, D_, H_, 2, cur.v[l].v);
      }
      if (with_src) {
        kv::norm_mod(xs.as<bf16_t>(), D_, T, D_, nullptr, modv(B.xmod, 0, 0, D_), 1e-6f, t1_.as<bf16_t>(), D_, st_main());
        w4(B.xqkv, t1_.as<bf16_t>(), D_, T, qs.as<bf16_t>(), 3 * D_);
        head(qs, 0, T, B.qn, &pv, 0, true, &seg1, nullptr, 0, nullptr, 0, false);
        head(qs, 0, T, B.kn, &pv, 0, true, &seg1, nullptr, 0, nullptr, 1, false);
        src[l].n = T;
        copy_k(qs, 0, T, D_, H_, 1, src[l].k);
        copy_k(qs, 0, T, D_, H_, 2, src[l].v);
      }
      // keys: [sinks (as stored) ; window (re-rotated in place) ; source ; references ; caption] + the current target
      std::vector<std::pair<const bf16_t*, int>> ks;
      std::vector<const bf16_t*> vs;
      int r0 = 0, wn = 0;
      datapath::Offload::Read rd(kvout_);  // K / V of chunks that left VRAM, for the gather's copies
      for (int c = 0; c < nc; c++) {
        ks.push_back({cache_[c].v[l].kp(rd), cache_[c].v[l].n});
        vs.push_back(cache_[c].v[l].vp(rd));
        (c < sink ? r0 : wn) += cache_[c].v[l].n;
      }
      ks.push_back({src[l].k.as<bf16_t>(), T}); vs.push_back(src[l].v.as<bf16_t>());
      ks.push_back({ref_[l].k.as<bf16_t>(), ref_[l].n}); vs.push_back(ref_[l].v.as<bf16_t>());
      ks.push_back({cap_[l].k.as<bf16_t>(), cap_[l].n}); vs.push_back(cap_[l].v.as<bf16_t>());
      int na = 0;
      gather(ks, vs, na);
      rd.end();
      keys_from_raw(ak_.as<bf16_t>() + (size_t)r0 * D_, wn, none, pw, 0, false, nullptr, ak_.as<bf16_t>() + (size_t)r0 * D_);
      attend(qx.as<bf16_t>(), 3 * D_, T, ak_.as<bf16_t>(), av_.as<bf16_t>(), na, qx.as<bf16_t>() + HD, qx.as<bf16_t>() + 2 * HD, 3 * D_,
             T, o.as<bf16_t>());
      w4(B.xproj, o.as<bf16_t>(), D_, T, y.as<bf16_t>(), D_);
      resid(x, 0, T, y.as<bf16_t>(), modv(B.xmod, step, 1, D_));
      const bool src_mlp = with_src && !B.last;
      if (src_mlp) {
        attend(qs.as<bf16_t>(), 3 * D_, T, nullptr, nullptr, 0, qs.as<bf16_t>() + HD, qs.as<bf16_t>() + 2 * HD, 3 * D_, T,
               o.as<bf16_t>());
        w4(B.xproj, o.as<bf16_t>(), D_, T, y.as<bf16_t>(), D_);
        resid(xs, 0, T, y.as<bf16_t>(), modv(B.xmod, 0, 1, D_));
      }
      // MLP: the target (and, first evaluation, the source rows after it in one MoE call)
      const int M2 = src_mlp ? 2 * T : T;
      kv::norm_mod(x.as<bf16_t>(), D_, T, D_, nullptr, modv(B.xmod, step, 2, D_), 1e-6f, rows.as<bf16_t>(), D_, st_main());
      if (src_mlp)
        kv::norm_mod(xs.as<bf16_t>(), D_, T, D_, nullptr, modv(B.xmod, 0, 2, D_), 1e-6f, rows.as<bf16_t>() + (size_t)T * D_, D_,
                     st_main());
      x_mlp(l, rows.as<bf16_t>(), M2, y.as<bf16_t>());
      resid(x, 0, T, y.as<bf16_t>(), modv(B.xmod, step, 3, D_));
      if (src_mlp) resid(xs, 0, T, y.as<bf16_t>() + (size_t)T * D_, modv(B.xmod, 0, 3, D_));
    }
    final_out(x, T, step, vel.as<float>());
    kv::euler(video.as<float>(), vel.as<float>(), (int64_t)T * CH, s - t, false, st_main());
  }
  HIP_CHECK(hipMemcpyAsync(out, video.get(), (size_t)T * CH * 4, hipMemcpyDeviceToDevice, st_main()));
  push(std::move(cur));
  sync();
}

// ---------------- Avatar ----------------
void ViduPro::avatar_prompt(const float* caption, int Lc) {
  if (!loaded_ || task_ != Task::Avatar) FAIL("Vidu Pro Avatar not loaded");
  caption_pass(caption, Lc, false);
}

void ViduPro::avatar_refs(const std::vector<const float*>& refs, const std::vector<std::pair<int, int>>& grids) {
  if (!loaded_ || task_ != Task::Avatar) FAIL("Vidu Pro Avatar not loaded");
  if (refs.size() > 3 || refs.size() != grids.size()) FAIL("Vidu Pro Avatar takes at most three references");
  ref_.clear();
  ref_grids_ = grids;
  refs_pending_ = !refs.empty();
  if (refs.empty()) { ref_tokens_.reset(); return; }
  int R = 0;
  for (auto& g : grids) R += g.first * g.second;
  ref_tokens_ = DBuf((size_t)R * CH * 4, false);
  size_t off = 0;
  for (size_t i = 0; i < refs.size(); i++) {
    const size_t n = (size_t)grids[i].first * grids[i].second * CH;
    HIP_CHECK(hipMemcpyAsync(ref_tokens_.as<float>() + off, refs[i], n * 4, hipMemcpyDeviceToDevice, st_main()));
    off += n;
  }
}

// a chunk's audio rows through every block (they attend to [audio history ; caption] only): per layer the rotated
// K / V for the video (akv), the rotated audio history K / V (hist), and raw K / V for the cache (cur.a)
void ViduPro::audio_pass(const float* audio, int A, std::vector<KV>& akv, std::vector<KV>& hist, Chunk& cur) {
  int ha = 0;
  for (auto& c : cache_) ha += c.a[0].n;
  const Rope ar = vidu::temporal_rope(RopeMode::Exp, ha, A, HD / 4, interp_);
  const Rope hr = vidu::temporal_rope(RopeMode::Exp, 0, ha, HD / 4, interp_);
  DBuf a, qkv((size_t)A * 3 * D_ * 2), o((size_t)A * D_ * 2), y((size_t)A * D_ * 2);
  embed(a_embed_, a_embed_n_, audio, A, AD_, a);
  akv.clear(); akv.resize(L_);
  hist.clear(); hist.resize(L_);
  cur.a.clear(); cur.a.resize(L_);
  grow(t1_, (size_t)A * D_ * 2);
  for (int l = 0; l < L_; l++) {
    const Block& B = blocks_[l];
    kv::norm_mod(a.as<bf16_t>(), D_, A, D_, nullptr, modv(B.amod, 0, 0, D_), 1e-6f, t1_.as<bf16_t>(), D_, st_main());
    w4(B.aqkv, t1_.as<bf16_t>(), D_, A, qkv.as<bf16_t>(), 3 * D_);
    cur.a[l].n = A;
    copy_k(qkv, 0, A, D_, H_, 1, cur.a[l].k);  // raw (before the norm)
    copy_k(qkv, 0, A, D_, H_, 2, cur.a[l].v);
    head(qkv, 0, A, B.aqn, &ar, 0, false, nullptr, nullptr, 0, nullptr, 0, true);
    head(qkv, 0, A, B.akn, &ar, 0, false, nullptr, nullptr, 0, nullptr, 1, true);
    akv[l].n = A;
    copy_k(qkv, 0, A, D_, H_, 1, akv[l].k);
    akv[l].v = DBuf((size_t)A * D_ * 2, false);
    HIP_CHECK(hipMemcpyAsync(akv[l].v.get(), cur.a[l].v.get(), (size_t)A * D_ * 2, hipMemcpyDeviceToDevice, st_main()));
    hist[l].n = ha;
    if (ha) {
      hist[l].k = DBuf((size_t)ha * D_ * 2, false);
      hist[l].v = DBuf((size_t)ha * D_ * 2, false);
      int r = 0;
      for (auto& c : cache_) {
        keys_from_raw(c.a[l].k.as<bf16_t>(), c.a[l].n, B.akn, hr, r, true, nullptr, hist[l].k.as<bf16_t>() + (size_t)r * D_);
        HIP_CHECK(hipMemcpyAsync(hist[l].v.as<bf16_t>() + (size_t)r * D_, c.a[l].v.get(), (size_t)c.a[l].n * D_ * 2,
                                 hipMemcpyDeviceToDevice, st_main()));
        r += c.a[l].n;
      }
    }
    std::vector<std::pair<const bf16_t*, int>> ks;
    std::vector<const bf16_t*> vs;
    if (ha) { ks.push_back({hist[l].k.as<bf16_t>(), ha}); vs.push_back(hist[l].v.as<bf16_t>()); }
    ks.push_back({cap_[l].k.as<bf16_t>(), cap_[l].n}); vs.push_back(cap_[l].v.as<bf16_t>());
    int na = 0;
    gather(ks, vs, na);
    attend(qkv.as<bf16_t>(), 3 * D_, A, ak_.as<bf16_t>(), av_.as<bf16_t>(), na, qkv.as<bf16_t>() + HD, qkv.as<bf16_t>() + 2 * HD,
           3 * D_, A, o.as<bf16_t>());
    w4(B.aproj, o.as<bf16_t>(), D_, A, y.as<bf16_t>(), D_);
    resid(a, 0, A, y.as<bf16_t>(), modv(B.amod, 0, 1, D_));
    kv::norm_mod(a.as<bf16_t>(), D_, A, D_, nullptr, modv(B.amod, 0, 2, D_), 1e-6f, t1_.as<bf16_t>(), D_, st_main());
    mlp_dense(B.amlp, t1_.as<bf16_t>(), A, y.as<bf16_t>());
    resid(a, 0, A, y.as<bf16_t>(), modv(B.amod, 0, 3, D_));
  }
}

// one evaluation of F frames (bf16 values as fp32) at `step`; pending references join this pass
void ViduPro::avatar_eval(const float* video, int F, int step, const std::vector<KV>& akv, const std::vector<KV>& hist,
                          Chunk* cur, float* vel) {
  const int T = gh_ * gw_, M = F * T;
  int pf = 0;
  for (auto& c : cache_) pf += c.frames;
  const Rope pv = vidu::video_rope(RopeMode::Exp, {{F, gh_, gw_}}, pf, false, HD);
  const Rope ph = vidu::video_rope(RopeMode::Exp, {{pf, gh_, gw_}}, 0, false, HD);
  const bool refs = refs_pending_;
  int R = 0;
  std::vector<int> r0s;
  std::vector<std::array<int, 3>> g3;
  for (auto& g : ref_grids_) { r0s.push_back(R); g3.push_back({1, g.first, g.second}); R += g.first * g.second; }
  Rope rr;
  DBuf xr, qr, ro;
  if (refs) {
    rr = vidu::video_rope(RopeMode::Exp, g3, 0, true, HD);
    embed(patch_, patch_n_, ref_tokens_.as<float>(), R, CH, xr);
    qr = DBuf((size_t)R * 3 * D_ * 2);
    ro = DBuf((size_t)R * D_ * 2);
    ref_.clear();
    ref_.resize(L_);
  }
  DBuf x, qkv((size_t)M * 3 * D_ * 2), o((size_t)M * D_ * 2);
  embed(patch_, patch_n_, video, M, CH, x);
  const int MR = M + (refs ? R : 0);
  DBuf y((size_t)MR * D_ * 2), rows((size_t)MR * D_ * 2);
  if (cur) { cur->frames = F; cur->v.clear(); cur->v.resize(L_); }
  grow(t1_, (size_t)std::max(M, R) * D_ * 2);
  for (int l = 0; l < L_; l++) {
    const Block& B = blocks_[l];
    const bf16_t* ident = B.remb.as<bf16_t>();
    kv::norm_mod(x.as<bf16_t>(), D_, M, D_, nullptr, modv(B.xmod, step, 0, D_), 1e-6f, t1_.as<bf16_t>(), D_, st_main());
    w4(B.xqkv, t1_.as<bf16_t>(), D_, M, qkv.as<bf16_t>(), 3 * D_);
    if (cur) {
      (*cur).v[l].n = M;
      copy_k(qkv, 0, M, D_, H_, 1, (*cur).v[l].k);  // raw (before the norm)
      copy_k(qkv, 0, M, D_, H_, 2, (*cur).v[l].v);
    }
    head(qkv, 0, M, B.qn, &pv, 0, false, nullptr, ident, 0, nullptr, 0, false);
    head(qkv, 0, M, B.kn, &pv, 0, false, nullptr, ident, 0, nullptr, 1, false);
    if (refs) {  // references: K / V for every block; their stream runs on except in the last block
      kv::norm_mod(xr.as<bf16_t>(), D_, R, D_, nullptr, modv(B.xmod, 0, 0, D_), 1e-6f, t1_.as<bf16_t>(), D_, st_main());
      w4(B.xqkv, t1_.as<bf16_t>(), D_, R, qr.as<bf16_t>(), 3 * D_);
      for (size_t i = 0; i < r0s.size(); i++) {
        const int n = ref_grids_[i].first * ref_grids_[i].second;
        head(qr, r0s[i], n, B.kn, &rr, r0s[i], false, nullptr, ident + (i + 1) * HD, 0, nullptr, 1, false);
        if (!B.last) head(qr, r0s[i], n, B.qn, &rr, r0s[i], false, nullptr, ident + (i + 1) * HD, 0, nullptr, 0, false);
      }
      ref_[l].n = R;
      copy_k(qr, 0, R, D_, H_, 1, ref_[l].k);
      copy_k(qr, 0, R, D_, H_, 2, ref_[l].v);
      if (!B.last) {
        attend(qr.as<bf16_t>(), 3 * D_, R, nullptr, nullptr, 0, qr.as<bf16_t>() + HD, qr.as<bf16_t>() + 2 * HD, 3 * D_, R,
               ro.as<bf16_t>());
        w4(B.xproj, ro.as<bf16_t>(), D_, R, y.as<bf16_t>(), D_);
        resid(xr, 0, R, y.as<bf16_t>(), modv(B.xmod, 0, 1, D_));
      }
    }
    // keys: [video history (normalised, rotated from 0, + identity) ; audio history ; references ; audio ; caption]
    // + the current frames
    std::vector<std::pair<const bf16_t*, int>> ks;
    std::vector<const bf16_t*> vs;
    int hn = 0;
    datapath::Offload::Read rd(kvout_);  // K / V of chunks that left VRAM, for the gather's copies
    for (auto& c : cache_) {  // raw: normalised, rotated from 0 and + identity in place below
      ks.push_back({c.v[l].kp(rd), c.v[l].n});
      vs.push_back(c.v[l].vp(rd));
      hn += c.v[l].n;
    }
    if (hist[l].n) { ks.push_back({hist[l].k.as<bf16_t>(), hist[l].n}); vs.push_back(hist[l].v.as<bf16_t>()); }
    if (!ref_.empty() && ref_[l].n) { ks.push_back({ref_[l].k.as<bf16_t>(), ref_[l].n}); vs.push_back(ref_[l].v.as<bf16_t>()); }
    ks.push_back({akv[l].k.as<bf16_t>(), akv[l].n}); vs.push_back(akv[l].v.as<bf16_t>());
    ks.push_back({cap_[l].k.as<bf16_t>(), cap_[l].n}); vs.push_back(cap_[l].v.as<bf16_t>());
    int na = 0;
    gather(ks, vs, na);
    rd.end();
    keys_from_raw(ak_.as<bf16_t>(), hn, B.kn, ph, 0, false, ident, ak_.as<bf16_t>());
    attend(qkv.as<bf16_t>(), 3 * D_, M, ak_.as<bf16_t>(), av_.as<bf16_t>(), na, qkv.as<bf16_t>() + HD, qkv.as<bf16_t>() + 2 * HD,
           3 * D_, M, o.as<bf16_t>());
    w4(B.xproj, o.as<bf16_t>(), D_, M, y.as<bf16_t>(), D_);
    resid(x, 0, M, y.as<bf16_t>(), modv(B.xmod, step, 1, D_));
    // MLP: the video rows, then (references pending, not the last block) the reference rows, in one call
    const bool rm = refs && !B.last;
    kv::norm_mod(x.as<bf16_t>(), D_, M, D_, nullptr, modv(B.xmod, step, 2, D_), 1e-6f, rows.as<bf16_t>(), D_, st_main());
    if (rm)
      kv::norm_mod(xr.as<bf16_t>(), D_, R, D_, nullptr, modv(B.xmod, 0, 2, D_), 1e-6f, rows.as<bf16_t>() + (size_t)M * D_, D_,
                   st_main());
    x_mlp(l, rows.as<bf16_t>(), rm ? M + R : M, y.as<bf16_t>());
    resid(x, 0, M, y.as<bf16_t>(), modv(B.xmod, step, 3, D_));
    if (rm) resid(xr, 0, R, y.as<bf16_t>() + (size_t)M * D_, modv(B.xmod, 0, 3, D_));
  }
  if (refs) refs_pending_ = false;
  if (vel) final_out(x, M, step, vel);
}

void ViduPro::avatar_prefill(const float* head_tokens, int gh, int gw, const float* audio) {
  if (!loaded_ || task_ != Task::Avatar) FAIL("Vidu Pro Avatar not loaded");
  if (cap_.empty()) FAIL("Vidu Pro Avatar: no prompt");
  cache_.clear();
  chunk_ = 0;
  gh_ = gh; gw_ = gw;
  if (!ref_grids_.empty() && !ref_tokens_.size()) FAIL("Vidu Pro Avatar: references lost");
  if (!ref_grids_.empty()) refs_pending_ = true;  // a new video recomputes them with its own pass
  std::vector<KV> akv, hist;
  Chunk cur;
  audio_pass(audio, 8, akv, hist, cur);
  const int T = gh * gw;
  DBuf hb((size_t)T * CH * 4);
  HIP_CHECK(hipMemcpyAsync(hb.get(), head_tokens, (size_t)T * CH * 4, hipMemcpyDeviceToDevice, st_main()));
  kv::round_bf16(hb.as<float>(), (int64_t)T * CH, st_main());
  avatar_eval(hb.as<float>(), 1, 0, akv, hist, &cur, nullptr);
  push(std::move(cur));
  sync();
}

void ViduPro::avatar_chunk(const float* audio, const float* noise, float* out) {
  if (!loaded_ || task_ != Task::Avatar || cache_.empty()) FAIL("Vidu Pro Avatar: no prefill");
  const int T = gh_ * gw_, F = 3, M = F * T;
  room(M);
  std::vector<KV> akv, hist;
  Chunk cur;
  audio_pass(audio, 25, akv, hist, cur);
  DBuf video((size_t)M * CH * 4), vin((size_t)M * CH * 4), vel((size_t)M * CH * 4);
  HIP_CHECK(hipMemcpyAsync(video.get(), noise, (size_t)M * CH * 4, hipMemcpyDeviceToDevice, st_main()));
  const bool clean_sink = chunk_ <= 1;  // chunk_index <= (sink frames - 1) / 3
  const int ns = (int)ts_.size();
  for (int step = ns - 1; step >= 1; step--) {
    const float s = ts_[step - 1], t = ts_[step];
    HIP_CHECK(hipMemcpyAsync(vin.get(), video.get(), (size_t)M * CH * 4, hipMemcpyDeviceToDevice, st_main()));
    kv::round_bf16(vin.as<float>(), (int64_t)M * CH, st_main());
    avatar_eval(vin.as<float>(), F, step, akv, hist, !clean_sink && step == 1 ? &cur : nullptr, vel.as<float>());
    kv::euler(video.as<float>(), vel.as<float>(), (int64_t)M * CH, s - t, false, st_main());
  }
  if (clean_sink) {
    HIP_CHECK(hipMemcpyAsync(vin.get(), video.get(), (size_t)M * CH * 4, hipMemcpyDeviceToDevice, st_main()));
    kv::round_bf16(vin.as<float>(), (int64_t)M * CH, st_main());
    avatar_eval(vin.as<float>(), F, 0, akv, hist, &cur, nullptr);
  }
  HIP_CHECK(hipMemcpyAsync(out, video.get(), (size_t)M * CH * 4, hipMemcpyDeviceToDevice, st_main()));
  push(std::move(cur));
  sync();
}

}  // namespace korat
