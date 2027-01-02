#include "models/h3_dit.h"
#include "runtime/datapath/codec/pak/pak.h"
#include "models/h3_control.h"
#include "models/h3_names.h"
#include "models/host_rows.h"
#include "models/stored_forms.h"
#include "runtime/ops.h"
#include <algorithm>
#include <atomic>
#include <cmath>
#include <condition_variable>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <mutex>
#include <set>
#include <thread>
#include <nlohmann/json.hpp>

namespace korat {

namespace {
constexpr float EPS = 1e-5f;

// linear() of all rows, with a LoRA's tail (which linear() leaves out)
void with_tail(const Linear& lin, const QAct& qa, int M, const kern::GemmOut& o) {
  if (!lin.has_lora()) return linear(lin, qa, o);
  DBuf ls;
  linear_rows(lin, qa, 0, M, o, lora_extra(lin, qa.xbp, qa.ldb, M, ls));
}

void small_fwd(const Linear& lin, const bf16_t* x, int64_t ldx, int M, const kern::GemmOut& o) {
  QAct qa;
  quant_act(qa, x, ldx, M, lin.K, kern::Pro::BF16, nullptr, 0.f, lin, WT::BF16, lin.has_lora());
  with_tail(lin, qa, M, o);
}

// head-dim order of q / k rows: new dim n holds old dim perm(n) (see h3_dit.h)
int head_perm(int n) {
  if (n < 48) return n;
  if (n < 64) return 96 + (n - 48);
  if (n < 112) return 48 + (n - 64);
  return n;
}


const std::vector<double> kDefaultPdd = {1.0, 0.9675236940383911, 0.8875485062599182, 0.75, 0.5327739119529724,
                                         0.23200887441635132, 0.0};

// per-op GPU time of the blocks (KORAT_PROFILE=1; serialises every op, so totals run slower than unprofiled)
struct Prof {
  bool on = getenv("KORAT_PROFILE") != nullptr;
  std::map<std::string, double> ms;
  hipEvent_t a = nullptr, b = nullptr;
  const char* cur = "";
  void begin(const char* name) {
    if (!on) return;
    if (!a) { (void)hipEventCreate(&a); (void)hipEventCreate(&b); }
    (void)hipEventRecord(a, st_main());
    cur = name;
  }
  void end() {
    if (!on) return;
    (void)hipEventRecord(b, st_main());
    (void)hipEventSynchronize(b);
    float t = 0;
    (void)hipEventElapsedTime(&t, a, b);
    ms[cur] += t;
  }
  void report(const char* what) {
    if (!on) return;
    double tot = 0;
    for (auto& kv : ms) tot += kv.second;
    std::string s;
    for (auto& kv : ms) s += strf(" %s=%.1f", kv.first.c_str(), kv.second);
    LOGI("profile %s: total %.1f ms:%s", what, tot, s.c_str());
    ms.clear();
  }
};
Prof g_prof;
}  // namespace

DBuf H3DiT::head_norm(const std::vector<float>& w) {
  std::vector<float> p(HD);
  for (int n = 0; n < HD; n++) p[n] = w[head_perm(n)];
  return upload(p, false);
}

std::vector<double> h3_axis(int dim, int patch, double sqrt_area) {
  const double ratio = dim / sqrt_area, left = (1.0 - ratio) / 2.0;
  const int n = dim / patch;
  const double step = ((left + ratio) - left) / n;  // numpy linspace(endpoint=False): arange(n) * step + start
  std::vector<double> v(n);
  for (int i = 0; i < n; i++) v[i] = ((double)i * step + left) * 32.0;
  return v;
}

std::vector<double> h3_frame_grid(int lat_h, int lat_w) {
  const double sa = std::sqrt((double)lat_h * lat_w);
  auto hy = h3_axis(lat_h, 2, sa), wx = h3_axis(lat_w, 2, sa);
  std::vector<double> g;
  g.reserve(hy.size() * wx.size() * 2);
  for (double y : hy)
    for (double x : wx) { g.push_back(y); g.push_back(x); }
  return g;
}

std::vector<float> H3DiT::rope_table(const std::vector<double>& pos3) const {
  const size_t M = pos3.size() / 3;
  std::vector<float> cs(M * 64 * 2);
  for (size_t m = 0; m < M; m++) {
    for (int p = 0; p < 64; p++) {
      float c = 1.f, s = 0.f;
      if (p < 48) {  // fp32 angle as the official rope (position.float() * inv_freq)
        const float a = (float)pos3[m * 3 + p / 16] * inv_freq_[p % 16];
        c = (float)std::cos((double)a);
        s = (float)std::sin((double)a);
      }
      cs[(m * 64 + p) * 2] = c;
      cs[(m * 64 + p) * 2 + 1] = s;
    }
  }
  return cs;
}

std::vector<int> H3DiT::qkv_perm(bool interleaved) const {
  std::vector<int> idx(3 * INNER);
  for (int r = 0; r < 3 * INNER; r++) {
    const int part = r / INNER, h = (r % INNER) / HD, d = r % HD;
    const int dold = part < 2 ? head_perm(d) : d;
    idx[r] = interleaved ? h * 3 * HD + part * HD + dold : part * INNER + h * HD + dold;
  }
  return idx;
}

std::vector<LinearSpec> H3DiT::block_specs(const std::string& b, bool interleaved) const {
  RowPlace qkv, swiglu, pad;
  const std::vector<std::string> q = h3_parts(*st_, b + "attn.qkv_proj");
  qkv = place_gather(qkv_perm(interleaved && q.size() == 1));  // (matrices of their own have the heads one after another)
  qkv.use = sched::WeightUse::DitQkv;
  swiglu.kind = RowPlace::Swiglu;  // fc1 = [gate; value]
  pad.pad = true;
  return {{q, false, qkv}, {{b + "attn.out_proj"}, false, {}}, {h3_parts(*st_, b + "mlp.fc1"), false, swiglu}, {{b + "mlp.fc2"}, false, pad}};
}

// ---------------- load ----------------
std::vector<float> H3DiT::host(const std::string& name, int N, int K) const {
  std::vector<float> w = matrix_f32(*st_, P_prefix_ + name);
  if (loras_.changes_host(name)) loras_.host(name, w, N, K);
  return w;
}

void H3DiT::load_small() {
  const SafeTensors& st = *st_;
  const std::string& P = P_prefix_;
  vin_w = upload(host("video_patch_proj.weight", D, VIN), false);
  vin_b = upload(host("video_patch_proj.bias", D, 1), false);
  if (st.has(P + "audio_patch_proj.weight")) {
    ain_w = upload(host("audio_patch_proj.weight", D, AIN), false);
    ain_b = upload(host("audio_patch_proj.bias", D, 1), false);
  }
  // output heads -> full fp32 heads [P][rows][D]
  const H3Loras::PddBank& bank = loras_.bank();
  auto heads = [&](const std::string& name, const char* own, int rows, const std::vector<float>& bw, const std::vector<float>& bb, std::vector<float>& hw, std::vector<float>& hb, DBuf& w, DBuf& b,
                   bool offsets) {
    const SafeTensors& f = fused_ && rows == VIN ? *fused_ : st;
    const std::string at = fused_ && rows == VIN ? "video_out" : P + name;
    hw = matrix_f32(f, at + ".weight"), hb = f.to_f32(at + ".bias");
    int n = (int)(hb.size() / rows);
    if (n < 1 || (size_t)n * rows != hb.size() || hw.size() != hb.size() * D) FAIL("%s: unexpected head shape", name.c_str());
    if (offsets)
      for (int i = 1; i < n; i++) {
        for (size_t k = 0; k < (size_t)rows * D; k++) hw[(size_t)i * rows * D + k] += hw[k];
        for (int k = 0; k < rows; k++) hb[(size_t)i * rows + k] += hb[k];
      }
    loras_.host(std::string(own) + ".weight", hw, rows, D);
    loras_.host(std::string(own) + ".bias", hb, rows, 1);
    if (bank.n) {  // a LoRA's heads in place of the one: at a strength of 1 they are what they are
      const std::vector<float> w0 = std::move(hw), b0 = std::move(hb);
      const bool there = !bw.empty();
      n = bank.n;
      hw.resize((size_t)n * rows * D), hb.resize((size_t)n * rows);
      auto mix = [&](float base, float x) { return bank.strength == 1.f ? x : base + bank.strength * (x - base); };
      for (size_t k = 0; k < hw.size(); k++) hw[k] = there ? mix(w0[k % w0.size()], bw[k]) : w0[k % w0.size()];
      for (size_t k = 0; k < hb.size(); k++) hb[k] = there ? mix(b0[k % b0.size()], bb[k]) : b0[k % b0.size()];
    }
    w = upload(hw, false);
    b = upload(hb, false);
    return n;
  };
  plan_n_ = 0;
  const std::string v = official_ ? "pdd_heads.video_out" : "final_layer.video_out", a = official_ ? "pdd_heads.audio_out" : "final_layer.audio_out";
  P_ = heads(v, "final_layer.video_out", VIN, bank.vw, bank.vb, vh_w_, vh_b_, vhead_w, vhead_b, !official_ && !fused_);
  if (st.has(P + a + ".weight")) {
    const int pa = heads(a, "final_layer.audio_out", AIN, bank.aw, bank.ab, ah_w_, ah_b_, ahead_w, ahead_b, !official_);
    if (pa != P_) FAIL("%s: %d video heads but %d audio heads", path_.c_str(), P_, pa);
  }
  if (P_ == 1) vh_w_.clear(), vh_b_.clear(), ah_w_.clear(), ah_b_.clear();
  // norms (folded into the modulation)
  ada_ = H3Ada();
  ada_.L = L_;
  for (int l = 0; l < L_; l++) {
    auto x = host(strf("blocks.%d.norm1.weight", l), 1, D), y = host(strf("blocks.%d.norm2.weight", l), 1, D);
    ada_.n1.insert(ada_.n1.end(), x.begin(), x.end());
    ada_.n2.insert(ada_.n2.end(), y.begin(), y.end());
    if (l < (int)blocks.size()) {
      blocks[l].qn = head_norm(host(strf("blocks.%d.attn.q_norm.weight", l), 1, HD));
      blocks[l].kn = head_norm(host(strf("blocks.%d.attn.k_norm.weight", l), 1, HD));
    }
  }
  fwh_ = host("final_layer.norm.weight", 1, D);
  // AdaLN: rank-R time curve (ComfyUI "pruned"); the official time embedder + full projections are read when asked for
  if (curve_) {
    table_ = st.to_f32(P + "adaln_t_table");
    const TInfo& ti = st.info(P + "adaln_t_table");
    G_ = (int)ti.shape[0];
    R_ = (int)ti.shape[1];
    for (int l = 0; l < L_; l++) {
      const std::string b = strf("blocks.%d.adaln_proj.linear.", l);
      if (st.info(P + b + "weight").numel() != (int64_t)ADA * R_ || st.info(P + b + "bias").numel() != ADA) FAIL("%s: unexpected AdaLN curve shape", path_.c_str());
      auto w = host(b + "weight", ADA, R_), bb = host(b + "bias", ADA, 1);
      ada_.w.insert(ada_.w.end(), w.begin(), w.end());
      ada_.b.insert(ada_.b.end(), bb.begin(), bb.end());
    }
    fw_ = host("final_layer.adaln_proj.linear.weight", 2 * D, R_);
    fb_ = host("final_layer.adaln_proj.linear.bias", 2 * D, 1);
  }
  // ---- where a step ends: few-step files that are told, and a LoRA that makes the model one
  two_ = One;
  own_schedule_.clear();
  if (!curve_ && st.has(P + "r_time_embedder.proj_in.weight")) two_ = Interval;
  if (!curve_ && st.has(P + "endpoint_time_embedder.proj_in.weight")) {
    two_ = Endpoint;
    gate_ = st.to_f32(P + "hyperflow_gate").at(0);
    if (st.has(P + "hyperflow_sigmas")) own_schedule_ = st.to_f32(P + "hyperflow_sigmas");
  }
  if (loras_.endpoint().on) {
    if (two_ != One) FAIL("%s is told where its steps end already: no LoRA that adds this goes onto it", path_.c_str());
    two_ = Endpoint;
    gate_ = loras_.endpoint().gate;
  }
  if (own_schedule_.empty()) own_schedule_ = loras_.schedule();
  cond_proj = Linear();
  ahead_.reset();
  mods_.clear();
  full_ahead_.clear();
}

// ---- H3 Flash (VideoRebirthAI): `X.up.weight` [N, r] times `X.down.weight` [r, K] in place of X, q, k and v on their own. The first matrices of these three are stacked as they lie
// ("@down"), the second ones stand on the diagonal of one ("@up"), so that the fused QKV product runs as in any other block; a LoRA on such a linear is more of its rank
static const char* const kLins[4] = {"attn.qkv_proj", "attn.out_proj", "mlp.fc1", "mlp.fc2"};
static std::vector<std::string> pair_parts(int k) {
  if (k) return {kLins[k]};
  return {"attn.q_proj", "attn.k_proj", "attn.v_proj"};
}
static std::array<int, 4> pair_ranks(const SafeTensors& st, const std::string& b) {
  std::array<int, 4> r{};
  for (int k = 0; k < 4; k++)
    for (const std::string& p : pair_parts(k))
      if (const TInfo* t = st.find(b + p + ".down.weight")) r[k] += (int)t->shape[0];
  return r;
}
std::vector<std::array<int, 4>> H3DiT::find_pairs(const std::string& P) const {
  std::vector<std::array<int, 4>> v(L_);
  for (int l = 0; l < L_; l++) {
    v[l] = pair_ranks(*st_, P + strf("blocks.%d.", l));
    if (v[l][0])
      for (const std::string& p : pair_parts(0))
        if (!st_->has(P + strf("blocks.%d.", l) + p + ".up.weight")) FAIL("%s: block %d has a part of its q, k and v as a product of two and %s not", path_.c_str(), l, p.c_str());
  }
  return v;
}
WT H3DiT::act_of(const std::string& path, const WConv& conv) {
  const SafeTensors st(path);
  for (const char* p : {"model.diffusion_model.blocks.0.attn.qkv_proj.weight", "diffusion_model.blocks.0.attn.qkv_proj.weight", "blocks.0.attn.qkv_proj.weight", "transformer_blocks.0.attn.to_q._weight_qdata"})
    if (const TInfo* t = st.find(p)) return t->dt == DT::I8 ? WT::I8 : t->dt == DT::F8E4M3 ? WT::FP8 : t->dt == DT::BF16 || t->dt == DT::F16 ? act_for(conv.to, conv.to) : WT::BF16;
  return WT::BF16;
}
int H3DiT::pair_rank_of(const SafeTensors& st) {
  int most = 0;
  for (const char* p : {"model.diffusion_model.", "diffusion_model.", ""})
    for (int l = 0; st.has(p + strf("blocks.%d.norm1.weight", l)); l++) most = std::max(most, pair_ranks(st, p + strf("blocks.%d.", l))[0]);
  return (most + 63) / 64 * 64;
}

size_t H3DiT::make_pairs(const std::vector<std::array<int, 4>>& rank, int ffn, int l) {
  SafeTensors& st = *st_;
  const std::string b = P_prefix_ + strf("blocks.%d.", l);
  const int N[4] = {3 * INNER, D, 2 * ffn, D}, K[4] = {D, INNER, D, ffn};
  size_t more = 0;
  for (int k = 0; k < 4; k++) {
    const std::string own = b + kLins[k];
    if (!rank[l][k]) {  // (the blocks of a stack have as many linears each: a small one that nobody reads)
      if (!st.has(P_prefix_ + "none@down.weight")) st.make(P_prefix_ + "none@down.weight", 64, 64, std::vector<bf16_t>(64 * 64));
      continue;
    }
    const std::vector<std::string> parts = pair_parts(k);
    const H3Loras::Low lo = loras_.pair_low(l, (H3Loras::Lin)k, N[k], K[k]);
    if (!k || lo.r || st.info(b + parts[0] + ".down.weight").shape[0] % 64) {
      const int R = (rank[l][k] + lo.r + 63) / 64 * 64, n = N[k] / (int)parts.size();
      std::vector<bf16_t> dn((size_t)R * K[k]), up((size_t)N[k] * R);
      int at = 0;
      for (size_t i = 0; i < parts.size(); i++) {
        const TInfo &d = st.info(b + parts[i] + ".down.weight"), &u = st.info(b + parts[i] + ".up.weight");
        const int r = (int)d.shape[0];
        if (d.shape != std::vector<int64_t>{r, K[k]} || u.shape != std::vector<int64_t>{n, r}) FAIL("%s: %s is no pair of %d x %d", path_.c_str(), (b + parts[i]).c_str(), n, K[k]);
        const std::vector<float> a = st.to_f32(d.name), c = st.to_f32(u.name);
        for (size_t j = 0; j < a.size(); j++) dn[(size_t)at * K[k] + j] = f2bf(a[j]);
        for (int y = 0; y < n; y++)
          for (int x = 0; x < r; x++) up[((size_t)i * n + y) * R + at + x] = f2bf(c[(size_t)y * r + x]);
        at += r;
      }
      for (size_t j = 0; j < lo.a.size(); j++) dn[(size_t)at * K[k] + j] = f2bf(lo.a[j]);
      for (int y = 0; y < N[k] && lo.r; y++)
        for (int x = 0; x < lo.r; x++) up[(size_t)y * R + at + x] = f2bf(lo.b[(size_t)y * lo.r + x]);
      st.make(own + "@down.weight", R, K[k], dn);
      st.make(own + "@up.weight", N[k], R, up);
      more += ((size_t)R * K[k] + (size_t)N[k] * R) * 2;
      for (const std::string& p : parts)
        for (const char* e : {".down.weight", ".up.weight"}) more -= std::min(more, stored_gpu_bytes(st, b + p + e, st.info(b + p + e)));
    } else {
      st.alias(own + "@down.weight", own + ".down.weight");
      st.alias(own + "@up.weight", own + ".up.weight");
    }
    if (!k) pair_rank_ = std::max(pair_rank_, (int)st.info(own + "@down.weight").shape[0]);
  }
  return more;
}

void H3DiT::attach_tails() {
  const std::vector<int> qkv = qkv_perm(false);
  std::vector<int> pair;
  for (int l = 0; l < L_; l++) {
    Block& B = blocks[l];
    if (!B.two[0]) loras_.tail(l, H3Loras::Qkv, B.qkv, qkv);
    loras_.tail(l, H3Loras::Out, B.out, {});
    if (pair.empty()) {
      pair.resize(B.gate_up.N);
      for (int j = 0; j < B.gate_up.N; j++) pair[glu_row(B.gate_up, RowPlace::Swiglu, j)] = j;
    }
    loras_.tail(l, H3Loras::Fc1, B.gate_up, pair);
    loras_.tail(l, H3Loras::Fc2, B.down, {});
    if (away_on_) sync(), tails_away(l);
  }
  sync();
  if (away_on_) LOGI("H3 DiT: %.2f GiB of low-rank tails stay in RAM, a block's at a time on the GPU", loras_.tail_bytes() / 1073741824.0);
}

void H3DiT::each_tail(Block& B, const std::function<void(LoraPart&)>& f) {
  for (Linear* x : {&B.qkv, &B.out, &B.gate_up, &B.down})
    for (LoraPart& p : x->loras) f(p);
}
void H3DiT::tails_away(int l) {
  away_.resize(L_);
  std::vector<Away> v;
  each_tail(blocks[l], [&](LoraPart& p) {
    v.push_back({download<uint8_t>(p.a.get(), p.a.size()), download<uint8_t>(p.b.get(), p.b.size())});
    p.a.reset(), p.b.reset();
  });
  away_[l] = std::move(v);
}
void H3DiT::tails_in(int l) {
  if (away_[l].empty()) return;
  sync();  // (the block before is done with its own, whose place these take)
  size_t k = 0;
  each_tail(blocks[l], [&](LoraPart& p) {
    const Away& w = away_[l][k++];
    p.a = DBuf(w.a.size()), p.b = DBuf(w.b.size());
    h2d(p.a.get(), w.a.data(), w.a.size());
    h2d(p.b.get(), w.b.data(), w.b.size());
  });
}

void H3DiT::set_hop(int h) {
  h = std::min(h, std::max(0, loras_.hops() - 1));
  if (h == hop_ || !loras_.hops()) return;
  Timer t;
  sync();
  hop_ = h;
  loras_.set_hop(h);
  for (Block& B : blocks) B.qkv.loras.clear(), B.out.loras.clear(), B.gate_up.loras.clear(), B.down.loras.clear();
  cond_proj = Linear();
  attach_tails();
  LOGI("H3 DiT: the LoRA of step %d, %.0f ms", h + 1, t.ms());
}

void H3DiT::grid_mods() {  // official AdaLN: the fixed grid (MiniMax-H3-Image) in one go
  if (curve_ || pdd_sigmas_.empty()) return;
  std::vector<H3Time> ts;
  auto add = [&](float t) { ts.push_back({t, t}); };
  for (int i = 0; i + 1 < (int)pdd_sigmas_.size(); i++) add((float)(1.0 - pdd_sigmas_[i]));
  add(0.999f);
  nets_.clear();
  compute_mods_full(ts);
}

static H3Loras::Net lora_net(const SafeTensors& st, const std::string& P, int L, bool inter, int heads, const std::vector<std::array<int, 4>>& pairs) {
  H3Loras::Net n;
  n.st = &st;
  n.prefix = P;
  n.layers = L;
  while (st.has(P + strf("token_refiner.blocks.%d.norm1.weight", n.refiners))) n.refiners++;
  const bool halves = st.has(P + "blocks.0.mlp.fc1@gate.weight") || st.has(P + "blocks.0.mlp.fc1@gate._weight_qdata");
  n.split = halves || h3_parts(st, P + "blocks.0.attn.qkv_proj").size() > 1;
  n.ffn = halves ? linear_nk(st, P + "blocks.0.mlp.fc1@gate").first : st.has(P + "blocks.0.mlp.fc1.up.weight") ? (int)st.info(P + "blocks.0.mlp.fc1.up.weight").shape[0] / 2 : linear_nk(st, P + "blocks.0.mlp.fc1").first / 2;
  const bool official = st.has(P + "pdd_heads.video_out.weight");
  n.heads = heads ? heads : (int)(st.info(P + (official ? "pdd_heads.video_out.bias" : "final_layer.video_out.bias")).numel() / H3DiT::VIN);
  n.interleaved = inter;
  n.audio = st.has(P + "audio_patch_proj.weight");
  if ((n.curve = st.has(P + "adaln_t_table"))) n.table = st.to_f32(P + "adaln_t_table");
  for (int l = 0; l < L; l++)
    for (int k = 0; k < 4; k++)
      if (pairs[l][k]) n.pairs.insert({l, k});
  if (const std::string m = st.meta("hyperflow"); !m.empty())
    if (const auto j = nlohmann::json::parse(m, nullptr, false); j.is_object() && j.contains("dropped_blocks")) n.dropped = j["dropped_blocks"].get<std::vector<int>>();
  return n;
}

bool H3DiT::set_loras(const std::vector<LoraSpec>& in, size_t reserve) {
  if (active_loras(in) == loras_.specs()) return true;
  Timer t;
  H3Loras next;
  next.open(in, lora_net(*st_, P_prefix_, L_, inter_, fused_ ? (int)(fused_->info("video_out.bias").numel() / VIN) : 0, find_pairs(P_prefix_)));
  if (next.merges() || loras_.merges()) return false;
  for (Block& B : blocks) B.qkv.loras.clear(), B.out.loras.clear(), B.gate_up.loras.clear(), B.down.loras.clear();
  loras_ = std::move(next);
  hop_ = 0;
  st_->drop_changes();
  loras_.change(*st_);
  load_small();
  away_.clear();
  away_on_ = loras_.tail_bytes() > (1ull << 30) && device_free_mem() < reserve + loras_.tail_bytes();
  attach_tails();
  grid_mods();
  LOGI("H3 DiT: %zu LoRA(s), %.2f GiB of low-rank tails, %.0f ms", loras_.specs().size(), loras_.tail_bytes() / 1073741824.0, t.ms());
  return true;
}

void H3DiT::plan_heads(const std::vector<float>& sv, float shift_v, float shift_a, bool in_order) {
  const int steps = (int)sv.size() - 1, n = P_;
  if (n == 1) return;
  const bool bank = loras_.bank().n > 0;
  std::vector<double> gv, ga;  // the heads' grids
  if (bank || pdd_sigmas_.empty()) {
    auto shifted = [](double b, double s) { return s * b / (1.0 + (s - 1.0) * b); };
    for (int k = n; k >= 0; k--) gv.push_back(shifted((double)k / n, shift_v)), ga.push_back(shifted((double)k / n, shift_a));
  } else {
    gv = ga = pdd_sigmas_;
  }
  bool own = steps == n;
  for (int i = 0; own && i <= n; i++) own = std::fabs(sv[i] - gv[i]) < 1e-5;
  if (in_order && steps > n) FAIL("%d steps on %d output heads in their order", steps, n);
  auto up = [&](const std::vector<float>& w, int rows, int K, const std::vector<double>& g, DBuf& out) {
    if (own) { out = upload(w, false); return; }
    const size_t one = (size_t)rows * K;
    std::vector<float> f(steps * one);
    for (int i = 0; i < steps; i++) {
      auto near = [&](double s) { return (int)(std::min_element(gv.begin(), gv.end(), [&](double a, double b) { return std::fabs(a - s) < std::fabs(b - s); }) - gv.begin()); };
      const int a = in_order ? i : std::min(near(sv[i]), n - 1), b = in_order ? i + 1 : std::max(near(sv[i + 1]), a + 1);
      if (b == a + 1) { std::copy_n(w.begin() + a * one, one, f.begin() + i * one); continue; }
      const double all = g[a] - g[b];
      for (size_t x = 0; x < one; x++) {
        double v = 0;
        for (int k = a; k < b; k++) v += (g[k] - g[k + 1]) / all * w[k * one + x];
        f[i * one + x] = (float)v;
      }
    }
    out = upload(f, false);
  };
  up(vh_w_, VIN, D, gv, vhead_w);
  up(vh_b_, VIN, 1, gv, vhead_b);
  if (!ah_w_.empty()) up(ah_w_, AIN, D, ga, ahead_w), up(ah_b_, AIN, 1, ga, ahead_b);
  plan_n_ = own ? 0 : steps;
}

void H3DiT::load(const std::string& path, const WConv& conv, size_t reserve, const std::vector<LoraSpec>& loras) {
  if (loaded_ && path == path_ && conv == conv_ && active_loras(loras) == loras_.specs()) return;
  unload();
  GgTuneScope gg_scope;  // the GGUF linears of this model share one throughput-path threshold
  reserve_ = reserve;
  Timer t;
  st_ = std::make_shared<SafeTensors>(path);
  SafeTensors& st = *st_;
  const bool hf = h3_own_names(st);  // (diffusers' names: read by the makers')
  std::string P;
  bool found = false;
  for (const char* p : {"model.diffusion_model.", "diffusion_model.", ""})
    if (st.has(std::string(p) + "video_patch_proj.weight") && (st.has(std::string(p) + "condition_proj.weight") || st.has(std::string(p) + "condition_proj._weight_qdata"))) {
      P = p;
      found = true;
      break;
    }
  if (!found) FAIL("%s does not look like a MiniMax H3 transformer", path.c_str());
  P_prefix_ = P;
  const auto& md = st.metadata();
  official_ = st.has(P + "pdd_heads.video_out.weight");
  // the makers' own files have the rows of q, k and v head by head: their folders of shards (nobody else publishes the model in shards under these names) too
  bool inter = !hf && (official_ || st.sharded() || (md.count("repo_id") && md.at("repo_id").rfind("MiniMaxAI/", 0) == 0));
  fused_.reset();
  if (!official_ && !st.has(P + "audio_patch_proj.weight") && st.info(P + "final_layer.video_out.bias").numel() == VIN) {  // MiniMax-H3-Image's folder: its heads beside transformer/
    std::error_code ec;
    std::filesystem::path d = std::filesystem::u8path(path);
    if (!std::filesystem::is_directory(d, ec)) d = d.parent_path();
    const std::filesystem::path f = d.parent_path() / "pdd_fused_heads.safetensors";
    if (const auto name = f.u8string(); pak::there(std::string(name.begin(), name.end()))) fused_ = std::make_shared<SafeTensors>(std::string(name.begin(), name.end()));
  }
  if (const char* e = getenv("KORAT_H3_QKV")) inter = !strcmp(e, "interleaved");
  L_ = 0;
  while (st.has(P + strf("blocks.%d.norm1.weight", L_))) L_++;
  if (L_ == 0) FAIL("%s: no H3 blocks", path.c_str());
  // what a block has besides H3's own is another network's: refused, never run without it
  bool vsa = false;
  for (auto& kv : st.all()) {
    size_t at = std::string::npos;
    for (const char* b : {"transformer_blocks.0.", "blocks.0."})
      if (const std::string q = P + b; at == std::string::npos && kv.first.compare(0, q.size(), q) == 0) at = q.size();
    if (at == std::string::npos) continue;
    for (const char* e : {".smooth_scale", ".lora_down"})
      if (kv.first.size() > strlen(e) && kv.first.compare(kv.first.size() - strlen(e), std::string::npos, e) == 0)
        FAIL("%s: its linears have a low-rank branch and scales of their inputs beside them (%s), which is not supported", path.c_str(), kv.first.substr(at).c_str());
    if (kv.first.compare(at, 15, "attn.gate_proj.") == 0 || kv.first.compare(at, 22, "attn.to_gate_compress.") == 0) { vsa = true; continue; }
    static const char* const own[] = {"norm1.", "norm2.", "adaln_proj.", "attn.qkv_proj.", "attn.q_proj.", "attn.k_proj.", "attn.v_proj.", "attn.out_proj.", "attn.q_norm.", "attn.k_norm.", "mlp.fc1.", "mlp.fc2.",
                                      "attn.to_q.", "attn.to_k.", "attn.to_v.", "attn.to_out.", "attn.norm_q.", "attn.norm_k.", "ff.net.",
                                      "attn.comfy_attention."};  // (the last: which of its attention kernels ComfyUI is to take)
    if (std::any_of(std::begin(own), std::end(own), [&](const char* o) { return kv.first.compare(at, strlen(o), o) == 0; })) continue;
    FAIL("%s: its blocks have %s, which MiniMax H3's do not: another network, not supported", path.c_str(), kv.first.substr(at).c_str());
  }
  if (vsa) LOGI("H3 DiT: trained with FastVideo's sparse attention (VSA). It runs with full attention, as in ComfyUI: the sparse one's gates are not used");
  {
    std::vector<float> inv;
    if (st.has(P + "rope.inv_freq")) inv = st.to_f32(P + "rope.inv_freq");
    for (int i = 0; i < 16; i++) inv_freq_[i] = inv.size() == 16 ? inv[i] : 1.f / powf(10000.f, (float)i / 16.f);  // (fp32 throughout, as the makers make those of the files)
  }
  if ((int)st.info(P + "video_patch_proj.weight").shape[1] != VIN) FAIL("%s: unexpected video patch size", path.c_str());
  path_ = path;
  inter_ = inter;
  curve_ = st.has(P + "adaln_t_table");
  const std::vector<std::array<int, 4>> pairs = find_pairs(P);
  const bool two = std::any_of(pairs.begin(), pairs.end(), [](const std::array<int, 4>& r) { return r[0] | r[1] | r[2] | r[3]; });
  nf4_forms(st);
  loras_.open(loras, lora_net(st, P, L_, inter, fused_ ? (int)(fused_->info("video_out.bias").numel() / VIN) : 0, pairs));
  pair_rank_ = 0;
  std::vector<size_t> more(L_, 0);  // bytes of the made matrices beside the file's
  if (two) {
    const TInfo* f = st.find(P + "blocks.0.mlp.fc1.weight");
    if (!f) f = &st.info(P + "blocks.0.mlp.fc1.up.weight");
    for (int l = 0; l < L_; l++) more[l] = make_pairs(pairs, (int)f->shape[0] / 2, l);
  }
  loras_.change(st);
  load_small();
  pdd_sigmas_.clear();
  if (P_ > 1 && !loras_.bank().n) {
    if (!st.has(P + "audio_patch_proj.weight")) pdd_sigmas_ = kDefaultPdd;  // (the video model's heads are for even steps under the schedule's own shifts, as a LoRA's: plan_heads)
    if (md.count("config")) {
      try {
        auto j = nlohmann::json::parse(md.at("config"));
        if (j.contains("transformer") && j["transformer"].contains("pdd_sigmas"))
          pdd_sigmas_ = j["transformer"]["pdd_sigmas"].get<std::vector<double>>();
      } catch (...) {}
    }
    if (!pdd_sigmas_.empty() && (int)pdd_sigmas_.size() != P_ + 1) FAIL("%s: %d PDD heads but %zu grid sigmas", path.c_str(), P_, pdd_sigmas_.size());
  }
  auto specs_of = [&](int i) {
    std::vector<LinearSpec> v = block_specs(P + strf("blocks.%d.", i), inter);
    if (!two) return v;
    for (int k = 0; k < 4; k++) {  // behind the linears what makes their input, where they are products of two
      LinearSpec d{{P + "none@down"}, false, {}};
      if (pairs[i][k]) {
        const std::string own = P + strf("blocks.%d.", i) + kLins[k];
        d.names = {own + "@down"}, v[k].names = {own + "@up"};
        if (k == 0) v[k].place = place_gather(qkv_perm(false)), v[k].place.use = sched::WeightUse::DitQkv;
        std::swap(d.place.pad, v[k].place.pad);
      }
      v.push_back(d);
    }
    return v;
  };
  // ---- how many blocks fit next to `reserve` ----
  std::vector<size_t> per = block_bytes(st, hf ? h3_file_blocks(st, P) : P + "blocks.", L_, conv, "adaln_proj");  // device bytes of each block
  for (int i = 0; i < L_; i++) per[i] += more[i];
  for (int i = 0; i < L_; i++)
    for (const LinearSpec& s : specs_of(i))  // (block_bytes has a format with block scales as the bf16 it is decoded to: here it is stored as asked)
      if (weight_remade(st, s.names[0])) {
        const size_t wide = stored_gpu_bytes(st, s.names[0] + ".weight", st.info(s.names[0] + ".weight"));
        per[i] -= wide - wide * kern::dt_bits(conv.to_at(i)) / 16;
      }
  sync();
  device_trim();
  datapath::UnitStack::Fit fit;
  fit.free = device_free_mem();
  // (three blocks beside a pass and the tails are the least a stack that is streamed runs well with)
  away_.clear();
  away_on_ = loras_.tail_bytes() > (1ull << 30) && fit.free < reserve + loras_.tail_bytes() + (3ull << 30);
  fit.reserve = reserve + (away_on_ ? loras_.tail_bytes() / L_ * 2 : loras_.tail_bytes()) + gg_dense_scratch(st, specs_of(0));
  // + 1.5 GB when streaming: right after a large unload (the 12 GB text encoder) ROCm hands memory back lazily, and
  // the planned free space came up ~3 GB short in practice
  fit.margin = 1536ull << 20;
  fit.what = "H3 DiT";
  blocks.resize(L_);
  {  // the block stack: resident blocks into VRAM, streamed ones into their RAM images (or the model file)
    std::vector<std::vector<LinearSpec>> specs;
    std::vector<std::vector<Linear*>> lins;
    for (int i = 0; i < L_; i++) {
      specs.push_back(specs_of(i));
      lins.push_back({&blocks[i].qkv, &blocks[i].out, &blocks[i].gate_up, &blocks[i].down});
      for (int k = 0; k < 4 && two; k++) lins[i].push_back(&blocks[i].first[k]), blocks[i].two[k] = pairs[i][k] != 0;
    }
    const WConv laid = settled(st, specs[0][2].names[0], conv);
    stack_.begin(std::make_shared<LinearBlockSource>(st_, laid, std::move(specs), std::move(lins)),
                 datapath::UnitStack::plan(per, fit), true);
  }

  // Every block's reads are queued at once (they don't depend on each other) and land in their final layout,
  // re-ordered by the copy engine: resident blocks in VRAM, streamed ones in their pinned host images (pinned on a
  // background thread) or, short of RAM, nothing but their metadata (read from the model file on use).
  UploadBatch batch;
  {
    UploadBatch::Use use(batch);
    for (int i = 0; i < L_; i++) {
      const std::string b = P + strf("blocks.%d.", i);
      Block& B = blocks[i];
      stack_.load(i);
      if (B.qkv.N != 3 * INNER || (B.two[0] ? B.first[0] : B.qkv).K != D) FAIL("%s: unexpected qkv shape", path.c_str());
      B.qn = head_norm(host(strf("blocks.%d.attn.q_norm.weight", i), 1, HD));
      B.kn = head_norm(host(strf("blocks.%d.attn.k_norm.weight", i), 1, HD));
      if (i == 0) F_ = B.gate_up.N / 2;
      if (getenv("KORAT_H3_MEMLOG") && i % 10 == 0) {
        sync();
        size_t f = 0, tt = 0;
        (void)hipMemGetInfo(&f, &tt);
        LOGI("H3 load block %d: hip free %.2f GiB, engine free %.2f GiB", i, f / 1073741824.0, device_free_mem() / 1073741824.0);
      }
    }
  }
  batch.wait();
  sync();
  for (int i = 0; i < L_; i++)  // this model's GGUF throughput-path threshold, timed on its first resident block
    if (!stack_.streamed(i)) {
      stack_.here(i);
      gg_calibrate(*gg_scope.tune, {&blocks[i].qkv, &blocks[i].out, &blocks[i].gate_up, &blocks[i].down}, path);
      break;
    }
  stack_.finish();
  attach_tails();
  bytes_ = vin_w.size() + vin_b.size() + ain_w.size() + vhead_w.size() + ahead_w.size();
  for (auto& B : blocks) {
    bytes_ += B.qkv.bytes() + B.out.bytes() + B.gate_up.bytes() + B.down.bytes();
    for (int k = 0; k < 4; k++) bytes_ += B.first[k].bytes();
  }
  bytes_ += stack_.slot_bytes();
  conv_ = conv;
  path_ = path;
  loaded_ = true;
  mods_.clear();
  grid_mods();
  const Linear& g = blocks[0].gate_up;
  LOGI("H3 DiT loaded from %s: %d blocks %s%s, %s qkv, AdaLN %s, %d head(s)%s, %.2f GiB on GPU, %d/%d blocks streamed, "
       "%.0f ms",
       path.c_str(), L_, kern::dt_name(g.wt), g.group ? strf("+rot%d", g.group).c_str() : "", inter ? "interleaved" : "stacked",
       curve_ ? strf("curve %dx%d", G_, R_).c_str() : "full", P_, ain_w ? " + audio" : "", bytes_ / 1073741824.0,
       stack_.n_streamed(), L_, t.ms());
}

std::string H3DiT::mode_desc() const {
  if (blocks.empty()) return "";
  const Linear& g = blocks[0].gate_up;
  const std::string a = act_.ran(g.wt);
  return strf("W %s%s / A %s%s / attn %s, %d/%d blocks streamed", weight_name(g).c_str(), g.group ? strf("+rot%d", g.group).c_str() : "",
              a.c_str(), a.find("fp16") != std::string::npos ? " (fc2 bf16)" : "", attn8_ ? "int8" : "bf16", stack_.n_streamed(), L_);
}

void H3DiT::unload() {
  ahead_.reset();
  stack_.clear();
  blocks.clear();
  mods_.clear();
  full_ahead_.clear();
  loras_ = H3Loras();
  hop_ = 0;
  fused_.reset();
  vh_w_.clear(); vh_b_.clear(); ah_w_.clear(); ah_b_.clear();
  plan_n_ = 0;
  cond_proj = Linear();
  vin_w.reset(); vin_b.reset(); ain_w.reset(); ain_b.reset();
  vhead_w.reset(); vhead_b.reset(); ahead_w.reset(); ahead_b.reset();
  ada_ = H3Ada();
  nets_.clear();
  two_ = One;
  own_schedule_.clear();
  fwh_.clear(); table_.clear(); fw_.clear(); fb_.clear();
  pdd_sigmas_.clear();
  st_.reset();
  loaded_ = false;
  path_.clear();
  bytes_ = 0;
  P_ = 1;
}

void H3DiT::acquire(int l) { stack_.acquire(l); }

void H3DiT::release(int l) { stack_.release(l); }

// ---------------- modulation ----------------
// raw rows of a block: [tag][6][D] in the official order shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp
void H3DiT::fold_block(const H3Ada& a, int l, const float* raw, float* o) {
  const float *n1 = a.n1.data() + (size_t)l * D, *n2 = a.n2.data() + (size_t)l * D;
  for (int g = 0; g < 3; g++) {
    const float* r = raw + (size_t)g * 6 * D;
    float* y = o + (size_t)g * 6 * D;
    for (int k = 0; k < D; k++) {
      y[k] = n1[k] * (1.f + r[D + k]);
      y[D + k] = r[k];
      y[2 * D + k] = r[2 * D + k];
      y[3 * D + k] = n2[k] * (1.f + r[4 * D + k]);
      y[4 * D + k] = r[3 * D + k];
      y[5 * D + k] = r[5 * D + k];
    }
  }
}

std::vector<float> H3DiT::fold_final(const std::vector<float>& raw) const {  // [shift; scale]
  std::vector<float> f(2 * D);
  for (int k = 0; k < D; k++) {
    f[k] = fwh_[k] * (1.f + raw[D + k]);
    f[D + k] = raw[k];
  }
  return f;
}

void H3DiT::mods_up(const ModH& h, ModT& m) const {
  m.blk = upload(h.blk, false);
  m.fin = upload(h.fin, false);
  for (auto& [n, v] : h.net) m.net[n] = upload(v, false);
}

void H3DiT::put_mods(H3Time t, const ModH& h) {  // (kept once they are whole: a pass that ran out of memory starts over)
  ModT m;
  mods_up(h, m);
  mods_[t] = std::move(m);
}

H3DiT::ModH H3DiT::mods_curve(H3Time at) const {
  const float t = at.first;
  // ComfyUI: pos = clamp(t, 0, 1) * (G - 1), lerp of the two table rows, fp32 projection without SiLU
  const float pos = std::min(1.f, std::max(0.f, t)) * (float)(G_ - 1);
  const int i0 = std::min((int)std::floor(pos), G_ - 2);
  const float fr = pos - (float)i0;
  std::vector<float> e(R_);
  for (int r = 0; r < R_; r++) {
    const float a = table_[(size_t)i0 * R_ + r], b = table_[(size_t)(i0 + 1) * R_ + r];
    e[r] = a + fr * (b - a);
  }
  auto row = [&](const float* w, float bias) {
    double s = bias;
    for (int r = 0; r < R_; r++) s += (double)w[r] * e[r];
    return (float)s;
  };
  ModH h;
  struct Part { const H3Ada* a; int l; float* o; };
  std::vector<Part> parts;
  auto stack = [&](const H3Ada& a, std::vector<float>& o) {
    o.resize((size_t)a.L * ADA);
    for (int l = 0; l < a.L; l++) parts.push_back({&a, l, o.data() + (size_t)l * ADA});
  };
  stack(ada_, h.blk);
  for (const H3Control* n : nets_) stack(n->ada(), h.net[n]);
  std::atomic<size_t> next{0};
  auto work = [&] {
    std::vector<float> raw(ADA);
    for (size_t i; (i = next++) < parts.size();) {
      const Part& p = parts[i];
      for (int j = 0; j < ADA; j++) raw[j] = row(p.a->w.data() + ((size_t)p.l * ADA + j) * R_, p.a->b[(size_t)p.l * ADA + j]);
      fold_block(*p.a, p.l, raw.data(), p.o);
    }
  };
  std::vector<std::thread> th;
  for (int i = 1; i < std::min(4u, std::max(1u, std::thread::hardware_concurrency() / 2)); i++) th.emplace_back(work);
  work();
  for (auto& x : th) x.join();
  std::vector<float> fin(2 * D);
  for (int j = 0; j < 2 * D; j++) fin[j] = row(fw_.data() + (size_t)j * R_, fb_[j]);
  h.fin = fold_final(fin);
  return h;
}

// The timesteps still to come, made in order on a thread; a few wait ready (19 MB each)
struct H3DiT::ModAhead {
  std::mutex mu;
  std::condition_variable cv;
  std::vector<H3Time> todo;
  std::map<H3Time, ModH> ready;
  size_t made = 0;  // of todo
  bool stop = false;
  std::thread th;

  ModAhead(const H3DiT& d, std::vector<H3Time> ts) : todo(std::move(ts)) {
    th = std::thread([this, &d] {
      for (size_t i = 0; i < todo.size(); i++) {
        {
          std::unique_lock<std::mutex> lk(mu);
          cv.wait(lk, [&] { return stop || ready.size() < 6; });
          if (stop) return;
        }
        ModH h = d.mods_curve(todo[i]);
        std::lock_guard<std::mutex> lk(mu);
        ready.emplace(todo[i], std::move(h));
        made = i + 1;
        cv.notify_all();
      }
    });
  }
  ~ModAhead() {
    {
      std::lock_guard<std::mutex> lk(mu);
      stop = true;
    }
    cv.notify_all();
    th.join();
  }
  bool take(H3Time t, ModH& out) {  // waits for one that is on its way; false: not planned, or handed out before
    std::unique_lock<std::mutex> lk(mu);
    const size_t at = std::find(todo.begin(), todo.end(), t) - todo.begin();
    if (at == todo.size()) return false;
    cv.wait(lk, [&] {
      if (made > at) return true;
      if (ready.size() >= 6) {  // the thread waits for room, all taken by steps that were passed over
        ready.clear();
        cv.notify_all();
      }
      return false;
    });
    auto it = ready.find(t);
    if (it == ready.end()) return false;
    out = std::move(it->second);
    ready.erase(it);
    cv.notify_all();
    return true;
  }
};

void H3DiT::plan_mods(const std::vector<H3Time>& ts, const std::vector<H3Control*>& nets) {
  ahead_.reset();
  if (nets != nets_) mods_.clear(), full_ahead_.clear(), nets_ = nets;
  std::vector<H3Time> todo;
  for (H3Time x : ts) {
    const H3Time t = key(x.first, x.second);
    if (!mods_.count(t) && !full_ahead_.count(t) && std::find(todo.begin(), todo.end(), t) == todo.end()) todo.push_back(t);
  }
  if (!curve_) {  // (26 GB of projections: read once for all of a job's steps, not at each of them)
    if (todo.empty()) return;
    full_ahead_.clear();
    compute_mods_full(todo, &full_ahead_);
    return;
  }
  if (!todo.empty()) ahead_ = std::make_shared<ModAhead>(*this, std::move(todo));
}

// the time embedder (fp32): sinusoid cos | sin of t in [0, 1], 10000^(-i/128); proj_in, SiLU, proj_out; SiLU behind the sum of the two times' (the AdaLN projections' first)
std::vector<float> H3DiT::embed_times(const std::vector<H3Time>& ts) const {
  const SafeTensors& st = *st_;
  const std::string& P = P_prefix_;
  struct Net { std::vector<float> w1, b1, w2, b2; };
  auto net = [&](const std::string& n, bool lora) {
    Net e;
    e.b1 = st.to_f32(P + n + ".proj_in.bias"), e.b2 = st.to_f32(P + n + ".proj_out.bias");
    const int h = (int)e.b1.size(), E = (int)e.b2.size();
    if (lora) e.w1 = host(n + ".proj_in.weight", h, 256), e.w2 = host(n + ".proj_out.weight", E, h);
    else e.w1 = st.to_f32(P + n + ".proj_in.weight"), e.w2 = st.to_f32(P + n + ".proj_out.weight");
    return e;
  };
  auto run = [](const Net& n, float t) {
    const int Fq = 256, Hh = (int)n.b1.size(), E = (int)n.b2.size();
    std::vector<float> emb(Fq), h(Hh), o(E);
    for (int k = 0; k < Fq / 2; k++) {
      const float fr = std::exp(-std::log(10000.f) * (float)k / (float)(Fq / 2));
      const float a = t * fr;
      emb[k] = std::cos(a);
      emb[Fq / 2 + k] = std::sin(a);
    }
    for (int j = 0; j < Hh; j++) {
      double s = n.b1[j];
      for (int k = 0; k < Fq; k++) s += (double)n.w1[(size_t)j * Fq + k] * emb[k];
      const float v = (float)s;
      h[j] = v / (1.f + std::exp(-v));
    }
    for (int j = 0; j < E; j++) {
      double s = n.b2[j];
      for (int k = 0; k < Hh; k++) s += (double)n.w2[(size_t)j * Hh + k] * h[k];
      o[j] = (float)s;
    }
    return o;
  };
  const Net a = net("time_embedder", true);
  Net b;
  if (two_ == Interval) b = net("r_time_embedder", false);
  if (two_ == Endpoint) {
    if (loras_.endpoint().on) {  // a copy of the embedder as the file has it, with its own changes
      b = net("time_embedder", false);
      loras_.endpoint_weights(b.w1, b.w2);
    } else {
      b = net("endpoint_time_embedder", false);
    }
  }
  std::vector<float> x;
  for (const H3Time& t : ts) {
    std::vector<float> e = run(a, t.first);
    if (two_ != One) {
      const std::vector<float> r = run(b, two_ == Interval ? t.second - t.first : t.second);
      for (size_t i = 0; i < e.size(); i++) e[i] = two_ == Interval ? e[i] + r[i] : e[i] + gate_ * (r[i] - e[i]);
    }
    for (float v : e) x.push_back(v / (1.f + std::exp(-v)));
  }
  return x;
}

// dst[t][off ..] = x[t] W^T + b of linear `name` [N, E], in fp32 where the file has it in 16 bits or more: the makers' input is bf16, but a LoRA's change of it is smaller than
// that rounding's
void h3_project(const SafeTensors& st, const std::string& name, int N, const DBuf& x, int E, int nt, std::vector<std::vector<float>>& dst, size_t off, const H3Loras* loras, const std::string& own) {
  const TInfo* wt = st.find(name + ".weight");
  DBuf o((size_t)nt * N * 4);
  std::vector<float> bias = st.has(name + ".bias") ? st.to_f32(name + ".bias") : std::vector<float>(N, 0.f);
  if ((int)bias.size() != N) FAIL("%s: unexpected AdaLN shape", name.c_str());
  if (loras && loras->changes_host(own + ".bias")) loras->host(own + ".bias", bias, N, 1);
  const bool wide = wt && (wt->dt == DT::BF16 || wt->dt == DT::F16 || wt->dt == DT::F32) && !st.is_gguf() && !st.adapters(name);
  if (wide) {
    if (wt->shape.size() != 2 || wt->shape[0] != N || wt->shape[1] != E) FAIL("%s: unexpected AdaLN shape", name.c_str());
    const DBuf w = wt->dt == DT::BF16 ? st.upload_bf16(name + ".weight") : st.upload_f32(name + ".weight");
    const int R = 8064;  // rows at a time
    DBuf f(wt->dt == DT::BF16 ? (size_t)std::min(R, N) * E * 4 : 16);
    for (int r = 0; r < N; r += R) {
      const int n = std::min(R, N - r);
      const float* p = w.as<float>() + (size_t)r * E;
      if (wt->dt == DT::BF16) {
        kern::bf16_to_f32(w.as<bf16_t>() + (size_t)r * E, f.as<float>(), (int64_t)n * E, st_main());
        p = f.as<float>();
      }
      kern::gemm_f32(x.as<float>(), E, p, E, nullptr, o.as<float>() + r, N, nt, n, E, false, st_main());
    }
    sync();
  } else {
    Linear a = load_linear(st, name, WConv{WT::BF16}, false);
    if (a.N != N || a.K != E) FAIL("%s: unexpected AdaLN shape", name.c_str());
    DBuf b((size_t)nt * E * 2);
    kern::f32_to_bf16(x.as<float>(), b.as<bf16_t>(), (int64_t)nt * E, st_main());
    kern::GemmOut go;
    go.out = o.get(); go.ldo = N; go.mode = kern::OutMode::StoreF32;
    small_fwd(a, b.as<bf16_t>(), E, nt, go);
    sync();
  }
  std::vector<float> h = download<float>(o.get(), (size_t)nt * N);
  if (loras)
    for (const H3Loras::Low& p : loras->ada(own)) {  // + x A^T B^T
      if (p.K != E || p.N != N) FAIL("%s: a LoRA of %d x %d", name.c_str(), p.N, p.K);
      const DBuf a = upload(p.a, false), b = upload(p.b, false);
      DBuf y((size_t)nt * p.r * 4);
      kern::gemm_f32(x.as<float>(), E, a.as<float>(), E, nullptr, y.as<float>(), p.r, nt, p.r, E, false, st_main());
      kern::gemm_f32(y.as<float>(), p.r, b.as<float>(), p.r, nullptr, o.as<float>(), N, nt, N, p.r, false, st_main());
      const std::vector<float> d = download<float>(o.get(), h.size());
      for (size_t i = 0; i < h.size(); i++) h[i] += d[i];
    }
  for (int t = 0; t < nt; t++)
    for (int j = 0; j < N; j++) dst[t][off + j] = h[(size_t)t * N + j] + bias[j];
}

void H3DiT::compute_mods_full(const std::vector<H3Time>& ts, std::map<H3Time, ModH>* to) {
  Timer tm;
  const SafeTensors& st = *st_;
  const std::string& P = P_prefix_;
  const int nt = (int)ts.size();
  const std::vector<float> x = embed_times(ts);
  const int E = (int)(x.size() / nt);
  const DBuf dx = upload(x, false);
  std::vector<std::vector<float>> raw(nt, std::vector<float>((size_t)L_ * ADA)), fin(nt, std::vector<float>(2 * D));
  for (int l = 0; l < L_; l++) {
    const std::string own = strf("blocks.%d.adaln_proj.linear", l);
    if (st.has(P + own + "_1.weight")) {  // H3-Tiny's: two layers, biases on both
      const int r = (int)st.info(P + own + "_1.weight").shape[0];
      std::vector<std::vector<float>> mid(nt, std::vector<float>(r));
      h3_project(st, P + own + "_1", r, dx, E, nt, mid, 0, nullptr, own + "_1");
      std::vector<float> m;
      for (auto& v : mid) m.insert(m.end(), v.begin(), v.end());
      h3_project(st, P + own + "_2", ADA, upload(m, false), r, nt, raw, (size_t)l * ADA, nullptr, own + "_2");
      continue;
    }
    h3_project(st, P + own, ADA, dx, E, nt, raw, (size_t)l * ADA, &loras_, own);
  }
  h3_project(st, P + "final_layer.adaln_proj.linear", 2 * D, dx, E, nt, fin, 0, &loras_, "final_layer.adaln_proj.linear");
  std::map<const H3Control*, std::vector<std::vector<float>>> nets;
  for (const H3Control* n : nets_) {
    auto& v = nets[n];
    v.assign(nt, std::vector<float>((size_t)n->ada().L * ADA));
    n->project(dx, E, nt, v);
  }
  for (int i = 0; i < nt; i++) {
    ModH h;
    auto fold = [&](const H3Ada& a, const std::vector<float>& r, std::vector<float>& o) {
      o.resize((size_t)a.L * ADA);
      for (int l = 0; l < a.L; l++) fold_block(a, l, r.data() + (size_t)l * ADA, o.data() + (size_t)l * ADA);
    };
    fold(ada_, raw[i], h.blk);
    for (auto& [n, v] : nets) fold(n->ada(), v[i], h.net[n]);
    h.fin = fold_final(fin[i]);
    if (to) (*to)[ts[i]] = std::move(h);
    else put_mods(ts[i], h);
  }
  LOGI("H3 DiT: AdaLN of %d timestep(s) precomputed from the full projections in %.0f ms", nt, tm.ms());
}

void H3DiT::ensure_mods(const std::vector<H3Time>& ts) {
  std::vector<H3Time> miss;
  for (H3Time t : ts)
    if (!mods_.count(t) && std::find(miss.begin(), miss.end(), t) == miss.end()) miss.push_back(t);
  if (miss.empty()) return;
  const bool all = std::all_of(miss.begin(), miss.end(), [&](H3Time t) { return full_ahead_.count(t); });
  if (curve_ || all) {
    if (mods_.size() + miss.size() > 24) {  // keep the cache small (19 MB per timestep)
      const std::set<H3Time> keep(ts.begin(), ts.end());
      for (auto it = mods_.begin(); it != mods_.end();) it = keep.count(it->first) ? std::next(it) : mods_.erase(it);
    }
    if (!curve_) {
      for (H3Time t : miss) put_mods(t, full_ahead_.at(t));
      return;
    }
    for (H3Time t : miss) {
      ModH h;
      if (!ahead_ || !ahead_->take(t, h)) h = mods_curve(t);
      put_mods(t, h);
    }
  } else {
    LOGW("H3 DiT: %zu timestep(s) outside the precomputed AdaLN table, reading the full projections", miss.size());
    compute_mods_full(miss);
  }
}

// ---------------- text ----------------
void H3DiT::load_tblock(int i, TBlock& B) {
  const SafeTensors& st = *st_;
  const std::string b = P_prefix_ + strf("token_refiner.blocks.%d.", i);
  const WConv keep{WT::BF16};
  RowPlace qkv_place;
  if (inter_) {  // interleaved per head -> stacked (no RoPE in the refiner: head dims stay)
    std::vector<int> idx(3 * INNER);
    for (int r = 0; r < 3 * INNER; r++) idx[r] = ((r % INNER) / HD) * 3 * HD + (r / INNER) * HD + r % HD;
    qkv_place = place_gather(idx);
  }
  B.qkv = load_linear_placed(st, h3_parts(st, b + "attn.qkv_proj"), keep, false, qkv_place);
  B.out = load_linear(st, b + "attn.out_proj", keep, false);
  RowPlace glu;
  glu.kind = RowPlace::Swiglu;
  B.gate_up = load_linear_placed(st, h3_parts(st, b + "mlp.fc1"), keep, false, glu);
  B.down = load_linear(st, b + "mlp.fc2", keep, false);
  loras_.small_tail(b + "attn.qkv_proj", B.qkv);
  loras_.small_tail(b + "attn.out_proj", B.out);
  loras_.small_tail(b + "mlp.fc2", B.down);
  std::vector<int> pair(B.gate_up.N);
  for (int j = 0; j < B.gate_up.N; j++) pair[glu_row(B.gate_up, RowPlace::Swiglu, j)] = j;
  loras_.small_tail(b + "mlp.fc1", B.gate_up, pair);
  auto norm = [&](const char* n, int k) { return upload(host(strf("token_refiner.blocks.%d.%s.weight", i, n), 1, k), false); };
  B.n1 = norm("norm1", D);
  B.n2 = norm("norm2", D);
  B.qn = norm("attn.q_norm", HD);
  B.kn = norm("attn.k_norm", HD);
}

void H3DiT::refine(DBuf& t, int L) {
  QAct qa;
  const int lpad = (L + 63) / 64 * 64;
  DBuf qkv((size_t)L * 3 * INNER * 2), q((size_t)L * INNER * 2), k((size_t)L * INNER * 2), vr((size_t)L * INNER * 2),
      vt((size_t)INNER * lpad * 2), o((size_t)L * INNER * 2), h((size_t)L * F_ * 2);
  vt.zero();
  for (int i = 0; st_->has(P_prefix_ + strf("token_refiner.blocks.%d.norm1.weight", i)); i++) {
    TBlock B;
    load_tblock(i, B);
    DBuf ls;
    quant_act(qa, t.get(), D, L, D, kern::Pro::RMSNormW, B.n1.as<float>(), EPS, B.qkv, WT::BF16, B.qkv.has_lora());
    kern::GemmOut go;
    go.out = qkv.get(); go.ldo = 3 * INNER; go.mode = kern::OutMode::StoreBF16;
    with_tail(B.qkv, qa, L, go);
    kern::QKVArgs qk;
    qk.qkv = qkv.as<bf16_t>(); qk.ld = 3 * INNER; qk.M = L; qk.Hq = H; qk.Hk = H; qk.D = HD;
    qk.qw = B.qn.as<float>(); qk.kw = B.kn.as<float>(); qk.eps = EPS; qk.cs = nullptr; qk.rope_half = 1;
    qk.q = q.as<bf16_t>(); qk.ldq = INNER; qk.k = k.as<bf16_t>(); qk.ldk = INNER; qk.v = vr.as<bf16_t>(); qk.ldv = INNER;
    kern::qkv_norm_rope(qk, st_main());
    kern::transpose_bf16(vr.as<bf16_t>(), L, INNER, INNER, vt.as<bf16_t>(), lpad, st_main());
    kern::AttnArgs at;
    at.q = q.as<bf16_t>(); at.q_ts = INNER; at.q_hs = HD;
    at.ka = k.as<bf16_t>(); at.va = vt.as<bf16_t>(); at.a_ts = INNER; at.a_hs = HD; at.lenA = L;
    at.a_vhs = (int64_t)HD * lpad; at.a_vds = lpad;
    at.kb = at.ka; at.vb = at.va; at.b_ts = INNER; at.b_hs = HD; at.lenB = 0; at.b_vhs = at.a_vhs; at.b_vds = at.a_vds;
    at.v_trans = true;
    at.o = o.as<bf16_t>(); at.o_ts = INNER; at.o_hs = HD;
    at.Mq = L; at.heads = H; at.heads_per_kv = 1; at.d = HD; at.scale = 1.f / sqrtf((float)HD);
    rt::attention(at, st_main());
    quant_act(qa, o.get(), INNER, L, INNER, kern::Pro::BF16, nullptr, 0.f, B.out, WT::BF16, B.out.has_lora());
    go.out = t.get(); go.ldo = D; go.mode = kern::OutMode::AddF32;
    with_tail(B.out, qa, L, go);
    quant_act(qa, t.get(), D, L, D, kern::Pro::RMSNormW, B.n2.as<float>(), EPS, B.gate_up, WT::BF16, B.gate_up.has_lora());
    linear_glu(B.gate_up, qa, h.get(), F_, false, kern::Glu::Silu, lora_extra(B.gate_up, qa.xbp, qa.ldb, L, ls));
    quant_act(qa, h.get(), F_, L, F_, kern::Pro::BF16, nullptr, 0.f, B.down, WT::BF16, B.down.has_lora());
    go.out = t.get(); go.ldo = D; go.mode = kern::OutMode::AddF32;
    with_tail(B.down, qa, L, go);
    sync();
  }
}

void H3DiT::prepare_text(const float* txt, int L, DBuf& out) {
  if (!loaded_) FAIL("H3 DiT not loaded");
  if (L < 1) FAIL("empty conditioning");
  if (!cond_proj.w) {
    cond_proj = load_linear(*st_, P_prefix_ + "condition_proj", WConv{WT::BF16});
    loras_.small_tail(P_prefix_ + "condition_proj", cond_proj);
  }
  if (cond_proj.K != TXT) FAIL("H3 condition_proj expects %d inputs", cond_proj.K);
  DBuf tb((size_t)L * TXT * 2);
  kern::f32_to_bf16(txt, tb.as<bf16_t>(), (int64_t)L * TXT, st_main());
  out = DBuf((size_t)L * D * 4, false);
  kern::GemmOut o;
  o.out = out.get(); o.ldo = D; o.mode = kern::OutMode::StoreF32;
  small_fwd(cond_proj, tb.as<bf16_t>(), TXT, L, o);
  refine(out, L);
  DBuf fw = upload(host("token_refiner.final_norm.weight", 1, D), false);
  kern::rmsnorm_ab_f32(out.as<float>(), D, L, D, fw.as<float>(), nullptr, EPS, out.as<float>(), D, st_main());
  sync();
}

// ---------------- blocks ----------------
// rows of the attention's queries and outputs at a time: whole passes up to kWhole rows, longer ones (2K) in parts, whose outputs (14 KB a row) need not all be there at once
constexpr int kWhole = 65536, kPart = 16384, kFfn = 8192;
static int part_rows(int M) {
  static const int part = getenv("KORAT_H3_PART") ? atoi(getenv("KORAT_H3_PART")) : 0;  // tests: parts of so many rows whatever the pass
  return part ? std::min(M, part) : M <= kWhole ? M : kPart;
}

struct H3DiT::Work {
  int M = 0, part = 0, ffn = 0, mpad = 0;
  bool a8 = false;
  int64_t hld = 0;
  DBuf q, o, h, ls;  // ls: a LoRA's x A^T
  DBuf mid;          // what lies between the two products of a linear that is two
  const WordRows* words = nullptr;
  DBuf kt, vt, sq, skt;
  void plain_kv() {  // K / V^T as plain matrices: only where the blocks' QKV epilogue cannot write ring tiles
    if (kt) return;
    kt = DBuf((size_t)M * INNER * (a8 ? 1 : 2));
    vt = DBuf((size_t)INNER * mpad * 2);
    if (a8) skt = DBuf((size_t)M * H * 4);
    vt.zero();
  }
};

std::shared_ptr<H3DiT::Work> H3DiT::work(const Block& like, int M, bool attn8) {
  auto w = std::make_shared<Work>();
  w->M = M;
  w->a8 = attn8;
  w->part = part_rows(M);
  w->ffn = std::min(M, kFfn);
  w->mpad = (M + 63) / 64 * 64;
  w->hld = act_ld(like.two[3] ? like.first[3] : like.down, WT::BF16);
  w->q = DBuf((size_t)M * INNER * (attn8 ? 1 : 2));
  w->o = DBuf(act_in_bytes(w->part, INNER));
  w->h = DBuf(act_in_bytes(w->ffn, w->hld));
  if (attn8) w->sq = DBuf((size_t)M * H * 4);
  return w;
}

size_t H3DiT::pass_bytes(int M, WT act, bool attn8, int controls) {
  const size_t part = part_rows(M), ffn = std::min(M, kFfn), one = kern::dt_quantized(act) ? 1 : 2;
  // x, q, K and V^T, the rows as the products read them (behind them the outputs), their copies in 16 bits for a rotation or a LoRA
  size_t n = (size_t)M * ((4 + 2 * (size_t)(1 + controls) - 2) * D + (attn8 ? 1 : 2) * INNER + (attn8 ? 3 : 4) * INNER);
  n += part * (one + 2) * D;
  if (controls) n += (size_t)M * 2 * D;                  // (its stream is fp32 as x is; the first line has half of it)
  n += part * INNER * (2 + one + 2);                     // the attention's outputs
  n += ffn * ((size_t)14336 * (2 + one + 2) + 3 * D);    // the FFN's middle
  return n;
}

void H3DiT::run_block(const Block& B, DBuf& x, int M, const std::vector<Mod>& mods, const float* cs, WT act_, bool a8, Work& w) {
  QAct qa;
  const int F = B.gate_up.N / 2, mpad = w.mpad, FCH = w.ffn, ACH = w.part;
  const int64_t hld = w.hld;
  DBuf &q = w.q, &o = w.o, &h = w.h, &ls = w.ls;
  // the mods' rows in [c0, c0 + cn)
  auto within = [&](int c0, int cn, const std::function<void(const Mod&, int, int)>& f) {
    for (const Mod& s : mods) {
      const int a = std::max(s.r0, c0), b = std::min(s.r0 + s.n, c0 + cn);
      if (a < b) f(s, a - c0, b - a);
    }
  };
  // fp16 activations stop at the FFN output: the SwiGLU hidden state of MiniMax-H3-Image reaches the fp16 limit
  // (2048^2: block 39 saturates at 65504, blocks 36 / 43-49 near 30000), while the qkv / out / fc1 inputs stay
  // below ~430 (rotated). fc2 therefore runs on bf16 activations.
  const WT act_dn = act_ == WT::F16 ? WT::BF16 : act_;
  // linear k's activations are those of its first product, where it is two; then that product, in their place
  const Linear* const own[4] = {&B.qkv, &B.out, &B.gate_up, &B.down};
  auto reads = [&](int k) -> const Linear& { return B.two[k] ? B.first[k] : *own[k]; };
  auto halfway = [&](int k, int rows, WT act) {
    if (!B.two[k]) return;
    const Linear &f = B.first[k], &l = *own[k];
    const int64_t ld = act_ld(l, WT::BF16);
    if (const size_t n = (size_t)rows * ld * 2; w.mid.size() < n) w.mid = DBuf(n);
    kern::GemmOut o;
    o.out = w.mid.get(); o.ldo = ld; o.mode = kern::OutMode::StoreBF16;
    linear(f, qa, o);
    quant_act(qa, w.mid.get(), ld, rows, l.K, kern::Pro::BF16, nullptr, 0.f, l, act);
  };
  // (a long pass projects its rows in parts as well: their activations, and a LoRA's, need not all be there at once)
  const int QCH = ACH < M ? std::max(64, ACH / 64 * 64) : M;
  auto project = [&](int c0) {
    const int cn = std::min(QCH, M - c0);
    g_prof.begin("n1");
    {
      QuantBatch qb;
      within(c0, cn, [&](const Mod& s, int r0, int n) {
        quant_act_seg(qa, x.as<float>() + (size_t)c0 * D, D, cn, D, r0, n, kern::Pro::RMSNormAB, s.at(0), s.at(1), EPS, reads(0), act_, B.qkv.has_lora());
      });
    }
    halfway(0, cn, act_);
    g_prof.end();
    return lora_extra(B.qkv, qa.xbp, qa.ldb, cn, ls);
  };
  GemmExtra ex = project(0);
  kern::AttnArgs at;
  at.q = q.as<bf16_t>(); at.q_ts = INNER; at.q_hs = HD;
  at.v_trans = true;
  at.a_ts = INNER; at.a_hs = HD; at.lenA = M;
  at.a_vhs = (int64_t)HD * mpad; at.a_vds = mpad;
  at.b_ts = INNER; at.b_hs = HD; at.lenB = 0; at.b_vhs = at.a_vhs; at.b_vds = at.a_vds;
  if (a8) { at.qk8 = true; at.q8 = q.as<int8_t>(); at.sq = w.sq.as<float>(); at.kv_heads = H; }
  const kern::Layout fo = act_in_layout(reads(1), act_, WT::BF16, B.out.has_lora());
  attn_out(at, o, INNER, HD, 0, fo);
  at.Mq = M; at.heads = H; at.heads_per_kv = 1; at.d = HD; at.scale = 1.f / sqrtf((float)HD);
  kern::QKVEpi qe;
  qe.H = H; qe.qw = B.qn.as<float>(); qe.kw = B.kn.as<float>(); qe.eps = EPS; qe.cs = cs;
  if (a8) { qe.q8 = q.as<int8_t>(); qe.sq = w.sq.as<float>(); }
  else qe.q = q.as<bf16_t>();
  qe.ldq = INNER; qe.ldk = INNER;
  qe.vt_hs = (int64_t)HD * mpad; qe.vt_ds = mpad;
  const std::vector<RowRun> calls{{0, M, false}};
  RingTiles rt_tiles;
  rt_tiles.plan(at, calls, qkv_gemm_fuses(B.qkv, qa, qa.M, ex));
  if (rt_tiles.ring < 0) {
    w.plain_kv();
    at.ka = w.kt.as<bf16_t>(); at.va = w.vt.as<bf16_t>(); at.kb = at.ka; at.vb = at.va;
    if (a8) { at.ka8 = w.kt.as<int8_t>(); at.ska = w.skt.as<float>(); at.kb8 = at.ka8; at.skb = at.ska; }
    qe.vt = w.vt.as<bf16_t>();
    if (a8) { qe.k8 = w.kt.as<int8_t>(); qe.sk = w.skt.as<float>(); }
    else qe.k = w.kt.as<bf16_t>();
  }
  rt_tiles.route(qe, calls);
  for (int c0 = 0; c0 < M; c0 += QCH) {
    kern::QKVEpi e = qe;
    if (c0) {
      ex = project(c0);
      e.cs += (size_t)c0 * HD;
      if (e.q) e.q += (size_t)c0 * e.ldq;
      if (e.k) e.k += (size_t)c0 * e.ldk;
      if (e.q8) e.q8 += (size_t)c0 * e.ldq, e.sq += (size_t)c0 * H;
      if (e.k8) e.k8 += (size_t)c0 * e.ldk, e.sk += (size_t)c0 * H;
      if (e.vt) e.vt += c0;
      if (e.tiles) e.ring_r0 += c0;
    }
    g_prof.begin("qkv");
    linear_qkv(B.qkv, qa, e, ex);
    g_prof.end();
  }
  bool turned = false;
  auto attend = [&](const kern::AttnArgs& a, int c0) {
    if (!w.words) return rt_tiles.attend(a, 0);
    attend_weighed(*w.words, rt_tiles, a, c0, turned, [&](kern::AttnArgs& p, int r) { attn_out(p, o, INNER, HD, r, fo); }, w.vt.as<bf16_t>());
  };
  for (int c0 = 0; c0 < M; c0 += ACH) {
    const int cn = std::min(ACH, M - c0);
    g_prof.begin("attn");
    if (cn == M) {
      attend(at, 0);
    } else {  // (this part's queries; its outputs from the buffer's first row on)
      kern::AttnArgs a = at;
      if (a8) a.q8 = q.as<int8_t>() + (size_t)c0 * INNER, a.sq = w.sq.as<float>() + (size_t)c0 * H, a.q = (const bf16_t*)a.q8;
      else a.q = q.as<bf16_t>() + (size_t)c0 * INNER;
      a.Mq = cn;
      attend(a, c0);
    }
    g_prof.end();
    g_prof.begin("oq");
    quant_act(qa, o.get(), INNER, cn, INNER, kern::Pro::BF16, nullptr, 0.f, reads(1), act_, B.out.has_lora(), fo);
    halfway(1, cn, act_);
    ex = lora_extra(B.out, qa.xbp, qa.ldb, cn, ls);
    g_prof.end();
    kern::GemmOut go;
    g_prof.begin("out");
    go.ldo = D; go.mode = kern::OutMode::ResidGateF32;
    {
      std::vector<RowSet> rows;
      within(c0, cn, [&](const Mod& s, int r0, int n) { rows.push_back({&B.out, &qa, r0, n, s.at(2), nullptr, nullptr, ex ? &ex : nullptr}); });
      go.out = x.as<float>() + (size_t)c0 * D;
      linear_sets(std::move(rows), go);
    }
    g_prof.end();
  }
  // FFN in row chunks: the [rows, 14336] hidden state of a 38k-row video sequence would take > 1 GB
  kern::GemmOut go;
  go.ldo = D; go.mode = kern::OutMode::ResidGateF32;
  const bool h16 = act_for(reads(3).wt, act_dn) == WT::F16;
  const kern::Layout fh = act_in_layout(reads(3), act_dn, h16 ? WT::F16 : WT::BF16, B.down.has_lora(), &B.gate_up);
  const int64_t hl = fh == kern::Layout::Rows ? hld : F;
  for (int c0 = 0; c0 < M; c0 += FCH) {
    const int cn = std::min(FCH, M - c0);
    g_prof.begin("n2");
    {
      QuantBatch qb;
      within(c0, cn, [&](const Mod& s, int r0, int n) {
        quant_act_seg(qa, x.as<float>() + (size_t)c0 * D, D, cn, D, r0, n, kern::Pro::RMSNormAB, s.at(3), s.at(4), EPS, reads(2), act_, B.gate_up.has_lora());
      });
    }
    halfway(2, cn, act_);
    g_prof.end();
    g_prof.begin("fc1");
    linear_glu(B.gate_up, qa, h.get(), hl, h16, kern::Glu::Silu, lora_extra(B.gate_up, qa.xbp, qa.ldb, cn, ls), fh);
    g_prof.end();
    g_prof.begin("hq");
    quant_act(qa, h.get(), hl, cn, F, h16 ? kern::Pro::F16 : kern::Pro::BF16, nullptr, 0.f, reads(3), act_dn, B.down.has_lora(), fh);
    halfway(3, cn, act_dn);
    ex = lora_extra(B.down, qa.xbp, qa.ldb, cn, ls);
    g_prof.end();
    g_prof.begin("fc2");
    {
      std::vector<RowSet> rows;
      within(c0, cn, [&](const Mod& s, int r0, int n) { rows.push_back({&B.down, &qa, r0, n, s.at(5), nullptr, nullptr, ex ? &ex : nullptr}); });
      go.out = x.as<float>() + (size_t)c0 * D;
      linear_sets(std::move(rows), go);
    }
    g_prof.end();
  }
}

struct H3DiT::Side {
  H3Control* net;
  float strength;
  DBuf c;        // its stream [M, D] fp32
  int next = 0;  // block
};

void H3DiT::run_blocks(DBuf& x, int M, const std::vector<Seg>& segs, const float* cs, std::vector<Side>& sides, int l0, int l1) {
  if (l1 < 0) l1 = L_;
  const Block* like = &blocks[0];  // (the one whose rows are the longest)
  auto ld = [](const Block& b) { return act_ld(b.two[3] ? b.first[3] : b.down, WT::BF16); };
  for (const Block& b : blocks)
    if (ld(b) > ld(*like)) like = &b;
  const std::shared_ptr<Work> w = work(*like, M, attn8_);
  w->words = words_;
  // KORAT_H3_A16="a-b,c": blocks kept on bf16 activations when the requested activation type is 8-bit
  static const std::vector<bool> a16 = [this] {
    std::vector<bool> v(L_, false);
    if (const char* e = getenv("KORAT_H3_A16")) {
      std::string s = e;
      size_t i = 0;
      while (i < s.size()) {
        size_t j = s.find(',', i);
        if (j == std::string::npos) j = s.size();
        const std::string tok = s.substr(i, j - i);
        const size_t d = tok.find('-');
        const int a = atoi(tok.c_str()), b = d == std::string::npos ? a : atoi(tok.c_str() + d + 1);
        for (int k = std::max(0, a); k <= std::min(L_ - 1, b); k++) v[k] = true;
        i = j + 1;
      }
    }
    return v;
  }();
  for (int l = l0; l < l1; l++) {
    acquire(l);
    if (away_on_) tails_in(l);
    std::vector<Mod> mods;
    for (auto& s : segs) mods.push_back({s.r0, s.n, s.m->blk.as<float>() + ((size_t)l * 3 + s.tag) * 6 * D});
    run_block(blocks[l], x, M, mods, cs, (l < (int)a16.size() && a16[l] && kern::dt_quantized(act_[l])) ? WT::BF16 : act_[l], attn8_, *w);
    if (away_on_) each_tail(blocks[l], [](LoraPart& p) { p.a.reset(), p.b.reset(); });
    release(l);
    for (Side& c : sides) {  // a control network's block, and what it has to say to these rows (all but the sound's)
      if (c.next >= c.net->count() || c.net->place(c.next) != l) continue;
      const int k = c.next++;
      mods.clear();
      std::vector<std::pair<int, int>> to;
      for (auto& s : segs) {
        mods.push_back({s.r0, s.n, s.m->net.at(c.net).as<float>() + ((size_t)k * 3 + s.tag) * 6 * D});
        if (s.tag == 2 && !c.net->with_sound()) continue;
        if (!to.empty() && to.back().first + to.back().second == s.r0) to.back().second += s.n;
        else to.push_back({s.r0, s.n});
      }
      c.net->step(k, c.c, x, M, mods, to, cs, act_.one, attn8_, *w, c.strength);
    }
    static const char* dd = getenv("KORAT_DUMP_DIR");
    if (dd && (l < 2 || l % 10 == 9 || l == L_ - 1)) {
      auto hx = download<float>(x.get(), (size_t)M * D);
      FILE* fp = fopen(strf("%s/h3_x_l%d.f32", dd, l).c_str(), "wb");
      fwrite(hx.data(), 4, hx.size(), fp);
      fclose(fp);
    }
  }
}

void H3DiT::forward(const H3Packed& p, int head, float* v_video, float* v_audio) {
  if (!loaded_) FAIL("H3 DiT not loaded");
  words_ = p.words ? &p.words : nullptr;
  if (head < 0 || head >= (plan_n_ ? plan_n_ : P_)) FAIL("H3 DiT: output head %d of %d", head, plan_n_ ? plan_n_ : P_);
  int M = p.L;
  std::vector<H3Time> ts = {key(p.t_text, p.r_text)};
  for (auto& s : p.segs) {
    if (s.kind == 1 && !ain_w) FAIL("this H3 checkpoint has no audio stream");
    M += s.n;
    ts.push_back(key(s.t, s.r));
  }
  {
    std::vector<H3Control*> nets;
    for (const H3ControlRun& c : p.controls)
      if (std::find(nets.begin(), nets.end(), c.net) == nets.end()) nets.push_back(c.net);
    for (H3Control* n : nets)
      if (std::find(nets_.begin(), nets_.end(), n) == nets_.end()) {  // (one the job did not plan with)
        ahead_.reset();
        mods_.clear(), full_ahead_.clear();
        nets_ = nets;
        break;
      }
  }
  ensure_mods(ts);
  DBuf x((size_t)M * D * 4);
  if (p.L > 0) HIP_CHECK(hipMemcpyAsync(x.get(), p.txt, (size_t)p.L * D * 4, hipMemcpyDeviceToDevice, st_main()));
  std::vector<Seg> segs;
  {  // text rows: one segment per run of equal tags
    const ModT* m = &mods_.at(ts[0]);
    int r0 = 0;
    for (int i = 1; i <= p.L; i++) {
      const int tg0 = p.txt_tags.empty() ? 1 : p.txt_tags[r0];
      if (i == p.L || (p.txt_tags.empty() ? 1 : p.txt_tags[i]) != tg0) {
        segs.push_back({r0, i - r0, tg0, m});
        r0 = i;
      }
    }
  }
  int row = p.L;
  std::vector<H3Control::Rows> pictures;  // the packed rows of video and pictures: made (their place among the rows made) or given (-1)
  int made = 0;
  for (auto& s : p.segs) {
    const bool au = s.kind == 1;
    kern::gemm_f32(s.rows, au ? AIN : VIN, (au ? ain_w : vin_w).as<float>(), au ? AIN : VIN, (au ? ain_b : vin_b).as<float>(),
                   x.as<float>() + (size_t)row * D, D, s.n, D, au ? AIN : VIN, false, st_main());
    segs.push_back({row, s.n, au ? 2 : 0, &mods_.at(key(s.t, s.r))});
    if (!au) pictures.push_back({row, s.n, s.target ? made : -1});
    if (!au && s.target) made += s.n;
    row += s.n;
  }
  if (getenv("KORAT_H3_GRID")) {  // tests: whole numbers in, so that nothing rounds
    std::vector<float> v = download<float>(x.get(), (size_t)M * D);
    for (float& f : v) f = std::clamp(std::nearbyint(f), -9.f, 9.f);
    h2d(x.get(), v.data(), v.size() * 4);
  }
  if (static const char* dd = getenv("KORAT_DUMP_DIR"); dd) {
    const std::vector<float> v = download<float>(x.get(), (size_t)M * D);
    std::ofstream(strf("%s/h3_x_in.f32", dd), std::ios::binary).write((const char*)v.data(), (std::streamsize)v.size() * 4);
  }
  std::vector<Side> sides;
  for (const H3ControlRun& c : p.controls)
    if (c.strength != 0.f) sides.push_back({c.net, c.strength, c.net->begin(x, M, pictures, c.rows)});
  if (p.cache && p.cache->enabled()) {
    // decision rows: the target image / video latents (else the first target segment)
    int t0 = p.L, T = 0, r = p.L;
    for (auto& s : p.segs) {
      if (s.target && (T == 0 || s.kind == 0)) { t0 = r; T = s.n; if (s.kind == 0) break; }
      r += s.n;
    }
    std::vector<CacheRows> cr = {{p.cache, p.pass, 0, M, t0, T}};
    run_cached(x, D, L_, cr, [&](int l0, int l1, const std::vector<int>*) { run_blocks(x, M, segs, p.cs, sides, l0, l1); });
  } else {
    run_blocks(x, M, segs, p.cs, sides);
  }
  sides.clear();
  g_prof.report(strf("H3 forward M=%d", M).c_str());
  // modulated final norm + fp32 head of the target rows
  row = p.L;
  size_t ov = 0, oa = 0;
  for (auto& s : p.segs) {
    if (s.target) {
      const bool au = s.kind == 1;
      const ModT& m = mods_.at(key(s.t, s.r));
      const int N = au ? AIN : VIN, C = s.n <= kWhole ? s.n : kPart;
      DBuf y((size_t)C * D * 4);
      const DBuf& hw = au ? ahead_w : vhead_w;
      const DBuf& hb = au ? ahead_b : vhead_b;
      float* out = au ? v_audio + oa : v_video + ov;
      for (int c0 = 0; c0 < s.n; c0 += C) {
        const int cn = std::min(C, s.n - c0);
        kern::rmsnorm_ab_f32(x.as<float>() + (size_t)(row + c0) * D, D, cn, D, m.fin.as<float>(), m.fin.as<float>() + D, EPS,
                             y.as<float>(), D, st_main());
        kern::gemm_f32(y.as<float>(), D, hw.as<float>() + (size_t)head * N * D, D, hb.as<float>() + (size_t)head * N, out + (size_t)c0 * N, N,
                       cn, N, D, false, st_main());
      }
      (au ? oa : ov) += (size_t)s.n * N;
    }
    row += s.n;
  }
}

}  // namespace korat
