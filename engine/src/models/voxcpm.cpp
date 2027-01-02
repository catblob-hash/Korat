#include "models/voxcpm.h"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <deque>
#include <filesystem>
#include <fstream>
#include <nlohmann/json.hpp>
#include "core/common.h"
#include "core/gguf_speech.h"
#include "pipeline/torch_rng.h"
#include "runtime/datapath/shape.h"
#include "runtime/ops.h"
#include "runtime/sched/layout.h"
#include "runtime/seg.h"

namespace korat {

using json = nlohmann::json;

namespace {
constexpr int kEncSlots = 64;                        // patches of a pass of the encoder
constexpr int kMu = 2, kCond = kMu + 2 * VoxCpm::kMaxSeqs;  // rows of the flow's table: its input's bias, zeros, the states, the patches before, the times
// Sequences whose flow runs in one pass. The decode kernel's units hold 64 rows, a sequence is 22: up to two are its stages. More go through together as
// launches of the tile GEMMs, which read the weights once for all of them (official size, bf16, 8 sequences, a patch: 36.8 ms two by two, 19.3 all at once).
// KORAT_VOX_GROUP: that many
int group_of(int n) {
  static const int e = getenv("KORAT_VOX_GROUP") ? atoi(getenv("KORAT_VOX_GROUP")) : 0;
  return e > 0 ? std::min(e, n) : n;
}
struct Blob {  // small arrays, one copy to the device
  std::vector<uint8_t> h;
  size_t put(const void* d, size_t b) {
    const size_t o = h.size();
    h.resize((o + b + 63) / 64 * 64);
    if (b) memcpy(h.data() + o, d, b);
    return o;
  }
  template <class T> size_t put(const std::vector<T>& v) { return put(v.data(), v.size() * sizeof(T)); }
};
void sum(const float* add, int rows, const int* which, float* y, int64_t ldy, int M, int W, const bf16_t* t = nullptr, const int* off = nullptr, const int* codes = nullptr) {
  kern::SumRows s;
  if (t) s.t = t, s.off = off, s.codes = codes, s.ldc = 1, s.books = 1;
  s.add = add; s.addi = which; s.y = y; s.ldy = ldy; s.n = M; s.H = W;
  if (!rt::seg_sum_rows(s, rows, M)) kern::sum_rows(s, st_main());
}
void act(const float* x, int64_t ldx, const float* b, int M, int N, bf16_t* y, int64_t ldy, kern::Act fn = kern::Act::None, float levels = 0.f) {
  kern::ActRows a;
  a.x = x; a.ldx = ldx; a.b = b; a.fn = fn; a.M = M; a.N = N; a.y = y; a.ldy = ldy; a.levels = levels;
  if (!rt::seg_act_rows(a)) kern::act_rows(a, st_main());
}
}  // namespace

bool VoxCpm::is_voxcpm(const SafeTensors& st) {
  // (llama.cpp's language model file alone: the rest is in its mmproj)
  return st.has("base_lm.embed_tokens.weight") && ((st.has("residual_lm.norm.weight") && st.has("feat_decoder.estimator.in_proj.weight")) || st.has("rope.short_factor"));
}

VoxCpm::Lin VoxCpm::lin_of(const SafeTensors& st, const std::string& name, int pad_n) const {
  RowPlace p;
  p.use = sched::WeightUse::Llm;
  p.dense = true;
  if (pad_n) p.to_n = pad_n;
  Lin L;
  L.l = load_linear_placed(st, {name}, StagePrec().conv(), st.has(name + ".bias"), p);
  L.K = L.l.K; L.N = L.l.N;
  if (L.l.bias) L.b = std::move(L.l.bias);
  L.l.bias = DBuf();
  return L;
}

void VoxCpm::load(const std::string& path, const StagePrec& prec, const std::vector<LoraSpec>& loras, const std::vector<std::string>& more) {
  unload();
  Timer t;
  const auto own = std::make_shared<SafeTensors>(path);
  st_ = own;
  const SafeTensors& st = *st_;
  if (!is_voxcpm(st)) FAIL("%s is not VoxCPM", path.c_str());
  for (const std::string& m : more) own->overlay(m, [&](const std::string& n) { return st.has(n) ? std::string() : n; });
  if (!st.has("residual_lm.norm.weight") || !st.has("feat_decoder.estimator.in_proj.weight"))
    FAIL("%s holds the language model of VoxCPM only: the file with the rest of it (mmproj, Acoustic) belongs beside it", path.c_str());
  add_speech_loras(*own, loras, {""});
  json j = gguf::voxcpm_config(st);
  if (j.is_null()) {
    const auto cp = std::filesystem::u8path(path).parent_path() / "config.json";
    std::ifstream f(cp);
    if (!f) FAIL("VoxCPM needs the config.json of its folder: %s is not there", cp.u8string().c_str());
    j = json::parse(f);
  }
  const json& k = j.at("lm_config");
  two_ = st.has("fusion_concat_proj.weight");
  if (k.value("use_mup", false)) FAIL("VoxCPM2: scaled residuals (use_mup) are not supported");
  P_ = j.value("patch_size", 4); D_ = j.value("feat_dim", 64);
  levels_ = (float)j.value("scalar_quantization_scale", 9);
  auto cfg = [&](const json* own, int layers, bool rope) {
    PlainNet::Cfg c;
    c.H = own ? own->at("hidden_dim").get<int>() : k.at("hidden_size").get<int>();
    c.ffn = own ? own->at("ffn_dim").get<int>() : k.at("intermediate_size").get<int>();
    c.heads = own ? own->at("num_heads").get<int>() : k.at("num_attention_heads").get<int>();
    c.kv_heads = k.at("num_key_value_heads");
    const json& o = own ? *own : k;
    c.D = o.contains("kv_channels") && !o["kv_channels"].is_null() ? o["kv_channels"].get<int>() : c.H / c.heads;
    c.layers = layers;
    c.eps = k.value("rms_norm_eps", 1e-6f);
    c.theta = k.value("rope_theta", 1e4);
    c.qk_norm = false;
    if (rope) {
      const json& r = k.at("rope_scaling");
      const int most = k.at("max_position_embeddings"), first = r.at("original_max_position_embeddings");
      const std::vector<float> by = r.at(most > first ? "long_factor" : "short_factor").get<std::vector<float>>();
      if ((int)by.size() != c.D / 2) FAIL("VoxCPM2: %zu RoPE factors for heads of %d", by.size(), c.D);
      mscale_ = (float)std::sqrt(1.0 + std::log((double)most / first) / std::log((double)first));
      for (int i = 0; i < c.D / 2; i++) c.inv_freq.push_back((1.f / by[i]) * (1.f / (float)std::pow(c.theta, (double)((float)(2 * i) / (float)c.D))));
    }
    return c;
  };
  const json &e = j.at("encoder_config"), &d = j.at("dit_config");
  base_.load(st, "base_lm.", cfg(nullptr, k.at("num_hidden_layers"), !k.value("no_rope", false)), prec);
  res_.load(st, "residual_lm.", cfg(nullptr, j.value("residual_lm_num_layers", 8), !j.value("residual_lm_no_rope", false)), prec);
  if (j.value("residual_lm_no_rope", false) != two_) FAIL("VoxCPM: a residual model %s positions is not supported here", two_ ? "with" : "without");
  enc_.load(st, "feat_encoder.encoder.", cfg(&e, e.at("num_layers"), true), prec);
  dit_.load(st, "feat_decoder.estimator.decoder.", cfg(&d, d.at("num_layers"), true), prec);
  const std::string est = "feat_decoder.estimator.";
  enc_in_ = lin_of(st, "feat_encoder.in_proj");
  enc_out_ = lin_of(st, "enc_to_lm_proj");
  fsq_in_ = lin_of(st, "fsq_layer.in_proj");
  fsq_out_ = lin_of(st, "fsq_layer.out_proj");
  if (two_) fuse_ = lin_of(st, "fusion_concat_proj");
  mu1_ = lin_of(st, "lm_to_dit_proj");
  mu2_ = lin_of(st, "res_to_dit_proj");
  x_in_ = lin_of(st, est + "in_proj");
  cond_in_ = lin_of(st, est + "cond_proj");
  x_out_ = lin_of(st, est + "out_proj");
  stop1_ = lin_of(st, "stop_proj");
  stop2_ = lin_of(st, "stop_head", 32);
  H_ = base_.cfg().H; W_ = dit_.cfg().H; Q_ = fsq_in_.N;
  const int We = enc_.cfg().H;
  if (!two_) {
    std::vector<float> a = download<float>(mu1_.b.get(), W_);
    const std::vector<float> b = download<float>(mu2_.b.get(), W_);
    for (int i = 0; i < W_; i++) a[i] += b[i];
    mu_bias_ = upload(a);
    // the sum of the two rows, as a product with ones
    const int H = H_;
    std::vector<uint16_t> one((size_t)H * 2 * H, 0);
    for (int i = 0; i < H; i++) one[(size_t)i * 2 * H + i] = one[(size_t)i * 2 * H + H + i] = f2bf(1.f);
    Linear& L = fuse_.l;
    L.N = H; L.K = 2 * H; L.use = sched::WeightUse::Llm;
    const size_t rb = (size_t)L.K * 2;
    L.wl = sched::weight_layout(L.use, WT::BF16, (int64_t)rb, WT::BF16);
    L.w = upload(one, false);
    if (L.wl != kern::Layout::Rows) {
      DBuf g((size_t)kern::lay_bytes(L.wl, H, (int64_t)rb), false);
      datapath::shape_device(g.get(), L.wl, L.w.get(), H, rb, nullptr, st_main());
      sync();
      L.w = std::move(g);
    }
    fuse_.b = upload(std::vector<float>(H, 0.f), false);
    fuse_.K = 2 * H; fuse_.N = H;
  }
  auto shape = [&](const Lin& L, int N, int K, const char* what) {
    if (L.N != N || L.K != K || (&L != &stop2_ && !L.b)) FAIL("%s: %s is %d x %d%s", path.c_str(), what, L.N, L.K, L.b ? "" : " without a bias");
  };
  shape(enc_in_, We, D_, "feat_encoder.in_proj"); shape(enc_out_, H_, We, "enc_to_lm_proj"); shape(fsq_in_, Q_, H_, "fsq_layer.in_proj"); shape(fsq_out_, H_, Q_, "fsq_layer.out_proj");
  shape(fuse_, H_, 2 * H_, "fusion_concat_proj"); shape(mu1_, W_, H_, "lm_to_dit_proj"); shape(mu2_, W_, H_, "res_to_dit_proj"); shape(x_in_, W_, D_, "in_proj");
  shape(cond_in_, W_, D_, "cond_proj"); shape(x_out_, D_, W_, "out_proj"); shape(stop1_, H_, H_, "stop_proj"); shape(stop2_, 32, H_, "stop_head");
  if (P_ * 2 + 3 > kern::KV_PAGE || P_ < 1 || D_ < 32 || (D_ & (D_ - 1))) FAIL("VoxCPM: patches of %d x %d", P_, D_);
  {
    std::vector<float> v = st.to_f32("feat_encoder.special_token");
    if ((int)v.size() != We) FAIL("%s: a first row of %zu for an encoder of %d", path.c_str(), v.size(), We);
    const std::vector<float> b = st.to_f32("feat_encoder.in_proj.bias");
    v.insert(v.end(), b.begin(), b.end());
    enc_table_ = upload(v, false);
  }
  const char* part[4] = {"time_mlp.linear_1", "time_mlp.linear_2", "delta_time_mlp.linear_1", "delta_time_mlp.linear_2"};
  for (int i = 0; i < 4; i++) {
    if (i > 1 && st.is_gguf() && !st.has(est + part[i] + ".weight")) break;  // (llama.cpp's file: what they add is in the time's last bias)
    tm_[i] = st.to_f32(est + part[i] + ".weight");
    tb_[i] = st.to_f32(est + part[i] + ".bias");
    if (tm_[i].size() != (size_t)W_ * W_ || (int)tb_[i].size() != W_) FAIL("%s: %s has %zu values", path.c_str(), part[i], tm_[i].size());
  }
  enc_.open(kEncSlots, 1 + P_, kEncSlots);
  for (int s = 0; s < kEncSlots; s++) enc_.take(s, 1 + P_);
  enc_pages_ = upload(enc_.table(), false);
  enc_.at(enc_pages_.as<int>());
  const int all = (two_ ? 3 : 1) + 2 * P_;
  dit_.open(2 * kMaxSeqs, all, 2 * kMaxSeqs);
  for (int s = 0; s < 2 * kMaxSeqs; s++) dit_.take(s, all);
  dit_pages_ = upload(dit_.table(), false);
  dit_.at(dit_pages_.as<int>());
  sync();
  Linear like = base_.linear_of(st, "base_lm.layers.0.self_attn.o_proj");
  text_.open(st, "base_lm.embed_tokens.weight");
  desc_ = strf("VoxCPM%s %d + %d layers of %d, %d + %d of %d, %s", two_ ? "2" : "", base_.cfg().layers, res_.cfg().layers, H_, enc_.cfg().layers, dit_.cfg().layers, W_, prec_desc(like, prec).c_str());
  LOGI("%s: %.0f MB in %.2f s", desc_.c_str(), bytes() / 1e6, t.ms() / 1000);
}

size_t VoxCpm::bytes() const {
  size_t n = base_.bytes() + res_.bytes() + enc_.bytes() + dit_.bytes() + enc_table_.size();
  for (const Lin* L : {&enc_in_, &enc_out_, &fsq_in_, &fsq_out_, &fuse_, &mu1_, &mu2_, &x_in_, &cond_in_, &x_out_, &stop1_, &stop2_}) n += L->l.bytes() + L->b.size();
  return n;
}

// ---------------- the rows of the two small networks ----------------
const VoxCpm::Meta& VoxCpm::flow_rows(int at, int n, int steps) const {
  Meta& m = flow_[{at, n, steps}];
  if (m.dev) return m;
  const int head = two_ ? 3 : 1, all = head + 2 * P_, half = dit_.cfg().D / 2, M = 2 * n * all, time = kCond + kMaxSeqs * P_;
  std::vector<int> slot, pos, len(M, all);
  std::vector<float> cs, row(half * 2);
  std::vector<std::vector<int>> which(steps);
  std::vector<int> states;
  auto put = [&](int s, int b, int p, int from, bool is_time) {
    slot.push_back(2 * s + b); pos.push_back(p);
    dit_.rope(p, row.data());
    for (float v : row) cs.push_back(v * mscale_);
    for (int k = 0; k < steps; k++) which[k].push_back(is_time ? time + k : from);
    // (the first models' time row has the states added to it, where they are)
    states.push_back(is_time && !b ? 1 + at + s : 0);
  };
  // the noisy frames of all sequences first, then what stands in front of them: the states (none for the side without them), the time, the patch before
  for (int s = 0; s < n; s++)
    for (int b = 0; b < 2; b++)
      for (int p = 0; p < P_; p++) put(s, b, head + P_ + p, 0, false);
  for (int s = 0; s < n; s++)
    for (int b = 0; b < 2; b++) {
      if (two_)
        for (int p = 0; p < 2; p++) put(s, b, p, b ? 1 : kMu + 2 * (at + s) + p, false);
      put(s, b, head - 1, 0, true);
      for (int p = 0; p < P_; p++) put(s, b, head + p, kCond + (at + s) * P_ + p, false);
    }
  Blob h;
  const size_t o0 = h.put(slot), o1 = h.put(pos), o2 = h.put(len), o3 = h.put(cs);
  std::vector<size_t> ow;
  for (auto& w : which) ow.push_back(h.put(w));
  const size_t os = h.put(states), oz = h.put(std::vector<int>{0});
  m.dev = upload(h.h, false);
  const uint8_t* d = m.dev.as<uint8_t>();
  m.r.M = m.r.nd = M; m.r.max_len = all;
  m.r.slot = (const int*)(d + o0); m.r.pos = (const int*)(d + o1); m.r.len = (const int*)(d + o2); m.r.cs = (const float*)(d + o3);
  for (size_t o : ow) m.which.push_back((const int*)(d + o));
  m.states = (const int*)(d + os); m.zero = (const int*)(d + oz);
  return m;
}

const VoxCpm::Meta& VoxCpm::enc_rows(int n) const {
  Meta& m = encs_[n];
  if (m.dev) return m;
  const int half = enc_.cfg().D / 2, M = n * (1 + P_);
  std::vector<int> slot, pos, len(M, 1 + P_), which;
  std::vector<float> cs, row(half * 2);
  auto put = [&](int s, int p) {
    slot.push_back(s); pos.push_back(p); which.push_back(p > 0);
    enc_.rope(p, row.data());
    for (float v : row) cs.push_back(v * mscale_);
  };
  for (int s = 0; s < n; s++) put(s, 0);
  for (int s = 0; s < n; s++)
    for (int p = 0; p < P_; p++) put(s, 1 + p);
  Blob h;
  const size_t o0 = h.put(slot), o1 = h.put(pos), o2 = h.put(len), o3 = h.put(cs), o4 = h.put(which);
  m.dev = upload(h.h, false);
  const uint8_t* d = m.dev.as<uint8_t>();
  m.r.M = m.r.nd = M; m.r.max_len = 1 + P_;
  m.r.slot = (const int*)(d + o0); m.r.pos = (const int*)(d + o1); m.r.len = (const int*)(d + o2); m.r.cs = (const float*)(d + o3);
  m.which.push_back((const int*)(d + o4));
  return m;
}

void VoxCpm::encode(const bf16_t* z, int n, float* y, int64_t ldy) const {
  const int We = enc_.cfg().H;
  const Meta& m = enc_rows(n);
  DBuf x((size_t)m.r.M * We * 4);
  sum(enc_table_.as<float>(), 2, m.which[0], x.as<float>(), We, m.r.M, We);
  enc_.plain(enc_in_.l, z, D_, n * P_, x.as<float>() + (size_t)n * We, We, kern::OutMode::AddF32);
  enc_.run(x.as<float>(), m.r);
  sum(enc_out_.b.as<float>(), 1, nullptr, y, ldy, n, H_);
  enc_.project(enc_out_.l, x.as<float>(), n, y, ldy, kern::OutMode::AddF32);
}

std::vector<float> VoxCpm::patch_rows(const std::vector<float>& z) const {
  const int n = (int)(z.size() / (P_ * D_));
  if (z.size() != (size_t)n * P_ * D_) FAIL("a recording of %zu values: patches are %d x %d", z.size(), P_, D_);
  std::vector<float> out((size_t)n * H_);
  for (int a = 0; a < n; a += kEncSlots) {
    const int m = std::min(kEncSlots, n - a);
    std::vector<uint16_t> b((size_t)m * P_ * D_);
    for (size_t i = 0; i < b.size(); i++) b[i] = f2bf(z[(size_t)a * P_ * D_ + i]);
    const DBuf d = upload(b);
    DBuf y((size_t)m * H_ * 4);
    encode(d.as<bf16_t>(), m, y.as<float>(), H_);
    const std::vector<float> r = download<float>(y.get(), (size_t)m * H_);
    std::copy(r.begin(), r.end(), out.begin() + (size_t)a * H_);
  }
  return out;
}

std::vector<float> VoxCpm::text_rows(const std::vector<int>& ids) const {
  if (text_.cols != H_) FAIL("%s: the text's table has rows of %d", st_->path().c_str(), text_.cols);
  std::vector<float> x(ids.size() * H_);
  for (size_t r = 0; r < ids.size(); r++) {
    if (ids[r] < 0 || ids[r] >= text_.rows) FAIL("text token %d is not in the table", ids[r]);
    text_.row(ids[r], &x[r * H_]);
  }
  return x;
}

// the rows of the times: sin and cos of 1000 t w^i, a small network over them, and that of the step's length, which is always 0
std::vector<float> VoxCpm::time_rows(const std::vector<float>& ts) const {
  const int W = W_, half = W / 2;
  auto net = [&](float t, int at) {
    std::vector<float> e(W), h(W), y(W);
    const float by = (float)(std::log(10000.0) / (half - 1));
    for (int i = 0; i < half; i++) {
      // (in fp64 and rounded once: the fp32 functions of C libraries differ)
      const float a = 1000.f * t * (float)std::exp((double)((float)i * -by));
      e[i] = (float)std::sin((double)a);
      e[half + i] = (float)std::cos((double)a);
    }
    auto mul = [&](const std::vector<float>& w, const std::vector<float>& b, const std::vector<float>& x, std::vector<float>& to) {
      for (int n = 0; n < W; n++) {
        double s = b[n];
        for (int k = 0; k < W; k++) s += (double)w[(size_t)n * W + k] * x[k];
        to[n] = (float)s;
      }
    };
    mul(tm_[at], tb_[at], e, h);
    for (float& v : h) v = (float)(v / (1.0 + std::exp(-(double)v)));
    mul(tm_[at + 1], tb_[at + 1], h, y);
    return y;
  };
  const std::vector<float> still = tm_[2].empty() ? std::vector<float>(W, 0.f) : net(0.f, 2);
  std::vector<float> out;
  for (float t : ts) {
    std::vector<float> y = net(t, 0);
    for (int i = 0; i < W; i++) y[i] += still[i];
    out.insert(out.end(), y.begin(), y.end());
  }
  return out;
}

// ---------------- patches ----------------
void VoxCpm::generate(const std::vector<Request>& q, const Way& way, int side, const Patch& more, const std::function<void(int k)>& over) {
  const int H = H_, W = W_, P = P_, D = D_, half = base_.cfg().D / 2, steps = way.steps;
  if (q.empty()) return;
  if (steps < 1 || steps > 1000) FAIL("a flow of %d steps", steps);
  side = std::max(1, std::min({side, (int)q.size(), kMaxSeqs}));
  stats = Stats();
  Timer whole;
  // the times: a line from 1 to 0 bent by the cosine; the first steps do nothing (CFG-Zero*)
  std::vector<float> line(steps + 1), ts, dts;
  for (int i = 0; i <= steps; i++) {
    const float by = -1.f / (float)steps, t = i < (steps + 1) / 2 ? 1.f + by * (float)i : 0.f - by * (float)(steps - i);
    line[i] = t + ((float)std::cos((double)((float)M_PI / 2.f * t)) - 1.f + t);
  }
  const int idle = std::max(1, (int)((double)(steps + 1) * 0.04));
  {
    float t = line[0], dt = line[0] - line[1];
    for (int s = 1; s <= steps; s++) {
      ts.push_back(t); dts.push_back(dt);
      t = t - dt;
      if (s < steps) dt = t - line[s + 1];
    }
  }
  const int time = kCond + kMaxSeqs * P, rowsT = time + steps;
  DBuf table((size_t)rowsT * W * 4, false);
  table.zero();
  DBuf states;  // (1.5, 0.5B: zeros, then what the two states of each sequence add to its time)
  if (!two_) states = DBuf((size_t)(1 + kMaxSeqs) * W * 2, false), states.zero();
  {
    std::vector<float>& tr = times_[steps];  // (30 ms of the host's time)
    if (tr.empty()) tr = time_rows(ts);
    HIP_CHECK(hipMemcpyAsync(table.as<float>(), x_in_.b.get(), (size_t)W * 4, hipMemcpyDeviceToDevice, st_main()));
    const DBuf d = upload(tr);  // (on the stream, behind the zeros)
    HIP_CHECK(hipMemcpyAsync(table.as<float>() + (size_t)time * W, d.get(), tr.size() * 4, hipMemcpyDeviceToDevice, st_main()));
  }
  struct Wait { int k = 0; std::vector<float> rows; std::vector<uint8_t> sound; std::vector<float> last; int n = 0; };
  std::deque<Wait> wait;
  int cap = 0;
  int64_t pages = 0;
  // the prompts: what is a recording's goes through the encoder first
  for (int k = 0; k < (int)q.size(); k++) {
    const Request& r = q[k];
    if (r.text.empty()) FAIL("nothing to say");
    Wait w;
    w.k = k;
    auto text = [&](const std::vector<int>& ids) {
      const std::vector<float> x = text_rows(ids);
      w.rows.insert(w.rows.end(), x.begin(), x.end());
      w.sound.insert(w.sound.end(), ids.size(), 0);
    };
    auto sound = [&](const std::vector<float>& z) {
      const std::vector<float> x = patch_rows(z);
      w.rows.insert(w.rows.end(), x.begin(), x.end());
      w.sound.insert(w.sound.end(), x.size() / H, 1);
    };
    if (r.voice && !two_) FAIL("VoxCPM 1.5 and 0.5B follow a recording with its words only");
    if (r.voice) text({ids_.ref_start}), sound(*r.voice), text({ids_.ref_end});
    std::vector<int> ids = r.text;
    ids.push_back(ids_.start);
    text(ids);
    w.last.assign((size_t)P * D, 0.f);
    if (r.before && !r.before->empty()) {
      sound(*r.before);
      w.last.assign(r.before->end() - (size_t)P * D, r.before->end());
    }
    w.n = (int)w.sound.size();
    if (tap) tap("embed", w.rows.data(), w.rows.size());
    cap = std::max(cap, w.n + r.max_patches);
    wait.push_back(std::move(w));
  }
  // (a page holds 10 seconds of a sequence; the pool grows with longer ones)
  static const int room = getenv("KORAT_TTS_ROOM") ? atoi(getenv("KORAT_TTS_ROOM")) : 200;
  for (int k = 0; k < side; k++) pages += (wait[k].n + room + kern::KV_PAGE - 1) / kern::KV_PAGE;
  base_.open(side, cap, (int)pages);
  res_.open(side, cap, (int)pages);
  DBuf hs((size_t)side * 2 * H * 2, false), xr((size_t)side * H * 4, false), prev((size_t)side * P * D * 2, false);
  struct Live { int k = 0, slot = 0, len = 0, made = 0; bool stop = false; TorchCpuGen rng; };
  std::vector<Live> live;
  std::vector<int> free_slots;
  for (int s = side - 1; s >= 0; s--) free_slots.push_back(s);

  // the scalar quantiser over n of the language model's rows (before its last norm): into the first half of rows of 2 H
  auto quantise = [&](const float* x, int n, bf16_t* to) {
    DBuf a((size_t)n * Q_ * 4), b((size_t)n * Q_ * 2), c((size_t)n * H * 4);
    base_.project(fsq_in_.l, x, n, a.get(), Q_, kern::OutMode::StoreF32);
    act(a.as<float>(), Q_, fsq_in_.b.as<float>(), n, Q_, b.as<bf16_t>(), Q_, kern::Act::None, levels_);
    base_.plain(fsq_out_.l, b.as<bf16_t>(), Q_, n, c.get(), H, kern::OutMode::StoreF32);
    act(c.as<float>(), H, fsq_out_.b.as<float>(), n, H, to, 2 * H);
  };
  auto fuse = [&](const bf16_t* h, int n, float* to) {
    sum(fuse_.b.as<float>(), 1, nullptr, to, H, n, H);
    base_.plain(fuse_.l, h, 2 * H, n, to, H, kern::OutMode::AddF32);
  };
  auto rope = [&](int pos, float* cs) {
    base_.rope(pos, cs);
    for (int i = 0; i < 2 * half; i++) cs[i] *= mscale_;
  };
  auto still = [&](int M) {  // (no positions: angles of 0)
    std::vector<float> cs((size_t)M * half * 2, 0.f);
    for (size_t i = 0; i < cs.size(); i += 2) cs[i] = 1.f;
    return cs;
  };

  // a prompt's rows in passes of up to 2048; a short one (64 rows and less) as steps of the decode kernel: 41 rows 13.4 -> 6.6 ms
  constexpr int kPass = 2048, kStep = kern::kSegSkinnyMaxRows;
  static const bool steps_on = !getenv("KORAT_VOX_STEPS") || atoi(getenv("KORAT_VOX_STEPS")) != 0;
  auto admit = [&] {
    Timer t;
    const size_t first = live.size();
    std::vector<Wait> in;
    for (; !wait.empty() && (int)live.size() < side; wait.pop_front()) {
      in.push_back(std::move(wait.front()));
      const Wait& w = in.back();
      Live a;
      a.k = w.k; a.slot = free_slots.back(); a.len = w.n;
      free_slots.pop_back();
      a.rng = TorchCpuGen(q[w.k].seed);
      base_.take(a.slot, w.n);
      res_.take(a.slot, w.n);
      stats.prompt += w.n;
      std::vector<uint16_t> z(w.last.size());
      for (size_t i = 0; i < z.size(); i++) z[i] = f2bf(w.last[i]);
      const DBuf d = upload(z);
      HIP_CHECK(hipMemcpyAsync(prev.as<bf16_t>() + live.size() * P * D, d.get(), z.size() * 2, hipMemcpyDeviceToDevice, st_main()));
      live.push_back(std::move(a));
    }
    struct Run { size_t m; int r0, n; };
    std::vector<Run> runs;
    int M = 0, rows = 0;
    for (const Wait& w : in) rows += w.n;
    const bool as_steps = steps_on && rows <= kStep;
    const int most = as_steps ? kStep : kPass;
    auto pass = [&] {
      std::vector<int> slot, pos, len;
      std::vector<float> cs((size_t)M * half * 2);
      std::vector<uint16_t> hr((size_t)M * 2 * H, 0);  // (the second halves: a sound's own rows, zeros for text)
      PlainNet::Rows R;
      DBuf y((size_t)M * H * 4), x2((size_t)M * H * 4);
      std::vector<std::pair<int, int>> sounds;  // rows of the pass that are quantised
      for (const Run& r : runs) {
        const int at = (int)slot.size(), sl = live[first + r.m].slot;
        const Wait& w = in[r.m];
        R.pre.push_back({sl, at, r.n, r.r0});
        HIP_CHECK(hipMemcpyAsync(y.as<float>() + (size_t)at * H, w.rows.data() + (size_t)r.r0 * H, (size_t)r.n * H * 4, hipMemcpyHostToDevice, st_main()));
        for (int i = 0; i < r.n; i++) {
          rope(r.r0 + i, &cs[(size_t)(at + i) * half * 2]);
          slot.push_back(sl); pos.push_back(r.r0 + i); len.push_back(r.r0 + i + 1);
          R.max_len = std::max(R.max_len, r.r0 + i + 1);
          if (!w.sound[r.r0 + i]) continue;
          for (int c = 0; c < H; c++) hr[((size_t)(at + i) * 2 + 1) * H + c] = f2bf(w.rows[(size_t)(r.r0 + i) * H + c]);
          if (sounds.empty() || sounds.back().first + sounds.back().second != at + i) sounds.push_back({at + i, 0});
          sounds.back().second++;
        }
      }
      Blob h;
      const size_t o1 = h.put(slot), o2 = h.put(pos), o3 = h.put(cs), o4 = h.put(still(M)), o5 = h.put(base_.table()), o6 = h.put(res_.table()), o7 = h.put(len);
      const DBuf dv = upload(h.h), hb = upload(hr);
      const uint8_t* d = dv.as<uint8_t>();
      base_.at((const int*)(d + o5));
      res_.at((const int*)(d + o6));
      R.M = M; R.slot = (const int*)(d + o1); R.pos = (const int*)(d + o2); R.cs = (const float*)(d + o3);
      std::vector<PlainNet::Rows::Seg> pre = R.pre;
      if (as_steps) R.pre.clear(), R.nd = M, R.len = (const int*)(d + o7);  // (every row sees those up to its own: the cache is written before any row reads it)
      {
        rt::SegScope seg(as_steps, false);
        base_.run(y.as<float>(), R);
        kern::QuantArgs n;
        n.x = y.get(); n.ldx = H; n.M = M; n.K = H; n.pro = kern::Pro::RMSNormW; n.vec = base_.norm(); n.eps = base_.cfg().eps; n.group = 0;
        n.xr = hb.as<bf16_t>(); n.ldxr = 2 * H;
        if (!rt::seg_norm_rows(n)) kern::quant_rows(n, st_main());
        for (auto& s : sounds) quantise(y.as<float>() + (size_t)s.first * H, s.second, hb.as<bf16_t>() + (size_t)s.first * 2 * H);
        if (tap) {
          const auto v = download<uint16_t>(hb.get(), hr.size());
          std::vector<float> f(v.size());
          for (size_t i = 0; i < f.size(); i++) f[i] = bf2f(v[i]);
          tap("text", f.data(), f.size());
        }
        if (tap) {
          std::vector<float> who;
          for (const Run& r : runs) for (int v : {in[r.m].k, r.r0, r.n}) who.push_back((float)v);
          tap("runs", who.data(), who.size());
        }
        fuse(hb.as<bf16_t>(), M, x2.as<float>());
        if (two_) R.cs = (const float*)(d + o4);
        res_.run(x2.as<float>(), R);
      }
      if (tap) {
        const auto v = download<float>(x2.get(), (size_t)M * H);
        tap("sound", v.data(), v.size());
      }
      for (size_t k = 0; k < runs.size(); k++)
        if (runs[k].r0 + runs[k].n == in[runs[k].m].n) {
          const size_t to = first + runs[k].m, from = (size_t)(pre[k].r0 + runs[k].n - 1);
          HIP_CHECK(hipMemcpyAsync(xr.as<float>() + to * H, x2.as<float>() + from * H, (size_t)H * 4, hipMemcpyDeviceToDevice, st_main()));
          HIP_CHECK(hipMemcpyAsync(hs.as<bf16_t>() + to * 2 * H, hb.as<bf16_t>() + from * 2 * H, (size_t)H * 4, hipMemcpyDeviceToDevice, st_main()));
        }
      sync();
      runs.clear();
      M = 0;
    };
    for (size_t m = 0; m < in.size(); m++)
      for (int r0 = 0; r0 < in[m].n;) {  // (no run of a single row: that would be a decode row)
        int n = std::min(most - M, in[m].n - r0);
        if (in[m].n - r0 - n == 1) n--;
        if (n < 2) {
          pass();
          continue;
        }
        runs.push_back({m, r0, n});
        M += n;
        r0 += n;
      }
    if (M) pass();
    stats.prompt_ms += t.ms();
  };

  while (!wait.empty() || !live.empty()) {
    if (!wait.empty() && (int)live.size() < side) admit();
    Timer t;
    const int n = (int)live.size();
    std::vector<uint8_t> last(n);
    bool on = false;  // some sequence goes on behind this patch
    for (int m = 0; m < n; m++) {
      const Live& a = live[m];
      const Request& r = q[a.k];
      last[m] = (a.made > r.min_patches && a.stop) || a.made + 1 >= r.max_patches;
      on |= !last[m];
    }
    // ---- one patch
    std::vector<float> z((size_t)n * P * D), cs((size_t)n * half * 2), g((size_t)P * D);
    std::vector<uint16_t> zb((size_t)2 * n * P * D);
    std::vector<int> slot(n), pos(n), len(n);
    int longest = 0;
    for (int m = 0; m < n; m++) {
      Live& a = live[m];
      a.rng.randn(g.data(), g.size());  // (torch.randn(1, D, P))
      for (int p = 0; p < P; p++)
        for (int c = 0; c < D; c++) {
          const float v = g[(size_t)c * P + p];
          z[((size_t)m * P + p) * D + c] = v;
          zb[((size_t)2 * m * P + p) * D + c] = zb[((size_t)(2 * m + 1) * P + p) * D + c] = f2bf(v);
        }
      slot[m] = a.slot; pos[m] = a.len; len[m] = a.len + 1;
      longest = std::max(longest, len[m]);
      if (on) base_.take(a.slot, a.len + 1), res_.take(a.slot, a.len + 1);
      rope(a.len, &cs[(size_t)m * half * 2]);
    }
    Blob h;
    const size_t oz = h.put(z), ob = h.put(zb), os = h.put(slot), op = h.put(pos), ol = h.put(len), oc = h.put(cs), oi = h.put(still(n)), o1 = h.put(base_.table()), o2 = h.put(res_.table());
    const DBuf dev = upload(h.h);
    uint8_t* const d = dev.as<uint8_t>();
    float* const zs = (float*)(d + oz);
    bf16_t* const zr = (bf16_t*)(d + ob);
    DBuf stop((size_t)n * stop2_.N * 4);
    // (made ahead of the scope: a buffer that comes new from the driver in its middle would cut the launch)
    const int G = group_of(n);
    std::vector<const Meta*> metas;
    for (int at = 0; at < n; at += G) metas.push_back(&flow_rows(at, std::min(G, n - at), steps));
    enc_rows(n);
    {
      rt::SegScope seg(true, true);
      float* const T = table.as<float>();
      if (two_) {
        sum(mu1_.b.as<float>(), 1, nullptr, T + (size_t)kMu * W, 2 * W, n, W);
        base_.plain(mu1_.l, hs.as<bf16_t>(), 2 * H, n, T + (size_t)kMu * W, 2 * W, kern::OutMode::AddF32);
        sum(mu2_.b.as<float>(), 1, nullptr, T + (size_t)(kMu + 1) * W, 2 * W, n, W);
        res_.project(mu2_.l, xr.as<float>(), n, T + (size_t)(kMu + 1) * W, 2 * W, kern::OutMode::AddF32);
      } else {  // both on the time's row: their sum, behind a row of zeros
        float* const mu = T + (size_t)kMu * W;
        sum(mu_bias_.as<float>(), 1, nullptr, mu, W, n, W);
        base_.plain(mu1_.l, hs.as<bf16_t>(), 2 * H, n, mu, W, kern::OutMode::AddF32);
        res_.project(mu2_.l, xr.as<float>(), n, mu, W, kern::OutMode::AddF32);
        act(mu, W, nullptr, n, W, states.as<bf16_t>() + W, W);
      }
      sum(cond_in_.b.as<float>(), 1, nullptr, T + (size_t)kCond * W, W, n * P, W);
      dit_.plain(cond_in_.l, prev.as<bf16_t>(), D, n * P, T + (size_t)kCond * W, W, kern::OutMode::AddF32);
      if (tap) {
        std::vector<float> who;
        for (const Live& a : live) who.push_back((float)a.k);
        tap("who", who.data(), who.size());
        const auto v = download<float>(T + (size_t)kMu * W, (size_t)n * 2 * W);
        tap("mu", v.data(), v.size());
      }
      for (int at = 0, k = 0; at < n; at += G, k++) {
        const int g2 = std::min(G, n - at), X = 2 * g2 * P;
        const Meta& m = *metas[k];
        DBuf x((size_t)m.r.M * W * 4), v((size_t)X * D * 4);
        bf16_t* const in = zr + (size_t)2 * at * P * D;
        for (int s = idle; s < steps; s++) {
          sum(T, rowsT, m.which[s], x.as<float>(), W, m.r.M, W, two_ ? nullptr : states.as<bf16_t>(), m.zero, m.states);
          dit_.plain(x_in_.l, in, D, X, x.get(), W, kern::OutMode::AddF32);
          dit_.run(x.as<float>(), m.r);
          dit_.project(x_out_.l, x.as<float>(), X, v.get(), D, kern::OutMode::StoreF32);
          kern::FlowStep f;
          f.v = v.as<float>(); f.ldv = D; f.b = x_out_.b.as<float>(); f.x = zs + (size_t)at * P * D; f.y = in; f.ldy = D;
          f.n = g2; f.P = P; f.D = D; f.dt = dts[s]; f.g = way.guidance;
          if (!rt::seg_flow_step(f)) kern::flow_step(f, st_main());
          if (tap) {
            const auto o = download<float>(v.get(), (size_t)X * D);
            tap("v", o.data(), o.size());
          }
        }
      }
      if (on) {
        act(zs, D, nullptr, n * P, D, prev.as<bf16_t>(), D);
        DBuf x((size_t)n * H * 4);
        encode(prev.as<bf16_t>(), n, x.as<float>(), H);
        act(x.as<float>(), H, nullptr, n, H, hs.as<bf16_t>() + H, 2 * H);
        if (tap) {
          const auto o = download<float>(x.get(), (size_t)n * H);
          tap("row", o.data(), o.size());
        }
        base_.at((const int*)(d + o1));
        res_.at((const int*)(d + o2));
        PlainNet::Rows R;
        R.M = R.nd = n; R.max_len = longest;
        R.slot = (const int*)(d + os); R.pos = (const int*)(d + op); R.len = (const int*)(d + ol); R.cs = (const float*)(d + oc);
        base_.run(x.as<float>(), R);
        quantise(x.as<float>(), n, hs.as<bf16_t>());
        fuse(hs.as<bf16_t>(), n, xr.as<float>());
        if (two_) R.cs = (const float*)(d + oi);
        res_.run(xr.as<float>(), R);
        DBuf a((size_t)n * H * 4), b((size_t)n * H * 2);
        base_.plain(stop1_.l, hs.as<bf16_t>(), 2 * H, n, a.get(), H, kern::OutMode::StoreF32);
        act(a.as<float>(), H, stop1_.b.as<float>(), n, H, b.as<bf16_t>(), H, kern::Act::Silu);
        base_.plain(stop2_.l, b.as<bf16_t>(), H, n, stop.get(), stop2_.N, kern::OutMode::StoreF32);
      }
    }
    const std::vector<float> got = download<float>(zs, z.size());
    std::vector<float> flags;
    if (on) flags = download<float>(stop.get(), (size_t)n * stop2_.N);
    if (tap) {
      tap("z", got.data(), got.size());
      if (on) {
        const auto v = download<uint16_t>(hs.get(), (size_t)n * 2 * H);
        std::vector<float> f(v.size());
        for (size_t i = 0; i < f.size(); i++) f[i] = bf2f(v[i]);
        tap("lm", f.data(), f.size());
        const auto x = download<float>(xr.get(), (size_t)n * H);
        tap("res", x.data(), x.size());
        std::vector<float> two;
        for (int m = 0; m < n; m++) two.push_back(flags[(size_t)m * stop2_.N]), two.push_back(flags[(size_t)m * stop2_.N + 1]);
        tap("stop", two.data(), two.size());
      }
    }
    stats.launches++;
    stats.patches_ms += t.ms();
    if (!stats.patches) stats.first_ms = whole.ms();
    // ---- who goes on
    for (int m = n - 1; m >= 0; m--) {
      Live& a = live[m];
      a.len++;
      a.made++;
      stats.patches++;
      if (on) a.stop = flags[(size_t)m * stop2_.N + 1] > flags[(size_t)m * stop2_.N];
      if (more(a.k, &got[(size_t)m * P * D]) && !last[m]) continue;
      if (over) over(a.k);
      base_.drop(a.slot);
      res_.drop(a.slot);
      free_slots.push_back(a.slot);
      const int e = (int)live.size() - 1;  // the last one takes its place
      if (m != e) {
        auto move = [&](DBuf& b, size_t bytes) { HIP_CHECK(hipMemcpyAsync(b.as<uint8_t>() + m * bytes, b.as<uint8_t>() + e * bytes, bytes, hipMemcpyDeviceToDevice, st_main())); };
        move(hs, (size_t)2 * H * 2);
        move(xr, (size_t)H * 4);
        move(prev, (size_t)P * D * 2);
        live[m] = std::move(live[e]);
      }
      live.pop_back();
    }
  }
  base_.open(1, kern::KV_PAGE, 1);  // (the pages go back)
  res_.open(1, kern::KV_PAGE, 1);
}

}  // namespace korat
