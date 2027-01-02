// Gemma 4 (text part): attention with a window on most layers and none on the others (other head width, K / V heads and RoPE there), a norm in front
// of and behind each sublayer, GELU gate, embeddings times sqrt(width), logits c tanh(l / c), tied head. Official code: transformers models/gemma4, gemma4_unified.
#include <algorithm>
#include <cmath>
#include <cstring>
#include <thread>
#include <unordered_map>
#include <nlohmann/json.hpp>
#include "arch/gemma.h"
#include "arch/llm_win.h"
#include "core/common.h"
#include "core/gguf.h"
#include "core/parallel.h"
#include "llm/model.h"
#include "llm/moe.h"
#include "llm/rope_tab.h"
#include "llm/rows.h"
#include "runtime/runtime.h"
#include "runtime/seg.h"

namespace korat::llm {

using json = nlohmann::json;

bool gemma_type(const std::string& mt) {
  return mt == "gemma4_text" || mt == "gemma4" || mt == "gemma4_unified_text" || mt == "gemma4_unified";
}

namespace {
template <class T>
T get(const json& j, const char* k, T def) {
  auto it = j.find(k);
  return it == j.end() || it->is_null() ? def : it->get<T>();
}
// RoPE of a layer type: rope_parameters[type]
void rope_of(const json& t, const char* type, bool local, Rope* r, double* theta, double* partial) {
  const json none = json::object();
  const json& rp = t.contains("rope_parameters") && t["rope_parameters"].is_object() ? t["rope_parameters"] : none;
  const json& p = rp.contains(type) && rp[type].is_object() ? rp[type] : none;
  r->type = get<std::string>(p, "rope_type", "default");
  r->factor = get<double>(p, "factor", 1.0);
  *theta = get<double>(p, "rope_theta", get<double>(t, local ? "rope_local_base_freq" : "rope_theta", local ? 1e4 : 1e6));
  *partial = get<double>(p, "partial_rotary_factor", 1.0);
}
}  // namespace

void load_gemma(const json& t, const std::string& path, Config& c) {
  Config::Gemma& g = c.gm;
  c.arch = Arch::Gemma;
  c.hidden = t.at("hidden_size");
  c.layers = t.at("num_hidden_layers");
  c.vocab = get<int>(t, "vocab_size", 262144);
  c.eps = get<double>(t, "rms_norm_eps", 1e-6);
  c.heads = get<int>(t, "num_attention_heads", 8);
  c.kv_heads = get<int>(t, "num_key_value_heads", 4);
  c.head_dim = get<int>(t, "head_dim", 256);
  c.rot_dim = c.head_dim;
  c.ffn = t.at("intermediate_size");
  c.window = get<int>(t, "sliding_window", 512);
  c.linear.assign(c.layers, false);
  c.qk_norm = true;
  const std::string act = get<std::string>(t, "hidden_activation", "gelu_pytorch_tanh");
  if (act != "gelu_pytorch_tanh") FAIL("%s: unsupported hidden_activation %s", path.c_str(), act.c_str());
  if (get<bool>(t, "attention_bias", false)) FAIL("%s: attention_bias", path.c_str());
  if (t.contains("attn_logit_softcapping") && !t["attn_logit_softcapping"].is_null()) FAIL("%s: attn_logit_softcapping", path.c_str());
  if (t.contains("layer_types") && t["layer_types"].is_array()) {
    for (auto& l : t["layer_types"]) {
      if (l != "full_attention" && l != "sliding_attention") FAIL("%s: layer type %s", path.c_str(), l.dump().c_str());
      c.windowed.push_back(l == "sliding_attention");
    }
  } else {
    const int pat = get<int>(t, "sliding_window_pattern", 6);
    for (int l = 0; l < c.layers; l++) c.windowed.push_back((l + 1) % pat != 0);
  }
  if ((int)c.windowed.size() != c.layers) FAIL("%s: layer_types has %zu entries for %d layers", path.c_str(), c.windowed.size(), c.layers);
  c.windowed[c.layers - 1] = false;  // (the official class forces it)
  double partial = 1;
  rope_of(t, "sliding_attention", true, &g.rope_local, &g.theta_local, &partial);
  if (partial != 1 || g.rope_local.type == "proportional") FAIL("%s: partial RoPE of the windowed layers", path.c_str());
  rope_of(t, "full_attention", false, &c.rope, &c.rope_theta, &g.partial);
  if (!t.contains("rope_parameters")) c.rope.type = "proportional", g.partial = 0.25;
  g.cap = (float)get<double>(t, "final_logit_softcapping", 0.0);
  g.scale = 1.f;
  g.full_dim = get<int>(t, "global_head_dim", 512);
  g.kv_same = get<bool>(t, "attention_k_eq_v", false);
  g.full_kv = g.kv_same ? get<int>(t, "num_global_key_value_heads", c.kv_heads) : c.kv_heads;
  if (t.contains("per_layer_config") && t["per_layer_config"].is_object()) {  // (as newer transformers write it: by layer, what differs from the above)
    int n = 0;
    for (int l = 0; l < c.layers; l++) {
      const json none = json::object();
      const json& e = t["per_layer_config"].contains(std::to_string(l)) ? t["per_layer_config"][std::to_string(l)] : none;
      const int D = get<int>(e, "head_dim", c.head_dim), kv = get<int>(e, "num_key_value_heads", c.kv_heads);
      if (c.windowed[l] ? D != c.head_dim || kv != c.kv_heads : n && (D != g.full_dim || kv != g.full_kv)) FAIL("%s: layer %d has heads of its own", path.c_str(), l);
      if (!c.windowed[l]) g.full_dim = D, g.full_kv = kv, n++;
    }
  }
  g.vnorm = g.scalar = true;
  if (get<int>(t, "num_kv_shared_layers", 0) || (c.model_type.find("unified") == std::string::npos && get<int>(t, "hidden_size_per_layer_input", 256))) FAIL("%s: layers that share K / V, per-layer embeddings", path.c_str());
  if (get<bool>(t, "enable_moe_block", false)) FAIL("%s: a Gemma with experts", path.c_str());
  const std::string two = get<std::string>(t.contains("use_bidirectional_attention") && t["use_bidirectional_attention"].is_string() ? t : json::object(),
                                           "use_bidirectional_attention", "");
  if (two == "all") FAIL("%s: attention both ways over the whole text", path.c_str());
}

std::string gemma_summary(const Config& c) {
  const Config::Gemma& g = c.gm;
  std::string s = strf("%s: %d layers, hidden %d, vocab %d, attn %dx%d/%d kv window %d on %d layers, %dx%d/%d kv on %d, RoPE theta %g / %g (%s), ffn %d",
                       c.model_type.c_str(), c.layers, c.hidden, c.vocab, c.heads, c.head_dim, c.kv_heads, c.window, c.n_windowed(), c.heads, g.full_dim,
                       g.full_kv, c.layers - c.n_windowed(), g.theta_local, c.rope_theta, c.rope.type.c_str(), c.ffn);
  return s;
}

void Model::gemma_check() {
  const Config::Gemma& g = c_.gm;
  if (!kern::llm_win_dim_ok(c_.head_dim) || !kern::llm_win_dim_ok(g.full_dim)) FAIL("heads of %d / %d unsupported", c_.head_dim, g.full_dim);
  if (c_.heads % c_.kv_heads || c_.heads % g.full_kv || c_.ffn % 16 || c_.hidden % 16) FAIL("%d heads on %d / %d, ffn %d unsupported", c_.heads, c_.kv_heads, g.full_kv, c_.ffn);
}

void Model::gemma_rope() {
  rtab_ = std::make_shared<RopeTab>();
  rtab_->f[0] = rope_inv_freq(c_.gm.rope_local, c_.gm.theta_local, c_.head_dim, &rtab_->ms[0]);
  if (c_.rope.type == "proportional") {  // the first `partial` of the pairs at the frequencies of the whole width, the others stay
    const int D = c_.gm.full_dim, n = (int)(c_.gm.partial * D) / 2;
    if (n % 8 || n <= 0) FAIL("RoPE over %d of %d pairs", n, D / 2);
    for (int i = 0; i < n; i++) rtab_->f[1].push_back(1.f / std::pow((float)c_.rope_theta, (float)(2 * i) / (float)D) / (float)c_.rope.factor);
  } else {
    if (c_.gm.partial != 1) FAIL("partial_rotary_factor with RoPE %s", c_.rope.type.c_str());
    rtab_->f[1] = rope_inv_freq(c_.rope, c_.rope_theta, c_.gm.full_dim, &rtab_->ms[1]);
  }
}

void Model::load_gemma_layer(int l, Layer& L) {
  const Config::Gemma& g = c_.gm;
  const std::string p = strf("layers.%d.", l), a = p + "self_attn.", f = p + "mlp.";
  L.gm = std::make_unique<GemmaL>();
  GemmaL& G = *L.gm;
  const bool win = c_.is_windowed(l);
  const bool same = g.kv_same && !win;
  // what the file has for the layer and this graph does not use would be left out without a word
  std::vector<std::string> use = {"input_layernorm.weight", "post_attention_layernorm.weight", "pre_feedforward_layernorm.weight", "post_feedforward_layernorm.weight",
                                  "self_attn.q_proj.weight", "self_attn.o_proj.weight", "self_attn.q_norm.weight", "mlp.gate_proj.weight", "mlp.up_proj.weight", "mlp.down_proj.weight"};
  for (const char* n : {"self_attn.k_proj.weight", "self_attn.k_norm.weight"}) use.push_back(n);  // (a file may keep them for the layers that share)
  if (!same) use.push_back("self_attn.v_proj.weight");
  if (g.scalar) use.push_back("layer_scalar");
  for (const std::string& n : src_->names())
    if (n.compare(0, p.size(), p) == 0) {
      const std::string r = Source::part_of(n.substr(p.size()));  // (a quantised file's scales and codebooks too)
      if (std::find(use.begin(), use.end(), r) == use.end()) FAIL("%s: no part of a %s layer", n.c_str(), c_.model_type.c_str());
    }
  const WConv dc = o_.dense.conv(WT::BF16);
  auto place = [](RowPlace::Kind k = RowPlace::Keep) {
    RowPlace q;
    q.kind = k;
    q.use = sched::WeightUse::Llm;
    return q;
  };
  L.ln1 = load_vec(*src_, p + "input_layernorm.weight");
  G.pn1 = load_vec(*src_, p + "post_attention_layernorm.weight");
  L.ln2 = load_vec(*src_, p + "pre_feedforward_layernorm.weight");
  G.pn2 = load_vec(*src_, p + "post_feedforward_layernorm.weight");
  std::vector<std::string> qkv = {a + "q_proj"};
  const int D = win ? c_.head_dim : g.full_dim, kvh = win ? c_.kv_heads : g.full_kv;
  L.qn = load_vec(*src_, a + "q_norm.weight");
  qkv.push_back(a + "k_proj");
  if (!same) qkv.push_back(a + "v_proj");
  L.kn = load_vec(*src_, a + "k_norm.weight");
  L.qkv = lin_of(qkv, dc, place());
  L.o = lin_of({a + "o_proj"}, dc, place());
  L.gate_up = lin_of({f + "gate_proj", f + "up_proj"}, dc, place(RowPlace::Swiglu));
  L.down = lin_of({f + "down_proj"}, dc, place());
  const int nq = c_.heads * D;
  if (L.qkv.N != nq + (same ? 1 : 2) * kvh * D || L.o.K != nq || L.gate_up.N != 2 * c_.ffn || L.down.K != c_.ffn)
    FAIL("layer %d: weights do not fit the configuration", l);
  if (g.scalar) G.scalar = host_f32(*src_, p + "layer_scalar").at(0);
  // the norm in front of each linear with the one behind the sublayer before it (kern::pack_post)
  auto pack = [&](const std::string& w, const std::string& w2, float s) {
    std::vector<float> v(kern::pack_post_size(c_.hidden)), a2 = host_f32(*src_, w2), a1 = host_f32(*src_, w);
    if ((int)a2.size() != c_.hidden || (int)a1.size() != c_.hidden) FAIL("layer %d: norms", l);
    kern::pack_post(v.data(), a1.data(), a2.data(), s, c_.hidden);
    return upload(v, false);
  };
  G.in_f = pack(p + "pre_feedforward_layernorm.weight", p + "post_attention_layernorm.weight", 1.f);
  if (l > 0) {
    const std::string b = strf("layers.%d.", l - 1);
    G.in_a = pack(p + "input_layernorm.weight", b + "post_feedforward_layernorm.weight",
                  g.scalar ? host_f32(*src_, b + "layer_scalar").at(0) : 1.f);
  }
}

// ---------------- a pass ----------------
void Model::gemma_rows(Rows& R) {
  const int M = R.M, n0 = (int)rtab_->f[0].size(), n1 = (int)rtab_->f[1].size();
  rtab_->want(R.pos, pos0_);
  float* a = R.room<float>(R.cs, (size_t)M * n0 * 2);
  for (int m = 0; m < M; m++) memcpy(a + (size_t)m * n0 * 2, rtab_->row(R.pos[m] + pos0_), (size_t)n0 * 8);
  float* b = R.room<float>(R.cs_full, (size_t)M * n1 * 2);
  for (int m = 0; m < M; m++) memcpy(b + (size_t)m * n1 * 2, rtab_->row(R.pos[m] + pos0_) + n0 * 2, (size_t)n1 * 8);
  // the embedding times sqrt(width), rounded to the table's type as the official module does (bf16: 62 for 3840); rows from elsewhere as they are
  const float es = emb_dt_ == DT::BF16 ? bf2f(f2bf(std::sqrt((float)c_.hidden))) : std::sqrt((float)c_.hidden);
  std::vector<float> s(M);
  for (int m = 0; m < M; m++) s[m] = R.tok[m] < 0 ? 1.f : es;
  R.put(R.d_escale, s);
}

void Model::gemma_embed(const Rows& R, float* x) {
  if (!rt::seg_rows_scaled(R.d_emb.as<bf16_t>(), R.d_escale.as<float>(), R.M, c_.hidden, x))
    kern::rows_scaled(R.d_emb.as<bf16_t>(), R.d_escale.as<float>(), R.M, c_.hidden, x, st_main());
}

void Model::gemma_settle(Resid& r) {
  if (!r.o) return;
  if (!rt::seg_post_norm_add(r.x, r.o, r.w->as<float>(), r.s, r.M, c_.hidden, c_.eps))
    kern::post_norm_add(r.x, r.o, c_.hidden, r.w->as<float>(), r.s, r.M, c_.hidden, c_.eps, st_main());
  r.o = nullptr;
}

void Model::gemma_in(QAct& qa, Resid& r, const DBuf* w, const DBuf& pack, const Linear& L) {
  static const bool on = !getenv("KORAT_GEMMA_FUSE") || atoi(getenv("KORAT_GEMMA_FUSE")) != 0;  // 0: the update a step of its own (the same bits)
  const int M = r.M, H = c_.hidden;
  const WT xt = act_for(L.wt, act(o_.dense, L));
  if (on && r.o && pack && rt::seg_scope_open() && M <= kern::kSegSkinnyMaxRows && L.wt != WT::GG && L.wt != WT::NF4 && !L.low) {
    kern::QuantArgs a;
    a.x = r.x; a.ldx = H; a.M = M; a.K = H; a.vec = pack.as<float>(); a.eps = c_.eps; a.group = L.group;
    a.ry = r.o; a.ldry = H;
    if (r.o + (size_t)M * H == r.x) FAIL("internal: a residual updated onto itself");
    const int64_t ld = act_ld(L, xt);
    const bool qz = kern::dt_quantized(xt);
    if (qz) {
      if (qa.s.size() < (size_t)M * 4) qa.s = DBuf((size_t)M * 4);
      if (qa.q.size() < (size_t)M * ld * kern::dt_bits(xt) / 8) qa.q = DBuf((size_t)M * ld * kern::dt_bits(xt) / 8);
      a.q = qa.q.get(); a.ldq = ld; a.qt = xt; a.sq = qa.s.as<float>();
    } else {
      if (qa.xr.size() < (size_t)M * ld * 2) qa.xr = DBuf((size_t)M * ld * 2);
      a.xr = qa.xr.as<bf16_t>(); a.ldxr = ld; a.xr_f16 = xt == WT::F16;
    }
    if (rt::seg_quant_post(a)) {
      qa.M = M; qa.K = H; qa.xt = xt; qa.xl = kern::Layout::Rows; qa.xbp = nullptr; qa.ldb = 0; qa.ld = ld;
      qa.x = qz ? qa.q.get() : qa.xr.get();
      qa.sx = qz ? qa.s.as<float>() : nullptr;
      r.x = const_cast<float*>(r.o) + (size_t)M * H;
      r.o = nullptr;
      return;
    }
  }
  gemma_settle(r);
  quant_act(qa, r.x, H, M, H, w ? kern::Pro::RMSNormW : kern::Pro::F32, w ? w->as<float>() : nullptr, w ? c_.eps : 0.f, L, act(o_.dense, L));
}

float* Model::gemma_attn(const Layer& L, Resid& r, const Rows& R) {
  const Config::Gemma& g = c_.gm;
  const int M = R.M, H = c_.hidden, D = L.win ? c_.head_dim : g.full_dim, nq = c_.heads * D, ld = L.qkv.N;
  QAct qa;
  gemma_in(qa, r, &L.ln1, L.gm->in_a, L.qkv);
  DBuf qkv((size_t)M * ld * 2), q((size_t)M * nq * 2), ob((size_t)M * nq * 2);
  lin(L.qkv, qa, M, qkv.get(), ld, kern::OutMode::StoreBF16);
  kern::QkvW c;
  c.x = qkv.as<bf16_t>(); c.ld = ld; c.M = M; c.heads = c_.heads; c.D = D; c.rot = D;
  const kern::KvPages kv = kv_of(L);
  c.kv = kv;
  c.kv_heads = kv.kv_heads;
  c.qw = L.qn.as<float>(); c.kw = L.kn.as<float>();
  c.vnorm = g.vnorm; c.kv_same = g.kv_same && !L.win;
  c.eps = c_.eps;
  c.cs = (L.win ? R.cs : R.cs_full).as<float>(); c.pairs = (int)rtab_->f[!L.win].size();
  c.slot = R.d_slot.as<int>(); c.pos = R.d_pos.as<int>();
  c.q_out = q.as<bf16_t>(); c.ldq = nq;
  if (!rt::seg_qkv_cache_w(c)) kern::qkv_cache_w(c, st_main());
  attn_rows({kv, c_.heads, D, L.win ? win_.window : 0, g.scale}, q.as<bf16_t>(), ob.as<bf16_t>(), R);
  QAct qo;
  quant_act(qo, ob.get(), nq, M, nq, kern::Pro::BF16, nullptr, 0.f, L.o, act(o_.dense, L.o));
  float* const o = r.out();
  lin(L.o, qo, M, o, H, kern::OutMode::StoreF32);
  return o;
}

float* Model::gemma_ffn(const Layer& L, Resid& r, const Rows& R) {
  const int M = R.M, H = c_.hidden, F = c_.ffn;
  QAct qa, qd;
  gemma_in(qa, r, &L.ln2, L.gm->in_f, L.gate_up);
  const kern::Layout hl = act_in_layout(L.down, act(o_.dense, L.down), WT::BF16, false, &L.gate_up, M);  // (a prefill's rows as `down` reads them)
  DBuf h((size_t)kern::lay_bytes(hl, M, (int64_t)F * 2));
  lin_gelu(L.gate_up, qa, M, h.as<bf16_t>(), hl);
  quant_act(qd, h.get(), F, M, F, kern::Pro::BF16, nullptr, 0.f, L.down, act(o_.dense, L.down), false, hl);
  float* const o = r.out();
  lin(L.down, qd, M, o, H, kern::OutMode::StoreF32);
  return o;
}

void Model::dump_rows(int l, const float* x, int M) {
  if (dump_.empty()) return;
  const auto hx = download<float>(x, (size_t)M * c_.hidden);
  FILE* f = fopen(strf("%s%d.f32", dump_.c_str(), l).c_str(), "wb");
  if (!f || fwrite(hx.data(), 4, hx.size(), f) != hx.size()) FAIL("cannot write %s%d.f32", dump_.c_str(), l);
  fclose(f);
}

DBuf Model::gemma_layers(DBuf x, Rows& R, const float** at) {
  const int H = c_.hidden, M = R.M;
  Resid r;
  r.M = M;
  r.x = x.as<float>();
  for (DBuf& b : r.buf) b = DBuf((size_t)M * H * 4 * (M <= kern::kSegSkinnyMaxRows ? 2 : 1));  // the sublayers' outputs, with room for a residual behind each where a run of stages puts it there
  if (tap_) tap_(0, r.x, M);
  for (int l = 0; l < c_.layers; l++) {
    Layer& L = layers_[l];
    stack_.acquire(l);
    prof("embed+other");
    float* o = gemma_attn(L, r, R);
    r.o = o; r.w = &L.gm->pn1; r.s = 1.f;
    prof("attn");
    o = gemma_ffn(L, r, R);
    r.o = o; r.w = &L.gm->pn2; r.s = L.gm->scalar;
    prof("ffn");
    if (!dump_.empty() || tap_) gemma_settle(r);
    dump_rows(l, r.x, M);
    if (tap_ && l + 1 < c_.layers) tap_(l + 1, r.x, M);
    stack_.release(l);
  }
  gemma_settle(r);
  if (tap_) {  // (rmsnorm(x) w onto zeros)
    DBuf z((size_t)M * H * 4);
    HIP_CHECK(hipMemsetAsync(z.get(), 0, z.size(), st_main()));
    kern::post_norm_add(z.as<float>(), r.x, H, final_norm_.as<float>(), 1.f, M, H, c_.eps, st_main());
    tap_(c_.layers, z.as<float>(), M);
  }
  *at = r.x;
  for (DBuf& b : r.buf)
    if (r.x >= b.as<float>() && r.x < b.as<float>() + b.size() / 4) return std::move(b);
  return x;
}

void Model::hidden(const std::vector<int>& ids, int pos0, const Tap& tap) {
  if (!c_.gemma()) FAIL("%s: no hidden states of this model", c_.model_type.c_str());
  if (ids.empty()) FAIL("hidden: no tokens");
  Item it;
  it.slot = alloc_slot();
  if (it.slot < 0) FAIL("hidden: no free sequence");
  it.tokens = ids;
  it.logits = 0;
  tap_ = tap;
  pos0_ = pos0;
  try {
    forward({it});
  } catch (...) {
    tap_ = nullptr;
    pos0_ = 0;
    free_slot(it.slot);
    throw;
  }
  tap_ = nullptr;
  pos0_ = 0;
  free_slot(it.slot);
}

}  // namespace korat::llm
