// Muse Glimmer 1 and 1.5 30B (text part): attention with a window of 2048 keys on three layers of four and none on the fourth, 32 query heads of 128 on 2 K / V heads, q and k behind an RMSNorm
// without weights (q times 3.87 behind it), a sigmoid gate a channel on the attention's output, a norm in front of and behind each sublayer, SwiGLU. The windowed layers turn their heads (RoPE), the
// others have no positions at all. The embedding's rows go through an RMSNorm without weights; logits are 20 tanh(0.196 l / 20). Official code: transformers models/muse_glimmer.
// The attention runs on the kernels for windows (arch/llm_win.h; a layer without one: window 0), one build of the decode kernel a step; the output gate: arch/wide.h.
#include <algorithm>
#include <cmath>
#include <cstring>
#include <nlohmann/json.hpp>
#include "arch/gemma.h"
#include "arch/llm_win.h"
#include "arch/wide.h"
#include "core/common.h"
#include "core/parallel.h"
#include "device/gpu.h"
#include "llm/lora.h"
#include "llm/rope_tab.h"
#include "llm/rows.h"
#include "models/low_linear.h"
#include "runtime/llm_ops.h"
#include "runtime/runtime.h"
#include "runtime/seg.h"

namespace korat::llm {

using json = nlohmann::json;

bool muse_type(const std::string& mt) { return mt == "muse_glimmer_text" || mt == "muse_glimmer"; }

namespace {
template <class T>
T get(const json& j, const char* k, T def) {
  auto it = j.find(k);
  return it == j.end() || it->is_null() ? def : it->get<T>();
}
}  // namespace

// (keys and defaults as transformers' MuseGlimmerTextConfig has them)
void load_muse(const json& t, const std::string& path, Config& c) {
  Config::Muse& m = c.ms;
  c.arch = Arch::Muse;
  c.hidden = t.at("hidden_size");
  c.layers = t.at("num_hidden_layers");
  c.vocab = t.at("vocab_size");
  c.eps = (float)get<double>(t, "rms_norm_eps", 1e-5);
  c.heads = t.at("num_attention_heads");
  c.kv_heads = get<int>(t, "num_key_value_heads", c.heads);
  c.head_dim = get<int>(t, "head_dim", c.hidden / c.heads);
  c.rot_dim = c.head_dim;
  c.linear.assign(c.layers, false);
  c.ffn = t.at("intermediate_size");
  c.qk_norm = true;
  const std::string act = get<std::string>(t, "hidden_activation", get<std::string>(t, "hidden_act", "silu"));
  if (act != "silu") FAIL("%s: unsupported hidden_activation %s", path.c_str(), act.c_str());
  if (get<bool>(t, "attention_bias", false)) FAIL("%s: attention_bias", path.c_str());
  c.window = get<int>(t, "sliding_window", 2048);
  for (int l = 0; l < c.layers; l++) {
    bool win = (c.layers - 1 - l) % 4 != 0;  // (where the file says nothing)
    if (t.contains("layer_types") && t["layer_types"].is_array()) {
      const std::string k = t["layer_types"].at(l);
      if (k != "sliding_attention" && k != "full_attention") FAIL("%s: layer type %s", path.c_str(), k.c_str());
      win = k == "sliding_attention";
    }
    c.windowed.push_back(win);
  }
  if (!c.window) c.windowed.assign(c.layers, false);
  // a base a layer, 0: no positions there
  const json none = json::object();
  const json& rp = t.contains("rope_parameters") && t["rope_parameters"].is_object() ? t["rope_parameters"] : none;
  if (const std::string k = get<std::string>(rp, "rope_type", "default"); k != "default") FAIL("%s: RoPE %s", path.c_str(), k.c_str());
  const double theta = get<double>(rp, "rope_theta", get<double>(t, "rope_theta", 500000.0));
  bool seen[2] = {false, false};
  m.theta[0] = theta;
  m.theta[1] = 0;
  if (t.contains("layer_rope_theta") && t["layer_rope_theta"].is_array())
    for (int l = 0; l < c.layers; l++) {
      const double v = t["layer_rope_theta"].at(l).get<double>();
      const int k = !c.windowed[l];
      if (seen[k] && v != m.theta[k]) FAIL("%s: layers of one kind with positions of different bases", path.c_str());
      m.theta[k] = v, seen[k] = true;
    }
  c.rope_theta = theta;
  m.qf = get<float>(t, "qk_scale_factor", 3.87f);
  m.post_eps = (float)get<double>(t, "post_norm_eps", 1e-8);
  m.out = (float)get<double>(t, "output_multiplier", 1.0);
  c.gm.cap = (float)get<double>(t, "final_logit_softcapping", 0.0);
}

std::string muse_summary(const Config& c) {
  auto turn = [&](int k) { return c.ms.theta[k] ? strf("RoPE theta %g", c.ms.theta[k]) : std::string("no positions"); };
  return strf("%s: %d layers, hidden %d, vocab %d, attn %dx%d/%d kv, a gate a channel, window %d on %d layers (%s), %s on the others, ffn %d, logits x %g capped at %g", c.model_type.c_str(), c.layers,
              c.hidden, c.vocab, c.heads, c.head_dim, c.kv_heads, c.window, c.n_windowed(), turn(0).c_str(), turn(1).c_str(), c.ffn, c.ms.out, c.gm.cap);
}

// The makers trained their INT4 and NVFP4 models with K / V of these layers in four bits, each in a form of its own (arch/kv4.h), the windowed ones in bf16; ours stay in bf16 unless --kv asks for one of them
static bool four_wide(const Config& c) { return (c.arch == Arch::Qwen35 || c.arch == Arch::Qwen35Moe) && c.head_dim == 2 * kern::KV4_D && !c.qsa() && !c.loop.on() && !c.frames.on && !c.ssm.on && !c.wide.on; }
kern::KvFmt full_kv_fmt(const Config& c, const LoadOpts& o) {
  if (!o.kv || c.chonk.on || *o.kv == WT::BF16) return kern::KvFmt::BF16;
  // (Qwen's layers of full attention too, whose makers have no such form: arch/kv4.h, heads of 256)
  const bool wide = four_wide(c);
  if (c.qsa()) FAIL("--kv: %s reads %d keys a layer whatever the context's length: --kv ram takes its K / V out of the VRAM, no other type", c.model_type.c_str(), c.idx_budget);
  if (!c.muse() && !wide) FAIL("--kv: %s keeps its K / V in bf16, no other type", c.model_type.c_str());
  if (*o.kv != WT::I4) FAIL("--kv: %s has its K / V in bf16, int4 or nvfp4", c.model_type.c_str());
  if (!wide && c.head_dim != kern::KV4_D) FAIL("--kv in four bits: heads of %d, not %d", kern::KV4_D, c.head_dim);
  return o.kv_nvfp4 ? kern::KvFmt::NV4 : kern::KvFmt::I4;
}

void Model::muse_check() {
  if (!kern::llm_win_dim_ok(c_.head_dim)) FAIL("heads of %d unsupported", c_.head_dim);
  if (c_.kv_heads < 1 || c_.heads % c_.kv_heads || c_.ffn % 16 || c_.hidden % 16) FAIL("%d heads on %d, hidden %d, ffn %d unsupported", c_.heads, c_.kv_heads, c_.hidden, c_.ffn);
  rtab_ = std::make_shared<RopeTab>();
  Rope r;
  for (int k = 0; k < 2; k++) {
    if (c_.ms.theta[k]) rtab_->f[k] = rope_inv_freq(r, c_.ms.theta[k], c_.head_dim, &rtab_->ms[k]);
    else rtab_->f[k].assign(8, 0.f);  // (the least number of pairs the kernels take; they turn by nothing)
  }
}

void Model::load_muse_layer(int l, Layer& L) {
  const std::string p = strf("layers.%d.", l), a = p + "self_attn.", f = p + "mlp.";
  const int D = c_.head_dim, nq = c_.heads * D, nkv = c_.kv_heads * D, H = c_.hidden;
  // what the file has for the layer and this graph does not use would be left out without a word
  std::vector<std::string> use = {"input_layernorm.weight", "post_attention_layernorm.weight", "pre_feedforward_layernorm.weight", "post_feedforward_layernorm.weight",
                                  "self_attn.q_proj.weight", "self_attn.k_proj.weight", "self_attn.v_proj.weight", "self_attn.gate_proj.weight", "self_attn.o_proj.weight",
                                  "mlp.gate_proj.weight", "mlp.up_proj.weight", "mlp.down_proj.weight"};
  if (src_->gguf()) use.push_back("self_attn.q_norm.weight"), use.push_back("self_attn.k_norm.weight");
  for (const std::string& n : src_->names())
    if (n.compare(0, p.size(), p) == 0) {
      const std::string r = Source::part_of(n.substr(p.size()));
      if (std::find(use.begin(), use.end(), r) == use.end()) FAIL("%s: no part of a %s layer", n.c_str(), c_.model_type.c_str());
    }
  const WConv dc = o_.dense.conv(WT::BF16);
  // rows of [q | k | v | gate]
  L.qkv = lin_of({a + "q_proj", a + "k_proj", a + "v_proj", a + "gate_proj"}, dc, llm_place());
  L.o = lin_of({a + "o_proj"}, dc, llm_place());
  L.gate_up = lin_of({f + "gate_proj", f + "up_proj"}, dc, llm_place(RowPlace::Swiglu));
  L.down = lin_of({f + "down_proj"}, dc, llm_place());
  if (L.qkv.N != 2 * nq + 2 * nkv || L.qkv.K != H || L.o.K != nq || L.o.N != H || L.gate_up.N != 2 * c_.ffn || L.down.K != c_.ffn) FAIL("layer %d: weights do not fit the configuration", l);
  // q's and k's norms have no weights; the factor on the scores goes onto q's (a GGUF file has it there already)
  std::vector<float> qn(D, c_.ms.qf), kn(D, 1.f);
  if (src_->gguf() && src_->has(a + "q_norm.weight")) qn = host_f32(*src_, a + "q_norm.weight"), kn = host_f32(*src_, a + "k_norm.weight");
  if ((int)qn.size() != D || (int)kn.size() != D) FAIL("layer %d: q / k norms", l);
  L.qn = upload(qn, false);
  L.kn = upload(kn, false);
  // the norms' weights are stored less 1 in the published files, with it in GGUF ones
  const float one = src_->gguf() ? 0.f : 1.f;
  L.ln1 = load_vec(*src_, p + "input_layernorm.weight", one);
  L.ln2 = load_vec(*src_, p + "pre_feedforward_layernorm.weight", one);
  L.gm = std::make_unique<GemmaL>();
  L.gm->pn1 = load_vec(*src_, p + "post_attention_layernorm.weight", one);
  L.gm->pn2 = load_vec(*src_, p + "post_feedforward_layernorm.weight", one);
}

// ---------------- a pass ----------------
void Model::muse_rows(Rows& R) {
  const int M = R.M, n0 = (int)rtab_->f[0].size(), n1 = (int)rtab_->f[1].size();
  rtab_->want(R.pos, 0);
  float* a = R.room<float>(R.cs, (size_t)M * n0 * 2);
  for (int m = 0; m < M; m++) memcpy(a + (size_t)m * n0 * 2, rtab_->row(R.pos[m]), (size_t)n0 * 8);
  float* b = R.room<float>(R.cs_full, (size_t)M * n1 * 2);
  for (int m = 0; m < M; m++) memcpy(b + (size_t)m * n1 * 2, rtab_->row(R.pos[m]) + n0 * 2, (size_t)n1 * 8);
}

// the embedding's rows e [M][hidden] behind their norm, as factors; rows from elsewhere (a picture's) had theirs there. A token's is always the same: made once
void Model::muse_scales(Rows& R, const bf16_t* e) {
  if (emb_norms_.empty()) emb_norms_.assign(c_.vocab, 0.f);
  std::vector<int> todo;
  for (int m = 0; m < R.M; m++)
    if (R.tok[m] >= 0 && !emb_norms_[R.tok[m]]) todo.push_back(m), emb_norms_[R.tok[m]] = -1.f;
  parallel_ranges((int64_t)todo.size(), 16, [&](int64_t a, int64_t b) {
    for (int64_t i = a; i < b; i++) {
      const bf16_t* r = e + (size_t)todo[i] * c_.hidden;
      double q = 0;
      for (int k = 0; k < c_.hidden; k++) {
        const double v = bf2f(r[k]);
        q += v * v;
      }
      emb_norms_[R.tok[todo[i]]] = (float)(1.0 / std::sqrt(q / c_.hidden + c_.eps));
    }
  });
  std::vector<float> s(R.M, 1.f);
  for (int m = 0; m < R.M; m++)
    if (R.tok[m] >= 0) s[m] = emb_norms_[R.tok[m]];
  R.put(R.d_escale, s);
}

// The norm behind a sublayer has an eps of its own (post_norm_eps), so this is a stage of its own in a step. (With both eps in the prologue that does it together with the next norm, as Gemma's
// steps have it: 1.10 of the time at one row of int4, the same elsewhere, 2026-12-28)
void Model::muse_settle(Resid& r) {
  if (!r.o) return;
  if (!rt::seg_post_norm_add(r.x, r.o, r.w->as<float>(), r.s, r.M, c_.hidden, c_.ms.post_eps))
    kern::post_norm_add(r.x, r.o, c_.hidden, r.w->as<float>(), r.s, r.M, c_.hidden, c_.ms.post_eps, st_main());
  r.o = nullptr;
}

float* Model::muse_attn(const Layer& L, Resid& r, const Rows& R) {
  const int M = R.M, H = c_.hidden, D = c_.head_dim, nq = c_.heads * D, nkv = c_.kv_heads * D, ld = L.qkv.N;
  QAct qa, qo;
  muse_settle(r);
  quant_act(qa, r.x, H, M, H, kern::Pro::RMSNormW, L.ln1.as<float>(), c_.eps, L.qkv, act(o_.dense, L.qkv));
  DBuf qkv((size_t)M * ld * 2), q((size_t)M * nq * 2), ob((size_t)M * nq * 2);
  lin(L.qkv, qa, M, qkv.get(), ld, kern::OutMode::StoreBF16);
  kern::QkvW c;
  c.x = qkv.as<bf16_t>(); c.ld = ld; c.M = M; c.heads = c_.heads; c.kv_heads = c_.kv_heads; c.D = D; c.rot = D;
  c.qw = L.qn.as<float>(); c.kw = L.kn.as<float>();
  c.eps = c_.eps;
  c.cs = (L.win ? R.cs : R.cs_full).as<float>(); c.pairs = (int)rtab_->f[!L.win].size();
  c.slot = R.d_slot.as<int>(); c.pos = R.d_pos.as<int>();
  c.q_out = q.as<bf16_t>(); c.ldq = nq; c.kv = kv_of(L);
  if (!rt::seg_qkv_cache_w(c)) kern::qkv_cache_w(c, st_main());
  attn_rows({c.kv, c_.heads, D, L.win ? win_.window : 0, 1.f / std::sqrt((float)D)}, q.as<bf16_t>(), ob.as<bf16_t>(), R);
  kern::GateRowsA g;
  g.x = ob.as<bf16_t>(); g.ldx = nq; g.M = M; g.N = nq;
  g.g = c.x + nq + 2 * nkv; g.ldg = ld;
  if (!rt::seg_gate_rows(g)) kern::gate_rows(g, st_main());
  quant_act(qo, ob.get(), nq, M, nq, kern::Pro::BF16, nullptr, 0.f, L.o, act(o_.dense, L.o));
  float* const o = r.out();
  lin(L.o, qo, M, o, H, kern::OutMode::StoreF32);
  return o;
}

float* Model::muse_ffn(const Layer& L, int l, Resid& r, const Rows& R) {
  const int M = R.M, H = c_.hidden, F = c_.ffn;
  QAct qa, qd;
  hold(l, 1);
  muse_settle(r);
  quant_act(qa, r.x, H, M, H, kern::Pro::RMSNormW, L.ln2.as<float>(), c_.eps, L.gate_up, act(o_.dense, L.gate_up));
  const kern::Layout hl = act_in_layout(L.down, act(o_.dense, L.down), WT::BF16, false, &L.gate_up, M);  // (a prefill's rows as `down` reads them)
  const GluRows h(L.gate_up, M, (size_t)kern::lay_bytes(hl, M, (int64_t)F * 2));
  lin_swiglu(L.gate_up, qa, M, h.as<bf16_t>(), F, hl);
  hold(l, 2);
  quant_act(qd, h.get(), F, M, F, kern::Pro::BF16, nullptr, 0.f, L.down, act(o_.dense, L.down), false, hl);
  float* const o = r.out();
  lin(L.down, qd, M, o, H, kern::OutMode::StoreF32);
  return o;
}

// dsum: the block drafter's rows (draft_tap)
DBuf Model::muse_layers(DBuf x, Rows& R, const float** at, DBuf& dsum) {
  const int H = c_.hidden, M = R.M;
  Resid r;
  r.M = M;
  r.x = x.as<float>();
  for (DBuf& b : r.buf) b = DBuf((size_t)M * H * 4 * (M <= kern::kSegSkinnyMaxRows ? 2 : 1));
  for (int l = 0; l < c_.layers; l++) {
    Layer& L = layers_[l];
    hold(l, 0);
    prof("embed+other");
    float* o = muse_attn(L, r, R);
    r.o = o; r.w = &L.gm->pn1; r.s = 1.f;
    prof("attn");
    o = muse_ffn(L, l, r, R);
    r.o = o; r.w = &L.gm->pn2; r.s = 1.f;
    prof("ffn");
    if (draft_ && draft_reads(l + 1)) {
      muse_settle(r);
      draft_tap(l + 1, r.x, nullptr, M, dsum);
    }
    if (!dump_.empty()) muse_settle(r);
    dump_rows(l, r.x, M);
    let_go(l);
  }
  muse_settle(r);
  *at = r.x;
  for (DBuf& b : r.buf)
    if (r.x >= b.as<float>() && r.x < b.as<float>() + b.size() / 4) return std::move(b);
  return x;
}

}  // namespace korat::llm
