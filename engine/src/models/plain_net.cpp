#include "models/plain_net.h"
#include <algorithm>
#include <cmath>
#include "core/common.h"
#include "models/rows.h"
#include "runtime/ops.h"
#include "arch/asr_step.h"
#include "runtime/sched/attn_dims.h"
#include "runtime/sched/attn_win.h"
#include "runtime/sched/common.h"
#include "runtime/sched/gemm.h"
#include "runtime/seg.h"

namespace korat {

using rows::pack;
using rows::place;

Linear PlainNet::linear_of(const SafeTensors& st, const std::string& name, bool bias) const { return rows::load(st, {name}, prec_, bias); }
Linear PlainNet::turned(const SafeTensors& st, const std::string& name) const { return rows::turned(st, name, prec_); }
Linear PlainNet::of_rows(const uint16_t* r, int N, int K) const { return rows::of(r, N, K, prec_); }

void PlainNet::load(const SafeTensors& st, const std::string& prefix, const Cfg& c, const StagePrec& prec) {
  c_ = c;
  prec_ = prec;
  if (c.gpt2) {
    c_.biases = true;
    c_.qk_norm = false;
    c_.inv_freq.assign(c.D / 2, 0.f);
  }
  if (c_.biases && (c.H > 2048 || c.H % 8)) FAIL("%s: biases on rows of %d", st.path().c_str(), c.H);
  if (c.H < 16 || c.layers < 1 || c.kv_heads < 1 || c.heads % c.kv_heads || c.ffn % 16 || !kern::llm_dim_ok(c.D))
    FAIL("%s: %d / %d heads of %d, feed-forward of %d: not supported", st.path().c_str(), c.heads, c.kv_heads, c.D, c.ffn);
  if (c_.inv_freq.empty())
    for (int i = 0; i < c.D / 2; i++) c_.inv_freq.push_back(1.f / std::pow((float)c.theta, (float)(2 * i) / (float)c.D));
  const WConv conv = prec.conv(WT::BF16);
  layers_.clear();
  layers_.resize(c.layers);
  bytes_ = 0;
  if (c.gpt2) {
    for (int l = 0; l < c.layers; l++) {
      Layer& L = layers_[l];
      const std::string p = strf("%sh.%d.", prefix.c_str(), l);
      L.ln1 = load_vec_f32(st, p + "ln_1.weight"); L.s1 = load_vec_f32(st, p + "ln_1.bias");
      L.ln2 = load_vec_f32(st, p + "ln_2.weight"); L.s2 = load_vec_f32(st, p + "ln_2.bias");
      L.qkv = turned(st, p + "attn.c_attn"); L.qb = load_vec_f32(st, p + "attn.c_attn.bias");
      L.o = turned(st, p + "attn.c_proj"); L.ob = load_vec_f32(st, p + "attn.c_proj.bias");
      L.gate_up = turned(st, p + "mlp.c_fc"); L.ub = load_vec_f32(st, p + "mlp.c_fc.bias");
      L.down = turned(st, p + "mlp.c_proj"); L.db = load_vec_f32(st, p + "mlp.c_proj.bias");
      if (L.qkv.N != 3 * c.H || L.qkv.K != c.H || c.heads * c.D != c.H || c.kv_heads != c.heads || L.gate_up.N != c.ffn || L.down.N != c.H) FAIL("%s: %s has weights of another shape than GPT-2's", st.path().c_str(), p.c_str());
      for (const Linear* q : {&L.qkv, &L.o, &L.gate_up, &L.down}) bytes_ += q->bytes();
    }
    norm_ = load_vec_f32(st, prefix + "ln_f.weight");
    norm_s_ = load_vec_f32(st, prefix + "ln_f.bias");
    return;
  }
  for (int l = 0; l < c.layers; l++) {
    Layer& L = layers_[l];
    const std::string p = strf("%slayers.%d.", prefix.c_str(), l), a = p + "self_attn.", f = p + "mlp.";
    L.ln1 = load_vec_f32(st, p + "input_layernorm.weight");
    L.ln2 = load_vec_f32(st, p + "post_attention_layernorm.weight");
    if (c.qk_norm) {
      L.qn = load_vec_f32(st, a + "q_norm.weight");
      L.kn = load_vec_f32(st, a + "k_norm.weight");
    }
    L.qkv = load_linear_placed(st, {a + "q_proj", a + "k_proj", a + "v_proj"}, conv, false, place());
    L.o = load_linear_placed(st, {a + "o_proj"}, conv, false, place());
    L.gate_up = load_linear_placed(st, {f + "gate_proj", f + "up_proj"}, conv, false, place(RowPlace::Swiglu));
    L.down = load_linear_placed(st, {f + "down_proj"}, conv, false, place());
    if (L.qkv.N != (c.heads + 2 * c.kv_heads) * c.D || L.qkv.K != c.H || L.o.K != c.heads * c.D || L.o.N != c.H || L.gate_up.N != 2 * c.ffn || L.down.K != c.ffn)
      FAIL("%s: %s has weights of another shape than its configuration", st.path().c_str(), p.c_str());
    if (c.feeds) {
      L.kv = load_linear_placed(st, {a + "k_proj", a + "v_proj"}, conv, false, place());
      pack(L.kv, false);
      bytes_ += L.kv.bytes();
    }
    pack(L.qkv, false);
    pack(L.o, false);
    pack(L.gate_up, true);
    pack(L.down, false);
    for (const Linear* q : {&L.qkv, &L.o, &L.gate_up, &L.down}) bytes_ += q->bytes();
    if (c.biases) {
      auto bias = [&](const std::string& n, int N, std::vector<float>& to) {
        const std::vector<float> v = st.has(n + ".bias") ? st.to_f32(n + ".bias") : std::vector<float>(N, 0.f);
        if ((int)v.size() != N) FAIL("%s: %s.bias has %zu values", st.path().c_str(), n.c_str(), v.size());
        to.insert(to.end(), v.begin(), v.end());
      };
      std::vector<float> qb, ob, db;
      bias(a + "q_proj", c.heads * c.D, qb); bias(a + "k_proj", c.kv_heads * c.D, qb); bias(a + "v_proj", c.kv_heads * c.D, qb);
      bias(a + "o_proj", c.H, ob);
      bias(f + "down_proj", c.H, db);
      L.qb = upload(qb, false); L.ob = upload(ob, false); L.db = upload(db, false);
    }
  }
  norm_ = load_vec_f32(st, prefix + "norm.weight");
}

// ---------------- the cache ----------------
void PlainNet::open(int slots, int cap, int pages) {
  slots_ = slots;
  maxp_ = (cap + kern::KV_PAGE - 1) / kern::KV_PAGE;
  tab_.assign((size_t)slots * maxp_, 0);
  held_.assign(slots, 0);
  first_.assign(slots, 0);
  free_.clear();
  pages_ = 0;
  k_ = DBuf();
  v_ = DBuf();
  grow(std::max(pages, 1));
}

void PlainNet::grow(int pages) {
  if (pages <= pages_) return;
  const size_t pb = page_bytes() / 2 / c_.layers;  // a page of a layer, K or V
  DBuf k((size_t)c_.layers * pages * pb, false), v((size_t)c_.layers * pages * pb, false);
  // (the attention reads whole pages; what lies behind a sequence's rows takes no part, but must be numbers)
  k.zero();
  v.zero();
  if (pages_)
    for (DBuf* b : {&k, &v})
      HIP_CHECK(hipMemcpy2DAsync(b->get(), pages * pb, (b == &k ? k_ : v_).get(), pages_ * pb, pages_ * pb, c_.layers, hipMemcpyDeviceToDevice, st_main()));
  sync();
  k_ = std::move(k);
  v_ = std::move(v);
  for (int p = pages - 1; p >= pages_; p--) free_.push_back(p);
  pages_ = pages;
}

void PlainNet::take(int slot, int len) {
  const int need = (len + kern::KV_PAGE - 1) / kern::KV_PAGE;
  if (slot < 0 || slot >= slots_ || need > maxp_) FAIL("a sequence of %d rows does not fit %d", len, cap());
  while (held_[slot] < need) {
    if (free_.empty()) grow(pages_ + std::max(16, pages_ / 2));
    tab_[(size_t)slot * maxp_ + held_[slot]++] = free_.back();
    free_.pop_back();
  }
}

void PlainNet::drop(int slot) {
  for (int i = held_[slot] - 1; i >= first_[slot]; i--) free_.push_back(tab_[(size_t)slot * maxp_ + i]);
  held_[slot] = first_[slot] = 0;
}

void PlainNet::slide(int slot, int len) {
  if (!c_.window) return;
  const int first = std::min(std::max(0, len - c_.window + 1) / kern::KV_PAGE, held_[slot]);
  for (int& i = first_[slot]; i < first; i++) free_.push_back(tab_[(size_t)slot * maxp_ + i]);
}

void PlainNet::rope(int pos, float* cs) const {
  for (int i = 0; i < c_.D / 2; i++) {
    const float a = (float)pos * c_.inv_freq[i];
    cs[2 * i] = (float)std::cos((double)a);
    cs[2 * i + 1] = (float)std::sin((double)a);
  }
}

// ---------------- the layers ----------------
void PlainNet::lin(const Linear& L, const QAct& qa, int M, void* out, int64_t ldo, kern::OutMode mode) const { rows::lin(L, qa, M, out, ldo, mode); }

void PlainNet::project(const Linear& L, const float* x, int M, void* y, int64_t ldy, kern::OutMode mode) const {
  QAct qa;
  if (c_.gpt2) {
    DBuf rows((size_t)M * c_.H * 2);
    last_norm(const_cast<float*>(x), M, rows.as<bf16_t>(), c_.H);  // (it adds the last layer's bias to x)
    quant_act(qa, rows.get(), c_.H, M, c_.H, kern::Pro::BF16, nullptr, 0.f, L, prec_.act(L.wt));
    return lin(L, qa, M, y, ldy, mode);
  }
  quant_act(qa, x, c_.H, M, c_.H, kern::Pro::RMSNormW, norm_.as<float>(), c_.eps, L, prec_.act(L.wt));
  lin(L, qa, M, y, ldy, mode);
}

void PlainNet::plain(const Linear& L, const bf16_t* x, int64_t ldx, int M, void* y, int64_t ldy, kern::OutMode mode) const {
  if (L.wt != WT::BF16 || L.group) FAIL("PlainNet::plain: a linear in another format than bf16");
  QAct qa;
  qa.x = x; qa.ld = ldx; qa.M = M; qa.K = L.K;
  lin(L, qa, M, y, ldy, mode);
}

// the rows of x behind their norm as the activations of L; add: what the sublayer before still owes them (biases)
void PlainNet::norm_into(QAct& qa, DBuf& rows, const Linear& L, const DBuf& w, const DBuf* add, float* x, int M, const DBuf* shift) const {
  const int H = c_.H;
  if (!c_.biases) return quant_act(qa, x, H, M, H, kern::Pro::RMSNormW, w.as<float>(), c_.eps, L, prec_.act(L.wt));
  rows = DBuf((size_t)M * H * 2);
  kern::LnRows n;
  n.x = x; n.ldx = H; n.add = add ? add->as<float>() : nullptr; n.w = w.as<float>(); n.b = shift && *shift ? shift->as<float>() : nullptr; n.eps = c_.eps; n.M = M; n.H = H; n.y = rows.get(); n.ldy = H;
  if (!rt::seg_ln_rows(n)) kern::ln_rows(n, st_main());
  quant_act(qa, rows.get(), H, M, H, kern::Pro::BF16, nullptr, 0.f, L, prec_.act(L.wt));
}

void PlainNet::last_norm(float* x, int M, bf16_t* y, int64_t ldy) const {
  if (c_.biases) {
    kern::LnRows n;
    n.x = x; n.ldx = c_.H; n.add = layers_.back().db.as<float>(); n.w = norm_.as<float>(); n.b = norm_s_ ? norm_s_.as<float>() : nullptr; n.eps = c_.eps; n.M = M; n.H = c_.H; n.y = y; n.ldy = ldy;
    if (!rt::seg_ln_rows(n)) kern::ln_rows(n, st_main());
    return;
  }
  kern::QuantArgs q;
  q.x = x; q.ldx = c_.H; q.M = M; q.K = c_.H; q.pro = kern::Pro::RMSNormW; q.vec = norm_.as<float>(); q.eps = c_.eps; q.group = 0;
  q.xr = y; q.ldxr = ldy;
  if (!rt::seg_norm_rows(q)) kern::quant_rows(q, st_main());
}

// a pass's rows [q | k | v]: q as the attention reads it, k and v in the layer's pages
void PlainNet::cache_rows(const Layer& L, int l, const Rows& r, const void* qkv, int64_t ld, bf16_t* q, kern::KvPages& kv) const {
  const int M = r.M, D = c_.D;
  const size_t lb = (size_t)pages_ * c_.kv_heads * kern::KV_PAGE * D;  // elements of a layer's pages
  kv.k = k_.as<bf16_t>() + l * lb; kv.v = v_.as<bf16_t>() + l * lb;
  kv.ptab = const_cast<int*>(d_tab_); kv.maxp = maxp_; kv.kv_heads = c_.kv_heads;
  kern::QkvW c;
  if (c_.biases) c.xf = (const float*)qkv, c.bias = L.qb.as<float>();
  else c.x = (const bf16_t*)qkv;
  c.ld = ld; c.M = M; c.heads = c_.heads; c.kv_heads = c_.kv_heads; c.D = D; c.rot = D;
  if (c_.qk_norm) c.qw = L.qn.as<float>(), c.kw = L.kn.as<float>();
  c.eps = c_.eps; c.cs = r.cs; c.slot = r.slot; c.pos = r.pos;
  c.q_out = q; c.ldq = c_.heads * D; c.kv = kv;
  if (c_.window) {
    if (!rt::seg_qkv_cache_w(c)) kern::qkv_cache_w(c, st_main());
  } else {
    if (!rt::seg_qkv_cache_d(c)) kern::qkv_cache_d(c, st_main());
  }
}

void PlainNet::feed(const float* h, const Rows& r) const {
  if (!c_.feeds || c_.biases) FAIL("internal: a network that takes no rows from outside");
  const int M = r.M, H = c_.H, nq = c_.heads * c_.D, ld = nq + 2 * c_.kv_heads * c_.D;
  DBuf qkv((size_t)M * ld * 2), q((size_t)M * nq * 2);  // (nobody writes or reads the queries)
  for (int l = 0; l < c_.layers; l++) {
    const Layer& L = layers_[l];
    QAct qa;
    quant_act(qa, h, H, M, H, kern::Pro::RMSNormW, L.ln1.as<float>(), c_.eps, L.kv, prec_.act(L.kv.wt));
    lin(L.kv, qa, M, qkv.as<bf16_t>() + nq, ld, kern::OutMode::StoreBF16);
    kern::KvPages kv;
    cache_rows(L, l, r, qkv.get(), ld, q.as<bf16_t>(), kv);
  }
}

void PlainNet::attn(const Layer& L, int l, float* x, const Rows& r) const {
  const int M = r.M, H = c_.H, D = c_.D, nq = c_.heads * D, ld = nq + 2 * c_.kv_heads * D;
  QAct qa;
  DBuf rows;
  norm_into(qa, rows, L.qkv, L.ln1, l ? &layers_[l - 1].db : nullptr, x, M, &L.s1);
  DBuf qkv((size_t)M * ld * (c_.biases ? 4 : 2)), q((size_t)M * nq * 2), ob((size_t)M * nq * 2);
  lin(L.qkv, qa, M, qkv.get(), ld, c_.biases ? kern::OutMode::StoreF32 : kern::OutMode::StoreBF16);
  kern::KvPages kv;
  cache_rows(L, l, r, qkv.get(), ld, q.as<bf16_t>(), kv);
  const float scale = 1.f / std::sqrt((float)D);
  if (r.nd && c_.window) {
    kern::AttnDecW a;
    a.q = q.as<bf16_t>(); a.ldq = nq; a.kv = kv; a.slot = r.slot; a.len = r.len;
    a.items = r.nd; a.heads = c_.heads; a.D = D; a.max_len = r.max_len; a.scale = scale; a.window = c_.window;
    a.out = ob.as<bf16_t>(); a.ldo = nq;
    sched::attn_dec_w_plan(a);
    DBuf scr(kern::attn_dec_d_scratch(a.items, a.heads, D, a.ns));
    a.scratch = scr.as<float>();
    if (!rt::seg_attn_decode_w(a)) kern::attn_decode_w(a, st_main());
  } else if (r.nd) {
    kern::AttnDecD a;
    a.q = q.as<bf16_t>(); a.ldq = nq; a.kv = kv; a.slot = r.slot; a.len = r.len;
    a.items = r.nd; a.heads = c_.heads; a.D = D; a.max_len = r.max_len; a.scale = scale;
    a.out = ob.as<bf16_t>(); a.ldo = nq;
    sched::attn_dec_d_plan(a);
    DBuf scr(kern::attn_dec_d_scratch(a.items, a.heads, D, a.ns));
    a.scratch = scr.as<float>();
    if (!rt::seg_attn_decode_d(a)) kern::attn_decode_d(a, st_main());
  }
  for (auto& g : r.pre) {
    kern::AttnPreW a;
    a.q = q.as<bf16_t>() + (int64_t)g.r0 * nq; a.ldq = nq; a.kv = kv; a.slot = g.slot; a.start = g.start; a.n = g.n; a.heads = c_.heads; a.D = D; a.scale = scale;
    a.out = ob.as<bf16_t>() + (int64_t)g.r0 * nq; a.ldo = nq;
    if (c_.window) {
      a.window = c_.window;
      sched::attn_pre_w_plan(a);
      kern::attn_prefill_w(a, st_main());
      continue;
    }
    sched::attn_pre_d_plan(a);
    kern::attn_prefill_d(a, st_main());
  }
  QAct qo;
  quant_act(qo, ob.get(), nq, M, nq, kern::Pro::BF16, nullptr, 0.f, L.o, prec_.act(L.o.wt));
  lin(L.o, qo, M, x, H, kern::OutMode::AddF32);
}

void PlainNet::ffn(const Layer& L, const DBuf& ln2, float* x, int M) const {
  const int H = c_.H, F = c_.ffn;
  QAct qa;
  DBuf rows;
  norm_into(qa, rows, L.gate_up, ln2, &L.ob, x, M, &L.s2);
  if (c_.gpt2) {
    DBuf v((size_t)M * F * 4), g((size_t)M * F * 2);
    lin(L.gate_up, qa, M, v.get(), F, kern::OutMode::StoreF32);
    kern::ActRows a;
    a.x = v.as<float>(); a.ldx = F; a.b = L.ub.as<float>(); a.fn = kern::Act::GeluTanh; a.M = M; a.N = F; a.y = g.as<bf16_t>(); a.ldy = F;
    if (!rt::seg_act_rows(a)) kern::act_rows(a, st_main());
    QAct qd;
    quant_act(qd, g.get(), F, M, F, kern::Pro::BF16, nullptr, 0.f, L.down, prec_.act(L.down.wt));
    lin(L.down, qd, M, x, H, kern::OutMode::AddF32);
    return;
  }
  rows::mlp(L.gate_up, L.down, qa, M, x, H, prec_);
}

void PlainNet::run(float* x, const Rows& r, const std::vector<DBuf>* ln2) const {
  for (int l = 0; l < c_.layers; l++) {
    attn(layers_[l], l, x, r);
    ffn(layers_[l], ln2 ? (*ln2)[l] : layers_[l].ln2, x, r.M);
  }
}

}  // namespace korat
