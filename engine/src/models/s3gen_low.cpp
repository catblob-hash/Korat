// The transformer blocks of S3Gen's U-Net in the formats of the DiTs (bf16, int8 ..), a choice (S3Gen::load's StagePrec): the official code runs them in fp32, and so does s3gen_flow.cpp.
// Rows [B L][C] in fp32 between the blocks; linears, activations and attention as in models/vit.cpp, but for heads wider together than the rows.
#include <cmath>
#include "models/s3gen_parts.h"

namespace korat {

namespace {
void fit(DBuf& b, size_t n) { if (b.size() < n) b = DBuf(n); }
}  // namespace

void S3Low::load(const SafeTensors& st, const std::vector<std::string>& blocks, const StagePrec& p) {
  *this = S3Low();
  prec = p;
  const WConv conv = p.conv();
  auto lin = [&](const std::vector<std::string>& n, sched::WeightUse use, bool pad) {
    RowPlace at;
    at.use = use; at.pad = pad;
    Linear l = load_linear_placed(st, n, conv, st.has(n[0] + ".bias"), at);
    bytes += l.w.size() + l.ws.size() + l.bias.size();
    return l;
  };
  for (const std::string& b : blocks) {
    Block k;
    k.qkv = lin({b + "attn1.to_q", b + "attn1.to_k", b + "attn1.to_v"}, sched::WeightUse::DitQkv, false);
    k.out = lin({b + "attn1.to_out.0"}, sched::WeightUse::Other, false);
    k.up = lin({b + "ff.net.0.proj"}, sched::WeightUse::Other, false);
    k.down = lin({b + "ff.net.2"}, sched::WeightUse::Other, k.up.N % 2048 == 0);
    k.n1w = load_vec_f32(st, b + "norm1.weight"); k.n1b = load_vec_f32(st, b + "norm1.bias");
    k.n2w = load_vec_f32(st, b + "norm3.weight"); k.n2b = load_vec_f32(st, b + "norm3.bias");
    v.push_back(std::move(k));
  }
}

void S3Low::open(int B, int T, int L) const {
  if (B_ == B && T_ == T && L_ == L) return;
  std::vector<int> r((size_t)2 * B * L);  // a sequence's rows read its first T
  for (int m = 0; m < B * L; m++) { r[m] = m / L * L; r[(size_t)B * L + m] = r[m] + T; }
  lo_hi_ = upload(r);
  B_ = B; T_ = T; L_ = L;
}

void S3Low::run(size_t i, float* x) const {
  hipStream_t st = st_main();
  const Block& b = v[i];
  const int M = B_ * L_, C = b.qkv.K, I = b.qkv.N / 3, H = I / 64, F = b.up.N, keys = (M + 63) / 64 * 64;
  Work& w = w_;
  // ---- attention ----
  const WT act = prec.act(b.qkv.wt);
  quant_act_seg(w.qa, x, C, M, C, 0, M, kern::Pro::LayerNormAB, b.n1w.as<float>(), b.n1b.as<float>(), 1e-5f, b.qkv, act);
  fit(w.q, (size_t)M * I * 2); fit(w.k, (size_t)M * I * 2);
  if (w.vt.size() < (size_t)I * keys * 2 || w.M != M) { fit(w.vt, (size_t)I * keys * 2); w.vt.zero(); w.M = M; }  // (whole tiles of 64 keys are read)
  kern::QKVEpi e;
  e.hd = 64; e.H = H; e.rope_il = 1;
  e.q = w.q.as<bf16_t>(); e.k = w.k.as<bf16_t>(); e.ldq = e.ldk = I; e.vt = w.vt.as<bf16_t>(); e.vt_ds = keys; e.vt_hs = 64ll * keys;
  if (!linear_qkv_asm(b.qkv, w.qa, e)) {
    fit(w.rows, (size_t)M * 3 * I * 2); fit(w.v, (size_t)M * I * 2);
    kern::GemmOut o;
    o.out = w.rows.get(); o.ldo = 3 * I; o.mode = kern::OutMode::StoreBF16;
    linear(b.qkv, w.qa, o);
    kern::QKVArgs a;
    a.qkv = w.rows.as<bf16_t>(); a.ld = 3 * I; a.M = M; a.Hq = a.Hk = H; a.D = 64; a.rope_half = 1;
    a.q = e.q; a.ldq = I; a.k = e.k; a.ldk = I; a.v = w.v.as<bf16_t>(); a.ldv = I;
    kern::qkv_norm_rope(a, st);
    kern::transpose_bf16(w.v.as<bf16_t>(), M, I, I, e.vt, keys, st);
  }
  kern::AttnArgs at{};
  at.q = e.q; at.q_ts = I; at.q_hs = 64; at.ka = at.kb = e.k; at.va = at.vb = e.vt; at.a_ts = at.b_ts = I; at.a_hs = at.b_hs = 64; at.lenA = M; at.lenB = 0;
  at.v_trans = true; at.a_vhs = at.b_vhs = e.vt_hs; at.a_vds = at.b_vds = keys;
  at.Mq = M; at.heads = at.kv_heads = H; at.heads_per_kv = 1; at.d = 64; at.scale = 0.125f;
  if (B_ > 1 || T_ < L_) { at.kv_lo = lo_hi_.as<int>(); at.kv_hi = at.kv_lo + M; }
  const kern::Layout ol = act_in_layout(b.out, act, WT::BF16, false, nullptr, M);
  const int64_t old = ol == kern::Layout::Rows ? act_ld(b.out, WT::BF16) : I;
  fit(w.o, act_in_bytes(M, old + 64));
  attn_out(at, w.o, old, 64, 0, ol);
  rt::attention(at, st);
  quant_act(w.qa, w.o.get(), old, M, I, kern::Pro::BF16, nullptr, 0.f, b.out, act, false, ol);
  kern::GemmOut o;
  o.out = x; o.ldo = C; o.mode = kern::OutMode::AddF32;
  linear(b.out, w.qa, o);
  // ---- feed-forward ----
  const WT up = prec.act(b.up.wt), down = prec.act(b.down.wt);
  const kern::Layout hl = act_in_layout(b.down, down, WT::BF16, false, &b.up);
  const int64_t hld = hl == kern::Layout::Rows ? act_ld(b.down, WT::BF16) : F;
  fit(w.h, act_in_bytes(M, hld + 64));
  quant_act_seg(w.qa, x, C, M, C, 0, M, kern::Pro::LayerNormAB, b.n2w.as<float>(), b.n2b.as<float>(), 1e-5f, b.up, up);
  kern::GemmOut g;
  g.out = w.h.get(); g.ldo = hld; g.mode = kern::OutMode::StoreBF16; g.ol = hl; g.act = kern::Act::GeluErf;
  linear(b.up, w.qa, g);
  quant_act(w.qh, w.h.get(), hld, M, F, kern::Pro::BF16, nullptr, 0.f, b.down, down, false, hl);
  linear(b.down, w.qh, o);
}

}  // namespace korat
