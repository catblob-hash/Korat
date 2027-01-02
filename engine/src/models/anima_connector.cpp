#include "models/anima_connector.h"
#include <algorithm>
#include <cmath>
#include "runtime/ops.h"

namespace korat {

constexpr int kRes = 128;  // the resampler's heads

std::vector<float> rope_words(int n, int hd);  // (anima_dit.cpp: the adapter's 1-D RoPE table)

std::string AnimaConnector::inside(const SafeTensors& st) {
  for (const char* p : {"net.", "", "model.diffusion_model.", "diffusion_model."})
    if (st.has(std::string(p) + "anima_v2_connector.quality_anchor.layer_mix_logits")) return std::string(p) + "anima_v2_connector.";
  return "";
}

void AnimaConnector::load_cross(const SafeTensors& st, const std::string& norms_q, const std::string& norms_s, const std::string& att, int i, std::vector<Cross>& out) {
  const WConv keep{WT::BF16};
  const std::string n = strf("%d.", i), a = att + n;
  Cross c;
  c.qnorm = load_vec_f32(st, norms_q + n + "weight");
  c.snorm = load_vec_f32(st, norms_s + n + "weight");
  c.qn = load_vec_f32(st, a + "q_norm.weight");
  c.kn = load_vec_f32(st, a + "k_norm.weight");
  c.q = load_linear(st, a + "q_proj", keep, false);
  c.kv = load_linear_placed(st, {a + "k_proj", a + "v_proj"}, keep, false, {});
  c.o = load_linear(st, a + "o_proj", keep, false);
  if (c.q.K != AD_ || c.q.N != AD_ || c.kv.N != 2 * AD_ || c.o.K != AD_ || c.o.N != AD_) FAIL("%s: a connector of another width", st.path().c_str());
  bytes_ += c.q.bytes() + c.kv.bytes() + c.o.bytes();
  out.push_back(std::move(c));
}

void AnimaConnector::load(const SafeTensors& st, const std::string& prefix, int blocks, int ad, int hd) {
  unload();
  AD_ = ad, HD_ = hd;
  const WConv keep{WT::BF16};
  const bool second = st.has(prefix + "semantic_resampler.query_tokens");
  const std::string A = prefix + (second ? "quality_anchor." : "");
  const std::vector<float> logits = st.to_f32(A + "layer_mix_logits");
  if (logits.size() != (size_t)blocks * kLayers) FAIL("%s: a connector for %zu adapter blocks and layers, the model has %d", st.path().c_str(), logits.size(), blocks);
  for (int i = 0; i < blocks; i++) {
    std::vector<float> m(kLayers);
    double sum = 0;
    for (int j = 0; j < kLayers; j++) sum += exp((double)logits[(size_t)i * kLayers + j]);
    for (int j = 0; j < kLayers; j++) m[j] = bf2f(f2bf((float)(exp((double)logits[(size_t)i * kLayers + j]) / sum)));
    mix_.push_back(std::move(m));
    load_cross(st, A + "query_norms.", A + "source_norms.", A + "semantic_attentions.", i, anchor_);
  }
  SD_ = anchor_[0].kv.K;
  if (!second) return;
  for (int i = 0; i < blocks; i++) load_cross(st, prefix + "v2_query_norms.", prefix + "v2_semantic_norms.", prefix + "v2_attentions.", i, bank_);
  const std::string R = prefix + "semantic_resampler.";
  const TInfo& q = st.info(R + "query_tokens");
  RD_ = (int)q.shape.back(), NQ_ = (int)(q.numel() / RD_);
  query_ = st.to_f32(R + "query_tokens");
  layer_emb_ = st.to_f32(R + "layer_embeddings");
  t1_ = load_linear(st, R + "time_mlp.0", keep);
  t2_ = load_linear(st, R + "time_mlp.2", keep);
  out_ = load_linear(st, R + "output_projection", keep, false);
  onw_ = load_vec_f32(st, R + "output_norm.weight"), onb_ = load_vec_f32(st, R + "output_norm.bias");
  bytes_ += t1_.bytes() + t2_.bytes() + out_.bytes();
  RowPlace glu;
  glu.kind = RowPlace::Swiglu;  // [gate; value]
  for (int i = 0; st.has(R + strf("blocks.%d.source_norm.weight", i)); i++) {
    const std::string b = R + strf("blocks.%d.", i);
    Block B;
    B.sw = load_vec_f32(st, b + "source_norm.weight"), B.sb = load_vec_f32(st, b + "source_norm.bias");
    B.cq = load_linear(st, b + "cross_attention.q_proj", keep, false);
    B.ckv = load_linear_placed(st, {b + "cross_attention.k_proj", b + "cross_attention.v_proj"}, keep, false, {});
    B.co = load_linear(st, b + "cross_attention.o_proj", keep, false);
    B.sqkv = load_linear_placed(st, {b + "self_attention.q_proj", b + "self_attention.k_proj", b + "self_attention.v_proj"}, keep, false, {});
    B.so = load_linear(st, b + "self_attention.o_proj", keep, false);
    B.up = load_linear_placed(st, {b + "mlp_in"}, keep, false, glu);
    B.down = load_linear(st, b + "mlp_out", keep, false);
    B.mod = load_linear(st, b + "time_modulation", keep);
    RF_ = B.down.K;
    if (B.cq.N != RD_ || B.ckv.K != SD_ || B.ckv.N != 2 * RD_ || B.sqkv.N != 3 * RD_ || B.up.N != 2 * RF_ || B.mod.N != 6 * RD_) FAIL("%s: unexpected shapes in resampler block %d", st.path().c_str(), i);
    for (const Linear* l : {&B.cq, &B.ckv, &B.co, &B.sqkv, &B.so, &B.up, &B.down, &B.mod}) bytes_ += l->bytes();
    res_.push_back(std::move(B));
  }
  if (res_.empty() || RD_ % kRes || layer_emb_.size() != (size_t)kLayers * SD_ || out_.N != AD_ || t1_.K != RD_) FAIL("%s: a connector of another shape", st.path().c_str());
}

static kern::AttnArgs keys_of(const bf16_t* k, int64_t kts, const bf16_t* vt, int64_t ldv, int n, int N, int hd) {
  kern::AttnArgs at;
  at.ka = k; at.va = vt; at.a_ts = kts; at.a_hs = hd; at.lenA = n; at.a_vhs = (int64_t)hd * ldv; at.a_vds = ldv;
  at.kb = at.ka; at.vb = at.va; at.b_ts = kts; at.b_hs = hd; at.lenB = 0; at.b_vhs = at.a_vhs; at.b_vds = at.a_vds;
  at.v_trans = true;
  at.heads = N / hd; at.heads_per_kv = 1; at.kv_heads = N / hd; at.d = hd; at.scale = 1.f / sqrtf((float)hd);
  return at;
}

// [k | v] of rows that are normed already or by the act stage `qa` holds; kn, cs: RMSNorm of the keys and their RoPE (none: as they come out)
static KeysValues keys_values(const Linear& lin, QAct& qa, int n, int hd, const float* kn, const float* cs) {
  const int N = lin.N / 2;
  DBuf kv((size_t)n * 2 * N * 2);
  kern::GemmOut go;
  go.out = kv.get(); go.ldo = 2 * N; go.mode = kern::OutMode::StoreBF16;
  linear(lin, qa, go);
  KeysValues r;
  r.n = n, r.ldv = (n + 63) / 64 * 64;
  r.vt = DBuf((size_t)N * r.ldv * 2);
  r.vt.zero();
  if (kn) {
    r.k = DBuf((size_t)n * N * 2), r.kts = N;
    DBuf v((size_t)n * N * 2);
    kern::QKVArgs qk;
    qk.qkv = kv.as<bf16_t>(); qk.ld = 2 * N; qk.M = n; qk.Hq = 0; qk.Hk = N / hd; qk.D = hd;
    qk.kw = kn; qk.eps = 1e-6f; qk.cs = cs; qk.rope_half = 1;
    qk.k = r.k.as<bf16_t>(); qk.ldk = N; qk.v = v.as<bf16_t>(); qk.ldv = N;
    kern::qkv_norm_rope(qk, st_main());
    kern::transpose_bf16(v.as<bf16_t>(), n, N, N, r.vt.as<bf16_t>(), r.ldv, st_main());
  } else {
    kern::transpose_bf16(kv.as<bf16_t>() + N, n, N, 2 * N, r.vt.as<bf16_t>(), r.ldv, st_main());
    r.tiles.fill(keys_of(kv.as<bf16_t>(), 2 * N, r.vt.as<bf16_t>(), r.ldv, n, N, hd), false);
    r.vt = DBuf();
  }
  return r;
}

static void attention_to(const bf16_t* q, int64_t qts, int M, int N, int hd, const KeysValues& kv, DBuf& o) {
  kern::AttnArgs at = keys_of(kv.k.as<bf16_t>(), kv.kts, kv.vt.as<bf16_t>(), kv.ldv, kv.n, N, hd);
  at.q = q; at.q_ts = qts; at.q_hs = hd;
  at.o = o.as<bf16_t>(); at.o_ts = N; at.o_hs = hd;
  at.Mq = M;
  if (hd == kRes) kern::attention_ring2(at, kv.tiles.kv(), {}, std::max(0, rt::attention_ring_produced(at)), st_main());
  else rt::attention(at, st_main());
}

static void add_out(const Linear& lin, const DBuf& in, int M, DBuf& x) {
  QAct qa;
  quant_act(qa, in.get(), lin.K, M, lin.K, kern::Pro::BF16, nullptr, 0.f, lin, WT::BF16);
  kern::GemmOut go;
  go.out = x.get(); go.ldo = lin.N; go.mode = kern::OutMode::AddF32;
  linear(lin, qa, go);
}

std::shared_ptr<AnimaConnector::Prompt> AnimaConnector::prepare(const std::vector<float>& sem, int Ls) {
  if (!loaded()) FAIL("no connector loaded");
  if (Ls < 1 || sem.size() != (size_t)kLayers * Ls * SD_) FAIL("%zu values of the second text encoder for %d words of %d", sem.size(), Ls, SD_);
  auto p = std::make_shared<Prompt>();
  p->Ls = Ls;
  std::vector<float> s(sem.size());
  for (size_t i = 0; i < s.size(); i++) s[i] = bf2f(f2bf(sem[i]));  // (handed on in bf16, as the makers' node does)
  const size_t n = (size_t)Ls * SD_;
  DBuf cs = upload(rope_words(Ls, HD_));
  for (size_t b = 0; b < anchor_.size(); b++) {
    std::vector<float> m(n, 0.f);
    for (int j = 0; j < kLayers; j++)
      for (size_t i = 0; i < n; i++) m[i] += s[j * n + i] * mix_[b][j];
    DBuf d = upload(m);
    QAct qa;
    quant_act(qa, d.get(), SD_, Ls, SD_, kern::Pro::RMSNormW, anchor_[b].snorm.as<float>(), 1e-6f, anchor_[b].kv, WT::BF16);
    p->anchor.push_back(keys_values(anchor_[b].kv, qa, Ls, HD_, anchor_[b].kn.as<float>(), cs.as<float>()));
    sync();
  }
  if (timed()) {
    for (int j = 0; j < kLayers; j++)
      for (size_t i = 0; i < n; i++) s[j * n + i] += layer_emb_[(size_t)j * SD_ + i % SD_];
    DBuf d = upload(s);
    const int M = kLayers * Ls;
    for (auto& B : res_) {
      QAct qa;
      quant_act_seg(qa, d.as<float>(), SD_, M, SD_, 0, M, kern::Pro::LayerNormAB, B.sw.as<float>(), B.sb.as<float>(), 1e-5f, B.ckv, WT::BF16);
      p->res.push_back(keys_values(B.ckv, qa, M, kRes, nullptr, nullptr));
    }
    sync();
  }
  return p;
}

const AnimaConnector::Mod& AnimaConnector::modulation(float sigma) {
  if (auto it = mods_.find(sigma); it != mods_.end()) return it->second;
  if (mods_.size() > 200) mods_.clear();
  const int R = RD_, half = R / 2;
  auto row = [&](const Linear& lin, const std::vector<float>& v) {
    std::vector<uint16_t> b(v.size());
    for (size_t i = 0; i < v.size(); i++) b[i] = f2bf(v[i]);
    DBuf x = upload(b), y((size_t)lin.N * 4);
    QAct qa;
    quant_act(qa, x.get(), lin.K, 1, lin.K, kern::Pro::BF16, nullptr, 0.f, lin, WT::BF16);
    kern::GemmOut o;
    o.out = y.get(); o.ldo = lin.N; o.mode = kern::OutMode::StoreF32;
    linear(lin, qa, o);
    sync();
    return download<float>(y.get(), lin.N);
  };
  auto silu = [](std::vector<float> v) {
    for (float& f : v) f = bf2f(f2bf(f)), f = f / (1.f + expf(-f));
    return v;
  };
  std::vector<float> e(R);
  for (int i = 0; i < half; i++) {
    const float f = expf(-logf(10000.f) * (float)i / (float)half), a = sigma * 1000.f * f;
    e[i] = cosf(a), e[half + i] = sinf(a);
  }
  const std::vector<float> t = silu(row(t2_, silu(row(t1_, e))));
  std::vector<float> a((size_t)res_.size() * 3 * R), b(a.size());
  for (size_t l = 0; l < res_.size(); l++) {
    const std::vector<float> m = row(res_[l].mod, t);  // (scale, shift) of the cross-attention, the self-attention, the MLP
    for (int k = 0; k < 3; k++)
      for (int i = 0; i < R; i++) a[(l * 3 + k) * R + i] = 1.f + m[(size_t)2 * k * R + i], b[(l * 3 + k) * R + i] = m[(size_t)(2 * k + 1) * R + i];
  }
  return mods_[sigma] = {upload(a, false), upload(b, false)};
}

std::vector<KeysValues> AnimaConnector::bank(const Prompt& p, float sigma) {
  if (!timed()) return {};
  const int R = RD_, M = NQ_;
  const Mod& md = modulation(sigma);
  DBuf x = upload(query_), q((size_t)M * R * 2), qkv((size_t)M * 3 * R * 2), o((size_t)M * R * 2), h((size_t)M * RF_ * 2);
  const int ldv = (M + 63) / 64 * 64;
  DBuf vt((size_t)R * ldv * 2);
  vt.zero();
  KeysValues own;
  kern::GemmOut go;
  go.mode = kern::OutMode::StoreBF16;
  for (size_t l = 0; l < res_.size(); l++) {
    const Block& B = res_[l];
    QAct qa;
    auto norm = [&](const Linear& lin, int k) {
      quant_act_seg(qa, x.as<float>(), R, M, R, 0, M, kern::Pro::LayerNormAB, md.a.as<float>() + (l * 3 + k) * R, md.b.as<float>() + (l * 3 + k) * R, 1e-5f, lin, WT::BF16);
    };
    norm(B.cq, 0);
    go.out = q.get(); go.ldo = R;
    linear(B.cq, qa, go);
    attention_to(q.as<bf16_t>(), R, M, R, kRes, p.res[l], o);
    add_out(B.co, o, M, x);
    norm(B.sqkv, 1);
    go.out = qkv.get(); go.ldo = 3 * R;
    linear(B.sqkv, qa, go);
    kern::transpose_bf16(qkv.as<bf16_t>() + 2 * R, M, R, 3 * R, vt.as<bf16_t>(), ldv, st_main());
    own.n = M;
    own.tiles.fill(keys_of(qkv.as<bf16_t>() + R, 3 * R, vt.as<bf16_t>(), ldv, M, R, kRes), false);
    attention_to(qkv.as<bf16_t>(), 3 * R, M, R, kRes, own, o);
    add_out(B.so, o, M, x);
    norm(B.up, 2);
    linear_glu_rows(B.up, qa, 0, M, h.get(), RF_, false, kern::Glu::Silu, GemmExtra{});
    add_out(B.down, h, M, x);
  }
  // the rows: LayerNorm, projection, then each block's norm and keys and values
  DBuf y((size_t)M * AD_ * 4), cs = upload(rope_words(M, HD_));
  {
    QAct qa;
    quant_act_seg(qa, x.as<float>(), R, M, R, 0, M, kern::Pro::LayerNormAB, onw_.as<float>(), onb_.as<float>(), 1e-5f, out_, WT::BF16);
    go.out = y.get(); go.ldo = AD_; go.mode = kern::OutMode::StoreF32;
    linear(out_, qa, go);
  }
  std::vector<KeysValues> kv;
  for (auto& c : bank_) {
    QAct qa;
    quant_act(qa, y.get(), AD_, M, AD_, kern::Pro::RMSNormW, c.snorm.as<float>(), 1e-6f, c.kv, WT::BF16);
    kv.push_back(keys_values(c.kv, qa, M, HD_, c.kn.as<float>(), cs.as<float>()));
  }
  sync();
  return kv;
}

void AnimaConnector::attend(const Cross& c, DBuf& x, int Lt, const float* cs, const KeysValues& kv) const {
  QAct qa;
  DBuf p((size_t)Lt * AD_ * 2), q((size_t)Lt * AD_ * 2), o((size_t)Lt * AD_ * 2);
  quant_act(qa, x.get(), AD_, Lt, AD_, kern::Pro::RMSNormW, c.qnorm.as<float>(), 1e-6f, c.q, WT::BF16);
  kern::GemmOut go;
  go.out = p.get(); go.ldo = AD_; go.mode = kern::OutMode::StoreBF16;
  linear(c.q, qa, go);
  kern::QKVArgs qk;
  qk.qkv = p.as<bf16_t>(); qk.ld = AD_; qk.M = Lt; qk.Hq = AD_ / HD_; qk.Hk = 0; qk.D = HD_;
  qk.qw = c.qn.as<float>(); qk.eps = 1e-6f; qk.cs = cs; qk.rope_half = 1; qk.q = q.as<bf16_t>(); qk.ldq = AD_;
  kern::qkv_norm_rope(qk, st_main());
  attention_to(q.as<bf16_t>(), AD_, Lt, AD_, HD_, kv, o);
  add_out(c.o, o, Lt, x);
}

void AnimaConnector::behind(int i, DBuf& x, int Lt, const float* cs, const Prompt& p, const std::vector<KeysValues>& bank) const {
  attend(anchor_[i], x, Lt, cs, p.anchor[i]);
  if (!bank.empty()) attend(bank_[i], x, Lt, cs, bank[i]);
}

}  // namespace korat
