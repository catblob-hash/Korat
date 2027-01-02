// umT5-XXL encoder, see umt5.h.
#include "models/umt5.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include "models/host_rows.h"
#include "runtime/datapath/uploader.h"
#include "runtime/ops.h"

namespace korat {

namespace {
constexpr int HD = 64, NB = 32;  // head dim, position buckets
constexpr float kEps = 1e-6f;

struct Names {  // a checkpoint's names; %d: the layer
  const char *emb, *layer, *q, *k, *v, *o, *gate, *up, *down, *n1, *n2, *bias, *norm;
};
const Names kWan{"token_embedding.weight", "blocks.%d.", "attn.q", "attn.k", "attn.v", "attn.o", "ffn.gate.0", "ffn.fc1", "ffn.fc2",
                 "norm1.weight", "norm2.weight", "pos_embedding.embedding.weight", "norm.weight"};
const Names kHf{"shared.weight", "encoder.block.%d.", "layer.0.SelfAttention.q", "layer.0.SelfAttention.k", "layer.0.SelfAttention.v",
                "layer.0.SelfAttention.o", "layer.1.DenseReluDense.wi_0", "layer.1.DenseReluDense.wi_1", "layer.1.DenseReluDense.wo",
                "layer.0.layer_norm.weight", "layer.1.layer_norm.weight", "layer.0.SelfAttention.relative_attention_bias.weight",
                "encoder.final_layer_norm.weight"};
const Names kGguf{"token_embd.weight", "enc.blk.%d.", "attn_q", "attn_k", "attn_v", "attn_o", "ffn_gate", "ffn_up", "ffn_down",  // llama.cpp's
                  "attn_norm.weight", "ffn_norm.weight", "attn_rel_b.weight", "enc.output_norm.weight"};
const Names* names_of(const SafeTensors& st) {
  // (every layer with its own position bias: T5 has only the first's)
  for (const Names* n : {&kWan, &kHf, &kGguf})
    if (st.has(strf(n->layer, 0) + n->gate + ".weight") && st.has(strf(n->layer, 1) + n->bias)) return n;
  return nullptr;
}
// bucket of a key `rel` positions behind the query
int bucket(int rel) {
  const int a = std::abs(rel), side = rel > 0 ? NB / 2 : 0;
  if (a < NB / 4) return side + a;
  const int e = NB / 4, far = e + (int)(logf((float)a / e) / log(128.0 / e) * (NB / 2 - e));
  return side + std::min(far, NB / 2 - 1);
}
}  // namespace

bool Umt5Encoder::is_umt5(const SafeTensors& st) { return names_of(st) != nullptr; }

void Umt5Encoder::load(const std::string& path, const WConv& conv, size_t budget) {
  if (loaded_ && path == path_ && conv == conv_) return;
  unload();
  Timer t;
  auto stp = std::make_shared<SafeTensors>(path);
  const SafeTensors& st = *stp;
  const Names* nm = names_of(st);
  if (!nm) FAIL("%s is not a umT5 encoder", path.c_str());
  auto pre = [&](int i) { return strf(nm->layer, i); };
  emb_.open(st, nm->emb);
  D_ = emb_.cols;
  int n = 0;
  while (st.has(pre(n) + nm->q + ".weight")) n++;
  H_ = linear_nk(st, pre(0) + nm->q).first / HD;
  F_ = linear_nk(st, pre(0) + nm->up).first;
  conv_ = conv;
  layers_.clear();
  layers_.resize(n);

  sync();
  device_trim();
  datapath::UnitStack::Fit fit;
  fit.free = budget;
  if (budget == 0) fit.force = n;
  fit.what = "umT5";
  std::vector<std::vector<LinearSpec>> specs;
  std::vector<std::vector<Linear*>> lins;
  RowPlace dit;
  for (int i = 0; i < n; i++) {
    Layer& L = layers_[i];
    const std::string p = pre(i);
    specs.push_back({{{p + nm->q, p + nm->k, p + nm->v}, false, dit}, {{p + nm->o}, false, dit}, {{p + nm->gate, p + nm->up}, false, dit}, {{p + nm->down}, false, dit}});
    lins.push_back({&L.qkv, &L.o, &L.gate_up, &L.down});
  }
  const std::string stem = pre(0).substr(0, pre(0).size() - 2);  // "blocks." of "blocks.0."
  stack_.begin(std::make_shared<LinearBlockSource>(stp, conv, std::move(specs), std::move(lins)),
               datapath::UnitStack::plan(block_bytes(st, stem, n, conv), fit), false);
  UploadBatch batch;
  {
    UploadBatch::Use use(batch);
    for (int i = 0; i < n; i++) {
      Layer& L = layers_[i];
      stack_.load(i);
      L.n1 = load_vec_f32(st, pre(i) + nm->n1);
      L.n2 = load_vec_f32(st, pre(i) + nm->n2);
      HostTable b;
      b.open(st, pre(i) + nm->bias);
      L.bias.resize((size_t)b.rows * b.cols);
      for (int r = 0; r < b.rows; r++) b.row(r, L.bias.data() + (size_t)r * b.cols);
      if (L.bias.size() != (size_t)NB * H_) FAIL("%s: unexpected position bias of layer %d", path.c_str(), i);
    }
    final_norm_ = load_vec_f32(st, nm->norm);
  }
  batch.wait();
  sync();
  stack_.finish();
  bytes_ = stack_.slot_bytes();
  for (auto& L : layers_)
    for (Linear* l : {&L.qkv, &L.o, &L.gate_up, &L.down}) bytes_ += l->bytes();
  st_ = stp;
  path_ = path;
  loaded_ = true;
  LOGI("umT5 loaded from %s: %d layers (%d streamed), width %d, %d heads, %s, %.2f GiB on GPU, %.0f ms", path.c_str(), n,
       stack_.n_streamed(), D_, H_, mode_desc().c_str(), bytes_ / 1073741824.0, t.ms());
}

void Umt5Encoder::unload() {
  stack_.clear();
  layers_.clear();
  final_norm_.reset();
  st_.reset();
  bytes_ = 0;
  loaded_ = false;
  path_.clear();
}

void Umt5Encoder::park() {
  if (!loaded_) return;
  stack_.ws().demote(SIZE_MAX);
  stack_.ws().release_slots();
}

std::string Umt5Encoder::mode_desc() const {
  if (layers_.empty()) return "";
  std::string s = prec_desc(layers_[0].gate_up, p_);
  if (const int ns = stack_.n_streamed()) s += strf(", %d/%zu layers streamed", ns, layers_.size());
  return s;
}

DBuf Umt5Encoder::encode(const std::vector<int>& ids) {
  if (!loaded_) FAIL("umT5 not loaded");
  const int M = (int)ids.size();
  if (M == 0) FAIL("umT5: empty prompt");
  const int D = D_, W = H_ * HD, ld = 3 * W;
  const int Np = (M + 63) / 64 * 64;  // keys padded with zero rows for the GEMMs' shapes, left out of the softmax
  DBuf x;
  {
    std::vector<float> e((size_t)M * D);
    for (int i = 0; i < M; i++) {
      if (ids[i] < 0 || ids[i] >= emb_.rows) FAIL("umT5: token id %d outside the vocabulary", ids[i]);
      emb_.row(ids[i], e.data() + (size_t)i * D);
    }
    x = upload(e);
  }
  // the module for NVIDIA cards has the bias in its attention (arch/kernels.h AttnArgs::rel); else a head's scores begin with it, and its values are turned for their product
  const bool whole = device::nvidia();
  DBuf qkv((size_t)Np * ld * 2), vt(whole ? 0 : (size_t)W * Np * 2), att((size_t)M * W * 2), gu((size_t)M * 2 * F_ * 2), hf((size_t)M * F_ * 2),
      pr(whole ? 0 : (size_t)M * Np * 2);
  if (Np != M && !whole) {
    HIP_CHECK(hipMemsetAsync(qkv.as<bf16_t>() + (size_t)M * ld, 0, (size_t)(Np - M) * ld * 2, st_main()));
    pr.zero();
  }
  std::vector<int> bk(2 * M - 1);  // of the keys at query + (j - (M - 1))
  for (int j = 0; j < 2 * M - 1; j++) bk[j] = bucket(j - (M - 1));
  std::vector<float> sc(whole ? 0 : (size_t)H_ * M * Np), diag(2 * M - 1);
  QAct qa;
  kern::GemmOut o;
  for (size_t l = 0; l < layers_.size(); l++) {
    stack_.acquire((int)l);
    const Layer& L = layers_[l];
    quant_act(qa, x.get(), D, M, D, kern::Pro::RMSNormW, L.n1.as<float>(), kEps, L.qkv, p_.act(L.qkv.wt));
    o = kern::GemmOut();
    o.out = qkv.get(); o.ldo = ld; o.mode = kern::OutMode::StoreBF16;
    linear(L.qkv, qa, o);
    if (!whole) kern::transpose_bf16(qkv.as<bf16_t>() + 2 * W, Np, W, ld, vt.as<bf16_t>(), Np, st_main());
    if (whole) {
      std::vector<float> rel((size_t)(2 * M - 1) * H_);
      for (int j = 0; j < 2 * M - 1; j++)
        for (int h = 0; h < H_; h++) rel[(size_t)j * H_ + h] = L.bias[(size_t)bk[j] * H_ + h];
      const DBuf r = upload(rel);
      kern::AttnArgs at;
      at.q = qkv.as<bf16_t>(); at.ka = at.q + W; at.va = at.ka + W;
      at.q_ts = at.a_ts = ld; at.q_hs = at.a_hs = at.o_hs = at.d = HD; at.o = att.as<bf16_t>(); at.o_ts = W;
      at.Mq = at.lenA = M; at.lenB = 0; at.heads = at.kv_heads = H_; at.heads_per_kv = 1; at.scale = 1.f;
      at.rel = r.as<float>(); at.rel_ld = H_; at.rel0 = M - 1;
      kern::attention(at, 0, st_main());
    }
    // the scores start as the layer's position bias, one Toeplitz matrix a head
    for (int h = 0; h < H_ && !whole; h++) {
      for (int j = 0; j < 2 * M - 1; j++) diag[j] = L.bias[(size_t)bk[j] * H_ + h];
      for (int r = 0; r < M; r++) memcpy(sc.data() + ((size_t)h * M + r) * Np, diag.data() + (M - 1 - r), (size_t)M * 4);
    }
    DBuf s = whole ? DBuf() : upload(sc);
    for (int h = 0; h < H_ && !whole; h++) {
      float* sh = s.as<float>() + (size_t)h * M * Np;
      kern::GemmOut g;
      g.out = sh; g.ldo = Np; g.mode = kern::OutMode::AddF32;
      rt::gemm_bf16(qkv.as<bf16_t>() + h * HD, ld, qkv.as<bf16_t>() + W + h * HD, ld, M, Np, HD, g, st_main());
      kern::softmax_rows(sh, M, M, Np, 1.f, pr.as<bf16_t>(), Np, st_main());
      g = kern::GemmOut();
      g.out = att.as<bf16_t>() + h * HD; g.ldo = W; g.mode = kern::OutMode::StoreBF16;
      rt::gemm_bf16(pr.as<bf16_t>(), Np, vt.as<bf16_t>() + (size_t)h * HD * Np, Np, M, HD, Np, g, st_main());
    }
    quant_act(qa, att.get(), W, M, W, kern::Pro::BF16, nullptr, 0.f, L.o, p_.act(L.o.wt));
    o = kern::GemmOut();
    o.out = x.get(); o.ldo = D; o.mode = kern::OutMode::AddF32;
    linear(L.o, qa, o);
    quant_act(qa, x.get(), D, M, D, kern::Pro::RMSNormW, L.n2.as<float>(), kEps, L.gate_up, p_.act(L.gate_up.wt));
    o = kern::GemmOut();
    o.out = gu.get(); o.ldo = 2 * F_; o.mode = kern::OutMode::StoreBF16;
    linear(L.gate_up, qa, o);
    kern::vidu::gelu_tanh_mul(gu.as<bf16_t>(), 2 * F_, M, F_, hf.as<bf16_t>(), F_, st_main());
    quant_act(qa, hf.get(), F_, M, F_, kern::Pro::BF16, nullptr, 0.f, L.down, p_.act(L.down.wt));
    o = kern::GemmOut();
    o.out = x.get(); o.ldo = D; o.mode = kern::OutMode::AddF32;
    linear(L.down, qa, o);
    stack_.release((int)l);
    // KORAT_T5_DUMP=<file>: every layer's output appended, fp32 [layers][M][D] (debugging against the reference)
    if (const char* dp = std::getenv("KORAT_T5_DUMP")) {
      const std::vector<float> v = download<float>(x.get(), (size_t)M * D);
      if (FILE* f = std::fopen(dp, l ? "ab" : "wb")) {
        std::fwrite(v.data(), 4, v.size(), f);
        std::fclose(f);
      }
    }
  }
  // the final norm, on the host in fp32 (a few rows)
  std::vector<float> h = download<float>(x.get(), (size_t)M * D);
  const std::vector<float> w = download<float>(final_norm_.get(), D);
  for (int r = 0; r < M; r++) {
    float* v = h.data() + (size_t)r * D;
    double ss = 0;
    for (int k = 0; k < D; k++) ss += (double)v[k] * v[k];
    const float rs = (float)(1.0 / sqrt(ss / D + kEps));
    for (int k = 0; k < D; k++) v[k] *= rs * w[k];
  }
  h2d(x.get(), h.data(), h.size() * 4);
  sync();
  return x;
}

}  // namespace korat
