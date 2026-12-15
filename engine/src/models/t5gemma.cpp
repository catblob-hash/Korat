// T5Gemma encoder, see t5gemma.h.
#include "core/os.h"
#include "models/t5gemma.h"
#include "runtime/datapath/uploader.h"
#include "runtime/ops.h"
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <nlohmann/json.hpp>

namespace korat {

namespace kv = kern::vidu;

void T5GemmaEncoder::load_layer(int i, Layer& L) {
  const SafeTensors& st = *st_;
  const std::string p = pre_ + strf("layers.%d.", i);
  L.qkv = load_linear_cat(st, {p + "self_attn.q_proj", p + "self_attn.k_proj", p + "self_attn.v_proj"}, conv_);
  L.o = load_linear(st, p + "self_attn.o_proj", conv_);
  L.gate_up = load_linear_cat(st, {p + "mlp.gate_proj", p + "mlp.up_proj"}, conv_);
  L.down = load_linear(st, p + "mlp.down_proj", conv_);
  L.n1 = load_vec_f32(st, p + "pre_self_attn_layernorm.weight", 0, 1.f);
  L.n2 = load_vec_f32(st, p + "post_self_attn_layernorm.weight", 0, 1.f);
  L.n3 = load_vec_f32(st, p + "pre_feedforward_layernorm.weight", 0, 1.f);
  L.n4 = load_vec_f32(st, p + "post_feedforward_layernorm.weight", 0, 1.f);
}

void T5GemmaEncoder::load(const std::string& path, const WConv& conv, WT act, size_t budget) {
  if (loaded_ && path == path_ && conv == conv_) {
    act_ = act;
    return;
  }
  unload();
  Timer t;
  const bool dir = os::is_dir(path);
  const std::string root = dir ? path : path.substr(0, os::last_sep(path));
  nlohmann::json cfg = nlohmann::json::object();
  if (std::ifstream f(root + "/config.json"); f) {
    cfg = nlohmann::json::parse(f);
    if (cfg.contains("encoder")) cfg = cfg["encoder"];
  }
  st_ = std::make_unique<SafeTensors>(path);
  const SafeTensors& st = *st_;
  for (const char* p : {"model.encoder.", "encoder.", ""})
    if (st.has(std::string(p) + "embed_tokens.weight") && st.has(std::string(p) + "layers.0.self_attn.q_proj.weight")) {
      pre_ = p;
      break;
    }
  if (!st.has(pre_ + "layers.0.self_attn.q_proj.weight")) FAIL("%s: no T5Gemma encoder weights", path.c_str());
  const TInfo& emb = st.info(pre_ + "embed_tokens.weight");
  if (emb.dt != DT::BF16) FAIL("%s: bf16 embeddings expected", path.c_str());
  vocab_ = (int)emb.shape[0];
  D_ = (int)emb.shape[1];
  HD_ = cfg.value("head_dim", 256);
  H_ = (int)st.info(pre_ + "layers.0.self_attn.q_proj.weight").shape[0] / HD_;
  KVH_ = (int)st.info(pre_ + "layers.0.self_attn.k_proj.weight").shape[0] / HD_;
  F_ = (int)st.info(pre_ + "layers.0.mlp.gate_proj.weight").shape[0];
  eps_ = cfg.value("rms_norm_eps", 1e-6f);
  theta_ = cfg.value("rope_theta", 10000.f);
  scale_ = (float)std::pow((double)cfg.value("query_pre_attn_scalar", HD_), -0.5);
  if (cfg.value("hidden_activation", std::string("gelu_pytorch_tanh")) != "gelu_pytorch_tanh")
    FAIL("%s: hidden_activation %s", path.c_str(), cfg.value("hidden_activation", std::string()).c_str());
  int n = 0;
  while (st.has(pre_ + strf("layers.%d.self_attn.q_proj.weight", n))) n++;
  conv_ = conv;
  act_ = act;
  layers_.clear();
  layers_.resize(n);
  auto layer_bytes = [&](int i) {
    const std::string p = pre_ + strf("layers.%d.", i);
    size_t b = 0;
    for (auto it = st.all().lower_bound(p); it != st.all().end() && it->first.rfind(p, 0) == 0; ++it)
      b += it->second.shape.size() == 2 ? (size_t)it->second.numel() * kern::dt_bits(conv_.to) / 8 : it->second.nbytes;
    return b;
  };
  size_t used = 0;
  {
    UploadBatch batch;
    {
      UploadBatch::Use use(batch);
      for (int i = 0; i < n; i++) {
        const size_t lb = layer_bytes(i);
        if (used + lb > budget) {
          layers_[i].streamed = true;
          n_streamed_++;
          continue;
        }
        load_layer(i, layers_[i]);
        used += lb;
      }
    }
    batch.wait();
  }
  final_norm_ = load_vec_f32(st, pre_ + "norm.weight", 0, 1.f);
  sync();
  bytes_ = used;
  path_ = path;
  loaded_ = true;
  LOGI("T5Gemma encoder loaded from %s: %d layers (%d streamed from the file), hidden %d, heads %d/%d x %d, %s, %.2f GiB "
       "on GPU in %.0f ms",
       path.c_str(), n, n_streamed_, D_, H_, KVH_, HD_, mode_desc().c_str(), used / 1073741824.0, t.ms());
}

void T5GemmaEncoder::unload() {
  layers_.clear();
  final_norm_.reset();
  st_.reset();
  n_streamed_ = 0;
  bytes_ = 0;
  loaded_ = false;
  path_.clear();
}

std::string T5GemmaEncoder::mode_desc() const {
  Linear l;
  l.wt = conv_.to;
  StagePrec p;
  p.w = conv_.to;
  p.a = act_;
  std::string s = prec_desc(l, p);
  if (n_streamed_) s += strf(", %d/%zu layers streamed", n_streamed_, layers_.size());
  return s;
}

std::vector<float> T5GemmaEncoder::encode(const std::vector<int>& ids) {
  if (!loaded_) FAIL("T5Gemma encoder not loaded");
  const int M = (int)ids.size();
  if (M == 0) FAIL("T5Gemma: empty prompt");
  if (M > 4096) FAIL("T5Gemma: %d tokens > 4096", M);
  const int D = D_, nq = H_ * HD_, nkv = KVH_ * HD_, ld = nq + 2 * nkv;
  const SafeTensors& st = *st_;
  // embeddings * bf16(sqrt(hidden)), in bf16
  std::vector<bf16_t> x0((size_t)M * D);
  {
    const bf16_t* emb = (const bf16_t*)st.data(pre_ + "embed_tokens.weight");
    const float norm = bf2f(f2bf((float)std::sqrt((double)D)));
    for (int i = 0; i < M; i++) {
      if (ids[i] < 0 || ids[i] >= vocab_) FAIL("T5Gemma: token id %d outside the vocabulary", ids[i]);
      const bf16_t* r = emb + (size_t)ids[i] * D;
      for (int k = 0; k < D; k++) x0[(size_t)i * D + k] = f2bf(bf2f(r[k]) * norm);
    }
  }
  // rotary tables, bf16 [M][HD] (cat(freqs, freqs)): inv_freq = 1 / theta^(2i / d) in fp32, freqs = inv_freq * pos
  DBuf cosb, sinb;
  {
    std::vector<bf16_t> c((size_t)M * HD_), s((size_t)M * HD_);
    const int half = HD_ / 2;
    std::vector<float> inv(half);
    for (int i = 0; i < half; i++) inv[i] = 1.f / std::pow(theta_, (float)(2 * i) / (float)HD_);
    for (int t = 0; t < M; t++)
      for (int i = 0; i < half; i++) {
        const float f = inv[i] * (float)t;
        const bf16_t cv = f2bf(std::cos(f)), sv = f2bf(std::sin(f));
        c[(size_t)t * HD_ + i] = c[(size_t)t * HD_ + i + half] = cv;
        s[(size_t)t * HD_ + i] = s[(size_t)t * HD_ + i + half] = sv;
      }
    cosb = upload(c);
    sinb = upload(s);
  }
  DBuf x = upload(x0), hn((size_t)M * D * 2), qkv((size_t)M * ld * 2), att((size_t)M * nq * 2), y((size_t)M * D * 2),
       gu((size_t)M * 2 * F_ * 2), hf((size_t)M * F_ * 2);
  auto lin = [&](const Linear& l, const bf16_t* in, int64_t ldi, bf16_t* out, int64_t ldo) {
    kern::GemmOut o;
    o.out = out;
    o.ldo = ldo;
    o.mode = kern::OutMode::StoreBF16;
    linear_any(l, in, ldi, M, o, act_for(l.wt, act_));
  };
  // x = bf16(x + bf16(rmsnorm(y) * (1 + w)))
  auto resid = [&](const DBuf& w) {
    kv::norm_mod(y.as<bf16_t>(), D, M, D, w.as<float>(), nullptr, eps_, y.as<bf16_t>(), D, st_main());
    kern::add_bf16(x.as<bf16_t>(), y.as<bf16_t>(), x.as<bf16_t>(), (int64_t)M * D, st_main());
  };
  Layer tmp[2];
  UploadBatch reads[2];
  const int nl = (int)layers_.size();
  auto issue = [&](int l) {
    if (l >= nl || !layers_[l].streamed) return;
    tmp[l & 1] = Layer();
    UploadBatch::Use use(reads[l & 1]);
    load_layer(l, tmp[l & 1]);
  };
  issue(0);
  for (int l = 0; l < nl; l++) {
    issue(l + 1);
    if (layers_[l].streamed) reads[l & 1].wait();
    const Layer& L = layers_[l].streamed ? tmp[l & 1] : layers_[l];
    kv::norm_mod(x.as<bf16_t>(), D, M, D, L.n1.as<float>(), nullptr, eps_, hn.as<bf16_t>(), D, st_main());
    lin(L.qkv, hn.as<bf16_t>(), D, qkv.as<bf16_t>(), ld);
    kv::rope_hf(qkv.as<bf16_t>(), ld, M, H_, HD_, cosb.as<bf16_t>(), sinb.as<bf16_t>(), st_main());
    kv::rope_hf(qkv.as<bf16_t>() + nq, ld, M, KVH_, HD_, cosb.as<bf16_t>(), sinb.as<bf16_t>(), st_main());
    kern::AttnArgs at;
    const bf16_t* b = qkv.as<bf16_t>();
    at.q = b; at.q_ts = ld; at.q_hs = HD_;
    at.ka = b + nq; at.va = b + nq + nkv; at.a_ts = ld; at.a_hs = HD_; at.lenA = M;
    at.kb = at.ka; at.vb = at.va; at.b_ts = ld; at.b_hs = HD_; at.lenB = 0;
    at.o = att.as<bf16_t>(); at.o_ts = nq; at.o_hs = HD_;
    at.Mq = M; at.heads = H_; at.heads_per_kv = H_ / KVH_; at.d = HD_; at.scale = scale_;
    rt::attention(at, st_main());
    lin(L.o, att.as<bf16_t>(), nq, y.as<bf16_t>(), D);
    resid(L.n2);
    kv::norm_mod(x.as<bf16_t>(), D, M, D, L.n3.as<float>(), nullptr, eps_, hn.as<bf16_t>(), D, st_main());
    lin(L.gate_up, hn.as<bf16_t>(), D, gu.as<bf16_t>(), 2 * F_);
    kv::gelu_tanh_mul(gu.as<bf16_t>(), 2 * F_, M, F_, hf.as<bf16_t>(), F_, st_main());
    lin(L.down, hf.as<bf16_t>(), F_, y.as<bf16_t>(), D);
    resid(L.n4);
    // KORAT_T5_DUMP=<file>: every layer's output appended, bf16 [layers][M][D] (debugging against the reference)
    if (const char* dp = std::getenv("KORAT_T5_DUMP")) {
      const std::vector<bf16_t> h = download<bf16_t>(x.get(), (size_t)M * D);
      if (FILE* f = std::fopen(dp, l ? "ab" : "wb")) {
        std::fwrite(h.data(), 2, h.size(), f);
        std::fclose(f);
      }
    }
  }
  kv::norm_mod(x.as<bf16_t>(), D, M, D, final_norm_.as<float>(), nullptr, eps_, hn.as<bf16_t>(), D, st_main());
  const std::vector<bf16_t> h = download<bf16_t>(hn.get(), (size_t)M * D);
  std::vector<float> out(h.size());
  for (size_t i = 0; i < h.size(); i++) out[i] = bf2f(h[i]);
  return out;
}

}  // namespace korat
