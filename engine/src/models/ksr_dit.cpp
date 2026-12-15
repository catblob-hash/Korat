#include "models/ksr_dit.h"
#include "runtime/ops.h"
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <nlohmann/json.hpp>

namespace korat {

// the 26 timesteps of the released bundles (transformer/config.json; ComfyUI files carry them in their metadata)
static const float kBaked[26] = {0.005f, 0.01f,  0.015f, 0.02f,   0.025f, 0.035f, 0.05f,   0.07f,  0.086f,
                                 0.1f,   0.118f, 0.134f, 0.15f,   0.17f,  0.18f,  0.1885f, 0.207f, 0.21f,
                                 0.2255f, 0.244f, 0.27f, 0.278f,  0.3f,   0.312f, 0.346f,  0.38f};

static std::string find_prefix(const SafeTensors& st) {
  for (const char* p : {"", "model.diffusion_model.", "diffusion_model.", "transformer."})
    if (st.has(std::string(p) + "time_embed_table") && st.has(std::string(p) + "visual_transformer_blocks.0.xattn_bias_table"))
      return p;
  FAIL("%s does not look like a Kandinsky ImageSR 2.0 (baked) transformer", st.path().c_str());
}

bool KsrDiT::is_ksr(const SafeTensors& st) {
  for (const char* p : {"", "model.diffusion_model.", "diffusion_model.", "transformer."})
    if (st.has(std::string(p) + "time_embed_table") && st.has(std::string(p) + "visual_transformer_blocks.0.xattn_bias_table"))
      return true;
  return false;
}

int KsrDiT::timestep_index(float t) const {
  for (size_t i = 0; i < ts_.size(); i++)
    if (fabsf(ts_[i] - t) <= 1e-6f) return (int)i;
  return -1;
}

void KsrDiT::load(const std::string& path, const WConv& conv) {
  if (loaded_ && path == path_ && conv == conv_) return;
  unload();
  GgTuneScope gg_scope;  // the GGUF linears of this model share one throughput-path threshold
  Timer t;
  SafeTensors st(path);
  const std::string P = find_prefix(st);
  const WConv keep{WT::BF16};
  // config: ComfyUI files carry the transformer config as metadata, the diffusers file in config.json (defaults)
  ts_.assign(kBaked, kBaked + 26);
  lat_size_ = 128;
  {
    const auto& md = st.metadata();
    auto it = md.find("kandinsky-imagesr.transformer_config");
    if (it != md.end()) {
      try {
        auto j = nlohmann::json::parse(it->second);
        if (j.contains("baked_timesteps")) ts_ = j["baked_timesteps"].get<std::vector<float>>();
        if (j.contains("baked_latent_size")) lat_size_ = j["baked_latent_size"].get<int>();
        if (j.contains("axes_dims")) {
          auto a = j["axes_dims"].get<std::vector<int>>();
          if (a.size() == 3) for (int i = 0; i < 3; i++) axes_[i] = a[i];
        }
        if (j.value("visual_cond", false)) FAIL("%s: visual-conditioned ImageSR bundles are not supported", path.c_str());
        if (!j.value("baked_visual_modulation", true)) FAIL("%s: bundle without baked visual modulation", path.c_str());
      } catch (nlohmann::json::exception&) {
      }
    }
  }
  if (axes_[0] + axes_[1] + axes_[2] != HD) FAIL("%s: RoPE axes do not sum to the head dim", path.c_str());
  emb_in = load_linear(st, P + "visual_embeddings.in_layer", keep);
  out_lin = load_linear(st, P + "out_layer.out_layer", keep);
  D_ = emb_in.N;
  H_ = D_ / HD;
  if (emb_in.K != 4 * CIN || out_lin.N != 4 * CIN) FAIL("%s: unexpected ImageSR dimensions", path.c_str());
  time_tab_ = st.to_f32(P + "time_embed_table");
  const int nt = (int)st.info(P + "time_embed_table").shape[0];
  TDIM_ = (int)st.info(P + "time_embed_table").shape[1];
  if (nt != (int)ts_.size()) FAIL("%s: %d baked timesteps but the config lists %zu", path.c_str(), nt, ts_.size());
  outmod_w_ = st.to_f32(P + "out_layer.modulation.out_layer.weight");
  outmod_b_ = st.to_f32(P + "out_layer.modulation.out_layer.bias");
  if ((int)outmod_b_.size() != 2 * D_ || (int)outmod_w_.size() != 2 * D_ * TDIM_) FAIL("%s: unexpected output modulation", path.c_str());
  L_ = 0;
  while (st.has(P + strf("visual_transformer_blocks.%d.xattn_bias_table", L_))) L_++;
  blocks.resize(L_);
  mod_tab_.assign(L_, {});
  xb_tab_.assign(L_, {});
  UploadBatch batch;
  {
    UploadBatch::Use use(batch);
    for (int i = 0; i < L_; i++) {
      const std::string b = P + strf("visual_transformer_blocks.%d.", i);
      Block& B = blocks[i];
      const std::vector<LinearSpec> specs = {
          {{b + "self_attention.to_query", b + "self_attention.to_key", b + "self_attention.to_value"}, true, {}},
          {{b + "self_attention.out_layer"}, true, {}},
          {{b + "feed_forward.in_layer"}, false, {}},
          {{b + "feed_forward.out_layer"}, false, {}}};
      load_block_linears(st, specs, conv, {&B.qkv, &B.out, &B.ff_in, &B.ff_out});
      B.qn = load_vec_f32(st, b + "self_attention.query_norm.weight");
      B.kn = load_vec_f32(st, b + "self_attention.key_norm.weight");
      mod_tab_[i] = st.to_f32(b + "visual_modulation_table");
      xb_tab_[i] = st.to_f32(b + "xattn_bias_table");
      if ((int)mod_tab_[i].size() != nt * 6 * D_ || (int)xb_tab_[i].size() != nt * D_)
        FAIL("%s: unexpected baked tables in block %d", path.c_str(), i);
      if (i == 0) F_ = B.ff_in.N;
    }
  }
  batch.wait();
  sync();
  if (!blocks.empty())  // this model's GGUF throughput-path threshold, timed on its first block
    gg_calibrate(*gg_scope.tune, {&blocks[0].qkv, &blocks[0].out, &blocks[0].ff_in, &blocks[0].ff_out}, path);
  mods_.clear();
  mods_.resize(nt);
  mod_ok_.assign(nt, false);
  bytes_ = emb_in.bytes() + out_lin.bytes();
  for (auto& B : blocks) bytes_ += B.qkv.bytes() + B.out.bytes() + B.ff_in.bytes() + B.ff_out.bytes();
  conv_ = conv;
  path_ = path;
  loaded_ = true;
  const Linear& g = blocks[0].ff_in;
  LOGI("Kandinsky ImageSR DiT loaded from %s: %d blocks %s%s, %d baked timesteps, %.2f GiB on GPU, %.0f ms", path.c_str(), L_,
       kern::dt_name(g.wt), g.group ? strf("+rot%d", g.group).c_str() : "", nt, bytes_ / 1073741824.0, t.ms());
}

void KsrDiT::unload() {
  blocks.clear();
  emb_in = Linear();
  out_lin = Linear();
  time_tab_.clear(); outmod_w_.clear(); outmod_b_.clear();
  mod_tab_.clear(); xb_tab_.clear();
  mods_.clear(); mod_ok_.clear();
  ts_.clear();
  rope_ = DBuf();
  rope_gh_ = rope_gw_ = 0;
  loaded_ = false;
  path_.clear();
  bytes_ = 0;
}

std::string KsrDiT::mode_desc() const {
  if (blocks.empty()) return "";
  const Linear& g = blocks[0].ff_in;
  return strf("W %s%s / A %s / attn %s", kern::dt_name(g.wt), g.group ? strf("+rot%d", g.group).c_str() : "",
              kern::dt_name(act_for(g.wt, act_)), attn8_ ? "int8" : "bf16");
}

const KsrDiT::Mod& KsrDiT::mod_for(int ti) {
  if (ti < 0 || ti >= (int)mods_.size()) FAIL("timestep index %d outside the baked table", ti);
  if (mod_ok_[ti]) return mods_[ti];
  Mod& m = mods_[ti];
  const int D = D_;
  std::vector<float> a1((size_t)L_ * D), b1((size_t)L_ * D), g1((size_t)L_ * D), a2((size_t)L_ * D), b2((size_t)L_ * D),
      g2((size_t)L_ * D), xb((size_t)L_ * D);
  for (int l = 0; l < L_; l++) {
    const float* r = mod_tab_[l].data() + (size_t)ti * 6 * D;  // attention shift, scale, gate | FFN shift, scale, gate
    for (int k = 0; k < D; k++) {
      const size_t i = (size_t)l * D + k;
      b1[i] = r[k];
      a1[i] = 1.f + r[D + k];
      g1[i] = r[2 * D + k];
      b2[i] = r[3 * D + k];
      a2[i] = 1.f + r[4 * D + k];
      g2[i] = r[5 * D + k];
      xb[i] = xb_tab_[l][(size_t)ti * D + k];
    }
  }
  m.a1 = upload(a1, false); m.b1 = upload(b1, false); m.g1 = upload(g1, false);
  m.a2 = upload(a2, false); m.b2 = upload(b2, false); m.g2 = upload(g2, false);
  m.xb = upload(xb, false);
  // output layer: Linear(SiLU(time embedding)) -> shift, scale (fp32)
  std::vector<float> te(TDIM_);
  for (int k = 0; k < TDIM_; k++) {
    const float v = time_tab_[(size_t)ti * TDIM_ + k];
    te[k] = v / (1.f + expf(-v));
  }
  std::vector<float> af(D), bf(D);
  for (int n = 0; n < 2 * D; n++) {
    double s = outmod_b_[n];
    const float* w = outmod_w_.data() + (size_t)n * TDIM_;
    for (int k = 0; k < TDIM_; k++) s += (double)w[k] * te[k];
    if (n < D) bf[n] = (float)s;
    else af[n - D] = 1.f + (float)s;
  }
  m.af = upload(af, false);
  m.bf = upload(bf, false);
  mod_ok_[ti] = true;
  return m;
}

void KsrDiT::forward(const float* lat, int h, int w, int ti, float* v_out) {
  if (!loaded_) FAIL("ImageSR DiT not loaded");
  if (h % 2 || w % 2) FAIL("ImageSR: latent %dx%d not even", w, h);
  const Mod& md = mod_for(ti);
  const int D = D_, H = H_, F = F_;
  const int gh = h / 2, gw = w / 2, M = gh * gw;
  // ---- 2x2 patches, features (dy, dx, c) ----
  DBuf x((size_t)M * D * 4);
  {
    DBuf d((size_t)M * 4 * CIN * 2);
    kern::ksr_patchify(lat, h, w, d.as<bf16_t>(), st_main());
    kern::GemmOut o;
    o.out = x.get(); o.ldo = D; o.mode = kern::OutMode::StoreF32;
    linear_any(emb_in, d.as<bf16_t>(), 64, M, o);
  }
  // ---- RoPE: positions (0, y, x), frequencies exp(-ln(1e4) i / (dim / 2)) per axis (fp32), cached per grid ----
  if (rope_gh_ != gh || rope_gw_ != gw) {
    const int P = HD / 2;
    std::vector<float> fr;
    std::vector<int> axis;
    for (int a = 0; a < 3; a++) {
      const int n = axes_[a] / 2;
      for (int i = 0; i < n; i++) {
        fr.push_back(expf(-9.210340371976184f * (float)i / (float)n));
        axis.push_back(a);
      }
    }
    std::vector<float> cs((size_t)M * P * 2);
    for (int r = 0; r < M; r++) {
      const float pos[3] = {0.f, (float)(r / gw), (float)(r % gw)};
      for (int p = 0; p < P; p++) {
        const float a = pos[axis[p]] * fr[p];
        cs[((size_t)r * P + p) * 2] = cosf(a);
        cs[((size_t)r * P + p) * 2 + 1] = sinf(a);
      }
    }
    rope_ = upload(cs);
    rope_gh_ = gh;
    rope_gw_ = gw;
  }
  const DBuf& dcs = rope_;
  // ---- blocks ----
  QAct qa;
  const int mpad = (M + 63) / 64 * 64;
  // the fused QKV epilogue rounds the q / k norm and RoPE slightly differently from k_qkv (fast-math, another
  // reduction order); KORAT_QKV_FUSE=0 keeps the separate kernels
  static const bool fuse_qkv = [] { const char* e = getenv("KORAT_QKV_FUSE"); return !(e && !strcmp(e, "0")); }();
  DBuf qkv, q((size_t)M * D * 2), kt((size_t)M * D * (attn8_ ? 1 : 2)), vr, vt((size_t)D * mpad * 2), o((size_t)M * D * 2),
      hb((size_t)M * F * 2), sq, sk;
  if (!fuse_qkv) { qkv = DBuf((size_t)M * 3 * D * 2); vr = DBuf((size_t)M * D * 2); }
  vt.zero();
  if (attn8_) { sq = DBuf((size_t)M * H * 4); sk = DBuf((size_t)M * H * 4); }
  const float eps_qk = 1.1920928955078125e-07f;  // nn.RMSNorm(eps=None) on fp32 inputs
  for (int l = 0; l < L_; l++) {
    const Block& B = blocks[l];
    quant_act_seg(qa, x.as<float>(), D, M, D, 0, M, kern::Pro::LayerNormAB, md.a1.as<float>() + (size_t)l * D,
                  md.b1.as<float>() + (size_t)l * D, 1e-5f, B.qkv, act_);
    kern::GemmOut go;
    if (fuse_qkv) {  // GEMM + per-head q / k RMSNorm + RoPE + V^T in one kernel
      kern::QKVEpi qe;
      qe.H = H; qe.qw = B.qn.as<float>(); qe.kw = B.kn.as<float>(); qe.eps = eps_qk; qe.cs = dcs.as<float>();
      qe.rope_il = 1;
      if (attn8_) { qe.q8 = q.as<int8_t>(); qe.sq = sq.as<float>(); qe.k8 = kt.as<int8_t>(); qe.sk = sk.as<float>(); }
      else { qe.q = q.as<bf16_t>(); qe.k = kt.as<bf16_t>(); }
      qe.ldq = D; qe.ldk = D;
      qe.vt = vt.as<bf16_t>(); qe.vt_hs = (int64_t)HD * mpad; qe.vt_ds = mpad;
      linear_qkv(B.qkv, qa, qe);
    } else {
      go.out = qkv.get(); go.ldo = 3 * D; go.mode = kern::OutMode::StoreBF16;
      linear(B.qkv, qa, go);
      kern::QKVArgs qk;
      qk.qkv = qkv.as<bf16_t>(); qk.ld = 3 * D; qk.M = M; qk.Hq = H; qk.Hk = H; qk.D = HD;
      qk.qw = B.qn.as<float>(); qk.kw = B.kn.as<float>(); qk.eps = eps_qk; qk.cs = dcs.as<float>(); qk.rope_half = 0;
      qk.ldq = D; qk.ldk = D; qk.v = vr.as<bf16_t>(); qk.ldv = D;
      if (attn8_) { qk.q8 = q.as<int8_t>(); qk.sq = sq.as<float>(); qk.k8 = kt.as<int8_t>(); qk.sk = sk.as<float>(); }
      else { qk.q = q.as<bf16_t>(); qk.k = kt.as<bf16_t>(); }
      kern::qkv_norm_rope(qk, st_main());
      kern::transpose_bf16(vr.as<bf16_t>(), M, D, D, vt.as<bf16_t>(), mpad, st_main());
    }
    kern::AttnArgs at;
    at.q = q.as<bf16_t>(); at.q_ts = D; at.q_hs = HD;
    at.v_trans = true;
    at.ka = kt.as<bf16_t>(); at.va = vt.as<bf16_t>(); at.a_ts = D; at.a_hs = HD; at.lenA = M;
    at.a_vhs = (int64_t)HD * mpad; at.a_vds = mpad;
    at.kb = at.ka; at.vb = at.va; at.b_ts = D; at.b_hs = HD; at.lenB = 0; at.b_vhs = at.a_vhs; at.b_vds = at.a_vds;
    if (attn8_) {
      at.qk8 = true; at.q8 = q.as<int8_t>(); at.sq = sq.as<float>(); at.kv_heads = H;
      at.ka8 = kt.as<int8_t>(); at.ska = sk.as<float>(); at.kb8 = at.ka8; at.skb = at.ska;
    }
    at.o = o.as<bf16_t>(); at.o_ts = D; at.o_hs = HD;
    at.Mq = M; at.heads = H; at.heads_per_kv = 1; at.d = HD; at.scale = 1.f / sqrtf((float)HD);
    rt::attention(at, st_main());
    quant_act(qa, o.get(), D, M, D, kern::Pro::BF16, nullptr, 0.f, B.out, act_);
    go.out = x.get(); go.ldo = D; go.mode = kern::OutMode::ResidGateF32; go.gate = md.g1.as<float>() + (size_t)l * D;
    go.post = md.xb.as<float>() + (size_t)l * D;  // + the baked zero-text cross-attention output
    linear(B.out, qa, go);
    go.post = nullptr;
    quant_act_seg(qa, x.as<float>(), D, M, D, 0, M, kern::Pro::LayerNormAB, md.a2.as<float>() + (size_t)l * D,
                  md.b2.as<float>() + (size_t)l * D, 1e-5f, B.ff_in, act_);
    kern::GemmOut gf;
    gf.out = hb.get(); gf.ldo = F; gf.mode = kern::OutMode::StoreBF16; gf.act = kern::Act::GeluErf;
    linear(B.ff_in, qa, gf);
    quant_act(qa, hb.get(), F, M, F, kern::Pro::BF16, nullptr, 0.f, B.ff_out, act_);
    go.gate = md.g2.as<float>() + (size_t)l * D;
    linear(B.ff_out, qa, go);
    if (const char* dd = getenv("KORAT_DUMP_DIR"))
      if (!(getenv("KORAT_DUMP_LAYERS") && !strcmp(getenv("KORAT_DUMP_LAYERS"), "0")) && (l < 2 || l % 10 == 9)) {
        auto hx = download<float>(x.get(), (size_t)M * D);
        FILE* fp = fopen(strf("%s/ksr_x_l%d.f32", dd, l).c_str(), "wb");
        fwrite(hx.data(), 4, hx.size(), fp);
        fclose(fp);
      }
  }
  // ---- output layer, unpatchify (features (c, dy, dx)) ----
  DBuf xn((size_t)M * D * 2), vo((size_t)M * 64 * 4);
  kern::QuantArgs q2;
  q2.x = x.get(); q2.ldx = D; q2.M = M; q2.K = D; q2.pro = kern::Pro::LayerNormAB; q2.vec = md.af.as<float>();
  q2.vec2 = md.bf.as<float>(); q2.eps = 1e-5f; q2.group = 0; q2.q = nullptr; q2.xo = xn.as<bf16_t>(); q2.ldxo = D;
  kern::quant_rows(q2, st_main());
  kern::GemmOut oo;
  oo.out = vo.get(); oo.ldo = 64; oo.mode = kern::OutMode::StoreF32;
  linear_any(out_lin, xn.as<bf16_t>(), D, M, oo);
  kern::ksr_unpatchify(vo.as<float>(), h, w, v_out, st_main());
}

}  // namespace korat
