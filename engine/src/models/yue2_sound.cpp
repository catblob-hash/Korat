#include "models/yue2_sound.h"
#include <algorithm>
#include <cmath>
#include <cstring>
#include "core/parallel.h"
#include "models/host_rows.h"
#include "runtime/ops.h"

namespace korat {

static constexpr float kEps = 1e-6f;

size_t Yue2Sound::Tokens::bytes() const {
  size_t s = 0;
  for (auto& b : t) s += b.t.size();
  for (auto* v_ : {&k, &v, &sk})
    for (auto& b : *v_) s += b.size();
  return s;
}

// ---------------- load ----------------
// a small bf16 linear from host rows [N][K]
static Linear small_linear(const std::vector<float>& w, const std::vector<float>& b, int N, int K) {
  Linear l;
  l.N = N; l.K = K;
  std::vector<uint16_t> h(w.size());
  for (size_t i = 0; i < w.size(); i++) h[i] = f2bf(w[i]);
  l.w = upload(h, false);
  if (!b.empty()) l.bias = upload(b, false);
  return l;
}

void Yue2Sound::load(const std::string& path, const WConv& conv, size_t reserve, int rows) {
  if (loaded_ && path == path_ && conv == conv_) return;
  unload();
  GgTuneScope gg_scope;
  reserve_ = reserve;
  Timer t;
  auto stp = std::make_shared<SafeTensors>(path);
  SafeTensors& st = *stp;
  if (!yue2_halves(st).sound) FAIL("%s has no sound half of YuE2", path.c_str());
  yue2_names(st);
  s_ = yue2_shape(st, true);
  D_ = s_.hidden;
  F_ = s_.ffn;
  heads_ = Heads();
  heads_.q = s_.heads; heads_.kv = s_.kv_heads; heads_.eps = kEps;
  const WConv keep{WT::BF16};
  auto small = [&](const std::string& n) {
    Small s;
    s.N = (int)st.info(n + ".weight").shape[0];
    s.K = (int)st.info(n + ".weight").shape[1];
    if (st.info(n + ".weight").dt == DT::I8 || st.info(n + ".weight").dt == DT::F8E4M3) {  // (ComfyUI's int8 file has the head so)
      HostTable h;
      h.open(st, n + ".weight");
      s.w.resize((size_t)s.N * s.K);
      for (int i = 0; i < s.N; i++) h.row(i, &s.w[(size_t)i * s.K]);
    } else {
      s.w = st.to_f32(n + ".weight");
    }
    s.b = st.to_f32(n + ".bias");
    return s;
  };
  in0_ = small("vae2llm");
  last0_ = small("llm2vae");
  if (in0_.N != D_ || in0_.K != kLatent || last0_.N != kLatent || last0_.K != D_) FAIL("%s: unexpected latents of YuE2", path.c_str());
  set_small();
  t1_ = load_linear(st, "time_embedder.mlp.0", keep);
  t2_ = load_linear(st, "time_embedder.mlp.2", keep);
  norm_ = load_vec_f32(st, "model.norm.weight");
  pos_.clear();
  if (const TInfo* p = st.find("latent_pos_embed.pe"); p && p->shape.size() == 2 && p->shape[1] == D_ && p->dt == DT::BF16) {
    const uint16_t* d = (const uint16_t*)st.data(*p);  // (24576 rows; a song reads its own)
    const size_t n = (size_t)std::min<int64_t>(p->shape[0], kContext) * D_;
    pos_.assign(d, d + n);
  }
  const std::string L0 = "model.layers.";
  const int n = s_.layers;
  RowPlace qkv, glu, pad;
  qkv.use = sched::WeightUse::DitQkv;
  glu.kind = RowPlace::Swiglu;
  pad.pad = true;
  auto specs_of = [&](int i) -> std::vector<LinearSpec> {
    const std::string a = L0 + strf("%d.nar_self_attn.", i), m = L0 + strf("%d.nar_mlp.", i);
    return {{{a + "q_proj", a + "k_proj", a + "v_proj"}, false, qkv}, {{a + "o_proj"}, false, {}}, {{m + "gate_proj", m + "up_proj"}, false, glu}, {{m + "down_proj"}, false, pad}};
  };
  std::vector<size_t> per(n, 0);  // (block_bytes goes by the file's own names)
  for (int i = 0; i < n; i++)
    for (auto& sp : specs_of(i))
      for (auto& name : sp.names) {
        const TInfo& w = st.info(name + ".weight");
        per[i] += w.dt == DT::BF16 || w.dt == DT::F16 || w.dt == DT::F32 ? (size_t)w.numel() * kern::dt_bits(conv.to) / 8 : stored_gpu_bytes(st, name + ".weight", w);
      }
  sync();
  device_trim();
  datapath::UnitStack::Fit fit;
  fit.free = device_free_mem();
  fit.reserve = reserve + gg_dense_scratch(st, specs_of(0));
  fit.what = title();
  blocks_.resize(n);
  std::vector<std::vector<std::vector<LinearSpec>>> specs(1);
  std::vector<std::vector<Linear*>> li;
  for (int i = 0; i < n; i++) specs[0].push_back(specs_of(i)), li.push_back(lins(blocks_[i]));
  const BlockPlan placed = plan_blocks(st, specs, conv, {per}, {1.0}, fit, rows);
  const WConv laid = settled(st, specs[0].back()[2].names[0], conv);
  stack_.begin(std::make_shared<LinearBlockSource>(stp, laid, std::move(specs[0]), std::move(li), placed.pack[0]), placed.streamed[0], true);
  UploadBatch batch;
  {
    UploadBatch::Use use(batch);
    for (int i = 0; i < n; i++) {
      const std::string b = L0 + strf("%d.", i);
      Block& B = blocks_[i];
      stack_.load(i);
      B.n1 = load_vec_f32(st, b + "nar_input_layernorm.weight");
      B.n2 = load_vec_f32(st, b + "nar_pre_mlp_layernorm.weight");
      B.qn = load_vec_f32(st, b + "nar_self_attn.q_norm.weight");
      B.kn = load_vec_f32(st, b + "nar_self_attn.k_norm.weight");
    }
  }
  batch.wait();
  sync();
  device_trim();
  for (int i = 0; i < n; i++)
    if (!stack_.streamed(i)) {
      stack_.here(i);
      std::vector<const Linear*> pr;
      for (Linear* l : lins(blocks_[i])) pr.push_back(l);
      gg_calibrate(*gg_scope.tune, pr, path);
      break;
    }
  stack_.finish();
  bytes_ = stack_.slot_bytes();
  for (Linear* l : lora_linears()) bytes_ += l->bytes();
  finish_load(path, conv);
  const Linear& g = blocks_.back().gate_up;
  LOGI("YuE2's sound half loaded from %s: %d layers, width %d, %d / %d heads, %s%s, %.2f GiB on GPU, %d layers streamed, %.0f ms", path.c_str(), n, D_, heads_.q, heads_.kv,
       kern::dt_name(g.wt), g.group ? strf("+rot%d", g.group).c_str() : "", bytes_ / 1073741824.0, streamed_blocks(), t.ms());
}

void Yue2Sound::set_small() {
  auto made = [&](const Small& s, const std::vector<float>* d) {
    std::vector<float> w = s.w, b = s.b;
    for (size_t i = 0; i < d[0].size(); i++) w[i] += d[0][i];
    for (size_t i = 0; i < d[1].size(); i++) b[i] += d[1][i];
    Linear l = small_linear(w, b, s.N, s.K);
    as_frags(l);
    return l;
  };
  in_ = made(in0_, din_);
  last_ = made(last0_, dlast_);
}

void Yue2Sound::unload() {
  stack_.clear();
  blocks_.clear();
  for (Linear* l : {&in_, &last_, &t1_, &t2_}) *l = Linear();
  for (auto* d : {din_, dlast_}) d[0].clear(), d[1].clear();
  hum_.clear();
  specs_.clear();
  merged_ = false;
  norm_.reset();
  pos_.clear();
  ImageDiT::unload();
}

// ---------------- LoRA ----------------
std::vector<Linear*> Yue2Sound::lora_linears() {
  std::vector<Linear*> v{&in_, &last_, &t1_, &t2_};
  for (auto& b : blocks_)
    for (Linear* l : lins(b)) v.push_back(l);
  return v;
}

bool Yue2Sound::place(const Yue2Module& m, LoraTarget& t) {
  if (m.layer < 0) {
    if (m.part == "vae2llm") t.lin = &in_;
    else if (m.part == "llm2vae") t.lin = &last_;
    else if (m.part == "time_embedder.mlp.0") t.lin = &t1_;
    else if (m.part == "time_embedder.mlp.2") t.lin = &t2_;
    else return false;
    return true;
  }
  if (m.layer >= layers()) return false;
  const int q = heads_.q * HD, k = heads_.HK() * HD;
  t.stack = &stack_;
  t.unit = m.layer;
  if (m.part == "q_proj") t.part = 0, t.rows = q;
  else if (m.part == "k_proj") t.part = 0, t.row0 = q, t.rows = k;
  else if (m.part == "v_proj") t.part = 0, t.row0 = q + k, t.rows = k;
  else if (m.part == "qkv_proj") t.part = 0;
  else if (m.part == "o_proj") t.part = 1;
  else if (m.part == "gate_proj") t.part = 2, t.rows = F_, t.glu = true;
  else if (m.part == "up_proj") t.part = 2, t.row0 = F_, t.rows = F_, t.glu = true;
  else if (m.part == "gate_up_proj") t.part = 2, t.glu = true;
  else if (m.part == "down_proj") t.part = 3;
  else return false;
  t.lin = lins(blocks_[m.layer])[t.part];
  return true;
}

void Yue2Sound::set_adapters(const std::vector<LoraSpec>& in) {
  if (!loaded_) FAIL("YuE2 is not loaded");
  std::vector<LoraSpec> loras;
  std::map<std::string, Yue2Lora> files;
  for (auto& l : active_loras(in)) {
    if (!files.count(l.path)) files[l.path] = yue2_lora(l.path);
    if (files[l.path].sound) loras.push_back(l);
  }
  if (loras == specs_) return;
  if (merged_) {
    LOGI("YuE2: changing merged LoRAs, reloading %s", path_.c_str());
    const std::string p = path_;
    const WConv c = conv_;
    const size_t r = reserve_;
    unload();
    load(p, c, r, 0);
  }
  for (Linear* l : lora_linears()) l->loras.clear();
  specs_.clear();
  hum_.clear();
  for (auto* d : {din_, dlast_}) d[0].clear(), d[1].clear();
  // whole tensors and hum adapters
  for (auto& spec : loras) {
    const Yue2Lora& f = files[spec.path];
    for (auto& w : f.whole) {
      const bool first = w.m.part == "vae2llm";
      if (!w.m.nar || (!first && w.m.part != "llm2vae")) {
        if (w.m.nar) LOGW("lora %s: %s not applied", spec.path.c_str(), w.key.c_str());
        continue;
      }
      const Small& s = first ? in0_ : last0_;
      const std::vector<float>& now = w.bias ? s.b : s.w;
      std::vector<float> v = f.st->to_f32(w.key), &d = (first ? din_ : dlast_)[w.bias];
      if (v.size() != now.size()) FAIL("%s: %s has %zu values, not %zu", spec.path.c_str(), w.key.c_str(), v.size(), now.size());
      if (d.empty()) d.assign(v.size(), 0.f);
      for (size_t i = 0; i < v.size(); i++) d[i] += spec.strength * (w.replace ? v[i] - now[i] : v[i]);
    }
    for (auto& h : f.hum) {
      Hum u{h.first, f.st->to_f32(h.second.first), h.second.second.empty() ? std::vector<float>(D_, 0.f) : f.st->to_f32(h.second.second), spec.strength};
      if (u.layer >= layers() || u.w.size() != (size_t)D_ * kLatent || u.b.size() != (size_t)D_) FAIL("%s: a hum adapter for another model", spec.path.c_str());
      hum_.push_back(std::move(u));
    }
    for (auto& k : f.unknown) LOGW("lora %s: %s is nothing of YuE2, not applied", spec.path.c_str(), k.c_str());
  }
  set_small();
  if (!loras.empty()) {
    LoraHooks on;
    on.pairs = [&](SafeTensors& st) {
      std::vector<LoraPair> out;
      const Yue2Lora& f = files[st.path()];
      for (size_t i = 0; i < f.pairs.size(); i++)
        if (f.pairs[i].m.nar) out.push_back({std::to_string(i) + "|" + st.path(), f.pairs[i].a, f.pairs[i].b, f.pairs[i].scale * st.info(f.pairs[i].a).shape[0]});
      return out;
    };
    on.place = [&](const std::string& m, LoraTarget& t) {
      const size_t bar = m.find('|');
      return place(files[m.substr(bar + 1)].pairs[atoi(m.c_str())].m, t);
    };
    const LoraDone done = apply_loras(loras, false, on);
    merged_ = done.merged > 0;
    LOGI("YuE2's sound half: %d LoRA modules merged into %s weights, %d as runtime branch%s", done.merged, kern::dt_name(weight_type()), done.branches, hum_.empty() ? "" : ", a hum adapter");
  }
  specs_ = loras;
}

// ---------------- what the token half left ----------------
static kern::AttnArgs shape_args(int P, int M, int H, int HK, bool k8) {
  kern::AttnArgs at{};
  at.v_trans = true; at.qk8 = k8; at.lenA = P; at.lenB = at.Mq = M;
  at.heads = H; at.heads_per_kv = H / HK; at.d = ImageDiT::HD; at.kv_heads = HK;
  return at;
}

Yue2Sound::Tokens::Tokens(const Yue2Shape& s, int n_, int frames, bool int8, bool park) : n(n_), layers(s.layers), heads(s.heads), kv_heads(s.kv_heads), k8(int8), parked(park) {
  tiled = rt::attention_ring_produced(shape_args(n, frames + 2, heads, kv_heads, k8)) >= 0;
  vpad = (n + 63) / 64 * 64;
  if (tiled) t.resize(layers);
  else k.resize(layers), v.resize(layers), sk.resize(k8 ? layers : 0);
  host.resize(park ? layers : 0);
  for (int l = 0; l < layers && !park; l++) room(l);
}

void Yue2Sound::Tokens::room(int l) {
  const int DK = kv_heads * HD;
  if (tiled) {
    t[l].alloc(n, kv_heads, k8);
    return;
  }
  k[l] = DBuf((size_t)n * DK * (k8 ? 1 : 2), false);
  if (k8) sk[l] = DBuf((size_t)n * kv_heads * 4, false);
  v[l] = DBuf((size_t)vpad * DK * 2, false);
}

void Yue2Sound::Tokens::take(int l, const kern::KvPages& kv, int slot) {
  const int HK = kv_heads, DK = HK * HD;
  if (kv.kv_heads != HK) FAIL("internal: %d key heads from the token half, %d in the sound half", kv.kv_heads, HK);
  if (parked) room(l);
  if (tiled && !k8) {
    kern::SongTiles a;
    a.kv = kv; a.slot = slot; a.n = n; a.t = t[l].t.as<uint8_t>(); a.hs = t[l].kv().hs;
    kern::song_tiles(a, st_main());
  } else {
    DBuf kr, vt;
    if (k8) kr = DBuf((size_t)n * DK * 2);
    if (tiled) vt = DBuf((size_t)vpad * DK * 2);
    kern::SongRows a;
    a.kv = kv; a.slot = slot; a.n = n; a.k = k8 ? kr.as<bf16_t>() : k[l].as<bf16_t>(); a.ldk = DK;
    a.vt = tiled ? vt.as<bf16_t>() : v[l].as<bf16_t>(); a.vt_hs = (int64_t)HD * vpad; a.vt_ds = vpad;
    kern::song_rows(a, st_main());
    if (k8) {
      DBuf q8, sq;
      if (tiled) q8 = DBuf((size_t)n * DK), sq = DBuf((size_t)n * HK * 4);
      kern::QKVArgs c;  // (codes and scales as the projection's epilogue makes them, without a norm or a turn)
      c.qkv = kr.as<bf16_t>(); c.ld = DK; c.M = n; c.Hq = HK; c.Hk = 0; c.D = HD;
      c.q8 = tiled ? q8.as<int8_t>() : k[l].as<int8_t>(); c.ldq = DK; c.sq = tiled ? sq.as<float>() : sk[l].as<float>();
      kern::qkv_norm_rope(c, st_main());
      if (tiled) {
        kern::AttnArgs at = shape_args(n, 1, heads, HK, true);
        at.ka8 = c.q8; at.ska = c.sq; at.a_ts = DK; at.a_hs = HD; at.va = vt.as<bf16_t>(); at.a_vhs = a.vt_hs; at.a_vds = a.vt_ds;
        t[l].fill(at, false);
      }
    }
  }
  if (!parked) return;
  DBuf* const all[] = {tiled ? &t[l].t : &k[l], tiled ? nullptr : &v[l], !tiled && k8 ? &sk[l] : nullptr};
  size_t bytes = 0, at = 0;
  for (DBuf* b : all) bytes += b ? b->size() : 0;
  host[l] = PinnedBuf(bytes);
  for (DBuf* b : all) {
    if (!b) continue;
    HIP_CHECK(hipMemcpyAsync((uint8_t*)host[l].get() + at, b->get(), b->size(), hipMemcpyDeviceToHost, st_main()));
    at += b->size();
  }
  sync();
  for (DBuf* b : all)
    if (b) *b = DBuf();
}

void Yue2Sound::Tokens::back() {
  if (!parked) return;
  for (int l = 0; l < layers; l++) {
    if (!host[l]) FAIL("internal: a layer without its keys");
    room(l);
    size_t at = 0;
    for (DBuf* b : {tiled ? &t[l].t : &k[l], tiled ? nullptr : &v[l], !tiled && k8 ? &sk[l] : nullptr}) {
      if (!b) continue;
      HIP_CHECK(hipMemcpyAsync(b->get(), (const uint8_t*)host[l].get() + at, b->size(), hipMemcpyHostToDevice, st_main()));
      at += b->size();
    }
  }
  sync();
  parked = false;
  host.clear();
}

// ---------------- a layer ----------------
void Yue2Sound::block(int l, float* x, int M, const float* cs, Work& w, const Tokens& tok) {
  const Block& B = blocks_[l];
  const int D = D_, F = F_, H = heads_.q, HK = heads_.HK(), DQ = H * HD, DK = HK * HD, mpad = (M + 63) / 64 * 64;
  const bool a8 = tok.k8, lq = B.qkv.lora_active(), lo = B.out.lora_active(), lg = B.gate_up.lora_active(), ld = B.down.lora_active();
  auto lora = [&](const Linear& lin) { return lora_extra(lin, w.qa.xbp, w.qa.ldb, M, w.ls); };
  quant_act(w.qa, x, D, M, D, kern::Pro::RMSNormW, B.n1.as<float>(), kEps, B.qkv, act_.one, lq);
  // ---- attention: the tokens' keys, then these rows' ----
  Work::fit(w.q, (size_t)M * DQ * (a8 ? 1 : 2));
  if (a8) Work::fit(w.sq, (size_t)M * H * 4);
  Work::fit(w.o, act_in_bytes(M, DQ));
  const kern::Layout fo = act_in_layout(B.out, act_.one, WT::BF16, lo);
  bf16_t *kd = nullptr, *vd = nullptr;
  float* sd = nullptr;
  auto args = [&] {
    kern::AttnArgs at = shape_args(tok.n, M, H, HK, a8);
    at.q = w.q.as<bf16_t>(); at.q_ts = DQ; at.q_hs = HD;
    if (a8) { at.q8 = w.q.as<int8_t>(); at.sq = w.sq.as<float>(); at.kb8 = (const int8_t*)kd; at.skb = sd; }
    at.kb = kd; at.vb = vd; at.b_ts = DK; at.b_hs = HD; at.b_vhs = (int64_t)HD * mpad; at.b_vds = mpad;
    at.a_ts = DK; at.a_hs = HD;
    if (!tok.tiled) {
      at.ka = tok.k[l].as<bf16_t>(); at.va = tok.v[l].as<bf16_t>();
      at.a_vhs = (int64_t)HD * tok.vpad; at.a_vds = tok.vpad;
      if (a8) { at.ka8 = tok.k[l].as<int8_t>(); at.ska = tok.sk[l].as<float>(); }
    }
    attn_out(at, w.o, DQ, HD, 0, fo);
    at.scale = 1.f / sqrtf((float)HD);
    return at;
  };
  kern::QKVEpi qe;
  qe.H = H; qe.Hk = HK == H ? 0 : HK; qe.qw = B.qn.as<float>(); qe.kw = B.kn.as<float>(); qe.eps = kEps; qe.cs = cs;
  if (a8) { qe.q8 = w.q.as<int8_t>(); qe.sq = w.sq.as<float>(); }
  else qe.q = w.q.as<bf16_t>();
  qe.ldq = DQ; qe.ldk = DK; qe.vt_hs = (int64_t)HD * mpad; qe.vt_ds = mpad;
  RingTiles tiles;
  tiles.cur_b = true;
  const std::vector<RowRun> calls{{0, M, false}};
  {
    const GemmExtra ex = lora(B.qkv);
    if (tok.tiled && qkv_gemm_fuses(B.qkv, w.qa, M, ex)) tiles.plan(args(), calls, true, true);
    if (tiles.ring < 0) {
      Work::fit(w.kt, (size_t)M * DK * (a8 ? 1 : 2));
      if (a8) Work::fit(w.sk, (size_t)M * HK * 4);
      Work::fit(w.vt, (size_t)DK * mpad * 2);
      w.vt.zero();
      kd = w.kt.as<bf16_t>(); vd = w.vt.as<bf16_t>(); sd = w.sk.as<float>();
    }
    qe.vt = vd;
    if (a8) { qe.k8 = (int8_t*)kd; qe.sk = sd; }
    else qe.k = kd;
    tiles.route(qe, calls);
    linear_qkv_rows(B.qkv, w.qa, 0, M, qe, ex);
  }
  tiles.attend(args(), 0, tok.tiled ? &tok.t[l] : nullptr);
  quant_act(w.qa, w.o.get(), DQ, M, DQ, kern::Pro::BF16, nullptr, 0.f, B.out, act_.one, lo, fo);
  kern::GemmOut go;
  go.out = x; go.ldo = D; go.mode = kern::OutMode::AddF32;
  linear_rows(B.out, w.qa, 0, M, go, lora(B.out), !lo);
  // ---- MLP ----
  quant_act(w.qa, x, D, M, D, kern::Pro::RMSNormW, B.n2.as<float>(), kEps, B.gate_up, act_.one, lg);
  const bool h16 = act_for(B.down.wt, act_.one) == WT::F16;
  const kern::Layout fh = act_in_layout(B.down, act_.one, h16 ? WT::F16 : WT::BF16, ld, &B.gate_up);
  const int64_t hl = fh == kern::Layout::Rows ? act_ld(B.down, WT::BF16) : F;
  Work::fit(w.h, act_in_bytes(M, hl));
  linear_glu(B.gate_up, w.qa, w.h.get(), hl, h16, kern::Glu::Silu, lora(B.gate_up), fh);
  quant_act(w.qa, w.h.get(), hl, M, F, h16 ? kern::Pro::F16 : kern::Pro::BF16, nullptr, 0.f, B.down, act_.one, ld, fh);
  linear_rows(B.down, w.qa, 0, M, go, lora(B.down), !ld);
}

// ---------------- a run of frames ----------------
std::vector<std::pair<int, int>> Yue2Sound::runs(int frames, int prompt) {
  const int size = (kContext - prompt - 3) / 2;
  if (frames < 1 || size < 1) FAIL("a prompt of %d tokens leaves no room for sound", prompt);
  std::vector<std::pair<int, int>> r;
  for (int a = 0; a < frames; a += size) r.push_back({a, std::min(a + size, frames)});
  return r;
}

// (what is not a sum or a product is worked out in fp64 and rounded once, here and below: a C library's fp32 functions round differently from machine to machine)
double Yue2Sound::time_of(double t) {
  const double raw = t >= 1 ? 20. : t <= 0 ? -20. : std::min(20., std::max(-20., std::log(t / (1 - t))));
  return bf2f(f2bf(1.f / (1.f + (float)std::exp(-(double)bf2f(f2bf((float)raw))))));
}
// the time's sinusoid, cosines first
static std::vector<float> time_row(double t, int dim) {
  const int half = dim / 2;
  std::vector<float> e(dim);
  const float lg = (float)-std::log(10000.0);
  for (int i = 0; i < half; i++) {
    const double g = (float)t * (float)std::exp((double)(lg * (float)i / (float)half));
    e[i] = (float)std::cos(g);
    e[half + i] = (float)std::sin(g);
  }
  return e;
}

std::vector<float> Yue2Sound::hum_rows(int i, const std::vector<float>* hum, int T) const {  // [T + 2][D] of the adapter's linear i
  const Hum& h = hum_[i];
  const int M = T + 2;
  std::vector<float> o((size_t)M * D_);
  parallel_for(M, 0, [&](size_t r) {
#pragma clang fp contract(off)
    float* y = &o[r * D_];
    for (int d = 0; d < D_; d++) y[d] = h.b[d] * h.s;
    if (!hum || r == 0 || r > (size_t)T) return;
    const float* z = hum->data() + (r - 1) * kLatent;
    for (int d = 0; d < D_; d++) {
      const float* w = &h.w[(size_t)d * kLatent];
      float a = 0.f;
      for (int k = 0; k < kLatent; k++) a += w[k] * z[k];
      y[d] += a * h.s;
    }
  });
  return o;
}

std::shared_ptr<Yue2Sound::Run> Yue2Sound::run(std::shared_ptr<const Tokens> tok, int T, const std::vector<float>* hum) {
  if (!loaded_) FAIL("YuE2 is not loaded");
  const int M = T + 2, P = tok->n, D = D_, half = HD / 2;
  if (T < 1 || P + M > kContext) FAIL("%d tokens and %d frames are more than YuE2's context of %d", P, T, kContext);
  if (hum && hum->size() != (size_t)T * kLatent) FAIL("internal: a hum of %zu values for %d frames", hum->size(), T);
  auto r = std::make_shared<Run>();
  r->tok = tok;
  r->T = T;
  {
    std::vector<float> cs((size_t)M * HD), inv(half);
    for (int j = 0; j < half; j++) inv[j] = 1.f / (float)std::pow(1000000., (double)((float)(2 * j) / (float)HD));
    parallel_for(M, 0, [&](size_t i) {
      for (int j = 0; j < half; j++) {
        const double a = (float)(P + (int)i) * inv[j];
        cs[(i * half + j) * 2] = (float)std::cos(a);
        cs[(i * half + j) * 2 + 1] = (float)std::sin(a);
      }
    });
    r->cs = upload(cs, false);
  }
  std::vector<float> pe((size_t)M * D);
  parallel_for(M, 0, [&](size_t i) {
    if ((i + 1) * D <= pos_.size()) {
      for (int d = 0; d < D; d++) pe[i * D + d] = bf2f(pos_[i * D + d]);
      return;
    }
    for (int d = 0; d < D; d += 2) {
      const double a = (float)i * (float)std::exp((double)((float)d * (float)(-std::log(10000.0) / D)));
      pe[i * D + d] = bf2f(f2bf((float)std::sin(a)));
      pe[i * D + d + 1] = bf2f(f2bf((float)std::cos(a)));
    }
  });
  r->hummed = !hum_.empty();
  if (r->hummed) {
    std::vector<float> with = pe, without = pe;
    for (size_t i = 0; i < hum_.size(); i++) {
      const std::vector<float> a = hum_rows((int)i, hum, T), b = hum_rows((int)i, nullptr, T);
      if (hum_[i].layer == 0) {
        for (size_t k = 0; k < a.size(); k++) with[k] += a[k], without[k] += b[k];
        continue;
      }
      r->add.push_back({hum_[i].layer, upload(a, false)});
      r->plain.push_back({hum_[i].layer, upload(b, false)});
    }
    r->base = upload(with, false);
    r->base0 = upload(without, false);
  } else {
    r->base = upload(pe, false);
  }
  return r;
}

void Yue2Sound::velocity(const Run& r, const float* xt, double t, float* v, bool no_hum) {
  const int M = r.T + 2, D = D_, L = layers();
  const Tokens& tok = *r.tok;
  std::vector<float> tr = linear_vec(t1_, time_row(time_of(t), t1_.K), false);
  for (float& a : tr) a = a / (1.f + (float)std::exp(-(double)a));
  tr = linear_vec(t2_, tr, false);
  DBuf x((size_t)M * D * 4), xb((size_t)M * kLatent * 2), dt = upload(tr);
  xb.zero();
  kern::f32_to_bf16(xt, xb.as<bf16_t>() + kLatent, (int64_t)r.T * kLatent, st_main());
  kern::GemmOut o;
  o.out = x.get(); o.ldo = D; o.mode = kern::OutMode::StoreF32;
  small_fwd(in_, xb.as<bf16_t>(), kLatent, M, o);
  kern::add_row_vec(x.as<float>(), D, M, D, dt.as<float>(), st_main());
  kern::axpby((no_hum && r.hummed ? r.base0 : r.base).as<float>(), 1.f, x.as<float>(), 1.f, (int64_t)M * D, st_main());
  dump("in", x.get(), (size_t)M * D);
  Work wk;
  for (int l = 0; l < L; l++) {
    for (auto& a : no_hum ? r.plain : r.add)
      if (a.first == l) kern::axpby(a.second.as<float>(), 1.f, x.as<float>(), 1.f, (int64_t)M * D, st_main());
    stack_.acquire(l);
    block(l, x.as<float>(), M, r.cs.as<float>(), wk, tok);
    stack_.release(l);
    dump(strf("x%d", l), x.get(), (size_t)M * D);
  }
  DBuf xn((size_t)r.T * D * 2);
  kern::QuantArgs qa;
  qa.x = x.as<float>() + D; qa.ldx = D; qa.M = r.T; qa.K = D; qa.pro = kern::Pro::RMSNormW; qa.vec = norm_.as<float>(); qa.eps = kEps;
  qa.group = 0; qa.q = nullptr; qa.xo = xn.as<bf16_t>(); qa.ldxo = D;
  kern::quant_rows(qa, st_main());
  o.out = v; o.ldo = kLatent;
  small_fwd(last_, xn.as<bf16_t>(), D, r.T, o);
}

}  // namespace korat
