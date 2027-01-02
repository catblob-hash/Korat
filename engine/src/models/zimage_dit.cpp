#include "models/stored_forms.h"
#include "models/zimage_control.h"
#include "models/zimage_dit.h"
#include "runtime/ops.h"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <regex>

namespace korat {

static const char* kKey = "context_refiner.0.attention_norm1.weight";
static const char* kKeyBare = "context_refiner.0.feed_forward.w1.weight";  // (norms without weights)

static std::string z_prefix(const SafeTensors& st) {
  const std::string p = key_prefix(st, kKey);
  return p != "?" ? p : key_prefix(st, kKeyBare);
}
bool ZImageDiT::is_zimage(const SafeTensors& st) {
  const std::string p = z_prefix(st);
  // (OmniGen2 / Lumina 2 have refiners of these names too, with a time embedding of 1024: their modulation is behind a SiLU)
  return p != "?" && st.has(p + "layers.0.adaLN_modulation.0.weight");
}
static bool has_linear(const SafeTensors& st, const std::string& p) { return st.has(p + ".weight") || st.has(p + "._weight_qdata"); }

std::vector<LinearSpec> zimage_block_specs(const SafeTensors& st, const std::string& b) {
  RowPlace qkv, glu, pad;
  qkv.use = sched::WeightUse::DitQkv;
  glu.kind = RowPlace::Swiglu;
  pad.pad = true;
  std::vector<LinearSpec> s;
  if (has_linear(st, b + "attention.qkv")) s.push_back({{b + "attention.qkv"}, false, qkv});
  else s.push_back({{b + "attention.to_q", b + "attention.to_k", b + "attention.to_v"}, false, qkv});
  s.push_back({{has_linear(st, b + "attention.out") ? b + "attention.out" : b + "attention.to_out.0"}, false, {}});
  s.push_back({{b + "feed_forward.w1", b + "feed_forward.w3"}, false, glu});
  s.push_back({{b + "feed_forward.w2"}, false, pad});
  return s;
}
void zimage_block_norms(const SafeTensors& st, const std::string& b, int D, bool weighted, DBuf& qn, DBuf& kn, std::vector<float>* const (&dst)[4]) {
  auto q = [&](const char* a, const char* c) { return load_vec_f32(st, st.has(b + a) ? b + a : b + c); };
  if (weighted) {
    qn = q("attention.norm_q.weight", "attention.q_norm.weight");
    kn = q("attention.norm_k.weight", "attention.k_norm.weight");
  } else {
    qn = upload(std::vector<float>(ImageDiT::HD, 1.f), false);
    kn = upload(std::vector<float>(ImageDiT::HD, 1.f), false);
  }
  const char* names[4] = {"attention_norm1.weight", "attention_norm2.weight", "ffn_norm1.weight", "ffn_norm2.weight"};
  for (int k = 0; k < 4; k++) {
    const std::vector<float> v = st.has(b + names[k]) ? st.to_f32(b + names[k]) : std::vector<float>((size_t)D, 1.f);
    if ((int)v.size() != D) FAIL("%s: %s%s has %zu values, not %d", st.path().c_str(), b.c_str(), names[k], v.size(), D);
    dst[k]->insert(dst[k]->end(), v.begin(), v.end());
  }
}

// ---------------- load ----------------
// the norms and rows in front of the blocks
void ZImageDiT::small_ends(const SafeTensors& st, const std::string& P) {
  auto vec = [&](const std::string& n, int size) {
    std::vector<float> v = st.has(P + n) ? st.to_f32(P + n) : std::vector<float>((size_t)size, 1.f);
    if ((int)v.size() != size) FAIL("%s: %s has %zu values, not %d", st.path().c_str(), n.c_str(), v.size(), size);
    return v;
  };
  auto pad_rows = [&](const std::string& n) {
    const std::vector<float> v = vec(n, D_);
    std::vector<float> r;
    for (int i = 0; i < o_.pad; i++) r.insert(r.end(), v.begin(), v.end());
    return upload(r, false);
  };
  txt_norm_ = upload(vec("cap_embedder.0.weight", o_.text_dim), false);
  const bool pads = st.has(P + "x_pad_token");
  if (pads) {
    x_pad_ = pad_rows("x_pad_token");
    txt_pad_ = pad_rows("cap_pad_token");
  }
  if (!sig_embed_.K) return;
  sig_norm_ = upload(vec("siglip_embedder.0.weight", sig_embed_.K), false);
  if (pads) sig_pad_ = pad_rows("siglip_pad_token");
}
// what is no linear once more (LoraState::small_change)
void ZImageDiT::load_small(const SafeTensors& st) {
  const std::string P = z_prefix(st);
  small_ends(st, P);
  Norms cw;
  norms_.clear();
  std::vector<float>* dc[4] = {&cw.n1, &cw.n2, &cw.n3, &cw.n4};
  std::vector<float>* dr[4] = {&norms_.n1, &norms_.n2, &norms_.n3, &norms_.n4};
  for (int i = 0; i < (int)cond_.size(); i++)
    zimage_block_norms(st, P + (i < nctx_ ? strf("context_refiner.%d.", i) : strf("siglip_refiner.%d.", i - nctx_)), D_, o_.norm_weights, cond_[i].qn, cond_[i].kn, dc);
  for (int i = 0; i < (int)run_.size(); i++)
    zimage_block_norms(st, P + (i < nref_ ? strf("noise_refiner.%d.", i) : strf("layers.%d.", i - nref_)), D_, o_.norm_weights, run_[i].qn, run_[i].kn, dr);
  cond_mod_ = make_mod(cw, nullptr, (int)cond_.size(), D_);
  sync();
}

void ZImageDiT::load(const std::string& path, const WConv& conv, size_t reserve, int rows) {
  if (loaded_ && path == path_ && conv == conv_) return;
  unload();
  GgTuneScope gg_scope;
  reserve_ = reserve;
  Timer t;
  auto stp = std::make_shared<SafeTensors>(path);
  SafeTensors& st = *stp;
  if (!is_zimage(st)) FAIL("%s does not look like a Z-Image transformer", path.c_str());
  const std::string P = z_prefix(st);
  lora_.load(st, lora_names());
  nf4_forms(st);
  const WConv keep{WT::BF16};
  auto small = [&](std::initializer_list<const char*> names) {
    for (const char* n : names)
      if (has_linear(st, P + n)) return load_linear(st, P + n, keep);
    FAIL("%s: no %s", path.c_str(), *names.begin());
  };
  x_in_ = small({"all_x_embedder.2-1", "all_x_embedder.1-1", "x_embedder"});
  txt_in_ = small({"cap_embedder.1"});
  t1_ = small({"t_embedder.mlp.0"});
  t2_ = small({"t_embedder.mlp.2"});
  last_ = small({"all_final_layer.2-1.linear", "all_final_layer.1-1.linear", "final_layer.linear"});
  negate(last_);  // (the model gives x0 - noise)
  last_mod_ = small({"all_final_layer.2-1.adaLN_modulation.1", "all_final_layer.1-1.adaLN_modulation.1", "final_layer.adaLN_modulation.1"});
  as_frags(x_in_);
  D_ = x_in_.N;
  heads_ = Heads();
  heads_.q = D_ / HD;
  o_ = ZOptions();
  o_.channels = x_in_.K;
  o_.text_dim = txt_in_.K;
  o_.norm_weights = st.has(P + kKey);
  eps_ = heads_.eps = o_.eps;
  if (D_ % HD || last_.N != o_.channels || last_.K != D_ || txt_in_.N != D_) FAIL("%s: unexpected Z-Image dimensions", path.c_str());
  o_.pad = st.has(P + "x_pad_token") ? 32 : 1;
  const bool sig = has_linear(st, P + "siglip_embedder.1");
  if (sig) sig_embed_ = small({"siglip_embedder.1"});
  small_ends(st, P);

  // ---- the blocks ----
  auto count = [&](const std::string& p) {
    int n = 0;
    while (has_linear(st, P + p + strf("%d.feed_forward.w1", n))) n++;
    return n;
  };
  std::vector<std::string> rn, cn;  // prefixes of the blocks a step runs, of those run once a conditioning
  nref_ = count("noise_refiner.");
  const int nl = count("layers.");
  nctx_ = count("context_refiner.");
  for (int i = 0; i < nref_; i++) rn.push_back(P + strf("noise_refiner.%d.", i));
  for (int i = 0; i < nl; i++) rn.push_back(P + strf("layers.%d.", i));
  for (int i = 0; i < nctx_; i++) cn.push_back(P + strf("context_refiner.%d.", i));
  if (sig)
    for (int i = 0; i < count("siglip_refiner."); i++) cn.push_back(P + strf("siglip_refiner.%d.", i));
  if (nl == 0 || nctx_ == 0) FAIL("%s: %d blocks, %d text refiner blocks", path.c_str(), nl, nctx_);
  auto specs_of = [&](const std::string& b) { return zimage_block_specs(st, b); };
  F_ = linear_nk(st, rn[0] + "feed_forward.w2").second;
  std::vector<std::vector<size_t>> per(2);
  auto cat = [&](std::vector<size_t>& a, const std::string& p, int n) {
    const std::vector<size_t> b = block_bytes(st, P + p, n, p == "layers." ? conv : conv.whole(), "adaLN_modulation");
    a.insert(a.end(), b.begin(), b.end());
  };
  cat(per[0], "context_refiner.", nctx_);
  if ((int)cn.size() > nctx_) cat(per[0], "siglip_refiner.", (int)cn.size() - nctx_);
  cat(per[1], "noise_refiner.", nref_);
  cat(per[1], "layers.", nl);
  {  // every block's modulation, stacked: one product a time
    std::vector<std::string> names;
    for (auto& b : rn) names.push_back(b + "adaLN_modulation.0");
    ada_ = load_linear_placed(st, names, keep, true, {});
    if (ada_.N != (int)rn.size() * 4 * D_ || ada_.K != t2_.N) FAIL("%s: unexpected block modulation", path.c_str());
  }
  sync();
  device_trim();
  datapath::UnitStack::Fit fit;
  fit.free = device_free_mem();
  fit.reserve = reserve + gg_dense_scratch(st, specs_of(rn[0]));
  fit.what = title();
  run_.resize(rn.size());
  cond_.resize(cn.size());
  std::vector<std::vector<std::vector<LinearSpec>>> specs(2);
  std::vector<std::vector<Linear*>> lc, lr;
  for (size_t i = 0; i < cn.size(); i++) specs[0].push_back(specs_of(cn[i])), lc.push_back(lins(cond_[i]));
  for (size_t i = 0; i < rn.size(); i++) specs[1].push_back(specs_of(rn[i])), lr.push_back(lins(run_[i]));
  const BlockPlan placed = plan_blocks(st, specs, conv, per, {1.0, 8.0}, fit, rows);
  WConv laid = settled(st, specs[1].back()[2].names[0], conv);
  laid.from = first_ = nref_;
  main_ = &stack_;
  cstack_.begin(std::make_shared<LinearBlockSource>(stp, laid.whole(), std::move(specs[0]), std::move(lc), placed.pack[0]), placed.streamed[0], false);
  stack_.begin(std::make_shared<LinearBlockSource>(stp, laid, std::move(specs[1]), std::move(lr), placed.pack[1]), placed.streamed[1], true);
  UploadBatch batch;
  Norms cw;
  {
    UploadBatch::Use use(batch);
    auto norms = [&](Block& B, const std::string& b, std::vector<float>* (&dst)[4]) { zimage_block_norms(st, b, D_, o_.norm_weights, B.qn, B.kn, dst); };
    std::vector<float>* dc[4] = {&cw.n1, &cw.n2, &cw.n3, &cw.n4};
    std::vector<float>* dr[4] = {&norms_.n1, &norms_.n2, &norms_.n3, &norms_.n4};
    for (size_t i = 0; i < cond_.size(); i++) cstack_.load((int)i), norms(cond_[i], cn[i], dc);
    for (size_t i = 0; i < run_.size(); i++) stack_.load((int)i), norms(run_[i], rn[i], dr);
  }
  batch.wait();
  sync();
  device_trim();
  if (run_[0].qkv.N != 3 * D_ || run_[0].gate_up.N != 2 * F_) FAIL("%s: unexpected block shapes", path.c_str());
  cond_mod_ = make_mod(cw, nullptr, (int)cond_.size(), D_);
  for (size_t i = 0; i < run_.size(); i++)
    if (!stack_.streamed((int)i)) {
      stack_.here((int)i);
      std::vector<const Linear*> pr;
      for (Linear* l : lins(run_[i])) pr.push_back(l);
      gg_calibrate(*gg_scope.tune, pr, path);
      break;
    }
  cstack_.finish();
  stack_.finish();
  bytes_ = cstack_.slot_bytes() + stack_.slot_bytes();
  for (Linear* l : lora_linears()) bytes_ += l->bytes();
  finish_load(path, conv);
  const Linear& g = run_.back().gate_up;
  LOGI("Z-Image DiT loaded from %s: %d + %d blocks (+ %zu of the text), width %d, %d heads, %s%s, %.2f GiB on GPU, %d blocks streamed, %.0f ms",
       path.c_str(), nref_, nl, cond_.size(), D_, heads_.q, kern::dt_name(g.wt), g.group ? strf("+rot%d", g.group).c_str() : "",
       bytes_ / 1073741824.0, streamed_blocks(), t.ms());
}

void ZImageDiT::unload() {
  stack_.clear();
  cstack_.clear();
  run_.clear();
  cond_.clear();
  for (Linear* l : {&x_in_, &txt_in_, &t1_, &t2_, &last_, &last_mod_, &sig_embed_, &ada_}) *l = Linear();
  for (DBuf* b : {&txt_norm_, &sig_norm_, &x_pad_, &txt_pad_, &sig_pad_}) b->reset();
  norms_.clear();
  cond_mod_ = Mod();
  mods_.clear();
  ImageDiT::unload();
}

// ---------------- LoRA ----------------
std::vector<Linear*> ZImageDiT::lora_linears() {
  std::vector<Linear*> v{&x_in_, &txt_in_, &t1_, &t2_, &last_, &last_mod_, &sig_embed_, &ada_};
  for (auto* bs : {&run_, &cond_})
    for (auto& b : *bs)
      for (Linear* l : lins(b)) v.push_back(l);
  return v;
}
std::string ZImageDiT::lora_module(std::string k) const {
  static const std::regex re(R"(^(layers|noise_refiner|context_refiner)[_.](\d+)[_.](attention|feed_forward|adaLN_modulation|adaLN.modulation)[_.](.+)$)");
  std::smatch m;
  if (!std::regex_match(k, m, re)) return k;
  std::string mid = m[3], tail = m[4];
  if (mid == "adaLN.modulation") mid = "adaLN_modulation";
  for (auto [a, b] : {std::pair<const char*, const char*>{"to_out_0", "to_out.0"}, {"to.out.0", "to_out.0"}, {"to.q", "to_q"}, {"to.k", "to_k"}, {"to.v", "to_v"}})
    if (tail == a) tail = b;
  return m[1].str() + "." + m[2].str() + "." + mid + "." + tail;
}
std::vector<LoraRows> ZImageDiT::lora_at(const SafeTensors& ckpt, const std::string& module) const {
  const std::string P = z_prefix(ckpt);
  auto has = [&](const std::string& m) { return has_linear(ckpt, P + m); };
  if (has(module)) return {{P + module}};
  // files in the other form than the checkpoint: ComfyUI's stacked q, k, v and short names, diffusers' split ones
  const size_t at = module.rfind("attention.");
  if (at != std::string::npos) {
    const std::string b = module.substr(0, at + 10), w = module.substr(at + 10);
    if (w == "out" && has(b + "to_out.0")) return {{P + b + "to_out.0"}};
    if (w == "to_out.0" && has(b + "out")) return {{P + b + "out"}};
    static const char* parts[3] = {"to_q", "to_k", "to_v"};
    for (int i = 0; i < 3; i++)
      if (w == parts[i] && has(b + "qkv")) {
        const int D = linear_nk(ckpt, P + b + "qkv").first / 3;
        return {{P + b + "qkv", i * D, D, 0}};
      }
    if (w == "qkv" && has(b + "to_q")) {
      const int D = linear_nk(ckpt, P + b + "to_q").first;
      return {{P + b + "to_q", 0, D, 0}, {P + b + "to_k", 0, D, D}, {P + b + "to_v", 0, D, 2 * D}};
    }
  }
  for (const char* n : {"all_x_embedder.2-1", "x_embedder"})
    if ((module == "x_embedder" || module == "all_x_embedder.2-1") && has(n)) return {{P + n}};
  const size_t f = module.find("final_layer.");
  if (f != std::string::npos)
    for (const char* n : {"all_final_layer.2-1.", "final_layer."}) {
      const std::string m = n + module.substr(module.find("linear") != std::string::npos ? module.rfind("linear") : module.rfind("adaLN"));
      if (has(m)) return {{P + m}};
    }
  return {};
}
bool ZImageDiT::lora_target(const std::string& mod, LoraTarget& t) {
  static const std::regex re(R"(^(layers|noise_refiner|context_refiner)\.(\d+)\.(attention|feed_forward|adaLN_modulation)\.(qkv|to_q|to_k|to_v|out|to_out\.0|w1|w2|w3|0)$)");
  std::smatch m;
  if (std::regex_match(mod, m, re)) {
    const std::string kind = m[1], mid = m[3], w = m[4];
    const int i = std::stoi(m[2]);
    const bool cond = kind == "context_refiner";
    const int u = kind == "layers" ? nref_ + i : i;
    if (cond ? i >= nctx_ : kind == "layers" ? u >= (int)run_.size() : i >= nref_) return false;
    if (mid == "adaLN_modulation") {
      if (cond || w != "0") return false;
      t.lin = &ada_; t.row0 = u * 4 * D_; t.rows = 4 * D_;
      return true;
    }
    Block& B = cond ? cond_[u] : run_[u];
    t.stack = cond ? &cstack_ : &stack_;
    t.unit = u;
    if ((mid == "attention") != (w == "qkv" || w == "to_q" || w == "to_k" || w == "to_v" || w == "out" || w == "to_out.0")) return false;
    if (w == "qkv") t.part = 0, t.rows = 3 * D_;
    else if (w == "to_q") t.part = 0, t.rows = D_;
    else if (w == "to_k") t.part = 0, t.row0 = D_, t.rows = D_;
    else if (w == "to_v") t.part = 0, t.row0 = 2 * D_, t.rows = D_;
    else if (w == "out" || w == "to_out.0") t.part = 1;
    else if (w == "w1") t.part = 2, t.rows = F_, t.glu = true;
    else if (w == "w3") t.part = 2, t.row0 = F_, t.rows = F_, t.glu = true;
    else if (w == "w2") t.part = 3;
    else return false;
    t.lin = lins(B)[t.part];
    return true;
  }
  static const std::regex rx(R"(^all_x_embedder\.\d-\d$|^x_embedder$)"), rf(R"(^(all_final_layer\.\d-\d|final_layer)\.(linear|adaLN_modulation\.1)$)");
  if (std::regex_match(mod, m, rx)) t.lin = &x_in_;
  else if (std::regex_match(mod, m, rf)) t.lin = m[2] == "linear" ? &last_ : &last_mod_, t.scale = m[2] == "linear" ? -1.f : 1.f;
  else if (mod == "cap_embedder.1") t.lin = &txt_in_;
  else if (mod == "t_embedder.mlp.0") t.lin = &t1_;
  else if (mod == "t_embedder.mlp.2") t.lin = &t2_;
  else return false;
  return true;
}

// ---------------- modulation ----------------
static std::vector<float> vec_fwd(const Linear& lin, const std::vector<float>& x, bool silu) {  // linear_vec, a LoRA included
  if (!lin.lora_active()) return linear_vec(lin, x, silu);
  std::vector<uint16_t> h(x.size());
  for (size_t i = 0; i < x.size(); i++) h[i] = f2bf(silu ? x[i] / (1.f + expf(-x[i])) : x[i]);
  DBuf d = upload(h), o((size_t)lin.N * 4), s;
  QAct qa;
  quant_act(qa, d.get(), lin.K, 1, lin.K, kern::Pro::BF16, nullptr, 0.f, lin, WT::BF16, true);
  const GemmExtra ex = lora_extra(lin, qa.xbp, qa.ldb, 1, s);
  kern::GemmOut go;
  go.out = o.get(); go.ldo = lin.N; go.mode = kern::OutMode::StoreF32;
  linear_rows(lin, qa, 0, 1, go, ex);
  return download<float>(o.get(), lin.N);
}

std::vector<float> ZImageDiT::time_vec(float t) const { return vec_fwd(t2_, vec_fwd(t1_, time_sinusoid(t, t1_.K), false), true); }

const ZImageDiT::ZMod& ZImageDiT::mod_for(float t, const std::vector<float>& strengths) {
  std::string key = strf("%a", t);
  for (float v : strengths) key += strf(",%a", v);
  auto it = mods_.find(key);
  if (it != mods_.end()) return it->second;
  ZMod m;  // (kept once it is whole: a pass that ran out of memory starts over)
  auto run = uniform_run(strengths, 1);
  LoraRun::Use use(run.get());
  const std::vector<float> e = time_vec(t), v = vec_fwd(ada_, e, false), f = vec_fwd(last_mod_, e, true);
  static_cast<Mod&>(m) = make_mod(norms_, v.data(), (int)run_.size(), D_);
  std::vector<float> fin(D_);
  for (int k = 0; k < D_; k++) fin[k] = 1.f + f[k];
  m.fin = upload(fin, false);
  return mods_[key] = std::move(m);
}

// ---------------- conditioning ----------------
std::shared_ptr<ZImageDiT::ZCond> ZImageDiT::prepare(const float* ctx, int L, int h, int w, const std::vector<float>* strengths, const std::vector<float>& weights) {
  const int Lp = (L + o_.pad - 1) / o_.pad * o_.pad;
  return prepare({{ctx, L, 1}}, {{nullptr, h, w, Lp + 1, false}}, {}, strengths, weights);
}

std::shared_ptr<ZImageDiT::ZCond> ZImageDiT::prepare(const std::vector<Text>& texts, const std::vector<Picture>& pics, const std::vector<Extra>& extras,
                                                     const std::vector<float>* strengths, const std::vector<float>& weights) {
  if (!loaded_) FAIL("DiT not loaded");
  if (texts.empty() || pics.empty() || pics.back().x) FAIL("a Z-Image conditioning needs a text and a target");
  auto c = std::make_shared<ZCond>();
  const int D = D_;
  auto padded = [&](int n) { return (n + o_.pad - 1) / o_.pad * o_.pad; };
  // ---- rows and positions ----
  struct Place { int r0, n, np; };
  std::vector<Place> pt, pp, pe;
  std::vector<float> cs;
  const RopeAxes rope(o_.axes, o_.theta);
  int M = 0;
  auto grow = [&](int n, bool clean) {
    const Place p{M, n, n ? padded(n) : o_.pad};  // (a picture without features: one run of padding)
    M += p.np;
    cs.resize((size_t)M * HD);
    if (!c->runs.empty() && c->runs.back().clean == clean) c->runs.back().n += p.np;
    else c->runs.push_back({p.r0, p.np, clean});
    return p;
  };
  auto at = [&](int r, double a, double b, double d) {
    const double pos[3] = {a, b, d};
    rope.row(pos, cs.data() + (size_t)r * HD);
  };
  for (auto& p : pics) {
    if (p.h < 1 || p.w < 1) FAIL("empty picture");
    pp.push_back(grow(p.h * p.w, p.clean));
    const Place& q = pp.back();
    for (int i = 0; i < q.np; i++) i < q.n ? at(q.r0 + i, p.pos, i / p.w, i % p.w) : at(q.r0 + i, 0, 0, 0);
  }
  c->T = pp.back().n;
  c->R = pp.back().r0;
  c->I = M;
  for (auto& p : texts) {
    if (p.n < 1 && !p.x && o_.pad == 1) FAIL("empty text");  // (none: a run of padding, as ComfyUI has it in front of a reference picture)
    pt.push_back(grow(p.n, p.clean));
    for (int i = 0; i < pt.back().np; i++) at(pt.back().r0 + i, p.pos + i, 0, 0);
  }
  const int txt_end = M;
  for (auto& p : extras) {  // laid over the grid of its picture
    pe.push_back(grow(p.h * p.w, p.clean));
    const Place& q = pe.back();
    const Picture& of = pics.at(p.of);
    // (the reference scales by the latent's size, two rows a token)
    for (int i = 0; i < q.np; i++)
      if (i < q.n) {
        const float y = (float)(i / p.w) / std::max(p.h - 1, 1) * (2 * of.h - 1), x = (float)(i % p.w) / std::max(p.w - 1, 1) * (2 * of.w - 1);
        at(q.r0 + i, p.pos, (int)y, (int)x);
      } else at(q.r0 + i, 0, 0, 0);
  }
  c->L = M - c->I;
  c->rows = M;
  c->cs = upload(cs, false);
  if (const WordWeights words = WordWeights::of(weights, texts.back().n)) {
    c->lo = pt.back().r0, c->hi = c->lo + texts.back().n;
    if (!words.bias.empty()) {
      std::vector<float> b((size_t)M + 64, 0.f);
      std::copy(words.bias.begin(), words.bias.end(), b.begin() + c->lo);
      c->bias = upload(b, false);
    }
    std::vector<int> off = words.minus;
    for (int& k : off) k += c->lo;
    c->minus.set(std::move(off), M);
  }
  // ---- embedded rows ----
  auto run = uniform_run(strengths_of(strengths), M);
  LoraRun::Use use(run.get());
  auto pad = [&](float* x, const Place& p, const DBuf& tok) { copy_rows(x + (size_t)p.n * D, tok.get(), (size_t)(p.np - p.n) * D * 4); };
  if (c->R) {
    c->ref = DBuf((size_t)c->R * D * 4, false);
    for (size_t i = 0; i + 1 < pics.size(); i++) {
      float* x = c->ref.as<float>() + (size_t)pp[i].r0 * D;
      embed(x_in_, pics[i].x, pp[i].n, x);
      pad(x, pp[i], x_pad_);
    }
  }
  c->txt = DBuf((size_t)c->L * D * 4, false);
  auto normed = [&](const float* x, int n, const Linear& lin, const DBuf& w, float* out) {
    DBuf xn((size_t)n * lin.K * 2);
    kern::QuantArgs qa;
    qa.x = x; qa.ldx = lin.K; qa.M = n; qa.K = lin.K; qa.pro = kern::Pro::RMSNormW; qa.vec = w.as<float>();
    qa.eps = o_.eps; qa.group = 0; qa.q = nullptr; qa.xo = xn.as<bf16_t>(); qa.ldxo = lin.K;
    kern::quant_rows(qa, st_main());
    kern::GemmOut o;
    o.out = out; o.ldo = D; o.mode = kern::OutMode::StoreF32;
    small_fwd(lin, xn.as<bf16_t>(), lin.K, n, o);
  };
  auto row = [&](int r) { return c->txt.as<float>() + (size_t)(r - c->I) * D; };
  for (size_t i = 0; i < texts.size(); i++) {
    if (texts[i].n) normed(texts[i].x, texts[i].n, txt_in_, txt_norm_, row(pt[i].r0));
    pad(row(pt[i].r0), pt[i], txt_pad_);
  }
  if (!extras.empty() && !sig_embed_.w) FAIL("%s takes no picture features", path_.c_str());
  for (size_t i = 0; i < extras.size(); i++) {
    if (pe[i].n) normed(extras[i].x, pe[i].n, sig_embed_, sig_norm_, row(pe[i].r0));
    pad(row(pe[i].r0), pe[i], sig_pad_);
  }
  // ---- their refiner blocks ----
  Work w;
  run_blocks(cond_, cstack_, 0, nctx_, row(c->I), txt_end - c->I, {{0, txt_end - c->I, &cond_mod_}}, c->cs.as<float>() + (size_t)c->I * HD, w, "ctx");
  if (M > txt_end)
    run_blocks(cond_, cstack_, nctx_, (int)cond_.size(), row(txt_end), M - txt_end, {{0, M - txt_end, &cond_mod_}},
               c->cs.as<float>() + (size_t)txt_end * HD, w, "ctx");
  sync();
  return c;
}

// ---------------- one step ----------------
void ZImageDiT::forward(const Item& it) {
  if (!loaded_) FAIL("DiT not loaded");
  const ZCond& c = static_cast<const ZCond&>(*it.c);
  if (it.h * it.w != c.T) FAIL("conditioning prepared for %d image tokens, got %d", c.T, it.h * it.w);
  if (mods_.size() > 64) mods_.clear();
  const std::vector<float> st = strengths_of(it.strengths);
  const ZMod* noisy = &mod_for((1.f - it.sigma) * 1000.f, st);
  const ZMod* clean = nullptr;
  std::vector<Seg> segs, isegs;
  for (auto& r : c.runs) {
    if (r.clean && !clean) clean = &mod_for(1000.f, st);
    segs.push_back({r.r0, r.n, r.clean ? clean : noisy});
    if (r.r0 < c.I) isegs.push_back({r.r0, std::min(r.n, c.I - r.r0), segs.back().m});
  }
  const int D = D_, M = c.rows;
  auto run = uniform_run(st, M);
  LoraRun::Use use(run.get());
  DBuf x((size_t)M * D * 4);
  auto at = [&](int r) { return x.as<float>() + (size_t)r * D; };
  copy_rows(at(0), c.ref.get(), (size_t)c.R * D * 4);
  embed(x_in_, it.x, c.T, at(c.R));
  copy_rows(at(c.R + c.T), x_pad_.get(), (size_t)(c.I - c.R - c.T) * D * 4);
  Work w;
  // (the target's rows; the refiner blocks in front see no words)
  WordRows words{&c.bias, &c.minus, c.R, c.R + c.T, c.lo, c.hi};
  const WordRows* weighed = c.bias || c.minus ? &words : nullptr;
  if (!it.controls.empty()) {
    forward_controlled(it, x, segs, isegs, w, weighed);
  } else {
    run_blocks(run_, stack_, 0, nref_, x.as<float>(), c.I, isegs, c.cs.as<float>(), w, "x");
    copy_rows(at(c.I), c.txt.get(), (size_t)c.L * D * 4);
    w.words = weighed;
    const std::vector<CacheRows> cr{{it.cache, it.cache_pass, 0, M, c.R, c.T}};
    run_cached(x, D, layers() - nref_, cr, [&](int l0, int l1, const std::vector<int>*) {
      run_blocks(run_, stack_, nref_ + l0, nref_ + l1, x.as<float>(), M, segs, c.cs.as<float>(), w, "x");
    });
  }
  // ---- output layer ----
  DBuf xn((size_t)c.T * D * 2), zero((size_t)D * 4);
  zero.zero();
  kern::QuantArgs qa;
  qa.x = at(c.R); qa.ldx = D; qa.M = c.T; qa.K = D; qa.pro = kern::Pro::LayerNormAB; qa.vec = noisy->fin.as<float>();
  qa.vec2 = zero.as<float>(); qa.eps = 1e-6f; qa.group = 0; qa.q = nullptr; qa.xo = xn.as<bf16_t>(); qa.ldxo = D;
  kern::quant_rows(qa, st_main());
  kern::GemmOut o;
  o.out = it.v_out; o.ldo = o_.channels; o.mode = kern::OutMode::StoreF32;
  small_fwd(last_, xn.as<bf16_t>(), D, c.T, o);
}

// ---------------- ControlNets ----------------
DBuf ZImageDiT::control_rows(ImageDiT& net, const float* given, const ImageDiT::Cond& c) {
  const ZCond& z = static_cast<const ZCond&>(c);
  if (z.R) FAIL("a ControlNet and reference pictures at once");
  return static_cast<ZImageControl&>(net).rows(given, z.T, z.I, x_pad_);
}

// As VideoX-Fun's ZImageControlTransformer2DModel: the nets' streams beside the image's refiner blocks over its rows, then beside the blocks over all
void ZImageDiT::forward_controlled(const Item& it, DBuf& x, const std::vector<Seg>& segs, const std::vector<Seg>& isegs, Work& w, const WordRows* words) {
  const ZCond& c = static_cast<const ZCond&>(*it.c);
  const int D = D_, M = c.rows, N = layers() - nref_;
  const float* cs = c.cs.as<float>();
  if (segs.size() != 1) FAIL("a ControlNet and reference pictures at once");
  const std::vector<float> e = time_vec((1.f - it.sigma) * 1000.f);
  std::vector<ZImageControl::Stream> nets;
  for (auto& u : it.controls) {
    ZImageControl& z = static_cast<ZImageControl&>(*u.net);
    z.set_act(act_);
    z.set_attn8(attn8_);
    nets.push_back(z.start(*u.rows, u.strength, it.sigma, e, c.I, M));
  }
  // ---- the image's rows ----
  for (auto& s : nets) s.net->refine_start(s, x.as<float>(), cs, w);
  for (int l = 0; l < nref_; l++) {
    bool any = false;
    for (auto& s : nets) any = s.net->refine(s, l, cs, w) || any;
    if (!any && l + 1 < nref_) {  // (nothing joins between these blocks)
      run_blocks(run_, stack_, l, nref_, x.as<float>(), c.I, isegs, cs, w, "x");
      break;
    }
    run_blocks(run_, stack_, l, l + 1, x.as<float>(), c.I, isegs, cs, w, "x");
    for (auto& s : nets) s.net->join(s, x.as<float>(), c.I, w);
  }
  for (auto& s : nets) s.net->refine_end(s, cs, w);
  // ---- all rows ----
  copy_rows(x.as<float>() + (size_t)c.I * D, c.txt.get(), (size_t)c.L * D * 4);
  run_cached(x, D, N, {{it.cache, it.cache_pass, 0, M, c.R, c.T}}, [&](int l0, int l1, const std::vector<int>*) {
    if (l0 == 0)
      for (auto& s : nets) s.net->enter(s, x.as<float>(), c.txt.as<float>(), w);
    for (int l = l0; l < l1;) {  // up to and with the next block a skip joins behind
      int to = l;
      auto here = [&](int k) { return std::any_of(nets.begin(), nets.end(), [&](auto& s) { return s.net->beside(k, N); }); };
      while (to < l1 - 1 && !here(to)) to++;
      for (auto& s : nets) s.net->step(s, to, N, cs, w);
      w.words = words;                              // (the nets read the prompt without weights)
      run_blocks(run_, stack_, nref_ + l, nref_ + to + 1, x.as<float>(), M, segs, cs, w, "x");
      w.words = nullptr;
      for (auto& s : nets) s.net->join(s, x.as<float>(), M, w);
      l = to + 1;
    }
  });
}

}  // namespace korat
