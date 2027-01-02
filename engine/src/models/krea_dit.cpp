#include "models/krea_dit.h"
#include "arch/wan.h"
#include "models/small_rows.h"
#include "models/stored_forms.h"
#include "runtime/ops.h"
#include "runtime/sched/common.h"
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <map>
#include <memory>
#include <optional>
#include <regex>
#include <nlohmann/json.hpp>

namespace korat {

static std::string krea_module(std::string k);
static const LoraNames& krea_names();

// the prefix of the makers' names in a file; a file in diffusers' names gets theirs under "" as well
static std::string find_prefix(SafeTensors& st) {
  for (const char* p : {"model.diffusion_model.", "diffusion_model.", ""})
    if (st.has(std::string(p) + "txtfusion.projector.weight")) return p;
  if (!KreaDiT::is_krea(st)) FAIL("%s does not look like a Krea 2 transformer", st.path().c_str());
  static const std::pair<const char*, const char*> last[] = {  // what is no linear
      {".norm1.weight", ".prenorm.scale"}, {".norm2.weight", ".postnorm.scale"}, {".attn.norm_q.weight", ".attn.qknorm.qnorm.scale"},
      {".attn.norm_k.weight", ".attn.qknorm.knorm.scale"}, {"txt_in.norm.weight", "txtmlp.0.scale"}, {"final_layer.norm.weight", "last.norm.scale"},
      {"final_layer.scale_shift_table", "last.modulation.lin"}, {".scale_shift_table", ".mod.lin"}};
  std::vector<std::pair<std::string, std::string>> names;
  for (auto& kv : st.all()) {
    const std::string& k = kv.first;
    std::string base = k.rfind("transformer.", 0) == 0 ? k.substr(12) : k, to;
    for (auto& [a, b] : last) {
      const size_t n = strlen(a);
      if (to.empty() && base.size() >= n && base.compare(base.size() - n, n, a) == 0) to = krea_module(base.substr(0, base.size() - n) + ".") + b;
    }
    if (!to.empty()) {  // (".", a stand-in for the rest of the name while its front was read)
      const size_t p = to.find("..");
      if (p != std::string::npos) to.erase(p, 1);
      else if (to[0] == '.') to.erase(0, 1);
    } else {
      const size_t dot = base.rfind('.');
      to = krea_module(base.substr(0, dot)) + base.substr(dot);
    }
    if (to != k) names.push_back({to, k});
  }
  for (auto& [to, k] : names) st.alias(to, k);
  return "";
}

bool KreaDiT::is_krea(const SafeTensors& st) {
  for (const char* p : {"model.diffusion_model.txtfusion", "diffusion_model.txtfusion", "txtfusion", "text_fusion", "transformer.text_fusion"})
    if (st.has(std::string(p) + ".projector.weight")) return true;
  return false;
}

static int out_rows(const SafeTensors& st, const std::string& p) { return linear_nk(st, p).first; }

float krea_mu(int image_tokens) {
  const double x1 = 256, x2 = 6400, y1 = 0.5, y2 = 1.15;
  const double m = (y2 - y1) / (x2 - x1);
  return (float)(m * image_tokens + (y1 - m * x1));
}

std::vector<float> krea_sigmas(int steps, float mu, int image_tokens) {
  steps = std::max(1, steps);
  const double m = mu < 0.f ? krea_mu(image_tokens) : mu;
  const double em = exp(m);
  std::vector<float> s;
  for (int i = 0; i < steps; i++) {
    // np.linspace(1, 1/n, n) in float64, exponential time shift (sigma exponent 1), as the diffusers pipeline
    const double lin = steps > 1 ? 1.0 + (1.0 / steps - 1.0) * i / (steps - 1) : 1.0;
    s.push_back((float)(em / (em + (1.0 / lin - 1.0))));
  }
  s.push_back(0.f);
  return s;
}

// ---------------- load ----------------
// ---------------- what is no linear ----------------
void KreaDiT::small_ends(const SafeTensors& st, const std::string& P) {
  txt_norm = load_vec_f32(st, P + "txtmlp.0.scale", 0, 1.f);
  proj_w_ = st.to_f32(P + "txtfusion.projector.weight");
  NTAP_ = (int)proj_w_.size();
  lastn_ = st.to_f32(P + "last.norm.scale");
  for (auto& v : lastn_) v += 1.f;
  lastmod_ = st.to_f32(P + "last.modulation.lin");
  if ((int)lastmod_.size() != 2 * D_) FAIL("%s: unexpected final modulation", st.path().c_str());
}
void KreaDiT::small_text(const SafeTensors& st, const std::string& b, TBlock& B) {
  B.n1 = load_vec_f32(st, b + "prenorm.scale", 0, 1.f);
  B.n2 = load_vec_f32(st, b + "postnorm.scale", 0, 1.f);
  B.qn = load_vec_f32(st, b + "attn.qknorm.qnorm.scale", 0, 1.f);
  B.kn = load_vec_f32(st, b + "attn.qknorm.knorm.scale", 0, 1.f);
}
void KreaDiT::small_block(const SafeTensors& st, const std::string& b, Block& B) {  // (in order: the host's rows go behind those before)
  B.qn = load_vec_f32(st, b + "attn.qknorm.qnorm.scale", 0, 1.f);
  B.kn = load_vec_f32(st, b + "attn.qknorm.knorm.scale", 0, 1.f);
  auto a = st.to_f32(b + "prenorm.scale"), c = st.to_f32(b + "postnorm.scale"), m = st.to_f32(b + "mod.lin");
  if ((int)m.size() != 6 * D_) FAIL("%s: unexpected block modulation size", st.path().c_str());
  for (auto& v : a) v += 1.f;
  for (auto& v : c) v += 1.f;
  n1h_.insert(n1h_.end(), a.begin(), a.end());
  n2h_.insert(n2h_.end(), c.begin(), c.end());
  modh_.insert(modh_.end(), m.begin(), m.end());
}
// ... all of it once more (LoraState::small_change)
void KreaDiT::load_small(SafeTensors& st) {
  const std::string P = find_prefix(st);
  small_ends(st, P);
  for (int i = 0; i < (int)tblocks.size(); i++)
    small_text(st, P + (i < n_layerwise_ ? strf("txtfusion.layerwise_blocks.%d.", i) : strf("txtfusion.refiner_blocks.%d.", i - n_layerwise_)), tblocks[i]);
  n1h_.clear(); n2h_.clear(); modh_.clear();
  for (int i = 0; i < L_; i++) small_block(st, P + strf("blocks.%d.", i), blocks[i]);
  sync();
}

void KreaDiT::load(const std::string& path, const WConv& conv, size_t reserve) {
  if (loaded_ && path == path_ && conv == conv_) return;
  unload();
  GgTuneScope gg_scope;  // the GGUF linears of this model share one throughput-path threshold
  reserve_ = reserve;
  Timer t;
  auto stp = std::make_shared<SafeTensors>(path);  // shared with the block stack (re-reads)
  SafeTensors& st = *stp;
  const std::string P = find_prefix(st);
  lora_.load(st, krea_names());
  nf4_forms(st);
  const WConv keep{WT::BF16};
  first = load_linear(st, P + "first", keep);
  t1 = load_linear(st, P + "tmlp.0", keep);
  t2 = load_linear(st, P + "tmlp.2", keep);
  tproj = load_linear(st, P + "tproj.1", keep);
  txt1 = load_linear(st, P + "txtmlp.1", keep);
  txt2 = load_linear(st, P + "txtmlp.3", keep);
  last_lin = load_linear(st, P + "last.linear", keep);
  D_ = first.N;
  TDIM_ = t1.K;
  TD_ = txt1.K;
  if (first.K != CIN || last_lin.N != CIN || tproj.N != 6 * D_ || D_ % HD) FAIL("%s: unexpected Krea 2 dimensions", path.c_str());
  H_ = D_ / HD;
  small_ends(st, P);

  // ---- text fusion blocks (16-bit as shipped) ----
  tblocks.clear();
  n_layerwise_ = 0;
  auto load_tblock = [&](const std::string& b) {
    TBlock B;
    RowPlace glu;
    glu.kind = RowPlace::Swiglu;  // [gate; up] -> [16 gate | 16 up]
    B.qkvg = load_linear_placed(st, {b + "attn.wq", b + "attn.wk", b + "attn.wv", b + "attn.gate"}, keep, false, {});
    B.out = load_linear(st, b + "attn.wo", keep, false);
    B.gate_up = load_linear_placed(st, {b + "mlp.gate", b + "mlp.up"}, keep, false, glu);
    B.down = load_linear(st, b + "mlp.down", keep, false);
    small_text(st, b, B);
    return B;
  };
  for (int i = 0; st.has(P + strf("txtfusion.layerwise_blocks.%d.prenorm.scale", i)); i++, n_layerwise_++)
    tblocks.push_back(load_tblock(P + strf("txtfusion.layerwise_blocks.%d.", i)));
  for (int i = 0; st.has(P + strf("txtfusion.refiner_blocks.%d.prenorm.scale", i)); i++)
    tblocks.push_back(load_tblock(P + strf("txtfusion.refiner_blocks.%d.", i)));
  if (tblocks.empty()) FAIL("%s: no text-fusion blocks", path.c_str());
  {
    const std::string b0 = P + "txtfusion.refiner_blocks.0.";
    TH_ = out_rows(st, b0 + "attn.wq") / HD;
    TF_ = out_rows(st, b0 + "mlp.gate");
    if (out_rows(st, b0 + "attn.wk") != TH_ * HD) FAIL("%s: grouped text-fusion attention is not supported", path.c_str());
  }
  L_ = 0;
  while (st.has(P + strf("blocks.%d.prenorm.scale", L_))) L_++;
  if (L_ == 0) FAIL("%s: no Krea 2 blocks", path.c_str());
  HKV_ = out_rows(st, P + "blocks.0.attn.wk") / HD;
  F_ = out_rows(st, P + "blocks.0.mlp.gate");
  if (H_ % HKV_) FAIL("%s: %d query heads with %d key-value heads", path.c_str(), H_, HKV_);

  RowPlace qkv, glu, pad;
  qkv.use = sched::WeightUse::DitQkv;
  glu.kind = RowPlace::Swiglu;
  pad.pad = true;  // mlp.down K = 16384: power-of-two rows
  auto specs_of = [&](int i) -> std::vector<LinearSpec> {
    const std::string b = P + strf("blocks.%d.", i);
    return {{{b + "attn.wq", b + "attn.wk", b + "attn.wv", b + "attn.gate"}, false, qkv},
            {{b + "attn.wo"}, false, {}},
            {{b + "mlp.gate", b + "mlp.up"}, false, glu},
            {{b + "mlp.down"}, false, pad}};
  };
  // ---- how many blocks fit next to `reserve` ----
  const std::string own = st.all().count(P + "blocks.0.prenorm.scale") ? P + "blocks." : st.all().count("transformer.transformer_blocks.0.norm1.weight") ? "transformer.transformer_blocks." : "transformer_blocks.";
  const std::vector<size_t> per = block_bytes(st, own, L_, conv);  // device bytes of each block
  sync();
  device_trim();
  datapath::UnitStack::Fit fit;
  fit.free = device_free_mem();
  fit.reserve = reserve + gg_dense_scratch(st, specs_of(0));
  fit.margin = 0;
  fit.what = "Krea DiT";
  blocks.resize(L_);
  {  // the block stack: resident blocks into VRAM, streamed ones into their RAM images (or the model file)
    std::vector<std::vector<LinearSpec>> specs;
    std::vector<std::vector<Linear*>> lins;
    for (int i = 0; i < L_; i++) {
      specs.push_back(specs_of(i));
      lins.push_back({&blocks[i].qkvg, &blocks[i].out, &blocks[i].gate_up, &blocks[i].down});
    }
    const WConv laid = settled(st, specs[0][2].names[0], conv);
    stack_.begin(std::make_shared<LinearBlockSource>(stp, laid, std::move(specs), std::move(lins)),
                 datapath::UnitStack::plan(per, fit), true);
  }

  n1h_.clear(); n2h_.clear(); modh_.clear();
  UploadBatch batch;
  {
    UploadBatch::Use use(batch);
    for (int i = 0; i < L_; i++) {
      const std::string b = P + strf("blocks.%d.", i);
      Block& B = blocks[i];
      stack_.load(i);
      small_block(st, b, B);
    }
  }
  batch.wait();
  sync();
  for (int i = 0; i < L_; i++)  // this model's GGUF throughput-path threshold, timed on its first resident block
    if (!stack_.streamed(i)) {
      stack_.here(i);
      gg_calibrate(*gg_scope.tune, {&blocks[i].qkvg, &blocks[i].out, &blocks[i].gate_up, &blocks[i].down}, path);
      break;
    }
  stack_.finish();
  bytes_ = 0;
  for (auto* l : {&first, &t1, &t2, &tproj, &txt1, &txt2, &last_lin}) bytes_ += l->bytes();
  for (auto& B : tblocks) bytes_ += B.qkvg.bytes() + B.out.bytes() + B.gate_up.bytes() + B.down.bytes();
  for (auto& B : blocks) bytes_ += B.qkvg.bytes() + B.out.bytes() + B.gate_up.bytes() + B.down.bytes();
  bytes_ += stack_.slot_bytes();
  conv_ = conv;
  path_ = path;
  loaded_ = true;
  mods_.clear();
  const Linear& g = blocks[0].gate_up;
  LOGI("Krea DiT loaded from %s: %d blocks (%d x %d / %d heads) %s%s, %d text blocks, %.2f GiB on GPU, %d/%d blocks streamed, "
       "%.0f ms",
       path.c_str(), L_, D_, H_, HKV_, kern::dt_name(g.wt), g.group ? strf("+rot%d", g.group).c_str() : "", (int)tblocks.size(),
       bytes_ / 1073741824.0, stack_.n_streamed(), L_, t.ms());
}

std::string KreaDiT::mode_desc() const {
  if (blocks.empty()) return "";
  const Linear& g = blocks[0].gate_up;
  return strf("W %s%s / A %s / attn %s, %d/%d blocks streamed", weight_name(g).c_str(), g.group ? strf("+rot%d", g.group).c_str() : "",
              act_.ran(g.wt).c_str(), attn8_ ? "int8" : "bf16", stack_.n_streamed(), L_);
}



void KreaDiT::acquire(int l) { stack_.acquire(l); }

void KreaDiT::release(int l) { stack_.release(l); }

void KreaDiT::unload() {
  stack_.clear();
  blocks.clear();
  tblocks.clear();
  first = Linear(); t1 = Linear(); t2 = Linear(); tproj = Linear(); txt1 = Linear(); txt2 = Linear(); last_lin = Linear();
  txt_norm.reset();
  proj_w_.clear();
  proj_lora_.clear();
  n1h_.clear(); n2h_.clear(); modh_.clear(); lastn_.clear(); lastmod_.clear();
  mods_.clear();
  lora_.unload();
  lites_.drop();
  loaded_ = false;
  path_.clear();
  bytes_ = 0;
}

// ---------------- LoRA ----------------

static std::string krea_module(std::string k) {
  if (k.find('.') == std::string::npos) {  // kohya: (lora_unet_)blocks_3_attn_wq, or in diffusers' names
    k = std::regex_replace(k, std::regex(R"(^blocks_(\d+)_(attn|mlp)_)"), "blocks.$1.$2.");
    k = std::regex_replace(k, std::regex(R"(^txtfusion_(layerwise_blocks|refiner_blocks)_(\d+)_(attn|mlp)_)"), "txtfusion.$1.$2.$3.");
    k = std::regex_replace(k, std::regex(R"(^(tmlp|txtmlp|tproj)_(\d+)$)"), "$1.$2");
    k = std::regex_replace(k, std::regex(R"(^last_linear$)"), "last.linear");
    k = std::regex_replace(k, std::regex(R"(^txtfusion_projector$)"), "txtfusion.projector");
    k = std::regex_replace(k, std::regex(R"(^transformer_blocks_(\d+)_attn_(to_q|to_k|to_v|to_gate)$)"), "transformer_blocks.$1.attn.$2");
    k = std::regex_replace(k, std::regex(R"(^transformer_blocks_(\d+)_attn_to_out_0$)"), "transformer_blocks.$1.attn.to_out.0");
    k = std::regex_replace(k, std::regex(R"(^transformer_blocks_(\d+)_ff_(gate|up|down)$)"), "transformer_blocks.$1.ff.$2");
  }
  // diffusers Krea2Transformer2DModel names
  static const std::pair<const char*, const char*> pre[] = {
      {"img_in", "first"}, {"time_embed.linear_1", "tmlp.0"}, {"time_embed.linear_2", "tmlp.2"},
      {"time_mod_proj", "tproj.1"}, {"txt_in.linear_1", "txtmlp.1"}, {"txt_in.linear_2", "txtmlp.3"},
      {"text_fusion.", "txtfusion."}, {"transformer_blocks.", "blocks."}, {"final_layer.linear", "last.linear"}};
  for (auto& [a, b] : pre)
    if (k.rfind(a, 0) == 0) { k = std::string(b) + k.substr(strlen(a)); break; }
  static const std::pair<const char*, const char*> mid[] = {
      {".attn.to_q", ".attn.wq"}, {".attn.to_k", ".attn.wk"}, {".attn.to_v", ".attn.wv"},
      {".attn.to_out.0", ".attn.wo"}, {".attn.to_gate", ".attn.gate"}, {".ff.", ".mlp."}};
  for (auto& [a, b] : mid) {
    const size_t p = k.find(a), n = strlen(a);
    // whole name parts only: the match ends the name, is followed by '.', or ends in '.' itself (".ff.")
    if (p != std::string::npos && (p + n == k.size() || k[p + n] == '.' || a[n - 1] == '.'))
      k = k.substr(0, p) + b + k.substr(p + n);
  }
  return k;
}

static const LoraNames& krea_names() {
  static const LoraNames n{[](const SafeTensors&) { return krea_module; },
                           [](const SafeTensors& ckpt, const std::string& module) -> std::vector<LoraRows> {
                             if (module == "txtfusion.projector") return {};  // (a small tensor: its numbers go where it is read)
                             auto has = [&](const std::string& l) { return ckpt.has(l + ".weight") || ckpt.has(l + "._weight_qdata"); };
                             for (const char* p : {"model.diffusion_model.", "diffusion_model.", ""})
                               if (has(p + module)) return {{p + module}};
                             for (auto& kv : ckpt.all()) {  // (diffusers' names, not yet called the makers')
                               const std::string& k = kv.first;
                               if (k.size() < 8 || k.compare(k.size() - 7, 7, ".weight")) continue;
                               const std::string l = k.substr(0, k.size() - 7);
                               if (krea_module(l.rfind("transformer.", 0) == 0 ? l.substr(12) : l) == module) return {{l}};
                             }
                             return {};
                           },
                           [](const std::string& key) {  // (a control LoRA's input layer: widen)
                             return key.size() > 11 && (key.compare(key.size() - 12, 12, "first.weight") == 0 || key.compare(key.size() - 10, 10, "first.bias") == 0);
                           },
                           true};
  return n;
}

bool KreaDiT::lora_place(const std::string& mod, LoraPlace& t) {
  static const std::regex re(R"(^(blocks|txtfusion\.layerwise_blocks|txtfusion\.refiner_blocks)\.(\d+)\.(attn|mlp)\.(wq|wk|wv|gate|wo|up|down)$)");
  std::smatch m;
  if (!std::regex_match(mod, m, re)) {
    static const std::map<std::string, Linear KreaDiT::*> small = {{"first", &KreaDiT::first}, {"tmlp.0", &KreaDiT::t1}, {"tmlp.2", &KreaDiT::t2}, {"tproj.1", &KreaDiT::tproj},
                                                                   {"txtmlp.1", &KreaDiT::txt1}, {"txtmlp.3", &KreaDiT::txt2}, {"last.linear", &KreaDiT::last_lin}};
    const auto it = small.find(mod);
    if (it == small.end()) return false;
    t.lin = &(this->*it->second);
    return true;
  }
  const bool main = m[1] == "blocks", attn = m[3] == "attn";
  int b = std::stoi(m[2]);
  if (m[1] == "txtfusion.refiner_blocks") b += n_layerwise_;
  else if (!main && b >= n_layerwise_) return false;
  if (b >= (main ? L_ : (int)tblocks.size())) return false;
  const std::string w = m[4];
  const int Dq = main ? D_ : TD_, Dk = main ? HKV_ * HD : TD_, F = main ? F_ : TF_;
  if (attn) {
    if (w == "wq") t.part = 0, t.rows = Dq;
    else if (w == "wk") t.part = 0, t.row0 = Dq, t.rows = Dk;
    else if (w == "wv") t.part = 0, t.row0 = Dq + Dk, t.rows = Dk;
    else if (w == "gate") t.part = 0, t.row0 = Dq + 2 * Dk, t.rows = Dq;
    else if (w == "wo") t.part = 1;
    else return false;
  } else if (w == "gate") t.part = 2, t.rows = F, t.glu = true;
  else if (w == "up") t.part = 2, t.row0 = F, t.rows = F, t.glu = true;
  else if (w == "down") t.part = 3;
  else return false;
  auto pick = [&](auto& B) { Linear* const l[4] = {&B.qkvg, &B.out, &B.gate_up, &B.down}; return l[t.part]; };
  if (main) t.lin = pick(blocks[b]), t.stack = &stack_, t.unit = b;
  else t.lin = pick(tblocks[b]);
  return true;
}

bool KreaDiT::lora_needs_reload(const std::vector<LoraSpec>& loras, bool dynamic) { return lora_.needs_reload(path_, krea_names(), loras, dynamic); }

void KreaDiT::set_loras(const std::vector<LoraSpec>& loras, bool dynamic, bool keep) {
  if (!loaded_) FAIL("DiT not loaded");
  if (lora_.is(loras, dynamic, keep)) return;
  if (lora_needs_reload(loras, dynamic)) {
    LOGI("Krea DiT: other LoRAs in its weights, reloading %s", path_.c_str());
    const std::string p = path_;
    const WConv c = conv_;
    const size_t r = reserve_;
    unload();
    lora_.expect(loras);
    load(p, c, r);
  }
  for (auto& B : blocks) for (Linear* l : {&B.qkvg, &B.out, &B.gate_up, &B.down}) l->loras.clear();
  for (auto& B : tblocks) for (Linear* l : {&B.qkvg, &B.out, &B.gate_up, &B.down}) l->loras.clear();
  for (Linear* l : {&first, &t1, &t2, &tproj, &txt1, &txt2, &last_lin}) l->loras.clear();
  mods_.clear();
  proj_lora_.clear();
  lites_.drop();
  if (const auto st = lora_.small_change(path_, krea_names(), loras, dynamic)) load_small(*st);
  Timer tm;
  LoraHooks on;
  on.keep = keep;
  on.place = [this](const std::string& m, LoraPlace& t) { return lora_place(m, t); };
  on.done = [](size_t, const std::string& m) { return m == "txtfusion.projector"; };  // (twelve numbers, on the host)
  const LoraDone done = lora_.apply(path_, krea_names(), loras, dynamic, on);
  const auto& files = lora_.set().files();
  int fused = 0;
  for (size_t s = 0; s < files.size(); s++)
    for (const LoraPair& p : files[s].pairs) {
      if (p.module != "txtfusion.projector") continue;
      const std::vector<float> a = files[s].st->to_f32(p.a), b = files[s].st->to_f32(p.b);
      const int r = (int)b.size();
      if ((int)a.size() != r * NTAP_) FAIL("%s: the projection's LoRA has another size", files[s].spec.path.c_str());
      std::vector<float> d(NTAP_, 0.f);
      for (int j = 0; j < NTAP_; j++) {
        for (int c = 0; c < r; c++) d[j] += b[c] * a[(size_t)c * NTAP_ + j];
        d[j] *= p.alpha / r;
      }
      proj_lora_.push_back({(int)s, d});
      fused++;
    }
  if (!lora_.specs().empty())
    LOGI("LoRA: %d modules merged into %s weights, %d as runtime branch%s, %.0f ms", done.merged, kern::dt_name(weight_type()), done.branches,
         dynamic ? " (per-request strengths)" : "", tm.ms());
}

void KreaDiT::set_lites(const std::vector<std::string>& paths, const std::vector<float>* strengths) {
  if (!loaded_) FAIL("DiT not loaded");
  const std::vector<float> st = lora_.strengths_of(strengths);
  std::string key;
  for (float s : st) key += strf("%g,", s);
  if (lites_.is(paths, key)) return;
  const auto run = uniform_lora_run(st, 256);
  LoraRun::Use use(run.get());
  lites_.set(paths, key, D_, lora_.one_slot(), [&](const Lllite::Module& m, int n) -> LitePlace {
    if (n != L_) FAIL("a ControlNet-LLLite file of %d blocks for a model of %d", n, L_);
    const int Dkv = HKV_ * HD;
    Linear* const lin = &blocks[m.block].qkvg;
    if (m.target == "q") return {lin, m.block, 0, D_};
    if (m.target == "k") return {lin, m.block, D_, Dkv};
    if (m.target == "v") return {lin, m.block, D_ + Dkv, Dkv};
    return {};
  }, [&](int b, bool on) { on ? acquire(b) : release(b); });
}

// the 12 -> 1 projection with the LoRAs on it
DBuf KreaDiT::projection(const std::vector<float>& strengths) const {
  std::vector<float> w = proj_w_;
  for (auto& [s, d] : proj_lora_)
    for (int j = 0; j < NTAP_; j++) w[j] += d[j] * lora_.specs()[s].strength * (strengths.empty() ? 1.f : strengths[s]);
  return upload(w, false);
}

static inline float gelu_tanh(float x) {
  return 0.5f * x * (1.f + tanhf(0.7978845608028654f * (x + 0.044715f * x * x * x)));
}

// ---------------- modulation ----------------
const KreaDiT::Mod& KreaDiT::mod_for(float sigma, const std::vector<float>& st) {
  std::string key = strf("%a", sigma);
  for (float v : st) key += strf(",%a", v);
  auto it = mods_.find(key);
  if (it != mods_.end()) return it->second;
  Mod m;  // (kept once it is whole: a pass that ran out of memory starts over)
  modulation(sigma, m, st);
  return mods_[key] = std::move(m);
}

void KreaDiT::modulation(float sigma, Mod& m, const std::vector<float>& st) {
  auto run = uniform_lora_run(st, 1);
  LoraRun::Use use(run.get());
  const int D = D_, half = TDIM_ / 2;
  // t in the model dtype (bf16), x1000 in fp32; fp32 frequencies exp(-ln(1e4) i / half); cos | sin -> bf16
  const float tt = bf2f(f2bf(sigma)) * 1000.f;
  std::vector<uint16_t> emb(TDIM_);
  for (int i = 0; i < half; i++) {
    const float fr = expf(-9.210340371976184f * (float)i / (float)half);
    const float a = tt * fr;
    emb[i] = f2bf(cosf(a));
    emb[half + i] = f2bf(sinf(a));
  }
  DBuf e = upload(emb);
  DBuf h1(D * 4), tv(D * 4);
  kern::GemmOut o;
  o.out = h1.get(); o.ldo = D; o.mode = kern::OutMode::StoreF32;
  small_rows(t1, e.as<bf16_t>(), TDIM_, 1, o);
  auto hv = download<float>(h1.get(), D);
  std::vector<uint16_t> hb(D);
  for (int i = 0; i < D; i++) hb[i] = f2bf(gelu_tanh(hv[i]));
  DBuf hbd = upload(hb);
  o.out = tv.get();
  small_rows(t2, hbd.as<bf16_t>(), D, 1, o);
  const std::vector<float> t = download<float>(tv.get(), D);  // t (tmlp output)
  for (int i = 0; i < D; i++) hb[i] = f2bf(gelu_tanh(t[i]));
  DBuf gd = upload(hb);
  DBuf tvec((size_t)6 * D * 4);
  o.out = tvec.get(); o.ldo = 6 * D;
  small_rows(tproj, gd.as<bf16_t>(), D, 1, o);
  const std::vector<float> tv6 = download<float>(tvec.get(), 6 * D);
  std::vector<float> a1((size_t)L_ * D), b1((size_t)L_ * D), g1((size_t)L_ * D), a2((size_t)L_ * D), b2((size_t)L_ * D),
      g2((size_t)L_ * D);
  for (int l = 0; l < L_; l++) {
    const float* bias = modh_.data() + (size_t)l * 6 * D;
    for (int k = 0; k < D; k++) {
      // prescale, preshift, pregate, postscale, postshift, postgate
      const float v0 = tv6[k] + bias[k], v1 = tv6[D + k] + bias[D + k], v2 = tv6[2 * D + k] + bias[2 * D + k];
      const float v3 = tv6[3 * D + k] + bias[3 * D + k], v4 = tv6[4 * D + k] + bias[4 * D + k], v5 = tv6[5 * D + k] + bias[5 * D + k];
      const size_t i = (size_t)l * D + k;
      a1[i] = n1h_[i] * (1.f + v0);
      b1[i] = v1;
      g1[i] = v2;
      a2[i] = n2h_[i] * (1.f + v3);
      b2[i] = v4;
      g2[i] = v5;
    }
  }
  m.a1 = upload(a1, false); m.b1 = upload(b1, false); m.g1 = upload(g1, false);
  m.a2 = upload(a2, false); m.b2 = upload(b2, false); m.g2 = upload(g2, false);
  std::vector<float> af(D), bf(D);
  for (int k = 0; k < D; k++) {
    af[k] = lastn_[k] * (1.f + t[k] + lastmod_[k]);  // scale = t + lin[0], shift = t + lin[1]
    bf[k] = t[k] + lastmod_[D + k];
  }
  m.af = upload(af, false);
  m.bf = upload(bf, false);
}

// ---------------- profiling (KORAT_PROFILE=1) ----------------
namespace {
struct Prof {
  bool on = getenv("KORAT_PROFILE") != nullptr;
  std::map<std::string, double> ms;
  hipEvent_t a = nullptr, b = nullptr;
  std::string cur;
  void begin(const char* name) {
    if (!on) return;
    if (!a) { (void)hipEventCreate(&a); (void)hipEventCreate(&b); }
    (void)hipEventRecord(a, st_main());
    cur = name;
  }
  void end() {
    if (!on) return;
    (void)hipEventRecord(b, st_main());
    (void)hipEventSynchronize(b);
    float t = 0;
    (void)hipEventElapsedTime(&t, a, b);
    ms[cur] += t;
  }
  void report(const char* what) {
    if (!on) return;
    double tot = 0;
    for (auto& kv : ms) tot += kv.second;
    std::string s;
    for (auto& kv : ms) s += strf(" %s=%.1f", kv.first.c_str(), kv.second);
    LOGI("profile %s: total %.1f ms:%s", what, tot, s.c_str());
    ms.clear();
  }
};
Prof g_prof;
}  // namespace

// ---------------- text fusion ----------------
void KreaDiT::text_block(const TBlock& B, DBuf& x, int M, int group) {
  QAct qa;
  const int TD = TD_, TH = TH_, TF = TF_;
  const int mpad = (M + 63) / 64 * 64;
  DBuf qkvg((size_t)M * 4 * TD * 2), q((size_t)M * TD * 2), k((size_t)M * TD * 2), vr((size_t)M * TD * 2),
      vt((size_t)TD * mpad * 2), o((size_t)M * TD * 2), h((size_t)M * TF * 2);
  vt.zero();
  DBuf lo, hi;
  if (group > 0) {
    std::vector<int> l(M), u(M);
    for (int r = 0; r < M; r++) { l[r] = r / group * group; u[r] = l[r] + group; }
    lo = upload(l);
    hi = upload(u);
  }
  quant_act(qa, x.get(), TD, M, TD, kern::Pro::RMSNormW, B.n1.as<float>(), 1e-5f, B.qkvg, WT::BF16, B.qkvg.has_lora());
  kern::GemmOut go;
  go.out = qkvg.get(); go.ldo = 4 * TD; go.mode = kern::OutMode::StoreBF16;
  linear_tail(B.qkvg, qa, M, go);
  kern::QKVArgs qk;
  qk.qkv = qkvg.as<bf16_t>(); qk.ld = 4 * TD; qk.M = M; qk.Hq = TH; qk.Hk = TH; qk.D = HD;
  qk.qw = B.qn.as<float>(); qk.kw = B.kn.as<float>(); qk.eps = 1e-5f; qk.cs = nullptr; qk.rope_half = 0;
  qk.q = q.as<bf16_t>(); qk.ldq = TD; qk.k = k.as<bf16_t>(); qk.ldk = TD; qk.v = vr.as<bf16_t>(); qk.ldv = TD;
  kern::qkv_norm_rope(qk, st_main());
  kern::transpose_bf16(vr.as<bf16_t>(), M, TD, TD, vt.as<bf16_t>(), mpad, st_main());
  kern::AttnArgs at;
  at.q = q.as<bf16_t>(); at.q_ts = TD; at.q_hs = HD;
  at.ka = k.as<bf16_t>(); at.va = vt.as<bf16_t>(); at.a_ts = TD; at.a_hs = HD; at.lenA = M;
  at.a_vhs = (int64_t)HD * mpad; at.a_vds = mpad;
  at.kb = at.ka; at.vb = at.va; at.b_ts = TD; at.b_hs = HD; at.lenB = 0; at.b_vhs = at.a_vhs; at.b_vds = at.a_vds;
  at.v_trans = true;
  at.o = o.as<bf16_t>(); at.o_ts = TD; at.o_hs = HD;
  at.Mq = M; at.heads = TH; at.heads_per_kv = 1; at.d = HD; at.scale = 1.f / sqrtf((float)HD);
  if (group > 0) { at.kv_lo = lo.as<int>(); at.kv_hi = hi.as<int>(); }
  rt::attention(at, st_main());
  kern::sigmoid_gate(o.as<bf16_t>(), TD, qkvg.as<bf16_t>() + 3 * TD, 4 * TD, HD, M, TH, HD, st_main());
  quant_act(qa, o.get(), TD, M, TD, kern::Pro::BF16, nullptr, 0.f, B.out, WT::BF16, B.out.has_lora());
  go.out = x.get(); go.ldo = TD; go.mode = kern::OutMode::AddF32;
  linear_tail(B.out, qa, M, go);
  quant_act(qa, x.get(), TD, M, TD, kern::Pro::RMSNormW, B.n2.as<float>(), 1e-5f, B.gate_up, WT::BF16, B.gate_up.has_lora());
  DBuf ls;
  const GemmExtra ex = lora_extra(B.gate_up, qa.xbp, qa.ldb, M, ls);
  linear_glu(B.gate_up, qa, h.get(), TF, false, kern::Glu::Silu, ex);
  quant_act(qa, h.get(), TF, M, TF, kern::Pro::BF16, nullptr, 0.f, B.down, WT::BF16, B.down.has_lora());
  go.out = x.get(); go.ldo = TD; go.mode = kern::OutMode::AddF32;
  linear_tail(B.down, qa, M, go);
}

void KreaDiT::prepare_cond(const float* taps, int L, int h, int w, KreaCond& out, const std::vector<float>* strengths, const std::vector<KreaRef>& refs,
                           KreaRefs how, const std::vector<float>& weights) {
  if (!loaded_) FAIL("DiT not loaded");
  if (L < 1) FAIL("empty conditioning");
  out.L = L;
  out.T = h * w;
  int R = 0;
  for (auto& r : refs) R += r.h * r.w;
  out.R = how == KreaRefs::Kept ? 0 : R;
  out.clean = how == KreaRefs::Joint;
  // ---- RoPE: image (0, y, x), text (0, 0, 0), references where they say; head dims 32 / 48 / 48, theta 1000, float64 angles ----
  const int P = HD / 2, ax[3] = {HD - 12 * (HD / 16), 6 * (HD / 16), 6 * (HD / 16)};
  std::vector<double> om;
  std::vector<int> axis;
  for (int a = 0; a < 3; a++)
    for (int i = 0; i < ax[a] / 2; i++) {
      om.push_back(1.0 / pow(1000.0, (double)(2 * i) / ax[a]));
      axis.push_back(a);
    }
  std::vector<float> cs((size_t)(out.T + L) * P * 2), rs((size_t)R * P * 2);
  auto turn = [&](std::vector<float>& to, size_t r, const double (&pos)[3]) {
    for (int p = 0; p < P; p++) {
      const double a = pos[axis[p]] * om[p];
      to[(r * P + p) * 2] = (float)cos(a);
      to[(r * P + p) * 2 + 1] = (float)sin(a);
    }
  };
  for (int r = 0; r < out.T + L; r++) turn(cs, r, {0.0, r < out.T ? (double)(r / w) : 0.0, r < out.T ? (double)(r % w) : 0.0});
  {
    size_t at = 0;
    for (auto& r : refs)
      for (int i = 0; i < r.h * r.w; i++) turn(rs, at++, {r.frame, r.y + (i / r.w) * r.dy, r.x + (i % r.w) * r.dx});
  }
  if (out.R) cs.insert(cs.end(), rs.begin(), rs.end());
  out.cs = upload(cs, false);
  // ---- references ----
  const std::vector<float> st = lora_.strengths_of(strengths);
  out.ref.reset();
  out.kv.reset();
  out.bias.reset();
  if (R) {
    DBuf x((size_t)R * D_ * 4, false);
    size_t at = 0;
    for (auto& r : refs) {
      const int n = r.h * r.w;
      const auto run = uniform_lora_run(st, n);
      LoraRun::Use use(run.get());
      DBuf b((size_t)n * CIN * 2);
      kern::f32_to_bf16(r.lat, b.as<bf16_t>(), (int64_t)n * CIN, st_main());
      kern::GemmOut o;
      o.out = x.as<float>() + at * D_; o.ldo = D_; o.mode = kern::OutMode::StoreF32;
      small_rows(first, b.as<bf16_t>(), CIN, n, o);
      at += n;
    }
    if (how == KreaRefs::Kept) {
      auto kv = std::make_shared<KreaKV>();
      const DBuf dcs = upload(rs);
      const std::vector<Seg> segs = {{0, R, &mod_for(0.f, st), 0}};
      const std::vector<AttItem> att = {{0, R, R}};
      const auto run = uniform_lora_run(st, R);
      room(*kv, R, h * w + L);
      run_blocks({{x.as<float>(), R, &segs, dcs.as<float>(), &att, run.get(), true}}, 0, -1, kv.get());
      out.kv = kv;
    } else {
      out.ref = std::move(x);
    }
  }
  // ---- what the target's rows add to the scores of words and references, and the words they take off ----
  {
    const bool boosts = std::any_of(refs.begin(), refs.end(), [](const KreaRef& r) { return r.boost != 1.f; });
    if (boosts && how == KreaRefs::Kept) FAIL("references whose keys are kept take no attention factor");
    const WordWeights words = WordWeights::of(weights, L);
    const int P0 = out.kv ? out.kv->P : 0;
    if (boosts || !words.bias.empty()) {
      std::vector<float> b((size_t)P0 + out.T + L, 0.f);
      for (size_t i = 0; i < words.bias.size(); i++) b[P0 + out.T + i] = words.bias[i];
      if (out.R)
        for (auto& r : refs)
          for (int i = 0; i < r.h * r.w; i++) b.push_back(boosts && (r.where.empty() || r.where[i]) ? logf(std::max(r.boost, 1e-4f)) : 0.f);
      out.bias = upload(b, false);
      out.bias_lo = P0 + out.T + (words.bias.empty() ? L : 0);
    }
    std::vector<int> off = words.minus;
    for (int& k : off) k += out.T;
    out.minus.set(std::move(off), out.T + L + out.R);
  }
  // ---- text fusion ----
  auto run = uniform_lora_run(st, L * NTAP_);
  LoraRun::Use use(run.get());
  DBuf xs((size_t)L * NTAP_ * TD_ * 4);
  HIP_CHECK(hipMemcpyAsync(xs.get(), taps, xs.size(), hipMemcpyDeviceToDevice, st_main()));
  for (int b = 0; b < n_layerwise_; b++) text_block(tblocks[b], xs, L * NTAP_, NTAP_);
  DBuf xt((size_t)L * TD_ * 4);
  const DBuf proj = projection(st);
  kern::layer_mix(xs.as<float>(), L, NTAP_, TD_, proj.as<float>(), xt.as<float>(), st_main());
  xs.reset();
  auto run2 = uniform_lora_run(st, L);
  LoraRun::Use use2(run2.get());
  for (size_t b = n_layerwise_; b < tblocks.size(); b++) text_block(tblocks[b], xt, L, 0);
  // txtmlp: RMSNorm (1 + w) -> Linear -> GELU(tanh) -> Linear
  DBuf xn((size_t)L * TD_ * 2), hh((size_t)L * D_ * 2);
  {
    kern::QuantArgs qa;
    qa.x = xt.get(); qa.ldx = TD_; qa.M = L; qa.K = TD_; qa.pro = kern::Pro::RMSNormW; qa.vec = txt_norm.as<float>();
    qa.eps = 1e-5f; qa.group = 0; qa.q = nullptr; qa.xo = xn.as<bf16_t>(); qa.ldxo = TD_;
    kern::quant_rows(qa, st_main());
  }
  kern::GemmOut o;
  o.out = hh.get(); o.ldo = D_; o.mode = kern::OutMode::StoreBF16; o.act = kern::Act::GeluTanh;
  small_rows(txt1, xn.as<bf16_t>(), TD_, L, o);
  out.txt = DBuf((size_t)L * D_ * 4, false);
  o.out = out.txt.get(); o.mode = kern::OutMode::StoreF32; o.act = kern::Act::None;
  small_rows(txt2, hh.as<bf16_t>(), D_, L, o);
  sync();
  if (const char* dd = getenv("KORAT_DUMP_DIR")) {
    auto hx = download<float>(out.txt.get(), (size_t)L * D_);
    FILE* fp = fopen(strf("%s/krea_txt.f32", dd).c_str(), "wb");
    fwrite(hx.data(), 4, hx.size(), fp);
    fclose(fp);
  }
}

bool KreaDiT::is_control_lora(const SafeTensors& st) {
  const TInfo* t = nullptr;
  for (const char* p : {"", "diffusion_model.", "model.diffusion_model.", "transformer."})
    if (!t) t = st.find(std::string(p) + "first.weight");
  return t && t->shape.size() == 2 && t->shape[1] == 2 * CIN;
}

void KreaDiT::widen(const SafeTensors& st, const float* ctl, int T, Wide& out) const {
  std::string p = "?";
  for (const char* q : {"", "diffusion_model.", "model.diffusion_model.", "transformer."})
    if (st.has(std::string(q) + "first.weight")) p = q;
  if (p == "?" || !is_control_lora(st) || st.info(p + "first.weight").shape[0] != D_) FAIL("%s is no control LoRA for this Krea 2", st.path().c_str());
  const std::vector<float> w = st.to_f32(p + "first.weight");
  std::vector<uint16_t> half[2];
  for (int n = 0; n < D_; n++)
    for (int k = 0; k < 2 * CIN; k++) half[k / CIN].push_back(f2bf(w[(size_t)n * 2 * CIN + k]));
  out.first = small_linear(half[0], D_, CIN);
  if (st.has(p + "first.bias")) out.first.bias = upload(st.to_f32(p + "first.bias"), false);
  else if (first.bias) out.first.bias = upload(download<float>(first.bias.get(), D_), false);
  const Linear c = small_linear(half[1], D_, CIN);
  DBuf b((size_t)T * CIN * 2);
  kern::f32_to_bf16(ctl, b.as<bf16_t>(), (int64_t)T * CIN, st_main());
  out.rows = DBuf((size_t)T * D_ * 2, false);
  kern::GemmOut o;
  o.out = out.rows.get(); o.ldo = D_; o.mode = kern::OutMode::StoreBF16;
  linear_any(c, b.as<bf16_t>(), CIN, T, o);
  sync();
}

// ---------------- transformer blocks ----------------
// room for the keys of P rows in every block, as tiles of the attention ring where the steps' attention (`rows` queries on them and themselves) runs on it
void KreaDiT::room(KreaKV& o, int P, int rows) const {
  o.P = P;
  o.vpad = (P + 63) / 64 * 64;
  o.k8 = attn8_;
  kern::AttnArgs at;
  at.v_trans = true; at.qk8 = attn8_; at.lenA = P; at.lenB = at.Mq = rows;
  at.heads = H_; at.heads_per_kv = H_ / HKV_; at.d = HD; at.kv_heads = HKV_;
  o.tiled = rt::attention_ring_produced(at) >= 0;
  if (o.tiled) o.t.resize(L_);
  for (int l = 0; l < L_ && !o.tiled; l++) {
    o.k.emplace_back((size_t)P * HKV_ * HD * (attn8_ ? 1 : 2), false);
    if (attn8_) o.sk.emplace_back((size_t)P * HKV_ * 4, false);
    o.v.emplace_back((size_t)HKV_ * HD * o.vpad * 2, false);
    o.v.back().zero();
  }
}

// Each part is a chunk of a stacked pass laid out alone (segs / items / RoPE rows relative to its x). Every block runs
// on all parts before the next (its weights acquired once).
void KreaDiT::run_blocks(const std::vector<Part>& parts, int l0, int l1, KreaKV* fill) {
  if (l1 < 0) l1 = L_;
  if (fill && (parts.size() != 1 || parts[0].items->size() != 1)) FAIL("references are kept in one part");
  QAct qa;
  const int D = D_, H = H_, HK = HKV_, Dkv = HKV_ * HD, F = F_;
  const int NQ = 2 * D + 2 * Dkv;  // [q | k | v | gate]
  int64_t hld = 0;
  for (const Block& b : blocks) hld = std::max(hld, act_ld(b.down, WT::BF16));
  int Mx = 0;
  bool multi = false;
  for (auto& p : parts) {
    Mx = std::max(Mx, p.M);
    multi |= p.items->size() > 1;
  }
  const int mpad = (Mx + 63) / 64 * 64;  // V^T row stride of every part
  // the fused QKV epilogue rounds the q / k norm and RoPE slightly differently from k_qkv (fast-math, another
  // reduction order); KORAT_QKV_FUSE=0 keeps the separate kernels. With it the qkvg buffer only receives the gate.
  static const bool fuse_qkv = [] { const char* e = getenv("KORAT_QKV_FUSE"); return !(e && !strcmp(e, "0")); }();
  DBuf qkvg((size_t)Mx * NQ * 2), q((size_t)Mx * D * 2), vr, o(act_in_bytes(Mx, D)), h(act_in_bytes(Mx, hld));
  if (!fuse_qkv) vr = DBuf((size_t)Mx * Dkv * 2);
  DBuf kt((size_t)Mx * Dkv * (attn8_ ? 1 : 2)), vt((size_t)Dkv * mpad * 2), sq, skt;
  vt.zero();
  if (attn8_) { sq = DBuf((size_t)Mx * H * 4); skt = DBuf((size_t)Mx * HK * 4); }
  DBuf lscratch;
  auto seg_lora = [&](const Linear& lin, const Seg& sg) {
    const LoraRun* run = lora_run();
    if (!lin.lora_active()) return false;
    if (!run || run->nseg <= 1 || lin.loras[0].slot.empty()) return true;
    return run->row_uses(lin.loras[0], sg.r0);
  };
  if (multi) o.zero();
  for (int l = l0; l < l1; l++) {
    acquire(l);
    const Block& B = blocks[l];
    for (const Part& P : parts) {
      std::optional<LoraRun::Use> use;
      if (P.set_run) use.emplace(P.run);
      const int M = P.M;
      float* xp = P.x;
      const std::vector<Seg>& segs = *P.segs;
      const std::vector<AttItem>& items = *P.items;
      LiteRun lrun;
      for (auto& it : items)
        if (it.lites) lrun.rows.push_back({it.r0, it.T, it.lites, it.sigma});
      LiteRun::Use luse(&lrun);
      const float* cs = P.cs;
      std::vector<int> starts;
      for (auto& it : items) starts.push_back(it.r0);
      auto lora = [&](const Linear& lin) { return lora_extra(lin, qa.xbp, qa.ldb, M, lscratch); };
      const bool lq = B.qkvg.lora_active(), lo = B.out.lora_active(), lg = B.gate_up.lora_active(), ld = B.down.lora_active();
      const kern::Layout fo = act_in_layout(B.out, act_[l], WT::BF16, lo);  // the attention output, read by B.out as it lies
      // --- attention ---
      g_prof.begin("norm_quant");
      {
        QuantBatch qb;
        for (auto& s : segs)
          quant_act_seg(qa, xp, D, M, D, s.r0, s.n, kern::Pro::RMSNormAB, s.m->a1.as<float>() + (size_t)l * D,
                        s.m->b1.as<float>() + (size_t)l * D, 1e-5f, B.qkvg, act_[l], lq);
      }
      g_prof.end();
      kern::GemmOut go;
      // this pass's K / V^T laid out plainly: of references that are kept, where they stay
      const bool own = fill && !fill->tiled;
      bf16_t* const kd = own ? fill->k[l].as<bf16_t>() : kt.as<bf16_t>();
      bf16_t* const vd = own ? fill->v[l].as<bf16_t>() : vt.as<bf16_t>();
      float* const skd = !attn8_ ? nullptr : own ? fill->sk[l].as<float>() : skt.as<float>();
      // attention of one request (K / V^T plainly in kd / vd; with the ring's tiled copy only Q, the gate and O are read): of all its queries, or
      // (part) of the target's (1), whose scores get a bias, and of the others (2). Keys: its rows, behind those that are kept for it
      auto self_args = [&](const AttItem& it, int part = 0) {
        kern::AttnArgs at;
        const int q0 = it.r0 + (part == 2 ? it.T : 0), nq = part == 0 ? it.n : part == 1 ? it.T : it.n - it.T;
        at.q = q.as<bf16_t>() + (size_t)q0 * D; at.q_ts = D; at.q_hs = HD;
        at.v_trans = true;
        at.ka = kd + (size_t)it.r0 * Dkv; at.va = vd + it.r0; at.a_ts = Dkv; at.a_hs = HD; at.lenA = it.n;
        at.a_vhs = (int64_t)HD * mpad; at.a_vds = mpad;
        at.kb = at.ka; at.vb = at.va; at.b_ts = Dkv; at.b_hs = HD; at.lenB = 0; at.b_vhs = at.a_vhs; at.b_vds = at.a_vds;
        if (attn8_) {
          at.qk8 = true; at.q8 = q.as<int8_t>() + (size_t)q0 * D; at.sq = sq.as<float>() + (size_t)q0 * H;
          at.kv_heads = HK;
          at.ka8 = (const int8_t*)kd + (size_t)it.r0 * Dkv; at.ska = skd + (size_t)it.r0 * HK;
          at.kb8 = at.ka8; at.skb = at.ska;
        }
        if (it.kv) {
          at.lenA = it.kv->P; at.lenB = it.n;
          if (!it.kv->tiled) {
            at.ka = it.kv->k[l].as<bf16_t>(); at.va = it.kv->v[l].as<bf16_t>();
            at.a_vhs = (int64_t)HD * it.kv->vpad; at.a_vds = it.kv->vpad;
            if (attn8_) { at.ka8 = it.kv->k[l].as<int8_t>(); at.ska = it.kv->sk[l].as<float>(); }
          }
        }
        if (part == 1 && it.own->bias) at.kbias = it.own->bias.as<float>(), at.kb_lo = it.own->bias_lo;
        attn_out(at, o, D, HD, q0, fo);
        at.Mq = nq; at.heads = H; at.heads_per_kv = H / HK; at.d = HD; at.scale = 1.f / sqrtf((float)HD);
        // o * sigmoid(gate) as the attention output is stored (the values a separate pass over o computed)
        at.gate = qkvg.as<bf16_t>() + (size_t)q0 * NQ + D + 2 * Dkv; at.g_ts = NQ; at.g_hs = HD;
        return at;
      };
      // (the ring's tiled K / V^T written by the QKV epilogue)
      RingTiles rt_tiles;
      rt_tiles.cur_b = items.front().kv != nullptr;  // (also where nothing is planned) the pass's own rows: segment B, behind those kept
      std::vector<RowRun> calls;
      for (auto& it : items) calls.push_back({it.r0, it.n, false});
      if (fuse_qkv) {  // GEMM + q / k RMSNorm + RoPE + V^T (+ the gate columns as they are) in one kernel
        kern::QKVEpi qe;
        qe.H = H; qe.Hk = HK; qe.qw = B.qn.as<float>(); qe.kw = B.kn.as<float>(); qe.eps = 1e-5f; qe.cs = cs;
        qe.rope_il = 1;
        if (attn8_) { qe.q8 = q.as<int8_t>(); qe.sq = sq.as<float>(); qe.k8 = (int8_t*)kd; qe.sk = skd; }
        else { qe.q = q.as<bf16_t>(); qe.k = kd; }
        qe.ldq = D; qe.ldk = Dkv;
        qe.vt = vd; qe.vt_hs = (int64_t)HD * mpad; qe.vt_ds = mpad;
        qe.rest = qkvg.as<bf16_t>() + D + 2 * Dkv; qe.ld_rest = NQ;
        g_prof.begin("gemm_qkvg");
        const GemmExtra ex = lora(B.qkvg);
        const std::vector<RowRun> runs = lora_runs(B.qkvg, starts, M);
        bool fuses = true;
        for (auto& rr : runs) fuses = fuses && qkv_gemm_fuses(B.qkvg, qa, rr.n, rr.lora ? ex : GemmExtra{});
        if (fill ? fill->tiled : !items.front().kv || items.front().kv->tiled)
          rt_tiles.plan(self_args(items.front()), calls, fuses, items.front().kv != nullptr, fill ? &fill->t[l] : nullptr);
        rt_tiles.route(qe, calls);
        for (auto& rr : runs) linear_qkv_rows(B.qkvg, qa, rr.r0, rr.n, qe, rr.lora ? ex : GemmExtra{});
        g_prof.end();
      } else {
        g_prof.begin("gemm_qkvg");
        {
          const GemmExtra ex = lora(B.qkvg);
          for (auto& rr : lora_runs(B.qkvg, starts, M)) {
            go.out = qkvg.as<bf16_t>() + (size_t)rr.r0 * NQ; go.ldo = NQ; go.mode = kern::OutMode::StoreBF16;
            linear_rows(B.qkvg, qa, rr.r0, rr.n, go, rr.lora ? ex : GemmExtra{}, !rr.lora);
          }
        }
        g_prof.end();
        g_prof.begin("qk_norm_rope");
        kern::QKVArgs qk;
        qk.qkv = qkvg.as<bf16_t>(); qk.ld = NQ; qk.M = M; qk.Hq = H; qk.Hk = HK; qk.D = HD;
        qk.qw = B.qn.as<float>(); qk.kw = B.kn.as<float>(); qk.eps = 1e-5f; qk.cs = cs; qk.rope_half = 0;
        qk.ldq = D; qk.ldk = Dkv; qk.v = vr.as<bf16_t>(); qk.ldv = Dkv;
        if (attn8_) { qk.q8 = q.as<int8_t>(); qk.sq = sq.as<float>(); qk.k8 = (int8_t*)kd; qk.sk = skd; }
        else { qk.q = q.as<bf16_t>(); qk.k = kd; }
        kern::qkv_norm_rope(qk, st_main());
        kern::transpose_bf16(vr.as<bf16_t>(), M, Dkv, Dkv, vd, mpad, st_main());
        g_prof.end();
      }
      g_prof.begin("attention");
      if (fill && fill->tiled && rt_tiles.ring < 0) fill->t[l].fill(self_args(items[0]), false);
      if (fill && l == L_ - 1) {
        g_prof.end();
        continue;
      }
      for (size_t i = 0; i < items.size(); i++) {
        const KVTiles* kept = items[i].kv && items[i].kv->tiled ? &items[i].kv->t[l] : nullptr;
        const AttItem& it = items[i];
        if (!it.own) {
          rt_tiles.attend(self_args(it), i, kept);
          continue;
        }
        const int whole = rt_tiles.ring;
        auto attend = [&](int part) {  // (each by a plan for its own rows)
          const kern::AttnArgs at = self_args(it, part);
          if (whole >= 0) rt_tiles.ring = std::max(0, rt::attention_ring_produced(at));
          rt_tiles.attend(at, i, kept);
          rt_tiles.ring = whole;
        };
        attend(2);
        if (it.own->minus) {
          if (whole >= 0) it.own->minus.turn(rt_tiles.of(i), HK, attn8_);
          else it.own->minus.turn(vd, Dkv, mpad, it.r0);
        }
        attend(1);
      }
      g_prof.end();
      g_prof.begin("norm_quant");
      quant_act(qa, o.get(), D, M, D, kern::Pro::BF16, nullptr, 0.f, B.out, act_[l], lo, fo);
      g_prof.end();
      g_prof.begin("gemm_out");
      {
        const GemmExtra ex = lora(B.out);
        std::vector<RowSet> rows;
        for (auto& s : segs) {
          const bool ul = seg_lora(B.out, s);
          rows.push_back({&B.out, &qa, s.r0, s.n, s.m->g1.as<float>() + (size_t)l * D, nullptr, nullptr, ul ? &ex : nullptr, !ul});
        }
        go.out = xp; go.ldo = D; go.mode = kern::OutMode::ResidGateF32;
        linear_sets(std::move(rows), go);
      }
      g_prof.end();
      // --- FFN ---
      g_prof.begin("norm_quant");
      {
        QuantBatch qb;
        for (auto& s : segs)
          quant_act_seg(qa, xp, D, M, D, s.r0, s.n, kern::Pro::RMSNormAB, s.m->a2.as<float>() + (size_t)l * D,
                        s.m->b2.as<float>() + (size_t)l * D, 1e-5f, B.gate_up, act_[l], lg);
      }
      g_prof.end();
      g_prof.begin("gemm_gate_up");
      const bool h16 = act_for(B.down.wt, act_[l]) == WT::F16;
      const kern::Layout fh = act_in_layout(B.down, act_[l], h16 ? WT::F16 : WT::BF16, ld, &B.gate_up);
      const int64_t hl = fh == kern::Layout::Rows ? hld : F;
      {
        const GemmExtra ex = lora(B.gate_up);
        for (auto& rr : lora_runs(B.gate_up, starts, M))
          linear_glu_rows(B.gate_up, qa, rr.r0, rr.n, h.get(), hl, h16, kern::Glu::Silu, rr.lora ? ex : GemmExtra{}, fh);
      }
      g_prof.end();
      g_prof.begin("norm_quant");
      quant_act(qa, h.get(), hl, M, F, h16 ? kern::Pro::F16 : kern::Pro::BF16, nullptr, 0.f, B.down, act_[l], ld, fh);
      g_prof.end();
      g_prof.begin("gemm_down");
      {
        const GemmExtra ex = lora(B.down);
        std::vector<RowSet> rows;
        for (auto& s : segs) {
          const bool ul = seg_lora(B.down, s);
          rows.push_back({&B.down, &qa, s.r0, s.n, s.m->g2.as<float>() + (size_t)l * D, nullptr, nullptr, ul ? &ex : nullptr, !ul});
        }
        go.out = xp; go.ldo = D; go.mode = kern::OutMode::ResidGateF32;
        linear_sets(std::move(rows), go);
      }
      g_prof.end();
    }
    release(l);
    static const char* dd = getenv("KORAT_DUMP_LAYERS") && !strcmp(getenv("KORAT_DUMP_LAYERS"), "0") ? nullptr : getenv("KORAT_DUMP_DIR");
    if (dd && parts.size() == 1) {
      auto hx = download<float>(parts[0].x, (size_t)parts[0].M * D);
      FILE* fp = fopen(strf("%s/krea_x_l%d.f32", dd, l).c_str(), "wb");
      fwrite(hx.data(), 4, hx.size(), fp);
      fclose(fp);
    }
  }
}

void KreaDiT::forward_batch(const std::vector<Item>& items) {
  if (!loaded_) FAIL("DiT not loaded");
  if (items.size() > 1 && std::any_of(items.begin(), items.end(), [](const Item& i) { return i.c->alone(); })) {
    std::vector<Item> rest;
    for (auto& i : items) i.c->alone() ? forward_batch({i}) : rest.push_back(i);
    return forward_batch(rest);
  }
  const int nI = (int)items.size();
  if (nI == 0) return;
  if (mods_.size() > 32) mods_.clear();
  const int D = D_;
  std::vector<std::vector<float>> st(nI);
  std::vector<const Mod*> mods(nI, nullptr), clean(nI, nullptr);  // (of the references' rows, where they are at time 0)
  std::vector<int> nreal(nI);
  for (int i = 0; i < nI; i++) {
    const Item& it = items[i];
    const KreaCond& c = *it.c;
    if (it.h * it.w != c.T) FAIL("conditioning prepared for %d image tokens, got %d", c.T, it.h * it.w);
    st[i] = lora_.strengths_of(it.strengths);
    mods[i] = &mod_for(it.sigma, st[i]);
    if (c.R) clean[i] = c.clean ? &mod_for(0.f, st[i]) : mods[i];
    nreal[i] = item_rows(c);
  }
  // rows of the items idx stacked in this order: each but the last padded to a 16-row boundary
  auto rows_of = [&](const std::vector<int>& idx, std::vector<int>& r0, std::vector<int>& nalloc) {
    const int n = (int)idx.size();
    r0.resize(n);
    nalloc.resize(n);
    int M = 0;
    for (int k = 0; k < n; k++) {
      nalloc[k] = k + 1 < n ? (nreal[idx[k]] + 15) / 16 * 16 : nreal[idx[k]];
      r0[k] = M;
      M += nalloc[k];
    }
    return M;
  };
  // one chunk laid out alone: rows, modulation segments, attention items, RoPE rows, LoRA strengths
  struct Lay {
    int M = 0;
    std::vector<int> r0, nalloc;
    std::vector<Seg> segs;
    std::vector<AttItem> att;
    DBuf dcs;
    const float* cs = nullptr;
    LoraRun run;
  };
  auto layout = [&](const std::vector<int>& idx, Lay& o) {
    const int n = (int)idx.size();
    o.M = rows_of(idx, o.r0, o.nalloc);
    if (n > 1) {
      o.dcs = DBuf((size_t)o.M * HD * 4);
      o.dcs.zero();
      o.cs = o.dcs.as<float>();
    } else {
      o.cs = items[idx[0]].c->cs.as<float>();
    }
    for (int k = 0; k < n; k++) {
      const int i = idx[k];
      const KreaCond& c = *items[i].c;
      // consecutive items at one timestep with the same LoRA strengths share a segment (one launch of each op)
      const int body = clean[i] && clean[i] != mods[i] ? c.T + c.L : o.nalloc[k];
      if (k > 0 && o.segs.back().m == mods[i] && st[i] == st[idx[k - 1]]) o.segs.back().n += body;
      else o.segs.push_back({o.r0[k], body, mods[i], k});
      if (body < o.nalloc[k]) o.segs.push_back({o.r0[k] + body, o.nalloc[k] - body, clean[i], k});
      if (n > 1)
        HIP_CHECK(hipMemcpyAsync(o.dcs.as<float>() + (size_t)o.r0[k] * HD, c.cs.get(), (size_t)nreal[i] * HD * 4,
                                 hipMemcpyDeviceToDevice, st_main()));
      o.att.push_back({o.r0[k], nreal[i], o.nalloc[k], c.kv.get(), c.bias || c.minus ? &c : nullptr, c.T, c.R, items[i].lites, items[i].sigma});
      if (lora_.dynamic()) o.run.add(o.r0[k], o.nalloc[k], st[i]);
    }
    o.run.upload_all();
  };
  // blocks run chunk by chunk (sched::dit_pass_rows): the items idx sit at rows r0s of xb
  const int cap = sched::dit_pass_rows();
  auto make_parts = [&](float* xb, const std::vector<int>& idx, const std::vector<int>& r0s, const std::vector<int>& nal,
                        std::vector<Lay>& lays, std::vector<Part>& parts) {
    const auto ch = pass_chunks(nal, cap);
    lays.clear();
    lays.resize(ch.size());
    parts.clear();
    for (size_t c = 0; c < ch.size(); c++) {
      layout(std::vector<int>(idx.begin() + ch[c].first, idx.begin() + ch[c].second), lays[c]);
      parts.push_back({xb + (size_t)r0s[ch[c].first] * D, lays[c].M, &lays[c].segs, lays[c].cs, &lays[c].att,
                       lora_.dynamic() ? &lays[c].run : nullptr, true});
    }
  };
  std::vector<int> all(nI), r0, nal;
  for (int i = 0; i < nI; i++) all[i] = i;
  const int M = rows_of(all, r0, nal);
  DBuf x((size_t)M * D * 4);
  if (nI > 1) x.zero();
  for (int i = 0; i < nI; i++) {
    const Item& it = items[i];
    const KreaCond& c = *it.c;
    float* xr = x.as<float>() + (size_t)r0[i] * D;
    {
      auto er = uniform_lora_run(st[i], c.T);
      LoraRun::Use use(er.get());
      DBuf lb((size_t)c.T * CIN * 2);
      kern::f32_to_bf16(it.x, lb.as<bf16_t>(), (int64_t)c.T * CIN, st_main());
      kern::GemmOut o;
      o.out = xr; o.ldo = D; o.mode = kern::OutMode::StoreF32;
      small_rows(it.wide ? it.wide->first : first, lb.as<bf16_t>(), CIN, c.T, o);
      if (it.wide) kern::add_bf16_rows(xr, it.wide->rows.as<bf16_t>(), (int64_t)c.T * D, st_main());
    }
    HIP_CHECK(hipMemcpyAsync(xr + (size_t)c.T * D, c.txt.get(), (size_t)c.L * D * 4, hipMemcpyDeviceToDevice, st_main()));
    if (c.R) HIP_CHECK(hipMemcpyAsync(xr + (size_t)(c.T + c.L) * D, c.ref.get(), (size_t)c.R * D * 4, hipMemcpyDeviceToDevice, st_main()));
  }
  std::vector<Lay> full_lays;
  std::vector<Part> full_parts;
  auto runner = [&](int l0, int l1, const std::vector<int>* sub) {
    if (!sub) {
      if (full_parts.empty()) make_parts(x.as<float>(), all, r0, nal, full_lays, full_parts);
      run_blocks(full_parts, l0, l1);
      return;
    }
    std::vector<int> pr0, pnal;
    const int pM = rows_of(*sub, pr0, pnal);
    DBuf xs((size_t)pM * D * 4);
    if (sub->size() > 1) xs.zero();
    for (size_t k = 0; k < sub->size(); k++)
      HIP_CHECK(hipMemcpyAsync(xs.as<float>() + (size_t)pr0[k] * D, x.as<float>() + (size_t)r0[(*sub)[k]] * D,
                               (size_t)nreal[(*sub)[k]] * D * 4, hipMemcpyDeviceToDevice, st_main()));
    {
      std::vector<Lay> lays;
      std::vector<Part> parts;
      make_parts(xs.as<float>(), *sub, pr0, pnal, lays, parts);
      run_blocks(parts, l0, l1);
    }
    for (size_t k = 0; k < sub->size(); k++)
      HIP_CHECK(hipMemcpyAsync(x.as<float>() + (size_t)r0[(*sub)[k]] * D, xs.as<float>() + (size_t)pr0[k] * D,
                               (size_t)nreal[(*sub)[k]] * D * 4, hipMemcpyDeviceToDevice, st_main()));
  };
  std::vector<CacheRows> cr(nI);
  for (int i = 0; i < nI; i++)
    cr[i] = {items[i].cache, items[i].cache_pass, r0[i], nreal[i], 0, items[i].c->T};
  run_cached(x, D, L_, cr, runner);
  g_prof.report("step");
  for (int i = 0; i < nI; i++) {
    const int T = items[i].c->T;
    DBuf xn((size_t)T * D * 2);
    kern::QuantArgs qa;
    qa.x = x.as<float>() + (size_t)r0[i] * D; qa.ldx = D; qa.M = T; qa.K = D; qa.pro = kern::Pro::RMSNormAB;
    qa.vec = mods[i]->af.as<float>(); qa.vec2 = mods[i]->bf.as<float>(); qa.eps = 1e-5f; qa.group = 0; qa.q = nullptr;
    qa.xo = xn.as<bf16_t>(); qa.ldxo = D;
    kern::quant_rows(qa, st_main());
    kern::GemmOut o;
    o.out = items[i].v_out; o.ldo = CIN; o.mode = kern::OutMode::StoreF32;
    auto frun = uniform_lora_run(st[i], T);
    LoraRun::Use use(frun.get());
    small_rows(last_lin, xn.as<bf16_t>(), D, T, o);
  }
}

}  // namespace korat
