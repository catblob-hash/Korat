#include "models/krea_dit.h"
#include "runtime/ops.h"
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <map>
#include <memory>
#include <regex>
#include <nlohmann/json.hpp>

namespace korat {

static std::string find_prefix(const SafeTensors& st) {
  for (const char* p : {"model.diffusion_model.", "diffusion_model.", ""})
    if (st.has(std::string(p) + "txtfusion.projector.weight")) return p;
  FAIL("%s does not look like a Krea 2 transformer", st.path().c_str());
}

bool KreaDiT::is_krea(const SafeTensors& st) {
  for (const char* p : {"model.diffusion_model.", "diffusion_model.", ""})
    if (st.has(std::string(p) + "txtfusion.projector.weight")) return true;
  return false;
}

static int out_rows(const SafeTensors& st, const std::string& p) {
  const TInfo* t = st.find(p + ".weight");
  if (!t) t = &st.info(p + "._weight_qdata");
  return (int)t->shape[0];
}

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
void KreaDiT::load(const std::string& path, const WConv& conv, size_t reserve) {
  if (loaded_ && path == path_ && conv == conv_) return;
  unload();
  GgTuneScope gg_scope;  // the GGUF linears of this model share one throughput-path threshold
  reserve_ = reserve;
  Timer t;
  auto stp = std::make_shared<SafeTensors>(path);  // shared with the block stack (re-reads)
  SafeTensors& st = *stp;
  const std::string P = find_prefix(st);
  const WConv keep{WT::BF16};
  first = load_linear(st, P + "first", keep);
  t1 = load_linear(st, P + "tmlp.0", keep);
  t2 = load_linear(st, P + "tmlp.2", keep);
  tproj = load_linear(st, P + "tproj.1", keep);
  txt1 = load_linear(st, P + "txtmlp.1", keep);
  txt2 = load_linear(st, P + "txtmlp.3", keep);
  last_lin = load_linear(st, P + "last.linear", keep);
  txt_norm = load_vec_f32(st, P + "txtmlp.0.scale", 0, 1.f);
  D_ = first.N;
  TDIM_ = t1.K;
  TD_ = txt1.K;
  if (first.K != CIN || last_lin.N != CIN || tproj.N != 6 * D_ || D_ % HD) FAIL("%s: unexpected Krea 2 dimensions", path.c_str());
  H_ = D_ / HD;
  proj_w0_ = st.to_f32(P + "txtfusion.projector.weight");
  NTAP_ = (int)proj_w0_.size();
  proj_w_ = proj_w0_;
  proj_w = upload(proj_w_, false);
  lastn_ = st.to_f32(P + "last.norm.scale");
  for (auto& v : lastn_) v += 1.f;
  lastmod_ = st.to_f32(P + "last.modulation.lin");
  if ((int)lastmod_.size() != 2 * D_) FAIL("%s: unexpected final modulation", path.c_str());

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
    B.n1 = load_vec_f32(st, b + "prenorm.scale", 0, 1.f);
    B.n2 = load_vec_f32(st, b + "postnorm.scale", 0, 1.f);
    B.qn = load_vec_f32(st, b + "attn.qknorm.qnorm.scale", 0, 1.f);
    B.kn = load_vec_f32(st, b + "attn.qknorm.knorm.scale", 0, 1.f);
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

  RowPlace glu, pad;
  glu.kind = RowPlace::Swiglu;
  pad.pad = true;  // mlp.down K = 16384: power-of-two rows
  auto specs_of = [&](int i) -> std::vector<LinearSpec> {
    const std::string b = P + strf("blocks.%d.", i);
    return {{{b + "attn.wq", b + "attn.wk", b + "attn.wv", b + "attn.gate"}, false, {}},
            {{b + "attn.wo"}, false, {}},
            {{b + "mlp.gate", b + "mlp.up"}, false, glu},
            {{b + "mlp.down"}, false, pad}};
  };
  // ---- how many blocks fit next to `reserve` ----
  const std::vector<size_t> per = block_bytes(st, P + "blocks.", L_, conv);  // device bytes of each block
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
    stack_.begin(std::make_shared<LinearBlockSource>(stp, conv, std::move(specs), std::move(lins)),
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
      B.qn = load_vec_f32(st, b + "attn.qknorm.qnorm.scale", 0, 1.f);
      B.kn = load_vec_f32(st, b + "attn.qknorm.knorm.scale", 0, 1.f);
      auto a = st.to_f32(b + "prenorm.scale"), c = st.to_f32(b + "postnorm.scale"), m = st.to_f32(b + "mod.lin");
      if ((int)m.size() != 6 * D_) FAIL("%s: unexpected block modulation size", path.c_str());
      for (auto& v : a) v += 1.f;
      for (auto& v : c) v += 1.f;
      n1h_.insert(n1h_.end(), a.begin(), a.end());
      n2h_.insert(n2h_.end(), c.begin(), c.end());
      modh_.insert(modh_.end(), m.begin(), m.end());
    }
  }
  batch.wait();
  sync();
  for (int i = 0; i < L_; i++)  // this model's GGUF throughput-path threshold, timed on its first resident block
    if (!stack_.streamed(i)) {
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
  return strf("W %s%s / A %s / attn %s, %d/%d blocks streamed", kern::dt_name(g.wt), g.group ? strf("+rot%d", g.group).c_str() : "",
              kern::dt_name(act_for(g.wt, act_)), attn8_ ? "int8" : "bf16", stack_.n_streamed(), L_);
}



void KreaDiT::acquire(int l) { stack_.acquire(l); }

void KreaDiT::release(int l) { stack_.release(l); }

void KreaDiT::unload() {
  stack_.clear();
  blocks.clear();
  tblocks.clear();
  first = Linear(); t1 = Linear(); t2 = Linear(); tproj = Linear(); txt1 = Linear(); txt2 = Linear(); last_lin = Linear();
  txt_norm.reset();
  proj_w.reset();
  proj_w_.clear(); proj_w0_.clear();
  n1h_.clear(); n2h_.clear(); modh_.clear(); lastn_.clear(); lastmod_.clear();
  mods_.clear();
  lora_specs_.clear();
  lora_merged_ = false;
  lora_dynamic_ = false;
  loaded_ = false;
  path_.clear();
  bytes_ = 0;
}

// ---------------- LoRA ----------------
namespace {
struct Target {
  int block;   // >= 0 main block, -1 - i text block i, -100 small layer, -200 text projector
  int which;   // blocks: 0 qkvg 1 out 2 gate_up 3 down ; small: index
  int row0, rows;
  bool glu = false;  // rows are in the stacked [gate; up] space of a SwiGLU pair
};

// LoRA module names -> official (mmdit.py) names
std::string normalize_module(std::string k) {
  for (const char* p : {"base_model.model.", "model.diffusion_model.", "diffusion_model.", "transformer.", "unet."})
    if (k.rfind(p, 0) == 0) k = k.substr(strlen(p));
  if (k.rfind("lora_unet_", 0) == 0) {  // kohya: lora_unet_blocks_3_attn_wq
    k = k.substr(10);
    k = std::regex_replace(k, std::regex(R"(^blocks_(\d+)_(attn|mlp)_)"), "blocks.$1.$2.");
    k = std::regex_replace(k, std::regex(R"(^txtfusion_(layerwise_blocks|refiner_blocks)_(\d+)_(attn|mlp)_)"), "txtfusion.$1.$2.$3.");
    k = std::regex_replace(k, std::regex(R"(^(tmlp|txtmlp|tproj)_(\d+)$)"), "$1.$2");
    k = std::regex_replace(k, std::regex(R"(^last_linear$)"), "last.linear");
    k = std::regex_replace(k, std::regex(R"(^txtfusion_projector$)"), "txtfusion.projector");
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

// map an official module name to its layer and rows; D / Dkv / F: model width, key-value width, FFN width;
// TD / TF: text-fusion width and FFN width; nlw: layerwise block count
bool map_target(const std::string& mod, int D, int Dkv, int F, int TD, int TF, int nlw, Target& t) {
  static const std::regex re(R"(^blocks\.(\d+)\.(attn|mlp)\.(wq|wk|wv|gate|wo|up|down)$)");
  static const std::regex rt(R"(^txtfusion\.(layerwise_blocks|refiner_blocks)\.(\d+)\.(attn|mlp)\.(wq|wk|wv|gate|wo|up|down)$)");
  std::smatch m;
  auto block_target = [&](int b, const std::string& kind, const std::string& w, int Dq, int Dk, int Ff) {
    if (kind == "attn") {
      if (w == "wq") t = {b, 0, 0, Dq};
      else if (w == "wk") t = {b, 0, Dq, Dk};
      else if (w == "wv") t = {b, 0, Dq + Dk, Dk};
      else if (w == "gate") t = {b, 0, Dq + 2 * Dk, Dq};
      else if (w == "wo") t = {b, 1, 0, Dq};
      else return false;
    } else {
      if (w == "gate") t = {b, 2, 0, Ff, true};
      else if (w == "up") t = {b, 2, Ff, Ff, true};
      else if (w == "down") t = {b, 3, 0, Dq};
      else return false;
    }
    return true;
  };
  if (std::regex_match(mod, m, re)) return block_target(std::stoi(m[1]), m[2], m[3], D, Dkv, F);
  if (std::regex_match(mod, m, rt)) {
    const int b = std::stoi(m[2]) + (m[1] == "refiner_blocks" ? nlw : 0);
    return block_target(-1 - b, m[3], m[4], TD, TD, TF);
  }
  static const char* small[] = {"first", "tmlp.0", "tmlp.2", "tproj.1", "txtmlp.1", "txtmlp.3", "last.linear"};
  for (int i = 0; i < 7; i++)
    if (mod == small[i]) { t = {-100, i, 0, -1}; return true; }
  if (mod == "txtfusion.projector") { t = {-200, 0, 0, 1}; return true; }
  return false;
}

std::vector<KreaDiT::LoraSpec> active_loras(const std::vector<KreaDiT::LoraSpec>& in) {
  std::vector<KreaDiT::LoraSpec> out;
  for (auto& l : in)
    if (l.strength != 0.f) out.push_back(l);
  return out;
}
}  // namespace

bool KreaDiT::lora_needs_reload(const std::vector<LoraSpec>& loras, bool dynamic) const {
  return lora_merged_ && (dynamic || active_loras(loras) != lora_specs_);
}

void KreaDiT::set_loras(const std::vector<LoraSpec>& in, bool dynamic) {
  if (!loaded_) FAIL("DiT not loaded");
  const std::vector<LoraSpec> loras = dynamic ? in : active_loras(in);
  if (loras == lora_specs_ && dynamic == lora_dynamic_) return;
  if (lora_merged_) {
    LOGI("Krea DiT: changing merged LoRAs, reloading %s", path_.c_str());
    const std::string p = path_;
    const WConv c = conv_;
    const size_t r = reserve_;
    unload();
    load(p, c, r);
  }
  Linear* smalls[7] = {&first, &t1, &t2, &tproj, &txt1, &txt2, &last_lin};
  auto layer_of = [&](const Target& t) -> Linear& {
    if (t.block >= 0) {
      Block& B = blocks[t.block];
      return t.which == 0 ? B.qkvg : t.which == 1 ? B.out : t.which == 2 ? B.gate_up : B.down;
    }
    if (t.block == -100) return *smalls[t.which];
    TBlock& B = tblocks[-1 - t.block];
    return t.which == 0 ? B.qkvg : t.which == 1 ? B.out : t.which == 2 ? B.gate_up : B.down;
  };
  for (auto& B : blocks) { B.qkvg.loras.clear(); B.out.loras.clear(); B.gate_up.loras.clear(); B.down.loras.clear(); }
  for (auto& B : tblocks) { B.qkvg.loras.clear(); B.out.loras.clear(); B.gate_up.loras.clear(); B.down.loras.clear(); }
  for (Linear* l : smalls) l->loras.clear();
  if (proj_w_ != proj_w0_) {
    proj_w_ = proj_w0_;
    proj_w = upload(proj_w_, false);
  }
  lora_specs_.clear();
  lora_dynamic_ = dynamic;
  mods_.clear();
  if (loras.empty()) return;
  Timer tm;
  const char* me = getenv("KORAT_LORA_MERGE");
  const bool merge_ok = !dynamic && !(me && !strcmp(me, "0"));
  struct Piece {
    const SafeTensors* st;
    std::string a, b;
    Target t;
    int r;
    float scale;
    int slot;
  };
  std::map<std::pair<int, int>, std::vector<Piece>> per;
  std::vector<std::unique_ptr<SafeTensors>> files;
  const int Dkv = HKV_ * HD;
  for (size_t si = 0; si < loras.size(); si++) {
    const LoraSpec& spec = loras[si];
    files.push_back(std::make_unique<SafeTensors>(spec.path));
    const SafeTensors& st = *files.back();
    struct Mod { std::string a, b, alpha; };
    std::map<std::string, Mod> mods;
    for (auto& kv : st.all()) {
      const std::string& k = kv.first;
      std::string base, kind;
      for (const char* suf : {".lora_A.weight", ".lora_B.weight", ".lora_down.weight", ".lora_up.weight", ".lora_A", ".lora_B",
                              ".alpha"}) {
        const size_t n = strlen(suf);
        if (k.size() > n && k.compare(k.size() - n, n, suf) == 0) { base = k.substr(0, k.size() - n); kind = suf; break; }
      }
      if (base.empty()) continue;
      Mod& m = mods[normalize_module(base)];
      if (kind == ".lora_A.weight" || kind == ".lora_down.weight" || kind == ".lora_A") m.a = k;
      else if (kind == ".lora_B.weight" || kind == ".lora_up.weight" || kind == ".lora_B") m.b = k;
      else m.alpha = k;
    }
    float meta_alpha = -1.f;
    {
      const auto& md = st.metadata();
      for (const char* key : {"alpha", "lora_alpha", "ss_network_alpha"})
        if (md.count(key)) { try { meta_alpha = std::stof(md.at(key)); } catch (...) {} }
    }
    int used = 0, skipped = 0;
    for (auto& kv : mods) {
      Target t;
      if (kv.second.a.empty() || kv.second.b.empty() || !map_target(kv.first, D_, Dkv, F_, TD_, TF_, n_layerwise_, t) ||
          (t.block >= 0 && t.block >= L_) || (t.block < 0 && t.block > -100 && -1 - t.block >= (int)tblocks.size())) {
        if (skipped < 8) LOGW("lora %s: module %s not applied", spec.path.c_str(), kv.first.c_str());
        skipped++;
        continue;
      }
      const TInfo& ia = st.info(kv.second.a);
      const TInfo& ib = st.info(kv.second.b);
      const int r = (int)ia.shape[0];
      float alpha = meta_alpha > 0.f ? meta_alpha : (float)r;
      if (!kv.second.alpha.empty()) alpha = st.to_f32(kv.second.alpha)[0];
      const float scale = (dynamic ? 1.f : spec.strength) * alpha / r;
      if (t.block == -200) {  // the 12 -> 1 text projector: merged on the host (strength fixed per load)
        if (dynamic) { LOGW("lora %s: text projector delta needs merge mode; skipped", spec.path.c_str()); skipped++; continue; }
        const std::vector<float> a = st.to_f32(kv.second.a), b = st.to_f32(kv.second.b);
        if ((int)a.size() != r * NTAP_ || (int)b.size() != r) { skipped++; continue; }
        for (int j = 0; j < NTAP_; j++) {
          float d = 0.f;
          for (int c = 0; c < r; c++) d += b[c] * a[(size_t)c * NTAP_ + j];
          proj_w_[j] += scale * d;
        }
        used++;
        continue;
      }
      Linear& lin = layer_of(t);
      if (t.rows < 0) t.rows = lin.N;
      if (ia.shape.size() != 2 || ib.shape.size() != 2 || (int)ia.shape[1] != lin.K || (int)ib.shape[0] != t.rows ||
          (int)ib.shape[1] != r) {
        LOGW("lora %s: shape mismatch for %s", spec.path.c_str(), kv.first.c_str());
        skipped++;
        continue;
      }
      per[{t.block, t.which}].push_back({&st, kv.second.a, kv.second.b, t, r, scale, (int)si});
      used++;
    }
    LOGI("LoRA %s (x%.2f): %d modules, %d skipped", spec.path.c_str(), spec.strength, used, skipped);
  }
  if (proj_w_ != proj_w0_) proj_w = upload(proj_w_, false);

  int n_merged = 0, n_branch = 0;
  auto unstage = [&] { stack_.edit_end(); };  // merged block images back to RAM
  bool touched_stream = false;
  for (auto& kv : per) {
    const int bl = kv.first.first, which = kv.first.second;
    Linear& lin = layer_of(kv.second[0].t);
    int R = 0;
    for (auto& p : kv.second) R += p.r;
    R = (R + 7) / 8 * 8;
    const int K = lin.K, N = lin.N;
    std::vector<float> A((size_t)R * K, 0.f), Bm((size_t)N * R, 0.f);
    int r0 = 0;
    for (auto& p : kv.second) {
      const std::vector<float> a = p.st->to_f32(p.a), b = p.st->to_f32(p.b);
      std::copy(a.begin(), a.end(), A.begin() + (size_t)r0 * K);
      for (int row = 0; row < p.t.rows; row++) {
        int dst = p.t.row0 + row;
        if (p.t.glu) dst = glu_row(lin, RowPlace::Swiglu, dst);  // stacked [gate F; up F]
        for (int c = 0; c < p.r; c++) Bm[(size_t)dst * R + r0 + c] = b[(size_t)row * p.r + c] * p.scale;
      }
      r0 += p.r;
    }
    const bool streamed = bl >= 0 && stack_.ws().streamed(bl);
    const bool merge = merge_ok && (lin.wt == WT::BF16 || lin.wt == WT::F16) && lin.group == 0;
    if (merge) {
      void* w = lin.w.get();
      if (streamed) {  // merged in a device copy of the block's image (written back by unstage)
        w = stack_.edit(bl, which);
        touched_stream = true;
      }
      if (!w) FAIL("lora merge: weights not resident");
      DBuf dA = upload(A), dB = upload(Bm);
      kern::lora_merge(w, lin.wt, lin.wld(), N, K, dB.as<float>(), dA.as<float>(), R, st_main());
      sync();
      n_merged += (int)kv.second.size();
    } else {
      std::vector<uint16_t> Ab(A.size()), Bb(Bm.size());
      for (size_t i = 0; i < A.size(); i++) Ab[i] = f2bf(A[i]);
      for (size_t i = 0; i < Bm.size(); i++) Bb[i] = f2bf(Bm[i]);
      LoraPart part;
      part.r = R;
      part.a = DBuf(Ab.size() * 2, false);
      h2d(part.a.get(), Ab.data(), Ab.size() * 2);
      part.b = DBuf(Bb.size() * 2, false);
      h2d(part.b.get(), Bb.data(), Bb.size() * 2);
      if (dynamic) {
        part.slot.assign(R, -1);
        int c0 = 0;
        for (auto& p : kv.second) {
          for (int c = 0; c < p.r; c++) part.slot[c0 + c] = p.slot;
          c0 += p.r;
        }
        part.dslot = upload(part.slot, false);
      }
      lin.loras.push_back(std::move(part));
      n_branch += (int)kv.second.size();
    }
  }
  unstage();
  (void)touched_stream;  // the next pass copies the merged images again (edit_end)
  lora_merged_ = n_merged > 0 || proj_w_ != proj_w0_;
  lora_specs_ = loras;
  LOGI("LoRA: %d modules merged into %s weights, %d as runtime branch%s, %.0f ms", n_merged, kern::dt_name(weight_type()),
       n_branch, dynamic ? " (per-request strengths)" : "", tm.ms());
}

std::vector<float> KreaDiT::strengths_of(const std::vector<float>* s) const {
  if (!lora_dynamic_) return {};
  if (s && s->size() == lora_specs_.size()) return *s;
  if (s && !s->empty()) FAIL("%zu LoRA strengths for %zu loaded LoRAs", s->size(), lora_specs_.size());
  std::vector<float> d;
  for (auto& l : lora_specs_) d.push_back(l.strength);
  return d;
}

static std::unique_ptr<LoraRun> uniform_run(const std::vector<float>& st, int rows) {
  if (st.empty() || rows <= 0) return nullptr;
  auto r = std::make_unique<LoraRun>();
  r->add(0, rows, st);
  r->upload_all();
  return r;
}

// small layers: bf16 activations; a LoRA branch runs as the GEMM's low-rank tail (before bias / activation)
static void small_fwd(const Linear& lin, const bf16_t* x, int64_t ldx, int M, const kern::GemmOut& o) {
  QAct qa;
  const bool lo = lin.lora_active();
  quant_act(qa, x, ldx, M, lin.K, kern::Pro::BF16, nullptr, 0.f, lin, WT::BF16, lo);
  if (!lo) {
    linear(lin, qa, o);
    return;
  }
  DBuf s;
  const GemmExtra ex = lora_extra(lin, qa.xbp, qa.ldb, M, s);
  linear_rows(lin, qa, 0, M, o, ex);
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
  Mod& m = mods_[key];
  modulation(sigma, m, st);
  return m;
}

void KreaDiT::modulation(float sigma, Mod& m, const std::vector<float>& st) {
  auto run = uniform_run(st, 1);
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
  small_fwd(t1, e.as<bf16_t>(), TDIM_, 1, o);
  auto hv = download<float>(h1.get(), D);
  std::vector<uint16_t> hb(D);
  for (int i = 0; i < D; i++) hb[i] = f2bf(gelu_tanh(hv[i]));
  DBuf hbd = upload(hb);
  o.out = tv.get();
  small_fwd(t2, hbd.as<bf16_t>(), D, 1, o);
  const std::vector<float> t = download<float>(tv.get(), D);  // t (tmlp output)
  for (int i = 0; i < D; i++) hb[i] = f2bf(gelu_tanh(t[i]));
  DBuf gd = upload(hb);
  DBuf tvec((size_t)6 * D * 4);
  o.out = tvec.get(); o.ldo = 6 * D;
  small_fwd(tproj, gd.as<bf16_t>(), D, 1, o);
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
  linear(B.qkvg, qa, go);
  linear_lora(B.qkvg, qa.xbp, qa.ldb, M, go);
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
  linear(B.out, qa, go);
  linear_lora(B.out, qa.xbp, qa.ldb, M, go);
  quant_act(qa, x.get(), TD, M, TD, kern::Pro::RMSNormW, B.n2.as<float>(), 1e-5f, B.gate_up, WT::BF16, B.gate_up.has_lora());
  DBuf ls;
  const GemmExtra ex = lora_extra(B.gate_up, qa.xbp, qa.ldb, M, ls);
  linear_glu(B.gate_up, qa, h.get(), TF, false, kern::Glu::Silu, ex);
  quant_act(qa, h.get(), TF, M, TF, kern::Pro::BF16, nullptr, 0.f, B.down, WT::BF16, B.down.has_lora());
  go.out = x.get(); go.ldo = TD; go.mode = kern::OutMode::AddF32;
  linear(B.down, qa, go);
  linear_lora(B.down, qa.xbp, qa.ldb, M, go);
}

void KreaDiT::prepare_cond(const float* taps, int L, int h, int w, KreaCond& out, const std::vector<float>* strengths) {
  if (!loaded_) FAIL("DiT not loaded");
  if (L < 1) FAIL("empty conditioning");
  out.L = L;
  out.T = h * w;
  // ---- RoPE: image (0, y, x), text (0, 0, 0); head dims 32 / 48 / 48, theta 1000, float64 angles ----
  {
    const int P = HD / 2;
    const int ax[3] = {HD - 12 * (HD / 16), 6 * (HD / 16), 6 * (HD / 16)};
    std::vector<double> om;
    std::vector<int> axis;
    for (int a = 0; a < 3; a++)
      for (int i = 0; i < ax[a] / 2; i++) {
        om.push_back(1.0 / pow(1000.0, (double)(2 * i) / ax[a]));
        axis.push_back(a);
      }
    std::vector<float> cs((size_t)(out.T + L) * P * 2);
    for (int r = 0; r < out.T + L; r++) {
      const double pos[3] = {0.0, r < out.T ? (double)(r / w) : 0.0, r < out.T ? (double)(r % w) : 0.0};
      for (int p = 0; p < P; p++) {
        const double a = pos[axis[p]] * om[p];
        cs[((size_t)r * P + p) * 2] = (float)cos(a);
        cs[((size_t)r * P + p) * 2 + 1] = (float)sin(a);
      }
    }
    out.cs = upload(cs, false);
  }
  // ---- text fusion ----
  auto run = uniform_run(strengths_of(strengths), L * NTAP_);
  LoraRun::Use use(run.get());
  DBuf xs((size_t)L * NTAP_ * TD_ * 4);
  HIP_CHECK(hipMemcpyAsync(xs.get(), taps, xs.size(), hipMemcpyDeviceToDevice, st_main()));
  for (int b = 0; b < n_layerwise_; b++) text_block(tblocks[b], xs, L * NTAP_, NTAP_);
  DBuf xt((size_t)L * TD_ * 4);
  kern::layer_mix(xs.as<float>(), L, NTAP_, TD_, proj_w.as<float>(), xt.as<float>(), st_main());
  xs.reset();
  auto run2 = uniform_run(strengths_of(strengths), L);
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
  small_fwd(txt1, xn.as<bf16_t>(), TD_, L, o);
  out.txt = DBuf((size_t)L * D_ * 4, false);
  o.out = out.txt.get(); o.mode = kern::OutMode::StoreF32; o.act = kern::Act::None;
  small_fwd(txt2, hh.as<bf16_t>(), D_, L, o);
  sync();
  if (const char* dd = getenv("KORAT_DUMP_DIR")) {
    auto hx = download<float>(out.txt.get(), (size_t)L * D_);
    FILE* fp = fopen(strf("%s/krea_txt.f32", dd).c_str(), "wb");
    fwrite(hx.data(), 4, hx.size(), fp);
    fclose(fp);
  }
}

// ---------------- transformer blocks ----------------
void KreaDiT::run_blocks(DBuf& x, int M, const std::vector<Seg>& segs, const float* cs, const std::vector<AttItem>& items,
                         int l0, int l1) {
  if (l1 < 0) l1 = L_;
  QAct qa;
  const int D = D_, H = H_, HK = HKV_, Dkv = HKV_ * HD, F = F_;
  const int NQ = 2 * D + 2 * Dkv;  // [q | k | v | gate]
  const int64_t hld = act_ld(blocks[0].down, WT::BF16);
  const int mpad = (M + 63) / 64 * 64;
  // the fused QKV epilogue rounds the q / k norm and RoPE slightly differently from k_qkv (fast-math, another
  // reduction order); KORAT_QKV_FUSE=0 keeps the separate kernels. With it the qkvg buffer only receives the gate.
  static const bool fuse_qkv = [] { const char* e = getenv("KORAT_QKV_FUSE"); return !(e && !strcmp(e, "0")); }();
  DBuf qkvg((size_t)M * NQ * 2), q((size_t)M * D * 2), vr, o((size_t)M * D * 2), h((size_t)M * hld * 2);
  if (!fuse_qkv) vr = DBuf((size_t)M * Dkv * 2);
  DBuf kt((size_t)M * Dkv * (attn8_ ? 1 : 2)), vt((size_t)Dkv * mpad * 2), sq, skt;
  vt.zero();
  if (attn8_) { sq = DBuf((size_t)M * H * 4); skt = DBuf((size_t)M * HK * 4); }
  DBuf lscratch;
  auto lora = [&](const Linear& lin) { return lora_extra(lin, qa.xbp, qa.ldb, M, lscratch); };
  std::vector<int> starts;
  for (auto& it : items) starts.push_back(it.r0);
  auto seg_lora = [&](const Linear& lin, const Seg& sg) {
    const LoraRun* run = lora_run();
    if (!lin.lora_active()) return false;
    if (!run || run->nseg <= 1 || lin.loras[0].slot.empty()) return true;
    return run->row_uses(lin.loras[0], sg.r0);
  };
  if (items.size() > 1) o.zero();
  for (int l = l0; l < l1; l++) {
    acquire(l);
    const Block& B = blocks[l];
    const bool lq = B.qkvg.lora_active(), lo = B.out.lora_active(), lg = B.gate_up.lora_active(), ld = B.down.lora_active();
    // --- attention ---
    g_prof.begin("norm_quant");
    for (auto& s : segs)
      quant_act_seg(qa, x.as<float>(), D, M, D, s.r0, s.n, kern::Pro::RMSNormAB, s.m->a1.as<float>() + (size_t)l * D,
                    s.m->b1.as<float>() + (size_t)l * D, 1e-5f, B.qkvg, act_, lq);
    g_prof.end();
    kern::GemmOut go;
    if (fuse_qkv) {  // GEMM + q / k RMSNorm + RoPE + V^T (+ the gate columns as they are) in one kernel
      kern::QKVEpi qe;
      qe.H = H; qe.Hk = HK; qe.qw = B.qn.as<float>(); qe.kw = B.kn.as<float>(); qe.eps = 1e-5f; qe.cs = cs;
      qe.rope_il = 1;
      if (attn8_) { qe.q8 = q.as<int8_t>(); qe.sq = sq.as<float>(); qe.k8 = kt.as<int8_t>(); qe.sk = skt.as<float>(); }
      else { qe.q = q.as<bf16_t>(); qe.k = kt.as<bf16_t>(); }
      qe.ldq = D; qe.ldk = Dkv;
      qe.vt = vt.as<bf16_t>(); qe.vt_hs = (int64_t)HD * mpad; qe.vt_ds = mpad;
      qe.rest = qkvg.as<bf16_t>() + D + 2 * Dkv; qe.ld_rest = NQ;
      g_prof.begin("gemm_qkvg");
      const GemmExtra ex = lora(B.qkvg);
      for (auto& rr : lora_runs(B.qkvg, starts, M)) linear_qkv_rows(B.qkvg, qa, rr.r0, rr.n, qe, rr.lora ? ex : GemmExtra{});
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
      if (attn8_) { qk.q8 = q.as<int8_t>(); qk.sq = sq.as<float>(); qk.k8 = kt.as<int8_t>(); qk.sk = skt.as<float>(); }
      else { qk.q = q.as<bf16_t>(); qk.k = kt.as<bf16_t>(); }
      kern::qkv_norm_rope(qk, st_main());
      kern::transpose_bf16(vr.as<bf16_t>(), M, Dkv, Dkv, vt.as<bf16_t>(), mpad, st_main());
      g_prof.end();
    }
    g_prof.begin("attention");
    for (auto& it : items) {
      kern::AttnArgs at;
      at.q = q.as<bf16_t>() + (size_t)it.r0 * D; at.q_ts = D; at.q_hs = HD;
      at.v_trans = true;
      at.ka = kt.as<bf16_t>() + (size_t)it.r0 * Dkv; at.va = vt.as<bf16_t>() + it.r0; at.a_ts = Dkv; at.a_hs = HD; at.lenA = it.n;
      at.a_vhs = (int64_t)HD * mpad; at.a_vds = mpad;
      at.kb = at.ka; at.vb = at.va; at.b_ts = Dkv; at.b_hs = HD; at.lenB = 0; at.b_vhs = at.a_vhs; at.b_vds = at.a_vds;
      if (attn8_) {
        at.qk8 = true; at.q8 = q.as<int8_t>() + (size_t)it.r0 * D; at.sq = sq.as<float>() + (size_t)it.r0 * H;
        at.kv_heads = HK;
        at.ka8 = kt.as<int8_t>() + (size_t)it.r0 * Dkv; at.ska = skt.as<float>() + (size_t)it.r0 * HK;
        at.kb8 = at.ka8; at.skb = at.ska;
      }
      at.o = o.as<bf16_t>() + (size_t)it.r0 * D; at.o_ts = D; at.o_hs = HD;
      at.Mq = it.n; at.heads = H; at.heads_per_kv = H / HK; at.d = HD; at.scale = 1.f / sqrtf((float)HD);
      // o * sigmoid(gate) as the attention output is stored (the values a separate pass over o computed)
      at.gate = qkvg.as<bf16_t>() + (size_t)it.r0 * NQ + D + 2 * Dkv; at.g_ts = NQ; at.g_hs = HD;
      rt::attention(at, st_main());
    }
    g_prof.end();
    g_prof.begin("norm_quant");
    quant_act(qa, o.get(), D, M, D, kern::Pro::BF16, nullptr, 0.f, B.out, act_, lo);
    g_prof.end();
    g_prof.begin("gemm_out");
    {
      const GemmExtra ex = lora(B.out);
      for (auto& s : segs) {
        go.out = x.as<float>() + (size_t)s.r0 * D; go.ldo = D; go.mode = kern::OutMode::ResidGateF32;
        go.gate = s.m->g1.as<float>() + (size_t)l * D;
        const bool ul = seg_lora(B.out, s);
        linear_rows(B.out, qa, s.r0, s.n, go, ul ? ex : GemmExtra{}, !ul);
      }
    }
    g_prof.end();
    // --- FFN ---
    g_prof.begin("norm_quant");
    for (auto& s : segs)
      quant_act_seg(qa, x.as<float>(), D, M, D, s.r0, s.n, kern::Pro::RMSNormAB, s.m->a2.as<float>() + (size_t)l * D,
                    s.m->b2.as<float>() + (size_t)l * D, 1e-5f, B.gate_up, act_, lg);
    g_prof.end();
    g_prof.begin("gemm_gate_up");
    const bool h16 = act_for(B.down.wt, act_) == WT::F16;
    {
      const GemmExtra ex = lora(B.gate_up);
      for (auto& rr : lora_runs(B.gate_up, starts, M))
        linear_glu_rows(B.gate_up, qa, rr.r0, rr.n, h.get(), hld, h16, kern::Glu::Silu, rr.lora ? ex : GemmExtra{});
    }
    g_prof.end();
    g_prof.begin("norm_quant");
    quant_act(qa, h.get(), hld, M, F, h16 ? kern::Pro::F16 : kern::Pro::BF16, nullptr, 0.f, B.down, act_, ld);
    g_prof.end();
    g_prof.begin("gemm_down");
    {
      const GemmExtra ex = lora(B.down);
      for (auto& s : segs) {
        go.out = x.as<float>() + (size_t)s.r0 * D; go.ldo = D; go.mode = kern::OutMode::ResidGateF32;
        go.gate = s.m->g2.as<float>() + (size_t)l * D;
        const bool ul = seg_lora(B.down, s);
        linear_rows(B.down, qa, s.r0, s.n, go, ul ? ex : GemmExtra{}, !ul);
      }
    }
    g_prof.end();
    release(l);
    static const char* dd = getenv("KORAT_DUMP_LAYERS") && !strcmp(getenv("KORAT_DUMP_LAYERS"), "0") ? nullptr : getenv("KORAT_DUMP_DIR");
    if (dd) {
      auto hx = download<float>(x.get(), (size_t)M * D);
      FILE* fp = fopen(strf("%s/krea_x_l%d.f32", dd, l).c_str(), "wb");
      fwrite(hx.data(), 4, hx.size(), fp);
      fclose(fp);
    }
  }
}

void KreaDiT::forward_batch(const std::vector<Item>& items) {
  if (!loaded_) FAIL("DiT not loaded");
  const int nI = (int)items.size();
  if (nI == 0) return;
  if (mods_.size() > 32) mods_.clear();
  const int D = D_;
  std::vector<std::vector<float>> st(nI);
  std::vector<const Mod*> mods(nI, nullptr);
  for (int i = 0; i < nI; i++) {
    const Item& it = items[i];
    const KreaCond& c = *it.c;
    if (it.h * it.w != c.T) FAIL("conditioning prepared for %d image tokens, got %d", c.T, it.h * it.w);
    st[i] = strengths_of(it.strengths);
    mods[i] = &mod_for(it.sigma, st[i]);
  }
  // stacked layout of the items idx (in this order); a step cache runs some blocks on part of the items only
  struct Lay {
    int M = 0;
    std::vector<int> r0, nreal, nalloc;
    std::vector<Seg> segs;
    std::vector<AttItem> att;
    DBuf dcs;
    const float* cs = nullptr;
    LoraRun run;
  };
  auto layout = [&](const std::vector<int>& idx, Lay& o) {
    const int n = (int)idx.size();
    o.r0.resize(n); o.nreal.resize(n); o.nalloc.resize(n);
    for (int k = 0; k < n; k++) {
      const KreaCond& c = *items[idx[k]].c;
      o.nreal[k] = c.T + c.L;
      o.nalloc[k] = k + 1 < n ? (o.nreal[k] + 15) / 16 * 16 : o.nreal[k];
      o.r0[k] = o.M;
      o.M += o.nalloc[k];
    }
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
      o.segs.push_back({o.r0[k], o.nalloc[k], mods[i], k});
      if (n > 1)
        HIP_CHECK(hipMemcpyAsync(o.dcs.as<float>() + (size_t)o.r0[k] * HD, c.cs.get(), (size_t)o.nreal[k] * HD * 4,
                                 hipMemcpyDeviceToDevice, st_main()));
      o.att.push_back({o.r0[k], o.nreal[k], o.nalloc[k]});
      if (lora_dynamic_) o.run.add(o.r0[k], o.nalloc[k], st[i]);
    }
    o.run.upload_all();
  };
  std::vector<int> all(nI);
  for (int i = 0; i < nI; i++) all[i] = i;
  Lay full;
  layout(all, full);
  const int M = full.M;
  const std::vector<int>& r0 = full.r0;
  DBuf x((size_t)M * D * 4);
  if (nI > 1) x.zero();
  for (int i = 0; i < nI; i++) {
    const Item& it = items[i];
    const KreaCond& c = *it.c;
    float* xr = x.as<float>() + (size_t)r0[i] * D;
    {
      auto er = uniform_run(st[i], c.T);
      LoraRun::Use use(er.get());
      DBuf lb((size_t)c.T * CIN * 2);
      kern::f32_to_bf16(it.x, lb.as<bf16_t>(), (int64_t)c.T * CIN, st_main());
      kern::GemmOut o;
      o.out = xr; o.ldo = D; o.mode = kern::OutMode::StoreF32;
      small_fwd(first, lb.as<bf16_t>(), CIN, c.T, o);
    }
    HIP_CHECK(hipMemcpyAsync(xr + (size_t)c.T * D, c.txt.get(), (size_t)c.L * D * 4, hipMemcpyDeviceToDevice, st_main()));
  }
  auto runner = [&](int l0, int l1, const std::vector<int>* sub) {
    if (!sub) {
      LoraRun::Use use(lora_dynamic_ ? &full.run : nullptr);
      run_blocks(x, M, full.segs, full.cs, full.att, l0, l1);
      return;
    }
    Lay part;
    layout(*sub, part);
    DBuf xs((size_t)part.M * D * 4);
    if (sub->size() > 1) xs.zero();
    for (size_t k = 0; k < sub->size(); k++)
      HIP_CHECK(hipMemcpyAsync(xs.as<float>() + (size_t)part.r0[k] * D, x.as<float>() + (size_t)r0[(*sub)[k]] * D,
                               (size_t)part.nreal[k] * D * 4, hipMemcpyDeviceToDevice, st_main()));
    {
      LoraRun::Use use(lora_dynamic_ ? &part.run : nullptr);
      run_blocks(xs, part.M, part.segs, part.cs, part.att, l0, l1);
    }
    for (size_t k = 0; k < sub->size(); k++)
      HIP_CHECK(hipMemcpyAsync(x.as<float>() + (size_t)r0[(*sub)[k]] * D, xs.as<float>() + (size_t)part.r0[k] * D,
                               (size_t)part.nreal[k] * D * 4, hipMemcpyDeviceToDevice, st_main()));
  };
  std::vector<CacheRows> cr(nI);
  for (int i = 0; i < nI; i++)
    cr[i] = {items[i].cache, items[i].cache_pass, r0[i], full.nreal[i], 0, items[i].c->T};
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
    auto frun = uniform_run(st[i], T);
    LoraRun::Use use(frun.get());
    small_fwd(last_lin, xn.as<bf16_t>(), D, T, o);
  }
}

}  // namespace korat
