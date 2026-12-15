#include "models/ideogram_dit.h"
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

static const char* kPrefixes[] = {"model.diffusion_model.", "diffusion_model.", "transformer.", ""};

static std::string find_prefix(const SafeTensors& st) {
  for (const char* p : kPrefixes)
    if (st.has(std::string(p) + "llm_cond_norm.weight") && st.has(std::string(p) + "embed_image_indicator.weight")) return p;
  FAIL("%s does not look like an Ideogram 4.6 transformer", st.path().c_str());
}

bool IdeogramDiT::is_ideogram(const SafeTensors& st) {
  for (const char* p : kPrefixes)
    if (st.has(std::string(p) + "llm_cond_norm.weight") && st.has(std::string(p) + "embed_image_indicator.weight")) return true;
  return false;
}

static bool has_linear(const SafeTensors& st, const std::string& p) {
  return st.has(p + ".weight") || st.has(p + "._weight_qdata");
}

// ---------------- schedule ----------------
// inverse standard normal CDF (Acklam's rational approximation refined by two Newton steps on erfc: ~1 ulp of double)
static double ndtri(double p) {
  if (p <= 0.0) return -INFINITY;
  if (p >= 1.0) return INFINITY;
  static const double a[] = {-3.969683028665376e+01, 2.209460984245205e+02, -2.759285104469687e+02, 1.383577518672690e+02,
                             -3.066479806614716e+01, 2.506628277459239e+00};
  static const double b[] = {-5.447609879822406e+01, 1.615858368580409e+02, -1.556989798598866e+02, 6.680131188771972e+01,
                             -1.328068155288572e+01};
  static const double c[] = {-7.784894002430293e-03, -3.223964580411365e-01, -2.400758277161838e+00, -2.549732539343734e+00,
                             4.374664141464968e+00, 2.938163982698783e+00};
  static const double d[] = {7.784695709041462e-03, 3.224671290700398e-01, 2.445134137142996e+00, 3.754408661907416e+00};
  double x;
  if (p < 0.02425) {
    const double q = sqrt(-2 * log(p));
    x = (((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1);
  } else if (p > 1 - 0.02425) {
    const double q = sqrt(-2 * log1p(-p));
    x = -(((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1);
  } else {
    const double q = p - 0.5, r = q * q;
    x = (((((a[0] * r + a[1]) * r + a[2]) * r + a[3]) * r + a[4]) * r + a[5]) * q /
        (((((b[0] * r + b[1]) * r + b[2]) * r + b[3]) * r + b[4]) * r + 1);
  }
  for (int it = 0; it < 2; it++) {  // Newton on Phi(x) = p, Phi(x) = erfc(-x / sqrt 2) / 2
    const double e = 0.5 * erfc(-x / M_SQRT2) - p;
    const double u = e * sqrt(2 * M_PI) * exp(x * x / 2);
    x = x - u / (1 + x * u / 2);  // Halley step
  }
  return x;
}

std::vector<float> ideogram_times(int steps, int H, int W, double mu, double std_, double alpha) {
  steps = std::max(1, steps);
  const double mean = mu + alpha * log((double)H * W / (512.0 * 512.0));
  const double tmin = 1.0 / (1 + exp(0.5 * 18.0)), tmax = 1.0 / (1 + exp(0.5 * -15.0));
  auto sched = [&](float u) {  // u: torch.linspace(0, 1, steps + 1) in float32
    const double z = ndtri((double)u);
    const double y = mean + std_ * z;
    double t = 1.0 - 1.0 / (1.0 + exp(-y));
    t = std::min(tmax, std::max(tmin, t));
    return (float)t;
  };
  std::vector<float> out;
  // ATen's CPU linspace (float32): float step, the upper half counted back from the end, each value one fused
  // multiply-add (one rounding; step * k is exact in double)
  const float step = 1.0f / (float)steps;
  for (int i = steps; i >= 0; i--) {
    const float u = i < (steps + 1) / 2 ? (float)((double)step * i) : (float)(1.0 - (double)step * (steps - i));
    out.push_back(sched(u));
  }
  return out;
}

// ---------------- load ----------------
void IdeogramDiT::load(const std::string& path, const WConv& conv, size_t reserve) {
  if (loaded_ && path == path_ && conv == conv_) return;
  unload();
  GgTuneScope gg_scope;
  reserve_ = reserve;
  Timer t;
  auto stp = std::make_shared<SafeTensors>(path);  // shared with the block stack (re-reads)
  SafeTensors& st = *stp;
  const std::string P = find_prefix(st);
  const WConv keep{WT::BF16};
  {
    const TInfo& e = st.info(P + "embed_image_indicator.weight");
    if (e.shape.size() != 2 || e.shape[0] != 2) FAIL("%s: unexpected embed_image_indicator", path.c_str());
    D_ = (int)e.shape[1];
  }
  const int hd = (int)st.info(P + "layers.0.attention.norm_q.weight").numel();
  if (hd != HD || D_ % HD) FAIL("%s: head dim %d (dim %d), Ideogram 4.6 has %d", path.c_str(), hd, D_, HD);
  H_ = D_ / HD;
  TF_ = (int)st.info(P + "llm_cond_norm.weight").numel();
  L_ = 0;
  while (st.has(P + strf("layers.%d.attention_norm1.weight", L_))) L_++;
  if (L_ == 0) FAIL("%s: no Ideogram blocks", path.c_str());
  in_proj = load_linear(st, P + "input_proj", keep);
  ref_proj = load_linear(st, P + "ref_latent_proj", keep);
  txt_proj = load_linear(st, P + "llm_cond_proj", keep);
  t_in = load_linear(st, P + "t_embedding.mlp_in", keep);
  t_out = load_linear(st, P + "t_embedding.mlp_out", keep);
  ada_proj = load_linear(st, P + "adaln_proj", keep);
  fin_lin = load_linear(st, P + "final_layer.linear", keep);
  fin_mod = load_linear(st, P + "final_layer.adaln_modulation", keep);
  if (in_proj.K != CIN || in_proj.N != D_ || ref_proj.K != CREF || txt_proj.K != TF_ || ada_proj.N != ADA || fin_lin.N != CIN ||
      fin_mod.N != D_ || fin_mod.K != ADA)
    FAIL("%s: unexpected Ideogram 4.6 dimensions", path.c_str());
  txt_norm = load_vec_f32(st, P + "llm_cond_norm.weight");
  {
    const std::vector<float> ei = st.to_f32(P + "embed_image_indicator.weight"),
                             er = st.to_f32(P + "reference_latent_indicator.weight");
    img_add_.assign(D_, 0.f); txt_add_.assign(D_, 0.f); ref_add_.assign(D_, 0.f);
    for (int k = 0; k < D_; k++) {
      img_add_[k] = ei[D_ + k] + er[k];  // output image: image indicator 1, reference indicator 0
      txt_add_[k] = ei[k] + er[k];       // text: 0, 0
      ref_add_[k] = ei[k] + er[D_ + k];  // reference: 0, 1
    }
    img_add = upload(img_add_, false); txt_add = upload(txt_add_, false); ref_add = upload(ref_add_, false);
  }
  {  // every block's adaln_modulation, stacked: one GEMV per timestep
    std::vector<std::string> names;
    for (int i = 0; i < L_; i++) names.push_back(P + strf("layers.%d.adaln_modulation", i));
    ada = load_linear_placed(st, names, keep, true, {});
    if (ada.N != L_ * 4 * D_ || ada.K != ADA) FAIL("%s: unexpected block modulation", path.c_str());
  }
  const bool fused = has_linear(st, P + "layers.0.attention.qkv");
  RowPlace glu, pad;
  glu.kind = RowPlace::Swiglu;
  pad.pad = true;
  auto specs_of = [&](int i) -> std::vector<LinearSpec> {
    const std::string b = P + strf("layers.%d.", i);
    std::vector<LinearSpec> s;
    if (fused) s.push_back({{b + "attention.qkv"}, false, {}});
    else s.push_back({{b + "attention.to_q", b + "attention.to_k", b + "attention.to_v"}, false, {}});
    s.push_back({{has_linear(st, b + "attention.o") ? b + "attention.o" : b + "attention.to_out.0"}, false, {}});
    s.push_back({{b + "feed_forward.w1", b + "feed_forward.w3"}, false, glu});
    s.push_back({{b + "feed_forward.w2"}, false, pad});
    return s;
  };
  // ---- how many blocks fit next to `reserve` ----
  const std::vector<size_t> per = block_bytes(st, P + "layers.", L_, conv, "adaln_modulation");
  sync();
  device_trim();
  datapath::UnitStack::Fit fit;
  fit.free = device_free_mem();
  fit.reserve = reserve + gg_dense_scratch(st, specs_of(0));
  fit.margin = 0;
  fit.what = "Ideogram DiT";
  blocks.resize(L_);
  {  // the block stack: resident blocks into VRAM, streamed ones into their RAM images (or the model file)
    std::vector<std::vector<LinearSpec>> specs;
    std::vector<std::vector<Linear*>> lins;
    for (int i = 0; i < L_; i++) {
      specs.push_back(specs_of(i));
      lins.push_back({&blocks[i].qkv, &blocks[i].out, &blocks[i].gate_up, &blocks[i].down});
    }
    stack_.begin(std::make_shared<LinearBlockSource>(stp, conv, std::move(specs), std::move(lins)),
                 datapath::UnitStack::plan(per, fit), true);
  }

  n1h_.clear(); n2h_.clear(); n3h_.clear(); n4h_.clear();
  UploadBatch batch;
  {
    UploadBatch::Use use(batch);
    for (int i = 0; i < L_; i++) {
      const std::string b = P + strf("layers.%d.", i);
      Block& B = blocks[i];
      stack_.load(i);
      B.qn = load_vec_f32(st, b + "attention.norm_q.weight");
      B.kn = load_vec_f32(st, b + "attention.norm_k.weight");
      for (auto [name, dst] : {std::pair<const char*, std::vector<float>*>{"attention_norm1", &n1h_}, {"attention_norm2", &n2h_},
                               {"ffn_norm1", &n3h_}, {"ffn_norm2", &n4h_}}) {
        const auto v = st.to_f32(b + name + ".weight");
        if ((int)v.size() != D_) FAIL("%s: %s%s size", path.c_str(), b.c_str(), name);
        dst->insert(dst->end(), v.begin(), v.end());
      }
    }
  }
  batch.wait();
  sync();
  if (blocks[0].qkv.N != 3 * D_ || blocks[0].out.N != D_ || blocks[0].gate_up.N % 2) FAIL("%s: unexpected block shapes", path.c_str());
  F_ = blocks[0].gate_up.N / 2;
  for (int i = 0; i < L_; i++)
    if (!stack_.streamed(i)) {
      gg_calibrate(*gg_scope.tune, {&blocks[i].qkv, &blocks[i].out, &blocks[i].gate_up, &blocks[i].down}, path);
      break;
    }
  stack_.finish();
  bytes_ = 0;
  for (auto* l : {&in_proj, &ref_proj, &txt_proj, &t_in, &t_out, &ada_proj, &fin_lin, &fin_mod, &ada}) bytes_ += l->bytes();
  for (auto& B : blocks) bytes_ += B.qkv.bytes() + B.out.bytes() + B.gate_up.bytes() + B.down.bytes();
  bytes_ += stack_.slot_bytes();
  conv_ = conv;
  path_ = path;
  loaded_ = true;
  mods_.clear();
  const Linear& g = blocks[0].gate_up;
  LOGI("Ideogram DiT loaded from %s: %d blocks (%d x %d heads of %d) %s%s, %.2f GiB on GPU, %d/%d blocks streamed, %.0f ms",
       path.c_str(), L_, D_, H_, HD, kern::dt_name(g.wt), g.group ? strf("+rot%d", g.group).c_str() : "", bytes_ / 1073741824.0,
       stack_.n_streamed(), L_, t.ms());
}

std::string IdeogramDiT::mode_desc() const {
  if (blocks.empty()) return "";
  const Linear& g = blocks[0].gate_up;
  return strf("W %s%s / A %s / attn bf16, %d/%d blocks streamed", kern::dt_name(g.wt),
              g.group ? strf("+rot%d", g.group).c_str() : "", kern::dt_name(act_for(g.wt, act_)), stack_.n_streamed(), L_);
}



void IdeogramDiT::acquire(int l) { stack_.acquire(l); }

void IdeogramDiT::release(int l) { stack_.release(l); }

void IdeogramDiT::unload() {
  stack_.clear();
  blocks.clear();
  for (Linear* l : {&in_proj, &ref_proj, &txt_proj, &t_in, &t_out, &ada_proj, &fin_lin, &fin_mod, &ada}) *l = Linear();
  txt_norm.reset(); img_add.reset(); txt_add.reset(); ref_add.reset();
  img_add_.clear(); txt_add_.clear(); ref_add_.clear();
  n1h_.clear(); n2h_.clear(); n3h_.clear(); n4h_.clear();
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
  int block;   // >= 0 block, -100 small layer, -300 stacked block modulation
  int which;   // blocks: 0 qkv 1 out 2 gate_up 3 down ; small: index
  int row0, rows;
  bool glu = false;
};

// LoRA module names -> official (modeling_ideogram4_6.py) names; split q / k / v stay as to_q / to_k / to_v
std::string normalize_module(std::string k) {
  for (const char* p : {"base_model.model.", "model.diffusion_model.", "diffusion_model.", "transformer.", "unet."})
    if (k.rfind(p, 0) == 0) k = k.substr(strlen(p));
  if (k.rfind("lora_unet_", 0) == 0) {  // kohya: lora_unet_layers_3_attention_qkv
    k = k.substr(10);
    k = std::regex_replace(k, std::regex(R"(^layers_(\d+)_(attention|feed_forward)_)"), "layers.$1.$2.");
    k = std::regex_replace(k, std::regex(R"(^layers_(\d+)_adaln_modulation$)"), "layers.$1.adaln_modulation");
    k = std::regex_replace(k, std::regex(R"(^attention\.to_out_0$)"), "attention.to_out.0");
    k = std::regex_replace(k, std::regex(R"(\.to_out_0$)"), ".to_out.0");
    k = std::regex_replace(k, std::regex(R"(^t_embedding_(mlp_in|mlp_out)$)"), "t_embedding.$1");
    k = std::regex_replace(k, std::regex(R"(^final_layer_(linear|adaln_modulation)$)"), "final_layer.$1");
  }
  return k;
}

bool map_target(const std::string& mod, int D, int F, int L, Target& t) {
  static const std::regex re(R"(^layers\.(\d+)\.(attention|feed_forward)\.(qkv|to_q|to_k|to_v|o|to_out\.0|w1|w2|w3)$)");
  static const std::regex ra(R"(^layers\.(\d+)\.adaln_modulation$)");
  std::smatch m;
  if (std::regex_match(mod, m, re)) {
    const int b = std::stoi(m[1]);
    const std::string w = m[3];
    if (w == "qkv") t = {b, 0, 0, 3 * D};
    else if (w == "to_q") t = {b, 0, 0, D};
    else if (w == "to_k") t = {b, 0, D, D};
    else if (w == "to_v") t = {b, 0, 2 * D, D};
    else if (w == "o" || w == "to_out.0") t = {b, 1, 0, D};
    else if (w == "w1") t = {b, 2, 0, F, true};
    else if (w == "w3") t = {b, 2, F, F, true};
    else t = {b, 3, 0, D};
    return true;
  }
  if (std::regex_match(mod, m, ra)) {
    const int b = std::stoi(m[1]);
    if (b >= L) return false;
    t = {-300, 0, b * 4 * D, 4 * D};
    return true;
  }
  static const char* small[] = {"input_proj", "ref_latent_proj", "llm_cond_proj", "t_embedding.mlp_in", "t_embedding.mlp_out",
                                "adaln_proj", "final_layer.linear", "final_layer.adaln_modulation"};
  for (int i = 0; i < 8; i++)
    if (mod == small[i]) { t = {-100, i, 0, -1}; return true; }
  return false;
}

std::vector<IdeogramDiT::LoraSpec> active_loras(const std::vector<IdeogramDiT::LoraSpec>& in) {
  std::vector<IdeogramDiT::LoraSpec> out;
  for (auto& l : in)
    if (l.strength != 0.f) out.push_back(l);
  return out;
}
}  // namespace

bool IdeogramDiT::lora_needs_reload(const std::vector<LoraSpec>& loras, bool dynamic) const {
  return lora_merged_ && (dynamic || active_loras(loras) != lora_specs_);
}

void IdeogramDiT::set_loras(const std::vector<LoraSpec>& in, bool dynamic) {
  if (!loaded_) FAIL("DiT not loaded");
  const std::vector<LoraSpec> loras = dynamic ? in : active_loras(in);
  if (loras == lora_specs_ && dynamic == lora_dynamic_) return;
  if (lora_merged_) {
    LOGI("Ideogram DiT: changing merged LoRAs, reloading %s", path_.c_str());
    const std::string p = path_;
    const WConv c = conv_;
    const size_t r = reserve_;
    unload();
    load(p, c, r);
  }
  Linear* smalls[8] = {&in_proj, &ref_proj, &txt_proj, &t_in, &t_out, &ada_proj, &fin_lin, &fin_mod};
  auto layer_of = [&](const Target& t) -> Linear& {
    if (t.block >= 0) {
      Block& B = blocks[t.block];
      return t.which == 0 ? B.qkv : t.which == 1 ? B.out : t.which == 2 ? B.gate_up : B.down;
    }
    if (t.block == -300) return ada;
    return *smalls[t.which];
  };
  for (auto& B : blocks) { B.qkv.loras.clear(); B.out.loras.clear(); B.gate_up.loras.clear(); B.down.loras.clear(); }
  for (Linear* l : smalls) l->loras.clear();
  ada.loras.clear();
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
  for (size_t si = 0; si < loras.size(); si++) {
    const LoraSpec& spec = loras[si];
    files.push_back(std::make_unique<SafeTensors>(spec.path));
    const SafeTensors& st = *files.back();
    struct M { std::string a, b, alpha; };
    std::map<std::string, M> mods;
    for (auto& kv : st.all()) {
      const std::string& k = kv.first;
      std::string base, kind;
      for (const char* suf : {".lora_A.weight", ".lora_B.weight", ".lora_down.weight", ".lora_up.weight", ".lora_A", ".lora_B",
                              ".alpha"}) {
        const size_t n = strlen(suf);
        if (k.size() > n && k.compare(k.size() - n, n, suf) == 0) { base = k.substr(0, k.size() - n); kind = suf; break; }
      }
      if (base.empty()) continue;
      M& m = mods[normalize_module(base)];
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
      if (kv.second.a.empty() || kv.second.b.empty() || !map_target(kv.first, D_, F_, L_, t) || (t.block >= 0 && t.block >= L_)) {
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
        if (p.t.glu) dst = glu_row(lin, RowPlace::Swiglu, dst);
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
  lora_merged_ = n_merged > 0;
  lora_specs_ = loras;
  LOGI("LoRA: %d modules merged into %s weights, %d as runtime branch%s, %.0f ms", n_merged, kern::dt_name(weight_type()), n_branch,
       dynamic ? " (per-request strengths)" : "", tm.ms());
}

std::vector<float> IdeogramDiT::strengths_of(const std::vector<float>* s) const {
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

// small layers: bf16 activations; a LoRA branch runs as the GEMM's low-rank tail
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

static inline float bf16r(float v) { return bf2f(f2bf(v)); }
static inline float silu(float v) { return v / (1.f + expf(-v)); }

// ---------------- modulation ----------------
const IdeogramDiT::Mod& IdeogramDiT::mod_for(float t, const std::vector<float>& st) {
  std::string key = strf("%a", t);
  for (float v : st) key += strf(",%a", v);
  auto it = mods_.find(key);
  if (it != mods_.end()) return it->second;
  Mod& m = mods_[key];
  modulation(t, m, st);
  return m;
}

// The official chain runs in the model dtype (bf16): each linear's output, the SiLUs, tanh(gate) and 1 + scale are
// rounded to bf16 here as there.
void IdeogramDiT::modulation(float t, Mod& m, const std::vector<float>& st) {
  auto run = uniform_run(st, 1);
  LoraRun::Use use(run.get());
  const int D = D_, half = D / 2;
  // t in bf16, 1e4 * t in fp32; frequencies exp(-ln(1e4) / (half - 1) * i) in fp32; [sin | cos] -> bf16
  const float tt = 1e4f * bf16r(t);
  const float fstep = (float)(log(1e4) / (half - 1));
  std::vector<uint16_t> emb(D);
  for (int i = 0; i < half; i++) {
    const float fr = expf((float)i * -fstep);
    const float a = tt * fr;
    emb[i] = f2bf((float)sin((double)a));
    emb[half + i] = f2bf((float)cos((double)a));
  }
  kern::GemmOut o;
  o.mode = kern::OutMode::StoreF32;
  auto run_lin = [&](const Linear& lin, const std::vector<uint16_t>& in, int n_out) {
    DBuf din = upload(in), dout((size_t)n_out * 4);
    o.out = dout.get(); o.ldo = n_out;
    small_fwd(lin, din.as<bf16_t>(), lin.K, 1, o);
    return download<float>(dout.get(), n_out);
  };
  std::vector<float> h = run_lin(t_in, emb, D);
  std::vector<uint16_t> hb(D);
  for (int i = 0; i < D; i++) hb[i] = f2bf(silu(bf16r(h[i])));
  h = run_lin(t_out, hb, D);  // t_cond
  for (int i = 0; i < D; i++) hb[i] = f2bf(h[i]);
  const std::vector<float> ap = run_lin(ada_proj, hb, ADA);
  std::vector<uint16_t> ain(ADA), ain2(ADA);
  for (int i = 0; i < ADA; i++) {
    const float a = bf16r(silu(bf16r(ap[i])));  // adaln_input
    ain[i] = f2bf(a);
    ain2[i] = f2bf(silu(a));  // the final layer applies SiLU again
  }
  const std::vector<float> mod = run_lin(ada, ain, ada.N);
  const std::vector<float> fm = run_lin(fin_mod, ain2, D);
  std::vector<float> a1((size_t)L_ * D), g1((size_t)L_ * D), a2((size_t)L_ * D), g2((size_t)L_ * D), af(D);
  for (int l = 0; l < L_; l++) {
    const float* v = mod.data() + (size_t)l * 4 * D;  // scale_msa, gate_msa, scale_mlp, gate_mlp
    for (int k = 0; k < D; k++) {
      const size_t i = (size_t)l * D + k;
      a1[i] = n1h_[i] * bf16r(1.f + bf16r(v[k]));
      g1[i] = bf16r(tanhf(bf16r(v[D + k]))) * n2h_[i];
      a2[i] = n3h_[i] * bf16r(1.f + bf16r(v[2 * D + k]));
      g2[i] = bf16r(tanhf(bf16r(v[3 * D + k]))) * n4h_[i];
    }
  }
  for (int k = 0; k < D; k++) af[k] = bf16r(1.f + bf16r(fm[k]));
  m.a1 = upload(a1, false); m.g1 = upload(g1, false); m.a2 = upload(a2, false); m.g2 = upload(g2, false);
  m.af = upload(af, false);
}

// ---------------- conditioning ----------------
// interleaved MRoPE frequencies of one (t, h, w) position: [128] fp32 angles (official: fp32 inv_freq, fp32 products)
static void mrope_angles(const float* inv, const int64_t pos[3], float* out) {
  for (int j = 0; j < IdeogramDiT::HD / 2; j++) {
    int axis = 0;
    if (j % 3 == 1 && j < 60) axis = 1;
    else if (j % 3 == 2 && j < 60) axis = 2;
    out[j] = (float)pos[axis] * inv[j];
  }
}

void IdeogramDiT::prepare_cond(const float* taps, int L, int ntaps, const float* refs,
                               const std::vector<std::pair<int, int>>& ref_grids, int h, int w, IdeoCond& out,
                               const std::vector<float>* strengths) {
  if (!loaded_) FAIL("DiT not loaded");
  if (L < 1) FAIL("empty conditioning");
  if (ntaps < 1 || TF_ % ntaps) FAIL("%d text-encoder taps for %d text features", ntaps, TF_);
  const int hid = TF_ / ntaps;
  int R = 0;
  for (auto& g : ref_grids) R += g.first * g.second;
  out.L = L;
  out.R = R;
  out.T = h * w;
  const int D = D_;
  // ---- RoPE: [image ; text ; references] ----
  {
    float inv[HD / 2];
    for (int j = 0; j < HD / 2; j++) inv[j] = 1.0f / powf(5000000.f, (float)(2 * j) / (float)HD);
    const int N = out.T + L + R;
    std::vector<float> cs((size_t)N * HD);
    std::vector<int64_t> pos((size_t)N * 3);
    for (int r = 0; r < out.T; r++) {
      pos[r * 3] = 65536;
      pos[r * 3 + 1] = 65536 + r / w;
      pos[r * 3 + 2] = 65536 + r % w;
    }
    for (int i = 0; i < L; i++)
      for (int a = 0; a < 3; a++) pos[(size_t)(out.T + i) * 3 + a] = i;
    {  // Qwen-VL style: image k starts one past the previous block (its vision_start), run shifted to start at L
      int64_t next = 0, r = out.T + L;
      std::vector<int64_t> rp;
      for (auto& g : ref_grids) {
        const int64_t off = next + 1;
        for (int y = 0; y < g.first; y++)
          for (int x = 0; x < g.second; x++) {
            rp.push_back(off);
            rp.push_back(y + off);
            rp.push_back(x + off);
          }
        next = off + std::max(g.first, g.second);
      }
      int64_t mn = INT64_MAX;
      for (int64_t v : rp) mn = std::min(mn, v);
      for (size_t k = 0; k < rp.size(); k++) pos[(size_t)r * 3 + k] = rp[k] - mn + L;
    }
    float ang[HD / 2];
    for (int r = 0; r < N; r++) {
      mrope_angles(inv, &pos[(size_t)r * 3], ang);
      for (int j = 0; j < HD / 2; j++) {
        cs[((size_t)r * (HD / 2) + j) * 2] = bf16r((float)cos((double)ang[j]));
        cs[((size_t)r * (HD / 2) + j) * 2 + 1] = bf16r((float)sin((double)ang[j]));
      }
    }
    out.cs = upload(cs, false);
  }
  out.rows = DBuf((size_t)(L + R) * D * 4, false);
  kern::GemmOut o;
  o.mode = kern::OutMode::StoreF32;
  o.ldo = D;
  // ---- text: taps [L, ntaps, hid] -> features h * ntaps + tap (bf16 values) -> RMSNorm -> llm_cond_proj ----
  {
    auto run = uniform_run(strengths_of(strengths), L);
    LoraRun::Use use(run.get());
    DBuf feat((size_t)L * TF_ * 4), fn((size_t)L * TF_ * 4), fb((size_t)L * TF_ * 2);
    kern::taps_interleave(taps, L, ntaps, hid, feat.as<float>(), true, st_main());
    kern::rmsnorm_ab_f32(feat.as<float>(), TF_, L, TF_, txt_norm.as<float>(), nullptr, 1e-6f, fn.as<float>(), TF_, st_main());
    kern::f32_to_bf16(fn.as<float>(), fb.as<bf16_t>(), (int64_t)L * TF_, st_main());
    o.out = out.rows.get();
    small_fwd(txt_proj, fb.as<bf16_t>(), TF_, L, o);
    kern::add_row_vec(out.rows.as<float>(), D, L, D, txt_add.as<float>(), st_main());
  }
  // ---- references: [R, 512] -> ref_latent_proj ----
  if (R > 0) {
    auto run = uniform_run(strengths_of(strengths), R);
    LoraRun::Use use(run.get());
    DBuf rb((size_t)R * CREF * 2);
    kern::f32_to_bf16(refs, rb.as<bf16_t>(), (int64_t)R * CREF, st_main());
    o.out = out.rows.as<float>() + (size_t)L * D;
    small_fwd(ref_proj, rb.as<bf16_t>(), CREF, R, o);
    kern::add_row_vec(out.rows.as<float>() + (size_t)L * D, D, R, D, ref_add.as<float>(), st_main());
  }
  sync();
  if (const char* dd = getenv("KORAT_DUMP_DIR")) {
    auto hx = download<float>(out.rows.get(), (size_t)(L + R) * D);
    FILE* fp = fopen(strf("%s/ideo_cond.f32", dd).c_str(), "wb");
    fwrite(hx.data(), 4, hx.size(), fp);
    fclose(fp);
  }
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

// ---------------- transformer blocks ----------------
void IdeogramDiT::run_blocks(DBuf& x, int M, const std::vector<Seg>& segs, const float* cs, const std::vector<AttItem>& items,
                             int l0, int l1) {
  if (l1 < 0) l1 = L_;
  QAct qa;
  const int D = D_, H = H_, F = F_;
  const int64_t hld = act_ld(blocks[0].down, WT::BF16);
  DBuf qkv((size_t)M * 3 * D * 2), o((size_t)M * D * 2), h((size_t)M * hld * 2), y((size_t)M * D * 4);
  DBuf lscratch;
  auto lora = [&](const Linear& lin) { return lora_extra(lin, qa.xbp, qa.ldb, M, lscratch); };
  std::vector<int> starts;
  for (auto& it : items) starts.push_back(it.r0);
  if (items.size() > 1) o.zero();
  // attention per item; where the plan takes the head-dim-256 ring (bit-identical to the plain kernel), the q / k norm
  // writes that item's K straight into the ring's tiled copy (one copy per item, reused by every block)
  auto attn_args = [&](const AttItem& it) {
    const bf16_t* base = qkv.as<bf16_t>() + (size_t)it.r0 * 3 * D;
    kern::AttnArgs at;
    at.q = base; at.q_ts = 3 * D; at.q_hs = HD;
    at.ka = base + D; at.va = base + 2 * D; at.a_ts = 3 * D; at.a_hs = HD; at.lenA = it.n;
    at.kb = at.ka; at.vb = at.va; at.b_ts = 3 * D; at.b_hs = HD; at.lenB = 0;
    at.o = o.as<bf16_t>() + (size_t)it.r0 * D; at.o_ts = D; at.o_hs = HD;
    at.Mq = it.n; at.heads = H; at.heads_per_kv = 1; at.d = HD; at.scale = 1.f / sqrtf((float)HD);
    return at;
  };
  std::vector<int> ring(items.size(), -1);
  std::vector<size_t> toff(items.size(), 0);
  size_t tbytes = 0;
  for (size_t i = 0; i < items.size(); i++) {
    const kern::AttnArgs at = attn_args(items[i]);
    ring[i] = rt::attention_ring_ktiled(at);
    if (ring[i] >= 0) toff[i] = tbytes, tbytes += kern::attention_ring_scratch(at);
  }
  DBuf tiles(tbytes);
  for (int l = l0; l < l1; l++) {
    acquire(l);
    const Block& B = blocks[l];
    const bool lq = B.qkv.lora_active(), lo = B.out.lora_active(), lg = B.gate_up.lora_active(), ld = B.down.lora_active();
    // --- attention ---
    g_prof.begin("norm_quant");
    for (auto& s : segs)
      quant_act_seg(qa, x.as<float>(), D, M, D, s.r0, s.n, kern::Pro::RMSNormW, s.m->a1.as<float>() + (size_t)l * D, nullptr,
                    1e-5f, B.qkv, act_, lq);
    g_prof.end();
    kern::GemmOut go;
    g_prof.begin("gemm_qkv");
    {
      const GemmExtra ex = lora(B.qkv);
      for (auto& rr : lora_runs(B.qkv, starts, M)) {
        go.out = qkv.as<bf16_t>() + (size_t)rr.r0 * 3 * D; go.ldo = 3 * D; go.mode = kern::OutMode::StoreBF16;
        linear_rows(B.qkv, qa, rr.r0, rr.n, go, rr.lora ? ex : GemmExtra{}, !rr.lora);
      }
    }
    g_prof.end();
    g_prof.begin("qk_norm_rope");
    {  // in place in the qkv rows (each wave reads its whole head before writing it)
      kern::QKNormArgs qn;
      qn.q_in = qkv.as<bf16_t>(); qn.ldq_in = 3 * D; qn.q_hs_in = HD;
      qn.k_in = qkv.as<bf16_t>() + D; qn.ldk_in = 3 * D;
      qn.M = M; qn.Hq = H; qn.Hk = H; qn.D = HD; qn.rot = HD;
      qn.qw = B.qn.as<float>(); qn.kw = B.kn.as<float>(); qn.eps = 1e-5f; qn.cs = cs;
      qn.q = qkv.as<bf16_t>(); qn.ldq = 3 * D; qn.k = qkv.as<bf16_t>() + D; qn.ldk = 3 * D;
      if (!tbytes) kern::qk_norm_rope(qn, st_main());
      else
        for (size_t i = 0; i < items.size(); i++) {  // per item: K into its tiled copy (the padding rows are not read)
          kern::QKNormArgs qi = qn;
          const size_t ro = (size_t)items[i].r0 * 3 * D;
          qi.M = items[i].n; qi.q_in += ro; qi.k_in += ro; qi.q += ro; qi.k += ro; qi.cs += (size_t)items[i].r0 * HD;
          if (ring[i] >= 0) qi.k_tiles = tiles.as<uint8_t>() + toff[i], qi.k_nt = (items[i].n + kern::RING256_BK - 1) / kern::RING256_BK;
          kern::qk_norm_rope(qi, st_main());
        }
    }
    g_prof.end();
    g_prof.begin("attention");
    for (size_t i = 0; i < items.size(); i++) {
      const kern::AttnArgs at = attn_args(items[i]);
      if (ring[i] >= 0) rt::attention_ktiled(at, tiles.as<uint8_t>() + toff[i], ring[i], st_main());
      else rt::attention(at, st_main());
    }
    g_prof.end();
    g_prof.begin("norm_quant");
    quant_act(qa, o.get(), D, M, D, kern::Pro::BF16, nullptr, 0.f, B.out, act_, lo);
    g_prof.end();
    g_prof.begin("gemm_out");
    {
      const GemmExtra ex = lora(B.out);
      for (auto& rr : lora_runs(B.out, starts, M)) {
        go.out = y.as<float>() + (size_t)rr.r0 * D; go.ldo = D; go.mode = kern::OutMode::StoreF32;
        linear_rows(B.out, qa, rr.r0, rr.n, go, rr.lora ? ex : GemmExtra{}, !rr.lora);
      }
    }
    g_prof.end();
    g_prof.begin("post_norm");
    for (auto& s : segs)
      kern::resid_rms_gate(x.as<float>() + (size_t)s.r0 * D, D, y.as<float>() + (size_t)s.r0 * D, D, s.n, D,
                           s.m->g1.as<float>() + (size_t)l * D, 1e-5f, st_main());
    g_prof.end();
    // --- MLP ---
    g_prof.begin("norm_quant");
    for (auto& s : segs)
      quant_act_seg(qa, x.as<float>(), D, M, D, s.r0, s.n, kern::Pro::RMSNormW, s.m->a2.as<float>() + (size_t)l * D, nullptr,
                    1e-5f, B.gate_up, act_, lg);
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
      for (auto& rr : lora_runs(B.down, starts, M)) {
        go.out = y.as<float>() + (size_t)rr.r0 * D; go.ldo = D; go.mode = kern::OutMode::StoreF32;
        linear_rows(B.down, qa, rr.r0, rr.n, go, rr.lora ? ex : GemmExtra{}, !rr.lora);
      }
    }
    g_prof.end();
    g_prof.begin("post_norm");
    for (auto& s : segs)
      kern::resid_rms_gate(x.as<float>() + (size_t)s.r0 * D, D, y.as<float>() + (size_t)s.r0 * D, D, s.n, D,
                           s.m->g2.as<float>() + (size_t)l * D, 1e-5f, st_main());
    g_prof.end();
    release(l);
    static const char* dd =
        getenv("KORAT_DUMP_LAYERS") && !strcmp(getenv("KORAT_DUMP_LAYERS"), "0") ? nullptr : getenv("KORAT_DUMP_DIR");
    if (dd) {
      auto hx = download<float>(x.get(), (size_t)M * D);
      FILE* fp = fopen(strf("%s/ideo_x_l%d.f32", dd, l).c_str(), "wb");
      fwrite(hx.data(), 4, hx.size(), fp);
      fclose(fp);
    }
  }
}

void IdeogramDiT::forward_batch(const std::vector<Item>& items) {
  if (!loaded_) FAIL("DiT not loaded");
  const int nI = (int)items.size();
  if (nI == 0) return;
  if (mods_.size() > 32) mods_.clear();
  const int D = D_;
  constexpr int CSW = HD;  // floats per RoPE row (128 cos / sin pairs)
  std::vector<std::vector<float>> st(nI);
  std::vector<const Mod*> mods(nI, nullptr);
  for (int i = 0; i < nI; i++) {
    const Item& it = items[i];
    if (it.h * it.w != it.c->T) FAIL("conditioning prepared for %d image tokens, got %d", it.c->T, it.h * it.w);
    st[i] = strengths_of(it.strengths);
    mods[i] = &mod_for(it.t, st[i]);
  }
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
      o.nreal[k] = item_rows(*items[idx[k]].c);
      o.nalloc[k] = k + 1 < n ? (o.nreal[k] + 15) / 16 * 16 : o.nreal[k];
      o.r0[k] = o.M;
      o.M += o.nalloc[k];
    }
    if (n > 1) {
      o.dcs = DBuf((size_t)o.M * CSW * 4);
      o.dcs.zero();
      o.cs = o.dcs.as<float>();
    } else {
      o.cs = items[idx[0]].c->cs.as<float>();
    }
    for (int k = 0; k < n; k++) {
      const int i = idx[k];
      const IdeoCond& c = *items[i].c;
      o.segs.push_back({o.r0[k], o.nalloc[k], mods[i], k});
      if (n > 1)
        HIP_CHECK(hipMemcpyAsync(o.dcs.as<float>() + (size_t)o.r0[k] * CSW, c.cs.get(), (size_t)o.nreal[k] * CSW * 4,
                                 hipMemcpyDeviceToDevice, st_main()));
      o.att.push_back({o.r0[k], o.nreal[k]});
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
    const IdeoCond& c = *it.c;
    float* xr = x.as<float>() + (size_t)r0[i] * D;
    {
      auto er = uniform_run(st[i], c.T);
      LoraRun::Use use(er.get());
      DBuf lb((size_t)c.T * CIN * 2);
      kern::f32_to_bf16(it.x, lb.as<bf16_t>(), (int64_t)c.T * CIN, st_main());
      kern::GemmOut o;
      o.out = xr; o.ldo = D; o.mode = kern::OutMode::StoreF32;
      small_fwd(in_proj, lb.as<bf16_t>(), CIN, c.T, o);
      kern::add_row_vec(xr, D, c.T, D, img_add.as<float>(), st_main());
    }
    HIP_CHECK(hipMemcpyAsync(xr + (size_t)c.T * D, c.rows.get(), (size_t)(c.L + c.R) * D * 4, hipMemcpyDeviceToDevice, st_main()));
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
  for (int i = 0; i < nI; i++) cr[i] = {items[i].cache, items[i].cache_pass, r0[i], full.nreal[i], 0, items[i].c->T};
  run_cached(x, D, L_, cr, runner);
  g_prof.report("step");
  DBuf zero((size_t)D * 4);
  zero.zero();
  for (int i = 0; i < nI; i++) {
    const int T = items[i].c->T;
    DBuf xn((size_t)T * D * 2);
    kern::QuantArgs qa;
    qa.x = x.as<float>() + (size_t)r0[i] * D; qa.ldx = D; qa.M = T; qa.K = D; qa.pro = kern::Pro::LayerNormAB;
    qa.vec = mods[i]->af.as<float>(); qa.vec2 = zero.as<float>(); qa.eps = 1e-6f; qa.group = 0; qa.q = nullptr;
    qa.xo = xn.as<bf16_t>(); qa.ldxo = D;
    kern::quant_rows(qa, st_main());
    kern::GemmOut o;
    o.out = items[i].v_out; o.ldo = CIN; o.mode = kern::OutMode::StoreF32;
    auto frun = uniform_run(st[i], T);
    LoraRun::Use use(frun.get());
    small_fwd(fin_lin, xn.as<bf16_t>(), D, T, o);
  }
}

}  // namespace korat
