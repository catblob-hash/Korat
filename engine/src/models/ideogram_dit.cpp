#include "models/ideogram_dit.h"
#include "models/frag_linear.h"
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

bool IdeogramDiT::is_net(const SafeTensors& st) {
  return st.has("input.weight") && st.has("outputs.0.weight") && st.has("blocks.0.attention.norm_q.weight") && st.info("input.weight").shape.size() == 2 && st.info("input.weight").shape[1] == CNET;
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
namespace { const LoraNames& lora_names(); }
void IdeogramDiT::load(const std::string& path, const WConv& conv_in, size_t reserve) {
  if (loaded_ && path == path_ && conv_in == conv_) return;
  unload();
  GgTuneScope gg_scope;
  reserve_ = reserve;
  Timer t;
  auto stp = std::make_shared<SafeTensors>(path);  // shared with the block stack (re-reads)
  SafeTensors& st = *stp;
  const bool net = is_net(st);
  const std::string P = net ? "" : find_prefix(st), LP = net ? "blocks." : P + "layers.";
  if (net) {  // (its fp8 matrices have a scale each)
    std::vector<std::string> to;
    for (auto& [n, t] : st.all())
      if (const std::string e = ".weight.fp8_scale"; n.size() > e.size() && n.compare(n.size() - e.size(), e.size(), e) == 0) to.push_back(n.substr(0, n.size() - e.size()));
    for (auto& n : to) st.alias(n + ".weight_scale", n + ".weight.fp8_scale");
  }
  const WConv keep{WT::BF16};
  if (!net) lora_.load(st, lora_names());
  nf4_forms(st);
  if (net) {
    D_ = (int)st.info("input.weight").shape[0];
  } else {
    const TInfo& e = st.info(P + "embed_image_indicator.weight");
    if (e.shape.size() != 2 || e.shape[0] != 2) FAIL("%s: unexpected embed_image_indicator", path.c_str());
    D_ = (int)e.shape[1];
  }
  const int hd = (int)st.info(LP + "0.attention.norm_q.weight").numel();
  if (hd != HD || D_ % HD) FAIL("%s: head dim %d (dim %d), Ideogram 4.6 has %d", path.c_str(), hd, D_, HD);
  H_ = D_ / HD;
  TF_ = net ? 0 : (int)st.info(P + "llm_cond_norm.weight").numel();
  L_ = 0;
  while (st.has(LP + strf("%d.attention_norm1.weight", L_))) L_++;
  if (L_ == 0) FAIL("%s: no Ideogram blocks", path.c_str());
  WConv conv = conv_in;  // with the activation type the blocks run unless a job chooses one (native_act), for the weights' layout
  if (!conv.act && loaded_type(st, LP + "0.feed_forward.w1", conv) == WT::FP8) conv.act = WT::BF16;
  if (net) {
    // (129 columns: with zeros to 192, whole steps of the assembly GEMM)
    const std::vector<float> w = st.to_f32("input.weight");
    std::vector<uint16_t> h((size_t)D_ * 192, 0);
    for (int n = 0; n < D_; n++) for (int k = 0; k < CNET; k++) h[(size_t)n * 192 + k] = f2bf(w[(size_t)n * CNET + k]);
    in_proj = frag_linear(h, WT::BF16, D_, 192);
    in_proj.bias = load_vec_f32(st, "input.bias");
  } else {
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
  }
  {  // every block's adaln_modulation, stacked: one GEMV per timestep
    std::vector<std::string> names;
    for (int i = 0; i < L_; i++) names.push_back(LP + strf("%d.adaln_modulation", i));
    ada = load_linear_placed(st, names, keep, true, {});
    if (ada.N != L_ * 4 * D_ || ada.K != ADA) FAIL("%s: unexpected block modulation", path.c_str());
  }
  const bool fused = has_linear(st, LP + "0.attention.qkv");
  RowPlace qkv, glu, pad;
  qkv.use = sched::WeightUse::DitQkv;
  glu.kind = RowPlace::Swiglu;
  pad.pad = true;
  auto specs_of = [&](int i) -> std::vector<LinearSpec> {
    const std::string b = LP + strf("%d.", i);
    std::vector<LinearSpec> s;
    if (fused) s.push_back({{b + "attention.qkv"}, false, qkv});
    else s.push_back({{b + "attention.to_q", b + "attention.to_k", b + "attention.to_v"}, false, qkv});
    s.push_back({{has_linear(st, b + "attention.o") ? b + "attention.o" : b + "attention.to_out.0"}, false, {}});
    s.push_back({{b + "feed_forward.w1", b + "feed_forward.w3"}, false, glu});
    s.push_back({{b + "feed_forward.w2"}, false, pad});
    if (net) s.push_back({{strf("outputs.%d", i)}, false, {}});  // (its bias falls out of the difference)
    return s;
  };
  // ---- how many blocks fit next to `reserve` ----
  std::vector<size_t> per = block_bytes(st, LP, L_, conv, "adaln_modulation");
  for (int i = 0; net && i < L_; i++) per[i] += (size_t)D_ * D_ * kern::dt_bits(loaded_type(st, strf("outputs.%d", i), conv.at(i))) / 8;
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
      if (net) lins.back().push_back(&blocks[i].head);
    }
    const WConv laid = settled(st, specs[0][2].names[0], conv);
    stack_.begin(std::make_shared<LinearBlockSource>(stp, laid, std::move(specs), std::move(lins)),
                 datapath::UnitStack::plan(per, fit), true);
  }

  n1h_.clear(); n2h_.clear(); n3h_.clear(); n4h_.clear();
  UploadBatch batch;
  {
    UploadBatch::Use use(batch);
    for (int i = 0; i < L_; i++) {
      const std::string b = LP + strf("%d.", i);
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
      stack_.here(i);
      gg_calibrate(*gg_scope.tune, {&blocks[i].qkv, &blocks[i].out, &blocks[i].gate_up, &blocks[i].down}, path);
      break;
    }
  stack_.finish();
  bytes_ = 0;
  for (auto* l : {&in_proj, &ref_proj, &txt_proj, &t_in, &t_out, &ada_proj, &fin_lin, &fin_mod, &ada}) bytes_ += l->bytes();
  for (auto& B : blocks) bytes_ += B.qkv.bytes() + B.out.bytes() + B.gate_up.bytes() + B.down.bytes() + B.head.bytes();
  bytes_ += stack_.slot_bytes();
  conv_ = conv;
  path_ = path;
  loaded_ = true;
  mods_.clear();
  const Linear& g = blocks[0].gate_up;
  LOGI("Ideogram %s loaded from %s: %d blocks (%d x %d heads of %d) %s%s, %.2f GiB on GPU, %d/%d blocks streamed, %.0f ms",
       net ? "net" : "DiT", path.c_str(), L_, D_, H_, HD, kern::dt_name(g.wt), g.group ? strf("+rot%d", g.group).c_str() : "", bytes_ / 1073741824.0,
       stack_.n_streamed(), L_, t.ms());
}

std::string IdeogramDiT::mode_desc() const {
  if (blocks.empty()) return "";
  const Linear& g = blocks[0].gate_up;
  return strf("W %s%s / A %s / attn bf16, %d/%d blocks streamed", weight_name(g).c_str(),
              g.group ? strf("+rot%d", g.group).c_str() : "", act_.ran(g.wt).c_str(), stack_.n_streamed(), L_);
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
  lora_.unload();
  loaded_ = false;
  path_.clear();
  bytes_ = 0;
}

// ---------------- LoRA ----------------
namespace {

std::string official_module(std::string k) {
  static const std::pair<std::regex, const char*> rx[] = {
      {std::regex(R"(^layers_(\d+)_(attention|feed_forward)_)"), "layers.$1.$2."},  // kohya: lora_unet_layers_3_attention_qkv
      {std::regex(R"(^layers_(\d+)_adaln_modulation$)"), "layers.$1.adaln_modulation"},
      {std::regex(R"(\.to_out_0$)"), ".to_out.0"},
      {std::regex(R"(^t_embedding_(mlp_in|mlp_out)$)"), "t_embedding.$1"},
      {std::regex(R"(^final_layer_(linear|adaln_modulation)$)"), "final_layer.$1"},
      {std::regex(R"(\.attention\.to_out\.0$)"), ".attention.o"},
      {std::regex(R"(\.attention\.qkv\.([qkv])_slice$)"), ".attention.to_$1"}};
  for (auto& [re, to] : rx) k = std::regex_replace(k, re, to);
  return k;
}
const LoraNames& lora_names() {
  static const LoraNames n{
    [](const SafeTensors&) { return official_module; },
    [](const SafeTensors& ckpt, const std::string& module) -> std::vector<LoraRows> {
      const std::string P = find_prefix(ckpt);
      auto has = [&](const std::string& m) { return has_linear(ckpt, P + m); };
      if (has(module)) return {{P + module}};
      // files in the other form than the checkpoint: stacked or split
      const size_t at = module.rfind('.');
      const std::string b = module.substr(0, at + 1), w = module.substr(at + 1);
      if (w == "o" && has(b + "to_out.0")) return {{P + b + "to_out.0"}};
      static const char* parts[3] = {"to_q", "to_k", "to_v"};
      const int D = (int)ckpt.info(P + "embed_image_indicator.weight").shape[1];
      for (int i = 0; i < 3; i++)
        if (w == parts[i] && has(b + "qkv")) return {{P + b + "qkv", i * D, D, 0}};
      if (w == "qkv" && has(b + "to_q")) return {{P + b + "to_q", 0, D, 0}, {P + b + "to_k", 0, D, D}, {P + b + "to_v", 0, D, 2 * D}};
      return {};
    },
    nullptr};
  return n;
}
}  // namespace

bool IdeogramDiT::lora_needs_reload(const std::vector<LoraSpec>& loras, bool dynamic) { return lora_.needs_reload(path_, lora_names(), loras, dynamic); }

void IdeogramDiT::set_loras(const std::vector<LoraSpec>& loras, bool dynamic) {
  if (!loaded_) FAIL("DiT not loaded");
  if (lora_.is(loras, dynamic)) return;
  if (lora_needs_reload(loras, dynamic)) {
    LOGI("Ideogram DiT: other LoRAs in its weights, reloading %s", path_.c_str());
    const std::string p = path_;
    const WConv c = conv_;
    const size_t r = reserve_;
    unload();
    lora_.expect(loras);
    load(p, c, r);
  }
  const std::map<std::string, Linear*> smalls = {{"input_proj", &in_proj}, {"ref_latent_proj", &ref_proj}, {"llm_cond_proj", &txt_proj}, {"t_embedding.mlp_in", &t_in},
                                                 {"t_embedding.mlp_out", &t_out}, {"adaln_proj", &ada_proj}, {"final_layer.linear", &fin_lin},
                                                 {"final_layer.adaln_modulation", &fin_mod}};
  for (auto& B : blocks) { B.qkv.loras.clear(); B.out.loras.clear(); B.gate_up.loras.clear(); B.down.loras.clear(); }
  for (auto& [n, l] : smalls) l->loras.clear();
  ada.loras.clear();
  mods_.clear();
  Timer tm;
  LoraHooks on;
  on.place = [&](const std::string& mod, LoraPlace& t) {
    static const std::regex re(R"(^layers\.(\d+)\.(?:(?:attention|feed_forward)\.(qkv|to_q|to_k|to_v|o|w1|w2|w3)|(adaln_modulation))$)");
    if (auto it = smalls.find(mod); it != smalls.end()) {
      t.lin = it->second;
      return true;
    }
    std::smatch m;
    if (!std::regex_match(mod, m, re)) return false;
    const int b = std::stoi(m[1]);
    if (b >= L_) return false;
    if (m[3].matched) {
      t.lin = &ada, t.row0 = b * 4 * D_, t.rows = 4 * D_;
      return true;
    }
    const std::string w = m[2];
    Block& B = blocks[b];
    t.stack = &stack_, t.unit = b;
    if (w == "o") t.lin = &B.out, t.part = 1;
    else if (w == "w2") t.lin = &B.down, t.part = 3;
    else if (w[0] == 'w') t.lin = &B.gate_up, t.part = 2, t.row0 = w == "w1" ? 0 : F_, t.rows = F_, t.glu = true;
    else {
      t.lin = &B.qkv, t.part = 0;
      if (w != "qkv") t.row0 = w == "to_q" ? 0 : w == "to_k" ? D_ : 2 * D_, t.rows = D_;
    }
    return true;
  };
  const LoraDone done = lora_.apply(path_, lora_names(), loras, dynamic, on);
  if (!lora_.specs().empty())
    LOGI("LoRA: %d modules merged into %s weights, %d as runtime branch%s, %.0f ms", done.merged, kern::dt_name(weight_type()), done.branches,
         dynamic ? " (per-request strengths)" : "", tm.ms());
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
  Mod m;  // (kept once it is whole: a pass that ran out of memory starts over)
  modulation(t, m, st);
  return mods_[key] = std::move(m);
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
  const std::vector<float> fm = run_lin(fin_mod, ain2, D);
  std::vector<float> af(D);
  for (int k = 0; k < D; k++) af[k] = bf16r(1.f + bf16r(fm[k]));
  m.af = upload(af, false);
  block_mods(ain, m);
}
void IdeogramDiT::block_mods(const std::vector<uint16_t>& in, Mod& m) {
  const int D = D_;
  DBuf din = upload(in), dout((size_t)ada.N * 4);
  kern::GemmOut o;
  o.mode = kern::OutMode::StoreF32; o.out = dout.get(); o.ldo = ada.N;
  small_fwd(ada, din.as<bf16_t>(), ada.K, 1, o);
  const std::vector<float> mod = download<float>(dout.get(), ada.N);
  std::vector<float> a1((size_t)L_ * D), g1((size_t)L_ * D), a2((size_t)L_ * D), g2((size_t)L_ * D);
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
  m.a1 = upload(a1, false); m.g1 = upload(g1, false); m.a2 = upload(a2, false); m.g2 = upload(g2, false);
  m.in = in;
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
// Each part is a chunk of a stacked pass laid out alone (segs / items / RoPE rows relative to its x). Every block runs
// on all parts before the next (its weights acquired once).
void IdeogramDiT::run_blocks(const std::vector<Part>& parts, int l0, int l1, const std::function<void(int)>& after) {
  if (l1 < 0) l1 = L_;
  QAct qa;
  const int D = D_, H = H_, F = F_;
  int64_t hld = 0;
  for (const Block& b : blocks) hld = std::max(hld, act_ld(b.down, WT::BF16));
  int Mx = 0;
  bool multi = false;
  for (auto& p : parts) {
    Mx = std::max(Mx, p.M);
    multi |= p.items->size() > 1;
  }
  // KORAT_QKV_FUSE=0: projection, norm + RoPE and the V transpose as separate kernels (same bits);
  // KORAT_RESID_FUSE=0: the gated residual add and the next norm + quantisation likewise
  static const bool fuse_env = !getenv("KORAT_QKV_FUSE") || atoi(getenv("KORAT_QKV_FUSE")) != 0;
  static const bool resid_env = !getenv("KORAT_RESID_FUSE") || atoi(getenv("KORAT_RESID_FUSE")) != 0;
  // NVIDIA's attention reads q, k and v as matrices of their own: the norm writes the first two there, a copy the third
  const bool apart = device::nvidia();
  DBuf sep(apart ? (size_t)Mx * 3 * D * 2 : 0);
  DBuf qkv, o(act_in_bytes(Mx, D)), h(act_in_bytes(Mx, hld)), y((size_t)Mx * D * 4);
  DBuf lscratch;
  if (multi) o.zero();
  // attention per item; where the plan takes the head-dim-256 ring (bit-identical to the plain kernel), the q / k norm
  // writes that item's K straight into the ring's tiled copy (one copy per item of a part, reused by every block and
  // every part: a part's attention reads them before the next part's norm writes them). Fused: the projection itself
  // writes Q (rows of D) and the tiled K and V^T; qkv then holds Q alone
  auto attn_args = [&](const AttItem& it, bool fused, kern::Layout fo = kern::Layout::Rows) {
    const int64_t ld = fused ? D : 3 * D;
    const bf16_t* base = qkv.as<bf16_t>() + (size_t)it.r0 * ld;
    kern::AttnArgs at;
    at.q = base; at.q_ts = ld; at.q_hs = HD;
    at.ka = base + D; at.va = base + 2 * D; at.a_ts = 3 * D; at.a_hs = HD; at.lenA = it.n;
    if (apart) {
      at.q = sep.as<bf16_t>() + (size_t)it.r0 * D; at.ka = at.q + (size_t)Mx * D; at.va = at.ka + (size_t)Mx * D;
      at.q_ts = at.a_ts = D;
    }
    at.kb = at.ka; at.vb = at.va; at.b_ts = at.a_ts; at.b_hs = HD; at.lenB = 0;
    attn_out(at, o, D, HD, it.r0, fo);
    at.Mq = it.n; at.heads = H; at.heads_per_kv = 1; at.d = HD; at.scale = 1.f / sqrtf((float)HD);
    return at;
  };
  std::vector<std::vector<int>> ring(parts.size());
  std::vector<std::vector<size_t>> toff(parts.size());
  std::vector<size_t> pbytes(parts.size(), 0);
  size_t tbytes = 0;
  bool fuse = fuse_env;
  for (size_t p = 0; p < parts.size(); p++) {
    const std::vector<AttItem>& items = *parts[p].items;
    ring[p].assign(items.size(), -1);
    toff[p].assign(items.size(), 0);
    for (size_t i = 0; i < items.size(); i++) {
      const kern::AttnArgs at = attn_args(items[i], false);
      ring[p][i] = rt::attention_ring_ktiled(at);
      fuse &= ring[p][i] >= 0;
      if (ring[p][i] >= 0) toff[p][i] = pbytes[p], pbytes[p] += kern::attention_ring_scratch(at);
    }
    tbytes = std::max(tbytes, pbytes[p]);
  }
  DBuf tiles(tbytes);
  const bool one = parts.size() == 1;
  bool ready = false;  // qa holds this block's QKV activations already (one part: the block before made them)
  for (int l = l0; l < l1; l++) {
    acquire(l);
    const Block& B = blocks[l];
    for (size_t p = 0; p < parts.size(); p++) {
      const Part& P = parts[p];
      std::optional<LoraRun::Use> use;
      if (P.set_run) use.emplace(P.run);
      const int M = P.M;
      float* xp = P.x;
      const std::vector<Seg>& segs = *P.segs;
      const std::vector<AttItem>& items = *P.items;
      const float* cs = P.cs;
      std::vector<int> starts;
      for (auto& it : items) starts.push_back(it.r0);
      auto lora = [&](const Linear& lin) { return lora_extra(lin, qa.xbp, qa.ldb, M, lscratch); };
      const bool lq = B.qkv.lora_active(), lo = B.out.lora_active(), lg = B.gate_up.lora_active(), ld = B.down.lora_active();
      const kern::Layout fo = act_in_layout(B.out, act_[l], WT::BF16, lo);  // the attention output, read by B.out as it lies
      // --- attention ---
      if (!ready) {
        g_prof.begin("norm_quant");
        {
          QuantBatch qb;
          for (auto& s : segs)
            quant_act_seg(qa, xp, D, M, D, s.r0, s.n, kern::Pro::RMSNormW, s.m->a1.as<float>() + (size_t)l * D, nullptr, 1e-5f,
                          B.qkv, act_[l], lq);
        }
        g_prof.end();
      }
      ready = false;
      kern::GemmOut go;
      const GemmExtra exq = lora(B.qkv);
      bool fused = fuse;
      for (auto& it : items) fused = fused && qkv_gemm_fuses(B.qkv, qa, it.n, exq);
      if (const size_t qb = (size_t)Mx * (fused ? 1 : 3) * D * 2; qkv.size() < qb) qkv = DBuf(qb);
      g_prof.begin("gemm_qkv");
      if (fused) {
        const std::vector<RowRun> runs = lora_runs(B.qkv, starts, M);
        size_t ri = 0;
        for (size_t i = 0; i < items.size(); i++) {  // per item: its keys count from its first row in the tiled copy
          while (ri + 1 < runs.size() && items[i].r0 >= runs[ri].r0 + runs[ri].n) ri++;
          kern::QKVEpi e;
          e.H = H; e.hd = HD; e.qw = B.qn.as<float>(); e.kw = B.kn.as<float>(); e.eps = 1e-5f; e.cs = cs;
          e.q = qkv.as<bf16_t>(); e.ldq = D;
          e.tiles = tiles.as<uint8_t>() + toff[p][i]; e.nt = (items[i].n + kern::RING256_BK - 1) / kern::RING256_BK;
          linear_qkv_rows(B.qkv, qa, items[i].r0, items[i].n, e, runs[ri].lora ? exq : GemmExtra{});
        }
      } else {
        const GemmExtra& ex = exq;
        for (auto& rr : lora_runs(B.qkv, starts, M)) {
          go.out = qkv.as<bf16_t>() + (size_t)rr.r0 * 3 * D; go.ldo = 3 * D; go.mode = kern::OutMode::StoreBF16;
          linear_rows(B.qkv, qa, rr.r0, rr.n, go, rr.lora ? ex : GemmExtra{}, !rr.lora);
        }
      }
      g_prof.end();
      if (!fused) {  // in place in the qkv rows (each wave reads its whole head before writing it)
        g_prof.begin("qk_norm_rope");
        kern::QKNormArgs qn;
        qn.q_in = qkv.as<bf16_t>(); qn.ldq_in = 3 * D; qn.q_hs_in = HD;
        qn.k_in = qkv.as<bf16_t>() + D; qn.ldk_in = 3 * D;
        qn.M = M; qn.Hq = H; qn.Hk = H; qn.D = HD; qn.rot = HD;
        qn.qw = B.qn.as<float>(); qn.kw = B.kn.as<float>(); qn.eps = 1e-5f; qn.cs = cs;
        qn.q = qkv.as<bf16_t>(); qn.ldq = 3 * D; qn.k = qkv.as<bf16_t>() + D; qn.ldk = 3 * D;
        if (apart) {
          qn.q = sep.as<bf16_t>(); qn.k = qn.q + (size_t)Mx * D; qn.ldq = qn.ldk = D;
          HIP_CHECK(hipMemcpy2DAsync(qn.k + (size_t)Mx * D, (size_t)D * 2, qkv.as<bf16_t>() + 2 * D, (size_t)3 * D * 2, (size_t)D * 2, M, hipMemcpyDeviceToDevice, st_main()));
        }
        if (!pbytes[p]) kern::qk_norm_rope(qn, st_main());
        else
          for (size_t i = 0; i < items.size(); i++) {  // per item: K into its tiled copy (the padding rows are not read)
            kern::QKNormArgs qi = qn;
            const size_t ro = (size_t)items[i].r0 * 3 * D;
            qi.M = items[i].n; qi.q_in += ro; qi.k_in += ro; qi.q += ro; qi.k += ro; qi.cs += (size_t)items[i].r0 * HD;
            if (ring[p][i] >= 0)
              qi.k_tiles = tiles.as<uint8_t>() + toff[p][i], qi.k_nt = (items[i].n + kern::RING256_BK - 1) / kern::RING256_BK;
            kern::qk_norm_rope(qi, st_main());
          }
        g_prof.end();
      }
      g_prof.begin("attention");
      for (size_t i = 0; i < items.size(); i++) {
        const kern::AttnArgs at = attn_args(items[i], fused, fo);
        if (fused) rt::attention_tiled(at, tiles.as<uint8_t>() + toff[p][i], ring[p][i], st_main());
        else if (ring[p][i] >= 0) rt::attention_ktiled(at, tiles.as<uint8_t>() + toff[p][i], ring[p][i], st_main());
        else rt::attention(at, st_main());
      }
      g_prof.end();
      g_prof.begin("norm_quant");
      quant_act(qa, o.get(), D, M, D, kern::Pro::BF16, nullptr, 0.f, B.out, act_[l], lo, fo);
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
      // x += g * rmsnorm(y), then the activations of `next` from the new x (w: its norm's modulation)
      auto resid_quant = [&](DBuf Mod::*g, const Linear& next, DBuf Mod::*w, int lw, bool keep) {
        if (resid_env) {
          g_prof.begin("post_norm_quant");
          {
            QuantBatch qb;
            for (auto& s : segs)
              quant_act_resid(qa, xp, D, y.as<float>(), D, (s.m->*g).as<float>() + (size_t)l * D, 1e-5f, M, D, s.r0, s.n,
                              (s.m->*w).as<float>() + (size_t)lw * D, 1e-5f, next, act_[lw], keep);
          }
          g_prof.end();
          return;
        }
        g_prof.begin("post_norm");
        for (auto& s : segs)
          kern::resid_rms_gate(xp + (size_t)s.r0 * D, D, y.as<float>() + (size_t)s.r0 * D, D, s.n, D,
                               (s.m->*g).as<float>() + (size_t)l * D, 1e-5f, st_main());
        g_prof.end();
        g_prof.begin("norm_quant");
        {
          QuantBatch qb;
          for (auto& s : segs)
            quant_act_seg(qa, xp, D, M, D, s.r0, s.n, kern::Pro::RMSNormW, (s.m->*w).as<float>() + (size_t)lw * D, nullptr,
                          1e-5f, next, act_[lw], keep);
        }
        g_prof.end();
      };
      // --- MLP ---
      resid_quant(&Mod::g1, B.gate_up, &Mod::a2, l, lg);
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
        for (auto& rr : lora_runs(B.down, starts, M)) {
          go.out = y.as<float>() + (size_t)rr.r0 * D; go.ldo = D; go.mode = kern::OutMode::StoreF32;
          linear_rows(B.down, qa, rr.r0, rr.n, go, rr.lora ? ex : GemmExtra{}, !rr.lora);
        }
      }
      g_prof.end();
      if (one && l + 1 < l1) {  // the next block's QKV activations (its weights need not be resident yet)
        resid_quant(&Mod::g2, blocks[l + 1].qkv, &Mod::a1, l + 1, blocks[l + 1].qkv.lora_active());
        ready = true;
      } else {
        g_prof.begin("post_norm");
        for (auto& s : segs)
          kern::resid_rms_gate(xp + (size_t)s.r0 * D, D, y.as<float>() + (size_t)s.r0 * D, D, s.n, D,
                               s.m->g2.as<float>() + (size_t)l * D, 1e-5f, st_main());
        g_prof.end();
      }
    }
    if (after) after(l);
    release(l);
    static const char* dd =
        getenv("KORAT_DUMP_LAYERS") && !strcmp(getenv("KORAT_DUMP_LAYERS"), "0") ? nullptr : getenv("KORAT_DUMP_DIR");
    if (dd && parts.size() == 1) {
      auto hx = download<float>(parts[0].x, (size_t)parts[0].M * D);
      FILE* fp = fopen(strf("%s/ideo_x_l%d.f32", dd, l).c_str(), "wb");
      fwrite(hx.data(), 4, hx.size(), fp);
      fclose(fp);
    }
  }
}

void IdeogramDiT::start_net(Side& s, const IdeoNet& n, const IdeoCond& c, const Mod& m, float* x, int rows) {
  if (!n.net || !n.net->loaded() || n.net->blocks[0].head.N != n.net->D_) FAIL("a guide without its net");
  IdeogramDiT& net = *n.net;
  if (net.D_ != D_ || net.L_ != L_) FAIL("%s is for %d blocks of width %d, the model has %d of %d", net.path_.c_str(), net.L_, net.D_, L_, D_);
  const int D = D_;
  s.m = &net; s.T = c.T; s.n1 = (rows + 15) / 16 * 16; s.strength = n.strength; s.to = x;
  const int M = s.n1 + rows;
  s.x = DBuf((size_t)M * D * 4); s.cs = DBuf((size_t)M * HD * 4);
  s.x.zero(); s.cs.zero();
  for (int k = 0; k < 2; k++) {
    HIP_CHECK(hipMemcpyAsync(s.x.as<float>() + (size_t)k * s.n1 * D, x, (size_t)rows * D * 4, hipMemcpyDeviceToDevice, st_main()));
    HIP_CHECK(hipMemcpyAsync(s.cs.as<float>() + (size_t)k * s.n1 * HD, c.cs.get(), (size_t)rows * HD * 4, hipMemcpyDeviceToDevice, st_main()));
    s.items.push_back({k * s.n1, rows});
  }
  {
    const std::vector<float> g = download<float>(n.guide, (size_t)c.T * CNET);
    std::vector<uint16_t> h((size_t)c.T * net.in_proj.K, 0);
    for (int t = 0; t < c.T; t++) for (int k = 0; k < CNET; k++) h[(size_t)t * net.in_proj.K + k] = f2bf(g[(size_t)t * CNET + k]);
    DBuf d = upload(h);
    kern::GemmOut o;
    o.out = s.x.get(); o.ldo = D; o.mode = kern::OutMode::AddF32; o.bias = net.in_proj.bias.as<float>();
    small_fwd(net.in_proj, d.as<bf16_t>(), net.in_proj.K, c.T, o);
    kern::add_row_vec(s.x.as<float>() + (size_t)s.n1 * D, D, c.T, D, net.in_proj.bias.as<float>(), st_main());
  }
  const std::string key((const char*)m.in.data(), m.in.size() * 2);
  if (net.mods_.size() > 32) net.mods_.clear();
  auto it = net.mods_.find(key);
  if (it == net.mods_.end()) {
    it = net.mods_.emplace(key, Mod{}).first;
    net.block_mods(m.in, it->second);
  }
  s.segs.push_back({0, M, &it->second, 0});
  s.parts.push_back({s.x.as<float>(), M, &s.segs, s.cs.as<float>(), &s.items, nullptr, true});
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
  std::vector<int> nreal(nI);
  for (int i = 0; i < nI; i++) nreal[i] = item_rows(*items[i].c);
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
      o.dcs = DBuf((size_t)o.M * CSW * 4);
      o.dcs.zero();
      o.cs = o.dcs.as<float>();
    } else {
      o.cs = items[idx[0]].c->cs.as<float>();
    }
    for (int k = 0; k < n; k++) {
      const int i = idx[k];
      const IdeoCond& c = *items[i].c;
      // consecutive items at one timestep with the same LoRA strengths share a segment (one launch of each op)
      if (k > 0 && o.segs.back().m == mods[i] && st[i] == st[idx[k - 1]]) o.segs.back().n += o.nalloc[k];
      else o.segs.push_back({o.r0[k], o.nalloc[k], mods[i], k});
      if (n > 1)
        HIP_CHECK(hipMemcpyAsync(o.dcs.as<float>() + (size_t)o.r0[k] * CSW, c.cs.get(), (size_t)nreal[i] * CSW * 4,
                                 hipMemcpyDeviceToDevice, st_main()));
      o.att.push_back({o.r0[k], nreal[i]});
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
  for (int i = 0; i < nI; i++) cr[i] = {items[i].cache, items[i].cache_pass, r0[i], nreal[i], 0, items[i].c->T};
  std::vector<Side> sides;
  for (int i = 0; i < nI; i++)
    if (items[i].net && items[i].net->strength != 0.f) sides.emplace_back();
  if (sides.empty()) {
    run_cached(x, D, L_, cr, runner);
  } else {
    size_t k = 0;
    for (int i = 0; i < nI; i++)
      if (items[i].net && items[i].net->strength != 0.f) start_net(sides[k++], *items[i].net, *items[i].c, *mods[i], x.as<float>() + (size_t)r0[i] * D, nreal[i]);
    for (int l = 0; l < L_; l++) {
      for (Side& s : sides)
        s.m->run_blocks(s.parts, l, l + 1, [&](int) {
          const Linear& head = s.m->blocks[l].head;
          DBuf d((size_t)s.T * D * 4), b((size_t)s.T * D * 2);
          HIP_CHECK(hipMemcpyAsync(d.get(), s.x.as<float>() + (size_t)s.n1 * D, (size_t)s.T * D * 4, hipMemcpyDeviceToDevice, st_main()));
          kern::axpby(s.x.as<float>(), s.strength, d.as<float>(), -s.strength, (int64_t)s.T * D, st_main());
          kern::f32_to_bf16(d.as<float>(), b.as<bf16_t>(), (int64_t)s.T * D, st_main());
          QAct qa;
          quant_act(qa, b.as<bf16_t>(), D, s.T, D, kern::Pro::BF16, nullptr, 0.f, head, s.m->act_[l]);
          kern::GemmOut o;
          o.out = s.to; o.ldo = D; o.mode = kern::OutMode::AddF32;
          linear(head, qa, o);
        });
      runner(l, l + 1, nullptr);
    }
  }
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
