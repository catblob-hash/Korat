#include "arch/wan.h"
#include "models/anima_dit.h"
#include "models/frag_linear.h"
#include "models/stored_forms.h"
#include "arch/regions.h"
#include "arch/vision.h"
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
#include <tuple>

namespace korat {

static bool has_lin(const SafeTensors& st, const std::string& p) {
  return st.has(p + ".weight") || st.has(p + "._weight_qdata");
}

static std::string find_prefix(const SafeTensors& st) {
  for (const char* p : {"net.", "model.diffusion_model.", "diffusion_model.", ""})
    if (st.has(std::string(p) + "llm_adapter.embed.weight") && has_lin(st, std::string(p) + "blocks.0.mlp.layer1")) return p;
  FAIL("%s does not look like an Anima transformer", st.path().c_str());
}

bool AnimaDiT::is_anima(const SafeTensors& st) {
  for (const char* p : {"net.", "model.diffusion_model.", "diffusion_model.", ""})
    if (st.has(std::string(p) + "llm_adapter.embed.weight") && has_lin(st, std::string(p) + "blocks.0.mlp.layer1")) return true;
  return false;
}

static int out_rows(const SafeTensors& st, const std::string& p) { return linear_nk(st, p).first; }

// ---------------- load ----------------
namespace { LoraNames anima_names(int L); }
void AnimaDiT::load(const std::string& path, const WConv& conv, size_t reserve) {
  if (loaded_ && path == path_ && conv == conv_) return;
  unload();
  GgTuneScope gg_scope;  // the GGUF linears of this model share one throughput-path threshold
  reserve_ = reserve;
  Timer t;
  auto stp = std::make_shared<SafeTensors>(path);  // shared with the block stack (re-reads)
  SafeTensors& st = *stp;
  const std::string P = find_prefix(st);
  const WConv keep{WT::BF16};
  L_ = 0;
  while (has_lin(st, P + strf("blocks.%d.mlp.layer1", L_))) L_++;
  lora_.load(st, anima_names(L_));
  nf4_forms(st);

  // ---- input projection without the padding-mask channel (columns 64..67: the mask input is always zero) ----
  {
    const std::string xn = P + "x_embedder.proj.1.weight";
    const TInfo& ti = st.info(xn);
    if (ti.shape.size() != 2 || ti.shape[1] != CIN + 4) FAIL("%s: unexpected x_embedder shape", path.c_str());
    D_ = (int)ti.shape[0];
    std::vector<float> w;
    if (st.adapters(P + "x_embedder.proj.1")) {  // (changed by a LoRA)
      const Linear all = load_linear(st, P + "x_embedder.proj.1", keep, false);
      sync();
      for (uint16_t v : download<uint16_t>(all.w.get(), (size_t)all.N * all.K)) w.push_back(bf2f(v));
    } else {
      w = st.to_f32(xn);
    }
    const bool f16 = ti.dt == DT::F16;  // 16-bit weights keep their type; others (fp32, quantised) go to bf16
    std::vector<uint16_t> h((size_t)D_ * CIN);
    for (int n = 0; n < D_; n++)
      for (int k = 0; k < CIN; k++) {
        const float v = w[(size_t)n * (CIN + 4) + k];
        h[(size_t)n * CIN + k] = f16 ? f2half(v) : f2bf(v);
      }
    x_emb = frag_linear(h, f16 ? WT::F16 : WT::BF16, D_, CIN);
  }
  t1 = load_linear(st, P + "t_embedder.1.linear_1", keep);
  t2 = load_linear(st, P + "t_embedder.1.linear_2", keep);
  fa1 = load_linear(st, P + "final_layer.adaln_modulation.1", keep);
  fa2 = load_linear(st, P + "final_layer.adaln_modulation.2", keep);
  // output rows (dy, dx, c) -> (c, dy, dx)
  fin_src_.assign(CIN, 0);
  for (int c = 0; c < 16; c++)
    for (int q = 0; q < 4; q++) fin_src_[c * 4 + q] = q * 16 + c;
  fin = load_linear_placed(st, {P + "final_layer.linear"}, keep, true, place_gather(fin_src_));
  tnorm_ = st.to_f32(P + "t_embedding_norm.weight");
  ADA_ = fa1.N;
  if (D_ % HD || t1.K != D_ || t1.N != D_ || t2.N != 3 * D_ || fin.N != CIN || fin.K != D_ || fa2.N != 2 * D_ ||
      (int)tnorm_.size() != D_)
    FAIL("%s: unexpected Anima dimensions", path.c_str());
  H_ = D_ / HD;

  // ---- LLM adapter (16-bit as shipped) ----
  const std::string A = P + "llm_adapter.";
  if (st.has(A + "in_proj.weight")) FAIL("%s: an LLM adapter with an input projection is not supported", path.c_str());
  {
    const TInfo& e = st.info(A + "embed.weight");
    VOCAB_ = (int)e.shape[0];
    AD_ = (int)e.shape[1];
    const std::vector<float> ef = st.to_f32(A + "embed.weight");
    embed_.resize(ef.size());
    for (size_t i = 0; i < ef.size(); i++) embed_[i] = f2bf(ef[i]);  // the adapter runs in bf16 (ComfyUI: model dtype)
  }
  ablocks.clear();
  for (int i = 0; st.has(A + strf("blocks.%d.norm_cross_attn.weight", i)); i++) {
    const std::string b = A + strf("blocks.%d.", i);
    if (!st.has(b + "norm_self_attn.weight")) FAIL("%s: an LLM adapter without self-attention is not supported", path.c_str());
    ABlock B;
    B.sqkv = load_linear_placed(st, {b + "self_attn.q_proj", b + "self_attn.k_proj", b + "self_attn.v_proj"}, keep, false, {});
    B.so = load_linear(st, b + "self_attn.o_proj", keep, false);
    B.cq = load_linear(st, b + "cross_attn.q_proj", keep, false);
    B.ckv = load_linear_placed(st, {b + "cross_attn.k_proj", b + "cross_attn.v_proj"}, keep, false, {});
    B.co = load_linear(st, b + "cross_attn.o_proj", keep, false);
    B.m1 = load_linear(st, b + "mlp.0", keep, true);
    B.m2 = load_linear(st, b + "mlp.2", keep, true);
    B.n1 = load_vec_f32(st, b + "norm_self_attn.weight");
    B.n2 = load_vec_f32(st, b + "norm_cross_attn.weight");
    B.n3 = load_vec_f32(st, b + "norm_mlp.weight");
    B.sqn = load_vec_f32(st, b + "self_attn.q_norm.weight");
    B.skn = load_vec_f32(st, b + "self_attn.k_norm.weight");
    B.cqn = load_vec_f32(st, b + "cross_attn.q_norm.weight");
    B.ckn = load_vec_f32(st, b + "cross_attn.k_norm.weight");
    ablocks.push_back(std::move(B));
  }
  if (ablocks.empty()) FAIL("%s: no LLM adapter blocks", path.c_str());
  {
    const int ahd = (int)st.info(A + "blocks.0.self_attn.q_norm.weight").shape[0];
    if (ahd != AHD || AD_ % AHD) FAIL("%s: adapter head dim %d (expected %d)", path.c_str(), ahd, AHD);
    AH_ = AD_ / AHD;
    SD_ = ablocks[0].ckv.K;
    AF_ = ablocks[0].m1.N;
    if (ablocks[0].sqkv.N != 3 * AD_ || ablocks[0].ckv.N != 2 * AD_) FAIL("%s: unexpected adapter shapes", path.c_str());
  }
  a_out = load_linear(st, A + "out_proj", keep, true);
  a_norm = load_vec_f32(st, A + "norm.weight");
  conn_.unload(), conn_path_.clear();
  if (const std::string c = AnimaConnector::inside(st); !c.empty()) conn_.load(st, c, (int)ablocks.size(), AD_, AHD), conn_path_ = path;

  // ---- blocks ----
  if (L_ == 0) FAIL("%s: no Anima blocks", path.c_str());
  F_ = out_rows(st, P + "blocks.0.mlp.layer1");
  CD_ = linear_nk(st, P + "blocks.0.cross_attn.k_proj").second;
  if (CD_ != AD_) FAIL("%s: cross-attention input %d, adapter output %d", path.c_str(), CD_, AD_);
  if ((int)st.info(P + "blocks.0.self_attn.q_norm.weight").shape[0] != HD) FAIL("%s: head dim is not %d", path.c_str(), HD);
  RowPlace qkv, pad;
  qkv.use = sched::WeightUse::DitQkv;
  pad.pad = true;  // mlp.layer2 K = 8192: power-of-two rows
  auto specs_of = [&](int i) -> std::vector<LinearSpec> {
    const std::string b = P + strf("blocks.%d.", i);
    return {{{b + "self_attn.q_proj", b + "self_attn.k_proj", b + "self_attn.v_proj"}, false, qkv},
            {{b + "self_attn.output_proj"}, false, {}},
            {{b + "cross_attn.q_proj"}, false, {}},
            {{b + "cross_attn.k_proj", b + "cross_attn.v_proj"}, false, {}},
            {{b + "cross_attn.output_proj"}, false, {}},
            {{b + "mlp.layer1"}, false, {}},
            {{b + "mlp.layer2"}, false, pad}};
  };
  // the AdaLN modulation linears stay resident (they run once per timestep, outside the block passes)
  const std::vector<size_t> per = block_bytes(st, P + "blocks.", L_, conv, "adaln_modulation");
  sync();
  device_trim();
  datapath::UnitStack::Fit fit;
  fit.free = device_free_mem();
  fit.reserve = reserve + gg_dense_scratch(st, specs_of(0));
  fit.margin = 0;
  fit.what = "Anima DiT";
  blocks.reserve((size_t)L_ + 28);  // (a control branch's come behind; the stack knows the model's by their places)
  blocks.resize(L_);
  {
    std::vector<std::vector<LinearSpec>> specs;
    std::vector<std::vector<Linear*>> lins;
    for (int i = 0; i < L_; i++) {
      specs.push_back(specs_of(i));
      Block& B = blocks[i];
      lins.push_back({&B.qkv, &B.so, &B.cq, &B.ckv, &B.co, &B.l1, &B.l2});
    }
    size_t q = 0;  // (weight_type(): the first block with a quantised MLP)
    while (q < specs.size() && !kern::dt_quantized(loaded_type(st, specs[q][5].names[0], conv))) q++;
    const WConv laid = settled(st, specs[q % specs.size()][5].names[0], conv);
    stack_.begin(std::make_shared<LinearBlockSource>(stp, laid, std::move(specs), std::move(lins)),
                 datapath::UnitStack::plan(per, fit), true);
  }
  UploadBatch batch;
  {
    UploadBatch::Use use(batch);
    static const char* part[3] = {"self_attn", "cross_attn", "mlp"};
    for (int i = 0; i < L_; i++) {
      const std::string b = P + strf("blocks.%d.", i);
      Block& B = blocks[i];
      stack_.load(i);
      B.qn = load_vec_f32(st, b + "self_attn.q_norm.weight");
      B.kn = load_vec_f32(st, b + "self_attn.k_norm.weight");
      B.cqn = load_vec_f32(st, b + "cross_attn.q_norm.weight");
      B.ckn = load_vec_f32(st, b + "cross_attn.k_norm.weight");
      for (int p = 0; p < 3; p++)
        for (int j = 0; j < 2; j++) B.ada[p][j] = load_linear(st, b + strf("adaln_modulation_%s.%d", part[p], j + 1), keep);
    }
  }
  batch.wait();
  sync();
  for (int i = 0; i < L_; i++)  // this model's GGUF throughput-path threshold, timed on its first resident block
    if (!stack_.streamed(i)) {
      stack_.here(i);
      const Block& B = blocks[i];
      gg_calibrate(*gg_scope.tune, {&B.qkv, &B.so, &B.cq, &B.co, &B.l1, &B.l2}, path);
      break;
    }
  stack_.finish();
  bytes_ = 0;
  for (auto* l : {&x_emb, &t1, &t2, &fa1, &fa2, &fin, &a_out}) bytes_ += l->bytes();
  for (auto& B : ablocks) bytes_ += B.sqkv.bytes() + B.so.bytes() + B.cq.bytes() + B.ckv.bytes() + B.co.bytes() + B.m1.bytes() + B.m2.bytes();
  for (auto& B : blocks) {
    bytes_ += B.qkv.bytes() + B.so.bytes() + B.cq.bytes() + B.ckv.bytes() + B.co.bytes() + B.l1.bytes() + B.l2.bytes();
    for (auto& a : B.ada) bytes_ += a[0].bytes() + a[1].bytes();
  }
  bytes_ += stack_.slot_bytes();
  conv_ = conv;
  path_ = path;
  loaded_ = true;
  mods_.clear();
  const WT wt = weight_type();
  LOGI("Anima DiT loaded from %s: %d blocks (%d x %d heads, MLP %d) %s, adapter %d blocks, %.2f GiB on GPU, %d/%d blocks "
       "streamed, %.0f ms",
       path.c_str(), L_, D_, H_, F_, kern::dt_name(wt), (int)ablocks.size(), bytes_ / 1073741824.0, stack_.n_streamed(), L_, t.ms());
}

WT AnimaDiT::weight_type() const {
  for (auto& B : blocks)
    if (B.l1.quantized() || B.l1.wt == WT::GG) return B.l1.wt;
  return blocks.empty() ? WT::BF16 : blocks[0].l1.wt;
}

std::string AnimaDiT::mode_desc() const {
  if (blocks.empty()) return "";
  const WT wt = weight_type();
  int g = 0;
  for (auto& B : blocks)
    if (B.l1.wt == wt) { g = B.l1.group; break; }
  return strf("W %s%s / A %s / attn %s, %d/%d blocks streamed", kern::dt_name(wt), g ? strf("+rot%d", g).c_str() : "",
              act_.ran(wt).c_str(), attn8_ ? "int8" : "bf16", stack_.n_streamed(), L_);
}

void AnimaDiT::unload() {
  stack_.clear();
  blocks.clear();
  ablocks.clear();
  x_emb = Linear(); t1 = Linear(); t2 = Linear(); fa1 = Linear(); fa2 = Linear(); fin = Linear(); a_out = Linear();
  a_norm.reset();
  tnorm_.clear();
  fin_src_.clear();
  embed_.clear();
  embed_.shrink_to_fit();
  mods_.clear();
  branch_emb_ = Linear(), branch_before_ = Linear();
  branch_after_.clear(), branch_at_.clear(), branch_path_.clear();
  conn_.unload();
  conn_path_.clear();
  lora_.unload();
  lites_.drop();
  loaded_ = false;
  path_.clear();
  bytes_ = 0;
}

// ---------------- LoRA ----------------
namespace {
// kohya's names -> the checkpoint's
std::string kohya_module(std::string k) {
  if (k.rfind("net.", 0) == 0) k = k.substr(4);
  static const std::pair<std::regex, const char*> rx[] = {
      {std::regex(R"(^blocks_(\d+)_(self_attn|cross_attn)_(q_proj|k_proj|v_proj|output_proj)$)"), "blocks.$1.$2.$3"},
      {std::regex(R"(^blocks_(\d+)_mlp_(layer1|layer2)$)"), "blocks.$1.mlp.$2"},
      {std::regex(R"(^blocks_(\d+)_adaln_modulation_(self_attn|cross_attn|mlp)_(\d)$)"), "blocks.$1.adaln_modulation_$2.$3"},
      {std::regex(R"(^llm_adapter_blocks_(\d+)_(self_attn|cross_attn)_(q_proj|k_proj|v_proj|o_proj)$)"), "llm_adapter.blocks.$1.$2.$3"},
      {std::regex(R"(^llm_adapter_blocks_(\d+)_mlp_(\d)$)"), "llm_adapter.blocks.$1.mlp.$2"},
      {std::regex(R"(^llm_adapter_out_proj$)"), "llm_adapter.out_proj"},
      {std::regex(R"(^x_embedder_proj_1$)"), "x_embedder.proj.1"},
      {std::regex(R"(^t_embedder_1_linear_(\d)$)"), "t_embedder.1.linear_$1"},
      {std::regex(R"(^final_layer_linear$)"), "final_layer.linear"},
      {std::regex(R"(^final_layer_adaln_modulation_(\d)$)"), "final_layer.adaln_modulation.$1"},
      // diffusers' CosmosTransformer3DModel
      {std::regex(R"(^transformer_blocks[._](\d+)[._]attn1[._]to_([qkv])$)"), "blocks.$1.self_attn.$2_proj"},
      {std::regex(R"(^transformer_blocks[._](\d+)[._]attn1[._]to_out[._]0$)"), "blocks.$1.self_attn.output_proj"},
      {std::regex(R"(^transformer_blocks[._](\d+)[._]attn2[._]to_([qkv])$)"), "blocks.$1.cross_attn.$2_proj"},
      {std::regex(R"(^transformer_blocks[._](\d+)[._]attn2[._]to_out[._]0$)"), "blocks.$1.cross_attn.output_proj"},
      {std::regex(R"(^transformer_blocks[._](\d+)[._]ff[._]net[._]0[._]proj$)"), "blocks.$1.mlp.layer1"},
      {std::regex(R"(^transformer_blocks[._](\d+)[._]ff[._]net[._]2$)"), "blocks.$1.mlp.layer2"},
      {std::regex(R"(^transformer_blocks[._](\d+)[._]norm1[._]linear_([12])$)"), "blocks.$1.adaln_modulation_self_attn.$2"},
      {std::regex(R"(^transformer_blocks[._](\d+)[._]norm2[._]linear_([12])$)"), "blocks.$1.adaln_modulation_cross_attn.$2"},
      {std::regex(R"(^transformer_blocks[._](\d+)[._]norm3[._]linear_([12])$)"), "blocks.$1.adaln_modulation_mlp.$2"}};
  for (auto& [re, to] : rx)
    if (std::regex_match(k, re)) return std::regex_replace(k, re, to);
  return k;
}

// Which blocks of a grown model a smaller one's became (each growth put copies between: 2B's 28 blocks -> 2.9B's 40 -> 3.8B's 52)
std::vector<int> grown(int from, int to) {
  auto without = [](int n, std::initializer_list<int> added) {
    std::vector<int> v;
    for (int i = 0; i < n; i++)
      if (std::find(added.begin(), added.end(), i) == added.end()) v.push_back(i);
    return v;
  };
  const std::vector<int> a = without(40, {2, 5, 8, 11, 14, 17, 21, 24, 27, 30, 33, 36});   // 28 -> 40
  const std::vector<int> b = without(52, {3, 7, 11, 15, 19, 23, 27, 31, 35, 39, 43, 47});  // 40 -> 52
  if (from == 28 && to == 40) return a;
  if (from == 40 && to == 52) return b;
  if (from == 28 && to == 52) {
    std::vector<int> v;
    for (int i : a) v.push_back(b[i]);
    return v;
  }
  return {};
}

LoraNames anima_names(int L) {
  LoraNames n;
  n.module = [L](const SafeTensors& file) -> std::function<std::string(std::string)> {
    // the blocks of the model it was made for
    int most = 0;
    static const std::regex rb(R"((^|[._])(transformer_)?blocks[._](\d+)[._])");
    std::smatch m;
    for (auto& kv : file.all())
      if (kv.first.find("llm_adapter") == std::string::npos && std::regex_search(kv.first, m, rb)) most = std::max(most, std::stoi(m[3]) + 1);
    const std::vector<int> to = grown(most <= 28 ? 28 : most <= 40 ? 40 : most, L);
    if (!to.empty()) LOGI("LoRA %s: made for %d blocks, onto the %d of this model that came from them", file.path().c_str(), (int)to.size(), L);
    return [to](std::string k) {
      k = kohya_module(std::move(k));
      if (const int b = lora_block(k); b >= 0 && b < (int)to.size()) k = strf("blocks.%d", to[b]) + k.substr(k.find('.', 7));
      return k;
    };
  };
  n.at = [](const SafeTensors& ckpt, const std::string& module) -> std::vector<LoraRows> {
    const std::string l = find_prefix(ckpt) + module;
    if (!has_lin(ckpt, l)) return {};
    return {{l}};
  };
  n.own = [](const std::string& key) { return key.find("control_embedder.") != std::string::npos; };
  return n;
}
}  // namespace

bool AnimaDiT::lora_needs_reload(const std::vector<LoraSpec>& loras, bool dynamic) { return lora_.needs_reload(path_, anima_names(L_), loras, dynamic); }

void AnimaDiT::set_loras(const std::vector<LoraSpec>& loras, bool dynamic, bool keep) {
  if (!loaded_) FAIL("DiT not loaded");
  if (lora_.is(loras, dynamic, keep)) return;
  if (lora_needs_reload(loras, dynamic)) {
    LOGI("Anima DiT: other LoRAs in its weights, reloading %s", path_.c_str());
    const std::string p = path_;
    const WConv c = conv_;
    const size_t r = reserve_;
    unload();
    lora_.expect(loras);
    load(p, c, r);
  }
  std::map<std::string, Linear*> smalls = {{"x_embedder.proj.1", &x_emb}, {"t_embedder.1.linear_1", &t1}, {"t_embedder.1.linear_2", &t2}, {"final_layer.linear", &fin},
                                           {"final_layer.adaln_modulation.1", &fa1}, {"final_layer.adaln_modulation.2", &fa2}, {"llm_adapter.out_proj", &a_out}};
  for (auto& B : blocks) {
    for (Linear* l : {&B.qkv, &B.so, &B.cq, &B.ckv, &B.co, &B.l1, &B.l2}) l->loras.clear();
    for (auto& a : B.ada) a[0].loras.clear(), a[1].loras.clear();
  }
  for (auto& B : ablocks)
    for (Linear* l : {&B.sqkv, &B.so, &B.cq, &B.ckv, &B.co, &B.m1, &B.m2}) l->loras.clear();
  for (auto& [n, l] : smalls) l->loras.clear();
  mods_.clear();
  lites_.drop();
  Timer tm;
  std::vector<int> fin_dst(CIN);  // checkpoint row of the output projection -> its loaded row
  for (int r = 0; r < CIN; r++) fin_dst[fin_src_[r]] = r;
  LoraHooks on;
  on.keep = keep;
  on.place = [&](const std::string& mod, LoraPlace& t) {
    static const std::regex rb(R"(^(llm_adapter\.)?blocks\.(\d+)\.(self_attn|cross_attn)\.(q_proj|k_proj|v_proj|output_proj|o_proj)$)");
    static const std::regex rm(R"(^(llm_adapter\.)?blocks\.(\d+)\.mlp\.(layer1|layer2|0|2)$)");
    static const std::regex ra(R"(^blocks\.(\d+)\.adaln_modulation_(self_attn|cross_attn|mlp)\.([12])$)");
    if (auto it = smalls.find(mod); it != smalls.end()) {
      t.lin = it->second;
      if (t.lin == &x_emb) t.cols = CIN + 4;  // (the padding mask's four come last)
      if (t.lin == &fin) t.map = &fin_dst;
      return true;
    }
    std::smatch m;
    if (std::regex_match(mod, m, ra)) {
      const int b = std::stoi(m[1]);
      if (b >= L_) return false;
      t.lin = &blocks[b].ada[m[2] == "self_attn" ? 0 : m[2] == "cross_attn" ? 1 : 2][m[3] == "1" ? 0 : 1];
      return true;
    }
    const bool attn = std::regex_match(mod, m, rb);
    if (!attn && !std::regex_match(mod, m, rm)) return false;
    const bool ad = m[1].matched;
    const int b = std::stoi(m[2]), D = ad ? AD_ : D_;
    if (b >= (ad ? (int)ablocks.size() : L_)) return false;
    if (!attn) {
      const bool up = m[3] == "layer1" || m[3] == "0";
      t.lin = ad ? (up ? &ablocks[b].m1 : &ablocks[b].m2) : up ? &blocks[b].l1 : &blocks[b].l2;
      if (!ad) t.stack = &stack_, t.unit = b, t.part = up ? 5 : 6;
      return true;
    }
    const bool self = m[3] == "self_attn";
    const std::string w = m[4];
    Linear* l[5] = {ad ? &ablocks[b].sqkv : &blocks[b].qkv, ad ? &ablocks[b].so : &blocks[b].so, ad ? &ablocks[b].cq : &blocks[b].cq,
                    ad ? &ablocks[b].ckv : &blocks[b].ckv, ad ? &ablocks[b].co : &blocks[b].co};
    const int which = w == "output_proj" || w == "o_proj" ? (self ? 1 : 4) : self ? 0 : w == "q_proj" ? 2 : 3;
    t.lin = l[which];
    if (which == 0) t.row0 = w == "q_proj" ? 0 : w == "k_proj" ? D : 2 * D, t.rows = D;
    if (which == 3) t.row0 = w == "k_proj" ? 0 : D, t.rows = D;
    if (!ad) t.stack = &stack_, t.unit = b, t.part = which;
    return true;
  };
  const LoraDone done = lora_.apply(path_, anima_names(L_), loras, dynamic, on);
  if (!lora_.specs().empty())
    LOGI("LoRA: %d modules merged into %s weights, %d as runtime branch%s, %.0f ms", done.merged, kern::dt_name(weight_type()), done.branches,
         dynamic ? " (per-request strengths)" : "", tm.ms());
}

static std::unique_ptr<LoraRun> uniform_run(const std::vector<float>& st, int rows);
void AnimaDiT::set_lites(const std::vector<std::string>& paths, const std::vector<float>* strengths) {
  if (!loaded_) FAIL("DiT not loaded");
  const std::vector<float> st = strengths_of(strengths);
  std::string key;
  for (float s : st) key += strf("%g,", s);
  if (lites_.is(paths, key)) return;
  const auto run = uniform_run(st, 256);
  LoraRun::Use use(run.get());
  lites_.set(paths, key, D_, lora_.one_slot(), [&](const Lllite::Module& m, int blocks) -> LitePlace {
    const std::vector<int> to = grown(blocks <= 28 ? 28 : blocks <= 40 ? 40 : blocks, L_);
    const int b = to.empty() ? m.block : to.at(m.block);
    if (b >= L_) return {};
    Block& B = this->blocks[b];
    if (m.target == "self_attn.q_proj") return {&B.qkv, b, 0, D_};
    if (m.target == "self_attn.k_proj") return {&B.qkv, b, D_, D_};
    if (m.target == "self_attn.v_proj") return {&B.qkv, b, 2 * D_, D_};
    if (m.target == "cross_attn.q_proj") return {&B.cq, b, 0, D_};
    if (m.target == "mlp.layer1") return {&B.l1, b, 0, F_};
    return {};
  }, [&](int b, bool on) { on ? (void)stack_.acquire(b) : stack_.release(b); });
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

// ---------------- modulation ----------------
const AnimaDiT::Mod& AnimaDiT::mod_for(float sigma, const std::vector<float>& st) {
  std::string key = strf("%a", sigma);
  for (float v : st) key += strf(",%a", v);
  auto it = mods_.find(key);
  if (it != mods_.end()) return it->second;
  Mod m;  // (kept once it is whole: a pass that ran out of memory starts over)
  modulation(sigma, m, st);
  return mods_[key] = std::move(m);
}

void AnimaDiT::modulation(float sigma, Mod& m, const std::vector<float>& st, const std::vector<float>* mode) {
  auto run = uniform_run(st, 1);
  LoraRun::Use use(run.get());
  const int D = D_, half = D / 2, A3 = 3 * D, NB = (int)blocks.size(), NA = 3 * NB + 1;  // (a control branch's blocks behind the model's)
  // sinusoid of t = sigma (fp32 as Timesteps: exp(-ln(1e4) i / half)), cos | sin, in the model dtype
  std::vector<uint16_t> s(D);
  std::vector<float> sf(D);
  for (int i = 0; i < half; i++) {
    const float fr = expf(-9.210340371976184f * (float)i / (float)half);
    const float a = sigma * fr;
    s[i] = f2bf(cosf(a));
    s[half + i] = f2bf(sinf(a));
  }
  for (int i = 0; i < D; i++) sf[i] = bf2f(s[i]);
  // t = RMSNorm(sinusoid) (eps 1e-6), the input of every modulation as SiLU(t)
  double ss = 0;
  for (float v : sf) ss += (double)v * v;
  const float rs = (float)(1.0 / sqrt(ss / D + 1e-6));
  std::vector<uint16_t> ts(D);
  for (int k = 0; k < D; k++) {
    float v = sf[k] * rs * tnorm_[k];
    if (mode) v = bf2f(f2bf(bf2f(f2bf(v)) + (*mode)[k]));  // (two bf16 numbers, as the makers add them)
    ts[k] = f2bf(v / (1.f + expf(-v)));
  }
  DBuf sb = upload(s), tsb = upload(ts);
  // AdaLN-LoRA term: linear_2(SiLU(linear_1(sinusoid))) [3D]
  DBuf hz((size_t)D * 2), al((size_t)A3 * 4);
  kern::GemmOut o;
  o.out = hz.get(); o.ldo = D; o.mode = kern::OutMode::StoreBF16; o.act = kern::Act::Silu;
  small_fwd(t1, sb.as<bf16_t>(), D, 1, o);
  o.out = al.get(); o.ldo = A3; o.mode = kern::OutMode::StoreF32; o.act = kern::Act::None;
  small_fwd(t2, hz.as<bf16_t>(), D, 1, o);
  // every block part's Linear(D -> 256) -> Linear(256 -> 3D) on SiLU(t), the final layer's (256 -> 2D) last
  DBuf h1((size_t)NA * ADA_ * 2), mo(((size_t)3 * NB * A3 + 2 * D) * 4);
  for (int l = 0; l < NB; l++)
    for (int p = 0; p < 3; p++) {
      o.out = h1.as<bf16_t>() + (size_t)(l * 3 + p) * ADA_; o.ldo = ADA_; o.mode = kern::OutMode::StoreBF16;
      small_fwd(blocks[l].ada[p][0], tsb.as<bf16_t>(), D, 1, o);
      o.out = mo.as<float>() + (size_t)(l * 3 + p) * A3; o.ldo = A3; o.mode = kern::OutMode::StoreF32;
      small_fwd(blocks[l].ada[p][1], h1.as<bf16_t>() + (size_t)(l * 3 + p) * ADA_, ADA_, 1, o);
    }
  o.out = h1.as<bf16_t>() + (size_t)3 * NB * ADA_; o.ldo = ADA_; o.mode = kern::OutMode::StoreBF16;
  small_fwd(fa1, tsb.as<bf16_t>(), D, 1, o);
  o.out = mo.as<float>() + (size_t)3 * NB * A3; o.ldo = 2 * D; o.mode = kern::OutMode::StoreF32;
  small_fwd(fa2, h1.as<bf16_t>() + (size_t)3 * NB * ADA_, ADA_, 1, o);
  const std::vector<float> alh = download<float>(al.get(), A3);
  const std::vector<float> moh = download<float>(mo.get(), (size_t)3 * NB * A3 + 2 * D);
  for (int p = 0; p < 3; p++) {
    std::vector<float> a((size_t)NB * D), b((size_t)NB * D), g((size_t)NB * D);
    for (int l = 0; l < NB; l++) {
      const float* v = moh.data() + (size_t)(l * 3 + p) * A3;
      for (int k = 0; k < D; k++) {  // chunks (shift, scale, gate), each + the AdaLN-LoRA term
        const size_t i = (size_t)l * D + k;
        b[i] = v[k] + alh[k];
        a[i] = 1.f + (v[D + k] + alh[D + k]);
        g[i] = v[2 * D + k] + alh[2 * D + k];
      }
    }
    m.a[p] = upload(a, false);
    m.b[p] = upload(b, false);
    m.g[p] = upload(g, false);
  }
  std::vector<float> af(D), bf(D);
  const float* v = moh.data() + (size_t)3 * NB * A3;
  for (int k = 0; k < D; k++) {  // (shift, scale) + the first 2D of the AdaLN-LoRA term
    bf[k] = v[k] + alh[k];
    af[k] = 1.f + (v[D + k] + alh[D + k]);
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

void dump(const char* name, const void* d, size_t n) {
  const char* dd = getenv("KORAT_DUMP_DIR");
  if (!dd) return;
  auto h = download<float>(d, n);
  FILE* fp = fopen(strf("%s/%s", dd, name).c_str(), "wb");
  fwrite(h.data(), 4, h.size(), fp);
  fclose(fp);
}

// rotate-half RoPE table of positions 0 .. n-1, head dim hd: [n][hd / 2] (cos, sin), theta 1e4 (fp32 as torch)
std::vector<float> rope_seq(int n, int hd) {
  const int P = hd / 2;
  std::vector<float> cs((size_t)n * P * 2);
  for (int j = 0; j < P; j++) {
    const float inv = 1.f / powf(10000.f, (float)(2 * j) / (float)hd);
    for (int t = 0; t < n; t++) {
      const float a = (float)t * inv;
      cs[((size_t)t * P + j) * 2] = cosf(a);
      cs[((size_t)t * P + j) * 2 + 1] = sinf(a);
    }
  }
  return cs;
}
}  // namespace

std::vector<float> rope_words(int n, int hd) { return rope_seq(n, hd); }

// ---------------- LLM adapter ----------------
// one adapter block on x [Lt, AD] fp32 (in place); ctx [Lq, SD] bf16 (the Qwen states)
void AnimaDiT::adapter_block(const ABlock& B, DBuf& x, int Lt, const bf16_t* ctx, int Lq, const float* cs_t, const float* cs_q) {
  QAct qa;
  const int AD = AD_, AH = AH_;
  const int tpad = (Lt + 63) / 64 * 64, qpad = (Lq + 63) / 64 * 64;
  DBuf qkv((size_t)Lt * 3 * AD * 2), q((size_t)Lt * AD * 2), k((size_t)std::max(Lt, Lq) * AD * 2),
      v((size_t)std::max(Lt, Lq) * AD * 2), vt((size_t)AD * std::max(tpad, qpad) * 2), o((size_t)Lt * AD * 2),
      h((size_t)Lt * AF_ * 2), kv((size_t)Lq * 2 * AD * 2);
  vt.zero();
  auto attend = [&](int nk, int vpad) {
    kern::AttnArgs at;
    at.q = q.as<bf16_t>(); at.q_ts = AD; at.q_hs = AHD;
    at.ka = k.as<bf16_t>(); at.va = vt.as<bf16_t>(); at.a_ts = AD; at.a_hs = AHD; at.lenA = nk;
    at.a_vhs = (int64_t)AHD * vpad; at.a_vds = vpad;
    at.kb = at.ka; at.vb = at.va; at.b_ts = AD; at.b_hs = AHD; at.lenB = 0; at.b_vhs = at.a_vhs; at.b_vds = at.a_vds;
    at.v_trans = true;
    at.o = o.as<bf16_t>(); at.o_ts = AD; at.o_hs = AHD;
    at.Mq = Lt; at.heads = AH; at.heads_per_kv = 1; at.d = AHD; at.scale = 1.f / sqrtf((float)AHD);
    rt::attention(at, st_main());
  };
  auto out_add = [&](const Linear& lin, const DBuf& in, int64_t ld, int K) {
    quant_act(qa, in.get(), ld, Lt, K, kern::Pro::BF16, nullptr, 0.f, lin, WT::BF16, lin.has_lora());
    kern::GemmOut go;
    go.out = x.get(); go.ldo = AD; go.mode = kern::OutMode::AddF32;
    linear_tail(lin, qa, Lt, go);
  };
  // self-attention over the T5 tokens
  quant_act(qa, x.get(), AD, Lt, AD, kern::Pro::RMSNormW, B.n1.as<float>(), 1e-6f, B.sqkv, WT::BF16, B.sqkv.has_lora());
  kern::GemmOut go;
  go.out = qkv.get(); go.ldo = 3 * AD; go.mode = kern::OutMode::StoreBF16;
  linear_tail(B.sqkv, qa, Lt, go);
  kern::QKVArgs qk;
  qk.qkv = qkv.as<bf16_t>(); qk.ld = 3 * AD; qk.M = Lt; qk.Hq = AH; qk.Hk = AH; qk.D = AHD;
  qk.qw = B.sqn.as<float>(); qk.kw = B.skn.as<float>(); qk.eps = 1e-6f; qk.cs = cs_t; qk.rope_half = 1;
  qk.q = q.as<bf16_t>(); qk.ldq = AD; qk.k = k.as<bf16_t>(); qk.ldk = AD; qk.v = v.as<bf16_t>(); qk.ldv = AD;
  kern::qkv_norm_rope(qk, st_main());
  kern::transpose_bf16(v.as<bf16_t>(), Lt, AD, AD, vt.as<bf16_t>(), tpad, st_main());
  attend(Lt, tpad);
  out_add(B.so, o, AD, AD);
  // cross-attention to the Qwen states (queries at the T5 positions, keys at the Qwen positions)
  quant_act(qa, x.get(), AD, Lt, AD, kern::Pro::RMSNormW, B.n2.as<float>(), 1e-6f, B.cq, WT::BF16, B.cq.has_lora());
  go.out = qkv.get(); go.ldo = AD;
  linear_tail(B.cq, qa, Lt, go);
  qk = kern::QKVArgs();
  qk.qkv = qkv.as<bf16_t>(); qk.ld = AD; qk.M = Lt; qk.Hq = AH; qk.Hk = 0; qk.D = AHD;
  qk.qw = B.cqn.as<float>(); qk.eps = 1e-6f; qk.cs = cs_t; qk.rope_half = 1; qk.q = q.as<bf16_t>(); qk.ldq = AD;
  kern::qkv_norm_rope(qk, st_main());
  quant_act(qa, ctx, SD_, Lq, SD_, kern::Pro::BF16, nullptr, 0.f, B.ckv, WT::BF16, B.ckv.has_lora());
  go.out = kv.get(); go.ldo = 2 * AD;
  linear_tail(B.ckv, qa, Lq, go);
  qk = kern::QKVArgs();
  qk.qkv = kv.as<bf16_t>(); qk.ld = 2 * AD; qk.M = Lq; qk.Hq = 0; qk.Hk = AH; qk.D = AHD;
  qk.kw = B.ckn.as<float>(); qk.eps = 1e-6f; qk.cs = cs_q; qk.rope_half = 1;
  qk.k = k.as<bf16_t>(); qk.ldk = AD; qk.v = v.as<bf16_t>(); qk.ldv = AD;
  kern::qkv_norm_rope(qk, st_main());
  vt.zero();
  kern::transpose_bf16(v.as<bf16_t>(), Lq, AD, AD, vt.as<bf16_t>(), qpad, st_main());
  attend(Lq, qpad);
  out_add(B.co, o, AD, AD);
  // MLP: Linear -> GELU (erf) -> Linear, with biases
  quant_act(qa, x.get(), AD, Lt, AD, kern::Pro::RMSNormW, B.n3.as<float>(), 1e-6f, B.m1, WT::BF16, B.m1.has_lora());
  go.out = h.get(); go.ldo = AF_; go.mode = kern::OutMode::StoreBF16; go.act = kern::Act::GeluErf;
  {
    DBuf ls;
    const GemmExtra ex = lora_extra(B.m1, qa.xbp, qa.ldb, Lt, ls);
    linear_rows(B.m1, qa, 0, Lt, go, ex);
  }
  out_add(B.m2, h, AF_, AF_);
}

// 3D RoPE of a picture's rows: pairs t (22), h (21), w (21) of head dims 44 / 42 / 42 at (t0, y0 + y, x0 + x)
static std::vector<float> rope_grid(int h, int w, float t0, float y0, float x0) {
  constexpr int HD = AnimaDiT::HD;
  const int P = HD / 2, dh = HD / 6 * 2, dt = HD - 2 * dh;
  const double hw_ntk = pow(4.0, (double)dh / (dh - 2));  // rope_h / w_extrapolation_ratio 4
  const float th_hw = (float)(10000.0 * hw_ntk), th_t = 10000.f;
  std::vector<float> fr;
  std::vector<int> axis;
  for (int j = 0; j < dt / 2; j++) { fr.push_back(1.f / powf(th_t, (float)(2 * j) / (float)dt)); axis.push_back(0); }
  for (int a = 1; a <= 2; a++)
    for (int j = 0; j < dh / 2; j++) { fr.push_back(1.f / powf(th_hw, (float)(2 * j) / (float)dh)); axis.push_back(a); }
  std::vector<float> cs((size_t)h * w * P * 2);
  for (int r = 0; r < h * w; r++) {
    const float pos[3] = {t0, y0 + (float)(r / w), x0 + (float)(r % w)};
    for (int p = 0; p < P; p++) {
      const float a = pos[axis[p]] * fr[p];
      cs[((size_t)r * P + p) * 2] = cosf(a);
      cs[((size_t)r * P + p) * 2 + 1] = sinf(a);
    }
  }
  return cs;
}

void AnimaDiT::prepare_cond(const float* qwen, int Lq, const std::vector<int>& t5, const std::vector<float>& t5w, int h, int w,
                            AnimaCond& out, const std::vector<float>* strengths, const Second& second, bool minus) {
  if (!loaded_) FAIL("DiT not loaded");
  const int Lt = (int)t5.size();
  if (Lq < 1 || Lt < 1) FAIL("empty conditioning");
  if (t5w.size() != t5.size()) FAIL("%zu T5 token weights for %d tokens", t5w.size(), Lt);
  out.T = h * w;
  out.st = strengths_of(strengths);
  out.ck.clear(); out.cks.clear(); out.cvt.clear(); out.ct.clear();
  out.cs = upload(rope_grid(h, w, 0.f, 0.f, 0.f), false);
  // ---- LLM adapter ----
  auto m = std::make_shared<AnimaCond::Words>();
  m->Lt = Lt, m->Lq = Lq, m->w = t5w, m->minus = minus;
  m->xe.resize((size_t)Lt * AD_);
  for (int i = 0; i < Lt; i++) {
    if (t5[i] < 0 || t5[i] >= VOCAB_) FAIL("T5 token id %d out of range", t5[i]);
    for (int k = 0; k < AD_; k++) m->xe[(size_t)i * AD_ + k] = bf2f(embed_[(size_t)t5[i] * AD_ + k]);
  }
  m->qwen = DBuf((size_t)Lq * SD_ * 2);
  kern::f32_to_bf16(qwen, m->qwen.as<bf16_t>(), (int64_t)Lq * SD_, st_main());
  m->cst = upload(rope_seq(Lt, AHD)), m->csq = upload(rope_seq(Lq, AHD));
  if (second.sem && conn_.loaded() && second.share != 0.f) m->second = conn_.prepare(*second.sem, second.Ls), m->strength = second.share;
  out.words.reset();
  if (m->second && conn_.timed()) out.words = m;
  else make_ctx(*m, 0.f, out);  // (nothing changes from step to step)
  sync();
}

std::shared_ptr<const AnimaCond> AnimaDiT::at_level(const AnimaCond& c, float sigma) {
  if (!c.words) return {std::shared_ptr<const AnimaCond>(), &c};
  auto& v = c.words->levels;
  for (auto& e : v)
    if (e.first == sigma) return e.second;
  auto l = std::make_shared<AnimaCond>();
  l->T = c.T, l->st = c.st;
  while (v.size() > 1) v.pop_back();
  make_ctx(*c.words, sigma, *l);
  v.push_front({sigma, l});
  return l;
}

void AnimaDiT::make_ctx(AnimaCond::Words& m, float sigma, AnimaCond& out) {
  const int Lt = m.Lt, Lq = m.Lq;
  out.Lc = std::max(Lt, 512);
  out.ldv = (out.Lc + 63) / 64 * 64;
  auto run = uniform_run(out.st, std::max(Lt, Lq));
  LoraRun::Use use(run.get());
  // the adapter's rows: out_proj, RMSNorm
  auto rows = [&](bool second) {
    DBuf x = upload(m.xe);
    const std::vector<KeysValues> bank = second ? conn_.bank(*m.second, sigma) : std::vector<KeysValues>();
    for (size_t i = 0; i < ablocks.size(); i++) {
      adapter_block(ablocks[i], x, Lt, m.qwen.as<bf16_t>(), Lq, m.cst.as<float>(), m.csq.as<float>());
      if (second) conn_.behind((int)i, x, Lt, m.cst.as<float>(), *m.second, bank);
    }
    DBuf y((size_t)Lt * AD_ * 4);
    QAct qa;
    quant_act(qa, x.get(), AD_, Lt, AD_, kern::Pro::F32, nullptr, 0.f, a_out, WT::BF16, a_out.has_lora());
    kern::GemmOut go;
    go.out = y.get(); go.ldo = AD_; go.mode = kern::OutMode::StoreF32;
    linear_tail(a_out, qa, Lt, go);
    std::vector<float> yh = download<float>(y.get(), (size_t)Lt * AD_);
    const std::vector<float> nw = download<float>(a_norm.get(), AD_);
    for (int i = 0; i < Lt; i++) {
      float* r = yh.data() + (size_t)i * AD_;
      double ss = 0;
      for (int k = 0; k < AD_; k++) ss += (double)r[k] * r[k];
      const float rs = (float)(1.0 / sqrt(ss / AD_ + 1e-6));
      for (int k = 0; k < AD_; k++) r[k] = r[k] * rs * nw[k];
    }
    return yh;
  };
  std::vector<float> y = rows(m.second != nullptr);
  if (m.second && m.strength != 1.f) {
    const std::vector<float> own = rows(false);
    for (size_t i = 0; i < y.size(); i++) y[i] = own[i] + m.strength * (y[i] - own[i]);
  }
  // the T5 tokens' weights; zero rows up to 512
  std::vector<uint16_t> r((size_t)out.Lc * AD_, 0);
  out.minus.clear();
  for (int i = 0; i < Lt; i++) {
    const float w = m.minus ? fabsf(m.w[i]) : m.w[i];
    if (m.minus && m.w[i] < 0.f) out.minus.push_back(i);
    for (int k = 0; k < AD_; k++) r[(size_t)i * AD_ + k] = f2bf(y[(size_t)i * AD_ + k] * w);
  }
  out.ctx = upload(r, false);
  sync();
  if (getenv("KORAT_DUMP_DIR")) {
    std::vector<float> cf(r.size());
    for (size_t i = 0; i < r.size(); i++) cf[i] = bf2f(r[i]);
    FILE* fp = fopen(strf("%s/anima_ctx.f32", getenv("KORAT_DUMP_DIR")).c_str(), "wb");
    fwrite(cf.data(), 4, cf.size(), fp);
    fclose(fp);
  }
}

void AnimaDiT::load_connector(const std::string& file) {
  if (!loaded_) FAIL("DiT not loaded");
  const std::string want = file.empty() && conn_.timed() ? path_ : file;
  if (want == conn_path_) return;
  if (conn_path_ == path_ && !file.empty()) FAIL("%s has a connector of its own: no other beside it", path_.c_str());
  conn_.unload(), conn_path_.clear();
  if (file.empty()) return;
  const SafeTensors st(file);
  if (!st.has("layer_mix_logits")) FAIL("%s is no connector of Anima 3.8B", file.c_str());
  conn_.load(st, "", (int)ablocks.size(), AD_, AHD);
  conn_path_ = file;
  sync();
}

// ---------------- transformer blocks ----------------
void AnimaDiT::cross_kv(const Block& B, int l, const AnimaCond& c) {
  if (c.ck.size() != blocks.size() || c.k8 != attn8_) {
    for (auto* v : {&c.ck, &c.cks, &c.cvt}) {
      v->clear();
      v->resize(blocks.size());
    }
    c.ct.clear();
    c.ct.resize(blocks.size());
    c.k8 = attn8_;
  }
  if (c.ck[l] || c.ct[l]) return;
  const int D = D_, Lc = c.Lc;
  auto run = uniform_run(c.st, Lc);
  LoraRun::Use use(run.get());
  QAct qa;
  quant_act(qa, c.ctx.get(), CD_, Lc, CD_, kern::Pro::BF16, nullptr, 0.f, B.ckv, act_of(l), B.ckv.has_lora());
  DBuf kv((size_t)Lc * 2 * D * 2), vr((size_t)Lc * D * 2);
  kern::GemmOut go;
  go.out = kv.get(); go.ldo = 2 * D; go.mode = kern::OutMode::StoreBF16;
  linear_tail(B.ckv, qa, Lc, go);
  kern::AttnArgs at;
  at.v_trans = true; at.a_ts = D; at.a_hs = HD; at.lenA = Lc; at.a_vhs = (int64_t)HD * c.ldv; at.a_vds = c.ldv;
  at.qk8 = attn8_; at.Mq = c.T; at.heads = at.kv_heads = H_; at.heads_per_kv = 1; at.d = HD; at.scale = 1.f / sqrtf((float)HD);
  const bool tiles = rt::attention_ring_produced(at) >= 0;
  DBuf k((size_t)Lc * D * (attn8_ ? 1 : 2), tiles), ks, vt((size_t)D * c.ldv * 2, tiles);
  vt.zero();
  kern::QKVArgs qk;
  qk.qkv = kv.as<bf16_t>(); qk.ld = 2 * D; qk.M = Lc; qk.Hq = 0; qk.Hk = H_; qk.D = HD;
  qk.kw = B.ckn.as<float>(); qk.eps = 1e-6f; qk.cs = nullptr;
  qk.ldk = D; qk.v = vr.as<bf16_t>(); qk.ldv = D;
  if (attn8_) {
    ks = DBuf((size_t)Lc * H_ * 4, tiles);
    qk.k8 = k.as<int8_t>(); qk.sk = ks.as<float>();
  } else {
    qk.k = k.as<bf16_t>();
  }
  kern::qkv_norm_rope(qk, st_main());
  if (!c.minus.empty()) {
    std::vector<uint16_t> s((size_t)Lc * D, f2bf(1.f));
    for (int i : c.minus) std::fill_n(&s[(size_t)i * D], D, f2bf(-1.f));
    const DBuf ds = upload(s);
    kern::scale_channels(vr.as<bf16_t>(), Lc, 1, D, ds.as<bf16_t>(), vr.as<bf16_t>(), st_main());
  }
  kern::transpose_bf16(vr.as<bf16_t>(), Lc, D, D, vt.as<bf16_t>(), c.ldv, st_main());
  if (tiles) {
    at.ka = k.as<bf16_t>(); at.va = vt.as<bf16_t>(); at.ka8 = k.as<int8_t>(); at.ska = ks.as<float>();
    c.ct[l].fill(at, false);
    return;
  }
  c.ck[l] = std::move(k);
  c.cks[l] = std::move(ks);
  c.cvt[l] = std::move(vt);
}

// Each part is a chunk of a stacked pass laid out alone (segs / items / RoPE rows relative to its x). Every block runs
// on all parts before the next (its weights acquired once).
void AnimaDiT::run_blocks(const std::vector<Part>& parts, int l0, int l1, AnimaRef* fill) {
  if (l1 < 0) l1 = L_;
  if (fill && parts.size() != 1) FAIL("reference pictures are read in one part");
  QAct qa;
  const int D = D_, H = H_, F = F_;
  int Mx = 0;
  bool multi = false;
  for (auto& p : parts) {
    Mx = std::max(Mx, p.M);
    multi |= p.items->size() > 1;
  }
  const int mpad = (Mx + 63) / 64 * 64;  // V^T row stride of every part
  int64_t hld = F;
  for (auto& B : blocks) hld = std::max(hld, act_ld(B.l2, WT::BF16));
  // the fused QKV epilogue rounds the q / k norm and RoPE slightly differently from k_qkv (fast-math, another
  // reduction order); KORAT_QKV_FUSE=0 keeps the separate kernels
  static const bool fuse_qkv = [] { const char* e = getenv("KORAT_QKV_FUSE"); return !(e && !strcmp(e, "0")); }();
  const int qb = attn8_ ? 1 : 2;
  DBuf qkv, vr, q((size_t)Mx * D * qb), kt((size_t)Mx * D * qb), vt((size_t)D * mpad * 2), o(act_in_bytes(Mx, D)),
      h(act_in_bytes(Mx, hld)), qc((size_t)Mx * D * 2), sq, skt;
  if (!fuse_qkv) { qkv = DBuf((size_t)Mx * 3 * D * 2); vr = DBuf((size_t)Mx * D * 2); }
  vt.zero();
  if (attn8_) { sq = DBuf((size_t)Mx * H * 4); skt = DBuf((size_t)Mx * H * 4); }
  DBuf lscratch;
  auto seg_lora = [&](const Linear& lin, const Seg& sg) {
    const LoraRun* run = lora_run();
    if (!lin.lora_active()) return false;
    if (!run || run->nseg <= 1 || lin.loras[0].slot.empty()) return true;
    return run->row_uses(lin.loras[0], sg.r0);
  };
  if (multi) o.zero();
  for (int l = l0; l < l1; l++) {
    if (l < L_) stack_.acquire(l);
    const Block& B = blocks[l];
    const WT act = act_of(l);
    for (const Part& P : parts) {
      std::optional<LoraRun::Use> use;
      if (P.set_run) use.emplace(P.run);
      const int M = P.M;
      float* xp = P.x;
      const std::vector<Seg>& segs = *P.segs;
      const std::vector<AttItem>& items = *P.items;
      std::vector<int> starts;
      for (auto& it : items) starts.push_back(it.r0);
      LiteRun lrun;
      for (auto& it : items)
        if (it.lites) lrun.rows.push_back({it.r0, it.n, it.lites, it.sigma});
      LiteRun::Use luse(&lrun);
      auto lora = [&](const Linear& lin) { return lora_extra(lin, qa.xbp, qa.ldb, M, lscratch); };
      // how the attention outputs and the MLP's hidden rows lie: as the projection that reads them takes them
      kern::Layout fo = act_in_layout(B.so, act, WT::BF16, B.so.lora_active());
      const kern::Layout fh = act_in_layout(B.l2, act, WT::BF16, B.l2.lora_active(), &B.l1);
      const int64_t hl = fh == kern::Layout::Rows ? act_ld(B.l2, WT::BF16) : F;
      // rows of the segments through `lin` into the fp32 residual, gated by part p's gate
      auto resid = [&](const Linear& lin, int p) {
        const GemmExtra ex = lora(lin);
        std::vector<RowSet> rows;
        for (auto& s : segs) {
          const bool ul = seg_lora(lin, s);
          rows.push_back({&lin, &qa, s.r0, s.n, s.m->g[p].as<float>() + (size_t)l * D, nullptr, nullptr, ul ? &ex : nullptr, !ul});
        }
        kern::GemmOut go;
        go.out = xp; go.ldo = D; go.mode = kern::OutMode::ResidGateF32;
        linear_sets(std::move(rows), go);
      };
      auto norm = [&](const Linear& lin, int p) {
        {
          QuantBatch qb;
          for (auto& s : segs)
            quant_act_seg(qa, xp, D, M, D, s.r0, s.n, kern::Pro::LayerNormAB, s.m->a[p].as<float>() + (size_t)l * D,
                          s.m->b[p].as<float>() + (size_t)l * D, 1e-6f, lin, act, lin.lora_active());
        }
      };
      // --- self-attention ---
      g_prof.begin("norm_quant");
      norm(B.qkv, 0);
      g_prof.end();
      // self-attention of one request (K / V^T plainly in kt / vt; with the ring's tiled copy only Q and O are read)
      auto self_args = [&](const AttItem& it) {
        kern::AttnArgs at;
        at.q = q.as<bf16_t>() + (size_t)it.r0 * D; at.q_ts = D; at.q_hs = HD;
        at.v_trans = true;
        at.ka = kt.as<bf16_t>() + (size_t)it.r0 * D; at.va = vt.as<bf16_t>() + it.r0; at.a_ts = D; at.a_hs = HD; at.lenA = it.n;
        at.a_vhs = (int64_t)HD * mpad; at.a_vds = mpad;
        at.kb = at.ka; at.vb = at.va; at.b_ts = D; at.b_hs = HD; at.lenB = 0; at.b_vhs = at.a_vhs; at.b_vds = at.a_vds;
        if (attn8_) {
          at.qk8 = true; at.q8 = q.as<int8_t>() + (size_t)it.r0 * D; at.sq = sq.as<float>() + (size_t)it.r0 * H;
          at.kv_heads = H;
          at.ka8 = kt.as<int8_t>() + (size_t)it.r0 * D; at.ska = skt.as<float>() + (size_t)it.r0 * H;
          at.kb8 = at.ka8; at.skb = at.ska;
        }
        attn_out(at, o, D, HD, it.r0, fo);
        at.Mq = it.n; at.heads = H; at.heads_per_kv = 1; at.d = HD; at.scale = 1.f / sqrtf((float)HD);
        return at;
      };
      // (the ring's tiled K / V^T written by the QKV epilogue)
      RingTiles rt_tiles;
      std::vector<RowRun> calls;
      for (auto& it : items) calls.push_back({it.r0, it.n, false});
      if (fuse_qkv) {  // GEMM + q / k RMSNorm + RoPE + V^T in one kernel
        kern::QKVEpi qe;
        qe.H = H; qe.Hk = H; qe.qw = B.qn.as<float>(); qe.kw = B.kn.as<float>(); qe.eps = 1e-6f; qe.cs = P.cs;
        qe.rope_il = 0;
        if (attn8_) { qe.q8 = q.as<int8_t>(); qe.sq = sq.as<float>(); qe.k8 = kt.as<int8_t>(); qe.sk = skt.as<float>(); }
        else { qe.q = q.as<bf16_t>(); qe.k = kt.as<bf16_t>(); }
        qe.ldq = D; qe.ldk = D;
        qe.vt = vt.as<bf16_t>(); qe.vt_hs = (int64_t)HD * mpad; qe.vt_ds = mpad;
        g_prof.begin("gemm_qkv");
        const GemmExtra ex = lora(B.qkv);
        const std::vector<RowRun> runs = lora_runs(B.qkv, starts, M);
        bool fuses = true;
        for (auto& rr : runs) fuses = fuses && qkv_gemm_fuses(B.qkv, qa, rr.n, rr.lora ? ex : GemmExtra{});
        if (!fill) rt_tiles.plan(self_args(items.front()), calls, fuses);  // (kept keys and values are copied from plain ones, all pictures' in one)
        rt_tiles.route(qe, calls);
        for (auto& rr : runs) linear_qkv_rows(B.qkv, qa, rr.r0, rr.n, qe, rr.lora ? ex : GemmExtra{});
        g_prof.end();
      } else {
        g_prof.begin("gemm_qkv");
        {
          const GemmExtra ex = lora(B.qkv);
          for (auto& rr : lora_runs(B.qkv, starts, M)) {
            kern::GemmOut go;
            go.out = qkv.as<bf16_t>() + (size_t)rr.r0 * 3 * D; go.ldo = 3 * D; go.mode = kern::OutMode::StoreBF16;
            linear_rows(B.qkv, qa, rr.r0, rr.n, go, rr.lora ? ex : GemmExtra{}, !rr.lora);
          }
        }
        g_prof.end();
        g_prof.begin("qk_norm_rope");
        kern::QKVArgs qk;
        qk.qkv = qkv.as<bf16_t>(); qk.ld = 3 * D; qk.M = M; qk.Hq = H; qk.Hk = H; qk.D = HD;
        qk.qw = B.qn.as<float>(); qk.kw = B.kn.as<float>(); qk.eps = 1e-6f; qk.cs = P.cs; qk.rope_half = 1;
        qk.ldq = D; qk.ldk = D; qk.v = vr.as<bf16_t>(); qk.ldv = D;
        if (attn8_) { qk.q8 = q.as<int8_t>(); qk.sq = sq.as<float>(); qk.k8 = kt.as<int8_t>(); qk.sk = skt.as<float>(); }
        else { qk.q = q.as<bf16_t>(); qk.k = kt.as<bf16_t>(); }
        kern::qkv_norm_rope(qk, st_main());
        kern::transpose_bf16(vr.as<bf16_t>(), M, D, D, vt.as<bf16_t>(), mpad, st_main());
        g_prof.end();
      }
      g_prof.begin("attention");
      for (size_t i = 0; i < items.size(); i++) {
        const AttItem& it = items[i];
        kern::AttnArgs at = self_args(it);
        if (!it.ref || it.ref->R <= 0) {
          rt_tiles.attend(at, i);
          continue;
        }
        // the references' keys first, their logits with a bias, then its own
        const KVTiles& ref = it.ref->t[l];
        if (ref.n != it.ref->R || ref.q8 != at.qk8) FAIL("reference pictures read in another precision of the attention");
        kern::RingKV own{rt_tiles.ring >= 0 ? rt_tiles.tiles + (size_t)rt_tiles.item * i : nullptr, kern::ring128_hs(it.n, at.qk8)};
        DBuf tmp;
        if (!own.t) {
          tmp = DBuf((size_t)H * own.hs);
          kern::attention_ring_tile_seg(at, false, tmp.get(), own.hs, st_main());
          own.t = tmp.as<uint8_t>();
        }
        at.lenA = ref.n; at.lenB = it.n;
        // what each picture's keys get here; none for all: the plain ring, one for all: a range's, else a number a key
        std::vector<float> kb((size_t)ref.n, -INFINITY);
        for (size_t p = 0; p < it.ref->pics.size(); p++) {
          const AnimaRef::Pic& c = it.ref->pics[p];
          if (l >= c.first) std::fill_n(kb.begin() + c.r0, c.n, it.ref_bias + (it.pic_bias ? it.pic_bias->at(p) : 0.f));
        }
        const bool same = std::all_of(kb.begin(), kb.end(), [&](float v) { return v == kb[0]; });
        if (same && kb[0] == -INFINITY) {
          rt_tiles.attend(at = self_args(it), i);
          continue;
        }
        if (!same) {
          DBuf& d = it.ref->bias[kb];
          if (!d) d = upload(kb, false);
          at.kbias = d.as<float>();
          at.kb_lo = (int)(std::find_if(kb.begin(), kb.end(), [](float v) { return v != 0.f; }) - kb.begin());
          at.kb_hi = ref.n - (int)(std::find_if(kb.rbegin(), kb.rend(), [](float v) { return v != 0.f; }) - kb.rbegin());
        }
        const int var = std::max(0, rt_tiles.ring >= 0 ? rt_tiles.ring : rt::attention_ring_produced(at));
        if (same && kb[0] != 0.f) {
          at.rb_lo = 0; at.rb_hi = ref.n; at.rbias = kb[0];
          kern::attention_frames(at, ref.kv(), own, {}, var, st_main());
        } else {
          kern::attention_ring2(at, ref.kv(), own, var, st_main());
        }
      }
      if (fill) {
        kern::AttnArgs at = self_args({0, M});
        fill->t[l].fill(at, false);
      }
      g_prof.end();
      g_prof.begin("norm_quant");
      quant_act(qa, o.get(), D, M, D, kern::Pro::BF16, nullptr, 0.f, B.so, act, B.so.lora_active(), fo);
      fo = act_in_layout(B.co, act, WT::BF16, B.co.lora_active());
      g_prof.end();
      g_prof.begin("gemm_out");
      resid(B.so, 0);
      g_prof.end();
      // --- cross-attention to the adapter rows ---
      g_prof.begin("norm_quant");
      norm(B.cq, 1);
      g_prof.end();
      g_prof.begin("gemm_cross_q");
      {
        const GemmExtra ex = lora(B.cq);
        for (auto& rr : lora_runs(B.cq, starts, M)) {
          kern::GemmOut go;
          go.out = qc.as<bf16_t>() + (size_t)rr.r0 * D; go.ldo = D; go.mode = kern::OutMode::StoreBF16;
          linear_rows(B.cq, qa, rr.r0, rr.n, go, rr.lora ? ex : GemmExtra{}, !rr.lora);
        }
      }
      g_prof.end();
      g_prof.begin("cross_attention");
      {
        kern::QKVArgs qk;
        qk.qkv = qc.as<bf16_t>(); qk.ld = D; qk.M = M; qk.Hq = H; qk.Hk = 0; qk.D = HD;
        qk.qw = B.cqn.as<float>(); qk.eps = 1e-6f; qk.cs = nullptr; qk.ldq = D;
        if (attn8_) { qk.q8 = q.as<int8_t>(); qk.sq = sq.as<float>(); }
        else qk.q = q.as<bf16_t>();
        kern::qkv_norm_rope(qk, st_main());
      }
      // a prompt's answers to `n` of an item's rows from its row `lo` on
      auto ask = [&](const AttItem& it, const AnimaCond& c, int lo, int n) {
        cross_kv(B, l, c);
        const size_t r0 = (size_t)it.r0 + lo;
        kern::AttnArgs at;
        at.q = q.as<bf16_t>() + r0 * D; at.q_ts = D; at.q_hs = HD;
        at.v_trans = true;
        at.ka = c.ck[l].as<bf16_t>(); at.va = c.cvt[l].as<bf16_t>(); at.a_ts = D; at.a_hs = HD; at.lenA = c.Lc;
        at.a_vhs = (int64_t)HD * c.ldv; at.a_vds = c.ldv;
        at.kb = at.ka; at.vb = at.va; at.b_ts = D; at.b_hs = HD; at.lenB = 0; at.b_vhs = at.a_vhs; at.b_vds = at.a_vds;
        if (attn8_) {
          at.qk8 = true; at.q8 = q.as<int8_t>() + r0 * D; at.sq = sq.as<float>() + r0 * H;
          at.kv_heads = H;
          at.ka8 = c.ck[l].as<int8_t>(); at.ska = c.cks[l].as<float>();
          at.kb8 = at.ka8; at.skb = at.ska;
        }
        at.Mq = n; at.heads = H; at.heads_per_kv = 1; at.d = HD; at.scale = 1.f / sqrtf((float)HD);
        return at;
      };
      auto hear = [&](const kern::AttnArgs& at, const AnimaCond& c) {
        if (c.ct[l]) kern::attention_ring2(at, c.ct[l].kv(), {}, rt::attention_ring_produced(at), st_main());
        else rt::attention(at, st_main());
      };
      for (auto& it : items) {
        if (!it.regions) {
          kern::AttnArgs at = ask(it, *it.c, 0, it.n);
          attn_out(at, o, D, HD, it.r0, fo);
          hear(at, *it.c);
          continue;
        }
        const AnimaRegions& g = *it.regions;  // every prompt its own softmax, their answers mixed by place
        const int R = 1 + (int)it.more.size();
        DBuf each((size_t)R * it.n * D * 2);
        for (int r = 0; r < R; r++) {
          const int lo = g.rows[r].first, hi = std::min(it.n, g.rows[r].second);
          if (lo >= hi) continue;
          const AnimaCond& c = r ? *it.more[r - 1] : *it.c;
          kern::AttnArgs at = ask(it, c, lo, hi - lo);
          at.o = each.as<bf16_t>() + ((size_t)r * it.n + lo) * D; at.o_ts = D; at.o_hs = HD;
          hear(at, c);
        }
        kern::RowsMixArgs m;
        m.x = each.as<bf16_t>(); m.xr = (int64_t)it.n * D; m.ldx = D; m.w = g.w.as<float>(); m.R = R; m.M = it.n; m.D = D;
        m.ol = fo; m.ldy = D; m.y = o.as<bf16_t>() + (fo == kern::Layout::Rows ? (size_t)it.r0 * D : 0); m.row0 = fo == kern::Layout::Rows ? 0 : it.r0;
        kern::rows_mix(m, st_main());
      }
      g_prof.end();
      g_prof.begin("norm_quant");
      quant_act(qa, o.get(), D, M, D, kern::Pro::BF16, nullptr, 0.f, B.co, act, B.co.lora_active(), fo);
      g_prof.end();
      g_prof.begin("gemm_out");
      resid(B.co, 1);
      g_prof.end();
      // --- MLP: Linear -> GELU (erf) -> Linear ---
      g_prof.begin("norm_quant");
      norm(B.l1, 2);
      g_prof.end();
      g_prof.begin("gemm_mlp_in");
      {
        const GemmExtra ex = lora(B.l1);
        for (auto& rr : lora_runs(B.l1, starts, M)) {
          kern::GemmOut go;
          go.out = h.as<bf16_t>() + (fh == kern::Layout::Rows ? (size_t)rr.r0 * hl : 0); go.ldo = hl; go.mode = kern::OutMode::StoreBF16;
          go.ol = fh; go.or0 = fh == kern::Layout::Rows ? 0 : rr.r0;
          go.act = kern::Act::GeluErf;
          linear_rows(B.l1, qa, rr.r0, rr.n, go, rr.lora ? ex : GemmExtra{}, !rr.lora);
        }
      }
      g_prof.end();
      g_prof.begin("norm_quant");
      quant_act(qa, h.get(), hl, M, F, kern::Pro::BF16, nullptr, 0.f, B.l2, act, B.l2.lora_active(), fh);
      g_prof.end();
      g_prof.begin("gemm_mlp_out");
      resid(B.l2, 2);
      g_prof.end();
      for (auto& it : items)
        for (size_t k = 0; it.hints && k < branch_at_.size(); k++)
          if (branch_at_[k] == l) kern::axpby((*it.hints)[k].as<float>(), it.hint_strength, xp + (size_t)it.r0 * D, 1.f, (int64_t)it.n * D, st_main());
    }
    if (l < L_) stack_.release(l);
    static const char* dd = getenv("KORAT_DUMP_LAYERS") && !strcmp(getenv("KORAT_DUMP_LAYERS"), "0") ? nullptr : getenv("KORAT_DUMP_DIR");
    if (dd && parts.size() == 1) dump(strf("anima_x_l%d.f32", l).c_str(), parts[0].x, (size_t)parts[0].M * D);
  }
}

AnimaRegions::AnimaRegions(std::vector<const AnimaCond*> conds, const std::vector<float>& weights, int T) : c(std::move(conds)), w(upload(weights, false)) {
  if (weights.size() != (c.size() + 1) * T) FAIL("regions: %zu weights for %zu prompts at %d tokens", weights.size(), c.size() + 1, T);
  for (size_t r = 0; r <= c.size(); r++) {
    int lo = T, hi = 0;
    for (int t = 0; t < T; t++)
      if (weights[r * T + t] != 0.f) lo = std::min(lo, t), hi = t + 1;
    rows.push_back({lo / 16 * 16, (hi + 15) / 16 * 16});
  }
}

bool AnimaDiT::is_branch(const SafeTensors& st) { return st.has("control_blocks.0.before_proj.weight") && st.has("control_embedder.proj.1.weight"); }

void AnimaDiT::load_branch(const std::string& file) {
  if (!loaded_) FAIL("DiT not loaded");
  if (file == branch_path_) return;
  sync();
  auto held = [&] {
    size_t n = branch_emb_.bytes() + branch_before_.bytes();
    for (auto& a : branch_after_) n += a.bytes();
    for (size_t l = L_; l < blocks.size(); l++) {
      const Block& B = blocks[l];
      for (auto* x : {&B.qkv, &B.so, &B.cq, &B.ckv, &B.co, &B.l1, &B.l2}) n += x->bytes();
      for (auto& a : B.ada) n += a[0].bytes() + a[1].bytes();
    }
    return n;
  };
  bytes_ -= held();
  blocks.resize(L_);
  mods_.clear();                               // (they hold every block's numbers)
  branch_emb_ = Linear(), branch_before_ = Linear();
  branch_after_.clear(), branch_at_.clear(), branch_path_.clear();
  if (file.empty()) return;
  auto stp = std::make_shared<SafeTensors>(file);
  const SafeTensors& st = *stp;
  if (!is_branch(st)) FAIL("%s is no control branch for Anima", file.c_str());
  int n = 0;
  while (st.has(strf("control_blocks.%d.after_proj.weight", n))) n++;
  if (n > 28) FAIL("%s: %d control blocks", file.c_str(), n);
  if (!n) FAIL("%s: a control branch without its last projections is not supported", file.c_str());
  auto num = [&](const char* k, int def) { const std::string v = st.meta(k); return v.empty() ? def : atoi(v.c_str()); };
  const int of = num("vace.num_blocks", 28), every = num("vace.block_every_n", of / n);
  const bool spaced = st.meta("vace.condition_strategy", "spaced") == "spaced";
  const std::vector<int> to = grown(of, L_);   // (one made for the 28 blocks: the places they have in a grown model)
  for (int i = 0; i < n; i++) {
    const int at = spaced ? i * every : i;
    if (at >= of) FAIL("%s: control block %d for block %d of %d", file.c_str(), i, at, of);
    branch_at_.push_back(at < (int)to.size() ? to[at] : at);
    if (branch_at_.back() >= L_) FAIL("%s is made for a model of %d blocks, this one has %d", file.c_str(), of, L_);
  }
  const WConv keep{WT::BF16};
  RowPlace qkv, pad, lin;
  qkv.use = sched::WeightUse::DitQkv;
  lin.use = pad.use = sched::WeightUse::Dit;
  pad.pad = true;
  UploadBatch batch;
  {
    UploadBatch::Use use(batch);
    // the control's tokens: (channel, row, column) of 17 channels, the last the padding mask, which is 0
    const std::vector<float> w = st.to_f32("control_embedder.proj.1.weight");
    const int K = (int)st.info("control_embedder.proj.1.weight").shape[1];
    if ((int)st.info("control_embedder.proj.1.weight").shape[0] != D_ || (K != CIN && K != CIN + 4)) FAIL("%s: a control embedder of %d values", file.c_str(), K);
    std::vector<uint16_t> e((size_t)D_ * CIN);
    for (int d = 0; d < D_; d++) for (int k = 0; k < CIN; k++) e[(size_t)d * CIN + k] = f2bf(w[(size_t)d * K + k]);
    branch_emb_ = frag_linear(e, WT::BF16, D_, CIN);
    branch_before_ = load_linear_placed(st, {"control_blocks.0.before_proj"}, keep, true, lin);
    static const char* part[3] = {"self_attn", "cross_attn", "mlp"};
    for (int i = 0; i < n; i++) {
      const std::string b = strf("control_blocks.%d.block.", i);
      Block B;
      B.qkv = load_linear_placed(st, {b + "self_attn.q_proj", b + "self_attn.k_proj", b + "self_attn.v_proj"}, conv_, false, qkv);
      B.so = load_linear_placed(st, {b + "self_attn.output_proj"}, conv_, false, lin);
      B.cq = load_linear_placed(st, {b + "cross_attn.q_proj"}, conv_, false, lin);
      B.ckv = load_linear_placed(st, {b + "cross_attn.k_proj", b + "cross_attn.v_proj"}, conv_, false, lin);
      B.co = load_linear_placed(st, {b + "cross_attn.output_proj"}, conv_, false, lin);
      B.l1 = load_linear_placed(st, {b + "mlp.layer1"}, conv_, false, lin);
      B.l2 = load_linear_placed(st, {b + "mlp.layer2"}, conv_, false, pad);
      B.qn = load_vec_f32(st, b + "self_attn.q_norm.weight");
      B.kn = load_vec_f32(st, b + "self_attn.k_norm.weight");
      B.cqn = load_vec_f32(st, b + "cross_attn.q_norm.weight");
      B.ckn = load_vec_f32(st, b + "cross_attn.k_norm.weight");
      for (int p = 0; p < 3; p++)
        for (int j = 0; j < 2; j++) B.ada[p][j] = load_linear(st, b + strf("adaln_modulation_%s.%d", part[p], j + 1), keep);
      if (B.so.N != D_ || B.l1.N != F_) FAIL("%s: control blocks of another width", file.c_str());
      blocks.push_back(std::move(B));
      branch_after_.push_back(load_linear_placed(st, {strf("control_blocks.%d.after_proj", i)}, keep, true, lin));
    }
  }
  batch.wait();
  sync();
  branch_path_ = file;
  bytes_ += held();
  LOGI("Anima: a control branch of %d blocks from %s", n, file.c_str());
}

void AnimaDiT::make_hints(const Item& it, const AnimaCond& c, const float* x, const std::vector<Seg>& segs, std::vector<DBuf>& out) {
  const int T = c.T, D = D_;
  DBuf cur((size_t)T * D * 4), b((size_t)T * D * 2);
  HIP_CHECK(hipMemcpyDtoDAsync((hipDeviceptr_t)cur.get(), (hipDeviceptr_t)x, (size_t)T * D * 4, st_main()));
  {
    DBuf l((size_t)T * CIN * 2);
    kern::f32_to_bf16(it.hints->latent, l.as<bf16_t>(), (int64_t)T * CIN, st_main());
    kern::GemmOut o;
    o.out = b.get(); o.ldo = D; o.mode = kern::OutMode::StoreBF16;
    linear_any(branch_emb_, l.as<bf16_t>(), CIN, T, o);
    o.out = cur.get(); o.mode = kern::OutMode::AddF32;
    linear_any(branch_before_, b.as<bf16_t>(), D, T, o);
  }
  const std::vector<AttItem> items{{0, T, &c}};
  for (size_t k = 0; k < branch_after_.size(); k++) {
    run_blocks({{cur.as<float>(), T, &segs, it.c->cs.as<float>(), &items, nullptr, true}}, L_ + (int)k, L_ + (int)k + 1);
    kern::f32_to_bf16(cur.as<float>(), b.as<bf16_t>(), (int64_t)T * D, st_main());
    out.emplace_back((size_t)T * D * 4);
    kern::GemmOut o;
    o.out = out.back().get(); o.ldo = D; o.mode = kern::OutMode::StoreF32;
    linear_any(branch_after_[k], b.as<bf16_t>(), D, T, o);
  }
}

AnimaCtrl::One AnimaDiT::control(const std::string& file, const std::vector<float>& x, float strength) const {
  if (!loaded_) FAIL("DiT not loaded");
  const SafeTensors st(file);
  std::string name;
  for (auto& [k, t] : st.all())
    if (const std::string e = "control_embedder.proj.weight"; k.size() >= e.size() && k.compare(k.size() - e.size(), e.size(), e) == 0) name = k.substr(0, k.size() - 7);
  if (name.empty()) FAIL("%s has no control_embedder", file.c_str());
  std::vector<float> w = st.to_f32(name + ".weight"), b = st.has(name + ".bias") ? st.to_f32(name + ".bias") : std::vector<float>(D_, 0.f);
  if (w.size() != (size_t)D_ * CIN || b.size() != (size_t)D_) FAIL("%s: a control_embedder of another width", file.c_str());
  std::vector<uint16_t> w16(w.size()), x16(x.size());
  for (size_t i = 0; i < w.size(); i++) w16[i] = f2bf(w[i] * strength);
  for (size_t i = 0; i < x.size(); i++) x16[i] = f2bf(x[i]);
  for (float& v : b) v *= strength;
  AnimaCtrl::One o{frag_linear(w16, WT::BF16, D_, CIN), upload(b), upload(x16)};
  sync();
  return o;
}

void AnimaDiT::build_ref(const std::vector<RefIn>& refs, int th, int tw, int at, const std::vector<float>& mode, const AnimaCond& empty, const std::vector<float>* strengths, AnimaRef& out) {
  if (!loaded_) FAIL("DiT not loaded");
  if (!mode.empty() && (int)mode.size() != D_) FAIL("SnapRef: a mode of %zu numbers for a model of width %d", mode.size(), D_);
  const int D = D_;
  int R = 0;
  std::vector<AttItem> items;
  const std::shared_ptr<const AnimaCond> seen = at_level(empty, 0.f);
  std::vector<float> cs;
  std::vector<std::vector<float>> st;          // of each picture: the LoRAs it is read with, its mode's row
  std::vector<Mod> mods(refs.size());
  std::vector<Seg> segs;
  out.pics.clear();
  out.bias.clear();
  for (size_t i = 0; i < refs.size(); i++) {
    const RefIn& r = refs[i];
    R = (R + 15) / 16 * 16;                    // (a picture starts on a whole sixteen; nothing sees the rows between)
    cs.resize((size_t)R * HD, 0.f);
    items.push_back({R, r.h * r.w, seen.get()});
    const auto mid = [](int all, int own) { return (float)nearbyint(all / 2.0 - own / 2.0); };  // (Python's round)
    const std::vector<float> c = rope_grid(r.h, r.w, (float)at, mid(th, r.h), mid(tw, r.w));
    cs.insert(cs.end(), c.begin(), c.end());
    out.pics.push_back({R, r.h * r.w, r.first});
    st.push_back(strengths_of(r.strengths ? r.strengths : strengths));
    const std::vector<float>& row = r.mode ? *r.mode : mode;
    if (!row.empty() && (int)row.size() != D_) FAIL("SnapRef: a mode of %zu numbers for a model of width %d", row.size(), D_);
    size_t like = 0;                           // (pictures read alike share a segment)
    while (like < i && !(st[like] == st[i] && (refs[like].mode ? *refs[like].mode : mode) == row)) like++;
    if (like == i) modulation(0.f, mods[i], st[i], row.empty() ? nullptr : &row);
    const Mod* m = &mods[like];
    const int end = R + (r.h * r.w + 15) / 16 * 16;
    if (!segs.empty() && segs.back().m == m) segs.back().n = end - segs.back().r0;
    else segs.push_back({R, end - R, m, (int)i});
    R += r.h * r.w;
  }
  if (!R) FAIL("no reference pictures");
  segs.back().n = R - segs.back().r0;
  DBuf x((size_t)R * D * 4), dcs = upload(cs);
  if (refs.size() > 1) x.zero();
  for (size_t i = 0; i < refs.size(); i++) {
    const int n = items[i].n;
    auto er = uniform_run(st[i], n);
    LoraRun::Use use(er.get());
    DBuf lb((size_t)n * CIN * 2);
    kern::f32_to_bf16(refs[i].x, lb.as<bf16_t>(), (int64_t)n * CIN, st_main());
    kern::GemmOut o;
    o.out = x.as<float>() + (size_t)items[i].r0 * D; o.ldo = D; o.mode = kern::OutMode::StoreF32;
    small_fwd(x_emb, lb.as<bf16_t>(), CIN, n, o);
  }
  out.t.clear();
  out.t.resize(L_);
  out.R = R;
  LoraRun run;
  if (lora_.dynamic()) {
    for (size_t i = 0; i < refs.size(); i++) run.add(items[i].r0, (i + 1 < refs.size() ? items[i + 1].r0 : R) - items[i].r0, st[i]);
    run.upload_all();
  }
  run_blocks({{x.as<float>(), R, &segs, dcs.as<float>(), &items, lora_.dynamic() ? &run : nullptr, true}}, 0, -1, &out);
  sync();
}

void AnimaDiT::forward_batch(const std::vector<Item>& items) {
  if (!loaded_) FAIL("DiT not loaded");
  const int nI = (int)items.size();
  if (nI == 0) return;
  if (mods_.size() > 32) mods_.clear();
  const int D = D_;
  std::vector<std::vector<float>> st(nI);
  std::vector<const Mod*> mods(nI, nullptr);
  std::vector<int> nreal(nI);
  std::vector<std::shared_ptr<const AnimaCond>> seen(nI);
  for (int i = 0; i < nI; i++) {
    const Item& it = items[i];
    const AnimaCond& c = *it.c;
    seen[i] = at_level(c, it.sigma);
    if (it.h * it.w != c.T) FAIL("conditioning prepared for %d image tokens, got %d", c.T, it.h * it.w);
    st[i] = strengths_of(it.strengths);
    mods[i] = &mod_for(it.sigma, st[i]);
    nreal[i] = c.T;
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
      const AnimaCond& c = *items[i].c;
      // consecutive items at one timestep with the same LoRA strengths share a segment (one launch of each op)
      if (k > 0 && o.segs.back().m == mods[i] && st[i] == st[idx[k - 1]]) o.segs.back().n += o.nalloc[k];
      else o.segs.push_back({o.r0[k], o.nalloc[k], mods[i], k});
      if (n > 1)
        HIP_CHECK(hipMemcpyAsync(o.dcs.as<float>() + (size_t)o.r0[k] * HD, c.cs.get(), (size_t)nreal[i] * HD * 4,
                                 hipMemcpyDeviceToDevice, st_main()));
      o.att.push_back({o.r0[k], nreal[i], seen[i].get(), items[i].lites, items[i].sigma, items[i].ref, items[i].ref_bias, items[i].pic_bias});
      if (hints_ && !(*hints_)[i].empty()) o.att.back().hints = &(*hints_)[i], o.att.back().hint_strength = items[i].hints->strength;
      if (items[i].regions) {
        o.att.back().regions = items[i].regions;
        for (const AnimaCond* c : items[i].regions->c) {
          if (c->T != nreal[i]) FAIL("a region's prompt prepared for %d image tokens, not %d", c->T, nreal[i]);
          o.att.back().more.push_back(at_level(*c, items[i].sigma));
        }
      }
      if (lora_.dynamic()) o.run.add(o.r0[k], o.nalloc[k], st[i]);
    }
    o.run.upload_all();
  };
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
    const AnimaCond& c = *it.c;
    auto er = uniform_run(st[i], c.T);
    LoraRun::Use use(er.get());
    DBuf lb((size_t)c.T * CIN * 2);
    kern::f32_to_bf16(it.x, lb.as<bf16_t>(), (int64_t)c.T * CIN, st_main());
    kern::GemmOut o;
    o.out = x.as<float>() + (size_t)r0[i] * D; o.ldo = D; o.mode = kern::OutMode::StoreF32;
    small_fwd(x_emb, lb.as<bf16_t>(), CIN, c.T, o);
    if (it.ctrl)
      for (auto& k : it.ctrl->all) {
        o.mode = kern::OutMode::AddF32; o.bias = k.b.as<float>();
        small_fwd(k.w, k.x.as<bf16_t>(), CIN, c.T, o);
      }
  }
  std::vector<std::vector<DBuf>> hints(nI);
  for (int i = 0; i < nI; i++) {
    if (!items[i].hints || items[i].hints->strength == 0.f) continue;
    if (branch_after_.empty()) FAIL("a control picture without its branch");
    const std::vector<Seg> own{{0, nreal[i], mods[i], 0}};
    make_hints(items[i], *seen[i], x.as<float>() + (size_t)r0[i] * D, own, hints[i]);
  }
  hints_ = &hints;
  struct Done { const std::vector<std::vector<DBuf>>** p; ~Done() { *p = nullptr; } } done{&hints_};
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
  run_cached(x, D, L_, cr, runner);
  g_prof.report("step");
  for (int i = 0; i < nI; i++) {
    const int T = items[i].c->T;
    DBuf xn((size_t)T * D * 2);
    kern::QuantArgs qa;
    qa.x = x.as<float>() + (size_t)r0[i] * D; qa.ldx = D; qa.M = T; qa.K = D; qa.pro = kern::Pro::LayerNormAB;
    qa.vec = mods[i]->af.as<float>(); qa.vec2 = mods[i]->bf.as<float>(); qa.eps = 1e-6f; qa.group = 0; qa.q = nullptr;
    qa.xo = xn.as<bf16_t>(); qa.ldxo = D;
    kern::quant_rows(qa, st_main());
    kern::GemmOut o;
    o.out = items[i].v_out; o.ldo = CIN; o.mode = kern::OutMode::StoreF32;
    auto frun = uniform_run(st[i], T);
    LoraRun::Use use(frun.get());
    small_fwd(fin, xn.as<bf16_t>(), D, T, o);
  }
}

}  // namespace korat
