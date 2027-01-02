#include "models/qwen3vl.h"
#include "runtime/datapath/codec/pak/pak.h"
#include "models/host_rows.h"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <functional>
#include <map>
#include <nlohmann/json.hpp>
#include <random>
#include "arch/llm_kernels.h"
#include "core/gguf.h"
#include "runtime/sched/recur.h"
#include "runtime/ops.h"

namespace korat {

// vision tower GEMM on bf16 rows (activation per the vision precision)
void Qwen3VL::lin_fwd(const Linear& lin, const bf16_t* x, int64_t ldx, int M, const kern::GemmOut& o) const {
  linear_any(lin, x, ldx, M, o, vis_.act(lin.wt));
}

void Qwen3VL::drop_vision() {
  if (vblocks_.empty()) return;
  size_t vb = patch.bytes() + merger_.fc1.bytes() + merger_.fc2.bytes();
  for (auto& B : vblocks_) vb += B.qkv.bytes() + B.proj.bytes() + B.fc1.bytes() + B.fc2.bytes();
  for (auto& m : ds_mergers_) vb += m.fc1.bytes() + m.fc2.bytes();
  bytes_ -= std::min(bytes_, vb);
  vblocks_.clear();
  ds_mergers_.clear();
  merger_ = Merger();
  patch = Linear();
}

void Qwen3VL::set_vision_precision(const StagePrec& p) {
  vis_ = p;
  if (vision_loaded() && p.conv() != vconv_) drop_vision();  // stored differently: reload on next use
}

void Qwen3VL::set_mmproj(const std::string& path) {
  if (path == mmproj_) return;
  mmproj_ = path;
  if (vst_) {  // the loaded tower came from another file
    drop_vision();
    vst_.reset();
  }
}

std::string Qwen3VL::mode_desc() const {
  Linear l;  // weight format of the decoder layers as last loaded
  l.wt = lw_;
  l.group = lg_;
  const std::string w = lw_ == WT::GG ? strf("W gguf %s / A %s", gg_mix_.c_str(), kern::dt_name(lm_.act(WT::GG)))
                                       : prec_desc(l, lm_);
  const int ns = stack_.n_streamed();
  return w + (ns ? strf(", %d/%d layers streamed", ns, c_.layers) : "");
}

void Qwen3VL::load_layer(int i, Layer& L) {
  GgTuneScope gg_scope(gg_tune_);
  const SafeTensors& st = *st_;
  const std::string p = tp_ + strf("layers.%d.", i);
  const float nadd = c_.hybrid && !lcpp_ ? 1.f : 0.f;  // Qwen3.5 RMSNorms scale by (1 + w) (llama.cpp: added already)
  L.linear = st.find(p + "linear_attn.A_log") || st.find(p + "linear_attn.A");
  if (L.linear) {
    const std::string q = p + "linear_attn.";
    L.qkv = load_linear_cat(st, {q + "in_proj_qkv", q + "in_proj_z"}, conv_);
    L.o = load_linear(st, q + "out_proj", conv_);
    if (const TInfo* a = st.find(q + "in_proj_a.weight"); a && a->dt == DT::F8E4M3) {
      // (files whose every matrix is fp8: these two rows of numbers are made bf16)
      std::vector<uint16_t> w;
      for (const char* n : {"in_proj_a", "in_proj_b"}) {
        std::vector<float> v = st.to_f32(q + n + ".weight"), by;
        for (const char* k : {".weight_scale", ".scale_weight"})
          if (st.has(q + n + k)) by = st.to_f32(q + n + k);
        const size_t rows = (size_t)st.info(q + n + ".weight").shape[0], K = v.size() / rows;
        for (size_t i = 0; i < v.size(); i++) w.push_back(f2bf(by.empty() ? v[i] : v[i] * by[by.size() == rows ? i / K : 0]));
        L.ab.K = (int)K;
      }
      L.ab.N = (int)(w.size() / L.ab.K);
      L.ab.wt = WT::BF16;
      L.ab.w = upload(w, false);
    } else {
      L.ab = load_linear_cat(st, {q + "in_proj_a", q + "in_proj_b"}, WConv{WT::BF16});
    }
    if (L.ab.quantized() || L.ab.group) FAIL("%s: quantised in_proj_a / in_proj_b are not supported", path_.c_str());
    {
      auto w = st.to_f32(q + "conv1d.weight");  // [C, 1, 4]
      L.conv_w = DBuf(w.size() * 4, false);
      h2d(L.conv_w.get(), w.data(), w.size() * 4);
    }
    if (st.has(q + "A_log")) L.A_log = load_vec_f32(st, q + "A_log");
    else L.A = load_vec_f32(st, q + "A");
    L.dt_bias = load_vec_f32(st, q + "dt_bias");
    L.gnorm = load_vec_f32(st, q + "norm.weight");
  } else {
    L.qkv = load_linear_cat(st, {p + "self_attn.q_proj", p + "self_attn.k_proj", p + "self_attn.v_proj"}, conv_);
    L.o = load_linear(st, p + "self_attn.o_proj", conv_);
    L.qn = load_vec_f32(st, p + "self_attn.q_norm.weight", 0, nadd);
    L.kn = load_vec_f32(st, p + "self_attn.k_norm.weight", 0, nadd);
  }
  L.bare = !st.has(p + "mlp.down_proj.weight") && !st.has(p + "mlp.down_proj._weight_qdata");  // (Anima 3.8B's cut Qwen3.5-4B: the last layer is its attention alone)
  if (!L.bare) {
    L.gate_up = load_linear_swiglu(st, p + "mlp.gate_proj", p + "mlp.up_proj", conv_);
    L.down = load_linear(st, p + "mlp.down_proj", conv_);
    lw_ = L.down.wt;
    lg_ = L.down.group;
  }
  L.ln1 = load_vec_f32(st, p + "input_layernorm.weight", 0, nadd);
  if (!L.bare) L.ln2 = load_vec_f32(st, p + "post_attention_layernorm.weight", 0, nadd);
}

// the decoder layers for the data path's stack: a unit = a layer's five weight matrices (empty ones too: the reload
// source gives all five); streamed layers start in the model file (their small tensors come with the first read)
struct Qwen3VL::LayerSource : datapath::UnitSource {
  Qwen3VL* m;
  explicit LayerSource(Qwen3VL* m) : m(m) {}
  int units() const override { return m->c_.layers; }
  std::vector<datapath::WeightStream::Part> parts(int u) override {
    Layer& L = m->layers_[u];
    std::vector<datapath::WeightStream::Part> p;
    for (Linear* l : {&L.qkv, &L.o, &L.gate_up, &L.down, &L.ab}) p.push_back({&l->w, &l->wext, 0, 0});
    return p;
  }
  void load(int u) override { m->load_layer(u, m->layers_[u]); }
  std::vector<size_t> load_meta(int u) override {
    const SafeTensors& st = *m->st_;
    m->layers_[u].linear = st.find(m->tp_ + strf("layers.%d.linear_attn.A_log", u)) || st.find(m->tp_ + strf("layers.%d.linear_attn.A", u));
    return {};  // laid out by its first read
  }
  void reload(int u, std::vector<DBuf>& out) override { m->reload_layer(u, out); }
};

void Qwen3VL::load_head() {
  // GGUF files without output.weight tie the head to the embeddings
  auto name = [&](const SafeTensors& f) { return f.has("lm_head.weight") || !f.is_gguf() ? std::string("lm_head") : tp_ + "embed_tokens"; };
  if (st_->has(name(*st_) + ".weight") || head_file_.empty()) {
    if (st_->has(name(*st_) + ".weight")) lm_head = load_linear(*st_, name(*st_), conv_, false);
    return;
  }
  const SafeTensors h(head_file_);
  for (auto& [k, t] : h.all())
    if (k == "lm_head.weight" || (k.size() > 15 && k.compare(k.size() - 15, 15, ".lm_head.weight") == 0)) {
      lm_head = load_linear(h, k.substr(0, k.size() - 7), conv_, false);
      sync();
      if (lm_head.N != c_.vocab || lm_head.K != c_.hidden) FAIL("%s: a head of %d x %d for a model of %d words, %d wide", head_file_.c_str(), lm_head.N, lm_head.K, c_.vocab, c_.hidden);
      return;
    }
  FAIL("%s has no lm_head.weight", head_file_.c_str());
}

void Qwen3VL::load(const std::string& path, const WConv& conv, bool need_lm_head, size_t budget) {
  if (loaded_ && path == path_ && conv == conv_ && max_layers_ == loaded_max_ && loras_fit()) {
    if (need_lm_head && !lm_head.w) {
      GgTuneScope gg_scope(gg_tune_);
      load_head();
      bytes_ += lm_head.bytes();
    }
    return;
  }
  unload();
  head_file_ = want_head_;
  Timer t;
  gg_tune_ = std::make_shared<GgTune>();
  GgTuneScope gg_scope(gg_tune_);  // the decoder's GGUF linears share one throughput-path threshold
  conv_ = conv;
  st_ = std::make_unique<SafeTensors>(path);
  SafeTensors& st = *st_;
  path_ = path;
  gguf_ = st.is_gguf();
  lcpp_ = gguf_ && st.has("token_embd.weight");
  const std::string arch = gguf_ ? st.meta("general.architecture") : "";
  if (gguf_)
    for (auto& kv : st.metadata())
      if (kv.first.rfind("prism.hadamard", 0) == 0)  // rotated weights, out_proj columns in another head order
        FAIL("%s: Hadamard-rotated GGUF (%s) is not supported", path.c_str(), kv.first.c_str());
  if (st.has("model.language_model.embed_tokens.weight")) tp_ = "model.language_model.";
  else if (st.has("language_model.embed_tokens.weight")) tp_ = "language_model.";  // Qwen3VLModel (no lm_head)
  else if (st.has("model.embed_tokens.weight")) tp_ = "model.";
  else if (st.has("embed_tokens.weight")) tp_ = "";  // (a text model saved without its head: Qwen3-Embedding)
  else FAIL("%s does not look like a Qwen3-VL / Qwen3.5 checkpoint%s", path.c_str(),
            gguf_ ? strf(" (GGUF architecture '%s')", arch.c_str()).c_str() : "");
  if (loras_ = want_loras_; !loras_.empty()) {
    // names: "layers.3.mlp.down_proj" behind whatever stands before it (peft's wrapper, ComfyUI's "text_encoders.transformer.model.")
    LoraNames n;
    n.module = [](const SafeTensors&) {
      return [](std::string m) {
        const size_t at = m.find("layers.");
        return m.find("visual.") != std::string::npos || at == std::string::npos ? m : m.substr(at);
      };
    };
    n.at = [&](const SafeTensors& f, const std::string& m) -> std::vector<LoraRows> {
      return f.has(tp_ + m + ".weight") || f.has(tp_ + m + "._weight_qdata") ? std::vector<LoraRows>{{tp_ + m}} : std::vector<LoraRows>{};
    };
    n.own = [](const std::string& k) { return k.find("lm_head.") != std::string::npos; };
    LoraSet set;
    set.open(loras_, n, st, true);
    set.change(st);
    for (auto& f : set.files())
      for (size_t i = 0; i < f.left.size() && i < 4; i++) LOGW("lora %s: %s not applied", f.spec.path.c_str(), f.left[i].c_str());
    LOGI("%zu LoRA%s into the text encoder's weights", loras_.size(), loras_.size() > 1 ? "s" : "");
  }
  c_ = VLConfig();
  // shape-derived config
  const TInfo& emb = st.info(tp_ + "embed_tokens.weight");
  c_.vocab = (int)emb.shape[0];
  c_.hidden = (int)emb.shape[1];
  c_.layers = 0;
  while (st.has(tp_ + strf("layers.%d.input_layernorm.weight", c_.layers))) c_.layers++;
  loaded_max_ = max_layers_;
  if (max_layers_ > 0 && c_.layers > max_layers_) {
    LOGI("%s: running the first %d of its %d decoder layers", path.c_str(), max_layers_, c_.layers);
    c_.layers = max_layers_;
  }
  int first_attn = -1;
  for (int i = 0; i < c_.layers && first_attn < 0; i++)
    if (st.has(tp_ + strf("layers.%d.self_attn.q_norm.weight", i))) first_attn = i;
  if (first_attn < 0) FAIL("%s: no attention layers", path.c_str());
  const bool a_log = st.find(tp_ + "layers.0.linear_attn.A_log") != nullptr;
  c_.hybrid = a_log || st.find(tp_ + "layers.0.linear_attn.A");
  const std::string a0 = tp_ + strf("layers.%d.self_attn.", first_attn);
  auto rows = [&](const std::string& prefix) {  // output rows of a linear in any format
    if (st.find(prefix + ".weight.quant_state.bitsandbytes__nf4")) return linear_nk(st, prefix).first;  // packed codes
    const TInfo* t = st.find(prefix + ".weight");
    if (!t) t = &st.info(prefix + "._weight_qdata");
    return (int)t->shape[0];
  };
  c_.head_dim = (int)st.info(a0 + "q_norm.weight").shape[0];
  c_.kv_heads = rows(a0 + "k_proj") / c_.head_dim;
  c_.ffn = rows(tp_ + "layers.0.mlp.gate_proj");
  if (c_.hybrid) {
    // Qwen3.5: q_proj carries [q | gate] per head; RoPE on head_dim / 4 dims, MRoPE sections 11/11/10
    c_.heads = rows(a0 + "q_proj") / (2 * c_.head_dim);
    c_.rot_dim = c_.head_dim / 4;
    c_.rope_theta = 10000000.f;
    c_.mrope[0] = 11; c_.mrope[1] = 11; c_.mrope[2] = 10;
    c_.lin_nv = (int)st.info(tp_ + (a_log ? "layers.0.linear_attn.A_log" : "layers.0.linear_attn.A")).shape[0];
    c_.lin_dv = (int)st.info(tp_ + "layers.0.linear_attn.norm.weight").shape[0];
    c_.lin_dk = 128;
    const int cdim = (int)st.info(tp_ + "layers.0.linear_attn.conv1d.weight").shape[0];
    c_.lin_nk = (cdim - c_.lin_nv * c_.lin_dv) / (2 * c_.lin_dk);
    c_.image_token = 248056; c_.video_token = -1; c_.vision_start = 248053; c_.vision_end = 248054;
  } else {
    c_.heads = rows(a0 + "q_proj") / c_.head_dim;
    c_.rot_dim = c_.head_dim;
  }
  if (lcpp_) {  // hyperparameters the GGUF states (the shapes above give the rest)
    auto num = [&](const char* key) { return st.meta(arch + key); };
    if (auto v = num(".rope.freq_base"); !v.empty()) c_.rope_theta = std::stof(v);
    if (auto v = num(".attention.layer_norm_rms_epsilon"); !v.empty()) c_.eps = std::stof(v);
    if (auto v = num(".rope.dimension_sections"); !v.empty())
      sscanf(v.c_str(), "%d,%d,%d", &c_.mrope[0], &c_.mrope[1], &c_.mrope[2]);
    if (auto v = num(".rope.dimension_count"); !v.empty()) c_.rot_dim = std::stoi(v);
    if (c_.hybrid) {
      if (auto v = num(".ssm.state_size"); !v.empty()) c_.lin_dk = std::stoi(v);
      const int cdim = (int)st.info(tp_ + "layers.0.linear_attn.conv1d.weight").shape[0];
      c_.lin_nk = (cdim - c_.lin_nv * c_.lin_dv) / (2 * c_.lin_dk);
    }
  }
  theta_file_ = c_.rope_theta;
  if (theta_override_ > 0.f) c_.rope_theta = theta_override_;
  vtiled_ = lcpp_ && c_.hybrid;  // llama.cpp stores the value heads tiled (only matters when nk < nv)
  const float nadd = c_.hybrid && !lcpp_ ? 1.f : 0.f;  // Qwen3.5 RMSNorms scale by (1 + w) (llama.cpp: added already)
  // embeddings stay on the host (mmap)
  emb_data_ = st.data(emb);
  emb_i8_ = emb.dt == DT::I8 && !gguf_;
  emb_group_ = 0;
  emb_gg_ = -1;
  if (emb_i8_) {
    emb_scale_ = st.to_f32(tp_ + "embed_tokens.weight_scale");
    if (emb_scale_.size() == 1) emb_scale_.assign(c_.vocab, emb_scale_[0]);
    if (const TInfo* cq = st.find(tp_ + "embed_tokens.comfy_quant")) {
      auto j = nlohmann::json::parse(st.str_u8(cq->name));
      if (j.value("convrot", false)) emb_group_ = j.value("convrot_groupsize", 256);
    }
  } else if (gguf_ && emb.dt != DT::BF16) {  // any ggml type: rows dequantised on the host per lookup
    if (emb.gg < 0 || !gguf::info(emb.gg).name) FAIL("%s: unsupported embedding type", path.c_str());
    emb_gg_ = emb.gg;
    emb_rb_ = gguf::row_bytes(emb.gg, c_.hidden);
  } else if (!host_row_ok(emb.dt)) {
    FAIL("%s: unsupported embedding type", path.c_str());
  } else if (emb.dt == DT::F8E4M3) {
    for (const char* k : {".weight_scale", ".scale_weight"})
      if (st.has(tp_ + "embed_tokens" + k)) emb_scale_ = st.to_f32(tp_ + "embed_tokens" + k);
    if (emb_scale_.size() == 1) emb_scale_.assign(c_.vocab, emb_scale_[0]);
  }
  emb_dt_ = emb.dt;
  gg_mix_.clear();
  if (gguf_) {  // block types of the decoder linears by bytes, for mode_desc
    std::map<std::string, size_t> by;
    size_t tot = 0;
    const std::string pre = tp_ + "layers.";
    for (auto it = st.all().lower_bound(pre); it != st.all().end() && it->first.rfind(pre, 0) == 0; ++it)
      if (it->second.gg >= 0 && gguf::quant_type(it->second.gg)) {
        by[gguf::name(it->second.gg)] += it->second.nbytes;
        tot += it->second.nbytes;
      }
    std::vector<std::pair<size_t, std::string>> v;
    for (auto& [n, b] : by) v.push_back({b, n});
    std::sort(v.rbegin(), v.rend());
    for (auto& [b, n] : v) gg_mix_ += strf("%s%s %.0f%%", gg_mix_.empty() ? "" : "+", n.c_str(), 100.0 * b / std::max<size_t>(tot, 1));
  }
  stack_.clear();
  layers_.clear();
  layers_.resize(c_.layers);
  {
    // bytes of each decoder layer on the GPU (quantised weights as stored, 16-bit ones converted per conv_; GGUF
    // layers differ in their types)
    datapath::UnitStack::Fit fit;
    fit.free = budget;
    if (budget == 0) fit.force = c_.layers;  // every layer streamed
    fit.what = "text encoder";
    stack_.begin(std::make_shared<LayerSource>(this), datapath::UnitStack::plan(block_bytes(st, tp_ + "layers.", c_.layers, conv_), fit),
                 false);
    UploadBatch batch;  // all resident layers' reads queued at once
    {
      UploadBatch::Use use(batch);
      for (int i = 0; i < c_.layers; i++) stack_.load(i);
      if (need_lm_head) load_head();
    }
    batch.wait();
  }
  stack_.finish();
  const int n_streamed = stack_.n_streamed();
  if (st.has(tp_ + "norm.weight")) final_norm = load_vec_f32(st, tp_ + "norm.weight", 0, nadd);
  // the vision tower is loaded on first use (load_vision): text-only prompts don't need its VRAM
  sync();
  {  // the decoder's GGUF throughput-path threshold, timed on its first resident layers (a hybrid stack's both kinds)
    std::vector<const Linear*> probe;
    for (int i = 0, n = 0; i < c_.layers && n < 4; i++)
      if (!stack_.streamed(i)) {
        for (const Linear* l : {&layers_[i].qkv, &layers_[i].o, &layers_[i].gate_up, &layers_[i].down}) probe.push_back(l);
        n++;
      }
    gg_calibrate(*gg_tune_, probe, path);
  }
  bytes_ = lm_head.bytes() + stack_.slot_bytes();
  for (auto& L : layers_)
    bytes_ += L.qkv.bytes() + L.o.bytes() + L.gate_up.bytes() + L.down.bytes() + L.ab.bytes() + L.conv_w.size();
  path_ = path;
  loaded_ = true;
  LOGI("%s loaded from %s: %d layers%s (%d streamed from RAM), hidden %d, heads %d/%d x %d, vision %d blocks (%.2f GiB on GPU)%s in %.0f ms",
       c_.hybrid ? "Qwen3.5" : "Qwen3-VL", path.c_str(), c_.layers, c_.hybrid ? " (3/4 Gated DeltaNet)" : "", n_streamed,
       c_.hidden, c_.heads, c_.kv_heads, c_.head_dim, c_.v_layers, bytes_ / 1073741824.0,
       gguf_ ? (", GGUF " + gg_mix_).c_str() : "", t.ms());
}

void Qwen3VL::unload() {
  stack_.clear();
  layers_.clear();
  vblocks_.clear();
  ds_mergers_.clear();
  merger_ = Merger();
  patch = Linear();
  lm_head = Linear();
  final_norm.reset();
  pos_table_.clear();
  emb_scale_.clear();
  emb_data_ = nullptr;
  emb_gg_ = -1;
  vst_.reset();
  st_.reset();
  gguf_ = lcpp_ = vtiled_ = false;
  gg_mix_.clear();
  loras_.clear();
  head_file_.clear();
  loaded_ = false;
  path_.clear();
  bytes_ = 0;
}

void Qwen3VL::park() {
  if (!loaded_) return;
  drop_vision();
  stack_.ws().demote(SIZE_MAX);
  stack_.ws().release_slots();
  bytes_ = lm_head.bytes();  // what stays on the GPU: the head, the layers' small tensors
  for (auto& L : layers_)
    bytes_ += L.qkv.bytes() + L.o.bytes() + L.gate_up.bytes() + L.down.bytes() + L.ab.bytes() + L.conv_w.size();
}

// the reload source of layer i: its weight matrices into fresh buffers; the first read also leaves the layer's small
// tensors and linear metadata in layers_[i] (resident from then on)
void Qwen3VL::reload_layer(int i, std::vector<DBuf>& out) {
  Layer tmp;
  load_layer(i, tmp);
  out.clear();
  for (Linear* p : {&tmp.qkv, &tmp.o, &tmp.gate_up, &tmp.down, &tmp.ab}) out.push_back(std::move(p->w));
  if (!layers_[i].ln1) layers_[i] = std::move(tmp);
}

std::vector<float> Qwen3VL::embed_rows(const std::vector<int>& ids) {
  const int K = c_.hidden;
  std::vector<float> out((size_t)ids.size() * K);
  for (size_t r = 0; r < ids.size(); r++) {
    const int id = ids[r];
    if (id < 0 || id >= c_.vocab) FAIL("token id %d out of range", id);
    float* o = out.data() + r * K;
    if (emb_i8_) {
      const int8_t* q = (const int8_t*)emb_data_ + (size_t)id * K;
      const float s = emb_scale_[id];
      for (int k = 0; k < K; k++) o[k] = q[k] * s;
      if (emb_group_) hadamard_inplace(o, K, emb_group_);
    } else if (emb_gg_ >= 0) {
      gguf::dequant_row(emb_gg_, emb_data_ + (size_t)id * emb_rb_, o, K);
    } else {
      host_row(emb_dt_, emb_data_, id, K, o);
      if (emb_dt_ == DT::F8E4M3 && !emb_scale_.empty())
        for (int k = 0; k < K; k++) o[k] *= emb_scale_[id];
    }
  }
  return out;
}

std::vector<float> Qwen3VL::mrope_table(const std::vector<int>& p3, int n) {
  const int half = c_.rot_dim / 2;
  std::vector<double> inv(half);
  std::vector<int> axis(half);
  for (int j = 0; j < half; j++) {
    inv[j] = pow((double)c_.rope_theta, -2.0 * j / c_.rot_dim);
    axis[j] = 0;
    if (j % 3 == 1 && j < 3 * c_.mrope[1]) axis[j] = 1;
    else if (j % 3 == 2 && j < 3 * c_.mrope[2]) axis[j] = 2;
  }
  std::vector<float> cs((size_t)n * half * 2);
  for (int t = 0; t < n; t++)
    for (int j = 0; j < half; j++) {
      const double a = p3[t * 3 + axis[j]] * inv[j];
      cs[((size_t)t * half + j) * 2] = (float)cos(a);
      cs[((size_t)t * half + j) * 2 + 1] = (float)sin(a);
    }
  return cs;
}

void Qwen3VL::merger_fwd(const Merger& m, const float* x, int n4, float* out) {
  const int vh = c_.v_hidden, wide = vh * 4;
  DBuf xn((size_t)n4 * wide * 2), h((size_t)n4 * wide * 2);
  if (m.post) kern::layernorm(x, false, wide, n4, wide, m.nw.as<float>(), m.nb.as<float>(), 1e-6f, xn.as<bf16_t>(), wide, st_main());
  else kern::layernorm(x, false, vh, n4 * 4, vh, m.nw.as<float>(), m.nb.as<float>(), 1e-6f, xn.as<bf16_t>(), vh, st_main());
  kern::GemmOut o;
  o.out = h.get(); o.ldo = wide; o.mode = kern::OutMode::StoreBF16; o.act = kern::Act::GeluErf;
  lin_fwd(m.fc1, xn.as<bf16_t>(), wide, n4, o);
  o.out = out; o.ldo = m.fc2.N; o.mode = kern::OutMode::StoreF32; o.act = kern::Act::None;
  lin_fwd(m.fc2, h.as<bf16_t>(), wide, n4, o);
}

// GGUF models keep the vision tower in a separate mmproj file (llama.cpp "clip", projector qwen3vl_merger)
size_t Qwen3VL::vision_load_bytes() {
  if (vision_loaded() || !st_) return 0;
  const SafeTensors& st = vision_file();
  const bool own = &st == st_.get();  // (the checkpoint's own tower: its visual.* tensors; an mmproj: all of it)
  size_t b = 0;
  for (auto& kv : st.all())
    if (!own || kv.first.find("visual.") != std::string::npos) b += kv.second.nbytes;
  return b;
}

size_t Qwen3VL::encode_bytes(int n, const std::vector<VLImage>& images) const {
  size_t rows = 0, most = 0;  // the pictures' rows; the patches of the largest one
  for (const VLImage& v : images) {
    const size_t p = (size_t)v.w * v.h / 256;
    rows += p / 4;
    most = std::max(most, p);
  }
  const size_t H = c_.hidden, nkv = (size_t)c_.kv_heads * c_.head_dim, nq = (size_t)c_.heads * c_.head_dim;
  const size_t kv = (size_t)c_.layers * nkv * 4, act = H * 10 + (nq + 2 * nkv) * 2 + nq * 4 + (size_t)c_.ffn * 4;
  return n * (kv + act) + rows * H * 4 * (1 + c_.deepstack.size()) + most * 1152 * 32;
}

const SafeTensors& Qwen3VL::vision_file() {
  // the checkpoint's own tower when the file has one (safetensors, GGUFs with the Hugging Face names)
  if (!gguf_ || st_->has("model.visual.patch_embed.proj.weight") || st_->has("visual.patch_embed.proj.weight"))
    return *st_;
  if (vst_) return *vst_;
  auto usable = [&](const SafeTensors& f, std::string* why) {
    if (!f.is_gguf() || f.meta("general.type") != "mmproj" || !f.has("model.visual.patch_embed.proj.weight.t0")) {
      if (why) *why = "not a vision mmproj GGUF";
      return false;
    }
    const char* want = "qwen3vl_merger";
    if (f.meta("clip.projector_type") != want) {
      if (why) *why = strf("projector '%s' (expected %s)", f.meta("clip.projector_type").c_str(), want);
      return false;
    }
    if (f.meta("clip.vision.projection_dim") != std::to_string(c_.hidden)) {
      if (why) *why = strf("projection dim %s, model hidden %d", f.meta("clip.vision.projection_dim").c_str(), c_.hidden);
      return false;
    }
    return true;
  };
  std::string p = mmproj_;
  if (p.empty()) {  // a GGUF named *mmproj* next to the model that fits it
    namespace fs = std::filesystem;
    std::vector<std::string> cand;
    std::error_code ec;
    for (auto& e : fs::directory_iterator(fs::path(path_).parent_path(), ec)) {
      const std::string own = pak::model_name(e.path().string());
      std::string n = fs::path(own).filename().string();
      std::transform(n.begin(), n.end(), n.begin(), [](unsigned char ch) { return (char)tolower(ch); });
      if (n.find("mmproj") != std::string::npos && n.size() > 5 && n.compare(n.size() - 5, 5, ".gguf") == 0 &&
          e.is_regular_file(ec))
        cand.push_back(own);
    }
    std::sort(cand.begin(), cand.end());
    for (auto& c : cand) {
      try {
        if (usable(SafeTensors(c), nullptr)) {
          p = c;
          break;
        }
      } catch (const std::exception&) {
      }
    }
    if (p.empty()) FAIL("%s has no vision tower: images need its mmproj GGUF (none found next to it)", path_.c_str());
    LOGI("vision tower from %s", p.c_str());
  }
  auto f = std::make_unique<SafeTensors>(p);
  std::string why;
  if (!usable(*f, &why)) FAIL("%s cannot serve as the vision tower of %s: %s", p.c_str(), path_.c_str(), why.c_str());
  vst_ = std::move(f);
  return *vst_;
}

void Qwen3VL::load_vision() {
  if (vision_loaded() || !st_) return;
  Timer t;
  gg_tune_v_ = std::make_shared<GgTune>();
  GgTuneScope gg_scope(gg_tune_v_);  // the vision tower's GGUF linears share their own threshold
  vconv_ = vis_.conv();
  const SafeTensors& st = vision_file();
  const std::string vp = st.has("model.visual.patch_embed.proj.weight") || st.has("model.visual.patch_embed.proj.weight.t0")
                             ? "model.visual."
                             : "visual.";
  if (st.is_gguf()) {
    if (auto v = st.meta("clip.vision.attention.head_count"); !v.empty()) c_.v_heads = std::stoi(v);
    if (auto v = st.meta("clip.vision.spatial_merge_size"); !v.empty()) c_.merge = std::stoi(v);
  }
  {
    std::vector<float> w;
    if (st.has(vp + "patch_embed.proj.weight.t0")) {
      // GGUF: the Conv3d's two temporal slices as [1152, 3, 16, 16] each; interleave back to [1152, 3, 2, 16, 16]
      const TInfo& p0 = st.info(vp + "patch_embed.proj.weight.t0");
      c_.v_hidden = (int)p0.shape[0];
      c_.tpatch = 2;
      c_.patch = (int)p0.shape[2];
      const auto w0 = st.to_f32(vp + "patch_embed.proj.weight.t0"), w1 = st.to_f32(vp + "patch_embed.proj.weight.t1");
      if (w1.size() != w0.size()) FAIL("%s: patch embedding slices differ in size", st.path().c_str());
      const size_t inner = (size_t)c_.patch * c_.patch, oc = w0.size() / inner;  // (out, in channel) pairs
      w.resize(w0.size() * 2);
      for (size_t r = 0; r < oc; r++) {
        std::copy_n(w0.data() + r * inner, inner, w.data() + (r * 2) * inner);
        std::copy_n(w1.data() + r * inner, inner, w.data() + (r * 2 + 1) * inner);
      }
    } else {
      const TInfo& pw = st.info(vp + "patch_embed.proj.weight");  // [1152, 3, 2, 16, 16]; GGUF knows four axes: [3456, 2, 16, 16] (unsloth's), [1152, 6, 16, 16]
      c_.v_hidden = (int)st.info(vp + "patch_embed.proj.bias").numel();
      c_.patch = (int)pw.shape.back();
      c_.tpatch = (int)(pw.numel() / ((int64_t)c_.v_hidden * 3 * c_.patch * c_.patch));
      w = st.to_f32(vp + "patch_embed.proj.weight");
    }
    std::vector<uint16_t> hb(w.size());
    for (size_t i = 0; i < w.size(); i++) hb[i] = f2bf(w[i]);
    patch.N = c_.v_hidden;
    patch.K = (int)(w.size() / c_.v_hidden);
    patch.w = DBuf(hb.size() * 2, false);
    h2d(patch.w.get(), hb.data(), hb.size() * 2);
    patch.bias = load_vec_f32(st, vp + "patch_embed.proj.bias");
    pos_table_ = st.to_f32(vp + "pos_embed.weight");
    c_.v_grid = (int)lrint(sqrt((double)st.info(vp + "pos_embed.weight").shape[0]));
  }
  c_.v_layers = 0;
  while (st.has(vp + strf("blocks.%d.norm1.weight", c_.v_layers))) c_.v_layers++;
  if (c_.v_layers == 24 && !c_.deepstack.empty()) c_.deepstack = {5, 11, 17};  // (Qwen3-VL-2B's and -4B's tower; the larger ones': 27 blocks, 8, 16, 24)
  vblocks_.resize(c_.v_layers);
  UploadBatch batch;  // all blocks' reads queued at once
  UploadBatch::Use use(batch);
  for (int i = 0; i < c_.v_layers; i++) {
    const std::string p = vp + strf("blocks.%d.", i);
    VBlock& B = vblocks_[i];
    B.qkv = load_linear(st, p + "attn.qkv", vconv_);
    B.proj = load_linear(st, p + "attn.proj", vconv_);
    B.fc1 = load_linear(st, p + "mlp.linear_fc1", vconv_);
    B.fc2 = load_linear(st, p + "mlp.linear_fc2", vconv_);
    B.n1w = load_vec_f32(st, p + "norm1.weight");
    B.n1b = load_vec_f32(st, p + "norm1.bias");
    B.n2w = load_vec_f32(st, p + "norm2.weight");
    B.n2b = load_vec_f32(st, p + "norm2.bias");
  }
  c_.v_ffn = vblocks_[0].fc1.N;
  if (st.meta("clip.vision.attention.head_count").empty()) c_.v_heads = 16;
  auto load_merger = [&](const std::string& p, bool post) {
    Merger m;
    m.post = post;
    m.fc1 = load_linear(st, p + "linear_fc1", vconv_);
    m.fc2 = load_linear(st, p + "linear_fc2", vconv_);
    m.nw = load_vec_f32(st, p + "norm.weight");
    m.nb = load_vec_f32(st, p + "norm.bias");
    return m;
  };
  merger_ = load_merger(vp + "merger.", false);
  c_.v_out = merger_.fc2.N;
  ds_mergers_.clear();
  if (st.is_gguf() && st.meta("general.type") == "mmproj") {  // DeepStack taps: the mmproj's v.deepstack.<block>.*
    c_.deepstack.clear();
    for (auto it = st.all().lower_bound("v.deepstack."); it != st.all().end() && it->first.rfind("v.deepstack.", 0) == 0; ++it) {
      const int b = std::stoi(it->first.substr(12));
      if (std::find(c_.deepstack.begin(), c_.deepstack.end(), b) == c_.deepstack.end()) c_.deepstack.push_back(b);
    }
    std::sort(c_.deepstack.begin(), c_.deepstack.end());
  }
  for (int i = 0; st.has(vp + strf("deepstack_merger_list.%d.norm.weight", i)); i++)
    ds_mergers_.push_back(load_merger(vp + strf("deepstack_merger_list.%d.", i), true));
  if (ds_mergers_.empty()) c_.deepstack.clear();  // Qwen3.5: no DeepStack
  if (ds_mergers_.size() != c_.deepstack.size()) FAIL("unexpected deepstack merger count %zu", ds_mergers_.size());
  batch.wait();
  sync();
  gg_calibrate(*gg_tune_v_, {&vblocks_[0].qkv, &vblocks_[0].proj, &vblocks_[0].fc1, &vblocks_[0].fc2},
               st.path(), "vision tower");
  size_t vb = patch.bytes() + merger_.fc1.bytes() + merger_.fc2.bytes();
  for (auto& B : vblocks_) vb += B.qkv.bytes() + B.proj.bytes() + B.fc1.bytes() + B.fc2.bytes();
  for (auto& m : ds_mergers_) vb += m.fc1.bytes() + m.fc2.bytes();
  bytes_ += vb;
  LOGI("vision tower loaded (%d blocks, %s, %.2f GiB) in %.0f ms", c_.v_layers, prec_desc(vblocks_[0].fc1, vis_).c_str(),
       vb / 1073741824.0, t.ms());
}

Qwen3VL::VisionOut Qwen3VL::vision(const VLImage& img) {
  load_vision();
  if (!img.next.empty() && (img.next.size() != img.rgb.size() || c_.hybrid)) FAIL("two frames of %zu and %zu bytes as one block", img.rgb.size(), img.next.size());
  const int ps = c_.patch, mg = c_.merge, tp = c_.tpatch;
  if (img.w % (ps * mg) || img.h % (ps * mg)) FAIL("vision input %dx%d not a multiple of %d", img.w, img.h, ps * mg);
  const int gh = img.h / ps, gw = img.w / ps, n = gh * gw, vh = c_.v_hidden;
  const int K = 3 * tp * ps * ps;
  // ---- patchify (merge-block order), normalise to [-1, 1] ----
  std::vector<uint16_t> pix((size_t)n * K);
  std::vector<int> prow(n), pcol(n);
  {
    int idx = 0;
    for (int bh = 0; bh < gh / mg; bh++)
      for (int bw = 0; bw < gw / mg; bw++)
        for (int mh = 0; mh < mg; mh++)
          for (int mw = 0; mw < mg; mw++, idx++) {
            const int r = bh * mg + mh, cc = bw * mg + mw;
            prow[idx] = r; pcol[idx] = cc;
            uint16_t* o = pix.data() + (size_t)idx * K;
            for (int ch = 0; ch < 3; ch++)
              for (int t = 0; t < tp; t++)
                for (int py = 0; py < ps; py++)
                  for (int px = 0; px < ps; px++) {
                    const uint8_t v = (t && !img.next.empty() ? img.next : img.rgb)[((size_t)(r * ps + py) * img.w + (cc * ps + px)) * 3 + ch];
                    o[((ch * tp + t) * ps + py) * ps + px] = f2bf((v / 255.f - 0.5f) / 0.5f);
                  }
          }
  }
  // ---- patch embed + interpolated position embedding ----
  DBuf x((size_t)n * vh * 4);
  {
    DBuf dp = upload(pix);
    kern::GemmOut o;
    o.out = x.get(); o.ldo = vh; o.mode = kern::OutMode::StoreF32;
    lin_fwd(patch, dp.as<bf16_t>(), K, n, o);
    const int G = c_.v_grid;
    std::vector<float> pe((size_t)n * vh, 0.f);
    for (int i = 0; i < n; i++) {
      const float sy = gh > 1 ? prow[i] * (float)(G - 1) / (gh - 1) : 0.f;
      const float sx = gw > 1 ? pcol[i] * (float)(G - 1) / (gw - 1) : 0.f;
      const int y0 = (int)floorf(sy), x0 = (int)floorf(sx);
      const float dy = sy - y0, dx = sx - x0;
      const int ys[2] = {std::min(y0, G - 1), std::min(y0 + 1, G - 1)};
      const int xs[2] = {std::min(x0, G - 1), std::min(x0 + 1, G - 1)};
      const float wy[2] = {1 - dy, dy}, wx[2] = {1 - dx, dx};
      float* o = pe.data() + (size_t)i * vh;
      for (int a = 0; a < 2; a++)
        for (int b = 0; b < 2; b++) {
          const float wgt = wy[a] * wx[b];
          if (wgt == 0.f) continue;
          const float* src = pos_table_.data() + (size_t)(ys[a] * G + xs[b]) * vh;
          for (int k = 0; k < vh; k++) o[k] += wgt * bf2f(f2bf(src[k]));
        }
    }
    DBuf dpe = upload(pe);
    kern::axpby(dpe.as<float>(), 1.f, x.as<float>(), 1.f, (int64_t)n * vh, st_main());
  }
  // ---- 2D rotary: pairs (i, i + hd/2), first quarter of frequencies on rows, second on columns ----
  const int hd = vh / c_.v_heads, half = hd / 2, q4 = half / 2;
  std::vector<float> cs((size_t)n * half * 2);
  for (int i = 0; i < n; i++)
    for (int j = 0; j < half; j++) {
      const int jj = j < q4 ? j : j - q4;
      const double inv = pow(10000.0, -2.0 * jj / (double)half);
      const double a = (j < q4 ? prow[i] : pcol[i]) * inv;
      cs[((size_t)i * half + j) * 2] = (float)cos(a);
      cs[((size_t)i * half + j) * 2 + 1] = (float)sin(a);
    }
  DBuf dcs = upload(cs);
  // ---- blocks ----
  VisionOut out;
  out.n = n / (mg * mg);
  out.gh = gh / mg;
  out.gw = gw / mg;
  DBuf xn((size_t)n * vh * 2), qkv((size_t)n * 3 * vh * 2), q((size_t)n * vh * 2), k((size_t)n * vh * 2),
      att((size_t)n * vh * 2), hb((size_t)n * c_.v_ffn * 2);
  kern::AttnArgs at;
  at.q = q.as<bf16_t>(); at.q_ts = vh; at.q_hs = hd;
  at.ka = k.as<bf16_t>(); at.a_ts = vh; at.a_hs = hd; at.lenA = n;
  at.kb = at.ka; at.b_ts = vh; at.b_hs = hd; at.lenB = 0;
  at.o = att.as<bf16_t>(); at.o_ts = vh; at.o_hs = hd;
  at.Mq = n; at.heads = c_.v_heads; at.heads_per_kv = 1; at.d = hd; at.scale = 1.f / sqrtf((float)hd);
  // V in rows, for the ring kernels turned into V^T (zero past the last key: the rows after V's are)
  const int ring = sched::enc_attn(at), vpad = ring >= 0 ? (n + 63) / 64 * 64 : n;
  DBuf v((size_t)vpad * vh * 2), vt;
  if (ring >= 0) {
    if (vpad > n) HIP_CHECK(hipMemsetAsync(v.as<bf16_t>() + (size_t)n * vh, 0, (size_t)(vpad - n) * vh * 2, st_main()));
    vt = DBuf((size_t)vpad * vh * 2);
    at.v_trans = true; at.va = vt.as<bf16_t>(); at.a_vds = vpad; at.a_vhs = (int64_t)hd * vpad;
  } else {
    at.va = at.vb = v.as<bf16_t>();
  }
  for (int l = 0; l < c_.v_layers; l++) {
    const VBlock& B = vblocks_[l];
    kern::layernorm(x.get(), false, vh, n, vh, B.n1w.as<float>(), B.n1b.as<float>(), 1e-6f, xn.as<bf16_t>(), vh, st_main());
    kern::GemmOut o;
    o.out = qkv.get(); o.ldo = 3 * vh; o.mode = kern::OutMode::StoreBF16;
    lin_fwd(B.qkv, xn.as<bf16_t>(), vh, n, o);
    kern::QKVArgs qa;
    qa.qkv = qkv.as<bf16_t>(); qa.ld = 3 * vh; qa.M = n; qa.Hq = c_.v_heads; qa.Hk = c_.v_heads; qa.D = hd;
    qa.cs = dcs.as<float>(); qa.rope_half = 1;
    qa.q = q.as<bf16_t>(); qa.ldq = vh; qa.k = k.as<bf16_t>(); qa.ldk = vh; qa.v = v.as<bf16_t>(); qa.ldv = vh;
    kern::qkv_norm_rope(qa, st_main());
    if (ring >= 0) {
      kern::transpose_bf16(v.as<bf16_t>(), vpad, vh, vh, vt.as<bf16_t>(), vpad, st_main());
      kern::attention_enc(at, ring, st_main());
    } else {
      rt::attention(at, st_main());
    }
    o.out = x.get(); o.ldo = vh; o.mode = kern::OutMode::AddF32;
    lin_fwd(B.proj, att.as<bf16_t>(), vh, n, o);
    kern::layernorm(x.get(), false, vh, n, vh, B.n2w.as<float>(), B.n2b.as<float>(), 1e-6f, xn.as<bf16_t>(), vh, st_main());
    o.out = hb.get(); o.ldo = c_.v_ffn; o.mode = kern::OutMode::StoreBF16; o.act = kern::Act::GeluTanh;
    lin_fwd(B.fc1, xn.as<bf16_t>(), vh, n, o);
    o.out = x.get(); o.ldo = vh; o.mode = kern::OutMode::AddF32; o.act = kern::Act::None;
    lin_fwd(B.fc2, hb.as<bf16_t>(), c_.v_ffn, n, o);
    if (const char* dd = getenv("KORAT_DUMP_DIR")) {
      auto hx = download<float>(x.get(), (size_t)n * vh);
      FILE* fp = fopen(strf("%s/vis_b%d.f32", dd, l).c_str(), "wb");
      fwrite(hx.data(), 4, hx.size(), fp);
      fclose(fp);
    }
    for (size_t d = 0; d < c_.deepstack.size(); d++)
      if (c_.deepstack[d] == l) {
        DBuf f((size_t)out.n * c_.v_out * 4);
        merger_fwd(ds_mergers_[d], x.as<float>(), out.n, f.as<float>());
        out.ds.push_back(std::move(f));
      }
  }
  out.emb = DBuf((size_t)out.n * c_.v_out * 4);
  merger_fwd(merger_, x.as<float>(), out.n, out.emb.as<float>());
  if (const char* dd = getenv("KORAT_DUMP_DIR")) {
    auto save = [&](const char* name, const DBuf& b, size_t cnt) {
      auto h = download<float>(b.get(), cnt);
      FILE* fp = fopen(strf("%s/%s.f32", dd, name).c_str(), "wb");
      fwrite(h.data(), 4, h.size(), fp);
      fclose(fp);
    };
    save("vis_emb", out.emb, (size_t)out.n * c_.v_out);
    for (size_t i = 0; i < out.ds.size(); i++) save(strf("vis_ds%zu", i).c_str(), out.ds[i], (size_t)out.n * c_.v_out);
    save("vis_last", x, (size_t)n * vh);
  }
  return out;
}

void Qwen3VL::kv_alloc(KV& kv, int cap) {
  kv.cap = cap;
  kv.len = 0;
  kv.k.clear(); kv.v.clear(); kv.conv.clear(); kv.rec.clear();
  const int C = 2 * c_.lin_nk * c_.lin_dk + c_.lin_nv * c_.lin_dv;
  kern::AttnArgs at{};
  at.Mq = 1; at.heads = c_.heads; at.heads_per_kv = c_.heads / c_.kv_heads; at.d = c_.head_dim; at.o_hs = c_.head_dim;
  kv.vt = sched::enc_attn(at) >= 0 ? (cap + 63) / 64 * 64 : 0;
  const size_t vrows = kv.vt ? kv.vt : cap;
  for (int l = 0; l < c_.layers; l++) {
    if (layers_[l].linear) {
      kv.k.emplace_back(); kv.v.emplace_back();
      kv.conv.emplace_back((size_t)3 * C * 4);
      kv.conv.back().zero();
      kv.rec.emplace_back((size_t)c_.lin_nv * c_.lin_dk * c_.lin_dv * 4);
      kv.rec.back().zero();
    } else {
      kv.k.emplace_back((size_t)cap * c_.kv_heads * c_.head_dim * 2);
      kv.v.emplace_back(vrows * c_.kv_heads * c_.head_dim * 2);
      kv.conv.emplace_back(); kv.rec.emplace_back();
    }
  }
}

void Qwen3VL::text_fwd(DBuf& x, int M, const float* cs, KV& kv, const std::vector<std::pair<const int*, int>>& ds_pos,
                       const std::vector<const DBuf*>& ds_feat, bool causal, const std::vector<int>* taps, float* tap_out,
                       int keys) {
  const int Hd = c_.hidden, hd = c_.head_dim, nq = c_.heads * hd, nkv = c_.kv_heads * hd;
  int nlayers = c_.layers;
  auto tap = [&](int idx) {  // hidden_states[idx] = x now
    if (!taps) return;
    const int nt = (int)taps->size();
    for (int j = 0; j < nt; j++)
      if ((*taps)[j] == idx)
        HIP_CHECK(hipMemcpy2DAsync(tap_out + (size_t)j * Hd, (size_t)nt * Hd * 4, x.get(), (size_t)Hd * 4, (size_t)Hd * 4, M,
                                   hipMemcpyDeviceToDevice, st_main()));
  };
  if (taps) {
    int deepest = 0;
    for (int t : *taps) {
      if (t < 0 || t > c_.layers) FAIL("hidden-state tap %d outside 0..%d", t, c_.layers);
      deepest = std::max(deepest, t);
    }
    nlayers = deepest;
    tap(0);
  }
  const int qw = c_.hybrid ? 2 * nq : nq;  // q (+ gate) columns of the fused projection
  const int start = kv.len;
  if (start + M > kv.cap) FAIL("KV cache overflow (%d + %d > %d)", start, M, kv.cap);
  const FewRows few(M <= 8);  // (a GGUF file's decode steps)
  QAct qa;
  DBuf qkv((size_t)M * (qw + 2 * nkv) * 2), q((size_t)M * nq * 2), o((size_t)M * nq * 2), h((size_t)M * c_.ffn * 2);
  // DeltaNet scratch
  const int KD = c_.lin_nk * c_.lin_dk, VD = c_.lin_nv * c_.lin_dv;
  DBuf mz, ab, dq, dk, dv, dqk, dg, dor, dout;
  bool any_linear = false;
  for (auto& L : layers_) any_linear |= L.linear;
  if (any_linear) {
    mz = DBuf((size_t)M * (2 * KD + 2 * VD) * 2);
    ab = DBuf((size_t)M * 2 * c_.lin_nv * 2);
    dq = DBuf((size_t)M * KD * 4); dk = DBuf((size_t)M * KD * 4); dv = DBuf((size_t)M * VD * 4);
    dqk = DBuf((size_t)M * c_.lin_nk * 4); dg = DBuf((size_t)M * c_.lin_nv * 2 * 4);
    dor = DBuf((size_t)M * VD * 4); dout = DBuf((size_t)M * VD * 2);
  }
  // V^T cache: the pass's rows of V, zero ones after them up to the next 64 keys (what the ring kernels read past the last key)
  const int vrows = kv.vt ? (start + M + 63) / 64 * 64 - start : M;
  DBuf vrow;
  if (kv.vt) {
    vrow = DBuf((size_t)vrows * nkv * 2);
    if (vrows > M) HIP_CHECK(hipMemsetAsync(vrow.as<bf16_t>() + (size_t)M * nkv, 0, (size_t)(vrows - M) * nkv * 2, st_main()));
  }
  DBuf hi;
  if (causal && M > 1) {
    std::vector<int> v(M);
    for (int i = 0; i < M; i++) v[i] = std::min(start + i + 1, keys);
    hi = upload(v);
  }
  for (int l = 0; l < nlayers; l++) {
    stack_.acquire(l);  // a streamed layer's weights in their VRAM slot (no-op when resident)
    const Layer& L = layers_[l];
    kern::GemmOut go;
    if (L.linear) {
      // ---- Gated DeltaNet ----
      quant_act(qa, x.get(), Hd, M, Hd, kern::Pro::RMSNormW, L.ln1.as<float>(), c_.eps, L.qkv, lm_.act(L.qkv.wt), true);
      go.out = mz.get(); go.ldo = 2 * KD + 2 * VD; go.mode = kern::OutMode::StoreBF16;
      linear(L.qkv, qa, go);
      // in_proj_a / in_proj_b (2 nv rows, 16-bit): a GEMV at decode (the tiled GEMM ran 2 workgroups, 30 us)
      if (!L.ab.bias && kern::gemv_supported(WT::BF16, L.ab.wt, M, L.ab.K)) {
        kern::GemvA g;
        g.x = qa.xbp; g.ldx = qa.ldb; g.xt = WT::BF16;
        g.w = L.ab.wp(); g.ldw = L.ab.wld(); g.wl = L.ab.wl; g.wt = L.ab.wt; g.sw = L.ab.ws.as<float>();
        g.M = M; g.N = L.ab.N; g.K = L.ab.K;
        g.out = ab.get(); g.ldo = 2 * c_.lin_nv; g.mode = kern::OutMode::StoreBF16;
        kern::gemv(g, st_main());
      } else {
        kern::GemmOut ga;
        ga.out = ab.get(); ga.ldo = 2 * c_.lin_nv; ga.mode = kern::OutMode::StoreBF16;
        linear_any(L.ab, qa.xbp, qa.ldb, M, ga);
      }
      kern::DeltaArgs d;
      d.mixed = mz.as<bf16_t>(); d.ldm = 2 * KD + 2 * VD;
      d.ab = ab.as<bf16_t>(); d.ldab = 2 * c_.lin_nv;
      d.z = mz.as<bf16_t>() + 2 * KD + VD; d.ldz = 2 * KD + 2 * VD;
      d.conv_w = L.conv_w.as<float>(); d.conv_state = kv.conv[l].as<float>();
      d.A_log = L.A_log ? L.A_log.as<float>() : nullptr; d.A = L.A ? L.A.as<float>() : nullptr;
      d.v_tiled = vtiled_;
      d.dt_bias = L.dt_bias.as<float>(); d.norm_w = L.gnorm.as<float>();
      d.state = kv.rec[l].as<float>();
      d.q = dq.as<float>(); d.k = dk.as<float>(); d.v = dv.as<float>(); d.qk = dqk.as<float>();
      d.gates = dg.as<float>(); d.o = dor.as<float>();
      d.out = dout.as<bf16_t>(); d.ldo = VD;
      d.M = M; d.nk = c_.lin_nk; d.nv = c_.lin_nv; d.dk = c_.lin_dk; d.dv = c_.lin_dv; d.eps = c_.eps;
      sched::recur_plan(d);
      DBuf met(d.free ? kern::delta_met_bytes(d.nk) : 0);
      if (d.free) d.ring = met.as<float>();
      kern::delta_rule(d, st_main());
      quant_act(qa, dout.get(), VD, M, VD, kern::Pro::BF16, nullptr, 0.f, L.o, lm_.act(L.o.wt));
      go.out = x.get(); go.ldo = Hd; go.mode = kern::OutMode::AddF32;
      linear(L.o, qa, go);
    } else {
      quant_act(qa, x.get(), Hd, M, Hd, kern::Pro::RMSNormW, L.ln1.as<float>(), c_.eps, L.qkv, lm_.act(L.qkv.wt));
      const int ld = qw + 2 * nkv;
      go.out = qkv.get(); go.ldo = ld; go.mode = kern::OutMode::StoreBF16;
      linear(L.qkv, qa, go);
      bf16_t* kd = kv.k[l].as<bf16_t>() + (size_t)start * nkv;
      bf16_t* vd = kv.vt ? vrow.as<bf16_t>() : kv.v[l].as<bf16_t>() + (size_t)start * nkv;
      if (c_.hybrid) {
        kern::QKNormArgs qk;
        qk.q_in = qkv.as<bf16_t>(); qk.ldq_in = ld; qk.q_hs_in = 2 * hd;
        qk.k_in = qkv.as<bf16_t>() + qw; qk.ldk_in = ld;
        qk.M = M; qk.Hq = c_.heads; qk.Hk = c_.kv_heads; qk.D = hd; qk.rot = c_.rot_dim;
        qk.qw = L.qn.as<float>(); qk.kw = L.kn.as<float>(); qk.eps = c_.eps; qk.cs = cs;
        qk.q = q.as<bf16_t>(); qk.ldq = nq; qk.k = kd; qk.ldk = nkv;
        kern::qk_norm_rope(qk, st_main());
        HIP_CHECK(hipMemcpy2DAsync(vd, (size_t)nkv * 2, qkv.as<bf16_t>() + qw + nkv, (size_t)ld * 2, (size_t)nkv * 2, M,
                                   hipMemcpyDeviceToDevice, st_main()));
      } else {
        kern::QKVArgs qk;
        qk.qkv = qkv.as<bf16_t>(); qk.ld = ld; qk.M = M; qk.Hq = c_.heads; qk.Hk = c_.kv_heads; qk.D = hd;
        qk.qw = L.qn.as<float>(); qk.kw = L.kn.as<float>(); qk.eps = c_.eps; qk.cs = cs; qk.rope_half = 1;
        qk.q = q.as<bf16_t>(); qk.ldq = nq;
        qk.k = kd; qk.ldk = nkv;
        qk.v = vd; qk.ldv = nkv;
        kern::qkv_norm_rope(qk, st_main());
      }
      kern::AttnArgs at;
      at.q = q.as<bf16_t>(); at.q_ts = nq; at.q_hs = hd;
      at.ka = kv.k[l].as<bf16_t>(); at.va = kv.v[l].as<bf16_t>(); at.a_ts = nkv; at.a_hs = hd; at.lenA = start + M;
      at.kb = at.ka; at.vb = at.va; at.b_ts = nkv; at.b_hs = hd; at.lenB = 0;
      at.o = o.as<bf16_t>(); at.o_ts = nq; at.o_hs = hd;
      at.Mq = M; at.heads = c_.heads; at.heads_per_kv = c_.heads / c_.kv_heads; at.d = hd; at.scale = 1.f / sqrtf((float)hd);
      at.kv_hi = hi ? hi.as<int>() : nullptr;
      if (kv.vt) {
        kern::transpose_bf16(vd, vrows, nkv, nkv, kv.v[l].as<bf16_t>() + start, kv.vt, st_main());
        at.v_trans = true; at.vb = nullptr; at.a_vds = kv.vt; at.a_vhs = hd * kv.vt;
        kern::attention_enc(at, sched::enc_attn(at), st_main());
      } else {
        rt::attention(at, st_main());
      }
      if (c_.hybrid)  // output gate: o *= sigmoid(gate), the gate sits after each head's q
        kern::sigmoid_gate(o.as<bf16_t>(), nq, qkv.as<bf16_t>() + hd, ld, 2 * hd, M, c_.heads, hd, st_main());
      quant_act(qa, o.get(), nq, M, nq, kern::Pro::BF16, nullptr, 0.f, L.o, lm_.act(L.o.wt));
      go.out = x.get(); go.ldo = Hd; go.mode = kern::OutMode::AddF32;
      linear(L.o, qa, go);
    }
    if (!L.bare) {
      quant_act(qa, x.get(), Hd, M, Hd, kern::Pro::RMSNormW, L.ln2.as<float>(), c_.eps, L.gate_up, lm_.act(L.gate_up.wt));
      linear_swiglu(L.gate_up, qa, h.get(), c_.ffn, false);
      quant_act(qa, h.get(), c_.ffn, M, c_.ffn, kern::Pro::BF16, nullptr, 0.f, L.down, lm_.act(L.down.wt));
      go.out = x.get(); go.ldo = Hd; go.mode = kern::OutMode::AddF32;
      linear(L.down, qa, go);
    }
    if (l < (int)ds_feat.size()) tap(l + 1);
    if (l < (int)ds_feat.size())
      for (size_t i = 0; i < ds_pos.size(); i++)
        kern::scatter_add_rows(ds_feat[l][i].as<float>(), Hd, ds_pos[i].first, ds_pos[i].second, x.as<float>(), Hd, Hd,
                               st_main());
    if (const char* dd = getenv("KORAT_DUMP_DIR")) {
      if (M > 1 && (l < 4 || l % 8 == 0 || l >= c_.layers - 4)) {
        auto hh = download<float>(x.get(), (size_t)M * Hd);
        FILE* fp = fopen(strf("%s/text_l%d.f32", dd, l).c_str(), "wb");
        fwrite(hh.data(), 4, hh.size(), fp);
        fclose(fp);
      }
    }
    if (l >= (int)ds_feat.size()) tap(l + 1);
    stack_.release(l);
  }
  kv.len = start + M;
}

void Qwen3VL::prepare(const std::vector<int>& ids, const std::vector<VLImage>& images, DBuf& x, std::vector<int>& p3,
                      std::vector<VisionOut>& vis, std::vector<int>& img_rows) {
  const int n = (int)ids.size();
  for (auto& im : images) vis.push_back(vision(im));
  auto emb = embed_rows(ids);
  x = upload(emb);
  p3.assign((size_t)n * 3, 0);
  int pos = 0;
  size_t img = 0;
  img_rows.clear();
  for (int i = 0; i < n;) {
    if (ids[i] != c_.image_token && ids[i] != c_.video_token) {
      p3[i * 3] = p3[i * 3 + 1] = p3[i * 3 + 2] = pos++;
      i++;
      continue;
    }
    int j = i;
    while (j < n && ids[j] == ids[i]) j++;
    if (img >= vis.size()) FAIL("more image placeholder runs than images");
    const VisionOut& v = vis[img];
    if (j - i != v.n) FAIL("image %zu: %d placeholders but %d vision tokens", img, j - i, v.n);
    for (int t = 0; t < v.n; t++) {
      const int r = t / v.gw, c = t % v.gw;
      p3[(i + t) * 3] = pos;
      p3[(i + t) * 3 + 1] = pos + r;
      p3[(i + t) * 3 + 2] = pos + c;
      img_rows.push_back(i + t);
    }
    pos += std::max(v.gh, v.gw);
    img++;
    i = j;
  }
  if (img != vis.size()) FAIL("%zu images but %zu placeholder runs", vis.size(), img);
}

// the pictures' rows into the prompt's, their DeepStack features by layer
Qwen3VL::Seen Qwen3VL::place_pictures(std::vector<VisionOut>& vis, const std::vector<int>& img_rows, DBuf& x) {
  Seen s;
  const int Hd = c_.hidden;
  size_t off = 0;
  for (auto& v : vis) {
    s.rows.push_back(upload(std::vector<int>(img_rows.begin() + off, img_rows.begin() + off + v.n)));
    off += v.n;
    kern::scatter_rows(v.emb.as<float>(), Hd, s.rows.back().as<int>(), v.n, x.as<float>(), Hd, Hd, st_main());
    s.pos.push_back({s.rows.back().as<int>(), v.n});
  }
  if (vis.empty()) return s;
  s.lay.resize(c_.deepstack.size());
  for (size_t l = 0; l < s.lay.size(); l++) {
    for (auto& v : vis) s.lay[l].push_back(std::move(v.ds[l]));
    s.feat.push_back(s.lay[l].data());
  }
  return s;
}

DBuf Qwen3VL::encode(const std::vector<int>& prompt, const std::vector<VLImage>& images, bool final_norm_out, const Pad& pad) {
  if (!loaded_) FAIL("Qwen3-VL not loaded");
  const int real = (int)prompt.size();
  std::vector<int> ids = prompt;
  if (pad.rows > real) {
    if (c_.hybrid) FAIL("padding rows need an attention-only text encoder; %s", path_.c_str());
    ids.resize(pad.rows, pad.id);
  }
  DBuf x;
  std::vector<int> p3, img_rows;
  std::vector<VisionOut> vis;
  prepare(ids, images, x, p3, vis, img_rows);
  const int n = (int)ids.size(), Hd = c_.hidden;
  for (const OwnRows& r : own_) {  // (textual inversions: in place of what these tokens stand for)
    if (r.at < 0 || r.v.size() % Hd || r.at + (int)(r.v.size() / Hd) > real) FAIL("an embedding of %zu values at token %d of %d", r.v.size(), r.at, real);
    h2d(x.as<float>() + (size_t)r.at * Hd, r.v.data(), r.v.size() * 4);
  }
  own_.clear();
  if (pad.pos >= 0) std::fill(p3.begin() + (size_t)real * 3, p3.end(), pad.pos);
  // place image embeddings, gather deepstack features per image
  std::vector<DBuf> rows_d;
  std::vector<std::pair<const int*, int>> ds_pos;
  size_t off = 0;
  for (auto& v : vis) {
    std::vector<int> r(img_rows.begin() + off, img_rows.begin() + off + v.n);
    off += v.n;
    rows_d.push_back(upload(r));
    kern::scatter_rows(v.emb.as<float>(), Hd, rows_d.back().as<int>(), v.n, x.as<float>(), Hd, Hd, st_main());
    ds_pos.push_back({rows_d.back().as<int>(), v.n});
  }
  std::vector<std::vector<DBuf>> lay(c_.deepstack.size());
  std::vector<const DBuf*> ds_feat;
  for (size_t l = 0; l < c_.deepstack.size() && !vis.empty(); l++) {
    for (auto& v : vis) lay[l].push_back(std::move(v.ds[l]));
    ds_feat.push_back(lay[l].data());
  }
  KV kv;
  kv_alloc(kv, n);
  auto cs = mrope_table(p3, n);
  DBuf dcs = upload(cs);
  if (const char* dd = getenv("KORAT_DUMP_DIR")) {
    auto h = download<float>(x.get(), (size_t)n * Hd);
    FILE* fp = fopen(strf("%s/text_in.f32", dd).c_str(), "wb");
    fwrite(h.data(), 4, h.size(), fp);
    fclose(fp);
    FILE* fq = fopen(strf("%s/p3.i32", dd).c_str(), "wb");
    fwrite(p3.data(), 4, p3.size(), fq);
    fclose(fq);
  }
  text_fwd(x, n, dcs.as<float>(), kv, ds_pos, ds_feat, true, nullptr, nullptr, n > real ? real : INT_MAX);
  if (final_norm_out) {  // HF last_hidden_state: RMSNorm with the final weights, fp32
    if (!final_norm) FAIL("%s has no final norm (truncated text encoder)", path_.c_str());
    auto hx = download<float>(x.get(), (size_t)n * Hd);
    auto w = download<float>(final_norm.get(), Hd);
    for (int r = 0; r < n; r++) {
      float* v = hx.data() + (size_t)r * Hd;
      double ss = 0;
      for (int k = 0; k < Hd; k++) ss += (double)v[k] * v[k];
      const float rs = (float)(1.0 / sqrt(ss / Hd + c_.eps));
      for (int k = 0; k < Hd; k++) v[k] = v[k] * rs * w[k];
    }
    h2d(x.get(), hx.data(), hx.size() * 4);
  }
  sync();
  return x;
}

DBuf Qwen3VL::encode_taps(const std::vector<int>& prompt, const std::vector<int>& taps, const Pad& pad, const std::vector<VLImage>& images) {
  if (!loaded_) FAIL("Qwen3-VL not loaded");
  if (taps.empty()) FAIL("no hidden-state taps");
  const int real = (int)prompt.size();
  std::vector<int> ids = prompt;
  if (pad.rows > real) {
    if (c_.hybrid) FAIL("padding rows need an attention-only text encoder; %s is a Qwen3.5 checkpoint", path_.c_str());
    ids.resize(pad.rows, pad.id);
  }
  DBuf x;
  std::vector<int> p3, img_rows;
  std::vector<VisionOut> vis;
  prepare(ids, images, x, p3, vis, img_rows);
  const int n = (int)ids.size(), Hd = c_.hidden;
  if (pad.pos >= 0) std::fill(p3.begin() + (size_t)real * 3, p3.end(), pad.pos);
  const Seen seen = place_pictures(vis, img_rows, x);
  KV kv;
  kv_alloc(kv, n);
  DBuf dcs = upload(mrope_table(p3, n));
  DBuf out((size_t)n * taps.size() * Hd * 4, false);
  text_fwd(x, n, dcs.as<float>(), kv, seen.pos, seen.feat, true, &taps, out.as<float>(), real);
  sync();
  return out;
}

int Qwen3VL::generate(const std::vector<int>& ids, const std::vector<VLImage>& images, const GenParams& gp,
                      const std::function<bool(int)>& on_token) {
  if (!loaded_) FAIL("Qwen3-VL not loaded");
  if (!lm_head.w) FAIL("this checkpoint has no lm_head; it cannot generate text");
  if (lm_head.N != c_.vocab) FAIL("%s: lm_head has %d rows, the embedding %d", path_.c_str(), lm_head.N, c_.vocab);
  DBuf x;
  std::vector<int> p3, img_rows;
  std::vector<VisionOut> vis;
  prepare(ids, images, x, p3, vis, img_rows);
  const int n = (int)ids.size(), Hd = c_.hidden;
  std::vector<DBuf> rows_d;
  std::vector<std::pair<const int*, int>> ds_pos;
  size_t off = 0;
  for (auto& v : vis) {
    std::vector<int> r(img_rows.begin() + off, img_rows.begin() + off + v.n);
    off += v.n;
    rows_d.push_back(upload(r));
    kern::scatter_rows(v.emb.as<float>(), Hd, rows_d.back().as<int>(), v.n, x.as<float>(), Hd, Hd, st_main());
    ds_pos.push_back({rows_d.back().as<int>(), v.n});
  }
  std::vector<std::vector<DBuf>> lay(c_.deepstack.size());
  std::vector<const DBuf*> ds_feat;
  for (size_t l = 0; l < c_.deepstack.size() && !vis.empty(); l++) {
    for (auto& v : vis) lay[l].push_back(std::move(v.ds[l]));
    ds_feat.push_back(lay[l].data());
  }
  KV kv;
  kv_alloc(kv, n + gp.max_new_tokens + 1);
  Timer tg;
  double t_first = 0;
  // debug: KORAT_TOPK_DUMP=<file> gets the 8 best log-probabilities of every step ("step id:logprob ...")
  FILE* topk = getenv("KORAT_TOPK_DUMP") ? fopen(getenv("KORAT_TOPK_DUMP"), "w") : nullptr;
  {
    auto cs = mrope_table(p3, n);
    DBuf dcs = upload(cs);
    text_fwd(x, n, dcs.as<float>(), kv, ds_pos, ds_feat, true);
  }
  int pos = 0;
  for (int i = 0; i < n; i++) pos = std::max(pos, std::max(p3[i * 3], std::max(p3[i * 3 + 1], p3[i * 3 + 2])));
  pos++;
  std::mt19937_64 rng(gp.seed);
  std::vector<int> generated;
  std::vector<uint8_t> seen_ctx(c_.vocab, 0), seen_gen(c_.vocab, 0);
  for (int id : ids) if (id >= 0 && id < c_.vocab) seen_ctx[id] = 1;
  DBuf logits_d((size_t)c_.vocab * 4);
  QAct qa;
  const float* last = x.as<float>() + (size_t)(n - 1) * Hd;
  DBuf x1;
  for (int step = 0; step < gp.max_new_tokens; step++) {
    // logits of the last position
    const FewRows few(true);
    quant_act(qa, last, Hd, 1, Hd, kern::Pro::RMSNormW, final_norm.as<float>(), c_.eps, lm_head, lm_.act(lm_head.wt));
    kern::GemmOut go;
    go.out = logits_d.get(); go.ldo = c_.vocab; go.mode = kern::OutMode::StoreF32;
    linear(lm_head, qa, go);
    auto lg = download<float>(logits_d.get(), c_.vocab);
    if (step == 0) t_first = tg.ms();
    if (topk) {
      const double mx = *std::max_element(lg.begin(), lg.end());
      double se = 0;
      for (float v : lg) se += exp((double)v - mx);
      std::vector<int> ix(c_.vocab);
      for (int t = 0; t < c_.vocab; t++) ix[t] = t;
      std::partial_sort(ix.begin(), ix.begin() + 8, ix.end(), [&](int a, int b) { return lg[a] > lg[b]; });
      fprintf(topk, "%d", step);
      for (int j = 0; j < 8; j++) fprintf(topk, " %d:%.5f", ix[j], lg[ix[j]] - mx - log(se));
      fprintf(topk, "\n");
    }
    // ---- sampling (CPU) ----
    for (int t = 0; t < c_.vocab; t++) {
      if (gp.repetition_penalty != 1.f && (seen_ctx[t] || seen_gen[t]))
        lg[t] = lg[t] > 0 ? lg[t] / gp.repetition_penalty : lg[t] * gp.repetition_penalty;
      if (gp.presence_penalty != 0.f && seen_gen[t]) lg[t] -= gp.presence_penalty;
    }
    int next;
    if (gp.temperature <= 0.f) {
      next = (int)(std::max_element(lg.begin(), lg.end()) - lg.begin());
    } else {
      std::vector<int> idx(c_.vocab);
      for (int t = 0; t < c_.vocab; t++) idx[t] = t;
      int k = gp.top_k > 0 ? std::min(gp.top_k, c_.vocab) : c_.vocab;
      std::partial_sort(idx.begin(), idx.begin() + k, idx.end(), [&](int a, int b) { return lg[a] > lg[b]; });
      idx.resize(k);
      std::vector<double> p(k);
      const double mx = lg[idx[0]];
      double sum = 0;
      for (int i = 0; i < k; i++) { p[i] = exp((lg[idx[i]] - mx) / gp.temperature); sum += p[i]; }
      for (auto& v : p) v /= sum;
      // top-p
      double cum = 0;
      int keep = k;
      for (int i = 0; i < k; i++) {
        cum += p[i];
        if (cum >= gp.top_p) { keep = i + 1; break; }
      }
      // min-p
      if (gp.min_p > 0.f) {
        const double thr = p[0] * gp.min_p;
        int m = 0;
        while (m < keep && p[m] >= thr) m++;
        keep = std::max(1, m);
      }
      double s2 = 0;
      for (int i = 0; i < keep; i++) s2 += p[i];
      std::uniform_real_distribution<double> U(0.0, s2);
      double r = U(rng), acc = 0;
      next = idx[keep - 1];
      for (int i = 0; i < keep; i++) {
        acc += p[i];
        if (r <= acc) { next = idx[i]; break; }
      }
    }
    generated.push_back(next);
    seen_gen[next] = 1;
    const bool stop = std::find(gp.stop_ids.begin(), gp.stop_ids.end(), next) != gp.stop_ids.end();
    if (!on_token(next) || stop) break;
    // ---- decode one token ----
    auto e = embed_rows({next});
    if (!x1) x1 = DBuf((size_t)Hd * 4);
    h2d(x1.get(), e.data(), (size_t)Hd * 4);
    std::vector<int> pp = {pos, pos, pos};
    pos++;
    auto cs = mrope_table(pp, 1);
    DBuf dcs = upload(cs);
    text_fwd(x1, 1, dcs.as<float>(), kv, {}, {}, false);
    last = x1.as<float>();
  }
  sync();
  if (topk) fclose(topk);
  if (generated.size() > 1)
    LOGI("generate: prefill %d tokens %.0f ms (%.0f tok/s), decode %zu tokens %.1f tok/s, %s", n, t_first,
         n / (t_first / 1e3), generated.size() - 1, (generated.size() - 1) / ((tg.ms() - t_first) / 1e3), mode_desc().c_str());
  return (int)generated.size();
}

}  // namespace korat
