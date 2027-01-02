#include "llm/model.h"
#include "arch/guide.h"
#include "arch/song.h"
#include <cinttypes>
#include <algorithm>
#include <cmath>
#include <cstring>
#include <optional>
#include <nlohmann/json.hpp>
#include "core/gguf.h"
#include "core/os.h"
#include "core/parallel.h"
#include "arch/gemma.h"
#include "arch/llm_dims.h"
#include "arch/llm_kernels.h"
#include "device/path.h"
#include "llm/cpu.h"
#include "llm/gguf_model.h"
#include "llm/lora.h"
#include "llm/network.h"
#include "models/low_linear.h"
#include "llm/chonk.h"
#include "llm/moe.h"
#include "llm/ngram.h"
#include "llm/rows.h"
#include "runtime/datapath/shape.h"
#include "runtime/llm_ops.h"
#include "runtime/sched/attn_dims.h"
#include "runtime/sched/common.h"
#include "runtime/sched/peak.h"
#include "runtime/sched/recur.h"
#include "runtime/seg.h"

namespace korat::llm {

// placement of a decoder's linears: in the layout its kernels like best (sched::weight_layout)
RowPlace llm_place(RowPlace::Kind k) {
  RowPlace p;
  p.kind = k;
  p.use = sched::WeightUse::Llm;
  return p;
}


// in-place normalised regular Hadamard over groups of G (H4 kron ...; self-inverse), as ComfyUI convrot stores rows
void hadamard_inplace(float* v, int K, int G) {
  for (int g0 = 0; g0 < K; g0 += G) {
    float* x = v + g0;
    for (int stride = 1; stride < G; stride *= 4)
      for (int base = 0; base < G; base++) {
        if ((base / stride) % 4) continue;
        const float x0 = x[base], x1 = x[base + stride], x2 = x[base + 2 * stride], x3 = x[base + 3 * stride];
        const float s = x0 + x1 + x2 + x3;
        x[base] = s - 2 * x3; x[base + stride] = s - 2 * x2; x[base + 2 * stride] = s - 2 * x1; x[base + 3 * stride] = s - 2 * x0;
      }
    const float n = 1.f / sqrtf((float)G);
    for (int i = 0; i < G; i++) x[i] *= n;
  }
}

Model::Model() = default;
Model::Layer::Layer() = default;
Model::Layer::~Layer() = default;
Model::Layer::Layer(Layer&&) noexcept = default;
Model::Layer& Model::Layer::operator=(Layer&&) noexcept = default;

Model::~Model() {
  emb_stop_ = true;
  if (emb_pre_.joinable()) emb_pre_.join();
  prefix_free_all();
  stack_.clear();
}

static WConv conv_of(const StagePrec& p) { return p.conv(WT::BF16); }
static bool packs(int N, int K, bool swiglu, bool head);
// whether a folder's matrix that has blocks stays in them (Source::nf4): NF4 (decode_nf4 says for all), the others where no type is asked for, or the file's
static bool own_blocks(const Source& s, const std::string& weight, const WConv& c) {
  const TInfo* const t = s.nf4(weight);
  return t && (t->gg == gguf::NF4 || c.file || c.follow);
}
constexpr size_t kPackSlack = 256u << 20;  // bytes refused matrices may take beyond the plan (the reserve has them)

// the dense layers for the data path's stack: a unit = a layer's weight matrices (layer_lins); streamed ones keep a
// RAM image (or the spill file when RAM is short)
struct Model::DenseSource : datapath::UnitSource {
  Model* m;
  explicit DenseSource(Model* m) : m(m) {}
  int units() const override { return m->c_.layers * m->cut_; }
  bool can_reload() const override { return false; }
  std::vector<datapath::WeightStream::Part> parts(int u) override {
    std::vector<datapath::WeightStream::Part> p;
    for (Linear* l : m->unit_lins(u)) p.push_back({&l->w, &l->wext, 0, 0});
    return p;
  }
  void load(int u) override {
    if (u % m->cut_ == 0) m->load_layer(u / m->cut_, m->layers_[u / m->cut_]);  // (all of the layer; its later parts are there when their turn comes)
  }
};

std::vector<Linear*> Model::unit_lins(int u) {
  Layer& L = layers_[u / cut_];
  if (cut_ == 1) return layer_lins(L);
  const int k = u % cut_;
  if (k) return {k == 1 ? &L.gate_up : &L.down};
  std::vector<Linear*> v;
  for (Linear* p : layer_lins(L))
    if (p != &L.gate_up && p != &L.down) v.push_back(p);
  return v;
}

bool Model::streams(int l) const {
  for (int k = 0; k < cut_; k++)
    if (stack_.ws().streamed(l * cut_ + k)) return true;
  return false;
}

void Model::hold(int l, int k) {
  if (k >= cut_) return;
  if (k && held_ >= 0) stack_.release(held_);
  held_ = l * cut_ + k;
  stack_.acquire(held_);
}

void Model::let_go(int) {
  if (held_ >= 0) stack_.release(held_);
  held_ = -1;
}

// K / V in four bits of heads of 256: a long pass opens the pages a layer reads, bytes a token
static size_t open_bytes(const Config& c, const LoadOpts& o) { return o.kv && !c.muse() && full_kv_fmt(c, o) != kern::KvFmt::BF16 ? (size_t)c.kv_heads * c.head_dim * 4 : 0; }
size_t work_room(const Config& c, const LoadOpts& o, int rows) {
  const size_t open = open_bytes(c, o) * (size_t)(o.kv_tokens > 0 ? std::min<int64_t>(o.kv_tokens, o.max_ctx) : o.max_ctx);
  if (c.moe() || c.chonk.on || c.frames.on || c.loop.on()) return ((size_t)1536 << 20) + open + Moe::pass_memory(c, o, rows);
  // gate and up behind each other and as the next product reads them, that product's sums, the rows into the layer, the residual (three where a norm stands behind the sublayers)
  const size_t row = (size_t)6 * c.ffn + 2 * c.hidden + (size_t)4 * c.width() * (c.gemma() || c.muse() ? 3 : 1);
  // (weights in 12 bits are unpacked a matrix at a time in front of a long pass)
  const size_t unpack = !o.dense.file && o.dense.conv(WT::BF16).to == WT::BF16 ? (size_t)4 * c.ffn * c.hidden : 0;
  return std::max((size_t)rows * row / 10 * 11 + unpack, (size_t)std::max(0, sched::peak_line("llm_x")) << 20) + ((size_t)256 << 20) + open;
}

// VRAM a matrix takes once it is loaded, from the file's header. n: its name ("layers.3.mlp.down_proj.weight"; a quantised one's scales and the like by themselves)
size_t matrix_bytes(const Source& s, const std::string& n, const WConv& dc, bool packing) {
  const size_t dot = n.compare(0, 7, "layers.") == 0 ? n.find('.', 7) : std::string::npos;
  const char* const rest = n.c_str() + (dot == std::string::npos ? 0 : dot + 1);
  const TInfo& ti = s.info(n);
  if (s.gguf() && ti.shape.size() == 2 && low_type(ti)) return (size_t)kern::lb::bytes(ti.gg == gguf::Q1_0 ? kern::lb::Fmt::B1 : device::nvidia() ? kern::lb::Fmt::B2 : kern::lb::Fmt::T5, ti.shape[0], (int)ti.shape[1]);
  const TInfo* const own = own_blocks(s, n, dc) ? s.nf4(n) : nullptr;
  const bool changed = own && s.changed(n.substr(0, n.size() - 7));  // (by a merged adapter: 16 bits)
  const TInfo* const nf = changed ? nullptr : own;
  if (changed) return (size_t)own->numel() * kern::dt_bits(dc.to) / 8;
  if (const size_t b = nf ? block_bytes(*nf) : s.gguf() && dc.file ? block_bytes(ti) : 0) return b;
  const bool b16 = ti.gg == gguf::BF16;  // (models/stored_forms.h)
  if (ti.gg >= 0 && ti.dt == DT::OTHER && !b16) return (size_t)ti.numel() * kern::dt_bits(dc.to) / 8;  // (values of a block format in another one)
  if (ti.dt == DT::U8 && ti.shape.size() == 2 && s.has(n + "_scale_2")) return (size_t)ti.numel() * 2 * kern::dt_bits(dc.to) / 8;  // NVFP4: decoded at load, then as 16-bit weights
  // (experts packed two codes a byte or eight a word: NemoChonk's own, NVFP4, int4; their scales are counted by themselves)
  if (!s.gguf() && n.find(".experts.") != std::string::npos && ti.shape.size() == 2 && (ti.dt == DT::U8 || ti.dt == DT::I32)) return dc.file || dc.follow ? ti.nbytes : ti.nbytes * 2 * kern::dt_bits(dc.to) / 8;
  if (!s.gguf() && (ti.dt == DT::I8 || ti.dt == DT::U8) && n.size() > 7 && n.compare(n.size() - 7, 7, ".weight") == 0) {  // codes of fewer bits (ComfyUI's w4a8, w6a8), int8 once they are read
    const std::string at = s.full(n);
    const auto [N, K] = linear_nk(s.file(n), at.substr(0, at.size() - 7));
    if (s.has(n + ".absmax")) return (size_t)N * K / 2 + (size_t)s.info(n + ".absmax").numel() * 4;  // (NF4 with another number of values a scale)
    if ((int64_t)N * K > ti.numel()) return (size_t)N * K;
  }
  // (as pack() judges them: gate and up as the one matrix they are stacked to, none with a bias)
  const bool glu = strncmp(rest, "mlp.", 4) == 0 && (strstr(rest, ".gate_proj.") || strstr(rest, ".up_proj."));
  const bool bias = n.size() > 7 && n.compare(n.size() - 7, 7, ".weight") == 0 && s.has(n.substr(0, n.size() - 6) + "bias");
  const bool scaled = ti.dt == DT::F8E4M3 && s.has(n + "_scale_inv");  // (decoded at load: load_lin)
  return (ti.dt == DT::BF16 || ti.dt == DT::F16 || ti.dt == DT::F32 || b16 || scaled) && ti.shape.size() == 2
                ? packing && dc.to == kern::DT::BF16 && !bias && packs((int)ti.shape[0] * (glu ? 2 : 1) / 32 * 32, (int)ti.shape[1], glu || strstr(rest, ".gate_up_proj."), false)
                      ? (size_t)kern::Pack12::size(ti.shape[0], ti.shape[1])
                      : (size_t)ti.numel() * kern::dt_bits(dc.to) / 8
                : stored_gpu_bytes(ti);
}

std::vector<size_t> Model::dense_bytes(bool packing) const {
  // the linears of layer_lins: 16-bit 2D weights at the dense conv's width, the rest (and scales) as stored
  static const char* kLin[] = {"linear_attn.in_proj_qkv.", "linear_attn.in_proj_z.", "linear_attn.in_proj_qkvz.", "linear_attn.out_proj.",
                               "self_attn.q_proj.", "self_attn.k_proj.", "self_attn.v_proj.", "self_attn.o_proj.", "self_attn.gate_proj.",
                               "mlp.gate_proj.", "mlp.up_proj.", "mlp.gate_up_proj.", "mlp.down_proj.", "mlp.shared_expert.gate_proj.",
                               "mlp.shared_expert.up_proj.", "mlp.shared_expert.down_proj.", "mlp.shared_experts.", "mlp.fc1_latent_proj.", "mlp.fc2_latent_proj."};
  const WConv dc = conv_of(o_.dense);
  std::vector<size_t> units((size_t)c_.layers * cut_, 0), own((size_t)c_.layers * 4, 0);  // (own: what goes into one buffer: the mixer's inputs, its output, gate and up, down)
  for (const std::string& n : src_->names()) {
    if (n.compare(0, 7, "layers.") != 0) continue;
    char* e = nullptr;
    const int64_t l = strtoll(n.c_str() + 7, &e, 10);
    if (e == n.c_str() + 7 || *e != '.' || l < 0 || l >= c_.layers) continue;
    const char* rest = e + 1;
    bool lin = false;
    for (const char* k : kLin) lin |= strncmp(rest, k, strlen(k)) == 0;
    if (!lin) continue;
    const int kind = strncmp(rest, "mlp.", 4) != 0 ? strstr(rest, "attn.o") != nullptr : strstr(rest, "down_proj.") ? 3 : 2;
    own[(size_t)l * 4 + kind] += matrix_bytes(*src_, n, dc, packing);
  }
  for (size_t i = 0; i < own.size(); i++) units[i / 4 * cut_ + (cut_ == 1 ? 0 : std::max(0, (int)(i % 4) - 1))] += align_up(own[i], kVramStep);
  return units;
}

void Model::load(const std::string& path, const std::string& config_path, const LoadOpts& o) {
  Timer t;
  GgTuneScope gg_scope;  // the GGUF linears of this model share one throughput-path threshold
  o_ = o;
  prof_on_ = getenv("KORAT_PROFILE") != nullptr;
  src_ = std::make_unique<Source>(path, o.with, o.merged);
  if (o.view) src_->view(o.view);
  if (!src_->gguf()) src_->decode_nf4((o_.dense.w && !o_.dense.file) || std::any_of(o.merged.begin(), o.merged.end(), [](const LoraSpec& l) { return l.strength != 0.f; }));  // (a sum has no codes)
  if (!src_->merged())
    for (const LoraSpec& l : o.merged) if (l.strength != 0.f) src_->adapt(l);
  std::string cp = config_path.empty() ? src_->gguf() ? gguf_config(*src_->gguf()) : src_->config_path() : config_path;
  if (cp.empty()) FAIL("%s: no config.json (pass one)", path.c_str());
  c_ = load_config(cp);
  if (!is_network(cp)) loop_config(src_->dir(), [&](const char* n) { return src_->has(n); }, c_);
  if (o_.loops > 0 && c_.loop.on()) c_.loop.times = std::min(o_.loops, 8);
  full_kv_fmt(c_, o_);  // (a --kv that is not for this model)
  if (!o_.vram_reserve) o_.vram_reserve = work_room(c_, o_, o_.chunk);
  cut_ = !c_.moe() && !c_.gemma() && !c_.plain() && !c_.qwen4() && !c_.chonk.on && !c_.ssm.on && !c_.frames.on && !c_.loop.on() ? 3 : 1;
  if (const char* e = getenv("KORAT_LLM_LAYERS")) {  // debug: only the first N decoder layers (and the next-token layer behind them)
    c_.layers = std::min(c_.layers, atoi(e));
    c_.linear.resize(c_.layers);
  }
  if (o_.draft) draft_open();
  if (o_.mtp && !draft_) mtp_names();
  if (src_->gguf()) {
    as_published_ = src_->gguf()->meta("general.architecture") == "audiocpp" || src_->gguf()->meta("general.architecture") == "acemusic-lm" || !src_->gguf()->meta("korat.as_published").empty();
    gguf_turns(*src_, c_);
    (c_.gemma() || c_.muse() ? gq_ : gg_) = std::make_unique<GgufModel>(*src_, c_);
    if (o_.dense.file)  // (their stages and 12-bit weights are in different builds of the decode kernel: a step with both would be a launch each time they alternate)
      for (const std::string& n : src_->names()) in_blocks_ |= n.compare(0, 7, "layers.") == 0 && block_bytes(src_->info(n));
  }
  for (const std::string& n : src_->names()) in_blocks_ |= n.compare(0, 7, "layers.") == 0 && own_blocks(*src_, n, conv_of(o_.dense));
  LOGI("%s", c_.summary().c_str());
  if (c_.chonk.on) chonk_setup();
  if (!o_.loras.empty()) lora_ = std::make_unique<Adapters>(o_.loras, *src_, c_);  // (behind the names chonk_setup gives the file's tensors)
  if (c_.chonk.on) {
  } else if (c_.plain()) {
    if (!kern::llm_dim_ok(c_.head_dim)) FAIL("head_dim %d unsupported", c_.head_dim);
    if (c_.kv_heads < 1 || c_.heads % c_.kv_heads || c_.ffn % 16) FAIL("%d / %d heads, ffn %d unsupported", c_.heads, c_.kv_heads, c_.ffn);
  } else if (c_.gemma()) {
    gemma_check();
  } else if (c_.muse()) {
    muse_check();
  } else if (c_.head_dim != 256) FAIL("head_dim %d unsupported", c_.head_dim);
  // RoPE inverse frequencies as torch computes them (fp32)
  inv_freq_.resize(c_.rot_dim / 2);
  for (int i = 0; i < c_.rot_dim / 2; i++)
    inv_freq_[i] = 1.f / std::pow((float)c_.rope_theta, (float)(2 * i) / (float)c_.rot_dim);
  // (YaRN and the like for the linear-attention models too; Gemma and the others have rules of their own)
  if (c_.usual() || (!c_.gemma() && !c_.muse() && !c_.wide.on && !c_.ssm.on && c_.rope.type != "default")) inv_freq_ = rope_inv_freq(c_, &rope_mscale_);
  if (c_.gemma()) gemma_rope();

  layers_.resize(c_.layers);
  int na = 0, nl = 0;
  nl = c_.n_linear();  // (of every visit, where layers run more than once)
  // The head first: its conversion (e.g. bf16 -> int8 + rotation) holds the source and two copies of the result for a
  // moment, which a plan made before it does not keep free (Qwen3.5-9B, bf16 dense layers with an int8 head: out of
  // VRAM by ~1 GB when the GPU was otherwise empty)
  const std::string head = src_->has("lm_head.weight") && !c_.tie_embed ? "lm_head" : "embed_tokens";
  if (o_.encoder && !c_.gemma()) FAIL("%s: no hidden states of this model", c_.model_type.c_str());
  if (!o_.encoder) {
    if (!src_->has("lm_head.weight") && !c_.tie_embed) LOGW("no lm_head.weight, though the config ties nothing: the embedding table serves as the head");
    RowPlace at = c_.vocab % 32 ? RowPlace() : llm_place();
    at.rows = device::nvidia();  // (a run of a head's rows, or its first ones, are products of their own: run_head, first_rows; there steps are read whole)
    lm_head_ = c_.frames.on ? frame_head() : lin_of({head}, conv_of(o_.head), at);
    if (!lm_head_.low) {
      pad_rows(lm_head_, 32);  // (vocabularies of any size)
      lm_head_.use = llm_place().use;  // (padded or not: few rows of x come as rows, also in front of weights in 12 bits)
      pack(lm_head_, false, true);
    }
  }
  if (draft_) draft_load();
  // VRAM for the dense layers: what is left after the head, the recurrent state, the smallest K / V pool (one sequence of
  // max_ctx, or --kv-tokens when given) and the reserve; layers beyond it are streamed from pinned RAM through two VRAM
  // slots. The K / V pool then takes the VRAM that is left.
  win_kind();
  const int kv_pools = 2;  // K and V
  const size_t kv_tok_b = c_.chonk.on ? chonk_page_bytes() / kern::KV_PAGE : (size_t)own_full() * c_.wide.loops * kv_pools * full_page_bytes() / kern::KV_PAGE;  // K + V bytes per token (windowed layers: win_min_bytes)
  const size_t min_kv = o_.kv_tokens > 0 ? (size_t)o_.kv_tokens : align_up((size_t)o_.max_ctx, kern::KV_PAGE);
  if (o_.kv_ram && !c_.qsa()) FAIL("--kv ram: this model's attention reads every token of its context in every step: over the bus that would be slower than reading the prompt again");
  const size_t draft_kv_b = draft_ ? (size_t)draft_->c.layers * o_.max_seqs * ((draft_->c.window + draft_->c.block) / kern::KV_PAGE + 2) * 2 * draft_->page_bytes() : 0;
  const size_t state_est = (o_.kv_ram ? 0 : min_kv * kv_tok_b) + win_min_bytes() + draft_kv_b +
                           (size_t)nl * o_.max_seqs * (c_.conv_bytes() + c_.rec_bytes());
  sync();
  const size_t free0 = device_free_mem();
  const size_t need0 = state_est + o_.vram_reserve;
  datapath::UnitStack::Fit fit;  // MoE: the dense part is small and stays resident; experts take what is left
  fit.free = c_.moe() ? SIZE_MAX : o_.dense_vram ? o_.dense_vram : free0;
  fit.reserve = c_.moe() || o_.dense_vram ? 0 : need0;
  if (!c_.moe() && !o_.dense_vram) {
    // the windowed layers' pool cannot be smaller than one sequence needs, so what the runtime takes once kernels run (as for the experts, below)
    // must not come out of it (work_room has it in its sum for the others)
    size_t known = 0;
    if (win_.window && (c_.chonk.on || c_.frames.on || c_.loop.on()) && os::gpu_vram_free(known)) fit.reserve += 256ull << 20;
    // resident layers are planned in 12 bits, streamed ones stay in 16: their slots are that much larger
    const std::vector<size_t> b12 = dense_bytes(true), b16 = dense_bytes(false);
    if (!b12.empty()) fit.margin = 2 * (*std::max_element(b16.begin(), b16.end()) - *std::max_element(b12.begin(), b12.end()));
  }
  fit.force = o_.stream_layers;
  fit.what = "LLM dense layers";
  fit.exact = !c_.moe() && !o_.dense_vram;
  fit.least = !c_.moe();
  // (bf16 layers are planned in 12 bits: should matrices not fit the format, and take more than the plan has room for, all are loaded
  // once more as they are)
  size_t used = 0;
  for (bool packing = !in_blocks_;; packing = false) {
    na = nl = 0;
    for (int l = 0; l < c_.layers; l++) {
      Layer& L = layers_[l];
      L.linear = c_.linear[l];
      if (c_.linear[l]) L.lin_idx = nl++;
      if (c_.has_attn(l)) L.attn_idx = na++;
    }
    n_once_ = place_kv();
    n_full_ = na = n_once_ * c_.wide.loops + tower_layers();
    stack_.begin(std::make_shared<DenseSource>(this), datapath::UnitStack::plan(dense_bytes(packing), fit), true);
    used = 0;
    size_t over = 0;
    for (int u = 0; u < c_.layers * cut_ && over <= kPackSlack; u++) {
      const int l = u / cut_;
      stack_.load(u);
      if (stack_.streamed(u)) continue;
      for (Linear* p : unit_lins(u)) {
        const bool glu = p == &layers_[l].gate_up || p == &layers_[l].sh_gate_up;
        if (packing && !pack(*p, glu, false, l) && p->wt == kern::DT::BF16 && !p->bias && packs(p->N, p->K, glu, false))
          over += p->w.size() - (size_t)kern::Pack12::size(p->N, p->K);
        used += p->w.size();
      }
    }
    if (over <= kPackSlack) break;
    LOGI("dense layers: weights that do not fit 12 bits, loading them as bf16");
    sync();
    stack_.clear();
    layers_ = decltype(layers_)(c_.layers);
    sync();
  }
  if (c_.loop.on()) na = c_.n_attn(), nl = c_.n_linear();
  packed_ = false;
  for (Layer& L : layers_)
    for (Linear* p : layer_lins(L)) packed_ |= p->packed();
  stack_.finish();
  datapath::WeightStream& ws = stack_.ws();
  if (ws.n_streamed()) {
    size_t per_pass = 0;
    for (int u = 0; u < ws.units(); u++)
      if (ws.streamed(u)) per_pass += ws.coded_bytes(u);
    LOGI("dense layers: %d%s resident (%.2f GB), %d streamed from RAM (%.2f GB per pass, coded)", ws.units() - ws.n_streamed(), cut_ > 1 ? " parts" : "",
         used / 1e9, ws.n_streamed(), per_pass / 1e9);
  }
  {  // this model's GGUF throughput-path threshold, timed on its first resident layers (a hybrid stack's both kinds)
    sync();
    std::vector<const Linear*> probe;
    for (int l = 0, n = 0; l < c_.layers && n < 4; l++)
      if (!streams(l)) {
        for (Linear* p : layer_lins(layers_[l])) probe.push_back(p);
        n++;
      }
    gg_calibrate(*gg_scope.tune, probe, path);
  }
  if (c_.qwen4()) mixer_ = load_hc("hyper_connection_mixer.", false);
  if (c_.mtp) load_mtp();
  if (lora_) lora_->done();
  // Qwen4 has no final norm: the hyper-connection mixer's per-stream norm precedes the head
  if (src_->has("norm.weight")) final_norm_ = load_vec(*src_, "norm.weight", c_.usual() || c_.gemma() || c_.muse() || (gg_ && !as_published_) ? 0.f : 1.f);
  if (c_.muse() && final_norm_ && c_.ms.out != 1.f) {  // (the factor on the logits, on the last norm's weights: published as they are, unlike the layers')
    std::vector<float> w = host_f32(*src_, "norm.weight");
    for (float& v : w) v *= c_.ms.out;
    final_norm_ = upload(w, false);
  }
  if (!final_norm_ && !c_.qwen4() && !getenv("KORAT_LLM_LAYERS")) FAIL("norm.weight missing");
  if (c_.chonk.on) {
    final_norm_.reset();  // (the residual's last read has it)
    chonk_load_rest();
  }
  if (lora_) lora_->done();
  // embeddings stay in the host mapping
  {
    const TInfo& ti = src_->info("embed_tokens.weight");
    emb_form_ = src_->form("embed_tokens.weight");
    if (!emb_form_) emb_ = src_->file("embed_tokens.weight").data(ti);
    if (gg_ || emb_form_) {  // (rows in the file's type: GgufModel::embed)
    } else if (ti.gg >= 0) {
      emb_gg_ = ti.gg;
      emb_gain_ = src_->gain("embed_tokens.weight");
      emb_dt_ = DT::F32;
    } else if (ti.dt == DT::I8) {
      emb_i8_ = true;
      emb_scale_ = host_f32(*src_, "embed_tokens.weight_scale");
      if (emb_scale_.size() == 1) emb_scale_.assign(c_.vocab, emb_scale_[0]);
      if (src_->has("embed_tokens.comfy_quant")) {
        const SafeTensors& f = src_->file("embed_tokens.comfy_quant");
        auto j = nlohmann::json::parse(f.str_u8(src_->full("embed_tokens.comfy_quant")));
        if (j.value("convrot", false)) emb_group_ = j.value("convrot_groupsize", 256);
      }
    } else if (ti.dt == DT::F16 || ti.dt == DT::F32) {
      emb_dt_ = ti.dt;
    } else if (ti.dt == DT::F8E4M3) {  // (files whose every matrix is fp8, ComfyUI's scaled ones)
      emb_dt_ = ti.dt;
      for (const char* k : {"embed_tokens.weight_scale", "embed_tokens.scale_weight"})
        if (src_->has(k)) emb_scale_ = host_f32(*src_, k);
      if (emb_scale_.size() <= 1) emb_scale_.assign(c_.vocab, emb_scale_.empty() ? 1.f : emb_scale_[0]);
      if ((int)emb_scale_.size() != c_.vocab) FAIL("embed_tokens: %zu scales of fp8 rows", emb_scale_.size());
    } else if (ti.dt != DT::BF16) {
      FAIL("embed_tokens: unsupported dtype");
    }
    if (!src_->embed_changes.empty()) {
      if (gg_) FAIL("an adapter on the embeddings of a GGUF file");
      const int H = c_.hidden, V = (int)ti.shape[0];
      emb_own_.resize((size_t)V * H);
      std::vector<std::vector<float>> A, B;
      for (auto& q : src_->embed_changes) A.push_back(q.from->to_f32(q.a)), B.push_back(q.from->to_f32(q.b));
      parallel_ranges(V, 64, [&](int64_t t0, int64_t t1) {
        std::vector<float> x(H);
        for (int64_t t = t0; t < t1; t++) {
          table_row((int)t, x.data());
          for (size_t q = 0; q < A.size(); q++) {
            const int r = (int)(A[q].size() / V);
            for (int k = 0; k < H; k++) {
              float d = 0.f;
              for (int c = 0; c < r; c++) d += A[q][(size_t)c * V + t] * B[q][(size_t)k * r + c];
              x[k] += src_->embed_changes[q].scale * d;
            }
          }
          for (int k = 0; k < H; k++) emb_own_[t * H + k] = f2bf(x[k]);
        }
      });
      emb_ = (const uint8_t*)emb_own_.data(), emb_dt_ = DT::BF16, emb_form_ = nullptr, emb_gg_ = -1, emb_i8_ = false;
    }
    const SafeTensors* in = nullptr;
    emb_bytes_ = !emb_own_.empty() ? 0 : emb_form_ ? emb_form_->codes(&in).nbytes : ti.nbytes;
  }
  if (c_.frames.on) load_tower();
  // runtime state sizes, then the experts get the VRAM that is left
  cap_ = align_up((size_t)o_.max_ctx, kern::KV_PAGE);
  maxp_ = (int)(cap_ / kern::KV_PAGE);
  slots_.assign(o_.max_seqs, Slot());
  const size_t page_b = c_.chonk.on ? chonk_page_bytes() : (size_t)na * kv_pools * full_page_bytes();  // one page of every attention layer, K + V
  const size_t rstate_b = (size_t)nl * o_.max_seqs * (c_.conv_bytes() + c_.rec_bytes()) +
                          (sched::free_rounding(sched::Free::Decode) ? std::min(owe_bytes(kern::kGdnOwe), (size_t)sched::peak_line("llm_x") << 20) : 0);  // (owe_begin)
  if (c_.moe()) {
    sync();
    // VRAM the runtime takes on its own while the experts fill and the first kernels run (code objects, scratch, the
    // GPU page tables of the pinned RAM tier): the free count sees it, so without this share it would come out of the
    // K / V cache, which then holds less than one sequence
    size_t known = 0;
    const size_t slack = os::gpu_vram_free(known) ? (256ull << 20) : 0;
    const size_t fr = device_free_mem(), need = rstate_b + min_kv * kv_tok_b + win_min_bytes() + draft_kv_b + o_.vram_reserve + slack;
    moe_ = std::make_unique<Moe>();
    Config mc = c_;
    mc.layers += c_.chonk.drafts > 0;  // (the next-token layer's experts are one layer more)
    moe_->load(*src_, mc, o_, fr > need ? fr - need : 0);
  }
  conv_ = DBuf((size_t)nl * o_.max_seqs * c_.conv_bytes(), false);
  rec_ = DBuf((size_t)nl * o_.max_seqs * c_.rec_bytes(), false);
  conv_.zero();
  rec_.zero();
  owe_begin();
  d_inv_freq_ = upload(inv_freq_, false);
  if (c_.qsa()) {
    if (c_.idx_dim != 128 || c_.idx_heads > 4) FAIL("QSA indexer %dx%d unsupported", c_.idx_heads, c_.idx_dim);
    qsa_kc_ = DBuf((size_t)na * o_.max_seqs * (cap_ / c_.idx_ratio) * c_.idx_dim * 4, false);
    qsa_tail_ = DBuf((size_t)na * o_.max_seqs * kern::QSA_TAIL * (c_.idx_dim + c_.rot_dim) * 4, false);
    qsa_kc_.zero();
    qsa_tail_.zero();
  }
  if (draft_) draft_state();
  for (auto& L : layers_)
    if (L.ple) {
      L.ple->state = DBuf((size_t)o_.max_seqs * 3 * c_.ngram * c_.width() * 4, false);
      L.ple->state.zero();
      L.ple->ctx.assign(o_.max_seqs, L.ple->table->fresh());
    }
  // the K / V page pool: --kv-tokens, or what is left
  if (na || win_.window) {
    sync();
    const size_t fr = device_free_mem();
    const size_t room = fr > o_.vram_reserve ? fr - o_.vram_reserve : 0;
    int64_t np = o_.kv_tokens > 0 ? (int64_t)((o_.kv_tokens + kern::KV_PAGE - 1) / kern::KV_PAGE) : page_b ? (int64_t)(room / page_b) : INT64_MAX;
    if (o_.kv_ram && o_.kv_tokens <= 0) np = maxp_;  // (one sequence of the longest kind)
    if (const size_t open = open_bytes(c_, o_) * kern::KV_PAGE; open && o_.kv_tokens <= 0 && np < maxp_)  // (the reserve has the opened pages of the longest sequence: of one that fills the pool)
      np = std::min((int64_t)maxp_, (int64_t)((fr + open * maxp_ - std::min(fr + open * maxp_, o_.vram_reserve)) / (page_b + open)));
    if (win_.window) np = win_alloc(room, page_b, np);
    np = std::min(np, (int64_t)maxp_ * o_.max_seqs);  // more than every slot at max_ctx is never used
    if (np < 1) FAIL("no VRAM left for the K / V cache%s", c_.chonk.on && !o_.dense.file && o_.dense.w.value_or(WT::BF16) == WT::BF16 ? ": load the weights as int8 (--dense i8)" : "");
    if (np < maxp_) LOGW("K / V pool holds %" PRId64 " tokens, less than one sequence of %" PRId64 "", np * kern::KV_PAGE, cap_);
    npages_ = np;
    const size_t lb = (size_t)np * full_page_bytes();  // one layer's K (or V) pool
    if (o_.kv_ram) {
      const size_t want = 2 * (size_t)na * lb, have = datapath::HostMem::get().mem_available();
      if (want + (4ull << 30) > have) FAIL("--kv ram: %.1f GB for %" PRId64 " tokens, %.1f GB of RAM are free: a smaller --ctx or --kv-tokens", want / 1e9, np * kern::KV_PAGE, have / 1e9);
      kram_.take((size_t)na * lb);
      vram_.take((size_t)na * lb);
    } else {
      kpool_ = DBuf(c_.chonk.on ? (size_t)np * page_b : (size_t)na * lb, false);
      kpool_.zero();
    }
    if (kv_pools > 1 && !o_.kv_ram && !c_.chonk.on) {
      vpool_ = DBuf((size_t)na * lb, false);
      vpool_.zero();
    }
  }
  free_pages_.clear();
  for (int64_t p = npages_ - 1; p >= 0; p--) free_pages_.push_back((int)p);
  page_ref_.assign(npages_, 0);
  d_ptab_ = DBuf((size_t)std::max(1, o_.max_seqs * maxp_) * 4, false);
  d_attn_sync_ = DBuf((size_t)std::max(1, sync_rows() * std::max(c_.kv_heads, full_kv())) * 4, false);
  d_attn_sync_.zero();
  d_gdn_sync_ = DBuf((size_t)std::max(1, sync_rows() * (c_.lin_nv + c_.lin_nk)) * 4, false);
  d_gdn_sync_.zero();
  d_ptab_.zero();
  // Every pass reads its tokens' embedding rows from the file mapping. On a cold page cache that is one NVMe read per
  // distinct token (32k random tokens: 1.3 s of a 5.2 s prefill on the 9B). A background thread reads the table into
  // the page cache in order, in 8 MB reads (madvise / fadvise WILLNEED read only max(io_pages, ra_pages) per call). The
  // pages stay reclaimable: when RAM is short the rows are simply read on demand again.
  static const int kEmbReaders = getenv("KORAT_EMB_READERS") ? std::max(1, atoi(getenv("KORAT_EMB_READERS"))) : 8;
  if (emb_bytes_ && !getenv("KORAT_EMB_NO_PREREAD")) {
    const SafeTensors* f = &src_->file("embed_tokens.weight");
    const TInfo& ti = emb_form_ ? emb_form_->codes(&f) : src_->info("embed_tokens.weight");
    const size_t len = emb_bytes_;
    std::string path;
    int fd0 = -1;
    uint64_t off = 0;
    f->lies(ti, path, fd0, off);
    emb_pre_ = std::thread([this, path, off, len] {
      const int fd = os::open_read(path);
      if (fd < 0) return;
      os::advise(fd, off, len, os::Advice::Sequential);
      Timer te;
      // kEmbReaders interleaved 8 MB streams (2 GB on the box: 1 stream 1.15 s, 4 0.45 s, 8 0.30 s)
      std::atomic<size_t> next{0}, done{0};
      auto reader = [&] {
        std::vector<uint8_t> buf(8 << 20);
        for (;;) {
          const size_t p = next.fetch_add(buf.size());
          if (p >= len || emb_stop_.load(std::memory_order_relaxed)) break;
          const int64_t r = os::pread(fd, buf.data(), std::min(buf.size(), len - p), off + p);
          if (r <= 0) break;
          done += (size_t)r;
        }
      };
      std::vector<std::thread> th;
      for (int i = 1; i < kEmbReaders; i++) th.emplace_back(reader);
      reader();
      for (auto& t : th) t.join();
      os::close(fd);
      LOGI("embedding table %.0f MB read into the page cache in %.0f ms", done.load() / 1e6, te.ms());
    });
  }
  loop_load();
  if (!o_.encoder) prefix_init();
  sync();
  LOGI("loaded in %.1f s: %s; K / V pool %.0f MB (%" PRId64 " tokens in pages of %d), DeltaNet state %.0f MB for %d sequences "
       "of up to %" PRId64 " tokens", t.ms() / 1000, desc().c_str(), (kpool_.size() + vpool_.size() + kram_.n + vram_.n) / 1e6,
       npages_ * kern::KV_PAGE, kern::KV_PAGE, (conv_.size() + rec_.size()) / 1e6, o_.max_seqs, cap_);
  win_log();
}

Linear Model::lin_of(const std::vector<std::string>& parts, const WConv& conv, const RowPlace& place) {
  return adapted(lin_as_is(parts, conv, place), parts, place);
}

Linear Model::adapted(Linear L, const std::vector<std::string>& parts, const RowPlace& place) {
  if (lora_ && lora_->slots()) {
    std::vector<int> n;
    for (auto& p : parts) {
      const std::vector<int64_t>& s = src_->shape(p + ".weight");
      n.push_back(s.size() == 1 ? 1 : (int)s[0]);  // (one row: GGUF files have it as a vector)
    }
    lora_->attach(L, parts, n, place);
  }
  return L;
}

Linear Model::lin_as_is(const std::vector<std::string>& parts, const WConv& conv, const RowPlace& place) {
  if (gg_ && gg_->low(parts[0])) return gg_->linear(parts, place.kind == RowPlace::Swiglu);
  if (Linear L; src_->gguf() && conv.file && (gg_ ? gg_ : gq_)->blocks(parts, place.kind == RowPlace::Swiglu, L, place.map.get())) return L;
  const bool nf4 = std::all_of(parts.begin(), parts.end(), [&](const std::string& p) { return own_blocks(*src_, p + ".weight", conv) && !src_->has(p + ".bias"); });
  if (Linear L; nf4 && file_blocks(*src_, c_, parts, place.kind == RowPlace::Swiglu, L, place.map.get())) return L;
  return load_lin(*src_, parts, conv, place);
}

void Model::load_plain_layer(int l, Layer& L) {
  const std::string p = strf("layers.%d.", l), a = p + "self_attn.", f = p + "mlp.";
  // what the file has for the layer and this graph does not use would be left out without a word
  for (const std::string& n : src_->names()) {
    if (n.compare(0, p.size(), p) != 0) continue;
    const std::string rest = n.substr(p.size()), mod = rest.substr(0, rest.rfind('.'));
    const bool bias = rest.size() > 5 && rest.compare(rest.size() - 5, 5, ".bias") == 0;
    const bool qkv = mod == "self_attn.q_proj" || mod == "self_attn.k_proj" || mod == "self_attn.v_proj", o = mod == "self_attn.o_proj",
               mlp = mod == "mlp.gate_proj" || mod == "mlp.up_proj" || mod == "mlp.down_proj",
               norm = mod == "input_layernorm" || mod == "post_attention_layernorm" || mod == "self_attn.rotary_emb" ||
                      (c_.qk_norm && (mod == "self_attn.q_norm" || mod == "self_attn.k_norm"));
    if (bias || !(qkv || o || mlp || norm))
      FAIL("%s: no part of a %s layer", n.c_str(), c_.model_type.c_str());
  }
  const WConv dc = conv_of(o_.dense);
  L.ln1 = load_vec(*src_, p + "input_layernorm.weight");
  L.ln2 = load_vec(*src_, p + "post_attention_layernorm.weight");
  const std::vector<std::string> qkv = {a + "q_proj", a + "k_proj", a + "v_proj"}, gu = {f + "gate_proj", f + "up_proj"};
  L.qkv = lin_of(qkv, dc, llm_place());
  L.o = lin_of({a + "o_proj"}, dc, llm_place());
  L.gate_up = lin_of(gu, dc, llm_place(RowPlace::Swiglu));
  L.down = lin_of({f + "down_proj"}, dc, llm_place());
  const int nq = c_.heads * c_.head_dim, nkv = c_.kv_heads * c_.head_dim;
  if (L.qkv.N != nq + 2 * nkv || L.o.K != nq || L.gate_up.N != 2 * c_.ffn || L.down.K != c_.ffn) FAIL("layer %d: weights do not fit the configuration", l);
  if (c_.qk_norm) {
    L.qn = load_vec(*src_, a + "q_norm.weight");
    L.kn = load_vec(*src_, a + "k_norm.weight");
  }
}

void Model::load_layer(int l, Layer& L) {
  if (c_.chonk.on) return load_chonk_layer(l, L);
  if (c_.plain()) return load_plain_layer(l, L);
  if (c_.gemma()) return load_gemma_layer(l, L);
  if (c_.muse()) return load_muse_layer(l, L);
  const std::string p = strf("layers.%d.", l);
  const WConv dc = conv_of(o_.dense);
  const float one = gg_ && !as_published_ ? 0.f : 1.f;  // (RMSNorms scale by 1 + w; GGUF files hold the sum)
  if (!c_.qwen4()) {
    L.ln1 = load_vec(*src_, p + "input_layernorm.weight", one);
    L.ln2 = load_vec(*src_, p + "post_attention_layernorm.weight", one);
  } else {
    L.ahc = load_hc(p + "attn_hyper_connection.", true);
    L.mhc = load_hc(p + "mlp_hyper_connection.", true);
    if (std::find(c_.ple_layers.begin(), c_.ple_layers.end(), l) != c_.ple_layers.end()) {
      if (!pool_) pool_ = std::make_unique<CpuPool>(8);
      L.ple = std::make_unique<Ple>();
      Ple& P = *L.ple;
      const std::string q = p + "ple.";
      P.key = lin_of({q + "key_proj"}, dc, llm_place());
      P.value = lin_of({q + "value_proj"}, dc, llm_place());
      P.nk = load_vec(*src_, q + "norm_key.weight", one);
      P.nq = load_vec(*src_, q + "norm_query.weight", one);
      P.nc = load_vec(*src_, q + "norm_conv.weight", one);
      P.conv_w = load_vec(*src_, q + "conv1d.weight");
      P.table = std::make_unique<NgramTable>();
      P.table->load(*src_, c_, l, pool_.get());
    }
  }
  if (L.linear) {
    const std::string q = p + "linear_attn.";
    const bool ba = src_->has(q + "in_proj_ba.weight"), qkvz = src_->has(q + "in_proj_qkvz.weight");
    if (ba || qkvz) {  // Qwen3-Next (its GGUF files: the first apart as the later models', the second as it was): the rows grouped by key head: [q | k | v of its value heads | z of them], and [b | a]
      const int nk = c_.lin_nk, nv = c_.lin_nv, dk = c_.lin_dk, dv = c_.lin_dv, r = nv / nk, KD = nk * dk, VD = nv * dv;
      if (nv % nk) FAIL("%d value heads on %d key heads", nv, nk);
      auto m = std::make_shared<std::vector<int>>();
      for (int h = 0; h < nk; h++) {
        for (int i = 0; i < dk; i++) m->push_back(h * dk + i);
        for (int i = 0; i < dk; i++) m->push_back(KD + h * dk + i);
        for (int i = 0; i < r * dv; i++) m->push_back(2 * KD + h * r * dv + i);
        for (int i = 0; i < r * dv; i++) m->push_back(2 * KD + VD + h * r * dv + i);
      }
      RowPlace pl = llm_place(), pa = llm_place();
      pl.map = m;
      L.qkvz = qkvz ? lin_of({q + "in_proj_qkvz"}, dc, pl) : lin_of({q + "in_proj_qkv", q + "in_proj_z"}, dc, llm_place());
      auto b = std::make_shared<std::vector<int>>();
      for (int h = 0; h < nk; h++)
        for (int i = 0; i < 2 * r; i++) b->push_back(i < r ? nv + h * r + i : h * r + i - r);
      pa.map = b;
      L.ab = lin_of({q + "in_proj_ba"}, WConv{WT::BF16}, pa);
    } else {
      L.qkvz = lin_of({q + "in_proj_qkv", q + "in_proj_z"}, dc, llm_place());
      L.ab = gg_ ? adapted(gg_->gates(q, L.qkvz.low && !L.qkvz.low->parts.empty()), {q + "in_proj_a", q + "in_proj_b"}, RowPlace()) : lin_of({q + "in_proj_a", q + "in_proj_b"}, WConv{WT::BF16}, llm_place());
    }
    narrow_linear(L.ab);
    L.o = lin_of({q + "out_proj"}, dc, llm_place());
    L.conv_w = load_vec(*src_, q + "conv1d.weight");
    L.A_log = gg_ && !src_->has(q + "A_log") ? upload(gg_->a_log(q + "A"), false) : load_vec(*src_, q + "A_log");
    L.dt_bias = load_vec(*src_, q + "dt_bias");
    L.gnorm = load_vec(*src_, q + "norm.weight");
  } else {
    const std::string q = p + "self_attn.";
    if (src_->has(q + "gate_proj.weight")) {  // (a head's query and gate apart)
      auto to = std::make_shared<std::vector<int>>();
      const int D = c_.head_dim, nq = c_.heads * D, nkv = 2 * c_.kv_heads * D;
      for (int g = 0; g < 2; g++)
        for (int r = 0; r < nq; r++) to->push_back(r / D * 2 * D + g * D + r % D);
      for (int r = 0; r < nkv; r++) to->push_back(2 * nq + r);
      L.qkv = heads_of({q + "q_proj", q + "gate_proj", q + "k_proj", q + "v_proj"}, to, dc);
    } else {
      L.qkv = lin_of({q + "q_proj", q + "k_proj", q + "v_proj"}, dc, llm_place());
    }
    L.o = lin_of({q + "o_proj"}, dc, llm_place());
    L.qn = load_vec(*src_, q + "q_norm.weight", one);
    L.kn = load_vec(*src_, q + "k_norm.weight", one);
    if (c_.qsa()) {
      L.idx_qk = src_->has(q + "indexer.index_q_proj.weight") ? lin_of({q + "indexer.index_q_proj", q + "indexer.index_k_proj"}, dc, llm_place()) : lin_of({q + "indexer.index_qk_proj"}, dc, llm_place());
      L.idx_qn = load_vec(*src_, q + "indexer.q_layernorm.weight", one);
      L.idx_kn = load_vec(*src_, q + "indexer.k_layernorm.weight", one);
    }
  }
  if (!c_.moe()) {
    L.gate_up = lin_of({p + "mlp.gate_proj", p + "mlp.up_proj"}, dc, llm_place(RowPlace::Swiglu));
    L.down = lin_of({p + "mlp.down_proj"}, dc, llm_place());
  } else {
    L.router = lin_of({p + "mlp.gate"}, WConv{WT::BF16}, llm_place());
    if (src_->gguf()) pad_rows(L.router, 16);  // (mixtures cut down to any number of experts a layer: Moe::route)
    L.sh_gate_up = lin_of({p + "mlp.shared_expert.gate_proj", p + "mlp.shared_expert.up_proj"}, dc,
                            llm_place(RowPlace::Swiglu));
    L.sh_down = lin_of({p + "mlp.shared_expert.down_proj"}, dc, llm_place());
    L.sh_gate = lin_as_is({p + "mlp.shared_expert_gate"}, WConv{WT::BF16}, {});
    pad_rows(L.sh_gate, 32);
    frag_linear(L.sh_gate);
    narrow_linear(L.router);
    L.sh_gate = adapted(std::move(L.sh_gate), {p + "mlp.shared_expert_gate"}, {});
  }
}

std::vector<Linear*> Model::layer_lins(Layer& L) {
  std::vector<Linear*> v;
  for (Linear* p : {&L.qkvz, &L.qkv, &L.o, &L.gate_up, &L.down, &L.sh_gate_up, &L.sh_down})
    if (p->wp()) v.push_back(p);
  if (L.ck)
    for (Linear* p : chonk_lins(L)) v.push_back(p);
  return v;
}

void Model::prof(const char* name) {
  static const bool trace = getenv("KORAT_TRACE") != nullptr;
  if (trace) {
    fprintf(stderr, "[trace] %s\n", name);
    sync();
    return;
  }
  if (!prof_on_) return;
  sync();
  auto& e = prof_[name];
  e.first += prof_t_.ms();
  e.second++;
  prof_t_.reset();
}
std::string Model::prof_report() {
  std::string s;
  double tot = 0;
  for (auto& [k, v] : prof_) tot += v.first;
  for (auto& [k, v] : prof_) s += strf("  %-14s %9.2f ms %5.1f%% (%" PRId64 ")\n", k.c_str(), v.first, 100 * v.first / tot, v.second);
  prof_.clear();
  return s;
}

Model::Hc Model::load_hc(const std::string& p, bool inj) {
  Hc h;
  const WConv dc = conv_of(o_.dense);
  std::vector<std::string> down = {p + "input_mix_weight_down"};
  if (inj) down.push_back(p + "block_inject_weight");
  h.di = lin_as_is(down, dc, {});
  if (!h.di.low) pad_rows(h.di, 32);
  h.di = adapted(std::move(h.di), down, {});  // (an adapter's rows are filled up with it)
  h.up = lin_of({p + "input_mix_weight_up"}, dc);
  frag_linear(h.di);
  if (device::nvidia())
    for (Linear* L : {&h.di, &h.up}) step_linear(*L, act(o_.dense, *L));
  // (rows where the up projection and the mix are one launch: kern::hc_up)
  const bool a8 = act(o_.dense, h.up) == WT::I8 && h.up.wt == WT::I8 && sched::hc_free(1 << 16);  // (int8 activations: only with free rounding)
  if (!h.up.low && !((kern::dt_bits(act(o_.dense, h.up)) == 16 || a8) && kern::hc_up_ok(h.up.wt, 1, c_.hc, c_.hidden, h.up.K))) frag_linear(h.up);
  h.norm = load_vec(*src_, p + "hc_norm.weight", gg_ ? 0.f : 1.f);
  h.inj = inj;
  return h;
}

std::string Model::desc() const {
  std::string s = strf("%s dense %s", c_.chonk.on ? "nemochonk" : arch_name(c_.arch), prec_desc(layers_[0].o, o_.dense).c_str());
  if (!o_.encoder) s += strf(", head %s", prec_desc(lm_head_, o_.head).c_str());
  if (moe_) s += ", " + moe_->desc();
  if (const kern::KvFmt f = full_kv_fmt(c_, o_); f != kern::KvFmt::BF16) s += strf(", K / V%s %s", c_.muse() ? " of the layers without a window" : "", f == kern::KvFmt::NV4 ? "nvfp4" : "int4");
  const sched::Lossy& l = sched::lossy();
  if (sched::free_rounding()) s += ", rounding free";
  if (l.moe_bf16 || l.gdn_fp16 || l.gemm_split) s += strf(", lossy%s%s%s", l.moe_bf16 ? " moe-bf16" : "", l.gdn_fp16 ? " gdn-fp16" : "", l.gemm_split ? " gemm-split" : "");
  return s;
}

int Model::alloc_slot() {
  for (int s = 0; s < (int)slots_.size(); s++) {
    if (slots_[s].used) continue;
    slots_[s].used = true;
    slots_[s].len = 0;
    slots_[s].pages.clear();
    slots_[s].wpages.clear();
    slots_[s].wfirst = 0;
    slots_[s].turn = 0;
    slots_[s].place = 0;
    slots_[s].prompt = -1;
    slots_[s].lora.clear();
    if (lora_) set_lora(s, lora_->usual());
    slots_[s].pend = Pend();
    slots_[s].owed = 0;
    slots_[s].wait.clear();
    slots_[s].dwait.clear();
    const size_t cb = c_.conv_bytes(), rb = c_.rec_bytes();
    for (int l = 0; l < c_.n_linear(); l++) {
      HIP_CHECK(hipMemsetAsync(conv_.as<uint8_t>() + ((size_t)l * slots_.size() + s) * cb, 0, cb, st_main()));
      HIP_CHECK(hipMemsetAsync(rec_.as<uint8_t>() + ((size_t)l * slots_.size() + s) * rb, 0, rb, st_main()));
    }
    for (auto& L : layers_)
      if (L.ple) {
        const size_t pb = (size_t)3 * c_.ngram * c_.width() * 4;
        HIP_CHECK(hipMemsetAsync(L.ple->state.as<uint8_t>() + (size_t)s * pb, 0, pb, st_main()));
        L.ple->ctx[s] = L.ple->table->fresh();
      }
    return s;
  }
  return -1;
}
void Model::free_slot(int s) {
  if (s < 0 || s >= (int)slots_.size()) return;
  Slot& sl = slots_[s];
  sl.used = false;
  for (auto it = sl.pages.rbegin(); it != sl.pages.rend(); ++it) page_unref(*it);
  sl.pages.clear();
  win_free(sl);
  sl.len = 0;
  sl.pend = Pend();
  sl.wait.clear();
  sl.dwait.clear();
}

void Model::page_unref(int p) {
  if (--page_ref_[p] == 0) free_pages_.push_back(p);
}

int Model::page_size() const { return kern::KV_PAGE; }

int Model::pages_needed(int s, int n) const {
  const Slot& sl = slots_[s];
  const int64_t want = ((int64_t)sl.len + n + kern::KV_PAGE - 1) / kern::KV_PAGE;
  return (int)std::max(int64_t(0), want - (int64_t)sl.pages.size());
}

void Model::take_pages(int s, int n) {
  Slot& sl = slots_[s];
  const int need = pages_needed(s, n);
  if (need > (int)free_pages_.size()) FAIL("K / V pool exhausted (%d pages needed, %zu free)", need, free_pages_.size());
  for (int i = 0; i < need; i++) {
    const int p = free_pages_.back();
    free_pages_.pop_back();
    page_ref_[p] = 1;
    dirty_idx_.push_back(s * maxp_ + (int)sl.pages.size());
    dirty_val_.push_back(p);
    sl.pages.push_back(p);
  }
}

Model::RamPool::~RamPool() {
  if (p) hipHostFree(p);
}
void Model::RamPool::take(size_t bytes) {
  // (not coherent: the card may keep what it has read in its cache)
  HIP_CHECK(hipHostMalloc((void**)&p, bytes, hipHostMallocMapped | hipHostMallocNonCoherent));
  n = bytes;
  memset(p, 0, bytes);
}

kern::KvPages Model::kv_layer(int attn_idx) const {
  kern::KvPages k;
  const size_t lb = (size_t)npages_ * full_page_bytes();  // bytes per layer pool
  k.k = (bf16_t*)(kv_base(false) + (size_t)attn_idx * lb);
  if (vpool_.size() || vram_.p) k.v = (bf16_t*)(kv_base(true) + (size_t)attn_idx * lb);
  k.fmt = full_kv_fmt(c_, o_);
  k.ptab = d_ptab_.as<int>();
  k.maxp = maxp_;
  k.kv_heads = full_kv();
  return k;
}

// Batched-decode row counts in the skinny range (runtime/sched/gemm.h lin_skinny) run kern::gemm_skinny where it
// supports the linear
// A step of more than 32 sequences that may round otherwise (Model::owes): the general GEMM's launch is faster on int8 / fp8 weights than k_skinny's, whose sums the kept steps have: Qwen3.5-9B
// at 64 rows, W8A16, 0.974 of the step; int4 weights 1.008 (9070 XT, 2026-12-27)
static thread_local bool t_owe_step = false;
static bool use_skinny(kern::DT xt, kern::DT wt, int M, int N, int K, bool swiglu) {
  if (t_owe_step && M > 32 && kern::dt_bits(xt) == 16 && (wt == WT::I8 || wt == WT::FP8)) return false;
  return sched::lin_skinny(kern::dt_bits(xt), M, kern::dt_bits(wt)) && kern::skinny_supported(xt, wt, M, N, K, swiglu);
}

// Whether a linear's bf16 weights [N][K] can lie in 12 bits (kern::Layout::Pack12): the decode kernel has units for them at every row
// count it takes, and the tile GEMM reads them beyond (kern::gemm_pack_ok). KORAT_PACK12=0: never; 1: the head only; 3 (a test of load): as if the layers
// from the third on did not fit the format
static bool packs(int N, int K, bool swiglu, bool head) {
  static const int on = getenv("KORAT_PACK12") ? atoi(getenv("KORAT_PACK12")) : 2;
  if (on < (head ? 1 : 2) || !rt::seg_enabled() || !kern::Pack12::ok(N, K)) return false;
  kern::GemvA g;
  g.x = (const void*)256; g.ldx = K; g.w = (const void*)256; g.ldw = K; g.wl = kern::Layout::Pack12; g.sw = (const float*)256;
  g.N = N; g.K = K; g.out = (void*)256; g.ldo = N; g.mode = kern::OutMode::StoreF32; g.swiglu = swiglu;
  for (int M : {1, 4, 16, 32, 64}) {
    g.M = M;
    if (!(M > 4 ? kern::seg_skinny_ok(g) : kern::seg_gemv_ok(g))) return false;
  }
  return true;
}

// ... done, without loss: a decode step reads every weight of the model, so the step gets shorter by the bytes it no longer reads
// (in_blocks_: the layers' stages and those of 12-bit weights are in different builds of the decode kernel; a head is one launch more, some 7 us, for a quarter of its bytes)
bool Model::pack(Linear& L, bool swiglu, bool head, int layer) {
  static const bool refuse = getenv("KORAT_PACK12") && atoi(getenv("KORAT_PACK12")) == 3;
  if (refuse && layer >= 2) return false;
  if ((in_blocks_ && !head) || !pack12_ok(L) || L.bias || !packs(L.N, L.K, swiglu, head)) return false;
  return pack_linear(L);
}

// a linear's rows run on the decode kernels (skinny units, GEMV), which know no bias
bool by_gemv(const Linear& L, kern::DT xt, int M, bool swiglu) {
  return use_skinny(xt, L.wt, M, L.N, L.K, swiglu) || (M <= 8 && kern::gemv_supported(xt, L.wt, M, L.K));
}

void Model::lora_lin(const Linear& L, const QAct& qa, int M, void* out, int64_t ldo, kern::OutMode mode) {
  if (!qa.xbp) FAIL("an adapter's linear without its bf16 rows");
  const bool store = mode == kern::OutMode::StoreBF16;
  DBuf t;
  if (store) t = DBuf((size_t)M * L.N * 4);
  float* y = store ? t.as<float>() : (float*)out;
  const int64_t ldy = store ? L.N : ldo;
  {
    LoraRun::Use none(nullptr);
    lin(L, qa, M, y, ldy, store ? kern::OutMode::StoreF32 : mode);
  }
  lora_tail(L, qa.xbp, qa.ldb, M, y, ldy);
  if (store) round_rows(y, ldy, M, L.N, (bf16_t*)out, ldo);
}

// a linear with adapters in this pass whose rows are few, or whose weights lie in blocks: the tail by itself, few rows as stages of the decode kernel (else: inside the tile product)
static bool lora_few(const Linear& L, int M) { return L.has_lora() && (M <= kern::kSegMaxRows || L.low) && L.lora_active(); }
static bool lora_many(const Linear& L, int M) { return L.has_lora() && M > kern::kSegMaxRows && !L.low && L.lora_active(); }

bool Model::can_first_rows(const Linear& L) { return !L.bias && !L.has_lora() && L.wt != WT::GG && L.wt != WT::NF4 && (!L.low || low_can_first(L)); }

bool Model::first_rows(const Linear& L, const QAct& qa, int M, int n, float* out, int64_t ldo) {
  if (L.low) return low_first(L, qa, n, out, ldo);
  if (qa.xl != kern::Layout::Rows || !kern::gemv_supported(qa.xt, L.wt, M, L.K)) {
    DBuf all((size_t)M * L.N * 4);
    lin(L, qa, M, all.get(), L.N, kern::OutMode::StoreF32);
    HIP_CHECK(hipMemcpy2DAsync(out, (size_t)ldo * 4, all.get(), (size_t)L.N * 4, (size_t)n * 4, M, hipMemcpyDeviceToDevice, st_main()));
    return true;
  }
  // (more than four rows: a block drafter's. In one reading of the weights where there are units for it: rows in 8 bits up to eight, others on skinny units)
  const int some = kern::dt_bits(qa.xt) == 8 ? 8 : M > 4 && use_skinny(qa.xt, L.wt, M, n, L.K, false) ? M : 4;
  for (int m0 = 0; m0 < M; m0 += some) {
    kern::GemvA g;
    g.x = (const uint8_t*)qa.x + (size_t)m0 * qa.ld * kern::dt_bits(qa.xt) / 8; g.ldx = qa.ld; g.xt = qa.xt; g.sx = qa.sx ? qa.sx + m0 : nullptr;
    if (L.packed()) g.w = L.wp(), g.ldw = L.K, g.wl = kern::Layout::Pack12, g.sw = L.pk_head();
    else g.w = L.wp(), g.ldw = L.wld(), g.wl = L.wl, g.wt = L.wt, g.sw = L.ws.as<float>();
    g.M = std::min(some, M - m0); g.N = n; g.K = L.K;
    g.out = out + (size_t)m0 * ldo; g.ldo = ldo; g.mode = kern::OutMode::StoreF32;
    if (g.M > 4 && kern::dt_bits(qa.xt) != 8) {
      if (rt::seg_skinny(g)) continue;
      if (L.packed()) return false;
      kern::gemm_skinny(g, st_main(), sched::skinny_shape(g.xt, g.wt, g.M, g.N, g.K));
      continue;
    }
    if (rt::seg_gemv(g)) continue;
    if (L.packed()) return false;
    kern::gemv(g, st_main());
  }
  return true;
}

int Model::run_rows() const {
  if (c_.chonk.on) return kern::kSegMaxRows;  // (any number of rows has a step's: chonk_step)
  // (weights that stay in a file's blocks or in one to two bits: products defined by the row alone, arch/blockq.h, arch/lowbit.h)
  const auto codes = [&](const StagePrec& p, const Linear& L) { return !L.K || L.low || act(p, L) == WT::I8 || act(p, L) == WT::I4; };
  bool all = !lora_ && codes(o_.head, lm_head_) && (!moe_ || moe_->act_int());  // (an adapter's sums are 16-bit ones)
  for (const Layer& L : layers_) all = all && codes(o_.dense, L.o) && codes(o_.dense, L.linear ? L.qkvz : L.qkv) && codes(o_.dense, L.gate_up) && codes(o_.dense, L.down);
  return all ? kern::kSegMaxRows : 8;
}
int Model::most_guesses() const { return draft_ ? std::min(draft_->c.block, most_run()) - 1 : has_mtp() ? kRunOwing - 1 : 0; }
int Model::plan_guesses() const { return draft_ && !c_.n_linear() ? std::max(7, most_guesses()) : 7; }
int Model::step_rows(const Linear& L, kern::DT xt, int M, bool swiglu) const {
  if (!as_steps_ || M <= 4 || kern::dt_bits(xt) != 16 || L.low) return 0;
  if (steps_of_ > 4) return M == steps_of_ ? 0 : steps_of_;  // (a step of so many rows has the skinny units' sums: blocks of as many)
  if (M <= 8 && !use_skinny(xt, L.wt, M, L.N, L.K, swiglu)) return 0;
  return L.wt == WT::BF16 && !L.packed() && kern::gemv_supported(xt, L.wt, 8, L.K) ? 8 : 4;
}
// rows [m0, m0 + n) of prepared activations
void act_rows(QAct& v, const QAct& qa, int m0, int n) {
  v.x = (const uint8_t*)qa.x + (size_t)m0 * qa.ld * kern::dt_bits(qa.xt) / 8;
  v.xt = qa.xt; v.sx = qa.sx ? qa.sx + m0 : nullptr; v.ld = qa.ld; v.xl = qa.xl;
  v.xbp = qa.xbp ? qa.xbp + (size_t)m0 * qa.ldb : nullptr; v.ldb = qa.ldb; v.M = n; v.K = qa.K;
}

void Model::lin(const Linear& L, const QAct& qa, int M, void* out, int64_t ldo, kern::OutMode mode, bool bias) {
  if (sums_ == Sums::Prompt && !L.low) return chonk_prompt(L, qa, M, out, ldo, mode);
  if (lora_few(L, M)) return lora_lin(L, qa, M, out, ldo, mode);
  if (sums_ == Sums::Step && chonk_step(L, qa, M, out, ldo, mode)) return;
  if (as_steps_ && M > 8 && mode == kern::OutMode::AddF32 && kern::dt_quantized(qa.xt) && !(qa.xt == WT::I8 && L.wt == WT::I4) && ldo == L.N && L.N % 256 == 0) {
    // (the units of many rows add onto the residual in one rounding, a step's in two, but for int4 weights on int8 rows: the sums by themselves, then added)
    DBuf t((size_t)M * L.N * 4);
    lin(L, qa, M, t.get(), L.N, kern::OutMode::StoreF32, bias);
    if (!ones_) {
      std::vector<float> v(2 * kern::kSegMaxRows, 1.f);
      std::fill_n(v.begin() + kern::kSegMaxRows, kern::kSegMaxRows, 1e4f);
      ones_ = upload(v, false);
    }
    // (out += 1 x t: as the shared expert's gate, wide open, where that stage takes the width)
    if (!rt::seg_add_sig(t.as<float>(), ones_.as<float>() + kern::kSegMaxRows, 1, M, L.N, (float*)out)) kern::hc_inject((float*)out, t.as<float>(), ones_.as<float>(), M, 1, L.N, st_main());
    return;
  }
  if (lora_many(L, M)) {
    DBuf s;
    kern::GemmOut go;
    go.out = out; go.ldo = ldo; go.mode = mode;
    return linear_rows(L, qa, 0, M, go, lora_extra(L, qa.xbp, qa.ldb, M, s));
  }
  if (const int b = step_rows(L, qa.xt, M, false); b && b < M && qa.xl == kern::Layout::Rows) {
    for (int k = 0; k < M; k += b) {
      const int m0 = b > 4 && b == steps_of_ && mode != kern::OutMode::AddF32 ? std::min(k, M - b) : k;  // (the last block as large as the others: rows twice)
      QAct v;
      act_rows(v, qa, m0, std::min(b, M - m0));
      lin(L, v, v.M, (uint8_t*)out + (size_t)m0 * ldo * (mode == kern::OutMode::StoreBF16 ? 2 : 4), ldo, mode, bias);
    }
    return;
  }
  if (L.bias && bias && mode != kern::OutMode::StoreBF16 && (L.low || by_gemv(L, qa.xt, M))) {
    lin(L, qa, M, out, ldo, mode, false);
    kern::add_row_vec((float*)out, ldo, M, L.N, L.bias.as<float>(), st_main());
    return;
  }
  if (L.bias && bias) {  // (a bf16 store rounds once: the GEMM's own bias)
    kern::GemmOut go;
    go.out = out; go.ldo = ldo; go.mode = mode;
    linear(L, qa, go);
    return;
  }
  const bool sk = !(as_steps_ && step_rows(L, qa.xt, M, false)) && use_skinny(qa.xt, L.wt, M, L.N, L.K, false);
  if (L.packed() && qa.xl == kern::Layout::Rows) {  // bf16 weights in 12 bits (more than 64 rows: their GEMM, act_layout)
    if (sk || M <= 8) {
      kern::GemvA g;
      g.x = qa.x; g.ldx = qa.ld; g.xt = qa.xt;
      g.w = L.wp(); g.ldw = L.K; g.wl = kern::Layout::Pack12; g.sw = L.pk_head();
      g.M = M; g.N = L.N; g.K = L.K;
      g.out = out; g.ldo = ldo; g.mode = mode;
      if (sk ? rt::seg_skinny(g) : rt::seg_gemv(g)) return;
    }
    // no unit for this call: the weights unpacked for the kernels of plain ones, a head's in slices of output columns
    const int nb = std::min(L.N, 32768);
    for (int n0 = 0; n0 < L.N; n0 += nb) {
      const Linear S = unpacked(L, n0, std::min(nb, L.N - n0));
      lin(S, qa, M, (uint8_t*)out + (size_t)n0 * (mode == kern::OutMode::StoreBF16 ? 2 : 4), ldo, mode);
    }
    return;
  }
  if (sk || (M <= 8 && kern::gemv_supported(qa.xt, L.wt, M, L.K))) {
    kern::GemvA g;
    g.x = qa.x; g.ldx = qa.ld; g.xt = qa.xt; g.sx = qa.sx;
    g.w = L.wp(); g.ldw = L.wld(); g.wl = L.wl; g.wt = L.wt; g.sw = L.ws.as<float>();
    g.M = M; g.N = L.N; g.K = L.K;
    g.out = out; g.ldo = ldo; g.mode = mode;
    if (sk) {
      if (!rt::seg_skinny(g)) kern::gemm_skinny(g, st_main(), sched::skinny_shape(g.xt, g.wt, M, g.N, g.K));
    } else if (!rt::seg_gemv(g)) {
      kern::gemv(g, st_main());
    }
    return;
  }
  kern::GemmOut go;
  go.out = out; go.ldo = ldo; go.mode = mode;
  linear(L, qa, go);
}

void Model::lin_swiglu(const Linear& L, const QAct& qa, int M, bf16_t* out, int64_t ldo, kern::Layout ol) {
  if (lora_few(L, M) && ol == kern::Layout::Rows) {
    DBuf t((size_t)M * L.N * 4);
    lora_lin(L, qa, M, t.get(), L.N, kern::OutMode::StoreF32);
    kern::GluRowsA g;
    g.gu = t.as<float>(); g.ld = L.N; g.M = M; g.F = L.N / 2; g.out = out; g.ldo = ldo;
    if (L.wt == WT::GG && !L.low) g.up = g.gu + g.F;  // (its rows: the gate's, then the others')
    if (!rt::seg_glu_rows(g)) kern::glu_rows(g, st_main());
    return;
  }
  if (L.has_lora() && L.lora_active()) {
    DBuf s;
    return linear_glu(L, qa, out, ldo, false, kern::Glu::Silu, lora_extra(L, qa.xbp, qa.ldb, M, s), ol);
  }
  if (const int b = step_rows(L, qa.xt, M, true); b && b < M && qa.xl == kern::Layout::Rows && ol == kern::Layout::Rows) {
    for (int k = 0; k < M; k += b) {
      const int m0 = b > 4 && b == steps_of_ ? std::min(k, M - b) : k;
      QAct v;
      act_rows(v, qa, m0, std::min(b, M - m0));
      lin_swiglu(L, v, v.M, out + (size_t)m0 * ldo, ldo, ol);
    }
    return;
  }
  if (L.bias) {  // (before the activation: the GEMM's; linear_swiglu knows none)
    linear_glu(L, qa, out, ldo, false, kern::Glu::Silu, {}, ol);
    return;
  }
  const bool sk = !(as_steps_ && step_rows(L, qa.xt, M, true)) && use_skinny(qa.xt, L.wt, M, L.N, L.K, true);
  if (L.packed() && qa.xl == kern::Layout::Rows) {  // bf16 weights in 12 bits, as lin
    if (sk || M <= 8) {
      kern::GemvA g;
      g.x = qa.x; g.ldx = qa.ld; g.xt = qa.xt;
      g.w = L.wp(); g.ldw = L.K; g.wl = kern::Layout::Pack12; g.sw = L.pk_head();
      g.M = M; g.N = L.N; g.K = L.K;
      g.out = out; g.ldo = ldo; g.swiglu = true;
      if (sk ? rt::seg_skinny(g) : rt::seg_gemv(g)) return;
    }
    lin_swiglu(unpacked(L, 0, L.N), qa, M, out, ldo, ol);
    return;
  }
  if (sk || (M <= 8 && kern::gemv_supported(qa.xt, L.wt, M, L.K))) {
    kern::GemvA g;
    g.x = qa.x; g.ldx = qa.ld; g.xt = qa.xt; g.sx = qa.sx;
    g.w = L.wp(); g.ldw = L.wld(); g.wl = L.wl; g.wt = L.wt; g.sw = L.ws.as<float>();
    g.M = M; g.N = L.N; g.K = L.K;
    g.out = out; g.ldo = ldo; g.swiglu = true;
    if (sk) {
      if (!rt::seg_skinny(g)) kern::gemm_skinny(g, st_main(), sched::skinny_shape(g.xt, g.wt, M, g.N, g.K));
    } else if (!rt::seg_gemv(g)) {
      kern::gemv(g, st_main());
    }
    return;
  }
  if (ldo != L.N / 2) FAIL("lin_swiglu: ldo");
  linear_swiglu(L, qa, out, ldo, false, ol);
}

void Model::lin_gelu(const Linear& L, const QAct& qa, int M, bf16_t* out, kern::Layout ol) {
  const bool sk = use_skinny(qa.xt, L.wt, M, L.N, L.K, true), few = sk || (M <= 8 && (L.packed() || kern::gemv_supported(qa.xt, L.wt, M, L.K)));
  if (!few || qa.xl != kern::Layout::Rows) return linear_glu(L, qa, out, L.N / 2, false, kern::Glu::Gelu, {}, ol);
  kern::GemvA g;
  g.x = qa.x; g.ldx = qa.ld; g.xt = qa.xt; g.sx = qa.sx;
  if (L.packed()) g.w = L.wp(), g.ldw = L.K, g.wl = kern::Layout::Pack12, g.sw = L.pk_head();
  else g.w = L.wp(), g.ldw = L.wld(), g.wl = L.wl, g.wt = L.wt, g.sw = L.ws.as<float>();
  g.M = M; g.N = L.N; g.K = L.K;
  g.out = out; g.ldo = L.N / 2; g.swiglu = true; g.glu = 1;
  if (rt::seg_scope_open() && (sk ? rt::seg_skinny(g) : rt::seg_gemv(g))) return;
  DBuf gu((size_t)M * L.N * 4);  // the sums, then the gate
  lin(L, qa, M, gu.get(), L.N, kern::OutMode::StoreF32);
  kern::glu_gelu(gu.as<float>(), L.N, M, L.N / 2, out, L.N / 2, st_main());
}

// small bf16-weight linears (GDN a / b, router, shared-expert gate) on bf16 rows
static thread_local bool t_as_steps = false;  // Model::as_steps_, for the function below
void Model::as_steps(bool on) { as_steps_ = t_as_steps = on; }
void lin_bf16(const Linear& L, const bf16_t* x, int64_t ldx, int M, void* out, int64_t ldo, kern::OutMode mode) {
  if (t_as_steps && M > 8 && M <= kern::kSegMaxRows) {  // (up to 8 rows: the sums of one)
    for (int m0 = 0; m0 < M; m0 += 8) lin_bf16(L, x + (size_t)m0 * ldx, ldx, std::min(8, M - m0), (uint8_t*)out + (size_t)m0 * ldo * (mode == kern::OutMode::StoreBF16 ? 2 : 4), ldo, mode);
    return;
  }
  if (lora_few(L, M) || lora_many(L, M)) {
    const bool store = mode == kern::OutMode::StoreBF16;
    DBuf t;
    if (store) t = DBuf((size_t)M * L.N * 4);
    float* y = store ? t.as<float>() : (float*)out;
    {
      LoraRun::Use none(nullptr);
      lin_bf16(L, x, ldx, M, y, store ? L.N : ldo, store ? kern::OutMode::StoreF32 : mode);
    }
    lora_tail(L, x, ldx, M, y, store ? L.N : ldo);
    if (store) round_rows(y, L.N, M, L.N, (bf16_t*)out, ldo);
    return;
  }
  if (M <= 8 && kern::gemv_supported(WT::BF16, L.wt, M, L.K)) {
    kern::GemvA g;
    g.x = x; g.ldx = ldx; g.xt = WT::BF16;
    g.w = L.wp(); g.ldw = L.wld(); g.wl = L.wl; g.wt = L.wt; g.sw = L.ws.as<float>();
    g.M = M; g.N = L.N; g.K = L.K;
    g.out = out; g.ldo = ldo; g.mode = mode;
    if (!rt::seg_gemv(g)) kern::gemv(g, st_main());
    return;
  }
  if (M <= kern::kSegSkinnyMaxRows && L.wt == WT::BF16 && !L.bias) {  // the general GEMM's sums as a stage of the decode segment
    // (more than kSegMaxRows rows: row blocks, where a scope is open for the pass - a short prefill)
    kern::GemvA g;
    g.x = x; g.ldx = ldx; g.xt = WT::BF16;
    g.w = L.wp(); g.ldw = L.wld(); g.wl = L.wl; g.wt = L.wt;
    g.M = M; g.N = L.N; g.K = L.K;
    g.out = out; g.ldo = ldo; g.mode = mode;
    if (rt::seg_gemm16(g)) return;
  }
  kern::GemmOut go;
  go.out = out; go.ldo = ldo; go.mode = mode;
  linear_any(L, x, ldx, M, go);
}

// the compressed index keys of the pass's rows (QSA); returns the indexer's rows, whose queries choose
DBuf Model::index_keys(const Layer& L, const float* in, kern::Pro pro, const float* vec, const Rows& R) {
  const int M = R.M, H = c_.hidden, S = (int)slots_.size(), ratio = c_.idx_ratio, ID = c_.idx_dim, nh = c_.idx_heads, ldqk = L.idx_qk.N;
  DBuf iq((size_t)M * ldqk * 2);
  QAct qi;
  quant_act(qi, in, H, M, H, pro, vec, c_.eps, L.idx_qk, act(o_.dense, L.idx_qk));
  lin(L.idx_qk, qi, M, iq.get(), ldqk, kern::OutMode::StoreBF16);
  const int64_t kcs = (cap_ / ratio) * ID, tls = (int64_t)kern::QSA_TAIL * (ID + c_.rot_dim);
  kern::QsaKeyA ka;
  ka.qk = iq.as<bf16_t>(); ka.ldqk = ldqk; ka.nh = nh; ka.D = ID; ka.rot = c_.rot_dim;
  ka.kw = L.idx_kn.as<float>(); ka.eps = c_.eps; ka.cs = R.cs.as<float>();
  ka.kc = qsa_kc_.as<float>() + (int64_t)L.attn_idx * S * kcs; ka.kc_stride = kcs;
  ka.tail = qsa_tail_.as<float>() + (int64_t)L.attn_idx * S * tls; ka.tail_stride = tls;
  ka.g_slot = R.q_gs.as<int>(); ka.g_idx = R.q_gg.as<int>(); ka.g_start = R.q_gst.as<int>(); ka.g_r0 = R.q_gr0.as<int>();
  ka.ng = R.q_ng;
  ka.t_row = R.q_tr.as<int>(); ka.t_slot = R.q_ts.as<int>(); ka.t_pos = R.q_tp.as<int>(); ka.nt = R.q_nt;
  kern::qsa_keys(ka, st_main());
  return iq;
}

static kern::DeltaArgs delta_shape(const Config& c, int n) {
  kern::DeltaArgs d;
  d.ldm = c.conv_dim() + c.value_dim(); d.ldab = 2 * c.lin_nv; d.M = n; d.nk = c.lin_nk; d.nv = c.lin_nv; d.dk = c.lin_dk; d.dv = c.lin_dv; d.chunked = true;
  // (opt-in: takes S as one fp16 number into the products. Only where the asm kernels do not take the shape: they are faster on their exact products, Qwen3.5-9B int8 under bf16
  // at 72 / 512 / 4096 tokens 18.73 / 61.9 / 472.6 ms against 19.96 / 62.5 / 480.6, 2026-12-27)
  d.fp16 = sched::lossy().gdn_fp16 && !kern::delta_fused(d);
  return d;
}

// a layer's states and what they are owed; table: kern::GdnDecA::owe
void Model::owe_args(const Layer& L, kern::GdnDecA& g, const void* table, int first) const {
  const int64_t S = (int64_t)slots_.size(), at = L.lin_idx * S + first, cs = int64_t(3) * c_.conv_dim(), rs = (int64_t)c_.lin_nv * c_.lin_dk * c_.lin_dv;
  g.conv_state = conv_.as<float>() + at * cs; g.conv_stride = cs;
  g.rec_state = rec_.as<float>() + at * rs; g.rec_stride = rs;
  g.nk = c_.lin_nk; g.nv = c_.lin_nv; g.dk = c_.lin_dk; g.dv = c_.lin_dv; g.eps = c_.eps;
  g.owe = table;
  g.owe_p = owe_p_;
  g.owe_at = (uint32_t)(at * c_.lin_nv * kern::gdn_owe_kb(owe_p_) * 4);  // (KB a head, in 256 bytes)
}

void Model::delta_rows(const Layer& L, const bf16_t* mixed, const bf16_t* ab, int n, int slot, bf16_t* out, kern::Layout ol, int r0) {
  const int KD = c_.key_dim(), VD = c_.value_dim(), C = c_.conv_dim(), nv = c_.lin_nv, S = (int)slots_.size();
  const int64_t cstride = int64_t(3) * C, rstride = (int64_t)nv * c_.lin_dk * c_.lin_dv;
  float* conv_l = conv_.as<float>() + (int64_t)L.lin_idx * S * cstride;
  float* rec_l = rec_.as<float>() + (int64_t)L.lin_idx * S * rstride;
  kern::DeltaArgs d = delta_shape(c_, n);
  d.mixed = mixed;
  d.ab = ab;
  d.z = mixed + C; d.ldz = C + VD;
  d.conv_w = L.conv_w.as<float>(); d.conv_state = conv_l + (int64_t)slot * cstride;
  d.A_log = L.A_log.as<float>(); d.dt_bias = L.dt_bias.as<float>(); d.norm_w = L.gnorm.as<float>();
  d.state = rec_l + (int64_t)slot * rstride;
  d.out = out; d.ldo = VD; d.ol = ol;
  if (ol == kern::Layout::Rows) d.out += (int64_t)r0 * VD;
  else d.or0 = r0;
  d.eps = c_.eps;
  d.gate_sigmoid = c_.gdn_gate_sigmoid;
  sched::recur_plan(d);
  if (d.free) {
    DBuf met(kern::delta_met_bytes(d.nk));
    d.ring = met.as<float>();
    return kern::delta_rule(d, st_main());
  }
  // scratch: the fused path keeps v, o, the gates and q k in registers
  const bool fused = kern::delta_fused(d);
  const size_t nr = (size_t)kern::delta_rows(n);  // (whole 16-token chunks: the last one is filled up)
  DBuf dq(nr * KD * 4), dk(nr * KD * 4), dv(fused ? 0 : nr * VD * 4), dqk(fused ? 0 : (size_t)n * c_.lin_nk * 4),
      dg(fused ? 0 : (size_t)n * nv * 2 * 4), dor(fused ? 0 : nr * VD * 4), dring(fused ? kern::delta_ring_bytes(nv) : 0);
  d.q = dq.as<float>(); d.k = dk.as<float>(); d.v = dv.as<float>(); d.qk = dqk.as<float>();
  d.gates = dg.as<float>(); d.o = dor.as<float>(); d.ring = dring.as<float>();
  // chunk-parallel pre-pass scratch: delta_rule then runs pre-pass + chunk loop (same bits)
  DBuf dpre;
  if (n >= 16 && !device::on_hip(device::Family::Gdn)) {
    dpre = DBuf(kern::delta_pre_bytes((int64_t)nr, nv));
    d.pre = dpre.as<float>();
  }
  kern::delta_rule(d, st_main());
}

void Model::mixer(const Layer& L, int l, const float* in, kern::Pro pro, const float* vec, float* out, kern::OutMode mode,
                  const Rows& R) {
  const int M = R.M, H = c_.hidden;
  const int S = (int)slots_.size();
  QAct qa;
  if (L.linear) {
    const int VD = c_.value_dim(), C = c_.conv_dim(), nv = c_.lin_nv;
    quant_act(qa, in, H, M, H, pro, vec, c_.eps, L.qkvz, act(o_.dense, L.qkvz), !L.qkvz.low);
    // (a prefill's rows go to o_proj as it reads them: the loop kernel writes either layout)
    kern::Layout ol = R.nd ? kern::Layout::Rows : act_in_layout(L.o, act(o_.dense, L.o), WT::BF16, false, nullptr, M);
    for (auto& sg : R.pre)
      if (!kern::delta_fused(delta_shape(c_, sg.n))) ol = kern::Layout::Rows;
    // (a pass with runs keeps both for the states' sake: in one piece, the gates behind the projections. A trial in buffers of its own: keep_rows)
    const bool trial = trial_ && trial_->slot >= 0;
    const size_t mzb = (size_t)M * (C + VD) * 2;
    DBuf mz_own(trial ? 0 : mzb + (R.log ? (size_t)M * 2 * nv * 2 : 0)), ab_own(trial || R.log ? 0 : (size_t)M * 2 * nv * 2);
    DBuf& mz = trial ? trial_->mz[L.lin_idx] : mz_own;
    bf16_t* const ab = trial ? trial_->ab[L.lin_idx].as<bf16_t>() : R.log ? (bf16_t*)(mz.as<uint8_t>() + mzb) : ab_own.as<bf16_t>();
    DBuf dout((size_t)kern::lay_bytes(ol, M, (int64_t)VD * 2));
    if (L.qkvz.low && !L.ab.low) {  // the normed rows as they are for the gates, first: a step then has no barrier between the two
      QAct qn;
      quant_act(qn, in, H, M, H, pro, vec, c_.eps, L.ab, WT::BF16);
      if (qn.xl == kern::Layout::Rows) lin_bf16(L.ab, (const bf16_t*)qn.x, qn.ld, M, ab, 2 * nv, kern::OutMode::StoreBF16);
      else lin(L.ab, qn, M, ab, 2 * nv, kern::OutMode::StoreBF16);  // (a long prompt's lie in fragments, act_layout)
    }
    lin(L.qkvz, qa, M, mz.get(), C + VD, kern::OutMode::StoreBF16);
    if (L.ab.low) lin(L.ab, qa, M, ab, 2 * nv, kern::OutMode::StoreBF16);  // (weights of one bit too, on the same rows)
    else if (!L.qkvz.low) lin_bf16(L.ab, qa.xbp, qa.ldb, M, ab, 2 * nv, kern::OutMode::StoreBF16);
    const int64_t cstride = int64_t(3) * C, rstride = (int64_t)nv * c_.lin_dk * c_.lin_dv;
    float* conv_l = conv_.as<float>() + (int64_t)L.lin_idx * S * cstride;
    float* rec_l = rec_.as<float>() + (int64_t)L.lin_idx * S * rstride;
    if (R.n1) {
      DBuf scr(kern::gdn_decode_scratch(R.n1, c_.lin_nk, nv, c_.lin_dk, c_.lin_dv));
      kern::GdnDecA g;
      g.mixed = mz.as<bf16_t>(); g.ldm = C + VD;
      g.ab = ab; g.ldab = 2 * nv;
      g.z = mz.as<bf16_t>() + C; g.ldz = C + VD;
      g.conv_w = L.conv_w.as<float>(); g.A_log = L.A_log.as<float>(); g.dt_bias = L.dt_bias.as<float>();
      g.norm_w = L.gnorm.as<float>();
      g.conv_state = conv_l; g.conv_stride = cstride;
      g.rec_state = rec_l; g.rec_stride = rstride;
      g.slot = R.d_slot.as<int>(); g.slot0 = R.slot[0];
      g.M = R.n1; g.nk = c_.lin_nk; g.nv = nv; g.dk = c_.lin_dk; g.dv = c_.lin_dv; g.eps = c_.eps;
      g.gate_sigmoid = c_.gdn_gate_sigmoid;
      g.scratch = scr.as<float>();
      g.out = dout.as<bf16_t>(); g.ldo = VD;
      if (R.n1 <= max_seqs()) g.sync = d_gdn_sync_.as<int>();
      if (R.owe) {
        owe_args(L, g, R.d_owe.as<void>(), R.owe_first);
        g.slot0 = R.slot[0] - R.owe_first;
        g.owe_stream = R.owe_all;
        const auto put = [&] { if (!rt::seg_gdn(g)) FAIL("internal: a step whose states are owed updates"); };
        if (rt::seg_scope_open()) put();
        else { rt::SegScope own(true, false); put(); }
      } else if (!rt::seg_gdn(g)) rt::gdn_decode(g, st_main());
    }
    for (auto& sg : R.runs)
      gdn_rows(L, mz.as<bf16_t>() + (int64_t)sg.r0 * (C + VD), ab + (int64_t)sg.r0 * 2 * nv, sg.n, dout.as<bf16_t>() + (int64_t)sg.r0 * VD, sg.slot, slots_[sg.slot].pend, M);
    prof("gdn_proj");
    for (auto& sg : R.pre)
      delta_rows(L, mz.as<bf16_t>() + (int64_t)sg.r0 * (C + VD), ab + (int64_t)sg.r0 * 2 * nv, sg.n, sg.slot, dout.as<bf16_t>(), ol, sg.r0);
    if (R.log && M == R.nd) R.log->mz.push_back(std::move(mz)), R.log->M = M;
    else if (R.log) {  // (with a prompt's piece behind them: the decode rows alone, a pass's worth of every layer would be GB)
      const size_t a = (size_t)R.nd * (C + VD) * 2, b = (size_t)R.nd * 2 * nv * 2;
      DBuf few(a + b);
      HIP_CHECK(hipMemcpyAsync(few.get(), mz.get(), a, hipMemcpyDeviceToDevice, st_main()));
      HIP_CHECK(hipMemcpyAsync(few.as<uint8_t>() + a, ab, b, hipMemcpyDeviceToDevice, st_main()));
      R.log->mz.push_back(std::move(few)), R.log->M = R.nd;
    }
    prof("gdn_rule");
    QAct qo;
    quant_act(qo, dout.get(), VD, M, VD, kern::Pro::BF16, nullptr, 0.f, L.o, act(o_.dense, L.o), false, ol);
    lin(L.o, qo, M, out, H, mode);
  } else {
    const int D = c_.head_dim, nq = c_.heads * D, nkv = c_.kv_heads * D, ld = 2 * nq + 2 * nkv;
    quant_act(qa, in, H, M, H, pro, vec, c_.eps, L.qkv, act(o_.dense, L.qkv));
    DBuf qkv((size_t)M * ld * 2), q((size_t)M * nq * 2);
    lin(L.qkv, qa, M, qkv.get(), ld, kern::OutMode::StoreBF16);
    const int64_t kvts = nkv;
    const kern::KvPages kv = kv_layer(L.attn_idx);
    kern::QKVCacheA qc;
    qc.qkv = qkv.as<bf16_t>(); qc.ld = ld; qc.M = M; qc.heads = c_.heads; qc.kv_heads = c_.kv_heads; qc.D = D;
    qc.rot = c_.rot_dim; qc.qw = L.qn.as<float>(); qc.kw = L.kn.as<float>(); qc.eps = c_.eps; qc.cs = R.cs.as<float>();
    qc.slot = R.d_slot.as<int>(); qc.pos = R.d_pos.as<int>();
    qc.q_out = q.as<bf16_t>(); qc.ldq = nq; qc.kv = kv;
    if (!R.nd && R.pre.size() == 1) qc.run = R.pre[0].start;
    const bool four = kv.fmt != kern::KvFmt::BF16;  // (arch/kv4.h, heads of 256: rows go through pages of bf16)
    const size_t wide = (size_t)c_.kv_heads * kern::KV_PAGE * D * 2;
    DBuf wk, wv;
    if (four) {
      wk = DBuf((size_t)R.w_pages * wide), wv = DBuf((size_t)R.w_pages * wide);
      qc.kv = {wk.as<bf16_t>(), wv.as<bf16_t>(), R.d_wpage.as<int>(), R.w_pages, c_.kv_heads};
      qc.slot = R.d_wslot.as<int>(); qc.pos = R.d_wpos.as<int>();
      if (R.w_run >= 0) qc.run = R.w_run;
    }
    if (!rt::seg_qkv_cache(qc)) kern::qkv_cache(qc, st_main());
    if (four) {
      kern::Kv4PackA pk;
      pk.k = wk.as<bf16_t>(); pk.v = wv.as<bf16_t>(); pk.from = R.d_wpos.as<int>(); pk.to = kv;
      pk.slot = R.d_slot.as<int>(); pk.pos = R.d_pos.as<int>(); pk.M = M;
      kern::kv4_pack(pk, st_main());
    }
    if (keys_only_) {  // (the next-token layer behind a prompt's chunk: mtp.cpp)
      if (c_.qsa()) index_keys(L, in, pro, vec, R);
      return;
    }
    const float scale = 1.f / std::sqrt((float)D);
    const bool paged = kern::attn_prefill_supported(c_.heads, c_.kv_heads, D);  // else: the generic flash kernel on a gathered copy
    // the output gate inside the attention kernels (same bits as the separate pass, one launch less per layer);
    // QSA rewrites rows in a second pass and the gathered flash path has no gate: those keep the separate pass
    // (nor where no row chooses, or a prompt's rows that do go by tiles, sched::attn_by_tiles)
    int pre_len = 0;
    for (auto& sg : R.pre) pre_len = std::max(pre_len, sg.start + sg.n);
    const bool tiles = paged && R.q_rs && pre_len && sched::attn_by_tiles(c_.heads, c_.kv_heads, M - R.nd, pre_len, c_.idx_budget);
    // the last rows of a prompt's piece, those that choose (Rows::q_sr)
    auto choose = [&](const Rows::Seg& sg) { return c_.qsa() ? std::clamp(sg.start + sg.n - ((c_.idx_budget / c_.idx_ratio + 1) * c_.idx_ratio - 1), 0, sg.n) : 0; };
    const bool fuse_gate = paged && (!c_.qsa() || tiles || (!R.q_rs && !R.nd));
    const bf16_t* gsrc = qkv.as<bf16_t>() + D;  // gate of head h, row m: gsrc[m * ld + h * 2D + d]
    // the prefill's rows as o_proj reads them, rotated as well: a wave has a rotation's 256 columns
    kern::Layout ol = R.nd || !fuse_gate || device::on_hip(device::Family::Attn)
                          ? kern::Layout::Rows : act_in_layout(L.o, act(o_.dense, L.o), WT::BF16, false, nullptr, M);
    const bool turn = act_in_turns(L.o, ol, D);
    DBuf ob((size_t)kern::lay_bytes(ol, M, (int64_t)nq * 2));
    // steps: the rows of one token each; of a run, those whose keys end in the same page (the split of the keys, which sets the order of the sums, is a step's own)
    auto steps = [&](int r0, int n, int max_len, int seqs) {
      kern::AttnDecA a;
      a.q = q.as<bf16_t>() + (int64_t)r0 * nq; a.ldq = nq; a.kv = kv;
      a.slot = R.d_slot.as<int>() + r0; a.len = R.d_len.as<int>() + r0;
      a.items = n; a.heads = c_.heads; a.kv_heads = c_.kv_heads; a.max_len = max_len; a.scale = scale;
      a.seqs = seqs;
      DBuf scr(kern::attn_decode_scratch(n, c_.heads, std::max(sched::attn_dec_plan(a).ns, sched::attn_dec_splits_max(n, c_.kv_heads, max_len))));
      a.out = ob.as<bf16_t>() + (int64_t)r0 * nq; a.ldo = nq; a.scratch = scr.as<float>();
      if (n <= sync_rows()) a.sync = d_attn_sync_.as<int>();
      if (fuse_gate) a.gate = gsrc + (int64_t)r0 * ld, a.ldg = ld, a.ghs = int64_t(2) * D;
      if (!rt::seg_attn_decode(a)) rt::attn_decode(a, st_main());
    };
    const int seqs = R.n1 + (int)R.runs.size();
    if (four && R.nd) {
      attn_rows({kv, c_.heads, D, 0, scale}, q.as<bf16_t>(), ob.as<bf16_t>(), R, true);
      if (fuse_gate) kern::sigmoid_gate(ob.as<bf16_t>(), nq, gsrc, ld, 2 * D, R.nd, c_.heads, D, st_main());
    }
    if (R.n1 && !R.sparse && !four) steps(0, R.n1, R.max_dec_len, R.runs.empty() ? 0 : seqs);
    if (!R.sparse && !four)
      for (auto& sg : R.runs)
        for (int i = 0; i < sg.n;) {
          const int page = (sg.start + i) / kern::KV_PAGE, n = std::min(sg.n - i, (page + 1) * kern::KV_PAGE - sg.start - i);
          steps(sg.r0 + i, n, sg.start + i + n, seqs);
          i += n;
        }
    auto prefill = [&](const Rows::Seg& sg, const kern::RingTilesA* t) {
      kern::AttnPreA ap;
      ap.q = q.as<bf16_t>() + (int64_t)sg.r0 * nq; ap.ldq = nq;
      ap.kv = kv; ap.slot = sg.slot; ap.start = sg.start; ap.n = sg.n; ap.heads = c_.heads; ap.scale = scale;
      ap.out = ob.as<bf16_t>(); ap.ldo = nq; ap.ol = ol; ap.turn = turn;
      DBuf ok, ov;  // (the pages it reads, opened for the ring)
      if (four) {
        const int n = (sg.start + sg.n + kern::KV_PAGE - 1) / kern::KV_PAGE;
        ok = DBuf((size_t)n * wide), ov = DBuf((size_t)n * wide);
        kern::kv4_open(kv, sg.slot, n, ok.as<bf16_t>(), ov.as<bf16_t>(), st_main());
        ap.kv = {ok.as<bf16_t>(), ov.as<bf16_t>(), R.d_wpage.as<int>(), n, c_.kv_heads};
        ap.slot = 0;
      }
      if (t) ap.tl_head = t->head, ap.tl = t->tl, ap.tl_stride = t->tl_stride, ap.tl_heads = t->heads;
      if (ol == kern::Layout::Rows) ap.out += (int64_t)sg.r0 * nq;
      else ap.or0 = sg.r0;
      if (fuse_gate) ap.gate = gsrc + (int64_t)sg.r0 * ld, ap.ldg = ld, ap.ghs = int64_t(2) * D;
      rt::attn_prefill(ap, st_main());
    };
    if (tiles) {
      for (auto& sg : R.pre)
        if (!choose(sg)) prefill(sg, nullptr);
    } else if (R.sparse) {
    } else if (paged) {
      for (Rows::Seg sg : R.pre) {
        sg.n -= choose(sg);  // (rows that choose get theirs below)
        prefill(sg, nullptr);
      }
    } else for (auto& sg : R.pre) {
      // the slot's keys as contiguous rows for the flash kernel
      const int len = sg.start + sg.n;
      DBuf kg((size_t)len * kvts * 2), vg((size_t)len * kvts * 2);
      kern::kv_gather(kv, sg.slot, len, kg.as<bf16_t>(), vg.as<bf16_t>(), st_main());
      kern::AttnArgs at;
      at.q = q.as<bf16_t>() + (int64_t)sg.r0 * nq; at.q_ts = nq; at.q_hs = D;
      at.ka = kg.as<bf16_t>(); at.va = vg.as<bf16_t>();
      at.a_ts = kvts; at.a_hs = D; at.lenA = sg.start + sg.n;
      at.kb = at.ka; at.vb = at.va; at.b_ts = kvts; at.b_hs = D; at.lenB = 0;
      at.o = ob.as<bf16_t>() + (int64_t)sg.r0 * nq; at.o_ts = nq; at.o_hs = D;
      at.Mq = sg.n; at.heads = c_.heads; at.heads_per_kv = c_.heads / c_.kv_heads; at.d = D; at.scale = scale;
      at.kv_hi = R.d_hi.as<int>() + sg.r0;
      rt::attention(at, st_main());
    }
    if (c_.qsa()) {
      // QSA: keep the compressed index keys current; queries past `budget` complete groups attend only to their
      // selected groups (+ the incomplete one)
      const int ratio = c_.idx_ratio, ID = c_.idx_dim, nh = c_.idx_heads, ldqk = L.idx_qk.N;
      const DBuf iq = index_keys(L, in, pro, vec, R);
      const int64_t kcs = (cap_ / ratio) * ID;
      const float* const kc = qsa_kc_.as<float>() + (int64_t)L.attn_idx * S * kcs;
      // rows that select
      const int bg = c_.idx_budget / ratio, mg = R.q_mg;
      if (R.q_rs) {
        const int Rs = R.q_rs;
        const int64_t ild = (int64_t)bg * ratio + ratio;
        const bool block = sched::qsa_block(Rs, R.nd == 0 && R.pre.size() == 1);
        DBuf qn((size_t)(Rs + 7) / 8 * 8 * nh * ID * 4), scr((size_t)Rs * mg * 4), idx((size_t)Rs * ild * 4), cnt((size_t)Rs * 4);
        kern::QsaSelA sa;
        sa.qk = iq.as<bf16_t>(); sa.ldqk = ldqk; sa.nh = nh; sa.D = ID; sa.rot = c_.rot_dim;
        sa.qw = L.idx_qn.as<float>(); sa.eps = c_.eps; sa.cs = R.cs.as<float>();
        sa.kc = kc; sa.kc_stride = kcs;
        sa.row = R.q_sr.as<int>(); sa.slot = R.q_ss.as<int>(); sa.pos = R.q_sp.as<int>();
        sa.R = Rs; sa.max_groups = mg; sa.budget_groups = bg;
        sa.qn = qn.as<float>(); sa.scores = scr.as<float>(); sa.idx = idx.as<int>(); sa.idx_ld = ild; sa.cnt = cnt.as<int>();
        kern::qsa_select(sa, st_main(), block);
        // a prompt's rows by the tiles that 16 neighbours chose; the others (the first ones) a list each
        int alone = Rs;
        if (tiles) {
          for (auto& sg : R.pre) alone -= choose(sg);
          int s0 = alone;
          for (auto& sg : R.pre) {
            const int rs = choose(sg), hw = sched::attn_tile_heads(c_.heads, c_.kv_heads, sg.start + sg.n), blocks = kern::ring_tile_blocks(sg.n, hw);
            if (!rs) continue;
            kern::RingTilesA t;
            t.idx = sa.idx + s0 * ild; t.ild = ild; t.cnt = sa.cnt + s0; t.rs = rs;
            t.kv = kv; t.slot = sg.slot; t.n = sg.n; t.start = sg.start;
            t.heads = hw;
            t.tl_stride = kern::ring_tile_stride(sg.start + sg.n, ild, hw);
            DBuf tl((size_t)blocks * (t.tl_stride + 8));
            t.tl = tl.get(); t.head = (uint32_t*)(tl.as<uint8_t>() + (size_t)blocks * t.tl_stride);
            kern::ring_tiles(t, st_main());
            prefill(sg, &t);
            s0 += rs;
          }
        }
        if (alone) {
          DBuf ascr(rt::attn_decode_scratch(alone, c_.heads, (int)ild, c_.kv_heads));
          kern::AttnDecA a;
          a.q = q.as<bf16_t>(); a.ldq = nq; a.kv = kv;
          a.slot = R.q_ss.as<int>(); a.len = cnt.as<int>();
          a.items = alone; a.heads = c_.heads; a.kv_heads = c_.kv_heads; a.max_len = (int)ild; a.scale = scale;
          a.out = ob.as<bf16_t>(); a.ldo = nq; a.scratch = ascr.as<float>();
          a.kv_idx = idx.as<int>(); a.kv_ld = ild; a.qrow = R.q_sr.as<int>();
          if (alone <= max_seqs()) a.sync = d_attn_sync_.as<int>();
          if (fuse_gate) a.gate = gsrc, a.ldg = ld, a.ghs = int64_t(2) * D;
          rt::attn_decode(a, st_main());
        }
      }
    }
    if (!fuse_gate) kern::sigmoid_gate(ob.as<bf16_t>(), nq, qkv.as<bf16_t>() + D, ld, 2 * D, M, c_.heads, D, st_main());
    QAct qo;
    quant_act(qo, ob.get(), nq, M, nq, kern::Pro::BF16, nullptr, 0.f, L.o, act(o_.dense, L.o), false, ol, turn);
    lin(L.o, qo, M, out, H, mode);
  }
}

// attention of a plain transformer: q / k norm where the model has one, RoPE over the whole head, no output gate
void Model::plain_attn(const Layer& L, const float* in, float* out, const Rows& R) {
  const int M = R.M, H = c_.hidden, D = c_.head_dim, nq = c_.heads * D, ld = nq + 2 * c_.kv_heads * D;
  QAct qa;
  quant_act(qa, in, H, M, H, kern::Pro::RMSNormW, L.ln1.as<float>(), c_.eps, L.qkv, act(o_.dense, L.qkv));
  DBuf qkv((size_t)M * ld * 2), q((size_t)M * nq * 2), ob((size_t)M * nq * 2);
  lin(L.qkv, qa, M, qkv.get(), ld, kern::OutMode::StoreBF16);
  const kern::KvPages kv = kv_layer(L.attn_idx);
  kern::QkvD c;
  c.x = qkv.as<bf16_t>();
  c.ld = ld; c.M = M; c.heads = c_.heads; c.kv_heads = c_.kv_heads; c.D = D; c.rot = c_.rot_dim;
  if (c_.qk_norm) c.qw = L.qn.as<float>(), c.kw = L.kn.as<float>();
  c.eps = c_.eps; c.cs = R.cs.as<float>();
  c.slot = R.d_slot.as<int>(); c.pos = R.d_pos.as<int>();
  c.q_out = q.as<bf16_t>(); c.ldq = nq; c.kv = kv;
  if (!rt::seg_qkv_cache_d(c)) kern::qkv_cache_d(c, st_main());
  const float scale = 1.f / std::sqrt((float)D);
  if (R.nd) {
    kern::AttnDecD a;
    a.q = q.as<bf16_t>(); a.ldq = nq; a.kv = kv;
    a.slot = R.d_slot.as<int>(); a.len = R.d_len.as<int>();
    a.items = R.nd; a.heads = c_.heads; a.D = D; a.max_len = R.max_dec_len; a.scale = scale;
    a.out = ob.as<bf16_t>(); a.ldo = nq;
    sched::attn_dec_d_plan(a);
    DBuf scr(kern::attn_dec_d_scratch(a.items, a.heads, D, a.ns));
    a.scratch = scr.as<float>();
    if (!rt::seg_attn_decode_d(a)) kern::attn_decode_d(a, st_main());
  }
  for (auto& sg : R.pre) {
    kern::AttnPreD a;
    a.q = q.as<bf16_t>() + (int64_t)sg.r0 * nq; a.ldq = nq;
    a.kv = kv; a.slot = sg.slot; a.start = sg.start; a.n = sg.n; a.heads = c_.heads; a.D = D; a.scale = scale;
    a.out = ob.as<bf16_t>() + (int64_t)sg.r0 * nq; a.ldo = nq;
    sched::attn_pre_d_plan(a);
    kern::attn_prefill_d(a, st_main());
  }
  QAct qo;
  quant_act(qo, ob.get(), nq, M, nq, kern::Pro::BF16, nullptr, 0.f, L.o, act(o_.dense, L.o));
  lin(L.o, qo, M, out, H, kern::OutMode::AddF32);
}

void Model::ffn(const Layer& L, int l, const float* in, kern::Pro pro, const float* vec, float* out, const Rows& R,
                bool out_zero) {
  // 17 to 64 sequences: the mixer's stages go now, so that the card has work while the CPU queues the experts' part (16 and fewer: a launch less is worth more). KORAT_SEG_KICK=0: with the routing
  static const bool kick = !getenv("KORAT_SEG_KICK") || atoi(getenv("KORAT_SEG_KICK")) != 0;
  if (kick && c_.moe() && R.M > kern::kSegMaxRows && rt::seg_scope_open()) rt::seg_kick();
  const int M = R.M, H = c_.hidden;
  if (!c_.moe()) {
    if (out_zero) HIP_CHECK(hipMemsetAsync(out, 0, (size_t)M * H * 4, st_main()));
    hold(l, 1);
    QAct qa;
    quant_act(qa, in, H, M, H, pro, vec, c_.eps, L.gate_up, act(o_.dense, L.gate_up));
    // (a prefill's rows go to `down` as it reads them, act_layout)
    const kern::Layout hl = act_in_layout(L.down, act(o_.dense, L.down), WT::BF16, false, &L.gate_up, M);
    const GluRows h(L.gate_up, M, (size_t)kern::lay_bytes(hl, M, (int64_t)c_.ffn * 2));
    lin_swiglu(L.gate_up, qa, M, h.as<bf16_t>(), c_.ffn, hl);
    hold(l, 2);
    QAct qd;
    quant_act(qd, h.get(), c_.ffn, M, c_.ffn, kern::Pro::BF16, nullptr, 0.f, L.down, act(o_.dense, L.down), false, hl);
    lin(L.down, qd, M, out, H, kern::OutMode::AddF32);
    return;
  }
  // MoE: shared expert + routed experts on the normed rows
  QAct qa;
  quant_act(qa, in, H, M, H, pro, vec, c_.eps, L.sh_gate_up, act(o_.dense, L.sh_gate_up), true);
  const bf16_t* xn = qa.xbp;  // normed bf16 rows
  const int64_t ldn = qa.ldb;
  DBuf logits((size_t)M * std::max(c_.experts, L.router.N) * 4), sg((size_t)M * L.sh_gate.N * 4);
  lin_bf16(L.router, xn, ldn, M, logits.get(), L.router.N, kern::OutMode::StoreF32);
  lin_bf16(L.sh_gate, xn, ldn, M, sg.get(), L.sh_gate.N, kern::OutMode::StoreF32);
  // routed experts (adds into out); the next layer's router on the same rows predicts its experts (NVMe reads ahead)
  DBuf lnext;
  if (moe_->prefetching() && l + 1 < main_layers() && M <= 16) {
    lnext = DBuf((size_t)M * std::max(c_.experts, layers_[l + 1].router.N) * 4);
    lin_bf16(layers_[l + 1].router, xn, ldn, M, lnext.get(), layers_[l + 1].router.N, kern::OutMode::StoreF32);
  }
  prof("moe_router");
  // the shared expert (its own buffers) while the host sorts the routed experts; its gated sum goes on after theirs
  const kern::Layout hl = act_in_layout(L.sh_down, act(o_.dense, L.sh_down), WT::BF16, false, &L.sh_gate_up, M);
  const GluRows h(L.sh_gate_up, M, (size_t)kern::lay_bytes(hl, M, (int64_t)c_.shared_ffn * 2));
  DBuf so((size_t)M * H * 4);
  QAct qd;
  auto shared = [&] {
    lin_swiglu(L.sh_gate_up, qa, M, h.as<bf16_t>(), c_.shared_ffn, hl);
    quant_act(qd, h.get(), c_.shared_ffn, M, c_.shared_ffn, kern::Pro::BF16, nullptr, 0.f, L.sh_down, act(o_.dense, L.sh_down), false, hl);
    lin(L.sh_down, qd, M, so.get(), H, kern::OutMode::StoreF32);
  };
  const Moe::Shared gated{so.as<float>(), sg.as<float>(), L.sh_gate.N};  // (its gated sum goes on with theirs)
  moe_->forward(l, xn, ldn, logits.as<float>(), M, out, H, lnext ? lnext.as<float>() : nullptr, out_zero, shared, &gated);
  prof("moe_experts");
}

void Model::hc_in(const Hc& hc, float* x, int M, float* mixed, float* inj, const float* o) {
  const int S = c_.hc, H = c_.hidden, R = c_.hc_rank;
  const bool blocks = hc.di.low || hc.up.low;  // (weights in a GGUF file's blocks: the chain's own steps around their products)
  const bool a16 = !blocks && kern::dt_bits(act(o_.dense, hc.di)) == 16 && kern::dt_bits(act(o_.dense, hc.up)) == 16;
  // The fused kernels' shapes (R = one wave step of the up weights): them, as stages of an open segment where it takes
  // them. Other shapes (8-bit up weights of R 256: half a step) run the chain below; where both its linears are k_gemv
  // launches (rows in the GEMV range, weights in rows), an open segment takes the chain as stages with the same bits
  // (rt::seg_hc chain: the stream norms summed as k_hc_norm sums them); with rotated weights, more rows or linears on
  // other kernels the chain's own three steps are stages one by one (rt::seg_hc_norm / _act / _mix) and its linears
  // queue between them. KORAT_HC_CHAIN_SEG=0: k_hc_norm / k_hc_act / k_hc_mix as launches (A/B; the same bits)
  static const bool chain_seg = !getenv("KORAT_HC_CHAIN_SEG") || atoi(getenv("KORAT_HC_CHAIN_SEG")) != 0;
  const bool plain = !hc.di.lora_active() && !hc.up.lora_active();  // (adapters: the chain's own steps, whose linears take them)
  // The module for NVIDIA cards: hc_in, the product and hc_up for any number of rows, a step's as well. All products there have the bits of one another, so nothing depends on what goes in one launch
  const bool nv = device::nvidia();
  const bool fused = !nv && plain && a16 && !hc.di.group && !hc.up.group &&
                     kern::hc_fused_supported(hc.di.wt, hc.up.wt, M, S, H, R);
  auto by_gemv = [&](const Linear& L) {
    return (L.wl == kern::Layout::Rows || L.wl == kern::Layout::Frag) && L.wld() == L.K && !use_skinny(WT::BF16, L.wt, M, L.N, L.K, false) && M <= 8 &&
           kern::gemv_supported(WT::BF16, L.wt, M, L.K);
  };
  const bool chain = plain && !fused && chain_seg && a16 && !hc.di.group && !hc.up.group && rt::seg_enabled() && by_gemv(hc.di) &&
                     by_gemv(hc.up);
  // a pass that is no segment: the injection, the norms and the rotation in one launch, the up projection and the mix in another
  const bool pass = plain && !fused && !chain && a16 && !rt::seg_scope_open();
  // (weights in 12 bits: x in rows as well, and lin() unpacks them; they are small)
  auto rows = [&](const Linear& L) { return L.packed() || sched::act_layout(L.use, L.wl, L.wt, WT::BF16, L.K * 2ll, M) == kern::Layout::Rows; };
  auto lay = [&](WT x) { return nv ? sched::weight_layout(sched::WeightUse::Llm, hc.up.wt, (int64_t)hc.up.K * kern::dt_bits(hc.up.wt) / 8, x) : kern::Layout::Rows; };
  const bool in1 = pass && kern::hc_in_ok(M, S, H, hc.di.group) && rows(hc.di);
  // ... the injection and the norms alone, where the rotated rows become codes, a GGUF file's or an adapter's too: hc_in's rows as they are, the bits of hc_norm (Qwen4-35B-A3B, 2048 rows with int8
  // activations: 410 us for the two, 265 for the one)
  const bool in0 = !in1 && !fused && !chain && !rt::seg_scope_open() && (nv || M > kern::kSegMaxRows) && kern::hc_in_ok(M, S, H, 0);
  // (hc_up has the sums of the GEMM: only where lin() takes that one for the up projection, not a kernel for few rows)
  const bool up1 = pass && (nv ? kern::hc_up_has(WT::BF16, hc.up.wt, M, S, H, R) : kern::hc_up_ok(hc.up.wt, M, S, H, R)) && !hc.up.has_lora() && !hc.up.bias && !hc.up.xpad &&
                   (nv || (!use_skinny(WT::BF16, hc.up.wt, M, hc.up.N, hc.up.K, false) && !(M <= 8 && kern::gemv_supported(WT::BF16, hc.up.wt, M, hc.up.K)))) &&
                   (hc.up.wl == lay(WT::BF16) || hc.up.packed()) && hc.up.wld() == R && rows(hc.up);
  // ... the same for int8 rows, there e4m3 ones too (kern::HcUpA::sa): both scales onto a whole-number sum, not in the GEMM's order (sched::Free::Moe)
  const bool upq = !up1 && plain && !blocks && !fused && !chain && !rt::seg_scope_open() && (nv || (M > kern::kSegMaxRows && sched::hc_free(M))) && ((act(o_.dense, hc.up) == WT::I8 && (hc.up.wt == WT::I8 || (nv && hc.up.wt == WT::I4))) || (nv && act(o_.dense, hc.up) == WT::FP8 && hc.up.wt == WT::FP8)) &&
                   (nv ? kern::hc_up_has(act(o_.dense, hc.up), hc.up.wt, M, S, H, R) : kern::hc_up_ok(WT::I8, M, S, H, R)) && !hc.up.has_lora() && !hc.up.bias && !hc.up.xpad && hc.up.wl == lay(act(o_.dense, hc.up)) && hc.up.wld() == R;
  // ... and the injection, the norms, the rotation and the down projection in one, whose sums round otherwise (sched::Free::Moe)
  const bool one = in1 && up1 && sched::hc_free(M) && kern::hc_dn_ok(hc.di.wt, M, S, H, R, hc.di.group) && !hc.di.bias && !hc.di.xpad && !hc.di.has_lora() && hc.di.wld() == hc.di.K && hc.di.N >= R + (hc.inj ? 16 : 0) &&
                   (hc.di.wl == kern::Layout::Frag || hc.di.packed()) && (hc.up.group == 0 || hc.up.group == 256);
  if (one) {
    DBuf rs((size_t)M * S * 4), part((size_t)kern::hc_part_bytes(M)), a((size_t)M * R * 2);
    const Linear pd = hc.di.packed() ? unpacked(hc.di, 0, hc.di.N, kern::Layout::Frag) : Linear(), pu = hc.up.packed() ? unpacked(hc.up, 0, hc.up.N, kern::Layout::Rows) : Linear();
    kern::HcDnA d;
    d.x = x; d.M = M; d.S = S; d.H = H; d.o = o; d.inj = inj; d.w = hc.norm.as<float>(); d.eps = c_.eps; d.grp = hc.di.group; d.rs = rs.as<float>();
    d.d = hc.di.packed() ? pd.wp() : hc.di.wp(); d.wt = hc.di.wt; d.sw = hc.di.quantized() ? hc.di.ws.as<float>() : nullptr; d.R = R; d.gates = hc.inj; d.part = part.as<float>();
    kern::hc_dn(d, st_main());
    kern::hc_ac(part.as<float>(), M, hc.up.group, a.as<bf16_t>(), hc.inj ? inj : nullptr, st_main());
    kern::HcUpA h;
    h.a = a.as<bf16_t>(); h.w = hc.up.packed() ? pu.wp() : hc.up.wp(); h.wt = hc.up.wt; h.sw = hc.up.quantized() ? hc.up.ws.as<float>() : nullptr;
    h.x = x; h.rs = rs.as<float>(); h.wn = hc.norm.as<float>(); h.M = M; h.S = S; h.H = H; h.R = R; h.mixed = mixed;
    h.held = (int64_t)device::mall() * sched::hc_free_held() / 64;
    kern::hc_up(h, st_main());
    return;
  }
  if (o && !in1 && !in0 && !rt::seg_inject(x, o, inj, M, S, H)) kern::hc_inject(x, o, inj, M, S, H, st_main());
  if (fused || chain) {
    DBuf d((size_t)M * hc.di.N * 4), rs((size_t)M * S * 4);
    kern::HcFusedA f;
    f.x = x; f.M = M; f.S = S; f.H = H; f.wn = hc.norm.as<float>(); f.eps = c_.eps;
    f.wd = hc.di.wp(); f.wtd = hc.di.wt; f.swd = hc.di.ws.as<float>(); f.Nd = hc.di.N;
    f.wu = hc.up.wp(); f.wtu = hc.up.wt; f.swu = hc.up.ws.as<float>(); f.R = R;
    f.d = d.as<float>(); f.rs = rs.as<float>(); f.mixed = mixed; f.inj = hc.inj ? inj : nullptr; f.wld = hc.di.wl; f.wlu = hc.up.wl;
    DBuf scr(kern::seg_hc_ok(f) ? kern::seg_hc_scratch(f) : 0);
    std::optional<rt::SegScope> own;  // (a few rows of a pass that is no step: a launch of these stages)
    if (scr.size() && !rt::seg_scope_open()) own.emplace(true, false);
    if (scr.size() && rt::seg_hc(f, scr.get(), chain)) return;
    own.reset();
    if (fused && hc.di.wl == kern::Layout::Rows && hc.up.wl == kern::Layout::Rows) {
      kern::hc_down(f, st_main());
      kern::hc_up_mix(f, st_main());
      return;
    }
  }
  DBuf nb(in1 ? 0 : (size_t)M * S * H * 2), rs((size_t)M * S * 4), d((size_t)M * hc.di.N * 4), a((size_t)M * R * 2), u;
  static const bool ph = getenv("KORAT_PROFILE_HC") != nullptr;
  hipEvent_t ev[6];
  if (ph) for (auto& e : ev) HIP_CHECK(hipEventCreate(&e));
  if (ph) HIP_CHECK(hipEventRecord(ev[0], st_main()));
  // (its own steps as stages of an open segment where it takes them: the same bits, and no launch between the linears)
  QAct q1;
  if (in1) {
    q1.M = M; q1.K = S * H; q1.xt = WT::BF16; q1.ld = act_ld(hc.di, WT::BF16);
    q1.xr = DBuf((size_t)M * q1.ld * 2);
    q1.x = q1.xr.get();
    kern::HcInA h;
    h.x = x; h.M = M; h.S = S; h.H = H; h.o = o; h.inj = inj; h.w = hc.norm.as<float>(); h.eps = c_.eps; h.grp = hc.di.group;
    h.q = q1.xr.as<bf16_t>(); h.ldq = q1.ld; h.rs = rs.as<float>();
    kern::hc_in(h, st_main());
  } else if (in0) {
    kern::HcInA h;
    h.x = x; h.M = M; h.S = S; h.H = H; h.o = o; h.inj = inj; h.w = hc.norm.as<float>(); h.eps = c_.eps; h.grp = 0;
    h.q = nb.as<bf16_t>(); h.ldq = S * H; h.rs = rs.as<float>();
    kern::hc_in(h, st_main());
  } else if (!(chain_seg && rt::seg_hc_norm(x, M, S, H, hc.norm.as<float>(), c_.eps, nb.as<bf16_t>(), rs.as<float>()))) {
    kern::hc_norm(x, M, S, H, hc.norm.as<float>(), c_.eps, nb.as<bf16_t>(), rs.as<float>(), st_main());
  }
  if (ph) HIP_CHECK(hipEventRecord(ev[1], st_main()));
  if (!in1) quant_act(q1, nb.get(), S * H, M, S * H, kern::Pro::BF16, nullptr, 0.f, hc.di, act(o_.dense, hc.di));
  if (nv && up1 && hc.di.N % 8 == 0 && kern::hc_up_has(WT::BF16, hc.up.wt, M, S, H, R, true, hc.up.group)) {  // (few rows: hc_act goes with the up projection as well)
    lin(hc.di, q1, M, d.get(), hc.di.N, kern::OutMode::StoreBF16);
    const Linear pu = hc.up.packed() ? unpacked(hc.up, 0, hc.up.N, kern::Layout::Rows) : Linear();
    kern::HcUpA h;
    h.d = d.as<bf16_t>(); h.ldd = hc.di.N; h.grp = hc.up.group; h.inj = hc.inj ? inj : nullptr; h.w = hc.up.packed() ? pu.wp() : hc.up.wp(); h.wt = hc.up.wt; h.sw = hc.up.quantized() ? hc.up.ws.as<float>() : nullptr;
    h.x = x; h.rs = rs.as<float>(); h.wn = hc.norm.as<float>(); h.M = M; h.S = S; h.H = H; h.R = R; h.mixed = mixed;
    kern::hc_up(h, st_main());
    return;
  }
  lin(hc.di, q1, M, d.get(), hc.di.N, kern::OutMode::StoreF32);
  if (ph) HIP_CHECK(hipEventRecord(ev[2], st_main()));
  if (!(chain_seg && rt::seg_hc_act(d.as<float>(), hc.di.N, M, R, S, a.as<bf16_t>(), hc.inj ? inj : nullptr)))
    kern::hc_act(d.as<float>(), hc.di.N, M, R, S, a.as<bf16_t>(), hc.inj ? inj : nullptr, st_main());
  if (ph) HIP_CHECK(hipEventRecord(ev[3], st_main()));
  QAct q2;
  quant_act(q2, a.get(), R, M, R, kern::Pro::BF16, nullptr, 0.f, hc.up, act(o_.dense, hc.up));
  const bool codes = upq && q2.xt == act(o_.dense, hc.up) && q2.xl == kern::Layout::Rows && q2.ld == R && q2.sx;
  if (!up1 && !codes) u = DBuf((size_t)M * S * H * 4);
  if (up1 || codes) {
    const Linear plain = hc.up.packed() ? unpacked(hc.up, 0, hc.up.N, kern::Layout::Rows) : Linear();  // (weights in 12 bits, as in lin)
    kern::HcUpA h;
    h.a = q2.x; h.w = hc.up.packed() ? plain.wp() : hc.up.wp(); h.wt = hc.up.wt; h.sw = hc.up.quantized() ? hc.up.ws.as<float>() : nullptr;
    h.x = x; h.rs = rs.as<float>(); h.wn = hc.norm.as<float>(); h.M = M; h.S = S; h.H = H; h.R = R; h.mixed = mixed;
    if (codes) h.sa = q2.sx;
    if (in1) h.held = (int64_t)device::mall() * 3 / 8;  // (hc_in wrote x; since then the down projection has read its rows. 9070 XT: 24 MB of 64)
    kern::hc_up(h, st_main());
  } else {
    lin(hc.up, q2, M, u.get(), S * H, kern::OutMode::StoreF32);
  }
  if (ph) HIP_CHECK(hipEventRecord(ev[4], st_main()));
  if (!up1 && !codes && !(chain_seg && rt::seg_hc_mix(x, u.as<float>(), rs.as<float>(), hc.norm.as<float>(), M, S, H, mixed)))
    kern::hc_mix(x, u.as<float>(), rs.as<float>(), hc.norm.as<float>(), M, S, H, mixed, st_main());
  if (ph) {
    HIP_CHECK(hipEventRecord(ev[5], st_main()));
    HIP_CHECK(hipEventSynchronize(ev[5]));
    float t[5];
    for (int i = 0; i < 5; i++) HIP_CHECK(hipEventElapsedTime(&t[i], ev[i], ev[i + 1]));
    fprintf(stderr, "hc M=%d: norm %.3f down %.3f act %.3f up %.3f mix %.3f ms\n", M, t[0], t[1], t[2], t[3], t[4]);
    for (auto& e : ev) HIP_CHECK(hipEventDestroy(e));
  }
}

void Model::ple(Layer& L, float* x, const Rows& R) {
  Ple& P = *L.ple;
  const int M = R.M, S = c_.hc, H = c_.hidden, nh = P.table->heads(), dim = P.table->dim();
  DBuf de((size_t)M * nh * dim * 2);
  P.table->finish(*P.fetch, de.as<uint16_t>(), st_main());
  P.fetch.reset();
  const int E = nh * dim;
  DBuf key((size_t)M * S * H * 4), val((size_t)M * H * 4), gv((size_t)M * S * H * 4), gvn((size_t)M * S * H * 4);
  QAct qk, qv;
  quant_act(qk, de.get(), E, M, E, kern::Pro::BF16, nullptr, 0.f, P.key, act(o_.dense, P.key));
  lin(P.key, qk, M, key.get(), S * H, kern::OutMode::StoreF32);
  quant_act(qv, de.get(), E, M, E, kern::Pro::BF16, nullptr, 0.f, P.value, act(o_.dense, P.value));
  lin(P.value, qv, M, val.get(), H, kern::OutMode::StoreF32);
  kern::PleA a;
  a.x = x; a.M = M; a.S = S; a.H = H;
  a.key = key.as<float>(); a.value = val.as<float>();
  a.wk = P.nk.as<float>(); a.wq = P.nq.as<float>(); a.wc = P.nc.as<float>(); a.conv_w = P.conv_w.as<float>();
  a.state = P.state.as<float>(); a.state_stride = (int64_t)3 * c_.ngram * S * H;
  a.slot = R.d_slot.as<int>(); a.r0 = R.d_r0.as<int>();
  a.eps = c_.eps; a.dil = c_.ngram;
  a.gv = gv.as<float>(); a.gvn = gvn.as<float>();
  for (auto& sg : R.runs) ple_settle(P, sg.slot);
  if (!R.log && R.n1 == M && R.p_n == M && kern::ple_one(a, st_main())) return;  // (a decode step)
  kern::ple_gate(a, st_main());
  kern::ple_conv(a, st_main());
  if (R.p_n) kern::ple_state(a, R.p_ss.as<int>(), R.p_sr.as<int>(), R.p_sn.as<int>(), R.p_n, st_main());
  if (R.log && M == R.nd) R.log->gvn.push_back(std::move(gvn));
  else if (R.log) {
    DBuf few((size_t)R.nd * S * H * 4);
    HIP_CHECK(hipMemcpyAsync(few.get(), gvn.get(), few.size(), hipMemcpyDeviceToDevice, st_main()));
    R.log->gvn.push_back(std::move(few));
  }
}

const Model::Soft* Model::soft_of(int id, int* row) const {
  auto it = soft_.upper_bound(-1 - id);
  if (id >= 0 || it == soft_.begin()) return nullptr;
  --it;
  *row = -1 - id - it->first;
  return *row < it->second.n ? &it->second : nullptr;
}
int Model::plain_id(int id) const {
  if (id >= 0) return id;
  int r = 0;
  const Soft* s = soft_of(id, &r);
  if (!s || s->stands < 0) FAIL("input row %d stands for no token", -1 - id);
  return s->stands;
}
int Model::soft_reserve(int n, bool both_ways, int stands) {
  if (n < 1) FAIL("input rows: %d", n);
  const int r0 = soft_next_;
  soft_next_ += n;
  soft_[r0].n = n;
  soft_[r0].two = both_ways;
  soft_[r0].stands = stands;
  return -1 - r0;
}
bool Model::soft_there(int id) const {
  int r = 0;
  const Soft* s = soft_of(id, &r);
  return s && !s->rows.empty();
}
// (a pass with rows of a picture is no step: nothing is queued as stages behind this, or it goes out first)
void Model::deep_rows(const Rows& R, int l, float* x) {
  const int H = c_.hidden;
  DBuf d((size_t)R.n_deep * H * 4);
  kern::bf16_to_f32(R.d_deep[l].as<bf16_t>(), d.as<float>(), (int64_t)R.n_deep * H, st_main());
  kern::scatter_add_rows(d.as<float>(), H, R.d_drow.as<int>(), R.n_deep, x, H, H, st_main());
  prof("deep");
}

void Model::soft_put(int id, std::vector<uint16_t> rows, std::vector<std::vector<uint16_t>> deep) {
  auto it = soft_.find(-1 - id);
  if (it == soft_.end() || rows.size() != (size_t)it->second.n * c_.hidden) FAIL("input rows: %zu values for a width of %d", rows.size(), c_.hidden);
  if ((int)deep.size() != c_.deep) FAIL("input rows of %zu depths for a model with %d", deep.size(), c_.deep);
  for (auto& d : deep)
    if (d.size() != rows.size()) FAIL("input rows of a depth: %zu values, not %zu", d.size(), rows.size());
  it->second.rows = std::move(rows);
  it->second.deep = std::move(deep);
}
void Model::soft_free(int id) {
  if (auto it = soft_.find(-1 - id); it != soft_.end()) it->second.rows = {}, it->second.deep = {};
}
size_t Model::soft_bytes() const {
  size_t n = 0;
  for (auto& [r0, s] : soft_) n += s.rows.size() * 2 * (1 + s.deep.size());
  return n;
}
int Model::soft_add(const std::vector<uint16_t>& rows, bool both_ways) {
  if (rows.empty() || rows.size() % c_.hidden) FAIL("input rows: %zu values for a width of %d", rows.size(), c_.hidden);
  for (auto& [r0, s] : soft_)
    if (s.rows == rows && s.two == both_ways) return -1 - r0;
  const int id = soft_reserve((int)(rows.size() / c_.hidden), both_ways);
  soft_put(id, rows, std::vector<std::vector<uint16_t>>(c_.deep, std::vector<uint16_t>(c_.deep ? rows.size() : 0, 0)));
  return id;
}
void Model::soft_drop(int id) { soft_.erase(-1 - id); }

void Model::table_row(int t, float* v) const {
  const int H = c_.hidden;
  const size_t at = (size_t)t * H;
  if (emb_form_) {
    std::vector<uint16_t> e(H);
    emb_form_->row(t, e.data());
    for (int k = 0; k < H; k++) v[k] = bf2f(e[k]);
  } else if (emb_gg_ >= 0) {
    gguf::dequant_row(emb_gg_, emb_ + (size_t)t * gguf::row_bytes(emb_gg_, H), v, H);
    if (emb_gain_ != 1.f) for (int k = 0; k < H; k++) v[k] *= emb_gain_;
  } else if (emb_i8_) {
    for (int k = 0; k < H; k++) v[k] = ((const int8_t*)emb_)[at + k] * emb_scale_[t];
    if (emb_group_) hadamard_inplace(v, H, emb_group_);
  } else if (emb_dt_ == DT::F32) memcpy(v, (const float*)emb_ + at, (size_t)H * 4);
  else if (emb_dt_ == DT::F16) for (int k = 0; k < H; k++) v[k] = (float)((const _Float16*)emb_)[at + k];
  else if (emb_dt_ == DT::F8E4M3) for (int k = 0; k < H; k++) v[k] = fp8_values()[emb_[at + k]] * emb_scale_[t];
  else for (int k = 0; k < H; k++) v[k] = bf2f(((const uint16_t*)emb_)[at + k]);
}
void Model::token_row(int t, bf16_t* e) const {
  const int H = c_.hidden;
  if (t < 0 || t >= c_.vocab) FAIL("token %d out of range", t);
  if (emb_form_) return emb_form_->row(t, e);
  if (emb_gg_ < 0 && !emb_i8_ && emb_dt_ == DT::BF16) return (void)memcpy(e, emb_ + (size_t)t * H * 2, (size_t)H * 2);
  std::vector<float> v(H);
  table_row(t, v.data());
  for (int k = 0; k < H; k++) e[k] = f2bf(v[k]);
}

// ---------------- a drafter's part ----------------
void Model::tap_rows(int visit, const float* x, int M) {
  const auto it = std::find(taps->at.begin(), taps->at.end(), visit);
  if (it == taps->at.end()) return;
  const Linear& w = taps->w[(size_t)(it - taps->at.begin())];
  QAct qa;
  quant_act(qa, x, c_.hidden, M, c_.hidden, kern::Pro::F32, nullptr, c_.eps, w, WT::BF16);
  lin(w, qa, M, taps->out.get(), taps->n, it == taps->at.begin() ? kern::OutMode::StoreF32 : kern::OutMode::AddF32);
}

void Model::try_rows(int s) {
  if (s < 0 || s >= (int)slots_.size() || !slots_[s].used) FAIL("bad slot %d", s);
  if (c_.qwen4() || c_.gemma() || c_.muse() || c_.wide.on || win_.window || c_.qsa()) FAIL("a pass of this model cannot be taken back in part");
  if (!trial_) trial_ = std::make_unique<Trial>();
  Trial& t = *trial_;
  settle_owed({s});
  const size_t n = (size_t)c_.n_linear(), S = slots_.size(), cb = c_.conv_bytes(), rb = c_.rec_bytes();
  t.slot = s;
  t.start = slots_[s].len;
  t.n = 0;
  if (!n) return;
  if (t.rec.size() < n * rb) t.conv = DBuf(n * cb, false), t.rec = DBuf(n * rb, false);
  t.mz.resize(n);
  t.ab.resize(n);
  HIP_CHECK(hipMemcpy2DAsync(t.conv.get(), cb, conv_.as<uint8_t>() + s * cb, S * cb, cb, n, hipMemcpyDeviceToDevice, st_main()));
  HIP_CHECK(hipMemcpy2DAsync(t.rec.get(), rb, rec_.as<uint8_t>() + s * rb, S * rb, rb, n, hipMemcpyDeviceToDevice, st_main()));
}

std::vector<float> Model::state_of(int s) const {
  const size_t L = (size_t)c_.n_linear(), S = slots_.size(), cb = c_.conv_bytes() / 4, rb = c_.rec_bytes() / 4;
  std::vector<float> v;
  for (size_t l = 0; l < L; l++)
    for (const auto& [b, n] : {std::pair{&conv_, cb}, std::pair{&rec_, rb}}) {
      const std::vector<float> x = download<float>(b->as<float>() + (l * S + s) * n, n);
      v.insert(v.end(), x.begin(), x.end());
    }
  return v;
}

void Model::keep_rows(int n, bool again) {
  if (!trial_ || trial_->slot < 0 || n < 1 || n > trial_->n) FAIL("%d rows of a trial of %d", n, trial_ ? trial_->n : 0);
  Trial& t = *trial_;
  const int s = t.slot;
  t.slot = -1;
  if (n == t.n && !again) return;
  slots_[s].len = t.start + n;
  const size_t L = (size_t)c_.n_linear(), S = slots_.size(), cb = c_.conv_bytes(), rb = c_.rec_bytes();
  if (!L) return;
  HIP_CHECK(hipMemcpy2DAsync(conv_.as<uint8_t>() + s * cb, S * cb, t.conv.get(), cb, cb, L, hipMemcpyDeviceToDevice, st_main()));
  HIP_CHECK(hipMemcpy2DAsync(rec_.as<uint8_t>() + s * rb, S * rb, t.rec.get(), rb, rb, L, hipMemcpyDeviceToDevice, st_main()));
  DBuf none((size_t)kern::delta_rows(n) * c_.value_dim() * 2);  // (its outputs: known)
  for (int v = 0; v < (loop_ ? (int)visits_.size() : c_.layers); v++) {
    Layer& y = layers_[loop_ ? visits_[v].l : v];
    if (!y.linear) continue;
    if (loop_) y.lin_idx = visits_[v].lin;
    hold(loop_ ? visits_[v].l : v, 0);
    delta_rows(y, t.mz[y.lin_idx].as<bf16_t>(), t.ab[y.lin_idx].as<bf16_t>(), n, s, none.as<bf16_t>(), kern::Layout::Rows, 0);
    let_go(loop_ ? visits_[v].l : v);
  }
}

std::vector<float> Model::forward(const std::vector<Item>& items) { return forward_impl(items, 0, nullptr); }

std::vector<Model::Cand> Model::forward_topk(const std::vector<Item>& items, int K) {
  std::vector<Cand> c;
  forward_impl(items, K, &c);
  return c;
}

// the rows [r0, r0 + n) of a head, whole tiles, that hold the tokens [lo, lo + count)
static void head_span(const Linear& head, int lo, int count, int& r0, int& n) {
  r0 = lo / kern::kFragRows * kern::kFragRows;
  n = (int)align_up((size_t)(lo + count - r0), kern::kFragRows);
  if (head.wl == kern::Layout::Rows || head.packed()) n = std::min(n, head.N - r0);  // (a run up to the end of a vocabulary that is no whole number of tiles)
  if (lo < 0 || count < 1 || r0 + n > head.N) FAIL("tokens %d to %d of a head of %d", lo, lo + count, head.N);
}
Linear head_rows(const Linear& head, int lo, int count, int& r0, int& n) {
  head_span(head, lo, count, r0, n);
  Linear L;
  if (head.packed()) {
    L = unpacked(head, r0, n);
    pack_linear(L);
    return L;
  }
  const int64_t row = head.wld() * kern::dt_bits(head.wt) / 8;
  if (head.bias || head.wt == WT::GG || head.wt == WT::NF4) FAIL("a run of this head's rows");
  L.N = n; L.K = head.K; L.wt = head.wt; L.group = head.group; L.ldw = head.ldw; L.wl = head.wl; L.xpad = head.xpad; L.use = head.use;
  if (head.low) {  // a GGUF file's blocks: tiles of 16 rows one behind the other
    const LowBit& w = *head.low;
    if (w.parts.size() != 1 || w.nk || w.had) FAIL("a run of this head's rows");
    auto low = std::make_shared<LowBit>();
    low->from = w.from, low->gguf = w.gguf;
    low->parts = {{w.parts[0].f, 0, n, 0}};
    L.low = std::move(low);
    L.wext = (const uint8_t*)head.wp() + w.parts[0].off + (size_t)kern::bq::bytes(w.parts[0].f, r0, L.K);
  } else {
    L.wext = (const uint8_t*)head.wp() + r0 * (head.wl == kern::Layout::Rows ? row : head.row_bytes());
  }
  if (head.ws) {
    L.ws = DBuf((size_t)n * 4, false);
    HIP_CHECK(hipMemcpyAsync(L.ws.get(), head.ws.as<float>() + r0, (size_t)n * 4, hipMemcpyDeviceToDevice, st_main()));
  }
  return L;
}

Linear head_of(const SafeTensors& st, const std::string& name, const StagePrec& prec) {
  RowPlace at = linear_nk(st, name).first % 32 ? RowPlace() : llm_place();
  at.rows = device::nvidia();
  struct Rows {  // (a head of any number of rows is filled up behind this: it comes in rows, as korat-llm has all that is no layer's)
    const bool was = sched::enc_asm();
    Rows() { sched::set_enc_asm(false); }
    ~Rows() { sched::set_enc_asm(was); }
  } rows;
  Linear L = load_linear_placed(st, {name}, conv_of(prec), false, at);
  if (L.low) return L;
  pad_rows(L, 32);
  L.use = llm_place().use;
  if (!L.bias && pack12_ok(L) && packs(L.N, L.K, false, true)) (void)pack_linear(L);
  return L;
}

const Linear& Model::run_head(const Run& r, int& r0, int& n) {
  if (r.lo < 0 || r.n < 1 || r.lo + r.n > c_.vocab) FAIL("tokens %d to %d of a vocabulary of %d", r.lo, r.lo + r.n, c_.vocab);
  head_span(lm_head_, r.lo, r.n, r0, n);
  if (run_r0_ == r0 && run_n_ == n) return run_head_;
  run_head_ = head_rows(lm_head_, r.lo, r.n, r0, n);
  run_r0_ = r0;
  run_n_ = n;
  return run_head_;
}

std::vector<Model::RunCand> Model::forward_run(const std::vector<Item>& items, const Run& r, int K) {
  std::vector<Cand> c;
  forward_impl(items, K, &c, &r);
  std::vector<RunCand> out(c.size());
  const int nb = r.plain ? 0 : kern::guide_blocks(run_n_);
  if (r.plain) run_a_ = r.lo ? r.lo - run_r0_ : 0;
  for (size_t i = 0; i < c.size(); i++) {
    (Cand&)out[i] = std::move(c[i]);
    const double top = out[i].val.empty() ? 0 : *std::max_element(out[i].val.begin(), out[i].val.end());
    for (int b = 0; b < nb && !run_stat_.empty(); b++) {
      const float mx = run_stat_[(i * nb + b) * 2], s = run_stat_[(i * nb + b) * 2 + 1];
      if (s > 0.f) out[i].mass += s * std::exp((mx - top) / r.temperature);
    }
    for (int& t : out[i].idx) t -= run_a_;
  }
  return out;
}

// the K best of n rows: the decode kernel's top-k stages, 16 rows at a time, of the segment that is open (for a pass of M rows) or in launches of their own; what they do not take, the HIP kernel's
void best_rows(const float* x, int64_t ldx, int n, int V, int K, float* val, int* idx, int M) {
  const bool open = rt::seg_scope_open();
  int r0 = 0;
  for (int k; r0 < n; r0 += k) {
    k = std::min(kern::kSegMaxRows, n - r0);
    std::optional<rt::SegScope> seg;
    if (!open) seg.emplace(true, false);
    if (!rt::seg_topk(x + r0 * ldx, ldx, k, V, K, val + (size_t)r0 * K, idx + (size_t)r0 * K, open ? M : k)) break;
  }
  if (r0 >= n) return;
  const size_t tsb = kern::topk_scratch_bytes(n - r0, V);
  DBuf ts(tsb ? tsb : 4);
  kern::topk_rows(x + r0 * ldx, ldx, n - r0, V, K, val + (size_t)r0 * K, idx + (size_t)r0 * K, tsb ? ts.get() : nullptr, st_main());
}

Model::Kept& Model::kept_of(int& row) {
  if (part_of_.empty()) return kept_;
  const auto [p, r] = part_of_.at(row);
  row = r;
  return part_kept_.at(p);
}

Model::Cand Model::masked_topk(int row, const std::vector<uint32_t>& mask, int K) {
  const int V = c_.vocab;
  Kept& kept_ = kept_of(row);
  row -= kept_.r0;
  if (row < 0 || row >= kept_.rows) FAIL("internal: row %d of %d kept", row, kept_.rows);
  float* const x = kept_.lg.as<float>() + (int64_t)row * kept_.ld;
  std::vector<uint32_t> all = mask;  // (the head has more rows than the tokenizer has tokens: those never come)
  all.resize((size_t)(V + 31) / 32, 0);
  const DBuf m = upload(all);
  kern::logit_mask(x, V, m.as<uint32_t>(), st_main());
  DBuf v((size_t)K * 4), i((size_t)K * 4);
  best_rows(x, kept_.ld, 1, V, K, v.as<float>(), i.as<int>(), 1);
  Cand c;
  c.val = download<float>(v.get(), K);
  c.idx = download<int>(i.get(), K);
  return c;
}
float Model::raw_value(int row, int token) {
  Kept& kept_ = kept_of(row);
  row -= kept_.r0;
  if (row < 0 || row >= kept_.rows || token < 0 || token >= c_.vocab) FAIL("internal: row %d of %d kept", row, kept_.rows);
  return download<float>((kept_.raw ? kept_.raw : kept_.lg).as<float>() + (int64_t)row * kept_.ld + token, 1)[0];
}

std::vector<float> Model::run_row(int i) {
  const std::vector<float> v = download<float>(run_rows_.as<float>() + (size_t)i * run_ld_, run_ld_);
  return {v.begin() + run_a_, v.end()};
}

std::vector<float> Model::forward_impl(const std::vector<Item>& items, int K, std::vector<Cand>* cands, const Run* run, MtpPass* mp) {
  const int H = c_.hidden;
  if (!mp) kept_ = {}, run_begin(items);
  if (!apart_) part_kept_.clear(), part_of_.clear();
  if (prof_on_) prof_t_.reset();  // "host" counts this pass only, not the caller's time since the last pass
  if (c_.chonk.on && !apart_) {
    if (const auto parts = chonk_parts(items); parts.size() > 1) return chonk_apart(parts, items, K, cands);
  }
  if (c_.chonk.on) {
    chonk_runs();
    sums_ = chonk_parts(items).empty() ? Sums::Any : items[0].run || items[0].again || (items[0].tokens.size() == 1 && !items[0].prompt) ? Sums::Step : Sums::Prompt;
  }
  // decode items first (their rows form [0, nd)), then prefill chunks
  std::vector<int> order;
  for (int i = 0; i < (int)items.size(); i++)
    if (items[i].tokens.size() == 1 && (!items[i].run || c_.chonk.on)) order.push_back(i);
  const int n1 = (int)order.size();
  for (int i = 0; i < (int)items.size(); i++)
    if (items[i].run && !c_.chonk.on) order.push_back(i);
  const int ndec = (int)order.size();
  for (int i = 0; i < (int)items.size(); i++)
    if (items[i].tokens.size() > 1 && (!items[i].run || c_.chonk.on)) order.push_back(i);  // (a NemoChonk's runs of several tokens are chunks to a pass, whose states chonk_rows keeps places for)
  Rows R;
  R.n1 = n1;
  std::vector<int> item_r0(items.size());
  std::vector<int> lens, his;
  for (int k = 0; k < (int)order.size(); k++) {
    const Item& it = items[order[k]];
    if (it.slot < 0 || it.slot >= (int)slots_.size() || !slots_[it.slot].used) FAIL("bad slot %d", it.slot);
    if (it.tokens.empty()) FAIL("empty item");
    const int start = mp ? mp->at[order[k]] : slots_[it.slot].len, n = (int)it.tokens.size();
    if ((int64_t)start + n > cap_) FAIL("sequence too long (%d + %d > %" PRId64 ")", start, n, cap_);
    if (mp) ensure_pages(it.slot, start + n);
    else if (npages_) take_pages(it.slot, n);
    if (win_.window) win_take(it.slot, n);
    item_r0[order[k]] = R.M;
    if (k >= ndec) R.pre.push_back({it.slot, R.M, n, start});
    else if (k >= n1) R.runs.push_back({it.slot, R.M, n, start});
    for (int i = 0; i < n; i++) {
      R.tok.push_back(it.tokens[i]);
      R.pos.push_back(start + i);
      R.slot.push_back(it.slot);
      his.push_back(start + i + 1);
    }
    if (c_.mrope.on()) {
      if (!it.pos.empty() && it.pos.size() != (size_t)n * 3) FAIL("%zu positions for %d tokens", it.pos.size(), n);
      for (int i = 0; i < n; i++)
        for (int a = 0; a < 3; a++) R.turn.push_back(it.pos.empty() ? start + i + slots_[it.slot].turn : it.pos[(size_t)i * 3 + a]);
    }
    if (k < ndec) {
      for (int i = 0; i < n; i++) lens.push_back(start + i + 1);
      if (k < n1) R.max_dec_len = std::max(R.max_dec_len, lens.back());
      R.nd += n;
    }
    R.M += n;
  }
  if (!R.runs.empty() && !mp) R.log = std::make_shared<RunLog>();
  const int M = R.M;
  as_steps_ = t_as_steps = !R.runs.empty() && M <= run_rows();
  steps_of_ = n1 + (int)R.runs.size();
  LoraPass lora(lora_ && !mp ? lora_->slots() : 0);
  for (int i = 0; i < (int)items.size(); i++) lora.of(item_r0[i], (int)items[i].tokens.size(), slots_[items[i].slot].lora);
  lora.on(M);
  if (trial_ && trial_->slot >= 0) {
    Trial& t = *trial_;
    if (items.size() != 1 || items[0].slot != t.slot || M < 2) FAIL("a trial is a pass of one sequence and several tokens");
    t.n = M;
    const size_t mb = (size_t)M * (c_.conv_dim() + c_.value_dim()) * 2, gb = (size_t)M * 2 * c_.lin_nv * 2;
    for (DBuf& b : t.mz) if (b.size() < mb) b = DBuf(mb, false);
    for (DBuf& b : t.ab) if (b.size() < gb) b = DBuf(gb, false);
  }
  if (taps) {
    taps->rows = M;
    if (taps->out.size() < (size_t)M * taps->n * 4) taps->out = DBuf((size_t)M * taps->n * 4);
  }
  if (!dirty_idx_.empty()) {  // new pages into the device page table (after the copy below)
    R.put(R.pt_idx, dirty_idx_);
    R.put(R.pt_val, dirty_val_);
    R.pt_n = (int)dirty_idx_.size();
    dirty_idx_.clear();
    dirty_val_.clear();
  }
  win_send(R);
  R.put(R.d_slot, R.slot);
  R.owe = !mp && owes(items);
  t_owe_step = R.owe && !c_.moe();
  if (R.owe) {
    const uint64_t at = (uint64_t)(uintptr_t)owe_.get();
    std::vector<uint32_t> w = {(uint32_t)at, (uint32_t)(at >> 32)};
    const auto [lo, hi] = std::minmax_element(R.slot.begin(), R.slot.end());
    static const bool stream = !getenv("KORAT_SEG_OWE_STREAM") || atoi(getenv("KORAT_SEG_OWE_STREAM"));  // (A/B)
    R.owe_all = stream && *hi - *lo + 1 == M && M > 32;  // (their states read ahead by the streamers: 0.992 at 64 rows, 1.002 - 1.006 at 4 and 16, whose steps are one launch)
    if (R.owe_all) R.owe_first = *lo;
    for (int s : R.slot) w.push_back((uint32_t)(s - R.owe_first) | (uint32_t)slots_[s].owed << 16 | (slots_[s].owed + 1 >= owe_p_ ? 1u << 24 : 0u));
    R.put(R.d_owe, w);
  }
  R.put(R.d_pos, R.pos);
  if (!c_.muse() && full_kv_fmt(c_, o_) != kern::KvFmt::BF16) {  // (the pages of bf16 its keys and values are written to first)
    std::vector<int> at(R.M), zero(R.M, 0), pages;
    std::map<std::pair<int, int>, int> of;
    for (int m = 0; m < R.M; m++) at[m] = of.emplace(std::pair{R.slot[m], R.pos[m] / kern::KV_PAGE}, (int)of.size()).first->second * kern::KV_PAGE + R.pos[m] % kern::KV_PAGE;
    R.w_pages = (int)of.size();
    R.w_run = !R.nd && R.pre.size() == 1 ? R.pre[0].start % kern::KV_PAGE : -1;
    int most = R.w_pages;
    for (auto& sg : R.pre) most = std::max(most, (sg.start + sg.n + kern::KV_PAGE - 1) / kern::KV_PAGE);
    pages.resize(most);
    std::iota(pages.begin(), pages.end(), 0);
    R.put(R.d_wpos, at);
    R.put(R.d_wslot, zero);
    R.put(R.d_wpage, pages);
  }
  R.put(R.d_hi, his);
  {
    std::vector<int> r0(R.M);
    for (int k = 0; k < (int)order.size(); k++)
      for (int i = 0; i < (int)items[order[k]].tokens.size(); i++) r0[item_r0[order[k]] + i] = item_r0[order[k]];
    R.put(R.d_r0, r0);
  }

  const bool sel_all = c_.qsa() && std::all_of(R.pos.begin(), R.pos.end(), [&](int p) { return (p + 1) / c_.idx_ratio > c_.idx_budget / c_.idx_ratio; });
  R.sparse = sel_all;
  if (ndec) R.put(R.d_len, lens);
  std::vector<uint8_t> keeps;  // (the chunks' items whose tokens may be taken back)
  if (c_.chonk.on) {
    for (int k = ndec; k < (int)order.size(); k++) keeps.push_back(items[order[k]].run);
    chonk_rows(R, keeps);
  } else if (c_.gemma()) gemma_rows(R);
  else if (c_.muse()) muse_rows(R);
  else {
    const int half = c_.rot_dim / 2;
    std::vector<float> cs((size_t)M * half * 2);
    rope_turns(c_, inv_freq_, rope_mscale_, c_.mrope.on() ? R.turn.data() : R.pos.data(), M, cs.data());
    R.put(R.cs, cs);
  }
  std::vector<int> lrows;  // logits rows
  for (int i = 0; i < (int)items.size(); i++) {
    const int n = (int)items[i].tokens.size();
    if (items[i].logits == 1) lrows.push_back(item_r0[i] + n - 1);
    else if (items[i].logits == 2)
      for (int r = 0; r < n; r++) lrows.push_back(item_r0[i] + r);
    else if (items[i].logits == 3)
      for (int r : items[i].at) lrows.push_back(item_r0[i] + r);
  }
  R.put(R.d_lrows, lrows);
  if (frames_) frame_rows(R, item_r0);
  if (c_.qsa()) {  // (as the attention layers read them; built once a pass, not per layer: no copy waits in the layers)
    const int ratio = c_.idx_ratio, bg = c_.idx_budget / ratio;
    std::vector<int> gs, gg, gst, gr0, tr, ts, tp, sr, ss, sp;
    auto item = [&](int slot, int r0, int n, int start) {
      for (int p = start; p < start + n; p++) {
        if (p % ratio == ratio - 1) { gs.push_back(slot); gg.push_back(p / ratio); gst.push_back(start); gr0.push_back(r0); }
        if (p >= start + n - kern::QSA_TAIL) { tr.push_back(r0 + p - start); ts.push_back(slot); tp.push_back(p); }
      }
    };
    for (int m = 0; m < R.n1; m++) item(R.slot[m], m, 1, R.pos[m]);
    for (auto& sg : R.runs) item(sg.slot, sg.r0, sg.n, sg.start);
    for (auto& sg : R.pre) item(sg.slot, sg.r0, sg.n, sg.start);
    int mg = 0;
    for (int m = 0; m < M; m++)
      if ((R.pos[m] + 1) / ratio > bg) {
        sr.push_back(m); ss.push_back(R.slot[m]); sp.push_back(R.pos[m]);
        mg = std::max(mg, (R.pos[m] + 1) / ratio);
      }
    R.put(R.q_gs, gs); R.put(R.q_gg, gg); R.put(R.q_gst, gst); R.put(R.q_gr0, gr0);
    R.put(R.q_tr, tr); R.put(R.q_ts, ts); R.put(R.q_tp, tp);
    R.put(R.q_sr, sr); R.put(R.q_ss, ss); R.put(R.q_sp, sp);
    R.q_ng = (int)gs.size(); R.q_nt = (int)tr.size(); R.q_rs = (int)sr.size(); R.q_mg = mg;
  }
  if (!c_.ple_layers.empty()) {
    std::vector<int> ss, sr, sn;
    for (int m = 0; m < R.n1; m++) { ss.push_back(R.slot[m]); sr.push_back(m); sn.push_back(1); }  // (a run's: ple_settle)
    for (auto& g : R.pre) { ss.push_back(g.slot); sr.push_back(g.r0); sn.push_back(g.n); }
    R.put(R.p_ss, ss); R.put(R.p_sr, sr); R.put(R.p_sn, sn);
    R.p_n = (int)ss.size();
  }
  if (mtp_ && !mp && !R.pre.empty()) mtp_next(R, items, item_r0);
  const int E = M + R.next;  // embedding rows: the pass's tokens, then those behind its prompts' chunks (the next-token layer's)
  prof("host");
  // embeddings
  if (c_.chonk.on) {
    bf16_t* const e = R.room<bf16_t>(R.d_emb, (size_t)M * H);
    parallel_ranges(M, 64, [&](int64_t a, int64_t b) {
      for (int64_t m = a; m < b; m++) emb_row(R.tok[m], e + m * H);
    });
  } else if (gg_) {  // (fp32: a table row behind a transform is no bf16 row)
    const int S = c_.hc ? c_.hc : 1;
    std::vector<int> id((size_t)M * S);
    for (int m = 0; m < M * S; m++) id[m] = m / S;
    R.put(R.d_ident, id);
    // (a long pass: a buffer that stays - the pages of a fresh one cost more than the rows do)
    const bool many = M > 256;
    if (many && gg_rows_.size() < (size_t)E * H) gg_rows_.resize((size_t)E * H);
    float* const e = many ? gg_rows_.data() : R.room<float>(R.d_emb, (size_t)E * H);
    for (int m = 0; m < E; m++) {
      int r = 0;
      const Soft* s = R.tok[m] < 0 && !soft_.empty() ? soft_of(R.tok[m], &r) : nullptr;
      if (s ? s->rows.empty() : R.tok[m] < 0 || R.tok[m] >= c_.vocab) FAIL("token %d out of range", R.tok[m]);
      if (s)
        for (int k = 0; k < H; k++) e[(size_t)m * H + k] = bf2f(s->rows[(size_t)r * H + k]);
    }
    parallel_ranges(E, 64, [&](int64_t a, int64_t b) {
      for (int64_t m = a; m < b; m++)
        if (frames_ && frame_column(R.tok[m]) >= 0) {  // (a frame's row: its token's and its code's)
          std::vector<bf16_t> v(H);
          frame_embed((int)m, v.data());
          for (int k = 0; k < H; k++) e[m * H + k] = bf2f((uint16_t)v[k]);
        } else if (R.tok[m] >= 0) gg_->embed(R.tok[m], e + m * H);
    });
    if (many) {
      R.rows32 = DBuf((size_t)E * H * 4);
      Uploader::get().copy(R.rows32.get(), e, (size_t)E * H * 4);
      Uploader::get().flush();  // (its copies run on a stream of their own)
    }
  }
  bf16_t* e = gg_ || c_.chonk.on ? nullptr : R.room<bf16_t>(R.d_emb, (size_t)E * H);
  std::vector<int> from_table;
  for (int m = 0; m < E && e; m++) {
    const int t = R.tok[m];
    if (frames_) {
      frame_embed(m, &e[(size_t)m * H]);
      continue;
    }
    if (t < 0 && !soft_.empty()) {
      int r = 0;
      const Soft* s = soft_of(t, &r);
      if (!s || s->rows.empty()) FAIL("no input row %d", -1 - t);  // (dropped)
      memcpy(&e[(size_t)m * H], &s->rows[(size_t)r * H], (size_t)H * 2);
      continue;
    }
    if (t < 0 || t >= c_.vocab) FAIL("token %d out of range", t);
    if (E > 64) from_table.push_back(m);
    else token_row(t, &e[(size_t)m * H]);
  }
  parallel_ranges((int64_t)from_table.size(), 16, [&](int64_t a, int64_t b) {  // (a long prompt's: rows of a block format are decoded here)
    for (int64_t i = a; i < b; i++) token_row(R.tok[from_table[i]], &e[(size_t)from_table[i] * H]);
  });
  std::vector<std::vector<NgramTable::Ctx>> ctx0(items.size());  // a run's n-gram contexts in front of it
  for (size_t i = 0; i < items.size(); i++)
    for (auto& L : layers_)
      if (L.ple && items[i].run) ctx0[i].push_back(L.ple->ctx[items[i].slot]);
  // n-gram embedding reads start now and overlap the first layers
  for (auto& L : layers_)
    if (L.ple && !mp) {
      const int nh = L.ple->table->heads();
      std::vector<int64_t> ids((size_t)M * nh);
      for (int m = 0; m < M; m++) {
        const int t = plain_id(R.tok[m]);
        L.ple->table->ids(&t, 1, L.ple->ctx[R.slot[m]], ids.data() + (size_t)m * nh);
      }
      L.ple->fetch = L.ple->table->begin(ids.data(), M * nh);
    }
  if (c_.muse() && !mp) muse_scales(R, e);
  prof("host_emb");
  if (c_.deep && !soft_.empty()) {  // DeepStack: which rows get something, then that, layer after layer
    std::vector<int> to;
    std::vector<const uint16_t*> from;
    for (int m = 0; m < M; m++) {
      int r = 0;
      const Soft* s = soft_of(R.tok[m], &r);
      if (!s) continue;
      to.push_back(m);
      for (int d = 0; d < c_.deep; d++) from.push_back(&s->deep.at(d)[(size_t)r * H]);
    }
    if ((R.n_deep = (int)to.size())) {
      R.put(R.d_drow, to);
      R.d_deep.assign(c_.deep, {});
      for (int d = 0; d < c_.deep; d++) {
        bf16_t* p = R.room<bf16_t>(R.d_deep[d], to.size() * H);
        for (size_t i = 0; i < to.size(); i++) memcpy(p + i * H, from[i * c_.deep + d], (size_t)H * 2);
      }
    }
  }
  R.send();
  if (R.wt_n) kern::scatter_i32_d(win_.ptab.as<int>(), R.wt_idx.as<int>(), R.wt_val.as<int>(), R.wt_n, st_main());
  if (R.pt_n) kern::scatter_i32_d(d_ptab_.as<int>(), R.pt_idx.as<int>(), R.pt_val.as<int>(), R.pt_n, st_main());
  DBuf x((size_t)M * c_.width() * 4);
  const float* fin_at = nullptr;  // (null: at fin's start)
  DBuf fin;  // rows the head reads: the residual (Qwen3.5) or the mixed streams (Qwen4)
  // decode passes (one row, or up to kSegMaxRows rows of decode only): the layers' GEMVs (with the norm / rotation that
  // feeds them as their prologue) and GDN steps run as persistent segments between the steps the segment kernel does not
  // take (runtime/seg.h), through the LM head. KORAT_SEG_ROWS=0: one-row passes only
  static const bool seg_rows = !getenv("KORAT_SEG_ROWS") || atoi(getenv("KORAT_SEG_ROWS")) != 0;
  static const bool seg_moe = !getenv("KORAT_SEG_MOE") || atoi(getenv("KORAT_SEG_MOE")) != 0;
  std::optional<rt::SegScope> seg;
  // (rt::seg_general: the steps of Qwen's models. Not those with runs of steps, Drama 3's or NemoChonk's: their stages have builds of their own, and none has both)
  const bool general = !c_.wide.on && !c_.transformer() && !c_.ssm.on && !c_.chonk.on && !c_.frames.on && R.runs.empty();
  const int step_rows = general && rt::seg_general_rows() ? std::max(sched::seg_decode_rows(), kern::kSegMaxRows) : kern::kSegMaxRows;
  const bool seg_pass = (M == 1 || (seg_rows && M <= step_rows)) && (R.nd == M || (c_.chonk.on && (R.nd || sums_ == Sums::Step))) && (!c_.moe() || seg_moe) && sums_ != Sums::Prompt;
  // a pure prefill pass of few rows (sched::seg_prefill_rows): the same stages for its linears, cut by the kernels a
  // prefill has of its own. No decode step: the scope runs under the plan of the step before, and the head opens its own
  const int pre_rows = sched::seg_prefill_rows();
  const bool seg_pre = !seg_pass && sums_ != Sums::Prompt && seg_rows && R.nd == 0 && M > 1 && M <= std::min(pre_rows, c_.moe() ? step_rows : kern::kSegMaxRows) && (!c_.moe() || seg_moe);
  // a pass of more rows than a step stage holds, up to the rows of a skinny stage - a short prefill, or a decode step of
  // that many sequences: only its linears queue (the skinny units of two / four row tiles, the general GEMM's stage in row
  // blocks: runtime/seg.cpp; dense models: the MoE stages are a step's rows)
  // (weights in 12 bits: every such pass, also one of prefill and decode rows - other launches would unpack them)
  const bool seg_lin = !seg_pass && !seg_pre && sums_ != Sums::Prompt && seg_rows && M > (packed_ ? 1 : kern::kSegMaxRows) && M <= kern::kSegSkinnyMaxRows && !c_.moe() &&
                       (packed_ || (R.nd == 0 ? M <= pre_rows : R.nd == M && M <= sched::seg_decode_rows()));
  if (seg_pre || seg_lin) seg.emplace(true, false, seg_lin && (!c_.transformer() || c_.chonk.on));  // (a plain model's attention stages take any number of rows)
  else seg.emplace(seg_pass);
  if (general && (seg_pass || seg_pre)) rt::seg_general(M, c_.moe(), R.owe);
  if (mp) {
    mtp_in(R, nullptr, mp->h, mp->own, M, x.as<float>());
  } else if (c_.chonk.on) {  // (its residual begins with the rows themselves)
  } else if (c_.gemma() || c_.muse()) {
    gemma_embed(R, x.as<float>());
  } else if (gg_) {
    const float* const e = R.rows32 ? R.rows32.as<float>() : R.d_emb.as<float>();
    const int n = M * (c_.hc ? c_.hc : 1);  // (Qwen4: every stream begins as the row)
    if (!rt::seg_gather_rows(e, M, x.get(), R.d_ident.as<int>(), n, (int64_t)H * 4))
      kern::gather_rows_d(e, x.get(), R.d_ident.as<int>(), n, (int64_t)H * 4, st_main());
  } else if (rt::seg_rows_f32(R.d_emb.as<bf16_t>(), M, H, c_.hc ? c_.hc : 1, x.as<float>())) {
  } else if (c_.usual())
    kern::bf16_to_f32(R.d_emb.as<bf16_t>(), x.as<float>(), (int64_t)M * H, st_main());
  else
    rt::bf16_rows_to_f32(R.d_emb.as<bf16_t>(), M, H, c_.hc ? c_.hc : 1, x.as<float>(), st_main());
  DBuf dsum;  // (the block drafter's: draft_tap)
  if (mp) {
    if (!mtp_layer(x, R, mp->keys_only, fin)) return {};
  } else if (c_.qwen4()) {
    const int S = c_.hc;
    DBuf mixed((size_t)M * H * 4), ot((size_t)M * H * 4), inj((size_t)M * S * 4);
    const float* o = nullptr;  // a sublayer's output on its way into the streams (hc_in of the next)
    for (int l = 0; l < main_layers(); l++) {
      Layer& L = layers_[l];
      stack_.acquire(l);
      prof("embed+other");
      if (L.ple) {
        if (o && !rt::seg_inject(x.as<float>(), o, inj.as<float>(), M, S, H))
          kern::hc_inject(x.as<float>(), o, inj.as<float>(), M, S, H, st_main());
        o = nullptr;
        ple(L, x.as<float>(), R);
        prof("ple");
      }
      const char* dd = getenv("KORAT_LLM_DUMP_DIR");  // debug: a layer's parts (KORAT_LLM_DUMP_LAYER, the first)
      if (dd && l != (getenv("KORAT_LLM_DUMP_LAYER") ? atoi(getenv("KORAT_LLM_DUMP_LAYER")) : 0)) dd = nullptr;
      auto dump = [&](const char* n, const DBuf& b, size_t cnt) {
        if (!dd) return;
        auto h = download<float>(b.get(), cnt);
        FILE* f = fopen(strf("%s/%s.f32", dd, n).c_str(), "wb");
        fwrite(h.data(), 4, h.size(), f);
        fclose(f);
      };
      hc_in(L.ahc, x.as<float>(), M, mixed.as<float>(), inj.as<float>(), o);
      if (draft_) draft_tap(l, x.as<float>(), mixed.as<float>(), M, dsum);
      prof("hc");
      dump("a_mixed", mixed, (size_t)M * H);
      dump("a_inj", inj, (size_t)M * S);
      mixer(L, l, mixed.as<float>(), kern::Pro::F32, nullptr, ot.as<float>(), kern::OutMode::StoreF32, R);
      prof(L.linear ? "gdn" : "attn");
      dump("a_out", ot, (size_t)M * H);
      o = ot.as<float>();
      hc_in(L.mhc, x.as<float>(), M, mixed.as<float>(), inj.as<float>(), o);
      prof("hc");
      dump("m_mixed", mixed, (size_t)M * H);
      dump("m_inj", inj, (size_t)M * S);
      ffn(L, l, mixed.as<float>(), kern::Pro::F32, nullptr, ot.as<float>(), R, true);  // (onto zero)
      dump("m_out", ot, (size_t)M * H);
      prof("ffn");
      if (!dump_.empty()) {  // (the streams behind the layer: its last output goes in now, not with the next layer)
        if (!rt::seg_inject(x.as<float>(), o, inj.as<float>(), M, S, H)) kern::hc_inject(x.as<float>(), o, inj.as<float>(), M, S, H, st_main());
        o = nullptr;
        const auto hx = download<float>(x.get(), (size_t)M * c_.width());
        FILE* f = fopen(strf("%s%d.f32", dump_.c_str(), l).c_str(), "wb");
        if (!f || fwrite(hx.data(), 4, hx.size(), f) != hx.size()) FAIL("cannot write %s%d.f32", dump_.c_str(), l);
        fclose(f);
      }
      stack_.release(l);
    }
    hc_in(mixer_, x.as<float>(), M, mixed.as<float>(), inj.as<float>(), o);
    if (draft_) draft_tap(main_layers(), x.as<float>(), mixed.as<float>(), M, dsum);
    if (const char* d = getenv("KORAT_LLM_DUMP")) {
      auto hx = download<float>(x.get(), (size_t)M * c_.width());
      FILE* f = fopen(d, "wb");
      fwrite(hx.data(), 4, hx.size(), f);
      fclose(f);
    }
    fin = std::move(mixed);
  } else if (c_.chonk.on) {
    fin = chonk_layers(R);
  } else if (c_.gemma()) {
    fin = gemma_layers(std::move(x), R, &fin_at);
  } else if (c_.muse()) {
    fin = muse_layers(std::move(x), R, &fin_at, dsum);
  } else {
    bool first = true;
    for (int v = 0; v < (loop_ ? (int)visits_.size() : main_layers()); v++) {
      const int l = loop_ ? visits_[v].l : v;
      Layer& L = layers_[l];
      if (loop_) {
        L.attn_idx = visits_[v].attn;
        L.lin_idx = visits_[v].lin;
        if (visits_[v].enter) loop_enter(x.as<float>(), first, R), first = false;
      }
      hold(l, 0);  // a streamed layer's weights in their VRAM slot (no-op when resident)
      prof("embed+other");
      if (c_.plain()) plain_attn(L, x.as<float>(), x.as<float>(), R);
      else mixer(L, l, x.as<float>(), kern::Pro::RMSNormW, L.ln1.as<float>(), x.as<float>(), kern::OutMode::AddF32, R);
      prof(L.linear ? "gdn" : "attn");
      ffn(L, l, x.as<float>(), kern::Pro::RMSNormW, L.ln2.as<float>(), x.as<float>(), R);
      prof("ffn");
      if (R.n_deep && l < c_.deep) deep_rows(R, l, x.as<float>());
      if (taps) tap_rows(v, x.as<float>(), M);
      if (draft_) draft_tap(l + 1, x.as<float>(), nullptr, M, dsum);
      if (!dump_.empty()) {
        const auto hx = download<float>(x.get(), (size_t)M * H);
        FILE* f = fopen(strf("%s%d.f32", dump_.c_str(), v).c_str(), "wb");
        if (!f || fwrite(hx.data(), 4, hx.size(), f) != hx.size()) FAIL("cannot write %s%d.f32", dump_.c_str(), v);
        fclose(f);
      }
      let_go(l);
    }
    if (const char* d = getenv("KORAT_LLM_DUMP")) {
      auto hx = download<float>(x.get(), (size_t)M * c_.width());
      FILE* f = fopen(d, "wb");
      fwrite(hx.data(), 4, hx.size(), f);
      fclose(f);
    }
    fin = std::move(x);
  }
  if (mp) mp->out = std::move(x);
  if (!fin_at) fin_at = fin ? fin.as<float>() : mp->out.as<float>();
  if (frames_) tower_pass(fin_at, R);
  const DBuf& fnorm = mp && !c_.qwen4() ? mtp_->norm : final_norm_;
  std::vector<float> out;
  if (!lrows.empty()) {
    const int Rn = (int)lrows.size();
    // The head in slices of rows: the logits of every prompt row (logits == 2) are rows x vocab x 4 bytes, 2 GB for a
    // 2048-row chunk of a 248k vocabulary, which no load plan keeps free (vram_reserve is for the activations). Slices of
    // nearly equal size, at least 128 rows when there is more than one: every row runs the same GEMM as in one call (the
    // GEMV / skinny row ranges are below 128; the tile shapes have one K order), so the logits keep their bits
    int run_r0 = 0, run_n = 0;
    const bool part = run && !(run->plain && run->lo == 0);
    const Linear& head = part ? run_head(*run, run_r0, run_n) : lm_head_;
    const int V = part ? run_n : c_.vocab;
    // (a guess: the first tokens alone, where the head's kernels can)
    const int near = mp && mp->reach > 0 && mp->reach < c_.vocab && Rn <= 8 && can_first_rows(head) ? mp->reach : 0;
    const int VO = near ? near : c_.vocab;
    const int64_t ldl = near ? near : head.N, row_b = ldl * 4;  // (the vocabulary, filled up to whole output tiles)
    const int cap = (int)std::max<int64_t>(256, ((int64_t)256 << 20) / row_b);
    const int nsl = (Rn + cap - 1) / cap, per = (Rn + nsl - 1) / nsl;
    // A pass that was no decode step (a prefill): the head of its few logits rows as stages all the same (the norm /
    // rotation prologue, the rows' GEMV or skinny units, the top-k: what a decode step's head runs, the same bits).
    // KORAT_SEG_HEAD=0: the launches
    static const bool seg_head = !getenv("KORAT_SEG_HEAD") || atoi(getenv("KORAT_SEG_HEAD")) != 0;
    const bool head_only = !seg_pass && seg_head && Rn <= kern::kSegMaxRows && (Rn == 1 || seg_rows);
    if (head_only) {
      seg.reset();
      seg.emplace(true, false);
    }
    DBuf xl((size_t)per * H * 4), lg((size_t)per * row_b);
    const int way = !run ? 1 : run->triples ? 3 : run->pairs ? 2 : 1;  // rows a prompt's one row is mixed of
    kept_.rows = 0;
    int want_raw = -1;
    std::vector<int> given(1, -1);
    if (cands && !run) {
      given.assign(Rn, -1);
      int row = 0;
      for (const Item& it : items) {
        want_raw = std::max(want_raw, it.raw);
        const int nrow = it.logits == 1 ? 1 : it.logits == 2 ? (int)it.tokens.size() : 0;
        for (int r = 0; r < nrow && r < (int)it.given.size(); r++) given[row + r] = it.given[r];
        row += nrow;
      }
    }
    if (!cands) out.resize((size_t)Rn * VO);
    else cands->resize(Rn / way);
    if (run && ((nsl > 1 && !run->rows) || Rn % way || (way > 1 && run->plain))) FAIL("%d logits rows of a run of the vocabulary", Rn);
    const int VT = !run ? VO : part ? run->lo - run_r0 + run->n : run->n;  // the columns the best are among
    // penalties: (row, token, a, b, c) of each item's logits rows, in row order
    std::vector<int> pr, pt;
    std::vector<float> pa, pb, pc;
    if (cands) {
      int row = 0;
      for (const Item& it : items) {
        const int nrow = it.logits == 1 ? 1 : it.logits == 2 ? (int)it.tokens.size() : 0;
        for (int r = 0; r < nrow; r++)
          for (size_t j = 0; j < it.pen_tok.size(); j++) {
            if (!it.pen_from.empty() && (r < it.pen_from[j] || r >= it.pen_to[j])) continue;
            pr.push_back(row + r); pt.push_back(it.pen_tok[j] - run_r0);
            pa.push_back(it.pen_a[j]); pb.push_back(it.pen_b[j]); pc.push_back(it.pen_c[j]);
          }
        row += nrow;
      }
    }
    for (int s0 = 0; s0 < Rn; s0 += per) {
      const int n = std::min(per, Rn - s0);
      // (head_only: the gather reads the pass's rows, which are no rows of a step)
      if (head_only || !rt::seg_gather_rows(fin_at, M, xl.get(), R.d_lrows.as<int>() + s0, n, (int64_t)H * 4))
        kern::gather_rows_d(fin_at, xl.get(), R.d_lrows.as<int>() + s0, n, (int64_t)H * 4, st_main());
      QAct qa;
      quant_act(qa, xl.get(), H, n, H, fnorm ? kern::Pro::RMSNormW : kern::Pro::F32,
                fnorm ? fnorm.as<float>() : nullptr, c_.eps, head, act(o_.head, head));
      if (!near) lin(head, qa, n, lg.get(), ldl, kern::OutMode::StoreF32);
      else if (!first_rows(head, qa, n, near, lg.as<float>(), ldl)) FAIL("internal: the first %d tokens of the head", near);
      if (c_.gm.cap && (!cands || !pr.empty()) && !rt::seg_soft_cap(lg.as<float>(), ldl, n, c_.vocab, c_.gm.cap)) kern::soft_cap(lg.as<float>(), ldl, n, c_.vocab, c_.gm.cap, st_main());
      if (!cands) {
        if (ldl == VO)
          HIP_CHECK(hipMemcpyAsync(out.data() + (size_t)s0 * VO, lg.get(), (size_t)n * row_b, hipMemcpyDeviceToHost, st_main()));
        else
          HIP_CHECK(hipMemcpy2DAsync(out.data() + (size_t)s0 * VO, (size_t)VO * 4, lg.get(), (size_t)row_b, (size_t)VO * 4, n,
                                     hipMemcpyDeviceToHost, st_main()));
        sync();
        continue;
      }
      if (run && run->rows) {
        rt::seg_kick();
        run->rows(lg.as<float>() + (run->lo ? run->lo - run_r0 : 0), ldl, s0, n);
        continue;
      }
      // the rows as they are, where somebody wants them so: their copy, sums and best
      DBuf raw, rst, rtv, rti, rg;
      const int rK = std::min(std::max(want_raw, 1), 64);
      if (want_raw >= 0) {
        raw = DBuf((size_t)n * row_b);
        rst = DBuf((size_t)n * kern::guide_blocks(VO) * 8);
        kern::GuideRows g;
        g.lg = lg.as<float>(); g.ld = ldl; g.P = n; g.n = VO; g.b = VO; g.k = 1.4426950408889634f;
        g.out = raw.as<float>(); g.ldo = ldl; g.stat = rst.as<float>();
        kern::guide_rows(g, st_main());
        rtv = DBuf((size_t)n * rK * 4), rti = DBuf((size_t)n * rK * 4);
        best_rows(raw.as<float>(), ldl, n, VO, rK, rtv.as<float>(), rti.as<int>(), head_only ? n : M);
        std::vector<int> at(n, 0);
        for (int r = 0; r < n; r++) at[r] = (int)(r * ldl + std::max(0, given[s0 + r]));
        const DBuf d = upload(at);
        rg = DBuf((size_t)n * 4);
        kern::gather_rows_d(raw.get(), rg.get(), d.as<int>(), n, 4, st_main());
      }
      // penalties of this slice's rows, then the K best candidates per row
      std::vector<int> sr, stok;
      std::vector<float> sa, sb, sc;
      for (size_t j = 0; j < pr.size(); j++)
        if (pr[j] >= s0 && pr[j] < s0 + n) {
          sr.push_back(pr[j] - s0); stok.push_back(pt[j]); sa.push_back(pa[j]); sb.push_back(pb[j]); sc.push_back(pc[j]);
        }
      if (!sr.empty()) {
        DBuf d1 = upload(sr), d2 = upload(stok), d3 = upload(sa), d4 = upload(sb), d5 = upload(sc);
        kern::logit_penalties(lg.as<float>(), ldl, d1.as<int>(), d2.as<int>(), d3.as<float>(), d4.as<float>(),
                              d5.as<float>(), (int)sr.size(), st_main());
      }
      if (run && way == 1 && run->best) {
        run_stat_.clear();
        run_a_ = run->lo - run_r0;
      } else if (run && !run->plain) {  // both prompts' rows into one, then its best
        kern::GuideRows g;
        g.lg = lg.as<float>(); g.ld = ldl; g.pairs = way == 2; g.P = n / way; g.n = V; g.s = run->scale;
        g.a = run->lo - run_r0; g.b = g.a + run->n; g.k = 1.4426950408889634f / run->temperature;
        const size_t want = (size_t)g.P * row_b;
        if (run_rows_.size() < want) run_rows_ = DBuf(want);
        const int nb = kern::guide_blocks(V);
        DBuf st((size_t)g.P * nb * 8), rv((size_t)g.P * K * 4), ri((size_t)g.P * K * 4);
        g.out = run_rows_.as<float>(); g.ldo = ldl; g.stat = st.as<float>();
        if (way == 3) {
          kern::SongGuide h;
          h.lg = g.lg; h.ld = g.ld; h.P = g.P; h.n = V; h.a = g.a; h.b = g.b; h.style = run->scale; h.words = run->words; h.out = g.out; h.ldo = g.ldo;
          kern::song_guide(h, st_main());
        } else {
          kern::guide_rows(g, st_main());
        }
        best_rows(g.out, ldl, g.P, V, K, rv.as<float>(), ri.as<int>(), head_only ? n : M);
        if (way == 3) run_stat_.clear();
        else run_stat_ = download<float>(st.get(), (size_t)g.P * nb * 2);
        const auto hv = download<float>(rv.get(), (size_t)g.P * K);
        const auto hi = download<int>(ri.get(), (size_t)g.P * K);
        for (int r = 0; r < g.P; r++) {
          (*cands)[r].val.assign(hv.begin() + (size_t)r * K, hv.begin() + (size_t)(r + 1) * K);
          (*cands)[r].idx.assign(hi.begin() + (size_t)r * K, hi.begin() + (size_t)(r + 1) * K);
        }
        run_a_ = g.a;
        run_ld_ = (int)ldl;
        continue;
      }
      DBuf tv((size_t)n * K * 4), ti((size_t)n * K * 4);
      best_rows(lg.as<float>(), ldl, n, run && !run->plain ? V : VT, K, tv.as<float>(), ti.as<int>(), head_only ? n : M);  // (a run for itself: its rows are looked at to their end)
      auto hv = download<float>(tv.get(), (size_t)n * K);
      auto hi = download<int>(ti.get(), (size_t)n * K);
      if (c_.gm.cap && pr.empty())  // (the cap keeps their order)
        for (float& v : hv) v = c_.gm.cap * std::tanh(v / c_.gm.cap);
      static const bool tk_check = getenv("KORAT_TOPK_CHECK") != nullptr;
      if (tk_check) {  // debug: the one-block kernel on the same rows must give the same bits
        static int64_t calls = 0, rows = 0, bad = 0;
        DBuf rv((size_t)n * K * 4), ri((size_t)n * K * 4);
        kern::topk_rows_ref(lg.as<float>(), ldl, n, run ? V : VO, K, rv.as<float>(), ri.as<int>(), st_main());
        auto gv = download<float>(rv.get(), (size_t)n * K);
        auto gi = download<int>(ri.get(), (size_t)n * K);
        for (int r = 0; r < n; r++)
          bad += memcmp(gv.data() + (size_t)r * K, hv.data() + (size_t)r * K, (size_t)K * 4) ||
                 memcmp(gi.data() + (size_t)r * K, hi.data() + (size_t)r * K, (size_t)K * 4);
        rows += n;
        if (++calls % 64 == 0) LOGI("topk check: %" PRId64 " calls, %" PRId64 " rows, %" PRId64 " rows differ", calls, rows, bad);
      }
      for (int r = 0; r < n; r++) {
        (*cands)[s0 + r].val.assign(hv.begin() + (size_t)r * K, hv.begin() + (size_t)(r + 1) * K);
        (*cands)[s0 + r].idx.assign(hi.begin() + (size_t)r * K, hi.begin() + (size_t)(r + 1) * K);
      }
      if (want_raw >= 0) {
        const int nb = kern::guide_blocks(VO);
        const auto st = download<float>(rst.get(), (size_t)n * nb * 2), v = download<float>(rtv.get(), (size_t)n * rK), gv = download<float>(rg.get(), n);
        const auto ix = download<int>(rti.get(), (size_t)n * rK);
        for (int r = 0; r < n; r++) {
          Cand& c = (*cands)[s0 + r];
          float mx = -INFINITY;
          for (int b = 0; b < nb; b++) mx = std::max(mx, st[((size_t)r * nb + b) * 2]);
          double s = 0;
          for (int b = 0; b < nb; b++) s += (double)st[((size_t)r * nb + b) * 2 + 1] * std::exp((double)st[((size_t)r * nb + b) * 2] - mx);
          c.lse = (float)(mx + std::log(s));
          c.given = gv[r];
          for (int k = 0; k < rK; k++) c.raw.push_back({ix[(size_t)r * rK + k], v[(size_t)r * rK + k]});
          std::sort(c.raw.begin(), c.raw.end(), [](auto& a, auto& b) { return a.second > b.second || (a.second == b.second && a.first < b.first); });
        }
      }
      if (s0 + n == Rn && !run && !mp) kept_ = {std::move(lg), std::move(raw), ldl, s0, n};
    }
    prof("head");
  } else {
    sync();
  }
  if (mp) return out;
  if (c_.chonk.on) {
    seg.reset();
    std::vector<uint8_t> kp(items.size());
    for (size_t i = 0; i < items.size(); i++) kp[i] = items[i].run && items[i].tokens.size() > 1;
    chonk_after(items, item_r0, kp);
    for (auto& k : chonk_->next) slots_[k.slot].place = k.to[k.n - 1], k.keep = k.n;
  }
  for (int i = 0; i < (int)items.size(); i++) {
    const Item& it = items[i];
    Slot& sl = slots_[it.slot];
    sl.len += (int)it.tokens.size();
    if (R.owe) sl.owed = sl.owed + 1 >= owe_p_ ? 0 : sl.owed + 1;
    if (win_.window) win_slide(sl, it.run ? sl.len - (int)it.tokens.size() + 1 : sl.len);
    if (!it.run || c_.chonk.on) continue;
    sl.pend.log = R.log;
    sl.pend.r0 = item_r0[i];
    sl.pend.n = sl.pend.all = (int)it.tokens.size();
    sl.pend.tok = it.tokens;
    sl.pend.ctx = std::move(ctx0[i]);
  }
  if (mtp_) {
    std::shared_ptr<DBuf> raw;
    for (DBuf* b : {&x, &fin})  // (Qwen4's streams; else the residual, which the head has read)
      if (*b && !raw && (c_.qwen4() ? b == &x : b == &fin)) raw = std::make_shared<DBuf>(std::move(*b));
    mtp_after(items, item_r0, R, raw);
  }
  if (draft_) draft_after(items, item_r0, std::move(dsum));
  return out;
}

}  // namespace korat::llm
