#include "llm/model.h"
#include <cinttypes>
#include <algorithm>
#include <cmath>
#include <cstring>
#include <optional>
#include <nlohmann/json.hpp>
#include "core/os.h"
#include "arch/llm_kernels.h"
#include "llm/cpu.h"
#include "llm/moe.h"
#include "llm/ngram.h"
#include "runtime/llm_ops.h"
#include "runtime/seg.h"

namespace korat::llm {

// in-place normalised regular Hadamard over groups of G (H4 kron ...; self-inverse), as ComfyUI convrot stores rows
static void hadamard_inplace(float* v, int K, int G) {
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

struct Model::Rows {
  int M = 0, nd = 0;  // rows; decode rows (one per decode item) are [0, nd)
  std::vector<int> tok, pos, slot;
  struct Seg {
    int slot, r0, n, start;
  };
  std::vector<Seg> pre;   // prefill chunks (rows [r0, r0 + n))
  DBuf d_slot, d_pos, d_len, d_hi, cs, d_r0;  // d_r0: first row of each row's item
  int max_dec_len = 0;
};

Model::Model() = default;
Model::~Model() {
  emb_stop_ = true;
  if (emb_pre_.joinable()) emb_pre_.join();
  prefix_free_all();
  stack_.clear();
}

static WConv conv_of(const StagePrec& p) { return p.conv(WT::BF16); }

// the dense layers for the data path's stack: a unit = a layer's weight matrices (layer_lins); streamed ones keep a
// RAM image (or the spill file when RAM is short)
struct Model::DenseSource : datapath::UnitSource {
  Model* m;
  explicit DenseSource(Model* m) : m(m) {}
  int units() const override { return m->c_.layers; }
  bool can_reload() const override { return false; }
  std::vector<datapath::WeightStream::Part> parts(int u) override {
    std::vector<datapath::WeightStream::Part> p;
    for (Linear* l : m->layer_lins(m->layers_[u])) p.push_back({&l->w, &l->wext, 0, 0});
    return p;
  }
  void load(int u, uint8_t*, const std::vector<size_t>&) override { m->load_layer(u, m->layers_[u]); }
};

std::vector<size_t> Model::dense_bytes() const {
  // the linears of layer_lins: 16-bit 2D weights at the dense conv's width, the rest (and scales) as stored
  static const char* kLin[] = {"linear_attn.in_proj_qkv.", "linear_attn.in_proj_z.", "linear_attn.out_proj.",
                               "self_attn.q_proj.", "self_attn.k_proj.", "self_attn.v_proj.", "self_attn.o_proj.",
                               "mlp.gate_proj.", "mlp.up_proj.", "mlp.down_proj.", "mlp.shared_expert.gate_proj.",
                               "mlp.shared_expert.up_proj.", "mlp.shared_expert.down_proj."};
  const WConv dc = conv_of(o_.dense);
  std::vector<size_t> per(c_.layers, 0);
  for (const std::string& n : src_->names()) {
    if (n.compare(0, 7, "layers.") != 0) continue;
    char* e = nullptr;
    const int64_t l = strtoll(n.c_str() + 7, &e, 10);
    if (e == n.c_str() + 7 || *e != '.' || l < 0 || l >= c_.layers) continue;
    const char* rest = e + 1;
    bool lin = false;
    for (const char* k : kLin) lin |= strncmp(rest, k, strlen(k)) == 0;
    if (!lin) continue;
    const TInfo& ti = src_->info(n);
    per[l] += (ti.dt == DT::BF16 || ti.dt == DT::F16 || ti.dt == DT::F32) && ti.shape.size() == 2
                  ? (size_t)ti.numel() * kern::dt_bits(dc.to) / 8
                  : stored_gpu_bytes(ti);
  }
  return per;
}

void Model::load(const std::string& path, const std::string& config_path, const LoadOpts& o) {
  Timer t;
  GgTuneScope gg_scope;  // the GGUF linears of this model share one throughput-path threshold
  o_ = o;
  prof_on_ = getenv("KORAT_PROFILE") != nullptr;
  src_ = std::make_unique<Source>(path);
  std::string cp = config_path.empty() ? src_->config_path() : config_path;
  if (cp.empty()) FAIL("%s: no config.json (pass one)", path.c_str());
  c_ = load_config(cp);
  if (const char* e = getenv("KORAT_LLM_LAYERS")) {  // debug: only the first N decoder layers
    c_.layers = std::min(c_.layers, atoi(e));
    c_.linear.resize(c_.layers);
  }
  LOGI("%s", c_.summary().c_str());
  if (c_.head_dim != 256) FAIL("head_dim %d unsupported", c_.head_dim);
  // RoPE inverse frequencies as torch computes them (fp32)
  inv_freq_.resize(c_.rot_dim / 2);
  for (int i = 0; i < c_.rot_dim / 2; i++)
    inv_freq_[i] = 1.f / std::pow((float)c_.rope_theta, (float)(2 * i) / (float)c_.rot_dim);

  layers_.resize(c_.layers);
  int na = 0, nl = 0;
  for (int l = 0; l < c_.layers; l++) (c_.linear[l] ? nl : na)++;
  // VRAM for the dense layers: what is left after the recurrent state, the smallest K / V pool (one sequence of max_ctx,
  // or --kv-tokens when given), the head and the reserve; layers beyond it are streamed from pinned RAM through two
  // VRAM slots. The K / V pool then takes the VRAM that is left.
  const size_t kv_tok_b = (size_t)na * 2 * c_.kv_heads * c_.head_dim * 2;  // K + V bytes per token
  const size_t min_kv = o_.kv_tokens > 0 ? (size_t)o_.kv_tokens : align_up((size_t)o_.max_ctx, kern::KV_PAGE);
  const size_t state_est = min_kv * kv_tok_b +
                           (size_t)nl * o_.max_seqs * (3 * c_.conv_dim() + (size_t)c_.lin_nv * c_.lin_dk * c_.lin_dv) * 4;
  const size_t head_est = (size_t)c_.vocab * c_.hidden * kern::dt_bits(conv_of(o_.head).to) / 8;
  sync();
  const size_t free0 = device_free_mem();
  const size_t need0 = state_est + head_est + o_.vram_reserve;
  datapath::UnitStack::Fit fit;  // MoE: the dense part is small and stays resident; experts take what is left
  fit.free = c_.moe() ? SIZE_MAX : o_.dense_vram ? o_.dense_vram : free0;
  fit.reserve = c_.moe() || o_.dense_vram ? 0 : need0;
  fit.force = o_.stream_layers;
  fit.what = "LLM dense layers";
  na = nl = 0;
  for (int l = 0; l < c_.layers; l++) {
    Layer& L = layers_[l];
    L.linear = c_.linear[l];
    if (c_.linear[l]) L.lin_idx = nl++;
    else L.attn_idx = na++;
  }
  stack_.begin(std::make_shared<DenseSource>(this), datapath::UnitStack::plan(dense_bytes(), fit), true);
  size_t used = 0;
  for (int l = 0; l < c_.layers; l++) {
    stack_.load(l);
    if (!stack_.streamed(l))
      for (Linear* p : layer_lins(layers_[l])) used += p->w.size();
  }
  stack_.finish();
  datapath::WeightStream& ws = stack_.ws();
  if (ws.n_streamed()) {
    size_t per_pass = 0;
    for (int l = 0; l < c_.layers; l++)
      if (ws.streamed(l)) per_pass += ws.image_bytes(l);
    LOGI("dense layers: %d resident (%.2f GB), %d streamed from RAM (%.2f GB per pass)", c_.layers - ws.n_streamed(),
         used / 1e9, ws.n_streamed(), per_pass / 1e9);
  }
  {  // this model's GGUF throughput-path threshold, timed on its first resident layers (a hybrid stack's both kinds)
    sync();
    std::vector<const Linear*> probe;
    for (int l = 0, n = 0; l < c_.layers && n < 4; l++)
      if (!ws.streamed(l)) {
        for (Linear* p : layer_lins(layers_[l])) probe.push_back(p);
        n++;
      }
    gg_calibrate(*gg_scope.tune, probe, path);
  }
  if (c_.qwen4()) mixer_ = load_hc("hyper_connection_mixer.", false);
  // Qwen4 has no final norm: the hyper-connection mixer's per-stream norm precedes the head
  if (src_->has("norm.weight")) final_norm_ = load_vec(*src_, "norm.weight", 1.f);
  else if (!c_.qwen4() && !getenv("KORAT_LLM_LAYERS")) FAIL("norm.weight missing");
  const std::string head = src_->has("lm_head.weight") && !c_.tie_embed ? "lm_head" : "embed_tokens";
  lm_head_ = load_lin(*src_, {head}, conv_of(o_.head));
  // embeddings stay in the host mapping
  {
    const TInfo& ti = src_->info("embed_tokens.weight");
    emb_ = src_->file("embed_tokens.weight").data(ti);
    if (ti.dt == DT::I8) {
      emb_i8_ = true;
      emb_scale_ = host_f32(*src_, "embed_tokens.weight_scale");
      if (emb_scale_.size() == 1) emb_scale_.assign(c_.vocab, emb_scale_[0]);
      if (src_->has("embed_tokens.comfy_quant")) {
        const SafeTensors& f = src_->file("embed_tokens.comfy_quant");
        auto j = nlohmann::json::parse(f.str_u8(src_->full("embed_tokens.comfy_quant")));
        if (j.value("convrot", false)) emb_group_ = j.value("convrot_groupsize", 256);
      }
    } else if (ti.dt != DT::BF16) {
      FAIL("embed_tokens: unsupported dtype");
    }
    emb_bytes_ = ti.nbytes;
  }
  // runtime state sizes, then the experts get the VRAM that is left
  cap_ = align_up((size_t)o_.max_ctx, kern::KV_PAGE);
  maxp_ = (int)(cap_ / kern::KV_PAGE);
  slots_.assign(o_.max_seqs, Slot());
  const int64_t kvts = (int64_t)c_.kv_heads * c_.head_dim;
  const size_t page_b = (size_t)na * 2 * kvts * kern::KV_PAGE * 2;  // one page of every attention layer, K + V
  const size_t rstate_b = (size_t)nl * o_.max_seqs * (3 * c_.conv_dim() + (size_t)c_.lin_nv * c_.lin_dk * c_.lin_dv) * 4;
  if (c_.moe()) {
    sync();
    // VRAM the runtime takes on its own while the experts fill and the first kernels run (code objects, scratch, the
    // GPU page tables of the pinned RAM tier): an OS that hands the process a VRAM budget (Windows) counts it there,
    // where it otherwise comes out of the K / V cache's share
    const size_t slack = os::gpu_budget().known ? (256ull << 20) : 0;
    const size_t fr = device_free_mem(), need = rstate_b + min_kv * kv_tok_b + o_.vram_reserve + slack;
    moe_ = std::make_unique<Moe>();
    moe_->load(*src_, c_, o_, fr > need ? fr - need : 0);
  }
  const int64_t C = c_.conv_dim();
  conv_ = DBuf((size_t)nl * o_.max_seqs * 3 * C * 4, false);
  rec_ = DBuf((size_t)nl * o_.max_seqs * c_.lin_nv * c_.lin_dk * c_.lin_dv * 4, false);
  conv_.zero();
  rec_.zero();
  d_inv_freq_ = upload(inv_freq_, false);
  if (c_.qsa()) {
    if (c_.idx_dim != 128 || c_.idx_heads > 4) FAIL("QSA indexer %dx%d unsupported", c_.idx_heads, c_.idx_dim);
    qsa_kc_ = DBuf((size_t)na * o_.max_seqs * (cap_ / c_.idx_ratio) * c_.idx_dim * 4, false);
    qsa_tail_ = DBuf((size_t)na * o_.max_seqs * c_.idx_ratio * c_.idx_dim * 4, false);
    qsa_kc_.zero();
    qsa_tail_.zero();
  }
  for (auto& L : layers_)
    if (L.ple) {
      L.ple->state = DBuf((size_t)o_.max_seqs * 3 * c_.ngram * c_.width() * 4, false);
      L.ple->state.zero();
      L.ple->ctx.assign(o_.max_seqs, L.ple->table->fresh());
    }
  // the K / V page pool: --kv-tokens, or what is left
  if (na) {
    sync();
    const size_t fr = device_free_mem();
    int64_t np = o_.kv_tokens > 0 ? (int64_t)((o_.kv_tokens + kern::KV_PAGE - 1) / kern::KV_PAGE)
                               : (int64_t)((fr > o_.vram_reserve ? fr - o_.vram_reserve : 0) / page_b);
    np = std::min(np, (int64_t)maxp_ * o_.max_seqs);  // more than every slot at max_ctx is never used
    if (np < 1) FAIL("no VRAM left for the K / V cache");
    if (np < maxp_) LOGW("K / V pool holds %" PRId64 " tokens, less than one sequence of %" PRId64 "", np * kern::KV_PAGE, cap_);
    npages_ = np;
    const size_t lb = (size_t)np * kvts * kern::KV_PAGE * 2;  // one layer's K (or V) pool
    kpool_ = DBuf((size_t)na * lb, false);
    vpool_ = DBuf((size_t)na * lb, false);
    kpool_.zero();
    vpool_.zero();
  }
  free_pages_.clear();
  for (int64_t p = npages_ - 1; p >= 0; p--) free_pages_.push_back((int)p);
  page_ref_.assign(npages_, 0);
  d_ptab_ = DBuf((size_t)std::max(1, o_.max_seqs * maxp_) * 4, false);
  d_attn_sync_ = DBuf((size_t)std::max(1, o_.max_seqs * c_.kv_heads) * 4, false);
  d_attn_sync_.zero();
  d_gdn_sync_ = DBuf((size_t)std::max(1, o_.max_seqs * (c_.lin_nv + c_.lin_nk)) * 4, false);
  d_gdn_sync_.zero();
  d_ptab_.zero();
  // Every pass reads its tokens' embedding rows from the file mapping. On a cold page cache that is one NVMe read per
  // distinct token (32k random tokens: 1.3 s of a 5.2 s prefill on the 9B). A background thread reads the table into
  // the page cache in order, in 8 MB reads (madvise / fadvise WILLNEED read only max(io_pages, ra_pages) per call). The
  // pages stay reclaimable: when RAM is short the rows are simply read on demand again.
  static const int kEmbReaders = getenv("KORAT_EMB_READERS") ? std::max(1, atoi(getenv("KORAT_EMB_READERS"))) : 8;
  if (emb_ && emb_bytes_ && !getenv("KORAT_EMB_NO_PREREAD")) {
    const SafeTensors& f = src_->file("embed_tokens.weight");
    const size_t off = f.file_offset(src_->info("embed_tokens.weight")), len = emb_bytes_;
    const std::string path = f.path();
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
  prefix_init();
  sync();
  LOGI("loaded in %.1f s: %s; K / V pool %.0f MB (%" PRId64 " tokens in pages of %d), DeltaNet state %.0f MB for %d sequences "
       "of up to %" PRId64 " tokens", t.ms() / 1000, desc().c_str(), (kpool_.size() + vpool_.size()) / 1e6,
       npages_ * kern::KV_PAGE, kern::KV_PAGE, (conv_.size() + rec_.size()) / 1e6, o_.max_seqs, cap_);
}

void Model::load_layer(int l, Layer& L) {
  const std::string p = strf("layers.%d.", l);
  const WConv dc = conv_of(o_.dense);
  if (!c_.qwen4()) {
    L.ln1 = load_vec(*src_, p + "input_layernorm.weight", 1.f);
    L.ln2 = load_vec(*src_, p + "post_attention_layernorm.weight", 1.f);
  } else {
    L.ahc = load_hc(p + "attn_hyper_connection.", true);
    L.mhc = load_hc(p + "mlp_hyper_connection.", true);
    if (std::find(c_.ple_layers.begin(), c_.ple_layers.end(), l) != c_.ple_layers.end()) {
      if (!pool_) pool_ = std::make_unique<CpuPool>(8);
      L.ple = std::make_unique<Ple>();
      Ple& P = *L.ple;
      const std::string q = p + "ple.";
      P.key = load_lin(*src_, {q + "key_proj"}, dc);
      P.value = load_lin(*src_, {q + "value_proj"}, dc);
      P.nk = load_vec(*src_, q + "norm_key.weight", 1.f);
      P.nq = load_vec(*src_, q + "norm_query.weight", 1.f);
      P.nc = load_vec(*src_, q + "norm_conv.weight", 1.f);
      P.conv_w = load_vec(*src_, q + "conv1d.weight");
      P.table = std::make_unique<NgramTable>();
      P.table->load(*src_, c_, l, pool_.get());
    }
  }
  if (L.linear) {
    const std::string q = p + "linear_attn.";
    L.qkvz = load_lin(*src_, {q + "in_proj_qkv", q + "in_proj_z"}, dc);
    L.ab = load_lin(*src_, {q + "in_proj_a", q + "in_proj_b"}, WConv{WT::BF16});
    L.o = load_lin(*src_, {q + "out_proj"}, dc);
    L.conv_w = load_vec(*src_, q + "conv1d.weight");
    L.A_log = load_vec(*src_, q + "A_log");
    L.dt_bias = load_vec(*src_, q + "dt_bias");
    L.gnorm = load_vec(*src_, q + "norm.weight");
  } else {
    const std::string q = p + "self_attn.";
    L.qkv = load_lin(*src_, {q + "q_proj", q + "k_proj", q + "v_proj"}, dc);
    L.o = load_lin(*src_, {q + "o_proj"}, dc);
    L.qn = load_vec(*src_, q + "q_norm.weight", 1.f);
    L.kn = load_vec(*src_, q + "k_norm.weight", 1.f);
    if (c_.qsa()) {
      L.idx_qk = load_lin(*src_, {q + "indexer.index_qk_proj"}, dc);
      L.idx_qn = load_vec(*src_, q + "indexer.q_layernorm.weight", 1.f);
      L.idx_kn = load_vec(*src_, q + "indexer.k_layernorm.weight", 1.f);
    }
  }
  if (!c_.moe()) {
    L.gate_up = load_lin(*src_, {p + "mlp.gate_proj", p + "mlp.up_proj"}, dc, RowPlace{RowPlace::Swiglu});
    L.down = load_lin(*src_, {p + "mlp.down_proj"}, dc);
  } else {
    L.router = load_lin(*src_, {p + "mlp.gate"}, WConv{WT::BF16});
    L.sh_gate_up = load_lin(*src_, {p + "mlp.shared_expert.gate_proj", p + "mlp.shared_expert.up_proj"}, dc,
                            RowPlace{RowPlace::Swiglu});
    L.sh_down = load_lin(*src_, {p + "mlp.shared_expert.down_proj"}, dc);
    L.sh_gate = load_lin(*src_, {p + "mlp.shared_expert_gate"}, WConv{WT::BF16});
    pad_rows(L.sh_gate, 32);
  }
}

std::vector<Linear*> Model::layer_lins(Layer& L) {
  std::vector<Linear*> v;
  for (Linear* p : {&L.qkvz, &L.qkv, &L.o, &L.gate_up, &L.down, &L.sh_gate_up, &L.sh_down})
    if (p->w || p->wext) v.push_back(p);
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
  if (inj) h.di = load_lin(*src_, {p + "input_mix_weight_down", p + "block_inject_weight"}, dc);
  else h.di = load_lin(*src_, {p + "input_mix_weight_down"}, dc);
  pad_rows(h.di, 32);
  h.up = load_lin(*src_, {p + "input_mix_weight_up"}, dc);
  h.norm = load_vec(*src_, p + "hc_norm.weight", 1.f);
  h.inj = inj;
  return h;
}

std::string Model::desc() const {
  std::string s = strf("%s dense %s", arch_name(c_.arch), prec_desc(layers_[0].o, o_.dense).c_str());
  s += strf(", head %s", prec_desc(lm_head_, o_.head).c_str());
  if (moe_) s += ", " + moe_->desc();
  const sched::Lossy& l = sched::lossy();
  if (l.moe_bf16 || l.gdn_fp16) s += strf(", lossy%s%s", l.moe_bf16 ? " moe-bf16" : "", l.gdn_fp16 ? " gdn-fp16" : "");
  return s;
}

int Model::alloc_slot() {
  for (int s = 0; s < (int)slots_.size(); s++) {
    if (slots_[s].used) continue;
    slots_[s].used = true;
    slots_[s].len = 0;
    slots_[s].pages.clear();
    const int64_t C = c_.conv_dim();
    const size_t cb = (size_t)3 * C * 4, rb = (size_t)c_.lin_nv * c_.lin_dk * c_.lin_dv * 4;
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
  sl.len = 0;
}

void Model::page_unref(int p) {
  if (--page_ref_[p] == 0) free_pages_.push_back(p);
}

int Model::page_size() const { return kern::KV_PAGE; }

int Model::pages_needed(int s, int n) const {
  const Slot& sl = slots_[s];
  const int64_t want = (sl.len + n + kern::KV_PAGE - 1) / kern::KV_PAGE;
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

kern::KvPages Model::kv_layer(int attn_idx) const {
  kern::KvPages k;
  const size_t le = (size_t)npages_ * c_.kv_heads * kern::KV_PAGE * c_.head_dim;  // elements per layer pool
  k.k = const_cast<bf16_t*>(kpool_.as<bf16_t>()) + (size_t)attn_idx * le;
  k.v = const_cast<bf16_t*>(vpool_.as<bf16_t>()) + (size_t)attn_idx * le;
  k.ptab = d_ptab_.as<int>();
  k.maxp = maxp_;
  k.kv_heads = c_.kv_heads;
  return k;
}

// Batched-decode row counts in the skinny range (runtime/sched/gemm.h lin_skinny) run kern::gemm_skinny where it
// supports the linear
static bool use_skinny(kern::DT xt, kern::DT wt, int M, int N, int K, bool swiglu) {
  return sched::lin_skinny(kern::dt_bits(xt), M) && kern::skinny_supported(xt, wt, M, N, K, swiglu);
}

void Model::lin(const Linear& L, const QAct& qa, int M, void* out, int64_t ldo, kern::OutMode mode) {
  const bool sk = use_skinny(qa.xt, L.wt, M, L.N, L.K, false);
  if (sk || (M <= 8 && kern::gemv_supported(qa.xt, L.wt, M, L.K))) {
    kern::GemvA g;
    g.x = qa.x; g.ldx = qa.ld; g.xt = qa.xt; g.sx = qa.sx;
    g.w = L.wp(); g.ldw = L.wld(); g.wt = L.wt; g.sw = L.ws.as<float>();
    g.M = M; g.N = L.N; g.K = L.K;
    g.out = out; g.ldo = ldo; g.mode = mode;
    if (sk) kern::gemm_skinny(g, st_main(), sched::skinny_shape(g.xt, g.wt, M, g.N, g.K));
    else if (!rt::seg_gemv(g)) kern::gemv(g, st_main());
    return;
  }
  kern::GemmOut go;
  go.out = out; go.ldo = ldo; go.mode = mode;
  linear(L, qa, go);
}

void Model::lin_swiglu(const Linear& L, const QAct& qa, int M, bf16_t* out, int64_t ldo) {
  const bool sk = use_skinny(qa.xt, L.wt, M, L.N, L.K, true);
  if (sk || (M <= 8 && kern::gemv_supported(qa.xt, L.wt, M, L.K))) {
    kern::GemvA g;
    g.x = qa.x; g.ldx = qa.ld; g.xt = qa.xt; g.sx = qa.sx;
    g.w = L.wp(); g.ldw = L.wld(); g.wt = L.wt; g.sw = L.ws.as<float>();
    g.M = M; g.N = L.N; g.K = L.K;
    g.out = out; g.ldo = ldo; g.swiglu = true;
    if (sk) kern::gemm_skinny(g, st_main(), sched::skinny_shape(g.xt, g.wt, M, g.N, g.K));
    else if (!rt::seg_gemv(g)) kern::gemv(g, st_main());
    return;
  }
  if (ldo != L.N / 2) FAIL("lin_swiglu: ldo");
  linear_swiglu(L, qa, out, ldo, false);
}

// small bf16-weight linears (GDN a / b, router, shared-expert gate) on bf16 rows
static void lin_bf16(const Linear& L, const bf16_t* x, int64_t ldx, int M, void* out, int64_t ldo, kern::OutMode mode) {
  if (M <= 8 && kern::gemv_supported(WT::BF16, L.wt, M, L.K)) {
    kern::GemvA g;
    g.x = x; g.ldx = ldx; g.xt = WT::BF16;
    g.w = L.wp(); g.ldw = L.wld(); g.wt = L.wt; g.sw = L.ws.as<float>();
    g.M = M; g.N = L.N; g.K = L.K;
    g.out = out; g.ldo = ldo; g.mode = mode;
    if (!rt::seg_gemv(g)) kern::gemv(g, st_main());
    return;
  }
  kern::GemmOut go;
  go.out = out; go.ldo = ldo; go.mode = mode;
  linear_any(L, x, ldx, M, go);
}

void Model::mixer(const Layer& L, int l, const float* in, kern::Pro pro, const float* vec, float* out, kern::OutMode mode,
                  const Rows& R) {
  const int M = R.M, H = c_.hidden;
  const int S = (int)slots_.size();
  QAct qa;
  if (L.linear) {
    const int KD = c_.key_dim(), VD = c_.value_dim(), C = c_.conv_dim(), nv = c_.lin_nv;
    quant_act(qa, in, H, M, H, pro, vec, c_.eps, L.qkvz, act(o_.dense, L.qkvz), true);
    DBuf mz((size_t)M * (C + VD) * 2), ab((size_t)M * 2 * nv * 2), dout((size_t)M * VD * 2);
    lin(L.qkvz, qa, M, mz.get(), C + VD, kern::OutMode::StoreBF16);
    lin_bf16(L.ab, qa.xbp, qa.ldb, M, ab.get(), 2 * nv, kern::OutMode::StoreBF16);
    const int64_t cstride = int64_t(3) * C, rstride = (int64_t)nv * c_.lin_dk * c_.lin_dv;
    float* conv_l = conv_.as<float>() + (int64_t)L.lin_idx * S * cstride;
    float* rec_l = rec_.as<float>() + (int64_t)L.lin_idx * S * rstride;
    if (R.nd) {
      DBuf scr(kern::gdn_decode_scratch(R.nd, c_.lin_nk, nv, c_.lin_dk, c_.lin_dv));
      kern::GdnDecA g;
      g.mixed = mz.as<bf16_t>(); g.ldm = C + VD;
      g.ab = ab.as<bf16_t>(); g.ldab = 2 * nv;
      g.z = mz.as<bf16_t>() + C; g.ldz = C + VD;
      g.conv_w = L.conv_w.as<float>(); g.A_log = L.A_log.as<float>(); g.dt_bias = L.dt_bias.as<float>();
      g.norm_w = L.gnorm.as<float>();
      g.conv_state = conv_l; g.conv_stride = cstride;
      g.rec_state = rec_l; g.rec_stride = rstride;
      g.slot = R.d_slot.as<int>();
      g.M = R.nd; g.nk = c_.lin_nk; g.nv = nv; g.dk = c_.lin_dk; g.dv = c_.lin_dv; g.eps = c_.eps;
      g.gate_sigmoid = c_.gdn_gate_sigmoid;
      g.scratch = scr.as<float>();
      g.out = dout.as<bf16_t>(); g.ldo = VD;
      if (R.nd <= max_seqs()) g.sync = d_gdn_sync_.as<int>();
      rt::gdn_decode(g, st_main());
    }
    prof("gdn_proj");
    for (auto& sg : R.pre) {
      const int n = sg.n;
      DBuf dq((size_t)n * KD * 4), dk((size_t)n * KD * 4), dv((size_t)n * VD * 4), dqk((size_t)n * c_.lin_nk * 4),
          dg((size_t)n * nv * 2 * 4), dor((size_t)n * VD * 4);
      kern::DeltaArgs d;
      d.mixed = mz.as<bf16_t>() + (int64_t)sg.r0 * (C + VD); d.ldm = C + VD;
      d.ab = ab.as<bf16_t>() + (int64_t)sg.r0 * 2 * nv; d.ldab = 2 * nv;
      d.z = mz.as<bf16_t>() + (int64_t)sg.r0 * (C + VD) + C; d.ldz = C + VD;
      d.conv_w = L.conv_w.as<float>(); d.conv_state = conv_l + (int64_t)sg.slot * cstride;
      d.A_log = L.A_log.as<float>(); d.dt_bias = L.dt_bias.as<float>(); d.norm_w = L.gnorm.as<float>();
      d.state = rec_l + (int64_t)sg.slot * rstride;
      d.q = dq.as<float>(); d.k = dk.as<float>(); d.v = dv.as<float>(); d.qk = dqk.as<float>();
      d.gates = dg.as<float>(); d.o = dor.as<float>();
      d.out = dout.as<bf16_t>() + (int64_t)sg.r0 * VD; d.ldo = VD;
      d.M = n; d.nk = c_.lin_nk; d.nv = nv; d.dk = c_.lin_dk; d.dv = c_.lin_dv; d.eps = c_.eps;
      d.gate_sigmoid = c_.gdn_gate_sigmoid;
      d.chunked = !getenv("KORAT_GDN_SCAN");
      // 0 reference, 1 default, 2 the opt-in fp16 WMMA products (sched::lossy().gdn_fp16; env KORAT_GDN_CHUNK forces one)
      static const int gdn_chunk_env = getenv("KORAT_GDN_CHUNK") ? atoi(getenv("KORAT_GDN_CHUNK")) : -1;
      const int gdn_chunk = gdn_chunk_env >= 0 ? gdn_chunk_env : sched::lossy().gdn_fp16 ? 2 : 1;
      static const int gdn_prep = getenv("KORAT_GDN_PREP") ? atoi(getenv("KORAT_GDN_PREP")) : -1;    // 0 split, 1 row kernel
      d.chunk_impl = gdn_chunk;
      d.prep_impl = gdn_prep;
      // chunk-parallel pre-pass scratch: delta_rule then runs pre-pass + hand-allocated chunk loop (same bits);
      // KORAT_GDN_NOPRE=1: the single compiled chunk kernel (KORAT_GDN_NOASM=1: pre-pass + compiled chunk loop)
      static const bool gdn_nopre = getenv("KORAT_GDN_NOPRE") != nullptr;
      DBuf dpre;
      if (d.chunked && n >= 16 && !gdn_nopre) {
        dpre = DBuf(kern::delta_pre_bytes(n, nv));
        d.pre = dpre.as<float>();
      }
      kern::delta_rule(d, st_main());
    }
    prof("gdn_rule");
    QAct qo;
    quant_act(qo, dout.get(), VD, M, VD, kern::Pro::BF16, nullptr, 0.f, L.o, act(o_.dense, L.o));
    lin(L.o, qo, M, out, H, mode);
  } else {
    const int D = c_.head_dim, nq = c_.heads * D, nkv = c_.kv_heads * D, ld = 2 * nq + 2 * nkv;
    quant_act(qa, in, H, M, H, pro, vec, c_.eps, L.qkv, act(o_.dense, L.qkv));
    DBuf qkv((size_t)M * ld * 2), q((size_t)M * nq * 2), ob((size_t)M * nq * 2);
    lin(L.qkv, qa, M, qkv.get(), ld, kern::OutMode::StoreBF16);
    const int64_t kvts = nkv;
    const kern::KvPages kv = kv_layer(L.attn_idx);
    kern::QKVCacheA qc;
    qc.qkv = qkv.as<bf16_t>(); qc.ld = ld; qc.M = M; qc.heads = c_.heads; qc.kv_heads = c_.kv_heads; qc.D = D;
    qc.rot = c_.rot_dim; qc.qw = L.qn.as<float>(); qc.kw = L.kn.as<float>(); qc.eps = c_.eps; qc.cs = R.cs.as<float>();
    qc.slot = R.d_slot.as<int>(); qc.pos = R.d_pos.as<int>();
    qc.q_out = q.as<bf16_t>(); qc.ldq = nq; qc.kv = kv;
    kern::qkv_cache(qc, st_main());
    const float scale = 1.f / std::sqrt((float)D);
    static const bool gather_attn = getenv("KORAT_ATTN_GATHER") != nullptr;  // A/B: the generic flash kernel
    // the output gate inside the attention kernels (same bits as the separate pass, one launch less per layer);
    // QSA rewrites rows in a second pass and the gathered flash path has no gate: those keep the separate pass
    static const bool gate_sep = getenv("KORAT_ATTN_GATE_SEP") != nullptr;
    const bool fuse_gate = !gate_sep && !c_.qsa() && !gather_attn && kern::attn_prefill_supported(c_.heads, c_.kv_heads, D);
    const bf16_t* gsrc = qkv.as<bf16_t>() + D;  // gate of head h, row m: gsrc[m * ld + h * 2D + d]
    if (R.nd) {
      DBuf scr(rt::attn_decode_scratch(R.nd, c_.heads, R.max_dec_len, c_.kv_heads));
      kern::AttnDecA a;
      a.q = q.as<bf16_t>(); a.ldq = nq; a.kv = kv;
      a.slot = R.d_slot.as<int>(); a.len = R.d_len.as<int>();
      a.items = R.nd; a.heads = c_.heads; a.kv_heads = c_.kv_heads; a.max_len = R.max_dec_len; a.scale = scale;
      a.out = ob.as<bf16_t>(); a.ldo = nq; a.scratch = scr.as<float>();
      static const bool comb2 = getenv("KORAT_ATTN_DEC_COMB") != nullptr;  // A/B: separate merge kernel
      if (!comb2 && R.nd <= max_seqs()) a.sync = d_attn_sync_.as<int>();
      if (fuse_gate) a.gate = gsrc, a.ldg = ld, a.ghs = int64_t(2) * D;
      rt::attn_decode(a, st_main());
    }
    if (!gather_attn && kern::attn_prefill_supported(c_.heads, c_.kv_heads, D)) {
      for (auto& sg : R.pre) {
        kern::AttnPreA ap;
        ap.q = q.as<bf16_t>() + (int64_t)sg.r0 * nq; ap.ldq = nq;
        ap.kv = kv; ap.slot = sg.slot; ap.start = sg.start; ap.n = sg.n; ap.heads = c_.heads; ap.scale = scale;
        ap.out = ob.as<bf16_t>() + (int64_t)sg.r0 * nq; ap.ldo = nq;
        if (fuse_gate) ap.gate = gsrc + (int64_t)sg.r0 * ld, ap.ldg = ld, ap.ghs = int64_t(2) * D;
        rt::attn_prefill(ap, st_main());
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
      DBuf iq((size_t)M * ldqk * 2);
      QAct qi;
      quant_act(qi, in, H, M, H, pro, vec, c_.eps, L.idx_qk, act(o_.dense, L.idx_qk));
      lin(L.idx_qk, qi, M, iq.get(), ldqk, kern::OutMode::StoreBF16);
      std::vector<int> gs, gg, gst, gr0, tr, ts, tp;
      auto item = [&](int slot, int r0, int n, int start) {
        for (int p = start; p < start + n; p++) {
          if (p % ratio == ratio - 1) { gs.push_back(slot); gg.push_back(p / ratio); gst.push_back(start); gr0.push_back(r0); }
          if (p >= (start + n) / ratio * ratio) { tr.push_back(r0 + p - start); ts.push_back(slot); tp.push_back(p); }
        }
      };
      for (int m = 0; m < R.nd; m++) item(R.slot[m], m, 1, R.pos[m]);
      for (auto& sg : R.pre) item(sg.slot, sg.r0, sg.n, sg.start);
      const int64_t kcs = (cap_ / ratio) * ID, tls = (int64_t)ratio * ID;
      float* kc = qsa_kc_.as<float>() + (int64_t)L.attn_idx * S * kcs;
      float* tl = qsa_tail_.as<float>() + (int64_t)L.attn_idx * S * tls;
      DBuf d1 = upload(gs), d2 = upload(gg), d3 = upload(gst), d4 = upload(gr0), d5 = upload(tr), d6 = upload(ts), d7 = upload(tp);
      kern::QsaKeyA ka;
      ka.qk = iq.as<bf16_t>(); ka.ldqk = ldqk; ka.nh = nh; ka.D = ID; ka.rot = c_.rot_dim;
      ka.kw = L.idx_kn.as<float>(); ka.eps = c_.eps; ka.inv_freq = d_inv_freq_.as<float>();
      ka.kc = kc; ka.kc_stride = kcs; ka.tail = tl; ka.tail_stride = tls;
      ka.g_slot = d1.as<int>(); ka.g_idx = d2.as<int>(); ka.g_start = d3.as<int>(); ka.g_r0 = d4.as<int>(); ka.ng = (int)gs.size();
      ka.t_row = d5.as<int>(); ka.t_slot = d6.as<int>(); ka.t_pos = d7.as<int>(); ka.nt = (int)tr.size();
      kern::qsa_keys(ka, st_main());
      // rows that select
      const int bg = c_.idx_budget / ratio;
      std::vector<int> sr, ss, sp;
      int mg = 0;
      for (int m = 0; m < M; m++)
        if ((R.pos[m] + 1) / ratio > bg) {
          sr.push_back(m); ss.push_back(R.slot[m]); sp.push_back(R.pos[m]);
          mg = std::max(mg, (R.pos[m] + 1) / ratio);
        }
      if (!sr.empty()) {
        const int Rs = (int)sr.size();
        const int64_t ild = (int64_t)bg * ratio + ratio;
        DBuf e1 = upload(sr), e2 = upload(ss), e3 = upload(sp);
        DBuf qn((size_t)Rs * nh * ID * 4), scr((size_t)Rs * mg * 4), idx((size_t)Rs * ild * 4), cnt((size_t)Rs * 4);
        kern::QsaSelA sa;
        sa.qk = iq.as<bf16_t>(); sa.ldqk = ldqk; sa.nh = nh; sa.D = ID; sa.rot = c_.rot_dim;
        sa.qw = L.idx_qn.as<float>(); sa.eps = c_.eps; sa.inv_freq = d_inv_freq_.as<float>();
        sa.kc = kc; sa.kc_stride = kcs;
        sa.row = e1.as<int>(); sa.slot = e2.as<int>(); sa.pos = e3.as<int>();
        sa.R = Rs; sa.max_groups = mg; sa.budget_groups = bg;
        sa.qn = qn.as<float>(); sa.scores = scr.as<float>(); sa.idx = idx.as<int>(); sa.idx_ld = ild; sa.cnt = cnt.as<int>();
        kern::qsa_select(sa, st_main());
        DBuf ascr(rt::attn_decode_scratch(Rs, c_.heads, (int)ild, c_.kv_heads));
        kern::AttnDecA a;
        a.q = q.as<bf16_t>(); a.ldq = nq; a.kv = kv;
        a.slot = e2.as<int>(); a.len = cnt.as<int>();
        a.items = Rs; a.heads = c_.heads; a.kv_heads = c_.kv_heads; a.max_len = (int)ild; a.scale = scale;
        a.out = ob.as<bf16_t>(); a.ldo = nq; a.scratch = ascr.as<float>();
        a.kv_idx = idx.as<int>(); a.kv_ld = ild; a.qrow = e1.as<int>();
        rt::attn_decode(a, st_main());
      }
    }
    if (!fuse_gate) kern::sigmoid_gate(ob.as<bf16_t>(), nq, qkv.as<bf16_t>() + D, ld, 2 * D, M, c_.heads, D, st_main());
    QAct qo;
    quant_act(qo, ob.get(), nq, M, nq, kern::Pro::BF16, nullptr, 0.f, L.o, act(o_.dense, L.o));
    lin(L.o, qo, M, out, H, mode);
  }
}

void Model::ffn(const Layer& L, int l, const float* in, kern::Pro pro, const float* vec, float* out, const Rows& R) {
  const int M = R.M, H = c_.hidden;
  if (!c_.moe()) {
    QAct qa;
    quant_act(qa, in, H, M, H, pro, vec, c_.eps, L.gate_up, act(o_.dense, L.gate_up));
    DBuf h((size_t)M * c_.ffn * 2);
    lin_swiglu(L.gate_up, qa, M, h.as<bf16_t>(), c_.ffn);
    QAct qd;
    quant_act(qd, h.get(), c_.ffn, M, c_.ffn, kern::Pro::BF16, nullptr, 0.f, L.down, act(o_.dense, L.down));
    lin(L.down, qd, M, out, H, kern::OutMode::AddF32);
    return;
  }
  // MoE: shared expert + routed experts on the normed rows
  QAct qa;
  quant_act(qa, in, H, M, H, pro, vec, c_.eps, L.sh_gate_up, act(o_.dense, L.sh_gate_up), true);
  const bf16_t* xn = qa.xbp;  // normed bf16 rows
  const int64_t ldn = qa.ldb;
  DBuf logits((size_t)M * c_.experts * 4), sg((size_t)M * L.sh_gate.N * 4);
  lin_bf16(L.router, xn, ldn, M, logits.get(), c_.experts, kern::OutMode::StoreF32);
  lin_bf16(L.sh_gate, xn, ldn, M, sg.get(), L.sh_gate.N, kern::OutMode::StoreF32);
  // routed experts (adds into out); the next layer's router on the same rows predicts its experts (NVMe reads ahead)
  DBuf lnext;
  if (moe_->prefetching() && l + 1 < c_.layers && M <= 16) {
    lnext = DBuf((size_t)M * c_.experts * 4);
    lin_bf16(layers_[l + 1].router, xn, ldn, M, lnext.get(), c_.experts, kern::OutMode::StoreF32);
  }
  prof("moe_router");
  moe_->forward(l, xn, ldn, logits.as<float>(), M, out, H, lnext ? lnext.as<float>() : nullptr);
  prof("moe_experts");
  // shared expert
  DBuf h((size_t)M * c_.shared_ffn * 2), so((size_t)M * H * 4);
  lin_swiglu(L.sh_gate_up, qa, M, h.as<bf16_t>(), c_.shared_ffn);
  QAct qd;
  quant_act(qd, h.get(), c_.shared_ffn, M, c_.shared_ffn, kern::Pro::BF16, nullptr, 0.f, L.sh_down, act(o_.dense, L.sh_down));
  lin(L.sh_down, qd, M, so.get(), H, kern::OutMode::StoreF32);
  kern::add_sigmoid_scaled(so.as<float>(), H, sg.as<float>(), L.sh_gate.N, M, H, out, H, st_main());
}

void Model::hc_in(const Hc& hc, const float* x, int M, float* mixed, float* inj) {
  const int S = c_.hc, H = c_.hidden, R = c_.hc_rank;
  const bool a16 = kern::dt_bits(act(o_.dense, hc.di)) == 16 && kern::dt_bits(act(o_.dense, hc.up)) == 16;
  if (a16 && !hc.di.group && !hc.up.group && !getenv("KORAT_HC_UNFUSED") &&
      kern::hc_fused_supported(hc.di.wt, hc.up.wt, M, S, H, R)) {
    DBuf d((size_t)M * hc.di.N * 4), rs((size_t)M * S * 4);
    kern::HcFusedA f;
    f.x = x; f.M = M; f.S = S; f.H = H; f.wn = hc.norm.as<float>(); f.eps = c_.eps;
    f.wd = hc.di.wp(); f.wtd = hc.di.wt; f.swd = hc.di.ws.as<float>(); f.Nd = hc.di.N;
    f.wu = hc.up.wp(); f.wtu = hc.up.wt; f.swu = hc.up.ws.as<float>(); f.R = R;
    f.d = d.as<float>(); f.rs = rs.as<float>(); f.mixed = mixed; f.inj = hc.inj ? inj : nullptr;
    kern::hc_down(f, st_main());
    kern::hc_up_mix(f, st_main());
    return;
  }
  DBuf nb((size_t)M * S * H * 2), rs((size_t)M * S * 4), d((size_t)M * hc.di.N * 4), a((size_t)M * R * 2),
      u((size_t)M * S * H * 4);
  static const bool ph = getenv("KORAT_PROFILE_HC") != nullptr;
  hipEvent_t ev[6];
  if (ph) for (auto& e : ev) HIP_CHECK(hipEventCreate(&e));
  if (ph) HIP_CHECK(hipEventRecord(ev[0], st_main()));
  kern::hc_norm(x, M, S, H, hc.norm.as<float>(), c_.eps, nb.as<bf16_t>(), rs.as<float>(), st_main());
  if (ph) HIP_CHECK(hipEventRecord(ev[1], st_main()));
  QAct q1;
  quant_act(q1, nb.get(), S * H, M, S * H, kern::Pro::BF16, nullptr, 0.f, hc.di, act(o_.dense, hc.di));
  lin(hc.di, q1, M, d.get(), hc.di.N, kern::OutMode::StoreF32);
  if (ph) HIP_CHECK(hipEventRecord(ev[2], st_main()));
  kern::hc_act(d.as<float>(), hc.di.N, M, R, S, a.as<bf16_t>(), hc.inj ? inj : nullptr, st_main());
  if (ph) HIP_CHECK(hipEventRecord(ev[3], st_main()));
  QAct q2;
  quant_act(q2, a.get(), R, M, R, kern::Pro::BF16, nullptr, 0.f, hc.up, act(o_.dense, hc.up));
  lin(hc.up, q2, M, u.get(), S * H, kern::OutMode::StoreF32);
  if (ph) HIP_CHECK(hipEventRecord(ev[4], st_main()));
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
  kern::ple_gate(a, st_main());
  kern::ple_conv(a, st_main());
  std::vector<int> ss, sr, sn;
  for (int m = 0; m < R.nd; m++) { ss.push_back(R.slot[m]); sr.push_back(m); sn.push_back(1); }
  for (auto& g : R.pre) { ss.push_back(g.slot); sr.push_back(g.r0); sn.push_back(g.n); }
  DBuf d1 = upload(ss), d2 = upload(sr), d3 = upload(sn);
  kern::ple_state(a, d1.as<int>(), d2.as<int>(), d3.as<int>(), (int)ss.size(), st_main());
}

std::vector<float> Model::forward(const std::vector<Item>& items) { return forward_impl(items, 0, nullptr); }

std::vector<Model::Cand> Model::forward_topk(const std::vector<Item>& items, int K) {
  std::vector<Cand> c;
  forward_impl(items, K, &c);
  return c;
}

std::vector<float> Model::forward_impl(const std::vector<Item>& items, int K, std::vector<Cand>* cands) {
  const int H = c_.hidden;
  if (prof_on_) prof_t_.reset();  // "host" counts this pass only, not the caller's time since the last pass
  // decode items first (their rows form [0, nd)), then prefill chunks
  std::vector<int> order;
  for (int i = 0; i < (int)items.size(); i++)
    if (items[i].tokens.size() == 1) order.push_back(i);
  const int ndec = (int)order.size();
  for (int i = 0; i < (int)items.size(); i++)
    if (items[i].tokens.size() > 1) order.push_back(i);
  Rows R;
  std::vector<int> item_r0(items.size());
  std::vector<int> lens, his;
  for (int k = 0; k < (int)order.size(); k++) {
    const Item& it = items[order[k]];
    if (it.slot < 0 || it.slot >= (int)slots_.size() || !slots_[it.slot].used) FAIL("bad slot %d", it.slot);
    if (it.tokens.empty()) FAIL("empty item");
    const int start = slots_[it.slot].len, n = (int)it.tokens.size();
    if (start + n > cap_) FAIL("sequence too long (%d + %d > %" PRId64 ")", start, n, cap_);
    if (npages_) take_pages(it.slot, n);
    item_r0[order[k]] = R.M;
    if (k >= ndec) R.pre.push_back({it.slot, R.M, n, start});
    for (int i = 0; i < n; i++) {
      R.tok.push_back(it.tokens[i]);
      R.pos.push_back(start + i);
      R.slot.push_back(it.slot);
      his.push_back(start + i + 1);
    }
    if (k < ndec) {
      lens.push_back(start + 1);
      R.max_dec_len = std::max(R.max_dec_len, start + 1);
    }
    R.M += n;
  }
  R.nd = ndec;
  const int M = R.M;
  if (!dirty_idx_.empty()) {  // new pages into the device page table
    DBuf di = upload(dirty_idx_), dv = upload(dirty_val_);
    kern::scatter_i32(d_ptab_.as<int>(), di.as<int>(), dv.as<int>(), (int)dirty_idx_.size(), st_main());
    dirty_idx_.clear();
    dirty_val_.clear();
  }
  R.d_slot = upload(R.slot);
  R.d_pos = upload(R.pos);
  R.d_hi = upload(his);
  {
    std::vector<int> r0(R.M);
    for (int k = 0; k < (int)order.size(); k++)
      for (int i = 0; i < (int)items[order[k]].tokens.size(); i++) r0[item_r0[order[k]] + i] = item_r0[order[k]];
    R.d_r0 = upload(r0);
  }

  if (ndec) R.d_len = upload(lens);
  {
    const int half = c_.rot_dim / 2;
    std::vector<float> cs((size_t)M * half * 2);
    for (int m = 0; m < M; m++)
      for (int i = 0; i < half; i++) {
        const float ang = (float)R.pos[m] * inv_freq_[i];
        cs[((size_t)m * half + i) * 2] = (float)std::cos((double)ang);
        cs[((size_t)m * half + i) * 2 + 1] = (float)std::sin((double)ang);
      }
    R.cs = upload(cs);
  }
  prof("host");
  // embeddings
  std::vector<bf16_t> e((size_t)M * H);
  for (int m = 0; m < M; m++) {
    const int t = R.tok[m];
    if (t < 0 || t >= c_.vocab) FAIL("token %d out of range", t);
    if (emb_i8_) {
      const int8_t* r = (const int8_t*)emb_ + (size_t)t * H;
      std::vector<float> v(H);
      for (int k = 0; k < H; k++) v[k] = r[k] * emb_scale_[t];
      if (emb_group_) hadamard_inplace(v.data(), H, emb_group_);
      for (int k = 0; k < H; k++) e[(size_t)m * H + k] = f2bf(v[k]);
    } else {
      memcpy(&e[(size_t)m * H], emb_ + (size_t)t * H * 2, (size_t)H * 2);
    }
  }
  // n-gram embedding reads start now and overlap the first layers
  for (auto& L : layers_)
    if (L.ple) {
      const int nh = L.ple->table->heads();
      std::vector<int64_t> ids((size_t)M * nh);
      for (int m = 0; m < M; m++) L.ple->table->ids(&R.tok[m], 1, L.ple->ctx[R.slot[m]], ids.data() + (size_t)m * nh);
      L.ple->fetch = L.ple->table->begin(ids.data(), M * nh);
    }
  prof("host_emb");
  DBuf eb = upload(e);
  DBuf x((size_t)M * c_.width() * 4);
  rt::bf16_rows_to_f32(eb.as<bf16_t>(), M, H, c_.hc ? c_.hc : 1, x.as<float>(), st_main());
  DBuf fin;  // rows the head reads: the residual (Qwen3.5) or the mixed streams (Qwen4)
  std::optional<rt::SegScope> seg;
  if (c_.qwen4()) {
    const int S = c_.hc;
    DBuf mixed((size_t)M * H * 4), ot((size_t)M * H * 4), inj((size_t)M * S * 4);
    for (int l = 0; l < c_.layers; l++) {
      Layer& L = layers_[l];
      stack_.acquire(l);
      prof("embed+other");
      if (L.ple) { ple(L, x.as<float>(), R); prof("ple"); }
      const char* dd = l == 0 ? getenv("KORAT_LLM_DUMP_DIR") : nullptr;
      auto dump = [&](const char* n, const DBuf& b, size_t cnt) {
        if (!dd) return;
        auto h = download<float>(b.get(), cnt);
        FILE* f = fopen(strf("%s/%s.f32", dd, n).c_str(), "wb");
        fwrite(h.data(), 4, h.size(), f);
        fclose(f);
      };
      hc_in(L.ahc, x.as<float>(), M, mixed.as<float>(), inj.as<float>());
      prof("hc");
      dump("a_mixed", mixed, (size_t)M * H);
      dump("a_inj", inj, (size_t)M * S);
      mixer(L, l, mixed.as<float>(), kern::Pro::F32, nullptr, ot.as<float>(), kern::OutMode::StoreF32, R);
      prof(L.linear ? "gdn" : "attn");
      dump("a_out", ot, (size_t)M * H);
      kern::hc_inject(x.as<float>(), ot.as<float>(), inj.as<float>(), M, S, H, st_main());
      hc_in(L.mhc, x.as<float>(), M, mixed.as<float>(), inj.as<float>());
      prof("hc");
      dump("m_mixed", mixed, (size_t)M * H);
      dump("m_inj", inj, (size_t)M * S);
      HIP_CHECK(hipMemsetAsync(ot.get(), 0, ot.size(), st_main()));
      ffn(L, l, mixed.as<float>(), kern::Pro::F32, nullptr, ot.as<float>(), R);
      dump("m_out", ot, (size_t)M * H);
      kern::hc_inject(x.as<float>(), ot.as<float>(), inj.as<float>(), M, S, H, st_main());
      prof("ffn");
      stack_.release(l);
    }
    if (const char* d = getenv("KORAT_LLM_DUMP")) {
      auto hx = download<float>(x.get(), (size_t)M * c_.width());
      FILE* f = fopen(d, "wb");
      fwrite(hx.data(), 4, hx.size(), f);
      fclose(f);
    }
    hc_in(mixer_, x.as<float>(), M, mixed.as<float>(), nullptr);
    fin = std::move(mixed);
  } else {
    // one-row decode passes: the layers' GEMVs (with the norm / rotation that feeds them as their prologue) run as
    // persistent segments between the GDN / attention steps (runtime/seg.h), through the LM head
    seg.emplace(M == 1 && R.nd == 1 && !c_.moe());
    for (int l = 0; l < c_.layers; l++) {
      Layer& L = layers_[l];
      stack_.acquire(l);  // a streamed layer's weights in their VRAM slot (no-op when resident)
      prof("embed+other");
      mixer(L, l, x.as<float>(), kern::Pro::RMSNormW, L.ln1.as<float>(), x.as<float>(), kern::OutMode::AddF32, R);
      prof(L.linear ? "gdn" : "attn");
      ffn(L, l, x.as<float>(), kern::Pro::RMSNormW, L.ln2.as<float>(), x.as<float>(), R);
      prof("ffn");
      stack_.release(l);
    }
    if (const char* d = getenv("KORAT_LLM_DUMP")) {
      auto hx = download<float>(x.get(), (size_t)M * c_.width());
      FILE* f = fopen(d, "wb");
      fwrite(hx.data(), 4, hx.size(), f);
      fclose(f);
    }
    fin = std::move(x);
  }
  // logits rows
  std::vector<int> lrows;
  for (int i = 0; i < (int)items.size(); i++) {
    const int n = (int)items[i].tokens.size();
    if (items[i].logits == 1) lrows.push_back(item_r0[i] + n - 1);
    else if (items[i].logits == 2)
      for (int r = 0; r < n; r++) lrows.push_back(item_r0[i] + r);
  }
  std::vector<float> out;
  if (!lrows.empty()) {
    const int Rn = (int)lrows.size();
    DBuf idx = upload(lrows), xl((size_t)Rn * H * 4), lg((size_t)Rn * c_.vocab * 4);
    kern::gather_rows(fin.get(), xl.get(), idx.as<int>(), Rn, (int64_t)H * 4, st_main());
    QAct qa;
    quant_act(qa, xl.get(), H, Rn, H, final_norm_ ? kern::Pro::RMSNormW : kern::Pro::F32,
              final_norm_ ? final_norm_.as<float>() : nullptr, c_.eps, lm_head_, act(o_.head, lm_head_));
    lin(lm_head_, qa, Rn, lg.get(), c_.vocab, kern::OutMode::StoreF32);
    if (!cands) {
      out = download<float>(lg.get(), (size_t)Rn * c_.vocab);
    } else {
      // penalties of each item's logits rows, then the K best candidates per row
      std::vector<int> pr, pt;
      std::vector<float> pa, pb, pc;
      int row = 0;
      for (const Item& it : items) {
        const int nrow = it.logits == 1 ? 1 : it.logits == 2 ? (int)it.tokens.size() : 0;
        for (int r = 0; r < nrow; r++)
          for (size_t j = 0; j < it.pen_tok.size(); j++) {
            pr.push_back(row + r); pt.push_back(it.pen_tok[j]);
            pa.push_back(it.pen_a[j]); pb.push_back(it.pen_b[j]); pc.push_back(it.pen_c[j]);
          }
        row += nrow;
      }
      if (!pr.empty()) {
        DBuf d1 = upload(pr), d2 = upload(pt), d3 = upload(pa), d4 = upload(pb), d5 = upload(pc);
        kern::logit_penalties(lg.as<float>(), c_.vocab, d1.as<int>(), d2.as<int>(), d3.as<float>(), d4.as<float>(),
                              d5.as<float>(), (int)pr.size(), st_main());
      }
      DBuf tv((size_t)Rn * K * 4), ti((size_t)Rn * K * 4);
      const size_t tsb = kern::topk_scratch_bytes(Rn, c_.vocab);
      DBuf ts(tsb ? tsb : 4);
      kern::topk_rows(lg.as<float>(), c_.vocab, Rn, c_.vocab, K, tv.as<float>(), ti.as<int>(), tsb ? ts.get() : nullptr,
                      st_main());
      auto hv = download<float>(tv.get(), (size_t)Rn * K);
      auto hi = download<int>(ti.get(), (size_t)Rn * K);
      static const bool tk_check = getenv("KORAT_TOPK_CHECK") != nullptr;
      if (tk_check) {  // debug: the one-block kernel on the same rows must give the same bits
        static int64_t calls = 0, rows = 0, bad = 0;
        DBuf rv((size_t)Rn * K * 4), ri((size_t)Rn * K * 4);
        kern::topk_rows_ref(lg.as<float>(), c_.vocab, Rn, c_.vocab, K, rv.as<float>(), ri.as<int>(), st_main());
        auto gv = download<float>(rv.get(), (size_t)Rn * K);
        auto gi = download<int>(ri.get(), (size_t)Rn * K);
        for (int r = 0; r < Rn; r++)
          bad += memcmp(gv.data() + (size_t)r * K, hv.data() + (size_t)r * K, (size_t)K * 4) ||
                 memcmp(gi.data() + (size_t)r * K, hi.data() + (size_t)r * K, (size_t)K * 4);
        rows += Rn;
        if (++calls % 64 == 0) LOGI("topk check: %" PRId64 " calls, %" PRId64 " rows, %" PRId64 " rows differ", calls, rows, bad);
      }
      cands->resize(Rn);
      for (int r = 0; r < Rn; r++) {
        (*cands)[r].val.assign(hv.begin() + (size_t)r * K, hv.begin() + (size_t)(r + 1) * K);
        (*cands)[r].idx.assign(hi.begin() + (size_t)r * K, hi.begin() + (size_t)(r + 1) * K);
      }
    }
    prof("head");
  } else {
    sync();
  }
  for (auto& it : items) slots_[it.slot].len += (int)it.tokens.size();
  return out;
}

}  // namespace korat::llm
