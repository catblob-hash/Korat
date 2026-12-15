// Weight containers shared by the models: linear layers in any weight format (bf16 / fp16 / int8 / fp8 /
// int4, optionally Hadamard-rotated) with optional LoRA, and convolutions.
#pragma once
#include <optional>
#include <string>
#include <vector>
#include "core/safetensors.h"
#include "arch/kernels.h"
#include "runtime/datapath/stack.h"

namespace korat {

using WT = kern::DT;  // GEMM element type (weights and activations)

// Activation (GEMM compute) type used by a layer with weights `w` when `req` is requested.
// 16-bit weights compute in their own type; int8 / fp8 weights take bf16, fp16 or their own type
// (requests for another quantised type fall back to it); int4 weights take any type.
// GGUF block-quantised weights (GG, arch/gguf.h) take bf16 (also the default), fp16, int8 or int4 (per 32 columns);
// fp8 falls back to int8 and nvfp4 / mxfp4 to int4 (integer weight codes: no exact fp8 / fp4 product).
WT act_for(WT w, WT req);

// Activation prepared for a GEMM: quantised (+ per-row scale) or 16-bit, Hadamard-rotated when the
// weights are; plus an optional un-rotated bf16 copy of the input for LoRA.
struct QAct {
  DBuf q, s, xr, xb;
  const void* x = nullptr;  // GEMM input
  WT xt = WT::BF16;
  const float* sx = nullptr;
  int64_t ld = 0;              // elements
  const bf16_t* xbp = nullptr;
  int64_t ldb = 0;
  int M = 0, K = 0;
  // GGUF int8 / int4 activations: sx = scale per 32 columns [M][ld / 32], hx = scale * code sum per 16 [M][ld / 16]
  DBuf h;
  const float* hx = nullptr;
};

struct LoraPart {
  DBuf a, b;  // A [R, K] bf16, B [N, R] bf16 (alpha / rank folded into B; strength too unless `slot` is set)
  int r = 0;
  // per-request strengths: the LoRA slot of every rank column (-1 = zero padding); the strengths come from the
  // current LoraRun at run time. Empty: strength folded into B (one fixed LoRA set).
  std::vector<int> slot;
  DBuf dslot;  // device copy of `slot` (int)
};

// Per-request LoRA strengths of the rows of one forward pass (several requests batched along M): row m belongs to
// segment row_seg[m], whose strength of LoRA slot s is scale[seg * nslots + s]. Set for the duration of a pass with
// LoraRun::Use; runtime branches with slots read it (and are skipped when no row uses any of their LoRAs).
struct LoraRun {
  int nslots = 0, nseg = 0;
  std::vector<float> scale;  // [nseg][nslots]
  std::vector<int> row_seg;  // [M]
  DBuf d_scale, d_row_seg;
  // rows [r0, r0 + n) belong to a segment with these slot strengths
  void add(int r0, int n, const std::vector<float>& strengths);
  void upload_all();
  bool any(const LoraPart& p) const;  // some row uses a LoRA of this part
  bool row_uses(const LoraPart& p, int row) const;  // this row's request uses a LoRA of this part
  struct Use {
    explicit Use(const LoraRun* r);
    ~Use();
    const LoraRun* prev;
  };
};
const LoraRun* lora_run();  // current (thread)

// One model's GGUF throughput-path threshold: the activation rows from which a 16-bit call of its block-quantised
// linears takes dequant16 + the dense GEMM instead of the fused GGUF GEMM. It depends on the GPU and on the model
// (its types' decode cost, its shapes), so it is measured on the GPU when the model loads (gg_calibrate). The two
// paths give the same bits, so the threshold only changes speed.
struct GgTune {
  int dense_min = 0;  // 0: not measured, sched::gg_dense_min()
};
// GGUF linears loaded on this thread while a scope is alive share its tune (one per model; nested scopes: innermost)
struct GgTuneScope {
  explicit GgTuneScope(std::shared_ptr<GgTune> t = nullptr);
  ~GgTuneScope();
  GgTuneScope(const GgTuneScope&) = delete;
  GgTuneScope& operator=(const GgTuneScope&) = delete;
  std::shared_ptr<GgTune> tune;
  GgTuneScope* prev;
};

struct Linear {
  int N = 0, K = 0;
  WT wt = WT::BF16;  // weight storage type
  int group = 0;     // Hadamard group the weights are rotated with (activations must match; 0 = none)
  DBuf w, ws, bias;  // ws: per-output-channel scale of quantised weights; bias fp32
  const void* wext = nullptr;  // weights living elsewhere (streamed block slot) when `w` is empty
  int64_t ldw = 0;                // weight row stride in elements when the rows are padded (0: K, packed)
  int qbs = 0;                 // NF4: elements per absmax (ws holds [N][K / qbs] fp32 absmax values)
  std::vector<LoraPart> loras;
  // GGUF block-quantised weights (wt GG): the stacked parts, each in its own ggml type, rows [n0, n0 + n) of the
  // output at byte offset `off` of the weights, rb bytes (16-byte aligned) apart
  struct GgPart {
    int type = 0, n0 = 0, n = 0;
    size_t off = 0;
    int64_t rb = 0;
  };
  std::vector<GgPart> gg;
  bool glu_split = false;  // GG gate / up pair: [gate; up] stacked (the SwiGLU / GLU runs kern::gg::glu)
  bool gg_pad = false;     // GG: the dense copy of the throughput path pads power-of-two rows (RowPlace::pad)
  std::shared_ptr<const GgTune> gg_tune;  // GG: its model's threshold (the GgTuneScope it was loaded in)

  const void* wp() const { return w ? w.get() : wext; }
  int64_t wld() const { return ldw ? ldw : K; }
  bool has_lora() const { return !loras.empty(); }  // runtime LoRA branch attached
  bool lora_active() const;  // attached and used by some row of the current LoraRun
  bool quantized() const { return kern::dt_quantized(wt); }
  int64_t row_bytes() const { return (int64_t)K * kern::dt_bits(wt) / 8; }
  size_t bytes() const { return w.size() + ws.size() + bias.size(); }
};

// Storage of 16-bit / fp32 checkpoint weights on the GPU. Quantised checkpoint weights keep their format.
struct WConv {
  WT to = WT::BF16;
  bool rotate = true;  // Hadamard-rotate rows before int8 / int4 quantisation (ComfyUI convrot recipe)
  bool operator==(const WConv&) const = default;
};
std::string wconv_name(const WConv& c);

// Precision of one pipeline stage (text encoder, vision tower, DiT, VAE, PE) as the user chose it. The engine runs
// exactly this; speed work never changes it.
//  w: storage of the stage's 16-bit checkpoint weights (converted at load); unset = follow `a` when that is set,
//     else the stage's keep type (see conv). Quantised checkpoint weights always keep their format.
//  a: GEMM activation (compute) type; unset = the type the weights are stored in (the checkpoint's own WxAx).
//     Combinations without hardware support fall back per act_for.
struct StagePrec {
  std::optional<WT> w, a;
  bool attn8 = false;  // DiT: int8 Q.K attention
  // `keep`: storage of 16-bit weights when neither w nor a is set
  WConv conv(WT keep = WT::BF16) const { return WConv{w ? *w : (a ? *a : keep)}; }
  WT act(WT weights) const { return act_for(weights, a ? *a : weights); }  // activation used with these weights
  bool operator==(const StagePrec&) const = default;
};
// "W int8+rot / A bf16" for logs and the job's timings
std::string prec_desc(const Linear& l, const StagePrec& p);

// Placement of a loaded weight's rows (the parts stacked in order): source row r goes to row map[r]; Swiglu
// re-interleaves [gate; up] rows as [16 gate | 16 up] groups for the fused SwiGLU / GLU epilogue (SwigluUpFirst:
// [up; gate], MOSS-Image's [hidden; gate]); pad adds 128 bytes after rows that are a multiple of 4 KiB:
// power-of-two row strides make the GEMM tiles' rows collide in the caches / memory channels (MOSS-Image ffn_down,
// K = 8192: bf16 88 -> 128 TFLOPS); activations prepared for a padded layer get the same padding (act_ld).
struct RowPlace {
  enum Kind { Keep, Swiglu, SwigluUpFirst } kind = Keep;
  std::shared_ptr<const std::vector<int>> map;
  bool pad = false;
};
// Device bytes of a tensor loaded in its checkpoint's format: its size, except GGUF block-quantised linears the fused
// kernels can't run (dequantised to 16 bits). VRAM planning.
size_t stored_gpu_bytes(const TInfo& t);
// Tests: 1 loads every GGUF block-quantised linear through the dequantised 16-bit fallback, 2 those of transformer
// blocks only, 3 those whose names contain env KORAT_GGUF_DEQUANT_ONLY, 0 none (default: env KORAT_GGUF_DEQUANT)
void set_gguf_dequant(int mode);
void set_gguf_dense(int mode);  // tests: path of 16-bit GGUF GEMMs, -1 env KORAT_GGUF_FUSED_GEMM, 0 threshold, 1 fused, 2 dense
// Measure `t` (a model's GGUF throughput-path threshold) on this GPU: the fused GGUF GEMM against dequant16 + the
// dense GEMM over `probe`, the device-resident GGUF linears of one representative block / a few layers, as the
// model calls them (gate / up pairs as the SwiGLU, the rest as plain projections) with bf16 activations, on a grid
// of row counts. No GGUF linear resident in `probe`: left unmeasured (the device default). Measured once per GPU,
// model file (`path`, its size and time; `part` names a separately tuned part of it) and engine binary: kept in
// $XDG_CACHE_HOME/korat/gguf_dense_min.tsv (~/.cache). Env KORAT_GGUF_DENSE_MIN=n fixes every model's threshold.
void gg_calibrate(GgTune& t, const std::vector<const Linear*>& probe, const std::string& path,
                  const std::string& part = "");

// the placement of a row gather: row i of the result is source row idx[i]
RowPlace place_gather(const std::vector<int>& idx);
// Row of the loaded gate / up pair `lin` (placed with `kind`) that stacked source row r lands on (sources: Swiglu
// [gate; up], SwigluUpFirst [up; gate]): the [16 gate | 16 up] interleave, or [gate; up] halves for GGUF weights
// (wt GG). For LoRA B rows.
int glu_row(const Linear& lin, RowPlace::Kind kind, int r);

// Load the linears `prefixes` (sharing the input, stacked along N, rows placed by `place`) in any supported format:
//   16-bit / fp32 `.weight` (converted per `conv`), ComfyUI int8_tensorwise (+convrot) and convrot_w4a4
//   (`.comfy_quant` or `_quantization_metadata`), fp8 e4m3fn `.weight` with `.weight_scale` / `.scale_weight`
//   (scalar or per row), torchao `._weight_qdata` / `._weight_scale` (fp8 or int8), asym_w4a8 / w6a8 int8 codes,
//   bitsandbytes Linear4bit nf4 (`.weight.quant_state.bitsandbytes__nf4`, fp32 absmax: kept as NF4, dequantised to
//   16 bits for each GEMM, bit-identical to bnb's dequantize_4bit).
// Weights kept in the checkpoint's format are read from the file straight into their final place (the placement
// rides on the copy engine; asynchronous inside an UploadBatch: don't use them before it is waited for); converted
// ones go through the GPU. `host`: put the weight matrix there (placed_bytes of pinned host memory) instead of a
// new device buffer.
Linear load_linear_placed(const SafeTensors& st, const std::vector<std::string>& prefixes, const WConv& conv,
                          bool want_bias, const RowPlace& place, void* host = nullptr);
size_t placed_bytes(const SafeTensors& st, const std::vector<std::string>& prefixes, const WConv& conv, const RowPlace& place);
// A linear's logical [N, K] in any format load_linear_placed reads (packed formats such as bitsandbytes nf4 store
// other tensor shapes)
std::pair<int, int> linear_nk(const SafeTensors& st, const std::string& prefix);
// The linears of a transformer block, loaded into VRAM, or into the pinned host image of a streamed block (host !=
// null, laid out by block_image_offsets: each linear's weight matrix at a 256-byte aligned offset).
// GGUF files change types from block to block (llama.cpp's Q4_K_M gives some blocks Q5_K / Q6_K / Q8_0 rows), so
// one block's size is not every block's: the image fits the largest of each linear over the blocks given.
struct LinearSpec {
  std::vector<std::string> names;  // stacked parts
  bool bias = false;
  RowPlace place;
};
std::vector<size_t> block_image_offsets(const SafeTensors& st, const std::vector<std::vector<LinearSpec>>& blocks,
                                        const WConv& conv, size_t& bytes);
// VRAM planning: scratch the dense GEMM path of one block's GGUF linears takes (each linear's weights dequantised to
// 16 bits for the duration of its GEMM; the pool keeps one buffer per size). 0 when nothing is block-quantised.
size_t gg_dense_scratch(const SafeTensors& st, const std::vector<LinearSpec>& specs);
// VRAM planning: device bytes of each transformer block, tensors `prefix`<i>.* for i < L (16-bit / fp32 2D tensors at
// conv.to's width, the rest stored_gpu_bytes), leaving out names containing `skip`.
std::vector<size_t> block_bytes(const SafeTensors& st, const std::string& prefix, int L, const WConv& conv,
                                const char* skip = nullptr);
void load_block_linears(const SafeTensors& st, const std::vector<LinearSpec>& specs, const WConv& conv,
                        const std::vector<Linear*>& out, uint8_t* host = nullptr, const std::vector<size_t>& off = {});
// A block whose weights are read from the model file on use: loaded once (one block of VRAM, for the linears'
// metadata and scales), its weights dropped again; returns each weight's size
std::vector<size_t> load_block_file(const SafeTensors& st, const std::vector<LinearSpec>& specs, const WConv& conv,
                                    const std::vector<Linear*>& out);
// The file holds the linear's rows as computed (no conversion at load): they can be read straight into place
bool placed_direct(const SafeTensors& st, const std::vector<std::string>& prefixes, const WConv& conv, const RowPlace& place);
// Those rows straight from the file into `dst` (laid out as load_linear_placed's weight); device: VRAM, the row
// padding left as it is (never read). Asynchronous inside an UploadBatch. False when the linear is converted.
bool read_placed_rows(const SafeTensors& st, const std::vector<std::string>& prefixes, const WConv& conv,
                      const RowPlace& place, uint8_t* dst, bool device);
// A stack of linear blocks in one model file (a DiT's block stack) for datapath::UnitStack: unit i = the linears
// specs[i] loaded into lins[i] (the model's, at stable addresses while it is loaded); direct blocks are read from the
// file straight into a slot / RAM image, the rest through load_linear_placed
class LinearBlockSource : public datapath::UnitSource {
 public:
  LinearBlockSource(std::shared_ptr<const SafeTensors> st, const WConv& conv, std::vector<std::vector<LinearSpec>> specs,
                    std::vector<std::vector<Linear*>> lins)
      : st_(std::move(st)), conv_(conv), specs_(std::move(specs)), lins_(std::move(lins)) {}
  int units() const override { return (int)specs_.size(); }
  std::vector<datapath::WeightStream::Part> parts(int u) override;
  std::vector<size_t> layout(const std::vector<int>& us, size_t& bytes) override;
  void load(int u, uint8_t* host, const std::vector<size_t>& off) override;
  std::vector<size_t> load_meta(int u) override;
  void reload(int u, std::vector<DBuf>& out) override;
  bool direct(int u) override;
  void read_rows(int u, uint8_t* dst, bool device, const std::vector<size_t>& off) override;

 private:
  std::shared_ptr<const SafeTensors> st_;
  WConv conv_;
  std::vector<std::vector<LinearSpec>> specs_;
  std::vector<std::vector<Linear*>> lins_;
};
Linear load_linear(const SafeTensors& st, const std::string& prefix, const WConv& conv, bool want_bias = true);
inline Linear load_linear(const SafeTensors& st, const std::string& prefix, bool quantize = false, bool want_bias = true) {
  return load_linear(st, prefix, WConv{quantize ? WT::I8 : WT::BF16}, want_bias);
}
// Several linears sharing the input, stacked along N (e.g. q/k/v).
Linear load_linear_cat(const SafeTensors& st, const std::vector<std::string>& prefixes, const WConv& conv);
inline Linear load_linear_cat(const SafeTensors& st, const std::vector<std::string>& prefixes, bool quantize) {
  return load_linear_cat(st, prefixes, WConv{quantize ? WT::I8 : WT::BF16});
}
// gate/up pair interleaved as [16 gate rows | 16 up rows] for the fused SwiGLU epilogue.
Linear load_linear_swiglu(const SafeTensors& st, const std::string& gate, const std::string& up, const WConv& conv);
inline Linear load_linear_swiglu(const SafeTensors& st, const std::string& gate, const std::string& up, bool quantize) {
  return load_linear_swiglu(st, gate, up, WConv{quantize ? WT::I8 : WT::BF16});
}
// ComfyUI fused gate_up ([gate; up] stacked) re-interleaved for the SwiGLU epilogue.
Linear load_linear_swiglu_fused(const SafeTensors& st, const std::string& gate_up, const WConv& conv);
// Fused [hidden; gate] (MOSS-Image ffn_up_gate) re-interleaved as [16 gate | 16 hidden] for the GLU epilogue.
Linear load_linear_glu_hidden_first(const SafeTensors& st, const std::string& up_gate, const WConv& conv);

// Row stride (elements) of `lin`'s activation in compute type xt.
inline int64_t act_ld(const Linear& lin, WT xt) { return lin.ldw ? lin.K + 128 * 8 / kern::dt_bits(xt) : lin.K; }

// Prepare rows of x (with optional norm prologue) as the activation of `lin` for requested type `act`.
// Pro::BF16 / Pro::F16 inputs already in the compute type and needing no rotation are used in place.
void quant_act(QAct& qa, const void* x, int64_t ldx, int M, int K, kern::Pro pro, const float* vec, float eps,
               const Linear& lin, WT act, bool keep_bf16 = false);

// Prepare rows [r0, r0 + n) of an M-row activation of `lin` with a normalisation prologue on fp32 rows
// (pro must not be BF16 / F16); rows of different segments may use different prologue vectors.
void quant_act_seg(QAct& qa, const float* x, int64_t ldx, int M, int K, int r0, int n, kern::Pro pro, const float* vec,
                   const float* vec2, float eps, const Linear& lin, WT act, bool keep_bf16 = false);

// Epilogue extra of one GEMM (a runtime LoRA branch), see kern::GemmA: the low-rank tail lx [M, lr] (= x A^T) and
// lw [N, lr] (= B), added in fp32 inside the GEMM. lx covers the full M rows of the activation.
struct GemmExtra {
  const bf16_t* lx = nullptr; const bf16_t* lw = nullptr; int lr = 0;
  explicit operator bool() const { return lr > 0; }
};
// The runtime LoRA branch of `lin` (exactly one part of rank % 8 == 0) for bf16 input rows x as a low-rank tail,
// with x A^T computed into `scratch`. Empty without LoRA.
GemmExtra lora_extra(const Linear& lin, const bf16_t* x, int64_t ldx, int M, DBuf& scratch);

// out = act(x W^T + b) with the given output mode; `qa` must have been prepared for `lin`.
void linear(const Linear& lin, const QAct& qa, const kern::GemmOut& o);
// Same on rows [r0, r0 + n) of the prepared activation; `o.out` points at the output row r0. Includes the LoRA
// branch when `lin` has one (o.mode must then be an F32 mode or StoreBF16 / AddBF16), unless `ex` carries it or
// `no_lora` (rows whose requests use none of its LoRAs: computed exactly as without a branch).
void linear_rows(const Linear& lin, const QAct& qa, int r0, int n, const kern::GemmOut& o, const GemmExtra& ex = {},
                 bool no_lora = false);
// Any layer on bf16 input rows (small layers: embeddings, modulation, projections).
void linear_any(const Linear& lin, const bf16_t* x, int64_t ldx, int M, const kern::GemmOut& o, WT act = WT::BF16);
// fused gate/up SwiGLU for interleaved weights -> out [M, N/2] bf16 or fp16
void linear_swiglu(const Linear& lin, const QAct& qa, void* out, int64_t ldo, bool out_f16);
// a runtime LoRA branch of `lin` must come in as `ex` (lora_extra)
void linear_glu(const Linear& lin, const QAct& qa, void* out, int64_t ldo, bool out_f16, kern::Glu kind,
                const GemmExtra& ex = {});
// fused [q | k | v] projection + per-head norm / RoPE / V transpose (kern::gemm_qkv); LoRA as for linear_glu
void linear_qkv(const Linear& lin, const QAct& qa, const kern::QKVEpi& e, const GemmExtra& ex = {});
// rows [r0, r0 + n) only (`out` / `e` address row 0 of the whole activation; `ex` covers all rows); an empty `ex`
// runs the rows without the LoRA branch
void linear_glu_rows(const Linear& lin, const QAct& qa, int r0, int n, void* out, int64_t ldo, bool out_f16, kern::Glu kind,
                     const GemmExtra& ex);
void linear_qkv_rows(const Linear& lin, const QAct& qa, int r0, int n, const kern::QKVEpi& e, const GemmExtra& ex);
// Row runs of a stacked pass: contiguous rows [r0, r0 + n) whose requests all do (lora) or all do not use a LoRA of
// `lin`. A request's rows then go through the same kernels with or without other requests in the pass (the LoRA
// tail rescales the accumulators in its own order). `starts`: first row of each request, ascending.
struct RowRun {
  int r0, n;
  bool lora;
};
std::vector<RowRun> lora_runs(const Linear& lin, const std::vector<int>& starts, int M);
// LoRA branch: out (mode as o, no bias / act) += x A^T B^T. x = un-rotated bf16 input; its rows are rows
// [row0, row0 + M) of the current LoraRun (per-request strengths).
void linear_lora(const Linear& lin, const bf16_t* x, int64_t ldx, int M, const kern::GemmOut& o, int64_t row0 = 0);

// 2D convolution weights (from [Co, Ci, (1,) kh, kw]) re-laid out as [Co_p][kh*kw][Ci_p] bf16.
struct Conv {
  int cin = 0, cout = 0, cin_p = 0, cout_p = 0, k = 1;
  DBuf w, b;
};
inline int pad32(int c) { return (c + 31) / 32 * 32; }
// `causal_last`: [Co, Ci, kt, kh, kw] causal 3D kernels keep their last temporal tap (what a single frame meets)
Conv load_conv(const SafeTensors& st, const std::string& prefix, bool causal_last = false);

DBuf load_vec_f32(const SafeTensors& st, const std::string& name, int pad_to = 0, float add = 0.f);

}  // namespace korat
