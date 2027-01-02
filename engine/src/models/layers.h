// Weight containers shared by the models: linear layers in any weight format (bf16 / fp16 / int8 / fp8 /
// int4, optionally Hadamard-rotated) with optional LoRA, and convolutions.
#pragma once
#include <algorithm>
#include <atomic>
#include "arch/blockq.h"
#include "arch/lowbit.h"
#include <functional>
#include <optional>
#include <map>
#include <string>
#include <vector>
#include "core/safetensors.h"
#include "arch/blockq.h"
#include "arch/kernels.h"
#include "arch/ltx.h"
#include "runtime/datapath/stack.h"
#include "runtime/sched/layout.h"

namespace korat {

using WT = kern::DT;  // GEMM element type (weights and activations)

// Activation (GEMM compute) type used by a layer with weights `w` when `req` is requested.
// 16-bit weights compute in their own type; int8 / fp8 weights take bf16, fp16 or their own type
// (requests for another quantised type fall back to it); int4 weights take any type.
// GGUF block-quantised weights (GG, arch/blockq.h) take bf16 (also the default) or fp16;
// fp8 falls back to int8 and nvfp4 / mxfp4 to int4 (integer weight codes: no exact fp8 / fp4 product).
WT act_for(WT w, WT req);
// The activation types of a stack of blocks as its job asks for them: one for all, or a list, a block each, whose last holds for the blocks behind it
struct BlockActs {
  WT one = WT::BF16;   // of all blocks without a list, and of what is no block (a control network)
  std::vector<WT> by;
  BlockActs(WT a = WT::BF16, std::vector<WT> list = {}) : one(a), by(std::move(list)) {}
  WT operator[](int l) const { return by.empty() ? one : by[std::min((size_t)std::max(l, 0), by.size() - 1)]; }
  std::string name() const;       // for keys
  std::string ran(WT w) const;    // what weights of a type run on, for logs and the job's timings ("int8", "bf16,int8")
  bool operator==(const BlockActs&) const = default;
};

// Activation prepared for a GEMM: quantised (+ per-row scale) or 16-bit, Hadamard-rotated when the
// weights are; plus an optional un-rotated bf16 copy of the input for LoRA.
struct LoraPart;
struct QAct {
  DBuf q, s, xr, xb;
  const void* x = nullptr;  // GEMM input
  WT xt = WT::BF16;
  const float* sx = nullptr;
  int64_t ld = 0;              // elements
  kern::Layout xl = kern::Layout::Rows;  // how x lies (act_layout)
  const bf16_t* xbp = nullptr;  // the bf16 rows for a LoRA, ldb values apart; ldb < 0: they are the GEMM's own input, in fragments, -ldb values a row
  int64_t ldb = 0;
  int M = 0, K = 0;
  // rows for a linear of one or two bits (models/low_linear.h): one row of a decode segment, not in memory yet - its products make the codes themselves
  mutable std::optional<kern::lb::ActA> lazy;
  mutable std::optional<kern::bq::ActA> lazyq;  // ... for one in a GGUF file's block formats
  mutable DBuf tail;                            // the rows times A of tail_of (Linear::tail), once for all launches on them
  mutable const LoraPart* tail_of = nullptr;
};

struct LoraPart {
  DBuf a, b;  // A [r, K] bf16, B [N, rb] bf16 (alpha / rank folded into B; strength too unless `slot` is set)
  kern::Layout al = kern::Layout::Rows;  // how A lies
  int r = 0;   // ranks of all blocks
  int rb = 0;  // row stride of b: the largest block's ranks
  kern::LrBlocks lb;  // B's blocks of columns (a fused QKV: each projection's own LoRA); n = 0: one, rb = r
  // per-request strengths: the LoRA slot of every rank column (-1 = zero padding); the strengths come from the
  // current LoraRun at run time. Empty: strength folded into B (one fixed LoRA set).
  std::vector<int> slot;
  DBuf dslot;  // device copy of `slot` (int)
  // ControlNet-LLLite modules in front of the linear (models/lllite.h): columns [c0, c0 + n) of the ranks are their hidden values, the next one their strength
  struct Lite {
    int c0 = 0, n = 0, file = 0, module = 0;
    DBuf w;           // the middle layer (arch/lite.h)
    int p0 = 0, np = 0;
    DBuf cr;          // of the modules before it on the same rows, whose columns start at p0
  };
  std::vector<Lite> lites;
  DBuf abias;         // [r] fp32, added to x A^T (empty: none)
  struct Host { int R = 0; std::vector<float> A, B; std::vector<int> slot; };
  std::shared_ptr<const Host> host;  // what it was made of, where it is kept (LoraHooks::keep)
  mutable DBuf af;  // A in fp16, made when activations of that type first ask (Linear::tail)
};

// The runtime branch of a linear [N, K] from the stacked LoRA matrices A [R][K], B [N][R] (bf16 values, scales folded into
// B), slot per rank column (LoraPart::slot; empty: none). Rank columns whose B rows all lie in the same 256-column blocks
// are grouped (LrBlocks), all-zero ones dropped and the ranks of a block padded to 16. one_block: no groups (a GGUF gate /
// up pair, whose rows the dense path reorders).
// span: rows (first, last) a column counts as filling whatever is in it ({-1, -1}: what is not zero); pos: where column c of the R went (-1: nowhere)
LoraPart make_lora_part(const std::vector<float>& A, const std::vector<float>& B, int R, int N, int K, const std::vector<int>& slot,
                        bool one_block, const std::vector<std::pair<int, int>>* span = nullptr, std::vector<int>* pos = nullptr, bool a_rows = false);  // a_rows: A stays in rows (llm/lora.cpp reads some of them)

// Per-request LoRA strengths of the rows of one forward pass (several requests batched along M): row m belongs to
// segment row_seg[m], whose strength of LoRA slot s is scale[seg * nslots + s]. Set for the duration of a pass with
// LoraRun::Use; runtime branches with slots read it (and are skipped when no row uses any of their LoRAs).
struct LoraRun {
  int nslots = 0, nseg = 0;
  std::vector<float> scale;  // [nseg][nslots]
  std::vector<int> row_seg;  // [M]
  DBuf d_scale, d_row_seg;
  mutable bool force = false;  // branches count as active although no slot is on: what is added to their values comes later (SnapRef on MOSS-Image)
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

// One model's GGUF threshold: the activation rows from which a call of its block-quantised linears has the weights unpacked to 16 bits first (kern::bq::unpack) instead of decoded inside
// the product. It depends on the GPU and on the model (its types' decode cost, its shapes), so it is measured on the GPU when the model loads (gg_calibrate). The two ways give the same
// bits, so the threshold only changes speed.
struct GgTune {
  int dense_min = 0;  // 0: not measured, sched::gg_dense_min()
  int pair_min = 0;   // ... of a gate / up pair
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

struct LowBit;
struct Linear {
  int N = 0, K = 0;
  WT wt = WT::BF16;  // weight storage type
  int group = 0;     // Hadamard group the weights are rotated with (activations must match; 0 = none)
  DBuf w, ws, bias;  // ws: per-output-channel scale of quantised weights; bias fp32
  const void* wext = nullptr;  // weights living elsewhere (streamed block slot) when `w` is empty
  int64_t ldw = 0;                // weight row stride in elements when the rows are padded (0: K, packed)
  kern::Layout wl = kern::Layout::Rows;  // how the weight matrix lies (built by the data path, RowPlace::use; Pack12: pack_linear)
  bool xpad = false;           // activations prepared for it get padded rows (act_ld)
  sched::WeightUse use = sched::WeightUse::Other;  // RowPlace::use
  int qbs = 0;                 // NF4: elements per absmax (ws holds [N][K / qbs] fp32 absmax values)
  std::vector<LoraPart> loras;
  // GGUF block-quantised weights (wt GG, wl kern::kBlocks: tiles of arch/blockq.h): runs of rows, each in its own ggml type, whose tiles lie at byte offset `off` of the weights. Row r of a
  // run is row 16 (f0 + step (r / 16)) + r % 16 of the matrix, which is in the order a 16-bit linear's would be
  struct GgPart {
    int type = 0, fmt = 0, n = 0, f0 = 0, step = 1;  // ggml type, kern::bq::Fmt, rows
    size_t off = 0;
  };
  std::vector<GgPart> gg;
  mutable kern::GemmBlocks gb;  // ... as a launch gets them (layers.cpp gg_runs: the weights may have moved)
  bool glu_split = false;  // (a gate / up pair whose rows are not interleaved: none any more)
  std::shared_ptr<const GgTune> gg_tune;  // GG: its model's threshold (the GgTuneScope it was loaded in)
  std::shared_ptr<LowBit> low;     // weights of one to two bits (models/low_linear.h)
  // GG: a low-rank change that came with the file (SafeTensors::change: a LoRA a model adds to its weights as they load). Weights in blocks stay as they are, every launch adds it as a
  // GemmExtra of its own; its caller knows nothing of it
  std::shared_ptr<const LoraPart> tail;
  mutable std::shared_ptr<Linear> few;  // GG: the same weights as the language models' products take them (FewRows)

  const void* wp() const { return w ? w.get() : wext; }
  int64_t wld() const { return ldw ? ldw : K; }
  bool has_lora() const { return !loras.empty(); }  // runtime LoRA branch attached
  bool lora_active() const;  // attached and used by some row of the current LoraRun
  bool quantized() const { return kern::dt_quantized(wt); }
  int64_t row_bytes() const { return (int64_t)K * kern::dt_bits(wt) / 8; }
  size_t bytes() const { return w.size() + ws.size() + bias.size(); }
  // bf16 weights in 12 bits without loss (kern::Pack12: the tiles, then their headers)
  bool packed() const { return wl == kern::Layout::Pack12; }
  const float* pk_head() const { return (const float*)((const uint8_t*)wp() + kern::Pack12::bytes(N, K)); }
};

// Storage of 16-bit / fp32 checkpoint weights on the GPU. Quantised checkpoint weights keep their format.
struct WConv {
  WT to = WT::BF16;
  bool rotate = true;  // Hadamard-rotate rows before int8 / int4 quantisation (ComfyUI convrot recipe)
  // the activation type the stage is loaded for, if the user chose one: it only decides the weights' layout, so it is not part
  // of what makes two conversions equal (whether loaded weights serve a job with another one: conv_serves)
  std::optional<WT> act;
  bool file = false;  // a GGUF file's weights stay in its block format where the loader can (llm/gguf_model.h)
  std::shared_ptr<std::atomic<uint32_t>> types;  // the weight types that came out of loads with it, a bit each (conv_serves; none: not asked for)
  // a stack whose blocks run on types of their own (BlockActs::by): block l is at(l), stored as its activations' type where `to` only followed that of all
  std::vector<WT> by;
  bool follow = false;
  int from = 0;  // units of the stack in front of its first block (Z-Image's refiners), which are none of them
  WT to_at(int l) const { return follow && !by.empty() && l >= from ? by[std::min((size_t)(l - from), by.size() - 1)] : to; }
  WConv at(int l) const {
    WConv c = *this;
    c.by.clear();
    if (by.empty() || l < from) return c;
    c.act = by[std::min((size_t)(l - from), by.size() - 1)];
    c.to = to_at(l);
    return c;
  }
  int bits() const {  // of its widest blocks' values, for the room a load takes
    int n = kern::dt_bits(to);
    for (WT t : by) n = follow ? std::max(n, (int)kern::dt_bits(t)) : n;
    return n;
  }
  bool quantizes() const {  // it makes some weights narrower than 16 bits
    return kern::dt_quantized(to) || (follow && std::any_of(by.begin(), by.end(), [](WT t) { return kern::dt_quantized(t); }));
  }
  WConv whole() const {  // for what is no block of the stack
    WConv c = *this;
    c.by.clear();
    return c;
  }
  bool operator==(const WConv& o) const {
    bool same = to == o.to && rotate == o.rotate;
    for (size_t l = 0; l < std::max(by.size(), o.by.size()); l++) same &= to_at(from + (int)l) == o.to_at(o.from + (int)l);
    return same;
  }
};
std::string wconv_name(const WConv& c);
// Weights loaded as `have` serve a job that asks for `want`: the same conversion, and the layout picked for have.act is also
// want.act's (the fused epilogues have no kernels for fragments of another type than the activations'), for every type the file has.
// stored / native: the loaded stage's weight type and the activation type it runs when none was chosen.
bool conv_serves(const WConv& have, const WConv& want, WT stored, WT native);
// `conv` for the blocks of a load whose job names no activation type: laid out for the one they will run in, which the weights of `lead` decide (the linear the model's
// weight_type() asks). Each for its own type, a linear of another one had no kernel: int4 attention beside a 16-bit feed-forward
WConv settled(const SafeTensors& st, const std::string& lead, const WConv& conv);
// the type the weight at `prefix` has once loaded with c
WT loaded_type(const SafeTensors& st, const std::string& prefix, const WConv& c);

// Precision of one pipeline stage (text encoder, vision tower, DiT, VAE, PE) as the user chose it. The engine runs
// exactly this; speed work never changes it.
//  w: storage of the stage's 16-bit checkpoint weights (converted at load); unset = follow `a` when that is set,
//     else the stage's keep type (see conv). Quantised checkpoint weights always keep their format.
//  a: GEMM activation (compute) type; unset = the type the weights are stored in (the checkpoint's own WxAx).
//     Combinations without hardware support fall back per act_for.
//  by: the same, block by block (a DiT's: BlockActs); its blocks do not go by `a` then.
struct StagePrec {
  std::optional<WT> w, a;
  std::vector<WT> by;
  bool attn8 = false;  // DiT: int8 Q.K attention
  bool free = false;   // its kernels may round otherwise than their baseline (sched::FreeRounding while it runs)
  bool file = false;   // a GGUF file's weights stay in its format (korat-llm "file/A"; any other file: as w says)
  // `keep`: storage of 16-bit weights when neither w nor a is set
  WConv conv(WT keep = WT::BF16) const { return WConv{w ? *w : (a ? *a : keep), true, a, file, std::make_shared<std::atomic<uint32_t>>(0u), by, !w}; }
  // the widest type of a pass over the blocks, for its memory
  WT widest(WT native) const {
    for (WT t : by)
      if (!kern::dt_quantized(t)) return t;
    return by.empty() ? (a ? *a : native) : by[0];
  }
  WT act(WT weights) const { return act_for(weights, a ? *a : weights); }  // activation used with these weights
  bool operator==(const StagePrec&) const = default;
};
// "W int8+rot / A bf16" for logs and the job's timings
std::string prec_desc(const Linear& l, const StagePrec& p);
std::string weight_name(const Linear& l);  // its format, for logs and timings ("int8", "gguf", "nf4")

// Placement of a loaded weight's rows (the parts stacked in order): source row r goes to row map[r]; Swiglu
// re-interleaves [gate; up] rows as [16 gate | 16 up] groups for the fused SwiGLU / GLU epilogue (SwigluUpFirst:
// [up; gate], MOSS-Image's [hidden; gate]); pad adds 128 bytes after rows that are a multiple of 4 KiB:
// power-of-two row strides make the GEMM tiles' rows collide in the caches / memory channels (MOSS-Image ffn_down,
// K = 8192: bf16 88 -> 128 TFLOPS); activations prepared for a padded layer get the same padding (act_ld).
// use: what runs on the weight, by which the scheduler picks its layout (sched::weight_layout); fragments have no row
// stride to pad, only the activations keep it. Placements the readers can't build as fragments stay rows (can_shape).
struct RowPlace {
  enum Kind { Keep, Swiglu, SwigluUpFirst } kind = Keep;
  std::shared_ptr<const std::vector<int>> map;
  bool pad = false;
  sched::WeightUse use = sched::WeightUse::Other;
  // attention heads narrower than the kernels' 128 (Boogu: 120): the output rows / the input columns come in heads of this many,
  // each is filled up to 128 with zeros at load (0: they are what they are)
  int head_n = 0, head_k = 0;
  // ... and rows / columns of zeros behind them up to this many in all (0: none): a width whose rows are no whole K tiles in a narrow type. Of
  // several stacked linears each has its rows filled up, and its bias
  int to_n = 0, to_k = 0;
  bool rows = false;   // row after row, whatever the scheduler would lay them as (the caller stacks or places them)
  bool dense = false;  // a GGUF file's blocks are not kept: dequantised, then stored as `conv` says like any other file's weights
  bool fills() const { return head_n || head_k || to_n || to_k; }
};
constexpr int kHeadDim = 128;
// Device bytes of a tensor loaded in its checkpoint's format: its size, except GGUF block-quantised linears the fused
// kernels can't run (dequantised to 16 bits). VRAM planning.
size_t stored_gpu_bytes(const TInfo& t);
// The same for tensor `name` of a file, with what its layer's format decides: grouped 4 / 6-bit codes (W4A8, W6A8) are
// decoded to int8 at load (twice the file's bytes), their group scales do not stay.
size_t stored_gpu_bytes(const SafeTensors& st, const std::string& name, const TInfo& t);
// Tests: 1 loads every GGUF block-quantised linear through the dequantised 16-bit fallback, 2 those of transformer
// blocks only, 3 those whose names contain env KORAT_GGUF_DEQUANT_ONLY, 0 none (default: env KORAT_GGUF_DEQUANT)
void set_gguf_dequant(int mode);
void set_gguf_dense(int mode);  // tests: path of 16-bit GGUF GEMMs, -1 env KORAT_GGUF_FUSED_GEMM, 0 threshold, 1 fused, 2 dense
// Measure `t` (a model's GGUF thresholds) on this GPU: blocks decoded in the products against bq::unpack + the
// dense GEMM over `probe`, the device-resident GGUF linears of one representative block / a few layers, as the
// model calls them (gate / up pairs as the SwiGLU, with a threshold of their own, the rest as plain projections) with bf16 activations, on a grid
// of row counts. No GGUF linear resident in `probe`: left unmeasured (the device default). Measured once per GPU,
// model file (`path`, its size and time; `part` names a separately tuned part of it) and engine binary: kept in
// $XDG_CACHE_HOME/korat/gguf_dense_min.tsv (~/.cache). Env KORAT_GGUF_DENSE_MIN=n fixes every model's threshold.
void gg_calibrate(GgTune& t, const std::vector<const Linear*>& probe, const std::string& path,
                  const std::string& part = "");

// bf16 weights of L (in fragments or rows, on the device) -> 12 bits in `dst` (kern::Pack12::size bytes), and *bad (device, cleared by the
// caller) counts the tiles that do not fit the format. false: a linear that has no such form (its shape, type, a LoRA's or another layout's)
bool pack12_ok(const Linear& L);
// L's weights packed in place; false: some of them do not fit (or pack12_ok), L as it was. Waits for the device
bool pack_linear(Linear& L);
// output columns [n0, n0 + n) of a packed linear as a plain one without bias (for the kernels that have no 12-bit form)
Linear unpacked(const Linear& L, int n0, int n, kern::Layout wl = kern::Layout::Frag);

// the placement of a row gather: row i of the result is source row idx[i]
RowPlace place_gather(const std::vector<int>& idx);
// Row of the loaded gate / up pair `lin` (placed with `kind`) that stacked source row r lands on (sources: Swiglu
// [gate; up], SwigluUpFirst [up; gate]): the [16 gate | 16 up] interleave, or [gate; up] halves for GGUF weights
// (wt GG). For LoRA B rows.
int glu_row(const Linear& lin, RowPlace::Kind kind, int r);

// Load the linears `prefixes` (sharing the input, stacked along N, rows placed by `place`) in any supported format:
//   16-bit / fp32 `.weight` (converted per `conv`), ComfyUI int8_tensorwise (+convrot) and convrot_w4a4
//   (`.comfy_quant` or `_quantization_metadata`), fp8 e4m3fn `.weight` with `.weight_scale` / `.scale_weight`
//   (scalar or per row), torchao `._weight_qdata` / `._weight_scale` (fp8 or int8), w3a8 / asym_w4a8 / w5a8 / w6a8 int8 codes,
//   bitsandbytes Linear4bit nf4 (`.weight.quant_state.bitsandbytes__nf4`, fp32 absmax: kept as NF4, in blocks after nf4_forms (stored_forms.h), dequantised to
//   16 bits for each GEMM, bit-identical to bnb's dequantize_4bit).
// Weights kept in the checkpoint's format are read from the file straight into their final place (the placement
// rides on the copy engine; asynchronous inside an UploadBatch: don't use them before it is waited for); converted
// ones go through the GPU.
Linear load_linear_placed(const SafeTensors& st, const std::vector<std::string>& prefixes, const WConv& conv,
                          bool want_bias, const RowPlace& place);
// bytes of its weights in VRAM
size_t placed_bytes(const SafeTensors& st, const std::vector<std::string>& prefixes, const WConv& conv, const RowPlace& place);
// a linear of 16-bit rows [N][K] in host memory (bf16, or fp16), stored as `conv` says, in rows
Linear linear_of_rows(const uint16_t* rows, bool f16, int N, int K, const WConv& conv);
// A linear's logical [N, K] in any format load_linear_placed reads (packed formats such as bitsandbytes nf4 store
// other tensor shapes)
// bitsandbytes' NF4: its 16 values, and what a run of them (JSON `blocksize`) is multiplied by, for the matrix `prefix`
extern const float kNf4[16];
std::vector<float> nf4_absmax(const SafeTensors& st, const std::string& prefix);
std::pair<int, int> linear_nk(const SafeTensors& st, const std::string& prefix);
bool weight_remade(const SafeTensors& st, const std::string& prefix);  // stored in a format no kernel reads (block scales): made anew in another at load
// The linears of a transformer block
struct LinearSpec {
  std::vector<std::string> names;  // stacked parts
  bool bias = false;
  RowPlace place;
};
// VRAM planning: scratch the dense GEMM path of one block's GGUF linears takes (each linear's weights dequantised to
// 16 bits for the duration of its GEMM; the pool keeps one buffer per size). 0 when nothing is block-quantised.
size_t gg_dense_scratch(const SafeTensors& st, const std::vector<LinearSpec>& specs);
// VRAM planning: device bytes of each transformer block, tensors `prefix`<i>.* for i < L (16-bit / fp32 2D tensors at
// conv.to's width, the rest stored_gpu_bytes), leaving out names containing `skip`.
std::vector<size_t> block_bytes(const SafeTensors& st, const std::string& prefix, int L, const WConv& conv,
                                const char* skip = nullptr);
void load_block_linears(const SafeTensors& st, const std::vector<LinearSpec>& specs, const WConv& conv,
                        const std::vector<Linear*>& out);
// A block whose weights are read from the model file on use: the linears' metadata and scales; its weights are not read where the file has them as
// computed, else loaded once (one block of VRAM) and dropped again; returns each weight's size
std::vector<size_t> load_block_file(const SafeTensors& st, const std::vector<LinearSpec>& specs, const WConv& conv,
                                    const std::vector<Linear*>& out);
// The file holds the linear's rows as computed (no conversion at load): they can be read straight into place
bool placed_direct(const SafeTensors& st, const std::vector<std::string>& prefixes, const WConv& conv, const RowPlace& place);
// Those rows straight from the file into `dst` in VRAM (laid out as load_linear_placed's weight), the row padding
// left as it is (never read). Asynchronous inside an UploadBatch. False when the linear is converted.
bool read_placed_rows(const SafeTensors& st, const std::vector<std::string>& prefixes, const WConv& conv,
                      const RowPlace& place, uint8_t* dst);
// A stack of linear blocks in one model file (a DiT's block stack) for datapath::UnitStack: unit i = the linears
// specs[i] loaded into lins[i] (the model's, at stable addresses while it is loaded); direct blocks are read from the
// file straight into a slot, the rest through load_linear_placed
class LinearBlockSource : public datapath::UnitSource {
 public:
  // pack: a level a block (BlockPlan::pack; empty: none)
  LinearBlockSource(std::shared_ptr<const SafeTensors> st, const WConv& conv, std::vector<std::vector<LinearSpec>> specs,
                    std::vector<std::vector<Linear*>> lins, std::vector<int> pack = {})
      : st_(std::move(st)), conv_(conv), specs_(std::move(specs)), lins_(std::move(lins)), pack_(std::move(pack)) {
    if (conv_.to == kern::lb::kType) conv_.to = WT::BF16;  // (packed once they are loaded: level 3)
    for (auto& b : specs_)
      for (LinearSpec& s : b)  // the block GEMMs of a DiT
        if (s.place.use != sched::WeightUse::DitQkv) s.place.use = sched::WeightUse::Dit;
  }
  int units() const override { return (int)specs_.size(); }
  std::vector<datapath::WeightStream::Part> parts(int u) override;
  bool busy() const override { return true; }
  double stored() const override;
  size_t image_bytes(int u) const override;
  void load(int u) override;
  std::vector<size_t> load_meta(int u) override;
  void reload(int u, std::vector<DBuf>& out) override;
  bool direct(int u) override;
  void read_rows(int u, uint8_t* dst, const std::vector<size_t>& off) override;

 private:
  int level(int u) const { return pack_.empty() ? 0 : pack_[u]; }
  // block u's linears in VRAM, those its level takes (like: those that are packed there) in 12 bits
  void load_packed(int u, const std::vector<Linear*>& out, const std::vector<Linear*>* like);
  std::shared_ptr<const SafeTensors> st_;
  WConv conv_;
  std::vector<std::vector<LinearSpec>> specs_;
  std::vector<std::vector<Linear*>> lins_;
  std::vector<int> pack_;
};
// Placement of a DiT's stacks of blocks (UnitStack::plan_group: per = device bytes of each block, as loaded) with bf16 weights in 12 bits
// (kern::Pack12) where a pass of `rows` rows (0: not known, never) is too short to hide the copies of the streamed blocks: pack = a level a block,
// 0 as loaded, 1 its linears but the fused QKV, 2 that too (its kernel has no 12-bit form: unpacked before each launch), 3 one to two bits where
// that is what they are (conv.to = kern::lb::kType, low_linear.h pack_low: unpacked before each launch). Products of packed
// weights take 3 to 5% longer, so a model that is resident, or whose copies are hidden, stays as it is
struct BlockPlan { std::vector<std::vector<int>> streamed, pack; };
BlockPlan plan_blocks(const SafeTensors& st, const std::vector<std::vector<std::vector<LinearSpec>>>& specs, const WConv& conv,
                      const std::vector<std::vector<size_t>>& per, const std::vector<double>& uses, const datapath::UnitStack::Fit& fit, int rows);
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
// bias: also its [gate; up] bias, in the same order (linear_glu adds it); pad: RowPlace::pad
Linear load_linear_swiglu_fused(const SafeTensors& st, const std::string& gate_up, const WConv& conv, bool bias = false,
                                bool pad = false);
// Fused [hidden; gate] (MOSS-Image ffn_up_gate) re-interleaved as [16 gate | 16 hidden] for the GLU epilogue.
Linear load_linear_glu_hidden_first(const SafeTensors& st, const std::string& up_gate, const WConv& conv);

// Row stride (elements) of `lin`'s activation in compute type xt.
inline int64_t act_ld(const Linear& lin, WT xt) { return lin.xpad ? lin.K + 128 * 8 / kern::dt_bits(xt) : lin.K; }

// a linear in a GGUF file's blocks as a bf16 one of its own (small ones a model changes)
Linear as_16bit(const Linear& lin);
// Decode steps of up to 8 rows over linears in a GGUF file's blocks: while one is alive on the thread, quant_act makes the rows of such a linear (no bias, no LoRA; prologue bf16, fp32 or
// RMSNormW) the whole-number codes of the language models' products (arch/blockq.h) and linear, linear_rows (all rows, StoreBF16 / StoreF32 / AddF32) and linear_swiglu run those: the tile
// GEMMs have too few waves then to keep the card's memory busy (2.4 times the time at one row). Finer than bf16 rows (docs/precision.md). x has to stay as it is up to the product
struct FewRows {
  explicit FewRows(bool on);
  ~FewRows();
  FewRows(const FewRows&) = delete;
  FewRows& operator=(const FewRows&) = delete;
  bool prev;
};
bool few_rows();

// Prepare rows of x (with optional norm prologue) as the activation of `lin` for requested type `act`.
// Pro::BF16 / Pro::F16 inputs already in the compute type and needing no rotation are used in place; fragments (`in`) that need one are
// rotated in place: x is written (turned: their writer has done it).
void quant_act(QAct& qa, const void* x, int64_t ldx, int M, int K, kern::Pro pro, const float* vec, float eps,
               const Linear& lin, WT act, bool keep_bf16 = false, kern::Layout in = kern::Layout::Rows, bool turned = false);
// whether the writer of such fragments may rotate them itself (a kernel that has `width` columns of a row at once); quant_act then gets `turned`
inline bool act_in_turns(const Linear& lin, kern::Layout l, int width) { return l == kern::Layout::Frag && lin.group == width; }
// How the 16-bit rows (`rows`: bf16 / fp16) another kernel writes as `lin`'s activations should lie: fragments where
// quant_act passes them on as they are or rotates them where they lie and lin's GEMM reads fragments, else rows. `from`: the linear that writes them
// (null: the attention). The writer then gets this layout (kern::GemmOut / AttnArgs::ol), quant_act it as `in`, with
// rows of K elements (no act_ld padding) in a buffer of kern::lay_bytes.
kern::Layout act_in_layout(const Linear& lin, WT act, WT rows, bool keep_bf16, const Linear* from = nullptr, int M = 0);
// bytes of M such 16-bit rows of `ld` elements in either layout
inline size_t act_in_bytes(int M, int64_t ld) { return (size_t)kern::lay_bytes(kern::Layout::Frag, M, ld * 2); }
inline void attn_out(kern::AttnArgs& at, const DBuf& o, int64_t ld, int HD, int r0, kern::Layout l) {
  at.o = o.as<bf16_t>() + (l == kern::Layout::Rows ? (size_t)r0 * ld : 0);
  at.o_ts = ld; at.o_hs = HD; at.ol = l; at.or0 = l == kern::Layout::Rows ? 0 : r0;
}

// Prepare rows [r0, r0 + n) of an M-row activation of `lin` with a normalisation prologue on fp32 rows
// (pro must not be BF16 / F16); rows of different segments may use different prologue vectors.
void quant_act_seg(QAct& qa, const float* x, int64_t ldx, int M, int K, int r0, int n, kern::Pro pro, const float* vec,
                   const float* vec2, float eps, const Linear& lin, WT act, bool keep_bf16 = false);
// The same for Pro::RMSNormW after the gated residual add x += g * y * rsqrt(mean(y^2) + reps) (kern::resid_rms_gate;
// x, y address row 0; x is updated), as one kernel where it has the shape (kern::resid_quant_ok), else as two: same bits
void quant_act_resid(QAct& qa, float* x, int64_t ldx, const float* y, int64_t ldy, const float* g, float reps, int M, int K,
                     int r0, int n, const float* w, float eps, const Linear& lin, WT act, bool keep_bf16 = false);
// Inside one: the segments' quant_act_seg / quant_act_resid calls of one activation go out together when it closes (or when
// a call of another shape comes), up to four segments a launch (kern::quant_rows over several calls): the same bits. Close it
// before anything reads the activation. Not nested.
struct QuantBatch {
  QuantBatch();
  ~QuantBatch();
  QuantBatch(const QuantBatch&) = delete;
  QuantBatch& operator=(const QuantBatch&) = delete;
};

// Epilogue extra of one GEMM (a runtime LoRA branch), see kern::GemmA: the low-rank tail lx [M, lr] (= x A^T) and
// lw [N, lr] (= B), added in fp32 inside the GEMM. lx covers the full M rows of the activation.
struct GemmExtra {
  const bf16_t* lx = nullptr; const bf16_t* lw = nullptr; int lr = 0;
  int ldlw = 0;        // row stride of lw (lx: lr)
  kern::LrBlocks lrb;  // blocks of B (LoraPart::lb)
  explicit operator bool() const { return lr > 0; }
};
// The runtime LoRA branch of `lin` (exactly one part of rank % 8 == 0) for bf16 input rows x as a low-rank tail,
// with x A^T computed into `scratch`. Empty without LoRA. x, ldx: QAct::xbp, ldb (fragments: ldx < 0).
GemmExtra lora_extra(const Linear& lin, const bf16_t* x, int64_t ldx, int M, DBuf& scratch);

// out = act(x W^T + b) with the given output mode; `qa` must have been prepared for `lin`.
void linear(const Linear& lin, const QAct& qa, const kern::GemmOut& o);
// Same on rows [r0, r0 + n) of the prepared activation; `o.out` points at the output row r0. Includes the LoRA
// branch when `lin` has one (o.mode must then be an F32 mode or StoreBF16 / AddBF16), unless `ex` carries it or
// `no_lora` (rows whose requests use none of its LoRAs: computed exactly as without a branch).
void linear_rows(const Linear& lin, const QAct& qa, int r0, int n, const kern::GemmOut& o, const GemmExtra& ex = {},
                 bool no_lora = false);
// The same on all rows, whether a LoRA of `lin` is on or not: one launch, its branch as the low-rank tail (qa prepared with `keep_bf16`)
void linear_tail(const Linear& lin, const QAct& qa, int M, const kern::GemmOut& o);
// Only what the LoRAs add (x: bf16 rows), where the product itself runs elsewhere (llm/lora.cpp)
void linear_lora(const Linear& lin, const bf16_t* x, int64_t ldx, int M, const kern::GemmOut& o, int64_t row0 = 0);
// Any layer on bf16 input rows (small layers: embeddings, modulation, projections).
void linear_any(const Linear& lin, const bf16_t* x, int64_t ldx, int M, const kern::GemmOut& o, WT act = WT::BF16);
// one row there and back (time embeddings, modulation): lin(x), or lin(SiLU(x)), the activation in fp32
std::vector<float> linear_vec(const Linear& lin, const std::vector<float>& x, bool silu);
// fused gate/up SwiGLU for interleaved weights -> out [M, N/2] bf16 or fp16
void linear_swiglu(const Linear& lin, const QAct& qa, void* out, int64_t ldo, bool out_f16, kern::Layout ol = kern::Layout::Rows);
// a runtime LoRA branch of `lin` must come in as `ex` (lora_extra); a bias of `lin` is added to gate and up
void linear_glu(const Linear& lin, const QAct& qa, void* out, int64_t ldo, bool out_f16, kern::Glu kind,
                const GemmExtra& ex = {}, kern::Layout ol = kern::Layout::Rows);
// fused [q | k | v] projection + per-head norm / RoPE / V transpose (kern::gemm_qkv); LoRA as for linear_glu
void linear_qkv(const Linear& lin, const QAct& qa, const kern::QKVEpi& e, const GemmExtra& ex = {});
// ... the vision transformers' forms (QKVEpi::qb), which only the hand-written kernel has: false (nothing done) where it does not take the
// call - its formats, KORAT_HIP, a LoRA
bool linear_qkv_asm(const Linear& lin, const QAct& qa, const kern::QKVEpi& e);
// rows [r0, r0 + n) only (`out` / `e` address row 0 of the whole activation; `ex` covers all rows); an empty `ex`
// runs the rows without the LoRA branch
void linear_glu_rows(const Linear& lin, const QAct& qa, int r0, int n, void* out, int64_t ldo, bool out_f16, kern::Glu kind,
                     const GemmExtra& ex, kern::Layout ol = kern::Layout::Rows);
void linear_qkv_rows(const Linear& lin, const QAct& qa, int r0, int n, const kern::QKVEpi& e, const GemmExtra& ex);
// LTX-2's projections (arch/ltx.h) of all M rows, the epilogue in the launch or as a pass over bf16 rows in `tmp`
void linear_ltx(const Linear& lin, const QAct& qa, int M, const kern::LtxEpi& e, DBuf& tmp, const GemmExtra& ex = {});
// Row ranges of one activation matrix, each through its own linear (a DiT's image and text streams) or through one linear with its own
// gate: what linear_rows / linear_glu_rows / linear_qkv_rows of each do (o.out: row 0 of the whole output). Neighbours that the asm
// kernels can take as one launch (kernels.h GemmA::r1: same shape and format, the second from a multiple of 64 rows after the
// first, or any row where only the gate differs) run as one: a text stream alone is too few tiles to fill the card
struct RowSet {
  const Linear* lin;
  const QAct* qa;
  int r0, n;
  const float* gate = nullptr;                       // linear_sets: ResidGateF32
  const float *qw = nullptr, *kw = nullptr;          // linear_qkv_sets: the norms' weights
  const GemmExtra* ex = nullptr; bool no_lora = false;  // linear_sets: linear_rows' last two
};
void linear_sets(std::vector<RowSet> sets, const kern::GemmOut& o);
void linear_glu_sets(std::vector<RowSet> sets, void* out, int64_t ldo, bool out_f16, kern::Glu kind, kern::Layout ol = kern::Layout::Rows);
void linear_qkv_sets(std::vector<RowSet> sets, const kern::QKVEpi& e);
// whether an n-row QKV projection runs the fused epilogue (GGUF below its dense threshold does not: linear_qkv_rows then
// falls back to separate kernels for head dim 128; head dim 256 (QKVEpi::hd) has no fallback, ask first)
bool qkv_gemm_fuses(const Linear& lin, const QAct& qa, int n, const GemmExtra& ex);
// whether the hand-written kernel takes the projection of all rows with this epilogue (forms only it has: QKVEpi::rope_il 4)
bool qkv_asm_takes(const Linear& lin, const QAct& qa, const kern::QKVEpi& e, const GemmExtra& ex);
// Row runs of a stacked pass: contiguous rows [r0, r0 + n) whose requests all do (lora) or all do not use a LoRA of
// `lin`. A request's rows then go through the same kernels with or without other requests in the pass (the LoRA
// tail rescales the accumulators in its own order). `starts`: first row of each request, ascending.
struct RowRun {
  int r0, n;
  bool lora;
};
std::vector<RowRun> lora_runs(const Linear& lin, const std::vector<int>& starts, int M);
// K / V^T (and int8 key scales) of one key segment kept as tiles of the head-dim-128 attention ring (kern::ring128_*):
// a cached prefix or reference segment, laid out once and read by every step.
struct KVTiles {
  DBuf t;
  int n = 0, heads = 0;  // keys, kv heads
  bool q8 = false;       // the int8 Q.K layout
  void alloc(int keys, int kv_heads, bool int8);  // a last partial tile's bytes zeroed
  // from a's plain segment (one copy pass)
  void fill(const kern::AttnArgs& a, bool seg_b);
  explicit operator bool() const { return n > 0; }
  kern::RingKV kv() const { return {t.as<uint8_t>(), kern::ring128_hs(n, q8)}; }
};
// (weights a launch reads where they lie: one launch more has nothing to unpack)
inline bool read_in_place(const Linear& l) { return l.wt != WT::GG && l.wt != WT::NF4 && !l.low && !l.packed(); }
// Attention of a stacked pass on the head-dim-128 ring with the K / V^T of the pass's own rows written as ring tiles by
// the fused QKV epilogue (kern::QKVEpi::tiles): no copy pass, so the ring kernel's gain is kept at every shape
// (rt::attention_ring_produced). Planned before the QKV projection: `calls` = (first row, rows) of each attention call
// in row order, all the same length at a fixed row stride (a multiple of 8), or, where `fuses` says that so many rows of
// the projection run the epilogue, of lengths of their own (then `produce` launches the projection once a call: the
// prompts of a stacked CFG pass are seldom of one length); `a` the first call's arguments, whose key
// segment A (or B: cur_b) is those rows; `ok` the caller's own conditions (no key bias, every row run through the fused
// epilogue: qkv_gemm_fuses; the other segment, if any, kept as KVTiles). `into`: one call's tiles go there (a cache
// being filled) instead of scratch. Same bits as rt::attention.
struct RingTiles {
  int ring = -1;  // ring variant; -1: this pass's K / V^T plainly
  bool cur_b = false, q8 = false;
  int64_t item = 0;
  DBuf buf;
  uint8_t* tiles = nullptr;
  std::vector<int64_t> at;  // calls of different lengths: where each one's tiles begin (empty: `item` bytes apart)
  uint8_t* of(size_t i) const { return tiles + (at.empty() ? (size_t)item * i : (size_t)at[i]); }  // call i's
  void plan(const kern::AttnArgs& a, const std::vector<RowRun>& calls, bool ok, bool cur_b = false, KVTiles* into = nullptr, const std::function<bool(int)>& fuses = nullptr);
  // the epilogue's k / v^T into the tiles (qe.k / k8 / sk / vt cleared)
  void route(kern::QKVEpi& qe, const std::vector<RowRun>& calls) const;
  // the projection of these runs of rows, routed: a launch a run, or a run's part of each call
  void produce(const kern::QKVEpi& qe, const std::vector<RowRun>& calls, const std::vector<RowRun>& runs, const std::function<void(const RowRun&, const kern::QKVEpi&)>& launch) const;
  // attention call i (its arguments as rt::attention takes them). `other`: the other segment's tiles (its plain
  // pointers in `a` are then not read); without a plan this pass's plain K / V^T get a copy pass
  void attend(const kern::AttnArgs& a, size_t i, const KVTiles* other = nullptr) const;
};
// Chunks of a stacked DiT pass (sched::dit_pass_rows): the evaluations idx (in layout order, `rows` each) cut into
// runs of whole evaluations of at most `cap` rows (at least one each), as [first, end) positions into idx. A chunk laid
// out alone puts its evaluations at the same row offsets (from its first) as the whole layout does, because every
// evaluation but a layout's last starts the next on a 16-row boundary in both.
std::vector<std::pair<int, int>> pass_chunks(const std::vector<int>& rows, int cap);
// 2D convolution weights (from [Co, Ci, (1,) kh, kw]) re-laid out as [Co_p][kh*kw][Ci_p] bf16.
struct Conv {
  int cin = 0, cout = 0, cin_p = 0, cout_p = 0, k = 1, stride = 1;
  DBuf w, b;
  DBuf wf;  // the weights as fragments instead of w, where the convolution without LDS takes this shape (sched::conv_frag)
  // (on NVIDIA cards wf and wz have the layouts of nv/conv_weights.h; 3 x 3 and 1 x 1 convolutions have one of the two there, never w)
  DBuf wz;  // instead of both: for the convolution of half the products (WinoWeights; ConvParams::wz)
  DBuf wt;  // instead of all: for two frames of it at once (WinoConv::pair; kern::ConvPair::w), which a model launches by rt::conv_pair
};
// c.w or c.wf from its rows, as the convolution of this shape reads them (`linear`: as the GEMM does). fill(o, d), on several
// threads: output channel o's k*k*cin_p values into d (zeros before)
void conv_weights(Conv& c, bool linear, const std::function<void(int, uint16_t*)>& fill, const std::string& name = {});
// While one lives and is on, 3 x 3 convolutions of stride 1 this thread loads get the weights of kern::conv_wino (twice the bytes) and no others: those of sched::conv_wino_weights
// that save the most for the memory, as many as the stretch's cap takes (sched/peaks.inc wino_w, wino_v). What one saves goes with the pixels it runs over and its weights, what it
// costs with its weights alone: so the finest maps come first. convs: all that rt::conv2d launches at stride 1 (those of other taps or few channels are passed over). frames: 3
// where all taps in time are launched, 1 where the last alone is. bytes: what the weights loaded so far take beyond the plain ones (a model adds it to its size)
// (name: without ".weight"; share: the pixels (x frames) it writes over those of the finest map; pair: over three frames, and two of its launches are always one; front: a group norm lies in
// front of it, which its launch can take (ConvParams::pro): worth the weights for as few as 32 channels out of it)
// up: always launched upsampled (ConvParams::upsample), for which NVIDIA's module has weights of their own (nv/conv_weights.h)
struct WinoConv { std::string name; double share; bool pair = false, front = false, up = false; };
struct WinoWeights {
  WinoWeights(bool on, const char* stretch, const SafeTensors& st, int frames, const std::vector<WinoConv>& convs);
  ~WinoWeights();
  WinoWeights(const WinoWeights&) = delete;
  WinoWeights& operator=(const WinoWeights&) = delete;
  size_t bytes() const;
  static int takes(const std::string& name);  // 0: no, 1: Conv::wz, 2: Conv::wt, 3: Conv::wz of a convolution that is always launched upsampled (NVIDIA)
 private:
  std::map<std::string, int> take_;
  const WinoWeights* was_;
  size_t was_bytes_;
};
Linear conv_linear(Conv&& c);  // a 1x1's weights and bias as a linear's
inline int pad32(int c) { return (c + 31) / 32 * 32; }
// `causal_last`: [Co, Ci, kt, kh, kw] causal 3D kernels keep their last temporal tap (what a single frame meets);
// `linear`: a 1x1 whose weights a GEMM reads (conv_linear)
// the Wan 2.1 VAE's; video: with its frames
std::vector<WinoConv> wan21_convs(const SafeTensors& st, bool encoder, bool decoder, bool video);
Conv load_conv(const SafeTensors& st, const std::string& prefix, bool causal_last = false, bool linear = false, int stride = 1);

// The values v [P][C] (row stride ldx) of a VAE's attention as the weights of the GEMM P V: V^T [C][Pp], zeros behind P; as fragments
// where the GEMMs without LDS run
struct AttnValues {
  DBuf t;
  kern::Layout l = kern::Layout::Rows;
  AttnValues(const bf16_t* v, int P, int C, int64_t ldx, int Pp);
};

DBuf load_vec_f32(const SafeTensors& st, const std::string& name, int pad_to = 0, float add = 0.f);

// a small matrix [N, K] in fp32 with what adapters change of it, for those who lay it out themselves
std::vector<float> weight_rows32(const SafeTensors& st, const std::string& prefix);

}  // namespace korat
