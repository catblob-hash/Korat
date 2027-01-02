// Routed experts of a MoE model: the compute half. Where each expert lives (VRAM, pinned RAM, NVMe) and how its bytes
// reach the GPU is the data path's expert cache (runtime/datapath/moe/cache.h); this class routes the tokens and
// computes the experts as the cache hands them over:
//   * on the GPU: grouped GEMV for decode-sized groups, WMMA (grouped) GEMMs for prefill-sized ones;
//   * on the CPU (opt-in, KORAT_MOE_CPU=1: CPU rounding differs from the GPU's): AVX-512 BF16 kernels at RAM
//     bandwidth (llm/cpu.h), for RAM experts few tokens use;
// plus the conversion of bf16 rows to the compute format and the measured CPU cost the data path's branch weighs.
// Expert blobs: [16 gate | 16 up] interleaved gate_up rows, down rows, per-row (or per-64) scales.
#pragma once
#include <array>
#include <functional>
#include <memory>
#include <string>
#include <vector>
#include "arch/blockq.h"
#include "arch/llm_kernels.h"
#include "arch/moe_pass.h"
#include "llm/config.h"
#include "llm/weights.h"
#include "runtime/datapath/moe/cache.h"
#include "models/layers.h"

namespace korat::llm {

struct LoadOpts;
class CpuPool;

using MoeStats = datapath::ExpertStats;

class Moe {
 public:
  bool act_int() const { return at_ == kern::DT::I8 || at_ == kern::DT::I4; }  // activations in whole numbers (exact sums)
  Moe();
  ~Moe();
  void load(const Source& s, const Config& c, const LoadOpts& o, size_t vram_budget);
  // out[m] += sum_j w_mj expert_{idx_mj}(xn[m]); xn = normed bf16 rows, logits = router logits [M][E] fp32.
  // logits_next (optional): the next layer's router applied to the same rows, used to read its NVMe experts ahead.
  // out_zero: out is not read but taken as zero (out = the sum), the bits of zeroing it before.
  // between (optional): queues GPU work that neither reads nor writes what the experts do (the shared expert); it is
  // queued behind the routing, so the GPU runs it while the host waits for the routing and sorts the experts.
  // sh (optional): a shared expert's rows [M][H] behind a gate, g its sums: sigmoid(g[m ldg]) src[m] goes onto out behind the experts' sum, in one launch or stage with it
  struct Shared { const float* src; const float* g; int64_t ldg; };
  void forward(int layer, const bf16_t* xn, int64_t ldn, const float* logits, int M, float* out, int64_t ldo,
               const float* logits_next = nullptr, bool out_zero = false,
               const std::function<void()>& between = nullptr, const Shared* sh = nullptr);
  std::string desc() const;
  size_t vram_bytes() const;
  bool prefetching() const;  // experts may come from NVMe: pre-gating pays off
  MoeStats stats() const;
  void reset_stats();
  // routing counts since load, [layer][expert] (fill order file <store>/expert_usage.bin)
  void save_usage(const std::string& path) const;

  // (8 threads) for H = 2048, I = 512 and scaled by blob bytes for other shapes (seconds)
  struct CpuCost {
    double cpu_us[7] = {};      // tokens 1, 2, 4, 8, 16, 32, 64
    double scale = 1.0;         // blob bytes relative to the measured shape
    double cpu(int n) const;
  } cost;

 private:
  void plan_layout();
  void ensure_rows(int M);
  void quant_expert(const bf16_t* src, uint8_t* b, hipStream_t st) const;
  // the k experts of every row: true: queued as a stage (idx: pinned), false: launched, idx in `di` and on its way to `idx`
  bool route(int layer, const float* logits, int M, int* idx, DBuf& di, float* w);
  std::function<void(int, int, uint8_t*)> split_reader(const Source& s) const;
  std::function<void(int, int, uint8_t*)> gguf_reader(const Source& s, const std::string& ex) const;  // experts.<e>.{gate,up,down}_proj (moe_split.cpp)
  // experts in a GGUF file's block formats (moe_blocks.cpp; arch/blockq.h): in RAM and VRAM as large as in the file. false: another format, or not asked for
  bool blocks_plan(const Source& s, const std::string& ex, const LoadOpts& o);
  std::vector<int> row_map() const;
  size_t src_gains(int l) const;
  void blocks_source(const Source& s, const std::string& ex, int cls, datapath::ExpertCache::Opts& co) const;
  // a published folder's experts with codes, scales and zero points of their own (models/stored_forms.h), [layer][expert][gate, up, down]; empty: others
  std::vector<std::shared_ptr<const StoredForm>> forms_;
  bool mixed_ = false;  // some are in 16 bits (forms_: null)
  bool find_forms(const Source& s, const std::string& ex);
  // experts in MXFP4 as Mistral stores them (llm/chonk_moe.cpp): codes and exponents in tensors of their own, an expert's four one behind the other
  bool mx_ = false;
  bool mx_plan(const Source& s, const LoadOpts& o);
  void mx_source(const Source& s, datapath::ExpertCache::Opts& co) const;
  std::function<void(int, int, uint8_t*)> mx_reader(const Source& s) const;  // ... as bf16 rows
  void blocks_caches(const Source& s, const std::string& ex, const datapath::ExpertCache::Opts& all);
  // fp8 with a scale per 128 x 128, as the file has it (moe_fp8.cpp): the same way with other kernels
  bool fp8_plan(const Source& s, const std::string& ex, const LoadOpts& o);
  void fp8_source(const Source& s, const std::string& ex, datapath::ExpertCache::Opts& co) const;
  void fp8_act(const bf16_t* x, int64_t ldx, int M, int K, DBuf& q) const;
  void blocks_act(int layer, const bf16_t* xn, int64_t ldn, int M, DBuf& xq) const;  // the rows as codes, which the kept kernels read
  int free_fmt(int layer, int p) const;                                           // kern::MoeFreeA::fmt of gate and up (0), of down (1)
  bool blocks_free(int layer, int M) const;                                       // a pass of M rows whose experts kern::moe_layer and moe_free take in the file's blocks
  void fp8_ents(const kern::bq::Ent* e, int ne, int rows, const uint8_t* x, int N, int K, void* out, int64_t ldo, bool glu) const;
  void blocks_compute(int layer, const std::vector<std::pair<const uint8_t*, std::vector<int>*>>& js, const uint8_t* xq, int M, int P, int& slot, bf16_t* h, float* y, bool last);
  bool combine_any(const float* y, const float* yc, const uint8_t* sel, const float* w, int M, float* out, bool zero) const;  // a stage, else a launch
  void count_experts(const Source& s, const std::string& ex);
  void load_bias(const Source& s);                                              // e_score_correction_bias

  Config c_;                  // (layers: those with experts, the first of them the file's layer first_)
  int first_ = 0;
  std::vector<DBuf> bias_;    // a sigmoid router's [E], a layer
  kern::DT wt_ = kern::DT::BF16;
  // activations: bf16, or quantised per row (kern::quant_rows codes + scales: xn once per call, the SwiGLU rows h
  // per path before down); int8 / int4 weights then use the dense convrot recipe, rows Hadamard-rotated in groups
  // rot_gu_ (gate / up, along H) and rot_dn_ (down, along I) on both sides (0: no rotation)
  kern::DT at_ = kern::DT::BF16;
  int rot_gu_ = 0, rot_dn_ = 0;
  int gs_ = 0;  // int4: columns per scale (64; 0 = one scale per row)
  bool i4_search_ = true;  // int4 g64: per-group clipping search (KORAT_MOE_I4_SEARCH=0: absmax)
  DBuf g4_rows_;  // int4 with a scale per 64 as fragments: the quantiser's rows on their way
  DBuf deq_;    // int4 g64 prefill: experts dequantized to bf16 for the grouped GEMM
  int ndeq_ = 0;
  int E_ = 0, I_ = 0, H_ = 0, k_ = 0;
  bool relu2_ = false;  // the experts are down(relu(up x)^2): no gate (llm/ssm.cpp)
  float cap_ = 0.f;     // ... of cap tanh(up x / cap) (llm/chonk.cpp)
  void square_rows(const float* x, int64_t ldx, int M, bf16_t* out, int pass) const;  // that activation on fp32 rows [M][I]; pass: the call's rows (0: no stage)
  std::vector<int> there_;  // files cut down (GGUF): experts of each layer, the first ones of E_; empty: all
  int GU_ = 0;          // rows of an expert's first matrix: gate and up, or up alone
  int file_layer(int l) const { return c_.ssm.on ? c_.ssm.moe_at[l] : first_ + l; }  // of the l-th layer with experts
  size_t off_dn_ = 0, off_sgu_ = 0, off_sdn_ = 0, blob_ = 0, wbytes_ = 0;
  kern::Layout wl_ = kern::Layout::Rows;  // how both matrices of a blob lie (the decoder / quantiser / reader write it)
  // block formats: a layer's, 0 gate / up, 1 down; the stacked rows' places
  bool blk_ = false, fp8_ = false;   // fp8_: with blk_
  std::vector<float> fscale_;         // ... the scales of all experts, [layer][expert][gate, up, down][blocks]
  int bbits_ = 16;
  std::vector<std::array<kern::bq::Fmt, 3>> bfmt_;  // a layer's formats: gate, down, up (that of gate: the two are one matrix)
  struct BlockPart {
    kern::bq::Fmt f;
    int N, K;
    size_t at, src;   // where it begins in a blob, in a source
    bool both;        // gate and up, a slot's rows by row_map
  };
  std::vector<BlockPart> blocks_parts(int l) const;
  DBuf bmap_;
  kern::bq::Ent* h_bent_ = nullptr;   // a call's entries: pinned, and their device copies
  DBuf d_bent_;
  int bent_cap_ = 0, bent_used_ = 0;
  // one cache, or (block formats: a quantiser that gives each layer types of its own makes its experts smaller or larger) one a size of expert: a slot is as large as the largest expert it may
  // hold. at_[layer]: its cache, its number there
  struct At { int cache = 0, layer = 0; };
  std::vector<std::unique_ptr<datapath::ExpertCache>> caches_;
  std::vector<At> where_;
  datapath::ExpertCache& cache(int layer) const { return *caches_[where_[layer].cache]; }
  std::vector<size_t> bdn_;     // block formats: where a layer's down begins in a blob
  std::vector<int> bcls_;       // ... which size it is
  std::vector<size_t> bblob_;   // ... the sizes
  MoeStats own_;                // what is measured here
  std::unique_ptr<CpuPool> pool_;
  // per-step pinned buffers
  int cap_rows_ = 0;
  int* h_idx_ = nullptr;
  int* h_idx_next_ = nullptr;
  bf16_t* h_x_ = nullptr;
  float* h_y_ = nullptr;     // CPU results [P][H]
  uint8_t* h_sel_ = nullptr; // [P]
  kern::MoeEntry* h_ent_ = nullptr;   // GEMV entries of a call: pinned, and their device copies (d_ent_)
  DBuf d_ent_;
  int ent_cap_ = 0;
  // a call of kern::moe_layer (sched::moe_free): counts by expert, its experts, their slots; what the launch reads: pinned, and its device copy; the hidden rows' numbers, which are in order
  bool layer_launch(int layer, const bf16_t* xn, int64_t ldn, int M, const float* w, float* out, int64_t ldo, bool out_zero, const Shared* sh, const void* xq, const float* xs);
  // the module for NVIDIA cards has a layer's experts in one call, whatever its rows, and reads them in an order of its own (moe_pass.cpp, arch/moe_pass.h). pwt_: the experts' type there
  bool pass_ = false;
  kern::DT pwt_ = kern::DT::BF16;
  kern::MoePack pk_;
  size_t pass_used_ = 0;              // bytes of h_lay_ this call has taken
  DBuf ones_;
  bool pass_plan(kern::DT wt);
 public:
  static size_t pass_memory(const Config& c, const LoadOpts& o, int rows);  // work_room's part (model.cpp)
 private:
  size_t pass_rows(int N, int K) const;
  void pass_expert(const bf16_t* src, uint8_t* b, hipStream_t st) const;
  void pass_parts(const uint8_t* src, uint8_t* const (&to)[2], uint8_t* const (&scales)[2], hipStream_t st) const;
  // every expert in VRAM for good, each layer's matrices as arrays over its experts (what the kernels for prompts want): no cache then (caches_ is empty)
  DBuf whole_;
  std::vector<kern::MoeArrays> arr_;
  bool pass_whole(const Source& s, const datapath::ExpertCache::Opts& co, const LoadOpts& o, size_t vram);
  void forward_whole(int layer, const bf16_t* xn, int64_t ldn, const float* logits, int M, float* out, int64_t ldo, bool out_zero, const std::function<void()>& between, const Shared* sh);
  void pass_room(size_t most);
  kern::MoePassA pass_call(int M, int k, int E) const;
  void pass_all(const std::vector<const uint8_t*>& at, const kern::MoeArrays& arr, const void* x, int64_t ldx, const float* sx, int M, const float* w, float* out, int64_t ldo, bool out_zero, const Shared* sh);
  bool pass_blocks(int layer, const uint8_t* xq, int M, const float* w, float* out, int64_t ldo, bool out_zero, const Shared* sh);  // ... of experts in a file's blocks
  bool pass_resident(int layer, int M, std::vector<const uint8_t*>& at);
  bool pass_layer(int layer, const void* x, int64_t ldx, const float* sx, int M, const float* w, float* out, int64_t ldo, bool out_zero, const Shared* sh);
  void pass_batch(const std::vector<std::pair<const uint8_t*, std::vector<int>*>>& js, const void* x, int64_t ldx, const float* sx, int P, float* y);
  bool free_ok_ = false;              // kern::moe_free takes the experts' types and shape (16-bit activations)
  std::vector<std::vector<int>> by_;  // a call's pairs by expert
  std::vector<int> lay_n_, lay_ids_, lay_tok_, lay_pos_, lay_ord_;
  std::vector<const uint8_t*> lay_at_;
  uint8_t* h_lay_ = nullptr;
  DBuf d_lay_, d_ident_;
  size_t lay_cap_ = 0;
  bool cpu_ = false;                  // the CPU may compute RAM experts
  kern::MoeSkEntry* h_sk_ = nullptr;  // skinny entries of a call: pinned, and their device copies (d_sk_)
  DBuf d_sk_;
  int sk_cap_ = 0;
  size_t sk_used_ = 0;
  hipEvent_t ev_route_ = nullptr;
  // segment routing: the kernel writes the call's number here once the indices are in h_idx_ (pinned) and goes on
  volatile unsigned* h_flag_ = nullptr;
  unsigned flag_seq_ = 0;
};

}  // namespace korat::llm
