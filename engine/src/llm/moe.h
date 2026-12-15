// Routed experts of a MoE model: the compute half. Where each expert lives (VRAM, pinned RAM, NVMe) and how its bytes
// reach the GPU is the data path's expert cache (runtime/datapath/moe/cache.h); this class routes the tokens and
// computes the experts as the cache hands them over:
//   * on the GPU: grouped GEMV for decode-sized groups, WMMA (grouped) GEMMs for prefill-sized ones;
//   * on the CPU (opt-in, KORAT_MOE_CPU=1: CPU rounding differs from the GPU's): AVX-512 BF16 kernels at RAM
//     bandwidth (llm/cpu.h), for RAM experts few tokens use;
// plus the conversion of bf16 rows to the compute format and the measured CPU cost the data path's branch weighs.
// Expert blobs: [16 gate | 16 up] interleaved gate_up rows, down rows, per-row (or per-64) scales.
#pragma once
#include <memory>
#include <string>
#include <vector>
#include "arch/llm_kernels.h"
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
  Moe();
  ~Moe();
  void load(const Source& s, const Config& c, const LoadOpts& o, size_t vram_budget);
  // out[m] += sum_j w_mj expert_{idx_mj}(xn[m]); xn = normed bf16 rows, logits = router logits [M][E] fp32.
  // logits_next (optional): the next layer's router applied to the same rows, used to read its NVMe experts ahead.
  void forward(int layer, const bf16_t* xn, int64_t ldn, const float* logits, int M, float* out, int64_t ldo,
               const float* logits_next = nullptr);
  std::string desc() const;
  size_t vram_bytes() const;
  bool prefetching() const { return cache_->may_miss(); }  // experts may come from NVMe: pre-gating pays off
  MoeStats& stats() { return cache_->stats(); }
  // routing counts since load, [layer][expert] (fill order file <store>/expert_usage.bin)
  void save_usage(const std::string& path) const { cache_->save_usage(path); }
  // CPU time of one expert as a function of its token count, measured with `korat-llm bench-moe` on the Ryzen 7700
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

  Config c_;
  kern::DT wt_ = kern::DT::BF16;
  // activations: bf16, or quantised per row (kern::quant_rows codes + scales: xn once per call, the SwiGLU rows h
  // per path before down); int8 / int4 weights then use the dense convrot recipe, rows Hadamard-rotated in groups
  // rot_gu_ (gate / up, along H) and rot_dn_ (down, along I) on both sides (0: no rotation)
  kern::DT at_ = kern::DT::BF16;
  int rot_gu_ = 0, rot_dn_ = 0;
  int gs_ = 0;  // int4: columns per scale (64; 0 = one scale per row)
  bool i4_search_ = true;  // int4 g64: per-group clipping search (KORAT_MOE_I4_SEARCH=0: absmax)
  DBuf deq_;    // int4 g64 prefill: experts dequantized to bf16 for the grouped GEMM
  int ndeq_ = 0;
  int E_ = 0, I_ = 0, H_ = 0, k_ = 0;
  size_t off_dn_ = 0, off_sgu_ = 0, off_sdn_ = 0, blob_ = 0, wbytes_ = 0;
  std::unique_ptr<datapath::ExpertCache> cache_;
  std::unique_ptr<CpuPool> pool_;
  // per-step pinned buffers
  int cap_rows_ = 0;
  int* h_idx_ = nullptr;
  int* h_idx_next_ = nullptr;
  bf16_t* h_x_ = nullptr;
  float* h_y_ = nullptr;     // CPU results [P][H]
  uint8_t* h_sel_ = nullptr; // [P]
  kern::MoeEntry* h_ent_ = nullptr;
  int ent_cap_ = 0;
  hipEvent_t ev_route_ = nullptr;
};

}  // namespace korat::llm
