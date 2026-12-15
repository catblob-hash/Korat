// Routed experts of DeepSeek-V4.1: the compute half. Where the experts live and how their bytes reach VRAM is the data
// path's expert cache (runtime/datapath/moe/cache.h); this class sorts a call's (token, expert) pairs, asks the cache for
// the experts, and computes them in device memory as they land (FP4 GEMVs for decode, MXFP4 GEMMs for the layer-major
// prefill), adding them per token in expert-id order.
//
// An expert = w1, w3 [2304][5120] and w2 [5120][2304] in MXFP4 (e2m1 codes + e8m0 scale per 32 along K), 18.8 MB.
// Slot layout: [w1 codes | w3 codes] [w2 codes] [w1 scales | w3 scales] [w2 scales], so w1 + w3 is one [4608][5120]
// FP4 matrix for a single GEMV.
#pragma once
#include <memory>
#include <string>
#include <vector>
#include "ds4/ds4.h"
#include "runtime/datapath/moe/cache.h"

namespace korat::ds4 {

using ExpertStats = datapath::ExpertStats;

class Experts {
 public:
  // ram_cap > 0: the RAM tier at most this many bytes (else it follows the host's free memory)
  Experts(const Ckpt& ck, const Config& c, int layers, const RunOpts& o, size_t vram_budget, size_t ram_cap);
  ~Experts();
  // y[t] += sum_j w[t][j] expert_{idx[t][j]}(xq[t]) for T tokens; experts in increasing id order per token.
  // xq: act-quantised ffn input [T][ldx] bf16 (device); idx / w: host [T][topk]; y fp32 [T][ldy] (device).
  void forward(int layer, const bf16_t* xq, int64_t ldx, const int* idx, const float* w, int T, float* y, int64_t ldy);
  // one token (fused decode path): expert j of the token in increasing id order -> eo(j) [dim] bf16; the caller adds
  // them (hc_dec's MoE combine). xq: act-quantised ffn input (device); idx / w: host [topk]
  void forward_dec(int layer, const bf16_t* xq, const int* idx, const float* w);
  const bf16_t* eo(int j) const { return eo_.as<bf16_t>() + (size_t)j * c_.dim; }
  // hint: these experts of `layer` will probably be needed soon (start NVMe reads now)
  void prefetch(int layer, const int* experts, int n) { cache_.prefetch(layer, experts, n); }
  // candidates for the NVMe idle window after the next forward's misses: experts of `layer`, best first
  void set_idle_prefetch(int layer, const int* ranked, int n, int max_reads) {
    cache_.set_idle_prefetch(layer, ranked, n, max_reads);
  }
  // read the whole layer into RAM (layer-major prefill; only when RAM holds two layers now)
  void prefetch_layer(int layer) { cache_.prefetch_layer(layer); }
  // current token position: the time base of the LRFU scores
  void set_now(int64_t pos) { cache_.set_now(pos); }
  ExpertStats& stats() { return cache_.stats(); }
  std::string desc() const { return cache_.desc(); }
  static constexpr size_t kC13 = uint64_t(2304) * 2560 * 2, kC2 = uint64_t(5120) * 1152, kS13 = uint64_t(2304) * 160 * 2, kS2 = uint64_t(5120) * 72;
  static constexpr size_t kOffC2 = kC13, kOffS13 = kC13 + kC2, kOffS2 = kOffS13 + kS13, kBytes = kOffS2 + kS2;

 private:
  kern::ds4::W w13(const uint8_t* b) const;  // views of an expert in the slot layout (device)
  kern::ds4::W w2(const uint8_t* b) const;
  void read_shards(int layer, int e, uint8_t* dst);

  const Ckpt& ck_;
  Config c_;
  RunOpts o_;
  datapath::ExpertCache cache_;
  // scratch
  DBuf xg_, gu_, hq_, eo_, wdev_, rows_dev_, deq_, dbad_, cnt_;
  int cap_rows_ = 0;
  int* h_pin_rows_ = nullptr;  // in pin_ (a forward call): [cap_rows_] rows, [cap_rows_] pair index
  float* h_pin_w_ = nullptr;   // in pin_: [cap_rows_]
  PinnedStage pin_{"DS4 expert rows"};
};

}  // namespace korat::ds4
