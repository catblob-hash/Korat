// CPU side of the MoE: a persistent worker pool and AVX-512 (BF16 dot product) expert kernels. Experts computed
// here are the ones whose weights sit in host RAM and that only a few tokens use: the matvecs then run at RAM
// bandwidth, the same cost as moving the weights over PCIe, without the round trip.
#pragma once
#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <functional>
#include <mutex>
#include <thread>
#include <vector>
#include "arch/kernels.h"

namespace korat::llm {

class CpuPool {
 public:
  explicit CpuPool(int threads);
  ~CpuPool();
  int threads() const { return (int)th_.size() + 1; }
  // fn(i) for i in [0, n), the calling thread participates; returns when all are done
  void run(int n, const std::function<void(int)>& fn);

 private:
  void worker();
  std::vector<std::thread> th_;
  std::mutex mu_;
  std::condition_variable cv_;
  const std::function<void(int)>* fn_ = nullptr;
  int n_ = 0;
  std::atomic<int> next_{0}, done_{0};
  uint64_t gen_ = 0;
  bool stop_ = false;
};

// y[t][r] = sum_k x[t][k] w[r][k] (* sw[r]) for rows r in [r0, r1), t < n (n <= 64); x bf16 [n][ldx],
// weights in wt (row stride K elements), y fp32 [n][ldy]. gs > 0 (int4 only): one scale per (row, gs columns),
// sw [rows][K / gs], each group's dot product scaled in fp32 (same arithmetic as the GPU GEMV).
void cpu_matvec(const void* w, kern::DT wt, const float* sw, int K, int r0, int r1, const bf16_t* x, int64_t ldx, int n,
                float* y, int64_t ldy, int gs = 0);
// h[t][f] = bf16(silu(g) * u) with gate / up rows interleaved as [16 gate | 16 up] (row pairs of output f), for
// outputs f in [f0, f1)
void cpu_swiglu(const void* w, kern::DT wt, const float* sw, int K, int f0, int f1, const bf16_t* x, int64_t ldx, int n,
                bf16_t* h, int64_t ldh, int gs = 0);
bool cpu_has_avx512bf16();

}  // namespace korat::llm
