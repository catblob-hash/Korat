// Data path: transfer rates of this machine, measured here instead of carried over from the box the engine was tuned
// on. The scheduler's cost branches (CPU vs PCIe for an expert, what a byte in RAM saves) use these.
#pragma once
#include <cstddef>
#include <cstdint>

namespace korat::datapath::rate {

double h2d();   // pinned host -> device, bytes/s (64 MB copies, measured on first use; KORAT_H2D_GBS overrides)
double ram();   // host memory read bandwidth of the CPU (all cores, measured on first use; KORAT_RAM_GBS overrides)
// sustained NVMe reads, bytes/s: what the data path's large reads have achieved lately (5 GB/s until observed)
double nvme();
void nvme_observe(size_t bytes, double seconds);

}  // namespace korat::datapath::rate

namespace korat::datapath {

// How much of something happens per second (passes of a weight stream, bytes read from a tier), averaged over the
// last `window` seconds and fading while nothing happens. Events are timed where the host issues them, which runs
// ahead of the GPU in bursts: an average of amounts (not of 1 / interval) is what bursts leave intact. Not locked.
class EventRate {
 public:
  explicit EventRate(double window_s = 30) : tau_(window_s) {}
  void add(double amount, int64_t now_ns);
  double get(int64_t now_ns) const;  // per second
  void reset() { r_ = 0, first_ = last_ = 0; }

 private:
  double tau_, r_ = 0;
  int64_t first_ = 0, last_ = 0;
};

}  // namespace korat::datapath
