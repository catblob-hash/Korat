// Data path: transfer rates of this machine, measured here instead of carried over from the box the engine was tuned
// on. The scheduler's cost branches (CPU vs PCIe for an expert, what a byte in RAM saves) use these.
#pragma once
#include <cstddef>
#include <cstdint>

namespace korat::sched { struct UnpackLaunch; }

namespace korat::datapath::rate {

// All of these are learnt (links.h): under the name of the link or the card, from what the engine does with them, and kept between runs. KORAT_H2D_GBS, KORAT_RAM_GBS, KORAT_NVME_GBS fix one
double h2d();   // pinned host -> device, bytes/s: 64 MB copies when it is first asked for, then the streams' own
void h2d_saw(size_t bytes, double seconds);
// weights of streamed units, which cross the link coded (codec/coded.h): bytes of weights/s. share: coded bytes of one of theirs, about
// (matrices looked at: bf16 0.66, int8 0.87, int4 0.85, bf16 in 12 bits 0.88)
constexpr double kCoded16 = 0.66, kCoded = 0.87;
inline double weights(double share = kCoded) { return h2d() / share; }
double ram();   // host memory read bandwidth of the CPU (all cores, measured on first use)
// sustained reads of the drive that was read last, bytes/s, from the data path's own large reads (5 GB/s until there were any). fd: a file on it
double nvme();
void nvme_observe(int fd, size_t bytes, double seconds);
// Before the unit is coded, estimate its launches from the bytes of weights (codec/coded.h piece_chunks).
double decode(double bytes, int fit = 2);
// Once laid out, each launch has its own size and format. A launch costs at least the time of one chunk.
// The kernel library gives the first figure, then observations of this card correct it.
double decode_launch(sched::UnpackLaunch x);
void decode_saw(sched::UnpackLaunch x, double seconds);
// A read past the page cache, while this lives. What a drive gives is only seen with many reads in flight: they count from four on, each for as many as there were beside it
class DriveRead {
 public:
  DriveRead(int fd, size_t bytes);
  ~DriveRead();
  DriveRead(const DriveRead&) = delete;
  DriveRead& operator=(const DriveRead&) = delete;

 private:
  int fd_;
  size_t bytes_;
  int beside_;
  int64_t t0_;
};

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
