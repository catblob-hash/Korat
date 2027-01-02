// Kernels that read weights as they lie coded. The data path moves bytes and knows no kernel, a kernel computes and knows no data path; this is all they know of each other:
//   - for the data path a kernel is one number: how much longer the GPU takes for a unit of weights that comes coded than for the same unit as it is (averaged per byte in worth.h Work::coded). Units come
//     in pieces, and a piece has a latency that does not shrink with it (sched/unpack.h). A decoder launched in front of the model's own kernels has one, a product with the decoding woven into it has another. They are two kernels for one job, and which of them runs is settled as between any two: by the shorter pass;
//   - for a kernel memory answers when it likes. It is started on bytes that have come, wherever they were before, and nothing in it may rest on how soon a read comes back, its own or another workgroup's
//     (the step kernel's roster did, tests/test_seg_beside.cpp).
#pragma once
#include <hip/hip_runtime.h>
#include <atomic>
#include <cstdint>
#include <utility>
#include <vector>
#include "runtime/datapath/codec/coded.h"

namespace korat::datapath {

class CodedKernel {
 public:
  virtual ~CodedKernel() = default;
  // Seconds for a unit, first by size alone, then by the launches the unit actually needs.
  virtual double seconds(double bytes) const = 0;
  virtual double seconds(const Coded& c) const = 0;
  // Piece n of c has come to `at`; the image its weights belong to begins at `to`. What is queued on st behind this finds them there
  virtual void launch(const Coded& c, size_t n, const uint8_t* at, uint8_t* to, hipStream_t st) = 0;
};

// The decoder (ggz) as launches of its own: for every model's kernels, whatever they read
class Decoder : public CodedKernel {
 public:
  void start(hipStream_t st);  // its memory on the card
  double seconds(double bytes) const override;
  double seconds(const Coded& c) const override;
  void launch(const Coded& c, size_t n, const uint8_t* at, uint8_t* to, hipStream_t st) override;
  // Timed on c's first piece, which lies at `from` (page-locked), again and again out of a and into b (room for a piece each), alone: 12 ms on all of it, for the clock has to come up, then a moment each on a
  // half, a quarter .. of it down to one workgroup's chunks. What was seen goes to rate::decode_saw
  // -> (bytes of weights a launch decodes, seconds), the largest first
  std::vector<std::pair<double, double>> time(const Coded& c, const uint8_t* from, uint8_t* a, uint8_t* b, hipStream_t st);
  bool first();  // true once: nobody has timed it yet
  uint32_t* damage() const { return err_; }  // on the card: not 0 when a chunk did not decode

 private:
  uint32_t* err_ = nullptr;
  std::atomic<bool> asked_{false};
  // On the coded link's thread only. The sampled launch is independent of the unit being planned.
  Timer sampled_;
  hipEvent_t from_ = nullptr, to_ = nullptr;
  sched::UnpackLaunch pending_;
  unsigned turn_ = 0;
};

}  // namespace korat::datapath
