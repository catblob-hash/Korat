// Data path: VRAM buffers moved out when VRAM is short (cached K / V of past chunks), into pinned host memory and from
// there into the spill file when host memory is short. The tier is a HostClient: under RAM pressure it spills the
// buffers read most recently first (they are read in a fixed cycle, so those are needed last), and when RAM frees up
// it reads the others back, soonest needed first, as far as they are worth it (seconds of NVMe reading saved per
// second per byte, like every other client).
#pragma once
#include <atomic>
#include <memory>
#include <mutex>
#include <string>
#include <vector>
#include "runtime/datapath/hostmem.h"
#include "runtime/datapath/pinned.h"
#include "runtime/datapath/rates.h"
#include "runtime/datapath/spill.h"

namespace korat::datapath {

class Offload;

// a buffer moved out of VRAM, in pinned host memory or in the spill file; its owner holds it (destroying it frees
// either)
class OffBuf {
 public:
  ~OffBuf();
  OffBuf(const OffBuf&) = delete;
  OffBuf& operator=(const OffBuf&) = delete;
  size_t size() const { return bytes_; }

 private:
  friend class Offload;
  OffBuf(Offload* t, size_t bytes) : tier_(t), bytes_(bytes) {}
  Offload* tier_;
  size_t bytes_;
  PinnedBuf host_;      // 4 KB multiple
  int64_t spill_ = -1;  // offset in the tier's spill file
  uint64_t last_ = 0;   // read clock
};
using OffRef = std::unique_ptr<OffBuf>;

// a device buffer that may move out (then `out` is set and `dev` reset)
struct HostBacked {
  DBuf* dev;
  OffRef* out;
};

class Offload : public HostClient {
 public:
  explicit Offload(std::string name) : name_(std::move(name)), spill_(name_), stage_(name_ + " staging") {}
  ~Offload() override;
  Offload(const Offload&) = delete;
  Offload& operator=(const Offload&) = delete;
  // Moves groups out of VRAM, each whole, in the order given, until `need` bytes of VRAM are free (all: every group):
  // into pinned host memory while RAM has room above the governor's high watermark, else into the spill file.
  // Returns the bytes moved.
  size_t offload(const std::vector<std::vector<HostBacked>>& groups, size_t need, bool all);

  // Reading moved-out buffers. Nothing moves while a Read is open; ptr() serves a buffer's bytes for copies queued on
  // st_main() (a spilled one is read back into staging that lives until those copies are done). end() (or the
  // destructor) once the copies are queued.
  class Read {
   public:
    explicit Read(Offload& t);
    ~Read() { end(); }
    Read(const Read&) = delete;
    Read& operator=(const Read&) = delete;
    const void* ptr(OffBuf& b);
    void end();

   private:
    Offload* t_;
    std::vector<PinnedBuf> tmp_;
    size_t bytes_ = 0;
    bool open_ = true;
  };

  const char* host_name() const override { return name_.c_str(); }
  size_t host_bytes() const override { return host_b_; }
  double host_victim_value() override;
  double host_grow_value() override;
  size_t host_want() override { return spill_b_; }
  size_t host_shrink(size_t bytes) override;
  size_t host_grow(size_t bytes) override;

 private:
  friend class OffBuf;
  void drop(OffBuf* b);
  void free_pend();      // lock held
  double value() const;  // per byte held
  std::string name_;
  std::recursive_mutex mu_;  // bufs_ and their state; held by an open Read
  std::vector<OffBuf*> bufs_;
  SpillFile spill_;
  PinnedStage stage_;  // device -> spill file
  hipEvent_t ev_ = nullptr;  // after the copies of the latest Read
  bool ev_set_ = false;
  std::vector<PinnedBuf> pend_;  // earlier Reads' staging, freed once ev_ is done
  std::atomic<size_t> host_b_{0}, spill_b_{0};
  mutable std::mutex vmu_;  // reads_
  EventRate reads_;         // bytes read per second
  uint64_t clock_ = 0;
  bool reg_ = false;
};

}  // namespace korat::datapath
