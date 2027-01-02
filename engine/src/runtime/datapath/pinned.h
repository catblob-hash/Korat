// Data path: page-locked host memory (the staging side of every H2D / D2H copy that should run at link speed).
#pragma once
#include <condition_variable>
#include <mutex>
#include <string>
#include <thread>
#include <vector>
#include "core/common.h"
#include "runtime/datapath/hostmem.h"
#include "runtime/runtime.h"

namespace korat {

// Host memory the copy engines reach. Linux has two kinds:
// - the GPU driver's own pages (amdgpu's GTT), as long as the driver has some to give (about half the RAM, the other
//   programs' share and a reserve taken off): Linux never moves them;
// - past that, ordinary pages registered with HIP. They stay movable: whenever Linux moves one (it compacts memory all
//   the time once the page cache has filled the RAM), the driver takes every queue of the process off the card, looks
//   the pages up again and puts the queues back, and nothing runs for 0.02 - 18 s (README; os::gpu_stopped_ms counts it).
// Windows: registered pages, which its driver really locks. Free with pinned_free.
void* pinned_alloc(size_t bytes);
void* pinned_try_alloc(size_t bytes);  // nullptr when the OS will not page-lock that much more (pinned_alloc fails)
void pinned_free(void* p);
// Page-locked memory that direct I/O reaches too: what the drive reads into it goes up from where it lies, and crosses RAM twice, not four times (into an ordinary buffer, out of it, into the driver's pages, out of them).

// nullptr where so many are not to be had; pinned_direct_io tells the two kinds apart
void* pinned_huge_alloc(size_t bytes);
// Whether pinned_alloc(bytes) would come from the driver's pages (true where there is only one kind of memory). One
// registered block is enough for Linux to stop the queues, so what can do without asks first: a RAM tier that grows, a
// streamed block the model file has too. Those take registered pages only where doing without costs clearly more:
bool pinned_unmoved(size_t bytes);
size_t pinned_unmoved_left();  // about so many bytes would
constexpr size_t kWorthRegistering = (size_t)2 << 30;  // streamed blocks that would all be read from the drive in every pass
// bytes given to pinned_free that are still on their way back to the system: HIP frees the driver's pages only once
// everything queued on the GPU is done, so with a busy GPU that happens in the background
size_t pinned_going();
// false: direct I/O cannot reach the memory at p (the driver's own pages: EFAULT). Reads and writes past the page cache
// go through ordinary memory then (io.h read_at / write_at); buffered ones, the CPU and the copy engines take it as it is
bool pinned_direct_io(const void* p);

// owning page-locked host buffer
class PinnedBuf {
 public:
  PinnedBuf() = default;
  explicit PinnedBuf(size_t n) : p_(pinned_alloc(n)), n_(n) {}
  ~PinnedBuf() {
    if (p_) pinned_free(p_);
  }
  PinnedBuf(const PinnedBuf&) = delete;
  PinnedBuf& operator=(const PinnedBuf&) = delete;
  PinnedBuf(PinnedBuf&& o) noexcept : p_(o.p_), n_(o.n_) { o.p_ = nullptr; o.n_ = 0; }
  PinnedBuf& operator=(PinnedBuf&& o) noexcept {
    if (this != &o) {
      if (p_) pinned_free(p_);
      p_ = o.p_; n_ = o.n_;
      o.p_ = nullptr; o.n_ = 0;
    }
    return *this;
  }
  void* get() const { return p_; }
  size_t size() const { return n_; }
  explicit operator bool() const { return p_ != nullptr; }

 private:
  void* p_ = nullptr;
  size_t n_ = 0;
};

// A pinned staging buffer that only grows (page-locking is slow: the capacity is kept, with a quarter to spare). It is
// in use from reserve() to done(); when RAM is short the HostMem governor takes it back once it has sat idle for 30 s
// (the next reserve() pins it again).
class PinnedStage : public datapath::HostClient {
 public:
  explicit PinnedStage(std::string name = "staging buffer") : name_(std::move(name)) {}
  ~PinnedStage() override;
  PinnedStage(const PinnedStage&) = delete;
  PinnedStage& operator=(const PinnedStage&) = delete;
  uint8_t* reserve(size_t bytes);
  void done(hipStream_t st);  // free to go once the copies queued on st so far are done (nullptr: none are queued)
  uint8_t* get() const { return (uint8_t*)b_.get(); }
  // reserve() for a scope, done(st) at its end
  class Use {
   public:
    Use(PinnedStage& s, size_t bytes, hipStream_t st) : s_(s), st_(st), p_(s.reserve(bytes)) {}
    ~Use() { s_.done(st_); }
    Use(const Use&) = delete;
    Use& operator=(const Use&) = delete;
    uint8_t* get() const { return p_; }

   private:
    PinnedStage& s_;
    hipStream_t st_;
    uint8_t* p_;
  };

  const char* host_name() const override { return name_.c_str(); }
  size_t host_bytes() const override;
  double host_victim_value() override;
  double host_grow_value() override { return 0; }
  size_t host_want() override { return 0; }
  size_t host_shrink(size_t bytes) override;
  size_t host_grow(size_t) override { return 0; }

 private:
  bool idle() const;  // lock held
  std::string name_;
  mutable std::mutex mu_;
  PinnedBuf b_;
  bool busy_ = false;
  hipEvent_t ev_ = nullptr;
  bool pend_ = false;  // copies before ev_ may still use the buffer
  int64_t last_ns_ = 0;
  bool reg_ = false;
};

}  // namespace korat
