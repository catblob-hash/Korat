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

// Page-locked host memory: anonymous (transparent huge) pages registered with HIP, ~4x faster to allocate and
// ~40x faster to free than hipHostMalloc (falls back to it). Free with pinned_free.
void* pinned_alloc(size_t bytes);
void* pinned_try_alloc(size_t bytes);  // nullptr when the OS will not page-lock that much more (pinned_alloc fails)
void pinned_free(void* p);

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

// Allocates `count` pinned buffers of `bytes` each on a background thread, in order: page-locking the ~8 GB of
// host images of streamed DiT blocks takes ~1 s and needs nothing from the load it overlaps. take(i) waits for
// buffer i and hands it over (free it with pinned_free); buffers not taken are freed on destruction.
class PinnedPrealloc {
 public:
  PinnedPrealloc() = default;
  PinnedPrealloc(const PinnedPrealloc&) = delete;
  PinnedPrealloc& operator=(const PinnedPrealloc&) = delete;
  ~PinnedPrealloc();
  void start(size_t bytes, int count);
  void* take(int i);
  // null when the host could not spare buffer i (the caller reads that block from the model file instead)
  void* try_take(int i);

 private:
  std::thread th_;
  std::mutex mu_;
  std::condition_variable cv_;
  std::vector<void*> bufs_;
  int ready_ = 0;
  bool stop_ = false;
  bool said_ = false;
  std::string err_;
};

}  // namespace korat
