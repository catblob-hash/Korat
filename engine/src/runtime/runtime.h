// Device layer, runtime: GPU selection, the two streams, VRAM (weights via hipMalloc, scratch via a caching
// allocator). Which GPU was selected (gpu.h) and the kernels' launch branches on it (tune.h) sit next to this file.
#pragma once
#include <mutex>
#include <map>
#include <memory>
#include <string>
#include "core/common.h"

namespace korat {

struct Device {
  int id = -1;
  std::string name, arch;
  size_t total_mem = 0;
  hipStream_t stream = nullptr;   // main compute stream
  hipStream_t copy = nullptr;     // H2D copy stream (used by the data path; a copy_stream())
  hipMemPool_t pool = nullptr;
};

Device& dev();
// Streams for copies that run beside the main stream. HIP puts streams on a few hardware queues, the driver those on two
// pipes. While a copy runs, its stream's queue sits blocked on it (an event recorded behind it): if that queue shares a pipe
// with the main stream's, every launch of the main stream takes 30-130 us longer (H3 with 21 of 50 blocks streamed: 7% of the
// sampling); on the main stream's own queue the main stream stands still. So streams are timed beside the main stream and one
// that does not hold it up is taken. The driver deals the queues out again now and then (mostly around a model's load, when
// memory it had mapped goes away): whoever copies beside a job's launches keeps a HoldWatch and asks for another stream when it
// tells so.
hipStream_t copy_stream();
constexpr size_t kCopyProbe = 16ull << 20;  // copied while the launches run: about 0.3 ms, longer than they take when nothing holds them up
// s, or a better one in its place. Waits for s and the main stream; copies kCopyProbe bytes from `from` (page-locked) to `to`
// (0.4 ms), or, given less, between buffers of its own (4 ms).
hipStream_t copy_stream_check(hipStream_t s, void* to = nullptr, const void* from = nullptr, size_t bytes = 0);
// Such a stream, and one for launches beside its copies and the main stream's: on a hardware queue that is neither's, so that they run while a copy keeps the first one
// blocked (else they take turns with the copies: 32 instead of 53 GB/s on the link, codec/coded.h) and do not stand in the main stream's way. Nothing may ever wait
// for a copy in it: that would hold the main stream up. Those given (or null) are looked at again; waits for them and for the main stream (3 - 15 ms).
// -> others took their place
bool copy_stream_pair(hipStream_t& copies, hipStream_t& launches);
void copy_stream_give(hipStream_t s);  // back, for the next one who asks
// The one stream for launches beside the main stream's: decoders of weights. One for all of them, for HIP has four hardware queues, and streams that share one take turns:
// a fifth queue would share the main stream's or the copies'.
// copy_stream_pair with it as the one for launches. Waits for it
bool side_pair(hipStream_t& copies, hipStream_t& launches);
class HoldWatch {
 public:
  ~HoldWatch();
  void mark();      // the main stream, now that a copy beside it starts: a few small launches between two time stamps (0.1 ms)
  bool held_up();   // the last mark ran while something held the main stream up; tells once
 private:
  hipEvent_t ev_[2] = {nullptr, nullptr};
  bool on_ = false;
};
// Selects the first GPU whose gfx name starts with want_arch; empty = the first GPU the loaded kernel library has code for
// (its CMake GPU_ARCH, device::built_for). Also selects it as the key of the device branches (device/gpu.h).
void device_init(const std::string& want_arch = "");
// HIP's allocations and hipHostFree. That call looks its address up once for every device HIP lists; with two of them (a CPU's graphics beside the card) a block that

// blocks). So with more than one device hip_host_free runs alone, the allocations beside each other. The backend shows an engine on Linux only its own GPU.
hipError_t hip_malloc(void** p, size_t bytes);
hipError_t hip_host_malloc(void** p, size_t bytes, unsigned flags = hipHostMallocDefault);
void hip_host_free(void* p, bool wait = false);  // wait: for what the GPU has been given, before it keeps the others waiting (hipHostFree does so too)
size_t device_free_mem();
size_t scratch_cached();  // scratch blocks kept for reuse (counted free by device_free_mem)
bool is_oom(const std::exception& e);  // a DBuf that did not fit
// Past the free VRAM the driver does not fail allocations at once: it moves buffers to system memory (os::gpu_vram_free),
// where the kernels read them over PCIe. While a RoomScope lives, a scratch DBuf fails instead: its owner makes room and
// starts the work over.
struct RoomScope {
  RoomScope();
  ~RoomScope();
  RoomScope(const RoomScope&) = delete;
  RoomScope& operator=(const RoomScope&) = delete;
};
void device_trim();  // release cached activation memory back to the driver
size_t scratch_peak_reset();  // high-water mark of scratch memory in use since the last call (and restart it)
size_t scratch_in_use();
size_t scratch_size_class(size_t bytes);  // what a scratch DBuf of `bytes` takes from the pool
// Pieces of one block, the lowest free offset first
class SpanHeap {
 public:
  size_t take(size_t bytes);  // offset of a piece (the block grows as it has to)
  void give(size_t off, size_t bytes);
  size_t top() const { return top_; }  // the most the block has had to be
  static size_t round(size_t bytes) { return (bytes + 65535) & ~size_t(65535); }

 private:
  std::map<size_t, size_t> holes_;  // offset -> bytes, below end_
  size_t end_ = 0, top_ = 0;
};
// What a piece of work would take, without doing it: while a ScratchDry lives, this thread's new scratch DBufs hold no
// memory and only take their place in a SpanHeap. The code under it launches nothing (it asks scratch_dry()).
class ScratchDry {
 public:
  ScratchDry();
  ~ScratchDry();
  ScratchDry(const ScratchDry&) = delete;
  ScratchDry& operator=(const ScratchDry&) = delete;
  size_t peak() const { return heap_.top(); }

 private:
  friend class DBuf;
  SpanHeap heap_;
  ScratchDry* up_;
};
bool scratch_dry();
// One block of `bytes` for the scratch DBufs this thread makes while it lives: work that made the same ones under a
// ScratchDry finds each at the same offset, so a block of its peak() holds them all and the card gives no more than that
// (the pool keeps blocks per size: work whose sizes change as it goes leaves it with several times its peak). What does
// not fit comes from the pool.
class ScratchArena {
 public:
  explicit ScratchArena(size_t bytes);
  ~ScratchArena();
  ScratchArena(const ScratchArena&) = delete;
  ScratchArena& operator=(const ScratchArena&) = delete;

 private:
  friend class DBuf;
  struct Block;
  std::shared_ptr<Block> block_;  // (a DBuf that outlives the arena keeps it)
  ScratchArena* up_;
};
// Work queued for a persistent decode segment (runtime/seg.h) on this thread: launched before anything else uses the
// main stream, so every user of the stream must get it through st_main()
extern thread_local bool g_seg_pending;
void seg_flush();
inline hipStream_t st_main() {
  if (__builtin_expect(g_seg_pending, 0)) seg_flush();
  return dev().stream;
}
void sync();

// Owning device buffer. Weights use hipMalloc; scratch uses the stream-ordered pool.
class DBuf {
 public:
  DBuf() = default;
  explicit DBuf(size_t bytes, bool scratch = true);
  ~DBuf();
  DBuf(const DBuf&) = delete;
  DBuf& operator=(const DBuf&) = delete;
  DBuf(DBuf&& o) noexcept { *this = std::move(o); }
  DBuf& operator=(DBuf&& o) noexcept;
  void* get() const { return p_; }
  size_t size() const { return n_; }
  template <class T>
  T* as() const { return (T*)p_; }
  explicit operator bool() const { return p_ != nullptr; }
  void reset();
  void zero();

 private:
  void* p_ = nullptr;
  size_t n_ = 0;
  bool scratch_ = true;
  bool dry_ = false;  // counted only (ScratchDry): p_ is its offset + 4096
  std::shared_ptr<ScratchArena::Block> in_;  // a piece of an arena's block
};

template <class T>
DBuf dalloc(size_t n, bool scratch = true) { return DBuf(n * sizeof(T), scratch); }

}  // namespace korat
