// Device layer, runtime: GPU selection, the two streams, VRAM (weights via hipMalloc, scratch via a caching
// allocator). Which GPU was selected (gpu.h) and the kernels' launch branches on it (tune.h) sit next to this file.
#pragma once
#include <string>
#include "core/common.h"

namespace korat {

struct Device {
  int id = -1;
  std::string name, arch;
  size_t total_mem = 0;
  hipStream_t stream = nullptr;   // main compute stream
  hipStream_t copy = nullptr;     // H2D copy stream (used by the data path)
  hipMemPool_t pool = nullptr;
};

Device& dev();
// Selects the first GPU whose gfx name starts with want_arch; empty = the first GPU the loaded GPU module has code for
// (its CMake GPU_ARCH, device::built_for). Also selects it as the key of the device branches (device/gpu.h).
void device_init(const std::string& want_arch = "");
size_t device_free_mem();
void device_trim();  // release cached activation memory back to the driver
size_t scratch_peak_reset();  // high-water mark of scratch memory in use since the last call (and restart it)
size_t scratch_in_use();
size_t scratch_size_class(size_t bytes);  // what a scratch DBuf of `bytes` takes from the pool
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
};

template <class T>
DBuf dalloc(size_t n, bool scratch = true) { return DBuf(n * sizeof(T), scratch); }

}  // namespace korat
