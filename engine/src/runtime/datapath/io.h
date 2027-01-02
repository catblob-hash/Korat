// Data path: background workers for blocking IO (NVMe reads of MoE experts and n-gram rows): jobs run in FIFO order
// on `threads` threads. The destructor runs the jobs still queued, then joins.
#pragma once
#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <functional>
#include <mutex>
#include <thread>
#include <vector>

namespace korat::datapath {

class IoPool {
 public:
  explicit IoPool(int threads);
  ~IoPool();
  IoPool(const IoPool&) = delete;
  IoPool& operator=(const IoPool&) = delete;
  void submit(std::function<void()> job);

 private:
  std::vector<std::thread> th_;
  std::mutex mu_;
  std::condition_variable cv_;
  std::vector<std::function<void()>> q_;
  size_t head_ = 0;
  bool stop_ = false;
};

// os::pread / os::pwrite for any host memory: direct I/O that cannot reach it (pinned.h pinned_direct_io) goes through a
// buffer of the calling thread, at most kIoBounce bytes a call (then fewer than asked for are read or written)
constexpr size_t kIoBounce = (size_t)4 << 20;
int64_t read_at(int fd, void* dst, size_t n, uint64_t off);
int64_t write_at(int fd, const void* src, size_t n, uint64_t off);
// `n` bytes of ordinary memory at a 4 KB boundary, the calling thread's; the next call may move it
uint8_t* thread_buffer(size_t n);

// [off, off + len) of fd into dst, read_at until done; false on a read error or end of file
bool read_full(int fd, void* dst, size_t len, uint64_t off);

// Byte ranges of files read into one buffer by an IoPool (NVMe: many reads in flight), `per` ranges a job in FIFO
// order; wait() returns once every range landed. Keep the object alive (and in place) until then.
class RangeReads {
 public:
  struct Range {
    int fd;
    uint64_t off;
    size_t len;
    size_t dst;  // offset in the buffer
  };
  void start(IoPool& io, uint8_t* dst, std::vector<Range> ranges, size_t per);
  void wait() const;

 private:
  std::vector<Range> r_;
  uint8_t* dst_ = nullptr;
  std::atomic<int> left_{0};
};

}  // namespace korat::datapath
