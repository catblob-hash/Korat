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

// [off, off + len) of fd into dst, pread until done; false on a read error or end of file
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
