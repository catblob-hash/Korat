#include "runtime/datapath/io.h"
#include <algorithm>
#include <cstring>
#include "core/common.h"
#include "core/os.h"
#include "runtime/datapath/pinned.h"
#include "runtime/datapath/shape.h"

namespace korat::datapath {

IoPool::IoPool(int threads) {
  for (int i = 0; i < threads; i++)
    th_.emplace_back([this] {
      for (;;) {
        std::function<void()> job;
        {
          std::unique_lock<std::mutex> l(mu_);
          cv_.wait(l, [&] { return stop_ || head_ < q_.size(); });
          if (head_ >= q_.size()) return;
          job = std::move(q_[head_++]);
          if (head_ == q_.size()) {
            q_.clear();
            head_ = 0;
          }
        }
        job();
      }
    });
}

IoPool::~IoPool() {
  {
    std::lock_guard<std::mutex> g(mu_);
    stop_ = true;
  }
  cv_.notify_all();
  for (auto& t : th_) t.join();
}

void IoPool::submit(std::function<void()> job) {
  {
    std::lock_guard<std::mutex> g(mu_);
    q_.push_back(std::move(job));
  }
  cv_.notify_one();
}

uint8_t* thread_buffer(size_t n) {
  thread_local std::vector<uint8_t> b;
  if (b.size() < n + 4096) {
    b.clear();
    b.resize(n + 4096);
  }
  return (uint8_t*)align_up((size_t)(uintptr_t)b.data(), 4096);
}

int64_t read_at(int fd, void* dst, size_t n, uint64_t off) {
  if (pinned_direct_io(dst) || !os::past_cache(fd)) return os::pread(fd, dst, n, off);
  n = std::min(n, kIoBounce);
  uint8_t* b = thread_buffer(n);
  const int64_t r = os::pread(fd, b, n, off);
  if (r > 0) stream_copy(dst, b, (size_t)r);
  return r;
}

int64_t write_at(int fd, const void* src, size_t n, uint64_t off) {
  if (pinned_direct_io(src) || !os::past_cache(fd)) return os::pwrite(fd, src, n, off);
  n = std::min(n, kIoBounce);
  uint8_t* b = thread_buffer(n);
  memcpy(b, src, n);
  return os::pwrite(fd, b, n, off);
}

bool read_full(int fd, void* dst, size_t len, uint64_t off) {
  size_t done = 0;
  while (done < len) {
    const int64_t r = read_at(fd, (uint8_t*)dst + done, len - done, off + done);
    if (r <= 0) return false;
    done += (size_t)r;
  }
  return true;
}

void RangeReads::start(IoPool& io, uint8_t* dst, std::vector<Range> ranges, size_t per) {
  r_ = std::move(ranges);
  dst_ = dst;
  per = std::max<size_t>(per, 1);
  const size_t n = r_.size();
  left_.store((int)((n + per - 1) / per), std::memory_order_relaxed);
  for (size_t a = 0; a < n; a += per) {
    const size_t b = std::min(n, a + per);
    io.submit([this, a, b] {
      for (size_t i = a; i < b; i++) (void)read_full(r_[i].fd, dst_ + r_[i].dst, r_[i].len, r_[i].off);
      left_.fetch_sub(1, std::memory_order_release);
    });
  }
}

void RangeReads::wait() const {
  while (left_.load(std::memory_order_acquire) > 0) std::this_thread::yield();
}

}  // namespace korat::datapath
