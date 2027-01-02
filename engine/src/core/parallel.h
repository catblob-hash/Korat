// f(i) for i < n on up to T threads (0: as many as the machine has, at most 16), the calls handed out one after the other
#pragma once
#include <algorithm>
#include <atomic>
#include <exception>
#include <mutex>
#include <thread>
#include <vector>

namespace korat {

template <class F>
void parallel_for(int64_t n, int T, F&& f) {
  if (T <= 0) T = (int)std::clamp(std::thread::hardware_concurrency(), 1u, 16u);
  T = (int)std::min<int64_t>(T, n);
  std::atomic<int64_t> next{0};
  std::exception_ptr err;
  std::mutex mu;
  auto run = [&] {
    try {
      for (int64_t i; (i = next.fetch_add(1)) < n;) f(i);
    } catch (...) {
      std::lock_guard<std::mutex> l(mu);
      if (!err) err = std::current_exception();
      next = n;
    }
  };
  std::vector<std::thread> t;
  for (int k = 1; k < T; k++) t.emplace_back(run);
  run();
  for (auto& x : t) x.join();
  if (err) std::rethrow_exception(err);
}
// f(begin, end) for pieces of at least `least` of n
template <class F>
void parallel_ranges(int64_t n, int64_t least, F&& f) {
  if (n <= 0) return;
  const int64_t T = std::clamp<int64_t>(std::thread::hardware_concurrency(), 1, 16), piece = std::max<int64_t>(least, (n + T * 4 - 1) / (T * 4)), k = (n + piece - 1) / piece;
  parallel_for(k, 0, [&](int64_t i) { f(i * piece, std::min(n, (i + 1) * piece)); });
}

}  // namespace korat
