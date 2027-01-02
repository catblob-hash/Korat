// Data path: synchronous host <-> device copies on the main stream (small buffers: indices, tables, results).
// Bulk weight traffic goes through the Uploader (uploader.h).
#pragma once
#include <vector>
#include "runtime/runtime.h"

namespace korat {

void h2d(void* dst, const void* src, size_t bytes);
void d2h(void* dst, const void* src, size_t bytes);
template <class T>
DBuf upload(const std::vector<T>& v, bool scratch = true) {
  DBuf b(v.size() * sizeof(T), scratch);
  if (!v.empty()) h2d(b.get(), v.data(), v.size() * sizeof(T));
  return b;
}
template <class T>
std::vector<T> download(const void* p, size_t n) {
  std::vector<T> v(n);
  d2h(v.data(), p, n * sizeof(T));
  return v;
}

}  // namespace korat
