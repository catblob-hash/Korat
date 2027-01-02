#include "llm/expert_lora.h"
#include <cmath>
#include <cstring>
#include "core/common.h"
#include "core/os.h"
#include "core/parallel.h"

namespace korat::llm {

namespace {
// n numbers of a tensor from element `at` on, every `step`-th, as fp32
void take(const uint8_t* p, DT dt, int64_t at, int64_t step, int n, float* out) {
  if (dt == DT::F32) {
    const float* x = (const float*)p + at;
    if (step == 1) memcpy(out, x, (size_t)n * 4);
    else for (int i = 0; i < n; i++) out[i] = x[i * step];
  } else if (dt == DT::BF16) {
    const uint16_t* x = (const uint16_t*)p + at;
    for (int i = 0; i < n; i++) out[i] = bf2f(x[i * step]);
  } else {
    const _Float16* x = (const _Float16*)p + at;
    for (int i = 0; i < n; i++) out[i] = (float)x[i * step];
  }
}

// The instruction set is picked when it runs; no fma where there is one: every CPU gives the same bits
#if defined(__x86_64__) && defined(__linux__)
#define KORAT_CLONES __attribute__((target_clones("avx512f", "avx2", "default")))
#else
#define KORAT_CLONES
#endif

KORAT_CLONES void widen(const uint16_t* __restrict x, float* __restrict y, int n) {
  uint32_t* __restrict u = (uint32_t*)y;
  for (int i = 0; i < n; i++) u[i] = (uint32_t)x[i] << 16;
}
KORAT_CLONES void round_row(const float* __restrict x, uint16_t* __restrict y, int n) {  // (f2bf of finite numbers)
  const uint32_t* __restrict u = (const uint32_t*)x;
  for (int i = 0; i < n; i++) y[i] = (uint16_t)((u[i] + 0x7fffu + ((u[i] >> 16) & 1u)) >> 16);
}
// y += s x: the product is rounded, then the sum
KORAT_CLONES void axpy(float* __restrict y, const float* __restrict x, float s, int n) {
#pragma STDC FP_CONTRACT OFF
  for (int i = 0; i < n; i++) {
    const float p = s * x[i];
    y[i] = y[i] + p;
  }
}
}  // namespace

std::function<void(int, int, uint8_t*)> changed_experts(std::function<void(int, int, uint8_t*)> read, std::vector<std::vector<ExpertChange>> changes, int E, int H, int I, int U,
                                                        std::shared_ptr<const std::vector<int>> map, kern::Layout wl) {
  // An expert's columns of lora_B lie r E numbers apart in every row: read so, each expert would touch the whole matrix. Put by experts where that is no large part of the memory
  size_t all = 0;
  std::vector<ExpertChange*> todo;
  for (auto& v : changes)
    for (ExpertChange& c : v)
      if (c.one < 0) all += c.from->info(c.b).nbytes, todo.push_back(&c);
  const size_t ram = os::mem().total;
  if (all <= ram / 8) {
    parallel_for((int64_t)todo.size(), 0, [&](int64_t i) {
      ExpertChange& c = *todo[i];
      const TInfo& t = c.from->info(c.b);
      const uint8_t* const b = c.from->data(t);
      const size_t eb = t.nbytes / (size_t)t.numel(), rows = (size_t)t.shape[0], r = (size_t)c.r;
      auto to = std::make_shared<std::vector<uint8_t>>(t.nbytes);
      for (size_t n = 0; n < rows; n++)
        for (size_t q = 0; q < r; q++) {
          const uint8_t* const from = b + (n * r + q) * E * eb;
          for (size_t e = 0; e < (size_t)E; e++) memcpy(to->data() + ((e * rows + n) * r + q) * eb, from + e * eb, eb);
        }
      c.near = std::move(to);
    });
  } else {
    LOGW("the adapter's %.1f GB for the routed experts lie scattered in its file and are more than an eighth of the memory: an expert that comes from the disk takes long. Merging it into the model's files avoids that", all / 1e9);
  }
  return [=, changes = std::move(changes)](int l, int e, uint8_t* dst) {
    read(l, e, dst);
    if (l >= (int)changes.size()) return;
    for (const bool down : {false, true}) {
      const int N = down ? H : U, K = down ? I : H;
      struct Pair { int row0, rows, r; std::vector<float> a, b; };  // a [r, K], b [rows, r] with the scale
      std::vector<Pair> ps;
      for (const ExpertChange& c : changes[l]) {
        if (c.down != down || (c.one >= 0 && c.one != e)) continue;
        Pair p{c.row0, c.rows, c.r, std::vector<float>((size_t)c.r * K), std::vector<float>((size_t)c.rows * c.r)};
        const TInfo &ta = c.from->info(c.a), &tb = c.from->info(c.b);
        const uint8_t *a = c.from->data(ta), *b = c.from->data(tb);
        const int64_t R = c.one >= 0 ? c.r : (int64_t)c.r * E, off = c.one >= 0 ? 0 : e;
        auto of_b = [&](int row, float* out) {
          if (c.near) take(c.near->data(), tb.dt, ((int64_t)e * tb.shape[0] + row) * c.r, 1, c.r, out);
          else take(b, tb.dt, row * R + off, c.one >= 0 ? 1 : E, c.r, out);
        };
        if (!c.swapped) {
          take(a, ta.dt, (int64_t)off * c.r * K, 1, c.r * K, p.a.data());
          for (int n = 0; n < c.rows; n++) of_b(n, &p.b[(size_t)n * c.r]);
        } else {  // (the outputs' numbers lie in a, the inputs' in b)
          std::vector<float> v((size_t)K * c.r), u((size_t)c.r * N);
          take(a, ta.dt, (int64_t)off * c.r * N, 1, c.r * N, u.data());
          for (int k = 0; k < K; k++) of_b(k, &v[(size_t)k * c.r]);
          for (int q = 0; q < c.r; q++) {
            for (int k = 0; k < K; k++) p.a[(size_t)q * K + k] = v[(size_t)k * c.r + q];
            for (int n = 0; n < N; n++) p.b[(size_t)n * c.r + q] = u[(size_t)q * N + n];
          }
        }
        for (float& x : p.b) x *= c.scale;
        ps.push_back(std::move(p));
      }
      if (ps.empty()) continue;
      uint8_t* const m = down ? dst + (size_t)2 * U * H : dst;
      std::vector<float> y(K);
      std::vector<uint16_t> h(K);
      for (int n = 0; n < N; n++) {
        bool any = false;
        for (auto& p : ps) any |= n >= p.row0 && n < p.row0 + p.rows;
        if (!any) continue;
        uint8_t* const row = m + kern::lay_row(wl, down || !map ? n : (*map)[n], (int64_t)K * 2);
        for (int k = 0; k < K; k += 8) memcpy(&h[k], row + kern::lay_col(wl, k / 8), 16);
        widen(h.data(), y.data(), K);
        for (auto& p : ps)
          if (n >= p.row0 && n < p.row0 + p.rows)
            for (int q = 0; q < p.r; q++)
              if (const float s = p.b[(size_t)(n - p.row0) * p.r + q]; s != 0.f) axpy(y.data(), &p.a[(size_t)q * K], s, K);
        for (int k = 0; k < K; k++)
          if (!std::isfinite(y[k])) FAIL("an adapter makes an expert's weight infinite");
        round_row(y.data(), h.data(), K);
        for (int k = 0; k < K; k += 8) memcpy(row + kern::lay_col(wl, k / 8), &h[k], 16);
      }
    }
  };
}

}  // namespace korat::llm
