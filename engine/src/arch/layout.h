

#pragma once
#include <cstddef>
#include <cstdint>

#ifdef __HIP__
#define KORAT_HD __host__ __device__
#else
#define KORAT_HD
#endif

namespace kern {

enum class Layout : uint8_t {
  Rows = 0,

  Frag = 1,

  Pack12 = 2,

  Step8 = 3,
  Step4 = 4,

  Step16 = 5,
};
constexpr bool lay_steps(Layout l) { return l == Layout::Step8 || l == Layout::Step4 || l == Layout::Step16; }
constexpr int kFragRows = 64;

struct Pack12 {
  static constexpr int kRows = 16, kStep = 512, kEsc = 118, kHead = 256;
  static constexpr bool ok(int64_t N, int64_t K) { return N % kRows == 0 && K % kStep == 0 && K <= 32768; }
  static constexpr int64_t pitch(int64_t K) { return K / 2 * 3; }
  static constexpr int64_t tiles(int64_t N) { return (N + 63) / 64 * 4; }
  static constexpr int list(int64_t K) { return (int)(K / 64 + 32); }
  static constexpr int64_t bytes(int64_t N, int64_t K) { return tiles(N) * kRows * pitch(K); }
  static constexpr int64_t head_bytes(int64_t N, int64_t K) { return tiles(N) * (kHead + (list(K) + 1) * 8); }
  static constexpr int64_t size(int64_t N, int64_t K) { return bytes(N, K) + head_bytes(N, K); }
};

KORAT_HD constexpr int64_t lay_row(Layout l, int64_t r, int64_t pitch) {
  return l != Layout::Frag ? r * pitch : (r >> 6) * 64 * pitch + ((r >> 4) & 3) * 512 + (r & 15) * 16;
}
KORAT_HD constexpr int64_t lay_col(Layout l, int64_t c) {
  return l == Layout::Rows ? c * 16 : (c >> 1) * 2048 + (c & 1) * 256;
}

struct LaySteps {
  uint32_t t64, r16, r1, c32, c16;
  KORAT_HD constexpr LaySteps(Layout l, int64_t pitch)
      : t64((uint32_t)pitch * 64), r16(l != Layout::Frag ? (uint32_t)pitch * 16 : 512),
        r1(l == Layout::Rows ? (uint32_t)pitch : l == Layout::Frag ? 16 : 32),
        c32(l == Layout::Rows ? 32 : l == Layout::Frag ? 2048 : 768), c16(l == Layout::Frag ? 256 : 16) {}
  KORAT_HD constexpr uint32_t row(uint32_t r) const { return (r >> 6) * t64 + ((r >> 4) & 3) * r16 + (r & 15) * r1; }
  KORAT_HD constexpr uint32_t col(uint32_t c) const { return (c >> 1) * c32 + (c & 1) * c16; }
};

KORAT_HD constexpr int lay_step32(Layout l) { return l == Layout::Rows ? 32 : 2048; }

KORAT_HD constexpr int64_t lay_bytes(Layout l, int64_t N, int64_t pitch) {
  return l != Layout::Frag ? N * pitch : (N + kFragRows - 1) / kFragRows * kFragRows * pitch;
}

constexpr bool lay_ok(Layout l, int64_t row_bytes) { return l == Layout::Rows || (l == Layout::Frag && row_bytes % 32 == 0); }

}
