// Shared bit conversion for the engine and for modules loaded by an engine that may not export f2half.
#pragma once
#include <cmath>
#include <cstdint>
#include <cstring>

namespace korat {

inline uint16_t fp16_bits(float f) {
  uint32_t x;
  std::memcpy(&x, &f, 4);
  const uint32_t s = (x >> 16) & 0x8000, ax = x & 0x7fffffffu;
  if (ax >= 0x7f800000u) return (uint16_t)(s | 0x7c00 | (ax > 0x7f800000u ? 0x200 | ((ax >> 13) & 0x3ff) : 0));
  if (ax >= 0x477ff000u) return (uint16_t)(s | 0x7c00);  // >= 65520 rounds to infinity
  if (ax < 0x38800000u) {  // below 2^-14: a subnormal in units of 2^-24 (the scaling is exact)
    float a;
    std::memcpy(&a, &ax, 4);
    return (uint16_t)(s | (uint32_t)std::nearbyint(a * 16777216.f));
  }
  uint32_t h = (((ax >> 23) - 112) << 10) | ((ax & 0x7fffff) >> 13);
  const uint32_t rest = ax & 0x1fff;
  if (rest > 0x1000 || (rest == 0x1000 && (h & 1))) h++;
  return (uint16_t)(s | h);
}

}  // namespace korat
