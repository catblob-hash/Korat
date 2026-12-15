// Common utilities: logging (stderr, stdout is reserved for the protocol), HIP error checks, timers.
#pragma once
#include <hip/hip_runtime.h>
#include <chrono>
#include <cinttypes>
#include <cstdarg>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <string>

typedef uint16_t bf16_t;

namespace korat {

void log_msg(const char* level, const char* fmt, ...) __attribute__((format(printf, 2, 3)));
#define LOGI(...) ::korat::log_msg("I", __VA_ARGS__)
#define LOGW(...) ::korat::log_msg("W", __VA_ARGS__)
#define LOGE(...) ::korat::log_msg("E", __VA_ARGS__)

struct Error : std::runtime_error {
  using std::runtime_error::runtime_error;
};
std::string strf(const char* fmt, ...) __attribute__((format(printf, 1, 2)));
#define FAIL(...) throw ::korat::Error(::korat::strf(__VA_ARGS__))

#define HIP_CHECK(x)                                                                         \
  do {                                                                                       \
    hipError_t e_ = (x);                                                                     \
    if (e_ != hipSuccess) FAIL("HIP error %s at %s:%d", hipGetErrorString(e_), __FILE__, __LINE__); \
  } while (0)

struct Timer {
  std::chrono::steady_clock::time_point t0 = std::chrono::steady_clock::now();
  double ms() const { return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count(); }
  void reset() { t0 = std::chrono::steady_clock::now(); }
};

inline float bf2f(bf16_t v) {
  uint32_t u = (uint32_t)v << 16;
  float f;
  __builtin_memcpy(&f, &u, 4);
  return f;
}
inline bf16_t f2bf(float f) {
  uint32_t u;
  __builtin_memcpy(&u, &f, 4);
  if ((u & 0x7fffffffu) > 0x7f800000u) return (bf16_t)((u >> 16) | 0x40);
  u += 0x7fffu + ((u >> 16) & 1u);
  return (bf16_t)(u >> 16);
}
float half2f(uint16_t h);
uint16_t f2half(float f);  // fp32 -> fp16 bits, round to nearest even (overflow: inf)

inline size_t align_up(size_t v, size_t a) { return (v + a - 1) / a * a; }

}  // namespace korat
