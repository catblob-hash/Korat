// Compiled with -mavx512f -mavx512bw -mavx512vl -mavx512bf16 (see CMakeLists).
#include "llm/cpu.h"
#include <immintrin.h>
#include <cmath>
#include <cstring>
#include "core/common.h"

namespace korat::llm {

using kern::DT;

CpuPool::CpuPool(int threads) {
  for (int i = 1; i < threads; i++) th_.emplace_back([this] { worker(); });
}
CpuPool::~CpuPool() {
  {
    std::lock_guard<std::mutex> g(mu_);
    stop_ = true;
    gen_++;
  }
  cv_.notify_all();
  for (auto& t : th_) t.join();
}
void CpuPool::worker() {
  uint64_t seen = 0;
  for (;;) {
    const std::function<void(int)>* fn;
    int n;
    {
      std::unique_lock<std::mutex> l(mu_);
      cv_.wait(l, [&] { return gen_ != seen; });
      seen = gen_;
      if (stop_) return;
      fn = fn_;
      n = n_;
    }
    for (int i; (i = next_.fetch_add(1)) < n;) {
      (*fn)(i);
      done_.fetch_add(1, std::memory_order_release);
    }
  }
}
void CpuPool::run(int n, const std::function<void(int)>& fn) {
  if (n <= 0) return;
  {
    std::lock_guard<std::mutex> g(mu_);
    fn_ = &fn;
    n_ = n;
    next_ = 0;
    done_ = 0;
    gen_++;
  }
  cv_.notify_all();
  for (int i; (i = next_.fetch_add(1)) < n;) {
    fn(i);
    done_.fetch_add(1, std::memory_order_release);
  }
  while (done_.load(std::memory_order_acquire) < n) _mm_pause();
}

bool cpu_has_avx512bf16() { return __builtin_cpu_supports("avx512bf16"); }

namespace {

// 32 weights starting at element k of row `wr` as bf16 (exact for int8 / int4 / fp8)
template <DT W>
inline __m512bh load32(const uint8_t* wr, int k) {
  if constexpr (W == DT::BF16) {
    return (__m512bh)_mm512_loadu_si512(wr + (size_t)k * 2);
  } else if constexpr (W == DT::I8) {
    const __m512i v = _mm512_cvtepi8_epi16(_mm256_loadu_si256((const __m256i*)(wr + k)));
    const __m512 lo = _mm512_cvtepi32_ps(_mm512_cvtepi16_epi32(_mm512_castsi512_si256(v)));
    const __m512 hi = _mm512_cvtepi32_ps(_mm512_cvtepi16_epi32(_mm512_extracti64x4_epi64(v, 1)));
    return _mm512_cvtne2ps_pbh(hi, lo);
  } else if constexpr (W == DT::I4) {
    // nibbles -> 16-bit lanes [lo0, hi0, lo1, hi1, ...] -> bf16 of the signed value through a 16-entry table
    const __m512i b = _mm512_cvtepu8_epi32(_mm_loadu_si128((const __m128i*)(wr + k / 2)));
    const __m512i p = _mm512_or_si512(_mm512_and_si512(b, _mm512_set1_epi32(0xf)),
                                      _mm512_slli_epi32(_mm512_and_si512(b, _mm512_set1_epi32(0xf0)), 12));
    // bf16 of 0..7, -8..-1
    const __m512i tab = _mm512_set_epi16(0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
                                         (short)0xbf80, (short)0xc000, (short)0xc040, (short)0xc080, (short)0xc0a0,
                                         (short)0xc0c0, (short)0xc0e0, (short)0xc100, 0x40e0, 0x40c0, 0x40a0, 0x4080,
                                         0x4040, 0x4000, 0x3f80, 0);
    return (__m512bh)_mm512_permutexvar_epi16(p, tab);
  } else {  // FP8 e4m3fn -> bf16 bits
    const __m512i v = _mm512_cvtepu8_epi16(_mm256_loadu_si256((const __m256i*)(wr + k)));
    const __m512i s = _mm512_slli_epi16(_mm512_and_si512(v, _mm512_set1_epi16(0x80)), 8);
    const __m512i e = _mm512_and_si512(_mm512_srli_epi16(v, 3), _mm512_set1_epi16(0xf));
    const __m512i m = _mm512_and_si512(v, _mm512_set1_epi16(7));
    const __m512i nrm = _mm512_or_si512(_mm512_slli_epi16(_mm512_add_epi16(e, _mm512_set1_epi16(120)), 7),
                                        _mm512_slli_epi16(m, 4));
    // subnormals m * 2^-9
    const __m512i tab = _mm512_set_epi16(0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
                                         0x3c60, 0x3c40, 0x3c20, 0x3c00, 0x3bc0, 0x3b80, 0x3b00, 0);
    const __m512i sub = _mm512_permutexvar_epi16(m, tab);
    const __mmask32 z = _mm512_cmpeq_epi16_mask(e, _mm512_setzero_si512());
    return (__m512bh)_mm512_or_si512(s, _mm512_mask_blend_epi16(z, nrm, sub));
  }
}

inline float hsum(__m512 v) { return _mm512_reduce_add_ps(v); }

// rows [r0, r1) x tokens [0, n): two rows at a time, up to 8 tokens per pass
template <DT W>
void matvec_t(const uint8_t* w, size_t rb, const float* sw, int K, int r0, int r1, const bf16_t* x, int64_t ldx, int n,
              float* y, int64_t ldy) {
  for (int t0 = 0; t0 < n; t0 += 8) {
    const int nt = std::min(8, n - t0);
    int r = r0;
    for (; r + 1 < r1; r += 2) {
      __m512 a0[8], a1[8];
      for (int t = 0; t < 8; t++) a0[t] = a1[t] = _mm512_setzero_ps();
      const uint8_t* w0 = w + (size_t)r * rb;
      const uint8_t* w1 = w0 + rb;
      for (int k = 0; k < K; k += 32) {
        const __m512bh b0 = load32<W>(w0, k), b1 = load32<W>(w1, k);
        for (int t = 0; t < nt; t++) {
          const __m512bh xv = (__m512bh)_mm512_loadu_si512(x + (size_t)(t0 + t) * ldx + k);
          a0[t] = _mm512_dpbf16_ps(a0[t], b0, xv);
          a1[t] = _mm512_dpbf16_ps(a1[t], b1, xv);
        }
      }
      const float s0 = sw ? sw[r] : 1.f, s1 = sw ? sw[r + 1] : 1.f;
      for (int t = 0; t < nt; t++) {
        y[(size_t)(t0 + t) * ldy + r] = hsum(a0[t]) * s0;
        y[(size_t)(t0 + t) * ldy + r + 1] = hsum(a1[t]) * s1;
      }
    }
    for (; r < r1; r++) {
      __m512 a0[8];
      for (int t = 0; t < 8; t++) a0[t] = _mm512_setzero_ps();
      const uint8_t* w0 = w + (size_t)r * rb;
      for (int k = 0; k < K; k += 32) {
        const __m512bh b0 = load32<W>(w0, k);
        for (int t = 0; t < nt; t++)
          a0[t] = _mm512_dpbf16_ps(a0[t], b0, (__m512bh)_mm512_loadu_si512(x + (size_t)(t0 + t) * ldx + k));
      }
      const float s0 = sw ? sw[r] : 1.f;
      for (int t = 0; t < nt; t++) y[(size_t)(t0 + t) * ldy + r] = hsum(a0[t]) * s0;
    }
  }
}

// int4 with group scales (64 columns per scale): each group's two 32-wide dot products start from zero and are
// added to the row accumulator scaled by the group's scale
void matvec_i4g64(const uint8_t* w, size_t rb, const float* sw, int K, int r0, int r1, const bf16_t* x, int64_t ldx, int n,
                  float* y, int64_t ldy) {
  const int ng = K / 64;
  for (int t0 = 0; t0 < n; t0 += 8) {
    const int nt = std::min(8, n - t0);
    int r = r0;
    for (; r < r1; r += 2) {
      const bool two = r + 1 < r1;
      __m512 a0[8], a1[8];
      for (int t = 0; t < 8; t++) a0[t] = a1[t] = _mm512_setzero_ps();
      const uint8_t* w0 = w + (size_t)r * rb;
      const uint8_t* w1 = two ? w0 + rb : w0;
      const float* s0p = sw + (size_t)r * ng;
      const float* s1p = two ? s0p + ng : s0p;
      for (int g = 0; g < ng; g++) {
        const int k = g * 64;
        const __m512bh b0 = load32<DT::I4>(w0, k), b0h = load32<DT::I4>(w0, k + 32);
        const __m512bh b1 = load32<DT::I4>(w1, k), b1h = load32<DT::I4>(w1, k + 32);
        const __m512 s0 = _mm512_set1_ps(s0p[g]), s1 = _mm512_set1_ps(s1p[g]);
        for (int t = 0; t < nt; t++) {
          const bf16_t* xr = x + (size_t)(t0 + t) * ldx + k;
          const __m512bh x0 = (__m512bh)_mm512_loadu_si512(xr), x1 = (__m512bh)_mm512_loadu_si512(xr + 32);
          __m512 p0 = _mm512_dpbf16_ps(_mm512_setzero_ps(), b0, x0);
          p0 = _mm512_dpbf16_ps(p0, b0h, x1);
          __m512 p1 = _mm512_dpbf16_ps(_mm512_setzero_ps(), b1, x0);
          p1 = _mm512_dpbf16_ps(p1, b1h, x1);
          a0[t] = _mm512_fmadd_ps(p0, s0, a0[t]);
          a1[t] = _mm512_fmadd_ps(p1, s1, a1[t]);
        }
      }
      for (int t = 0; t < nt; t++) {
        y[(size_t)(t0 + t) * ldy + r] = hsum(a0[t]);
        if (two) y[(size_t)(t0 + t) * ldy + r + 1] = hsum(a1[t]);
      }
    }
  }
}

size_t row_bytes(DT wt, int K) { return (size_t)K * kern::dt_bits(wt) / 8; }

}  // namespace

void cpu_matvec(const void* w, DT wt, const float* sw, int K, int r0, int r1, const bf16_t* x, int64_t ldx, int n, float* y,
                int64_t ldy, int gs) {
  const uint8_t* wb = (const uint8_t*)w;
  const size_t rb = row_bytes(wt, K);
  if (gs) {
    if (wt != DT::I4 || gs != 64 || K % 64) FAIL("cpu_matvec: group scales need int4 g64");
    matvec_i4g64(wb, rb, sw, K, r0, r1, x, ldx, n, y, ldy);
    return;
  }
  switch (wt) {
    case DT::BF16: matvec_t<DT::BF16>(wb, rb, nullptr, K, r0, r1, x, ldx, n, y, ldy); break;
    case DT::I8: matvec_t<DT::I8>(wb, rb, sw, K, r0, r1, x, ldx, n, y, ldy); break;
    case DT::I4: matvec_t<DT::I4>(wb, rb, sw, K, r0, r1, x, ldx, n, y, ldy); break;
    case DT::FP8: matvec_t<DT::FP8>(wb, rb, sw, K, r0, r1, x, ldx, n, y, ldy); break;
    default: FAIL("cpu_matvec: weight type %d", (int)wt);
  }
}

void cpu_swiglu(const void* w, DT wt, const float* sw, int K, int f0, int f1, const bf16_t* x, int64_t ldx, int n,
                bf16_t* h, int64_t ldh, int gs) {
  // outputs f0..f1 (multiples of 16) = row groups [g0, g1) of 32 rows
  float tmp[64 * 32];
  for (int f = f0; f < f1; f += 16) {
    const int r0 = (f / 16) * 32;
    for (int t0 = 0; t0 < n; t0 += 64) {
      const int nt = std::min(64, n - t0);
      cpu_matvec((const uint8_t*)w + (size_t)r0 * row_bytes(wt, K), wt, sw ? sw + (size_t)r0 * (gs ? K / gs : 1) : nullptr,
                 K, 0, 32, x + (size_t)t0 * ldx, ldx, nt, tmp, 32, gs);
      for (int t = 0; t < nt; t++)
        for (int i = 0; i < 16; i++) {
          const float g = tmp[t * 32 + i], u = tmp[t * 32 + 16 + i];
          h[(size_t)(t0 + t) * ldh + f + i] = f2bf(g / (1.f + std::exp(-g)) * u);
        }
    }
  }
}

}  // namespace korat::llm
