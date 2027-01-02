#include "runtime/datapath/shape.h"
#include <immintrin.h>
#include <algorithm>
#include <cstring>

namespace korat::datapath {

bool can_shape(Layout l, int64_t rows, size_t row_bytes, const std::vector<int>* map, int* block) {
  if (block) *block = 16;
  if (l == Layout::Rows) return true;
  if (rows % 16 || row_bytes % (l == Layout::Step16 ? 64 : 32) || !row_bytes) return false;
  if (!map) return true;
  if ((int64_t)map->size() < rows) return false;
  bool whole = true;
  for (int64_t r = 0; r < rows && whole; r += 16) {
    const int d = (*map)[r];
    whole = d % 16 == 0;
    for (int i = 1; i < 16 && whole; i++) whole = (*map)[r + i] == d + i;
  }
  if (whole) return true;
  // rows moved inside blocks: each block's destination rows are whole groups
  if (row_bytes * kern::kFragRows > kReadChunk) return false;
  std::vector<int> d;
  for (int64_t b = 0; b < rows; b += kern::kFragRows) {
    d.assign(map->begin() + b, map->begin() + std::min<int64_t>(rows, b + kern::kFragRows));
    std::sort(d.begin(), d.end());
    for (size_t i = 0; i < d.size(); i++)
      if (d[i] != d[i / 16 * 16] + (int)(i % 16) || d[i / 16 * 16] % 16) return false;
  }
  if (block) *block = kern::kFragRows;
  return true;
}

// One K step of a fragment: the first 16 bytes of its 16 rows, then their second 16.
static void frag16_sse(uint8_t* d, size_t step, const uint8_t* s, size_t rb, size_t b0) {
  for (size_t b = b0; b < rb; b += 32) {
    uint8_t* o = d + b / 32 * step;
    for (int h = 0; h < 2; h++)
      for (int r = 0; r < 16; r++)
        _mm_stream_si128((__m128i*)(o + h * 256 + r * 16), _mm_loadu_si128((const __m128i*)(s + (size_t)r * rb + b + h * 16)));
  }
}

// two K steps (64 bytes of a row) and four rows at a time: a 4 x 4 transpose of 16-byte lanes, four whole output lines
__attribute__((target("avx512f"))) static void frag16_avx512(uint8_t* d, size_t step, const uint8_t* s, size_t rb) {
  const size_t n = rb / 64 * 64;
  for (size_t b = 0; b < n; b += 64) {
    uint8_t *o0 = d + b / 32 * step, *o1 = o0 + step;
    for (int r = 0; r < 16; r += 4) {
      const uint8_t* p = s + (size_t)r * rb + b;
      const __m512i x0 = _mm512_loadu_si512(p), x1 = _mm512_loadu_si512(p + rb), x2 = _mm512_loadu_si512(p + 2 * rb),
                    x3 = _mm512_loadu_si512(p + 3 * rb);
      const __m512i a = _mm512_shuffle_i64x2(x0, x1, 0x88), c = _mm512_shuffle_i64x2(x2, x3, 0x88);   // chunks 0, 2
      const __m512i e = _mm512_shuffle_i64x2(x0, x1, 0xdd), f = _mm512_shuffle_i64x2(x2, x3, 0xdd);   // chunks 1, 3
      _mm512_stream_si512((__m512i*)(o0 + r * 16), _mm512_shuffle_i64x2(a, c, 0x88));
      _mm512_stream_si512((__m512i*)(o0 + 256 + r * 16), _mm512_shuffle_i64x2(e, f, 0x88));
      _mm512_stream_si512((__m512i*)(o1 + r * 16), _mm512_shuffle_i64x2(a, c, 0xdd));
      _mm512_stream_si512((__m512i*)(o1 + 256 + r * 16), _mm512_shuffle_i64x2(e, f, 0xdd));
    }
  }
  if (n < rb) frag16_sse(d, step, s, rb, n);
}

void frag16(uint8_t* d, size_t step, const uint8_t* s, size_t rb) {
  static const bool v512 = __builtin_cpu_supports("avx512f");
  if (v512) frag16_avx512(d, step, s, rb);
  else frag16_sse(d, step, s, rb, 0);
}
void frag_fence() { _mm_sfence(); }

// (the factors 8/3 and 2/3 behind an exact sum: a result that fp32 has comes out as it is)
__attribute__((target("avx2,f16c"))) void wino_row(const uint16_t* w, int Cin, uint16_t* out) {
  const int S = Cin / 16;
  const __m256 k83 = _mm256_set1_ps(-8.f / 3), k23 = _mm256_set1_ps(2.f / 3), k2 = _mm256_set1_ps(2.f), k4 = _mm256_set1_ps(4.f), k16 = _mm256_set1_ps(16.f);
  auto put = [](uint16_t* d, __m256 v) __attribute__((target("avx2,f16c"))) { _mm_storeu_si128((__m128i*)d, _mm256_cvtps_ph(v, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC)); };
  uint16_t* late = out + (size_t)S * 12 * 16;
  for (int s = 0; s < S; s++)
    for (int r = 0; r < 3; r++)
      for (int h = 0; h < 2; h++) {
        __m256 v[3];
        for (int k = 0; k < 3; k++)
          v[k] = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm_loadu_si128((const __m128i*)(w + (size_t)(3 * r + k) * Cin + s * 16 + h * 8))), 16));
        const __m256 ends = _mm256_add_ps(v[0], v[2]), far = _mm256_add_ps(v[0], _mm256_mul_ps(k4, v[2])), mid = _mm256_mul_ps(k2, v[1]);
        auto at = [&](uint16_t* d, int np, int p) { return d + ((size_t)(s * np + p) * 3 + r) * 16 + h * 8; };
        put(at(out, 4, 0), _mm256_mul_ps(k83, _mm256_add_ps(ends, v[1])));
        put(at(out, 4, 1), _mm256_mul_ps(k83, _mm256_sub_ps(ends, v[1])));
        put(at(out, 4, 2), _mm256_mul_ps(k23, _mm256_add_ps(far, mid)));
        put(at(out, 4, 3), _mm256_mul_ps(k23, _mm256_sub_ps(far, mid)));
        put(at(late, 2, 0), _mm256_mul_ps(k4, v[0]));
        put(at(late, 2, 1), _mm256_mul_ps(k16, v[2]));
      }
}

__attribute__((target("avx2,f16c"))) void wint_row(const uint16_t* w, int Cin, uint16_t* out) {
  const int C = Cin / 3, S = C / 16;
  auto k = [](float v) __attribute__((target("avx2"))) { return _mm256_set1_ps(v); };
  auto put = [](uint16_t* d, __m256 v) __attribute__((target("avx2,f16c"))) { _mm_storeu_si128((__m128i*)d, _mm256_cvtps_ph(v, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC)); };
  for (int s = 0; s < S; s++)
    for (int r = 0; r < 3; r++)
      for (int h = 0; h < 2; h++) {
        __m256 g[3][3];  // [frame][tap along the row]
        for (int f = 0; f < 3; f++)
          for (int i = 0; i < 3; i++)
            g[f][i] = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm_loadu_si128((const __m128i*)(w + (size_t)(3 * r + i) * Cin + f * C + s * 16 + h * 8))), 16));
        for (int q = 0; q < 4; q++) {  // products 2, 3, 1, 4
          __m256 v[3];
          for (int i = 0; i < 3; i++) {
            const __m256 e = _mm256_add_ps(g[0][i], g[2][i]);
            v[i] = q == 0 ? _mm256_mul_ps(k(.5f), _mm256_add_ps(e, g[1][i])) : q == 1 ? _mm256_mul_ps(k(.5f), _mm256_sub_ps(e, g[1][i])) : q == 2 ? g[0][i] : _mm256_sub_ps(_mm256_setzero_ps(), g[2][i]);
          }
          const __m256 ends = _mm256_add_ps(v[0], v[2]), far = _mm256_add_ps(v[0], _mm256_mul_ps(k(4.f), v[2])), mid = _mm256_mul_ps(k(2.f), v[1]);
          const int pair = q >> 1, of = q & 1;
          auto late = [&](int p) { return out + (((size_t)(pair * S + s) * 4 + of * 2 + p) * 3 + r) * 16 + h * 8; };                    // (the points 0 and 5: the first two passes)
          auto at = [&](int p) { return out + (size_t)S * 24 * 16 + (((size_t)(pair * S + s) * 8 + of * 4 + p) * 3 + r) * 16 + h * 8; };
          put(late(0), _mm256_mul_ps(k(4.f), v[0]));
          put(late(1), _mm256_mul_ps(k(16.f), v[2]));
          put(at(0), _mm256_mul_ps(k(-8.f / 3), _mm256_add_ps(ends, v[1])));
          put(at(1), _mm256_mul_ps(k(-8.f / 3), _mm256_sub_ps(ends, v[1])));
          put(at(2), _mm256_mul_ps(k(2.f / 3), _mm256_add_ps(far, mid)));
          put(at(3), _mm256_mul_ps(k(2.f / 3), _mm256_sub_ps(far, mid)));
        }
      }
}

void step16(Layout l, uint8_t* d, size_t step, const uint8_t* s, size_t rb) {
  const __m128i low = _mm_set1_epi8(15);
  auto paired = [&](const uint8_t* p) {  // columns 0 .. 7 of every word: i and i + 4 into byte i
    const __m128i x = _mm_loadu_si128((const __m128i*)p), a = _mm_and_si128(x, low), b = _mm_and_si128(_mm_srli_epi16(x, 4), low);
    const __m128 u = _mm_castsi128_ps(_mm_unpacklo_epi8(a, b)), v = _mm_castsi128_ps(_mm_unpackhi_epi8(a, b));
    return _mm_or_si128(_mm_castps_si128(_mm_shuffle_ps(u, v, 0x88)), _mm_slli_epi16(_mm_castps_si128(_mm_shuffle_ps(u, v, 0xdd)), 4));
  };
  auto apart = [&](const uint8_t* p) { return _mm_shuffle_epi32(_mm_loadu_si128((const __m128i*)p), 0xd8); };  // words 0, 2, 1, 3
  if (l == Layout::Step16) {
    for (size_t b = 0; b < rb; b += 64) {
      uint8_t* o = d + b / 32 * step;
      for (int g = 0; g < 8; g++)
        for (int t = 0; t < 4; t++) {
          const uint8_t* r0 = s + (size_t)(2 * g) * rb + b + 16 * t;
          const __m128i x = _mm_loadu_si128((const __m128i*)r0), y = _mm_loadu_si128((const __m128i*)(r0 + rb));
          _mm_stream_si128((__m128i*)(o + 64 * g + 16 * t), _mm_unpacklo_epi32(x, y));
          _mm_stream_si128((__m128i*)(o + step + 64 * g + 16 * t), _mm_unpackhi_epi32(x, y));
        }
    }
    return;
  }
  for (size_t b = 0; b < rb; b += 32) {
    uint8_t* o = d + b / 32 * step;
    for (int g = 0; g < 8; g++) {
      const uint8_t *r0 = s + (size_t)(2 * g) * rb + b, *r1 = r0 + rb;
      __m128i* q[2] = {(__m128i*)(o + 32 * g), (__m128i*)(o + 256 + 32 * g)};
      for (int h = 0; h < 2; h++) {  // 16 bytes of both rows
        if (l == Layout::Step4) {
          const __m128i x = paired(r0 + 16 * h), y = paired(r1 + 16 * h);
          _mm_stream_si128(q[h], _mm_unpacklo_epi32(x, y));
          _mm_stream_si128(q[h] + 1, _mm_unpackhi_epi32(x, y));
        } else {
          const __m128i x = apart(r0 + 16 * h), y = apart(r1 + 16 * h);
          _mm_stream_si128(q[0] + h, _mm_unpacklo_epi32(x, y));
          _mm_stream_si128(q[1] + h, _mm_unpackhi_epi32(x, y));
        }
      }
    }
  }
}

__attribute__((target("avx512f"))) static void stream_avx512(uint8_t* d, const uint8_t* s, size_t n) {
  for (size_t i = 0; i < n; i += 64) _mm512_stream_si512((__m512i*)(d + i), _mm512_loadu_si512(s + i));
}
void stream_copy(void* dst, const void* src, size_t n) {
  uint8_t* d = (uint8_t*)dst;
  const uint8_t* s = (const uint8_t*)src;
  const size_t head = std::min(n, (size_t)(-(uintptr_t)d & 63)), body = (n - head) & ~(size_t)63;
  memcpy(d, s, head);
  static const bool v512 = __builtin_cpu_supports("avx512f");
  if (v512) stream_avx512(d + head, s + head, body);
  else
    for (size_t i = head; i < head + body; i += 16) _mm_stream_si128((__m128i*)(d + i), _mm_loadu_si128((const __m128i*)(s + i)));
  _mm_sfence();
  memcpy(d + head + body, s + head + body, n - head - body);
}

void plan_steps(const std::vector<int64_t>& dst, int64_t N, size_t rb, std::vector<size_t>& at, std::vector<size_t>& step, std::vector<FragRect>& rects) {
  const size_t n = dst.size(), wide = n * 512, all = piece_step(Layout::Step8, N);
  std::vector<int> ord(n);
  for (size_t i = 0; i < n; i++) ord[i] = (int)i;
  std::sort(ord.begin(), ord.end(), [&](int a, int b) { return dst[a] < dst[b]; });
  at.assign(n, 0);
  step.assign(n, wide);
  rects.clear();
  for (size_t i = 0, e; i < n; i = e) {  // a run of neighbouring groups: a rectangle, a step of K a line
    for (e = i; e < n && dst[ord[e]] == dst[ord[i]] + (int64_t)(e - i); e++) at[ord[e]] = e * 512;
    rects.push_back({i * 512, (size_t)dst[ord[i]] * 512, (e - i) * 512, rb / 32, wide, all});
  }
}

void plan_frags(const std::vector<int64_t>& dst, size_t rb, std::vector<size_t>& at, std::vector<size_t>& step,
                std::vector<FragRect>& rects) {
  const size_t n = dst.size();
  at.assign(n, 0);
  step.assign(n, 0);
  rects.clear();
  std::vector<int> ord(n);
  for (size_t i = 0; i < n; i++) ord[i] = (int)i;
  std::sort(ord.begin(), ord.end(), [&](int a, int b) { return dst[a] < dst[b]; });
  auto mask_at = [&](size_t i, size_t& j) {  // the groups of the destination tile that starts at ord[i]: [i, j)
    const int64_t t = dst[ord[i]] >> 2;
    int m = 0;
    for (j = i; j < n && dst[ord[j]] >> 2 == t; j++) m |= 1 << (dst[ord[j]] & 3);
    return m;
  };
  size_t off = 0;
  for (size_t i = 0; i < n;) {
    // a run of consecutive tiles that hold the same groups of this chunk
    size_t j, e;
    const int m = mask_at(i, j);
    const int pc = __builtin_popcount(m);
    const int64_t t0 = dst[ord[i]] >> 2;
    int64_t nt = 1;
    for (e = j; e < n && dst[ord[e]] >> 2 == t0 + nt; e = j, nt++)
      if (mask_at(e, j) != m) break;
    for (size_t k = i; k < e; k++) {
      const int64_t t = (dst[ord[k]] >> 2) - t0;
      const int f = __builtin_popcount(m & ((1 << (dst[ord[k]] & 3)) - 1));
      at[ord[k]] = off + (size_t)t * pc * 16 * rb + (size_t)f * 512;
      step[ord[k]] = (size_t)pc * 512;
    }
    const size_t base = (size_t)t0 * 64 * rb, ks = (size_t)nt * rb / 32;
    if (m == 15) {
      rects.push_back({off, base, (size_t)nt * 64 * rb, 1, 0, 0});
    } else {
      for (int q = 0, f = 0; q < 4;) {
        if (!(m >> q & 1)) { q++; continue; }
        int l = 1;
        while (q + l < 4 && (m >> (q + l) & 1)) l++;
        rects.push_back({off + (size_t)f * 512, base + (size_t)q * 512, (size_t)l * 512, ks, (size_t)pc * 512, 2048});
        q += l;
        f += l;
      }
    }
    off += (size_t)nt * pc * 16 * rb;
    i = e;
  }
}

}  // namespace korat::datapath
