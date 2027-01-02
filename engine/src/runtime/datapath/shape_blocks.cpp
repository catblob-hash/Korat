// Rows of a GGUF file into the tiles of arch/blockq.h, on the reader threads. A fragment (16 rows) of a chunk is made in a local buffer, a row's half ("lane") at a time by 64-bit words, then

#include <immintrin.h>
#include <cstring>
#include "arch/blockq.h"
#include "runtime/datapath/shape.h"

namespace korat::datapath {
namespace {
using namespace kern::bq;
typedef uint64_t u64;
typedef unsigned __int128 u128;

inline u64 r64(const uint8_t* p) { u64 v; memcpy(&v, p, 8); return v; }
inline uint32_t r32(const uint8_t* p) { uint32_t v; memcpy(&v, p, 4); return v; }
inline uint32_t r16(const uint8_t* p) { uint16_t v; memcpy(&v, p, 2); return v; }
constexpr u64 k0f = 0x0f0f0f0f0f0f0f0full;
// eight 4-bit codes in bytes 0 .. 7 -> a dword: code b in byte b & 3, the high half for b >= 4
inline uint32_t nibs(u64 x) { return (uint32_t)(x | x >> 28); }
// bits 0 .. 3 of every byte -> bits 0, 2, 4, 6; bit pairs 0, 1 of every byte's low half -> pairs 0, 2
inline u64 odd_bits(u64 x) { x = (x | x << 2) & 0x3333333333333333ull; return (x | x << 1) & 0x5555555555555555ull; }
inline u64 odd_pairs(u64 x) { return (x | x << 2) & 0x3333333333333333ull; }
// byte j, bit b -> byte b, bit j
inline u64 turn(u64 x) {
  u64 t = (x ^ x >> 7) & 0x00aa00aa00aa00aaull;
  x ^= t ^ t << 7;
  t = (x ^ x >> 14) & 0x0000cccc0000ccccull;
  x ^= t ^ t << 14;
  t = (x ^ x >> 28) & 0x00000000f0f0f0f0ull;
  return x ^ t ^ t << 28;
}
inline void w32(uint32_t* o, int at, u64 v) { memcpy(o + at, &v, 8); }

// half h's dwords of a chunk (arch/blockq.h "Codes"), x the row's bytes of it
template <Fmt F>
inline void lane(const uint8_t* x, int h, uint32_t* o) {
  if constexpr (F == Fmt::K4 || F == Fmt::K5) {
    const uint8_t* const q = x + (F == Fmt::K4 ? 16 : 48);
    for (int r = 0; r < 4; r++)
      for (int i = 0; i < 2; i++) {
        const u64 v = r64(q + 32 * r + 16 * i + 8 * h);
        o[4 * r + i] = nibs(v & k0f); o[4 * r + 2 + i] = nibs(v >> 4 & k0f);
      }
    if (F == Fmt::K5)
      for (int e = 0; e < 2; e++) {
        const u64 a = r64(x + 16 + 8 * h) >> (4 * e) & k0f, b = r64(x + 32 + 8 * h) >> (4 * e) & k0f;
        w32(o, 16 + 2 * e, odd_bits(a) | odd_bits(b) << 1);
      }
  } else if constexpr (F == Fmt::K6) {
    for (int e = 0; e < 2; e++) {
      for (int r = 0; r < 2; r++)
        for (int i = 0; i < 2; i++) {
          const u64 v = r64(x + 64 * e + 32 * r + 16 * i + 8 * h);
          o[8 * e + 2 * r + i] = nibs(v & k0f); o[8 * e + 4 + 2 * r + i] = nibs(v >> 4 & k0f);
        }
      for (int i = 0; i < 2; i++) w32(o, 16 + 4 * e + 2 * i, r64(x + 128 + 32 * e + 16 * i + 8 * h) ^ 0xaaaaaaaaaaaaaaaaull);
    }
  } else if constexpr (F == Fmt::X4 || F == Fmt::S4 || F == Fmt::N4 || F == Fmt::S5 || F == Fmt::A5 || F == Fmt::A4 || F == Fmt::M4) {
    constexpr int by = F == Fmt::X4 ? 16 : src_bytes(F), at = F == Fmt::X4 ? 8 : by - 16, n = F == Fmt::X4 || F == Fmt::S4 ? 8 : 4;
    for (int b = 0; b < n; b++) {
      const u64 v = r64(x + by * b + at + 8 * h) ^ (F == Fmt::S4 ? 0x8888888888888888ull : 0);
      o[2 * b] = nibs(v & k0f); o[2 * b + 1] = nibs(v >> 4 & k0f);
    }
    if (F == Fmt::S5 || F == Fmt::A5) {
      u64 s = 0;
      for (int j = 0; j < 8; j++) s |= (u64)x[by * (j >> 1) + at - 4 + 2 * (j & 1) + h] << (8 * j);
      s = turn(s);
      w32(o, 8, F == Fmt::S5 ? ~s : s);
    }
  } else if constexpr (F == Fmt::S8) {
    for (int j = 0; j < 8; j++) w32(o, 2 * j, r64(x + 34 * (j >> 1) + 2 + 16 * (j & 1) + 8 * h));
  } else if constexpr (F == Fmt::F4) {
    for (int j = 0; j < 8; j++) o[j] = nibs(r64(x + 36 * (j >> 2) + 4 + 8 * (j & 3)) >> (4 * h) & k0f);
  } else if constexpr (F == Fmt::K3 || F == Fmt::K2 || F == Fmt::T2) {
    for (int e = 0; e < 2; e++) {
      const uint8_t* const q = x + (F == Fmt::K3 ? 32 : F == Fmt::K2 ? 16 : 0) + 32 * e + 8 * h;
      const u64 a = r64(q), b = r64(q + 16);
      w32(o, 4 * e, odd_pairs(a & k0f) | odd_pairs(b & k0f) << 2);
      w32(o, 4 * e + 2, odd_pairs(a >> 4 & k0f) | odd_pairs(b >> 4 & k0f) << 2);
      if (F == Fmt::K3) {
        const u64 c = ~r64(x + 8 * h) >> (4 * e) & k0f, d = ~r64(x + 16 + 8 * h) >> (4 * e) & k0f;
        w32(o, 8 + 2 * e, odd_bits(c) | odd_bits(d) << 1);
      }
    }
  } else if constexpr (F == Fmt::S2) {
    for (int J = 0; J < 2; J++) {
      u64 v = 0;
      for (int f = 0; f < 4; f++) {
        u64 s = r16(x + 18 * J + 2 + 4 * f + 2 * h);
        s = (s | s << 24) & 0x000000ff000000ffull;
        s = (s | s << 12) & 0x000f000f000f000full;
        s = (s | s << 6) & 0x0303030303030303ull;
        v |= s << (2 * f);
      }
      w32(o, 2 * J, v);
    }
  } else if constexpr (F == Fmt::NF || F == Fmt::NB) {  // (the first of two codes in the high half)
    auto two = [](uint32_t v) { return (v | v << 8) & 0x00ff00ffu; };
    for (int j = 0; j < 8; j++) {
      const uint32_t v = r32(x + src_bytes(F) * (j >> 2) + src_bytes(F) - 32 + 8 * (j & 3) + 4 * h), a = v >> 4 & 0x0f0f0f0fu, b = v & 0x0f0f0f0fu;
      o[j] = two(a & 0xffff) | two(b & 0xffff) << 8 | (two(a >> 16) | two(b >> 16) << 8) << 4;
    }
  } else if constexpr (F == Fmt::B1) {
    u64 s = 0;
    for (int j = 0; j < 8; j++) s |= (u64)x[2 + 2 * j + h] << (8 * j);
    w32(o, 0, turn(s));
  } else if constexpr (F == Fmt::I2A || F == Fmt::I3A) {  // places, signs seven a step, two scales in the last byte
    constexpr int wide = F == Fmt::I3A ? 2 : 1, sg = F == Fmt::I2A ? 4 : 8;
    for (int e = 0; e < 2; e++) {
      uint32_t s[4], sc = 0;
      uint8_t* const p = (uint8_t*)(o + 2 * wide * e);
      for (int i = 0; i < 4; i++) s[i] = F == Fmt::I2A ? r32(x + 6 + 8 * (4 * e + i)) : r32(x + 66 + 4 * (4 * e + i));
      u64 t = 0;
      for (int j = 0; j < 8; j++) {
        const int q = 2 * j + h, i = q >> 2, l = q & 3;
        if (F == Fmt::I2A) p[j] = x[2 + 8 * (4 * e + i) + l];
        else memcpy(p + 2 * j, x + 2 + 2 * (16 * e + q), 2);
        t |= (u64)(s[i] >> (7 * l) & 127) << (8 * j);
      }
      for (int i = 0; i < 2; i++) sc |= s[2 * h + i] >> 28 << (4 * i);
      w32(o, sg + 2 * e, turn(t) | (u64)sc << 56);
    }
  } else if constexpr (F == Fmt::I2B) {
    for (int e = 0; e < 2; e++) {
      u64 s = 0;
      u128 p = 0;
      for (int j = 0; j < 8; j++) {
        const uint32_t v = r16(x + 2 + 2 * (16 * e + 2 * j + h));
        s |= (u64)(v >> 9) << (8 * j);
        p |= (u128)(v & 511) << (9 * j);
      }
      p = p << 56 | turn(s);
      memcpy(o + 4 * e, &p, 16);
    }
  } else if constexpr (F == Fmt::I2S || F == Fmt::I3S) {
    for (int e = 0; e < 2; e++) {
      u64 s = 0;
      u128 p = 0;
      uint32_t last = 0;
      for (int j = 0; j < 8; j++) {
        const int q = 16 * e + 2 * j + h, i = q >> 2, l = q & 3;
        if (F == Fmt::I2S) {
          s |= (u64)x[34 + q] << (8 * j);
          p |= (u128)(x[2 + q] | (uint32_t)(x[66 + i] >> (2 * l) & 3) << 8) << (10 * j);
        } else {
          s |= (u64)x[74 + q] << (8 * j);
          const uint32_t v = r16(x + 2 + 2 * q), c = x[66 + i] >> (2 * l), w = (v & 255) | (c & 1) << 8 | (v >> 8) << 9 | (c >> 1 & 1) << 17;
          p |= (u128)w << (18 * j);
          if (j == 7) last = w >> 2;  // (bits 126 .. 143)
        }
      }
      if (F == Fmt::I2S) {
        w32(o, 4 * e, turn(s));
        w32(o, 4 * e + 2, (u64)p);
        o[8] = e ? o[8] | (uint32_t)(p >> 64) << 16 : (uint32_t)(p >> 64) & 0xffff;
      } else {
        memcpy(o + 4 * e, &p, 16);
        w32(o, 8 + 2 * e, turn(s));
        o[12] = e ? o[12] | last << 16 : last & 0xffff;
      }
    }
  } else if constexpr (F == Fmt::I1S || F == Fmt::I1M) {
    for (int e = 0; e < 2; e++) {
      u128 p = 0;
      for (int j = 0; j < 8; j++) {
        const int q = 16 * e + 2 * j + h;
        if (F == Fmt::I1S) p |= (u128)(x[2 + q] | (r16(x + 34 + 2 * (q >> 2)) >> (3 * (q & 3)) & 7) << 8) << (11 * j);
        else p |= (u128)(x[q] | (uint32_t)(x[32 + (q >> 1)] >> (4 * (q & 1)) & 15) << 8) << (12 * j);
      }
      if (F == Fmt::I1S)
        for (int i = 0; i < 2; i++) p |= (u128)(r16(x + 34 + 2 * (4 * e + 2 * h + i)) >> 12) << (88 + 4 * i);
      w32(o, 2 * e, (u64)p);
      o[4 + e] = (uint32_t)(p >> 64);
    }
  }
}
// a row's head of a chunk, and the d by row and fragment
template <Fmt F>
inline uint32_t head(const uint8_t* x, uint32_t* o) {
  auto six = [](const uint8_t* q) { return (r32(q) & 0x3f) | (r32(q) >> 2 & 0xfc0) | (r32(q) >> 4 & 0x3f000) | (r32(q) >> 6 & 0xfc0000); };  // four of six bits out of bytes
  if constexpr (F == Fmt::K4 || F == Fmt::K5) {
    const uint32_t lo = r32(x + 4), hi = r32(x + 8), y = r32(x + 12);  // sc 0-3 with the top bits of 4-7, mn, then 4 + 4 bits
    uint8_t s[4], m[4];
    for (int j = 0; j < 4; j++) {
      const uint32_t v = y >> (8 * j) & 255;
      s[j] = (uint8_t)((v & 15) | (lo >> (8 * j + 6) & 3) << 4); m[j] = (uint8_t)(v >> 4 | (hi >> (8 * j + 6) & 3) << 4);
    }
    const uint32_t v0 = six(x + 4), v1 = six(x + 8), v2 = six(s), v3 = six(m);
    o[0] = r32(x); o[1] = v0 | v1 << 24; o[2] = v1 >> 8 | v2 << 16; o[3] = v2 >> 16 | v3 << 8;
  } else if constexpr (F == Fmt::K6) {
    memcpy(o, x + 192, 16);
    return r16(x + 208);
  } else if constexpr (F == Fmt::X4) {
    const uint32_t hi = r16(x + 2), lo = r32(x + 4);
    u64 v = 0;
    for (int j = 0; j < 8; j++) v |= (u64)(((lo >> (4 * j) & 15) | (hi >> (2 * j) & 3) << 4) ^ 32) << (6 * j);
    o[0] = r16(x) | (uint32_t)(v & 0xffff) << 16; o[1] = (uint32_t)(v >> 16);
  } else if constexpr (F == Fmt::S4 || F == Fmt::S8 || F == Fmt::N4 || F == Fmt::S5 || F == Fmt::A5 || F == Fmt::A4 || F == Fmt::S2) {
    constexpr int n = F == Fmt::S4 ? 8 : F == Fmt::S2 ? 2 : 4, by = src_bytes(F);
    for (int b = 0; b < n; b += 2) o[b >> 1] = r16(x + by * b) | r16(x + by * (b + 1)) << 16;
    if (F == Fmt::A5 || F == Fmt::A4)
      for (int b = 0; b < 4; b += 2) o[2 + (b >> 1)] = r16(x + by * b + 2) | r16(x + by * (b + 1) + 2) << 16;
  } else if constexpr (F == Fmt::M4) {
    o[0] = x[0] | x[17] << 8 | x[34] << 16 | (uint32_t)x[51] << 24;
  } else if constexpr (F == Fmt::NB) {
    o[0] = r16(x) | r16(x + 34) << 16;
  } else if constexpr (F == Fmt::NF) {
    for (int b = 0; b < 2; b++) memcpy(o + b, x + 36 * b, 4);
  } else if constexpr (F == Fmt::F4) {
    for (int i = 0; i < 2; i++) {
      uint32_t v = r32(x + 36 * i) & 0x7f7f7f7f;
      for (int b = 0; b < 4; b++)
        if ((v >> (8 * b) & 255) == 127) v &= ~(255u << (8 * b));
      o[i] = v;
    }
  } else if constexpr (F == Fmt::I2B || F == Fmt::I2S) {
    memcpy(o, x + (F == Fmt::I2B ? 66 : 74), 8);
    return r16(x);
  } else if constexpr (F == Fmt::I3S) {
    o[0] = r32(x + 106);
    return r16(x);
  } else if constexpr (F == Fmt::I1M) {
    const uint32_t s[4] = {r16(x + 48), r16(x + 50), r16(x + 52), r16(x + 54)};
    const uint32_t u = s[0] >> 12 | (s[1] >> 8 & 0xf0) | (s[2] >> 4 & 0xf00) | (s[3] & 0xf000);
    for (int e = 0; e < 2; e++) o[e] = (s[2 * e] & 0xfff) | (s[2 * e + 1] & 0xfff) << 12 | (u >> (8 * e) & 255) << 24;
  } else if constexpr (F == Fmt::K3) {
    u128 v = 0;
    for (int s = 0; s < 16; s++) v |= (u128)((((s < 8 ? x[96 + s] & 15 : x[88 + s] >> 4) | (uint32_t)(x[104 + s % 4] >> (s / 4 * 2) & 3) << 4) ^ 32) & 63) << (6 * s);
    memcpy(o, &v, 12);
    return r16(x + 108);
  } else if constexpr (F == Fmt::K2) {
    const u64 a = r64(x), b = r64(x + 8);
    auto low4 = [](u64 v) { v &= k0f; v = (v | v >> 4) & 0x00ff00ff00ff00ffull; v = (v | v >> 8) & 0x0000ffff0000ffffull; return (uint32_t)(v | v >> 16); };
    o[0] = low4(a); o[1] = low4(b); o[2] = low4(a >> 4); o[3] = low4(b >> 4);
    return r32(x + 80);
  } else if constexpr (F == Fmt::T2) {
    return r16(x + 64);
  } else {
    return r16(x);
  }
  return 0;
}

inline void stream(uint8_t* d, const uint8_t* s, size_t n) {
  for (size_t i = 0; i < n; i += 16) _mm_stream_si128((__m128i*)(d + i), _mm_load_si128((const __m128i*)(s + i)));
}

template <Fmt F>
void frag(uint8_t* tile, const uint8_t* s, int64_t rb, int n, int K, int t, float gain) {
  constexpr int L = low(F) ? loads16(F) : chunk_codes(F) / 2048, X = low(F) ? extra(F) : 0, hd = low(F) ? head_d(F) : F == Fmt::K6 ? 128 : 0,
                hr = low(F) ? head_row(F) : F == Fmt::X4 || F == Fmt::S8 ? 8 : 16, per = kGrp * chunk_groups(F), sb = src_block(F), by = src_bytes(F), all = per / sb * by;
  constexpr int hr0 = F == Fmt::K6 ? 0 : hd, d0 = F == Fmt::K6 ? 1024 : 0;  // (Q6_K: d behind the rows)
  const int C = chunks(F, K);
  alignas(64) uint32_t code[(4 * L + X) * 32 + 4], hb[16 * 4 + 4];
  alignas(16) uint8_t tmp[per / sb * by + 16];
  for (int c = 0; c < C; c++) {
    uint32_t ds[16] = {};
    if (n < 16) memset(code, 0, sizeof code), memset(hb, 0, sizeof hb);
    const int k0 = c * per, have = std::min(per, K - k0) / sb * by;
    for (int r = 0; r < n; r++) {
      const uint8_t* x = s + r * rb + (int64_t)(k0 / sb) * by;
      if (have < all) {
        memcpy(tmp, x, have);
        memset(tmp + have, 0, all - have);
        if (F == Fmt::S4)  // (a code of 8 is the 0 there)
          for (int i = have; i < all; i += by) memset(tmp + i + 2, 0x88, 16);
        x = tmp;
      }
      if (r + 1 < n) _mm_prefetch((const char*)(x + rb + 256), _MM_HINT_T0);
      for (int h = 0; h < 2; h++) {
        uint32_t o[24];
        lane<F>(x, h, o);
        const int l = 16 * h + r;
        for (int i = 0; i < L; i++) memcpy(code + 128 * i + 4 * l, o + 4 * i, 16);
        for (int i = 0; i < X; i++) code[128 * L + X * l + i] = o[4 * L + i];
      }
      uint32_t o[4] = {};
      ds[r] = head<F>(x, o);
      memcpy(hb + hr / 4 * r, o, hr);
    }
    uint8_t* const cw = tile + c * (int64_t)chunk_codes(F);
    for (int i = 0; i < L; i++) stream(cw + 2048 * i + 512 * t, (const uint8_t*)(code + 128 * i), 512);
    if (X) stream(cw + 2048 * L + 128 * X * t, (const uint8_t*)(code + 128 * L), 128 * X);
    uint8_t* const hw = tile + C * (int64_t)chunk_codes(F) + c * (int64_t)chunk_head(F);
    if (hr) memcpy(hw + hr0 + 16 * t * hr, hb, 16 * hr);
    if (hd == 256) for (int r = 0; r < 16; r++) memcpy(hw + 4 * (4 * r + t), &ds[r], 4);
    if (hd == 128) for (int r = 0; r < 16; r++) memcpy(hw + d0 + 2 * (4 * r + t), &ds[r], 2);
    if (F == Fmt::F4) {
      const float g[4] = {gain, 0.f, 0.f, 0.f};
      memcpy(hw + kTile * hr + 4 * t, g, 4);
      if (t == 0) memset(hw + kTile * hr + 16, 0, 48);
    }
  }
}
}  // namespace

void blocks16(uint8_t* tile, const uint8_t* s, int64_t rb, int n, kern::bq::Fmt f, int K, int t, float gain) {
  switch (f) {
#define F(x) case Fmt::x: return frag<Fmt::x>(tile, s, rb, n, K, t, gain);
    F(K4) F(K5) F(K6) F(X4) F(S4) F(S8) F(I2A) F(I2B) F(I2S) F(I3A) F(I3S) F(I1S) F(I1M) F(K3) F(K2) F(S2) F(N4) F(S5) F(F4) F(A5) F(A4) F(M4) F(T2) F(B1) F(NF) F(NB)
#undef F
    default: break;
  }
}

}  // namespace korat::datapath
