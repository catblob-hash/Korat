
// all the images a tap goes through, a multiple of 32. They lie where RDNA4's other layouts would: ConvParams::wf (Direct), ConvParams::wz (Wino, or WinoUp for a convolution that is always
// launched upsampled: a cell then has nine products of the sixteen). ConvParams::w stays rows. Host and device code, nothing but this file.
//
// All three: [range of 32 output channels][step][2][32 lanes][16 bytes], a step 16 input channels k at one tap or point. Lane l of half h has the columns 16 h + l / 4 and + 8 (words 2, 3), of each the
// input channels 2 (l & 3), + 1 (even words) and + 8 (odd words). The column at place 8 j + 2 t + b of a range is channel 8 t + 2 j + b, so that a lane of the kernels ends with 8 neighbouring channels.
//   Direct  steps: [group of 16 input channels][tap]
//   Wino    steps: turns of 64 input channels (an odd 32 last by themselves), each the points of Winograd's F(2 x 2, 3 x 3) in the order in which the kernel walks (WinoTurn), scaled by powers of two
// Ranges behind Cout's last one are zeros, up to whole tiles.
#pragma once
#include <cstddef>
#include <cstdint>

#if defined(__CUDACC__) || defined(__HIPCC__) || defined(__CUDA__)
#define KORAT_CW __host__ __device__ inline
#else
#define KORAT_CW inline
#endif

namespace kern::nv {

enum class ConvW { Rows = 0, Direct = 1, Wino = 2, WinoUp = 3 };

// A tile of the kernels has 32, 64, 128 or 256 output channels: 256 are taken only where this many ranges are whole ones
KORAT_CW constexpr int conv_ranges(int Cout) { return (Cout + 127) / 128 * 4; }
KORAT_CW constexpr int wino_turns(int Cin) { return (Cin + 63) / 64; }
constexpr int kConvStep = 1024;  // bytes
KORAT_CW constexpr int64_t conv_steps(ConvW l, int Cin, int taps) {
  const int wide = Cin / 64, odd = Cin % 64 != 0;
  return l == ConvW::Direct ? (int64_t)Cin / 16 * taps : l == ConvW::Wino ? 64ll * wide + 32 * odd : 36ll * wide + 18 * odd;
}
KORAT_CW constexpr int64_t conv_range_bytes(ConvW l, int Cin, int taps) { return conv_steps(l, Cin, taps) * kConvStep; }
KORAT_CW constexpr int64_t conv_weight_bytes(ConvW l, int Cin, int Cout, int taps) { return conv_ranges(Cout) * conv_range_bytes(l, Cin, taps); }
// output channel c of a range -> its place there
KORAT_CW constexpr int conv_place(int c) { return 8 * ((c & 7) >> 1) + 2 * (c >> 3) + (c & 1); }
// the byte in a step of the pair of input channels (k, k + 1), k even, below 16, for the column at that place
KORAT_CW constexpr int conv_pair_at(int place, int k) { return (place >> 4) * 512 + ((place & 7) * 4 + ((k & 7) >> 1)) * 16 + ((place >> 3 & 1) * 2 + (k >> 3)) * 4; }

// The points of a turn. One dimension, taps g0 g1 g2: basis M (0): the points (g0 + g1 + g2) / 2 and (g0 - g1 + g2) / 2; basis E (1): g0 and -g2. Two: a basis for rows and one for columns, points (a, b).
// k: which 16 of the turn's input channels; e: the point times 2^e (2^(e + 1) for each M where the picture is upsampled: there the first point of M alone is needed, and stands for both)
struct WinoStep { int8_t k, ph, a, b, e; };  // ph: 2 rows' basis + columns' basis
struct WinoTurn {
  WinoStep s[64] = {};
  int n = 0;
  constexpr WinoTurn(bool wide, bool ups) {
    constexpr int phases[2][4] = {{0, 1, 3, 2}, {2, 3, 1, 0}};  // MM ME EE EM, back
    int was = 0, e = 0;
    auto flip = [](int p, int q) { return p == q ? -1 : (p ^ q) == 2 ? 0 : 1; };  // the dimension in which they differ
    for (int c = 0; c < 2; c++)
      for (int i = 0; i < 4; i++) {
        const int ph = phases[c][i], next = i < 3 ? phases[c][i + 1] : ph, f = flip(was, ph);
        if (f >= 0 && (was >> (f ? 0 : 1) & 1)) e++;
        for (int g = wide ? 0 : c; g < (wide ? 2 : c + 1); g++) {
          const int k = wide ? 2 * c + g : g;
          const int before = flip(was, ph), behind = flip(ph, next);
          int look = wide ? (g == 0 ? before : behind) : before;
          if (look < 0) look = g == 0 || !wide ? behind : before;
          for (int j = 0; j < 4; j++) {
            const bool rows = ups || look != 0;  // a by a, or b by b
            const int a = rows ? j >> 1 : j & 1, b = rows ? j & 1 : j >> 1;
            if (ups && ((a && !(ph & 2)) || (b && !(ph & 1)))) continue;
            s[n++] = {(int8_t)k, (int8_t)ph, (int8_t)a, (int8_t)b, (int8_t)e};
          }
        }
        was = ph;
      }
  }
};
// the scale of turn t of n, as a power of two
KORAT_CW constexpr int wino_scale(int t, int n) { return 3 * t - 3 * n / 2; }

inline uint16_t conv_bf16(float f) {  // nearest, even
  uint32_t u;
  __builtin_memcpy(&u, &f, 4);
  if ((u & 0x7fffffffu) > 0x7f800000u) return (uint16_t)(u >> 16 | 0x40);
  return (uint16_t)((u + 0x7fffu + (u >> 16 & 1u)) >> 16);
}
inline float conv_f32(uint16_t h) {
  const uint32_t u = (uint32_t)h << 16;
  float f;
  __builtin_memcpy(&f, &u, 4);
  return f;
}
inline float conv_pow2(int e) {
  const uint32_t u = (uint32_t)(e + 127) << 23;
  float f;
  __builtin_memcpy(&f, &u, 4);
  return f;
}

// Row `w` [taps][Cin] of output channel c of a range -> its places in the range at `out` (whose other rows stay as they are). taps: 9, or 1 (Direct alone)
inline void conv_row(ConvW l, const uint16_t* w, int Cin, int taps, int c, uint8_t* out) {
  const int at = conv_place(c);
  if (l == ConvW::Direct) {
    for (int g = 0; g < Cin / 16; g++)
      for (int t = 0; t < taps; t++, out += kConvStep)
        for (int k = 0; k < 16; k += 2) __builtin_memcpy(out + conv_pair_at(at, k), w + (size_t)t * Cin + 16 * g + k, 4);
    return;
  }
  static constexpr WinoTurn kTurn[2][2] = {{{false, false}, {false, true}}, {{true, false}, {true, true}}};
  const bool ups = l == ConvW::WinoUp;
  const int turns = wino_turns(Cin);
  for (int t = 0; t < turns; t++) {
    const WinoTurn& T = kTurn[(t + 1) * 64 <= Cin][ups];
    for (int i = 0; i < T.n; i++, out += kConvStep) {
      const WinoStep& s = T.s[i];
      const uint16_t* x = w + (size_t)t * 64 + 16 * s.k;
      const float scale = conv_pow2(s.e + wino_scale(t, turns) + (ups ? !(s.ph & 2) + !(s.ph & 1) : 0));
      float v[16];
      for (int k = 0; k < 16; k++) {
        float r[3];  // the three rows of taps at the columns' point
        for (int y = 0; y < 3; y++) {
          const float g0 = conv_f32(x[(size_t)(3 * y) * Cin + k]), g1 = conv_f32(x[(size_t)(3 * y + 1) * Cin + k]), g2 = conv_f32(x[(size_t)(3 * y + 2) * Cin + k]);
          r[y] = s.ph & 1 ? (s.b ? -g2 : g0) : .5f * (s.b ? g0 - g1 + g2 : g0 + g1 + g2);
        }
        v[k] = (s.ph & 2 ? (s.a ? -r[2] : r[0]) : .5f * (s.a ? r[0] - r[1] + r[2] : r[0] + r[1] + r[2])) * scale;
      }
      for (int k = 0; k < 16; k += 2) {
        const uint16_t two[2] = {conv_bf16(v[k]), conv_bf16(v[k + 1])};
        __builtin_memcpy(out + conv_pair_at(at, k), two, 4);
      }
    }
  }
}

}  // namespace kern::nv
