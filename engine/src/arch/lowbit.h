

#pragma once
#include "arch/kernels.h"

namespace kern::lb {

constexpr int kGrp = 128;
constexpr int kTile = 64;
KORAT_HD constexpr int tile_rows(int bits) { return bits == 8 ? 16 : 8; }
KORAT_HD constexpr int qmax(int bits) { return bits == 8 ? 127 : 32639; }
constexpr int kMaxK = 32768;

constexpr DT kType = (DT)10;
constexpr DT kType8 = (DT)11;

enum class Fmt : int { B1 = 0, B2 = 1, T5 = 2 };

KORAT_HD constexpr int64_t code_bytes(Fmt f, int G) { return f == Fmt::B1 ? G * 1024ll : f == Fmt::B2 ? G * 2048ll : G / 5 * 8192ll + G % 5 * 2048ll; }
KORAT_HD constexpr int64_t tile_bytes(Fmt f, int K) { return code_bytes(f, K / kGrp) + K / kGrp * 128ll; }

KORAT_HD constexpr int seg_groups(Fmt f, int G) { return f == Fmt::B1 ? 2 * ((G + 7) / 8) : 5 * ((G + 19) / 20); }

constexpr int64_t bytes(Fmt f, int64_t N, int K) { return (N + kTile - 1) / kTile * tile_bytes(f, K) + 8192; }

KORAT_HD inline void trits5(const uint32_t p[8], uint32_t s[5], uint32_t z[5]) {
  const uint32_t g0 = p[3] & ~p[2], k = p[4] & g0;
  const uint32_t c4 = (k & p[7]) | (~k & p[4]), c3 = (k & p[6]) | (~k & p[3]), c2 = (k & p[5]) | (~k & p[2]), c1 = p[1], c0 = p[0];
  const uint32_t h = p[6] & ~p[5];
  s[4] = h | k;
  z[4] = s[4] | p[7];
  s[3] = (p[6] & p[5]) | k;
  z[3] = (h & p[7]) | (k | p[5]);
  const uint32_t f = c1 & ~c0, g = c3 & ~c2;
  s[2] = f | g;
  z[2] = s[2] | c4;
  s[1] = c3 & ~f;
  z[1] = (f & c4) | (~f & (c2 | c3));
  s[0] = (f & c3) | (~f & c1);
  z[0] = (f & c2) | c0;
}

struct T5Enc { uint8_t code[243]; };
inline T5Enc t5_table() {
  T5Enc e{};
  bool have[243] = {};
  for (int c = 0; c < 256; c++) {
    uint32_t p[8], s[5], z[5];
    for (int i = 0; i < 8; i++) p[i] = c >> i & 1;
    trits5(p, s, z);
    int ix = 0, m = 1;
    bool ok = true;
    for (int i = 0; i < 5; i++, m *= 3) {
      const int si = s[i] & 1, zi = z[i] & 1;
      ok &= zi || !si;
      ix += (si ? 0 : zi ? 2 : 1) * m;
    }
    if (ok && !have[ix]) have[ix] = true, e.code[ix] = (uint8_t)c;
  }
  return e;
}

KORAT_HD constexpr int64_t xtile_bytes(int K, int bits) { return K / kGrp * (2048ll + 4 * tile_rows(bits)); }
constexpr int64_t x_bytes(int64_t M, int K, int bits) { return (M + tile_rows(bits) - 1) / tile_rows(bits) * xtile_bytes(K, bits); }

enum class Src : int { Q1 = 0, Q2_64 = 1, Q2_128 = 2, T128 = 3, F16 = 4, BF16 = 5, Frag16 = 6 };
constexpr int64_t src_row(Src t, int64_t K) {
  return t == Src::Q1 ? K / 128 * 18 : t == Src::Q2_64 ? K / 64 * 18 : t == Src::Q2_128 ? K / 128 * 34 : t == Src::T128 ? K / 128 * 28 : K * 2;
}

enum : int { kHas2 = 1, kTwoScales = 2, kNoCodes = 4, kHas0 = 8 };
void scan(const void* rows, Src t, int N, int K, int* flags, hipStream_t st);

struct PackA {
  const uint8_t* src = nullptr;
  Src t = Src::Q1;
  Fmt f = Fmt::B1;
  int N = 0, K = 0;
  const int* row = nullptr;
  const int* col = nullptr;
  uint8_t* out = nullptr;
};
void pack(const PackA& a, hipStream_t st);

void unpack(const uint8_t* w, Fmt f, int N, int K, bool f16, void* out, hipStream_t st);

struct ActA {
  const void* x = nullptr;
  int64_t ldx = 0;
  bool x32 = true;
  int M = 0, K = 0;
  const float* vec = nullptr;
  bool rms = false;
  float eps = 0.f;
  int had = 0;
  int bits = 16;
  uint8_t* q = nullptr;
};
bool act_ok(const ActA& a);
inline float act_scale(int had, int bits) { return (float)(1.0 / (had == 512 ? 22.627416997969522 : had == 1024 ? 32.0 : had == 2048 ? 45.254833995939045 : had == 4096 ? 64.0 : 1.0) / qmax(bits) / 64.0); }
void act(const ActA& a, hipStream_t st);

struct ProdA {
  const uint8_t* x = nullptr;
  int M = 0;
  const uint8_t* w = nullptr;
  Fmt f = Fmt::B1;
  int N = 0, K = 0;
  void* out = nullptr;
  int64_t ldo = 0;
  OutMode mode = OutMode::StoreBF16;
  bool swiglu = false;
  int bits = 16;
  int plan = 0;
};
bool prod_ok(const ProdA& a);

void prod(const ProdA& a, hipStream_t st);

}

namespace kern::hip::lb {
void act(const kern::lb::ActA& a, hipStream_t st);
void prod(const kern::lb::ProdA& a, hipStream_t st);
void unpack(const uint8_t* w, kern::lb::Fmt f, int N, int K, bool f16, void* out, hipStream_t st);
}
