

#pragma once
#include "arch/kernels.h"

namespace kern {

constexpr int NA_CUBE = 2048;
constexpr int64_t na_kv_row(int heads) { return (int64_t)heads * 128; }
struct NaGrid {
  int T = 0, H = 0, W = 0, heads = 0;
  int win[3] = {};
  constexpr int n(int a) const { return a == 0 ? T : a == 1 ? H : W; }
  constexpr int cubes(int a) const { return (n(a) + 1) / 2; }
  constexpr int64_t rows() const { return (int64_t)T * H * W; }
  constexpr int64_t head_bytes() const { return (int64_t)cubes(0) * cubes(1) * cubes(2) * NA_CUBE; }
  constexpr size_t kv_bytes() const { return (size_t)(heads * head_bytes()); }
  constexpr int shift(int a) const { return win[a] / 2 & 1; }
  constexpr int brick(int a) const { return a == 2 ? 4 : 2; }
  constexpr int bricks(int a) const { return (n(a) + shift(a) + brick(a) - 1) / brick(a); }
  constexpr int reach(int a) const { return (win[a] + brick(a) - 1) / 2; }
};
inline bool na_grid_ok(const NaGrid& g) {
  for (int a = 0; a < 3; a++)
    if (g.win[a] < 3 || g.win[a] % 2 == 0 || g.win[a] > 11 || g.n(a) < g.win[a]) return false;
  return g.heads > 0 && g.reach(0) % 2 == 0;
}

inline bool na3d_range_ok(float gq, float gk) { return 64.f * gq * gk / 8.f * 1.4426950408889634f <= 100.f; }

struct NaEpi {
  NaGrid g;
  const float* qw = nullptr; const float* kw = nullptr;
  float eps = 1e-6f;
  const float* rope[3] = {};
  bf16_t* q = nullptr; int64_t ldq = 0;
  uint8_t* kv = nullptr;
  int wide = -1;
};
void na_epi(const bf16_t* x, int64_t ldx, int64_t r0, int M, const NaEpi& e, hipStream_t st);

constexpr bool na_epi_whole(const NaGrid& g, int64_t r0, int64_t M) {
  const int64_t two = (int64_t)2 * g.H * g.W;
  return r0 % two == 0 && (M % two == 0 || r0 + M == g.rows());
}

struct NaAttn {
  NaGrid g;
  const bf16_t* q = nullptr; int64_t ldq = 0;
  const uint8_t* kv = nullptr;
  bf16_t* o = nullptr; int64_t ldo = 0;
  int b0 = 0, b1 = 0;
  int gt = 0, gh = 0, gw = 0;
  bool free = false;
};
void na_attn(const NaAttn& a, hipStream_t st);

constexpr int na_plane(const NaGrid& g, int b) { return b <= 0 ? 0 : b * 2 - g.shift(0) < g.T ? b * 2 - g.shift(0) : g.T; }

constexpr uint32_t na_more(int layer, bool first, bool second) { return (uint32_t)layer | (uint32_t)first << 30 | (uint32_t)second << 31; }
struct NaJoint {
  NaAttn a;
  bool box = true;
  const uint32_t* more = nullptr; int n_more = 1;
  int layers = 0;
  constexpr int64_t head_bytes() const { return (int64_t)layers * a.g.cubes(1) * a.g.cubes(2) * NA_CUBE; }
};
inline bool na_joint_ok(const NaJoint& j) {
  const NaGrid& g = j.a.g;
  for (int x = 1; x < 3; x++)
    if (g.win[x] < 5 || g.win[x] % 2 == 0 || g.win[x] > 11 || g.n(x) < g.win[x]) return false;
  if (j.box ? !na_grid_ok(g) || j.layers < g.cubes(0) : g.win[0] != 1) return false;
  return g.heads > 0 && g.T > 0 && j.more && (j.n_more == 1 || j.n_more == 2);
}
void na_joint(const NaJoint& a, hipStream_t st);

struct RowNorm16 {
  const bf16_t* x = nullptr; int64_t ldx = 0;
  int M = 0, K = 0;
  const float* a = nullptr; const float* b = nullptr;
  float eps = 1e-6f;
  bf16_t* y = nullptr; int64_t ldy = 0; Layout ol = Layout::Rows; int or0 = 0;
  int tile = -1;
};
void row_norm16(const RowNorm16& a, hipStream_t st);

struct NaHead {
  NaEpi e;
  const bf16_t* x = nullptr;
  const float* a = nullptr; const float* b = nullptr;
  const bf16_t* w = nullptr; const float* bias = nullptr;
  int t0 = 0, nt = 0;
  int nw = 0;
  bool free = false;
};
void na_head(const NaHead& a, hipStream_t st);

struct NaTail {
  const bf16_t* o = nullptr; const bf16_t* c = nullptr; bf16_t* x = nullptr;
  int M = 0;
  const bf16_t* wo = nullptr; const float* bo = nullptr;
  const float* a = nullptr; const float* b = nullptr; float eps = 1e-6f;
  const bf16_t* wu = nullptr;
  const bf16_t* wd = nullptr;
  const bf16_t* wc = nullptr; const float* bc = nullptr;
  int nw = 0;
  bool free = false;
};
void na_tail(const NaTail& a, hipStream_t st);

struct NaShuffle {
  const bf16_t* x = nullptr;
  int T = 0, H = 0, W = 0, C = 0, st = 1, ss = 1;
  bool drop = false;
  int64_t r0 = 0; int M = 0;
  bf16_t* y = nullptr;
};
void na_shuffle(const NaShuffle& a, hipStream_t st);

void noise_bf16(uint64_t seed, int64_t at, int64_t n, bf16_t* y, hipStream_t st);

struct NaCompose {
  const bf16_t* x = nullptr; int64_t ldx = 0;
  int T = 0, h = 0, w = 0;
  int y0 = 0, x0 = 0, H = 0, W = 0;
  int ey = 0, ex = 0, et = 0, ky = 0, kx = 0, kt = 0;
  const float* up = nullptr; int up_rows = 0;
  int up_at = 0;
  const float* left = nullptr; int left_cols = 0, left_at = 0;
  const float* tail = nullptr; int tail_at = 0;
  float* down = nullptr; float* right = nullptr; float* tail_out = nullptr;
  uint8_t* out = nullptr; float* val = nullptr;
};
void na_compose(const NaCompose& a, hipStream_t st);

namespace hip {
void na_head(const NaHead& a, hipStream_t st);
void na_tail(const NaTail& a, hipStream_t st);
void na_compose(const NaCompose& a, hipStream_t st);
void na_epi(const bf16_t* x, int64_t ldx, int64_t r0, int M, const NaEpi& e, hipStream_t st);
void na_attn(const NaAttn& a, hipStream_t st);
void na_joint(const NaJoint& a, hipStream_t st);
void row_norm16(const RowNorm16& a, hipStream_t st);
void na_shuffle(const NaShuffle& a, hipStream_t st);
void noise_bf16(uint64_t seed, int64_t at, int64_t n, bf16_t* y, hipStream_t st);
}

}
