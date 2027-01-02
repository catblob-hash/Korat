

#pragma once
#include "arch/kernels.h"

namespace kern {

constexpr int WIN_T = 2, WIN_S = 8, WIN_ROWS = WIN_T * WIN_S * WIN_S;
constexpr int WIN_B = 0x8000;

constexpr int64_t win_row(int f, int y, int x, int nx) {
  return ((int64_t)(y / WIN_S) * nx + x / WIN_S) * (2 * WIN_ROWS) + (f / WIN_T) * WIN_ROWS + (f % WIN_T) * (WIN_S * WIN_S) + (y % WIN_S) * WIN_S + x % WIN_S;
}
constexpr int64_t win_bytes(bool q8) { return (int64_t)(WIN_ROWS / ring128_bk(q8)) * ring128_tbt(q8); }

struct WinAttnArgs {
  const void* q = nullptr;
  const float* sq = nullptr;
  int64_t ldq = 0;
  const void *ta = nullptr, *tb = nullptr;
  int64_t hsA = 0, hsB = 0;
  const uint16_t* list = nullptr;
  int lstep = 0;
  int64_t lhead = 0;
  int M = 0, H = 0;
  float scale = 0.f;
  const float* q_ss = nullptr;
  int q_ldss = 0;
  float q_eps = 0.f;
  bool q8 = false;
  bf16_t* o = nullptr;
  int64_t ldo = 0;
  Layout ol = Layout::Rows;
  int nw = 4;
};
void win_attention(const WinAttnArgs& a, hipStream_t st);

struct WinPoolArgs {
  const void* x = nullptr;
  const float* s = nullptr;
  bool tiles = false, q8 = false;
  int64_t ldx = 0;
  int n = 0, H = 0;
  float* y = nullptr;
};
void win_pool(const WinPoolArgs& a, hipStream_t st);

struct WinScoreArgs {
  const float *q = nullptr, *ka = nullptr, *kb = nullptr;
  const uint16_t* cand = nullptr;
  int cstep = 0;
  int n = 0, nb = 0, H = 0, slots = 0;
  float scale = 0.f;
  float* p = nullptr;
};
void win_scores(const WinScoreArgs& a, hipStream_t st);

struct WinPickArgs {
  const float* p = nullptr;
  const uint16_t* cand = nullptr;
  int cstep = 0;
  int n = 0, H = 0, slots = 0;
  int64_t keep = 0;
  uint16_t* list = nullptr;
  int lstep = 0;
  void* scratch = nullptr;
};
constexpr size_t win_pick_scratch(int H) { return (size_t)H * (256 * 4 + 16); }
void win_pick(const WinPickArgs& a, hipStream_t st);

struct WinKeepArgs {
  const void* x = nullptr;
  void* y = nullptr;
  int64_t xh = 0, yh = 0, xs = 0, ys = 0, bytes = 0;
  int H = 0, n = 0;
};
void win_keep(const WinKeepArgs& a, hipStream_t st);

struct LqCutArgs {
  const uint8_t* px = nullptr;
  int H = 0, W = 0;
  bf16_t* y = nullptr;
  int64_t ldy = 0;
};
void lq_cut(const LqCutArgs& a, hipStream_t st);

struct LqStackArgs {
  const bf16_t* x = nullptr;
  int h = 0, w = 0, C = 0;
  bf16_t* y = nullptr;
  int64_t ldy = 0;
};
void lq_stack(const LqStackArgs& a, hipStream_t st);

void two_maps(const bf16_t* a, const bf16_t* b, int64_t n, int C, bf16_t* y, hipStream_t st);

struct LqNormArgs {
  const bf16_t* x = nullptr;
  const float* g = nullptr;
  int h = 0, w = 0, C = 0;
  int win = -1;
  bf16_t* y = nullptr;
};
void lq_norm(const LqNormArgs& a, hipStream_t st);

struct TcInArgs {
  const uint8_t* px[4] = {};
  int H = 0, W = 0;
  const float *noise = nullptr, *v = nullptr;
  int f = 0;
  bf16_t* y = nullptr;
};
void tc_in(const TcInArgs& a, hipStream_t st);

struct TcOutArgs {
  const bf16_t* x = nullptr;
  int64_t n = 0;
  uint8_t* y = nullptr;
};
void tc_out(const TcOutArgs& a, hipStream_t st);

void take_rows(const void* x, void* y, const int* idx, int n, int64_t bytes, hipStream_t st);

void mean_rows(const bf16_t* x, bf16_t* y, const int* at, int n, int rows, int K, hipStream_t st);

void edge_add(bf16_t* y, const float* t, int H, int W, int C, hipStream_t st);

void place_map(const bf16_t* x, int H, int W, int C, int r, int a, int b, bf16_t* y, hipStream_t st);

struct BlurArgs {
  const float* x = nullptr; const float* m = nullptr; const float* top = nullptr;
  void* y = nullptr;
  int H = 0, W = 0, d = 1;
};
void blur_step(const BlurArgs& a, hipStream_t st);

namespace hip {
decltype(kern::win_attention) win_attention;
decltype(kern::win_pool) win_pool;
decltype(kern::win_scores) win_scores;
decltype(kern::win_pick) win_pick;
decltype(kern::win_keep) win_keep;
decltype(kern::lq_cut) lq_cut;
decltype(kern::lq_stack) lq_stack;
decltype(kern::two_maps) two_maps;
decltype(kern::lq_norm) lq_norm;
decltype(kern::tc_in) tc_in;
decltype(kern::tc_out) tc_out;
decltype(kern::take_rows) take_rows;
decltype(kern::mean_rows) mean_rows;
decltype(kern::blur_step) blur_step;
decltype(kern::edge_add) edge_add;
decltype(kern::place_map) place_map;
}

}
