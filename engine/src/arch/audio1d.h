

#pragma once
#include <cstdint>
#include <vector>
#include "arch/kernels.h"

namespace kern {

void snake1d(const float* x, float* y, int B, int C, int L, const float* ab, hipStream_t st);

enum class Point1d : int { Elu = 0, Leaky = 1, Tanh = 2 };
void point1d(Point1d f, float a, const float* x, float* y, int64_t n, hipStream_t st);

enum class Act1d : int { Snake = 0, Gelu = 1, Polar = 2, Elu = 3, Leaky = 4, Tanh = 5, Silu = 6 };
struct Conv1dStep {
  const float* x = nullptr; int B = 1, Cin = 0, L = 0;
  const float* w = nullptr; const float* b = nullptr;
  int Cout = 0, taps = 1, dil = 1, in_off = 0, up = 1;
  int stride = 1;
  const float* wp = nullptr;

  int nt = 0, nw = 0;

  int np = 0;
  int N = 0;
  const float* resid = nullptr;
  const float* gamma = nullptr;
  Act1d act = Act1d::Snake;
  const float* ab = nullptr;
  float cap = 0.f;
  float* y = nullptr; float* sy = nullptr;
  bool rows = false;

  const uint16_t* wf = nullptr; int fv = 0, fw = 0;
  int pack = 0;

};
void conv1d_step(const Conv1dStep& a, hipStream_t st);
constexpr int tconv_taps(int k, int up) { return (k + up - 1) / up; }

constexpr int conv1d_group(int Cout) { return Cout <= 16 ? 8 : 32; }
constexpr int kConv1dPad = 32;

constexpr int kConv1dAhead = 2048;
std::vector<float> conv1d_pack(const float* w, int up, int Cout, int K);

std::vector<float> conv1d_pack(const float* w, int up, int Cout, int taps, int Cin);

void conv1d_rule(const Conv1dStep& a, int wgps, int& nt, int& nw, int& np);

struct ResUnit1d {
  const float* sx = nullptr; const float* x = nullptr; int B = 1, C = 0, L = 0;
  const float* w = nullptr; const float* b = nullptr; int taps = 7, dil = 1, in_off = 0;
  const float* ab1 = nullptr;
  const float* w1 = nullptr; const float* b1 = nullptr;
  const float* wp = nullptr; const float* wp1 = nullptr;
  const float* ab = nullptr;

  int nt = 0, nw = 0, nt1 = 0, nw1 = 0;

  const uint16_t* wf = nullptr; const uint16_t* wf1 = nullptr; int fv = 0, fw = 0, fv1 = 0, fw1 = 0, fu = 0;
  float* y = nullptr; float* sy = nullptr;
  float* tmp = nullptr;
};
void res_unit1d(const ResUnit1d& a, hipStream_t st);

struct CodeSum {
  const int* codes = nullptr; int T = 0, Q = 0;
  const float* table = nullptr; int V = 0, D = 0;
  const int* row = nullptr; const float* rows = nullptr;
  const float* bias = nullptr; float scale = 1.f;
  float* out = nullptr; int64_t ldo = 0; bool planes = false;
};
void code_sum(const CodeSum& a, hipStream_t st);

struct Fsq { const int* codes = nullptr; int T = 0, G = 1, nd = 0; int levels[8] = {}; float* out = nullptr; };
void fsq_values(const Fsq& a, hipStream_t st);

struct MaskScore {
  const float* c = nullptr; const float* u = nullptr; int T = 0, Q = 0, V = 0; float g = 0.f; int mask = -1;
  int* token = nullptr; float* score = nullptr;
};
void mask_score(const MaskScore& a, hipStream_t st);

struct MaskPick {
  int* codes = nullptr; int* also = nullptr;
  const int* token = nullptr; const float* score = nullptr; const float* noise = nullptr;
  int T = 0, Q = 0, k = 0, mask = 0;
  float penalty = 0.f, heat = 1.f;
  bool last = false;
  uint32_t* keys = nullptr;
};
void mask_pick(const MaskPick& a, hipStream_t st);

struct MaskFew {
  const float* c = nullptr; const float* u = nullptr; int T = 0, Q = 0, V = 0, K = 0; float g = 0.f; int mask = -1;
  float* value = nullptr; int* index = nullptr;
};
constexpr int kFewMaxV = 2112;
void mask_few(const MaskFew& a, hipStream_t st);

struct DwNorm1d {
  const float* x = nullptr; int T = 0, C = 0;
  const float* w = nullptr; const float* b = nullptr; int taps = 7, dil = 1, pad = 3;

  const float* nw = nullptr; const float* nb = nullptr; float eps = 1e-6f; bool rms = false; bool norm = true;
  float* y = nullptr;
};
void dw_norm1d(const DwNorm1d& a, hipStream_t st);

struct ConvNeXt1d {
  DwNorm1d dw;
  const float* w1 = nullptr; const float* wp1 = nullptr; const float* b1 = nullptr; int I = 0;
  const float* w2 = nullptr; const float* wp2 = nullptr; const float* b2 = nullptr; const float* gamma = nullptr;
  float* y = nullptr;
  float* h = nullptr; float* m = nullptr;
  int nt1 = 0, nw1 = 0, nt2 = 0, nw2 = 0;
  const uint16_t* wf1 = nullptr; const uint16_t* wf2 = nullptr; int fv1 = 0, fw1 = 0, fv2 = 0, fw2 = 0;
};
void convnext1d(const ConvNeXt1d& a, hipStream_t st);

void lerp1d(const float* x, int C, int T, int up, float* y, hipStream_t st);

void mul_ends1d(float* y, int64_t N, int head, int tail, const float* f, hipStream_t st);

struct Dots1d {
  const float* w = nullptr;
  const float* x = nullptr;
  const float* b = nullptr;
  const float* plus = nullptr;
  float* y = nullptr;
  int64_t rows = 0;
  int k = 0;
};
void dots1d(const Dots1d& a, hipStream_t st);

}
