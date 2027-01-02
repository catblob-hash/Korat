

#pragma once
#include "arch/style1d.h"

namespace kern {

enum class NormAct : int { None = 0, Mish = 1 };
struct NormAct1d {
  const float* x = nullptr; float* y = nullptr;
  const float* w = nullptr; const float* b = nullptr; const float* e = nullptr;
  int B = 1, C = 0, T = 0;
  float eps = 1e-5f;
  int act = 0;
};
void norm_act1d(const NormAct1d& a, hipStream_t st);

constexpr int kHeadRelPad = 64;
struct HeadAttn1d {
  const float* qkv = nullptr; float* o = nullptr;
  int B = 1, H = 0, T = 0, n = 0;
  float scale = 0.125f;
  int zero = 0;
  const float* p = nullptr; const float* c = nullptr;
  int R = 0;
  int nw = 0;
};
void head_attn1d(const HeadAttn1d& a, hipStream_t st);

struct PackedAttn1d { const float* qkv = nullptr; float* o = nullptr; int B = 1, H = 0, T = 0, n = 0; float scale = 0.125f; int pack = 0; };
constexpr int packed_block1d(int rows) { return (rows + 1) * 64; }
void packed_attn1d(const PackedAttn1d& a, hipStream_t st);

struct FlowStep1d { float* x = nullptr; float* x2 = nullptr; const float* v = nullptr; const float* u = nullptr; int64_t n = 0; float g1 = 1.f, g = 0.f, dt = 0.f; };
void flow_step1d(const FlowStep1d& a, hipStream_t st);

constexpr int kHiftTaps = 16, kHiftHop = 4, kHiftBins = 9;
void hift_source1d(const HarmonicSource& a, hipStream_t st);

void hift_istft1d(const SineIstft& a, hipStream_t st);

struct Turn1d { const float* x = nullptr; float* y = nullptr; int64_t xs = 0, ys = 0; int C = 0, T = 0, ld = 0, B = 1; };
void rows_of_planes1d(const Turn1d& a, hipStream_t st);
void planes_of_rows1d(const Turn1d& a, hipStream_t st);

void cam_context1d(const float* x, int C, int T, int seg, float* y, hipStream_t st);

void cam_gate1d(const float* v, const float* m, int C, int T, int seg, float* y, hipStream_t st);

namespace hip {
void norm_act1d(const NormAct1d& a, hipStream_t st);
void head_attn1d(const HeadAttn1d& a, hipStream_t st);
void packed_attn1d(const PackedAttn1d& a, hipStream_t st);
void flow_step1d(const FlowStep1d& a, hipStream_t st);
void hift_source1d(const HarmonicSource& a, hipStream_t st);
void hift_istft1d(const SineIstft& a, hipStream_t st);
void turn1d(const Turn1d& a, bool to_rows, hipStream_t st);
void cam_context1d(const float* x, int C, int T, int seg, float* y, hipStream_t st);
void cam_gate1d(const float* v, const float* m, int C, int T, int seg, float* y, hipStream_t st);
}

}
