

#pragma once
#include "arch/kernels.h"

namespace kern {

struct ZipMap { float* x = nullptr; int T = 0, F = 0, C = 0; int64_t lt = 0, lf = 0; };

void zip_norm(const ZipMap& m, const float* w, const float* b, const float* slope, bool border, double* sums, hipStream_t st);

enum class ZipAct : int { SwooshL = 1, SwooshR = 2 };
void zip_act(float* x, int64_t n, ZipAct act, hipStream_t st);

struct ZipSeq { int S = 0, B = 0, ss = 1, bs = 1; };

void zip_weights(const float* x, const ZipSeq& q, int H, int dq, int dp, const float* pos, float* a, hipStream_t st);

void zip_apply(const float* a, const float* v, const ZipSeq& q, int H, int d, float* y, hipStream_t st);

void zip_gate_in(const float* x, int64_t n, int d, float* y, hipStream_t st);
void zip_gate_out(const float* x, int64_t n, int d, float* y, hipStream_t st);

void zip_conv1(const float* x, const ZipSeq& q, int C, const float* w, const float* b, int K, float* y, hipStream_t st);

void zip_bypass(const float* from, int64_t n, int C, const float* s, const float* bias, float scale, float* y, hipStream_t st);

void zip_down(const float* x, int T, int F, int C, bool over_f, int d, const float* p, float* y, hipStream_t st);
void zip_up(const float* x, int T, int F, int C, bool over_f, int d, float* y, hipStream_t st);

namespace hip {
decltype(kern::zip_norm) zip_norm;
decltype(kern::zip_act) zip_act;
decltype(kern::zip_weights) zip_weights;
decltype(kern::zip_apply) zip_apply;
decltype(kern::zip_gate_in) zip_gate_in;
decltype(kern::zip_gate_out) zip_gate_out;
decltype(kern::zip_conv1) zip_conv1;
decltype(kern::zip_bypass) zip_bypass;
decltype(kern::zip_down) zip_down;
decltype(kern::zip_up) zip_up;
}

}
