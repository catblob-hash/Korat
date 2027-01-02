#pragma once
#include "arch/kernels.h"
#include "arch/stored_rows.h"

namespace kern {

void delta_low_rank(float* D, int N, int K, const int* rows, const float* B, const float* A, int R, float scale, hipStream_t st);

void delta_hadamard(float* D, const float* P, const float* Q, int64_t n, float scale, hipStream_t st);

void delta_kron(float* D, int N, int K, const int* rows, const float* w1, int K1, const float* w2, int N2, int K2, float scale, hipStream_t st);

void delta_rows(float* D, int N, int K, const int* rows, const float* F, float scale, hipStream_t st);

void delta_dora(float* D, const float* W, const float* C, int N, int K, const int* rows, const float* mag, bool by_row, float strength, float* len, hipStream_t st);

void decode_weight_rows32(const StoredRows& a, float* y, hipStream_t st);

void change_weight_rows(const StoredRows& a, const float* D, hipStream_t st);

}
