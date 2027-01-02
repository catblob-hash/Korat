
#pragma once
#include "arch/kernels.h"

namespace kern {

struct SheetMid {
  const bf16_t* x = nullptr; int64_t ldx = 0; int M = 0;
  const float* w = nullptr;
  const float* nw = nullptr; const float* nb = nullptr; float eps = 1e-5f;
  bf16_t* y = nullptr; int64_t ldy = 0; Layout ol = Layout::Rows;
  int run = 0;
};
void sheet_mid(const SheetMid& a, hipStream_t st);

struct SheetGrn { float* x = nullptr; int I = 0, T = 0; const float* w = nullptr; const float* b = nullptr; float* q = nullptr; };
void sheet_grn(const SheetGrn& a, hipStream_t st);

void sheet_mix(const float* x, float w, float* y, int64_t n, bool first, hipStream_t st);

void sheet_rows(const float* x, int C, int T, float* y, int64_t ldy, hipStream_t st);

constexpr int kMelN = 2048, kMelBands = 128;
struct LogMel {
  const float* x = nullptr; int64_t n = 0;
  const float *window = nullptr, *bank = nullptr, *mean = nullptr, *std = nullptr;
  const double* turns = nullptr;
  int hop = 240, F = 0;
  float* y = nullptr;
};
void log_mel(const LogMel& a, hipStream_t st);

struct PickOn {
  const float* x = nullptr; int V = 0;
  const float* bias = nullptr; int states = 0;
  const float* kind = nullptr; const float* next = nullptr; int kinds = 0;
  const int* count = nullptr;
  int* state = nullptr; int* out = nullptr;
};
void pick_on(const PickOn& a, hipStream_t st);

struct EvenRows { const float* x = nullptr; int64_t ldx = 0; int from = 0, T = 0, C = 0; bf16_t* y = nullptr; };
void even_rows(const EvenRows& a, hipStream_t st);

namespace hip {
void sheet_mid(const SheetMid& a, hipStream_t st);
void sheet_grn(const SheetGrn& a, hipStream_t st);
void sheet_mix(const float* x, float w, float* y, int64_t n, bool first, hipStream_t st);
void sheet_rows(const float* x, int C, int T, float* y, int64_t ldy, hipStream_t st);
}

}
