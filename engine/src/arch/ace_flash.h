

#pragma once
#include "arch/kernels.h"

namespace kern {

struct LoopEnter {
  float* x = nullptr;
  const float* p = nullptr;
  float* w = nullptr;
  const float* scale = nullptr; const float* decay = nullptr;
  const bf16_t* table = nullptr; const int* pos = nullptr;
  int M = 0, H = 0;
  float eps = 0.f;
};
void loop_enter(const LoopEnter& a, hipStream_t st);

constexpr int kRefineKeys = 16;
struct RefinerRead {
  float* x = nullptr; int64_t ldx = 0;
  const bf16_t* q = nullptr; int64_t ldq = 0;
  const float* conv = nullptr;
  const float* key = nullptr; const float* value = nullptr;
  float scale = 0.f, ss = 0.f;
  int n = 0, H = 0, D = 0, before = 0;
};
void refiner_read(const RefinerRead& a, hipStream_t st);

constexpr int kMixMost = 4;
struct MixValues { const float* x[kMixMost] = {}; float c[kMixMost] = {}; int terms = 0; float* y = nullptr; int64_t n = 0; };

struct KneeSound { const float* x = nullptr; const float* h = nullptr; float* up = nullptr; float* y = nullptr; int64_t n = 0, from = 0; int count = 0, half = 0; float gain = 1.f; };
constexpr int64_t knee_room(int count, int half) { return ((int64_t)count * 4 + 2 * half + 4) * 2; }

namespace hip {
void loop_enter(const LoopEnter& a, hipStream_t st);
void refiner_read(const RefinerRead& a, hipStream_t st);
void mix_values(const MixValues& a, hipStream_t st);
void knee_sound(const KneeSound& a, hipStream_t st);
}
inline void mix_values(const MixValues& a, hipStream_t st) { hip::mix_values(a, st); }
inline void knee_sound(const KneeSound& a, hipStream_t st) { hip::knee_sound(a, st); }

}
