

#pragma once
#include <cstdint>
#include <functional>
#include <vector>
#include "arch/audio1d.h"

namespace kern {

struct Free1dBuild { int var, rt, m, tm, tn, wo, sk, ps, unit, waves; };
const Free1dBuild* free1d_build(int var);
int free1d_builds();

std::vector<uint16_t> free1d_pack(int var, const float* w, int up, int Cout, int taps, int Cin);

std::vector<uint16_t> free1d_lay(int var, int up, int Cout, int taps, int Cin, const std::function<void(int ph, int o, int p, float* row)>& get);
double free1d_point(int rt, int m, int p);
int64_t free1d_bytes(int var, int up, int Cout, int taps, int Cin);

bool free1d_ok(int var, int up, int Cout, int taps, int Cin, int stride);
int free1d_most(int var);
void free1d_step(const Conv1dStep& a, hipStream_t st);
bool free1d_unit_ok(int var, int C, int taps);
void free1d_unit(const ResUnit1d& a, hipStream_t st);

struct FreeAttn1d { const float* qkv = nullptr; float* o = nullptr; int B = 1, H = 0, T = 0, n = 0; float scale = 0.125f; };
void free_attn1d(const FreeAttn1d& a, hipStream_t st);

}
