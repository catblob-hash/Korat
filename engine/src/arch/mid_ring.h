

#pragma once
#include "arch/kernels.h"

namespace kern {
bool mid_ring_ok(int D);
size_t mid_ring_bytes(int n, int D);

void mid_ring_tile(const bf16_t* k, const bf16_t* v, int64_t ld, int n, int D, void* tiles, hipStream_t st);

void mid_ring(const bf16_t* q, int64_t ldq, int nq, const void* tiles, int n, int D, float scale, bf16_t* o, int64_t ldo, hipStream_t st, int pairs = 0, int wgps = 0);
}
