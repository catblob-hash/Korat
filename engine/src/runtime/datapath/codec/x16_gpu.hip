// x16 GPU decoder (see x16_gpu.h, format in x16.h).
#include "runtime/datapath/codec/x16_gpu.h"
#include <cstdio>
#include <cstdlib>

namespace korat::x16 {
namespace {

// ---------------- x16 decode ----------------
__global__ void __launch_bounds__(128) k_x16_decode(const uint8_t* src, const Blk* blks, const uint32_t* luts, uint16_t* dst) {
  __shared__ uint32_t lut[4096];
  __shared__ uint16_t wds[4][4096];
  const int w = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const Blk b = blks[blockIdx.x * 4 + w];
  const uint32_t* L = luts + (size_t)blks[blockIdx.x * 4].table * 4096;
  for (int i = threadIdx.x; i < 1024; i += 128) ((uint4*)lut)[i] = ((const uint4*)L)[i];
  const uint8_t* blk = src + b.src;
  uint32_t nw = 0, flags = 0;
  if (b.n) {
    nw = *(const uint32_t*)blk;
    flags = *(const uint32_t*)(blk + 4);
  }
  const uint8_t* sm = blk + 136;
  const uint16_t* gw = (const uint16_t*)(sm + b.n);
  if (b.n && !(flags & 1))
    for (uint32_t i = lane; i < nw; i += 32) wds[w][i] = gw[i];
  __syncthreads();
  if (!b.n) return;
  uint16_t* out = dst + b.dst;
  if (flags & 1) {
    const uint8_t* ex = sm + b.n;
    for (uint32_t i = lane; i < b.n; i += 32) {
      const uint32_t smv = sm[i];
      out[i] = (uint16_t)(((smv & 0x80) << 8) | ((uint32_t)ex[i] << 7) | (smv & 0x7f));
    }
    return;
  }
  uint32_t x = *(const uint32_t*)(blk + 8 + 4 * lane);
  uint32_t p = 0;
  const uint32_t below = (1u << lane) - 1;
  const int steps = b.n / 32;
  for (int t = 0; t < steps; t++) {
    const int i = t * 32 + lane;
    const uint32_t smv = sm[i];
    const uint32_t e = lut[x & 4095];
    x = ((e >> 8) & 0xfff) * (x >> 12) + (e >> 20);
    out[i] = (uint16_t)(((smv & 0x80) << 8) | ((e & 0xff) << 7) | (smv & 0x7f));
    const bool need = x < 65536u;
    const uint32_t mask = __builtin_amdgcn_ballot_w32(need);
    if (need) x = (x << 16) | wds[w][p + __builtin_popcount(mask & below)];
    p += __builtin_popcount(mask);
  }
}

}  // namespace

void decode_gpu(const uint8_t* src, const Blk* blks, int nb, const uint32_t* luts, uint16_t* dst, hipStream_t st) {
  if (nb <= 0) return;
  if (nb % 4) { fprintf(stderr, "x16_decode: %d descriptors (need a multiple of 4)\n", nb); abort(); }
  hipLaunchKernelGGL(k_x16_decode, dim3(nb / 4), dim3(128), 0, st, src, blks, luts, dst);
}

}  // namespace korat::x16
