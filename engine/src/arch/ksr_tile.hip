// Kandinsky ImageSR tile pipeline (formerly host loops in engine_ksr.cpp). This file is compiled WITHOUT -ffast-math
// and with -ffp-contract=off (see CMakeLists.txt): every operation is IEEE-rounded in the host code's order, so the
// results equal the host loops bit for bit (test_kernels ksrx). Under -ffast-math neither HIP's __fmul_rn / __fdiv_rn
// (plain operators unless OCML_BASIC_ROUNDED_OPERATIONS is set) nor float_control pragmas kept divisions and FMA
// formation exact (function-level fast-math attributes).
#include "kcommon.h"
#include "kernels.h"

namespace kern {
namespace {

// tile of the padded input image src [.][Wp][3] at (top, left): bicubic-upsampled lq -> tile with the separable
// tables (yi, yw / xi, xw: 4 taps per output row / column, indices inside the tile), or copied (xi == null,
// lq == tile); clamped to [0, 1], mapped to [-1, 1], bf16 NHWC with 32 channels (3 used)
__global__ void k_ksr_prep(const float* __restrict__ src, int Wp, int top, int left, int tile, const int* __restrict__ yi,
                           const float* __restrict__ yw, const int* __restrict__ xi, const float* __restrict__ xw,
                           bf16_t* __restrict__ out) {
  const int x = blockIdx.x * blockDim.x + threadIdx.x, y = blockIdx.y;
  if (x >= tile) return;
  float v[3];
  if (!xi) {
    const float* s = src + ((size_t)(top + y) * Wp + left + x) * 3;
    v[0] = s[0]; v[1] = s[1]; v[2] = s[2];
  } else {
    const int* xs = xi + x * 4;
    const float* wx = xw + x * 4;
    const float* wy = yw + y * 4;
#pragma unroll
    for (int c = 0; c < 3; c++) {
      float r[4];
#pragma unroll
      for (int i = 0; i < 4; i++) {
        const float* row = src + ((size_t)(top + yi[y * 4 + i]) * Wp + left) * 3;
        r[i] = row[xs[0] * 3 + c] * wx[0] + row[xs[1] * 3 + c] * wx[1] + row[xs[2] * 3 + c] * wx[2] + row[xs[3] * 3 + c] * wx[3];
      }
      v[c] = r[0] * wy[0] + r[1] * wy[1] + r[2] * wy[2] + r[3] * wy[3];
    }
  }
  uint32_t w[16] = {};
#pragma unroll
  for (int c = 0; c < 3; c++) {
    const float u = fminf(1.f, fmaxf(0.f, v[c])) * 2.f - 1.f;
    w[c >> 1] |= (uint32_t)f2bf(u) << (16 * (c & 1));
  }
  uint4* o = (uint4*)(out + ((size_t)y * tile + x) * 32);
  o[0] = uint4{w[0], w[1], 0, 0};
  o[1] = o[2] = o[3] = uint4{0, 0, 0, 0};
}

// encoder moments (bf16, Cp channels per pixel) -> latent [px][zc] fp32 times sf
__global__ void k_ksr_lat(const bf16_t* __restrict__ m, int Cp, int64_t px, int zc, float sf, float* __restrict__ z) {
  const int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= px * zc) return;
  z[i] = bf2f(m[(i / zc) * Cp + i % zc]) * sf;
}

// one-step update x0 = (z - t v) / sf -> bf16 decoder input [px][Cp] (channels past zc zero)
__global__ void k_ksr_x0(const float* __restrict__ z, const float* __restrict__ v, int64_t px, int zc, float t, float sf,
                         int Cp, bf16_t* __restrict__ out) {
  const int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= px * Cp) return;
  const int64_t p = i / Cp;
  const int c = (int)(i % Cp);
  float r = 0.f;
  if (c < zc) r = (z[p * zc + c] - t * v[p * zc + c]) / sf;
  out[i] = c < zc ? f2bf(r) : (bf16_t)0;
}

// decoded tile (bf16 [tile][tile][Cp], first 3 channels) clamped to [-1, 1] -> Hann-weighted accumulation at (oy, ox)
__global__ void k_ksr_blend(const bf16_t* __restrict__ o, int Cp, int tile, const float* __restrict__ wy,
                            const float* __restrict__ wx, int oy, int ox, int OW, float* __restrict__ acc,
                            float* __restrict__ wsum) {
  const int x = blockIdx.x * blockDim.x + threadIdx.x, y = blockIdx.y;
  if (x >= tile) return;
  const float w = wy[y] * wx[x];
  const size_t d = (size_t)(oy + y) * OW + ox + x;
  const bf16_t* s = o + ((size_t)y * tile + x) * Cp;
#pragma unroll
  for (int k = 0; k < 3; k++) {
    const float sv = fminf(1.f, fmaxf(-1.f, bf2f(s[k])));
    acc[d * 3 + k] += (sv + 1.f) * 0.5f * w;
  }
  wsum[d] += w;
}

// normalise, crop to FW x FH, 8 bits by truncation (as the official tensor_to_pil), opaque RGBA
__global__ void k_ksr_final(const float* __restrict__ acc, const float* __restrict__ wsum, int OW, int FW, int FH,
                            uint8_t* __restrict__ out) {
  const int x = blockIdx.x * blockDim.x + threadIdx.x, y = blockIdx.y;
  if (x >= FW) return;
  const size_t s = (size_t)y * OW + x;
  const float w = fmaxf(wsum[s], 1e-6f);
  uint32_t px = 0xff000000u;
#pragma unroll
  for (int k = 0; k < 3; k++)
    px |= (uint32_t)(uint8_t)fminf(255.f, fmaxf(0.f, acc[s * 3 + k] / w * 255.f)) << (8 * k);
  *(uint32_t*)(out + ((size_t)y * FW + x) * 4) = px;
}

// ImageSR DiT 2x2 patchify of a latent [h][w][16] fp32 -> bf16 tokens [(h/2)(w/2)][64] with features (dy, dx, c)
__global__ void k_ksr_patchify(const float* __restrict__ l, int h, int w, bf16_t* __restrict__ tb) {
  const int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x, gw = w / 2;
  if (i >= (int64_t)h * w * 16) return;
  const int f = (int)(i % 64);
  const int64_t t = i / 64;
  const int y = (int)(t / gw), xx = (int)(t % gw), dy = f / 32, dx = (f / 16) & 1, c = f & 15;
  tb[i] = f2bf(l[((size_t)(2 * y + dy) * w + 2 * xx + dx) * 16 + c]);
}
// output tokens [(h/2)(w/2)][64] (features (c, dy, dx)) -> velocity [h][w][16]
__global__ void k_ksr_unpatchify(const float* __restrict__ hv, int h, int w, float* __restrict__ v) {
  const int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x, gw = w / 2;
  if (i >= (int64_t)h * w * 16) return;
  const int c = (int)(i % 16);
  const int64_t p = i / 16;
  const int yy = (int)(p / w), xx = (int)(p % w);
  v[i] = hv[((size_t)(yy / 2) * gw + xx / 2) * 64 + c * 4 + (yy & 1) * 2 + (xx & 1)];
}

}  // namespace

void ksr_prep(const float* src, int Wp, int top, int left, int tile, const int* yi, const float* yw, const int* xi,
              const float* xw, bf16_t* out, hipStream_t st) {
  hipLaunchKernelGGL(k_ksr_prep, dim3((tile + 255) / 256, tile), dim3(256), 0, st, src, Wp, top, left, tile, yi, yw, xi,
                     xw, out);
}
void ksr_lat(const bf16_t* m, int Cp, int64_t px, int zc, float sf, float* z, hipStream_t st) {
  const int64_t n = px * zc;
  hipLaunchKernelGGL(k_ksr_lat, dim3((unsigned)((n + 255) / 256)), dim3(256), 0, st, m, Cp, px, zc, sf, z);
}
void ksr_x0(const float* z, const float* v, int64_t px, int zc, float t, float sf, int Cp, bf16_t* out, hipStream_t st) {
  const int64_t n = px * Cp;
  hipLaunchKernelGGL(k_ksr_x0, dim3((unsigned)((n + 255) / 256)), dim3(256), 0, st, z, v, px, zc, t, sf, Cp, out);
}
void ksr_blend(const bf16_t* o, int Cp, int tile, const float* wy, const float* wx, int oy, int ox, int OW, float* acc,
               float* wsum, hipStream_t st) {
  hipLaunchKernelGGL(k_ksr_blend, dim3((tile + 255) / 256, tile), dim3(256), 0, st, o, Cp, tile, wy, wx, oy, ox, OW, acc,
                     wsum);
}
void ksr_final(const float* acc, const float* wsum, int OW, int FW, int FH, uint8_t* out, hipStream_t st) {
  hipLaunchKernelGGL(k_ksr_final, dim3((FW + 255) / 256, FH), dim3(256), 0, st, acc, wsum, OW, FW, FH, out);
}
void ksr_patchify(const float* l, int h, int w, bf16_t* tb, hipStream_t st) {
  const int64_t n = (int64_t)h * w * 16;
  hipLaunchKernelGGL(k_ksr_patchify, dim3((unsigned)((n + 255) / 256)), dim3(256), 0, st, l, h, w, tb);
}
void ksr_unpatchify(const float* hv, int h, int w, float* v, hipStream_t st) {
  const int64_t n = (int64_t)h * w * 16;
  hipLaunchKernelGGL(k_ksr_unpatchify, dim3((unsigned)((n + 255) / 256)), dim3(256), 0, st, hv, h, w, v);
}

}  // namespace kern
