// Wan2.2 video VAE helpers (models/wan_video_vae): frames are NHWC bf16 with channels padded to Cp.
#include <hip/hip_runtime.h>
#include "kcommon.h"
#include "kernels.h"

namespace kern {
namespace {

// out[t][p][dt * Cp + c] = src[t * stride + dt][p][c]: the frames a causal temporal kernel meets, side by side
__global__ void k_vae_stack(VaeStack a) {
  const int t = blockIdx.y;
  const int64_t n8 = a.P * a.Cp / 8;  // 8-element vectors per frame
  const int64_t i = (int64_t)blockIdx.x * 256 + threadIdx.x;
  if (i >= n8 * a.taps) return;
  const int dt = (int)(i / n8);
  const int64_t j = i % n8, p = j / (a.Cp / 8), c = (j % (a.Cp / 8)) * 8;
  const uint4 v = *(const uint4*)(a.src[t * a.stride + dt] + p * a.Cp + c);
  *(uint4*)(a.out + ((int64_t)t * a.P + p) * ((int64_t)a.taps * a.Cp) + (int64_t)dt * a.Cp + c) = v;
}

// AvgDown3D over T frames (zero frames in front up to a multiple of ft). Channel layout after the official view /
// permute: c' = c * F + (it * fs * fs + iy * fs + ix), F = ft * fs * fs; out[o] = mean_{g < G} c'[o * G + g],
// G = Cin * F / Cout
__global__ void k_vae_avgdown_t(const bf16_t* x, int T, int H, int W, int Cin, int Cinp, int Cout, int Coutp, int ft,
                                int fs, bf16_t* y) {
  const int Ho = H / fs, Wo = W / fs, pad = (ft - T % ft) % ft, To = (T + pad) / ft;
  const int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= (int64_t)To * Ho * Wo * Coutp) return;
  const int o = idx % Coutp;
  const int64_t pix = idx / Coutp;
  const int ot = (int)(pix / ((int64_t)Ho * Wo)), rem = (int)(pix % ((int64_t)Ho * Wo));
  const int oy = rem / Wo, ox = rem % Wo;
  if (o >= Cout) { y[idx] = 0; return; }
  const int F = ft * fs * fs, G = Cin * F / Cout;
  float s = 0.f;
  for (int g = 0; g < G; g++) {
    const int cp = o * G + g;
    const int c = cp / F, r = cp % F;
    const int it = r / (fs * fs), iy = (r / fs) % fs, ix = r % fs;
    const int t = ot * ft + it - pad;
    if (t < 0) continue;  // zero frame
    s += bf2f(x[(((int64_t)t * H + oy * fs + iy) * W + (ox * fs + ix)) * Cinp + c]);
  }
  y[idx] = f2bf(s / G);
}

// DupUp3D over T frames: out frame t * ft + it - drop, pixel (y * fs + iy, x * fs + ix), channel o = in channel
// (o * F + it * fs * fs + iy * fs + ix) / R, R = Cout * F / Cin
__global__ void k_vae_dupup_t(const bf16_t* x, int T, int H, int W, int Cin, int Cinp, int Cout, int Coutp, int ft,
                              int fs, int drop, bf16_t* y) {
  const int Ho = H * fs, Wo = W * fs, To = T * ft - drop;
  const int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= (int64_t)To * Ho * Wo * Coutp) return;
  const int o = idx % Coutp;
  const int64_t pix = idx / Coutp;
  const int ot = (int)(pix / ((int64_t)Ho * Wo)) + drop, rem = (int)(pix % ((int64_t)Ho * Wo));
  const int oy = rem / Wo, ox = rem % Wo;
  if (o >= Cout) { y[idx] = 0; return; }
  const int F = ft * fs * fs, R = Cout * F / Cin;
  const int t = ot / ft, it = ot % ft, iy = oy % fs, ix = ox % fs;
  const int c = (o * F + it * fs * fs + iy * fs + ix) / R;
  y[idx] = x[(((int64_t)t * H + oy / fs) * W + (ox / fs)) * Cinp + c];
}

}  // namespace

void vae_stack(const VaeStack& a, hipStream_t st) {
  if (a.Cp % 8) throw std::runtime_error("vae_stack: Cp not a multiple of 8");
  const int64_t n = a.P * a.Cp / 8 * a.taps;
  hipLaunchKernelGGL(k_vae_stack, dim3((unsigned)((n + 255) / 256), a.T), dim3(256), 0, st, a);
}

void vae_avgdown_t(const bf16_t* x, int T, int H, int W, int Cin, int Cinp, int Cout, int Coutp, int ft, int fs, bf16_t* y,
                   hipStream_t st) {
  const int pad = (ft - T % ft) % ft, To = (T + pad) / ft;
  const int64_t n = (int64_t)To * (H / fs) * (W / fs) * Coutp;
  hipLaunchKernelGGL(k_vae_avgdown_t, dim3((unsigned)((n + 255) / 256)), dim3(256), 0, st, x, T, H, W, Cin, Cinp, Cout,
                     Coutp, ft, fs, y);
}

void vae_dupup_t(const bf16_t* x, int T, int H, int W, int Cin, int Cinp, int Cout, int Coutp, int ft, int fs, int drop,
                 bf16_t* y, hipStream_t st) {
  const int64_t n = (int64_t)(T * ft - drop) * (H * fs) * (W * fs) * Coutp;
  hipLaunchKernelGGL(k_vae_dupup_t, dim3((unsigned)((n + 255) / 256)), dim3(256), 0, st, x, T, H, W, Cin, Cinp, Cout,
                     Coutp, ft, fs, drop, y);
}

}  // namespace kern
