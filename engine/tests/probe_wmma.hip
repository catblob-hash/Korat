// Probe the gfx12 WMMA register layouts empirically.
// Builds A (16x16) and B (16x16, stored as B[k][n]) with random small integers,
// loads fragments per a hypothesised layout, runs WMMA, scatters C per a
// hypothesised layout, and checks against a CPU reference.
#include <hip/hip_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cstring>
#include <vector>

typedef short v8s __attribute__((ext_vector_type(8)));
typedef float v8f __attribute__((ext_vector_type(8)));
typedef int v2i __attribute__((ext_vector_type(2)));
typedef int v8i __attribute__((ext_vector_type(8)));

__device__ inline short f2bf(float f) {
  uint32_t u = __float_as_uint(f);
  return (short)(u >> 16);  // exact for small ints
}

// Hypothesis H1 (gfx12): A lane l -> row l&15, k = (l>>4)*8 + i.
//                        B lane l -> col l&15, k = (l>>4)*8 + i.
//                        C lane l -> col l&15, row = (l>>4)*8 + i.
__global__ void k_bf16(const float* A, const float* B, float* C) {
  int l = threadIdx.x;
  v8s a, b;
  for (int i = 0; i < 8; i++) {
    int k = (l >> 4) * 8 + i;
    a[i] = f2bf(A[(l & 15) * 16 + k]);
    b[i] = f2bf(B[k * 16 + (l & 15)]);
  }
  v8f c = {};
  c = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a, b, c);
  for (int i = 0; i < 8; i++) C[((l >> 4) * 8 + i) * 16 + (l & 15)] = c[i];
}

// int8: mode selects the K mapping for the 8 bytes in a lane.
//  mode 0: k = (l>>4)*8 + i
//  mode 1: k = (i>>2)*8 + (l>>4)*4 + (i&3)
__global__ void k_iu8(const int* A, const int* B, int* C, int mode) {
  int l = threadIdx.x;
  int8_t a8[8], b8[8];
  for (int i = 0; i < 8; i++) {
    int k = mode == 0 ? (l >> 4) * 8 + i : (i >> 2) * 8 + (l >> 4) * 4 + (i & 3);
    a8[i] = (int8_t)A[(l & 15) * 16 + k];
    b8[i] = (int8_t)B[k * 16 + (l & 15)];
  }
  v2i a, b;
  a[0] = (int)((uint8_t)a8[0] | ((uint8_t)a8[1] << 8) | ((uint8_t)a8[2] << 16) | ((uint32_t)(uint8_t)a8[3] << 24));
  a[1] = (int)((uint8_t)a8[4] | ((uint8_t)a8[5] << 8) | ((uint8_t)a8[6] << 16) | ((uint32_t)(uint8_t)a8[7] << 24));
  b[0] = (int)((uint8_t)b8[0] | ((uint8_t)b8[1] << 8) | ((uint8_t)b8[2] << 16) | ((uint32_t)(uint8_t)b8[3] << 24));
  b[1] = (int)((uint8_t)b8[4] | ((uint8_t)b8[5] << 8) | ((uint8_t)b8[6] << 16) | ((uint32_t)(uint8_t)b8[7] << 24));
  v8i c = {};
  c = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, a, true, b, c, false);
  for (int i = 0; i < 8; i++) C[((l >> 4) * 8 + i) * 16 + (l & 15)] = c[i];
}

int main() {
  int ndev = 0;
  hipGetDeviceCount(&ndev);
  int dev = -1;
  for (int d = 0; d < ndev; d++) {
    hipDeviceProp_t p;
    hipGetDeviceProperties(&p, d);
    printf("device %d: %s %s CUs=%d LDS/block=%zu\n", d, p.name, p.gcnArchName, p.multiProcessorCount, p.sharedMemPerBlock);
    if (dev < 0 && strncmp(p.gcnArchName, "gfx1201", 7) == 0) dev = d;
  }
  if (dev < 0) { printf("no gfx1201\n"); return 1; }
  hipSetDevice(dev);
  srand(1);
  std::vector<float> A(256), B(256), C(256), R(256);
  for (auto& x : A) x = (float)(rand() % 9 - 4);
  for (auto& x : B) x = (float)(rand() % 9 - 4);
  for (int m = 0; m < 16; m++)
    for (int n = 0; n < 16; n++) {
      float s = 0;
      for (int k = 0; k < 16; k++) s += A[m * 16 + k] * B[k * 16 + n];
      R[m * 16 + n] = s;
    }
  float *dA, *dB, *dC;
  hipMalloc(&dA, 1024); hipMalloc(&dB, 1024); hipMalloc(&dC, 1024);
  hipMemcpy(dA, A.data(), 1024, hipMemcpyHostToDevice);
  hipMemcpy(dB, B.data(), 1024, hipMemcpyHostToDevice);
  hipLaunchKernelGGL(k_bf16, 1, 32, 0, 0, dA, dB, dC);
  hipMemcpy(C.data(), dC, 1024, hipMemcpyDeviceToHost);
  int bad = 0;
  for (int i = 0; i < 256; i++) bad += C[i] != R[i];
  printf("bf16 H1 mismatches: %d\n", bad);

  std::vector<int> Ai(256), Bi(256), Ci(256);
  for (int i = 0; i < 256; i++) { Ai[i] = (rand() % 255) - 127; Bi[i] = (rand() % 255) - 127; }
  std::vector<int> Ri(256);
  for (int m = 0; m < 16; m++)
    for (int n = 0; n < 16; n++) {
      int s = 0;
      for (int k = 0; k < 16; k++) s += Ai[m * 16 + k] * Bi[k * 16 + n];
      Ri[m * 16 + n] = s;
    }
  int *iA, *iB, *iC;
  hipMalloc(&iA, 1024); hipMalloc(&iB, 1024); hipMalloc(&iC, 1024);
  hipMemcpy(iA, Ai.data(), 1024, hipMemcpyHostToDevice);
  hipMemcpy(iB, Bi.data(), 1024, hipMemcpyHostToDevice);
  for (int mode = 0; mode < 2; mode++) {
    hipLaunchKernelGGL(k_iu8, 1, 32, 0, 0, iA, iB, iC, mode);
    hipMemcpy(Ci.data(), iC, 1024, hipMemcpyDeviceToHost);
    bad = 0;
    for (int i = 0; i < 256; i++) bad += Ci[i] != Ri[i];
    printf("iu8 mode %d mismatches: %d\n", mode, bad);
  }
  return 0;
}
