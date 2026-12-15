// Probe gfx12 WMMA variants beyond bf16/iu8: f16, fp8 (OCP e4m3?), iu4 (16x16x16 and 16x16x32),
// and the fp8 conversion builtins.
#include <hip/hip_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cstring>
#include <vector>

typedef _Float16 v8h __attribute__((ext_vector_type(8)));
typedef float v8f __attribute__((ext_vector_type(8)));
typedef int v2i __attribute__((ext_vector_type(2)));
typedef int v8i __attribute__((ext_vector_type(8)));

// e4m3fn encode on the host (exact for the small integers / halves we use)
static uint8_t e4m3(float f) {
  if (f == 0) return 0;
  uint8_t s = f < 0 ? 0x80 : 0;
  f = fabsf(f);
  int e = 0;
  while (f >= 2.f) { f /= 2; e++; }
  while (f < 1.f) { f *= 2; e--; }
  int m = (int)lrintf((f - 1.f) * 8);
  return s | (uint8_t)((e + 7) << 3) | (uint8_t)m;
}

__global__ void k_f16(const float* A, const float* B, float* C) {
  int l = threadIdx.x;
  v8h a, b;
  for (int i = 0; i < 8; i++) {
    int k = (l >> 4) * 8 + i;
    a[i] = (_Float16)A[(l & 15) * 16 + k];
    b[i] = (_Float16)B[k * 16 + (l & 15)];
  }
  v8f c = {};
  c = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a, b, c);
  for (int i = 0; i < 8; i++) C[((l >> 4) * 8 + i) * 16 + (l & 15)] = c[i];
}

__global__ void k_fp8(const uint8_t* A, const uint8_t* B, float* C) {
  int l = threadIdx.x;
  uint8_t a8[8], b8[8];
  for (int i = 0; i < 8; i++) {
    int k = (l >> 4) * 8 + i;
    a8[i] = A[(l & 15) * 16 + k];
    b8[i] = B[k * 16 + (l & 15)];
  }
  v2i a, b;
  memcpy(&a, a8, 8);
  memcpy(&b, b8, 8);
  v8f c = {};
  c = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(a, b, c);
  for (int i = 0; i < 8; i++) C[((l >> 4) * 8 + i) * 16 + (l & 15)] = c[i];
}

// iu4 16x16x32: lane holds 16 nibbles of K; hypothesis k = (l>>4)*16 + i
__global__ void k_iu4_32(const int* A, const int* B, int* C) {
  int l = threadIdx.x;
  uint32_t aw[2] = {0, 0}, bw[2] = {0, 0};
  for (int i = 0; i < 16; i++) {
    int k = (l >> 4) * 16 + i;
    aw[i / 8] |= ((uint32_t)A[(l & 15) * 32 + k] & 0xF) << (4 * (i % 8));
    bw[i / 8] |= ((uint32_t)B[k * 16 + (l & 15)] & 0xF) << (4 * (i % 8));
  }
  v2i a = {(int)aw[0], (int)aw[1]}, b = {(int)bw[0], (int)bw[1]};
  v8i c = {};
  c = __builtin_amdgcn_wmma_i32_16x16x32_iu4_w32_gfx12(true, a, true, b, c, false);
  for (int i = 0; i < 8; i++) C[((l >> 4) * 8 + i) * 16 + (l & 15)] = c[i];
}

__global__ void k_cvt(const uint8_t* in, float* out, int n) {
  int i = threadIdx.x;
  if (i < n) out[i] = __builtin_amdgcn_cvt_f32_fp8((int)in[i], 0);
}
__global__ void k_cvt_back(const float* in, uint8_t* out, int n) {
  int i = threadIdx.x;
  if (i < n) out[i] = (uint8_t)(__builtin_amdgcn_cvt_pk_fp8_f32(in[i], 0.f, 0, false) & 0xff);
}

int main() {
  int n = 0;
  hipGetDeviceCount(&n);
  for (int d = 0; d < n; d++) {
    hipDeviceProp_t p;
    hipGetDeviceProperties(&p, d);
    if (strncmp(p.gcnArchName, "gfx1201", 7) == 0) { hipSetDevice(d); break; }
  }
  srand(3);
  // f16
  {
    std::vector<float> A(256), B(256), C(256), R(256, 0);
    for (auto& x : A) x = (float)(rand() % 9 - 4) * 0.5f;
    for (auto& x : B) x = (float)(rand() % 9 - 4);
    for (int m = 0; m < 16; m++) for (int nn = 0; nn < 16; nn++) for (int k = 0; k < 16; k++) R[m * 16 + nn] += A[m * 16 + k] * B[k * 16 + nn];
    float *dA, *dB, *dC;
    hipMalloc(&dA, 1024); hipMalloc(&dB, 1024); hipMalloc(&dC, 1024);
    hipMemcpy(dA, A.data(), 1024, hipMemcpyHostToDevice); hipMemcpy(dB, B.data(), 1024, hipMemcpyHostToDevice);
    hipLaunchKernelGGL(k_f16, 1, 32, 0, 0, dA, dB, dC);
    hipMemcpy(C.data(), dC, 1024, hipMemcpyDeviceToHost);
    int bad = 0; for (int i = 0; i < 256; i++) bad += C[i] != R[i];
    printf("f16 mismatches: %d\n", bad);
    // fp8
    std::vector<uint8_t> A8(256), B8(256);
    for (int i = 0; i < 256; i++) { A8[i] = e4m3(A[i]); B8[i] = e4m3(B[i]); }
    uint8_t *dA8, *dB8;
    hipMalloc(&dA8, 256); hipMalloc(&dB8, 256);
    hipMemcpy(dA8, A8.data(), 256, hipMemcpyHostToDevice); hipMemcpy(dB8, B8.data(), 256, hipMemcpyHostToDevice);
    hipLaunchKernelGGL(k_fp8, 1, 32, 0, 0, dA8, dB8, dC);
    hipMemcpy(C.data(), dC, 1024, hipMemcpyDeviceToHost);
    bad = 0; for (int i = 0; i < 256; i++) bad += C[i] != R[i];
    printf("fp8 (OCP e4m3fn encoding) mismatches: %d\n", bad);
    // cvt
    std::vector<uint8_t> codes = {0x00, 0x38, 0x40, 0xB8, 0x7E, 0x7F, 0x01, 0x08, 0x46};
    uint8_t* dc; float* df;
    hipMalloc(&dc, 16); hipMalloc(&df, 64);
    hipMemcpy(dc, codes.data(), codes.size(), hipMemcpyHostToDevice);
    hipLaunchKernelGGL(k_cvt, 1, 32, 0, 0, dc, df, (int)codes.size());
    std::vector<float> cf(codes.size());
    hipMemcpy(cf.data(), df, cf.size() * 4, hipMemcpyDeviceToHost);
    printf("cvt_f32_fp8:");
    for (size_t i = 0; i < codes.size(); i++) printf(" %02x->%g", codes[i], cf[i]);
    printf("   (OCP e4m3fn: 38->1 40->2 b8->-1 7e->448 7f->nan 01->0.00195 08->0.015625 46->3.5)\n");
    std::vector<float> back = {1.f, 448.f, 500.f, -3.5f, 0.001f, 0.3f};
    float* db; uint8_t* dbo;
    hipMalloc(&db, 64); hipMalloc(&dbo, 16);
    hipMemcpy(db, back.data(), back.size() * 4, hipMemcpyHostToDevice);
    hipLaunchKernelGGL(k_cvt_back, 1, 32, 0, 0, db, dbo, (int)back.size());
    std::vector<uint8_t> bo(back.size());
    hipMemcpy(bo.data(), dbo, bo.size(), hipMemcpyDeviceToHost);
    printf("cvt_pk_fp8_f32:");
    for (size_t i = 0; i < back.size(); i++) printf(" %g->%02x", back[i], bo[i]);
    printf("\n");
  }
  // iu4 16x16x32
  {
    std::vector<int> A(16 * 32), B(32 * 16), C(256), R(256, 0);
    for (auto& x : A) x = rand() % 15 - 7;
    for (auto& x : B) x = rand() % 15 - 7;
    for (int m = 0; m < 16; m++) for (int nn = 0; nn < 16; nn++) for (int k = 0; k < 32; k++) R[m * 16 + nn] += A[m * 32 + k] * B[k * 16 + nn];
    int *dA, *dB, *dC;
    hipMalloc(&dA, A.size() * 4); hipMalloc(&dB, B.size() * 4); hipMalloc(&dC, 1024);
    hipMemcpy(dA, A.data(), A.size() * 4, hipMemcpyHostToDevice); hipMemcpy(dB, B.data(), B.size() * 4, hipMemcpyHostToDevice);
    hipLaunchKernelGGL(k_iu4_32, 1, 32, 0, 0, dA, dB, dC);
    hipMemcpy(C.data(), dC, 1024, hipMemcpyDeviceToHost);
    int bad = 0; for (int i = 0; i < 256; i++) bad += C[i] != R[i];
    printf("iu4 16x16x32 mismatches: %d\n", bad);
  }
  return 0;
}
