// mx4v2_gpu: engine API of the mx4v2 GPU decoder (DeepSeek-V4.1-Flash MXFP4 routed experts, gfx12 / RDNA4).
// Self-contained: HIP + mx4v2.h (the decoder kernel is mx4v2_dec.inc; mx4v2_gpu.hip instantiates RAW / BF16,
// ../../../arch/mx4v2_gemv.hip the fused GEMV). Compile mx4v2_gpu.hip with `hipcc -x hip --offload-arch=gfx1201 -O3` (no fast-math
// needed or assumed; results are IEEE fp32 either way).
//
// Expert shape (fixed): w1, w3 [2304][5120], w2 [5120][2304], MXFP4 = E2M1 codes (2 per byte, low nibble = even
// column) + one E8M0 scale per 32 columns.
//
// Usage:
//   1. Read the file head (FileHdr | ModelV2[] | ExpertDir[]) with mx4v2_read_head() (or parse it yourself).
//   2. mx4v2_models_add(models, head) once per .mx4v2 file (one file = one or more layers). Builds the device tables.
//   3. Read expert blobs (ExpertDir.off / .bytes, 4 KiB aligned, O_DIRECT friendly) into device buffers that are
//      followed by >= MX4V2_BLOB_SLACK readable bytes (the decoder reads ahead past the end of a chunk).
//   4. Put job arrays in DEVICE memory and call mx4v2_decode_raw() / mx4v2_gemv() on a stream.
// Launches on one Mx4v2Models may run on any number of streams concurrently (each launch takes its own scheduling
// counter from a pool of 1024 that reset themselves at kernel end). mx4v2_models_add() must not run concurrently
// with launches that use the same Mx4v2Models.
#pragma once
#include <hip/hip_runtime.h>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>
#include "mx4v2.h"

// ---- fixed shapes
constexpr int MX4V2_R13 = 2304, MX4V2_C13 = 5120;  // w1, w3: [R13][C13]
constexpr int MX4V2_R2 = 5120, MX4V2_C2 = 2304;    // w2: [R2][C2]

// ---- engine output slot layout of mx4v2_decode_raw (bytes)
//   [0, 11796480)            w1 codes [2304][2560] then w3 codes [2304][2560]   (= one [4608][5120] FP4 matrix)
//   [11796480, +5898240)     w2 codes [5120][1152]
//   [17694720, +737280)      w1 scales [2304][160] then w3 scales [2304][160]    (= [4608][160] E8M0)
//   [18432000, +368640)      w2 scales [5120][72]
constexpr size_t MX4V2_SLOT_W13 = 0;
constexpr size_t MX4V2_SLOT_W2 = 11796480;
constexpr size_t MX4V2_SLOT_S13 = 17694720;
constexpr size_t MX4V2_SLOT_S2 = 18432000;
constexpr size_t MX4V2_SLOT_BYTES = 18800640;
// ---- bf16 slot of mx4v2_decode_bf16 (test / debug): w1 [2304][5120], w3 [2304][5120], w2 [5120][2304] bf16
constexpr size_t MX4V2_BF16_SLOT_W2 = (size_t)2 * 2 * MX4V2_R13 * MX4V2_C13;
constexpr size_t MX4V2_BF16_SLOT_BYTES = MX4V2_BF16_SLOT_W2 + (size_t)2 * MX4V2_R2 * MX4V2_C2;
// readable bytes required after every device blob buffer
constexpr size_t MX4V2_BLOB_SLACK = 4096;
constexpr int MX4V2_MAX_LAYERS = 256;  // layer ids 0..255

// one expert -> one output slot (decode_raw: MX4V2_SLOT_BYTES, decode_bf16: MX4V2_BF16_SLOT_BYTES)
struct Mx4v2Job {
  const void* blob;  // device pointer to the expert blob exactly as stored in the file (16-byte aligned at least)
  void* slot;        // device pointer to the output slot (16-byte aligned)
};

// fused decode + GEMV job (one expert):  y[r][n] = sum_k W[n][k] * x[r][k]   for r < rows
//   part MX4V2_W13: K = 5120, N = 4608 (n < 2304 from w1, n >= 2304 from w3)
//   part MX4V2_W2 : K = 2304, N = 5120
// Per output: fp32 accumulation of e2m1 * x over each 32-element block (fmaf, column order), then
// y = fmaf(block_sum, 2^(scale - 127), y) over the blocks in order; the result is rounded to bf16 (round to nearest
// even) or stored as fp32 (MX4V2_OUT_F32). The expert is never written out.
struct Mx4v2GemvJob {
  const void* blob;   // device expert blob
  const uint16_t* x;  // bf16 activations [rows][K], row stride ldx elements; 16-byte aligned, ldx % 8 == 0
  void* y;            // output [rows][N], row stride ldy elements (bf16, or fp32 with MX4V2_OUT_F32)
  uint32_t rows;      // 1 .. M of the launch
  uint32_t ldx, ldy;
  uint32_t pad;
};
enum { MX4V2_W13 = 0, MX4V2_W2 = 1 };
enum { MX4V2_OUT_F32 = 1 };

struct Mx4v2Head {  // parsed file head
  mx4v2::FileHdr fh;
  std::vector<mx4v2::ModelV2> models;
  std::vector<mx4v2::ExpertDir> dir;
};

struct Mx4v2Models {
  // host side
  int nslots = 0;                          // layers loaded
  int32_t slot_of_layer[MX4V2_MAX_LAYERS]; // -1 = not loaded
  std::vector<mx4v2::ModelV2> host;        // [nslots * 3], index slot * 3 + kind (0 = w1, 1 = w2, 2 = w3)
  int grid_wgp = 0;                        // workgroup processors of the device
  int lds_per_wgp = 131072;                // LDS bytes per WGP (RDNA4); sizes the workgroups per WGP
  // device side
  uint8_t* d_img[3] = {nullptr, nullptr, nullptr};  // per mode (raw, bf16, gemv): [nslots][3 kinds] images
  int32_t* d_slot_of_layer = nullptr;      // [MX4V2_MAX_LAYERS]
  uint32_t* d_ctl = nullptr;               // scheduling counters [1024][2] + error word
  mutable std::atomic<uint32_t> launches{0};
  Mx4v2Models();
  ~Mx4v2Models();
  Mx4v2Models(const Mx4v2Models&) = delete;
  Mx4v2Models& operator=(const Mx4v2Models&) = delete;
};

// ---- host helpers
// Parse the file head from memory (buf holds at least the first `len` bytes of the file; the head ends at
// fh.blobs_off <= a few hundred KiB). Returns false and sets *err on a malformed head.
bool mx4v2_parse_head(const void* buf, size_t len, Mx4v2Head* out, std::string* err);
// Read + parse the head of a file (pread into aligned buffers, so the fd may be O_DIRECT).
#ifndef _WIN32
bool mx4v2_read_head(int fd, Mx4v2Head* out, std::string* err);
#endif
// Check a host copy of one expert blob (magic, shapes, chunk table). Optional.
bool mx4v2_check_blob(const void* blob, size_t bytes, std::string* err);
// Add the layers of one file. Requires fh.pb == 8. Re-adding a loaded layer replaces its tables.
hipError_t mx4v2_models_add(Mx4v2Models& m, const Mx4v2Head& head);
// Device error word: bit 0 bad blob magic, bit 1 unexpected matrix shape, bit 2 layer not loaded. Reading
// synchronises the device; mx4v2_clear_error() resets it.
uint32_t mx4v2_get_error(const Mx4v2Models& m);
void mx4v2_clear_error(const Mx4v2Models& m);

// ---- decoding (jobs in device memory, n jobs; nothing is launched for n == 0)
// RAW: exact MXFP4 codes + E8M0 scales into the engine slot layout (-0 comes back as +0)
hipError_t mx4v2_decode_raw(const Mx4v2Job* jobs, int n, const Mx4v2Models& m, hipStream_t stream);
// RAW for one part of the experts only (MX4V2_W13: the w1 + w3 chunks, MX4V2_W2: the w2 chunks), e.g. the w1 + w3
// chunks while the rest of the blob is still arriving (korat-ds4 engine addition)
hipError_t mx4v2_decode_raw_part(const Mx4v2Job* jobs, int n, int part, const Mx4v2Models& m, hipStream_t stream);
// BF16 (test / debug): exact dequantised weights e2m1 * 2^(s - 127) as bf16 into a MX4V2_BF16_SLOT_BYTES slot
hipError_t mx4v2_decode_bf16(const Mx4v2Job* jobs, int n, const Mx4v2Models& m, hipStream_t stream);
// fused decode + GEMV for M <= 8 activation rows (M = max rows over the jobs; templates for 1, 2, 4, 8); in the engine
// tree this is arch/mx4v2_gemv.hip (operator fusion: arch layer)
hipError_t mx4v2_gemv(const Mx4v2GemvJob* jobs, int n, int part, int M, const Mx4v2Models& m, hipStream_t stream,
                      uint32_t flags = 0);
