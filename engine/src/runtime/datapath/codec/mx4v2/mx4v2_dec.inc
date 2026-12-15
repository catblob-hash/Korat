// mx4v2 GPU decoder kernel (internal; included by mx4v2_gpu.hip and by arch/mx4v2_gemv.hip, which instantiates the
// fused decode + GEMV mode: operator fusion belongs to the arch layer, the decoder itself to the data path).
// Every mode is one instantiation of the same kernel template, so both files compile identical kernels.
#pragma once
#include "mx4v2_gpu.h"
#ifndef _WIN32
#include <unistd.h>
#endif
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>

using namespace mx4v2;

namespace {

#define GLOB __attribute__((address_space(1)))
typedef uint32_t u32x4 __attribute__((ext_vector_type(4)));
typedef uint32_t u32x2 __attribute__((ext_vector_type(2)));
typedef uint32_t u32x32 __attribute__((ext_vector_type(32)));
typedef float f32x4 __attribute__((ext_vector_type(4)));
// LDS views of the same bytes through different types: may_alias keeps the compiler from reordering them
typedef uint16_t __attribute__((may_alias)) u16a;
typedef u32x2 __attribute__((may_alias)) u32x2a;
typedef f32x4 __attribute__((may_alias)) f32x4a;
typedef float __attribute__((may_alias)) f32a;
template <class T> __device__ __forceinline__ const GLOB T* gc(const T* p) { return (const GLOB T*)p; }
template <class T> __device__ __forceinline__ GLOB T* gw(T* p) { return (GLOB T*)p; }
__device__ __forceinline__ float e2m1v(uint32_t m) {  // e2m1 magnitude 0..7 -> 0, .5, 1, 1.5, 2, 3, 4, 6
  return m == 0 ? 0.f : __uint_as_float(0x3F000000u + ((m < 2 ? 0u : m) << 22));
}

constexpr int kW = 16;                     // waves per workgroup
constexpr int kRingU32 = 256 + 16;         // 512 u16 words + 32 mirrored
constexpr int kTabU32 = 8 * 256;           // magnitude entries per model (8 contexts x 256 slots)
constexpr int kSideU16 = 160;              // u16 side_cum[9][17] (153) padded to 320 B in the device image
constexpr int kSideLdsU32 = 77;            // ... and to 308 B in LDS (keeps 3 workgroups of 16 waves <= 42 KiB each)
constexpr size_t kImgBytes = 4 * kTabU32 + 2 * kSideU16;  // 8512 B per (layer, kind) and mode
constexpr int kPool = 1024;                // scheduling counter pairs
constexpr int kSeg13 = seg_count(MX4V2_C13), kSeg2 = seg_count(MX4V2_C2);  // 5, 3 column segments per row
static_assert(MX4V2_C13 / kSeg13 % 256 == 0 && MX4V2_C2 / kSeg2 % 256 == 0, "segments");
// tasks per expert: chunks (RAW / BF16) or row groups (GEMV)
template <int MODE> constexpr int tasks13() { return 2 * (MX4V2_R13 / 32) * (MODE == MODE_GEMV ? 1 : kSeg13); }
template <int MODE> constexpr int tasks2() { return MX4V2_R2 / 32 * (MODE == MODE_GEMV ? 1 : kSeg2); }
constexpr uint32_t kMagic = 0x4534584Du;        // "MX4E"
enum Part { P_ALL = 0, P_W13 = 1, P_W2 = 2 };
enum { ERR_MAGIC = 1, ERR_SHAPE = 2, ERR_LAYER = 4 };

// Magnitude table entry (u32), all modes: [0] nz = sym != 0, [1, 5) zero (so a shift by e shifts by nz),
// [5, 13) off = slot - cum[sym], [13, 21) freq (< 256); x' = freq * (x >> 8) + off.
//   RAW  [28, 31) sym, [31] nz                     (e >> 28 = the code nibble without its sign)
//   BF16 [21, 31) hi = sym ? (sym < 2 ? 0 : sym << 6) + 128 : 0     bf16 bits = nz ? ((s - 2) << 7) + hi : 0
//   GEMV [22, 32) bits 22..31 of the fp32 value e2m1(sym) (bits 0..21 of e2m1 values are zero)
[[maybe_unused]] static void build_img(const ModelV2& m, int mode, uint8_t* out) {
  memset(out, 0, kImgBytes);
  uint32_t* tab = (uint32_t*)out;
  for (int c = 0; c < kNMagCtx; c++) {
    uint32_t cum = 0;
    for (int s = 0; s < 8; s++) {
      const uint32_t f = m.mag_freq[c][s], nz = s != 0;
      uint32_t pay;
      if (mode == MODE_RAW) pay = (uint32_t)s << 28 | nz << 31;
      else if (mode == MODE_BF16) pay = (s ? (s < 2 ? 0u : (uint32_t)s << 6) + 128u : 0u) << 21;
      else {
        const float v = e2m1(s);
        uint32_t b;
        memcpy(&b, &v, 4);
        pay = b & 0xFFC00000u;
      }
      for (uint32_t k = 0; k < f && cum + k < 256; k++) tab[c * 256 + cum + k] = nz | k << 5 | f << 13 | pay;
      cum += f;
    }
  }
  uint16_t* sc = (uint16_t*)(tab + kTabU32);
  for (int c = 0; c < kNSideCtx; c++) {
    uint32_t cum = 0;
    for (int s = 0; s < kNSide; s++) { sc[c * 17 + s] = (uint16_t)cum; cum += m.side_freq[c][s]; }
    sc[c * 17 + 16] = (uint16_t)cum;
  }
}

struct KArgs {
  const void* jobs;
  uint32_t njobs, ngroups, ntasks, flags;
  const uint8_t* img;            // images of this mode, [slot][kind]
  const int32_t* slot_of_layer;  // [MX4V2_MAX_LAYERS]
  uint32_t* ctl;                 // {next group, finished workgroups} of this launch
  uint32_t* err;
};

struct Out {
  uint8_t* o;        // RAW: codes of row 0 of this matrix; BF16: bf16 row 0
  uint8_t* o2;       // RAW: scales of row 0
  const uint16_t* x; // GEMV
  uint8_t* y;        // GEMV: output column 0 (already offset by the matrix's first output column)
  uint32_t ldx, ldy, rows, f32;
};

struct Task { uint32_t job, mat, chunk; };  // chunk: chunk of the matrix (RAW / BF16) or row group (GEMV)
template <int MODE, int PART>
__device__ __forceinline__ Task task_of(uint32_t t, uint32_t njobs) {
  constexpr uint32_t T13 = tasks13<MODE>(), T2 = tasks2<MODE>();
  if (PART == P_W2) return Task{t / T2, 2, t % T2};
  const uint32_t nl = njobs * T13;
  if (PART == P_W13 || t < nl) {
    const uint32_t j = t / T13, r = t - j * T13;
    return Task{j, r >= T13 / 2 ? 1u : 0u, r >= T13 / 2 ? r - T13 / 2 : r};
  }
  t -= nl;
  return Task{t / T2, 2, t % T2};
}

__device__ __forceinline__ uint16_t f2bf_rne(float f) {
  const uint32_t u = __float_as_uint(f);
  if ((u & 0x7FFFFFFFu) > 0x7F800000u) return (uint16_t)((u >> 16) | 0x40);  // NaN stays NaN
  return (uint16_t)((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
}
// 2^(s - 127) for an E8M0 scale (s = 255 is NaN)
__device__ __forceinline__ float e8m0(uint32_t s) {
  return __uint_as_float(s == 0 ? 0x00400000u : s == 255 ? 0x7FC00000u : s << 23);
}

template <int NT>
__device__ __forceinline__ void store_y(const Out& O, int row, const float* y) {
#pragma unroll
  for (int m = 0; m < NT; m++) {
    if ((uint32_t)m >= O.rows) break;
    if (O.f32) gw((float*)O.y)[(size_t)m * O.ldy + row] = y[m];
    else gw((uint16_t*)O.y)[(size_t)m * O.ldy + row] = f2bf_rne(y[m]);
  }
}

// ------------------------------------------------------------------------------------------------------------------
// raw (uncoded) chunk of a column segment: u8 codes[32][CS / 2] | u8 scales[32][CS / 32]; slow path, any mode.
// GEMV: y accumulates over the row's segments (caller zeroes it and stores it).
template <int NT>
struct YArr { float v[NT > 0 ? NT : 1]; };  // GEMV sums passed by value (an escaping pointer would put them in scratch)
template <int MODE, int NT>
__device__ __noinline__ YArr<NT> raw_chunk(const MatHdr& mh, const uint8_t* src, uint32_t rg, uint32_t c0, uint32_t CS,
                                           const Out& O, YArr<NT> yv, int lane) {
  float* y = yv.v;
  const int C = mh.C, nb = CS >> 5, row = rg * 32 + lane, b0 = c0 >> 5;
  const uint8_t* cw = src + (size_t)lane * (CS / 2);
  const uint8_t* cs = src + (size_t)32 * (CS / 2) + (size_t)lane * nb;
#pragma unroll 1
  for (int b = 0; b < nb; b++) {
    const uint4 q = *(const uint4*)(cw + b * 16);
    const uint32_t s = cs[b];
    if (MODE == MODE_RAW) {
      ((uint4*)(O.o + (size_t)row * (C / 2)))[b0 + b] = q;
      O.o2[(size_t)row * (C >> 5) + b0 + b] = (uint8_t)s;
      continue;
    }
    const uint32_t qq[4] = {q.x, q.y, q.z, q.w};
    if (MODE == MODE_BF16) {
      uint32_t o[16];
      for (int i = 0; i < 32; i++) {
        const uint32_t cd = (qq[i >> 3] >> (4 * (i & 7))) & 15, sym = cd & 7, sb = cd >> 3;
        const uint32_t v = (sym ? ((s - 1) << 7) + (sym < 2 ? 0 : sym << 6) : 0) | sb << 15;
        if (i & 1) o[i >> 1] |= v << 16; else o[i >> 1] = v;
      }
      uint4* d = (uint4*)(O.o + (size_t)row * C * 2 + (size_t)(b0 + b) * 64);
      for (int k = 0; k < 4; k++) d[k] = make_uint4(o[4 * k], o[4 * k + 1], o[4 * k + 2], o[4 * k + 3]);
    } else {
      float acc[NT > 0 ? NT : 1];
      for (int m = 0; m < NT; m++) acc[m] = 0.f;
#pragma unroll 1
      for (int i = 0; i < 32; i++) {
        const uint32_t cd = (q[i >> 3] >> (4 * (i & 7))) & 15;
        const float wf = (cd & 8) ? -e2m1v(cd & 7) : e2m1v(cd & 7);
        for (int m = 0; m < NT; m++) {
          const uint32_t mr = (uint32_t)m < O.rows ? m : 0;
          const float xv = __uint_as_float((uint32_t)O.x[(size_t)mr * O.ldx + c0 + b * 32 + i] << 16);
          acc[m] = fmaf(wf, xv, acc[m]);
        }
      }
      const float sw = e8m0(s);
      for (int m = 0; m < NT; m++) y[m] = fmaf(acc[m], sw, y[m]);
    }
  }
  return yv;
}

// ------------------------------------------------------------------------------------------------------------------
// one coded chunk c of the matrix: rows 32 (c / S).., lane = row, columns of segment c % S. GEMV: y accumulates over
// the row's segments (the caller zeroes it and stores it after the last one).
template <int MODE, int NT>
__device__ __forceinline__ void decode_chunk(const uint8_t* blob, const MatHdr& mh, uint32_t c, uint32_t nseg,
                                             const uint32_t* __restrict__ tab, const uint16_t* __restrict__ scum,
                                             uint32_t* ring, float* xb, const Out& O, float* y, int lane) {
  const GLOB uint32_t* choff = gc((const uint32_t*)(blob + sizeof(ExpertHdr)));
  const uint8_t* src = blob + choff[mh.chunk0 + c];
  const uint32_t rg = c / nseg, CS = mh.C / nseg, c0 = (c - rg * nseg) * CS;
  if (mh.flags & MAT_RAW) {
    YArr<NT> yv;
#pragma unroll
    for (int m = 0; m < (NT > 0 ? NT : 1); m++) yv.v[m] = y[m];
    yv = raw_chunk<MODE, NT>(mh, src, rg, c0, CS, O, yv, lane);
#pragma unroll
    for (int m = 0; m < (NT > 0 ? NT : 1); m++) y[m] = yv.v[m];
    return;
  }
  const int C = mh.C, nb = CS >> 5;
  const int smed = mh.smed, sbase = mh.sbase;
  const int row = rg * 32 + lane;
  constexpr bool TWO = MODE == MODE_GEMV && NT >= 4;

  uint32_t x = gc((const uint32_t*)src)[lane];
  const GLOB uint16_t* so = gc((const uint16_t*)(src + 128));
  const uint32_t S = so[0];
  const uint32_t my = lane ? so[lane] : 0u;
  const GLOB u32x2* wp = gc((const u32x2*)(src + kChunkHdr + 4 * (size_t)S));
  // Per-lane sign bits: 64-bit window {w1:w0} from bit pos (< 32 at block start); nx = the word after w1.
  // Words come from 16-byte granules: B = granule holding the word after w1 (index k), N = the next granule, loaded
  // when B is swapped out, i.e. >= 4 blocks before it is needed.
  const GLOB u32x4* sp4 = gc((const u32x4*)(src + kChunkHdr)) + (my >> 2);
  uint32_t w0, w1, nx, k, pos = 0, g;
  u32x4 B, N;
  {
    const u32x4 G0 = sp4[0], G1 = sp4[1], G2 = sp4[2];
    const uint32_t a0 = my & 3;
    auto pick = [](const u32x4& v, uint32_t i) { const uint32_t lo = i & 1 ? v.y : v.x, hi = i & 1 ? v.w : v.z; return i & 2 ? hi : lo; };
    w0 = pick(G0, a0);
    w1 = a0 < 3 ? pick(G0, a0 + 1) : G1.x;
    const bool second = a0 >= 2;
    B = second ? G1 : G0;
    N = second ? G2 : G1;
    k = (a0 + 2) & 3;
    g = second ? 3 : 2;
    nx = pick(B, k);
  }

  // rANS word ring (512 u16 per wave + 32 mirrored, so that p & 511 + lane rank needs no wrap): 4 units of 128 words
  // (one u32x2 per lane) in the ring, two more units pending in registers (P0, P1). Refilled while <= 384 words are
  // unread, checked at every half block (a half block consumes <= 11 words per lane = 352 words), so reads never run
  // dry. The read position p is scalar: its bookkeeping runs on the SALU, which issues in parallel with the VALU.
  const u16a* r16 = (const u16a*)ring;
  u32x2a* ring2 = (u32x2a*)ring;
#pragma unroll
  for (int q = 0; q < 4; q++) ring2[q * 32 + lane] = wp[q * 32 + lane];
  if (lane < 8) ring2[128 + lane] = wp[lane];
  u32x2 P0 = wp[128 + lane], P1 = wp[160 + lane];
  uint32_t fill = 512, nld = 192, p = 0;
  auto refill = [&]() {
    while (fill - p <= 384) {
      const uint32_t q = (fill >> 2) & 127;
      ring2[q + lane] = P0;
      if (q == 0 && lane < 8) ring2[128 + lane] = P0;
      P0 = P1;
      P1 = wp[nld + lane];
      nld += 32;
      fill += 128;
    }
  };
  __builtin_amdgcn_wave_barrier();
  auto renorm = [&](uint32_t& xx) {  // branch-free: every lane reads, the select is a v_cndmask on the ballot mask
    const uint32_t bal = __builtin_amdgcn_ballot_w32(xx < kL);
    const uint32_t wd = r16[__builtin_amdgcn_mbcnt_lo(bal, p & 511)];
    const uint32_t xn = xx << 16 | wd;
    asm("v_cndmask_b32_e64 %0, %1, %2, %3" : "=v"(xx) : "v"(xx), "v"(xn), "s"(bal));
    p += __builtin_popcount(bal);
  };

  int prev_s = 0;
  // RAW output staging: 8 blocks of codes (128 B per row) + 8 scales; BF16: 2 blocks (128 B)
  u32x32 ob;
  uint32_t s4 = 0, sw0 = 0;
  uint32_t pb16[MODE == MODE_BF16 ? 16 : 1];
  GLOB uint8_t* orow = gw(O.o) + (MODE == MODE_RAW ? (size_t)row * (C / 2) + c0 / 2 : MODE == MODE_BF16 ? ((size_t)row * C + c0) * 2 : 0);
  // GEMV activations: lane loads NT bf16 of row m_l, columns c_l.. of the next block; staged as fp32 in xb[NT][32]
  constexpr int LPR = NT > 0 ? 32 / NT : 32;
  const int m_l = lane / LPR, c_l = (lane % LPR) * (NT > 0 ? NT : 1);
  const GLOB uint16_t* xrow = MODE == MODE_GEMV ? gc(O.x) + (size_t)((uint32_t)m_l < O.rows ? m_l : 0) * O.ldx + c0 + c_l : nullptr;
  uint32_t xv[NT > 1 ? NT / 2 : 1];
  auto xload = [&](int b) {
    if constexpr (MODE == MODE_GEMV) {
      const GLOB uint16_t* a = xrow + (size_t)b * 32;
      if constexpr (NT == 1) xv[0] = *a;
      else if constexpr (NT == 2) xv[0] = *(const GLOB uint32_t*)a;
      else if constexpr (NT == 4) { const u32x2 v = *(const GLOB u32x2*)a; xv[0] = v.x; xv[1] = v.y; }
      else { const u32x4 v = *(const GLOB u32x4*)a; xv[0] = v.x; xv[1] = v.y; xv[2] = v.z; xv[3] = v.w; }
    }
  };
  if constexpr (MODE == MODE_GEMV) xload(0);

  for (int b = 0; b < nb; b++) {
    // ---- block start: first consume loads issued >= 1 block ago, then issue the next ones (in-order load counter)
    __builtin_amdgcn_sched_barrier(0);
    bool wrap;
    {
      const bool cc = pos >= 32;
      pos &= 31;
      w0 = cc ? w1 : w0;
      w1 = cc ? nx : w1;
      k += cc;
      wrap = k == 4;
      if (wrap) { B = N; k = 0; }
    }
    refill();
    if (wrap) { N = sp4[g]; g++; }
    {
      const uint32_t lo = k & 1 ? B.y : B.x, hi = k & 1 ? B.w : B.z;
      nx = k & 2 ? hi : lo;
    }
    if constexpr (MODE == MODE_GEMV) {
      f32a* xd = (f32a*)xb + m_l * 32 + c_l;
      if constexpr (NT == 1) xd[0] = __uint_as_float(xv[0] << 16);
      else {
#pragma unroll
        for (int q = 0; q < NT / 2; q++) {
          xd[2 * q] = __uint_as_float(xv[q] << 16);
          xd[2 * q + 1] = __uint_as_float(xv[q] & 0xFFFF0000u);
        }
      }
      if (b + 1 < nb) xload(b + 1);
    }
    __builtin_amdgcn_wave_barrier();
    __builtin_amdgcn_sched_barrier(0);
    // ---- side symbol: (s - sbase) * 2 + (M == 7)
    uint32_t tb, s;
    {
      const int sctx = b == 0 ? 8 : clampi(prev_s - smed + 4, 0, 7);
      const uint16_t* sc = scum + sctx * 17;
      const uint32_t slot = x & 4095;
      uint32_t lo = 0;
      lo += sc[lo + 8] <= slot ? 8 : 0;
      lo += sc[lo + 4] <= slot ? 4 : 0;
      lo += sc[lo + 2] <= slot ? 2 : 0;
      lo += sc[lo + 1] <= slot ? 1 : 0;
      const uint32_t c0 = sc[lo], f0 = sc[lo + 1] - c0;
      x = f0 * (x >> 12) + slot - c0;
      renorm(x);
      s = sbase + (lo >> 1);
      prev_s = s;
      tb = (uint32_t)(clampi((int)s - smed + 2, 0, 3) * 2 + (lo & 1)) << 8;
    }
    uint32_t o[MODE == MODE_BF16 ? 16 : 4];
#pragma unroll
    for (int q = 0; q < (MODE == MODE_BF16 ? 16 : 4); q++) o[q] = 0;
    float acc[NT > 0 ? NT : 1];
#pragma unroll
    for (int m = 0; m < NT; m++) acc[m] = 0.f;
    f32x4 xq[NT > 0 ? NT : 1];
    float wq[TWO ? 4 : 1];
    const uint32_t K = (s - 2) << 7;  // bf16 exponent offset (table payload adds 128 for nonzero magnitudes)
    uint32_t win = (__builtin_amdgcn_alignbit(w1, w0, pos) & 0xffffu) | 0x10000u;  // 16 sign bits + sentinel
#pragma unroll
    for (int i = 0; i < 32; i++) {
      if (i == 16) {  // second half block: advance by the bits the first half consumed (sentinel position)
        __builtin_amdgcn_sched_barrier(0);
        pos += __builtin_clz(win) - 15;
        const bool c1 = pos >= 32;
        win = (__builtin_amdgcn_alignbit(c1 ? nx : w1, c1 ? w1 : w0, pos) & 0xffffu) | 0x10000u;
        refill();
        __builtin_amdgcn_wave_barrier();
        __builtin_amdgcn_sched_barrier(0);
      }
      if (MODE == MODE_GEMV && !TWO && (i & 3) == 0) {
#pragma unroll
        for (int m = 0; m < NT; m++) xq[m] = ((const f32x4a*)xb)[m * 8 + (i >> 2)];
      }
      if constexpr (TWO) __builtin_amdgcn_sched_barrier(0);  // M >= 4: no deferral of work across symbols (VGPRs)
      const uint32_t e = tab[tb | (x & 255)];
      x = __umul24((e >> 13) & 255, x >> 8) + ((e >> 5) & 255);
      renorm(x);
      // the sign window advances by nz = e & 1 (bits 1..4 of e are zero; the shifter uses e & 31)
      if (MODE == MODE_RAW) {
        // nibble j of o: (e >> 28) & (sign << 3 | 7); e >> (28 - 4j) has zeros above the nibble, the mask zeros below
        const int j = i & 7;
        const uint32_t ev = j == 7 ? e : e >> (28 - 4 * j);
        const uint32_t msk = win << (4 * j + 3) | 7u << (4 * j);
        o[i >> 3] = j == 0 ? (ev & msk) : (ev & msk) | o[i >> 3];
        win >>= (e & 31);
      } else if (MODE == MODE_BF16) {
        const uint32_t nz = e & 1, hi = e >> 21;
        const uint32_t v = (__umul24(nz, K) + hi) | (win & nz) << 15;
        win >>= (e & 31);
        if (i & 1) o[i >> 1] |= v << 16; else o[i >> 1] = v;
      } else {
        const float wf = __uint_as_float((e & 0xFFC00000u) | win << 31);
        win >>= (e & 31);
        if constexpr (TWO) {  // GEMV, M >= 4: FMAs after every 4 decoded weights (fewer live registers)
          wq[i & 3] = wf;
          if ((i & 3) == 3) {
            __builtin_amdgcn_sched_barrier(0);  // keep the x loads of later groups from being hoisted (VGPRs)
#pragma unroll
            for (int m = 0; m < NT; m++) {
              const f32x4 xv4 = ((const f32x4a*)xb)[m * 8 + (i >> 2)];
#pragma unroll
              for (int k2 = 0; k2 < 4; k2++) acc[m] = fmaf(wq[k2], xv4[k2], acc[m]);
            }
            __builtin_amdgcn_sched_barrier(0);
          }
        } else {
#pragma unroll
          for (int m = 0; m < NT; m++) acc[m] = fmaf(wf, xq[m][i & 3], acc[m]);
        }
      }
    }

    pos += __builtin_clz(win) - 15;  // < 64; the shift happens at the next block start
    if (MODE == MODE_RAW) {
      const int q = (b & 7) * 4;  // uniform: dynamic vector insert, no scratch
      ob[q] = o[0];
      ob[q + 1] = o[1];
      ob[q + 2] = o[2];
      ob[q + 3] = o[3];
      s4 = (s4 >> 8) | s << 24;
      if ((b & 3) == 3) {
        if (b & 4) {
          *(GLOB u32x2*)(gw(O.o2) + (size_t)row * (C >> 5) + (c0 >> 5) + (b - 7)) = u32x2{sw0, s4};
          GLOB u32x4* d = (GLOB u32x4*)(orow + (size_t)(b - 7) * 16);
#pragma unroll
          for (int q2 = 0; q2 < 8; q2++) d[q2] = u32x4{ob[4 * q2], ob[4 * q2 + 1], ob[4 * q2 + 2], ob[4 * q2 + 3]};
        } else {
          sw0 = s4;
        }
      }
    } else if (MODE == MODE_BF16) {
      if (b & 1) {
        GLOB u32x4* d = (GLOB u32x4*)(orow + (size_t)(b - 1) * 64);
#pragma unroll
        for (int q = 0; q < 4; q++) d[q] = u32x4{pb16[4 * q], pb16[4 * q + 1], pb16[4 * q + 2], pb16[4 * q + 3]};
#pragma unroll
        for (int q = 0; q < 4; q++) d[4 + q] = u32x4{o[4 * q], o[4 * q + 1], o[4 * q + 2], o[4 * q + 3]};
      } else {
#pragma unroll
        for (int q = 0; q < 16; q++) pb16[q] = o[q];
      }
    } else {
      const float sw = e8m0(s);
#pragma unroll
      for (int m = 0; m < NT; m++) y[m] = fmaf(acc[m], sw, y[m]);
    }
  }
}

template <int MODE>
__device__ __forceinline__ const uint8_t* job_blob(const void* jobs, uint32_t j) {
  if (MODE == MODE_GEMV) return (const uint8_t*)gc((const Mx4v2GemvJob*)jobs)[j].blob;
  return (const uint8_t*)gc((const Mx4v2Job*)jobs)[j].blob;
}

// expected (R, C, kind, chunks) of blob matrix j (blob order w1, w3, w2)
__host__ __device__ __forceinline__ bool shape_ok(const MatHdr& mh, uint32_t j) {
  const uint32_t R = j == 2 ? MX4V2_R2 : MX4V2_R13, C = j == 2 ? MX4V2_C2 : MX4V2_C13, kind = j == 0 ? 0 : j == 1 ? 2 : 1;
  const uint32_t n13 = MX4V2_R13 / 32 * kSeg13, n = j == 2 ? MX4V2_R2 / 32 * kSeg2 : n13;
  const uint32_t chunk0 = j == 0 ? 0 : j == 1 ? n13 : 2 * n13;
  return mh.R == R && mh.C == C && mh.kind == kind && mh.nchunks == n && mh.chunk0 == chunk0;
}

// waves per SIMD the register allocation must allow: 12 (<= 128 VGPRs, 3 workgroups per WGP) for RAW and small GEMV,
// 8 (<= 192 VGPRs, 2 workgroups) for BF16 and GEMV with 4 / 8 rows
template <int MODE, int NT>
constexpr int min_waves() { return MODE == MODE_BF16 || (MODE == MODE_GEMV && NT >= 4) ? 8 : 12; }

template <int MODE, int NT, int PART>
__global__ void __launch_bounds__(kW * 32) __attribute__((amdgpu_waves_per_eu(min_waves<MODE, NT>())))
k_mx4(KArgs a) {
  constexpr int NK = PART == P_ALL ? 3 : PART == P_W13 ? 2 : 1;  // resident tables, local index = blob matrix order
  __shared__ u32x4 s_tab[NK * kTabU32 / 4];
  __shared__ uint32_t s_side[NK * kSideLdsU32];
  __shared__ u32x4 s_ring[kW][kRingU32 / 4];
  __shared__ int16_t s_slot[kW];
  __shared__ int s_loaded;
  __shared__ uint32_t s_group;
  const int wv = __builtin_amdgcn_readfirstlane(threadIdx.x >> 5);
  const int lane = threadIdx.x & 31;
  float* xb = nullptr;
  if constexpr (MODE == MODE_GEMV) {
    __shared__ f32x4 s_x[kW * NT * 8];
    xb = (float*)s_x + wv * NT * 32;
  }
  if (threadIdx.x == 0) s_loaded = -1;
  for (;;) {
    if (threadIdx.x == 0) s_group = atomicAdd(&a.ctl[0], 1u);
    __syncthreads();
    const uint32_t grp = s_group;
    if (grp >= a.ngroups) break;
    const uint32_t t = grp * kW + wv;
    int slot = -1;
    Task T{0, 0, 0};
    const uint8_t* blob = nullptr;
    if (t < a.ntasks) {
      T = task_of<MODE, PART>(t, a.njobs);
      blob = job_blob<MODE>(a.jobs, T.job);
      const GLOB uint32_t* h = gc((const uint32_t*)blob);
      const uint32_t magic = h[0], layer = h[1];
      if (magic != kMagic) {
        if (lane == 0) atomicOr(a.err, (uint32_t)ERR_MAGIC);
        slot = -2;
      } else {
        slot = layer < MX4V2_MAX_LAYERS ? a.slot_of_layer[layer] : -1;
        if (slot < 0) {
          if (lane == 0) atomicOr(a.err, (uint32_t)ERR_LAYER);
          slot = -2;
        }
      }
    }
    if (lane == 0) s_slot[wv] = (int16_t)slot;
    __syncthreads();
    for (;;) {  // phases: one per distinct layer among the group's chunks (normally exactly one)
      int want = -1;
      bool hit = false;
      const int cur0 = s_loaded;
#pragma unroll
      for (int w = 0; w < kW; w++) {
        const int v = s_slot[w];
        if (v >= 0) { hit |= v == cur0; if (want < 0) want = v; }
      }
      if (want < 0) break;
      if (!hit) {  // load the tables of layer slot `want`
        __syncthreads();
        const GLOB uint8_t* src = gc(a.img) + (size_t)want * 3 * kImgBytes;
#pragma unroll
        for (int q = 0; q < NK; q++) {
          const int kind = PART == P_W2 ? 1 : q == 0 ? 0 : q == 1 ? 2 : 1;
          const GLOB u32x4* ts = (const GLOB u32x4*)(src + (size_t)kind * kImgBytes);
          for (int i = threadIdx.x; i < kTabU32 / 4; i += kW * 32) s_tab[q * (kTabU32 / 4) + i] = ts[i];
          if (threadIdx.x < kSideLdsU32) s_side[q * kSideLdsU32 + threadIdx.x] = ((const GLOB uint32_t*)ts)[kTabU32 + threadIdx.x];
        }
        if (threadIdx.x == 0) s_loaded = want;
        __syncthreads();
      }
      const int cur = s_loaded;
      if (slot >= 0 && slot == cur) {
        const GLOB uint32_t* hp = gc((const uint32_t*)(blob + offsetof(ExpertHdr, mat) + sizeof(MatHdr) * T.mat));
        MatHdr mh;
        {
          const uint32_t hw[4] = {hp[0], hp[1], hp[2], hp[3]};
          memcpy(&mh, hw, sizeof mh);
        }
        if (!shape_ok(mh, T.mat)) {
          if (lane == 0) atomicOr(a.err, (uint32_t)ERR_SHAPE);
        } else {
          const int q = PART == P_W2 ? 0 : (int)T.mat;
          Out O{};
          if (MODE == MODE_GEMV) {
            const Mx4v2GemvJob& J = ((const Mx4v2GemvJob*)a.jobs)[T.job];
            O.x = J.x;
            O.ldx = J.ldx;
            O.ldy = J.ldy;
            O.rows = J.rows;
            O.f32 = a.flags & MX4V2_OUT_F32;
            O.y = (uint8_t*)J.y + (T.mat == 1 ? (size_t)MX4V2_R13 * (O.f32 ? 4 : 2) : 0);
          } else {
            uint8_t* sl = (uint8_t*)gc((const Mx4v2Job*)a.jobs)[T.job].slot;
            if (MODE == MODE_RAW) {
              O.o = sl + (T.mat == 0 ? 0 : T.mat == 1 ? MX4V2_SLOT_W13 + (size_t)MX4V2_R13 * MX4V2_C13 / 2 : MX4V2_SLOT_W2);
              O.o2 = sl + (T.mat == 0 ? MX4V2_SLOT_S13 : T.mat == 1 ? MX4V2_SLOT_S13 + (size_t)MX4V2_R13 * MX4V2_C13 / 32 : MX4V2_SLOT_S2);
            } else {
              O.o = sl + (size_t)T.mat * 2 * MX4V2_R13 * MX4V2_C13;
            }
          }
          const uint32_t S = T.mat == 2 ? kSeg2 : kSeg13;
          const uint32_t* tq = (const uint32_t*)s_tab + q * kTabU32;
          const uint16_t* sq = (const uint16_t*)(s_side + q * kSideLdsU32);
          float y[NT > 0 ? NT : 1];
#pragma unroll
          for (int m = 0; m < (NT > 0 ? NT : 1); m++) y[m] = 0.f;
          if constexpr (MODE == MODE_GEMV) {  // row group T.chunk: its segments in column order
            for (uint32_t sg = 0; sg < S; sg++)
              decode_chunk<MODE, NT>(blob, mh, T.chunk * S + sg, S, tq, sq, (uint32_t*)s_ring[wv], xb, O, y, lane);
            store_y<NT>(O, T.chunk * 32 + lane, y);
          } else {
            decode_chunk<MODE, NT>(blob, mh, T.chunk, S, tq, sq, (uint32_t*)s_ring[wv], xb, O, y, lane);
          }
        }
      }
      __syncthreads();
      if (slot >= 0 && slot == cur) slot = -1;
      if (lane == 0) s_slot[wv] = (int16_t)slot;
      __syncthreads();
    }
    __syncthreads();
  }
  // the last workgroup out resets this launch's counters, so the pool entry is ready for its next use
  if (threadIdx.x == 0) {
    __threadfence();
    const uint32_t d = atomicAdd(&a.ctl[1], 1u);
    if (d == gridDim.x - 1) {
      atomicExch(&a.ctl[0], 0u);
      atomicExch(&a.ctl[1], 0u);
    }
  }
}

template <int MODE, int NT, int PART>
constexpr size_t lds_bytes() {
  constexpr int NK = PART == P_ALL ? 3 : PART == P_W13 ? 2 : 1;
  return (size_t)NK * (4 * kTabU32 + 4 * kSideLdsU32) + (size_t)kW * kRingU32 * 4 + (MODE == MODE_GEMV ? (size_t)kW * NT * 128 : 0) + 2 * kW + 16;
}

template <int MODE, int NT, int PART>
hipError_t launch(const void* jobs, int n, uint32_t flags, const Mx4v2Models& m, hipStream_t st) {
  if (n <= 0) return hipSuccess;
  if (m.nslots == 0) return hipErrorInvalidValue;
  constexpr uint32_t T13 = tasks13<MODE>(), T2 = tasks2<MODE>();
  const uint32_t ntasks = (uint32_t)n * (PART == P_ALL ? T13 + T2 : PART == P_W13 ? T13 : T2);
  const uint32_t ngroups = (ntasks + kW - 1) / kW;
  // workgroups per WGP: LDS per WGP (m.lds_per_wgp, 128 KiB on RDNA4) / LDS per workgroup; override with MX4V2_WGS
  static const int env_wgs = [] { const char* e = getenv("MX4V2_WGS"); return e ? atoi(e) : 0; }();
  int wgs = env_wgs > 0 ? env_wgs : (int)std::max<size_t>(1, std::min<size_t>(4, (size_t)m.lds_per_wgp / ((lds_bytes<MODE, NT, PART>() + 1023) & ~(size_t)1023)));
  const uint32_t grid = std::min<uint32_t>(ngroups, (uint32_t)(wgs * m.grid_wgp));
  KArgs a;
  a.jobs = jobs;
  a.njobs = n;
  a.ngroups = ngroups;
  a.ntasks = ntasks;
  a.flags = flags;
  a.img = m.d_img[MODE];
  a.slot_of_layer = m.d_slot_of_layer;
  a.ctl = m.d_ctl + 2 * (m.launches.fetch_add(1, std::memory_order_relaxed) % kPool);
  a.err = m.d_ctl + 2 * kPool;
  hipLaunchKernelGGL((k_mx4<MODE, NT, PART>), dim3(grid), dim3(kW * 32), 0, st, a);
  return hipGetLastError();
}

}  // namespace
