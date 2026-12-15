// mx4v2: fast value-lossless codec for DeepSeek-V4.1 MXFP4 routed-expert weights (E2M1 codes + E8M0 scale per 32).
//
// ---- What is coded ----
// Matrix [R, C] (w1 / w3: 2304 x 5120, w2: 5120 x 2304) of 4-bit codes (byte j of a row = code 2j | code 2j+1 << 4,
// code = sign << 3 | magnitude, magnitudes 0..7 = 0, .5, 1, 1.5, 2, 3, 4, 6) plus one E8M0 scale per (row, 32 columns).
// Value-lossless: everything is reproduced exactly except -0 (code 8), which comes back as +0.
// Per 32-element block (one row, columns 32b..32b+31), s = its scale, M = its max magnitude (6 or 7):
//   side symbol   (s - sbase) * 2 + (M == 7)          alphabet 16, 12-bit probabilities,
//                 context clamp(prev_s - smed + 4, 0, 7), 8 at the start of a row (9 contexts)
//   32 magnitudes code & 7                             alphabet 8, PB-bit probabilities (FileHdr.pb; the GPU decoder
//                                                      needs PB = 8, the encoder default; layer 3 with PB = 9 was only 0.001% smaller),
//                 context Sc * 2 + (M == 7), Sc = clamp(s - smed + 2, 0, 3) (8 contexts, fixed for the block;
//                 magnitude 7 has frequency 0 in the M == 6 contexts)
//   signs         one raw bit per NONZERO magnitude (1 = negative), per-lane raw bit streams, not entropy coded
// smed = median scale of the matrix, sbase = its min scale. A matrix with a block max outside {6, 7}, a scale range
// wider than 8 values or C not a multiple of 256 is stored raw (MatHdr.flags & MAT_RAW). Models are per (layer, kind); kind 0 = w1, 1 = w2,
// 2 = w3 (safetensors order); model index = layer slot * 3 + kind.
//
// ---- Column segments (format version 2) ----
// Each row is cut into S = seg_count(C) column segments of C / S columns (the smallest S with C / S a multiple of 256
// and <= 1024: w1 / w3 5 x 1024, w2 3 x 768), coded independently: a segment starts like a row (side context 8), and
// a chunk = 32 rows x one segment. The decoder's serial chain per lane is then one segment, not one row (a single
// expert decodes ~5x faster: 1056 instead of 5280 dependent steps), at ~1% more bytes (chunk headers).
//
// ---- Entropy coder ----
// rANS, 32-bit state x in [2^16, 2^32), 16-bit renormalisation (at most one word per symbol). A chunk = 32 rows x
// one column segment of one matrix; lane l of a wave decodes row l. All lanes step together: per block one side step, then 32 magnitude
// steps. After each step the lanes with x < 2^16 each read one u16 word of ONE shared word stream, in lane order
// (ballot + popcount): x = x << 16 | word. The encoder runs backwards, so the words are stored in consumption order.
// Magnitude step: e = T[ctx][x & (2^PB - 1)];  x = f(e) * (x >> PB) + off(e), off = slot - cum[sym] (direct slot
// table built by the decoder from the frequencies; GPU entry layout and payloads: see build_img() in mx4v2_gpu.hip).
// Side step: binary search of slot = x & 4095 in cum[ctx][0..16]; x = f * (x >> 12) + slot - cum.
//
// ---- File layout (little endian) ----
// FileHdr (4096 B, version kVersion) | ModelV2[nmodels] | ExpertDir[nexperts] | zero pad to 4096 | expert blobs, each
// 4096-aligned.
// Expert blob (self-contained, read with one O_DIRECT read of ExpertDir.bytes):
//   ExpertHdr (64 B) | u32 choff[nchunks + 1] (byte offset of every chunk from the blob start, last = end of data) |
//   chunks | zero pad to 4096. Matrices in blob order w1, w3, w2 (mat[0..2]); MatHdr.nchunks = R / 32 * S; chunk c of
//   a matrix = rows 32 (c / S)..+31, columns (c % S) C / S..+C / S - 1.
// Every chunk starts 16-byte aligned (zero padding between chunks).
// Coded chunk:
//   u32 x[32]          initial decoder state per lane
//   u16 soff[32]       soff[0] = S = sign words in the chunk incl. padding (multiple of 4); soff[l > 0] = first
//                      sign word of lane l (lane 0 starts at 0)
//   u32 sign[S]        lane l's bits in words [soff[l], soff[l + 1]) (soff[32] := end of lane 31's words), LSB
//                      first, row order; zero words pad the section to a multiple of 16 bytes
//   u16 words[]        rANS words in consumption order (16-byte aligned); zero padded to 16 bytes
// Raw chunk (MAT_RAW): u8 codes[32][CS / 2] | u8 scales[32][CS / 32] (CS = C / S columns of the segment; exact source
// bytes, -0 kept), zero padded to 16.
// The GPU decoder reads ahead past the end of a chunk (up to 1.5 KiB of words, 32 bytes of signs), so device blob
// buffers carry >= 4 KiB of readable slack after the last blob (MX4V2_BLOB_SLACK).
#pragma once
#ifdef __HIPCC__
#define MX4V2_HD __host__ __device__ __forceinline__
#define MX4V2_HD_CE __host__ __device__ constexpr
#else
#define MX4V2_HD inline
#define MX4V2_HD_CE constexpr
#endif
#include <cmath>
#include <cstdint>
#include <cstring>

namespace mx4v2 {
constexpr uint32_t kL = 1u << 16;
constexpr int kSidePB = 12;
constexpr int kNSide = 16, kNSideCtx = 9, kNMagCtx = 8;
constexpr uint32_t MAT_RAW = 1;
constexpr uint32_t kChunkHdr = 192;
constexpr uint32_t kAlign = 4096;
constexpr uint32_t kVersion = 2;  // 1: one chunk per 32 full rows (no longer decoded)
// column segments per row of a matrix with C columns (C % 256 == 0 for coded matrices)
MX4V2_HD_CE int seg_count(int C) {
  for (int s = 1; s <= C / 256; s++)
    if (C % s == 0 && (C / s) % 256 == 0 && C / s <= 1024) return s;
  return 1;
}

struct FileHdr {
  char magic[8];  // "MX4V2\0\0\0"
  uint32_t version, pb;
  uint32_t nlayers, nexperts, nmodels, flags;
  uint64_t models_off, dir_off, blobs_off, file_size;
  uint64_t raw_bytes;  // source bytes covered (codes + scales)
  uint32_t layer_id[16];
};
struct ModelV2 {                       // per (layer, kind)
  uint16_t mag_freq[kNMagCtx][8];      // sums to 2^pb per context
  uint16_t side_freq[kNSideCtx][kNSide];  // sums to 4096 per context (unused symbols 0)
  uint32_t layer, kind, pad[2];
};
struct ExpertDir { uint32_t layer, expert; uint64_t off; uint32_t bytes, flags; };
struct MatHdr { uint16_t R, C; uint8_t kind, smed, sbase, flags; uint32_t chunk0, nchunks; };
struct ExpertHdr { char magic[4]; uint32_t layer, expert, nchunks; MatHdr mat[3]; };
static_assert(sizeof(MatHdr) == 16 && sizeof(ExpertHdr) == 64 && sizeof(ExpertDir) == 24, "layout");
static_assert(sizeof(ModelV2) == 432, "layout");

// e2m1 magnitude -> value
inline float e2m1(int m) { static const float v[8] = {0.f, .5f, 1.f, 1.5f, 2.f, 3.f, 4.f, 6.f}; return v[m & 7]; }

// ---- CPU reference decoder table (used by the encoder's verify pass, any PB) ----
// Magnitude entry, all modes: bits [0, PB) off = slot - cum[sym], bits [PB, 2 PB) freq (< 2^PB always).
// Mode payload: RAW  [28..30] sym, [31] nz
//               BF16 [22] nz, [23..31] bfm = sym < 2 ? 0 : sym << 6   (bf16 bits = nz * ((s - 1) << 7) + bfm)
//               GEMV [20] nz, [22..31] = bits 22..31 of the fp32 value e2m1(sym)
// (The GPU decoder builds its own PB = 8 tables from ModelV2, see mx4v2_gpu.hip.)
enum Mode { MODE_RAW = 0, MODE_BF16 = 1, MODE_GEMV = 2 };
inline uint32_t lds_payload(int mode, int sym) {
  const uint32_t nz = sym != 0;
  if (mode == MODE_RAW) return (uint32_t)sym << 28 | nz << 31;
  if (mode == MODE_BF16) return nz << 22 | (uint32_t)(sym < 2 ? 0 : sym << 6) << 23;
  float v = e2m1(sym);
  uint32_t b;
  memcpy(&b, &v, 4);
  return nz << 20 | (b & 0xFFC00000u);
}
// LDS image of one model: u32 tab[8 << pb] | u16 side_cum[9][17] | pad to 16 bytes
inline size_t lds_image_bytes(int pb) { return ((size_t)4 * (8u << pb) + 2 * kNSideCtx * 17 + 15) & ~(size_t)15; }
inline void build_lds_image(const ModelV2& m, int pb, int mode, void* out) {
  memset(out, 0, lds_image_bytes(pb));
  uint32_t* tab = (uint32_t*)out;
  const uint32_t T = 1u << pb;
  for (int c = 0; c < kNMagCtx; c++) {
    uint32_t cum = 0;
    for (int s = 0; s < 8; s++) {
      const uint32_t f = m.mag_freq[c][s];
      for (uint32_t k = 0; k < f; k++) tab[c * T + cum + k] = k | f << pb | lds_payload(mode, s);
      cum += f;
    }
  }
  uint16_t* sc = (uint16_t*)(tab + (8u << pb));
  for (int c = 0; c < kNSideCtx; c++) {
    uint32_t cum = 0;
    for (int s = 0; s < kNSide; s++) { sc[c * 17 + s] = (uint16_t)cum; cum += m.side_freq[c][s]; }
    sc[c * 17 + 16] = (uint16_t)cum;  // 4096
  }
}
MX4V2_HD int clampi(int v, int lo, int hi) { return v < lo ? lo : v > hi ? hi : v; }
}  // namespace mx4v2
