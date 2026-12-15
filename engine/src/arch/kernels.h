// Host-side launch API for all engine kernels. Launchers that have several valid variants (tile shapes, splits, grid
// sizes) take the variant as an explicit plan and choose nothing; runtime/sched picks it and runtime/ops.h is the
// entry point the models call.
#pragma once
#include <hip/hip_runtime.h>
#include <cstdint>

typedef uint16_t bf16_t;

namespace kern {

enum class Act : int { None = 0, GeluTanh = 1, GeluErf = 2, Silu = 3 };
enum class OutMode : int {
  StoreBF16 = 0,    // out[m,n] = v
  StoreF32 = 1,
  AddBF16 = 2,      // out[m,n] += v
  AddF32 = 3,
  ResidGateF32 = 4, // out[m,n] += gate[n] * v   (fp32 residual stream)
  ResidBF16 = 5     // out[m,n] = v + resid[m,n] (bf16, convolution residual; internal)
};

struct GemmOut {
  void* out = nullptr;
  int64_t ldo = 0;  // in elements
  OutMode mode = OutMode::StoreBF16;
  const float* bias = nullptr;  // [N] or null
  const float* gate = nullptr;  // [N] for ResidGateF32
  Act act = Act::None;          // applied after bias, before store/add
  const float* post = nullptr;  // ResidGateF32 only: out[m,n] = (out[m,n] + gate[n] * v) + post[n]
};

// ---- GEMM: out[m, n] = sum_k X[m, k] * W[n, k]  (both operands K-contiguous) ----
// Element types. FP8 = OCP e4m3fn. I4 = signed nibbles packed two per byte (low nibble = even column).
// Block-scaled FP4 weights (e2m1 nibbles packed like I4) with block scales in GemmA::wsc, stored group-major so
// that the rows a workgroup loads together are contiguous: byte (g * ldsc + n * SB + j) is the scale of row n,
// columns 32 g + j * 32 / SB .. (SB = scale bytes per 32 columns; ldsc >= N * SB). fp4_pack_scales converts.
//   NVF4: one e4m3 scale per 16 columns (NVFP4, SB = 2); the per-tensor fp32 scale goes into sw[n].
//   MXF4: one exponent byte b per 32 columns (SB = 1), value = e2m1 * 2^(b - 127) * sw[n]: an MXFP4 e8m0 exponent
//         taken relative to a per-row reference that sw[n] carries, with b - 127 in [-13, 13] (the e5m2 / fp16
//         window the widening folds the exponent into).
// Compute types: BF16 / F16 for both (exact), FP8 for MXF4 (weights widened to e5m2, bf8 x fp8 WMMA, exact).
// FP8B: e4m3 weights with one e8m0 exponent byte b per 32 rows x 32 columns (DeepSeek-V4's FP8 layout), value =
//       e4m3 * 2^(b - 127), b in 1..254; byte ((n / 32) * ldsc + k / 32) of GemmA::wsc (ldsc >= K / 32), read in place.
//       BF16 compute only, widened exactly: the products and their K order are those of the bf16 GEMM on the
//       dequantised weights, so the results are bit-identical to it.
// GG: GGUF block-quantised weights (ggml types, mixed per part of a linear): only through arch/gguf.h, never gemm().
// NF4: bitsandbytes 4-bit NormalFloat weights (Linear4bit nf4): storage only, dequantised to 16 bits (nf4_dequant)
//      for the dense GEMM, never gemm().
enum class DT : int { BF16 = 0, F16 = 1, I8 = 2, FP8 = 3, I4 = 4, NVF4 = 5, MXF4 = 6, FP8B = 7, GG = 8, NF4 = 9 };
// Generic GEMM. The activation type is the compute type; the weight type may be narrower:
//   x BF16|F16 : w same | I8 | FP8 | I4      x I8 : w I8 | I4      x FP8 : w FP8 | I4      x I4 : w I4
// ldx / ldw / K are in elements. sx[M] is required for quantised activations, sw[N] for quantised weights.
struct GemmA {
  const void* x; int64_t ldx; DT xt; const float* sx;
  const void* w; int64_t ldw; DT wt; const float* sw;
  int M, N, K;
  // optional low-rank term computed inside the GEMM in fp32 after the scales: + lx[M, lr] lw[N, lr]^T (bf16, row
  // strides lr, lr % 8 == 0; a runtime LoRA branch with lx = x A^T, lw = B), before bias / activation / GLU / QKV
  // epilogue
  const bf16_t* lx = nullptr; const bf16_t* lw = nullptr; int lr = 0;
  const uint8_t* wsc = nullptr; int64_t ldsc = 0;  // block scales of NVF4 / MXF4 weights (group-major, see above)
};
// Launch plan of a GEMM (runtime/sched picks it; every choice gives the same bits): tile configuration cfg (0 =
// 128 x 128, 1 = 128 x 256, 2 = 256 x 128, 3 = 64 x 128, 4 = 16 x 64, rows x columns), sb: single-LDS-buffer K loop
// (cfg 0 / 1), group: raster group (M tiles per column of N tiles, weight tiles reused from L2). Fixed-shape paths
// read only what they use: the low-rank tail and the QKV epilogue run 128 x 256 (group); the fused post 128 x 256
// for cfg 1, else 128 x 128 (sb, group). Grouped GEMM: gemm_grouped_tiles; convolution: conv_gemm.
struct GemmPlan {
  int cfg = 0;
  bool sb = false;
  int group = 8;
  // hand-scheduled K loop (gen_gemm_kloop.py) where the call has one: weights in the compute type, cfg 0 / 1 / 2, K a
  // multiple of the 64-byte tile row with >= 2 (sb) / 4 K tiles, no low-rank tail; same bits as the compiled loop
  bool as = false;
};
// the fused post epilogue (EPI 3) has tiles for large shapes without a low-rank tail only; gemm() adds post in a
// second pass elsewhere
inline bool gemm_post_fused(const GemmA& a, const GemmOut& o) {
  return o.post && a.lr == 0 && a.M > 128 && a.N > 128 && a.K > 256;
}
void gemm(const GemmA& a, const GemmOut& o, const GemmPlan& p, hipStream_t st);
// Grouped GEMM: one launch over problems sharing N, K, element types and row strides (a.ldx / a.ldw); problem p has
// its own X rows, weights, per-row weight scales, output and row count, and owns workgroups [t0, t0 + tiles(M, N)).
// Plain epilogue (o.mode, o.ldo) or the [16 gate | 16 up] SwiGLU (bf16 out, ldo). bf16 activations only.
struct GemmProb {
  const void* x; const void* w; const float* sw; void* out;
  int M, t0;
  const uint8_t* wsc = nullptr;  // block scales (NVF4 / MXF4), group stride a.ldsc
  const int* xrow = nullptr;     // gather: problem row m reads row xrow[m] of x (stride a.ldx); nullptr = rows in order
  const int* orow = nullptr;     // scatter: problem row m is written to row orow[m] of out; nullptr = rows in order
  const float* sx = nullptr;     // quantised activations: per-row scales of x (row xrow[m] when gathered, else m)
};
// Grouped tile configuration p.cfg: 0 = 64 x 128 (8 waves), 1 = 128 x 128, 2 = 128 x 256, 3 = 32 x 128, 4 = 64 x 128
// (4 waves), 5 = 64 x 256; tiles of an M x N problem in it (the launch and the t0 offsets must use the same cfg)
int gemm_grouped_tiles(int M, int N, int cfg);
void gemm_grouped(const GemmA& a, const GemmProb* dev, int nprob, int tiles, bool swiglu, const GemmOut& o,
                  const GemmPlan& p, hipStream_t st);
// Gated activations: Silu = silu(gate) * up ; Situ = MOSS-Image soft-capped (4 tanh(g/4) sigmoid(g)) * 25 tanh(h/25)
enum class Glu : int { Silu = 0, Situ = 1 };
// W rows grouped as [16 gate | 16 up(hidden)] per 16 features; out[m, f] = act(gate, up), [M, N/2] bf16 or fp16
// (saturated at +-65504)
void gemm_glu(const GemmA& a, void* out, int64_t ldo, bool out_f16, Glu kind, const GemmPlan& p, hipStream_t st);
// QKV projection with the per-head RMSNorm + rotate-half RoPE and the V transpose fused into the epilogue
// (= gemm StoreBF16 + qkv_norm_rope(rope_half = 1) + transpose_bf16 of v, without the [M, 3 H 128] round trip).
// W rows [q (H heads of 128) | k | v]; q / k rows written bf16 (q, k) or int8 with a scale per (row, head)
// (q8 / sq, k8 / sk, laid out as in QKVArgs); v transposed per head: v(m, h, d) -> vt[h * vt_hs + d * vt_ds + m],
// rows m < M only.
struct QKVEpi {
  int H = 0;                  // query heads (of 128)
  int Hk = 0;                 // key / value heads (0: H); columns [q H | k Hk | v Hk | rest], H * 128 and Hk * 128
                              // multiples of 256
  const float* qw = nullptr; const float* kw = nullptr;  // RMSNorm weights [128]
  float eps = 1e-6f;
  const float* cs = nullptr;  // [M][64] (cos, sin)
  int rope_il = 0;            // RoPE pairs: 0 = (i, i + 64), 1 = interleaved (2i, 2i + 1)
  bf16_t* q = nullptr; int64_t ldq = 0;
  bf16_t* k = nullptr; int64_t ldk = 0;
  int8_t* q8 = nullptr; float* sq = nullptr;  // sq[m * H + h]
  int8_t* k8 = nullptr; float* sk = nullptr;  // sk[m * Hk + h]
  bf16_t* vt = nullptr; int64_t vt_hs = 0, vt_ds = 0;
  bf16_t* rest = nullptr; int64_t ld_rest = 0;   // columns past v (e.g. an attention gate), stored as plain bf16
};
void gemm_qkv(const GemmA& a, const float* bias, const QKVEpi& e, const GemmPlan& p, hipStream_t st);
constexpr bool dt_fp4(DT t) { return t == DT::NVF4 || t == DT::MXF4; }
constexpr int dt_bits(DT t) {
  return t == DT::BF16 || t == DT::F16 ? 16 : (t == DT::I4 || t == DT::NF4 || dt_fp4(t) ? 4 : 8);
}
constexpr bool dt_quantized(DT t) { return t == DT::I8 || t == DT::FP8 || t == DT::I4 || t == DT::NF4 || dt_fp4(t); }
constexpr int dt_block(DT t) { return t == DT::NVF4 ? 16 : (t == DT::MXF4 ? 32 : 0); }  // columns per block scale
// Row-major block scales sc [N][K / block] (row stride lds bytes; NVFP4 e4m3 or MXFP4 e8m0) -> the group-major GEMM
// layout out [K / 32][N * SB] (ldsc = N * SB). MXF4 exponents become relative to a per-row reference with
// sw[n] *= 2^ref; returns false (out untouched) if some row spans more than the 27 binades MXF4 can hold.
bool fp4_pack_scales(DT wt, const uint8_t* sc, int N, int K, int64_t lds, uint8_t* out, float* sw);
const char* dt_name(DT t);

// ---- Implicit-GEMM 2D convolution, NHWC bf16 with channel padding to a multiple of 32 ----
struct ConvParams {
  const bf16_t* in; int H, W, Cin;   // Cin = padded input channel stride (multiple of 32)
  const bf16_t* w;                   // [Cout][kh*kw][Cin]
  int Cout;                          // padded output channels (multiple of 16)
  int kh, kw, stride, pad_t, pad_l;  // pad applied at top/left; bottom/right zero by bounds
  int upsample;                      // 1: nearest 2x upsample of the input fused before the conv
  int Ho, Wo;
  const float* bias;                 // [Cout] or null
  const bf16_t* resid;               // optional NHWC residual added to output, stride Cout
  bf16_t* out;                       // NHWC [Ho, Wo, Cout]
};
// The convolution runs as an implicit GEMM on the GEMM kernel's pipeline (conv_gemm), bit-identical to the original
// direct kernel (conv2d_ref). Tile shape pl.cfg (pixels x output channels): 1 = 128 x 256, 2 = 128 x 256 single
// buffer, 3 = 256 x 128, 4 = 256 x 128 single buffer, 5 = 256 x 32, 6 = 256 x 16, 7 = 128 x 128, 8 = 192 x 96 single
// buffer; pl.group: raster group.
void conv_gemm(const ConvParams& p, const GemmPlan& pl, hipStream_t st);
void conv2d_ref(const ConvParams& p, hipStream_t st);

// ---- Activation quantization: optional prologue, Hadamard rotation, per-row int8 ----
enum class Pro : int {
  BF16 = 0,       // x bf16
  F32 = 1,        // x fp32
  LayerNormMod = 2,  // x fp32 -> LayerNorm(no affine) * (1 + mod[k])
  RMSNormW = 3,      // x fp32 -> RMSNorm * w[k]   (w bf16 stored as float)
  ZCRMSNorm = 4,     // x fp32 -> RMSNorm * (w[k] + 1)
  F16 = 5,           // x fp16
  RMSNormAB = 6,     // x fp32 -> RMSNorm * vec[k] + vec2[k]   (MOSS-Image modulated norm, weight folded in)
  LayerNormAB = 7    // x fp32 -> LayerNorm(no affine) * vec[k] + vec2[k]   (Kandinsky 5: vec = 1 + scale, vec2 = shift)
};
struct QuantArgs {
  const void* x; int64_t ldx;     // input rows
  int M, K;
  Pro pro = Pro::BF16;
  const float* vec = nullptr;  // mod (1+scale applied inside) or norm weight [K]
  const float* vec2 = nullptr; // RMSNormAB shift [K]
  float eps = 1e-6f;
  int group = 256;             // Hadamard group size (16, 64, 256) or 0 = no rotation
  void* q = nullptr; int64_t ldq = 0;    // quantised out (null to skip); ldq in elements
  DT qt = DT::I8;                     // I8 (amax/127), FP8 e4m3fn (amax/448) or I4 packed (amax/7)
  float* sq = nullptr;                // per-row scale out
  bf16_t* xo = nullptr; int64_t ldxo = 0;  // optional bf16 copy of the pre-rotation (normalized) row
  bf16_t* xr = nullptr; int64_t ldxr = 0;  // optional copy of the rotated row (weight-only GEMM input)
  bool xr_f16 = false;                  // xr written as fp16 instead of bf16
  // 32: GGUF activations (arch/gguf.h, qt I8 / I4): one scale per 32 columns, sq [M][ldq / 32], codes one per byte
  // (I4 too: -7..7), and hs [M][ldq / 16] = scale * sum of the codes of each 16 columns. No rotation.
  int qblk = 0;
  float* hs = nullptr;
  // rows of at most 512 values, bf16 / fp32 in, codes + scales out only: one wave a row (several times faster on many
  // short rows). The rotation's sums may round differently from the 256-thread kernel (fast-math order), so only
  // paths without an earlier result set it (the MoE SwiGLU rows, llm/moe.cpp)
  bool wave_rows = false;
};
void quant_rows(const QuantArgs& a, hipStream_t st);

// ---- Weight utilities ----
// Row-wise quantization (int8 / fp8 / int4) with optional Hadamard rotation of each row (load-time).
void quant_weight_rows(const bf16_t* w, int N, int K, int group, DT qt, void* q, float* s, hipStream_t st);
// Grouped W4A8 / W6A8 storage (ComfyUI asym_w4a8_int8 / w6a8_int8) decoded to the int8 grid:
// q[n, k] = clamp(round(code_value * s_rel[n, k / gs]), -127, 127); code_value = codebook[code] (4-bit with a
// codebook) or code - 2^(bits-1). packed rows: K/2-byte nibble plane (even col = low nibble) [+ K/4-byte top-2-bit
// plane at 6 bits]; s_rel fp32 [N, K/gs].
void decode_grouped_int(const uint8_t* packed, int64_t ldp, const float* s_rel, const float* codebook, int N, int K, int gs,
                        int bits, int8_t* q, hipStream_t st);
// bitsandbytes NF4 rows -> 16-bit rows, bit-identical to bnb's dequantize_4bit: w [N] rows of K / 2 bytes (row stride
// ldwb bytes), element 2i in the high nibble of byte i; absmax [N][K / bs] fp32 (bs elements per absmax, a multiple of
// 8 dividing K); y[n][k] = rne16(absmax * nf4[code]) (bf16, or fp16 with f16), row stride ldy elements. K % 8 == 0.
void nf4_dequant(const uint8_t* w, int64_t ldwb, const float* absmax, int bs, int N, int K, bool f16, void* y, int64_t ldy,
                 hipStream_t st);
// Gather rows: dst[r] = src[idx[r]] (row bytes rb)
void gather_rows(const void* src, void* dst, const int* idx, int rows, int64_t rb, hipStream_t st);
// LoRA merge into 16-bit weights: W[n, k] = round(W[n, k] + sum_r B[n, r] A[r, k]), fp32 math, one rounding.
// W [N, K] BF16 or F16 (row stride ldw elements; F16 saturates), B [N, R] and A [R, K] fp32.
void lora_merge(void* w, DT wt, int64_t ldw, int N, int K, const float* B, const float* A, int R, hipStream_t st);

// ---- Attention (flash, bf16, head dim padded to D in {64, 80, 128}) ----
struct AttnArgs {
  const bf16_t* q; int64_t q_ts, q_hs;            // q[t][h][d]
  const bf16_t* ka; const bf16_t* va; int64_t a_ts, a_hs; int lenA;  // segment A (e.g. KV cache)
  const bf16_t* kb; const bf16_t* vb; int64_t b_ts, b_hs; int lenB;  // segment B (current)
  bf16_t* o; int64_t o_ts, o_hs;
  int Mq, heads, heads_per_kv, d;  // d = real head dim (multiple of 8)
  float scale;
  const int* kv_lo = nullptr;      // per-query key range [lo, hi); null = all keys
  const int* kv_hi = nullptr;
  // V stored transposed per head (keys contiguous): v(j, h, d) = va[h * a_vhs + d * a_vds + j] (same for B).
  // Rows must be readable (finite, e.g. zero) up to the segment length rounded up to 64 keys.
  bool v_trans = false;
  int64_t a_vhs = 0, a_vds = 0, b_vhs = 0, b_vds = 0;
  // int8 Q / K with per-(token, head) scales (requires v_trans): replace q / ka / kb. Strides as above
  // (elements). sq[t * heads + h], ska[j * kv_heads + kvh], skb likewise.
  bool qk8 = false;
  const int8_t* q8 = nullptr; const float* sq = nullptr;
  const int8_t* ka8 = nullptr; const float* ska = nullptr;
  const int8_t* kb8 = nullptr; const float* skb = nullptr;
  int kv_heads = 0;
  // optional additive logit bias per key (natural-log units), indexed by the key's position in [A ; B]
  // (v_trans kernels only)
  const float* kbias = nullptr;
  // optional output gate (v_trans kernels only): o = bf16(bf16(o) * sigmoid(gate[t * g_ts + h * g_hs + d])), the values
  // of a separate sigmoid_gate pass over the stored output (Krea 2's gated attention)
  const bf16_t* gate = nullptr; int64_t g_ts = 0, g_hs = 0;
};
// cfg: waves x key-tile configuration (runtime/sched dit_attn_cfg). The key tile sets where the online softmax rescales,
// so cfg changes rounding: the runtime picks it by shape only, the same on every GPU. Transposed V (v_trans):
// 0 = 4 waves x 32 keys, 1 = 8 x 32, 2 = 8 x 64, 3 = 8 x 16 two query tiles, 5 = 8 x 32 two query tiles; plain V:
// 0 = 4 x 32, 1 = 8 x 32, 2 = 8 x 64, 3 = 4 x 64. Head dims above 128 run 4 x 16 whatever cfg says.
void attention(const AttnArgs& a, int cfg, hipStream_t st);
// The same attention on the hand-allocated ring kernels (attention_ring_ok):
//  * head dim 128 (arch/gen_dit_ring.py): bit-identical to cfg 1 (bf16 Q.K, any Mq; also cfg 0) and cfg 2 (int8 Q.K);
//    transposed V, no key bias;
//  * head dim 256 (arch/gen_dit_ring256.py, Ideogram 4.6): bit-identical to the plain head-dim-256 kernel (every cfg);
//    plain V (not transposed), one segment (lenB 0), no kv_lo / kv_hi / key bias / gate / int8 Q.K.
// The K / V^T go through a fragment-tiled copy in scratch (attention_ring_scratch bytes, any alignment of 16).
// variant: ring depth x loads per batch (attention_ring_variants; the runtime's plan), < 0: the tiled copy only.
// tile = false: scratch already holds the tiled copy of these K / V^T (a previous call's, or the producer's).
bool attention_ring_ok(const AttnArgs& a);
int attention_ring_variants(bool qk8, int d = 128);
size_t attention_ring_scratch(const AttnArgs& a);
void attention_ring(const AttnArgs& a, void* scratch, int variant, hipStream_t st, bool tile = true);
// Head dim 256: make only the K blocks (k) and / or the V^T blocks (v) of the tiled copy (the other part written by the
// producer, e.g. QKNormArgs::k_tiles).
void attention_ring_tile(const AttnArgs& a, void* scratch, bool k, bool v, hipStream_t st);
// The head-dim-256 tiled copy: per kv head, tiles of RING256_BK keys of RING256_TBT bytes, [K blocks | V^T blocks];
// ring256_k_off = byte offset in its tile of key kr's (kr < RING256_BK) 16-byte chunk c8 (dims c8 * 8 .. + 7) of K.
// V^T of keys past the sequence must be 0.
constexpr int RING256_BK = 32, RING256_TBT = 32768;
constexpr int ring256_k_off(int kr, int c8) { return ((kr / 16) * 16 + c8 / 2) * 512 + ((kr & 15) + (c8 & 1) * 16) * 16; }

// ---- per-head RMSNorm + RoPE, splitting a fused qkv row into q / k / v ----
struct QKVArgs {
  const bf16_t* qkv = nullptr; int64_t ld = 0;  // rows of [q (Hq*D) | k (Hk*D) | v (Hk*D)]
  int M = 0, Hq = 0, Hk = 0, D = 0;
  const float* qw = nullptr; const float* kw = nullptr;  // RMSNorm weights [D] (null: no norm)
  float eps = 1e-6f;
  const float* cs = nullptr;  // [M][D/2] (cos, sin) pairs; null: no rope
  int rope_half = 0;          // 0: pairs (2i, 2i+1)  1: pairs (i, i + D/2)
  bf16_t* q = nullptr; int64_t ldq = 0;
  bf16_t* k = nullptr; int64_t ldk = 0;
  bf16_t* v = nullptr; int64_t ldv = 0;  // null: skip v
  // optional int8 outputs with one scale per (row, head) instead of bf16 q / k:
  // q8[m * ldq + h * D + d], sq[m * Hq + h]; k8 / sk likewise with ldk / Hk
  int8_t* q8 = nullptr; float* sq = nullptr;
  int8_t* k8 = nullptr; float* sk = nullptr;
};
void qkv_norm_rope(const QKVArgs& a, hipStream_t st);

void layernorm(const void* x, bool x_bf16, int64_t ldx, int M, int K, const float* w, const float* b, float eps,
               bf16_t* y, int64_t ldy, hipStream_t st);

// ---- per-head RMSNorm + partial rotate-half RoPE for head dims up to 256 (Qwen3.5 gated attention) ----
// q rows: head h at q_in + m * ldq_in + h * q_hs_in (q_hs_in = 2 D when q is interleaved with its gate);
// k rows: head h at k_in + m * ldk_in + h * D. RoPE on the first `rot` dims, pairs (i, i + rot/2), table
// cs [M][rot/2] (cos, sin). Weights already include any (1 + w) offset.
struct QKNormArgs {
  const bf16_t* q_in = nullptr; int64_t ldq_in = 0, q_hs_in = 0;
  const bf16_t* k_in = nullptr; int64_t ldk_in = 0;
  int M = 0, Hq = 0, Hk = 0, D = 0, rot = 0;
  const float* qw = nullptr; const float* kw = nullptr;
  float eps = 1e-6f;
  const float* cs = nullptr;
  bf16_t* q = nullptr; int64_t ldq = 0;
  bf16_t* k = nullptr; int64_t ldk = 0;
  // D 256: k written into the head-dim-256 ring's tiled copy instead (k / ldk unused): key m of kv head h at tile
  // m / RING256_BK of k_tiles + (h * k_nt + tile) * RING256_TBT (attention_ring_tile then adds the V^T blocks)
  uint8_t* k_tiles = nullptr; int k_nt = 0;
};
void qk_norm_rope(const QKNormArgs& a, hipStream_t st);
// o[m, h*D + d] *= sigmoid(g[m, h*ghs + d])
void sigmoid_gate(bf16_t* o, int64_t ldo, const bf16_t* g, int64_t ldg, int64_t ghs, int M, int H, int D, hipStream_t st);

// distinct WGPs a 4096-workgroup grid lands on (the CU mask in effect); -1 on a HIP error
int active_wgps(hipStream_t st);

// ---- Vidu S3 (arch/vidu.hip): official INT8 grouped W8A8, bf16 norm chain, per-axis RoPE ----
namespace vidu {
// y = bf16(bf16(x * rsqrt(mean(x^2) + eps) [* w]) * mod) per bf16 row (w fp32 [K] or null, mod bf16 [K] or null)
void norm_mod(const bf16_t* x, int64_t ldx, int M, int K, const float* w, const bf16_t* mod, float eps, bf16_t* y, int64_t ldy,
              hipStream_t st, bool wbf16 = false);
// x = bf16(x + bf16(bf16(rmsnorm(y)) * g))  (bf16 residual stream, g bf16 [K])
void resid_gate(bf16_t* x, int64_t ldx, const bf16_t* y, int64_t ldy, int M, int K, const bf16_t* g, float eps, hipStream_t st);
// per-row, per-G-column int8 activations: s[m][g] = max(amax, 1e-6) / 127 (times the rounded 1/127), q = rint(x / s)
void quant_g(const bf16_t* x, int64_t ldx, int M, int K, int G, int8_t* q, int64_t ldq, float* s, hipStream_t st);
// out[m, n] = bf16(sum over groups g in order of fma(float(int32 dot_g), sx[m][g] * swt[g][n], acc)); swt = weight
// scales transposed to [K / G][N]. K % 64 == 0, G % 64 == 0.
void gemm_i8g(const int8_t* x, int64_t ldx, const float* sx, const int8_t* w, int64_t ldw, const float* swt, int M, int N, int K,
              int G, bf16_t* out, int64_t ldo, hipStream_t st);
// y[n][k] = bf16(q[n][k] * swt[k / G][n])
void dequant_i8g(const int8_t* w, int64_t ldw, const float* swt, int N, int K, int G, bf16_t* y, int64_t ldy, hipStream_t st);
void transpose_f32(const float* a, int R, int C, float* b, hipStream_t st);
// h = bf16(silu(gate) * up), rows [gate F | up F]
void swiglu(const bf16_t* gu, int64_t ld, int M, int F, bf16_t* h, int64_t ldh, hipStream_t st);
// per (token, head) of x[t * ts + h * hs + d] (D = 128): optional RMSNorm (nw, eps; output rounded to bf16, also written
// to raw), optional RoPE from fp32 tables cos / sin [rows][D / 2] (tab_ts = D / 2, or 0 for one row): axes 3 = video
// split-half per axis over widths (D/4, 3D/8, 3D/8), axes 1 = split-half over the first rw channels; products and sum
// in fp32 without contraction, rounded to bf16. Optional segment rotation by one bf16 row scos / ssin [D / 2] over
// the full width (each product and the sum rounded to bf16), then optional bf16 add (add + t * add_ts). y may be x.
struct HeadRope {
  const bf16_t* x = nullptr; int64_t ts = 0, hs = 0;
  int M = 0, H = 0, D = 128;
  const float* nw = nullptr; float eps = 1e-6f;
  const float* cos = nullptr; const float* sin = nullptr; int64_t tab_ts = 0;
  int axes = 3, rw = 0;
  const bf16_t* scos = nullptr; const bf16_t* ssin = nullptr;
  const bf16_t* add = nullptr; int64_t add_ts = 0;
  bf16_t* y = nullptr; int64_t yts = 0, yhs = 0;
  bf16_t* raw = nullptr; int64_t rts = 0, rhs = 0;
  bool wbf16 = false;  // Pro RMSNorm: the weight multiplies the bf16 normalised value
  bool fused = false;  // rotation as fma(x, cos, other * sin) (Pro Editing)
  bool f32norm = false;  // the normalised value stays fp32 into the rotation (Refiner)
};
void head_rope(const HeadRope& a, hipStream_t st);
// W4A8 (Pro): rows -> int8 [M][Kp] + fp32 row scales, x * inv_smooth (tok: gathered token rows, ex: per-row expert
// smoothing at inv + ex * Kp); the packed sign-magnitude int4 GEMM (dense: tiles null; grouped: ntiles {expert,
// first row, end row} and the per-expert strides wst / gst / cst of the weights, group scales and channel scales)
void quant_smooth(const bf16_t* x, int64_t ldx, int M, const int* tok, const int* ex, const float* inv, int K, int Kp, int8_t* q,
                  float* s, hipStream_t st);
void gemm_w4a8(const int8_t* q, const float* rs, int M, const uint8_t* w, const uint8_t* gs, const float* cs, int64_t wst, int64_t gst,
               int64_t cst, int N, int Kp, const int4* tiles, int ntiles, bf16_t* out, int64_t ldo, hipStream_t st);
void gelu(const bf16_t* x, int64_t ldx, int M, int N, bf16_t* y, int64_t ldy, hipStream_t st);
// sigmoid router: top k of sigmoid(logits) + bias, weights normalised over the chosen scores
void route(const float* logits, const float* bias, int M, int E, int k, float* wts, int* idx, hipStream_t st);
// out[t] = bf16(sum_s fma(v[rev[t, s]], w[t, s], acc)), v rows N wide
void moe_combine(const bf16_t* v, const int* rev, const float* wts, int M, int k, int N, bf16_t* out, int64_t ldo, hipStream_t st);
// x += v * dt (fp32; bf16_upd: the product rounded to bf16 first); round_bf16: x = float(bf16(x))
void euler(float* x, const float* v, int64_t n, float dt, bool bf16_upd, hipStream_t st);
void round_bf16(float* x, int64_t n, hipStream_t st);
// Refiner: y = bf16(rmsnorm(x) * mod[row]) (+ res), mod fp32 rows mod_ts apart, row 1 from token first1 on
void ref_affine(const bf16_t* x, int64_t ldx, int M, int K, const float* mod, int64_t mod_ts, int first1, const bf16_t* res, int64_t ldr,
                bf16_t* y, int64_t ldy, hipStream_t st);
// Refiner upscaler, fp32 channels last: conv weights [Cout][Cin][kt][3][3] -> wk [kt * 9 * Cin][Cout] (conv_wt), then
// y [T][H][W][Cout] = conv(x [T][H][W][Cin]) + bias with zero padding (kt / 2, 1, 1); GroupNorm (+ res, + SiLU; stats
// 2 * G floats); pixel shuffle 2x; y += bilinear 2x of x (align_corners false)
void conv_wt(const float* w, int Cout, int Cin, int kt, float* wk, hipStream_t st);
void conv_f32(const float* x, int T, int H, int W, int Cin, const float* wk, const float* bias, int Cout, int kt, float* y,
              hipStream_t st);
void group_norm_f32(const float* x, int64_t P, int C, int G, const float* w, const float* b, float eps, const float* res, bool silu,
                    float* stats, float* y, hipStream_t st);
void pixel_shuffle2(const float* x, int F, int H, int W, int C, float* y, hipStream_t st);
void bilinear2_add(const float* x, int F, int H, int W, int C, float* y, hipStream_t st);
// d[t * dts + h * dhs + i] = s[t * sts + h * shs + i]
void copy_heads(const bf16_t* s, int64_t sts, int64_t shs, int M, int H, int D, bf16_t* d, int64_t dts, int64_t dhs, hipStream_t st);
// audio front-ends. conv1d: fp32 channels-last rows (x [L][ldx], y [Lout][ldy]), weights per group [g][k * Cig + c][o]
// (Cig = Cin / groups, Cog = Cout / groups); round_bf16 rounds the result (bf16 modules), add accumulates into y
struct Conv1d {
  const float* x = nullptr;
  int64_t L = 0, ldx = 0;
  int Cin = 0;
  const float* w = nullptr;
  const float* b = nullptr;
  int Cout = 0, groups = 1, kw = 1, stride = 1, pad = 0, dil = 1;
  int64_t Lout = 0, ldy = 0;
  int round_bf16 = 0, add = 0;
  float* y = nullptr;
};
void conv1d(const Conv1d& a, hipStream_t st);
void snake(const float* x, int64_t L, int C, const float* alpha, float* y, hipStream_t st);
// GroupNorm(C groups of one channel) over time + affine (+ GELU), bf16-rounded results
void chan_norm(const float* x, int64_t L, int C, const float* w, const float* b, float eps, bool gelu, float* y, hipStream_t st);
void gelu_f32(float* x, int64_t n, hipStream_t st);  // bf16(gelu) in place
// T5Gemma: HF rotate-half RoPE in bf16 (each product and the sum rounded), cos / sin bf16 [M][D], rows x[t * ts + h * D]
void rope_hf(bf16_t* x, int64_t ts, int M, int H, int D, const bf16_t* cos, const bf16_t* sin, hipStream_t st);
// h = bf16(bf16(gelu_tanh(gate)) * up), rows [gate F | up F]
void gelu_tanh_mul(const bf16_t* gu, int64_t ld, int M, int F, bf16_t* h, int64_t ldh, hipStream_t st);
// Refiner window (vidu_ref.hip): x = 0.5 * x + 0.5 * nz before the forward, x -= 0.5 * v after it
void ref_mix(float* x, const float* nz, int64_t n, hipStream_t st);
void ref_step(float* x, const float* v, int64_t n, hipStream_t st);
}  // namespace vidu

// ---- Gated DeltaNet (Qwen3.5 linear attention), recurrent form with fp32 state ----
struct DeltaArgs {
  const bf16_t* mixed = nullptr; int64_t ldm = 0;  // [M, 2*nk*dk + nv*dv] in_proj_qkv output
  const bf16_t* ab = nullptr; int64_t ldab = 0;    // [M, 2*nv]: in_proj_a then in_proj_b
  const bf16_t* z = nullptr; int64_t ldz = 0;      // [M, nv*dv] in_proj_z
  const float* conv_w = nullptr;                // [C][4]
  float* conv_state = nullptr;                  // [3][C], rows before this chunk (in/out)
  const float* A_log = nullptr; const float* dt_bias = nullptr;  // [nv]
  const float* A = nullptr;                     // [nv] -exp(A_log) given as is (GGUF ssm_a); replaces A_log
  // value head h reads key head h % nk (llama.cpp's GGUF order of the value heads, "tiled") instead of h / (nv / nk)
  bool v_tiled = false;
  const float* norm_w = nullptr;                // [dv]
  float* state = nullptr;                       // [nv][dk][dv] (in/out)
  float* q = nullptr; float* k = nullptr; float* v = nullptr;    // scratch [M, nk*dk] x2, [M, nv*dv]
  float* qk = nullptr;                          // scratch [M, nk]
  float* gates = nullptr;                       // scratch [M, nv, 2]
  float* o = nullptr;                           // scratch [M, nv*dv]
  // scratch of delta_pre_bytes(M, nv) (chunked path): per 16-token chunk and value head the intra-chunk matrices of a
  // chunk-parallel pre-pass (same bits as computing them in the sequential chunk loop); nullptr: computed in the loop
  float* pre = nullptr;
  bf16_t* out = nullptr; int64_t ldo = 0;          // [M, nv*dv] gated-normed output
  int M = 0, nk = 0, nv = 0, dk = 0, dv = 0;
  float eps = 1e-6f;
  bool gate_sigmoid = false;                    // output gate sigmoid(z) instead of silu(z) (Qwen4)
  bool chunked = false;                         // chunked (WY) recurrence for long M (fp32; LLM engine)
  int chunk_impl = 1;                           // chunked path: 0 reference VALU kernel, 1 same arithmetic through DPP (default),
                                                // 2 opt-in: products on the WMMA with fp16 operands (changes rounding)
  int prep_impl = -1;                           // conv / norm / gates: -1 by M (default), 0 split kernel, 1 row kernel (same bits)
};
void delta_rule(const DeltaArgs& a, hipStream_t st);
constexpr int kDeltaPreF = 576;   // floats per chunk and value head: T by column, P by row (16 x 16 each), 4 x 16 gate values
inline size_t delta_pre_bytes(int64_t M, int nv) { return (size_t)(M / 16) * nv * kDeltaPreF * 4; }

// ---- GLU on separate (hidden, gate) rows or on [16 gate | 16 hidden] interleaved rows ----
void glu_split(const bf16_t* hid, int64_t ldh, const bf16_t* gate, int64_t ldg, bf16_t* y, int64_t ldy, int M, int F, Glu kind,
               hipStream_t st);
void glu_interleaved(const bf16_t* x, int M, int F, bf16_t* y, Glu kind, hipStream_t st);

// ---- GroupNorm (+ optional SiLU) over NHWC bf16 with channel padding Cp; scratch of group_norm_scratch bytes ----
void group_norm(const bf16_t* x, int64_t P, int C, int Cp, int G, const float* w, const float* b, float eps, bool silu_act,
                bf16_t* y, float* scratch, hipStream_t st);
size_t group_norm_scratch(int64_t P, int C);
// y = softmax(scale * x + bias[col]) per row (fp32 in, bf16 out); bias may be null
void softmax_bias_rows(const float* x, int M, int N, int64_t ld, float scale, const float* bias, bf16_t* y, int64_t ldy,
                       hipStream_t st);

// ---- VAE helpers (NHWC bf16, channel padding Cp) ----
void vae_norm(const bf16_t* x, int P, int C, int Cp, const float* gamma, bool silu_act, bf16_t* y, hipStream_t st);
// Wan2.2 video VAE (wan_vae.hip). Frames [P][Cp] bf16. vae_stack: out[t][p][dt * Cp + c] = src[t * stride + dt][p][c]
// for dt < taps (the frames a causal temporal kernel meets, as the channels of one 2D convolution)
struct VaeStack {
  const bf16_t* src[12];
  int T = 0, stride = 1, taps = 3;
  int64_t P = 0;
  int Cp = 0;
  bf16_t* out = nullptr;
};
void vae_stack(const VaeStack& a, hipStream_t st);
// AvgDown3D / DupUp3D over T frames [T][H][W][Cp] (avgdown: zero frames in front to a multiple of ft; dupup: the
// first `drop` output frames left out)
void vae_avgdown_t(const bf16_t* x, int T, int H, int W, int Cin, int Cinp, int Cout, int Coutp, int ft, int fs, bf16_t* y,
                   hipStream_t st);
void vae_dupup_t(const bf16_t* x, int T, int H, int W, int Cin, int Cinp, int Cout, int Coutp, int ft, int fs, int drop,
                 bf16_t* y, hipStream_t st);
void vae_avgdown(const bf16_t* x, int H, int W, int Cin, int Cinp, int Cout, int Coutp, int ft, int fs, bf16_t* y,
                 hipStream_t st);
void vae_dupup(const bf16_t* x, int H, int W, int Cin, int Cinp, int Cout, int Coutp, int ft, int fs, bf16_t* y,
               hipStream_t st);
// VAE mid-block attention, one head of dim D (384 / 512) over all P pixels, scores kept on chip (arch/vae_flash.hip).
// q / k rows at stride ldqk, V^T rows (keys contiguous) at stride ldv, out [P, D] at stride ldo. Rounds differently
// from the GEMM + softmax_rows path: opt-in only (KORAT_VAE_FLASH=1). Plan (runtime/sched/attn.h vae_flash_plan): sq =
// shared-Q layout (each wave holds half of its query block's Q dims, S^T partials of a wave pair summed through LDS;
// rounds differently from sq = false), nqb = 16-query blocks per workgroup (any nqb of a layout gives the same bits).
// Instantiated: sq = false: D 384 x nqb 8, D 512 x 4; sq = true: D 384 / 512 x nqb 4 / 8.
struct VaeFlashPlan {
  bool sq = true;
  int nqb = 8;
};
bool vae_flash_ok(int D);
bool vae_flash_plan_ok(int D, const VaeFlashPlan& p);
void vae_flash_attn(const bf16_t* q, const bf16_t* k, int64_t ldqk, const bf16_t* vt, int64_t ldv, int P, int D, float scale,
                    bf16_t* o, int64_t ldo, const VaeFlashPlan& plan, hipStream_t st);

// ---- elementwise ----
void add_bf16(const bf16_t* a, const bf16_t* b, bf16_t* y, int64_t n, hipStream_t st);
void softmax_rows(const float* x, int M, int N, int64_t ld, float scale, bf16_t* y, int64_t ldy, hipStream_t st);
void transpose_bf16(const bf16_t* x, int R, int C, int64_t ldx, bf16_t* y, int64_t ldy, hipStream_t st);
void f32_to_bf16(const float* x, bf16_t* y, int64_t n, hipStream_t st);
void bf16_to_f16(const bf16_t* x, uint16_t* y, int64_t n, hipStream_t st);  // saturating
void bf16_to_f32(const bf16_t* x, float* y, int64_t n, hipStream_t st);
void scatter_add_rows(const float* x, int64_t ldx, const int* idx, int rows, float* y, int64_t ldy, int K, hipStream_t st);
void scatter_rows(const float* x, int64_t ldx, const int* idx, int rows, float* y, int64_t ldy, int K, hipStream_t st);
void axpby(const float* x, float a, float* y, float b, int64_t n, hipStream_t st);
// step cache decision (models/step_cache.cpp): r = x - r over n floats, and per-block partial sums |r - prev| ->
// part[0, nb), |prev| -> part[nb, 2 nb) (prev bf16 or null)
void cache_diff(const float* x, float* r, const bf16_t* prev, int64_t n, float* part, int nb, hipStream_t st);
// per-request LoRA strengths on a runtime branch's low-rank activations lx [M, R] (bf16, row stride R):
// lx[m, r] *= seg_scale[row_seg[row0 + m] * nslots + rank_slot[r]]; rank_slot[r] = -1 zeroes the column
void lora_scale(bf16_t* lx, int M, int R, int64_t row0, const int* row_seg, const int* rank_slot, const float* seg_scale,
                int nslots, hipStream_t st);
// ---- fp32 helpers (MiniMax H3 input projections / output heads) ----
// out[m, n] = (accumulate ? out[m, n] : 0) + sum_k x[m, k] w[n, k] + bias[n]   (all fp32; simple tiled kernel)
void gemm_f32(const float* x, int64_t ldx, const float* w, int64_t ldw, const float* bias, float* out, int64_t ldo, int M, int N, int K,
              bool accumulate, hipStream_t st);
// y = RMSNorm(x) * a[k] + b[k] on fp32 rows (b may be null)
void rmsnorm_ab_f32(const float* x, int64_t ldx, int M, int K, const float* a, const float* b, float eps, float* y, int64_t ldy,
                    hipStream_t st);
// Ideogram 4.6 sandwich norm: x[m, k] += g[k] * y[m, k] * rsqrt(mean_k(y[m, :]^2) + eps) (fp32 rows; g = tanh(gate) *
// the post-norm weight, folded per timestep)
void resid_rms_gate(float* x, int64_t ldx, const float* y, int64_t ldy, int M, int K, const float* g, float eps, hipStream_t st);
// text-encoder taps [rows][T][H] -> [rows][H * T] with the tap index fastest (Ideogram's feature layout h * T + t),
// rounded to bf16 when asked (the official hidden states are bf16)
void taps_interleave(const float* src, int rows, int T, int H, float* dst, bool round_bf16, hipStream_t st);
// rows of [16 gate | 16 up] groups (2F wide) -> silu(gate) * up  [M, F]
void swiglu_interleaved(const bf16_t* x, int M, int F, bf16_t* y, hipStream_t st);
// Krea 2 text fusion: y[r, d] = sum_j w[j] x[(r * J + j) * D + d]  (fp32 in / out, J <= 64)
void layer_mix(const float* x, int R, int J, int D, const float* w, float* y, hipStream_t st);
// y[r, c] = bf16(x[r, c]) as fp32 (keeps a reference's bf16 rounding of an fp32 stream)
void round_bf16_f32(float* x, int64_t n, hipStream_t st);
// x[m, n] += v[n] for m < M (fp32 rows, row stride ldx)
void add_row_vec(float* x, int64_t ldx, int M, int N, const float* v, hipStream_t st);
// Kandinsky ImageSR tile pipeline (krea.hip; bit-identical to the former host loops, see there)
void ksr_prep(const float* src, int Wp, int top, int left, int tile, const int* yi, const float* yw, const int* xi,
              const float* xw, bf16_t* out, hipStream_t st);
void ksr_lat(const bf16_t* m, int Cp, int64_t px, int zc, float sf, float* z, hipStream_t st);
void ksr_x0(const float* z, const float* v, int64_t px, int zc, float t, float sf, int Cp, bf16_t* out, hipStream_t st);
void ksr_blend(const bf16_t* o, int Cp, int tile, const float* wy, const float* wx, int oy, int ox, int OW, float* acc,
               float* wsum, hipStream_t st);
void ksr_final(const float* acc, const float* wsum, int OW, int FW, int FH, uint8_t* out, hipStream_t st);
void ksr_patchify(const float* l, int h, int w, bf16_t* tb, hipStream_t st);
void ksr_unpatchify(const float* hv, int h, int w, float* v, hipStream_t st);

// ---- MiniMax H3 audio VAE decoder (BigVGAN; fp32, activations channel-major [B][C][L]) ----
// 1D convolution as an implicit GEMM, for n in [0, N):
//   y[b][co][n*ostride + out_off] = bias[co] + sum_{j<taps, ci<Cin} w[co][j*Cin + ci] * x[b][ci][n + in_off + j*dil]
//   (+ resid at the same index; resid may alias y). x rows have stride Lin and read as zero outside [0, Lin).
// Weights are tap-major [Cout][taps][Cin]; Cin must be a multiple of 8. Batch strides xbs / ybs, y row stride ldy.
struct H3AConv {
  const float* x = nullptr; int64_t xbs = 0; int Lin = 0, Cin = 0;
  const float* w = nullptr; const float* bias = nullptr; int Cout = 0, taps = 1, dil = 1, in_off = 0;
  float* y = nullptr; int64_t ybs = 0, ldy = 0; int N = 0, ostride = 1, out_off = 0;
  const float* resid = nullptr;
  int B = 1;
};
void h3a_conv(const H3AConv& p, hipStream_t st);
struct H3AFilter { float up[12], down[12]; };
// BigVGAN Activation1d (2x Kaiser upsample, replicate pad -> SnakeBeta -> 2x low-pass downsample); x, y [B][C][L].
// ab = [exp(alpha) (C) | 1 / (exp(beta) + 1e-9) (C)]
void h3a_act(const float* x, float* y, int B, int C, int L, const float* ab, const H3AFilter& f, hipStream_t st);
// s = (s + r) / div
void h3a_acc(float* s, const float* r, int64_t n, float div, hipStream_t st);
// conv_post (Cout 1, no bias, zero 'same' padding) + clamp(-1, 1) -> interleaved out[t][b]
void h3a_post(const float* x, int B, int C, int L, const float* w, int k, float* out, hipStream_t st);

}  // namespace kern
