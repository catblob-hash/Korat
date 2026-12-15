// Fused dequantising GEMV / GEMM over GGUF (ggml) block-quantised weights. The weight formats and their exact
// decoding are in arch/gguf_dec.h; the file side in core/gguf.h.
//
// A linear is a stack of parts (rows [n0, n0 + n) of the output), each in its own ggml type: GGUF files mix types
// per tensor (e.g. ffn_gate IQ3_S with ffn_up IQ4_XS), and a fused projection (q|k|v, gate|up) keeps its parts.
// The activation is one of the device-native widths, the stage's precision choice:
//   BF16 / F16: 16-bit rows. GEMM: weights decoded to the compute type (ggml's fp32 value rounded to nearest even)
//               and multiplied by WMMA, as kern::gemm on the dequantised weights. GEMV (M <= kGemvMax rows): ggml's
//               weight values themselves (integer codes times the activations by dot2 in fp32, then d * sum +
//               m * sum(x) per 16 columns), accumulated in fp32.
//   I8 / I4:    one scale per 32 columns of each row (kern::QuantArgs::qblk), codes in int8 (I4: values -7..7),
//               integer dot products of weight codes and activation codes per 16-column half (WMMA iu8 / sdot4)
//               rescaled in fp32: sum_h dx * d_h * sum(code * xcode) + m_h * xh_h.
// Output modes: GemmOut StoreBF16 / StoreF32 / AddBF16 / AddF32 / ResidGateF32 (+ post, kern::gemm's rounding) with
// bias and activation; GLU (glu()). epilogue() / glu_f32() finish fp32 sums computed elsewhere (GGUF GEMM StoreF32
// plus a LoRA tail) with the same epilogues.
#pragma once
#include "arch/kernels.h"

namespace kern::gg {

constexpr int kMaxParts = 4;
constexpr int kGemvMax = 8;  // rows of the activation up to which the GEMV runs
// From more rows 16-bit activations take the fused GEMM below a threshold of rows and the throughput path (dequant16
// + the dense GEMM, bit-identical to the fused GEMM) from it; the threshold is the model's own, measured on the GPU at
// load (models/layers.h GgTune).

struct Part {
  const uint8_t* w = nullptr;  // row 0 of the part; rows rb bytes apart (16-byte aligned)
  int64_t rb = 0;
  int type = 0;                // ggml type (gguf::Type)
  int n0 = 0, n = 0;           // output rows of the part in the stacked linear
};

struct GAct {
  const void* x = nullptr;  // bf16 / fp16 rows, or int8 codes (I8 / I4)
  int64_t ldx = 0;             // elements (a multiple of 32)
  DT xt = DT::BF16;
  const float* xs = nullptr;  // I8 / I4: scale per 32 columns [M][ldx / 32]
  const float* xh = nullptr;  // I8 / I4: scale * sum of the codes per 16 columns [M][ldx / 16]
  int M = 0, K = 0;
};

bool supported(int type);  // decodable block-quantised type
bool act_ok(DT xt);        // BF16, F16, I8, I4

// out[m, n0 + i] for every part (o.out addresses column 0 of the stacked output)
void gemm(const Part* parts, int np, const GAct& a, const GemmOut& o, hipStream_t st);
// GLU over stacked [gate; up] parts (F rows each): out[m, j] = act(gate_j) * up_j (Silu) / situ(gate_j, up_j), bf16 or
// fp16. scratch: M * F floats (the gate values).
void glu(const Part* parts, int np, int F, const GAct& a, void* out, int64_t ldo, bool out_f16, Glu kind, float* scratch,
         hipStream_t st);

// the epilogue of gemm() (bias, activation, output mode o) on fp32 sums acc [M][lda] (N columns)
void epilogue(const float* acc, int64_t lda, int M, int N, const GemmOut& o, hipStream_t st);
// GLU of fp32 sums acc [M][lda] = [gate (F) | up (F)]: out[m, j] as glu()
void glu_f32(const float* acc, int64_t lda, int M, int F, void* out, int64_t ldo, bool out_f16, Glu kind, hipStream_t st);

// rows of a part dequantised to fp32 out [n][K] (load-time fallbacks, tests)
void dequant(const Part& p, int K, float* out, hipStream_t st);
// The throughput path (from the model's threshold of activation rows): the stacked parts dequantised to bf16 / fp16 rows of out
// (ldo elements apart, 16-byte aligned), each value ggml's fp32 value rounded to nearest even as the fused GEMM
// rounds it, for the dense GEMM. glu: the rows of [gate (N/2); up (N/2)] go to the dense SwiGLU's [16 gate | 16 up]
// groups.
void dequant16(const Part* parts, int np, int K, void* out, int64_t ldo, bool f16, bool glu, int N, hipStream_t st);
// acc [M][lda] fp32 sums += the runtime LoRA tail lx [M][ldx] x lw [N][ldw]^T over lr columns, accumulated as
// kern::gemm's LT tail continues its K loop (bit for bit)
void lora_acc(float* acc, int64_t lda, const bf16_t* lx, int64_t ldx, const bf16_t* lw, int64_t ldw, int M, int N, int lr,
              hipStream_t st);
// q / k of a [q | k | v ...] projection y [M][ldy] (bf16, bias included) normalised, rotated and stored as
// kern::gemm_qkv's fused epilogue does it, bit for bit (e's q / k / cs / scales address row 0 of these M rows)
void qkv_epi16(const bf16_t* y, int64_t ldy, int M, const QKVEpi& e, hipStream_t st);
// N rows of rb bytes from [gate; up] order into the [16 gate | 16 up] order (the low-rank weights of a LoRA branch)
void glu_rows(const void* src, int64_t lds, void* dst, int64_t ldd, int N, int rb, hipStream_t st);

}  // namespace kern::gg
