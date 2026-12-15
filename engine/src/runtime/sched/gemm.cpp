#include "runtime/sched/gemm.h"
#include <algorithm>
#include <cstdlib>
#include <cstring>
#include "arch/llm_kernels.h"

namespace korat::sched {

using device::gpu;
using kern::DT;

bool gemm_big(int M, int N) {
  // 128 x 256 / 256 x 128 tiles (least L2 traffic and energy per MAC, which matters under the power cap) from
  // M >= big_m, N >= 2048. 9070 XT: big_m = 1024, where the 128 x 256 grid at N = 2048 is 64 tiles, one per CU.
  // Every RDNA4 part keeps 1024: on the 9070 XT at pinned clocks, emulating 28 / 24 / 16 WGPs (KORAT_EMU_GPU, mclk
  // lowered with the bus width), big_m scaled with the WGP count (896 / 768 / 512, same tiles per WGP) was 0 / 0.7 /
  // 0.4% slower over 120 LLM-prefill and DiT GEMMs (i8 / i8, bf16 / i8, bf16 / bf16, M 256-2048); fewer WGPs gain less
  // from the big tiles, not sooner (kforge ledger 2026-12-12-rdna4-gemm-tile-crossover). Other GPUs (unmeasured):
  // big_m follows the WGP count.
  int big_m = 1024;
  if (!measured() && !device::rdna4()) big_m = std::max(128, (int)((1024 * (gpu().wgps / 32.0) + 127) / 128) * 128);
  return M >= big_m && N >= 2048;
}

bool gemm_use_sb(int64_t k_bytes, int x_bits) {
  static const int env = getenv("KORAT_GEMM_SB") ? atoi(getenv("KORAT_GEMM_SB")) : -1;
  if (env >= 0) return env != 0;
  // single-LDS-buffer K loop (k_gemm SB): at most 240 VGPRs, so three 8-wave workgroups (6 waves per SIMD) fit on a WGP
  // instead of two; the extra resident waves hide the per-tile prologue / epilogue (+1-4% at the power cap). It needs
  // 6 x 240 VGPRs per SIMD lane and three workgroups' LDS per WGP: every RDNA4 WGP has 1536 and 128 KiB.
  if (!device::rdna4()) return false;
  // ... for activation rows of up to 6144 bytes (16-bit) / 8448 (8-bit and narrower) on the 9070 XT: longer rows widen
  // the cache working set of the 1.5x resident tiles (bf16 K = 12288: -10%). Elsewhere the limits shrink with the L2
  // per WGP, rounded down to 256 bytes.
  int64_t row16 = 6144, row8 = 8448;
  if (!measured()) {
    const double r = l2_share();
    row16 = (int64_t)(row16 * r) / 256 * 256;
    row8 = (int64_t)(row8 * r) / 256 * 256;
  }
  return k_bytes <= row16 || (x_bits <= 8 && k_bytes <= row8);
}

int gemm_group() { return 8; }  // every GPU (measured on the 9070 XT)

namespace {
int g_asm_override = -1;
}

bool gemm_use_asm() {
  if (g_asm_override >= 0) return g_asm_override != 0;
  static const int env = getenv("KORAT_GEMM_ASM") ? atoi(getenv("KORAT_GEMM_ASM")) : -1;
  if (env >= 0) return env != 0;
  // the hand-scheduled K loop (arch/gen_gemm_kloop.py) is gfx12 code: no VALU in the loop, batched waits, the double
  // buffer's global loads four K tiles ahead. 12-10, 9070 XT, pinned clocks, Krea 2 / ImageSR shapes: -2..-7% cycles
  // (single buffer), -3..-12% (double buffer; long K rows gain most: Krea down K 16384 int8 -10.7%, bf16 -12.4%)
  return device::rdna4();
}
void gemm_set_asm_override(int v) { g_asm_override = v; }

GemmPlan gemm_plan(const GemmShape& s) {
  GemmPlan p;
  // 128 x 256 tiles, except 128 x 128 for 4-bit GLU, whose short K loop leaves the GLU epilogue a share that smaller
  // tiles overlap better
  const bool wide = !(s.glu && s.x_bits == 4);
  // bf16 activations on int8 weights: the int8 -> bf16 widening (2.5 VALU ops per weight, twice the fp16 path; every
  // VALU op in the K loop costs WMMA issue) is done once per weight tile, so 256-row activation tiles halve it per
  // WMMA, which outweighs the 128 x 256 tile's lower L2 traffic (Qwen-Image / MOSS-Image / H3 blocks 2-3% faster);
  // not with MOSS's situ GLU, whose heavier epilogue prefers the wide tile. 4-bit weights spread their widening over
  // too few threads in that tile (-20%).
  const bool tall = s.bf16_x_i8_w && !s.glu_situ;
  if (s.M <= 16) p.cfg = 4;
  else if (s.M <= 128 || s.N <= 128) p.cfg = 3;  // narrow outputs (LoRA down, N = rank): twice the tiles of cfg 0
  else if (s.K <= 256) p.cfg = 0;                 // short K (LoRA up, K = rank): output-bound, 128x256 tiles 2x slower
  // 8-bit activations on 8-bit weights and the tall bf16 x int8 case take the big tiles from half gemm_big's rows (512
  // on the 9070 XT): LLM prefill chunks (Qwen3.5-9B N 4096-24576, K 4096-12288, kforge graph harness) at 512-768 rows
  // are 2-7% (128 x 256) / 5-10% (256 x 128) faster than with 128 x 128 tiles; at 256 rows only the N >= 12288 ones
  // gain, so not there. Same K order in every tile shape: results unchanged.
  else if (gemm_big(s.M, s.N) || (((s.x_bits == 8 && s.w_bits == 8) || tall) && gemm_big(2 * s.M, s.N)))
    p.cfg = tall ? 2 : (wide ? 1 : 0);
  else p.cfg = 0;
  p.sb = gemm_use_sb((int64_t)s.K * s.x_bits / 8, s.x_bits);
  p.group = gemm_group();
  p.as = gemm_use_asm();
  return p;
}

int conv_plan(int Cout, bool resid, int taps, int stride) {
  // measured on the VAE shapes (test_kernels convx time): the single-buffer K loop wins at every K here (where the
  // GPU has it); 128 x 128 tiles for 1x1 / stride-2 convs into <= 128 channels (short K or fewer pixels: more tiles in
  // flight)
  const bool sb = device::rdna4();
  if (Cout <= 16 && !resid) return 6;
  if (Cout <= 32 && !resid) return 5;
  if (Cout <= 128 && (taps == 1 || stride == 2)) return 7;
  // multiples of 96 that are not of 128 (Qwen-Image / Wan VAE 96 / 192 channels): 192 x 96 tiles, no empty columns
  // (12-09 pinned cycles vs 256 x 128 with the empty columns skipped: 96 ch -8.4%, 192 ch -3.1%; vs padded tiles
  // -18.8 / -16.0%)
  if (sb && Cout % 128 && Cout % 96 == 0) return 8;
  // 128 x 256 only when the channels fill whole 256-column tiles: a ragged last tile costs no WMMAs for its empty
  // columns in 256 x 128 (arch/gemm.hip RN: they fall on the second wave of every SIMD), but in 128 x 256 they leave
  // two SIMDs half idle (12-09, see arch/gemm.hip conv_gemm)
  const bool wide = Cout % 256 == 0;
  return wide ? (sb ? 2 : 1) : (sb ? 4 : 3);
}

namespace {

int g_cfg_override = -1, g_group_override = -1, g_conv_override = -1;

int group_now() { return g_group_override > 0 ? g_group_override : gemm_group(); }

GemmShape shape_of(const kern::GemmA& a, bool glu, bool situ) {
  GemmShape s;
  s.M = a.M; s.N = a.N; s.K = a.K;
  s.x_bits = kern::dt_bits(a.xt);
  s.w_bits = kern::dt_bits(a.wt);
  s.bf16_x_i8_w = a.xt == DT::BF16 && a.wt == DT::I8;
  s.glu = glu;
  s.glu_situ = glu && situ;
  return s;
}

}  // namespace

GemmPlan gemm_tile(const kern::GemmA& a, const kern::GemmOut& o) {
  GemmPlan p;
  if (kern::gemm_post_fused(a, o)) {  // the fused post epilogue's two tile shapes (no cfg override)
    const int xb = kern::dt_bits(a.xt);
    p.cfg = gemm_big(a.M, a.N) ? 1 : 0;
    p.sb = gemm_use_sb((int64_t)a.K * xb / 8, xb);
    p.as = gemm_use_asm();
  } else {
    p = gemm_plan(shape_of(a, false, false));
    if (g_cfg_override >= 0) p.cfg = g_cfg_override;
  }
  p.group = group_now();
  return p;
}

GemmPlan glu_tile(const kern::GemmA& a, kern::Glu kind) {
  GemmPlan p = gemm_plan(shape_of(a, true, kind == kern::Glu::Situ));
  if (g_cfg_override >= 0) p.cfg = g_cfg_override;
  p.group = group_now();
  return p;
}

GemmPlan qkv_tile() {
  GemmPlan p;
  p.group = group_now();
  p.as = gemm_use_asm();
  return p;
}

GemmPlan conv_tile(const kern::ConvParams& c) {
  GemmPlan p;
  p.cfg = g_conv_override >= 0 ? g_conv_override : conv_plan(c.Cout, c.resid != nullptr, c.kh * c.kw, c.stride);
  p.group = gemm_group();
  // the asm K loop of the single-buffer conv tiles (arch/gen_gemm_kloop.py cv variants: X offsets recomputed at tap
  // boundaries only); KORAT_CONV_ASM=0/1 overrides, else as the GEMMs' (KORAT_GEMM_ASM) from 128 input channels: the
  // tap step comes every Cin / 32 K tiles and below 4 it eats the gain (12-11 pinned, test_kernels convx time:
  // 1024^2 96 -> 96 +2.0%, 32 -> 128 +0.3%; 128-512 channels -7..-14%)
  static const int env = getenv("KORAT_CONV_ASM") ? atoi(getenv("KORAT_CONV_ASM")) : -1;
  p.as = env >= 0 ? env != 0 : gemm_use_asm() && c.Cin >= 128;
  return p;
}

bool conv_ref() {
  static const bool old = getenv("KORAT_CONV") && !strcmp(getenv("KORAT_CONV"), "old");
  return old;
}

void gemm_set_override(int cfg, int group) { g_cfg_override = cfg; g_group_override = group; }
void conv2d_set_override(int cfg) { g_conv_override = cfg; }

int gg_dense_min() {
  // 9070 XT (12-08): the crossover of the models measured lies at 400-512 rows (Qwen3-VL 4B IQ4_XS ~400, 27B IQ3_S mix
  // 450-512, H3 Q3_K_M below 409). It is a ratio of dequantisation bandwidth to GEMM throughput, which RDNA4 cards
  // scale together with their WGP count, so the same rows elsewhere (untested); each model measures its own at load.
  return 448;
}

bool lin_skinny(int x_bits, int M) {
  // The general GEMM's small-M tiles leave too few waves in flight to stream the weights. With 16-bit activations the
  // skinny kernel (one 16-row B tile) beats the GEMV's 8-row template from 5 rows: kforge graph gemv cases (Qwen3.5-9B /
  // 3.8-27B / Qwen4-35B-A3B shapes) at 5 and 8 rows, skinny / GEMV time geomean 0.79-0.95, worst 1.09 (4 rows: a wash,
  // worst 1.13); Qwen3.5-9B W8A16 decode step b5 / b6 / b8 19.21 / 19.54 / 20.23 -> 18.93 / 19.14 / 19.67 ms. 8-bit
  // activations from 9 rows: alone the skinny kernel is faster there too (geomean 0.80-0.88), but the fp8 W8A8 step
  // gets ~1% slower at b5 / b6 (18.79 -> 18.97, 18.97 -> 19.18 ms) and is even at b8.
  static const int mx = getenv("KORAT_SKINNY_MAX") ? atoi(getenv("KORAT_SKINNY_MAX")) : kern::kSkinnyMaxM;
  return M > (x_bits == 8 ? 8 : 4) && M <= mx;
}

int skinny_shape(kern::DT xt, kern::DT wt, int M, int N, int K) {
  // Every shape gives the same bits (speed only). Grids under one block per WGP split the rows (more blocks, each with
  // a part of the activation rows); large grids of same-type operands take 64 weight rows a block (each activation row
  // read from L2 half as often; with 16-bit x and 8 / 4-bit weights the widening registers make it slower).
  // benchmark/graph gemv cases (Qwen3.5-9B / 3.8-27B / Qwen4-35B-A3B shapes, 89 per row count), 9070 XT, 2026-12-15,
  // time / shape 0 at 64 rows:
  // 32 blocks (35B shared.gate_up) shape 2: 0.75-0.84 (bf16 x int4 w 0.99, shape 1 0.89); 64 blocks (35B
  // gdn.out_proj) shape 1: 0.88-0.96 (bf16 x int8 w 1.04); shape 3 on same-type pairs from 64 blocks of 64 rows and
  // 4 KiB rows: 0.93-0.99 (27B mlp.gate_up bf16 0.93, 9B mlp.down int8 0.94; worst 27B gdn.out_proj 1.03), 8-bit rows
  // of 2 KiB 1.06-1.08 (kept out). 17-32 rows: 16-row blocks on 32 blocks 0.92-0.97 (bf16 x int4 w 1.09), nothing else
  // gains there (64 columns a block 1.00-1.33, 16-row blocks on larger grids 0.94-1.51); 5-16 rows: neither (1.02-1.06)
  static const int env = getenv("KORAT_SKINNY_SHAPE") ? atoi(getenv("KORAT_SKINNY_SHAPE")) : -1;
  if (env >= 0) return env;
  const int w = measured() ? 32 : gpu().wgps, blk = N / 32;
  if (M <= 16) return 0;
  if (M <= 32) return blk <= w && !(xt == DT::BF16 && wt == DT::I4) ? 1 : 0;
  if (blk <= w) return xt == DT::BF16 && wt == DT::I4 ? 1 : 2;
  if (blk <= 2 * w) return xt == DT::BF16 && wt == DT::I8 ? 0 : 1;
  const bool same = xt == wt && (xt == DT::BF16 || xt == DT::I8 || xt == DT::FP8);
  if (same && N % 64 == 0 && N / 64 >= 2 * w && (int64_t)K * kern::dt_bits(xt) / 8 >= 4096) return 3;
  return 0;
}

}  // namespace korat::sched
