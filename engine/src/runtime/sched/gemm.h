// Runtime layer, sched: plans of the linears and convolutions every block runs (arch/gemm.hip, arch/gguf.hip,
// arch/llm_skinny.hip). Tile shape, residency and raster order are kind (a) (common.h: bit-identical, may branch on
// the GPU); which kernel an LLM linear takes by its rows is kind (b) (changes rounding, the same on every GPU).
#pragma once
#include "arch/kernels.h"
#include "runtime/sched/common.h"

namespace korat::sched {

using kern::GemmPlan;

// ---- WMMA GEMM (arch/gemm.hip): kind (a) ----
// what the tile choice depends on
struct GemmShape {
  int M = 0, N = 0, K = 0;
  int x_bits = 16;            // activation (compute type) bits: 16, 8 or 4
  int w_bits = 16;            // weight bits as stored
  bool bf16_x_i8_w = false;   // bf16 activations on int8 weights (widening once per weight tile)
  bool glu = false;           // paired gate / up epilogue
  bool glu_situ = false;      // ... with MOSS-Image's situ activation (heavier epilogue)
};
// tile configuration and single-LDS-buffer K loop (cfg numbered as kern::GemmPlan; group = gemm_group())
GemmPlan gemm_plan(const GemmShape& s);
// 128 x 256 / 256 x 128 tiles for an M x N output
bool gemm_big(int M, int N);
// single-LDS-buffer K loop for activation rows of k_bytes bytes (KORAT_GEMM_SB=0 / 1 forces it off / on)
bool gemm_use_sb(int64_t k_bytes, int x_bits);
// raster group: M tiles per column of N tiles (weight tiles reused from L2)
int gemm_group();
// hand-scheduled K loop where a call has one (kern::GemmPlan::as; KORAT_GEMM_ASM=0 / 1 forces it off / on)
bool gemm_use_asm();
// implicit-GEMM convolution tile configuration, numbered as kern::conv_gemm: 1 = 128 x 256, 2 = 128 x 256 single
// buffer, 3 = 256 x 128, 4 = 256 x 128 single buffer, 5 = 256 x 32, 6 = 256 x 16, 7 = 128 x 128, 8 = 192 x 96
int conv_plan(int Cout, bool resid, int taps, int stride);

// the plans of arch's entry points, testing overrides applied
GemmPlan gemm_tile(const kern::GemmA& a, const kern::GemmOut& o);  // kern::gemm (the fused post path included)
GemmPlan glu_tile(const kern::GemmA& a, kern::Glu kind);           // kern::gemm_glu
GemmPlan qkv_tile();                                               // kern::gemm_qkv (fixed tile: the raster group)
GemmPlan conv_tile(const kern::ConvParams& p);                     // kern::conv_gemm
// KORAT_CONV=old: convolutions on the original direct kernel (kern::conv2d_ref, same bits; A/B only)
bool conv_ref();
// testing overrides (test_kernels, kforge graph sweeps): GEMM tile cfg (-1: the plan's) and raster group (<= 0: the
// plan's) of gemm / gemm_glu / gemm_qkv; convolution tile cfg (-1: the plan's)
void gemm_set_override(int cfg, int group);
// asm K loop: -1 = the plan's (gemm_use_asm), 0 = off, 1 = on
void gemm_set_asm_override(int v);
void conv2d_set_override(int cfg);

// ---- GGUF block-quantised linears (arch/gguf.hip, models/layers.cpp): kind (a) ----
// activation rows from which a 16-bit call takes the throughput path (dequant16 + dense GEMM) instead of the fused
// GGUF GEMM, for a model whose own threshold was not measured at load (gg_calibrate: no resident block to time).
// The two paths give the same bits.
int gg_dense_min();

// ---- LLM linears (llm/model.cpp): kind (b) ----
// rows that run the skinny WMMA kernel (kern::gemm_skinny) when it supports the call: from 5 (16-bit activations) /
// 9 (8-bit) up to KORAT_SKINNY_MAX (default kern::kSkinnyMaxM; 0 = off); fewer rows take the GEMV, more the GEMM
bool lin_skinny(int x_bits, int M);
// 33-64 rows: the skinny launch's block shape (kern::gemm_skinny shape; every shape gives the same bits)
int skinny_shape(kern::DT xt, kern::DT wt, int M, int N, int K);

}  // namespace korat::sched
