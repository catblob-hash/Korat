

#pragma once
#include "arch/conv_wint.h"
#include "arch/ltx.h"
#include "arch/kernels.h"
#include "runtime/sched/common.h"
#include "runtime/sched/layout.h"

namespace korat::sched {

using kern::GemmPlan;

struct GemmShape {
  int M = 0, N = 0, K = 0;
  int x_bits = 16;
  int w_bits = 16;
  bool bf16_x_i8_w = false;
  bool glu = false;
  bool glu_situ = false;
};

GemmPlan gemm_plan(const GemmShape& s);

bool gemm_big(int M, int N);

bool gemm_use_sb(int64_t k_bytes, int x_bits);

int gemm_group();

int gemm_tile_group(const kern::GemmA& a, int cs = 0);

bool gemm_use_asm();

bool gemm_use_direct(const kern::GemmA& a);

bool gemm_act_frags();

struct LdsGemmScope {
  explicit LdsGemmScope(bool on);
  ~LdsGemmScope();
  LdsGemmScope(const LdsGemmScope&) = delete;
  LdsGemmScope& operator=(const LdsGemmScope&) = delete;

 private:
  bool prev_;
};

void set_enc_asm(bool on);
bool enc_asm();

bool asm_scope_for(WeightUse use, kern::DT wt, kern::Layout wl);
struct AsmGemmScope {
  explicit AsmGemmScope(bool on);
  ~AsmGemmScope();
  AsmGemmScope(const AsmGemmScope&) = delete;
  AsmGemmScope& operator=(const AsmGemmScope&) = delete;

 private:
  bool prev_;
};

int conv_plan(int Cout, bool resid, int taps, int stride);

GemmPlan gemm_tile(const kern::GemmA& a, const kern::GemmOut& o);
GemmPlan glu_tile(const kern::GemmA& a, kern::Glu kind);
bool glu_gelu_ok(const kern::GemmA& a);
bool glu_erf_ok(const kern::GemmA& a);
bool glu_bf16_ok(const kern::GemmA& a);
GemmPlan qkv_tile(const kern::GemmA& a);
bool qkv_asm(const kern::GemmA& a, const kern::QKVEpi& q);
struct QkvPlan { int heads, rows, group, wgps; bool free = false; };
QkvPlan qkv_asm_plan(const kern::GemmA& a, const kern::QKVEpi& q);
bool kv_asm(const kern::GemmA& a, const kern::QKVEpi& q);

bool ltx_asm(const kern::GemmA& a, const kern::LtxEpi& e);
QkvPlan ltx_asm_plan(const kern::GemmA& a, const kern::LtxEpi& e);
GemmPlan conv_tile(const kern::ConvParams& p);
struct WinoPlan { int var = 0, wm = 1, wn = 1; };
WinoPlan conv_wino(const kern::ConvParams& p);

bool conv_wino_weights(int cin_p, int cout_p, int k, bool front = false);

WinoPlan conv_pair(const kern::ConvPair& p);

bool conv_pair_weights(int cin_p, int cout_p, int k);

bool conv_takes(const kern::ConvParams& p);

bool conv_norm_pays(const kern::ConvParams& p);

bool conv_fn_takes(const kern::ConvParams& p);

bool conv_frag(int cin_p, int cout_p, int taps);

void gemm_set_override(int cfg, int group);

void gemm_set_asm_override(int v);

void gemm_set_direct_override(int v);

void gemm_set_pieces_override(int cs, int nwv, int pieces);

void gemm_set_free_override(int v);
int64_t gemm_free_planned();
void conv2d_set_override(int cfg);

int gg_dense_min();

bool lin_skinny(int x_bits, int M, int w_bits = 8);

int skinny_shape(kern::DT xt, kern::DT wt, int M, int N, int K);

}
