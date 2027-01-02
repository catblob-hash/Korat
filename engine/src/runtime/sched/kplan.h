

#pragma once
#include <string>
#include "arch/kernels.h"
#include "arch/row_norm.h"

namespace korat::sched {

struct KKnobs {
  int grp = 0;
  int nwv = 0;
  int cs = 0;
  int shape = 0;
  int direct = -1;
  int nw = 0;
  int var = 0;
  int from = 0;
  int band = -1;
  int rows = -1;
  static constexpr int kAllRows = 1 << 20;
};

bool kplan_empty();

bool kplan_has(const std::string& cls);

const KKnobs* kplan(const std::string& cls, int rows);

std::string kplan_class_gemm(const kern::GemmA& a, bool glu);
const KKnobs* kplan_gemm(const kern::GemmA& a, bool glu);
const KKnobs* kplan_qkv(const kern::GemmA& a, const kern::QKVEpi& q);

const KKnobs* kplan_ring128(const kern::AttnArgs& a, int variant);
const KKnobs* kplan_ring256(const kern::AttnArgs& a);
const KKnobs* kplan_ring64(const kern::AttnArgs& a);
const KKnobs* kplan_enc(const kern::AttnArgs& a);

int kplan_prefill_nw(int rows, int heads);

int kplan_row_norm_nw(const kern::RowNorm& r);
int kplan_group_nw(int M, int N, int K, int G, int kind);
int kplan_kv_nw(int keys, int heads, bool rows);
int kplan_attn_tiles_nw(int Mq, int heads, bool codes);

const KKnobs* kplan_conv1d(int outputs, int Cout, int K, int up, bool unit = false);

const char* kplan_text();

}
