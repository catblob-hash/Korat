

#pragma once
#include "arch/llm_dims.h"

namespace kern {

bool llm_win_dim_ok(int D);

struct QkvW : QkvD {
  bool vnorm = false, kv_same = false;
  int pairs = 0;
};
void qkv_cache_w(const QkvW& a, hipStream_t st);

struct AttnPreW : AttnPreD {
  int window = 0;
  const int* hi = nullptr;

  const int* lo = nullptr;
};
int attn_hi_size(int n);
void attn_hi_fill(int* hi, int start, int n);
bool attn_ring_w_ok(const AttnPreW& a);
void attn_prefill_w(const AttnPreW& a, hipStream_t st);
int attn_ring_w_waves(int D, int qt, KvFmt f = KvFmt::BF16);

struct AttnDecW : AttnDecD {
  int window = 0;
  bool back = false;
  int seqs = 0;
  bool one = false;
  int first = 0;
};
constexpr int attn_dec_w_slices(int D) { return D > 192 ? D / 128 : 1; }
void attn_decode_w(const AttnDecW& a, hipStream_t st);

bool seg_x_qkv_w(SegX& x, const QkvW& a);
bool seg_x_attn_w(SegX& x, const AttnDecW& a);
bool seg_x_attn_merge_w(SegX& x, const AttnDecW& a);

constexpr int kSegProPost = 104;
uint32_t seg_post_kinds(int M);
size_t pack_post_size(int K);
void pack_post(float* p, const float* w, const float* w2, float s, int K);

enum class WinX { Rows, Attn, Steps };
void win_stage_words(const SegX& x, uint32_t* d);
void launch_win_stage(WinX k, const SegX& x, hipStream_t st, int rows = 0, int waves = 0);

namespace hip {
void qkv_cache_w(const QkvW& a, hipStream_t st);
void attn_prefill_w(const AttnPreW& a, hipStream_t st);
void attn_decode_w(const AttnDecW& a, hipStream_t st);
}

}
