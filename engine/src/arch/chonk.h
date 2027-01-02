

#pragma once
#include "arch/blockq.h"
#include "arch/llm_kernels.h"

namespace kern {

struct StreamsA {
  bf16_t* s = nullptr; int M = 0, S = 3, H = 0;
  const bf16_t* u = nullptr; int64_t ldu = 0;
  const bf16_t* u2 = nullptr; int64_t ldu2 = 0;
  bool fresh = false;
  float keep[4] = {}, put[4] = {};
  int reads = 0;
  float f[2][4] = {};
  const float* v[2] = {}; bf16_t* y[2] = {}; int64_t ldy[2] = {};
  float eps = 1e-5f;

  const float* lw = nullptr; const float* lb = nullptr; float leps = 1e-6f; bf16_t* z = nullptr; int64_t ldz = 0;
  float inv = 0.f;
};
void streams(const StreamsA& a, hipStream_t st);

constexpr int GDP_DK = 128, GDP_DV = 64, GDP_R = 3;
constexpr int GDP_C = GDP_DK * (1 + GDP_R) + GDP_DV * GDP_R;
constexpr int GDP_X = GDP_C + GDP_DV;
constexpr int GDP_RING = 8;
constexpr int GDP_S = GDP_DK * GDP_DV;
KORAT_HD constexpr int gdp_at(int k, int c) { return ((c >> 5) * 32 + (k >> 2)) * 128 + (c & 31) * 4 + (k & 3); }
constexpr int GDP_KEEP = 4;

struct GdpRun { int r0, n, slot, start, from, keep, to[GDP_KEEP]; };
struct GdpA {
  int H = 0;
  const bf16_t* x = nullptr; int64_t ldx = 0;
  const bf16_t* g = nullptr; int64_t ldg = 0;
  const float* conv = nullptr;
  const float* head = nullptr;
  float floor = 0.f;
  const float* w = nullptr; float eps = 1e-5f;
  bf16_t* ring = nullptr;
  float* state = nullptr; int places = 1;
  const GdpRun* run = nullptr; int runs = 0;
  int longest = 0;
  bf16_t* out = nullptr; int64_t ldo = 0;
  bool free = false;
};
void gdp(const GdpA& a, hipStream_t st);

struct Cap2A {
  const float* x = nullptr; int64_t ldx = 0;
  int M = 0, N = 0;
  float cap = 16.f;
  bf16_t* out = nullptr; int64_t ldo = 0;
};
void cap2_rows(const Cap2A& a, hipStream_t st);

bool ents_capped(const bq::EntA& a, hipStream_t st);

struct MqaPages {
  uint8_t* pool = nullptr;
  const int* ptab = nullptr; int maxp = 0;
  bool kv8 = true;
};
constexpr int MQA_D = 256, DSA_D = 128, DSA_H = 4, MQA_H = 16;
KORAT_HD constexpr int mqa_row(bool kv8) { return kv8 ? 256 : 512; }
KORAT_HD constexpr int mqa_v(bool kv8) { return 64 * mqa_row(kv8); }
KORAT_HD constexpr int mqa_i(bool kv8) { return 2 * mqa_v(kv8); }
KORAT_HD constexpr int mqa_e(bool kv8) { return mqa_i(kv8) + 64 * DSA_D; }
KORAT_HD constexpr int64_t mqa_page(bool kv8) { return mqa_e(kv8) + 64 * 8; }
#ifdef KORAT_NVIDIA
KORAT_HD constexpr int mqa_idx_at(int j, int d) { return j * DSA_D + d; }
#else
KORAT_HD constexpr int mqa_idx_at(int j, int d) { return ((j >> 4) * 8 + (d >> 4)) * 256 + ((j & 15) + ((d >> 3) & 1) * 16) * 8 + (d & 7); }
#endif

constexpr int DSA_QTILE = 2048;

struct MqaPutA {
  const bf16_t* kv = nullptr; int64_t ldkv = 0;
  const bf16_t* ki = nullptr; int64_t ldki = 0;
  const bf16_t* qi = nullptr; int64_t ldqi = 0;
  const float* w = nullptr; const float* b = nullptr; float eps = 1e-6f;
  const int* slot = nullptr; const int* pos = nullptr; int M = 0;
  const int* sel = nullptr;
  MqaPages p;
  uint8_t* q8 = nullptr;
  float* f = nullptr;
};
void mqa_put(const MqaPutA& a, hipStream_t st);

struct DsaScoreA {
  const uint8_t* q8 = nullptr; const float* f = nullptr;
  const int* tile = nullptr;
  int tiles = 0, most = 0;
  MqaPages p;
  uint32_t* s = nullptr; int64_t ld = 0;
};
void dsa_score(const DsaScoreA& a, hipStream_t st);

struct DsaPickA {
  const uint32_t* s = nullptr; int64_t ld = 0;
  const int* len = nullptr; int R = 0, best = 2048;
  int most = 0;
  const int* tile = nullptr;
  const int* ptab = nullptr; int maxp = 0;
  int* idx = nullptr;
};
void dsa_pick(const DsaPickA& a, hipStream_t st);

struct MqaA {
  const bf16_t* q = nullptr; int64_t ldq = 0; int M = 0;
  const int* slot = nullptr; const int* pos = nullptr;
  const int* sel = nullptr; const int* idx = nullptr; int best = 2048;
  MqaPages p;
  bf16_t* out = nullptr; int64_t ldo = 0;
};
void mqa(const MqaA& a, hipStream_t st);

constexpr int kSegChonk = kSegLow + 14, kSegMore = kSegLow + 13;
bool seg_x_streams(SegX& a, SegX& b, const StreamsA& s);
bool seg_x_gdp(SegX& x, const GdpA& a, int M);
bool seg_x_mqa_put(SegX& a, SegX& b, const MqaPutA& p);
bool seg_x_dsa_score(SegX& x, const DsaScoreA& a);
bool seg_x_dsa_pick(SegX& x, const DsaPickA& a);
bool seg_x_mqa(SegX& x, const MqaA& a);
bool seg_x_mx_sum(SegX& x, const float* y, const float* w, int M, int k, int H, float* out, bool init);
bool seg_x_cap2(SegX& x, const Cap2A& a);
bool seg_x_mx_rows(SegX& x, const bq::ActA& a);
bool seg_x_mx_ents(SegX& x, const bq::EntA& a, bool capped);

namespace hip {
void streams(const StreamsA& a, hipStream_t st);
void gdp(const GdpA& a, hipStream_t st);
void cap2_rows(const Cap2A& a, hipStream_t st);
void mqa_put(const MqaPutA& a, hipStream_t st);
void dsa_score(const DsaScoreA& a, hipStream_t st);
void dsa_pick(const DsaPickA& a, hipStream_t st);
void mqa(const MqaA& a, hipStream_t st);
}

}
