

#pragma once
#include "arch/kernels.h"
#include "arch/lowbit.h"

namespace kern {

constexpr Layout kBlocks = (Layout)15;
static_assert(kBlocks > Layout::Step16);
struct BlockRun { const uint8_t* w = nullptr; int fmt = 0, n = 0, f0 = 0, step = 1; };
struct GemmBlocks {
  static constexpr int kMax = 4;
  int n = 0;
  BlockRun r[kMax];
};
}

namespace kern::bq {

constexpr int kGrp = 128;
constexpr int kTile = 64;
constexpr int kStep = 256;
KORAT_HD constexpr int pad(int K) { return (K + kStep - 1) / kStep * kStep; }
KORAT_HD constexpr int tile_rows(int bits) { return bits == 16 ? 8 : 16; }
KORAT_HD constexpr int qmax(int bits) { return bits == 8 ? 127 : 32639; }
constexpr int kMaxK = 32768;
constexpr int kFloat = 11;

constexpr DT kType = (DT)12;
constexpr DT kType8 = (DT)13;
constexpr DT kTypeF = (DT)14;

enum class Fmt : int { K4 = 0, K5 = 1, K6 = 2, X4 = 3, S4 = 4, S8 = 5, M8 = 6,

                       I2A = 7, I2B = 8, I2S = 9, I3A = 10, I3S = 11, I1S = 12, I1M = 13, K3 = 14, K2 = 15, S2 = 16, N4 = 17, S5 = 18, F4 = 19,
                       A5 = 20, A4 = 21, M4 = 22, T2 = 23, B1 = 24,
                       NF = 25, NB = 26 };
constexpr int kFmts = 7, kFmtsAll = 27;
constexpr const char* name(Fmt f) {
  constexpr const char* n[kFmtsAll] = {"Q4_K", "Q5_K", "Q6_K", "IQ4_XS", "Q4_0", "Q8_0", "Q5_1 / Q4_1", "IQ2_XXS", "IQ2_XS", "IQ2_S", "IQ3_XXS", "IQ3_S", "IQ1_S", "IQ1_M", "Q3_K", "Q2_K", "Q2_0", "IQ4_NL", "Q5_0", "NVFP4",
                                       "Q5_1", "Q4_1", "MXFP4", "TQ2_0", "Q1_0", "NF4", "NF4_16"};
  return n[(int)f];
}
KORAT_HD constexpr bool nf4(Fmt f) { return f >= Fmt::NF; }
KORAT_HD constexpr bool low(Fmt f) { return f >= Fmt::I2A; }
KORAT_HD constexpr bool with_sums(Fmt f) { return !low(f) || f == Fmt::A5 || f == Fmt::A4; }
KORAT_HD constexpr bool mins(Fmt f) { return f == Fmt::K4 || f == Fmt::K5 || f == Fmt::M8 || f == Fmt::A5 || f == Fmt::A4; }
KORAT_HD constexpr bool by32(Fmt f) { return f == Fmt::S4 || f == Fmt::S8 || f == Fmt::M8 || f >= Fmt::S2; }
KORAT_HD constexpr bool wide(Fmt f) { return f == Fmt::S8 || f == Fmt::M8; }
KORAT_HD constexpr int block(Fmt f) {
  return f == Fmt::T2 || f == Fmt::B1 ? 128 : f == Fmt::S2 || nf4(f) ? 64 : f == Fmt::K6 || f == Fmt::I2B || f == Fmt::I2S || f == Fmt::I1M || f == Fmt::K3 || f == Fmt::K2 || f == Fmt::F4 ? 16 : 32;
}

constexpr int kNfUnit = 28776;
constexpr float kNfStep = 0x1.238398p-15f;
KORAT_HD constexpr int nf_code(int c) {
  constexpr int t[16] = {-28776, -20034, -15110, -11364, -8185, -5317, -2620, 0, 2290, 4631, 7082, 9724, 12682, 16190, 20804, 28776};
  return t[c];
}
KORAT_HD constexpr float nf4_value(int c) {
  constexpr float t[16] = {-1.0f, -0.6961928009986877f, -0.5250730514526367f, -0.39491748809814453f, -0.28444138169288635f, -0.18477343022823334f, -0.09105003625154495f, 0.0f,
                           0.07958029955625534f, 0.16093020141124725f, 0.24611230194568634f, 0.33791524171829224f, 0.44070982933044434f, 0.5626170039176941f, 0.7229568362236023f, 1.0f};
  return t[c];
}
KORAT_HD constexpr float factor(Fmt f) { return (f >= Fmt::I2A && f <= Fmt::I2S) || f == Fmt::I1S || f == Fmt::I1M ? 0.125f : f == Fmt::I3A ? 0.25f : 1.f; }

KORAT_HD constexpr int loads16(Fmt f) { return f == Fmt::I3A || f == Fmt::I3S || f == Fmt::K3 ? 3 : f == Fmt::I1S || f == Fmt::I1M || f == Fmt::S2 ? 1 : f == Fmt::B1 ? 0 : 2; }
KORAT_HD constexpr int extra(Fmt f) { return f == Fmt::I2S || f == Fmt::I3S ? 1 : f == Fmt::I1S || f == Fmt::I1M || f == Fmt::S5 || f == Fmt::A5 || f == Fmt::B1 ? 2 : 0; }
KORAT_HD constexpr int head_d(Fmt f) { return f == Fmt::K2 ? 256 : f == Fmt::T2 || f == Fmt::B1 ? 128 : f == Fmt::I1M || f >= Fmt::S2 ? 0 : 128; }
KORAT_HD constexpr int head_row(Fmt f) {
  return f == Fmt::K2 || f == Fmt::A5 || f == Fmt::A4 ? 16 : f == Fmt::K3 ? 12 : f == Fmt::I3S || f == Fmt::S2 || f == Fmt::M4 || f == Fmt::NB ? 4
       : f == Fmt::I2A || f == Fmt::I3A || f == Fmt::I1S || f == Fmt::T2 || f == Fmt::B1 ? 0 : 8;
}
KORAT_HD constexpr int chunk_groups(Fmt f) { return wide(f) || (f >= Fmt::S2 && f != Fmt::T2) ? 1 : 2; }
KORAT_HD constexpr int chunk_codes(Fmt f) { return low(f) ? 2048 * loads16(f) + 512 * extra(f) : f == Fmt::K5 ? 10240 : f == Fmt::K6 ? 12288 : 8192; }
KORAT_HD constexpr int chunk_head(Fmt f) { return low(f) ? head_d(f) + kTile * head_row(f) + (f == Fmt::F4 ? 64 : 0) : f == Fmt::K6 ? 1152 : f == Fmt::X4 || f == Fmt::S8 ? 512 : 1024; }
KORAT_HD constexpr int wpad(Fmt f, int K) { return (K + kGrp * chunk_groups(f) - 1) / (kGrp * chunk_groups(f)) * (kGrp * chunk_groups(f)); }
KORAT_HD constexpr int chunks(Fmt f, int K) { return wpad(f, K) / kGrp / chunk_groups(f); }
KORAT_HD constexpr int64_t code_bytes(Fmt f, int K) { return (int64_t)chunks(f, K) * chunk_codes(f); }
KORAT_HD constexpr int64_t tile_bytes(Fmt f, int K) { return (int64_t)chunks(f, K) * (chunk_codes(f) + chunk_head(f)); }
constexpr int64_t bytes(Fmt f, int64_t N, int K) { return (N + kTile - 1) / kTile * tile_bytes(f, K); }

constexpr int kBooks = 256 + 512 + 1024 + 256 + 512 + 2048;
KORAT_HD constexpr int book_at(Fmt f) { return f == Fmt::I2A ? 0 : f == Fmt::I2B ? 256 : f == Fmt::I2S ? 768 : f == Fmt::I3A ? 1792 : f == Fmt::I3S ? 2048 : 2560; }
KORAT_HD constexpr int book_len(Fmt f) { return f == Fmt::I2A || f == Fmt::I3A ? 256 : f == Fmt::I2B || f == Fmt::I3S ? 512 : f == Fmt::I2S ? 1024 : f == Fmt::I1S || f == Fmt::I1M ? 2048 : 0; }
const uint32_t* books_host();
const uint32_t* books_device();

KORAT_HD constexpr int seg_groups(int G) { return 2 * ((G / 2 + 3) / 4); }

KORAT_HD constexpr int64_t xhalves(int K) { return pad(K) / kStep * 8704ll + 256; }
KORAT_HD constexpr int64_t xtile_bytes(int K, int bits) { return bits == kFloat ? xhalves(K) + pad(K) / kStep * 512ll : pad(K) / kGrp * (2048ll + 20 * tile_rows(bits)); }
KORAT_HD constexpr int64_t xread_bytes(Fmt f, int K, int bits) { return bits == kFloat && f != Fmt::K2 ? xhalves(K) : xtile_bytes(K, bits); }
constexpr int64_t x_bytes(int64_t M, int K, int bits) { return (M + tile_rows(bits) - 1) / tile_rows(bits) * xtile_bytes(K, bits); }

constexpr int kShort = 64;
constexpr bool float_ok(Fmt f) { return f != Fmt::M8; }

struct PackA {
  const uint8_t* src = nullptr;
  int64_t rb = 0;
  Fmt f = Fmt::K4;
  int N = 0, K = 0;
  const int* row = nullptr;
  const uint8_t* exps = nullptr;

  const float* gain = nullptr;
  uint8_t* out = nullptr;
};
KORAT_HD constexpr int src_block(Fmt f) { return f == Fmt::T2 ? 256 : f == Fmt::B1 ? 128 : f == Fmt::S2 || f == Fmt::F4 || nf4(f) ? 64 : by32(f) ? 32 : 256; }
KORAT_HD constexpr int src_bytes(Fmt f) {
  constexpr int b[kFmtsAll] = {144, 176, 210, 136, 18, 34, 36, 66, 74, 82, 98, 110, 50, 56, 110, 84, 18, 18, 22, 36, 24, 20, 17, 66, 18, 36, 34};
  return b[(int)f];
}
KORAT_HD constexpr int64_t src_row(Fmt f, int K) { return (int64_t)(K / src_block(f)) * src_bytes(f); }
void pack(const PackA& a, hipStream_t st);

struct UnpackA {
  const uint8_t* w = nullptr;
  Fmt f = Fmt::K4;
  int N = 0, K = 0;
  bool f16 = false;
  Layout ol = Layout::Frag;
  void* out = nullptr;
  int64_t ldo = 0;
  int f0 = 0, step = 1;
};
void unpack(const UnpackA& a, hipStream_t st);

void row_values(const uint8_t* w, Fmt f, int K, int n, float* out);

struct ActA {
  const void* x = nullptr;
  int64_t ldx = 0;
  bool x32 = true;
  int M = 0, K = 0;
  const float* vec = nullptr;
  bool rms = false;
  float eps = 0.f;
  int bits = 16;
  bool sums = true;
  bool halves = true;
  int nk = 0, rep = 1;
  uint8_t* q = nullptr;
};
bool act_ok(const ActA& a);
inline float act_scale(int bits) { return (float)(1.0 / qmax(bits)); }
void act(const ActA& a, hipStream_t st);

struct ProdA {
  const uint8_t* x = nullptr;
  int M = 0;
  const uint8_t* w = nullptr;
  Fmt f = Fmt::K4;
  int N = 0, K = 0;
  void* out = nullptr;
  int64_t ldo = 0;
  OutMode mode = OutMode::StoreBF16;
  bool swiglu = false;
  bool gelu = false;
  const float* gate = nullptr;
  int bits = 16;
  int plan = 0;
};
bool prod_ok(const ProdA& a);

constexpr int64_t block_rows(const ProdA& a) { return a.K >= 6656 && (a.f == Fmt::K4 || a.f == Fmt::F4) ? 8ll << 20 : 7ll << 19; }
void prod(const ProdA& a, hipStream_t st);

bool one(const ActA& a, const ProdA& p, hipStream_t st);

constexpr int kEntRows = 16;
struct Ent {
  const uint8_t* w;
  int n;
  int row[kEntRows], out[kEntRows];
  int pad;
};
static_assert(sizeof(Ent) == 144);
struct EntA {
  const Ent* e = nullptr;
  int ne = 0, rows = kEntRows;
  const uint8_t* x = nullptr;
  Fmt f = Fmt::K4;
  int N = 0, K = 0;
  void* out = nullptr;
  int64_t ldo = 0;
  OutMode mode = OutMode::StoreBF16;
  bool swiglu = false;
  const float* gate = nullptr;
  int bits = 16;
};
bool ents_ok(const EntA& a);
void ents(const EntA& a, hipStream_t st);

}

namespace kern::hip::bq {
void act(const kern::bq::ActA& a, hipStream_t st);
void prod(const kern::bq::ProdA& a, hipStream_t st);
void ents(const kern::bq::EntA& a, hipStream_t st);
void unpack(const kern::bq::UnpackA& a, hipStream_t st);
}
