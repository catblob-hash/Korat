

#pragma once
#include "arch/blockq.h"

namespace kern::fp8b {

using bq::Ent;
using bq::kEntRows;
constexpr int kGrp = 128, kTile = 64;
KORAT_HD constexpr int tile_rows(int bits) { return bits == 16 ? 8 : 16; }

KORAT_HD constexpr int64_t tile_bytes(int K) { return K / kGrp * 8192ll + (K / kGrp * 8 + 255) / 256 * 256; }
constexpr int64_t bytes(int64_t N, int K) { return N / kTile * tile_bytes(K); }

KORAT_HD constexpr int64_t xtile_bytes(int K, int bits) { return K / kGrp * (2048ll + 4 * tile_rows(bits)); }
constexpr int64_t x_bytes(int64_t M, int K, int bits) { return (M + tile_rows(bits) - 1) / tile_rows(bits) * xtile_bytes(K, bits); }

struct PackA {
  const uint8_t* src = nullptr;
  const float* d = nullptr;
  int N = 0, K = 0;
  const int* row = nullptr;
  uint8_t* out = nullptr;
};
bool pack_ok(const PackA& a);
void pack(const PackA& a, hipStream_t st);

struct ActA {
  const bf16_t* x = nullptr;
  int64_t ldx = 0;
  int M = 0, K = 0;
  int bits = 16;
  uint8_t* q = nullptr;
};
bool act_ok(const ActA& a);
void act(const ActA& a, hipStream_t st);

struct EntA {
  const Ent* e = nullptr;
  int ne = 0, rows = kEntRows;
  const uint8_t* x = nullptr;
  int N = 0, K = 0;
  void* out = nullptr;
  int64_t ldo = 0;
  bool swiglu = false;
  int bits = 16;
};
bool ents_ok(const EntA& a);
void ents(const EntA& a, hipStream_t st);

}

namespace kern::hip::fp8b {
void pack(const kern::fp8b::PackA& a, hipStream_t st);
void act(const kern::fp8b::ActA& a, hipStream_t st);
void ents(const kern::fp8b::EntA& a, hipStream_t st);
}
