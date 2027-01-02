

#pragma once
#include "arch/llm_win.h"

namespace kern {

constexpr int KV4_D = 128;
constexpr int KV4_PAGE = 64 * (64 + 16);
constexpr int KV4_PAIRS = 4096;
KORAT_HD constexpr int kv4_k_byte(int j, int d) { return (j >> 4) * 1024 + (d >> 6) * 512 + ((j & 15) + (d >> 3 & 1) * 16) * 16 + (d >> 4 & 3) * 4; }
KORAT_HD constexpr int kv4_k_bit(int d) { return (d & 1) * 16 + (d & 6) * 2; }
KORAT_HD constexpr int kv4_v_byte(int j, int d) { return (j >> 4) * 1024 + (d >> 6) * 512 + ((d & 15) + (j >> 3 & 1) * 16) * 16 + (d >> 5 & 1) * 8 + (j & 4) + (j >> 1 & 1) + (j & 1) * 2; }
KORAT_HD constexpr int kv4_v_bit(int d) { return (d >> 4 & 1) * 4; }
KORAT_HD constexpr int kv4_pair(int j, int d) { return KV4_PAIRS + j * 16 + (d >> 5) * 4; }
constexpr int KV4N_PAGE = 64 * (64 + 8);
KORAT_HD constexpr int kv4n_scale(int j, int d) { return KV4_PAIRS + j * 8 + (d >> 4); }

KORAT_HD constexpr int64_t kv_page_bytes(KvFmt f, int D) { return f == KvFmt::BF16 ? (int64_t)KV_PAGE * D * 2 : (int64_t)(f == KvFmt::I4 ? KV4_PAGE : KV4N_PAGE) * (D / KV4_D); }

inline bool kv4_ok(const KvPages& p, int D) { return p.fmt == KvFmt::BF16 || D == KV4_D || D == 2 * KV4_D; }

struct Kv4PackA {
  const bf16_t* k = nullptr; const bf16_t* v = nullptr;
  const int* from = nullptr;
  KvPages to;
  const int* slot = nullptr; const int* pos = nullptr;
  int M = 0;
};
void kv4_pack(const Kv4PackA& a, hipStream_t st);

void kv4_open(const KvPages& a, int slot, int n, bf16_t* k, bf16_t* v, hipStream_t st);
bool kv4_wide_ok(const AttnDecW& a);
void kv4_wide_decode(const AttnDecW& a, const SegX& x, hipStream_t st);
namespace hip {
void kv4_pack(const Kv4PackA& a, hipStream_t st);
void kv4_open(const KvPages& a, int slot, int n, bf16_t* k, bf16_t* v, hipStream_t st);
}

constexpr uint32_t kSegKv4 = 1u << 31, kSegKv4Run = 1u << 30, kSegKv4Nv = 1u << 29;
constexpr uint32_t seg_kv4_bits(KvFmt f) { return f == KvFmt::BF16 ? 0u : f == KvFmt::NV4 ? kSegKv4 | kSegKv4Nv : kSegKv4; }
constexpr int kKv4Lds = 128 + 32768;
bool kv4_ring_ok(const AttnPreW& a, int qt);
int kv4_ring_waves(int qt);
void kv4_prefill(const AttnPreW& a, hipStream_t st);
void launch_kv4_stage(WinX k, const SegX& x, hipStream_t st, int rows, int waves);

}
