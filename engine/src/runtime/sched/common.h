

#pragma once
#include <cstdint>
#include "device/gpu.h"

namespace korat::sched {

bool measured();

double l2_share();

struct Lossy {
  bool moe_bf16 = false;
  bool gdn_fp16 = false;

  bool gemm_split = false;
  bool rounding = false;
};
const Lossy& lossy();

bool set_lossy(const char* list);

enum class Free : uint32_t {
  Conv = 1 << 0,
  Norm = 1 << 1,
  Attn = 1 << 2,
  Gemm = 1 << 3,
  Gdn = 1 << 4,
  Ssm = 1 << 5,
  Moe = 1 << 6,
  Decode = 1 << 7,
  Sound = 1 << 8,
};
struct FreeRounding {
  explicit FreeRounding(bool on);
  ~FreeRounding();
  FreeRounding(const FreeRounding&) = delete;
  FreeRounding& operator=(const FreeRounding&) = delete;
 private:
  bool was_;
};
void set_free_rounding(bool on);
bool free_rounding();
bool free_rounding(Free f);

int fill_workgroups(bool heavy);

int dit_pass_rows();
void set_dit_pass_rows(int rows);

struct SegSplit { int compute, stream, win_chunks; int pd[4], gpd[4], mpd[4]; int cl; int skcl; int su[4]; };
SegSplit seg_split(int resident, int rows = 1);

int seg_prefill_rows();

int seg_decode_rows();

const char* seg_plan_text();

}
