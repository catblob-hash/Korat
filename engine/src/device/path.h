

#pragma once
#include <cstdint>

namespace korat::device {

enum class Family : uint32_t {
  Gemm = 1 << 0,
  Conv = 1 << 1,
  Attn = 1 << 2,
  Quant = 1 << 3,
  Gdn = 1 << 4,
  Decode = 1 << 5,
  Rows = 1 << 6,
  Io = 1 << 7,
  Vidu = 1 << 8,
};
constexpr uint32_t kAllFamilies = (1u << 9) - 1;

bool on_hip(Family f);
void set_hip(int64_t families);

}
