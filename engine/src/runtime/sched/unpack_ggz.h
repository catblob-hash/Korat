

#pragma once
#include <algorithm>
#include <cstddef>
#include "device/gpu.h"
#include "runtime/datapath/codec/ggz/ggz_gpu.h"
#include "runtime/sched/unpack.h"

namespace korat::sched {

inline UnpackLaunch unpack_launch(const ggz::Launch& l, size_t jobs) {
  const UnpackShape base;
  const int waves = std::max(1, l.waves);
  const double groups = (double)((jobs + waves - 1) / waves);
  if (device::nvidia()) {

    const int shared = 6144 + 5 * l.img_stride + 4 * (l.models << l.pbits);
    return {groups * base.chunk, std::clamp((100 << 10) / shared, 1, 3)};
  }
  const int fit = std::clamp(device::lds_per_wgp() / std::max(1, l.lds), 1, std::max(1, 64 / waves));
  return {groups * base.waves * base.chunk, fit};
}

}
