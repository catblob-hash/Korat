#include "runtime/sched/ds4.h"
#include <algorithm>

namespace korat::sched {

kern::ds4::GemvPlan ds4_gemv_plan(int fmt, int64_t rows, int K, bool pairs) {
  // measured on the 9070 XT (DeepSeek-V4.1 decode shapes, back-to-back launches over 1 GB of weights):
  //   FP8, K = 1280 (wq_b, indexer wq_b): 8 rows x 1 chunk, non-temporal (75 us for 42 MB, 560 GB/s)
  //   FP8, K = 8192 (wo_b): 4 x 2 (79 us); K = 4096 / 5120 / 2304 (wo_a, wq_a + wkv, shared expert): 2 x 2 NT
  //   MXFP4 (experts): 1 row x 4 chunks NT (26 / 16 us), 2 x 2 NT where outputs come in pairs (SwiGLU)
  //   bf16 routers (384 rows): 1 x 2 (11 us; 27 us with 4 rows per wave); the head: any (635 GB/s)
  // Elsewhere: the same, with rows per wave halved while the launch has fewer than 16 waves per WGP (more waves in
  // flight for the small matrices).
  using P = kern::ds4::GemvPlan;
  P p;
  if (fmt == 0) {
    if (K <= 1280) p = P{8, 1, true};
    else if (K >= 8192) p = P{4, 2, true};
    else p = P{2, 2, true};
  } else if (fmt == 1) {
    p = pairs ? P{2, 2, true} : P{1, 4, true};
  } else {
    p = rows <= 4096 ? P{1, 2, false} : P{2, 2, true};
  }
  if (pairs && p.rpw < 2) p.rpw = 2;
  if (!measured()) {
    const int64_t want = int64_t(16) * std::max(1, device::gpu().wgps);
    while (p.rpw > (pairs ? 2 : 1) && rows / p.rpw < want) p.rpw /= 2;
    if (p.rpw == 1 && p.unroll < 2) p.unroll = 2;
  }
  return p;
}

}  // namespace korat::sched
