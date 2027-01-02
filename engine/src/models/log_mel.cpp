#include "models/mert2.h"
#include <cstring>
#include "core/common.h"
#include "kernels/kernels.h"
#include "runtime/datapath/copy.h"

namespace korat {

DBuf Mert2::mel(const float* pcm, int64_t n) const {
  const int F = (int)(n / kHop);
  const KoratKernels* lib = korat_kernels(KORAT_KERNELS_ABI);
  for (int i = 0; lib && i < lib->ops; ++i) {
    const KoratOp& op = lib->op[i];
    if (op.version != 1 || op.fields != 9 || std::strcmp(op.name, "log_mel")) continue;
    const DBuf x = upload(std::vector<float>(pcm, pcm + n));
    DBuf y((size_t)kMels * F * sizeof(float));
    auto buf = [](const DBuf& b) { return KoratValue{b.get(), nullptr, b.size(), nullptr, 0, 1, 0}; };
    auto num = [](int64_t v) { return KoratValue{nullptr, nullptr, 0, nullptr, (double)v, 1, 0}; };
    const KoratValue fields[] = {buf(x), buf(window_), buf(bank_), buf(mean_), buf(std_), buf(y), num(n), num(kHop), num(F)};
    const KoratItem it{i, fields};
    lib->launch(&it, 1, nullptr, st_main());
    return y;
  }

  FAIL("log_mel is missing from the kernel library");
}
}  // namespace korat
