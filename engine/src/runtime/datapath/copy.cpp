#include "runtime/datapath/copy.h"

namespace korat {

void h2d(void* dst, const void* src, size_t bytes) {
  HIP_CHECK(hipMemcpyAsync(dst, src, bytes, hipMemcpyHostToDevice, st_main()));
  HIP_CHECK(hipStreamSynchronize(st_main()));
}
void d2h(void* dst, const void* src, size_t bytes) {
  HIP_CHECK(hipMemcpyAsync(dst, src, bytes, hipMemcpyDeviceToHost, st_main()));
  HIP_CHECK(hipStreamSynchronize(st_main()));
}

}  // namespace korat
