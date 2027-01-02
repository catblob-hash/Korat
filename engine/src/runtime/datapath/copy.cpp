#include "runtime/datapath/copy.h"
#include <algorithm>

namespace korat {

// The host side here is ordinary memory. HIP page-locks it for copies over 1 MB and lets go of it late; memory freed before
// that makes the driver take the process's queues off the card and put them back, and nothing runs meanwhile: 1-2 ms in a small

void h2d(void* dst, const void* src, size_t bytes) {
  const hipStream_t s = st_main();
  const size_t n = bytes > (4u << 20) ? 1u << 20 : bytes;
  for (size_t o = 0; o < bytes; o += n)
    HIP_CHECK(hipMemcpyAsync((uint8_t*)dst + o, (const uint8_t*)src + o, std::min(n, bytes - o), hipMemcpyHostToDevice, s));
  HIP_CHECK(hipStreamSynchronize(s));
}
// whole: HIP cuts it itself. (On Linux device_init keeps HIP from page-locking for either direction: 12 MB take 1.0 ms
// instead of 0.3, but a 48 MB one had the queues stopped for 5 ms once its memory was freed. Windows page-locks.)
void d2h(void* dst, const void* src, size_t bytes) {
  HIP_CHECK(hipMemcpyAsync(dst, src, bytes, hipMemcpyDeviceToHost, st_main()));
  HIP_CHECK(hipStreamSynchronize(st_main()));
}

}  // namespace korat
