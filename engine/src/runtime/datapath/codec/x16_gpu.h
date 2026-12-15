// x16 GPU decoder (format: x16.h). One wave decodes one block: 32 interleaved rANS streams, one element per lane and
// step, renormalisation words read in lane order (ballot + popcount); ~125 GB/s of bf16 on the RX 9070 XT, so
// decoding hides behind the NVMe read.
#pragma once
#include <hip/hip_runtime.h>
#include <cstdint>

namespace korat::x16 {

// One descriptor per compressed block: byte offset of the block from `src`, element offset of its output in `dst`,
// element count (0 = padding) and table. The 4 descriptors of a workgroup (4k .. 4k+3) must share the table.
// luts: [tables][4096] u32 decode entries (sym | freq << 8 | bias << 20).
struct Blk {
  uint64_t src, dst;
  uint32_t n, table;
};
// nb descriptors (a multiple of 4), all in device memory; dst bf16
void decode_gpu(const uint8_t* src, const Blk* blks, int nb, const uint32_t* luts, uint16_t* dst, hipStream_t st);

}  // namespace korat::x16
