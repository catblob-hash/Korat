// x16 GPU decoder (format: x16.h). One wave decodes one block: 32 interleaved rANS streams, one element per lane and
// step, renormalisation words read in lane order (ballot + popcount); ~125 GB/s of bf16 on the RX 9070 XT (expert rows
// of 512 / 1024 / 2048 elements into fragments ~170 GB/s), so decoding hides behind the NVMe read.
#pragma once
#include <hip/hip_runtime.h>
#include <cstdint>

namespace korat::x16 {

// One descriptor per compressed block: byte offset of the block from `src`, element offset of its output in `dst`,
// element count (0 = padding) and table. The 4 descriptors of a workgroup (4k .. 4k+3) must share the table.
// luts: [tables][4096] u32 decode entries (sym | freq << 8 | bias << 20).
// row > 0: the elements are whole rows of `row` elements of a matrix in fragments (arch/layout.h) that starts at `dst`,
// the first one its row `row0` (row a multiple of 32).
struct Blk {
  uint64_t src, dst;
  uint32_t n, table;
  uint32_t row = 0, row0 = 0;
};
// nb descriptors (a multiple of 4), all in device memory; dst bf16
void decode_gpu(const uint8_t* src, const Blk* blks, int nb, const uint32_t* luts, uint16_t* dst, hipStream_t st);

}  // namespace korat::x16
