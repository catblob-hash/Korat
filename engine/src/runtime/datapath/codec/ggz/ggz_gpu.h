// ggz GPU decoder (format: ggz.h). One wave decodes one chunk; a workgroup holds `waves` chunks of the same tensor
// and shares that tensor's decode tables in LDS. Output: the chunk's blocks as contiguous GGUF bytes.
#pragma once
#include <hip/hip_runtime.h>
#include <cstdint>
#include <vector>
#include "runtime/datapath/codec/ggz/ggz.h"

namespace korat::ggz {

// Per tensor (device memory). Coded steps in decode order, packed: pos | model << 8 (4 bits) | cmask << 12
// (3 bits) | cshift << 15 (3 bits) | csrc << 18 (8 bits). Raw positions in rank order, 4 per word.
struct GTensor {
  uint32_t bsz, nraw, nmodels, ncoded;
  uint64_t luts;  // device address: [nmodels][1 << pbits] u32 = sym | freq << 8 | (slot - cum) << 20
  uint32_t kc, kr;  // payload of a chunk of whole groups: coded steps / raw bytes (Payload)
  uint64_t cons;    // bit j: raw ranks 4j..4j+3 sit at consecutive positions (one unaligned dword store)
  uint32_t steps[kMaxBsz];
  uint32_t rpos4[kMaxBsz / 4];  // raw positions of ranks 4j .. 4j + 3, a byte each
  uint8_t paypos[3 * kStates];
};
struct GJob {
  uint64_t src;   // chunk (device); the buffer needs >= 4 KiB readable after the last chunk
  uint64_t dst;   // output of the chunk's first block (device)
  uint32_t nblk;  // 0 = padding
  uint32_t tensor;
};
struct Launch {
  int waves = 8, lds = 0, img_stride = 0;
  int mq = 0;               // raw dwords per lane held in registers (>= max_bsz / 4)
  int pbits = kProbBits;    // probability precision of every tensor of the launch (Models::pbits)
};

GTensor make_gtensor(const Plan& p, uint64_t luts_dev);
// workgroup shape for tensors with at most these models / block bytes, all of probability precision pbits
Launch launch_for(int max_models, int max_bsz, int pbits = kProbBits);
// jobs: device array, njobs a multiple of l.waves, each group of l.waves jobs on one tensor. err: device word, bit 0
// = a lane's final state was wrong (corrupt chunk).
#ifdef GGZ_PROF
void prof_reset();
void prof_read(unsigned long long* o);  // 8 counters, see ggz_gpu.hip
#endif
hipError_t decode(const GJob* jobs, int njobs, const GTensor* tensors, const Launch& l, uint32_t* err, hipStream_t st);

}  // namespace korat::ggz
