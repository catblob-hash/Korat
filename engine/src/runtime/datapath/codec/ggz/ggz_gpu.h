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
  int models = 0, bsz = 0;  // what launch_for was asked for: the most tables and bytes a unit of the launch's tensors
};

GTensor make_gtensor(const Plan& p, uint64_t luts_dev);  // (host work: ggz.cpp)
// workgroup shape for tensors with at most these models / block bytes, all of probability precision pbits
Launch launch_for(int max_models, int max_bsz, int pbits = kProbBits);
// jobs: device array, njobs a multiple of l.waves, each group of l.waves jobs on one tensor. err: device word, bit 0
// = a lane's final state was wrong (corrupt chunk).
#ifdef GGZ_PROF
void prof_reset();
void prof_read(unsigned long long* o);
#endif
// base: what the addresses in jobs and tensors count from (0: they are whole). Coded bytes that lie in one piece with their jobs and tables
// then decode wherever the piece lies: src for the chunks and tables, dst for the output
struct Base {
  uint64_t src = 0, dst = 0;
};
hipError_t decode(const GJob* jobs, int njobs, const GTensor* tensors, const Launch& l, uint32_t* err, hipStream_t st, Base base = {});
// Bytes from place to place on the card, any number of runs of at most kPutMost bytes in one launch: a from base.src, b from base.dst on, both 4-byte aligned
constexpr uint32_t kPutMost = 64 << 10;
struct Put {
  uint64_t a, b;
  uint64_t n;
};
hipError_t put(const Put* runs, int n, hipStream_t st, Base base = {});


// Counts of a tensor's symbols: position `pos` of every unit goes into table h + ctx, ctx = (unit[csrc] >> cshift) & cmask.
// hist: [nh][256], added to. data 4-byte aligned.
// (whole words: of a struct with bytes in front of the table's number LLVM 21 made a scalar load from an address off a word's edge, whose low bits the
// card drops)
struct HPos {
  uint32_t at;  // pos | csrc << 8 | cshift << 16 | cmask << 24
  uint32_t h;
};
// A spec's positions for gather, and how many tables they fill; the statistics choose_plan takes, out of those tables (ggz.cpp)
std::vector<HPos> positions(const Spec& s, int* tables);
Stats stats(const Spec& s, const uint32_t* tables);
hipError_t gather(const uint8_t* data, size_t nunits, int bsz, const HPos* pos, int npos, int nh, uint32_t* hist, hipStream_t st);
// The coder: jobs as decode's with the units at src (4-byte aligned) and the chunk at dst (16-byte aligned; its bytes 0 before).
// GTensor::luts: the tables of enc_tables. The jobs of one workgroup (l.waves) are of one tensor.
// put = false: only words[job], how many 16-bit words the chunk takes (its size: chunk_bytes); true: words[job] is read, the chunk written.
// The bytes are ggz::encode's
Launch encode_launch(int max_models, int max_bsz, int pbits);
hipError_t encode(const GJob* jobs, int njobs, const GTensor* tensors, const Launch& l, uint32_t* words, bool put, hipStream_t st);
// Between encode's two launches, without the host: the places of the chunks of whole images. Row i is the jobs [first, first + n), whose chunks follow each other from `out` on
// behind `head` bytes; `head` takes (n + 1) numbers from the third on: where each chunk begins and the last one ends, in 16 bytes from `out`; the first number is the row's
// bytes, 0 if they are more than `most` (nothing is written then: its jobs are emptied). fix, fix_last: bytes of a chunk before its words (of the row's last one)
struct Row {
  uint64_t out;
  uint32_t first, n, head, most, fix, fix_last;
};
hipError_t place(const Row* rows, int nrows, GJob* jobs, const uint32_t* words, hipStream_t st);
// Whether pairs of ranges hold the same bytes: diff[pair] (added to) counts the units of 4 KiB that do not
struct Pair {
  uint64_t a, b, n;  // device addresses, bytes
};
hipError_t compare(const Pair* pairs, int npairs, uint32_t* diff, hipStream_t st);

}  // namespace korat::ggz
