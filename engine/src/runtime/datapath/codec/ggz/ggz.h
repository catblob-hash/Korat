// ggz: byte-lossless compression of GGUF (ggml) block-quantised tensors, encoded offline with a decode budget that
// follows the tier the tensor is expected to live in.
//
// The decoded output is the tensor's GGUF bytes, bit for bit, so every existing GGUF kernel reads it unchanged.
//
// Model. A ggml block of `bsz` bytes is a byte string. A *plan* lists every byte position of the block once, in
// decode order. Each position is either RAW (copied) or CODED: one rANS symbol (alphabet 256, kProbBits-bit probabilities)
// from model `model + ctx`, where ctx = (block[csrc] >> cshift) & cmask is a bit field of a byte of the same block
// that the plan decodes earlier (cmask 0 = no context). Positions are grouped into *classes* per ggml type (the
// grid-index bytes, the sign bytes, the fp16 scale's high byte, ...; see spec()); a class shares its models and
// is coded or raw as a whole. Frequency tables are static per tensor (a MoE tensor stacks a layer's experts, so
// that is per layer and kind).
//
// Budget. Each coded position costs one rANS step per block on the decoder; raw positions cost a copy. The encoder
// ranks classes by bits saved per step and codes them until a budget of coded steps per raw byte is used up. Which
// budget (or raw) a tier gets: tier_plan() below.
//
// Chunk. Up to 32 * L consecutive blocks of the tensor, in groups of 32: lane j of the decoding wave owns block j of
// every group. Layout:
//   u32 state[kStates][32]   initial decoder states (= final encoder states)
//   u8  raw[]            per group (region of n blocks x m raw bytes, starting at g * 32 * nraw), the raw bytes of
//                        every block in *rank* order (raw positions ascending), interleaved so that lane l reads its
//                        block's raw bytes with coalesced loads: dword j of block l (ranks 4j..4j+3) at 4 (n j + l),
//                        then the m % 4 tail bytes, byte t of block l at 4 n (m / 4) + n t + l (raw_at). In a chunk
//                        whose blocks fill whole groups, k = 3 * kStates bytes of each block of the last group
//                        (Payload) are neither here nor rANS-coded: they ride in the low 24 bits of the lane's initial
//                        *encoder* states (x0 = 1 << 24 | payload), which the decoder holds when it is done, so the
//                        states cost almost nothing; that group's m is nraw - kr. Otherwise x0 = 1 << 24.
//   (pad to 16) u16 words[]   renormalisation words in decode order (per step, lanes in lane order)
// padded to 16 bytes. States are 32-bit with 16-bit renormalisation (x in [2^16, 2^32)); probabilities kProbBits.
#pragma once
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace korat::ggz {

constexpr int kProbBits = 10;  // probability precision of ggz (GGUF) tensors: a 4 KB decode table per model
constexpr uint32_t kProbScale = 1u << kProbBits;
// Element formats with long-tailed byte distributions (fp8 / int8 codes: 200+ symbols in use) lose 2-5 % to 10-bit
// probabilities; a tensor with at most kMaxModelsHi models may use kProbBitsHi instead (16 KB table per model, so the
// GPU decoder still fits 8 waves in LDS). Models::pbits says which.
constexpr int kProbBitsHi = 12;
constexpr int kMaxModelsHi = 2;
constexpr uint32_t kL = 1u << 16;
constexpr int kLanes = 32;
constexpr int kStates = 4;       // interleaved rANS states per lane: coded step s of a group uses state s % kStates
constexpr int kMaxBsz = 256;     // bytes per ggml block we handle
constexpr int kMaxModels = 16;   // models (frequency tables) per tensor

struct Step {
  uint8_t pos = 0, coded = 0, model = 0, csrc = 0, cshift = 0, cmask = 0;
};

// A class of byte positions of one ggml type, with an optional context per position (same mask for all).
struct Class {
  std::string name;
  std::vector<int> pos;
  std::vector<int> csrc, cshift;  // empty: no context option
  int cmask = 0;
};
struct Spec {
  int type = -1, blck = 0, bsz = 0;
  std::vector<Class> cls;  // in decode order (context sources first)
};
// the class layout of a ggml type; unknown types get one class with every byte
Spec spec(int type);

// Element formats (wz: fp32 / fp16 / bf16 / fp8 / int8 / packed nibbles / scales ..., not ggml blocks): a unit is
// unit_bytes(width) bytes of a tensor whose elements are `width` bytes wide (little endian), so the same chunk layout and
// GPU decoder serve them. Classes are the elements' byte lanes, most significant first (fp32 / bf16: s|e7..e1, then
// e0|mantissa ...); lane width - 2 may take a context from bits [ctx_shift, ctx_shift + log2(ctx_mask + 1)) of the
// top lane of the same element (ctx_mask 0 = none). Spec::type = kElemType - width. The GPU decoder keeps each lane's
// unit at a stride of bsz bytes in LDS, so bsz is an odd number of dwords where the width allows it (no bank
// conflicts between the lanes' accesses at the same position).
constexpr int kElemType = -100;
// unit bytes of an element format (0: the default for the width, see unit_bytes())
int unit_bytes(int width);
Spec spec_elem(int width, int ctx_shift = 0, int ctx_mask = 0, int unit = 0);
// 8-bit codes / scales with a context from the previous byte of the unit: the decode order interleaves the unit's
// four quarters of Q bytes (0, Q, 2Q, 3Q, 1, Q + 1, ...) so that the previous byte always sits in an earlier step batch
// (the GPU decoder reads a batch's contexts before it writes its symbols); each quarter's first byte has no context.
// Spec::type = kElemType - 1. The unit is a multiple of 4.
Spec spec_bytes_prev(int ctx_shift, int ctx_mask, int unit = 0);

// Per-class choice: 0 raw, 1 order-0, 2 with context
struct Choice {
  int mode = 0;
  double bits[3] = {0, 0, 0};  // estimated cost of each mode over the tensor (bits, tables included)
};

struct Plan {
  int type = -1, blck = 0, bsz = 0;
  std::vector<Step> steps;  // bsz steps in decode order
  int nmodels = 0, ncoded = 0, nraw = 0;
  std::vector<Choice> choice;  // per class of the spec
};
// estimated encoded size of a plan in bits (choose_plan's per-class statistics, frequency tables included)
double plan_bits(const Plan& p);

// Frequency tables: freq[m][256], each sums to 1 << pbits (or is all zero for an unused model)
struct Models {
  std::vector<uint16_t> freq;  // [nmodels][256], each sums to 1 << pbits
  int n = 0;
  int pbits = kProbBits;       // kProbBits or kProbBitsHi
};

// Gather per-class statistics of a tensor (nblocks blocks of spec.bsz bytes) and choose the plan for a budget of
// coded steps per raw byte (<= 0: no limit). pbits: probability precision, 0 = the cheaper of kProbBits and
// kProbBitsHi (the latter only with <= kMaxModelsHi models; context classes may fall back to order-0 for it).
Plan choose_plan(const Spec& s, const uint8_t* data, size_t nblocks, double budget, Models* models, int threads,
                 int pbits = kProbBits);
// ... from statistics gathered elsewhere (on the GPU: ggz_gpu.h gather)
struct Stats {
  std::vector<std::vector<uint64_t>> h0, hc;  // per class: [256], and with a context [cmask + 1][256] (else empty)
};
Plan choose_plan(const Spec& s, const Stats& st, size_t nblocks, double budget, Models* models, int pbits = kProbBits);

// Tensor code: chunks of up to 32 * L blocks
struct Code {
  std::vector<uint8_t> bytes;    // chunks, each 4-byte aligned
  std::vector<uint64_t> off;     // chunk offsets (nchunks + 1)
  int L = 0;
  size_t nblocks = 0;
  size_t chunk_blocks() const { return (size_t)kLanes * L; }
  size_t nchunks() const { return off.size() - 1; }
};
void encode(const Plan& p, const Models& m, const uint8_t* data, size_t nblocks, int L, Code* out, int threads);
// CPU reference decoder (same algorithm as the GPU): one chunk -> nblk * bsz bytes; false on a corrupt chunk
bool decode_chunk(const Plan& p, const Models& m, const uint8_t* chunk, size_t chunk_bytes, int nblk, uint8_t* out);
bool decode_chunk(const Plan& p, const uint8_t* sym, const uint32_t* fc, const uint8_t* chunk, size_t chunk_bytes,
                  int nblk, uint8_t* out, int pbits = kProbBits);  // tables from make_luts

// decode LUTs: per model, sym[1 << pbits] (u8) and fc[256] (freq | cum << 16) (CPU decoder)
void make_luts(const Models& m, std::vector<uint8_t>* sym, std::vector<uint32_t>* fc);
// GPU decode table: per model [1 << pbits] u32 = sym | freq << 8 | (slot - cum) << 20 (12-bit fields)
std::vector<uint32_t> gpu_lut(const Models& m);

// GPU encoder's tables: per model [256] freq | cum << 16
std::vector<uint32_t> enc_tables(const Models& m);
// bytes of a chunk of nblk blocks whose rANS words number `words`
size_t chunk_bytes(const Plan& p, int nblk, size_t words);

double table_bits(const uint64_t* hist);  // estimated serialized size of one table

struct Run {
  int start = 0, len = 0;
};
std::vector<Run> raw_runs(const Plan& p);  // ascending
std::vector<int> raw_positions(const Plan& p);  // raw positions ascending (= rank order)
// byte offset, in a group's raw region of n blocks x m raw bytes, of raw byte `rank` of block l
inline size_t raw_at(int n, int m, int rank, int l) {
  const int q = m >> 2;
  return rank < 4 * q ? 4 * ((size_t)n * (rank >> 2) + l) + (rank & 3) : 4 * (size_t)n * q + (size_t)n * (rank - 4 * q) + l;
}
// Payload of a chunk of whole groups: k = min(3 * kStates, bsz) bytes of each block of the last group ride in the
// lanes' initial encoder states (state t carries payload bytes [3t, 3t + 3)): first the last kc = min(k, ncoded)
// coded steps (not rANS-coded in the last group), then the last kr = k - kc raw bytes (raw order: runs ascending).
struct Payload {
  int k = 0, kc = 0, kr = 0;
  std::vector<int> lastlen;  // run lengths in the last group
  std::vector<int> pos;      // block positions of payload bytes 0..k-1
};
Payload payload(const Plan& p, const std::vector<Run>& runs, bool full_groups);
inline size_t words_offset(size_t raw_bytes) { return (4 * kLanes * kStates + raw_bytes + 15) & ~(size_t)15; }

// Tier policy (measured on gfx1201, see README.md): the plan a tensor gets for the data-path tier it is expected to
// live in. A fetch of S bytes over a link of W bytes/s saves (1 - ratio) S / W and costs the decode latency of its last
// chunk, so a tier whose reads are on demand stays raw unless S >> t_chunk W / (1 - ratio).
enum class Tier {
  kVram,          // read by the GEMV every token: raw
  kRamOnDemand,   // fetched over PCIe when routed, latency-critical: raw
  kRamStream,     // prefetched / streamed over PCIe with GPU time to spare: every class that saves bits
  kRamStreamBusy, // streamed while the GPU is the bottleneck: a few classes (decoder at the memory roofline)
  kNvme,          // read from disk or loaded once: every class, large chunks (state overhead / 4)
};
struct TierPlan {
  bool raw = true;    // store the GGUF bytes as they are
  double budget = 0;  // choose_plan budget (0 = no limit)
  int L = 16;         // blocks per lane per chunk
};
TierPlan tier_plan(Tier t);
constexpr double kMinGain = 0.005;  // keep a tensor raw when its code saves less than this fraction
}  // namespace korat::ggz
