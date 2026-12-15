// x16: lossless compression of bf16 weights (offline encode, GPU decode).
//
// A bf16 value = sign | 8-bit exponent | 7-bit mantissa. Sign and mantissa are incompressible noise (7.97 bits of
// entropy measured on Qwen4 experts) and are stored raw as one byte (sign << 7 | mantissa); the exponent carries
// ~2.6 bits of information and is coded with rANS (12-bit probabilities, 32-bit states, 16-bit renormalisation)
// against a static frequency table shared by a whole tensor (one table per layer and matrix kind costs nothing
// measurable against per-expert tables). Result: ~10.6 bits per weight (66%).
//
// Data is cut into blocks of up to 16384 elements; a block holds 32 interleaved rANS streams (element i belongs to
// stream i % 32): one GPU wave decodes 32 elements per step, renormalisation words are read in lane order
// (ballot + popcount), so the encoder emits them in exactly the reverse order. Blocks are independent; a "group"
// of consecutive blocks (an expert's matrix, a run of embedding rows) starts 4 KiB aligned so it can be read with
// one O_DIRECT request.
//
// File: header, tables (u16 freq[256] each), per-block table ids, per-block offsets (u64, from the data start),
// data. Block: u32 nwords | u32 flags (bit 0: exponent plane stored raw) | u32 state[32] | u8 sm[n] |
// u16 words[nwords] (or u8 exp[n] when raw), padded to 16 bytes.
#pragma once
#include <cstdint>
#include <string>
#include <vector>

namespace korat::x16 {

constexpr int kProbBits = 12;
constexpr uint32_t kProbScale = 1u << kProbBits;
constexpr uint32_t kL = 1u << 16;
constexpr int kLanes = 32;
constexpr int kBlock = 16384;
constexpr int kHdr = 8 + 4 * kLanes;  // block header bytes (136)

struct Table {
  uint16_t freq[256];
  uint16_t cum[257];
};
// frequencies from a histogram (every present symbol gets >= 1, sum = 4096, max <= 4095)
Table make_table(const uint64_t hist[256]);
void exp_hist(const uint16_t* x, size_t n, uint64_t hist[256]);
// decode LUT entry per slot: sym | freq << 8 | (slot - cum) << 20
std::vector<uint32_t> make_lut(const Table& t);

// one block (n % 32 == 0, n <= kBlock) -> bytes appended to out (padded to 16)
void encode_block(const uint16_t* x, int n, const Table& t, std::vector<uint8_t>& out);
// CPU reference decoder
void decode_block(const uint8_t* blk, int n, const Table& t, uint16_t* out);
void decode_block_lut(const uint8_t* blk, int n, const uint32_t* lut, uint16_t* out);

struct FileHeader {
  char magic[8];          // "MWX16v1\0"
  uint64_t n_elems;
  uint32_t block_elems;   // kBlock
  uint32_t n_blocks;
  uint32_t n_tables;
  uint32_t group_blocks;  // blocks per aligned group
  uint64_t data_off;      // file offset of the data
  int64_t shape[4];
  uint32_t ndim;
  uint32_t pad;
};

// Encode a whole tensor (bf16 [n]) into a file: one table, groups of `group_blocks` blocks starting 4 KiB aligned
// (0 = no alignment).
// Multi-threaded. Returns compressed bytes.
// `block`: elements per block (multiple of 32, <= kBlock; small blocks for random row access).
size_t write_file(const std::string& path, const uint16_t* x, size_t n, const std::vector<int64_t>& shape, int group_blocks,
                  int threads, int block = kBlock);

// Parsed file: header, tables, block offsets (the data itself is read by the caller).
struct File {
  std::string path;
  FileHeader h{};
  std::vector<Table> tables;
  std::vector<uint8_t> btab;
  std::vector<uint64_t> boff;  // n_blocks + 1
  int fd = -1;
  void open(const std::string& p);
  ~File();
  uint64_t group_begin(int g) const { return boff[(size_t)g * h.group_blocks]; }
  uint64_t group_end(int g) const;
  int block_n(int b) const;  // elements in block b
};
// CPU decode of the whole file (verification)
std::vector<uint16_t> decode_file(const File& f);

}  // namespace korat::x16
