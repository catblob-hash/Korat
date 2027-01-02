// wz: offline, numerically lossless compression of whole model files (safetensors / GGUF) in every common
// weight-quantisation format. One coder serves all of them: the ggz byte-unit rANS coder (../ggz/ggz.h) with its CPU
// reference decoder and its gfx1201 GPU decoder.
//
// Formats. Every tensor is classified from its dtype, name, neighbours and quantisation metadata (detect.cpp) into
//   - a ggml block type (GGUF Q*/IQ*/TQ*/MXFP4/NVFP4 ...): the unit is the ggml block, classes from ggz::spec();
//   - an element format of width 1 / 2 / 4 / 8 bytes (fp32 / fp16 / bf16 / fp8 e4m3 / e5m2 / int8 / uint8 / packed
//     int4 or E2M1 nibble pairs / e8m0 or e4m3 block scales / int32 / int64 ...): units of 68 bytes (72 for 8-byte
//     elements; ggz::unit_bytes) of whole elements, classes = byte lanes (ggz::spec_elem); 1-byte codes and scales
//     also with a previous-byte context (ggz::spec_bytes_prev).
//   The candidate specs of a tensor are all evaluated on its statistics; the cheapest one is encoded.
//
// Lossless. "Value" mode (the default) may canonicalise signed zero, and only that, in tensors positively identified
// as float codes: -0 -> +0 for fp64 / fp32 / fp16 / bf16, fp8 0x80 -> 0x00, E2M1 nibble 8 -> 0 (NVFP4 / MXFP4 /
// bnb fp4 codes, GGUF MXFP4 / NVFP4 blocks). Decoded values compare equal to the original ones (IEEE -0 == +0);
// integer codes are never touched (int4 nibble 8 is -8). "Exact" mode keeps every bit. Tensors that save less than
// ggz::kMinGain, tensors under kMinCoded bytes and bytes outside tensors (headers, padding) are stored as they are.
//
// File (all integers little endian):
//   [0, 4096)  FileHdr
//   regions    one per tensor, each starting 4 KiB aligned (one O_DIRECT read fetches a tensor):
//              raw: the tensor's bytes as they are;
//              coded: RegHdr | Step[bsz] (6 bytes: pos, coded, model, csrc, cshift, cmask) | u16 freq[nmodels][256]
//                     (each sums to 1 << RegHdr::pbits, 10 or 12) |
//                     u64 chunk_off[nchunks + 1] (from chunks_off) | (16-aligned) ggz chunks | tail bytes (the
//                     tensor's last bytes % bsz, raw)
//   gap bytes  the source bytes not covered by any tensor (header, padding), concatenated in GapRec order
//   directory  TRec[ntensors] | GapRec[ngaps] | labels (NUL-terminated) | names (NUL-terminated)
// unpack writes every gap and every decoded tensor back at its source offset: the source file again (exact mode), or
// the source with canonical zeros in the coded float tensors (value mode).
#pragma once
#include <cstdint>
#include <map>
#include <string>
#include <vector>
#include "runtime/datapath/codec/ggz/ggz.h"

namespace korat::wz {

constexpr size_t kAlign = 4096;
constexpr size_t kMinCoded = 64 << 10;  // smaller tensors stay raw (tables + chunk states would eat the gain)

// value-mode canonicalisation of a tensor's bytes (which bits are a signed zero)
enum Canon : uint8_t {
  kNone = 0,
  kSign16 = 1,  // fp16 / bf16 elements: 0x8000 -> 0
  kSign32 = 2,  // fp32: 0x80000000 -> 0
  kSign64 = 3,  // fp64
  kByte80 = 4,  // fp8 e4m3 / e5m2 codes, e4m3 block scales: 0x80 -> 0
  kNib8 = 5,    // E2M1 nibble pairs: nibble 8 -> 0
  kGgMxfp4 = 6, // ggml MXFP4 blocks (17 bytes): nibbles of bytes 1..16
  kGgNvfp4 = 7, // ggml NVFP4 blocks (36 bytes): nibbles of bytes 4..35 (the UE4M3 scales are unsigned)
};
const char* canon_name(int c);
// canonicalise n bytes in place; returns the number of changed elements (nibbles for kNib8)
size_t canonicalise(int canon, uint8_t* p, size_t n);
// count of elements that canonicalise() would change
size_t count_negzero(int canon, const uint8_t* p, size_t n);

// A tensor of a source file and what it is
struct Tensor {
  std::string name;
  std::string dtype;            // safetensors dtype, or the ggml type name (GGUF)
  std::vector<int64_t> shape;
  uint64_t off = 0, bytes = 0;  // in the source file
  int gg = -1;                  // ggml block type (width 0), else -1
  int width = 1;                // element width in bytes for element formats; 0 = ggml block
  int canon = kNone;            // value-mode canonicalisation
  bool scale = false;           // block-scale bytes: previous-byte context candidates too
  bool raw = false;             // never coded (unknown layout)
  std::string label;            // quantisation scheme + role, e.g. "nvfp4 codes", "gguf Q4_K", "bf16"
};

enum SrcKind : uint32_t { kSrcRaw = 0, kSrcSafetensors = 1, kSrcGguf = 2 };
struct Source {
  SrcKind kind = kSrcRaw;
  uint64_t size = 0;
  std::vector<Tensor> t;  // in file order
};
// Parse a mapped file's header and classify every tensor (detect.cpp). Tensors overlapping each other or the end of
// the file are an error; tensors of unknown size become raw gaps.
Source scan(const uint8_t* p, size_t size, const std::string& path);

// candidate specs of a tensor (the cheapest by plan_bits is encoded)
std::vector<ggz::Spec> candidates(const Tensor& t);

// ---- on-disk structures ----
struct FileHdr {
  char magic[8];         // "MWZv1\0\0\0"
  uint32_t version;      // 1
  uint32_t flags;        // bit 0: value mode
  uint64_t src_size;
  uint32_t src_kind;     // SrcKind
  uint32_t ntensors;
  uint32_t ngaps;
  uint32_t nlabels;
  uint64_t dir_off, dir_bytes;
  uint64_t gap_off, gap_bytes;
  uint32_t L;            // the tier's blocks per lane per chunk (element formats scale it by 128 / unit: RegHdr::L)
  float budget;          // ggz budget (0 = none)
  uint64_t src_tensor_bytes, coded_bytes;  // statistics: bytes of all tensors / of their regions
};
struct TRec {
  uint64_t src_off, src_bytes;
  uint64_t reg_off, reg_bytes;
  uint32_t name_off, label;  // offsets into the directory's name table / index into the labels
  int32_t gg;
  uint8_t width, canon, coded, pad;
  uint64_t negzero;          // value mode: elements canonicalised in this tensor
};
struct GapRec {
  uint64_t src_off, len, data_off;  // data_off: from FileHdr::gap_off
};
struct RegHdr {
  char magic[4];  // "WZR1"
  uint32_t bsz, ncoded, nraw, nmodels, L, tail, spec_type;
  uint32_t pbits, pad;  // probability precision of the tables (ggz::Models::pbits)
  uint64_t nunits, nchunks;
  uint64_t steps_off, freq_off, choff_off, chunks_off, tail_off;  // from the region start
};
static_assert(sizeof(FileHdr) == 96, "FileHdr layout");
static_assert(sizeof(TRec) == 56, "TRec layout");
static_assert(sizeof(RegHdr) == 96, "RegHdr layout");

// ---- encoding ----
struct Options {
  bool value = true;       // value mode (canonical signed zero) instead of exact
  ggz::Tier tier = ggz::Tier::kNvme;
  int threads = 12;
  bool verify = true;      // CPU-decode every chunk after encoding and compare
  std::string only;        // only tensors whose name contains this (others raw)
};
// one tensor's coded region in memory (or raw)
struct Region {
  bool coded = false;
  std::vector<uint8_t> bytes;  // coded: the full region (RegHdr ...); raw: empty (the source bytes are used)
  uint64_t negzero = 0;
  ggz::Plan plan;             // coded: the plan (for the GPU decoder)
  ggz::Models models;
  double est_bits = 0;        // plan_bits of the chosen spec
  double enc_s = 0, ver_s = 0;
  bool ok = true;              // CPU verification result
};
// Encode one tensor's bytes (canonicalised first in value mode). Never throws on data; returns a raw region when
// coding does not pay.
Region encode_tensor(const Tensor& t, const uint8_t* src, const Options& o);

struct PackStats {
  uint64_t src = 0, out = 0;
  std::map<std::string, std::pair<uint64_t, uint64_t>> by_label;  // label -> (source bytes, region bytes)
  int bad = 0;                                                     // tensors whose CPU verification failed
};
// Pack a file. Throws korat::Error-like std::runtime_error on I/O or verification failures.
PackStats pack(const std::string& in, const std::string& out, const Options& o, bool quiet = false);

// ---- decoding ----
struct Archive {
  int fd = -1;
  const uint8_t* map = nullptr;
  size_t size = 0;
  FileHdr h{};
  std::vector<TRec> t;
  std::vector<GapRec> gaps;
  std::vector<std::string> labels, names;
  bool open(const std::string& path, std::string* err);
  ~Archive();
  const uint8_t* region(size_t i) const { return map + t[i].reg_off; }
};
// a coded region parsed (pointers into the mapping)
struct RegView {
  const RegHdr* h = nullptr;
  ggz::Plan plan;
  ggz::Models models;
  const uint64_t* choff = nullptr;
  const uint8_t* chunks = nullptr;
  const uint8_t* tail = nullptr;
};
bool parse_region(const uint8_t* reg, size_t bytes, RegView* v, std::string* err);
// CPU decode of a tensor (coded or raw) into out (src_bytes); false on a corrupt region
bool decode_tensor(const Archive& a, size_t i, uint8_t* out, int threads);
bool decode_region(const RegView& v, uint8_t* out, int threads);  // coded region -> nunits * bsz + tail bytes
// Unpack a whole archive into a file
void unpack(const std::string& in, const std::string& out, int threads);

}  // namespace korat::wz
