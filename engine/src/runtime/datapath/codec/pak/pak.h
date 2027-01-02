// Compressed model files: FILE.korat holds every byte of FILE (safetensors, GGUF), without loss, in less room. It is the
// model from then on: a loader that is asked for FILE reads FILE.korat where there is one, and FILE need not exist any more.
//
// To everything above, a compressed file is the original: names, offsets and rows are FILE's, and a read of bytes
// [off, off + n) of FILE (uploader.cpp) fetches the coded chunks they lie in and has the GPU decode them. No CPU decodes.
//
// The coding is ggz's (../ggz/ggz.h: static rANS over the bytes of a unit, the units of ../wz for every weight format):

// streams are laid out (32 lanes, 4 states a lane) is the GPU architecture's: Head::codec names it, the kernel library has its
// decoder and encoder (ggz_gpu.h).
//
// File (integers little endian):
//   [0, 4096)   Head | the original's file name (UTF-8)
//   data        extents of the original's bytes as they are, and coded parts (up to kPart bytes of a tensor); each part begins at a
//               multiple of 4096 (extents one after the other: of 16)
//   directory   Extent[nraw] | Part[nparts] | the parts' heads: steps (6 bytes each: ggz::Step) | u16 freq[nmodels][256] |
//               u32 chunk[nchunks + 1] in 16 bytes from the part's data on | tail: the bytes past its last whole unit
#pragma once
#include <hip/hip_runtime.h>
#include <hip/hip_runtime.h>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>
#include "runtime/datapath/codec/ggz/ggz.h"

namespace korat::pak {

constexpr const char* kExt = ".korat";
constexpr uint32_t kVersion = 1;
constexpr uint32_t kRans32x4 = 1;                // Head::codec: ggz with 32 lanes, 4 states a lane (RDNA4's waves)
constexpr size_t kAlign = 4096;
constexpr size_t kPart = (size_t)64 << 20;       // bytes of a tensor under one set of tables, at most
constexpr size_t kMinCoded = (size_t)64 << 10;   // smaller tensors stay as they are

struct Hash {
  uint64_t a = 0, b = 0;
  bool operator==(const Hash& o) const { return a == o.a && b == o.b; }
};
// Of a file: every 8 MiB piece's hash, hashed again in order (so pieces can be hashed in any order, on many threads)
constexpr size_t kHashPiece = (size_t)8 << 20;
Hash hash_piece(const uint8_t* p, size_t n);
Hash hash_all(const std::vector<Hash>& pieces, uint64_t bytes);
std::string hex(const Hash& h);

struct Head {
  char magic[8];        // "KORATPAK"
  uint32_t version, codec;
  uint64_t src_bytes;   // the original's size
  Hash src_hash;        // hash_all of its bytes: what tells whether a file has been compressed already
  int64_t src_mtime;    // its modification time, ns since 1970 (a file with this size and time is taken for the original)
  uint64_t bytes;       // this file's size
  uint64_t dir_off, dir_bytes;
  Hash dir_hash;        // hash_piece of the directory
  uint64_t head_bytes;  // the original's bytes before its first tensor: the first extent holds them
  uint32_t nraw, nparts;
  uint32_t name_bytes, flags;
};
struct Extent {
  uint64_t src, bytes, at;  // the original's [src, src + bytes) lies at `at`
};
struct Part {
  uint64_t src, bytes, at, coded;   // the original's [src, src + bytes) is coded in [at, at + coded)
  uint64_t head;                    // its head, from the first head on
  uint64_t nunits;
  uint32_t bsz, L, nmodels, pbits, tail, nchunks;
  int32_t type;
  uint32_t pad;
};
static_assert(sizeof(Head) == 112 && sizeof(Extent) == 24 && sizeof(Part) == 80, "the file's layout");

// A compressed file, open. Its directory is checked once; reads may come from any thread.
struct File {
  std::string path, name;  // name: the original's
  Head h{};
  int fd = -1, fd_direct = -1;
  std::vector<Extent> raw;
  std::vector<Part> parts;
  std::vector<uint8_t> dir;
  const uint8_t* heads = nullptr;
  const uint8_t* steps(const Part& p) const { return heads + p.head; }
  const uint16_t* freq(const Part& p) const { return (const uint16_t*)(steps(p) + ((6 * (size_t)p.bsz + 7) & ~(size_t)7)); }
  const uint32_t* chunks(const Part& p) const { return (const uint32_t*)(freq(p) + 256 * (size_t)p.nmodels); }
  const uint8_t* tail(const Part& p) const { return (const uint8_t*)(chunks(p) + p.nchunks + 1); }
  static size_t head_size(const Part& p) { return (((6 * (size_t)p.bsz + 7) & ~(size_t)7) + 512 * (size_t)p.nmodels + 4 * ((size_t)p.nchunks + 1) + p.tail + 7) & ~(size_t)7; }
  ~File();
};
std::shared_ptr<const File> open(const std::string& path);  // FAILs with what is wrong with it
bool read_head(const std::string& path, Head* h, std::string* name = nullptr);  // false: no compressed file

// What holds the model `path` names: path + ".korat" where that is of the file at path or there is no such file any more,
// else path. (A file written over since then is another model: its size or time differs.)
std::string stands_for(const std::string& path);
// A model named `path` is there, as itself or compressed
bool there(const std::string& path);
uint64_t bytes_of(const std::string& path);  // the model's size, not the compressed file's; 0: not there
// What a folder's file is called as a model: FILE of FILE.korat. "": a compressed file whose original lies beside it (listed as that)
std::string model_name(const std::string& path);
// The original's bytes [off, off + n) where they lie as they are, one after another: the offset in this file; false: they are coded
bool plain(const File& f, size_t off, size_t n, uint64_t& at);

// ---- reading (on the GPU; pak_read.cpp) ----
// The original's [off, off + n), n at most kReadMost, into host memory. populate: by way of the page cache
constexpr size_t kReadMost = (size_t)8 << 20;
void read(const File& f, size_t off, size_t n, uint8_t* to, bool populate = false);
// ... of any length, on several threads
void read_all(const File& f, size_t off, size_t n, uint8_t* to);
// ... on the device, then `place` queues on the stream it is given what takes them from there to their destination. Returns when
// that is done
void read_device(const File& f, size_t off, size_t n, bool populate, const std::function<void(const uint8_t* at, hipStream_t st)>& place);
// ... in two halves, for who reads ahead of a place on the card: the coded bytes into `buf` (page-locked, at a page, kFetchRoom bytes), and later, any thread, the rest
constexpr size_t kFetchRoom = ((size_t)10 << 20) + 8192;
struct Fetched;
std::shared_ptr<const Fetched> fetch_ahead(const File& f, size_t off, size_t n, bool populate, uint8_t* buf);
void read_device(const File& f, size_t off, size_t n, bool populate, uint8_t* buf, const Fetched& there, const std::function<void(const uint8_t* at, hipStream_t st)>& place);

// What decoding takes on this GPU: one launch of n bytes of weights takes about latency + n / rate. Measured on the RX 9070 XT; for
// every other RDNA4 card worked out from its size
struct Cost {
  double latency;  // s
  double rate;     // bytes of weights / s
  bool measured;
};
Cost decode_cost();
Cost measure(const std::string& packed);  // the same, timed on a file's chunks

// ---- making one (pak_make.cpp) ----
struct Made {
  uint64_t src = 0, out = 0;
  Hash hash;
  bool already = false;  // it was there
  double seconds = 0;
};
struct Ask {
  bool drop = false;     // the original goes once the compressed file, read back from the drive, has given every one of its bytes
  std::function<void(uint64_t done, uint64_t all)> progress;
  std::function<bool()> stop;  // cancelled: what was written is gone again, FAILs "cancelled"
};
// src -> src + ".korat", written beside and moved into place when it is whole and every part has been decoded and compared. Bytes that
// do not pay stay as they are. FAILs: no room on the drive, another kind of file, a file that would gain less than 1 %
Made make(const std::string& src, const Ask& ask);
Hash hash_file(const std::string& path);
void restore(const std::string& packed, const std::string& to);  // the original again

}  // namespace korat::pak
