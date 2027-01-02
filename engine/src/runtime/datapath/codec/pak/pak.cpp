// Compressed model files: the hash, the directory, which file stands for a model (pak.h).
#include "runtime/datapath/codec/pak/pak.h"
#include <sys/stat.h>
#include <algorithm>
#include <cstring>
#include <filesystem>
#include "core/common.h"
#include "core/os.h"

namespace korat::pak {
namespace {

inline uint64_t rotl(uint64_t x, int r) { return x << (r & 63) | x >> (-r & 63); }
constexpr uint64_t P1 = 0x9E3779B185EBCA87ull, P2 = 0xC2B2AE3D27D4EB4Full, P3 = 0x165667B19E3779F9ull;
inline uint64_t mix(uint64_t h) {
  h ^= h >> 33;
  h *= P2;
  h ^= h >> 29;
  h *= P3;
  return h ^ h >> 32;
}

bool read_all_of(int fd, void* to, size_t n, uint64_t off) {
  uint8_t* p = (uint8_t*)to;
  while (n) {
    const int64_t r = os::pread(fd, p, n, off);
    if (r < 0 && os::interrupted()) continue;
    if (r <= 0) return false;
    p += r, n -= (size_t)r, off += (uint64_t)r;
  }
  return true;
}

}  // namespace

// Eight lanes of 64 bits, each a word at a time as xxHash64 mixes them, folded into two words with different weights
Hash hash_piece(const uint8_t* p, size_t n) {
  uint64_t v[8];
  for (int i = 0; i < 8; i++) v[i] = P1 * (uint64_t)(i + 1) ^ rotl(P3, 7 * i);
  size_t i = 0;
  for (; i + 64 <= n; i += 64) {
    uint64_t w[8];
    memcpy(w, p + i, 64);
    for (int k = 0; k < 8; k++) v[k] = rotl(v[k] + w[k] * P2, 31) * P1;
  }
  if (i < n) {
    uint64_t w[8] = {};
    memcpy(w, p + i, n - i);
    for (int k = 0; k < 8; k++) v[k] = rotl(v[k] + w[k] * P2, 31) * P1;
  }
  Hash h{(uint64_t)n * P1, ~(uint64_t)n * P3};
  for (int k = 0; k < 8; k++) {
    h.a = (h.a ^ mix(v[k])) * P1 + P3;
    h.b = rotl(h.b ^ mix(v[k] + P2 * (uint64_t)(k + 1)), 27) * P2 + P1;
  }
  return {mix(h.a), mix(h.b)};
}
Hash hash_all(const std::vector<Hash>& pieces, uint64_t bytes) {
  Hash h = hash_piece((const uint8_t*)pieces.data(), pieces.size() * sizeof(Hash));
  h.a = mix(h.a ^ bytes * P1);
  h.b = mix(h.b + bytes * P2);
  return h;
}
std::string hex(const Hash& h) { return strf("%016llx%016llx", (unsigned long long)h.a, (unsigned long long)h.b); }

bool read_head(const std::string& path, Head* h, std::string* name) {
  const int fd = os::open_read(path);
  if (fd < 0) return false;
  uint8_t b[kAlign];
  const bool ok = os::size(fd) >= kAlign && read_all_of(fd, b, sizeof b, 0);
  const uint64_t size = os::size(fd);
  os::close(fd);
  if (!ok) return false;
  memcpy(h, b, sizeof *h);
  // (cut short, by a copy that broke off: none)
  if (memcmp(h->magic, "KORATPAK", 8) || h->bytes != size || h->name_bytes > kAlign - sizeof *h) return false;
  if (name) name->assign((const char*)b + sizeof *h, h->name_bytes);
  return true;
}

File::~File() {
  os::close(fd_direct);
  os::close(fd);
}

std::shared_ptr<const File> open(const std::string& path) {
  auto f = std::make_shared<File>();
  f->path = path;
  if (!read_head(path, &f->h, &f->name)) FAIL("%s: not a compressed model of Korat, or cut short", path.c_str());
  const Head& h = f->h;
  if (h.version != kVersion || h.codec != kRans32x4) FAIL("%s: compressed by a newer Korat (version %u, coding %u)", path.c_str(), h.version, h.codec);
  auto bad = [&](const char* why) { FAIL("%s: its directory is damaged (%s)", path.c_str(), why); };
  f->fd = os::open_read(path);
  if (f->fd < 0) FAIL("cannot open %s: %s", path.c_str(), os::error().c_str());
  f->fd_direct = os::open_read(path, true);
  if (h.dir_off > h.bytes || h.dir_bytes > h.bytes - h.dir_off || h.dir_bytes < (uint64_t)h.nraw * sizeof(Extent) + (uint64_t)h.nparts * sizeof(Part)) bad("size");
  f->dir.resize(h.dir_bytes);
  if (!read_all_of(f->fd, f->dir.data(), f->dir.size(), h.dir_off)) bad("read");
  if (!(hash_piece(f->dir.data(), f->dir.size()) == h.dir_hash)) bad("hash");
  const uint8_t* d = f->dir.data();
  f->raw.resize(h.nraw);
  if (h.nraw) memcpy(f->raw.data(), d, h.nraw * sizeof(Extent));
  d += h.nraw * sizeof(Extent);
  f->parts.resize(h.nparts);
  if (h.nparts) memcpy(f->parts.data(), d, h.nparts * sizeof(Part));
  f->heads = d + h.nparts * sizeof(Part);
  // extents and parts together are the original, each byte once
  const uint64_t room = (uint64_t)(f->dir.data() + f->dir.size() - f->heads);
  size_t i = 0, k = 0;
  uint64_t at = 0;
  while (i < f->raw.size() || k < f->parts.size()) {
    if (i < f->raw.size() && f->raw[i].src == at) {
      const Extent& e = f->raw[i++];
      if (!e.bytes || e.at + e.bytes > h.dir_off) bad("an extent");
      at += e.bytes;
      continue;
    }
    if (k >= f->parts.size() || f->parts[k].src != at) bad("a gap");
    const Part& p = f->parts[k++];
    if (!p.bytes || p.at % kAlign || p.at + p.coded > h.dir_off || !p.bsz || p.bsz > (uint32_t)ggz::kMaxBsz || !p.L || p.nmodels > (uint32_t)ggz::kMaxModels || p.head % 8 || p.head > room ||
        File::head_size(p) > room - p.head || p.nunits * p.bsz + p.tail != p.bytes || (p.nunits + 32ull * p.L - 1) / (32ull * p.L) != p.nchunks || (p.pbits != (uint32_t)ggz::kProbBits && p.pbits != (uint32_t)ggz::kProbBitsHi))
      bad("a part");
    const uint32_t* c = f->chunks(p);
    if (c[0] || (uint64_t)c[p.nchunks] * 16 != p.coded) bad("a part's chunks");
    for (uint32_t j = 0; j < p.nchunks; j++)
      if (c[j + 1] <= c[j]) bad("a part's chunks");
    at += p.bytes;
  }
  if (at != h.src_bytes) bad("its end");
  return f;
}

static bool has_ext(const std::string& p) {
  const size_t k = strlen(kExt);
  return p.size() > k && p.compare(p.size() - k, k, kExt) == 0;
}

bool there(const std::string& path) {
  std::error_code ec;
  return std::filesystem::exists(std::filesystem::u8path(path), ec) || std::filesystem::exists(std::filesystem::u8path(path + kExt), ec);
}

uint64_t bytes_of(const std::string& path) {
  std::error_code ec;
  const auto n = std::filesystem::file_size(std::filesystem::u8path(path), ec);
  if (!ec && !has_ext(path)) return n;
  Head h;
  return read_head(has_ext(path) ? path : path + kExt, &h) ? h.src_bytes : 0;
}

std::string model_name(const std::string& path) {
  if (!has_ext(path)) return path;
  const std::string of = path.substr(0, path.size() - strlen(kExt));
  std::error_code ec;
  return std::filesystem::exists(std::filesystem::u8path(of), ec) ? std::string() : of;
}

bool plain(const File& f, size_t off, size_t n, uint64_t& at) {
  auto i = std::upper_bound(f.raw.begin(), f.raw.end(), off, [](size_t v, const Extent& e) { return v < e.src; });
  if (i == f.raw.begin()) return false;
  const Extent& e = *--i;
  if (off + n > e.src + e.bytes) return false;
  at = e.at + (off - e.src);
  return true;
}

std::string stands_for(const std::string& path) {
  if (has_ext(path)) return path;
  const std::string packed = path + kExt;
  Head h;
  std::error_code ec;
  if (!std::filesystem::exists(std::filesystem::u8path(packed), ec) || !read_head(packed, &h)) return path;
  const auto size = std::filesystem::file_size(std::filesystem::u8path(path), ec);
  if (ec) return packed;  // the original is gone
  int64_t t = 0;
  if (size != h.src_bytes || !os::modified(path, t) || t != h.src_mtime) return path;
  return packed;
}

}  // namespace korat::pak
