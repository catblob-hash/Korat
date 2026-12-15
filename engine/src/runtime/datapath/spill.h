// Data path: the spill file, the NVMe tier of bytes that RAM gives back and no model file holds (converted or
// LoRA-edited weight images, K / V moved out of VRAM).
#pragma once
#include <cstdint>
#include <map>
#include <mutex>
#include <string>

namespace korat::datapath {

// where spill files go: KORAT_SPILL_DIR, else <cache>/korat/spill (os::cache_dir: ~/.cache, Windows %LOCALAPPDATA%); ""
// when there is none or it is a RAM file system
// (spilling RAM to RAM frees nothing)
std::string spill_dir();

// An anonymous file in spill_dir(), created on first use and gone with the process (os::open_anon), read and written
// past the page cache where the file system allows it. Callers with their own layout write at their offsets; the others take extents from
// alloc(). Buffers are 4 KB aligned; lengths are rounded up to 4 KB.
class SpillFile {
 public:
  explicit SpillFile(std::string name) : name_(std::move(name)) {}
  ~SpillFile() { reset(); }
  SpillFile(const SpillFile&) = delete;
  SpillFile& operator=(const SpillFile&) = delete;
  bool open();  // false when there is no spill directory (or the file cannot be made)
  bool is_open() const { return fd_ >= 0; }
  // an extent of `bytes`, first fit; -1 when there is no file or the disk would keep less than 4 GB free
  int64_t alloc(size_t bytes);
  void release(int64_t off, size_t bytes);
  void write(uint64_t off, const void* src, size_t bytes);
  void read(uint64_t off, void* dst, size_t bytes);  // in parallel 4 MB parts (an NVMe needs many reads in flight)
  void reset();  // the file closed (and so deleted), extents forgotten

 private:
  std::string name_;
  int fd_ = -1;
  std::mutex mu_;  // the extents
  uint64_t end_ = 0;
  std::map<uint64_t, uint64_t> free_;  // offset -> length
};

}  // namespace korat::datapath
