// The trunk's operating-system layer: files with positional reads from many threads, read-only mappings, reads past
// the page cache, memory status and the OS's pressure signal, the GPU memory budgets the OS hands out, the user's
// cache folder, the process. One implementation per OS (os.cpp); the data path's policies above it are the same code
// everywhere. Where an OS lacks something (Windows: a read that takes only what the page cache holds) the call says
// so and the caller takes its other branch.
//
// Paths are UTF-8 on every OS (Windows: converted to UTF-16 for the system calls; the programs also run with the
// UTF-8 code page, see cmake/korat.manifest, so fopen / std::filesystem take UTF-8 too).
#pragma once
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <string>

namespace korat::os {

// ---- start-up ----
// First thing in main(): stdin / stdout in binary mode (stdout carries the protocol). On Windows also the DLL search
// path: the GPU module (korat-gpu.dll) and the GPU runtime it carries load from KORAT_GPU_MODULE (a folder), else
// from the program's own folder, never from the system's copies (the AMD driver puts its own amdhip64 in System32).
void init();
const char* name();  // "linux" / "windows"

// ---- files ----
// A descriptor that takes positional reads and writes from many threads at once: a POSIX file descriptor; on Windows
// a C runtime descriptor over a handle opened for overlapped I/O (one handle, many reads in flight).
// direct: past the page cache (O_DIRECT / FILE_FLAG_NO_BUFFERING: offsets, sizes and buffers 4 KB aligned); -1 when
// the file cannot be opened (or the file system refuses direct I/O)
int open_read(const std::string& path, bool direct = false);
int create(const std::string& path);  // write-only, truncated (converted stores, outputs)
// An anonymous read-write file in `dir` that is gone when closed, also when the process dies (Linux: unlinked at once;
// Windows: delete-on-close, sparse, so writes at any offset cost no zero-filling). The spill file.
int open_anon(const std::string& dir, const std::string& stem, bool direct);
void close(int fd);
int64_t pread(int fd, void* dst, size_t n, uint64_t off);  // bytes read (0: end of file), -1: error (see error())
int64_t pwrite(int fd, const void* src, size_t n, uint64_t off);
// The leading bytes of [off, off + n) that the page cache holds, without waiting for storage (Linux: preadv2
// RWF_NOWAIT). -1 when none are cached or the OS has no such read (Windows); then the caller reads past the cache.
int64_t pread_cached(int fd, void* dst, size_t n, uint64_t off);
bool resize(int fd, uint64_t bytes);
bool flush(int fd);  // written bytes to storage
bool flush(FILE* f);  // a stdio stream's (after fflush) to storage
int64_t tell(FILE* f);  // a stdio stream's position, 64-bit (ftell is 32-bit on Windows)
bool seek(FILE* f, int64_t off);  // from the start
uint64_t size(int fd);
bool interrupted();  // the last call was interrupted (EINTR): repeat it
bool refused();      // the last direct read was refused for its alignment (EINVAL / ERROR_INVALID_PARAMETER)
std::string error();  // the last error in words
enum class Advice { Normal, Sequential, Random };
void advise(int fd, uint64_t off, uint64_t len, Advice a);  // read-ahead hint (posix_fadvise; Windows: none)

// read-only mapping of a whole file (nullptr when it cannot be mapped)
const uint8_t* map(int fd, size_t bytes);
void unmap(const uint8_t* p, size_t bytes);
void advise(const void* p, size_t bytes, Advice a);  // madvise; Windows: none

// ---- folders ----
// the last path separator ('/', on Windows also '\\'), npos when there is none
size_t last_sep(const std::string& path);
std::string dir_of(const std::string& path);  // up to the last separator ("" when there is none)
bool is_dir(const std::string& path);
std::string cache_dir();  // Linux $XDG_CACHE_HOME or ~/.cache; Windows %LOCALAPPDATA%; "" when there is none
bool in_ram(const std::string& dir);  // tmpfs / ramfs / a RAM disk: spilling there frees nothing

// ---- host memory ----
struct Mem {
  size_t total = 0;  // physical memory
  // what the OS can hand out without taking it from someone: Linux MemAvailable; Windows available physical memory
  // (free + standby), at most the commit headroom (Windows refuses commits past RAM + page file rather than paging)
  size_t avail = 0;
};
Mem mem();
// The OS's memory pressure signal. wait(ms) returns after ms or earlier when it fires (Linux: PSI "some 150 ms in
// 2 s"; Windows: the low-memory resource notification); without one it sleeps.
class Pressure {
 public:
  Pressure();
  ~Pressure();
  Pressure(const Pressure&) = delete;
  Pressure& operator=(const Pressure&) = delete;
  void wait(int ms);

 private:
  intptr_t h_ = -1;
};

// ---- GPU memory the OS hands this process ----
// Windows (WDDM) gives every process a budget of the GPU's memory ("local": VRAM) and of the system memory the GPU
// reaches ("non-local": pinned / shared memory, by default about half the RAM). Past its local budget the OS does not
// fail allocations, it moves them to system memory behind the process's back (and the kernels then read over PCIe);
// so on Windows the engine plans with the budget, not the card's size. Linux: known = false (the driver has no such
// budget; hipMemGetInfo is the truth).
struct GpuBudget {
  bool known = false;
  size_t local_budget = 0, local_used = 0;
  size_t shared_budget = 0, shared_used = 0;
};
// luid: the adapter's LUID (hipDeviceProp_t::luid); set once by the runtime when it picks the GPU
void gpu_bind(const char luid[8]);
GpuBudget gpu_budget();

// ---- process ----
int pid();
void set_env(const char* name, const char* value);
bool stdin_ready(int ms);  // stdin has bytes (or its end) to read within ms (-1: wait for it)
int64_t read_stdin(void* dst, size_t n);  // what is there, at least one byte; 0 at the end

}  // namespace korat::os
