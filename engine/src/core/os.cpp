// core/os.h: Linux and Windows.
#include "core/os.h"
#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <mutex>
#include <thread>
#include <vector>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#include <winioctl.h>
#include <delayimp.h>
#include <dxgi1_4.h>
#include <fcntl.h>
#include <io.h>
#include <string>
#else
#include <cerrno>
#include <fcntl.h>
#include <poll.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/syscall.h>
#include <sys/uio.h>
#include <sys/vfs.h>
#include <unistd.h>
#endif

namespace korat::os {

size_t last_sep(const std::string& path) {
#ifdef _WIN32
  return path.find_last_of("/\\");
#else
  return path.rfind('/');
#endif
}

std::string dir_of(const std::string& path) {
  const size_t s = last_sep(path);
  return s == std::string::npos ? std::string() : path.substr(0, s);
}

bool is_dir(const std::string& path) {
  std::error_code ec;
  return std::filesystem::is_directory(path, ec);
}

#ifndef _WIN32
// ============================================================================================================ Linux

void init() {}
const char* name() { return "linux"; }

int open_read(const std::string& path, bool direct) {
  return ::open(path.c_str(), O_RDONLY | O_CLOEXEC | (direct ? O_DIRECT : 0));
}

int create(const std::string& path, bool direct) {
  int fd = direct ? ::open(path.c_str(), O_WRONLY | O_CREAT | O_TRUNC | O_DIRECT | O_CLOEXEC, 0644) : -1;
  return fd >= 0 ? fd : ::open(path.c_str(), O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC, 0644);
}
int open_write(const std::string& path) { return ::open(path.c_str(), O_WRONLY | O_CLOEXEC); }
bool modified(const std::string& path, int64_t& ns) {
  struct stat sb;
  if (stat(path.c_str(), &sb) != 0) return false;
  ns = (int64_t)sb.st_mtim.tv_sec * 1000000000 + sb.st_mtim.tv_nsec;
  return true;
}

int open_anon(const std::string& dir, const std::string& stem, bool direct) {
  const std::string p = dir + "/" + stem;
  int fd = direct ? ::open(p.c_str(), O_RDWR | O_CREAT | O_TRUNC | O_DIRECT | O_CLOEXEC, 0600) : -1;
  if (fd < 0) fd = ::open(p.c_str(), O_RDWR | O_CREAT | O_TRUNC | O_CLOEXEC, 0600);
  if (fd >= 0) unlink(p.c_str());  // anonymous: gone with the process
  return fd;
}

void close(int fd) {
  if (fd >= 0) ::close(fd);
}

int64_t pread(int fd, void* dst, size_t n, uint64_t off) { return ::pread(fd, dst, n, (off_t)off); }
int64_t pwrite(int fd, const void* src, size_t n, uint64_t off) { return ::pwrite(fd, src, n, (off_t)off); }
bool past_cache(int fd) { return (fcntl(fd, F_GETFL) & O_DIRECT) != 0; }

// A read that takes only cached pages starts the kernel's read-ahead when it finds none: 128 KB more from the drive a call,
// into the page cache (512 KB parts past the cache then came at 8.4 instead of 11 GB/s). So the kernel is asked first
// where it can tell (cachestat, Linux 6.5; the file's owner).
static bool none_cached(int fd, uint64_t off, uint64_t n) {
  struct {
    uint64_t off, len;
  } range = {off, n};
  uint64_t st[5] = {};  // cached, dirty, writeback, evicted, recently evicted pages
  constexpr long kCachestat = 451;
  if (syscall(kCachestat, fd, &range, st, 0) != 0 || st[0]) return false;
  errno = EAGAIN;
  return true;
}
int64_t pread_cached(int fd, void* dst, size_t n, uint64_t off) {
  if (none_cached(fd, off, n)) return -1;
  struct iovec iov = {dst, n};
  return preadv2(fd, &iov, 1, (off_t)off, RWF_NOWAIT);
}

static_assert(sizeof(IoVec) == sizeof(struct iovec) && offsetof(IoVec, p) == offsetof(struct iovec, iov_base) &&
                  offsetof(IoVec, n) == offsetof(struct iovec, iov_len),
              "os::IoVec must match struct iovec");
bool scatter_reads() { return true; }
int64_t preadv(int fd, const IoVec* v, int n, uint64_t off) {
  return ::preadv(fd, reinterpret_cast<const struct iovec*>(v), n, (off_t)off);
}
int64_t preadv_cached(int fd, const IoVec* v, int n, uint64_t off) {
  uint64_t all = 0;
  for (int i = 0; i < n; i++) all += v[i].n;
  if (none_cached(fd, off, all)) return -1;
  return preadv2(fd, reinterpret_cast<const struct iovec*>(v), n, (off_t)off, RWF_NOWAIT);
}

bool dio_align(int fd, size_t& off_align, size_t& mem_align) {
#ifdef STATX_DIOALIGN
  struct statx sx {};
  if (statx(fd, "", AT_EMPTY_PATH, STATX_DIOALIGN, &sx) == 0 && (sx.stx_mask & STATX_DIOALIGN) &&
      sx.stx_dio_offset_align && sx.stx_dio_mem_align) {
    off_align = sx.stx_dio_offset_align;
    mem_align = sx.stx_dio_mem_align;
    return true;
  }
#else
  (void)fd;
#endif
  (void)off_align;
  (void)mem_align;
  return false;
}
bool faulted() { return errno == EFAULT; }

bool resize(int fd, uint64_t bytes) { return ftruncate(fd, (off_t)bytes) == 0; }
bool flush(int fd) { return fsync(fd) == 0; }
bool flush(FILE* f) { return fsync(fileno(f)) == 0; }
int64_t tell(FILE* f) { return ftello(f); }
bool seek(FILE* f, int64_t off) { return fseeko(f, off, SEEK_SET) == 0; }
uint64_t size(int fd) {
  struct stat sb;
  return fstat(fd, &sb) == 0 ? (uint64_t)sb.st_size : 0;
}
bool interrupted() { return errno == EINTR; }
bool refused() { return errno == EINVAL; }
std::string error() { return strerror(errno); }

void advise(int fd, uint64_t off, uint64_t len, Advice a) {
  posix_fadvise(fd, (off_t)off, (off_t)len,
                a == Advice::Sequential ? POSIX_FADV_SEQUENTIAL : a == Advice::Random ? POSIX_FADV_RANDOM : POSIX_FADV_NORMAL);
}

const uint8_t* map(int fd, size_t bytes) {
  void* p = mmap(nullptr, bytes, PROT_READ, MAP_SHARED, fd, 0);
  return p == MAP_FAILED ? nullptr : (const uint8_t*)p;
}
void unmap(const uint8_t* p, size_t bytes) {
  if (p) munmap((void*)p, bytes);
}
void advise(const void* p, size_t bytes, Advice a) {
  madvise((void*)p, bytes, a == Advice::Sequential ? MADV_SEQUENTIAL : a == Advice::Random ? MADV_RANDOM : MADV_NORMAL);
}
uint8_t* reserve(size_t bytes) {
  void* p = mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
  return p == MAP_FAILED ? nullptr : (uint8_t*)p;
}
bool commit(uint8_t*, size_t) { return true; }
void unreserve(uint8_t* p, size_t bytes) {
  if (p) munmap(p, bytes);
}

std::string cache_dir() {
  if (const char* x = getenv("XDG_CACHE_HOME")) return x;
  if (const char* h = getenv("HOME")) return std::string(h) + "/.cache";
  return std::string();
}

bool in_ram(const std::string& dir) {
  struct statfs sf;
  if (statfs(dir.c_str(), &sf) != 0) return false;
  return sf.f_type == 0x01021994 /* tmpfs */ || sf.f_type == 0x858458f6 /* ramfs */;
}

Mem mem() {
  Mem m;
  FILE* f = fopen("/proc/meminfo", "r");
  if (!f) return m;
  char line[256];
  size_t kb;
  while (fgets(line, sizeof line, f)) {
    if (sscanf(line, "MemTotal: %zu kB", &kb) == 1) m.total = kb << 10;
    if (sscanf(line, "MemAvailable: %zu kB", &kb) == 1) m.avail = kb << 10;
  }
  fclose(f);
  return m;
}

Pressure::Pressure() {
  // unprivileged PSI triggers need a 2 s window
  int fd = ::open("/proc/pressure/memory", O_RDWR | O_NONBLOCK | O_CLOEXEC);
  if (fd >= 0) {
    const char trig[] = "some 150000 2000000";
    if (write(fd, trig, strlen(trig) + 1) < 0) {
      ::close(fd);
      fd = -1;
    }
  }
  h_ = fd;
}
Pressure::~Pressure() {
  if (h_ >= 0) ::close((int)h_);
}
void Pressure::wait(int ms) {
  if (h_ >= 0) {
    pollfd p{(int)h_, POLLPRI, 0};
    poll(&p, 1, ms);
  } else {
    usleep(ms * 1000);
  }
}

void gpu_bind(const char*) {}
GpuBudget gpu_budget() { return {}; }

namespace {
std::string g_vram_dir;  // the card's sysfs directory
bool read_count(const std::string& path, size_t& v) {
  const int fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
  if (fd < 0) return false;
  char b[32];
  const ssize_t n = ::read(fd, b, sizeof(b) - 1);
  ::close(fd);
  if (n <= 0) return false;
  b[n] = 0;
  v = strtoull(b, nullptr, 10);
  return true;
}
}  // namespace

void gpu_bind_pci(const char* bus_id) { g_vram_dir = std::string("/sys/bus/pci/devices/") + bus_id + "/"; }
bool gpu_vram_free(size_t& bytes) {
  size_t total = 0, used = 0;
  if (g_vram_dir.empty() || !read_count(g_vram_dir + "mem_info_vram_total", total) ||
      !read_count(g_vram_dir + "mem_info_vram_used", used) || total == 0)
    return false;
  bytes = total > used ? total - used : 0;
  return true;
}

bool gpu_driver_pages(size_t& limit, size_t& used) {
  // the limit is the kernel's for the pages of all cards together (ttm), each card's window (GTT) is as large
  static const std::vector<std::string> cards = [] {
    std::vector<std::string> v;
    std::error_code ec;
    for (const auto& e : std::filesystem::directory_iterator("/sys/class/drm", ec)) {
      const std::string n = e.path().filename().string(), f = e.path().string() + "/device/mem_info_gtt_used";
      if (n.rfind("card", 0) == 0 && n.find('-') == std::string::npos && access(f.c_str(), R_OK) == 0) v.push_back(f);
    }
    return v;
  }();
  size_t pages = 0;
  if (g_vram_dir.empty() || !read_count(g_vram_dir + "mem_info_gtt_total", limit)) return false;
  if (read_count("/sys/module/ttm/parameters/pages_limit", pages)) limit = std::min(limit, pages * (size_t)sysconf(_SC_PAGESIZE));
  used = 0;
  for (const std::string& f : cards)
    if (size_t u = 0; read_count(f, u)) used += u;
  return !cards.empty();
}

int64_t gpu_stopped_ms() {
  static const std::vector<std::string> files = [] {  // one directory per GPU, there once HIP has started
    std::vector<std::string> v;
    std::error_code ec;
    for (const auto& e : std::filesystem::directory_iterator("/sys/class/kfd/kfd/proc/" + std::to_string(getpid()), ec))
      if (e.path().filename().string().rfind("stats_", 0) == 0) v.push_back(e.path().string() + "/evicted_ms");
    return v;
  }();
  size_t ms = 0;  // a stop counts on every GPU of the machine, the CPU's own graphics too: not their sum
  for (const std::string& f : files)
    if (size_t v = 0; read_count(f, v)) ms = std::max(ms, v);
  return (int64_t)ms;
}

size_t huge_bytes(const void* p) {
  FILE* f = fopen("/proc/self/smaps", "r");
  if (!f) return 0;
  char line[512];
  bool in = false;
  size_t kb = 0;
  while (fgets(line, sizeof line, f)) {
    unsigned long long a, b;
    if (sscanf(line, "%llx-%llx ", &a, &b) == 2) {
      if (in) break;
      in = a <= (uintptr_t)p && (uintptr_t)p < b;
    } else if (in && sscanf(line, "AnonHugePages: %zu", &kb) == 1) {
      break;
    }
  }
  fclose(f);
  return kb << 10;
}

uint64_t file_dev(int fd) {
  struct stat sb;
  return fd >= 0 && fstat(fd, &sb) == 0 ? (uint64_t)sb.st_dev : 0;
}
int pid() { return (int)getpid(); }
void set_env(const char* name, const char* value) { setenv(name, value, 1); }
bool stdin_ready(int ms) {
  pollfd pf{0, POLLIN, 0};
  return poll(&pf, 1, ms) > 0;
}
int64_t read_stdin(void* dst, size_t n) { return ::read(0, dst, n); }

#else
// ========================================================================================================== Windows

namespace {

thread_local DWORD t_err = 0;

std::wstring wide(const std::string& s) {
  if (s.empty()) return std::wstring();
  const int n = MultiByteToWideChar(CP_UTF8, 0, s.data(), (int)s.size(), nullptr, 0);
  std::wstring w(n, L'\0');
  MultiByteToWideChar(CP_UTF8, 0, s.data(), (int)s.size(), w.data(), n);
  return w;
}

std::string narrow(const std::wstring& w) {
  if (w.empty()) return std::string();
  const int n = WideCharToMultiByte(CP_UTF8, 0, w.data(), (int)w.size(), nullptr, 0, nullptr, nullptr);
  std::string s(n, '\0');
  WideCharToMultiByte(CP_UTF8, 0, w.data(), (int)w.size(), s.data(), n, nullptr, nullptr);
  return s;
}

HANDLE handle(int fd) { return (HANDLE)_get_osfhandle(fd); }

int adopt(HANDLE h, int flags) {
  if (h == INVALID_HANDLE_VALUE) {
    t_err = GetLastError();
    return -1;
  }
  const int fd = _open_osfhandle((intptr_t)h, flags | _O_BINARY);
  if (fd < 0) {
    t_err = ERROR_TOO_MANY_OPEN_FILES;
    CloseHandle(h);
  }
  return fd;
}

// one event per thread for the overlapped calls (each call waits for its own completion)
HANDLE thread_event() {
  thread_local struct Ev {
    HANDLE h = CreateEventW(nullptr, TRUE, FALSE, nullptr);
    ~Ev() {
      if (h) CloseHandle(h);
    }
  } ev;
  return ev.h;
}

// A positional transfer on an overlapped handle: ReadFile / WriteFile take at most 4 GB - 1 per call; callers loop
// (every caller here already loops over short transfers).
// an unbuffered handle refuses a read at an unaligned offset even at or past the end of the file (after a short read
// of the file's tail), where Linux's O_DIRECT checks the end first and returns 0: here a read that starts there is the
// end of the file too
bool past_end(HANDLE h, uint64_t off) {
  LARGE_INTEGER sz{};
  return GetFileSizeEx(h, &sz) && off >= (uint64_t)sz.QuadPart;
}

int64_t xfer(int fd, void* buf, size_t n, uint64_t off, bool write) {
  HANDLE h = handle(fd);
  if (h == INVALID_HANDLE_VALUE) {
    t_err = ERROR_INVALID_HANDLE;
    return -1;
  }
  OVERLAPPED ov{};
  ov.Offset = (DWORD)off;
  ov.OffsetHigh = (DWORD)(off >> 32);
  ov.hEvent = thread_event();
  const DWORD len = (DWORD)std::min<size_t>(n, (size_t)1 << 30);
  const BOOL ok = write ? WriteFile(h, buf, len, nullptr, &ov) : ReadFile(h, buf, len, nullptr, &ov);
  if (!ok) {
    const DWORD e = GetLastError();
    if (e == ERROR_HANDLE_EOF || (!write && e == ERROR_INVALID_PARAMETER && past_end(h, off))) return 0;
    if (e != ERROR_IO_PENDING) {
      t_err = e;
      return -1;
    }
  }
  DWORD got = 0;
  if (!GetOverlappedResult(h, &ov, &got, TRUE)) {
    const DWORD e = GetLastError();
    if (e == ERROR_HANDLE_EOF || (!write && e == ERROR_INVALID_PARAMETER && past_end(h, off))) return 0;
    t_err = e;
    return -1;
  }
  return (int64_t)got;
}

// a control code on an overlapped handle (it needs an OVERLAPPED too)
bool ioctl(HANDLE h, DWORD code) {
  OVERLAPPED ov{};
  ov.hEvent = thread_event();
  DWORD got = 0;
  if (!DeviceIoControl(h, code, nullptr, 0, nullptr, 0, nullptr, &ov) && GetLastError() != ERROR_IO_PENDING) return false;
  return GetOverlappedResult(h, &ov, &got, TRUE) != 0;
}

std::wstring exe_dir() {
  std::wstring p(32768, L'\0');
  const DWORD n = GetModuleFileNameW(nullptr, p.data(), (DWORD)p.size());
  p.resize(n);
  const size_t s = p.find_last_of(L"\\/");
  return s == std::wstring::npos ? std::wstring(L".") : p.substr(0, s);
}

// The kernel library: korat-gpu.dll from KORAT_GPU_MODULE (a folder; the backend sets it to the module of the machine's
// GPU), else next to the program (a source build). Its own imports (the GPU runtime: amdhip64, amd_comgr ...) resolve
// in its folder first (LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR), and the folder is a process DLL directory for what the
// runtime loads later by name; the system's copies (the driver installs an amdhip64 of its own) never come first.
HMODULE g_module = nullptr;
HMODULE load_module() {
  if (g_module) return g_module;
  std::wstring dir;
  if (const wchar_t* e = _wgetenv(L"KORAT_GPU_MODULE"); e && *e) dir = e;
  else dir = exe_dir();
  SetDefaultDllDirectories(LOAD_LIBRARY_SEARCH_DEFAULT_DIRS | LOAD_LIBRARY_SEARCH_USER_DIRS);
  AddDllDirectory(dir.c_str());
  const std::wstring path = dir + L"\\korat-gpu.dll";
  g_module = LoadLibraryExW(path.c_str(), nullptr, LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR | LOAD_LIBRARY_SEARCH_DEFAULT_DIRS);
  if (!g_module) {
    const DWORD e = GetLastError();
    char msg[512] = {};
    FormatMessageA(FORMAT_MESSAGE_FROM_SYSTEM | FORMAT_MESSAGE_IGNORE_INSERTS, nullptr, e, 0, msg, sizeof msg, nullptr);
    fprintf(stderr, "[E] kernel library %s: %s(error %lu)\n", narrow(path).c_str(), msg, (unsigned long)e);
    fflush(stderr);
  }
  return g_module;
}

// The trunk delay-loads korat-gpu.dll: whatever calls into it first (init() does, before anything else), the module
// comes from load_module(), not from the default search.
FARPROC WINAPI delay_hook(unsigned note, PDelayLoadInfo info) {
  if (note == dliNotePreLoadLibrary && info && info->szDll && _stricmp(info->szDll, "korat-gpu.dll") == 0)
    return (FARPROC)load_module();
  return nullptr;
}

}  // namespace

}  // namespace korat::os

extern "C" const PfnDliHook __pfnDliNotifyHook2 = korat::os::delay_hook;

namespace korat::os {

void init() {
  _setmode(_fileno(stdin), _O_BINARY);
  _setmode(_fileno(stdout), _O_BINARY);
  _setmode(_fileno(stderr), _O_BINARY);
  // a headless engine: a crash ends the process instead of waiting on an error dialog nobody sees
  SetErrorMode(SEM_FAILCRITICALERRORS | SEM_NOGPFAULTERRORBOX | SEM_NOOPENFILEERRORBOX);
  if (!load_module()) exit(3);
}

const char* name() { return "windows"; }

int open_read(const std::string& path, bool direct) {
  const DWORD flags = FILE_FLAG_OVERLAPPED | (direct ? FILE_FLAG_NO_BUFFERING : 0);
  return adopt(CreateFileW(wide(path).c_str(), GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
                           nullptr, OPEN_EXISTING, flags, nullptr),
               _O_RDONLY);
}

int create(const std::string& path, bool direct) {
  return adopt(CreateFileW(wide(path).c_str(), GENERIC_WRITE, FILE_SHARE_READ | FILE_SHARE_WRITE, nullptr, CREATE_ALWAYS,
                           FILE_ATTRIBUTE_NORMAL | FILE_FLAG_OVERLAPPED | (direct ? FILE_FLAG_NO_BUFFERING : 0), nullptr),
               _O_WRONLY);
}
int open_write(const std::string& path) {
  return adopt(CreateFileW(wide(path).c_str(), GENERIC_WRITE, FILE_SHARE_READ | FILE_SHARE_WRITE, nullptr, OPEN_EXISTING,
                           FILE_ATTRIBUTE_NORMAL | FILE_FLAG_OVERLAPPED, nullptr),
               _O_WRONLY);
}
bool modified(const std::string& path, int64_t& ns) {
  WIN32_FILE_ATTRIBUTE_DATA d;
  if (!GetFileAttributesExW(wide(path).c_str(), GetFileExInfoStandard, &d)) return false;
  // (100 ns since 1601)
  ns = ((int64_t)((uint64_t)d.ftLastWriteTime.dwHighDateTime << 32 | d.ftLastWriteTime.dwLowDateTime) - 116444736000000000ll) * 100;
  return true;
}

int open_anon(const std::string& dir, const std::string& stem, bool direct) {
  const std::wstring p = wide(dir + "\\" + stem);
  DWORD flags = FILE_ATTRIBUTE_TEMPORARY | FILE_FLAG_DELETE_ON_CLOSE | FILE_FLAG_OVERLAPPED;
  HANDLE h = CreateFileW(p.c_str(), GENERIC_READ | GENERIC_WRITE, FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
                         nullptr, CREATE_ALWAYS, flags | (direct ? FILE_FLAG_NO_BUFFERING : 0), nullptr);
  if (h == INVALID_HANDLE_VALUE && direct)
    h = CreateFileW(p.c_str(), GENERIC_READ | GENERIC_WRITE, FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
                    nullptr, CREATE_ALWAYS, flags, nullptr);
  // sparse: a write past the end does not make NTFS zero-fill the gap first (units are written in any order)
  if (h != INVALID_HANDLE_VALUE) (void)ioctl(h, FSCTL_SET_SPARSE);
  return adopt(h, _O_RDWR);
}

void close(int fd) {
  if (fd >= 0) _close(fd);
}

int64_t pread(int fd, void* dst, size_t n, uint64_t off) { return xfer(fd, dst, n, off, false); }
int64_t pwrite(int fd, const void* src, size_t n, uint64_t off) { return xfer(fd, (void*)src, n, off, true); }
bool past_cache(int) { return false; }

// Windows has no read that stops at the first byte not in the system cache (the cache manager's "fast I/O" path is
// not reachable from user mode): callers read past the cache
int64_t pread_cached(int, void*, size_t, uint64_t) {
  t_err = ERROR_NOT_SUPPORTED;
  return -1;
}

// ReadFileScatter takes whole system pages only (one page per element, unbuffered): callers read into one buffer
bool scatter_reads() { return false; }
int64_t preadv(int, const IoVec*, int, uint64_t) {
  t_err = ERROR_NOT_SUPPORTED;
  return -1;
}
int64_t preadv_cached(int, const IoVec*, int, uint64_t) {
  t_err = ERROR_NOT_SUPPORTED;
  return -1;
}
bool dio_align(int, size_t&, size_t&) { return false; }
bool faulted() { return false; }

bool resize(int fd, uint64_t bytes) {
  FILE_END_OF_FILE_INFO i{};
  i.EndOfFile.QuadPart = (LONGLONG)bytes;
  if (SetFileInformationByHandle(handle(fd), FileEndOfFileInfo, &i, sizeof i)) return true;
  t_err = GetLastError();
  return false;
}
bool flush(int fd) {
  if (FlushFileBuffers(handle(fd))) return true;
  t_err = GetLastError();
  return false;
}
bool flush(FILE* f) { return _commit(_fileno(f)) == 0; }
int64_t tell(FILE* f) { return _ftelli64(f); }
bool seek(FILE* f, int64_t off) { return _fseeki64(f, off, SEEK_SET) == 0; }
uint64_t size(int fd) {
  LARGE_INTEGER s{};
  return GetFileSizeEx(handle(fd), &s) ? (uint64_t)s.QuadPart : 0;
}
bool interrupted() { return false; }
bool refused() { return t_err == ERROR_INVALID_PARAMETER; }
std::string error() {
  char msg[512] = {};
  FormatMessageA(FORMAT_MESSAGE_FROM_SYSTEM | FORMAT_MESSAGE_IGNORE_INSERTS, nullptr, t_err, 0, msg, sizeof msg, nullptr);
  std::string s(msg);
  while (!s.empty() && (s.back() == '\n' || s.back() == '\r' || s.back() == ' ')) s.pop_back();
  return s + " (error " + std::to_string(t_err) + ")";
}
void advise(int, uint64_t, uint64_t, Advice) {}

const uint8_t* map(int fd, size_t bytes) {
  if (!bytes) return nullptr;
  HANDLE m = CreateFileMappingW(handle(fd), nullptr, PAGE_READONLY, 0, 0, nullptr);
  if (!m) {
    t_err = GetLastError();
    return nullptr;
  }
  void* p = MapViewOfFile(m, FILE_MAP_READ, 0, 0, bytes);
  if (!p) t_err = GetLastError();
  CloseHandle(m);  // the view keeps the mapping
  return (const uint8_t*)p;
}
void unmap(const uint8_t* p, size_t) {
  if (p) UnmapViewOfFile(p);
}
void advise(const void*, size_t, Advice) {}
uint8_t* reserve(size_t bytes) { return (uint8_t*)VirtualAlloc(nullptr, bytes, MEM_RESERVE, PAGE_READWRITE); }
bool commit(uint8_t* p, size_t bytes) { return !bytes || VirtualAlloc(p, bytes, MEM_COMMIT, PAGE_READWRITE); }
void unreserve(uint8_t* p, size_t) {
  if (p) VirtualFree(p, 0, MEM_RELEASE);
}

std::string cache_dir() {
  if (const wchar_t* e = _wgetenv(L"LOCALAPPDATA"); e && *e) return narrow(e);
  return std::string();
}

bool in_ram(const std::string& dir) {
  std::wstring w = wide(dir);
  wchar_t root[MAX_PATH] = {};
  if (!GetVolumePathNameW(w.c_str(), root, MAX_PATH)) return false;
  return GetDriveTypeW(root) == DRIVE_RAMDISK;
}

Mem mem() {
  MEMORYSTATUSEX ms{};
  ms.dwLength = sizeof ms;
  Mem m;
  if (!GlobalMemoryStatusEx(&ms)) return m;
  m.total = (size_t)ms.ullTotalPhys;
  m.avail = (size_t)std::min(ms.ullAvailPhys, ms.ullAvailPageFile);
  return m;
}

Pressure::Pressure() {
  HANDLE h = CreateMemoryResourceNotification(LowMemoryResourceNotification);
  h_ = h ? (intptr_t)h : -1;
}
Pressure::~Pressure() {
  if (h_ != -1) CloseHandle((HANDLE)h_);
}
void Pressure::wait(int ms) {
  // the low-memory event stays signalled while memory is low: a short sleep then, not a busy loop
  if (h_ != -1 && WaitForSingleObject((HANDLE)h_, ms) == WAIT_OBJECT_0) Sleep(std::min(ms, 10));
  else if (h_ == -1) Sleep(ms);
}

namespace {
std::mutex g_gpu_mu;
IDXGIAdapter3* g_adapter = nullptr;
}  // namespace

void gpu_bind(const char luid[8]) {
  std::lock_guard<std::mutex> g(g_gpu_mu);
  if (g_adapter) return;
  IDXGIFactory4* f = nullptr;
  if (FAILED(CreateDXGIFactory1(__uuidof(IDXGIFactory4), (void**)&f))) return;
  LUID l{};
  memcpy(&l, luid, sizeof l);
  if (l.LowPart || l.HighPart) (void)f->EnumAdapterByLuid(l, __uuidof(IDXGIAdapter3), (void**)&g_adapter);
  if (!g_adapter) {  // no LUID from the runtime: the AMD adapter with the most VRAM
    IDXGIAdapter1* a = nullptr;
    SIZE_T best = 0;
    for (UINT i = 0; f->EnumAdapters1(i, &a) != DXGI_ERROR_NOT_FOUND; i++) {
      DXGI_ADAPTER_DESC1 d{};
      if (SUCCEEDED(a->GetDesc1(&d)) && d.VendorId == 0x1002 && d.DedicatedVideoMemory > best) {
        IDXGIAdapter3* a3 = nullptr;
        if (SUCCEEDED(a->QueryInterface(__uuidof(IDXGIAdapter3), (void**)&a3))) {
          if (g_adapter) g_adapter->Release();
          g_adapter = a3;
          best = d.DedicatedVideoMemory;
        }
      }
      a->Release();
    }
  }
  f->Release();
}

GpuBudget gpu_budget() {
  std::lock_guard<std::mutex> g(g_gpu_mu);
  GpuBudget b;
  if (!g_adapter) return b;
  DXGI_QUERY_VIDEO_MEMORY_INFO l{}, s{};
  if (FAILED(g_adapter->QueryVideoMemoryInfo(0, DXGI_MEMORY_SEGMENT_GROUP_LOCAL, &l)) ||
      FAILED(g_adapter->QueryVideoMemoryInfo(0, DXGI_MEMORY_SEGMENT_GROUP_NON_LOCAL, &s)))
    return b;
  b.known = true;
  b.local_budget = (size_t)l.Budget;
  b.local_used = (size_t)l.CurrentUsage;
  b.shared_budget = (size_t)s.Budget;
  b.shared_used = (size_t)s.CurrentUsage;
  return b;
}

void gpu_bind_pci(const char*) {}
bool gpu_driver_pages(size_t&, size_t&) { return false; }
int64_t gpu_stopped_ms() { return 0; }
size_t huge_bytes(const void*) { return 0; }
bool gpu_vram_free(size_t& bytes) {
  const GpuBudget b = gpu_budget();
  if (b.known) bytes = b.local_budget > b.local_used ? b.local_budget - b.local_used : 0;
  return b.known;
}

uint64_t file_dev(int fd) {
  BY_HANDLE_FILE_INFORMATION i;
  return fd >= 0 && GetFileInformationByHandle((HANDLE)_get_osfhandle(fd), &i) ? (uint64_t)i.dwVolumeSerialNumber : 0;
}
int pid() { return (int)GetCurrentProcessId(); }

void set_env(const char* name, const char* value) {
  SetEnvironmentVariableA(name, value);
  _putenv_s(name, value);
}

bool stdin_ready(int ms) {
  HANDLE h = GetStdHandle(STD_INPUT_HANDLE);
  const auto t0 = std::chrono::steady_clock::now();
  for (;;) {
    DWORD avail = 0;
    if (!PeekNamedPipe(h, nullptr, 0, nullptr, &avail, nullptr)) return true;  // not a pipe, or closed: let the read say
    if (avail) return true;
    if (ms >= 0 && std::chrono::steady_clock::now() - t0 >= std::chrono::milliseconds(ms)) return false;
    Sleep(1);
  }
}
int64_t read_stdin(void* dst, size_t n) { return _read(0, dst, (unsigned)std::min<size_t>(n, 1u << 30)); }

#endif

}  // namespace korat::os
