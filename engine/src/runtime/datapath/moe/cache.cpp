#include "runtime/datapath/moe/cache.h"
#include <cinttypes>
#include <cstdlib>
#include <immintrin.h>
#include <algorithm>
#include <chrono>
#include <thread>
#include <cmath>
#include <numeric>
#include <cstring>
#include <fstream>
#include "core/os.h"
#include "device/gpu.h"
#include "runtime/datapath/copy.h"
#include "runtime/datapath/pinned.h"
#include "runtime/datapath/rates.h"

namespace korat::datapath {

namespace {

int64_t now_ns() {
  return std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

// Latency-bound NVMe reads (expert misses): the box's PCIe 5.0 x4 NVMe peaks (12.9 GB/s) with >= 32 MB in flight

// experts of a layer arrive sooner and the last part's copy is shorter than with 2 MB parts (-4.5%).
constexpr size_t kPart = (size_t)512 << 10;
constexpr size_t kInflight = (size_t)32 << 20;
constexpr int kMinReaders = 16;
constexpr size_t kChunk = (size_t)256 << 20;  // RAM tier grows and shrinks by about this much
constexpr double kNone = -1e300;

const bool g_watch = getenv("KORAT_MOE_WATCH") != nullptr;

const char* envs(const char* a, const char* b) {
  const char* e = getenv(a);
  return e ? e : getenv(b);
}

}  // namespace

bool moe_watching() { return g_watch; }
void moe_watch(hipStream_t a, hipStream_t b, int layer, int M, const char* what) {
  if (!g_watch) return;
  Timer t;
  for (hipStream_t s : {a, b}) {
    if (!s) continue;
    for (;;) {
      const hipError_t e = hipStreamQuery(s);
      if (e == hipSuccess) break;
      if (e != hipErrorNotReady) {
        fprintf(stderr, "moe watch: GPU error after %s (layer %d, M %d): %s\n", what, layer, M, hipGetErrorString(e));
        fflush(stderr);
        std::_Exit(4);
      }
      if (t.ms() > 30000) {
        fprintf(stderr, "moe watch: GPU busy 30 s after %s (layer %d, M %d): hang\n", what, layer, M);
        fflush(stderr);
        std::_Exit(3);
      }
      std::this_thread::sleep_for(std::chrono::microseconds(200));
    }
  }
}

ExpertStats& ExpertStats::operator+=(const ExpertStats& o) {
  for (auto f : {&ExpertStats::calls, &ExpertStats::uses, &ExpertStats::expert_uses, &ExpertStats::vram_hits, &ExpertStats::ram_hits, &ExpertStats::cpu_experts, &ExpertStats::inflight_hits, &ExpertStats::nvme_reads,
                 &ExpertStats::prefetch_reads, &ExpertStats::prefetch_used, &ExpertStats::admitted, &ExpertStats::transient, &ExpertStats::vram_evict, &ExpertStats::vram_evict_lost, &ExpertStats::ram_evict_shadow,
                 &ExpertStats::ram_evict_other, &ExpertStats::ram_writeback, &ExpertStats::ram_lost, &ExpertStats::decoded, &ExpertStats::streamed, &ExpertStats::cpu_pairs, &ExpertStats::tl_calls, &ExpertStats::tl_reads})
    this->*f += o.*f;
  for (auto f : {&ExpertStats::bytes_h2d, &ExpertStats::bytes_nvme, &ExpertStats::bytes_used, &ExpertStats::ms_wait_io, &ExpertStats::ms_total, &ExpertStats::route_wait_ms, &ExpertStats::cpu_ms, &ExpertStats::tl_head,
                 &ExpertStats::tl_read, &ExpertStats::tl_tail, &ExpertStats::tl_ideal, &ExpertStats::tl_bytes, &ExpertStats::tl_issue})
    this->*f += o.*f;
  return *this;
}

std::string ExpertStats::str() const {
  const double gb = 1e9, eu = (double)std::max(int64_t(1), expert_uses);
  const int64_t nvme = expert_uses - vram_hits - ram_hits - cpu_experts - inflight_hits;
  return strf("calls %" PRId64 ", pairs %" PRId64 ", experts %" PRId64 ": vram hits %" PRId64 " (%.1f%%), ram %" PRId64 " (%.1f%%), cpu %" PRId64 " (%.1f%%, %" PRId64 " pairs), "
              "nvme %" PRId64 " (%.1f%%; %" PRId64 " caught in flight, %" PRId64 " prefetched, %" PRId64 " of them used); misses admitted to VRAM %" PRId64 ", "
              "transient %" PRId64 "; used %.2f GB, h2d %.2f GB, nvme %.2f GB, %" PRId64 " GPU decodes (%" PRId64 " streamed), io wait %.1f ms, "
              "route wait %.1f ms, cpu %.1f ms of %.1f ms",
              calls, uses, expert_uses, vram_hits, 100.0 * vram_hits / eu, ram_hits, 100.0 * ram_hits / eu, cpu_experts,
              100.0 * cpu_experts / eu, cpu_pairs, nvme + inflight_hits, 100.0 * (nvme + inflight_hits) / eu, inflight_hits,
              prefetch_reads, prefetch_used, admitted, transient, bytes_used / gb, bytes_h2d / gb, bytes_nvme / gb, decoded,
              streamed, ms_wait_io, route_wait_ms, cpu_ms, ms_total) +
         strf("; vram evictions %" PRId64 " (%" PRId64 " without a RAM copy), ram evictions %" PRId64 " shadow + %" PRId64 " other, %" PRId64 " write-backs (%" PRId64 " too long coded)",
              vram_evict, vram_evict_lost, ram_evict_shadow, ram_evict_other, ram_writeback, ram_lost) +
         (tl_calls ? strf("\ntimeline: %" PRId64 " calls with NVMe reads (%.2f reads each, %.1f MB): head %.3f ms, last part read at "
                          "%.3f ms (ideal %.3f ms), GPU done %.3f ms after that; reads issued by %.3f ms", tl_calls,
                          (double)tl_reads / tl_calls, tl_bytes / tl_calls / 1e6, tl_head / tl_calls, tl_read / tl_calls,
                          tl_ideal / tl_calls, tl_tail / tl_calls, tl_issue / tl_calls)
                   : std::string());
}

// ---------------------------------------------------------------------------------------------- sources
struct ExpertCache::LayerSrc {
  Kind kind = Kind::None;
  bool ckpt = false;            // the model's checkpoint (Opts::ckpt)
  FileSrc f;                    // Raw / Mx4v2 store file
  std::vector<uint64_t> off;    // Mx4v2: blob offsets
  std::vector<uint32_t> bytes;  // Mx4v2: blob bytes
  x16::File gu, dn;             // X16 masters (their own fds) + O_DIRECT fds
  int gu_d = -1, dn_d = -1;
  int t_gu = 0, t_dn = 0;       // x16 LUT index
  ~LayerSrc() {
    for (int fd : {f.fd, f.fd_direct, gu_d, dn_d})
      if (fd >= 0) os::close(fd);
  }
};

// the head of an mx4v2 store file (FileHdr | ModelV2[] | ExpertDir[]), read here (the trunk's file I/O) and parsed by
// the codec
bool read_mx4v2_head(int fd, Mx4v2Head* out, std::string* err) {
  auto fail = [&](const char* m) {
    if (err) *err = m;
    return false;
  };
  std::vector<uint8_t> b(mx4v2::kAlign);
  if (os::pread(fd, b.data(), b.size(), 0) != (int64_t)b.size()) return fail("read");
  mx4v2::FileHdr fh;
  memcpy(&fh, b.data(), sizeof fh);
  if (memcmp(fh.magic, "MX4V2", 5) || fh.blobs_off > (1ull << 30) || fh.blobs_off % mx4v2::kAlign) return fail("bad magic");
  b.resize(fh.blobs_off);
  if (!read_full(fd, b.data(), b.size(), 0)) return fail("read head");
  return mx4v2_parse_head(b.data(), b.size(), out, err);
}

void ExpertCache::open_sources() {
  src_.resize(L0_ + nl_);
  std::vector<uint32_t> luts;
  int nmx = 0, nraw = 0, nx = 0, nck = 0;
  size_t max_mx = 0;
  for (int l = L0_; l < L0_ + nl_; l++) {
    auto S = std::make_unique<LayerSrc>();
    if (!o_.store.empty()) {
      const std::string pm = o_.store + strf("/L%d.mx4v2", l);
      int fd = os::open_read(pm);
      if (fd >= 0) {
        S->f.fd = fd;
        S->f.fd_direct = os::open_read(pm, true);
        Mx4v2Head h;
        std::string err;
        if (!read_mx4v2_head(fd, &h, &err)) FAIL("%s: %s", pm.c_str(), err.c_str());
        if (h.fh.pb != 8) FAIL("%s: pb %u (the GPU decoder needs 8)", pm.c_str(), h.fh.pb);
        S->off.assign(E_, 0);
        S->bytes.assign(E_, 0);
        for (const auto& x : h.dir) {
          if ((int)x.layer != l || (int)x.expert >= E_) continue;
          S->off[x.expert] = x.off;
          S->bytes[x.expert] = x.bytes;
          max_mx = std::max<size_t>(max_mx, x.bytes);
        }
        for (int e = 0; e < E_; e++)
          if (!S->bytes[e]) FAIL("%s: expert %d missing", pm.c_str(), e);
        mx_models_.lds_per_wgp = device::lds_per_wgp();
        mx_models_.grid_wgp = device::gpu().wgps;
        HIP_CHECK(mx4v2_models_add(mx_models_, h));
        S->kind = Kind::Mx4v2;
        nmx++;
        src_[l] = std::move(S);
        continue;
      }
      const std::string p = o_.store + strf("/experts_L%d.raw", l);
      fd = os::open_read(p);
      if (fd >= 0) {
        S->f.fd = fd;
        S->f.fd_direct = os::open_read(p, true);
        S->f.size = os::size(fd);
        if (S->f.size != o_.slot * E_) FAIL("%s: %zu bytes", p.c_str(), S->f.size);
        S->kind = Kind::Raw;
        nraw++;
        src_[l] = std::move(S);
        continue;
      }
    }
    if ((int)o_.x16_gu.size() > l && !o_.x16_gu[l].empty()) {
      const int I = o_.inter, H = o_.hidden;
      S->gu.open(o_.x16_gu[l]);
      S->dn.open(o_.x16_dn[l]);
      S->gu_d = os::open_read(o_.x16_gu[l], true);
      S->dn_d = os::open_read(o_.x16_dn[l], true);
      const x16::FileHeader &hg = S->gu.h, &hd = S->dn.h;
      if ((int)(hg.n_elems / ((size_t)2 * I * H)) != E_ || hg.group_blocks * hg.block_elems != (uint64_t)2 * I * H ||
          hd.group_blocks * hd.block_elems != (uint64_t)H * I || hg.block_elems % H || 16 % (hg.block_elems / H) ||
          hg.group_blocks % 4 || hd.group_blocks % 4)
        FAIL("%s: unexpected x16 layout", o_.x16_gu[l].c_str());
      S->t_gu = (int)(luts.size() / 4096);
      auto a = x16::make_lut(S->gu.tables[0]);
      luts.insert(luts.end(), a.begin(), a.end());
      S->t_dn = (int)(luts.size() / 4096);
      auto b = x16::make_lut(S->dn.tables[0]);
      luts.insert(luts.end(), b.begin(), b.end());
      for (int e = 0; e < E_; e++)
        if ((hg.data_off + S->gu.group_begin(e)) % 4096 || (hd.data_off + S->dn.group_begin(e)) % 4096)
          FAIL("%s: expert %d is not 4 KiB aligned", o_.x16_gu[l].c_str(), e);
      S->kind = Kind::X16;
      nx++;
      src_[l] = std::move(S);
      continue;
    }
    if (!o_.ckpt) FAIL("experts of layer %d: no store and no checkpoint", l);
    S->kind = o_.ckpt_kind;
    S->ckpt = true;
    nck++;
    src_[l] = std::move(S);
  }
  if (!luts.empty()) luts_ = upload(luts, false);
  // largest source blob
  for (int l = L0_; l < L0_ + nl_; l++)
    for (int e = 0; e < E_; e++) sbytes_ = std::max(sbytes_, align_up(src_bytes(l, e), 4096));
  LOGI("experts: %d layers mx4v2 (largest blob %.2f MB), %d raw, %d x16, %d from the checkpoint", nmx, max_mx / 1e6, nraw, nx,
       nck);
}

size_t ExpertCache::src_bytes(int l, int e) const {
  const LayerSrc& S = *src_[l];
  switch (S.kind) {
    case Kind::Mx4v2: return align_up(S.bytes[e], 4096);
    case Kind::X16:
      return align_up(S.gu.group_end(e) - S.gu.group_begin(e), 4096) + align_up(S.dn.group_end(e) - S.dn.group_begin(e), 4096);
    case Kind::Bf16: return o_.src_size ? o_.src_size : (size_t)6 * o_.inter * o_.hidden;
    default: return align_up(o_.slot, 4096);
  }
}

bool ExpertCache::direct(int l) const {
  const Kind k = src_[l]->kind;
  return k == Kind::Raw || (k == Kind::Bf16 && !o_.convert);
}

// lock held
bool ExpertCache::settled(int s) {
  RSlot& r = rs_[s];
  const int st = r.state.load(std::memory_order_acquire);
  if (st == 2 || st == 3 || st == 6) return true;
  if (st == 4 && r.wb < wb_ && (wb_ - r.wb >= kRing || hipEventQuery(wev_[r.wb % kRing]) == hipSuccess)) {
    if (coder_ && !ExpertCoder::held(rptr(s))) {
      r.state.store(6);
      st_.ram_lost++;
    } else {
      r.state.store(2);
    }
    return true;
  }
  return false;
}

void ExpertCache::forget(CallExpert& c, int i) {
  RSlot& r = rs_[c.rs];
  if (--r.pin == 0) {
    ram_drop(c.rs);
    r.state.store(0);
    rfree_.push_back(c.rs);
  }
  c.rs = -1;
  c.started = false;
  unstarted_.push_back(i);
}

// bytes [off, off + n) of a file to `to`, wherever both begin: what the page cache holds from there, the rest past it through a buffer of the thread's own (the disk
// wants whole sectors, and the pinned memory is the driver's, which it cannot reach)
// `keep`: the rest by way of the page cache too (ExpertCache::keeps), so that it is there the next time
static bool read_part(const FileSrc& f, size_t off, size_t n, uint8_t* to, bool keep) {
  size_t done = 0;
  while (done < n) {
    const int64_t r = os::pread_cached(f.fd, to + done, n - done, off + done);
    if (r > 0) done += (size_t)r;
    else if (r < 0 && os::interrupted()) continue;
    else break;
  }
  while (keep && done < n) {
    const int64_t r = os::pread(f.fd, to + done, n - done, off + done);
    if (r > 0) done += (size_t)r;
    else if (r < 0 && os::interrupted()) continue;
    else return false;
  }
  if (done == n) return true;
  constexpr size_t kSector = 4096;
  const size_t at = off + done, a = at & ~(kSector - 1), want = off + n - a, len = align_up(want, kSector);
  uint8_t* const b = thread_buffer(len);
  const int fd = f.fd_direct >= 0 ? f.fd_direct : f.fd;
  for (size_t got = 0; got < want;) {
    const int64_t r = read_at(fd, b + got, len - got, a + got);
    if (r < 0 && os::interrupted()) continue;
    if (r <= 0) return false;
    got += (size_t)r;
    if (got < want) got &= ~(kSector - 1);  // (direct reads go on from a sector's edge)
  }
  memcpy(to + done, b + (at - a), n - done);
  return true;
}

// The source bytes of `key` into host memory `dst` on the IO threads; parts of store files go on to the staging
// buffer `stage` (device) as they arrive. state -> 2 (or 3) when everything is read.
void ExpertCache::start_read(int key, uint8_t* dst, std::atomic<int>* state, std::atomic<int>* parts_left,
                             std::atomic<bool>* failed, std::atomic<int64_t>* t_first, std::atomic<int64_t>* t_last,
                             int stage) {
  const int l = key / E_, e = key % E_;
  const LayerSrc& S = *src_[l];
  failed->store(false);
  t_first->store(0);
  t_last->store(0);
  {
    std::lock_guard<std::mutex> g(rmu_);
    st_.nvme_reads++;
    st_.bytes_nvme += (double)src_bytes(l, e);
  }
  auto finish = [this, state, failed] {
    state->store(failed->load() ? 3 : 2, std::memory_order_release);
    std::lock_guard<std::mutex> g(rmu_);
    rcv_.notify_all();
  };
  if (std::vector<Opts::Piece> ps; S.ckpt && o_.pieces && o_.pieces(l, e, ps)) {  // ... in parts, each at once under way: a few experts are as many requests as the disk wants
    int np = 0;
    for (const Opts::Piece& p : ps) np += p.from ? 0 : (int)((p.n + part_ - 1) / part_);
    parts_left->store(np);
    for (const Opts::Piece& p : ps)
      if (p.from) memcpy(dst + p.dst, p.from, p.n);
    const bool keep = keeps();
    for (const Opts::Piece& p : ps)
      if (!p.from)
        for (size_t o = 0; o < p.n; o += part_)
          io_->submit([this, f = p.f, off = p.off + o, n = std::min(part_, p.n - o), to = dst + p.dst + o, keep, failed, parts_left, t_first, t_last, finish] {
            if (!read_part(f, off, n, to, keep)) failed->store(true);
            int64_t z = 0;
            const int64_t tn = now_ns();
            t_first->compare_exchange_strong(z, tn);
            int64_t prev = t_last->load();
            while (tn > prev && !t_last->compare_exchange_weak(prev, tn)) {}
            if (parts_left->fetch_sub(1) == 1) finish();
          });
    return;
  }
  if (S.ckpt) {  // the model's checkpoint: one job per expert
    parts_left->store(1);
    io_->submit([this, l, e, dst, failed, t_first, t_last, finish] {
      try {
        t_first->store(now_ns());
        o_.ckpt(l, e, dst);
        t_last->store(now_ns());
      } catch (const std::exception& ex) {
        LOGE("expert read: %s", ex.what());
        failed->store(true);
      }
      finish();
    });
    return;
  }
  // store files: aligned ranges, read in parts over all IO threads
  struct Range {
    int fd, fdd;
    size_t off, len, dst;
  };
  Range rg[2];
  int nr = 0;
  size_t real = 0;  // bytes worth streaming to the staging buffer
  if (S.kind == Kind::X16) {
    const size_t gb = align_up(S.gu.group_end(e) - S.gu.group_begin(e), 4096);
    const size_t db = align_up(S.dn.group_end(e) - S.dn.group_begin(e), 4096);
    rg[nr++] = {S.gu.fd, S.gu_d, (size_t)(S.gu.h.data_off + S.gu.group_begin(e)), gb, 0};
    rg[nr++] = {S.dn.fd, S.dn_d, (size_t)(S.dn.h.data_off + S.dn.group_begin(e)), db, gb};
    real = gb + db;
  } else if (S.kind == Kind::Mx4v2) {
    rg[nr++] = {S.f.fd, S.f.fd_direct, (size_t)S.off[e], align_up(S.bytes[e], 4096), 0};
    real = S.bytes[e];
  } else {
    rg[nr++] = {S.f.fd, S.f.fd_direct, (size_t)e * o_.slot, align_up(o_.slot, 4096), 0};
    real = o_.slot;
  }
  uint8_t* stg = stage >= 0 ? stage_ptr(stage) : nullptr;
  int np = 0;
  for (int r = 0; r < nr; r++) np += (int)((rg[r].len + part_ - 1) / part_);
  parts_left->store(np);
  for (int r = 0; r < nr; r++) {
    const Range R = rg[r];
    for (size_t o = 0; o < R.len; o += part_) {
      const size_t n = std::min(part_, R.len - o);
      io_->submit([this, R, o, n, dst, stg, real, failed, parts_left, t_first, t_last, finish] {
        const int fd = R.fdd >= 0 ? R.fdd : R.fd;
        size_t done = 0;
        if (R.fdd >= 0) {  // pages the page cache holds (another process, a buffered load) come from RAM
          while (done < n) {
            const int64_t r = os::pread_cached(R.fd, dst + R.dst + o + done, n - done, R.off + o + done);
            if (r > 0) done += (size_t)r;
            else if (r < 0 && os::interrupted()) continue;
            else break;  // not cached (Windows: cannot tell); EOF
          }
          done &= ~(size_t)4095;  // direct for the rest, from the page boundary
        }
        while (done < n) {
          const int64_t r = read_at(fd, dst + R.dst + o + done, n - done, R.off + o + done);
          if (r < 0 && os::interrupted()) continue;
          if (r <= 0) {
            // a short read past the end of the file is fine for the aligned tail of the last expert
            if (r == 0 && done > 0) break;
            if (r < 0) failed->store(true);
            break;
          }
          done += (size_t)r;
        }
        const size_t at = R.dst + o;
        if (stg && at < real && !failed->load()) {
          if (hipMemcpyAsync(stg + at, dst + at, std::min(n, real - at), hipMemcpyHostToDevice, cst_) != hipSuccess)
            failed->store(true);
        }
        {
          int64_t z = 0;
          const int64_t tn = now_ns();
          t_first->compare_exchange_strong(z, tn);
          int64_t prev = t_last->load();
          while (tn > prev && !t_last->compare_exchange_weak(prev, tn)) {}
        }
        if (parts_left->fetch_sub(1) == 1) finish();
      });
    }
  }
}

// ---------------------------------------------------------------------------------------------- construction
// Whether experts lie coded in RAM. They are asked for in the middle of a step, so each layer waits for their decoding: a launch, some 50 us, and no other work to hide it
// behind. What they give for it is room, and that is worth as much as reads from the drive it saves. Qwen4-35B-A3B, ms a step, as they are | coded: 78 % of the experts in VRAM and RAM
// 18.6 | 20.6 (int8); 28 %: 62.9 | 61.8 (int4); its first layers 31 % 24.7 | 27.0, a prompt of 1000 561 | 431, 16 %: 56.8 | 58.0 and 1186 | 1048 (bf16).
// So where most of them are read from the drive anyway
bool ExpertCache::codes_pay() const {
  static const char* const e = getenv("KORAT_CODED_SHARE");  // (tests)
  if (e) return atof(e) > 0;
  size_t ram = HostMem::get().room((size_t)nl_ * E_ * o_.slot);
  if (o_.ram_cap) ram = std::min(ram, o_.ram_cap);
  if (o_.ram_first) ram = std::min(ram, o_.ram_first);
  if (const char* m = getenv("KORAT_MOE_RAM_MB")) ram = std::min(ram, (size_t)(((size_t)atoll(m) << 20) * o_.share));
  size_t vram = o_.vram_slots ? o_.vram_slots : o_.vram;
  if (const char* m = getenv("KORAT_MOE_VRAM_MB")) vram = (size_t)(((size_t)atoll(m) << 20) * o_.share);
  return (double)(ram + vram) < 0.35 * (double)nl_ * E_ * (double)o_.slot;
}

ExpertCache::ExpertCache(const Opts& o) : o_(o), nl_(o.layers), E_(o.experts), L0_(o.first_layer) {
  const int total = nl_ * E_;
  if (const char* pe = envs("KORAT_MOE_POLICY", "KORAT_DS4_POLICY")) lrfu_ = std::string(pe) != "lru";
  if (const char* le = envs("KORAT_MOE_LRFU", "KORAT_DS4_LRFU")) lam_ = atof(le);
  if (const char* sh = envs("KORAT_MOE_SHADOW", "KORAT_DS4_SHADOW")) shadow_on_ = atoi(sh) != 0;
  if (const char* te = envs("KORAT_MOE_TIMELINE", "KORAT_DS4_TIMELINE")) timeline_ = atoi(te) != 0;
  loglam_ = std::log(lam_);
  K_.assign((size_t)(L0_ + nl_ + 1) * E_, kNone);
  last_.assign(K_.size(), -1);
  usage_.assign((size_t)(L0_ + nl_) * E_, 0.0);
  open_sources();
  bool transform_any = false;
  for (int l = L0_; l < L0_ + nl_; l++) transform_any |= !direct(l);
  // RAM keeps the compute layout when the CPU computes RAM experts, when it is no larger than the source (it then also saves the GPU
  // decode / conversion on every RAM hit), or coded, where that pays; else the source bytes, which may be a coding (x16, mx4v2)
  bool coded = true;
  for (int l = L0_; l < L0_ + nl_; l++) coded &= src_[l]->kind == Kind::X16 || src_[l]->kind == Kind::Mx4v2;
  ram_compute_ = o_.cpu || (transform_any && o_.slot <= sbytes_);
  if (!o_.cpu && (ram_compute_ || !coded) && codes_pay()) {
    coder_ = std::make_unique<ExpertCoder>(o_.slot, L0_ + nl_);
    ram_compute_ = true;
  }
  rbytes_ = ram_compute_ ? align_up(o_.slot, 4096) : sbytes_;  // (coded: once the tables are there)
  // ---- VRAM: staging + decode temps, transient slots, then cache slots
  if (transform_any || coder_) {
    nstage_ = 16;
    if (const char* e = getenv("KORAT_MOE_STAGE")) nstage_ = std::max(2, atoi(e));
    stage_bytes_ = align_up(std::max(transform_any ? sbytes_ : 0, coder_ ? o_.slot + o_.slot / 32 : 0), 4096) + std::max<size_t>(MX4V2_BLOB_SLACK, ExpertCoder::kSlack);
    stage_ = DBuf((size_t)nstage_ * stage_bytes_, false);
    bool bf = false;
    for (int l = L0_; l < L0_ + nl_; l++) bf |= src_[l]->kind == Kind::X16 || src_[l]->kind == Kind::Bf16;
    if (bf && o_.convert && !o_.convert_src) {
      tmp_bytes_ = (size_t)6 * o_.inter * o_.hidden;
      tmp_ = DBuf((size_t)nstage_ * tmp_bytes_, false);
    }
    djobs_ = DBuf((size_t)kJobRing * nstage_ * sizeof(Mx4v2Job), false);
    HIP_CHECK(hip_host_malloc((void**)&hjobs_, (size_t)kJobRing * nstage_ * sizeof(Mx4v2Job)));
    desc_cap_ = (size_t)nstage_ * 1024;
    ddesc_ = DBuf((size_t)kJobRing * desc_cap_ * sizeof(x16::Blk), false);
    HIP_CHECK(hip_host_malloc((void**)&hdesc_, (size_t)kJobRing * desc_cap_ * sizeof(x16::Blk)));
    for (int i = 0; i < nstage_; i++) {
      hipEvent_t ev;
      HIP_CHECK(hipEventCreateWithFlags(&ev, hipEventDisableTiming));
      stage_ev_.push_back(ev);
    }
  }
  // transient slots: misses not admitted to VRAM, a batch at a time (a prefill layer's RAM experts go in waves)
  nt_ = std::max(2 * o_.topk, (int)std::min<size_t>(32, ((size_t)256 << 20) / o_.slot));
  if (const char* e = getenv("KORAT_MOE_TRANSIENT")) nt_ = std::max(1, atoi(e));
  const size_t fixed = stage_.size() + tmp_.size() + (size_t)nt_ * o_.slot;
  nv_ = (int)std::min<size_t>(o_.vram > fixed ? (o_.vram - fixed) / o_.slot : 0, (size_t)total);
  if (o_.vram_slots) nv_ = (int)std::min<size_t>(o_.vram_slots / o_.slot, (size_t)total);
  if (const char* e = getenv("KORAT_MOE_VRAM_MB")) nv_ = (int)std::min<size_t>((size_t)(((size_t)atoll(e) << 20) * o_.share) / o_.slot, total);
  vram_ = DBuf((size_t)(nv_ + nt_) * o_.slot, false);  // one allocation: x16 decodes address both by offset
  vs_.resize(nv_);
  for (int v = nv_ - 1; v >= 0; v--) vfree_.push_back(v);
  t_batch_.assign(nt_, -1);
  t_wb_.assign(nt_, -1);
  // ---- streams, events, IO
  HIP_CHECK(hipStreamCreateWithFlags(&cst_, hipStreamNonBlocking));
  HIP_CHECK(hipStreamCreateWithFlags(&wst_, hipStreamNonBlocking));
  HIP_CHECK(hipEventCreateWithFlags(&call_ev_, hipEventDisableTiming));
  HIP_CHECK(hipEventCreate(&tl_ev_));
  for (int i = 0; i < kRing; i++)
    for (hipEvent_t* ev : {&bev_[i], &wev_[i], &tev_[i], &rev_[i]}) {
      HIP_CHECK(hipEventCreateWithFlags(ev, hipEventDisableTiming));
      HIP_CHECK(hipEventRecord(*ev, st_main()));
    }
  for (int i = 0; i < kJobRing; i++) {
    HIP_CHECK(hipEventCreateWithFlags(&job_ev_[i], hipEventDisableTiming));
    HIP_CHECK(hipEventRecord(job_ev_[i], cst_));
  }
  part_ = kPart;
  if (const char* e = envs("KORAT_MOE_PART_KB", "KORAT_DS4_PART_KB")) part_ = std::max<size_t>(64, std::min<size_t>(8192, atoi(e))) << 10;
  int nio = (int)std::max<size_t>((size_t)kMinReaders, kInflight / part_);
  if (const char* e = envs("KORAT_MOE_IO_THREADS", "KORAT_DS4_IO_THREADS")) nio = std::max(1, atoi(e));
  io_ = std::make_unique<IoPool>(nio);
  // ---- read buffers (compute-layout RAM: NVMe reads land here, then the GPU converts them)
  if (ram_compute_) {
    nrb_ = 64;
    if (const char* e = getenv("KORAT_MOE_PCACHE")) nrb_ = std::max(8, atoi(e));
    nrb_ = std::max(nrb_, 2 * o_.topk + nstage_);
    rb_mem_ = (uint8_t*)pinned_alloc((size_t)nrb_ * sbytes_);
    rbs_.reset(new RSlot[nrb_]);
    rb_last_.assign(nrb_, 0);
  }
  if (coder_) {
    learn();
    rbytes_ = coder_->bytes();
  }
  // ---- RAM tier: chunks of slots; what the host can spare now, then whatever the host-memory scheduler grants
  cslots_ = (int)std::max<size_t>(1, kChunk / rbytes_);
  const int nchunks = (total + cslots_ - 1) / cslots_;
  rmax_ = nchunks * cslots_;
  rs_.reset(new RSlot[rmax_]);
  for (int i = 0; i < rmax_; i++) {
    rs_[i].state.store(-1);
  }
  chunk_.assign(nchunks, nullptr);
  // the source layout's RAM slots are also where NVMe reads land: keep enough of them for a call's misses
  floor_chunks_ = ram_compute_ ? 0 : std::min(nchunks, (std::max(2 * o_.topk, nstage_) + 4 + cslots_ - 1) / cslots_);
  if (const char* e = getenv("KORAT_MOE_RAM_MB")) o_.ram_cap = (size_t)(((size_t)atoll(e) << 20) * o_.share);
  const size_t max_ram = (size_t)std::max(0, total - nv_) * rbytes_;
  const size_t cap = o_.ram_cap ? std::min(o_.ram_cap, max_ram) : max_ram;
  size_t want = HostMem::get().room(cap);
  if (o_.ram_first) want = std::min(want, o_.ram_first);
  if (o_.ram_cap && want < cap && !o_.ram_first) LOGW("experts: RAM tier capped at %.1f GB, only %.1f GB can be pinned now", cap / 1e9, want / 1e9);
  const int n0 = std::max(floor_chunks_, (int)std::min<size_t>(nchunks, want / ((size_t)rbytes_ * cslots_)));
  for (int c = 0; c < n0; c++) {
    // the room above was a snapshot: another process allocating while these are pinned makes it stale (pinned
    // memory cannot be reclaimed, so overshooting means the OOM killer), check again for every chunk
    if (c >= floor_chunks_ && HostMem::get().mem_available() < HostMem::get().high() + (size_t)cslots_ * rbytes_) {
      LOGI("experts: RAM tier stopped at %.1f GB (host memory low)", ram_bytes_ / 1e9);
      break;
    }
    if (c >= floor_chunks_ && !may_grow()) {
      LOGI("experts: RAM tier stopped at %.1f GB (the driver's pages are used up)", ram_bytes_ / 1e9);
      break;
    }
    chunk_[c] = (uint8_t*)pinned_alloc((size_t)cslots_ * rbytes_);
    ram_bytes_ += (size_t)cslots_ * rbytes_;
    for (int i = c * cslots_; i < (c + 1) * cslots_; i++) {
      rs_[i].state.store(0);
      rfree_.push_back(i);
    }
  }
  std::reverse(rfree_.begin(), rfree_.end());
  fill();
  HostMem::get().add(this);
}

ExpertCache::~ExpertCache() {
  HostMem::get().remove(this);
  io_.reset();  // runs the queued reads, joins the IO threads
  (void)hipStreamSynchronize(cst_);
  (void)hipStreamSynchronize(wst_);
  for (uint8_t* c : chunk_)
    if (c) pinned_free(c);
  if (rb_mem_) pinned_free(rb_mem_);
  if (hjobs_) hip_host_free(hjobs_);
  if (hdesc_) hip_host_free(hdesc_);
  for (auto e : stage_ev_) (void)hipEventDestroy(e);
  for (int i = 0; i < kRing; i++)
    for (hipEvent_t e : {bev_[i], wev_[i], tev_[i], rev_[i]}) (void)hipEventDestroy(e);
  for (int i = 0; i < kJobRing; i++) (void)hipEventDestroy(job_ev_[i]);
  (void)hipEventDestroy(call_ev_);
  (void)hipEventDestroy(tl_ev_);
  (void)hipStreamDestroy(cst_);
  (void)hipStreamDestroy(wst_);
}

uint8_t* ExpertCache::rptr(int s) const { return chunk_[s / cslots_] + (size_t)(s % cslots_) * rbytes_; }

std::string ExpertCache::desc() const {
  std::lock_guard<std::mutex> g(rmu_);
  const double tot = (double)nl_ * E_;
  const int nr = (int)(ram_bytes_ / rbytes_);
  return strf("experts: VRAM %d slots (%.2f GB, %.1f%%) + %d transient, RAM %d slots now (%.2f GB, %.1f%%, %s, grows and "
              "shrinks with free memory%s) of %d, policy %s",
              nv_, nv_ * o_.slot / 1e9, 100.0 * nv_ / tot, nt_, nr, ram_bytes_ / 1e9, 100.0 * nr / tot,
              coder_ ? strf("coded, %.1f%% of the compute layout", 100.0 * rbytes_ / o_.slot).c_str() : ram_compute_ ? "compute layout" : "source bytes", o_.ram_cap ? strf(", at most %.1f GB", o_.ram_cap / 1e9).c_str() : "",
              nl_ * E_, (std::string(lrfu_ ? strf("lrfu %.3f", lam_).c_str() : "lru") + (shadow_on_ ? " shadow-first" : "")).c_str());
}

std::string ExpertCache::waits() const {
  auto open = [](hipEvent_t e) { return hipEventQuery(e) != hipSuccess; };
  std::string s = strf("layer %d, call %" PRId64 ", batch %" PRId64 ", write-back %" PRId64 "; copy stream %s, write-back stream %s; call start %s;", layer_, call_, batch_, wb_,
                       hipStreamQuery(cst_) == hipSuccess ? "idle" : "BUSY", hipStreamQuery(wst_) == hipSuccess ? "idle" : "BUSY", open(call_ev_) ? "OPEN" : "past");
  for (int k = 0; k < 6; k++) {
    if (batch_ >= k) s += strf(" batch %" PRId64 " there %s, used %s;", batch_ - k, open(tev_[(batch_ - k) % kRing]) ? "OPEN" : "yes", open(bev_[(batch_ - k) % kRing]) ? "OPEN" : "yes");
    if (wb_ > k) s += strf(" write-back %" PRId64 " read %s, down %s;", wb_ - 1 - k, open(rev_[(wb_ - 1 - k) % kRing]) ? "OPEN" : "yes", open(wev_[(wb_ - 1 - k) % kRing]) ? "OPEN" : "yes");
  }
  return s;
}

ExpertCache::Holds ExpertCache::holds() const {
  std::lock_guard<std::mutex> g(rmu_);
  return {nv_, (int)(ram_bytes_ / rbytes_), nl_ * E_, (double)nv_ * o_.slot, (double)ram_bytes_};
}

size_t ExpertCache::vram_bytes() const { return vram_.size() + stage_.size() + tmp_.size() + luts_.size() + (coder_ ? coder_->vram() : 0); }

bool ExpertCache::may_miss() const {
  std::lock_guard<std::mutex> g(rmu_);
  return (size_t)nv_ + ram_bytes_ / rbytes_ < (size_t)nl_ * E_;
}

void ExpertCache::save_usage(const std::string& path) const {
  std::ofstream f(path, std::ios::binary);
  f.write((const char*)(usage_.data() + (size_t)L0_ * E_), (size_t)nl_ * E_ * sizeof(double));
}

int ExpertCache::crossover() const {
  if (!o_.cpu || !cpuc_.time) return 0;
  const double ts = o_.slot / rate::h2d() + 4e-6;
  for (int n = 1; n <= 4096; n++)
    if (cpuc_.time(n) > ts) return n;
  return 4096;
}

// ---------------------------------------------------------------------------------------------- scores
double ExpertCache::kprior(int key) const {
  if (!lrfu_ || last_[key] != now_) return K_[key];
  const double s = std::exp(K_[key] + now_ * loglam_) - 1.0;  // one use per step
  return s > 1e-9 ? std::log(s) - now_ * loglam_ : kNone;
}

double ExpertCache::touch(int key, double add) {
  last_[key] = now_;
  if (!lrfu_) {
    static int64_t tick = 0;
    K_[key] = (double)now_ + 1e-9 * (double)(++tick % 100000000);
    return K_[key];
  }
  const double k = K_[key];
  const double s = (k <= kNone / 2 ? 0.0 : std::exp(k + now_ * loglam_)) + add;
  K_[key] = std::log(s) - now_ * loglam_;
  return K_[key];
}

// a RAM entry's value per byte: uses per second (decayed score x (1 - lam) x steps per second, fading while the
// engine is idle) x seconds to read it back from NVMe / its bytes
double ExpertCache::value_of(double k) const {
  if (k <= kNone / 2) return 0;
  const double s = lrfu_ ? std::exp(k + now_ * loglam_) : std::pow(lam_, (double)now_ - k);
  const double idle = last_call_ns_ ? (now_ns() - last_call_ns_) / 1e9 : 0;
  const double ups = ups_ * std::exp(-idle / 30.0);
  return s * (1 - lam_) * ups / rate::nvme();
}

// ---------------------------------------------------------------------------------------------- RAM tier
void ExpertCache::ram_index(int s, bool in) {
  RSlot& r = rs_[s];
  auto& set = r.shadow ? rshadow_ : rset_;
  if (r.key < 0) return;
  if (in) set.insert({K_[r.key], s});
  else set.erase({K_[r.key], s});
}

void ExpertCache::ram_drop(int s) {
  RSlot& r = rs_[s];
  if (r.key < 0) return;
  ram_index(s, false);
  rwhere_.erase(r.key);
  r.key = -1;
  r.prefetched = false;
  r.shadow = false;
}

// lock held: a slot to reuse. Free first; then (shadow-first) the lowest copy of a VRAM-resident expert that is not
// among the next VRAM victims; then the lowest entry overall. kmin: only an entry scored below it (admission).
int ExpertCache::ram_victim(bool demand, double kmin) {
  if (!rfree_.empty()) {
    const int s = rfree_.back();
    rfree_.pop_back();
    return s;
  }
  // the tier is full: worth growing if it can (the host-memory scheduler asks)
  if ((o_.ram_cap == 0 || ram_bytes_ < o_.ram_cap) && ram_bytes_ / rbytes_ + nv_ < (size_t)nl_ * E_) want_more_ = true;
  auto ok = [&](int s) { return rs_[s].pin == 0 && rs_[s].protect <= call_ && settled(s); };
  int v = -1;
  bool sh = false;
  if (shadow_on_)
    for (auto it = rshadow_.upper_bound({vthr_, INT32_MAX}); it != rshadow_.end(); ++it)
      if (ok(it->second)) {
        v = it->second;
        sh = true;
        break;
      }
  if (v < 0) {
    double kv = 0;
    for (auto& set : {&rset_, &rshadow_})
      for (auto it = set->begin(); it != set->end(); ++it) {
        if (set == &rshadow_ && shadow_on_ && it->first > vthr_) break;  // those are the shadow candidates above
        if (!ok(it->second)) continue;
        if (v < 0 || it->first < kv) {
          v = it->second;
          kv = it->first;
        }
        break;
      }
    if (v >= 0 && !demand && kprior(rs_[v].key) >= kmin) return -1;  // admission: the newcomer must outrank it
  }
  if (v < 0) return -1;
  (sh ? st_.ram_evict_shadow : st_.ram_evict_other)++;
  ram_drop(v);
  return v;
}

// source-layout RAM slot for key with its NVMe read started (stage >= 0: its parts also go to that staging buffer)
int ExpertCache::ram_get(int key, bool prefetch, int stage, bool demand) {
  int v;
  bool wait_h2d;
  {
    std::lock_guard<std::mutex> lk(rmu_);
    auto it = rwhere_.find(key);
    if (it != rwhere_.end()) {
      RSlot& s = rs_[it->second];
      if (demand) s.pin++;
      if (!prefetch && s.prefetched) {
        s.prefetched = false;
        st_.prefetch_used++;
      }
      return it->second;
    }
    v = ram_victim(demand, prefetch ? kprior(key) : kNone);
    if (v < 0) return -1;
    RSlot& s = rs_[v];
    s.key = key;
    s.pin = demand ? 1 : 0;
    s.prefetched = prefetch;
    s.protect = prefetch ? call_ + 2 : 0;
    s.shadow = vwhere_.count(key) > 0;
    s.stage = stage;
    s.state.store(1);
    rwhere_[key] = v;
    ram_index(v, true);
    wait_h2d = s.h2d_pending;
    s.h2d_pending = false;
    if (prefetch) st_.prefetch_reads++;
  }
  RSlot& s = rs_[v];
  if (wait_h2d) HIP_CHECK(hipEventSynchronize(h2d_ev(s)));  // a copy out of the slot may still be running
  start_read(key, rptr(v), &s.state, &s.parts_left, &s.failed, &s.t_first, &s.t_last, stage);
  return v;
}

// compute-layout RAM: a read buffer holding key's source bytes (read started), -1 when all are busy
int ExpertCache::rb_get(int key, bool demand, int stage) {
  int v = -1;
  bool wait_h2d;
  {
    std::lock_guard<std::mutex> lk(rmu_);
    auto it = rbwhere_.find(key);
    if (it != rbwhere_.end()) {
      RSlot& s = rbs_[it->second];
      if (demand) s.pin++;
      if (demand && s.prefetched) {
        s.prefetched = false;
        st_.prefetch_used++;
      }
      rb_last_[it->second] = ++rb_tick_;
      return it->second;
    }
    for (int i = 0; i < nrb_; i++) {
      const RSlot& s = rbs_[i];
      if (s.pin || s.state.load() == 1 || s.protect > call_) continue;
      if (v < 0 || rb_last_[i] < rb_last_[v]) v = i;
    }
    if (v < 0) return -1;
    RSlot& s = rbs_[v];
    if (s.key >= 0) rbwhere_.erase(s.key);
    s.key = key;
    s.pin = demand ? 1 : 0;
    s.prefetched = !demand;
    s.protect = demand ? 0 : call_ + 2;
    s.stage = stage;
    s.state.store(1);
    rbwhere_[key] = v;
    rb_last_[v] = ++rb_tick_;
    wait_h2d = s.h2d_pending;
    s.h2d_pending = false;
    if (!demand) st_.prefetch_reads++;
  }
  RSlot& s = rbs_[v];
  if (wait_h2d) HIP_CHECK(hipEventSynchronize(h2d_ev(s)));
  start_read(key, rbptr(v), &s.state, &s.parts_left, &s.failed, &s.t_first, &s.t_last, stage);
  return v;
}

// ---------------------------------------------------------------------------------------------- VRAM
// VRAM slot for key if it outranks the resident expert it would replace (experts of this call are never replaced).
// Scores without the current step (kprior). Replacing an expert that has no RAM copy costs one more transfer (down to
// RAM, or a later NVMe read): the newcomer must lead by one use then (LRFU score units), so a pass over experts used
// about equally (a prefill chunk) does not swap them.
int ExpertCache::vram_admit(int key, double k) {
  if (!nv_) return -1;
  int v = -1;
  if (!vfree_.empty()) {
    v = vfree_.back();
    vfree_.pop_back();
  } else {
    for (auto it = vset_.begin(); it != vset_.end(); ++it) {
      if (vs_[it->second].call == call_) continue;
      const int y = vs_[it->second].key;
      const double ky = kprior(y);
      if (lrfu_) {
        const double sx = k <= kNone / 2 ? 0 : std::exp(k + now_ * loglam_);
        const double sy = ky <= kNone / 2 ? 0 : std::exp(ky + now_ * loglam_);
        if (sx <= sy + (rwhere_.count(y) ? 0.0 : 1.0)) return -1;
      } else if (ky >= k) {
        return -1;
      }
      v = it->second;
      vset_.erase(it);
      break;
    }
    if (v < 0) return -1;
    const int old = vs_[v].key;
    vwhere_.erase(old);
    st_.vram_evict++;
    auto r = rwhere_.find(old);
    if (r == rwhere_.end()) {
      // no RAM copy: the compute layout goes down to RAM (D2H before the slot is reused) if it outranks a RAM entry
      const int s = ram_compute_ ? ram_victim(false, kprior(old)) : -1;
      if (s < 0) {
        st_.vram_evict_lost++;
      } else {
        RSlot& d = rs_[s];
        d.key = old;
        d.pin = 0;
        d.protect = 0;
        d.prefetched = false;
        d.shadow = false;
        d.stage = -1;
        d.wb = wb_;
        d.state.store(4);
        rwhere_[old] = s;
        ram_index(s, true);
        demote_.push_back({v, s});
        st_.ram_writeback++;
      }
    } else {
      ram_index(r->second, false);
      rs_[r->second].shadow = false;
      ram_index(r->second, true);
    }
  }
  vs_[v].key = key;
  vs_[v].call = call_;
  vwhere_[key] = v;
  vset_.insert({K_[key], v});
  auto r = rwhere_.find(key);
  if (r != rwhere_.end()) {
    ram_index(r->second, false);
    rs_[r->second].shadow = true;
    ram_index(r->second, true);
  }
  return v;
}

// copy stream: after the slot's previous readers (kernels of earlier calls: the call-start event, once per call;
// earlier batches of this call) and a write-back reading it
void ExpertCache::vram_wait_free(int v) {
  if (!cst_waited_) {
    HIP_CHECK(hipStreamWaitEvent(cst_, call_ev_, 0));
    cst_waited_ = true;
  }
  if (vs_[v].wb >= 0 && wb_ - vs_[v].wb < kRing) {
    HIP_CHECK(hipStreamWaitEvent(cst_, rev_[vs_[v].wb % kRing], 0));
    vs_[v].wb = -1;
  }
}

// ---------------------------------------------------------------------------------------------- one call
bool ExpertCache::resident(int layer, const std::vector<int>& experts, std::vector<const uint8_t*>& at) const {
  at.resize(experts.size());
  for (size_t i = 0; i < experts.size(); i++) {
    const auto v = vwhere_.find(layer * E_ + experts[i]);  // (only begin() and next_ready() change it, on this thread)
    if (v == vwhere_.end()) return false;
    at[i] = slot(v->second);
  }
  return true;
}

void ExpertCache::begin(int layer, const std::vector<int>& experts, const std::vector<int>& tokens, int T) {
  t0_ = now_ns();
  if (!explicit_now_ && layer == L0_) now_++;
  {  // steps per second
    if (!ups_t_) {
      ups_t_ = t0_;
      ups_now_ = now_;
    } else if (t0_ - ups_t_ > 100000000) {
      const double r = (double)(now_ - ups_now_) / ((t0_ - ups_t_) / 1e9);
      ups_ = ups_ > 0 ? 0.7 * ups_ + 0.3 * r : r;
      ups_t_ = t0_;
      ups_now_ = now_;
    }
    last_call_ns_ = t0_;
  }
  st_.calls++;
  call_++;
  consume();
  call_batch0_ = batch_;
  layer_ = layer;
  T_ = T;
  HIP_CHECK(hipEventRecord(call_ev_, st_main()));
  cst_waited_ = false;
  cur_.clear();
  cpu_list_.clear();
  todo_.clear();
  unstarted_.clear();
  acq_next_ = 0;
  waiting_ = false;
  tf_ = tlast_ = 0;
  nfresh_ = 0;
  fbytes_ = 0;
  std::unique_lock<std::mutex> lk(rmu_);
  // touch every expert first (resident ones move up, so misses never evict them)
  for (size_t i = 0; i < experts.size(); i++) {
    CallExpert c;
    c.e = experts[i];
    c.key = layer * E_ + c.e;
    c.n = tokens.empty() ? 1 : tokens[i];
    st_.uses += c.n;
    usage_[c.key] += c.n;
    const double k0 = K_[c.key];
    auto r = rwhere_.find(c.key);
    if (r != rwhere_.end()) ram_index(r->second, false);
    auto v = vwhere_.find(c.key);
    if (v != vwhere_.end()) vset_.erase({k0, v->second});
    const double k = touch(c.key);
    if (r != rwhere_.end()) ram_index(r->second, true);
    if (v != vwhere_.end()) {
      vset_.insert({k, v->second});
      vs_[v->second].call = call_;
      c.where = 0;
      c.dst = slot(v->second);
      c.vslot = v->second;
      st_.vram_hits++;
    } else {
      c.where = 1;
    }
    cur_.push_back(c);
  }
  st_.expert_uses += (int64_t)cur_.size();
  st_.bytes_used += (double)cur_.size() * o_.slot;
  if (shadow_on_) {  // the 8th lowest VRAM score: experts at or below it are the next VRAM victims, keep their RAM copy
    int q = 0;
    vthr_ = kNone;
    for (auto it = vset_.begin(); it != vset_.end() && q < 8; ++it, q++) vthr_ = it->first;
  }
  // CPU compute (opt-in): RAM-resident experts in the compute layout, the ones few tokens use, as the branch says
  if (o_.cpu && cpuc_.time) {
    std::vector<int> ram;
    for (int i = 0; i < (int)cur_.size(); i++) {
      if (cur_[i].where == 0) continue;
      auto r = rwhere_.find(cur_[i].key);
      if (r != rwhere_.end() && ram_ready(r->second)) ram.push_back(i);
    }
    std::sort(ram.begin(), ram.end(), [&](int a, int b) { return cur_[a].n > cur_[b].n; });
    // the CPU queue and the PCIe queue run in parallel (sharing RAM bandwidth): move the experts with the most
    // tokens to PCIe while that shortens the call
    const double ts = o_.slot / rate::h2d() + 4e-6, floor = ram.size() * (double)o_.slot / rate::ram();
    double Tc = ram.empty() ? 0 : cpuc_.fixed, Ts = 0;
    for (int i : ram) Tc += cpuc_.time(cur_[i].n);
    size_t ns = 0;
    if (cpuc_.stream_min > 0) {
      while (ns < ram.size() && cur_[ram[ns]].n >= cpuc_.stream_min) ns++;
    } else {
      for (; ns < ram.size(); ns++) {
        const double c = cpuc_.time(cur_[ram[ns]].n);
        const double tc_new = ns + 1 == ram.size() ? 0 : Tc - c;
        if (std::max({Ts + ts, tc_new, floor}) >= std::max({Ts, Tc, floor})) break;
        Ts += ts;
        Tc = tc_new;
      }
    }
    for (size_t j = ns; j < ram.size(); j++) {
      CallExpert& c = cur_[ram[j]];
      const int s = rwhere_[c.key];
      rs_[s].pin++;
      c.where = 3;
      c.rs = s;
      c.dst = rptr(s);
      cpu_list_.push_back({ram[j], rptr(s)});
      st_.cpu_experts++;
      st_.cpu_pairs += c.n;
    }
  }
  // misses: a place in device memory (VRAM if admitted), then their source
  int nmiss = 0;
  for (auto& c : cur_) nmiss += c.where == 1;
  const bool decode = nmiss <= nstage_;  // few misses: stream fresh reads into staging as they arrive
  for (int i = 0; i < (int)cur_.size(); i++) {
    CallExpert& c = cur_[i];
    if (c.where != 1) continue;
    todo_.push_back(i);
    c.vslot = vram_admit(c.key, kprior(c.key));
    if (c.vslot >= 0) {
      c.dst = slot(c.vslot);
      st_.admitted++;
    } else {
      st_.transient++;
    }
    auto r = rwhere_.find(c.key);
    if (r != rwhere_.end()) {  // RAM: ready, being read or being written back
      RSlot& s = rs_[r->second];
      s.pin++;
      if (s.prefetched) {
        s.prefetched = false;
        st_.prefetch_used++;
      }
      c.rs = r->second;
      c.started = true;
      if (s.state.load() == 1) st_.inflight_hits++;
      else st_.ram_hits++;
      continue;
    }
    if (ram_compute_) {
      auto b = rbwhere_.find(c.key);
      if (b != rbwhere_.end()) {
        RSlot& s = rbs_[b->second];
        s.pin++;
        if (s.prefetched) {
          s.prefetched = false;
          st_.prefetch_used++;
        }
        c.rs = b->second;
        c.rb = true;
        c.started = true;
        st_.inflight_hits++;
        continue;
      }
    }
    unstarted_.push_back(i);
  }
  lk.unlock();
  if (!demote_.empty()) {  // VRAM victims down to RAM: after the kernels that wrote them, before the slots are reused
    HIP_CHECK(hipStreamWaitEvent(wst_, call_ev_, 0));
    std::vector<ExpertCoder::Down> down;
    for (auto& [v, s] : demote_) {
      if (rs_[s].h2d_pending) {
        HIP_CHECK(hipStreamWaitEvent(wst_, h2d_ev(rs_[s]), 0));
        rs_[s].h2d_pending = false;
      }
      if (coder_) down.push_back({rs_[s].key / E_, slot(v), rptr(s)});
      else HIP_CHECK(hipMemcpyAsync(rptr(s), slot(v), o_.slot, hipMemcpyDeviceToHost, wst_));
      vs_[v].wb = wb_;
    }
    if (coder_) coder_->down(down, wst_, [&](size_t n) { if (n == down.size()) HIP_CHECK(hipEventRecord(rev_[wb_ % kRing], wst_)); });
    else HIP_CHECK(hipEventRecord(rev_[wb_ % kRing], wst_));
    HIP_CHECK(hipEventRecord(wev_[wb_ % kRing], wst_));
    demote_.clear();
    std::lock_guard<std::mutex> g(rmu_);
    wb_++;
  }
  // start the reads of what no tier holds (decode: their parts go on to staging buffers as they arrive)
  std::vector<int> still;
  for (int i : unstarted_) {
    CallExpert& c = cur_[i];
    int stage = -1;
    if (decode && nstage_ && !direct(layer) && !src_[layer]->ckpt) {
      stage = snext_;
      snext_ = (snext_ + 1) % nstage_;
      HIP_CHECK(hipEventSynchronize(stage_ev_[stage]));  // the staging buffer's previous decode is done
      if (!cst_waited_) {  // parts are copied on the copy stream: after this call's start
        HIP_CHECK(hipStreamWaitEvent(cst_, call_ev_, 0));
        cst_waited_ = true;
      }
    }
    const int s = ram_compute_ ? rb_get(c.key, true, stage) : ram_get(c.key, false, stage, true);
    if (s < 0) {
      still.push_back(i);
      continue;
    }
    c.rs = s;
    c.rb = ram_compute_;
    c.started = true;
    c.fresh = decode;
  }
  unstarted_ = still;
  t_issued_ = now_ns();
}

// the main stream's work enqueued so far reads the previous batch's slots
void ExpertCache::consume() {
  if (last_batch_.empty()) return;
  HIP_CHECK(hipEventRecord(bev_[batch_ % kRing], st_main()));
  batch_++;
  last_batch_.clear();
}

void ExpertCache::transform(const std::vector<int>& items, const std::vector<const uint8_t*>& src_dev) {
  // jobs by kind; x16 / bf16 sources decode into the slot (bf16 compute layout) or a temp the model converts
  std::vector<Mx4v2Job> mx;
  std::vector<x16::Blk> d;
  std::vector<std::pair<int, int>> conv;  // (item, temp)
  uint8_t* base = vram_.as<uint8_t>();
  for (size_t j = 0; j < items.size(); j++) {
    const CallExpert& c = cur_[items[j]];
    const int l = c.key / E_, e = c.key % E_;
    const LayerSrc& S = *src_[l];
    if (S.kind == Kind::Mx4v2) {
      mx.push_back({src_dev[j], c.dst});
    } else if (S.kind == Kind::X16) {
      const int I = o_.inter, H = o_.hidden;
      const size_t gb = align_up(S.gu.group_end(e) - S.gu.group_begin(e), 4096);
      uint64_t dst_el;  // element offset of the expert's bf16 rows from `out`
      if (o_.convert) {
        dst_el = (uint64_t)j * (tmp_bytes_ / 2);
        conv.push_back({items[j], (int)j});
      } else {
        dst_el = (uint64_t)(c.dst - base) / 2;
      }
      const uint64_t src0 = (uint64_t)(src_dev[j] - stage_.as<uint8_t>());
      const std::vector<int>& map = *o_.gu_rows;
      const int gbg = S.gu.h.group_blocks, gbd = S.dn.h.group_blocks;
      const int rpb = (int)S.gu.h.block_elems / H;
      const uint64_t g0 = S.gu.boff[(size_t)e * gbg];
      // fragments (no conversion): a block's rows go into the matrix by their row numbers
      const bool fr = !o_.convert && o_.layout != kern::Layout::Rows;
      for (int b = 0; b < gbg; b++) {
        const size_t bi = (size_t)e * gbg + b;
        const int r0 = map[b * rpb];
        d.push_back({src0 + (S.gu.boff[bi] - g0), dst_el + (fr ? 0 : (uint64_t)r0 * H), (uint32_t)S.gu.block_n((int)bi),
                     (uint32_t)S.t_gu, fr ? (uint32_t)H : 0, (uint32_t)r0});
      }
      const uint64_t d0 = S.dn.boff[(size_t)e * gbd], dn_el = dst_el + (uint64_t)2 * I * H;
      for (int b = 0; b < gbd; b++) {
        const size_t bi = (size_t)e * gbd + b;
        const uint64_t el = (uint64_t)b * S.dn.h.block_elems;
        d.push_back({src0 + gb + (S.dn.boff[bi] - d0), dn_el + (fr ? 0 : el), (uint32_t)S.dn.block_n((int)bi), (uint32_t)S.t_dn,
                     fr ? (uint32_t)I : 0, (uint32_t)(el / (uint64_t)I)});
      }
    } else if (S.kind == Kind::Bf16) {
      // checkpoint bf16 rows: the model converts them (row order and format) into the slot
      if (o_.convert_src) o_.convert_src(c.key / E_, (const uint8_t*)src_dev[j], c.dst, cst_);
      else o_.convert((const uint16_t*)src_dev[j], c.dst, cst_);
    }
  }
  const int jb = job_next_;
  if (!mx.empty() || !d.empty()) {
    job_next_ = (job_next_ + 1) % kJobRing;
    HIP_CHECK(hipEventSynchronize(job_ev_[jb]));  // the ring entry's previous upload has run
  }
  if (!mx.empty()) {
    Mx4v2Job* hj = hjobs_ + (size_t)jb * nstage_;
    memcpy(hj, mx.data(), mx.size() * sizeof(Mx4v2Job));
    Mx4v2Job* dj = djobs_.as<Mx4v2Job>() + (size_t)jb * nstage_;
    HIP_CHECK(hipMemcpyAsync(dj, hj, mx.size() * sizeof(Mx4v2Job), hipMemcpyHostToDevice, cst_));
    HIP_CHECK(mx4v2_decode_raw(dj, (int)mx.size(), mx_models_, cst_));
  }
  if (!d.empty()) {
    if (d.size() > desc_cap_) FAIL("experts: %zu x16 blocks in one batch", d.size());
    x16::Blk* hd = hdesc_ + (size_t)jb * desc_cap_;
    memcpy(hd, d.data(), d.size() * sizeof(x16::Blk));
    x16::Blk* dd = ddesc_.as<x16::Blk>() + (size_t)jb * desc_cap_;
    HIP_CHECK(hipMemcpyAsync(dd, hd, d.size() * sizeof(x16::Blk), hipMemcpyHostToDevice, cst_));
    uint16_t* out = o_.convert ? tmp_.as<uint16_t>() : (uint16_t*)base;
    x16::decode_gpu(stage_.as<uint8_t>(), dd, (int)d.size(), luts_.as<uint32_t>(), out, cst_);
    for (auto& [it, t] : conv)
      o_.convert(tmp_.as<uint16_t>() + (size_t)t * (tmp_bytes_ / 2), cur_[it].dst, cst_);
  }
  if (!mx.empty() || !d.empty()) HIP_CHECK(hipEventRecord(job_ev_[jb], cst_));
}

// enqueue the copies (and decodes) that bring these misses (sources ready) into their device slots
void ExpertCache::deliver(const std::vector<int>& idx) {
  const int bid = (int)(batch_ % kRing);
  std::vector<int> tf;               // items that need a transform
  std::vector<const uint8_t*> tsrc;  // their staged source (device)
  std::vector<int> stages;
  std::vector<ExpertCoder::Up> up;  // coded copies out of RAM
  std::vector<int> wb;  // compute layout read from NVMe: write back into RAM
  for (int i : idx) {
    CallExpert& c = cur_[i];
    if (c.vslot < 0) {  // transient slot (ring): after its previous readers and write-back
      const int t = tnext_;
      tnext_ = (tnext_ + 1) % nt_;
      if (!cst_waited_) {
        HIP_CHECK(hipStreamWaitEvent(cst_, call_ev_, 0));
        cst_waited_ = true;
      }
      if (t_batch_[t] >= call_batch0_ && batch_ - t_batch_[t] < kRing)
        HIP_CHECK(hipStreamWaitEvent(cst_, bev_[t_batch_[t] % kRing], 0));
      if (t_wb_[t] >= 0 && wb_ - t_wb_[t] < kRing) HIP_CHECK(hipStreamWaitEvent(cst_, rev_[t_wb_[t] % kRing], 0));
      t_batch_[t] = batch_;
      t_wb_[t] = -1;
      c.dst = tslot(t);
      c.vslot = -1 - t;  // remembered for the write-back bookkeeping
    } else {
      vram_wait_free(c.vslot);
    }
    RSlot& s = c.rb ? rbs_[c.rs] : rs_[c.rs];
    const uint8_t* host = c.rb ? rbptr(c.rs) : rptr(c.rs);
    const int l = c.key / E_;
    const bool compute_layout = !c.rb && ram_compute_;  // a compute-layout RAM copy: straight into the slot
    if (compute_layout && coder_) {
      const int sg = snext_;
      snext_ = (snext_ + 1) % nstage_;
      HIP_CHECK(hipEventSynchronize(stage_ev_[sg]));
      const size_t nb = ExpertCoder::held(host);
      HIP_CHECK(hipMemcpyAsync(stage_ptr(sg), host, nb, hipMemcpyHostToDevice, cst_));
      st_.bytes_h2d += (double)nb;
      st_.decoded++;
      up.push_back({l, host, stage_ptr(sg), c.dst});
      stages.push_back(sg);
    } else if (compute_layout || direct(l)) {
      const size_t nb = compute_layout ? o_.slot : std::min(o_.slot, src_bytes(l, c.e));
      HIP_CHECK(hipMemcpyAsync(c.dst, host, nb, hipMemcpyHostToDevice, cst_));
      st_.bytes_h2d += (double)nb;
    } else {
      int sg = s.stage;
      const size_t nb = src_bytes(l, c.key % E_);
      if (sg >= 0) {  // the IO threads already copied the source into its staging buffer
        s.stage = -1;
        st_.streamed++;
      } else {
        sg = snext_;
        snext_ = (snext_ + 1) % nstage_;
        HIP_CHECK(hipEventSynchronize(stage_ev_[sg]));
        HIP_CHECK(hipMemcpyAsync(stage_ptr(sg), host, nb, hipMemcpyHostToDevice, cst_));
      }
      st_.bytes_h2d += (double)nb;
      st_.decoded++;
      tf.push_back(i);
      tsrc.push_back(stage_ptr(sg));
      stages.push_back(sg);
    }
    if (c.rb) wb.push_back(i);
    c.delivered = true;
  }
  if (!tf.empty()) transform(tf, tsrc);
  if (!up.empty()) coder_->up(up, cst_);
  for (int sg : stages) HIP_CHECK(hipEventRecord(stage_ev_[sg], cst_));
  HIP_CHECK(hipEventRecord(tev_[bid], cst_));
  {  // the host slots are free once this batch's copies ran (recorded above: no one may reuse them before)
    std::lock_guard<std::mutex> g(rmu_);
    for (int i : idx) {
      RSlot& s = cur_[i].rb ? rbs_[cur_[i].rs] : rs_[cur_[i].rs];
      s.h2d = batch_;
      s.h2d_pending = true;
      s.pin--;
    }
  }
  // write-back: the compute layout of experts read from NVMe into RAM, when they outrank a RAM entry
  if (!wb.empty() && !learning_) {
    std::vector<std::pair<int, int>> todo;  // (item, RAM slot)
    {
      std::lock_guard<std::mutex> g(rmu_);
      for (int i : wb) {
        CallExpert& c = cur_[i];
        if (rwhere_.count(c.key) || (c.vslot >= 0 && rfree_.empty())) continue;  // VRAM copy: RAM copy only into free room
        const int s = ram_victim(false, kprior(c.key));
        if (s < 0) continue;
        RSlot& r = rs_[s];
        r.key = c.key;
        r.pin = 0;
        r.protect = 0;
        r.prefetched = false;
        r.shadow = c.vslot >= 0;
        r.wb = wb_;
        r.state.store(4);
        rwhere_[c.key] = s;
        ram_index(s, true);
        todo.push_back({i, s});
      }
    }
    if (!todo.empty()) {
      HIP_CHECK(hipStreamWaitEvent(wst_, tev_[bid], 0));
      std::vector<ExpertCoder::Down> down;
      for (auto& [i, s] : todo) {
        if (rs_[s].h2d_pending) {
          HIP_CHECK(hipStreamWaitEvent(wst_, h2d_ev(rs_[s]), 0));
          rs_[s].h2d_pending = false;
        }
        if (coder_) down.push_back({cur_[i].key / E_, cur_[i].dst, rptr(s)});
        else HIP_CHECK(hipMemcpyAsync(rptr(s), cur_[i].dst, o_.slot, hipMemcpyDeviceToHost, wst_));
        CallExpert& c = cur_[i];
        if (c.vslot >= 0) vs_[c.vslot].wb = wb_;
        else t_wb_[-1 - c.vslot] = wb_;
        st_.ram_writeback++;
      }
      if (coder_) coder_->down(down, wst_, [&](size_t n) { if (n == down.size()) HIP_CHECK(hipEventRecord(rev_[wb_ % kRing], wst_)); });
      else HIP_CHECK(hipEventRecord(rev_[wb_ % kRing], wst_));
      HIP_CHECK(hipEventRecord(wev_[wb_ % kRing], wst_));
      std::lock_guard<std::mutex> g(rmu_);
      wb_++;
    }
  }
  for (int i : idx)
    if (cur_[i].vslot < 0) cur_[i].vslot = -1;
  HIP_CHECK(hipStreamWaitEvent(st_main(), tev_[bid], 0));
  last_batch_ = idx;
}

bool ExpertCache::next_ready(std::vector<std::pair<int, const uint8_t*>>& out) {
  out.clear();
  consume();
  if (!waiting_) {
    tw_.reset();
    waiting_ = true;
  }
  if (todo_.empty()) {
    st_.ms_wait_io += tw_.ms();
    return false;
  }
  std::vector<int> ready;
  for (;;) {
    // reads that found no free slot at begin
    if (!unstarted_.empty()) {
      std::vector<int> still;
      for (int i : unstarted_) {
        CallExpert& c = cur_[i];
        const int s = ram_compute_ ? rb_get(c.key, true, -1) : ram_get(c.key, false, -1, true);
        if (s < 0) {
          still.push_back(i);
          continue;
        }
        c.rs = s;
        c.rb = ram_compute_;
        c.started = true;
      }
      unstarted_ = still;
    }
    {
      std::unique_lock<std::mutex> lk(rmu_);
      int ntr = 0, nst = 0;
      for (int i : todo_) {
        CallExpert& c = cur_[i];
        if (!c.started) continue;
        bool ok;
        if (c.rb) ok = rbs_[c.rs].state.load(std::memory_order_acquire) >= 2;
        else ok = settled(c.rs);
        if (!ok) continue;
        if ((c.rb ? rbs_[c.rs] : rs_[c.rs]).state.load() == 3) FAIL("expert read failed (layer %d, expert %d)", c.key / E_, c.e);
        if (!c.rb && rs_[c.rs].state.load() == 6) {
          forget(c, i);
          continue;
        }
        // batch limits: half the transient ring and half the staging buffers, so the next batch's copies overlap
        // this batch's compute instead of waiting for it; at most that many experts per batch
        if ((int)ready.size() == std::max(8, nt_ / 2)) break;
        if (c.vslot < 0 && ntr == std::max(1, nt_ / 2)) continue;
        const bool needs_stage = !c.rb && coder_ ? true : (c.rb || !ram_compute_) && !direct(c.key / E_) && (c.rb ? rbs_[c.rs] : rs_[c.rs]).stage < 0;
        if (needs_stage && nst == std::max(1, nstage_ / 2)) continue;
        ntr += c.vslot < 0;
        nst += needs_stage;
        ready.push_back(i);
      }
      if (!ready.empty()) break;
      if (unstarted_.empty()) rcv_.wait_for(lk, std::chrono::microseconds(200));
    }
  }
  for (int i : ready) {
    const CallExpert& c = cur_[i];
    if (c.fresh) {
      const RSlot& s = c.rb ? rbs_[c.rs] : rs_[c.rs];
      const int64_t a = s.t_first.load(), b = s.t_last.load();
      tf_ = tf_ ? std::min(tf_, a) : a;
      tlast_ = std::max(tlast_, b);
      nfresh_++;
      fbytes_ += (double)src_bytes(c.key / E_, c.e);
    }
  }
  deliver(ready);
  for (int i : ready) {
    out.push_back({i, cur_[i].dst});
    todo_.erase(std::find(todo_.begin(), todo_.end(), i));
  }
  return true;
}

const uint8_t* ExpertCache::acquire(int i) {
  CallExpert& c = cur_[i];
  if (c.where == 0 || c.delivered) return c.dst;
  if (c.where == 3) FAIL("experts: acquire of a CPU expert");
  consume();
  Timer t;
  for (;;) {
    if (!c.started) {
      const int s = ram_compute_ ? rb_get(c.key, true, -1) : ram_get(c.key, false, -1, true);
      if (s >= 0) {
        c.rs = s;
        c.rb = ram_compute_;
        c.started = true;
        unstarted_.erase(std::remove(unstarted_.begin(), unstarted_.end(), i), unstarted_.end());
      }
    }
    if (c.started) {
      std::unique_lock<std::mutex> lk(rmu_);
      const int st = (c.rb ? rbs_[c.rs] : rs_[c.rs]).state.load(std::memory_order_acquire);
      if (st == 3) FAIL("expert read failed (layer %d, expert %d)", c.key / E_, c.e);
      if (!c.rb && settled(c.rs) && rs_[c.rs].state.load() == 6) {
        forget(c, i);
        continue;
      }
      if (c.rb ? st >= 2 : ram_ready(c.rs)) break;
      rcv_.wait_for(lk, std::chrono::microseconds(200));
    } else {
      std::unique_lock<std::mutex> lk(rmu_);
      rcv_.wait_for(lk, std::chrono::microseconds(200));
    }
  }
  st_.ms_wait_io += t.ms();
  deliver({i});
  todo_.erase(std::remove(todo_.begin(), todo_.end(), i), todo_.end());
  return c.dst;
}

void ExpertCache::end() {
  consume();
  if (coder_ && layer_ == L0_) coder_->check(cst_);
  {
    std::lock_guard<std::mutex> g(rmu_);
    for (auto& [i, p] : cpu_list_) rs_[cur_[i].rs].pin--;
  }
  cpu_list_.clear();
  if (!timeline_ || !nfresh_) return;
  HIP_CHECK(hipEventRecord(tl_ev_, st_main()));
  HIP_CHECK(hipEventSynchronize(tl_ev_));
  const int64_t td = now_ns();
  st_.tl_calls++;
  st_.tl_reads += nfresh_;
  st_.tl_bytes += fbytes_;
  st_.tl_head += (tf_ - t0_) / 1e6;
  st_.tl_issue += (t_issued_ - t0_) / 1e6;
  st_.tl_read += (tlast_ - t0_) / 1e6;
  st_.tl_tail += (td - tlast_) / 1e6;
  st_.tl_ideal += fbytes_ / rate::nvme() * 1e3;
}

// ---------------------------------------------------------------------------------------------- prefetch
void ExpertCache::prefetch(int layer, const int* experts, int n) {
  for (int i = 0; i < n; i++) {
    const int key = layer * E_ + experts[i];
    if (vwhere_.count(key)) continue;
    if (ram_compute_) {
      bool have;
      {
        std::lock_guard<std::mutex> g(rmu_);
        have = rwhere_.count(key) || rbwhere_.count(key);
      }
      if (!have) rb_get(key, false, -1);
    } else {
      ram_get(key, true, -1, false);
    }
  }
}

void ExpertCache::prefetch_layer(int layer) {
  {
    std::lock_guard<std::mutex> g(rmu_);
    if (ram_bytes_ / rbytes_ < (size_t)2 * E_ || ram_compute_) return;  // RAM cannot hold this layer and the next one
  }
  for (int e = 0; e < E_; e++) {
    const int key = layer * E_ + e;
    if (!vwhere_.count(key)) ram_get(key, true, -1, false);
  }
}

void ExpertCache::set_idle_prefetch(int layer, const int* ranked, int n, int max_reads) {
  idle_layer_ = layer;
  idle_max_ = max_reads;
  idle_cand_.assign(ranked, ranked + n);
}

void ExpertCache::issue_idle_prefetch() {
  if (idle_layer_ < 0 || idle_layer_ >= L0_ + nl_) {
    idle_layer_ = -1;
    return;
  }
  int issued = 0;
  for (int e : idle_cand_) {
    if (issued >= idle_max_) break;
    const int key = idle_layer_ * E_ + e;
    if (vwhere_.count(key)) continue;
    {
      std::lock_guard<std::mutex> lk(rmu_);
      if (rwhere_.count(key) || rbwhere_.count(key)) continue;
    }
    if ((ram_compute_ ? rb_get(key, false, -1) : ram_get(key, true, -1, false)) >= 0) issued++;
  }
  idle_layer_ = -1;
}

// ---------------------------------------------------------------------------------------------- the coder's tables
// Two experts of every layer, read and converted like misses, into transient slots; what came is the coder's to look at
void ExpertCache::learn() {
  Timer t;
  learning_ = true;
  constexpr int kLook = 2;
  const int G = std::max(1, std::min(nstage_, nt_)) / kLook * kLook;
  std::vector<int> keys;
  for (int l = L0_; l < L0_ + nl_; l++) {
    const int n = o_.count.empty() ? E_ : std::min(E_, o_.count[(size_t)(l - L0_)]);
    for (int k = 0; k < kLook && n; k++) keys.push_back(l * E_ + (int)((int64_t)(2 * k + 1) * n / (2 * kLook)));
  }
  for (size_t j0 = 0; j0 < keys.size(); j0 += (size_t)std::max(kLook, G)) {
    call_++;
    consume();
    call_batch0_ = batch_;
    HIP_CHECK(hipEventRecord(call_ev_, st_main()));
    cst_waited_ = false;
    cur_.clear();
    for (size_t j = j0; j < std::min(keys.size(), j0 + (size_t)std::max(kLook, G)); j++) {
      CallExpert c;
      c.key = keys[j], c.e = keys[j] % E_, c.where = 1;
      c.rs = rb_get(c.key, true, -1);
      if (c.rs < 0) FAIL("experts: no read buffer for a look at them");
      c.rb = c.started = true;
      cur_.push_back(c);
    }
    {
      std::unique_lock<std::mutex> lk(rmu_);
      rcv_.wait(lk, [&] { return std::all_of(cur_.begin(), cur_.end(), [&](const CallExpert& c) { return rbs_[c.rs].state.load() >= 2; }); });
      for (const CallExpert& c : cur_)
        if (rbs_[c.rs].state.load() == 3) FAIL("expert read failed (layer %d, expert %d)", c.key / E_, c.e);
    }
    std::vector<int> all(cur_.size());
    std::iota(all.begin(), all.end(), 0);
    deliver(all);
    HIP_CHECK(hipStreamSynchronize(cst_));
    for (size_t i = 0; i < cur_.size();) {
      const int l = cur_[i].key / E_;
      std::vector<const uint8_t*> at;
      for (; i < cur_.size() && cur_[i].key / E_ == l; i++) at.push_back(cur_[i].dst);
      coder_->learn(l, at, cst_);
    }
    consume();
  }
  sync();
  cur_.clear();
  coder_->ready();
  learning_ = false;
  LOGI("experts: %d looked at in %.0f ms, %.2f MB coded for %.2f (%.1f%%)", (int)keys.size(), t.ms(), coder_->bytes() / 1e6, o_.slot / 1e6, 100.0 * coder_->bytes() / o_.slot);
}

// ---------------------------------------------------------------------------------------------- initial fill
// The most-routed experts overall (usage file: routing counts, comparable across layers) into VRAM, the next into
// RAM; without a usage file every layer gets an equal share, lowest ids first. Scores follow the placement (VRAM
// experts outrank RAM experts), so the first calls do not reshuffle the tiers. Read, decoded / converted and placed
// like misses.
void ExpertCache::fill() {
  const int total = nl_ * E_;
  std::vector<double> use;
  if (!o_.usage.empty()) {
    std::ifstream uf(o_.usage, std::ios::binary);
    if (uf) {
      use.resize(total);
      uf.read((char*)use.data(), total * sizeof(double));
      if (!uf) use.clear();
      else LOGI("expert fill order from %s", o_.usage.c_str());
    }
  }
  // fill order: keys (layer-relative index li * E + e)
  std::vector<int> ord(total);
  if (!use.empty()) {
    for (int k = 0; k < total; k++) ord[k] = k;
    std::stable_sort(ord.begin(), ord.end(), [&](int a, int b) { return use[a] > use[b]; });
  } else {
    int n = 0;
    for (int e = 0; e < E_; e++)
      for (int li = 0; li < nl_; li++) ord[n++] = li * E_ + e;
  }
  if (!o_.count.empty()) ord.erase(std::remove_if(ord.begin(), ord.end(), [&](int k) { return k % E_ >= o_.count[k / E_]; }), ord.end());
  double umax = 0;
  for (double u : use) umax = std::max(umax, u);
  // source layout: RAM slots are also the read targets of misses, keep some free
  const int nram = std::max(0, (int)rfree_.size() - (ram_compute_ ? 0 : std::max(2 * o_.topk, nstage_) + 4));
  const int nfill = std::min((int)ord.size(), nv_ + nram);
  Timer t;
  size_t bytes = 0;
  const int G = std::max(1, std::min(nstage_ ? nstage_ : 16, nt_));
  for (int j0 = 0; j0 < nfill; j0 += G) {
    // RAM entries only while the system has the memory: slots filled here cannot be given back before the fill ends,
    // free ones can (another process taking memory during the load)
    if (j0 >= nv_ && HostMem::get().mem_available() < HostMem::get().low()) {
      LOGI("experts: fill stopped after %d of %d (host memory low)", j0, nfill);
      break;
    }
    const int j1 = std::min(nfill, j0 + G);
    // a pseudo call: VRAM for the first nv_ of the order, RAM for the rest (source layout: the read lands in its
    // RAM slot; compute layout: through a transient slot and the write-back)
    call_++;
    consume();
    call_batch0_ = batch_;
    HIP_CHECK(hipEventRecord(call_ev_, st_main()));
    cst_waited_ = false;
    cur_.clear();
    for (int j = j0; j < j1; j++) {
      CallExpert c;
      const int li = ord[j] / E_;
      c.e = ord[j] % E_;
      c.key = (L0_ + li) * E_ + c.e;
      c.where = 1;
      double sc = j < nv_ ? 1.0 : 0.5;
      if (!use.empty()) sc = std::max(1e-3, use[ord[j]] / std::max(umax, 1e-9));
      K_[c.key] = std::log(sc) - now_ * loglam_;
      if (j < nv_) {
        c.vslot = vram_admit(c.key, K_[c.key]);
        c.dst = slot(c.vslot);
      }
      const int s = ram_compute_ ? rb_get(c.key, true, -1) : ram_get(c.key, false, -1, true);
      if (s < 0) FAIL("experts: no read buffer during the fill");
      c.rs = s;
      c.rb = ram_compute_;
      c.started = true;
      bytes += src_bytes(L0_ + li, c.e);
      cur_.push_back(c);
    }
    {
      std::unique_lock<std::mutex> lk(rmu_);
      rcv_.wait(lk, [&] {
        for (auto& c : cur_)
          if ((c.rb ? rbs_[c.rs] : rs_[c.rs]).state.load() < 2) return false;
        return true;
      });
      for (auto& c : cur_)
        if ((c.rb ? rbs_[c.rs] : rs_[c.rs]).state.load() == 3) FAIL("expert read failed (layer %d, expert %d)", c.key / E_, c.e);
    }
    // source layout: RAM experts stay in their RAM slot as read; the rest goes through deliver()
    std::vector<int> dv;
    for (int i = 0; i < (int)cur_.size(); i++) {
      CallExpert& c = cur_[i];
      if (c.vslot >= 0 || ram_compute_) dv.push_back(i);
      else {
        std::lock_guard<std::mutex> g(rmu_);
        rs_[c.rs].pin--;
      }
    }
    if (!dv.empty()) deliver(dv);
    consume();
    sync();
  }
  HIP_CHECK(hipStreamSynchronize(cst_));
  HIP_CHECK(hipStreamSynchronize(wst_));
  {
    std::lock_guard<std::mutex> g(rmu_);
    for (int s = 0; s < rmax_; s++)
      if (rs_[s].key >= 0 && rs_[s].state.load() == 4 && settled(s) && rs_[s].state.load() == 6) {
        ram_drop(s);
        rs_[s].state.store(0);
        rfree_.push_back(s);
      }
  }
  cur_.clear();
  want_more_ = false;
  const int64_t nram_now = (int64_t)rwhere_.size();
  st_ = ExpertStats();
  LOGI("experts filled in %.1f s (%.2f GB read, %d in VRAM, %" PRId64 " in RAM): %s", t.ms() / 1e3, bytes / 1e9, nv_, nram_now,
       desc().c_str());
}

// ---------------------------------------------------------------------------------------------- HostClient
size_t ExpertCache::host_bytes() const {
  std::lock_guard<std::mutex> g(rmu_);
  const size_t floor = (size_t)floor_chunks_ * cslots_ * rbytes_;
  return ram_bytes_ > floor ? ram_bytes_ - floor : 0;
}

double ExpertCache::host_victim_value() {
  std::lock_guard<std::mutex> g(rmu_);
  if (!rfree_.empty()) return 0;
  double v = 1e300;
  if (shadow_on_)
    for (auto it = rshadow_.upper_bound({vthr_, INT32_MAX}); it != rshadow_.end(); ++it)
      if (rs_[it->second].pin == 0) {
        v = 0.05 * value_of(it->first);
        break;
      }
  for (auto it = rset_.begin(); it != rset_.end(); ++it)
    if (rs_[it->second].pin == 0) {
      v = std::min(v, value_of(it->first));
      break;
    }
  return v;
}

double ExpertCache::host_grow_value() {
  std::lock_guard<std::mutex> g(rmu_);
  if (!want_more_ || !rfree_.empty()) return 0;
  // the tier is full and evicting: its next bytes are worth about what it now throws out (an empty tier: anything)
  for (auto it = rset_.begin(); it != rset_.end(); ++it)
    if (rs_[it->second].pin == 0) return std::max(1e-30, value_of(it->first));
  return 1e30;
}

size_t ExpertCache::host_want() {
  std::lock_guard<std::mutex> g(rmu_);
  if (!want_more_) return 0;
  const size_t max_ram = (size_t)std::max(0, nl_ * E_ - nv_) * rbytes_;
  const size_t cap = o_.ram_cap ? std::min(o_.ram_cap, max_ram) : max_ram;
  return cap > ram_bytes_ ? cap - ram_bytes_ : 0;
}

// Past the driver's pages (pinned.h) only while VRAM and RAM hold less than 60 % of the experts. Qwen4-35B-A3B, 3 prefills
// and 300 steps: 22 % held, 113 ms a step, the run 71 s; 57 % with 11 GB registered, 58 ms, 53 s though the queues were
// stopped for 13 of them; 77 % without registered pages, 18-19 ms, 24 s; 86 % with, 16-18 ms, 30 and 47 s (1.5-2.5 s stopped)
// Whether the experts that neither VRAM nor the pinned memory holds fit the memory left free beside them. Then the system's page cache is the third place: what is read once comes out of memory the next
// time (the driver pins about half the RAM only, which leaves gigabytes idle on a machine whose other half nobody uses). The system takes those pages back when anybody wants them, and they count as
// available all the time, so nothing else sees them. Where they would not fit they would push one another out: direct reads then
bool ExpertCache::keeps() {
  static const char* const e = getenv("KORAT_MOE_PAGE_CACHE");  // 0 / 1: never / always (tests)
  if (e) return atoi(e) != 0;
  const int64_t t = now_ns();
  if (t < keeps_until_) return keeps_;
  keeps_until_ = t + 500000000;
  int64_t left = (int64_t)nl_ * E_ - nv_ - (int64_t)(ram_bytes_ / rbytes_);
  if (!o_.count.empty()) left = std::accumulate(o_.count.begin(), o_.count.end(), (int64_t)0) - nv_ - (int64_t)(ram_bytes_ / rbytes_);
  const size_t have = HostMem::get().mem_available(), low = HostMem::get().low();
  const bool k = left > 0 && have > low && (size_t)left * src_bytes(L0_, 0) < have - low;
  if (k != keeps_) LOGI("experts: %lld (%.1f GB) are in neither VRAM nor pinned memory: %s", (long long)left, (double)left * src_bytes(L0_, 0) / 1e9, k ? "the page cache takes them" : "too many for the page cache, read directly");
  return keeps_ = k;
}

bool ExpertCache::may_grow() const {
  return pinned_unmoved((size_t)cslots_ * rbytes_) || nv_ + (double)ram_bytes_ / rbytes_ < 0.6 * nl_ * E_;
}

size_t ExpertCache::host_grow(size_t bytes) {
  const size_t cb = (size_t)cslots_ * rbytes_;
  size_t got = 0;
  while (got + cb <= bytes) {
    int c = -1;
    {
      std::lock_guard<std::mutex> g(rmu_);
      for (int i = 0; i < (int)chunk_.size(); i++)
        if (!chunk_[i]) {
          c = i;
          break;
        }
    }
    if (c < 0 || !may_grow()) break;
    uint8_t* mem = nullptr;
    try {
      mem = (uint8_t*)pinned_alloc(cb);
    } catch (const std::exception& e) {
      LOGW("expert cache: growing the RAM tier failed: %s", e.what());
      break;
    }
    std::lock_guard<std::mutex> g(rmu_);
    chunk_[c] = mem;
    ram_bytes_ += cb;
    for (int i = c * cslots_; i < (c + 1) * cslots_; i++) {
      rs_[i].state.store(0);
      rs_[i].key = -1;
      rfree_.push_back(i);
    }
    got += cb;
  }
  if (got) {
    std::lock_guard<std::mutex> g(rmu_);
    want_more_ = false;
  }
  return got;
}

// Gives back whole chunks: the one whose entries are worth least; its best entries move into slots of other chunks
// that are free or hold cheaper entries before it goes. Runs on the host-memory scheduler's thread, under the lock
// (the moves are host copies of at most one chunk).
size_t ExpertCache::host_shrink(size_t bytes) {
  const size_t cb = (size_t)cslots_ * rbytes_;
  size_t freed = 0;
  while (freed < bytes) {
    uint8_t* mem;
    {
      std::lock_guard<std::mutex> g(rmu_);
      int c = -1;
      double best = 0;
      for (int i = floor_chunks_; i < (int)chunk_.size(); i++) {
        if (!chunk_[i]) continue;
        bool ok = true;
        double v = 0;
        for (int s = i * cslots_; s < (i + 1) * cslots_ && ok; s++) {
          RSlot& r = rs_[s];
          if (r.pin || r.protect > call_ || (r.state.load() != 0 && !settled(s)) ||
              (r.h2d_pending && hipEventQuery(h2d_ev(r)) != hipSuccess))
            ok = false;
          else if (r.key >= 0)
            v += value_of(K_[r.key]) * (r.shadow ? 0.05 : 1);
        }
        if (ok && (c < 0 || v < best)) {
          c = i;
          best = v;
        }
      }
      if (c < 0) break;
      auto in_c = [&](int s) { return s / cslots_ == c; };
      rfree_.erase(std::remove_if(rfree_.begin(), rfree_.end(), in_c), rfree_.end());
      // entries of chunk c, best first: each takes a free slot elsewhere, or replaces the cheapest entry elsewhere
      // that it outranks
      std::vector<std::pair<double, int>> ents;
      for (int s = c * cslots_; s < (c + 1) * cslots_; s++)
        if (rs_[s].key >= 0 && rs_[s].state.load() == 2) ents.push_back({K_[rs_[s].key], s});
      std::sort(ents.rbegin(), ents.rend());
      for (auto& [k, from] : ents) {
        int to = -1;
        if (!rfree_.empty()) {
          to = rfree_.back();
          rfree_.pop_back();
        } else {
          double kt = 0;
          for (auto* set : {&rset_, &rshadow_})
            for (auto it = set->begin(); it != set->end(); ++it) {
              const int x = it->second;
              if (in_c(x) || rs_[x].pin || rs_[x].protect > call_ || rs_[x].state.load() != 2) continue;
              if (it->first < k && (to < 0 || it->first < kt)) {
                to = x;
                kt = it->first;
              }
              break;
            }
          if (to < 0) continue;
          if (rs_[to].h2d_pending && hipEventQuery(h2d_ev(rs_[to])) != hipSuccess) continue;
          ram_drop(to);
          st_.ram_evict_other++;
        }
        memcpy(rptr(to), rptr(from), rbytes_);
        RSlot &a = rs_[from], &b = rs_[to];
        const int key = a.key;
        const bool sh = a.shadow, pf = a.prefetched;
        ram_drop(from);
        b.key = key;
        b.shadow = sh;
        b.prefetched = pf;
        b.protect = 0;
        b.pin = 0;
        b.h2d_pending = false;
        b.stage = -1;
        b.state.store(2);
        rwhere_[key] = to;
        ram_index(to, true);
      }
      for (int s = c * cslots_; s < (c + 1) * cslots_; s++) {
        if (rs_[s].key >= 0) {
          ram_drop(s);
          st_.ram_evict_other++;
        }
        rs_[s].state.store(-1);
        rs_[s].h2d_pending = false;
      }
      mem = chunk_[c];
      chunk_[c] = nullptr;
      ram_bytes_ -= cb;
    }
    pinned_free(mem);
    freed += cb;
  }
  return freed;
}

}  // namespace korat::datapath
