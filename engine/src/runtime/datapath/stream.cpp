#include "runtime/datapath/stream.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <filesystem>
#include "runtime/datapath/io.h"
#include "runtime/datapath/pinned.h"
#include "runtime/datapath/rates.h"
#include "runtime/datapath/spill.h"
#include "runtime/runtime.h"

namespace korat::datapath {

namespace {

std::mutex g_mu;
std::vector<WeightStream*> g_all;

int64_t now_ns() {
  return std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

// unit jobs (one per spilled unit read ahead) and the part reads they fan out to: an NVMe needs many requests in
// flight (8 x 4 MB reach ~12 GB/s with O_DIRECT, kforge hwdb pcie-and-nvme)
IoPool& unit_pool() {
  static IoPool p(2);
  return p;
}
const bool g_ws_stats = [] { const char* e = getenv("KORAT_WS_STATS"); return e && atoi(e) != 0; }();

IoPool& write_pool() {  // spill writes of captured units (background: never ahead of a read)
  static IoPool p(1);
  return p;
}
}  // namespace

WeightStream::WeightStream(std::string name) : name_(std::move(name)), spill_(name_) {
  pending_[0] = pending_[1] = 0;
  std::lock_guard<std::mutex> g(g_mu);
  g_all.push_back(this);
}

WeightStream::~WeightStream() {
  clear();
  std::lock_guard<std::mutex> g(g_mu);
  g_all.erase(std::remove(g_all.begin(), g_all.end(), this), g_all.end());
}

std::vector<WeightStream*> WeightStream::all() {
  std::lock_guard<std::mutex> g(g_mu);
  return g_all;
}

void WeightStream::add(std::vector<Part> parts, size_t bytes, void* host) {
  if (spill_.is_open() && align_up(bytes, 4096) > spill_stride_) FAIL("%s: unit added after spilling", name_.c_str());
  Unit x;
  x.parts = std::move(parts);
  x.bytes = bytes;
  x.resident = host == nullptr;
  x.host = (uint8_t*)host;
  u_.push_back(std::move(x));
  max_bytes_ = std::max(max_bytes_, bytes);
  if (!spill_.is_open()) spill_stride_ = align_up(max_bytes_, 4096);
}

void WeightStream::add_file(std::vector<Part> parts, size_t bytes) {
  Unit x;
  x.parts = std::move(parts);
  x.resident = false;
  x.laid = bytes > 0;
  x.bytes = bytes;
  max_bytes_ = std::max(max_bytes_, bytes);
  if (!spill_.is_open()) spill_stride_ = std::max(spill_stride_, align_up(bytes, 4096));
  u_.push_back(std::move(x));
}

int WeightStream::n_file() const {
  std::lock_guard<std::mutex> g(mu_);
  int n = 0;
  for (const Unit& x : u_) n += !x.resident && !x.host && !x.spill_ok;
  return n;
}

std::vector<size_t> WeightStream::offs(int u) const {
  std::vector<size_t> o;
  for (const Part& p : u_[u].parts) o.push_back(p.off);
  return o;
}

void WeightStream::ensure_slots(size_t need) {
  if (need <= slot_size_) return;
  quiesce();
  sync();  // the main stream's last reads of the old slots
  for (int k = 0; k < 2; k++) {
    slot_[k] = DBuf(need, false);
    HIP_CHECK(hipMemsetAsync(slot_[k].get(), 0, need, st_main()));
  }
  sync();
  slot_size_ = need;
  dirty_ = true;
}

void WeightStream::start() {
  {
    std::lock_guard<std::recursive_mutex> op(op_);
    rebuild();
    if (!order_.empty()) {
      issue();
      issue();
      dirty_ = false;
    }
    started_ = true;
  }
  if (!registered_) {
    HostMem::get().add(this);
    registered_ = true;
  }
}

void WeightStream::quiesce() {
  for (int k = 0; k < 2; k++) {
    std::unique_lock<std::mutex> lk(mu_);
    cv_.wait(lk, [&] { return pending_[k].load() == 0; });
  }
  {
    std::unique_lock<std::mutex> lk(mu_);
    cv_.wait(lk, [&] { return caps_ == 0; });
  }
  cap_slot_[0] = cap_slot_[1] = -1;
  if (cs_) HIP_CHECK(hipStreamSynchronize(cs_));
  // file reads in flight: done, and their buffers dropped (stream-ordered frees). The units they fetched are gone (a
  // loader read's buffers) or not ordered by the slot's ready event (a direct read): the next acquire issues them
  // again (a caller that changes nothing after this, a promote with no room, would else hand out an empty or stale slot)
  for (int k = 0; k < 2; k++)
    if (rdirect_[k]) {
      rb_[k]->wait();
      rb_[k].reset();
      rdirect_[k] = false;
      dirty_ = true;
    }
  for (int k = 0; k < 2; k++)
    if (rload_[k]) {
      rb_[k]->wait();
      rb_[k].reset();
      rtmp_[k].clear();
      rload_[k] = false;
      dirty_ = true;
    }
}

void WeightStream::clear() {
  if (registered_) {  // waits for a shrink / grow of the governor in this stream
    HostMem::get().remove(this);
    registered_ = false;
  }
  std::lock_guard<std::recursive_mutex> op(op_);
  if (edit_u_ >= 0) edit_end();
  quiesce();
  if (cs_) {
    HIP_CHECK(hipStreamDestroy(cs_));
    cs_ = nullptr;
  }
  for (int k = 0; k < 2; k++) {
    if (ready_[k]) HIP_CHECK(hipEventDestroy(ready_[k]));
    if (freed_[k]) HIP_CHECK(hipEventDestroy(freed_[k]));
    ready_[k] = freed_[k] = nullptr;
    slot_[k].reset();
    slot_unit_[k] = -1;
    if (bounce_[k]) pinned_free(bounce_[k]);
    bounce_[k] = nullptr;
    if (capbuf_[k]) pinned_free(capbuf_[k]);
    capbuf_[k] = nullptr;
    if (cap_ev_[k]) HIP_CHECK(hipEventDestroy(cap_ev_[k]));
    cap_ev_[k] = nullptr;
  }
  if (cap_s_) HIP_CHECK(hipStreamDestroy(cap_s_));
  cap_s_ = nullptr;
  grow_ = false;
  cap_said_ = false;
  slot_size_ = 0;
  for (int k = 0; k < 2; k++) {
    rtmp_[k].clear();
    rb_[k].reset();
    rload_[k] = false;
  }
  reload_ = nullptr;
  read_rows_ = nullptr;
  keep_ram_ = false;
  {
    std::lock_guard<std::mutex> g(mu_);
    for (Unit& x : u_)
      if (x.host) pinned_free(x.host);
    u_.clear();
    order_.clear();
    pos_.clear();
    io_err_ = nullptr;
  }
  spill_.reset();
  max_bytes_ = spill_stride_ = 0;
  next_ = 0;
  cons_ = 0;
  dirty_ = started_ = false;
  {
    std::lock_guard<std::mutex> g(rate_mu_);
    passes_.reset();
  }
}

// streamed units in execution order; the two slots exist while any unit is streamed (op_ held)
void WeightStream::rebuild() {
  quiesce();
  size_t need = 0;  // slots: the largest streamed image
  {
    std::lock_guard<std::mutex> g(mu_);
    order_.clear();
    pos_.assign(u_.size(), -1);
    for (int i = 0; i < (int)u_.size(); i++)
      if (!u_[i].resident) {
        pos_[i] = (int)order_.size();
        order_.push_back(i);
        if (u_[i].host || u_[i].spill_ok || direct_file(u_[i])) need = std::max(need, u_[i].bytes);  // others: own buffers
      }
  }
  if (!order_.empty() && !cs_) {
    HIP_CHECK(hipStreamCreateWithFlags(&cs_, hipStreamNonBlocking));
    for (int k = 0; k < 2; k++) {
      HIP_CHECK(hipEventCreateWithFlags(&ready_[k], hipEventDisableTiming));
      HIP_CHECK(hipEventCreateWithFlags(&freed_[k], hipEventDisableTiming));
      HIP_CHECK(hipEventRecord(freed_[k], st_main()));
    }
  }
  if (!order_.empty() && need > slot_size_) ensure_slots(need);
  if (order_.empty() && cs_) {
    sync();
    HIP_CHECK(hipStreamDestroy(cs_));
    cs_ = nullptr;
    for (int k = 0; k < 2; k++) {
      HIP_CHECK(hipEventDestroy(ready_[k]));
      HIP_CHECK(hipEventDestroy(freed_[k]));
      ready_[k] = freed_[k] = nullptr;
      slot_[k].reset();
      if (bounce_[k]) pinned_free(bounce_[k]);
      bounce_[k] = nullptr;
    }
    slot_size_ = 0;
  }
  {
    std::lock_guard<std::mutex> g(mu_);
    slot_unit_[0] = slot_unit_[1] = -1;
  }
  next_ = 0;
  cons_ = 0;
  dirty_ = true;
}

// copy the next streamed unit (execution order, wrapping into the next pass) into its slot
void WeightStream::issue() {
  const int n = (int)order_.size();
  const int u = order_[next_ % n], k = (int)(next_ & 1);
  next_++;
  HIP_CHECK(hipStreamWaitEvent(cs_, freed_[k], 0));
  std::unique_lock<std::mutex> lk(mu_);
  slot_unit_[k] = u;
  rthru_[k] = false;
  Unit& x = u_[u];
  if (rdirect_[k]) {  // waited for by its acquire (or quiesce)
    rb_[k]->wait();
    rb_[k].reset();
    rdirect_[k] = false;
  }
  if (rload_[k]) {  // the slot's previous file read: its buffers go (stream-ordered: its compute is queued)
    lk.unlock();
    rb_[k]->wait();
    if (cap_slot_[k] >= 0) HIP_CHECK(hipEventSynchronize(cap_ev_[cap_slot_[k]]));  // copied out for the spill file
    cap_slot_[k] = -1;
    rtmp_[k].clear();
    rload_[k] = false;
    lk.lock();
  }
  if (x.host && x.bytes > slot_size_ && !reload_) FAIL("%s: unit %d larger than its slot", name_.c_str(), u);
  if (x.host && x.bytes <= slot_size_) {  // the copy is queued and its event recorded under the lock: in_flight() sees it
    HIP_CHECK(hipMemcpyAsync(slot_[k].get(), x.host, x.bytes, hipMemcpyHostToDevice, cs_));
    HIP_CHECK(hipEventRecord(ready_[k], cs_));
    return;
  }
  const size_t b = align_up(x.bytes, 4096);
  if (!x.spill_ok && direct_file(x) && x.bytes <= slot_size_ && keep_ram_ && HostMem::get().room(b) >= b) {
    // read through RAM: into a new image (it stays: a streamed unit from now on), then into the slot like one
    pending_[k] = 1;
    rthru_[k] = true;
    x.reads++;
    const int ver = x.ver;
    lk.unlock();
    unit_pool().submit([this, k, u, b, ver] {
      try {
        uint8_t* h = (uint8_t*)pinned_alloc(b);
        const int64_t r0 = now_ns();
        {
          UploadBatch rb;  // the async queue: in order with the other prefetches
          {
            UploadBatch::Use use(rb);
            read_rows_(u, h, false, offs(u));
          }
          rb.wait();
        }
        ps_read_ns_ += now_ns() - r0;
        HIP_CHECK(hipMemcpyAsync(slot_[k].get(), h, u_[u].bytes, hipMemcpyHostToDevice, cs_));
        HIP_CHECK(hipEventRecord(ready_[k], cs_));
        bool keep;
        {
          std::lock_guard<std::mutex> g(mu_);
          Unit& y = u_[u];
          keep = !y.host && !y.resident && !y.spill_ok && y.ver == ver;
          if (keep) y.host = h;
        }
        if (!keep) {
          HIP_CHECK(hipEventSynchronize(ready_[k]));
          pinned_free(h);
        }
      } catch (...) {
        std::lock_guard<std::mutex> g(mu_);
        io_err_ = std::current_exception();
      }
      std::lock_guard<std::mutex> g(mu_);
      pending_[k] = 0;
      cv_.notify_all();
    });
    return;
  }
  if (!x.spill_ok && direct_file(x) && x.bytes <= slot_size_) {  // straight from the model file into the slot
    lk.unlock();
    rb_[k] = std::make_unique<UploadBatch>();
    rb_[k]->populate = x.pc && x.reads >= 1;
    rb_[k]->after = freed_[k];  // the slot's copies wait for the compute of the unit that held it
    {
      UploadBatch::Use use(*rb_[k]);
      read_rows_(u, slot_[k].as<uint8_t>(), true, offs(u));
    }
    rdirect_[k] = true;
    x.reads++;
    return;
  }
  if (!x.spill_ok || x.bytes > slot_size_) {  // from the model file: the model's loader reads it into fresh buffers
    if (!reload_) FAIL("%s: unit %d has no image", name_.c_str(), u);
    if (x.spill_ok || x.host || direct_file(x)) grow_ = true;  // slots for it at the next pass start
    lk.unlock();
    rb_[k] = std::make_unique<UploadBatch>();
    rb_[k]->populate = x.pc && x.reads >= 1;  // read again: through the page cache, which keeps it while RAM allows
    const int64_t t0 = now_ns();
    {
      UploadBatch::Use use(*rb_[k]);
      reload_(u, rtmp_[k]);
    }
    rt_[k] = (now_ns() - t0) / 1e9;
    if (rtmp_[k].size() != x.parts.size()) FAIL("%s: reload of unit %d gave %zu parts", name_.c_str(), u, rtmp_[k].size());
    rload_[k] = true;
    x.reads++;
    if (!x.laid) {  // first read: the image layout (the part buffers back to back, 256-byte aligned)
      size_t o = 0;
      for (size_t j = 0; j < x.parts.size(); j++) {
        x.parts[j].off = o;
        x.parts[j].bytes = rtmp_[k][j].size();
        o = align_up(o + x.parts[j].bytes, 256);
      }
      std::lock_guard<std::mutex> g(mu_);
      x.bytes = o;
      x.laid = true;
      max_bytes_ = std::max(max_bytes_, o);
      if (!spill_.is_open()) spill_stride_ = std::max(spill_stride_, align_up(o, 4096));
    }
    return;
  }
  // spilled: read into the slot's bounce buffer on an IO thread, which then enqueues the copy (acquire waits for it)
  if (!bounce_[k]) bounce_[k] = (uint8_t*)pinned_alloc(spill_stride_);
  pending_[k] = 1;
  lk.unlock();
  unit_pool().submit([this, k, u] {
    try {
      HIP_CHECK(hipEventSynchronize(ready_[k]));  // the bounce buffer's previous copy ran
      const int64_t r0 = now_ns();
      spill_read(u, bounce_[k]);
      ps_read_ns_ += now_ns() - r0;
      HIP_CHECK(hipMemcpyAsync(slot_[k].get(), bounce_[k], u_[u].bytes, hipMemcpyHostToDevice, cs_));
      HIP_CHECK(hipEventRecord(ready_[k], cs_));
    } catch (...) {
      std::lock_guard<std::mutex> g(mu_);
      io_err_ = std::current_exception();
    }
    std::lock_guard<std::mutex> g(mu_);
    pending_[k] = 0;
    cv_.notify_all();
  });
}

void WeightStream::plan_pcache() {
  HostMem& hm = HostMem::get();
  const size_t avail = hm.mem_available();  // counts the page cache (ours too): stable while the subset is cached
  size_t budget = avail > hm.high() ? (avail - hm.high()) / 4 * 3 : 0, used = 0;
  for (int i : order_) {
    Unit& x = u_[i];
    x.pc = false;
    if (x.host || x.spill_ok || !x.laid) continue;
    if (used + x.bytes > budget) break;  // a prefix: the rest stays O_DIRECT
    x.pc = true;
    used += x.bytes;
  }
}

void WeightStream::restart(int u) {
  sync();
  quiesce();
  size_t need = 0;  // slots: the largest image that can come from RAM / the spill file / the model file as is
  for (int i : order_)
    if (u_[i].host || u_[i].spill_ok || direct_file(u_[i])) need = std::max(need, u_[i].bytes);
  ensure_slots(need);  // released while idle, or a demoted image larger than the slots
  cons_ = pos_[u];
  next_ = pos_[u];
  issue();
  issue();
  dirty_ = false;
}

const uint8_t* WeightStream::acquire(int u) {
  if (!streamed(u)) return nullptr;
  const int64_t t = now_ns();
  if (pos_[u] == 0) {  // a pass starts: passes per second, the value of the host images
    std::lock_guard<std::mutex> g(rate_mu_);
    passes_.add(1, t);
  }
  const int n = (int)order_.size();
  if (g_ws_stats && pos_[u] == 0) {
    pass_stats();
    ps_ = PassStats();
    ps_.t0 = t;
  }
  if (reload_ && pos_[u] == 0) {
    plan_pcache();
    if (grow_.exchange(false)) dirty_ = true;  // units now in the spill file: slots for them
  }
  if (dirty_ || order_[cons_ % n] != u) restart(u);  // out of order (an aborted pass, a placement change)
  const int k = (int)(cons_ & 1);
  if (rdirect_[k]) {
    const int64_t w0 = now_ns();
    rb_[k]->wait();  // the main stream after its copies into the slot
    if (g_ws_stats) {
      ps_.file++;
      ps_.file_wait_s += (now_ns() - w0) / 1e9;
    }
    uint8_t* base = slot_[k].as<uint8_t>();
    for (const Part& p : u_[u].parts)
      if (p.ext) *p.ext = base + p.off;
    return base;
  }
  if (rload_[k]) {
    const int64_t w0 = now_ns();
    rb_[k]->wait();  // the main stream after its reads
    u_[u].rload_s = rt_[k];
    ps_.file++;
    ps_.file_host_s += rt_[k];
    ps_.file_wait_s += (now_ns() - w0) / 1e9;
    for (size_t j = 0; j < u_[u].parts.size(); j++)
      if (u_[u].parts[j].ext) *u_[u].parts[j].ext = rtmp_[k][j].get();
    return rtmp_[k].empty() ? nullptr : rtmp_[k][0].as<uint8_t>();
  }
  {
    const int64_t w0 = g_ws_stats ? now_ns() : 0;
    std::unique_lock<std::mutex> lk(mu_);
    cv_.wait(lk, [&] { return pending_[k].load() == 0; });
    if (io_err_) std::rethrow_exception(io_err_);
    const bool thru = rthru_[k];
    rthru_[k] = false;
    if (g_ws_stats && thru) {
      ps_.file++;
      ps_.file_wait_s += (now_ns() - w0) / 1e9;
    } else if (g_ws_stats) {
      (u_[u].host ? ps_.host : ps_.spill)++;
      if (!u_[u].host) ps_.spill_wait_s += (now_ns() - w0) / 1e9;
    }
  }
  HIP_CHECK(hipStreamWaitEvent(st_main(), ready_[k], 0));
  uint8_t* base = slot_[k].as<uint8_t>();
  for (const Part& p : u_[u].parts)
    if (p.ext) *p.ext = base + p.off;
  return base;
}

void WeightStream::release(int u) {
  if (!streamed(u)) return;
  const int k = (int)(cons_ & 1);
  cons_++;
  HIP_CHECK(hipEventRecord(freed_[k], st_main()));
  if (rload_[k]) maybe_capture(u, k);
  issue();
  if (g_ws_stats) ps_.t1 = now_ns();
}

void WeightStream::pass_stats() {
  PassStats& s = ps_;
  if (!s.t0 || !s.t1) return;
  LOGI("%s pass: %.0f ms; file %d (loader %.0f ms, waits %.0f ms), spill %d (waits %.0f ms, IO %.0f ms), RAM %d; "
       "spill writes started %d, done %d; NVMe %.1f GB/s",
       name_.c_str(), (s.t1 - s.t0) / 1e6, s.file, s.file_host_s * 1e3, s.file_wait_s * 1e3, s.spill,
       s.spill_wait_s * 1e3, ps_read_ns_.exchange(0) / 1e6, s.host, s.caps, ps_writes_.exchange(0), rate::nvme() / 1e9);
  s.t0 = s.t1 = 0;
}

void WeightStream::maybe_capture(int u, int k) {
  Unit& x = u_[u];
  if (x.spill_ok || x.spilling || x.ver != 0 || x.reads < 2 || !x.laid) return;
  const double nvme_s = (double)x.bytes / rate::nvme();
  if (x.rload_s < 1.25 * nvme_s) return;  // its loader only queues reads (as fast as the spill file): keep the file
  if (align_up(x.bytes, 4096) > spill_stride_ || !spill_open()) return;
  int c = -1;
  {
    std::lock_guard<std::mutex> g(mu_);
    for (int i = 0; i < 2 && c < 0; i++)
      if (!cap_busy_[i]) c = i;
    if (c < 0) return;  // both capture buffers busy: this unit is taken on a later pass
    cap_busy_[c] = true;
    x.spilling = true;
    caps_++;
  }
  if (!cap_s_) HIP_CHECK(hipStreamCreateWithFlags(&cap_s_, hipStreamNonBlocking));
  if (!cap_ev_[c]) HIP_CHECK(hipEventCreateWithFlags(&cap_ev_[c], hipEventDisableTiming));
  if (!capbuf_[c]) capbuf_[c] = (uint8_t*)pinned_alloc(spill_stride_);
  if (!cap_said_) {
    cap_said_ = true;
    LOGI("%s: units cached in the spill file as they are used (loader %.0f ms per unit, %.0f ms from NVMe)",
         name_.c_str(), x.rload_s * 1e3, nvme_s * 1e3);
  }
  HIP_CHECK(hipStreamWaitEvent(cap_s_, freed_[k], 0));  // after its reads landed
  for (size_t j = 0; j < x.parts.size(); j++)
    HIP_CHECK(hipMemcpyAsync(capbuf_[c] + x.parts[j].off, rtmp_[k][j].get(), x.parts[j].bytes, hipMemcpyDeviceToHost, cap_s_));
  HIP_CHECK(hipEventRecord(cap_ev_[c], cap_s_));
  cap_slot_[k] = c;
  ps_.caps++;
  const int ver = x.ver;
  write_pool().submit([this, u, c, ver] {
    bool ok = true;
    try {
      HIP_CHECK(hipEventSynchronize(cap_ev_[c]));
      spill_write(u, capbuf_[c]);
    } catch (const std::exception& e) {
      LOGW("%s: spill write of unit %d failed: %s", name_.c_str(), u, e.what());
      ok = false;
    }
    std::lock_guard<std::mutex> g(mu_);
    Unit& y = u_[u];
    y.spilling = false;
    if (ok && y.ver == ver && !y.resident) {
      y.spill_ok = true;
      grow_ = true;
    }
    cap_busy_[c] = false;
    caps_--;
    ps_writes_++;
    cv_.notify_all();
  });
}

uint8_t* WeightStream::host_rw(int u) {
  if (!streamed(u)) return nullptr;
  std::lock_guard<std::recursive_mutex> op(op_);
  quiesce();
  Unit& x = u_[u];
  if (!x.host) {
    uint8_t* h = nullptr;
    if (x.spill_ok) {
      h = (uint8_t*)pinned_alloc(std::max(spill_stride_, align_up(x.bytes, 4096)));
      spill_read(u, h);
    } else if (direct_file(x)) {  // the model file as stored
      h = (uint8_t*)pinned_alloc(std::max(spill_stride_, align_up(x.bytes, 4096)));
      UploadBatch b;
      {
        UploadBatch::Use use(b);
        read_rows_(u, h, false, offs(u));
      }
      b.wait();
    } else {  // converted at load: through the model's loader, then down to RAM
      if (!reload_) FAIL("%s: unit %d has no image", name_.c_str(), u);
      std::vector<DBuf> out;
      UploadBatch b;
      {
        UploadBatch::Use use(b);
        reload_(u, out);
      }
      b.wait();
      if (out.size() != x.parts.size()) FAIL("%s: reload of unit %d gave %zu parts", name_.c_str(), u, out.size());
      if (!x.laid) {
        size_t o = 0;
        for (size_t j = 0; j < x.parts.size(); j++) {
          x.parts[j].off = o;
          x.parts[j].bytes = out[j].size();
          o = align_up(o + out[j].size(), 256);
        }
        std::lock_guard<std::mutex> g(mu_);
        x.bytes = o;
        x.laid = true;
        max_bytes_ = std::max(max_bytes_, o);
        if (!spill_.is_open()) spill_stride_ = std::max(spill_stride_, align_up(o, 4096));
      }
      h = (uint8_t*)pinned_alloc(std::max(spill_stride_, align_up(x.bytes, 4096)));
      for (size_t j = 0; j < x.parts.size(); j++)
        HIP_CHECK(hipMemcpyAsync(h + x.parts[j].off, out[j].get(), x.parts[j].bytes, hipMemcpyDeviceToHost, st_main()));
      sync();
    }
    std::lock_guard<std::mutex> g(mu_);
    x.host = h;
  }
  {
    std::lock_guard<std::mutex> g(mu_);
    x.spill_ok = false;
    x.ver++;
  }
  dirty_ = true;  // the slots may hold the old bytes
  return x.host;
}

uint8_t* WeightStream::edit(int u) {
  std::lock_guard<std::recursive_mutex> op(op_);
  if (edit_u_ == u) return slot_[0].as<uint8_t>();
  edit_end();
  uint8_t* h = host_rw(u);  // also waits for the copies in flight
  ensure_slots(u_[u].bytes);
  HIP_CHECK(hipMemcpyAsync(slot_[0].get(), h, u_[u].bytes, hipMemcpyHostToDevice, st_main()));
  std::lock_guard<std::mutex> g(mu_);
  edit_u_ = u;  // not spilled while edited
  return slot_[0].as<uint8_t>();
}

void WeightStream::edit_end() {
  std::lock_guard<std::recursive_mutex> op(op_);
  if (edit_u_ < 0) return;
  Unit& x = u_[edit_u_];
  HIP_CHECK(hipMemcpyAsync(x.host, slot_[0].get(), x.bytes, hipMemcpyDeviceToHost, st_main()));
  sync();
  std::lock_guard<std::mutex> g(mu_);
  x.spill_ok = false;
  x.ver++;
  edit_u_ = -1;
  dirty_ = true;  // the slots may hold the old bytes: the next acquire copies again
}

// ---------------------------------------------------------------------------------------------- VRAM placement
void WeightStream::release_slots() {
  std::lock_guard<std::recursive_mutex> op(op_);
  if (edit_u_ >= 0) edit_end();
  quiesce();
  sync();  // the main stream's last reads of the slots
  {
    std::lock_guard<std::mutex> g(mu_);
    slot_unit_[0] = slot_unit_[1] = -1;
  }
  for (int k = 0; k < 2; k++) slot_[k].reset();
  slot_size_ = 0;
  dirty_ = true;
}

size_t WeightStream::vram_bytes() const {
  size_t v = slot_bytes();
  for (const Unit& x : u_)
    for (const Part& p : x.parts)
      if (p.own) v += p.own->size();
  return v;
}

bool WeightStream::demote_unit(int u) {
  std::lock_guard<std::recursive_mutex> op(op_);
  Unit& x = u_[u];
  if (!x.resident) return false;
  bool any = false;
  for (const Part& p : x.parts) any |= p.own && *p.own;
  if (!any) return false;
  const size_t b = align_up(x.bytes, 4096);
  // RAM short (under the high watermark with this image): straight to the spill file when there is one
  HostMem& hm = HostMem::get();
  const size_t avail = hm.mem_available();
  // back to the model file: the encoder's RAM tier is the page cache; units used every pass keep a RAM image while
  // RAM allows, else the model file has them (nothing to write) unless they are converted at load (then the spill
  // file: reading the image back costs less than converting it on every pass)
  if (reload_ && x.ver == 0 &&
      (!keep_ram_ || (avail < hm.high() + b && (x.direct || align_up(x.bytes, 4096) > spill_stride_ || !spill_open())))) {
    for (const Part& p : x.parts)
      if (p.own) p.own->reset();
    {
      std::lock_guard<std::mutex> g(mu_);
      x.resident = false;
      x.reads = std::max(x.reads, 1);  // it was worth VRAM: read through the page cache from its first re-read
    }
    if (started_) rebuild();
    return true;
  }
  const bool to_disk = avail < hm.high() + b && spill_open();
  if (!to_disk && avail < hm.low() + b) return false;  // no room in RAM nor on disk: the caller unloads instead
  uint8_t* h = (uint8_t*)pinned_alloc(b);
  for (const Part& p : x.parts)
    if (p.own && *p.own)
      HIP_CHECK(hipMemcpyAsync(h + p.off, p.own->get(), std::min(p.bytes, p.own->size()), hipMemcpyDeviceToHost, st_main()));
  sync();
  if (to_disk) {
    spill_write(u, h);
    pinned_free(h);
    h = nullptr;
  }
  for (const Part& p : x.parts)
    if (p.own) p.own->reset();
  {
    std::lock_guard<std::mutex> g(mu_);
    x.host = h;
    x.resident = false;
    x.spill_ok = to_disk;
  }
  if (started_) rebuild();
  return true;
}

int WeightStream::streamed_gap(int u) const {
  const int n = (int)u_.size();
  int best = n;
  for (int i = 0; i < n; i++)
    if (i != u && !u_[i].resident) {
      const int d = std::abs(i - u);
      best = std::min(best, std::min(d, n - d));
    }
  return best;
}

size_t WeightStream::demote(size_t bytes) {
  std::lock_guard<std::recursive_mutex> op(op_);
  Timer t;
  const size_t v0 = vram_bytes();
  const int n0 = n_streamed();
  for (;;) {
    const size_t v = vram_bytes();
    if (v0 - std::min(v0, v) >= bytes) break;
    int pick = -1, gap = -1;  // the resident unit furthest from the streamed ones (ties: the later one)
    for (int i = 0; i < (int)u_.size(); i++) {
      if (!u_[i].resident) continue;
      bool any = false;
      for (const Part& p : u_[i].parts) any |= p.own && *p.own;
      if (!any) continue;
      const int g = streamed_gap(i);
      if (g >= gap) gap = g, pick = i;
    }
    if (pick < 0 || !demote_unit(pick)) break;
  }
  const size_t v1 = vram_bytes();
  if (v1 < v0)
    LOGI("%s: %d units streamed now (+%d), %.2f GB of VRAM freed in %.0f ms", name_.c_str(), n_streamed(),
         n_streamed() - n0, (v0 - v1) / 1e9, t.ms());
  return v0 > v1 ? v0 - v1 : 0;
}

size_t WeightStream::promote(size_t room) {
  std::lock_guard<std::recursive_mutex> op(op_);
  if (order_.empty()) return 0;
  quiesce();
  size_t taken = 0;
  int moved = 0;
  for (;;) {
    int pick = -1, gap = INT32_MAX;  // the most crowded streamed unit
    int left = 0;
    for (int i = 0; i < (int)u_.size(); i++) {
      if (u_[i].resident) continue;
      left++;
      const int g = streamed_gap(i);
      if (g < gap) gap = g, pick = i;
    }
    if (pick < 0) break;
    Unit& x = u_[pick];
    size_t need = 0;
    for (const Part& p : x.parts) need += p.own ? p.bytes : 0;
    const size_t back = left == 1 ? slot_bytes() : 0;  // the last streamed unit also frees the two slots
    if (taken + need > room + back) break;
    if (!x.laid) break;  // never read yet: its size is unknown
    uint8_t* h = x.host;
    bool tmp = false;
    if (!h && !x.spill_ok) {  // a file unit: read by the model's loader straight into its own buffers
      std::vector<DBuf> out;
      UploadBatch b;
      {
        UploadBatch::Use use(b);
        reload_(pick, out);
      }
      b.wait();
      for (size_t j = 0; j < x.parts.size(); j++) {
        if (x.parts[j].own) *x.parts[j].own = std::move(out[j]);
        if (x.parts[j].ext) *x.parts[j].ext = nullptr;
      }
      {
        std::lock_guard<std::mutex> g(mu_);
        x.resident = true;
      }
      taken += need;
      moved++;
      if (left == 1) taken -= std::min(taken, back);
      continue;
    }
    if (!h) {
      h = (uint8_t*)pinned_alloc(spill_stride_);
      spill_read(pick, h);
      tmp = true;
    }
    for (const Part& p : x.parts) {
      if (!p.own) continue;
      *p.own = DBuf(p.bytes, false);
      HIP_CHECK(hipMemcpyAsync(p.own->get(), h + p.off, p.bytes, hipMemcpyHostToDevice, st_main()));
      if (p.ext) *p.ext = nullptr;
    }
    sync();
    {
      std::lock_guard<std::mutex> g(mu_);
      x.host = nullptr;
      x.resident = true;
      x.spill_ok = false;
    }
    pinned_free(h);
    (void)tmp;
    taken += need;
    moved++;
    if (left == 1) taken -= std::min(taken, back);
  }
  if (moved) {
    rebuild();
    if (!order_.empty()) {
      issue();
      issue();
      dirty_ = false;
    }
    LOGI("%s: %d units back in VRAM, %d streamed from RAM now", name_.c_str(), moved, n_streamed());
  }
  return taken;
}

// ---------------------------------------------------------------------------------------------- spill file
bool WeightStream::spill_open() {
  if (spill_.is_open()) return true;
  const std::string d = spill_dir();
  if (d.empty() || !spill_stride_) return false;
  std::error_code ec;  // room for every unit's image and 4 GB to spare
  const auto sp = std::filesystem::space(d, ec);
  if (ec || (double)sp.available < (double)spill_stride_ * u_.size() + 4e9) {
    LOGW("%s: not enough free space in %s to spill weights", name_.c_str(), d.c_str());
    return false;
  }
  return spill_.open();
}

void WeightStream::spill_write(int u, const uint8_t* src) { spill_.write(spill_off(u), src, u_[u].bytes); }

void WeightStream::spill_read(int u, uint8_t* dst) { spill_.read(spill_off(u), dst, u_[u].bytes); }

// ---------------------------------------------------------------------------------------------- HostClient
bool WeightStream::in_flight(int u) {
  for (int k = 0; k < 2; k++)
    if (slot_unit_[k] == u && (pending_[k] || hipEventQuery(ready_[k]) != hipSuccess)) return true;
  return false;
}

int WeightStream::next_use_dist(int u) const {
  const int n = (int)order_.size();
  if (!n || pos_[u] < 0) return 0;
  return (int)((pos_[u] - cons_ % n + n) % n);
}

size_t WeightStream::host_bytes() const {
  if (!reload_ && spill_dir().empty()) return 0;  // nowhere to put them: not this governor's to take
  std::lock_guard<std::mutex> g(mu_);
  size_t b = 0;
  for (const Unit& x : u_)
    if (!x.resident && x.host) b += align_up(x.bytes, 4096);
  return b;
}

// seconds saved per second per byte of RAM: each streamed unit is read once per pass, from NVMe when spilled
double WeightStream::pass_rate() const {
  std::lock_guard<std::mutex> g(rate_mu_);
  return passes_.get(now_ns());
}

double WeightStream::host_victim_value() {
  if (!host_bytes()) return 1e300;
  return pass_rate() / rate::nvme();
}

double WeightStream::host_grow_value() {
  if (!host_want()) return 0;
  return std::max(1e-30, pass_rate() / rate::nvme());
}

size_t WeightStream::host_want() {
  std::lock_guard<std::mutex> g(mu_);
  size_t b = 0;  // spilled units, and units read from the model file as stored (keep_ram streams; the encoder's
                 // file units have the page cache)
  for (const Unit& x : u_)
    if (!x.resident && !x.host && !x.spilling && (x.spill_ok || (keep_ram_ && direct_file(x)))) b += align_up(x.bytes, 4096);
  return b;
}

// spills the images used furthest ahead (the units just computed: the most time to read them back)
size_t WeightStream::host_shrink(size_t bytes) {
  size_t freed = 0;
  std::unique_lock<std::recursive_mutex> op(op_, std::try_to_lock);
  if (!op) return freed;  // a placement change on the main thread: next round
  std::vector<std::pair<int, int>> cand;  // (distance, unit)
  {
    std::lock_guard<std::mutex> g(mu_);
    for (int i = 0; i < (int)u_.size(); i++)
      if (!u_[i].resident && u_[i].host && i != edit_u_) cand.push_back({next_use_dist(i), i});
  }
  std::sort(cand.rbegin(), cand.rend());
  for (auto& [d, i] : cand) {
    if (freed >= bytes) break;
    int ver;
    bool ok, from_file;
    {
      std::lock_guard<std::mutex> g(mu_);
      ver = u_[i].ver;
      ok = u_[i].spill_ok;
      // the model file has it as is (or it is an encoder's: converted ones are cached in the spill file on use)
      from_file = reload_ && ver == 0 && (u_[i].direct || !keep_ram_);
    }
    if (!ok && !from_file) {  // converted at load or changed in RAM (a LoRA merge): the spill file keeps it
      if (align_up(u_[i].bytes, 4096) > spill_stride_ || !spill_open()) continue;
      spill_write(i, u_[i].host);
    }
    uint8_t* h;
    {
      std::lock_guard<std::mutex> g(mu_);
      if (in_flight(i) || !u_[i].host || u_[i].ver != ver || i == edit_u_) continue;  // in use, or rewritten
      u_[i].spill_ok = ok || !from_file;
      h = u_[i].host;
      u_[i].host = nullptr;
    }
    pinned_free(h);
    freed += align_up(u_[i].bytes, 4096);
  }
  if (freed)
    LOGI("%s: %.2f GB of streamed weights out of RAM (to the spill file, or read from the model file again)",
         name_.c_str(), freed / 1e9);
  return freed;
}

size_t WeightStream::host_grow(size_t bytes) {
  std::unique_lock<std::recursive_mutex> op(op_, std::try_to_lock);
  if (!op) return 0;
  std::vector<std::pair<int, int>> cand;  // the next to be used first
  {
    std::lock_guard<std::mutex> g(mu_);
    for (int i = 0; i < (int)u_.size(); i++)
      if (!u_[i].resident && !u_[i].host && !u_[i].spilling && slot_unit_[0] != i && slot_unit_[1] != i &&
          (u_[i].spill_ok || (keep_ram_ && direct_file(u_[i]))))  // (a unit in a slot: its pass reads it through)
        cand.push_back({next_use_dist(i), i});
  }
  std::sort(cand.begin(), cand.end());
  size_t got = 0;
  for (auto& [d, i] : cand) {
    const size_t b = align_up(u_[i].bytes, 4096);
    if (got + b > bytes) break;
    uint8_t* h = (uint8_t*)pinned_alloc(b);
    if (u_[i].spill_ok) {
      spill_read(i, h);
    } else {  // straight from the model file, in the async queue (behind the passes' own prefetches)
      UploadBatch rb;
      {
        UploadBatch::Use use(rb);
        read_rows_(i, h, false, offs(i));
      }
      rb.wait();
    }
    std::lock_guard<std::mutex> g(mu_);
    if (u_[i].host || u_[i].resident) {
      pinned_free(h);
      continue;
    }
    u_[i].host = h;
    got += b;
  }
  return got;
}

}  // namespace korat::datapath
