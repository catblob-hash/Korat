#include "runtime/datapath/stream.h"
#include "runtime/datapath/codec/coded_kernel.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <utility>
#include "runtime/datapath/io.h"
#include "runtime/datapath/pinned.h"
#include "runtime/datapath/rates.h"
#include "runtime/datapath/spill.h"
#include "runtime/datapath/worth.h"
#include "runtime/runtime.h"

namespace korat::datapath {

namespace {

std::mutex g_mu;
std::vector<WeightStream*> g_all;

int64_t now_ns() {
  return std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

// unit jobs (one per spilled unit read ahead) and the part reads they fan out to: an NVMe needs many requests in

IoPool& unit_pool() {
  static IoPool p(2);
  return p;
}
const bool g_ws_stats = [] { const char* e = getenv("KORAT_WS_STATS"); return e && atoi(e) != 0; }();

IoPool& take_pool() {  // coding what was just read, and spill writes of it (background: never ahead of a read)
  static IoPool p(1);
  return p;
}
constexpr size_t kTurnPiece = (size_t)32 << 20;
// a unit's room in the spill file: its coded image is no longer than the image, but for the tables of a few pieces nothing could be gained on
size_t stride_of(size_t bytes) { return align_up(bytes + bytes / 128 + 65536, 4096); }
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

void WeightStream::add(std::vector<Part> parts, size_t bytes) {
  if (spill_.is_open() && stride_of(bytes) > spill_stride_) FAIL("%s: unit added after spilling", name_.c_str());
  Unit x;
  x.parts = std::move(parts);
  x.bytes = bytes;
  u_.push_back(std::move(x));
  max_bytes_ = std::max(max_bytes_, bytes);
  if (!spill_.is_open()) spill_stride_ = stride_of(max_bytes_);
}

void WeightStream::coming(int u, std::shared_ptr<UploadBatch> b) {
  if (coming_.size() <= (size_t)u) coming_.resize((size_t)u + 1);
  coming_[(size_t)u] = std::move(b);
  coming_n_++;
}

void WeightStream::here(int u) {
  if (!coming_n_ || (size_t)u >= coming_.size() || !coming_[(size_t)u]) return;
  const std::shared_ptr<UploadBatch> b = std::move(coming_[(size_t)u]);
  coming_[(size_t)u] = nullptr;
  coming_n_--;
  b->wait();
}

void WeightStream::add_file(std::vector<Part> parts, size_t bytes) {
  Unit x;
  x.parts = std::move(parts);
  x.resident = false;
  x.laid = bytes > 0;
  x.bytes = bytes;
  max_bytes_ = std::max(max_bytes_, bytes);
  if (!spill_.is_open()) spill_stride_ = std::max(spill_stride_, stride_of(bytes));
  u_.push_back(std::move(x));
}

size_t WeightStream::coded_bytes(int u) const {
  std::lock_guard<std::mutex> g(mu_);
  return u_[u].code ? u_[u].code->bytes() : u_[u].bytes;
}

std::vector<int8_t>& WeightStream::ways(size_t parts) {
  std::lock_guard<std::mutex> g(mu_);
  return ways_[parts];
}

std::vector<Span> WeightStream::own_spans(const Unit& x) const {
  std::vector<Span> v;
  for (const Part& p : x.parts) v.push_back(p.own && *p.own ? Span{p.own->as<uint8_t>(), p.off, std::min(p.bytes, p.own->size())} : Span{nullptr, p.off, 0});
  return v;
}

int WeightStream::n_file() const {
  std::lock_guard<std::mutex> g(mu_);
  int n = 0;
  for (int i = 0; i < (int)u_.size(); i++) n += !u_[i].resident && !u_[i].host && !u_[i].spill_ok && !(turns(i) && (!u_[i].bits.empty() || turn_.only[0] == i || turn_.only[1] == i));
  return n;
}

std::vector<size_t> WeightStream::offs(int u) const {
  std::vector<size_t> o;
  for (const Part& p : u_[u].parts) o.push_back(p.off);
  return o;
}

// ---------------------------------------------------------------------------------------------- coded or as they are
static double forced_share() {  // tests
  static const double f = [] { const char* e = getenv("KORAT_CODED_SHARE"); return e ? atof(e) : -1.0; }();
  return f;
}
static bool spread(int64_t j, int64_t m, int64_t n) { return (j + 1) * m / n > j * m / n; }  // m of n, evenly: is the j-th one of them?

bool WeightStream::stays_away(int j) const {
  const int n = started_ ? (int)order_.size() : expect_n_;
  return !turn_.on && turn_to_ != 1 && n >= 3 && j >= 0 && away_ > 0 && spread(j, std::min(away_, n), n);
}

bool WeightStream::coded_turn(int u) const {
  int n = started_ ? (int)order_.size() : expect_n_, j = started_ ? pos_[u] : came_;
  if (n <= 0 || j < 0) return share_ > 0;
  if (started_ && (turn_.on || turn_to_ == 1)) {  // (those that turn lie as they are, so the others make up the share)
    if (j % 2 == 0) return false;
    const int m = (int)std::ceil(share_ * n - 1e-6);
    return n /= 2, spread(j / 2, std::min(m, n), n);
  }
  if (n >= 3 && away_ > 0 && away_ < n) j -= (int)((int64_t)j * away_ / n), n -= away_;  // (among those that lie in RAM)
  return spread(j, (int)std::ceil(share_ * n - 1e-6), n);
}

bool WeightStream::takes_coded(int u, bool read) const {
  if (plain_most_ >= 0 && !turn_.on && turn_to_ != 1 && forced_share() < 0) {
    int plain = 0, coded = 0;
    for (int i : order_)
      if (u_[i].host && u_[i].code) (u_[i].code->plain() ? plain : coded)++;
    if (!read) return coded <= coded_most_;
    if (plain >= plain_most_) return true;
    if (coded >= coded_most_) return false;
  }
  return coded_turn(u);
}

static size_t ram_cap() {  // tests: so much RAM for a stream's units and no more, whatever is free
  static const size_t c = [] { const char* e = getenv("KORAT_STREAM_RAM_GB"); return e ? (size_t)(atof(e) * 1e9) : SIZE_MAX / 4; }();
  return c;
}
size_t WeightStream::room(size_t have) const {
  // (the driver's pages only: a few registered ones and Linux stops the queues, pinned.h)
  return std::min(ram_cap(), have + std::min(HostMem::get().room(SIZE_MAX / 4), pinned_unmoved_left()));
}

// What a plan may count on: a little less, for coded sizes are only known when they are there, and blocks are rounded up. (A plan that fits to the last byte leaves its last unit with the drive, beside another one)
static double plan_room(size_t room) { return std::max(0.0, (double)room - 48e6); }

static Machine machine(bool packed) {
  Machine m{rate::h2d(), std::max(rate::ram(), rate::h2d()), rate::nvme()};
  m.crossings = Uploader::crossings(packed);
  m.buffer = (double)Uploader::ahead_buffer(packed), m.holds = (double)Uploader::kAheadWeights, m.least = Uploader::kAheadLeast;
  return m;
}

static int turn_switch() {  // tests: 1: units turn wherever they can, 0: never
  static const int f = [] { const char* e = getenv("KORAT_TURN"); return e ? atoi(e) : -1; }();
  return f;
}
static bool forced_turn() { return turn_switch() > 0; }

// A small unit pays for its last piece even if the next unit could fill it.
static double decode_cost(const std::vector<size_t>& sizes, double bytes) {
  const CodedKernel& kernel = CodedLink::get().kernel();
  double seconds = 0;
  for (size_t size : sizes) if (size) seconds += kernel.seconds((double)size);
  return seconds / bytes;
}

void WeightStream::expect(const std::vector<size_t>& sizes, bool busy, double stored) {
  const int n = (int)sizes.size();
  size_t bytes = 0;
  for (size_t size : sizes) bytes += size;
  expect_n_ = n;
  came_ = 0;
  ratio_ = rate::kCoded;
  stored_ = stored;
  share_ = 1;
  away_ = ring_ = 0;
  plain_most_ = coded_most_ = -1;
  if (busy && bytes && n) {  // (as if the copies were just hidden)
    const double cost = decode_cost(sizes, (double)bytes);
    const InRam a = place_in_ram(n, (double)bytes / n, ratio_, stored_, {(double)bytes / rate::h2d(), cost}, plan_room(room(0)), machine(stored < 1));
    away_ = a.away;
    share_ = a.away < n ? (double)a.coded / (n - a.away) : 1;
    ring_ = a.ring;  // (asked for with the first reads)
    if (g_ws_stats) {
      const Machine m = machine(stored < 1);
      LOGI("%s expects %d units of %.3f GB: %d as they are, %d coded, %d with the drive, a ring of %d, %.0f ms (room %.2f GB, coded all %.1f longer; link %.1f, RAM %.1f / %.1f, drive %.1f GB/s)", name_.c_str(), n, (double)bytes / n / 1e9, a.plain, a.coded, a.away, a.ring, a.pass * 1e3, (double)room(0) / 1e9,
           (double)bytes * cost * 1e3, m.link / 1e9, m.ram / 1e9, m.crossings, m.drive / 1e9);
    }
  }
  if (forced_share() >= 0) share_ = forced_share();
}

// A pass starts: the times of one before are looked at, and this one is timed if it is among the first or it is time to look again
void WeightStream::look_pass() {
  const int n = (int)order_.size();
  if (look_state_ == 1) {
    if (look_n_ == n) {
      HIP_CHECK(hipEventRecord(look_[1], st_main()));
      look_state_ = 2;
    } else {
      look_state_ = 0;  // (left in the middle)
    }
  }
  if (look_state_ == 2) {
    if (hipEventQuery(look_[1]) != hipSuccess) return;
    look_state_ = 0;
    weigh();
  }
  if (!keep_ram_ || n < 3 || coming_n_ || (looks_++ >= 9 && looks_ % 16)) return;  // (a pass that waits for the drive tells nothing)
  while (look_.size() < 2 + 2 * (size_t)n) HIP_CHECK(hipEventCreate(&look_.emplace_back()));
  HIP_CHECK(hipEventRecord(look_[0], st_main()));
  look_state_ = 1;
  look_n_ = 0;
}

void WeightStream::look_wait(int u, bool over) {
  if (look_state_ != 1) return;
  if (over && pos_[u] != look_n_) {
    look_state_ = 0;
    return;
  }
  HIP_CHECK(hipEventRecord(look_[2 + 2 * (size_t)pos_[u] + over], st_main()));
  look_n_ += over;
}

void WeightStream::weigh() {
  auto s = [&](size_t a, size_t b) {
    float ms = 0;
    return hipEventElapsedTime(&ms, look_[a], look_[b]) == hipSuccess ? std::max(0.0, ms * 1e-3) : 0.0;
  };
  const double T = s(0, 1);
  double W = 0, held = 0;  // held: at units from the drive
  std::vector<double> waits;
  for (size_t i = 0; i < order_.size(); i++) waits.push_back(s(2 + 2 * i, 3 + 2 * i)), W += waits.back();
  double all = 0, coded = 0;
  std::vector<size_t> sizes;
  std::vector<std::shared_ptr<const Coded>> images;
  size_t have = 0;
  InRam now;
  double spare = -1;
  {
    std::lock_guard<std::mutex> g(mu_);
    if (can_turn()) spare = (double)kTurnPiece;
    have = turn_.held + ring_held();
    now.ring = ring_;
    for (int u : order_) {
      const Unit& x = u_[u];
      all += (double)x.bytes;
      sizes.push_back(x.bytes);
      if (turns(u)) {
        const bool there = !x.bits.empty() || turn_.only[0] == u || turn_.only[1] == u;
        (there ? now.plain : now.away)++, now.turning++;
        continue;
      }
      // settle() may have released an image while keeping its description.
      if ((x.host || x.spill_ok) && x.code && !x.code->plain()) {
        images.push_back(x.code);
        coded += (double)x.bytes;
      }
      (!x.host ? now.away : x.code->plain() ? now.plain : now.coded)++;
      if (!x.host) held += waits[(size_t)pos_[u]];
      have += x.held();
    }
  }
  if (T <= 0 || all <= 0) return;
  auto usual = [](std::vector<double> c) {  // (what else runs beside a pass, and the time between two pictures, only make it longer: the third shortest of nine, the shortest of a few)
    const size_t mid = (c.size() - 1) / 4;
    std::nth_element(c.begin(), c.begin() + (std::ptrdiff_t)mid, c.end());
    return c[mid];
  };
  times_.push_back(T);
  if (times_.size() > 9) times_.erase(times_.begin());
  if (turn_.on && !forced_turn() && turn_was_ > 0 && times_.size() >= 6 && usual(times_) > 0.99 * turn_was_) {
    LOGI("%s: passes with units that turn take %.0f ms, %.0f before: they stay in RAM", name_.c_str(), usual(times_) * 1e3, turn_was_ * 1e3);
    turn_no_ = true;
    turn_to_ = 0;
    return;
  }
  if (before_s_ > 0 && times_.size() >= 8) {
    const double t = usual(times_), was = std::exchange(before_s_, 0);
    settled_ = (double)room(have);
    if (t > 0.99 * was) {
      LOGI("%s: a pass takes %.0f ms so, and %.0f before: back to %d units as they are, %d coded, %d with the drive", name_.c_str(), t * 1e3, was * 1e3, before_.plain, before_.coded, before_.away);
      lies(before_, true);
      return;
    }
  }
  if (computes_.empty() && !timed_) {  // (now that the card is warm)
    std::lock_guard<std::recursive_mutex> op(op_);  // (no image goes meanwhile)
    for (int u : order_) {
      const Unit& x = u_[u];
      if (!x.host || x.code->plain()) continue;
      CodedLink::get().time_again(*x.code, x.host);
      timed_ = true;
      break;
    }
  }
  // Only Work uses an average. Add the individual launches in this pass first, with the latest observations.
  double decoding = 0;
  for (const auto& image : images) decoding += CodedLink::get().kernel().seconds(*image);
  const double cost = coded > 0 ? decoding / coded : decode_cost(sizes, all);
  const double ran = std::max(0.0, T - W);
  computes_.push_back(std::max(0.0, ran - decoding * ran / T));
  if (computes_.size() > 9) computes_.erase(computes_.begin());
  const int n = (int)order_.size();
  Machine m = machine(stored_ < 1);
  const double C = usual(computes_), unit = all / n;
  const Work w{C, cost};
  if (now.away && !now.turning && computes_.size() >= 2) {  // (the first pass fetched them all)
    // (what it should wait in all: where the drive or the link is what the whole pass waits for, that is no fault of the units')
    const double gpu = C + (now.coded + (stored_ < 1 ? now.away : 0)) * unit * cost;
    slips_.push_back(std::max(0.0, held - std::max(0.0, pass_time(now, unit, ratio_, stored_, w, m) - gpu)) / now.away);
    if (slips_.size() > 9) slips_.erase(slips_.begin());
    if (slips_.size() >= 3) slip_ = usual(slips_);  // (until then what the last plan showed)
  }
  m.slip = slip_;
  InRam to = place_in_ram(n, unit, ratio_, stored_, w, plan_room(room(have)), m, spare);
  // What lies in RAM as it is and would better be coded has to be read once more: only for a gain that has paid for that after 32 passes, and once the computing is known. Else the best with these where they are
  const int kept = now.plain - now.turning;
  bool again = false;
  if (kept > to.plain && !to.turning) {
    const InRam stay = place_in_ram(n, unit, ratio_, stored_, w, plan_room(room(have)), m, -1, kept);
    again = std::isinf(stay.pass) || (computes_.size() >= 5 && (stay.pass - to.pass) * 32 > (kept - to.plain) * unit * stored_ / m.drive);
    if (!again) to = stay;
  }
  const double as_now = pass_time(now, unit, ratio_, stored_, w, m);
  // (what moves moves once, in the background, and is gained in every pass: from 1 % on. Units begin to turn, or end it, for 3 %, and only once some passes were timed: that takes a few to settle)
  if (!turn_.on && to.turning) {
    const InRam stay = place_in_ram(n, unit, ratio_, stored_, w, plan_room(room(have)), m);
    if (computes_.size() < 5 || std::min(as_now, stay.pass) < 1.03 * to.pass) to = stay;
  }
  if (g_ws_stats)
    LOGI("%s weighed: %d as they are, %d coded, %d with the drive, %d turning, a ring of %d: %.1f ms; best %d, %d, %d, %d, %d: %.1f ms (computing %.1f, coded all %.1f longer, waited %.1f of %.1f, holds %.3f, room %.2f of %.2f GB; link %.1f, RAM %.1f / %.1f, drive %.1f GB/s, a unit of its %.1f ms later than that)", name_.c_str(), now.plain, now.coded, now.away, now.turning, now.ring, as_now * 1e3,
         to.plain, to.coded, to.away, to.turning, to.ring, to.pass * 1e3, C * 1e3, all * cost * 1e3, W * 1e3, T * 1e3, (double)have / 1e9, (double)room(have) / 1e9, all / 1e9, m.link / 1e9, m.ram / 1e9, m.crossings, m.drive / 1e9, m.slip * 1e3);
  double f = to.away < n ? (double)to.coded / (n - to.away) : 1;
  const bool turn = forced_turn() ? spare >= 0 : to.turning > 0;
  if (forced_share() >= 0) f = forced_share();
  else if (!forced_turn() && as_now < (turn == turn_.on ? 1.01 : 1.03) * to.pass) {
    // (more of them with the drive than was planned, and no room for another: as many, but evenly among the others)
    if (now.away > away_ && (double)room(have) - (double)have < ratio_ * unit) away_ = now.away, plain_most_ = now.plain, coded_most_ = now.coded;
    if (!now.away && !to.away && ring_) ask_ring(0);  // (what the first pass was read through)
    return settle(false);
  }
  if (turn != turn_.on) {
    turn_to_ = turn;
  } else if (!turn && forced_share() < 0) {
    if (before_s_ > 0 || times_.size() < 5 || (settled_ >= 0 && std::abs((double)room(have) - settled_) < ratio_ * unit)) return settle(false);
    before_ = {now.plain, now.coded, now.away, ring_, share_}, before_s_ = usual(times_);
    times_.clear(), slips_.clear();
    looks_ = 0;  // (the next nine passes are timed)
  } else if (std::abs(f - share_) * n < 0.5 && now.coded <= to.coded) {
    return settle(false);
  }
  LOGI("%s: of %d streamed units %d are to lie in RAM as they are%s, %d coded, %d with the drive (now %d, %d, %d): a pass computes %.0f ms, its copies take %.0f as they are, coded it computes %.0f longer", name_.c_str(), n,
       to.plain, turn ? " (every other one goes down again after its use, RAM is short)" : "", to.coded, to.away, now.plain, now.coded, now.away, C * 1e3, all / m.link * 1e3, all * cost * 1e3);
  lies({to.plain, to.coded, to.away, to.ring, f}, again);
}

void WeightStream::lies(const Lies& to, bool again) {
  ask_ring(to.ring);
  away_ = to.away, plain_most_ = to.plain, coded_most_ = to.coded, share_ = to.share;
  settle(again);
}

// Units that are to lie in RAM and do not: the passes bring them (maybe_take), as far as there is room. It is made here: first those give theirs up that are to be read in every pass, then, if that is not enough, those
// that lie there as they are and are to be coded: they are read once more (what lies in RAM is not coded again)
void WeightStream::settle(bool again) {
  if (!keep_ram_ || turn_.on || turn_to_ == 1) return;
  std::unique_lock<std::recursive_mutex> op(op_, std::try_to_lock);
  if (!op) return;  // (the governor is at it: another time)
  const size_t have = host_bytes(), all = room(have);
  std::vector<uint8_t*> gone;
  {
    std::lock_guard<std::mutex> g(mu_);
    double need = 0, left = (double)all - (double)have;
    int plain = 0;
    for (int u : order_) plain += u_[u].host && u_[u].code->plain();
    auto bytes = [&](int u) {  // (as many as they are as there are to be, the others coded)
      const bool as_is = plain < plain_most_;
      plain += as_is;
      return (as_is ? 1 : (double)ratio_) * (double)u_[u].bytes;
    };
    for (size_t j = 0; j < order_.size(); j++) {
      const Unit& x = u_[order_[j]];
      if (!stays_away((int)j) && !x.host && !x.taking && direct_file(x)) need += bytes(order_[j]);
    }
    for (int round = 0; round < (again ? 2 : 1); round++)
      for (size_t j = 0; j < order_.size() && need > left; j++) {
        const int u = order_[j];
        Unit& x = u_[u];
        if (!x.host || !direct_file(x) || x.taking || u == edit_u_ || in_flight(u)) continue;
        if (round ? stays_away((int)j) || !x.code->plain() || plain <= plain_most_ : !stays_away((int)j)) continue;
        plain -= x.code->plain();
        if (round) need += bytes(u);
        left += (double)x.held();
        gone.push_back(x.host);
        x.host = nullptr;
        x.spill_ok = false;
      }
  }
  for (uint8_t* h : gone) pinned_free(h);
  if (g_ws_stats && !gone.empty()) LOGI("%s: %zu units give their RAM to others", name_.c_str(), gone.size());
}

void WeightStream::ask_ring(int buffers) {
  const bool packed = stored_ < 1;
  if (!buffers == !ring_ && std::abs(buffers - ring_) < 4 && ring_held()) return;  // (not for a few)
  ring_ = buffers;
  Uploader::get().ahead(this, packed, (size_t)buffers * Uploader::ahead_buffer(packed));
}
size_t WeightStream::ring_held() const { return Uploader::get().ahead_held(this, stored_ < 1); }

std::unique_ptr<UploadBatch> WeightStream::read_unit(int u, int64_t at) {
  Unit& x = u_[u];
  if (!ring_ || !ring_held()) ask_ring(std::max(ring_, Uploader::kAheadLeast));
  auto b = std::make_unique<UploadBatch>();
  b->gated = true;
  b->populate = x.pc && x.reads >= 1;
  b->rank = at / (int64_t)order_.size() * units() + u;  // (between the resident units that are still being read)
  {
    UploadBatch::Use use(*b);
    read_rows_(u, slot_[at & 1].as<uint8_t>(), offs(u));
  }
  x.reads++;
  return b;
}

// Behind the units in the slots: the next ones that only the drive has, as many as the ring has room for and one more begun
void WeightStream::read_ahead() {
  const int n = (int)order_.size();
  if (n < 3 || coming_n_ || !read_rows_ || edit_u_ >= 0 || dirty_) return;
  static const bool off = [] { const char* e = getenv("KORAT_READ_AHEAD"); return e && !strcmp(e, "0"); }();  // tests
  if (off) return;
  size_t under_way = 0;
  for (const Ahead& a : ahead_) under_way += u_[a.unit].bytes;
  const size_t most = (size_t)std::max(ring_, Uploader::kAheadLeast) * Uploader::kAheadWeights;
  for (int64_t at = ahead_.empty() ? next_ : std::max(next_, ahead_.back().at + 1); at < next_ + n - 2 && under_way < most; at++) {
    const int u = order_[(size_t)(at % n)];
    {
      std::lock_guard<std::mutex> g(mu_);
      const Unit& x = u_[u];
      if (x.host || !x.bits.empty() || x.spill_ok || x.taking || !direct_file(x) || x.bytes > slot_size_ || turn_.only[0] == u || turn_.only[1] == u) continue;
    }
    ahead_.push_back({at, u, read_unit(u, at)});
    under_way += u_[u].bytes;
  }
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
    started_ = true;
    if (!order_.empty()) {
      issue();
      issue();
      dirty_ = false;
    }
  }
  if (!registered_) {
    HostMem::get().add(this);
    registered_ = true;
  }
}

void WeightStream::quiesce() {
  ahead_.clear();  // (what was read of them is read again: another slot may be theirs then)
  for (int k = 0; k < 2; k++) {
    std::unique_lock<std::mutex> lk(mu_);
    cv_.wait(lk, [&] { return pending_[k].load() == 0; });
  }
  {
    std::unique_lock<std::mutex> lk(mu_);
    cv_.wait(lk, [&] { return takes_ == 0; });
  }
  for (const CodedMark& m : ready_) m.sync();
  for (const CodedMark& m : turn_.gone) m.sync();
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

bool WeightStream::no_io_jobs() {
  std::lock_guard<std::mutex> lk(mu_);
  return !pending_[0].load() && !pending_[1].load() && !takes_;
}

void WeightStream::clear() {
  if (registered_) {  // waits for a shrink / grow of the governor in this stream
    HostMem::get().remove(this);
    registered_ = false;
  }
  std::lock_guard<std::recursive_mutex> op(op_);
  if (edit_u_ >= 0) edit_end();
  for (auto& b : coming_)
    if (b) b->drop();
  coming_.clear();  // (waits for the reads under way)
  coming_n_ = 0;
  quiesce();
  turn_end(true);
  for (hipEvent_t e : look_) HIP_CHECK(hipEventDestroy(e));
  look_.clear();
  computes_.clear();
  slips_.clear();
  slip_ = before_s_ = 0, settled_ = -1;
  look_state_ = 0;
  looks_ = 0;
  timed_ = false;
  share_ = 1;
  if (ring_) ask_ring(0);
  away_ = 0;
  plain_most_ = coded_most_ = -1;
  expect_n_ = came_ = 0;
  for (int k = 0; k < 2; k++) {
    for (hipEvent_t* e : {&freed_[k], &src_ev_[k]}) {
      if (*e) HIP_CHECK(hipEventDestroy(*e));
      *e = nullptr;
    }
    slot_[k].reset();
    slot_unit_[k] = -1;
    if (bounce_[k]) pinned_free(bounce_[k]);
    bounce_[k] = nullptr;
  }
  take_buf_ = PinnedBuf();
  grow_ = false;
  take_said_ = false;
  grant_ = 0;
  ratio_ = 1;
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
    ways_.clear();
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
    reads_.reset();
  }
}

// streamed units in execution order; the two slots exist while any unit is streamed (op_ held)
void WeightStream::rebuild() {
  quiesce();
  turn_end(true);  // (another order: others would turn)
  look_state_ = 0;
  looks_ = 0;  // (another placement: other passes)
  computes_.clear();
  times_.clear();
  turn_no_ = false;
  slips_.clear();
  slip_ = before_s_ = 0, settled_ = -1;
  plain_most_ = coded_most_ = -1;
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
  if (!order_.empty() && !freed_[0])
    for (int k = 0; k < 2; k++) {
      HIP_CHECK(hipEventCreateWithFlags(&freed_[k], hipEventDisableTiming));
      HIP_CHECK(hipEventRecord(freed_[k], st_main()));
    }
  if (!order_.empty() && need > slot_size_) ensure_slots(need);
  if (order_.empty() && freed_[0]) {
    sync();
    for (int k = 0; k < 2; k++) {
      HIP_CHECK(hipEventDestroy(freed_[k]));
      freed_[k] = nullptr;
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

// the next streamed unit (execution order, wrapping into the next pass) into its slot
void WeightStream::issue() {
  const int n = (int)order_.size();
  const int u = order_[next_ % n], k = (int)(next_ & 1);
  next_++;
  bool more = false;  // RAM for one more unit that turns
  if (turn_.on) {
    const size_t b = align_up(u_[order_[0]].bytes, 4096);
    more = turn_.have < turn_.most && (grant_.load() >= b || HostMem::get().room(b) >= b) && host_bytes() + b <= ram_cap();
  }
  std::unique_lock<std::mutex> lk(mu_);
  cv_.wait(lk, [&] { return !src_busy_[k]; });  // (the unit in it is still being coded)
  slot_unit_[k] = u;
  Unit& x = u_[u];
  if (rdirect_[k]) {  // waited for by its acquire (or quiesce)
    rb_[k]->wait();
    rb_[k].reset();
    rdirect_[k] = false;
  }
  if (rload_[k]) {  // the slot's previous file read: its buffers go (stream-ordered: its compute is queued)
    lk.unlock();
    rb_[k]->wait();
    rtmp_[k].clear();
    rload_[k] = false;
    lk.lock();
  }
  std::unique_ptr<UploadBatch> early;  // read, or on its way, before there was a slot
  while (!ahead_.empty() && ahead_.front().at < next_) {
    if (ahead_.front().at == next_ - 1 && ahead_.front().unit == u) early = std::move(ahead_.front().b);
    ahead_.pop_front();
  }
  bool went = false;
  if (turn_.on && turn_slot(u, k, more, went)) return;
  // the slot is free once the unit that held it is computed, and down if it turns
  const hipEvent_t after = went ? turn_.gone[k].event(true) : freed_[k];
  if (x.host && x.bytes > slot_size_ && !reload_) FAIL("%s: unit %d larger than its slot", name_.c_str(), u);
  if (x.host && x.bytes <= slot_size_ && !early) {  // queued and marked under the lock: in_flight() sees it
    CodedLink::get().fetch(x.code, x.host, slot_[k].as<uint8_t>(), after, ready_[k]);
    return;
  }
  if (early || (!x.spill_ok && direct_file(x) && x.bytes <= slot_size_)) {  // straight from the model file into the slot
    if (turns(u)) turn_.only[k] = u;
    lk.unlock();
    if (went) (void)turn_.gone[k].event();
    rb_[k] = early ? std::move(early) : read_unit(u, next_ - 1);
    rb_[k]->open(after);  // (the compute of the unit that held it)
    rdirect_[k] = true;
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
    if (!x.laid) lay(u, rtmp_[k]);
    return;
  }
  // spilled: read into the slot's bounce buffer on an IO thread, which then queues the rest (acquire waits for it)
  if (!bounce_[k] && !(bounce_[k] = (uint8_t*)pinned_huge_alloc(spill_stride_))) bounce_[k] = (uint8_t*)pinned_alloc(spill_stride_);
  pending_[k] = 1;
  lk.unlock();
  unit_pool().submit([this, k, u, after] {
    try {
      ready_[k].sync();  // the bounce buffer's previous copies ran
      const int64_t r0 = now_ns();
      spill_read(u, bounce_[k]);
      ps_read_ns_ += now_ns() - r0;
      CodedLink::get().fetch(u_[u].code, bounce_[k], slot_[k].as<uint8_t>(), after, ready_[k]);
    } catch (...) {
      std::lock_guard<std::mutex> g(mu_);
      io_err_ = std::current_exception();
    }
    std::lock_guard<std::mutex> g(mu_);
    pending_[k] = 0;
    cv_.notify_all();
  });
}

// ---------------------------------------------------------------------------------------------- units that turn
bool WeightStream::can_turn() const {
  if (!keep_ram_ || order_.size() < 3 || edit_u_ >= 0 || !turn_switch() || turn_no_) return false;
  const size_t b = u_[order_[0]].bytes;
  for (size_t j = 0; j < order_.size(); j += 2) {
    const Unit& x = u_[order_[j]];
    if (!direct_file(x) || x.bytes != b || b > slot_size_ || b < ((size_t)1 << 20) || (x.spill_ok && !x.host)) return false;
  }
  return true;
}

// A pass starts, its first unit is in its slot, or on its way there
void WeightStream::turn_begin() {
  std::unique_lock<std::recursive_mutex> op(op_, std::try_to_lock);
  if (!op) return;  // (the governor is at it: the next pass)
  for (int k = 0; k < 2; k++) {  // nothing reads an image in RAM, nothing is being taken
    {
      std::unique_lock<std::mutex> lk(mu_);
      cv_.wait(lk, [&] { return !pending_[k].load() && !takes_; });
    }
    ready_[k].sync();
  }
  turn_to_ = -1;
  std::lock_guard<std::mutex> g(mu_);
  if (turn_.on || !can_turn()) return;
  const int first = order_[0], half = ((int)order_.size() + 1) / 2;
  const size_t b = u_[first].bytes;
  turn_.per = (int)((b + kTurnPiece - 1) / kTurnPiece);
  turn_.piece = b / (size_t)turn_.per / 4096 * 4096;
  turn_.tail = b - turn_.piece * (size_t)turn_.per;
  const size_t tails = align_up((size_t)half * align_up(turn_.tail, 64) + 64, 4096);
  uint8_t *t = (uint8_t*)pinned_try_alloc(tails), *s = t ? (uint8_t*)pinned_try_alloc(turn_.piece) : nullptr;
  if (!s) {
    if (t) pinned_free(t);
    return;
  }
  turn_.tails = t;
  turn_.blocks = {t, s};
  turn_.loose = {s};
  turn_.held = tails + turn_.piece;
  turn_.most = half - 1;
  turn_.have = 0;
  turn_.only[0] = turn_.only[1] = -1;
  turn_.only[cons_ & 1] = first;
  for (int j = 0; j < half; j++) {
    Unit& x = u_[order_[2 * j]];
    x.spill_ok = false;
    x.bits.clear();
    if (!x.host) continue;
    if (j && x.code->plain()) {  // its image is the pieces
      for (int i = 0; i < turn_.per; i++) x.bits.push_back(x.host + (size_t)i * turn_.piece);
      memcpy(t + (size_t)j * align_up(turn_.tail, 64), x.host + turn_.piece * (size_t)turn_.per, turn_.tail);
      turn_.blocks.push_back(x.host);
      turn_.held += x.held();
      turn_.have++;
    } else {  // the first is in its slot; what is coded comes from the drive once
      pinned_free(x.host);
    }
    x.host = nullptr;
    x.code = nullptr;
  }
  turn_.on = true;
  if (!times_.empty()) {
    std::vector<double> c = times_;
    std::sort(c.begin(), c.end());
    turn_was_ = c[(c.size() - 1) / 4];
  }
  times_.clear();
  looks_ = 0;
  LOGI("%s: %d of %d streamed units turn: in RAM or in VRAM, not in both", name_.c_str(), half, (int)order_.size());
}

size_t WeightStream::turn_end(bool wait) {
  if (wait) {
    turn_to_ = -1;
    if (!turn_.on) return 0;
    for (const CodedMark& m : ready_) m.sync();
    for (const CodedMark& m : turn_.gone) m.sync();
  }
  std::lock_guard<std::mutex> g(mu_);
  if (!turn_.on) return 0;
  if (!wait)
    for (int k = 0; k < 2; k++)
      if (!ready_[k].done() || !turn_.gone[k].done()) return 0;
  turn_.on = false;
  for (Unit& x : u_) x.bits.clear();
  for (uint8_t* p : turn_.blocks) pinned_free(p);
  turn_.blocks.clear();
  turn_.loose.clear();
  turn_.tails = nullptr;
  turn_.only[0] = turn_.only[1] = -1;
  turn_.have = turn_.most = 0;
  const size_t n = turn_.held;
  turn_.held = 0;
  return n;
}

bool WeightStream::turn_slot(int u, int k, bool more, bool& went) {
  const int v = turn_.only[k];
  Unit& x = u_[u];
  const bool up = !x.bits.empty();
  const size_t per = (size_t)turn_.per, b = turn_.piece, tail = turn_.tail;
  bool down = v >= 0;
  if (down && !up && turn_.loose.size() < per && more && may_pin(b * per))
    if (uint8_t* h = (uint8_t*)pinned_try_alloc(b * per)) {
      turn_.blocks.push_back(h);
      turn_.held += b * per;
      turn_.have++;
      grant_ = grant_.load() - std::min(grant_.load(), b * per);
      for (size_t i = 0; i < per; i++) turn_.loose.push_back(h + i * b);
    }
  if (turn_.loose.size() < (up ? 1 : per)) down = false;  // (no room: it is read again)
  turn_.only[k] = -1;
  if (!down && !up) return false;
  uint8_t* const s = slot_[k].as<uint8_t>();
  auto end = [&](int w) { return turn_.tails + (size_t)(pos_[w] / 2) * align_up(tail, 64); };
  std::vector<CodedLink::Move> m;
  std::vector<uint8_t*> to;
  if (down && tail) m.push_back({end(v), s + per * b, tail, false});
  for (size_t i = 0; i < per; i++) {
    if (down) {
      to.push_back(turn_.loose.back());
      turn_.loose.pop_back();
      m.push_back({to.back(), s + i * b, b, false});
    }
    if (up) {
      m.push_back({x.bits[i], s + i * b, b, true});
      turn_.loose.push_back(x.bits[i]);
    }
  }
  if (up && tail) m.push_back({end(u), s + per * b, tail, true});
  if (down) u_[v].bits = std::move(to);
  if (up) x.bits.clear(), turn_.only[k] = u;
  went = down && !up;
  CodedLink::get().move(std::move(m), freed_[k], up ? ready_[k] : turn_.gone[k]);
  return up;
}

// a unit's image layout, known once its first read made its buffers: one after another, 256-byte aligned
void WeightStream::lay(int u, const std::vector<DBuf>& out) {
  Unit& x = u_[u];
  size_t o = 0;
  for (size_t j = 0; j < x.parts.size(); j++) {
    x.parts[j].off = o;
    x.parts[j].bytes = out[j].size();
    o = align_up(o + x.parts[j].bytes, 256);
  }
  std::lock_guard<std::mutex> g(mu_);
  x.bytes = o;
  x.laid = true;
  max_bytes_ = std::max(max_bytes_, o);
  if (!spill_.is_open()) spill_stride_ = std::max(spill_stride_, stride_of(o));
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
  {
    std::lock_guard<std::mutex> g(mu_);
    turn_.only[0] = turn_.only[1] = -1;  // (what only the slots had is read again)
  }
  CodedLink::get().look();
  issue();
  issue();
  dirty_ = false;
}

const uint8_t* WeightStream::acquire(int u) {
  if (u == 0) {
    std::lock_guard<std::mutex> g(rate_mu_);
    reads_.add(1, now_ns());
  }
  if (!streamed(u)) {
    here(u);
    return nullptr;
  }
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
  else if (pos_[u] == 0 && watch_.held_up() && --watch_rest_ < 0 && no_io_jobs()) {
    watch_gap_ = CodedLink::get().look() ? 1 : std::min(2 * watch_gap_, 1 << 16);
    watch_rest_ = watch_gap_;
  }
  if (pos_[u] == 0) {
    CodedLink::get().check();
    look_pass();
    if (turn_to_ == 1) turn_begin();
    else if (turn_to_ == 0) turn_end(true);
  }
  look_wait(u, false);
  const int k = (int)(cons_ & 1);
  if (rdirect_[k]) {
    const int64_t w0 = now_ns();
    rb_[k]->wait();  // the main stream after its copies into the slot
    if (g_ws_stats) {
      ps_.file++;
      ps_.file_wait_s += (now_ns() - w0) / 1e9;
      ps_.early += rb_[k]->there();
    }
    look_wait(u, true);
    maybe_take(u, k);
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
    look_wait(u, true);
    maybe_take(u, k);
    for (size_t j = 0; j < u_[u].parts.size(); j++)
      if (u_[u].parts[j].ext) *u_[u].parts[j].ext = rtmp_[k][j].get();
    return rtmp_[k].empty() ? nullptr : rtmp_[k][0].as<uint8_t>();
  }
  {
    const int64_t w0 = g_ws_stats ? now_ns() : 0;
    std::unique_lock<std::mutex> lk(mu_);
    cv_.wait(lk, [&] { return pending_[k].load() == 0; });
    if (io_err_) std::rethrow_exception(io_err_);
    if (g_ws_stats) {
      const bool ram = u_[u].host || turns(u);
      (ram ? ps_.host : ps_.spill)++;
      if (!ram) ps_.spill_wait_s += (now_ns() - w0) / 1e9;
    }
  }
  ready_[k].before(st_main());
  look_wait(u, true);
  maybe_take(u, k);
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
  issue();
  read_ahead();
  if (pos_[u] == (int)order_.size() / 2) watch_.mark();  // (this unit's slot is being filled again)
  if (g_ws_stats) ps_.t1 = now_ns();
}

void WeightStream::pass_stats() {
  PassStats& s = ps_;
  if (!s.t0 || !s.t1) return;
  LOGI("%s pass: %.0f ms; file %d (%.0f %% read ahead, loader %.0f ms, waits %.0f ms), spill %d (waits %.0f ms, IO %.0f ms), RAM %d; "
       "coded %d, written %d; NVMe %.1f GB/s",
       name_.c_str(), (s.t1 - s.t0) / 1e6, s.file, s.file ? 100 * s.early / s.file : 0., s.file_host_s * 1e3, s.file_wait_s * 1e3, s.spill,
       s.spill_wait_s * 1e3, ps_read_ns_.exchange(0) / 1e6, s.host, s.takes, ps_writes_.exchange(0), rate::nvme() / 1e9);
  s.t0 = s.t1 = 0;
}

// Unit u is in slot k's place. Just read from the model file: its image for RAM where the stream keeps it there and the host has room, else,
// coded, for the spill file where reading it back costs clearly less than the loader's work. Coded in RAM, and to lie there as it is from now on: brought down.
// Never the other way: what has been decoded into RAM is not coded again
void WeightStream::maybe_take(int u, int k) {
  Unit& x = u_[u];
  if (turns(u)) return;  // (the slot's next unit sends it down)
  const bool read = rdirect_[k] || rload_[k];
  bool coded;
  {
    std::lock_guard<std::mutex> g(mu_);
    coded = takes_coded(u, read);
  }
  if (!x.laid || (read && x.ver != 0)) return;
  if (!read) {
    std::lock_guard<std::mutex> g(mu_);
    if (!keep_ram_ || coded || order_.size() < 3 || takes_ || !x.host || x.code->plain()) return;
  }
  const size_t b = align_up(coded ? (size_t)(ratio_ * x.bytes) : x.bytes, 4096);
  bool ram = false;
  if (!read) {
    ram = true;
    if (HostMem::get().room(b) < b || !pinned_unmoved(b)) return;
  } else if (keep_ram_) {
    const size_t given = grant_.load();
    ram = given >= b || HostMem::get().room(b) >= b;
    ram = ram && host_bytes() + b <= ram_cap() && !stays_away(pos_[u]);
    if (ram && given) grant_ = given - std::min(given, b);
  }
  const double nvme_s = (double)x.bytes / rate::nvme();
  const bool disk = !ram && rload_[k] && x.reads >= 2 && x.rload_s >= 1.25 * nvme_s && stride_of(x.bytes) <= spill_stride_ && spill_open();
  {
    std::lock_guard<std::mutex> g(mu_);
    // (for the drive only while nothing else is being taken: the pass does not wait for it, the unit's turn comes in a later one)
    if ((read && (x.host || x.spill_ok)) || x.taking || !(ram ? may_pin(b) : disk && !takes_)) return;
    x.taking = true;
    src_busy_[k] = true;
    takes_++;
  }
  if (!ram && !take_said_) {
    take_said_ = true;
    LOGI("%s: units cached in the spill file as they are used (loader %.0f ms per unit, %.0f ms from NVMe)", name_.c_str(), x.rload_s * 1e3, nvme_s * 1e3);
  }
  std::vector<Span> src;
  for (size_t j = 0; j < x.parts.size(); j++)
    src.push_back({!rload_[k] ? slot_[k].as<uint8_t>() + x.parts[j].off : rtmp_[k][j].as<uint8_t>(), x.parts[j].off, x.parts[j].bytes});
  if (!src_ev_[k]) HIP_CHECK(hipEventCreateWithFlags(&src_ev_[k], hipEventDisableTiming));
  HIP_CHECK(hipEventRecord(src_ev_[k], st_main()));  // (the main stream waits for the reads: rb_[k]->wait())
  ps_.takes++;
  const int ver = x.ver;
  take_pool().submit([this, u, k, ver, ram, read, plain = ram && !coded, bytes = x.bytes, src = std::move(src), w = &ways(x.parts.size())] {
    std::shared_ptr<const Coded> c;
    uint8_t* h = nullptr;
    bool ok = false;
    try {
      CodedMark m;
      auto room = [&](size_t n) -> uint8_t* {
        n = align_up(n, 4096);
        if (ram) return (uint8_t*)pinned_try_alloc(n);
        if (take_buf_.size() < n) take_buf_ = PinnedBuf(std::max(n, spill_stride_));
        return (uint8_t*)take_buf_.get();
      };
      c = plain ? CodedLink::get().keep(src, bytes, src_ev_[k], room, &h, m) : CodedLink::get().code(src, *w, src_ev_[k], room, &h, m);
      m.sync();
      ok = c != nullptr;
      if (ok && !plain) ratio_ = (double)c->bytes() / std::max<size_t>(c->raw(), 1);
    } catch (const std::exception& e) {
      LOGW("%s: coding unit %d failed: %s", name_.c_str(), u, e.what());
    }
    {
      std::lock_guard<std::mutex> g(mu_);
      src_busy_[k] = false;
      cv_.notify_all();
    }
    if (ok && !ram) try {
        spill_write(u, h, c->bytes());
      } catch (const std::exception& e) {
        LOGW("%s: spill write of unit %d failed: %s", name_.c_str(), u, e.what());
        ok = false;
      }
    std::unique_lock<std::mutex> g(mu_);
    Unit& y = u_[u];
    y.taking = false;
    // (one that was in RAM: unless it is not there any more, or on its way to the card once more)
    if (ok && y.ver == ver && !y.resident && (read || (y.host && !in_flight(u)))) {
      y.code = c;
      if (ram) {
        std::swap(y.host, h);
        if (!read) y.spill_ok = false;  // (what the spill file holds is of the other form)
      } else {
        y.spill_ok = true;
      }
      grow_ = true;
    }
    ps_writes_++;
    g.unlock();
    if (h && ram) pinned_free(h);
    g.lock();
    takes_--;
    cv_.notify_all();
  });
}

uint8_t* WeightStream::edit(int u) {
  std::lock_guard<std::recursive_mutex> op(op_);
  if (edit_u_ == u) return slot_[0].as<uint8_t>();
  edit_end();
  if (!streamed(u)) FAIL("%s: unit %d is resident, nothing to edit in a copy", name_.c_str(), u);
  quiesce();
  turn_end(true);
  sync();  // the main stream's last reads of the slot
  Unit& x = u_[u];
  if (x.host || x.spill_ok) {
    ensure_slots(x.bytes);
    uint8_t* h = x.host;
    if (!h) spill_read(u, h = (uint8_t*)pinned_alloc(spill_stride_));
    CodedMark m;
    CodedLink::get().fetch(x.code, h, slot_[0].as<uint8_t>(), nullptr, m);
    m.sync();
    if (!x.host) pinned_free(h);
  } else if (direct_file(x)) {  // the model file as stored
    ensure_slots(x.bytes);
    UploadBatch b;
    {
      UploadBatch::Use use(b);
      read_rows_(u, slot_[0].as<uint8_t>(), offs(u));
    }
    b.wait();
  } else {  // converted at load: through the model's loader
    if (!reload_) FAIL("%s: unit %d has no image", name_.c_str(), u);
    std::vector<DBuf> out;
    UploadBatch b;
    {
      UploadBatch::Use use(b);
      reload_(u, out);
    }
    b.wait();
    if (out.size() != x.parts.size()) FAIL("%s: reload of unit %d gave %zu parts", name_.c_str(), u, out.size());
    if (!x.laid) lay(u, out);
    ensure_slots(x.bytes);
    for (size_t j = 0; j < x.parts.size(); j++)
      if (x.parts[j].bytes) HIP_CHECK(hipMemcpyAsync(slot_[0].as<uint8_t>() + x.parts[j].off, out[j].get(), x.parts[j].bytes, hipMemcpyDeviceToDevice, st_main()));
    sync();
  }
  std::lock_guard<std::mutex> g(mu_);
  edit_u_ = u;  // not spilled while edited
  dirty_ = true;  // slot 0 holds this unit
  return slot_[0].as<uint8_t>();
}

void WeightStream::edit_end() {
  std::lock_guard<std::recursive_mutex> op(op_);
  if (edit_u_ < 0) return;
  const int u = edit_u_;
  Unit& x = u_[u];
  sync();  // the changes are in the slot
  std::vector<Span> src;
  for (const Part& p : x.parts) src.push_back({slot_[0].as<uint8_t>() + p.off, p.off, p.bytes});
  const Image im = image(u, src);
  if (!im.code) FAIL("%s: no room for the changed unit %d, neither in RAM nor in %s", name_.c_str(), u, spill_dir().c_str());
  uint8_t* old;
  {
    std::lock_guard<std::mutex> g(mu_);
    old = x.host;
    x.code = im.code;
    x.host = im.host;
    x.spill_ok = !im.host;
    x.ver++;
    edit_u_ = -1;
    dirty_ = true;  // the slots may hold the old bytes: the next acquire fetches again
  }
  if (old) pinned_free(old);
}

// Unit u's image from `src`, coded: in RAM while that stays above the high watermark (or there is no spill file and it stays above the low one), else in
// the spill file (host null). Nothing: neither has room. (op_ held)
WeightStream::Image WeightStream::image(int u, const std::vector<Span>& src) {
  HostMem& hm = HostMem::get();
  const size_t avail = hm.mem_available(), b = align_up((size_t)(ratio_ * u_[u].bytes), 4096), whole = align_up(u_[u].bytes, 4096);
  const bool plain = !coded_turn(u) && avail >= hm.high() + whole && pinned_unmoved(whole);
  came_++;
  const bool to_disk = avail < hm.high() + b && spill_open();
  if (!to_disk && avail < hm.low() + b) return {};
  Image im;
  CodedMark m;
  auto room = [](size_t n) { return (uint8_t*)pinned_alloc(align_up(n, 4096)); };
  im.code = plain ? CodedLink::get().keep(src, u_[u].bytes, nullptr, room, &im.host, m) : CodedLink::get().code(src, ways(src.size()), nullptr, room, &im.host, m);
  m.sync();
  if (!plain) ratio_ = (double)im.code->bytes() / std::max<size_t>(im.code->raw(), 1);
  if (to_disk) {
    spill_write(u, im.host, im.code->bytes());
    pinned_free(im.host);
    im.host = nullptr;
  }
  return im;
}

// ---------------------------------------------------------------------------------------------- VRAM placement
void WeightStream::release_slots() {
  std::lock_guard<std::recursive_mutex> op(op_);
  if (edit_u_ >= 0) edit_end();
  quiesce();
  turn_end(true);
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

size_t WeightStream::lendable() const {
  std::lock_guard<std::mutex> g(mu_);
  size_t own = 0, mx = 0;
  bool streamed = false;
  for (const Unit& x : u_) {
    if (!x.resident) {
      streamed = true;
      continue;
    }
    size_t b = 0;
    for (const Part& p : x.parts)
      if (p.own) b += p.own->size();
    own += b;
    if (b) mx = std::max(mx, x.bytes);
  }
  const size_t slots = streamed ? 0 : 2 * mx;  // a first streamed unit makes the two slots
  return own > slots ? own - slots : 0;
}

void WeightStream::touch(int u) {
  if (u < 0 || u >= (int)u_.size()) return;
  here(u);
  std::lock_guard<std::recursive_mutex> op(op_);
  if (!u_[u].resident) return;
  std::lock_guard<std::mutex> g(mu_);
  u_[u].spill_ok = false;  // the spill copy, if any, holds the old bytes
  u_[u].ver++;
}

bool WeightStream::demote_unit(int u) {
  std::lock_guard<std::recursive_mutex> op(op_);
  Unit& x = u_[u];
  if (!x.resident) return false;
  here(u);
  bool any = false;
  for (const Part& p : x.parts) any |= p.own && *p.own;
  if (!any) return false;
  const size_t b = align_up(x.bytes, 4096);
  // back to the model file: the encoder's RAM tier is the page cache; units used every pass keep a RAM image while
  // RAM allows, else the model file has them (nothing to write) unless they are converted at load (then the spill
  // file: reading the image back costs less than converting it on every pass)
  HostMem& hm = HostMem::get();
  if (reload_ && x.ver == 0 &&
      (!keep_ram_ || (hm.mem_available() < hm.high() + b && (x.direct || stride_of(x.bytes) > spill_stride_ || !spill_open())))) {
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
  sync();  // (the link reads it behind the main stream's work so far)
  const Image im = image(u, own_spans(x));
  if (!im.code) return false;  // no room in RAM nor on disk: the caller unloads instead
  for (const Part& p : x.parts)
    if (p.own) p.own->reset();
  {
    std::lock_guard<std::mutex> g(mu_);
    x.code = im.code;
    x.host = im.host;
    x.resident = false;
    x.spill_ok = !im.host;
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
  bytes += CodedLink::vram();  // (the first unit that goes takes that)
  const size_t v0 = vram_bytes();
  const int n0 = n_streamed();
  for (;;) {
    const size_t v = vram_bytes();
    if (v0 - std::min(v0, v) >= bytes) break;
    // the resident unit furthest from the streamed ones (ties: the later one)
    int pick = -1, gap = -1;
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
  if (v1 < v0) {
    LOGI("%s: %d units streamed now (+%d), %.2f GB of VRAM freed in %.0f ms", name_.c_str(), n_streamed(),
         n_streamed() - n0, (v0 - v1) / 1e9, t.ms());
  }
  return v0 > v1 ? v0 - v1 : 0;
}

size_t WeightStream::promote(size_t room) {
  std::lock_guard<std::recursive_mutex> op(op_);
  if (order_.empty()) return 0;
  quiesce();
  turn_end(true);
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
    }
    std::vector<Span> to;
    for (const Part& p : x.parts) {
      if (!p.own) continue;
      if (p.bytes) *p.own = DBuf(p.bytes, false), to.push_back({p.own->as<uint8_t>(), p.off, p.bytes});
      if (p.ext) *p.ext = nullptr;
    }
    CodedMark m;
    CodedLink::get().fetch(x.code, h, to, nullptr, m);
    m.sync();
    {
      std::lock_guard<std::mutex> g(mu_);
      x.host = nullptr;  // (one copy: the VRAM's)
      x.resident = true;
      x.spill_ok = false;
    }
    pinned_free(h);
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

void WeightStream::spill_write(int u, const uint8_t* src, size_t bytes) { spill_.write(spill_off(u), src, bytes); }

void WeightStream::spill_read(int u, uint8_t* dst) { spill_.read(spill_off(u), dst, u_[u].code->bytes()); }

// ---------------------------------------------------------------------------------------------- HostClient
bool WeightStream::in_flight(int u) {
  for (int k = 0; k < 2; k++)
    if (slot_unit_[k] == u && (pending_[k] || !ready_[k].done())) return true;
  return false;
}

int WeightStream::next_use_dist(int u) const {
  const int n = (int)order_.size();
  if (!n || pos_[u] < 0) return 0;
  return (int)((pos_[u] - cons_ % n + n) % n);
}

size_t WeightStream::host_bytes() const {
  if (!reload_ && spill_dir().empty()) return 0;  // nowhere to put them: not this governor's to take
  const size_t ring = ring_held();
  std::lock_guard<std::mutex> g(mu_);
  size_t b = turn_.held + ring;
  for (const Unit& x : u_)
    b += x.held();
  return b;
}

// seconds saved per second per byte of RAM: each streamed unit is read once per pass, from NVMe when spilled
double WeightStream::use_rate() const {
  std::lock_guard<std::mutex> g(rate_mu_);
  const double r = reads_.get(now_ns());
  return r > 0 ? r : 1e300;
}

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
  for (size_t i = 0; i < u_.size(); i++) {
    const Unit& x = u_[i];
    if (!x.resident && !x.host && !x.taking && !turns((int)i) && (x.spill_ok || (keep_ram_ && direct_file(x)))) b += align_up(x.spill_ok ? x.code->bytes() : x.bytes, 4096);
  }
  if (turn_.have < turn_.most) b += (size_t)(turn_.most - turn_.have) * turn_.piece * (size_t)turn_.per;
  const size_t given = grant_.load();
  return b > given ? b - given : 0;
}

// spills the images used furthest ahead (the units just computed: the most time to read them back)
size_t WeightStream::host_shrink(size_t bytes) {
  size_t freed = 0;
  std::unique_lock<std::recursive_mutex> op(op_, std::try_to_lock);
  if (!op) return freed;  // a placement change on the main thread: next round
  std::vector<int> cand;  // first those that are to stay with the drive, then each as far from the others the drive brings as can be, and of those the one used last
  {
    std::lock_guard<std::mutex> g(mu_);
    const int n = (int)order_.size();
    std::vector<int> away, in;
    for (int j = 0; j < n; j++) {
      const Unit& x = u_[order_[(size_t)j]];
      if (!x.host) away.push_back(j);
      else if (order_[(size_t)j] == edit_u_) continue;
      else if (stays_away(j)) cand.push_back(order_[(size_t)j]), away.push_back(j);
      else in.push_back(j);
    }
    while (!in.empty()) {
      size_t best = 0;
      std::pair<int, int> most{-1, -1};
      for (size_t i = 0; i < in.size(); i++) {
        int gap = n;
        for (int a : away) gap = std::min({gap, std::abs(a - in[i]), n - std::abs(a - in[i])});
        const std::pair<int, int> v{gap, next_use_dist(order_[(size_t)in[i]])};
        if (v > most) most = v, best = i;
      }
      cand.push_back(order_[(size_t)in[best]]);
      away.push_back(in[best]);
      in.erase(in.begin() + (std::ptrdiff_t)best);
    }
  }
  for (int i : cand) {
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
      if (stride_of(u_[i].bytes) > spill_stride_ || !spill_open()) continue;
      spill_write(i, u_[i].host, u_[i].code->bytes());
    }
    uint8_t* h;
    size_t n;
    {
      std::lock_guard<std::mutex> g(mu_);
      if (in_flight(i) || !u_[i].host || u_[i].ver != ver || i == edit_u_) continue;  // in use, or rewritten
      n = u_[i].held();
      u_[i].spill_ok = ok || !from_file;
      h = u_[i].host;
      u_[i].host = nullptr;
    }
    pinned_free(h);
    freed += n;
  }
  if (freed < bytes && turn_.on) {
    if (const size_t n = turn_end(false)) freed += n;
    else turn_to_ = 0;  // (a copy is under way: the main thread, when the next pass starts)
  }
  if (freed)
    LOGI("%s: %.2f GB of streamed weights out of RAM (to the spill file, or read from the model file again)",
         name_.c_str(), freed / 1e9);
  return freed;
}

// (lock held) Past the driver's pages (pinned.h) only when the units they have no room for are many
bool WeightStream::may_pin(size_t bytes) const {
  if (pinned_unmoved(bytes)) return true;
  size_t past = 0;
  for (const Unit& x : u_)
    if (!x.resident && (!x.host || pinned_direct_io(x.host))) past += x.bytes;
  return past >= kWorthRegistering;
}

size_t WeightStream::host_grow(size_t bytes) {
  std::unique_lock<std::recursive_mutex> op(op_, std::try_to_lock);
  if (!op) return 0;
  std::vector<std::pair<int, int>> cand;  // the next to be used first
  size_t file = 0;  // units of the model file: the passes read them, and keep them as far as this goes (maybe_take)
  {
    std::lock_guard<std::mutex> g(mu_);
    for (int i = 0; i < (int)u_.size(); i++) {
      if (u_[i].resident || u_[i].host || u_[i].taking) continue;
      if (turns(i)) continue;
      if (u_[i].spill_ok) cand.push_back({next_use_dist(i), i});
      else if (keep_ram_ && direct_file(u_[i])) file += align_up(u_[i].bytes, 4096);
    }
  }
  {
    std::lock_guard<std::mutex> g(mu_);
    file += (size_t)std::max(0, turn_.most - turn_.have) * turn_.piece * (size_t)turn_.per;
  }
  std::sort(cand.begin(), cand.end());
  size_t got = 0;
  for (auto& [d, i] : cand) {
    const size_t b = align_up(u_[i].code->bytes(), 4096);
    bool ok = got + b <= bytes;
    if (ok) {
      std::lock_guard<std::mutex> g(mu_);
      ok = may_pin(b);
    }
    if (!ok) return got;
    uint8_t* h = (uint8_t*)pinned_alloc(b);
    spill_read(i, h);
    std::lock_guard<std::mutex> g(mu_);
    if (u_[i].host || u_[i].resident) {
      pinned_free(h);
      continue;
    }
    u_[i].host = h;
    got += b;
  }
  const size_t given = grant_.load(), more = std::min(bytes - got, file > given ? file - given : 0);
  grant_ += more;
  return got + more;
}

}  // namespace korat::datapath
