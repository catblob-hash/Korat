#include "runtime/datapath/codec/coded_kernel.h"
#include <algorithm>
#include "core/common.h"
#include "runtime/datapath/rates.h"
#include "runtime/sched/unpack_ggz.h"

namespace korat::datapath {

void Decoder::start(hipStream_t st) {
  HIP_CHECK(hip_malloc((void**)&err_, 4096));
  HIP_CHECK(hipMemsetAsync(err_, 0, 4, st));
}

double Decoder::seconds(double bytes) const { return rate::decode(bytes); }

double Decoder::seconds(const Coded& c) const {
  double s = 0;
  for (const Coded::Piece& p : c.pieces_)
    for (const Coded::Go& g : p.go)
      if (g.n) s += rate::decode_launch(g.unpack);
  return s;
}

bool Decoder::first() { return !asked_.exchange(true); }

void Decoder::launch(const Coded& c, size_t n, const uint8_t* at, uint8_t* to, hipStream_t st) {
  const Coded::Piece& p = c.pieces_[n];
  const ggz::Base b{(uint64_t)at, (uint64_t)to};
  // One sample every half second. Bracket only the selected decode, even when a piece has two and a plain copy.
  if (pending_.work > 0 && hipEventQuery(to_) == hipSuccess) {
    float ms = 0;
    if (hipEventElapsedTime(&ms, from_, to_) == hipSuccess && ms > 0) rate::decode_saw(pending_, ms * 1e-3);
    pending_ = {};
    sampled_.reset();
  }
  const Coded::Go* sample = nullptr;
  if (pending_.work == 0 && sampled_.ms() > 500 && (p.go[0].n || p.go[1].n)) {
    if (!from_)
      for (hipEvent_t* e : {&from_, &to_}) HIP_CHECK(hipEventCreate(e));
    sample = &p.go[p.go[0].n && p.go[1].n ? turn_++ % 2 : !p.go[0].n];
  }
  for (const Coded::Go& g : p.go) {
    if (!g.n) continue;
    if (&g == sample) HIP_CHECK(hipEventRecord(from_, st));
    HIP_CHECK(ggz::decode((const ggz::GJob*)(at + g.jobs), (int)g.n, (const ggz::GTensor*)(at + p.tensors), g.l, err_, st, b));
    if (&g == sample) {
      HIP_CHECK(hipEventRecord(to_, st));
      pending_ = g.unpack;
    }
  }
  if (p.nputs) HIP_CHECK(ggz::put((const ggz::Put*)(at + p.puts), (int)p.nputs, st, b));
}

std::vector<std::pair<double, double>> Decoder::time(const Coded& c, const uint8_t* from, uint8_t* a, uint8_t* b, hipStream_t st) {
  std::vector<std::pair<double, double>> seen;
  if (c.pieces_.empty()) return seen;
  const Coded::Piece& p = c.pieces_[0];
  const Coded::Go& g = p.go[0].n > p.go[1].n ? p.go[0] : p.go[1];
  const ggz::GJob* const j = (const ggz::GJob*)(from + p.at + g.jobs);
  uint32_t n = 0;
  size_t raw = 0;
  for (; n < g.n; n++) {
    if (j[n].nblk && j[n].dst + Coded::kChunk > j[0].dst + Coded::kPiece) break;
    raw += (size_t)j[n].nblk * kWayUnit;
  }
  n -= n % (uint32_t)std::max(1, g.l.waves);
  if (raw < ((size_t)8 << 20)) return seen;
  HIP_CHECK(hipMemcpyAsync(a, from + p.at, p.bytes, hipMemcpyHostToDevice, st));
  hipEvent_t e[2];
  for (hipEvent_t& x : e) HIP_CHECK(hipEventCreate(&x));
  std::string say;
  for (uint32_t m = n; m; m = m / 2 - m / 2 % (uint32_t)std::max(1, g.l.waves)) {
    size_t bytes = 0;
    for (uint32_t i = 0; i < m; i++) bytes += (size_t)j[i].nblk * kWayUnit;
    double best = 1e30;
    for (Timer t; t.ms() < (m == n ? 12 : 1.5);) {
      HIP_CHECK(hipEventRecord(e[0], st));
      for (int i = 0; i < 4; i++)
        HIP_CHECK(ggz::decode((const ggz::GJob*)(a + g.jobs), (int)m, (const ggz::GTensor*)(a + p.tensors), g.l, err_, st, ggz::Base{(uint64_t)a, (uint64_t)b - j[0].dst}));
      HIP_CHECK(hipEventRecord(e[1], st));
      HIP_CHECK(hipEventSynchronize(e[1]));
      float ms = 0;
      if (hipEventElapsedTime(&ms, e[0], e[1]) != hipSuccess) break;
      best = std::min(best, (double)ms * 1e-3 / 4);
    }
    if (best > 1e20) break;
    rate::decode_saw(sched::unpack_launch(g.l, m), best);
    seen.push_back({(double)bytes, best});
    say += strf("%s%.1f MB %.0f", say.empty() ? "" : ", ", (double)bytes / (1 << 20), best * 1e6);
  }
  for (hipEvent_t x : e) (void)hipEventDestroy(x);
  if (!say.empty()) LOGI("weights are decoded here in us: %s (link %.0f GB/s)", say.c_str(), rate::h2d() / 1e9);
  return seen;
}

}  // namespace korat::datapath
