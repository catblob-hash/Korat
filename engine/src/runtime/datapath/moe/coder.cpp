#include "runtime/datapath/moe/coder.h"
#include <algorithm>
#include <cstdlib>
#include <cstring>
#include "core/common.h"
#include "runtime/datapath/codec/coded.h"

namespace korat::datapath {
namespace {
// Short chunks: a launch lasts as long as a wave takes for one of them, and a step waits for it in every layer. Qwen4-35B-A3B in int8 as shipped, ms a step: 24.3 with chunks of
// 35 KB, 21.9 with 17 KB, 20.6 with 9 KB (as they are 18.6); a RAM slot 92.3, 92.9 and 93.6 % of the expert
constexpr int kL = 4;
constexpr size_t kUnits = (size_t)ggz::kLanes * kL, kChunk = kUnits * kWayUnit;
constexpr double kRoom = 1.012;  // a RAM slot's bytes for one of the longest expert looked at
const bool g_check = [] { const char* e = getenv("KORAT_CODED_CHECK"); return e && atoi(e) != 0; }();

DBuf to_card(const void* p, size_t n) {
  DBuf b(n, false);
  HIP_CHECK(hipMemcpy(b.get(), p, n, hipMemcpyHostToDevice));
  return b;
}
}  // namespace

size_t ExpertCoder::chunk(uint32_t c) const { return std::min(kChunk, slot_ - c * kChunk); }
size_t ExpertCoder::front(const Layer& l) const { return align_up(head(l), 64) + l.plain.size() * align_up(kChunk, 64); }

ExpertCoder::ExpertCoder(size_t slot, int layers) : slot_(slot), nchunks_((slot + kChunk - 1) / kChunk), layers_((size_t)layers) {}

ExpertCoder::~ExpertCoder() {
  for (Ring* r : {&down_, &up_}) {
    for (hipEvent_t e : r->ev)
      if (e) (void)hipEventSynchronize(e), (void)hipEventDestroy(e);
    if (r->h) hip_host_free(r->h);
    if (r->d) (void)hipFree(r->d);
  }
  if (err_ev_) (void)hipEventSynchronize(err_ev_), (void)hipEventDestroy(err_ev_);
  if (err_host_) hip_host_free(err_host_);
}

size_t ExpertCoder::vram() const {
  size_t n = out_.size() + tens_.size() + (down_.each + up_.each) * 4;
  for (const Layer& l : layers_) n += l.enc.size() + l.dec.size();
  return n;
}

void ExpertCoder::learn(int layer, const std::vector<const uint8_t*>& experts, hipStream_t st) {
  Layer& L = layers_[(size_t)layer];
  L.known = true;
  const std::vector<ggz::Spec>& W = coding_ways();
  const size_t units = slot_ / kWayUnit;
  // ---- how they are coded best
  std::vector<ggz::HPos> lists;
  std::vector<size_t> at;
  std::vector<int> npos, tabs;
  for (const ggz::Spec& w : W) {
    int t = 0;
    const std::vector<ggz::HPos> v = ggz::positions(w, &t);
    at.push_back(lists.size());
    npos.push_back((int)v.size());
    tabs.push_back(t);
    lists.insert(lists.end(), v.begin(), v.end());
  }
  const DBuf dl = to_card(lists.data(), lists.size() * sizeof lists[0]);
  std::vector<uint32_t> counts((size_t)way_tables() * 256);
  DBuf dc(counts.size() * 4, false);
  HIP_CHECK(hipMemsetAsync(dc.get(), 0, dc.size(), st));
  size_t o = 0;
  for (size_t w = 0; w < W.size(); w++) {
    for (const uint8_t* e : experts) HIP_CHECK(ggz::gather(e, units, kWayUnit, dl.as<ggz::HPos>() + at[w], npos[w], tabs[w], dc.as<uint32_t>() + o, st));
    o += (size_t)tabs[w] * 256;
  }
  HIP_CHECK(hipMemcpyAsync(counts.data(), dc.get(), dc.size(), hipMemcpyDeviceToHost, st));
  HIP_CHECK(hipStreamSynchronize(st));
  const int way = best_way(counts.data(), units * experts.size());
  auto all_plain = [&] {
    L.coded.clear();
    L.plain.resize(nchunks_);
    for (size_t c = 0; c < nchunks_; c++) L.plain[c] = (uint32_t)c;
    L.most = front(L);
  };
  if (way < 0) return all_plain();
  o = 0;
  for (int w = 0; w < way; w++) o += (size_t)tabs[(size_t)w] * 256;
  for (size_t i = 0; i < (size_t)tabs[(size_t)way] * 256; i++) counts[o + i]++;  // (every value has a code: other experts may have it)
  L.plan = ggz::choose_plan(W[(size_t)way], ggz::stats(W[(size_t)way], counts.data() + o), units * experts.size(), 0, &L.models, 0);
  if (!L.plan.ncoded) return all_plain();
  const std::vector<uint32_t> e = ggz::enc_tables(L.models), d = ggz::gpu_lut(L.models);
  L.enc = to_card(e.data(), e.size() * 4);
  L.dec = to_card(d.data(), d.size() * 4);
  // ---- what the chunks take, in the worst case of those looked at
  const ggz::GTensor t = ggz::make_gtensor(L.plan, (uint64_t)L.enc.get());
  const DBuf dt = to_card(&t, sizeof t);
  const ggz::Launch l = ggz::encode_launch(L.models.n, kWayUnit, L.models.pbits);
  std::vector<ggz::GJob> jobs;
  for (const uint8_t* x : experts)
    for (uint32_t c = 0; c < nchunks_; c++) jobs.push_back({(uint64_t)(x + c * kChunk), 0, (uint32_t)(chunk(c) / kWayUnit), 0});
  while (jobs.size() % (size_t)l.waves) jobs.push_back({0, 0, 0, 0});
  const DBuf dj = to_card(jobs.data(), jobs.size() * sizeof jobs[0]);
  std::vector<uint32_t> words(jobs.size());
  DBuf dw(words.size() * 4, false);
  HIP_CHECK(ggz::encode(dj.as<ggz::GJob>(), (int)jobs.size(), dt.as<ggz::GTensor>(), l, dw.as<uint32_t>(), false, st));
  HIP_CHECK(hipMemcpyAsync(words.data(), dw.get(), dw.size(), hipMemcpyDeviceToHost, st));
  HIP_CHECK(hipStreamSynchronize(st));
  auto size = [&](size_t x, uint32_t c) { return ggz::chunk_bytes(L.plan, (int)(chunk(c) / kWayUnit), words[x * nchunks_ + c]); };
  for (uint32_t c = 0; c < nchunks_; c++) {
    size_t n = 0;
    for (size_t x = 0; x < experts.size(); x++) n = std::max(n, size(x, c));
    (chunk(c) % kWayUnit || n > (1 - ggz::kMinGain) * (double)chunk(c) ? L.plain : L.coded).push_back(c);
  }
  for (size_t x = 0; x < experts.size(); x++) {
    size_t n = 0;
    for (uint32_t c : L.coded) n += size(x, c);
    L.most = std::max(L.most, front(L) + n);
  }
}

void ExpertCoder::ready() {
  size_t most = 0;
  int nm[2] = {0, 0};
  std::vector<ggz::GTensor> t(layers_.size() * 2);
  for (size_t l = 0; l < layers_.size(); l++) {
    const Layer& L = layers_[l];
    if (!L.known) continue;
    most = std::max(most, L.coded.empty() ? L.most : (size_t)((double)L.most * kRoom));
    if (L.coded.empty()) continue;
    int& n = nm[L.models.pbits == ggz::kProbBitsHi];
    n = std::max(n, L.models.n);
    t[2 * l] = ggz::make_gtensor(L.plan, (uint64_t)L.enc.get());
    t[2 * l + 1] = ggz::make_gtensor(L.plan, (uint64_t)L.dec.get());
  }
  static const char* const tight = getenv("KORAT_CODED_TIGHT");  // tests: slots so many % shorter, so that some experts do not fit
  if (tight) most = (size_t)((double)most * (1 - atof(tight) / 100));
  cap_ = align_up(most, 4096);
  tens_ = to_card(t.data(), t.size() * sizeof t[0]);
  for (int hi = 0; hi < 2; hi++) {
    const int pb = hi ? ggz::kProbBitsHi : ggz::kProbBits;
    enc_[hi] = ggz::encode_launch(std::max(1, nm[hi]), kWayUnit, pb);
    dec_[hi] = ggz::launch_for(std::max(1, nm[hi]), kWayUnit, pb);
  }
  out_ = DBuf((size_t)kGroup * cap_, false);
  // jobs, chunks that stay as they are, rows, and (the coder's) words
  const size_t one = (nchunks_ + 8) * sizeof(ggz::GJob) + (nchunks_ + 1) * sizeof(ggz::Put);
  down_.each = align_up(kGroup * (one + sizeof(ggz::Row) + (nchunks_ + 8) * 4) + 1024, 4096);
  up_.each = align_up(kBatch * one + 1024, 4096);
  for (Ring* r : {&down_, &up_}) {
    HIP_CHECK(hip_host_malloc((void**)&r->h, 4 * r->each));
    HIP_CHECK(hip_malloc((void**)&r->d, 4 * r->each));
    for (hipEvent_t& e : r->ev) {
      HIP_CHECK(hipEventCreateWithFlags(&e, hipEventDisableTiming));
      HIP_CHECK(hipEventRecord(e, st_main()));
    }
  }
  err_ = DBuf(4, false);
  err_.zero();
  sync();
  HIP_CHECK(hip_host_malloc((void**)&err_host_, 4));
  *err_host_ = 0;
  HIP_CHECK(hipEventCreateWithFlags(&err_ev_, hipEventDisableTiming));
}

uint8_t* ExpertCoder::turn(Ring& r, uint8_t** dev, hipEvent_t* ev) {
  const int k = r.next;
  r.next = (k + 1) % 4;
  HIP_CHECK(hipEventSynchronize(r.ev[k]));
  *dev = r.d + (size_t)k * r.each;
  *ev = r.ev[k];
  return r.h + (size_t)k * r.each;
}

void ExpertCoder::down(const std::vector<Down>& v, hipStream_t st, const std::function<void(size_t n)>& read) {
  for (size_t g = 0; g < v.size(); g += kGroup) {
    const size_t n = std::min<size_t>(kGroup, v.size() - g);
    uint8_t* d;
    hipEvent_t ev;
    uint8_t* const h = turn(down_, &d, &ev);
    std::vector<ggz::GJob> jobs[2];
    std::vector<ggz::Row> rows[2];
    std::vector<ggz::Put> puts;
    for (size_t i = 0; i < n; i++) {
      const Down& x = v[g + i];
      const Layer& L = layers_[(size_t)x.layer];
      const uint64_t out = (uint64_t)out_.get() + i * cap_;
      const int hi = !L.coded.empty() && L.models.pbits == ggz::kProbBitsHi;
      ggz::Row r{out, (uint32_t)jobs[hi].size(), (uint32_t)L.coded.size(), (uint32_t)front(L), (uint32_t)cap_, 0, 0};
      const uint32_t id = (uint32_t)(2 * x.layer);
      for (uint32_t c : L.coded) jobs[hi].push_back({(uint64_t)(x.dev + c * kChunk), 0, (uint32_t)(chunk(c) / kWayUnit), id});
      if (r.n) {  // (a chunk's bytes before its words: ggz::chunk_bytes of none, whose rounding up they have already)
        r.fix = (uint32_t)ggz::chunk_bytes(L.plan, (int)kUnits, 0);
        r.fix_last = (uint32_t)ggz::chunk_bytes(L.plan, (int)(chunk(L.coded.back()) / kWayUnit), 0);
      }
      while (jobs[hi].size() % (size_t)enc_[hi].waves) jobs[hi].push_back({0, 0, 0, id});
      rows[hi].push_back(r);
      const uint64_t plain = out + align_up(head(L), 64);
      if (front(L) <= cap_)
        for (size_t k = 0; k < L.plain.size(); k++) puts.push_back({(uint64_t)(x.dev + L.plain[k] * kChunk), plain + k * align_up(kChunk, 64), chunk(L.plain[k])});
    }
    size_t u = 0;
    auto put = [&](const void* p, size_t b) {
      const size_t a = u;
      if (b) memcpy(h + u, p, b);
      u = align_up(u + b, 64);
      if (u > down_.each) FAIL("experts: the coder's jobs do not fit");
      return a;
    };
    size_t aj[2], ar[2];
    for (int hi = 0; hi < 2; hi++) aj[hi] = put(jobs[hi].data(), jobs[hi].size() * sizeof jobs[hi][0]), ar[hi] = put(rows[hi].data(), rows[hi].size() * sizeof rows[hi][0]);
    const size_t ap = put(puts.data(), puts.size() * sizeof puts[0]), all = u;
    HIP_CHECK(hipMemcpyAsync(d, h, all, hipMemcpyHostToDevice, st));
    for (int hi = 0; hi < 2; hi++) {
      ggz::GJob* const j = (ggz::GJob*)(d + aj[hi]);
      uint32_t* const words = (uint32_t*)(d + u);
      u += align_up(jobs[hi].size() * 4, 64);
      if (u > down_.each) FAIL("experts: the coder's jobs do not fit");
      HIP_CHECK(ggz::encode(j, (int)jobs[hi].size(), tens_.as<ggz::GTensor>(), enc_[hi], words, false, st));
      HIP_CHECK(ggz::place((const ggz::Row*)(d + ar[hi]), (int)rows[hi].size(), j, words, st));
      HIP_CHECK(ggz::encode(j, (int)jobs[hi].size(), tens_.as<ggz::GTensor>(), enc_[hi], words, true, st));
    }
    HIP_CHECK(ggz::put((const ggz::Put*)(d + ap), (int)puts.size(), st));
    read(g + n);
    for (size_t i = 0; i < n; i++) HIP_CHECK(hipMemcpyAsync(v[g + i].host, out_.as<uint8_t>() + i * cap_, cap_, hipMemcpyDeviceToHost, st));
    HIP_CHECK(hipEventRecord(ev, st));
    if (g_check) {
      HIP_CHECK(hipStreamSynchronize(st));
      for (size_t i = 0; i < n; i++) {
        const Down& x = v[g + i];
        const size_t b = held(x.host);
        if (!b) continue;
        DBuf in(b + kSlack, false), back(slot_, false), diff(4, false);
        const ggz::Pair p{(uint64_t)x.dev, (uint64_t)back.get(), slot_};
        const DBuf dp = to_card(&p, sizeof p);
        HIP_CHECK(hipMemsetAsync(diff.get(), 0, 4, st));
        HIP_CHECK(hipMemcpyAsync(in.get(), x.host, b, hipMemcpyHostToDevice, st));
        up({{x.layer, x.host, in.as<uint8_t>(), back.as<uint8_t>()}}, st);
        HIP_CHECK(ggz::compare(dp.as<ggz::Pair>(), 1, diff.as<uint32_t>(), st));
        uint32_t bad = 0;
        HIP_CHECK(hipMemcpyAsync(&bad, diff.get(), 4, hipMemcpyDeviceToHost, st));
        HIP_CHECK(hipStreamSynchronize(st));
        if (bad) FAIL("experts: one of layer %d does not come back as it was: %u pages differ", x.layer, bad);
      }
    }
  }
}

void ExpertCoder::up(const std::vector<Up>& v, hipStream_t st) {
  if (v.empty()) return;
  if (v.size() > kBatch) FAIL("experts: %zu decoded at once", v.size());
  uint8_t* d;
  hipEvent_t ev;
  uint8_t* const h = turn(up_, &d, &ev);
  std::vector<ggz::GJob> jobs[2];
  std::vector<ggz::Put> puts;
  for (const Up& x : v) {
    const Layer& L = layers_[(size_t)x.layer];
    const uint32_t* const w = (const uint32_t*)x.host;
    if (!w[0] || w[1] != L.coded.size()) FAIL("experts: a RAM slot of layer %d holds something else", x.layer);
    const int hi = !L.coded.empty() && L.models.pbits == ggz::kProbBitsHi;
    const uint32_t id = (uint32_t)(2 * x.layer + 1);
    // (a workgroup's jobs are of one layer)
    while (jobs[hi].size() % (size_t)dec_[hi].waves && jobs[hi].back().tensor != id) jobs[hi].push_back({0, 0, 0, jobs[hi].back().tensor});
    for (size_t k = 0; k < L.coded.size(); k++)
      jobs[hi].push_back({(uint64_t)(x.at + (size_t)w[2 + k] * 16), (uint64_t)(x.dev + L.coded[k] * kChunk), (uint32_t)(chunk(L.coded[k]) / kWayUnit), id});
    const uint64_t plain = (uint64_t)x.at + align_up(head(L), 64);
    for (size_t k = 0; k < L.plain.size(); k++) puts.push_back({plain + k * align_up(kChunk, 64), (uint64_t)(x.dev + L.plain[k] * kChunk), chunk(L.plain[k])});
  }
  size_t u = 0, aj[2];
  for (int hi = 0; hi < 2; hi++) {
    while (jobs[hi].size() % (size_t)dec_[hi].waves) jobs[hi].push_back({0, 0, 0, jobs[hi].back().tensor});
    aj[hi] = u;
    const size_t b = jobs[hi].size() * sizeof(ggz::GJob);
    if (b) memcpy(h + u, jobs[hi].data(), b);
    u = align_up(u + b, 64);
  }
  const size_t ap = u;
  if (!puts.empty()) memcpy(h + u, puts.data(), puts.size() * sizeof puts[0]);
  u += puts.size() * sizeof puts[0];
  if (u > up_.each) FAIL("experts: the decoder's jobs do not fit");
  // (the card reads them where they are: a copy of its own would cost more than the few KB take)
  d = h;
  for (int hi = 0; hi < 2; hi++) HIP_CHECK(ggz::decode((const ggz::GJob*)(d + aj[hi]), (int)jobs[hi].size(), tens_.as<ggz::GTensor>(), dec_[hi], err_.as<uint32_t>(), st));
  HIP_CHECK(ggz::put((const ggz::Put*)(d + ap), (int)puts.size(), st));
  HIP_CHECK(hipEventRecord(ev, st));
}

void ExpertCoder::check(hipStream_t st) {
  if (asked_ && hipEventQuery(err_ev_) != hipSuccess) return;
  if (asked_ && *err_host_) FAIL("experts kept in RAM are damaged: they do not decode");
  HIP_CHECK(hipMemcpyAsync(err_host_, err_.get(), 4, hipMemcpyDeviceToHost, st));
  HIP_CHECK(hipEventRecord(err_ev_, st));
  asked_ = true;
}

}  // namespace korat::datapath
