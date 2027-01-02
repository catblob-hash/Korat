#include "models/step_cache.h"
#include <algorithm>
#include <map>
#include <cstdlib>
#include <functional>
#include <set>
#include "arch/kernels.h"

namespace korat {

std::vector<StepCache::Seg> StepCache::segments(int L) const {
  std::vector<Seg> out;
  if (L < 2) return out;
  if (blocks.empty()) {
    if (!(thresh > 0.f)) return out;
    const int F = std::clamp(front, 1, L - 1);
    const int E = std::clamp(L - back, F, L);
    if (E > F) out.push_back({F, E, thresh});
    return out;
  }
  // block 0 always runs; runs of the same non-zero threshold are one segment
  auto thr = [&](int l) { return l > 0 ? std::max(0.f, blocks[std::min((size_t)l, blocks.size() - 1)]) : 0.f; };
  for (int l = 1; l < L;) {
    const float t = thr(l);
    if (t <= 0.f) { l++; continue; }
    int e = l + 1;
    while (e < L && thr(e) == t) e++;
    out.push_back({l, e, t});
    l = e;
  }
  return out;
}

int StepCache::count_segments(const std::vector<float>& blocks) {
  if (blocks.size() == 1) return blocks[0] > 0.f;
  int n = 0;
  for (size_t l = 1; l < blocks.size(); l++)
    if (blocks[l] > 0.f && blocks[l] != (l == 1 ? 0.f : blocks[l - 1])) n++;
  return n;
}

// The same three things with the rows [n, D] of p in RAM, 64 MB at a time through the GPU
namespace {
constexpr size_t kPart = size_t(64) << 20;
void host_parts(size_t bytes, const std::function<void(size_t at, size_t n)>& f) {
  for (size_t at = 0; at < bytes; at += kPart) f(at, std::min(kPart, bytes - at));
}
void to_host(PinnedBuf& p, const float* x, size_t bytes) {  // p = x
  if (p.size() != bytes) p = PinnedBuf(bytes);
  HIP_CHECK(hipMemcpyDtoHAsync(p.get(), (hipDeviceptr_t)x, bytes, st_main()));
}
void minus_host(PinnedBuf& p, const float* x, size_t bytes) {  // p = x - p
  DBuf t(std::min(kPart, bytes));
  host_parts(bytes, [&](size_t at, size_t n) {
    uint8_t* h = (uint8_t*)p.get() + at;
    HIP_CHECK(hipMemcpyHtoDAsync((hipDeviceptr_t)t.get(), h, n, st_main()));
    kern::axpby((const float*)((const uint8_t*)x + at), 1.f, t.as<float>(), -1.f, (int64_t)(n / 4), st_main());
    HIP_CHECK(hipMemcpyDtoHAsync(h, (hipDeviceptr_t)t.get(), n, st_main()));
  });
  sync();
}
void plus_host(const PinnedBuf& p, float* x, size_t bytes) {  // x += p
  DBuf t(std::min(kPart, bytes));
  host_parts(bytes, [&](size_t at, size_t n) {
    HIP_CHECK(hipMemcpyHtoDAsync((hipDeviceptr_t)t.get(), (uint8_t*)p.get() + at, n, st_main()));
    kern::axpby(t.as<float>(), 1.f, (float*)((uint8_t*)x + at), 1.f, (int64_t)(n / 4), st_main());
  });
  sync();
}
// A segment starts to be computed: its residual holds x(a) of n numbers; it ends, x(b): what was added; reused: x += that
void res_start(DBuf& g, PinnedBuf& h, const float* x, size_t n, bool host) {
  if (host) return to_host(h, x, n * 4);
  if (!g || g.size() != n * 4) g = DBuf(n * 4, false);
  HIP_CHECK(hipMemcpyAsync(g.get(), x, n * 4, hipMemcpyDeviceToDevice, st_main()));
}
void res_end(DBuf& g, PinnedBuf& h, const float* x, size_t n, bool host) {
  if (host) minus_host(h, x, n * 4);
  else kern::axpby(x, 1.f, g.as<float>(), -1.f, (int64_t)n, st_main());
}
void res_add(const DBuf& g, const PinnedBuf& h, float* x, size_t n, bool host) {
  if (host) plus_host(h, x, n * 4);
  else kern::axpby(g.as<float>(), 1.f, x, 1.f, (int64_t)n, st_main());
}
}  // namespace

void run_cached(DBuf& x, int D, int L, const std::vector<CacheRows>& rows_in, const BlockRunner& run) {
  std::vector<CacheRows> rows = rows_in;
  const int nI = (int)rows.size();
  std::vector<std::vector<StepCache::Seg>> segs(nI);
  bool any = false;
  for (int i = 0; i < nI; i++) {
    CacheRows& r = rows[i];
    if (!r.c || !r.c->enabled() || L < 2 || r.T <= 0) { r.c = nullptr; continue; }
    segs[i] = r.c->segments(L);
    if (segs[i].empty()) { r.c = nullptr; continue; }  // no blocks to reuse
    const size_t ns = segs[i].size();
    if ((int)r.c->pass.size() <= r.pass) r.c->pass.resize(r.pass + 1);
    if (r.c->pass[r.pass].seg.size() != ns) {
      r.c->pass[r.pass].seg.clear();  // (DBuf is move-only)
      r.c->pass[r.pass].seg.resize(ns);
    }
    if (r.c->stat.size() != ns) {
      r.c->stat.assign(ns, {});
      for (size_t k = 0; k < ns; k++) { r.c->stat[k].a = segs[i][k].a; r.c->stat[k].b = segs[i][k].b; r.c->stat[k].thr = segs[i][k].thr; }
    }
    any = true;
  }
  if (!any) {
    run(0, L, nullptr);
    return;
  }
  float* xd = x.as<float>();
  auto at = [&](const CacheRows& r) { return r.x ? r.x : xd + (size_t)r.r0 * D; };  // its rows
  // inputs of block 0 on the decision rows (fp32): each decision measures x(a) - x(0)
  std::vector<DBuf> snap(nI);
  for (int i = 0; i < nI; i++)
    if (rows[i].c) {
      const CacheRows& r = rows[i];
      snap[i] = DBuf((size_t)r.T * D * 4);
      HIP_CHECK(hipMemcpyAsync(snap[i].get(), at(r) + (size_t)r.t0 * D, (size_t)r.T * D * 4, hipMemcpyDeviceToDevice,
                               st_main()));
    }
  std::vector<std::vector<char>> hit(nI);
  for (int i = 0; i < nI; i++) hit[i].assign(segs[i].size(), 0);
  auto slot_of = [&](int i, int k) -> StepCache::Slot& { return rows[i].c->pass[rows[i].pass].seg[k]; };
  static const bool log = getenv("KORAT_CACHE_LOG") != nullptr;

  auto boundary = [&](int l) {
    // ends of segments first (a segment may start where another ends: its decision needs x(l) complete)
    for (int i = 0; i < nI; i++) {
      if (!rows[i].c) continue;
      for (size_t k = 0; k < segs[i].size(); k++) {
        if (segs[i][k].b != l) continue;
        const CacheRows& r = rows[i];
        StepCache::Slot& p = slot_of(i, (int)k);
        if (hit[i][k]) {
          res_add(p.mres, p.hres, at(r), (size_t)r.n * D, r.c->host);  // x += cached residual
          if (r.y) res_add(p.yres, p.hy, r.y, (size_t)r.ny * r.Dy, r.c->host);
        } else {
          res_end(p.mres, p.hres, at(r), (size_t)r.n * D, r.c->host);  // mres = x(b) - x(a)
          if (r.y) res_end(p.yres, p.hy, r.y, (size_t)r.ny * r.Dy, r.c->host);
          p.valid = true;
        }
      }
    }
    // decisions of the segments that start here: (item, segment)
    std::vector<std::pair<int, int>> dec;
    for (int i = 0; i < nI; i++)
      if (rows[i].c)
        for (size_t k = 0; k < segs[i].size(); k++)
          if (segs[i][k].a == l) dec.push_back({i, (int)k});
    if (dec.empty()) return;
    constexpr int NB = 120;  // partial sums per item, added up on the host in a fixed order (deterministic)
    DBuf part(dec.size() * 2 * NB * 4);
    std::vector<char> ok(dec.size());
    std::vector<DBuf> tmp(dec.size());
    std::vector<float*> res(dec.size());
    for (size_t q = 0; q < dec.size(); q++) {
      const auto [i, k] = dec[q];
      const CacheRows& r = rows[i];
      const StepCache::Slot& p = slot_of(i, k);
      ok[q] = p.valid && p.T == r.T && p.n == r.n && p.D == D && p.ny == r.ny;
      // the residual is formed in place: on the snapshot itself for the item's last segment, else on a copy
      if (k + 1 == (int)segs[i].size()) {
        res[q] = snap[i].as<float>();
      } else {
        tmp[q] = DBuf((size_t)r.T * D * 4);
        HIP_CHECK(hipMemcpyAsync(tmp[q].get(), snap[i].get(), (size_t)r.T * D * 4, hipMemcpyDeviceToDevice, st_main()));
        res[q] = tmp[q].as<float>();
      }
      kern::cache_diff(at(r) + (size_t)r.t0 * D, res[q], ok[q] ? p.fres.as<bf16_t>() : nullptr, (int64_t)r.T * D,
                       part.as<float>() + q * 2 * NB, NB, st_main());
    }
    const std::vector<float> hp = download<float>(part.get(), dec.size() * 2 * NB);
    struct Agg { double diff = 0; bool ok = true; };
    std::map<std::pair<StepCache*, int>, Agg> agg;  // a job's passes decide together
    for (size_t q = 0; q < dec.size(); q++) {
      double a = 0, b = 0;
      for (int j = 0; j < NB; j++) {
        a += hp[q * 2 * NB + j];
        b += hp[q * 2 * NB + NB + j];
      }
      Agg& g = agg[{rows[dec[q].first].c, dec[q].second}];
      if (!ok[q] || !(b > 0)) g.ok = false;
      else g.diff = std::max(g.diff, a / b);
    }
    std::map<std::pair<StepCache*, int>, bool> decided;
    for (auto& [key, g] : agg) {
      StepCache* c = key.first;
      StepCache::SegStat& s = c->stat[key.second];
      if (key.second == 0) c->evals++;
      s.evals++;
      s.diff = g.ok ? g.diff : -1.0;
      switch (c->mode) {
        case StepCache::Compute: s.hit = false; break;
        case StepCache::Auto: s.hit = g.ok && g.diff < std::min(s.thr, c->most) && (c->max_run <= 0 || s.run < c->max_run); break;
        case StepCache::Reuse: s.hit = g.ok; break;
      }
      if (s.hit) { s.hits++; s.run++; }
      else s.run = 0;
      decided[key] = s.hit;
      if (log) {
        if (c->stat.size() == 1) LOGI("step cache: eval %d diff %.4f -> %s", c->evals, s.diff, s.hit ? "reuse" : "compute");
        else LOGI("step cache: eval %d seg %d [%d,%d) diff %.4f -> %s", c->evals, key.second, s.a, s.b, s.diff, s.hit ? "reuse" : "compute");
      }
    }
    for (size_t q = 0; q < dec.size(); q++) {
      const auto [i, k] = dec[q];
      const CacheRows& r = rows[i];
      if (decided[{r.c, k}]) {
        hit[i][k] = 1;
      } else {  // this evaluation becomes the segment's reference: its x(a) - x(0) and (at b) its x(b) - x(a)
        StepCache::Slot& p = slot_of(i, k);
        if (!p.fres || p.fres.size() != (size_t)r.T * D * 2) p.fres = DBuf((size_t)r.T * D * 2, false);
        kern::f32_to_bf16(res[q], p.fres.as<bf16_t>(), (int64_t)r.T * D, st_main());
        res_start(p.mres, p.hres, at(r), (size_t)r.n * D, r.c->host);
        if (r.y) res_start(p.yres, p.hy, r.y, (size_t)r.ny * r.Dy, r.c->host);
        p.ny = r.ny;
        p.T = r.T; p.n = r.n; p.D = D;
        p.valid = false;  // until the segment's residual is complete
      }
      if (k + 1 == (int)segs[i].size()) snap[i].reset();
      tmp[q].reset();
    }
  };

  std::set<int> cuts = {0, L};
  for (int i = 0; i < nI; i++)
    for (auto& s : segs[i]) { cuts.insert(s.a); cuts.insert(s.b); }
  const std::vector<int> cv(cuts.begin(), cuts.end());
  for (size_t s = 0; s + 1 < cv.size(); s++) {
    const int a = cv[s], b = cv[s + 1];
    boundary(a);
    std::vector<int> act;
    for (int i = 0; i < nI; i++) {
      bool skip = false;
      for (size_t k = 0; k < segs[i].size() && !skip; k++) skip = hit[i][k] && a >= segs[i][k].a && b <= segs[i][k].b;
      if (!skip) act.push_back(i);
    }
    if ((int)act.size() == nI) run(a, b, nullptr);
    else if (!act.empty()) run(a, b, &act);
  }
  boundary(L);
}

}  // namespace korat
