#include "runtime/datapath/worth.h"
#include <algorithm>
#include <cmath>
#include <limits>
#include <functional>
#include <numeric>
#include <set>
#include <stdexcept>
#include <tuple>

namespace korat::datapath {

namespace {
// the points of the lower convex hull of (bytes, wait) from the first one on, as far as the wait falls
std::vector<int> hull(const std::vector<Claim::Point>& p) {
  std::vector<int> h = {0};
  for (int i = 1; i < (int)p.size(); i++) {
    if (p[i].bytes < p[i - 1].bytes) throw std::logic_error("a claim's points go by bytes");
    if (p[i].wait >= p[h.back()].wait) continue;  // (more bytes for nothing)
    auto rate = [&](int a, int b) { return p[b].bytes == p[a].bytes ? 1e300 : (p[a].wait - p[b].wait) / (double)(p[b].bytes - p[a].bytes); };
    while (h.size() > 1 && rate(h.back(), i) >= rate(h[h.size() - 2], h.back())) h.pop_back();
    if (h.size() == 1 && p[i].bytes == p[0].bytes) h[0] = i;  // (the same size and less to wait)
    else h.push_back(i);
  }
  return h;
}
}  // namespace

Share share(size_t room, const std::vector<Claim>& claims) {
  const int n = (int)claims.size();
  Share s;
  s.point.assign(n, 0);
  s.bytes.assign(n, 0);
  std::vector<std::vector<int>> h(n);
  std::vector<size_t> k(n, 0);
  size_t used = 0;
  for (int c = 0; c < n; c++) {
    if (claims[c].at.empty()) throw std::logic_error("a claim without a size");
    h[c] = hull(claims[c].at);
    s.point[c] = h[c][0];
    used += claims[c].at[h[c][0]].bytes;
  }
  s.fits = used <= room;
  auto step = [&](int c, int to) {
    const Claim::Point &a = claims[c].at[s.point[c]], &b = claims[c].at[to];
    return std::make_pair(claims[c].uses * (a.wait - b.wait), b.bytes - a.bytes);
  };
  std::vector<bool> open(n, true);  // (a claim whose next step does not fit takes no later one before the end)
  while (s.fits) {
    int best = -1;
    double rate = 0;
    for (int c = 0; c < n; c++) {
      if (!open[c] || k[c] + 1 >= h[c].size()) continue;
      const auto [gain, bytes] = step(c, h[c][k[c] + 1]);
      const double r = gain / (double)std::max<size_t>(bytes, 1);
      if (r > rate) rate = r, best = c;
    }
    if (best < 0) break;
    const auto [gain, bytes] = step(best, h[best][k[best] + 1]);
    if (used + bytes > room) {
      open[best] = false;
      continue;
    }
    used += bytes;
    s.point[best] = h[best][++k[best]];
  }
  auto total = [&](const std::vector<int>& p) {
    double w = 0;
    for (int c = 0; c < n; c++) w += claims[c].uses * claims[c].at[p[c]].wait;
    return w;
  };

  // while what it has to wait for, and the rest at the largest size that still fits each alone, is less than the best so far, which the hulls made good from the start
  if (s.fits) {
    std::vector<int> o(n), p = s.point, top = s.point;
    std::iota(o.begin(), o.end(), 0);
    auto most = [&](int c) { return claims[c].uses * claims[c].at[0].wait; };
    std::sort(o.begin(), o.end(), [&](int x, int y) { return most(x) > most(y); });
    std::vector<size_t> least(n + 1, 0);  // of the claims from there on
    for (int i = n - 1; i >= 0; i--) least[i] = least[i + 1] + claims[o[i]].at[0].bytes;
    double best = total(top);
    int64_t left = 400000;
    std::function<void(int, size_t, double)> go = [&](int i, size_t u, double w) {
      if (i == n) {
        if (w < best * (1 - 1e-12)) best = w, top = p;
        return;
      }
      if (--left < 0) return;
      double rest = 0;
      for (int j = i; j < n; j++) {
        const std::vector<Claim::Point>& at = claims[o[j]].at;
        const size_t may = room - u - (least[i] - at[0].bytes);
        double m = at[0].wait;
        for (const Claim::Point& x : at)
          if (x.bytes <= may) m = std::min(m, x.wait);
        rest += claims[o[j]].uses * m;
      }
      if (w + rest >= best * (1 - 1e-12)) return;
      const int c = o[i];
      for (int q = (int)claims[c].at.size() - 1; q >= 0; q--)
        if (u + claims[c].at[q].bytes + least[i + 1] <= room) p[c] = q, go(i + 1, u + claims[c].at[q].bytes, w + claims[c].uses * claims[c].at[q].wait);
    };
    go(0, 0, 0);
    s.point = top;
  }
  s.bytes.assign(n, 0);
  for (int c = 0; c < n; c++) s.bytes[c] = claims[c].at[s.point[c]].bytes;
  s.wait = 0;
  for (int c = 0; c < n; c++) s.wait += claims[c].uses * claims[c].at[s.point[c]].wait;
  return s;
}

// (beyond the one unit's time that a slot comes free before its use: what is still missing of a unit from the drive, or one unit down and the next one up)
static double lead(const InRam& at, double unit, double stored, const Work& w, double* gpu) {
  const double coded = (at.coded + (stored < 1 ? at.away : 0)) * unit;
  *gpu = w.compute + coded * w.coded;
  return *gpu / (at.plain + at.coded + at.away);
}

double pass_time(const InRam& at, double unit, double ratio, double stored, const Work& w, const Machine& m) {
  const double read = at.away * stored * unit, up = (at.plain + at.coded * ratio) * unit, down = at.turning * unit;
  double gpu;
  const double free = lead(at, unit, stored, w, &gpu), missing = std::max(0.0, unit - at.ring * m.holds) * stored;
  const double late = at.away * (std::max(0.0, missing / m.drive - free) + m.slip) + at.turning * std::max(0.0, 2 * unit / m.link - free);
  return std::max({gpu + late, std::max(up + read, down) / m.link, (up + m.crossings * read + down) / m.ram, read / m.drive});
}

InRam place_in_ram(int n, double unit, double ratio, double stored, const Work& w, double room, const Machine& m, double spare, int keep) {
  InRam best;
  best.pass = std::numeric_limits<double>::infinity();
  const int half = (n + 1) / 2;
  for (int x = keep; x <= n; x++)
    for (int t : {0, half}) {  // (more of them than every other one only cost more)
      if (t && (x < t || n < 3 || spare < 0)) continue;
      const double left = room - (t ? (x - 1) * unit + spare : x * unit);
      if (left < 0 && (x || t)) continue;
      // (most often as many coded as fit; fewer where the drive brings the others as they are and the GPU has no time for coded ones)
      for (int c = (int)std::min((double)(n - x), std::floor(std::max(0.0, left) / (ratio * unit))); c >= 0; c--) {
        InRam a{x, c, n - x - c, 0, t};
        if (a.away && m.buffer > 0) {  // as much of a ring as hides the drive, if there is room (the least there is in any case)
          double gpu;
          const double free = lead(a, unit, stored, w, &gpu), wait = std::max(0.0, unit - free * m.drive / stored);
          const double may = std::max(0.0, left - c * ratio * unit) / m.buffer;
          a.ring = std::max(m.least, (int)std::min(std::ceil(wait / m.holds), std::floor(may)));
        }
        a.pass = pass_time(a, unit, ratio, stored, w, m);
        // (as fast, and most are where the computing hides the copies: what does not come down again, then what asks less of the drive, then of the GPU)
        const bool same = a.pass <= best.pass * (1 + 1e-9);
        if (a.pass < best.pass * (1 - 1e-9) || (same && std::make_tuple(a.turning, a.away, a.coded, a.ring) < std::make_tuple(best.turning, best.away, best.coded, best.ring))) best = a;
      }
    }
  return best;
}

std::vector<int> spread_units(const std::vector<size_t>& units, size_t cap, int n) {
  std::vector<int> c, s;
  for (size_t i = 0; i < units.size(); i++)
    if (units[i] <= cap) c.push_back((int)i);
  const int L = (int)c.size();
  for (int i = 0; i < std::min(n, L); i++) s.push_back(c[std::min(L - 1, (int)((i + 0.5) * L / n))]);
  return s;
}

Claim stack_claim(const std::string& name, double uses, const std::vector<size_t>& units, double compute, double bus, double away) {
  Claim c;
  c.name = name;
  c.uses = uses;
  const int n = (int)units.size();
  const size_t all = std::accumulate(units.begin(), units.end(), (size_t)0);
  // (the copies run round after round, so the next one's first unit comes while this one's last layers are computed; what they write takes its share of the memory's own rate)
  auto wait = [&](size_t gone) { return std::max(0.0, (double)gone / bus - compute) + (all ? compute * (double)gone / (double)all : 0.0); };
  // what is streamed: s of the units up to a size (the smaller they are, the smaller the two slots, and the less crosses the bus for a little room)
  c.at.push_back({all, 0.0});
  for (size_t cap : std::set<size_t>(units.begin(), units.end()))
    for (int s = 1; s <= n; s++) {
      size_t out = 0, big = 0;
      const std::vector<int> u = spread_units(units, cap, s);
      for (int i : u) out += units[i], big = std::max(big, units[i]);
      if (all - out + 2 * big < all) c.at.push_back({all - out + 2 * big, wait(out)});
      if ((int)u.size() < s) break;
    }
  if (away >= 0 && n) c.at.push_back({0, wait(all) + away});
  std::sort(c.at.begin(), c.at.end(), [](const Claim::Point& a, const Claim::Point& b) { return a.bytes != b.bytes ? a.bytes < b.bytes : a.wait < b.wait; });
  size_t k = 0;  // (more bytes that wait no less are no choice)
  for (const Claim::Point& p : c.at)
    if (!k || p.wait < c.at[k - 1].wait) c.at[k++] = p;
  c.at.resize(k);
  return c;
}

Claim cache_claim(const std::string& name, const std::vector<double>& uses, size_t entry, double miss, size_t least) {
  Claim c;
  c.name = name;
  std::vector<double> u = uses;
  std::sort(u.begin(), u.end(), std::greater<double>());
  double left = std::accumulate(u.begin(), u.end(), 0.0);
  const size_t step = std::max<size_t>(1, u.size() / 256), first = entry ? (least + entry - 1) / entry : 0;
  for (size_t i = 0; i <= u.size(); i++) {
    if (i >= first && ((i - first) % step == 0 || i == u.size())) c.at.push_back({i * entry, left * miss});
    if (i < u.size()) left -= u[i];
  }
  return c;
}

bool worth_moving(const std::vector<Claim>& claims, const std::vector<int>& now, const Share& then, double horizon, double bus) {
  double saved = 0, in = 0;
  for (size_t c = 0; c < claims.size(); c++) {
    const Claim::Point &a = claims[c].at[now[c]], &b = claims[c].at[then.point[c]];
    saved += claims[c].uses * (a.wait - b.wait);
    if (b.bytes > a.bytes) in += (double)(b.bytes - a.bytes);
  }
  return saved * horizon > in / bus;
}

}  // namespace korat::datapath
