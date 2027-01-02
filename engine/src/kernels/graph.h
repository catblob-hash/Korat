

#pragma once
#include <algorithm>
#include <vector>
#include "kernels/kernels.h"

namespace korat::kernels {

inline bool inside(const KoratLife& x, int first, int end) {
  return x.bytes && first <= x.first && x.first < x.last && x.last < end;
}

struct Unpriced {
  int64_t operator()(const KoratItem*, int, size_t) const { return 0; }
};
template<class Fields, class Match, class Saving = Unpriced>
int cover(const KoratItem* it, int n, int base, const KoratLife* life, int32_t* cuts, int width, Fields fields, Match match, Saving saving = {}) {
  if (n <= 0) return 0;
  if (n == 1) { cuts[0] = 1; return 1; }
  std::vector<KoratItem> view;
  std::vector<KoratValue> values;
  auto candidate = [&](int i, int len, size_t& saved) {
    view.resize(len);
    size_t count = 0;
    for (int j = i; j < i + len; j++) count += fields(it[j].op);
    values.resize(count);
    size_t at = 0;
    for (int j = i; j < i + len; j++) {
      view[j - i] = {it[j].op, fields(it[j].op) ? values.data() + at : nullptr};
      for (int f = 0; f < fields(it[j].op); f++) {
        KoratValue& v = values[at++];
        v = it[j].v[f];
        if (!v.local) continue;
        const KoratLife& x = life[v.local - 1];
        v.local = inside(x, base + i, base + i + len);
        if (v.local && base + j == x.first) saved += x.bytes;
      }
    }
    return match(view.data(), len) == len;
  };

  struct Path { int launches = 0, take = 0; size_t saved = 0; int64_t ns = 0; };
  std::vector<Path> best(n + 1);
  for (int i = n - 1; i >= 0; i--) {
    Path& p = best[i];
    p = {1 + best[i + 1].launches, 1, best[i + 1].saved, best[i + 1].ns};
    for (int len = std::min(width, n - i); len >= 2; len--) {
      const Path& tail = best[i + len];
      size_t inside_bytes = 0;
      if (!candidate(i, len, inside_bytes)) continue;
      const size_t saved = tail.saved + inside_bytes;
      const int64_t ns = tail.ns + saving(view.data(), len, inside_bytes);
      const int launches = tail.launches + 1;
      if (ns > p.ns || (ns == p.ns && (launches < p.launches ||
          (launches == p.launches && (saved > p.saved || (saved == p.saved && len > p.take))))))
        p = {launches, len, saved, ns};
    }
  }
  int count = 0;
  for (int i = 0; i < n; i += best[i].take) cuts[count++] = best[i].take;
  return count;
}

}
