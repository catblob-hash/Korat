// korat-llm <model> long: passes of many rows against the same rows in short ones, or against the official class. From some numbers of rows a pass on, other kernels run and rows lie otherwise in
// memory (64: rows of fp16 for a GGUF file's blocks; 256, 384: tiles of activations for 8 and 16 bits; every 64: another plan of the tile GEMMs). A producer and a reader that do not agree about
// that give wrong numbers without a message, on the assembly and on the baseline alike.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include "core/common.h"
#include "llm/stages.h"

namespace korat::llm {

namespace {

// Two sequences of ids and what is right for them: the residual behind every layer and the logits, [rows][width] fp32
struct Right {
  int off = 0, rows = 0;
  std::vector<std::vector<float>> v;  // layers, then the logits
};
std::vector<float> read_f32(const std::string& path, bool must) {
  FILE* f = fopen(path.c_str(), "rb");
  if (!f && must) FAIL("cannot read %s", path.c_str());
  if (!f) return {};
  fseek(f, 0, SEEK_END);
  std::vector<float> v((size_t)ftell(f) / 4);
  fseek(f, 0, SEEK_SET);
  if (fread(v.data(), 4, v.size(), f) != v.size()) FAIL("cannot read %s", path.c_str());
  fclose(f);
  return v;
}

}  // namespace

int long_passes(Model& m, const std::vector<int>& ids, const std::vector<int>& lens, const std::string& dir) {
  const int L = m.cfg().layers, V = m.cfg().vocab;
  const std::string now = dir + "/now_";
  Right rs[2];
  rs[0].off = 78; rs[1].off = 31;
  const int most = *std::max_element(lens.begin(), lens.end());
  auto item = [&](const Right& r, int slot, int from, int n, int logits) {
    Item it;
    it.slot = slot;
    if (r.off + from + n > (int)ids.size()) FAIL("long: %zu ids are too few", ids.size());
    it.tokens.assign(ids.begin() + r.off + from, ids.begin() + r.off + from + n);
    it.logits = logits;
    return it;
  };
  auto layers_now = [&](std::vector<std::vector<float>>& to) {
    for (int l = 0; l < L; l++) {
      const auto x = read_f32(strf("%s%d.f32", now.c_str(), l), true);
      to[l].insert(to[l].end(), x.begin(), x.end());
    }
  };
  // KORAT_LONG_MIN: no pass has fewer rows (a GGUF file's blocks: 65; up to 64 rows go in as integers whose scales round, whatever the numbers are)
  // KORAT_LONG_STEPS=0: no steps, and the prompt behind a multiple of 16 rows: for numbers that round, where activations are whole numbers of 8 bits. Then every product is exact, and what else
  // rounds (the linear attention, by chunks of 16 rows) does so alike in short and long passes, but not in a step
  const bool steps = !getenv("KORAT_LONG_STEPS") || atoi(getenv("KORAT_LONG_STEPS"));
  // KORAT_LONG_BEFORE: how many tokens stand before the prompt that has some before it
  const int least = getenv("KORAT_LONG_MIN") ? atoi(getenv("KORAT_LONG_MIN")) : 1, some = getenv("KORAT_LONG_BEFORE") ? atoi(getenv("KORAT_LONG_BEFORE")) : steps ? 37 : 48,
            before = steps ? std::max(some, least) : (std::max(some, least) + 15) / 16 * 16;

  const int step = getenv("KORAT_LONG_SHORT") ? std::max(2, atoi(getenv("KORAT_LONG_SHORT"))) : 64;
  bool official = true;
  for (int s = 0; s < 2; s++) {
    Right& r = rs[s];
    r.v.resize(L + 1);
    r.v[L] = read_f32(strf("%s/right%d_logits.f32", dir.c_str(), s), false);
    if (!r.v[L].empty()) {
      for (int l = 0; l < L; l++) r.v[l] = read_f32(strf("%s/right%d_%d.f32", dir.c_str(), s, l), true);
      r.rows = (int)(r.v[L].size() / V);
      continue;
    }
    official = false;
    r.rows = std::min((int)ids.size() - r.off, s ? 700 : most + before + 1);
    const int slot = m.alloc_slot();
    for (int p = 0; p < r.rows;) {
      const int left = r.rows - p, n = left < 2 * step && left > step ? left : std::min(left, step);  // (never one row alone at the end: a step's kernels)
      m.set_dump(now);
      const auto lg = m.forward({item(r, slot, p, n, 2)});
      m.set_dump("");
      r.v[L].insert(r.v[L].end(), lg.begin(), lg.end());
      layers_now(r.v);
      p += n;
    }
    m.free_slot(slot);
  }
  printf("long: %s\n", official ? "the official class's rows are right" : strf("right is what passes of %d rows give", step).c_str());

  struct Seen { size_t rows = 0, bad = 0; double d = 0, n = 0, worst = 0; std::string first; };
  // rows [from, from + n) of r at row `at` of got
  auto look = [&](Seen& s, const Right& r, int l, const std::vector<float>& got, size_t at, int from, int n) {
    const size_t w = r.v[l].size() / r.rows;
    if (from + n > r.rows || got.size() < (at + n) * w) FAIL("long: rows %d to %d of %d", from, from + n, r.rows);
    for (int i = 0; i < n; i++) {
      const float *a = got.data() + (at + i) * w, *b = r.v[l].data() + (size_t)(from + i) * w;
      double d = 0, q = 0;
      bool same = true;
      for (size_t k = 0; k < w; k++) {
        same &= a[k] == b[k];
        d += ((double)a[k] - b[k]) * ((double)a[k] - b[k]);
        q += (double)b[k] * b[k];
      }
      s.rows++;
      if (same) continue;
      if (!s.bad++) s.first = strf("%s row %d", l < L ? strf("layer %d", l).c_str() : "logits", from + i);
      s.d += d;
      s.n += q;
      const double e = std::sqrt(d / std::max(q, 1e-300));
      if (!(e <= s.worst)) s.worst = e;
    }
  };
  int bad = 0;
  const Right &A = rs[0], &B = rs[1];
  for (int n : lens) {
    std::vector<std::pair<std::string, Seen>> t;
    const int room = A.rows;
    if (n < 2 || n > room) FAIL("long: a pass of %d rows (2 to %d)", n, room);
    {  // one prompt, and a step behind it: as it is served, then with the residual kept behind every layer
      const int a = m.alloc_slot();
      Seen s, u;
      look(s, A, L, m.forward({item(A, a, 0, n, 2)}), 0, 0, n);
      t.push_back({"alone", s});
      if (n < room && least < 2 && steps) look(u, A, L, m.forward({item(A, a, n, 1, 1)}), 0, n, 1), t.push_back({"a step behind it", u});
      m.free_slot(a);
      if (least < 2) {  // (as a server asks: the last row's logits)
        const int c = m.alloc_slot();
        Seen w;
        look(w, A, L, m.forward({item(A, c, 0, n, 1)}), 0, n - 1, 1);
        t.push_back({"its last row alone", w});
        m.free_slot(c);
      }
      const int b = m.alloc_slot();
      Seen v;
      m.set_dump(now);
      m.forward({item(A, b, 0, n, 2)});
      m.set_dump("");
      std::vector<std::vector<float>> x(L);
      layers_now(x);
      for (int l = 0; l < L; l++) look(v, A, l, x[l], 0, 0, n);
      t.push_back({"its layers", v});
      m.free_slot(b);
    }
    if (n + before <= room) {  // behind some tokens
      const int a = m.alloc_slot();
      Seen s;
      for (int p = 0; p < before; p += 1024) m.forward({item(A, a, p, std::min(1024, before - p), 0)});
      look(s, A, L, m.forward({item(A, a, before, n, 2)}), 0, before, n);
      t.push_back({strf("behind %d tokens", before), s});
      m.free_slot(a);
    }
    // beside three sequences that take a step, and a second prompt: rows of a step first, then the prompts' in turn; and beside the prompt alone: only then are the rows of all prompts tiles of one piece
    for (int ns : {3, 0}) {
      const int from[3] = {std::max(3, least), std::max(70, least), 201}, k = std::min(B.rows, std::max(2, n / 3));
      if (ns && !steps) continue;
      std::vector<int> sl;
      std::vector<Item> w;
      for (int i = 0; i < ns; i++) {
        const int f = from[i];
        sl.push_back(m.alloc_slot());
        m.forward({item(B, sl.back(), 0, f, 0)});
        w.push_back(item(B, sl.back(), f, 1, 2));
      }
      Seen s;
      for (int q : {0, k}) {
        sl.push_back(m.alloc_slot());
        w.push_back(q ? item(B, sl.back(), 0, k, 2) : item(A, sl.back(), 0, n, 2));
      }
      const auto lg = m.forward(w);
      for (int i = 0; i < ns; i++) look(s, B, L, lg, (size_t)i, from[i], 1);
      look(s, A, L, lg, (size_t)ns, 0, n);
      look(s, B, L, lg, (size_t)(ns + n), 0, k);
      t.push_back({strf("with %d steps and a prompt of %d", ns, k), s});
      for (int x : sl) m.free_slot(x);
    }
    size_t rows = 0, off = 0;
    std::string say;
    for (auto& [what, s] : t) {
      rows += s.rows;
      off += s.bad;
      if (s.bad) say += strf("\n    %s: %zu of %zu rows differ, first %s; by %.2e, the worst row by %.2e", what.c_str(), s.bad, s.rows, s.first.c_str(), std::sqrt(s.d / std::max(s.n, 1e-300)), s.worst);
    }
    printf("a pass of %d rows: %s%s\n", n, off ? strf("%zu OF %zu ROWS DIFFER", off, rows).c_str() : strf("%zu rows, every one right", rows).c_str(), say.c_str());
    fflush(stdout);
    bad += off != 0;
  }
  return bad ? 1 : 0;
}

}  // namespace korat::llm
