#include "llm/stages.h"
#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <nlohmann/json.hpp>
#include "core/common.h"

namespace korat::llm {

using json = nlohmann::json;

int stages(Model& m, const std::vector<int>& ids, const std::string& dir) {
  json passes = json::array();
  // Every sequence is the ids from `off` on: a row is (off, position)
  struct Seq { int slot, off, len; };
  int n_pass = 0;
  bool last_only = false;
  auto pass = [&](const char* kind, const std::vector<std::pair<Seq*, int>>& what) {
    std::vector<Item> items;
    json rows = json::array(), lrows = json::array();
    for (auto& [s, n] : what) {
      if (s->off + s->len + n > (int)ids.size()) FAIL("stages: %zu ids are too few", ids.size());
      Item it;
      it.slot = s->slot;
      it.tokens.assign(ids.begin() + s->off + s->len, ids.begin() + s->off + s->len + n);
      it.logits = last_only ? 1 : 2;
      items.push_back(it);
      for (int i = last_only ? n - 1 : 0; i < n; i++) lrows.push_back({s->off, s->len + i});
    }
    for (int one = 1; one >= 0; one--)  // (a pass has its decode rows first)
      for (auto& [s, n] : what)
        if ((n == 1) == one)
          for (int i = 0; i < n; i++) rows.push_back({s->off, s->len + i});
    const std::string name = strf("%03d_", n_pass++);
    if (!last_only) m.set_dump(dir + "/" + name);
    const auto lg = m.forward(items);
    m.set_dump("");
    for (auto& [s, n] : what) s->len += n;
    FILE* f = fopen((dir + "/" + name + "logits.f32").c_str(), "wb");
    if (!f || fwrite(lg.data(), 4, lg.size(), f) != lg.size()) FAIL("cannot write to %s", dir.c_str());
    fclose(f);
    passes.push_back({{"name", name}, {"kind", kind}, {"rows", rows}, {"logits", lrows}});
    return lg;
  };
  auto open = [&](int off) {
    const int s = m.alloc_slot();
    if (s < 0) FAIL("stages: no free slot (--slots 32)");
    return Seq{s, off, 0};
  };
  // prompts in one pass, then steps of all of them together
  std::vector<Seq> sq;
  int k = 0;
  for (int n : {1, 63, 64, 65, 200, 700, 1500}) {
    sq.push_back(open(13 * k++));
    pass(strf("prefill %d", n).c_str(), {{&sq.back(), n}});
  }
  for (int s = 0; s < 3; s++) {
    std::vector<std::pair<Seq*, int>> w;
    for (Seq& q : sq) w.push_back({&q, 1});
    pass("step of 7", w);
  }
  // one sequence alone, over the edge of a page
  Seq one = open(5);
  pass("prefill 62", {{&one, 62}});
  for (int s = 0; s < 4; s++) pass("step of 1", {{&one, 1}});
  // a prompt in chunks
  Seq ch = open(21);
  for (int n : {63, 2, 64, 171, 300}) pass("chunk", {{&ch, n}});
  // two prompts and two steps in one pass
  Seq a = open(31), b = open(47);
  pass("mixed", {{&a, 130}, {&one, 1}, {&b, 33}, {&ch, 1}});
  // a step of 20 sequences
  std::vector<Seq> many;
  for (int i = 0; i < 20; i++) many.push_back(open(3 * i + 1));
  {
    std::vector<std::pair<Seq*, int>> w;
    for (int i = 0; i < 20; i++) w.push_back({&many[i], 2 + 7 * i});
    pass("prefill of 20", w);
    for (auto& [s, n] : w) n = 1;
    pass("step of 20", w);
    pass("step of 20", w);
  }
  for (Seq& q : many) m.free_slot(q.slot);
  // the prefix cache: a sequence that goes on from a saved prefix gives the bits of the one it was saved from
  bool same = true;
  if (m.prefix_enabled()) {
    for (int n : {64, 100}) {
      Seq p = open(7);
      pass("prefix", {{&p, n}});
      const std::vector<int> pre(ids.begin() + 7, ids.begin() + 7 + n), whole(ids.begin() + 7, ids.begin() + 7 + n + 40);
      m.prefix_save(p.slot, pre);
      const Model::PrefixHit h = m.prefix_lookup(whole);
      if (h.n != n) FAIL("prefix of %d tokens: found %d", n, h.n);
      Seq r = open(7);
      m.prefix_restore(r.slot, h.entry);
      r.len = n;
      const auto l0 = pass("after a prefix", {{&p, 30}}), l1 = pass("after a prefix", {{&r, 30}});
      const auto d0 = pass("after a prefix", {{&p, 1}}), d1 = pass("after a prefix", {{&r, 1}});
      same &= l0 == l1 && d0 == d1;
      m.free_slot(p.slot);
      m.free_slot(r.slot);
    }
    printf("prefix cache: %s\n", same ? "same bits" : "DIFFERENT");
  }
  // a copy of a sequence goes on with its bits, whole pages shared and the last one its own (models that have none: windows, some recurrent ones); no dumps
  {
    Seq p = open(7);
    auto on = [&](Seq& q, int n) {
      Item it;
      it.slot = q.slot, it.logits = 2;
      it.tokens.assign(ids.begin() + q.off + q.len, ids.begin() + q.off + q.len + n);
      q.len += n;
      return m.forward({it});
    };
    on(p, 100);
    if (const int s = m.fork(p.slot); s >= 0) {
      Seq r{s, p.off, p.len};
      bool one = true;
      for (int n : {30, 1, 1, 70}) one &= on(p, n) == on(r, n);
      printf("forks: %s\n", one ? "same bits" : "DIFFERENT");
      same &= one;
      m.free_slot(s);
    }
    m.free_slot(p.slot);
  }
  // the last row's logits alone, as a server asks for them (Gemma's last layers then take that row only)
  last_only = true;
  {
    std::vector<Seq> q = {open(5), open(21), open(31), open(47)};
    pass("last row", {{&q[0], 200}});
    pass("last row", {{&q[1], 64}, {&q[2], 700}});
    pass("last row", {{&q[0], 1}, {&q[1], 1}, {&q[3], 90}, {&q[2], 33}});
    for (Seq& s : q) m.free_slot(s.slot);
  }
  FILE* f = fopen((dir + "/passes.json").c_str(), "w");
  if (!f) FAIL("cannot write to %s", dir.c_str());
  const std::string out = passes.dump();
  fwrite(out.data(), 1, out.size(), f);
  fclose(f);
  return same ? 0 : 1;
}

}  // namespace korat::llm
