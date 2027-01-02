// The loop that speaks: Speaker (drama.h).
#include <algorithm>
#include <cstring>
#include "core/common.h"
#include "llm/drama.h"

namespace korat::llm {

namespace {
constexpr int kPass = 2048;     // rows of a pass, prompts' and steps' together
constexpr int kBeside = 512;    // ... of prompts while others speak
uint64_t mix(uint64_t h, const int* row) {
  for (int i = 1; i < kRow; i++) h = (h ^ (uint64_t)(unsigned)row[i]) * 0x100000001b3ull;
  return h ^ h >> 29;
}
}  // namespace

struct Speaker::Live {
  int k = 0, take = 0, slot = -1;
  std::vector<int> want;            // the rows of the take's prompt, then its frames: [n][kRow]
  std::vector<int> tokens;          // of the rows the sequence holds
  std::vector<uint64_t> key;
  std::vector<int> keeps;           // rows behind which the state is to be kept
  int room = 0;                     // rows it may come to
  int prompt = 0;                   // rows of the take's prompt
  std::mt19937_64 rng;
  int rows() const { return (int)(want.size() / kRow); }
  int have() const { return (int)tokens.size(); }
};

// the prompt of the live one's take: on with the sequence where it begins like it, else a new one from the longest saved beginning
void Speaker::begin(Live& a, const std::vector<Speech>& q, const std::vector<Said>& said) {
  const Take& t = q[a.k].takes[a.take];
  std::vector<int> rows, keeps;
  for (const Part& p : t.prompt) {
    const std::vector<int>* c = p.take >= 0 ? &said.at(p.take).codes : p.codes.get();
    if (p.take >= a.take) FAIL("take %d reads take %d", a.take, p.take);
    if (c) {
      const int T = (int)(c->size() / kBooks), to = p.to < 0 ? T : p.to;
      if (p.from < 0 || p.from > to || to > T) FAIL("frames %d to %d of %d", p.from, to, T);
      for (int f = p.from; f < to; f++) {
        const int* const r = &(*c)[(size_t)f * kBooks];
        rows.push_back(m_.frame_token(r[0]));
        rows.insert(rows.end(), r, r + kBooks);
      }
    } else {
      for (int x : p.tokens) {
        rows.push_back(x);
        rows.insert(rows.end(), kBooks, 0);
      }
    }
    if (p.keep) keeps.push_back((int)(rows.size() / kRow));
  }
  const int n = (int)(rows.size() / kRow), h = a.have();
  if (n < 2) FAIL("a prompt of %d rows", n);
  if (n + t.most > m_.max_ctx()) FAIL("a prompt of %d rows and %d frames are more than the %d a sequence may have", n, t.most, m_.max_ctx());
  a.prompt = n;
  a.keeps = std::move(keeps);
  a.room = n + t.most;
  if (a.slot >= 0 && h && h < n && !memcmp(rows.data(), a.want.data(), (size_t)h * kRow * 4)) {
    a.want = std::move(rows);
    stats.kept += h;
    return;
  }
  a.want = std::move(rows);
  if (a.slot >= 0) m_.free_slot(a.slot);
  a.slot = m_.alloc_slot();
  if (a.slot < 0) FAIL("no place for another sequence");
  a.tokens.clear();
  a.key.clear();
  std::vector<int> tok(n);
  std::vector<uint64_t> key(n);
  uint64_t x = 0xcbf29ce484222325ull;
  for (int i = 0; i < n; i++) tok[i] = a.want[(size_t)i * kRow], key[i] = x = mix(x, &a.want[(size_t)i * kRow]);
  const Model::PrefixHit hit = m_.prefix_lookup(tok, key);
  if (hit.entry < 0) return;
  m_.make_room(a.slot, hit.n);
  m_.prefix_restore(a.slot, hit.entry);
  a.tokens.assign(tok.begin(), tok.begin() + hit.n);
  a.key.assign(key.begin(), key.begin() + hit.n);
  stats.kept += hit.n;
}

std::vector<std::vector<Said>> Speaker::run(const std::vector<Speech>& q, int side, const More& more) {
  stats = Stats();
  std::vector<std::vector<Said>> said(q.size());
  for (size_t k = 0; k < q.size(); k++) {
    if (q[k].takes.empty()) FAIL("a speech without a take");
    said[k].resize(q[k].takes.size());
  }
  side = std::max(1, std::min({side, (int)q.size(), m_.max_seqs()}));
  const int64_t all = m_.total_pages() * m_.page_size();
  auto need = [&](const Speech& s) {  // rows its longest take may come to: known once the ones before it are
    int64_t n = 0;
    for (const Take& t : s.takes) {
      int64_t r = t.most;
      for (const Part& p : t.prompt)
        r += p.take >= 0 ? s.takes[p.take].most : p.codes ? (p.to < 0 ? (int64_t)p.codes->size() / kBooks : p.to) - p.from : (int64_t)p.tokens.size();
      n = std::max(n, r);
    }
    return std::min<int64_t>(n, m_.max_ctx());
  };
  std::vector<Live> live;
  struct Slots {  // whatever happens, the sequences go
    Model& m;
    std::vector<Live>& l;
    ~Slots() {
      for (Live& a : l)
        if (a.slot >= 0) m.free_slot(a.slot);
    }
  } slots{m_, live};
  size_t next = 0;
  bool on = true;
  while (on && (next < q.size() || !live.empty())) {
    int64_t held = 0;
    for (const Live& a : live) held += need(q[a.k]);
    while (next < q.size() && (int)live.size() < side) {
      const int64_t r = need(q[next]);
      if (!live.empty() && held + r > all) break;
      held += r;
      Live a;
      a.k = (int)next++;
      a.rng.seed(q[a.k].seed);
      live.push_back(std::move(a));
      begin(live.back(), q, said[live.back().k]);
    }
    // ---- a pass: a row of each that speaks, and prompts as far as there is room
    Timer t;
    std::vector<FrameItem> items;
    std::vector<int> who, count;
    int M = 0, steps = 0;
    for (const Live& a : live) steps += a.rows() - a.have() == 1;
    const int most = steps ? kBeside + steps : kPass;
    for (int turn = 0; turn < 2; turn++)
      for (int i = 0; i < (int)live.size(); i++) {
        Live& a = live[i];
        const int left = a.rows() - a.have();
        if ((left == 1) != (turn == 0)) continue;
        int n = std::min(left, most - M);
        for (int k : a.keeps)
          if (k > a.have()) n = std::min(n, k - a.have());
        if (n < 1) continue;
        FrameItem f;
        f.slot = a.slot;
        const int* const r = &a.want[(size_t)a.have() * kRow];
        f.rows.assign(r, r + (size_t)n * kRow);
        if (n < left) {
          f.next.assign(r + (size_t)n * kRow, r + (size_t)(n + 1) * kRow);
        } else {
          f.way = &q[a.k].way;
          f.lines = q[a.k].takes[a.take].lines > 1;
          for (int j = 0; j < kern::kWindow; j++) {
            const int at = a.rows() - kern::kWindow + j;
            f.window[j] = at < 0 ? -1 : m_.frame_column(a.want[(size_t)at * kRow]);
          }
          for (float& u : f.u) u = (float)(a.rng() >> 40) * 0x1p-24f;
        }
        m_.make_room(a.slot, n);
        items.push_back(std::move(f));
        who.push_back(i);
        count.push_back(n);
        M += n;
      }
    const std::vector<int> got = m_.forward_frames(items);
    stats.passes++;
    const bool step = M == steps;
    (step ? stats.frames_ms : stats.prompt_ms) += t.ms();
    if (!step) stats.rows += M - steps;
    std::vector<char> gone(live.size(), 0);
    for (size_t j = 0; j < items.size() && on; j++) {
      Live& a = live[who[j]];
      uint64_t x = a.key.empty() ? 0xcbf29ce484222325ull : a.key.back();
      for (int r = 0; r < count[j]; r++) {
        const int* const w = &a.want[(size_t)a.have() * kRow];
        a.tokens.push_back(w[0]);
        a.key.push_back(x = mix(x, w));
      }
      if (std::find(a.keeps.begin(), a.keeps.end(), a.have()) != a.keeps.end()) m_.prefix_save(a.slot, a.tokens, a.key.back());
      if (!items[j].next.empty()) continue;
      const int* const g = &got[j * kRow];
      const Take& tk = q[a.k].takes[a.take];
      Said& s = said[a.k][a.take];
      const int col = m_.frame_column(g[0]);
      bool end = col == m_.frame_column(m_.cfg().frames.end);
      if (!end && g[0] == m_.cfg().frames.line) {
        if ((int)s.ends.size() + 1 >= tk.lines) end = true;  // (a mark behind the last line)
        else s.ends.push_back(s.frames());
      } else if (!end) {
        s.codes.insert(s.codes.end(), g + 1, g + kRow);
        stats.frames++;
        on = more(a.k, a.take, g + 1);
        if (s.frames() >= tk.most) end = s.cut = true;
      }
      if (!end) {
        a.want.push_back(g[0]);
        if (g[0] == m_.cfg().frames.line) a.want.insert(a.want.end(), kBooks, 0);
        else a.want.insert(a.want.end(), g + 1, g + kRow);
        continue;
      }
      on = on && more(a.k, a.take, nullptr);
      if (!on) break;
      if (++a.take < (int)q[a.k].takes.size()) begin(a, q, said[a.k]);
      else gone[who[j]] = 1;
    }
    for (int i = (int)live.size() - 1; i >= 0; i--)
      if (gone[i]) {
        m_.free_slot(live[i].slot);
        live.erase(live.begin() + i);
      }
  }
  return said;
}

}  // namespace korat::llm
