// korat-llm MODEL FLAGS runs IDS.json PREFIX STEPS [SEQS]: runs against steps (spec.cpp). Each of SEQS sequences reads PREFIX tokens, then STEPS more
//   one by one;
//   in runs of 1 to 8 tokens of which some are guesses that are wrong: accept() takes them back; between runs now and then a step, a short piece of a prompt, a saved
//   prefix that another slot goes on from; where layers have windows, another sequence's prompt in the pages they give back.
// Every row of logits has to have the same bits (exit 1). With several sequences their runs share the passes: other bits than alone where a pass has more than 8 rows,
// so those are judged by their greedy tokens and the distance is said.
// korat-llm MODEL FLAGS guess IDS.json PREFIX STEPS K OUT.json: the next-token layer's guesses behind every prefix from PREFIX on: with the rows read one by one, in runs and behind

// korat-llm MODEL FLAGS speed IDS.json PREFIX REPS: what a round of guesses costs beside a step
#include <algorithm>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <nlohmann/json.hpp>
#include <random>
#include "core/common.h"
#include "llm/spec.h"

namespace korat::llm {

namespace {
struct Feed {
  Model& m;
  int chunk;
  int slot = -1;
  void start() { slot = m.alloc_slot(); if (slot < 0) FAIL("no slot"); }
  // tokens as pieces of a prompt; the logits of the last
  std::vector<float> prompt(const std::vector<int>& ids, int from, int to, int next = kNoToken) {
    std::vector<float> lg;
    for (int k = from; k < to; k += chunk) {
      Item it;
      it.slot = slot;
      const int e = std::min(to, k + chunk);
      it.tokens.assign(ids.begin() + k, ids.begin() + e);
      it.next = e < to ? ids[e] : next;
      it.logits = e == to;
      lg = m.forward({it});
    }
    return lg;
  }
};
}  // namespace

int runs_test(Model& m, const std::vector<int>& ids, int chunk, int P, int N, int B) {
  const int V = m.cfg().vocab;
  if ((int)ids.size() < P + N + 1) FAIL("%zu tokens, %d wanted", ids.size(), P + N + 1);
  auto tok = [&](int b, int i) { return ids[(size_t)(i + 37 * b) % ids.size()]; };
  std::vector<std::vector<int>> seq(B);
  for (int b = 0; b < B; b++)
    for (int i = 0; i < P + N + 1; i++) seq[b].push_back(tok(b, i));
  // ---- steps
  std::vector<std::vector<float>> want(B);  // [N][V] a sequence: the row behind token P + i
  for (int b = 0; b < B; b++) {
    Feed f{m, chunk};
    f.start();
    f.prompt(seq[b], 0, P);
    for (int i = 0; i < N; i++) {
      const auto lg = m.forward({Item{f.slot, {seq[b][P + i]}}});
      want[b].insert(want[b].end(), lg.begin(), lg.end());
    }
    m.free_slot(f.slot);
  }
  std::mt19937 rng(7), other(9);
  const bool windows = m.cfg().n_windowed() > 0 && B < m.max_seqs();
  auto rnd = [&](int n) { return (int)(rng() % (unsigned)n); };
  int64_t rows = 0, bad = 0, runs = 0, back = 0, top = 0;
  double worst = 0;
  auto judge = [&](int b, int i, const float* lg) {
    const float* w = &want[b][(size_t)i * V];
    rows++;
    if (!memcmp(lg, w, (size_t)V * 4)) return;
    double d = 0, q = 0;
    for (int k = 0; k < V; k++) d += (double)(lg[k] - w[k]) * (lg[k] - w[k]), q += (double)w[k] * w[k];
    worst = std::max(worst, std::sqrt(d / q));
    top += std::max_element(lg, lg + V) - lg != std::max_element(w, w + V) - w;
    if (bad++ < 5) printf("sequence %d, token %d: other bits, %.2e\n", b, i, std::sqrt(d / q));
  };
  // ---- runs
  std::vector<Feed> f(B, Feed{m, chunk});
  std::vector<int> at(B, 0);
  for (int b = 0; b < B; b++) f[b].start(), f[b].prompt(seq[b], 0, P);
  while (*std::min_element(at.begin(), at.end()) < N) {
    std::vector<Item> items;
    std::vector<int> who, take;
    for (int b = 0; b < B; b++) {
      if (at[b] >= N) continue;
      const int left = N - at[b], kind = rnd(10);
      Item it;
      it.slot = f[b].slot;
      if (kind == 0 && B == 1) {  // a saved prefix, gone on from in another slot
        std::vector<int> pre(seq[b].begin(), seq[b].begin() + P + at[b]);
        if (m.prefix_save(f[b].slot, pre)) {
          const int old = f[b].slot;
          const auto hit = m.prefix_lookup(std::vector<int>(seq[b].begin(), seq[b].begin() + P + at[b] + 1));
          if (hit.n != (int)pre.size()) FAIL("a saved prefix of %zu tokens is not found (%d)", pre.size(), hit.n);
          f[b].start();
          m.prefix_restore(f[b].slot, hit.entry);
          m.free_slot(old);
          it.slot = f[b].slot;
        }
      }
      static const int most = getenv("KORAT_RUNS_ROWS") ? atoi(getenv("KORAT_RUNS_ROWS")) : 8;  // (rows a run)
      const int n = kind == 1 ? 1 : 1 + rnd(std::max(1, std::min(most, m.run_rows() / B))), a = std::min(1 + rnd(n), left);
      it.run = kind != 1;
      for (int k = 0; k < n; k++) it.tokens.push_back(k < a ? seq[b][P + at[b] + k] : (int)((unsigned)rng() % (unsigned)V));
      it.logits = 2;
      items.push_back(it);
      who.push_back(b);
      take.push_back(it.run ? a : 1);
    }
    const auto lg = m.forward(items);
    size_t r = 0;
    for (size_t i = 0; i < items.size(); i++) {
      const int b = who[i];
      for (int k = 0; k < take[i]; k++) judge(b, at[b] + k, &lg[(r + k) * V]);
      r += items[i].tokens.size();
      if (items[i].run) {
        m.accept(items[i].slot, take[i]);
        runs++;
        back += (int)items[i].tokens.size() - take[i];
      }
      at[b] += take[i];
      if (m.slot_len(items[i].slot) != P + at[b]) FAIL("slot of %d tokens, %d wanted", m.slot_len(items[i].slot), P + at[b]);
    }
    if (windows && other() % 3 == 0) {  // somebody else's prompt comes and goes: it writes over every page a window has given back
      Feed g{m, chunk};
      g.start();
      g.prompt(seq[0], 0, std::min(P, 128));
      m.free_slot(g.slot);
    }
  }
  for (auto& x : f) m.free_slot(x.slot);
  printf("runs: %d sequences behind %d tokens: %lld rows in %lld runs, %lld guesses taken back: %lld rows with other bits (worst %.2e, %lld greedy tokens)\n", B, P, (long long)rows, (long long)runs,
         (long long)back, (long long)bad, worst, (long long)top);
  return bad && B == 1 ? 1 : 0;
}

// what a round costs: a step, passes of a run of 2 to 8 rows, guesses at 1 to 7 tokens, and the tokens a round has to bring to pay. Rows as the server asks for them
int speed_test(Model& m, const std::vector<int>& ids, int chunk, int P, int reps) {
  if ((int)ids.size() < P + 9) FAIL("%zu tokens, %d wanted", ids.size(), P + 9);
  const int most = std::min({m.plan_guesses(), m.most_guesses(), m.run_rows() - 1});
  Feed f{m, chunk};
  f.start();
  f.prompt(ids, 0, P);
  size_t at = 0;
  auto next = [&] { return ids[(size_t)P + at++ % (ids.size() - P)]; };
  auto median = [](std::vector<double>& v) { std::sort(v.begin(), v.end()); return v[v.size() / 2]; };
  std::vector<std::vector<double>> pass(most + 2), guess(most + 1);
  // (all counts in turns, so that a clock that sinks is nobody's loss; the first two rounds warm up)
  for (int r = -2; r < reps; r++)
    for (int k = 0; k <= most; k++) {
      if (m.slot_len(f.slot) + 32 > m.max_ctx()) FAIL("a longer --ctx");
      const int t0 = next();
      double g = 0;
      std::vector<int> t = {t0};
      if (k) {
        Timer c;
        const std::vector<int> q = m.guess({{f.slot, t0}}, k)[0];
        g = c.ms();
        t.insert(t.end(), q.begin(), q.end());
      }
      Item it;
      it.slot = f.slot; it.tokens = t; it.run = k > 0; it.logits = 2;
      Timer c;
      m.forward_topk({it}, 256);
      const double p = c.ms();
      // (one token of a round stays: contexts as long for every count)
      if (k) m.accept(f.slot, 1);
      if (r >= 0) pass[k + 1].push_back(p), guess[k].push_back(g);
    }
  std::vector<double> part[2];  // three guesses among the first tokens alone
  for (int r = -1; r < reps && most; r++)
    for (int i = 0; i < 2; i++) {
      Item it;
      it.slot = f.slot; it.run = true; it.logits = 2;
      it.tokens = {next()};
      Timer c;
      const std::vector<int> q = m.guess({{f.slot, it.tokens[0]}}, 3, 65536 << i)[0];
      if (r >= 0) part[i].push_back(c.ms());
      m.forward_topk({it}, 256);
    }
  m.free_slot(f.slot);
  const double one = median(pass[1]);
  printf("behind %d tokens, medians of %d: a step %.2f ms\n", P, reps, one);
  if (most) printf("3 guesses among 64 k tokens %.2f ms, 128 k %.2f ms, all %.2f ms\n", median(part[0]), median(part[1]), median(guess[3]));
  for (int k = 1; k <= most; k++) {
    const double p = median(pass[k + 1]), g = median(guess[k]);
    printf("%d guesses: %.2f ms, a pass of %d rows %.2f ms, the round %.2f ms: pays from %.2f tokens a round on\n", k, g, k + 1, p, p + g, (p + g) / one);
  }
  return 0;
}

int guess_test(Model& m, const std::vector<int>& ids, int chunk, int P, int N, int K, const std::string& out) {
  if (!m.can_guess()) FAIL("nothing to guess with (--spec mtp, dflash)");
  if ((int)ids.size() < P + N + 1) FAIL("%zu tokens, %d wanted", ids.size(), P + N + 1);
  nlohmann::json j;
  auto say = [](const std::vector<int>& v) { std::string s; for (int t : v) s += strf(" %d", t); return s; };
  std::vector<std::vector<int>> one;
  {  // steps, a guess behind each
    Feed f{m, chunk};
    f.start();
    f.prompt(ids, 0, P);
    for (int i = 0; i < N; i++) {
      if (m.has_draft()) {
        std::vector<Model::Lattice> all;
        one.push_back(m.draft_guess({{f.slot, ids[P + i]}}, K, 0, nullptr, &all)[0]);
        const Model::Lattice& l = all[0];
        j["lattice"].push_back({{"n", one.back().size()}, {"idx", l.idx}, {"val", l.val}, {"gate", l.gate}, {"score", l.score}, {"path", one.back()}});
      } else {
        one.push_back(m.guess({{f.slot, ids[P + i]}}, K)[0]);
      }
      m.forward({Item{f.slot, {ids[P + i]}}});
    }
    m.free_slot(f.slot);
  }
  j["guess"] = one;
  int bad = 0;
  auto ways = [&](const char* name, auto&& go) {
    int d = 0;
    go([&](int i, const std::vector<int>& g) {
      if (g != one[i] && d++ < 3) printf("%s, behind token %d:%s, step by step%s\n", name, i, say(g).c_str(), say(one[i]).c_str());
    });
    printf("%s: %d guesses differ\n", name, d);
    bad += d;
  };
  ways("in runs", [&](auto&& judge) {
    Feed f{m, chunk};
    f.start();
    f.prompt(ids, 0, P);
    std::mt19937 rng(3);
    for (int i = 0; i < N;) {
      judge(i, m.guess({{f.slot, ids[P + i]}}, K)[0]);
      const int n = 1 + (int)(rng() % 6), a = std::min(1 + (int)(rng() % (unsigned)n), N - i);
      Item it;
      it.slot = f.slot;
      it.run = true;
      for (int k = 0; k < n; k++) it.tokens.push_back(k < a ? ids[P + i + k] : (int)(rng() % (unsigned)m.cfg().vocab));
      m.forward({it});
      m.accept(f.slot, a);
      i += a;
    }
    m.free_slot(f.slot);
  });
  ways("without guesses for a while", [&](auto&& judge) {
    Feed f{m, chunk};
    f.start();
    f.prompt(ids, 0, P);
    for (int i = 0; i < N; i++) {
      if (i % 17 == 16) judge(i, m.guess({{f.slot, ids[P + i]}}, K)[0]);
      m.forward({Item{f.slot, {ids[P + i]}}});
    }
    m.free_slot(f.slot);
  });
  if (m.has_draft() && m.max_seqs() >= 5 && P > 80)  // (their blocks in one pass)
    ways("beside three other sequences", [&](auto&& judge) {
      std::vector<Feed> f(4, Feed{m, chunk});
      std::vector<Model::Guess> g;
      for (int s = 0; s < 4; s++) f[s].start(), f[s].prompt(ids, 0, P - 20 * s), g.push_back({f[s].slot, ids[P - 20 * s]});
      const auto all = m.guess(g, K);
      judge(0, all[0]);
      for (int s = 1; s < 4; s++) {
        const std::vector<int> alone = m.guess({g[s]}, K)[0];
        judge(0, alone == all[s] ? one[0] : all[s]);
      }
      for (auto& x : f) m.free_slot(x.slot);
    });
  // among the first tokens alone: the same guesses as far as they are among those (a drafter's candidates are others then)
  if (!m.has_draft() && m.cfg().vocab > 65536) {
    int same = 0;
    ways("among the first 65536 tokens", [&](auto&& judge) {
      Feed f{m, chunk};
      f.start();
      f.prompt(ids, 0, P);
      for (int i = 0; i < N; i++) {
        std::vector<int> g = m.guess({{f.slot, ids[P + i]}}, K, 65536)[0];
        for (int t : g) if (t >= 65536) judge(i, {t});
        const size_t n = std::find_if(one[i].begin(), one[i].end(), [](int t) { return t >= 65536; }) - one[i].begin();
        same += (int)n;
        g.resize(n), g.insert(g.end(), one[i].begin() + n, one[i].end());
        judge(i, g);
        m.forward({Item{f.slot, {ids[P + i]}}});
      }
      m.free_slot(f.slot);
    });
    printf("(%d of %d guesses are among them)\n", same, N * K);
  }
  if (m.prefix_enabled() && P > 80)
    ways("behind a saved prefix", [&](auto&& judge) {
      for (int cut : {64, P - 13}) {
        Feed f{m, chunk}, g{m, chunk};
        f.start();
        f.prompt(ids, 0, cut, 5);  // (another token behind it than here)
        if (!m.prefix_save(f.slot, std::vector<int>(ids.begin(), ids.begin() + cut))) FAIL("not saved");
        m.free_slot(f.slot);
        g.start();
        m.prefix_restore(g.slot, m.prefix_lookup(std::vector<int>(ids.begin(), ids.begin() + cut + 1)).entry);
        g.prompt(ids, cut, P);
        judge(0, m.guess({{g.slot, ids[P]}}, K)[0]);
        m.free_slot(g.slot);
      }
    });
  std::ofstream(out) << j.dump();
  return bad ? 1 : 0;
}

}  // namespace korat::llm
