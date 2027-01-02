// `korat-llm MODEL drafts IDS.json OUT PLACE ..`: the next-token layer's three guesses behind so many ids and the one after them, with the sequence made in four ways: one pass, chunks,
// steps, and windows of drafted tokens of which some are taken back. A line each: place, way, guesses, and how far the logits of the place's last token are from the first way's.

#include <cmath>
#include <cstring>
#include <fstream>
#include <nlohmann/json.hpp>
#include "core/common.h"
#include "llm/chonk.h"
#include "llm/stages.h"

namespace korat::llm {

// `korat-llm chonk-names PARAMS.json ADAPTERS.json`: what the modules of adapters change here. ADAPTERS: {adapter: {module: rows of its B}}; a line of JSON for each adapter,
// {module: [[the engine's module, rows], ..]}, "refused" and why
int chonk_names(const std::string& params, const std::string& adapters) {
  using json = nlohmann::json;
  const Config c = load_config(params);
  const json all = json::parse(std::ifstream(adapters));
  for (auto& [name, mods] : all.items()) {
    std::vector<std::string> v;
    for (auto& [m, rows] : mods.items()) v.push_back(m);
    const bool nemo = chonk_lora_nemo(c, v), gg = name.size() > 5 && !name.compare(name.size() - 5, 5, ".gguf");
    json out = json::object(), to = json::object();
    for (auto& [m, rows] : mods.items()) {
      json l = json::array();
      try {
        for (const ChonkLora& x : chonk_lora(c, m, nemo, gg, false)) {
          if (x.total && x.total != rows.get<int64_t>()) FAIL("%lld rows, not %lld", (long long)rows.get<int64_t>(), (long long)x.total);
          l.push_back({x.module, x.rows.empty() ? rows.get<int64_t>() : (int64_t)x.rows.size()});
        }
      } catch (const std::exception& e) {
        l = {{"refused", e.what()}};
      }
      to[m] = l;
    }
    out["adapter"] = name; out["nemo"] = nemo; out["to"] = to;
    printf("%s\n", out.dump().c_str());
  }
  return 0;
}

int chonk_drafts(Model& m, const std::vector<int>& all, const std::string& out, const std::vector<int>& places) {
  if (!m.has_mtp() || m.most_run() != 4) FAIL("drafts: the model has no next-token layer for three tokens");
  FILE* f = fopen(out.c_str(), "w");
  if (!f) FAIL("cannot write %s", out.c_str());
  FILE* fl = fopen((out + ".f32").c_str(), "wb");  // (the logits behind the guesses: [line][3][vocabulary])
  if (!fl) FAIL("cannot write %s.f32", out.c_str());
  const int V = m.cfg().vocab;
  double worst = 0;
  int nth = 0;
  for (int n : places) {
    // (every place has a beginning of its own: with one for all, a router that rounding tips over in an early row would be seen in every one of them)
    const std::vector<int> ids(all.begin() + std::min<size_t>(all.size(), 71 * nth++), all.end());
    if (n + 1 >= (int)ids.size()) FAIL("%zu ids are too few", all.size());
    std::vector<float> first;
    for (const char* way : {"prompt", "chunks", "steps", "windows"}) {
      const int s = m.alloc_slot();
      std::vector<float> lg;
      auto run = [&](int from, int k, bool keep, int stand) {
        Item it;
        it.slot = s;
        it.tokens.assign(ids.begin() + from, ids.begin() + from + k);
        for (int i = stand; keep && i < k; i++) it.tokens[i] = (it.tokens[i] * 7 + 11) % V;  // (what will not stand is something else)
        it.logits = keep ? 2 : 1;
        it.run = keep;
        lg = m.forward({it});
        if (!keep) return;
        m.accept(s, stand);
        if (stand < k) lg.assign(lg.begin() + (size_t)(stand - 1) * V, lg.begin() + (size_t)stand * V);
        else lg.erase(lg.begin(), lg.end() - V);
        const int at = from + stand;
        if (at < n && at % 3) m.guess({{s, ids[at]}}, 3);  // (now and then nobody asks: the next pass has to see to the rows)
      };
      int tail = 1;
      if (!strcmp(way, "prompt")) run(0, n, false, 0);
      else if (!strcmp(way, "chunks")) for (int i = 0; i < n; i += 100) run(i, std::min(100, n - i), false, 0);
      else {
        int at = std::max(1, n - 20);
        run(0, at, false, 0);
        if (!strcmp(way, "steps")) for (; at < n; at++) run(at, 1, false, 0);
        else for (int k = 0; at < n; k++) {
          tail = std::min(1 + k * 5 % 4, n - at);  // (1, 2, 3, 4 of the four stand)
          run(at, 4, true, tail);
          at += tail;
        }
      }
      std::vector<float> gl;
      m.guess_logits = &gl;
      const auto d = m.guess({{s, ids[n]}}, 3);
      m.guess_logits = nullptr;
      fwrite(gl.data(), 4, gl.size(), fl);
      double e = 0, q = 0;
      if (first.empty()) first = lg;
      for (int i = 0; i < V; i++) e += (double)(lg[i] - first[i]) * (lg[i] - first[i]), q += (double)first[i] * first[i];
      worst = std::max(worst, std::sqrt(e / q));
      fprintf(f, "%d %s %d %d %d %.2e\n", n, way, d[0][0], d[0][1], d[0][2], std::sqrt(e / q));
      m.free_slot(s);
    }
  }
  fclose(f);
  fclose(fl);
  LOGI("drafts: %zu places, four ways each; the farthest logits %.2e of the first way's", places.size(), worst);
  return 0;
}

}  // namespace korat::llm
