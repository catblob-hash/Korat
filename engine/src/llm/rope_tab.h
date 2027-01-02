// The rows of cos and sin a pass reads, for models whose layers have two sets of positions (gemma.cpp).
#pragma once
#include <cmath>
#include <thread>
#include <unordered_map>
#include <vector>
#include "llm/model.h"

namespace korat::llm {

// ---------------- cos / sin of the positions, in fp64 as every other model's, kept by blocks of 64 positions ----------------
struct Model::RopeTab {
  static constexpr int B = 64;
  std::vector<float> f[2];  // inverse frequencies: the windowed layers', the others' (the pairs that turn)
  float ms[2] = {1.f, 1.f};
  std::unordered_map<int, std::vector<float>> have;  // block -> [B][pairs 0 + pairs 1][2]
  int pairs() const { return (int)(f[0].size() + f[1].size()); }
  const float* row(int pos) {
    std::vector<float>& v = have[pos / B];
    if (v.empty()) make(pos / B, v);
    return &v[(size_t)(pos % B) * pairs() * 2];
  }
  void make(int b, std::vector<float>& v) const {
    v.resize((size_t)B * pairs() * 2);
    float* o = v.data();
    for (int p = b * B; p < (b + 1) * B; p++)
      for (int k = 0; k < 2; k++)
        for (float w : f[k]) {
          const float ang = (float)p * w;
          *o++ = (float)std::cos((double)ang) * ms[k];
          *o++ = (float)std::sin((double)ang) * ms[k];
        }
  }
  void want(const std::vector<int>& pos, int pos0) {  // the blocks of a chunk side by side
    if (have.size() * B * pairs() * 8 > (size_t)256 << 20) have.clear();
    std::vector<std::pair<int, std::vector<float>*>> todo;
    for (int p : pos) {
      p += pos0;
      std::vector<float>& v = have[p / B];
      if (v.empty() && (todo.empty() || todo.back().first != p / B)) todo.push_back({p / B, &v});
    }
    if (todo.size() < 4) return;  // (row() makes them)
    std::vector<std::thread> th;
    for (int i = 0; i < 4; i++)
      th.emplace_back([&, i] {
        for (size_t k = i; k < todo.size(); k += 4)
          if (todo[k].second->empty()) make(todo[k].first, *todo[k].second);
      });
    for (auto& t : th) t.join();
  }
};

}  // namespace korat::llm
