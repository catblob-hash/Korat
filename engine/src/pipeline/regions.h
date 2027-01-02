// Prompts for parts of a picture: a job's
//   "regions": {"mode": "attention" (Anima: the model asks every prompt in each block's cross attention and mixes their answers by place: one pass; laksjdjf's Attention Couple, as
//                       ComfyUI-ppm has it for Anima) | "prediction" (a pass a prompt, their predictions mixed: ComfyUI's Conditioning (Set Mask)),
//               "base": 0.5 (what the job's own prompt counts where a region lies; where none does it is alone),
//               "list": [{"cond": as the job's, "box": [x, y, w, h] in parts of the picture | "mask": {path, w, h: bytes, a token each}, "strength": 1, "feather": 0 (of a box, in parts of the
//                         picture's shorter side), "start": 0, "end": 1 (of the steps)}]}
// At a place the weights are each one's strength there over their sum: regions that overlap share it.
#pragma once
#include <functional>
#include <map>
#include "pipeline/engine_util.h"

namespace korat {

struct Regions {
  struct One { json cond; std::vector<float> m; float from = 0.f, to = 1.f; };
  std::vector<One> all;
  float base = 0.5f;
  bool attention = false;
  explicit operator bool() const { return !all.empty(); }

  static Regions of(const json& job, int lh, int lw, bool attends) {
    Regions r;
    if (!job.contains("regions") || !job["regions"].is_object()) return r;
    const json& J = job["regions"];
    r.base = J.value("base", 0.5f);
    const std::string mode = J.value("mode", attends ? "attention" : "prediction");
    if (mode != "attention" && mode != "prediction") FAIL("regions: the mode is attention or prediction, not %s", mode.c_str());
    r.attention = mode == "attention";
    if (r.attention && !attends) FAIL("regions: this model has no cross attention to share out: mode prediction");
    if (!(r.base >= 0.f && r.base <= 16.f)) FAIL("regions: the base prompt's strength lies in 0 .. 16");
    for (auto& c : J.value("list", json::array())) {
      One o;
      o.cond = c.at("cond");
      const float s = c.value("strength", 1.f);
      o.from = c.value("start", 0.f); o.to = c.value("end", 1.f);
      if (!(s >= 0.f && s <= 16.f) || !(o.from >= 0.f) || !(o.to <= 1.f)) FAIL("regions: a strength lies in 0 .. 16, start and end in 0 .. 1");
      if (s == 0.f || o.from >= o.to) continue;
      if (c.contains("mask") && c["mask"].is_object()) {
        o.m = load_token_mask(c["mask"], lw, lh);
      } else {
        const auto b = c.at("box").get<std::vector<float>>();
        if (b.size() != 4 || !(b[2] > 0.f) || !(b[3] > 0.f)) FAIL("regions: a box is [x, y, width, height] in parts of the picture");
        const float f = std::max(0.f, c.value("feather", 0.f)) * std::min(lh, lw);
        // a token's share of the box; feathered: the smoothed distance to its sides
        auto side = [&](int i, int n, float a, float w) {
          const float lo = a * n, hi = (a + w) * n, in = std::max(0.f, std::min(hi, i + 1.f) - std::max(lo, (float)i));
          if (!(f > 0.f)) return in;
          auto ramp = [&](float d, bool edge) { const float t = edge ? 1.f : std::min(1.f, std::max(0.f, d / f)); return t * t * (3.f - 2.f * t); };
          return in * ramp(i + 0.5f - lo, lo <= 0.f) * ramp(hi - i - 0.5f, hi >= (float)n);
        };
        o.m.resize((size_t)lh * lw);
        for (int y = 0; y < lh; y++)
          for (int x = 0; x < lw; x++) o.m[(size_t)y * lw + x] = side(y, lh, b[1], b[3]) * side(x, lw, b[0], b[2]);
      }
      for (float& v : o.m) v *= s;
      r.all.push_back(std::move(o));
    }
    if (r.all.size() > 15) FAIL("regions: %zu of them, at most 15", r.all.size());
    return r;
  }
  // which of them take part at a share of the steps done (bits)
  uint32_t at(float done) const {
    uint32_t b = 0;
    for (size_t i = 0; i < all.size(); i++) if (done >= all[i].from - 1e-6f && done < all[i].to - 1e-6f) b |= 1u << i;
    return b;
  }
  // [1 + regions taking part][T]: the job's own prompt first; sums of 1
  std::vector<float> weights(uint32_t on, size_t T) const {
    std::vector<const One*> r;
    for (size_t i = 0; i < all.size(); i++) if (on >> i & 1) r.push_back(&all[i]);
    std::vector<float> w((1 + r.size()) * T);
    for (size_t t = 0; t < T; t++) {
      float s = 0.f;
      for (auto* o : r) s += o->m[t];
      const float b = s > 0.f ? base : 1.f;
      w[t] = b / (b + s);
      for (size_t i = 0; i < r.size(); i++) w[(i + 1) * T + t] = r[i]->m[t] / (b + s);
    }
    return w;
  }
};

inline bool region_key(const std::vector<std::string>& keys, const std::string& k) { return std::find(keys.begin(), keys.end(), k) != keys.end(); }

// v[0] = the predictions v[r] (T tokens of C numbers) mixed by weights as above
inline void mix_predictions(std::vector<std::vector<float>>& v, const std::vector<float>& w, size_t T) {
  const size_t C = v[0].size() / T;
  for (size_t t = 0; t < T; t++)
    for (size_t c = 0; c < C; c++) {
      float s = w[t] * v[0][t * C + c];
      for (size_t r = 1; r < v.size(); r++)
        if (const float k = w[r * T + t]; k != 0.f) s += k * v[r][t * C + c];
      v[0][t * C + c] = s;
    }
}

// Mode prediction: behind the job's own pass one for each region that takes part at this step, then their predictions mixed into the job's own (before its guidance).
// Item: a model's (x, v_out, c, cache); C: numbers a token; dress: what else than its conditioning an item has of a region's (i)
template <class Item, class CondT>
struct RegionPasses {
  const Regions& regions;
  const std::vector<float>& sigmas;
  size_t T, C;
  std::vector<std::shared_ptr<CondT>> c;
  std::vector<int> rows;                                 // of each region's pass
  std::function<void(Item&, size_t i)> dress;
  std::map<uint32_t, std::vector<float>> w;
  uint32_t on = 0;
  std::vector<std::vector<float>> each;
  std::vector<std::unique_ptr<DBuf>> out;

  uint32_t taking_part(float sigma) const { return regions ? regions.at((float)AccelRun::step_of(sigmas, sigma) / (float)(sigmas.size() - 1)) : 0; }
  template <class Req>
  void add(Req& q, std::vector<Item>& items, const Item& own, float sigma) {
    on = regions.attention ? 0 : taking_part(sigma);
    each.resize(1);
    for (size_t i = 0; i < c.size(); i++) {
      if (!(on >> i & 1)) continue;
      if (out.size() < each.size()) out.push_back(std::make_unique<DBuf>(T * C * 4));
      Item p = own;
      if constexpr (requires { p.c; }) p.c = c[i].get();
      if (dress) dress(p, i);
      p.v_out = out[each.size() - 1]->template as<float>(); p.cache = nullptr;
      each.emplace_back();
      items.push_back(p); q.dv.push_back(p.v_out); q.rows += rows[i];
    }
    for (size_t i = 1; i < each.size(); i++) q.v.push_back(&each[i]);  // (they stay where they are from here on)
  }
  void mix(std::vector<float>& v) {
    if (!on) return;
    auto [it, fresh] = w.try_emplace(on);
    if (fresh) it->second = regions.weights(on, T);
    each[0] = std::move(v);
    mix_predictions(each, it->second, T);
    v = std::move(each[0]);
  }
};

}  // namespace korat
