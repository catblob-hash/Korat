// What a job adds to a DiT for a part of its schedule: ControlNets made of the DiT's own blocks (Z-Image and Qwen-Image 2.1: alibaba-pai's Fun
// ControlNets) and LoRAs. Job fields:
//   "controls": [{"path": the net's file, "image": the control picture | null, "init": the picture whose parts are kept | null, "mask": {path, w, h} raw
//                u8 a pixel of the output, from 128 on made anew | null, "strength": 1, "start": 0, "end": 1}], pictures {path, w, h} raw RGBA at the size of the output
//   "models": {"loras": [{"path", "strength", "start": 0, "end": 1}]}
// start, end: the part of the schedule it works in, 0 .. 1, as ComfyUI counts it: the noise a model of the job's time shift has at that place.
#pragma once
#include <algorithm>
#include <cmath>
#include <fstream>
#include <functional>
#include <optional>
#include <string>
#include <vector>
#include "pipeline/engine.h"
#include "models/lllite.h"
#include "pipeline/engine_util.h"

namespace korat {

RGBAImage load_rgba(const std::string& path, int w, int h);

struct Window {
  double start = 0, end = 1;
  bool whole() const { return start <= 0 && end >= 1; }
  // whether an evaluation at `sigma` lies in it; mu: the log of the time shift
  bool has(float sigma, double mu) const {
    auto at = [&](double p) {
      const double t = 1 - p, s = exp(mu);
      return t <= 0 ? 0.0 : s * t / (1 + (s - 1) * t);
    };
    return (start <= 0 || sigma <= at(start) + 1e-6) && (end >= 1 || sigma > at(end) + 1e-6);
  }
  static Window of(const json& j) {
    Window w{j.value("start", 0.0), j.value("end", 1.0)};
    if (!(w.start >= 0 && w.start <= 1 && w.end >= 0 && w.end <= 1)) FAIL("start and end lie in 0 .. 1");
    return w;
  }
};

// The LoRAs of a job (engine_util.h) and when each works. One that works in a part of the schedule runs as a branch whose strength a step sets. Kinds that are part of the weights
// (LoKr on 16-bit, DoRA, whole differences) come and go with the weights: where such a part begins or ends the model takes them in as when it loads, and they leave with the numbers they
// were put on: those come from the file again (norms and the like alone, in a moment; matrices with all of the model). Nothing is ever taken off a number again
struct TimedLoras : JobLoras {
  std::vector<Window> when;
  std::vector<bool> parts;  // of the weights, for a part of the schedule
  bool dynamic = false;
  bool swaps() const { return std::find(parts.begin(), parts.end(), true) != parts.end(); }  // the job has the model for itself then
  // what the model is loaded with at `sigma`; at its start, before the schedule is known
  std::vector<LoraSpec> specs_at(float sigma, double mu) const { return those([&](const Window& w) { return w.has(sigma, mu); }); }
  std::vector<LoraSpec> specs_first() const { return those([](const Window& w) { return w.start <= 0; }); }
  // the strengths of a step at `sigma` (empty: fixed ones)
  std::vector<float> at(float sigma, double mu) const {
    std::vector<float> s = strengths;
    for (size_t i = 0; i < s.size(); i++)
      if (!when[i].has(sigma, mu)) s[i] = 0.f;
    return s;
  }

 private:
  template <class F>
  std::vector<LoraSpec> those(F&& on) const {
    std::vector<LoraSpec> s = specs;
    for (size_t i = 0; i < s.size(); i++)
      if (parts[i] && !on(when[i])) s[i].strength = 0.f;
    return s;
  }
};
// The same for the video models and MiniMax-H3-Image, whose LoRAs go into the weights or beside them at the strength they are loaded with: where a part of the schedule begins or ends the
// model gets the LoRAs of the next step, as another job would give them to it (into 16-bit files: loaded again, seconds)
struct LoraTimes {
  std::vector<LoraSpec> specs;
  std::vector<Window> when;  // (fewer than specs: the others work throughout)
  static LoraTimes of(const json& models) {
    LoraTimes p;
    p.specs = job_loras(models, false).specs;
    for (auto& l : models.value("loras", json::array())) p.when.push_back(Window::of(l));
    return p;
  }
  bool timed() const { return std::any_of(when.begin(), when.end(), [](const Window& w) { return !w.whole(); }); }
  std::vector<LoraSpec> at(float sigma, double mu) const {
    std::vector<LoraSpec> s = specs;
    for (size_t i = 0; i < s.size() && i < when.size(); i++)
      if (!when[i].has(sigma, mu)) s[i].strength = 0.f;
    return s;
  }
  std::vector<LoraSpec> first() const { return at(1.f, 0.0); }
};
struct ControlJob {
  std::string path;
  float strength = 1.f;
  Window when;
  std::optional<RGBAImage> image, init;
  std::vector<uint8_t> mask;  // [H * W], 1: made anew (empty: all of it, where there is an `init`)
  std::string key;            // of what the net is given
};

// more: control files whose pairs work as a LoRA's (Krea 2's), behind the others
inline TimedLoras timed_loras(const json& models, bool dynamic, const std::vector<ControlJob>& more = {}) {
  TimedLoras t;
  json M = {{"loras", models.value("loras", json::array())}};
  for (auto& c : more) M["loras"].push_back({{"path", c.path}, {"strength", c.strength}, {"start", c.when.start}, {"end", c.when.end}});
  std::vector<Window> when;
  for (auto& l : M["loras"]) when.push_back(Window::of(l));
  t.dynamic = dynamic || std::any_of(when.begin(), when.end(), [](const Window& w) { return !w.whole(); });
  static_cast<JobLoras&>(t) = job_loras(M, t.dynamic);
  t.when = when;
  for (size_t i = 0; i < when.size(); i++) t.parts.push_back(!when[i].whole() && LoraSet::fixed(t.specs[i].path));
  return t;
}

inline std::vector<ControlJob> parse_controls(const json& job, int W, int H) {
  std::vector<ControlJob> out;
  if (!job.contains("controls") || job["controls"].is_null()) return out;
  for (const json& j : job["controls"]) {
    ControlJob c;
    c.strength = j.value("strength", 1.f);
    if (c.strength == 0.f) continue;
    c.path = j.at("path").get<std::string>();
    if (Lllite::is(SafeTensors(c.path))) continue;  // (pipeline/controls.h)
    c.when = Window::of(j);
    c.key = c.path;
    auto picture = [&](const char* k, std::optional<RGBAImage>& to) {
      if (!j.contains(k) || j[k].is_null()) return;
      const json& p = j[k];
      to = load_rgba(p.at("path").get<std::string>(), p.at("w").get<int>(), p.at("h").get<int>());
      if (to->w != W || to->h != H) FAIL("a ControlNet's %s is %dx%d, the output is %dx%d", k, to->w, to->h, W, H);
      for (size_t i = 3; i < to->px.size(); i += 4) to->px[i] = 255;  // (it reads colours alone)
      c.key += strf("|%s%s", k, hex(fnv(to->px.data(), to->px.size())).c_str());
    };
    picture("image", c.image);
    picture("init", c.init);
    if (j.contains("mask") && !j["mask"].is_null()) {
      const json& m = j["mask"];
      if (m.at("w").get<int>() != W || m.at("h").get<int>() != H) FAIL("a ControlNet's mask has not the size of the output");
      c.mask.resize((size_t)W * H);
      std::ifstream f(m.at("path").get<std::string>(), std::ios::binary);
      f.read((char*)c.mask.data(), c.mask.size());
      if ((size_t)f.gcount() != c.mask.size()) FAIL("cannot read a ControlNet's mask");
      for (uint8_t& v : c.mask) v = v >= 128;
      c.key += "|m" + hex(fnv(c.mask.data(), c.mask.size()));
    }
    if (!c.image && !c.init) FAIL("a ControlNet needs a control picture, or a picture and a mask");
    out.push_back(std::move(c));
  }
  return out;
}

// What a net is given, a cell of `cell` x `cell` pixels at a time: [control latent C | kept | latent of the kept picture C] for C values a cell of the
// VAE's grid, `width` values a cell in all (zeros behind them; width = C: the control latent alone). latent(picture, grey): cells row by row [n][C]; grey

inline std::vector<float> control_cells(const ControlJob& c, int W, int H, int cell, int C, int width,
                                        const std::function<std::vector<float>(const RGBAImage&, const uint8_t* grey)>& latent) {
  const int gh = H / cell, gw = W / cell;
  const size_t n = (size_t)gh * gw;
  std::vector<float> out(n * width, 0.f);
  auto put = [&](const std::vector<float>& z, int at) {
    if (z.size() != n * C) FAIL("a ControlNet's picture gave %zu values, not %zu", z.size(), n * C);
    for (size_t i = 0; i < n; i++) std::copy_n(z.begin() + i * C, C, out.begin() + i * width + at);
  };
  if (c.image) put(latent(*c.image, nullptr), 0);
  if (width < 2 * C + 1) return out;
  if (c.init) {
    const std::vector<uint8_t> all(c.mask.empty() ? (size_t)W * H : 0, 1);
    put(latent(*c.init, c.mask.empty() ? all.data() : c.mask.data()), C + 1);
  }
  if (!c.mask.empty())
    for (int y = 0; y < gh; y++)
      for (int x = 0; x < gw; x++) out[((size_t)y * gw + x) * width + C] = c.mask[(size_t)y * cell * W + x * cell] ? 0.f : 1.f;
  return out;
}

}  // namespace korat
