// See sight.h.
#include "llm/sight.h"
#include <cmath>
#include <fstream>
#include <nlohmann/json.hpp>
#include <set>
#include "core/common.h"
#include "llm/network.h"

namespace korat::llm {

using json = nlohmann::json;

namespace {

const char* form_of(const TowerConfig& c) { return c.kind == TowerConfig::Qwen ? "qwen" : c.more.family == "Muse ViT" ? "muse" : "mistral"; }

// What is the same for every encoder of a form
void by_form(const std::string& form, Sight& s) {
  TowerConfig& c = s.tower;
  PictureRules& r = s.rules;
  if (form == "qwen") {
    c.steps = 2;
    c.side = 48;
  } else if (form == "mistral") {
    c.kind = TowerConfig::More;
    c.patch = 14;
    c.more.family = "Pixtral (Mistral)";
    c.more.rms = c.more.swiglu = c.more.pairs = true;
    c.more.turn = TowerMore::Even;
    c.more.merge = TowerMore::Conv;
    c.more.merge_eps = 1e-5f;
    r.fit = PictureRules::Longest;
    r.cv = true;
  } else if (form == "muse") {
    c.kind = TowerConfig::More;
    c.patch = 14;
    c.steps = 2;
    c.more.family = "Muse ViT";
    c.more.turn = TowerMore::Wh;
    c.more.merge = TowerMore::Adapter;
    c.more.merge_eps = 1e-5f;
    c.more.from = 1;
    c.more.window = 32;
    r.fit = PictureRules::Cells;
  } else {
    FAIL("sight: no form of encoders \"%s\"", form.c_str());
  }
}

struct Read {
  const json& j;
  const char* at;
  std::set<std::string> known;
  template <class T>
  void operator()(const char* k, T& v) {
    known.insert(k);
    auto it = j.find(k);
    if (it == j.end()) return;
    try {
      v = it->get<T>();
    } catch (const json::exception&) {
      FAIL("sight: %s%s = %s", at, k, it->dump().substr(0, 80).c_str());
    }
  }
  const json& group(const char* k) {
    static const json none = json::object();
    known.insert(k);
    auto it = j.find(k);
    if (it != j.end() && !it->is_object()) FAIL("sight: %s%s is no group", at, k);
    return it == j.end() ? none : *it;
  }
  void end() const {
    for (auto& [k, v] : j.items())
      if (!known.count(k)) FAIL("sight: nobody knows %s%s", at, k.c_str());
  }
};

void check(const Sight& s) {
  const TowerConfig& c = s.tower;
  const PictureRules& r = s.rules;
  auto in = [](const char* what, int64_t v, int64_t lo, int64_t hi) {
    if (v < lo || v > hi) FAIL("sight: %s = %lld", what, (long long)v);
  };
  in("width", c.dim, 16, 1 << 16), in("heads", c.heads, 1, 1024), in("layers", c.layers, 1, 1024), in("mlp", c.ffn, 1, 1 << 20), in("patch", c.patch, 1, 256), in("steps", c.steps, 1, 2), in("merge", c.merge, 1, 16);
  in("out", c.out, 1, 1 << 20), in("places", c.side, 0, 4096), in("pool", c.more.pool, 1, 16);
  const int hd = c.dim / c.heads;
  if (c.dim % c.heads || c.patch * c.patch * 3 % 4 || (c.kind == TowerConfig::Qwen ? (hd != 64 && hd != 72) || c.merge != 2 : hd % 16 && hd != 72)) FAIL("sight: %d heads of a width of %d, patches of %d", c.heads, c.dim, c.patch);
  for (int d : c.deep) in("deep", d, 0, c.layers - 1);
  if (c.more.pos != TowerMore::NoPos && ((int)c.more.whole.size() != c.layers || c.more.window < 1 || c.more.window % (c.merge * c.more.pool))) FAIL("sight: %zu blocks said of %d, a window of %d", c.more.whole.size(), c.layers, c.more.window);
  for (int64_t p : {r.least, r.most, r.vleast, r.vmost}) in("pixels", p, 1, (int64_t)1 << 40);
  in("cells", r.cells, 1, 1 << 20), in("cells", r.vcells, 1, 1 << 20), in("longest", r.longest, 1, 1 << 20);
  for (int i = 0; i < 3; i++)
    if (!(r.std[i] > 0)) FAIL("sight: std = %g", r.std[i]);
}

Sight read(const json& j) {
  Sight s;
  TowerConfig& c = s.tower;
  PictureRules& r = s.rules;
  if (!j.is_object()) FAIL("sight: no group");
  const std::string form = j.value("form", "");
  by_form(form, s);
  Read a{j, "", {"form"}};
  a("width", c.dim), a("heads", c.heads), a("layers", c.layers), a("mlp", c.ffn), a("patch", c.patch), a("steps", c.steps), a("merge", c.merge), a("out", c.out), a("theta", c.theta);
  if (form == "qwen") {
    a("places", c.side), a("deep", c.deep);
  } else if (form == "mistral") {
    a("tanh", c.more.merge_tanh);
  } else {
    bool upright = false;
    std::string whole;
    a("window", c.more.window), a("pool", c.more.pool), a("whole", whole), a("eps", c.more.eps), a("merge_eps", c.more.merge_eps), a("upright", upright), a("pairs", c.more.pairs);
    c.more.pos = upright ? TowerMore::Upright : TowerMore::Turned;
    c.side = c.more.window;
    for (char ch : whole) c.more.whole.push_back(ch == '1');
  }
  auto colours = [&](Read& p, const char* k, float* to) {
    std::vector<float> v(to, to + 3);
    p(k, v);
    if (v.size() != 3) FAIL("sight: %s of %zu colours", k, v.size());
    std::copy(v.begin(), v.end(), to);
  };
  Read p{a.group("pictures"), "pictures.", {}}, v{a.group("videos"), "videos.", {}}, t{a.group("tokens"), "tokens.", {}};
  p("least", r.least), p("most", r.most), p("longest", r.longest), p("cells", r.cells), colours(p, "mean", r.mean), colours(p, "std", r.std);
  v("least", r.vleast), v("most", r.vmost), v("cells", r.vcells);
  t("image", s.tokens.image), t("video", s.tokens.video), t("open", s.tokens.open), t("close", s.tokens.close), t("line", s.tokens.line), t("last", s.tokens.last);
  a.end(), p.end(), v.end(), t.end();
  r.kind = c.kind, r.patch = c.patch, r.merge = c.merge, r.steps = c.steps, r.pool = c.more.pool;
  check(s);
  return s;
}

}  // namespace

std::optional<Sight> sight_of(const std::string& config) {
  const json n = json::parse(config);
  if (!n.contains("sight") || n["sight"].is_null()) return std::nullopt;
  return read(n["sight"]);
}

json sight_says(const Sight& s) {
  const TowerConfig& c = s.tower;
  const PictureRules& r = s.rules;
  const std::string form = form_of(c);
  json j = {{"form", form}, {"width", c.dim}, {"heads", c.heads}, {"layers", c.layers}, {"mlp", c.ffn}, {"patch", c.patch}, {"merge", c.merge}, {"out", c.out}, {"theta", c.theta}};
  auto three = [](const float* v) { return json{v[0], v[1], v[2]}; };
  j["pictures"] = {{"mean", three(r.mean)}, {"std", three(r.std)}};
  if (form == "qwen") {
    j["steps"] = c.steps, j["places"] = c.side, j["deep"] = c.deep;
    j["pictures"]["least"] = r.least, j["pictures"]["most"] = r.most;
    j["videos"] = {{"least", r.vleast}, {"most", r.vmost}};
  } else if (form == "mistral") {
    j["tanh"] = c.more.merge_tanh;
    j["pictures"]["longest"] = r.longest;
  } else {
    std::string whole;
    for (uint8_t w : c.more.whole) whole += w ? '1' : '0';
    j["steps"] = c.steps, j["window"] = c.more.window, j["pool"] = c.more.pool, j["whole"] = whole, j["eps"] = c.more.eps, j["merge_eps"] = c.more.merge_eps, j["upright"] = c.more.pos == TowerMore::Upright, j["pairs"] = c.more.pairs;
    j["pictures"]["cells"] = r.cells;
    j["videos"] = {{"cells", r.vcells}};
  }
  json& t = j["tokens"] = json::object();
  for (auto [k, id] : {std::pair<const char*, int>{"image", s.tokens.image}, {"video", s.tokens.video}, {"open", s.tokens.open}, {"close", s.tokens.close}, {"line", s.tokens.line}, {"last", s.tokens.last}})
    if (id >= 0) t[k] = id;
  return j;
}

std::optional<Sight> sight_beside(const std::string& config, const std::string& dir) {
  Sight s;
  if (!load_tower_config(config, &s.tower)) return std::nullopt;
  s.rules = picture_rules(dir, s.tower);
  json j;
  if (!config.empty() && config[0] == '{') j = json::parse(config);
  else j = json::parse(std::ifstream(config));
  mistral_config(&j);
  auto id = [&](const char* k) { return j.contains(k) && j[k].is_number_integer() ? j[k].get<int>() : -1; };
  s.tokens.image = id("image_token_id");
  if (s.tower.kind == TowerConfig::Qwen) s.tokens.video = id("video_token_id"), s.tokens.open = id("vision_start_token_id"), s.tokens.close = id("vision_end_token_id");
  else if (s.tower.more.family == "Muse ViT") s.tokens.video = id("video_token_id"), s.tokens.open = id("image_start_token_id"), s.tokens.close = id("image_end_token_id");
  else s.tokens.line = id("image_break_token_id"), s.tokens.last = id("image_end_token_id");
  return s;
}

}  // namespace korat::llm
