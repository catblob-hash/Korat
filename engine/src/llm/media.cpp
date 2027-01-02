#include "llm/media.h"
#include "llm/mmproj.h"
#include "llm/network.h"
#include "llm/sight.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <random>
#include <tuple>
#include <nlohmann/json.hpp>
#include "core/common.h"
#include "llm/weights.h"
#include "runtime/datapath/hostmem.h"
#include "runtime/runtime.h"

namespace korat::llm {

using json = nlohmann::json;

// Muse Glimmer's tokens (both versions'), for a folder that lacks the files that name them
constexpr int kMuseStart = 200080, kMuseEnd = 200081, kMusePatch = 200092;

struct Media::Source {
  std::vector<uint8_t> file;      // the bytes as they came
  int w = 0, h = 0, n = 1;
  bool video = false;
  PictureWish wish;
};

// ---------------- opening ----------------
// ids of special tokens by their text, out of tokenizer.json's list of added ones
static std::map<std::string, int> added_tokens(const std::string& dir) {
  std::map<std::string, int> r;
  std::ifstream f(dir + "/tokenizer.json");
  if (!f) return r;
  const json j = json::parse(f, [](int depth, json::parse_event_t e, json& v) { return !(depth == 1 && e == json::parse_event_t::key && v != "added_tokens"); }, false);  // (not the vocabulary)
  if (j.is_object() && j.contains("added_tokens"))
    for (const json& t : j["added_tokens"])
      if (t.contains("content") && t.contains("id")) r[t["content"].get<std::string>()] = t["id"].get<int>();
  return r;
}

static json read_config(const std::string& path) {  // (or its text)
  if (!path.empty() && path[0] == '{') return json::parse(path);
  std::ifstream f(path);
  json j = f ? json::parse(f, nullptr, false) : json::object();
  mistral_config(&j);
  return j.is_object() ? j : json::object();
}

std::unique_ptr<Media> Media::open(const std::string& model, const std::string& config, const StagePrec& prec, const std::string& mmproj, const std::function<void(SafeTensors&)>& opened) {
  if (is_network(config)) {  // (said by whoever runs the model: nothing is looked for)
    const auto s = sight_of(config);
    if (!s) return nullptr;
    auto m = std::make_unique<Media>();
    const std::string file = mmproj.empty() ? model : mmproj;
    m->again_ = [file, c = s->tower, prec, opened = mmproj.empty() ? opened : nullptr](bool off, size_t keep) { return Tower::open(file, c, prec, keep, off, opened); };
    m->tower_ = m->again_(true, 0);
    if (!m->tower_) return nullptr;
    m->rules_ = s->rules;
    m->image_ = s->tokens.image, m->video_ = s->tokens.video, m->open_ = s->tokens.open, m->close_ = s->tokens.close, m->line_end_ = s->tokens.line, m->last_end_ = s->tokens.last;
    m->bare_films_ = s->tower.more.family == "Muse ViT";
    m->seeds();
    return m;
  }
  if (const auto g = find_mmproj(model, mmproj)) return open(g->file, g->config, prec);
  namespace fs = std::filesystem;
  std::error_code ec;
  const fs::path p(model);
  const std::string dir = (fs::is_directory(p, ec) ? p : p.parent_path()).string(), cfg = !config.empty() ? config : config_beside(dir);
  auto m = std::make_unique<Media>();
  m->again_ = [model, config, prec, opened](bool off, size_t keep) { return Tower::open(model, config, prec, keep, off, opened); };
  m->tower_ = m->again_(true, 0);
  if (!m->tower_) return nullptr;
  json j;
  if (!config.empty() || mmproj_beside(model, &j).empty()) j = read_config(cfg);
  auto id = [&](std::initializer_list<const char*> names) {
    for (const char* n : names)
      if (j.contains(n) && j[n].is_number_integer()) return j[n].get<int>();
    return -1;
  };
  m->image_ = id({"image_token_id"});
  m->video_ = id({"video_token_id"});
  const TowerConfig& c = m->tower_->cfg();
  m->rules_ = picture_rules(dir, c);
  switch (c.kind) {
    case TowerConfig::Qwen: m->open_ = id({"vision_start_token_id"}); m->close_ = id({"vision_end_token_id"}); break;
    case TowerConfig::More:
      if (c.more.family == "Pixtral (Mistral)") m->line_end_ = id({"image_break_token_id"}), m->last_end_ = id({"image_end_token_id"});
      if (c.more.family == "Muse ViT") {  // (the configuration does not name them: tokenizer.json, for a folder without one the makers' numbers. A video's time steps have none: the text around them is the caller's)
        const std::map<std::string, int> t = added_tokens(dir);
        auto at = [&](const char* key, const char* name, int def) {
          const int i = id({key});
          const auto it = t.find(name);
          return i >= 0 ? i : it != t.end() ? it->second : m->image_ == kMusePatch ? def : -1;
        };
        m->open_ = at("image_start_token_id", "<|image_start|>", kMuseStart);
        m->close_ = at("image_end_token_id", "<|image_end|>", kMuseEnd);
        if (m->open_ < 0 || m->close_ < 0) FAIL("%s/tokenizer.json: no <|image_start|>, <|image_end|>", dir.c_str());
        m->bare_films_ = true;
      }
      break;
  }
  m->seeds();
  return m;
}

void Media::seeds() {
  std::random_device rd;
  for (uint64_t& s : seed_) s = ((uint64_t)rd() << 32 | rd()) | 1;
}

std::string Media::desc() const {
  return tower_->there() ? tower_->desc() : (tower_->cfg().more.family.empty() ? std::string("encoder") : tower_->cfg().more.family) + ", loaded with the first picture";
}

void Media::come(size_t keep) {
  tower_ = again_(false, keep);
  stays_ = true;
}

// ---------------- a request ----------------
PictureWish Media::wish(const json& j) const {
  PictureWish w;
  w.least = j.value("min_pixels", (int64_t)0);
  w.most = j.value("max_pixels", (int64_t)0);
  return w;
}

static bool read_file(const std::string& path, std::vector<uint8_t>* b) {
  std::ifstream f(path, std::ios::binary | std::ios::ate);
  if (!f) return false;
  b->resize((size_t)f.tellg());
  f.seekg(0);
  return !b->empty() && f.read((char*)b->data(), (std::streamsize)b->size()).good();
}

// two 64-bit sums over the bytes with secret factors: what a request names it cannot make collide with another's picture
static std::vector<uint64_t> hash_of(const std::vector<uint8_t>& b, const uint64_t seed[2]) {
  uint64_t a = seed[0], c = seed[1];
  auto mix = [](uint64_t h, uint64_t v, uint64_t k) {
    const unsigned __int128 p = (unsigned __int128)(h ^ v) * k;
    return (uint64_t)p ^ (uint64_t)(p >> 64);
  };
  const uint64_t ka = seed[0] * 0x9e3779b97f4a7c15ull | 1, kc = seed[1] * 0xc2b2ae3d27d4eb4full | 1;
  size_t i = 0;
  for (; i + 8 <= b.size(); i += 8) {
    uint64_t v;
    memcpy(&v, &b[i], 8);
    a = mix(a, v, ka);
    c = mix(c, v + 0x165667b19e3779f9ull, kc);
  }
  uint64_t v = 0;
  if (i < b.size()) memcpy(&v, &b[i], b.size() - i);
  a = mix(a, v, ka);
  c = mix(c, v, kc);
  return {a, c, b.size()};
}

Media::Known Media::known(Model& m, const std::vector<uint64_t>& key, int n, bool two, int stands) {
  auto [it, made] = known_.try_emplace(key);
  if (made) it->second = {m.soft_reserve(n, two, stands), n};
  if (it->second.n != n) FAIL("internal: a picture of %d rows had %d", n, it->second.n);
  return it->second;
}

std::vector<int> Media::count(const json& list) const {
  std::vector<int> out;
  for (const json& j : list) {
    const bool vid = j.contains("video");
    int n = 0;
    for (const Cut& c : cut_sizes(rules_, wish(j), vid ? j.value("n", 1) : 1, j.value("h", 0), j.value("w", 0), vid))
      for (const Tile& t : c.tiles) {
        const auto [gh, gw] = tower_->shape(t.h, t.w, t.frames);
        n += gh * gw;
      }
    out.push_back(n);
  }
  return out;
}

Media::Prompt Media::place(Model& m, const std::vector<int>& tokens, const json& list) {
  Prompt p;
  // ---- the files: their sizes, their rows' ids
  struct Unit { int source, cut; std::vector<Span> tiles; };
  std::vector<Unit> units;
  for (const json& j : list) {
    auto s = std::make_shared<Source>();
    s->video = j.contains("video");
    const std::string file = j.value(s->video ? "video" : "image", std::string());
    if (j.contains("sound")) FAIL("the model takes no sound");
    if (!read_file(file, &s->file)) FAIL("cannot read %s", file.c_str());
    s->wish = wish(j);
    std::vector<uint64_t> key = hash_of(s->file, seed_);
    const int src = (int)p.sources.size();
    p.sources.push_back(s);
    s->w = j.value("w", 0);
    s->h = j.value("h", 0);
    s->n = s->video ? j.value("n", 0) : 1;
    if (s->w < 1 || s->h < 1 || s->n < 1 || s->file.size() != (size_t)s->w * s->h * 3 * s->n) FAIL("%s: %zu bytes are not %d x %d x %d pixels of 8-bit RGB", file.c_str(), s->file.size(), s->n, s->w, s->h);
    const PictureWish& w = s->wish;
    key.insert(key.end(), {s->video ? 2ull : 1ull, (uint64_t)s->w, (uint64_t)s->h, (uint64_t)w.least, (uint64_t)w.most});
    const std::vector<Cut> cuts = cut_sizes(rules_, w, s->n, s->h, s->w, s->video);
    for (size_t c = 0; c < cuts.size(); c++) {
      Unit u{src, (int)c, {}};
      for (size_t t = 0; t < cuts[c].tiles.size(); t++) {
        const Tile& a = cuts[c].tiles[t];
        Span x;
        std::tie(x.gh, x.gw) = tower_->shape(a.h, a.w, a.frames);
        x.n = x.gh * x.gw; x.kind = s->video ? 2 : 1; x.source = src; x.cut = (int)c; x.tile = (int)t;
        std::vector<uint64_t> k = key;
        k.insert(k.end(), {c, t});
        x.id = known(m, k, x.n, false, s->video && video_ >= 0 ? video_ : image_).id;
        u.tiles.push_back(x);
      }
      units.push_back(std::move(u));
    }
  }
  // ---- the prompt: a token a picture, or a token a row
  auto holds = [&](int t) { return t >= 0 && (t == image_ || t == video_); };
  int64_t have = 0, want = 0, rows = 0;
  for (int t : tokens) have += holds(t);
  for (const Unit& u : units) {
    want++;
    for (const Span& s : u.tiles) rows += s.n;
  }
  if (have != want && have != rows) FAIL("the prompt has %lld image tokens for %lld of them with %lld rows", (long long)have, (long long)want, (long long)rows);
  size_t next = 0;
  auto rows_of = [&](Span s) {
    s.at = (int)p.ids.size();
    for (int i = 0; i < s.n; i++) p.ids.push_back(s.id - i);
    p.spans.push_back(s);
  };
  for (size_t i = 0; i < tokens.size(); i++) {
    const int t = tokens[i];
    p.at.push_back((int)p.ids.size());
    if (!holds(t)) {
      p.ids.push_back(t);
      continue;
    }
    if (next >= units.size()) FAIL("the prompt has places for more pictures than there are files");
    Unit& u = units[next];
    if (image_ != video_ && u.tiles[0].kind != (t == image_ ? 1 : 2)) FAIL("the prompt has a %s where the files have a %s", t == image_ ? "picture" : "video", t == image_ ? "video" : "picture");
    if (have == rows && have != want) {  // every row has its token
      for (const Span& s : u.tiles) {
        rows_of(s);
        for (int k = 1; k < s.n; k++) {
          if (++i >= tokens.size() || tokens[i] != t) FAIL("a run of %d image tokens where a picture has %d rows", k, s.n);
          p.at.push_back(p.spans.back().at + k);
        }
      }
      next++;
      continue;
    }
    if (line_end_ >= 0) {  // (Mistral: a token behind each line of rows, another one behind the last)
      Span s = u.tiles[0];
      s.at = (int)p.ids.size();
      s.marks = s.gh - 1;
      for (int r = 0; r < s.gh; r++) {
        for (int c = 0; c < s.gw; c++) p.ids.push_back(s.id - (r * s.gw + c));
        p.ids.push_back(r + 1 < s.gh ? line_end_ : last_end_);
      }
      p.spans.push_back(s);
      next++;
      continue;
    }
    const bool bare = bare_films_ && u.tiles[0].kind == 2;
    const int a = bare ? -1 : open_, b = bare ? -1 : close_;
    if (a >= 0 && (p.ids.empty() || p.ids.back() != a)) p.ids.push_back(a);
    rows_of(u.tiles[0]);
    const bool closed = i + 1 < tokens.size() && tokens[i + 1] == b;
    if (b >= 0) {
      if (closed) p.at.push_back((int)p.ids.size()), i++;
      p.ids.push_back(b);
    }
    next++;
  }
  p.at.push_back((int)p.ids.size());
  if (next != units.size()) FAIL("the prompt has places for %zu of %zu pictures", next, units.size());
  positions(m, p);
  return p;
}

// ---------------- positions ----------------
// Qwen3-VL's get_rope_index: words count on, the rows of a picture stand at one time, at their row and column; what follows goes on behind the longer side
void Media::positions(const Model& m, Prompt& p) const {
  if (!m.cfg().mrope.on() || p.spans.empty()) return;
  const int n = (int)p.ids.size();
  p.pos.resize((size_t)n * 3);
  int at = 0, now = 0;
  auto words = [&](int to) { for (; at < to; at++, now++) for (int a = 0; a < 3; a++) p.pos[(size_t)at * 3 + a] = now; };
  for (const Span& s : p.spans) {
    words(s.at);
    for (int i = 0; i < s.n; i++, at++) p.pos[(size_t)at * 3] = now, p.pos[(size_t)at * 3 + 1] = now + i / s.gw, p.pos[(size_t)at * 3 + 2] = now + i % s.gw;
    now += std::max(s.gh, s.gw);
  }
  words(n);
  p.delta = *std::max_element(p.pos.begin(), p.pos.end()) + 1 - n;
}

// ---------------- an encoder that comes and goes ----------------
static double secs() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
void Media::need_tower() {
  used_ = secs();
  if (!tower_ || tower_->there()) return;
  const TowerConfig& c = tower_->cfg();
  datapath::HostMem::get().ask((size_t)c.layers * (4 * (size_t)c.dim * c.dim + 3 * (size_t)c.dim * c.ffn) * 2);
  tower_ = again_(false, device_free_mem());
}
void Media::rest() {
  static const double wait = getenv("KORAT_VISION_LATER") ? atof(getenv("KORAT_VISION_LATER")) : 20;
  if (stays_ || !tower_->there() || secs() - used_ < wait) return;
  sync();
  tower_ = again_(true, 0);
  LOGI("vision encoder: given back");
  if (give_back) give_back();
}

// ---------------- rows ----------------
bool Media::encode(Model& m, Prompt& p, int from) {
  std::vector<int> todo;
  int patches = 0;
  auto touch = [&](int id) {
    recent_.erase(std::remove(recent_.begin(), recent_.end(), id), recent_.end());
    recent_.push_back(id);
  };
  for (int i = 0; i < (int)p.spans.size(); i++) {
    const Span& s = p.spans[i];
    if (s.at + s.n + s.marks <= from) continue;
    if (m.soft_there(s.id)) {
      if (todo.empty()) touch(s.id);
      continue;
    }
    if (std::any_of(todo.begin(), todo.end(), [&](int k) { return p.spans[k].id == s.id; })) continue;  // (the same picture twice)
    todo.push_back(i);
    const int u = tower_->unit(s.kind == 2 ? tower_->cfg().steps : 1);
    patches += s.n * u * u;
    if (patches >= 8192) break;  // (about what the tower takes in one pass; between two of them others get their steps)
  }
  if (todo.empty()) return false;
  Timer t0;
  std::vector<Cut> cuts;  // (this pass's alone: the values of a long video are gigabytes)
  for (int i : todo) {
    const Source& s = *p.sources[p.spans[i].source];
    cuts.push_back(std::move(cut_pictures(rules_, s.wish, s.file.data(), s.n, s.h, s.w, s.video, p.spans[i].cut).at(0)));
  }
  cut_ms += t0.ms();
  if (lend) lend(tower_->work(patches));
  need_tower();
  std::vector<Tower::Picture> v;
  for (size_t k = 0; k < todo.size(); k++) {
    const Tile& t = cuts[k].tiles[p.spans[todo[k]].tile];
    v.push_back({t.h, t.w, t.frames, t.px.data()});
  }
  std::vector<Tower::Rows> r = tower_->encode(v);
  if (give_back) {
    if (!stays_) tower_->free_slots();
    give_back();
  }
  for (size_t k = 0; k < todo.size(); k++) {
    const Span& x = p.spans[todo[k]];
    if (r[k].gh != x.gh || r[k].gw != x.gw) FAIL("internal: a picture of %d x %d rows came as %d x %d", x.gw, x.gh, r[k].gw, r[k].gh);
    m.soft_put(x.id, std::move(r[k].rows), std::move(r[k].deep));
    touch(x.id);
  }
  return true;
}

void Media::trim(Model& m, const std::function<bool(int)>& used) {
  constexpr size_t kMost = (size_t)512 << 20;
  for (size_t i = 0; m.soft_bytes() > kMost && i < recent_.size();) {
    if (used(recent_[i])) {
      i++;
      continue;
    }
    m.soft_free(recent_[i]);
    recent_.erase(recent_.begin() + i);
  }
}

int chonk_kind(const std::string& model, const std::string& config) {
  const Source s(model);
  const std::string cp = !config.empty() ? config : s.gguf() ? gguf_config(*s.gguf()) : s.config_path();
  if (cp.empty() || !load_config(cp).chonk.on) return 0;
  if (getenv("KORAT_VISION_LATER")) return 2;  // (tests: a small model fits, and would keep its encoder; the value: given back after so many seconds)
  size_t b = 0;
  for (const std::string& n : s.names())
    if (n.find(".experts.") != std::string::npos || n.find("_exps") != std::string::npos) b += s.info(n).nbytes;
  return b > device_free_mem() ? 2 : 1;
}

// ---------------- the comparison with the official classes ----------------
int media_run(Model& m, Media& g, const std::string& plan, const std::string& dir) {
  const json j = read_config(plan);
  auto write = [&](const std::string& name, const void* p, size_t n) {
    FILE* o = fopen((dir + "/" + name).c_str(), "wb");
    if (!o || fwrite(p, 1, n, o) != n) FAIL("cannot write to %s", dir.c_str());
    fclose(o);
  };
  json stages = json::object();
  const bool only_px = j.value("pixels", false);  // (the encoder's input alone)
  int pass = 0;
  if (Tower* t = g.tower())
    t->tap = [&](const std::string& name, int pic, int M, int N, const std::vector<float>& v) {
      if (only_px && name != "pixels") return;
      const std::string f = strf("v%d_%d_%s.f32", pass, pic, name.c_str());
      write(f, v.data(), v.size() * 4);
      stages[f] = {M, N};
    };
  const bool quiet = j.value("quiet", false);  // (no stages: the encoders' own way through)
  if (quiet && g.tower()) g.tower()->tap = nullptr;
  Media::Prompt p = g.place(m, j.at("ids").get<std::vector<int>>(), j.contains("media") ? j["media"] : j.at("parts"));
  json spans = json::array();
  for (const Media::Span& s : p.spans) spans.push_back({{"at", s.at}, {"n", s.n}, {"id", s.id}, {"gh", s.gh}, {"gw", s.gw}, {"kind", s.kind}, {"source", s.source}, {"cut", s.cut}, {"tile", s.tile}});
  for (;; pass++) {
    Timer t;
    if (!g.encode(m, p, 0)) break;
    LOGI("pass %d of the encoders: %.2f ms", pass, t.ms());
  }
  if (const int reps = j.value("bench", 0)) {
    std::vector<double> all, cpu;
    scratch_peak_reset();
    for (int r = 0; r < reps; r++) {
      for (const Media::Span& s : p.spans) m.soft_free(s.id);
      const double c0 = g.cut_ms;
      Timer t;
      while (g.encode(m, p, 0)) {}
      all.push_back(t.ms());
      cpu.push_back(g.cut_ms - c0);
    }
    std::sort(all.begin(), all.end());
    std::sort(cpu.begin(), cpu.end());
    int n = 0;
    for (const Media::Span& s : p.spans) n += s.n;
    LOGI("bench: %d pictures or steps, %d rows: %.2f ms (%.2f .. %.2f), of it %.2f on the CPU; working memory at most %.0f MB, %.0f MB of VRAM free", (int)p.spans.size(), n, all[reps / 2], all[0], all[reps - 1], cpu[reps / 2], scratch_peak_reset() / 1048576.0, device_free_mem() / 1048576.0);
    return 0;
  }
  const int V = m.cfg().vocab, H = m.cfg().hidden;
  std::vector<uint16_t> rows;
  for (const Media::Span& s : p.spans) {
    const std::vector<uint16_t> r = m.soft_rows(s.id);
    rows.insert(rows.end(), r.begin(), r.end());
  }
  write("rows.bf16", rows.data(), rows.size() * 2);
  if (j.value("beside", false)) {  // the prompt in its pieces and the steps, in passes that carry one token of a third sequence before it and a second copy, one piece behind, after it
    std::vector<Item> pieces;
    size_t from = 0;
    auto piece = [&](size_t n) {
      n = std::min(n, p.ids.size() - from);
      if (!n) return;
      Item i;
      i.tokens.assign(p.ids.begin() + from, p.ids.begin() + from + n);
      if (!p.pos.empty()) i.pos.assign(p.pos.begin() + from * 3, p.pos.begin() + (from + n) * 3);
      pieces.push_back(std::move(i));
      from += n;
    };
    for (int n : j.value("chunks", std::vector<int>())) piece(std::max(n, 1));
    piece(p.ids.size());
    for (int t : j.value("steps", std::vector<int>())) {
      Item i;
      i.tokens = {t};
      pieces.push_back(std::move(i));
    }
    const int other = m.alloc_slot(), slot[2] = {m.alloc_slot(), m.alloc_slot()};
    for (int s : slot) m.set_turn(s, p.delta);
    Item o;
    o.slot = other;
    o.logits = 0;
    for (int i = 0; i < 40; i++) o.tokens.push_back(330 + i % 60);
    m.forward({o});
    std::vector<float> got[2];
    for (size_t k = 0; k <= pieces.size(); k++) {
      o.tokens = {330 + (int)k % 60};
      std::vector<Item> v = {o};
      size_t n[2] = {0, 0};
      for (int s = 0; s < 2; s++) {
        if (k < (size_t)s || k - s >= pieces.size()) continue;
        Item i = pieces[k - s];
        i.slot = slot[s];
        i.logits = 2;
        n[s] = i.tokens.size() * V;
        v.push_back(std::move(i));
      }
      const std::vector<float> lg = m.forward(v);
      if (lg.size() != n[0] + n[1]) FAIL("%zu logits, not %zu", lg.size(), n[0] + n[1]);
      got[0].insert(got[0].end(), lg.begin(), lg.begin() + n[0]);
      got[1].insert(got[1].end(), lg.begin() + n[0], lg.end());
    }
    write("logits.f32", got[0].data(), got[0].size() * 4);
    write("logits2.f32", got[1].data(), got[1].size() * 4);
    return 0;
  }
  Item it;
  it.slot = m.alloc_slot();
  it.logits = 2;
  std::vector<float> all;
  size_t at = 0;
  std::vector<int> chunks = j.value("chunks", std::vector<int>());
  const std::vector<int> steps = j.value("steps", std::vector<int>());
  m.set_turn(it.slot, p.delta);
  if (chunks.empty()) m.set_dump(dir + "/lm");
  auto run = [&](size_t n) {
    it.tokens.assign(p.ids.begin() + at, p.ids.begin() + at + n);
    it.pos.clear();
    if (!p.pos.empty()) it.pos.assign(p.pos.begin() + at * 3, p.pos.begin() + (at + n) * 3);
    const std::vector<float> lg = m.forward({it});
    all.insert(all.end(), lg.begin(), lg.end());
    at += n;
  };
  for (int n : chunks)
    if (at < p.ids.size()) run(std::min<size_t>(std::max(n, 1), p.ids.size() - at));
  if (at < p.ids.size()) run(p.ids.size() - at);
  m.set_dump("");
  it.pos.clear();
  for (int t : steps) {
    it.tokens = {t};
    const std::vector<float> lg = m.forward({it});
    all.insert(all.end(), lg.begin(), lg.end());
  }
  m.free_slot(it.slot);
  write("logits.f32", all.data(), all.size() * 4);
  const std::string out = json{{"ids", p.ids}, {"pos", p.pos}, {"delta", p.delta}, {"spans", spans}, {"stages", stages}, {"at", p.at}, {"vocab", V}, {"hidden", H}}.dump();
  write("prompt.json", out.data(), out.size());
  if (g.tower()) g.tower()->tap = nullptr;
  return 0;
}

}  // namespace korat::llm
