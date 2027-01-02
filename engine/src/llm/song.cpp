#include "llm/song.h"
#include <algorithm>
#include <cmath>
#include <map>
#include <nlohmann/json.hpp>
#include <random>
#include "arch/song.h"

namespace korat::llm {

using namespace yue2;
using json = nlohmann::json;

int song_draw(std::vector<std::pair<float, int>> c, float rest, const std::vector<int>& history, const SongSampling& s, const std::function<double()>& uniform, bool* enough) {
  if (enough) *enough = true;
  std::map<int, int> count;
  const size_t from = history.size() > (size_t)s.window ? history.size() - s.window : 0;
  for (size_t i = from; i < history.size(); i++) count[history[i]]++;
  if (s.penalty != 1.f)
    for (auto& [v, t] : c)
      if (auto it = count.find(t); it != count.end()) {
        double a = 1.;  // (products of fp64, rounded once: the card's table has the same)
        for (int i = 0; i < it->second; i++) a *= s.penalty;
        const float f = (float)a;
        v = v < 0.f ? v * f : v / f;
      }
  std::sort(c.begin(), c.end(), [](auto& a, auto& b) { return a.first != b.first ? a.first > b.first : a.second < b.second; });
  if (c.empty() || !std::isfinite(c[0].first)) FAIL("the model gave no numbers to draw from");
  const size_t K = s.temperature == 0.f ? 1 : std::min<size_t>(std::max(s.top_k, 1), c.size());
  // (a penalty below 1 raises what may lie outside; else the values outside are at most `rest`)
  if (enough && rest > -INFINITY && (s.penalty < 1.f || (size_t)std::max(s.top_k, 1) > c.size() || c[K - 1].first <= rest)) *enough = false;
  if (s.temperature == 0.f) return c[0].second;
  size_t n = K;
  while (n < c.size() && c[n].first == c[K - 1].first) n++;
  std::vector<double> p(n);
  double sum = 0;
  for (size_t i = 0; i < n; i++) sum += p[i] = kern::song_exp(((double)c[i].first - c[0].first) / s.temperature);
  size_t m = n;
  if (s.top_p < 1.f) {
    double cum = 0;
    m = 0;
    for (; m < n; m++) {
      if (m >= (size_t)s.keep && cum > s.top_p) break;
      cum += p[m] / sum;
    }
    sum = 0;
    for (size_t i = 0; i < m; i++) sum += p[i];
  }
  double u = uniform() * sum;
  for (size_t i = 0; i + 1 < m; i++) {
    u -= p[i];
    if (u < 0) return c[i].second;
  }
  return c[m - 1].second;
}

// ---------------- load ----------------
void SongLm::load(const std::string& path, const Load& o) {
  if (serves(path, o)) return;
  unload();
  Timer t;
  std::vector<std::pair<LoraSpec, Yue2Lora>> loras;
  for (auto& l : active_loras(o.loras)) {
    Yue2Lora f = yue2_lora(l.path);
    if (f.tokens) loras.push_back({l, std::move(f)});
  }
  Yue2Shape s;
  LoadOpts lo;
  lo.dense = lo.head = o.prec;
  // (a GGUF file's blocks as they are, where nothing else was asked for and no LoRA has to go into them)
  if (!o.prec.w && loras.empty()) lo.dense.file = lo.head.file = true;
  lo.max_seqs = o.streams;
  lo.max_ctx = std::min(o.max_ctx, kContext);
  lo.kv_tokens = o.tokens > 0 ? o.tokens : (int64_t)lo.max_ctx * o.streams;
  if (o.most > 0) lo.kv_tokens = std::min(lo.kv_tokens, o.most);
  lo.vram_reserve = o.reserve;
  lo.prefix_ram = 0;
  const auto view = [&](SafeTensors& st) {
    std::vector<std::pair<std::string, std::string>> out;
    std::map<std::string, std::string> own;
    for (auto& [name, file] : yue2_names(st)) {
      if (name.find(".nar_") != std::string::npos) continue;
      std::string n = name;
      if (n.rfind("model.", 0) == 0) n = n.substr(6);
      else if (n.rfind("lm_head.", 0) != 0) continue;  // (the sound half's small layers)
      const std::string at = st.has(name) ? name : file;
      out.push_back({n, at});
      if (n.size() > 7 && n.compare(n.size() - 7, 7, ".weight") == 0) own[n.substr(0, n.size() - 7)] = at.substr(0, at.size() - 7);
    }
    for (auto& [spec, f] : loras) {
      int used = 0;
      for (auto& p : f.pairs) {
        if (p.m.nar) continue;
        const std::string head = p.m.layer < 0 ? "" : strf("layers.%d.%s.", p.m.layer, p.m.part.find("proj") != std::string::npos && (p.m.part[0] == 'g' || p.m.part[0] == 'u' || p.m.part[0] == 'd') ? "mlp" : "self_attn");
        // (a fused module's rows go to its parts)
        std::vector<std::string> parts{p.m.part};
        if (p.m.part == "qkv_proj") parts = {"q_proj", "k_proj", "v_proj"};
        if (p.m.part == "gate_up_proj") parts = {"gate_proj", "up_proj"};
        int64_t r0 = 0;
        const TInfo& ib = f.st->info(p.b);
        for (auto& part : parts) {
          const auto it = own.find(head + part);
          if (it == own.end()) FAIL("%s: it changes %s%s, which %s does not have", spec.path.c_str(), head.c_str(), part.c_str(), st.path().c_str());
          const int64_t N = st.info(it->second + ".weight").shape[0];
          std::string b = p.b;
          if (parts.size() > 1) {
            b = p.b + "@" + part;
            f.st->alias(b, p.b, r0, N);
          }
          if (r0 + N > ib.shape[0] || (parts.size() == 1 && N != ib.shape[0])) FAIL("%s: %s has %lld rows, not %lld", spec.path.c_str(), p.b.c_str(), (long long)ib.shape[0], (long long)(r0 + N));
          st.change(it->second, SafeTensors::Adapter{f.st, p.a, b, p.scale * spec.strength});
          r0 += N;
        }
        used++;
      }
      LOGI("LoRA %s (x%.2f): %d modules of YuE2's token half", spec.path.c_str(), spec.strength, used);
    }
    return out;
  };
  {
    SafeTensors st(path);
    if (!yue2_halves(st).tokens) FAIL("%s has no token half of YuE2", path.c_str());
    yue2_names(st);
    s = yue2_shape(st, false);
  }
  lo.view = view;
  const json c = {{"model_type", "qwen3"}, {"hidden_size", s.hidden}, {"num_hidden_layers", s.layers}, {"num_attention_heads", s.heads}, {"num_key_value_heads", s.kv_heads}, {"head_dim", 128},
                  {"intermediate_size", s.ffn}, {"vocab_size", s.vocab}, {"rms_norm_eps", 1e-6}, {"rope_theta", 1000000}, {"max_position_embeddings", kContext}, {"tie_word_embeddings", false}};
  const size_t before = device_free_mem();
  m_ = std::make_unique<Model>();
  m_->load(path, c.dump(), lo);
  sync();
  const size_t after = device_free_mem();
  bytes_ = before > after ? before - after : 0;
  path_ = path;
  o_ = o;
  seq_.assign(m_->max_seqs(), {});
  busy_.assign(m_->max_seqs(), 0);
  prompt_.assign(m_->max_seqs(), 0);
  LOGI("YuE2's token half loaded from %s: %d layers, %.2f GiB with its cache of %lld tokens, %.0f ms", path.c_str(), s.layers, bytes_ / 1073741824.0, (long long)(m_->total_pages() * m_->page_size()), t.ms());
}

bool SongLm::serves(const std::string& path, const Load& o) const {
  return m_ && path == path_ && o.prec == o_.prec && active_loras(o.loras) == active_loras(o_.loras) && m_->max_seqs() >= o.streams && m_->max_ctx() >= std::min(o.max_ctx, kContext) &&
         (m_->total_pages() * m_->page_size() >= o.tokens || o_.tokens >= o.tokens);
}

void SongLm::unload() {
  m_.reset();
  path_.clear();
  seq_.clear();
  busy_.clear();
  prompt_.clear();
  bytes_ = 0;
}

// ---------------- sequences ----------------
void SongLm::drop(int slot) {
  if (slot < 0 || slot >= (int)busy_.size() || !busy_[slot]) return;
  m_->free_slot(slot);
  busy_[slot] = 0;
  seq_[slot].clear();
}
void SongLm::drop_all() {
  for (size_t s = 0; s < busy_.size(); s++) drop((int)s);
}

// ... or a fresh one, for which sequences nobody holds on to go
int SongLm::slot_for(const std::vector<int>& ids, size_t upto, size_t want, std::vector<int>& used) {
  int best = -1;
  for (size_t s = 0; best < 0 && s < busy_.size(); s++)
    if (busy_[s] && prompt_[s] && std::find(used.begin(), used.end(), (int)s) == used.end() && (size_t)m_->slot_len((int)s) == upto && std::equal(ids.begin(), ids.begin() + upto, seq_[s].begin())) best = (int)s;
  if (best < 0) {
    best = m_->alloc_slot();
    for (size_t s = 0; best < 0 && s < busy_.size(); s++)
      if (std::find(used.begin(), used.end(), (int)s) == used.end()) {
        drop((int)s);
        best = m_->alloc_slot();
      }
    if (best < 0) FAIL("internal: more sequences than YuE2's cache was made for (%zu)", busy_.size());
    busy_[best] = prompt_[best] = 1;
    seq_[best].clear();
  }
  used.push_back(best);
  // room for what is to come
  const int more = (int)want - m_->slot_len(best);
  for (size_t s = 0; more > 0 && s < busy_.size() && m_->pages_needed(best, more) > m_->free_pages(); s++)
    if (std::find(used.begin(), used.end(), (int)s) == used.end()) drop((int)s);
  return best;
}

void SongLm::feed(int slot, const std::vector<int>& ids, size_t upto) {
  constexpr size_t kChunk = 2048;
  for (size_t a = (size_t)m_->slot_len(slot); a < upto;) {
    const size_t n = std::min(kChunk, upto - a);
    Item it;
    it.slot = slot;
    it.tokens.assign(ids.begin() + a, ids.begin() + a + n);
    it.logits = 0;
    if (m_->pages_needed(slot, (int)n) > m_->free_pages()) FAIL("YuE2's cache is too small for this song (%lld tokens)", (long long)(m_->total_pages() * m_->page_size()));
    m_->forward({it});
    a += n;
  }
  seq_[slot].assign(ids.begin(), ids.begin() + upto);
}

int SongLm::hold(const std::vector<int>& ids) {
  std::vector<int> used;
  const int s = slot_for(ids, ids.size(), ids.size(), used);
  feed(s, ids, ids.size());
  return s;
}

static Model::Run run_of(SongLm::Stage s) {
  Model::Run r;
  r.lo = s == SongLm::Score ? 0 : kMusicEnd;
  r.n = s == SongLm::Score ? kScoreEnd + 1 : kCodes + 1;
  return r;
}
static bool may(SongLm::Stage s, int t) { return s == SongLm::Score ? t < kEnd || t == kScoreEnd : t >= kMusicEnd && t < kCode0 + kCodes; }

std::vector<float> SongLm::logits(Stage st, const std::vector<int>& ids) {
  std::vector<int> used;
  const int s = slot_for(ids, ids.size() - 1, ids.size(), used);
  feed(s, ids, ids.size() - 1);
  Item it;
  it.slot = s;
  it.tokens = {ids.back()};
  Model::Run r = run_of(st);
  m_->forward_run({it}, r, 1024);
  seq_[s].push_back(ids.back());
  prompt_[s] = 0;
  std::vector<float> v = m_->run_row(0);
  v.resize(r.n);
  return v;
}

// ---------------- a stage ----------------
std::vector<SongLm::Song> SongLm::write(Stage stage, const std::vector<Take>& takes, const SongSampling& how, float guide, float words, const std::function<bool(int, int)>& token) {
  const int end = stage == Score ? kScoreEnd : kMusicEnd;
  Model::Run run = run_of(stage);
  const bool guided = guide != 1.f || words != 1.f;
  run.triples = guided && words != guide;
  run.pairs = guided && !run.triples;
  run.scale = guide;
  run.words = words;
  const int W = run.triples ? 3 : run.pairs ? 2 : 1, B = (int)takes.size(), K = 1024;
  if (B < 1 || B * W > m_->max_seqs()) FAIL("internal: %d songs of %d prompts, %d sequences", B, W, m_->max_seqs());
  if (how.max_tokens < 1 || how.window < 1 || how.top_k < 1 || how.temperature < 0 || how.top_p <= 0 || how.penalty <= 0) FAIL("sampling: numbers out of range");
  // what 1024 values are sure to hold: top_k ones behind the most the penalty can push down, the tokens that may not come, and the run's filling
  const bool paper = dev().name.rfind("paper", 0) == 0;  // (tools/paper: nothing runs there, so there is nothing to draw from)
  const int spare = how.window + (stage == Score ? kScoreEnd - kEnd : 0) + 128;
  run.best = W == 1 && how.top_k + spare < K && how.penalty >= 1.f;
  Timer t;
  stats = Stats();
  std::vector<int> used;
  std::vector<std::vector<int>> prompts;
  std::vector<int> slots, last;
  for (auto& k : takes)
    for (int w = 0; w < W; w++) {
      const std::vector<int>& p = w == 0 ? k.prompt : w == 1 && W == 3 ? k.no_words : k.bare;
      if (p.empty()) FAIL("internal: an empty prompt");
      if ((int)p.size() + how.max_tokens > kContext) FAIL("a prompt of %zu tokens and up to %d new ones are more than YuE2's context of %d", p.size(), how.max_tokens, kContext);
      prompts.push_back(p);
    }
  for (auto& p : prompts) {  // every prompt but its last token
    const int s = slot_for(p, p.size() - 1, p.size() + how.max_tokens, used);
    const int before = m_->slot_len(s);
    feed(s, p, p.size() - 1);
    stats.prompt += (int)p.size() - 1 - before;
    slots.push_back(s);
    last.push_back(p.back());
  }
  sync();
  stats.prompt_ms = t.ms();
  t.reset();
  std::vector<Song> out(B);
  std::vector<std::vector<int>> history(B);
  std::vector<std::mt19937_64> rng;
  for (int b = 0; b < B; b++) {
    rng.emplace_back(takes[b].seed);
    out[b].slot = slots[(size_t)b * W];
    history[b].assign(takes[b].prompt.end() - takes[b].given, takes[b].prompt.end());
  }
  std::vector<int> on(B);
  for (int b = 0; b < B; b++) on[b] = b;
  for (int step = 0; !on.empty(); step++) {
    int need = 0;  // (the cache is full: every song still on its way ends here, as at the end of its budget)
    for (int b : on)
      for (int w = 0; w < W; w++) need += m_->pages_needed(slots[(size_t)b * W + w], 1);
    if (need > m_->free_pages()) {
      LOGW("YuE2: no room for more than %lld tokens on this card: %zu songs cut at %d tokens", (long long)(m_->total_pages() * m_->page_size()), on.size(), step);
      break;
    }
    std::vector<Item> items;
    for (int b : on)
      for (int w = 0; w < W; w++) {
        Item it;
        it.slot = slots[(size_t)b * W + w];
        it.tokens = {last[(size_t)b * W + w]};
        items.push_back(std::move(it));
      }
    const std::vector<Model::RunCand> c = m_->forward_run(items, run, K);
    for (int b : on)
      for (int w = 0; w < W; w++) {
        const int q = slots[(size_t)b * W + w];
        seq_[q].push_back(last[(size_t)b * W + w]);
        prompt_[q] = 0;
      }
    std::vector<int> still;
    for (size_t r = 0; r < on.size(); r++) {
      const int b = on[r];
      std::vector<std::pair<float, int>> k;
      float rest = INFINITY;
      auto take = [&](float v, int i) {
        const int tk = run.lo + i;
        if (i < 0 || i >= run.n || !may(stage, tk) || (tk == end && step < how.min_tokens) || v == -INFINITY) return;
        k.push_back({v, tk});
      };
      for (size_t q = 0; q < c[r].val.size(); q++) {
        rest = std::min(rest, c[r].val[q]);
        take(c[r].val[q], c[r].idx[q]);
      }
      std::uniform_real_distribution<double> d(0.0, 1.0);
      const std::mt19937_64 from = rng[b];
      bool enough = true;
      if (paper) k = {{0.f, stage == Score ? 1000 : kCode0 + step % kCodes}}, rest = -INFINITY;
      int pick = k.empty() ? (enough = false, 0) : song_draw(k, rest, history[b], how, [&] { return d(rng[b]); }, &enough);
      if (!enough) {
        if (run.best) FAIL("internal: a stage's best values do not hold its draw");
        rng[b] = from;
        const std::vector<float> all = m_->run_row((int)r);
        k.clear();
        for (int i = 0; i < run.n; i++) take(all[i], i);
        pick = song_draw(k, -INFINITY, history[b], how, [&] { return d(rng[b]); }, nullptr);
      }
      if (token && !token(b, pick)) return {};
      stats.tokens++;
      if (pick == end) {
        out[b].ended = true;
        continue;
      }
      out[b].tokens.push_back(pick);
      history[b].push_back(pick);
      for (int w = 0; w < W; w++) last[(size_t)b * W + w] = pick;
      if ((int)out[b].tokens.size() < how.max_tokens) still.push_back(b);
    }
    on = std::move(still);
  }
  stats.tokens_ms = t.ms();
  for (int b = 0; b < B; b++)  // the other prompts' sequences are done with
    for (int w = 1; w < W; w++) drop(slots[(size_t)b * W + w]);
  return out;
}

}  // namespace korat::llm
