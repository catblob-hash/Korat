#include "llm/planner.h"
#include "core/parallel.h"
#include "llm/draft.h"
#include "runtime/datapath/copy.h"
#include <algorithm>
#include <cmath>
#include <fstream>
#include <mutex>
#include <nlohmann/json.hpp>

namespace korat::llm {

namespace {
constexpr int kWatch = 32;        // rounds
constexpr double kWorth = 0.7;    // guesses that must stay in a round for it to be faster than its tokens one by one (9070 XT, bf16: a round 9.4 ms, a token 5.5)
}  // namespace

bool SongRule::may(int id) const { return (id >= s_->from && id < s_->to) || std::find(s_->stops.begin(), s_->stops.end(), id) != s_->stops.end(); }

// Penalties only push tokens back: the best top_k behind them are among the best top_k + (the tokens they may touch) before. Ids of the run that may not be written stand between them
int SongRule::candidates() const {
  if (s_->top_k <= 0) return 0;
  int lo = s_->from, hi = s_->to, n = (int)s_->stops.size();
  for (int t : s_->stops) lo = std::min(lo, t), hi = std::max(hi, t + 1);
  n = std::max(0, hi - lo - (s_->to - s_->from)) + 64;  // (the head's rows go by tiles of 64: those of the first one stand among the best, too)
  const int k = s_->top_k + (s_->penalty != 1.f ? s_->window : 0) + n;
  return k <= 1024 ? k : 0;
}

Model::Run SongRule::run() const {
  Model::Run r;
  r.plain = true;
  r.lo = s_->from;
  int hi = s_->to;
  for (int t : s_->stops) r.lo = std::min(r.lo, t), hi = std::max(hi, t + 1);
  r.n = hi - r.lo;
  return r;
}

void SongRule::apply(std::vector<std::pair<float, int>>& c, const std::vector<int>& recent, std::vector<int>& ids, std::vector<double>& p) const {
  c.erase(std::remove_if(c.begin(), c.end(), [&](const auto& x) { return !std::isfinite(x.first) || !may(x.second); }), c.end());
  if (c.empty()) FAIL("the planner gave no numbers");
  if (s_->penalty != 1.f && s_->window > 0) {
    std::map<int, int> seen;
    for (size_t i = recent.size() > (size_t)s_->window ? recent.size() - s_->window : 0; i < recent.size(); i++) seen[recent[i]]++;
    for (auto& [v, id] : c)
      if (auto it = seen.find(id); it != seen.end()) {
        const float f = (float)std::pow((double)s_->penalty, it->second);
        v = v < 0 ? v * f : v / f;
      }
  }
  const auto better = [](const std::pair<float, int>& a, const std::pair<float, int>& b) { return a.first > b.first || (a.first == b.first && a.second < b.second); };
  const size_t k = s_->top_k > 0 ? std::min<size_t>(s_->top_k, c.size()) : c.size();
  std::partial_sort(c.begin(), c.begin() + (ptrdiff_t)k, c.end(), better);
  c.resize(k);
  const double T = std::max((double)s_->temperature, 1e-5);
  double sum = 0;
  p.resize(k);
  for (size_t i = 0; i < k; i++) sum += p[i] = std::exp(((double)c[i].first - (double)c[0].first) / T);
  size_t n = 0;
  for (double before = 0; n < k && (n == 0 || before < (double)s_->top_p * sum); n++) before += p[n];
  p.resize(n);
  ids.resize(n);
  sum = 0;
  for (double x : p) sum += x;
  for (size_t i = 0; i < n; i++) p[i] /= sum, ids[i] = c[i].second;
}

int song_draw(const std::vector<double>& p, std::mt19937_64& g) {
  double u = std::uniform_real_distribution<double>(0.0, 1.0)(g);
  for (size_t i = 0; i + 1 < p.size(); i++) {
    if (u < p[i]) return (int)i;
    u -= p[i];
  }
  return (int)p.size() - 1;
}

double SongLaw::of(int t) const {
  for (size_t i = 0; i < ids.size(); i++) if (ids[i] == t) return p[i];
  return 0;
}

bool song_keep(const SongLaw& p, const SongLaw& q, int d, std::mt19937_64& g, int& other) {
  if (std::uniform_real_distribution<double>(0.0, 1.0)(g) * q.of(d) < p.of(d)) return true;
  std::vector<double> r(p.p);
  double sum = 0;
  for (size_t i = 0; i < r.size(); i++) sum += r[i] = std::max(0.0, r[i] - q.of(p.ids[i]));
  if (sum > 0) for (double& x : r) x /= sum;
  else r = p.p;  // (the two are the same to the last bit, the guess was refused by rounding alone)
  other = p.ids[(size_t)song_draw(r, g)];
  return false;
}

SongWriter::SongWriter(Model& m, const SongStage& s, Drafter* d, Guess g) : m_(m), s_(s), rule_(s_), g_(s.seed), d_(d), guess_(std::move(g)), out_(s.done) {
  if (s_.prefix.empty() || s_.from < 0 || s_.to <= s_.from || s_.to > m.cfg().vocab) FAIL("a stage of a song: %zu tokens before it, ids %d to %d", s_.prefix.size(), s_.from, s_.to);
  for (int t : s_.stops) if (t < 0 || t >= m.cfg().vocab) FAIL("a stage of a song ends with token %d", t);
  if ((d_ || guess_) && !rule_.candidates()) FAIL("guesses need a top_k of at most 900 or so");
  std::vector<int> t(s_.prefix);
  t.insert(t.end(), out_.begin(), out_.end());
  if ((int)t.size() >= m.max_ctx()) FAIL("%zu tokens do not fit the planner's context of %d", t.size(), m.max_ctx());
  read(t);
}

SongWriter::~SongWriter() { if (slot_ >= 0) m_.free_slot(slot_); }

namespace {
struct Tapped {  // the drafter reads along with the passes of a scope
  Model& m;
  Tapped(Model& m, Drafter* d) : m(m) { m.taps = d ? &d->taps() : nullptr; }
  ~Tapped() { m.taps = nullptr; }
};
}  // namespace

void SongWriter::read(const std::vector<int>& t) {
  Timer w;
  slot_ = m_.alloc_slot();
  if (slot_ < 0) FAIL("no free sequence of the planner");
  if (d_) d_->reset();
  const Tapped on(m_, d_);
  constexpr size_t kChunk = 2048;
  for (size_t a = 0; a + 1 < t.size();) {
    const size_t n = std::min(kChunk, t.size() - 1 - a);
    Item it;
    it.slot = slot_;
    it.tokens.assign(t.begin() + (ptrdiff_t)a, t.begin() + (ptrdiff_t)(a + n));
    it.logits = 0;
    m_.forward({it});
    if (d_) d_->feed((int)n);
    a += n;
  }
  last_ = t.back();
  stats.read_ms += w.ms();
}

void SongWriter::rewind(int n, uint64_t seed) {
  out_.resize((size_t)n);
  g_.seed(seed);
  stop_ = -1;
  queue_.clear();
  m_.free_slot(slot_);
  slot_ = -1;
  std::vector<int> t(s_.prefix);
  t.insert(t.end(), out_.begin(), out_.end());
  read(t);
}

std::vector<Model::RunCand> SongWriter::rows(const std::vector<int>& t) {
  Item it;
  it.slot = slot_;
  it.tokens = t;
  it.logits = t.size() > 1 ? 2 : 1;
  if (const int K = rule_.candidates()) {
    const Model::Run r = rule_.run();
    std::vector<Model::RunCand> b = m_.forward_run({it}, r, std::min(K, r.n + r.lo % kern::kFragRows));  // (with the head's rows in front of the run)
    for (Model::RunCand& c : b) for (int& i : c.idx) i = i >= 0 && i < r.n ? r.lo + i : -1;
    return b;
  }
  const std::vector<float> lg = m_.forward({it});
  std::vector<Model::RunCand> b(1);
  b[0].val = lg;
  for (int i = 0; i < (int)lg.size(); i++) b[0].idx.push_back(i);
  return b;
}

void SongWriter::draw(Model::RunCand& c, const std::vector<int>& recent, std::vector<int>& ids, std::vector<double>& p) const {
  std::vector<std::pair<float, int>> v;
  for (size_t i = 0; i < c.val.size(); i++) if (c.idx[i] >= 0) v.push_back({c.val[i], c.idx[i]});
  rule_.apply(v, recent, ids, p);
}

void SongWriter::step() {
  const Tapped on(m_, d_);
  std::vector<Model::RunCand> c = rows({last_});
  if (d_) d_->feed(1);
  std::vector<int> ids;
  std::vector<double> p;
  draw(c[0], out_, ids, p);
  queue_.push_back(ids[(size_t)song_draw(p, g_)]);
}

void SongWriter::round(int n) {
  std::vector<SongLaw> q;
  std::vector<int> so(out_), d;
  if (guess_) {
    d = guess_(out_, n);
    if ((int)d.size() > n) d.resize((size_t)n);
    for (int t : d) q.push_back({{t}, {1.0}});
  } else {
    const int lo = rule_.run().lo, hi = lo + rule_.run().n;
    bool over = false;
    d = d_->draft(last_, n, std::min(rule_.candidates(), hi - lo + lo % kern::kFragRows), [&](int, Model::RunCand& c) {
      if (over) return -1;
      for (int& i : c.idx) i = i >= 0 && i < hi - lo ? lo + i : -1;
      SongLaw l;
      draw(c, so, l.ids, l.p);
      const int t = l.ids[(size_t)song_draw(l.p, g_)];
      q.push_back(std::move(l));
      so.push_back(t);
      over = std::find(s_.stops.begin(), s_.stops.end(), t) != s_.stops.end();  // (nothing comes behind the end)
      return t;
    });
  }
  if (d.empty()) return step();
  std::vector<int> t{last_};
  t.insert(t.end(), d.begin(), d.end());
  m_.try_rows(slot_);
  const Tapped on(m_, d_);
  std::vector<Model::RunCand> c = rows(t);
  so = out_;
  size_t a = 0;
  int last = -1;
  for (;; a++) {
    SongLaw p;
    draw(c[a], so, p.ids, p.p);
    if (a == d.size()) {
      last = p.ids[(size_t)song_draw(p.p, g_)];
      break;
    }
    if (!song_keep(p, q[a], d[a], g_, last)) break;
    so.push_back(d[a]);
  }
  m_.keep_rows((int)a + 1);
  if (d_) d_->feed((int)a + 1);
  queue_.assign(d.begin(), d.begin() + (ptrdiff_t)a);
  queue_.push_back(last);
  stats.rounds++;
  stats.guesses += (int)d.size();
  stats.kept += (int)a;
  // a drafter that does not pay for itself rests a while (told by what stayed, never by the clock: a seed stays a seed)
  if (d_) {
    tried_++;
    stayed_ += (int)a;
    if (tried_ == kWatch) {
      if (stayed_ < kWatch * kWorth) plain_ = 8 * kWatch;
      tried_ = stayed_ = 0;
    }
  }
}

int SongWriter::next() {
  if (stop_ >= 0 || (int)out_.size() >= s_.limit) return -1;
  if (queue_.empty()) {
    const int room = m_.max_ctx() - m_.slot_len(slot_);
    if (room < 2) return -1;
    Timer w;
    const int n = std::min({kGuesses, s_.limit - (int)out_.size() - 1, room - 2});
    if (plain_ > 0) plain_--, step();
    else if ((d_ || guess_) && n > 0) round(n);
    else step();
    stats.steps++;
    stats.write_ms += w.ms();
  }
  const int t = queue_.front();
  queue_.erase(queue_.begin());
  last_ = queue_.empty() ? t : last_;
  if (std::find(s_.stops.begin(), s_.stops.end(), t) != s_.stops.end()) {
    stop_ = t;
    return -1;
  }
  out_.push_back(t);
  return t;
}

// ---------------- the listener ----------------
std::vector<int> song_tokens(Model& m, const std::string& projector, const SongEar& e, const std::vector<float>& latent, const std::function<bool(int, int)>& tell) {
  constexpr int Z = 128;
  const int H = m.cfg().hidden, T = (int)(latent.size() / Z);
  if (T < 1 || latent.size() % Z || e.window < 2 || e.stride < 1 || e.stride > e.window || e.first < 0 || e.first + e.codes > m.cfg().vocab) FAIL("a sound of %zu numbers", latent.size());
  // the projector, on the host: three layers a frame
  std::vector<uint16_t> in((size_t)T * H), answer((size_t)T * H);
  {
    const SafeTensors st(projector);
    std::vector<float> w[3], b[3];
    for (int i = 0; i < 3; i++) w[i] = st.to_f32(strf("net.%d.weight", 2 * i)), b[i] = st.to_f32(strf("net.%d.bias", 2 * i));
    const std::vector<float> mean = st.to_f32("mean"), sd = st.to_f32("std"), slot = st.to_f32("slot");
    if (w[0].size() != (size_t)H * Z || w[1].size() != (size_t)H * H || w[2].size() != (size_t)H * H || mean.size() != Z || sd.size() != Z || (int)slot.size() != H) FAIL("%s goes with another model", projector.c_str());
    parallel_ranges(T, 16, [&](int64_t from, int64_t to) {
      std::vector<float> x(H), y(H);
      for (int64_t t = from; t < to; t++) {
        for (int k = 0; k < Z; k++) x[k] = (latent[(size_t)t * Z + k] - mean[k]) / sd[k];
        for (int i = 0; i < 3; i++) {
          const int K = i ? H : Z;
          for (int n = 0; n < H; n++) {
            const float* const r = &w[i][(size_t)n * K];
            float s[16] = {};
            for (int k = 0; k < K; k += 16) for (int j = 0; j < 16; j++) s[j] += r[k + j] * x[k + j];
            float v = b[i][n];
            for (float q : s) v += q;
            y[n] = i < 2 ? v * 0.5f * (1.f + (float)std::erf((double)(v * 0.70710678f))) : v;
          }
          std::swap(x, y);
        }
        for (int n = 0; n < H; n++) in[(size_t)t * H + n] = f2bf(x[n]), answer[(size_t)t * H + n] = f2bf(bf2f(in[(size_t)t * H + n]) + bf2f(f2bf(slot[n])));
      }
    });
  }
  std::vector<int> starts{0};
  if (T > e.window) {
    starts.clear();
    for (int s = 0; s < T - e.window; s += e.stride) starts.push_back(s);
    starts.push_back(T - e.window);
  }
  std::vector<int> out((size_t)T);
  std::vector<float> votes;            // of the frames that the next window has too: [frames][codes]
  Model::Run run;
  run.plain = true;
  run.lo = e.first;
  run.n = e.codes;
  for (size_t i = 0; i < starts.size(); i++) {
    const int s = starts[i], n = std::min(e.window, T - s), done = i + 1 < starts.size() ? starts[i + 1] - s : n, had = (int)(votes.size() / (size_t)e.codes);
    const int a = m.soft_add({in.begin() + (ptrdiff_t)s * H, in.begin() + (ptrdiff_t)(s + n) * H}), b = m.soft_add({answer.begin() + (ptrdiff_t)s * H, answer.begin() + (ptrdiff_t)(s + n) * H});
    std::vector<int> t(e.head);
    for (int k = 0; k < n; k++) t.push_back(a - k);
    t.insert(t.end(), e.tail.begin(), e.tail.end());
    const int at = (int)t.size();
    for (int k = 0; k < n; k++) t.push_back(b - k);
    if ((int)t.size() > m.max_ctx()) FAIL("%zu rows do not fit the planner's context of %d", t.size(), m.max_ctx());
    const int slot = m.alloc_slot();
    if (slot < 0) FAIL("no free sequence of the planner");
    std::vector<float> next((size_t)(n - done) * e.codes);
    bool on = true;
    for (int p = 0; p < (int)t.size() && on;) {
      const int c = std::min(2048, (int)t.size() - p), first = std::max(0, at - p);
      Item it;
      it.slot = slot;
      it.tokens.assign(t.begin() + p, t.begin() + p + c);
      it.logits = 0;
      if (first < c) {
        it.logits = 3;
        for (int r = first; r < c; r++) it.at.push_back(r);
      }
      const int f0 = p + first - at;   // the frame of the first of these
      run.rows = [&](const float* v, int64_t ld, int r0, int rows) {
        const std::vector<float> h = download<float>(v, (size_t)((rows - 1) * ld + e.codes));
        parallel_ranges(rows, 8, [&](int64_t from, int64_t to) {
          std::vector<float> l((size_t)e.codes);
          for (int64_t r = from; r < to; r++) {
            const int f = f0 + r0 + (int)r;
            const float* x = &h[(size_t)(r * ld)];
            if (f < had || f >= done) {  // (else only this window votes: its best is the best)
              const float top = *std::max_element(x, x + e.codes), weight = (float)std::min({f + 1, n - f, e.edge});
              double sum = 0;
              for (int k = 0; k < e.codes; k++) sum += (float)std::exp((double)(x[k] - top));
              const float z = top + (float)std::log(sum);
              for (int k = 0; k < e.codes; k++) l[k] = (x[k] - z) * weight + (f < had ? votes[(size_t)f * e.codes + k] : 0.f);
              x = l.data();
              if (f >= done) std::copy(l.begin(), l.end(), next.begin() + (ptrdiff_t)(f - done) * e.codes);
            }
            if (f < done) out[(size_t)(s + f)] = (int)(std::max_element(x, x + e.codes) - x);
          }
        });
      };
      if (it.logits) m.forward_run({it}, run, 1);
      else m.forward({it});
      p += c;
      on = !tell || tell(s + std::max(0, std::min(done, p - at)), T);
    }
    m.free_slot(slot);
    m.soft_drop(a);
    m.soft_drop(b);
    if (!on) return {};
    votes = std::move(next);
  }
  return out;
}

std::shared_ptr<const std::vector<std::string>> tokenizer_texts(const std::string& path) {
  static std::pair<std::string, std::shared_ptr<const std::vector<std::string>>> kept;
  static std::mutex mu;
  std::lock_guard<std::mutex> lk(mu);
  if (kept.first == path && kept.second) return kept.second;
  std::ifstream f(path, std::ios::binary);
  if (!f) FAIL("cannot open %s", path.c_str());
  const nlohmann::json j = nlohmann::json::parse(f);
  // GPT-2's alphabet: 188 bytes stand for themselves, the others for the characters from 256 on
  std::map<uint32_t, char> byte;
  for (int b = 0, k = 0; b < 256; b++) {
    const bool own = (b >= 33 && b <= 126) || (b >= 161 && b <= 172) || (b >= 174 && b <= 255);
    byte[own ? (uint32_t)b : (uint32_t)(256 + k++)] = (char)b;
  }
  auto t = std::make_shared<std::vector<std::string>>();
  const auto at = [&](size_t id) -> std::string& { if (t->size() <= id) t->resize(id + 1); return (*t)[id]; };
  for (auto& [text, id] : j.at("model").at("vocab").items()) {
    std::string s;
    for (size_t i = 0; i < text.size();) {
      const uint8_t c = (uint8_t)text[i];
      const int n = c < 0x80 ? 1 : c < 0xe0 ? 2 : c < 0xf0 ? 3 : 4;
      uint32_t u = n == 1 ? c : c & (0xff >> (n + 1));
      for (int k = 1; k < n && i + k < text.size(); k++) u = u << 6 | ((uint8_t)text[i + k] & 0x3f);
      if (auto it = byte.find(u); it != byte.end()) s += it->second;
      else s += text.substr(i, n);
      i += n;
    }
    at(id.get<size_t>()) = s;
  }
  for (auto& a : j.value("added_tokens", nlohmann::json::array())) at(a.at("id").get<size_t>()) = a.at("content").get<std::string>();
  kept = {path, t};
  return t;
}

}  // namespace korat::llm
