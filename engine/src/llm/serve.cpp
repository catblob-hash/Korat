// korat-llm serve: continuous-batching generation loop over a JSON-lines protocol (stdin -> stdout), the LLM
// counterpart of korat-engine's protocol. Tokenisation, chat templates and HTTP belong to the caller.
//   in : {"op":"generate","id":"r1","tokens":[...],"max_tokens":256,"temperature":0.7,"top_p":0.8,"top_k":20,
//         "min_p":0,"presence_penalty":0,"repetition_penalty":1,"stop":[248044],"seed":1}
//        optional "cache_at":[n, ...]: prompt positions to save as prefixes (Model prefix cache), e.g. where the next
//        turn of a conversation diverges from this prompt
//        {"op":"cancel","id":"r1"}   {"op":"stats"}   {"op":"quit"}
//   out: {"id":"r1","tokens":[...]}            new tokens (one line per step and request)
//        {"id":"r1","done":"stop"|"length"|"cancel","prompt_tokens":N,"cached_tokens":C,"completion_tokens":M,
//         "ttft_ms":..,"tok_s":..}   (cached_tokens: prompt tokens taken from a saved prefix)
//        {"error":"..."}
// Each pass decodes one token for every running sequence and fills the rest of a token budget (--chunk) with prefill
// chunks of the admitted requests in arrival order; while sequences are decoding, at most --decode-chunk (512) prompt
// tokens go into a pass (a pass is one inter-token gap of every decoding sequence). A request is admitted when a slot
// is free and the K / V pool
// can hold its whole prompt next to the prompts still being prefilled (plus a page of growth per decoding sequence);
// when decoding runs the pool dry the most recently admitted request is preempted: its pages are returned and it is
// re-prefilled (prompt + generated tokens) when there is room again. An admitted request starts from the longest
// saved prefix of its prompt; saved prefixes give their pages back (least recently used first) before anything is
// preempted.
#include "llm/serve.h"
#include "core/os.h"
#include <cinttypes>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <deque>
#include <map>
#include <nlohmann/json.hpp>
#include <random>
#include <set>
#include "llm/moe.h"

namespace korat::llm {

using json = nlohmann::json;

namespace {

// prefix-cache positions below this are ignored: the pass boundary they need costs more than they save
constexpr int kMinCachePos = 256;
// Long prompts are also saved without a cache_at position (a repeated long document): at a prefill chunk's end at
// least this far in, once the rest of the prompt fits one more chunk; the request keeps only its latest such entry.
// A save is a ~50 MB snapshot copy on the stream (9B), about 2 ms.
constexpr int kAutoCachePos = 2048;

struct Req {
  std::string id;
  std::vector<int> prompt;
  int max_tokens = 256;
  float temperature = 0.7f, top_p = 0.8f, min_p = 0.f;
  int top_k = 20;
  float presence = 0.f, repetition = 1.f;
  std::set<int> stop;
  std::mt19937_64 rng;
  // state
  int slot = -1;
  int fed = 0;                  // prompt tokens already prefilled
  std::vector<int> orig;        // the request's prompt (prompt = orig + generated tokens after a preemption)
  bool resume = false;          // re-prefill after a preemption: the last generated token is the next input
  int64_t order = 0;               // admission order
  std::vector<int> out;
  std::map<int, int> counts;    // generated token counts (presence penalty)
  std::set<int> seen;           // prompt + generated (repetition penalty)
  double t0 = 0, t_first = 0;
  bool cancelled = false;
  bool pool_full = false;       // ended because the K / V pool could not grow
  std::vector<int> cache_at;    // prompt positions to save as prefixes (ascending)
  uint64_t auto_saved = 0;      // id of this request's automatic prefix entry
  int cached = -1;              // prompt tokens from a saved prefix at the first admission
};

double now_ms() {
  return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

// sample from the K best candidates (already penalised on the GPU)
int sample_cand(Req& r, const Model::Cand& c) {
  const int K = (int)c.val.size();
  std::vector<int> o(K);
  for (int i = 0; i < K; i++) o[i] = i;
  std::sort(o.begin(), o.end(), [&](int a, int b) { return c.val[a] > c.val[b] || (c.val[a] == c.val[b] && c.idx[a] < c.idx[b]); });
  if (r.temperature <= 0.f) return c.idx[o[0]];
  const int k = r.top_k > 0 ? std::min(r.top_k, K) : K;
  std::vector<double> p(k);
  const double mx = c.val[o[0]];
  double sum = 0;
  for (int i = 0; i < k; i++) sum += p[i] = std::exp((c.val[o[i]] - mx) / r.temperature);
  for (auto& v : p) v /= sum;
  int n = k;
  if (r.min_p > 0.f)
    while (n > 1 && p[n - 1] < r.min_p * p[0]) n--;
  if (r.top_p < 1.f) {
    double acc = 0;
    for (int i = 0; i < n; i++) {
      acc += p[i];
      if (acc >= r.top_p) { n = i + 1; break; }
    }
  }
  double tot = 0;
  for (int i = 0; i < n; i++) tot += p[i];
  std::uniform_real_distribution<double> U(0.0, tot);
  double u = U(r.rng);
  for (int i = 0; i < n; i++) {
    u -= p[i];
    if (u <= 0) return c.idx[o[i]];
  }
  return c.idx[o[n - 1]];
}

// penalties of a request as per-token (a, b, c): repetition on every seen token, presence on generated ones
void penalties(const Req& r, Item& it) {
  if (r.repetition != 1.f)
    for (int t : r.seen) {
      it.pen_tok.push_back(t);
      it.pen_a.push_back(1.f / r.repetition);
      it.pen_b.push_back(r.repetition);
      it.pen_c.push_back(r.presence != 0.f && r.counts.count(t) ? -r.presence : 0.f);
    }
  else if (r.presence != 0.f)
    for (auto& [t, n] : r.counts) {
      it.pen_tok.push_back(t);
      it.pen_a.push_back(1.f);
      it.pen_b.push_back(1.f);
      it.pen_c.push_back(-r.presence);
    }
}

[[maybe_unused]] int sample(Req& r, const float* lg, int V) {
  // penalties on a copy of the touched entries only
  std::vector<std::pair<int, float>> fix;
  if (r.repetition != 1.f)
    for (int t : r.seen) {
      float v = lg[t];
      v = v > 0 ? v / r.repetition : v * r.repetition;
      fix.push_back({t, v});
    }
  std::vector<float> tmp;
  const float* l = lg;
  if (!fix.empty() || (r.presence != 0.f && !r.counts.empty())) {
    tmp.assign(lg, lg + V);
    for (auto& [t, v] : fix) tmp[t] = v;
    if (r.presence != 0.f)
      for (auto& [t, c] : r.counts) tmp[t] -= r.presence;
    l = tmp.data();
  }
  if (r.temperature <= 0.f) return (int)(std::max_element(l, l + V) - l);
  // top-k candidates
  const int k = r.top_k > 0 ? std::min(r.top_k, V) : std::min(V, 1024);
  std::vector<int> idx(V);
  for (int i = 0; i < V; i++) idx[i] = i;
  std::partial_sort(idx.begin(), idx.begin() + k, idx.end(), [&](int a, int b) { return l[a] > l[b]; });
  idx.resize(k);
  std::vector<double> p(k);
  const double mx = l[idx[0]];
  double sum = 0;
  for (int i = 0; i < k; i++) sum += p[i] = std::exp((l[idx[i]] - mx) / r.temperature);
  for (auto& v : p) v /= sum;
  // min-p, top-p
  int n = k;
  if (r.min_p > 0.f)
    while (n > 1 && p[n - 1] < r.min_p * p[0]) n--;
  if (r.top_p < 1.f) {
    double c = 0;
    for (int i = 0; i < n; i++) {
      c += p[i];
      if (c >= r.top_p) { n = i + 1; break; }
    }
  }
  double tot = 0;
  for (int i = 0; i < n; i++) tot += p[i];
  std::uniform_real_distribution<double> U(0.0, tot);
  double u = U(r.rng);
  for (int i = 0; i < n; i++) {
    u -= p[i];
    if (u <= 0) return idx[i];
  }
  return idx[n - 1];
}

void emit(const json& j) {
  const std::string s = j.dump() + "\n";
  fwrite(s.data(), 1, s.size(), stdout);
  fflush(stdout);
}

}  // namespace

int serve(Model& m, int chunk, int decode_chunk) {
  std::deque<std::unique_ptr<Req>> waiting;
  std::vector<std::unique_ptr<Req>> running;
  std::string buf;
  bool quit = false;
  int64_t steps = 0, tokens_out = 0, admitted = 0, preempted = 0;
  emit({{"ready", true}, {"model", m.desc()}});
  auto handle = [&](const std::string& line) {
    if (line.empty()) return;
    json j;
    try {
      j = json::parse(line);
    } catch (...) {
      emit({{"error", "bad json"}});
      return;
    }
    const std::string op = j.value("op", "");
    if (op == "quit") quit = true;
    else if (op == "stats") {
      json s = {{"steps", steps}, {"tokens_out", tokens_out}, {"running", running.size()}, {"waiting", waiting.size()},
                {"kv_pages_free", m.free_pages()}, {"kv_pages", m.total_pages()}, {"preempted", preempted}};
      if (m.prefix_enabled()) {
        const Model::PrefixStats p = m.prefix_stats();
        s["prefix"] = {{"entries", p.entries}, {"capacity", p.capacity}, {"pages", p.pages}, {"hits", p.hits},
                       {"hit_tokens", p.hit_tokens}, {"saves", p.saves}, {"evictions", p.evictions}};
      }
      if (m.moe()) s["moe"] = m.moe()->stats().str();
      emit({{"stats", s}});
    } else if (op == "cancel") {
      const std::string id = j.value("id", "");
      for (auto& r : running)
        if (r->id == id) r->cancelled = true;
      for (auto it = waiting.begin(); it != waiting.end(); ++it)
        if ((*it)->id == id) {
          emit({{"id", id}, {"done", "cancel"}});
          waiting.erase(it);
          break;
        }
    } else if (op == "generate") {
      auto r = std::make_unique<Req>();
      r->id = j.value("id", "");
      r->prompt = j.value("tokens", std::vector<int>());
      if (r->prompt.empty()) {
        emit({{"id", r->id}, {"error", "empty prompt"}});
        return;
      }
      if ((int)r->prompt.size() >= m.max_ctx()) {
        emit({{"id", r->id}, {"error", strf("prompt of %zu tokens does not fit the context (%d)", r->prompt.size(), m.max_ctx())}});
        return;
      }
      r->max_tokens = j.value("max_tokens", 256);
      r->temperature = j.value("temperature", 0.7f);
      r->top_p = j.value("top_p", 0.8f);
      r->top_k = j.value("top_k", 20);
      r->min_p = j.value("min_p", 0.f);
      r->presence = j.value("presence_penalty", 0.f);
      r->repetition = j.value("repetition_penalty", 1.f);
      for (int t : j.value("stop", std::vector<int>())) r->stop.insert(t);
      if (!j.contains("stop"))
        for (int t : m.cfg().eos) r->stop.insert(t);
      r->rng.seed(j.value("seed", (uint64_t)std::random_device{}()));
      for (int t : r->prompt) r->seen.insert(t);
      if (m.prefix_enabled())  // (otherwise the chunks are not cut there)
        for (int p : j.value("cache_at", std::vector<int>()))
          if (p >= kMinCachePos && p <= (int)r->prompt.size()) r->cache_at.push_back(p);
      std::sort(r->cache_at.begin(), r->cache_at.end());
      r->cache_at.erase(std::unique(r->cache_at.begin(), r->cache_at.end()), r->cache_at.end());
      r->orig = r->prompt;
      r->t0 = now_ms();
      waiting.push_back(std::move(r));
    } else {
      emit({{"error", "unknown op " + op}});
    }
  };
  while (!quit) {
    // input: block only when idle
    const bool idle = running.empty() && waiting.empty();
    if (os::stdin_ready(idle ? -1 : 0)) {
      char tmp[65536];
      const int64_t n = os::read_stdin(tmp, sizeof tmp);
      if (n <= 0) break;
      buf.append(tmp, n);
      size_t p;
      while ((p = buf.find('\n')) != std::string::npos) {
        handle(buf.substr(0, p));
        buf.erase(0, p + 1);
      }
      continue;
    }
    // one pass: every decoding sequence + prefill chunks up to the token budget
    const int P = m.page_size();
    auto pages_of = [&](int64_t n) { return (n + P - 1) / P; };
    // pages still owed to admitted prompts
    auto owed = [&]() {
      int64_t o = 0;
      for (auto& r : running)
        if (!r->cancelled && r->fed < (int)r->prompt.size())
          o += pages_of(r->prompt.size()) - pages_of(m.slot_len(r->slot));
      return o;
    };
    auto newest = [&]() {
      Req* v = nullptr;
      for (auto& r : running)
        if (!r->cancelled && (!v || r->order > v->order)) v = r.get();
      return v;
    };
    auto preempt = [&](Req* v) {
      m.free_slot(v->slot);
      v->slot = -1;
      v->fed = 0;
      v->prompt = v->orig;
      if (!v->out.empty()) {
        v->prompt.insert(v->prompt.end(), v->out.begin(), v->out.end() - 1);
        v->resume = true;
      }
      preempted++;
      for (auto it = running.begin(); it != running.end(); ++it)
        if (it->get() == v) {
          waiting.push_front(std::move(*it));
          running.erase(it);
          break;
        }
    };
    std::vector<Item> items;
    std::vector<Req*> who;
    std::vector<Req*> saves, auto_saves;  // prefill chunks that end at a position to save
    int budget = chunk;
    // decoding sequences (oldest first, so preemption takes the newest)
    std::sort(running.begin(), running.end(), [](auto& a, auto& b) { return a->order < b->order; });
    for (size_t k = 0; k < running.size(); k++) {
      Req* r = running[k].get();
      if (r->cancelled || r->fed < (int)r->prompt.size()) continue;
      if (m.slot_len(r->slot) + 1 >= m.max_ctx()) continue;  // finished below ("length")
      bool self = false;
      if (m.pages_needed(r->slot, 1) > m.free_pages()) m.prefix_evict(m.pages_needed(r->slot, 1));
      while (m.pages_needed(r->slot, 1) > m.free_pages()) {
        Req* v = newest();  // running is in admission order: r is the newest only when it is last
        if (v != r) { preempt(v); continue; }
        if (running.size() == 1) r->pool_full = true;  // alone and still no room: end it
        else preempt(r);
        self = true;
        break;
      }
      if (self) continue;
      Item it;
      it.slot = r->slot;
      it.tokens = {r->out.back()};
      it.logits = 1;
      penalties(*r, it);
      items.push_back(it);
      who.push_back(r);
      budget--;
    }
    // sequences decoding: at most decode_chunk prompt tokens, rounded up so that the pass fills whole 256-row GEMM
    // tiles (the decode rows ride in the same GEMMs: 64 decoders + 512 prompt tokens would pad 576 rows to 768)
    if (!items.empty() && decode_chunk > 0) {
      const int nd = (int)items.size();
      budget = std::min(budget, (nd + decode_chunk + 255) / 256 * 256 - nd);
    }
    // admit waiting requests while their prompts fit (the pages of a reused prefix's full pages are shared)
    while (!waiting.empty()) {
      Req* r = waiting.front().get();
      int64_t ndec = 0;
      for (auto& q : running) ndec += !q->cancelled && q->fed >= (int)q->prompt.size();
      Model::PrefixHit hit = m.prefix_lookup(r->prompt);
      int64_t need = pages_of(r->prompt.size()) - hit.n / P + owed() + ndec;
      if (need > m.free_pages()) m.prefix_evict(need, hit.entry);
      if (need > m.free_pages() && running.empty()) {  // alone: every saved prefix may go
        m.prefix_evict(need + hit.n / P);
        hit = m.prefix_lookup(r->prompt);
        need = pages_of(r->prompt.size()) - hit.n / P;
      }
      if (need > m.free_pages()) {
        if (running.empty()) {  // can never fit
          emit({{"id", r->id}, {"error", strf("prompt of %zu tokens does not fit the K / V pool (%" PRId64 " tokens)",
                                               r->prompt.size(), m.total_pages() * P)}});
          waiting.pop_front();
          continue;
        }
        break;
      }
      const int s = m.alloc_slot();
      if (s < 0) break;
      if (hit.entry >= 0) m.prefix_restore(s, hit.entry);
      r->fed = hit.n;
      if (r->cached < 0) r->cached = hit.n;
      r->slot = s;
      r->order = ++admitted;
      running.push_back(std::move(waiting.front()));
      waiting.pop_front();
    }
    // prefill chunks in admission order
    for (auto& rp : running) {
      Req* r = rp.get();
      if (budget <= 0) break;
      if (r->cancelled || r->fed >= (int)r->prompt.size()) continue;
      int n = std::min(budget, (int)r->prompt.size() - r->fed);
      for (int c : r->cache_at)  // end the chunk at the next position to save
        if (c > r->fed && c < r->fed + n) { n = c - r->fed; break; }
      if (n > 0 && m.pages_needed(r->slot, n) > m.free_pages()) m.prefix_evict(m.pages_needed(r->slot, n));
      while (n > 0 && m.pages_needed(r->slot, n) > m.free_pages()) n = std::max(0, (n - 1) / P * P);
      if (n <= 0) continue;
      Item it;
      it.slot = r->slot;
      it.tokens.assign(r->prompt.begin() + r->fed, r->prompt.begin() + r->fed + n);
      r->fed += n;
      budget -= n;
      if (std::binary_search(r->cache_at.begin(), r->cache_at.end(), r->fed)) saves.push_back(r);
      else if (m.prefix_enabled() && r->fed >= kAutoCachePos && r->fed < (int)r->prompt.size() &&
               (int)r->prompt.size() - r->fed <= chunk)
        auto_saves.push_back(r);
      const bool last = r->fed == (int)r->prompt.size();
      it.logits = last && !r->resume ? 1 : 0;
      if (last) r->resume = false;
      if (it.logits) penalties(*r, it);
      items.push_back(it);
      who.push_back(it.logits ? r : nullptr);
    }
    if (items.empty()) {
      // nothing can run: prefills wait for pages that only a preemption frees
      Req* v = newest();
      if (v && running.size() > 1) preempt(v);
      else if (v) {
        emit({{"id", v->id}, {"error", "K / V pool too small for this request"}});
        v->cancelled = true;
        v->pool_full = true;
      }
      if (!v) continue;
    }
    std::vector<Model::Cand> lg;
    if (!items.empty()) {
      try {
        lg = m.forward_topk(items, 256);
      } catch (const std::exception& e) {
        emit({{"error", e.what()}});
        for (auto& r : running) {
          emit({{"id", r->id}, {"done", "error"}});
          m.free_slot(r->slot);
        }
        running.clear();
        continue;
      }
      steps++;
      for (Req* r : saves) m.prefix_save(r->slot, std::vector<int>(r->prompt.begin(), r->prompt.begin() + r->fed));
      for (Req* r : auto_saves) {
        const uint64_t id = m.prefix_save(r->slot, std::vector<int>(r->prompt.begin(), r->prompt.begin() + r->fed));
        if (id && r->auto_saved && r->auto_saved != id) m.prefix_forget(r->auto_saved);
        if (id) r->auto_saved = id;
      }
    }
    // sample
    size_t row = 0;
    for (Req* r : who) {
      if (!r) continue;
      const int t = sample_cand(*r, lg[row]);
      row++;
      if (r->out.empty()) r->t_first = now_ms();
      r->out.push_back(t);
      r->counts[t]++;
      r->seen.insert(t);
      tokens_out++;
      emit({{"id", r->id}, {"tokens", {t}}});
    }
    // finish
    for (auto it = running.begin(); it != running.end();) {
      Req& r = **it;
      const char* why = nullptr;
      if (r.pool_full) why = "length";
      else if (r.cancelled) why = "cancel";
      else if (!r.out.empty() && r.stop.count(r.out.back())) why = "stop";
      else if ((int)r.out.size() >= r.max_tokens) why = "length";
      else if (m.slot_len(r.slot) + 1 >= m.max_ctx()) why = "length";
      if (!why) {
        ++it;
        continue;
      }
      const double t = now_ms();
      const double dec = r.out.size() > 1 ? (r.out.size() - 1) / ((t - r.t_first) / 1000.0) : 0.0;
      emit({{"id", r.id}, {"done", why}, {"prompt_tokens", r.orig.size()}, {"cached_tokens", std::max(0, r.cached)},
            {"completion_tokens", r.out.size()},
            {"ttft_ms", r.t_first ? r.t_first - r.t0 : 0.0}, {"tok_s", dec}});
      m.free_slot(r.slot);
      it = running.erase(it);
    }
  }
  return 0;
}

}  // namespace korat::llm
