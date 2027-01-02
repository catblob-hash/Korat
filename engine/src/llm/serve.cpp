// korat-llm serve: continuous-batching generation loop over a JSON-lines protocol (stdin -> stdout), the LLM
// counterpart of korat-engine's protocol. Tokenisation, chat templates and HTTP belong to the caller.
//   in : {"op":"generate","id":"r1","tokens":[...],"max_tokens":256,"temperature":0.7,"top_p":0.8,"top_k":20,
//         "min_p":0,"presence_penalty":0,"repetition_penalty":1,"stop":[248044],"seed":1}
//        optional "cache_at":[n, ...]: prompt positions to save as prefixes (Model prefix cache), e.g. where the next
//        turn of a conversation diverges from this prompt
//        optional "media":[{"image":"<file>","w":W,"h":H}, {"video":"<file>","w":W,"h":H,"n":frames}, ..]: pictures and videos (8-bit RGB)
//        for the prompt's placeholder tokens, one token each (media.h: the formats, what the prompt has around them, the sizes a request may ask for).
//        Its files are read when the request comes. "prompt_tokens" counts the rows they give; "cache_at" counts the tokens as they were sent
//        optional "lora":{"name":strength, ..}: adapters the engine was started with (--lora NAME=PATH) for this request
//        optional sampling (sample.h): "frequency_penalty", "repeat_last_n", "logit_bias":[[token, x], ..], "min_tokens", "typical_p", "top_n_sigma", "xtc_probability", "xtc_threshold",
//        "dry_multiplier", "dry_base", "dry_allowed_length", "dry_penalty_last_n", "dry_break":[[tokens], ..], "dynatemp_range", "dynatemp_exponent", "mirostat", "mirostat_tau", "mirostat_eta"
//        optional "logprobs":n: each line of tokens has "logprobs":[[x, [[token, x], ..n]], ..] beside them, the logarithms of the model's own probabilities (no sampler in them)
//        optional "prompt_logprobs":n: the same of every token of the prompt but the first, before the first token: {"id","prompt_logprobs":[[x, [[token, x], ..n]], ..]}. No saved prefix is used
//        optional "grammar":{"text":GBNF (grammar.h), "after":token, "again":b}: the answer's shape, from its start or from behind the first (again: each) such token on. Needs "vocab"
//        optional "think":{"open":t,"close":t,"in":b,"most":n,"then":[tokens]}: at most n tokens of thinking (in: the prompt has opened it), then these come, whatever the model says
//        optional "also":[{"id":"r2","seed":2}, ..]: further answers to the same prompt; each ends with a line of its own
//        {"op":"vocab","file":"<file>"}: the tokens' texts (grammar.h Vocab), once
//        {"op":"rows","id":"r1","media":[{"image":"","w":W,"h":H}, {"video":"","w":..,"h":..,"n":..}, ..]}: how many rows each would give, from the
//        sizes alone; answered with {"id","done":"stop","rows":[n, ..]}
//        {"op":"cancel","id":"r1"}   {"op":"stats"}   {"op":"quit"}
//   out: {"id":"r1","tokens":[...]}            new tokens (one line per step and request)
//        {"id":"r1","done":"stop"|"length"|"cancel","prompt_tokens":N,"cached_tokens":C,"completion_tokens":M,
//         "ttft_ms":..,"tok_s":..,"passes":P}   (passes: of the model for this answer; fewer than its tokens where guesses held: --spec. cached_tokens: prompt tokens taken from a saved prefix; "media_ms": what its pictures took in the encoder)
//        {"error":"..."}
// Each pass decodes one token for every running sequence and fills the rest of a token budget (--chunk) with prefill
// chunks of the admitted requests in arrival order; while sequences are decoding, at most --decode-chunk (512) prompt
// tokens go into a pass (a pass is one inter-token gap of every decoding sequence). A request is admitted when a slot
// is free and the K / V pool
// can hold its whole prompt next to the prompts still being prefilled (plus a page of growth per decoding sequence);
// when decoding runs the pool dry the most recently admitted request is preempted: its pages are returned and it is
// re-prefilled (prompt + generated tokens) when there is room again. An admitted request starts from the longest
// saved prefix of its prompt; saved prefixes give their pages back (least recently used first) before anything is
// preempted. With --spec, each sequence that decodes gets a few guesses at its next tokens first; they go through the model in the same pass and those that hold are taken: the answer is
// the one without them (spec.cpp), and SpecPlan sets how many. A request's pictures go through the encoder before it is admitted, a pass of the encoder between two passes of the others; what a saved prefix covers does not
// go through it at all.
#include "llm/serve.h"
#include "llm/media.h"
#include "core/os.h"
#include <cinttypes>
#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdio>
#include <deque>
#include <fstream>
#include <map>
#include <nlohmann/json.hpp>
#include <random>
#include <set>
#include "llm/moe.h"
#include "llm/sample.h"
#include "llm/spec.h"

namespace korat::llm {

using json = nlohmann::json;

namespace {

// prefix-cache positions below this are ignored: the pass boundary they need costs more than they save
constexpr int kMinCachePos = 256;
// Long prompts are also saved without a cache_at position (a repeated long document): at a prefill chunk's end at
// least this far in, once the rest of the prompt fits one more chunk; the request keeps only its latest such entry.
// A save is a ~50 MB snapshot copy on the stream (9B), about 2 ms.
constexpr int kAutoCachePos = 2048;

// {"name": strength, ..} of the adapters the engine was started with
std::vector<float> strengths(const Model& m, const json& j) {
  if (!j.is_null() && !j.is_object()) FAIL("lora: {\"name\": strength, ..} is wanted");
  const std::vector<std::string> none, &names = m.adapters() ? m.adapters()->names() : none;
  std::vector<float> v(names.size(), 0.f);
  if (j.is_null() && m.adapters()) v = m.adapters()->usual();
  for (auto& [k, x] : j.items()) {
    const auto it = std::find(names.begin(), names.end(), k);
    if (it == names.end()) FAIL("lora: there is no adapter %s", k.c_str());
    v[(size_t)(it - names.begin())] = x.get<float>();
  }
  if (std::all_of(v.begin(), v.end(), [](float x) { return x == 0.f; })) v.clear();  // (as Model::set_lora has it)
  return v;
}

struct Req {
  std::string id;
  std::vector<int> prompt;
  int max_tokens = 256;
  Sampler s;
  // state
  int slot = -1;
  int fed = 0;                  // prompt tokens already prefilled
  std::vector<int> orig;        // the request's prompt (prompt = orig + generated tokens after a preemption)
  bool resume = false;          // re-prefill after a preemption: the last generated token is the next input
  int64_t order = 0;               // admission order
  std::vector<int> out;
  int ahead = 0;                // guesses in this pass
  int place = -1;               // ... whose sequence is this one of those they were made for
  Habit habit;
  int64_t passes = 0;
  std::vector<float> lora;      // "lora": a strength for each adapter (empty: none)
  int plog = -1;                // "prompt_logprobs"
  json plogs = json::array();
  std::vector<std::unique_ptr<Req>> also;  // further answers, until the prompt is read
  double t0 = 0, t_first = 0;
  bool cancelled = false;
  bool failed = false;          // ... with an error that has been said
  bool pool_full = false;       // ended because the K / V pool could not grow
  std::vector<int> cache_at;    // prompt positions to save as prefixes (ascending)
  uint64_t auto_saved = 0;      // id of this request's automatic prefix entry
  Media::Prompt media;          // its pictures; positions (pos) and what further tokens add to theirs (delta)
  double media_ms = 0;
  int cached = -1;              // prompt tokens from a saved prefix at the first admission
  uint64_t bits = 14695981039346656037u;  // (tests, KORAT_SERVE_BITS: of the scores its tokens were drawn from)
};

double now_ms() {
  return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

void emit(const json& j) {
  const std::string s = j.dump() + "\n";
  fwrite(s.data(), 1, s.size(), stdout);
  fflush(stdout);
}

}  // namespace

int serve(Model& m, int chunk, int decode_chunk, Media* media, const SpecOpts& spec) {
  std::deque<std::unique_ptr<Req>> waiting;
  std::vector<std::unique_ptr<Req>> running;
  std::string buf;
  bool quit = false;
  SpecPlan plan_k(spec, m.run_rows(), m.plan_guesses());
  std::shared_ptr<const Vocab> vocab;
  std::deque<std::pair<std::string, std::shared_ptr<Grammar>>> grammars;  // the last ones, with what they have worked out
  auto grammar = [&](const std::string& text) {
    for (auto it = grammars.begin(); it != grammars.end(); ++it)
      if (it->first == text) {
        auto g = *it;
        grammars.erase(it);
        grammars.push_front(g);
        return g.second;
      }
    grammars.push_front({text, std::make_shared<Grammar>(text, vocab)});
    if (grammars.size() > 16) grammars.pop_back();
    return grammars.front().second;
  };
  int64_t steps = 0, tokens_out = 0, admitted = 0, preempted = 0;
  // tokens [from, from + n) of a request's prompt as an item, with their positions where the model has some of its own for pictures (M-RoPE)
  auto part = [](const Req& r, int from, int n, Item& it) {
    it.tokens.assign(r.prompt.begin() + from, r.prompt.begin() + from + n);
    it.pos.clear();
    const std::vector<int>& p = r.media.pos;
    if (p.empty() || (size_t)from * 3 >= p.size()) return;
    for (int i = from; i < from + n; i++)
      for (int a = 0; a < 3; a++) it.pos.push_back((size_t)i * 3 < p.size() ? p[(size_t)i * 3 + a] : i + r.media.delta);
  };
  emit({{"ready", true}, {"model", m.desc()}});
  auto take = [&](const std::string& line) {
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
      if (spec.kind != SpecOpts::Off) s["spec"] = plan_k.str();
      emit({{"stats", s}});
    } else if (op == "cancel") {
      const std::string id = j.value("id", "");
      for (auto* v : {&running}) for (auto& r : *v) if (r->id == id) r->cancelled = true;
      auto drop = [&](Req& r) {  // (an answer that waits for the prompt of another)
        for (auto it = r.also.begin(); it != r.also.end(); ++it)
          if ((*it)->id == id) {
            emit({{"id", id}, {"done", "cancel"}});
            r.also.erase(it);
            return;
          }
      };
      for (auto& r : running) drop(*r);
      for (auto& r : waiting) drop(*r);
      for (auto it = waiting.begin(); it != waiting.end(); ++it)
        if ((*it)->id == id) {
          emit({{"id", id}, {"done", "cancel"}});
          if (!(*it)->also.empty()) {  // (the others need its prompt: one of them has it now)
            Req& a = **it;
            std::unique_ptr<Req> q = std::move(a.also.front());
            a.also.erase(a.also.begin());
            q->prompt = a.prompt; q->orig = a.orig; q->cache_at = a.cache_at; q->media = a.media; q->also = std::move(a.also);
            *it = std::move(q);
          } else {
            waiting.erase(it);
          }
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
      if (*std::min_element(r->prompt.begin(), r->prompt.end()) < 0) {  // (ids below 0 are rows of an encoder: some other request's)
        emit({{"id", r->id}, {"error", "a token below 0"}});
        return;
      }
      if ((int)r->prompt.size() >= m.max_ctx()) {
        emit({{"id", r->id}, {"error", strf("prompt of %zu tokens does not fit the context (%d)", r->prompt.size(), m.max_ctx())}});
        return;
      }
      if (j.contains("media") && !j["media"].empty()) {
        try {
          if (!media) FAIL("the model takes no pictures");
          r->media = media->place(m, r->prompt, j["media"]);
          r->prompt = r->media.ids;
          if ((int)r->prompt.size() >= m.max_ctx()) FAIL("prompt of %zu tokens with its pictures does not fit the context (%d)", r->prompt.size(), m.max_ctx());
        } catch (const std::exception& e) {
          emit({{"id", r->id}, {"error", e.what()}});
          return;
        }
      }
      try {
        r->lora = strengths(m, j.value("lora", json()));
      } catch (const std::exception& e) {
        emit({{"id", r->id}, {"error", e.what()}});
        return;
      }
      r->max_tokens = j.value("max_tokens", 256);
      r->lora = strengths(m, j.value("lora", json()));
      r->plog = j.value("prompt_logprobs", -1);
      r->s.read(j, m.cfg().eos, m.cfg().vocab, vocab, grammar);
      r->s.prompt(r->prompt);
      for (const json& a : j.value("also", json::array())) {
        auto q = std::make_unique<Req>();
        q->id = a.at("id");
        q->max_tokens = r->max_tokens;
        q->t0 = now_ms();
        json k = j;
        if (a.contains("seed")) k["seed"] = a["seed"];
        else k.erase("seed");
        q->s.read(k, m.cfg().eos, m.cfg().vocab, vocab, grammar);
        q->s.prompt(r->prompt);
        r->also.push_back(std::move(q));
      }
      if (m.prefix_enabled())  // (otherwise the chunks are not cut there)
        for (int p : j.value("cache_at", std::vector<int>())) {
          if (!r->media.at.empty()) p = p >= 0 && p < (int)r->media.at.size() ? r->media.at[p] : 0;  // (as sent -> with the rows in place)
          if (p >= kMinCachePos && p <= (int)r->prompt.size()) r->cache_at.push_back(p);
        }
      std::sort(r->cache_at.begin(), r->cache_at.end());
      r->cache_at.erase(std::unique(r->cache_at.begin(), r->cache_at.end()), r->cache_at.end());
      r->orig = r->prompt;
      r->t0 = now_ms();
      waiting.push_back(std::move(r));
    } else if (op == "rows") {
      const std::string id = j.value("id", "");
      try {
        if (!media) FAIL("the model takes no pictures");
        emit({{"id", id}, {"done", "stop"}, {"rows", media->count(j.at("media"))}});
      } catch (const std::exception& e) {
        emit({{"id", id}, {"error", e.what()}});
      }
    } else if (op == "vocab") {
      auto v = std::make_shared<Vocab>(j.at("file").get<std::string>());
      if (v->size() > m.cfg().vocab) FAIL("vocab: %d tokens for a model of %d", v->size(), m.cfg().vocab);
      vocab = v;
      grammars.clear();
      emit({{"vocab", v->size()}});
    } else {
      emit({{"error", "unknown op " + op}});
    }
  };
  // (a field of another kind than it should be ends its request, not the process with all others)
  auto handle = [&](const std::string& line) {
    try {
      take(line);
    } catch (const std::exception& e) {
      std::string id;
      try { id = json::parse(line).value("id", ""); } catch (...) {}
      emit({{"id", id}, {"error", e.what()}});
    }
  };
  static const bool say_bits = getenv("KORAT_SERVE_BITS") && atoi(getenv("KORAT_SERVE_BITS")) != 0;
  json script = json::object();
  if (const char* e = getenv("KORAT_SPEC_SCRIPT")) script = json::parse(std::ifstream(e));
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
    if (media) media->rest();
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
    std::vector<Req*> dec;
    std::vector<Habit*> ways;
    for (auto& r : running)
      if (!r->cancelled && r->fed >= (int)r->prompt.size()) ways.push_back(&r->habit);
    const int nd0 = (int)ways.size();
    const bool can = spec.kind != SpecOpts::Off && m.can_guess();
    int k = can ? plan_k.most(ways) : 0;
    int drew = 0;  // tokens of this round
    const double t_round = now_ms();
    std::vector<Req*> saves, auto_saves;  // prefill chunks that end at a position to save
    int budget = chunk;
    // decoding sequences (oldest first, so preemption takes the newest)
    std::sort(running.begin(), running.end(), [](auto& a, auto& b) { return a->order < b->order; });
    for (size_t q = 0; q < running.size(); q++) {
      Req* r = running[q].get();
      if (r->cancelled || r->fed < (int)r->prompt.size()) continue;
      if (m.slot_len(r->slot) + 1 >= m.max_ctx()) continue;  // finished below ("length")
      bool self = false;
      r->ahead = r->s.guessable() ? std::max(0, std::min({k, m.max_ctx() - m.slot_len(r->slot) - 3, r->max_tokens - (int)r->out.size() - 1})) : 0;
      m.make_room(r->slot, 1 + r->ahead);
      while (!m.fits(r->slot, 1)) {
        Req* v = newest();  // running is in admission order: r is the newest only when it is last
        if (v != r) { preempt(v); continue; }
        if (running.size() == 1) r->pool_full = true;  // alone and still no room: end it
        else preempt(r);
        self = true;
        break;
      }
      if (self) continue;
      if (!m.fits(r->slot, 1 + r->ahead)) r->ahead = 0;
      dec.push_back(r);
    }
    dec.erase(std::remove_if(dec.begin(), dec.end(), [](Req* r) { return r->slot < 0; }), dec.end());  // (preempted for a later one)
    std::vector<std::vector<int>> guessed(dec.size());
    if (k) {
      std::vector<Model::Guess> g;
      std::vector<size_t> of;
      for (size_t i = 0; i < dec.size(); i++)
        if (dec[i]->ahead) g.push_back({dec[i]->slot, dec[i]->out.back()}), of.push_back(i);
      ways.clear();
      k = 0;
      for (size_t i : of) k = std::max(k, dec[i]->ahead);
      for (size_t i : of) dec[i]->place = (int)ways.size(), ways.push_back(&dec[i]->habit);
      if (!g.empty()) {
        try {
          auto v = m.guess(g, k, plan_k.reach(ways), plan_k.open() ? Model::More([&](const std::vector<float>& p) { return plan_k.more(ways, p); }) : nullptr);
          k = (int)v[0].size();
          for (size_t i = 0; i < of.size(); i++) {
            guessed[of[i]] = std::move(v[i]);
            if (const Req& q = *dec[of[i]]; script.contains(q.id))  // (tests: what a request gets for its guesses, by their place in its answer: a small random model is never right by itself)
              for (size_t j = 0; j < guessed[of[i]].size(); j++)
                if (const size_t at = q.out.size() + j; at < script[q.id].size()) guessed[of[i]][j] = script[q.id][at].get<int>();
            if ((int)guessed[of[i]].size() > dec[of[i]]->ahead) guessed[of[i]].resize(dec[of[i]]->ahead);
          }
        } catch (const std::exception& e) {
          LOGW("guesses: %s", e.what());
        }
      }
    }
    for (size_t i = 0; i < dec.size(); i++) {
      Req* r = dec[i];
      Item it;
      it.slot = r->slot;
      it.tokens = {r->out.back()};
      it.tokens.insert(it.tokens.end(), guessed[i].begin(), guessed[i].end());
      it.logits = 2;
      it.run = can && plan_k.room(nd0) > 0;  // (more sequences than that: steps as without guesses)
      it.raw = r->s.logprobs;
      r->s.penalties(guessed[i], it);
      r->ahead = (int)guessed[i].size();
      r->passes++;
      budget -= (int)it.tokens.size();
      items.push_back(std::move(it));
      who.push_back(r);
    }
    // sequences decoding: at most decode_chunk prompt tokens, rounded up so that the pass fills whole 256-row GEMM
    // tiles (the decode rows ride in the same GEMMs: 64 decoders + 512 prompt tokens would pad 576 rows to 768)
    if (!items.empty() && decode_chunk > 0) {
      const int nd = (int)items.size();
      budget = std::min(budget, (nd + decode_chunk + 255) / 256 * 256 - nd);
    }
    // admit waiting requests while their prompts fit (the pages of a reused prefix's full pages are shared)
    bool encoded = false;
    while (!waiting.empty()) {
      Req* r = waiting.front().get();
      int64_t ndec = 0;
      for (auto& q : running) ndec += !q->cancelled && q->fed >= (int)q->prompt.size();
      Model::PrefixHit hit = r->plog >= 0 && r->plogs.empty() ? Model::PrefixHit() : m.prefix_lookup(r->prompt, r->lora);
      int64_t need = pages_of(r->prompt.size()) - hit.n / P + owed() + ndec;
      if (need > m.free_pages()) m.prefix_evict(need, hit.entry);
      if (need > m.free_pages() && running.empty()) {  // alone: every saved prefix may go
        m.prefix_evict(need + hit.n / P);
        hit = m.prefix_lookup(r->prompt, r->lora);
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
      if (!m.window_fits((int)running.size())) break;
      if (!r->media.spans.empty()) {  // the rows its prompt still needs; one pass of an encoder, then a pass of those that decode
        const double t = now_ms();
        try {
          encoded = media->encode(m, r->media, hit.n);
        } catch (const std::exception& e) {
          emit({{"id", r->id}, {"error", e.what()}});
          waiting.pop_front();
          continue;
        }
        r->media_ms += encoded ? now_ms() - t : 0;
        media->trim(m, [&](int id) {
          auto has = [&](const std::unique_ptr<Req>& q) { return std::any_of(q->media.spans.begin(), q->media.spans.end(), [&](const Media::Span& s) { return s.id == id; }); };
          return std::any_of(running.begin(), running.end(), has) || std::any_of(waiting.begin(), waiting.end(), has);
        });
        if (encoded) break;
      }
      const int s = m.alloc_slot();
      if (s < 0) break;
      m.set_lora(s, r->lora);
      if (hit.entry >= 0) m.prefix_restore(s, hit.entry);
      m.set_lora(s, r->lora);
      m.set_turn(s, r->media.delta);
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
      // NemoChonk: what a preempted request had answered is read again in rows with the numbers they had as steps (Item::again)
      const int own = m.cfg().chonk.on ? (int)r->orig.size() : INT_MAX;
      if (r->fed < own) n = std::min(n, own - r->fed);
      else n = std::min(n, kern::kSegMaxRows);
      for (int c : r->cache_at)  // end the chunk at the next position to save
        if (c > r->fed && c < r->fed + n) { n = c - r->fed; break; }
      if (n > 0) m.make_room(r->slot, n);
      while (n > 0 && !m.fits(r->slot, n)) n = std::max(0, (n - 1) / P * P);
      if (n <= 0) continue;
      Item it;
      it.slot = r->slot;
      part(*r, r->fed, n, it);
      it.prompt = r->fed < own;
      it.again = !it.prompt;
      r->fed += n;
      budget -= n;
      if (std::binary_search(r->cache_at.begin(), r->cache_at.end(), r->fed)) saves.push_back(r);
      else if (m.prefix_enabled() && r->fed >= kAutoCachePos && r->fed < (int)r->prompt.size() && !it.again &&
               (int)r->prompt.size() - r->fed <= chunk)
        auto_saves.push_back(r);
      const bool last = r->fed == (int)r->prompt.size();
      it.logits = last && !r->resume ? 1 : 0;
      it.next = last ? r->resume ? r->out.back() : kNoToken : r->prompt[r->fed];
      if (last) r->resume = false;
      if (r->plog >= 0 && r->out.empty()) {  // every row, and what the model gave the token that came
        it.logits = 2;
        it.raw = std::max(r->plog, r->s.logprobs);
        for (int i = r->fed - n; i < r->fed; i++) it.given.push_back(i + 1 < (int)r->prompt.size() ? std::max(0, r->prompt[i + 1]) : 0);
      } else if (it.logits) {
        it.raw = r->s.logprobs;
      }
      if (it.logits == 1) r->s.penalties({}, it);
      items.push_back(it);
      who.push_back(it.logits ? r : nullptr);
    }
    if (items.empty() && encoded) continue;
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
      const double t0 = now_ms();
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
      size_t fed = 0, shortest = SIZE_MAX;
      for (const Item& it : items) {
        fed += it.tokens.size();
        shortest = std::min(shortest, it.tokens.size());
      }
      if (shortest >= 256) m.prefix_speed((int)fed, now_ms() - t0);
      for (Req* r : saves) m.prefix_save(r->slot, std::vector<int>(r->prompt.begin(), r->prompt.begin() + r->fed));
      for (Req* r : auto_saves) {
        const uint64_t id = m.prefix_save(r->slot, std::vector<int>(r->prompt.begin(), r->prompt.begin() + r->fed));
        if (id && r->auto_saved && r->auto_saved != id) m.prefix_forget(r->auto_saved);
        if (id) r->auto_saved = id;
      }
    }
    // draw: a sequence's rows one after the other, for as long as the guesses were what comes out
    size_t row = 0;
    std::vector<std::unique_ptr<Req>> more;
    for (size_t i = 0; i < who.size(); i++) {
      Req* r = who[i];
      if (!r) continue;
      const Item& it = items[i];
      const int rows = it.logits == 2 ? (int)it.tokens.size() : 1;
      const size_t r0 = row;
      row += rows;
      if (it.given.size()) {  // (a prompt's chunk whose rows are all wanted)
        for (int k = 0; k < rows; k++) {
          const Model::Cand& c = lg[r0 + k];
          if (r->fed - rows + k + 1 >= (int)r->prompt.size()) continue;
          json top = json::array();
          for (int q = 0; q < r->plog && q < (int)c.raw.size(); q++) top.push_back({c.raw[q].first, c.raw[q].second - c.lse});
          r->plogs.push_back({c.given - c.lse, top});
        }
        if (r->fed < (int)r->prompt.size()) continue;
        emit({{"id", r->id}, {"prompt_logprobs", r->plogs}});
      }
      const bool chunk_end = !it.run && (it.given.size() || it.logits == 1);
      json toks = json::array(), lps = json::array();
      int used = 0;
      auto take = [&](Req& r, int k) {
        if (say_bits) {
          const Model::Cand& c = lg[r0 + k];
          for (size_t i = 0; i < c.idx.size(); i++)
            for (uint32_t v : {(uint32_t)c.idx[i], std::bit_cast<uint32_t>(c.val[i])}) r.bits = (r.bits ^ v) * 1099511628211u;
        }
        const Drawn d = r.s.next(lg[r0 + k], m, (int)r0 + k);
        if (r.out.empty()) r.t_first = now_ms();
        r.out.push_back(d.token);
        tokens_out++;
        toks.push_back(d.token);
        if (r.s.logprobs >= 0) {
          json top = json::array();
          for (auto& [t, x] : d.top) top.push_back({t, x});
          lps.push_back({d.logprob, top});
        }
        return d.token;
      };
      auto say = [&](Req& r) {
        json l = {{"id", r.id}, {"tokens", toks}};
        if (r.s.logprobs >= 0) l["logprobs"] = lps;
        emit(l);
        toks = json::array(), lps = json::array();
      };
      try {
        if (chunk_end) {  // the prompt is read: its row is every answer's
          if (!r->plogs.empty()) r->plogs = json::array({0});  // (not a second time)
          take(*r, rows - 1);
          say(*r);
          for (auto& q : r->also) {
            q->fed = (int)r->prompt.size();
            q->prompt = r->prompt; q->orig = r->orig; q->media = r->media; q->cached = (int)r->prompt.size();
            take(*q, rows - 1);
            say(*q);
            q->order = ++admitted;
            q->slot = m.fork(r->slot);
            if (q->slot < 0) {  // (no place yet: its prompt is read once more when there is)
              q->fed = 0;
              q->resume = true;
            }
            more.push_back(std::move(q));
          }
          r->also.clear();
        } else {
          for (int k = 0; k < rows; k++) {
            used++;
            const int t = take(*r, k);
            r->habit.token(t);
            drew++;
            if (r->s.stops(t) || (int)r->out.size() >= r->max_tokens) break;
            if (k + 1 < rows && t != it.tokens[k + 1]) break;
          }
          say(*r);
          if (it.run) {
            m.accept(r->slot, used);
            if (r->ahead) plan_k.held(r->habit, r->place, r->ahead, used - 1);
          }
        }
      } catch (const std::exception& e) {
        emit({{"id", r->id}, {"error", e.what()}});
        r->failed = r->cancelled = true;
      }
    }
    if (!dec.empty() && items.size() == dec.size()) plan_k.round((int)dec.size(), k, now_ms() - t_round, drew);
    for (auto& q : more) {
      if (q->slot >= 0) running.push_back(std::move(q));
      else waiting.push_front(std::move(q));
    }
    // finish
    for (auto it = running.begin(); it != running.end();) {
      Req& r = **it;
      const char* why = nullptr;
      if (r.pool_full) why = "length";
      else if (r.cancelled) why = "cancel";
      else if (!r.out.empty() && r.s.stops(r.out.back())) why = "stop";
      else if ((int)r.out.size() >= r.max_tokens) why = "length";
      else if (m.slot_len(r.slot) + 1 >= m.max_ctx()) why = "length";
      if (!why) {
        ++it;
        continue;
      }
      const double t = now_ms();
      const double dec = r.out.size() > 1 ? (r.out.size() - 1) / ((t - r.t_first) / 1000.0) : 0.0;
      json end = {{"id", r.id}, {"done", why}, {"prompt_tokens", r.orig.size()}, {"cached_tokens", std::max(0, r.cached)},
                  {"completion_tokens", r.out.size()},
                  {"ttft_ms", r.t_first ? r.t_first - r.t0 : 0.0}, {"tok_s", dec}};
      if (!r.media.spans.empty()) end["media_ms"] = r.media_ms;
      if (say_bits) end["bits"] = strf("%016" PRIx64, r.bits);
      if (r.passes) end["passes"] = r.passes;
      if (!r.failed) emit(end);
      for (auto& q : r.also) emit({{"id", q->id}, {"done", why}, {"prompt_tokens", r.orig.size()}, {"completion_tokens", 0}});  // (its prompt was never read)
      m.free_slot(r.slot);
      it = running.erase(it);
    }
  }
  return 0;
}

}  // namespace korat::llm
