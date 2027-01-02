#include "llm/sample.h"
#include <algorithm>
#include <cmath>
#include <nlohmann/json.hpp>
#include "core/common.h"

namespace korat::llm {

using json = nlohmann::json;

void Sampler::read(const json& j, const std::vector<int>& eos, int vocab, const std::shared_ptr<const Vocab>& v, const std::function<std::shared_ptr<Grammar>(const std::string&)>& grammar) {
  vocab_ = vocab;
  temperature = j.value("temperature", 0.7f);
  top_p = j.value("top_p", 0.8f);
  top_k = j.value("top_k", 20);
  min_p = j.value("min_p", 0.f);
  presence = j.value("presence_penalty", 0.f);
  frequency = j.value("frequency_penalty", 0.f);
  repetition = j.value("repetition_penalty", 1.f);
  if (repetition <= 0.f) FAIL("repetition_penalty %g: above 0", repetition);
  last_n = j.value("repeat_last_n", -1);
  typical = j.value("typical_p", 1.f);
  xtc_p = j.value("xtc_probability", 0.f);
  xtc_t = j.value("xtc_threshold", 0.1f);
  sigma = j.value("top_n_sigma", 0.f);
  dyn_range = j.value("dynatemp_range", 0.f);
  dyn_exp = j.value("dynatemp_exponent", 1.f);
  dry_mult = j.value("dry_multiplier", 0.f);
  dry_base = j.value("dry_base", 1.75f);
  dry_allowed = j.value("dry_allowed_length", 2);
  dry_last = j.value("dry_penalty_last_n", -1);
  dry_break = j.value("dry_break", std::vector<std::vector<int>>());
  mirostat = j.value("mirostat", 0);
  tau = j.value("mirostat_tau", 5.f);
  eta = j.value("mirostat_eta", 0.1f);
  mu_ = 2.f * tau;
  min_tokens = j.value("min_tokens", 0);
  logprobs = j.value("logprobs", -1);
  auto token = [&](int t, const char* what) {
    if (t < 0 || t >= vocab) FAIL("%s: %d is no token", what, t);
    return t;
  };
  for (const json& b : j.value("logit_bias", json::array())) bias[token(b.at(0), "logit_bias")] = b.at(1).get<float>();
  if (j.contains("stop"))
    for (int t : j["stop"].get<std::vector<int>>()) stop.insert(t);
  else
    stop.insert(eos.begin(), eos.end());
  if (const json p = j.value("pages", json::object()); !p.empty()) {
    pages_.token = token(p.at("token"), "pages"), pages_.count = p.at("count"), pages_.end = token(p.at("end"), "pages"), pages_.most = p.value("most", 0);
  }
  if (const json p = j.value("no_repeat", json::object()); !p.empty()) ngram_ = p.at("size"), window_ = p.at("window");
  if (const json p = j.value("grammar", json::object()); !p.empty()) {
    if (!v) FAIL("grammar: the engine was not given the tokens' texts (op vocab)");
    gram_ = grammar(p.at("text").get<std::string>());
    after_ = p.value("after", -1);
    again_ = p.value("again", false);
    inside_ = after_ < 0;
    state_ = gram_->start();
  }
  if (const json p = j.value("think", json::object()); !p.empty()) {
    think_.open = p.value("open", -1), think_.close = token(p.at("close"), "think"), think_.most = p.value("most", -1), think_.in = p.value("in", false);
    think_.then = p.value("then", std::vector<int>{think_.close});
    if (think_.then.empty() || think_.then.back() < 0) FAIL("think: nothing to end it with");
  }
  rng_.seed(j.contains("seed") ? j["seed"].get<uint64_t>() : (uint64_t)std::random_device{}() << 32 | std::random_device{}());
}

void Sampler::prompt(const std::vector<int>& ids) {
  text_.clear();
  for (int t : ids)
    if (t >= 0) text_.push_back(t), seen_[t]++;
  from_ = text_.size();
}

Sampler::Pen Sampler::pen(int t, int seen, int written) const {
  Pen p;
  if (seen && repetition != 1.f) p.a = 1.f / repetition, p.b = repetition;
  if (written) p.c -= presence + frequency * (float)written;
  if (const auto it = bias.find(t); it != bias.end()) p.c += it->second;
  return p;
}

// DRY: a token that would go on with a run of tokens that stands in the text already, longer than allowed: multiplier base^(length - allowed). The longest run counts;
// no run crosses a breaker (llama.cpp's sampler, which works the runs out by a Z-array; here from their ends)
void Sampler::dry(const std::vector<int>& text, std::map<int, float>& c) const {
  const int all = (int)text.size(), n = dry_last < 0 ? all : std::min(all, dry_last), a = all - n;
  int most = n;  // tokens back to the last breaker
  for (const auto& b : dry_break) {
    if (b.empty()) continue;
    for (int i = all - (int)b.size(); i >= a; i--)
      if (std::equal(b.begin(), b.end(), text.begin() + i)) { most = std::min(most, all - i - (int)b.size()); break; }
  }
  if (most < dry_allowed) return;
  std::map<int, int> run;
  for (int e = all - 2; e >= a; e--) {  // runs that end at e, and what came behind them
    int l = 0;
    while (l < most && e - l >= a && text[e - l] == text[all - 1 - l]) l++;
    if (l >= dry_allowed) run[text[e + 1]] = std::max(run[text[e + 1]], l);
  }
  for (auto& [t, l] : run) c[t] -= dry_mult * std::pow(dry_base, (float)std::min(l - dry_allowed, 88));
}

void Sampler::penalties(const std::vector<int>& ahead, Item& it) const {
  const int R = (int)ahead.size() + 1;
  const bool counts = repetition != 1.f || presence != 0.f || frequency != 0.f;
  if (!counts && bias.empty() && dry_mult <= 0.f) return;
  auto put = [&](int t, const Pen& p, int from, int to) {
    if (p == Pen() || t < 0 || t >= vocab_) return;
    it.pen_tok.push_back(t);
    it.pen_a.push_back(p.a); it.pen_b.push_back(p.b); it.pen_c.push_back(p.c);
    if (R > 1) it.pen_from.push_back(from), it.pen_to.push_back(to);
  };
  std::map<int, int> near, mine;  // a window of the text: counted anew
  const std::map<int, int>*seen = &seen_, *wrote = &wrote_;
  if (last_n >= 0 && counts) {
    for (size_t i = text_.size() - std::min(text_.size(), (size_t)last_n); i < text_.size(); i++) {
      near[text_[i]]++;
      if (i >= from_) mine[text_[i]]++;
    }
    seen = &near;
    wrote = &mine;
  }
  std::map<int, float> d;
  if (dry_mult > 0.f) dry(text_, d);
  auto at = [](const std::map<int, int>& m, int t) { auto i = m.find(t); return i == m.end() ? 0 : i->second; };
  auto dc = [&](int t) { auto i = d.find(t); return i == d.end() ? 0.f : i->second; };
  // tokens the guesses change: a range of rows for each value
  std::set<int> moved(ahead.begin(), ahead.end());
  for (int t : moved) {
    Pen last;
    int from = 0, n = 0;
    for (int r = 0; r <= R; r++) {
      Pen p;
      if (r < R) {
        if (r) n += ahead[r - 1] == t;
        p = pen(t, at(*seen, t) + n, at(*wrote, t) + n);
        p.c += dc(t);
      }
      if (r == R || (r && !(p == last))) put(t, last, from, r), from = r;
      last = p;
    }
  }
  auto one = [&](int t) {
    if (moved.count(t)) return;
    Pen p = pen(t, at(*seen, t), at(*wrote, t));
    p.c += dc(t);
    put(t, p, 0, R);
  };
  if (repetition != 1.f) for (auto& [t, n] : *seen) one(t);
  else if (counts) for (auto& [t, n] : *wrote) one(t);
  auto done = [&](int t) { return repetition != 1.f ? seen->count(t) > 0 : counts && wrote->count(t) > 0; };
  for (auto& [t, b] : bias) if (!done(t)) one(t);
  for (auto& [t, c] : d) if (!done(t) && !bias.count(t)) one(t);
}


int Sampler::forced(std::vector<int>& no) const {
  const int n = (int)out_.size();
  if (think_.in && think_.most >= 0 && think_.used >= think_.most) return think_.then[std::min(think_.at, think_.then.size() - 1)];
  if (n < min_tokens) no.insert(no.end(), stop.begin(), stop.end());
  if (ngram_ > 0 && n >= ngram_)
    for (int i = std::max(0, n - window_); i < n - ngram_ + 1; i++)
      if (std::equal(out_.end() - (ngram_ - 1), out_.end(), out_.begin() + i)) no.push_back(out_[i + ngram_ - 1]);
  if (pages_.count <= 0) return -1;
  if (pages_.seen > pages_.count) return pages_.end;
  if (pages_.most > 0 && pages_.length >= pages_.most) return pages_.seen < pages_.count ? pages_.token : pages_.end;
  if (pages_.seen < pages_.count) no.push_back(pages_.end);
  return -1;
}

int Sampler::draw(std::vector<std::pair<int, float>>& v) {
  if (temperature <= 0.f) return v[0].first;
  const double mx = v[0].second;
  if (sigma > 0.f && v.size() > 1) {  // (over the candidates there are)
    double m = 0, q = 0;
    for (auto& x : v) m += x.second;
    m /= (double)v.size();
    for (auto& x : v) q += (x.second - m) * (x.second - m);
    const double low = mx - sigma * std::sqrt(q / (double)v.size());
    size_t n = 1;
    while (n < v.size() && v[n].second >= low) n++;
    v.resize(n);
  }
  const size_t k = mirostat || top_k <= 0 ? v.size() : std::min((size_t)top_k, v.size());
  v.resize(k);
  double T = temperature;
  if (dyn_range > 0.f && k > 1) {  // the temperature goes with the entropy of what is left
    double sum = 0, h = 0;
    std::vector<double> p(k);
    for (size_t i = 0; i < k; i++) sum += p[i] = std::exp(v[i].second - mx);
    for (double x : p) h -= x / sum * std::log(x / sum + 1e-300);
    const double lo = std::max(0.0, (double)temperature - dyn_range), hi = temperature + dyn_range;
    T = lo + (hi - lo) * std::pow(h / std::log((double)k), (double)dyn_exp);
    if (T <= 0.) return v[0].first;
  }
  std::vector<double> p(k);
  double sum = 0;
  for (size_t i = 0; i < k; i++) sum += p[i] = std::exp((v[i].second - mx) / T);
  for (double& x : p) x /= sum;
  size_t n = k;
  if (mirostat) {
    if (mirostat == 1) {  // (Mirostat 1: the top-k whose surprise is mu, by Zipf's law from the first hundred)
      const size_t m = std::min<size_t>(100, k);
      double a = 0, b = 0;
      for (size_t i = 0; i + 1 < m; i++) {
        const double x = std::log((double)(i + 2) / (double)(i + 1)), y = std::log(p[i] / p[i + 1]);
        a += x * y;
        b += x * x;
      }
      const double s = b > 0 ? a / b : 1., e = s - 1.;
      const double q = std::pow(e * std::pow(2., (double)mu_) / (1. - std::pow((double)vocab_, -e)), 1. / s);
      n = std::isfinite(q) ? std::min<size_t>(k, (size_t)std::max(1., q)) : k;
    } else {
      while (n > 1 && -std::log2(p[n - 1]) > mu_) n--;
    }
  } else {
    if (typical < 1.f && k > 1) {  // the tokens whose surprise is nearest to the expected one, up to that mass; kept in the order of their probability
      double h = 0;
      for (double x : p) h -= x * std::log(x + 1e-300);
      std::vector<size_t> o(k);
      for (size_t i = 0; i < k; i++) o[i] = i;
      std::stable_sort(o.begin(), o.end(), [&](size_t a, size_t b) { return std::abs(-std::log(p[a] + 1e-300) - h) < std::abs(-std::log(p[b] + 1e-300) - h); });
      double acc = 0;
      size_t m = 0;
      while (m < k && acc < typical) acc += p[o[m++]];
      o.resize(std::max<size_t>(1, m));
      std::sort(o.begin(), o.end());
      std::vector<std::pair<int, float>> w;
      std::vector<double> q;
      for (size_t i : o) w.push_back(v[i]), q.push_back(p[i]);
      v = std::move(w);
      p = std::move(q);
      n = v.size();
      double t = 0;
      for (double x : p) t += x;
      for (double& x : p) x /= t;
    }
    if (min_p > 0.f)
      while (n > 1 && p[n - 1] < min_p * p[0]) n--;
    if (top_p < 1.f) {
      double acc = 0;
      for (size_t i = 0; i < n; i++) {
        acc += p[i];
        if (acc >= top_p) { n = i + 1; break; }
      }
    }
  }
  size_t a = 0;
  if (xtc_p > 0.f && xtc_t <= 0.5f && n > 1) {  // with that chance: of the tokens above the threshold only the least likely stays
    double t = 0;
    for (size_t i = 0; i < n; i++) t += p[i];
    size_t m = 0;
    while (m < n && p[m] / t >= xtc_t) m++;
    if (m > 1 && std::uniform_real_distribution<double>(0., 1.)(rng_) < xtc_p) a = m - 1;
  }
  double tot = 0;
  for (size_t i = a; i < n; i++) tot += p[i];
  std::uniform_real_distribution<double> U(0.0, tot);
  double u = U(rng_);
  size_t at = n - 1;
  for (size_t i = a; i < n; i++) {
    u -= p[i];
    if (u <= 0) { at = i; break; }
  }
  if (mirostat) mu_ -= eta * (float)(-std::log2(p[at] / tot) - tau);
  return v[at].first;
}

Drawn Sampler::next(const Model::Cand& c, Model& m_, int row) {
  Drawn d;
  std::vector<int> no;
  const int must = forced(no);
  auto sorted = [&](const Model::Cand& c) {
    std::vector<std::pair<int, float>> v(c.idx.size());
    for (size_t i = 0; i < v.size(); i++) v[i] = {c.idx[i], c.val[i]};
    std::sort(v.begin(), v.end(), [](auto& a, auto& b) { return a.second > b.second || (a.second == b.second && a.first < b.first); });
    return v;
  };
  if (must >= 0) {
    d.token = must;
  } else {
    auto fits = [&](int t) {
      if (std::find(no.begin(), no.end(), t) != no.end()) return false;
      if (!shaped()) return true;
      if (stop.count(t)) return gram_->may_end(state_) || gram_->token(state_, t) != Grammar::kDead;
      return gram_->token(state_, t) != Grammar::kDead;
    };
    auto v = sorted(c);
    if (shaped() || !no.empty()) {
      auto w = v;
      w.erase(std::remove_if(w.begin(), w.end(), [&](auto& x) { return !fits(x.first); }), w.end());
      // The candidates are the row's best, so what fits among them are the best that fit; are they enough? As many as top-k takes, or what is not here could not weigh
      // a millionth of the best of them. Else, and where none is here, the row's best among all that fit
      const bool enough = !w.empty() && (temperature <= 0.f || (!mirostat && top_k > 0 && (int)w.size() >= top_k) || w.size() == v.size() ||
                                         (float)vocab_ * std::exp((v.back().second - w[0].second) / temperature) < 1e-6f);
      if (!enough && shaped()) {
        std::vector<uint32_t> m = gram_->mask(state_);
        for (int t : stop)
          if (t >= 0 && t < vocab_ && gram_->may_end(state_)) m[t >> 5] |= 1u << (t & 31);
        for (int t : no) m[t >> 5] &= ~(1u << (t & 31));
        if (std::all_of(m.begin(), m.end(), [](uint32_t x) { return !x; })) {
          if (stop.empty()) FAIL("grammar: nothing can follow");
          w = {{*stop.begin(), 0.f}};
        } else {
          w = sorted(m_.masked_topk(row, m, std::max(256, (int)c.idx.size())));
          w.erase(std::remove_if(w.begin(), w.end(), [](auto& x) { return !(x.second > -1e30f); }), w.end());
          if (w.empty()) FAIL("grammar: no token fits");
        }
      }
      if (!w.empty()) v = std::move(w);
    }
    d.token = draw(v);
  }
  if (logprobs >= 0) {
    for (size_t i = 0; i < c.raw.size() && (int)d.top.size() < logprobs; i++) d.top.push_back({c.raw[i].first, c.raw[i].second - c.lse});
    const auto at = std::find_if(c.raw.begin(), c.raw.end(), [&](auto& x) { return x.first == d.token; });
    d.logprob = (at != c.raw.end() ? at->second : m_.raw_value(row, d.token)) - c.lse;
  }
  took(d.token);
  return d;
}

void Sampler::took(int t) {
  out_.push_back(t);
  text_.push_back(t);
  seen_[t]++;
  wrote_[t]++;
  pages_.length = t == pages_.token ? 0 : pages_.length + 1;
  pages_.seen += t == pages_.token;
  if (think_.close >= 0) {
    if (think_.in) {
      if (think_.most >= 0 && think_.used >= think_.most) think_.at++;
      think_.used++;
      if (t == think_.close) think_.in = false;
    } else if (t == think_.open) {
      think_.in = true;
    }
  }
  if (!gram_) return;
  if (inside_) {
    if (stop.count(t) && gram_->token(state_, t) == Grammar::kDead) return;  // (the end)
    state_ = gram_->token(state_, t);
    if (again_ && (state_ == Grammar::kDead || gram_->must_end(state_))) inside_ = false, state_ = gram_->start();
  } else if (t == after_ && (again_ || state_ == gram_->start())) {
    inside_ = true;
  }
}

}  // namespace korat::llm
