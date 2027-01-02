// The planner's state machine and its draws (plan.h): host code alone, checked against the official class by tests/plan_test.cpp
#include <algorithm>
#include <cmath>
#include <fstream>
#include <map>
#include "core/common.h"
#include "llm/plan.h"

namespace korat::llm {

using json = nlohmann::json;

// ---------------- the grammar ----------------
PlanGrammar PlanGrammar::parse(const json& j) {
  PlanGrammar g;
  g.open = j.at("open").get<std::vector<int>>();
  g.newline = j.value("newline", g.newline);
  g.backtick = j.value("backtick", g.backtick);
  g.codes_lo = j.value("codes_lo", 0);
  g.codes_n = j.value("codes_n", 0);
  g.caption_max = j.value("caption_max", g.caption_max);
  for (auto& f : j.at("fields")) {
    PlanField p;
    p.name = f.at("name").get<std::string>();
    p.head = f.at("head").get<std::vector<int>>();
    p.given = f.value("given", std::vector<int>());
    p.values = f.value("values", std::vector<std::vector<int>>());
    p.text = f.value("text", false);
    p.first = f.value("first", false);
    p.whole = f.value("whole", false);
    if (p.head.empty() || (p.given.empty() && p.values.empty() && !p.text)) FAIL("plan: the field %s has no name or no values", p.name.c_str());
    for (auto& v : p.values)
      if (v.size() < 2 || v.back() != g.newline) FAIL("plan: a value of %s does not end in the newline token", p.name.c_str());
    g.fields.push_back(std::move(p));
  }
  if (g.fields.empty()) FAIL("plan: no fields");
  return g;
}

void PlanGrammar::begin(const std::vector<std::string>* texts) {
  texts_ = texts;
  done_ = started_ = false;
  enter(0, false);
}

void PlanGrammar::enter(int f, bool named) {
  at_ = f;
  named_ = named;
  prefix_.clear();
  after_newline_ = ending_ = false;
  count_ = 0;
  pending_.clear();
}

void PlanGrammar::leave(int f) {
  if (f + 1 >= (int)fields.size()) done_ = true;
  else enter(f + 1, false);
}

std::vector<int> PlanGrammar::allowed() const {
  std::vector<int> a;
  for (auto& v : fields[at_].values)
    if (v.size() > prefix_.size() && std::equal(prefix_.begin(), prefix_.end(), v.begin()) && std::find(a.begin(), a.end(), v[prefix_.size()]) == a.end()) a.push_back(v[prefix_.size()]);
  return a;
}

std::vector<int> PlanGrammar::forced() {
  std::vector<int> t;
  auto add = [&](const std::vector<int>& v) { t.insert(t.end(), v.begin(), v.end()); };
  if (!started_) add(open);
  started_ = true;
  while (!done_) {
    const PlanField& f = fields[at_];
    if (!named_) {
      add(f.head);
      named_ = true;
    }
    if (!f.given.empty()) {
      add(f.given);
      leave(at_);
      continue;
    }
    if (f.text) break;
    std::vector<int> a = allowed();
    if (a.empty() || (f.whole && std::find(a.begin(), a.end(), newline) != a.end())) a = {newline};
    if (a.size() != 1) break;
    t.push_back(a[0]);
    if (a[0] == newline) leave(at_);
    else prefix_.push_back(a[0]);
  }
  return t;
}

std::vector<int> PlanGrammar::next(const float* lg, int V, bool& no_codes) {
  const PlanField& f = fields[at_];
  no_codes = false;
  if (!f.text) {
    std::vector<int> a = allowed();
    if (f.first && prefix_.empty()) a = {*std::max_element(a.begin(), a.end(), [&](int x, int y) { return lg[x] < lg[y]; })};
    return a;
  }
  if (after_newline_) {  // a line that is not indented is the next field's: its name comes as the model writes it
    const std::string& top = (*texts_)[std::max_element(lg, lg + V) - lg];
    after_newline_ = false;
    if (!top.empty() && top[0] != ' ' && top[0] != '\t') {
      ending_ = true;
      pending_.clear();
      return {};
    }
  }
  if (ending_) return {};
  if (count_ >= caption_max) return {newline};
  no_codes = true;
  return {};
}

void PlanGrammar::push(int token) {
  const PlanField& f = fields[at_];
  if (!f.text) {
    if (token == newline) leave(at_);
    else prefix_.push_back(token);
    return;
  }
  const std::string& s = (*texts_)[token];
  count_++;
  after_newline_ = s.find('\n') != std::string::npos;
  if (!ending_) return;
  pending_ += s;
  if (s.find(':') == std::string::npos) return;
  auto trim = [](std::string v) {
    const char* w = " \t\r\n";
    const size_t a = v.find_first_not_of(w);
    return a == std::string::npos ? std::string() : v.substr(a, v.find_last_not_of(w) - a + 1);
  };
  std::string n = trim(pending_);
  while (!n.empty() && n.back() == ':') n.pop_back();
  n = trim(n);
  for (char& c : n)
    if (c >= 'A' && c <= 'Z') c = (char)(c - 'A' + 'a');
  // (any field behind the caption may follow; a name nobody knows: the one whose turn it is)
  for (int i = at_ + 1; i < (int)fields.size(); i++)
    if (fields[i].name == n) return enter(i, true);
  leave(at_);
}

std::vector<std::string> token_texts(const std::string& path) {
  std::ifstream in(path, std::ios::binary);
  if (!in) FAIL("cannot read %s", path.c_str());
  const json j = json::parse(in);
  // GPT-2's alphabet: printable bytes stand for themselves, the others for the code points from 256 on
  std::map<uint32_t, char> of;
  int k = 0;
  for (int b = 0; b < 256; b++) {
    const bool self = (b >= 33 && b <= 126) || (b >= 161 && b <= 172) || b >= 174;
    of[self ? b : 256 + k++] = (char)b;
  }
  std::vector<std::string> t;
  for (auto& [s, id] : j.items()) {
    std::string o;
    for (size_t i = 0; i < s.size();) {
      const uint8_t c = (uint8_t)s[i];
      const int n = c < 0x80 ? 1 : c < 0xe0 ? 2 : c < 0xf0 ? 3 : 4;
      uint32_t u = n == 1 ? c : c & (0xff >> (n + 1));
      for (int q = 1; q < n && i + q < s.size(); q++) u = u << 6 | ((uint8_t)s[i + q] & 63);
      i += n;
      if (auto it = of.find(u); it != of.end()) o += it->second;
    }
    const size_t at = id.get<size_t>();
    if (at >= t.size()) t.resize(at + 1);
    t[at] = std::move(o);
  }
  return t;
}

// ---------------- draws ----------------
// among candidates by value, largest first (their share of everything: e^((v - v0) / T) / mass); reached: whether they hold top_p of it
int plan_draw_sorted(const std::vector<std::pair<float, int>>& c, double T, double mass, int top_k, float top_p, const std::function<double()>& uniform, bool* reached) {
  if (T <= 0) return c[0].second;
  const size_t k = top_k > 0 ? std::min<size_t>((size_t)top_k, c.size()) : c.size();
  std::vector<double> p(k);
  double sum = 0;
  for (size_t i = 0; i < k; i++) sum += p[i] = std::exp((c[i].first - c[0].first) / T);
  const double all = top_k > 0 && k == (size_t)top_k ? sum : mass;
  size_t n = 0;
  double acc = 0;
  while (n < k && (n == 0 || acc < (double)top_p * all)) acc += p[n++];
  if (reached) *reached = n < k || acc >= (double)top_p * all || top_k > 0;
  double u = uniform() * acc;
  for (size_t i = 0; i < n; i++)
    if ((u -= p[i]) <= 0) return c[i].second;
  return c[n - 1].second;
}
bool plan_larger(const std::pair<float, int>& a, const std::pair<float, int>& b) { return a.first > b.first || (a.first == b.first && a.second < b.second); }

int plan_draw(const float* lg, int V, const std::vector<int>& only, float T, int top_k, float top_p, const std::function<double()>& uniform) {
  std::vector<std::pair<float, int>> c;
  if (!only.empty()) {
    for (int t : only) c.push_back({lg[t], t});
  } else {
    float mx = -INFINITY;
    for (int i = 0; i < V; i++) mx = std::max(mx, lg[i]);
    const float cut = T > 0 ? mx - 40.f * T : mx;  // (e^-40 of the largest: beyond any top_p below 1)
    for (int i = 0; i < V; i++)
      if (lg[i] >= cut) c.push_back({lg[i], i});
  }
  if (c.empty()) FAIL("the planner gave no numbers");
  const float top = std::max_element(c.begin(), c.end(), [](auto& a, auto& b) { return a.first < b.first; })->first;
  double mass = 0;
  for (auto& x : c) mass += T > 0 ? std::exp((x.first - top) / T) : 0;
  // sorted from the front, as far as the draw needs it
  const double u = uniform();
  for (size_t done = 0, n = std::min<size_t>(c.size(), 1024);; n = std::min(c.size(), n * 4)) {
    if (n < c.size()) std::nth_element(c.begin() + done, c.begin() + n, c.end(), plan_larger);
    std::sort(c.begin() + done, c.begin() + n, plan_larger);
    done = n;
    bool enough = true;
    const std::vector<std::pair<float, int>> head(c.begin(), c.begin() + n);
    const int t = plan_draw_sorted(head, T, mass, top_k, top_p, [&] { return u; }, &enough);
    if (n == c.size() || (enough && (top_k <= 0 || (size_t)top_k <= n))) return t;
  }
}

}  // namespace korat::llm
