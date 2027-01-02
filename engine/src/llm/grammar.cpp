#include "llm/grammar.h"
#include <algorithm>
#include <cstring>
#include <fstream>
#include <functional>
#include <set>
#include "core/common.h"

namespace korat::llm {

namespace {
constexpr size_t kMostStates = 200000;   // of one grammar: what a text of endless nesting would fill the RAM with
constexpr size_t kMostPlaces = 4096;     // a state may be at (a grammar with that many readings of one text)
constexpr size_t kMasks = 256;           // kept
constexpr int kMostTimes = 4096;         // {m,n}
constexpr size_t kMostElements = 4 << 20;
}  // namespace

// ---------------- the tokens' bytes ----------------
Vocab::Vocab(const std::string& path) {
  std::ifstream f(path, std::ios::binary);
  uint32_t n = 0;
  if (!f || !f.read((char*)&n, 4) || n < 1 || n > (1u << 24)) FAIL("%s: no vocabulary", path.c_str());
  at_.push_back(0);
  for (uint32_t t = 0; t < n; t++) {
    uint8_t h[3];
    if (!f.read((char*)h, 3)) FAIL("%s ends at token %u of %u", path.c_str(), t, n);
    const size_t l = h[0] | h[1] << 8, a = data_.size();
    data_.resize(a + l);
    if (l && !f.read((char*)&data_[a], (std::streamsize)l)) FAIL("%s ends at token %u of %u", path.c_str(), t, n);
    at_.push_back((uint32_t)data_.size());
    control_.push_back(h[2] & 1);
  }
  for (uint32_t t = 0; t < n; t++)
    if (!control_[t] && len(t)) sorted_.push_back((int)t);
  auto cmp = [&](int a, int b) {
    const int la = len(a), lb = len(b), c = memcmp(bytes(a), bytes(b), std::min(la, lb));
    return c ? c < 0 : la != lb ? la < lb : a < b;
  };
  std::sort(sorted_.begin(), sorted_.end(), cmp);
  next_.assign(sorted_.size(), (int)sorted_.size());
  std::vector<int> open;  // tokens whose bytes the current one still begins with
  for (int i = 0; i < (int)sorted_.size(); i++) {
    const int t = sorted_[i];
    while (!open.empty()) {
      const int o = sorted_[open.back()];
      if (len(o) <= len(t) && !memcmp(bytes(o), bytes(t), len(o))) break;
      next_[open.back()] = i;
      open.pop_back();
    }
    open.push_back(i);
  }
}

// ---------------- the text ----------------
struct Grammar::Parser {
  Grammar& g;
  const std::string& s;
  size_t p = 0;
  std::map<std::string, int> names;
  std::vector<std::string> of;           // a rule's name ("": one of ours)
  std::map<std::array<uint64_t, 4>, int> set_of;
  using Seq = std::vector<El>;

  [[noreturn]] void bad(const std::string& what) const {
    const int line = 1 + (int)std::count(s.begin(), s.begin() + std::min(p, s.size()), '\n');
    FAIL("grammar, line %d: %s", line, what.c_str());
  }
  void space(bool lines) {
    for (;;) {
      if (p < s.size() && (s[p] == ' ' || s[p] == '\t' || (lines && (s[p] == '\n' || s[p] == '\r')))) p++;
      else if (p < s.size() && s[p] == '#') while (p < s.size() && s[p] != '\n') p++;
      else return;
    }
  }
  std::string name() {
    const size_t a = p;
    while (p < s.size() && (isalnum((unsigned char)s[p]) || s[p] == '-' || s[p] == '_')) p++;
    if (p == a) bad(p < s.size() ? strf("a rule's name is wanted at '%c'", s[p]) : "a rule's name is wanted");
    return s.substr(a, p - a);
  }
  int rule(const std::string& n) {
    auto [it, made] = names.try_emplace(n, (int)g.rules_.size());
    if (made) g.rules_.emplace_back(), of.push_back(n);
    return it->second;
  }
  int fresh() {
    g.rules_.emplace_back();
    of.push_back("");
    return (int)g.rules_.size() - 1;
  }
  int set(const std::array<uint64_t, 4>& b) {
    auto [it, made] = set_of.try_emplace(b, (int)g.sets_.size());
    if (made) g.sets_.push_back(b);
    return it->second;
  }
  int range(int a, int b) {
    std::array<uint64_t, 4> v{};
    for (int i = a; i <= b; i++) v[i >> 6] |= uint64_t(1) << (i & 63);
    return set(v);
  }
  void alt(int r, const Seq& q) {
    if (g.els_.size() + q.size() + 1 > kMostElements) bad("too large");
    g.rules_[r].push_back((int)g.els_.size());
    g.els_.insert(g.els_.end(), q.begin(), q.end());
    g.els_.push_back({El::End, 0});
  }
  // a code point as written: \n \t \r \\ \" \] \[ \xNN \uNNNN \UNNNNNNNN, else UTF-8
  uint32_t point() {
    if (p >= s.size()) bad("ends inside a literal");
    unsigned char c = (unsigned char)s[p];
    if (c == '\\') {
      if (++p >= s.size()) bad("ends behind a backslash");
      const char e = s[p++];
      const int n = e == 'x' ? 2 : e == 'u' ? 4 : e == 'U' ? 8 : 0;
      if (n) {
        uint32_t v = 0;
        for (int i = 0; i < n; i++, p++) {
          if (p >= s.size() || !isxdigit((unsigned char)s[p])) bad(strf("%d hexadecimal digits are wanted behind \\%c", n, e));
          v = v * 16 + (uint32_t)(isdigit((unsigned char)s[p]) ? s[p] - '0' : (tolower(s[p]) - 'a') + 10);
        }
        if (v > 0x10ffff) bad("no such letter");
        return v;
      }
      switch (e) {
        case 'n': return '\n';
        case 't': return '\t';
        case 'r': return '\r';
        case '\\': case '"': case '[': case ']': case '-': case '^': case '/': case '.': return (uint32_t)e;
      }
      p--;
      bad(strf("unknown escape \\%c", e));
    }
    const int n = c < 0x80 ? 1 : c >> 5 == 6 ? 2 : c >> 4 == 14 ? 3 : c >> 3 == 30 ? 4 : 0;
    if (!n || p + n > s.size()) bad("not UTF-8");
    uint32_t v = n == 1 ? c : c & (0xff >> (n + 1));
    for (int i = 1; i < n; i++) v = v << 6 | ((unsigned char)s[p + i] & 63);
    p += n;
    return v;
  }
  static int utf8(uint32_t c, uint8_t* o) {
    if (c < 0x80) return o[0] = (uint8_t)c, 1;
    if (c < 0x800) return o[0] = (uint8_t)(0xc0 | c >> 6), o[1] = (uint8_t)(0x80 | (c & 63)), 2;
    if (c < 0x10000) return o[0] = (uint8_t)(0xe0 | c >> 12), o[1] = (uint8_t)(0x80 | (c >> 6 & 63)), o[2] = (uint8_t)(0x80 | (c & 63)), 3;
    return o[0] = (uint8_t)(0xf0 | c >> 18), o[1] = (uint8_t)(0x80 | (c >> 12 & 63)), o[2] = (uint8_t)(0x80 | (c >> 6 & 63)), o[3] = (uint8_t)(0x80 | (c & 63)), 4;
  }
  // code points a .. b (of one length in UTF-8) as sequences of byte ranges
  void ranges(uint32_t a, uint32_t b, std::vector<Seq>& out) {
    uint8_t x[4], y[4];
    const int n = utf8(a, x);
    utf8(b, y);
    std::function<void(int, bool, bool, Seq&)> go = [&](int i, bool lo, bool hi, Seq& q) {  // (lo, hi: still at the first, the last one's bytes)
      if (i == n) { out.push_back(q); return; }
      const int from = lo ? x[i] : 0x80, to = hi ? y[i] : 0xbf;
      auto part = [&](int f, int t, bool l, bool h) {
        q.push_back({El::Bytes, range(f, t)});
        go(i + 1, l, h, q);
        q.pop_back();
      };
      const bool ends_lo = lo && [&] { for (int k = i + 1; k < n; k++) if (x[k] != 0x80) return true; return false; }();
      const bool ends_hi = hi && [&] { for (int k = i + 1; k < n; k++) if (y[k] != 0xbf) return true; return false; }();
      if (from == to) { part(from, to, ends_lo, ends_hi); return; }
      int f = from, t = to;
      if (ends_lo) part(f, f, true, false), f++;
      if (ends_hi) t--;
      if (f <= t) part(f, t, false, false);
      if (ends_hi) part(to, to, false, true);
    };
    Seq q;
    go(0, true, true, q);
  }
  El points(std::vector<std::pair<uint32_t, uint32_t>> v, bool no) {
    std::sort(v.begin(), v.end());
    std::vector<std::pair<uint32_t, uint32_t>> m;
    for (auto& r : v) {
      if (r.first > r.second) bad("a class's range runs backwards");
      if (!m.empty() && r.first <= m.back().second + 1) m.back().second = std::max(m.back().second, r.second);
      else m.push_back(r);
    }
    if (no) {
      std::vector<std::pair<uint32_t, uint32_t>> o;
      uint32_t at = 0;
      for (auto& r : m) {
        if (r.first > at) o.push_back({at, r.first - 1});
        at = r.second + 1;
      }
      if (at <= 0x10ffff) o.push_back({at, 0x10ffff});
      m = o;
    }
    std::array<uint64_t, 4> one{};
    std::vector<Seq> more;
    bool any = false;
    static const uint32_t cut[][2] = {{0, 0x7f}, {0x80, 0x7ff}, {0x800, 0xd7ff}, {0xe000, 0xffff}, {0x10000, 0x10ffff}};  // (no halves of surrogate pairs)
    for (auto& r : m)
      for (int k = 0; k < 5; k++) {
        const uint32_t a = std::max(r.first, cut[k][0]), b = std::min(r.second, cut[k][1]);
        if (a > b) continue;
        if (k == 0) {
          for (uint32_t c = a; c <= b; c++) one[c >> 6] |= uint64_t(1) << (c & 63);
          any = true;
        } else {
          ranges(a, b, more);
        }
      }
    if (!any && more.empty()) bad("a class without letters");
    if (more.empty()) return {El::Bytes, set(one)};
    const int r = fresh();
    if (any) alt(r, {{El::Bytes, set(one)}});
    for (auto& q : more) alt(r, q);
    return {El::Rule, r};
  }
  int number() {
    if (p >= s.size() || !isdigit((unsigned char)s[p])) return -1;
    int64_t v = 0;
    while (p < s.size() && isdigit((unsigned char)s[p])) v = std::min<int64_t>(v * 10 + (s[p++] - '0'), INT32_MAX);
    return (int)v;
  }
  void repeat(Seq& q, size_t from, int lo, int hi) {  // the elements from `from` on, lo to hi times (-1: any number)
    const Seq one(q.begin() + from, q.end());
    q.resize(from);
    if (lo > kMostTimes || hi > kMostTimes) bad(strf("more than %d times", kMostTimes));
    if (hi >= 0 && hi < lo) bad("{m,n} with n below m");
    int r = -1;
    El e;
    if (one.size() == 1) {
      e = one[0];
    } else {
      r = fresh();
      alt(r, one);
      e = {El::Rule, r};
    }
    for (int i = 0; i < lo; i++) q.push_back(e);
    if (hi < 0) {
      const int m = fresh();  // m ::= e m |
      alt(m, {e, {El::Rule, m}});
      alt(m, {});
      q.push_back({El::Rule, m});
    } else if (hi > lo) {
      int in = -1;  // the last one first: x_i ::= e x_(i+1) |
      for (int i = lo; i < hi; i++) {
        const int m = fresh();
        Seq w = {e};
        if (in >= 0) w.push_back({El::Rule, in});
        alt(m, w);
        alt(m, {});
        in = m;
      }
      q.push_back({El::Rule, in});
    }
  }
  Seq sequence(int depth) {
    Seq q;
    for (;;) {
      space(depth > 0);
      if (p >= s.size()) break;
      const char c = s[p];
      const size_t from = q.size();
      if (c == '"') {
        p++;
        while (p < s.size() && s[p] != '"') {
          uint8_t u[4];
          const int n = utf8(point(), u);
          for (int i = 0; i < n; i++) q.push_back({El::Bytes, range(u[i], u[i])});
        }
        if (p >= s.size()) bad("a literal without its end");
        p++;
        if (q.size() > from + 1 && p < s.size() && strchr("*+?{", s[p])) {}  // (the whole literal repeats: repeat() takes it from `from` on)
      } else if (c == '[') {
        p++;
        const bool no = p < s.size() && s[p] == '^';
        p += no;
        std::vector<std::pair<uint32_t, uint32_t>> v;
        while (p < s.size() && s[p] != ']') {
          const uint32_t a = point();
          uint32_t b = a;
          if (p + 1 < s.size() && s[p] == '-' && s[p + 1] != ']') p++, b = point();
          v.push_back({a, b});
        }
        if (p >= s.size()) bad("a class without its end");
        p++;
        q.push_back(points(v, no));
      } else if (c == '.') {
        p++;
        q.push_back(points({}, true));
      } else if (c == '<' && p + 1 < s.size() && s[p + 1] == '[') {
        p += 2;
        const int t = number();
        if (t < 0 || t >= g.v_->size() || p + 1 >= s.size() || s[p] != ']' || s[p + 1] != '>') bad("<[number of a token]> is wanted");
        p += 2;
        q.push_back({El::Token, t});
      } else if (c == '(') {
        p++;
        if (depth > 200) bad("too many brackets inside each other");
        const int r = fresh();
        alternatives(r, depth + 1);
        space(true);
        if (p >= s.size() || s[p] != ')') bad("a bracket without its end");
        p++;
        q.push_back({El::Rule, r});
      } else if (isalnum((unsigned char)c) || c == '_' || c == '-') {
        const size_t at = p;
        const std::string n = name();
        space(false);
        if (s.compare(p, 3, "::=") == 0) { p = at; break; }  // (the next rule)
        q.push_back({El::Rule, rule(n)});
      } else {
        break;
      }
      space(false);
      while (p < s.size() && strchr("*+?{", s[p])) {
        const char o = s[p++];
        int lo = o == '+' ? 1 : 0, hi = o == '?' ? 1 : -1;
        if (o == '{') {
          space(true);
          lo = number();
          space(true);
          if (p < s.size() && s[p] == ',') {
            p++;
            space(true);
            hi = number();
            if (lo < 0) lo = 0;
          } else {
            if (lo < 0) bad("a number is wanted behind {");
            hi = lo;
          }
          space(true);
          if (p >= s.size() || s[p] != '}') bad("} is wanted");
          p++;
        }
        repeat(q, from, lo, hi);
        space(false);
      }
    }
    return q;
  }
  void alternatives(int r, int depth) {
    for (;;) {
      alt(r, sequence(depth));
      space(depth > 0);
      size_t q = p;  // (a line may begin with |)
      if (!depth) {
        space(true);
        if (p >= s.size() || s[p] != '|') { p = q; return; }
      }
      if (p >= s.size() || s[p] != '|') return;
      p++;
      space(true);
    }
  }
  void all() {
    std::set<int> made;
    for (space(true); p < s.size(); space(true)) {
      const std::string n = name();
      space(false);
      if (s.compare(p, 3, "::=") != 0) bad("::= is wanted behind " + n);
      p += 3;
      space(true);
      const int r = rule(n);
      if (!made.insert(r).second) bad("a second rule " + n);
      alternatives(r, 0);
      space(false);
      if (p < s.size() && s[p] != '\n' && s[p] != '\r') bad(strf("'%c' does not belong here", s[p]));
    }
    for (size_t r = 0; r < of.size(); r++)
      if (g.rules_[r].empty()) bad("no rule " + of[r]);
    if (!names.count("root")) bad("no rule root");
  }
};

Grammar::Grammar(const std::string& text, std::shared_ptr<const Vocab> v) : v_(std::move(v)) {
  Parser p{*this, text, 0, {}, {}, {}};
  p.all();
  states_.emplace_back();
  states_[0].by.fill(kDead);
  state_of_[{{}, false}] = kDead;
  std::vector<int> at;
  bool end = false;
  seen_.clear();
  for (int e : rules_[p.names.at("root")]) close(e, -1, at, end, 0);
  start_ = state(std::move(at), end);
  if (start_ == kDead) FAIL("grammar: no text fits it");
}

int Grammar::node(int el, int up) {
  auto [it, made] = node_of_.try_emplace((uint64_t)(uint32_t)el << 32 | (uint32_t)up, (int)nodes_.size());
  if (made) nodes_.push_back({el, up});
  return it->second;
}

// the places in front of a byte or a token, from element el with `up` behind its sequence
void Grammar::close(int el, int up, std::vector<int>& at, bool& end, int depth) {
  if (depth > 1000) FAIL("grammar: a rule that begins with itself");
  if (at.size() > kMostPlaces) FAIL("grammar: too many readings of one text");
  if (!seen_.insert((uint64_t)(uint32_t)el << 32 | (uint32_t)up).second) return;  // (a part that may be empty, any number of times)
  const El& e = els_[el];
  switch (e.kind) {
    case El::Bytes: case El::Token:
      at.push_back(node(el, up));
      return;
    case El::End:
      if (up < 0) end = true;
      else close(nodes_[up].el, nodes_[up].up, at, end, depth + 1);
      return;
    case El::Rule: {
      // (the last element of a sequence: nothing of this rule is left to come back to)
      const int back = els_[el + 1].kind == El::End ? up : node(el + 1, up);
      for (int a : rules_[e.v]) close(a, back, at, end, depth + 1);
      return;
    }
  }
}

int Grammar::state(std::vector<int> at, bool end) {
  std::sort(at.begin(), at.end());
  at.erase(std::unique(at.begin(), at.end()), at.end());
  auto [it, made] = state_of_.try_emplace({at, end}, (int)states_.size());
  if (made) {
    if (states_.size() >= kMostStates) FAIL("grammar: too many states");
    states_.emplace_back();
    states_.back().at = std::move(at);
    states_.back().end = end;
    states_.back().by.fill(-1);
  }
  return it->second;
}

int Grammar::step(int s, uint8_t b) {
  if (states_[s].by[b] >= 0) return states_[s].by[b];
  std::vector<int> to;
  bool end = false;
  seen_.clear();
  for (int n : std::vector<int>(states_[s].at)) {
    const Node x = nodes_[n];
    const El& e = els_[x.el];
    if (e.kind == El::Bytes && sets_[e.v][b >> 6] >> (b & 63) & 1) close(x.el + 1, x.up, to, end, 0);
  }
  const int r = state(std::move(to), end);
  return states_[s].by[b] = r;
}

int Grammar::token(int s, int t) {
  if (t < 0 || t >= v_->size()) return kDead;
  if (const auto it = states_[s].by_token.find(t); it != states_[s].by_token.end()) return it->second;
  std::vector<int> to;
  bool end = false, named = false;
  seen_.clear();
  for (int n : std::vector<int>(states_[s].at)) {
    const Node x = nodes_[n];
    if (els_[x.el].kind == El::Token && els_[x.el].v == t) named = true, close(x.el + 1, x.up, to, end, 0);
  }
  int r = named ? state(to, end) : kDead;
  if (!v_->control(t) && v_->len(t)) {
    int q = s;
    for (int i = 0; i < v_->len(t) && q != kDead; i++) q = step(q, v_->bytes(t)[i]);
    if (q != kDead && named) {  // (both ways)
      to.insert(to.end(), states_[q].at.begin(), states_[q].at.end());
      q = state(to, end || states_[q].end);
    }
    if (q != kDead) r = q;
  }
  if (named) states_[s].by_token[t] = r;  // (the others are quick)
  return r;
}

const std::vector<uint32_t>& Grammar::mask(int s) {
  if (const auto it = masks_.find(s); it != masks_.end()) return it->second;
  if (masks_.size() >= kMasks) masks_.clear();
  std::vector<uint32_t>& m = masks_[s];
  m.assign((size_t)(v_->size() + 31) / 32, 0);
  for (int n : std::vector<int>(states_[s].at))
    if (els_[nodes_[n].el].kind == El::Token) m[els_[nodes_[n].el].v >> 5] |= 1u << (els_[nodes_[n].el].v & 31);
  const std::vector<int>&o = v_->sorted(), &nx = v_->next();
  std::vector<int> at = {s};  // the states behind the first bytes of the token before
  const uint8_t* last = nullptr;
  int ll = 0;
  for (int i = 0; i < (int)o.size();) {
    const int t = o[i], l = v_->len(t);
    const uint8_t* const b = v_->bytes(t);
    int k = 0;
    while (k < std::min(l, ll) && k + 1 < (int)at.size() && b[k] == last[k]) k++;
    at.resize(k + 1);
    while (k < l) {
      const int q = step(at.back(), b[k]);
      if (q == kDead) break;
      at.push_back(q);
      k++;
    }
    last = b;
    ll = (int)at.size() - 1;
    if (k == l) {
      m[t >> 5] |= 1u << (t & 31);
      i++;
      continue;
    }
    // every token that begins with b[0 .. k] is out: those behind i up to the first that differs there
    int j = i + 1;
    if (k + 1 == l) {
      j = nx[i];
    } else {
      while (j < (int)o.size() && v_->len(o[j]) > k && !memcmp(v_->bytes(o[j]), b, (size_t)k + 1)) j = nx[j];
    }
    i = j;
  }
  return m;
}

}  // namespace korat::llm
