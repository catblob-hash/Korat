// What an answer may look like: a context-free grammar over bytes and tokens, asked which tokens may come next. Schemas, regular expressions and lists of choices are made
// into this text by the caller (backend/src/shape.rs).
//
// The text is llama.cpp's GBNF: `name ::= ...`, "literals", [classes], [^..], `.`, groups, |, * + ? {m,n}, # comments, and <[id]>: the token of that number, whatever its text. `root` is
// where it begins.
//
// Classes of code points become sequences of byte ranges, so a token may end inside a letter. A state is the set of places the text can be at, each a stack of
// rules; states are numbered when they are first met and a step from one by a byte is worked out once. After a few answers of a kind everything is a table look-up:
// some 256 candidates are asked for in microseconds. All tokens at once (`mask`) are asked for only where none of the candidates fits; masks are kept by state.
#pragma once
#include <array>
#include <cstdint>
#include <map>
#include <memory>
#include <set>
#include <string>
#include <unordered_map>
#include <vector>

namespace korat::llm {

// The bytes of every token, from the caller: a file of [count: u32] then a token each [length: u16][flags: u8][bytes]; flags 1: a control token, no text
class Vocab {
 public:
  explicit Vocab(const std::string& path);
  int size() const { return (int)at_.size() - 1; }
  const uint8_t* bytes(int t) const { return data_.data() + at_[t]; }
  int len(int t) const { return (int)(at_[t + 1] - at_[t]); }
  bool control(int t) const { return control_[t]; }
  std::string text(int t) const { return std::string((const char*)bytes(t), len(t)); }
  // the tokens with text in the order of their bytes; next[i]: the first behind i that does not begin with i's bytes
  const std::vector<int>& sorted() const { return sorted_; }
  const std::vector<int>& next() const { return next_; }

 private:
  std::vector<uint8_t> data_;
  std::vector<uint32_t> at_;
  std::vector<uint8_t> control_;
  std::vector<int> sorted_, next_;
};

class Grammar {
 public:
  // throws what is wrong with the text
  Grammar(const std::string& text, std::shared_ptr<const Vocab> v);
  int start() const { return start_; }
  static constexpr int kDead = 0;                // the state nothing leads out of
  int step(int state, uint8_t byte);
  int token(int state, int t);                   // behind the whole of token t
  bool may_end(int state) const { return states_[state].end; }
  bool must_end(int state) const { return states_[state].at.empty(); }  // (and may)
  // one bit a token, those that may come next; valid until the next call
  const std::vector<uint32_t>& mask(int state);
  size_t states() const { return states_.size(); }

 private:
  struct El {                                    // of a rule's sequence
    enum Kind : uint8_t { Bytes, Token, Rule, End } kind = End;
    int v = 0;                                   // set of bytes, token, rule
  };
  struct Node { int el, up; };                   // a place: the element to match, then on at `up` (-1: nothing behind)
  struct State {
    std::vector<int> at;                         // nodes whose element is Bytes or Token
    bool end = false;
    std::array<int, 256> by;                     // -1: not asked yet
    std::map<int, int> by_token;
  };
  struct Parser;
  int node(int el, int up);
  void close(int el, int up, std::vector<int>& at, bool& end, int depth);
  int state(std::vector<int> at, bool end);

  std::shared_ptr<const Vocab> v_;
  std::vector<El> els_;
  std::vector<std::vector<int>> rules_;          // a rule's sequences, by their first element
  std::vector<std::array<uint64_t, 4>> sets_;
  std::vector<Node> nodes_;
  std::set<uint64_t> seen_;                      // (element, up) pairs of the step at work
  std::unordered_map<uint64_t, int> node_of_;
  std::vector<State> states_;
  std::map<std::pair<std::vector<int>, bool>, int> state_of_;
  int start_ = 0;
  std::map<int, std::vector<uint32_t>> masks_;
};

}  // namespace korat::llm
