// From a row of logits to the next token: a request's sampler. What changes single tokens' logits (penalties, biases) runs on the card in front of the top-k; the rest
// reads the K best there are (Model::Cand). A pass may hold several rows of a sequence, the later ones behind guesses (spec.cpp): each has the penalties the sequence
// would have there.
//
// Order: repetition, presence, frequency, bias, DRY; what may come at all (grammar, page rules, a minimum of tokens); temperature; top-k; typical; min-p; top-p; XTC. Mirostat
// takes the place of what stands behind the temperature. Draws: one a token, so a seed gives the same answer whatever the passes were.
#pragma once
#include <functional>
#include <map>
#include <memory>
#include <random>
#include <set>
#include <string>
#include <vector>
#include <nlohmann/json_fwd.hpp>
#include "llm/grammar.h"
#include "llm/model.h"

namespace korat::llm {

struct Drawn {
  int token = 0;
  float logprob = 0.f;                              // of the model alone: nothing of the sampler in it
  std::vector<std::pair<int, float>> top;           // the likeliest, likewise
};

class Sampler {
 public:
  // The fields of a request ("generate", serve.cpp); eos: what ends an answer where it names no `stop`. Throws what is wrong
  void read(const nlohmann::json& j, const std::vector<int>& eos, int vocab, const std::shared_ptr<const Vocab>& v,
            const std::function<std::shared_ptr<Grammar>(const std::string&)>& grammar);
  void prompt(const std::vector<int>& ids);         // (a repetition penalty counts it)
  // the penalties of a pass's rows: the first behind what was drawn so far, the others behind one of `ahead` more each
  void penalties(const std::vector<int>& ahead, Item& it) const;
  // the next token from the row's best: row `row` of the model's last forward_topk, which is asked for more where none of these fits the grammar (Model::masked_topk)
  Drawn next(const Model::Cand& c, Model& m, int row);
  // the row's raw values are wanted beside the penalised ones (Item::raw)
  bool raw() const { return logprobs >= 0; }
  bool stops(int t) const { return stop.count(t) > 0; }
  // whether guesses can be drawn against (what it takes away from a row depends on the text in front of it in ways `penalties` does not follow)
  bool guessable() const { return !(dry_mult > 0.f); }

  const std::vector<int>& out() const { return out_; }
  float temperature = 0.7f, top_p = 0.8f, min_p = 0.f, typical = 1.f;
  int top_k = 20;
  float presence = 0.f, frequency = 0.f, repetition = 1.f;
  int last_n = -1;                                  // tokens the penalties look back (-1: all)
  float xtc_p = 0.f, xtc_t = 0.1f, sigma = 0.f;
  float dyn_range = 0.f, dyn_exp = 1.f;
  float dry_mult = 0.f, dry_base = 1.75f;
  int dry_allowed = 2, dry_last = -1;
  std::vector<std::vector<int>> dry_break;
  int mirostat = 0;
  float tau = 5.f, eta = 0.1f;
  int min_tokens = 0, logprobs = -1;
  std::map<int, float> bias;
  std::set<int> stop;

 private:
  struct Pen { float a = 1.f, b = 1.f, c = 0.f; bool operator==(const Pen& o) const { return a == o.a && b == o.b && c == o.c; } };
  Pen pen(int t, int seen, int written) const;
  void dry(const std::vector<int>& text, std::map<int, float>& c) const;
  int forced(std::vector<int>& no) const;           // what has to come (-1: nothing), what must not
  int draw(std::vector<std::pair<int, float>>& v);  // (token, logit), the best first
  void took(int t);
  bool shaped() const { return gram_ && inside_; }

  std::mt19937_64 rng_;
  std::vector<int> text_;                           // prompt and answer
  size_t from_ = 0;                                 // where the answer begins
  std::vector<int> out_;
  std::map<int, int> seen_, wrote_;                 // how often each token stands in the text, in the answer
  float mu_ = 0.f;
  // Unlimited-OCR 2's rules (serve.cpp's head)
  struct { int token = -1, count = 0, most = 0, end = -1, seen = 0, length = 0; } pages_;
  int ngram_ = 0, window_ = 0;
  // the shape of the answer: from the start, or behind a token that opens it, once or each time
  std::shared_ptr<Grammar> gram_;
  int state_ = 0, after_ = -1;
  bool inside_ = false, again_ = false;
  // thinking: at most so many tokens between two of its tokens, then these
  struct { int open = -1, close = -1, most = -1, used = 0; bool in = false; std::vector<int> then; size_t at = 0; } think_;
  int vocab_ = 0;
};

}  // namespace korat::llm
