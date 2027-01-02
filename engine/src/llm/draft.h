// The drafter of ACE-Music V1 Flash ("DSpark", the makers' drafter/): a small network that guesses the next up to eight music tokens in one pass, which the planner then checks in one pass
// of its own. It never sees the tokens before, only what the planner's residual was behind five visits of its layers (Model::Taps), made one row a token by `fc`:
//   h = norm(fc [tap 1 | .. | tap 5]);  each of five Qwen3 layers keeps K and V of h (no layer reads another's);
//   a guess: rows [the token that is to come next, mask x 7] -> norm(embedding) -> the five layers, every row sees all of h and the first row (its own key only there) -> norm -> the
//   planner's head; row i then gets w2 w1[the token before it] added, one row after the other, since token i is drawn before row i + 1 is looked at.
// What the tokens are drawn by is the caller's (llm/planner.h), and so is the check that keeps the planner's distribution.
#pragma once
#include <functional>
#include <memory>
#include <string>
#include <vector>
#include "llm/model.h"
#include "models/plain_net.h"

namespace korat::llm {

class Drafter {
 public:
  static constexpr int kBlock = 8;
  // dir: the folder (config.json, model.safetensors). run: the tokens it guesses among (Model::Run::plain)
  void load(const std::string& dir, Model& m, const Model::Run& run);
  const std::string& dir() const { return dir_; }
  size_t bytes() const { return bytes_; }
  Model::Taps& taps() { return taps_; }
  void reset();                        // nothing read yet
  int len() const { return len_; }
  void feed(int n);                    // the first n rows of the pass the planner has just made
  // guesses behind the token `next`, which nobody has read yet: pick(i, the K best of row i, ids from run.lo on) says which one place i gets (a token id), or -1: no more
  std::vector<int> draft(int next, int n, int K, const std::function<int(int, Model::RunCand&)>& pick);
  std::vector<float> last_logits(int n);  // (tests) the rows of the last guess, behind the Markov head: [n][run.n]

 private:
  void grow(int len);
  void first_row(int t, uint16_t* to) const;
  static constexpr int kv_page() { return 64; }
  Model* m_ = nullptr;
  std::string dir_;
  std::shared_ptr<SafeTensors> st_;
  Model::Run run_;
  Model::Taps taps_;
  PlainNet net_;
  DBuf hnorm_, cs_, zero_, ident_, eight_, table_;
  Linear w2_;
  const uint16_t* w1_ = nullptr;
  int64_t rows1_ = 0;
  int len_ = 0, run_a_ = 0, mask_ = 0, pages_ = 0;
  size_t bytes_ = 0;
  std::vector<float> hn_;
  DBuf in_, lg_, x_, wrow_, tv_, ti_;
};

}  // namespace korat::llm
