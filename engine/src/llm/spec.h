// Speculative decoding: what the server's loop and the tests share. The passes are Model's (Item::run, accept, guess: spec.cpp, mtp.cpp).
#pragma once
#include <string>
#include <vector>
#include "llm/model.h"

namespace korat::llm {

struct SpecOpts {
  enum Kind { Off, Mtp, Block } kind = Off;  // by the next-token layer, by a block drafter (dflash.cpp)
  bool any = false;      // auto: the drafter that lies beside the model where it is worth its memory, else the layer
  int k = 0;             // guesses a pass; 0: as many as pay (SpecPlan)
  std::string file;      // the drafter in a file of its own
  bool mtp() const { return kind == Mtp; }
};
SpecOpts parse_spec(const std::string& s);  // off | auto | mtp[:k] | dflash[:k]

// What a sequence is like: how often a guess held behind those that held, how many of its tokens stand below 64 k and 128 k
struct Habit {
  double hold = 0.8, near[2] = {0.99, 0.99};
  void token(int t);
};

// How many guesses a round (guesses, pass and draws) should have. More are worth their time if the tokens they may bring, at what a token takes now, are: a token's time and that of a round by its guesses
// are measured as they run (medians of the last few: experts come from the disk now and then, other programs use the card); that a guess holds is read off its own probability, by how often
// others with as much held. Counts nobody looked at for a while are tried again now and then
class SpecPlan {
 public:
  SpecPlan(const SpecOpts& o, int rows, int top = 7) : o_(o), rows_(rows), top_(top) {}  // rows: Model::run_rows; top: Model::plan_guesses
  int room(int seqs) const;                          // guesses a sequence, at most: 0 where so many have no room for one
  int most(const std::vector<Habit*>& seqs);         // for a round of these sequences: 0 and up
  bool more(const std::vector<Habit*>& seqs, const std::vector<float>& p);  // behind each guess, its probability for each of them: another one?
  int reach(const std::vector<Habit*>& seqs) const;  // among how many of the first tokens to guess (Model::guess): the smallest part that has nearly all of what they say
  void round(int seqs, int k, double ms, int tokens);  // one is over, k guesses a sequence
  void held(Habit& h, int seq, int offered, int took);  // of the guesses for sequence `seq` of the round the first `took` held
  bool open() const { return !o_.k; }                // (a fixed number asks for no `more`)
  std::string str() const;

 private:
  struct Cell {
    static constexpr int kLast = 5;
    double ms[kLast] = {}, est = 0;
    int64_t at[kLast] = {}, seen = 0;
    int n = 0;
    void add(double x, int64_t round);
  };
  struct Pace { Cell by[kRunRows]; double ms = 0, tokens = 0; int64_t rounds = 0; };
  double cost(const Pace& t, int k) const;           // ms of a round with k guesses; below 0: nothing known
  bool pays(const Pace& t, int k, const std::vector<Habit*>& seqs) const;  // more than k
  SpecOpts o_;
  int rows_, top_, most_ = 0, forced_ = -1;
  Pace t_[kern::kSegMaxRows + 1];
  std::vector<double> chain_;                        // that all guesses of a sequence hold so far
  std::vector<std::vector<float>> p_;                // their probabilities
  double sure_[10] = {.05, .15, .25, .35, .45, .55, .65, .75, .85, .95};  // how often guesses of a probability held
  int64_t offered_ = 0, took_ = 0;
};

// tests (spec_test.cpp)
int runs_test(Model& m, const std::vector<int>& ids, int chunk, int prefix, int steps, int seqs);
int speed_test(Model& m, const std::vector<int>& ids, int chunk, int prefix, int reps);
int guess_test(Model& m, const std::vector<int>& ids, int chunk, int prefix, int steps, int k, const std::string& out);

}  // namespace korat::llm
