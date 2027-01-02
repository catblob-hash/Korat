// The planner of ACE-Music V1 Flash, stage by stage (llm/loop.cpp runs its layers): a plan and a score as text, then 25 music tokens a second, one text that goes on. A stage may write

//   a token that stands c times among the last `window` ones of the stage: its logit / penalty^c, or times it below 0; the temperature; the top_k best, of equal ones the lowest ids;
//   made to sum to 1, the likeliest of them that make up top_p, the one that crosses it too; one draw.
// With a drafter (llm/draft.h) a pass checks up to seven guesses at once. Guess d_i was drawn by the same rule from the drafter's numbers, with probability q_i(d_i); it stays with
// min(1, p_i(d_i) / q_i(d_i)), p_i the planner's; the first that does not is drawn anew from max(p_i - q_i, 0), and behind a block that stays whole one more token from p: every token
// has the planner's distribution, whatever the guesses are. (The draws differ from those without a drafter, so a seed gives another song.)
// Between the stages the text is read and put together anew: that is the caller's, who has the tokenizer.
#pragma once
#include <cstdint>
#include <functional>
#include <map>
#include <memory>
#include <random>
#include <string>
#include <vector>
#include "llm/model.h"

namespace korat::llm {

struct SongStage {
  std::vector<int> prefix;             // everything before the stage
  std::vector<int> done;               // what the stage has written before (it goes on behind them; they count for the penalty and the limit)
  int limit = 0;                       // tokens the stage may have in all
  int from = 0, to = 0;                // the ids it may write: [from, to) ...
  std::vector<int> stops;              // ... and those that end it
  float temperature = 1.f, top_p = 1.f, penalty = 1.f;
  int top_k = 0, window = 0;
  uint64_t seed = 0;
};

// what a stage's rule makes of a row's best candidates (value, id), or of the whole row: the ids that may be drawn and their probabilities, likeliest first
struct SongRule {
  explicit SongRule(const SongStage& s) : s_(&s) {}
  // recent: the stage's tokens, of which the last `window` count
  void apply(std::vector<std::pair<float, int>>& c, const std::vector<int>& recent, std::vector<int>& ids, std::vector<double>& p) const;
  bool may(int id) const;
  Model::Run run() const;              // the part of the vocabulary that holds them
  int candidates() const;              // how many of a row's best are enough for that; 0: only the whole row is
 private:
  const SongStage* s_;
};
int song_draw(const std::vector<double>& p, std::mt19937_64& g);  // the place of one of them
struct SongLaw {
  std::vector<int> ids;
  std::vector<double> p;
  double of(int t) const;
};
// what stands in the place of guess d, drawn from q, so that it has the law p: d itself (true), or `other`
bool song_keep(const SongLaw& p, const SongLaw& q, int d, std::mt19937_64& g, int& other);

class Drafter;

class SongWriter {
 public:
  // guesses from elsewhere (tests): what may follow the tokens so far, at most n; each stands for a certain guess (q = 1)
  using Guess = std::function<std::vector<int>(const std::vector<int>& so_far, int n)>;
  static constexpr int kGuesses = 7;
  // takes a sequence and reads what stands before the stage. d: made for this model and this stage's tokens
  SongWriter(Model& m, const SongStage& s, Drafter* d = nullptr, Guess g = nullptr);
  ~SongWriter();
  SongWriter(const SongWriter&) = delete;
  SongWriter& operator=(const SongWriter&) = delete;
  int next();                          // a token; -1: the stage is over
  bool stopped() const { return stop_ >= 0; }  // by one of `stops` (else by its length)
  int stop() const { return stop_; }
  const std::vector<int>& tokens() const { return out_; }  // done and all since
  void rewind(int n, uint64_t seed);   // back to the first n of them, the draws from another seed
  struct Stats { int steps = 0, rounds = 0, guesses = 0, kept = 0; double read_ms = 0, write_ms = 0; } stats;  // passes; those with guesses, these and how many stayed

 private:
  void read(const std::vector<int>& t);  // all but the last token, which the next step reads
  void step();
  void round(int n);
  std::vector<Model::RunCand> rows(const std::vector<int>& t);  // a pass over the tokens: every row's candidates, ids as they are
  void draw(Model::RunCand& c, const std::vector<int>& recent, std::vector<int>& ids, std::vector<double>& p) const;
  Drafter* d_ = nullptr;
  Guess guess_;
  std::vector<int> queue_;             // tokens the last pass made that nobody has asked for yet
  int plain_ = 0, tried_ = 0, stayed_ = 0;  // passes without guesses still to go; the last rounds
  Model& m_;
  SongStage s_;
  SongRule rule_;
  std::mt19937_64 g_;
  int slot_ = -1, last_ = -1, stop_ = -1;
  std::vector<int> out_;
};

// The planner as a listener: which music tokens a sound has (HoppouAI's "LM audio tokenizer": LoRA weights over the planner in bf16, two rounds of the loop, LoadOpts::lora; acemusic/

// them twice, in the user's turn and, with `slot` added, as the answer, whose states the head reads. Long sounds in windows of 5000 frames, 4000 apart, whose votes are weighed over
// 400 frames from their edges.
struct SongEar {
  std::vector<int> head, tail;         // the prompt's tokens before the frames and between them and the answer
  int first = 0, codes = 0;            // the music tokens
  int window = 5000, stride = 4000, edge = 400;
};
std::vector<int> song_tokens(Model& m, const std::string& projector, const SongEar& e, const std::vector<float>& latent, const std::function<bool(int done, int of)>& tell);

std::vector<uint16_t> loop_first_states(int rows, int H);  // the looped planner's table of first states, bf16 (loop.cpp)

// texts of the tokens by id, out of a Hugging Face tokenizer.json (its vocabulary and the added tokens)
std::shared_ptr<const std::vector<std::string>> tokenizer_texts(const std::string& path);

}  // namespace korat::llm
