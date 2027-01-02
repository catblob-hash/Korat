// What a constrained text may go on with: YAML between <think> and </think>, each field from its own choices, a given one written down as it is; and draws from
// logits (temperature, then top-k, then top-p). Pure host code, used by tests/plan_test.cpp
#pragma once
#include <functional>
#include <nlohmann/json.hpp>
#include <string>
#include <vector>

namespace korat::llm {

struct PlanField {
  std::string name;
  std::vector<int> head;                 // "bpm:"
  std::vector<int> given;                // " 120\n": nothing is asked
  std::vector<std::vector<int>> values;  // " 30\n", " 31\n" ..: every choice, with the newline token at its end
  bool text = false;                     // the caption: free text, YAML's further lines indented
  bool first = false;                    // the likeliest first token is taken (language)
  bool whole = false;                    // ends as soon as it may (keyscale, language, timesignature: no choice is the start of another)
};

// What may come next, as the official code's state machine has it. Pure host code
class PlanGrammar {
 public:
  std::vector<int> open, close;          // "<think>\n"; what stands behind the last field ("</think>": the caller's, not generated)
  std::vector<PlanField> fields;         // in the order they are written
  int newline = 198, backtick = -1, codes_lo = 0, codes_n = 0;
  int caption_max = 512;

  static PlanGrammar parse(const nlohmann::json& j);
  void begin(const std::vector<std::string>* texts);  // the vocabulary's tokens as text
  bool done() const { return done_; }
  std::vector<int> forced();             // what must come next, taken as written; empty: ask `next`
  // The tokens allowed for this row of logits; empty: all of them (codes: but for the audio codes, and the backtick)
  std::vector<int> next(const float* logits, int V, bool& no_codes);
  void push(int token);                  // the one that was drawn

 private:
  std::vector<int> allowed() const;
  void leave(int field);                 // on to the field behind it
  void enter(int field, bool named);
  const std::vector<std::string>* texts_ = nullptr;
  bool done_ = false, started_ = false, named_ = false;
  int at_ = -1;
  std::vector<int> prefix_;
  bool after_newline_ = false, ending_ = false;
  int count_ = 0;
  std::string pending_;
};

// texts of the tokens in <dir>/vocab.json (GPT-2's byte alphabet undone), by id
std::vector<std::string> token_texts(const std::string& vocab_json);

// Draws from logits: temperature, the top_k largest (0: all), the likeliest ones that make up top_p; at most `only` where that is not empty
int plan_draw(const float* logits, int V, const std::vector<int>& only, float temperature, int top_k, float top_p, const std::function<double()>& uniform);

// ... from the best candidates of a row, largest first; mass: sum over the whole row of e^((v - v0) / T). reached: whether these make up top_p of it (else the
// draw is not one of the whole row's)
int plan_draw_sorted(const std::vector<std::pair<float, int>>& c, double T, double mass, int top_k, float top_p, const std::function<double()>& uniform, bool* reached);
bool plan_larger(const std::pair<float, int>& a, const std::pair<float, int>& b);

}  // namespace korat::llm
