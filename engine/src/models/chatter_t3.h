// T3, the token model of Chatterbox (ResembleAI): a voice and a text -> speech tokens, 25 a second (models/s3gen.h makes the sound of them).
//   Chatterbox, Multilingual  a Llama of 30 layers; in front of the text the speaker's vector, 32 rows a perceiver makes of the voice's own speech tokens, and how exaggerated it
//                             is to speak; learned positions for text and speech; two rows a step, the second without the text (guidance)
//   Turbo, Nano               a GPT-2 of 24 (12) layers; the speaker's vector and the voice's speech tokens as they are; no guidance
// A step of all sequences side by side is a pass of PlainNet; the tokens are drawn on the host in the order of the official processors.
#pragma once
#include <functional>
#include <memory>
#include <string>
#include <vector>
#include "models/lora_files.h"
#include "models/plain_net.h"

namespace korat {

class ChatterT3 {
 public:
  enum class Kind { English, Multilingual, Turbo };        // (Turbo: Nano too)
  struct Voice {
    std::vector<float> speaker;                            // [256], VoiceEncoder's
    std::vector<int> tokens;                               // speech tokens of the recording's beginning, at most prompt_len()
    std::vector<float> rows;                               // instead of both: T3's rows of them as a file has them ready (models/chatter_files.h "t3.rows")
  };
  struct Request {
    std::vector<int> text;                                 // as its tokenizer makes them, without start and stop
    const Voice* voice = nullptr;
    float exaggeration = 0.5f, guidance = 0.5f;            // (neither with Turbo)
    float temperature = 0.8f, top_p = 1.f, min_p = 0.05f, repetition = 1.2f;
    int top_k = 0;                                         // 0: all; Turbo's alone
    int most = 1000;                                       // tokens
    uint64_t seed = 0;
    const std::vector<float>* numbers = nullptr;           // tests: what a token is drawn with, in [0, 1)
  };
  using More = std::function<bool(int k, int token)>;      // false: request k is to stop

  static bool is_t3(const SafeTensors& st);
  // loras: PEFT's folders (models/speech_lora.h), added as the weights load: the layers', the voice's, the heads', and tables trained anew. beside: the second file of a GGUF pair
  void load(const std::string& path, const StagePrec& prec, const std::vector<LoraSpec>& loras = {}, const std::string& beside = "");
  void unload() { *this = ChatterT3(); }
  bool loaded() const { return net_.loaded(); }
  Kind kind() const { return kind_; }
  int words() const { return text_n_; }                    // of the text's vocabulary
  int prompt_len() const { return kind_ == Kind::Turbo ? 375 : 150; }
  size_t bytes() const;
  std::string desc() const { return desc_; }

  static constexpr int kSpeech = 6561;                     // speech tokens; behind them start and stop
  // up to `side` requests side by side; the tokens of a request in order, its stop token not among them
  void generate(const std::vector<Request>& q, int side, const More& more);
  struct Stats { int prompt = 0, tokens = 0, steps = 0; double prompt_ms = 0, steps_ms = 0; } stats;
  std::function<void(int k, const char*, const float*, size_t)> tap;  // tests: of request k "prompt" its rows, "logits" of every step [1 or 2][speech vocabulary]

  // the token of a row of logits (cond, uncond or null) for the processors of `kind`; seen: tokens that count for the penalty, u in [0, 1)
  static int draw(Kind kind, const Request& r, const float* cond, const float* uncond, int V, const std::vector<uint8_t>& seen, float u);

 private:
  std::vector<float> prompt(const Request& q, bool uncond) const;   // [rows][H]
  std::vector<float> perceive(std::vector<float> h) const;          // the voice's tokens as rows -> [32][H]

  Kind kind_ = Kind::English;
  PlainNet net_;
  Linear head_;
  DBuf head_b_;
  int H_ = 0, V_ = 0, text_n_ = 0;
  std::vector<float> text_, text_pos_, speech_, speech_pos_, spk_w_, spk_b_, emo_;   // tables on the host
  struct { std::vector<float> query, nw, nb, qw, qb, kw, kb, vw, vb, ow, ob; int n = 0; } per_;
  std::string desc_;
  mutable std::vector<std::pair<std::vector<int>, std::vector<float>>> seen_;        // the last voices' 32 rows
};

}  // namespace korat
