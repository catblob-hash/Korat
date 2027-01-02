// Kokoro-82M (hexgrad, v1.0 and v1.1-zh; StyleTTS 2 with an iSTFTNet and without its diffusion): phonemes and a voice's style vector -> 24 kHz sound, in fp32 as the official
// code runs it.
//   PL-BERT (an ALBERT of 12 layers that share their weights) reads the phonemes; three bidirectional LSTMs with the style between them (d), a fourth, and a linear say how many
//   frames of 25 ms each phoneme lasts; d, a phoneme's column repeated so often, goes through a fifth LSTM and two stacks of style-normed convolutions: pitch and loudness, two
//   values a frame. A second text encoder (convolutions, an LSTM), repeated likewise, is what the decoder says: five style-normed blocks, then an iSTFTNet, each of whose two
//   stages adds what it reads of a harmonic source at that pitch.
// The voice's half of every LSTM input is the same in all rows: it goes into the biases, as the factors 1 / sqrt 2 and 1 / 3 go into the weights behind them.
// All requests' LSTM layers run side by side; the sounds are made one after the other.
#pragma once
#include <functional>
#include <string>
#include <vector>
#include "arch/seq1d.h"
#include "arch/style1d.h"
#include "models/codec1d.h"

namespace korat {

// a GGUF or ONNX file's tensors by the makers' names. beside: the second file of llama.cpp's pair
void kokoro_names(SafeTensors& st, const std::string& beside);

class Kokoro {
 public:
  static constexpr int kRate = 24000, kFrame = 600;  // samples of a second, of a frame
  struct Request {
    std::vector<int> ids;           // phonemes, 0 in front and behind; at most longest()
    std::vector<float> style;       // [2 style_dim]: the decoder's half, the prosody's
    float speed = 1.f;
    uint64_t seed = 0;              // of the source's noise
    const std::vector<float>* noise = nullptr;  // tests: that noise itself, a value a sample
    const std::vector<float>* pitch = nullptr;  // tests: the pitch the decoder gets instead of the predicted one [2 frames]
    const std::vector<float>* source = nullptr; // tests: the source's spectrum [22][240 frames + 1]
  };
  struct Speech {
    std::vector<float> samples;
    std::vector<int> frames;        // of every phoneme
  };

  static bool is_kokoro(const SafeTensors& st);
  // its config.json beside it, the published sizes where there is none. beside: the second file of llama.cpp's GGUF pair (mmproj-Kokoro-..), what stands around PL-BERT and the voices
  void load(const std::string& path, const std::string& beside = "");
  void unload() { *this = Kokoro(); }
  bool loaded() const { return !text_.empty(); }
  size_t bytes() const { return bytes_; }
  int longest() const { return max_pos_; }
  int symbols() const { return n_token_; }
  int style() const { return 2 * S_; }
  size_t work(int frames) const;       // what the decoder holds at once for a sound of so many frames

  // each request's sound as it is done, in their order; false: stop
  using On = std::function<bool(int k, Speech& s)>;
  void speak(const std::vector<Request>& q, const On& on) const;
  std::function<void(const char* name, const float* p, size_t n)> tap;  // tests (device pointers)

 private:
  // the rows a style vector's linear makes: [n][S] and its constant; their place among a request's numbers on the card
  struct Fc { std::vector<float> w, b; int n = 0; size_t at = 0; };
  struct Styled { Fc fc; int C = 0; float eps = 1e-5f; };                   // AdaIN of C channels
  struct Block { Styled n1, n2; Conv1dLayer c1, c2, sc; DBuf pw, pb; bool up = false; };  // sc empty: the input itself
  struct Unit { Styled n1, n2; Conv1dLayer c1, c2; DBuf a1, a2; };
  struct Res { std::vector<Unit> u; };
  struct Lstm { Conv1dLayer in; DBuf w; Fc style; std::vector<float> b; size_t at = 0; int H = 0; };  // in: x -> [forward | backward] products, without the bias
  struct Text { Conv1dLayer c; DBuf w, b; };
  struct Numbers;                                                           // what a request's style makes of all these, on the card
  struct Loader;

  Numbers numbers(const std::vector<const float*>& styles) const;
  void bert(const std::vector<int>& ids, float* out) const;                 // [hidden][T]
  void lstm(const Lstm& l, const std::vector<const float*>& x, const std::vector<int>& T, const Numbers& num, const std::vector<float*>& y) const;
  void norm(const Styled& s, const float* gb, const float* x, int T, float* y, kern::StyleAct act, const DBuf* ab, float slope = 0.f) const;
  DBuf block(const Block& b, const float* gb, const float* x, int T, float leak = 0.f) const;  // leak: y through a leaky ReLU
  DBuf res(const Res& r, const float* gb, const float* x, int T) const;
  std::vector<float> curve(const std::vector<Block>& b, const Conv1dLayer& proj, const float* gb, const float* x, int F) const;
  void t(const char* n, const float* p, size_t k) const { if (tap) tap(n, p, k); }

  int D_ = 0, S_ = 0, max_dur_ = 0, n_token_ = 0, max_pos_ = 0;
  // PL-BERT
  int E_ = 0, A_ = 0, layers_ = 0;
  std::vector<float> emb_, pos_, sym_;                                      // tables on the host: [symbols][E], [positions][E], [symbols][D]
  std::vector<float> en_w_, en_b_;
  Conv1dLayer map_, qkv_, o_, f1_, f2_, out_;
  DBuf n1w_, n1b_, n2w_, n2b_;
  // prosody
  std::vector<Lstm> dur_;                                                   // the three, then the fourth
  std::vector<Styled> dnorm_;
  Lstm shared_, words_;
  Conv1dLayer dproj_, f0_proj_, n_proj_;
  std::vector<Block> f0_, loud_;
  std::vector<Text> text_;
  // decoder
  std::vector<float> f0c_, nc_;                                             // convolutions of 3 taps and their constant
  std::vector<Block> dec_;
  Conv1dLayer asr_;
  std::vector<Conv1dLayer> nconv_, ups_;
  std::vector<Res> nres_, rb_;
  Conv1dLayer post_;
  DBuf win_, itab_, iends_;
  std::vector<float> src_w_;
  float src_b_ = 0.f;
  int R_ = 3, scale_ = 300;
  size_t bytes_ = 0, numbers_ = 0, biases_ = 0;
};

}  // namespace korat
