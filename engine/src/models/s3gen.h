// Chatterbox's S3Gen (ResembleAI; from CosyVoice 2): speech tokens, 25 a second, and a recording's voice -> 24 kHz sound; and what makes that voice of a recording. In fp32, as the
// official code runs it.
//   S3Flow       tokens (the recording's own in front) through 6 transformer layers with relative positions, twice as many rows, 4 more -> 80 values a frame of 20 ms; from there a
//                1-D U-Net of causal convolutions and 56 transformer blocks makes mel rows of noise in 10 Euler steps, each with and without all it is told (guidance 0.7), or, a
//                mean flow (Chatterbox Turbo), in 2 steps without
//   Hift         mel rows -> samples: a pitch predictor, the harmonics of that pitch as a source, a HiFi-GAN of three stages that reads the source's spectrum, an inverse STFT
//   S3Tokenizer  16 kHz -> tokens: two halving convolutions, 6 transformer layers with a memory (a depthwise convolution over the values), 3^8 codes by rounding
//   CamPlus      16 kHz -> 192 numbers of the speaker: small 2-D convolutions over a filter bank, a densely connected TDNN with context gates, mean and deviation
//   VoiceEncoder 16 kHz -> 256 numbers of the speaker for T3 (ve.safetensors): three LSTM layers over pieces of 1.6 s
// Planes [channels][times]; in the flow rows of whole 16 (32) times, what lies behind the last frame is never read as a key.
#pragma once
#include <cstdint>
#include <functional>
#include <map>
#include <memory>
#include <string>
#include <vector>
#include "arch/s3.h"
#include "arch/seq1d.h"
#include "models/codec1d.h"
#include "models/layers.h"

namespace korat {

using S3Tap = std::function<void(const char* name, const float* p, int C, int T, int ld)>;  // tests: planes [C][ld] on the card, T of each row

struct S3Norm { DBuf w, b; int C = 0; float eps = 1e-5f; size_t bytes() const { return w.size() + b.size(); } };

// The U-Net's transformer blocks in the DiTs' formats, where the caller chose one (s3gen_low.cpp)
struct S3Low {
  struct Block { Linear qkv, out, up, down; DBuf n1w, n1b, n2w, n2b; };
  std::vector<Block> v;
  StagePrec prec;
  size_t bytes = 0;
  void load(const SafeTensors& st, const std::vector<std::string>& blocks, const StagePrec& p);
  void open(int B, int T, int L) const;    // B sequences of L rows (a multiple of 32), T of them read
  void run(size_t i, float* x) const;      // block i on rows [B L][C] fp32, in place

 private:
  struct Work { QAct qa, qh; DBuf q, k, vt, v, rows, o, h; int M = 0; };
  mutable Work w_;
  mutable DBuf lo_hi_;
  mutable int B_ = 0, T_ = 0, L_ = 0;
};

class S3Flow {
 public:
  static constexpr int kMel = 80;
  void load(const SafeTensors& st, const std::string& prefix = "flow.", const StagePrec& blocks = {});  // blocks: of the U-Net's transformer blocks; nothing set: fp32
  bool loaded() const { return !up_.empty(); }
  bool mean_flow() const { return !mix_.empty(); }
  int vocab() const { return V_; }
  size_t bytes() const { return bytes_; }
  size_t work(int tokens) const;
  // tokens behind `prompt`, whose mel rows [frames][80] and speaker vector [192] are given; z [80][2 (prompt + tokens)] -> planes [80][frames], frames = 2 (prompt + tokens) - the prompt's
  DBuf run(const std::vector<int>& prompt, const std::vector<int>& tokens, const std::vector<float>& mel, const std::vector<float>& speaker, const std::vector<float>& z, int steps, int& frames) const;
  S3Tap tap;

 private:
  struct Layer { S3Norm n1, n2; Conv1dLayer qkv, pos, bias, out, f1, f2; };          // of the encoder; bias: (v - u) of every head as a linear over pos' outputs
  struct Block { S3Norm n1, n2; Conv1dLayer qkv, out, f1, f2; };                     // of the U-Net
  struct Res { Conv1dLayer c1, c2, sc; S3Norm n1, n2; std::vector<float> tw, tb; };  // tw, tb: the time's linear (on the host)
  struct Stage { Res res; std::vector<Block> blocks; Conv1dLayer conv; size_t low = 0, n = 0; };  // conv: behind the first and the last stage; low: S3Low's blocks, n of them
  struct Table { DBuf p, c; int R = 0; };                                            // of a layer: head_attn1d's
  struct Tables { int most = 0, zero = 0; std::vector<Table> t; };                   // for up to so many rows
  struct Loader;
  void encode(const std::vector<int>& tokens, int T, int L, float* mu) const;
  const Tables& positions(bool up, int T) const;
  void layer(const Layer& l, const Table& t, int zero, DBuf& x, int T, int L) const;
  void res(const Res& r, const float* e, const float* x, int B, int L, float* y) const;
  void block(const Block& b, const float* x, int B, int T, int L, const std::vector<float*>& y) const;  // y: a place for every sequence, or one for all
  void estimate(const float* x, const float* e, int B, int T, int L, float* v) const;
  const DBuf& times(int steps) const;  // [steps][stages][C]

  int V_ = 0, D_ = 0, H_ = 0, C_ = 0, h_ = 0, at_ = 0;                               // tokens; the encoder's width and heads; the U-Net's; a time's vectors [stages][at_]
  DBuf emb_;
  Conv1dLayer in1_, in2_, look1_, look2_, upc_, proj_;
  S3Norm e1_, e2_, after_;
  std::vector<Layer> enc_, up_;
  std::vector<float> sw_, sb_;                                                       // the speaker's linear
  std::vector<float> t1w_, t1b_, t2w_, t2b_, mix_;
  std::vector<Stage> net_;
  Conv1dLayer fc_, out_;
  S3Norm fn_;
  S3Low low_;
  size_t bytes_ = 0;
  mutable Tables lower_, upper_;
  mutable std::map<int, DBuf> times_;
};

class Hift {
 public:
  static constexpr int kFrame = 480;
  void load(const SafeTensors& st, const std::string& prefix = "mel2wav.");
  bool loaded() const { return post_.cout != 0; }
  size_t bytes() const { return bytes_; }
  size_t work(int frames) const;
  struct Given { const std::vector<float>*noise = nullptr, *phase = nullptr, *pitch = nullptr; };  // tests: a value a sample; the 9 harmonics' first angles; the pitch of the frames
  std::vector<float> run(const float* mel, int frames, uint64_t seed, const Given& g) const;       // planes [80][frames] -> 480 samples a frame
  S3Tap tap;

 private:
  struct Unit { DBuf a1, a2; Conv1dLayer c1, c2; };
  using Res = std::vector<Unit>;
  void res(const Res& r, const float* x, int T, float* y) const;
  std::vector<Conv1dLayer> f0_, down_, ups_;
  std::vector<Res> src_, rb_;
  Conv1dLayer pre_, post_, pitch_;
  std::vector<float> w_;
  float b_ = 0.f;
  DBuf win_, tab_, ends_;
  size_t bytes_ = 0;
};

class S3Tokenizer {
 public:
  void load(const SafeTensors& st, const std::string& prefix = "tokenizer.");
  bool loaded() const { return !blocks_.empty(); }
  size_t bytes() const { return bytes_; }
  std::vector<int> tokens(const std::vector<float>& wav16, int most) const;  // most: at most so many (0: all); sounds over 30 s in overlapping pieces, as officially
  S3Tap tap;

 private:
  struct Block { S3Norm n1, n2; Conv1dLayer qkv, out, f1, f2; DBuf mem; };
  std::vector<int> piece(const float* mel, int F) const;  // rows [F][mels]
  int D_ = 0, H_ = 0, M_ = 0, taps_ = 31;
  Conv1dLayer c1_, c2_, down_;
  std::vector<Block> blocks_;
  size_t bytes_ = 0;
};

class CamPlus {
 public:
  void load(const SafeTensors& st, const std::string& prefix = "speaker_encoder.");
  bool loaded() const { return !blocks_.empty(); }
  size_t bytes() const { return bytes_; }
  std::vector<float> embed(const std::vector<float>& wav16) const;
  S3Tap tap;

 private:
  struct Pre { DBuf w, b; int C = 0; };                                // a batch norm in front of a ReLU
  struct Dense { Pre n; Conv1dLayer in, local, c1, c2; };
  struct Group { std::vector<Dense> l; Pre n; Conv1dLayer out; };      // out: the transit behind them
  struct Two { Conv1dLayer c1, c2, sc; int stride = 1; };              // a residual block over (frequency, time)
  struct Loader;
  Conv1dLayer first_, last_, tdnn_;
  std::vector<Two> two_;
  std::vector<Group> blocks_;
  Pre out_;
  std::vector<float> dw_, dm_, ds_;                                    // the last linear, its norm's mean and factor
  int W_ = 0;
  size_t bytes_ = 0;
};

class S3Gen {
 public:
  static constexpr int kRate = 24000, kRate16 = 16000, kFrame = Hift::kFrame, kTokens = 6561;
  struct Voice { std::vector<int> tokens; std::vector<float> mel; std::vector<float> xvector; };  // prompt_token, prompt_feat [frames][80], embedding [192]
  static bool is_s3gen(const SafeTensors& st);
  // .safetensors or .pt; the flow's kind (10 steps with guidance, or mean flow: Turbo) read off the file. encoders: also what embed and speech_tokens need (half of the bytes).
  // blocks: weights / activations of the U-Net's 56 transformer blocks, where nearly all the time goes; nothing set: fp32 like all the rest, as the official code
  void load(const std::string& path, bool encoders = true, const StagePrec& blocks = {});
  bool mean_flow() const { return flow_.mean_flow(); }
  bool loaded() const { return flow_.loaded(); }
  bool encoders() const { return tok_.loaded(); }
  void unload() { *this = S3Gen(); }
  size_t bytes() const { return flow_.bytes() + hift_.bytes() + tok_.bytes() + cam_.bytes(); }
  size_t work(int tokens) const;                                                       // what sound() holds at most for so many tokens, the voice's among them
  Voice embed(const std::vector<float>& wav24) const;                                  // embed_ref: of the first 10 s
  std::vector<int> speech_tokens(const std::vector<float>& wav16, int most) const;     // the S3 tokenizer, as T3's prompt gets them; most 0: all
  struct Way {
    int steps = 0;                             // 0: the official 10, or 2 with a mean flow
    uint64_t seed = 0;                         // of the flow's noise (torch's CPU generator, as the official code draws it on a CPU) and the source's
    const std::vector<float>* noise = nullptr; // the flow's noise itself, planes [80][2 (the voice's tokens + tokens)]
    const std::vector<float>* mel = nullptr;   // tests: the vocoder gets these planes [80][frames]
    Hift::Given source;
  };
  std::vector<float> sound(const std::vector<int>& tokens, const Voice& v, const Way& w) const;  // 960 samples a token
  void set_tap(const S3Tap& t) { flow_.tap = hift_.tap = tok_.tap = cam_.tap = t; tap_ = t; }

 private:
  S3Flow flow_;
  Hift hift_;
  S3Tokenizer tok_;
  CamPlus cam_;
  S3Tap tap_;
};

class VoiceEncoder {
 public:
  static bool is_voice_encoder(const SafeTensors& st);
  void load(const std::string& path);
  bool loaded() const { return !l_.empty(); }
  void unload() { *this = VoiceEncoder(); }
  size_t bytes() const { return bytes_; }
  // embeds_from_wavs of one sound: silence at both ends off (20 dB), pieces of 160 frames every 77, each normed, their mean normed -> [256]
  std::vector<float> embed(const std::vector<float>& wav16) const;
  S3Tap tap;

 private:
  struct Lstm { Conv1dLayer in; DBuf w; };
  std::vector<Lstm> l_;
  std::vector<float> pw_, pb_;
  int H_ = 0, M_ = 0, E_ = 0;
  size_t bytes_ = 0;
};

}  // namespace korat
