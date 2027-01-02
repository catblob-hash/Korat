// Qwen3-TTS (12.5 frames a second; 0.6B and 1.7B): text -> frames of 16 codes. The talker, a Qwen3, reads rows that are sums: a text
// token's row (through a small MLP) and the rows of the codes of the frame before; it draws a frame's first code, and the code
// predictor (models/depth_loop.h) the other fifteen. A frame of all sequences - that draw, the loop, the next rows, the talker's
// step - is one launch. The sound sides are models/qwen_tts_codec.h.
#pragma once
#include <functional>
#include <map>
#include <string>
#include <vector>
#include "models/depth_loop.h"
#include "models/host_rows.h"
#include "models/plain_net.h"
#include "models/qwen_tts_codec.h"
#include "models/speech_lora.h"

namespace korat {

class QwenTts {
 public:
  enum class Kind { Base, CustomVoice, VoiceDesign };
  struct Ids {  // of config.json
    int im_start = 151644, tts_pad = 151671, tts_bos = 151672, tts_eos = 151673;
    int pad = 2148, bos = 2149, eos = 2150, think = 2154, nothink = 2155, think_bos = 2156, think_eos = 2157;
  };
  struct Request {
    std::vector<int> text;      // "<|im_start|>assistant\n", then the words, nothing behind them
    std::vector<int> instruct;  // "<|im_start|>user\n..<|im_end|>\n": how it is to be spoken, what the voice is like; may be empty
    std::vector<int> words;     // of the voice's recording (with its codes: in context); may be empty
    int language = -1;          // the id of the codec's vocabulary; -1: left to the model
    int speaker = -1;           // a named voice's id; -1: none
    std::vector<std::pair<int, float>> mix;  // named voices put together: ids and how much of each; instead of `speaker`
    const QwenTtsVoice* voice = nullptr;  // a recording's; Base
    bool text_first = true;     // all of the text ahead of the sound, or a token a frame (as a voice clone is made officially)
    kern::DrawP first, rest;    // how code 0 and the others are drawn (`extra` is the model's)
    int max_frames = 8192;
    uint64_t seed = 0;
  };
  using Frame = std::function<bool(int k, const int* codes)>;  // a frame of request k; false: it is to stop

  static bool is_talker(const SafeTensors& st);
  void load(const std::string& path, const StagePrec& prec, const std::vector<LoraSpec>& loras = {}, const std::string& beside = "");  // the config.json beside it; of a GGUF file its metadata.
                                                                                                     // beside: the second file of llama.cpp's pair
  void unload() { *this = QwenTts(); }
  bool loaded() const { return talker_.loaded(); }
  size_t bytes() const;
  int width() const { return talker_.cfg().H; }
  const Ids& ids() const { return ids_; }
  std::string desc() const { return desc_; }

  // all requests, up to `side` of them side by side; `more` is called for every frame as it comes, frames of a request in order
  // over: request k has ended
  void generate(const std::vector<Request>& q, int side, const Frame& more, const std::function<void(int k)>& over = {});
  struct Stats { int prompt = 0, frames = 0, launches = 0; double prompt_ms = 0, frames_ms = 0; } stats;

  // tests: the prompt's rows [n][H] and the text rows of the frames after it; tap: "state" the talker's last rows [n][H] a frame, "logits" the
  // rows [n][outputs] of every code in turn, "numbers" what they are drawn with [n][16]
  std::vector<float> prompt(const Request& q, std::vector<float>* later) const;
  std::function<void(const char*, const float*, size_t)> tap;

 private:
  std::vector<float> text_rows(const std::vector<int>& ids) const;  // [n][H]
  void code_row(int table, int code, float* to) const;              // added

  Ids ids_;
  PlainNet talker_;
  DepthLoop loop_;
  CodeTables tables_;                      // the talker's rows of all 16 codes, code 0's (and the codec's special tokens) first
  std::vector<std::vector<uint16_t>> host_;  // the same on the host, for prompts
  Linear head_, fc1_, fc2_;                  // (no fc1_: the text's table has its rows through the projection already)
  std::shared_ptr<const SafeTensors> st_;  // the text's table stays in the file
  HostTable text_;
  int books_ = 16, V0_ = 2048;
  std::string desc_;
};

}  // namespace korat
