// Fish Audio Drama 3: a Qwen3.5-35B-A3B whose sequence holds audio frames among its tokens, and an audio decoder of 13 more layers over the same sequence.
//   A row is a token, or a frame of ten codes. The language model draws the first code of the next frame (or the end, or a line's end); 4 layers of the decoder take that
//   code in, 9 more write codes 1 .. 9, each reading the code before. All of them attend to the whole sequence with K / V of their own, in the pages of the model's.
//   So a prompt's rows go through the decoder too, with the row behind each of them as what it would have written.
// Here: what a caller hands over (Model::forward_frames, drama.cpp) and the loop that speaks texts side by side (Speaker, drama_say.cpp).
#pragma once
#include <cstdint>
#include <functional>
#include <memory>
#include <random>
#include <string>
#include <vector>
#include "arch/drama.h"
#include "llm/model.h"

namespace korat::llm {

bool is_drama(const std::string& path);  // a folder or a file whose configuration says so
// A file in another form than the makers' as if it had theirs (drama_files.cpp); nothing happens to any other. with: the second file of llama.cpp's pair
void drama_forms(SafeTensors& st, const std::string& with, const std::string& config_path);
void drama_loras(SafeTensors& st, const std::vector<LoraSpec>& loras);  // (behind drama_forms)
bool drama_pair(const SafeTensors& st);  // the first one of such a pair

constexpr int kBooks = 10, kRow = 1 + kBooks;  // a row: a token and a frame's codes; a text token's codes are not read

// How the tokens of a request are drawn. The makers have three ways (their repository, the servers they recommend, "reference sampling")
struct DrawWay {
  float temperature = 1.f, top_p = 0.9f;
  int top_k = 0;         // of the first code; 0: all
  int code_top_k = 30;   // of the other codes at most; 0: top_k alone says
  float epsilon = 0.f;   // first code: less likely ones than this do not come
  enum Kind {
    Omni,       // SGLang-Omni, vLLM-Omni: the token that crosses top_p stays for the first code and goes for the others
    Fish,       // fish-speech: it goes for all
    Reference,  // Fish Audio's own: as Fish, codes the codec knows alone, and a first code that repeats becomes the most likely one
    ReferenceRas,  // ... becomes a second draw
  } kind = Omni;
  void draws(kern::DrawF& main, kern::DrawF& again, kern::DrawF& code, bool lines) const;
  bool any() const { return kind >= Reference; }  // the end repeats too
};

struct FrameItem {
  int slot = 0;
  std::vector<int> rows;             // [n][kRow], appended to the sequence
  std::vector<int> next;             // [kRow] what stands behind them; empty: drawn
  const DrawWay* way = nullptr;
  bool lines = false;                // a line's end may come
  int window[kern::kWindow] = {};    // the last tokens before the next one, their columns (Model::frame_column)
  float u[2 + kBooks] = {};          // numbers in [0, 1)
};

// ---------------- speaking ----------------
// A piece of a prompt: tokens, or the frames [from, to) of a recording or of an earlier take of the same speech
struct Part {
  std::vector<int> tokens;
  std::shared_ptr<const std::vector<int>> codes;  // [T][kBooks]
  int take = -1;
  int from = 0, to = -1;                          // -1: to the end
  bool keep = false;                              // others begin like this up to here: the sequence's state is kept
};
struct Take {
  std::vector<Part> prompt;
  int most = 2048;                                // frames
  int lines = 0;                                  // the sound comes in so many lines, a mark between two; 0: no marks
};
struct Speech {
  std::vector<Take> takes;                        // one behind the other: a take's prompt may name those before it
  DrawWay way;
  uint64_t seed = 0;
};
struct Said {
  std::vector<int> codes;                         // [T][kBooks]
  std::vector<int> ends;                          // frames in front of each mark between two lines
  bool cut = false;                               // `most` frames without an end
  int frames() const { return (int)(codes.size() / kBooks); }
};

// Any number of speeches, up to `side` of them side by side. A frame of all that speak is a pass; prompts that join go through beside it. A take that begins with
// what its sequence holds already goes on there; otherwise from the longest saved beginning
class Speaker {
 public:
  explicit Speaker(Model& m) : m_(m) {}
  // more: behind every frame and at a take's end (codes null); false: all of it stops
  using More = std::function<bool(int speech, int take, const int* codes)>;
  std::vector<std::vector<Said>> run(const std::vector<Speech>& q, int side, const More& more);
  struct Stats { int rows = 0, kept = 0, frames = 0, passes = 0; double prompt_ms = 0, frames_ms = 0; } stats;  // rows of prompts read, taken from saved states

 private:
  struct Live;
  void begin(Live& a, const std::vector<Speech>& q, const std::vector<Said>& said);
  Model& m_;
};

}  // namespace korat::llm
