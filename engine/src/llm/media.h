// Pictures and videos in a prompt: one way for every model that takes them. A request names files and the prompt has one placeholder token for each picture
// and time step of a video, as the model's chat template writes it; here the pixels are cut and scaled as the official processor does it (pictures.h), the prompt
// gets the rows it needs (token ids below 0, Model::soft_put) with the markers around them, and every token its position (M-RoPE). The encoders (tower.h)
// run only for what no earlier request has brought: rows are kept under a hash of the file, and the same picture has the same ids again, so the prefix cache
// knows a conversation with pictures as any other.
//
//   "media": [{"image": FILE, "w": W, "h": H}, {"video": FILE, "w": W, "h": H, "n": FRAMES}, ..]      in the order of the prompt
//     image: H x W pixels of 8-bit RGB, rows without gaps: upright (EXIF applied), what is transparent laid on white as the official code does with convert("RGB") or as
//            the caller likes; no scaling. video: FRAMES of them one behind the other, already sampled (below)
//     optional: "min_pixels", "max_pixels"
//   The prompt: what the official processor makes of the text, but ONE token where it repeats it:
//     Qwen3-VL,    picture <|vision_start|><|image_pad|><|vision_end|> (the template's), video for each two frames "<0.3 seconds><|vision_start|><|video_pad|><|vision_end|>"
//     Qwen3.5      (the mean time of the two, one decimal) in place of the template's one <|vision_start|><|video_pad|><|vision_end|>
//     Muse Glimmer picture <|image_start|><|patch|><|image_end|> (the template writes the middle one), video for each two frames "Time: 0.0s<|video|>" (the first one's time, one decimal), <|vid_frame_separator|>
//                  between them, <|vid_start|> in front and <|vid_end|> behind: here nothing is added around a video
//     Markers beside the placeholder that are missing are added; a prompt that has a token for every row already is taken as it is.
//   Sampling frames is the caller's: 2 a second (at least 4, at most 768: numpy.linspace(0, n - 1, k).round()). Pixels are counted over the whole video: many frames make small ones.
//   Muse Glimmer: 2 a second, an even number, at most 96 (1.5: 600), torch.linspace(0, n - 1, k).long(); a time step has at most 144 rows (1.5: 256) however long the video is.
#pragma once
#include <cstdint>
#include <deque>
#include <functional>
#include <map>
#include <memory>
#include <string>
#include <vector>
#include <nlohmann/json_fwd.hpp>
#include "llm/model.h"
#include "llm/pictures.h"
#include "llm/tower.h"

namespace korat::llm {

class Media {
 public:
  // null: the model takes none. Its configuration alone: the encoder of pictures is loaded with the first of them, all its blocks streamed, and goes again (`rest`), or it comes to stay (`come`)
  static std::unique_ptr<Media> open(const std::string& model, const std::string& config, const StagePrec& prec, const std::string& mmproj = "",
                                     const std::function<void(SafeTensors&)>& opened = {});

  // ... now, in front of the language model, whose K / V pool takes what VRAM is free; keep: bytes to leave (Tower::open)
  void come(size_t keep);

  struct Source;                    // a file of a request
  struct Span {                     // rows of a prompt that come from an encoder
    int at = 0, n = 0, id = 0;      // its first token, their number, the first one's id
    int gh = 0, gw = 0;             // a picture's grid
    int kind = 1;                   // 1 picture, 2 video
    int source = 0, cut = 0, tile = 0;  // of what: file, picture or time step in it
    int marks = 0;                  // tokens that stand among them (Mistral: at each line's end)
  };
  struct Prompt {
    std::vector<int> ids;
    std::vector<int> pos;           // [tokens][3] (time, row, column); empty: 0, 1, 2 ..
    int delta = 0;                  // a token behind the prompt: its number in the sequence plus this
    std::vector<int> at;            // where the tokens that were sent begin in ids; one more: the end
    std::vector<Span> spans;
    std::vector<std::shared_ptr<Source>> sources;
  };
  // Reads the files and lays out the prompt for `tokens`; nothing runs yet. Throws what is wrong
  Prompt place(Model& m, const std::vector<int>& tokens, const nlohmann::json& list);
  // An encoder that was put off (see `open`) goes again when no picture came for a while: called between passes
  void rest();
  // Before a pass of the encoder: so many bytes to work in, lent by whom needs them least just then (main.cpp: the language model's layers go to RAM); after it: they may come back
  std::function<void(size_t bytes)> lend;
  std::function<void()> give_back;
  // One pass of an encoder for rows of p from token `from` on that are not there; false: nothing was missing
  bool encode(Model& m, Prompt& p, int from);
  // the rows of the least recently used pictures go, but for those `used` says are wanted
  void trim(Model& m, const std::function<bool(int id)>& used);
  // how many rows each file of a list gives, from its sizes alone (no file needed: "w", "h", "n")
  std::vector<int> count(const nlohmann::json& list) const;
  std::string desc() const;

  double cut_ms = 0;  // what cutting and scaling took on the CPU so far
  Tower* tower() { return tower_.get(); }

 private:
  struct Known { int id = 0, n = 0; };
  Known known(Model& m, const std::vector<uint64_t>& key, int n, bool two, int stands = -1);
  void positions(const Model& m, Prompt& p) const;
  PictureWish wish(const nlohmann::json& j) const;

  void seeds();
  void need_tower();                                     // loads it if it was put off

  std::unique_ptr<Tower> tower_;
  std::function<std::unique_ptr<Tower>(bool later, size_t keep)> again_;
  bool stays_ = false;
  double used_ = 0;                                      // when it last encoded, in seconds
  PictureRules rules_;
  int image_ = -1, video_ = -1;                          // the placeholders
  int open_ = -1, close_ = -1;                           // the markers around a picture
  int line_end_ = -1, last_end_ = -1;                    // Mistral: behind each line of a picture's rows, behind its last
  bool bare_films_ = false;                              // none around a video's time steps (Muse Glimmer)
  std::map<std::vector<uint64_t>, Known> known_;
  std::deque<int> recent_;                               // ids with rows, the last used behind
  uint64_t seed_[2];
};

// A NemoChonk: 1; 2 where its experts are more than the VRAM that is free: its encoder of pictures is then put off (Media::open), its passes are long (main.cpp)
int chonk_kind(const std::string& model, const std::string& config);

// The VRAM the encoders of `model` have to leave: what the language model's weights, one sequence of K / V and the activations will want in the formats of `o`, so that its
// layers stay resident and the encoder's blocks are what is read from RAM where both do not fit. gb: the encoder's share by hand (below 0: that rule)


// (prompt.json: ids, positions, spans), the residual behind each layer of the first pass and the logits of every row, for the comparison with the official class
int media_run(Model& m, Media& g, const std::string& plan, const std::string& dir);

}  // namespace korat::llm
