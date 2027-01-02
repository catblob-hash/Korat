// The DiT of ACE-Music V1 Flash and its two text encoders: music tokens (25 a second, one a frame), a description and lyrics to the decoder's latents of 128 values a frame.
// A pass is one sequence that sees all of itself (models/ace_flash_tower.h):
//   [description | lyrics | a learned row "no reference voice" | the time | the frames]
// with rows of 2048: the text encoders' last states through a linear each, the time's 256 cosines and sines through two, and a frame's
//   proj_in [target_proj(x_t) | src_proj(silence) | mask_embed | time_embed(every fifth frame its number)] + token_proj(token_embed(token)).

// other without anything between them are one.
#pragma once
#include <map>
#include <memory>
#include <string>
#include <vector>
#include "models/ace_flash_tower.h"
#include "models/host_rows.h"

namespace korat {

constexpr int kFlashLatent = 128;  // values of a frame

class AceFlashDit {
 public:
  static bool is(const SafeTensors& st);   // the makers' dit/weights.safetensors, or ComfyUI's one file with everything
  // reserve: device bytes to leave free; layers that do not fit are streamed from RAM; rows: of the passes ahead
  void load(const std::string& path, const WConv& conv, size_t reserve, int rows);
  void unload();
  bool loaded() const { return dit_.loaded(); }
  void load_text(const std::string& path, const WConv& conv, size_t reserve);
  void unload_text();
  bool text_loaded() const { return prompt_.tower.loaded(); }
  void set_act(WT a) { dit_.set_act(a); }
  void set_text_act(WT a) { prompt_.tower.set_act(a); lyrics_.tower.set_act(a); }
  FlashTower& tower() { return dit_; }
  FlashTower& prompt_tower() { return prompt_.tower; }
  FlashTower& lyrics_tower() { return lyrics_.tower; }
  size_t bytes() const { return dit_.bytes() + small_; }
  size_t text_bytes() const { return prompt_.tower.bytes() + lyrics_.tower.bytes(); }
  const std::string& path() const { return path_; }
  const WConv& conv() const { return conv_; }
  const WConv& text_conv() const { return tconv_; }
  static size_t work_bytes(int rows) { return FlashTower::work_bytes(2048, 6144, rows); }

  // Rows in front of the frames, [rows][2048] fp32: both texts through their encoders (load_text), then the learned row. On the host: the encoders go, a song keeps them
  std::vector<float> condition(const std::vector<int>& prompt, const std::vector<int>& lyrics);
  // What of the frames' rows does not change with x_t: codes[i], one a frame; rows - n more frames at the end that are not to be made (a whole song of odd length has one): the
  // last token again, the mask's other row
  struct Window {
    DBuf front, frames;                    // [text][2048], [rows][2048] fp32
    int text = 0, rows = 0;
  };
  Window window(const std::vector<float>& condition, const int* codes, int n, int rows);
  // One evaluation: x [rows][128] -> the velocity (noise - sound) [rows][128]
  void forward(const Window& w, const float* x, float t, float* v);
  const float* silence(int frame) const { return &silence_[(size_t)(frame % (int)(silence_.size() / kFlashLatent)) * kFlashLatent]; }

 private:
  struct Text {
    FlashTower tower;
    HostTable table;
    DBuf norm;
    explicit Text(const char* what) : tower(what) {}
  };
  std::vector<float> encode(Text& t, const std::vector<int>& ids);
  const DBuf& time_row(float t);
  void frames_base(int rows);
  std::shared_ptr<SafeTensors> st_, tst_;
  std::string path_, P_;                   // P_: in front of the DiT's names
  bool comfy_ = false;
  WConv conv_, tconv_;
  Text prompt_{"Flash description encoder"}, lyrics_{"Flash lyrics encoder"};
  FlashTower dit_{"Flash DiT"};
  std::vector<float> prompt_w_, prompt_b_, lyric_w_, lyric_b_, voice_;  // the projections of the texts, the learned row
  std::vector<float> silence_, marks_;     // [10000][128]; mask_embed [2][2048], then time_embed [4096][2048]
  Linear t1_, t2_;
  std::map<float, DBuf> times_;
  DBuf in_, in_b_, src_, src_b_, wide_, tok_, tok_w_;  // [2048][128] fp32 of x_t and of the silence with their biases; the rest of proj_in [2048][4096]; the tokens' table [32768][512], [2048][512]
  DBuf norm_, out_, out_b_;                // the last norm; flow_head proj_out [128][2048]
  DBuf base_, base1_;                      // [base_n_][2048]: silence, marks and mask 1 (frames to make); [1][2048]: what mask 0 has besides
  int base_n_ = 0, tokens_ = 0;
  size_t small_ = 0;
};

}  // namespace korat
