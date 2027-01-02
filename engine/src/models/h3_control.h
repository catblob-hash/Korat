

// given for them; before(that) + the sequence; then one block of it behind every block of the transformer that it is attached to, whose output goes through `after` and is added to the
// transformer's rows, times a strength. The sound's rows get nothing.
// Given: 49 values a latent cell, the control video's latent [24], what is visible of the source video [1] and the source with holes [24] (24: the control video alone); 2 x 2 cells a row.
// Files: ComfyUI's (stacked qkv, bf16 or int8 convrot, AdaLN on the time curve of "pruned" models) and alibaba-pai's own (diffusers' names, full AdaLN).
#pragma once
#include <map>
#include <memory>
#include <string>
#include <vector>
#include "models/h3_dit.h"

namespace korat {

class H3Control {
 public:
  static bool is(const SafeTensors& st);
  // `base`: the transformer it goes with (loaded). reserve: VRAM the passes take beside both models' weights
  void load(const std::string& path, const WConv& conv, size_t reserve, const H3DiT& base);
  void unload();
  bool loaded() const { return loaded_; }
  const std::string& path() const { return path_; }
  const WConv& conv() const { return conv_; }
  int in_dim() const { return in_; }                    // values a latent cell
  bool masks() const { return in_ == 49; }
  bool grey_holes() const { return grey_; }             // the source's holes: mid grey (2.0) or black
  bool with_sound() const { return false; }
  int count() const { return (int)blocks_.size(); }
  int place(int k) const { return places_[k]; }         // the transformer's block it comes behind
  const H3Ada& ada() const { return ada_; }
  size_t bytes() const { return bytes_; }
  size_t slot_bytes() const { return stack_.slot_bytes(); }
  datapath::WeightStream& weights() { return stack_.ws(); }
  static size_t load_bytes(const std::string& path, const WConv& conv);  // of a block at most

  // ---- H3DiT's passes ----
  struct Rows { int r0, n, made; };  // packed rows of video or pictures; made: place of the first among the rows that are made, -1: given ones
  DBuf begin(const DBuf& x, int M, const std::vector<Rows>& pictures, const float* rows) const;
  // block k on the stream c, and strength x after(c) onto the rows `to` (first, number) of x
  void step(int k, DBuf& c, DBuf& x, int M, const std::vector<H3DiT::Mod>& mods, const std::vector<std::pair<int, int>>& to, const float* cs, WT act, bool attn8, H3DiT::Work& w,
            float strength);
  // full files: the blocks' raw modulation, dst[t][l * ADA ..], from the transformer's time embedding x [nt][E]
  void project(const DBuf& x, int E, int nt, std::vector<std::vector<float>>& dst) const;

 private:
  bool loaded_ = false, grey_ = false, full_ = false;
  std::string path_;
  WConv conv_;
  std::shared_ptr<SafeTensors> st_;
  int in_ = 0;
  std::vector<int> places_;
  DBuf in_w_, in_b_;
  Linear before_;
  std::vector<Linear> after_;
  std::vector<H3DiT::Block> blocks_;
  H3Ada ada_;
  size_t bytes_ = 0;
  datapath::UnitStack stack_{"H3 control"};
};

// dst[t][off ..] = x[t] W^T + b of a file's AdaLN projection `name` [N, E]; own: its name to the LoRAs
void h3_project(const SafeTensors& st, const std::string& name, int N, const DBuf& x, int E, int nt, std::vector<std::vector<float>>& dst, size_t off, const H3Loras* loras, const std::string& own);

}  // namespace korat
