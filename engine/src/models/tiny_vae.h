// The tiny autoencoder of FLUX.1's latents (madebyollin/taef1; diffusers' AutoencoderTiny): 3 x 3 convolutions of 64 channels with ReLUs, three halvings and three doublings. Latents are the
// scaled and shifted ones, (z - 0.1159) 0.3611. Files: diffusers' one with both halves, or the pair taef1_encoder / taef1_decoder (ComfyUI's vae_approx; name either).
#pragma once
#include <string>
#include <vector>
#include "models/bands.h"
#include "models/layers.h"

namespace korat {

class TinyVae {
 public:
  static bool is(const SafeTensors& st);
  void load(const std::string& path);
  void unload() { path_.clear(); enc_.clear(); dec_.clear(); half_ = Conv(); }
  bool loaded() const { return !path_.empty(); }
  const std::string& path() const { return path_; }
  int zc() const { return zc_; }
  size_t bytes() const;
  FMap encode(FMap x);                                    // [H][W][32], 3 channels in -1 .. 1 -> [H / 8][W / 8][32], zc channels
  FMap decode(const std::vector<float>& z, int h, int w);  // [h w][zc] -> [8 h][8 w][32], 3 channels in -1 .. 1

 private:
  struct Block { Conv c[3]; };
  struct Step { bool block = false, relu = false, up = false; int stride = 1; Conv c; Block b; };
  static FMap run(const std::vector<Step>& steps, FMap x);
  std::string path_;
  int zc_ = 16;
  Conv half_;  // (x + 1) / 2
  std::vector<Step> enc_, dec_;
};

}  // namespace korat
