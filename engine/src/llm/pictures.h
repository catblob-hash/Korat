// Pictures as the official processors of the models that see make them (transformers' image and video processors, torchvision's resize on 8-bit RGB: bit for bit what
// they put into pixel_values). Host code. The rules of a model's sizes come from its processor's file next to the weights where there is one.
#pragma once
#include <cstdint>
#include <string>
#include <vector>
#include "llm/tower.h"

namespace korat::llm {

// torchvision's resize(BICUBIC, antialias=True) of 8-bit RGB on the CPU: a = -0.5, wider taps where it shrinks, columns before rows with 8 bits between them, weights
// of 16 bits whose scale the largest one decides (PIL's are 22 bits wide; one value in some hundreds differs by 1). lanczos: 3 lobes in place of the cubic
std::vector<uint8_t> resize_torch(const uint8_t* rgb, int W, int H, int w, int h, bool lanczos = false);

struct PictureRules {
  TowerConfig::Kind kind = TowerConfig::Qwen;
  int patch = 16, merge = 2, steps = 1;
  int64_t least = 65536, most = 16777216;       // pixels of a picture ...
  int64_t vleast = 4096, vmost = 25165824;      // ... of a whole video
  // the encoders of tower_more.cpp: Smart as Qwen; Longest: at most `longest` pixels a side, whole blocks up (Pixtral); Cells: the grid of whole blocks nearest in shape, of at most `cells`
  // (a video's step: `vcells`, blocks of `pool` as many patches a side) (Muse)
  enum Fit { Smart, Longest, Cells } fit = Smart;
  int cells = 4096, vcells = 144, pool = 1;
  bool cv = false;                              // Longest: a shrunk side to the nearest, pixels by OpenCV's cubic (mistral-common)
  int longest = 1540;
  float mean[3] = {0.5f, 0.5f, 0.5f}, std[3] = {0.5f, 0.5f, 0.5f};
};
PictureRules picture_rules(const std::string& model_dir, const TowerConfig& c);

// What a request may ask of a picture: 0: the model's own
struct PictureWish {
  int64_t least = 0, most = 0;                  // pixels
};

// A picture (or a frame, or two frames that share their patches) as the encoder takes it
struct Tile { std::vector<float> px; int h = 0, w = 0, frames = 1; };
struct Cut {                                    // a picture
  std::vector<Tile> tiles;
};
// n frames [n][H][W][3] of 8 bits; video: the sizes of a video's frames. Pictures (n 1, video false): one Cut. Videos: a Cut a time step (two frames)
// Throws where the official processor refuses (a side more than 200 times the other ..)
// only: that Cut alone (a video of minutes is gigabytes of values)
std::vector<Cut> cut_pictures(const PictureRules& r, const PictureWish& w, const uint8_t* rgb, int n, int H, int W, bool video, int only = -1);
// ... only their sizes: tiles without pixels
std::vector<Cut> cut_sizes(const PictureRules& r, const PictureWish& w, int n, int H, int W, bool video);

}  // namespace korat::llm
