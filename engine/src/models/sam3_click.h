// SAM 2's way to one object, as SAM 3 keeps it for clicks and for the video tracker: a prompt encoder (points, a box, an earlier mask) and a mask
// decoder, two layers in which a handful of tokens and the picture's rows attend to each other, then four masks at 4 times the grid with their
// predicted overlaps and a score that the object is there at all. Tokens and picture rows are fp32, the linears bf16; what works on single rows
// (prompt, scores) runs on the host in fp32.
#pragma once
#include <string>
#include <vector>
#include "models/sam3_parts.h"

namespace korat::sam3 {

// Two layers in which a handful of tokens and the picture's rows attend to each other, and what the tokens take from it at the end
struct TwoWay {
  static constexpr int D = 256, kHeads = 8;
  void load(const SafeTensors& st, const std::string& name);  // `name`: in front of `layers.`
  size_t bytes() const;
  // keys: the picture's rows [M][D], fp32, written over; tok [T][D] the tokens, pos [M][D] the places. -> x [T][D] fp32: what became of the tokens; ky: the rows, bf16
  void run(const DBuf& keys, int M, const DBuf& tok, int T, const DBuf& pos, DBuf& x, DBuf& ky) const;

 private:
  struct Layer { Norm n1, n2, n3, n4; Linear qkv, o1, q, kq, v, o2, up, down, kv_k, kv_v, o3; };
  Layer l_[2];
  Linear fq_, fk_, fv_, fo_;
  Norm fn_;
};
// The rows of the two-way transformer at 4 times the grid with the pyramid's two finer levels added on the way: what the masks are products with. [4 g][4 g][32]
struct MaskPixels {
  void load(const SafeTensors& st, const std::string& decoder);
  size_t bytes() const { return s0.bytes() + s1.bytes() + up1.bytes() + up2.bytes(); }
  Map fine(int level, const Map& f) const;  // the pyramid's level as run() reads it: 32 and 64 channels
  Map run(const DBuf& ky, int grid, const Map& f0, const Map& f1) const;
  // maps [px][ld] fp32: products with weights of 32 values each, bf16 [ld at most]
  DBuf maps(const Map& u, const std::vector<std::vector<float>>& w, int ld) const;
  Linear s0, s1, up1, up2;
  Norm un;
};
// sines of a place in 0 .. 1 by the random matrix `gauss` [2][128], [256]
void place_sines(const std::vector<float>& gauss, float x, float y, float* o);
DBuf place_grid(const std::vector<float>& gauss, int grid);  // ... of the centres of a grid's cells, fp32 [grid^2][256]

struct ClickHead {
  static constexpr int D = 256, kHeads = 8, kMasks = 4;  // mask 0 for prompts that leave no doubt, 1 .. 3 where they do
  // names of the prompt encoder and the mask decoder without what follows
  // sigmoid: the head of the overlaps ends in one (SAM 3; SAM 3.1's says them as they are)
  void load(const SafeTensors& st, const std::string& prompt, const std::string& decoder, int grid, int size, bool sigmoid = true);
  bool loaded() const { return !tok_.empty(); }
  size_t bytes() const;
  // the pyramid's two finer levels as the decoder reads them: 32 and 64 channels
  Map fine(int level, const Map& f) const { return px_.fine(level, f); }

  struct Point { float x = 0, y = 0; int label = 1; };    // pixels of the model's picture; 0: not here, 1: here, 2 / 3: a box's corners, -1: none (the tracker without a prompt)
  struct Out {
    DBuf masks;                                           // logits, fp32 [16 grid^2][ld], columns 0 .. 3
    int ld = 0;
    float iou[kMasks] = {}, object = 0;                   // the predicted overlaps, about 0 .. 1; the object's score, a logit
    std::vector<float> token[kMasks];                     // [256]: what the tracker keeps of the object
  };
  // f: rows [grid^2][256] bf16 and `plus` [256] fp32 (null: nothing) added to them; s0, s1 from fine(). mask: an earlier result's logits
  // [16 grid^2] at the masks' size, or null
  Out run(const bf16_t* f, const float* plus, const Map& s0, const Map& s1, const std::vector<Point>& points, const float* mask) const;
  // ... with f in fp32, [grid^2][256] (the tracker's, conditioned on the memories)
  Out run(const float* f, const Map& s0, const Map& s1, const std::vector<Point>& points, const float* mask) const;
  // the single mask: 0, or the best of the others where its edge is not stable. Returns the column
  int single(const Out& o) const;
  std::vector<float> logits(const Out& o, int c, int n = 1) const;  // columns c .., [n][16 grid^2]

 private:
  Out decode(DBuf keys, const Map& s0, const Map& s1, const std::vector<Point>& points, const float* mask) const;

  int grid_ = 0, size_ = 0;
  bool sigmoid_ = true;
  std::vector<float> gauss_, tok_, label_, none_, no_mask_;
  HostLinear m1_, m2_;                                    // the earlier mask's two small convolutions
  std::vector<float> mn_[4];
  Linear m3_;
  TwoWay two_;
  MaskPixels px_;
  HostMlp hyper_[kMasks], iou_, object_;
  DBuf pos_, no_mask_dev_;
};

// the regions of a map's pixels above 0 (front) or not, corners touching, that have at most `most` pixels get the value `to`
void small_regions(float* map, int H, int W, bool front, int most, float to);

}  // namespace korat::sam3
