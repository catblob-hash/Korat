// The picture half of OpenCLIP's ViT-H/14 (XLM-RoBERTa's partner, 1280 wide, 16 heads of 80, 32 blocks), whose rows Wan's image-to-video transformers read:
// a class row and 16 x 16 patches of 14 pixels with learned positions, a LayerNorm in front, pre-norm blocks (models/vit.h) with the erf GELU. What Wan
// takes are the rows before the last block. Files: Wan's own (`visual.`, alone or with the text half), transformers' CLIPVisionModel, ComfyUI's.
#pragma once
#include <functional>
#include <memory>
#include <string>
#include <vector>
#include "models/vit.h"

namespace korat {

class ClipVision {
 public:
  static constexpr int kSize = 224;
  static bool is_clip_vision(const SafeTensors& st);
  void load(const std::string& path, const StagePrec& prec, size_t reserve);
  void unload();
  bool loaded() const { return !path_.empty(); }
  const std::string& path() const { return path_; }
  const StagePrec& prec() const { return prec_; }
  int rows() const { return grid_.n * grid_.n + 1; }  // 257
  int dim() const { return vit_.dim(); }
  size_t bytes() const { return vit_.bytes(); }
  std::string mode_desc() const { return vit_.mode_desc(); }

  // 8-bit RGB of any size -> [rows()][dim()], the rows before the last block. The picture is squeezed to 224 x 224 whatever its shape, as Wan's code does
  // (torch's bicubic without antialiasing); show: tests, the token rows before and after the blocks
  using Show = std::function<void(const char*, const std::vector<float>&)>;
  std::vector<float> encode(const uint8_t* rgb, int W, int H, const Show& show = {});

 private:
  Vit vit_;
  VitPatch patch_;
  VitGrid grid_;
  Norm32 pre_;
  StagePrec prec_;
  std::string path_;
};

}  // namespace korat
