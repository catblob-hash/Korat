// The tiny decoders of madebyollin's TAEHV (MIT; ComfyUI's vae_approx folder), for a look at a video while it is sampled: taeh3 for MiniMax H3's latents, taeltx2_3 for LTX-2.5's. One latent

// the last patches are the file's.
#pragma once
#include <string>
#include <vector>
#include "models/layers.h"

namespace korat {

class H3Tiny {
 public:
  void load(const std::string& path);
  bool loaded() const { return !path_.empty(); }
  const std::string& path() const { return path_; }
  int channels() const { return in_.cin; }     // of a latent
  int scale() const { return 4 * patch_; }     // pixels of a look a latent's cell: half the video's
  // z [h w][channels] normalised -> RGB8 [scale h][scale w][3]
  std::vector<uint8_t> frame(const std::vector<float>& z, int h, int w) const;

 private:
  struct Level { Conv mem[3][3], grow, out; int times = 1; };  // three blocks that see the frame before, a doubling, frames out of one, a convolution
  std::string path_;
  Conv in_, last_;
  Level l_[3];
  int patch_ = 2;
};

}  // namespace korat
