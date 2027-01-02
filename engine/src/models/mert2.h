// MERT-v2-FullSong (M-A-P), 24 kHz mono -> 1024 numbers 25 times a second: log-mel rows, three stages of ConvNeXt layers with a response norm that bring 100 frames
// a second down to 25, and 24 Conformer blocks. It hears for SheetSage2 (sheetsage.h: a mix of all its states) and for the tokenizers people made that read a
// recording's YuE2 codes (yue2_ears.h: the state behind one block). No streaming: 1.3 GB whole.
#pragma once
#include <functional>
#include <memory>
#include <string>
#include <vector>
#include "models/codec1d.h"
#include "models/layers.h"
#include "models/vit.h"

namespace korat {

// Makes the tensors of a MERT-v2 (and of a SheetSage2) known under the names of the published SheetSage2 snapshot ("encoder.layers.0 ..", "decoder.layers.0 .."),
// from its own file (no "encoder."), or a GGUF's ("enc.blk.0 ..", "dec.blk.0 .."). false: no MERT-v2 in it
bool mert2_names(SafeTensors& st);

class Mert2 {
 public:
  static constexpr int kRate = 24000, kHop = 240, kMels = 128, kDim = 1024, kRowsPerSecond = 25;
  // st: with mert2_names' names. reserve: device bytes to leave free
  void load(std::shared_ptr<SafeTensors> st, const StagePrec& prec, size_t reserve);
  void unload();
  bool loaded() const { return !blocks_.empty(); }
  int layers() const { return (int)blocks_.size(); }
  size_t bytes() const;
  std::string mode_desc() const;
  static int rows(int64_t samples) { return (int)(samples / kHop / 4); }

  // n samples (at least 1025; what fills no row at the end is dropped) -> x [rows][ld] fp32 behind the blocks [0, upto). `state`: after the convolutions (0) and each block (1 ..)
  const float* run(const float* pcm, int64_t n, int upto, const std::function<void(int, const float*)>& state = {});
  int64_t ld() const { return kDim + 32; }
  void release();                      // the working memory
  std::function<void(const char*, int, int, const std::vector<float>&)> tap;  // stages' rows (tests)

 private:
  struct Next { DBuf dw, db, nw, nb, gw, gb; Conv1dLayer up, down; };
  struct Stage { DBuf nw, nb; Conv1dLayer conv; std::vector<Next> layers; int width = 0; };
  struct Block {
    Linear up1, down1, glu, point, up2, down2;
    DBuf n1w, n1b, ncw, ncb, n2w, n2b, now, nob, dw, lw, lb;
  };
  DBuf mel(const float* pcm, int64_t n) const;
  void feed_forward(const Linear& up, const Linear& down, float* x, int M);
  void see(const std::string& name, const void* p, int kind, int M, int N, int64_t ld) const;

  StagePrec prec_;
  DBuf window_, bank_, mean_, std_;    // of the log-mel rows
  std::vector<Stage> stages_;
  std::vector<Block> blocks_;
  Vit attn_;                           // the blocks' attention with the norm in front of it
  DBuf half_, one1_;
  struct Work { QAct qa, qh; DBuf x, y, h, g, z; Vit::Work v; } w_;
};

}  // namespace korat
