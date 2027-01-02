// Steppe for MiniMax H3's video latents (TensorForger/Steppe-H3-Video; the code MIT, the weights under MiniMax H3's community licence): twice the height and width, twice the frame
// rate, or both, straight for the video VAE: no prompt, no second pass of the model that made the video. Four steps (distilled) or some thirty (flow).

//   attention in windows of 8 x 8 places turned by row and column in place of biases, the moved windows without a mask; a gated mixture of three frames, both ways; in every fourth block
//   attention of a window's places in all frames, turned by frame, row and column; the latent's frames lie at the times of H3's own (5 + 17 n pictures are 2 + 5 n of them)
// Latents as the DiT has them (normalised), 24 channels. The source encoder's answer does not change from step to step: made once where there is room for it, else anew in every step.
// A clip whose tokens do not fit (8 GB: 15 s of 2K at twice the frame rate) keeps them in RAM and goes through each block in bands of rows, all frames of a band at a time (the makers' "tiled"): the
// same bytes.
#pragma once
#include <memory>
#include "models/steppe.h"

namespace korat {

class SteppeFilm : public Steppe {
 public:
  static bool is(const SafeTensors& st);
  void load(const std::string& path, const StagePrec& prec);
  void unload() { *this = SteppeFilm(); }
  int steps(const Settings& s) const { return s.steps > 0 ? s.steps : guided_ ? 4 : 30; }
  // the source's frames whose rate can double: 2 + 5 n, 7 at least
  static int frames_out(int T, bool time) { return time ? 2 * T - 2 : T; }
  size_t work_bytes(int T, int h, int w, const Settings& s) const;
  // as Steppe::run; z [T][h][w][24]
  Out run(const std::vector<float>& z, int T, int h, int w, const Settings& s, const std::function<void(float*, size_t)>& randn, const std::function<void(int, int)>& step,
          const std::atomic<bool>& cancel);
  std::vector<float> velocity(const std::vector<float>& x, float sigma, const std::vector<float>& z, int T, int h, int w, int To, bool space, float sharpness, float guidance);
  std::vector<float> condition(float sigma, float sharpness, float guidance, int mode) const;

 private:
  struct Whole { Linear qkv, out; DBuf qw, kw; };                 // attention over all frames; empty: a block without it
  struct Times { std::vector<int> a, b; std::vector<float> w; };  // a frame of the larger clip between two of the source: 1 - w of a, w of b
  struct Ram { void* p = nullptr; explicit Ram(size_t bytes); ~Ram(); Ram(const Ram&) = delete; Ram& operator=(const Ram&) = delete; float* f() const { return (float*)p; } };
  struct Clip {                                                   // what is the same in every step
    int T = 0, h = 0, w = 0, To = 0, H = 0, W = 0;
    bool space = false;
    std::vector<float> z, base;                                   // the source; at the new size and times
    Times at;
    DBuf enc;                                                     // the source encoder's rows of all frames; empty: no room
    DBuf turns;                                                   // the turns of a launch of windows over all frames
    int per = 0;                                                  // windows a launch
    int band = 0;                                                 // rows at a time, the tokens in RAM (0: all of them on the card)
    std::shared_ptr<Ram> ram;
  };
  struct Rows { DBuf idx; int H = 0, sy = 0; };                   // rows of a map of H x W places window by window, moved by sy rows and 4 columns
  struct Tail;                                                    // the feed forward of rows that come band by band
  Rows rows_of(const Clip& c, int H, int sy) const;
  int band_of(int T, int H, int W, size_t room) const;            // as many rows as go into so much memory, whole windows of them
  struct Feat { DBuf f[2]; int held[2] = {-1, -1}; DBuf pair, sum; };
  static Times times(int T, int To);
  static int mode_of(bool space, bool time) { return space && time ? 0 : space ? 1 : 2; }
  Clip clip(const std::vector<float>& z, int T, int h, int w, int To, bool space) const;
  void encode(const Clip& c, Feat& f, int t0, int n, bf16_t* out) const;  // the source encoder's rows of frames t0 ..
  const bf16_t* feature(const Clip& c, Feat& f, int frame) const;
  const Mods& film_mods(const std::vector<float>& cond);
  std::vector<float> pass(const std::vector<float>& x, const Mods& m, const Clip& c) const;
  void three_frames(const Block& b, float* x, int T, int64_t P, const float* m) const;
  void whole(const Whole& a, float* x, const Clip& c, const Rows& r, const float* m) const;
  void banded(size_t l, float* host, const Clip& c, const Rows& all, const Rows& last, const Rows& one, const float* m) const;  // block l
  size_t mix_bytes(int64_t M, int64_t P, int64_t L) const;        // working memory of a block beside the tokens
  Out stretch(const std::vector<float>& z, const std::vector<float>& noise, int T, int h, int w, int To, const Settings& s, const std::function<void()>& step, const std::atomic<bool>& cancel);

  std::vector<Whole> whole_;
  std::vector<float> modes_, rmean_, rstd_;                       // [3][E], [3][24]: both, the size alone, the frame rate alone
  DBuf phase_;                                                    // [5][D]
};

}  // namespace korat
