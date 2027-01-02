

#pragma once
#include <functional>
#include <string>
#include <vector>
#include "models/ltx_dit.h"
#include "pipeline/sampling.h"

namespace korat {

// Latents of a clip as the VAE gives them: [f][h][w][128], normalised
struct LtxLatent {
  int f = 0, h = 0, w = 0;
  std::vector<float> x;
  size_t frame() const { return (size_t)h * w * 128; }
  explicit operator bool() const { return !x.empty(); }
  LtxLatent cut(int from, int n) const;
  static LtxLatent joined(const std::vector<LtxLatent>& parts);  // along the frames
};

class LtxState {
 public:
  static constexpr int ZC = 128;
  // The video (f = 0: none) and its sound (na = 0: none). from, sound: what the noise is laid over (empty: nothing), and what stays where a mask says so
  LtxState(int f, int h, int w, float fps, int na, const LtxLatent& from = {}, const std::vector<float>& sound = {});

  // ---- what is given (before noise()) ----
  // latent frames in the place of the video's own from latent frame `at` on; strength 1: they stay as they are, 0: they count for nothing
  void replace(const LtxLatent& z, float strength, int at);
  void replace_sound(const float* z, int n, float strength, int at);
  // ... beside the video, as more tokens. at: the picture frame the clip begins at (a clip of one latent frame: that one picture; any number, before 0 and behind
  // the end too)
  void guide(const LtxLatent& z, float strength, int at);
  // a whole video beside this one, frame for frame (IC-LoRA). space: made this many times smaller; every: only one frame in so many; skip: its first latent frames are
  // not used; at: moved by so many picture frames (a still before the clip: -1). attention: how much the video's tokens and these see of each other
  void reference(const LtxLatent& z, float strength, int space, int every, int skip, int at = 0, std::vector<float> attention = {1.f});
  // picture frames the model makes besides the video's own (seconds_at: picture frames), out of these latents or nothing
  void slots(const std::vector<int>& at, const LtxLatent& from = {});
  // only what lies between two times is the sampler's (seconds)
  void region(bool video, bool sound, float from, float to);
  // places [f][h][w] (1: the sampler's, 0: the video's own latents stay)
  void region(const std::vector<float>& mask);
  // a voice to go by: sound in front of the clip, `gap` seconds before it
  void voice(const float* z, int n, float strength, float gap = 0.04f);
  void still_video() { still_v = true; }  // the stream is given as a whole
  void still_sound() { still_a = true; }

  // ---- the sampler's side ----
  // noise over what is not given: scale_v, scale_a the first noise level; the video's and the sound's own tokens draw first
  void noise(Rng& rng, float scale_v, float scale_a);
  void given(std::vector<float>& v) const;             // what is given put back: v m + clean (1 - m)
  void given_whole(std::vector<float>& v) const;       // ... only where nothing of it is the sampler's
  // x0 = x - t v, t = sigma m a token (post_process_latent: then given())
  void denoised(const std::vector<float>& x, const std::vector<float>& v, float sigma, std::vector<float>& x0) const;

  int M() const { return M_; }                         // tokens: the video's with all it goes by, ...
  int N() const { return N_; }
  size_t values() const { return (size_t)(M_ + N_) * ZC; }
  int own() const { return M0_; }                      // the video's own come first in each
  int own_sound() const { return N0_; }
  float fps() const { return fps_; }
  const std::vector<LtxClip>& clips() const { return clips_; }

  // that touch them (what stands before the video whole)
  struct Cut { int h0, h1, w0, w1; std::vector<LtxClip> clips; std::vector<int> tokens; std::vector<float> weight; };  // a token's part in the whole prediction


  std::vector<Cut> cuts(int height, int width, int lap_h, int lap_w, bool counted = false) const;
  const std::vector<LtxSound>& sounds() const { return sounds_; }
  std::vector<float> masks() const;                    // the different ones
  bool sampled(size_t token) const { return m_[token] != 0.f; }

  LtxLatent video() const;                             // of x: the video's own latents
  std::vector<float> sound() const;
  LtxLatent made() const;                              // the slots' pictures
  const std::vector<int>& made_at() const { return slots_; }

  std::vector<float> x;                                // [M + N][128]
  bool still_v = false, still_a = false;

 private:
  void add(LtxClip c, const std::vector<float>& clean, const std::vector<float>& latent);
  float fps_;
  int f_, h_, w_, M_ = 0, N_ = 0, M0_, N0_, slot0_ = -1;
  std::vector<int> slots_;
  std::vector<LtxClip> clips_;
  std::vector<LtxSound> sounds_;
  std::vector<float> clean_, m_;                       // [M + N][128], [M + N]
};

// The sampling loops of ltx-pipelines that ask for more than a sampler of sampling.h gets: "euler_cfg_pp" (the derivative by the negative's prediction, noise again),
// "gradient_estimation" (euler whose slopes are pushed on by their change, x gamma 2), "res_2s" (two evaluations a step with noise at both, a last one at 0.0011);
// every other name goes to sample(). eval: x0 (given() done) and, where asked for, the negative's
using LtxEval = std::function<void(const std::vector<float>& x, float sigma, std::vector<float>& x0, std::vector<float>* negative)>;
bool ltx_sample(const SamplerParams& sp, const std::vector<float>& sigmas, LtxState& s, Rng& rng, const LtxEval& eval, const StepCallback& cb);
int ltx_evaluations(const std::string& sampler, int steps);  // of the model a job of so many steps runs


struct LtxWindow {
  int start = 0, frames = 0;  // picture frames of the whole video: where it begins, how many (1 + 8 k)
  int carry = 0;              // ... of them made by the window before
  int latents() const { return (frames - 1) / 8 + 1; }
  int carried() const { return carry ? (carry - 1) / 8 + 1 : 0; }
};
// size, carry: 1 + 8 k; size 0 or one that takes the whole video: one window
std::vector<LtxWindow> ltx_windows(int frames, int size, int carry);

}  // namespace korat
