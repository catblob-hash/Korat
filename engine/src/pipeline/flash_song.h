// What lies between the networks of ACE-Music V1 Flash, on the host: the windows of a song that is rendered while its tokens come, the flow's solvers, the noise. After

#pragma once
#include <cstdint>
#include <functional>
#include <string>
#include <vector>

namespace korat {

constexpr int kFlashContext = 256, kFlashHop = 512, kFlashWindow = kFlashContext + kFlashHop;  // frames

struct FlashWindow {
  int start = 0, end = 0, overlap = 0, redo = 0;  // frames; the first `overlap` of them are known, but for the last `redo` of these
  bool last = false;
  int locked() const { return overlap - redo; }
  int hold = kFlashContext;                       // frames at its end whose sound waits for the next window, to go over into it
  int64_t stable() const;                         // samples (from the song's start) that no later window changes
};

// The song so far: its latent, how much of its sound is given out, and the sound of the last window's end, which the next one is faded in over
class FlashTimeline {
 public:
  // first: tokens of the first window; from there on every window has 256 frames of the one before and 512 new ones
  // hold: the makers' 256; with fewer the sound comes sooner and goes over into the next window faster (the next window keeps the latent of all but `redo` of them)
  FlashTimeline(int redo, int first, int hold = kFlashContext) : redo_(redo), first_(first), hold_(hold) {}
  // goes on from the first `frames` (even) frames of an earlier song: their latent, its sound from there on (at most 256 frames of it are used, for the fade)
  void branch(std::vector<float> latent, std::vector<float> after);
  int frames() const { return (int)(latent_.size() / 128); }
  int64_t given() const { return given_; }        // samples
  const std::vector<float>& latent() const { return latent_; }
  int wanted() const;                             // tokens the next window waits for
  bool next(int have, bool closed, FlashWindow& w) const;
  std::vector<float> reference(const FlashWindow& w) const;  // [overlap][128]
  // the window's latent [frames][128] and its sound from sample `from` (of the song) on: what can be given out
  std::vector<float> accept(const FlashWindow& w, const std::vector<float>& latent, std::vector<float> sound, int64_t from);
  std::vector<float> finish();                    // the rest, where the song ends with a window
  bool fresh() const { return !given_ && pending_.empty(); }
  void early(int64_t samples) { given_ = samples; }  // the first samples of a first window went out before the rest was there

 private:
  int redo_, first_, hold_;
  bool branched_ = false;
  std::vector<float> latent_, pending_;
  int64_t given_ = 0;
};

// Normal numbers as MLX makes them (Threefry 2x32, 20 rounds, over a counter in two halves; the inverse error function): [rows][128]. The numbers of a row depend on `rows`
std::vector<float> flash_noise(int rows, uint64_t seed);

struct FlashSolver {
  std::string kind = "midpoint";                  // midpoint (two evaluations an interval), euler, ab3 (one more than it has)
  int steps = 16;                                 // intervals
  float shift = 1.f;
  int evaluations() const { return kind == "midpoint" ? 2 * steps : steps + (kind == "ab3"); }
};
// x runs from noise (t = 1) to the sound (0) as a pair (x0, eps) with x_t = (1 - t) x0 + t eps. v: the velocity noise - sound of a pair at t; false stops (an empty result)
using FlashVelocity = std::function<bool(const std::vector<float>& x0, const std::vector<float>& eps, double t, std::vector<float>& v)>;
std::vector<float> flash_solve(const FlashSolver& s, const std::vector<float>& noise, const FlashVelocity& v);

// The latent [n][128] of a window of n frames. known: what is known of its first frames (the end of the window before): the first `locked` of them stay and stand in every x_t as
// (1 - t) known + t noise, the others go over into the new ones. noise [n][128]; rest: x_t of the frames behind n that a pass has besides (as the model has it for frames that are not
// made). eval: x_t [n and those behind][128], t -> v; false stops (an empty result)
std::vector<float> flash_denoise(const FlashSolver& s, int n, const std::vector<float>& known, int locked, const std::vector<float>& noise, const std::vector<float>& rest,
                                 const std::function<bool(const std::vector<float>& x, float t, std::vector<float>& v)>& eval);

}  // namespace korat
