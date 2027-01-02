// Sigma schedules and samplers for the rectified-flow (x_t = (1 - s) x0 + s eps, v = eps - x0) model.
#pragma once
#include <cstdint>
#include <functional>
#include <string>
#include <vector>

namespace korat {

// Counter-based normal RNG (Philox4x32-10 + Box-Muller): reproducible for a given seed and stream offset.
class Rng {
 public:
  explicit Rng(uint64_t seed) : seed_(seed) {}
  void normal(float* out, size_t n);

 private:
  uint64_t seed_;
  uint64_t ctr_ = 0;
};

// f over the parts [a, b) of [0, n) on several threads where n is large (parts start on multiples of `grain`): the element loops of a
// latent of millions of values (pictures sampled as pixels)
void each_range(size_t n, size_t grain, const std::function<void(size_t, size_t)>& f);

struct ScheduleParams {
  std::string scheduler = "flowmatch";  // flowmatch (official), simple, normal, sgm_uniform, beta, karras,
                                        // exponential, linear_quadratic
  int steps = 40;
  float mu = -1.f;              // exponential time-shift; < 0: resolution dependent (official)
  float shift_terminal = 0.02f; // flowmatch only; 0 disables
  float denoise = 1.f;
};

// Official QwenImage21 dynamic shift: base 0.5 @ 256 tokens, max 0.9 @ 8192 tokens.
float qwen21_mu(int image_tokens);
std::vector<float> make_sigmas(const ScheduleParams& p, int image_tokens);

using Denoiser = std::function<void(const std::vector<float>& x, float sigma, std::vector<float>& x0)>;  // x0: of x's size already
using StepCallback = std::function<bool(int step, int total, const std::vector<float>& x0)>;  // false = cancel

struct SamplerParams {
  std::string sampler = "euler";  // euler, euler_ancestral, heun, dpmpp_2m, dpmpp (Wan's DPM-Solver++), lcm, er_sde, unipc
  float eta = 1.f, s_noise = 1.f;
  // er_sde: the model's flow shift; a first sigma of 1 (log-SNR -inf) starts at the shifted schedule's 1e-4 percent
  // point (0: unshifted, 1 - 1e-4)
  float shift = 0.f;
  std::function<void(std::vector<float>&)> after;  // x behind every step but one to sigma 0 (what is given put back where the step laid new noise over it)
};

// Runs the sampler in place on x (starts as pure noise * sigmas[0] mix). Returns false if cancelled.
bool sample(const SamplerParams& sp, const std::vector<float>& sigmas, std::vector<float>& x, Rng& rng,
            const Denoiser& model, const StepCallback& cb);

std::vector<std::string> list_samplers();
std::vector<std::string> list_schedulers();

}  // namespace korat
