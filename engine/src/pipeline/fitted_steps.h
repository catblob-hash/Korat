// Ideogram 4.6 at 6, 5 or 4 of its 12 steps (Mayradai's Fast Upscale sampler, made for the Restore LoRA): between two evaluations the picture goes to a mix of itself and the last clean
// estimates, with numbers fitted against runs of all 12 steps. The numbers are a file of the LoRA's repository (weights.json), read from where the user has it.
#pragma once
#include <string>
#include <vector>

namespace korat {

// Its numbers for one picture of lh x lw tokens of 128 ((dy, dx, c), as IdeogramDiT has them). runs: 6 | 5 | 4 | auto (by the fine detail of the first estimate) | edit
class FittedSteps {
 public:
  static constexpr int kSteps = 12;
  FittedSteps(const std::string& file, const std::string& runs, int lh, int lw, bool references);
  bool evaluates(int step) const;  // whether the model runs at this step; elsewhere the last mix is the estimate
  // the clean estimate of a step at which the model ran -> the estimate Euler goes to until the next one
  const std::vector<float>& mix(int step, const std::vector<float>& x, const std::vector<float>& x0);
  const std::vector<float>& last() const { return m_; }
  int evaluations() const { return (int)set_.steps.size(); }

 private:
  struct Jump { std::vector<float> w, b0, b1; };  // w: of x and the last estimates, then their part that goes with the size; b: by latent channel
  struct Set { std::vector<int> steps; std::vector<Jump> jumps; };
  Set read(const std::string& runs) const;
  std::string file_;
  bool auto_ = false;
  int lh_, lw_;
  double p_;  // log2(megapixels) / 2
  Set set_;
  std::vector<double> rule_, cuts_;
  std::vector<std::vector<float>> z_;  // the last three estimates
  std::vector<float> m_;
};

}  // namespace korat
