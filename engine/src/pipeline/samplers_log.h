// Samplers of the flow model that work in the log of the noise level or of the signal-to-noise ratio, and the ancestral step of the flow.
#pragma once
#include <string>
#include <vector>
#include "pipeline/sampling.h"

namespace korat {

const std::vector<std::string>& log_samplers();
bool is_log_sampler(const std::string& name);

// as sample(), for these names
bool sample_log(const SamplerParams& sp, const std::vector<float>& sigmas, std::vector<float>& x, Rng& rng, const Denoiser& model, const StepCallback& cb);

// A step s -> t of the flow split in two for an ancestral sampler: without noise to `down`, then back up to t: x * scale + noise * renoise.
struct Down { double down, scale, renoise; };
Down flow_down(double s, double t, double eta);

}  // namespace korat
