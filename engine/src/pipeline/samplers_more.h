// The samplers of the k-diffusion family beyond sampling.cpp's, for the flow model (alpha = 1 - sigma, half log-SNR lambda = log((1 - sigma) / sigma)); names as ComfyUI's
// sampler list has them. Each is one linear combination a step of the state, data predictions and noises:
//   dpm_2, dpm_2_ancestral (Karras et al. 2022, algorithm 2 with the midpoint in log sigma), heunpp2 (Heun with a third slope), ipndm, ab3 (Adams-Bashforth in sigma),
//   dpmpp_2s_ancestral, dpmpp_sde, dpmpp_2m_sde, dpmpp_2m_sde_heun, dpmpp_3m_sde (DPM-Solver++, Lu et al. 2022, arXiv 2211.01095, and k-diffusion's SDE forms),
//   res_2s_ode, res_3s_ode (Refined Exponential Solvers, Zhang et al. 2023, arXiv 2308.02157: its tables of two and three stages),
//   gradient_estimation (Permenter and Yuan 2023, arXiv 2306.04848, gamma 2)
#pragma once
#include "pipeline/sampling.h"

namespace korat {

const std::vector<std::string>& more_samplers();
bool is_more_sampler(const std::string& name);
// as sample()
bool sample_more(const SamplerParams& sp, const std::vector<float>& sigmas, std::vector<float>& x, Rng& rng, const Denoiser& model, const StepCallback& cb);
// the sigma an exact 1 (log-SNR -inf) is taken as: the shifted schedule's 1e-4 point (ComfyUI's offset_first_sigma_for_snr)
float below_one(float shift);

}  // namespace korat
