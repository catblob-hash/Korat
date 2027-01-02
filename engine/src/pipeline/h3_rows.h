// Latents of MiniMax H3 as the rows of its transformer, and what its two pipelines share (engine_h3.cpp: pictures; engine_h3_film.cpp: videos with sound)
#pragma once
#include <cstdlib>
#include <fstream>
#include <string>
#include <vector>
#include "core/parallel.h"
#include "pipeline/engine_util.h"

namespace korat {

// files of the job's LoRAs, with their strengths (a block's own too)
inline std::vector<LoraSpec> h3_loras(const json& models) { return job_loras(models, false).specs; }

inline void h3_dump(const char* name, const std::vector<float>& v) {
  if (const char* dd = getenv("KORAT_DUMP_DIR"))
    std::ofstream(strf("%s/%s", dd, name), std::ios::binary).write((const char*)v.data(), v.size() * 4);
}

inline constexpr float kH3Held = 0.999f;  // the timestep of pictures and videos that are given

// a visual condition's latents, C values a cell [C][T][h][w] -> rows, latent frame after latent frame
inline std::vector<float> patchify_cells(const std::vector<float>& z, int C, int T, int lh, int lw) {
  const int ph = lh / 2, pw = lw / 2;
  std::vector<float> r((size_t)T * ph * pw * C * 4);
  for (int k = 0; k < T; k++)
    for (int y = 0; y < ph; y++)
      for (int x = 0; x < pw; x++)
        for (int c = 0; c < C; c++)
          for (int py = 0; py < 2; py++)
            for (int px = 0; px < 2; px++)
              r[(((size_t)k * ph + y) * pw + x) * C * 4 + c * 4 + py * 2 + px] = z[(((size_t)c * T + k) * lh + 2 * y + py) * lw + 2 * x + px];
  return r;
}
inline std::vector<float> patchify_video(const std::vector<float>& z, int T, int lh, int lw) { return patchify_cells(z, 24, T, lh, lw); }
inline std::vector<float> unpatchify_video(const std::vector<float>& r, int T, int lh, int lw) {
  const int ph = lh / 2, pw = lw / 2;
  std::vector<float> z((size_t)24 * T * lh * lw);
  for (int k = 0; k < T; k++)
    for (int y = 0; y < ph; y++)
      for (int x = 0; x < pw; x++)
        for (int c = 0; c < 24; c++)
          for (int py = 0; py < 2; py++)
            for (int px = 0; px < 2; px++)
              z[(((size_t)c * T + k) * lh + 2 * y + py) * lw + 2 * x + px] = r[(((size_t)k * ph + y) * pw + x) * 96 + c * 4 + py * 2 + px];
  return z;
}
// ... and as the networks that work on the latent itself take it, [T][2 ph][2 pw][24], and back
inline std::vector<float> h3_open(const std::vector<float>& r, int T, int ph, int pw) {
  std::vector<float> z(r.size());
  parallel_for((int64_t)T * ph, 0, [&](int64_t i) {
    for (int x = 0; x < pw; x++)
      for (int c = 0; c < 24; c++)
        for (int q = 0; q < 4; q++) z[((i * 2 + (q >> 1)) * 2 * pw + 2 * x + (q & 1)) * 24 + c] = r[(size_t)(i * pw + x) * 96 + c * 4 + q];
  });
  return z;
}
inline std::vector<float> h3_fold(const std::vector<float>& z, int T, int ph, int pw) {
  std::vector<float> r(z.size());
  parallel_for((int64_t)T * ph, 0, [&](int64_t i) {
    for (int x = 0; x < pw; x++)
      for (int c = 0; c < 24; c++)
        for (int q = 0; q < 4; q++) r[(size_t)(i * pw + x) * 96 + c * 4 + q] = z[((i * 2 + (q >> 1)) * 2 * pw + 2 * x + (q & 1)) * 24 + c];
  });
  return r;
}
// torch interpolate(mode = "bilinear" / "trilinear", align_corners = False) of [C][T][h][w] along one axis at a time
std::vector<float> h3_resize(const std::vector<float>& z, int C, int T, int h, int w, int To, int ho, int wo);

}  // namespace korat
