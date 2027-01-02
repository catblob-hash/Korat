
#pragma once
#include <vector>

namespace korat {

#include "pipeline/ideogram_latent_norm.inc"

// A place of 2 x 2 pixels [h][w][4 C] as its pixels [2 h][2 w][C], and back: channel c, pixel (dy, dx) at 4 c + 2 dy + dx (ideogram: C (2 dy + dx) + c)
inline std::vector<float> open_up(const std::vector<float>& t, int h, int w, int C, bool last) {
  std::vector<float> z(t.size());
  for (int y = 0; y < 2 * h; y++)
    for (int x = 0; x < 2 * w; x++)
      for (int c = 0; c < C; c++) {
        const int q = (y & 1) * 2 + (x & 1);
        z[((size_t)y * 2 * w + x) * C + c] = t[((size_t)(y / 2) * w + x / 2) * 4 * C + (last ? q * C + c : c * 4 + q)];
      }
  return z;
}
inline std::vector<float> fold(const std::vector<float>& z, int h, int w, int C, bool last) {
  std::vector<float> t(z.size());
  for (int y = 0; y < 2 * h; y++)
    for (int x = 0; x < 2 * w; x++)
      for (int c = 0; c < C; c++) {
        const int q = (y & 1) * 2 + (x & 1);
        t[((size_t)(y / 2) * w + x / 2) * 4 * C + (last ? q * C + c : c * 4 + q)] = z[((size_t)y * 2 * w + x) * C + c];
      }
  return t;
}
// Ideogram's own shift and scale a slot (slot: C (2 dy + dx) + c), the batch norm's statistics FLUX.2's latents are normed by (slot 4 c + 2 dy + dx), on opened latents
inline void between(std::vector<float>& z, int w, const std::vector<float>& mean, const std::vector<float>& sd, bool to_ideogram) {
  for (size_t i = 0; i < z.size(); i++) {
    const size_t p = i / 32;
    const int c = (int)(i % 32), q = (int)(p / w % 2 * 2 + p % w % 2), a = q * 32 + c, b = c * 4 + q;
    z[i] = to_ideogram ? (z[i] * sd[b] + mean[b] - kIdeoShift[a]) / kIdeoScale[a] : (z[i] * kIdeoScale[a] + kIdeoShift[a] - mean[b]) / sd[b];
  }
}

}  // namespace korat
