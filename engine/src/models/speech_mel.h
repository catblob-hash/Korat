// Log-mel rows of 16 kHz mono sound for speech recognisers, on the CPU: NeMo's front end (Parakeet, Nemotron ASR, Canary, Cohere Transcribe) and
// Whisper's. Slaney's mel bands of equal area, 0 .. 8 kHz.
#pragma once
#include <cstddef>
#include <vector>

namespace korat {

struct MelSpec {
  int mels = 128, n_fft = 512, win = 400, hop = 160;
  bool periodic = false;             // the Hann window's form
  bool reflect = false;              // the ends mirrored, else silence behind them
  float preemphasis = 0.97f;         // x[t] - p x[t - 1]; 0: none
  float dither = 0.f;                // this much of torch's randn, seeded by the number of samples (Cohere)
  enum class Norm {
    None,                            // ln(power + 2^-24)
    Bands,                           // ... less a band's mean over the clip, by its deviation
    Whisper                          // log10, at most 8 below the clip's largest, (v + 4) / 4
  } norm = Norm::Bands;
  static MelSpec whisper(int mels) {
    MelSpec m;
    m.mels = mels; m.n_fft = 400; m.periodic = true; m.reflect = true; m.preemphasis = 0.f; m.norm = Norm::Whisper;
    return m;
  }
  int frames(size_t n) const { return (int)(n / hop); }
};
// Whisper's rows with the largest fixed at `top` in place of the clip's own, so a row needs nothing of the sound behind it (Voxtral Realtime): the rows [f0, f1) of a sound whose
// samples [base, base + n) are there, silence where it has none. Row t reads the samples from t hop - 200 up to t hop + 200
std::vector<float> mel_rows_live(const float* pcm, int64_t base, int64_t n, int64_t f0, int64_t f1, int mels, float top);
// [frames(n)][mels]; a frame is centred on its sample t hop
std::vector<float> mel_rows(const float* pcm, size_t n, const MelSpec& s);

}  // namespace korat
