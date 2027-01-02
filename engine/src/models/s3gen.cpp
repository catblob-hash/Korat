// Chatterbox's S3Gen as a whole, see s3gen.h.
#include "models/s3gen.h"
#include <algorithm>
#include <cmath>
#include "models/chatter_files.h"
#include "models/s3_sound.h"
#include "pipeline/torch_rng.h"
#include "runtime/ops.h"

namespace korat {

bool S3Gen::is_s3gen(const SafeTensors& st) {
  return st.has("flow.encoder.pre_lookahead_layer.conv1.weight") && st.has("flow.decoder.estimator.time_mlp.linear_1.weight") && st.has("mel2wav.m_source.l_linear.weight") &&
         st.has("mel2wav.f0_predictor.classifier.weight");
}

void S3Gen::load(const std::string& path, bool encoders, const StagePrec& blocks) {
  *this = S3Gen();
  SafeTensors st(path);
  chatter_names(st);
  if (!is_s3gen(st)) FAIL("%s is not Chatterbox's S3Gen", path.c_str());
  flow_.load(st, "flow.", blocks);
  hift_.load(st);
  if (encoders) { tok_.load(st); cam_.load(st); }
}

size_t S3Gen::work(int tokens) const { return std::max(flow_.work(tokens), hift_.work(2 * tokens)); }

S3Gen::Voice S3Gen::embed(const std::vector<float>& wav) const {
  if (!encoders()) FAIL("S3Gen was loaded without its encoders");
  const std::vector<float> x(wav.begin(), wav.begin() + std::min<size_t>(wav.size(), 10 * kRate));
  Voice v;
  int F = 0;
  v.mel = matcha_mel(x, F);
  const std::vector<float> y = sinc_resample(x, kRate, kRate16);
  if (tap_) {
    std::vector<float> m(v.mel.size());
    for (int t = 0; t < F; t++) for (int c = 0; c < 80; c++) m[(size_t)c * F + t] = v.mel[(size_t)t * 80 + c];
    DBuf a = upload(m), b = upload(y);
    tap_("mel", a.as<float>(), 80, F, F);
    tap_("wav16", b.as<float>(), 1, (int)y.size(), (int)y.size());
  }
  v.xvector = cam_.embed(y);
  v.tokens = tok_.tokens(y, 0);
  if ((int)v.tokens.size() > F / 2) v.tokens.resize(F / 2);  // (two mel rows a token, where the sound is no multiple of 40 ms)
  return v;
}

std::vector<int> S3Gen::speech_tokens(const std::vector<float>& wav16, int most) const { return tok_.tokens(wav16, most); }

std::vector<float> S3Gen::sound(const std::vector<int>& tokens, const Voice& v, const Way& w) const {
  if (!loaded()) FAIL("S3Gen is not loaded");
  const int steps = w.steps ? w.steps : mean_flow() ? 2 : 10, P = (int)v.tokens.size(), T = 2 * (P + (int)tokens.size()), M = (int)(v.mel.size() / S3Flow::kMel);
  std::vector<float> z;
  if (!w.noise) {
    // as torch draws it on a CPU: of all rows at once; with a mean flow first of the new tokens' rows, then of all, the first ones' behind the recording's
    constexpr size_t K = S3Flow::kMel;
    TorchCpuGen g(w.seed);
    std::vector<float> own(mean_flow() ? K * 2 * tokens.size() : 0);
    if (!own.empty()) g.randn(own.data(), own.size());
    z.resize(K * T);
    g.randn(z.data(), z.size());
    const size_t n = own.size() / K;
    for (size_t c = 0; n && c < K; c++) std::copy_n(&own[c * n], n, &z[(c + 1) * T - n]);
  }
  int frames = 0;
  DBuf mel = flow_.run(v.tokens, tokens, v.mel, v.xvector, w.noise ? *w.noise : z, steps, frames);
  if (frames != T - M) FAIL("%d frames for %d", frames, T - M);
  if (tap_) tap_("gen", mel.as<float>(), S3Flow::kMel, frames, frames);
  if (w.mel) {
    if (w.mel->size() != (size_t)S3Flow::kMel * frames) FAIL("%zu mel values for %d frames", w.mel->size(), frames);
    mel = upload(*w.mel);
  }
  std::vector<float> y = hift_.run(mel.as<float>(), frames, w.seed, w.source);
  // the first 20 ms silent, the next faded in: what is left of the recording there
  constexpr int n = kRate / 50;
  for (int i = 0; i < std::min(2 * n, (int)y.size()); i++) y[i] *= i < n ? 0.f : (float)((std::cos(3.14159265358979323846 * (1 - (double)(i - n) / (n - 1))) + 1) / 2);
  if (tap_) { DBuf d = upload(y); tap_("wav", d.as<float>(), 1, (int)y.size(), (int)y.size()); }
  return y;
}

}  // namespace korat
