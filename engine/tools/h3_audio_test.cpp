// MiniMax-H3 audio VAE decoder check: h3_audio_test <audio_vae.safetensors> <latents.f32> <Ta> <out.f32> [reps]
//   latents.f32: raw fp32 normalised DiT audio latents [2 ch][32][Ta] (ch0 = left)
//   out.f32:     raw fp32 interleaved stereo samples [Ta*800][2] at 32 kHz
//   reps:        extra timed decodes after the first (default 2)
// Reference / comparison: tools/ref/h3_audio_ref.py
#include <cstdio>
#include <fstream>
#include <vector>
#include "core/os.h"
#include "runtime/runtime.h"
#include "runtime/datapath/datapath.h"
#include "models/h3_audio_vae.h"

using namespace korat;

int main(int argc, char** argv) {
  korat::os::init();
  if (argc < 5) {
    fprintf(stderr, "usage: h3_audio_test audio_vae.safetensors latents.f32 Ta out.f32 [reps]\n");
    return 1;
  }
  try {
    device_init();
    const int Ta = atoi(argv[3]), reps = argc > 5 ? atoi(argv[5]) : 2;
    H3AudioVAE vae;
    vae.load(argv[1]);
    std::vector<float> zn((size_t)2 * 32 * Ta);
    std::ifstream fl(argv[2], std::ios::binary);
    if (!fl.read((char*)zn.data(), zn.size() * 4)) FAIL("cannot read %zu floats from %s", zn.size(), argv[2]);
    Timer t;
    std::vector<float> out = vae.decode(zn, Ta);
    LOGI("first decode %.1f ms", t.ms());
    double best = 1e30;
    for (int i = 0; i < reps; i++) {
      t.reset();
      vae.decode(zn, Ta);
      best = std::min(best, t.ms());
    }
    if (reps > 0) LOGI("decode (best of %d) %.1f ms for Ta=%d stereo", reps, best, Ta);
    std::ofstream(argv[4], std::ios::binary).write((const char*)out.data(), out.size() * 4);
    LOGI("wrote %zu stereo samples to %s", out.size() / 2, argv[4]);
  } catch (std::exception& e) {
    LOGE("%s", e.what());
    return 1;
  }
  return 0;
}
