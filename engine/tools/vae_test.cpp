// VAE round-trip tool: vae_test <vae.safetensors> <in.rgba> <W> <H> <out_latent.f32> <out.rgba>
#include <cstdio>
#include <fstream>
#include <vector>
#include "core/os.h"
#include "runtime/runtime.h"
#include "runtime/datapath/datapath.h"
#include "models/vae.h"

using namespace korat;

int main(int argc, char** argv) {
  korat::os::init();
  if (argc < 7) {
    fprintf(stderr, "usage: vae_test vae.safetensors in.rgba W H out_lat.f32 out.rgba\n");
    return 1;
  }
  try {
    device_init();
    VAE vae;
    vae.load(argv[1]);
    const int W = atoi(argv[3]), H = atoi(argv[4]);
    std::vector<uint8_t> img((size_t)W * H * 4);
    std::ifstream(argv[2], std::ios::binary).read((char*)img.data(), img.size());
    Timer t;
    DBuf lat = vae.encode(img.data(), H, W);
    sync();
    LOGI("encode %.1f ms", t.ms());
    auto l = download<float>(lat.get(), (size_t)(H / 16) * (W / 16) * 64);
    std::ofstream(argv[5], std::ios::binary).write((const char*)l.data(), l.size() * 4);
    t.reset();
    auto out = vae.decode(lat.as<float>(), H / 16, W / 16);
    LOGI("decode %.1f ms", t.ms());
    t.reset();
    out = vae.decode(lat.as<float>(), H / 16, W / 16);
    LOGI("decode (warm) %.1f ms", t.ms());
    std::ofstream(argv[6], std::ios::binary).write((const char*)out.data(), out.size());
    if (argc >= 9) {  // decode an external latent (e.g. the reference encoder's) as well
      std::vector<float> rl((size_t)(H / 16) * (W / 16) * 64);
      std::ifstream(argv[7], std::ios::binary).read((char*)rl.data(), rl.size() * 4);
      DBuf d = upload(rl);
      auto o2 = vae.decode(d.as<float>(), H / 16, W / 16);
      std::ofstream(argv[8], std::ios::binary).write((const char*)o2.data(), o2.size());
    }
  } catch (std::exception& e) {
    LOGE("%s", e.what());
    return 1;
  }
  return 0;
}
