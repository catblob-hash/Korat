// FLUX.2 VAE check: fvae_test <vae.safetensors> <dir> <W> <H>
// encode: reads <dir>/in.rgba (W x H RGBA8), writes <dir>/ours_lat.f32 [(H/16)*(W/16), 128]
// decode: reads <dir>/$LAT_IN (default ref_lat.f32 if present, else ours_lat.f32), writes <dir>/ours.rgba
#include <cstdio>
#include <fstream>
#include <vector>
#include "core/os.h"
#include "runtime/runtime.h"
#include "runtime/datapath/datapath.h"
#include "models/flux2_vae.h"

using namespace korat;

int main(int argc, char** argv) {
  korat::os::init();
  if (argc < 5) {
    fprintf(stderr, "usage: fvae_test vae.safetensors dir W H\n");
    return 1;
  }
  try {
    device_init();
    const std::string dir = argv[2];
    const int W = atoi(argv[3]), H = atoi(argv[4]), h = H / 16, w = W / 16;
    Flux2VAE vae;
    vae.load(argv[1]);
    std::vector<uint8_t> px((size_t)W * H * 4);
    std::ifstream(dir + "/in.rgba", std::ios::binary).read((char*)px.data(), px.size());
    Timer t;
    DBuf lat = vae.encode(px.data(), H, W);
    sync();
    LOGI("encode %.1f ms", t.ms());
    auto hl = download<float>(lat.get(), (size_t)h * w * 128);
    std::ofstream(dir + "/ours_lat.f32", std::ios::binary).write((const char*)hl.data(), hl.size() * 4);
    std::string lin = getenv("LAT_IN") ? getenv("LAT_IN") : "ref_lat.f32";
    std::ifstream fl(dir + "/" + lin, std::ios::binary);
    if (fl) {
      fl.read((char*)hl.data(), hl.size() * 4);
      LOGI("decoding %s", lin.c_str());
    }
    DBuf dl = upload(hl);
    t.reset();
    auto img = vae.decode(dl.as<float>(), h, w);
    LOGI("decode %.1f ms", t.ms());
    std::ofstream(dir + "/ours.rgba", std::ios::binary).write((const char*)img.data(), img.size());
  } catch (std::exception& e) {
    LOGE("%s", e.what());
    return 1;
  }
  return 0;
}
