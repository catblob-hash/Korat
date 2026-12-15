// Kandinsky ImageSR 2.0 checks (compare with tools/ref/ksr_ref.py):
//   ksr_test dit <dit.safetensors> <dir> <t>
//       reads <dir>/lat.f32 [128*128, 16] (FLUX.1 latent x 0.3611); writes <dir>/$DIT_OUT (default ours_v.f32)
//       env DIT_ACT / DIT_W / DIT_ATTN as krea_test
//   ksr_test vae <vae.safetensors> <dir> <W> <H>
//       encodes <dir>/in.f32 [H][W][3] (RGB in [-1, 1]) -> <dir>/ours_lat.f32 [(H/8)*(W/8), 16] (raw mode);
//       decodes <dir>/$LAT_IN (default ref_lat.f32 if present, else ours_lat.f32) -> <dir>/ours_dec.f32 [H][W][3]
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <vector>
#include "core/os.h"
#include "runtime/runtime.h"
#include "runtime/datapath/datapath.h"
#include "models/flux2_vae.h"
#include "models/ksr_dit.h"

using namespace korat;

static const char* env(const char* k, const char* d) {
  const char* v = getenv(k);
  return v && *v ? v : d;
}
static bool parse_wt(const char* v, WT& out) {
  if (!strcmp(v, "bf16")) out = WT::BF16;
  else if (!strcmp(v, "fp16")) out = WT::F16;
  else if (!strcmp(v, "int8")) out = WT::I8;
  else if (!strcmp(v, "fp8")) out = WT::FP8;
  else if (!strcmp(v, "int4")) out = WT::I4;
  else return false;
  return true;
}
static std::vector<float> readf(const std::string& p, size_t n) {
  std::vector<float> v(n);
  std::ifstream f(p, std::ios::binary);
  if (!f) FAIL("cannot read %s", p.c_str());
  f.read((char*)v.data(), n * 4);
  if ((size_t)f.gcount() != n * 4) FAIL("%s: short read", p.c_str());
  return v;
}
static void writef(const std::string& p, const std::vector<float>& v) {
  std::ofstream(p, std::ios::binary).write((const char*)v.data(), v.size() * 4);
}

int main(int argc, char** argv) {
  korat::os::init();
  if (argc < 5) {
    fprintf(stderr, "usage: ksr_test dit ckpt dir t | ksr_test vae vae dir W H\n");
    return 1;
  }
  try {
    device_init();
    const std::string mode = argv[1], dir = argv[3];
    if (mode == "dit") {
      KsrDiT dit;
      WT act = WT::BF16, wt = WT::BF16;
      const bool act_set = parse_wt(env("DIT_ACT", "auto"), act);
      WConv conv;
      conv.to = parse_wt(env("DIT_W", "native"), wt) ? wt : (act_set ? act : WT::BF16);
      Timer t;
      dit.load(argv[2], conv);
      dit.set_act(act_set ? act : dit.native_act());
      dit.set_attn8(!strcmp(env("DIT_ATTN", "bf16"), "int8"));
      LOGI("load %.0f ms, mode %s", t.ms(), dit.mode_desc().c_str());
      const int ti = dit.timestep_index((float)atof(argv[4]));
      if (ti < 0) FAIL("timestep %s not baked", argv[4]);
      const int n = dit.latent_size();
      DBuf lat = upload(readf(dir + "/lat.f32", (size_t)n * n * 16));
      DBuf v((size_t)n * n * 16 * 4);
      const int iters = atoi(env("KSR_ITERS", "3"));
      for (int it = 0; it < iters; it++) {
        t.reset();
        dit.forward(lat.as<float>(), n, n, ti, v.as<float>());
        sync();
        LOGI("forward %.1f ms", t.ms());
      }
      writef(dir + "/" + env("DIT_OUT", "ours_v.f32"), download<float>(v.get(), (size_t)n * n * 16));
    } else if (mode == "vae") {
      if (argc < 6) FAIL("ksr_test vae vae dir W H");
      const int W = atoi(argv[4]), H = atoi(argv[5]);
      Flux2VAE vae;
      vae.load(argv[2]);
      if (!vae.flux1()) FAIL("not a FLUX.1 VAE");
      auto in = readf(dir + "/in.f32", (size_t)W * H * 3);
      Timer t;
      auto lat = vae.encode_raw(in.data(), H, W);
      LOGI("encode %.1f ms", t.ms());
      writef(dir + "/ours_lat.f32", lat);
      std::string lin = env("LAT_IN", "");
      if (lin.empty()) lin = std::ifstream(dir + "/ref_lat.f32").good() ? "ref_lat.f32" : "ours_lat.f32";
      DBuf d = upload(readf(dir + "/" + lin, (size_t)(H / 8) * (W / 8) * 16));
      for (int it = 0; it < 2; it++) {
        scratch_peak_reset();
        const size_t base = scratch_in_use();
        t.reset();
        auto o = vae.decode_raw(d.as<float>(), H / 8, W / 8);
        const size_t pk = scratch_peak_reset() - base;
        LOGI("decode %.1f ms, scratch peak %.0f MiB (%.0f B / px)", t.ms(), pk / 1048576.0, (double)pk / ((double)W * H));
        if (it == 1) writef(dir + "/ours_dec.f32", o);
      }
    } else {
      FAIL("unknown mode %s", mode.c_str());
    }
  } catch (std::exception& e) {
    LOGE("%s", e.what());
    return 1;
  }
  return 0;
}
