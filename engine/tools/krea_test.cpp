// Krea 2 checks (compare with tools/ref/krea_ref.py):
//   krea_test dit <dit.safetensors> <dir> <L> <h> <w> <sigma>
//       reads <dir>/taps.f32 [L, 12, 2560] and <dir>/x.f32 [h*w, 64]; writes <dir>/$DIT_OUT (default ours_v.f32)
//       env DIT_ACT / DIT_W (bf16 | fp16 | int8 | fp8 | int4), DIT_ATTN=int8, DIT_RESERVE_MB, KREA_LORA (+ KREA_LORA_S)
//   krea_test te <te.safetensors> <dir>
//       reads <dir>/ids.i32; writes <dir>/ours_taps.f32 [n, 12, hidden] (hidden_states 2, 5, ..., 35)
//       env TE_W / TE_A as te_test (default int8 / bf16), TE_TAPS="2,5,..."; TE_ITERS=n repeats the encode (timing)
//   krea_test vae <vae.safetensors> <dir> <W> <H>
//       decodes <dir>/lat.f32 [(H/8)*(W/8), 16] (normalised) -> <dir>/ours.rgba; if <dir>/in.rgba exists also
//       encodes it -> <dir>/ours_lat.f32
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>
#include <vector>
#include "core/os.h"
#include "runtime/runtime.h"
#include "runtime/datapath/datapath.h"
#include "models/krea_dit.h"
#include "models/qwen3vl.h"
#include "models/vae.h"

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
template <class T>
static std::vector<T> readv(const std::string& p, size_t n) {
  std::vector<T> v(n);
  std::ifstream f(p, std::ios::binary);
  if (!f) FAIL("cannot read %s", p.c_str());
  f.read((char*)v.data(), n * sizeof(T));
  if ((size_t)f.gcount() != n * sizeof(T)) FAIL("%s: short read", p.c_str());
  return v;
}
template <class T>
static void writev(const std::string& p, const std::vector<T>& v) {
  std::ofstream(p, std::ios::binary).write((const char*)v.data(), v.size() * sizeof(T));
}

int main(int argc, char** argv) {
  korat::os::init();
  if (argc < 4) {
    fprintf(stderr, "usage: krea_test dit|te|vae ...\n");
    return 1;
  }
  try {
    device_init();
    const std::string mode = argv[1], dir = argv[3];
    if (mode == "dit") {
      if (argc < 8) FAIL("krea_test dit ckpt dir L h w sigma");
      const int L = atoi(argv[4]), h = atoi(argv[5]), w = atoi(argv[6]);
      const float sigma = atof(argv[7]);
      KreaDiT dit;
      WT act = WT::BF16, wt = WT::BF16;
      const bool act_set = parse_wt(env("DIT_ACT", "auto"), act);
      WConv conv;
      conv.to = parse_wt(env("DIT_W", "native"), wt) ? wt : (act_set ? act : WT::BF16);
      Timer t;
      dit.load(argv[2], conv, (size_t)atoll(env("DIT_RESERVE_MB", "3072")) << 20);
      dit.set_act(act_set ? act : dit.native_act());
      dit.set_attn8(!strcmp(env("DIT_ATTN", "bf16"), "int8"));
      if (getenv("KREA_LORA")) dit.set_loras({{getenv("KREA_LORA"), (float)atof(env("KREA_LORA_S", "1"))}});
      LOGI("load %.0f ms, mode: %s", t.ms(), dit.mode_desc().c_str());
      DBuf taps = upload(readv<float>(dir + "/taps.f32", (size_t)L * dit.text_taps() * dit.text_dim()));
      DBuf x = upload(readv<float>(dir + "/x.f32", (size_t)h * w * 64));
      t.reset();
      KreaCond c;
      dit.prepare_cond(taps.as<float>(), L, h, w, c);
      sync();
      LOGI("text fusion %.1f ms", t.ms());
      {
        auto ht = download<float>(c.txt.get(), (size_t)L * dit.dim());
        writev(dir + "/" + env("TXT_OUT", "ours_txt.f32"), ht);
      }
      DBuf v((size_t)h * w * 64 * 4);
      const int iters = atoi(env("KREA_ITERS", "3"));
      for (int it = 0; it < iters; it++) {
        t.reset();
        KreaDiT::Item item;
        item.x = x.as<float>(); item.h = h; item.w = w; item.sigma = sigma; item.c = &c; item.v_out = v.as<float>();
        dit.forward_batch({item});
        sync();
        LOGI("step %.1f ms", t.ms());
      }
      writev(dir + "/" + env("DIT_OUT", "ours_v.f32"), download<float>(v.get(), (size_t)h * w * 64));
      if (getenv("KREA_SIGMAS")) {
        auto s = krea_sigmas(atoi(getenv("KREA_SIGMAS")), atof(env("KREA_MU", "-1")), h * w);
        std::string o;
        for (float f : s) o += strf("%.9g ", f);
        LOGI("sigmas: %s", o.c_str());
      }
    } else if (mode == "te") {
      Qwen3VL m;
      WT tw = WT::I8, ta = WT::BF16;
      parse_wt(env("TE_W", "int8"), tw);
      parse_wt(env("TE_A", "bf16"), ta);
      m.load(argv[2], WConv{tw}, false, (size_t)atoll(env("TE_BUDGET_MB", "100000")) << 20);
      m.set_precision(StagePrec{tw, ta});
      std::vector<int> taps;
      {
        std::stringstream ss(env("TE_TAPS", "2,5,8,11,14,17,20,23,26,29,32,35"));
        std::string tok;
        while (std::getline(ss, tok, ','))
          if (!tok.empty()) taps.push_back(atoi(tok.c_str()));
      }
      std::ifstream f(dir + "/ids.i32", std::ios::binary | std::ios::ate);
      if (!f) FAIL("cannot read ids.i32");
      const size_t n = (size_t)f.tellg() / 4;
      auto ids = readv<int>(dir + "/ids.i32", n);
      DBuf o;
      for (int it = atoi(env("TE_ITERS", "1")); it > 0; it--) {  // the first call also loads kernels / grows the pool
        Timer t;
        o = m.encode_taps(ids, taps);
        sync();
        LOGI("taps %.1f ms (%s)", t.ms(), m.mode_desc().c_str());
      }
      writev(dir + "/" + env("TE_OUT", "ours_taps.f32"), download<float>(o.get(), n * taps.size() * m.cfg().hidden));
    } else if (mode == "vae") {
      if (argc < 6) FAIL("krea_test vae vae dir W H");
      const int W = atoi(argv[4]), H = atoi(argv[5]);
      VAE vae;
      vae.load(argv[2]);
      if (!vae.wan21()) FAIL("not a Wan2.1 / Qwen-Image VAE");
      {
        std::ifstream f(dir + "/in.rgba", std::ios::binary);
        if (f) {
          std::vector<uint8_t> px((size_t)W * H * 4);
          f.read((char*)px.data(), px.size());
          const int reps = std::max(1, atoi(env("ENC_REPS", "1")));  // > 1: also time warm encodes
          for (int it = 0; it < reps; it++) {
            Timer t;
            DBuf l = vae.encode(px.data(), H, W);
            sync();
            LOGI("encode %.1f ms", t.ms());
            if (it == reps - 1) writev(dir + "/ours_lat.f32", download<float>(l.get(), (size_t)(H / 8) * (W / 8) * 16));
          }
        }
      }
      DBuf lat = upload(readv<float>(dir + "/" + env("LAT_IN", "lat.f32"), (size_t)(H / 8) * (W / 8) * 16));
      for (int it = 0; it < 2; it++) {
        scratch_peak_reset();
        const size_t base = scratch_in_use();
        Timer t;
        auto img = vae.decode(lat.as<float>(), H / 8, W / 8);
        const size_t pk = scratch_peak_reset() - base;
        LOGI("decode %.1f ms, scratch peak %.0f MiB (%.0f B / px)", t.ms(), pk / 1048576.0, (double)pk / ((double)W * H));
        if (it == 1) writev(dir + "/ours.rgba", img);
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
