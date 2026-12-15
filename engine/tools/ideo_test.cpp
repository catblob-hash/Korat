// Ideogram 4.6 checks (compare with tools/ref/ideo_ref.py):
//   ideo_test dit <transformer> <dir> <L> <h> <w> <t>
//       reads <dir>/taps.f32 [L, 13, 4096], <dir>/x.f32 [h*w, 128], optional <dir>/refs.f32 [R, 512] +
//       <dir>/ref_grids.txt; writes <dir>/$DIT_OUT (default ours_v.f32)
//       env DIT_ACT / DIT_W (bf16 | fp16 | int8 | fp8 | int4), DIT_RESERVE_MB, IDEO_LORA (+ IDEO_LORA_S), IDEO_ITERS
//   ideo_test sched <steps> <H> <W>   prints the engine's t values
//   ideo_test te <te> <dir>  <dir>/ids.i32 -> <dir>/ours_taps.f32 [n, 13, 4096] (TE_W / TE_A, default bf16 / bf16)
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>
#include <vector>
#include "core/os.h"
#include "runtime/runtime.h"
#include "models/ideogram_dit.h"
#include "models/qwen3vl.h"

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
  if (argc < 3) {
    fprintf(stderr, "usage: ideo_test dit|sched|te ...\n");
    return 1;
  }
  try {
    const std::string mode = argv[1];
    if (mode == "sched") {
      auto t = ideogram_times(atoi(argv[2]), atoi(argv[3]), atoi(argv[4]));
      for (float v : t) printf("%.9g ", v);
      printf("\n");
      return 0;
    }
    device_init();
    const std::string dir = argv[3];
    if (mode == "dit") {
      if (argc < 8) FAIL("ideo_test dit ckpt dir L h w t");
      const int L = atoi(argv[4]), h = atoi(argv[5]), w = atoi(argv[6]);
      const float tt = atof(argv[7]);
      IdeogramDiT dit;
      WT act = WT::BF16, wt = WT::BF16;
      const bool act_set = parse_wt(env("DIT_ACT", "auto"), act);
      WConv conv;
      conv.to = parse_wt(env("DIT_W", "native"), wt) ? wt : (act_set ? act : WT::BF16);
      Timer t;
      dit.load(argv[2], conv, (size_t)atoll(env("DIT_RESERVE_MB", "3072")) << 20);
      dit.set_act(act_set ? act : dit.native_act());
      if (getenv("IDEO_LORA")) dit.set_loras({{getenv("IDEO_LORA"), (float)atof(env("IDEO_LORA_S", "1"))}});
      LOGI("load %.0f ms, mode: %s", t.ms(), dit.mode_desc().c_str());
      const int ntaps = 13, TF = dit.text_features();
      DBuf taps = upload(readv<float>(dir + "/taps.f32", (size_t)L * TF));
      DBuf x = upload(readv<float>(dir + "/x.f32", (size_t)h * w * 128));
      std::vector<std::pair<int, int>> grids;
      {
        std::ifstream g(dir + "/ref_grids.txt");
        int a, b;
        while (g >> a >> b) grids.push_back({a, b});
      }
      int R = 0;
      for (auto& g : grids) R += g.first * g.second;
      DBuf refs = R ? upload(readv<float>(dir + "/refs.f32", (size_t)R * 512)) : DBuf();
      t.reset();
      IdeoCond c;
      dit.prepare_cond(taps.as<float>(), L, ntaps, R ? refs.as<float>() : nullptr, grids, h, w, c);
      sync();
      LOGI("conditioning %.1f ms", t.ms());
      writev(dir + "/ours_cond.f32", download<float>(c.rows.get(), (size_t)(L + R) * dit.dim()));
      DBuf v((size_t)h * w * 128 * 4);
      const int iters = atoi(env("IDEO_ITERS", "3"));
      for (int it = 0; it < iters; it++) {
        t.reset();
        IdeogramDiT::Item item;
        item.x = x.as<float>(); item.h = h; item.w = w; item.t = tt; item.c = &c; item.v_out = v.as<float>();
        dit.forward_batch({item});
        sync();
        LOGI("step %.1f ms", t.ms());
      }
      writev(dir + "/" + env("DIT_OUT", "ours_v.f32"), download<float>(v.get(), (size_t)h * w * 128));
    } else if (mode == "te") {
      Qwen3VL m;
      WT tw = WT::BF16, ta = WT::BF16;
      parse_wt(env("TE_W", "bf16"), tw);
      parse_wt(env("TE_A", "bf16"), ta);
      m.load(argv[2], WConv{tw}, false, (size_t)atoll(env("TE_BUDGET_MB", "100000")) << 20);
      m.set_precision(StagePrec{tw, ta});
      std::vector<int> taps;
      {
        std::stringstream ss(env("TE_TAPS", "1,4,7,10,13,16,19,22,25,28,31,34,36"));
        std::string tok;
        while (std::getline(ss, tok, ','))
          if (!tok.empty()) taps.push_back(atoi(tok.c_str()));
      }
      std::ifstream f(dir + "/ids.i32", std::ios::binary | std::ios::ate);
      if (!f) FAIL("cannot read ids.i32");
      const size_t n = (size_t)f.tellg() / 4;
      auto ids = readv<int>(dir + "/ids.i32", n);
      DBuf o;
      for (int it = atoi(env("TE_ITERS", "1")); it > 0; it--) {
        Timer t;
        o = m.encode_taps(ids, taps);
        sync();
        LOGI("taps %.1f ms (%s)", t.ms(), m.mode_desc().c_str());
      }
      writev(dir + "/" + env("TE_OUT", "ours_taps.f32"), download<float>(o.get(), n * taps.size() * m.cfg().hidden));
    } else {
      FAIL("unknown mode %s", mode.c_str());
    }
  } catch (std::exception& e) {
    fprintf(stderr, "error: %s\n", e.what());
    return 1;
  }
  return 0;
}
