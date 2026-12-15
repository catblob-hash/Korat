// MOSS-Image DiT check: moss_test <dit.safetensors> <dir> <L> <h> <w> <sigma> [ref_mode hr wr]
// Reads <dir>/txt.f32 [L,4096], <dir>/x.f32 [h*w,128], and for a ref_mode (isolated | isolated_text_start |
// in_sequence) <dir>/ref.f32 [hr*wr,128]; writes <dir>/$DIT_OUT (default ours_v.f32).
// Env: DIT_ACT / DIT_W / DIT_ATTN / DIT_RESERVE_MB as dit_test, MOSS_SKIP="22,24" (skipped blocks),
// MOSS_LORA=path (MOSS_LORA_S strength), MOSS_CTRL=1 reads <dir>/ctrl.f32 [h*w, in_channels-128],
// MOSS_BIAS=path of an fp32 per-text-token key bias [L].
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>
#include <vector>
#include "core/os.h"
#include "runtime/runtime.h"
#include "runtime/datapath/datapath.h"
#include "models/moss_dit.h"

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

int main(int argc, char** argv) {
  korat::os::init();
  if (argc < 7) {
    fprintf(stderr, "usage: moss_test dit.safetensors dir L h w sigma [ref_mode hr wr]\n");
    return 1;
  }
  try {
    device_init();
    const std::string dir = argv[2];
    const int L = atoi(argv[3]), h = atoi(argv[4]), w = atoi(argv[5]);
    const float sigma = atof(argv[6]);
    MossDiT::RefMode mode = MossDiT::RefMode::None;
    int hr = 0, wr = 0;
    if (argc >= 10) {
      const std::string m = argv[7];
      if (m == "isolated") mode = MossDiT::RefMode::Isolated;
      else if (m == "isolated_text_start") mode = MossDiT::RefMode::IsolatedTextStart;
      else if (m == "in_sequence") mode = MossDiT::RefMode::InSequence;
      hr = atoi(argv[8]);
      wr = atoi(argv[9]);
    }
    MossDiT dit;
    WT act = WT::BF16, wt = WT::BF16;
    const bool act_set = parse_wt(env("DIT_ACT", "auto"), act);
    WConv conv;
    conv.to = parse_wt(env("DIT_W", "native"), wt) ? wt : (act_set ? act : WT::BF16);
    dit.load(argv[1], conv, (size_t)atoll(env("DIT_RESERVE_MB", "3072")) << 20);
    dit.set_act(act_set ? act : dit.native_act());
    dit.set_attn8(!strcmp(env("DIT_ATTN", "bf16"), "int8"));
    if (getenv("MOSS_LORA")) dit.set_loras({{getenv("MOSS_LORA"), (float)atof(env("MOSS_LORA_S", "1"))}});
    LOGI("mode: %s, %d input channels", dit.mode_desc().c_str(), dit.in_channels());
    std::set<int> skip;
    {
      std::stringstream ss(env("MOSS_SKIP", ""));
      std::string tok;
      while (std::getline(ss, tok, ','))
        if (!tok.empty()) skip.insert(atoi(tok.c_str()));
    }
    DBuf txt = upload(readf(dir + "/txt.f32", (size_t)L * 4096));
    DBuf x = upload(readf(dir + "/x.f32", (size_t)h * w * 128));
    DBuf ref, ctrl;
    std::vector<MossRef> refs;
    if (mode != MossDiT::RefMode::None) {
      ref = upload(readf(dir + "/ref.f32", (size_t)hr * wr * 128));
      refs.push_back({ref.as<float>(), hr, wr});
    }
    if (getenv("MOSS_CTRL")) ctrl = upload(readf(dir + "/ctrl.f32", (size_t)h * w * (dit.in_channels() - 128)));
    else if (dit.in_channels() > 128) {
      ctrl = DBuf((size_t)h * w * (dit.in_channels() - 128) * 4);
      ctrl.zero();
    }
    std::vector<float> bias;
    if (getenv("MOSS_BIAS")) bias = readf(getenv("MOSS_BIAS"), L);
    Timer t;
    MossCond c;
    dit.prepare_cond(txt.as<float>(), L, h, w, mode, refs, bias, c);
    MossRefKV rkv;
    const bool iso = mode == MossDiT::RefMode::Isolated || mode == MossDiT::RefMode::IsolatedTextStart;
    if (iso) dit.build_ref_kv(refs, rkv);
    sync();
    LOGI("cond + refs %.1f ms", t.ms());
    DBuf v((size_t)h * w * 128 * 4);
    const int iters = atoi(env("MOSS_ITERS", "3"));
    for (int it = 0; it < iters; it++) {
      t.reset();
      dit.forward(x.as<float>(), ctrl ? ctrl.as<float>() : nullptr, h, w, sigma, c, refs, iso ? &rkv : nullptr, skip,
                  v.as<float>());
      sync();
      LOGI("step %.1f ms", t.ms());
    }
    auto hv = download<float>(v.get(), (size_t)h * w * 128);
    std::ofstream(dir + "/" + env("DIT_OUT", "ours_v.f32"), std::ios::binary).write((const char*)hv.data(), hv.size() * 4);
    // official schedule for reference
    if (getenv("MOSS_SIGMAS")) {
      auto s = moss_sigmas(atoi(getenv("MOSS_SIGMAS")), 5.f);
      std::string o;
      for (float f : s) o += strf("%.9g ", f);
      LOGI("sigmas: %s", o.c_str());
    }
  } catch (std::exception& e) {
    LOGE("%s", e.what());
    return 1;
  }
  return 0;
}
