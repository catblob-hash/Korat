// DiT check tool: dit_test <dit.safetensors> <dir> <Lt> <slot> <hr> <wr> <h> <w> <sigma>
// Reads <dir>/txt.f32 [Lt,4096], <dir>/ref.f32 [hr*wr,64], <dir>/x.f32 [h*w,64]; writes <dir>/$DIT_OUT
// (default ours_v.f32). Precision: DIT_ACT = auto|bf16|fp16|int8|fp8|int4, DIT_W = native|bf16|fp16|int8|fp8|int4
// (storage of 16-bit checkpoint weights; native follows DIT_ACT), DIT_RESERVE_MB (VRAM kept free, default 4096).
// Optional trailing args `lora strength`; KORAT_LORA_MERGE=0 keeps a LoRA on 16-bit weights as a runtime branch.
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <vector>
#include "core/os.h"
#include "runtime/runtime.h"
#include "runtime/datapath/datapath.h"
#include "models/qwen_dit.h"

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
  return v;
}

int main(int argc, char** argv) {
  korat::os::init();
  if (argc < 10) {
    fprintf(stderr, "usage: dit_test dit.safetensors dir Lt slot hr wr h w sigma [lora strength]\n");
    return 1;
  }
  try {
    device_init();
    const std::string dir = argv[2];
    const int Lt = atoi(argv[3]), slot = atoi(argv[4]), hr = atoi(argv[5]), wr = atoi(argv[6]);
    const int h = atoi(argv[7]), w = atoi(argv[8]);
    const float sigma = atof(argv[9]);
    QwenImageDiT dit;
    WT act = WT::BF16, wt = WT::BF16;
    const bool act_set = parse_wt(env("DIT_ACT", "auto"), act);
    WConv conv;
    conv.to = parse_wt(env("DIT_W", "native"), wt) ? wt : (act_set ? act : WT::BF16);
    dit.load(argv[1], conv, (size_t)atoll(env("DIT_RESERVE_MB", "4096")) << 20);
    dit.set_act(act_set ? act : dit.native_act());
    dit.set_attn8(!strcmp(env("DIT_ATTN", "bf16"), "int8"));
    LOGI("mode: %s", dit.mode_desc().c_str());
    if (argc >= 12) dit.set_loras({{argv[10], (float)atof(argv[11])}});
    DBuf txt = upload(readf(dir + "/txt.f32", (size_t)Lt * 4096));
    DBuf ref = upload(readf(dir + "/ref.f32", (size_t)hr * wr * 64));
    DBuf x = upload(readf(dir + "/x.f32", (size_t)h * w * 64));
    DitPrefix pre;
    Timer t;
    std::vector<DitRef> refs;
    if (hr > 0) refs.push_back({ref.as<float>(), hr, wr});
    dit.build_prefix(txt.as<float>(), Lt, {slot}, refs, h, w, pre);
    sync();
    LOGI("prefix (%d tokens) %.1f ms", pre.P, t.ms());
    DBuf v((size_t)h * w * 64 * 4);
    for (int it = 0; it < 3; it++) {
      t.reset();
      dit.forward(x.as<float>(), h, w, sigma, pre, v.as<float>());
      sync();
      LOGI("step %.1f ms", t.ms());
    }
    auto hv = download<float>(v.get(), (size_t)h * w * 64);
    std::ofstream(dir + "/" + env("DIT_OUT", "ours_v.f32"), std::ios::binary).write((const char*)hv.data(), hv.size() * 4);
  } catch (std::exception& e) {
    LOGE("%s", e.what());
    return 1;
  }
  return 0;
}
