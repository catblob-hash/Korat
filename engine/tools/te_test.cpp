// Text-encoder / generation check: te_test <qwen3vl|qwen3.5 .safetensors> <dir> [gen N]
// Reads <dir>/ids.i32, optional <dir>/img.rgb + <dir>/img.txt ("W H"); writes <dir>/ours_h.f32 ([n, hidden]).
// With "gen N": greedy-generates N tokens and writes <dir>/ours_gen.i32.
// TE_FINAL_NORM=1 applies the final norm (MOSS-Image / HF last_hidden_state); TE_W / TE_A = weight storage of 16-bit
// layers / activation type (bf16 | fp16 | int8 | fp8 | int4; default int8 / bf16), TE_PREC=w8a8 | w8a16 (older name);
// TE_BUDGET_MB = VRAM for resident layers (the rest stream from the file); TE_SEQ=<MB> then parks the layers, brings
// <MB> of them back, runs a promote that moves nothing, parks again, encoding after each step (must match the first).
// GGUF models: TE_MMPROJ = the mmproj file of the vision tower (default: one named *mmproj* next to the model).
#include <cstdio>
#include <fstream>
#include <vector>
#include "core/os.h"
#include "runtime/runtime.h"
#include "runtime/datapath/datapath.h"
#include "models/qwen3vl.h"

using namespace korat;

int main(int argc, char** argv) {
  korat::os::init();
  if (argc < 3) {
    fprintf(stderr, "usage: te_test model.safetensors dir [gen N]\n");
    return 1;
  }
  try {
    device_init();
    const std::string dir = argv[2];
    const bool gen = argc >= 5 && std::string(argv[3]) == "gen";
    Qwen3VL m;
    if (const char* mp = getenv("TE_MMPROJ")) m.set_mmproj(mp);  // GGUF: the vision tower's mmproj file
    auto wt = [](const char* e, WT def) {
      if (!e || !*e) return def;
      const std::string v = e;
      if (v == "bf16") return WT::BF16;
      if (v == "fp16") return WT::F16;
      if (v == "int8") return WT::I8;
      if (v == "fp8") return WT::FP8;
      if (v == "int4") return WT::I4;
      FAIL("unknown type %s", e);
    };
    StagePrec p{WT::I8, WT::BF16};
    if (getenv("TE_PREC") && std::string(getenv("TE_PREC")) == "w8a8") p.a = WT::I8;
    p.w = wt(getenv("TE_W"), *p.w);
    p.a = wt(getenv("TE_A"), *p.a);
    m.set_precision(p);
    const size_t budget = getenv("TE_BUDGET_MB") ? (size_t)atoll(getenv("TE_BUDGET_MB")) << 20 : SIZE_MAX;
    m.load(argv[1], p.conv(), gen, budget);
    const bool fn = getenv("TE_FINAL_NORM") && std::string(getenv("TE_FINAL_NORM")) == "1";
    std::ifstream fi(dir + "/ids.i32", std::ios::binary | std::ios::ate);
    const size_t n = fi.tellg() / 4;
    fi.seekg(0);
    std::vector<int> ids(n);
    fi.read((char*)ids.data(), n * 4);
    std::vector<VLImage> imgs;
    std::ifstream ft(dir + "/img.txt");
    if (ft) {
      VLImage im;
      ft >> im.w >> im.h;
      im.rgb.resize((size_t)im.w * im.h * 3);
      std::ifstream(dir + "/img.rgb", std::ios::binary).read((char*)im.rgb.data(), im.rgb.size());
      imgs.push_back(std::move(im));
    }
    Timer t;
    if (gen) {
      Qwen3VL::GenParams gp;
      gp.max_new_tokens = atoi(argv[4]);
      gp.temperature = 0.f;
      gp.stop_ids = m.cfg().hybrid ? std::vector<int>{248046, 248044} : std::vector<int>{151645, 151643};
      std::vector<int> out;
      int cnt = m.generate(ids, imgs, gp, [&](int id) { out.push_back(id); return true; });
      LOGI("generated %d tokens in %.0f ms", cnt, t.ms());
      std::ofstream(dir + "/ours_gen.i32", std::ios::binary).write((const char*)out.data(), out.size() * 4);
      return 0;
    }
    DBuf h = m.encode(ids, imgs, fn);
    LOGI("encode %zu tokens: %.1f ms", n, t.ms());
    t.reset();
    h = m.encode(ids, imgs, fn);
    LOGI("encode (warm): %.1f ms, %s", t.ms(), m.mode_desc().c_str());
    auto hv = download<float>(h.get(), n * m.cfg().hidden);
    std::ofstream(dir + "/ours_h.f32", std::ios::binary).write((const char*)hv.data(), hv.size() * 4);
    if (getenv("TE_SEQ")) {  // the image engine's placement moves between encodes; every encode must match the first
      auto check = [&](const char* what) {
        DBuf g = m.encode(ids, imgs, fn);
        auto gv = download<float>(g.get(), n * m.cfg().hidden);
        LOGI("%s: %s, %d of %d layers streamed", what, gv == hv ? "same" : "DIFFERENT", m.weights().n_streamed(), m.cfg().layers);
        if (gv != hv) FAIL("%s: the encoding changed", what);
      };
      m.park();
      check("parked");
      m.weights().promote((size_t)atoll(getenv("TE_SEQ")) << 20);
      check("promoted");
      m.weights().promote(0);  // no room: moves nothing (stops the prefetch of the next pass's first layers)
      check("after a promote that moved nothing");
      m.park();
      check("parked again");
      check("again");
    }
  } catch (std::exception& e) {
    LOGE("%s", e.what());
    return 1;
  }
  return 0;
}
