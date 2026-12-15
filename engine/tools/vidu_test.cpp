// Vidu S3 checks (compare with tools/ref/vidu_ref.py):
//   vidu_test gemm <M> <N> <K> <G>   grouped W8A8 GEMM (and the activation quantisation) against a CPU reference
//                                     of the official Triton kernels: must be bit-identical
//   vidu_test edit <backbone> <dir> <gh> <gw> <chunks>
//       reads <dir>/caption.f32 [Lc][3584] (Lc from the size), <dir>/refs.f32 + ref_grids.txt, <dir>/source.f32
//       [chunks][gh*gw][48], <dir>/noise.f32 [chunks][gh*gw][48]; writes <dir>/$VIDU_OUT (default ours_out.f32)
//   vidu_test avatar <backbone> <dir> <gh> <gw> <chunks>
//       reads caption.f32, head.f32 [gh*gw][48], audio.f32 [8 + 25 (chunks - 1)][832], noise.f32
//       [chunks - 1][3 gh gw][48], optional refs.f32 + ref_grids.txt; writes ours_out.f32 (the body chunks)
//   env VIDU_ACT (int8 | bf16), VIDU_W (bf16 | int8 | fp8 ... for bf16 checkpoints)
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <random>
#include <filesystem>
#include <vector>
#include "core/os.h"
#include "runtime/runtime.h"
#include "runtime/ops.h"
#include "models/vidu_mini.h"
#include "models/vidu_pro.h"
#include "models/vidu_refiner.h"
#include "models/wan_video_vae.h"
#include "models/vidu_audio.h"
#include "models/t5gemma.h"
#include "pipeline/torch_rng.h"
#include <type_traits>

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
static size_t fsize(const std::string& p) {
  std::error_code ec;
  const auto n = std::filesystem::file_size(p, ec);
  if (ec) FAIL("cannot stat %s", p.c_str());
  return (size_t)n;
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

static int gemm_check(int M, int N, int K, int G) {
  std::mt19937 rng(5);
  std::normal_distribution<float> nd(0.f, 1.f);
  std::vector<bf16_t> x((size_t)M * K);
  for (auto& v : x) v = f2bf(nd(rng) * (1.f + 3.f * (rng() % 7 == 0)));
  std::vector<int8_t> w((size_t)N * K);
  for (auto& v : w) v = (int8_t)((int)(rng() % 255) - 127);
  const int KG = K / G;
  std::vector<float> sw((size_t)N * KG), swt((size_t)KG * N);
  for (int n = 0; n < N; n++)
    for (int g = 0; g < KG; g++) sw[(size_t)n * KG + g] = swt[(size_t)g * N + n] = 1e-4f * (1.f + (rng() % 1000) / 100.f);
  // CPU reference of quantize_groups + grouped_matmul
  std::vector<int8_t> q((size_t)M * K);
  std::vector<float> sx((size_t)M * KG);
  for (int m = 0; m < M; m++)
    for (int g = 0; g < KG; g++) {
      float am = 0.f;
      for (int j = 0; j < G; j++) am = std::max(am, std::fabs(bf2f(x[(size_t)m * K + g * G + j])));
      const float sc = std::max(am, 1e-6f) * (1.0f / 127.0f);
      sx[(size_t)m * KG + g] = sc;
      for (int j = 0; j < G; j++) {
        float v = std::nearbyint(bf2f(x[(size_t)m * K + g * G + j]) / sc);
        v = std::min(std::max(v, -127.f), 127.f);
        q[(size_t)m * K + g * G + j] = (int8_t)v;
      }
    }
  std::vector<bf16_t> ref((size_t)M * N);
  const bool check = (double)M * N * K < 3e9;
  for (int m = 0; m < (check ? M : 0); m++)
    for (int n = 0; n < N; n++) {
      float acc = 0.f;
      for (int g = 0; g < KG; g++) {
        int d = 0;
        for (int j = 0; j < G; j++) d += (int)q[(size_t)m * K + g * G + j] * (int)w[(size_t)n * K + g * G + j];
        acc = std::fma((float)d, sx[(size_t)m * KG + g] * sw[(size_t)n * KG + g], acc);
      }
      ref[(size_t)m * N + n] = f2bf(acc);
    }
  DBuf dx = upload(x), dw = upload(w), dswt = upload(swt), dq((size_t)M * K), ds((size_t)M * KG * 4), dout((size_t)M * N * 2);
  kern::vidu::quant_g(dx.as<bf16_t>(), K, M, K, G, dq.as<int8_t>(), K, ds.as<float>(), st_main());
  kern::vidu::gemm_i8g(dq.as<int8_t>(), K, ds.as<float>(), dw.as<int8_t>(), K, dswt.as<float>(), M, N, K, G, dout.as<bf16_t>(), N,
                       st_main());
  sync();
  const auto gq = download<int8_t>(dq.get(), q.size());
  const auto gs = download<float>(ds.get(), sx.size());
  const auto go = download<bf16_t>(dout.get(), ref.size());
  size_t bq = 0, bs = 0, bo = 0;
  for (size_t i = 0; i < q.size(); i++) bq += gq[i] != q[i];
  for (size_t i = 0; i < sx.size(); i++) bs += gs[i] != sx[i];
  for (size_t i = 0; check && i < ref.size(); i++) bo += go[i] != ref[i];
  printf("gemm M %d N %d K %d G %d: quant codes differ %zu / %zu, scales %zu / %zu, outputs %zu / %zu\n", M, N, K, G, bq, q.size(),
         bs, sx.size(), bo, ref.size());
  // timing
  hipEvent_t a, b;
  (void)hipEventCreate(&a);
  (void)hipEventCreate(&b);
  (void)hipEventRecord(a, st_main());
  const int it = 20;
  for (int i = 0; i < it; i++)
    kern::vidu::gemm_i8g(dq.as<int8_t>(), K, ds.as<float>(), dw.as<int8_t>(), K, dswt.as<float>(), M, N, K, G, dout.as<bf16_t>(),
                         N, st_main());
  (void)hipEventRecord(b, st_main());
  (void)hipEventSynchronize(b);
  float ms = 0;
  (void)hipEventElapsedTime(&ms, a, b);
  ms /= it;
  printf("gemm %.3f ms, %.1f TOPS\n", ms, 2.0 * M * N * K / ms / 1e9);
  return bq || bs || bo ? 1 : 0;
}

// W4A8: CPU model of the official quantize_rows + packed_matmul (and the grouped form with E experts, rows routed
// round robin), against kern::vidu::quant_smooth + gemm_w4a8
static int w4a8_check(int M, int N, int K, int E) {
  std::mt19937 rng(11);
  std::normal_distribution<float> nd(0.f, 1.f);
  const int Kp = (K + 127) / 128 * 128;
  std::vector<bf16_t> x((size_t)M * K);
  for (auto& v : x) v = f2bf(nd(rng) * (1.f + 3.f * (rng() % 9 == 0)));
  std::vector<uint8_t> w((size_t)E * N * Kp / 2), gs((size_t)E * N * Kp / 16);
  for (auto& v : w) v = (uint8_t)(rng() & 255);
  for (auto& v : gs) v = (uint8_t)(1 + rng() % 18);
  std::vector<float> cs((size_t)E * N), inv((size_t)E * Kp, 0.f);
  for (auto& v : cs) v = 1e-4f * (0.5f + (rng() % 1000) / 1000.f);
  for (int e = 0; e < E; e++)
    for (int k = 0; k < K; k++) inv[(size_t)e * Kp + k] = 0.25f + (rng() % 1000) / 500.f;
  // routing (grouped): row r of the dispatched order is token tok[r] for expert ex[r]
  std::vector<int> tok, ex;
  std::vector<int4> tiles;
  if (E == 1) {
    for (int m = 0; m < M; m++) { tok.push_back(m); ex.push_back(0); }
  } else {
    for (int e = 0; e < E; e++) {
      const int r0 = (int)tok.size();
      for (int m = 0; m < M; m++)
        if ((m * 7 + e * 3) % E < 3) { tok.push_back(m); ex.push_back(e); }
      for (int r = r0; r < (int)tok.size(); r += 128) tiles.push_back(make_int4(e, r, std::min((int)tok.size(), r + 128), 0));
    }
  }
  const int R = (int)tok.size();
  std::vector<int8_t> q((size_t)R * Kp, 0);
  std::vector<float> rs(R);
  for (int r = 0; r < R; r++) {
    float am = 0.f;
    std::vector<float> v(K);
    for (int k = 0; k < K; k++) {
      v[k] = bf2f(x[(size_t)tok[r] * K + k]) * inv[(size_t)ex[r] * Kp + k];
      am = std::max(am, std::fabs(v[k]));
    }
    const float sc = std::max(am, 1e-8f) * (1.0f / 127.0f);
    rs[r] = sc;
    for (int k = 0; k < K; k++) q[(size_t)r * Kp + k] = (int8_t)std::min(std::max(std::nearbyint(v[k] / sc), -127.f), 127.f);
  }
  std::vector<bf16_t> ref((size_t)R * N);
  for (int r = 0; r < R; r++)
    for (int n = 0; n < N; n++) {
      const size_t wn = (size_t)ex[r] * N + n;
      int acc = 0;
      for (int k = 0; k < Kp; k++) {
        const uint8_t byte = w[wn * (Kp / 2) + (k / 128) * 64 + k % 64];
        const int nib = ((k % 128) / 64 ? byte >> 4 : byte) & 15;
        const int mag = (nib & 7) * gs[wn * (Kp / 16) + k / 16];
        acc += (int)q[(size_t)r * Kp + k] * ((nib & 8) ? -mag : mag);
      }
      ref[(size_t)r * N + n] = f2bf(((float)acc * rs[r]) * cs[wn]);
    }
  DBuf dx = upload(x), dw = upload(w), dg = upload(gs), dc = upload(cs), di = upload(inv), dt = upload(tok), de = upload(ex);
  DBuf dq((size_t)R * Kp), ds((size_t)R * 4), dout((size_t)R * N * 2), dtl = tiles.empty() ? DBuf() : upload(tiles);
  kern::vidu::quant_smooth(dx.as<bf16_t>(), K, R, dt.as<int>(), de.as<int>(), di.as<float>(), K, Kp, dq.as<int8_t>(), ds.as<float>(),
                           st_main());
  auto run = [&]() {
    kern::vidu::gemm_w4a8(dq.as<int8_t>(), ds.as<float>(), R, dw.as<uint8_t>(), dg.as<uint8_t>(), dc.as<float>(), (int64_t)N * Kp / 2,
                          (int64_t)N * Kp / 16, N, N, Kp, E == 1 ? nullptr : dtl.as<int4>(), (int)tiles.size(), dout.as<bf16_t>(), N,
                          st_main());
  };
  run();
  sync();
  const auto gq = download<int8_t>(dq.get(), q.size());
  const auto gs2 = download<float>(ds.get(), rs.size());
  const auto go = download<bf16_t>(dout.get(), ref.size());
  size_t bq = 0, bs = 0, bo = 0;
  for (size_t i = 0; i < q.size(); i++) bq += gq[i] != q[i];
  for (size_t i = 0; i < rs.size(); i++) bs += gs2[i] != rs[i];
  for (size_t i = 0; i < ref.size(); i++) bo += go[i] != ref[i];
  printf("w4a8 M %d N %d K %d (Kp %d) experts %d rows %d: quant codes differ %zu / %zu, scales %zu / %zu, outputs %zu / %zu\n", M, N,
         K, Kp, E, R, bq, q.size(), bs, rs.size(), bo, ref.size());
  return bq || bs || bo ? 1 : 0;
}

// one backbone (ViduMini or ViduPro) over the inputs vidu_ref.py dumped
template <class Model>
static std::vector<float> run(Model& m, const std::string& mode, const std::string& dir, int gh, int gw, int chunks) {
  const int T = gh * gw;
  Timer t;
  const int TD = m.text_dim();
  const size_t cb = fsize(dir + "/caption.f32");
  const int Lc = (int)(cb / 4 / TD);
  DBuf cap = upload(readv<float>(dir + "/caption.f32", (size_t)Lc * TD));
  std::vector<std::pair<int, int>> grids;
  {
    std::ifstream g(dir + "/ref_grids.txt");
    int a, b;
    while (g >> a >> b) grids.push_back({a, b});
  }
  int R = 0;
  for (auto& g : grids) R += g.first * g.second;
  DBuf refs = R ? upload(readv<float>(dir + "/refs.f32", (size_t)R * 48)) : DBuf();
  std::vector<const float*> rp;
  {
    size_t off = 0;
    for (auto& g : grids) { rp.push_back(refs.as<float>() + off); off += (size_t)g.first * g.second * 48; }
  }
  std::vector<float> outv;
  if (mode == "edit") {
    DBuf src = upload(readv<float>(dir + "/source.f32", (size_t)chunks * T * 48));
    DBuf noise = upload(readv<float>(dir + "/noise.f32", (size_t)chunks * T * 48));
    DBuf out((size_t)chunks * T * 48 * 4);
    t.reset();
    m.edit_prefill(cap.as<float>(), Lc, rp, grids, gh, gw);
    LOGI("prefill %.0f ms", t.ms());
    for (int c = 0; c < chunks; c++) {
      t.reset();
      m.edit_chunk(src.as<float>() + (size_t)c * T * 48, noise.as<float>() + (size_t)c * T * 48, out.as<float>() + (size_t)c * T * 48);
      LOGI("chunk %d %.0f ms", c, t.ms());
    }
    outv = download<float>(out.get(), (size_t)chunks * T * 48);
  } else if (mode == "avatar") {
    const int A = m.audio_dim();
    DBuf head = upload(readv<float>(dir + "/head.f32", (size_t)T * 48));
    DBuf audio = upload(readv<float>(dir + "/audio.f32", (size_t)(8 + 25 * (chunks - 1)) * A));
    DBuf noise = upload(readv<float>(dir + "/noise.f32", (size_t)(chunks - 1) * 3 * T * 48));
    DBuf out((size_t)std::max(chunks - 1, 1) * 3 * T * 48 * 4);
    t.reset();
    m.avatar_prompt(cap.as<float>(), Lc);
    m.avatar_refs(rp, grids);
    m.avatar_prefill(head.as<float>(), gh, gw, audio.as<float>());
    LOGI("prefill %.0f ms", t.ms());
    for (int c = 1; c < chunks; c++) {
      t.reset();
      m.avatar_chunk(audio.as<float>() + (size_t)(8 + 25 * (c - 1)) * A, noise.as<float>() + (size_t)(c - 1) * 3 * T * 48,
                     out.as<float>() + (size_t)(c - 1) * 3 * T * 48);
      LOGI("chunk %d %.0f ms", c, t.ms());
    }
    outv = download<float>(out.get(), (size_t)(chunks - 1) * 3 * T * 48);
  } else {
    FAIL("unknown mode %s", mode.c_str());
  }
  if constexpr (std::is_same_v<Model, ViduPro>) LOGI("expert reads waited %.2f s in all", m.expert_read_seconds());
  return outv;
}

// refiner windows over the inputs vidu_ref.py refiner dumped: lr.f32 [frames][h][w][48], windows.txt (frames per window),
// refs.f32 [windows][2h][2w][48] (the reference latent per window; Editing's first window none), dac.f32 [rows][64],
// noise.f32 (the official draws, new frames one after another); writes the refined frames one after another
static std::vector<float> run_refiner(ViduRefiner& m, const std::string& dir, int h, int w) {
  std::vector<int> wins;
  {
    std::ifstream f(dir + "/windows.txt");
    int v;
    while (f >> v) wins.push_back(v);
  }
  int frames = 0;
  for (int v : wins) frames += v;
  const int64_t hw = (int64_t)h * w, HW = 4 * hw;
  const bool avatar = m.task() == ViduRefiner::Task::Avatar;
  const int nref = avatar ? (int)wins.size() : (int)wins.size() - 1;
  DBuf lr = upload(readv<float>(dir + "/lr.f32", (size_t)frames * hw * 48));
  DBuf refs = nref ? upload(readv<float>(dir + "/refs.f32", (size_t)nref * HW * 48)) : DBuf();
  const size_t nzn = fsize(dir + "/noise.f32") / 4;
  DBuf noise = upload(readv<float>(dir + "/noise.f32", nzn));
  const size_t dacn = avatar ? fsize(dir + "/dac.f32") / 4 : 0;
  DBuf dac = dacn ? upload(readv<float>(dir + "/dac.f32", dacn)) : DBuf();
  DBuf out((size_t)(frames + 1) * HW * 48 * 4);
  int64_t f0 = 0, o0 = 0, nz0 = 0, d0 = 0;
  for (size_t i = 0; i < wins.size(); i++) {
    const int F = wins[i];
    const int body = avatar ? F - (i == 0 ? 1 : 0) : F;
    const int A = avatar ? (int)std::lround(25.0 * body / 3) : 0;
    const float* ref = avatar ? refs.as<float>() + (int64_t)i * HW * 48 : i ? refs.as<float>() + (int64_t)(i - 1) * HW * 48 : nullptr;
    Timer t;
    const int n = m.refine(lr.as<float>() + f0 * hw * 48, F, h, w, ref, avatar ? dac.as<float>() + d0 * 64 : nullptr, A,
                           noise.as<float>() + nz0, 42, out.as<float>() + o0 * HW * 48);
    LOGI("window %zu: %d frames in, %d out, %.0f ms", i, F, n, t.ms());
    const int nnew = avatar && i == 0 ? F - 1 : F;
    nz0 += (int64_t)nnew * HW * 48;
    f0 += F;
    o0 += n;
    d0 += A;
  }
  return download<float>(out.get(), (size_t)o0 * HW * 48);
}

int main(int argc, char** argv) {
  korat::os::init();
  try {
    if (argc < 2) FAIL("usage: vidu_test gemm|edit|avatar ...");
    const std::string mode = argv[1];
    device_init();
    if (mode == "gemm") {
      if (argc < 6) FAIL("vidu_test gemm M N K G");
      return gemm_check(atoi(argv[2]), atoi(argv[3]), atoi(argv[4]), atoi(argv[5]));
    }
    if (mode == "ls") {  // tensors of any checkpoint the engine opens: name dtype shape sum(f64)
      if (argc < 3) FAIL("vidu_test ls file");
      SafeTensors st(argv[2]);
      double total = 0;
      for (auto& [name, t] : st.all()) {
        double s = 0;
        if (t.dt == DT::F32 || t.dt == DT::BF16 || t.dt == DT::F16)
          for (float v : st.to_f32(name)) s += v;
        total += s;
        std::string shp;
        for (auto d : t.shape) shp += strf("%s%lld", shp.empty() ? "" : ",", (long long)d);
        printf("%s %d [%s] %.6e\n", name.c_str(), (int)t.dt, shp.c_str(), s);
      }
      printf("%zu tensors, total %.9e\n", st.all().size(), total);
      return 0;
    }
    if (mode == "vae-enc") {  // vae-enc <vae> <dir> T H W [single]: px.f32 -> ours_lat.f32
      if (argc < 7) FAIL("vidu_test vae-enc vae dir T H W [single]");
      const std::string dir = argv[3];
      const int T = atoi(argv[4]), H = atoi(argv[5]), W = atoi(argv[6]);
      const bool single = argc > 7 && atoi(argv[7]);
      WanVideoVAE v;
      v.load(argv[2], "", true, false);
      const std::vector<float> px = readv<float>(dir + "/px.f32", (size_t)T * H * W * 3);
      Timer t;
      const std::vector<float> lat = v.encode(px.data(), T, H, W, single);
      LOGI("encode %dx%dx%d: %.0f ms", T, W, H, t.ms());
      writev(dir + "/ours_lat.f32", lat);
      return 0;
    }
    if (mode == "randn") {  // randn <seed> <n> <calls> <out>: TorchCpuGen draws, call after call
      if (argc < 6) FAIL("vidu_test randn seed n calls out");
      TorchCpuGen g(strtoull(argv[2], nullptr, 10));
      const size_t n = (size_t)atoll(argv[3]);
      std::vector<float> all, v(n);
      for (int c = 0; c < atoi(argv[4]); c++) {
        g.randn(v.data(), n);
        all.insert(all.end(), v.begin(), v.end());
      }
      writev(argv[5], all);
      return 0;
    }
    if (mode == "t5") {  // t5 <path> <dir> [w=bf16|i8|f8...] [a=bf16|i8] [budget GiB]: ids.i32 -> ours_text.f32 [n][hidden]
      if (argc < 4) FAIL("vidu_test t5 path dir [w] [a] [budget_gib]");
      const std::string dir = argv[3];
      WT w = WT::BF16, a = WT::BF16;
      if (argc > 4 && !parse_wt(argv[4], w)) FAIL("bad weight type %s", argv[4]);
      if (argc > 5 && !parse_wt(argv[5], a)) FAIL("bad activation type %s", argv[5]);
      const size_t budget = argc > 6 ? (size_t)(atof(argv[6]) * 1073741824.0) : SIZE_MAX;
      const size_t n = fsize(dir + "/ids.i32") / 4;
      const std::vector<int> ids = readv<int>(dir + "/ids.i32", n);
      T5GemmaEncoder te;
      te.load(argv[2], WConv{w}, a, budget);
      std::vector<float> h;
      for (int r = 0; r < 2; r++) {
        Timer t;
        h = te.encode(ids);
        LOGI("T5Gemma %zu tokens: %.0f ms (%s)", n, t.ms(), te.mode_desc().c_str());
      }
      writev(dir + "/ours_text.f32", h);
      return 0;
    }
    if (mode == "audio") {  // audio <audio_vae> <wav2vec2> <dir> duration: wave.f32 [2][L] -> ours_audio.f32 [T][832]
      if (argc < 6) FAIL("vidu_test audio audio_vae wav2vec2 dir duration");
      const std::string dir = argv[4];
      const double dur = atof(argv[5]);
      const size_t n = fsize(dir + "/wave.f32") / 4;
      const std::vector<float> w = readv<float>(dir + "/wave.f32", n);
      DacEncoder dac;
      Wav2Vec2 w2v;
      dac.load(argv[2]);
      w2v.load(argv[3]);
      Timer t;
      const std::vector<float> a = vidu_avatar_audio(dac, w2v, w.data(), (int64_t)(n / 2), dur);
      LOGI("avatar audio %.1f s: %zu tokens, %.0f ms", dur, a.size() / 832, t.ms());
      writev(dir + "/ours_audio.f32", a);
      return 0;
    }
    if (mode == "vae-dec") {  // vae-dec <vae> <light> <dir> h w chunks: lat.f32 -> ours_frames.f32
      if (argc < 8) FAIL("vidu_test vae-dec vae light dir h w 2,1,1");
      const std::string dir = argv[4];
      const int h = atoi(argv[5]), w = atoi(argv[6]);
      std::vector<int> chunks;
      for (const char* c = argv[7]; *c;) {
        chunks.push_back(atoi(c));
        while (*c && *c != ',') c++;
        if (*c) c++;
      }
      int n = 0;
      for (int c : chunks) n += c;
      WanVideoVAE v;
      v.load(argv[2], argv[3], false, true);
      const std::vector<float> lat = readv<float>(dir + "/lat.f32", (size_t)n * h * w * 48);
      std::vector<float> out;
      v.decode_begin();
      int f0 = 0;
      for (int c : chunks) {
        Timer t;
        const int m = v.decode_chunk(lat.data() + (size_t)f0 * h * w * 48, c, h, w, out);
        LOGI("chunk %d latent frames -> %d frames, %.0f ms", c, m, t.ms());
        f0 += c;
      }
      v.decode_end();
      writev(dir + "/ours_frames.f32", out);
      return 0;
    }
    if (mode == "w4a8") {
      if (argc < 6) FAIL("vidu_test w4a8 M N K [experts]");
      return w4a8_check(atoi(argv[2]), atoi(argv[3]), atoi(argv[4]), argc > 5 ? atoi(argv[5]) : 1);
    }
    if (argc < 7) FAIL("vidu_test %s backbone dir gh gw chunks", mode.c_str());
    const std::string dir = argv[3];
    const int gh = atoi(argv[4]), gw = atoi(argv[5]), chunks = atoi(argv[6]);
    WT act = WT::I8, w = WT::BF16;
    const bool act_set = parse_wt(env("VIDU_ACT", "int8"), act);
    WConv conv;
    conv.to = parse_wt(env("VIDU_W", "bf16"), w) ? w : WT::BF16;
    std::vector<float> outv;
    if (mode == "refine") {
      ViduRefiner m;
      Timer t;
      m.load(argv[2], conv, act_set ? act : WT::I8, 0);
      LOGI("load %.0f ms: %s", t.ms(), m.mode_desc().c_str());
      outv = run_refiner(m, dir, gh, gw);
    } else if (SafeTensors(argv[2]).has("vidu_blocks.1.x_mlp.router.gate.weight")) {
      ViduPro m;
      Timer t;
      m.load(argv[2], conv, WT::I8, 0);
      LOGI("load %.0f ms: %s", t.ms(), m.mode_desc().c_str());
      outv = run(m, mode, dir, gh, gw, chunks);
    } else {
      ViduMini m;
      Timer t;
      // the engine's reserve for the kept chunks' K / V and work (pipeline/engine_vidu.cpp)
      m.load(argv[2], conv, act_set ? act : WT::I8, (size_t)gh * gw * 4 * 400000 + (2048ull << 20));
      LOGI("load %.0f ms: %s", t.ms(), m.mode_desc().c_str());
      outv = run(m, mode, dir, gh, gw, chunks);
    }
    writev(dir + "/" + env("VIDU_OUT", "ours_out.f32"), outv);
    return 0;
  } catch (const std::exception& e) {
    fprintf(stderr, "error: %s\n", e.what());
    return 1;
  }
}
