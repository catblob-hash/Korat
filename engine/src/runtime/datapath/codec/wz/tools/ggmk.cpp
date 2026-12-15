// Test GGUF for wz: the same real weights (a bf16 blob from synth_quant.py) quantised by ggml to every ggml weight
// type, one GGUF holding "<TYPE>.<name>" tensors. IQ types get an all-ones importance matrix (real files use a
// calibrated one; the code statistics are what matter here).
//
//   ggmk SRC_DIR OUT.gguf [--max-elems N (default 1e8 per type)] [--types Q4_0,IQ2_XXS,...] [--threads 12]
//
// Build (links llama.cpp's ggml-base):
//   g++ -O2 -std=c++17 ggmk.cpp -I $LLAMA/ggml/include $BUILD/ggml/src/libggml-base.a -lpthread -lm -o ggmk
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#include "ggml.h"
#include "gguf.h"

struct Src {
  std::string name;
  int64_t rows = 0, cols = 0, off = 0;
};

static float bf16_to_f32(uint16_t h) {
  uint32_t u = (uint32_t)h << 16;
  float f;
  memcpy(&f, &u, 4);
  return f;
}

int main(int argc, char** argv) {
  if (argc < 3) {
    fprintf(stderr, "usage: ggmk SRC_DIR OUT.gguf [--max-elems N] [--types A,B] [--threads N]\n");
    return 1;
  }
  const std::string dir = argv[1], out = argv[2];
  double max_elems = 1e8;
  int threads = 12;
  std::string types_arg;
  for (int i = 3; i < argc; i++) {
    const std::string a = argv[i];
    if (a == "--max-elems" && i + 1 < argc) max_elems = atof(argv[++i]);
    else if (a == "--types" && i + 1 < argc) types_arg = argv[++i];
    else if (a == "--threads" && i + 1 < argc) threads = atoi(argv[++i]);
  }
  std::vector<Src> src;
  {
    std::ifstream f(dir + "/src_bf16.idx");
    std::string line;
    while (std::getline(f, line)) {
      std::istringstream ss(line);
      Src s;
      if (ss >> s.name >> s.rows >> s.cols >> s.off) src.push_back(s);
    }
  }
  // pick tensors in order while they fit the element budget
  std::vector<Src> pick;
  double n = 0;
  for (const Src& s : src) {
    if (n + (double)s.rows * s.cols > max_elems && !pick.empty()) continue;
    pick.push_back(s);
    n += (double)s.rows * s.cols;
  }
  FILE* bf = fopen((dir + "/src_bf16.bin").c_str(), "rb");
  if (!bf || pick.empty()) {
    fprintf(stderr, "no source\n");
    return 1;
  }
  std::vector<std::vector<float>> f32(pick.size());
  for (size_t i = 0; i < pick.size(); i++) {
    std::vector<uint16_t> h((size_t)pick[i].rows * pick[i].cols);
    fseek(bf, (int64_t)pick[i].off, SEEK_SET);
    if (fread(h.data(), 2, h.size(), bf) != h.size()) return 1;
    f32[i].resize(h.size());
    for (size_t j = 0; j < h.size(); j++) f32[i][j] = bf16_to_f32(h[j]);
  }
  fclose(bf);
  printf("%zu tensors, %.1f M elements per type\n", pick.size(), n / 1e6);

  std::vector<ggml_type> types = {GGML_TYPE_F16,    GGML_TYPE_BF16,   GGML_TYPE_Q4_0,   GGML_TYPE_Q4_1,  GGML_TYPE_Q5_0,
                                  GGML_TYPE_Q5_1,   GGML_TYPE_Q8_0,   GGML_TYPE_Q2_K,   GGML_TYPE_Q3_K,  GGML_TYPE_Q4_K,
                                  GGML_TYPE_Q5_K,   GGML_TYPE_Q6_K,   GGML_TYPE_IQ2_XXS, GGML_TYPE_IQ2_XS, GGML_TYPE_IQ3_XXS,
                                  GGML_TYPE_IQ1_S,  GGML_TYPE_IQ4_NL, GGML_TYPE_IQ3_S,  GGML_TYPE_IQ2_S, GGML_TYPE_IQ4_XS,
                                  GGML_TYPE_IQ1_M,  GGML_TYPE_TQ1_0,  GGML_TYPE_TQ2_0,  GGML_TYPE_MXFP4, GGML_TYPE_NVFP4,
                                  GGML_TYPE_Q1_0,   GGML_TYPE_Q2_0};
  if (!types_arg.empty()) {
    std::vector<ggml_type> keep;
    std::stringstream ss(types_arg);
    std::string t;
    while (std::getline(ss, t, ','))
      for (int k = 0; k < GGML_TYPE_COUNT; k++)
        if (ggml_type_name((ggml_type)k) && strcasecmp(ggml_type_name((ggml_type)k), t.c_str()) == 0) keep.push_back((ggml_type)k);
    types = keep;
  }

  ggml_init_params ip = {(size_t)(types.size() * pick.size() + 16) * ggml_tensor_overhead(), nullptr, true};
  ggml_context* ctx = ggml_init(ip);
  gguf_context* g = gguf_init_empty();
  gguf_set_val_str(g, "general.architecture", "wz-test");
  std::vector<std::vector<uint8_t>> bufs;
  bufs.reserve(types.size() * pick.size());
  for (ggml_type ty : types) {
    ggml_quantize_init(ty);
    size_t tb = 0;
    for (size_t i = 0; i < pick.size(); i++) {
      const int64_t rows = pick[i].rows, cols = pick[i].cols;
      if (cols % ggml_blck_size(ty)) continue;
      const size_t rs = ggml_row_size(ty, cols);
      bufs.emplace_back(rs * rows);
      std::vector<uint8_t>& b = bufs.back();
      std::vector<float> imat(cols, 1.0f);
      const float* im = (ty >= GGML_TYPE_IQ2_XXS && ty <= GGML_TYPE_IQ1_M) ? imat.data() : nullptr;
      std::vector<std::thread> th;
      const int nt = std::max(1, threads);
      for (int t = 0; t < nt; t++) {
        const int64_t r0 = rows * t / nt, r1 = rows * (t + 1) / nt;
        if (r1 <= r0) continue;
        th.emplace_back([&, r0, r1] {
          ggml_quantize_chunk(ty, f32[i].data(), b.data(), r0 * cols, r1 - r0, cols, im);
        });
      }
      for (auto& x : th) x.join();
      ggml_tensor* t = ggml_new_tensor_2d(ctx, ty, cols, rows);
      ggml_set_name(t, (std::string(ggml_type_name(ty)) + "." + pick[i].name).substr(0, GGML_MAX_NAME - 1).c_str());
      t->data = b.data();
      gguf_add_tensor(g, t);
      tb += b.size();
    }
    printf("%-8s %8.1f MB\n", ggml_type_name(ty), tb / 1e6);
    fflush(stdout);
  }
  if (!gguf_write_to_file(g, out.c_str(), false)) {
    fprintf(stderr, "write failed\n");
    return 1;
  }
  printf("wrote %s\n", out.c_str());
  gguf_free(g);
  ggml_free(ctx);
  ggml_quantize_free();
  return 0;
}
