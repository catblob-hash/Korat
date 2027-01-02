// What the jobs of Wan's transformer share (engine_wan.cpp, engine_scail.cpp): what a file is, latents <-> token rows, schedules, pictures and raw videos.
#pragma once
#include <algorithm>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include "models/wan_names.h"
#include "pipeline/engine.h"
#include "pipeline/engine_util.h"

namespace korat {

std::vector<float> job_sigmas(const json& job, const std::function<std::vector<float>()>& from_scheduler);  // (engine.cpp)

// A Wan transformer's sizes, from its file's list of tensors
struct WanInfo {
  int cin = 0, cout = 0, D = 0, blocks = 0;
  bool sees = false;     // a cross-attention to a picture's CLIP rows
  int mask = 0;          // channels of a mask embedding (SCAIL-2: 28)
  bool small = false;    // the blocks' weights are stored in 8 bits or fewer and stay so: LoRAs run beside them
};
inline WanInfo wan_info(const std::string& path) {
  SafeTensors st(path);
  if (!WanDiT::is_wan(st)) FAIL("%s is not a Wan DiT", path.c_str());
  wan_dit_names(st);
  std::string P;
  for (const char* p : {"", "model.diffusion_model.", "diffusion_model.", "model."})
    if (st.has(std::string(p) + "patch_embedding.weight")) { P = p; break; }
  WanInfo I;
  const TInfo &e = st.info(P + "patch_embedding.weight"), &h = st.info(P + "head.head.weight");
  I.D = (int)e.shape[0];
  I.cin = (int)e.shape[1];
  I.cout = (int)(h.shape[0] / 4);
  while (st.has(P + strf("blocks.%d.modulation", I.blocks))) I.blocks++;
  I.sees = st.has(P + "blocks.0.cross_attn.norm_k_img.weight");
  if (const TInfo* m = st.find(P + "patch_embedding_mask.weight")) I.mask = (int)m->shape[1];
  if (const TInfo* w = st.find(P + "blocks.0.ffn.0.weight")) I.small = w->dt != DT::BF16 && w->dt != DT::F16 && w->dt != DT::F32 && !weight_remade(st, P + "blocks.0.ffn.0");
  return I;
}

inline void wan_dump(const char* name, const std::vector<float>& v) {
  if (const char* dd = getenv("KORAT_DUMP_DIR"))
    std::ofstream(strf("%s/%s", dd, name), std::ios::binary).write((const char*)v.data(), v.size() * 4);
}
// [T][h][w][C] <-> token rows [T (h / 2)(w / 2)][4 C]: a patch as (row, column, channel)
inline std::vector<float> wan_to_rows(const std::vector<float>& z, int T, int h, int w, int C) {
  std::vector<float> r(z.size());
  float* o = r.data();
  for (int t = 0; t < T; t++)
    for (int y = 0; y < h; y += 2)
      for (int x = 0; x < w; x += 2)
        for (int p = 0; p < 4; p++, o += C) memcpy(o, z.data() + (((size_t)t * h + y + p / 2) * w + x + p % 2) * C, (size_t)C * 4);
  return r;
}
inline std::vector<float> wan_from_rows(const std::vector<float>& r, int T, int h, int w, int C) {
  std::vector<float> z(r.size());
  const float* i = r.data();
  for (int t = 0; t < T; t++)
    for (int y = 0; y < h; y += 2)
      for (int x = 0; x < w; x += 2)
        for (int p = 0; p < 4; p++, i += C) memcpy(z.data() + (((size_t)t * h + y + p / 2) * w + x + p % 2) * C, i, (size_t)C * 4);
  return z;
}
// Wan's own grids: evenly spaced from `from` (0.999 for its UniPC, 1 for its DPM-Solver++) towards 0, shifted once; the model is told whole timesteps of 1000
inline std::vector<float> wan_sigmas(int n, float shift, double from) {
  std::vector<float> s;
  for (int i = 0; i < n; i++) {
    const double u = from * (1.0 - (double)i / n);
    s.push_back((float)(shift * u / (1 + (shift - 1) * u)));
  }
  s.push_back(0.f);
  return s;
}
inline double wan_grid_from(const std::string& sampler) { return sampler == "unipc" ? 0.999 : 1.0; }

// an RGBA picture over white as [H][W][3] in [-1, 1]
inline std::vector<float> wan_pixels(const RGBAImage& im) {
  std::vector<float> p((size_t)im.w * im.h * 3);
  for (size_t i = 0; i < (size_t)im.w * im.h; i++) {
    const int a = im.px[i * 4 + 3];
    for (int c = 0; c < 3; c++) p[i * 3 + c] = (im.px[i * 4 + c] * a + 255 * (255 - a)) / 255.f / 127.5f - 1.f;
  }
  return p;
}
inline std::vector<uint8_t> wan_rgb(const RGBAImage& im) {
  std::vector<uint8_t> p((size_t)im.w * im.h * 3);
  for (size_t i = 0; i < (size_t)im.w * im.h; i++) {
    const int a = im.px[i * 4 + 3];
    for (int c = 0; c < 3; c++) p[i * 3 + c] = (uint8_t)((im.px[i * 4 + c] * a + 255 * (255 - a) + 127) / 255);
  }
  return p;
}
inline RGBAImage wan_picture(const json& j) { return load_rgba(j.at("path").get<std::string>(), j.at("w").get<int>(), j.at("h").get<int>()); }

// {path, w, h, frames}: a file of raw RGB8 frames
struct RawVideo {
  std::ifstream f;
  std::string path;
  int W = 0, H = 0, n = 0;
  size_t bytes() const { return (size_t)W * H * 3; }
  explicit RawVideo(const json& v) : path(v.at("path").get<std::string>()), W(v.at("w").get<int>()), H(v.at("h").get<int>()), n(v.at("frames").get<int>()) {
    if (W < 1 || H < 1 || n < 1) FAIL("a video of %d frames of %dx%d", n, W, H);
    f.open(std::filesystem::u8path(path), std::ios::binary | std::ios::ate);
    if (!f) FAIL("cannot read video %s", path.c_str());
    if ((size_t)f.tellg() != bytes() * n) FAIL("video %s: expected %d frames of %dx%d", path.c_str(), n, W, H);
  }
  std::vector<uint8_t> at(int i) {
    std::vector<uint8_t> px(bytes());
    f.seekg((std::streamoff)bytes() * i);
    f.read((char*)px.data(), px.size());
    if ((size_t)f.gcount() != px.size()) FAIL("%s ends before frame %d", path.c_str(), i);
    return px;
  }
};

inline std::vector<LoraSpec> wan_loras(const json& M, const char* key) {
  std::vector<LoraSpec> v;
  if (M.contains(key))
    for (auto& l : M[key]) {
      v.push_back({l.at("path").get<std::string>(), l.value("strength", 1.f)});
      if (l.contains("blocks") && l["blocks"].is_array())  // (strengths of single blocks: [first, last, weight])
        for (auto& b : l["blocks"]) v.back().blocks.push_back({b.at(0).get<int>(), b.at(1).get<int>(), b.at(2).get<float>()});
    }
  return v;
}

// working memory of a video VAE pass: bytes a pixel of a frame, its frame caches included (the least free VRAM a pass ran
// in, `wvae_test` with WVAE_FREE: decode 7792..8423 with the Wan2.2 VAE, 8929..9158 with the 2.1; encode 1471 for the 2.2's
// one frame, 7382..7478 for the 2.1's video)
inline size_t wan_vae_work(bool v22, bool encode, int W, int H) {
  return (size_t)W * H * (encode ? (v22 ? 1600 : 7700) : (v22 ? 8600 : 9400)) + (128ull << 20);
}
// Working memory of a pass of `rows` rows: bytes a row (scratch of the widest moment, measured) and the feed-forward's chunk; every kept K / V of
// n rows of text or picture
inline size_t wan_pass_work(const WanInfo& I, int rows) { return (size_t)rows * ((size_t)I.D * 15 + 4 * (I.cin + I.cout) * 4) + (640ull << 20); }
// ... and what LoRAs beside the weights add: a linear's input a second time, in bf16, twice over between two of them, and x A^T (1.8 GiB at 95920 rows, rank 320; two of rank 256 have 1536 ranks beside QKV)
inline size_t wan_tail_work(const WanInfo& I, int rows, const std::vector<LoraSpec>& loras, const std::string& dit) {
  return I.small && !active_loras(loras).empty() ? (size_t)rows * (I.D * 4 + std::max<size_t>(2048, (size_t)WanDiT::tails_of(dit, loras).ranks * 2)) : 0;
}
inline size_t wan_kv_bytes(const WanInfo& I, int n) { return (size_t)I.blocks * n * I.D * 4; }

}  // namespace korat
