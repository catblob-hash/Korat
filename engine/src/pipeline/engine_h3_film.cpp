// MiniMax H3's videos with sound: words alone, first and last pictures, references, guides at any moment, a pass over a latent that is there already, masks, control networks, windows.
// Official MiniMaxH3 pipeline (diffusers): [text | references | audio (2 x Ta rows, left then right) | video], text rows on the video timestep, two Euler schedules from one
// linspace(1, 0, NFE + 1) (video shift 12, audio shift 3) in the "blend" form, no CFG (every H3 checkpoint is guidance-distilled). What the makers do not have follows ComfyUI

//
// Job fields: "frames" (snapped up to 17n + 5), "steps" (NFE, 8 for turbo merges), "shift" (12), "audio_shift" (3), "schedule" (instead of steps: places from 1 to 0 on the clock
//   before the shifts), "sigmas" (instead of either: the video's own, behind the shift), "denoise" (0 .. 1: the last `steps` of a schedule so much longer), "from" (its first steps left
//   out), "sampler" (euler; the others of pipeline/sampling.cpp: the sound rides along on the video's clock), "cfg" with "uncond" (as "cond"), "guidance" (pipeline/guidance.h),
// "models": {"dit", "te", "vae" (video VAE), "audio_vae", "loras"}, "output_video" (raw RGB8 frames), "output_audio" (raw f32
// interleaved stereo at 32 kHz); or "output_value": the latents stay here ("h3av", decoded by vae_decode).
// What it is given beside the prompt (one kind or the other; "models": "vae" and "audio_vae" hold the encoders too):
// (the release has two transformers: transformer/ for words alone and first / last pictures, transformer_ref/, Comfy-Org's *_ref2va_*, for references; which file is the caller's)
//   "first", "last": {path, w, h}   RGBA pictures the video begins / ends with (fl2va), of the video's size (the makers: the first one given stretched to it, LANCZOS; the other
//        scaled to cover it, LANCZOS, sizes and offsets rounded as round(w s), (w' - W) / 2, the middle cut out)
//   "guides": [{"image": {path, w, h} | "video": {path, w, h, frames}, "sound": {path, samples}, "frame": i}]   the same at any frame i of the video (below 0: from its end): a
//        picture, a clip of 17 n + 5 frames, a sound from there on, or a clip with its sound; of the video's size. With references too
//   "refs": [..]                    references in the order the prompt names them (ref2va; the makers: at most 9 pictures, 3 videos, 3 sounds, 12 in all, not sounds alone):
//        {"image": {path, w, h}}                                   RGBA. The makers: short side 2048 whatever it was, both sides rounded to 32, LANCZOS, no limit to the area; 1:4 .. 4:1
//        {"video": {path, w, h, frames}, "sound": {path, samples}} raw RGB8 at 24 frames a second, 17 n + 5 frames (whole ones dropped or doubled: frame i from slot
//             floor(i 24 / fps + 0.5) on; at most as many as the video made, then down to 17 n + 5), at the canvas of its own shape (the same rule as the video's: short side 768,
//             at most 768 x 1344 pixels, sides multiples of 32, LANCZOS); its sound track, if it has one
//        {"value": id}                                             a video this engine made (its latent, without the sound)
//        {"sound": {path, samples}}                                raw fp32, interleaved stereo at 32 kHz (mono twice), cut at the length of the video made
//   "cond": {"tokens", "tags", "seen"}: what the prompt says of them, in the same order, each piece tokenised by itself and put in front of the prompt:
//        a picture (also first, last)  "<Picture i>: " <|vision_start|> n x <|image_pad|> <|vision_end|>
//        a sound, or a video's track   "<Audio j>: "      (in front of its video)
//        a video                       "<Video k>: " and for every two frames read "<0.2 seconds>" <|vision_start|> n x <|video_pad|> <|vision_end|>
//        tags: 0 for the vision blocks' tokens (start and end too), 1 for the rest. seen: what the text encoder looks at, in the order of its blocks: pictures {path, w, h} (RGBA,
//        n = w h / 1024; Qwen2VLImageProcessor's sizes: multiples of 32, 65536 .. 16777216 pixels) and videos {path, w, h, frames} (raw RGB8, 2 frames a second: frame
//        round(12 m), the last one twice if they are odd; Qwen3VLVideoProcessor's sizes: multiples of 32, 4096 .. 25165824 pixels over all frames). A block's time is the
//        mean of its two frames' m / 2, one decimal, halves to even
//   "init": {"value": id | "video": {path, w, h, frames}, "sound": {path, samples},      what the pass starts from: a latent this engine made, or a video of the same frames
//            "upscaler": {"path", "tier"},      where it is smaller than the video: a latent upscaler (models/h3_upscaler.h); without one bilinear. A Steppe one (models/steppe_film.h;
//                                               the keys of latent_upscale): the video is 2 or 4 times as large then
//            "mask": {path, w, h, frames},      raw u8 a pixel, of the video's size: how much of it is made anew (255 all, 0 nothing: such rows stay as they are)
//            "sound_strength": 0 .. 1,          the same for the sound (0: it stays; without a sound to start from: 1)
//            "silent": true}                    the model hears silence for it; the video keeps it (Open-H3-Regenerate-2K-IC)
//        A schedule that begins below 1 mixes it with noise; one from 1 on needs it for a mask or the sound alone
//   "preview_path", "preview_every", "preview_vae"   a look at a step's result: a frame in the middle, by the tiny decoder (models/h3_tiny.h)
//   "controls": [{"path", "video": {path, w, h, frames}, "mask": {..}, "init": {..}, "strength", "start", "end"}]   control networks (models/h3_control.h): the control video, a
//        mask of what is made anew with the video behind it (inpainting), all of the video's size (fewer frames: the last one stays); start, end: the part of the schedule, 0 .. 1
//   "windows": {"frames" (124), "overlap" (39), "fuse" ("pyramid" | "flat" | "linear"), "freenoise" (true), "tile": [w, h], "tile_overlap" (128)}   long or large videos in
//        overlapping parts, whose velocities are averaged at every step: as many frames at a time (17 n + 5), as large a part of the picture
#include <algorithm>
#include <cmath>
#include <cstring>
#include <fstream>
#include <numeric>
#include <set>
#include "models/h3_control.h"
#include "models/h3_names.h"
#include "models/h3_upscaler.h"
#include "models/h3_video_enc.h"
#include "models/steppe_film.h"
#include "pipeline/dit_controls.h"
#include "pipeline/engine.h"
#include "pipeline/engine_util.h"
#include "pipeline/guidance.h"
#include "pipeline/h3_rows.h"
#include "pipeline/wan_run.h"

namespace korat {

namespace {
constexpr int kFpt[5] = {1, 4, 4, 4, 4};           // frames a latent frame stands for, by its place in its group of 17
constexpr double kPerFrame = 5.0 / 3.0;            // of the common clock (one of it: a latent frame of the sound)
int frames_at(int k) {                             // the frame latent frame k begins at
  int f = k / 5 * 17;
  for (int i = 0; i < k % 5; i++) f += kFpt[i];
  return f;
}
int latents_of(int F) { return (F - 5) / 17 * 5 + 2; }

// {path, w, h, frames}: a file of raw u8 values, one a pixel
struct RawMask {
  std::ifstream f;
  int W, H, n;
  explicit RawMask(const json& v) : W(v.at("w").get<int>()), H(v.at("h").get<int>()), n(v.value("frames", 1)) {
    const std::string path = v.at("path").get<std::string>();
    f.open(std::filesystem::u8path(path), std::ios::binary | std::ios::ate);
    if (!f || (size_t)f.tellg() != (size_t)W * H * n || !n) FAIL("mask %s: expected %d frames of %dx%d, a byte a pixel", path.c_str(), n, W, H);
  }
  std::vector<uint8_t> at(int i) {
    std::vector<uint8_t> px((size_t)W * H);
    f.seekg((std::streamoff)px.size() * std::min(i, n - 1));
    f.read((char*)px.data(), px.size());
    return px;
  }
};

// frames of a file read once
struct Frames {
  std::function<std::vector<uint8_t>(int)> get;
  std::map<int, std::vector<uint8_t>> kept;  // (the tiles of a video VAE read a clip's frames again and again)
  const uint8_t* operator()(int i) {
    if (auto it = kept.find(i); it != kept.end()) return it->second.data();
    if (kept.size() >= 400) kept.clear();
    return (kept[i] = get(i)).data();
  }
};

// rows of the film a pass of the transformer sees, in its own order: rows of one strength lie behind one another
struct Rows {
  std::vector<int> at;                          // the film's row of each
  std::vector<std::pair<float, int>> runs;      // strength, how many
  bool whole = false;                           // all of the film's, in order
};
Rows rows_of(const std::vector<int>& idx, const std::vector<float>& strength, int all) {
  Rows r;
  if (strength.empty()) {
    r.at = idx;
    r.runs = {{1.f, (int)idx.size()}};
  } else {
    std::map<float, std::vector<int>, std::greater<float>> by;
    for (int i : idx) by[strength[i]].push_back(i);
    for (auto& [m, v] : by) {
      r.runs.push_back({m, (int)v.size()});
      r.at.insert(r.at.end(), v.begin(), v.end());
    }
  }
  r.whole = (int)r.at.size() == all;
  for (size_t i = 0; r.whole && i < r.at.size(); i++) r.whole = r.at[i] == (int)i;
  return r;
}
std::vector<float> take(const std::vector<float>& x, const std::vector<int>& at, int C) {
  std::vector<float> o(at.size() * C);
  for (size_t i = 0; i < at.size(); i++) std::copy_n(x.begin() + (size_t)at[i] * C, C, o.begin() + i * C);
  return o;
}
// weights of n places of a part: ComfyUI's fuse methods. lo, hi: whether there is another part on that side, overlap: in places
std::vector<float> fuse(const std::string& how, int n, bool lo, bool hi, int overlap) {
  std::vector<float> w(n, 1.f);
  for (int i = 0; i < n; i++) {
    if (how == "pyramid") w[i] = (float)std::min(i + 1, n - i);
    else if (how == "linear") {
      if (lo && i < overlap) w[i] = (float)(i + 1) / (overlap + 1);
      if (hi && n - 1 - i < overlap) w[i] = std::min(w[i], (float)(n - i) / (overlap + 1));
    }
  }
  return w;
}
// parts [a, a + len) of n, `step` apart, the last one moved back to the end
std::vector<int> parts_of(int n, int len, int step) {
  std::vector<int> s;
  if (n <= len) return {0};
  for (int a = 0;; a += step) {
    if (a + len >= n) { s.push_back(n - len); break; }
    s.push_back(a);
  }
  return s;
}
}  // namespace

std::vector<float> h3_resize(const std::vector<float>& z, int C, int T, int h, int w, int To, int ho, int wo) {
  struct Tap { int a, b; float f; };
  auto taps = [](int n, int o) {
    std::vector<Tap> t(o);
    const double s = (double)n / o;
    for (int i = 0; i < o; i++) {
      const double p = std::max(0.0, (i + 0.5) * s - 0.5);
      const int a = std::min((int)p, n - 1);
      t[i] = {a, std::min(a + 1, n - 1), (float)(p - a)};
    }
    return t;
  };
  const auto tt = taps(T, To), ty = taps(h, ho), tx = taps(w, wo);
  std::vector<float> o((size_t)C * To * ho * wo);
  each_range((size_t)C * To, 1, [&](size_t i0, size_t i1) {
    std::vector<float> m((size_t)h * w), r((size_t)ho * w);
    for (size_t i = i0; i < i1; i++) {
      const Tap& t = tt[i % To];
      const float *a = z.data() + ((i / To) * T + t.a) * h * w, *b = z.data() + ((i / To) * T + t.b) * h * w;
      for (size_t k = 0; k < m.size(); k++) m[k] = t.f == 0.f ? a[k] : a[k] * (1.f - t.f) + b[k] * t.f;
      for (int y = 0; y < ho; y++)
        for (int x = 0; x < w; x++) r[(size_t)y * w + x] = m[(size_t)ty[y].a * w + x] * (1.f - ty[y].f) + m[(size_t)ty[y].b * w + x] * ty[y].f;
      float* d = o.data() + i * ho * wo;
      for (int y = 0; y < ho; y++)
        for (int x = 0; x < wo; x++) d[(size_t)y * wo + x] = r[(size_t)y * w + tx[x].a] * (1.f - tx[x].f) + r[(size_t)y * w + tx[x].b] * tx[x].f;
    }
  });
  return o;
}

// The VAEs' encoders for one job: what is given as pixels and samples becomes the transformer's rows; kept from job to job by what it was made of
struct Engine::H3Senses {
  Engine& e;
  std::string vae, avae;
  H3VideoEncoder eye;
  H3AudioEncoder ear;

  std::vector<float> cached(const std::string& key, const std::function<std::vector<float>()>& make) {
    auto& kept = e.h3_given_;
    if (auto it = kept.find(key); it != kept.end()) return it->second;
    std::vector<float> r = make();
    while (kept.size() >= 32) kept.erase(kept.begin());
    return kept[key] = std::move(r);
  }
  void open_eye() {
    if (vae.empty()) FAIL("pictures and videos of reference need the video VAE");
    if (eye.loaded()) return;
    e.make_room((400ull << 20) + H3VideoEncoder::kWork, "h3enc");
    eye.load(vae);
  }
  datapath::WeightStream* dit() { return e.h3_.loaded() ? &e.h3_.weights() : nullptr; }

  H3Given see(Frames& frame, uint64_t hash, int n, int h, int w) {
    if (h % 32 || w % 32) FAIL("a reference of %d x %d: sides are multiples of 32", w, h);
    H3Given g;
    g.T = H3VideoEncoder::latents_for(n);
    g.h = h / 16; g.w = w / 16;
    g.n = g.T * (g.h / 2) * (g.w / 2);
    g.rows = cached(vae + strf("|%dx%dx%d|", n, h, w) + hex(hash), [&] {
      open_eye();
      std::vector<float> z;
      e.with_room("VAE encode", dit(), [&] { z = eye.encode([&](int i) { return frame(i); }, n, h, w); });
      return patchify_video(z, g.T, g.h, g.w);
    });
    return g;
  }
  H3Given picture(const json& j) {
    const std::vector<uint8_t> px = wan_rgb(wan_picture(j));
    Frames f{[&](int) { return px; }, {}};
    return see(f, fnv(px.data(), px.size()), 1, j.at("h").get<int>(), j.at("w").get<int>());
  }
  H3Given video(const json& j) {
    auto in = std::make_shared<RawVideo>(j);
    if (in->n % 17 != 5) FAIL("a reference video of %d frames: 17 n + 5", in->n);
    Frames f{[in](int i) { return in->at(i); }, {}};
    uint64_t hash = 0;
    for (int i = 0; i < in->n; i++) hash = hash * 1099511628211ull + fnv(f(i), in->bytes());
    return see(f, hash, in->n, in->H, in->W);
  }
  // most: samples at most
  H3Given sound(const json& j, size_t most) {
    const std::string path = j.at("path").get<std::string>();
    size_t n = j.at("samples").get<size_t>();
    std::ifstream f(std::filesystem::u8path(path), std::ios::binary | std::ios::ate);
    if (!f || (size_t)f.tellg() != n * 8 || !n) FAIL("sound %s: expected %zu samples of interleaved stereo", path.c_str(), n);
    n = std::min(n, most);
    std::vector<float> in(2 * n), x(2 * n);
    f.seekg(0);
    f.read((char*)in.data(), (std::streamsize)in.size() * 4);
    for (size_t i = 0; i < n; i++) x[i] = in[2 * i], x[n + i] = in[2 * i + 1];
    return hear(x);
  }
  // a sound of Ta latent frames beside a video, silence behind a shorter one: rows [2 Ta][32]
  std::vector<float> track(const json& j, int Ta) {
    const H3Given g = sound(j, (size_t)Ta * 800);
    std::vector<float> r((size_t)2 * Ta * 32, 0.f), rest;
    if (g.T < Ta) rest = hear(std::vector<float>((size_t)2 * Ta * 800, 0.f)).rows;
    for (int ch = 0; ch < 2; ch++)
      for (int k = 0; k < Ta; k++)
        std::copy_n((k < g.T ? g.rows.begin() + ((size_t)ch * g.T + k) * 32 : rest.begin() + ((size_t)ch * Ta + k) * 32), 32, r.begin() + ((size_t)ch * Ta + k) * 32);
    return r;
  }
  H3Given hear(const std::vector<float>& x) {  // [2][n]
    const size_t n = x.size() / 2;
    H3Given g;
    g.audio = true;
    g.T = (int)((n + 799) / 800);
    g.n = 2 * g.T;
    g.rows = cached(avae + "|" + hex(fnv(x.data(), x.size() * 4)), [&] {
      if (avae.empty()) FAIL("sounds of reference need the audio VAE");
      if (!ear.loaded()) {
        e.make_room(1400ull << 20, "h3enc");
        ear.load(avae);
      }
      int Ta = 0;
      std::vector<float> z, r((size_t)g.n * 32);
      e.with_room("audio VAE encode", dit(), [&] { z = ear.encode(x, Ta); });
      for (int ch = 0; ch < 2; ch++)
        for (int k = 0; k < Ta; k++)
          for (int c = 0; c < 32; c++) r[((size_t)ch * Ta + k) * 32 + c] = z[((size_t)ch * 32 + c) * Ta + k];
      return r;
    });
    return g;
  }
  // rows [T ph pw][4 x 49] for a control network: see models/h3_control.h
  std::vector<float> control(const json& j, int F, int W, int H, bool masks, bool grey) {
    const int T = latents_of(F), lh = H / 16, lw = W / 16, C = masks ? 49 : 24;
    const size_t P = (size_t)T * lh * lw;
    auto there = [&](const char* k) { return j.contains(k) && !j[k].is_null(); };
    if (!there("video") && !there("mask")) FAIL("a control network needs a control video, or a mask of what is made anew");
    if (there("mask") && !masks) FAIL("%s reads no mask: it is not for inpainting", j.at("path").get<std::string>().c_str());
    auto clip = [&](const char* k) {
      auto in = std::make_shared<RawVideo>(j.at(k));
      if (in->W != W || in->H != H) FAIL("a control network's video is %dx%d, the one that is made %dx%d", in->W, in->H, W, H);
      return in;
    };
    std::vector<float> cells((size_t)C * P, 0.f);
    uint64_t hash = 0;
    if (there("video")) {
      auto in = clip("video");
      Frames f{[in](int i) { return in->at(std::min(i, in->n - 1)); }, {}};
      for (int i = 0; i < in->n; i++) hash = hash * 1099511628211ull + fnv(f(i), in->bytes());
      const std::vector<float> z = cached("control|" + vae + strf("|%dx%dx%d|", F, H, W) + hex(hash), [&] {
        open_eye();
        std::vector<float> m;
        e.with_room("VAE encode", dit(), [&] { m = eye.mode([&](int i) { return f(i); }, F, H, W); });
        return m;
      });
      std::copy(z.begin(), z.end(), cells.begin());
    }
    if (there("mask")) {
      auto m = std::make_shared<RawMask>(j.at("mask"));
      if (m->W != W || m->H != H) FAIL("a control network's mask is %dx%d, the video %dx%d", m->W, m->H, W, H);
      Frames hole{[m](int i) {
        std::vector<uint8_t> p = m->at(i);
        for (uint8_t& v : p) v = v > 127;
        return p;
      }, {}};
      std::shared_ptr<RawVideo> in = there("init") ? clip("init") : nullptr;
      const size_t px = (size_t)W * H;
      Frames f{[&, in](int i) {
        std::vector<uint8_t> p = in ? in->at(std::min(i, in->n - 1)) : std::vector<uint8_t>(px * 3, 0);
        const uint8_t* h = hole(i);
        if (!grey)
          for (size_t k = 0; k < px; k++)
            if (h[k]) p[k * 3] = p[k * 3 + 1] = p[k * 3 + 2] = 0;
        return p;
      }, {}};
      // what is seen of the source, on the latent's grid
      std::vector<float> vis((size_t)F * lh * lw);
      hash = 0;
      for (int i = 0; i < F; i++) {
        const uint8_t* h = hole(i);
        hash = hash * 1099511628211ull + fnv(h, px);
        std::vector<float> v(px);
        for (size_t k = 0; k < px; k++) v[k] = h[k] ? 0.f : 1.f;
        const std::vector<float> s = h3_resize(v, 1, 1, H, W, 1, lh, lw);
        std::copy(s.begin(), s.end(), vis.begin() + (size_t)i * lh * lw);
      }
      vis = h3_resize(vis, 1, F, lh, lw, T, lh, lw);
      std::copy(vis.begin(), vis.end(), cells.begin() + 24 * P);
      for (int i = 0; in && i < in->n; i++) hash = hash * 1099511628211ull + fnv(f(i), px * 3);
      const std::vector<float> z = cached(strf("holes%d|", grey) + vae + strf("|%dx%dx%d|", F, H, W) + hex(hash), [&] {
        open_eye();
        std::vector<float> o;
        e.with_room("VAE encode", dit(), [&] {
          o = eye.mode([&](int i) { return f(i); }, F, H, W, grey ? std::function<const uint8_t*(int)>([&](int i) { return hole(i); }) : nullptr);
        });
        return o;
      });
      std::copy(z.begin(), z.end(), cells.begin() + 25 * P);
    }
    if (getenv("KORAT_H3_GRID"))  // tests: whole numbers
      for (float& v : cells) v = std::clamp(std::nearbyint(v), -3.f, 3.f);
    return patchify_cells(cells, C, T, lh, lw);
  }
};

// The job's "first", "last", "guides", "refs" as the model reads them: normalised latents in rows, in packed order
std::vector<Engine::H3Given> Engine::h3_given(const json& job, H3Senses& s, int W, int H, int F) {
  std::vector<H3Given> v;
  const bool ends = job.contains("first") || job.contains("last");
  const json refs = job.value("refs", json::array()), guides = job.value("guides", json::array());
  if (ends && !refs.empty()) FAIL("first and last pictures or references, not both");
  for (const char* e : {"first", "last"})
    if (job.contains(e)) {
      const json& j = job.at(e);
      if (j.at("w").get<int>() != W || j.at("h").get<int>() != H) FAIL("the %s picture is not the video's size, %d x %d", e, W, H);
      v.push_back(s.picture(j));
      v.back().anchor = e[0] == 'f' ? 1 : 2;
    }
  for (const json& j : guides) {
    int at = j.value("frame", 0), len = 1;
    if (at < 0) at += F;
    for (const char* k : {"image", "video"})
      if (j.contains(k)) {
        if (j[k].at("w").get<int>() != W || j[k].at("h").get<int>() != H) FAIL("a guide is not of the video's size, %d x %d", W, H);
        v.push_back(k[0] == 'i' ? s.picture(j[k]) : s.video(j[k]));
        v.back().anchor = 3;
        v.back().frame = at;
        if (k[0] == 'v') len = j[k].at("frames").get<int>();
      }
    if (at < 0 || at + len > F) FAIL("a guide of %d frames at frame %d does not fit a video of %d", len, at, F);
    if (j.contains("sound") && !j["sound"].is_null()) {
      const int room = (int)std::floor(std::lround(F / 24.0 * 40.0) - kPerFrame * at);
      if (room < 1) FAIL("a sound at frame %d is behind the end of the video's", at);
      v.push_back(s.sound(j["sound"], (size_t)room * 800));
      v.back().anchor = 3;
      v.back().frame = at;
    }
  }
  bool only_sounds = !refs.empty();
  const size_t most = (size_t)(F / 24.0 * 32000);  // (what is made is no longer)
  for (const json& r : refs) {
    only_sounds &= !r.contains("image") && !r.contains("video") && !r.contains("value");
    if (r.contains("image")) {
      v.push_back(s.picture(r.at("image")));
      v.back().still = true;
    } else if (r.contains("value")) {
      const auto l = latent_value(r, "h3av");
      H3Given g;
      g.T = l->T; g.h = 2 * l->h; g.w = 2 * l->w; g.n = l->T * l->h * l->w;
      g.rows = l->x;
      v.push_back(std::move(g));
    } else if (r.contains("video")) {
      if (r.contains("sound") && !r["sound"].is_null()) {
        v.push_back(s.sound(r.at("sound"), most));
        v.back().track = true;
      }
      v.push_back(s.video(r.at("video")));
    } else {
      v.push_back(s.sound(r.at("sound"), most));
    }
  }
  if (only_sounds) FAIL("sounds of reference come with a picture or a video");
  return v;
}

Engine::LatentVal Engine::h3_latent_of(const json& given, const std::string& vae, const std::string& avae) {
  if (!given.contains("video")) FAIL("a latent of MiniMax H3's, or a video to make one of");
  H3Senses senses{*this, vae, avae, {}, {}};
  H3Given g = senses.video(given["video"]);
  LatentVal v{"h3av", 96, g.h / 2, g.w / 2, std::move(g.rows)};
  v.T = g.T;
  v.frames = given["video"].at("frames").get<int>();
  v.Ta = (int)std::lround(v.frames / 24.0 * 40.0);
  if (given.contains("sound") && !given["sound"].is_null()) v.xa = senses.track(given["sound"], v.Ta);
  senses.eye.unload();
  senses.ear.unload();
  return v;
}

std::vector<H3Control*> Engine::ensure_h3_controls(const std::vector<std::string>& paths, const WConv& conv, size_t reserve) {
  std::vector<H3Control*> v;
  for (auto it = h3_ctl_.begin(); it != h3_ctl_.end();)
    if (std::find(paths.begin(), paths.end(), it->first) == paths.end()) {
      h3_.drop_nets();
      it = h3_ctl_.erase(it);
    } else {
      ++it;
    }
  for (const std::string& p : paths) {
    std::unique_ptr<H3Control>& c = h3_ctl_[p];
    if (!c) c = std::make_unique<H3Control>();
    if (!c->loaded() || !(c->conv() == conv)) {
      h3_.drop_nets();
      c->load(p, conv, reserve, h3_);
    }
    v.push_back(c.get());
  }
  return v;
}

void Engine::generate_h3_av(const json& job, const std::string& ck, const Cond& cond, const std::vector<int>& tags,
                            const std::function<void(json)>& ev, const std::atomic<bool>& cancel, json& timings, Timer& total) {
  const json& Mj = job.at("models");
  const std::string dit_path = Mj.at("dit").get<std::string>();
  const std::string vae_path = Mj.value("vae", std::string());
  const std::string avae_path = Mj.value("audio_vae", std::string());
  const json P = job.value("precision", json::object());
  const StagePrec dit_p = parse_stage(P, "dit", kAutoDefault), vae_p = parse_stage(P, "vae", kH3VaeDefault);
  const WConv dit_conv = dit_p.conv(WT::I8);
  std::optional<sched::FreeRounding> rounds_dit;  // from the weights to the end of the sampling
  const int Wd = job.at("width").get<int>(), Hd = job.at("height").get<int>();
  int F = job.value("frames", 124);
  while (F % 17 != 5) F++;
  const int T = latents_of(F), lh = Hd / 16, lw = Wd / 16, ph = lh / 2, pw = lw / 2;
  const int Ta = (int)std::lround(F / 24.0 * 40.0);  // official int(round(F / 24 * 40))
  const float shift_v = job.value("shift", 12.f), shift_a = job.value("audio_shift", 3.f);
  const int L = cond.L, Nv = T * ph * pw, Na = 2 * Ta, cell = ph * pw;

  const StepCfg cfg = parse_cfg(job, 1.f, false);
  const bool guided = cfg.on() && job.contains("uncond");
  std::pair<std::string, Cond> un;
  std::vector<int> untags;
  if (guided) {
    const json& u = job.at("uncond");
    if (is_value(u)) {
      auto v = cond_value(u, "h3");
      un = {v->key, v->c}, untags = v->tags;
    } else {
      const std::vector<int> ids = u.at("tokens").get<std::vector<int>>();
      untags = u.value("tags", std::vector<int>());
      un = h3_text(Mj.value("te", std::string()), parse_stage(P, "te", kTeDefault), ids, ev, timings, u.value("seen", json::array()));
    }
  }

  // ---- what is given: pictures, videos and sounds through the encoders ----
  Timer t;
  const json init = job.value("init", json()), controls = job.value("controls", json::array());
  H3Senses senses{*this, vae_path, avae_path, {}, {}};
  std::vector<H3Given> given;
  struct Net { std::string path; std::vector<float> rows; float strength; double start, end; H3Control* net = nullptr; };
  std::vector<Net> nets;
  std::vector<float> iv, ia, heard, mv, ma;  // the latent to start from (video rows, sound rows; what is heard instead), strengths a row (empty: 1)
  int ih = 0, iw = 0;                        // its patches, where it still has another size
  if (job.contains("first") || job.contains("last") || !job.value("refs", json::array()).empty() || !job.value("guides", json::array()).empty() || !init.is_null() || !controls.empty()) {
    ev({{"event", "stage"}, {"stage", "vae_encode"}});
    given = h3_given(job, senses, Wd, Hd, F);
    if (!init.is_null()) {
      if (init.contains("value")) {
        const auto l = latent_value(init, "h3av");
        if (l->fps > 24) FAIL("the video to start from has %d pictures a second (a doubled frame rate): it can be decoded, but the model goes on from 24 alone", l->fps);
        if (l->T != T || l->Ta != Ta) FAIL("the video to start from has %d frames, this one %d", l->frames, F);
        iv = l->x, ia = l->xa, ih = l->h, iw = l->w;
      } else if (init.contains("video")) {
        if (init["video"].at("frames").get<int>() != F) FAIL("the video to start from has %d frames, this one %d", init["video"].at("frames").get<int>(), F);
        H3Given g = senses.video(init["video"]);
        iv = std::move(g.rows), ih = g.h / 2, iw = g.w / 2;
      }
      if (init.contains("sound") && !init["sound"].is_null()) ia = senses.track(init["sound"], Ta);
      if (init.value("silent", false)) heard = senses.hear(std::vector<float>((size_t)2 * Ta * 800, 0.f)).rows;
      const float sm = init.value("sound_strength", 1.f);
      if (sm < 0.f || sm > 1.f) FAIL("sound_strength lies in 0 .. 1");
      if (sm < 1.f) {
        if (ia.empty()) FAIL("there is no sound to keep");
        ma.assign(Na, sm);
      }
      if (init.contains("mask") && !init["mask"].is_null()) {  // the most of a row's pixels and frames, in 256ths upwards (ComfyUI)
        RawMask m(init["mask"]);
        if (m.W != Wd || m.H != Hd) FAIL("the mask is %dx%d, the video %dx%d", m.W, m.H, Wd, Hd);
        if (iv.empty()) FAIL("a mask needs a video whose rest stays");
        mv.assign(Nv, 0.f);
        for (int k = 0; k < T; k++)
          for (int f = frames_at(k); f < frames_at(k) + kFpt[k % 5]; f++) {
            const std::vector<uint8_t> p = m.at(f);
            for (int y = 0; y < ph * 32; y++)
              for (int x = 0; x < pw * 32; x++) {
                float& o = mv[((size_t)k * ph + y / 32) * pw + x / 32];
                o = std::max(o, p[(size_t)y * Wd + x] / 255.f);
              }
          }
        std::set<float> levels;
        for (float& v : mv) levels.insert(v = std::ceil(v * 256.f) / 256.f);
        if (levels.size() > 8)
          for (float& v : mv) v = std::ceil(v * 8.f) / 8.f;  // (each strength is a run of rows with a time of its own)
        if (std::all_of(mv.begin(), mv.end(), [](float v) { return v == 1.f; })) mv.clear();
      }
    }
    for (const json& j : controls) {
      Net n;
      n.path = j.at("path").get<std::string>();
      n.strength = j.value("strength", 1.f);
      n.start = j.value("start", 0.0), n.end = j.value("end", 1.0);
      if (n.strength == 0.f || n.end <= n.start) continue;
      SafeTensors st(n.path);
      h3_wangp_control(st);
      if (!H3Control::is(st)) FAIL("%s is no control network of MiniMax H3", n.path.c_str());
      const std::string holes = st.meta("inpaint_masked_pixel_mode");
      n.rows = senses.control(j, F, Wd, Hd, st.info("control_proj_in.weight").shape[1] == 4 * 49, holes.empty() ? st.has("control_blocks.9.norm1.weight") : holes == "post_norm");
      h3_dump(strf("h3_control%zu.f32", nets.size()).c_str(), n.rows);
      nets.push_back(std::move(n));
    }
    senses.eye.unload();
    senses.ear.unload();
    timings["vae_encode_ms"] = t.ms();
  }
  if (!iv.empty() && (ih != ph || iw != pw)) {  // ---- another size: enlarged as a latent ----
    if (cancel) { ev({{"event", "cancelled"}}); return; }
    t.reset();
    ev({{"event", "stage"}, {"stage", "upscale"}});
    std::vector<float> z = unpatchify_video(iv, T, 2 * ih, 2 * iw);
    const json up = init.value("upscaler", json());
    if (up.is_null()) {
      z = h3_resize(z, 24, T, 2 * ih, 2 * iw, T, lh, lw);
    } else if (SteppeFilm::is(SafeTensors(up.at("path").get<std::string>()))) {
      json u = up;
      u["scale"] = lh / (2 * ih);
      if (lh != u["scale"].get<int>() * 2 * ih || lw != u["scale"].get<int>() * 2 * iw || u.value("frames", false)) FAIL("this upscaler makes a video of %d x %d 2 or 4 times as large, not %d x %d", 32 * iw, 32 * ih, Wd, Hd);
      int Tz = T, hz = 2 * ih, wz = 2 * iw;
      std::vector<float> o = h3_open(iv, T, ih, iw);
      if (!enlarge_film(u, o, Tz, hz, wz, ev, cancel, timings)) { ev({{"event", "cancelled"}}); return; }
      z = unpatchify_video(h3_fold(o, T, ph, pw), T, lh, lw);
    } else {
      const std::string path = up.at("path").get<std::string>();
      H3Upscaler u;
      make_room(1536ull << 20, "h3up");
      u.load(path);
      const size_t need = u.work_bytes(T, 2 * ih, 2 * iw, lh, lw);
      make_room(need, "h3up");
      // (the authors: past 2560 x 1440 in two passes)
      int mh = lh, mw = lw;
      if ((size_t)lh * lw > 90 * 160 && (size_t)4 * ih * iw < 90 * 160 / 2) mh = std::max(2 * ih, lh / 3 * 2 / 2 * 2), mw = std::max(2 * iw, lw / 3 * 2 / 2 * 2);
      with_room("latent upscaler", h3_.loaded() ? &h3_.weights() : nullptr, [&] {
        std::vector<float> o = u.run(z, T, 2 * ih, 2 * iw, mh, mw, up.value("tier", 1));
        if (mh != lh || mw != lw) o = u.run(o, T, mh, mw, lh, lw, up.value("tier", 1));
        z = std::move(o);
      });
    }
    iv = patchify_video(z, T, lh, lw);
    h3_dump("h3_upscaled.f32", z);
    timings["upscale_ms"] = t.ms();
  }

  // ---- windows: the parts of the film the transformer sees at a time ----
  struct Part { int t0, t1, y0, y1, x0, x1, a0, a1; std::vector<float> wt, wy, wx, wa; };
  std::vector<Part> parts;
  const json win = job.value("windows", json());
  {
    const std::string how = win.is_null() ? "flat" : win.value("fuse", std::string("pyramid"));
    if (how != "pyramid" && how != "flat" && how != "linear") FAIL("windows: fuse is pyramid, flat or linear");
    int len = T, step = T, tw = pw, th = ph, ov = 0;
    if (!win.is_null()) {
      int f = win.value("frames", 124), o = win.value("overlap", 39);
      if (f > 0) {
        if (f % 17 != 5 || o % 17 != 5 || o < 5 || f < 22) FAIL("windows of %d frames that overlap by %d: 17 n + 5 each, 22 frames at least", f, o);
        len = std::min(T, latents_of(f));
        step = std::max(5, len - std::min(latents_of(o), len - 5));
        if (len == T) step = T;
      }
      if (win.contains("tile")) {
        tw = std::min(pw, win["tile"].at(0).get<int>() / 32), th = std::min(ph, win["tile"].at(1).get<int>() / 32);
        ov = win.value("tile_overlap", 128) / 32;
        if (ov < 0 || (tw < pw && (tw < 4 || ov >= tw)) || (th < ph && (th < 4 || ov >= th))) FAIL("tiles of %d x %d that overlap by %d", tw * 32, th * 32, ov * 32);
      }
    }
    // the sound beside latent frames [t0, t1): cut where their frames begin (ComfyUI)
    auto edge = [&](int k) { return k >= T ? Ta : (int)std::lround((double)frames_at(k) * Ta / F); };
    const std::vector<int> ts = parts_of(T, len, step), ys = parts_of(ph, th, std::max(1, th - ov)), xs = parts_of(pw, tw, std::max(1, tw - ov));
    auto lap = [](const std::vector<int>& s, size_t i, int n) { return i ? s[i - 1] + n - s[i] : i + 1 < s.size() ? s[i] + n - s[i + 1] : 0; };
    for (size_t a = 0; a < ts.size(); a++)
      for (size_t b = 0; b < ys.size(); b++)
        for (size_t c = 0; c < xs.size(); c++) {
          Part p{ts[a], ts[a] + len, ys[b], ys[b] + th, xs[c], xs[c] + tw, edge(ts[a]), edge(ts[a] + len), {}, {}, {}, {}};
          p.wt = fuse(how, len, a > 0, a + 1 < ts.size(), lap(ts, a, len));
          p.wy = fuse(how, th, b > 0, b + 1 < ys.size(), lap(ys, b, th));
          p.wx = fuse(how, tw, c > 0, c + 1 < xs.size(), lap(xs, c, tw));
          p.wa = fuse(how, p.a1 - p.a0, a > 0, a + 1 < ts.size(), a ? edge(ts[a - 1] + len) - p.a0 : a + 1 < ts.size() ? p.a1 - edge(ts[a + 1]) : 0);
          parts.push_back(std::move(p));
        }
  }
  int most = 0;  // rows of a pass
  {
    int Mg = 0;
    for (const H3Given& g : given) Mg += g.n;
    for (const Part& p : parts) most = std::max(most, std::max(L, guided ? un.second.L : 0) + Mg + 2 * (p.a1 - p.a0) + (p.t1 - p.t0) * (p.y1 - p.y0) * (p.x1 - p.x0));
  }

  if (most > H3DiT::most_rows(dit_p.attn8))
    FAIL("%d x %d for %.1f s are %d rows at a time, more than the %d the attention takes: a shorter or smaller video, or windows (window_frames) or tiles (window_tile)", Wd, Hd, F / 24.0, most, H3DiT::most_rows(dit_p.attn8));

  // ---- DiT ----
  t.reset();
  if (cancel) { ev({{"event", "cancelled"}}); return; }
  ev({{"event", "stage"}, {"stage", "load_dit"}});
  const Accel accel = parse_accel(job);
  const LoraTimes lora_times = LoraTimes::of(Mj);
  std::function<void(const std::vector<LoraSpec>&)> with_loras;  // the transformer (again) with these
  // a step cache a window ("accel": engine_util.h), each going by its own rows; the guidance's stretch is the job's
  std::vector<std::unique_ptr<AccelRun>> acs;
  for (size_t k = 0; k < parts.size(); k++) acs.push_back(std::make_unique<AccelRun>(accel, 1));
  {
    std::vector<std::string> paths;
    for (const Net& n : nets)
      if (std::find(paths.begin(), paths.end(), n.path) == paths.end()) paths.push_back(n.path);
    const int two = guided ? 2 : 1;
    int widest = 0;  // the video's rows of a window: what the caches go by
    for (const Part& p : parts) widest = std::max(widest, (p.t1 - p.t0) * (p.y1 - p.y0) * (p.x1 - p.x0));
    size_t reserve = H3DiT::pass_bytes(most, dit_p.widest(H3DiT::act_of(dit_path, dit_conv)), dit_p.attn8, (int)paths.size()) + (1280ull << 20);
    const size_t kept = parts.size() * acs[0]->bytes(two, widest, most, H3DiT::D);
    // (what is kept waits in RAM where it would take the card from the blocks: a copy each way a step. KORAT_CACHE_RAM=1: always, for tests)
    static const bool ram = getenv("KORAT_CACHE_RAM") && atoi(getenv("KORAT_CACHE_RAM")) != 0;
    if (accel.cache_on() && (ram || reserve + kept > dev().total_mem / 3 * 2)) {
      for (auto& a : acs) a->cache.host = true;
      reserve += two * (parts.size() * accel.segments() * StepCache::pass_bytes(widest, 0, H3DiT::D) + 2 * StepCache::transient_bytes(widest, H3DiT::D)) + (64ull << 20);
    } else reserve += kept;
    size_t slots = 0;
    for (const std::string& p : paths) slots += 2 * H3Control::load_bytes(p, dit_conv.whole()) + (192ull << 20) + (512ull << 20);
    rounds_dit.emplace(dit_p.free);
    with_loras = [this, paths, reserve, slots, most, dit_path, &dit_conv, &dit_p, &nets](const std::vector<LoraSpec>& loras) {
      ensure_h3(dit_path, dit_conv, dit_p.a, dit_p.attn8, reserve + slots, loras, most);
      const std::vector<H3Control*> c = ensure_h3_controls(paths, dit_conv.whole(), reserve);
      for (Net& n : nets) n.net = c[std::find(paths.begin(), paths.end(), n.path) - paths.begin()];
    };
    with_loras(lora_times.first());
  }
  if (lora_times.timed() && h3_.hops()) FAIL("a LoRA with one of its own for every step has no part of the schedule");
  timings["dit_mode"] = h3_.mode_desc();
  timings["dit_load_ms"] = t.ms();
  if (!h3_.has_audio()) FAIL("%s has no audio stream", dit_path.c_str());

  // ---- schedules: torch.linspace(1, 0, n) fp32, shifted, per modality ----
  std::vector<float> base, sv, sgA;
  auto shifted = [](float b, float s) { return s * b / (1.f + (s - 1.f) * b); };
  const std::vector<float>& own = h3_.own_schedule();
  int nsteps = job.value("steps", 8);
  auto falls = [&](const std::vector<float>& b) {
    bool ok = b.size() > 1 && b[0] <= 1.f && b[0] > 0.f && b.back() == 0.f;
    for (size_t i = 1; i < b.size(); i++) ok &= b[i] < b[i - 1];
    if (!ok) FAIL("a schedule falls from 1 to 0");
  };
  if (job.contains("sigmas")) {
    sv = job.at("sigmas").get<std::vector<float>>();
    falls(sv);
    for (float s : sv) base.push_back(s / (shift_v + s * (1.f - shift_v)));
    for (float b : base) sgA.push_back(shifted(b, shift_a));
  } else {
    const std::string how = job.value("scheduler", std::string("official"));
    const bool chosen = !how.empty() && how != "official";
    if (job.contains("schedule")) {  // places on the unshifted clock (a distilled LoRA's own)
      base = job.at("schedule").get<std::vector<float>>();
      falls(base);
    } else if (!chosen && !own.empty() && (nsteps <= 0 || nsteps == (int)own.size() - 1)) {
      base = own;
    } else {
      nsteps = std::max(1, nsteps);
      const float d = job.value("denoise", 1.f);
      if (d <= 0.f || d > 1.f) FAIL("denoise lies above 0 and up to 1");
      const int n = (int)(nsteps / d) + 1;
      if (chosen) {
        // one of the image models' schedules (sampling.h) over the video's shift; the sound keeps step on the same clock
        ScheduleParams sp;
        sp.scheduler = how;
        sp.steps = n - 1;
        sp.mu = std::log(shift_v);
        for (float s : make_sigmas(sp, 0)) base.push_back(s / (shift_v + s * (1.f - shift_v)));
        falls(base);
      } else {
        base.resize(n);
        const float step = (0.f - 1.f) / (float)(n - 1);
        for (int i = 0; i < n; i++) base[i] = i < n / 2 ? 1.f + step * (float)i : 0.f - step * (float)(n - 1 - i);
      }
      if (d < 1.f && (int)base.size() > nsteps + 1) base.erase(base.begin(), base.end() - (nsteps + 1));
    }
    const int from = job.value("from", 0);
    if (from < 0 || from + 1 >= (int)base.size()) FAIL("the first %d of %zu steps cannot be left out", from, base.size() - 1);
    base.erase(base.begin(), base.begin() + from);
    auto grid = [&](float s) {
      std::vector<float> g;
      for (float b : base)
        if (const float v = shifted(b, s); g.empty() || g.back() != v) g.push_back(v);
      return g;
    };
    sv = grid(shift_v), sgA = grid(shift_a);
  }
  if (sv.size() != sgA.size()) FAIL("H3: video / audio schedules differ in length");
  // (ddim_uniform begins below 1 by itself: from as much noise, as ComfyUI has it)
  const bool below = sv[0] < 1.f && iv.empty() && job.value("scheduler", std::string("official")) == "ddim_uniform" && job.value("denoise", 1.f) == 1.f && job.value("from", 0) == 0;
  if (sv[0] < 1.f && iv.empty() && !below) FAIL("a schedule that begins at %g needs a video to start from", base[0]);
  const int steps = (int)sv.size() - 1;
  h3_.plan_heads(sv, shift_v, shift_a);

  // ---- the parts' rows, places and what is given to each ----
  struct Pass {
    Rows v, a;
    struct Held { int given; std::vector<int> at; bool all; float t; };
    std::vector<Held> held;
    std::vector<float> wv, wa;             // weights a row
    int M = 0;
    DBuf cs, dxv, dxa, dvv, dva;
    std::vector<DBuf> dheld, dctl;
  };
  const double sa = std::sqrt((double)lh * lw);
  const std::vector<double> wg = h3_axis(lw, 2, sa);
  const auto film = h3_frame_grid(lh, lw);
  auto lay_out = [&](int L) {  // for a prompt of L rows
  std::vector<Pass> passes(parts.size());
  for (size_t pi = 0; pi < parts.size(); pi++) {
    const Part& q = parts[pi];
    Pass& p = passes[pi];
    std::vector<int> idx;
    for (int k = q.t0; k < q.t1; k++)
      for (int y = q.y0; y < q.y1; y++)
        for (int x = q.x0; x < q.x1; x++) idx.push_back((k * ph + y) * pw + x), p.wv.push_back(q.wt[k - q.t0] * q.wy[y - q.y0] * q.wx[x - q.x0]);
    std::vector<float> weight(Nv, 0.f);
    for (size_t i = 0; i < idx.size(); i++) weight[idx[i]] = p.wv[i];
    p.v = rows_of(idx, mv, Nv);
    p.wv = take(weight, p.v.at, 1);
    idx.clear();
    weight.assign(Na, 0.f);
    for (int ch = 0; ch < 2; ch++)
      for (int j = q.a0; j < q.a1; j++) idx.push_back(ch * Ta + j), weight[ch * Ta + j] = q.wa[j - q.a0];
    p.a = rows_of(idx, ma, Na);
    p.wa = take(weight, p.a.at, 1);
    // places (t, h, w)
    std::vector<double> pos((size_t)L * 3, 0.0);
    for (int i = 0; i < L; i++) pos[(size_t)i * 3] = i;
    auto put = [&](double t, double h, double w) { pos.push_back(t), pos.push_back(h), pos.push_back(w); };
    // two channels of n values from time o on, at the two ends of a picture's width; T latent frames of h x w, 5 / 3 a frame of the video; what they take up of the time
    auto put_sound = [&](double o, int n, const std::vector<double>& width) {
      for (int ch = 0; ch < 2; ch++)
        for (int j = 0; j < n; j++) put(o + j, 0.0, ch == 0 ? width.front() : width.back());
    };
    auto put_video = [&](double o, int n, int h, int w) {
      const auto fg = h3_frame_grid(h, w);
      double at = 0.0;
      for (int k = 0; k < n; k++) {
        for (int r = 0; r < h / 2 * (w / 2); r++) put(o + at, fg[(size_t)r * 2], fg[(size_t)r * 2 + 1]);
        at += 5.0 / 3.0 * kFpt[k % 5];
      }
      return at;
    };
    // references one after the other, what is made behind them; a video as long as the film goes along with the part (the draft of a larger one)
    auto along = [&](const H3Given& g) { return !g.anchor && !g.still && !g.audio && g.T == T && T != q.t1 - q.t0; };
    auto span = [&](int n) {
      double at = 0.0;
      for (int k = 0; k < n; k++) at += 5.0 / 3.0 * kFpt[k % 5];
      return at;
    };
    double clock = L;
    for (size_t i = 0; i < given.size(); i++) {
      const H3Given& g = given[i];
      if (g.anchor || g.track) continue;
      if (g.audio) clock += g.T;
      else if (g.still) clock += 1;
      else {
        const double s = span(along(g) ? q.t1 - q.t0 : g.T);
        clock += i && given[i - 1].track ? std::max((double)(along(g) ? q.a1 - q.a0 : given[i - 1].T), s) : s;
      }
    }
    const double film_at = clock;
    clock = L;
    const int f0 = frames_at(q.t0), f1 = q.t1 >= T ? F : frames_at(q.t1);
    auto hold = [&](size_t i, std::vector<int> at) {
      const H3Given& g = given[i];
      const bool all = (int)at.size() == g.n;
      p.held.push_back({(int)i, std::move(at), all, g.audio ? 1.f : kH3Held});
    };
    auto every = [](int n) {
      std::vector<int> v(n);
      std::iota(v.begin(), v.end(), 0);
      return v;
    };
    for (size_t i = 0; i < given.size(); i++) {
      const H3Given& g = given[i];
      if (g.anchor && g.audio) {  // a sound from a frame on: what of it is heard within the part (its value j comes 5 / 3 frame + j into the film)
        auto heard_by = [&](int time) { return std::clamp((3 * time - 5 * g.frame + 2) / 3, 0, g.T); };
        const int from = heard_by(q.a0), to = heard_by(q.a1);
        if (from == to) continue;
        put_sound(film_at + (kPerFrame * g.frame + from - q.a0), to - from, wg);
        std::vector<int> v;
        for (int ch = 0; ch < 2; ch++)
          for (int j = from; j < to; j++) v.push_back(ch * g.T + j);
        hold(i, std::move(v));
      } else if (g.anchor) {  // frames of the video itself: the groups of 17 (5 latent ones) that reach into the part, whole
        const int f = g.anchor == 1 ? 0 : g.anchor == 2 ? F - 1 : g.frame;
        if (f >= f1 || f + frames_at(g.T) <= f0) continue;
        const int k0 = std::max(f0 - f, 0) / 17 * 5, k1 = std::min((f1 - f + 16) / 17 * 5, g.T);
        double at = g.anchor == 1 ? film_at : g.anchor == 2 ? film_at + 5.0 / 3.0 * F - 5.0 / 3.0 : film_at + kPerFrame * g.frame;
        if (k0 || f0) at += kPerFrame * (frames_at(k0) - f0);
        std::vector<int> v;
        for (int k = k0; k < k1; k++) {
          for (int y = q.y0; y < q.y1; y++)
            for (int x = q.x0; x < q.x1; x++) v.push_back((k * ph + y) * pw + x), put(at, film[((size_t)y * pw + x) * 2], film[((size_t)y * pw + x) * 2 + 1]);
          at += 5.0 / 3.0 * kFpt[k % 5];
        }
        hold(i, std::move(v));
      } else if (g.audio && !g.track) {
        put_sound(clock, g.T, wg);
        clock += g.T;
        hold(i, every(g.n));
      } else if (g.audio) {  // a video's sound, in front of it and over the same time
        const H3Given& v = given[i + 1];
        const bool part = along(v);
        const int j0 = part ? std::min(q.a0, g.T) : 0, j1 = part ? std::min(q.a1, g.T) : g.T;
        put_sound(clock, j1 - j0, h3_axis(v.w, 2, std::sqrt((double)v.h * v.w)));
        std::vector<int> at;
        for (int ch = 0; ch < 2; ch++)
          for (int j = j0; j < j1; j++) at.push_back(ch * g.T + j);
        hold(i, std::move(at));
      } else if (g.still) {
        put_video(clock, 1, g.h, g.w);
        clock += 1;
        hold(i, every(g.n));
      } else {
        const bool part = along(g);
        const int one = g.h / 2 * (g.w / 2);
        const double s = put_video(clock, part ? q.t1 - q.t0 : g.T, g.h, g.w);
        clock += i && given[i - 1].track ? std::max((double)(part ? q.a1 - q.a0 : given[i - 1].T), s) : s;
        std::vector<int> v = every(part ? (q.t1 - q.t0) * one : g.n);
        if (part)
          for (int& r : v) r += q.t0 * one;
        hold(i, std::move(v));
      }
    }
    {  // the sound, then the video, their rows in the pass's own order
      for (int r : p.a.at) put(film_at + (r % Ta - q.a0), 0.0, r < Ta ? wg.front() : wg.back());
      std::vector<double> when(q.t1 - q.t0);
      double o = 0.0;
      for (int k = q.t0; k < q.t1; k++) when[k - q.t0] = o, o += 5.0 / 3.0 * kFpt[k % 5];
      for (int r : p.v.at) put(film_at + when[r / cell - q.t0], film[(size_t)(r % cell) * 2], film[(size_t)(r % cell) * 2 + 1]);
    }
    int Mh = 0;
    for (const auto& h : p.held) Mh += (int)h.at.size();
    p.M = L + Mh + (int)p.a.at.size() + (int)p.v.at.size();
    if (pos.size() != (size_t)p.M * 3) FAIL("internal: %zu places for %d rows", pos.size() / 3, p.M);
    p.cs = upload(h3_.rope_table(pos));
    if (pi == 0 && L == cond.L) h3_dump("h3_pos.f32", std::vector<float>(pos.begin(), pos.end()));
    p.dxv = DBuf(p.v.at.size() * 96 * 4), p.dxa = DBuf(p.a.at.size() * 32 * 4), p.dvv = DBuf(p.v.at.size() * 96 * 4), p.dva = DBuf(p.a.at.size() * 32 * 4);
    for (const Net& n : nets) {
      const int C = 4 * n.net->in_dim();
      p.dctl.push_back(upload(p.v.whole ? n.rows : take(n.rows, p.v.at, C), false));
    }
  }
  return passes;
  };
  std::vector<Pass> passes = lay_out(L), unpasses;
  if (guided) unpasses = lay_out(un.second.L);
  std::vector<float> wv(Nv, 0.f), wa(Na, 0.f);  // the parts' weights on each row, all told
  for (const Pass& p : passes) {
    for (size_t i = 0; i < p.v.at.size(); i++) wv[p.v.at[i]] += p.wv[i];
    for (size_t i = 0; i < p.a.at.size(); i++) wa[p.a.at[i]] += p.wa[i];
  }

  // ---- every step's times: of a strength m, m sigma; kept ones hardly noised; where the step leads (few-step models are told) ----
  auto at_v = [&](float m, float s) { return m == 1.f ? 1.f - s : std::min(1.f - m * s, std::max(1.f - s, kH3Held)); };
  auto at_a = [&](float m, float s) { return m == 1.f ? 1.f - s : 1.f - m * s; };
  auto to = [&](float m, float now, float s) { return m == 0.f ? now : 1.f - m * s; };
  std::vector<H3Control*> used;
  for (const Net& n : nets)
    if (std::find(used.begin(), used.end(), n.net) == used.end()) used.push_back(n.net);
  {
    std::vector<H3Time> ts;
    for (int i = 0; i < steps; i++) {
      auto put = [&](float a, float r) { ts.push_back({a, r}); };
      put(1.f - sv[i], 1.f - sv[i + 1]);
      for (const Pass& p : passes) {
        for (auto& [m, n] : p.v.runs) put(at_v(m, sv[i]), to(m, at_v(m, sv[i]), sv[i + 1]));
        for (auto& [m, n] : p.a.runs) put(at_a(m, sgA[i]), to(m, at_a(m, sgA[i]), sgA[i + 1]));
      }
      for (const H3Given& g : given) { const float q = g.audio ? 1.f : std::max(1.f - sv[i], kH3Held); put(q, q); }
    }
    h3_.plan_mods(ts, used);
  }
  // ---- the prompt through the token refiner; with a LoRA a step, again for each ----
  auto text = [&](const std::string& key, const Cond& c, int step) -> const DBuf& {
    const std::string tk = key + "|" + h3_key_ + (h3_.hops() ? strf("|%d", step) : "");
    if (!h3_txt_.count(tk)) {
      Timer tm;
      if (!h3_.hops()) ev({{"event", "stage"}, {"stage", "prefix"}});
      DBuf dtxt = upload(c.emb);
      DBuf out;
      h3_.prepare_text(dtxt.as<float>(), c.L, out);
      if (h3_txt_.size() >= 4) h3_txt_.clear();
      h3_txt_[tk] = std::move(out);
      timings["prefix_ms"] = tm.ms();
    }
    return h3_txt_.at(tk);
  };
  if (!h3_.hops()) text(ck, cond, 0);

  // ---- noise (video [24][T][h][w] patchified t-major, then audio drawn directly as rows) ----
  const uint64_t seed = job.value("seed", (uint64_t)0);
  Rng rng(seed);
  // (the pictures' and videos' latents a thousandth noise, drawn first and kept for all steps)
  std::vector<std::vector<float>> held;
  for (const H3Given& g : given) {
    h3_dump(strf("h3_given%zu.f32", held.size()).c_str(), g.rows);
    if (g.audio) {
      held.push_back(g.rows);
      continue;
    }
    std::vector<float> e((size_t)24 * g.T * g.h * g.w);
    rng.normal(e.data(), e.size());
    std::vector<float> x = patchify_video(e, g.T, g.h, g.w);
    for (size_t k = 0; k < x.size(); k++) x[k] = kH3Held * g.rows[k] + (1.f - kH3Held) * x[k];
    h3_dump(strf("h3_held%zu.f32", held.size()).c_str(), x);
    held.push_back(std::move(x));
  }
  for (auto* set : {&passes, &unpasses})
    for (Pass& p : *set)
      for (const auto& h : p.held) p.dheld.push_back(upload(h.all ? held[h.given] : take(held[h.given], h.at, given[h.given].audio ? 32 : 96), false));
  held.clear();
  std::vector<float> xv, xa((size_t)Na * 32);
  {
    std::vector<float> z((size_t)24 * T * lh * lw);
    rng.normal(z.data(), z.size());
    xv = patchify_video(z, T, lh, lw);
    rng.normal(xa.data(), xa.size());
  }
  if (!win.is_null() && win.value("freenoise", true)) {  // FreeNoise: behind the first part the noise is that of the part before in another order, frame by frame
    const int len = parts[0].t1 - parts[0].t0;
    int step = len;
    for (const Part& q : parts)
      if (q.t0 > 0) step = std::min(step, q.t0);
    Rng order(seed ^ 0x9e3779b97f4a7c15ull);
    auto mix = [&](std::vector<float>& x, int n, int l, int d, const std::function<void(int, int, const std::vector<float>&)>& copy) {
      for (int s = 0; s + l < n; s += d) {
        const int at = s + l, m = std::min(d, n - at);
        std::vector<float> key(m);
        order.normal(key.data(), key.size());
        std::vector<int> o(m);
        std::iota(o.begin(), o.end(), 0);
        std::sort(o.begin(), o.end(), [&](int a, int b) { return key[a] < key[b]; });
        const std::vector<float> old = x;
        for (int i = 0; i < m; i++) copy(at + i, s + o[i], old);
      }
    };
    if (len < T) {
      const size_t one = (size_t)cell * 96;
      mix(xv, T, len, step, [&](int d, int s, const std::vector<float>& o) { std::copy_n(o.begin() + s * one, one, xv.begin() + d * one); });
      const double r = (double)Ta / T;
      mix(xa, Ta, std::max(1, (int)std::lround(len * r)), std::max(1, (int)std::lround(len * r) - (int)std::lround((len - step) * r)), [&](int d, int s, const std::vector<float>& o) {
        for (int ch = 0; ch < 2; ch++) std::copy_n(o.begin() + ((size_t)ch * Ta + s) * 32, 32, xa.begin() + ((size_t)ch * Ta + d) * 32);
      });
    }
  }
  h3_dump("h3_noise_v.f32", xv), h3_dump("h3_noise_a.f32", xa), h3_dump("h3_init_v.f32", iv), h3_dump("h3_init_a.f32", ia), h3_dump("h3_heard.f32", heard);
  // the state the schedule begins with; rows that stay are what they stay as
  auto strength = [](const std::vector<float>& m, size_t row) { return m.empty() ? 1.f : m[row]; };
  if (below) {
    for (float& v : xv) v *= sv[0];
    if (ia.empty())
      for (float& v : xa) v *= sgA[0];
  }
  if (!iv.empty())
    for (int r = 0; r < Nv; r++) {
      const float m = strength(mv, r), s = m == 0.f ? 1.f - kH3Held : m * sv[0];
      for (int c = 0; c < 96; c++) {
        const size_t k = (size_t)r * 96 + c;
        xv[k] = (1.f - s) * iv[k] + s * xv[k];
      }
    }
  if (!ia.empty())
    for (int r = 0; r < Na; r++) {
      const float m = strength(ma, r), s = m * sgA[0];
      for (int c = 0; c < 32; c++) {
        const size_t k = (size_t)r * 32 + c;
        xa[k] = m == 0.f ? ia[k] : (1.f - s) * ia[k] + s * xa[k];
      }
    }
  if (!heard.empty() && ma.empty()) FAIL("silence is heard for a sound that stays");

  // ---- the velocities at (sigma, the sound's sigma) of the state xv, xa ----
  for (auto& a : acs) a->nsteps = std::max(1, steps);
  AccelRun& ac = *acs[0];
  cfg.fit(steps);
  const DBuf* txt = nullptr;
  auto pass = [&](const std::vector<float>& xv, const std::vector<float>& xa, float s, float s_a, float to_s, float to_a, int head, bool uncond, std::vector<float>& vv, std::vector<float>& va) {
    const std::vector<float>& xh = heard.empty() ? xa : heard;
    if (passes.size() > 1) vv.assign(xv.size(), 0.f), va.assign(xa.size(), 0.f);
    for (Pass& p : uncond ? unpasses : passes) {
      StepCache& cache = acs[&p - (uncond ? unpasses : passes).data()]->cache;
      if (p.v.whole) h2d(p.dxv.get(), xv.data(), xv.size() * 4);
      else { const auto r = take(xv, p.v.at, 96); h2d(p.dxv.get(), r.data(), r.size() * 4); }
      if (p.a.whole) h2d(p.dxa.get(), xh.data(), xh.size() * 4);
      else { const auto r = take(xh, p.a.at, 32); h2d(p.dxa.get(), r.data(), r.size() * 4); }
      H3Packed pk;
      pk.txt = txt->as<float>();
      pk.L = uncond ? un.second.L : L;
      pk.txt_tags = uncond ? untags : tags;
      pk.t_text = 1.f - s, pk.r_text = 1.f - to_s;
      for (size_t k = 0; k < p.held.size(); k++) {
        const bool au = given[p.held[k].given].audio;
        pk.segs.push_back({au, p.dheld[k].as<float>(), (int)p.held[k].at.size(), au ? 1.f : std::max(1.f - s, kH3Held), false});
      }
      int row = 0;
      for (auto& [m, n] : p.a.runs) pk.segs.push_back({1, p.dxa.as<float>() + (size_t)row * 32, n, at_a(m, s_a), true, to(m, at_a(m, s_a), to_a)}), row += n;
      row = 0;
      for (auto& [m, n] : p.v.runs) pk.segs.push_back({0, p.dxv.as<float>() + (size_t)row * 96, n, at_v(m, s), true, to(m, at_v(m, s), to_s)}), row += n;
      pk.cs = p.cs.as<float>();
      pk.cache = accel.cache_on() ? &cache : nullptr;
      pk.pass = uncond;
      for (size_t k = 0; k < nets.size(); k++) {
        auto place = [&](double q) { return q <= 0 ? 1e9 : q >= 1 ? -1.0 : (double)shifted((float)(1 - q), shift_v); };  // (ComfyUI: percent of the shifted clock)
        if (s <= place(nets[k].start) + 1e-6 && s >= place(nets[k].end) - 1e-6) pk.controls.push_back({nets[k].net, p.dctl[k].as<float>(), nets[k].strength});
      }
      bool again = false;
      with_room("sampling", &h3_.weights(), [&] {
        if (again) cache.invalidate();  // (what the aborted pass left in it)
        again = true;
        h3_.forward(pk, head, p.dvv.as<float>(), p.dva.as<float>());
      });
      std::vector<float> a = download<float>(p.dvv.get(), p.v.at.size() * 96), b = download<float>(p.dva.get(), p.a.at.size() * 32);
      if (passes.size() == 1 && p.v.whole) vv = std::move(a);
      else {
        if (passes.size() == 1) vv.assign(xv.size(), 0.f);
        for (size_t i = 0; i < p.v.at.size(); i++) {
          const float w = passes.size() == 1 ? 1.f : p.wv[i] / wv[p.v.at[i]];
          for (int c = 0; c < 96; c++) vv[(size_t)p.v.at[i] * 96 + c] += w * a[i * 96 + c];
        }
      }
      if (passes.size() == 1 && p.a.whole) va = std::move(b);
      else {
        if (passes.size() == 1) va.assign(xa.size(), 0.f);
        for (size_t i = 0; i < p.a.at.size(); i++) {
          const float w = passes.size() == 1 ? 1.f : p.wa[i] / wa[p.a.at[i]];
          for (int c = 0; c < 32; c++) va[(size_t)p.a.at[i] * 32 + c] += w * b[i * 32 + c];
        }
      }
    }
  };
  Guidance guide = Guidance::of(job), guide_a = guide;
  auto velocity = [&](const std::vector<float>& xv, const std::vector<float>& xa, float s, float s_a, float to_s, float to_a, int step, std::vector<float>& vv, std::vector<float>& va) {
    if (lora_times.timed())
      if (const std::vector<LoraSpec> now = lora_times.at(s, std::log(shift_v)); active_loras(now) != h3_.loras()) {
        with_loras(now);
        h3_.plan_heads(sv, shift_v, shift_a);
        for (auto& a : acs) a->cache.invalidate();
      }
    const AccelRun::Guide gm = ac.begin(step, guided && cfg.on(step));
    for (size_t k = 1; k < acs.size(); k++) acs[k]->begin(step, false);
    if (h3_.hops()) h3_.set_hop(step);
    txt = &text(ck, cond, step);
    pass(xv, xa, s, s_a, to_s, to_a, h3_.head_of(step), false, vv, va);
    if (guided && gm != AccelRun::None) {
      std::vector<float> uv, ua;
      if (gm == AccelRun::Full) {
        txt = &text(un.first, un.second, step);
        pass(xv, xa, s, s_a, to_s, to_a, h3_.head_of(step), true, uv, ua);
      }
      std::vector<float> d = std::move(ac.delta);  // (the video's and the sound's difference, one behind the other)
      ac.delta.assign(d.begin(), d.begin() + std::min(d.size(), vv.size()));
      guide.combine_onward(ac, gm, cfg[step], vv, uv, xv.data(), s, step, 96);
      std::vector<float> dv = std::move(ac.delta);
      ac.delta.assign(d.begin() + std::min(d.size(), vv.size()), d.end());
      guide_a.combine_onward(ac, gm, cfg[step], va, ua, xa.data(), s_a, step, 32);
      dv.insert(dv.end(), ac.delta.begin(), ac.delta.end());
      ac.delta = std::move(dv);
    }
    if (step < 2) h3_dump(strf("h3_vv%d.f32", step).c_str(), vv), h3_dump(strf("h3_va%d.f32", step).c_str(), va), h3_dump(strf("h3_in%d.f32", step).c_str(), xv), h3_dump(strf("h3_ia%d.f32", step).c_str(), xa);
  };

  ev({{"event", "stage"}, {"stage", "sampling"}, {"sigmas", sv}, {"audio_sigmas", sgA}});
  t.reset();
  Timer step_t;
  const std::string sampler = job.value("sampler", std::string("euler"));
  if (sampler == "euler") {
    std::vector<float> vv, va;
    for (int i = 0; i < steps; i++) {
      velocity(xv, xa, sv[i], sgA[i], sv[i + 1], sgA[i + 1], i, vv, va);
      json told = {{"event", "step"}, {"step", i + 1}, {"total", steps}};
      if (h3_looks(job, i + 1, steps)) {
        std::vector<float> x0(xv);
        for (size_t k = 0; k < x0.size(); k++) x0[k] += strength(mv, k / 96) * sv[i] * vv[k];
        h3_look(job, told, i + 1, x0, T, ph, pw);
      }
      auto blend = [&](std::vector<float>& x, const std::vector<float>& v, const std::vector<float>& m, int C, float s0, float s1) {
        const float r = s1 / s0;  // x0 = x + (1 - t) v ; x = r x + (1 - r) x0
        const int n = (int)(x.size() / C);
        for (int q = 0; q < n; q++) {
          const float w = strength(m, q);
          if (w == 0.f) continue;
          const float t = w == 1.f ? 1.f - s0 : 1.f - w * s0, sg = 1.f - t;
          for (size_t k = (size_t)q * C; k < (size_t)(q + 1) * C; k++) {
            const float x0 = x[k] + sg * v[k];
            x[k] = r * x[k] + (1.f - r) * x0;
          }
        }
      };
      blend(xv, vv, mv, 96, sv[i], sv[i + 1]);
      blend(xa, va, ma, 32, sgA[i], sgA[i + 1]);
      told["ms"] = step_t.ms();
      ev(told);
      step_t.reset();
      if (cancel) { ev({{"event", "cancelled"}}); return; }
    }
  } else {
    // One clock for both: with y = (sigma_v / sigma_a) x_a the sound's state is (1 - sigma_v) (k x0_a) + sigma_v e, k = shift_v / shift_a, another flow on the video's schedule
    // (ComfyUI's ModelSamplingAV). Rows of a strength m between 0 and 1 likewise: u with x = (1 - m) c + m u, c what they start from; rows that stay stay out of it
    const float k = shift_v / shift_a;
    auto sound_at = [&](float s) { return shifted(s / (shift_v + s * (1.f - shift_v)), shift_a); };
    const size_t nv = xv.size();
    std::vector<float> z(nv + xa.size());
    const std::vector<float> keep_v = xv, keep_a = xa;
    auto into = [&](const std::vector<float>& x, const std::vector<float>& c, const std::vector<float>& m, int C, float scale, float* o) {
      for (size_t i = 0; i < x.size(); i++) {
        const float w = strength(m, i / C);
        o[i] = w == 0.f ? 0.f : w == 1.f ? x[i] * scale : (x[i] - (1.f - w) * c[i]) / w * scale;
      }
    };
    auto out = [&](const float* z, const std::vector<float>& keep, const std::vector<float>& c, const std::vector<float>& m, int C, float scale, std::vector<float>& x) {
      x.resize(keep.size());
      for (size_t i = 0; i < x.size(); i++) {
        const float w = strength(m, i / C);
        x[i] = w == 0.f ? keep[i] : w == 1.f ? z[i] * scale : (1.f - w) * c[i] + w * z[i] * scale;
      }
    };
    into(xv, iv, mv, 96, 1.f, z.data());
    into(xa, ia, ma, 32, sv[0] / sgA[0], z.data() + nv);
    std::vector<float> yv, ya, vv, va;
    SamplerParams sp;
    sp.sampler = sampler;
    sp.eta = job.value("eta", 1.f), sp.s_noise = job.value("s_noise", 1.f), sp.shift = shift_v;
    const bool ok = sample(sp, sv, z, rng, [&](const std::vector<float>& x, float s, std::vector<float>& x0) {
      const int step = std::min(AccelRun::step_of(sv, s), steps - 1);
      const float a = sound_at(s);
      out(x.data(), keep_v, iv, mv, 96, 1.f, yv);
      out(x.data() + nv, keep_a, ia, ma, 32, a / s, ya);
      velocity(yv, ya, s, a, sv[step + 1], sgA[step + 1], step, vv, va);
      x0.resize(x.size());
      for (size_t i = 0; i < nv; i++) x0[i] = strength(mv, i / 96) == 0.f ? 0.f : x[i] + s * vv[i];
      for (size_t i = 0; i < ya.size(); i++) x0[nv + i] = strength(ma, i / 32) == 0.f ? 0.f : k * (x[nv + i] * (a / s) + a * va[i]);
    }, [&](int step, int total, const std::vector<float>& x0) {
      json told = {{"event", "step"}, {"step", step}, {"total", total}, {"ms", step_t.ms()}};
      if (h3_looks(job, step, total)) {
        std::vector<float> x;
        out(x0.data(), keep_v, iv, mv, 96, 1.f, x);
        h3_look(job, told, step, x, T, ph, pw);
      }
      ev(told);
      step_t.reset();
      return !cancel;
    });
    if (!ok) { ev({{"event", "cancelled"}}); return; }
    out(z.data(), keep_v, iv, mv, 96, 1.f, xv);
    out(z.data() + nv, keep_a, ia, ma, 32, 1.f / k, xa);
  }
  // what stayed is what it was, without the thousandth of noise
  for (int r = 0; r < Nv && !mv.empty(); r++)
    if (mv[r] == 0.f) std::copy_n(iv.begin() + (size_t)r * 96, 96, xv.begin() + (size_t)r * 96);
  for (auto& a : acs) a->cache.release();
  passes.clear(), unpasses.clear();
  rounds_dit.reset();
  timings["sampling_ms"] = t.ms();
  if (accel.any()) {
    timings["accel"] = ac.report();
    for (size_t k = 1; k < acs.size() && accel.cache_on(); k++) timings["accel"]["windows"].push_back(acs[k]->cache.hits());  // (the first window's: cache_hits)
  }
  h3_dump("h3_xv.f32", xv);
  h3_dump("h3_xa.f32", xa);
  if (job.contains("output_value")) {  // "sample": the latents stay here for the next node
    const std::string vid = job.at("output_value").get<std::string>();
    LatentVal v{"h3av", 96, ph, pw, std::move(xv)};
    v.T = T;
    v.frames = F;
    v.Ta = Ta;
    v.xa = std::move(xa);
    put_latent(vid, std::move(v));
    timings["total_ms"] = total.ms();
    device_trim();
    ev({{"event", "done"}, {"value", vid}, {"width", Wd}, {"height", Hd}, {"frames", F}, {"seed", seed}, {"timings", timings}});
    return;
  }
  const auto [nframes, samples] = h3_av_decode(vae_path, vae_p, avae_path, xv, xa, T, lh, lw, F, Ta, job.at("output_video").get<std::string>(),
                                               job.contains("output_audio") ? job.at("output_audio").get<std::string>() : std::string(), ev, timings);
  timings["total_ms"] = total.ms();
  device_trim();
  const int up = h3vvae_.up();
  ev({{"event", "done"}, {"output_video", job.at("output_video")}, {"width", up * Wd}, {"height", up * Hd}, {"frames", nframes}, {"fps", 24},
      {"audio_samples", samples}, {"sample_rate", 32000}, {"seed", seed}, {"timings", timings}});
}

}  // namespace korat
