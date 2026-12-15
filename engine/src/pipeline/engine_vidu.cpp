// Vidu S3 video jobs (Avatar: a portrait and speech -> a talking video; Editing: a video and up to two reference images
// -> the edited video), Mini or Pro backbone, as the official engine/apps/validate_transformers.py runs them, here
// stage after stage on one GPU:
//   T5Gemma captions -> (Avatar) DAC + wav2vec2 audio conditioning -> Wan2.2 VAE encode -> backbone chunks (rolling KV
//   cache, the official CPU noise draws) -> refiner windows (2x latents, one t = 0.5 step) + LightVAE streaming decode,
//   the last decoded frame encoded again as the next window's reference.
// Job fields (besides "id"):
//   "model": "vidu", "task": "avatar" | "editing"
//   "models": {"dit" (the backbone), "refiner" (index files / folders), "te" (T5Gemma: the encoder shards suffice),
//              "vae" (Wan2.2_VAE.pth), "lightvae" (lightvae/decoder.safetensors), "audio_vae", "wav2vec" (Avatar)}
//   "precision": {"dit": {w, a}, "refiner": {w, a}, "te": {w, a}}: auto = as published (INT8 W8A8 / W4A8
//                backbones and refiners, a bf16 T5Gemma); other storages convert at load like the image models
//   "resolution": the backbone's area preset "384" | "512" | "768" | "360p" | "480p" | "540p" | "720p" | "1080p" (512);
//                 the output has twice its sides
//   "seed" (42)
//   "segments": [{"start", "end", "tokens"}]: captions as T5Gemma token ids (no BOS / EOS); Avatar may switch caption
//               at 0.5 s steps, Editing has one
//   Avatar:  "image": {path, w, h} RGBA8 portrait (the first frame), "audio": {path, rate, channels} f32 interleaved
//            (at least "duration" long), "duration" (0.5 s steps), "ref_timeline": [{"start", "images": [{path, w,
//            h}]}] identity references switching at body times (optional, up to three images each)
//   Editing: "video": {path, w, h, frames} rgb24 frames at 24 fps (ffmpeg -vf fps=24:round=up), "duration" (optional
//            limit), "refs": [{path, w, h}] RGBA8 reference images (up to two)
//   "output_video": raw RGB8 frames, "output_audio": raw f32 interleaved stereo at 48 kHz (Avatar: the input audio with
//   the official one-frame lead)
// Not as the official: the refiner's per-frame noise comes from the engine's generator (the official draws it with a
// CUDA generator); everything else, the backbone's CPU draws included, follows it.
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include "core/os.h"
#include "pipeline/engine.h"
#include "pipeline/engine_util.h"
#include "pipeline/torch_rng.h"

namespace korat {

namespace {

int area_preset(const std::string& p) {
  static const std::map<std::string, int> m = {{"384", 384},  {"512", 512},  {"768", 768},  {"360p", 480},
                                               {"480p", 640}, {"540p", 720}, {"720p", 960}, {"1080p", 1440}};
  auto it = m.find(p);
  if (it == m.end()) FAIL("unknown Vidu resolution preset %s", p.c_str());
  return it->second;
}
int pyround(double v) { return (int)std::nearbyint(v); }  // Python's round (ties to even)

// media.py resolve_resolution: (h, w) of area side^2 at the image's aspect, sides rounded to 16
std::pair<int, int> resolve_resolution(int side, int iw, int ih) {
  const double ratio = (double)iw / ih, height = std::sqrt((double)side * side / ratio), width = height * ratio;
  return {std::max(16, pyround(height / 16) * 16), std::max(16, pyround(width / 16) * 16)};
}
// media.py editing_resolution: sides floored to 16
std::pair<int, int> editing_resolution(int side, int w, int h) {
  const double scale = std::sqrt((double)side * side / ((double)w * h));
  return {std::max(1, (int)(h * scale / 16)) * 16, std::max(1, (int)(w * scale / 16)) * 16};
}
// contracts.py model_resolution
std::pair<int, int> model_resolution(int w, int h, int side) {
  const double ratio = std::sqrt((double)side * side / ((double)w * h));
  return {std::max(1, pyround(h * ratio / 16)) * 16, std::max(1, pyround(w * ratio / 16)) * 16};
}

// ---- PIL Image.resize for RGB8 (Resample.c: separable, horizontal then vertical, 22-bit fixed-point taps, 8-bit
// intermediate) ----
double pil_bilinear(double x) {
  if (x < 0.0) x = -x;
  return x < 1.0 ? 1.0 - x : 0.0;
}
double pil_bicubic(double x) {
  const double a = -0.5;
  if (x < 0.0) x = -x;
  if (x < 1.0) return ((a + 2.0) * x - (a + 3.0)) * x * x + 1;
  if (x < 2.0) return (((x - 5) * x + 8) * x - 4) * a;
  return 0.0;
}
struct PilTaps {
  int ksize = 0;
  std::vector<int> lo, n, k;  // per output: first input, count; fixed-point taps [out][ksize]
};
PilTaps pil_taps(int in, int out, bool bicubic) {
  constexpr int PB = 22;
  const double support0 = bicubic ? 2.0 : 1.0;
  const double scale = (double)in / out;
  const double fs = std::max(scale, 1.0), support = support0 * fs;
  PilTaps t;
  t.ksize = (int)std::ceil(support) * 2 + 1;
  t.lo.resize(out);
  t.n.resize(out);
  t.k.assign((size_t)out * t.ksize, 0);
  std::vector<double> kk(t.ksize);
  for (int xx = 0; xx < out; xx++) {
    const double center = (xx + 0.5) * scale, ss = 1.0 / fs;
    int xmin = (int)(center - support + 0.5);
    if (xmin < 0) xmin = 0;
    int xmax = (int)(center + support + 0.5);
    if (xmax > in) xmax = in;
    xmax -= xmin;
    double ww = 0.0;
    for (int x = 0; x < xmax; x++) {
      const double w = bicubic ? pil_bicubic((x + xmin - center + 0.5) * ss) : pil_bilinear((x + xmin - center + 0.5) * ss);
      kk[x] = w;
      ww += w;
    }
    for (int x = 0; x < xmax; x++) {
      if (ww != 0.0) kk[x] /= ww;
      t.k[(size_t)xx * t.ksize + x] = kk[x] < 0 ? (int)(-0.5 + kk[x] * (1 << PB)) : (int)(0.5 + kk[x] * (1 << PB));
    }
    t.lo[xx] = xmin;
    t.n[xx] = xmax;
  }
  return t;
}
inline uint8_t clip8(int v) {
  constexpr int PB = 22;
  if (v >= (1 << PB << 8)) return 255;
  if (v <= 0) return 0;
  return (uint8_t)(v >> PB);
}
std::vector<uint8_t> pil_resize(const std::vector<uint8_t>& rgb, int w, int h, int W, int H, bool bicubic) {
  std::vector<uint8_t> cur = rgb;
  int cw = w;
  if (W != w) {  // horizontal pass over every row (PIL limits it to the rows the vertical pass reads: the same values)
    const PilTaps t = pil_taps(w, W, bicubic);
    std::vector<uint8_t> o((size_t)h * W * 3);
    for (int y = 0; y < h; y++)
      for (int x = 0; x < W; x++)
        for (int c = 0; c < 3; c++) {
          int ss = 1 << 21;
          for (int i = 0; i < t.n[x]; i++) ss += cur[((size_t)y * cw + t.lo[x] + i) * 3 + c] * t.k[(size_t)x * t.ksize + i];
          o[((size_t)y * W + x) * 3 + c] = clip8(ss);
        }
    cur.swap(o);
    cw = W;
  }
  if (H != h) {
    const PilTaps t = pil_taps(h, H, bicubic);
    std::vector<uint8_t> o((size_t)H * cw * 3);
    for (int y = 0; y < H; y++)
      for (int x = 0; x < cw; x++)
        for (int c = 0; c < 3; c++) {
          int ss = 1 << 21;
          for (int i = 0; i < t.n[y]; i++) ss += cur[((size_t)(t.lo[y] + i) * cw + x) * 3 + c] * t.k[(size_t)y * t.ksize + i];
          o[((size_t)y * cw + x) * 3 + c] = clip8(ss);
        }
    cur.swap(o);
  }
  return cur;
}

// RGBA8 raw -> RGB8: alpha dropped (PIL convert("RGB")) or composited over white (load_editing_reference's paste)
std::vector<uint8_t> rgb_of(const RGBAImage& im, bool over_white) {
  std::vector<uint8_t> o((size_t)im.w * im.h * 3);
  for (size_t i = 0; i < (size_t)im.w * im.h; i++)
    for (int c = 0; c < 3; c++) {
      const int v = im.px[i * 4 + c], a = im.px[i * 4 + 3];
      if (!over_white || a == 255) o[i * 3 + c] = (uint8_t)v;
      else {  // PIL BLEND: DIV255(white * (255 - a) + v * a)
        const int tmp = 255 * (255 - a) + v * a + 128;
        o[i * 3 + c] = (uint8_t)(((tmp >> 8) + tmp) >> 8);
      }
    }
  return o;
}
// media.py load_image's array / 127.5 - 1 (float32)
std::vector<float> to_unit(const std::vector<uint8_t>& rgb) {
  std::vector<float> o(rgb.size());
  for (size_t i = 0; i < rgb.size(); i++) o[i] = (float)rgb[i] / 127.5f - 1.f;
  return o;
}

// torch interpolate(mode="bilinear", antialias=True, align_corners=False) on float frames [H][W][3] (0..255), width
// then height, fp32 weights and sums as the CPU kernel
struct AaTaps {
  int ks = 0;
  std::vector<int> lo, n;
  std::vector<float> w;
};
AaTaps aa_taps(int in, int out) {
  const float scale = (float)in / (float)out;
  const float support = scale >= 1.f ? 1.f * scale : 1.f;
  AaTaps t;
  t.ks = (int)std::ceil(support) * 2 + 1;
  t.lo.resize(out);
  t.n.resize(out);
  t.w.assign((size_t)out * t.ks, 0.f);
  const float inv = scale >= 1.f ? 1.f / scale : 1.f;
  for (int i = 0; i < out; i++) {
    const float center = scale * ((float)i + 0.5f);
    const int64_t xmin = std::max((int64_t)(center - support + 0.5f), int64_t(0));
    const int64_t xs = std::min((int64_t)(center + support + 0.5f), (int64_t)in) - xmin;
    float tot = 0.f;
    for (int64_t j = 0; j < xs; j++) {
      float x = ((float)(j + xmin) - center + 0.5f) * inv;
      x = std::fabs(x);
      const float w = x < 1.f ? 1.f - x : 0.f;
      t.w[(size_t)i * t.ks + j] = w;
      tot += w;
    }
    if (tot != 0.f)
      for (int64_t j = 0; j < xs; j++) t.w[(size_t)i * t.ks + j] /= tot;
    t.lo[i] = (int)xmin;
    t.n[i] = (int)xs;
  }
  return t;
}
void aa_resize(const uint8_t* rgb, int w, int h, int W, int H, float* out) {
  std::vector<float> cur((size_t)w * h * 3);
  for (size_t i = 0; i < cur.size(); i++) cur[i] = (float)rgb[i];
  int cw = w;
  if (W != w) {
    const AaTaps t = aa_taps(w, W);
    std::vector<float> o((size_t)h * W * 3);
    for (int y = 0; y < h; y++)
      for (int x = 0; x < W; x++)
        for (int c = 0; c < 3; c++) {
          const float* s = cur.data() + ((size_t)y * cw + t.lo[x]) * 3 + c;
          const float* wt = t.w.data() + (size_t)x * t.ks;
          float acc = s[0] * wt[0];
          for (int j = 1; j < t.n[x]; j++) acc += s[(size_t)j * 3] * wt[j];
          o[((size_t)y * W + x) * 3 + c] = acc;
        }
    cur.swap(o);
    cw = W;
  }
  if (H != h) {
    const AaTaps t = aa_taps(h, H);
    std::vector<float> o((size_t)H * cw * 3);
    for (int y = 0; y < H; y++)
      for (int x = 0; x < cw; x++)
        for (int c = 0; c < 3; c++) {
          const float* s = cur.data() + ((size_t)t.lo[y] * cw + x) * 3 + c;
          const float* wt = t.w.data() + (size_t)y * t.ks;
          float acc = s[0] * wt[0];
          for (int j = 1; j < t.n[y]; j++) acc += s[(size_t)j * cw * 3] * wt[j];
          o[((size_t)y * cw + x) * 3 + c] = acc;
        }
    cur.swap(o);
  }
  for (size_t i = 0; i < cur.size(); i++) out[i] = cur[i] / 127.5f - 1.f;
}

// media.py load_audio's resample: interpolate(mode="linear", align_corners=False) per channel, fp32
std::vector<float> resample_linear(const std::vector<float>& x, int64_t n, int64_t m) {
  std::vector<float> y(m);
  const float scale = (float)n / (float)m;
  for (int64_t i = 0; i < m; i++) {
    float src = scale * ((float)i + 0.5f) - 0.5f;
    if (src < 0.f) src = 0.f;
    const int64_t i0 = (int64_t)src, i1 = i0 + (i0 < n - 1 ? 1 : 0);
    const float l1 = src - (float)i0, l0 = 1.f - l1;
    y[i] = l0 * x[i0] + l1 * x[i1];
  }
  return y;
}

// the activation type a checkpoint was exported for (config.json gemm_backend: int8 / w4a8 run A int8, bf16 A bf16)
WT export_act(const std::string& path) {
  const bool dir = os::is_dir(path);
  const std::string root = dir ? path : path.substr(0, os::last_sep(path));
  std::ifstream f(root + "/config.json");
  if (!f) return WT::I8;
  const json c = json::parse(f, nullptr, false);
  return c.is_object() && c.value("gemm_backend", std::string("int8")) == "bf16" ? WT::BF16 : WT::I8;
}

// KORAT_VIDU_DUMP=<dir>: the stages' tensors as raw f32 (caption_<i>, px, hr_px, audio_feat, source, hr_ref, low_<i>,
// refined_<i>), named as
// tools/ref/vidu_e2e_ref.py writes the official ones
void dump(const char* name, const float* p, size_t n) {
  const char* d = std::getenv("KORAT_VIDU_DUMP");
  if (!d || !*d) return;
  std::ofstream(std::string(d) + "/" + name, std::ios::binary).write((const char*)p, (std::streamsize)(n * 4));
}

struct Caption {
  double start = 0, end = 0;
  std::vector<int> ids;
  std::vector<float> h;  // [L][3584]
  int L = 0;
};

}  // namespace

void Engine::unload_vidu(const std::string& keep) {
  auto drop = [&](const char* k, auto& m) {
    if (keep.find(k) == std::string::npos && m.loaded()) m.unload();
  };
  drop("mini", vmini_);
  drop("pro", vpro_);
  drop("refiner", vref_);
  drop("wvae", wvae_);
  drop("t5", t5_);
  drop("dac", vdac_);
  drop("w2v", vw2v_);
  device_trim();
}

void Engine::generate_vidu(const json& job, const Emit& emit, const std::atomic<bool>& cancel) {
  const std::string id = job.value("id", "");
  auto ev = [&](json j) { j["id"] = id; emit(j); };
  Timer total, t;
  json timings;
  const std::string task = job.at("task").get<std::string>();
  const bool avatar = task == "avatar";
  if (!avatar && task != "editing") FAIL("Vidu task must be avatar or editing, not %s", task.c_str());
  const json& Mj = job.at("models");
  auto mpath = [&](const char* k) { return Mj.at(k).get<std::string>(); };
  const std::string bb_path = mpath("dit"), rf_path = mpath("refiner"), te_path = mpath("te"), vae_path = mpath("vae"),
                    light_path = mpath("lightvae");
  const json P = job.value("precision", json::object());
  const StagePrec bb_p = parse_stage(P, "dit", kAutoDefault), rf_p = parse_stage(P, "refiner", kAutoDefault),
                  te_p = parse_stage(P, "te", kAutoDefault);
  const uint64_t seed = job.value("seed", (uint64_t)42);
  const int side = area_preset(job.value("resolution", std::string("512")));
  const json& segs = job.at("segments");
  if (!segs.is_array() || segs.empty()) FAIL("Vidu: segments (captions) missing");
  if (!avatar && segs.size() != 1) FAIL("Editing uses one caption");

  // ---- inputs: sizes, pixels, audio ----
  int H = 0, W = 0, expected = 0, inference = 0;
  double duration = 0;
  std::vector<float> px, hr;           // Avatar: the portrait at H x W and 2H x 2W ([-1, 1]); Editing: frames
  std::vector<float> audio;            // Avatar: planar [2][samples] at 48 kHz
  int64_t samples = 0;
  struct RefImg {
    std::vector<float> px;
    int h = 0, w = 0;
  };
  std::vector<RefImg> refimgs;         // Editing references
  std::vector<std::pair<double, std::vector<RefImg>>> timeline;  // Avatar reference changes
  if (avatar) {
    duration = job.at("duration").get<double>();
    const int fr = pyround(duration * 24);
    if (fr <= 0 || fr % 12) FAIL("Vidu Avatar: the duration must be a positive multiple of 0.5 s");
    expected = inference = fr + 1;
    const json& ij = job.at("image");
    const RGBAImage im = load_rgba(ij.at("path").get<std::string>(), ij.at("w").get<int>(), ij.at("h").get<int>());
    std::tie(H, W) = resolve_resolution(side, im.w, im.h);
    const std::vector<uint8_t> rgb = rgb_of(im, false);
    px = to_unit(pil_resize(rgb, im.w, im.h, W, H, true));
    hr = to_unit(pil_resize(rgb, im.w, im.h, 2 * W, 2 * H, true));
    // audio: all channels at their rate -> 48 kHz (linear), mono doubled, the first two channels kept
    const json& aj = job.at("audio");
    const int rate = aj.at("rate").get<int>(), ch = aj.at("channels").get<int>();
    const std::string ap = aj.at("path").get<std::string>();
    std::ifstream f(ap, std::ios::binary | std::ios::ate);
    if (!f || ch < 1 || rate < 1) FAIL("cannot read audio %s", ap.c_str());
    const int64_t n = (int64_t)f.tellg() / 4 / ch;
    f.seekg(0);
    std::vector<float> inter((size_t)n * ch);
    f.read((char*)inter.data(), (std::streamsize)inter.size() * 4);
    const int64_t m = rate == 48000 ? n : (int64_t)pyround((double)n * 48000 / rate);
    samples = pyround(48000 * duration);
    if (m < samples) FAIL("Vidu Avatar: the audio (%.2f s) is shorter than the duration (%.1f s)", m / 48000.0, duration);
    audio.assign((size_t)2 * samples, 0.f);
    for (int c = 0; c < 2; c++) {
      std::vector<float> x(n);
      for (int64_t i = 0; i < n; i++) x[i] = inter[(size_t)i * ch + std::min(c, ch - 1)];
      if (rate != 48000) x = resample_linear(x, n, m);
      std::copy(x.begin(), x.begin() + samples, audio.begin() + (size_t)c * samples);
    }
    for (const json& r : job.value("ref_timeline", json::array())) {
      std::vector<RefImg> imgs;
      for (const json& ij2 : r.at("images")) {
        const RGBAImage ri = load_rgba(ij2.at("path").get<std::string>(), ij2.at("w").get<int>(), ij2.at("h").get<int>());
        RefImg R;
        std::tie(R.h, R.w) = model_resolution(ri.w, ri.h, side);
        if ((int64_t)R.h * R.w > int64_t(2) * side * side) FAIL("Vidu Avatar: a reference image's aspect ratio cannot fit the grid");
        R.px = to_unit(pil_resize(rgb_of(ri, false), ri.w, ri.h, R.w, R.h, false));
        imgs.push_back(std::move(R));
      }
      if (imgs.size() > 3) FAIL("Vidu Avatar: at most three reference images at a time");
      timeline.push_back({r.at("start").get<double>(), std::move(imgs)});
    }
  } else {
    const json& vj = job.at("video");
    const int vw = vj.at("w").get<int>(), vh = vj.at("h").get<int>();
    int nf = vj.at("frames").get<int>();
    if (job.contains("duration")) nf = std::min(nf, std::max(1, pyround(job.at("duration").get<double>() * 24)));
    if (nf < 1) FAIL("Vidu Editing: the source video has no frames");
    std::tie(H, W) = editing_resolution(side, vw, vh);
    expected = nf;
    inference = std::max(9, nf);
    inference += ((1 - inference) % 4 + 4) % 4;
    if ((size_t)inference * H * W * 12 > (7ull << 30)) FAIL("Vidu Editing: %d frames at %dx%d do not fit host memory", inference, W, H);
    px.assign((size_t)inference * H * W * 3, 0.f);
    {  // frame by frame: the source frames are not all kept
      const std::string vp = vj.at("path").get<std::string>();
      std::ifstream f(vp, std::ios::binary);
      std::vector<uint8_t> fr((size_t)vw * vh * 3);
      for (int i = 0; i < nf; i++) {
        if (!f.read((char*)fr.data(), (std::streamsize)fr.size())) FAIL("%s: expected %d frames of %dx%d", vp.c_str(), nf, vw, vh);
        aa_resize(fr.data(), vw, vh, W, H, px.data() + (size_t)i * H * W * 3);
      }
    }
    for (int i = nf; i < inference; i++)  // the last frame repeated: the causal VAE takes 1 + 4k frames
      std::copy(px.begin() + (size_t)(nf - 1) * H * W * 3, px.begin() + (size_t)nf * H * W * 3, px.begin() + (size_t)i * H * W * 3);
    for (const json& rj : job.value("refs", json::array())) {
      const RGBAImage ri = load_rgba(rj.at("path").get<std::string>(), rj.at("w").get<int>(), rj.at("h").get<int>());
      RefImg R;
      std::tie(R.h, R.w) = editing_resolution(side, ri.w, ri.h);
      R.px = to_unit(pil_resize(rgb_of(ri, true), ri.w, ri.h, R.w, R.h, false));
      refimgs.push_back(std::move(R));
    }
    if (refimgs.size() > 2) FAIL("Vidu Editing: at most two reference images");
  }
  const int gh = H / 16, gw = W / 16, T = gh * gw;
  timings["size"] = strf("%dx%d -> %dx%d", W, H, 2 * W, 2 * H);
  timings["frames"] = expected;
  if (cancel) { ev({{"event", "cancelled"}}); return; }

  // ---- captions: T5Gemma ----
  std::vector<Caption> caps;
  for (const json& s : segs) {
    Caption c;
    c.start = s.value("start", 0.0);
    c.end = s.value("end", 1e30);
    c.ids = s.at("tokens").get<std::vector<int>>();
    if (c.ids.empty()) FAIL("Vidu: an empty caption");
    caps.push_back(std::move(c));
  }
  t.reset();
  ev({{"event", "stage"}, {"stage", "text_encoder"}});
  {
    unload_vidu("t5");
    const WConv conv = te_p.conv(WT::BF16);
    const WT act = te_p.a ? *te_p.a : WT::BF16;  // W-only choices keep bf16 activations (W8A16 etc.)
    if (!(t5_.loaded() && t5_.path() == te_path && t5_.conv() == conv)) {
      make_room(18ull << 30, "vidu");
      const size_t fr = device_free_mem(), keep = (size_t)2560 << 20;
      t5_.load(te_path, conv, act, fr > keep ? fr - keep : 0);
    } else {
      t5_.load(te_path, conv, act);
    }
    for (size_t i = 0; i < caps.size(); i++) {
      Caption& c = caps[i];
      c.h = t5_.encode(c.ids);
      c.L = (int)c.ids.size();
      dump(strf("caption_%zu.f32", i).c_str(), c.h.data(), c.h.size());
    }
    timings["te_mode"] = t5_.mode_desc();
    t5_.unload();
  }
  timings["te_ms"] = t.ms();
  if (cancel) { ev({{"event", "cancelled"}}); return; }

  // ---- Avatar audio conditioning: [8 + 50 duration][64 DAC | 768 wav2vec2] ----
  std::vector<float> feat;
  if (avatar) {
    t.reset();
    ev({{"event", "stage"}, {"stage", "audio_encoder"}});
    unload_vidu("dac w2v");
    if (!vdac_.loaded()) vdac_.load(mpath("audio_vae"));
    if (!vw2v_.loaded()) vw2v_.load(mpath("wav2vec"));
    feat = vidu_avatar_audio(vdac_, vw2v_, audio.data(), samples, duration);
    dump("audio_feat.f32", feat.data(), feat.size());
    unload_vidu("");
    timings["audio_ms"] = t.ms();
  }

  // ---- Wan2.2 VAE encode ----
  t.reset();
  ev({{"event", "stage"}, {"stage", "vae_encode"}});
  unload_vidu("wvae");
  wvae_.load(vae_path, light_path, true, true);
  std::vector<float> source, hr_ref;
  std::vector<std::vector<float>> ref_lat;      // Editing references (or the first source frame)
  std::vector<std::pair<int, int>> ref_grid;
  std::vector<std::vector<std::vector<float>>> tl_lat;  // Avatar timeline references
  std::vector<std::vector<std::pair<int, int>>> tl_grid;
  if (avatar) {
    source = wvae_.encode(px.data(), 1, H, W, true);
    hr_ref = wvae_.encode(hr.data(), 1, 2 * H, 2 * W, true);
    for (auto& [st, imgs] : timeline) {
      tl_lat.emplace_back();
      tl_grid.emplace_back();
      for (const RefImg& R : imgs) {
        tl_lat.back().push_back(wvae_.encode(R.px.data(), 1, R.h, R.w, true));
        tl_grid.back().push_back({R.h / 16, R.w / 16});
      }
    }
  } else {
    source = wvae_.encode(px.data(), inference, H, W, false);
    for (const RefImg& R : refimgs) {
      ref_lat.push_back(wvae_.encode(R.px.data(), 1, R.h, R.w, true));
      ref_grid.push_back({R.h / 16, R.w / 16});
    }
    if (ref_lat.empty()) {  // the official default: the first source latent frame
      ref_lat.emplace_back(source.begin(), source.begin() + (size_t)T * 48);
      ref_grid.push_back({gh, gw});
    }
  }
  dump("px.f32", px.data(), px.size());
  if (avatar) dump("hr_px.f32", hr.data(), hr.size());
  dump("source.f32", source.data(), source.size());
  if (avatar) dump("hr_ref.f32", hr_ref.data(), hr_ref.size());
  std::vector<float>().swap(px);
  std::vector<float>().swap(hr);
  timings["vae_encode_ms"] = t.ms();
  if (cancel) { ev({{"event", "cancelled"}}); return; }

  // ---- backbone ----
  t.reset();
  ev({{"event", "stage"}, {"stage", "load_backbone"}});
  bool pro = false;
  {
    SafeTensors probe(bb_path);
    pro = ViduPro::is_vidu_pro(probe);
    if (!pro && !ViduMini::is_vidu_mini(probe)) FAIL("%s is not a Vidu S3 backbone", bb_path.c_str());
  }
  wvae_.unload();
  unload_vidu(pro ? "pro" : "mini");
  const WConv bb_conv = bb_p.conv(WT::BF16);
  const WT bb_act = bb_p.a ? *bb_p.a : export_act(bb_path);
  const size_t reserve = (size_t)T * 4 * 400000 + (2048ull << 20);  // K / V of the kept chunks + work (spills to host)
  make_room(10ull << 30, "vidu");
  const int chunks = avatar ? 1 + pyround(duration * 2) : (int)(source.size() / ((size_t)T * 48));
  std::vector<std::vector<float>> low;  // per chunk: latent frames [F][gh][gw][48]
  auto run = [&](auto& m) {
    if (!(m.loaded() && m.path() == bb_path)) m.load(bb_path, bb_conv, bb_act, reserve);
    timings["backbone_mode"] = m.mode_desc();
    timings["backbone_load_ms"] = t.ms();
    if ((m.task() == std::decay_t<decltype(m)>::Task::Avatar) != avatar) FAIL("%s is not a Vidu %s backbone", bb_path.c_str(), task.c_str());
    m.reset();
    TorchCpuGen gen(seed);
    DBuf noise((size_t)3 * T * 48 * 4), out((size_t)3 * T * 48 * 4);
    std::vector<float> nz;
    Timer tc;
    if (avatar) {
      const int A = m.audio_dim();
      if (A != 832) FAIL("Vidu Avatar backbone audio width %d", A);
      DBuf fa = upload(feat);
      std::vector<DBuf> caph(caps.size());
      int cur = -1;
      size_t next_ref = 0;
      std::vector<DBuf> rbufs;
      auto refs_at = [&](size_t i) {
        rbufs.clear();
        std::vector<const float*> rp;
        for (const auto& l : tl_lat[i]) {
          rbufs.push_back(upload(l));
          rp.push_back(rbufs.back().template as<float>());
        }
        m.avatar_refs(rp, tl_grid[i]);
      };
      for (int c = 0; c < chunks; c++) {
        const double pt = std::max(0, c - 1) * 0.5;
        int ci = std::max(cur, 0);
        while (ci + 1 < (int)caps.size() && caps[ci + 1].start <= pt) ci++;
        if (!(caps[ci].start <= pt && pt < caps[ci].end)) FAIL("Vidu: the caption timeline does not cover %.1f s", pt);
        if (ci != cur) {
          if (!caph[ci]) caph[ci] = upload(caps[ci].h);
          m.avatar_prompt(caph[ci].template as<float>(), caps[ci].L);
          cur = ci;
        }
        size_t change = SIZE_MAX;
        while (next_ref < timeline.size() && timeline[next_ref].first <= pt) change = next_ref++;
        if (change != SIZE_MAX) refs_at(change);
        tc.reset();
        if (c == 0) {
          DBuf hd = upload(source);
          m.avatar_prefill(hd.template as<float>(), gh, gw, fa.template as<float>());
          std::vector<float> h0(source.size());  // the prefill's output: the head latent in bf16
          for (size_t i = 0; i < h0.size(); i++) h0[i] = bf2f(f2bf(source[i]));
          dump("low_0.f32", h0.data(), h0.size());
          low.push_back(std::move(h0));
        } else {
          nz.resize((size_t)3 * T * 48);
          gen.randn(nz.data(), nz.size());
          h2d(noise.get(), nz.data(), nz.size() * 4);
          m.avatar_chunk(fa.template as<float>() + (size_t)(8 + 25 * (c - 1)) * A, noise.template as<float>(),
                         out.template as<float>());
          low.push_back(download<float>(out.get(), (size_t)3 * T * 48));
          dump(strf("low_%d.f32", c).c_str(), low.back().data(), low.back().size());
        }
        ev({{"event", "step"}, {"step", c + 1}, {"total", chunks}, {"ms", tc.ms()}});
        if (cancel) return;
      }
    } else {
      DBuf cap = upload(caps[0].h);
      std::vector<DBuf> rb;
      std::vector<const float*> rp;
      for (const auto& l : ref_lat) {
        rb.push_back(upload(l));
        rp.push_back(rb.back().template as<float>());
      }
      DBuf src = upload(source);
      m.edit_prefill(cap.template as<float>(), caps[0].L, rp, ref_grid, gh, gw);
      for (int c = 0; c < chunks; c++) {
        tc.reset();
        nz.resize((size_t)T * 48);
        gen.randn(nz.data(), nz.size());
        h2d(noise.get(), nz.data(), nz.size() * 4);
        m.edit_chunk(src.template as<float>() + (size_t)c * T * 48, noise.template as<float>(), out.template as<float>());
        low.push_back(download<float>(out.get(), (size_t)T * 48));
        dump(strf("low_%d.f32", c).c_str(), low.back().data(), low.back().size());
        ev({{"event", "step"}, {"step", c + 1}, {"total", chunks}, {"ms", tc.ms()}});
        if (cancel) return;
      }
    }
  };
  if (pro) run(vpro_);
  else run(vmini_);
  if (cancel) { ev({{"event", "cancelled"}}); return; }
  timings["backbone_ms"] = t.ms();
  if (pro) timings["expert_read_s"] = vpro_.expert_read_seconds();

  // ---- refiner windows + LightVAE streaming decode ----
  t.reset();
  ev({{"event", "stage"}, {"stage", "refine"}});
  unload_vidu("refiner wvae");
  make_room(8ull << 30, "vidu");
  const WConv rf_conv = rf_p.conv(WT::BF16);
  const WT rf_act = rf_p.a ? *rf_p.a : export_act(rf_path);
  if (!(vref_.loaded() && vref_.path() == rf_path)) vref_.load(rf_path, rf_conv, rf_act, (size_t)T * 4 * 200000 + (1536ull << 20));
  if ((vref_.task() == ViduRefiner::Task::Avatar) != avatar) FAIL("%s is not a Vidu %s refiner", rf_path.c_str(), task.c_str());
  timings["refiner_mode"] = vref_.mode_desc();
  wvae_.load(vae_path, light_path, true, true);
  vref_.reset();
  std::vector<std::vector<float>> windows;
  if (avatar) {
    std::vector<float> w0 = low[0];
    if (low.size() > 1) w0.insert(w0.end(), low[1].begin(), low[1].end());
    windows.push_back(std::move(w0));
    for (size_t i = 2; i < low.size(); i++) windows.push_back(std::move(low[i]));
  } else {
    windows = std::move(low);
  }
  low.clear();
  const std::string outv = job.at("output_video").get<std::string>();
  std::ofstream fo(outv + ".tmp", std::ios::binary);
  if (!fo) FAIL("cannot write %s", outv.c_str());
  const int OH = 2 * H, OW = 2 * W;
  const size_t fpx = (size_t)OH * OW * 3;
  std::vector<uint8_t> rgb(fpx);
  int written = 0, decoded = 0;
  DBuf ref = avatar ? upload(hr_ref) : DBuf(), dac;
  DBuf lr, rout;
  std::vector<float> fr;
  if (avatar) {  // the DAC rows of the conditioning
    std::vector<float> d((size_t)(feat.size() / 832) * 64);
    for (size_t i = 0; i < d.size() / 64; i++) std::copy(feat.begin() + i * 832, feat.begin() + i * 832 + 64, d.begin() + i * 64);
    dac = upload(d);
  }
  wvae_.decode_begin();
  for (size_t i = 0; i < windows.size(); i++) {
    Timer tw;
    const int F = (int)(windows[i].size() / ((size_t)T * 48));
    lr = upload(windows[i]);
    if (rout.size() < (size_t)(F + 1) * 4 * T * 48 * 4) rout = DBuf((size_t)(F + 1) * 4 * T * 48 * 4);
    const int n = vref_.refine(lr.as<float>(), F, gh, gw, ref ? ref.as<float>() : nullptr,
                               avatar ? dac.as<float>() + (size_t)(8 + 25 * i) * 64 : nullptr, avatar ? 25 : 0, nullptr, seed,
                               rout.as<float>());
    const std::vector<float> lat = download<float>(rout.get(), (size_t)n * 4 * T * 48);
    dump(strf("refined_%zu.f32", i).c_str(), lat.data(), lat.size());
    fr.clear();
    const int m = wvae_.decode_chunk(lat.data(), n, 2 * gh, 2 * gw, fr);
    const int want = i == 0 ? 1 + 4 * (n - 1) : 4 * n;
    if (m != want) FAIL("Vidu decode window %zu: %d frames, expected %d", i, m, want);
    for (int k = 0; k < m && written < expected; k++, written++) {
      const float* s = fr.data() + (size_t)k * fpx;
      for (size_t j = 0; j < fpx; j++) rgb[j] = (uint8_t)std::nearbyint((s[j] + 1.f) * 127.5f);
      fo.write((const char*)rgb.data(), (std::streamsize)fpx);
    }
    decoded += m;
    if (i + 1 < windows.size()) {  // feedback: the last decoded frame as the next window's reference
      const std::vector<float> fb = wvae_.encode(fr.data() + (size_t)(m - 1) * fpx, 1, OH, OW, true);
      ref = upload(fb);
    }
    ev({{"event", "decode_frame"}, {"frame", std::min(decoded, expected)}, {"total", expected}, {"ms", tw.ms()}});
    if (cancel) break;
  }
  wvae_.decode_end();
  fo.close();
  unload_vidu("");  // every stage reloads what it needs: nothing is worth keeping for the next job
  if (cancel) {
    std::remove((outv + ".tmp").c_str());
    ev({{"event", "cancelled"}});
    return;
  }
  if (written != expected) FAIL("Vidu: decoded %d frames, expected %d", written, expected);
  std::rename((outv + ".tmp").c_str(), outv.c_str());
  timings["refine_decode_ms"] = t.ms();

  // ---- Avatar mux audio: one frame (2000 samples) of silence, then the input, cut at the video end ----
  int64_t asamples = 0;
  if (avatar && job.contains("output_audio")) {
    asamples = (int64_t)expected * 2000;
    std::vector<float> a((size_t)asamples * 2, 0.f);
    for (int64_t i = 2000; i < asamples && i - 2000 < samples; i++)
      for (int c = 0; c < 2; c++) a[(size_t)i * 2 + c] = audio[(size_t)c * samples + (i - 2000)];
    std::ofstream(job.at("output_audio").get<std::string>(), std::ios::binary)
        .write((const char*)a.data(), (std::streamsize)a.size() * 4);
  }
  timings["total_ms"] = total.ms();
  device_trim();
  ev({{"event", "done"}, {"output_video", outv}, {"width", OW}, {"height", OH}, {"frames", expected}, {"fps", 24},
      {"audio_samples", asamples}, {"sample_rate", 48000}, {"seed", seed}, {"watermark", true}, {"timings", timings}});
}

}  // namespace korat
