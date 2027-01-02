// LTX: what a job is given, as latents. Pictures and videos through the video VAE's encoder at each stage's size, sounds through the audio VAE's.
#include <algorithm>
#include <cmath>
#include "pipeline/ltx_run.h"

namespace korat {

std::vector<float> read_f32(const std::string& path, size_t n) {
  std::vector<float> v(n);
  std::ifstream f(path, std::ios::binary);
  if (!f) FAIL("cannot read %s", path.c_str());
  f.read((char*)v.data(), (std::streamsize)(n * 4));
  if ((size_t)f.gcount() != n * 4) FAIL("%s: %zu values expected", path.c_str(), n);
  return v;
}

LtxFrames LtxFrames::of(const json& j, const char* what) {
  LtxFrames o;
  o.path = j.at("path").get<std::string>();
  o.w = j.at("w").get<int>(); o.h = j.at("h").get<int>(); o.n = j.value("frames", 1); o.from = j.value("from", 0);
  o.deep = j.value("bits", 8) == 16;
  o.alpha = j.value("alpha", o.n == 1 && !o.deep);
  if (o.deep && o.alpha) FAIL("%s: frames of 16 bits have no alpha", what);
  if (o.w < 1 || o.h < 1 || o.n < 1 || o.from < 0) FAIL("%s: %d frames of %d x %d", what, o.n, o.w, o.h);
  return o;
}

void LtxFrames::read(int i, int W, int H, std::vector<float>& out) {
  if (W < 1 || H < 1 || w % W || h % H || w / W != h / H) FAIL("%s: %d x %d pixels where %d x %d are needed", path.c_str(), w, h, W, H);
  const int px = alpha ? 4 : 3, k = w / W;
  std::vector<uint8_t> b((size_t)w * h * px * (deep ? 2 : 1));
  if (!f) f = std::make_shared<std::ifstream>(path, std::ios::binary);
  f->clear();
  f->seekg((std::streamoff)(from + std::clamp(i, 0, n - 1)) * (std::streamoff)b.size());
  f->read((char*)b.data(), (std::streamsize)b.size());
  if (!*f) FAIL("%s: frame %d is not there", path.c_str(), i);
  std::vector<float> all((size_t)w * h * 3);
  if (deep)
    for (size_t i = 0; i < all.size(); i++) all[i] = (float)(b[i * 2] | b[i * 2 + 1] << 8) / 32767.5f - 1.f;
  for (size_t p = 0; p < (size_t)w * h && !deep; p++) {
    const int a = alpha ? b[p * 4 + 3] : 255;
    for (int c = 0; c < 3; c++) all[p * 3 + c] = (b[p * px + c] * a + 255 * (255 - a)) / 255.f / 127.5f - 1.f;
  }
  if (k == 1) {
    out = std::move(all);
    return;
  }
  out.resize((size_t)W * H * 3);
  const float one = 1.f / (float)(k * k);
  for (int y = 0; y < H; y++)
    for (int x = 0; x < W; x++)
      for (int c = 0; c < 3; c++) {
        float s = 0.f;
        for (int v = 0; v < k; v++)
          for (int u = 0; u < k; u++) {
            const float q = all[((size_t)(k * y + v) * w + k * x + u) * 3 + c];
            s = u || v ? s + q : q;
          }
        out[((size_t)y * W + x) * 3 + c] = one * s;
      }
}

// the video VAE's encoder on the card
void Engine::ltx_encoder(LtxRun& r) {
  if (ltx_.vae.serves(r.vae) && ltx_.vae.has_encoder()) return;
  r.ev({{"event", "stage"}, {"stage", "vae_encode"}});
  size_t most = (size_t)r.W * r.H;
  for (const LtxGuide& g : r.guides)
    if (g.own) most = std::max(most, (size_t)g.src.w * g.src.h);
  ltx_room(r.vae, false, most * 1200 + (256ull << 20), "video VAE", {"vae."});
  ltx_.vae.load(r.vae, true, false);
  r.mean = ltx_.vae.mean(), r.sd = ltx_.vae.std();
}

// ---- frames [from, from + n) of a source as latents at W x H; lead: the first latent frame stands for eight pictures like the others (a clip that does not begin the
// video: a picture more is put in front and its latents dropped)
LtxLatent Engine::ltx_encode(LtxRun& r, LtxFrames& s, const std::function<int(int)>& frame, int n, int W, int H, bool lead) {
  if (W % 32 || H % 32) FAIL("LTX: a guide of %d x %d", W, H);
  std::string key = strf("%s|%dx%d|%d", s.path.c_str(), W, H, lead);
  for (int i = 0; i < n; i++) key += strf(i ? ",%d" : "|%d", s.from + frame(i));
  if (auto it = r.seen.find(key); it != r.seen.end()) return it->second;
  ltx_encoder(r);
  const int T = lead ? n + 1 : n;
  if ((T - 1) % 8) FAIL("internal: %d frames for the video VAE", T);
  LtxLatent z;
  z.f = (T - 1) / 8 + 1; z.h = H / 32; z.w = W / 32;
  std::vector<float> px;
  with_room("VAE encode", ltx_.dit.loaded() ? &ltx_.dit.weights() : nullptr, [&] {
    z.x = ltx_.vae.encode([&](int i) {
      if (r.cancel) FAIL("cancelled");
      s.read(frame(lead ? std::max(0, i - 1) : i), W, H, px);
      return px.data();
    }, T, H, W);
  });
  return r.seen[key] = lead ? z.cut(1, z.f - 1) : z;
}

std::vector<float> Engine::ltx_encode_sound(LtxRun& r, const std::string& path, size_t samples, size_t from, size_t n) {
  if (r.sound_vae.empty()) FAIL("a sound needs LTX's audio VAE (\"audio_vae\")");
  if (from >= samples) return {};
  n = std::min(n, samples - from);
  const std::string key = strf("%s|%zu|%zu", path.c_str(), from, n);
  if (auto it = r.heard.find(key); it != r.heard.end()) return it->second;
  std::vector<float> s(n * 2);
  {
    std::ifstream f(path, std::ios::binary);
    if (!f) FAIL("cannot read %s", path.c_str());
    f.seekg((std::streamoff)from * 8);
    f.read((char*)s.data(), (std::streamsize)(n * 8));
    if (!f) FAIL("%s: short read", path.c_str());
  }
  if (!ltx_.ears.loaded() || ltx_.ears.path() != r.sound_vae) {
    ltx_room(r.sound_vae, false, (512ull << 20) + n * 24, "audio VAE", {"audio_vae.encoder."});
    ltx_.ears.load(r.sound_vae);
  }
  std::vector<float> z;
  with_room("sound encode", ltx_.dit.loaded() ? &ltx_.dit.weights() : nullptr, [&] { z = ltx_.ears.encode(s.data(), n); });
  return r.heard[key] = z;
}

// the vector an MSR LoRA has learnt for its reference of number `slot` (reference_slot_embedding.*, for voices reference_audio_slot_embedding.*): a small network of
// sines of slot / 16
std::vector<float> ltx_slot_vector(const std::vector<LoraSpec>& loras, bool voice, int slot) {
  for (const LoraSpec& l : loras) {
    SafeTensors st(l.path);
    for (const char* p : {"diffusion_model.", ""}) {
      const std::string b = std::string(p) + (voice ? "reference_audio_slot_embedding." : "reference_slot_embedding.");
      if (!st.has(b + "net.0.weight")) continue;
      const std::vector<float> fr = st.to_f32(b + "frequencies"), w0 = st.to_f32(b + "net.0.weight"), b0 = st.to_f32(b + "net.0.bias"), w2 = st.to_f32(b + "net.2.weight"), b2 = st.to_f32(b + "net.2.bias");
      const size_t K = 1 + 2 * fr.size(), h = b0.size(), n = b2.size();
      if (w0.size() != K * h || w2.size() != h * n || n != 128) FAIL("%s: an unexpected slot embedding", l.path.c_str());
      std::vector<float> x{(float)slot / 16.f}, y(h), o(n);
      for (float f : fr) x.push_back(sinf(x[0] * f));
      for (float f : fr) x.push_back(cosf(x[0] * f));
      for (size_t i = 0; i < h; i++) {
        float s = b0[i];
        for (size_t k = 0; k < K; k++) s += w0[i * K + k] * x[k];
        y[i] = s / (1.f + expf(-s));
      }
      for (size_t i = 0; i < n; i++) {
        o[i] = b2[i];
        for (size_t k = 0; k < h; k++) o[i] += w2[i * h + k] * y[k];
      }
      return o;
    }
  }
  return {};
}
static void add_vector(std::vector<float>& z, const std::vector<float>& v) {
  for (size_t i = 0; i < z.size() && !v.empty(); i++) z[i] += v[i % v.size()];
}

// ---- everything a window goes by, onto its latents at W x H
void Engine::ltx_conditions(LtxRun& r, LtxState& s, const LtxWindow& w, int W, int H, int stage) {
  const int h = H / 32, wd = W / 32, lat = w.latents(), own = w.start + w.carry, end = w.start + w.frames;
  for (LtxKey& k : r.keys) {
    const int n = k.src.n;
    const float strength = stage ? k.strength2 : k.strength;
    if (k.guide) {
      // (a place outside the video belongs to the window with the nearest frame)
      const int near = std::clamp(k.at, 0, r.F - 1);
      if (near < own || near >= end) continue;
      const int at = k.at - w.start, frames = n < 9 ? 1 : (n - 1) / 8 * 8 + 1;
      const bool lead = at != 0 && frames > 1;
      if (lead && (at - 1) % 8) FAIL("a clip beside the video begins at frame 0 or 1 + 8 k, not %d", k.at);
      const int m = lead ? n / 8 * 8 : frames;
      s.guide(ltx_encode(r, k.src, [](int i) { return i; }, m, W, H, lead), strength, at);
      continue;
    }
    // latent frames of the whole video it covers: from frame 0 one picture and then eight each, elsewhere eight each
    if (k.at && (k.at - 1) % 8 && n > 1) FAIL("a clip in the video begins at frame 0 or 1 + 8 k, not %d", k.at);
    if (k.at && n == 1) {  // (one picture in the place of eight, as the makers' --image .. replace)
      if ((k.at - 1) % 8) FAIL("a picture in the place of the video's own frames stands at frame 0 or 1 + 8 k, not %d", k.at);
      const int l = (k.at + 7) / 8 - w.start / 8;
      if (l < w.carried() || l >= lat) continue;
      s.replace(ltx_encode(r, k.src, [](int) { return 0; }, 1, W, H, false), strength, l);
      continue;
    }
    const int g0 = (k.at + 7) / 8, cover = k.at ? n / 8 : (n - 1) / 8 + 1;  // [g0, g0 + cover)
    const int a = std::max(g0, w.start / 8 + w.carried()), b = std::min({g0 + cover, w.start / 8 + lat});
    if (a >= b) continue;
    const bool lead = k.at != 0;
    LtxLatent z = ltx_encode(r, k.src, [](int i) { return i; }, lead ? cover * 8 : (cover - 1) * 8 + 1, W, H, lead);
    s.replace(z.cut(a - g0, b - a), strength, a - w.start / 8);
    if (!k.sound.empty() && r.sound && !s.still_a) {  // (the tokens its frames last, as far as the window has them)
      const std::vector<float> q = ltx_encode_sound(r, k.sound, k.samples, 0, k.samples);
      const int t0 = LtxDiT::audio_tokens(k.at, r.fps), first = LtxDiT::audio_tokens(w.start, r.fps), t1 = std::min({t0 + (int)(q.size() / 128), LtxDiT::audio_tokens(k.at + n, r.fps), first + r.n_sound(w.frames)});
      const int from = std::max(t0, LtxDiT::audio_tokens(own, r.fps));
      if (from < t1) s.replace_sound(q.data() + (size_t)(from - t0) * 128, t1 - from, strength, from - first);
    }
  }
  for (LtxGuide& g : r.guides) {
    if (stage && !g.twice) continue;
    if (!g.own && (W % (32 * g.space) || H % (32 * g.space))) FAIL("a guide 1 / %d of the size needs a video whose sides are multiples of %d", g.space, 32 * g.space * (stage ? 1 : r.stages));
    const auto [gw, gh] = g.size(W, H, r.W);
    LtxLatent z;
    int skip = 0;
    if (g.hold || g.src.n == 1) {  // a still
      const int n = std::max(1, g.hold);
      z = ltx_encode(r, g.src, [](int) { return 0; }, n, gw, gh, false);
    } else {
      std::vector<int> at{w.start};
      for (int i = 1; i < w.frames; i += g.every) at.push_back(w.start + i);
      while (!at.empty() && at.back() >= g.src.n) at.pop_back();
      if (at.empty()) continue;
      at.resize((at.size() - 1) / 8 * 8 + 1);
      z = ltx_encode(r, g.src, [&](int i) { return at[i]; }, (int)at.size(), gw, gh, false);
      if (w.carry) skip = 1 + (w.carry + 8 * g.every - 2) / (8 * g.every);
    }
    if (g.slot) {
      const std::vector<float> v = ltx_slot_vector(r.loras[0], false, g.slot);
      if (v.empty()) FAIL("references by number need a LoRA that has learnt them (MSR)");
      add_vector(z.x, v);
    }
    std::vector<float> att{g.attention};
    if (!g.seen.empty()) {  // (made for the first stage's size: the others have no use of it)
      const size_t hw = (size_t)z.h * z.w, n = hw * std::max(1, g.seen_f);
      std::vector<uint8_t> b(n);
      std::ifstream file(g.seen, std::ios::binary);
      file.read((char*)b.data(), (std::streamsize)n);
      if (!file || (g.seen_f != 1 && g.seen_f < z.f)) FAIL("a guide's mask is not there, or not %d x %d x %d", z.f, z.h, z.w);
      att.clear();
      for (int f = skip; f < z.f; f++)
        for (size_t i = 0; i < hw; i++) att.push_back(g.attention * b[(g.seen_f == 1 ? 0 : f * hw) + i] / 255.f);
    }
    s.reference(z, g.strength, g.space, g.every, skip, g.at, std::move(att));
  }
  if (r.sound && !s.still_a)
    for (const LtxVoice& v : r.voices) {
      std::vector<float> z = ltx_encode_sound(r, v.path, v.samples, 0, v.samples);
      if (v.slot) {
        const std::vector<float> e = ltx_slot_vector(r.loras[0], true, v.slot);
        if (e.empty()) FAIL("voices by number need a LoRA that has learnt them (MSR V2)");
        z.resize(std::min(z.size(), (size_t)125 * 128));  // (its windows are five seconds long)
        add_vector(z, e);
      }
      s.voice(z.data(), (int)(z.size() / 128), v.strength, v.gap);
    }
  (void)h; (void)wd;
}

}  // namespace korat
