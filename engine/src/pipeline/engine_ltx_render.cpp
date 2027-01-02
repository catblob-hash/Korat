
//   stage 1   half the size, with keyframe slots on the seams of the clip's segments (24 or 32 frames each)
//   stage 2   the size, those slots and the video raised, the first stage's latents beside it as the reference of the makers' detailing LoRA (x 0.5)
//   rounds    0, 1 or 2 times twice the frame rate: the latents through the temporal upscaler, then half the noise schedule again in 2^round tiles of whole segments. The
//             seams' keyframes hold a tile (x 0.95), slots in the middles of the segments make the next ones; a tile begins with the last keyframe before its seam and
//             what the tile before made behind it
//   "spatial" 2: everything so far at half the size (stage 1 at a quarter), then twice the size once more (run_spatial_epilogue): the keyframes as pictures, stretched and encoded anew,
//             each a guide at full strength; the raised latents detailed in the last round's tiles of time, one after the other, each step over tiles of the picture of at most 32 x 32
//             places, with the half-size video as the detailing LoRA's reference
// The sound is the first stage's, given to the rounds as it is. The keyframes that are left go to the decoder.
#include <algorithm>
#include <cmath>
#include <map>
#include "pipeline/lanczos.h"
#include "pipeline/ltx_run.h"

namespace korat {

namespace {

std::vector<int> seams_of(int F, int& canvas) {
  const int n = F - 1, pad24 = (24 - n % 24) % 24, pad32 = (32 - n % 32) % 32, seg = pad24 < pad32 ? 24 : 32;
  canvas = n + (seg == 24 ? pad24 : pad32) + 1;
  std::vector<int> o;
  for (int p = seg; p < canvas; p += seg) o.push_back(p);
  return o;
}

struct Tile { int start, end; std::vector<int> anchors, slots; int p0() const { return start * 8; } int p1() const { return (end - 1) * 8; } };
std::vector<Tile> tiles_of(const std::vector<int>& seams, int tiles) {
  std::vector<Tile> o;
  const int n = (int)seams.size(), k = std::min(tiles, n);
  for (int i = 0, at = 0; i < k; i++) {
    Tile t;
    t.start = at ? seams[at - 1] / 8 + 1 : 0;
    at += n / k + (i < n % k);
    t.end = seams[at - 1] / 8 + 1;
    for (int j = 0; j < n; j++) {
      const int mid = ((j ? seams[j - 1] : 0) + seams[j]) / 2;
      if (seams[j] >= t.p0() && seams[j] <= t.p1()) t.anchors.push_back(seams[j]);
      if (mid >= t.p0() && mid <= t.p1()) t.slots.push_back(mid);
    }
    o.push_back(t);
  }
  return o;
}

std::vector<float> resampled(const std::vector<float>& a, double from, double to, int n) {
  const int all = (int)(a.size() / 128);
  std::vector<float> o((size_t)n * 128);
  const double step = (to - from) / n;
  for (int i = 0; i < n; i++) {
    const float p = std::clamp((float)from + (float)step * (float)i, 0.f, (float)(all - 1));
    const int lo = (int)floorf(p), hi = std::min(lo + 1, all - 1);
    const float w = p - (float)lo;
    for (int c = 0; c < 128; c++) o[(size_t)i * 128 + c] = a[(size_t)lo * 128 + c] * (1.f - w) + a[(size_t)hi * 128 + c] * w;
  }
  return o;
}
float guiding_fps(float fps) { return fps > 30.f ? 60.f : fps; }
using Planes = std::map<int, LtxLatent>;                            // keyframes by picture frame
LtxLatent stacked(const Planes& p) {
  std::vector<LtxLatent> l;
  for (auto& kv : p) l.push_back(kv.second);
  return LtxLatent::joined(l);
}
std::vector<int> places(const Planes& p) {
  std::vector<int> o;
  for (auto& kv : p) o.push_back(kv.first);
  return o;
}
Planes planes(const std::vector<int>& at, const LtxLatent& z) {
  Planes o;
  for (size_t i = 0; i < at.size(); i++) o[at[i]] = z.cut((int)i, 1);
  return o;
}

int detail_tiles(int cells) { return std::max(1, (cells - 2 + 29) / 30); }
}  // namespace


std::vector<LtxLatent> Engine::ltx_stretch(LtxRun& r, const std::vector<LtxLatent>& in) {
  if (in.empty()) return {};
  const int h = in[0].h, w = in[0].w, H = 32 * h, W = 32 * w;
  std::vector<std::vector<uint8_t>> px;
  ltx_.vae.unload();
  r.ev({{"event", "stage"}, {"stage", "vae_decode"}});
  if (r.pixels.empty()) {
    ltx_room(r.vae, false, LtxVideoVAE::decode_bytes(h, w), "video VAE", {"vae.decoder.", "vae.per_channel_statistics."});
    ltx_.vae.load(r.vae, false, true);
  } else {
    ltx_room(r.pixels, ltx_.pix.loaded() && ltx_.pix.path() == r.pixels, size_t(1) << 30, "diffusion decoder");
    ltx_.pix.load(r.pixels);
  }
  LtxDiffVAE::Tiles tl;  // (theirs are decoded whole; in tiles only where the card has no room for one)
  if (!r.pixels.empty()) {
    LtxDiffVAE::Tiles one;
    one.on = false;
    const size_t room = dev().total_mem - std::min<size_t>(dev().total_mem / 4, size_t(2) << 30);
    if (ltx_.pix.decode_bytes(1, h, w, one) <= room) tl = one;
    ltx_room(r.pixels, true, ltx_.pix.decode_bytes(1, h, w, tl), "diffusion decoder");
  }
  with_room("video decode", ltx_.dit.loaded() ? &ltx_.dit.weights() : nullptr, [&] {
    px.clear();
    for (size_t i = 0; i < in.size(); i++) {
      if (r.cancel) FAIL("cancelled");
      const auto give = [&](const uint8_t* v, int) { px.emplace_back(v, v + (size_t)H * W * 3); };
      if (r.pixels.empty()) ltx_.vae.decode_rgb(in[i].x.data(), 1, h, w, give);
      else ltx_.pix.decode_rgb(in[i].x.data(), 1, h, w, r.seed + 4000 + i, tl, give);
      if (px.size() != i + 1) FAIL("internal: %zu pictures of %zu keyframes", px.size(), i + 1);
    }
  });
  ltx_.pix.unload();
  ltx_.vae.unload();
  std::vector<LtxLatent> out;
  std::vector<float> seen, wide, big;
  ltx_encoder(r);
  for (const auto& p : px) {
    const std::vector<uint8_t> two = lanczos_x2(p.data(), W, H);
    std::vector<float> v(two.size());
    for (size_t k = 0; k < v.size(); k++) v[k] = two[k] / 127.5f - 1.f;
    LtxLatent z{1, 2 * h, 2 * w, {}};
    with_room("VAE encode", ltx_.dit.loaded() ? &ltx_.dit.weights() : nullptr, [&] { z.x = ltx_.vae.encode([&](int) { return v.data(); }, 1, 2 * H, 2 * W); });
    if (getenv("KORAT_DUMP_DIR")) seen.insert(seen.end(), p.begin(), p.end()), wide.insert(wide.end(), two.begin(), two.end()), big.insert(big.end(), z.x.begin(), z.x.end());
    out.push_back(std::move(z));
  }
  ltx_dump("ltx_key_pictures.f32", seen), ltx_dump("ltx_key_stretched.f32", wide), ltx_dump("ltx_key_latents.f32", big);
  return out;
}

// z, a: the video's latents and the sound's; at, slots: the keyframes the model has made. r.F and r.fps become the finished video's. false: cancelled
bool Engine::ltx_render(LtxRun& r, const std::vector<float>& sigmas, const std::vector<float>& sigmas2, const std::string& sampler, LtxLatent& z, std::vector<float>& a,
                        std::vector<int>& at, LtxLatent& slots) {
  const json R = r.job.at("render"), M = r.job.at("models");
  const int rounds = R.value("rounds", 0), asked = r.F, spatial = R.value("spatial", 1);
  if (r.stages != 2 || !r.v25 || r.guided) FAIL("\"render\" is LTX-2.5's distilled model in two stages");
  if (rounds < 0 || rounds > 2) FAIL("the frame rate is doubled 0, 1 or 2 times, not %d", rounds);
  if (spatial != 1 && spatial != 2) FAIL("the size is doubled once or twice, not %d times", spatial);
  if (spatial == 2 && (r.W % 128 || r.H % 128)) FAIL("twice the size twice: width/height must be multiples of 128");
  if (rounds && r.time_upscaler.empty()) FAIL("twice the frame rate needs the latent upscaler for time (models.time_upscaler)");
  if (r.windows.size() > 1) FAIL("\"render\" makes a video in one piece");
  if (!M.contains("detailing_lora")) FAIL("\"render\" needs the makers' detailing LoRA (models.detailing_lora: ..ic-lora-pixel-spatial-upscaler-x2..)");
  const std::string lora = M["detailing_lora"].is_string() ? M["detailing_lora"].get<std::string>() : M["detailing_lora"].at("path").get<std::string>();
  r.loras[1].push_back({lora, M["detailing_lora"].is_object() ? M["detailing_lora"].value("strength", 0.5f) : 0.5f});

  int canvas = 0;
  const std::vector<int> seams = seams_of(r.F, canvas);
  r.F = canvas;
  r.windows = ltx_windows(canvas, 0, 25);
  const LtxWindow whole = r.windows[0];
  const float fps = r.fps;
  const int W = r.W / spatial, H = r.H / spatial;  // of everything but the last step up
  const int f = whole.latents(), h = H / 32, w = W / 32, stages = 2 + rounds + (spatial - 1);

  // ---- what it goes by, through the encoders before the transformer comes ----
  LtxState s(f, h / 2, w / 2, fps, r.n_sound(canvas));
  if (!r.given_sound.empty()) {
    std::vector<float> q = r.given_sound;
    q.resize((size_t)r.n_sound(canvas) * 128, 0.f);
    s = LtxState(f, h / 2, w / 2, fps, r.n_sound(canvas), {}, q);
    s.still_sound();
  }
  ltx_conditions(r, s, whole, W / 2, H / 2, 0);
  s.slots(seams);
  {
    LtxState later(f, h, w, fps, 1);
    ltx_conditions(r, later, whole, W, H, 1);
  }
  if (spatial == 2)
    for (LtxKey& k : r.keys)
      if (k.src.n == 1) ltx_encode(r, k.src, [](int) { return 0; }, 1, r.W, r.H, false);
  ltx_.ears.unload();
  ltx_.vae.unload();

  auto stage = [&](LtxState& x, const std::vector<float>& sg, int loras, int part, int tile, int tiles, std::optional<float> eta, bool cut = false) {
    LtxStage g;
    g.sigmas = sg; g.loras = loras; g.sampler = eta ? "euler_ancestral" : sampler; g.part = part; g.parts = stages; g.window = tile; g.windows = tiles; g.eta = eta;
    if (cut) g.tiles_h = detail_tiles(r.H / 32), g.tiles_w = detail_tiles(r.W / 32);
    x.noise(r.rng, sg[0], sg[0]);
    return ltx_stage(r, x, g);
  };
  if (!stage(s, sigmas, 0, 0, 0, 1, {})) return false;
  LtxLatent half = s.video();
  a = s.sound();
  Planes keys = planes(seams, s.made());

  // ---- stage 2 ----
  r.ev({{"event", "stage"}, {"stage", "upscale"}});
  Timer tu;
  {
    const LtxLatent up = ltx_upscale(r, half, false), upk = ltx_upscale(r, stacked(keys), false);
    ltx_.up.unload();
    ltx_dump("ltx_up.f32", up.x), ltx_dump("ltx_up_slots.f32", upk.x);
    s = LtxState(f, h, w, guiding_fps(fps), r.n_sound(canvas), up, a);
    if (!r.given_sound.empty()) s.still_sound();
    ltx_conditions(r, s, whole, W, H, 1);
    s.slots(seams, upk);
    s.reference(half, 1.f, 2, 1, 0);
  }
  double upscaling = tu.ms();
  if (!stage(s, sigmas2, 1, 1, 0, 1, {})) return false;
  z = s.video();
  keys = planes(seams, s.made());

  // ---- pieces of time: whole segments, one after the other, each beginning with what is there of the one before ----

  struct Piece { int origin = 0, from = 0, pinned = 0, resume = 0; LtxLatent x; };
  auto piece = [](const Tile& t, bool first, const Planes& have, const LtxLatent& video) {
    Piece p;
    p.from = t.start;
    if (first) {
      p.x = video.cut(t.start, t.end - t.start);
      return p;
    }
    const int seam = (t.start - 1) * 8;
    auto it = have.lower_bound(seam);
    if (it == have.begin()) FAIL("internal: no keyframe before frame %d", seam);
    p.origin = (--it)->first;
    if (p.origin % 8) FAIL("internal: a keyframe at %d", p.origin);
    p.from = p.origin / 8 + 1;
    p.pinned = 1 + (seam - p.origin) / 8;
    p.resume = seam + 1;
    p.x = LtxLatent::joined({it->second, video.cut(p.from, t.end - p.from)});
    return p;
  };
  const double seconds = canvas / (double)fps;
  auto begun = [&](const Piece& p, int h, int w, float rate) {  // its state, with the sound that belongs to it
    const float gf = guiding_fps(rate);
    const int frames = (p.x.f - 1) * 8 + 1, na = r.sound ? std::max(1, LtxDiT::audio_tokens(frames, gf)) : 0;
    const double all_a = (double)(a.size() / 128);
    LtxState y(p.x.f, h, w, gf, na, p.x, na ? resampled(a, p.origin / rate / seconds * all_a, (p.origin + frames) / rate / seconds * all_a, na) : std::vector<float>());
    y.still_sound();
    return y;
  };
  auto pictures = [&](LtxState& y, const Piece& p, int least, int W, int H, int scale) {  // (rebase_image_conditionings)
    const int last = p.origin + (p.x.f - 1) * 8;
    for (LtxKey& k : r.keys) {
      const int at = k.at * scale;
      if (k.src.n != 1 || at < std::max(p.origin, least) || at > last) continue;
      const LtxLatent q = ltx_encode(r, k.src, [](int) { return 0; }, 1, W, H, false);
      if (at == p.origin && !k.guide) y.replace(q, k.strength2, 0);
      else y.guide(q, k.strength2, at - p.origin);
    }
  };
  auto carried = [](LtxState& y, const Piece& p, const LtxLatent& before, int base) {
    const LtxLatent head = p.x.cut(0, 1);
    y.replace(p.pinned > 1 ? LtxLatent::joined({head, before.cut(p.from - base, p.pinned - 1)}) : head, 1.f, 0);
  };

  // ---- twice the frames, round by round ----
  const std::vector<float> late{0.975f, 0.909375f, 0.725f, 0.421875f, 0.f};
  int F = canvas;
  float rate = fps;
  std::vector<Tile> last{{0, f, {}, {}}};
  for (int round = 1; round <= rounds; round++) {
    r.ev({{"event", "stage"}, {"stage", "upscale"}});
    tu.reset();
    const LtxLatent up = ltx_upscale(r, z, true);
    ltx_.up.unload();
    ltx_dump(strf("ltx_up_%d.f32", round).c_str(), up.x);
    upscaling += tu.ms();
    F = 2 * (F - 1) + 1;
    rate *= 2.f;
    Planes scaled;
    for (auto& [p, l] : keys) scaled[2 * p] = l;
    const std::vector<Tile> tiles = tiles_of(places(scaled), 1 << round);
    Planes all = scaled;
    std::vector<LtxLatent> parts;
    LtxLatent before;       // the tile before, and the canvas' latent frame its first one is
    int base = 0;
    for (size_t i = 0; i < tiles.size(); i++) {
      const Tile& t = tiles[i];
      const Piece q = piece(t, !i, all, up);
      const LtxLatent& x = q.x;
      const int origin = q.origin;
      LtxState y = begun(q, h, w, rate);
      pictures(y, q, 0, W, H, 1 << round);
      for (int p : t.anchors)
        if (p >= q.resume) y.guide(scaled.at(p), 0.95f, p - origin);
      if (!t.slots.empty()) {
        std::vector<int> local;
        std::vector<LtxLatent> init;
        for (int p : t.slots) {
          local.push_back(p - origin);
          init.push_back(x.cut(std::clamp((int)nearbyint((p - origin) / 8.0), 0, x.f - 1), 1));
        }
        y.slots(local, LtxLatent::joined(init));
      }
      if (i) carried(y, q, before, base);
      if (!stage(y, late, 0, 1 + round, (int)i, (int)tiles.size(), 0.5f)) return false;
      const LtxLatent v = y.video(), made = y.made();
      parts.push_back(v.cut(q.pinned, v.f - q.pinned));
      for (size_t j = 0; j < t.slots.size(); j++) all.emplace(t.slots[j], made.cut((int)j, 1));
      base = i ? q.from - 1 : t.start;
      before = v;
    }
    last = tiles;
    z = LtxLatent::joined(parts);
    if (z.f != (F - 1) / 8 + 1) FAIL("internal: %d latent frames of %d", z.f, (F - 1) / 8 + 1);
    ltx_dump(strf("ltx_round_%d.f32", round).c_str(), z.x);
    keys = all;
  }

  // ---- twice the size once more ----
  if (spatial == 2) {
    std::vector<int> at_;
    std::vector<LtxLatent> small;
    for (auto& [p, l] : keys) at_.push_back(p), small.push_back(l);
    // (without a picture for it the video's own first frame holds the beginning)
    const bool opened = std::any_of(r.keys.begin(), r.keys.end(), [](const LtxKey& k) { return k.src.n == 1 && k.at == 0; });
    if (!opened) small.push_back(z.cut(0, 1));
    Timer te;
    std::vector<LtxLatent> big = ltx_stretch(r, small);
    r.timings["keyframes_ms"] = te.ms();
    LtxLatent opening;
    if (!opened) opening = std::move(big.back()), big.pop_back();
    Planes all;
    for (size_t i = 0; i < at_.size(); i++) all[at_[i]] = std::move(big[i]);
    r.ev({{"event", "stage"}, {"stage", "upscale"}});
    tu.reset();
    const LtxLatent up = ltx_upscale(r, z, false);
    ltx_.up.unload();
    ltx_.vae.unload();
    ltx_dump("ltx_up_size.f32", up.x);
    upscaling += tu.ms();
    std::vector<LtxLatent> parts;
    LtxLatent before;
    int base = 0;
    for (size_t i = 0; i < last.size(); i++) {
      const Tile& t = last[i];
      const Piece q = piece(t, !i, all, up);
      LtxState y = begun(q, 2 * h, 2 * w, rate);
      pictures(y, q, q.resume, r.W, r.H, 1 << rounds);
      for (auto& [p, l] : all)
        if (p >= std::max(q.origin, q.resume) && p <= t.p1()) y.guide(l, 1.f, p - q.origin);
      if (opening && !i) y.guide(opening, 1.f, 0);
      const int g = i ? q.from - 1 : t.start;
      y.reference(z.cut(g, t.end - g), 1.f, 2, 1, 0);
      if (i) carried(y, q, before, base);
      if (!stage(y, sigmas2, 1, 2 + rounds, (int)i, (int)last.size(), {}, true)) return false;
      const LtxLatent v = y.video();
      parts.push_back(v.cut(q.pinned, v.f - q.pinned));
      base = i ? q.from - 1 : t.start;
      before = v;
    }
    z = LtxLatent::joined(parts);
    if (z.f != up.f) FAIL("internal: %d latent frames of %d", z.f, up.f);
    keys = all;
  }
  r.timings["upscale_ms"] = upscaling;

  // ---- the frames that were asked for ----
  r.F = (asked - 1) * (1 << rounds) + 1;
  r.fps = rate;
  z = z.cut(0, (r.F - 1) / 8 + 1);
  if (r.sound) a.resize(std::min(a.size(), (size_t)std::max(1, LtxDiT::audio_tokens(r.F, rate)) * 128));
  for (auto it = keys.begin(); it != keys.end();) it = it->first < r.F ? std::next(it) : keys.erase(it);
  at = places(keys);
  slots = keys.empty() ? LtxLatent() : stacked(keys);
  return true;
}

}  // namespace korat
