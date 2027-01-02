// Kandinsky ImageSR 2.0: tiled one-step super-resolution (x1 enhancement, x2, x4), following the official
// kandinsky_image_sr pipeline:
//  * the input (RGB, alpha dropped like PIL's convert("RGB")) is replicate-padded to at least one low-res tile
//    (tile / scale) and cut into tiles with stride int(lq_tile (1 - overlap));
//  * each tile is bicubic-upsampled to the 1024 px output tile (torch bicubic, align_corners False, A = -0.75; x1
//    takes the tile as is), clamped to [0, 1], encoded by the FLUX.1 VAE (posterior mode, x 0.3611, no shift),
//    corrected in one step x0 = lq - t v at the baked timestep t, decoded (/ 0.3611) and clamped to [-1, 1];
//  * tiles are blended with boundary-aware Hann windows (full weight on the image borders), normalised by the
//    summed weights, cropped to scale x the input size and truncated to 8 bits.

// most 1024 (their places multiples of 16, Hann windows), corrected in one step as one latent, decoded in tiles, cropped, and its low frequencies put back to the enlarged picture's by
// five levels of the undecimated wavelet. Pictures whose latent takes more memory than the card has go through the transformer in overlapping pieces of the same kind.
// "vae" may be the tiny autoencoder (models/tiny_vae.h) for either.
// Job: {"model": "ksr", "models": {"dit", "vae"}, "image": {path, w, h} (raw RGBA), "scale": 1 | 2 | 4,
//       "creativity": 0..8 | "t": raw timestep (default: the bundle's per-scale default), "overlap": 0.25,
//       "precision": {"dit": {w, a, attn}}, "output": path}  -> RGBA [scale h][scale w]
#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstring>
#include <functional>
#include "arch/nahood.h"
#include "arch/tile_rows.h"
#include "arch/vsr.h"
#include "core/parallel.h"
#include "pipeline/engine.h"
#include "pipeline/engine_util.h"

namespace korat {

namespace {

// torch.nn.functional.interpolate(mode="bicubic", align_corners=False): the separable taps along one axis of length
// n -> m, idx / wt [m][4] (applied on the GPU by kern::ksr_prep, rows then the weighted row sum)
void bicubic_taps(int n, int m, std::vector<int>& idx, std::vector<float>& wt) {
  const float A = -0.75f;
  auto cc1 = [&](float x) { return ((A + 2.f) * x - (A + 3.f)) * x * x + 1.f; };
  auto cc2 = [&](float x) { return ((A * x - 5.f * A) * x + 8.f * A) * x - 4.f * A; };
  const float sc = (float)n / (float)m;
  idx.resize((size_t)m * 4);
  wt.resize((size_t)m * 4);
  for (int x = 0; x < m; x++) {
    const float s = sc * ((float)x + 0.5f) - 0.5f;
    const float f = floorf(s), t = s - f;
    float* c = &wt[(size_t)x * 4];
    c[0] = cc2(t + 1.f);
    c[1] = cc1(t);
    c[2] = cc1(1.f - t);
    c[3] = cc2(2.f - t);
    for (int k = 0; k < 4; k++) idx[(size_t)x * 4 + k] = std::min(n - 1, std::max(0, (int)f - 1 + k));
  }
}

std::vector<int> tile_positions(int length, int tile, int stride) {
  if (length <= tile) return {0};
  std::vector<int> p;
  for (int v = 0; v < length - tile; v += stride) p.push_back(v);
  if (p.back() + tile < length) p.push_back(length - tile);
  return p;
}

std::vector<float> hann(int n, bool lo_full, bool hi_full) {
  std::vector<float> w(n);
  for (int i = 0; i < n; i++) w[i] = (float)(0.5 - 0.5 * cos(2.0 * M_PI * i / n));
  if (lo_full)
    for (int i = 0; i < n / 2; i++) w[i] = 1.f;
  if (hi_full)
    for (int i = n / 2; i < n; i++) w[i] = 1.f;
  return w;
}


// bundles whose recorded x1 default is 0.025 (the released bundle records 0.05)
const float kCreative1[9] = {0.005f, 0.015f, 0.025f, 0.035f, 0.05f, 0.07f, 0.086f, 0.1f, 0.118f};
const float kCreative2[9] = {0.07f, 0.086f, 0.118f, 0.134f, 0.15f, 0.18f, 0.21f, 0.27f, 0.3f};
const float kCreative4[9] = {0.17f, 0.1885f, 0.207f, 0.2255f, 0.244f, 0.278f, 0.312f, 0.346f, 0.38f};


std::pair<std::vector<int>, int> vae_grid(int n, int side, double overlap) {
  if (n <= side) return {{0}, n};
  const int count = 1 + (int)ceil((n - side) / (side * (1 - overlap)));
  const int length = std::min(side, (int)ceil((n + (count - 1) * side * overlap) / count / 16) * 16);
  std::vector<int> p;
  for (int i = 0; i < count; i++) p.push_back((int)nearbyint((double)i * (n - length) / (count - 1) / 16) * 16);
  return {p, length};
}
// the windows of the tiles along a side (length `len` at places `at` of n), over their sum: adding the windowed tiles is then the weighted mean
std::vector<std::vector<float>> shares(const std::vector<int>& at, int len, int n) {
  std::vector<std::vector<float>> w;
  std::vector<double> sum(n, 0);
  for (int p : at) {
    w.push_back(hann(len, p == 0, p + len == n));
    for (int i = 0; i < len; i++) sum[p + i] += w.back()[i];
  }
  for (size_t k = 0; k < at.size(); k++)
    for (int i = 0; i < len; i++) w[k][i] = (float)(w[k][i] / std::max(sum[at[k] + i], 1e-8));
  return w;
}
// [h][w][C] tiles into and out of a map of W a row, on the host
void add_tile(std::vector<float>& map, int W, const std::vector<float>& t, int y, int x, int h, int w, int C, const std::vector<float>& wy, const std::vector<float>& wx) {
  parallel_for(h, 16, [&](int i) {
    for (int j = 0; j < w; j++) {
      const float f = wy[i] * wx[j];
      float* d = &map[((size_t)(y + i) * W + x + j) * C];
      const float* s = &t[((size_t)i * w + j) * C];
      for (int c = 0; c < C; c++) d[c] += f * s[c];
    }
  });
}
std::vector<float> cut_tile(const std::vector<float>& map, int W, int y, int x, int h, int w, int C) {
  std::vector<float> t((size_t)h * w * C);
  for (int i = 0; i < h; i++) std::copy_n(&map[((size_t)(y + i) * W + x) * C], (size_t)w * C, &t[(size_t)i * w * C]);
  return t;
}

constexpr float kTinyShift = 0.1159f * 0.3611f;  // the tiny autoencoder's latents have FLUX's shift, the transformer's have none

}  // namespace

FMap Engine::ksr_decode(const std::vector<float>& x0, int h, int w) {
  std::vector<float> z(x0.size());
  if (tiny_.loaded()) {
    for (size_t i = 0; i < z.size(); i++) z[i] = x0[i] - kTinyShift;
    return tiny_.decode(z, h, w);
  }
  constexpr int C = KsrDiT::CIN;
  FMap xl;
  xl.H = h; xl.W = w; xl.C = C; xl.Cp = pad32(C);
  std::vector<uint16_t> b((size_t)h * w * xl.Cp, 0);
  for (size_t i = 0; i < (size_t)h * w; i++)
    for (int c = 0; c < C; c++) b[i * xl.Cp + c] = f2bf(x0[i * C + c] / 0.3611f);
  xl.buf = upload(b);
  return fvae_.decode_map(std::move(xl));
}

// a picture [Hp][Wp][3] in -1 .. 1 (NHWC bf16, 32 channels) -> its latent [h / 8][w / 8][16] as the transformer takes it
std::vector<float> Engine::ksr_encode(FMap x) {
  constexpr int C = KsrDiT::CIN;
  FMap m = tiny_.loaded() ? tiny_.encode(std::move(x)) : fvae_.encode_map(std::move(x));
  DBuf z((size_t)m.px() * C * 4);
  kern::ksr_lat(m.p(), m.Cp, m.px(), C, tiny_.loaded() ? 1.f : 0.3611f, z.as<float>(), st_main());
  std::vector<float> v = download<float>(z.get(), (size_t)m.px() * C);
  if (tiny_.loaded())
    for (float& f : v) f += kTinyShift;
  return v;
}

// ImageSR Flash: src (raw RGBA) enlarged by `scale` -> bytes [scale h][scale w][4]; empty: cancelled
std::vector<uint8_t> Engine::ksr_flash(const RGBAImage& src, int scale, float t, int ti, float overlap, bool free, const std::function<void(json)>& ev, const std::atomic<bool>& cancel, json& timings) {
  constexpr int C = KsrDiT::CIN, kSide = 1024;
  const int W0 = src.w, H0 = src.h, w = W0 * scale, h = H0 * scale;
  const int wp = w + std::max(496 - w, (16 - w % 16) % 16), hp = h + std::max(496 - h, (16 - h % 16) % 16);
  const auto [ys, th] = vae_grid(hp, kSide, overlap);
  const auto [xs, tw] = vae_grid(wp, kSide, overlap);
  const int nt = (int)(ys.size() * xs.size()), lw = wp / 8, lh = hp / 8;
  // what the transformer takes at once
  const size_t room = device_free_mem() + scratch_cached() + ksr_.weights().vram_bytes();
  auto fits = [&](int a, int b) { return ksr_.work_bytes(kern::na_rows(a / 2, b / 2)) + (1024ull << 20) <= room; };
  int side = 1 << 20;
  if (!fits(lh, lw)) {
    for (side = 1024; side > 128 && !fits(std::min(side, lh), std::min(side, lw)); side -= 64) {}
    LOGI("ImageSR Flash: a latent of %d x %d goes through the transformer in pieces of %d", lw, lh, side);
  }
  const auto [ly, plh] = vae_grid(lh, side, 0.125);
  const auto [lx, plw] = vae_grid(lw, side, 0.125);
  const int np = (int)(ly.size() * lx.size()), total = std::max(1, 2 * nt + 5 * np);
  int done = 0;
  Timer step_t;
  auto step = [&](int n) {
    done += n;
    ev({{"event", "step"}, {"step", done}, {"total", total}, {"ms", step_t.ms()}});
    step_t.reset();
  };
  // ---- the enlarged picture's tiles, encoded: rows and columns behind the picture repeat its last ----
  Timer t1;
  std::vector<float> lat((size_t)lh * lw * C, 0.f);
  {
    std::vector<float> img((size_t)H0 * W0 * 3);
    for (size_t i = 0; i < (size_t)H0 * W0; i++)
      for (int c = 0; c < 3; c++) img[i * 3 + c] = src.px[i * 4 + c] / 255.f;
    DBuf dimg = upload(img);
    auto taps = [&](int n, int m, int all, std::vector<int>& idx, std::vector<float>& wt) {
      if (scale == 1) {
        idx.resize((size_t)n * 4), wt.assign((size_t)n * 4, 0.f);
        for (int i = 0; i < n; i++) idx[i * 4] = idx[i * 4 + 1] = idx[i * 4 + 2] = idx[i * 4 + 3] = i, wt[i * 4 + 1] = 1.f;
      } else {
        bicubic_taps(n, m, idx, wt);
      }
      for (int i = m; i < all; i++)
        for (int k = 0; k < 4; k++) idx.push_back(idx[(size_t)(m - 1) * 4 + k]), wt.push_back(wt[(size_t)(m - 1) * 4 + k]);
    };
    std::vector<int> iy, ix;
    std::vector<float> wy, wx;
    taps(H0, h, hp, iy, wy);
    taps(W0, w, wp, ix, wx);
    DBuf dyi = upload(iy), dyw = upload(wy), dxi = upload(ix), dxw = upload(wx);
    const auto sy = shares([&] { std::vector<int> v; for (int y : ys) v.push_back(y / 8); return v; }(), th / 8, lh);
    const auto sx = shares([&] { std::vector<int> v; for (int x : xs) v.push_back(x / 8); return v; }(), tw / 8, lw);
    for (size_t r = 0; r < ys.size(); r++)
      for (size_t c = 0; c < xs.size(); c++) {
        if (cancel) return {};
        std::vector<float> z;
        with_room("ImageSR", &ksr_.weights(), [&] {
          FMap x;
          x.H = th; x.W = tw; x.C = 3; x.Cp = 32;
          x.buf = DBuf((size_t)th * tw * 32 * 2);
          kern::ksr_prep_rows(dimg.as<float>(), W0, 0, 0, tw, th, dyi.as<int>() + (size_t)ys[r] * 4, dyw.as<float>() + (size_t)ys[r] * 4, dxi.as<int>() + (size_t)xs[c] * 4, dxw.as<float>() + (size_t)xs[c] * 4,
                         x.p(), st_main());
          z = ksr_encode(std::move(x));
        });
        add_tile(lat, lw, z, ys[r] / 8, xs[c] / 8, th / 8, tw / 8, C, sy[r], sx[c]);
        step(1);
      }
  }
  timings["vae_encode_ms"] = t1.ms();
  // ---- the step ----
  t1.reset();
  std::vector<float> x0((size_t)lh * lw * C, 0.f);
  {
    const auto sy = shares(ly, plh, lh), sx = shares(lx, plw, lw);
    for (size_t r = 0; r < ly.size(); r++)
      for (size_t c = 0; c < lx.size(); c++) {
        if (cancel) return {};
        std::vector<float> z = np == 1 ? lat : cut_tile(lat, lw, ly[r], lx[c], plh, plw, C), v;
        with_room("ImageSR", &ksr_.weights(), [&] {
          DBuf dz = upload(z), dv(z.size() * 4);
          const sched::FreeRounding rounds(free);
          ksr_.forward(dz.as<float>(), plh, plw, ti, dv.as<float>());
          v = download<float>(dv.get(), z.size());
        });
        for (size_t i = 0; i < z.size(); i++) z[i] -= t * v[i];
        if (np == 1) x0 = std::move(z);
        else add_tile(x0, lw, z, ly[r], lx[c], plh, plw, C, sy[r], sx[c]);
        step(5);
      }
  }
  timings["dit_ms"] = t1.ms();
  // ---- decoded into -1 + 2 (weighted mean of the tiles in 0 .. 1), cropped ----
  t1.reset();
  device_trim();
  DBuf top;
  {
    const size_t n = (size_t)hp * wp;
    DBuf acc, sum;
    with_room("ImageSR", &ksr_.weights(), [&] { acc = DBuf(n * 3 * 4); sum = DBuf(n * 4); });
    HIP_CHECK(hipMemsetD32Async(acc.get(), (int)0xbf800000, n * 3, st_main()));
    auto sy = shares(ys, th, hp), sx = shares(xs, tw, wp);
    for (auto& v : sy)
      for (float& f : v) f *= 2;
    for (size_t r = 0; r < ys.size(); r++)
      for (size_t c = 0; c < xs.size(); c++) {
        if (cancel) return {};
        const std::vector<float> z = cut_tile(x0, lw, ys[r] / 8, xs[c] / 8, th / 8, tw / 8, C);
        DBuf wy = upload(sy[r]), wx = upload(sx[c]);
        with_room("ImageSR", &ksr_.weights(), [&] {
          const FMap o = ksr_decode(z, th / 8, tw / 8);
          kern::ksr_blend_rows(o.p(), o.Cp, tw, th, wy.as<float>(), wx.as<float>(), ys[r], xs[c], wp, acc.as<float>(), sum.as<float>(), st_main());
          sync();
        });
        step(1);
      }
    sum = DBuf();
    if (hp == h && wp == w) {
      top = std::move(acc);
    } else {
      with_room("ImageSR", &ksr_.weights(), [&] { top = DBuf((size_t)h * w * 3 * 4); });
      HIP_CHECK(hipMemcpy2DAsync(top.get(), (size_t)w * 12, acc.get(), (size_t)wp * 12, (size_t)w * 12, h, hipMemcpyDeviceToDevice, st_main()));
      sync();
    }
  }
  device_trim();
  timings["vae_decode_ms"] = t1.ms();
  // ---- top + b^5(low - top), b: 3 x 3 binomial, its steps 1 .. 16 apart ----
  t1.reset();
  std::vector<uint8_t> out((size_t)h * w * 4);
  {
    std::vector<float> low((size_t)h * w * 3), img((size_t)H0 * W0 * 3);
    for (size_t i = 0; i < (size_t)H0 * W0; i++)
      for (int c = 0; c < 3; c++) img[i * 3 + c] = src.px[i * 4 + c] / 255.f;
    std::vector<int> iy, ix;
    std::vector<float> wy, wx;
    if (scale != 1) bicubic_taps(H0, h, iy, wy), bicubic_taps(W0, w, ix, wx);
    parallel_for(h, 16, [&](int y) {
      std::vector<float> row((size_t)W0 * 3);
      float* d = &low[(size_t)y * w * 3];
      if (scale == 1) {
        std::copy_n(&img[(size_t)y * w * 3], (size_t)w * 3, d);
      } else {
        for (int k = 0; k < 4; k++) {
          const float* s = &img[(size_t)iy[(size_t)y * 4 + k] * W0 * 3];
          const float f = wy[(size_t)y * 4 + k];
          for (int i = 0; i < W0 * 3; i++) row[i] += f * s[i];
        }
        for (int x = 0; x < w; x++)
          for (int c = 0; c < 3; c++) {
            float v = 0;
            for (int k = 0; k < 4; k++) v += wx[(size_t)x * 4 + k] * row[(size_t)ix[(size_t)x * 4 + k] * 3 + c];
            d[x * 3 + c] = v;
          }
      }
      for (int i = 0; i < w * 3; i++) d[i] = std::min(1.f, std::max(0.f, d[i])) * 2.f - 1.f;
    });
    with_room("ImageSR", &ksr_.weights(), [&] {
      const size_t bytes = low.size() * 4;
      DBuf m = upload(low), a(bytes), b(bytes), y((size_t)h * w * 3);
      for (int i = 0; i < 5; i++) {
        kern::BlurArgs p;
        p.H = h; p.W = w; p.d = 1 << i;
        p.x = i == 0 ? top.as<float>() : i & 1 ? a.as<float>() : b.as<float>();
        if (i == 0) p.m = m.as<float>();
        if (i == 4) p.top = top.as<float>(), p.y = y.get();
        else p.y = i & 1 ? b.get() : a.get();
        kern::blur_step(p, st_main());
      }
      const std::vector<uint8_t> rgb = download<uint8_t>(y.get(), (size_t)h * w * 3);
      parallel_for(h, 64, [&](int r) {
        for (int x = 0; x < w; x++) {
          const size_t i = (size_t)r * w + x;
          out[i * 4] = rgb[i * 3], out[i * 4 + 1] = rgb[i * 3 + 1], out[i * 4 + 2] = rgb[i * 3 + 2], out[i * 4 + 3] = 255;
        }
      });
    });
  }
  timings["colour_ms"] = t1.ms();
  timings["tiles"] = nt;
  if (np > 1) timings["pieces"] = np;
  return out;
}

void Engine::generate_ksr(const json& job, const Emit& emit, const std::atomic<bool>& cancel) {
  const std::string id = job.value("id", "");
  auto ev = [&](json j) { j["id"] = id; emit(j); };
  Timer total;
  json timings;
  const json& M = job.at("models");
  const std::string dit_path = M.at("dit").get<std::string>();
  const std::string vae_path = M.at("vae").get<std::string>();
  const json P = job.value("precision", json::object());
  const StagePrec dit_p = parse_stage(P, "dit", kAutoDefault);
  const WConv dit_conv = dit_p.conv(WT::BF16);
  const int scale = job.value("scale", 4);
  if (scale != 1 && scale != 2 && scale != 4) FAIL("scale must be 1, 2 or 4");
  float tstep;
  if (job.contains("t") && job["t"].is_number()) {
    tstep = job["t"].get<float>();
  } else if (job.contains("creativity") && job["creativity"].is_number()) {
    const int c = job["creativity"].get<int>();
    if (c < 0 || c > 8) FAIL("creativity must be 0..8");
    tstep = (scale == 1 ? kCreative1 : scale == 2 ? kCreative2 : kCreative4)[c];
  } else {
    tstep = scale == 1 ? 0.05f : scale == 2 ? 0.15f : 0.244f;
  }
  const float overlap = job.value("overlap", 0.25f);
  if (!(overlap >= 0.f && overlap < 1.f)) FAIL("overlap must lie in [0, 1)");
  const json& I = job.at("image");
  RGBAImage src = load_rgba(I.at("path").get<std::string>(), I.at("w").get<int>(), I.at("h").get<int>());
  const int W0 = src.w, H0 = src.h;
  if (W0 < 1 || H0 < 1) FAIL("empty input image");

  // ---- models ----
  Timer t;
  ev({{"event", "stage"}, {"stage", "load_dit"}});
  static const bool mem_log = getenv("KORAT_BATCH_MEM") != nullptr;
  // what a job holds next to the DiT: a tile's working memory, the input, the fp32 accumulators and the 8-bit output, the
  // latents of kTiles tiles, the VAE itself. The DiT's blocks past that are streamed from RAM.
  constexpr int kTiles = 32;  // tiles that go through a stage before the next one starts
  const size_t px_in = (size_t)std::max(W0, 1024 / scale) * std::max(H0, 1024 / scale), px_out = px_in * scale * scale;
  // (a tile's stages one after another: its decode takes the most, 1089 MiB in the scratch pool with the card's cap)
  const size_t work = decode_room(kFlux2Decode, 1024, 1024) + (256ull << 20) + px_in * 12 + (px_out * 16 <= (2ull << 30) ? px_out * 20 : 0) + kTiles * (2ull << 20) +
                      (fvae_.loaded() && fvae_.path() == vae_path ? 0 : (size_t)(256ull << 20));
  bool tiny;
  {
    const SafeTensors v(vae_path);
    tiny = TinyVae::is(v) && !v.has("decoder.conv_in.weight");
  }
  if (ksr_.loaded() && ksr_.path() == dit_path && conv_serves(ksr_.conv(), dit_conv, ksr_.weight_type(), ksr_.native_act())) {
    vram_.fit(ksr_.weights(), work, "ksr", "ImageSR DiT");
  } else {
    ksr_.unload();
    SafeTensors probe(dit_path);
    size_t need = 0;
    for (auto& kv : probe.all()) {
      const TInfo& ti = kv.second;
      need += (ti.dt == DT::BF16 || ti.dt == DT::F16) && ti.shape.size() == 2 && ti.numel() > (1 << 20)
                  ? (size_t)ti.numel() * dit_conv.bits() / 8
                  : stored_gpu_bytes(probe, kv.first, ti);
    }
    make_room(need + work, "ksr");
    const sched::FreeRounding rounds(dit_p.free);
    ksr_.load(dit_path, dit_conv, work);
  }
  ksr_.set_act({dit_p.a ? *dit_p.a : ksr_.native_act(), dit_p.by});
  ksr_.set_attn8(dit_p.attn8);
  const int ti = ksr_.timestep_index(tstep);
  if (ti < 0) FAIL("timestep %g is not baked into this ImageSR bundle", tstep);
  if (tiny) {
    if (!tiny_.loaded() || tiny_.path() != vae_path) tiny_.load(vae_path);
    if (tiny_.zc() != KsrDiT::CIN) FAIL("%s: a tiny autoencoder of %d channels; ImageSR has FLUX.1's 16 (taef1)", vae_path.c_str(), tiny_.zc());
  } else {
    tiny_.unload();
    ensure_fvae(vae_path);
  }
  if (!tiny && (!fvae_.flux1() || fvae_.zc() != KsrDiT::CIN)) FAIL("Kandinsky ImageSR needs the FLUX.1 (16 channel) VAE; %s is another VAE", vae_path.c_str());
  if (mem_log)
    LOGI("ImageSR: DiT %.2f GiB, VAE %.2f GiB, %.2f GiB free for the tiles", ksr_.bytes() / 1073741824.0, fvae_.bytes() / 1073741824.0,
         device_free_mem() / 1073741824.0);
  timings["dit_mode"] = ksr_.mode_desc();
  timings["dit_load_ms"] = t.ms();
  timings["t"] = tstep;

  if (ksr_.flash()) {
    ev({{"event", "stage"}, {"stage", "sampling"}});
    const std::vector<uint8_t> out = ksr_flash(src, scale, tstep, ti, overlap, dit_p.free, ev, cancel, timings);
    if (out.empty()) { ev({{"event", "cancelled"}}); return; }
    const std::string outp = job.at("output").get<std::string>();
    save_rgba(outp, out);
    timings["total_ms"] = total.ms();
    device_trim();
    ev({{"event", "done"}, {"output", outp}, {"width", W0 * scale}, {"height", H0 * scale}, {"timings", timings}});
    return;
  }

  // ---- tiles ----
  // Everything per tile stays on the GPU (bicubic up-sampling, VAE in / out, the one-step update, the Hann blend),
  // with the arithmetic of the former host loops (see kern::ksr_*), so the output is unchanged; outputs whose fp32
  // accumulators would not fit comfortably (> 2 GiB) blend on the host instead.
  const int tile = ksr_.latent_size() * 8;
  if (tile % scale) FAIL("tile %d not divisible by the scale", tile);
  const int lq = tile / scale;
  const int stride = std::max(1, (int)(lq * (1.0 - overlap)));
  const int Hp = std::max(H0, lq), Wp = std::max(W0, lq);
  std::vector<float> img((size_t)Hp * Wp * 3);
  for (int y = 0; y < Hp; y++)
    for (int x = 0; x < Wp; x++) {
      const uint8_t* p = &src.px[((size_t)std::min(y, H0 - 1) * W0 + std::min(x, W0 - 1)) * 4];  // replicate pad
      for (int c = 0; c < 3; c++) img[((size_t)y * Wp + x) * 3 + c] = p[c] / 255.f;
    }
  src.px.clear();
  const std::vector<int> tops = tile_positions(Hp, lq, stride), lefts = tile_positions(Wp, lq, stride);
  const int OH = Hp * scale, OW = Wp * scale;
  const bool dev_acc = (size_t)OH * OW * 16 <= (2ull << 30);
  std::vector<float> acc, wsum;
  DBuf dacc, dwsum;
  if (dev_acc) {
    dacc = DBuf((size_t)OH * OW * 3 * 4);
    dwsum = DBuf((size_t)OH * OW * 4);
    dacc.zero();
    dwsum.zero();
  } else {
    acc.assign((size_t)OH * OW * 3, 0.f);
    wsum.assign((size_t)OH * OW, 0.f);
  }
  const int ntiles = (int)(tops.size() * lefts.size());
  const float sf = 0.3611f;
  const int lat = tile / 8;
  const int64_t lpx = (int64_t)lat * lat;
  DBuf dimg = upload(img);
  img = std::vector<float>();
  DBuf dyi, dyw;
  if (scale != 1) {
    std::vector<int> ti_;
    std::vector<float> tw_;
    bicubic_taps(lq, tile, ti_, tw_);
    dyi = upload(ti_);
    dyw = upload(tw_);
  }
  // Hann windows: [first / inner / last / only] tile along an axis
  DBuf dhann[4];
  for (int k = 0; k < 4; k++) dhann[k] = upload(hann(tile, k == 0 || k == 3, k == 2 || k == 3));
  auto hidx = [](size_t i, size_t n) { return n == 1 ? 3 : i == 0 ? 0 : i + 1 == n ? 2 : 1; };
  // Tiles go through the stages in groups (all of them encoded, then the DiT, then decoded and blended in order): each
  // stage keeps its working memory instead of taking it from the other two at every tile.
  const size_t lat_n = (size_t)lpx * KsrDiT::CIN;
  DBuf dz(std::min(ntiles, kTiles) * lat_n * 4), dv(std::min(ntiles, kTiles) * lat_n * 4);
  ev({{"event", "stage"}, {"stage", "sampling"}});
  double stage_ms[3] = {0, 0, 0};
  size_t pk[3] = {0, 0, 0}, pool[3] = {0, 0, 0};  // (KORAT_BATCH_MEM) most in use at once, what the pool keeps for it
  int last_k = -1;
  // a tile's share of the progress: encode, DiT, decode
  const int share[3] = {1, 5, 2}, whole = 8;
  int units = 0;
  Timer step_t;
  auto stage = [&](int k, const std::function<void()>& f) {  // one tile through stage k
    Timer tt;
    const bool first = mem_log && k != last_k;
    if (first) device_trim();
    last_k = k;
    const size_t base = mem_log ? (scratch_peak_reset(), scratch_in_use()) : 0;
    with_room("ImageSR", &ksr_.weights(), f);
    sync();
    if (mem_log) {
      pk[k] = std::max(pk[k], scratch_peak_reset() - base);
      pool[k] = std::max(pool[k], scratch_in_use() - base + scratch_cached());
    }
    stage_ms[k] += tt.ms();
    const int before = units / whole;
    units += share[k];
    if (units / whole > before) {
      ev({{"event", "step"}, {"step", units / whole}, {"total", ntiles}, {"ms", step_t.ms()}});
      step_t.reset();
    }
  };
  for (int t0 = 0; t0 < ntiles; t0 += kTiles) {
    const int nt = std::min(kTiles, ntiles - t0);
    auto row = [&](int i) { return (size_t)(t0 + i) / lefts.size(); };
    auto col = [&](int i) { return (size_t)(t0 + i) % lefts.size(); };
    auto lq_lat = [&](int i) { return dz.as<float>() + i * lat_n; };
    auto vel = [&](int i) { return dv.as<float>() + i * lat_n; };
    for (int i = 0; i < nt; i++) {
      if (cancel) { ev({{"event", "cancelled"}}); return; }
      // low-res tile -> output tile size, clamped, [-1, 1], bf16 -> FLUX.1 posterior mode x sf
      stage(0, [&] {
        FMap xin;
        xin.H = xin.W = tile; xin.C = 3; xin.Cp = 32;
        xin.buf = DBuf((size_t)tile * tile * 32 * 2);
        kern::ksr_prep(dimg.as<float>(), Wp, tops[row(i)], lefts[col(i)], tile, scale == 1 ? nullptr : dyi.as<int>(),
                       scale == 1 ? nullptr : dyw.as<float>(), scale == 1 ? nullptr : dyi.as<int>(),
                       scale == 1 ? nullptr : dyw.as<float>(), xin.p(), st_main());
        if (tiny) {
          h2d(lq_lat(i), ksr_encode(std::move(xin)).data(), lat_n * 4);
          return;
        }
        FMap m = fvae_.encode_map(std::move(xin));
        kern::ksr_lat(m.p(), m.Cp, lpx, KsrDiT::CIN, sf, lq_lat(i), st_main());
      });
    }
    for (int i = 0; i < nt; i++) {
      if (cancel) { ev({{"event", "cancelled"}}); return; }
      stage(1, [&] { const sched::FreeRounding rounds(dit_p.free); ksr_.forward(lq_lat(i), lat, lat, ti, vel(i)); });
    }
    for (int i = 0; i < nt; i++) {
      if (cancel) { ev({{"event", "cancelled"}}); return; }
      const size_t r = row(i), c = col(i);
      FMap o;
      stage(2, [&] {
        if (tiny) {
          std::vector<float> z = download<float>(lq_lat(i), lat_n);
          const std::vector<float> v = download<float>(vel(i), lat_n);
          for (size_t k = 0; k < lat_n; k++) z[k] -= tstep * v[k];
          o = ksr_decode(z, lat, lat);
          return;
        }
        FMap xl;
        xl.H = xl.W = lat; xl.C = KsrDiT::CIN; xl.Cp = pad32(KsrDiT::CIN);
        xl.buf = DBuf((size_t)lpx * xl.Cp * 2);
        kern::ksr_x0(lq_lat(i), vel(i), lpx, KsrDiT::CIN, tstep, sf, xl.Cp, xl.p(), st_main());
        o = fvae_.decode_map(std::move(xl));
      });
      const int oy = tops[r] * scale, ox = lefts[c] * scale;
      if (dev_acc) {
        kern::ksr_blend(o.p(), o.Cp, tile, dhann[hidx(r, tops.size())].as<float>(), dhann[hidx(c, lefts.size())].as<float>(), oy,
                        ox, OW, dacc.as<float>(), dwsum.as<float>(), st_main());
      } else {
        auto ob = download<uint16_t>(o.p(), (size_t)o.px() * o.Cp);
        const std::vector<float> hy = hann(tile, r == 0, r + 1 == tops.size()), hx = hann(tile, c == 0, c + 1 == lefts.size());
        for (int y = 0; y < tile; y++)
          for (int x = 0; x < tile; x++) {
            const float w = hy[y] * hx[x];
            const size_t d = (size_t)(oy + y) * OW + ox + x;
            for (int k = 0; k < 3; k++) {
              const float sv = fminf(1.f, fmaxf(-1.f, bf2f(ob[((size_t)y * tile + x) * o.Cp + k])));
              acc[d * 3 + k] += (sv + 1.f) * 0.5f * w;
            }
            wsum[d] += w;
          }
      }
    }
  }
  sync();
  if (mem_log)
    LOGI("ImageSR tile: scratch peak / pool %.0f / %.0f MiB encode, %.0f / %.0f DiT, %.0f / %.0f decode", pk[0] / 1048576.0,
         pool[0] / 1048576.0, pk[1] / 1048576.0, pool[1] / 1048576.0, pk[2] / 1048576.0, pool[2] / 1048576.0);
  timings["tiles"] = ntiles;
  timings["vae_encode_ms"] = stage_ms[0];
  timings["dit_ms"] = stage_ms[1];
  timings["vae_decode_ms"] = stage_ms[2];

  // ---- normalise, crop, 8 bits (truncation, as the official tensor_to_pil) ----
  const int FW = W0 * scale, FH = H0 * scale;
  std::vector<uint8_t> out((size_t)FW * FH * 4);
  if (dev_acc) {
    DBuf dout(out.size());
    kern::ksr_final(dacc.as<float>(), dwsum.as<float>(), OW, FW, FH, dout.as<uint8_t>(), st_main());
    d2h(out.data(), dout.get(), out.size());
  } else {
    for (int y = 0; y < FH; y++)
      for (int x = 0; x < FW; x++) {
        const size_t s = (size_t)y * OW + x;
        const float w = std::max(wsum[s], 1e-6f);
        uint8_t* d = &out[((size_t)y * FW + x) * 4];
        for (int k = 0; k < 3; k++) d[k] = (uint8_t)std::min(255.f, std::max(0.f, acc[s * 3 + k] / w * 255.f));
        d[3] = 255;
      }
  }
  const std::string outp = job.at("output").get<std::string>();
  save_rgba(outp, out);
  timings["total_ms"] = total.ms();
  device_trim();
  ev({{"event", "done"}, {"output", outp}, {"width", FW}, {"height", FH}, {"timings", timings}});
}

}  // namespace korat
