// Kandinsky ImageSR 2.0: tiled one-step super-resolution (x1 enhancement, x2, x4), following the official
// kandinsky_image_sr pipeline:
//  * the input (RGB, alpha dropped like PIL's convert("RGB")) is replicate-padded to at least one low-res tile
//    (tile / scale) and cut into tiles with stride int(lq_tile (1 - overlap));
//  * each tile is bicubic-upsampled to the 1024 px output tile (torch bicubic, align_corners False, A = -0.75; x1
//    takes the tile as is), clamped to [0, 1], encoded by the FLUX.1 VAE (posterior mode, x 0.3611, no shift),
//    corrected in one step x0 = lq - t v at the baked timestep t, decoded (/ 0.3611) and clamped to [-1, 1];
//  * tiles are blended with boundary-aware Hann windows (full weight on the image borders), normalised by the
//    summed weights, cropped to scale x the input size and truncated to 8 bits.
// Job: {"model": "ksr", "models": {"dit", "vae"}, "image": {path, w, h} (raw RGBA), "scale": 1 | 2 | 4,
//       "creativity": 0..8 | "t": raw timestep (default: the bundle's per-scale default), "overlap": 0.25,
//       "precision": {"dit": {w, a, attn}}, "output": path}  -> RGBA [scale h][scale w]
#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstring>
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

// creativity presets of kandinsky_image_sr (pipeline.py CREATIVITY_TIMESTEPS); its legacy x1 list only applies to
// bundles whose recorded x1 default is 0.025 (the released bundle records 0.05)
const float kCreative1[9] = {0.005f, 0.015f, 0.025f, 0.035f, 0.05f, 0.07f, 0.086f, 0.1f, 0.118f};
const float kCreative2[9] = {0.07f, 0.086f, 0.118f, 0.134f, 0.15f, 0.18f, 0.21f, 0.27f, 0.3f};
const float kCreative4[9] = {0.17f, 0.1885f, 0.207f, 0.2255f, 0.244f, 0.278f, 0.312f, 0.346f, 0.38f};

}  // namespace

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
  if (!(ksr_.loaded() && ksr_.path() == dit_path && ksr_.conv() == dit_conv)) {
    ksr_.unload();
    SafeTensors probe(dit_path);
    size_t need = 0;
    for (auto& kv : probe.all()) {
      const TInfo& ti = kv.second;
      need += (ti.dt == DT::BF16 || ti.dt == DT::F16) && ti.shape.size() == 2 && ti.numel() > (1 << 20)
                  ? (size_t)ti.numel() * kern::dt_bits(dit_conv.to) / 8
                  : stored_gpu_bytes(ti);
    }
    make_room(need + (3ull << 30), "ksr");
    ksr_.load(dit_path, dit_conv);
  }
  ksr_.set_act(dit_p.a ? *dit_p.a : ksr_.native_act());
  ksr_.set_attn8(dit_p.attn8);
  const int ti = ksr_.timestep_index(tstep);
  if (ti < 0) FAIL("timestep %g is not baked into this ImageSR bundle", tstep);
  ensure_fvae(vae_path);
  if (!fvae_.flux1() || fvae_.zc() != KsrDiT::CIN) FAIL("Kandinsky ImageSR needs the FLUX.1 (16 channel) VAE; %s is another VAE", vae_path.c_str());
  timings["dit_mode"] = ksr_.mode_desc();
  timings["dit_load_ms"] = t.ms();
  timings["t"] = tstep;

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
  DBuf dz((size_t)lpx * KsrDiT::CIN * 4), dv((size_t)lpx * KsrDiT::CIN * 4);
  ev({{"event", "stage"}, {"stage", "sampling"}});
  double enc_ms = 0, dit_ms = 0, dec_ms = 0;
  int done = 0;
  Timer step_t;
  for (size_t r = 0; r < tops.size(); r++)
    for (size_t c = 0; c < lefts.size(); c++) {
      if (cancel) { ev({{"event", "cancelled"}}); return; }
      Timer tt;
      // low-res tile -> output tile size, clamped, [-1, 1], bf16 -> FLUX.1 posterior mode x sf
      FMap xin;
      xin.H = xin.W = tile; xin.C = 3; xin.Cp = 32;
      xin.buf = DBuf((size_t)tile * tile * 32 * 2);
      kern::ksr_prep(dimg.as<float>(), Wp, tops[r], lefts[c], tile, scale == 1 ? nullptr : dyi.as<int>(),
                     scale == 1 ? nullptr : dyw.as<float>(), scale == 1 ? nullptr : dyi.as<int>(),
                     scale == 1 ? nullptr : dyw.as<float>(), xin.p(), st_main());
      {
        FMap m = fvae_.encode_map(std::move(xin));
        kern::ksr_lat(m.p(), m.Cp, lpx, KsrDiT::CIN, sf, dz.as<float>(), st_main());
      }
      sync();
      enc_ms += tt.ms();
      tt.reset();
      ksr_.forward(dz.as<float>(), lat, lat, ti, dv.as<float>());
      FMap xl;
      xl.H = xl.W = lat; xl.C = KsrDiT::CIN; xl.Cp = pad32(KsrDiT::CIN);
      xl.buf = DBuf((size_t)lpx * xl.Cp * 2);
      kern::ksr_x0(dz.as<float>(), dv.as<float>(), lpx, KsrDiT::CIN, tstep, sf, xl.Cp, xl.p(), st_main());
      sync();
      dit_ms += tt.ms();
      tt.reset();
      FMap o = fvae_.decode_map(std::move(xl));
      const int oy = tops[r] * scale, ox = lefts[c] * scale;
      const float* wy = dhann[hidx(r, tops.size())].as<float>();
      const float* wx = dhann[hidx(c, lefts.size())].as<float>();
      if (dev_acc) {
        kern::ksr_blend(o.p(), o.Cp, tile, wy, wx, oy, ox, OW, dacc.as<float>(), dwsum.as<float>(), st_main());
        sync();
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
      dec_ms += tt.ms();
      done++;
      ev({{"event", "step"}, {"step", done}, {"total", ntiles}, {"ms", step_t.ms()}});
      step_t.reset();
    }
  timings["tiles"] = ntiles;
  timings["vae_encode_ms"] = enc_ms;
  timings["dit_ms"] = dit_ms;
  timings["vae_decode_ms"] = dec_ms;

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
