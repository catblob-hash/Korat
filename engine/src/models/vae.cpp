#include "models/vae.h"
#include "models/wan_names.h"
#include "arch/vae_down.h"
#include "device/path.h"
#include "runtime/ops.h"
#include <cmath>
#include <cstring>

namespace korat {

static void dump(const char* name, const FMap& x) {
  static const char* dir = getenv("KORAT_DUMP_DIR");
  if (!dir) return;
  auto h = download<uint16_t>(x.p(), (size_t)x.px() * x.Cp);
  std::vector<float> f((size_t)x.px() * x.C);
  for (int64_t i = 0; i < x.px(); i++)
    for (int c = 0; c < x.C; c++) f[i * x.C + c] = bf2f(h[i * x.Cp + c]);
  FILE* fp = fopen(strf("%s/%s_%dx%dx%d.f32", dir, name, x.H, x.W, x.C).c_str(), "wb");
  fwrite(f.data(), 4, f.size(), fp);
  fclose(fp);
}

const float VAE::kMean[64] = {
    0.5126,  0.7721,  -0.0631, 1.3506,  -0.7855, -2.1025, -0.3458, 1.3722,  1.8873,  -1.7177, -0.6510,
    0.2732,  0.7562,  -0.6163, -1.0277, 3.8363,  2.0210,  0.0472,  0.9320,  2.0087,  2.4954,  -0.1391,
    -1.4249, 1.8464,  -0.5236, 1.2826,  3.7046,  -1.3035, 2.7286,  -1.4518, -1.9036, -1.9955, -0.0342,
    -1.0265, -0.7636, 3.0555,  0.0746,  -3.0751, -0.1076, 1.7376,  -1.0914, -1.9435, -0.2784, -1.3680,
    0.4809,  -0.4433, 0.3764,  0.5729,  -2.0595, 1.0960,  -1.3260, -2.0211, -5.0179, 0.5275,  4.0162,
    1.8505,  0.3026,  1.9373,  1.4937,  0.2632,  0.5547,  -1.7121, -0.1562, 0.0304};
const float VAE::kStd[64] = {
    3.2001, 3.2936, 3.4321, 3.0091, 3.1061, 4.0379, 4.0705, 3.7910, 3.0785, 3.6500, 3.9308, 3.0904, 2.8778,
    3.7675, 3.7320, 5.0756, 3.2864, 4.0397, 3.1317, 4.0443, 2.9249, 3.9454, 3.0988, 4.2489, 3.4896, 3.8513,
    3.9323, 3.4719, 3.7498, 4.2830, 3.5694, 4.2467, 3.9037, 3.2947, 5.0770, 3.5075, 3.2700, 3.4767, 2.8063,
    5.1125, 3.5327, 4.7833, 3.1286, 4.1819, 3.8527, 3.8312, 3.5605, 4.3875, 3.9624, 4.0168, 3.5643, 4.0550,
    5.5614, 4.2963, 4.4080, 3.4959, 3.8747, 3.7608, 3.5735, 3.1490, 3.7662, 3.6746, 3.4563, 3.8161};

const float VAE::kMean21[16] = {-0.7571, -0.7089, -0.9113, 0.1075, -0.1745, 0.9653, -0.1517, 1.5508,
                                 0.4134,  -0.0715, 0.5517,  -0.3632, -0.1922, -0.9497, 0.2503,  -0.2921};
const float VAE::kStd21[16] = {2.8184, 1.4541, 2.3275, 2.6558, 1.2196, 1.7708, 2.6052, 2.0743,
                                3.2687, 2.1526, 2.8652, 1.5579, 1.6382, 1.1253, 2.8251, 1.916};

bool VAE::is_wan21(const SafeTensors& st) {
  return st.has("decoder.upsamples.0.residual.0.gamma") && st.has("encoder.conv1.weight") &&
         st.info("encoder.conv1.weight").shape.size() == 5 && st.info("encoder.conv1.weight").shape[2] == 3;
}

VAE::Res VAE::load_res(const SafeTensors& st, const std::string& p) {
  Res r;
  r.c1 = load_conv(st, p + ".residual.2", wan21_);
  r.c2 = load_conv(st, p + ".residual.6", wan21_);
  r.cin = r.c1.cin;
  r.cout = r.c1.cout;
  r.g1 = load_vec_f32(st, p + ".residual.0.gamma", pad32(r.cin));
  r.g2 = load_vec_f32(st, p + ".residual.3.gamma", pad32(r.cout));
  if (st.has(p + ".shortcut.weight")) {
    r.sc = load_conv(st, p + ".shortcut", wan21_);
    r.has_sc = true;
  }
  return r;
}

VAE::Attn VAE::load_attn(const SafeTensors& st, const std::string& p) {
  Attn a;
  auto mk = [&](const std::string& name) {
    return conv_linear(load_conv(st, name, false, true));  // [Co_p][1][Ci_p] layout == GEMM weight
  };
  a.qkv = mk(p + ".to_qkv");
  a.proj = mk(p + ".proj");
  a.c = a.proj.N;
  a.g = load_vec_f32(st, p + ".norm.gamma", pad32(a.c));
  return a;
}

void VAE::load_wan21(const SafeTensors& st) {
  // (Anima RGBA's says so of itself: "input": "white_composite_rgb+alpha")
  const auto in = st.metadata().find("input");
  over_white_ = in != st.metadata().end() && in->second.find("white_composite") != std::string::npos;
  e_in = load_conv(st, "encoder.conv1", true);
  e_ops.clear();
  for (int i = 0;; i++) {
    const std::string p = strf("encoder.downsamples.%d", i);
    Op op;
    if (st.has(p + ".residual.0.gamma")) {
      op.r = load_res(st, p);
    } else if (st.has(p + ".resample.1.weight")) {  // ZeroPad2d((0, 1, 0, 1)) + 3x3 stride-2 conv
      op.res = false;
      op.c = load_conv(st, p + ".resample.1", false, false, 2);
    } else {
      break;
    }
    e_ops.push_back(std::move(op));
  }
  e_mid0 = load_res(st, "encoder.middle.0");
  e_attn = load_attn(st, "encoder.middle.1");
  e_mid1 = load_res(st, "encoder.middle.2");
  e_head_g = load_vec_f32(st, "encoder.head.0.gamma", pad32(e_mid1.cout));
  e_head = load_conv(st, "encoder.head.2", true);
  quant = load_conv(st, "conv1", true);
  post_quant = load_conv(st, "conv2", true);
  d_in = load_conv(st, "decoder.conv1", true);
  d_mid0 = load_res(st, "decoder.middle.0");
  d_attn = load_attn(st, "decoder.middle.1");
  d_mid1 = load_res(st, "decoder.middle.2");
  d_ops.clear();
  int cout = d_mid1.cout;
  for (int i = 0;; i++) {
    const std::string p = strf("decoder.upsamples.%d", i);
    Op op;
    if (st.has(p + ".residual.0.gamma")) {
      op.r = load_res(st, p);
      cout = op.r.cout;
    } else if (st.has(p + ".resample.1.weight")) {  // nearest 2x + 3x3 conv (time_conv: not for the first frame)
      op.res = false;
      op.c = load_conv(st, p + ".resample.1");
      cout = op.c.cout;
    } else {
      break;
    }
    d_ops.push_back(std::move(op));
  }
  d_head_g = load_vec_f32(st, "decoder.head.0.gamma", pad32(cout));
  d_head = load_conv(st, "decoder.head.2", true);
}

void VAE::load(const std::string& path) {
  if (serves(path)) return;
  unload();
  free_ = sched::free_rounding();
  Timer t;
  SafeTensors st(path);
  wan21_names(st);
  wan21_ = is_wan21(st);
  std::vector<WinoConv> wc;
  if (wan21_) {
    wc = wan21_convs(st, true, true, false);
  } else {
    auto both = [&](const std::string& r, int l) { for (const char* c : {".residual.2", ".residual.6"}) wc.push_back({r + c, std::ldexp(1., -2 * l)}); };
    wc = {{"encoder.conv1", 1.}, {"decoder.head.2", 1.}, {"encoder.head.2", std::ldexp(1., -8)}, {"decoder.conv1", std::ldexp(1., -8)}};
    for (const char* m : {"encoder.middle.0", "encoder.middle.2", "decoder.middle.0", "decoder.middle.2"}) both(m, 4);
    for (int i = 0; i < 5; i++) {
      for (int r = 0; r < 2; r++) both(strf("encoder.downsamples.%d.downsamples.%d", i, r), i);
      for (int r = 0; r < 3; r++) both(strf("decoder.upsamples.%d.upsamples.%d", i, r), 4 - i);
      if (i < 4) wc.push_back({strf("decoder.upsamples.%d.upsamples.3.resample.1", i), std::ldexp(1., -2 * (3 - i)), false, false, true});
    }
  }
  const WinoWeights wino(free_, "wino_w", st, 1, wc);
  if (wan21_) {
    load_wan21(st);
    Uploader::get().flush();
    sync();
    bytes_ = 0;
    for (auto& kv : st.all()) bytes_ += kv.second.nbytes;
    bytes_ += wino.bytes();
    path_ = path;
    loaded_ = true;
    LOGI("VAE (Qwen-Image / Wan2.1, 8x 16 ch) loaded from %s in %.0f ms", path.c_str(), t.ms());
    return;
  }
  e_in = load_conv(st, "encoder.conv1");
  // encoder levels: dims 96 * [1, 1, 2, 4, 8, 8]
  const int base = (int)st.info("encoder.conv1.weight").shape[0];
  const int mult[5] = {1, 2, 4, 8, 8};
  const bool tdown[4] = {false, true, true, true};
  int cin = base;
  e_lv.clear();
  for (int i = 0; i < 5; i++) {
    Level L;
    const int cout = base * mult[i];
    for (int r = 0; r < 2; r++) L.res.push_back(load_res(st, strf("encoder.downsamples.%d.downsamples.%d", i, r)));
    L.has_resample = i < 4;
    if (L.has_resample) L.resample = load_conv(st, strf("encoder.downsamples.%d.downsamples.2.resample.1", i), false, false, 2);
    L.cin = cin; L.cout = cout;
    L.ft = (i < 4 && tdown[i]) ? 2 : 1;
    L.fs = i < 4 ? 2 : 1;
    L.shortcut = true;
    e_lv.push_back(std::move(L));
    cin = cout;
  }
  e_mid0 = load_res(st, "encoder.middle.0");
  e_attn = load_attn(st, "encoder.middle.1");
  e_mid1 = load_res(st, "encoder.middle.2");
  e_head_g = load_vec_f32(st, "encoder.head.0.gamma", pad32(cin));
  e_head = load_conv(st, "encoder.head.2");
  quant = load_conv(st, "conv1");

  // decoder: dims 144 * [8, 8, 8, 4, 2, 1]
  post_quant = load_conv(st, "conv2");
  d_in = load_conv(st, "decoder.conv1");
  d_mid0 = load_res(st, "decoder.middle.0");
  d_attn = load_attn(st, "decoder.middle.1");
  d_mid1 = load_res(st, "decoder.middle.2");
  const bool tup[4] = {true, true, true, false};
  d_lv.clear();
  cin = d_in.cout;
  for (int i = 0; i < 5; i++) {
    Level L;
    for (int r = 0; r < 3; r++) L.res.push_back(load_res(st, strf("decoder.upsamples.%d.upsamples.%d", i, r)));
    L.cin = cin;
    L.cout = L.res[0].cout;
    L.has_resample = i < 4;
    if (L.has_resample) L.resample = load_conv(st, strf("decoder.upsamples.%d.upsamples.3.resample.1", i));
    L.shortcut = i < 4;
    L.ft = (i < 4 && tup[i]) ? 2 : 1;
    L.fs = 2;
    d_lv.push_back(std::move(L));
    cin = L.cout;
    cin = d_lv.back().cout;
  }
  d_head_g = load_vec_f32(st, "decoder.head.0.gamma", pad32(cin));
  d_head = load_conv(st, "decoder.head.2");
  Uploader::get().flush();
  sync();
  bytes_ = 0;
  for (auto& kv : st.all()) bytes_ += kv.second.nbytes;
  bytes_ += wino.bytes();
  path_ = path;
  loaded_ = true;
  LOGI("VAE loaded from %s in %.0f ms", path.c_str(), t.ms());
}

void VAE::unload() {
  e_lv.clear();
  d_lv.clear();
  e_ops.clear();
  d_ops.clear();
  wan21_ = false;
  e_in = Conv(); e_head = Conv(); quant = Conv(); d_in = Conv(); d_head = Conv(); post_quant = Conv();
  e_mid0 = Res(); e_mid1 = Res(); d_mid0 = Res(); d_mid1 = Res();
  e_attn = Attn(); d_attn = Attn();
  e_head_g.reset(); d_head_g.reset();
  loaded_ = false;
  path_.clear();
}

FMap VAE::conv(const FMap& x, const Conv& c, int stride, int pad, bool upsample, const FMap* resid, const DBuf* g, const DBuf* next) const {
  if (x.Cp != c.cin_p) FAIL("vae conv: channel mismatch %d vs %d", x.Cp, c.cin_p);
  FMap y;
  const int Hs = upsample ? 2 * x.H : x.H, Ws = upsample ? 2 * x.W : x.W;
  if (stride == 2) { y.H = Hs / 2; y.W = Ws / 2; }
  else { y.H = Hs + 2 * pad - c.k + 1; y.W = Ws + 2 * pad - c.k + 1; }
  y.C = c.cout;
  y.Cp = c.cout_p;
  y.buf = DBuf((size_t)y.px() * y.Cp * 2);
  if (scratch_dry()) return y;
  kern::ConvParams p{};
  p.in = x.p(); p.H = x.H; p.W = x.W; p.Cin = x.Cp;
  p.w = c.w.as<bf16_t>(); p.wf = c.wf.as<bf16_t>(); p.wz = c.wz.as<uint16_t>(); p.Cout = c.cout_p; p.kh = c.k; p.kw = c.k;
  p.stride = stride; p.pad_t = pad; p.pad_l = pad; p.upsample = upsample ? 1 : 0;
  p.Ho = y.H; p.Wo = y.W; p.bias = c.b.as<float>();
  p.resid = resid ? resid->p() : nullptr;
  p.out = y.p();
  if (next && rt::conv_norm(p, next->as<float>(), y.C, y.p())) {
    y.normed = DBuf((size_t)y.px() * y.Cp * 2);
    y.by = next->as<float>();
    p.out = y.normed.as<bf16_t>();
  }
  const bool n = g && rt::conv_norm(p, g->as<float>(), y.C, nullptr);
  rt::conv2d(p, st_main());
  return g && !n ? norm_act(y, *g, true) : std::move(y);
}

FMap VAE::norm_act(const FMap& x, const DBuf& g, bool silu) const {
  FMap y;
  y.H = x.H; y.W = x.W; y.C = x.C; y.Cp = x.Cp;
  y.buf = DBuf((size_t)x.px() * x.Cp * 2);
  if (!scratch_dry()) kern::vae_norm(x.p(), (int)x.px(), x.C, x.Cp, g.as<float>(), silu, y.p(), st_main());
  return y;
}

FMap VAE::res_fwd(const FMap& x, const Res& r, const DBuf* next) const {
  FMap sc;
  const FMap* resid = &x;
  if (r.has_sc) {
    sc = conv(x, r.sc, 1, 0, false, nullptr);
    resid = &sc;
  }
  FMap h;
  if (x.normed.get() && x.by == r.g1.as<float>()) h.H = x.H, h.W = x.W, h.C = x.C, h.Cp = x.Cp, h.buf = std::move(const_cast<FMap&>(x).normed);  // (read once)
  else h = norm_act(x, r.g1, true);
  h = conv(h, r.c1, 1, 1, false, nullptr, &r.g2);
  return conv(h, r.c2, 1, 1, false, resid, nullptr, next);
}

FMap VAE::attn_fwd(const FMap& x, const Attn& a) const {
  // (keys padded to a multiple of 8 with zero rows, left out of the softmax, for the GEMMs' shapes: a picture whose
  // pixel count at this scale is not one, e.g. 1184 x 864 through the Qwen-Image 2.1 VAE; the others run as before)
  const int P = (int)x.px(), C = a.c, Pp = (P + 7) / 8 * 8;
  const bool dry = scratch_dry();
  FMap n = norm_act(x, a.g, false);
  DBuf qkv((size_t)Pp * 3 * C * 2);
  if (Pp != P) qkv.zero();
  kern::GemmOut o;
  o.out = qkv.get(); o.ldo = 3 * C; o.mode = kern::OutMode::StoreBF16;
  if (!dry) linear_any(a.qkv, n.p(), x.Cp, P, o);
  const bf16_t* q = qkv.as<bf16_t>();
  const bf16_t* k = q + C;
  const bf16_t* v = q + 2 * C;
  DBuf att((size_t)P * C * 2);
  if (rt::mid_ring(C, P)) {
    DBuf tiles(kern::mid_ring_bytes(P, C));
    if (!dry) rt::mid_ring_attn(q, 3 * C, P, C, tiles.get(), att.as<bf16_t>(), C, st_main());
    return attn_out(x, a, att);
  }
  if (rt::vae_flash(C)) {
    // opt-in flash attention: scores stay on chip (V^T rows padded to 8 keys, zero, for 16-byte loads)
    const int Pv = (P + 7) / 8 * 8;
    DBuf vt((size_t)C * Pv * 2);
    if (Pv != P) vt.zero();
    if (dry) return attn_out(x, a, att);
    kern::transpose_bf16(v, P, C, 3 * C, vt.as<bf16_t>(), Pv, st_main());
    rt::vae_flash_attn(q, k, 3 * C, vt.as<bf16_t>(), Pv, P, C, 1.f / sqrtf((float)C), att.as<bf16_t>(), C, st_main());
    return attn_out(x, a, att);
  }
  const AttnValues vt(v, P, C, 3 * C, Pp);
  // the keys as fragments where the scheduler says so (sched::vae_keys_frag), else in place
  const kern::Layout kl = sched::vae_keys_frag(C, false) ? kern::Layout::Frag : kern::Layout::Rows;
  DBuf kf;
  if (kl == kern::Layout::Frag) {
    kf = DBuf((size_t)kern::lay_bytes(kl, Pp, (int64_t)C * 2));
    if (!dry) kern::rows_to_frag_bf16(k, P, C, 3 * C, kf.as<bf16_t>(), Pp, st_main());
  }
  // single-head attention over all pixels, its query rows in chunks that keep the [rows, P] scores under the stretch's
  // cap (each row's softmax is independent)
  const int chunk = (int)attn_rows(P);
  for (int r0 = 0; r0 < P; r0 += chunk) {
    const int n = std::min(chunk, P - r0);
    DBuf s((size_t)n * Pp * 4);
    kern::GemmOut so;
    so.out = s.get(); so.ldo = Pp; so.mode = kern::OutMode::StoreF32;
    if (dry) {
    } else if (kl == kern::Layout::Frag) rt::gemm_bf16(q + (size_t)r0 * 3 * C, 3 * C, kf.as<bf16_t>(), C, n, Pp, C, so, st_main(), kl);
    else rt::gemm_bf16(q + (size_t)r0 * 3 * C, 3 * C, k, 3 * C, n, Pp, C, so, st_main());
    DBuf pm((size_t)n * Pp * 2);
    if (Pp != P) pm.zero();
    if (!dry) kern::softmax_rows(s.as<float>(), n, P, Pp, 1.f / sqrtf((float)C), pm.as<bf16_t>(), Pp, st_main());
    s.reset();
    kern::GemmOut ao;
    ao.out = att.as<bf16_t>() + (size_t)r0 * C; ao.ldo = C; ao.mode = kern::OutMode::StoreBF16;
    if (!dry) rt::gemm_bf16(pm.as<bf16_t>(), Pp, vt.t.as<bf16_t>(), Pp, n, C, Pp, ao, st_main(), vt.l);
  }
  return attn_out(x, a, att);
}

// x + proj(att)
FMap VAE::attn_out(const FMap& x, const Attn& a, const DBuf& att) const {
  const int P = (int)x.px(), C = a.c;
  FMap y;
  y.H = x.H; y.W = x.W; y.C = x.C; y.Cp = x.Cp;
  y.buf = DBuf((size_t)P * x.Cp * 2);
  if (scratch_dry()) return y;
  HIP_CHECK(hipMemcpyAsync(y.p(), x.p(), (size_t)P * x.Cp * 2, hipMemcpyDeviceToDevice, st_main()));
  kern::GemmOut po;
  po.out = y.p(); po.ldo = x.Cp; po.mode = kern::OutMode::AddBF16;
  linear_any(a.proj, att.as<bf16_t>(), C, P, po);
  return y;
}

DBuf VAE::encode21(const uint8_t* rgba, int H, int W) {
  if (H % 8 || W % 8) FAIL("VAE encode: %dx%d not a multiple of 8", W, H);
  FMap x = host_map(H, W, e_in.cin, [&](int64_t i, uint16_t* d) {
    const int C = e_in.cin, al = rgba[i * 4 + 3];
    if (C == 4 && !over_white_) {  // Qwen-Image-Layered's: colours as they are and alpha
      for (int c = 0; c < 4; c++) d[c] = f2bf(rgba[i * 4 + c] / 255.f * 2.f - 1.f);
      return;
    }
    if (C == 4) d[3] = f2bf(al / 255.f * 2.f - 1.f);
    for (int c = 0; c < 3; c++) {
      const float v = (rgba[i * 4 + c] * al + 255.f * (255 - al)) / (255.f * 255.f);  // over white
      d[c] = f2bf(v * 2.f - 1.f);
    }
  });
  x = conv(x, e_in, 1, 1, false, nullptr, nullptr, e_ops[0].res ? &e_ops[0].r.g1 : nullptr);
  for (size_t i = 0; i < e_ops.size(); i++) {
    const Res* n = i + 1 == e_ops.size() ? &e_mid0 : e_ops[i + 1].res ? &e_ops[i + 1].r : nullptr;
    x = e_ops[i].res ? res_fwd(x, e_ops[i].r, n ? &n->g1 : nullptr) : conv(x, e_ops[i].c, 2, 0, false, nullptr, nullptr, n ? &n->g1 : nullptr);
  }
  x = res_fwd(x, e_mid0);
  x = attn_fwd(x, e_attn);
  x = res_fwd(x, e_mid1);
  x = norm_act(x, e_head_g, true);
  x = conv(x, e_head, 1, 1, false, nullptr);
  x = conv(x, quant, 1, 0, false, nullptr);
  auto h = download<uint16_t>(x.p(), (size_t)x.px() * x.Cp);
  std::vector<float> lat((size_t)x.px() * 16);
  for (int64_t i = 0; i < x.px(); i++)
    for (int c = 0; c < 16; c++) lat[i * 16 + c] = (bf2f(h[i * x.Cp + c]) - kMean21[c]) / kStd21[c];
  return upload(lat);
}

std::vector<uint8_t> VAE::decode21(const float* lat, int h, int w) {
  FMap x;
  x.H = h; x.W = w; x.C = 16; x.Cp = 32;
  {
    auto l = download<float>(lat, (size_t)h * w * 16);
    std::vector<uint16_t> b((size_t)h * w * 32, 0);
    for (int64_t i = 0; i < (int64_t)h * w; i++)
      for (int c = 0; c < 16; c++) b[i * 32 + c] = f2bf(l[i * 16 + c] * kStd21[c] + kMean21[c]);
    x.buf = DBuf(b.size() * 2);
    h2d(x.p(), b.data(), b.size() * 2);
  }
  std::vector<uint8_t> img((size_t)h * w * 64 * 4);
  const int W = 8 * w, Cp = d_head.cout_p, C = d_head.cout == 4 ? 4 : 3;
  RowsOut out(W, Cp, [&](const uint16_t* o, int r0, int n) {
    uint8_t* q = img.data() + (size_t)r0 * W * 4;
    for (int64_t p = 0; p < (int64_t)n * W; p++) {
      q[p * 4 + 3] = 255;
      for (int c = 0; c < C; c++) {
        float v = bf2f(o[p * Cp + c]);
        v = fminf(1.f, fmaxf(-1.f, v));
        q[p * 4 + c] = (uint8_t)lrintf((v + 1.f) * 0.5f * 255.f);
      }
    }
  });
  const sched::Bands b = dec_bands(h, w);
  {
    const ScratchArena room(dec_bytes(h, w, b));
    dec_run(std::move(x), b, [&](const bf16_t* p, int r0, int n) { out.push(p, r0, n); });
  }
  out.finish();
  return img;
}

// ---------------- the decoder behind its attention ----------------
int VAE::res_step(RowChain& c, int x, const Res& r) {
  const int sc = r.has_sc ? c.conv(x, nullptr, r.sc, 0, false) : x;
  const int h = c.conv(x, rms_norm(r.g1, c.map(x).C, c.map(x).Cp), r.c1, 1, false);
  return c.conv(h, rms_norm(r.g2, r.c1.cout, r.c1.cout_p), r.c2, 1, false, sc);
}

int VAE::dec_step(RowChain& c, int x, int i) const {
  if (wan21_) return d_ops[i].res ? res_step(c, x, d_ops[i].r) : c.conv(x, nullptr, d_ops[i].c, 1, true);
  const Level& L = d_lv[i];
  int y = x;
  for (auto& r : L.res) y = res_step(c, y, r);
  if (!L.has_resample) return y;
  return L.shortcut ? c.conv_dup(y, L.resample, 1, true, x, L.ft, L.fs) : c.conv(y, nullptr, L.resample, 1, true);
}

int VAE::dec_scale(int i) const {
  int u = 1;
  for (int k = i; k < dec_steps(); k++)
    if (wan21_ ? !d_ops[k].res : d_lv[k].has_resample) u *= 2;
  return u;
}

void VAE::dec_tail(FMap x, sched::Bands b, const RowChain::Sink& sink) const {
  const int n = dec_steps(), from = b.band > 0 ? std::min(b.from, n) : 0;
  if (from > 0) {
    RowChain c(std::move(x));
    int y = 0;
    for (int i = 0; i < from; i++) y = dec_step(c, y, i);
    c.run(0);
    x = c.take();
  }
  RowChain c(std::move(x));
  int y = 0;
  for (int i = from; i < n; i++) y = dec_step(c, y, i);
  c.conv(y, rms_norm(d_head_g, c.map(y).C, c.map(y).Cp), d_head, 1, false);
  c.run(b.band > 0 ? std::max(1, b.band / dec_scale(from)) : 0, sink);
}

size_t VAE::attn_rows(int P) const {
  const size_t cap = sched::peak_cap("vae_attn"), row = (size_t)((P + 7) / 8 * 8) * 6;  // (scores fp32, probabilities bf16)
  return cap ? std::max<size_t>(64, std::min<size_t>(P, cap / row / 64 * 64)) : P;
}

void VAE::dec_run(FMap x, sched::Bands b, const RowChain::Sink& sink) const {
  x = conv(x, post_quant, 1, 0, false, nullptr);
  x = conv(x, d_in, 1, 1, false, nullptr);
  x = res_fwd(x, d_mid0);
  x = attn_fwd(x, d_attn);
  x = res_fwd(x, d_mid1);
  dec_tail(std::move(x), b, sink);
}

size_t VAE::dec_bytes(int h, int w, sched::Bands b) const {
  ScratchDry d;
  FMap x;  // (the latent's own memory lies outside)
  x.H = h; x.W = w; x.C = zc(); x.Cp = wan21_ ? 32 : 64;
  dec_run(std::move(x), b, [](const bf16_t*, int, int) {});
  return d.peak();
}

std::vector<sched::Bands> VAE::decode_choices(int h, int w, bool all) const {
  std::vector<int> froms;
  for (int i = dec_steps(); i-- > 0;)
    if (i == 0 || dec_scale(i) != dec_scale(i - 1)) froms.push_back(i);  // the first step at each scale
  return sched::band_choices(h * factor(), w * factor(), froms, all);
}

sched::Bands VAE::dec_bands(int h, int w) const {
  return sched::pick_bands("vae_dec", decode_class(), (int)((int64_t)h * w * factor() * factor() >> 10), decode_choices(h, w),
                           [&](sched::Bands b) { return scratch_size_class(dec_bytes(h, w, b)); });
}

size_t VAE::decode_peak(int h, int w) const { return loaded_ ? scratch_size_class(dec_bytes(h, w, dec_bands(h, w))) : 0; }

DBuf VAE::encode(const uint8_t* rgba, int H, int W, const uint8_t* grey) {
  if (!loaded_) FAIL("VAE not loaded");
  if (wan21_ && grey) FAIL("VAE encode: grey pixels");
  if (wan21_) return encode21(rgba, H, W);
  if (H % 16 || W % 16) FAIL("VAE encode: %dx%d not a multiple of 16", W, H);
  FMap x = host_map(H, W, 4, [&](int64_t i, uint16_t* d) {
    for (int c = 0; c < 4; c++) d[c] = grey && grey[i] && c < 3 ? 0 : f2bf(rgba[i * 4 + c] / 255.f * 2.f - 1.f);
  });
  x = conv(x, e_in, 1, 1, false, nullptr, nullptr, &e_lv[0].res[0].g1);
  dump("enc_conv_in", x);
  int li = 0;
  for (auto& L : e_lv) {
    FMap copy = std::move(x);
    FMap h = res_fwd(copy, L.res[0], &L.res[1].g1);
    dump(strf("enc_l%d_r0", li).c_str(), h);
    h = res_fwd(h, L.res[1]);
    dump(strf("enc_l%d_r1", li).c_str(), h);
    if (L.has_resample) h = conv(h, L.resample, 2, 0, false, nullptr);
    if (L.has_resample) dump(strf("enc_l%d_ds", li).c_str(), h);
    if ((device::nvidia() || !device::on_hip(device::Family::Rows)) && kern::vae_down_ok(copy.H, copy.W, copy.C, copy.Cp, h.C, h.Cp, L.ft, L.fs)) {
      kern::vae_down_add(copy.p(), copy.H, copy.W, copy.C, L.ft, h.p(), st_main());
    } else {
      FMap sc;
      sc.H = h.H; sc.W = h.W; sc.C = h.C; sc.Cp = h.Cp;
      sc.buf = DBuf((size_t)sc.px() * sc.Cp * 2);
      kern::vae_avgdown(copy.p(), copy.H, copy.W, copy.C, copy.Cp, h.C, h.Cp, L.ft, L.fs, sc.p(), st_main());
      kern::add_bf16(h.p(), sc.p(), h.p(), h.px() * h.Cp, st_main());
    }
    x = std::move(h);
    dump(strf("enc_l%d", li).c_str(), x);
    li++;
  }
  x = res_fwd(x, e_mid0);
  dump("enc_mid_r0", x);
  x = attn_fwd(x, e_attn);
  dump("enc_mid_attn", x);
  x = res_fwd(x, e_mid1);
  dump("enc_mid_r1", x);
  x = norm_act(x, e_head_g, true);
  x = conv(x, e_head, 1, 1, false, nullptr);
  dump("enc_head", x);
  x = conv(x, quant, 1, 0, false, nullptr);
  dump("enc_quant", x);
  // mode of the posterior = first 64 channels; normalise
  auto h = download<uint16_t>(x.p(), (size_t)x.px() * x.Cp);
  std::vector<float> lat((size_t)x.px() * 64);
  for (int64_t i = 0; i < x.px(); i++)
    for (int c = 0; c < 64; c++) lat[i * 64 + c] = (bf2f(h[i * x.Cp + c]) - kMean[c]) / kStd[c];
  return upload(lat);
}

std::vector<uint8_t> VAE::decode(const float* lat, int h, int w) {
  if (!loaded_) FAIL("VAE not loaded");
  if (wan21_) return decode21(lat, h, w);
  FMap x;
  x.H = h; x.W = w; x.C = 64; x.Cp = 64;
  {
    auto l = download<float>(lat, (size_t)h * w * 64);
    std::vector<uint16_t> b(l.size());
    for (int64_t i = 0; i < (int64_t)h * w; i++)
      for (int c = 0; c < 64; c++) b[i * 64 + c] = f2bf(l[i * 64 + c] * kStd[c] + kMean[c]);
    x.buf = DBuf(b.size() * 2);
    h2d(x.p(), b.data(), b.size() * 2);
  }
  std::vector<uint8_t> img((size_t)h * w * 256 * 4);
  const int W = 16 * w, Cp = d_head.cout_p;
  RowsOut out(W, Cp, [&](const uint16_t* o, int r0, int n) {
    uint8_t* q = img.data() + (size_t)r0 * W * 4;
    for (int64_t i = 0; i < (int64_t)n * W; i++)
      for (int c = 0; c < 4; c++) {
        float v = bf2f(o[i * Cp + c]);
        v = fminf(1.f, fmaxf(-1.f, v));
        q[i * 4 + c] = (uint8_t)lrintf((v + 1.f) * 0.5f * 255.f);
      }
  });
  const sched::Bands b = dec_bands(h, w);
  {
    const ScratchArena room(dec_bytes(h, w, b));
    dec_run(std::move(x), b, [&](const bf16_t* p, int r0, int n) { out.push(p, r0, n); });
  }
  out.finish();
  return img;
}

}  // namespace korat
