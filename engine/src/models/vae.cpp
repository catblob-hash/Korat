#include "models/vae.h"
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
    Conv c = load_conv(st, name);  // [Co_p][1][Ci_p] layout == GEMM weight
    Linear L;
    L.N = c.cout_p; L.K = c.cin_p;
    L.w = std::move(c.w);
    L.bias = std::move(c.b);
    return L;
  };
  a.qkv = mk(p + ".to_qkv");
  a.proj = mk(p + ".proj");
  a.c = a.proj.N;
  a.g = load_vec_f32(st, p + ".norm.gamma", pad32(a.c));
  return a;
}

void VAE::load_wan21(const SafeTensors& st) {
  e_in = load_conv(st, "encoder.conv1", true);
  e_ops.clear();
  for (int i = 0;; i++) {
    const std::string p = strf("encoder.downsamples.%d", i);
    Op op;
    if (st.has(p + ".residual.0.gamma")) {
      op.r = load_res(st, p);
    } else if (st.has(p + ".resample.1.weight")) {  // ZeroPad2d((0, 1, 0, 1)) + 3x3 stride-2 conv
      op.res = false;
      op.c = load_conv(st, p + ".resample.1");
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
  if (loaded_ && path == path_) return;
  unload();
  Timer t;
  SafeTensors st(path);
  wan21_ = is_wan21(st);
  if (wan21_) {
    load_wan21(st);
    Uploader::get().flush();
    sync();
    bytes_ = 0;
    for (auto& kv : st.all()) bytes_ += kv.second.nbytes;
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
    if (L.has_resample) L.resample = load_conv(st, strf("encoder.downsamples.%d.downsamples.2.resample.1", i));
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

FMap VAE::conv(const FMap& x, const Conv& c, int stride, int pad, bool upsample, const FMap* resid) {
  if (x.Cp != c.cin_p) FAIL("vae conv: channel mismatch %d vs %d", x.Cp, c.cin_p);
  FMap y;
  const int Hs = upsample ? 2 * x.H : x.H, Ws = upsample ? 2 * x.W : x.W;
  if (stride == 2) { y.H = Hs / 2; y.W = Ws / 2; }
  else { y.H = Hs + 2 * pad - c.k + 1; y.W = Ws + 2 * pad - c.k + 1; }
  y.C = c.cout;
  y.Cp = c.cout_p;
  y.buf = DBuf((size_t)y.px() * y.Cp * 2);
  kern::ConvParams p{};
  p.in = x.p(); p.H = x.H; p.W = x.W; p.Cin = x.Cp;
  p.w = c.w.as<bf16_t>(); p.Cout = c.cout_p; p.kh = c.k; p.kw = c.k;
  p.stride = stride; p.pad_t = pad; p.pad_l = pad; p.upsample = upsample ? 1 : 0;
  p.Ho = y.H; p.Wo = y.W; p.bias = c.b.as<float>();
  p.resid = resid ? resid->p() : nullptr;
  p.out = y.p();
  rt::conv2d(p, st_main());
  return y;
}

FMap VAE::norm_act(const FMap& x, const DBuf& g, bool silu) {
  FMap y;
  y.H = x.H; y.W = x.W; y.C = x.C; y.Cp = x.Cp;
  y.buf = DBuf((size_t)x.px() * x.Cp * 2);
  kern::vae_norm(x.p(), (int)x.px(), x.C, x.Cp, g.as<float>(), silu, y.p(), st_main());
  return y;
}

FMap VAE::res_fwd(const FMap& x, const Res& r) {
  FMap sc;
  const FMap* resid = &x;
  if (r.has_sc) {
    sc = conv(x, r.sc, 1, 0, false, nullptr);
    resid = &sc;
  }
  FMap h = norm_act(x, r.g1, true);
  h = conv(h, r.c1, 1, 1, false, nullptr);
  h = norm_act(h, r.g2, true);
  return conv(h, r.c2, 1, 1, false, resid);
}

FMap VAE::attn_fwd(const FMap& x, const Attn& a) {
  // (keys padded to a multiple of 8 with zero rows, left out of the softmax, for the GEMMs' shapes: a picture whose
  // pixel count at this scale is not one, e.g. 1184 x 864 through the Qwen-Image 2.1 VAE; the others run as before)
  const int P = (int)x.px(), C = a.c, Pp = (P + 7) / 8 * 8;
  FMap n = norm_act(x, a.g, false);
  DBuf qkv((size_t)Pp * 3 * C * 2);
  if (Pp != P) qkv.zero();
  kern::GemmOut o;
  o.out = qkv.get(); o.ldo = 3 * C; o.mode = kern::OutMode::StoreBF16;
  linear_any(a.qkv, n.p(), x.Cp, P, o);
  const bf16_t* q = qkv.as<bf16_t>();
  const bf16_t* k = q + C;
  const bf16_t* v = q + 2 * C;
  DBuf att((size_t)P * C * 2);
  if (rt::vae_flash(C)) {
    // opt-in flash attention: scores stay on chip (V^T rows padded to 8 keys, zero, for 16-byte loads)
    const int Pv = (P + 7) / 8 * 8;
    DBuf vt((size_t)C * Pv * 2);
    if (Pv != P) vt.zero();
    kern::transpose_bf16(v, P, C, 3 * C, vt.as<bf16_t>(), Pv, st_main());
    rt::vae_flash_attn(q, k, 3 * C, vt.as<bf16_t>(), Pv, P, C, 1.f / sqrtf((float)C), att.as<bf16_t>(), C, st_main());
    return attn_out(x, a, att);
  }
  DBuf vt((size_t)C * Pp * 2);
  kern::transpose_bf16(v, Pp, C, 3 * C, vt.as<bf16_t>(), Pp, st_main());
  // single-head attention over all pixels; the Wan2.1 variant runs it at 1/8 scale, so its query rows go in chunks
  // that keep the [rows, P] scores near 256 MiB (each row's softmax is independent)
  int chunk = P;
  if (wan21_) chunk = std::max(64, std::min(P, (int)((256ull << 20) / ((size_t)Pp * 6)) / 64 * 64));
  for (int r0 = 0; r0 < P; r0 += chunk) {
    const int n = std::min(chunk, P - r0);
    DBuf s((size_t)n * Pp * 4);
    kern::GemmOut so;
    so.out = s.get(); so.ldo = Pp; so.mode = kern::OutMode::StoreF32;
    rt::gemm_bf16(q + (size_t)r0 * 3 * C, 3 * C, k, 3 * C, n, Pp, C, so, st_main());
    DBuf pm((size_t)n * Pp * 2);
    if (Pp != P) pm.zero();
    kern::softmax_rows(s.as<float>(), n, P, Pp, 1.f / sqrtf((float)C), pm.as<bf16_t>(), Pp, st_main());
    s.reset();
    kern::GemmOut ao;
    ao.out = att.as<bf16_t>() + (size_t)r0 * C; ao.ldo = C; ao.mode = kern::OutMode::StoreBF16;
    rt::gemm_bf16(pm.as<bf16_t>(), Pp, vt.as<bf16_t>(), Pp, n, C, Pp, ao, st_main());
  }
  return attn_out(x, a, att);
}

// x + proj(att)
FMap VAE::attn_out(const FMap& x, const Attn& a, const DBuf& att) {
  const int P = (int)x.px(), C = a.c;
  FMap y;
  y.H = x.H; y.W = x.W; y.C = x.C; y.Cp = x.Cp;
  y.buf = DBuf((size_t)P * x.Cp * 2);
  HIP_CHECK(hipMemcpyAsync(y.p(), x.p(), (size_t)P * x.Cp * 2, hipMemcpyDeviceToDevice, st_main()));
  kern::GemmOut po;
  po.out = y.p(); po.ldo = x.Cp; po.mode = kern::OutMode::AddBF16;
  linear_any(a.proj, att.as<bf16_t>(), C, P, po);
  return y;
}

DBuf VAE::encode21(const uint8_t* rgba, int H, int W) {
  if (H % 8 || W % 8) FAIL("VAE encode: %dx%d not a multiple of 8", W, H);
  FMap x;
  x.H = H; x.W = W; x.C = 3; x.Cp = 32;
  {
    std::vector<uint16_t> h((size_t)H * W * 32, 0);
    for (int64_t i = 0; i < (int64_t)H * W; i++) {
      const int al = rgba[i * 4 + 3];
      for (int c = 0; c < 3; c++) {
        const float v = (rgba[i * 4 + c] * al + 255.f * (255 - al)) / (255.f * 255.f);  // over white
        h[i * 32 + c] = f2bf(v * 2.f - 1.f);
      }
    }
    x.buf = DBuf(h.size() * 2);
    h2d(x.p(), h.data(), h.size() * 2);
  }
  x = conv(x, e_in, 1, 1, false, nullptr);
  for (auto& op : e_ops) x = op.res ? res_fwd(x, op.r) : conv(x, op.c, 2, 0, false, nullptr);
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
  x = conv(x, post_quant, 1, 0, false, nullptr);
  dump("w21_post_quant", x);
  x = conv(x, d_in, 1, 1, false, nullptr);
  x = res_fwd(x, d_mid0);
  x = attn_fwd(x, d_attn);
  x = res_fwd(x, d_mid1);
  dump("w21_mid", x);
  int i = 0;
  for (auto& op : d_ops) {
    x = op.res ? res_fwd(x, op.r) : conv(x, op.c, 1, 1, true, nullptr);
    if (!op.res) dump(strf("w21_up%d", i).c_str(), x);
    i++;
  }
  x = norm_act(x, d_head_g, true);
  x = conv(x, d_head, 1, 1, false, nullptr);
  dump("w21_out", x);
  auto o = download<uint16_t>(x.p(), (size_t)x.px() * x.Cp);
  std::vector<uint8_t> img((size_t)x.px() * 4);
  for (int64_t p = 0; p < x.px(); p++) {
    for (int c = 0; c < 3; c++) {
      float v = bf2f(o[p * x.Cp + c]);
      v = fminf(1.f, fmaxf(-1.f, v));
      img[p * 4 + c] = (uint8_t)lrintf((v + 1.f) * 0.5f * 255.f);
    }
    img[p * 4 + 3] = 255;
  }
  return img;
}

DBuf VAE::encode(const uint8_t* rgba, int H, int W) {
  if (!loaded_) FAIL("VAE not loaded");
  if (wan21_) return encode21(rgba, H, W);
  if (H % 16 || W % 16) FAIL("VAE encode: %dx%d not a multiple of 16", W, H);
  FMap x;
  x.H = H; x.W = W; x.C = 4; x.Cp = 32;
  {
    std::vector<uint16_t> h((size_t)H * W * 32, 0);
    for (int64_t i = 0; i < (int64_t)H * W; i++)
      for (int c = 0; c < 4; c++) h[i * 32 + c] = f2bf(rgba[i * 4 + c] / 255.f * 2.f - 1.f);
    x.buf = DBuf(h.size() * 2);
    h2d(x.p(), h.data(), h.size() * 2);
  }
  x = conv(x, e_in, 1, 1, false, nullptr);
  dump("enc_conv_in", x);
  int li = 0;
  for (auto& L : e_lv) {
    FMap copy = std::move(x);
    FMap h = res_fwd(copy, L.res[0]);
    dump(strf("enc_l%d_r0", li).c_str(), h);
    h = res_fwd(h, L.res[1]);
    dump(strf("enc_l%d_r1", li).c_str(), h);
    if (L.has_resample) h = conv(h, L.resample, 2, 0, false, nullptr);
    if (L.has_resample) dump(strf("enc_l%d_ds", li).c_str(), h);
    FMap sc;
    sc.H = h.H; sc.W = h.W; sc.C = h.C; sc.Cp = h.Cp;
    sc.buf = DBuf((size_t)sc.px() * sc.Cp * 2);
    kern::vae_avgdown(copy.p(), copy.H, copy.W, copy.C, copy.Cp, h.C, h.Cp, L.ft, L.fs, sc.p(), st_main());
    kern::add_bf16(h.p(), sc.p(), h.p(), h.px() * h.Cp, st_main());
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
  x = conv(x, post_quant, 1, 0, false, nullptr);
  x = conv(x, d_in, 1, 1, false, nullptr);
  x = res_fwd(x, d_mid0);
  x = attn_fwd(x, d_attn);
  x = res_fwd(x, d_mid1);
  for (auto& L : d_lv) {
    FMap copy = std::move(x);
    FMap y = res_fwd(copy, L.res[0]);
    for (size_t r = 1; r < L.res.size(); r++) y = res_fwd(y, L.res[r]);
    if (L.has_resample) y = conv(y, L.resample, 1, 1, true, nullptr);
    if (L.shortcut) {
      FMap sc;
      sc.H = y.H; sc.W = y.W; sc.C = y.C; sc.Cp = y.Cp;
      sc.buf = DBuf((size_t)sc.px() * sc.Cp * 2);
      kern::vae_dupup(copy.p(), copy.H, copy.W, copy.C, copy.Cp, y.C, y.Cp, L.ft, L.fs, sc.p(), st_main());
      kern::add_bf16(y.p(), sc.p(), y.p(), y.px() * y.Cp, st_main());
    }
    x = std::move(y);
  }
  x = norm_act(x, d_head_g, true);
  x = conv(x, d_head, 1, 1, false, nullptr);
  auto o = download<uint16_t>(x.p(), (size_t)x.px() * x.Cp);
  std::vector<uint8_t> img((size_t)x.px() * 4);
  for (int64_t i = 0; i < x.px(); i++)
    for (int c = 0; c < 4; c++) {
      float v = bf2f(o[i * x.Cp + c]);
      v = fminf(1.f, fmaxf(-1.f, v));
      img[i * 4 + c] = (uint8_t)lrintf((v + 1.f) * 0.5f * 255.f);
    }
  return img;
}

}  // namespace korat
