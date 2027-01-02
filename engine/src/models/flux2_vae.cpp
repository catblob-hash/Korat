#include "models/flux2_vae.h"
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
  FILE* fp = fopen(strf("%s/f2_%s_%dx%dx%d.f32", dir, name, x.H, x.W, x.C).c_str(), "wb");
  fwrite(f.data(), 4, f.size(), fp);
  fclose(fp);
}

// Both layouts are accepted: LDM (ComfyUI flux2-vae: down.N.block.M, mid.attn_1.q 1x1 convs, nin_shortcut) and
// diffusers (flux2-vae_small: down_blocks.N.resnets.M, mid_block.attentions.0.to_q linears, conv_shortcut).
bool Flux2VAE::is_flux2(const SafeTensors& st) {
  return st.has("bn.running_mean") && st.has("encoder.conv_in.weight") && st.has("decoder.conv_in.weight");
}

void Flux2VAE::bn_stats(const std::string& path, std::vector<float>& mean, std::vector<float>& std_) {
  SafeTensors st(path);
  if (!st.has("bn.running_mean")) FAIL("%s has no batch-norm statistics: not a FLUX.2 VAE", path.c_str());
  mean = st.to_f32("bn.running_mean");
  const auto v = st.to_f32("bn.running_var");
  if (mean.size() != 128 || v.size() != 128) FAIL("%s: unexpected batch-norm statistics", path.c_str());
  std_.resize(v.size());
  for (size_t i = 0; i < v.size(); i++) std_[i] = sqrtf(v[i] + 1e-4f);
}

Flux2VAE::Res Flux2VAE::load_res(const SafeTensors& st, const std::string& p) {
  Res r;
  r.c1 = load_conv(st, p + ".conv1");
  r.c2 = load_conv(st, p + ".conv2");
  r.cin = r.c1.cin;
  r.cout = r.c1.cout;
  r.n1w = load_vec_f32(st, p + ".norm1.weight", pad32(r.cin));
  r.n1b = load_vec_f32(st, p + ".norm1.bias", pad32(r.cin));
  r.n2w = load_vec_f32(st, p + ".norm2.weight", pad32(r.cout));
  r.n2b = load_vec_f32(st, p + ".norm2.bias", pad32(r.cout));
  for (const char* sc : {".nin_shortcut", ".conv_shortcut"})
    if (st.has(p + sc + ".weight")) {
      r.sc = load_conv(st, p + sc);
      r.has_sc = true;
    }
  return r;
}

Flux2VAE::Attn Flux2VAE::load_attn(const SafeTensors& st, const std::string& p) {
  Attn a;
  const bool diff = st.has(p + ".to_q.weight");
  auto mk = [&](const std::vector<std::string>& names) {
    if (st.info(names[0] + ".weight").shape.size() == 2) {  // diffusers linears
      Linear L = names.size() == 1 ? load_linear(st, names[0], WConv{WT::BF16}) : load_linear_cat(st, names, WConv{WT::BF16});
      if (L.K % 32) FAIL("flux2 vae attention: width %d", L.K);
      return L;
    }
    std::vector<Linear> cs;
    for (auto& n : names) cs.push_back(conv_linear(load_conv(st, n, false, true)));
    if (cs.size() == 1) return std::move(cs[0]);
    Linear L;
    L.K = cs[0].K;
    L.wl = cs[0].wl;  // (whole tiles of 64 rows)
    L.use = cs[0].use;
    for (auto& c : cs) L.N += c.N;
    L.w = DBuf((size_t)L.N * L.K * 2, false);
    L.bias = DBuf((size_t)L.N * 4, false);
    size_t row = 0;
    // on the main stream: load_conv's uploads are ordered before its work (Uploader::flush), not before the null
    // stream's (a plain hipMemcpy here read biases still in flight, now and then)
    for (auto& c : cs) {
      HIP_CHECK(hipMemcpyAsync(L.w.as<bf16_t>() + row * L.K, c.w.get(), (size_t)c.N * L.K * 2, hipMemcpyDeviceToDevice, st_main()));
      HIP_CHECK(hipMemcpyAsync(L.bias.as<float>() + row, c.bias.get(), (size_t)c.N * 4, hipMemcpyDeviceToDevice, st_main()));
      row += c.N;
    }
    sync();  // `cs` (the sources) are freed on return
    return L;
  };
  if (diff) {
    a.qkv = mk({p + ".to_q", p + ".to_k", p + ".to_v"});
    a.proj = mk({p + ".to_out.0"});
  } else {
    a.qkv = mk({p + ".q", p + ".k", p + ".v"});
    a.proj = mk({p + ".proj_out"});
  }
  a.c = a.proj.N;
  const std::string nn = diff ? p + ".group_norm" : p + ".norm";
  a.nw = load_vec_f32(st, nn + ".weight", pad32(a.c));
  a.nb = load_vec_f32(st, nn + ".bias", pad32(a.c));
  return a;
}

void Flux2VAE::load(const std::string& path) {
  if (serves(path)) return;
  unload();
  free_ = sched::free_rounding();
  Timer t;
  SafeTensors st(path);
  if (!st.has("encoder.conv_in.weight") || !st.has("decoder.conv_in.weight"))
    FAIL("%s is not a FLUX VAE (AutoencoderKL, LDM or diffusers layout)", path.c_str());
  flux1_ = !st.has("bn.running_mean");
  const bool diff = st.has("encoder.down_blocks.0.resnets.0.conv1.weight");
  // name of resnet r of encoder level i / decoder level i (execution order for the decoder)
  auto enc_res = [&](int i, int r) {
    return diff ? strf("encoder.down_blocks.%d.resnets.%d", i, r) : strf("encoder.down.%d.block.%d", i, r);
  };
  auto enc_down = [&](int i) {
    return diff ? strf("encoder.down_blocks.%d.downsamplers.0.conv", i) : strf("encoder.down.%d.downsample.conv", i);
  };
  int nenc = 0, nlev = 0;
  while (st.has(enc_res(nenc, 0) + ".conv1.weight")) nenc++;
  while (st.has(diff ? strf("decoder.up_blocks.%d.resnets.0.conv1.weight", nlev) : strf("decoder.up.%d.block.0.conv1.weight", nlev))) nlev++;
  std::vector<WinoConv> wc{{"encoder.conv_in", 1.}, {"decoder.conv_out", 1., false, true}};
  {
    const double low = std::ldexp(1., -2 * (nenc - 1)), dlow = std::ldexp(1., -2 * (nlev - 1));  // (the latent's size)
    auto both = [&](const std::string& r, double s) { wc.push_back({r + ".conv1", s}); wc.push_back({r + ".conv2", s}); };
    wc.push_back({"encoder.conv_out", low}); wc.push_back({"decoder.conv_in", dlow});
    for (const std::string m : {diff ? "_block.resnets.0" : ".block_1", diff ? "_block.resnets.1" : ".block_2"}) both("encoder.mid" + m, low), both("decoder.mid" + m, dlow);
    for (int i = 0; i < nenc; i++)
      for (int r = 0; st.has(enc_res(i, r) + ".conv1.weight"); r++) both(enc_res(i, r), std::ldexp(1., -2 * i));
    for (int i = 0; i < nlev; i++) {
      const double s = std::ldexp(1., -2 * (diff ? nlev - 1 - i : i));
      auto res = [&](int r) { return diff ? strf("decoder.up_blocks.%d.resnets.%d", i, r) : strf("decoder.up.%d.block.%d", i, r); };
      for (int r = 0; st.has(res(r) + ".conv1.weight"); r++) both(res(r), s);
      wc.push_back({diff ? strf("decoder.up_blocks.%d.upsamplers.0.conv", i) : strf("decoder.up.%d.upsample.conv", i), 4 * s, false, false, true});
    }
  }
  const WinoWeights wino(free_, "wino_w", st, 1, wc);
  e_in = load_conv(st, "encoder.conv_in");
  e_lv.clear();
  for (int i = 0; st.has(enc_res(i, 0) + ".conv1.weight"); i++) {
    Level L;
    for (int r = 0; st.has(enc_res(i, r) + ".conv1.weight"); r++) L.res.push_back(load_res(st, enc_res(i, r)));
    L.has_resample = st.has(enc_down(i) + ".weight");
    if (L.has_resample) L.resample = load_conv(st, enc_down(i), false, false, 2);
    e_lv.push_back(std::move(L));
  }
  const std::string em = diff ? "encoder.mid_block." : "encoder.mid.";
  e_mid0 = load_res(st, em + (diff ? "resnets.0" : "block_1"));
  e_attn = load_attn(st, em + (diff ? "attentions.0" : "attn_1"));
  e_mid1 = load_res(st, em + (diff ? "resnets.1" : "block_2"));
  const std::string eno = diff ? "encoder.conv_norm_out" : "encoder.norm_out";
  e_nw = load_vec_f32(st, eno + ".weight", pad32(e_mid1.cout));
  e_nb = load_vec_f32(st, eno + ".bias", pad32(e_mid1.cout));
  e_out = load_conv(st, "encoder.conv_out");
  const std::string qc = st.has("encoder.quant_conv.weight") ? "encoder.quant_conv" : "quant_conv";
  const std::string pq = st.has("decoder.post_quant_conv.weight") ? "decoder.post_quant_conv" : "post_quant_conv";
  has_quant_ = st.has(qc + ".weight");
  has_post_quant_ = st.has(pq + ".weight");
  if (has_quant_) quant = load_conv(st, qc);
  if (has_post_quant_) post_quant = load_conv(st, pq);
  zc_ = has_post_quant_ ? post_quant.cin : (int)st.info("decoder.conv_in.weight").shape[1];
  d_in = load_conv(st, "decoder.conv_in");
  const std::string dm = diff ? "decoder.mid_block." : "decoder.mid.";
  d_mid0 = load_res(st, dm + (diff ? "resnets.0" : "block_1"));
  d_attn = load_attn(st, dm + (diff ? "attentions.0" : "attn_1"));
  d_mid1 = load_res(st, dm + (diff ? "resnets.1" : "block_2"));
  d_lv.clear();
  for (int e = 0; e < nlev; e++) {  // execution order: deepest level first (diffusers up_blocks.0, LDM up.N-1)
    const int i = diff ? e : nlev - 1 - e;
    auto res = [&](int r) { return diff ? strf("decoder.up_blocks.%d.resnets.%d", i, r) : strf("decoder.up.%d.block.%d", i, r); };
    const std::string up = diff ? strf("decoder.up_blocks.%d.upsamplers.0.conv", i) : strf("decoder.up.%d.upsample.conv", i);
    Level L;
    for (int r = 0; st.has(res(r) + ".conv1.weight"); r++) L.res.push_back(load_res(st, res(r)));
    L.has_resample = st.has(up + ".weight");
    if (L.has_resample) L.resample = load_conv(st, up);
    d_lv.push_back(std::move(L));
  }
  const std::string dno = diff ? "decoder.conv_norm_out" : "decoder.norm_out";
  d_nw = load_vec_f32(st, dno + ".weight", pad32(d_lv.back().res.back().cout));
  d_nb = load_vec_f32(st, dno + ".bias", pad32(d_lv.back().res.back().cout));
  d_out = load_conv(st, "decoder.conv_out");
  if (!flux1_) {
    auto m = st.to_f32("bn.running_mean"), v = st.to_f32("bn.running_var");
    if ((int)m.size() != 4 * zc_ || v.size() != m.size()) FAIL("%s: unexpected batch-norm statistics", path.c_str());
    bn_mean_ = m;
    bn_std_.resize(v.size());
    for (size_t i = 0; i < v.size(); i++) bn_std_[i] = sqrtf(v[i] + 1e-4f);
  }
  Uploader::get().flush();
  sync();
  bytes_ = 0;
  for (auto& kv : st.all()) bytes_ += kv.second.nbytes / (kv.second.dt == DT::F32 ? 2 : 1);
  bytes_ += wino.bytes();
  path_ = path;
  loaded_ = true;
  LOGI("FLUX.%d VAE loaded from %s (%d latent channels, encoder %d levels, decoder %d levels, decoder width %d) in %.0f ms",
       flux1_ ? 1 : 2, path.c_str(), zc_, (int)e_lv.size(), (int)d_lv.size(), d_in.cout, t.ms());
}

void Flux2VAE::unload() {
  e_lv.clear();
  d_lv.clear();
  e_in = Conv(); e_out = Conv(); quant = Conv(); post_quant = Conv(); d_in = Conv(); d_out = Conv();
  e_mid0 = Res(); e_mid1 = Res(); d_mid0 = Res(); d_mid1 = Res();
  e_attn = Attn(); d_attn = Attn();
  e_nw.reset(); e_nb.reset(); d_nw.reset(); d_nb.reset();
  bn_mean_.clear(); bn_std_.clear();
  flux1_ = false;
  has_quant_ = has_post_quant_ = true;
  loaded_ = false;
  path_.clear();
  bytes_ = 0;
}

FMap Flux2VAE::conv(const FMap& x, const Conv& c, int stride, int pad, bool upsample, const FMap* resid) const {
  if (x.Cp != c.cin_p) FAIL("flux2 vae conv: channel mismatch %d vs %d", x.Cp, c.cin_p);
  FMap y;
  const int Hs = upsample ? 2 * x.H : x.H, Ws = upsample ? 2 * x.W : x.W;
  if (stride == 2) { y.H = Hs / 2; y.W = Ws / 2; }
  else { y.H = Hs + 2 * pad - c.k + 1; y.W = Ws + 2 * pad - c.k + 1; }
  y.C = c.cout;
  y.Cp = c.cout_p;
  y.buf = DBuf((size_t)y.px() * y.Cp * 2);
  if (stride == 1 && !resid && c.k == 3 && &c != &e_out) {  // (a norm comes behind it)
    y.tiles = norm_conv_tiles(x, c, pad, upsample, 0, y.H, false);
    if (y.tiles) y.sums = DBuf((size_t)y.tiles * y.Cp * 8);
  }
  if (scratch_dry()) return y;
  kern::ConvParams p{};
  p.in = x.p(); p.H = x.H; p.W = x.W; p.Cin = x.Cp;
  p.w = c.w.as<bf16_t>(); p.wf = c.wf.as<bf16_t>(); p.wz = c.wz.as<uint16_t>(); p.Cout = c.cout_p; p.kh = c.k; p.kw = c.k;
  p.stride = stride; p.pad_t = pad; p.pad_l = pad; p.upsample = upsample ? 1 : 0;
  p.Ho = y.H; p.Wo = y.W; p.bias = c.b.as<float>();
  p.resid = resid ? resid->p() : nullptr;
  p.out = y.p();
  p.sums = y.sums.as<float>();
  rt::conv2d(p, st_main());
  return y;
}

// a map's group norm: the scales [C] and shifts [C] behind the chunks' sums (kern::group_norm_stats), or alone where the convolutions have summed the map up already
struct Flux2VAE::Stats {
  DBuf b;
  size_t at = 0;  // of the scales, in floats
  int64_t px = 0; // 0: they stand alone
  const float* sc() const { return b.as<float>() + at; }
  // (group_norm_apply finds them behind the sums of a map of that many pixels; of none: at once)
  PixelNorm apply(const FMap& x, bool silu = true) const {
    return [this, C = x.C, Cp = x.Cp, silu](const bf16_t* a, int64_t n, bf16_t* y) { kern::group_norm_apply(a, n, px, C, Cp, silu, y, b.as<float>(), st_main()); };
  }
};
Flux2VAE::Stats Flux2VAE::stats(const FMap& x, const DBuf& w, const DBuf& b) const {
  Stats s;
  if (x.tiles) {
    s.b = DBuf((size_t)x.C * 8);
    if (!scratch_dry()) kern::group_norm_join(x.sums.as<float>(), x.tiles, x.px(), x.C, 32, w.as<float>(), b.as<float>(), 1e-6f, s.b.as<float>(), st_main());
    FMap& read = const_cast<FMap&>(x);  // (nobody else asks for them: 16 MiB of a map of 256 channels and 1 MP)
    read.sums.reset();
    read.tiles = 0;
    return s;
  }
  s.px = x.px();
  s.b = DBuf(kern::group_norm_scratch(s.px, x.C));
  s.at = s.b.size() / 4 - 2 * (size_t)x.C;
  if (!scratch_dry()) kern::group_norm_stats(x.p(), s.px, x.C, x.Cp, 32, w.as<float>(), b.as<float>(), 1e-6f, s.b.as<float>(), st_main());
  return s;
}
FMap Flux2VAE::norm(const FMap& x, const DBuf& w, const DBuf& b, bool silu) const {
  FMap y;
  y.H = x.H; y.W = x.W; y.C = x.C; y.Cp = x.Cp;
  y.buf = DBuf((size_t)x.px() * x.Cp * 2);
  const Stats s = stats(x, w, b);
  if (!scratch_dry()) s.apply(x, silu)(x.p(), x.px(), y.p());
  return y;
}

FMap Flux2VAE::norm_conv(const FMap& x, const DBuf& w, const DBuf& b, const Conv& c, int band, FMap* resid) const {
  if (x.Cp != c.cin_p) FAIL("flux2 vae conv: channel mismatch %d vs %d", x.Cp, c.cin_p);
  const Stats st = stats(x, w, b);
  const PixelNorm norm = st.apply(x);
  // (a pixel of the residual is read by the tile that writes it, before it does)
  FMap y = resid ? std::move(*resid) : fmap(x.H, x.W, c.cout, c.cout_p);
  const int nb = band > 0 ? (x.H + band - 1) / band : 1;
  auto row = [&](int i) { return (int)((int64_t)x.H * i / nb); };
  std::vector<int> at(nb + 1, 0);  // the bands' tiles
  for (int i = 0; i < nb; i++) {
    const int n = norm_conv_tiles(x, c, 1, false, row(i), row(i + 1), true);
    at[i + 1] = n && (i == 0 || at[i]) ? at[i] + n : 0;
  }
  y.tiles = at[nb];
  y.sums = y.tiles ? DBuf((size_t)y.tiles * y.Cp * 8) : DBuf();
  for (int i = 0; i < nb; i++) {
    bf16_t* o = y.p() + (int64_t)row(i) * y.row();
    norm_conv_groups(x, norm, st.sc(), c, 1, false, row(i), row(i + 1), resid ? o : nullptr, o, y.tiles ? y.sums.as<float>() + (size_t)at[i] * y.Cp * 2 : nullptr);
  }
  return y;
}

FMap Flux2VAE::res_fwd(FMap x, const Res& r, int band) const {
  FMap h = norm_conv(x, r.n1w, r.n1b, r.c1, band);
  if (r.has_sc) x = band > 0 && r.sc.cout_p <= r.sc.cin_p ? shrink(std::move(x), r.sc, band) : conv(x, r.sc, 1, 0, false, nullptr);
  return norm_conv(h, r.n2w, r.n2b, r.c2, band, &x);
}

FMap Flux2VAE::shrink(FMap x, const Conv& c, int band) const {
  FMap y;
  y.H = x.H; y.W = x.W; y.C = c.cout; y.Cp = c.cout_p;
  const int first = std::min(band, x.H);
  {
    const FMap t = fmap(first, x.W, c.cout, c.cout_p);
    norm_conv_rows(x, 0, {}, c, 0, false, 0, first, nullptr, t.p());
    if (!scratch_dry())
      HIP_CHECK(hipMemcpyAsync(x.p(), t.p(), (size_t)first * t.row() * 2, hipMemcpyDeviceToDevice, st_main()));
  }
  // the rows behind it straight to their place, as many at a time as end in front of the ones still to be read
  for (int o0 = first; o0 < x.H;) {
    const int o1 = c.cout_p < c.cin_p ? std::min<int64_t>(x.H, (int64_t)o0 * c.cin_p / c.cout_p) : x.H;
    norm_conv_rows(x, 0, {}, c, 0, false, o0, o1, nullptr, x.p() + (int64_t)o0 * y.row());
    o0 = o1;
  }
  y.buf = std::move(x.buf);
  return y;
}

// single-head attention over all pixels, chunked over queries so the score block stays bounded
FMap Flux2VAE::attn_fwd(const FMap& x, const Attn& a) const {
  const int P = (int)x.px(), C = a.c;
  if (x.Cp != C) FAIL("flux2 vae attention: channel padding");
  const bool dry = scratch_dry();
  const int Pp = (P + 63) / 64 * 64;
  FMap n = norm(x, a.nw, a.nb, false);
  DBuf qkv((size_t)P * 3 * C * 2);
  kern::GemmOut o;
  o.out = qkv.get(); o.ldo = 3 * C; o.mode = kern::OutMode::StoreBF16;
  if (!dry) linear_any(a.qkv, n.p(), C, P, o);
  n.buf.reset();
  const bf16_t* q = qkv.as<bf16_t>();
  if (rt::mid_ring(C, P)) {
    DBuf tiles(kern::mid_ring_bytes(P, C)), att((size_t)P * C * 2);
    if (!dry) rt::mid_ring_attn(q, 3 * C, P, C, tiles.get(), att.as<bf16_t>(), C, st_main());
    return attn_out(x, a, att);
  }
  if (rt::vae_flash(C)) {
    // opt-in flash attention: scores stay on chip (no K copy; V^T [C][Pp], zero padded)
    DBuf vt((size_t)C * Pp * 2), att((size_t)P * C * 2);
    vt.zero();
    if (dry) return attn_out(x, a, att);
    kern::transpose_bf16(q + 2 * C, P, C, 3 * C, vt.as<bf16_t>(), Pp, st_main());
    rt::vae_flash_attn(q, q + C, 3 * C, vt.as<bf16_t>(), Pp, P, C, 1.f / sqrtf((float)C), att.as<bf16_t>(), C, st_main());
    return attn_out(x, a, att);
  }
  // K padded to Pp rows (zero; as fragments where the scheduler says so)
  const kern::Layout kl = sched::vae_keys_frag(C, true) ? kern::Layout::Frag : kern::Layout::Rows;
  DBuf kp((size_t)kern::lay_bytes(kl, Pp, (int64_t)C * 2));
  if (dry) {
  } else if (kl == kern::Layout::Frag) {
    kern::rows_to_frag_bf16(q + C, P, C, 3 * C, kp.as<bf16_t>(), Pp, st_main());
  } else {
    kp.zero();
    HIP_CHECK(hipMemcpy2DAsync(kp.get(), (size_t)C * 2, q + C, (size_t)3 * C * 2, (size_t)C * 2, P, hipMemcpyDeviceToDevice, st_main()));
  }
  const AttnValues vt(q + 2 * C, P, C, 3 * C, Pp);
  const size_t cap = sched::peak_cap("vae_attn");
  const int QC = cap ? std::max(64, std::min(P, (int)(cap / ((size_t)Pp * 6)) / 64 * 64)) : P;
  DBuf s((size_t)QC * Pp * 4), pm((size_t)QC * Pp * 2), att((size_t)P * C * 2);
  pm.zero();
  for (int q0 = 0; q0 < P && !dry; q0 += QC) {
    const int nq = std::min(QC, P - q0);
    kern::GemmOut so;
    so.out = s.get(); so.ldo = Pp; so.mode = kern::OutMode::StoreF32;
    rt::gemm_bf16(q + (size_t)q0 * 3 * C, 3 * C, kp.as<bf16_t>(), C, nq, Pp, C, so, st_main(), kl);
    kern::softmax_bias_rows(s.as<float>(), nq, P, Pp, 1.f / sqrtf((float)C), nullptr, pm.as<bf16_t>(), Pp, st_main());
    kern::GemmOut ao;
    ao.out = att.as<bf16_t>() + (size_t)q0 * C; ao.ldo = C; ao.mode = kern::OutMode::StoreBF16;
    rt::gemm_bf16(pm.as<bf16_t>(), Pp, vt.t.as<bf16_t>(), Pp, nq, C, Pp, ao, st_main(), vt.l);
  }
  return attn_out(x, a, att);
}

// x + proj(att)
FMap Flux2VAE::attn_out(const FMap& x, const Attn& a, const DBuf& att) const {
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

FMap Flux2VAE::enc_body(FMap x) const {
  const int H = x.H, W = x.W, band = sched::pick_bands("vae_enc", strf("fl2_%d", e_in.cout), (int)((int64_t)H * W >> 10), sched::band_choices(H, W, {0}),
                                                       [&](sched::Bands b) { return scratch_size_class(enc_bytes(H, W, b.band)); }).band;
  const ScratchArena room(enc_bytes(H, W, band));
  return enc_run(std::move(x), band);
}

size_t Flux2VAE::enc_bytes(int H, int W, int band) const {
  ScratchDry d;
  FMap x;  // (the picture's own memory lies outside)
  x.H = H; x.W = W; x.C = e_in.cin; x.Cp = e_in.cin_p;
  const FMap y = enc_run(std::move(x), band);
  return d.peak();
}

FMap Flux2VAE::enc_run(FMap x, int band) const {
  auto dump_ = [&](const std::string& n) { if (!scratch_dry()) dump(n.c_str(), x); };
  x = conv(x, e_in, 1, 1, false, nullptr);
  for (size_t li = 0; li < e_lv.size(); li++) {
    const Level& L = e_lv[li];
    for (auto& r : L.res) x = res_fwd(std::move(x), r, band);
    if (L.has_resample) x = conv(x, L.resample, 2, 0, false, nullptr);  // pad (0, 1, 0, 1), stride 2
    dump_(strf("enc_l%zu", li));
  }
  x = res_fwd(std::move(x), e_mid0);
  x = attn_fwd(x, e_attn);
  x = res_fwd(std::move(x), e_mid1);
  dump_("enc_mid");
  x = norm(x, e_nw, e_nb, true);
  x = conv(x, e_out, 1, 1, false, nullptr);
  if (has_quant_) x = conv(x, quant, 1, 0, false, nullptr);
  dump_("enc_moments");
  return x;
}

void Flux2VAE::dec_run(FMap x, int band, const RowChain::Sink& sink, FMap* whole) const {
  auto dump_ = [&](const std::string& n) { if (!scratch_dry()) dump(n.c_str(), x); };
  if (has_post_quant_) x = conv(x, post_quant, 1, 0, false, nullptr);
  x = conv(x, d_in, 1, 1, false, nullptr);
  x = res_fwd(std::move(x), d_mid0);
  x = attn_fwd(x, d_attn);
  x = res_fwd(std::move(x), d_mid1);
  dump_("dec_mid");
  for (size_t li = 0; li < d_lv.size(); li++) {
    const Level& L = d_lv[li];
    for (auto& r : L.res) x = res_fwd(std::move(x), r, band);
    if (L.has_resample) x = conv(x, L.resample, 1, 1, true, nullptr);
    dump_(strf("dec_l%zu", li));
  }
  // the head, a band at a time to whoever takes the picture
  const Stats st = stats(x, d_nw, d_nb);
  const PixelNorm norm = st.apply(x);
  const int nb = band > 0 ? (x.H + band - 1) / band : 1;
  for (int i = 0; i < nb; i++) {
    const int o0 = (int)((int64_t)x.H * i / nb), o1 = (int)((int64_t)x.H * (i + 1) / nb);
    if (whole) {
      norm_conv_groups(x, norm, st.sc(), d_out, 1, false, o0, o1, nullptr, whole->p() + (int64_t)o0 * whole->row(), nullptr);
    } else {
      const FMap y = fmap(o1 - o0, x.W, d_out.cout, d_out.cout_p);
      norm_conv_groups(x, norm, st.sc(), d_out, 1, false, o0, o1, nullptr, y.p(), nullptr);
      sink(y.p(), o0, o1 - o0);
    }
  }
}

size_t Flux2VAE::dec_bytes(int h, int w, int band, bool whole) const {
  ScratchDry d;
  FMap x, y;  // (the latent's and the whole map's own memory lie outside)
  x.H = h; x.W = w; x.C = zc_; x.Cp = pad32(zc_);
  y.H = 8 * h; y.W = 8 * w; y.C = d_out.cout; y.Cp = d_out.cout_p;
  dec_run(std::move(x), band, [](const bf16_t*, int, int) {}, whole ? &y : nullptr);
  return d.peak();
}

std::vector<sched::Bands> Flux2VAE::decode_choices(int H, int W, bool all) const { return sched::band_choices(H, W, {0}, all); }

int Flux2VAE::dec_band(int h, int w) const {
  return sched::pick_bands("vae_dec", decode_class(), (int)((int64_t)h * w * 64 >> 10), decode_choices(8 * h, 8 * w),
                           [&](sched::Bands b) { return scratch_size_class(dec_bytes(h, w, b.band, false)); }).band;
}

size_t Flux2VAE::decode_peak(int H, int W) const {
  return loaded_ ? scratch_size_class(dec_bytes(H / 8, W / 8, dec_band(H / 8, W / 8), false)) : 0;
}

std::vector<float> Flux2VAE::encode_raw(const float* rgb, int H, int W) {
  if (!loaded_) FAIL("FLUX VAE not loaded");
  if (H % 8 || W % 8) FAIL("FLUX VAE encode: %dx%d not a multiple of 8", W, H);
  FMap x = host_map(H, W, 3, [&](int64_t i, uint16_t* d) { for (int c = 0; c < 3; c++) d[c] = f2bf(rgb[i * 3 + c]); });
  x = enc_body(std::move(x));
  auto hb = download<uint16_t>(x.p(), (size_t)x.px() * x.Cp);
  std::vector<float> lat((size_t)x.px() * zc_);
  for (int64_t i = 0; i < x.px(); i++)
    for (int c = 0; c < zc_; c++) lat[i * zc_ + c] = bf2f(hb[i * x.Cp + c]);
  return lat;
}

FMap Flux2VAE::encode_map(FMap x) {
  if (!loaded_) FAIL("FLUX VAE not loaded");
  if (x.H % 8 || x.W % 8 || x.Cp != 32) FAIL("FLUX VAE encode: %dx%d (%d channels) unsupported", x.W, x.H, x.Cp);
  return enc_body(std::move(x));
}

FMap Flux2VAE::decode_map(FMap x) {
  if (!loaded_) FAIL("FLUX VAE not loaded");
  if (x.C != zc_ || x.Cp != pad32(zc_)) FAIL("FLUX VAE decode: latent with %d channels", x.C);
  const int h = x.H, w = x.W, band = dec_band(h, w);
  FMap y = fmap(8 * h, 8 * w, d_out.cout, d_out.cout_p);
  const ScratchArena room(dec_bytes(h, w, band, true));
  dec_run(std::move(x), band, {}, &y);
  return y;
}

std::vector<float> Flux2VAE::decode_raw(const float* lat, int h, int w) {
  if (!loaded_) FAIL("FLUX VAE not loaded");
  FMap x;
  x.H = h; x.W = w; x.C = zc_; x.Cp = pad32(zc_);
  {
    auto l = download<float>(lat, (size_t)h * w * zc_);
    std::vector<uint16_t> b((size_t)x.px() * x.Cp, 0);
    for (int64_t i = 0; i < x.px(); i++)
      for (int c = 0; c < zc_; c++) b[i * x.Cp + c] = f2bf(l[i * zc_ + c]);
    x.buf = DBuf(b.size() * 2);
    h2d(x.p(), b.data(), b.size() * 2);
  }
  const int W = 8 * w, Cp = d_out.cout_p;
  std::vector<float> img((size_t)h * w * 64 * 3);
  RowsOut out(W, Cp, [&](const uint16_t* o, int r0, int n) {
    float* q = img.data() + (size_t)r0 * W * 3;
    for (int64_t i = 0; i < (int64_t)n * W; i++)
      for (int c = 0; c < 3; c++) q[i * 3 + c] = fminf(1.f, fmaxf(-1.f, bf2f(o[i * Cp + c])));
  });
  {
    const int lh = x.H, lw = x.W, band = dec_band(lh, lw);
    const ScratchArena room(dec_bytes(lh, lw, band, false));
    dec_run(std::move(x), band, [&](const bf16_t* p, int r0, int n) { out.push(p, r0, n); }, nullptr);
  }
  out.finish();
  return img;
}

DBuf Flux2VAE::encode(const uint8_t* rgba, int H, int W) {
  if (!loaded_) FAIL("FLUX.2 VAE not loaded");
  if (flux1_) FAIL("%s is a FLUX.1 VAE (no batch-norm statistics); MOSS-Image needs the FLUX.2 VAE", path_.c_str());
  if (H % 16 || W % 16) FAIL("FLUX.2 VAE encode: %dx%d not a multiple of 16", W, H);
  FMap x = host_map(H, W, 3, [&](int64_t i, uint16_t* d) {
    const int a = rgba[i * 4 + 3];
    for (int c = 0; c < 3; c++) {
      const int v = (rgba[i * 4 + c] * a + 255 * (255 - a) + 127) / 255;  // over white
      d[c] = f2bf(v / 127.5f - 1.f);
    }
  });
  x = enc_body(std::move(x));
  // posterior mode (first zc channels), 2x2 pack (c, dy, dx), batch-norm normalisation
  const int h = H / 16, w = W / 16, C4 = 4 * zc_;
  auto hb = download<uint16_t>(x.p(), (size_t)x.px() * x.Cp);
  std::vector<float> lat((size_t)h * w * C4);
  for (int y = 0; y < h; y++)
    for (int xx = 0; xx < w; xx++)
      for (int c = 0; c < zc_; c++)
        for (int dy = 0; dy < 2; dy++)
          for (int dx = 0; dx < 2; dx++) {
            const int ch = c * 4 + dy * 2 + dx;
            const float v = bf2f(hb[((size_t)(2 * y + dy) * x.W + (2 * xx + dx)) * x.Cp + c]);
            lat[((size_t)y * w + xx) * C4 + ch] = (v - bn_mean_[ch]) / bn_std_[ch];
          }
  return upload(lat);
}

std::vector<uint8_t> Flux2VAE::decode(const float* lat, int h, int w) {
  if (!loaded_) FAIL("FLUX.2 VAE not loaded");
  if (flux1_) FAIL("%s is a FLUX.1 VAE (no batch-norm statistics); MOSS-Image needs the FLUX.2 VAE", path_.c_str());
  const int C4 = 4 * zc_;
  FMap x;
  x.H = 2 * h; x.W = 2 * w; x.C = zc_; x.Cp = pad32(zc_);
  {
    auto l = download<float>(lat, (size_t)h * w * C4);
    std::vector<uint16_t> b((size_t)x.px() * x.Cp, 0);
    for (int y = 0; y < h; y++)
      for (int xx = 0; xx < w; xx++)
        for (int ch = 0; ch < C4; ch++) {
          const int c = ch / 4, dy = (ch / 2) % 2, dx = ch % 2;
          const float v = l[((size_t)y * w + xx) * C4 + ch] * bn_std_[ch] + bn_mean_[ch];
          b[((size_t)(2 * y + dy) * x.W + (2 * xx + dx)) * x.Cp + c] = f2bf(v);
        }
    x.buf = DBuf(b.size() * 2);
    h2d(x.p(), b.data(), b.size() * 2);
  }
  const int W = 16 * w, Cp = d_out.cout_p;
  std::vector<uint8_t> img((size_t)h * w * 256 * 4);
  RowsOut out(W, Cp, [&](const uint16_t* o, int r0, int n) {
    uint8_t* q = img.data() + (size_t)r0 * W * 4;
    for (int64_t i = 0; i < (int64_t)n * W; i++) {
      for (int c = 0; c < 3; c++) {
        float v = bf2f(o[i * Cp + c]);
        v = fminf(1.f, fmaxf(-1.f, v));
        q[i * 4 + c] = (uint8_t)lrintf((v + 1.f) * 127.5f);
      }
      q[i * 4 + 3] = 255;
    }
  });
  {
    const int lh = x.H, lw = x.W, band = dec_band(lh, lw);
    const ScratchArena room(dec_bytes(lh, lw, band, false));
    dec_run(std::move(x), band, [&](const bf16_t* p, int r0, int n) { out.push(p, r0, n); }, nullptr);
  }
  out.finish();
  return img;
}

}  // namespace korat
