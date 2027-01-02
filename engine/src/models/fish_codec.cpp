// Fish Audio's codec, see fish_codec.h.
#include "models/fish_codec.h"
#include <algorithm>
#include <cmath>
#include "runtime/ops.h"

namespace korat {

namespace {
using Mat = RvqTable::Mat;
constexpr int kWindow = 128, kLayers = 8, kPiece = 64;
DBuf floats(int64_t n) { return DBuf((size_t)n * 4); }
Conv1dLayer linear(const SafeTensors& st, const std::string& p) {
  const auto& s = st.info(p + ".weight").shape;
  return make_linear1d(st.to_f32(p + ".weight"), st.has(p + ".bias") ? st.to_f32(p + ".bias") : std::vector<float>(), (int)s[0], (int)s[1]);
}
Mat one_tap(const SafeTensors& st, const std::string& p) {  // a weight-normed convolution of one tap
  std::vector<int64_t> sh;
  Mat m;
  m.w = weight_normed(st, p, sh);
  if (sh.size() == 3 && sh[0] == 1 && m.w.size() == (size_t)sh[1] * sh[2]) sh.erase(sh.begin());  // (a file that has it as a matrix: weight_normed fills up dimensions in front)
  m.n = (int)sh[0]; m.k = (int)sh[1];
  if (m.w.size() != (size_t)m.n * m.k) FAIL("%s: a convolution of one tap expected", p.c_str());
  m.b = st.to_f32(p + ".bias");
  return m;
}
DBuf vec(const SafeTensors& st, const std::string& n) { return upload_vec1d(st.to_f32(n)); }
void rms(const DBuf& x, int C, int T, const DBuf& w, DBuf& y) {
  kern::DwNorm1d d;
  d.x = x.as<float>(); d.T = T; d.C = C; d.taps = 1; d.pad = 0; d.nw = w.as<float>(); d.eps = 1e-5f; d.rms = true; d.y = y.as<float>();
  kern::dw_norm1d(d, st_main());
}
void stage(const std::function<void(const char*, const float*, int, int)>& tap, const char* n, const DBuf& v, int C, int L) {
  if (tap) tap(n, download<float>(v.as<float>(), (size_t)C * L).data(), C, L);
}
CausalSeq1d::Cfg seq_cfg(const SafeTensors& st, const std::string& p, int window) {
  CausalSeq1d::Cfg c;
  c.D = (int)st.info(p + "norm.weight").shape[0];
  c.H = c.D / c.d;
  c.window = window;
  c.turn16 = true;
  return c;
}
}  // namespace

bool FishCodec::is_codec(const SafeTensors& st, const std::string& p) {
  const std::string s = p + "quantizer.semantic_quantizer.quantizers.0.";
  return (st.has(s + "codebook.weight") || st.has(s + "table")) && st.has(p + "quantizer.post_module.norm.weight") && st.has(p + "decoder.model.0.conv.bias");
}
std::string FishCodec::prefix(SafeTensors& st) {
  for (const char* p : {"", "codec_weights/"})
    if (is_codec(st, p)) return p;
  if (other_names(st)) return "";
  FAIL("%s is not Fish Audio's codec (codec.pth)", st.path().c_str());
}
bool FishCodec::has_encoder(const SafeTensors& st, const std::string& p) { return st.has(p + "encoder.block.0.conv.bias") && st.has(p + "quantizer.pre_module.norm.weight"); }

FishCodec::Next FishCodec::load_next(const SafeTensors& st, const std::string& p, int C) const {
  Next n;
  int k = 0;
  n.dw = load_depthwise1d(st, p + "dwconv.conv", C, k);
  if (k != 7) FAIL("%s: a depthwise convolution of %d taps", p.c_str(), k);
  n.dwb = vec(st, p + "dwconv.conv.bias"); n.nw = vec(st, p + "norm.weight"); n.nb = vec(st, p + "norm.bias"); n.g = vec(st, p + "gamma");
  n.l1 = linear(st, p + "pwconv1"); n.l2 = linear(st, p + "pwconv2");
  return n;
}

DBuf FishCodec::next(const Next& n, const DBuf& x, int C, int T) const {
  DBuf y = floats((int64_t)C * T), dn = floats((int64_t)C * T), m = floats((int64_t)n.l1.cout * T);
  kern::ConvNeXt1d k;
  k.dw.x = x.as<float>(); k.dw.T = T; k.dw.C = C; k.dw.w = n.dw.as<float>(); k.dw.b = n.dwb.as<float>(); k.dw.taps = 7; k.dw.pad = 6;
  k.dw.nw = n.nw.as<float>(); k.dw.nb = n.nb.as<float>(); k.dw.eps = 1e-6f;
  set_linears(k, n.l1, n.l2);
  k.gamma = n.g.as<float>(); k.y = y.as<float>(); k.h = dn.as<float>(); k.m = m.as<float>();
  kern::convnext1d(k, st_main());
  return y;
}

void FishCodec::load_decoder(const SafeTensors& st, const std::string& p) {
  if (!is_codec(st, p)) FAIL("%s is not Fish Audio's codec", st.path().c_str());
  Timer t;
  const std::string q = p + "quantizer.", sem = q + "semantic_quantizer.quantizers.0.";
  // (a file may have the entries multiplied out: "table")
  auto entries = [&](const std::string& b) { return st.to_f32(b + (st.has(b + "table") ? "table" : "codebook.weight")); };
  auto after = [&](const std::string& b) { return st.has(b + "table") ? Mat{} : one_tap(st, b + "out_proj"); };
  first_.build({entries(sem)}, 4096, {after(sem)}, Mat{});
  std::vector<std::vector<float>> books;
  std::vector<Mat> out;
  for (int i = 0; i + 1 < kBooks; i++) {
    const std::string b = q + strf("quantizer.quantizers.%d.", i);
    books.push_back(entries(b));
    out.push_back(after(b));
  }
  rest_.build(books, 1024, out, Mat{});
  post_.load(st, q + "post_module.", seq_cfg(st, q + "post_module.", kWindow));
  post_norm_ = vec(st, q + "post_module.norm.weight");
  bytes_ = first_.table.size() + rest_.table.size() + post_.bytes();
  for (int i = 0; st.has(q + strf("upsample.%d.0.conv.weight", i)); i++) {
    const std::string u = q + strf("upsample.%d.", i);
    const auto& sh = st.info(u + "0.conv.weight").shape;
    up_.push_back(load_tconv1d(st, u + "0.conv", (int)sh[2], 0, 0, true));
    up_next_.push_back(load_next(st, u + "1.", (int)sh[1]));
    bytes_ += up_.back().bytes() + next_bytes(up_next_.back());
  }
  dac_.load(st, p + "decoder.", true);
  bytes_ += dac_.bytes();
  int hop = dac_.hop();
  for (auto& u : up_) hop *= u.up;
  if (hop != kHop || first_.D != dac_.in_channels() || rest_.D != first_.D) FAIL("%s: a codec of %d samples a frame", st.path().c_str(), hop);
  sync();
  LOGI("Fish Audio's codec from %s: %.0f MB, %.0f ms", st.path().c_str(), bytes_ / 1048576.0, t.ms());
}

size_t FishCodec::work(int n) const { return dac_.range_bytes((int64_t)n * kHop) + (64ull << 20); }

std::vector<float> FishCodec::frames(const int* codes, int T, int a, int b) const {
  if (!loaded()) FAIL("Fish Audio's codec is not loaded");
  if (a < 0 || b <= a || b > T) FAIL("frames %d to %d of %d", a, b, T);
  // backwards: what each stage has to make of the whole sound of b frames
  const int nu = (int)up_.size(), C = first_.D;
  int rate = 1;
  for (auto& u : up_) rate *= u.up;
  std::vector<Span1d> made(nu);  // a doubling's values, those its ConvNeXt block reads before them included
  std::vector<int64_t> len(nu);
  for (int i = 0, l = b; i < nu; i++) len[i] = l = l * up_[i].up;
  Span1d want = dac_.input(b * rate, (int64_t)a * kHop, (int64_t)b * kHop);
  for (int i = nu; i-- > 0;) {
    made[i] = {std::max<int64_t>(0, want.a - 6), len[i]};
    want = reads(up_[i], made[i], i ? len[i - 1] : b);
  }
  const int from = (int)std::max<int64_t>(0, want.a - (int64_t)kLayers * (kWindow - 1)), n = b - from;
  std::vector<int> c0(n), c1((size_t)n * (kBooks - 1));
  for (int f = 0; f < n; f++) {
    const int* const c = codes + (size_t)(from + f) * kBooks;
    for (int k = 0; k < kBooks; k++)
      if (c[k] < 0) FAIL("audio code %d", c[k]);
    c0[f] = std::min(c[0], 4095);
    for (int k = 1; k < kBooks; k++) c1[(size_t)f * (kBooks - 1) + k - 1] = std::min(c[k], 1023);
  }
  hipStream_t st = st_main();
  const DBuf d0 = upload(c0), d1 = upload(c1);
  DBuf z = first_.sum(d0.as<int>(), n, true);
  {
    const DBuf r = rest_.sum(d1.as<int>(), n, true);
    kern::axpby(r.as<float>(), 1.f, z.as<float>(), 1.f, (int64_t)C * n, st);
  }
  stage(tap, "sum", z, C, n);
  post_.run(z, n, from);
  DBuf x = floats((int64_t)C * n);
  rms(z, C, n, post_norm_, x);
  stage(tap, "transformer", x, C, n);
  z = DBuf();
  Span1d have = {from, b};
  for (int i = 0; i < nu; i++) {
    const int N = (int)made[i].n();
    DBuf y = floats((int64_t)C * N);
    kern::Conv1dStep s = piece(up_[i], x.as<float>(), have, made[i]);
    s.y = y.as<float>();
    run_conv1d(s);
    x = next(up_next_[i], y, C, N);
    have = made[i];
  }
  stage(tap, "upsampled", x, C, (int)have.n());
  const DBuf w = dac_.decode_range(x.as<float>(), (int)have.n(), (int64_t)a * kHop - have.a * dac_.hop(), (int64_t)b * kHop - have.a * dac_.hop(), true);
  return download<float>(w.as<float>(), (size_t)(b - a) * kHop);
}

std::vector<float> FishCodec::decode(const std::vector<int>& codes) const {
  const int T = (int)(codes.size() / kBooks);
  std::vector<float> out;
  out.reserve((size_t)T * kHop);
  for (int a = 0; a < T; a += kPiece) {
    const std::vector<float> s = frames(codes.data(), T, a, std::min(T, a + kPiece));
    out.insert(out.end(), s.begin(), s.end());
  }
  return out;
}

// ---------------- sound -> codes ----------------
void FishCodec::unload_encoder() {
  enc_ = DacEncoder1d();
  enc_seq_ = CausalSeq1d(); pre_ = CausalSeq1d();
  enc_norm_ = DBuf(); enc_act_ = DBuf(); pre_norm_ = DBuf();
  enc_out_ = Conv1dLayer(); p1_ = Conv1dLayer(); p2_ = Conv1dLayer();
  down_.clear();
  down_next_.clear();
  sem_ = RvqTable();
  find1_ = RvqSearch(); find9_ = RvqSearch();
  enc_bytes_ = 0;
}

void FishCodec::load_encoder(const SafeTensors& st, const std::string& p) {
  if (!has_encoder(st, p)) FAIL("%s has no encoder: a recording cannot be read with it", st.path().c_str());
  unload_encoder();
  Timer t;
  const std::string e = p + "encoder.", q = p + "quantizer.", tr = e + "block.4.block.5.";
  enc_.load(st, e, true, true);
  enc_seq_.load(st, tr, seq_cfg(st, tr, 512));
  enc_norm_ = vec(st, tr + "norm.weight");
  enc_act_ = load_snake(st, e + "block.5.alpha");
  enc_out_ = load_conv1d(st, e + "block.6.conv", 1, true);
  for (int i = 0; st.has(q + strf("downsample.%d.0.conv.weight", i)); i++) {
    const std::string u = q + strf("downsample.%d.", i);
    const auto& sh = st.info(u + "0.conv.weight").shape;
    down_.push_back(load_sconv1d(st, u + "0.conv", (int)sh[2], 0, 0));
    down_next_.push_back(load_next(st, u + "1.", (int)sh[0]));
  }
  pre_.load(st, q + "pre_module.", seq_cfg(st, q + "pre_module.", kWindow));
  pre_norm_ = vec(st, q + "pre_module.norm.weight");
  const std::string sem = q + "semantic_quantizer.quantizers.0.";
  const bool whole = st.has(sem + "table");
  const Mat i1 = one_tap(st, sem + "in_proj"), o1 = whole ? Mat{} : one_tap(st, sem + "out_proj");
  sem_.build({st.to_f32(sem + (whole ? "table" : "codebook.weight"))}, 4096, {o1}, Mat{});
  find1_.build({st.to_f32(sem + "codebook.weight")}, 4096, {i1}, {o1}, true);
  std::vector<std::vector<float>> books, tables;
  std::vector<Mat> in, out;
  for (int i = 0; i + 1 < kBooks; i++) {
    const std::string b = q + strf("quantizer.quantizers.%d.", i);
    books.push_back(st.to_f32(b + "codebook.weight"));
    in.push_back(one_tap(st, b + "in_proj"));
    if (whole) tables.push_back(st.to_f32(b + "table"));
    else out.push_back(one_tap(st, b + "out_proj"));
  }
  find9_.build(std::move(books), 1024, in, out, true, tables);
  p1_ = make_linear1d(find1_.first().w, find1_.first().b, find1_.first().n, find1_.first().k);
  p2_ = make_linear1d(find9_.first().w, find9_.first().b, find9_.first().n, find9_.first().k);
  sync();
  enc_bytes_ = enc_.bytes() + enc_seq_.bytes() + enc_out_.bytes() + pre_.bytes() + sem_.table.size() + find1_.bytes() + find9_.bytes() + p1_.bytes() + p2_.bytes();
  for (auto& d : down_) enc_bytes_ += d.bytes();
  for (auto& n : down_next_) enc_bytes_ += next_bytes(n);
  LOGI("Fish Audio's codec, encoder: %.0f MB, %.0f ms", enc_bytes_ / 1048576.0, t.ms());
}

std::vector<int> FishCodec::encode(const std::vector<float>& in, int& T) const {
  if (!hears()) FAIL("the encoder of Fish Audio's codec is not loaded");
  if (in.empty()) FAIL("an empty sound");
  hipStream_t st = st_main();
  T = (int)((in.size() + kHop - 1) / kHop);
  std::vector<float> x(in);
  x.resize((size_t)T * kHop, 0.f);
  const int C = enc_.channels();
  constexpr int kEnc = 512;                   // samples a value behind the convolutions
  int L = T * (kHop / kEnc);
  // the convolutions in pieces of some 6 seconds, each put into the whole planes
  DBuf h = floats((int64_t)C * L);
  constexpr int kStep = kPiece * 4 * 2;
  for (int l0 = 0; l0 < L; l0 += kStep) {
    const int l1 = std::min(L, l0 + kStep);
    const Span1d r = enc_.input((int64_t)x.size(), l0, l1);
    const DBuf piece = upload(std::vector<float>(x.begin() + r.a, x.begin() + r.b));
    const DBuf y = enc_.encode_range(piece.as<float>(), 1, (int64_t)x.size(), l0, l1);
    HIP_CHECK(hipMemcpy2DAsync(h.as<float>() + l0, (size_t)L * 4, y.get(), (size_t)(l1 - l0) * 4, (size_t)(l1 - l0) * 4, C, hipMemcpyDeviceToDevice, st));
    sync();
  }
  stage(tap, "convolved", h, C, L);
  enc_seq_.run(h, L);
  DBuf n = floats((int64_t)C * L), s = floats((int64_t)C * L);
  rms(h, C, L, enc_norm_, n);
  kern::snake1d(n.as<float>(), s.as<float>(), 1, C, L, enc_act_.as<float>(), st);
  kern::Conv1dStep c = enc_out_.step(s.as<float>(), 1, L);
  c.y = n.as<float>();
  run_conv1d(c);
  stage(tap, "encoded", n, C, L);
  for (size_t i = 0; i < down_.size(); i++) {
    const int N = L / down_[i].stride;
    DBuf y = floats((int64_t)C * N);
    c = down_[i].step(n.as<float>(), 1, L);
    c.N = N;
    c.y = y.as<float>();
    run_conv1d(c);
    n = next(down_next_[i], y, C, N);
    L = N;
  }
  stage(tap, "halved", n, C, L);
  if (L != T) FAIL("%d frames, not %d", L, T);
  pre_.run(n, T);
  DBuf z = floats((int64_t)C * T);
  rms(n, C, T, pre_norm_, z);
  stage(tap, "before", z, C, T);
  auto find = [&](const Conv1dLayer& p, const RvqSearch& s) {
    DBuf v = floats((int64_t)p.cout * T);
    kern::Conv1dStep a = p.step(z.as<float>(), 1, T);
    a.y = v.as<float>();
    run_conv1d(a);
    return s.search(v.as<float>(), T);
  };
  const std::vector<int> c0 = find(p1_, find1_);
  const DBuf d0 = upload(c0), e = sem_.sum(d0.as<int>(), T, true);
  kern::axpby(e.as<float>(), -1.f, z.as<float>(), 1.f, (int64_t)C * T, st);
  const std::vector<int> c1 = find(p2_, find9_);
  std::vector<int> codes;
  for (int f = 0; f < T; f++) {
    codes.push_back(c0[f]);
    codes.insert(codes.end(), c1.begin() + (size_t)f * (kBooks - 1), c1.begin() + (size_t)(f + 1) * (kBooks - 1));
  }
  return codes;
}

}  // namespace korat
