#include "models/ace_flash_decoder.h"
#include <cmath>
#include <cstdlib>
#include "arch/spec2d.h"
#include "core/parallel.h"
#include "runtime/datapath/shape.h"
#include "runtime/ops.h"
#include "runtime/spec2d.h"

namespace korat {

namespace {
constexpr int Z = 128, WIDE = 8192, BINS = 8, CH = 1024, HOP = 480, N = kern::kSpecN;
constexpr int kStrides[7][2] = {{2, 2}, {2, 2}, {1, 2}, {1, 2}, {1, 4}, {1, 2}, {1, 2}};

std::string front(const SafeTensors& st) {
  for (const char* p : {"", "vae."})
    if (st.has(std::string(p) + "bottleneck_block.conv2.weight") && (st.has(std::string(p) + "decoder_stream.6.transposed_conv.weight") || st.has(std::string(p) + "decoder_stream.6.upsample.weight"))) return *p ? p : "./";
  return "";
}
std::vector<float> snake_of(const SafeTensors& st, const std::string& n) {
  std::vector<float> a = st.to_f32(n + ".alpha");
  const std::vector<float> b = st.to_f32(n + ".inverse_beta");
  a.insert(a.end(), b.begin(), b.end());
  return a;
}
}  // namespace

bool AceFlashDecoder::is(const SafeTensors& st) { return !front(st).empty(); }

size_t AceFlashDecoder::weight_bytes(const std::string& path) const {
  const SafeTensors st(path);
  std::string p = front(st);
  if (p == "./") p.clear();
  size_t n = 0;
  for (auto& [name, t] : st.all())
    if (name.compare(0, p.size(), p) == 0 && (!p.empty() || name.compare(0, 6, "model.") != 0)) n += (size_t)t.numel() * (name.find("bottleneck_block.conv1") != std::string::npos || name.find("bottleneck_block.shortcut") != std::string::npos ? 4 : 2);
  return n + n / 2;  // (the transposed convolutions' places have a tap of zeros less or more)
}

AceFlashDecoder::Layer AceFlashDecoder::layer(const Get& w, const std::vector<float>& b, int cout, int cin, int kh, int kw, int pt, int pl, int bins) {
  Layer L;
  L.cout = (cout + 15) / 16 * 16; L.cin = cin; L.kh = kh; L.kw = kw; L.pt = pt; L.pl = pl;
  std::vector<float> bb(b);
  bb.resize(L.cout, 0.f);
  L.b = upload(bb, false);
  if (sched::spec_wino(bins, cin, L.cout, kh, kw))
    if (const std::vector<uint16_t> t = kern::spec_wino_pack(L.cout, kh, kw, cin, [&](int o, int y, int x, int i) { return o < cout ? w(o, y, x, i) : 0.f; }); !t.empty()) { L.wt = upload(t, false); sync(); return L; }
  const size_t row = (size_t)kh * kw * cin;
  std::vector<uint16_t> h((size_t)L.cout * row, 0);
  parallel_ranges(cout, 8, [&](int64_t a, int64_t e) {
    for (int64_t o = a; o < e; o++)
      for (int y = 0; y < kh; y++)
        for (int x = 0; x < kw; x++)
          for (int i = 0; i < cin; i++) h[(size_t)o * row + ((size_t)y * kw + x) * cin + i] = f2half(w((int)o, y, x, i));
  });
  const DBuf r = upload(h, false);
  L.w = DBuf((size_t)kern::lay_bytes(kern::Layout::Frag, L.cout, (int64_t)row * 2), false);
  L.w.zero();
  datapath::shape_device(L.w.get(), kern::Layout::Frag, r.get(), L.cout, row * 2, nullptr, st_main());
  sync();
  return L;
}

AceFlashDecoder::Block AceFlashDecoder::block(const SafeTensors& st, const std::string& name, int sy, int sx) {
  Block B;
  B.sy = sy; B.sx = sx;
  {
    const std::vector<float> s = snake_of(st, name + "act");
    B.bins = (int)s.size() / 2;
    B.snake = upload(s, false);
    sync();
  }
  const bool phases = st.has(name + "upsample.weight");
  const std::vector<float> c = st.to_f32(name + "conv1.weight"), p = st.to_f32(name + "projection.weight");
  std::vector<float> t = st.to_f32(name + (phases ? "upsample.weight" : "transposed_conv.weight"));
  const std::vector<int64_t>&cs = st.info(name + "conv1.weight").shape, &ts = st.info(name + (phases ? "upsample.weight" : "transposed_conv.weight")).shape;
  if (cs.size() != 4 || ts.size() != 4) FAIL("%s: no 2-D convolutions", name.c_str());
  const bool torch = cs[2] == 3 && cs[1] != 3;   // [out][in][h][w] (transposed: [in][out][h][w]); the makers' file has the inputs last in both
  const int co = B.cout = (int)cs[0], ci = B.cin = (int)(torch ? cs[1] : cs[3]);
  const int kh = std::max(3, 2 * sy), kw = std::max(3, 2 * sx), ph = (kh - sy) / 2, pw = (kw - sx) / 2;
  if (phases) {  // row (slot of the bin) + sx ((slot of the frame) + sy out), its taps -> [out][kh][kw][in]
    struct Phase { int slot; std::vector<int> taps; };
    auto split = [](int s) {
      if (s == 1) return std::vector<Phase>{{0, {2, 1, 0}}};
      std::vector<Phase> v;
      for (int k = 0, pad = s / 2; k < s; k++) v.push_back({(k + pad) % s, k < pad ? std::vector<int>{k + pad + s, k + pad} : std::vector<int>{k + pad, k + pad - s}});
      return v;
    };
    const std::vector<Phase> py = split(sy), px = split(sx);
    const size_t T = py[0].taps.size(), F = px[0].taps.size();
    if (t.size() != (size_t)co * sy * sx * co * T * F) FAIL("%s: unexpected shapes", name.c_str());
    std::vector<float> w((size_t)co * kh * kw * co, 0.f);
    for (int o = 0; o < co; o++)
      for (const Phase& a : py)
        for (const Phase& b : px)
          for (size_t y = 0; y < T; y++)
            for (size_t x = 0; x < F; x++)
              for (int i = 0; i < co; i++)
                w[(((size_t)o * kh + a.taps[y]) * kw + b.taps[x]) * co + i] = t[((((size_t)b.slot + sx * (a.slot + sy * (size_t)o)) * co + i) * T + y) * F + x];
    t = std::move(w);
  }
  if (c.size() != (size_t)co * ci * 9 || t.size() != (size_t)co * co * kh * kw || p.size() != (size_t)co * ci) FAIL("%s: unexpected shapes", name.c_str());
  B.conv = layer([&](int o, int y, int x, int i) { return torch ? c[(((size_t)o * ci + i) * 3 + y) * 3 + x] : c[(((size_t)o * 3 + y) * 3 + x) * ci + i]; }, st.to_f32(name + "conv1.bias"), co, ci, 3, 3, 1, 1, B.bins);
  B.proj = layer([&](int o, int, int, int i) { return p[(size_t)o * ci + i]; }, st.has(name + "projection.bias") ? st.to_f32(name + "projection.bias") : std::vector<float>(co, 0.f), co, ci, 1, 1, 0, 0);
  const std::vector<float> tb = st.to_f32(name + "transposed_conv.bias");
  // output s i + place reads the inputs i + d whose tap k = place + pad - s d there is
  auto reach = [](int s, int k, int pad, int place, int& lo, int& hi) {
    lo = 99; hi = -99;
    for (int d = -4; d <= 4; d++) if (const int q = place + pad - s * d; q >= 0 && q < k) lo = std::min(lo, d), hi = std::max(hi, d);
  };
  for (int oy = 0; oy < sy; oy++)
    for (int ox = 0; ox < sx; ox++) {
      int y0, y1, x0, x1;
      reach(sy, kh, ph, oy, y0, y1);
      reach(sx, kw, pw, ox, x0, x1);
      B.up.push_back(layer([&, y0 = y0, x0 = x0](int o, int y, int x, int i) {
        const int a = oy + ph - sy * (y0 + y), b = ox + pw - sx * (x0 + x);
        return torch && !phases ? t[(((size_t)i * co + o) * kh + a) * kw + b] : t[(((size_t)o * kh + a) * kw + b) * co + i];
      }, tb, co, co, y1 - y0 + 1, x1 - x0 + 1, -y0, -x0, B.bins));
    }
  return B;
}

void AceFlashDecoder::load(const std::string& path) {
  if (loaded() && path == path_) return;
  unload();
  Timer t;
  const SafeTensors st(path);
  std::string P = front(st);
  if (P.empty()) FAIL("%s does not look like the decoder of ACE-Music V1 Flash", path.c_str());
  if (P == "./") P.clear();
  const std::string b = P + "bottleneck_block.";
  std::vector<float> w1 = st.to_f32(b + "conv1.weight"), w2 = st.to_f32(b + "conv2.weight"), ws = st.to_f32(b + "shortcut.weight"), b2 = st.to_f32(b + "conv2.bias"), bs = st.to_f32(b + "shortcut.bias");
  if (w1.size() != (size_t)WIDE * Z || w2.size() != (size_t)WIDE * WIDE || ws.size() != w1.size()) FAIL("%s: unexpected first layers", path.c_str());
  // output 8 c + f of the second layer is channel c of bin f: in the order of the image [T][8][1024]
  auto order = [&](const std::vector<float>& w, size_t k) {
    std::vector<float> o(w.size());
    parallel_ranges(WIDE, 64, [&](int64_t a, int64_t e) {
      for (int64_t n = a; n < e; n++) std::copy_n(&w[(size_t)((n % CH) * BINS + n / CH) * k], k, &o[(size_t)n * k]);
    });
    return o;
  };
  w1_ = upload(w1, false);
  b1_ = upload(st.to_f32(b + "conv1.bias"), false);
  {
    const std::vector<float> o = order(w2, WIDE);
    std::vector<uint16_t> h(o.size());
    parallel_ranges((int64_t)o.size(), 1 << 16, [&](int64_t a, int64_t e) { for (int64_t i = a; i < e; i++) h[(size_t)i] = f2half(o[(size_t)i]); });
    w2_ = linear_of_rows(h.data(), true, WIDE, WIDE, WConv{WT::F16});
  }
  sync();
  for (size_t i = 0; i < bs.size(); i++) bs[i] += b2[i];
  ws_ = upload(order(ws, Z), false);
  bs_ = upload(order(bs, 1), false);
  a1_ = upload(snake_of(st, b + "act"), false);
  a2_ = upload(snake_of(st, b + "act2"), false);
  blocks_.push_back(block(st, P + "pre_split_block.", 1, 1));
  snakes_.push_back(snake_of(st, P + "pre_split_block.act"));
  {
    const std::vector<float> s = snake_of(st, P + "pre_split_block.act");
    std::vector<float> all(2 * WIDE);
    for (int n = 0; n < WIDE; n++) all[n] = s[n / CH], all[WIDE + n] = s[BINS + n / CH];
    a3_ = upload(all, false);
  }
  for (int i = 0; i < 7; i++) blocks_.push_back(block(st, P + strf("decoder_stream.%d.", i), kStrides[i][0], kStrides[i][1])), snakes_.push_back(snake_of(st, P + strf("decoder_stream.%d.act", i)));
  for (size_t i = 0; i < blocks_.size(); i++) {
    Block& B = blocks_[i];
    if (i + 1 == blocks_.size()) break;
    const Block& C = blocks_[i + 1];
    if (B.bins * B.sx != C.bins || B.cout != (i ? 1 : 2) * C.cin) FAIL("%s: blocks %zu and %zu do not fit", path.c_str(), i, i + 1);
    B.next = DBuf(C.snake.size(), false);
    HIP_CHECK(hipMemcpyAsync(B.next.get(), C.snake.get(), C.snake.size(), hipMemcpyDeviceToDevice, st_main()));
  }
  {
    const std::vector<float> w = st.to_f32(P + "output_conv.weight");
    const std::vector<int64_t>& s = st.info(P + "output_conv.weight").shape;
    const bool torch = s.at(1) != 7;
    const int ci = (int)(torch ? s[1] : s.at(3));
    if (s[0] != 2 || w.size() != (size_t)2 * 49 * ci) FAIL("%s: unexpected last layer", path.c_str());
    // (over time alone, what tap x adds to channel o as output 2 x + o: kern::SpecFold sums them. Two channels in one step would be 16 of the product's, seven times the work)
    out_ = layer([&](int n, int y, int, int i) { const int o = n % 2, x = n / 2; return torch ? w[(((size_t)o * ci + i) * 7 + y) * 7 + x] : w[(((size_t)o * 7 + y) * 7 + x) * ci + i]; }, {}, 14, ci, 7, 1, 3, 0);
    out_b_ = st.to_f32(P + "output_conv.bias");
  }
  hann_.resize(N);
  std::vector<float> tw(2 * N), win(N);
  for (int k = 0; k < N; k++) {
    tw[2 * k] = (float)std::cos(2 * M_PI * k / N);
    tw[2 * k + 1] = (float)std::sin(2 * M_PI * k / N);
    hann_[k] = (float)(0.5 - 0.5 * std::cos(2 * M_PI * k / N));
    win[k] = hann_[k] / (float)N;
  }
  tw_ = upload(tw, false);
  win_ = upload(win, false);
  sync();
  bytes_ = w1_.size() + w2_.bytes() + ws_.size() + out_.w.size();
  for (const Block& B : blocks_) {
    bytes_ += B.proj.w.size() + B.conv.w.size() + B.conv.wt.size();
    for (const Layer& l : B.up) bytes_ += l.w.size() + l.wt.size();
  }
  path_ = path;
  LOGI("ACE-Music V1 Flash decoder loaded from %s: fp16, %.2f GiB on GPU, %.0f ms", path.c_str(), bytes_ / 1073741824.0, t.ms());
}

void AceFlashDecoder::unload() {
  blocks_.clear();
  w2_ = Linear();
  snakes_.clear();
  out_ = Layer();
  for (DBuf* b : {&a1_, &w1_, &b1_, &a2_, &ws_, &bs_, &a3_, &tw_, &win_, &inv_}) *b = DBuf();
  inv_n_ = 0;
  bytes_ = 0;
  path_.clear();
}

// (the last block: its input twice, its shortcut, what its convolution gives, its output)
size_t AceFlashDecoder::work_bytes(int frames) { return (size_t)std::min(frames, kChunk) * 4 * 1024 * 2 * (2 * 256 + 2 * 128 + 2 * 128) + ((size_t)256 << 20); }

void AceFlashDecoder::run(const Block& B, DBuf& act, DBuf& raw, int& T, const DBuf* both, int half, int W) {
  hipStream_t st = st_main();
  const uint16_t *const xa = both ? both[0].as<uint16_t>() + half * B.cin : act.as<uint16_t>(), *const xr = both ? both[1].as<uint16_t>() + half * B.cin : raw.as<uint16_t>();
  const int F = W ? W : B.bins, To = T * B.sy, Fo = F * B.sx;
  // (a snake's numbers by bin for a picture of fewer bins)
  const size_t at = (size_t)(&B - blocks_.data());
  auto narrow = [&](const DBuf& full, size_t block, int n) {
    if (!full || n == (int)(full.size() / 8)) return DBuf();
    const std::vector<float>& s = snakes_[block];
    std::vector<float> v(s.begin(), s.begin() + n);
    v.insert(v.end(), s.begin() + (ptrdiff_t)(s.size() / 2), s.begin() + (ptrdiff_t)(s.size() / 2) + n);
    return upload(v);
  };
  const DBuf own = narrow(B.snake, at, F), behind = narrow(B.next, at + 1, Fo);
  kern::SpecConv c;
  c.H = T; c.W = F; c.ldc = both ? 2 * B.cin : B.cin;
  auto use = [&](const Layer& l) { c.wf = l.w.get(); c.wt = l.wt ? l.wt.as<uint16_t>() : nullptr; c.bias = l.b.as<float>(); c.Cin = l.cin; c.Cout = l.cout; c.kh = l.kh; c.kw = l.kw; c.pad_t = l.pt; c.pad_l = l.pl; };
  const size_t grid = (size_t)T * F * B.cout * 2, large = (size_t)To * Fo * B.cout * 2;
  DBuf cut(grid), mid(grid);
  use(B.proj);
  c.in = xr; c.raw = cut.as<uint16_t>();
  rt::spec_conv(c, st);
  use(B.conv);
  c.in = xa; c.raw = nullptr; c.y = mid.as<uint16_t>(); c.snake = (own ? own : B.snake).as<float>();
  rt::spec_conv(c, st);
  act = DBuf();
  raw = DBuf();
  DBuf r(large), a(B.next ? large : 0);
  c.in = mid.as<uint16_t>(); c.ldc = B.cout; c.resid = cut.as<uint16_t>(); c.snake = (behind ? behind : B.next).as<float>(); c.sy = B.sy; c.sx = B.sx;
  c.raw = r.as<uint16_t>(); c.y = a ? a.as<uint16_t>() : nullptr;
  for (int k = 0; k < (int)B.up.size(); k++) {
    use(B.up[k]);
    c.oy = k / B.sx; c.ox = k % B.sx;
    rt::spec_conv(c, st);
  }
  act = std::move(a);
  raw = std::move(r);
  T = To;
}

void AceFlashDecoder::first(const float* z, int frames, DBuf (&to)[2]) {
  if (!loaded()) FAIL("Flash: decoder not loaded");
  hipStream_t st = st_main();
  const int M = frames;
  {
    const DBuf x = upload(std::vector<float>(z, z + (size_t)M * Z));
    DBuf h((size_t)M * Z * 4), g((size_t)M * WIDE * 4), o((size_t)M * WIDE * 4);
    kern::SnakeRows s;
    s.x = x.as<float>(); s.ab = a1_.as<float>(); s.y = h.get(); s.M = M; s.N = Z;
    kern::snake_rows(s, st);
    kern::gemm_f32(h.as<float>(), Z, w1_.as<float>(), Z, b1_.as<float>(), g.as<float>(), WIDE, M, WIDE, Z, false, st);
    DBuf g2((size_t)M * WIDE * 2);
    s.x = g.as<float>(); s.ab = a2_.as<float>(); s.y = g2.get(); s.N = WIDE; s.half = 1;
    kern::snake_rows(s, st);
    QAct qa;
    qa.x = g2.get(); qa.ld = WIDE; qa.xt = WT::F16; qa.M = M; qa.K = WIDE;
    kern::GemmOut go;
    go.out = o.get(); go.ldo = WIDE; go.mode = kern::OutMode::StoreF32;
    linear(w2_, qa, go);
    kern::gemm_f32(x.as<float>(), Z, ws_.as<float>(), Z, bs_.as<float>(), g.as<float>(), WIDE, M, WIDE, Z, false, st);
    to[0] = DBuf((size_t)M * WIDE * 2);
    to[1] = DBuf((size_t)M * WIDE * 2);
    s.x = o.as<float>(); s.x2 = g.as<float>(); s.ab = a3_.as<float>(); s.raw = to[1].get(); s.y = to[0].get(); s.half = 1;
    kern::snake_rows(s, st);
  }
}

// the real and imaginary parts of W bins of T columns [T][W][2] fp16
DBuf AceFlashDecoder::last(const DBuf& x, int T, int W) const {
  DBuf p((size_t)T * W * out_.cout * 2), y((size_t)T * W * 4);
  kern::SpecConv c;
  c.in = x.as<uint16_t>(); c.H = T; c.W = W; c.Cin = c.ldc = out_.cin; c.wf = out_.w.get(); c.bias = out_.b.as<float>(); c.Cout = out_.cout; c.kh = out_.kh; c.kw = 1; c.pad_t = out_.pt;
  c.raw = p.as<uint16_t>();
  rt::spec_conv(c, st_main());
  kern::SpecFold f;
  f.p = p.as<uint16_t>(); f.y = y.as<uint16_t>(); f.b0 = out_b_.at(0); f.b1 = out_b_.at(1); f.H = T; f.W = W;
  kern::spec_fold(f, st_main());
  return y;
}

std::vector<float> AceFlashDecoder::low(const float* z, int frames) {
  static constexpr int kBins[7] = {8, 12, 12, 12, 12, 16, 24}, kLast = 32;
  hipStream_t st = st_main();
  int T = frames;
  DBuf in[2];
  first(z, frames, in);
  run(blocks_[0], in[0], in[1], T);
  const int F = 4 * frames, n = frames * kFlashSamples;
  std::vector<double> mid((size_t)F * kLast * 2, 0.0);
  for (int s = 0; s < 2; s++) {
    DBuf a, r;
    int t = T, w = 0;
    for (int i = 0; i < 7; i++) {
      if (i) {  // the lowest bins of what the block before gave
        const int W = kBins[i], C = blocks_[i + 1].cin;
        std::vector<int> at((size_t)t * W);
        for (int y = 0; y < t; y++) for (int x = 0; x < W; x++) at[(size_t)y * W + x] = y * w + x;
        const DBuf idx = upload(at);
        for (DBuf* b : {&a, &r}) {
          DBuf c((size_t)t * W * C * 2);
          kern::gather_rows(b->get(), c.get(), idx.as<int>(), t * W, (int64_t)C * 2, st);
          sync();
          *b = std::move(c);
        }
      }
      run(blocks_[i + 1], a, r, t, i ? nullptr : in, i ? 0 : s, kBins[i]);
      w = kBins[i] * blocks_[i + 1].sx;
    }
    const std::vector<uint16_t> h = download<uint16_t>(last(r, t, w).get(), (size_t)t * w * 2);
    for (int y = 0; y < F; y++) for (int k = 0; k < kLast; k++) for (int q = 0; q < 2; q++) mid[((size_t)y * kLast + k) * 2 + q] += .5 * half2f(h[((size_t)y * w + k) * 2 + q]);
  }
  std::vector<double> y(n, 0.0), e(n, 0.0), co(N), si(N);
  for (int k = 0; k < N; k++) co[k] = flash_turn(k, N).c, si[k] = flash_turn(k, N).s;
  for (int f = 0; f <= F; f++)
    for (int j = 0; j < N; j++) {
      const int at = f * HOP - N / 2 + j;
      if (at < 0 || at >= n) continue;
      if (f == F) {  // (one more frame of zeros counts among the windows here, unlike in chunk())
        e[at] += (double)hann_[j] * hann_[j];
        continue;
      }
      const double* const v = &mid[(size_t)f * kLast * 2];
      double x = v[0];
      for (int k = 1; k < kLast; k++) x += 2 * (v[2 * k] * co[k * j % N] - v[2 * k + 1] * si[k * j % N]);
      y[at] += x / N * hann_[j];
      e[at] += (double)hann_[j] * hann_[j];
    }
  std::vector<float> out(n);
  for (int i = 0; i < n; i++) out[i] = (float)(y[i] / e[i]);
  return out;
}

std::vector<float> AceFlashDecoder::chunk(const float* z, int frames) {
  hipStream_t st = st_main();
  const int M = frames;
  int T = frames;
  DBuf in[2];
  first(z, frames, in);
  run(blocks_[0], in[0], in[1], T);
  DBuf side[2];
  for (int s = 0; s < 2; s++) {
    DBuf a, r;
    int t = T;
    run(blocks_[1], a, r, t, in, s);  // (both sides lie next to each other in the first block's image)
    if (s) in[0] = DBuf(), in[1] = DBuf();
    for (size_t i = 2; i < blocks_.size(); i++) run(blocks_[i], a, r, t);
    side[s] = last(r, t, 2048);
  }
  const int F = 4 * M, n = M * kFlashSamples;
  if (inv_n_ != n) {
    std::vector<double> e(n, 0.0);
    for (int f = 0; f < F; f++)
      for (int j = 0; j < N; j++)
        if (const int at = f * HOP - N / 2 + j; at >= 0 && at < n) e[at] += (double)hann_[j] * hann_[j];
    std::vector<float> v(n);
    for (int i = 0; i < n; i++) v[i] = (float)(1.0 / e[i]);
    inv_ = upload(v, false);
    inv_n_ = n;
  }
  DBuf y((size_t)F * N * 8), out((size_t)n * 8);
  kern::SpecIfft f;
  f.l = side[0].as<uint16_t>(); f.r = side[1].as<uint16_t>(); f.ldc = 2; f.tw = tw_.as<float>(); f.win = win_.as<float>(); f.y = y.as<float>(); f.T = F;
  kern::spec_ifft(f, st);
  kern::OverlapAdd o;
  o.y = y.as<float>(); o.inv = inv_.as<float>(); o.out = out.as<float>(); o.T = F; o.hop = HOP; o.N = n;
  kern::overlap_add(o, st);
  return download<float>(out.get(), (size_t)n * 2);
}

void AceFlashDecoder::pieces(const float* z, int frames, int64_t from, const std::function<bool(const std::vector<float>&)>& piece) {
  const int last = std::max(0, frames - kChunk);
  int64_t at = from;
  for (int s = 0;; s = std::min(s + kChunk - kShared, last)) {
    const int e = std::min(frames, s + kChunk);
    const int64_t end = (int64_t)(s == last ? e : e - kShared / 2) * kFlashSamples;   // what this chunk may say for good
    if (end > at) {
      const std::vector<float> y = chunk(z + (size_t)s * Z, e - s);
      const int64_t o = (int64_t)s * kFlashSamples;
      if (!piece(std::vector<float>(y.begin() + (at - o) * 2, y.begin() + (end - o) * 2))) return;
      at = end;
    }
    if (s == last) return;
  }
}

}  // namespace korat
