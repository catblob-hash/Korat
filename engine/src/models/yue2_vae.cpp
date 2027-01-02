#include "models/yue2_vae.h"
#include <algorithm>
#include <cstring>
#include <map>
#include "arch/song.h"
#include "device/path.h"
#include "runtime/ops.h"

namespace korat {

// ---------------- names ----------------
// a tensor of a decoder or an encoder -> diffusers' AutoencoderOobleck, with res_unit4 .. 6 and pre.res_unit1 .. 3 for the units it does not know; "": none of them
static std::string oobleck_name(const std::string& own) {
  static const std::map<std::string, std::string> leaf = {{"parametrizations.weight.original0", "weight_g"}, {"parametrizations.weight.original1", "weight_v"}};
  std::vector<std::string> p;
  std::string s = own;
  for (const char* f : {"vae_weights/", "vae.", "a.gen.vae."})
    if (s.compare(0, strlen(f), f) == 0) { s = s.substr(strlen(f)); if (f[0] == 'a') s = "dec." + s; break; }
  for (auto& [from, to] : leaf)
    if (s.size() > from.size() && s.compare(s.size() - from.size(), from.size(), from) == 0) s = s.substr(0, s.size() - from.size()) + to;
  for (size_t a = 0; a <= s.size();) {
    const size_t e = std::min(s.find('.', a), s.size());
    p.push_back(s.substr(a, e - a));
    a = e + 1;
  }
  if (p.size() < 2) return "";
  const std::string end = p.back();
  p.pop_back();
  static const char* const part[] = {"snake1", "conv1", "snake2", "conv2"};
  auto num = [](const std::string& x) { return x.empty() || x.find_first_not_of("0123456789") != std::string::npos ? -1 : atoi(x.c_str()); };
  auto unit = [](int u) { return strf("res_unit%d.", u + 1); };
  std::string h;
  if (p[0] == "decoder" || p[0] == "encoder") h = p[0];
  else if (p[0] == "dec" || p[0] == "enc") h = p[0] == "dec" ? "decoder" : "encoder";
  if (!h.empty()) p.erase(p.begin());
  const bool dec = h != "encoder";
  if (p.empty()) return "";
  // stable-audio-tools' lists: layers.I[.layers.J[.layers.K]]
  if (!h.empty() && p[0] == "layers") {
    const int i = p.size() > 1 ? num(p[1]) : -1, blocks = 6;
    if (i < 0) return "";
    if (i == 0 || i > blocks) return h + "." + (i == 0 ? "conv1" : i == blocks + 1 ? "snake1" : "conv2") + "." + end;
    const int j = p.size() > 3 ? num(p[3]) : -1, k = p.size() > 5 ? num(p[5]) : -1;
    const std::string b = h + strf(".block.%d.", i - 1);
    if (j < 0) return "";
    if (dec) return b + (j == 0 ? "snake1" : j == 1 ? "conv_t1" : unit(j - 2) + part[k & 3]) + "." + end;
    return b + (j < 3 ? unit(j) + part[k & 3] : j == 3 ? "snake1" : "conv1") + "." + end;
  }
  if (!h.empty() && (p[0] == "conv1" || p[0] == "conv2" || p[0] == "snake1")) return h + "." + p[0] + "." + end;
  if (!h.empty() && p[0] == "block" && p.size() > 2) {  // as diffusers has it
    std::string r = h;
    for (auto& x : p) r += "." + x;
    return r + "." + end;
  }
  // yue2.cpp's grown decoders: decoder.pre_unit1. / decoder.pre.1. / pre_res_unit1.
  if (dec && p[0].compare(0, 3, "pre") == 0 && p.size() >= 2) {
    const size_t d = p[0].find_first_of("0123456789");
    const int u = d != std::string::npos ? atoi(p[0].c_str() + d) - 1 : num(p[1]);
    if (u < 0) return "";
    return "decoder.pre." + unit(u) + p.back() + "." + end;
  }
  // HOT-Step and llama.cpp: conv_in, blk.N.{snake_pre | snake, upsample | up, res.M.*}, snake_out, conv_out
  if (!h.empty()) {
    if (p[0] == "conv_in" || p[0] == "conv_out") return h + (p[0] == "conv_in" ? ".conv1." : ".conv2.") + end;
    if (p[0] == "snake_out") return h + ".snake1." + end;
    if (p[0] == "blk" && p.size() > 2) {
      const std::string b = h + ".block." + p[1] + ".";
      if (p[2] == "res" && p.size() > 4) return b + unit(num(p[3])) + p[4] + "." + end;
      if (p[2].compare(0, 5, "snake") == 0) return b + "snake1." + end;
      if (p[2] == "upsample" || p[2] == "up") return b + "conv_t1." + end;
      if (p[2] == "downsample" || p[2] == "down") return b + "conv1." + end;
    }
    return "";
  }
  // the VAE-RS files: conv1, blocks.N.units.M.*, snake1, conv2
  if (p[0] == "conv1" || p[0] == "conv2" || p[0] == "snake1") return "decoder." + p[0] + "." + end;
  if (p[0] == "blocks" && p.size() > 2) return "decoder.block." + p[1] + "." + (p[2] == "units" && p.size() > 4 ? unit(num(p[3])) + p[4] : p[2]) + "." + end;
  return "";
}

static std::map<std::string, std::string> names(const SafeTensors& st) {
  std::map<std::string, std::string> m;
  for (auto& kv : st.all())
    if (const std::string n = oobleck_name(kv.first); !n.empty()) m.emplace(n, kv.first);
  return m;
}
Yue2Vae::Has Yue2Vae::has(const SafeTensors& st) {
  const auto m = names(st);
  auto all = [&](const char* h) { return m.count(std::string(h) + ".snake1.beta") && m.count(std::string(h) + ".block.5.snake1.beta") && m.count(std::string(h) + ".block.0.res_unit1.snake1.beta"); };
  Has h{all("decoder"), all("encoder")};
  if (h.decoder) {
    const auto v = m.find("decoder.conv1.weight_v"), w = m.find("decoder.conv1.weight");
    const std::string own = v != m.end() ? v->second : w != m.end() ? w->second : "";
    h.wide = !own.empty() && st.info(own).shape.size() == 3 && st.info(own).shape[1] == 2 * kLatent;
  }
  return h;
}
bool Yue2Vae::widens(const SafeTensors& st) { return st.has("inp.weight") && st.has("skip.weight") && st.has("up.1.weight") && st.has("a.5.c1.weight") && st.has("b.3.c2.weight"); }

// ---------------- load ----------------
void Yue2Vae::load(const std::string& path, bool encoder, bool decoder, const std::string& widener) {
  if (path != path_) unload();
  if ((!encoder || has_encoder()) && (!decoder || has_decoder())) return;
  Timer t;
  SafeTensors st(path);
  const Has h = has(st);
  if (decoder && !h.decoder) FAIL("%s has no decoder of YuE2's sound", path.c_str());
  if (encoder && !h.encoder) FAIL("%s has no encoder: recordings need m-a-p's YuE2-Vae", path.c_str());
  for (auto& [n, own] : names(st))
    if (n != own && !st.has(n)) st.alias(n, own);
  if (encoder && !has_encoder()) enc_.load(st, "encoder.");
  if (decoder && !has_decoder()) {
    const std::string d = "decoder.";
    auto units = [&](const std::string& b, int C) {
      std::vector<Unit> v;
      for (int u = 0; st.has(b + strf("res_unit%d.snake1.alpha", u + 1)); u++) {
        const std::string q = b + strf("res_unit%d.", u + 1);
        Unit U;
        static const int dil[] = {1, 3, 9};
        U.act1 = load_snake(st, q + "snake1.alpha");
        U.c7 = load_conv1d(st, q + "conv1", dil[u % 3]);
        U.act2 = load_snake(st, q + "snake2.alpha");
        U.c1 = load_conv1d(st, q + "conv2");
        if (U.c7.cin != C || U.c7.cout != C || U.c7.taps != 7 || U.c1.cin != C || U.c1.cout != C || U.c1.taps != 1) FAIL("%s: %s is no residual unit of %d channels", path.c_str(), q.c_str(), C);
        v.push_back(std::move(U));
      }
      return v;
    };
    if (h.wide) {
      if (widener.empty()) FAIL("%s decodes a wider latent: the file that makes it (YuE2-VAE-RS-U1) is needed too", path.c_str());
      const SafeTensors u(widener);
      if (!widens(u)) FAIL("%s makes no wider latent of YuE2's", widener.c_str());
      auto conv = [&](const std::string& n, int dil) { return load_conv1d(u, n, dil); };
      auto res = [&](const char* n, std::initializer_list<int> dils, std::vector<Res>& to) {
        int i = 0;
        for (int dil : dils) {
          const std::string q = strf("%s.%d.", n, i++);
          Res r;
          r.nw = upload_vec1d(u.to_f32(q + "n.weight")); r.nb = upload_vec1d(u.to_f32(q + "n.bias"));
          r.c1 = conv(q + "c1", dil); r.c2 = conv(q + "c2", 1);
          to.push_back(std::move(r));
        }
      };
      wide_.in = conv("inp", 1); wide_.out = conv("out", 1);
      res("a", {1, 2, 4, 8, 1, 2}, wide_.a);
      res("b", {1, 2, 4, 1}, wide_.b);
      // every value twice, then 5 taps: a transposed convolution whose even outputs see the taps (4), (2 3), (0 1) of the values next, here and before, the odd ones (3 4), (1 2), (0)
      auto twice = [&](const std::string& n) {
        const std::vector<int64_t> s = u.info(n + ".weight").shape;
        const std::vector<float> w = u.to_f32(n + ".weight");
        const int O = (int)s[0], I = (int)s[1], k = (int)s[2], K = k == 5 ? 6 : 2;
        std::vector<float> t((size_t)I * O * K);
        for (int i = 0; i < I; i++)
          for (int c = 0; c < O; c++) {
            const float* a = &w[((size_t)c * I + i) * k];
            float* b = &t[((size_t)i * O + c) * K];
            if (k == 5) b[0] = a[4], b[1] = a[3] + a[4], b[2] = a[2] + a[3], b[3] = a[1] + a[2], b[4] = a[0] + a[1], b[5] = a[0];
            else b[0] = b[1] = a[0];
          }
        Conv1dLayer c = make_tconv1d(t, I, O, K, 2, k == 5 ? 2 : 0, 0);
        c.b = upload_vec1d(u.to_f32(n + ".bias"));
        return c;
      };
      wide_.up = twice("up.1"); wide_.skip = twice("skip");
      wide_.one = upload_vec1d(std::vector<float>(wide_.in.cout, 1.f));
      if (wide_.in.cin != kLatent || wide_.out.cout != 2 * kLatent) FAIL("%s: %d values to %d", widener.c_str(), wide_.in.cin, wide_.out.cout);
      std::vector<int64_t> s;
      const std::vector<float> w = weight_normed(st, d + "conv1", s);
      in_ = make_conv1d(w, st.to_f32(d + "conv1.bias"), (int)s[0], (int)s[1], (int)s[2], 2);
      in_.in_off = -((int)s[2] / 2); in_.pads = (int)s[2] / 2 * 2;
    } else {
      in_ = load_conv1d(st, d + "conv1");
      if (in_.cin != kLatent) FAIL("%s: %d latent channels", path.c_str(), in_.cin);
    }
    if (st.has(d + "pre.res_unit1.snake1.alpha")) {
      Block B;
      B.units = units(d + "pre.", in_.cout);
      blocks_.push_back(std::move(B));
    }
    int hop = 1;
    for (int i = 0; st.has(d + strf("block.%d.snake1.alpha", i)); i++) {
      const std::string b = d + strf("block.%d.", i);
      std::vector<int64_t> sh;
      weight_normed(st, b + "conv_t1", sh);
      const int s = (int)sh[2] / 2;
      Block B;
      B.act = load_snake(st, b + "snake1.alpha");
      // (torch's padding is s / 2 rounded up; the grown decoders give the odd one's lost value back)
      B.up = load_tconv1d(st, b + "conv_t1", s, (s + 1) / 2, blocks_.size() && !blocks_[0].act ? s % 2 : 0);
      B.units = units(b, B.up.cout);
      if (B.units.empty()) FAIL("%s: a block without residual units", path.c_str());
      hop *= s;
      blocks_.push_back(std::move(B));
    }
    act_out_ = load_snake(st, d + "snake1.alpha");
    out_ = load_conv1d(st, d + "conv2");
    if (hop != kHop || out_.cout != kSound) FAIL("%s: %d samples a frame, %d channels", path.c_str(), hop, out_.cout);
    bytes_ = in_.bytes() + out_.bytes() + act_out_.size();
    for (auto& B : blocks_) {
      bytes_ += B.act.size() + B.up.bytes();
      for (auto& U : B.units) bytes_ += U.act1.size() + U.act2.size() + U.c7.bytes() + U.c1.bytes();
    }
  }
  path_ = path;
  LOGI("YuE2's sound decoder from %s: %zu residual units, %.2f GiB on GPU, %.0f ms", path.c_str(),
       [&] { size_t n = 0; for (auto& B : blocks_) n += B.units.size(); return n; }(), bytes() / 1073741824.0, t.ms());
}

// ---------------- decode ----------------
int64_t Yue2Vae::samples(int frames) const {
  int L = frames;
  for (auto& B : blocks_)
    if (B.act) L = B.up.out_len(L);
  return L;
}

static DBuf floats(int64_t n) { return DBuf((size_t)n * 4); }

// 64 values 25 times a second -> 128, 50 times (goldhub's U1): over the whole sound, its ends four frames longer
DBuf Yue2Vae::widen(const float* z, int frames) const {
  constexpr int kPad = 4;
  hipStream_t st = st_main();
  const int T = frames + 2 * kPad, C = wide_.in.cout;
  std::vector<float> p((size_t)kLatent * T);
  for (int c = 0; c < kLatent; c++)
    for (int t = 0; t < T; t++) p[(size_t)c * T + t] = z[(size_t)std::min(frames - 1, std::max(0, t - kPad)) * kLatent + c];
  const DBuf x = upload(p);
  auto conv = [&](const Conv1dLayer& l, const DBuf& in, int L, const float* resid) {
    kern::Conv1dStep c = l.step(in.as<float>(), 1, L);
    DBuf o = floats((int64_t)l.cout * c.N);
    c.y = o.as<float>(); c.resid = resid;
    if (resid) c.gamma = wide_.one.as<float>();
    run_conv1d(c);
    return o;
  };
  auto units = [&](const std::vector<Res>& v, DBuf& y, int L) {
    DBuf s = floats(2 * C), h = floats((int64_t)C * L);
    for (const Res& r : v) {
      kern::song_gn({y.as<float>(), C, L, r.nw.as<float>(), r.nb.as<float>(), 1e-5f, s.as<float>(), h.as<float>()}, st);
      DBuf g = conv(r.c1, h, L, nullptr);
      kern::song_gn({g.as<float>(), C, L, nullptr, nullptr, 0.f, nullptr, g.as<float>()}, st);
      y = conv(r.c2, g, L, y.as<float>());
    }
  };
  DBuf y = conv(wide_.in, x, T, nullptr);
  units(wide_.a, y, T);
  y = conv(wide_.up, y, T, nullptr);
  units(wide_.b, y, 2 * T);
  const DBuf k = conv(wide_.skip, x, T, nullptr), o = conv(wide_.out, y, 2 * T, k.as<float>());
  // (without the frames put on)
  std::vector<float> a = download<float>(o.get(), (size_t)2 * kLatent * 2 * T), r((size_t)2 * kLatent * 2 * frames);
  for (int c = 0; c < 2 * kLatent; c++) std::copy_n(&a[(size_t)c * 2 * T + 2 * kPad], 2 * frames, &r[(size_t)c * 2 * frames]);
  return upload(r);
}

// samples [n0, n1) of the sound of x [64][L], bit for bit, every layer making what the ones behind it read of it (codec1d.cpp DacDecoder::decode_range)
DBuf Yue2Vae::range(const float* x, int L, int64_t n0, int64_t n1) const {
  hipStream_t st = st_main();
  const size_t nb = blocks_.size();
  std::vector<int64_t> len(nb);
  int64_t l = L;
  for (size_t i = 0; i < nb; i++) len[i] = l = blocks_[i].act ? blocks_[i].up.out_len((int)l) : l;
  if (n0 < 0 || n1 <= n0 || n1 > len[nb - 1]) FAIL("samples %lld to %lld of a sound of %lld", (long long)n0, (long long)n1, (long long)len[nb - 1]);
  std::vector<Span1d> made(nb);
  Span1d want = reads(out_, {n0, n1}, len[nb - 1]);
  for (size_t i = nb; i-- > 0;) {
    int64_t m = 0;
    for (auto& U : blocks_[i].units) m += (int64_t)U.c7.dil * (U.c7.taps - 1) / 2;
    made[i] = aligned(widened(want, m, len[i]), len[i]);
    want = blocks_[i].act ? reads(blocks_[i].up, made[i], i ? len[i - 1] : L) : made[i];
  }
  auto first_act = [&](size_t i) -> const DBuf& { return i == nb ? act_out_ : blocks_[i].act ? blocks_[i].act : blocks_[i].units[0].act1; };
  // s: a layer's values behind the activation that follows; y: before it (what a residual unit adds to)
  DBuf s = floats((int64_t)in_.cout * want.n()), y;
  kern::Conv1dStep c = piece(in_, x, {0, (int64_t)L * in_.stride}, want);  // (the wide latent has two values a frame)
  c.ab = first_act(0).as<float>(); c.sy = s.as<float>();
  if (!blocks_[0].act) {
    y = floats((int64_t)in_.cout * want.n());
    c.y = y.as<float>();
  }
  run_conv1d(c);
  Span1d have = want;
  for (size_t i = 0; i < nb; i++) {
    const Block& K = blocks_[i];
    const int C = K.act ? K.up.cout : in_.cout, N = (int)made[i].n();
    const int64_t n = (int64_t)C * N;
    DBuf y2, tmp;
    if (on_hip(device::Family::Io) || C > 64) tmp = floats(n);  // (between the unit's launches)
    if (K.act) {
      DBuf sy = floats(n);
      y = floats(n);
      c = piece(K.up, s.as<float>(), have, made[i]);
      c.ab = K.units[0].act1.as<float>(); c.y = y.as<float>(); c.sy = sy.as<float>();
      run_conv1d(c);
      s = std::move(sy);
    }
    y2 = floats(n);
    DBuf s2 = floats(n);
    for (size_t u = 0; u < K.units.size(); u++) {
      const Unit& U = K.units[u];
      const bool last = u + 1 == K.units.size();
      kern::ResUnit1d r;
      r.sx = s.as<float>(); r.x = y.as<float>(); r.B = 1; r.C = C; r.L = N;
      set_convs(r, U.c7, U.c1);
      r.ab1 = U.act2.as<float>();
      r.ab = (last ? first_act(i + 1) : K.units[u + 1].act1).as<float>();
      r.y = last ? nullptr : y2.as<float>(); r.sy = s2.as<float>(); r.tmp = tmp ? tmp.as<float>() : nullptr;
      plan_unit1d(r);
      kern::res_unit1d(r, st);
      std::swap(y, y2);
      std::swap(s, s2);
    }
    have = made[i];
  }
  DBuf o = floats((int64_t)out_.cout * (n1 - n0));
  c = piece(out_, s.as<float>(), have, {n0, n1});
  c.y = o.as<float>();
  run_conv1d(c);
  return o;
}

size_t Yue2Vae::work(int frames) const {
  size_t most = 0;
  int64_t n = (int64_t)frames * kHop;
  for (size_t i = blocks_.size(); i-- > 0;) {  // five planes of a block's length and the one before it
    const Block& K = blocks_[i];
    n += 128;
    if (!K.act) {
      most = std::max(most, (size_t)(5 * (n + 32) * in_.cout) * 4);
      continue;
    }
    most = std::max(most, (size_t)(5 * n * K.up.cout + (n / K.up.up + 2) * K.up.cin) * 4);
    n = n / K.up.up + 2;
  }
  return most + (64u << 20);
}
int Yue2Vae::piece_frames(size_t room) const {
  int f = 64;
  while (f > 32 && work(f) > room) f -= 32;
  return f;
}

bool Yue2Vae::decode(const float* z, int frames, int piece, const std::function<bool(int64_t, int64_t, const float*)>& put) const {
  if (!has_decoder()) FAIL("YuE2's sound decoder is not loaded");
  std::vector<float> p((size_t)frames * kLatent);
  for (int t = 0; t < frames; t++)
    for (int c = 0; c < kLatent; c++) p[(size_t)c * frames + t] = z[(size_t)t * kLatent + c];
  const DBuf x = wide_.in.cout ? widen(z, frames) : upload(p);
  const int64_t total = samples(frames);
  for (int f0 = 0; f0 < frames; f0 += piece) {
    const int64_t a = (int64_t)f0 * kHop, b = f0 + piece >= frames ? total : std::min(total, (int64_t)(f0 + piece) * kHop);
    const DBuf o = range(x.as<float>(), frames, a, b);
    const std::vector<float> s = download<float>(o.get(), (size_t)kSound * (b - a));
    if (!put(a, b - a, s.data())) return false;
  }
  return true;
}

std::vector<float> Yue2Vae::encode(const float* sound, int64_t n, int piece, const std::function<bool()>& go) const {
  if (!has_encoder()) FAIL("YuE2's sound encoder is not loaded");
  const int frames = (int)(n / kHop), C = enc_.channels();
  if (frames < 1) FAIL("a sound of %lld samples is too short", (long long)n);
  std::vector<float> rows((size_t)frames * C);
  for (int f0 = 0; f0 < frames; f0 += piece) {
    if (go && !go()) return {};
    const int f1 = std::min(frames, f0 + piece), m = f1 - f0;
    const Span1d in = enc_.input(n, f0, f1);
    std::vector<float> x((size_t)kSound * in.n());
    for (int c = 0; c < kSound; c++) std::copy_n(sound + (size_t)c * n + in.a, in.n(), &x[(size_t)c * in.n()]);
    const DBuf d = upload(x), o = enc_.encode_range(d.as<float>(), kSound, n, f0, f1);
    const std::vector<float> h = download<float>(o.get(), (size_t)C * m);
    for (int c = 0; c < C; c++)
      for (int t = 0; t < m; t++) rows[(size_t)(f0 + t) * C + c] = h[(size_t)c * m + t];
  }
  return rows;
}

}  // namespace korat
