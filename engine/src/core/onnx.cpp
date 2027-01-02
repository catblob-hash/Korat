#include "core/onnx.h"
#include <algorithm>
#include <cstring>
#include <map>
#include "core/common.h"
#include "core/safetensors.h"

namespace korat::onnx {

namespace {
struct Bytes { const uint8_t* p = nullptr; size_t n = 0; std::string str() const { return std::string((const char*)p, n); } };
struct Reader {  // of a protobuf message
  const uint8_t *p, *e;
  const std::string& path;
  uint64_t var() {
    uint64_t v = 0;
    for (int s = 0; s < 64; s += 7) {
      if (p >= e) break;
      const uint8_t b = *p++;
      v |= (uint64_t)(b & 127) << s;
      if (b < 128) return v;
    }
    FAIL("%s: a broken ONNX file", path.c_str());
  }
  // the next field: its number, and its value or its bytes
  bool next(int& f, uint64_t& v, Bytes& b) {
    if (p >= e) return false;
    const uint64_t t = var();
    f = (int)(t >> 3);
    v = 0;
    b = {};
    const size_t w = t & 7, left = (size_t)(e - p);
    if (w == 0) { v = var(); return true; }
    size_t n = w == 1 ? 8 : w == 5 ? 4 : 0;
    if (w == 2) n = (size_t)var();
    else if (!n) FAIL("%s: a broken ONNX file", path.c_str());
    (void)left;
    if (n > (size_t)(e - p)) FAIL("%s: an ONNX file that ends early", path.c_str());
    b = {p, n};
    p += n;
    return true;
  }
};
struct Node { std::string op, name; std::vector<std::string> in, out; std::map<std::string, int64_t> num; };

bool starts(const std::string& s, const char* p) { return s.rfind(p, 0) == 0; }
bool ends(const std::string& s, const std::string& t) { return s.size() >= t.size() && s.compare(s.size() - t.size(), t.size(), t) == 0; }
bool cut(std::string& s, const std::string& t) { if (!ends(s, t)) return false; s.resize(s.size() - t.size()); return true; }

// a constant that is no plain number: whole numbers with the scales and zero points they are read with
struct Ints {
  std::vector<int64_t> shape;
  const uint8_t* at = nullptr;
  bool sign = false;
  std::vector<float> small;  // (a scalar's, a zero point's: written as varints)
  std::vector<float> all() const {
    if (!at) return small;
    size_t n = 1;
    for (int64_t s : shape) n *= (size_t)s;
    std::vector<float> v(n);
    for (size_t i = 0; i < n; i++) v[i] = sign ? (float)(int8_t)at[i] : (float)at[i];
    return v;
  }
};
}  // namespace

bool is_onnx(const uint8_t* p, size_t n, const std::string& path) { return n > 16 && p[0] == 8 && ends(path, ".onnx"); }

std::string of_path(const std::string& node) {
  std::vector<std::string> s;
  for (size_t a = 0; a < node.size();) {
    size_t b = node.find('/', a);
    if (b == std::string::npos) b = node.size();
    if (b > a) s.push_back(node.substr(a, b - a));
    a = b + 1;
  }
  if (!s.empty()) s.pop_back();  // (the operator)
  std::string o;
  for (size_t i = 0; i < s.size(); i++) {
    if (i + 1 < s.size() && starts(s[i + 1], (s[i] + ".").c_str())) continue;  // (a place of a list says the list again)
    o += (o.empty() ? "" : ".") + s[i];
  }
  return o;
}

std::vector<TInfo> parse(const uint8_t* p, size_t n, const std::string& path, std::vector<Worked>& worked) {
  std::map<std::string, TInfo> ini;
  std::map<std::string, Ints> ints;
  std::vector<Node> nodes;
  int f;
  uint64_t v;
  Bytes b, g;
  for (Reader r{p, p + n, path}; r.next(f, v, b);) if (f == 7) g = b;
  if (!g.p) FAIL("%s: an ONNX file without a graph", path.c_str());
  std::string blocks;
  for (Reader r{g.p, g.p + g.n, path}; r.next(f, v, b);) {
    if (f == 5) {  // a constant
      TInfo t;
      Bytes c, raw, floats, numbers;
      uint64_t type = 0, u;
      int k;
      bool outside = false;
      for (Reader q{b.p, b.p + b.n, path}; q.next(k, u, c);) {
        if (k == 1 && c.p) for (Reader d{c.p, c.p + c.n, path}; d.p < d.e;) t.shape.push_back((int64_t)d.var());
        else if (k == 1) t.shape.push_back((int64_t)u);
        else if (k == 2) type = u;
        else if (k == 4) floats = c;
        else if (k == 5) numbers = c;
        else if (k == 8) t.name = c.str();
        else if (k == 9) raw = c;
        else if (k == 13) outside = true;
      }
      if (type == 1) t.dt = DT::F32;
      else if (type == 10) t.dt = DT::F16;
      else if (type == 16) t.dt = DT::BF16;
      else if (type == 2 || type == 3) {
        if (outside) FAIL("%s: its numbers lie in a file beside it: not read", path.c_str());
        Ints q;
        q.shape = t.shape;
        q.sign = type == 3;
        q.at = raw.p;
        if (raw.p && raw.n != (size_t)t.numel()) FAIL("%s: %s has %zu bytes for its shape", path.c_str(), t.name.c_str(), raw.n);
        if (!raw.p && numbers.p) for (Reader d{numbers.p, numbers.p + numbers.n, path}; d.p < d.e;) q.small.push_back((float)(int64_t)d.var());
        ints[t.name] = std::move(q);
        continue;
      } else continue;  // (indices, masks)
      if (outside) FAIL("%s: its numbers lie in a file beside it: not read", path.c_str());
      if (!raw.p && t.dt == DT::F32) raw = floats;
      if (!raw.p && t.numel()) continue;
      t.offset = raw.p ? (size_t)(raw.p - p) : 0;
      t.nbytes = raw.n;
      if (raw.n != (size_t)t.numel() * dt_size(t.dt)) FAIL("%s: %s has %zu bytes for its shape", path.c_str(), t.name.c_str(), raw.n);
      ini[t.name] = t;
    } else if (f == 1) {
      Node x;
      Bytes c;
      uint64_t u;
      int k;
      for (Reader q{b.p, b.p + b.n, path}; q.next(k, u, c);) {
        if (k == 1) x.in.push_back(c.str());
        else if (k == 2) x.out.push_back(c.str());
        else if (k == 3) x.name = c.str();
        else if (k == 4) x.op = c.str();
        else if (k == 5 && c.p) {  // (an attribute: its name and, where it is one, its whole number)
          std::string name;
          int64_t v = 0;
          int a;
          uint64_t w;
          Bytes e;
          for (Reader r2{c.p, c.p + c.n, path}; r2.next(a, w, e);) if (a == 1) name = e.str(); else if (a == 3) v = (int64_t)w;
          x.num[name] = v;
        }
      }
      // what ONNX Runtime's quantisers made of a node, as the node it was: they name what they add after it
      if (x.op == "MatMulInteger" || x.op == "ConvInteger" || x.op == "DynamicQuantizeLSTM") {
        cut(x.name, "_quant");
        for (std::string& i : x.in) cut(i, "_quantized");
        for (std::string& o : x.out) cut(o, "_output_quantized");
        x.op = x.op == "ConvInteger" ? "Conv" : x.op == "MatMulInteger" ? "MatMul" : "LSTM";
      }
      for (const char* q : {"QLinearConv", "QLinearMatMul", "GatherBlockQuantized", "MatMulBnb4", "MatMulFpQ4"}) if (x.op == q) blocks = q;
      nodes.push_back(std::move(x));
    }
  }
  if (!blocks.empty()) FAIL("%s: a quantised ONNX file of a kind that is not read (%s): take the one in fp32 or fp16 (model.onnx, model_fp16.onnx)", path.c_str(), blocks.c_str());
  // fp16 files have casts between: whoever reads what a cast makes of a constant, reads the constant
  std::map<std::string, std::string> same;
  for (const Node& x : nodes) if ((x.op == "Cast" || x.op == "Identity") && x.in.size() == 1 && x.out.size() == 1) same[x.out[0]] = x.in[0];
  // (a quantised convolution's bias comes behind it, in another shape)
  for (Node& x : nodes) {
    if (x.op == "Reshape" && x.in.size() == 2 && x.out.size() == 1 && ini.count(x.in[0])) same[x.out[0]] = x.in[0];
    if (x.op == "Add") for (std::string& i : x.in) cut(i, "quant_scaled_output");
  }
  auto constant = [&](std::string s) -> const TInfo* {
    for (int i = 0; i < 4; i++) {
      if (auto it = ini.find(s); it != ini.end()) return &it->second;
      auto to = same.find(s);
      if (to == same.end()) return nullptr;
      s = to->second;
    }
    return nullptr;
  };
  auto bias = [&](const Node& x) -> std::string {  // "X" where one of its constants is X.bias
    for (const std::string& i : x.in) if (const TInfo* t = constant(i); t && ends(t->name, ".bias")) return t->name.substr(0, t->name.size() - 5);
    return "";
  };
  std::map<std::string, std::string> added;  // what is added to: the X whose bias it is
  for (const Node& x : nodes) if (x.op == "Add") if (const std::string b = bias(x); !b.empty()) for (const std::string& i : x.in) if (!constant(i)) for (std::string s = i;;) {
    added[s] = b;
    auto to = same.find(s);
    if (to == same.end()) break;
    s = to->second;
  }
  std::vector<TInfo> out;
  for (auto& [name, t] : ini) out.push_back(t);
  // ---- whole numbers with their scales
  auto floats_of = [&](const std::string& s) {
    std::vector<float> v;
    if (auto it = ini.find(s); it != ini.end()) {
      const TInfo& t = it->second;
      const uint8_t* b = p + t.offset;
      for (int64_t i = 0; i < t.numel(); i++) { float f; uint16_t h; if (t.dt == DT::F32) memcpy(&f, b + 4 * i, 4); else { memcpy(&h, b + 2 * i, 2); f = t.dt == DT::F16 ? half2f(h) : bf2f(h); } v.push_back(f); }
    } else if (auto q = ints.find(s); q != ints.end()) {
      v = q->second.all();
    }
    return v;
  };
  // how a constant is stored: as it is (a matrix [inputs][outputs], a convolution, a table), or an LSTM's, [directions][inputs][4 H] with a scale a direction or a row [directions][4 H]
  enum class Lies { Own, Across, Lstm };
  auto known = [&](const std::string& x) { return ints.count(x + "_quantized") && (ini.count(x + "_scale")); };
  auto work = [&](const std::string& x, const std::string& as, Lies lies) {
    const Ints q = ints.at(x + "_quantized");
    const std::vector<float> sc = floats_of(x + "_scale"), zp = floats_of(x + "_zero_point");
    std::vector<int64_t> sh = q.shape;
    if (sc.empty() || (!zp.empty() && zp.size() != sc.size() && zp.size() != 1)) FAIL("%s: %s has %zu scales and %zu zero points", path.c_str(), x.c_str(), sc.size(), zp.size());
    if (lies == Lies::Across && sh.size() == 2) std::swap(sh[0], sh[1]);
    if (lies == Lies::Lstm && sh.size() == 3) std::swap(sh[1], sh[2]);
    worked.push_back({as, sh, [q, sc, zp, lies, x, path] {
      const std::vector<float> v = q.all();
      const std::vector<int64_t>& s = q.shape;
      std::vector<float> o(v.size());
      auto num = [&](size_t i, size_t c) { const size_t k = sc.size() == 1 ? 0 : c; return (v[i] - (zp.empty() ? 0.f : zp[zp.size() == 1 ? 0 : k])) * sc[k]; };
      auto fits = [&](int64_t n) { if (sc.size() != 1 && (int64_t)sc.size() != n) FAIL("%s: %s has %zu scales for %lld", path.c_str(), x.c_str(), sc.size(), (long long)n); };
      if (lies == Lies::Across && s.size() == 2) {  // -> [outputs][inputs]; a scale an output
        fits(s[1]);
        for (int64_t k = 0; k < s[0]; k++) for (int64_t n = 0; n < s[1]; n++) o[(size_t)(n * s[0] + k)] = num((size_t)(k * s[1] + n), (size_t)n);
      } else if (lies == Lies::Lstm && s.size() == 3) {
        const bool side = (int64_t)sc.size() == s[0];  // (a scale a direction)
        if (!side) fits(s[0] * s[2]);
        for (int64_t d = 0; d < s[0]; d++) for (int64_t k = 0; k < s[1]; k++) for (int64_t n = 0; n < s[2]; n++) o[(size_t)((d * s[2] + n) * s[1] + k)] = num((size_t)((d * s[1] + k) * s[2] + n), (size_t)(side ? d : d * s[2] + n));
      } else {  // (a scale a first dimension's)
        const size_t N = s.empty() ? 1 : (size_t)s[0], row = v.size() / std::max<size_t>(N, 1);
        fits((int64_t)N);
        for (size_t i = 0; i < v.size(); i++) o[i] = num(i, i / std::max<size_t>(row, 1));
      }
      return o;
    }});
  };
  // MatMulNBits: [outputs][blocks][bytes], 4 bits, the low half of a byte first; a scale a block; zero points packed likewise (none: 8)
  auto nbits = [&](const Node& x, const std::string& as) {
    auto num = [&](const char* k, int64_t d) { auto it = x.num.find(k); return it == x.num.end() ? d : it->second; };
    const int64_t K = num("K", 0), N = num("N", 0), bits = num("bits", 4), B = num("block_size", 32), nb = B ? (K + B - 1) / B : 0;
    auto it = ints.find(x.in[1]);
    if (bits != 4 || it == ints.end() || K < 1 || N < 1 || it->second.all().size() != (size_t)(N * nb * B / 2)) FAIL("%s: %s in %lld bits: not read", path.c_str(), x.name.c_str(), (long long)bits);
    const std::vector<float> sc = floats_of(x.in[2]);
    const Ints q = it->second, z = x.in.size() > 3 && ints.count(x.in[3]) ? ints.at(x.in[3]) : Ints();
    if (sc.size() != (size_t)(N * nb)) FAIL("%s: %s has %zu scales", path.c_str(), x.name.c_str(), sc.size());
    worked.push_back({as, {N, K}, [q, z, sc, N, K, B, nb] {
      std::vector<float> o((size_t)(N * K));
      const int64_t zb = (nb + 1) / 2;
      for (int64_t n = 0; n < N; n++)
        for (int64_t k = 0; k < K; k++) {
          const int64_t b = k / B, i = k % B;
          const uint8_t c = q.at[(n * nb + b) * (B / 2) + i / 2], zz = z.at ? z.at[n * zb + b / 2] : 0x88;
          o[(size_t)(n * K + k)] = ((float)(i & 1 ? c >> 4 : c & 15) - (float)(b & 1 ? zz >> 4 : zz & 15)) * sc[(size_t)(n * nb + b)];
        }
      return o;
    }});
  };
  auto put = [&](const TInfo* t, const std::string& as, bool turned = false) {
    if (!t || t->name == as || ini.count(as)) return;
    TInfo x = *t;
    x.name = as;
    if (turned) {
      if (x.shape.size() != 2) return;
      std::swap(x.shape[0], x.shape[1]);
      x.turned = true;
    }
    out.push_back(std::move(x));
  };
  std::map<std::string, bool> done;  // (tables and whatever keeps its name)
  for (const Node& x : nodes) {
    if (x.op == "MatMulNBits" && x.in.size() > 2 && !x.out.empty()) {
      std::string o = x.out[0];
      auto b = added.find(o);
      std::string n = x.name;
      for (const char* e : {"_Q4", "_quant", "_Q4F16"}) cut(n, e);
      nbits(x, (b == added.end() ? of_path(n) : b->second) + ".weight");
      continue;
    }
    if (x.in.size() > 1 && known(x.in[1])) {
      const std::string& w = x.in[1];
      done[w] = true;
      if (x.op == "Conv" || x.op == "Gemm") {
        const std::string b = bias(x);
        auto a = added.find(x.out.empty() ? "" : x.out[0]);
        work(w, ends(w, ".weight") ? w : (!b.empty() ? b : a != added.end() ? a->second : of_path(x.name)) + ".weight", Lies::Own);
      } else if (x.op == "MatMul") {
        auto b = added.find(x.out[0]);
        work(w, ends(w, ".weight") ? w : (b == added.end() ? of_path(x.name) : b->second) + ".weight", Lies::Across);
      } else if (x.op == "LSTM" && x.in.size() > 3 && known(x.in[2])) {
        const std::string s = of_path(x.name);
        done[x.in[2]] = true;
        work(w, s + ".onnx_W", Lies::Lstm);
        work(x.in[2], s + ".onnx_R", Lies::Lstm);
        put(constant(x.in[3]), s + ".onnx_B");
      }
      continue;
    }
    if ((x.op == "Conv" || x.op == "ConvTranspose" || x.op == "Gemm") && x.in.size() > 1) {
      const std::string b = bias(x);
      put(constant(x.in[1]), (b.empty() ? of_path(x.name) : b) + ".weight");
    } else if (x.op == "MatMul" && x.in.size() == 2 && !x.out.empty()) {
      auto b = added.find(x.out[0]);
      put(constant(x.in[1]), (b == added.end() ? of_path(x.name) : b->second) + ".weight", true);
    } else if (x.op == "LSTM" && x.in.size() > 3) {
      const std::string s = of_path(x.name);
      put(constant(x.in[1]), s + ".onnx_W");
      put(constant(x.in[2]), s + ".onnx_R");
      put(constant(x.in[3]), s + ".onnx_B");
    }
  }
  for (auto& [n, q] : ints) {
    std::string x = n;
    if (cut(x, "_quantized") && known(x) && !done.count(x)) work(x, x, Lies::Own);
  }
  return out;
}

}  // namespace korat::onnx
