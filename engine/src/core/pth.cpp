// PyTorch zip checkpoints, see pth.h.
#include "core/pth.h"
#include "core/common.h"
#include "core/safetensors.h"
#include <cstring>
#include <map>
#include <memory>

namespace korat::pth {

namespace {

template <class T>
T rd(const uint8_t* p) {
  T v;
  memcpy(&v, p, sizeof v);
  return v;
}

struct Entry {
  size_t off = 0, size = 0;  // data offset in the file, bytes
};

// zip central directory -> name -> stored entry
std::map<std::string, Entry> read_zip(const uint8_t* p, size_t n, const std::string& path) {
  if (n < 22) FAIL("%s: not a zip file", path.c_str());
  size_t eocd = std::string::npos;
  for (size_t i = n - 22;; i--) {
    if (rd<uint32_t>(p + i) == 0x06054b50) { eocd = i; break; }
    if (i == 0 || n - i > 65557) break;
  }
  if (eocd == std::string::npos) FAIL("%s: no zip end record", path.c_str());
  uint64_t count = rd<uint16_t>(p + eocd + 10), cd_off = rd<uint32_t>(p + eocd + 16);
  if ((count == 0xffff || cd_off == 0xffffffffu) && eocd >= 20 && rd<uint32_t>(p + eocd - 20) == 0x07064b50) {
    const uint64_t z = rd<uint64_t>(p + eocd - 20 + 8);
    if (z + 56 > n || rd<uint32_t>(p + z) != 0x06064b50) FAIL("%s: bad zip64 end record", path.c_str());
    count = rd<uint64_t>(p + z + 32);
    cd_off = rd<uint64_t>(p + z + 48);
  }
  std::map<std::string, Entry> out;
  size_t q = cd_off;
  for (uint64_t e = 0; e < count; e++) {
    if (q + 46 > n || rd<uint32_t>(p + q) != 0x02014b50) FAIL("%s: bad zip directory", path.c_str());
    const int method = rd<uint16_t>(p + q + 10);
    uint64_t csize = rd<uint32_t>(p + q + 20), usize = rd<uint32_t>(p + q + 24);
    const int nl = rd<uint16_t>(p + q + 28), xl = rd<uint16_t>(p + q + 30), cl = rd<uint16_t>(p + q + 32);
    uint64_t lho = rd<uint32_t>(p + q + 42);
    const std::string name((const char*)p + q + 46, nl);
    for (size_t x = q + 46 + nl; x + 4 <= q + 46 + nl + xl;) {  // zip64 extra: the fields that overflowed, in order
      const int id = rd<uint16_t>(p + x), len = rd<uint16_t>(p + x + 2);
      if (id == 1) {
        size_t f = x + 4;
        if (usize == 0xffffffffu) { usize = rd<uint64_t>(p + f); f += 8; }
        if (csize == 0xffffffffu) { csize = rd<uint64_t>(p + f); f += 8; }
        if (lho == 0xffffffffu) { lho = rd<uint64_t>(p + f); }
      }
      x += 4 + len;
    }
    if (lho + 30 > n || rd<uint32_t>(p + lho) != 0x04034b50) FAIL("%s: bad zip entry %s", path.c_str(), name.c_str());
    Entry en;
    en.off = lho + 30 + rd<uint16_t>(p + lho + 26) + rd<uint16_t>(p + lho + 28);
    en.size = usize;
    if (method != 0 || csize != usize) en.size = (size_t)-1;  // compressed: unusable for tensors
    if (en.off + (en.size == (size_t)-1 ? 0 : en.size) > n) FAIL("%s: zip entry %s past the end", path.c_str(), name.c_str());
    out[name] = en;
    q += 46 + nl + xl + cl;
  }
  return out;
}

// ---------------- data-only pickle machine ----------------
struct Val;
using V = std::shared_ptr<Val>;
struct Val {
  enum K { None, Bool, Int, Float, Str, Tuple, List, Dict, Global, Pers, Tensor, Mark, Obj } k = None;
  int64_t i = 0;
  double f = 0;
  std::string s;                       // Str, Global ("module.name")
  std::vector<V> items;                // Tuple / List / Pers (its tuple's items)
  std::vector<std::pair<V, V>> kv;     // Dict
  TInfo* t = nullptr;                  // Tensor
  std::shared_ptr<TInfo> tinfo;
};
V mk(Val::K k) {
  auto v = std::make_shared<Val>();
  v->k = k;
  return v;
}

DT storage_dt(const std::string& g) {
  static const std::map<std::string, DT> m = {
      {"torch.FloatStorage", DT::F32}, {"torch.HalfStorage", DT::F16}, {"torch.BFloat16Storage", DT::BF16},
      {"torch.CharStorage", DT::I8},   {"torch.ByteStorage", DT::U8},  {"torch.IntStorage", DT::I32},
      {"torch.LongStorage", DT::I64},  {"torch.Float8_e4m3fnStorage", DT::F8E4M3}};
  auto it = m.find(g);
  return it == m.end() ? DT::OTHER : it->second;
}

struct Machine {
  const uint8_t* p;
  size_t n, pos = 0;
  const std::string& path;
  const std::map<std::string, Entry>& zip;
  std::string prefix;  // "<archive>/"
  size_t file_size;
  std::vector<V> st;
  std::map<int64_t, V> memo;

  Machine(const uint8_t* p_, size_t n_, const std::string& path_, const std::map<std::string, Entry>& z,
          const std::string& pre, size_t fs)
      : p(p_), n(n_), path(path_), zip(z), prefix(pre), file_size(fs) {}

  [[noreturn]] void bad(const char* what) { FAIL("%s: unsupported pickle (%s at %zu)", path.c_str(), what, pos); }
  void need(size_t k) {
    if (pos + k > n) bad("truncated");
  }
  V pop() {
    if (st.empty()) bad("stack underflow");
    V v = st.back();
    st.pop_back();
    return v;
  }
  std::vector<V> pop_mark() {
    size_t m = st.size();
    while (m > 0 && st[m - 1]->k != Val::Mark) m--;
    if (m == 0) bad("no mark");
    std::vector<V> out(st.begin() + m, st.end());
    st.resize(m - 1);
    return out;
  }
  std::string line() {
    size_t e = pos;
    while (e < n && p[e] != '\n') e++;
    if (e >= n) bad("unterminated line");
    std::string s((const char*)p + pos, e - pos);
    pos = e + 1;
    return s;
  }
  V str(size_t len) {
    need(len);
    V v = mk(Val::Str);
    v->s.assign((const char*)p + pos, len);
    pos += len;
    return v;
  }
  V integer(int64_t x) {
    V v = mk(Val::Int);
    v->i = x;
    return v;
  }
  V longint(size_t len) {
    need(len);
    if (len > 8) bad("long integer");
    int64_t x = 0;
    for (size_t b = 0; b < len; b++) x |= (int64_t)p[pos + b] << (8 * b);
    if (len && len < 8 && (p[pos + len - 1] & 0x80)) x -= (int64_t)1 << (8 * len);
    pos += len;
    return integer(x);
  }
  static std::vector<int64_t> ints(const V& v) {
    std::vector<int64_t> r;
    if (v->k == Val::Tuple || v->k == Val::List)
      for (auto& x : v->items) r.push_back(x->i);
    return r;
  }

  // torch._utils._rebuild_tensor_v2(storage, storage_offset, size, stride, ...)
  V tensor(const std::vector<V>& a) {
    if (a.size() < 4 || a[0]->k != Val::Pers) bad("tensor arguments");
    const std::vector<V>& pid = a[0]->items;  // ('storage', storage type, key, location, numel)
    if (pid.size() < 5 || pid[0]->s != "storage") bad("storage id");
    std::string type = pid[1]->s;
    DT dt = storage_dt(type);
    if (type == "torch.storage.UntypedStorage" || type == "torch.UntypedStorage") dt = DT::U8;
    if (dt == DT::OTHER) {
      if (type != "torch.DoubleStorage" && type != "torch.BoolStorage" && type != "torch.ShortStorage") FAIL("%s: storage type %s unsupported", path.c_str(), type.c_str());
      return mk(Val::Obj);  // (left out)
    }
    const std::vector<int64_t> size = ints(a[2]), stride = ints(a[3]);
    int64_t numel = 1;
    auto lies = [&](std::vector<size_t> order) {  // the dimensions as they follow each other in the storage, the innermost first
      int64_t expect = 1;
      for (size_t d : order) {
        if (size[d] != 1 && stride[d] != expect) return false;
        expect *= size[d];
      }
      return true;
    };
    std::vector<size_t> order;
    for (size_t d = size.size(); d-- > 0;) order.push_back(d);
    bool turned = false;
    if (!lies(order)) {  // (a transpose that was saved as it was: Chatterbox's conds.pt)
      if (order.size() > 1) std::swap(order[0], order[1]);
      turned = order.size() > 1 && lies(order);
      for (size_t d = 0; d + 2 < size.size(); d++) turned &= size[d] == 1;
      if (!turned) FAIL("%s: non-contiguous tensor", path.c_str());
    }
    for (auto s : size) numel *= s;
    auto ti = std::make_shared<TInfo>();
    ti->dt = dt;
    ti->shape = size;
    ti->turned = turned;
    ti->nbytes = (size_t)numel * dt_size(dt);
    auto it = zip.find(prefix + "data/" + pid[2]->s);
    if (it == zip.end() || it->second.size == (size_t)-1) FAIL("%s: storage %s missing or compressed", path.c_str(), pid[2]->s.c_str());
    ti->offset = it->second.off + (size_t)a[1]->i * dt_size(dt);
    if ((size_t)a[1]->i * dt_size(dt) + ti->nbytes > it->second.size) FAIL("%s: tensor past its storage", path.c_str());
    V v = mk(Val::Tensor);
    v->tinfo = ti;
    return v;
  }

  V reduce(const V& fn, const V& args) {
    const std::string& g = fn->s;
    if (fn->k == Val::Global && (g == "torch._utils._rebuild_tensor_v2" || g == "torch._utils._rebuild_tensor"))
      return tensor(args->items);
    if (fn->k == Val::Global && g == "torch._utils._rebuild_parameter" && !args->items.empty()) return args->items[0];
    if (fn->k == Val::Global && (g == "collections.OrderedDict" || g == "builtins.dict")) return mk(Val::Dict);
    V v = mk(Val::Obj);
    v->s = g;
    return v;
  }

  V run() {
    while (true) {
      need(1);
      const uint8_t op = p[pos++];
      switch (op) {
        case 0x80: need(1); pos++; break;           // PROTO
        case 0x95: need(8); pos += 8; break;        // FRAME
        case '.': return pop();                     // STOP
        case '(': st.push_back(mk(Val::Mark)); break;
        case 'N': st.push_back(mk(Val::None)); break;
        case 0x88: case 0x89: { V v = mk(Val::Bool); v->i = op == 0x88; st.push_back(v); break; }
        case 'J': need(4); st.push_back(integer(rd<int32_t>(p + pos))); pos += 4; break;
        case 'K': need(1); st.push_back(integer(p[pos])); pos += 1; break;
        case 'M': need(2); st.push_back(integer(rd<uint16_t>(p + pos))); pos += 2; break;
        case 0x8a: { need(1); const size_t l = p[pos++]; st.push_back(longint(l)); break; }
        case 0x8b: { need(4); const size_t l = rd<uint32_t>(p + pos); pos += 4; st.push_back(longint(l)); break; }
        case 'I': { const std::string s = line(); st.push_back(integer(s == "00" ? 0 : s == "01" ? 1 : std::stoll(s))); break; }
        case 'G': {
          need(8);
          uint64_t b = 0;
          for (int k = 0; k < 8; k++) b = (b << 8) | p[pos + k];  // big endian
          pos += 8;
          V v = mk(Val::Float);
          memcpy(&v->f, &b, 8);
          st.push_back(v);
          break;
        }
        case 'X': { need(4); const size_t l = rd<uint32_t>(p + pos); pos += 4; st.push_back(str(l)); break; }
        case 0x8c: { need(1); const size_t l = p[pos++]; st.push_back(str(l)); break; }
        case 0x8d: { need(8); const size_t l = rd<uint64_t>(p + pos); pos += 8; st.push_back(str(l)); break; }
        case 'T': { need(4); const size_t l = rd<uint32_t>(p + pos); pos += 4; st.push_back(str(l)); break; }
        case 'U': { need(1); const size_t l = p[pos++]; st.push_back(str(l)); break; }
        case 'B': { need(4); const size_t l = rd<uint32_t>(p + pos); pos += 4; st.push_back(str(l)); break; }
        case 'C': { need(1); const size_t l = p[pos++]; st.push_back(str(l)); break; }
        case ')': st.push_back(mk(Val::Tuple)); break;
        case ']': st.push_back(mk(Val::List)); break;
        case '}': st.push_back(mk(Val::Dict)); break;
        case 't': { V v = mk(Val::Tuple); v->items = pop_mark(); st.push_back(v); break; }
        case 'l': { V v = mk(Val::List); v->items = pop_mark(); st.push_back(v); break; }
        case 'd': {
          V v = mk(Val::Dict);
          auto a = pop_mark();
          for (size_t k = 0; k + 1 < a.size(); k += 2) v->kv.push_back({a[k], a[k + 1]});
          st.push_back(v);
          break;
        }
        case 0x85: case 0x86: case 0x87: {
          const int c = op - 0x84;
          V v = mk(Val::Tuple);
          v->items.resize(c);
          for (int k = c - 1; k >= 0; k--) v->items[k] = pop();
          st.push_back(v);
          break;
        }
        case 'a': { V x = pop(); st.back()->items.push_back(x); break; }
        case 'e': { auto a = pop_mark(); for (auto& x : a) st.back()->items.push_back(x); break; }
        case 's': { V v = pop(), k = pop(); st.back()->kv.push_back({k, v}); break; }
        case 'u': {
          auto a = pop_mark();
          for (size_t k = 0; k + 1 < a.size(); k += 2) st.back()->kv.push_back({a[k], a[k + 1]});
          break;
        }
        case 'c': {
          V v = mk(Val::Global);
          const std::string mod = line();
          v->s = mod + "." + line();
          st.push_back(v);
          break;
        }
        case 0x93: {  // STACK_GLOBAL
          V name = pop(), mod = pop();
          V v = mk(Val::Global);
          v->s = mod->s + "." + name->s;
          st.push_back(v);
          break;
        }
        case 'Q': {  // BINPERSID
          V pid = pop();
          V v = mk(Val::Pers);
          v->items = pid->items;
          st.push_back(v);
          break;
        }
        case 'R': { V args = pop(), fn = pop(); st.push_back(reduce(fn, args)); break; }
        case 0x81: { V args = pop(), cls = pop(); st.push_back(reduce(cls, args)); break; }  // NEWOBJ
        case 'b': pop(); break;  // BUILD: object state (e.g. an OrderedDict's _metadata) ignored
        case 'q': need(1); memo[p[pos++]] = st.back(); break;
        case 'r': need(4); memo[rd<uint32_t>(p + pos)] = st.back(); pos += 4; break;
        case 0x94: memo[(int64_t)memo.size()] = st.back(); break;  // MEMOIZE
        case 'h': { need(1); auto it = memo.find(p[pos++]); if (it == memo.end()) bad("memo"); st.push_back(it->second); break; }
        case 'j': {
          need(4);
          auto it = memo.find(rd<uint32_t>(p + pos));
          pos += 4;
          if (it == memo.end()) bad("memo");
          st.push_back(it->second);
          break;
        }
        case '0': pop(); break;  // POP
        case '2': st.push_back(st.back()); break;  // DUP
        default: bad("opcode");
      }
    }
  }
};

void flatten(const V& v, const std::string& pre, std::vector<TInfo>& out, int depth) {
  if (depth > 8) return;
  if (v->k == Val::Tensor) {
    TInfo t = *v->tinfo;
    t.name = pre;
    out.push_back(std::move(t));
    return;
  }
  if (v->k != Val::Dict) return;
  for (auto& [k, x] : v->kv) {
    if (k->k != Val::Str) continue;
    flatten(x, pre.empty() ? k->s : pre + "." + k->s, out, depth + 1);
  }
}

}  // namespace

bool is_zip(const uint8_t* p, size_t n) { return n >= 4 && p[0] == 'P' && p[1] == 'K' && p[2] == 3 && p[3] == 4; }


std::vector<TInfo> parse(const uint8_t* p, size_t n, const std::string& path) {
  const auto zip = read_zip(p, n, path);
  std::string pkl;
  for (auto& [name, e] : zip)
    if (name.size() >= 8 && name.compare(name.size() - 8, 8, "data.pkl") == 0 && name.find('/') == name.size() - 9) pkl = name;
  if (pkl.empty()) FAIL("%s: no data.pkl (not a torch.save zip checkpoint)", path.c_str());
  const Entry& e = zip.at(pkl);
  if (e.size == (size_t)-1) FAIL("%s: compressed data.pkl", path.c_str());
  if (auto bo = zip.find(pkl.substr(0, pkl.size() - 8) + "byteorder"); bo != zip.end() && bo->second.size != (size_t)-1)
    if (std::string((const char*)p + bo->second.off, bo->second.size) != "little") FAIL("%s: big-endian checkpoint", path.c_str());
  Machine m(p + e.off, e.size, path, zip, pkl.substr(0, pkl.size() - 8), n);
  V root = m.run();
  // a lone wrapper dict ({"state_dict": {...}}) is dropped
  while (root->k == Val::Dict && root->kv.size() == 1 && root->kv[0].second->k == Val::Dict) root = root->kv[0].second;
  std::vector<TInfo> out;
  flatten(root, "", out, 0);
  if (out.empty()) FAIL("%s: no tensors in the checkpoint", path.c_str());
  return out;
}

}  // namespace korat::pth
