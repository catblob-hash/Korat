#include "core/safetensors.h"
#include "arch/kernels.h"
#include "core/gguf.h"
#include "core/gguf_speech.h"
#include "core/onnx.h"
#include "core/pth.h"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <thread>
#include "core/os.h"
#include "runtime/datapath/codec/pak/pak.h"
#include "runtime/datapath/spill.h"
#include <nlohmann/json.hpp>

namespace korat {

// tensors at least this large go through the Uploader's readers on the CPU side too (to_f32, read)
static constexpr size_t kReadMin = 1u << 20;

size_t dt_size(DT d) {
  switch (d) {
    case DT::F32: case DT::I32: return 4;
    case DT::F16: case DT::BF16: return 2;
    case DT::I8: case DT::U8: case DT::F8E4M3: return 1;
    case DT::I64: return 8;
    default: return 0;
  }
}

static DT parse_dt(const std::string& s) {
  if (s == "F32") return DT::F32;
  if (s == "F16") return DT::F16;
  if (s == "BF16") return DT::BF16;
  if (s == "I8") return DT::I8;
  if (s == "U8") return DT::U8;
  if (s == "I32") return DT::I32;
  if (s == "I64") return DT::I64;
  if (s == "F8_E4M3") return DT::F8E4M3;
  return DT::OTHER;
}

// a folder: its *.safetensors.index.json, else its only .safetensors file
static std::string resolve_folder(const std::string& dir) {
  std::string index, single, bin;  // (bin: a folder with one torch.save file and nothing else, UniPic 3)
  int nsingle = 0, nbin = 0;
  std::error_code ec;
  for (const auto& e : std::filesystem::directory_iterator(dir, ec)) {
    const std::string n = std::filesystem::path(pak::model_name(e.path().string())).filename().string();
    auto ends = [&](const char* suf) { const size_t k = strlen(suf); return n.size() > k && n.compare(n.size() - k, k, suf) == 0; };
    if (ends(".safetensors.index.json")) index = dir + "/" + n;
    else if (ends(".safetensors")) { single = dir + "/" + n; nsingle++; }
    else if (ends(".bin")) { bin = dir + "/" + n; nbin++; }
  }
  if (!index.empty()) return index;
  if (nsingle == 1) return single;
  if (nsingle == 0 && nbin == 1) return bin;
  FAIL("%s: no .safetensors.index.json and %d .safetensors files", dir.c_str(), nsingle);
}

SafeTensors::SafeTensors(const std::string& path) : path_(path) {
  std::error_code ec;
  const size_t h = path.rfind('#');
  if (h == std::string::npos || std::filesystem::exists(path, ec)) {
    open(path);
    now_open();
    return;
  }
  open(path.substr(0, h));
  const std::string part = path.substr(h + 1);
  std::map<std::string, TInfo> own;
  for (auto& [k, t] : idx_)
    if (k.compare(0, part.size(), part) == 0) { TInfo u = t; u.name = k.substr(part.size()); own[u.name] = std::move(u); }
  if (own.empty()) FAIL("%s has no tensors \"%s..\"", path.substr(0, h).c_str(), part.c_str());
  idx_ = std::move(own);
  now_open();
}

void SafeTensors::open(const std::string& path) {
  std::string file = path, within;
  std::error_code ec;
  if (std::string f, n; !std::filesystem::exists(path, ec) && gguf::inside(path, f, n)) file = f, within = n;
  if (std::filesystem::is_directory(path, ec)) file = resolve_folder(path);
  if (file.size() > 11 && file.compare(file.size() - 11, 11, ".index.json") == 0) {
    open_index(file);
    return;
  }
  if (const std::string real = pak::stands_for(file); real != file || (file.size() > strlen(pak::kExt) && !file.compare(file.size() - strlen(pak::kExt), std::string::npos, pak::kExt))) {
    // compressed: everything below sees the original's bytes, its header first
    src_.pak = pak::open(real);
    size_ = src_.size = src_.pak->h.src_bytes;
    map_ = os::reserve(size_);
    const size_t head = src_.pak->h.head_bytes;
    if (!map_ || !os::commit(map_, head)) FAIL("no addresses for %s", real.c_str());
    pak::read_all(*src_.pak, 0, head, map_);
    LOGI("%s: compressed, %.2f GB for %.2f", real.c_str(), src_.pak->h.bytes / 1e9, size_ / 1e9);
  } else {
    fd_ = os::open_read(file);
    if (fd_ < 0) FAIL("cannot open %s: %s", file.c_str(), os::error().c_str());
    size_ = os::size(fd_);
    src_.fd = fd_;
    src_.fd_direct = os::open_read(file, true);  // -1: file system without direct I/O
    src_.size = size_;
    map_ = (uint8_t*)os::map(fd_, size_);
    if (!map_) FAIL("cannot map %s: %s", file.c_str(), os::error().c_str());
  }
  if (!within.empty()) {
    const auto [at, n] = gguf::inside(map_, size_, file, within);
    if (!pth::is_zip(map_ + at, n)) FAIL("%s: %s in it is no torch file", file.c_str(), within.c_str());
    base_ = map_ + at;
    for (TInfo& t : pth::parse(base_, n, path)) idx_[t.name] = std::move(t);
    return;
  }
  if (gguf::is_gguf(map_, size_)) {
    open_gguf();
    os::advise(map_, size_, os::Advice::Sequential);
    return;
  }
  if (pth::is_zip(map_, size_)) {  // torch.save checkpoint (.pth / .pt / .bin)
    base_ = map_;
    for (TInfo& t : pth::parse(map_, size_, file)) idx_[t.name] = std::move(t);
    os::advise(map_, size_, os::Advice::Sequential);
    return;
  }
  if (onnx::is_onnx(map_, size_, file)) {
    base_ = map_;
    std::vector<onnx::Worked> worked;
    for (TInfo& t : onnx::parse(map_, size_, file, worked)) idx_[t.name] = std::move(t);
    for (onnx::Worked& w : worked) make(w.name, std::move(w.shape), std::move(w.values));
    os::advise(map_, size_, os::Advice::Sequential);
    return;
  }
  uint64_t hlen = 0;
  memcpy(&hlen, map_, 8);
  if (hlen + 8 > size_) FAIL("bad safetensors header in %s", file.c_str());
  auto j = nlohmann::json::parse(std::string((const char*)map_ + 8, hlen));
  base_ = map_ + 8 + hlen;
  for (auto it = j.begin(); it != j.end(); ++it) {
    if (it.key() == "__metadata__") {
      for (auto m = it->begin(); m != it->end(); ++m)
        if (m->is_string()) meta_[m.key()] = m->get<std::string>();
      continue;
    }
    TInfo t;
    t.name = it.key();
    if (t.name.rfind("unsloth_root::", 0) == 0) t.name.erase(0, 14);  // (torchao's flat layout knows no names without a module: a root parameter's name in unsloth's files)
    t.dt = parse_dt((*it)["dtype"].get<std::string>());
    for (auto& s : (*it)["shape"]) t.shape.push_back(s.get<int64_t>());
    auto off = (*it)["data_offsets"];
    t.offset = off[0].get<size_t>();
    t.nbytes = off[1].get<size_t>() - t.offset;
    idx_[t.name] = std::move(t);
  }
  // optimum-quanto's matrices (`X.weight._data`, `X.weight._scale`: int8 or fp8 codes and a scale a row) under the names of torchao's, which are the same thing
  std::vector<std::string> quanto;
  for (auto& kv : idx_)
    if (kv.first.size() > 13 && kv.first.compare(kv.first.size() - 13, 13, ".weight._data") == 0 && idx_.count(kv.first.substr(0, kv.first.size() - 5) + "_scale")) quanto.push_back(kv.first.substr(0, kv.first.size() - 13));
  for (const std::string& n : quanto)
    for (const char* e : {"data", "scale"}) {
      TInfo t = idx_.at(n + ".weight._" + e);
      idx_.erase(n + ".weight._" + e);
      t.name = n + (e[0] == 'd' ? "._weight_qdata" : "._weight_scale");
      idx_[t.name] = std::move(t);
    }
  os::advise(map_, size_, os::Advice::Sequential);
}

// Hugging Face sharded checkpoint: every shard the weight map names, opened as its own file; their tensors (and
// metadata, the first shard's winning) merged under this object
void SafeTensors::open_index(const std::string& index) {
  std::string text;
  {
    FILE* f = fopen(index.c_str(), "rb");
    if (!f) FAIL("cannot open %s", index.c_str());
    char buf[1 << 16];
    size_t n;
    while ((n = fread(buf, 1, sizeof buf, f)) > 0) text.append(buf, n);
    fclose(f);
  }
  const auto j = nlohmann::json::parse(text);
  if (!j.contains("weight_map")) FAIL("%s: no weight_map", index.c_str());
  const std::string dir = index.substr(0, os::last_sep(index) == std::string::npos ? 0 : os::last_sep(index) + 1);
  std::vector<std::string> files;
  for (auto it = j["weight_map"].begin(); it != j["weight_map"].end(); ++it) {
    const std::string f = it.value().get<std::string>();
    if (std::find(files.begin(), files.end(), f) == files.end()) files.push_back(f);
  }
  std::sort(files.begin(), files.end());
  // A shard that is not there leaves its tensors out (asking for one fails by name): an encoder-decoder checkpoint
  // whose encoder alone was downloaded (T5Gemma) loads.
  std::vector<std::string> absent;
  for (size_t i = 0; i < files.size(); i++) {
    if (!pak::there(dir + files[i])) {
      absent.push_back(files[i]);
      continue;
    }
    shards_.push_back(std::make_unique<SafeTensors>(dir + files[i]));
    shards_.back()->shard_ = true;
    const SafeTensors& sh = *shards_.back();
    if (sh.is_gguf()) FAIL("%s: GGUF shard %s", index.c_str(), files[i].c_str());
    for (auto& kv : sh.meta_) meta_.emplace(kv.first, kv.second);
    for (auto& kv : sh.idx_) {
      TInfo t = kv.second;
      t.shard = (int)shards_.size() - 1;
      if (!idx_.emplace(t.name, std::move(t)).second) FAIL("%s: tensor %s in two shards", index.c_str(), kv.first.c_str());
    }
  }
  if (shards_.empty()) FAIL("%s: none of the %zu shards of the weight_map is there", index.c_str(), files.size());
  if (!absent.empty())
    LOGW("%s: %zu of %zu shards are not there (%s%s): their tensors are unavailable", index.c_str(), absent.size(),
         files.size(), absent[0].c_str(), absent.size() > 1 ? ", ..." : "");
}

void SafeTensors::open_gguf() {
  gguf_ = true;
  std::vector<gguf::Tensor> ts;
  size_t data_off = 0;
  gguf::parse(map_, size_, path_, meta_, ts, data_off);
  base_ = map_ + data_off;
  for (auto& g : ts) {
    TInfo t;
    t.name = g.name;
    t.shape = g.shape;
    t.offset = g.offset;
    t.nbytes = g.nbytes;
    t.gg = g.type;
    if (auto it = meta_.find("comfy.gguf.orig_shape." + g.name); it != meta_.end()) {
      std::vector<int64_t> shape;
      int64_t n = 1, m = 1;
      for (size_t a = 0; a <= it->second.size() && !it->second.empty();) {  // (empty: one number)
        size_t b = it->second.find(',', a);
        if (b == std::string::npos) b = it->second.size();
        shape.push_back(std::stoll(it->second.substr(a, b - a)));
        a = b + 1;
      }
      for (auto d : shape) n *= d;
      for (auto d : g.shape) m *= d;
      if (n == m) {
        t.shape = shape;
        if (shape.empty() || shape.back() != g.row) t.gg_row = g.row;
      } else {  // packed codes (e.g. two int4 per int8) keep their stored shape
        LOGW("%s: %s: orig_shape of %lld elements for %lld stored, ignored", path_.c_str(), g.name.c_str(),
             (long long)n, (long long)m);
      }
    }
    switch (g.type) {
      case gguf::F32: t.dt = DT::F32; break;
      case gguf::F16: t.dt = DT::F16; break;
      case gguf::BF16: t.dt = DT::BF16; break;
      case gguf::I8: t.dt = DT::I8; break;
      case gguf::I32: t.dt = DT::I32; break;
      case gguf::I64: t.dt = DT::I64; break;
      default: t.dt = DT::OTHER;
    }
    idx_[t.name] = std::move(t);
  }
  if (meta("split.no", "0") == "0") gguf_parts(ts);
  for (auto& [from, to] : gguf::hf_names(meta_, ts)) {
    if (idx_.count(to)) continue;
    TInfo t = idx_.at(from);
    t.name = to;
    t.axes = gguf::speech_turned(from, t.shape);
    idx_[to] = std::move(t);
  }
}

// a file cut in parts (gguf-split: ...-00001-of-0000N.gguf, the metadata in the first): the others' tensors as shards of this one. Then a language model's tensors are set right: shapes written
// with all of ggml's four dimensions, stacked matrices as the two they were, none left over that would change the model
void SafeTensors::gguf_parts(std::vector<gguf::Tensor>& ts) {
  const int n = std::stoi(meta("split.count", "0"));
  const std::string tail = strf("-00001-of-%05d.gguf", n);
  if (n > 1 && (std::stoi(meta("split.no", "0")) != 0 || path_.size() < tail.size() || path_.compare(path_.size() - tail.size(), tail.size(), tail) != 0))
    FAIL("%s: one of the parts of a split GGUF file (name the first, ..%s)", path_.c_str(), tail.c_str());
  for (int i = 2; i <= n; i++) {
    shards_.push_back(std::make_unique<SafeTensors>(path_.substr(0, path_.size() - tail.size()) + strf("-%05d-of-%05d.gguf", i, n)));
    SafeTensors& s = *shards_.back();
    s.shard_ = true;
    if (!s.gguf_) FAIL("%s: no GGUF file", s.path_.c_str());
    for (auto& [name, info] : s.idx_) {
      TInfo t = info;
      t.shard = i - 2;
      if (!idx_.emplace(name, t).second) FAIL("%s: %s is in another part too", s.path_.c_str(), name.c_str());
      gguf::Tensor g;
      g.name = name; g.type = t.gg; g.shape = t.shape;
      ts.push_back(std::move(g));
    }
  }
  if (!gguf::text_model(meta_)) return;
  for (auto& [name, t] : idx_)
    if (t.shape.size() == 4) while (t.shape.size() > 1 && t.shape[0] == 1) t.shape.erase(t.shape.begin());
  for (auto& g : ts) g.shape = idx_.at(g.name).shape;
  for (const gguf::Stacked& c : gguf::stacked(meta_, ts)) {
    const TInfo t = idx_.at(c.name);
    const size_t rb = gguf::row_bytes(t.gg, t.shape.back());
    TInfo a = t, b = t;
    a.name = c.a; a.shape[0] -= c.rows_b; a.nbytes = (size_t)a.shape[0] * rb;
    b.name = c.b; b.shape[0] = c.rows_b; b.nbytes = (size_t)b.shape[0] * rb; b.offset += a.nbytes;
    idx_.erase(c.name);
    for (const TInfo& x : {a, b}) {
      if (!idx_.emplace(x.name, x).second) FAIL("%s: %s beside %s", path_.c_str(), x.name.c_str(), c.name.c_str());
      gguf::Tensor g;
      g.name = x.name; g.type = x.gg; g.shape = x.shape;
      ts.push_back(std::move(g));
    }
    for (size_t i = 0; i < ts.size(); i++)
      if (ts[i].name == c.name) { ts.erase(ts.begin() + (std::ptrdiff_t)i); break; }
  }
  const std::vector<std::string> left = gguf::unknown_names(meta_, ts);
  if (!left.empty())
    FAIL("%s: %zu tensors this engine does not know (%s, ggml type %s ..): a newer kind of %s file", path_.c_str(), left.size(), left[0].c_str(), gguf::name(idx_.at(left[0]).gg),
         meta("general.architecture").c_str());
}

static const bool g_audit = [] { const char* e = getenv("KORAT_LOAD_AUDIT"); return e && atoi(e) != 0; }();
void SafeTensors::seen(const TInfo& t) const {
  if (t.turned || t.axes) FAIL("%s: %s is stored as a transpose: only its values can be read, not its bytes", path_.c_str(), t.name.c_str());
  mark(t);
}
void SafeTensors::mark(const TInfo& t) const {
  if (!g_audit || shard_) return;
  const TInfo& w = t.whole ? *t.whole : t;
  std::lock_guard<std::mutex> lk(seen_mu_);
  seen_.insert({w.shard, w.offset});
}
static std::string no_digits(const std::string& name) {
  std::string k;
  for (char c : name) {
    if (!isdigit((unsigned char)c)) k += c;
    else if (k.empty() || k.back() != '#') k += '#';
  }
  return k;
}
using Left = std::map<std::string, std::pair<int, size_t>>;  // names with their numbers as # -> how many, bytes
static std::string left_text(const Left& left) {
  std::string s;
  for (auto& [k, n] : left) s += strf("%s%s x%d (%.1f MB)", s.empty() ? "" : ", ", k.c_str(), n.first, n.second / 1e6);
  return s;
}
namespace {
// what the process read of a file through all its openings (a language model, its towers); told when the process ends
struct Books {
  struct File { std::map<size_t, std::pair<std::string, size_t>> all; std::set<size_t> read; };  // offset -> name, bytes
  std::mutex mu;
  std::map<std::string, File> files;
  ~Books() { tell(); }
  void tell() const {
    for (auto& [path, f] : files) {
      Left left;
      for (auto& [at, t] : f.all)
        if (!f.read.count(at)) left[no_digits(t.first)].first++, left[no_digits(t.first)].second += t.second;
      if (f.read.empty() || left.empty()) continue;
      Left some;  // (a line of the log holds so much)
      for (auto it = left.begin(); it != left.end();) {
        some.insert(*it);
        if (++it == left.end() || some.size() == 16) LOGW("read by nobody: %s: %s", path.c_str(), left_text(some).c_str()), some.clear();
      }
    }
  }
};
Books& all_books() { static Books b; return b; }
}  // namespace
void SafeTensors::audit(bool tell) const {
  if (!g_audit || shard_) return;
  Books& books = all_books();
  size_t all = 0, got = 0;
  Left left;
  std::lock_guard<std::mutex> lk(books.mu);
  for (auto& [name, t] : idx_) {
    if (!t.nbytes) continue;
    all += t.nbytes;
    if (t.made >= 0) {  // (in no file: what it is made of is marked as it is read)
      if (seen_.count({t.shard, t.offset})) got += t.nbytes;
      else left[no_digits(name)].first++, left[no_digits(name)].second += t.nbytes;
      continue;
    }
    std::error_code ec;
    const std::string& p = t.shard >= 0 ? shards_[t.shard]->path_ : path_;
    std::filesystem::path real = std::filesystem::weakly_canonical(p, ec);
    if (std::filesystem::is_directory(real, ec)) real /= "model.safetensors";  // (opened by its folder)
    Books::File& f = books.files[real.string()];
    f.all.try_emplace(t.offset, name, t.nbytes);
    if (seen_.count({t.shard, t.offset})) {
      got += t.nbytes;
      f.read.insert(t.offset);
      continue;
    }
    auto& n = left[no_digits(name)];
    n.first++;
    n.second += t.nbytes;
  }
  if (!tell || got < all / 4 || left.empty()) return;  // (a look at the header only)
  LOGW("never read: %s: %s", path_.c_str(), left_text(left).c_str());
}

namespace {
struct Open { std::mutex mu; std::set<const SafeTensors*> all; };
Open& open_files() { static Open* o = new Open(); return *o; }
}  // namespace
void SafeTensors::now_open() const {
  if (!g_audit) return;
  std::lock_guard<std::mutex> lk(open_files().mu);
  open_files().all.insert(this);
}
void SafeTensors::audit_open() {
  Open& o = open_files();
  std::lock_guard<std::mutex> lk(o.mu);
  for (const SafeTensors* s : o.all) s->audit(false);
  if (g_audit) all_books().tell();
}
SafeTensors::~SafeTensors() {
  audit();
  if (g_audit) {
    std::lock_guard<std::mutex> lk(open_files().mu);
    open_files().all.erase(this);
  }
  if (src_.pak) {
    os::unreserve(map_, size_);
    os::unmap(pak_map_, src_.pak->h.bytes);
  } else {
    os::unmap(map_, size_);
  }
  os::close(src_.fd_direct);
  os::close(fd_);
}

const TInfo& SafeTensors::info(const std::string& name) const {
  const TInfo* t = find(name);
  if (!t) FAIL("tensor %s not found in %s", name.c_str(), path_.c_str());
  return *t;
}
const TInfo* SafeTensors::find(const std::string& name) const {
  auto it = idx_.find(name);
  if (it != idx_.end()) return &it->second;
  if (part_idx_.empty()) return nullptr;
  it = part_idx_.find(name);
  return it == part_idx_.end() ? nullptr : &it->second;
}

void SafeTensors::split_rows(const std::string& part, const std::string& prefix, int64_t r0, int64_t n) {
  const TInfo& w = info(prefix + ".weight");
  const int64_t N = w.shape.empty() ? 0 : w.shape[0];
  if (w.shape.size() != 2 || w.gg_row || r0 < 0 || n <= 0 || r0 + n > N)
    FAIL("%s: rows [%lld, %lld) of %s cannot be read on their own", path_.c_str(), (long long)r0, (long long)(r0 + n), w.name.c_str());
  const std::string pre = prefix + ".";
  for (auto it = idx_.lower_bound(pre); it != idx_.end() && it->first.rfind(pre, 0) == 0; ++it) {
    TInfo t = it->second;
    const std::string what = it->first.substr(pre.size());
    t.name = part + "." + what;
    // (a layer's format description is text: its length may be N by chance)
    if (what != "comfy_quant" && !t.shape.empty() && t.shape[0] == N) {
      const size_t rb = t.nbytes / (size_t)N;
      t.offset += (size_t)r0 * rb;
      t.nbytes = (size_t)n * rb;
      t.shape[0] = n;
      t.whole = &it->second;
    }
    part_idx_[t.name] = std::move(t);
  }
  parts_[part] = prefix;
}

void SafeTensors::add_adapter(const std::string& path) {
  if (gguf_) FAIL("%s: an adapter goes onto a safetensors checkpoint", path_.c_str());
  auto from = std::make_shared<SafeTensors>(path);
  std::error_code ec;
  const std::filesystem::path at = std::filesystem::u8path(path), config = (std::filesystem::is_directory(at, ec) ? at : at.parent_path()) / "adapter_config.json";
  const nlohmann::json c = nlohmann::json::parse(std::ifstream(config), nullptr, false);
  if (!c.is_object() || c.value("peft_type", "") != "LORA" || !(c.value("r", 0.0) > 0) || !c.contains("lora_alpha")) FAIL("%s: no adapter_config.json of a LoRA beside it", path.c_str());
  if (c.value("use_dora", false) || c.value("fan_in_fan_out", false)) FAIL("%s: a LoRA of a kind this engine does not add", path.c_str());
  const double alpha = c["lora_alpha"].get<double>(), r = c["r"].get<double>();
  const float scale = (float)(alpha / (c.value("use_rslora", false) ? std::sqrt(r) : r));
  int n = 0;
  for (auto& kv : from->all()) {
    const std::string end = ".lora_A.weight", &k = kv.first;
    if (k.size() <= end.size() || k.compare(k.size() - end.size(), end.size(), end)) continue;
    // (base_model.model. + the name the module had when it was trained, which may lack the checkpoint's own first part)
    const std::string p = k.substr(0, k.size() - end.size()), b = p + ".lora_B.weight";
    std::string own;
    for (const char* cut : {"base_model.model.", ""})
      for (const char* first : {"", "model.", "model.language_model."})
        if (own.empty() && p.rfind(cut, 0) == 0 && has(first + p.substr(strlen(cut)) + ".weight")) own = first + p.substr(strlen(cut));
    if (own.empty() || !from->has(b)) FAIL("%s: %s changes nothing in %s", path.c_str(), k.c_str(), path_.c_str());
    const std::vector<int64_t>&w = info(own + ".weight").shape, &x = kv.second.shape, &y = from->info(b).shape;
    if (w.size() != 2 || x.size() != 2 || y.size() != 2 || x[0] != y[1] || x[1] != w[1] || y[0] != w[0])
      FAIL("%s: %s is of a model of another size than %s", path.c_str(), k.c_str(), path_.c_str());
    adapters_[own].push_back({from, k, b, scale});
    n++;
  }
  if (!n) FAIL("%s: no LoRA in it", path.c_str());
}

int SafeTensors::overlay(const std::string& path, const std::function<std::string(const std::string&)>& name) {
  auto f = std::make_unique<SafeTensors>(path);
  if (!f->shards_.empty()) FAIL("%s: in several files", path.c_str());
  f->shard_ = true;
  const int k = (int)shards_.size();
  int n = 0;
  for (auto& [own, info] : f->idx_) {
    const std::string to = name(own);
    if (to.empty()) continue;
    TInfo t = info;
    t.name = to;
    t.shard = k;
    idx_[to] = std::move(t);
    n++;
  }
  for (auto& kv : f->meta_) meta_.emplace(kv.first, kv.second);
  gguf_ |= f->gguf_;
  shards_.push_back(std::move(f));
  return n;
}

void SafeTensors::change(const std::string& linear, Adapter a) {
  adapters_[linear].push_back(std::move(a));
  keep_format_ = true;
}
void SafeTensors::make(TInfo t, Maker read) {
  t.made = (int)made_.size();
  t.shard = -1;
  t.offset = SIZE_MAX / 2 + made_.size();  // (none in the file)
  made_.push_back({std::move(read), nullptr});
  idx_[t.name] = std::move(t);
}
void SafeTensors::make_form(TInfo t, Maker read) {
  t.made = (int)made_.size();
  t.shard = -1;
  t.offset = SIZE_MAX / 2 + made_.size();
  made_.push_back({std::move(read), nullptr});
  forms_[t.name] = std::move(t);
}
void SafeTensors::make(const std::string& name, std::vector<int64_t> shape, std::function<std::vector<float>()> values) {
  TInfo t;
  t.name = name;
  t.dt = DT::F32;
  t.shape = std::move(shape);
  t.nbytes = (size_t)t.numel() * 4;
  if (gguf_) t.gg = gguf::F32;
  make(t, [values, all = t.nbytes, name](size_t off, size_t n, uint8_t* dst) {
    const std::vector<float> v = values();
    if (v.size() * 4 != all || off + n > all) FAIL("%s: %zu values made", name.c_str(), v.size());
    memcpy(dst, (const uint8_t*)v.data() + off, n);
  });
}
void SafeTensors::piece(const std::string& name, const std::string& of, int64_t r0, std::vector<int64_t> shape) {
  TInfo t = info(of);
  if (t.shape.empty()) t.shape = {1};
  if (shape.empty()) shape = {1};
  const int64_t K = t.shape.back(), N = t.numel() / K;
  t.name = name;
  t.shape = std::move(shape);
  const int64_t n = t.numel() / K;
  if (t.gg_row || t.shape.back() != K || r0 < 0 || r0 + n > N || t.made >= 0) FAIL("%s: rows %lld to %lld of %s", path_.c_str(), (long long)r0, (long long)(r0 + n), of.c_str());
  const size_t rb = t.nbytes / (size_t)N;
  t.offset += (size_t)r0 * rb;
  t.nbytes = (size_t)n * rb;
  idx_[name] = std::move(t);
}
void SafeTensors::as_gguf() {
  gguf_ = true;
  for (auto& kv : idx_)
    if (TInfo& t = kv.second; t.gg < 0) t.gg = t.dt == DT::F32 ? gguf::F32 : t.dt == DT::F16 ? gguf::F16 : t.dt == DT::BF16 ? gguf::BF16 : t.dt == DT::I8 ? gguf::I8 : t.dt == DT::I32 ? gguf::I32 : t.dt == DT::I64 ? gguf::I64 : -1;
}
void SafeTensors::read_at(const TInfo& t, size_t off, size_t n, uint8_t* dst) const {
  if (off + n > t.nbytes) FAIL("%s: bytes %zu to %zu of %zu", t.name.c_str(), off, off + n, t.nbytes);
  if (t.made >= 0) return seen(t), made_[t.made].read(off, n, dst);
  constexpr size_t kPart = 4u << 20;  // (a row of read_rows goes through one of its buffers)
  for (size_t at = 0; at < n; at += kPart) {
    RowDst d;
    d.base = dst + at;
    d.device = false;
    d.pitch = std::min(kPart, n - at);
    Uploader::get().read_rows(file(t), file_offset(t) + off + at, 1, d.pitch, d);
  }
}

void SafeTensors::add_values(const std::string& name, const std::vector<float>& v) {
  if ((int64_t)v.size() != info(name).numel()) FAIL("%s: %zu values for %s", path_.c_str(), v.size(), name.c_str());
  std::vector<float>& a = added_[name];
  a.resize(v.size(), 0.f);
  for (size_t i = 0; i < v.size(); i++) a[i] += v[i];
}

size_t SafeTensors::tail_bytes() const {
  int64_t n = 0;
  if (gguf_)
    for (auto& [name, all] : adapters_)
      for (const Adapter& a : all)
        if (a.plain()) n += a.from->info(a.a).numel() + a.from->info(a.b).numel();
  return (size_t)n * 2;
}

void SafeTensors::alias(const std::string& name, const std::string& of, int64_t r0, int64_t n) {
  auto it = idx_.find(of);
  const TInfo* w = it != idx_.end() ? &it->second : nullptr;
  if (!w)
    if (auto p = part_idx_.find(of); p != part_idx_.end()) w = &p->second;  // (an alias of an alias)
  if (!w) FAIL("%s: no tensor %s", path_.c_str(), of.c_str());
  TInfo t = *w;
  t.name = name;
  if (!t.whole) t.whole = w;
  if (n > 0) {
    const int64_t N = t.shape.empty() ? 0 : t.shape[0];
    if (t.gg_row || r0 < 0 || r0 + n > N) FAIL("%s: rows [%lld, %lld) of %s cannot be read on their own", path_.c_str(), (long long)r0, (long long)(r0 + n), of.c_str());
    const size_t rb = t.nbytes / (size_t)N;
    t.offset += (size_t)r0 * rb;
    t.nbytes = (size_t)n * rb;
    t.shape[0] = n;
  }
  part_idx_[name] = std::move(t);
}

void SafeTensors::make(const std::string& name, int64_t N, int64_t K, const std::vector<bf16_t>& v) {
  if ((int64_t)v.size() != N * K) FAIL("%s: %zu values for %s", path_.c_str(), v.size(), name.c_str());
  if (!kept_) {
    std::string dir = datapath::spill_dir();
    if (dir.empty()) dir = std::filesystem::temp_directory_path().string();
    auto f = std::unique_ptr<SafeTensors>(new SafeTensors());
    f->shard_ = true;
    f->path_ = path_ + " (made)";
    f->fd_ = os::open_anon(dir, strf("%d-%p.made", os::pid(), (void*)f.get()), false);
    if (f->fd_ < 0) FAIL("no file for made weights in %s: %s", dir.c_str(), os::error().c_str());
    f->src_.fd = f->fd_;
    kept_ = f.get();
    shards_.push_back(std::move(f));
  }
  SafeTensors& f = *kept_;
  TInfo t;
  t.name = name;
  t.dt = DT::BF16;
  t.shape = {N, K};
  t.offset = align_up(f.size_, 4096);
  t.nbytes = v.size() * 2;
  const uint8_t* p = (const uint8_t*)v.data();
  if (!os::resize(f.fd_, t.offset + t.nbytes)) FAIL("%s: %s", f.path_.c_str(), os::error().c_str());
  for (size_t done = 0; done < t.nbytes;) {
    const int64_t w = os::pwrite(f.fd_, p + done, std::min<size_t>(t.nbytes - done, 1u << 26), t.offset + done);
    if (w <= 0 && !os::interrupted()) FAIL("%s: %s", f.path_.c_str(), os::error().c_str());
    if (w > 0) done += (size_t)w;
  }
  os::unmap(f.map_, f.size_);
  f.size_ = f.src_.size = t.offset + t.nbytes;
  f.map_ = (uint8_t*)os::map(f.fd_, f.size_);
  if (!f.map_) FAIL("%s: %s", f.path_.c_str(), os::error().c_str());
  f.base_ = f.map_;
  f.small_ready_ = false, f.small_.clear(), f.small_off_.clear();
  f.idx_[name] = t;
  t.shard = (int)shards_.size() - 1;
  for (size_t i = 0; i < shards_.size(); i++)
    if (shards_[i].get() == kept_) t.shard = (int)i;
  part_idx_[name] = std::move(t);
}

void SafeTensors::alias_matrix(const std::string& name, const std::string& of) {
  alias(name, of);
  std::vector<int64_t>& s = part_idx_[name].shape;
  while (s.size() > 2 && s.back() == 1) s.pop_back();
}

const uint8_t* SafeTensors::data(const TInfo& t) const {
  seen(t);
  if (t.whole) return data(*t.whole) + (t.offset - t.whole->offset);
  if (t.made >= 0) {  // (kept: the caller has a pointer)
    std::lock_guard<std::mutex> lk(made_mu_);
    Made& m = made_[t.made];
    if (!m.all) m.all = std::make_shared<std::vector<uint8_t>>(t.nbytes), m.read(0, t.nbytes, m.all->data());
    return m.all->data();
  }
  if (t.shard >= 0) {  // the shard's own entry (its small-tensor cache is keyed by offset)
    TInfo u = t;
    u.shard = -1;
    return shards_[t.shard]->data(u);
  }
  if (t.nbytes >= kReadMin) return there(t.offset, t.nbytes);
  std::lock_guard<std::mutex> lk(small_mu_);
  if (!small_ready_) {
    small_ready_ = true;
    // (a model of small experts has gigabytes of tensors below the limit, Trinity Nano 512 KB each: they stay in the file, only smaller ones are taken together)
    small_min_ = kReadMin;
    auto all = [&] {
      size_t n = 0;
      for (auto& kv : idx_) n += kv.second.nbytes < small_min_ && kv.second.shard < 0 && kv.second.made < 0 ? kv.second.nbytes : 0;
      return n;
    };
    while (small_min_ > (16u << 10) && all() > (256u << 20)) small_min_ /= 2;
    std::vector<const TInfo*> ts;
    for (auto& kv : idx_)
      if (kv.second.nbytes < small_min_ && kv.second.shard < 0 && kv.second.made < 0) ts.push_back(&kv.second);  // (another file's, overlay, is that one's to read)
    std::sort(ts.begin(), ts.end(), [](const TInfo* a, const TInfo* b) { return a->offset < b->offset; });
    // neighbours less than 64 KB apart share a read
    std::vector<std::pair<size_t, size_t>> ranges;
    size_t total = 0;
    for (const TInfo* x : ts) {
      const size_t o = (size_t)(base_ - map_) + x->offset, e = o + x->nbytes;
      if (!ranges.empty() && o <= ranges.back().first + ranges.back().second + (64u << 10) &&
          e - ranges.back().first <= (4u << 20)) {
        const size_t grow = std::max(e, ranges.back().first + ranges.back().second) - ranges.back().first - ranges.back().second;
        ranges.back().second += grow;
        total += grow;
      } else {
        ranges.push_back({o, x->nbytes});
        total += x->nbytes;
      }
      small_off_[x->offset] = total - (ranges.back().first + ranges.back().second - o);
    }
    small_.resize(total);
    if (total) Uploader::get().read_ranges(src_, ranges, small_.data());
  }
  if (t.nbytes >= small_min_) return there(t.offset, t.nbytes);
  auto it = small_off_.find(t.offset);
  if (it == small_off_.end()) return there(t.offset, t.nbytes);  // (a piece cut out of a tensor later than that)
  return small_.data() + it->second;
}

const uint8_t* SafeTensors::there(size_t offset, size_t n) const {
  if (!src_.pak) return base_ + offset;
  const size_t at = (size_t)(base_ - map_) + offset;
  std::lock_guard<std::mutex> lk(fill_mu_);
  // (as it is in the compressed file: from its mapping, which the page cache backs)
  if (uint64_t p; pak::plain(*src_.pak, at, n, p)) {
    if (!pak_map_) pak_map_ = os::map(src_.pak->fd, src_.pak->h.bytes);
    if (!pak_map_) FAIL("cannot map %s: %s", src_.pak->path.c_str(), os::error().c_str());
    return pak_map_ + p;
  }
  size_t& have = filled_[at];
  if (have < n) {
    const size_t a = at & ~(size_t)4095, b = std::min(size_, align_up(at + n, 4096));
    if (!os::commit(map_ + a, b - a)) FAIL("no memory for %zu bytes of %s", n, path_.c_str());
    pak::read_all(*src_.pak, at, n, map_ + at);
    have = n;
  }
  return base_ + offset;
}

void SafeTensors::lies(const TInfo& t, std::string& path, int& fd, uint64_t& off) const {
  const SafeTensors& f = t.shard >= 0 ? *shards_[t.shard] : *this;
  off = file_offset(t);
  path = f.path_, fd = f.fd_;
  if (!f.src_.pak) return;
  if (!pak::plain(*f.src_.pak, off, t.nbytes, off)) FAIL("%s: %s is coded in the compressed file, its rows cannot be read one by one", f.path_.c_str(), t.name.c_str());
  path = f.src_.pak->path, fd = f.src_.pak->fd;
}

void SafeTensors::release_small() const {
  for (auto& sh : shards_) sh->release_small();
  std::lock_guard<std::mutex> lk(small_mu_);
  std::vector<uint8_t>().swap(small_);
  small_off_.clear();
  small_ready_ = false;
}

void SafeTensors::read(const TInfo& t, void* dst) const {
  if (t.made >= 0) return seen(t), made_[t.made].read(0, t.nbytes, (uint8_t*)dst);
  Uploader::get().read_file(dst, file(t), file_offset(t), t.nbytes);
}

void SafeTensors::read_rows(const TInfo& t, const RowDst& dst) const {
  if (t.shape.size() != 2) FAIL("read_rows: %s is not 2D", t.name.c_str());
  const int64_t rows = (int64_t)t.shape[0];
  Uploader::get().read_rows(file(t), file_offset(t), rows, t.nbytes / (size_t)rows, dst);
}

// OCP e4m3fn: bias 7, no infinities, S.1111.111 = NaN
static float e4m3(uint8_t b) {
  const int s = b >> 7, e = (b >> 3) & 15, m = b & 7;
  float f;
  if (e == 15 && m == 7) f = NAN;
  else if (e == 0) f = ldexpf((float)m, -9);  // subnormal: m * 2^-6 / 8
  else f = ldexpf(1.f + m / 8.f, e - 7);
  return s ? -f : f;
}

std::vector<float> SafeTensors::fp8_f32(const std::string& name) const {
  std::vector<float> v = to_f32(name);
  if (info(name).dt == DT::U8)
    for (float& x : v) x = e4m3((uint8_t)x);
  return v;
}

std::vector<float> SafeTensors::to_f32(const std::string& name) const {
  std::vector<float> v = stored_f32(name);
  auto it = added_.find(name);
  if (const TInfo* w = it == added_.end() && !added_.empty() ? info(name).whole : nullptr) it = added_.find(w->name);  // (an alias: what was added under the file's own name)
  if (it != added_.end() && it->second.size() == v.size())
    for (size_t k = 0; k < v.size(); k++) v[k] += it->second[k];
  return v;
}
std::vector<float> SafeTensors::stored_f32(const std::string& name) const {
  const TInfo& t = info(name);
  if (!t.turned) return straight_f32(t);
  TInfo s = t, whole;
  s.turned = false;
  if (t.whole) {  // (another name for it: the one it stands for is turned as well)
    whole = *t.whole;
    whole.turned = false;
    s.whole = &whole;
  }
  const std::vector<float> v = straight_f32(s);
  const size_t C = (size_t)t.shape.back(), R = v.size() / C;  // logically [R][C], in the file [C][R]
  std::vector<float> w(v.size());
  for (size_t r = 0; r < R; r++)
    for (size_t c = 0; c < C; c++) w[r * C + c] = v[c * R + r];
  return w;
}
std::vector<float> SafeTensors::straight_f32(const TInfo& t) const {
  if (t.axes) {
    TInfo as = t, whole;
    as.axes = 0;
    if (t.whole) {  // (another name for it, as in stored_f32)
      whole = *t.whole;
      whole.axes = 0;
      as.whole = &whole;
    }
    return gguf::speech_turn(straight_f32(as), t.axes, t.shape);
  }
  const int64_t n = t.numel();
  std::vector<float> v(n);
  if (t.dt == DT::F32) {
    if (t.nbytes >= kReadMin || t.made >= 0) read(t, v.data());
    else memcpy(v.data(), data(t), t.nbytes);
    return v;
  }
  std::vector<uint8_t> raw;
  const uint8_t* p = t.nbytes < kReadMin ? data(t) : nullptr;
  if (t.nbytes >= kReadMin) {
    raw.resize(t.nbytes);
    read(t, raw.data());
    p = raw.data();
  }
  switch (t.dt) {
    case DT::BF16: for (int64_t i = 0; i < n; i++) v[i] = bf2f(((const uint16_t*)p)[i]); break;
    case DT::F16: for (int64_t i = 0; i < n; i++) v[i] = half2f(((const uint16_t*)p)[i]); break;
    case DT::I8: for (int64_t i = 0; i < n; i++) v[i] = ((const int8_t*)p)[i]; break;
    case DT::U8: for (int64_t i = 0; i < n; i++) v[i] = p[i]; break;
    case DT::I32: for (int64_t i = 0; i < n; i++) v[i] = (float)((const int32_t*)p)[i]; break;
    case DT::I64: for (int64_t i = 0; i < n; i++) v[i] = (float)((const int64_t*)p)[i]; break;  // (Qwen-Image-Lightning's alphas)
    case DT::F8E4M3:
      for (int64_t i = 0; i < n; i++) v[i] = e4m3(p[i]);
      break;
    default:
      if (t.gg >= 0 && gguf::info(t.gg).name) {  // stored rows (blocks never cross one) split over up to 8 threads
        const int64_t row = t.gg_row ? t.gg_row : (t.shape.empty() ? n : t.shape.back());
        const int64_t rows = row ? n / row : 0;
        const size_t rbytes = gguf::row_bytes(t.gg, row);
        const int T = (int)std::min<int64_t>(8, std::max<int64_t>(1, n >> 20));
        std::vector<std::thread> th;
        for (int k = 0; k < T; k++)
          th.emplace_back([&, k] {
            for (int64_t r = rows * k / T; r < rows * (k + 1) / T; r++)
              gguf::dequant_row(t.gg, p + r * rbytes, v.data() + r * row, row);
          });
        for (auto& x : th) x.join();
        break;
      }
      FAIL("to_f32: unsupported dtype for %s", t.name.c_str());
  }
  return v;
}

std::string SafeTensors::str_u8(const std::string& name) const {
  const TInfo& t = info(name);
  return std::string((const char*)data(t), t.nbytes);
}

DBuf SafeTensors::upload_raw(const std::string& name) const {
  const TInfo& t = info(name);
  DBuf b(t.nbytes, false);
  if (t.made >= 0) {
    std::vector<uint8_t> h(t.nbytes);
    read(t, h.data());
    Uploader::get().copy(b.get(), h.data(), h.size());
    Uploader::get().flush();
    return b;
  }
  Uploader::get().copy_file(b.get(), file(t), file_offset(t), t.nbytes);
  return b;
}

DBuf SafeTensors::upload_bf16(const std::string& name) const {
  const TInfo& t = info(name);
  if (t.dt == DT::BF16) return upload_raw(name);
  if (t.dt == DT::F16) {  // (one host thread took 2.2 s a GB: Wan 2.2, whose files are fp16)
    DBuf b = upload_raw(name);
    Uploader::get().flush();
    kern::f16_to_bf16(b.as<uint16_t>(), (int64_t)t.nbytes / 2, st_main());
    sync();
    return b;
  }
  if (t.dt == DT::F32 && t.nbytes >= kReadMin && !t.gg_row) {  // (on the host 3 s a GB: the makers' own files of Z-Image Turbo are fp32)
    const size_t n = (size_t)t.numel(), piece = std::min<size_t>(n, 64u << 20);
    DBuf b(n * 2, false), x(piece * 4);
    for (size_t i = 0; i < n; i += piece) {
      const size_t m = std::min(piece, n - i);
      Uploader::get().copy_file(x.get(), file(t), file_offset(t) + i * 4, m * 4);
      Uploader::get().flush();
      kern::f32_to_bf16(x.as<float>(), b.as<uint16_t>() + i, (int64_t)m, st_main());
      sync();
    }
    return b;
  }
  if (t.made >= 0 && t.gg == gguf::BF16 && !added_.count(name)) {  // (models/stored_forms.h: whole rows at a time)
    const size_t rb = (size_t)t.shape.back() * 2, most = std::max<size_t>(1, (64u << 20) / rb) * rb;
    DBuf b(t.nbytes, false);
    std::vector<uint8_t> h(std::min(most, t.nbytes));
    for (size_t off = 0; off < t.nbytes; off += h.size()) {
      const size_t n = std::min(h.size(), t.nbytes - off);
      read_at(t, off, n, h.data());
      Uploader::get().copy(b.as<uint8_t>() + off, h.data(), n);
    }
    Uploader::get().flush();
    return b;
  }
  auto f = to_f32(name);
  std::vector<uint16_t> h(f.size());
  for (size_t i = 0; i < f.size(); i++) h[i] = f2bf(f[i]);
  DBuf b(h.size() * 2, false);
  Uploader::get().copy(b.get(), h.data(), h.size() * 2);
  Uploader::get().flush();
  return b;
}

DBuf SafeTensors::upload_f32(const std::string& name) const {
  auto f = to_f32(name);
  DBuf b(f.size() * 4, false);
  Uploader::get().copy(b.get(), f.data(), f.size() * 4);
  Uploader::get().flush();
  return b;
}

}  // namespace korat
