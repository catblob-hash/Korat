#include "core/safetensors.h"
#include "core/gguf.h"
#include "core/pth.h"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <thread>
#include "core/os.h"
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
  std::string index, single;
  int nsingle = 0;
  std::error_code ec;
  for (const auto& e : std::filesystem::directory_iterator(dir, ec)) {
    const std::string n = e.path().filename().string();
    auto ends = [&](const char* suf) { const size_t k = strlen(suf); return n.size() > k && n.compare(n.size() - k, k, suf) == 0; };
    if (ends(".safetensors.index.json")) index = dir + "/" + n;
    else if (ends(".safetensors")) { single = dir + "/" + n; nsingle++; }
  }
  if (!index.empty()) return index;
  if (nsingle == 1) return single;
  FAIL("%s: no .safetensors.index.json and %d .safetensors files", dir.c_str(), nsingle);
}

SafeTensors::SafeTensors(const std::string& path) : path_(path) {
  std::string file = path;
  std::error_code ec;
  if (std::filesystem::is_directory(path, ec)) file = resolve_folder(path);
  if (file.size() > 11 && file.compare(file.size() - 11, 11, ".index.json") == 0) {
    open_index(file);
    return;
  }
  fd_ = os::open_read(file);
  if (fd_ < 0) FAIL("cannot open %s: %s", file.c_str(), os::error().c_str());
  size_ = os::size(fd_);
  src_.fd = fd_;
  src_.fd_direct = os::open_read(file, true);  // -1: file system without direct I/O
  src_.size = size_;
  map_ = (uint8_t*)os::map(fd_, size_);
  if (!map_) FAIL("cannot map %s: %s", file.c_str(), os::error().c_str());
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
    t.dt = parse_dt((*it)["dtype"].get<std::string>());
    for (auto& s : (*it)["shape"]) t.shape.push_back(s.get<int64_t>());
    auto off = (*it)["data_offsets"];
    t.offset = off[0].get<size_t>();
    t.nbytes = off[1].get<size_t>() - t.offset;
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
    std::error_code fe;
    if (!std::filesystem::exists(dir + files[i], fe)) {
      absent.push_back(files[i]);
      continue;
    }
    shards_.push_back(std::make_unique<SafeTensors>(dir + files[i]));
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
      for (size_t a = 0; a <= it->second.size();) {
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
  for (auto& [from, to] : gguf::hf_names(meta_, ts)) {
    if (idx_.count(to)) continue;
    TInfo t = idx_.at(from);
    t.name = to;
    idx_[to] = std::move(t);
  }
}

SafeTensors::~SafeTensors() {
  os::unmap(map_, size_);
  os::close(src_.fd_direct);
  os::close(fd_);
}

const TInfo& SafeTensors::info(const std::string& name) const {
  auto it = idx_.find(name);
  if (it == idx_.end()) FAIL("tensor %s not found in %s", name.c_str(), path_.c_str());
  return it->second;
}
const TInfo* SafeTensors::find(const std::string& name) const {
  auto it = idx_.find(name);
  return it == idx_.end() ? nullptr : &it->second;
}

const uint8_t* SafeTensors::data(const TInfo& t) const {
  if (t.shard >= 0) {  // the shard's own entry (its small-tensor cache is keyed by offset)
    TInfo u = t;
    u.shard = -1;
    return shards_[t.shard]->data(u);
  }
  if (t.nbytes >= kReadMin) return base_ + t.offset;
  std::lock_guard<std::mutex> lk(small_mu_);
  if (!small_ready_) {
    small_ready_ = true;
    std::vector<const TInfo*> ts;
    for (auto& kv : idx_)
      if (kv.second.nbytes < kReadMin) ts.push_back(&kv.second);
    std::sort(ts.begin(), ts.end(), [](const TInfo* a, const TInfo* b) { return a->offset < b->offset; });
    // neighbours less than 64 KB apart share a read
    std::vector<std::pair<size_t, size_t>> ranges;
    size_t total = 0;
    for (const TInfo* x : ts) {
      const size_t o = file_offset(*x), e = o + x->nbytes;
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
  auto it = small_off_.find(t.offset);
  if (it == small_off_.end()) FAIL("%s: tensor not in this file", t.name.c_str());
  return small_.data() + it->second;
}

void SafeTensors::release_small() const {
  for (auto& sh : shards_) sh->release_small();
  std::lock_guard<std::mutex> lk(small_mu_);
  std::vector<uint8_t>().swap(small_);
  small_off_.clear();
  small_ready_ = false;
}

void SafeTensors::read(const TInfo& t, void* dst) const {
  Uploader::get().read_file(dst, file(t), file_offset(t), t.nbytes);
}

void SafeTensors::read_rows(const TInfo& t, const RowDst& dst) const {
  if (t.shape.size() != 2) FAIL("read_rows: %s is not 2D", t.name.c_str());
  const int64_t rows = (int64_t)t.shape[0];
  Uploader::get().read_rows(file(t), file_offset(t), rows, t.nbytes / (size_t)rows, dst);
}

std::vector<float> SafeTensors::to_f32(const std::string& name) const {
  const TInfo& t = info(name);
  const int64_t n = t.numel();
  std::vector<float> v(n);
  if (t.dt == DT::F32) {
    if (t.nbytes >= kReadMin) read(t, v.data());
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
    case DT::F8E4M3:
      for (int64_t i = 0; i < n; i++) {  // OCP e4m3fn: bias 7, no infinities, S.1111.111 = NaN
        const uint8_t b = p[i];
        const int s = b >> 7, e = (b >> 3) & 15, m = b & 7;
        float f;
        if (e == 15 && m == 7) f = NAN;
        else if (e == 0) f = ldexpf((float)m, -9);  // subnormal: m * 2^-6 / 8
        else f = ldexpf(1.f + m / 8.f, e - 7);
        v[i] = s ? -f : f;
      }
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
      FAIL("to_f32: unsupported dtype for %s", name.c_str());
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
  Uploader::get().copy_file(b.get(), file(t), file_offset(t), t.nbytes);
  return b;
}

DBuf SafeTensors::upload_bf16(const std::string& name) const {
  const TInfo& t = info(name);
  if (t.dt == DT::BF16) return upload_raw(name);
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
