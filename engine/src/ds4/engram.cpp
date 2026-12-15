#include "ds4/engram.h"
#include <fstream>
#include <algorithm>
#include <atomic>
#include <cstring>
#include <thread>
#include <nlohmann/json.hpp>
#include "core/common.h"
#include "core/os.h"

namespace korat::ds4 {

using json = nlohmann::json;

Engram::Engram(const std::string& path, const Ckpt& ck, const Config& c) {
  std::ifstream f(path);
  if (!f) FAIL("engram: cannot open %s (export it with tools/ref/ds4_ref.py export-engram)", path.c_str());
  json j = json::parse(f);
  layer_ids_ = j.at("layer_ids").get<std::vector<int>>();
  if (layer_ids_ != c.engram_layers) FAIL("engram: layer ids differ from the config");
  token_map_ = j.at("token_map").get<std::vector<int32_t>>();
  pad_ = j.at("pad_id");
  const int L = (int)layer_ids_.size();
  for (auto& r : j.at("multipliers"))
    for (auto& v : r) mult_.push_back(v.get<int64_t>());
  for (auto& r : j.at("primes"))
    for (auto& q : r)
      for (auto& v : q) primes_.push_back(v.get<int64_t>());
  for (auto& r : j.at("offsets"))
    for (auto& v : r) offs_.push_back(v.get<int64_t>());
  if ((int)mult_.size() != L * 4 || (int)primes_.size() != L * 24 || (int)offs_.size() != L * 24)
    FAIL("engram: table shapes (mult %zu primes %zu offsets %zu)", mult_.size(), primes_.size(), offs_.size());
  ck_ = &ck;
}

void Engram::open_table(int li) {
  if (tabs_.empty()) tabs_.resize(layer_ids_.size());
  if (tabs_[li].fd_w >= 0) return;
  const Ckpt& ck = *ck_;
  {
    const std::string p = strf("layers.%d.engram.embed.", layer_ids_[li]);
    Tab t;
    const SafeTensors& fw = ck.file(p + "weight");
    const SafeTensors& fs = ck.file(p + "scale");
    const TInfo& iw = fw.info(p + "weight");
    const TInfo& is = fs.info(p + "scale");
    if (iw.shape.size() != 2 || iw.shape[1] != kDim || is.shape[1] != kDim / 32) FAIL("engram: table shape");
    t.rows = iw.shape[0];
    t.fd_w = os::open_read(fw.path());
    t.fd_s = os::open_read(fs.path());
    if (t.fd_w < 0 || t.fd_s < 0) FAIL("engram: open %s", fw.path().c_str());
    // rows are read at random: no readahead (each 264-byte row would otherwise pull up to read_ahead_kb)
    os::advise(t.fd_w, 0, 0, os::Advice::Random);
    os::advise(t.fd_s, 0, 0, os::Advice::Random);
    t.off_w = fw.file_offset(iw);
    t.off_s = fs.file_offset(is);
    tabs_[li] = t;
  }
}

Engram::~Engram() {
  for (auto& t : tabs_) {
    os::close(t.fd_w);
    os::close(t.fd_s);
  }
}

int Engram::index_of(int layer) const {
  for (size_t i = 0; i < layer_ids_.size(); i++)
    if (layer_ids_[i] == layer) return (int)i;
  return -1;
}

void Engram::hash(const int* tokens, int T, std::vector<int64_t>& ids) {
  const int L = (int)layer_ids_.size();
  const int start = (int)hist_.size();
  for (int i = 0; i < T; i++) {
    const int t = tokens[i];
    hist_.push_back(t >= 0 && t < (int)token_map_.size() ? token_map_[t] : token_map_[pad_]);
  }
  ids.assign((size_t)T * L * kCols, 0);
  for (int i = 0; i < T; i++) {
    const int p = start + i;
    int64_t tok[4];
    bool blocked = false;
    for (int s = 0; s < 4; s++) {
      blocked = blocked || p < s;
      tok[s] = blocked ? pad_ : hist_[p - s];
    }
    for (int li = 0; li < L; li++) {
      const int64_t* m = &mult_[li * 4];
      uint64_t roll = (uint64_t)(tok[0] * m[0]);
      for (int n = 1; n < 4; n++) {
        roll ^= (uint64_t)(tok[n] * m[n]);
        for (int h = 0; h < 8; h++) {
          const int col = (n - 1) * 8 + h;
          const uint64_t pr = (uint64_t)primes_[li * 24 + col];
          ids[((size_t)i * L + li) * kCols + col] = (int64_t)(roll % pr) + offs_[li * 24 + col];
        }
      }
    }
  }
}

void Engram::read_rows(int li, const int64_t* ids, int64_t stride, int n, uint8_t* w, uint8_t* s) {
  open_table(li);
  const Tab& t = tabs_[li];
  if (n <= 0) return;
  // each distinct row once, in table order (repeated n-grams share rows; neighbours may share a page)
  std::vector<std::pair<int64_t, int>> ord(n);
  for (int i = 0; i < n; i++) ord[i] = {ids[(int64_t)i * stride], i};
  std::sort(ord.begin(), ord.end());
  std::vector<int> first;  // index into ord of each distinct row
  for (int i = 0; i < n; i++)
    if (i == 0 || ord[i].first != ord[i - 1].first) first.push_back(i);
  const int nu = (int)first.size();
  // random 4 KiB reads, latency-bound: many in flight (cold rows come from NVMe)
  const int nth = std::min(64, nu);
  std::vector<std::thread> th;
  std::atomic<int> bad{0};
  for (int k = 0; k < nth; k++)
    th.emplace_back([&, k] {
      for (int u = k; u < nu; u += nth) {
        const int64_t r = ord[first[u]].first;
        const int i = ord[first[u]].second;
        if (r < 0 || r >= t.rows) { bad++; continue; }
        if (os::pread(t.fd_w, w + (size_t)i * kDim, kDim, t.off_w + (size_t)r * kDim) != kDim) bad++;
        if (os::pread(t.fd_s, s + (size_t)i * (kDim / 32), kDim / 32, t.off_s + (size_t)r * (kDim / 32)) != kDim / 32)
          bad++;
      }
    });
  for (auto& x : th) x.join();
  if (bad) FAIL("engram: %d bad row reads", bad.load());
  for (int u = 0; u < nu; u++) {  // the repeats
    const int e = u + 1 < nu ? first[u + 1] : n, i0 = ord[first[u]].second;
    for (int q = first[u] + 1; q < e; q++) {
      const int i = ord[q].second;
      memcpy(w + (size_t)i * kDim, w + (size_t)i0 * kDim, kDim);
      memcpy(s + (size_t)i * (kDim / 32), s + (size_t)i0 * (kDim / 32), kDim / 32);
    }
  }
}

}  // namespace korat::ds4
