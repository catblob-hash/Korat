#include "runtime/datapath/codec/x16.h"
#include <filesystem>
#include "core/os.h"
#include <algorithm>
#include <array>
#include <atomic>
#include <cstring>
#include <thread>
#include "core/common.h"

namespace korat::x16 {

static inline uint32_t E_of(uint16_t v) { return (v >> 7) & 0xff; }
static inline uint8_t SM_of(uint16_t v) { return (uint8_t)(((v >> 8) & 0x80) | (v & 0x7f)); }
static inline uint16_t compose(uint32_t e, uint8_t sm) { return (uint16_t)(((sm & 0x80) << 8) | (e << 7) | (sm & 0x7f)); }

void exp_hist(const uint16_t* x, size_t n, uint64_t hist[256]) {
  for (size_t i = 0; i < n; i++) hist[E_of(x[i])]++;
}

Table make_table(const uint64_t hist[256]) {
  Table t{};
  uint64_t tot = 0;
  int present = 0;
  for (int s = 0; s < 256; s++) {
    tot += hist[s];
    present += hist[s] > 0;
  }
  if (present == 0) {
    t.freq[0] = kProbScale - 1;
    t.freq[1] = 1;
  } else if (present == 1) {
    int s = 0;
    while (!hist[s]) s++;
    t.freq[s] = kProbScale - 1;
    t.freq[(s + 1) & 255] = 1;
  } else {
    int64_t sum = 0;
    for (int s = 0; s < 256; s++) {
      if (!hist[s]) continue;
      uint64_t f = (uint64_t)((double)hist[s] * kProbScale / (double)tot + 0.5);
      t.freq[s] = (uint16_t)std::max<uint64_t>(1, std::min<uint64_t>(f, kProbScale - 1));
      sum += t.freq[s];
    }
    // fix the sum: move counts where the cost per unit is smallest (largest frequencies first)
    std::vector<int> ord;
    for (int s = 0; s < 256; s++)
      if (hist[s]) ord.push_back(s);
    std::sort(ord.begin(), ord.end(), [&](int a, int b) { return hist[a] > hist[b]; });
    size_t i = 0;
    while (sum != (int64_t)kProbScale) {
      const int s = ord[i % ord.size()];
      if (sum < (int64_t)kProbScale && t.freq[s] < kProbScale - 1) { t.freq[s]++; sum++; }
      else if (sum > (int64_t)kProbScale && t.freq[s] > 1) { t.freq[s]--; sum--; }
      i++;
    }
  }
  t.cum[0] = 0;
  for (int s = 0; s < 256; s++) t.cum[s + 1] = (uint16_t)(t.cum[s] + t.freq[s]);
  return t;
}

std::vector<uint32_t> make_lut(const Table& t) {
  std::vector<uint32_t> lut(kProbScale);
  for (int s = 0; s < 256; s++)
    for (uint32_t k = t.cum[s]; k < (uint32_t)t.cum[s] + t.freq[s]; k++)
      lut[k] = (uint32_t)s | ((uint32_t)t.freq[s] << 8) | ((k - t.cum[s]) << 20);
  return lut;
}

void encode_block(const uint16_t* x, int n, const Table& t, std::vector<uint8_t>& out) {
  uint32_t st[kLanes];
  for (auto& v : st) v = kL;
  std::vector<uint16_t> w;
  w.reserve(n / 4);
  for (int i = n - 1; i >= 0; i--) {
    const int j = i & (kLanes - 1);
    const uint32_t s = E_of(x[i]), f = t.freq[s], c = t.cum[s];
    if (!f) FAIL("x16: symbol %u not in table", s);
    const uint32_t xm = f << 20;
    if (st[j] >= xm) {
      w.push_back((uint16_t)(st[j] & 0xffff));
      st[j] >>= 16;
    }
    st[j] = ((st[j] / f) << kProbBits) + (st[j] % f) + c;
  }
  std::reverse(w.begin(), w.end());
  const bool raw = w.size() > (size_t)n / 4;
  const size_t o = out.size();
  const size_t payload = raw ? (size_t)n : w.size() * 2;
  out.resize(o + align_up(kHdr + (size_t)n + payload, 16), 0);
  uint8_t* p = out.data() + o;
  const uint32_t nw = raw ? 0 : (uint32_t)w.size(), flags = raw ? 1u : 0u;
  memcpy(p, &nw, 4);
  memcpy(p + 4, &flags, 4);
  memcpy(p + 8, st, 4 * kLanes);
  uint8_t* sm = p + kHdr;
  for (int i = 0; i < n; i++) sm[i] = SM_of(x[i]);
  if (raw)
    for (int i = 0; i < n; i++) sm[n + i] = (uint8_t)E_of(x[i]);
  else
    memcpy(sm + n, w.data(), w.size() * 2);
}

void decode_block(const uint8_t* blk, int n, const Table& t, uint16_t* out) {
  std::vector<uint32_t> lut = make_lut(t);
  decode_block_lut(blk, n, lut.data(), out);
}

void decode_block_lut(const uint8_t* blk, int n, const uint32_t* lut, uint16_t* out) {
  uint32_t nw, flags, st[kLanes];
  memcpy(&nw, blk, 4);
  memcpy(&flags, blk + 4, 4);
  memcpy(st, blk + 8, 4 * kLanes);
  const uint8_t* sm = blk + kHdr;
  if (flags & 1) {
    for (int i = 0; i < n; i++) out[i] = compose(sm[n + i], sm[i]);
    return;
  }
  const uint16_t* w = (const uint16_t*)(sm + n);
  uint32_t p = 0;
  for (int t0 = 0; t0 < n; t0 += kLanes) {
    for (int j = 0; j < kLanes; j++) {
      const uint32_t e = lut[st[j] & (kProbScale - 1)];
      st[j] = ((e >> 8) & 0xfff) * (st[j] >> kProbBits) + (e >> 20);
      out[t0 + j] = compose(e & 0xff, sm[t0 + j]);
    }
    for (int j = 0; j < kLanes; j++)
      if (st[j] < kL) {
        if (p >= nw) FAIL("x16: stream overrun");
        st[j] = (st[j] << 16) | w[p++];
      }
  }
  if (p != nw) FAIL("x16: %u of %u words used", p, nw);
}

static void pwrite_all(int fd, const void* p, size_t n, size_t off) {
  const uint8_t* b = (const uint8_t*)p;
  while (n) {
    const int64_t r = os::pwrite(fd, b, n, off);
    if (r <= 0) FAIL("x16: write failed");
    b += r;
    n -= r;
    off += r;
  }
}
static void pread_all(int fd, void* p, size_t n, size_t off) {
  uint8_t* b = (uint8_t*)p;
  while (n) {
    const int64_t r = os::pread(fd, b, n, off);
    if (r <= 0) FAIL("x16: read failed");
    b += r;
    n -= r;
    off += r;
  }
}

size_t write_file(const std::string& path, const uint16_t* x, size_t n, const std::vector<int64_t>& shape, int group_blocks,
                  int threads, int block) {
  if (n % kLanes) FAIL("x16: %zu elements not a multiple of 32", n);
  uint64_t hist[256] = {};
  {
    std::vector<std::array<uint64_t, 256>> hs(threads);
    std::vector<std::thread> th;
    for (int k = 0; k < threads; k++)
      th.emplace_back([&, k] {
        hs[k].fill(0);
        const size_t a = n * k / threads, b = n * (k + 1) / threads;
        exp_hist(x + a, b - a, hs[k].data());
      });
    for (auto& t : th) t.join();
    for (auto& h : hs)
      for (int s = 0; s < 256; s++) hist[s] += h[s];
  }
  const Table tab = make_table(hist);
  const size_t nb = (n + block - 1) / block;
  std::vector<std::vector<uint8_t>> enc(nb);
  {
    std::atomic<size_t> next{0};
    std::vector<std::thread> th;
    for (int k = 0; k < threads; k++)
      th.emplace_back([&] {
        for (size_t b; (b = next.fetch_add(1)) < nb;) {
          const size_t a = b * block, m = std::min<size_t>(block, n - a);
          encode_block(x + a, (int)m, tab, enc[b]);
        }
      });
    for (auto& t : th) t.join();
  }
  FileHeader h{};
  memcpy(h.magic, "MWX16v1", 8);
  h.n_elems = n;
  h.block_elems = block;
  h.n_blocks = (uint32_t)nb;
  h.n_tables = 1;
  h.group_blocks = group_blocks > 0 ? group_blocks : (uint32_t)nb;
  h.ndim = (uint32_t)shape.size();
  for (size_t i = 0; i < shape.size() && i < 4; i++) h.shape[i] = shape[i];
  const size_t meta = sizeof(h) + 256 * 2 + align_up(nb, 8) + (nb + 1) * 8;
  h.data_off = align_up(meta, 4096);
  std::vector<uint64_t> boff(nb + 1);
  uint64_t off = 0;
  for (size_t b = 0; b < nb; b++) {
    if (group_blocks > 0 && b % group_blocks == 0) off = align_up(off, 4096);
    boff[b] = off;
    off += enc[b].size();
  }
  boff[nb] = off;
  const std::string tmp = path + ".tmp";
  int fd = os::create(tmp);
  if (fd < 0) FAIL("x16: cannot create %s", tmp.c_str());
  std::vector<uint8_t> m(h.data_off, 0);
  memcpy(m.data(), &h, sizeof(h));
  memcpy(m.data() + sizeof(h), tab.freq, 512);
  memcpy(m.data() + sizeof(h) + 512 + align_up(nb, 8), boff.data(), (nb + 1) * 8);
  pwrite_all(fd, m.data(), m.size(), 0);
  for (size_t b = 0; b < nb; b++) pwrite_all(fd, enc[b].data(), enc[b].size(), h.data_off + boff[b]);
  const bool ok = os::resize(fd, h.data_off + off) && os::flush(fd);
  os::close(fd);
  if (!ok) FAIL("x16: write %s", tmp.c_str());
  std::error_code ec;
  std::filesystem::rename(tmp, path, ec);  // replaces an existing file on every OS
  if (ec) FAIL("x16: rename %s", path.c_str());
  return h.data_off + off;
}

void File::open(const std::string& p) {
  path = p;
  fd = os::open_read(p);
  if (fd < 0) FAIL("x16: cannot open %s", p.c_str());
  pread_all(fd, &h, sizeof(h), 0);
  if (memcmp(h.magic, "MWX16v1", 8)) FAIL("x16: %s: bad magic", p.c_str());
  tables.resize(h.n_tables);
  for (uint32_t t = 0; t < h.n_tables; t++) {
    uint16_t f[256];
    pread_all(fd, f, 512, sizeof(h) + 512 * t);
    uint64_t hist[256];
    for (int s = 0; s < 256; s++) hist[s] = f[s];
    Table tb{};
    memcpy(tb.freq, f, 512);
    tb.cum[0] = 0;
    for (int s = 0; s < 256; s++) tb.cum[s + 1] = (uint16_t)(tb.cum[s] + tb.freq[s]);
    tables[t] = tb;
  }
  const size_t nb = h.n_blocks;
  btab.assign(nb, 0);
  boff.resize(nb + 1);
  pread_all(fd, boff.data(), (nb + 1) * 8, sizeof(h) + 512 * h.n_tables + align_up(nb, 8));
}
File::~File() { os::close(fd); }
uint64_t File::group_end(int g) const {
  const size_t b = std::min<size_t>((size_t)(g + 1) * h.group_blocks, h.n_blocks);
  return boff[b];
}
int File::block_n(int b) const {
  const size_t a = (size_t)b * h.block_elems;
  return (int)std::min<size_t>(h.block_elems, h.n_elems - a);
}

std::vector<uint16_t> decode_file(const File& f) {
  std::vector<uint8_t> data(f.boff.back());
  pread_all(f.fd, data.data(), data.size(), f.h.data_off);
  std::vector<uint16_t> out(f.h.n_elems);
  std::atomic<size_t> next{0};
  std::vector<std::thread> th;
  const int nt = std::max(1u, std::thread::hardware_concurrency() / 2);
  for (int k = 0; k < nt; k++)
    th.emplace_back([&] {
      for (size_t b; (b = next.fetch_add(1)) < f.h.n_blocks;)
        decode_block(data.data() + f.boff[b], f.block_n((int)b), f.tables[f.btab[b]], out.data() + b * f.h.block_elems);
    });
  for (auto& t : th) t.join();
  return out;
}

}  // namespace korat::x16
