// wz: lossless compression of model files in every common weight-quantisation format (see wz.h, README.md).
//
//   wz scan SRC                              tensors, their detected format (label) and coding
//   wz test SRC [opts]                       encode every tensor in memory, verify (CPU, --gpu), per-format table
//        --mode exact|value|both (default both)  --names S  --labels A,B  --max-mb N (source MB per label)
//        --tier nvme|stream|busy  --threads T  --gpu  --bench R (batched GPU decode per label, R timed runs)
//   wz pack SRC OUT.wz [--exact] [--tier ...] [--threads T] [--no-verify] [--quiet]
//   wz unpack IN.wz OUT [--threads T]
//   wz verify IN.wz SRC [--threads T] [--gpu]   decode everything, compare with the source (value mode: canonical
//                                             zeros only where the archive says so, values equal everywhere)
//   wz stats IN.wz                           per-format sizes of an archive
//   wz dump SRC OUT --label L [--max-mb N]   raw source bytes of the tensors with this label (baselines: zstd ...)
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <memory>
#include <string>
#include <vector>
#include "runtime/datapath/codec/ggz/ggz_gpu.h"
#include "runtime/datapath/codec/wz/wz.h"

using namespace korat;

#define CK(x)                                                                                                       \
  do {                                                                                                              \
    hipError_t e_ = (x);                                                                                            \
    if (e_ != hipSuccess) { fprintf(stderr, "HIP %s at %s:%d\n", hipGetErrorString(e_), __FILE__, __LINE__); exit(1); } \
  } while (0)

namespace {

double now_s() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

std::vector<std::string> split(const std::string& s) {
  std::vector<std::string> v;
  size_t a = 0;
  while (a <= s.size()) {
    size_t b = s.find(',', a);
    if (b == std::string::npos) b = s.size();
    if (b > a) v.push_back(s.substr(a, b - a));
    a = b + 1;
  }
  return v;
}

struct Map {
  int fd = -1;
  const uint8_t* p = nullptr;
  size_t size = 0;
  explicit Map(const std::string& path) {
    fd = open(path.c_str(), O_RDONLY | O_CLOEXEC);
    if (fd < 0) { perror(path.c_str()); exit(1); }
    struct stat sb;
    fstat(fd, &sb);
    size = (size_t)sb.st_size;
    p = (const uint8_t*)mmap(nullptr, size, PROT_READ, MAP_SHARED, fd, 0);
    if (p == MAP_FAILED) { perror("mmap"); exit(1); }
  }
  ~Map() {
    munmap((void*)p, size);
    close(fd);
  }
};

ggz::Tier parse_tier(const std::string& s) {
  if (s == "nvme") return ggz::Tier::kNvme;
  if (s == "stream") return ggz::Tier::kRamStream;
  if (s == "busy") return ggz::Tier::kRamStreamBusy;
  if (s == "vram") return ggz::Tier::kVram;
  fprintf(stderr, "unknown tier %s\n", s.c_str());
  exit(2);
}

// ---------------- GPU batch: many coded tensors, one launch ----------------
struct GItem {
  const uint8_t* chunks = nullptr;  // host: the region's chunk area
  size_t chunk_bytes = 0;
  std::vector<uint64_t> choff;
  ggz::Plan plan;
  std::vector<uint32_t> lut;
  int pbits = ggz::kProbBits;
  uint64_t nunits = 0;
  uint32_t L = 0;
  const uint8_t* expect = nullptr;  // nunits * bsz bytes
  std::shared_ptr<std::vector<uint8_t>> keep;  // owns region / expected bytes when they are not in a mapping
  std::shared_ptr<std::vector<uint8_t>> keep2;
  std::string name;
};
struct GResult {
  bool ok = true;
  double raw = 0, ms = 0;
  int bad_tensors = 0;
};

hipStream_t g_st = nullptr;
hipEvent_t g_e0, g_e1;
void gpu_init() {
  if (g_st) return;
  CK(hipSetDevice(0));
  CK(hipStreamCreateWithFlags(&g_st, hipStreamNonBlocking));
  CK(hipEventCreate(&g_e0));
  CK(hipEventCreate(&g_e1));
  atexit([] {
    (void)hipStreamSynchronize(g_st);
    (void)hipEventDestroy(g_e0);
    (void)hipEventDestroy(g_e1);
    (void)hipStreamDestroy(g_st);
  });
}

GResult gpu_batch(std::vector<GItem>& K, int bench, bool quiet) {
  GResult r;
  if (K.empty()) return r;
  gpu_init();
  int mm = 0, mb = 0;
  for (auto& k : K) {
    mm = std::max(mm, k.plan.nmodels);
    mb = std::max(mb, k.plan.bsz);
  }
  const ggz::Launch lc = ggz::launch_for(mm, mb, K[0].pbits);  // callers batch by precision
  size_t csz = 0, osz = 0, lsz = 0, nj = 0;
  for (auto& k : K) {
    csz += (k.chunk_bytes + 255) & ~(size_t)255;
    osz += (k.nunits * k.plan.bsz + 255) & ~(size_t)255;
    lsz += k.lut.size();
    nj += (k.choff.size() - 1 + lc.waves - 1) / lc.waves * lc.waves;
  }
  uint8_t *dc, *dout;
  uint32_t *dl, *derr;
  ggz::GTensor* dt;
  ggz::GJob* dj;
  CK(hipMalloc(&dc, csz + 8192));
  CK(hipMalloc(&dout, osz));
  CK(hipMalloc(&dl, lsz * 4));
  CK(hipMalloc(&dt, K.size() * sizeof(ggz::GTensor)));
  CK(hipMalloc(&dj, nj * sizeof(ggz::GJob)));
  CK(hipMalloc(&derr, 4));
  std::vector<ggz::GTensor> gts;
  std::vector<ggz::GJob> jobs;
  std::vector<size_t> oo;
  size_t co = 0, ooff = 0, lo = 0;
  for (size_t ti = 0; ti < K.size(); ti++) {
    auto& k = K[ti];
    CK(hipMemcpyAsync(dc + co, k.chunks, k.chunk_bytes, hipMemcpyHostToDevice, g_st));
    CK(hipMemcpyAsync(dl + lo, k.lut.data(), k.lut.size() * 4, hipMemcpyHostToDevice, g_st));
    gts.push_back(ggz::make_gtensor(k.plan, (uint64_t)(dl + lo)));
    const size_t nch = k.choff.size() - 1, cb = (size_t)ggz::kLanes * k.L;
    for (size_t c = 0; c < (nch + lc.waves - 1) / lc.waves * lc.waves; c++) {
      ggz::GJob j{};
      j.tensor = (uint32_t)ti;
      if (c < nch) {
        j.src = (uint64_t)(dc + co + k.choff[c]);
        j.dst = (uint64_t)(dout + ooff + c * cb * k.plan.bsz);
        j.nblk = (uint32_t)std::min<uint64_t>(cb, k.nunits - c * cb);
      } else {
        j.src = (uint64_t)dc;
        j.dst = (uint64_t)dout;
      }
      jobs.push_back(j);
    }
    oo.push_back(ooff);
    co += (k.chunk_bytes + 255) & ~(size_t)255;
    ooff += (k.nunits * k.plan.bsz + 255) & ~(size_t)255;
    lo += k.lut.size();
    r.raw += (double)k.nunits * k.plan.bsz;
  }
  CK(hipMemcpyAsync(dt, gts.data(), gts.size() * sizeof(ggz::GTensor), hipMemcpyHostToDevice, g_st));
  CK(hipMemcpyAsync(dj, jobs.data(), jobs.size() * sizeof(ggz::GJob), hipMemcpyHostToDevice, g_st));
  CK(hipMemsetAsync(derr, 0, 4, g_st));
  CK(hipMemsetAsync(dout, 0xcd, osz, g_st));
  CK(ggz::decode(dj, (int)nj, dt, lc, derr, g_st));
  std::vector<uint8_t> back(osz);
  uint32_t err = 0;
  CK(hipMemcpyAsync(back.data(), dout, osz, hipMemcpyDeviceToHost, g_st));
  CK(hipMemcpyAsync(&err, derr, 4, hipMemcpyDeviceToHost, g_st));
  CK(hipStreamSynchronize(g_st));
  for (size_t ti = 0; ti < K.size(); ti++)
    if (memcmp(back.data() + oo[ti], K[ti].expect, K[ti].nunits * K[ti].plan.bsz)) {
      r.bad_tensors++;
      if (!quiet) fprintf(stderr, "GPU-BAD %s\n", K[ti].name.c_str());
    }
  r.ok = !err && !r.bad_tensors;
  if (bench > 0) {
    const double w0 = now_s();
    while (now_s() - w0 < 0.25) {  // warm-up: the clock leaves its idle level only under sustained load
      for (int i = 0; i < 4; i++) CK(ggz::decode(dj, (int)nj, dt, lc, derr, g_st));
      CK(hipStreamSynchronize(g_st));
    }
    CK(hipEventRecord(g_e0, g_st));
    for (int i = 0; i < bench; i++) CK(ggz::decode(dj, (int)nj, dt, lc, derr, g_st));
    CK(hipEventRecord(g_e1, g_st));
    CK(hipEventSynchronize(g_e1));
    float ms = 0;
    CK(hipEventElapsedTime(&ms, g_e0, g_e1));
    r.ms = ms / bench;
  }
  CK(hipFree(dc));
  CK(hipFree(dout));
  CK(hipFree(dl));
  CK(hipFree(dt));
  CK(hipFree(dj));
  CK(hipFree(derr));
  return r;
}

GItem item_from_region(const uint8_t* reg, size_t bytes, const uint8_t* expect, const std::string& name) {
  wz::RegView v;
  std::string err;
  if (!wz::parse_region(reg, bytes, &v, &err)) {
    fprintf(stderr, "%s: %s\n", name.c_str(), err.c_str());
    exit(1);
  }
  GItem g;
  g.chunks = v.chunks;
  g.chunk_bytes = v.choff[v.h->nchunks];
  g.choff.assign(v.choff, v.choff + v.h->nchunks + 1);
  g.plan = v.plan;
  g.lut = ggz::gpu_lut(v.models);
  g.pbits = v.models.pbits;
  g.nunits = v.h->nunits;
  g.L = v.h->L;
  g.expect = expect;
  g.name = name;
  return g;
}

// ---------------- commands ----------------
int cmd_scan(const std::string& path) {
  Map m(path);
  wz::Source s = wz::scan(m.p, m.size, path);
  std::map<std::string, std::pair<int, double>> by;
  for (auto& t : s.t) {
    std::string sh;
    for (auto d : t.shape) sh += (sh.empty() ? "" : "x") + std::to_string(d);
    printf("%-64s %-10s %-18s %10.3f MB  %-30s w%d %s%s\n", t.name.c_str(), t.dtype.c_str(), sh.c_str(), t.bytes / 1e6,
           t.label.c_str(), t.width, wz::canon_name(t.canon), t.scale ? " scale" : "");
    by[t.label].first++;
    by[t.label].second += t.bytes;
  }
  printf("\n");
  for (auto& [l, v] : by) printf("%-34s %6d tensors %12.2f MB\n", l.c_str(), v.first, v.second / 1e6);
  return 0;
}

struct Acc {
  double src = 0, enc = 0, coded_src = 0, negz = 0, elems = 0, est = 0;
  double enc_s = 0, ver_s = 0;
  double gpu_raw = 0, gpu_ms = 0;
  int n = 0, bad = 0, gbad = 0, gtested = 0;
};

int cmd_test(int argc, char** argv) {
  std::string path = argv[2], names, mode = "both";
  std::vector<std::string> labels;
  double max_mb = 1e18;
  int bench = 0;
  bool gpu = false;
  wz::Options o;
  for (int i = 3; i < argc; i++) {
    std::string a = argv[i];
    auto nx = [&]() { return std::string(argv[++i]); };
    if (a == "--mode") mode = nx();
    else if (a == "--names") names = nx();
    else if (a == "--labels") labels = split(nx());
    else if (a == "--max-mb") max_mb = atof(nx().c_str());
    else if (a == "--tier") o.tier = parse_tier(nx());
    else if (a == "--threads") o.threads = atoi(nx().c_str());
    else if (a == "--gpu") gpu = true;
    else if (a == "--bench") { bench = atoi(nx().c_str()); gpu = true; }
    else { fprintf(stderr, "unknown option %s\n", a.c_str()); return 2; }
  }
  std::vector<bool> modes;  // value?
  if (mode == "exact" || mode == "both") modes.push_back(false);
  if (mode == "value" || mode == "both") modes.push_back(true);
  Map m(path);
  wz::Source s = wz::scan(m.p, m.size, path);
  std::map<std::string, Acc> acc[2];
  std::map<std::string, double> taken;
  std::map<std::string, std::vector<GItem>> pend[2];
  std::map<std::string, double> pend_raw[2];
  auto flush = [&](int mi, const std::string& l) {
    auto& K = pend[mi][l];
    if (K.empty()) return;
    GResult r = gpu_batch(K, bench, false);
    Acc& A = acc[mi][l.substr(0, l.rfind(" /m"))];
    A.gbad += r.bad_tensors;
    A.gtested += (int)K.size();
    if (bench) {
      A.gpu_raw += r.raw;
      A.gpu_ms += r.ms;
    }
    printf("  [gpu %s %-30s %3zu tensors %8.1f MB: %s%s]\n", mi ? "value" : "exact", l.c_str(), K.size(), r.raw / 1e6,
           r.ok ? "ok" : "BAD", bench ? (" " + std::to_string(r.raw / r.ms / 1e6) + " GB/s").c_str() : "");
    K.clear();
    pend_raw[mi][l] = 0;
  };
  for (auto& t : s.t) {
    if (!names.empty() && t.name.find(names) == std::string::npos) continue;
    if (!labels.empty() && std::find(labels.begin(), labels.end(), t.label) == labels.end()) continue;
    if (taken[t.label] >= max_mb * 1e6) continue;
    taken[t.label] += t.bytes;
    const uint8_t* data = m.p + t.off;
    const size_t nz = t.canon != wz::kNone ? wz::count_negzero(t.canon, data, t.bytes) : 0;
    printf("%-60s %-28s %9.2f MB", t.name.c_str(), t.label.c_str(), t.bytes / 1e6);
    for (size_t mi = 0; mi < modes.size(); mi++) {
      const bool value = modes[mi];
      o.value = value;
      Acc& A = acc[value][t.label];
      A.n++;
      A.src += t.bytes;
      A.negz += value ? nz : 0;
      A.elems += t.width ? (double)t.bytes / t.width : (double)t.bytes;
      wz::Region R = wz::encode_tensor(t, data, o);
      const double eb = R.coded ? (double)R.bytes.size() : (double)t.bytes;
      A.enc += eb;
      if (R.coded) {
        A.coded_src += t.bytes;
        A.est += R.est_bits / 8;
        A.enc_s += R.enc_s;
        A.ver_s += R.ver_s;
        if (!R.ok) A.bad++;
      }
      printf(" | %s %.4f%s%s", value ? "val" : "ex", eb / t.bytes, R.coded ? "" : " raw", R.ok ? "" : " CPU-BAD");
      if (R.coded) printf(" m%d st%d u%d p%d", R.plan.nmodels, R.plan.ncoded, R.plan.bsz, R.models.pbits);
      if (value && nz) printf(" -0:%zu", nz);
      if (gpu && R.coded) {
        auto keep = std::make_shared<std::vector<uint8_t>>(std::move(R.bytes));
        std::shared_ptr<std::vector<uint8_t>> exp;
        const uint8_t* expect = data;
        if (value && nz) {
          exp = std::make_shared<std::vector<uint8_t>>(data, data + t.bytes);
          wz::canonicalise(t.canon, exp->data(), exp->size());
          expect = exp->data();
        }
        GItem g = item_from_region(keep->data(), keep->size(), expect, t.name);
        g.keep = keep;
        g.keep2 = exp;
        const std::string key = t.label + " /m" + std::to_string(R.plan.nmodels) + (R.models.pbits != ggz::kProbBits ? " p" + std::to_string(R.models.pbits) : "");
        pend[value][key].push_back(std::move(g));
        pend_raw[value][key] += t.bytes;
        if (pend_raw[value][key] > 1.5e9) { printf("\n"); flush(value, key); }
      }
    }
    printf("\n");
    fflush(stdout);
  }
  for (int mi = 0; mi < 2; mi++)
    for (auto& [l, K] : pend[mi]) flush(mi, l);
  printf("\n==== per format: source MB, encoded / source (exact | value), -0 share, est, CPU enc / dec MB/s, GPU GB/s\n");
  std::map<std::string, int> all;
  for (int mi = 0; mi < 2; mi++)
    for (auto& [l, a] : acc[mi]) all[l] = 1;
  double ts[2] = {0, 0}, te[2] = {0, 0};
  for (auto& [l, _] : all) {
    const Acc* E = acc[0].count(l) ? &acc[0][l] : nullptr;
    const Acc* V = acc[1].count(l) ? &acc[1][l] : nullptr;
    const Acc* X = E ? E : V;
    printf("%-34s %4d %10.1f MB  ex %s  val %s  -0 %.4f%%  enc %.0f dec %.0f MB/s  gpu ex %s val %s%s\n", l.c_str(), X->n,
           X->src / 1e6, E ? std::to_string(E->enc / E->src).substr(0, 6).c_str() : "  -   ",
           V ? std::to_string(V->enc / V->src).substr(0, 6).c_str() : "  -   ", V && V->elems ? 100.0 * V->negz / V->elems : 0.0,
           X->enc_s ? X->coded_src / X->enc_s / 1e6 : 0.0, X->ver_s ? X->coded_src / X->ver_s / 1e6 : 0.0,
           E && E->gpu_ms ? std::to_string(E->gpu_raw / E->gpu_ms / 1e6).substr(0, 6).c_str() : "-",
           V && V->gpu_ms ? std::to_string(V->gpu_raw / V->gpu_ms / 1e6).substr(0, 6).c_str() : "-",
           ((E && (E->bad || E->gbad)) || (V && (V->bad || V->gbad))) ? "  VERIFY-FAILED" : "");
    for (int mi = 0; mi < 2; mi++)
      if (acc[mi].count(l)) { ts[mi] += acc[mi][l].src; te[mi] += acc[mi][l].enc; }
  }
  int gt = 0, gb = 0, cb = 0;
  for (int mi = 0; mi < 2; mi++)
    for (auto& [l, a] : acc[mi]) { gt += a.gtested; gb += a.gbad; cb += a.bad; }
  printf("TOTAL %10.1f MB  exact %.4f  value %.4f  (file %.1f MB)  CPU-verify failures %d  GPU tensors %d failures %d\n",
         std::max(ts[0], ts[1]) / 1e6, ts[0] ? te[0] / ts[0] : 0, ts[1] ? te[1] / ts[1] : 0, m.size / 1e6, cb, gt, gb);
  return cb || gb ? 1 : 0;
}

int cmd_pack(int argc, char** argv) {
  wz::Options o;
  bool quiet = false;
  for (int i = 4; i < argc; i++) {
    std::string a = argv[i];
    if (a == "--exact") o.value = false;
    else if (a == "--tier") o.tier = parse_tier(argv[++i]);
    else if (a == "--threads") o.threads = atoi(argv[++i]);
    else if (a == "--no-verify") o.verify = false;
    else if (a == "--quiet") quiet = true;
    else if (a == "--only") o.only = argv[++i];
    else { fprintf(stderr, "unknown option %s\n", a.c_str()); return 2; }
  }
  const double t0 = now_s();
  wz::PackStats st = wz::pack(argv[2], argv[3], o, quiet);
  const double s = now_s() - t0;
  for (auto& [l, v] : st.by_label)
    printf("%-34s %12.1f MB -> %.4f\n", l.c_str(), v.first / 1e6, (double)v.second / v.first);
  printf("PACK %s: %.1f MB -> %.1f MB = %.4f (%s), %.1f s (%.0f MB/s)%s\n", argv[2], st.src / 1e6, st.out / 1e6,
         (double)st.out / st.src, o.value ? "value" : "exact", s, st.src / s / 1e6,
         st.bad ? " CPU-VERIFY-FAILURES" : "");
  return st.bad ? 1 : 0;
}

int cmd_unpack(int argc, char** argv) {
  int threads = 12;
  for (int i = 4; i < argc; i++)
    if (std::string(argv[i]) == "--threads") threads = atoi(argv[++i]);
  const double t0 = now_s();
  wz::unpack(argv[2], argv[3], threads);
  struct stat sb;
  stat(argv[3], &sb);
  const double s = now_s() - t0;
  printf("UNPACK %s -> %s: %.1f MB in %.1f s (%.0f MB/s)\n", argv[2], argv[3], sb.st_size / 1e6, s, sb.st_size / s / 1e6);
  return 0;
}

int cmd_verify(int argc, char** argv) {
  int threads = 12;
  bool gpu = false;
  for (int i = 4; i < argc; i++) {
    std::string a = argv[i];
    if (a == "--threads") threads = atoi(argv[++i]);
    else if (a == "--gpu") gpu = true;
  }
  wz::Archive a;
  std::string err;
  if (!a.open(argv[2], &err)) { fprintf(stderr, "%s\n", err.c_str()); return 1; }
  Map src(argv[3]);
  if (src.size != a.h.src_size) { fprintf(stderr, "source size differs\n"); return 1; }
  size_t bad = 0, gaps_bad = 0, canon_tensors = 0, gbad = 0, gtested = 0;
  uint64_t negz = 0;
  for (auto& g : a.gaps)
    if (memcmp(a.map + a.h.gap_off + g.data_off, src.p + g.src_off, g.len)) gaps_bad++;
  std::map<int, std::vector<GItem>> pend;  // by probability precision
  std::map<int, double> praw;
  auto flush = [&](int pb) {
    if (pend[pb].empty()) return;
    GResult r = gpu_batch(pend[pb], 0, false);
    gbad += r.bad_tensors;
    gtested += pend[pb].size();
    pend[pb].clear();
    praw[pb] = 0;
  };
  const double t0 = now_s();
  for (size_t i = 0; i < a.t.size(); i++) {
    const wz::TRec& r = a.t[i];
    auto out = std::make_shared<std::vector<uint8_t>>(r.src_bytes);
    const uint8_t* s = src.p + r.src_off;
    if (!wz::decode_tensor(a, i, out->data(), threads)) { bad++; fprintf(stderr, "corrupt: %s\n", a.names[i].c_str()); continue; }
    if (r.negzero) {
      canon_tensors++;
      std::vector<uint8_t> c(s, s + r.src_bytes);
      const size_t n = wz::canonicalise(r.canon, c.data(), c.size());
      negz += n;
      if (n != r.negzero || memcmp(c.data(), out->data(), r.src_bytes)) { bad++; fprintf(stderr, "MISMATCH (value): %s\n", a.names[i].c_str()); }
    } else if (memcmp(out->data(), s, r.src_bytes)) {
      bad++;
      fprintf(stderr, "MISMATCH: %s\n", a.names[i].c_str());
    }
    if (gpu && r.coded) {
      GItem g = item_from_region(a.region(i), r.reg_bytes, out->data(), a.names[i]);
      g.keep = out;
      const int pb = g.pbits;
      pend[pb].push_back(std::move(g));
      praw[pb] += r.src_bytes;
      if (praw[pb] > 2e9) flush(pb);
    }
  }
  for (int pb : {ggz::kProbBits, ggz::kProbBitsHi}) flush(pb);
  printf("VERIFY %s: %zu tensors, %zu gaps: %zu tensor mismatches, %zu gap mismatches; %zu tensors with canonical -0 "
         "(%llu elements); GPU %zu tensors, %zu mismatches; %.1f s\n",
         argv[2], a.t.size(), a.gaps.size(), bad, gaps_bad, canon_tensors, (unsigned long long)negz, gtested, gbad, now_s() - t0);
  return bad || gaps_bad || gbad ? 1 : 0;
}

int cmd_stats(const std::string& path) {
  wz::Archive a;
  std::string err;
  if (!a.open(path, &err)) { fprintf(stderr, "%s\n", err.c_str()); return 1; }
  std::map<std::string, std::pair<double, double>> by;
  for (auto& r : a.t) {
    by[a.labels[r.label]].first += r.src_bytes;
    by[a.labels[r.label]].second += r.reg_bytes;
  }
  for (auto& [l, v] : by) printf("%-34s %12.1f MB -> %.4f\n", l.c_str(), v.first / 1e6, v.second / v.first);
  printf("%s: %s mode, source %.1f MB, archive %.1f MB = %.4f, L %u\n", path.c_str(), a.h.flags & 1 ? "value" : "exact",
         a.h.src_size / 1e6, a.size / 1e6, (double)a.size / a.h.src_size, a.h.L);
  return 0;
}

int cmd_dump(int argc, char** argv) {
  std::string label;
  double max_mb = 1e18;
  for (int i = 4; i < argc; i++) {
    std::string a = argv[i];
    if (a == "--label") label = argv[++i];
    else if (a == "--max-mb") max_mb = atof(argv[++i]);
  }
  Map m(argv[2]);
  wz::Source s = wz::scan(m.p, m.size, argv[2]);
  FILE* f = fopen(argv[3], "wb");
  if (!f) { perror(argv[3]); return 1; }
  double n = 0;
  for (auto& t : s.t) {
    if (t.label != label || t.bytes < wz::kMinCoded) continue;
    if (n >= max_mb * 1e6) break;
    fwrite(m.p + t.off, 1, t.bytes, f);
    n += t.bytes;
  }
  fclose(f);
  printf("DUMP %s: %.1f MB of %s\n", argv[3], n / 1e6, label.c_str());
  return 0;
}

}  // namespace

int main(int argc, char** argv) {
  if (argc < 3) {
    fprintf(stderr, "usage: wz scan|test|pack|unpack|verify|stats|dump ... (see the header of wz_main.hip)\n");
    return 2;
  }
  const std::string c = argv[1];
  try {
    if (c == "scan") return cmd_scan(argv[2]);
    if (c == "test") return cmd_test(argc, argv);
    if (c == "pack" && argc >= 4) return cmd_pack(argc, argv);
    if (c == "unpack" && argc >= 4) return cmd_unpack(argc, argv);
    if (c == "verify" && argc >= 4) return cmd_verify(argc, argv);
    if (c == "stats") return cmd_stats(argv[2]);
    if (c == "dump" && argc >= 4) return cmd_dump(argc, argv);
  } catch (const std::exception& e) {
    fprintf(stderr, "wz: %s\n", e.what());
    return 1;
  }
  fprintf(stderr, "bad command\n");
  return 2;
}
