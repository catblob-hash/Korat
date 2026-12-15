// mx4v2enc <shard> <idx> <out.mx4v2> --layer L [--pb 8] [--threads 10] [--experts N] [--force-raw K]
// Trains per-kind models on the whole layer, encodes every expert (w1, w3, w2) into a 4 KiB aligned blob, decodes every
// chunk again with a CPU reference decoder that follows the GPU algorithm step by step, and writes one .mx4v2 file.
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <mutex>
#include <string>
#include <thread>
#include <vector>
#include "mx4v2.h"

using namespace mx4v2;
#define DIE(...) do { fprintf(stderr, __VA_ARGS__); fputc('\n', stderr); exit(1); } while (0)

struct Mat {
  int kind, expert, R, C;
  uint64_t woff, soff;
  int smed = 0, sbase = 0, smin = 0, smax = 0, raw = 0;
  uint64_t bad_max = 0, out_bf16 = 0, out_fp16 = 0;
  uint64_t hmag[kNMagCtx][8] = {}, hside[kNSideCtx][kNSide] = {};
};

static const uint8_t* g_base;
static int g_pb = 8;  // the GPU decoder needs 8

// ---------------- pass 1: per-matrix statistics + histograms ----------------
static void mat_stats(Mat& m) {
  const int nb = m.C / 32;
  const uint8_t* S = g_base + m.soff;
  const size_t ns = (size_t)m.R * nb;
  uint64_t h[256] = {};
  for (size_t i = 0; i < ns; i++) h[S[i]]++;
  uint64_t acc = 0;
  m.smed = -1;
  m.smin = 255; m.smax = 0;
  for (int v = 0; v < 256; v++) {
    if (h[v]) { m.smin = std::min(m.smin, v); m.smax = std::max(m.smax, v); }
    acc += h[v];
    if (m.smed < 0 && acc * 2 >= ns) m.smed = v;
    if (h[v] && (v < 2 || v > 252)) m.out_bf16 += h[v];
    if (h[v] && (v < 104 || v > 140)) m.out_fp16 += h[v];
  }
  m.sbase = m.smin;
  if (m.smax - m.smin > 7) m.raw = 1;
  const int nbs = nb / seg_count(m.C);  // blocks per column segment
  if (nbs % 8) m.raw = 1;  // the GPU decoder stages 8 blocks per lane
  for (int r = 0; r < m.R; r++) {
    const uint8_t* w = g_base + m.woff + (size_t)r * (m.C / 2);
    const uint8_t* s = S + (size_t)r * nb;
    int prev_s = -1;
    for (int b = 0; b < nb; b++) {
      if (b % nbs == 0) prev_s = -1;  // a segment starts like a row
      uint32_t cnt[8] = {};
      int M = 0;
      for (int j = 0; j < 16; j++) {
        const uint8_t v = w[b * 16 + j];
        const int a = v & 7, c = (v >> 4) & 7;
        cnt[a]++; cnt[c]++;
        M = std::max(M, std::max(a, c));
      }
      if (M < 6) { m.bad_max++; m.raw = 1; }
      const int sv = s[b];
      const int m7 = M == 7;
      const int ctx = clampi(sv - m.smed + 2, 0, 3) * 2 + m7;
      for (int k = 0; k < 8; k++) m.hmag[ctx][k] += cnt[k];
      const int sctx = prev_s < 0 ? 8 : clampi(prev_s - m.smed + 4, 0, 7);
      const int ssym = (sv - m.sbase) * 2 + m7;
      if (ssym >= 0 && ssym < kNSide) m.hside[sctx][ssym]++;
      prev_s = sv;
    }
  }
}

// counts -> frequencies summing to T; minf[s] = minimum frequency (0 allows an unused symbol)
static void quantize(const uint64_t* cnt, const int* minf, int K, uint32_t T, uint16_t* f) {
  double n = 0;
  for (int s = 0; s < K; s++) n += (double)cnt[s];
  int64_t sum = 0;
  int nlive = 0;
  for (int s = 0; s < K; s++) {
    int64_t v = n > 0 ? (int64_t)std::llround((double)cnt[s] / n * T) : (minf[s] ? 1 : 0);
    if (n == 0 && minf[s]) v = 1;
    v = std::max<int64_t>(v, minf[s]);
    if (cnt[s] && v == 0) v = 1;
    f[s] = (uint16_t)v;
    sum += v;
    nlive += v > 0;
  }
  if (nlive == 0) DIE("quantize: empty alphabet");
  // greedy fix-up minimising the cross-entropy increase
  while (sum != (int64_t)T) {
    int best = -1;
    double bc = 1e300;
    for (int s = 0; s < K; s++) {
      if (sum > (int64_t)T) {
        if (f[s] <= std::max(minf[s], cnt[s] ? 1 : 0)) continue;
        const double c = (double)cnt[s] * std::log2((double)f[s] / (f[s] - 1));
        if (c < bc) { bc = c; best = s; }
      } else {
        if (f[s] == 0 && !minf[s] && !cnt[s]) continue;
        const double c = -(double)cnt[s] * std::log2((double)(f[s] + 1) / std::max<int>(f[s], 1));
        if (c < bc) { bc = c; best = s; }
      }
    }
    if (best < 0) DIE("quantize: cannot fix sum");
    if (sum > (int64_t)T) { f[best]--; sum--; } else { f[best]++; sum++; }
  }
}

static double xent_bits(const uint64_t* cnt, const uint16_t* f, int K, uint32_t T) {
  double b = 0;
  for (int s = 0; s < K; s++)
    if (cnt[s]) b += (double)cnt[s] * -std::log2((double)f[s] / T);
  return b;
}
static double ent_bits(const uint64_t* cnt, int K) {
  double n = 0, b = 0;
  for (int s = 0; s < K; s++) n += (double)cnt[s];
  for (int s = 0; s < K; s++)
    if (cnt[s]) b += (double)cnt[s] * -std::log2((double)cnt[s] / n);
  return b;
}

static void build_mag(const uint64_t (*h)[8], int pb, uint16_t (*f)[8]) {
  for (int c = 0; c < kNMagCtx; c++) {
    int minf[8] = {1, 1, 1, 1, 1, 1, 1, (c & 1) ? 1 : 0};
    quantize(h[c], minf, 8, 1u << pb, f[c]);
  }
}

// ---------------- chunk encoder ----------------
struct Model {
  ModelV2 m;
  uint32_t magcum[kNMagCtx][9];
  uint32_t sidecum[kNSideCtx][17];
  std::vector<uint8_t> img;  // RAW-mode LDS image, used by the CPU reference decoder
};

struct Scratch {
  std::vector<uint32_t> steps;
  std::vector<uint32_t> sgn[32];
  std::vector<uint16_t> words;
};

// rows r0..r0+31, columns c0..c0+cs-1
static void encode_chunk(const Mat& m, const Model& md, int r0, int c0, int cs, Scratch& sc, std::vector<uint8_t>& out) {
  const int nb = cs / 32, T = nb * 33;
  sc.steps.resize((size_t)T * 32);
  for (int l = 0; l < 32; l++) {
    const int r = r0 + l;
    const uint8_t* w = g_base + m.woff + (size_t)r * (m.C / 2) + c0 / 2;
    const uint8_t* s = g_base + m.soff + (size_t)r * (m.C / 32) + c0 / 32;
    auto& sg = sc.sgn[l];
    sg.assign((size_t)(cs + 31) / 32, 0);
    uint32_t nsg = 0;
    int prev_s = -1, t = 0;
    for (int b = 0; b < nb; b++) {
      int M = 0;
      for (int j = 0; j < 16; j++) M = std::max(M, std::max(w[b * 16 + j] & 7, (w[b * 16 + j] >> 4) & 7));
      const int sv = s[b], m7 = M == 7;
      const int sctx = prev_s < 0 ? 8 : clampi(prev_s - m.smed + 4, 0, 7);
      const int ssym = (sv - m.sbase) * 2 + m7;
      const uint32_t sc0 = md.sidecum[sctx][ssym], sf = md.sidecum[sctx][ssym + 1] - sc0;
      if (!sf) DIE("side symbol with zero frequency (kind %d expert %d)", m.kind, m.expert);
      sc.steps[(size_t)t++ * 32 + l] = sc0 | sf << 16;
      prev_s = sv;
      const int ctx = clampi(sv - m.smed + 2, 0, 3) * 2 + m7;
      const uint32_t* cum = md.magcum[ctx];
      for (int i = 0; i < 32; i++) {
        const int c = (w[b * 16 + i / 2] >> ((i & 1) * 4)) & 15, mg = c & 7;
        const uint32_t f = cum[mg + 1] - cum[mg];
        if (!f) DIE("magnitude with zero frequency");
        sc.steps[(size_t)t++ * 32 + l] = cum[mg] | f << 16;
        if (mg) { sg[nsg >> 5] |= (uint32_t)(c >> 3) << (nsg & 31); nsg++; }
      }
    }
    sg.resize((nsg + 31) / 32);
  }
  uint32_t x[32];
  for (auto& v : x) v = kL;
  sc.words.clear();
  for (int t = T - 1; t >= 0; t--) {
    const int pb = (t % 33 == 0) ? kSidePB : g_pb;
    const uint32_t* st = &sc.steps[(size_t)t * 32];
    for (int l = 31; l >= 0; l--) {
      const uint32_t c = st[l] & 0xffff, f = st[l] >> 16;
      uint32_t v = x[l];
      if ((uint64_t)v >= ((uint64_t)f << (32 - pb))) { sc.words.push_back((uint16_t)v); v >>= 16; }
      x[l] = ((v / f) << pb) + v % f + c;
    }
  }
  std::reverse(sc.words.begin(), sc.words.end());
  uint32_t S = 0, soff[32];
  for (int l = 0; l < 32; l++) { soff[l] = S; S += sc.sgn[l].size(); }
  S = (S + 3) & ~3u;  // rANS words start 16-byte aligned
  if (S > 65535) DIE("sign section too large");
  const size_t nbytes = (kChunkHdr + 4 * (size_t)S + 2 * sc.words.size() + 15) & ~(size_t)15;
  out.assign(nbytes, 0);
  memcpy(out.data(), x, 128);
  uint16_t* so = (uint16_t*)(out.data() + 128);
  so[0] = (uint16_t)S;
  for (int l = 1; l < 32; l++) so[l] = (uint16_t)soff[l];
  uint32_t* sp = (uint32_t*)(out.data() + kChunkHdr);
  for (int l = 0; l < 32; l++) memcpy(sp + soff[l], sc.sgn[l].data(), 4 * sc.sgn[l].size());
  memcpy(out.data() + kChunkHdr + 4 * (size_t)S, sc.words.data(), 2 * sc.words.size());
}

// CPU reference decoder, GPU order (lane-ordered shared word stream, direct slot table, binary-searched side symbol).
static bool decode_check(const Mat& m, const Model& md, int r0, int c0, int cs, const uint8_t* ch, size_t nw) {
  const int nb = cs / 32, pb = g_pb;
  const uint32_t TM = (1u << pb) - 1;
  const uint32_t* tab = (const uint32_t*)md.img.data();
  const uint16_t* scum = (const uint16_t*)(tab + (8u << pb));
  uint32_t x[32];
  memcpy(x, ch, 128);
  const uint16_t* so = (const uint16_t*)(ch + 128);
  const uint32_t S = so[0];
  const uint32_t* sp = (const uint32_t*)(ch + kChunkHdr);
  const uint16_t* wd = (const uint16_t*)(ch + kChunkHdr + 4 * (size_t)S);
  uint32_t sbeg[33], spos[32];
  for (int l = 0; l < 32; l++) sbeg[l] = l ? so[l] : 0;
  sbeg[32] = S;
  for (int l = 0; l < 32; l++) spos[l] = sbeg[l] * 32;
  size_t p = 0;
  int prev_s[32], ctx[32], sv[32];
  for (auto& v : prev_s) v = -1;
  auto renorm = [&]() {
    for (int l = 0; l < 32; l++)
      if (x[l] < kL) { if (p >= nw) return false; x[l] = x[l] << 16 | wd[p++]; }
    return true;
  };
  for (int b = 0; b < nb; b++) {
    for (int l = 0; l < 32; l++) {
      const int sctx = prev_s[l] < 0 ? 8 : clampi(prev_s[l] - m.smed + 4, 0, 7);
      const uint16_t* sc = scum + sctx * 17;
      const uint32_t slot = x[l] & 4095;
      int lo = 0;
      for (int st = 8; st; st >>= 1)
        if (sc[lo + st] <= slot) lo += st;
      const uint32_t c0 = sc[lo], f0 = sc[lo + 1] - c0;
      x[l] = f0 * (x[l] >> 12) + slot - c0;
      sv[l] = m.sbase + (lo >> 1);
      prev_s[l] = sv[l];
      ctx[l] = clampi(sv[l] - m.smed + 2, 0, 3) * 2 + (lo & 1);
    }
    if (!renorm()) return false;
    uint8_t code[32][32];
    for (int i = 0; i < 32; i++) {
      for (int l = 0; l < 32; l++) {
        const uint32_t e = tab[(ctx[l] << pb) + (x[l] & TM)];
        x[l] = ((e >> pb) & TM) * (x[l] >> pb) + (e & TM);
        const int sym = (e >> 28) & 7, nz = e >> 31;
        int sg = 0;
        if (nz) { sg = (sp[spos[l] >> 5] >> (spos[l] & 31)) & 1; spos[l]++; }
        code[l][i] = (uint8_t)(sym | sg << 3);
      }
      if (!renorm()) return false;
    }
    for (int l = 0; l < 32; l++) {
      const uint8_t* w = g_base + m.woff + (size_t)(r0 + l) * (m.C / 2) + c0 / 2 + b * 16;
      if (g_base[m.soff + (size_t)(r0 + l) * (m.C / 32) + c0 / 32 + b] != sv[l]) return false;
      for (int i = 0; i < 32; i++) {
        uint8_t c = (w[i / 2] >> ((i & 1) * 4)) & 15;
        if (c == 8) c = 0;
        if (c != code[l][i]) return false;
      }
    }
  }
  for (int l = 0; l < 32; l++)
    if (x[l] != kL || spos[l] > sbeg[l + 1] * 32 || (l < 31 && spos[l] + 32 <= sbeg[l + 1] * 32)) return false;
  return p == nw;
}

// ---------------- main ----------------
struct ExpertOut { std::vector<uint8_t> blob; size_t data_bytes = 0; bool ready = false; int bad = 0; uint64_t hdr_bytes = 0; };

int main(int argc, char** argv) {
  if (argc < 4) DIE("usage: mx4v2enc shard idx out.mx4v2 --layer L [--pb 8] [--threads 10] [--experts N] [--force-raw K]");
  int threads = 10, max_experts = 1 << 30, force_raw = 0, layer = -1;
  for (int i = 4; i < argc; i++) {
    if (!strcmp(argv[i], "--pb")) g_pb = atoi(argv[++i]);
    else if (!strcmp(argv[i], "--threads")) threads = atoi(argv[++i]);
    else if (!strcmp(argv[i], "--experts")) max_experts = atoi(argv[++i]);
    else if (!strcmp(argv[i], "--force-raw")) force_raw = atoi(argv[++i]);
    else if (!strcmp(argv[i], "--layer")) layer = atoi(argv[++i]);
    else DIE("unknown arg %s", argv[i]);
  }
  if (layer < 0) DIE("--layer required");
  if (g_pb < 8 || g_pb > 11) DIE("pb must be 8..11");
  const int fd = open(argv[1], O_RDONLY);
  if (fd < 0) DIE("open %s", argv[1]);
  struct stat stt;
  fstat(fd, &stt);
  g_base = (const uint8_t*)mmap(nullptr, stt.st_size, PROT_READ, MAP_SHARED, fd, 0);
  std::vector<Mat> mats;
  std::map<int, std::array<int, 3>> ex_m;  // expert -> mats index per kind
  std::vector<int> ex_order;
  {
    FILE* f = fopen(argv[2], "r");
    if (!f) DIE("open %s", argv[2]);
    Mat m;
    unsigned long long wo, so;
    while (fscanf(f, "%d %d %d %d %llu %llu", &m.kind, &m.expert, &m.R, &m.C, &wo, &so) == 6) {
      m.woff = wo; m.soff = so;
      if (!ex_m.count(m.expert)) {
        if ((int)ex_order.size() >= max_experts) continue;
        ex_order.push_back(m.expert);
        ex_m[m.expert] = {-1, -1, -1};
      }
      if (m.R % 32 || m.C % 32 || m.R > 65535 || m.C > 65535) DIE("shape");
      ex_m[m.expert][m.kind] = mats.size();
      mats.push_back(m);
    }
    fclose(f);
  }
  for (auto& kv : ex_m)
    for (int k = 0; k < 3; k++)
      if (kv.second[k] < 0) DIE("expert %d misses kind %d", kv.first, k);
  const auto t0 = std::chrono::steady_clock::now();
  {
    std::atomic<size_t> next{0};
    std::vector<std::thread> th;
    for (int t = 0; t < threads; t++)
      th.emplace_back([&] { for (size_t j; (j = next++) < mats.size();) mat_stats(mats[j]); });
    for (auto& t : th) t.join();
  }
  // forced raw (test of the raw path): the first K matrices in blob order
  {
    int k = 0;
    for (int e : ex_order)
      for (int kind : {0, 2, 1})
        if (k < force_raw) { mats[ex_m[e][kind]].raw = 2; k++; }
  }
  const double t_stats = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  std::vector<Model> models(3);
  uint64_t raw_bytes = 0, nweights = 0, nraw[3] = {}, bad_max = 0, out_bf16 = 0, out_fp16 = 0, nblocks = 0;
  int smin = 255, smax = 0;
  double ideal_side = 0, ideal_mag = 0, ent_mag = 0, ent_side = 0;
  uint64_t nonzero = 0, nmag_coded = 0;
  for (int k = 0; k < 3; k++) {
    uint64_t hm[kNMagCtx][8] = {}, hs[kNSideCtx][kNSide] = {};
    for (auto& m : mats) {
      if (m.kind != k) continue;
      raw_bytes += (uint64_t)m.R * m.C / 2 + (uint64_t)m.R * m.C / 32;
      nweights += (uint64_t)m.R * m.C;
      nblocks += (uint64_t)m.R * m.C / 32;
      bad_max += m.bad_max; out_bf16 += m.out_bf16; out_fp16 += m.out_fp16;
      smin = std::min(smin, m.smin); smax = std::max(smax, m.smax);
      if (m.raw) { nraw[k]++; continue; }
      for (int c = 0; c < kNMagCtx; c++)
        for (int s = 0; s < 8; s++) hm[c][s] += m.hmag[c][s];
      for (int c = 0; c < kNSideCtx; c++)
        for (int s = 0; s < kNSide; s++) hs[c][s] += m.hside[c][s];
    }
    Model& md = models[k];
    memset(&md.m, 0, sizeof md.m);
    md.m.layer = layer; md.m.kind = k;
    build_mag(hm, g_pb, md.m.mag_freq);
    for (int c = 0; c < kNSideCtx; c++) {
      int minf[kNSide] = {};
      uint64_t tot = 0;
      for (int s = 0; s < kNSide; s++) tot += hs[c][s];
      if (!tot) for (auto& v : minf) v = 1;
      quantize(hs[c], minf, kNSide, 4096, md.m.side_freq[c]);
    }
    for (int c = 0; c < kNMagCtx; c++) {
      md.magcum[c][0] = 0;
      for (int s = 0; s < 8; s++) md.magcum[c][s + 1] = md.magcum[c][s] + md.m.mag_freq[c][s];
      ideal_mag += xent_bits(hm[c], md.m.mag_freq[c], 8, 1u << g_pb);
      ent_mag += ent_bits(hm[c], 8);
      for (int s = 1; s < 8; s++) nonzero += hm[c][s];
      for (int s = 0; s < 8; s++) nmag_coded += hm[c][s];
    }
    for (int c = 0; c < kNSideCtx; c++) {
      md.sidecum[c][0] = 0;
      for (int s = 0; s < kNSide; s++) md.sidecum[c][s + 1] = md.sidecum[c][s] + md.m.side_freq[c][s];
      ideal_side += xent_bits(hs[c], md.m.side_freq[c], kNSide, 4096);
      ent_side += ent_bits(hs[c], kNSide);
    }
    md.img.resize(lds_image_bytes(g_pb));
    build_lds_image(md.m, g_pb, MODE_RAW, md.img.data());
    // cross-entropy at other probability precisions (report only)
    double tot = 0;
    for (int c = 0; c < kNMagCtx; c++) for (int s = 0; s < 8; s++) tot += hm[c][s];
    double e = 0;
    for (int c = 0; c < kNMagCtx; c++) e += ent_bits(hm[c], 8);
    printf("kind %d: mag bits/sym  empirical %.4f", k, e / tot);
    for (int pb : {9, 10, 12}) {
      uint16_t f[kNMagCtx][8];
      build_mag(hm, pb, f);
      double b = 0;
      for (int c = 0; c < kNMagCtx; c++) b += xent_bits(hm[c], f[c], 8, 1u << pb);
      printf("  %d-bit %.4f", pb, b / tot);
    }
    printf("   raw matrices %llu\n", (unsigned long long)nraw[k]);
  }
  printf("layer %d: %zu experts, %zu matrices, scale range %d..%d, blocks with max<6: %llu, blocks outside bf16-exact: %llu, "
         "outside fp16-exact (s<104|s>140): %llu of %llu\n", layer, ex_order.size(), mats.size(), smin, smax,
         (unsigned long long)bad_max, (unsigned long long)out_bf16, (unsigned long long)out_fp16, (unsigned long long)nblocks);
  printf("stats pass %.2f s\n", t_stats);

  // ---------------- pass 2: encode + verify, expert blobs in order ----------------
  const int NE = ex_order.size();
  FileHdr fh{};
  memcpy(fh.magic, "MX4V2\0\0\0", 8);
  fh.version = kVersion; fh.pb = g_pb; fh.nlayers = 1; fh.nexperts = NE; fh.nmodels = 3;
  fh.layer_id[0] = layer;
  fh.models_off = sizeof(FileHdr) <= kAlign ? kAlign : 0;
  fh.dir_off = fh.models_off + 3 * sizeof(ModelV2);
  fh.blobs_off = (fh.dir_off + (uint64_t)NE * sizeof(ExpertDir) + kAlign - 1) / kAlign * kAlign;
  fh.raw_bytes = raw_bytes;
  const int ofd = open(argv[3], O_WRONLY | O_CREAT | O_TRUNC, 0644);
  if (ofd < 0) DIE("open %s", argv[3]);
  std::vector<ExpertDir> dir(NE);
  std::vector<ExpertOut> outs(NE);
  std::mutex mu;
  std::condition_variable cv;
  int written = 0;
  const int window = threads + 4;
  std::atomic<int> next{0}, bad{0};
  const auto t1 = std::chrono::steady_clock::now();
  std::vector<std::thread> th;
  for (int t = 0; t < threads; t++)
    th.emplace_back([&] {
      Scratch sc;
      std::vector<uint8_t> cb;
      for (int i; (i = next++) < NE;) {
        {
          std::unique_lock<std::mutex> g(mu);
          cv.wait(g, [&] { return i < written + window; });
        }
        const int e = ex_order[i];
        const int order[3] = {ex_m[e][0], ex_m[e][2], ex_m[e][1]};  // w1, w3, w2
        ExpertHdr h{};
        memcpy(h.magic, "MX4E", 4);
        h.layer = layer; h.expert = e;
        uint32_t nch = 0;
        for (int j = 0; j < 3; j++) {
          const Mat& m = mats[order[j]];
          const uint32_t nc = (uint32_t)(m.R / 32 * seg_count(m.C));
          h.mat[j] = MatHdr{(uint16_t)m.R, (uint16_t)m.C, (uint8_t)m.kind, (uint8_t)m.smed, (uint8_t)m.sbase,
                            (uint8_t)(m.raw ? MAT_RAW : 0), nch, nc};
          nch += nc;
        }
        h.nchunks = nch;
        std::vector<uint8_t>& blob = outs[i].blob;
        blob.resize((sizeof(ExpertHdr) + 4 * (size_t)(nch + 1) + 15) & ~(size_t)15);
        std::vector<uint32_t> choff;
        for (int j = 0; j < 3; j++) {
          const Mat& m = mats[order[j]];
          const Model& md = models[m.kind];
          const int S = seg_count(m.C), cs = m.C / S;
          for (int c = 0; c < m.R / 32 * S; c++) {
            const int r0 = c / S * 32, c0 = c % S * cs;
            choff.push_back(blob.size());
            if (m.raw) {  // codes [32][cs / 2] | scales [32][cs / 32] of the segment
              const size_t cb_codes = (size_t)32 * cs / 2, cb_sc = (size_t)32 * cs / 32;
              const size_t o = blob.size();
              blob.resize(o + ((cb_codes + cb_sc + 15) & ~(size_t)15), 0);
              for (int l = 0; l < 32; l++) {
                memcpy(blob.data() + o + (size_t)l * cs / 2, g_base + m.woff + (size_t)(r0 + l) * (m.C / 2) + c0 / 2, cs / 2);
                memcpy(blob.data() + o + cb_codes + (size_t)l * cs / 32,
                       g_base + m.soff + (size_t)(r0 + l) * (m.C / 32) + c0 / 32, cs / 32);
              }
            } else {
              encode_chunk(m, md, r0, c0, cs, sc, cb);
              if (!decode_check(m, md, r0, c0, cs, cb.data(), sc.words.size())) {
                bad++;
                fprintf(stderr, "VERIFY FAIL expert %d kind %d chunk %d\n", e, m.kind, c);
              }
              blob.insert(blob.end(), cb.begin(), cb.end());
            }
          }
        }
        choff.push_back(blob.size());
        memcpy(blob.data(), &h, sizeof h);
        memcpy(blob.data() + sizeof h, choff.data(), 4 * choff.size());
        outs[i].data_bytes = blob.size();
        outs[i].hdr_bytes = sizeof h + 4 * choff.size();
        blob.resize((blob.size() + kAlign - 1) / kAlign * kAlign, 0);
        {
          std::lock_guard<std::mutex> g(mu);
          outs[i].ready = true;
        }
        cv.notify_all();
      }
    });
  uint64_t off = fh.blobs_off, data_bytes = 0, padded_bytes = 0, hdr_bytes = 0;
  std::vector<double> ratio(NE);
  for (int i = 0; i < NE; i++) {
    {
      std::unique_lock<std::mutex> g(mu);
      cv.wait(g, [&] { return outs[i].ready; });
    }
    auto& o = outs[i];
    if (pwrite(ofd, o.blob.data(), o.blob.size(), off) != (ssize_t)o.blob.size()) DIE("write");
    const int e = ex_order[i];
    uint32_t flags = 0;
    for (int k = 0; k < 3; k++) flags |= mats[ex_m[e][k]].raw ? MAT_RAW << k : 0;
    dir[i] = ExpertDir{(uint32_t)layer, (uint32_t)e, off, (uint32_t)o.blob.size(), flags};
    uint64_t rb = 0;
    for (int k = 0; k < 3; k++) { const Mat& m = mats[ex_m[e][k]]; rb += (uint64_t)m.R * m.C / 2 + (uint64_t)m.R * m.C / 32; }
    ratio[i] = 100.0 * o.blob.size() / rb;
    off += o.blob.size();
    data_bytes += o.data_bytes;
    padded_bytes += o.blob.size();
    hdr_bytes += o.hdr_bytes;
    {
      std::lock_guard<std::mutex> g(mu);
      std::vector<uint8_t>().swap(o.blob);
      written++;
    }
    cv.notify_all();
  }
  for (auto& t : th) t.join();
  const double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - t1).count();
  fh.file_size = off;
  std::vector<uint8_t> head(fh.blobs_off, 0);
  memcpy(head.data(), &fh, sizeof fh);
  for (int k = 0; k < 3; k++) memcpy(head.data() + fh.models_off + k * sizeof(ModelV2), &models[k].m, sizeof(ModelV2));
  memcpy(head.data() + fh.dir_off, dir.data(), NE * sizeof(ExpertDir));
  if (pwrite(ofd, head.data(), head.size(), 0) != (ssize_t)head.size()) DIE("write head");
  close(ofd);
  const double total_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  std::sort(ratio.begin(), ratio.end());
  const double nw = (double)nweights;
  printf("encoded %d experts in %.1f s (+ stats %.1f s): %.0f MB/s raw (whole run %.0f MB/s), CPU verify: %s\n", NE, secs,
         t_stats, raw_bytes / secs / 1e6, raw_bytes / total_s / 1e6, bad ? "MISMATCH" : "every chunk identical (-0 -> +0)");
  printf("raw %.4f GB -> blobs %.4f GB = %.3f%% (4 KiB padded; unpadded %.3f%%), file %.4f GB = %.3f%%\n", raw_bytes / 1e9,
         padded_bytes / 1e9, 100.0 * padded_bytes / raw_bytes, 100.0 * data_bytes / raw_bytes, off / 1e9, 100.0 * off / raw_bytes);
  printf("bits/weight: total %.4f = side %.4f + mag %.4f + sign %.4f (ideal, coded matrices) + chunk/expert headers, "
         "rANS flush, pad %.4f\n", padded_bytes * 8.0 / nw, ideal_side / nw, ideal_mag / nw, nonzero / nw,
         padded_bytes * 8.0 / nw - (ideal_side + ideal_mag + nonzero) / nw);
  printf("  mag: model %.4f bits/sym, empirical entropy %.4f ; side: model %.4f bits/block, entropy %.4f ; expert headers %.4f "
         "bits/w, 4K pad %.4f bits/w\n", ideal_mag / nmag_coded, ent_mag / nmag_coded, ideal_side / (nmag_coded / 32.0),
         ent_side / (nmag_coded / 32.0), hdr_bytes * 8.0 / nw, (padded_bytes - data_bytes) * 8.0 / nw);
  printf("experts %d: ratio min %.3f%% median %.3f%% max %.3f%%\n", NE, ratio[0], ratio[NE / 2], ratio[NE - 1]);
  return bad ? 2 : 0;
}
