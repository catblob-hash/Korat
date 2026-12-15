// ggz_test GGUF [options]: encode every block-quantised tensor of a GGUF file with ggz at one or more budgets,
// verify the CPU decoder (all chunks) and the GPU decoder (bytes compared with the file), benchmark the GPU decoder.
//   --budget B[,B..]  coded steps per raw byte (0 = no limit); default 0
//   --L n             blocks per lane per chunk (default 8)
//   --types A,B       only these ggml types;  --names S  only tensors whose name contains S;  --max N tensors
//   --gpu             verify on the GPU;  --bench R  time R decodes of each tensor (implies --gpu)
//   --lat             also time one chunk alone and the first 1 MiB of the tensor
//   --threads T       CPU threads (default 12)
//   --batch R         also decode all selected tensors in one launch per budget (verify + R timed runs)
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <map>
#include <string>
#include <thread>
#include <vector>
#include "core/gguf.h"
#include "runtime/datapath/codec/ggz/ggz.h"
#include "runtime/datapath/codec/ggz/ggz_gpu.h"

using namespace korat;

#define CK(x)                                                                                          \
  do {                                                                                                 \
    hipError_t e_ = (x);                                                                               \
    if (e_ != hipSuccess) { fprintf(stderr, "HIP %s at %d\n", hipGetErrorString(e_), __LINE__); exit(1); } \
  } while (0)

static std::vector<std::string> split(const std::string& s) {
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

// a tensor kept for the batched decode
struct Kept {
  const uint8_t* data;
  size_t nbytes, nb;
  ggz::Plan pl;
  ggz::Code code;
  std::vector<uint32_t> lut;
};

struct Acc {
  double raw = 0, enc = 0, coded_steps = 0, blocks = 0, gpu_ms = 0, gpu_raw = 0, cpu_s = 0;
};

int main(int argc, char** argv) {
  if (argc < 2) { fprintf(stderr, "usage: ggz_test GGUF [options]\n"); return 2; }
  std::string path = argv[1], tnames, names;
  std::vector<double> budgets = {0};
  int L = 8, maxt = 1 << 30, threads = 12, bench = 0, batch = 0;
  bool gpu = false, lat = false;
  for (int i = 2; i < argc; i++) {
    std::string a = argv[i];
    auto nx = [&]() { return std::string(argv[++i]); };
    if (a == "--budget") { budgets.clear(); for (auto& s : split(nx())) budgets.push_back(atof(s.c_str())); }
    else if (a == "--L") L = atoi(nx().c_str());
    else if (a == "--types") tnames = nx();
    else if (a == "--names") names = nx();
    else if (a == "--max") maxt = atoi(nx().c_str());
    else if (a == "--threads") threads = atoi(nx().c_str());
    else if (a == "--gpu") gpu = true;
    else if (a == "--bench") { bench = atoi(nx().c_str()); gpu = true; }
    else if (a == "--lat") lat = true;
    else if (a == "--batch") { batch = atoi(nx().c_str()); gpu = true; }
    else { fprintf(stderr, "unknown option %s\n", a.c_str()); return 2; }
  }
  auto types = split(tnames);
  int fd = open(path.c_str(), O_RDONLY);
  if (fd < 0) { perror("open"); return 1; }
  struct stat stt;
  fstat(fd, &stt);
  const size_t fsize = stt.st_size;
  const uint8_t* base = (const uint8_t*)mmap(nullptr, fsize, PROT_READ, MAP_SHARED, fd, 0);
  std::map<std::string, std::string> meta;
  std::vector<gguf::Tensor> tens;
  size_t doff = 0;
  gguf::parse(base, fsize, path, meta, tens, doff);

  hipStream_t st = nullptr;
  uint8_t *d_src = nullptr, *d_out = nullptr, *d_lut = nullptr;
  ggz::GJob* d_jobs = nullptr;
  ggz::GTensor* d_t = nullptr;
  uint32_t* d_err = nullptr;
  size_t cap_src = 0, cap_out = 0, cap_jobs = 0;
  hipEvent_t e0, e1;
  if (gpu) {
    CK(hipSetDevice(0));
    CK(hipStreamCreateWithFlags(&st, hipStreamNonBlocking));
    CK(hipMalloc(&d_lut, ggz::kMaxModels * ggz::kProbScale * 4));
    CK(hipMalloc(&d_t, sizeof(ggz::GTensor)));
    CK(hipMalloc(&d_err, 4));
    CK(hipEventCreate(&e0));
    CK(hipEventCreate(&e1));
  }
  std::map<std::string, std::vector<Acc>> acc;
  std::vector<Acc> tot(budgets.size());
  std::vector<std::vector<Kept>> kept(budgets.size());
  double other = 0;
  int done = 0;
  for (auto& t : tens) {
    const auto& ti = gguf::info(t.type);
    if (!gguf::quant_type(t.type)) { other += t.nbytes; continue; }
    if (!types.empty() && std::find(types.begin(), types.end(), std::string(gguf::name(t.type))) == types.end()) continue;
    if (!names.empty() && t.name.find(names) == std::string::npos) continue;
    if (done++ >= maxt) break;
    const uint8_t* data = base + doff + t.offset;
    const size_t nb = t.nbytes / ti.bytes;
    const ggz::Spec sp = ggz::spec(t.type);
    if (sp.cls.empty()) { other += t.nbytes; continue; }
    auto& A = acc[gguf::name(t.type)];
    A.resize(budgets.size());
    printf("%-34s %-8s %9.2f MB", t.name.c_str(), gguf::name(t.type), t.nbytes / 1e6);
    for (size_t bi = 0; bi < budgets.size(); bi++) {
      ggz::Models mo;
      auto tp0 = std::chrono::steady_clock::now();
      ggz::Plan pl = ggz::choose_plan(sp, data, nb, budgets[bi], &mo, threads);
      ggz::Code code;
      ggz::encode(pl, mo, data, nb, L, &code, threads);
      const double enc_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - tp0).count();
      // CPU verify
      std::vector<uint8_t> sym;
      std::vector<uint32_t> fc;
      ggz::make_luts(mo, &sym, &fc);
      std::atomic<size_t> next{0}, bad{0};
      const auto tc0 = std::chrono::steady_clock::now();
      {
        std::vector<std::thread> th;
        for (int k = 0; k < threads; k++)
          th.emplace_back([&] {
            std::vector<uint8_t> out(code.chunk_blocks() * pl.bsz);
            for (size_t c; (c = next.fetch_add(1)) < code.nchunks();) {
              const size_t b0 = c * code.chunk_blocks(), n = std::min(code.chunk_blocks(), nb - b0);
              if (!ggz::decode_chunk(pl, sym.data(), fc.data(), code.bytes.data() + code.off[c], code.off[c + 1] - code.off[c],
                                     (int)n, out.data()) ||
                  memcmp(out.data(), data + b0 * pl.bsz, n * pl.bsz))
                bad++;
            }
          });
        for (auto& x : th) x.join();
      }
      const double cpu_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - tc0).count();
      const double encb = code.bytes.size() + mo.n * 512.0 + 4.0 * code.nchunks();
      Acc& a = A[bi];
      a.raw += t.nbytes;
      a.enc += encb;
      a.coded_steps += (double)pl.ncoded * nb;
      a.blocks += nb;
      tot[bi].raw += t.nbytes;
      tot[bi].enc += encb;
      tot[bi].coded_steps += (double)pl.ncoded * nb;
      tot[bi].cpu_s += cpu_s;
      a.cpu_s += cpu_s;
      printf(" | b%.3g %.4f st%d m%d%s", budgets[bi], encb / t.nbytes, pl.ncoded, pl.nmodels, bad ? " CPU-BAD" : "");
      if (batch && pl.ncoded) kept[bi].push_back(Kept{data, t.nbytes, nb, pl, code, ggz::gpu_lut(mo)});
      (void)enc_s;
      if (!gpu || pl.ncoded == 0 || batch) continue;
      // GPU
      const size_t nch = code.nchunks();
      if (code.bytes.size() + 8192 > cap_src) { if (d_src) CK(hipFree(d_src)); cap_src = code.bytes.size() + 8192; CK(hipMalloc(&d_src, cap_src)); }
      if (t.nbytes + 4096 > cap_out) { if (d_out) CK(hipFree(d_out)); cap_out = t.nbytes + 4096; CK(hipMalloc(&d_out, cap_out)); }
      const ggz::Launch lc = ggz::launch_for(pl.nmodels, pl.bsz);
      const size_t nj = (nch + lc.waves - 1) / lc.waves * lc.waves;
      if (nj > cap_jobs) { if (d_jobs) CK(hipFree(d_jobs)); cap_jobs = nj; CK(hipMalloc(&d_jobs, nj * sizeof(ggz::GJob))); }
      CK(hipMemcpyAsync(d_src, code.bytes.data(), code.bytes.size(), hipMemcpyHostToDevice, st));
      const std::vector<uint32_t> lut = ggz::gpu_lut(mo);
      CK(hipMemcpyAsync(d_lut, lut.data(), lut.size() * 4, hipMemcpyHostToDevice, st));
      ggz::GTensor gt = ggz::make_gtensor(pl, (uint64_t)d_lut);
      CK(hipMemcpyAsync(d_t, &gt, sizeof gt, hipMemcpyHostToDevice, st));
      std::vector<ggz::GJob> jobs(nj);
      for (size_t c = 0; c < nj; c++) {
        jobs[c].tensor = 0;
        if (c >= nch) { jobs[c].nblk = 0; jobs[c].src = (uint64_t)d_src; jobs[c].dst = (uint64_t)d_out; continue; }
        const size_t b0 = c * code.chunk_blocks();
        jobs[c].src = (uint64_t)(d_src + code.off[c]);
        jobs[c].dst = (uint64_t)(d_out + b0 * pl.bsz);
        jobs[c].nblk = (uint32_t)std::min(code.chunk_blocks(), nb - b0);
      }
      CK(hipMemcpyAsync(d_jobs, jobs.data(), nj * sizeof(ggz::GJob), hipMemcpyHostToDevice, st));
      CK(hipMemsetAsync(d_err, 0, 4, st));
      CK(hipMemsetAsync(d_out, 0xcd, t.nbytes, st));
      CK(ggz::decode(d_jobs, (int)nj, d_t, lc, d_err, st));
      std::vector<uint8_t> back(t.nbytes);
      uint32_t err = 0;
      CK(hipMemcpyAsync(back.data(), d_out, t.nbytes, hipMemcpyDeviceToHost, st));
      CK(hipMemcpyAsync(&err, d_err, 4, hipMemcpyDeviceToHost, st));
      CK(hipStreamSynchronize(st));
      const bool ok = !err && !memcmp(back.data(), data, t.nbytes);
      printf(" %s", ok ? "gpu-ok" : "GPU-BAD");
      if (!ok) {
        size_t i = 0, nbad = 0;
        while (i < t.nbytes && back[i] == data[i]) i++;
        for (size_t k = 0; k < t.nbytes; k++) nbad += back[k] != data[k];
        if (i < t.nbytes) {
          const size_t b = i / pl.bsz, c = b / code.chunk_blocks(), lb = b % code.chunk_blocks();
          printf(" [err %u, first bad byte %zu: chunk %zu group %zu lane %zu pos %zu (%s), %zu bad bytes, got %02x want %02x]", err, i, c,
                 lb / 32, lb % 32, i % pl.bsz, pl.steps[0].pos == i % pl.bsz ? "?" : "", nbad, back[i], data[i]);
          for (auto& s : pl.steps) if (s.pos == i % pl.bsz) printf(" step coded %d model %d cm %d", s.coded, s.model, s.cmask);
        }
      }
      if (bench) {
        // warm up: the clock governor only leaves the idle level after a few ms of sustained load
        {
          const auto w0 = std::chrono::steady_clock::now();
          while (std::chrono::duration<double>(std::chrono::steady_clock::now() - w0).count() < 0.25) {
            for (int r = 0; r < 8; r++) CK(ggz::decode(d_jobs, (int)nj, d_t, lc, d_err, st));
            CK(hipStreamSynchronize(st));
          }
        }
        CK(ggz::decode(d_jobs, (int)nj, d_t, lc, d_err, st));
        CK(hipStreamSynchronize(st));
#ifdef GGZ_PROF
        ggz::prof_reset();
#endif
        CK(hipEventRecord(e0, st));
        for (int r = 0; r < bench; r++) CK(ggz::decode(d_jobs, (int)nj, d_t, lc, d_err, st));
        CK(hipEventRecord(e1, st));
        CK(hipEventSynchronize(e1));
        float ms = 0;
        CK(hipEventElapsedTime(&ms, e0, e1));
        ms /= bench;
#ifdef GGZ_PROF
        {
          unsigned long long pr[10];
          ggz::prof_read(pr);
          const double ng = pr[5] ? (double)pr[5] : 1;
          printf(" [bench per group us: Astore %.2f Aload %.2f B %.2f CD %.2f; waves %.0f; clk %.0f MHz]", pr[1] / ng / 100,
                 pr[7] / ng / 100, pr[2] / ng / 100, pr[3] / ng / 100, (double)pr[6] / bench, pr[8] * 100.0 / (pr[4] ? pr[4] : 1));
        }
#endif
        printf(" %.1f GB/s", t.nbytes / ms / 1e6);
        a.gpu_ms += ms;
        a.gpu_raw += t.nbytes;
        tot[bi].gpu_ms += ms;
        tot[bi].gpu_raw += t.nbytes;
        if (lat) {
          // one chunk alone (4-job group with 3 padding jobs) and the first ~1 MiB of the tensor
          std::vector<ggz::GJob> one(lc.waves, jobs[nch > 4 ? nch / 2 : 0]);
          for (int k = 1; k < lc.waves; k++) one[k].nblk = 0;
          CK(hipMemcpyAsync(d_jobs, one.data(), lc.waves * sizeof(ggz::GJob), hipMemcpyHostToDevice, st));
          CK(ggz::decode(d_jobs, lc.waves, d_t, lc, d_err, st));
          CK(hipStreamSynchronize(st));
          {  // keep the clock up: ~50 ms of single-chunk launches
            const auto w0 = std::chrono::steady_clock::now();
            while (std::chrono::duration<double>(std::chrono::steady_clock::now() - w0).count() < 0.05)
              for (int r = 0; r < 20; r++) CK(ggz::decode(d_jobs, lc.waves, d_t, lc, d_err, st));
            CK(hipStreamSynchronize(st));
          }
#ifdef GGZ_PROF
          ggz::prof_reset();
#endif
          CK(hipEventRecord(e0, st));
          for (int r = 0; r < 20; r++) CK(ggz::decode(d_jobs, lc.waves, d_t, lc, d_err, st));
          CK(hipEventRecord(e1, st));
          CK(hipEventSynchronize(e1));
          CK(hipEventElapsedTime(&ms, e0, e1));
          const double chunk_us = ms / 20 * 1e3;
#ifdef GGZ_PROF
          {
            unsigned long long pr[10];
            ggz::prof_read(pr);
            const double nw = pr[6] ? (double)pr[6] : 1, ng = pr[5] ? (double)pr[5] : 1;
            printf(" [prof/wave us: init %.1f A %.1f B %.1f CD %.1f tot %.1f; per group us: Astore %.2f Aload %.2f B %.2f CD %.2f]",
                   pr[0] / nw / 100, (pr[1] + pr[7]) / nw / 100, pr[2] / nw / 100, pr[3] / nw / 100, pr[4] / nw / 100,
                   pr[1] / ng / 100, pr[7] / ng / 100, pr[2] / ng / 100, pr[3] / ng / 100);
            printf(" [clk %.0f MHz]", pr[8] * 100.0 / (pr[4] ? pr[4] : 1));
          }
#endif
          const size_t mib = std::min(nch, (size_t)((1 << 20) / (code.chunk_blocks() * pl.bsz) + 1));
          const size_t nm = std::min(nj, (mib + lc.waves - 1) / lc.waves * lc.waves);
          CK(hipMemcpyAsync(d_jobs, jobs.data(), nm * sizeof(ggz::GJob), hipMemcpyHostToDevice, st));
          CK(ggz::decode(d_jobs, (int)nm, d_t, lc, d_err, st));
          CK(hipEventRecord(e0, st));
          for (int r = 0; r < 20; r++) CK(ggz::decode(d_jobs, (int)nm, d_t, lc, d_err, st));
          CK(hipEventRecord(e1, st));
          CK(hipEventSynchronize(e1));
          CK(hipEventElapsedTime(&ms, e0, e1));
          printf(" chunk %.0fus 1MiB %.0fus", chunk_us, ms / 20 * 1e3);
          CK(hipMemcpyAsync(d_jobs, jobs.data(), nj * sizeof(ggz::GJob), hipMemcpyHostToDevice, st));
        }
      }
    }
    printf("\n");
    fflush(stdout);
  }
  // batched decode: every kept tensor of a budget in one launch (each workgroup one tensor)
  for (size_t bi = 0; bi < budgets.size() && batch; bi++) {
    auto& K = kept[bi];
    if (K.empty()) continue;
    int mm = 0, mb = 0;
    for (auto& k : K) { mm = std::max(mm, k.pl.nmodels); mb = std::max(mb, k.pl.bsz); }
    const ggz::Launch lc = ggz::launch_for(mm, mb);
    size_t csz = 0, osz = 0, lsz = 0, nj = 0;
    for (auto& k : K) {
      csz += (k.code.bytes.size() + 255) & ~(size_t)255;
      osz += (k.nbytes + 255) & ~(size_t)255;
      lsz += k.lut.size();
      nj += (k.code.nchunks() + lc.waves - 1) / lc.waves * lc.waves;
    }
    uint8_t *dc, *dout;
    uint32_t* dl;
    ggz::GTensor* dt;
    ggz::GJob* dj;
    CK(hipMalloc(&dc, csz + 8192));
    CK(hipMalloc(&dout, osz));
    CK(hipMalloc(&dl, lsz * 4));
    CK(hipMalloc(&dt, K.size() * sizeof(ggz::GTensor)));
    CK(hipMalloc(&dj, nj * sizeof(ggz::GJob)));
    std::vector<ggz::GTensor> gts;
    std::vector<ggz::GJob> jobs;
    std::vector<size_t> oo;
    size_t co = 0, ooff = 0, lo = 0;
    double raw = 0;
    for (size_t ti = 0; ti < K.size(); ti++) {
      auto& k = K[ti];
      CK(hipMemcpyAsync(dc + co, k.code.bytes.data(), k.code.bytes.size(), hipMemcpyHostToDevice, st));
      CK(hipMemcpyAsync(dl + lo, k.lut.data(), k.lut.size() * 4, hipMemcpyHostToDevice, st));
      gts.push_back(ggz::make_gtensor(k.pl, (uint64_t)(dl + lo)));
      const size_t nch = k.code.nchunks(), cb = k.code.chunk_blocks();
      for (size_t c = 0; c < (nch + lc.waves - 1) / lc.waves * lc.waves; c++) {
        ggz::GJob j{};
        j.tensor = (uint32_t)ti;
        if (c < nch) {
          j.src = (uint64_t)(dc + co + k.code.off[c]);
          j.dst = (uint64_t)(dout + ooff + c * cb * k.pl.bsz);
          j.nblk = (uint32_t)std::min(cb, k.nb - c * cb);
        } else {
          j.src = (uint64_t)dc;
          j.dst = (uint64_t)dout;
        }
        jobs.push_back(j);
      }
      oo.push_back(ooff);
      co += (k.code.bytes.size() + 255) & ~(size_t)255;
      ooff += (k.nbytes + 255) & ~(size_t)255;
      lo += k.lut.size();
      raw += k.nbytes;
    }
    CK(hipMemcpyAsync(dt, gts.data(), gts.size() * sizeof(ggz::GTensor), hipMemcpyHostToDevice, st));
    CK(hipMemcpyAsync(dj, jobs.data(), jobs.size() * sizeof(ggz::GJob), hipMemcpyHostToDevice, st));
    CK(hipMemsetAsync(d_err, 0, 4, st));
    CK(hipMemsetAsync(dout, 0xcd, osz, st));
    CK(ggz::decode(dj, (int)nj, dt, lc, d_err, st));
    std::vector<uint8_t> back(osz);
    uint32_t err = 0;
    CK(hipMemcpyAsync(back.data(), dout, osz, hipMemcpyDeviceToHost, st));
    CK(hipMemcpyAsync(&err, d_err, 4, hipMemcpyDeviceToHost, st));
    CK(hipStreamSynchronize(st));
    size_t nbad = 0;
    for (size_t ti = 0; ti < K.size(); ti++) nbad += memcmp(back.data() + oo[ti], K[ti].data, K[ti].nbytes) != 0;
    {
      const auto w0 = std::chrono::steady_clock::now();
      while (std::chrono::duration<double>(std::chrono::steady_clock::now() - w0).count() < 0.25) {
        for (int r = 0; r < 4; r++) CK(ggz::decode(dj, (int)nj, dt, lc, d_err, st));
        CK(hipStreamSynchronize(st));
      }
    }
    CK(hipEventRecord(e0, st));
    for (int r = 0; r < batch; r++) CK(ggz::decode(dj, (int)nj, dt, lc, d_err, st));
    CK(hipEventRecord(e1, st));
    CK(hipEventSynchronize(e1));
    float ms = 0;
    CK(hipEventElapsedTime(&ms, e0, e1));
    ms /= batch;
    double enc = 0;
    for (auto& k : K) enc += k.code.bytes.size();
    printf("BATCH    b%-6.3g %zu tensors %8.1f MB raw -> %.4f, %zu chunks (L %d, %d waves/WG, mq %d): %s, %.3f ms = %.1f GB/s raw-eq\n",
           budgets[bi], K.size(), raw / 1e6, enc / raw, jobs.size(), L, lc.waves, lc.mq,
           err || nbad ? "GPU-BAD" : "gpu-ok", ms, raw / ms / 1e6);
    CK(hipFree(dc));
    CK(hipFree(dout));
    CK(hipFree(dl));
    CK(hipFree(dt));
    CK(hipFree(dj));
  }
  printf("\n==== per type (encoded / raw; coded steps per raw byte; GPU raw-eq GB/s)\n");
  for (auto& [k, v] : acc)
    for (size_t bi = 0; bi < v.size(); bi++)
      printf("%-8s b%-6.3g %8.1f MB  %.4f  steps/B %.3f%s\n", k.c_str(), budgets[bi], v[bi].raw / 1e6, v[bi].enc / v[bi].raw,
             v[bi].coded_steps / v[bi].raw,
             v[bi].gpu_ms > 0 ? (" " + std::to_string(v[bi].gpu_raw / v[bi].gpu_ms / 1e6) + " GB/s").c_str() : "");
  for (size_t bi = 0; bi < budgets.size(); bi++)
    printf("TOTAL    b%-6.3g %8.1f MB quant -> %.4f (file incl. %.1f MB other: %.4f)  steps/B %.3f  CPU decode+cmp %.2f GB/s (%d threads)%s\n", budgets[bi],
           tot[bi].raw / 1e6, tot[bi].enc / tot[bi].raw, other / 1e6, (tot[bi].enc + other) / (tot[bi].raw + other),
           tot[bi].coded_steps / tot[bi].raw, tot[bi].raw / tot[bi].cpu_s / 1e9, threads,
           tot[bi].gpu_ms > 0 ? (" " + std::to_string(tot[bi].gpu_raw / tot[bi].gpu_ms / 1e6) + " GB/s").c_str() : "");
  return 0;
}
