// korat-ds4: DeepSeek-V4.1 engine CLI
//   korat-ds4 [options] <hf_dir> <shard_dir> logits <ids.json> <split> <out_dir>
//       prefill ids[0:split] in chunks, then decode the rest one token at a time (teacher forcing); writes
//       out_dir/logits.f32 = [rows][vocab] for every row (prefill rows and decode rows) and the per-layer dumps
//   korat-ds4 [options] <hf_dir> <shard_dir> gen <ids.json> <n>        greedy continuation, timing
// options: --layers N  --ctx N  --chunk N  --no-engram  --engram-json F  --expert-vram-gb G  --dump DIR  --trace F
#include <algorithm>
#include <cmath>
#include <cstring>
#include <random>
#include <fstream>
#include <nlohmann/json.hpp>
#include "core/common.h"
#include "runtime/runtime.h"
#include "runtime/datapath/datapath.h"
#include "ds4/ds4.h"
#include "ds4/experts.h"
#include "ds4/engram.h"
#include "runtime/datapath/codec/mx4v2/mx4v2_gpu.h"
#include "device/gpu.h"
#include "arch/kernels.h"
#include "runtime/ops.h"
#include "core/os.h"
#include "runtime/datapath/moe/cache.h"

using namespace korat;
using namespace korat::ds4;
using json = nlohmann::json;

static std::vector<int> read_ids(const std::string& p) {
  std::ifstream f(p);
  if (!f) FAIL("cannot open %s", p.c_str());
  json j = json::parse(f);
  if (j.is_object()) j = j.at("ids");
  return j.get<std::vector<int>>();
}

int main(int argc, char** argv) {
  korat::os::init();
  try {
    RunOpts o;
    float temp = 0.f, top_p = 1.f;
    unsigned long long seed = 1234;
    o.engram_json = std::string(getenv("HOME")) + "/ds41/work/ref/engram.json";
    std::vector<std::string> pos;
    for (int i = 1; i < argc; i++) {
      std::string a = argv[i];
      auto next = [&]() -> std::string {
        if (i + 1 >= argc) FAIL("%s needs a value", a.c_str());
        return argv[++i];
      };
      if (a == "--layers") o.layers = std::stoi(next());
      else if (a == "--ctx") o.max_ctx = std::stoi(next());
      else if (a == "--chunk") o.chunk = std::stoi(next());
      else if (a == "--max-prefill") o.max_prefill = std::stoi(next());
      else if (a == "--no-engram") o.engram = false;
      else if (a == "--engram-json") o.engram_json = next();
      else if (a == "--expert-vram-gb") o.expert_vram_gb = std::stod(next());
      else if (a == "--expert-ram-gb") o.expert_ram_gb = std::stod(next());
      else if (a == "--store") o.store = next();
      else if (a == "--dump") o.dump_dir = next();
      else if (a == "--trace") o.trace = next();
      else if (a == "--first-layer") o.first_layer = std::stoi(next());
      else if (a == "--temp") temp = std::stof(next());
      else if (a == "--top-p") top_p = std::stof(next());
      else if (a == "--seed") seed = std::stoull(next());
      else if (a == "--input") o.input = next();
      else pos.push_back(a);
    }
    if (!pos.empty() && pos[0] == "bench-gemv") {
      // GEMV bandwidth on the decode shapes, rotating over > 512 MB of weights (not cache resident)
      device_init();
      struct Shape { const char* name; kern::ds4::WF f; int N, K; };
      const Shape shapes[] = {{"wq_b fp8", kern::ds4::WF::FP8B, 32768, 1280}, {"wo_b fp8", kern::ds4::WF::FP8B, 5120, 8192},
                              {"wq_a fp8", kern::ds4::WF::FP8B, 1280, 5120},  {"sh13 fp8", kern::ds4::WF::FP8B, 4608, 5120},
                              {"sh2 fp8", kern::ds4::WF::FP8B, 5120, 2304},   {"ex13 fp4", kern::ds4::WF::FP4, 4608, 5120},
                              {"ex2 fp4", kern::ds4::WF::FP4, 5120, 2304},    {"head bf16", kern::ds4::WF::BF16, 129280, 5120}};
      for (int M : {1, 4}) {
        for (const Shape& s : shapes) {
          const size_t wb = s.f == kern::ds4::WF::FP4 ? (size_t)s.N * s.K / 2
                            : s.f == kern::ds4::WF::FP8B ? (size_t)s.N * s.K : (size_t)s.N * s.K * 2;
          const size_t sb = s.f == kern::ds4::WF::FP4 ? (size_t)s.N * s.K / 32 : (size_t)((s.N + 31) / 32) * (s.K / 32);
          const int copies = (int)std::max<size_t>(2, (size_t)(768 << 20) / (wb + sb));
          DBuf w((wb + sb) * copies, false), x((size_t)8 * s.K * 2, false), out((size_t)8 * s.N * 4, false);
          HIP_CHECK(hipMemset(w.get(), 0x11, w.size()));
          HIP_CHECK(hipMemset(x.get(), 0, x.size()));
          kern::ds4::GemvA g;
          g.x = x.as<bf16_t>(); g.ldx = s.K; g.M = M; g.ob = out.as<bf16_t>(); g.ldo = s.N;
          g.w.f = s.f; g.w.N = s.N; g.w.K = s.K;
          auto run = [&](int it) {
            g.w.w = w.as<uint8_t>() + (size_t)(it % copies) * (wb + sb);
            g.w.s = g.w.w + wb;
            kern::ds4::gemv(g, st_main());
          };
          for (int i = 0; i < copies; i++) run(i);
          korat::sync();
          const int iters = copies * 4;
          hipEvent_t a, b;
          HIP_CHECK(hipEventCreate(&a));
          HIP_CHECK(hipEventCreate(&b));
          HIP_CHECK(hipEventRecord(a, st_main()));
          for (int i = 0; i < iters; i++) run(i);
          HIP_CHECK(hipEventRecord(b, st_main()));
          HIP_CHECK(hipEventSynchronize(b));
          float ms;
          HIP_CHECK(hipEventElapsedTime(&ms, a, b));
          const double us = ms * 1e3 / iters;
          printf("M=%d %-10s N=%6d K=%5d  %8.1f us  %6.1f GB/s\n", M, s.name, s.N, s.K, us, (wb + sb) / us / 1e3);
        }
      }
      return 0;
    }
    if (!pos.empty() && pos[0] == "hash-test") {  // hash-test <hf_dir> <shard_dir> <ids.json> <out.i64>: engram row ids
      if (pos.size() < 5) FAIL("hash-test <hf> <shards> <ids.json> <out>");
      Config c = load_config(pos[1]);
      Ckpt ck(pos[1], pos[2]);
      Engram eg(o.engram_json, ck, c);
      auto ids = read_ids(pos[3]);
      std::vector<int64_t> h;
      eg.hash(ids.data(), (int)ids.size(), h);
      FILE* f = fopen(pos[4].c_str(), "wb");
      fwrite(h.data(), 8, h.size(), f);
      fclose(f);
      printf("%zu ids\n", h.size());
      return 0;
    }
    if (!pos.empty() && pos[0] == "bench-gemm") {  // prefill GEMM shapes (bf16 x bf16 -> bf16), M N K triples
      device_init();
      const int shapes[][3] = {{256, 1280, 5120}, {256, 32768, 1280}, {256, 512, 5120}, {256, 5120, 8192},
                               {256, 4608, 5120}, {1024, 1280, 5120}, {4096, 1280, 5120}};
      for (auto& sh : shapes) {
        const int M = sh[0], N = sh[1], K = sh[2];
        DBuf x((size_t)M * K * 2, false), w((size_t)N * K * 2, false), o((size_t)M * N * 2, false);
        HIP_CHECK(hipMemset(x.get(), 0, x.size()));
        HIP_CHECK(hipMemset(w.get(), 0, w.size()));
        for (int i = 0; i < 3; i++)
          rt::gemm_bf16(x.as<bf16_t>(), K, w.as<bf16_t>(), K, M, N, K, kern::GemmOut{o.get(), (int64_t)N, kern::OutMode::StoreBF16}, st_main());
        korat::sync();
        Timer t;
        const int it = 20;
        for (int i = 0; i < it; i++)
          rt::gemm_bf16(x.as<bf16_t>(), K, w.as<bf16_t>(), K, M, N, K, kern::GemmOut{o.get(), (int64_t)N, kern::OutMode::StoreBF16}, st_main());
        korat::sync();
        const double ms = t.ms() / it;
        printf("gemm_bf16 M=%5d N=%6d K=%5d: %8.3f ms  %7.1f TFLOPS\n", M, N, K, ms, 2.0 * M * N * K / (ms * 1e9));
      }
      return 0;
    }
    if (!pos.empty() && pos[0] == "bench-path") {
      // RAM hot cache -> GPU: compressed blobs of one layer in pinned RAM, H2D (copy stream) + GPU decode into VRAM
      // slots (decode stream), batches of B experts; raw-equivalent GB/s. usage: bench-path <file.mx4v2> [B...]
      device_init();
      if (pos.size() < 2) FAIL("bench-path <L.mx4v2> [batch ...]");
      const int fd = os::open_read(pos[1]);
      if (fd < 0) FAIL("open %s", pos[1].c_str());
      Mx4v2Head h;
      std::string err;
      if (!datapath::read_mx4v2_head(fd, &h, &err)) FAIL("%s", err.c_str());
      Mx4v2Models models;
      models.lds_per_wgp = device::lds_per_wgp();
      models.grid_wgp = device::gpu().wgps;
      HIP_CHECK(mx4v2_models_add(models, h));
      const int n = (int)h.dir.size();
      size_t mx = 0, tot = 0;
      for (auto& d : h.dir) { mx = std::max<size_t>(mx, d.bytes); tot += d.bytes; }
      const size_t sb = align_up(mx, 4096) + MX4V2_BLOB_SLACK;
      uint8_t* ram = (uint8_t*)pinned_alloc((size_t)n * sb);
      for (int i = 0; i < n; i++)
        if (!datapath::read_full(fd, ram + (size_t)i * sb, h.dir[i].bytes, h.dir[i].off)) FAIL("read");
      const int S = 24, V = 32;
      DBuf stage((size_t)S * sb, false), slots((size_t)V * MX4V2_SLOT_BYTES, false), djobs((size_t)S * sizeof(Mx4v2Job), false);
      hipStream_t cs, ds;
      HIP_CHECK(hipStreamCreateWithFlags(&cs, hipStreamNonBlocking));
      HIP_CHECK(hipStreamCreateWithFlags(&ds, hipStreamNonBlocking));
      std::vector<hipEvent_t> ev(S), dev(S);
      for (int i = 0; i < S; i++) {
        HIP_CHECK(hipEventCreateWithFlags(&ev[i], hipEventDisableTiming));
        HIP_CHECK(hipEventCreateWithFlags(&dev[i], hipEventDisableTiming));
        HIP_CHECK(hipEventRecord(dev[i], ds));
      }
      DBuf istage((size_t)4 * sb, false);
      if (getenv("BENCH_NO_H2D") || getenv("BENCH_INDEP"))
        for (int i = 0; i < S; i++)
          HIP_CHECK(hipMemcpy(stage.as<uint8_t>() + (size_t)i * sb, ram + (size_t)i * sb, h.dir[i].bytes, hipMemcpyHostToDevice));
      // job arrays: pinned (a pageable hipMemcpyAsync blocks until its stream drains, which serialises copy and decode)
      Mx4v2Job* hj = nullptr;
      HIP_CHECK(hipHostMalloc((void**)&hj, (size_t)S * sizeof(Mx4v2Job), hipHostMallocDefault));
      hipEvent_t jev[2];  // per half of the pinned job array: its last H2D is done
      for (auto& e : jev) {
        HIP_CHECK(hipEventCreateWithFlags(&e, hipEventDisableTiming));
        HIP_CHECK(hipEventRecord(e, ds));
      }
      std::vector<int> batches;
      for (size_t i = 2; i < pos.size(); i++) batches.push_back(std::stoi(pos[i]));
      if (batches.empty()) batches = {1, 6, 12, 24};
      printf("%s: %d experts, %.2f MB avg blob (%.2f%% of raw)\n", pos[1].c_str(), n, tot / 1e6 / n,
             100.0 * tot / ((double)n * MX4V2_SLOT_BYTES));
      for (int B : batches) {
        if (B > S / 2) B = S / 2;
        for (int pass = 0; pass < 2; pass++) {  // warm-up, then timed
          Timer t;
          int e = 0, si = 0;
          const int total = pass ? n * 2 : 48;
          std::vector<Mx4v2Job> jobs(B);
          for (int done = 0; done < total; done += B) {
            const int nb = std::min(B, total - done);
            for (int j = 0; j < nb; j++, e = (e + 1) % n, si = (si + 1) % S) {
              if (!getenv("BENCH_INDEP") && !getenv("BENCH_NO_CWAIT"))
                HIP_CHECK(hipStreamWaitEvent(cs, dev[si], 0));  // staging buffer free
              uint8_t* stg = stage.as<uint8_t>() + (size_t)si * sb;
              const bool indep = getenv("BENCH_INDEP") != nullptr;  // copies and decodes on disjoint buffers, no events
              if (!getenv("BENCH_NO_H2D"))
                HIP_CHECK(hipMemcpyAsync(indep ? (uint8_t*)istage.get() + (size_t)(si % 4) * sb : stg, ram + (size_t)e * sb,
                                         h.dir[e].bytes, hipMemcpyHostToDevice, cs));
              if (!indep && !getenv("BENCH_NO_DWAIT")) {  // decode waits for its copy
                HIP_CHECK(hipEventRecord(ev[si], cs));
                HIP_CHECK(hipStreamWaitEvent(ds, ev[si], 0));
              }
              jobs[j] = Mx4v2Job{stg, slots.as<uint8_t>() + (size_t)((done + j) % V) * MX4V2_SLOT_BYTES};
            }
            const int half = done / B % 2;
            Mx4v2Job* hb = hj + half * (S / 2);
            HIP_CHECK(hipEventSynchronize(jev[half]));  // this half of the pinned job array is free again
            memcpy(hb, jobs.data(), nb * sizeof(Mx4v2Job));
            HIP_CHECK(hipMemcpyAsync(djobs.as<Mx4v2Job>() + half * (S / 2), hb, nb * sizeof(Mx4v2Job),
                                     hipMemcpyHostToDevice, ds));
            HIP_CHECK(hipEventRecord(jev[half], ds));
            if (!getenv("BENCH_NO_DECODE")) {
              const char* bp = getenv("BENCH_PART");  // w13 | w2: decode one part only
              if (bp)
                HIP_CHECK(mx4v2_decode_raw_part(djobs.as<Mx4v2Job>() + half * (S / 2), nb,
                                                strcmp(bp, "w2") ? MX4V2_W13 : MX4V2_W2, models, ds));
              else
                HIP_CHECK(mx4v2_decode_raw(djobs.as<Mx4v2Job>() + half * (S / 2), nb, models, ds));
            }
            for (int j = 0; j < nb; j++) HIP_CHECK(hipEventRecord(dev[(si - nb + j + S) % S], ds));
          }
          HIP_CHECK(hipStreamSynchronize(cs));
          HIP_CHECK(hipStreamSynchronize(ds));
          const double ms = t.ms();
          if (pass)
            printf("batch %2d: %d experts in %.1f ms = %.3f ms/expert, %.1f GB/s compressed over H2D, %.1f GB/s raw-equivalent\n",
                   B, total, ms, ms / total, (double)tot / n * total / (ms * 1e6),
                   (double)MX4V2_SLOT_BYTES * total / (ms * 1e6));
        }
      }
      if (uint32_t e = mx4v2_get_error(models)) FAIL("decoder error %u", e);
      pinned_free(ram);
      return 0;
    }
    if (pos.size() < 3) {
      fprintf(stderr, "usage: korat-ds4 [options] <hf_dir> <shard_dir> logits|gen ...\n");
      return 2;
    }
    device_init();
    Model m(pos[0], pos[1], o);
    const std::string cmd = pos[2];
    if (cmd == "logits") {
      if (pos.size() < 6) FAIL("logits <ids.json> <split> <out_dir>");
      auto ids = read_ids(pos[3]);
      const int split = std::stoi(pos[4]);
      const std::string out = pos[5];
      if (!o.dump_dir.empty()) {
        for (int l = 0; l < 64; l++) remove((o.dump_dir + strf("/h%d.f32", l)).c_str());
      }
      std::vector<float> all;
      Timer t;
      std::vector<int> pre(ids.begin(), ids.begin() + split);
      // KORAT_DS4_LM_PREFILL=1: prefill layer-major (no per-row logits for the prompt), as a chat turn would
      m.forward(pre, nullptr, getenv("KORAT_DS4_LM_PREFILL") ? nullptr : &all);
      const double tp = t.ms();
      LOGI("prefill %d tokens: %.1f ms", split, tp);
      if (getenv("KORAT_PROFILE")) fprintf(stderr, "prefill profile:\n%s", m.prof_report().c_str());
      const ExpertStats st0 = m.experts().stats();
      t.reset();
      for (size_t i = split; i < ids.size(); i++) m.forward({ids[i]}, nullptr, &all);
      const double td = t.ms();
      LOGI("decode %zu tokens: %.1f ms (%.1f ms/token)", ids.size() - split, td,
           ids.size() > (size_t)split ? td / (ids.size() - split) : 0.0);
      {
        const ExpertStats& s1 = m.experts().stats();
        const double used = s1.bytes_used - st0.bytes_used, nv = s1.bytes_nvme - st0.bytes_nvme;
        if (td > 0)
          LOGI("decode expert path: %.2f GB used -> effective %.1f GB/s over the decode wall time; nvme %.2f GB (%.1f GB/s)",
               used / 1e9, used / (td * 1e6), nv / 1e9, nv / (td * 1e6));
      }
      if (!all.empty()) {
        FILE* f = fopen((out + "/logits.f32").c_str(), "wb");
        if (!f) FAIL("cannot write %s/logits.f32", out.c_str());
        fwrite(all.data(), 4, all.size(), f);
        fclose(f);
        const int V = m.cfg().vocab;
        std::string s;
        for (size_t r = 0; r < all.size() / V; r++) {
          std::vector<float> row(all.begin() + r * V, all.begin() + (r + 1) * V);
          s += strf(" %d", m.argmax(row));
        }
        LOGI("argmax per row:%s", s.c_str());
      }
      LOGI("%s", m.experts().stats().str().c_str());
      if (getenv("KORAT_PROFILE")) fprintf(stderr, "decode profile:\n%s", m.prof_report().c_str());
    } else if (cmd == "gen") {
      if (pos.size() < 5) FAIL("gen <ids.json> <n>");
      auto ids = read_ids(pos[3]);
      const int n = std::stoi(pos[4]);
      std::vector<float> lg;
      // KORAT_DS4_REPEAT=N (timing): N untimed prefills of the same prompt first (experts and engram rows cached)
      for (int r = getenv("KORAT_DS4_REPEAT") ? atoi(getenv("KORAT_DS4_REPEAT")) : 0; r > 0; r--) {
        m.forward(ids, &lg);
        m.reset();
        m.prof_report();
        m.experts().stats() = ExpertStats{};
      }
      Timer t;
      m.forward(ids, &lg);
      LOGI("prefill %zu tokens: %.1f ms", ids.size(), t.ms());
      LOGI("%s", m.experts().stats().str().c_str());
      if (getenv("KORAT_PROFILE")) fprintf(stderr, "prefill profile:\n%s", m.prof_report().c_str());
      m.experts().stats() = ExpertStats{};
      std::vector<int> out;
      std::mt19937_64 rng(seed);
      // temperature + nucleus sampling on the host (greedy when temp == 0)
      auto pick = [&](const std::vector<float>& l) -> int {
        if (temp <= 0.f) return m.argmax(l);
        const float mx = *std::max_element(l.begin(), l.end());
        std::vector<std::pair<float, int>> p;
        p.reserve(l.size());
        double z = 0;
        for (size_t i = 0; i < l.size(); i++) {
          const double e = std::exp((double)(l[i] - mx) / temp);
          if (e > 1e-12) { p.push_back({(float)e, (int)i}); z += e; }
        }
        // nucleus over the 4096 most likely tokens (sorting the whole vocabulary costs ms per token)
        const size_t top = std::min<size_t>(4096, p.size());
        std::nth_element(p.begin(), p.begin() + (top - 1), p.end(), [](auto& a, auto& b) { return a.first > b.first; });
        p.resize(top);
        std::sort(p.begin(), p.end(), [](auto& a, auto& b) { return a.first > b.first; });
        double c = 0;
        size_t keep = p.size();
        for (size_t i = 0; i < p.size(); i++) {
          c += p[i].first / z;
          if (c >= top_p) { keep = i + 1; break; }
        }
        double zz = 0;
        for (size_t i = 0; i < keep; i++) zz += p[i].first;
        double r = std::uniform_real_distribution<double>(0, zz)(rng);
        for (size_t i = 0; i < keep; i++) {
          r -= p[i].first;
          if (r <= 0) return p[i].second;
        }
        return p[keep - 1].second;
      };
      t.reset();
      for (int i = 0; i < n; i++) {
        const int tok = pick(lg);
        out.push_back(tok);
        printf("%d\n", tok);
        fflush(stdout);
        if (tok == m.cfg().eos) break;
        m.forward({tok}, &lg);
      }
      const double ms = t.ms();
      LOGI("decode %zu tokens: %.1f ms, %.2f tok/s", out.size(), ms, out.size() * 1e3 / ms);
      LOGI("%s", m.experts().stats().str().c_str());
      if (getenv("KORAT_PROFILE")) fprintf(stderr, "decode profile:\n%s", m.prof_report().c_str());
    } else {
      FAIL("unknown command %s", cmd.c_str());
    }
  } catch (const std::exception& e) {
    fprintf(stderr, "error: %s\n", e.what());
    return 1;
  }
  return 0;
}
