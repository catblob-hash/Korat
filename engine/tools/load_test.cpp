// Uploader check: load_test <file.safetensors> [rounds] [max_GB]
// Reads every 2D tensor of the file (up to max_GB per round, default 4) with Uploader::read_rows into placed
// layouts — identity, padded rows, [16 | 16] row-group interleave, per-head (128-row) permutation, a random
// permutation — on the device and in pinned host memory, all queued in one UploadBatch, then compares each result
// with the same placement done on the CPU from the mapped file. Device results are checked through a copy queued on
// the main stream right after the batch (no host sync in between), as the engine uses its weights; small host
// buffers go through Uploader::copy + flush the same way. Also reports the round's read throughput.
#include <cinttypes>
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>
#include "core/os.h"
#include "runtime/runtime.h"
#include "runtime/datapath/datapath.h"
#include "core/safetensors.h"

using namespace korat;

int main(int argc, char** argv) {
  korat::os::init();
  if (argc < 2) {
    fprintf(stderr, "usage: load_test <file.safetensors> [rounds] [max_GB]\n");
    return 1;
  }
  const int rounds = argc > 2 ? atoi(argv[2]) : 3;
  const double max_gb = argc > 3 ? atof(argv[3]) : 4.0;
  device_init();
  SafeTensors st(argv[1]);
  std::vector<const TInfo*> ts;
  size_t total = 0;
  for (auto& kv : st.all()) {
    const TInfo& t = kv.second;
    if (t.shape.size() != 2 || t.nbytes < (64u << 10) || t.shape[0] < 2) continue;
    if (total + t.nbytes > max_gb * 1e9) continue;
    ts.push_back(&t);
    total += t.nbytes;
  }
  printf("%zu tensors, %.2f GB per round\n", ts.size(), total / 1e9);
  std::mt19937 rng(1234);
  int bad = 0;
  for (int round = 0; round < rounds; round++) {
    struct Case {
      const TInfo* t;
      RowDst d;
      DBuf dev;
      void* host = nullptr;
      size_t bytes = 0, rb = 0;
      int64_t rows = 0;
    };
    std::vector<Case> cs(ts.size());
    for (size_t i = 0; i < ts.size(); i++) {
      Case& c = cs[i];
      c.t = ts[i];
      c.rows = (int64_t)c.t->shape[0];
      c.rb = c.t->nbytes / (size_t)c.rows;
      const int kind = (int)((i + round) % 5);
      auto m = std::make_shared<std::vector<int>>(c.rows);
      for (int64_t r = 0; r < c.rows; r++) (*m)[r] = (int)r;
      if (kind == 2 && c.rows % 32 == 0) {  // [16 a | 16 b] interleave of the two halves
        const int64_t F = c.rows / 2;
        for (int64_t r = 0; r < c.rows; r++) {
          const int64_t h = r < F ? r : r - F;
          (*m)[r] = (int)(32 * (h / 16) + (r < F ? 0 : 16) + h % 16);
        }
      } else if (kind == 3 && c.rows % 128 == 0) {  // per 128-row head: halves swapped in 48 / 16-row pieces
        for (int64_t r = 0; r < c.rows; r++) {
          const int64_t d = r % 128, base = r - d;
          const int64_t nd = d < 48 ? d : d < 96 ? d + 16 : d < 112 ? d - 48 : d;
          (*m)[r] = (int)(base + nd);
        }
      } else if (kind == 4) {
        std::shuffle(m->begin(), m->end(), rng);
      }
      c.d.map = m;
      c.d.pitch = (kind == 1) ? c.rb + 128 : c.rb;
      c.d.device = (i % 3) != 0;
      c.bytes = (size_t)c.rows * c.d.pitch;
      if (c.d.device) {
        c.dev = DBuf(c.bytes, false);
        HIP_CHECK(hipMemset(c.dev.get(), 0xA5, c.bytes));
        c.d.base = c.dev.get();
      } else {
        c.host = pinned_alloc(c.bytes);
        memset(c.host, 0xA5, c.bytes);
        c.d.base = c.host;
      }
    }
    // small uploads (scales / norms): inline staging + GPU-side flush, read back through main-stream copies
    std::vector<std::vector<uint8_t>> small(64);
    std::vector<DBuf> sdev(small.size()), scopy(small.size());
    for (size_t i = 0; i < small.size(); i++) {
      small[i].resize(4096 + (size_t)(rng() % (512u << 10)));
      for (auto& x : small[i]) x = (uint8_t)rng();
      sdev[i] = DBuf(small[i].size(), false);
      scopy[i] = DBuf(small[i].size(), false);
      Uploader::get().copy(sdev[i].get(), small[i].data(), small[i].size());
      Uploader::get().flush();
      HIP_CHECK(hipMemcpyAsync(scopy[i].get(), sdev[i].get(), small[i].size(), hipMemcpyDeviceToDevice, st_main()));
    }
    Timer t;
    std::vector<DBuf> copies(cs.size());
    {
      UploadBatch b;
      {
        UploadBatch::Use use(b);
        for (auto& c : cs) st.read_rows(*c.t, c.d);
      }
      b.wait();
    }
    const double ms = t.ms();
    for (size_t i = 0; i < cs.size(); i++)  // queued behind the batch's flush, no host sync
      if (cs[i].d.device) {
        copies[i] = DBuf(cs[i].bytes, false);
        HIP_CHECK(hipMemcpyAsync(copies[i].get(), cs[i].dev.get(), cs[i].bytes, hipMemcpyDeviceToDevice, st_main()));
      }
    sync();
    for (size_t i = 0; i < small.size(); i++) {
      std::vector<uint8_t> got(small[i].size());
      d2h(got.data(), scopy[i].get(), got.size());
      if (got != small[i]) {
        bad++;
        printf("MISMATCH round %d: small upload %zu (%zu B)\n", round, i, got.size());
      }
    }
    for (size_t i = 0; i < cs.size(); i++) {
      Case& c = cs[i];
      std::vector<uint8_t> got(c.bytes);
      if (c.d.device) d2h(got.data(), copies[i].get(), c.bytes);
      else memcpy(got.data(), c.host, c.bytes);
      const uint8_t* src = st.data(*c.t);  // independent path: the mapping
      int64_t wrong = 0;
      for (int64_t r = 0; r < c.rows; r++)
        if (memcmp(got.data() + (size_t)(*c.d.map)[r] * c.d.pitch, src + (size_t)r * c.rb, c.rb)) wrong++;
      if (wrong) {
        bad++;
        printf("MISMATCH round %d %s (%" PRId64 " rows of %zu B, pitch %zu, %s): %" PRId64 " rows wrong\n", round, c.t->name.c_str(), c.rows,
               c.rb, c.d.pitch, c.d.device ? "device" : "host", wrong);
      }
      if (c.host) pinned_free(c.host);
    }
    printf("round %d: %.2f GB in %.0f ms = %.1f GB/s, %s\n", round, total / 1e9, ms, total / 1e6 / ms, bad ? "ERRORS" : "all rows match");
  }
  return bad ? 1 : 0;
}
