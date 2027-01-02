
// Blocks of constructed numbers: signs and mantissas drawn alike, exponents of 1 to 40 kinds (the last of them at the most words a block may have) or of all 256 (stored raw).
// With REPS the times of both for experts of 512 x 2048 (gate and up, down), 1 to 32 a launch.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include "arch/layout.h"
#include "core/common.h"
#include "device/path.h"
#include "runtime/datapath/codec/x16.h"
#include "runtime/datapath/codec/x16_gpu.h"
#include "runtime/datapath/copy.h"
#include "runtime/runtime.h"

namespace korat::llm {
namespace {
struct Set {
  std::vector<uint8_t> data;
  std::vector<x16::Blk> b;
  std::vector<std::vector<uint32_t>> lut;
  size_t words = 0, elems = 0, raw = 0;
};

// n numbers whose exponents have `kinds` values, the k-th 2^(-k / flat) as frequent
std::vector<uint16_t> numbers(std::mt19937& g, size_t n, int kinds, double flat) {
  std::vector<double> w;
  for (int k = 0; k < kinds; k++) w.push_back(std::exp2(-k / flat));
  std::discrete_distribution<int> d(w.begin(), w.end());
  std::vector<uint16_t> x(n);
  for (auto& v : x) v = (uint16_t)(((g() & 1) << 15) | (((90 + d(g)) & 255) << 7) | (g() & 127));
  return x;
}

// a matrix of `rows` x `row` numbers in blocks of `block`, into `s` at element `at` of the output: whole rows in fragments (frag) or one behind the other; r0: its first row
void add(Set& s, const std::vector<uint16_t>& x, int row, int block, uint64_t at, bool frag, uint32_t r0 = 0) {
  uint64_t h[256] = {};
  x16::exp_hist(x.data(), x.size(), h);
  const x16::Table t = x16::make_table(h);
  for (size_t i = 0; i < x.size(); i += block) {
    const int n = (int)std::min<size_t>(block, x.size() - i);
    const size_t o = s.data.size();
    x16::encode_block(x.data() + i, n, t, s.data);
    uint32_t w[2];
    memcpy(w, s.data.data() + o, 8);
    s.words = std::max<size_t>(s.words, w[0]), s.raw += w[1] & 1;
    s.b.push_back({o, at + (frag ? 0 : i), (uint32_t)n, (uint32_t)s.lut.size(), frag ? (uint32_t)row : 0, frag ? r0 + (uint32_t)(i / row) : 0});
  }
  while (s.b.size() % 4) s.b.push_back({0, 0, 0, 0});  // (a workgroup has one table)
  s.lut.push_back(x16::make_lut(t));
  s.elems += x.size();
}

struct Dev {
  DBuf data, b, lut;
  int nb;
  Dev(const Set& s) : data(upload(s.data)), b(upload(s.b)), nb((int)s.b.size()) {
    std::vector<uint32_t> l;
    for (auto& x : s.lut) l.insert(l.end(), x.begin(), x.end());
    lut = upload(l);
  }
  void run(DBuf& out, bool hip) const {
    device::set_hip(hip ? (int64_t)device::Family::Io : 0);
    x16::decode_gpu(data.as<uint8_t>(), b.as<x16::Blk>(), nb, lut.as<uint32_t>(), out.as<uint16_t>(), st_main());
    device::set_hip(-1);
  }
};
}  // namespace

int x16_test(int reps) {
  std::mt19937 g(5);
  int cases = 0, bad = 0;
  struct Kind { int kinds; double flat; };
  const Kind kinds[] = {{1, 1}, {2, 1}, {9, 1.2}, {14, 4}, {17, 40}, {40, 9}, {256, 1e6}};
  struct Shape { int rows, row, block, r0; bool frag; };
  const Shape shapes[] = {{64, 2048, 16384, 0, true}, {64, 1024, 16384, 0, true}, {128, 512, 16384, 64, true}, {40, 512, 8192, 4, true}, {32, 2048, 8192, 20, true}, {36, 512, 512 * 12, 0, true},
                          {24, 1024, 2048, 3, true}, {33, 2048, 2048, 0, true}, {18, 640, 1920, 5, true}, {50, 2560, 2560, 0, false}, {7, 96, 96, 0, false}, {5, 32, 32, 0, false},
                          {33, 512, 16384, 0, false}, {16, 3072, 15360, 0, false}};
  for (const Kind& k : kinds)
    for (const Shape& s : shapes) {
      Set S;
      const auto x = numbers(g, (size_t)s.rows * s.row, k.kinds, k.flat);
      const size_t R = s.frag ? (s.r0 + s.rows + 127) / 64 * 64 : s.rows, all = R * s.row + 64;
      add(S, x, s.row, s.block, 32, s.frag, s.r0);
      std::vector<uint16_t> want(all, 0xEEEE);
      for (int r = 0; r < s.rows; r++)
        for (int c = 0; c < s.row; c++) {
          const int64_t rb = s.row * 2, b = c * 2;
          const int64_t o = s.frag ? kern::lay_row(kern::Layout::Frag, r + s.r0, rb) + kern::lay_col(kern::Layout::Frag, b / 16) + b % 16 : r * rb + b;
          want[32 + o / 2] = x[(size_t)r * s.row + c];
        }
      Dev d(S);
      for (int hip = 0; hip < 2; hip++) {
        DBuf out = upload(std::vector<uint16_t>(all, 0xEEEE));
        d.run(out, hip);
        korat::sync();
        const auto y = download<uint16_t>(out.get(), all);
        size_t n = 0;
        for (size_t i = 0; i < all; i++) n += y[i] != want[i];
        cases++;
        if (n) bad++, printf("  %s: %d x %d in blocks of %d from row %d%s, %d exponents (up to %zu words, %zu raw): %zu of %zu numbers wrong\n", hip ? "hip" : "asm", s.rows, s.row, s.block, s.r0, s.frag ? " in fragments" : "",
                             k.kinds, S.words, S.raw, n, all);
      }
    }
  printf("test-x16: %d cases, %s\n", cases, bad ? "FAILED" : "all identical");
  if (reps > 0 && !bad)
    for (int e : {1, 4, 8, 16, 32})
      for (const bool frag : {true, false}) {
        Set S;
        const size_t el = (size_t)3 * 512 * 2048;
        const auto gu = numbers(g, (size_t)1024 * 2048, 14, 1.6), dn = numbers(g, (size_t)2048 * 512, 14, 1.6);
        for (int i = 0; i < e; i++) add(S, gu, 2048, 16384, i * el, frag), add(S, dn, 512, 16384, i * el + 1024 * 2048, frag);
        Dev d(S);
        DBuf out(e * el * 2);
        double ms[2][5];
        for (int r = 0; r < 5; r++)
          for (int hip = 0; hip < 2; hip++) {
            d.run(out, hip);
            korat::sync();
            Timer t;
            for (int i = 0; i < reps; i++) d.run(out, hip);
            korat::sync();
            ms[hip][r] = t.ms() / reps;
          }
        for (auto& m : ms) std::sort(m, m + 5);
        printf("%2d experts to %s (%.2f bits a number): asm %.3f ms (%.0f GB/s), hip %.3f ms (%.0f GB/s), %.3f\n", e, frag ? "fragments" : "rows     ", S.data.size() * 8.0 / S.elems, ms[0][2],
               e * el * 2 / ms[0][2] / 1e6, ms[1][2], e * el * 2 / ms[1][2] / 1e6, ms[0][2] / ms[1][2]);
      }
  return bad != 0;
}

}  // namespace korat::llm
