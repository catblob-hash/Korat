// Row ops of a speech model whose head is a flow (models/voxcpm.h): the flow's own step, and a sum of rows as a matrix.
#include "arch/voice.h"
#include "pipeline/row_ops.h"
#include "runtime/datapath/shape.h"
#include "runtime/runtime.h"
#include "runtime/seg.h"

namespace korat::plan {

using namespace kernels;
namespace {

enum { fV, fB, fX, fY, fN, fP, fD, fDt, fG };
void check_flow(const It& it, const Spans& s) {
  const int64_t n = it.whole(fN, 1, 1 << 16), P = it.whole(fP, 1, 1 << 16), D = it.whole(fD, 8, 1 << 16), all = n * P * D;
  s.reads(fV, 2 * all); s.reads(fB, D); s.reads(fX, all); s.writes(fX, all); s.writes(fY, all);
}
void flow(const It& it, void*, hipStream_t) {
  kern::FlowStep f;
  f.v = it.in(fV); f.b = it.in(fB); f.x = it.out(fX); f.y = (bf16_t*)it.at(fY); f.n = (int)it.whole(fN); f.P = (int)it.whole(fP); f.D = (int)it.whole(fD); f.ldv = f.ldy = f.D; f.dt = (float)it.num(fDt); f.g = (float)it.num(fG);
  if (!kern::flow_step_ok(f)) throw Bad{"flow_step: sizes no kernel has"};
  if (!rt::seg_flow_step(f)) kern::flow_step(f, st_main());
}

}  // namespace

void flow_ops(Table& t) {
  constexpr int I = KORAT_IN, O = KORAT_OUT, N = KORAT_INT, F = KORAT_FLOAT;
  t.ops.push_back({"flow_step", 1, {buf("v", I), buf("b", I, true), buf("x", O), buf("y", O), num("n", N), num("p", N), num("d", N), num("dt", F), num("guidance", F, 1)},
                   "x [n][p][d] -= dt (u k + guidance (c - u k)), c and u = v [n][2][p][d] + b, k = c . u / (u . u + 1e-8) over a sequence; y bf16 = the new x, twice for each: for either side", check_flow, flow});
}

Linear ones(int N, int times) {
  const int K = N * times;
  std::vector<uint16_t> one((size_t)N * K, 0);
  for (int i = 0; i < N; i++) for (int p = 0; p < times; p++) one[(size_t)i * K + p * N + i] = f2bf(1.f);
  Linear L;
  L.N = N; L.K = K; L.use = sched::WeightUse::Llm;
  const size_t rb = (size_t)K * 2;
  L.wl = sched::weight_layout(L.use, WT::BF16, (int64_t)rb, WT::BF16);
  L.w = upload(one, false);
  if (L.wl != kern::Layout::Rows) {
    DBuf g((size_t)kern::lay_bytes(L.wl, N, (int64_t)rb), false);
    datapath::shape_device(g.get(), L.wl, L.w.get(), N, rb, nullptr, st_main());
    sync();
    L.w = std::move(g);
  }
  return L;
}

}  // namespace korat::plan
