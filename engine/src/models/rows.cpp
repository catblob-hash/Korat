#include "models/rows.h"
#include "models/low_linear.h"
#include "core/common.h"
#include "core/parallel.h"
#include "runtime/datapath/shape.h"
#include "runtime/ops.h"
#include "runtime/sched/common.h"
#include "runtime/sched/gemm.h"
#include "runtime/seg.h"

namespace korat::rows {

RowPlace place(RowPlace::Kind k) {
  RowPlace p;
  p.kind = k;
  p.use = sched::WeightUse::Llm;
  p.dense = true;
  return p;
}

namespace {
bool skinny(WT xt, WT wt, int M, int N, int K, bool swiglu) {
  return sched::lin_skinny(kern::dt_bits(xt), M, kern::dt_bits(wt)) && kern::skinny_supported(xt, wt, M, N, K, swiglu);
}
kern::GemvA call(const Linear& L, const QAct& qa, int M, void* out, int64_t ldo) {
  kern::GemvA g;
  g.x = qa.x; g.ldx = qa.ld; g.xt = qa.xt; g.sx = qa.sx;
  g.w = L.wp(); g.ldw = L.wld(); g.wl = L.wl; g.wt = L.wt; g.sw = L.packed() ? L.pk_head() : L.ws.as<float>();
  g.M = M; g.N = L.N; g.K = L.K;
  g.out = out; g.ldo = ldo;
  return g;
}
}  // namespace

bool pack(Linear& L, bool swiglu) {
  static const bool on = !getenv("KORAT_PACK12") || atoi(getenv("KORAT_PACK12")) != 0;
  if (!on || !rt::seg_enabled() || L.bias || !pack12_ok(L)) return false;
  kern::GemvA g;
  g.x = (const void*)256; g.ldx = L.K; g.w = (const void*)256; g.ldw = L.K; g.wl = kern::Layout::Pack12; g.sw = (const float*)256;
  g.N = L.N; g.K = L.K; g.out = (void*)256; g.ldo = L.N; g.mode = kern::OutMode::StoreF32; g.swiglu = swiglu;
  for (int M : {1, 4, 16, 32, 64}) {
    g.M = M;
    if (!(M > 4 ? kern::seg_skinny_ok(g) : kern::seg_gemv_ok(g))) return false;
  }
  return pack_linear(L);
}

Linear load(const SafeTensors& st, const std::vector<std::string>& names, const StagePrec& prec, bool bias, bool swiglu) {
  Linear L = load_linear_placed(st, names, prec.conv(WT::BF16), bias, place(swiglu ? RowPlace::Swiglu : RowPlace::Keep));
  if (!bias) pack(L, swiglu);
  return L;
}

Linear turned(const SafeTensors& st, const std::string& name, const StagePrec& prec) {
  const auto& sh = st.info(name + ".weight").shape;
  if (sh.size() != 2) FAIL("%s: %s.weight is no matrix", st.path().c_str(), name.c_str());
  const int K = (int)sh[0], N = (int)sh[1];
  const std::vector<float> w = st.to_f32(name + ".weight");
  std::vector<uint16_t> h((size_t)N * K);
  if (const std::vector<SafeTensors::Adapter>* adds = st.adapters(name)) {  // (LoRAs: their rows are the linear's, not the matrix's as it lies; one rounding)
    std::vector<double> d((size_t)N * K);
    for (int k = 0; k < K; k++) for (int n = 0; n < N; n++) d[(size_t)n * K + k] = w[(size_t)k * N + n];
    for (const SafeTensors::Adapter& l : *adds) {
      if (!l.plain() || l.rows) FAIL("%s: a LoRA of a kind that is not added to matrices that lie across", name.c_str());
      const std::vector<float> a = l.from->to_f32(l.a), b = l.from->to_f32(l.b);
      const int R = (int)(a.size() / K);
      parallel_for(N, 0, [&](int64_t n) {
        for (int r = 0; r < R; r++) {
          const double f = (double)l.scale * b[(size_t)n * R + r];
          for (int k = 0; k < K; k++) d[(size_t)n * K + k] += f * a[(size_t)r * K + k];
        }
      });
    }
    for (size_t i = 0; i < h.size(); i++) h[i] = f2bf((float)d[i]);
    return of(h.data(), N, K, prec);
  }
  for (int k0 = 0; k0 < K; k0 += 64)  // (in squares, for the cache)
    for (int n = 0; n < N; n++)
      for (int k = k0; k < std::min(K, k0 + 64); k++) h[(size_t)n * K + k] = f2bf(w[(size_t)k * N + n]);
  return of(h.data(), N, K, prec);
}

Linear of(const uint16_t* bf16, int N, int K, const StagePrec& prec) {
  Linear L = linear_of_rows(bf16, false, N, K, prec.conv(WT::BF16));
  L.use = sched::WeightUse::Llm;
  kern::Layout wl = sched::weight_layout(L.use, L.wt, L.row_bytes(), prec.act(L.wt));
  if (kern::lay_steps(wl) && !datapath::can_shape(wl, N, L.row_bytes(), nullptr)) wl = kern::Layout::Rows;
  if (wl != L.wl) {
    DBuf g((size_t)kern::lay_bytes(wl, N, L.row_bytes()), false);
    datapath::shape_device(g.get(), wl, L.w.get(), N, L.row_bytes(), nullptr, st_main());
    sync();
    L.w = std::move(g);
    L.wl = wl;
  }
  pack(L, false);
  return L;
}

// (a matrix of a network over whole sequences knows no steps: however few rows there are, they are a sequence)
static bool steps(const Linear& L) { return L.use != sched::WeightUse::Dit; }

void lin(const Linear& L, const QAct& qa, int M, void* out, int64_t ldo, kern::OutMode mode) {
  const bool sk = steps(L) && skinny(qa.xt, L.wt, M, L.N, L.K, false);
  if (qa.xl == kern::Layout::Rows && (sk || (steps(L) && M <= 8 && (L.packed() || kern::gemv_supported(qa.xt, L.wt, M, L.K))))) {
    kern::GemvA g = call(L, qa, M, out, ldo);
    g.mode = mode;
    if (sk ? rt::seg_skinny(g) : rt::seg_gemv(g)) return;
    if (!L.packed()) {
      if (sk) kern::gemm_skinny(g, st_main(), sched::skinny_shape(g.xt, g.wt, M, g.N, g.K));
      else kern::gemv(g, st_main());
      return;
    }
  }
  if (L.packed() && qa.xl == kern::Layout::Rows) return lin(unpacked(L, 0, L.N), qa, M, out, ldo, mode);
  kern::GemmOut o;
  o.out = out; o.ldo = ldo; o.mode = mode;
  linear(L, qa, o);
}

void swiglu(const Linear& L, const QAct& qa, int M, bf16_t* out, int64_t ldo, kern::Layout ol) {
  const bool sk = steps(L) && skinny(qa.xt, L.wt, M, L.N, L.K, true);
  if (qa.xl == kern::Layout::Rows && (sk || (steps(L) && M <= 8 && (L.packed() || kern::gemv_supported(qa.xt, L.wt, M, L.K))))) {
    kern::GemvA g = call(L, qa, M, out, ldo);
    g.swiglu = true;
    if (sk ? rt::seg_skinny(g) : rt::seg_gemv(g)) return;
    if (!L.packed()) {
      if (sk) kern::gemm_skinny(g, st_main(), sched::skinny_shape(g.xt, g.wt, M, g.N, g.K));
      else kern::gemv(g, st_main());
      return;
    }
  }
  if (L.packed() && qa.xl == kern::Layout::Rows) return swiglu(unpacked(L, 0, L.N), qa, M, out, ldo, ol);
  linear_swiglu(L, qa, out, ldo, false, ol);
}

void mlp(const Linear& gate_up, const Linear& down, const QAct& qa, int M, float* x, int64_t ldx, const StagePrec& prec) {
  const int F = down.K;
  const kern::Layout hl = act_in_layout(down, prec.act(down.wt), WT::BF16, false, &gate_up, M);
  const GluRows h(gate_up, M, (size_t)kern::lay_bytes(hl, M, (int64_t)F * 2));
  swiglu(gate_up, qa, M, h.as<bf16_t>(), F, hl);
  QAct qd;
  quant_act(qd, h.get(), F, M, F, kern::Pro::BF16, nullptr, 0.f, down, prec.act(down.wt), false, hl);
  lin(down, qd, M, x, ldx, kern::OutMode::AddF32);
}

}  // namespace korat::rows
