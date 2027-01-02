// The row steps of transformers with other details (arch/wide.h) in the queue of a decode segment (runtime/seg.cpp, namespace rt)
bool seg_gate_rows(const kern::GateRowsA& a) {
  Rec* r = g_rec;
  kern::SegStage S;
  if (!x_on(r) || device::on_hip(device::Family::Rows) || !kern::seg_x_gate_rows(S.x, a)) return false;
  const Rg x = rows_rg(a.x, a.ldx * 2, a.M, (int64_t)a.N * 2);
  x_push(r, S, a.M, {x, rows_rg(a.g, a.ldg * 2, a.M, (int64_t)a.N / a.span * 2)}, {x});
  return true;
}
bool seg_glu_rows(const kern::GluRowsA& a) {
  Rec* r = g_rec;
  kern::SegStage S;
  if (!x_on(r) || device::on_hip(device::Family::Rows) || !kern::seg_x_glu_rows(S.x, a)) return false;
  x_push(r, S, a.M, {rows_rg(a.gu, a.ld * 4, a.M, (int64_t)a.F * 8)}, {rows_rg(a.out, a.ldo * 2, a.M, (int64_t)a.F * 2)});
  return true;
}
bool seg_turn_rows(const kern::TurnRowsA& a) {
  Rec* r = g_rec;
  kern::SegStage S;
  if (!x_on(r) || device::on_hip(device::Family::Rows) || !kern::seg_x_turn_rows(S.x, a)) return false;
  const Rg x = rows_rg(a.x, a.ldx * 2, a.M, (int64_t)a.heads * a.D * 2);
  x_push(r, S, a.M, {x}, {x});
  return true;
}
bool seg_sum_experts(const float* y, const float* w, int M, int k, int H, float* out, bool init) {
  Rec* r = g_rec;
  kern::SegStage S;
  if (!x_on(r) || device::on_hip(device::Family::Rows) || M > kern::kSegMaxRows || !kern::seg_x_sum_experts(S.x, y, w, M, k, H, out, init)) return false;
  const int P = M * k;
  const Rg ry = rows_rg(y, (int64_t)H * 4, P, (int64_t)H * 4), rw = rows_rg(w, 4, P, 4), ro = rows_rg(out, (int64_t)H * 4, M, (int64_t)H * 4);
  if (init) x_push(r, S, M, {ry, rw}, {ro});
  else x_push(r, S, M, {ry, rw, ro}, {ro});
  return true;
}
// the convolution of a DFlash 2 drafter (arch/dflash.h)
bool seg_dflash_conv(const kern::DflashConvA& a) {
  Rec* r = g_rec;
  kern::SegStage S;
  if (!x_on(r) || device::on_hip(device::Family::Rows) || !kern::seg_x_dflash_conv(S.x, a) || !kern::seg_has(S.x.have)) return false;
  const Rg x = rows_rg(a.x, (int64_t)a.H * 2, a.M, (int64_t)a.H * 2), d = rows_rg(a.dyn, a.ldd * 4, a.M, (int64_t)a.T * (a.H / a.G) * 4);
  const Rg y = rows_rg(a.y, (int64_t)a.H * (a.add ? 4 : 2), a.M, (int64_t)a.H * (a.add ? 4 : 2));
  if (a.add) x_push(r, S, a.M, {x, d, y}, {y});
  else x_push(r, S, a.M, {x, d}, {y});
  return true;
}
