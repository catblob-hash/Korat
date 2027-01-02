// Mamba-2 layers and ReLU^2 (arch/ssm.h) in the queue of a decode segment (runtime/seg.cpp, namespace rt). The states and rings are the layer's own: no other stage reads them, so
// they are left out of what a barrier is for
bool seg_ssm_step(const kern::SsmStepA& a) {
  Rec* r = g_rec;
  kern::SegStage S;
  if (!x_on(r) || device::on_hip(device::Family::Gdn) || !kern::seg_x_ssm_step(S.x, a) || !kern::seg_has(kern::seg_kinds(&S, 1))) return false;
  const int64_t D = a.d.D();
  x_push(r, S, a.M, {rows_rg(a.x, a.ldx * 2, a.M, (int64_t)a.d.row() * 2)}, {rows_rg(a.y, D * 2, a.M, D * 2)});
  return true;
}
bool seg_ssm_gate(const kern::SsmGateA& a) {
  Rec* r = g_rec;
  kern::SegStage S;
  if (!x_on(r) || device::on_hip(device::Family::Gdn) || !kern::seg_x_ssm_gate(S.x, a) || !kern::seg_has(kern::seg_kinds(&S, 1))) return false;
  const int64_t w = (int64_t)a.D * 2;
  x_push(r, S, a.M, {rows_rg(a.y, a.ldy * 2, a.M, w), rows_rg(a.z, a.ldz * 2, a.M, w)}, {rows_rg(a.out, a.ldo * 2, a.M, w)});
  return true;
}
// M: the pass's rows (a.M: those of the step, an expert's among them)
bool seg_relu2_rows(const kern::Relu2A& a, int M) {
  Rec* r = g_rec;
  kern::SegStage S;
  if (!x_on(r) || device::on_hip(device::Family::Rows) || !kern::seg_x_relu2_rows(S.x, a) || !kern::seg_has(kern::seg_kinds(&S, 1))) return false;
  x_push(r, S, M, {rows_rg(a.x, a.ldx * 4, a.M, (int64_t)a.N * 4)}, {rows_rg(a.out, a.ldo * 2, a.M, (int64_t)a.N * 2)});
  return true;
}
