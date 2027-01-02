// The steps of a recogniser's text decoder (arch/asr_step.h) in the queue of a decode segment (runtime/seg.cpp, namespace rt)
bool seg_ln_rows(const kern::LnRows& a) {
  Rec* r = g_rec;
  kern::SegStage S;
  if (!x_on(r) || !kern::seg_x_ln_rows(S.x, a)) return false;
  const int yb = a.y32 ? 4 : 2;
  const Rg x = rows_rg(a.x, a.ldx * 4, a.M, (int64_t)a.H * 4), y = rows_rg(a.y, a.ldy * yb, a.M, (int64_t)a.H * yb);
  if (a.add) x_push(r, S, a.M, {x}, {y, x});
  else x_push(r, S, a.M, {x}, {y});
  return true;
}
bool seg_act_rows(const kern::ActRows& a) {
  Rec* r = g_rec;
  kern::SegStage S;
  if (!x_on(r) || !kern::seg_x_act_rows(S.x, a)) return false;
  x_push(r, S, a.M, {rows_rg(a.x, a.ldx * 4, a.M, (int64_t)a.N * 4)}, {rows_rg(a.y, a.ldy * 2, a.M, (int64_t)a.N * 2)});
  return true;
}
bool seg_pick_rows(const kern::PickRows& a, int M) {
  Rec* r = g_rec;
  kern::SegStage S;
  if (!x_on(r) || !kern::seg_x_pick_rows(S.x, a)) return false;
  x_push(r, S, M, {rows_rg(a.x, a.ldx * 4, a.n, (int64_t)a.V * 4)}, {rows_rg(a.out, sizeof(kern::Picked), a.n, sizeof(kern::Picked))});
  return true;
}
bool seg_flow_step(const kern::FlowStep& a) {
  Rec* r = g_rec;
  kern::SegStage S;
  if (!x_on(r) || !kern::seg_x_flow_step(S.x, a)) return false;
  const int R = 2 * a.n * a.P;
  const Rg x = rows_rg(a.x, 0, 1, (int64_t)a.n * a.P * a.D * 4);
  x_push(r, S, R, {rows_rg(a.v, a.ldv * 4, R, (int64_t)a.D * 4), x}, {x, rows_rg(a.y, a.ldy * 2, R, (int64_t)a.D * 2)});
  return true;
}
