// Attention that chooses its keys by blocks (arch/dash.h) in the queue of a decode segment (runtime/seg.cpp, namespace rt). A layer's tail, keys and pools stand for themselves by
// their first byte, as the K / V pools do elsewhere
static Rg dash_all(const void* p) { return rows_rg(p, 1, 1, 1); }
bool seg_dash_rows(const kern::DashRowsA& a) {
  Rec* r = g_rec;
  kern::SegStage S;
  if (!x_on(r) || device::on_hip(device::Family::Rows) || !kern::seg_x_dash_rows(S.x, a)) return false;
  x_push(r, S, a.M, {rows_rg(a.x, a.ldx * 2, a.M, 512)}, {rows_rg(a.q_out, 256, a.M, 256), rows_rg(a.k_out, 256, a.M, 256), dash_all(a.tail)});
  return true;
}
// rows idx[0 .. n) of k side by side to `to`, a place in `tail`
bool seg_dash_keep(const bf16_t* k, int M, bf16_t* tail, bf16_t* to, const int* idx, int n) {
  Rec* r = g_rec;
  kern::SegStage S;
  if (!x_on(r) || device::on_hip(device::Family::Rows) || !kern::seg_x_gather(S.x, k, to, idx, n, 256)) return false;
  x_push(r, S, M, {rows_rg(k, 256, M, 256)}, {dash_all(tail)});
  return true;
}
bool seg_dash_keys(const kern::DashKeysA& a, int M) {
  Rec* r = g_rec;
  kern::SegStage S;
  if (!x_on(r) || device::on_hip(device::Family::Rows) || !kern::seg_x_dash_keys(S.x, a)) return false;
  x_push(r, S, M, {rows_rg(a.k, 256, M, 256), dash_all(a.tail)}, {dash_all(a.keys)});
  return true;
}
bool seg_dash_choose(const kern::DashChooseA& a, int M) {
  Rec* r = g_rec;
  kern::SegStage S;
  if (!x_on(r) || device::on_hip(device::Family::Rows) || !kern::seg_x_dash_choose(S.x, a)) return false;
  x_push(r, S, M, {rows_rg(a.q, 256, M, 256), dash_all(a.keys)}, {rows_rg(a.list, 1, 1, (int64_t)a.U * (a.cap + 32) * 4), rows_rg(a.term, 1, 1, (int64_t)a.U * a.cap * 64)});
  return true;
}
bool seg_dash_attn(const kern::DashAttnA& a, int M) {
  Rec* r = g_rec;
  kern::SegStage S;
  if (!x_on(r) || device::on_hip(device::Family::Attn) || !kern::seg_x_dash_attn(S.x, a)) return false;
  const int64_t hb = (int64_t)a.heads * kern::DASH_D * 2;
  x_push(r, S, M, {rows_rg(a.q, a.ldq * 2, M, hb), dash_all(a.kv.k), dash_all(a.kv.v), rows_rg(a.list, 1, 1, (int64_t)a.U * (a.cap + 32) * 4), rows_rg(a.term, 1, 1, (int64_t)a.U * a.cap * 64)},
         {rows_rg(a.out, a.ldo * 2, M, hb)});
  return true;
}
