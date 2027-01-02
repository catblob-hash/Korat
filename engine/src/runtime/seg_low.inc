// Linears with weights of one to two bits (arch/lowbit.h) in the queue of a decode segment (runtime/seg.cpp, namespace rt). One row: a product makes the row's codes
// itself (QAct::lazy); more rows: a stage each
static bool low_on() {
  static const bool on = !getenv("KORAT_SEG_LOW") || atoi(getenv("KORAT_SEG_LOW")) != 0;
  return on && g_rec && g_rec->on && !device::on_hip(device::Family::Quant) && !device::on_hip(device::Family::Gemm);
}
bool seg_low_act(const kern::lb::ActA& a) {
  Rec* r = g_rec;
  if (!low_on()) return false;
  kern::SegStage S;
  if (!kern::seg_x_low_act(S.x, a)) return false;
  const int eb = a.x32 ? 4 : 2;
  S.mrows = a.M;
  m_push(r, S, {rows_rg(a.x, a.ldx * eb, a.M, (int64_t)a.K * eb)}, {rows_rg(a.q, 1, 1, kern::lb::x_bytes(a.M, a.K, a.bits))});
  return true;
}
bool seg_low_prod(const kern::lb::ProdA& p, int had, const kern::lb::ActA* one) {
  Rec* r = g_rec;
  if (!low_on()) return false;
  const int eb = p.swiglu || p.mode == kern::OutMode::StoreBF16 ? 2 : 4;
  const Rg o = rows_rg(p.out, p.ldo * eb, p.M, (int64_t)(p.swiglu ? p.N / 2 : p.N) * eb);
  const bool adds = !p.swiglu && p.mode == kern::OutMode::AddF32;
  kern::SegStage S;
  if (p.M > 1) {
    if (!kern::seg_x_low_prod(S.x, p, had)) return false;
    r->low = true, r->bq = false;
    S.mrows = p.M;
    std::vector<Rg> in = {rows_rg(p.x, 1, 1, kern::lb::x_bytes(p.M, p.K, p.bits))};
    if (adds) in.push_back(o);
    m_push(r, S, in, {o});
    return true;
  }
  if (!one || !kern::seg_x_low_one(S.x, *one, p)) return false;
  r->low = true, r->bq = false;
  const kern::lb::ActA& a = *one;
  seg_mode(r, 1);
  if (r->qpend) seg_flush(), r->mode = 1;
  seg_room(r, kern::seg_kinds(&S, 1));
  // behind a barrier, but where the stage before reads the same row and neither writes what the other touches (the gates of a delta net)
  const Rg in = rows_rg(a.x, 1, 1, (int64_t)a.K * (a.x32 ? 4 : 2));
  auto cross = [](const uint8_t* a0, const uint8_t* a1, const Rg& g) { return a0 < g.b && g.a < a1; };
  S.bar = true;
  if (!r->st.empty() && !adds) {
    const kern::SegStage& B = r->st.back();
    if (B.pro >= 0 && !B.mrows && B.px == a.x && !B.gdn && B.x.op < 0 && B.ew.op < 0 && !cross((const uint8_t*)a.x, in.b, o)) {
      S.bar = false;
      for (auto& w : r->outs) S.bar |= cross(w.first, w.second, in) || cross(w.first, w.second, o);
    }
  }
  if (S.bar) r->outs.clear();
  r->st.push_back(S);
  r->pro = -1;
  r->lr = r->lo = nullptr;
  r->outs.push_back({o.a, o.b});
  g_seg_pending = true;
  return true;
}
