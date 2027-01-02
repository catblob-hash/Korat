// Linears whose weights stay in a GGUF file's block formats (arch/blockq.h) in the queue of a decode segment (runtime/seg.cpp, namespace rt), as seg_low.inc has those of one to two
// bits. One row: a product makes the row's codes itself (QAct::lazyq); more rows: a stage each
bool seg_bq_act(const kern::bq::ActA& a) {
  Rec* r = g_rec;
  if (!low_on() || a.bits == kern::bq::kFloat) return false;
  kern::SegStage S;
  if (!kern::seg_x_bq_act(S.x, a)) return false;
  const int eb = a.x32 ? 4 : 2;
  S.mrows = a.M;
  m_push(r, S, {rows_rg(a.x, a.ldx * eb, a.M, (int64_t)a.K * eb)}, {rows_rg(a.q, 1, 1, kern::bq::x_bytes(a.M, a.K, a.bits))});
  return true;
}
bool seg_bq_prod(const kern::bq::ProdA& p, const kern::bq::ActA* one) {
  Rec* r = g_rec;
  if (!low_on() || p.bits == kern::bq::kFloat) return false;
  const int eb = p.swiglu || p.mode == kern::OutMode::StoreBF16 ? 2 : 4;
  const Rg o = rows_rg(p.out, p.ldo * eb, p.M, (int64_t)(p.swiglu ? p.N / 2 : p.N) * eb);
  const bool adds = !p.swiglu && p.mode == kern::OutMode::AddF32;
  const Rg gate = p.gate ? rows_rg(p.gate, p.ldo * 4, p.M, (int64_t)p.N * 4) : o;
  kern::SegStage S;
  if (p.M > 1) {
    if (!kern::seg_x_bq_prod(S.x, p)) return false;
    r->low = r->bq = true;
    S.mrows = p.M;
    std::vector<Rg> in = {rows_rg(p.x, 1, 1, kern::bq::x_bytes(p.M, p.K, p.bits))};
    if (adds) in.push_back(o);
    if (p.gate) in.push_back(gate);
    m_push(r, S, in, {o});
    return true;
  }
  if (!one || !kern::seg_x_bq_one(S.x, *one, p)) return false;
  r->low = r->bq = true;
  const kern::bq::ActA& a = *one;
  seg_mode(r, 1);
  if (r->qpend) seg_flush(), r->mode = 1;
  seg_room(r, kern::seg_kinds(&S, 1));
  // behind a barrier, but where the stage before reads the same row and neither writes what the other touches (the gates of a delta net)
  const Rg in = rows_rg(a.x, 1, 1, (int64_t)a.K * (a.x32 ? 4 : 2));
  auto cross = [](const uint8_t* a0, const uint8_t* a1, const Rg& g) { return a0 < g.b && g.a < a1; };
  S.bar = true;
  if (!r->st.empty() && !adds && !p.gate) {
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
