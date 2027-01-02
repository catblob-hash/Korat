// The steps of an audio frame's loop (arch/frame.h) in the queue of a decode segment (runtime/seg.cpp, namespace rt)
bool seg_draw(const kern::DrawArgs& a, int M) {
  Rec* r = g_rec;
  kern::SegStage S;
  if (!x_on(r) || !kern::seg_x_draw(S.x, a)) return false;
  const Rg out = rows_rg(a.out, a.ldo * 4, a.n, 4);
  if (a.seen) {
    const Rg s = rows_rg(a.seen, a.lds * 4, a.n, a.lds * 4);
    x_push(r, S, M, {rows_rg(a.logits, a.ldl * 4, a.n, a.ldl * 4), s}, {out, s});
  } else {
    x_push(r, S, M, {rows_rg(a.logits, a.ldl * 4, a.n, a.ldl * 4)}, {out});
  }
  return true;
}
bool seg_sum_rows(const kern::SumRows& a, int add_rows, int M) {
  Rec* r = g_rec;
  kern::SegStage S;
  if (!x_on(r) || !kern::seg_x_sum_rows(S.x, a)) return false;
  const int64_t rb = (int64_t)a.H * 4;
  const Rg y = rows_rg(a.y, a.ldy * 4, a.n, rb), c = rows_rg(a.books ? (const void*)a.codes : a.y, a.ldc * 4, a.books ? a.n : 1, std::max(a.books, 1) * 4),
           d = rows_rg(a.add ? a.add : a.y, rb, a.add ? add_rows : 1, a.add ? rb : 4);
  if (a.books && a.add) x_push(r, S, M, {c, d}, {y});
  else x_push(r, S, M, {a.books ? c : d}, {y});
  return true;
}
// a quant whose rows no linear of the segment reads (kern::quant_rows with 16-bit rows out): a stage of its own for one row too
bool seg_norm_rows(const kern::QuantArgs& a) {
  if (a.M > 1) return seg_quant(a);
  Rec* r = g_rec;
  if (!r || !r->on || a.q || a.xo || !kern::seg_quant_ok(a)) return false;
  kern::SegStage S;
  S.mrows = 1;
  S.pro = (int)a.pro;
  S.group = a.group;
  S.q = a;
  o_push(r, S, {rows_rg(a.xr, a.ldxr * 2, 1, (int64_t)a.K * 2)});
  return true;
}
