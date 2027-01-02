// The steps of an audio decoder beside the language model (arch/drama.h) in the queue of a decode segment (runtime/seg.cpp, namespace rt)
bool seg_draw_frame(const kern::DrawFrameA& a, int M) {
  Rec* r = g_rec;
  kern::SegStage S;
  if (!x_on(r) || !kern::seg_x_draw_frame(S.x, a)) return false;
  const Rg in = rows_rg(a.logits, a.ldl * 4, a.n, a.ldl * 4), out = rows_rg(a.out, a.ldo * 4, a.n, 4);
  const Rg code = a.code ? rows_rg(a.code, a.ldo * 4, a.n, 4) : out, follow = a.follow ? rows_rg(a.follow, a.ldo * 4, a.n, 4) : in;
  x_push(r, S, M, {in, follow}, {out, code});
  return true;
}
bool seg_join(const kern::JoinA& a) {
  Rec* r = g_rec;
  kern::SegStage S;
  if (!x_on(r) || !kern::seg_x_join(S.x, a)) return false;
  x_push(r, S, a.M, {rows_rg(a.codes, a.ldc * 4, a.M, a.books * 4), rows_rg(a.x, a.ldx * 4, a.M, (int64_t)a.H * 4)}, {rows_rg(a.y, a.ldy * 2, a.M, (int64_t)a.H * 4)});
  return true;
}
