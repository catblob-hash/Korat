// NemoChonk's steps (arch/chonk.h) in the queue of a decode segment (runtime/seg.cpp, namespace rt). The delta products' states and rings are the layer's own: no other stage reads them; a pool of pages
// stands for itself by its first byte
static bool ck_on(Rec* r) {
  static const bool on = !getenv("KORAT_SEG_CK") || atoi(getenv("KORAT_SEG_CK")) != 0;  // (0: launches of their own)
  return on && x_on(r);
}
// S, and what of it stands in a second descriptor: side by side in one table
static void ck_push(Rec* r, kern::SegStage& S, const kern::SegX* more, int M, std::initializer_list<Rg> rds, std::initializer_list<Rg> wrs) {
  if (more) {
    seg_mode(r, M > 1 ? 2 : 1);
    if (r->qpend) seg_flush(), r->mode = M > 1 ? 2 : 1;
    seg_room(r, kern::seg_kinds(&S, 1), 2);
  }
  x_push(r, S, M, rds, wrs);
  if (!more) return;
  kern::SegStage B;
  B.x = *more;
  B.mrows = S.mrows;
  r->st.push_back(B);
}
bool seg_streams(const kern::StreamsA& a) {
  Rec* r = g_rec;
  kern::SegStage S;
  kern::SegX b;
  if (!ck_on(r) || !kern::seg_x_streams(S.x, b, a)) return false;
  const int64_t rb = (int64_t)a.H * 2;
  const Rg none{nullptr, nullptr}, s = rows_rg(a.s, rb * a.S, a.M, rb * a.S);
  auto rows = [&](const bf16_t* p, int64_t ld, bool is) { return is && p ? rows_rg(p, ld * 2, a.M, rb) : none; };
  ck_push(r, S, &b, a.M, {rows(a.u, a.ldu, true), rows(a.u2, a.ldu2, a.u), a.fresh ? none : s},
          {a.u ? s : none, rows(a.y[0], a.ldy[0], a.reads > 0), rows(a.y[1], a.ldy[1], a.reads > 1), rows(a.z, a.ldz, a.reads > 0)});
  return true;
}
bool seg_gdp(const kern::GdpA& a, int M) {
  Rec* r = g_rec;
  kern::SegStage S;
  if (!ck_on(r) || !kern::seg_x_gdp(S.x, a, M)) return false;
  ck_push(r, S, nullptr, M, {rows_rg(a.x, a.ldx * 2, M, (int64_t)a.H * kern::GDP_X * 2), rows_rg(a.g, a.ldg * 2, M, (int64_t)a.H * 8)}, {rows_rg(a.out, a.ldo * 2, M, (int64_t)a.H * 128)});
  return true;
}
bool seg_cap2_rows(const kern::Cap2A& a, int M) {  // (most linears of a step end with it: kern::GemvA::glu 3)
  Rec* r = g_rec;
  kern::SegStage S;
  if (!ck_on(r) || M != a.M || !kern::seg_x_cap2(S.x, a)) return false;
  ck_push(r, S, nullptr, M, {rows_rg(a.x, a.ldx * 4, M, (int64_t)a.N * 4)}, {rows_rg(a.out, a.ldo * 2, M, (int64_t)a.N * 2)});
  return true;
}
bool seg_mqa_put(const kern::MqaPutA& a) {
  Rec* r = g_rec;
  kern::SegStage S;
  kern::SegX b;
  if (!ck_on(r) || !kern::seg_x_mqa_put(S.x, b, a)) return false;
  const Rg none{nullptr, nullptr};
  ck_push(r, S, &b, a.M, {rows_rg(a.kv, a.ldkv * 2, a.M, 1024), rows_rg(a.ki, a.ldki * 2, a.M, 264), a.qi ? rows_rg(a.qi, a.ldqi * 2, a.M, 1024) : none},
          {rows_rg(a.p.pool, 1, 1, 1), a.qi ? rows_rg(a.q8, kern::DSA_QTILE, a.M, kern::DSA_QTILE) : none, a.qi ? rows_rg(a.f, 64, a.M, 64) : none});
  return true;
}
bool seg_dsa_score(const kern::DsaScoreA& a, int M) {
  Rec* r = g_rec;
  kern::SegStage S;
  if (!ck_on(r) || M > kern::kSegMaxRows || !kern::seg_x_dsa_score(S.x, a)) return false;
  ck_push(r, S, nullptr, M, {rows_rg(a.q8, kern::DSA_QTILE, a.tiles, kern::DSA_QTILE), rows_rg(a.f, 64, a.tiles, 64), rows_rg(a.p.pool, 1, 1, 1)}, {rows_rg(a.s, a.ld * 4, a.tiles * 4, a.ld * 4)});
  return true;
}
bool seg_dsa_pick(const kern::DsaPickA& a, int M) {
  Rec* r = g_rec;
  kern::SegStage S;
  if (!ck_on(r) || M > kern::kSegMaxRows || !kern::seg_x_dsa_pick(S.x, a)) return false;
  ck_push(r, S, nullptr, M, {rows_rg(a.s, a.ld * 4, a.R, a.ld * 4)}, {rows_rg(a.idx, (int64_t)a.best * 4, a.R, (int64_t)a.best * 4)});
  return true;
}
bool seg_mqa(const kern::MqaA& a) {
  Rec* r = g_rec;
  kern::SegStage S;
  if (!ck_on(r) || !kern::seg_x_mqa(S.x, a)) return false;
  const Rg none{nullptr, nullptr};
  const int lists = a.sel ? (a.M + 3) / 4 * 4 : 0;  // (at most: a list a row)
  ck_push(r, S, nullptr, a.M, {rows_rg(a.q, a.ldq * 2, a.M, 8192), rows_rg(a.p.pool, 1, 1, 1), a.sel ? rows_rg(a.idx, (int64_t)a.best * 4, lists, (int64_t)a.best * 4) : none}, {rows_rg(a.out, a.ldo * 2, a.M, 8192)});
  return true;
}
bool seg_mx_rows(const kern::bq::ActA& a, int M) {
  Rec* r = g_rec;
  kern::SegStage S;
  if (!ck_on(r) || M > kern::kSegMaxRows || !kern::seg_x_mx_rows(S.x, a)) return false;
  ck_push(r, S, nullptr, M, {rows_rg(a.x, a.ldx * 2, a.M, (int64_t)a.K * 2)}, {rows_rg(a.q, 1, 1, kern::bq::x_bytes(a.M, a.K, a.bits))});
  return true;
}
bool seg_mx_ents(const kern::bq::EntA& a, bool capped, int x_rows, int out_rows, int M) {
  Rec* r = g_rec;
  kern::SegStage S;
  if (!ck_on(r) || M > kern::kSegMaxRows || !kern::seg_x_mx_ents(S.x, a, capped)) return false;
  const int64_t ob = capped ? 2 : 4;
  ck_push(r, S, nullptr, M, {rows_rg(a.e, 1, 1, (int64_t)a.ne * sizeof(kern::bq::Ent)), rows_rg(a.x, 1, 1, kern::bq::x_bytes(x_rows, a.K, a.bits))}, {rows_rg(a.out, a.ldo * ob, out_rows, (int64_t)a.N * ob)});
  return true;
}
bool seg_mx_sum(const float* y, const float* w, int M, int k, int H, float* out, bool init) {
  Rec* r = g_rec;
  kern::SegStage S;
  if (!ck_on(r) || M > kern::kSegMaxRows || !kern::seg_x_mx_sum(S.x, y, w, M, k, H, out, init)) return false;
  const int64_t rb = (int64_t)H * 4;
  const Rg o = rows_rg(out, rb, M, rb), none{nullptr, nullptr};
  ck_push(r, S, nullptr, M, {rows_rg(y, rb, M * k, rb), rows_rg(w, 4, M * k, 4), init ? none : o}, {o});
  return true;
}
