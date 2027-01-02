// Latent attention's steps, the sigmoid router and the experts' sum at any count as stages of the decode segment (seg.h): part of seg.cpp.
namespace {
// a one-row stage that reads nothing the stage before it writes and uses no LDS: beside it, no barrier between
void o_beside(Rec* r, kern::SegStage& S, std::initializer_list<Rg> wrs) {
  if (r->mode != 1 || r->st.empty() || r->qpend) return o_push(r, S, wrs);
  const size_t n = r->st.size();
  seg_room(r, kern::seg_kinds(&S, 1));
  S.bar = r->st.size() != n;  // (that launched what was queued)
  r->st.push_back(S);
  for (const Rg& g : wrs) r->outs.push_back({g.a, g.b});
  g_seg_pending = true;
}
bool mla_on(Rec* r) { return x_on(r) && !device::on_hip(device::Family::Attn); }
Rg first(const void* p) { return rows_rg(p, 1, 1, 1); }  // (a pool, or a buffer two stages fill beside each other: named by a byte)
}  // namespace

bool seg_mla_cache(const kern::MlaCacheA& a) {
  Rec* r = g_rec;
  kern::SegStage S;
  if (!mla_on(r) || !kern::seg_x_mla_cache(S.x, a)) return false;
  x_push(r, S, a.M, {rows_rg(a.x, a.ld * 4, a.M, (int64_t)(a.DV + a.rot) * 4)}, {first(a.kv.k)});
  return true;
}

bool seg_mla_rope(const kern::MlaRopeA& a) {
  Rec* r = g_rec;
  kern::SegStage S;
  if (!mla_on(r) || !kern::seg_x_mla_rope(S.x, a)) return false;
  x_push(r, S, a.M, {rows_rg(a.x, a.ldx * 2, a.M, (int64_t)a.heads * (a.nope + a.rot) * 2)}, {first(a.out + a.oat)});
  return true;
}

bool seg_mla_head(const kern::MlaHeadA& a) {
  Rec* r = g_rec;
  kern::SegStage S;
  if (!mla_on(r) || !kern::seg_x_mla_head(S.x, a)) return false;
  const Rg x = rows_rg(a.x, a.ldx * 2, a.M, (int64_t)a.heads * a.xhs * 2), out = a.up ? rows_rg(a.out, a.ldo * 2, a.M, (int64_t)a.heads * a.ohs * 2) : first(a.out);
  if (a.M == 1 && !a.up) {  // (q': beside the rotated part's stage)
    o_beside(r, S, {out});
  } else if (a.up && a.gate) {
    x_push(r, S, a.M, {x, rows_rg(a.gate, a.ldg * 2, a.M, (int64_t)a.heads * a.v * 2)}, {out});
  } else {
    x_push(r, S, a.M, {x}, {out});
  }
  return true;
}

bool seg_mla_att(const kern::MlaAttA& a) {
  Rec* r = g_rec;
  kern::SegStage S, Mg;
  if (!mla_on(r) || !kern::seg_x_mla_att(S.x, a) || (a.ns > 1 && !kern::seg_x_mla_merge(Mg.x, a))) return false;
  const int64_t qb = (int64_t)a.heads * (a.DV + a.rot) * 2, ob = (int64_t)a.heads * a.DV * 2;
  const Rg scr = rows_rg(a.scratch, 1, 1, (int64_t)std::max<size_t>(16, kern::mla_att_scratch(a.items, a.heads, a.DV, a.ns))), out = rows_rg(a.out, a.ldo * 2, a.items, ob);
  x_push(r, S, a.items, {rows_rg(a.q, a.ldq * 2, a.items, qb), first(a.kv.k)}, {a.ns > 1 ? scr : out});
  if (a.ns > 1) x_push(r, Mg, a.items, {scr}, {out});
  return true;
}

bool seg_route_sig(const kern::RouteSigA& a) {
  Rec* r = g_rec;
  kern::SegStage S;
  if (!x_on(r) || a.M > kern::kSegMaxRows || !kern::seg_x_route_sig(S.x, a)) return false;
  x_push(r, S, a.M, {rows_rg(a.logits, (int64_t)a.E * 4, a.M, (int64_t)a.E * 4)},
         {rows_rg(a.idx, (int64_t)a.k * 4, a.M, (int64_t)a.k * 4), rows_rg(a.w, (int64_t)a.k * 4, a.M, (int64_t)a.k * 4)});
  return true;
}

bool seg_combine_any(const float* y, const float* yb, const uint8_t* sel, const float* w, int M, int k, int H, float* out, bool init) {
  Rec* r = g_rec;
  kern::SegStage S;
  if (!x_on(r) || M > kern::kSegMaxRows || !kern::seg_x_combine(S.x, y, yb, sel, w, M, k, H, out, init)) return false;
  const int P = M * k;
  const Rg ry = rows_rg(y, (int64_t)H * 4, P, (int64_t)H * 4), rb = yb ? rows_rg(yb, (int64_t)H * 4, P, (int64_t)H * 4) : ry, rw = rows_rg(w, 4, P, 4),
           ro = rows_rg(out, (int64_t)H * 4, M, (int64_t)H * 4);
  if (init) x_push(r, S, M, {ry, rb, rw}, {ro});
  else x_push(r, S, M, {ry, rb, rw, ro}, {ro});
  return true;
}

bool seg_copy_f32(const float* x, float* y, int M, int H) {
  Rec* r = g_rec;
  kern::SegStage S;
  if (!x_on(r) || M > kern::kSegMaxRows || !kern::seg_x_mla_copy(S.x, x, y, (int64_t)M * H)) return false;
  x_push(r, S, M, {rows_rg(x, (int64_t)H * 4, M, (int64_t)H * 4)}, {rows_rg(y, (int64_t)H * 4, M, (int64_t)H * 4)});
  return true;
}

bool seg_moe_g4(const kern::MoeG4A& a, int x_rows, int out_rows, int M) {
  Rec* r = g_rec;
  kern::SegStage S;
  if (!x_on(r) || device::on_hip(device::Family::Rows) || M > kern::kSegMaxRows || !kern::seg_x_moe_g4(S.x, a)) return false;
  x_push(r, S, M, {rows_rg(a.x, a.ldx * 2, x_rows, (int64_t)a.K * 2), rows_rg(a.ents, sizeof(kern::MoeEntry), a.ne, sizeof(kern::MoeEntry))},
         {a.swiglu ? rows_rg(a.out, a.ldo * 2, out_rows, (int64_t)a.N) : rows_rg(a.out, a.ldo * 4, out_rows, (int64_t)a.N * 4)});
  return true;
}
