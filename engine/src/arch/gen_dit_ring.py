#!/usr/bin/env python3
"""Generates dit_attn_ring.inc: the tile loop of k_dit_ring (attention.hip; DiT attention, head dim 128, transposed V)
as one inline-asm block with every register assigned by hand.

  python3 gen_dit_ring.py [OUT=dit_attn_ring.inc]

Same arithmetic as k_attn_vt<128, 8, 32, 1, false> (bf16 Q.K, plan cfg 1) and k_attn_vt<128, 8, 64, 1, true> (int8 Q.K,
plan cfg 2), so the outputs are bit-identical; the K / V^T operands come from a fragment-tiled copy (attention.hip
k_dit_tile) instead of LDS. Lab: kforge exp/cyc/dit_attn (k_tf3), ledger 2026-12-10-dit-attn-asm-ring.

Tiled copy, per kv head, key tiles t of BK keys (segment A's tiles, then segment B's), each TBT bytes:
  K blocks  (kt, c) at (kt * NQ + c) * 512           kt = 16-key sub-tile, c = d chunk (16 dims bf16 / 32 dims int8)
  V^T blocks (kt, c) at KB + (kt * 8 + c) * 512        c = 16-dim chunk
  int8 only: the tile's BK key scales at KB + VB      (fp32, key order)
A block is 512 B in the A-operand lane order: K lane l = key kt*16 + (l & 15), dims c*16 + (l >> 4)*8 (int8: c*32 +
(l >> 4)*16); V^T lane l = dim c*16 + (l & 15), keys kt*16 + (l >> 4)*8. One buffer_load_b128 per fragment, voffset =
lane * 16, soffset = tile * TBT, the block in the instruction offset.

Register map (VGPRs):            bf16 (BK 32)        int8 (BK 64)
  Q^T fragments (B operand)      v0-31   (c: 4c)     v0-15  (c: 4c; k0 / k1 halves 4c / 4c+2)
  O^T accumulators               v32-95  (c: 32+8c)  v16-79 (c: 16+8c)
  ring of R fragments            v96 ..              v80 ..
  S^T (then P^T in place)        16                  32
  key scales of the tile         -                   32 (kt: 8 per lane, keys kt*16 + (lane >> 4)*8 + i)
  then VO (lane * 16), SMUL (logit multiplier: scale * log2 e (* q scale)), LOV / HIV (the lane's key range [lo, hi)
  minus (lane >> 4) * 8), LH8 ((lane >> 4) * 8), MRUN, LRUN, SCO (int8: (lane >> 4) * 32), and the temporaries
  MLOC, T1, T2, NEGMR, M1.
SGPRs s80-s95 (clobbered): s[80:83] descriptor of the kv head's tiles, s84 soffset (t * TBT), s85 t, s86 first key
of the tile (index in [A ; B]), s87 keys of the tile inside its segment, s88 / s89 temps, s90 permlanex16 select,
s91 vcc temp.

Stream per tile: positions 0 .. NQK-1 the K fragments (QK order), NQK .. P-1 the V^T fragments (PV order); position
p + R is loaded into the slot p was read from, right after p's WMMA(s); positions past the tile load the next tile's
K fragments (past the last tile of the last kv head they read 0: the descriptor's range is the copy's size). int8:
the next tile's key scales are loaded right after the softmax (their registers are free then). Every wait is
computed by simulating the issue order (loads return in order), so no wait is longer than its load needs.
The softmax replays k_attn_vt's instructions (attention.hip; disassembly of the engine build): max on the raw logits
x SMUL for unmasked tiles, masked logits x SMUL then the max otherwise; lazy rescale past 2^8 with exp2f's range
reduction; P = bf16(exp2(s * m1 - m)) rounded half up; the row sum as one v_dot2 chain over the tile.
Hazards handled by hand: VALU -> VCC -> VALU (s_wait_alu va_vcc), VALU -> SGPR -> VALU (va_sdst), SALU -> SGPR ->
VALU / VMEM (sa_sdst).
"""
import os
import re
import sys

W_VCC = "s_wait_alu 0xfffd"    # va_vcc(0)
W_VSDST = "s_wait_alu 0xf1ff"  # va_sdst(0)
W_SSDST = "s_wait_alu 0xfffe"  # sa_sdst(0)


class Variant:
    def __init__(self, q8, R, B):
        self.q8, self.R, self.B = q8, R, B
        self.BK = 64 if q8 else 32
        self.NKT = self.BK // 16
        self.NQ = 4 if q8 else 8        # K / Q fragments per 16-key sub-tile
        self.ND = 8                      # V^T / O chunks
        self.NQK = self.NKT * self.NQ    # K fragments per tile
        self.NPV = self.NKT * self.ND    # V^T fragments per tile
        self.P = self.NQK + self.NPV
        self.KB = self.NQK * 512
        self.VB = self.NPV * 512
        self.TBT = self.KB + self.VB + (self.BK * 4 if q8 else 0)
        self.QB = 0
        self.OB = 16 if q8 else 32
        self.RB = self.OB + 64
        self.SB = self.RB + 4 * R
        self.SCB = self.SB + 8 * self.NKT
        t = self.SCB + (8 * self.NKT if q8 else 0)
        names = ["VO", "SMUL", "LOV", "HIV", "LH8", "MRUN", "LRUN", "SCO", "MLOC", "T1", "T2", "NEGMR", "M1"]
        if not q8:
            names.remove("SCO")
        self.reg = {}
        for n in names:
            self.reg[n] = t
            t += 1
        self.NVGPR = t
        assert self.NVGPR <= 192, "8 waves per SIMD need <= 192 VGPRs (%d)" % self.NVGPR
        self.name = "DRING_%s_R%d_B%d" % ("I8" if q8 else "BF", R, B)

    # ---- register helpers ----
    def v(self, n):
        return "v%d" % self.reg[n]

    def ring(self, r):
        return "v[%d:%d]" % (self.RB + 4 * r, self.RB + 4 * r + 3)

    def ring_half(self, r, h):
        return "v[%d:%d]" % (self.RB + 4 * r + 2 * h, self.RB + 4 * r + 2 * h + 1)

    def q(self, c):
        return "v[%d:%d]" % (4 * c, 4 * c + 3)

    def q_half(self, c, h):
        return "v[%d:%d]" % (4 * c + 2 * h, 4 * c + 2 * h + 1)

    def o(self, c):
        return "v[%d:%d]" % (self.OB + 8 * c, self.OB + 8 * c + 7)

    def s(self, kt):
        return "v[%d:%d]" % (self.SB + 8 * kt, self.SB + 8 * kt + 7)

    def sv(self, kt, i):
        return "v%d" % (self.SB + 8 * kt + i)

    def p(self, kt):
        return "v[%d:%d]" % (self.SB + 8 * kt, self.SB + 8 * kt + 3)

    def sc(self, kt, i):
        return "v%d" % (self.SCB + 8 * kt + i)

    def sc4(self, kt, h):
        return "v[%d:%d]" % (self.SCB + 8 * kt + 4 * h, self.SCB + 8 * kt + 4 * h + 3)

    # ---- stream ----
    def frag_imm(self, p):
        """instruction offset of tile position p (p >= P: the next tile's)"""
        nxt, pp = divmod(p, self.P)
        if pp < self.NQK:
            if self.q8:
                kt, c = pp // self.NQ, pp % self.NQ
            else:
                c, kt = pp // self.NKT, pp % self.NKT
            off = (kt * self.NQ + c) * 512
        else:
            i = pp - self.NQK
            c, kt = i // self.NKT, i % self.NKT
            off = self.KB + (kt * self.ND + c) * 512
        return nxt * self.TBT + off

    def load_frag(self, slot, p):
        return "buffer_load_b128 %s, %s, s[80:83], s84 offen offset:%d" % (self.ring(slot), self.v("VO"), self.frag_imm(p))

    def load_scales(self, kt, h, nxt=1):
        imm = nxt * self.TBT + self.KB + self.VB + kt * 64 + h * 16  # nxt 1: the next tile's
        return "buffer_load_b128 %s, %s, s[80:83], s84 offen offset:%d" % (self.sc4(kt, h), self.v("SCO"), imm)


def plan_stream(V, U):
    """Event list of U tile bodies (after a prologue that issued the first tile's scales and ring positions 0..R-1),
    with the s_wait_loadcnt count each consumer needs. Loads return in order: waiting for count N completes all but
    the N most recently issued loads."""
    R, B, P = V.R, V.B, V.P
    issued = []  # load ids in issue order
    # prologue of the simulation: three warm-up tiles so that the bodies are in steady state; the generated prologue
    # issues the same loads relative to its first tile (checked below)
    def tile_events(t):
        ev = []
        for i in range(V.NQK):
            ev.append(("consume", (t, i)))
            if i % B == B - 1:
                for j in range(i - B + 1, i + 1):
                    ev.append(("issue", ("R", t, j + R)))
        ev.append(("softmax", t))
        if V.q8:
            for k in range(V.NKT * 2):
                ev.append(("issue", ("S", t + 1, k)))
        for i in range(V.NPV):
            p = V.NQK + i
            ev.append(("consume", (t, p)))
            if i % B == B - 1:
                for j in range(p - B + 1, p + 1):
                    ev.append(("issue", ("R", t, j + R)))
        return ev

    def norm(lid):  # ("R", t, p) with p >= P -> ("R", t + 1, p - P)
        if lid[0] == "R":
            t, p = lid[1], lid[2]
            while p >= P:
                t, p = t + 1, p - P
            return ("R", t, p)
        return lid

    # simulate from the generated prologue (the first tile's scales, then ring positions 0 .. R-1) over enough tiles
    # to reach the steady state; each wait is the minimum over all tiles of its phase (the loop body is shared), which
    # is exact in steady state and never under-waits the first tiles (a count above the loads in flight costs nothing)
    issued = []
    if V.q8:
        for k in range(V.NKT * 2):
            issued.append(("S", 0, k))
    for p in range(R):
        issued.append(("R", 0, p))
    st, last = {}, {}
    NT = 4 * U + 4
    for t in range(NT):
        for kind, x in tile_events(t):
            if kind == "issue":
                issued.append(norm(x))
                continue
            if kind == "consume":
                need = [norm(("R",) + x)]
                key = (t % U, "c", x[1])
            elif kind == "softmax" and V.q8:
                need = [("S", t, k) for k in range(V.NKT * 2)]
                key = (t % U, "s", 0)
            else:
                continue
            n = len(issued) - 1 - max(issued.index(l) for l in need)
            st[key] = min(st.get(key, n), n)
            if t >= NT - U:
                last[key] = n
    # periodic: the steady-state count (last tiles) is what every other tile of the phase needs or more
    for key, n in last.items():
        assert st[key] <= n
    return st


def gen(V):
    R = V.R
    U = 1
    while (V.P * U) % R:
        U += 1
    W = plan_stream(V, U)
    L = []
    a = L.append
    # ---- prologue: descriptor, first tile ----
    a(W_SSDST)  # the scalar operands may have just been written by the compiler's SALU code (asmx sgpr-hazard)
    a("s_mov_b32 s80, %[base_lo]")
    a("s_and_b32 s81, %[base_hi], 0xffff")
    a("s_mov_b32 s82, %[nrec]")
    a("s_mov_b32 s83, 0x31004000")
    a("s_mov_b32 s90, 0x76543210")
    a("s_mov_b32 s85, %[vt0]")
    a("s_mul_i32 s84, s85, %d" % V.TBT)
    a(W_SSDST)
    if V.q8:  # the first tile's scales
        for kt in range(V.NKT):
            for h in range(2):
                a(V.load_scales(kt, h, 0))
    for p in range(R):
        a(V.load_frag(p % R, p))
    last_wait = [None]

    def wait(n):
        a("s_wait_loadcnt %d" % n)

    for u in range(U):
        base = V.P * u
        sl = lambda p: (base + p) % R
        a("L_tile%d_%%=:" % u)
        # ---- the tile's keys: s86 = first key (index in [A ; B]), s87 = keys inside its segment, s88 = unmasked ----
        a("s_cmp_lt_i32 s85, %[nta]")
        a("s_cselect_b32 s88, 0, %[nta]")                      # tiles of A before this tile's segment
        a("s_cselect_b32 s92, %[lena], %[lenb]")                # the segment's length
        a("s_cselect_b32 s93, 0, %[lena]")                      # segment start in [A ; B]
        a("s_sub_co_i32 s89, s85, s88")
        a("s_mul_i32 s89, s89, %d" % V.BK)                      # j0s: first key inside the segment
        a("s_sub_co_i32 s87, s92, s89")                          # keys left in the segment
        a("s_add_co_i32 s86, s93, s89")                          # first key of the tile in [A ; B]
        a(W_SSDST)  # s[86:87] are read by VALUs (masked tiles)
        # unmasked: s87 >= BK && s86 >= wlo && s86 + BK <= whi
        a("s_cmp_ge_i32 s87, %d" % V.BK)
        a("s_cselect_b32 s88, 1, 0")
        a("s_cmp_ge_i32 s86, %[wlo]")
        a("s_cselect_b32 s88, s88, 0")
        a("s_add_co_i32 s89, s86, %d" % V.BK)
        a("s_cmp_le_i32 s89, %[whi]")
        a("s_cselect_b32 s88, s88, 0")
        # ---- S^T = K Q^T ----
        for i in range(V.NQK):
            if i % V.B == 0:
                wait(min(W[(u, "c", j)] for j in range(i, min(i + V.B, V.NQK))))
            if V.q8:
                kt, c = i // V.NQ, i % V.NQ
                for h in range(2):
                    first = c == 0 and h == 0
                    a("v_wmma_i32_16x16x16_iu8 %s, %s, %s, %s neg_lo:[1,1,0]" % (
                        V.s(kt), V.ring_half(sl(i), h), V.q_half(c, h), "0" if first else V.s(kt)))
            else:
                c, kt = i // V.NKT, i % V.NKT
                a("v_wmma_f32_16x16x16_bf16 %s, %s, %s, %s" % (V.s(kt), V.ring(sl(i)), V.q(c), "0" if c == 0 else V.s(kt)))
            if i % V.B == V.B - 1:
                for j in range(i - V.B + 1, i + 1):
                    a(V.load_frag(sl(j), j + R))
        vals = [V.sv(kt, i) for kt in range(V.NKT) for i in range(8)]
        if V.q8:  # s = float(si) * key scale
            wait(W[(u, "s", 0)])
            for r in vals:
                a("v_cvt_f32_i32 %s, %s" % (r, r))
            for kt in range(V.NKT):
                for i in range(8):
                    a("v_mul_f32 %s, %s, %s" % (V.sv(kt, i), V.sv(kt, i), V.sc(kt, i)))
        # ---- online softmax ----
        a("s_cmp_eq_u32 s88, 0")
        a("s_cbranch_scc1 L_mask%d_%%=" % u)
        max_chain(a, V, vals)
        xhalf_max(a, V)
        a("v_mul_f32 %s, %s, %s" % (V.v("MLOC"), V.v("SMUL"), V.v("MLOC")))
        a("v_mov_b32 %s, %s" % (V.v("M1"), V.v("SMUL")))
        a("s_branch L_sm%d_%%=" % u)
        a("L_mask%d_%%=:" % u)
        # key k of the tile is kept iff e_lo <= k <= e_hi: e_lo = LOV - first key, e_hi = min(HIV - first key, keys
        # left - LH8) - 1. Kept iff (k - e_lo) | (e_hi - k) >= 0: its sign spread over the word selects -inf (v_bfi),
        # no VCC round trips
        T1, T2, MLOC, A_, B_ = V.v("T1"), V.v("T2"), V.v("MLOC"), V.v("NEGMR"), V.v("M1")
        a("v_subrev_nc_u32 %s, s86, %s" % (T1, V.v("LOV")))
        a("v_subrev_nc_u32 %s, s86, %s" % (T2, V.v("HIV")))
        a("v_sub_nc_u32 %s, s87, %s" % (MLOC, V.v("LH8")))
        a("v_min_i32 %s, %s, %s" % (T2, T2, MLOC))
        a("v_add_nc_u32 %s, -1, %s" % (T2, T2))
        for kt in range(V.NKT):
            for i in range(8):
                r, k = V.sv(kt, i), kt * 16 + i
                a("v_mul_f32 %s, %s, %s" % (r, r, V.v("SMUL")))
                a("v_sub_nc_u32 %s, %d, %s" % (A_, k, T1))
                a("v_subrev_nc_u32 %s, %d, %s" % (B_, k, T2))
                a("v_or_b32 %s, %s, %s" % (A_, A_, B_))
                a("v_ashrrev_i32 %s, 31, %s" % (A_, A_))
                a("v_bfi_b32 %s, %s, 0xff800000, %s" % (r, A_, r))
        max_chain(a, V, vals)
        xhalf_max(a, V)
        a("v_mov_b32 %s, 1.0" % V.v("M1"))
        a("L_sm%d_%%=:" % u)
        # lazy rescale on the lanes where mloc > mrun + 8 (exec mask, as the compiler does): alpha = exp2f(mrun - mloc)
        # range-reduced as the compiler lowers exp2f
        T1, T2, MLOC, MRUN, LRUN, NEGMR, M1 = (V.v(n) for n in ("T1", "T2", "MLOC", "MRUN", "LRUN", "NEGMR", "M1"))
        a("v_add_f32 %s, 0x41000000, %s" % (T1, MRUN))
        a("s_mov_b32 s94, exec_lo")
        a("v_cmpx_gt_f32 %s, %s" % (MLOC, T1))
        a("s_cbranch_execz L_nors%d_%%=" % u)
        a("v_sub_f32 %s, %s, %s" % (T1, MRUN, MLOC))
        a("v_cmp_gt_f32 vcc_lo, 0xc2fc0000, %s" % T1)
        a(W_VCC)
        a("v_cndmask_b32_e64 %s, 0, 0x42800000, vcc_lo" % T2)
        a("v_add_f32 %s, %s, %s" % (T1, T1, T2))
        a("v_cndmask_b32_e64 %s, 0, 0xffffffc0, vcc_lo" % T2)
        a("v_exp_f32 %s, %s" % (T1, T1))
        a("v_ldexp_f32 %s, %s, %s" % (T1, T1, T2))
        a("v_mul_f32 %s, %s, %s" % (LRUN, LRUN, T1))
        for c in range(V.ND):
            for i in range(8):
                r = V.OB + 8 * c + i
                a("v_mul_f32 v%d, v%d, %s" % (r, r, T1))
        a("v_mov_b32 %s, %s" % (MRUN, MLOC))
        a("L_nors%d_%%=:" % u)
        a("s_mov_b32 exec_lo, s94")
        # P^T = bf16(exp2(s * m1 - mr)) (rounded half up), running sum of P as the WMMAs use it
        a("v_cmp_neq_f32 vcc_lo, 0xff800000, %s" % MRUN)
        a(W_VCC)
        a("v_cndmask_b32_e64 %s, 0x80000000, -%s, vcc_lo" % (NEGMR, MRUN))
        for r in vals:
            a("v_fma_f32 %s, %s, %s, %s" % (r, r, M1, NEGMR))
        for r in vals:
            a("v_exp_f32 %s, %s" % (r, r))
        for r in vals:
            a("v_add_nc_u32 %s, 0x8000, %s" % (r, r))
        for kt in range(V.NKT):
            for i in range(4):
                a("v_perm_b32 %s, %s, %s, 0x7060302" % (V.sv(kt, i), V.sv(kt, 2 * i + 1), V.sv(kt, 2 * i)))
        # (the row sum: one v_dot2 after each of the first NKT * 4 PV WMMAs below, in k_attn_vt's order)
        if V.q8:  # the next tile's key scales (their registers are free now)
            for kt in range(V.NKT):
                for h in range(2):
                    a(V.load_scales(kt, h))
        # ---- O^T += V^T P^T ----
        for i in range(V.NPV):
            p = V.NQK + i
            if i % V.B == 0:
                wait(min(W[(u, "c", V.NQK + j)] for j in range(i, min(i + V.B, V.NPV))))
            c, kt = i // V.NKT, i % V.NKT
            a("v_wmma_f32_16x16x16_bf16 %s, %s, %s, %s" % (V.o(c), V.ring(sl(p)), V.p(kt), V.o(c)))
            if i < V.NKT * 4:  # row sum term i: P^T kt i // 4, pair i % 4 (its chain is spread over the WMMAs)
                a("v_dot2_f32_bf16 %s, %s, 0x3f803f80, %s" % (V.v("LRUN"), V.sv(i // 4, i % 4), V.v("LRUN")))
            if i % V.B == V.B - 1:
                for j in range(p - V.B + 1, p + 1):
                    a(V.load_frag(sl(j), j + R))
        # ---- next tile ----
        a("s_add_co_i32 s84, s84, %d" % V.TBT)
        a("s_add_co_i32 s85, s85, 1")
        a("s_cmp_lt_i32 s85, %[vt1]")
        if u == U - 1:
            a("s_cbranch_scc1 L_tile0_%=")
        else:
            a("s_cbranch_scc0 L_done_%=")
    a("L_done_%=:")
    a("s_wait_loadcnt 0")
    return insert_delays(L)


TRANS = ("v_exp_f32", "v_log_f32", "v_rcp_f32", "v_rsq_f32", "v_sqrt_f32", "v_sin_f32", "v_cos_f32")


def _vregs(op):
    op = op.strip().lstrip("-")
    m = re.fullmatch(r"v(\d+)", op)
    if m:
        return {int(m.group(1))}
    m = re.fullmatch(r"v\[(\d+):(\d+)\]", op)
    if m:
        return set(range(int(m.group(1)), int(m.group(2)) + 1))
    return set()


def insert_delays(L):
    """s_delay_alu before each VALU op that reads a VGPR written by one of the last 4 VALU ops (VALU_DEP_n) or the last
    3 transcendental ops (TRANS32_DEP_n), as LLVM's AMDGPUInsertDelayAlu does for compiled code: the SQ then issues
    other waves while the result is in flight instead of stalling the VALU. WMMAs are left out on both sides (their
    chains run best back to back, and a VALU after a WMMA waits on the WMMA's issue anyway). State is dropped at labels
    and branches (a missing hint only costs time; the hardware interlocks)."""
    out = []
    hist = []  # recent VALU ops: (regs written, is_trans); index -1 = latest
    for line in L:
        t = line.strip()
        if t.endswith(":") or t.startswith(("s_branch", "s_cbranch")):
            out.append(line)
            hist = []
            continue
        mn = t.split()[0] if t else ""
        if not mn.startswith("v_"):
            out.append(line)
            continue
        ops = [x.strip() for x in t[len(mn):].split(",")]
        wmma = mn.startswith("v_wmma")
        cmp_ = mn.startswith("v_cmp")
        dst = set() if cmp_ else _vregs(ops[0])
        srcs = set()
        for o in (ops if cmp_ else ops[1:]):
            srcs |= _vregs(o.split()[0] if o else o)
        if not wmma:
            dep, hit = None, None
            nv = nt = 0
            for k in range(len(hist) - 1, -1, -1):
                w, tr = hist[k]
                if tr:
                    nt += 1
                else:
                    nv += 1
                if w & srcs:
                    if tr and nt <= 3 and nv <= 4:
                        dep, hit = "TRANS32_DEP_%d" % nt, k
                    elif not tr and nv <= 4:
                        dep, hit = "VALU_DEP_%d" % nv, k
                    break
                if nv >= 4 and nt >= 3:
                    break
            if dep:
                out.append("s_delay_alu instid0(%s)" % dep)
                # that op and every older one of its kind (they complete in order) have landed
                ktr = hist[hit][1]
                hist = [(set(), tr) if (j <= hit and tr == ktr) else (w, tr) for j, (w, tr) in enumerate(hist)]
        out.append(line)
        hist.append((set() if wmma else dst, mn.split("_e")[0] in TRANS or mn in TRANS))
        hist = [(w - dst, tr) for (w, tr) in hist[:-1]] + hist[-1:]  # an older write to dst no longer matters
        if wmma:  # a WMMA takes 8-16 issue cycles: everything before it has landed
            hist = [(set(), False)] * 4
        hist = hist[-8:]
    return out


def max_chain(a, V, vals):
    """MLOC = max(-inf, the lane's logits): k_attn_vt's v_max3 chain regrouped into four interleaved partial maxima
    (MLOC, T2, NEGMR, M1; free here) so that no op waits on the one before it. The max is exact in any order (a zero's
    sign can differ, which no later value depends on: exp2(+-0) = 1, compares equal)."""
    acc = [V.v("MLOC"), V.v("T2"), V.v("NEGMR"), V.v("M1")]
    items = ["0xff800000"] + vals
    groups = [items[k::4] for k in range(4)]
    ops = []
    for k, g in enumerate(groups):
        seq = []
        first = True
        i = 0
        while i < len(g):
            if first:
                take = g[i:i + 3]
                i += len(take)
                if len(take) == 3:
                    seq.append("v_max3_num_f32 %s, %s, %s, %s" % (acc[k], take[0], take[1], take[2]))
                elif len(take) == 2:
                    seq.append("v_max_num_f32 %s, %s, %s" % (acc[k], take[0], take[1]))
                else:
                    seq.append("v_mov_b32 %s, %s" % (acc[k], take[0]))
                first = False
            else:
                take = g[i:i + 2]
                i += len(take)
                if len(take) == 2:
                    seq.append("v_max3_num_f32 %s, %s, %s, %s" % (acc[k], acc[k], take[0], take[1]))
                else:
                    seq.append("v_max_num_f32 %s, %s, %s" % (acc[k], acc[k], take[0]))
        ops.append(seq)
    for j in range(max(len(x) for x in ops)):  # round robin over the groups
        for seq in ops:
            if j < len(seq):
                a(seq[j])
    a("v_max3_num_f32 %s, %s, %s, %s" % (acc[0], acc[0], acc[1], acc[2]))
    a("v_max_num_f32 %s, %s, %s" % (acc[0], acc[0], acc[3]))


def xhalf_max(a, V):  # MLOC = max(MLOC, MLOC of lane ^ 16), canonicalised as the compiler does
    m, t = V.v("MLOC"), V.v("T1")
    a("v_mov_b32 %s, %s" % (t, m))
    a("v_permlanex16_b32 %s, %s, s90, 0xfedcba98" % (t, t))
    a("v_max_num_f32 %s, %s, %s" % (t, t, t))
    a("v_max_num_f32 %s, %s, %s" % (m, m, t))


# (int8 Q.K, ring depth R, loads per batch B); the index within each Q.K type is the plan's variant number
VARIANTS = [(False, 8, 1), (False, 8, 2), (False, 12, 2), (False, 16, 4), (False, 16, 2), (False, 16, 8),
            (True, 8, 1), (True, 8, 2), (True, 8, 4), (True, 4, 2)]


def main():
    out = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(os.path.abspath(__file__)), "dit_attn_ring.inc")
    with open(out, "w") as f:
        f.write("// generated by gen_dit_ring.py: do not edit\n")
        for q8, R, B in VARIANTS:
            V = Variant(q8, R, B)
            lines = gen(V)
            f.write("// %s: %d VGPRs, tile %d B\n" % (V.name, V.NVGPR, V.TBT))
            f.write("#define %s \\\n" % V.name)
            f.write(" \\\n".join('  "%s\\n"' % l for l in lines))
            f.write("\n")
            clob = ['"v%d"' % r for r in range(V.RB, V.SB + 8 * V.NKT)]
            if q8:
                clob += ['"v%d"' % r for r in range(V.SCB, V.SCB + 8 * V.NKT)]
            clob += ['"v%d"' % V.reg[n] for n in ("MLOC", "T1", "T2", "NEGMR", "M1")]
            clob += ['"s%d"' % r for r in range(80, 96)]
            f.write("#define %s_CLOBBERS %s, \"vcc_lo\", \"scc\", \"memory\"\n" % (V.name, ", ".join(clob)))
            # the statement, bound to the kernel's variables (k_dit_ring): qv (Q^T fragments), o0 / o1 (O^T),
            # mrun / lrun, the per-lane inputs and the scalar tile parameters
            r = V.reg
            outs = ['"+{v[%d:%d]}"(o0)' % (V.OB, V.OB + 31), '"+{v[%d:%d]}"(o1)' % (V.OB + 32, V.OB + 63),
                    '"+{v%d}"(mrun)' % r["MRUN"], '"+{v%d}"(lrun)' % r["LRUN"]]
            ins = ['"{v[0:%d]}"(qv)' % (V.OB - 1)]
            for n, var in (("VO", "vo"), ("SMUL", "smul"), ("LOV", "lov"), ("HIV", "hiv"), ("LH8", "lh8"), ("SCO", "sco")):
                if n in r:
                    ins.append('"{v%d}"(%s)' % (r[n], var))
            ins += ['[%s] "s"(%s)' % (x, x) for x in ("base_lo", "base_hi", "nrec", "vt0", "vt1", "nta", "lena", "lenb", "wlo", "whi")]
            f.write("#define %s_STMT asm volatile(%s : %s : %s : %s_CLOBBERS)\n" % (V.name, V.name, ", ".join(outs), ", ".join(ins), V.name))
            f.write("#define %s_NVGPR %d\n#define %s_TBT %d\n" % (V.name, V.NVGPR, V.name, V.TBT))
            print("%s: %d lines, %d VGPRs" % (V.name, len(lines), V.NVGPR))
        # dispatch: DRING_STMT_BF(VAR) / DRING_STMT_I8(VAR) and the variant lists
        for q8, tag in ((False, "BF"), (True, "I8")):
            names = [Variant(*v).name for v in VARIANTS if v[0] == q8]
            body = " else ".join("if constexpr (VAR == %d) %s_STMT;" % (i, n) for i, n in enumerate(names))
            f.write("#define DRING_STMT_%s(VAR) %s\n" % (tag, body))
            f.write("#define DRING_NV_%s %d\n" % (tag, len(names)))
            f.write("#define DRING_CASES_%s(X) %s\n" % (tag, " ".join("X(%d)" % i for i in range(len(names)))))
    print("wrote", out)


if __name__ == "__main__":
    main()
