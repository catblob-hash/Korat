#!/usr/bin/env python3
"""Hand-scheduled K loop of k_gemm (gemm.hip) for GEMMs whose weights are stored in the compute type
(bf16 x bf16, f16 x f16, int8 x int8, fp8 x fp8, int4 x int4): writes gemm_kloop.inc.

Each variant is one inline-asm block that runs the whole K loop of one output tile for one wave of the 8-wave
workgroup: global loads into staging registers, LDS stores, fragment reads and WMMAs, with the same LDS layout
(64-byte rows, chunk ^ ((row >> 1) & 3) swizzle), the same K tiles per buffer and the same WMMA operands per
accumulator in the same K order as the compiled loop (KLOOP / KLOOP_SB), so the accumulators come out bit-identical.

What it saves against the compiled loop, per K tile and wave:
- no VALU at all: per-chunk global offsets stay constant (rows past M / N get an out-of-range offset once, in C++),
  the K advance is the SGPR soffset; LDS buffers are selected by instruction offsets (the double-buffered loop is
  unrolled twice, the tail is emitted per buffer parity);
- one wait per dependency batch instead of one per load (loads return in order);
- options (OPTS) under A/B in tests/gkl_lab.hip.

Requirements checked by the caller (kern::gemm_asm_ok): K bytes a multiple of the 64-byte tile row, at least
3 K tiles (double buffer) / 2 (single buffer), not conv / low-rank tail; grouped (MoE) launches: cfg 3, bf16 x bf16 /
int8 / fp8 or same-type int8 / fp8 / int4 (quantised activations, gemm_grouped_q.hip).
"""
import os
import sys

# compute type: (bits, WMMA, WMMAs per 16-byte fragment pair, modifiers)
TYPES = {
    "BF16": (16, "v_wmma_f32_16x16x16_bf16", 1, ""),
    "F16": (16, "v_wmma_f32_16x16x16_f16", 1, ""),
    "I8": (8, "v_wmma_i32_16x16x16_iu8", 2, " neg_lo:[1,1,0]"),
    "FP8": (8, "v_wmma_f32_16x16x16_fp8_fp8", 2, ""),
    "I4": (4, "v_wmma_i32_16x16x32_iu4", 2, " neg_lo:[1,1,0]"),
}
# kern::GemmPlan cfg -> BM, BN, WM, WN (8 waves); 3 = the grouped (MoE) GEMM's 64 x 128 tile (grouped cfg 0);
# 8 = the convolution's 192 x 96 tile (12 waves of 48 x 32, conv plan cfg 8)
TILES = {0: (128, 128, 2, 4), 1: (128, 256, 2, 4), 2: (256, 128, 4, 2), 3: (64, 128, 2, 4), 8: (192, 96, 4, 3)}
RB = 64       # LDS bytes per tile row (and global bytes per row and K tile, X and W alike)


# K-loop options (gkl_lab / moe_lab A/B): base = memory ops bunched per phase; deep = a second staging set, global
# loads four K tiles ahead (double buffer only); prio = s_setprio 1 over the memory bursts; wprog = one load wait per
# LDS store; deep5 / deep6 / deep8 = 3 / 4 / 6 staging sets, loads 5 / 6 / 8 K tiles ahead (grouped tile only: the
# dense tiles have no registers for them)
OPTS = ("base", "deep", "prio", "wprog", "deep5", "deep6", "deep8")
SETS = {"deep": 2, "deep5": 3, "deep6": 4, "deep8": 6}   # staging sets (double buffer); 1 otherwise


# weights widened to the compute type in the loop (grouped tile, bf16 compute): bytes per 16 compute elements
WIDEN = {"I8": 16, "FP8": 16}


class Variant:
    def __init__(self, ty, cfg, sb, opt, wt=None, nm=None, cv=False):
        self.ty, self.cfg, self.sb, self.opt = ty, cfg, sb, opt
        # cv: implicit-GEMM convolution (k_gemm CV): X chunk offsets follow the tap (computed in the loop at tap
        # boundaries, as G_LOAD does per K tile: source pixel of the tap, zero padding out of range, fused 2x
        # nearest upsampling); bf16, single buffer, option base
        self.cv = cv
        assert not cv or (ty == "BF16" and sb and opt == "base" and wt is None and nm is None), "conv: bf16 SB base"
        assert cfg != 8 or cv, "192 x 96: conv only"
        self.wt = wt                                # None: weights in the compute type
        assert wt is None or (ty == "BF16" and cfg == 3 and not sb), "widening: grouped bf16 tile only"
        self.E = 2 if wt else 1                     # LDS chunks per global weight chunk
        self.WB = RB // self.E                      # weight bytes per row and K tile
        self.S = 1 if sb else SETS.get(opt, 1)       # staging sets: global loads run S + 2 K tiles ahead
        self.deep = self.S > 1
        self.bits, self.mn, self.subs, self.mod = TYPES[ty]
        BM, BN, WM, WN = TILES[cfg]
        self.BM, self.BN = BM, BN
        self.NT = NT = WM * WN * 32                 # threads per workgroup
        self.TM, self.TN = BM // WM // 16, BN // WN // 16
        self.BUFB = (BM + BN) * RB
        self.CX, self.CW = BM * 4 // NT, BN * (self.WB // 16) // NT
        assert BN * (self.WB // 16) % NT == 0
        self.CPT = self.CX + self.CW
        self.NF = self.TN + self.TM                 # fragment registers per K half
        # nm: the wave's 16-row subtiles that hold rows (grouped: ragged experts leave most of the last tile empty);
        # the WMMAs and fragment reads of the others are not issued, as the compiled loop's NM versions
        self.gr = nm is not None
        self.nm = self.TM if nm is None else nm
        self.NFR = self.TN + self.nm if self.nm else 0   # fragment reads per K half
        self.NACC = self.TN * self.TM * 8
        r = self.NACC
        self.F0 = r; r += 4 * self.NF
        self.F1 = r; r += 4 * self.NF
        self.STG = r; r += 4 * self.CPT
        r += 4 * self.CPT * (self.S - 1)
        if self.wt:                                 # widened weight chunks (two banks: a bank is rewritten one
            self.WT = (r, r + 4 * self.E * self.CW)  # store phase later) and convert temporaries
            r += 8 * self.E * self.CW
            self.TT = r; r += 4
        self.VO = r; r += self.CPT
        if cv:                                      # X chunk c: tap (0, 0) source position cvy * 65536 + cvx,
            self.CVP = r; r += self.CX              # lane byte column, temporaries (chunks two at a time)
            self.XCOL = r; r += 1
            self.NCT = min(self.CX, 2)
            self.CT = r; r += self.NCT
        self.SX = r; r += 1
        if self.wt:
            self.SWQ = tuple(range(r, r + self.E)); r += self.E   # LDS address of widened chunk q (swizzled)
        else:
            self.SW = r; r += 1
        self.AH = (r, r + 1); self.BH = (r + 2, r + 3); r += 4
        self.NVGPR = r
        assert 4 * self.CPT <= 4 * self.NF, "prologue stages K tiles 0 / 1 in the fragment registers"
        assert self.NACC % 16 == 0
        self.name = "GKL_%s%s%s_C%d_%s_%s%s" % ("CV_" if cv else "", ty, "_" + wt if wt else "", cfg, "SB" if sb else "DB",
                                                opt.upper(), "_M%d" % nm if self.gr else "")
        self.KMIN = 2 if sb else self.S + 2


def gen(V):
    L = []
    a = L.append
    lab = lambda s: "L_%s_%%=" % s

    def ldf(F, H, b):  # fragment reads of K half H from buffer b into fragment set F
        out = []
        if not V.nm:
            return out
        for tn in range(V.TN):
            o = b * V.BUFB + tn * 16 * RB
            out.append("ds_load_b128 v[%d:%d], v%d%s" % (F + 4 * tn, F + 4 * tn + 3, V.AH[H], " offset:%d" % o if o else ""))
        for tm in range(V.nm):
            r = F + 4 * (V.TN + tm)
            o = b * V.BUFB + tm * 16 * RB
            out.append("ds_load_b128 v[%d:%d], v%d%s" % (r, r + 3, V.BH[H], " offset:%d" % o if o else ""))
        return out

    def widen(src, dst):  # one global weight chunk (4 words) -> E * 4 words of the compute type (exact, as widen<>)
        out, T = [], V.TT
        for i in range(4):
            r, o0, o1 = src + i, dst + 2 * i, dst + 2 * i + 1
            if V.wt == "I8":     # sign-extended bytes, exact fp32, high halves paired (widen<I8, BF16>)
                out += ["v_bfe_i32 v%d, v%d, 0, 8" % (T, r), "v_bfe_i32 v%d, v%d, 8, 8" % (T + 1, r),
                        "v_bfe_i32 v%d, v%d, 16, 8" % (T + 2, r), "v_ashrrev_i32 v%d, 24, v%d" % (T + 3, r)]
                out += ["v_cvt_f32_i32 v%d, v%d" % (T + j, T + j) for j in range(4)]
            else:                # FP8: two e4m3 -> two exact fp32 per convert (widen<FP8, BF16>)
                out += ["v_cvt_pk_f32_fp8 v[%d:%d], v%d" % (T, T + 1, r),
                        "v_cvt_pk_f32_fp8 v[%d:%d], v%d op_sel:[1,0]" % (T + 2, T + 3, r)]
            out += ["v_perm_b32 v%d, v%d, v%d, 0x7060302" % (o0, T + 1, T), "v_perm_b32 v%d, v%d, v%d, 0x7060302" % (o1, T + 3, T + 2)]
        return out

    def stores(src, b, bank=0):  # staging chunks -> LDS buffer b (weights widened into bank `bank`)
        out = []
        for c in range(V.CPT):
            if c < V.CX:
                o = b * V.BUFB + c * (V.NT // 4) * RB
                out.append("ds_store_b128 v%d, v[%d:%d]%s" % (V.SX, src + 4 * c, src + 4 * c + 3, " offset:%d" % o if o else ""))
            elif V.wt:
                cc = c - V.CX
                assert cc == 0, "one weight chunk per thread"
                wt = V.WT[bank]
                out += widen(src + 4 * c, wt)
                o = b * V.BUFB
                for q in range(V.E):
                    out.append("ds_store_b128 v%d, v[%d:%d]%s" % (V.SWQ[q], wt + 4 * q, wt + 4 * q + 3, " offset:%d" % o if o else ""))
            else:
                cc = c - V.CX
                o = b * V.BUFB + cc * (V.NT // 4) * RB
                out.append("ds_store_b128 v%d, v[%d:%d]%s" % (V.SW, src + 4 * c, src + 4 * c + 3, " offset:%d" % o if o else ""))
        return out

    def loads(dst, soff, tile):  # one K tile -> staging chunks (X chunks first); tile: immediate K tile (soff null)
        out = []
        for c in range(V.CPT):
            x = c < V.CX
            rs = "s[80:83]" if x else "s[84:87]"
            so = soff if (x or not V.wt or soff == "null") else "s92"
            imm = tile * (RB if x else V.WB)
            if x and V.cv:                           # conv: the tap's offset (VO), channel tile within it (s93)
                so, imm = "s93", 0
            out.append("buffer_load_b128 v[%d:%d], v%d, %s, %s offen%s" % (dst + 4 * c, dst + 4 * c + 3, V.VO + c, rs, so,
                                                                           " offset:%d" % imm if imm else ""))
        return out

    def advance():
        return ["s_add_co_i32 s88, s88, %d" % RB] + (["s_add_co_i32 s92, s92, %d" % V.WB] if V.wt else [])

    # ---- conv: X chunk offsets of the tap (ky, kx), as G_LOAD: source position sy = cvy + ky, sx = cvx + kx;
    # zeros (out-of-range offset) unless sy < Hs and sx < Ws (unsigned: padding and rows past M); fused upsampling:
    # source pixel (sy >> ups, sx >> ups); offset = (iy * W + ix) * cinb + lane byte column. The chunk's position is
    # one integer p = cvy * 65536 + cvx (|cvx| < 32768): p + ky * 65536 + kx = sy * 65536 + sx, sx = its low half
    # sign-extended, sy * 65536 = the rest (compared with Hs << 16, shifted right by 16 + ups).
    # SGPRs: s93 channel tile byte offset in the tap, s94 channel tile, s95 kx, s96 ky * 65536 + kx, s97.. masks
    def xoff():
        out = ["s_wait_alu 0xfffe"]                  # s96 (SALU) read by VALU
        for g in range(0, V.CX, V.NCT):
            cs = range(g, min(V.CX, g + V.NCT))
            t = lambda c: V.CT + c - g
            out += ["v_add_nc_u32 v%d, s96, v%d" % (t(c), V.CVP + c) for c in cs]
            out += ["v_bfe_i32 v%d, v%d, 0, 16" % (V.VO + c, t(c)) for c in cs]
            out += ["v_sub_nc_u32 v%d, v%d, v%d" % (t(c), t(c), V.VO + c) for c in cs]
            out += ["v_cmp_gt_u32_e64 s%d, %%[hs16], v%d" % (97 + 2 * c, t(c)) for c in cs]
            out += ["v_cmp_gt_u32_e64 s%d, %%[ws], v%d" % (98 + 2 * c, V.VO + c) for c in cs]
            out += ["v_lshrrev_b32 v%d, %%[sh], v%d" % (t(c), t(c)) for c in cs]
            out += ["v_lshrrev_b32 v%d, %%[ups], v%d" % (V.VO + c, V.VO + c) for c in cs]
            out += ["v_mad_u32_u24 v%d, v%d, %%[cw], v%d" % (t(c), t(c), V.VO + c) for c in cs]
            out += ["v_mad_u32_u24 v%d, v%d, %%[cinb], v%d" % (t(c), t(c), V.XCOL) for c in cs]
            out += ["s_and_b32 s%d, s%d, s%d" % (97 + 2 * c, 97 + 2 * c, 98 + 2 * c) for c in cs]
            out += ["s_wait_alu 0xfffe"]             # masks (SALU) read by VALU
            out += ["v_cndmask_b32_e64 v%d, 0x80000000, v%d, s%d" % (V.VO + c, t(c), 97 + 2 * c) for c in cs]
        return out

    ncv = [0]

    def xadv():  # after the X loads of a K tile: next channel tile, at the end of a tap the next tap's offsets
        if not V.cv:
            return []
        ncv[0] += 1
        l = "L_cv%d_%%=" % ncv[0]
        # s96 (read by VALU) gets one SALU write per tap: + 1, or + 65536 - (kw - 1) at the end of a kernel row (a
        # second SALU write reading the first would need s_wait_alu sa_sdst(0) between them)
        return ["s_add_co_i32 s93, s93, %d" % RB, "s_add_co_i32 s94, s94, 1", "s_cmp_lg_u32 s94, %[tpt]",
                "s_cbranch_scc1 " + l, "s_mov_b32 s94, 0", "s_mov_b32 s93, 0", "s_add_co_i32 s95, s95, 1",
                "s_cmp_lg_u32 s95, %[kw]", "s_cselect_b32 s95, s95, 0", "s_cselect_b32 s90, 1, %[kwr]",
                "s_add_co_i32 s96, s96, s90"] + xoff() + [l + ":"]

    def mma(F, tns, ops=(), at=1):  # WMMAs of fragment set F over A fragments tns; ops spread from WMMA `at`
        ops = list(ops)
        i = 0
        for sub in range(V.subs):
            for tn in tns:
                for tm in range(V.nm):
                    d = 8 * (tn * V.TM + tm)
                    ra, rb = F + 4 * tn, F + 4 * (V.TN + tm)
                    if V.subs == 1:
                        sa, sb = "v[%d:%d]" % (ra, ra + 3), "v[%d:%d]" % (rb, rb + 3)
                    else:
                        sa = "v[%d:%d]" % (ra + 2 * sub, ra + 2 * sub + 1)
                        sb = "v[%d:%d]" % (rb + 2 * sub, rb + 2 * sub + 1)
                    a("%s v[%d:%d], %s, %s, v[%d:%d]%s" % (V.mn, d, d + 7, sa, sb, d, d + 7, V.mod))
                    i += 1
                    if i >= at and ops:
                        a(ops.pop(0))
        for o in ops:
            a(o)

    def barrier():
        a("s_wait_dscnt 0")
        a("s_barrier_signal -1")
        a("s_barrier_wait 0xffff")

    def emit(ops):
        for o in ops:
            a(o)

    allt = list(range(V.TN))
    # ---- descriptors (the scalar operands may have just been written by the compiler's SALU code) ----
    a("s_wait_alu 0xfffe")
    a("s_mov_b32 s80, %[xlo]")
    a("s_and_b32 s81, %[xhi], 0xffff")
    a("s_mov_b32 s82, %[xn]")
    a("s_mov_b32 s83, 0x31004000")
    a("s_mov_b32 s84, %[wlo]")
    a("s_and_b32 s85, %[whi], 0xffff")
    a("s_mov_b32 s86, %[wn]")
    a("s_mov_b32 s87, 0x31004000")
    a("s_wait_alu 0xfffe")

    pr_on = ["s_setprio 1"] if V.opt == "prio" else []
    pr_off = ["s_setprio 0"] if V.opt == "prio" else []

    def store_ops(src, b, outstanding, bank=0):
        """LDS stores of a staging set; `outstanding` = global loads issued after the set's (they may stay in flight)"""
        assert V.opt != "wprog" or not V.wt
        st = stores(src, b, bank)
        if V.opt == "wprog":
            return [("s_wait_loadcnt %d\n" % (outstanding + V.CPT - 1 - c)) + x for c, x in enumerate(st)]
        st[0] = ("s_wait_loadcnt %d\n" % outstanding) + st[0]
        return st

    if not V.sb:
        S = V.S
        D = S + 2                                    # global loads run D K tiles ahead of the WMMAs
        U = S if S % 2 == 0 else 2 * S               # loop unroll: buffer parity and staging set both repeat
        stg = lambda j: V.STG + 4 * V.CPT * (j % S)  # staging set of K tile j + 2
        # ---- prologue: K tiles 0 / 1 to LDS buffers 0 / 1 (staged in the fragment registers), tiles 2.. in flight ----
        emit(loads(V.F0, "null", 0))
        emit(loads(V.F1, "null", 1))
        for j in range(S):
            emit(loads(stg(j), "null", 2 + j))
        a("s_mov_b32 s88, %d" % (D * RB))
        if V.wt:
            a("s_mov_b32 s92, %d" % (D * V.WB))
        a("s_sub_co_i32 s89, %%[ktn], %d" % D)       # F = full iterations (store + load)
        a("s_wait_loadcnt %d" % (V.CPT * (D - 2)))
        emit(stores(V.F0, 0, 0))
        emit(stores(V.F1, 1, 1))
        barrier()
        emit(ldf(V.F0, 0, 0))
        a("s_wait_alu 0xfffe")
        if U == 2:
            a("s_and_b32 s90, s89, 1")
            a("s_lshr_b32 s89, s89, 1")             # pairs of full iterations
        else:                                        # s89 = F / U, s90 = F % U (F < 2^16)
            a("s_mul_i32 s90, s89, %d" % ((65536 + U - 1) // U))
            a("s_lshr_b32 s90, s90, 16")
            a("s_wait_alu 0xfffe")
            a("s_mul_i32 s91, s90, %d" % U)
            a("s_wait_alu 0xfffe")
            a("s_sub_co_i32 s91, s89, s91")
            a("s_mov_b32 s89, s90")
            a("s_wait_alu 0xfffe")
            a("s_mov_b32 s90, s91")
        a("s_wait_alu 0xfffe")

        def body(t, store, load, after):
            """K tile t (mod U) in buffer t & 1: h0 WMMAs (F0, read before), h1 (F1); stores tile t + 2 into t & 1,
            loads t + D. after: global loads issued after the ones of tile t + 2 (still in flight at the store)"""
            b = t & 1
            emit(pr_on)
            emit(ldf(V.F1, 1, b))
            emit(pr_off)
            a("s_wait_dscnt %d" % V.NFR)              # F0 done (F1 may be in flight)
            mma(V.F0, allt)
            barrier()                                # all waves hold tile t; tile t + 1 visible
            emit(pr_on)
            emit(ldf(V.F0, 0, b ^ 1))
            emit(pr_off)
            mma(V.F1, allt)
            tail = []
            if store:
                tail += store_ops(stg(t), b, after, t & 1)
            if load:
                tail += loads(stg(t), "s88", 0) + advance()
            if tail:
                emit(pr_on)
                emit(tail)
                emit(pr_off)

        def last(b):
            emit(ldf(V.F1, 1, b))
            a("s_wait_dscnt %d" % V.NFR)
            mma(V.F0, allt)
            a("s_wait_dscnt 0")
            mma(V.F1, allt)

        ahead = V.CPT * (D - 3)                      # loads in flight behind tile t + 2's in a full iteration

        def tail(r):  # t = KTN - D .. KTN - 1, where t = KTN - D = F = r (mod U)
            for i in range(S):                       # stores KTN - S + i, the loads behind it still in flight
                body(r + i, True, False, V.CPT * (S - 1 - i))
            body(r + S, False, False, 0)
            last((r + S + 1) & 1)

        a("s_cmp_eq_u32 s89, 0")
        a("s_cbranch_scc1 " + lab("np"))
        a(lab("loop") + ":")
        for j in range(U):
            body(j, True, True, ahead)
        a("s_sub_co_i32 s89, s89, 1")
        a("s_wait_alu 0xfffe")
        a("s_cmp_lg_u32 s89, 0")
        a("s_cbranch_scc1 " + lab("loop"))
        a(lab("np") + ":")
        # remainder r = F % U full iterations, then the tail (per r)
        for r in range(U):
            if r + 1 < U:
                a("s_cmp_lg_u32 s90, %d" % r)
                a("s_cbranch_scc1 " + lab("r%d" % (r + 1)))
            for j in range(r):
                body(j, True, True, ahead)
            tail(r)
            if r + 1 < U:
                a("s_branch " + lab("end"))
                a(lab("r%d" % (r + 1)) + ":")
        a(lab("end") + ":")
    else:
        # ---- single buffer: tile 0 to LDS, tile 1 in flight, all fragments of tile 0 read ----
        if V.cv:
            emit(["s_mov_b32 s93, 0", "s_mov_b32 s94, 0", "s_mov_b32 s95, 0", "s_mov_b32 s96, 0"])
            emit(xoff())
        emit(loads(V.STG, "null", 0))
        emit(xadv())
        a("s_mov_b32 s88, %d" % (2 * RB))
        a("s_sub_co_i32 s89, %[ktn], 2")            # iterations that load
        a("s_wait_loadcnt 0")
        emit(stores(V.STG, 0))
        emit(loads(V.STG, "null", 1))
        emit(xadv())
        barrier()
        emit(ldf(V.F0, 0, 0))
        emit(ldf(V.F1, 1, 0))
        h0, h1 = list(range(V.TN // 2)), list(range(V.TN // 2, V.TN))

        def body(load):
            a("s_wait_dscnt %d" % V.NFR)              # F0 done
            mma(V.F0, allt)
            barrier()                                # every wave holds all fragments of tile t
            st = store_ops(V.STG, 0, 0)
            if load:
                st += loads(V.STG, "s88", 0) + advance() + xadv()
            emit(pr_on)
            emit(st)
            emit(pr_off)
            mma(V.F1, h0)
            barrier()                                # tile t + 1 visible
            emit(pr_on)
            emit(ldf(V.F0, 0, 0))
            emit(pr_off)
            mma(V.F1, h1)
            emit(pr_on)
            emit(ldf(V.F1, 1, 0))
            emit(pr_off)

        a("s_wait_alu 0xfffe")
        a("s_cmp_eq_u32 s89, 0")
        a("s_cbranch_scc1 " + lab("nl"))
        a(lab("it") + ":")
        body(True)
        a("s_sub_co_i32 s89, s89, 1")
        a("s_wait_alu 0xfffe")
        a("s_cmp_lg_u32 s89, 0")
        a("s_cbranch_scc1 " + lab("it"))
        a(lab("nl") + ":")
        body(False)
        a("s_wait_dscnt %d" % V.NFR)
        mma(V.F0, allt)
        a("s_wait_dscnt 0")
        mma(V.F1, allt)
        if V.cv:
            # VALUs here read SGPRs the compiler owns (the geometry operands), which its hazard pass cannot see:
            # four ds_nop end the VALU-read tracking (wave32; as LLVM's AMDGPUWaitSGPRHazards culls), so the
            # compiler's SALU writes after this block need no s_wait_alu
            for _ in range(4):
                a("ds_nop")
    # multi-line entries (wait + store) are split here
    return [x for l in L for x in l.split("\n")]


VARIANTS = [(ty, cfg, sb, o) for ty in TYPES for cfg in (0, 1, 2) for sb in (False, True) for o in OPTS[:4]
            if not (sb and cfg == 2)]
# grouped GEMM (MoE experts; bf16 activations, bf16 / int8 / fp8 weights): double buffer only, one variant per count
# of the wave's subtiles that hold rows (0 .. TM)
GOPTS = ("base", "deep", "deep6", "deep8")
VARIANTS += [("BF16", 3, False, o, wt, nm) for wt in (None,) + tuple(WIDEN) for o in GOPTS for nm in range(TILES[3][0] // TILES[3][2] // 16 + 1)]
# grouped GEMM with quantised activations (same-type int8 / fp8 / int4): deep8 where the problem has 8 K tiles, deep
# for shorter K (int4 down rows of 512: 4 K tiles)
VARIANTS += [(ty, 3, False, o, None, nm) for ty in ("I8", "FP8", "I4") for o in ("deep", "deep8")
             for nm in range(TILES[3][0] // TILES[3][2] // 16 + 1)]
# implicit-GEMM convolution (bf16, single buffer: the conv plan's cfg 2 = 128 x 256, 4 = 256 x 128, 8 = 192 x 96)
VARIANTS += [("BF16", cfg, True, "base", None, None, True) for cfg in (1, 2, 8)]


def main():
    out = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(os.path.abspath(__file__)), "gemm_kloop.inc")
    with open(out, "w") as f:
        f.write("// generated by gen_gemm_kloop.py: do not edit\n")
        for v in VARIANTS:
            V = Variant(*v)
            lines = gen(V)
            f.write("// %s: %d VGPRs, %d lines\n" % (V.name, V.NVGPR, len(lines)))
            f.write("#define %s \\\n" % V.name)
            f.write(" \\\n".join('  "%s\\n"' % l for l in lines))
            f.write("\n")
            clob = ['"v%d"' % r for r in range(V.F0, V.VO)] + ['"s%d"' % r for r in range(80, 93)]
            if V.cv:   # the X chunk offsets and temporaries; tap state and validity masks
                clob += ['"v%d"' % (V.VO + c) for c in range(V.CX)] + ['"v%d"' % (V.CT + c) for c in range(V.NCT)]
                clob += ['"s%d"' % r for r in range(93, 97 + 2 * V.CX)]
                assert V.sb, "s90: free in the single-buffer loop only"
            f.write("#define %s_CLOBBERS %s, \"scc\", \"memory\"\n" % (V.name, ", ".join(clob)))
            outs = ['"+{v[%d:%d]}"(gk%d)' % (32 * i, 32 * i + 31, i) for i in range(V.NACC // 32)]
            if V.NACC % 32:   # 192 x 96: 48 accumulators
                outs += ['"+{v[%d:%d]}"(gkh)' % (V.NACC - 16, V.NACC - 1)]
            ins = ['"{v%d}"(gko[%d])' % (V.VO + c, c) for c in range(V.CPT) if not (V.cv and c < V.CX)]
            if V.cv:
                ins += ['"{v%d}"(gkcp[%d])' % (V.CVP + c, c) for c in range(V.CX)]
                ins += ['"{v%d}"(gkxcol)' % V.XCOL]
                ins += ['[%s] "s"(gk_%s)' % (x, x) for x in ("hs16", "ws", "cw", "cinb", "ups", "sh", "kw", "kwr", "tpt")]
            ins += ['"{v%d}"(gksx)' % V.SX]
            ins += ['"{v%d}"(gksw%d)' % (r, q) for q, r in enumerate(V.SWQ)] if V.wt else ['"{v%d}"(gksw)' % V.SW]
            ins += ['"{v%d}"(gkah0)' % V.AH[0], '"{v%d}"(gkah1)' % V.AH[1], '"{v%d}"(gkbh0)' % V.BH[0], '"{v%d}"(gkbh1)' % V.BH[1]]
            ins += ['[%s] "s"(gk_%s)' % (x, x) for x in ("xlo", "xhi", "xn", "wlo", "whi", "wn", "ktn")]
            f.write("#define %s_STMT asm volatile(%s : %s : %s : %s_CLOBBERS)\n" % (V.name, V.name, ", ".join(outs), ", ".join(ins), V.name))
            f.write("#define %s_NVGPR %d\n" % (V.name, V.NVGPR))
        # GKL_STMT_<type>[_<weight type>](CFG, SB, OPT): the statement of a variant, as an if-constexpr chain
        for ty, wt in [(t, None) for t in TYPES] + [("BF16", w) for w in WIDEN]:
            vs = [V for V in (Variant(*v) for v in VARIANTS) if V.ty == ty and V.wt == wt and not V.cv]
            body = " else ".join("if constexpr ((CFG) == %d && (SB) == %s && (OPT) == %d && (NM) == %d) { %s_STMT; }" %
                                 (V.cfg, "true" if V.sb else "false", OPTS.index(V.opt), V.nm, V.name) for V in vs)
            f.write("#define GKL_STMT_%s%s(CFG, SB, OPT, NM) %s\n" % (ty, "_" + wt if wt else "", body))
        # GKL_STMT_CV_BF16(CFG): the conv variant of a tile (cfg 1 = 128 x 256, 2 = 256 x 128, 8 = 192 x 96)
        vs = [V for V in (Variant(*v) for v in VARIANTS) if V.cv]
        f.write("#define GKL_STMT_CV_BF16(CFG) %s\n" % " else ".join(
            "if constexpr ((CFG) == %d) { %s_STMT; }" % (V.cfg, V.name) for V in vs))
        f.write("#define GKL_NOPT %d\n" % len(OPTS))
    print("wrote", out, len(VARIANTS), "variants")


if __name__ == "__main__":
    main()
