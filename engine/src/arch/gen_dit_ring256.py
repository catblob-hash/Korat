#!/usr/bin/env python3
"""Generates dit_attn_ring256.inc: the tile loop of k_dit_ring256 (attention.hip; DiT attention, head dim 256, e.g.
Ideogram 4.6) as one inline-asm block with every register assigned by hand.

  python3 gen_dit_ring256.py [OUT=dit_attn_ring256.inc]

Same arithmetic as the plain kernel k_attn<256, 4, 16> (attention.hip; the head-dim-256 path without transposed V), so
the outputs are bit-identical: its softmax runs per 16-key tile, and this loop replays the instructions the compiler
emits for it (disassembly of the engine build) on each 16-key half of a 32-key tile:
  s' = sl2 * s (masked keys: -inf); m = max of the lane's 8 (seeded with -inf), then max with the other half's
  (permlanex16; the compiled code uses ds_bpermute, the same value); lazy rescale where m > mrun + 8: alpha =
  exp2f(mrun - m) range-reduced as the compiler lowers exp2f (x < -126: exp(x + 64) * 2^-64), O *= alpha, lrun =
  alpha * lrun, mrun = m; p = exp2f(s' - mrun) range-reduced the same way, 0 while mrun = -inf; the row sum adds the
  unrounded p in key order ((p0 + p1) + p2 ...) and lrun = (sum + lrun) + the other half's sum (the compiler's
  reassociation: the two halves of the wave hold different lrun); P = bf16(p) rounded to nearest even (NaN: quiet).
  The fast paths skip exp2f's range reduction and the NaN handling when no lane of the wave needs them (exact: x >=
  -126 takes x + 0 and ldexp by 0). The second half's rescale of O waits until the first half's PV WMMAs are done
  (the plain kernel rescales O between its 16-key tiles); the rescaled lanes go through EXEC as compiled.

Tiled K / V^T, per kv head, tiles t of 32 keys, TBT = 32 KiB each (attention.hip k_ring256_tile, or the producer):
  K blocks   (kt, c) at (kt * 16 + c) * 512           kt = 16-key half, c = 16-dim chunk
  V^T blocks (kt, c) at KB + (kt * 16 + c) * 512        KB = 16 KiB
A block is 512 B in the A-operand lane order: K lane l = key kt*16 + (l & 15), dims c*16 + (l >> 4)*8; V^T lane l =
dim c*16 + (l & 15), keys kt*16 + (l >> 4)*8. V^T of keys past the sequence must be 0 (K there is masked).

Register map (VGPRs, wave32, 256 per wave, 5 waves / SIMD):
  v0-63     Q^T fragments (WMMA B operand), chunk c in v[4c:4c+3]                (asm input)
  v64-191   O^T accumulators, chunk c in v[64+8c:64+8c+7]                       (asm in/out)
  ring      R fragments of 4 VGPRs from v192
  S         S^T of the key halves, kt in v[S+8kt:+7]; P^T (bf16) in place in v[S+8kt:+3]
  then VO (lane * 16), MRUN, LRUN (in/out), MLOC, ALPHB (the second half's alpha), temporaries T1..
SGPRs s80-s91 (clobbered): s[80:83] descriptor of the kv head's tiles, s84 soffset (t * TBT), s85 t, s86 lanes whose
O waits for the second half's rescale, s87 saved EXEC, s88 / s89 temps, s90 permlanex16 select.

Stream per tile (as gen_dit_ring.py / gen_attn_ring.py): positions 0..31 the K fragments (QK order: chunk p / 2, key
half p % 2, so the two halves' S^T chains alternate), 32..63 the V^T fragments (PV order: chunk f % 16, key half f / 16);
position p + R is loaded into the slot p was read from, right after p's WMMA batch; positions past the tile load the
next tile's. Waits from gen_dit_ring.plan_stream, s_delay_alu from gen_dit_ring.insert_delays.
Hazards handled by hand: VALU -> VCC -> VALU / SALU (s_wait_alu va_vcc), VALU -> SGPR -> SALU (va_sdst), SALU ->
SGPR -> VALU / VMEM (sa_sdst).
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from gen_dit_ring import plan_stream, insert_delays  # noqa: E402

W_VCC = "s_wait_alu 0xfffd"    # va_vcc(0)
W_VSDST = "s_wait_alu 0xf1ff"  # va_sdst(0)
W_SSDST = "s_wait_alu 0xfffe"  # sa_sdst(0)

NEG_INF = "0xff800000"
M126 = "0xc2fc0000"   # -126.0
F64 = "0x42800000"    # 64.0
I_M64 = "0xffffffc0"  # -64
F8 = "0x41000000"     # 8.0


class Variant:
    def __init__(self, R, B):
        self.R, self.B = R, B
        self.q8 = False
        self.BK, self.NKT = 32, 2
        self.NQ, self.ND = 16, 16
        self.NQK = self.NKT * self.NQ   # K fragments per tile (32)
        self.NPV = self.NKT * self.ND   # V^T fragments per tile (32)
        self.P = self.NQK + self.NPV
        self.KB = self.NQK * 512
        self.TBT = self.KB + self.NPV * 512
        self.OB, self.RB = 64, 192
        self.SB = self.RB + 4 * R
        t = self.SB + 16
        self.reg = {}
        for n in ("VO", "MRUN", "LRUN", "MLOC", "ALPHB", "T1", "T2", "T3"):
            self.reg[n] = t
            t += 1
        self.NVGPR = t
        assert self.NVGPR <= 256, "%d VGPRs" % self.NVGPR
        self.name = "DRING256_R%d_B%d" % (R, B)

    def v(self, n):
        return "v%d" % self.reg[n]

    def ring(self, r):
        return "v[%d:%d]" % (self.RB + 4 * r, self.RB + 4 * r + 3)

    def q(self, c):
        return "v[%d:%d]" % (4 * c, 4 * c + 3)

    def o(self, c):
        return "v[%d:%d]" % (self.OB + 8 * c, self.OB + 8 * c + 7)

    def s(self, kt):
        return "v[%d:%d]" % (self.SB + 8 * kt, self.SB + 8 * kt + 7)

    def sv(self, kt, i):
        return "v%d" % (self.SB + 8 * kt + i)

    def p(self, kt):
        return "v[%d:%d]" % (self.SB + 8 * kt, self.SB + 8 * kt + 3)

    def frag_imm(self, p):
        """instruction offset of stream position p (p >= P: the next tile's)"""
        nxt, pp = divmod(p, self.P)
        if pp < self.NQK:
            c, kt = pp // 2, pp % 2
            off = (kt * 16 + c) * 512
        else:
            i = pp - self.NQK
            c, kt = i % 16, i // 16
            off = self.KB + (kt * 16 + c) * 512
        return nxt * self.TBT + off

    def load_frag(self, slot, p):
        return "buffer_load_b128 %s, %s, s[80:83], s84 offen offset:%d" % (self.ring(slot), self.v("VO"), self.frag_imm(p))


def exp2f_rr(a, V, x, t):
    """x = exp2f(x) as compiled: range reduction below -126 (exp(x + 64) * 2^-64); clobbers vcc, t"""
    a("v_cmp_gt_f32 vcc_lo, %s, %s" % (M126, x))
    a(W_VCC)
    a("v_cndmask_b32_e64 %s, 0, %s, vcc_lo" % (t, F64))
    a("v_add_f32 %s, %s, %s" % (x, x, t))
    a("v_cndmask_b32_e64 %s, 0, %s, vcc_lo" % (t, I_M64))
    a("v_exp_f32 %s, %s" % (x, x))
    a("v_ldexp_f32 %s, %s, %s" % (x, x, t))


def alpha(a, V, dst):
    """dst = exp2f(mrun - mloc) (compiled range reduction)"""
    a("v_sub_f32 %s, %s, %s" % (dst, V.v("MRUN"), V.v("MLOC")))
    exp2f_rr(a, V, dst, V.v("T2"))


def softmax_half(a, V, kt, u, cold):
    """k_attn<256, 4, 16>'s softmax of one 16-key tile on key half kt (s' = sl2 * s already in place, masked -inf).
    Rarely taken paths go to `cold` (emitted after the loop, each branching back)."""
    x = [V.sv(kt, i) for i in range(8)]
    MLOC, MRUN, LRUN, ALPHB, T1, T2, T3 = (V.v(n) for n in ("MLOC", "MRUN", "LRUN", "ALPHB", "T1", "T2", "T3"))
    tag = "%d_%d" % (kt, u)
    c = cold.append
    # max of the lane's 8 (with the compiled chain's -inf seed: all-NaN lanes give -inf), then the other half's
    a("v_max3_num_f32 %s, %s, %s, %s" % (MLOC, x[0], x[1], x[2]))
    a("v_max3_num_f32 %s, %s, %s, %s" % (T1, x[3], x[4], x[5]))
    a("v_max3_num_f32 %s, %s, %s, %s" % (T2, x[6], x[7], NEG_INF))
    a("v_max3_num_f32 %s, %s, %s, %s" % (MLOC, MLOC, T1, T2))
    a("v_mov_b32 %s, %s" % (T1, MLOC))
    a("v_permlanex16_b32 %s, %s, s90, 0xfedcba98" % (T1, T1))
    a("v_max_num_f32 %s, %s, %s" % (T1, T1, T1))
    a("v_max_num_f32 %s, %s, %s" % (MLOC, MLOC, T1))
    # lazy rescale on the lanes where mloc > mrun + 8
    a("v_add_f32 %s, %s, %s" % (T1, F8, MRUN))
    if kt == 0:  # O now (the first half's PV has not started)
        a("s_mov_b32 s87, exec_lo")
        a("v_cmpx_gt_f32 %s, %s" % (MLOC, T1))
        a("s_cbranch_execnz L_rs%s_%%=" % tag)
        a("L_rsb%s_%%=:" % tag)
        a("s_mov_b32 exec_lo, s87")
        c("L_rs%s_%%=:" % tag)
        alpha(c, V, T1)
        c("v_mul_f32 %s, %s, %s" % (LRUN, T1, LRUN))
        for cc in range(16):
            for i in range(8):
                r = V.OB + 8 * cc + i
                c("v_mul_f32 v%d, v%d, %s" % (r, r, T1))
        c("v_mov_b32 %s, %s" % (MRUN, MLOC))
        c("s_branch L_rsb%s_%%=" % tag)
    else:  # O after the first half's PV WMMAs (s86 = the lanes, ALPHB = their alpha)
        a("v_cmp_gt_f32_e64 s86, %s, %s" % (MLOC, T1))
        a(W_VSDST)
        a("s_cmp_eq_u32 s86, 0")
        a("s_cbranch_scc0 L_rs%s_%%=" % tag)
        a("L_rsb%s_%%=:" % tag)
        c("L_rs%s_%%=:" % tag)
        c("s_mov_b32 s87, exec_lo")
        c("s_mov_b32 exec_lo, s86")
        alpha(c, V, ALPHB)
        c("v_mul_f32 %s, %s, %s" % (LRUN, ALPHB, LRUN))
        c("v_mov_b32 %s, %s" % (MRUN, MLOC))
        c("s_mov_b32 exec_lo, s87")
        c("s_branch L_rsb%s_%%=" % tag)
    # x = s' - mrun; p = exp2f(x): the plain v_exp_f32 unless some lane has x < -126 or NaN
    for r in x:
        a("v_sub_f32 %s, %s, %s" % (r, r, MRUN))
    a("v_minimum3_f32 %s, %s, %s, %s" % (T1, x[0], x[1], x[2]))
    a("v_minimum3_f32 %s, %s, %s, %s" % (T2, x[3], x[4], x[5]))
    a("v_minimum3_f32 %s, %s, %s, %s" % (T3, x[6], x[7], T1))
    a("v_minimum3_f32 %s, %s, %s, %s" % (T1, T3, T2, T2))
    a("v_cmp_nle_f32 vcc_lo, %s, %s" % (M126, T1))  # !(-126 <= min): below or NaN
    a(W_VCC)
    a("s_cmp_eq_u32 vcc_lo, 0")
    a("s_cbranch_scc0 L_xs%s_%%=" % tag)
    for r in x:
        a("v_exp_f32 %s, %s" % (r, r))
    a("L_xsb%s_%%=:" % tag)
    c("L_xs%s_%%=:" % tag)
    for r in x:
        exp2f_rr(c, V, r, T1)
    c("s_branch L_xsb%s_%%=" % tag)
    # lanes with no key yet (mrun = -inf): p = 0
    a("v_cmp_eq_f32 vcc_lo, %s, %s" % (NEG_INF, MRUN))
    a(W_VCC)
    a("s_cmp_eq_u32 vcc_lo, 0")
    a("s_cbranch_scc0 L_dd%s_%%=" % tag)
    a("L_ddb%s_%%=:" % tag)
    c("L_dd%s_%%=:" % tag)
    c("s_mov_b32 s87, exec_lo")
    c("s_mov_b32 exec_lo, vcc_lo")
    for r in x:
        c("v_mov_b32 %s, 0" % r)
    c("s_mov_b32 exec_lo, s87")
    c("s_branch L_ddb%s_%%=" % tag)
    # row sum of the unrounded p in key order
    a("v_add_f32 %s, %s, %s" % (T1, x[0], x[1]))
    for r in x[2:]:
        a("v_add_f32 %s, %s, %s" % (T1, r, T1))
    # P = bf16(p) rounded to nearest even; NaN (then the sum is NaN): quiet NaN, as compiled
    a("v_cmp_u_f32 vcc_lo, %s, %s" % (T1, T1))
    a(W_VCC)
    a("s_cmp_eq_u32 vcc_lo, 0")
    a("s_cbranch_scc0 L_nan%s_%%=" % tag)
    tmp = [T2, T3, MLOC] + ([V.sv(0, 4), V.sv(0, 5)] if kt == 1 else [])
    for i, r in enumerate(x):
        a("v_bfe_u32 %s, %s, 16, 1" % (tmp[i % len(tmp)], r))
        a("v_add3_u32 %s, %s, %s, 0x7fff" % (r, r, tmp[i % len(tmp)]))
    a("L_rne%s_%%=:" % tag)
    c("L_nan%s_%%=:" % tag)
    for r in x:
        c("v_bfe_u32 %s, %s, 16, 1" % (T2, r))
        c("v_add3_u32 %s, %s, %s, 0x7fff" % (T2, r, T2))
        c("v_or_b32 %s, 0x400000, %s" % (T3, r))
        c("v_cmp_u_f32 vcc_lo, %s, %s" % (r, r))
        c(W_VCC)
        c("v_cndmask_b32 %s, %s, %s, vcc_lo" % (r, T2, T3))
    c("s_branch L_rne%s_%%=" % tag)
    for i in range(4):
        a("v_perm_b32 %s, %s, %s, 0x7060302" % (V.sv(kt, i), x[2 * i + 1], x[2 * i]))
    # lrun = (sum + lrun) + the other half's sum
    a("v_add_f32 %s, %s, %s" % (T2, T1, LRUN))
    a("v_permlanex16_b32 %s, %s, s90, 0xfedcba98" % (T1, T1))
    a("v_add_f32 %s, %s, %s" % (LRUN, T2, T1))


def gen(V):
    R = V.R
    U = 1
    while (V.P * U) % R:
        U += 1
    W = plan_stream(V, U)
    L = []
    a = L.append
    cold = []
    # ---- prologue: descriptor, first tile ----
    a(W_SSDST)  # the scalar operands may have just been written by the compiler's SALU code
    a("s_mov_b32 s80, %[base_lo]")
    a("s_and_b32 s81, %[base_hi], 0xffff")
    a("s_mov_b32 s82, %[nrec]")
    a("s_mov_b32 s83, 0x31004000")
    a("s_mov_b32 s90, 0x76543210")
    a("s_mov_b32 s85, 0")
    a("s_mov_b32 s84, 0")
    a(W_SSDST)
    for p in range(R):
        a(V.load_frag(p % R, p))

    def wait(n):
        a("s_wait_loadcnt %d" % n)

    for u in range(U):
        base = V.P * u
        sl = lambda p: (base + p) % R
        a("L_tile%d_%%=:" % u)
        # ---- S^T = K Q^T, the two key halves' chains alternating ----
        for i in range(V.NQK):
            if i % V.B == 0:
                wait(min(W[(u, "c", j)] for j in range(i, min(i + V.B, V.NQK))))
            c, kt = i // 2, i % 2
            a("v_wmma_f32_16x16x16_bf16 %s, %s, %s, %s" % (V.s(kt), V.ring(sl(i)), V.q(c), "0" if c == 0 else V.s(kt)))
            if i % V.B == V.B - 1:
                for j in range(i - V.B + 1, i + 1):
                    a(V.load_frag(sl(j), j + R))
        # ---- s' = sl2 * s; the last, partial tile masks keys past the sequence to -inf ----
        for kt in range(2):
            for i in range(8):
                a("v_mul_f32 %s, %%[sl2], %s" % (V.sv(kt, i), V.sv(kt, i)))
        a("s_cmp_lt_i32 s85, %[tfull]")
        a("s_cbranch_scc1 L_full%d_%%=" % u)
        T1 = V.v("T1")
        a("v_lshrrev_b32 %s, 8, %s" % (T1, V.v("VO")))        # lane >> 4
        a("v_lshlrev_b32 %s, 3, %s" % (T1, T1))               # (lane >> 4) * 8
        a("v_sub_nc_u32 %s, %%[nval], %s" % (T1, T1))         # keys of the tile valid: k < nval - (lane >> 4) * 8
        for kt in range(2):
            for i in range(8):
                r = V.sv(kt, i)
                a("v_cmp_lt_i32 vcc_lo, %d, %s" % (kt * 16 + i, T1))
                a(W_VCC)
                a("v_cndmask_b32 %s, %s, %s, vcc_lo" % (r, NEG_INF, r))
        a("L_full%d_%%=:" % u)
        # ---- the two 16-key softmaxes ----
        softmax_half(a, V, 0, u, cold)
        softmax_half(a, V, 1, u, cold)
        # ---- O^T += V^T P^T: the first half's keys, the second half's rescale, the second half's keys ----
        for i in range(V.NPV):
            p = V.NQK + i
            if i % V.B == 0:
                wait(min(W[(u, "c", V.NQK + j)] for j in range(i, min(i + V.B, V.NPV))))
            c, kt = i % 16, i // 16
            a("v_wmma_f32_16x16x16_bf16 %s, %s, %s, %s" % (V.o(c), V.ring(sl(p)), V.p(kt), V.o(c)))
            if i % V.B == V.B - 1:
                for j in range(p - V.B + 1, p + 1):
                    a(V.load_frag(sl(j), j + R))
            if i == 15:  # the second half's rescale of O (cold)
                assert i % V.B == V.B - 1
                a("s_cmp_eq_u32 s86, 0")
                a("s_cbranch_scc0 L_od%d_%%=" % u)
                a("L_odb%d_%%=:" % u)
                cold.append("L_od%d_%%=:" % u)
                cold.append("s_mov_b32 s87, exec_lo")
                cold.append("s_mov_b32 exec_lo, s86")
                for cc in range(16):
                    for ii in range(8):
                        r = V.OB + 8 * cc + ii
                        cold.append("v_mul_f32 v%d, v%d, %s" % (r, r, V.v("ALPHB")))
                cold.append("s_mov_b32 exec_lo, s87")
                cold.append("s_branch L_odb%d_%%=" % u)
        # ---- next tile ----
        a("s_add_co_i32 s84, s84, %d" % V.TBT)
        a("s_add_co_i32 s85, s85, 1")
        a("s_cmp_lt_i32 s85, %[nt]")
        if u == U - 1:
            a("s_cbranch_scc1 L_tile0_%=")
        else:
            a("s_cbranch_scc0 L_done_%=")
    a("L_done_%=:")
    a("s_wait_loadcnt 0")
    a("s_branch L_end_%=")
    L.extend(cold)  # rarely taken blocks, out of the loop's instruction stream
    a("L_end_%=:")
    return insert_delays(L)


# (ring depth R, loads per batch B); the index is the plan's variant number
VARIANTS = [(10, 2), (8, 2), (8, 1), (10, 1)]


def main():
    out = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(os.path.abspath(__file__)), "dit_attn_ring256.inc")
    with open(out, "w") as f:
        f.write("// generated by gen_dit_ring256.py: do not edit\n")
        names = []
        for R, B in VARIANTS:
            V = Variant(R, B)
            lines = gen(V)
            names.append(V.name)
            f.write("// %s: %d VGPRs, tile %d B\n" % (V.name, V.NVGPR, V.TBT))
            f.write("#define %s \\\n" % V.name)
            f.write(" \\\n".join('  "%s\\n"' % l for l in lines))
            f.write("\n")
            clob = ['"v%d"' % r for r in range(V.RB, V.SB + 16)]
            clob += ['"v%d"' % V.reg[n] for n in ("MLOC", "ALPHB", "T1", "T2", "T3")]
            clob += ['"s%d"' % r for r in range(80, 92)]
            f.write("#define %s_CLOBBERS %s, \"vcc_lo\", \"scc\", \"memory\"\n" % (V.name, ", ".join(clob)))
            r = V.reg
            outs = ['"+{v[64:95]}"(o0)', '"+{v[96:127]}"(o1)', '"+{v[128:159]}"(o2)', '"+{v[160:191]}"(o3)',
                    '"+{v%d}"(mrun)' % r["MRUN"], '"+{v%d}"(lrun)' % r["LRUN"]]
            ins = ['"{v[0:31]}"(q0)', '"{v[32:63]}"(q1)', '"{v%d}"(vo)' % r["VO"]]
            ins += ['[%s] "s"(%s)' % (x, x) for x in ("base_lo", "base_hi", "nrec", "nt", "tfull", "nval", "sl2")]
            f.write("#define %s_STMT asm volatile(%s : %s : %s : %s_CLOBBERS)\n" % (V.name, V.name, ", ".join(outs), ", ".join(ins), V.name))
            f.write("#define %s_TBT %d\n" % (V.name, V.TBT))
            print("%s: %d lines, %d VGPRs" % (V.name, len(lines), V.NVGPR))
        body = " else ".join("if constexpr (VAR == %d) %s_STMT;" % (i, n) for i, n in enumerate(names))
        f.write("#define DRING256_STMT(VAR) %s\n" % body)
        f.write("#define DRING256_NV %d\n" % len(names))
        f.write("#define DRING256_CASES(X) %s\n" % " ".join("X(%d)" % i for i in range(len(names))))
    print("wrote", out)


if __name__ == "__main__":
    main()
