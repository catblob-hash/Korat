#!/usr/bin/env python3
"""Hand-allocated chunk loop of the gated delta rule (hybrid.hip k_delta_chunka): writes gdn_chunk.inc.

k_delta_chunka runs, per value head, the sequential part of k_delta_chunkx<32768 | 16384> (the chunk loop after the
chunk-parallel pre-pass k_delta_chunkx<65536>) as two inline-asm programs, one for waves 0-3 (state rows 0-63: U,
v_new and o) and one for waves 4-7 (rows 64-127: W). Every fp32 operation is the reference's, with the same operands
in the same order per value (only commutative operand swaps: a * b, a + b, fma(a, b, c) = fma(b, a, c)), so the bits
are those of k_delta_chunkx / k_delta_chunk<16>.

What the hand allocation buys (gfx1201, probes exp/gdn/asm/gen_pprobe.py):
- VGPR banks (register number mod 4): every v_fmac_f32_dpp of the products and the state update reads its three
  sources from three different banks. The state rows S[d] sit in banks 1-3 by class d % 4 (the word of the quad-
  replicated operand that multiplies them), the accumulators in bank 0, word 0 of each product operand is copied to a
  bank-3 register (1 v_mov per 16 fmas), the state update's multiplier is computed twice (banks 0 and 3). Probe: 1.36
  cycles per fma (2 waves per SIMD, loads included) where one conflict in four costs 1.59 and the compiled loop ~2.
- Gates as SGPRs (s_load from the pre-pass record): scalar multipliers without LDS loads or DPP.
- U and the operand rows stay where the reference keeps them (LDS), with the same layout.

Products and hand-over: the products of the 16 tokens run without barriers (v_new_i = u_i - w_i.S has no dependency
between tokens; only o is triangular in v_new). Each program's half sums go to LDS once per group, one exchange
barrier follows, then both programs compute all 16 v_new (the same operations, so the same bits) into registers:
waves 4-7 go straight on to the state update while waves 0-3 finish o on the same SIMDs.

Barriers per chunk (both programs): top, after the stage, after U / W, the exchange: 4.
"""
import os
import sys

C, DK, DV, DH = 16, 128, 128, 64
RS, R8 = 528, 80
KS = 0
QS = KS + C * RS
WL = QS + C * RS
US = WL + C * 512
TC = US + 128 * R8
PR = TC + C * R8
XG0 = PR + C * R8      # half sums of the products, [group][column] 16 B (conflict-free b128): w.S of rows 0-63
XG1W = XG0 + 128 * 64  # w.S of rows 64-127 (waves 4-7)
XG1Q = XG1W + 128 * 64 # q.S of rows 64-127 (waves 4-7)
LDS_BYTES = XG1Q + 128 * 64
assert LDS_BYTES <= 65536 and XG0 % 16 == 0
PRE_F = 576            # floats per pre-pass record: T by column [l][i], P by row [i][l], G, beta, e^G, e^(GL - G)
PRE_BETA, PRE_EG, PRE_D = 528, 544, 560

# ---------------- registers ----------------
SG_KQ, SG_V, SG_O, SG_PRE = 40, 42, 44, 46      # 64-bit pointers of the current chunk
SG_BETA, SG_EG, SG_D = 48, 64, 80               # 16 gate values each (s_load_b512 targets, 16-aligned)
SG_EL, SG_CNT, SG_IT = 96, 97, 98
SG_T0, SG_T1 = 100, 101                         # temporaries / a 64-bit pointer (even pair)
SG_ON = 102                                     # 64-bit temporary pair (s102:s103): the next chunk's k / q rows
SG_X = 104                                      # 64-bit temporary pair (s104:s105)
SGPRS = list(range(40, 106))


def s_alloc():
    """S[d] (d = 0..63, local state row): banks 1-3 by d % 4 (see module doc), registers 160..255"""
    allowed = {0: (1, 2), 1: (2, 3), 2: (1, 3), 3: (1, 2)}
    free = {b: [r for r in range(160, 256) if r % 4 == b] for b in (1, 2, 3)}
    out = []
    for d in range(DH):
        b = max(allowed[d % 4], key=lambda bb: len(free[bb]))
        out.append(free[b].pop(0))
    rest = sorted([r for r in range(160, 256) if r % 4 == 0] + [r for b in (1, 2, 3) for r in free[b]])
    return out, rest


S, REST = s_alloc()
assert len(set(S)) == 64
# phase 3: acc[i] = v(1 + i) (bank (i + 1) % 4); X16 copies: bank 3 (words 0, 1 of T) / bank 1 (words 2, 3)
ACC = [1 + i for i in range(C)]
X3 = [99 + 4 * l for l in range(C)]
X1 = [97 + 4 * l for l in range(C)]
# operand sets (eight float4: W rows x = 0..3, q rows x = 0..3; phase 3: T columns; phase 5: k rows b = 0..3)
SETA = [32 + 4 * k for k in range(8)]
SETB = [64 + 4 * k for k in range(8)]
CP = [99, 103, 107, 111, 115, 119, 123, 127]    # bank 3: word-0 copies of the current set (products)
PW = [96, 100, 104, 108]                        # bank 0 accumulators
PQ = [112, 116, 120, 124]
# prefetched rows of the next chunk (live from the state update to the stage)
R16 = [1 + l for l in range(C)]                 # k (waves 4-7) / q (waves 0-3) rows by channel jl
V16 = [80 + l for l in range(C)]                # v rows by column jl (waves 0-3)
PV4 = 48                                        # 16 bytes of the record's T / P (waves 0-3): v48..v51
# products: per-group sums out of the bank-0 accumulators
SQR = list(range(1, 17))                        # waves 0-3: own q.S of the 16 tokens (v_movreld, m0 = 4 group)
XTW, XTQ = 20, 24                               # b128 store staging of a group's w.S / q.S sums
# hand-over (after the products' one exchange barrier)
XA = [32 + i for i in range(C)]                 # w.S rows 0-63 (XG0)
XB = [48 + i for i in range(C)]                 # w.S rows 64-127 (XG1W)
XU = [64 + i for i in range(C)]                 # U (US)
XP1 = [80 + i for i in range(C)]                # waves 0-3: q.S rows 64-127 (XG1Q)
VNR = [105 + i for i in range(C)]               # v_new of the 16 tokens (both programs; the state update v_movrels them)
OR = [17 + i for i in range(15)] + [121]        # waves 0-3: o of the 16 tokens
PRW = [32 + 4 * i for i in range(C)]            # waves 0-3: P rows (quad-replicated b128), after XA..XP1 are dead
# state update
V0 = [96, 100]                                  # multiplier, bank 0 (tokens l, l + 1)
V3 = [99, 103]                                  # multiplier, bank 3
VT = [97, 98]                                   # v_new of tokens l, l + 1 (v_movrels from VNR)
assert not set(VNR) & set(V0 + V3 + VT + OR + CP[:0])
# address registers (from the bank-0 slots and spares of the state range)
ADDR_NAMES = ["AGkq", "AGvo", "AGst", "ALrow", "ALpv", "ALtc", "ALw", "ALus", "ALopw", "ALopq", "ALpt", "ALu2",
              "ALpr", "ALpt2", "ALk", "ALvn", "VT1", "VT2"]
A = dict(zip(ADDR_NAMES, REST[:len(ADDR_NAMES)]))
assert len(REST) >= len(ADDR_NAMES)


def V(r): return "v%d" % r
def V4(r): return "v[%d:%d]" % (r, r + 3)
def SP(r): return "s[%d:%d]" % (r, r + 1)


def dpp(e): return "quad_perm:[%d,%d,%d,%d] row_mask:0xf bank_mask:0xf" % (e, e, e, e)


PROF_ACC = REST[len(ADDR_NAMES):len(ADDR_NAMES) + 8]   # profile build: shader cycles per phase (harness slots 0-7)
PROF_TP, PROF_D = REST[len(ADDR_NAMES) + 8], REST[len(ADDR_NAMES) + 9]
WARM = False      # L2 warm-up two chunks ahead: measured neutral-to-worse (0.709 -> 0.716 of default at M 2048)
PPRIO = False     # products: s_setprio alternating per two bursts between the SIMD's two waves (waves 0-3 are older and
                  # favoured, finish ~2400 cycles early and idle at the exchange): measured neutral (11289 vs 11280
                  # cycles per chunk) -- the products are SIMD-bound either way
SETPRIO = False   # state update: alternate s_setprio of the SIMD's two waves per token: measured neutral (the
                  # state update is SIMD-throughput bound, ~1.4 cycles / fmac for the pair)
VDUMMY = REST[-1]                               # target of the L2 warm-up loads (never read)
assert VDUMMY not in PROF_ACC + [PROF_TP, PROF_D] + list(A.values())
PK_TOP, PK_STAGE, PK_UW, PK_PROD, PK_STATE = 7, 0, 3, 4, 6


class Prog:
    def __init__(self, g, kd, vd, prof=False):
        self.prof = prof
        self.g, self.L = g, []
        self.KDB, self.VDB = kd * 4, vd * 4
        self.NV = vd // DV
        self.lab = lambda s: "L_%s_%%=" % s

    def a(self, s): self.L.append(s)

    def tick(self, k):
        """profile build: cycles since the previous tick into accumulator k (SHADER_CYCLES_LO; deltas masked to 20 bits)"""
        if not self.prof:
            return
        a = self.a
        a("s_getreg_b32 s99, hwreg(HW_REG_SHADER_CYCLES_LO)")
        a("v_sub_nc_u32 %s, s99, %s" % (V(PROF_D), V(PROF_TP)))
        a("v_and_b32 %s, 0xfffff, %s" % (V(PROF_D), V(PROF_D)))
        a("v_add_nc_u32 %s, %s, %s" % (V(PROF_ACC[k]), V(PROF_ACC[k]), V(PROF_D)))
        a("v_mov_b32 %s, s99" % V(PROF_TP))

    def barrier(self):
        self.a("s_wait_dscnt 0x0")
        self.a("s_barrier_signal -1")
        self.a("s_barrier_wait -1")

    # ---- prologue: addresses, state, chunk 0's rows / record / gates
    def prologue(self):
        a, g = self.a, self.g
        # v0 = t; jl = t & 127, q16 = (t & 3) * 16
        a("v_and_b32 %s, 0x7f, v0" % V(A["VT1"]))                      # jl
        a("v_lshlrev_b32 %s, 2, %s" % (V(A["VT2"]), V(A["VT1"])))       # 4 jl
        a("v_add_nc_u32 %s, %%[khoff], %s" % (V(A["AGkq"]), V(A["VT2"])))
        a("v_add_nc_u32 %s, %%[hoff], %s" % (V(A["AGvo"]), V(A["VT2"])))
        a("v_add_nc_u32 %s, %%[stoff], %s" % (V(A["AGst"]), V(A["VT2"])))
        a("v_add_nc_u32 %s, %d, %s" % (V(A["ALrow"]), KS if g else QS, V(A["VT2"])))
        a("v_add_nc_u32 %s, %d, %s" % (V(A["ALw"]), WL, V(A["VT2"])))
        a("v_lshlrev_b32 %s, 4, %s" % (V(A["ALpt"]), V(A["VT1"])))      # 16 jl
        a("v_add_nc_u32 %s, %d, %s" % (V(A["ALpt"]), XG0, V(A["ALpt"])))  # exchange stores (advances per group)
        a("v_mul_u32_u24 %s, %d, %s" % (V(A["ALus"]), R8, V(A["VT1"])))  # jl * 80
        a("v_add_nc_u32 %s, %d, %s" % (V(A["ALus"]), US, V(A["ALus"])))
        a("v_mov_b32 %s, %s" % (V(A["ALu2"]), V(A["ALpt"])))             # exchange loads (fixed)
        a("v_and_b32 %s, 3, v0" % V(A["VT2"]))
        a("v_lshlrev_b32 %s, 4, %s" % (V(A["VT2"]), V(A["VT2"])))       # q16
        a("v_add_nc_u32 %s, %d, %s" % (V(A["ALtc"]), TC, V(A["VT2"])))
        a("v_add_nc_u32 %s, %d, %s" % (V(A["ALopw"]), WL + g * 256, V(A["VT2"])))
        a("v_add_nc_u32 %s, %d, %s" % (V(A["ALopq"]), QS + g * 256, V(A["VT2"])))
        a("v_add_nc_u32 %s, %d, %s" % (V(A["ALpr"]), PR, V(A["VT2"])))
        a("v_add_nc_u32 %s, %d, %s" % (V(A["ALk"]), KS + g * 256, V(A["VT2"])))
        a("v_mov_b32 %s, %d" % (V(A["ALpt2"]), PR))
        if g == 0:   # record piece t (t < 128): TC + (t >> 2) * 80 + 16 (t & 3) (PR = TC + 16 * 80: P rows follow)
            assert PR == TC + C * R8
            a("v_lshrrev_b32 %s, 2, v0" % V(A["VT1"]))
            a("v_mul_u32_u24 %s, %d, %s" % (V(A["ALpv"]), R8, V(A["VT1"])))
            a("v_add_nc_u32 %s, %s, %s" % (V(A["ALpv"]), V(A["ALpv"]), V(A["VT2"])))
            a("v_add_nc_u32 %s, %d, %s" % (V(A["ALpv"]), TC, V(A["ALpv"])))
            a("v_lshlrev_b32 %s, 4, v0" % V(A["VT1"]))                    # 16 t: global offset of the record piece
        a("s_mov_b64 %s, %%[pkq]" % SP(SG_KQ))
        a("s_mov_b64 %s, %%[pv]" % SP(SG_V))
        a("s_mov_b64 %s, %%[po]" % SP(SG_O))
        a("s_mov_b64 %s, %%[ppre]" % SP(SG_PRE))
        a("s_mov_b32 s%d, %%[nch]" % SG_CNT)
        if self.prof:
            for r in PROF_ACC:
                a("v_mov_b32 %s, 0" % V(r))
            a("s_getreg_b32 s99, hwreg(HW_REG_SHADER_CYCLES_LO)")
            a("v_mov_b32 %s, s99" % V(PROF_TP))
        for d in range(DH):
            a("global_load_b32 %s, %s, %%[pst] offset:%d" % (V(S[d]), V(A["AGst"]), d * DV * 4))
        self.request(SG_KQ, SG_V, SG_PRE)
        if WARM:
            self.ahead(1)
            self.warm(SG_ON, SG_X, SG_T0)
        a("s_load_b512 s[%d:%d], %s, %d" % (SG_BETA, SG_BETA + 15, SP(SG_PRE), PRE_BETA * 4))
        a("s_load_b512 s[%d:%d], %s, %d" % (SG_EG, SG_EG + 15, SP(SG_PRE), PRE_EG * 4))

    # L2 warm-up of a later chunk's rows: one 128-byte line per row and wave (the lanes' 4-byte words), loads into a
    # register nobody reads; they are the last loads issued, so the chunk top waits for loadcnt <= nwarm
    def warm(self, skq, sv, spre):
        a, g = self.a, self.g
        if not WARM:
            return
        for l in range(C):
            a("global_load_b32 %s, %s, %s offset:%d" % (V(VDUMMY), V(A["AGkq"]), SP(skq), l * self.KDB))
        if g == 0:
            for l in range(C):
                a("global_load_b32 %s, %s, %s offset:%d" % (V(VDUMMY), V(A["AGvo"]), SP(sv), l * self.VDB))
            a("global_load_b32 %s, %s, %s" % (V(VDUMMY), V(A["VT1"]), SP(spre)))

    def nwarm(self):
        return C + (C + 1 if self.g == 0 else 0) if WARM else 0

    # pointers of chunk (current + k) into s[ON] (k / q), s[X] (v), s[T0:T1] (record), clamped to the last chunk
    def ahead(self, k):
        a = self.a
        for (dst, src, stride) in ((SG_ON, SG_KQ, C * self.KDB), (SG_X, SG_V, C * self.VDB), (SG_T0, SG_PRE, self.NV * PRE_F * 4)):
            a("s_mov_b64 %s, %s" % (SP(dst), SP(src)))
            for j in range(1, k + 1):   # + stride while chunk (current + j) exists (s[CNT] = chunks left incl. current)
                a("s_cmp_gt_u32 s%d, %d" % (SG_CNT, j))
                a("s_cselect_b32 s%d, %d, 0" % (SG_IT, stride))
                a("s_add_u32 s%d, s%d, s%d" % (dst, dst, SG_IT))
                a("s_addc_u32 s%d, s%d, 0" % (dst + 1, dst + 1))

    # rows (and v rows, record piece) of the chunk whose pointers are in s[kq], s[v], s[pre]
    def request(self, skq, sv, spre):
        a, g = self.a, self.g
        for l in range(C):
            a("global_load_b32 %s, %s, %s offset:%d" % (V(R16[l]), V(A["AGkq"]), SP(skq), l * self.KDB))
        if g == 0:
            for l in range(C):
                a("global_load_b32 %s, %s, %s offset:%d" % (V(V16[l]), V(A["AGvo"]), SP(sv), l * self.VDB))
            a("global_load_b128 %s, %s, %s" % (V4(PV4), V(A["VT1"]), SP(spre)))

    # ---- one chunk
    def chunk(self):
        a, g, lab = self.a, self.g, self.lab
        a(lab("chunk") + ":")
        a("s_wait_loadcnt 0x%x" % self.nwarm())                         # this chunk's rows (not the warm-up behind them)
        self.barrier()                                                   # top: the previous state update is done
        self.tick(PK_TOP)
        # stage: rows to LDS (row-major), the record's T / P to TC / PR
        for l in range(C):
            a("ds_store_b32 %s, %s offset:%d" % (V(A["ALrow"]), V(R16[l]), l * RS))
        if g == 0:
            a("ds_store_b128 %s, %s" % (V(A["ALpv"]), V4(PV4)))
        a("s_wait_kmcnt 0x0")                                            # beta, e^G of this chunk
        self.barrier()
        self.tick(PK_STAGE)
        # x_l: W (waves 4-7): (k_l e^G_l) beta_l;  U (waves 0-3): v_l beta_l; two copies (banks 3 and 1)
        for l in range(C):
            if g:
                a("v_mul_f32 %s, s%d, %s" % (V(R16[l]), SG_EG + l, V(R16[l])))
                src = R16[l]
            else:
                src = V16[l]
            a("v_mul_f32 %s, s%d, %s" % (V(X3[l]), SG_BETA + l, V(src)))
            a("v_mul_f32 %s, s%d, %s" % (V(X1[l]), SG_BETA + l, V(src)))
        a("s_load_b512 s[%d:%d], %s, %d" % (SG_D, SG_D + 15, SP(SG_PRE), PRE_D * 4))   # e^(GL - G) of this chunk
        # U / W: acc_i = sum_{l <= i} T[i][l] x_l from -0, l ascending
        for l in range(C):
            st = SETA[l] if l < 8 else SETB[l - 8]
            a("ds_load_b128 %s, %s offset:%d" % (V4(st), V(A["ALtc"]), l * R8))
        for i in range(C):
            a("v_mov_b32 %s, 0x80000000" % V(ACC[i]))
        for l in range(C):
            if l == 0:
                a("s_wait_dscnt 0x8")
            if l == 8:
                a("s_wait_dscnt 0x0")
            st = SETA[l] if l < 8 else SETB[l - 8]
            for i in range(l, C):
                c, e = i & 3, i >> 2
                x = X3[l] if c < 2 else X1[l]
                a("v_fmac_f32_dpp %s, %s, %s %s" % (V(ACC[i]), V(st + c), V(x), dpp(e)))
        if g:
            for i in range(C):
                a("ds_store_b32 %s, %s offset:%d" % (V(A["ALw"]), V(ACC[i]), i * 512))
        else:
            for b in range(4):
                a("ds_store_b128 %s, %s offset:%d" % (V(A["ALus"]), V4(ACC[4 * b]), 16 * b))
        self.barrier()
        self.tick(PK_UW)
        self.products()
        self.tick(PK_PROD)
        self.state_update()
        self.tick(PK_STATE)
        # next chunk
        a("s_add_u32 s%d, s%d, %d" % (SG_KQ, SG_KQ, C * self.KDB))
        a("s_addc_u32 s%d, s%d, 0" % (SG_KQ + 1, SG_KQ + 1))
        a("s_add_u32 s%d, s%d, %d" % (SG_V, SG_V, C * self.VDB))
        a("s_addc_u32 s%d, s%d, 0" % (SG_V + 1, SG_V + 1))
        a("s_add_u32 s%d, s%d, %d" % (SG_O, SG_O, C * self.VDB))
        a("s_addc_u32 s%d, s%d, 0" % (SG_O + 1, SG_O + 1))
        a("s_add_u32 s%d, s%d, %d" % (SG_PRE, SG_PRE, self.NV * PRE_F * 4))
        a("s_addc_u32 s%d, s%d, 0" % (SG_PRE + 1, SG_PRE + 1))
        a("s_sub_u32 s%d, s%d, 1" % (SG_CNT, SG_CNT))
        a("s_cmp_lg_u32 s%d, 0" % SG_CNT)
        a("s_cbranch_scc1 " + lab("chunk"))

    def burst(self, st, nxt_group, b):
        a = self.a
        go_w = 2048 if nxt_group else 0
        go_q = 4 * RS if nxt_group else 0
        for x in range(4):
            a("ds_load_b128 %s, %s offset:%d" % (V4(st[x]), V(A["ALopw"]), go_w + x * 512 + 64 * b))
        for x in range(4):
            a("ds_load_b128 %s, %s offset:%d" % (V4(st[4 + x]), V(A["ALopq"]), go_q + x * RS + 64 * b))

    def products(self):
        """w.S and q.S of the 16 tokens over this program's 64 state rows, four groups of four tokens, no barriers:
        each group's sums leave the bank-0 accumulators for LDS (XG*) or, for q.S of waves 0-3, v_movreld into SQR."""
        a, g, lab = self.a, self.g, self.lab
        self.burst(SETA, False, 0)
        a("s_mov_b32 s%d, 0" % SG_IT)
        a(lab("grp") + ":")
        for x in range(4):
            a("v_mov_b32 %s, 0x80000000" % V(PW[x]))
            a("v_mov_b32 %s, 0x80000000" % V(PQ[x]))
        for b in range(4):
            cur, nxt = (SETA, SETB) if b % 2 == 0 else (SETB, SETA)
            if PPRIO and b % 2 == 0:
                a("s_setprio %d" % (1 if (b < 2) == (g == 0) else 0))
            if b < 3:
                self.burst(nxt, False, b + 1)
            else:
                self.burst(nxt, True, 0)       # the next group's first rows (the last group: unused)
            a("s_wait_dscnt 0x8")
            for k in range(8):
                a("v_mov_b32 %s, %s" % (V(CP[k]), V(cur[k])))
            for s in range(16):
                c, e = s & 3, s >> 2
                for x in range(4):
                    a("v_fmac_f32_dpp %s, %s, %s %s" % (V(PW[x]), V(CP[x] if c == 0 else cur[x] + c), V(S[16 * b + s]), dpp(e)))
                    a("v_fmac_f32_dpp %s, %s, %s %s" % (V(PQ[x]), V(CP[4 + x] if c == 0 else cur[4 + x] + c), V(S[16 * b + s]), dpp(e)))
        self.tick(1)                    # profile: product bursts ("dots" column)
        for x in range(4):
            a("v_mov_b32 v%d, %s" % (XTW + x, V(PW[x])))
        if g:
            for x in range(4):
                a("v_mov_b32 v%d, %s" % (XTQ + x, V(PQ[x])))
            a("ds_store_b128 %s, v[%d:%d] offset:%d" % (V(A["ALpt"]), XTW, XTW + 3, XG1W - XG0))
            a("ds_store_b128 %s, v[%d:%d] offset:%d" % (V(A["ALpt"]), XTQ, XTQ + 3, XG1Q - XG0))
        else:
            a("ds_store_b128 %s, v[%d:%d]" % (V(A["ALpt"]), XTW, XTW + 3))
            a("s_lshl_b32 m0, s%d, 2" % SG_IT)
            a("s_nop 0")
            for x in range(4):
                a("v_movreld_b32 %s, %s" % (V(SQR[x]), V(PQ[x])))              # SQR[4 group + x]
        a("v_add_nc_u32 %s, 2048, %s" % (V(A["ALpt"]), V(A["ALpt"])))
        a("v_add_nc_u32 %s, 2048, %s" % (V(A["ALopw"]), V(A["ALopw"])))
        a("v_add_nc_u32 %s, %d, %s" % (V(A["ALopq"]), 4 * RS, V(A["ALopq"])))
        a("s_add_u32 s%d, s%d, 1" % (SG_IT, SG_IT))
        a("s_cmp_lg_u32 s%d, 4" % SG_IT)
        a("s_cbranch_scc1 " + lab("grp"))
        a("v_add_nc_u32 %s, %d, %s" % (V(A["ALopw"]), -4 * 2048, V(A["ALopw"])))
        a("v_add_nc_u32 %s, %d, %s" % (V(A["ALopq"]), -4 * 4 * RS, V(A["ALopq"])))
        a("v_add_nc_u32 %s, %d, %s" % (V(A["ALpt"]), -4 * 2048, V(A["ALpt"])))
        if PPRIO:
            a("s_setprio 0")
        a("s_mov_b32 s%d, s%d" % (SG_EL, SG_EG + C - 1))                  # e^GL of this chunk
        if g == 0:   # waves 0-3 arrive first: the decay and their own operands while waves 4-7 finish
            self.decay()
            self.ho_loads(own=True)
        self.barrier()                  # the one exchange: every half sum of the chunk is in LDS
        self.tick(2)
        self.handover()
        self.tick(5)                    # profile: hand-over ("final" column)
        # beta / e^G of the next chunk (the hand-over has used e^G); the D load of this chunk
        a("s_wait_kmcnt 0x0")
        a("s_cmp_gt_u32 s%d, 1" % SG_CNT)
        a("s_cselect_b32 s%d, %d, 0" % (SG_T0, self.NV * PRE_F * 4))
        a("s_add_u32 s%d, s%d, s%d" % (SG_T0, SG_PRE, SG_T0))
        a("s_addc_u32 s%d, s%d, 0" % (SG_T1, SG_PRE + 1))
        a("s_load_b512 s[%d:%d], s[%d:%d], %d" % (SG_BETA, SG_BETA + 15, SG_T0, SG_T1, PRE_BETA * 4))
        a("s_load_b512 s[%d:%d], s[%d:%d], %d" % (SG_EG, SG_EG + 15, SG_T0, SG_T1, PRE_EG * 4))
        self.tick(4)

    def handover(self):
        """v_new_i = u_i - (w_i.S[0:64] + w_i.S[64:128]) for the 16 tokens, both programs (same operands and order, so
        the same bits), into VNR. Waves 0-3 then o_i = e^G_i (q_i.S[64:128] + q_i.S[0:64]) + sum_{l <= i} P[i][l]
        v_new_l (l ascending per token, as the reference) and store it; waves 4-7 go on to the state update."""
        a, g = self.a, self.g
        if g == 0:
            self.ho_loads(own=False)
        else:   # all three after the barrier; the decay covers their latency
            self.ho_loads(own=True)
            self.ho_loads(own=False)
            self.decay()
        a("s_wait_dscnt 0x0")
        for i in range(C):
            a("v_add_f32 %s, %s, %s" % (V(VNR[i]), V(XA[i]), V(XB[i])))         # pw + p0
            a("v_sub_f32 %s, %s, %s" % (V(VNR[i]), V(XU[i]), V(VNR[i])))        # u - (pw + p0)
        if g:
            return
        for i in range(C):
            a("v_add_f32 %s, %s, %s" % (V(OR[i]), V(XP1[i]), V(SQR[i])))        # p1 + pq
            a("v_mul_f32 %s, s%d, %s" % (V(OR[i]), SG_EG + i, V(OR[i])))        # e^G_i (...)
        for i in range(C):
            a("ds_load_b128 %s, %s offset:%d" % (V4(PRW[i]), V(A["ALpr"]), i * R8))
        # token i needs rows i' >= l at step l: before step l every row is needed, so wait for all at l = 0
        a("s_wait_dscnt 0x0")
        for l in range(C):
            for i in range(l, C):
                a("v_fmac_f32_dpp %s, %s, %s %s" % (V(OR[i]), V(PRW[i] + (l & 3)), V(VNR[l]), dpp(l >> 2)))
        for i in range(C):
            a("global_store_b32 %s, %s, %s offset:%d" % (V(A["AGvo"]), V(OR[i]), SP(SG_O), i * self.VDB))

    def decay(self):
        for d in range(DH):
            self.a("v_mul_f32 %s, s%d, %s" % (V(S[d]), SG_EL, V(S[d])))

    def ho_loads(self, own):
        """hand-over operands; own = those this program can read before the exchange barrier: U and its own w.S
        (waves 0-3: XG0) / w.S of rows 64-127 (waves 4-7: XG1W); else the other program's (and, waves 0-3, q.S)"""
        a, g = self.a, self.g
        for k in range(4):
            if own:
                a("ds_load_b128 %s, %s offset:%d" % (V4(XU[4 * k]), V(A["ALus"]), 16 * k))
            if own == (g == 0):
                a("ds_load_b128 %s, %s offset:%d" % (V4(XA[4 * k]), V(A["ALu2"]), 2048 * k))
            else:
                a("ds_load_b128 %s, %s offset:%d" % (V4(XB[4 * k]), V(A["ALu2"]), XG1W - XG0 + 2048 * k))
            if not own and g == 0:
                a("ds_load_b128 %s, %s offset:%d" % (V4(XP1[4 * k]), V(A["ALu2"]), XG1Q - XG0 + 2048 * k))

    def state_update(self):
        a, g, lab = self.a, self.g, self.lab
        # the next chunk's rows (last chunk: its own again, unused)
        self.ahead(1)
        self.request(SG_ON, SG_X, SG_T0)
        if WARM:
            self.ahead(2)
            self.warm(SG_ON, SG_X, SG_T0)
        # tokens l, l + 1 per iteration: k_l rows (4 x b128, quad-replicated) from LDS, v_new from VNR (v_movrels)
        for b in range(4):
            a("ds_load_b128 %s, %s offset:%d" % (V4(SETA[b]), V(A["ALk"]), 64 * b))
        a("s_mov_b32 m0, 0")
        a("s_mov_b32 s%d, 0" % SG_IT)
        a(lab("tok") + ":")
        a("s_nop 0")
        a("s_movrels_b32 s%d, s%d" % (SG_T0, SG_D))
        a("s_movrels_b32 s%d, s%d" % (SG_T1, SG_D + 1))
        a("v_movrels_b32 %s, %s" % (V(VT[0]), V(VNR[0])))
        a("v_movrels_b32 %s, %s" % (V(VT[1]), V(VNR[1])))
        for half in range(2):
            cur, nxt = (SETA, SETB) if half == 0 else (SETB, SETA)
            if SETPRIO:
                a("s_setprio %d" % (1 if half == g else 0))
            off = RS if half == 0 else 2 * RS
            for b in range(4):
                a("ds_load_b128 %s, %s offset:%d" % (V4(nxt[b]), V(A["ALk"]), off + 64 * b))
            a("s_wait_dscnt 0x4")
            sd = SG_T0 + half
            a("v_mul_f32 %s, s%d, %s" % (V(V0[half]), sd, V(VT[half])))
            a("v_mul_f32 %s, s%d, %s" % (V(V3[half]), sd, V(VT[half])))
            for b in range(4):
                for s in range(16):
                    c, e = s & 3, s >> 2
                    a("v_fmac_f32_dpp %s, %s, %s %s" % (V(S[16 * b + s]), V(cur[b] + c), V(V3[half] if c == 0 else V0[half]), dpp(e)))
        a("v_add_nc_u32 %s, %d, %s" % (V(A["ALk"]), 2 * RS, V(A["ALk"])))
        a("s_add_u32 m0, m0, 2")
        a("s_add_u32 s%d, s%d, 2" % (SG_IT, SG_IT))
        a("s_cmp_lg_u32 s%d, %d" % (SG_IT, C))
        a("s_cbranch_scc1 " + lab("tok"))
        if SETPRIO:
            a("s_setprio 0")
        a("s_wait_dscnt 0x0")          # the loop's last (unused) row loads
        a("v_add_nc_u32 %s, %d, %s" % (V(A["ALk"]), -C * RS, V(A["ALk"])))

    def epilogue(self):
        self.a("s_wait_loadcnt 0x0")   # the last (unused) request and warm-up must land before the compiler owns the VGPRs
        for d in range(DH):
            self.a("global_store_b32 %s, %s, %%[pst] offset:%d" % (V(A["AGst"]), V(S[d]), d * DV * 4))
        if self.prof:   # the wave's eight accumulators (every lane the same) to %[pprof] (harness: qk scratch, h * 64 + w * 8)
            self.a("v_mov_b32 %s, 0" % V(PROF_D))
            for k, r in enumerate(PROF_ACC):
                self.a("global_store_b32 %s, %s, %%[pprof] offset:%d" % (V(PROF_D), V(r), 4 * k))

    def build(self):
        self.prologue()
        self.chunk()
        self.epilogue()
        return self.L


VARIANTS = [(2048, 4096), (2048, 6144)]   # (nk * dk, nv * dv), dk = dv = 128: Qwen3.5-9B / 35B-A3B and Qwen4-35B-A3B (16 key, 32 value heads); Qwen3.5 / 3.6 / 3.8-27B (16, 48)


def main():
    out = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(os.path.abspath(__file__)), "gdn_chunk.inc")
    used_v = set(range(1, 256))
    with open(out, "w") as f:
        f.write("// generated by gen_gdn_chunk.py: do not edit\n")
        f.write("#define GDN_ASM_LDS_BYTES %d\n" % LDS_BYTES)
        for kd, vd in VARIANTS:
            for g, prof in ((0, False), (1, False), (0, True), (1, True)):
                L = Prog(g, kd, vd, prof).build()
                f.write("// waves %s, nk*dk %d, nv*dv %d%s: %d lines\n" % ("0-3" if g == 0 else "4-7", kd, vd, " (profile)" if prof else "", len(L)))
                f.write("#define GDN_ASM_G%d%s_%d_%d \\\n" % (g, "P" if prof else "", kd, vd))
                f.write(" \\\n".join('  "%s\\n"' % l for l in L))
                f.write("\n")
        clob = ['"v%d"' % r for r in sorted(used_v)] + ['"s%d"' % r for r in SGPRS]
        f.write("#define GDN_ASM_CLOBBERS %s, \"m0\", \"scc\", \"memory\"\n" % ", ".join(clob))


if __name__ == "__main__":
    main()
