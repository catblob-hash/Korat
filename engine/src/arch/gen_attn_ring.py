#!/usr/bin/env python3
"""Generates llm_attn_ring.inc: the tile loop of k_attn_ring (llm_attn.hip; LLM prefill attention, head dim 256,
fragment-tiled paged K / V, llm_kernels.h) as one inline-asm block with every register assigned by hand.

  python3 gen_attn_ring.py [OUT=llm_attn_ring.inc]

Lab, variants, ablations and measurements: kforge exp/attn2 (gen_pa5.py, pa5.hip), ledger
2026-12-10-llm-prefill-attn-asm-ring. Emitted: RING_ASM_R<R>_B<B> for VARIANTS below, and RING_CLOBBERS.

Register map (VGPRs, wave32, 256 per wave):
  v0-63     Q^T fragments (WMMA B operand), chunk c in v[4c:4c+3]                     (asm input)
  v64-191   O^T accumulators, chunk c in v[64+8c:64+8c+7]                            (asm in/out)
  v192-223  operand ring, slot r in v[192+4r:192+4r+3]
  v224-239  S^T accumulators, key half kt in v[224+8kt:+7]; P^T (bf16) in place in v[224+8kt:+3]
            (R 10: ring v192-231, S^T / P^T v232-247; the tile body is unrolled 5 times, see gen)
  v248      lane * 16 (byte offset of the lane in a fragment)                       (input)
  v249/250  running max / running sum                                                (in/out)
  v251      qpos - (lane / 16) * 8, or -2^30 for rows past the chunk (mask base)     (input)
  v252-255  softmax temporaries
SGPRs s80-s103 (clobbered): s[80:83] K tile descriptor, s[84:87] V tile descriptor, s[88:91] next tile's K
descriptor, s92 / s93 / s94 K / V / next K half offset, s95 tile, s96 next tile, s97 next page, s[98:99] temp,
s100 permlanex16 select, s101 logit multiplier m1, s102 first key of the tile, s103 temp mask.

Stream per 32-key tile: positions 0..31 K fragments (QK order: chunk p / 2, key half p % 2), 32..63 V^T fragments
(PV order: chunk f % 16, key half f / 16); position p + R is loaded into the slot position p was read from, right
after its WMMA; positions past the tile load the next tile's first K fragments (the last tile reloads its own), so
"s_wait_loadcnt R - 1" before every WMMA is exact. The softmax replays pre3's instructions (same bits).
Hazards handled by hand (the block is opaque to the compiler's hazard recognizer): VALU -> VCC -> VALU / SALU read
(s_wait_alu va_vcc), VALU -> SGPR -> VALU read (va_sdst), SALU -> SGPR -> VALU read (sa_sdst), VMEM descriptor reads
before the descriptors are rewritten (vm_vsrc).
"""
import os
import sys

R = 8            # ring depth (set per variant by set_ring)
NF = 32          # fragments per tile of K (and of V)
TB = 16384       # bytes per tile of one kv head (K or V)
RING, S = 192, 224
VO, MRUN, LRUN, JREL, MLOC, T1, T2, NEGMR = 248, 249, 250, 251, 252, 253, 254, 255

W_VCC = "s_wait_alu 0xfffd"    # va_vcc(0)
W_VSDST = "s_wait_alu 0xf1ff"  # va_sdst(0)
W_SSDST = "s_wait_alu 0xfffe"  # sa_sdst(0)
W_VMSRC = "s_wait_alu 0xffe3"  # vm_vsrc(0)


def ring(r):
    return "v[%d:%d]" % (RING + 4 * r, RING + 4 * r + 3)


def q(c):
    return "v[%d:%d]" % (4 * c, 4 * c + 3)


def o(c):
    return "v[%d:%d]" % (64 + 8 * c, 64 + 8 * c + 7)


def sacc(kt):
    return "v[%d:%d]" % (S + 8 * kt, S + 8 * kt + 7)


def pfrag(kt):
    return "v[%d:%d]" % (S + 8 * kt, S + 8 * kt + 3)


def sv(kt, i):
    return "v%d" % (S + 8 * kt + i)


def kimm(f):  # K fragment f in QK order: chunk f // 2, key half f % 2; tiled offset (kt * 16 + c) * 512
    c, kt = f // 2, f % 2
    return (kt * 16 + c) * 512


def vimm(f):  # V^T fragment f in PV order: chunk f % 16, key half f // 16
    c, kt = f % 16, f // 16
    return (kt * 16 + c) * 512


def load(slot, p):
    if p < NF:
        return "buffer_load_b128 %s, v%d, s[80:83], s92 offen offset:%d" % (ring(slot), VO, kimm(p))
    if p < 2 * NF:
        return "buffer_load_b128 %s, v%d, s[84:87], s93 offen offset:%d" % (ring(slot), VO, vimm(p - NF))
    return "buffer_load_b128 %s, v%d, s[88:91], s94 offen offset:%d" % (ring(slot), VO, kimm(p - 2 * NF))


def page(dst, pool):  # s[dst:dst+1] = descriptor base of page s97 (pool + page * pst), stride 0
    return ["s_mul_i32 s98, s97, %[pst]", "s_mul_hi_u32 s99, s97, %[pst]",
            "s_add_nc_u64 s[%d:%d], %%[%s], s[98:99]" % (dst, dst + 1, pool), "s_and_b32 s%d, s%d, 0xffff" % (dst + 1, dst + 1)]


def xhalf_max(m):  # m = max(m, m of lane ^ 16), canonicalised as the compiler does
    return ["v_mov_b32 v%d, v%d" % (T1, m), "v_permlanex16_b32 v%d, v%d, s100, 0xfedcba98" % (T1, T1),
            "v_max_num_f32 v%d, v%d, v%d" % (T1, T1, T1), "v_max_num_f32 v%d, v%d, v%d" % (m, m, T1)]


def max16(m):  # m = max of the 16 logits of the lane, in pre3's order
    regs = [sv(kt, i) for kt in range(2) for i in range(8)]
    out = ["v_max3_num_f32 v%d, %s, 0xff800000, %s" % (m, regs[0], regs[1])]
    for j in range(2, 16, 2):
        out.append("v_max3_num_f32 v%d, v%d, %s, %s" % (m, m, regs[j], regs[j + 1]))
    return out


def set_ring(r):
    """R = ring depth; S follows the ring (R 8: v224-239, R 10: v232-247); temporaries stay at v248-255."""
    global R, S
    R, S = r, RING + 4 * r
    assert S + 16 <= VO


def gen(B=1, RR=8):
    """One asm block. RR not dividing 64 unrolls U = lcm(64, RR) / 64 tile bodies so that every stream position keeps
    its slot ((64 u + p) % RR in body u); the loop exits after any body."""
    set_ring(RR)
    U = 1
    while (64 * U) % R:
        U += 1
    L = []
    a = L.append
    # ---- prologue: descriptors of tile 0, first R stream positions ----
    a(W_SSDST)
    for d in (80, 84, 88):
        a("s_mov_b32 s%d, 0x7fffffff" % (d + 2))
        a("s_mov_b32 s%d, 0x31004000" % (d + 3))
    a("s_mov_b32 s100, 0x76543210")
    a("s_mov_b32 s95, 0")
    a("s_mov_b32 s102, 0")
    a("s_mov_b32 s92, 0")
    a("s_mov_b32 s93, 0")
    a("s_load_b32 s97, %[pt], 0x0")
    a("s_wait_kmcnt 0")
    L.extend(page(80, "kp"))
    L.extend(page(84, "vp"))
    for p in range(R):
        a(load(p % R, p))
    for u in range(U):
        base = 64 * u  # stream offset of this body: slot of tile position p = (base + p) % R
        sl = lambda p: (base + p) % R
        a("L_tile%d_%%=:" % u)
        # ---- next tile: page table entry (consumed before the first next-tile load in PV) ----
        a("s_add_co_i32 s96, s95, 1")
        a("s_cmp_lt_i32 s96, %[ntw]")
        a("s_cselect_b32 s96, s96, s95")
        a("s_lshr_b32 s98, s96, 1")
        a("s_lshl_b32 s98, s98, 2")
        a("s_mov_b32 s99, 0")
        a("s_add_nc_u64 s[98:99], %[pt], s[98:99]")
        a("s_load_b32 s97, s[98:99], 0x0")
        a("s_and_b32 s94, s96, 1")
        a("s_lshl_b32 s94, s94, 14")
        # ---- S^T = K Q^T ----
        for i in range(NF):
            if i % B == 0:
                a("s_wait_loadcnt %d" % (R - B))
            a("v_wmma_f32_16x16x16_bf16 %s, %s, %s, %s" % (sacc(i % 2), ring(sl(i)), q(i // 2), "0" if i < 2 else sacc(i % 2)))
            if i % B == B - 1:
                for j in range(i - B + 1, i + 1):
                    a(load(sl(j), j + R))
            if i == 20:  # next tile's K descriptor (its page table entry has long arrived)
                a("s_wait_kmcnt 0")
                L.extend(page(88, "kp"))
        # ---- online softmax (pre3's instructions) ----
        a(W_SSDST)
        a("s_cmp_lt_i32 s95, %[tfull]")
        a("s_cbranch_scc0 L_mask%d_%%=" % u)
        L.extend(max16(MLOC))
        L.extend(xhalf_max(MLOC))
        a("v_mul_f32 v%d, %%[sl2], v%d" % (MLOC, MLOC))
        a("s_mov_b32 s101, %[sl2]")
        a("s_branch L_sm%d_%%=" % u)
        a("L_mask%d_%%=:" % u)
        a("v_subrev_nc_u32 v%d, s102, v%d" % (T2, JREL))  # d = qpos - (lane / 16) * 8 - j0
        for kt in range(2):
            for i in range(8):
                r = sv(kt, i)
                a("v_mul_f32 %s, %%[sl2], %s" % (r, r))
                a("v_cmp_le_i32 vcc_lo, %d, v%d" % (kt * 16 + i, T2))  # key kt*16+i of the tile <= d: kept
                a(W_VCC)
                a("v_cndmask_b32 %s, 0xff800000, %s, vcc_lo" % (r, r))
        L.extend(max16(MLOC))
        L.extend(xhalf_max(MLOC))
        a("s_mov_b32 s101, 1.0")
        a("L_sm%d_%%=:" % u)
        # lazy rescale where mloc > mrun + 8: alpha = exp2f(mrun - mloc) (range-reduced as the compiler lowers
        # exp2f); lanes without it multiply by exactly 1.0
        a("v_add_f32 v%d, 0x41000000, v%d" % (T1, MRUN))
        a("v_cmp_gt_f32 vcc_lo, v%d, v%d" % (MLOC, T1))
        a(W_VCC)
        a("s_cmp_eq_u32 vcc_lo, 0")
        a("s_cbranch_scc1 L_nors%d_%%=" % u)
        a("v_sub_f32 v%d, v%d, v%d" % (T1, MRUN, MLOC))
        a("v_cmp_gt_f32_e64 s103, 0xc2fc0000, v%d" % T1)
        a(W_VSDST)
        a("v_cndmask_b32_e64 v%d, 0, 0x42800000, s103" % T2)
        a("v_add_f32 v%d, v%d, v%d" % (T1, T1, T2))
        a("v_cndmask_b32_e64 v%d, 0, 0xffffffc0, s103" % T2)
        a("v_exp_f32 v%d, v%d" % (T1, T1))
        a("v_ldexp_f32 v%d, v%d, v%d" % (T1, T1, T2))
        a("v_cndmask_b32 v%d, 1.0, v%d, vcc_lo" % (T1, T1))
        a("v_mul_f32 v%d, v%d, v%d" % (LRUN, LRUN, T1))
        for c in range(16):
            for i in range(8):
                r = 64 + 8 * c + i
                a("v_mul_f32 v%d, v%d, v%d" % (r, r, T1))
        a("v_cndmask_b32 v%d, v%d, v%d, vcc_lo" % (MRUN, MRUN, MLOC))
        a("L_nors%d_%%=:" % u)
        # P^T = bf16(exp2(s * m1 - mr)) (rounded half up), running sum of P as the WMMAs use it
        a("v_cmp_neq_f32 vcc_lo, 0xff800000, v%d" % MRUN)
        a(W_VCC)
        a("v_cndmask_b32_e64 v%d, 0x80000000, -v%d, vcc_lo" % (NEGMR, MRUN))
        a(W_SSDST)
        regs = [sv(kt, i) for kt in range(2) for i in range(8)]
        for r in regs:
            a("v_fma_f32 %s, s101, %s, v%d" % (r, r, NEGMR))
        for r in regs:
            a("v_exp_f32 %s, %s" % (r, r))
        for r in regs:
            a("v_add_nc_u32 %s, 0x8000, %s" % (r, r))
        for kt in range(2):
            for i in range(4):
                a("v_perm_b32 %s, %s, %s, 0x7060302" % (sv(kt, i), sv(kt, 2 * i + 1), sv(kt, 2 * i)))
        for kt in range(2):
            for i in range(4):
                a("v_dot2_f32_bf16 v%d, %s, 0x3f803f80, v%d" % (LRUN, sv(kt, i), LRUN))
        # ---- O^T += V^T P^T ----
        for i in range(NF):
            p = NF + i
            if i % B == 0:
                a("s_wait_loadcnt %d" % (R - B))
            a("v_wmma_f32_16x16x16_bf16 %s, %s, %s, %s" % (o(i % 16), ring(sl(p)), pfrag(i // 16), o(i % 16)))
            if i % B == B - 1:
                for j in range(p - B + 1, p + 1):
                    a(load(sl(j), j + R))
        # ---- next tile ----
        a(W_VMSRC)
        a("s_mov_b64 s[80:81], s[88:89]")
        a("s_mov_b32 s92, s94")
        L.extend(page(84, "vp"))
        a("s_and_b32 s93, s96, 1")
        a("s_lshl_b32 s93, s93, 14")
        a("s_add_co_i32 s95, s95, 1")
        a("s_lshl_b32 s102, s95, 5")
        a("s_cmp_lt_i32 s95, %[ntw]")
        if u == U - 1:
            a("s_cbranch_scc1 L_tile0_%=")
        else:
            a("s_cbranch_scc0 L_done_%=")
    a("L_done_%=:")
    a("s_wait_loadcnt 0")
    return L


VARIANTS = [(10, 2)]  # (R, B): R 10 B 2 won on every measured shape (9B / 27B / 35B, S 2048-8192)


def main():
    out = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(os.path.abspath(__file__)), "llm_attn_ring.inc")
    with open(out, "w") as f:
        f.write("// generated by gen_attn_ring.py: do not edit\n")
        for RR, B in VARIANTS:
            lines = gen(B, RR)
            f.write("#define RING_ASM_R%d_B%d \\\n" % (RR, B))
            f.write(" \\\n".join('  "%s\\n"' % l for l in lines))
            f.write("\n")
            print("R %d B %d: %d lines" % (RR, B, len(lines)))
        # clobbers: v192-247 (ring + S of any R) and the temporaries the block owns
        regs = ['"v%d"' % r for r in list(range(RING, VO)) + [T1, T2, MLOC, NEGMR]]
        regs += ['"s%d"' % r for r in range(80, 104)]
        f.write("#define RING_CLOBBERS %s, \"vcc_lo\", \"scc\", \"memory\"\n" % ", ".join(regs))
    print("wrote", out)


if __name__ == "__main__":
    main()
