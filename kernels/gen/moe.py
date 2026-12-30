"""gfx1151 KFD kernel family module: moe."""

from __future__ import annotations

import math
import re
from pathlib import Path

from .common import *  # noqa: F401,F403

def emit_mul_mat_id_kernels():
    out = []
    body_mmid = r"""
    u32 lane = LID_X() & 31u;
    u32 wid = LID_X() >> 5;
    u64 total = (u64) n * n_slots * n_tokens;
    u64 wave = (u64) WG_X() * 4u + wid;
    bool active = wave < total;
    u64 ni = 0;
    u32 slot = 0, token = 0;
    i32 expert = -1;
    float acc = 0.0f;
    if (active) {
        u64 t = wave;
        ni = t % n; t /= n;
        slot = (u32) (t % n_slots);
        token = (u32) (t / n_slots);
        expert = *(const i32 *) ((const u8 *) ids + (u64) slot * ids_nb0 + (u64) token * ids_nb1);
        if (expert >= 0) {
            const u8 * arow = as + (u64) ni * a_nb1 + (u64) (u32) expert * a_nb2;
            u32 bslot = slot % b_ne1;
            const u8 * bcol = b + (u64) bslot * b_nb1 + (u64) token * b_nb2;
            u32 BLK, BLKB, BSH;
            flash_type_info_(atype, &BLK, &BLKB, &BSH);
            u32 nblocks = (k + BLK - 1u) / BLK;
            for (u32 bi = 0; bi < nblocks; ++bi) {
                const u8 * blkptr = arow + (u64) bi * BLKB;
                u32 kbase = bi * BLK;
                for (u32 e = 0; e < BLK; e += 32u) {
                    u32 j = e + lane;
                    u32 kk = kbase + j;
                    if (kk < k) {
                        float w = flash_dq_type_(atype, blkptr, j);
                        float bv = load_float_type(bcol, (u64) kk * be, btype);
                        acc += w * bv;
                    }
                }
            }
        }
    }
    float tot = warp_sum_(acc, lane);
    if (active && lane == 0u) {
        if (expert >= 0) {
            float sa = 1.0f;
            if (scale_as) {
                const u8 * sap = (const u8 *) scale_as;
                if (sa_mode == 1u) sa = *(const float *) sap;
                else if (sa_mode == 2u) sa = *(const float *) (sap + (u64) (u32) expert * sa_nb0);
                else sa = *(const float *) (sap + (u64) (u32) expert * sa_nb1 + (u64) ni * sa_nb0);
            }
            tot *= sa;
            u64 coff = ni * c_nb0 + (u64) slot * c_nb1 + (u64) token * c_nb2;
            store_float_type(c, coff, dtype, tot);
        } else {
            u64 coff = ni * c_nb0 + (u64) slot * c_nb1 + (u64) token * c_nb2;
            store_float_type(c, coff, dtype, 0.0f);
        }
    }
"""
    out.append(emit_kernel("k_mm_id_generic",
                           ["const u8 * as", "const u8 * b", "u8 * c",
                            "const i32 * ids", "const float * scale_as", "const float * scale_b",
                            "u32 n", "u32 k", "u32 n_slots", "u32 n_tokens", "u32 b_ne1",
                            "u32 btype", "u32 dtype", "u32 sa_mode", "u32 sb_mode", "u32 be",
                            "u64 ids_nb0", "u64 ids_nb1",
                            "u64 a_nb1", "u64 a_nb2",
                            "u64 b_nb1", "u64 b_nb2",
                            "u64 c_nb0", "u64 c_nb1", "u64 c_nb2",
                            "u64 sa_nb0", "u64 sa_nb1",
                            "u32 atype"], body_mmid))
    # k_mm_id_fast_{q8_0,q4_0,f32,f16bf16} removed (-4; routed to k_moe_down_wsum_m1_{q8_0,rare} / k_mm_id_generic)
    return out
# === WAVE-7B KERNELS END ===

# Dead emit_wave7_moe_kernels removed

# === WAVE-9A SPECULATIVE DECODING (M=2..8 BATCH VERIFY + MTP) KERNELS ===
def emit_wave9a_kernels():
    out = []
    occ16_128 = "amdgpu_flat_work_group_size(128, 128), amdgpu_waves_per_eu(1, 16)"

    # Wave-9A local helpers (strictly w9a_-prefixed; safe Clang 24 SLC=1, DLC=0 buffer loads)
    out.append(r"""
static inline __amdgpu_buffer_rsrc_t w9a_buf_rsrc_(const void * p, u32 nbytes) {
    return __builtin_amdgcn_make_buffer_rsrc((void *)p, (short)0, (int)nbytes, 0x31004000);
}
static inline u32x4 w9a_ld_slc_b128_(__amdgpu_buffer_rsrc_t r, u32 off) {
    return (u32x4)__builtin_amdgcn_raw_buffer_load_b128(r, (int)off, 0, 4);
}
static inline u32x2 w9a_ld_slc_b64_(__amdgpu_buffer_rsrc_t r, u32 off) {
    return (u32x2)__builtin_amdgcn_raw_buffer_load_b64(r, (int)off, 0, 4);
}
static inline u32 w9a_ld_slc_b32_(__amdgpu_buffer_rsrc_t r, u32 off) {
    return (u32)__builtin_amdgcn_raw_buffer_load_b32(r, (int)off, 0, 4);
}
static inline u16 w9a_ld_slc_b16_(__amdgpu_buffer_rsrc_t r, u32 off) {
    return (u16)__builtin_amdgcn_raw_buffer_load_b16(r, (int)off, 0, 4);
}
static inline u8 w9a_ld_slc_b8_(__amdgpu_buffer_rsrc_t r, u32 off) {
    return (u8)__builtin_amdgcn_raw_buffer_load_b8(r, (int)off, 0, 4);
}
static inline float w9a_warp_sum16_dpp_(float v) {
    float t;
    __asm__("v_add_f32_dpp %0, %1, %1 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf" : "=v"(t) : "v"(v));
    __asm__("v_add_f32_dpp %0, %1, %1 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf" : "=v"(v) : "v"(t));
    __asm__("v_add_f32_dpp %0, %1, %1 row_shr:4 row_mask:0xf bank_mask:0xf bound_ctrl:1" : "=v"(t) : "v"(v));
    __asm__("v_add_f32_dpp %0, %1, %1 row_shr:8 row_mask:0xf bank_mask:0xf bound_ctrl:1" : "=v"(v) : "v"(t));
    return v;
}
/* Zero-ds_bpermute 32-lane warp sum/max via DPP + v_permlanex16_b32 (6 VALU insns, 0 LDS) */
static inline __attribute__((always_inline)) float w9a_warp_sum_dpp_(float v) {
    float t;
    __asm__("v_add_f32_dpp %0, %1, %1 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf" : "=v"(t) : "v"(v));
    __asm__("v_add_f32_dpp %0, %1, %1 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf" : "=v"(v) : "v"(t));
    __asm__("v_add_f32_dpp %0, %1, %1 row_half_mirror row_mask:0xf bank_mask:0xf" : "=v"(t) : "v"(v));
    __asm__("v_add_f32_dpp %0, %1, %1 row_mirror row_mask:0xf bank_mask:0xf" : "=v"(v) : "v"(t));
    __asm__("v_permlanex16_b32 %0, %1, 0, 0" : "=v"(t) : "v"(v));
    return v + t;
}
static inline __attribute__((always_inline)) float w9a_warp_max_dpp_(float v) {
    float t;
    __asm__("v_max_f32_dpp %0, %1, %1 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf" : "=v"(t) : "v"(v));
    __asm__("v_max_f32_dpp %0, %1, %1 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf" : "=v"(v) : "v"(t));
    __asm__("v_max_f32_dpp %0, %1, %1 row_half_mirror row_mask:0xf bank_mask:0xf" : "=v"(t) : "v"(v));
    __asm__("v_max_f32_dpp %0, %1, %1 row_mirror row_mask:0xf bank_mask:0xf" : "=v"(v) : "v"(t));
    __asm__("v_permlanex16_b32 %0, %1, 0, 0" : "=v"(t) : "v"(v));
    return fmax_hw_(v, t);
}
static inline void w9a_unpack_q45_scales_(u32 h1, u32 h2, u32 h3, u32 chunk, u32 sc_sh,
                                          u32 * sc0, u32 * sc1, u32 * m0, u32 * m1) {
    u32 bs = h1 >> sc_sh;
    u32 bm = h2 >> sc_sh;
    u32 bh = h3 >> sc_sh;
    u32 lo_sc0 = bs & 63u,            lo_sc1 = (bs >> 8) & 63u;
    u32 lo_m0  = bm & 63u,            lo_m1  = (bm >> 8) & 63u;
    u32 hi_sc0 = (bh & 15u) | ((bs >> 2) & 48u);
    u32 hi_sc1 = ((bh >> 8) & 15u) | ((bs >> 10) & 48u);
    u32 hi_m0  = ((bh >> 4) & 15u) | ((bm >> 2) & 48u);
    u32 hi_m1  = ((bh >> 12) & 15u) | ((bm >> 10) & 48u);
    u32 hi = (chunk >= 2u);
    *sc0 = hi ? hi_sc0 : lo_sc0;
    *sc1 = hi ? hi_sc1 : lo_sc1;
    *m0  = hi ? hi_m0  : lo_m0;
    *m1  = hi ? hi_m1  : lo_m1;
}
static inline void w9a_zip3_unpack8_(
    u32x2 sm, u32 ex_raw, u32 pal_v,
    u32 w_lo, u32 w_hi, u32 b_sh,
    u32 n_esc, u32 esc_b, const u8 * esc_tile,
    f32x4 * wa, f32x4 * wb)
{
    u32 lo = (u32) __builtin_amdgcn_ds_bpermute((int) w_lo, (int) ex_raw);
    u32 hi = (u32) __builtin_amdgcn_ds_bpermute((int) w_hi, (int) ex_raw);
    u32 ex24 = __builtin_amdgcn_alignbit(hi, lo, b_sh);
    u32 e0 = (u32) __builtin_amdgcn_ds_bpermute((int)((ex24 << 2)  & 0x1cu), (int) pal_v);
    u32 e1 = (u32) __builtin_amdgcn_ds_bpermute((int)((ex24 >> 1)  & 0x1cu), (int) pal_v);
    u32 e2 = (u32) __builtin_amdgcn_ds_bpermute((int)((ex24 >> 4)  & 0x1cu), (int) pal_v);
    u32 e3 = (u32) __builtin_amdgcn_ds_bpermute((int)((ex24 >> 7)  & 0x1cu), (int) pal_v);
    u32 e4 = (u32) __builtin_amdgcn_ds_bpermute((int)((ex24 >> 10) & 0x1cu), (int) pal_v);
    u32 e5 = (u32) __builtin_amdgcn_ds_bpermute((int)((ex24 >> 13) & 0x1cu), (int) pal_v);
    u32 e6 = (u32) __builtin_amdgcn_ds_bpermute((int)((ex24 >> 16) & 0x1cu), (int) pal_v);
    u32 e7 = (u32) __builtin_amdgcn_ds_bpermute((int)((ex24 >> 19) & 0x1cu), (int) pal_v);
    if (n_esc != 0u) {
        u32 is7 = ex24 & (ex24 >> 1) & (ex24 >> 2) & 0x00249249u;
        if (__builtin_expect(n_esc <= 32u, 1)) {
            u32 m0 = (u32) __builtin_amdgcn_ballot_w32((is7 & 0x000001u) != 0u);
            u32 m1 = (u32) __builtin_amdgcn_ballot_w32((is7 & 0x000008u) != 0u);
            u32 m2 = (u32) __builtin_amdgcn_ballot_w32((is7 & 0x000040u) != 0u);
            u32 m3 = (u32) __builtin_amdgcn_ballot_w32((is7 & 0x000200u) != 0u);
            u32 m4 = (u32) __builtin_amdgcn_ballot_w32((is7 & 0x001000u) != 0u);
            u32 m5 = (u32) __builtin_amdgcn_ballot_w32((is7 & 0x008000u) != 0u);
            u32 m6 = (u32) __builtin_amdgcn_ballot_w32((is7 & 0x040000u) != 0u);
            u32 m7 = (u32) __builtin_amdgcn_ballot_w32((is7 & 0x200000u) != 0u);
            u32 c1 = (u32) __builtin_popcount(m0);
            u32 c2 = c1 + (u32) __builtin_popcount(m1);
            u32 c3 = c2 + (u32) __builtin_popcount(m2);
            u32 c4 = c3 + (u32) __builtin_popcount(m3);
            u32 c5 = c4 + (u32) __builtin_popcount(m4);
            u32 c6 = c5 + (u32) __builtin_popcount(m5);
            u32 c7 = c6 + (u32) __builtin_popcount(m6);
            u32 r0 = (u32) __builtin_amdgcn_ds_bpermute((int)((__builtin_amdgcn_mbcnt_lo(m0, 0u) & 31u) * 4u), (int) esc_b);
            u32 r1 = (u32) __builtin_amdgcn_ds_bpermute((int)((__builtin_amdgcn_mbcnt_lo(m1, c1) & 31u) * 4u), (int) esc_b);
            u32 r2 = (u32) __builtin_amdgcn_ds_bpermute((int)((__builtin_amdgcn_mbcnt_lo(m2, c2) & 31u) * 4u), (int) esc_b);
            u32 r3 = (u32) __builtin_amdgcn_ds_bpermute((int)((__builtin_amdgcn_mbcnt_lo(m3, c3) & 31u) * 4u), (int) esc_b);
            u32 r4 = (u32) __builtin_amdgcn_ds_bpermute((int)((__builtin_amdgcn_mbcnt_lo(m4, c4) & 31u) * 4u), (int) esc_b);
            u32 r5 = (u32) __builtin_amdgcn_ds_bpermute((int)((__builtin_amdgcn_mbcnt_lo(m5, c5) & 31u) * 4u), (int) esc_b);
            u32 r6 = (u32) __builtin_amdgcn_ds_bpermute((int)((__builtin_amdgcn_mbcnt_lo(m6, c6) & 31u) * 4u), (int) esc_b);
            u32 r7 = (u32) __builtin_amdgcn_ds_bpermute((int)((__builtin_amdgcn_mbcnt_lo(m7, c7) & 31u) * 4u), (int) esc_b);
            e0 = (is7 & 0x000001u) ? (r0 << 23) : e0;
            e1 = (is7 & 0x000008u) ? (r1 << 23) : e1;
            e2 = (is7 & 0x000040u) ? (r2 << 23) : e2;
            e3 = (is7 & 0x000200u) ? (r3 << 23) : e3;
            e4 = (is7 & 0x001000u) ? (r4 << 23) : e4;
            e5 = (is7 & 0x008000u) ? (r5 << 23) : e5;
            e6 = (is7 & 0x040000u) ? (r6 << 23) : e6;
            e7 = (is7 & 0x200000u) ? (r7 << 23) : e7;
        } else {
            u32 cur = 0u, m;
            m = (u32) __builtin_amdgcn_ballot_w32((is7 & 0x000001u) != 0u);
            if (m) { if (is7 & 0x000001u) e0 = ((u32) esc_tile[__builtin_amdgcn_mbcnt_lo(m, cur)]) << 23; cur += (u32) __builtin_popcount(m); }
            m = (u32) __builtin_amdgcn_ballot_w32((is7 & 0x000008u) != 0u);
            if (m) { if (is7 & 0x000008u) e1 = ((u32) esc_tile[__builtin_amdgcn_mbcnt_lo(m, cur)]) << 23; cur += (u32) __builtin_popcount(m); }
            m = (u32) __builtin_amdgcn_ballot_w32((is7 & 0x000040u) != 0u);
            if (m) { if (is7 & 0x000040u) e2 = ((u32) esc_tile[__builtin_amdgcn_mbcnt_lo(m, cur)]) << 23; cur += (u32) __builtin_popcount(m); }
            m = (u32) __builtin_amdgcn_ballot_w32((is7 & 0x000200u) != 0u);
            if (m) { if (is7 & 0x000200u) e3 = ((u32) esc_tile[__builtin_amdgcn_mbcnt_lo(m, cur)]) << 23; cur += (u32) __builtin_popcount(m); }
            m = (u32) __builtin_amdgcn_ballot_w32((is7 & 0x001000u) != 0u);
            if (m) { if (is7 & 0x001000u) e4 = ((u32) esc_tile[__builtin_amdgcn_mbcnt_lo(m, cur)]) << 23; cur += (u32) __builtin_popcount(m); }
            m = (u32) __builtin_amdgcn_ballot_w32((is7 & 0x008000u) != 0u);
            if (m) { if (is7 & 0x008000u) e5 = ((u32) esc_tile[__builtin_amdgcn_mbcnt_lo(m, cur)]) << 23; cur += (u32) __builtin_popcount(m); }
            m = (u32) __builtin_amdgcn_ballot_w32((is7 & 0x040000u) != 0u);
            if (m) { if (is7 & 0x040000u) e6 = ((u32) esc_tile[__builtin_amdgcn_mbcnt_lo(m, cur)]) << 23; cur += (u32) __builtin_popcount(m); }
            m = (u32) __builtin_amdgcn_ballot_w32((is7 & 0x200000u) != 0u);
            if (m) { if (is7 & 0x200000u) e7 = ((u32) esc_tile[__builtin_amdgcn_mbcnt_lo(m, cur)]) << 23; cur += (u32) __builtin_popcount(m); }
        }
    }
    u32 s0 = sm[0], s1 = sm[1];
    u32 f0 = e0 | ((s0 << 24) & 0x80000000u) | ((s0 & 0x7fu) << 16);
    u32 f1 = e1 | ((s0 << 16) & 0x80000000u) | ((s0 << 8) & 0x007f0000u);
    u32 f2 = e2 | ((s0 << 8)  & 0x80000000u) | (s0 & 0x007f0000u);
    u32 f3 = e3 | (s0         & 0x80000000u) | ((s0 >> 8) & 0x007f0000u);
    u32 f4 = e4 | ((s1 << 24) & 0x80000000u) | ((s1 & 0x7fu) << 16);
    u32 f5 = e5 | ((s1 << 16) & 0x80000000u) | ((s1 << 8) & 0x007f0000u);
    u32 f6 = e6 | ((s1 << 8)  & 0x80000000u) | (s1 & 0x007f0000u);
    u32 f7 = e7 | (s1         & 0x80000000u) | ((s1 >> 8) & 0x007f0000u);
    *wa = (f32x4){ u32_as_f32_(f0), u32_as_f32_(f1), u32_as_f32_(f2), u32_as_f32_(f3) };
    *wb = (f32x4){ u32_as_f32_(f4), u32_as_f32_(f5), u32_as_f32_(f6), u32_as_f32_(f7) };
}
""")

    # -------------------------------------------------------------------------
    # Helper builders for unrolled M-token register-tiled loops (0 spills!)
    # -------------------------------------------------------------------------
    def bp_decls(mmax, base_expr="b_b", nb1_expr="b_nb1"):
        lines = [
            f"    const u32 m_off_p = uni_u32_(WG_Y() * 4u);",
            f"    const u32 m_rem_p = uni_u32_((m > m_off_p) ? (m - m_off_p) : 0u);",
            f"    const u8 * b_m = ({base_expr}) + (u64)uni_u32_(m_off_p < m ? m_off_p : 0u) * {nb1_expr};",
            f"    const float * bp0 = (const float *)b_m;",
        ]
        for t in range(1, mmax):
            lines.append(f"    const float * bp{t} = (const float *)(b_m + (u64)(m_rem_p > {t}u ? {t}u : 0u) * {nb1_expr});")
        lines.append("    " + " ".join(f"float acc{t} = 0.0f;" for t in range(mmax)))
        return "\n".join(lines)

    def fma4_all(mmax, w0, w1, w2, w3, koff_expr):
        lines = []
        for t in range(mmax):
            lines.append(
                f"        {{ f32x4 bt_ = *(const f32x4 *)(bp{t} + ({koff_expr})); "
                f"acc{t} += ({w0})*bt_[0] + ({w1})*bt_[1] + ({w2})*bt_[2] + ({w3})*bt_[3]; }}"
            )
        return "\n".join(lines)

    def fma1_all(mmax, wv, kk_expr):
        lines = []
        for t in range(mmax):
            lines.append(f"        acc{t} += ({wv}) * bp{t}[{kk_expr}];")
        return "\n".join(lines)

    def epilogue_r4(mmax):
        lines = [f"    acc{t} = warp_sum_dpp_(acc{t});" for t in range(mmax)]
        lines.append("    if (lane == 0u) {")
        lines.append("        const u32 m_off = uni_u32_(WG_Y() * 4u);")
        lines.append("        u8 * crow = c_b + (u64)row * c_nb0;")
        for t in range(mmax):
            lines.append(
                f"        if (m_off + {t}u < m) *(float *)(crow + (u64)(m_off + {t}u) * c_nb1) = "
                f"add_p ? (acc{t} + add_p[(u64)row + (u64)(m_off + {t}u) * add_stride_m]) : acc{t};"
            )
        lines.append("    }")
        return "\n".join(lines)

    def epilogue_sk(mmax):
        lines = [f"    acc{t} = warp_sum_dpp_(acc{t});" for t in range(mmax)]
        lines.append("    if (lane == 0u) {")
        for t in range(mmax):
            lines.append(f"        lds_r[wid * {mmax}u + {t}u] = acc{t};")
        lines.append("    }")
        lines.append("    BARRIER();")
        lines.append("    const u32 m_off = uni_u32_(WG_Y() * 4u);")
        lines.append(f"    if (LID_X() < {mmax}u && (m_off + LID_X()) < m) {{")
        lines.append("        u32 lt = LID_X();")
        lines.append("        u32 t  = m_off + lt;")
        lines.append(f"        float res = (lds_r[lt] + lds_r[{mmax}u + lt]) + (lds_r[{2*mmax}u + lt] + lds_r[{3*mmax}u + lt]);")
        lines.append("        *(float *)(c_b + (u64)row * c_nb0 + (u64)t * c_nb1) = "
                     "add_p ? (res + add_p[(u64)row + (u64)t * add_stride_m]) : res;")
        lines.append("    }")
        return "\n".join(lines)

    # -------------------------------------------------------------------------
    # 1) General M=2..8 Dense Matmul (Q8_0, F16, BF16, F32, Q4_K, Q5_K, Q6_K)
    # -------------------------------------------------------------------------
    mm_params = [
        "const u8 * a", "const u8 * b", "u8 * c", "const float * add_p",
        "u32 n", "u32 m", "u32 k", "u32 batch2", "u32 r2", "u32 r3",
        "u64 a_nb1", "u64 a_nb2", "u64 a_nb3",
        "u64 b_nb1", "u64 b_nb2", "u64 b_nb3",
        "u64 c_nb0", "u64 c_nb1", "u64 c_nb2", "u64 c_nb3",
        "u32 add_stride_m"
    ]

    def emit_mm_pair(tname, mmax, body_fn, modes=("r4", "sk")):
        for mode in modes:
            lds_decl = f"    __attribute__((address_space(3), aligned(16))) static float lds_r[{4 * mmax}];\n" if mode == "sk" else ""
            row_decl = "    const u32 row  = uni_u32_(WG_X() * 4u + wid);" if mode == "r4" else "    const u32 row  = uni_u32_(WG_X());"
            step_decl = "    const u32 step_start = 0u, step_inc = 1u;" if mode == "r4" else "    const u32 step_start = wid, step_inc = 4u;"
            epi = epilogue_r4(mmax) if mode == "r4" else epilogue_sk(mmax)
            body = f"""{lds_decl}    const u32 lane = LID_X() & 31u;
    const u32 wid  = uni_u32_(LID_X() >> 5);
{row_decl}
    if (row >= n) return;
    const u32 bz  = uni_u32_(WG_Z());
    u32 ib2 = 0u, ib3 = 0u, ia2 = 0u, ia3 = 0u;
    if (bz != 0u) {{
        ib2 = uni_u32_(bz % batch2);
        ib3 = uni_u32_(bz / batch2);
        ia2 = uni_u32_(ib2 / r2);
        ia3 = uni_u32_(ib3 / r3);
    }}
    const u8 * arow = a + (u64)ia2 * a_nb2 + (u64)ia3 * a_nb3 + (u64)row * a_nb1;
    const u8 * b_b  = b + (u64)ib2 * b_nb2 + (u64)ib3 * b_nb3;
    u8 * c_b        = c + (u64)ib2 * c_nb2 + (u64)ib3 * c_nb3;
{bp_decls(mmax)}
{step_decl}
{body_fn(mmax)}
{epi}
"""
            out.append(emit_kernel(f"k_mm_{mode}_{tname}_m{mmax}_slc", mm_params, body, occ16_128))


    # --- F16 / BF16 (1 lane = 8 elems = 16B b128, software-pipelined, unpack 4 once -> FMA across M) ---
    def fp16_body(cvt_fn):
        def _fn(mmax):
            dot_code = f"""
        u32 kb_ = i_c * 8u;
        {{
            float f0_ = {cvt_fn}((u16)w_c[0]);
            float f1_ = {cvt_fn}((u16)(w_c[0] >> 16));
            float f2_ = {cvt_fn}((u16)w_c[1]);
            float f3_ = {cvt_fn}((u16)(w_c[1] >> 16));
{fma4_all(mmax, "f0_", "f1_", "f2_", "f3_", "kb_")}
        }}
        {{
            float f0_ = {cvt_fn}((u16)w_c[2]);
            float f1_ = {cvt_fn}((u16)(w_c[2] >> 16));
            float f2_ = {cvt_fn}((u16)w_c[3]);
            float f3_ = {cvt_fn}((u16)(w_c[3] >> 16));
{fma4_all(mmax, "f0_", "f1_", "f2_", "f3_", "kb_ + 4u")}
        }}"""
            return f"""    const u32 nsteps = k >> 8;
    const u32 s_rot = (nsteps >= 8u) ? ((row * 3u) & 7u) : 0u;
    __amdgpu_buffer_rsrc_t r_a = w9a_buf_rsrc_(arow, k * 2u);
    u32 s = step_start;
    if (s < nsteps) {{
        u32 sc_ = s + s_rot; if (sc_ >= nsteps) sc_ -= nsteps;
        u32 i_c = sc_ * 32u + lane;
        u32x4 w_c = w9a_ld_slc_b128_(r_a, i_c * 16u);
        #pragma clang loop unroll(disable)
        for (s += step_inc; s < nsteps; s += step_inc) {{
            u32 sn_ = s + s_rot; if (sn_ >= nsteps) sn_ -= nsteps;
            u32 i_n = sn_ * 32u + lane;
            u32x4 w_n = w9a_ld_slc_b128_(r_a, i_n * 16u);
{dot_code}
            i_c = i_n; w_c = w_n;
        }}
{dot_code}
    }}
    if (step_start == 0u) {{
        for (u32 kk = (nsteps << 8) + lane; kk < k; kk += 32u) {{
            float fv_ = {cvt_fn}(w9a_ld_slc_b16_(r_a, kk * 2u));
{fma1_all(mmax, "fv_", "kk")}
        }}
    }}"""
        return _fn

    # --- F32 (1 lane = 4 floats = 16B b128, software-pipelined) ---
    def f32_body(mmax):
        dot_code = f"""
        u32 kb_ = i_c * 4u;
        float f0_ = u32_as_f32_(w_c[0]), f1_ = u32_as_f32_(w_c[1]), f2_ = u32_as_f32_(w_c[2]), f3_ = u32_as_f32_(w_c[3]);
{fma4_all(mmax, "f0_", "f1_", "f2_", "f3_", "kb_")}"""
        return f"""    const u32 nsteps = k >> 7;
    const u32 s_rot = (nsteps >= 8u) ? ((row * 3u) & 7u) : 0u;
    __amdgpu_buffer_rsrc_t r_a = w9a_buf_rsrc_(arow, k * 4u);
    u32 s = step_start;
    if (s < nsteps) {{
        u32 sc_ = s + s_rot; if (sc_ >= nsteps) sc_ -= nsteps;
        u32 i_c = sc_ * 32u + lane;
        u32x4 w_c = w9a_ld_slc_b128_(r_a, i_c * 16u);
        #pragma clang loop unroll(disable)
        for (s += step_inc; s < nsteps; s += step_inc) {{
            u32 sn_ = s + s_rot; if (sn_ >= nsteps) sn_ -= nsteps;
            u32 i_n = sn_ * 32u + lane;
            u32x4 w_n = w9a_ld_slc_b128_(r_a, i_n * 16u);
{dot_code}
            i_c = i_n; w_c = w_n;
        }}
{dot_code}
    }}
    if (step_start == 0u) {{
        for (u32 kk = (nsteps << 7) + lane; kk < k; kk += 32u) {{
            float fv_ = u32_as_f32_(w9a_ld_slc_b32_(r_a, kk * 4u));
{fma1_all(mmax, "fv_", "kk")}
        }}
    }}"""

    for mmax in (4,):
        def fp16bf16_body(mmax_):
            return (
                f"    if (uni_u32_(is_bf16)) {{\n{fp16_body('bf16_to_f32')(mmax_)}\n    }} else {{\n{fp16_body('fp16_to_f32')(mmax_)}\n    }}"
            )
        mm_params_fp = mm_params + ["u32 is_bf16"]
        lds_decl = f"    __attribute__((address_space(3), aligned(16))) static float lds_r[{4 * mmax}];\n"
        body_fp16 = f"""{lds_decl}    const u32 lane = LID_X() & 31u;
    const u32 wid  = uni_u32_(LID_X() >> 5);
    const u32 row  = uni_u32_(WG_X());
    if (row >= n) return;
    const u32 bz  = uni_u32_(WG_Z());
    u32 ib2 = 0u, ib3 = 0u, ia2 = 0u, ia3 = 0u;
    if (bz != 0u) {{
        ib2 = uni_u32_(bz % batch2);
        ib3 = uni_u32_(bz / batch2);
        ia2 = uni_u32_(ib2 / r2);
        ia3 = uni_u32_(ib3 / r3);
    }}
    const u8 * arow = a + (u64)ia2 * a_nb2 + (u64)ia3 * a_nb3 + (u64)row * a_nb1;
    const u8 * b_b  = b + (u64)ib2 * b_nb2 + (u64)ib3 * b_nb3;
    u8 * c_b        = c + (u64)ib2 * c_nb2 + (u64)ib3 * c_nb3;
{bp_decls(mmax)}
    const u32 step_start = wid, step_inc = 4u;
{fp16bf16_body(mmax)}
{epilogue_sk(mmax)}
"""
        # k_mm_sk_f16bf16_m4_slc & k_mm_sk_f32_m4_slc removed (-2; routed to k_wmma_64_* / k_mm_generic)
        pass


    # -------------------------------------------------------------------------
    # 3) M=2..8 Hyper-Connections HC_UP + DSV4_HC_PRE (Fusion 17) — Unified packed/raw (is_packed)
    # -------------------------------------------------------------------------
    hc_raw_q8_params = [
        "const u8 * a", "const u8 * h", "const u8 * x", "u8 * dst",
        "u32 n_embd", "u32 m", "float scale",
        "u64 a_nb1", "u64 h_nb1", "u64 x_nb1", "u64 x_nb2", "u64 dst_nb1", "u32 is_packed"
    ]
    out.append(emit_kernel("k_hc_pre_q8_0_m2_8_slc", hc_raw_q8_params, r"""
    const u32 lane = LID_X() & 31u;
    const u32 wid  = uni_u32_(LID_X() >> 5);
    const u32 i0   = uni_u32_(WG_X() * 4u + wid);
    if (i0 >= n_embd) return;
    const u32 bi = lane >> 2;
    const u32 g  = lane & 3u;
    u32x2 q0, q1, q2, q3;
    float d0f, d1f, d2f, d3f;
    if (uni_u32_(is_packed)) {
        const u8 * p = a + (u64)i0 * 1088u;
        __amdgpu_buffer_rsrc_t rp = w9a_buf_rsrc_(p, 1088u);
        u32 loff = lane * 16u;
        u32x4 q01 = w9a_ld_slc_b128_(rp, loff);
        u32x4 q23 = w9a_ld_slc_b128_(rp, 544u + loff);
        u32 sc_v  = (u32)w9a_ld_slc_b16_(rp, (lane < 16u) ? (512u + lane * 2u) : (1056u + (lane - 16u) * 2u));
        q0 = (u32x2){q01[0], q01[1]}; q1 = (u32x2){q01[2], q01[3]};
        q2 = (u32x2){q23[0], q23[1]}; q3 = (u32x2){q23[2], q23[3]};
        d0f = fp16_to_f32((u16)shfl_u32_(sc_v, bi));
        d1f = fp16_to_f32((u16)shfl_u32_(sc_v, bi + 8u));
        d2f = fp16_to_f32((u16)shfl_u32_(sc_v, bi + 16u));
        d3f = fp16_to_f32((u16)shfl_u32_(sc_v, bi + 24u));
    } else {
        const u32 q_off = bi * 34u + 2u + g * 8u;
        const u32 d_off = bi * 34u;
        const u8 * ar0 = a + (u64)(i0 * 4u + 0u) * a_nb1;
        const u8 * ar1 = a + (u64)(i0 * 4u + 1u) * a_nb1;
        const u8 * ar2 = a + (u64)(i0 * 4u + 2u) * a_nb1;
        const u8 * ar3 = a + (u64)(i0 * 4u + 3u) * a_nb1;
        __amdgpu_buffer_rsrc_t r0 = w9a_buf_rsrc_(ar0, 272u);
        __amdgpu_buffer_rsrc_t r1 = w9a_buf_rsrc_(ar1, 272u);
        __amdgpu_buffer_rsrc_t r2 = w9a_buf_rsrc_(ar2, 272u);
        __amdgpu_buffer_rsrc_t r3 = w9a_buf_rsrc_(ar3, 272u);
        q0 = w9a_ld_slc_b64_(r0, q_off); d0f = fp16_to_f32(w9a_ld_slc_b16_(r0, d_off));
        q1 = w9a_ld_slc_b64_(r1, q_off); d1f = fp16_to_f32(w9a_ld_slc_b16_(r1, d_off));
        q2 = w9a_ld_slc_b64_(r2, q_off); d2f = fp16_to_f32(w9a_ld_slc_b16_(r2, d_off));
        q3 = w9a_ld_slc_b64_(r3, q_off); d3f = fp16_to_f32(w9a_ld_slc_b16_(r3, d_off));
    }
    const u32 boff = bi * 32u + g * 8u;
    const u32 o0 = i0 & 3u;
    #pragma clang loop unroll(disable)
    for (u32 t = 0u; t < m; ++t) {
        const float * bf = (const float *)(h + (u64)t * h_nb1);
        f32x4 va = *(const f32x4 *)(bf + boff);
        f32x4 vb = *(const f32x4 *)(bf + boff + 4u);
        float vs = 128.0f * (va[0]+va[1]+va[2]+va[3]+vb[0]+vb[1]+vb[2]+vb[3]);
        float a0 = d0f * dot8_i8_f32x4_(q0[0], q0[1], va, vb, vs);
        float a1 = d1f * dot8_i8_f32x4_(q1[0], q1[1], va, vb, vs);
        float a2 = d2f * dot8_i8_f32x4_(q2[0], q2[1], va, vb, vs);
        float a3 = d3f * dot8_i8_f32x4_(q3[0], q3[1], va, vb, vs);
        float s0 = w9a_warp_sum_dpp_(a0), s1 = w9a_warp_sum_dpp_(a1);
        float s2 = w9a_warp_sum_dpp_(a2), s3 = w9a_warp_sum_dpp_(a3);
        if (lane == 0u) {
            const u8 * xt = x + (u64)t * x_nb2 + (u64)i0 * 4u;
            float c0 = *(const float *)(xt + 0u * x_nb1) / (1.0f + fast_expf_(-s0));
            float c1 = *(const float *)(xt + 1u * x_nb1) / (1.0f + fast_expf_(-s1));
            float c2 = *(const float *)(xt + 2u * x_nb1) / (1.0f + fast_expf_(-s2));
            float c3 = *(const float *)(xt + 3u * x_nb1) / (1.0f + fast_expf_(-s3));
            float r0 = (o0 == 0u) ? c0 : ((o0 == 1u) ? c1 : ((o0 == 2u) ? c2 : c3));
            float r1 = (o0 == 0u) ? c1 : ((o0 == 1u) ? c2 : ((o0 == 2u) ? c3 : c0));
            float r2 = (o0 == 0u) ? c2 : ((o0 == 1u) ? c3 : ((o0 == 2u) ? c0 : c1));
            float r3 = (o0 == 0u) ? c3 : ((o0 == 1u) ? c0 : ((o0 == 2u) ? c1 : c2));
            *(float *)(dst + (u64)t * dst_nb1 + (u64)i0 * 4u) = (r0 + r1 + r2 + r3) * scale;
        }
    }
""", occ16_128))

    # -------------------------------------------------------------------------
    # 6) Round 2: Expert-Deduplicated M=2..8 MoE Grouping Kernel (1 WG, ~1 us!)
    #    Groups P = n_slots * n_tokens (<= 128) pairs by expert_id into chunks
    #    of cnt=1..4 pairs sharing the exact same expert_id.
    #    Layout of tasks_buf (u32 *):
    #      [0] = n_tasks (valid + invalid)
    #      [1] = n_valid_tasks (valid tasks packed first at 0..n_valid-1)
    #      [4 + u*6 + 0] = expert_id (i32, -1 if invalid)
    #      [4 + u*6 + 1] = cnt (1..4)
    #      [4 + u*6 + 2..5] = pair[0..3] = (tok << 16) | slot
    # -------------------------------------------------------------------------
    out.append(emit_kernel("k_moe_group_m2_8",
        ["const i32 * ids", "u32 * tasks_buf", "u32 n_slots", "u32 n_tokens", "u64 ids_nb0", "u64 ids_nb1"],
        r"""
    __attribute__((address_space(3), aligned(16))) static u32 lds_key[256];
    __attribute__((address_space(3), aligned(16))) static u32 lds_pair[256];
    const u32 tid = LID_X();
    const u32 P = n_slots * n_tokens;
    if (P == 0u || P > 256u) {
        if (tid == 0u) { tasks_buf[0] = 0u; tasks_buf[1] = 0u; }
        return;
    }
    const u32 N_sort = (P <= 128u) ? 128u : 256u;
    if (tid < P) {
        u32 tok  = tid / n_slots;
        u32 slot = tid - tok * n_slots;
        i32 e = *(const i32 *)((const u8 *)ids + (u64)slot * ids_nb0 + (u64)tok * ids_nb1);
        lds_key[tid]  = (e < 0) ? 0x7ffffffeu : (u32)e;
        lds_pair[tid] = (tok << 16) | slot;
    } else if (tid < N_sort) {
        lds_key[tid]  = 0x7fffffffu;
        lds_pair[tid] = 0xffffffffu;
    }
    BARRIER();
    // 128/256-element parallel bitonic sort in LDS (deterministic (key, pair) order!)
    #pragma clang loop unroll(disable)
    for (u32 k = 2u; k <= N_sort; k <<= 1) {
        #pragma clang loop unroll(disable)
        for (u32 j = k >> 1; j > 0u; j >>= 1) {
            if (tid < N_sort) {
                u32 ixj = tid ^ j;
                if (ixj > tid) {
                    u32 ka = lds_key[tid], kb = lds_key[ixj];
                    u32 pa = lds_pair[tid], pb = lds_pair[ixj];
                    bool asc = ((tid & k) == 0u);
                    bool swp = asc ? (ka > kb || (ka == kb && pa > pb))
                                   : (ka < kb || (ka == kb && pa < pb));
                    if (swp) {
                        lds_key[tid] = kb; lds_key[ixj] = ka;
                        lds_pair[tid] = pb; lds_pair[ixj] = pa;
                    }
                }
            }
            BARRIER();
        }
    }
    if (tid == 0u) {
        u32 nt = 0u, nvalid = 0u, i = 0u;
        #pragma clang loop unroll(disable)
        while (i < P) {
            u32 key = lds_key[i];
            i32 exp_id = (key == 0x7ffffffeu) ? -1 : (i32)key;
            u32 cnt = 1u;
            u32 p0 = lds_pair[i];
            u32 p1 = p0, p2 = p0, p3 = p0;
            if (i + 1u < P && lds_key[i + 1u] == key) { p1 = lds_pair[i + 1u]; cnt = 2u; }
            if (cnt == 2u && i + 2u < P && lds_key[i + 2u] == key) { p2 = lds_pair[i + 2u]; cnt = 3u; }
            if (cnt == 3u && i + 3u < P && lds_key[i + 3u] == key) { p3 = lds_pair[i + 3u]; cnt = 4u; }
            u32 tb = 4u + nt * 6u;
            tasks_buf[tb + 0u] = (u32)exp_id;
            tasks_buf[tb + 1u] = cnt;
            tasks_buf[tb + 2u] = p0;
            tasks_buf[tb + 3u] = p1;
            tasks_buf[tb + 4u] = p2;
            tasks_buf[tb + 5u] = p3;
            ++nt;
            if (exp_id >= 0) ++nvalid;
            i += cnt;
        }
        tasks_buf[0] = nt;
        tasks_buf[1] = nvalid;
    }
""", "amdgpu_flat_work_group_size(256, 256)"))

    # Remaining wave9a kernels removed (-6: k_moe_{swiglu,single,down_wsum}_f16bf16_*, k_moe_group_p32, k_swiglu_{q8_0,f16bf16}_m4_slc)
    return out

# === WAVE-9A KERNELS END ===

# === WAVE-10A KERNELS START ===
# === WAVE-10A KERNELS END ===





# === WAVE-11A LARGE-UBATCH (2048/4096/8192+) KERNELS START ===
def emit_wave11a_large_ubatch_kernels():
    out = []

    out.append(r"""
static inline __amdgpu_buffer_rsrc_t w11_buf_rsrc_(const void * p, u32 nbytes) {
    return __builtin_amdgcn_make_buffer_rsrc((void *)p, (short)0, (int)nbytes, 0x31004000);
}
static inline u32x4 w11_ld_slc_b128_(__amdgpu_buffer_rsrc_t r, u32 off) {
    return (u32x4)__builtin_amdgcn_raw_buffer_load_b128(r, (int)off, 0, 2);
}
static inline u16 w11_ld_slc_b16_(__amdgpu_buffer_rsrc_t r, u32 off) {
    return (u16)__builtin_amdgcn_raw_buffer_load_b16(r, (int)off, 0, 2);
}
static inline u32 w11_ld_slc_b32_(__amdgpu_buffer_rsrc_t r, u32 off) {
    return (u32)__builtin_amdgcn_raw_buffer_load_b32(r, (int)off, 0, 2);
}
static inline float w11_ld_slc_f32_(__amdgpu_buffer_rsrc_t r, u32 off) {
    union { u32 u; float f; } v;
    v.u = (u32)__builtin_amdgcn_raw_buffer_load_b32(r, (int)off, 0, 2);
    return v.f;
}
""")
    # All 8 wave11a BN=64/128 kernels removed (-8; routed to universal k_moe_wmma_64_{glu,down_wsum}_{q8_0,rare}); keep w11_* helpers for w12
    return out
# === WAVE-12 CONV_TRANSPOSE_2D & IM2COL KERNELS END ===

# === WAVE-12 12_moe_decode ===
# === WAVE-12 DECODE MOE Q8_0, K-QUANT DOWN/MV & ROUTER KERNELS START ===
def emit_w12_decode_moe_q8_and_lmhead_kernels():
    out = []
    occ16_128     = "amdgpu_flat_work_group_size(128, 128), amdgpu_waves_per_eu(13, 16)"
    occ16_64      = "amdgpu_flat_work_group_size(64, 64), amdgpu_waves_per_eu(13, 16)"
    occ16_64_flex = "amdgpu_flat_work_group_size(64, 64), amdgpu_waves_per_eu(1, 16)"

    # Wave-12 local RDNA 3.5 helpers (strictly w12_dml_-prefixed, explicit address_space(1) -> 0 flat_*)
    out.append(r"""
typedef const __attribute__((address_space(1))) u8    * w12_dml_cu8_p;
typedef       __attribute__((address_space(1))) u8    * w12_dml_u8_p;
typedef const __attribute__((address_space(1))) float * w12_dml_cf32_p;
typedef       __attribute__((address_space(1))) float * w12_dml_f32_p;
typedef const __attribute__((address_space(1))) f32x4 * w12_dml_cf32x4_p;
typedef const __attribute__((address_space(1))) i32   * w12_dml_ci32_p;
typedef       __attribute__((address_space(1))) i32   * w12_dml_i32_p;
typedef const __attribute__((address_space(1))) u32   * w12_dml_cu32_p;
typedef       __attribute__((address_space(1))) u32   * w12_dml_u32_p;
typedef const __attribute__((address_space(1))) u16   * w12_dml_cu16_p;
typedef int w12_dml_i32x2 __attribute__((ext_vector_type(2)));
typedef int w12_dml_i32x4 __attribute__((ext_vector_type(4)));

static inline __amdgpu_buffer_rsrc_t w12_dml_buf_rsrc_(w12_dml_cu8_p p, u32 nbytes) {
    return __builtin_amdgcn_make_buffer_rsrc(
        (__attribute__((address_space(1))) void *)p, (short)0, (int)nbytes, 0x31004000);
}
static inline u32x4 w12_dml_ld_slc_b128_(__amdgpu_buffer_rsrc_t r, u32 off) {
    union { w12_dml_i32x4 iv; u32x4 uv; } u;
    u.iv = __builtin_amdgcn_raw_buffer_load_b128(r, (int)off, 0, 4);
    return u.uv;
}
static inline u32x2 w12_dml_ld_slc_b64_(__amdgpu_buffer_rsrc_t r, u32 off) {
    union { w12_dml_i32x2 iv; u32x2 uv; } u;
    u.iv = __builtin_amdgcn_raw_buffer_load_b64(r, (int)off, 0, 4);
    return u.uv;
}
static inline u32 w12_dml_ld_slc_b32_(__amdgpu_buffer_rsrc_t r, u32 off) {
    return (u32)__builtin_amdgcn_raw_buffer_load_b32(r, (int)off, 0, 4);
}
static inline u16 w12_dml_ld_slc_b16_(__amdgpu_buffer_rsrc_t r, u32 off) {
    return (u16)__builtin_amdgcn_raw_buffer_load_b16(r, (int)off, 0, 4);
}
static inline float w12_dml_ld_glc_f32_nowait_(w12_dml_cf32_p p) {
    float v;
    __asm__ volatile("global_load_b32 %0, %1, off glc dlc"
                     : "=&v"(v) : "v"(p) : "memory");
    return v;
}
static inline float w12_dml_ld_glc_f32_(w12_dml_cf32_p p) {
    float v = w12_dml_ld_glc_f32_nowait_(p);
    __asm__ volatile("s_waitcnt vmcnt(0)" ::: "memory");
    return v;
}
static inline void w12_dml_ld_glc_f32x8_(w12_dml_cf32_p p, f32x4 * o0, f32x4 * o1) {
    f32x4 a, b;
    __asm__ volatile(
        "global_load_b128 %0, %2, off glc dlc\n\t"
        "global_load_b128 %1, %3, off glc dlc\n\t"
        "s_waitcnt vmcnt(0)"
        : "=&v"(a), "=&v"(b)
        : "v"((w12_dml_cf32x4_p)(p)),
          "v"((w12_dml_cf32x4_p)(p + 4u))
        : "memory");
    *o0 = a;
    *o1 = b;
}
static inline float w12_dml_dot16_i8_f32x4_(u32x4 q, f32x4 v0, f32x4 v1, f32x4 v2, f32x4 v3) {
    float s = dot4_u8_f32x4_(q[0] ^ 0x80808080u, v0)
            + dot4_u8_f32x4_(q[1] ^ 0x80808080u, v1)
            + dot4_u8_f32x4_(q[2] ^ 0x80808080u, v2)
            + dot4_u8_f32x4_(q[3] ^ 0x80808080u, v3);
    float bsum = (v0[0]+v0[1]+v0[2]+v0[3]) + (v1[0]+v1[1]+v1[2]+v1[3])
               + (v2[0]+v2[1]+v2[2]+v2[3]) + (v3[0]+v3[1]+v3[2]+v3[3]);
    return s - 128.0f * bsum;
}
static inline float w12_dml_warp_sum16_dpp_(float v) {
    float t;
    __asm__("v_add_f32_dpp %0, %1, %1 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf" : "=v"(t) : "v"(v));
    __asm__("v_add_f32_dpp %0, %1, %1 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf" : "=v"(v) : "v"(t));
    __asm__("v_add_f32_dpp %0, %1, %1 row_shr:4 row_mask:0xf bank_mask:0xf bound_ctrl:1" : "=v"(t) : "v"(v));
    __asm__("v_add_f32_dpp %0, %1, %1 row_shr:8 row_mask:0xf bank_mask:0xf bound_ctrl:1" : "=v"(v) : "v"(t));
    return v;
}
static inline void w12_dml_unpack_q45_scales_(u32 h1, u32 h2, u32 h3, u32 chunk, u32 sc_sh,
                                              u32 * sc0, u32 * sc1, u32 * m0, u32 * m1) {
    u32 bs = h1 >> sc_sh;
    u32 bm = h2 >> sc_sh;
    u32 bh = h3 >> sc_sh;
    u32 lo_sc0 = bs & 63u,            lo_sc1 = (bs >> 8) & 63u;
    u32 lo_m0  = bm & 63u,            lo_m1  = (bm >> 8) & 63u;
    u32 hi_sc0 = (bh & 15u) | ((bs >> 2) & 48u);
    u32 hi_sc1 = ((bh >> 8) & 15u) | ((bs >> 10) & 48u);
    u32 hi_m0  = ((bh >> 4) & 15u) | ((bm >> 2) & 48u);
    u32 hi_m1  = ((bh >> 12) & 15u) | ((bm >> 10) & 48u);
    u32 hi = (chunk >= 2u);
    *sc0 = hi ? hi_sc0 : lo_sc0;
    *sc1 = hi ? hi_sc1 : lo_sc1;
    *m0  = hi ? hi_m0  : lo_m0;
    *m1  = hi ? hi_m1  : lo_m1;
}
static inline float w12_dml_zip3_dot8_(
    u32x2 sm, u32 ex_raw, u32 pal_lo, u32 pal_hi,
    u32 w_lo, u32 w_hi, u32 b_sh,
    u32 n_esc, u32 esc_b, w12_dml_cu8_p esc_tile,
    f32x4 ba, f32x4 bb)
{
    u32 lo = (u32)__builtin_amdgcn_ds_bpermute((int)w_lo, (int)ex_raw);
    u32 hi = (u32)__builtin_amdgcn_ds_bpermute((int)w_hi, (int)ex_raw);
    u32 ex24 = __builtin_amdgcn_alignbit(hi, lo, b_sh);
    // 2x 1-cycle v_perm_b32 replacing 8x ds_bpermute LDS-crossbar palette lookups!
    u32 sel0 = (ex24 & 7u) | (((ex24 >> 3) & 7u) << 8) | (((ex24 >> 6) & 7u) << 16) | (((ex24 >> 9) & 7u) << 24);
    u32 sel1 = ((ex24 >> 12) & 7u) | (((ex24 >> 15) & 7u) << 8) | (((ex24 >> 18) & 7u) << 16) | (((ex24 >> 21) & 7u) << 24);
    u32 p0 = __builtin_amdgcn_perm(pal_hi, pal_lo, sel0);
    u32 p1 = __builtin_amdgcn_perm(pal_hi, pal_lo, sel1);
    u32 e0 = (p0 & 0xffu) << 23;
    u32 e1 = (p0 & 0xff00u) << 15;
    u32 e2 = (p0 & 0xff0000u) << 7;
    u32 e3 = (p0 >> 24) << 23;
    u32 e4 = (p1 & 0xffu) << 23;
    u32 e5 = (p1 & 0xff00u) << 15;
    u32 e6 = (p1 & 0xff0000u) << 7;
    u32 e7 = (p1 >> 24) << 23;
    if (__builtin_expect(n_esc != 0u, 0)) {
        u32 is7 = ex24 & (ex24 >> 1) & (ex24 >> 2) & 0x00249249u;
        if (__builtin_expect(n_esc <= 32u, 1)) {
            u32 m0 = (u32)__builtin_amdgcn_ballot_w32((is7 & 0x000001u) != 0u);
            u32 m1 = (u32)__builtin_amdgcn_ballot_w32((is7 & 0x000008u) != 0u);
            u32 m2 = (u32)__builtin_amdgcn_ballot_w32((is7 & 0x000040u) != 0u);
            u32 m3 = (u32)__builtin_amdgcn_ballot_w32((is7 & 0x000200u) != 0u);
            u32 m4 = (u32)__builtin_amdgcn_ballot_w32((is7 & 0x001000u) != 0u);
            u32 m5 = (u32)__builtin_amdgcn_ballot_w32((is7 & 0x008000u) != 0u);
            u32 m6 = (u32)__builtin_amdgcn_ballot_w32((is7 & 0x040000u) != 0u);
            u32 m7 = (u32)__builtin_amdgcn_ballot_w32((is7 & 0x200000u) != 0u);
            u32 c1 = (u32)__builtin_popcount(m0);
            u32 c2 = c1 + (u32)__builtin_popcount(m1);
            u32 c3 = c2 + (u32)__builtin_popcount(m2);
            u32 c4 = c3 + (u32)__builtin_popcount(m3);
            u32 c5 = c4 + (u32)__builtin_popcount(m4);
            u32 c6 = c5 + (u32)__builtin_popcount(m5);
            u32 c7 = c6 + (u32)__builtin_popcount(m6);
            u32 r0 = (u32)__builtin_amdgcn_ds_bpermute((int)((__builtin_amdgcn_mbcnt_lo(m0, 0u) & 31u) * 4u), (int)esc_b);
            u32 r1 = (u32)__builtin_amdgcn_ds_bpermute((int)((__builtin_amdgcn_mbcnt_lo(m1, c1) & 31u) * 4u), (int)esc_b);
            u32 r2 = (u32)__builtin_amdgcn_ds_bpermute((int)((__builtin_amdgcn_mbcnt_lo(m2, c2) & 31u) * 4u), (int)esc_b);
            u32 r3 = (u32)__builtin_amdgcn_ds_bpermute((int)((__builtin_amdgcn_mbcnt_lo(m3, c3) & 31u) * 4u), (int)esc_b);
            u32 r4 = (u32)__builtin_amdgcn_ds_bpermute((int)((__builtin_amdgcn_mbcnt_lo(m4, c4) & 31u) * 4u), (int)esc_b);
            u32 r5 = (u32)__builtin_amdgcn_ds_bpermute((int)((__builtin_amdgcn_mbcnt_lo(m5, c5) & 31u) * 4u), (int)esc_b);
            u32 r6 = (u32)__builtin_amdgcn_ds_bpermute((int)((__builtin_amdgcn_mbcnt_lo(m6, c6) & 31u) * 4u), (int)esc_b);
            u32 r7 = (u32)__builtin_amdgcn_ds_bpermute((int)((__builtin_amdgcn_mbcnt_lo(m7, c7) & 31u) * 4u), (int)esc_b);
            e0 = (is7 & 0x000001u) ? (r0 << 23) : e0;
            e1 = (is7 & 0x000008u) ? (r1 << 23) : e1;
            e2 = (is7 & 0x000040u) ? (r2 << 23) : e2;
            e3 = (is7 & 0x000200u) ? (r3 << 23) : e3;
            e4 = (is7 & 0x001000u) ? (r4 << 23) : e4;
            e5 = (is7 & 0x008000u) ? (r5 << 23) : e5;
            e6 = (is7 & 0x040000u) ? (r6 << 23) : e6;
            e7 = (is7 & 0x200000u) ? (r7 << 23) : e7;
        } else {
            u32 cur = 0u, m;
            m = (u32)__builtin_amdgcn_ballot_w32((is7 & 0x000001u) != 0u);
            if (m) { if (is7 & 0x000001u) e0 = ((u32)esc_tile[__builtin_amdgcn_mbcnt_lo(m, cur)]) << 23; cur += (u32)__builtin_popcount(m); }
            m = (u32)__builtin_amdgcn_ballot_w32((is7 & 0x000008u) != 0u);
            if (m) { if (is7 & 0x000008u) e1 = ((u32)esc_tile[__builtin_amdgcn_mbcnt_lo(m, cur)]) << 23; cur += (u32)__builtin_popcount(m); }
            m = (u32)__builtin_amdgcn_ballot_w32((is7 & 0x000040u) != 0u);
            if (m) { if (is7 & 0x000040u) e2 = ((u32)esc_tile[__builtin_amdgcn_mbcnt_lo(m, cur)]) << 23; cur += (u32)__builtin_popcount(m); }
            m = (u32)__builtin_amdgcn_ballot_w32((is7 & 0x000200u) != 0u);
            if (m) { if (is7 & 0x000200u) e3 = ((u32)esc_tile[__builtin_amdgcn_mbcnt_lo(m, cur)]) << 23; cur += (u32)__builtin_popcount(m); }
            m = (u32)__builtin_amdgcn_ballot_w32((is7 & 0x001000u) != 0u);
            if (m) { if (is7 & 0x001000u) e4 = ((u32)esc_tile[__builtin_amdgcn_mbcnt_lo(m, cur)]) << 23; cur += (u32)__builtin_popcount(m); }
            m = (u32)__builtin_amdgcn_ballot_w32((is7 & 0x008000u) != 0u);
            if (m) { if (is7 & 0x008000u) e5 = ((u32)esc_tile[__builtin_amdgcn_mbcnt_lo(m, cur)]) << 23; cur += (u32)__builtin_popcount(m); }
            m = (u32)__builtin_amdgcn_ballot_w32((is7 & 0x040000u) != 0u);
            if (m) { if (is7 & 0x040000u) e6 = ((u32)esc_tile[__builtin_amdgcn_mbcnt_lo(m, cur)]) << 23; cur += (u32)__builtin_popcount(m); }
            m = (u32)__builtin_amdgcn_ballot_w32((is7 & 0x200000u) != 0u);
            if (m) { if (is7 & 0x200000u) e7 = ((u32)esc_tile[__builtin_amdgcn_mbcnt_lo(m, cur)]) << 23; cur += (u32)__builtin_popcount(m); }
        }
    }
    u32 s0 = sm[0], s1 = sm[1];
    u32 f0 = e0 | ((s0 << 24) & 0x80000000u) | ((s0 & 0x7fu) << 16);
    u32 f1 = e1 | ((s0 << 16) & 0x80000000u) | ((s0 << 8) & 0x007f0000u);
    u32 f2 = e2 | ((s0 << 8)  & 0x80000000u) | (s0 & 0x007f0000u);
    u32 f3 = e3 | (s0         & 0x80000000u) | ((s0 >> 8) & 0x007f0000u);
    float r = u32_as_f32_(f0) * ba[0] + u32_as_f32_(f1) * ba[1]
            + u32_as_f32_(f2) * ba[2] + u32_as_f32_(f3) * ba[3];
    u32 f4 = e4 | ((s1 << 24) & 0x80000000u) | ((s1 & 0x7fu) << 16);
    u32 f5 = e5 | ((s1 << 16) & 0x80000000u) | ((s1 << 8) & 0x007f0000u);
    u32 f6 = e6 | ((s1 << 8)  & 0x80000000u) | (s1 & 0x007f0000u);
    u32 f7 = e7 | (s1         & 0x80000000u) | ((s1 >> 8) & 0x007f0000u);
    return r + u32_as_f32_(f4) * bb[0] + u32_as_f32_(f5) * bb[1]
             + u32_as_f32_(f6) * bb[2] + u32_as_f32_(f7) * bb[3];
}
""")

    # -------------------------------------------------------------------------
    # 1A) MoE Gate+Up+SwiGLU Q8_0 (k == 2048, n_tokens == 1, n_slots <= 65535):
    #     - 8 KiB conflict-free XOR-swizzled lds_b[512] (sw(i) = i ^ ((i>>3)&7))
    #     - Decoupled lgkmcnt (LDS b) vs vmcnt (SLC=1 weight prefetch) -> TRUE vmcnt(4) overlap!
    #     - 2D grid (gx=grid_for(n,4), gy=n_slots): 0 prologue divisions!
    #     - 2-half v0/v1 staging (~46 VGPRs -> 16 waves/SIMD = 32 waves/CU!) + DPP reduce!
    # -------------------------------------------------------------------------
    # -------------------------------------------------------------------------
    # 2A) MoE Down + Prob Weighting + Slot Reduction Q8_0 (k == 512, n >= 256):
    #     - Replaces DLC=1 k_mm_id_down_wsum_r2_q8_0_nt with safe SLC=1, DLC=0!
    #     - 32 lanes/row (100% contiguous 544B bursts), 2 rows/warp (shared bf + bs128), bx=64 -> gx=512!
    #     - 2 scalar buffer descriptors r0/r1 (zero a_nb1 stride limit, invariant off_d/off_q)!
    #     - Continuous 1-slot-ahead VMEM-FIFO [W_c, B_c, W_n] -> s_waitcnt vmcnt(4) across all slots!
    # -------------------------------------------------------------------------
    # k_mm_id_down_wsum_r2_q8_0_slc removed (-1; routed to universal k_moe_down_wsum_m1_q8_0)

    # -------------------------------------------------------------------------
    # 2C) Software-Pipelined SLC=1 MoE Down+WSum K-Quants (Q4_K, Q5_K, Q6_K; k == 512, bx=64 -> gx=512!):
    #     - Adds MISSING SLC=1 for Q4_K + upgrades Wave-7 Q5_K/Q6_K with 1-slot-ahead VMEM-FIFO pipeline!
    #     - Branchless scale unpack + DPP-16 reduce + zero flat_*!
    # k_mm_id_down_wsum_r2_{q4_k,q5_k,q6_k}_slc removed (superseded by k_moe_down_wsum_m1_*; q8_0 kept!)

    # k_mv_sk4_p_hc_down_q8_0_slc removed (unused)

    # -------------------------------------------------------------------------
    # 4) 40-CU Persistent ZipBF16-3 MoE Router + 0-Barrier 1-Warp Top-K Megakernel
    #    (fuse_kind 34, k == 2048, 8 <= n_exp <= 256, 1 <= k_top <= 16):
    #    - gx = min(40, n_exp), bx = 512 (16 warps/WG = 8 warp pairs = 2 warps/row for 6-7 contiguous rows!)
    #    - 6.4x fewer contending atomics (40 vs 256!) & 6.4x less b global traffic (8 KiB 0-BC lds_b[512]!)
    #    - All 4 tiles/warp issued upfront in ONE SLC=1 burst + skips esc_row loads when ne == 0!
    #    - Zero-barrier 1-warp w12_dml_ld_glc_f32x8_ Softmax + exact tie-broken Top-K epilogue!
    # -------------------------------------------------------------------------
    w12_router_z3_params = [
        "w12_dml_cu8_p zbuf", "w12_dml_cu8_p b", "w12_dml_f32_p logits",
        "w12_dml_i32_p idx_dst", "w12_dml_f32_p probs_dst", "w12_dml_u32_p sync",
        "u32 n_exp", "u32 k", "u32 k_top", "u32 num_wgs",
        "float sm_scale", "float clamp_min", "float clamp_max",
        "u64 row_stride", "u64 esc_off_byte", "u64 esc_dat_byte"
    ]
    out.append(emit_kernel("k_mega_moe_router_zip3_40cu_k2048_slc", w12_router_z3_params, r"""
    __attribute__((address_space(3), aligned(16))) static f32x4 lds_b[512];
    __attribute__((address_space(3), aligned(16))) static float lds_r[16];
    __attribute__((address_space(3))) static u32 lds_last;
    const u32 tid  = LID_X();
    const u32 lane = tid & 31u;
    const u32 wid  = uni_u32_(tid >> 5);
    const u32 wg   = uni_u32_(WG_X());

    // Cooperative 0-bank-conflict load of all 2048 floats (512 f32x4) of b into LDS ONCE per CU!
    {
        w12_dml_cf32x4_p bv = (w12_dml_cf32x4_p)b;
        lds_b[tid ^ ((tid >> 3) & 1u)] = bv[tid];
    }
    const u32 r_start = uni_u32_((wg * n_exp) / num_wgs);
    const u32 r_end   = uni_u32_(((wg + 1u) * n_exp) / num_wgs);
    const u32 r_cnt   = uni_u32_(r_end - r_start);
    const u32 pair    = uni_u32_(wid >> 1);
    const u32 half_w  = uni_u32_(wid & 1u);
    const bool active_r = (pair < r_cnt);

    // Issue ALL tile + metadata + palette DRAM loads BEFORE the lds_b BARRIER() so DRAM latency overlaps!
    const u32 row   = uni_u32_(r_start + pair);
    const u32 s_rot = uni_u32_((row * 3u) & 7u);
    const u32 s0    = uni_u32_((half_w + s_rot) & 7u);
    const u32 s1    = uni_u32_((s0 + 2u) & 7u);
    const u32 s2    = uni_u32_((s0 + 4u) & 7u);
    const u32 s3    = uni_u32_((s0 + 6u) & 7u);
    const u32 sm_off = lane * 8u;
    const u32 ex_off = (lane < 24u) ? (256u + lane * 4u) : 256u;
    u32x2 sm0 = {0u, 0u}, sm1 = {0u, 0u}, sm2 = {0u, 0u}, sm3 = {0u, 0u};
    u32 ex0 = 0u, ex1 = 0u, ex2 = 0u, ex3 = 0u, pal_b = 0u, row_ebase = 0u, ro_v = 0u;
    w12_dml_cu16_p rel_off = (w12_dml_cu16_p)(zbuf + esc_off_byte + (u64)n_exp * 4u) + (u64)row * 9u;
    if (active_r) {
        w12_dml_cu8_p arow = zbuf + 256u + (u64)row * row_stride;
        __amdgpu_buffer_rsrc_t rr = w12_dml_buf_rsrc_(arow, 2816u);
        u32 o0 = s0 * 352u, o1 = s1 * 352u, o2 = s2 * 352u, o3 = s3 * 352u;
        sm0 = w12_dml_ld_slc_b64_(rr, o0 + sm_off);
        ex0 = w12_dml_ld_slc_b32_(rr, o0 + ex_off);
        sm1 = w12_dml_ld_slc_b64_(rr, o1 + sm_off);
        ex1 = w12_dml_ld_slc_b32_(rr, o1 + ex_off);
        sm2 = w12_dml_ld_slc_b64_(rr, o2 + sm_off);
        ex2 = w12_dml_ld_slc_b32_(rr, o2 + ex_off);
        sm3 = w12_dml_ld_slc_b64_(rr, o3 + sm_off);
        ex3 = w12_dml_ld_slc_b32_(rr, o3 + ex_off);
        pal_b = ((lane < 8u) ? ((w12_dml_cu32_p)zbuf)[lane] : 0u) >> 23;
        row_ebase = ((w12_dml_cu32_p)(zbuf + esc_off_byte))[row];
        ro_v = (lane <= 8u) ? (u32)rel_off[lane] : 0u;
    }
    BARRIER();

    if (active_r) {
        const u32 pal_lo = ((u32)__builtin_amdgcn_readlane((int)pal_b, 0)      )
                         | ((u32)__builtin_amdgcn_readlane((int)pal_b, 1) <<  8)
                         | ((u32)__builtin_amdgcn_readlane((int)pal_b, 2) << 16)
                         | ((u32)__builtin_amdgcn_readlane((int)pal_b, 3) << 24);
        const u32 pal_hi = ((u32)__builtin_amdgcn_readlane((int)pal_b, 4)      )
                         | ((u32)__builtin_amdgcn_readlane((int)pal_b, 5) <<  8)
                         | ((u32)__builtin_amdgcn_readlane((int)pal_b, 6) << 16)
                         | ((u32)__builtin_amdgcn_readlane((int)pal_b, 7) << 24);

        const u32 eo0 = (u32)__builtin_amdgcn_readlane((int)ro_v, (int)s0);
        const u32 ne0 = (u32)__builtin_amdgcn_readlane((int)ro_v, (int)(s0 + 1u)) - eo0;
        const u32 eo1 = (u32)__builtin_amdgcn_readlane((int)ro_v, (int)s1);
        const u32 ne1 = (u32)__builtin_amdgcn_readlane((int)ro_v, (int)(s1 + 1u)) - eo1;
        const u32 eo2 = (u32)__builtin_amdgcn_readlane((int)ro_v, (int)s2);
        const u32 ne2 = (u32)__builtin_amdgcn_readlane((int)ro_v, (int)(s2 + 1u)) - eo2;
        const u32 eo3 = (u32)__builtin_amdgcn_readlane((int)ro_v, (int)s3);
        const u32 ne3 = (u32)__builtin_amdgcn_readlane((int)ro_v, (int)(s3 + 1u)) - eo3;
        w12_dml_cu8_p esc_row = zbuf + esc_dat_byte + (u64)row_ebase;
        u32 eb0 = ne0 ? (u32)esc_row[(lane < ne0) ? (eo0 + lane) : eo0] : 0u;
        u32 eb1 = ne1 ? (u32)esc_row[(lane < ne1) ? (eo1 + lane) : eo1] : 0u;
        u32 eb2 = ne2 ? (u32)esc_row[(lane < ne2) ? (eo2 + lane) : eo2] : 0u;
        u32 eb3 = ne3 ? (u32)esc_row[(lane < ne3) ? (eo3 + lane) : eo3] : 0u;

        const u32 w_lo = ((lane * 3u) >> 2) * 4u;
        const u32 w_hi = (w_lo < 92u) ? (w_lo + 4u) : 92u;
        const u32 b_sh = ((lane * 3u) & 3u) * 8u;
        float acc = 0.0f;
        {
            u32 bi = (s0 * 32u + lane) * 2u; u32 sw = (bi >> 3) & 1u;
            acc += w12_dml_zip3_dot8_(sm0, ex0, pal_lo, pal_hi, w_lo, w_hi, b_sh, ne0, eb0, esc_row + eo0, lds_b[bi ^ sw], lds_b[(bi + 1u) ^ sw]);
        }
        {
            u32 bi = (s1 * 32u + lane) * 2u; u32 sw = (bi >> 3) & 1u;
            acc += w12_dml_zip3_dot8_(sm1, ex1, pal_lo, pal_hi, w_lo, w_hi, b_sh, ne1, eb1, esc_row + eo1, lds_b[bi ^ sw], lds_b[(bi + 1u) ^ sw]);
        }
        {
            u32 bi = (s2 * 32u + lane) * 2u; u32 sw = (bi >> 3) & 1u;
            acc += w12_dml_zip3_dot8_(sm2, ex2, pal_lo, pal_hi, w_lo, w_hi, b_sh, ne2, eb2, esc_row + eo2, lds_b[bi ^ sw], lds_b[(bi + 1u) ^ sw]);
        }
        {
            u32 bi = (s3 * 32u + lane) * 2u; u32 sw = (bi >> 3) & 1u;
            acc += w12_dml_zip3_dot8_(sm3, ex3, pal_lo, pal_hi, w_lo, w_hi, b_sh, ne3, eb3, esc_row + eo3, lds_b[bi ^ sw], lds_b[(bi + 1u) ^ sw]);
        }
        float ws = w9a_warp_sum_dpp_(acc);
        if (lane == 0u) lds_r[wid] = ws;
    }
    BARRIER();
    // All r_cnt <= 7 rows written in parallel by warp 0 threads 0..r_cnt-1, then single atomic!
    if (tid < r_cnt) {
        logits[r_start + tid] = lds_r[tid * 2u] + lds_r[tid * 2u + 1u];
    }
    if (tid == 0u) {
        __atomic_thread_fence(__ATOMIC_RELEASE);
        u32 old = __atomic_fetch_add(sync, 1u, __ATOMIC_ACQ_REL);
        lds_last = (old == num_wgs - 1u) ? 1u : 0u;
    }
    BARRIER();
    if (!lds_last || wid != 0u) return;

    // Last-arriving WG warp 0: ZERO-barrier 1-warp exact Softmax + Top-K + Clamp + Renorm!
    const u32 base = lane * 8u;
    float v0, v1, v2, v3, v4, v5, v6, v7;
    if (base + 7u < n_exp && (((u64)logits) & 15u) == 0u) {
        f32x4 la, lb;
        w12_dml_ld_glc_f32x8_(logits + base, &la, &lb);
        v0 = la[0] * sm_scale; v1 = la[1] * sm_scale; v2 = la[2] * sm_scale; v3 = la[3] * sm_scale;
        v4 = lb[0] * sm_scale; v5 = lb[1] * sm_scale; v6 = lb[2] * sm_scale; v7 = lb[3] * sm_scale;
    } else {
        float r0 = (base + 0u < n_exp) ? w12_dml_ld_glc_f32_nowait_(logits + base + 0u) : neg_inf_f();
        float r1 = (base + 1u < n_exp) ? w12_dml_ld_glc_f32_nowait_(logits + base + 1u) : neg_inf_f();
        float r2 = (base + 2u < n_exp) ? w12_dml_ld_glc_f32_nowait_(logits + base + 2u) : neg_inf_f();
        float r3 = (base + 3u < n_exp) ? w12_dml_ld_glc_f32_nowait_(logits + base + 3u) : neg_inf_f();
        float r4 = (base + 4u < n_exp) ? w12_dml_ld_glc_f32_nowait_(logits + base + 4u) : neg_inf_f();
        float r5 = (base + 5u < n_exp) ? w12_dml_ld_glc_f32_nowait_(logits + base + 5u) : neg_inf_f();
        float r6 = (base + 6u < n_exp) ? w12_dml_ld_glc_f32_nowait_(logits + base + 6u) : neg_inf_f();
        float r7 = (base + 7u < n_exp) ? w12_dml_ld_glc_f32_nowait_(logits + base + 7u) : neg_inf_f();
        __asm__ volatile("s_waitcnt vmcnt(0)" ::: "memory");
        v0 = (base + 0u < n_exp) ? (r0 * sm_scale) : neg_inf_f();
        v1 = (base + 1u < n_exp) ? (r1 * sm_scale) : neg_inf_f();
        v2 = (base + 2u < n_exp) ? (r2 * sm_scale) : neg_inf_f();
        v3 = (base + 3u < n_exp) ? (r3 * sm_scale) : neg_inf_f();
        v4 = (base + 4u < n_exp) ? (r4 * sm_scale) : neg_inf_f();
        v5 = (base + 5u < n_exp) ? (r5 * sm_scale) : neg_inf_f();
        v6 = (base + 6u < n_exp) ? (r6 * sm_scale) : neg_inf_f();
        v7 = (base + 7u < n_exp) ? (r7 * sm_scale) : neg_inf_f();
    }
    float gmax = w9a_warp_max_dpp_(fmax_hw_(fmax_hw_(fmax_hw_(v0, v1), fmax_hw_(v2, v3)),
                                            fmax_hw_(fmax_hw_(v4, v5), fmax_hw_(v6, v7))));
    float e0 = (base + 0u < n_exp && v0 > neg_inf_f()) ? fast_expf_(v0 - gmax) : 0.0f;
    float e1 = (base + 1u < n_exp && v1 > neg_inf_f()) ? fast_expf_(v1 - gmax) : 0.0f;
    float e2 = (base + 2u < n_exp && v2 > neg_inf_f()) ? fast_expf_(v2 - gmax) : 0.0f;
    float e3 = (base + 3u < n_exp && v3 > neg_inf_f()) ? fast_expf_(v3 - gmax) : 0.0f;
    float e4 = (base + 4u < n_exp && v4 > neg_inf_f()) ? fast_expf_(v4 - gmax) : 0.0f;
    float e5 = (base + 5u < n_exp && v5 > neg_inf_f()) ? fast_expf_(v5 - gmax) : 0.0f;
    float e6 = (base + 6u < n_exp && v6 > neg_inf_f()) ? fast_expf_(v6 - gmax) : 0.0f;
    float e7 = (base + 7u < n_exp && v7 > neg_inf_f()) ? fast_expf_(v7 - gmax) : 0.0f;
    float gsum = w9a_warp_sum_dpp_(((e0 + e1) + (e2 + e3)) + ((e4 + e5) + (e6 + e7)));
    float inv_g = (gsum > 0.0f) ? (1.0f / gsum) : 0.0f;
    v0 = (base + 0u < n_exp && gsum > 0.0f) ? (e0 * inv_g) : neg_inf_f();
    v1 = (base + 1u < n_exp && gsum > 0.0f) ? (e1 * inv_g) : neg_inf_f();
    v2 = (base + 2u < n_exp && gsum > 0.0f) ? (e2 * inv_g) : neg_inf_f();
    v3 = (base + 3u < n_exp && gsum > 0.0f) ? (e3 * inv_g) : neg_inf_f();
    v4 = (base + 4u < n_exp && gsum > 0.0f) ? (e4 * inv_g) : neg_inf_f();
    v5 = (base + 5u < n_exp && gsum > 0.0f) ? (e5 * inv_g) : neg_inf_f();
    v6 = (base + 6u < n_exp && gsum > 0.0f) ? (e6 * inv_g) : neg_inf_f();
    v7 = (base + 7u < n_exp && gsum > 0.0f) ? (e7 * inv_g) : neg_inf_f();

    float lm = v0; u32 li = base;
    if (v1 > lm) { lm = v1; li = base + 1u; }
    if (v2 > lm) { lm = v2; li = base + 2u; }
    if (v3 > lm) { lm = v3; li = base + 3u; }
    if (v4 > lm) { lm = v4; li = base + 4u; }
    if (v5 > lm) { lm = v5; li = base + 5u; }
    if (v6 > lm) { lm = v6; li = base + 6u; }
    if (v7 > lm) { lm = v7; li = base + 7u; }

    float out_v = 0.0f;
    u32   out_i = 0u;
    float psum  = 0.0f;
    for (u32 kt = 0u; kt < k_top; ++kt) {
        float gbv = w9a_warp_max_dpp_(lm);
        u32 mask = (u32)__builtin_amdgcn_ballot_w32(lm == gbv && li < n_exp);
        u32 win_lane = mask ? (u32)__builtin_ctz(mask) : 0u;
        u32 bi = (u32)__builtin_amdgcn_readlane((int)li, (int)win_lane);
        if (bi >= n_exp) bi = kt % n_exp;
        float gv = (gbv > neg_inf_f()) ? gbv : 0.0f;
        if (lane == kt) { out_v = gv; out_i = bi; }
        psum += gv;
        if (lane == win_lane && base < n_exp) {
            u32 off = bi - base;
            if      (off == 0u) v0 = neg_inf_f();
            else if (off == 1u) v1 = neg_inf_f();
            else if (off == 2u) v2 = neg_inf_f();
            else if (off == 3u) v3 = neg_inf_f();
            else if (off == 4u) v4 = neg_inf_f();
            else if (off == 5u) v5 = neg_inf_f();
            else if (off == 6u) v6 = neg_inf_f();
            else                v7 = neg_inf_f();
            lm = v0; li = base;
            if (v1 > lm) { lm = v1; li = base + 1u; }
            if (v2 > lm) { lm = v2; li = base + 2u; }
            if (v3 > lm) { lm = v3; li = base + 3u; }
            if (v4 > lm) { lm = v4; li = base + 4u; }
            if (v5 > lm) { lm = v5; li = base + 5u; }
            if (v6 > lm) { lm = v6; li = base + 6u; }
            if (v7 > lm) { lm = v7; li = base + 7u; }
        }
    }
    float denom = psum;
    if (denom < clamp_min) denom = clamp_min;
    if (denom > clamp_max) denom = clamp_max;
    float inv = (denom > 0.0f) ? (1.0f / denom) : 0.0f;
    if (lane < k_top) {
        idx_dst[lane] = (i32)out_i;
        probs_dst[lane] = out_v * inv;
    }
    if (lane == 0u) {
        __atomic_store_n(sync, 0u, __ATOMIC_RELAXED);
        __atomic_thread_fence(__ATOMIC_RELEASE);
    }
""", attrs="amdgpu_flat_work_group_size(512, 512)"))


    return out

# === WAVE-12 (23_layout_transpose_repeat_norms) KERNELS END ===




# Legacy emit_w12_03_moe_pp512_low_avgt_kernels removed (-11; superseded by Wave 14 k_moe_wmma_64_* + k_moe_group_single)

def emit_w12_04_moe_large_ubatch_kernels():
    out = []

    # Strictly additive, w12_moe_-prefixed helpers (0 flat_* via address_space(1), safe SLC=1/DLC=0 buffer loads)
    out.append(r"""
typedef const __attribute__((address_space(1))) u8 *  w12_moe_cptr_t;
typedef __attribute__((address_space(1))) u8 *        w12_moe_ptr_t;
typedef const __attribute__((address_space(1))) u32 * w12_moe_cu32p_t;
typedef __attribute__((address_space(1))) u32 *       w12_moe_u32p_t;
typedef u32x2 w12_moe_u32x2_u __attribute__((aligned(1)));

static inline __amdgpu_buffer_rsrc_t w12_moe_buf_rsrc_(w12_moe_cptr_t p, u32 nbytes) {
    return __builtin_amdgcn_make_buffer_rsrc((__attribute__((address_space(1))) void *)(u64)p, (short)0, (int)nbytes, 0x31004000);
}
static inline u32x4 w12_moe_ld_slc_b128_(__amdgpu_buffer_rsrc_t r, u32 off) {
    return (u32x4)__builtin_amdgcn_raw_buffer_load_b128(r, (int)off, 0, 2);
}
static inline u32x2 w12_moe_ld_slc_b64_(__amdgpu_buffer_rsrc_t r, u32 off) {
    return (u32x2)__builtin_amdgcn_raw_buffer_load_b64(r, (int)off, 0, 2);
}
static inline u16 w12_moe_ld_slc_b16_(__amdgpu_buffer_rsrc_t r, u32 off) {
    return (u16)__builtin_amdgcn_raw_buffer_load_b16(r, (int)off, 0, 2);
}
static inline i16x16 w12_moe_lds_load_i16x16_bk32_s_(const __attribute__((address_space(3))) f16 * base, u32 r, u32 ks) {
    const u32 sw = (r >> 1) & 3u;
    const u32 c0 = (ks >> 3) ^ sw;
    const u32 c1 = ((ks >> 3) + 1u) ^ sw;
    u32x4 lo = *(const __attribute__((address_space(3))) u32x4 *)(base + r * 32u + c0 * 8u);
    u32x4 hi = *(const __attribute__((address_space(3))) u32x4 *)(base + r * 32u + c1 * 8u);
    union { u32 u[8]; i16x16 v; } res;
    res.u[0] = lo[0]; res.u[1] = lo[1]; res.u[2] = lo[2]; res.u[3] = lo[3];
    res.u[4] = hi[0]; res.u[5] = hi[1]; res.u[6] = hi[2]; res.u[7] = hi[3];
    return res.v;
}
static inline u32x2 w12_moe_pack_q6k_(u32 u, f16x2 d2) {
    f16x2 off = {(f16)-1056.0f, (f16)-1056.0f};
    union { u32 u; f16x2 f; } ua, ub;
    ua.u = __builtin_amdgcn_perm(0x64006400u, u, 0x05010500u);
    ub.u = __builtin_amdgcn_perm(0x64006400u, u, 0x05030502u);
    ua.f = (ua.f + off) * d2;
    ub.f = (ub.f + off) * d2;
    return (u32x2){ua.u, ub.u};
}
static inline u32 w12_moe_warp_scan_inc_u32_(u32 v, u32 lane) {
    /* Zero-ds_bpermute DPP wave inclusive scan (4 VALU + 1 SALU readlane, 0 LDS) */
    v += (u32)__builtin_amdgcn_update_dpp(0, (int)v, 0x111, 0xf, 0xf, true);  /* row_shr:1 */
    v += (u32)__builtin_amdgcn_update_dpp(0, (int)v, 0x112, 0xf, 0xf, true);  /* row_shr:2 */
    v += (u32)__builtin_amdgcn_update_dpp(0, (int)v, 0x114, 0xf, 0xf, true);  /* row_shr:4 */
    v += (u32)__builtin_amdgcn_update_dpp(0, (int)v, 0x118, 0xf, 0xf, true);  /* row_shr:8 */
    u32 lo = (u32)__builtin_amdgcn_readlane((int)v, 15);
    return (lane >= 16u) ? (v + lo) : v;
}
""")

    # -------------------------------------------------------------------------
    # 1. Multi-Wave (8 rows/WG, bx=256) 100%-Coalesced MoE Router Top-K F32
    # -------------------------------------------------------------------------
    out.append(emit_kernel("k_moe_router_topk_batch_f32",
        ["w12_moe_cptr_t logits", "w12_moe_cptr_t bias", "w12_moe_ptr_t idx_dst", "w12_moe_ptr_t probs_dst",
         "u32 n_exp", "u32 k_top", "u32 n_rows", "float sm_scale", "float clamp_min", "float clamp_max",
         "u64 l_nb1", "u64 i_nb1", "u64 p_nb1"], r"""
    const u32 tid  = LID_X();
    const u32 wid  = uni_u32_(tid >> 5);
    const u32 lane = tid & 31u;
    const u32 row  = uni_u32_(WG_X() * 8u + wid);
    if (row >= n_rows) return;
    const __attribute__((address_space(1))) float * lr = (const __attribute__((address_space(1))) float *)(logits + (u64)row * l_nb1);
    const __attribute__((address_space(1))) float * br = (const __attribute__((address_space(1))) float *)bias;
    __attribute__((address_space(1))) i32 * ir   = (__attribute__((address_space(1))) i32 *)(idx_dst + (u64)row * i_nb1);
    __attribute__((address_space(1))) float * pr = (__attribute__((address_space(1))) float *)(probs_dst + (u64)row * p_nb1);
    const u32 b_lo = lane * 4u;
    const u32 b_hi = 128u + lane * 4u;
    const bool pre_sm = (clamp_min >= 0.0f);
    float v0, v1, v2, v3, v4, v5, v6, v7;
    if ((n_exp & 3u) == 0u && (((u64)lr) & 15u) == 0u) {
        if (b_lo < n_exp) {
            f32x4 a = *(const __attribute__((address_space(1))) f32x4 *)(lr + b_lo);
            if (br) {
                if ((((u64)br) & 15u) == 0u) a += *(const __attribute__((address_space(1))) f32x4 *)(br + b_lo);
                else { a[0]+=br[b_lo+0u]; a[1]+=br[b_lo+1u]; a[2]+=br[b_lo+2u]; a[3]+=br[b_lo+3u]; }
            }
            v0 = a[0]; v1 = a[1]; v2 = a[2]; v3 = a[3];
        } else {
            v0 = neg_inf_f(); v1 = neg_inf_f(); v2 = neg_inf_f(); v3 = neg_inf_f();
        }
        if (b_hi < n_exp) {
            f32x4 b = *(const __attribute__((address_space(1))) f32x4 *)(lr + b_hi);
            if (br) {
                if ((((u64)br) & 15u) == 0u) b += *(const __attribute__((address_space(1))) f32x4 *)(br + b_hi);
                else { b[0]+=br[b_hi+0u]; b[1]+=br[b_hi+1u]; b[2]+=br[b_hi+2u]; b[3]+=br[b_hi+3u]; }
            }
            v4 = b[0]; v5 = b[1]; v6 = b[2]; v7 = b[3];
        } else {
            v4 = neg_inf_f(); v5 = neg_inf_f(); v6 = neg_inf_f(); v7 = neg_inf_f();
        }
    } else {
        v0 = (b_lo + 0u < n_exp) ? (lr[b_lo + 0u] + (br ? br[b_lo + 0u] : 0.0f)) : neg_inf_f();
        v1 = (b_lo + 1u < n_exp) ? (lr[b_lo + 1u] + (br ? br[b_lo + 1u] : 0.0f)) : neg_inf_f();
        v2 = (b_lo + 2u < n_exp) ? (lr[b_lo + 2u] + (br ? br[b_lo + 2u] : 0.0f)) : neg_inf_f();
        v3 = (b_lo + 3u < n_exp) ? (lr[b_lo + 3u] + (br ? br[b_lo + 3u] : 0.0f)) : neg_inf_f();
        v4 = (b_hi + 0u < n_exp) ? (lr[b_hi + 0u] + (br ? br[b_hi + 0u] : 0.0f)) : neg_inf_f();
        v5 = (b_hi + 1u < n_exp) ? (lr[b_hi + 1u] + (br ? br[b_hi + 1u] : 0.0f)) : neg_inf_f();
        v6 = (b_hi + 2u < n_exp) ? (lr[b_hi + 2u] + (br ? br[b_hi + 2u] : 0.0f)) : neg_inf_f();
        v7 = (b_hi + 3u < n_exp) ? (lr[b_hi + 3u] + (br ? br[b_hi + 3u] : 0.0f)) : neg_inf_f();
    }
    if (pre_sm) {
        if (b_lo + 0u < n_exp) v0 *= sm_scale;
        if (b_lo + 1u < n_exp) v1 *= sm_scale;
        if (b_lo + 2u < n_exp) v2 *= sm_scale;
        if (b_lo + 3u < n_exp) v3 *= sm_scale;
        if (b_hi + 0u < n_exp) v4 *= sm_scale;
        if (b_hi + 1u < n_exp) v5 *= sm_scale;
        if (b_hi + 2u < n_exp) v6 *= sm_scale;
        if (b_hi + 3u < n_exp) v7 *= sm_scale;
        float m01 = v0 > v1 ? v0 : v1, m23 = v2 > v3 ? v2 : v3;
        float m45 = v4 > v5 ? v4 : v5, m67 = v6 > v7 ? v6 : v7;
        float lmax = m01 > m23 ? m01 : m23;
        float rmax = m45 > m67 ? m45 : m67;
        float gmax = w9a_warp_max_dpp_(lmax > rmax ? lmax : rmax);
        float e0 = (b_lo + 0u < n_exp && v0 > neg_inf_f()) ? fast_expf_(v0 - gmax) : 0.0f;
        float e1 = (b_lo + 1u < n_exp && v1 > neg_inf_f()) ? fast_expf_(v1 - gmax) : 0.0f;
        float e2 = (b_lo + 2u < n_exp && v2 > neg_inf_f()) ? fast_expf_(v2 - gmax) : 0.0f;
        float e3 = (b_lo + 3u < n_exp && v3 > neg_inf_f()) ? fast_expf_(v3 - gmax) : 0.0f;
        float e4 = (b_hi + 0u < n_exp && v4 > neg_inf_f()) ? fast_expf_(v4 - gmax) : 0.0f;
        float e5 = (b_hi + 1u < n_exp && v5 > neg_inf_f()) ? fast_expf_(v5 - gmax) : 0.0f;
        float e6 = (b_hi + 2u < n_exp && v6 > neg_inf_f()) ? fast_expf_(v6 - gmax) : 0.0f;
        float e7 = (b_hi + 3u < n_exp && v7 > neg_inf_f()) ? fast_expf_(v7 - gmax) : 0.0f;
        float gsum = w9a_warp_sum_dpp_(((e0 + e1) + (e2 + e3)) + ((e4 + e5) + (e6 + e7)));
        float inv_g = (gsum > 0.0f) ? (1.0f / gsum) : 0.0f;
        v0 = (b_lo + 0u < n_exp && gsum > 0.0f) ? (e0 * inv_g) : neg_inf_f();
        v1 = (b_lo + 1u < n_exp && gsum > 0.0f) ? (e1 * inv_g) : neg_inf_f();
        v2 = (b_lo + 2u < n_exp && gsum > 0.0f) ? (e2 * inv_g) : neg_inf_f();
        v3 = (b_lo + 3u < n_exp && gsum > 0.0f) ? (e3 * inv_g) : neg_inf_f();
        v4 = (b_hi + 0u < n_exp && gsum > 0.0f) ? (e4 * inv_g) : neg_inf_f();
        v5 = (b_hi + 1u < n_exp && gsum > 0.0f) ? (e5 * inv_g) : neg_inf_f();
        v6 = (b_hi + 2u < n_exp && gsum > 0.0f) ? (e6 * inv_g) : neg_inf_f();
        v7 = (b_hi + 3u < n_exp && gsum > 0.0f) ? (e7 * inv_g) : neg_inf_f();
    }

    float lm = v0; u32 li = b_lo;
    if (v1 > lm) { lm = v1; li = b_lo + 1u; }
    if (v2 > lm) { lm = v2; li = b_lo + 2u; }
    if (v3 > lm) { lm = v3; li = b_lo + 3u; }
    if (v4 > lm) { lm = v4; li = b_hi + 0u; }
    if (v5 > lm) { lm = v5; li = b_hi + 1u; }
    if (v6 > lm) { lm = v6; li = b_hi + 2u; }
    if (v7 > lm) { lm = v7; li = b_hi + 3u; }

    float out_v = 0.0f;
    u32   out_i = 0u;
    for (u32 t = 0u; t < k_top; ++t) {
        float gbv = w9a_warp_max_dpp_(lm);
        u32 m_all = (u32)__builtin_amdgcn_ballot_w32(lm == gbv && li < n_exp);
        u32 m_lo  = (u32)__builtin_amdgcn_ballot_w32(lm == gbv && li < 128u && li < n_exp);
        u32 m_pick = m_lo ? m_lo : m_all;
        u32 win_lane = m_pick ? (u32)__builtin_ctz(m_pick) : 0u;
        u32 bi = (u32)__builtin_amdgcn_readlane((int)li, (int)win_lane);
        if (bi >= n_exp) bi = t % n_exp;
        if (lane == t) { out_v = gbv; out_i = bi; }
        if (lane == win_lane && b_lo < n_exp) {
            if (bi < 128u) {
                u32 off = bi - b_lo;
                if (off == 0u) v0 = neg_inf_f();
                else if (off == 1u) v1 = neg_inf_f();
                else if (off == 2u) v2 = neg_inf_f();
                else v3 = neg_inf_f();
            } else {
                u32 off = bi - b_hi;
                if (off == 0u) v4 = neg_inf_f();
                else if (off == 1u) v5 = neg_inf_f();
                else if (off == 2u) v6 = neg_inf_f();
                else v7 = neg_inf_f();
            }
            lm = v0; li = b_lo;
            if (v1 > lm) { lm = v1; li = b_lo + 1u; }
            if (v2 > lm) { lm = v2; li = b_lo + 2u; }
            if (v3 > lm) { lm = v3; li = b_lo + 3u; }
            if (v4 > lm) { lm = v4; li = b_hi + 0u; }
            if (v5 > lm) { lm = v5; li = b_hi + 1u; }
            if (v6 > lm) { lm = v6; li = b_hi + 2u; }
            if (v7 > lm) { lm = v7; li = b_hi + 3u; }
        }
    }
    if (pre_sm) {
        float gv = (out_v > neg_inf_f()) ? out_v : 0.0f;
        float psum = w9a_warp_sum_dpp_(lane < k_top ? gv : 0.0f);
        float denom = psum;
        if (denom < clamp_min) denom = clamp_min;
        if (denom > clamp_max) denom = clamp_max;
        float inv = (denom > 0.0f) ? (1.0f / denom) : 0.0f;
        if (lane < k_top) {
            ir[lane] = (i32)out_i;
            pr[lane] = gv * inv;
        }
    } else {
        float sv = (lane < k_top) ? (out_v * sm_scale) : neg_inf_f();
        float km = w9a_warp_max_dpp_(sv);
        float ke = (lane < k_top && sv > neg_inf_f()) ? fast_expf_(sv - km) : 0.0f;
        float ks = w9a_warp_sum_dpp_(ke);
        float kinv = (ks > 0.0f) ? (1.0f / ks) : 0.0f;
        if (lane < k_top) {
            ir[lane] = (i32)out_i;
            pr[lane] = ke * kinv;
        }
    }
""", attrs="amdgpu_flat_work_group_size(256, 256)"))

    # -------------------------------------------------------------------------
    # 2. Fast Multi-WG + Single-WG Expert Grouping with Sentinel Negative Bucket
    # -------------------------------------------------------------------------
    parallel_scan_c = r"""
    const u32 wid   = uni_u32_(tid >> 5);
    const u32 lane  = tid & 31u;
    const u32 bn_sh = (u32)__builtin_ctz(tile_bn);
    u32 run_p = 0u, run_t = 0u;
    #pragma unroll
    for (u32 ch = 0u; ch < 2u; ++ch) {
        if (ch == 1u && n_experts <= 256u) break;
        u32 e = ch * 256u + tid;
        u32 c = (e < n_experts) ? lds_tot[e] : 0u;
        u32 t = (c + tile_bn - 1u) >> bn_sh;
        u32 ip = w12_moe_warp_scan_inc_u32_(c, lane);
        u32 it = w12_moe_warp_scan_inc_u32_(t, lane);
        if (lane == 31u) {
            lds_scan[wid]      = ip;
            lds_scan[wid + 8u] = it;
        }
        BARRIER();
        if (wid == 0u) {
            u32 wp = (lane < 8u) ? lds_scan[lane]      : 0u;
            u32 wt = (lane < 8u) ? lds_scan[lane + 8u] : 0u;
            u32 sp = w12_moe_warp_scan_inc_u32_(wp, lane);
            u32 st = w12_moe_warp_scan_inc_u32_(wt, lane);
            if (lane < 8u) {
                lds_scan[lane]      = sp - wp;
                lds_scan[lane + 8u] = st - wt;
            }
            if (lane == 7u) {
                lds_scan[16u] = sp;
                lds_scan[17u] = st;
            }
        }
        BARRIER();
        if (e < n_experts) {
            lds_off[e]  = run_p + lds_scan[wid]      + (ip - c);
            lds_toff[e] = run_t + lds_scan[wid + 8u] + (it - t);
        }
        run_p += lds_scan[16u];
        run_t += lds_scan[17u];
        BARRIER();
    }
"""

    out.append(emit_kernel("k_moe_group_single",
        ["w12_moe_cptr_t ids", "w12_moe_u32p_t meta", "w12_moe_u32p_t sorted_pairs", "w12_moe_u32p_t tile_desc",
         "u32 n_experts", "u32 n_slots", "u32 n_tokens", "u32 tile_bn", "u64 ids_nb0", "u64 ids_nb1"],
        r"""
    __attribute__((address_space(3))) static u32 lds_tot[513];
    __attribute__((address_space(3))) static u32 lds_off[512];
    __attribute__((address_space(3))) static u32 lds_cur[513];
    __attribute__((address_space(3))) static u32 lds_toff[512];
    __attribute__((address_space(3))) static u32 lds_scan[18];
    const u32 tid = LID_X();
    if (n_experts > 512u) {
        if (tid == 0u) { meta[0] = 0u; meta[1] = 0u; meta[2] = 0u; meta[3] = 0u; }
        return;
    }
    const u32 P = n_slots * n_tokens;
    for (u32 b = tid; b <= n_experts; b += 256u) lds_tot[b] = 0u;
    BARRIER();
    const bool contig = (ids_nb0 == 4u) && (ids_nb1 == (u64)n_slots * 4u);
    const bool sl_p2  = (n_slots != 0u) && ((n_slots & (n_slots - 1u)) == 0u);
    const u32  sl_sh  = sl_p2 ? (u32)__builtin_ctz(n_slots) : 0u;
    const u32  sl_m   = n_slots - 1u;
    const __attribute__((address_space(1))) i32 * ids_c = (const __attribute__((address_space(1))) i32 *)ids;
    for (u32 p = tid; p < P; p += 256u) {
        i32 e;
        if (contig) {
            e = ids_c[p];
        } else {
            u32 slot = sl_p2 ? (p & sl_m) : (p % n_slots);
            u32 tok  = sl_p2 ? (p >> sl_sh) : (p / n_slots);
            e = *(const __attribute__((address_space(1))) i32 *)(ids + (u64)slot * ids_nb0 + (u64)tok * ids_nb1);
        }
        u32 bkt = (e >= 0 && (u32)e < n_experts) ? (u32)e : n_experts;
        __atomic_fetch_add(&lds_tot[bkt], 1u, __ATOMIC_RELAXED);
    }
    BARRIER();
""" + parallel_scan_c + r"""
    const u32 neg_cnt   = lds_tot[n_experts];
    const u32 neg_tiles = (neg_cnt + tile_bn - 1u) >> bn_sh;
    for (u32 b = tid; b <= n_experts; b += 256u) {
        lds_cur[b] = (b < n_experts) ? lds_off[b] : run_p;
    }
    if (tid == 0u) {
        meta[0] = run_t;
        meta[1] = (neg_cnt > 0u) ? 1u : 0u;
        meta[2] = run_p;
        meta[3] = run_t + neg_tiles;
    }
    BARRIER();
    for (u32 p = tid; p < P; p += 256u) {
        u32 slot = sl_p2 ? (p & sl_m) : (p % n_slots);
        u32 tok  = sl_p2 ? (p >> sl_sh) : (p / n_slots);
        i32 e = contig ? ids_c[p] : *(const __attribute__((address_space(1))) i32 *)(ids + (u64)slot * ids_nb0 + (u64)tok * ids_nb1);
        u32 bkt = (e >= 0 && (u32)e < n_experts) ? (u32)e : n_experts;
        u32 pos = __atomic_fetch_add(&lds_cur[bkt], 1u, __ATOMIC_RELAXED);
        sorted_pairs[pos] = (tok << 16) | (slot & 0xffffu);
    }
    for (u32 e = tid; e < n_experts; e += 256u) {
        u32 c = lds_tot[e];
        u32 off = lds_off[e];
        u32 toff = lds_toff[e];
        u32 nt = (c + tile_bn - 1u) >> bn_sh;
        for (u32 tt = 0u; tt < nt; ++tt) {
            u32 st = tt * tile_bn;
            u32 len = (c - st > tile_bn) ? tile_bn : (c - st);
            u32 idx3 = (toff + tt) * 3u;
            tile_desc[idx3 + 0u] = e;
            tile_desc[idx3 + 1u] = off + st;
            tile_desc[idx3 + 2u] = len;
        }
    }
    if (neg_cnt > 0u) {
        for (u32 tt = tid; tt < neg_tiles; tt += 256u) {
            u32 st = tt * tile_bn;
            u32 len = (neg_cnt - st > tile_bn) ? tile_bn : (neg_cnt - st);
            u32 idx3 = (run_t + tt) * 3u;
            tile_desc[idx3 + 0u] = 0xffffffffu;
            tile_desc[idx3 + 1u] = run_p + st;
            tile_desc[idx3 + 2u] = len;
        }
    }
""", attrs="amdgpu_flat_work_group_size(256, 256)"))

    out.append(emit_kernel("k_moe_group_hist",
        ["w12_moe_cptr_t ids", "w12_moe_u32p_t part_hist",
         "u32 n_experts", "u32 n_slots", "u32 n_tokens", "u32 n_groups", "u64 ids_nb0", "u64 ids_nb1"], r"""
    __attribute__((address_space(3))) static u32 lds_cnt[513];
    const u32 tid = LID_X();
    const u32 wg  = WG_X();
    if (n_experts > 512u) return;
    const u32 P   = n_slots * n_tokens;
    for (u32 b = tid; b <= n_experts; b += 256u) lds_cnt[b] = 0u;
    BARRIER();
    const u32 chunk = (P + n_groups - 1u) / n_groups;
    const u32 p_beg = wg * chunk;
    const u32 p_end = (p_beg + chunk < P) ? (p_beg + chunk) : P;
    const bool contig = (ids_nb0 == 4u) && (ids_nb1 == (u64)n_slots * 4u);
    const bool sl_p2  = (n_slots != 0u) && ((n_slots & (n_slots - 1u)) == 0u);
    const u32  sl_sh  = sl_p2 ? (u32)__builtin_ctz(n_slots) : 0u;
    const u32  sl_m   = n_slots - 1u;
    const __attribute__((address_space(1))) i32 * ids_c = (const __attribute__((address_space(1))) i32 *)ids;
    for (u32 p = p_beg + tid; p < p_end; p += 256u) {
        i32 e;
        if (contig) {
            e = ids_c[p];
        } else {
            u32 slot = sl_p2 ? (p & sl_m) : (p % n_slots);
            u32 tok  = sl_p2 ? (p >> sl_sh) : (p / n_slots);
            e = *(const __attribute__((address_space(1))) i32 *)(ids + (u64)slot * ids_nb0 + (u64)tok * ids_nb1);
        }
        u32 bkt = (e >= 0 && (u32)e < n_experts) ? (u32)e : n_experts;
        __atomic_fetch_add(&lds_cnt[bkt], 1u, __ATOMIC_RELAXED);
    }
    BARRIER();
    w12_moe_u32p_t dst = part_hist + (u64)wg * 516u;
    for (u32 b = tid; b <= n_experts; b += 256u) dst[b] = lds_cnt[b];
""", attrs="amdgpu_flat_work_group_size(256, 256)"))

    out.append(emit_kernel("k_moe_group_scatter",
        ["w12_moe_cptr_t ids", "w12_moe_cu32p_t part_hist",
         "w12_moe_u32p_t meta", "w12_moe_u32p_t sorted_pairs", "w12_moe_u32p_t tile_desc",
         "u32 n_experts", "u32 n_slots", "u32 n_tokens", "u32 tile_bn", "u32 n_groups",
         "u64 ids_nb0", "u64 ids_nb1"],
        r"""
    __attribute__((address_space(3))) static u32 lds_tot[513];
    __attribute__((address_space(3))) static u32 lds_my[513];
    __attribute__((address_space(3))) static u32 lds_off[512];
    __attribute__((address_space(3))) static u32 lds_toff[512];
    __attribute__((address_space(3))) static u32 lds_scan[18];
    const u32 tid = LID_X();
    const u32 wg  = WG_X();
    if (n_experts > 512u) {
        if (wg == 0u && tid == 0u) { meta[0] = 0u; meta[1] = 0u; meta[2] = 0u; meta[3] = 0u; }
        return;
    }
    const u32 P   = n_slots * n_tokens;
    for (u32 b = tid; b <= n_experts; b += 256u) {
        u32 pre = 0u, tot = 0u;
        for (u32 g = 0u; g < n_groups; ++g) {
            u32 v = part_hist[(u64)g * 516u + b];
            if (g < wg) pre += v;
            tot += v;
        }
        lds_my[b]  = pre;
        lds_tot[b] = tot;
    }
    BARRIER();
""" + parallel_scan_c + r"""
    const u32 neg_cnt   = lds_tot[n_experts];
    const u32 neg_tiles = (neg_cnt + tile_bn - 1u) >> bn_sh;
    for (u32 b = tid; b <= n_experts; b += 256u) {
        lds_my[b] += (b < n_experts) ? lds_off[b] : run_p;
    }
    BARRIER();
    if (wg == 0u) {
        if (tid == 0u) {
            meta[0] = run_t;
            meta[1] = (neg_cnt > 0u) ? 1u : 0u;
            meta[2] = run_p;
            meta[3] = run_t + neg_tiles;
        }
        for (u32 e = tid; e < n_experts; e += 256u) {
            u32 c = lds_tot[e];
            u32 off = lds_off[e];
            u32 toff = lds_toff[e];
            u32 nt = (c + tile_bn - 1u) >> bn_sh;
            for (u32 tt = 0u; tt < nt; ++tt) {
                u32 st = tt * tile_bn;
                u32 len = (c - st > tile_bn) ? tile_bn : (c - st);
                u32 idx3 = (toff + tt) * 3u;
                tile_desc[idx3 + 0u] = e;
                tile_desc[idx3 + 1u] = off + st;
                tile_desc[idx3 + 2u] = len;
            }
        }
        if (neg_cnt > 0u) {
            for (u32 tt = tid; tt < neg_tiles; tt += 256u) {
                u32 st = tt * tile_bn;
                u32 len = (neg_cnt - st > tile_bn) ? tile_bn : (neg_cnt - st);
                u32 idx3 = (run_t + tt) * 3u;
                tile_desc[idx3 + 0u] = 0xffffffffu;
                tile_desc[idx3 + 1u] = run_p + st;
                tile_desc[idx3 + 2u] = len;
            }
        }
    }
    const u32 chunk = (P + n_groups - 1u) / n_groups;
    const u32 p_beg = wg * chunk;
    const u32 p_end = (p_beg + chunk < P) ? (p_beg + chunk) : P;
    const bool contig = (ids_nb0 == 4u) && (ids_nb1 == (u64)n_slots * 4u);
    const bool sl_p2  = (n_slots != 0u) && ((n_slots & (n_slots - 1u)) == 0u);
    const u32  sl_sh  = sl_p2 ? (u32)__builtin_ctz(n_slots) : 0u;
    const u32  sl_m   = n_slots - 1u;
    const __attribute__((address_space(1))) i32 * ids_c = (const __attribute__((address_space(1))) i32 *)ids;
    for (u32 p = p_beg + tid; p < p_end; p += 256u) {
        u32 slot = sl_p2 ? (p & sl_m) : (p % n_slots);
        u32 tok  = sl_p2 ? (p >> sl_sh) : (p / n_slots);
        i32 e = contig ? ids_c[p] : *(const __attribute__((address_space(1))) i32 *)(ids + (u64)slot * ids_nb0 + (u64)tok * ids_nb1);
        u32 bkt = (e >= 0 && (u32)e < n_experts) ? (u32)e : n_experts;
        u32 pos = __atomic_fetch_add(&lds_my[bkt], 1u, __ATOMIC_RELAXED);
        sorted_pairs[pos] = (tok << 16) | (slot & 0xffffu);
    }
""", attrs="amdgpu_flat_work_group_size(256, 256)"))

    # BN=128 q4_k/q5_k/q6_k MoE WMMA removed (-6; routed to universal k_moe_wmma_64_{glu,down_wsum}_{q4_k,q5_k,q6_k})
    return out

# === WAVE-13F END ===


# === WAVE-13C UNIVERSAL MXFP4 ENGINE (DECODE R4 + M=2..8 DEDUP + DIRECT-REG DB WMMA + DOWN_WSUM + BIAS) START ===
def emit_w13c_mxfp4_moe_kernels():
    """Wave-13C Universal MXFP4 MoE Engine (100% architecture-agnostic, GGML_TYPE_MXFP4).
    - Decode M=1: k_mall_moe_r4_mxfp4_{c,slc} & k_moe_down_wsum_fast_mxfp4_{c,slc}
      (3D grid zero-div, 1-step SW-pipelined, optional ADD_ID bias)
    - Small-Batch M=2..8: k_moe_m4_dedup_mxfp4_{c,slc} & k_moe_down_wsum_fast_m{4,8}_mxfp4_{c,slc}
      (4-row/wave for m4 + 2-row/wave for m8, 32-lane coop, branchless B loads, 1-step SW-pipelined, optional bias)
    - Prefill WMMA: k_wmma_moe_{16,32,64,128}[_down_wsum]_mxfp4
      (Direct-Reg-A 4-block 68B coalesced + ds_bpermute transpose, DB XOR-swizzled lds_b, Direct-Gather B,
       1-base aoff0 + SGPR strides -> <=192 VGPRs on ALL BNs incl BN=128, optional ADD_ID bias)
    Strictly additive (k_* / w13c_*), 0 spills, 0 private, 0 flat_*, 0 ds_u8, LDS <= 32768 B.
    """
    out = []
    occ_64      = "amdgpu_flat_work_group_size(64, 64), amdgpu_waves_per_eu(8, 16)"
    occ_64_m4   = "amdgpu_flat_work_group_size(64, 64), amdgpu_waves_per_eu(10, 16)"
    occ_256_w8  = "amdgpu_flat_work_group_size(256, 256), amdgpu_waves_per_eu(8, 16)"

    out.append(r"""
/* === WAVE-13C UNIVERSAL MXFP4 ENGINE HELPERS === */
typedef const __attribute__((address_space(1))) u8 *    w13c_cu8_p;
typedef __attribute__((address_space(1))) u8 *          w13c_u8_p;
typedef const __attribute__((address_space(1))) i32 *   w13c_ci32_p;
typedef const __attribute__((address_space(1))) u32 *   w13c_cu32_p;
typedef const __attribute__((address_space(1))) float * w13c_cf32_p;
typedef __attribute__((address_space(1))) float *       w13c_f32_p;
typedef const __attribute__((address_space(1))) f32x4 * w13c_cf32x4_p;
typedef int w13c_i32x4 __attribute__((ext_vector_type(4)));

static inline __amdgpu_buffer_rsrc_t w13c_buf_rsrc_(w13c_cu8_p p, u32 nbytes) {
    return __builtin_amdgcn_make_buffer_rsrc(
        (__attribute__((address_space(1))) void *)(u64)p, (short)0, (int)nbytes, 0x31004000u);
}
static inline u32x4 w13c_ld_c_b128_(__amdgpu_buffer_rsrc_t r, u32 off) {
    union { w13c_i32x4 iv; u32x4 uv; } u;
    u.iv = __builtin_amdgcn_raw_buffer_load_b128(r, (int)off, 0, 0);
    return u.uv;
}
static inline u32x2 w13c_ld_c_b64_(__amdgpu_buffer_rsrc_t r, u32 off) {
    return (u32x2)__builtin_amdgcn_raw_buffer_load_b64(r, (int)off, 0, 0);
}
static inline u32x2 w13c_ld_c_so_b64_(__amdgpu_buffer_rsrc_t r, u32 off, u32 soff) {
    return (u32x2)__builtin_amdgcn_raw_buffer_load_b64(r, (int)off, (int)soff, 0);
}
static inline u32 w13c_ld_c_b32_(__amdgpu_buffer_rsrc_t r, u32 off) {
    return (u32)__builtin_amdgcn_raw_buffer_load_b32(r, (int)off, 0, 0);
}
static inline u32 w13c_ld_c_so_b32_(__amdgpu_buffer_rsrc_t r, u32 off, u32 soff) {
    return (u32)__builtin_amdgcn_raw_buffer_load_b32(r, (int)off, (int)soff, 0);
}
static inline u8 w13c_ld_c_b8_(__amdgpu_buffer_rsrc_t r, u32 off) {
    return (u8)__builtin_amdgcn_raw_buffer_load_b8(r, (int)off, 0, 0);
}
static inline u8 w13c_ld_c_so_b8_(__amdgpu_buffer_rsrc_t r, u32 off, u32 soff) {
    return (u8)__builtin_amdgcn_raw_buffer_load_b8(r, (int)off, (int)soff, 0);
}
static inline u32x4 w13c_ld_slc_b128_(__amdgpu_buffer_rsrc_t r, u32 off) {
    union { w13c_i32x4 iv; u32x4 uv; } u;
    u.iv = __builtin_amdgcn_raw_buffer_load_b128(r, (int)off, 0, 2);
    return u.uv;
}
static inline u32x2 w13c_ld_slc_b64_(__amdgpu_buffer_rsrc_t r, u32 off) {
    return (u32x2)__builtin_amdgcn_raw_buffer_load_b64(r, (int)off, 0, 2);
}
static inline u32 w13c_ld_slc_b32_(__amdgpu_buffer_rsrc_t r, u32 off) {
    return (u32)__builtin_amdgcn_raw_buffer_load_b32(r, (int)off, 0, 2);
}
static inline u8 w13c_ld_slc_b8_(__amdgpu_buffer_rsrc_t r, u32 off) {
    return (u8)__builtin_amdgcn_raw_buffer_load_b8(r, (int)off, 0, 2);
}
static inline u32x4 w13c_ld_dec_slc_b128_(__amdgpu_buffer_rsrc_t r, u32 off) {
    union { w13c_i32x4 iv; u32x4 uv; } u;
    u.iv = __builtin_amdgcn_raw_buffer_load_b128(r, (int)off, 0, 4);
    return u.uv;
}
static inline u32x2 w13c_ld_dec_slc_b64_(__amdgpu_buffer_rsrc_t r, u32 off) {
    return (u32x2)__builtin_amdgcn_raw_buffer_load_b64(r, (int)off, 0, 4);
}
static inline u32x2 w13c_ld_dec_slc_so_b64_(__amdgpu_buffer_rsrc_t r, u32 off, u32 soff) {
    return (u32x2)__builtin_amdgcn_raw_buffer_load_b64(r, (int)off, (int)soff, 4);
}
static inline u32 w13c_ld_dec_slc_b32_(__amdgpu_buffer_rsrc_t r, u32 off) {
    return (u32)__builtin_amdgcn_raw_buffer_load_b32(r, (int)off, 0, 4);
}
static inline u32 w13c_ld_dec_slc_so_b32_(__amdgpu_buffer_rsrc_t r, u32 off, u32 soff) {
    return (u32)__builtin_amdgcn_raw_buffer_load_b32(r, (int)off, (int)soff, 4);
}
static inline u8 w13c_ld_dec_slc_b8_(__amdgpu_buffer_rsrc_t r, u32 off) {
    return (u8)__builtin_amdgcn_raw_buffer_load_b8(r, (int)off, 0, 4);
}
static inline u8 w13c_ld_dec_slc_so_b8_(__amdgpu_buffer_rsrc_t r, u32 off, u32 soff) {
    return (u8)__builtin_amdgcn_raw_buffer_load_b8(r, (int)off, (int)soff, 4);
}
#define w13c_ld_rt_b128_(r, o) (__builtin_expect(kfd_slc != 0u, 1) ? w13c_ld_dec_slc_b128_((r), (o)) : w13c_ld_c_b128_((r), (o)))
#define w13c_ld_rt_b64_(r, o)  (__builtin_expect(kfd_slc != 0u, 1) ? w13c_ld_dec_slc_b64_((r), (o))  : w13c_ld_c_b64_((r), (o)))
#define w13c_ld_rt_b32_(r, o)  (__builtin_expect(kfd_slc != 0u, 1) ? w13c_ld_dec_slc_b32_((r), (o))  : w13c_ld_c_b32_((r), (o)))
#define w13c_ld_rt_b8_(r, o)   (__builtin_expect(kfd_slc != 0u, 1) ? w13c_ld_dec_slc_b8_((r), (o))   : w13c_ld_c_b8_((r), (o)))

static inline u32 w13c_pk_f16_(float a, float b) {
    u32 r;
    __asm__("v_cvt_pkrtz_f16_f32 %0, %1, %2" : "=v"(r) : "v"(a), "v"(b));
    return r;
}
static inline float w13c_dot2_(u32 a, u32 b, float c) {
    __asm__("v_dot2_f32_f16 %0, %1, %2, %0" : "+v"(c) : "v"(a), "v"(b));
    return c;
}
/* 5-instruction exact signed FP4 E2M1 -> 2x f16x2 in {-12..+12} (ZERO bsum, full FP32 E8M0 scale!) */
static inline void w13c_fp4_lo_f16x2_(u32 qw, u32 * o01, u32 * o23) {
    u32 m4  = qw & 0x07070707u;
    u32 s4  = (qw << 4) & 0x80808080u;
    u32 hi4 = __builtin_amdgcn_perm(0x4a484644u, 0x42403c00u, m4) | s4;
    *o01 = __builtin_amdgcn_perm(0u, hi4, 0x01040004u);
    *o23 = __builtin_amdgcn_perm(0u, hi4, 0x03040204u);
}
static inline void w13c_fp4_hi_f16x2_(u32 qw, u32 * o01, u32 * o23) {
    u32 m4  = (qw >> 4) & 0x07070707u;
    u32 s4  = qw & 0x80808080u;
    u32 hi4 = __builtin_amdgcn_perm(0x4a484644u, 0x42403c00u, m4) | s4;
    *o01 = __builtin_amdgcn_perm(0u, hi4, 0x01040004u);
    *o23 = __builtin_amdgcn_perm(0u, hi4, 0x03040204u);
}

/* Branchless 4-way SWAR FP4 E2M1 -> unsigned byte (+12 bias: [0..24]) via v_perm_b32. */
static inline u32 w13c_fp4_u8x4_(u32 q4) {
    u32 sel  = q4 & 0x07070707u;
    u32 sb   = (q4 >> 3) & 0x01010101u;
    u32 pos  = __builtin_amdgcn_perm(0x18141210u, 0x0f0e0d0cu, sel);
    u32 neg  = __builtin_amdgcn_perm(0x00040608u, 0x090a0b0cu, sel);
    u32 mask = 0x80808080u - sb;
    return pos ^ ((pos ^ neg) & mask);
}

/* (w13c_fp4_lo_f16x4_, w13c_fp4_hi_f16x4_ hoisted to top kernel preamble) */

static inline f16x16 w13c_fp4_blk_to_f16x16_lo_(u32x4 q, f16x2 dv, u32 e) {
    if (__builtin_expect(e >= 114u && e <= 140u, 1)) {
        u32x2 a0 = w13c_fp4_lo_f16x4_(q[0], dv);
        u32x2 a1 = w13c_fp4_lo_f16x4_(q[1], dv);
        u32x2 a2 = w13c_fp4_lo_f16x4_(q[2], dv);
        u32x2 a3 = w13c_fp4_lo_f16x4_(q[3], dv);
        union { u32 u[8]; f16x16 f; } res;
        res.u[0] = a0[0]; res.u[1] = a0[1]; res.u[2] = a1[0]; res.u[3] = a1[1];
        res.u[4] = a2[0]; res.u[5] = a2[1]; res.u[6] = a3[0]; res.u[7] = a3[1];
        return res.f;
    }
    union { u32 u[8]; f16x16 f; } res;
    res.u[0] = pack_fp4_pair_e_(e, dv, q[0]&15u, (q[0]>>8)&15u);
    res.u[1] = pack_fp4_pair_e_(e, dv, (q[0]>>16)&15u, (q[0]>>24)&15u);
    res.u[2] = pack_fp4_pair_e_(e, dv, q[1]&15u, (q[1]>>8)&15u);
    res.u[3] = pack_fp4_pair_e_(e, dv, (q[1]>>16)&15u, (q[1]>>24)&15u);
    res.u[4] = pack_fp4_pair_e_(e, dv, q[2]&15u, (q[2]>>8)&15u);
    res.u[5] = pack_fp4_pair_e_(e, dv, (q[2]>>16)&15u, (q[2]>>24)&15u);
    res.u[6] = pack_fp4_pair_e_(e, dv, q[3]&15u, (q[3]>>8)&15u);
    res.u[7] = pack_fp4_pair_e_(e, dv, (q[3]>>16)&15u, (q[3]>>24)&15u);
    return res.f;
}
static inline f16x16 w13c_fp4_blk_to_f16x16_hi_(u32x4 q, f16x2 dv, u32 e) {
    if (__builtin_expect(e >= 114u && e <= 140u, 1)) {
        u32x2 a0 = w13c_fp4_hi_f16x4_(q[0], dv);
        u32x2 a1 = w13c_fp4_hi_f16x4_(q[1], dv);
        u32x2 a2 = w13c_fp4_hi_f16x4_(q[2], dv);
        u32x2 a3 = w13c_fp4_hi_f16x4_(q[3], dv);
        union { u32 u[8]; f16x16 f; } res;
        res.u[0] = a0[0]; res.u[1] = a0[1]; res.u[2] = a1[0]; res.u[3] = a1[1];
        res.u[4] = a2[0]; res.u[5] = a2[1]; res.u[6] = a3[0]; res.u[7] = a3[1];
        return res.f;
    }
    union { u32 u[8]; f16x16 f; } res;
    res.u[0] = pack_fp4_pair_e_(e, dv, (q[0]>>4)&15u, (q[0]>>12)&15u);
    res.u[1] = pack_fp4_pair_e_(e, dv, (q[0]>>20)&15u, (q[0]>>28)&15u);
    res.u[2] = pack_fp4_pair_e_(e, dv, (q[1]>>4)&15u, (q[1]>>12)&15u);
    res.u[3] = pack_fp4_pair_e_(e, dv, (q[1]>>20)&15u, (q[1]>>28)&15u);
    res.u[4] = pack_fp4_pair_e_(e, dv, (q[2]>>4)&15u, (q[2]>>12)&15u);
    res.u[5] = pack_fp4_pair_e_(e, dv, (q[2]>>20)&15u, (q[2]>>28)&15u);
    res.u[6] = pack_fp4_pair_e_(e, dv, (q[3]>>4)&15u, (q[3]>>12)&15u);
    res.u[7] = pack_fp4_pair_e_(e, dv, (q[3]>>20)&15u, (q[3]>>28)&15u);
    return res.f;
}

static inline void w13c_warp_sum4_dpp_(float * o0, float * o1, float * o2, float * o3,
                                       float v0, float v1, float v2, float v3) {
    float t0, t1, t2, t3;
    __asm__("v_add_f32_dpp %0, %1, %1 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf" : "=v"(t0) : "v"(v0));
    __asm__("v_add_f32_dpp %0, %1, %1 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf" : "=v"(t1) : "v"(v1));
    __asm__("v_add_f32_dpp %0, %1, %1 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf" : "=v"(t2) : "v"(v2));
    __asm__("v_add_f32_dpp %0, %1, %1 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf" : "=v"(t3) : "v"(v3));
    __asm__("v_add_f32_dpp %0, %1, %1 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf" : "=v"(v0) : "v"(t0));
    __asm__("v_add_f32_dpp %0, %1, %1 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf" : "=v"(v1) : "v"(t1));
    __asm__("v_add_f32_dpp %0, %1, %1 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf" : "=v"(v2) : "v"(t2));
    __asm__("v_add_f32_dpp %0, %1, %1 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf" : "=v"(v3) : "v"(t3));
    __asm__("v_add_f32_dpp %0, %1, %1 row_shr:4 row_mask:0xf bank_mask:0xf bound_ctrl:1" : "=v"(t0) : "v"(v0));
    __asm__("v_add_f32_dpp %0, %1, %1 row_shr:4 row_mask:0xf bank_mask:0xf bound_ctrl:1" : "=v"(t1) : "v"(v1));
    __asm__("v_add_f32_dpp %0, %1, %1 row_shr:4 row_mask:0xf bank_mask:0xf bound_ctrl:1" : "=v"(t2) : "v"(v2));
    __asm__("v_add_f32_dpp %0, %1, %1 row_shr:4 row_mask:0xf bank_mask:0xf bound_ctrl:1" : "=v"(t3) : "v"(v3));
    __asm__("v_add_f32_dpp %0, %1, %1 row_shr:8 row_mask:0xf bank_mask:0xf bound_ctrl:1" : "=v"(v0) : "v"(t0));
    __asm__("v_add_f32_dpp %0, %1, %1 row_shr:8 row_mask:0xf bank_mask:0xf bound_ctrl:1" : "=v"(v1) : "v"(t1));
    __asm__("v_add_f32_dpp %0, %1, %1 row_shr:8 row_mask:0xf bank_mask:0xf bound_ctrl:1" : "=v"(v2) : "v"(t2));
    __asm__("v_add_f32_dpp %0, %1, %1 row_shr:8 row_mask:0xf bank_mask:0xf bound_ctrl:1" : "=v"(v3) : "v"(t3));
    union { float f; u32 u; } a0, a1, a2, a3, l0, h0, l1, h1, l2, h2, l3, h3;
    a0.f = v0; a1.f = v1; a2.f = v2; a3.f = v3;
    l0.u = (u32)__builtin_amdgcn_ds_bpermute(15 * 4, (int)a0.u);
    h0.u = (u32)__builtin_amdgcn_ds_bpermute(31 * 4, (int)a0.u);
    l1.u = (u32)__builtin_amdgcn_ds_bpermute(15 * 4, (int)a1.u);
    h1.u = (u32)__builtin_amdgcn_ds_bpermute(31 * 4, (int)a1.u);
    l2.u = (u32)__builtin_amdgcn_ds_bpermute(15 * 4, (int)a2.u);
    h2.u = (u32)__builtin_amdgcn_ds_bpermute(31 * 4, (int)a2.u);
    l3.u = (u32)__builtin_amdgcn_ds_bpermute(15 * 4, (int)a3.u);
    h3.u = (u32)__builtin_amdgcn_ds_bpermute(31 * 4, (int)a3.u);
    *o0 = l0.f + h0.f;
    *o1 = l1.f + h1.f;
    *o2 = l2.f + h2.f;
    *o3 = l3.f + h3.f;
}

static inline f16x16 w13c_lds_ld_f16x16_bk64_(const __attribute__((address_space(3))) f16 * base, u32 r, u32 ks) {
    const u32 sw = r & 7u;
    const u32 c0 = (ks >> 3) ^ sw;
    const u32 c1 = ((ks >> 3) + 1u) ^ sw;
    u32x4 lo = *(const __attribute__((address_space(3))) u32x4 *)(base + r * 64u + c0 * 8u);
    u32x4 hi = *(const __attribute__((address_space(3))) u32x4 *)(base + r * 64u + c1 * 8u);
    union { u32 u[8]; f16x16 f; } res;
    res.u[0] = lo[0]; res.u[1] = lo[1]; res.u[2] = lo[2]; res.u[3] = lo[3];
    res.u[4] = hi[0]; res.u[5] = hi[1]; res.u[6] = hi[2]; res.u[7] = hi[3];
    return res.f;
}

static inline float w13c_ld_b_elem_(w13c_cu8_p sp, u32 idx, u32 btype) {
    if (btype == 0u) return *(const __attribute__((address_space(1))) float *)(sp + (u64)idx * 4u);
    u16 h = *(const __attribute__((address_space(1))) u16 *)(sp + (u64)idx * 2u);
    return (btype == 1u) ? fp16_to_f32(h) : bf16_to_f32(h);
}
static inline u32 w13c_ld_b2_f16_(w13c_cu8_p sp, u32 k0, u32 k, u32 btype) {
    if (btype == 1u) {
        const __attribute__((address_space(1))) u16 * hp = (const __attribute__((address_space(1))) u16 *)sp;
        u32 a = (k0 < k) ? (u32)hp[k0] : 0u;
        u32 b = (k0 + 1u < k) ? (u32)hp[k0 + 1u] : 0u;
        return a | (b << 16);
    }
    float f0 = (k0 < k) ? w13c_ld_b_elem_(sp, k0, btype) : 0.0f;
    float f1 = (k0 + 1u < k) ? w13c_ld_b_elem_(sp, k0 + 1u, btype) : 0.0f;
    return pack_f16x2_(f0, f1);
}
static inline u32x2 w13c_ld_b4_f16_(w13c_cu8_p sp, u32 k0, u32 k, u32 btype) {
    return (u32x2){ w13c_ld_b2_f16_(sp, k0, k, btype), w13c_ld_b2_f16_(sp, k0 + 2u, k, btype) };
}
static inline u32x4 w13c_ld_b8_f16_(w13c_cu8_p sp, u32 k0, u32 k, u32 btype) {
    u32 w0 = 0u, w1 = 0u, w2 = 0u, w3 = 0u;
    #pragma clang loop unroll(disable)
    for (u32 j = 0u; j < 4u; ++j) {
        u32 pk = w13c_ld_b2_f16_(sp, k0 + j * 2u, k, btype);
        if (j == 0u) w0 = pk; else if (j == 1u) w1 = pk; else if (j == 2u) w2 = pk; else w3 = pk;
    }
    return (u32x4){w0, w1, w2, w3};
}
""")

    # Drop BN=64/128 MXFP4 legacy WMMA (-2; routed to universal k_moe_wmma_64_down_wsum_mxfp4); keep hot decode down_wsum_fast_{mxfp4,m4_mxfp4}
    return out

# === WAVE-14E: UNIVERSAL FLASH_ATTN_EXT ENGINE END ===


# === WAVE-14C: UNIVERSAL MUL_MAT_ID / MoE ALL-QUANTS ENGINE START ===
def emit_moe_universal_kernels():
    """Wave-14C (Round 3): 100% Universal MUL_MAT_ID / MoE All-Quants Engine.
    Zero-spill, high-occupancy universal MoE engine across ALL missing/slow quant formats:
      - Compact half-size u32 IQ grids (iq1s 8KiB, iq2s 4KiB, iq2xs 2KiB, iq2xxs 1KiB)
      - Zero-v_cmp bitwise sign application (v_lshl_or_b32 / v_and_or_b32)
      - Decode M=1: 4 rows/wave, 8L/SB wide loads with sched_barrier VGPR bounding (<=96 VGPRs!)
      - Small-Batch M=2..8 Expert-Deduplicated:
        * Compact u32 strides + single/dual shared rsrc + branchless token accumulation -> 0 SGPR spills across ALL 312 kernels!
        * 2L/blk b64 clean loop on cnt>1 (<=104 VGPRs!) + 1-step SW-pipelined cnt==1
        * 4 rows/wave down_wsum_m4 for ALL 16 types (fast dot4_u8 on cnt==1!)
      - Prefill WMMA (BN={16,64}, BK=32, 24KB LDS):
        * Hoisted b64/b128 superblock headers at ch==0 + compact u32 IQ grids + v_pk_mul_f16 sub-mul pack
    Strictly additive (k_moe_* / moe_*), 0 VGPR spill, 0 SGPR spill, 0 private, 0 flat_*, 0 ds_u8, LDS <= 24576 B.
    """
    import re
    out = []
    occ_64      = "amdgpu_flat_work_group_size(64, 64), amdgpu_waves_per_eu(4, 16)"
    occ_64_w12  = "amdgpu_flat_work_group_size(64, 64), amdgpu_waves_per_eu(12, 16)"
    occ_64_w16  = "amdgpu_flat_work_group_size(64, 64), amdgpu_waves_per_eu(13, 16)"
    occ_128     = "amdgpu_flat_work_group_size(128, 128), amdgpu_waves_per_eu(4, 16)"
    occ_128_w12 = "amdgpu_flat_work_group_size(128, 128), amdgpu_waves_per_eu(12, 16)"
    occ_256     = "amdgpu_flat_work_group_size(256, 256), amdgpu_waves_per_eu(4, 16)"
    occ_256_w8  = "amdgpu_flat_work_group_size(256, 256), amdgpu_waves_per_eu(8, 16)"

    iq_txt = (Path(__file__).resolve().parent.parent / "iq_tables.inc").read_text()
    def _parse_iq_u64(tbl_name):
        m = re.search(rf"{tbl_name}\[(\d+)\]\s*=\s*\{{([^}}]+)\}}", iq_txt)
        n = int(m.group(1))
        vals = [int(x, 0) for x in re.findall(r"0x[0-9a-fA-F]+|\d+", m.group(2))]
        assert len(vals) == n, f"{tbl_name} count mismatch"
        return vals

    def _emit_u32_table(cname, vals):
        lines = [f"static const __attribute__((address_space(4))) u32 {cname}[{len(vals)}] = {{"]
        for i in range(0, len(vals), 8):
            chunk = ", ".join(f"0x{v:08x}u" for v in vals[i:i+8])
            lines.append(f"    {chunk},")
        lines.append("};")
        return "\n".join(lines) + "\n"

    iq1s_u32 = []
    for v in _parse_iq_u64("iq1s_grid"):
        bs = [((v >> (8 * j)) & 0xff) for j in range(8)]
        us = [((b - 256 if b >= 128 else b) + 1) for b in bs]
        p = 0
        for j in range(4):
            p |= (us[j] | (us[j + 4] << 4)) << (8 * j)
        iq1s_u32.append(p)

    iq2_map = {8: 0, 25: 1, 43: 2}
    def _pack_iq2_u32(tbl_name):
        res = []
        for v in _parse_iq_u64(tbl_name):
            us = [iq2_map[(v >> (8 * j)) & 0xff] for j in range(8)]
            p = 0
            for j in range(4):
                p |= (us[j] | (us[j + 4] << 4)) << (8 * j)
            res.append(p)
        return res

    out.append("\n/* === UNIFIED UNIVERSAL MoE ENGINE (ALL 20 QUANTS: M=1, M=2..8, WMMA) === */\n")
    out.append(_emit_u32_table("moe_iq1s_grid_u32", iq1s_u32))
    out.append(_emit_u32_table("moe_iq2xxs_grid_u32", _pack_iq2_u32("iq2xxs_grid")))
    out.append(_emit_u32_table("moe_iq2xs_grid_u32", _pack_iq2_u32("iq2xs_grid")))
    out.append(_emit_u32_table("moe_iq2s_grid_u32", _pack_iq2_u32("iq2s_grid")))

    out.append(r"""
typedef const __attribute__((address_space(1))) u8 *    moe_cptr_t;
typedef __attribute__((address_space(1))) u8 *          moe_ptr_t;
typedef const __attribute__((address_space(1))) i32 *   moe_ci32p_t;
typedef const __attribute__((address_space(1))) u32 *   moe_cu32p_t;
typedef const __attribute__((address_space(1))) float * moe_cf32p_t;
typedef __attribute__((address_space(1))) float *       moe_f32p_t;
typedef const __attribute__((address_space(1))) f32x4 * moe_cf32x4p_t;
typedef u16   moe_u16_u   __attribute__((aligned(1)));
typedef u32   moe_u32_u   __attribute__((aligned(1)));
typedef u32x2 moe_u32x2_u __attribute__((aligned(1)));
typedef u32x4 moe_u32x4_u __attribute__((aligned(1)));
typedef f32x4 moe_f32x4_u __attribute__((aligned(1)));
typedef int   moe_i32x4   __attribute__((ext_vector_type(4)));

static inline __amdgpu_buffer_rsrc_t moe_buf_rsrc_(moe_cptr_t p, u32 nbytes) {
    return __builtin_amdgcn_make_buffer_rsrc(
        (__attribute__((address_space(1))) void *)(u64)p, (short)0, (int)nbytes, 0x31004000u);
}
static inline u32x4 moe_ld_c_b128_(__amdgpu_buffer_rsrc_t r, u32 off) {
    union { moe_i32x4 iv; u32x4 uv; } u;
    u.iv = __builtin_amdgcn_raw_buffer_load_b128(r, (int)off, 0, 0);
    return u.uv;
}
static inline u32x4 moe_ld_c_so_b128_(__amdgpu_buffer_rsrc_t r, u32 off, u32 soff) {
    union { moe_i32x4 iv; u32x4 uv; } u;
    u.iv = __builtin_amdgcn_raw_buffer_load_b128(r, (int)off, (int)soff, 0);
    return u.uv;
}
static inline u32x2 moe_ld_c_b64_(__amdgpu_buffer_rsrc_t r, u32 off) {
    return (u32x2)__builtin_amdgcn_raw_buffer_load_b64(r, (int)off, 0, 0);
}
static inline u32x2 moe_ld_c_so_b64_(__amdgpu_buffer_rsrc_t r, u32 off, u32 soff) {
    return (u32x2)__builtin_amdgcn_raw_buffer_load_b64(r, (int)off, (int)soff, 0);
}
static inline u32 moe_ld_c_b32_(__amdgpu_buffer_rsrc_t r, u32 off) {
    return (u32)__builtin_amdgcn_raw_buffer_load_b32(r, (int)off, 0, 0);
}
static inline u32 moe_ld_c_so_b32_(__amdgpu_buffer_rsrc_t r, u32 off, u32 soff) {
    return (u32)__builtin_amdgcn_raw_buffer_load_b32(r, (int)off, (int)soff, 0);
}
static inline u16 moe_ld_c_b16_(__amdgpu_buffer_rsrc_t r, u32 off) {
    return (u16)__builtin_amdgcn_raw_buffer_load_b16(r, (int)off, 0, 0);
}
static inline u16 moe_ld_c_so_b16_(__amdgpu_buffer_rsrc_t r, u32 off, u32 soff) {
    return (u16)__builtin_amdgcn_raw_buffer_load_b16(r, (int)off, (int)soff, 0);
}
static inline u8 moe_ld_c_b8_(__amdgpu_buffer_rsrc_t r, u32 off) {
    return (u8)__builtin_amdgcn_raw_buffer_load_b8(r, (int)off, 0, 0);
}
static inline void moe_st_slc_f32_(float v, moe_f32p_t p) {
    __asm__ volatile("global_store_b32 %0, %1, off slc" :: "v"(p), "v"(v) : "memory");
}
static inline u32x4 moe_ld_mall_b128_ptr_(moe_cptr_t p) {
    return *(const __attribute__((address_space(1))) u32x4 *)p;
}
static inline u8 moe_ld_c_so_b8_(__amdgpu_buffer_rsrc_t r, u32 off, u32 soff) {
    return (u8)__builtin_amdgcn_raw_buffer_load_b8(r, (int)off, (int)soff, 0);
}
static inline u32x4 moe_ld_slc_b128_(__amdgpu_buffer_rsrc_t r, u32 off) {
    union { moe_i32x4 iv; u32x4 uv; } u;
    u.iv = __builtin_amdgcn_raw_buffer_load_b128(r, (int)off, 0, 4);
    return u.uv;
}
static inline u32x2 moe_ld_slc_b64_(__amdgpu_buffer_rsrc_t r, u32 off) {
    return (u32x2)__builtin_amdgcn_raw_buffer_load_b64(r, (int)off, 0, 4);
}
static inline u32 moe_ld_slc_b32_(__amdgpu_buffer_rsrc_t r, u32 off) {
    return (u32)__builtin_amdgcn_raw_buffer_load_b32(r, (int)off, 0, 4);
}
static inline u16 moe_ld_slc_b16_(__amdgpu_buffer_rsrc_t r, u32 off) {
    return (u16)__builtin_amdgcn_raw_buffer_load_b16(r, (int)off, 0, 4);
}
static inline u8 moe_ld_slc_b8_(__amdgpu_buffer_rsrc_t r, u32 off) {
    return (u8)__builtin_amdgcn_raw_buffer_load_b8(r, (int)off, 0, 4);
}
static inline u32x4 moe_ld_dec_slc_b128_(__amdgpu_buffer_rsrc_t r, u32 off) {
    union { moe_i32x4 iv; u32x4 uv; } u;
    u.iv = __builtin_amdgcn_raw_buffer_load_b128(r, (int)off, 0, 4);
    return u.uv;
}
static inline u32x4 moe_ld_dec_slc_so_b128_(__amdgpu_buffer_rsrc_t r, u32 off, u32 soff) {
    union { moe_i32x4 iv; u32x4 uv; } u;
    u.iv = __builtin_amdgcn_raw_buffer_load_b128(r, (int)off, (int)soff, 4);
    return u.uv;
}
static inline u32x2 moe_ld_dec_slc_b64_(__amdgpu_buffer_rsrc_t r, u32 off) {
    return (u32x2)__builtin_amdgcn_raw_buffer_load_b64(r, (int)off, 0, 4);
}
static inline u32x2 moe_ld_dec_slc_so_b64_(__amdgpu_buffer_rsrc_t r, u32 off, u32 soff) {
    return (u32x2)__builtin_amdgcn_raw_buffer_load_b64(r, (int)off, (int)soff, 4);
}
static inline u32 moe_ld_dec_slc_b32_(__amdgpu_buffer_rsrc_t r, u32 off) {
    return (u32)__builtin_amdgcn_raw_buffer_load_b32(r, (int)off, 0, 4);
}
static inline u32 moe_ld_dec_slc_so_b32_(__amdgpu_buffer_rsrc_t r, u32 off, u32 soff) {
    return (u32)__builtin_amdgcn_raw_buffer_load_b32(r, (int)off, (int)soff, 4);
}
static inline u16 moe_ld_dec_slc_b16_(__amdgpu_buffer_rsrc_t r, u32 off) {
    return (u16)__builtin_amdgcn_raw_buffer_load_b16(r, (int)off, 0, 4);
}
static inline u16 moe_ld_dec_slc_so_b16_(__amdgpu_buffer_rsrc_t r, u32 off, u32 soff) {
    return (u16)__builtin_amdgcn_raw_buffer_load_b16(r, (int)off, (int)soff, 4);
}
static inline u8 moe_ld_dec_slc_b8_(__amdgpu_buffer_rsrc_t r, u32 off) {
    return (u8)__builtin_amdgcn_raw_buffer_load_b8(r, (int)off, 0, 4);
}
static inline u8 moe_ld_dec_slc_so_b8_(__amdgpu_buffer_rsrc_t r, u32 off, u32 soff) {
    return (u8)__builtin_amdgcn_raw_buffer_load_b8(r, (int)off, (int)soff, 4);
}
#define moe_ld_rt_b128_(r, o) (__builtin_expect(kfd_slc != 0u, 1) ? moe_ld_dec_slc_b128_((r), (o)) : moe_ld_c_b128_((r), (o)))
#define moe_ld_rt_b64_(r, o)  (__builtin_expect(kfd_slc != 0u, 1) ? moe_ld_dec_slc_b64_((r), (o))  : moe_ld_c_b64_((r), (o)))
#define moe_ld_rt_b32_(r, o)  (__builtin_expect(kfd_slc != 0u, 1) ? moe_ld_dec_slc_b32_((r), (o))  : moe_ld_c_b32_((r), (o)))
#define moe_ld_rt_b16_(r, o)  (__builtin_expect(kfd_slc != 0u, 1) ? moe_ld_dec_slc_b16_((r), (o))  : moe_ld_c_b16_((r), (o)))
#define moe_ld_rt_b8_(r, o)   (__builtin_expect(kfd_slc != 0u, 1) ? moe_ld_dec_slc_b8_((r), (o))   : moe_ld_c_b8_((r), (o)))

static inline u32 moe_pk_f16_(float a, float b) {
    u32 r;
    __asm__("v_cvt_pkrtz_f16_f32 %0, %1, %2" : "=v"(r) : "v"(a), "v"(b));
    return r;
}
static inline float moe_dot2_(u32 a, u32 b, float c) {
    __asm__("v_dot2_f32_f16 %0, %1, %2, %0" : "+v"(c) : "v"(a), "v"(b));
    return c;
}
/* Exact u8x4 -> 2x f16x2 with offset (nb=-1024 unsigned, -1032 q4_0, -1040 q5_0, -1152 q8_0/iq4_nl) */
static inline void moe_u8x4_f16x2_(u32 u, f16x2 nb, u32 * o01, u32 * o23) {
    union { u32 u; f16x2 f; } ua, ub;
    ua.u = __builtin_amdgcn_perm(0x64006400u, u, 0x05010500u);
    ub.u = __builtin_amdgcn_perm(0x64006400u, u, 0x05030502u);
    ua.f = ua.f + nb;
    ub.f = ub.f + nb;
    *o01 = ua.u; *o23 = ub.u;
}
/* 5-op exact signed FP4 E2M1 -> 2x f16x2 in {-12..+12} */
static inline void moe_fp4_lo_f16x2_(u32 qw, u32 * o01, u32 * o23) {
    u32 m4  = qw & 0x07070707u;
    u32 s4  = (qw << 4) & 0x80808080u;
    u32 hi4 = __builtin_amdgcn_perm(0x4a484644u, 0x42403c00u, m4) | s4;
    *o01 = __builtin_amdgcn_perm(0u, hi4, 0x01040004u);
    *o23 = __builtin_amdgcn_perm(0u, hi4, 0x03040204u);
}
static inline void moe_fp4_hi_f16x2_(u32 qw, u32 * o01, u32 * o23) {
    u32 m4  = (qw >> 4) & 0x07070707u;
    u32 s4  = qw & 0x80808080u;
    u32 hi4 = __builtin_amdgcn_perm(0x4a484644u, 0x42403c00u, m4) | s4;
    *o01 = __builtin_amdgcn_perm(0u, hi4, 0x01040004u);
    *o23 = __builtin_amdgcn_perm(0u, hi4, 0x03040204u);
}

static inline float moe_load_sa_(moe_cptr_t scale_as, u32 sa_mode, u32 exp_id, u32 row,
                                  u64 sa_nb0, u64 sa_nb1) {
    if (!scale_as || sa_mode == 0u) return 1.0f;
    if (sa_mode == 1u) return *(moe_cf32p_t)scale_as;
    if (sa_mode == 2u) return *(moe_cf32p_t)(scale_as + (u64)exp_id * sa_nb0);
    return *(moe_cf32p_t)(scale_as + (u64)exp_id * sa_nb1 + (u64)row * sa_nb0);
}

static inline u32 moe_q5_hb4_(u32 h4) {
    return (((h4 & 15u) * 0x00204081u) & 0x01010101u) << 4;
}

static inline u32 moe_iq4nl_u8x4_(u32 q4) {
    u32 sel  = q4 & 0x07070707u;
    u32 sb   = (q4 >> 3) & 0x01010101u;
    u32 lo   = __builtin_amdgcn_perm(0x766a5d4fu, 0x3f2d1801u, sel);
    u32 hi8  = __builtin_amdgcn_perm(0xf1d9c5b5u, 0xa6998d81u, sel);
    u32 mask = sb * 255u;
    return (hi8 & mask) | (lo & ~mask);
}

static inline u32 moe_iq2_u8x4_(u32 nib4) {
    return __builtin_amdgcn_perm(0x002b1908u, 0x002b1908u, nib4);
}

static inline u32 moe_ksigns7_(u32 x) {
    return x | ((u32)(__builtin_popcount(x) & 1) << 7);
}

static inline void moe_unpack_q45_scales_(u32 h1, u32 h2, u32 h3, u32 chunk, u32 sc_sh,
                                           u32 * sc0, u32 * sc1, u32 * m0, u32 * m1) {
    u32 bs = h1 >> sc_sh;
    u32 bm = h2 >> sc_sh;
    u32 bh = h3 >> sc_sh;
    u32 lo_sc0 = bs & 63u,            lo_sc1 = (bs >> 8) & 63u;
    u32 lo_m0  = bm & 63u,            lo_m1  = (bm >> 8) & 63u;
    u32 hi_sc0 = (bh & 15u) | ((bs >> 2) & 48u);
    u32 hi_sc1 = ((bh >> 8) & 15u) | ((bs >> 10) & 48u);
    u32 hi_m0  = ((bh >> 4) & 15u) | ((bm >> 2) & 48u);
    u32 hi_m1  = ((bh >> 12) & 15u) | ((bm >> 10) & 48u);
    bool is_hi = (chunk >= 2u);
    *sc0 = is_hi ? hi_sc0 : lo_sc0;
    *sc1 = is_hi ? hi_sc1 : lo_sc1;
    *m0  = is_hi ? hi_m0  : lo_m0;
    *m1  = is_hi ? hi_m1  : lo_m1;
}

static inline float moe_dot4_u8_sgn_(u32 g32, u32 s4, f32x4 b) {
    union { float f; u32 u; } f0, f1, f2, f3;
    f0.f = (float)(g32 & 0xffu);
    f1.f = (float)((g32 >> 8) & 0xffu);
    f2.f = (float)((g32 >> 16) & 0xffu);
    f3.f = (float)(g32 >> 24);
    f0.u |= (s4 << 31);
    f1.u |= (s4 << 30) & 0x80000000u;
    f2.u |= (s4 << 29) & 0x80000000u;
    f3.u |= (s4 << 28) & 0x80000000u;
    return f0.f * b[0] + f1.f * b[1] + f2.f * b[2] + f3.f * b[3];
}

static inline f32x4 moe_u8x4_fma_f32x4_(u32 u, float d, float m) {
    return (f32x4){
        (float)(u & 0xffu) * d + m,
        (float)((u >> 8) & 0xffu) * d + m,
        (float)((u >> 16) & 0xffu) * d + m,
        (float)(u >> 24) * d + m
    };
}

static inline f32x4 moe_u8x4_sgn_f32x4_(u32 u, u32 s4, float d) {
    union { float f; u32 u; } f0, f1, f2, f3;
    f0.f = (float)(u & 0xffu);
    f1.f = (float)((u >> 8) & 0xffu);
    f2.f = (float)((u >> 16) & 0xffu);
    f3.f = (float)(u >> 24);
    f0.u |= (s4 << 31);
    f1.u |= (s4 << 30) & 0x80000000u;
    f2.u |= (s4 << 29) & 0x80000000u;
    f3.u |= (s4 << 28) & 0x80000000u;
    return (f32x4){f0.f * d, f1.f * d, f2.f * d, f3.f * d};
}

static inline float moe_dot_f32x4_(f32x4 a, f32x4 b) {
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2] + a[3] * b[3];
}

static inline u32x2 moe_pack_u8_fma_f16_(u32 u, f16x2 dl2, f16x2 ml2) {
    f16x2 off = {(f16)-1024.0f, (f16)-1024.0f};
    union { u32 u; f16x2 f; } ua, ub;
    ua.u = __builtin_amdgcn_perm(0x64006400u, u, 0x05010500u);
    ub.u = __builtin_amdgcn_perm(0x64006400u, u, 0x05030502u);
    ua.f = __builtin_elementwise_fma(ua.f + off, dl2, ml2);
    ub.f = __builtin_elementwise_fma(ub.f + off, dl2, ml2);
    return (u32x2){ua.u, ub.u};
}

static inline u32x2 moe_pack_u8_sub_mul_f16_(u32 u, f16x2 dl2, f16x2 off2) {
    union { u32 u; f16x2 f; } ua, ub;
    ua.u = __builtin_amdgcn_perm(0x64006400u, u, 0x05010500u);
    ub.u = __builtin_amdgcn_perm(0x64006400u, u, 0x05030502u);
    ua.f = (ua.f + off2) * dl2;
    ub.f = (ub.f + off2) * dl2;
    return (u32x2){ua.u, ub.u};
}

static inline u32x2 moe_pack_u8_fma_f32_(u32 u, float d, float m) {
    const f16x2 off = {(f16)-1024.0f, (f16)-1024.0f};
    const f16 dh = (f16)d, mh = (f16)m;
    const f16x2 dl2 = {dh, dh}, ml2 = {mh, mh};
    union { u32 u; f16x2 f; } ua, ub;
    ua.u = __builtin_amdgcn_perm(0x64006400u, u, 0x05010500u);
    ub.u = __builtin_amdgcn_perm(0x64006400u, u, 0x05030502u);
    ua.f = (ua.f + off) * dl2 + ml2;
    ub.f = (ub.f + off) * dl2 + ml2;
    return (u32x2){ua.u, ub.u};
}

static inline u32x2 moe_pack_u8_sgn_f32_(u32 u, u32 s4, float d) {
    const f16x2 off = {(f16)-1024.0f, (f16)-1024.0f};
    const f16 dh = (f16)d;
    const f16x2 dl2 = {dh, dh};
    union { u32 u; f16x2 f; } ua, ub;
    ua.u = __builtin_amdgcn_perm(0x64006400u, u, 0x05010500u);
    ub.u = __builtin_amdgcn_perm(0x64006400u, u, 0x05030502u);
    ua.f = (ua.f + off) * dl2;
    ub.f = (ub.f + off) * dl2;
    u32 p0 = ua.u ^ (((s4 & 1u) << 15) | ((s4 & 2u) << 30));
    u32 p1 = ub.u ^ (((s4 & 4u) << 13) | ((s4 & 8u) << 28));
    return (u32x2){p0, p1};
}

/* Direct FP16 E2M1 LUT (high bytes of 2*E2M1 = {0,1,2,3,4,6,8,12}, low bytes 0x00) + v_fma_mix_f32 */
static inline __attribute__((always_inline)) float moe_fma_mix_lo_(u32 w_f16x2, float b, float acc) {
    __asm__("v_fma_mix_f32 %0, %1, %2, %0 op_sel:[0,0,0] op_sel_hi:[1,0,0]" : "+v"(acc) : "v"(w_f16x2), "v"(b));
    return acc;
}
static inline __attribute__((always_inline)) float moe_fma_mix_hi_(u32 w_f16x2, float b, float acc) {
    __asm__("v_fma_mix_f32 %0, %1, %2, %0 op_sel:[1,0,0] op_sel_hi:[1,0,0]" : "+v"(acc) : "v"(w_f16x2), "v"(b));
    return acc;
}
static inline __attribute__((always_inline)) void moe_fp4_dot4_lo_(u32 q, f32x4 v, float * s0, float * s1) {
    u32 hi4 = __builtin_amdgcn_perm(0x4a484644u, 0x42403c00u, q & 0x07070707u) | ((q & 0x08080808u) << 4);
    u32 h01 = __builtin_amdgcn_perm(0u, hi4, 0x010c000cu);
    u32 h23 = __builtin_amdgcn_perm(0u, hi4, 0x030c020cu);
    *s0 = moe_fma_mix_lo_(h01, v[0], *s0);
    *s1 = moe_fma_mix_hi_(h01, v[1], *s1);
    *s0 = moe_fma_mix_lo_(h23, v[2], *s0);
    *s1 = moe_fma_mix_hi_(h23, v[3], *s1);
}
static inline __attribute__((always_inline)) void moe_fp4_dot4_hi_(u32 q, f32x4 v, float * s0, float * s1) {
    u32 hi4 = __builtin_amdgcn_perm(0x4a484644u, 0x42403c00u, (q >> 4) & 0x07070707u) | (q & 0x80808080u);
    u32 h01 = __builtin_amdgcn_perm(0u, hi4, 0x010c000cu);
    u32 h23 = __builtin_amdgcn_perm(0u, hi4, 0x030c020cu);
    *s0 = moe_fma_mix_lo_(h01, v[0], *s0);
    *s1 = moe_fma_mix_hi_(h01, v[1], *s1);
    *s0 = moe_fma_mix_lo_(h23, v[2], *s0);
    *s1 = moe_fma_mix_hi_(h23, v[3], *s1);
}

/* Opaque 4-bit nibble mask: prevents LLVM from re-canonicalizing into v_bfe + v_cvt instead of v_cvt_f32_ubyteN */
static inline __attribute__((always_inline)) u32 moe_nib_mask_(u32 x) {
    u32 r;
    __asm__("v_and_b32 %0, 0x0f0f0f0f, %1" : "=v"(r) : "v"(x));
    return r;
}

/* SWAR 5-bit/6-bit pack via v_lshl_or_b32: opaque output forces single-cycle v_cvt_f32_ubyte0..3 in dot4_u8_f32x4_ */
static inline __attribute__((always_inline)) u32 moe_q5_pack4_(u32 q, u32 hm, u32 hb) {
    u32 lo = q & 0x0f0f0f0fu;
    u32 hi = (hm >> hb) & 0x01010101u;
    u32 r;
    __asm__("v_lshl_or_b32 %0, %1, 4, %2" : "=v"(r) : "v"(hi), "v"(lo));
    return r;
}
static inline __attribute__((always_inline)) u32 moe_q6_pack4_(u32 ql, u32 qh, u32 qh_sh) {
    u32 lo = ql & 0x0f0f0f0fu;
    u32 hi = (qh >> qh_sh) & 0x03030303u;
    u32 r;
    __asm__("v_lshl_or_b32 %0, %1, 4, %2" : "=v"(r) : "v"(hi), "v"(lo));
    return r;
}

/* 2-row-in-1-tree lane-0 wave32 sum via permlanex16 + 4x in-row DPP + readlane(16) (zero ds_bpermute) */
static inline __attribute__((always_inline)) void moe_warp_sum2_lane0_(float * o0, float * o1, float a, float b) {
    const bool lo = (LID_X() & 31u) < 16u;
    float v = lo ? a : b;
    union { float f; u32 u; } uo, ux;
    uo.f = lo ? b : a;
    ux.u = (u32)__builtin_amdgcn_permlanex16(0, (int)uo.u, 0x76543210u, 0xfedcba98u, true, false);
    v += ux.f;
    float t;
    __asm__("v_add_f32_dpp %0, %1, %1 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf" : "=v"(t) : "v"(v));
    __asm__("v_add_f32_dpp %0, %1, %1 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf" : "=v"(v) : "v"(t));
    __asm__("v_add_f32_dpp %0, %1, %1 row_half_mirror row_mask:0xf bank_mask:0xf" : "=v"(t) : "v"(v));
    __asm__("v_add_f32_dpp %0, %1, %1 row_mirror row_mask:0xf bank_mask:0xf" : "=v"(v) : "v"(t));
    *o0 = v;
    uo.f = v;
    ux.u = (u32)__builtin_amdgcn_readlane((int)uo.u, 16);
    *o1 = ux.f;
}

/* Zero-ds_bpermute 4-way lane-0 32-lane warp sum (2x 2-in-1 trees = 10 DPP/perm/add ops vs 24) */
static inline __attribute__((always_inline)) void moe_warp_sum4_dpp_(float * o0, float * o1, float * o2, float * o3,
                                       float v0, float v1, float v2, float v3) {
    moe_warp_sum2_lane0_(o0, o1, v0, v1);
    moe_warp_sum2_lane0_(o2, o3, v2, v3);
}
static inline __attribute__((always_inline)) float moe_act_eval_(float x, u32 act_op) {
    if (act_op == 0u) return x;
    if (act_op == 1u) { float r = (x > 0.0f) ? x : 0.0f; return r * r; }
    if (act_op == 2u) return x * fast_rcpf_(1.0f + fast_expf_(-x));
    if (act_op == 3u) {
        float u = -1.5957691216057308f * x * (1.0f + 0.044715f * x * x);
        return x * fast_rcpf_(1.0f + fast_expf_(u));
    }
    if (act_op == 4u) return (x > 0.0f) ? x : 0.0f;
    if (act_op == 5u) {
        /* act_op == 5u: softcap-16 ReLU^2 matching elem.py w13f_tanh_fast_ */
        if (x <= 0.0f) return 0.0f;
        float e = fast_expf_(-0.125f * x);
        float t = 16.0f * ((1.0f - e) * fast_rcpf_(1.0f + e));
        return t * t;
    }
    return x;
}
""")

    MOE_BLK32_CORE = ("q4_1", "q5_0", "iq4_nl")
    MOE_SB256_TYPES = ("q2_k", "q3_k", "iq4_xs", "iq1_s", "iq1_m",
                        "iq2_xxs", "iq2_xs", "iq2_s", "iq3_xxs", "iq3_s",
                        "q5_k", "q6_k")
    MOE_CORE5 = ("q4_k", "q5_1", "q8_0", "q4_0", "mxfp4")
    MOE_GLU_EXT = ("q5_k", "q6_k", "iq2_s", "iq3_s", "iq4_xs")
    MOE_DN_EXT  = ("q5_k", "q6_k", "iq4_xs")
    MOE_WMMA_GLU = ("q4_k", "q5_1", "q8_0", "mxfp4", "q5_k", "q6_k", "iq2_s", "iq3_s", "iq4_xs")
    MOE_WMMA_DN  = ("q4_k", "q5_1", "q8_0", "mxfp4", "q5_k", "q6_k", "iq4_xs")
    MOE_EXT15 = MOE_BLK32_CORE + MOE_SB256_TYPES
    MOE_ALL20 = MOE_CORE5 + MOE_EXT15

    BLK_INFO = {
        "q4_k":    (256, 144),
        "q8_0":    (32,  34),
        "mxfp4":   (32,  17),
        "q4_0":    (32,  18),
        "q4_1":    (32,  20),
        "q5_0":    (32,  22),
        "q5_1":    (32,  24),
        "iq4_nl":  (32,  18),
        "q2_k":    (256, 84),
        "q3_k":    (256, 110),
        "iq4_xs":  (256, 136),
        "iq1_s":   (256, 50),
        "iq1_m":   (256, 56),
        "iq2_xxs": (256, 66),
        "iq2_xs":  (256, 74),
        "iq2_s":   (256, 82),
        "iq3_xxs": (256, 98),
        "iq3_s":   (256, 110),
        "q5_k":    (256, 176),
        "q6_k":    (256, 210),
    }
    q_base_map = {"q4_0": 2, "q4_1": 4, "q5_0": 6, "q5_1": 8, "iq4_nl": 2}

    def rbytes_expr(tname):
        bsz, bby = BLK_INFO[tname]
        sh = 5 if bsz == 32 else 8
        return f"(k >> {sh}) * {bby}u"

    def _ro(o_expr, roff):
        return f"({o_expr}) + {roff}" if roff else o_expr

    def _moe_slc_grp(arm_fn, ind="            "):
        return (
            f"{ind}if (__builtin_expect(kfd_slc != 0u, 1)) {{\n"
            f"{arm_fn('moe_ld_dec_slc')}\n"
            f"{ind}}} else {{\n"
            f"{arm_fn('moe_ld_c')}\n"
            f"{ind}}}"
        )

    # =========================================================================
    # SHARED M=1 N-ROW (2 or 4) INNER LOOP BUILDER (ALL 17 TYPES!)
    # Low VGPRs (<=96 VGPRs!) via sched_barrier between halves & row pairs!
    # =========================================================================
    def _m1_inner(tname, ld, rsrcs=None, sw_pipe=True, use_voff=False, burst=False):
        if rsrcs is None:
            rsrcs = [("ra0", ""), ("ra1", ""), ("ra2", ""), ("ra3", "")]
        nrows = len(rsrcs)
        bsz, bby = BLK_INFO[tname]

        if bsz == 32:
            def _ld_call(fn, kind, rn, vo, ro):
                return f"{fn}_so_{kind}_({rn}, {vo}, {ro})" if ro else f"{fn}_{kind}_({rn}, {vo})"

            def ld_all_blk32(s, o, ind="            "):
                decls = []
                for r in range(nrows):
                    if tname in ("q4_0", "iq4_nl"): decls.append(f"u16 d{r}_{s};")
                    elif tname == "q4_1": decls.append(f"u32 dm{r}_{s};")
                    elif tname == "q5_0": decls.append(f"u16 d{r}_{s}; u32 h{r}_{s};")
                    else: decls.append(f"u32x2 h{r}_{s};")
                decls.append(" ".join(f"u32x2 q{r}_{s};" for r in range(nrows)))
                decl_str = f"{ind}" + " ".join(decls) + f"\n{ind}u32 _qo_{s} = ({o}) + q_add;\n"
                def _arm(fn):
                    hs = []
                    for r, (rn, ro) in enumerate(rsrcs):
                        if tname in ("q4_0", "iq4_nl"):
                            hs.append(f"d{r}_{s} = {_ld_call(fn, 'b16', rn, o, ro)};")
                        elif tname == "q4_1":
                            hs.append(f"dm{r}_{s} = {_ld_call(fn, 'b32', rn, o, ro)};")
                        elif tname == "q5_0":
                            hs.append(f"d{r}_{s} = {_ld_call(fn, 'b16', rn, o, ro)}; h{r}_{s} = {_ld_call(fn, 'b32', rn, f'({o}) + 2u', ro)};")
                        else:
                            hs.append(f"h{r}_{s} = {_ld_call(fn, 'b64', rn, o, ro)};")
                    qs = [f"q{r}_{s} = {_ld_call(fn, 'b64', rn, f'_qo_{s}', ro)};" for r, (rn, ro) in enumerate(rsrcs)]
                    return f"{ind}    " + " ".join(hs) + f"\n{ind}    " + " ".join(qs)
                return decl_str + _moe_slc_grp(_arm, ind)

            def cp_all():
                ps = []
                for r in range(nrows):
                    if tname in ("q4_0", "iq4_nl"): ps.append(f"d{r}_c=d{r}_n;")
                    elif tname == "q4_1": ps.append(f"dm{r}_c=dm{r}_n;")
                    elif tname == "q5_0": ps.append(f"d{r}_c=d{r}_n; h{r}_c=h{r}_n;")
                    else: ps.append(f"h{r}_c=h{r}_n;")
                    ps.append(f"q{r}_c=q{r}_n;")
                return " ".join(ps)

            ld_b = """                moe_cf32p_t bp_ = bf + b_c * 32u + half * 8u;
                f32x4 bl0_ = *(moe_cf32x4p_t)(bp_ + 0u),  bl1_ = *(moe_cf32x4p_t)(bp_ + 4u);
                f32x4 bh0_ = *(moe_cf32x4p_t)(bp_ + 16u), bh1_ = *(moe_cf32x4p_t)(bp_ + 20u);"""

            def _split_calls(fmt):
                c01 = " ".join(fmt(r) for r in range(min(2, nrows)))
                if nrows <= 2:
                    return c01
                c23 = " ".join(fmt(r) for r in range(2, nrows))
                return f"{c01}\n                __builtin_amdgcn_sched_barrier(0);\n                {c23}"

            if tname == "q4_0":
                row_calls = _split_calls(lambda r: f"MOE_ONE_(acc{r}, d{r}_c, q{r}_c);")
                comp = f"""                float bsum_ = 8.0f * (((bl0_[0]+bl0_[1])+(bl0_[2]+bl0_[3])) + ((bl1_[0]+bl1_[1])+(bl1_[2]+bl1_[3]))
                                    + ((bh0_[0]+bh0_[1])+(bh0_[2]+bh0_[3])) + ((bh1_[0]+bh1_[1])+(bh1_[2]+bh1_[3])));
                #define MOE_ONE_(ACC_, D_, Q_) do {{ \\
                    float p_ = dot4_u8_f32x4_((Q_)[0] & 0x0f0f0f0fu, bl0_) + dot4_u8_f32x4_(((Q_)[0] >> 4) & 0x0f0f0f0fu, bh0_) \\
                             + dot4_u8_f32x4_((Q_)[1] & 0x0f0f0f0fu, bl1_) + dot4_u8_f32x4_(((Q_)[1] >> 4) & 0x0f0f0f0fu, bh1_); \\
                    (ACC_) += fp16_to_f32(D_) * (p_ - bsum_); \\
                }} while (0)
                {row_calls}
                #undef MOE_ONE_"""
            elif tname == "q4_1":
                row_calls = _split_calls(lambda r: f"MOE_ONE_(acc{r}, dm{r}_c, q{r}_c);")
                comp = f"""                float bsum_ = (((bl0_[0]+bl0_[1])+(bl0_[2]+bl0_[3])) + ((bl1_[0]+bl1_[1])+(bl1_[2]+bl1_[3])))
                            + (((bh0_[0]+bh0_[1])+(bh0_[2]+bh0_[3])) + ((bh1_[0]+bh1_[1])+(bh1_[2]+bh1_[3])));
                #define MOE_ONE_(ACC_, DM_, Q_) do {{ \\
                    float p_ = dot4_u8_f32x4_((Q_)[0] & 0x0f0f0f0fu, bl0_) + dot4_u8_f32x4_(((Q_)[0] >> 4) & 0x0f0f0f0fu, bh0_) \\
                             + dot4_u8_f32x4_((Q_)[1] & 0x0f0f0f0fu, bl1_) + dot4_u8_f32x4_(((Q_)[1] >> 4) & 0x0f0f0f0fu, bh1_); \\
                    (ACC_) += fp16_to_f32((u16)(DM_)) * p_ + fp16_to_f32((u16)((DM_) >> 16)) * bsum_; \\
                }} while (0)
                {row_calls}
                #undef MOE_ONE_"""
            elif tname == "q5_0":
                row_calls = _split_calls(lambda r: f"MOE_ONE_(acc{r}, d{r}_c, h{r}_c, q{r}_c);")
                comp = f"""                float bsum_ = 16.0f * ((((bl0_[0]+bl0_[1])+(bl0_[2]+bl0_[3])) + ((bl1_[0]+bl1_[1])+(bl1_[2]+bl1_[3])))
                                     + (((bh0_[0]+bh0_[1])+(bh0_[2]+bh0_[3])) + ((bh1_[0]+bh1_[1])+(bh1_[2]+bh1_[3]))));
                #define MOE_ONE_(ACC_, D_, H_, Q_) do {{ \\
                    u32 hlo_ = (H_) >> qh_lo, hhi_ = (H_) >> qh_hi; \\
                    float p_ = dot4_u8_f32x4_(((Q_)[0] & 0x0f0f0f0fu) | moe_q5_hb4_(hlo_), bl0_) \\
                             + dot4_u8_f32x4_((((Q_)[0] >> 4) & 0x0f0f0f0fu) | moe_q5_hb4_(hhi_), bh0_) \\
                             + dot4_u8_f32x4_(((Q_)[1] & 0x0f0f0f0fu) | moe_q5_hb4_(hlo_ >> 4), bl1_) \\
                             + dot4_u8_f32x4_((((Q_)[1] >> 4) & 0x0f0f0f0fu) | moe_q5_hb4_(hhi_ >> 4), bh1_); \\
                    (ACC_) += fp16_to_f32(D_) * (p_ - bsum_); \\
                }} while (0)
                {row_calls}
                #undef MOE_ONE_"""
            elif tname == "q5_1":
                row_calls = _split_calls(lambda r: f"MOE_ONE_(acc{r}, h{r}_c, q{r}_c);")
                comp = f"""                float bsum_ = (((bl0_[0]+bl0_[1])+(bl0_[2]+bl0_[3])) + ((bl1_[0]+bl1_[1])+(bl1_[2]+bl1_[3])))
                            + (((bh0_[0]+bh0_[1])+(bh0_[2]+bh0_[3])) + ((bh1_[0]+bh1_[1])+(bh1_[2]+bh1_[3])));
                #define MOE_ONE_(ACC_, H_, Q_) do {{ \\
                    u32 hlo_ = (H_)[1] >> qh_lo, hhi_ = (H_)[1] >> qh_hi; \\
                    float p_ = dot4_u8_f32x4_(((Q_)[0] & 0x0f0f0f0fu) | moe_q5_hb4_(hlo_), bl0_) \\
                             + dot4_u8_f32x4_((((Q_)[0] >> 4) & 0x0f0f0f0fu) | moe_q5_hb4_(hhi_), bh0_) \\
                             + dot4_u8_f32x4_(((Q_)[1] & 0x0f0f0f0fu) | moe_q5_hb4_(hlo_ >> 4), bl1_) \\
                             + dot4_u8_f32x4_((((Q_)[1] >> 4) & 0x0f0f0f0fu) | moe_q5_hb4_(hhi_ >> 4), bh1_); \\
                    (ACC_) += fp16_to_f32((u16)(H_)[0]) * p_ + fp16_to_f32((u16)((H_)[0] >> 16)) * bsum_; \\
                }} while (0)
                {row_calls}
                #undef MOE_ONE_"""
            else:
                row_calls = _split_calls(lambda r: f"MOE_ONE_(acc{r}, d{r}_c, q{r}_c);")
                comp = f"""                float bsum_ = 128.0f * ((((bl0_[0]+bl0_[1])+(bl0_[2]+bl0_[3])) + ((bl1_[0]+bl1_[1])+(bl1_[2]+bl1_[3])))
                                      + (((bh0_[0]+bh0_[1])+(bh0_[2]+bh0_[3])) + ((bh1_[0]+bh1_[1])+(bh1_[2]+bh1_[3]))));
                #define MOE_ONE_(ACC_, D_, Q_) do {{ \\
                    float p_ = dot4_u8_f32x4_(moe_iq4nl_u8x4_((Q_)[0] & 0x0f0f0f0fu), bl0_) \\
                             + dot4_u8_f32x4_(moe_iq4nl_u8x4_(((Q_)[0] >> 4) & 0x0f0f0f0fu), bh0_) \\
                             + dot4_u8_f32x4_(moe_iq4nl_u8x4_((Q_)[1] & 0x0f0f0f0fu), bl1_) \\
                             + dot4_u8_f32x4_(moe_iq4nl_u8x4_(((Q_)[1] >> 4) & 0x0f0f0f0fu), bh1_); \\
                    (ACC_) += fp16_to_f32(D_) * (p_ - bsum_); \\
                }} while (0)
                {row_calls}
                #undef MOE_ONE_"""
            qh_decl = "        const u32 qh_lo = half * 8u, qh_hi = 16u + half * 8u;\n" if tname in ("q5_0", "q5_1") else ""
            if not sw_pipe:
                return f"""
        const u32 nblocks = k >> 5, bi_l = lane >> 1, half = lane & 1u, q_add = {q_base_map[tname]}u + half * 8u;
{qh_decl}        #pragma clang loop unroll(disable)
        for (u32 b_c = bi_l; b_c < nblocks; b_c += 16u) {{
            u32 o_c = b_c * {bby}u;
{ld_b}
{ld_all_blk32("c", "o_c", "            ")}
            __builtin_amdgcn_sched_barrier(0);
{comp}
        }}"""
            return f"""
        const u32 nblocks = k >> 5;
        const u32 nsteps  = nblocks >> 4;
        const u32 bi_l    = lane >> 1;
        const u32 half    = lane & 1u;
        const u32 q_add   = {q_base_map[tname]}u + half * 8u;
{qh_decl}        if (nsteps > 0u) {{
            u32 b_c = bi_l, o_c = b_c * {bby}u;
{ld_all_blk32("c", "o_c", "            ")}
            #pragma clang loop unroll(disable)
            for (u32 s = 1u; s < nsteps; ++s) {{
{ld_b}
                u32 b_n = s * 16u + bi_l, o_n = b_n * {bby}u;
{ld_all_blk32("n", "o_n", "                ")}
                __builtin_amdgcn_sched_barrier(0);
{comp}
                b_c = b_n; {cp_all()}
            }}
            {{
{ld_b}
{comp}
            }}
        }}
        for (u32 b_c = (nsteps << 4) + bi_l; b_c < nblocks; b_c += 16u) {{
            u32 o_c = b_c * {bby}u;
{ld_b}
{ld_all_blk32("c", "o_c", "            ")}
            __builtin_amdgcn_sched_barrier(0);
{comp}
        }}"""

        # --- 256-elem SB types: 8L/SB wide loads with strict VGPR discipline! ---
        if tname == "iq4_xs":
            h_lds = "\n".join(f"            u32x2 h{r} = {ld}_b64_({rn}, {_ro('o_c', ro)}); u32x4 q{r} = {ld}_b128_({rn}, {_ro('o_c', ro)} + q_off);" for r, (rn, ro) in enumerate(rsrcs))
            dls   = "\n".join(f"            float dl{r}_ = fp16_to_f32((u16)h{r}[0]) * (float)((i32)(((h{r}[1] >> ls_sh) & 15u) | (((h{r}[0] >> (16u + hs_sh)) & 3u) << 4)) - 32);" for r in range(nrows))
            ps_i  = ", ".join(f"p{r}_ = 0.0f" for r in range(nrows))
            ps_u  = "\n".join(
                f"                p{r}_ += dot4_u8_f32x4_(moe_iq4nl_u8x4_(q{r}[w_] & 0x0f0f0f0fu), bl_) + dot4_u8_f32x4_(moe_iq4nl_u8x4_((q{r}[w_] >> 4) & 0x0f0f0f0fu), bh_);"
                for r in range(nrows))
            accs  = " ".join(f"acc{r} += dl{r}_ * (p{r}_ - b128_);" for r in range(nrows))
            return f"""
        const u32 nblocks = k >> 8;
        const u32 sb = lane >> 3, ib = lane & 7u;
        const u32 q_off = 8u + ib * 16u, b_off = ib * 32u, ls_sh = 4u * ib, hs_sh = 2u * ib;
        #pragma clang loop unroll(disable)
        for (u32 i_c = sb; i_c < nblocks; i_c += 4u) {{
            u32 o_c = i_c * 136u;
{h_lds}
            __builtin_amdgcn_sched_barrier(0);
{dls}
            float {ps_i}, bsum_ = 0.0f;
            moe_cf32p_t bp_ = bf + i_c * 256u + b_off;
            #pragma unroll
            for (u32 w_ = 0u; w_ < 4u; ++w_) {{
                f32x4 bl_ = *(moe_cf32x4p_t)(bp_ + w_ * 4u);
                f32x4 bh_ = *(moe_cf32x4p_t)(bp_ + 16u + w_ * 4u);
                bsum_ += ((bl_[0]+bl_[1])+(bl_[2]+bl_[3])) + ((bh_[0]+bh_[1])+(bh_[2]+bh_[3]));
{ps_u}
            }}
            float b128_ = 128.0f * bsum_;
            {accs}
        }}"""

        if tname == "iq2_s":
            lds = "\n".join(
                f"            u16 d{r} = {ld}_b16_({rn}, {_ro('o_c', ro)}); u32 ql{r} = {ld}_b32_({rn}, {_ro('o_c', ro)} + q_o); u32 sg{r} = {ld}_b32_({rn}, {_ro('o_c', ro)} + s_o); u8 qh{r} = {ld}_b8_({rn}, {_ro('o_c', ro)} + 66u + ib); u8 sc{r} = {ld}_b8_({rn}, {_ro('o_c', ro)} + 74u + ib);"
                for r, (rn, ro) in enumerate(rsrcs))
            def _iq2s_half(is_hi):
                ql_sh = " >> 16" if is_hi else ""
                sg_sh = " >> 16" if is_hi else ""
                qh_sh = " >> 4" if is_hi else ""
                sc_e  = lambda r: f"((u32)sc{r} >> 4)" if is_hi else f"((u32)sc{r} & 15u)"
                bo    = 16 if is_hi else 0
                g_lds = "\n".join(
                    f"                u32 qh{r}_ = (u32)qh{r}{qh_sh}; u32 ql{r}_ = ql{r}{ql_sh}; u32 g0_{r} = moe_iq2s_grid_u32[(ql{r}_ & 0xffu) | ((qh{r}_ << 8) & 0x300u)]; u32 g1_{r} = moe_iq2s_grid_u32[((ql{r}_ >> 8) & 0xffu) | ((qh{r}_ << 6) & 0x300u)];"
                    for r in range(nrows))
                dots  = "\n".join(
                    f"                {{ float db_ = fp16_to_f32(d{r}) * (0.5f + (float){sc_e(r)}) * 0.25f; u32 s_ = sg{r}{sg_sh}; acc{r} += db_ * (moe_dot4_u8_sgn_(moe_iq2_u8x4_(g0_{r} & 0x03030303u), s_, b0_) + moe_dot4_u8_sgn_(moe_iq2_u8x4_((g0_{r} >> 4) & 0x03030303u), s_ >> 4, b1_) + moe_dot4_u8_sgn_(moe_iq2_u8x4_(g1_{r} & 0x03030303u), s_ >> 8, b2_) + moe_dot4_u8_sgn_(moe_iq2_u8x4_((g1_{r} >> 4) & 0x03030303u), s_ >> 12, b3_)); }}"
                    for r in range(nrows))
                return f"""            {{
                f32x4 b0_ = *(moe_cf32x4p_t)(bp_ + {bo}u), b1_ = *(moe_cf32x4p_t)(bp_ + {bo+4}u);
                f32x4 b2_ = *(moe_cf32x4p_t)(bp_ + {bo+8}u), b3_ = *(moe_cf32x4p_t)(bp_ + {bo+12}u);
{g_lds}
                __builtin_amdgcn_sched_barrier(0);
{dots}
            }}"""
            return f"""
        const u32 nblocks = k >> 8;
        const u32 sb = lane >> 3, ib = lane & 7u;
        const u32 q_o = 2u + ib * 4u, s_o = 34u + ib * 4u, b_off = ib * 32u;
        #pragma clang loop unroll(disable)
        for (u32 i_c = sb; i_c < nblocks; i_c += 4u) {{
            u32 o_c = i_c * 82u;
{lds}
            moe_cf32p_t bp_ = bf + i_c * 256u + b_off;
            __builtin_amdgcn_sched_barrier(0);
{_iq2s_half(False)}
{_iq2s_half(True)}
        }}"""

        if tname == "iq2_xxs":
            lds = "\n".join(
                f"            u16 d{r} = {ld}_b16_({rn}, {_ro('o_c', ro)}); u32x2 qa{r} = {ld}_b64_({rn}, {_ro('o_c', ro)} + q_o);"
                for r, (rn, ro) in enumerate(rsrcs))
            def _iq2xxs_half(is_hi):
                qsh = " >> 16" if is_hi else ""
                ssh0, ssh1 = (14, 21) if is_hi else (0, 7)
                bo = 16 if is_hi else 0
                g_lds = "\n".join(
                    f"                u32 q{r}_ = qa{r}[0]{qsh}; u32 g0_{r} = moe_iq2xxs_grid_u32[q{r}_ & 0xffu], g1_{r} = moe_iq2xxs_grid_u32[(q{r}_ >> 8) & 0xffu];"
                    for r in range(nrows))
                dots = "\n".join(
                    f"                {{ float db_ = fp16_to_f32(d{r}) * (0.5f + (float)(qa{r}[1] >> 28)) * 0.25f; u32 s0_ = moe_ksigns7_((qa{r}[1] >> {ssh0}u) & 127u), s1_ = moe_ksigns7_((qa{r}[1] >> {ssh1}u) & 127u); acc{r} += db_ * (moe_dot4_u8_sgn_(moe_iq2_u8x4_(g0_{r} & 0x03030303u), s0_, b0_) + moe_dot4_u8_sgn_(moe_iq2_u8x4_((g0_{r} >> 4) & 0x03030303u), s0_ >> 4, b1_) + moe_dot4_u8_sgn_(moe_iq2_u8x4_(g1_{r} & 0x03030303u), s1_, b2_) + moe_dot4_u8_sgn_(moe_iq2_u8x4_((g1_{r} >> 4) & 0x03030303u), s1_ >> 4, b3_)); }}"
                    for r in range(nrows))
                return f"""            {{
                f32x4 b0_ = *(moe_cf32x4p_t)(bp_ + {bo}u), b1_ = *(moe_cf32x4p_t)(bp_ + {bo+4}u);
                f32x4 b2_ = *(moe_cf32x4p_t)(bp_ + {bo+8}u), b3_ = *(moe_cf32x4p_t)(bp_ + {bo+12}u);
{g_lds}
                __builtin_amdgcn_sched_barrier(0);
{dots}
            }}"""
            return f"""
        const u32 nblocks = k >> 8;
        const u32 sb = lane >> 3, ib = lane & 7u;
        const u32 q_o = 2u + ib * 8u, b_off = ib * 32u;
        #pragma clang loop unroll(disable)
        for (u32 i_c = sb; i_c < nblocks; i_c += 4u) {{
            u32 o_c = i_c * 66u;
{lds}
            moe_cf32p_t bp_ = bf + i_c * 256u + b_off;
            __builtin_amdgcn_sched_barrier(0);
{_iq2xxs_half(False)}
{_iq2xxs_half(True)}
        }}"""

        if tname == "iq2_xs":
            lds = "\n".join(
                f"            u16 d{r} = {ld}_b16_({rn}, {_ro('o_c', ro)}); u32x2 qs{r} = {ld}_b64_({rn}, {_ro('o_c', ro)} + q_o); u8 sc{r} = {ld}_b8_({rn}, {_ro('o_c', ro)} + 66u + ib);"
                for r, (rn, ro) in enumerate(rsrcs))
            def _iq2xs_half(hi):
                bo = 16 if hi else 0
                sc_e = lambda r: f"((u32)sc{r} >> 4)" if hi else f"((u32)sc{r} & 15u)"
                g_lds = "\n".join(
                    f"                u32 q0_{r} = qs{r}[{hi}] & 0xffffu, q1_{r} = qs{r}[{hi}] >> 16; u32 g0_{r} = moe_iq2xs_grid_u32[q0_{r} & 511u], g1_{r} = moe_iq2xs_grid_u32[q1_{r} & 511u];"
                    for r in range(nrows))
                dots = "\n".join(
                    f"                {{ float db_ = fp16_to_f32(d{r}) * (0.5f + (float){sc_e(r)}) * 0.25f; u32 s0_ = moe_ksigns7_((q0_{r} >> 9) & 127u), s1_ = moe_ksigns7_((q1_{r} >> 9) & 127u); acc{r} += db_ * (moe_dot4_u8_sgn_(moe_iq2_u8x4_(g0_{r} & 0x03030303u), s0_, b0_) + moe_dot4_u8_sgn_(moe_iq2_u8x4_((g0_{r} >> 4) & 0x03030303u), s0_ >> 4, b1_) + moe_dot4_u8_sgn_(moe_iq2_u8x4_(g1_{r} & 0x03030303u), s1_, b2_) + moe_dot4_u8_sgn_(moe_iq2_u8x4_((g1_{r} >> 4) & 0x03030303u), s1_ >> 4, b3_)); }}"
                    for r in range(nrows))
                return f"""            {{
                f32x4 b0_ = *(moe_cf32x4p_t)(bp_ + {bo}u), b1_ = *(moe_cf32x4p_t)(bp_ + {bo+4}u);
                f32x4 b2_ = *(moe_cf32x4p_t)(bp_ + {bo+8}u), b3_ = *(moe_cf32x4p_t)(bp_ + {bo+12}u);
{g_lds}
                __builtin_amdgcn_sched_barrier(0);
{dots}
            }}"""
            return f"""
        const u32 nblocks = k >> 8;
        const u32 sb = lane >> 3, ib = lane & 7u;
        const u32 q_o = 2u + ib * 8u, b_off = ib * 32u;
        #pragma clang loop unroll(disable)
        for (u32 i_c = sb; i_c < nblocks; i_c += 4u) {{
            u32 o_c = i_c * 74u;
{lds}
            moe_cf32p_t bp_ = bf + i_c * 256u + b_off;
            __builtin_amdgcn_sched_barrier(0);
{_iq2xs_half(0)}
{_iq2xs_half(1)}
        }}"""

        if tname == "iq3_xxs":
            lds = "\n".join(
                f"            u16 d{r} = {ld}_b16_({rn}, {_ro('o_c', ro)}); u32x2 qs{r} = {ld}_b64_({rn}, {_ro('o_c', ro)} + q_o); u32 ss{r} = {ld}_b32_({rn}, {_ro('o_c', ro)} + s_o);"
                for r, (rn, ro) in enumerate(rsrcs))
            def _iq3xxs_half(hi):
                bo = 16 if hi else 0
                ssh0, ssh1 = (14, 21) if hi else (0, 7)
                dots = "\n".join(
                    f"                {{ float db_ = fp16_to_f32(d{r}) * (0.5f + (float)(ss{r} >> 28)) * 0.5f; u32 qw_ = qs{r}[{hi}]; u32 g0_ = iq3xxs_grid[qw_ & 0xffu], g1_ = iq3xxs_grid[(qw_ >> 8) & 0xffu], g2_ = iq3xxs_grid[(qw_ >> 16) & 0xffu], g3_ = iq3xxs_grid[qw_ >> 24]; u32 s0_ = moe_ksigns7_((ss{r} >> {ssh0}u) & 127u), s1_ = moe_ksigns7_((ss{r} >> {ssh1}u) & 127u); acc{r} += db_ * (moe_dot4_u8_sgn_(g0_, s0_, b0_) + moe_dot4_u8_sgn_(g1_, s0_ >> 4, b1_) + moe_dot4_u8_sgn_(g2_, s1_, b2_) + moe_dot4_u8_sgn_(g3_, s1_ >> 4, b3_)); }}"
                    for r in range(nrows))
                return f"""            {{
                f32x4 b0_ = *(moe_cf32x4p_t)(bp_ + {bo}u), b1_ = *(moe_cf32x4p_t)(bp_ + {bo+4}u);
                f32x4 b2_ = *(moe_cf32x4p_t)(bp_ + {bo+8}u), b3_ = *(moe_cf32x4p_t)(bp_ + {bo+12}u);
{dots}
            }}"""
            return f"""
        const u32 nblocks = k >> 8;
        const u32 sb = lane >> 3, ib = lane & 7u;
        const u32 q_o = 2u + ib * 8u, s_o = 66u + ib * 4u, b_off = ib * 32u;
        #pragma clang loop unroll(disable)
        for (u32 i_c = sb; i_c < nblocks; i_c += 4u) {{
            u32 o_c = i_c * 98u;
{lds}
            moe_cf32p_t bp_ = bf + i_c * 256u + b_off;
            __builtin_amdgcn_sched_barrier(0);
{_iq3xxs_half(0)}
{_iq3xxs_half(1)}
        }}"""

        if tname == "iq3_s":
            lds = "\n".join(
                f"            u16 d{r} = {ld}_b16_({rn}, {_ro('o_c', ro)}); u32x2 qs{r} = {ld}_b64_({rn}, {_ro('o_c', ro)} + q_o); u8 qh{r} = {ld}_b8_({rn}, {_ro('o_c', ro)} + 66u + ib); u32 sg{r} = {ld}_b32_({rn}, {_ro('o_c', ro)} + sg_o); u8 sc{r} = {ld}_b8_({rn}, {_ro('o_c', ro)} + sc_o);"
                for r, (rn, ro) in enumerate(rsrcs))
            def _iq3s_half(hi):
                bo = 16 if hi else 0
                qh_sh = " >> 4" if hi else ""
                sg_sh = " >> 16" if hi else ""
                dots = "\n".join(
                    f"                {{ u32 nib_ = (ib & 1u) ? ((u32)sc{r} >> 4) : ((u32)sc{r} & 15u); float db_ = fp16_to_f32(d{r}) * (1.0f + 2.0f * (float)nib_); u32 qw_ = qs{r}[{hi}], qh4_ = (u32)qh{r}{qh_sh}; u32 g0_ = iq3s_grid[(qw_ & 0xffu) | ((qh4_ & 1u) << 8)], g1_ = iq3s_grid[((qw_ >> 8) & 0xffu) | (((qh4_ >> 1) & 1u) << 8)], g2_ = iq3s_grid[((qw_ >> 16) & 0xffu) | (((qh4_ >> 2) & 1u) << 8)], g3_ = iq3s_grid[(qw_ >> 24) | (((qh4_ >> 3) & 1u) << 8)]; u32 s_ = sg{r}{sg_sh}; acc{r} += db_ * (moe_dot4_u8_sgn_(g0_, s_, b0_) + moe_dot4_u8_sgn_(g1_, s_ >> 4, b1_) + moe_dot4_u8_sgn_(g2_, s_ >> 8, b2_) + moe_dot4_u8_sgn_(g3_, s_ >> 12, b3_)); }}"
                    for r in range(nrows))
                return f"""            {{
                f32x4 b0_ = *(moe_cf32x4p_t)(bp_ + {bo}u), b1_ = *(moe_cf32x4p_t)(bp_ + {bo+4}u);
                f32x4 b2_ = *(moe_cf32x4p_t)(bp_ + {bo+8}u), b3_ = *(moe_cf32x4p_t)(bp_ + {bo+12}u);
{dots}
            }}"""
            return f"""
        const u32 nblocks = k >> 8;
        const u32 sb = lane >> 3, ib = lane & 7u;
        const u32 q_o = 2u + ib * 8u, sg_o = 74u + ib * 4u, sc_o = 106u + (ib >> 1), b_off = ib * 32u;
        #pragma clang loop unroll(disable)
        for (u32 i_c = sb; i_c < nblocks; i_c += 4u) {{
            u32 o_c = i_c * 110u;
{lds}
            moe_cf32p_t bp_ = bf + i_c * 256u + b_off;
            __builtin_amdgcn_sched_barrier(0);
{_iq3s_half(0)}
{_iq3s_half(1)}
        }}"""

        if tname == "iq1_m":
            lds8 = "\n".join(
                f"                u32x2 scw{r} = {ld}_b64_({rn}, {_ro('o_c', ro)} + 48u); u32 qs{r} = {ld}_b32_({rn}, {_ro('o_c', ro)} + q_o); u16 qh{r} = {ld}_b16_({rn}, {_ro('o_c', ro)} + h_o);"
                for r, (rn, ro) in enumerate(rsrcs))
            pre_sc8 = "\n".join(
                f"                float dl0_{r}, dl1_{r}; {{ u16 s0_=(u16)scw{r}[0], s1_=(u16)(scw{r}[0]>>16), s2_=(u16)scw{r}[1], s3_=(u16)(scw{r}[1]>>16); u16 sf_=(u16)((s0_>>12)|((s1_>>8)&0x00f0u)|((s2_>>4)&0x0f00u)|(s3_&0xf000u)); float df_=fp16_to_f32(sf_); u32 scu_=(scw{r}[sc_wi]>>sc_sh16)>>sc_sh6; dl0_{r}=df_*(float)(2u*(scu_&7u)+1u); dl1_{r}=df_*(float)(2u*((scu_>>3)&7u)+1u); }}"
                for r in range(nrows))
            def _iq1m8_half(is_hi):
                bo = 16 if is_hi else 0
                qsh = " >> 16" if is_hi else ""
                hsh = " >> 8" if is_hi else ""
                dl_nm = "dl1" if is_hi else "dl0"
                g_lds = "\n".join(
                    f"                    u32 q{r}_ = qs{r}{qsh}, h{r}_ = (u32)qh{r}{hsh}; u32 g0_{r} = moe_iq1s_grid_u32[(q{r}_ & 0xffu) | ((h{r}_ << 8) & 0x700u)], g1_{r} = moe_iq1s_grid_u32[((q{r}_ >> 8) & 0xffu) | ((h{r}_ << 4) & 0x700u)];"
                    for r in range(nrows))
                dots = "\n".join(
                    f"                    {{ float dlt0_=(h{r}_&0x08u)?-1.125f:-0.875f, dlt1_=(h{r}_&0x80u)?-1.125f:-0.875f; float sm0_=dot4_u8_f32x4_(g0_{r}&0x03030303u,b0_)+dot4_u8_f32x4_((g0_{r}>>4)&0x03030303u,b1_)+dlt0_*bsum01_; float sm1_=dot4_u8_f32x4_(g1_{r}&0x03030303u,b2_)+dot4_u8_f32x4_((g1_{r}>>4)&0x03030303u,b3_)+dlt1_*bsum23_; acc{r} += {dl_nm}_{r} * (sm0_ + sm1_); }}"
                    for r in range(nrows))
                return f"""                {{
                    f32x4 b0_ = *(moe_cf32x4p_t)(bp_ + {bo}u), b1_ = *(moe_cf32x4p_t)(bp_ + {bo+4}u);
                    f32x4 b2_ = *(moe_cf32x4p_t)(bp_ + {bo+8}u), b3_ = *(moe_cf32x4p_t)(bp_ + {bo+12}u);
{g_lds}
                    __builtin_amdgcn_sched_barrier(0);
                    float bsum01_ = ((b0_[0]+b0_[1])+(b0_[2]+b0_[3])) + ((b1_[0]+b1_[1])+(b1_[2]+b1_[3]));
                    float bsum23_ = ((b2_[0]+b2_[1])+(b2_[2]+b2_[3])) + ((b3_[0]+b3_[1])+(b3_[2]+b3_[3]));
{dots}
                }}"""
            lds16 = "\n".join(
                f"                u32x2 scw{r} = {ld}_b64_({rn}, {_ro('o_c', ro)} + 48u); u16 qs{r} = {ld}_b16_({rn}, {_ro('o_c', ro)} + g16 * 2u); u8 qh{r} = {ld}_b8_({rn}, {_ro('o_c', ro)} + 32u + g16);"
                for r, (rn, ro) in enumerate(rsrcs))
            g16_lds = "\n".join(
                f"                u32 g0_{r} = moe_iq1s_grid_u32[((u32)qs{r} & 0xffu) | (((u32)qh{r} << 8) & 0x700u)], g1_{r} = moe_iq1s_grid_u32[((u32)qs{r} >> 8) | (((u32)qh{r} << 4) & 0x700u)];"
                for r in range(nrows))
            d16_dots = "\n".join(
                f"                {{ u16 s0_=(u16)scw{r}[0], s1_=(u16)(scw{r}[0]>>16), s2_=(u16)scw{r}[1], s3_=(u16)(scw{r}[1]>>16); u16 sf_=(u16)((s0_>>12)|((s1_>>8)&0x00f0u)|((s2_>>4)&0x0f00u)|(s3_&0xf000u)); u32 scu_=(scw{r}[sc_wi]>>sc_sh16)&0xffffu; float dl_=fp16_to_f32(sf_)*(float)(2u*((scu_>>sc_sh6)&7u)+1u); float dlt0_=(qh{r}&0x08u)?-1.125f:-0.875f, dlt1_=(qh{r}&0x80u)?-1.125f:-0.875f; float sm0_=dot4_u8_f32x4_(g0_{r}&0x03030303u,b0_)+dot4_u8_f32x4_((g0_{r}>>4)&0x03030303u,b1_)+dlt0_*bsum01_; float sm1_=dot4_u8_f32x4_(g1_{r}&0x03030303u,b2_)+dot4_u8_f32x4_((g1_{r}>>4)&0x03030303u,b3_)+dlt1_*bsum23_; acc{r} += dl_ * (sm0_ + sm1_); }}"
                for r in range(nrows))
            return f"""
        const u32 nblocks = k >> 8;
        if (nblocks >= 4u) {{
            const u32 sb = lane >> 3, ib = lane & 7u;
            const u32 q_o = ib * 4u, h_o = 32u + ib * 2u, b_off = ib * 32u;
            const u32 sc_wi = ib >> 2, sc_sh16 = ((ib >> 1) & 1u) * 16u, sc_sh6 = 6u * (ib & 1u);
            #pragma clang loop unroll(disable)
            for (u32 i_c = sb; i_c < nblocks; i_c += 4u) {{
                u32 o_c = i_c * 56u;
{lds8}
                moe_cf32p_t bp_ = bf + i_c * 256u + b_off;
                __builtin_amdgcn_sched_barrier(0);
{pre_sc8}
{_iq1m8_half(False)}
{_iq1m8_half(True)}
            }}
        }} else {{
            const u32 sb = lane >> 4, g16 = lane & 15u, ib = g16 >> 1, half = g16 & 1u;
            const u32 sc_wi = ib >> 2, sc_sh16 = ((ib >> 1) & 1u) * 16u, sc_sh6 = 6u * (ib & 1u) + 3u * half;
            #pragma clang loop unroll(disable)
            for (u32 i_c = sb; i_c < nblocks; i_c += 2u) {{
                u32 o_c = i_c * 56u;
{lds16}
                moe_cf32p_t bp_ = bf + i_c * 256u + g16 * 16u;
                f32x4 b0_ = *(moe_cf32x4p_t)(bp_ + 0u), b1_ = *(moe_cf32x4p_t)(bp_ + 4u);
                f32x4 b2_ = *(moe_cf32x4p_t)(bp_ + 8u), b3_ = *(moe_cf32x4p_t)(bp_ + 12u);
                __builtin_amdgcn_sched_barrier(0);
{g16_lds}
                __builtin_amdgcn_sched_barrier(0);
                float bsum01_ = ((b0_[0]+b0_[1])+(b0_[2]+b0_[3])) + ((b1_[0]+b1_[1])+(b1_[2]+b1_[3]));
                float bsum23_ = ((b2_[0]+b2_[1])+(b2_[2]+b2_[3])) + ((b3_[0]+b3_[1])+(b3_[2]+b3_[3]));
{d16_dots}
            }}
        }}"""

        if tname == "iq1_s":
            lds8 = "\n".join(
                f"            u16 d{r} = {ld}_b16_({rn}, {_ro('o_c', ro)}); u32 qs{r} = {ld}_b32_({rn}, {_ro('o_c', ro)} + q_o); u16 qh{r} = {ld}_b16_({rn}, {_ro('o_c', ro)} + h_o);"
                for r, (rn, ro) in enumerate(rsrcs))
            def _iq1s8_half(is_hi):
                bo = 16 if is_hi else 0
                qsh = " >> 16" if is_hi else ""
                hsh0, hsh1 = (6, 9) if is_hi else (0, 3)
                g_lds = "\n".join(
                    f"                u32 q{r}_ = qs{r}{qsh}; u32 g0_{r} = moe_iq1s_grid_u32[(q{r}_ & 0xffu) | ((((u32)qh{r} >> {hsh0}u) & 7u) << 8)], g1_{r} = moe_iq1s_grid_u32[((q{r}_ >> 8) & 0xffu) | ((((u32)qh{r} >> {hsh1}u) & 7u) << 8)];"
                    for r in range(nrows))
                dots = "\n".join(
                    f"                {{ float dl_ = fp16_to_f32(d{r}) * (float)(2u * (((u32)qh{r} >> 12) & 7u) + 1u); float dlt_ = (qh{r} & 0x8000u) ? -1.125f : -0.875f; float sm_ = dot4_u8_f32x4_(g0_{r} & 0x03030303u, b0_) + dot4_u8_f32x4_((g0_{r} >> 4) & 0x03030303u, b1_) + dot4_u8_f32x4_(g1_{r} & 0x03030303u, b2_) + dot4_u8_f32x4_((g1_{r} >> 4) & 0x03030303u, b3_); acc{r} += dl_ * (sm_ + dlt_ * bsum_); }}"
                    for r in range(nrows))
                return f"""            {{
                f32x4 b0_ = *(moe_cf32x4p_t)(bp_ + {bo}u), b1_ = *(moe_cf32x4p_t)(bp_ + {bo+4}u);
                f32x4 b2_ = *(moe_cf32x4p_t)(bp_ + {bo+8}u), b3_ = *(moe_cf32x4p_t)(bp_ + {bo+12}u);
{g_lds}
                __builtin_amdgcn_sched_barrier(0);
                float bsum_ = (((b0_[0]+b0_[1])+(b0_[2]+b0_[3])) + ((b1_[0]+b1_[1])+(b1_[2]+b1_[3])))
                            + (((b2_[0]+b2_[1])+(b2_[2]+b2_[3])) + ((b3_[0]+b3_[1])+(b3_[2]+b3_[3])));
{dots}
            }}"""
            return f"""
        const u32 nblocks = k >> 8;
        const u32 sb = lane >> 3, ib = lane & 7u;
        const u32 q_o = 2u + ib * 4u, h_o = 34u + ib * 2u, b_off = ib * 32u;
        #pragma clang loop unroll(disable)
        for (u32 i_c = sb; i_c < nblocks; i_c += 4u) {{
            u32 o_c = i_c * 50u;
{lds8}
            moe_cf32p_t bp_ = bf + i_c * 256u + b_off;
            __builtin_amdgcn_sched_barrier(0);
{_iq1s8_half(False)}
{_iq1s8_half(True)}
        }}"""

        if tname == "q2_k":
            lds = "\n".join(
                f"            u32 dm{r} = {ld}_b32_({rn}, {_ro('o_c', ro)} + 80u); u8 sc{r} = {ld}_b8_({rn}, {_ro('o_c', ro)} + g16); u32x4 q{r} = {ld}_b128_({rn}, {_ro('o_c', ro)} + q_o);"
                for r, (rn, ro) in enumerate(rsrcs))
            rcalls = " ".join(f"MOE_Q2K_ROW_(acc{r}, dm{r}, sc{r}, q{r});" for r in range(nrows))
            return f"""
        const u32 nblocks = k >> 8, sb = lane >> 4, g16 = lane & 15u, half = g16 & 1u;
        const u32 q_o = 16u + (g16 >> 3) * 32u + half * 16u, q_sh = 2u * ((g16 >> 1) & 3u), b_off = g16 * 16u;
        #pragma clang loop unroll(disable)
        for (u32 i_c = sb; i_c < nblocks; i_c += 2u) {{
            u32 o_c = i_c * 84u;
{lds}
            moe_cf32p_t bp_ = bf + i_c * 256u + b_off;
            f32x4 b0_ = *(moe_cf32x4p_t)(bp_ + 0u), b1_ = *(moe_cf32x4p_t)(bp_ + 4u);
            f32x4 b2_ = *(moe_cf32x4p_t)(bp_ + 8u), b3_ = *(moe_cf32x4p_t)(bp_ + 12u);
            __builtin_amdgcn_sched_barrier(0);
            float bsum_ = (((b0_[0]+b0_[1])+(b0_[2]+b0_[3])) + ((b1_[0]+b1_[1])+(b1_[2]+b1_[3])))
                        + (((b2_[0]+b2_[1])+(b2_[2]+b2_[3])) + ((b3_[0]+b3_[1])+(b3_[2]+b3_[3])));
            #define MOE_Q2K_ROW_(ACC_, DM_, SC_, Q_) do {{ \\
                float s_ = dot4_u8_f32x4_(((Q_)[0] >> q_sh) & 0x03030303u, b0_) \\
                         + dot4_u8_f32x4_(((Q_)[1] >> q_sh) & 0x03030303u, b1_) \\
                         + dot4_u8_f32x4_(((Q_)[2] >> q_sh) & 0x03030303u, b2_) \\
                         + dot4_u8_f32x4_(((Q_)[3] >> q_sh) & 0x03030303u, b3_); \\
                (ACC_) += fp16_to_f32((u16)(DM_)) * (float)((u32)(SC_) & 15u) * s_ \\
                        - fp16_to_f32((u16)((DM_) >> 16)) * (float)((u32)(SC_) >> 4) * bsum_; \\
            }} while (0)
            {rcalls}
            #undef MOE_Q2K_ROW_
        }}"""

        if tname == "q3_k":
            rcalls = "\n".join(
                f"            MOE_Q3K_ROW_(acc{r}, {rn}, {_ro('o_c', ro)});"
                for r, (rn, ro) in enumerate(rsrcs))
            return f"""
        const u32 nblocks = k >> 8, sb = lane >> 4, g16 = lane & 15u, half = g16 & 1u;
        const u32 q_sh = 2u * ((g16 >> 1) & 3u), hb_sh = g16 >> 1, b_off = g16 * 16u;
        const u32 sc_lo_o = 96u + (g16 & 7u), sc_hi_o = 104u + (g16 & 3u), sc_hi_sh = 2u * (g16 >> 2);
        const u32 hm_o = half * 16u, q_o = 32u + (g16 >> 3) * 32u + half * 16u;
        #pragma clang loop unroll(disable)
        for (u32 i_c = sb; i_c < nblocks; i_c += 2u) {{
            u32 o_c = i_c * 110u;
            moe_cf32p_t bp_ = bf + i_c * 256u + b_off;
            f32x4 b0_ = *(moe_cf32x4p_t)(bp_ + 0u), b1_ = *(moe_cf32x4p_t)(bp_ + 4u);
            f32x4 b2_ = *(moe_cf32x4p_t)(bp_ + 8u), b3_ = *(moe_cf32x4p_t)(bp_ + 12u);
            float b4_ = 4.0f * ((((b0_[0]+b0_[1])+(b0_[2]+b0_[3])) + ((b1_[0]+b1_[1])+(b1_[2]+b1_[3])))
                              + (((b2_[0]+b2_[1])+(b2_[2]+b2_[3])) + ((b3_[0]+b3_[1])+(b3_[2]+b3_[3]))));
            #define MOE_Q3K_ROW_(ACC_, RA_, OB_) do {{ \\
                u32 ob_ = (OB_); \\
                u16 d_ = {ld}_b16_(RA_, ob_ + 108u); \\
                u8 slo_ = {ld}_b8_(RA_, ob_ + sc_lo_o), shi_ = {ld}_b8_(RA_, ob_ + sc_hi_o); \\
                u32x4 hm_ = {ld}_b128_(RA_, ob_ + hm_o), q_ = {ld}_b128_(RA_, ob_ + q_o); \\
                u32 sc_lo4_ = (g16 < 8u) ? ((u32)slo_ & 15u) : ((u32)slo_ >> 4); \\
                i32 sc_ = (i32)(sc_lo4_ | ((((u32)shi_ >> sc_hi_sh) & 3u) << 4)) - 32; \\
                float s_ = dot4_u8_f32x4_(((q_[0] >> q_sh) & 0x03030303u) | (((hm_[0] >> hb_sh) & 0x01010101u) << 2), b0_) \\
                         + dot4_u8_f32x4_(((q_[1] >> q_sh) & 0x03030303u) | (((hm_[1] >> hb_sh) & 0x01010101u) << 2), b1_) \\
                         + dot4_u8_f32x4_(((q_[2] >> q_sh) & 0x03030303u) | (((hm_[2] >> hb_sh) & 0x01010101u) << 2), b2_) \\
                         + dot4_u8_f32x4_(((q_[3] >> q_sh) & 0x03030303u) | (((hm_[3] >> hb_sh) & 0x01010101u) << 2), b3_); \\
                (ACC_) += (fp16_to_f32(d_) * (float)sc_) * (s_ - b4_); \\
            }} while (0)
{rcalls}
            #undef MOE_Q3K_ROW_
        }}"""

        if tname == "q5_k":
            if use_voff:
                def _q5_r_voffs(r, rn, ro, rl):
                    ro0 = ro if ro else "0u"
                    return (
                        f"        u32 vh{r}_  = o_c + ((kfd_slc & 2u) ? (640u + ({rl}) * 16u) : ({ro0}));\n"
                        f"        u32 vhm{r}_ = o_c + hm_o + ((kfd_slc & 2u) ? (512u + ({rl}) * 32u) : (({ro0}) + 16u));\n"
                        f"        u32 vq{r}_  = o_c + q_o  + ((kfd_slc & 2u) ? (({rl}) * 128u)       : (({ro0}) + 48u));"
                    )
                voff_decls = "\n".join(_q5_r_voffs(r, *item) for r, item in enumerate(rsrcs))
                voff_adv = " ".join(f"vh{r}_ += step_o; vhm{r}_ += step_o; vq{r}_ += step_o;" for r in range(len(rsrcs)))
                rcalls = "\n".join(
                    f"            MOE_Q5K_ROW_(acc{r}, {item[0]}, vh{r}_, vhm{r}_, vq{r}_);"
                    for r, item in enumerate(rsrcs))
                return f"""
        const u32 nblocks = k >> 8, sb = lane >> 4, g16 = lane & 15u;
        const u32 chunk = g16 >> 2, pos = (g16 & 3u) * 8u, sc_sh = (chunk & 1u) * 16u, b_off = chunk * 64u + pos;
        const u32 hb_lo = 2u * chunk, hb_hi = 2u * chunk + 1u, hm_o = pos, q_o = chunk * 32u + pos;
        const u32 o_c = sb * ((kfd_slc & 2u) ? 704u : 176u);
        u32 step_o = (kfd_slc & 2u) ? 1408u : 352u; __asm__("" : "+v"(step_o));
        u32 is_soa_v = kfd_slc & 2u; __asm__("" : "+v"(is_soa_v));
{voff_decls}
        #pragma clang loop unroll(disable)
        for (u32 i_c = sb; i_c < nblocks; i_c += 2u) {{
            moe_cf32p_t bp_ = bf + i_c * 256u + b_off;
            f32x4 b0_ = *(moe_cf32x4p_t)(bp_ + 0u),  b1_ = *(moe_cf32x4p_t)(bp_ + 4u);
            f32x4 b2_ = *(moe_cf32x4p_t)(bp_ + 32u), b3_ = *(moe_cf32x4p_t)(bp_ + 36u);
            float blo_s_ = ((b0_[0]+b0_[1])+(b0_[2]+b0_[3])) + ((b1_[0]+b1_[1])+(b1_[2]+b1_[3]));
            float bhi_s_ = ((b2_[0]+b2_[1])+(b2_[2]+b2_[3])) + ((b3_[0]+b3_[1])+(b3_[2]+b3_[3]));
            #define MOE_Q5K_ROW_(ACC_, RA_, VH_, VHM_, VQ_) do {{ \\
                u32x4 h_; u32x2 hm_, q_; \\
                if (__builtin_expect((kfd_slc & 1u) != 0u, 1)) {{ \\
                    h_  = moe_ld_dec_slc_b128_((RA_), (VH_)); \\
                    hm_ = moe_ld_dec_slc_b64_((RA_), (VHM_)); \\
                    q_  = moe_ld_dec_slc_b64_((RA_), (VQ_)); \\
                }} else {{ \\
                    h_  = moe_ld_c_b128_((RA_), (VH_)); \\
                    hm_ = moe_ld_c_b64_((RA_), (VHM_)); \\
                    q_  = moe_ld_c_b64_((RA_), (VQ_)); \\
                }} \\
                u32 sc0_, sc1_, m0_, m1_; \\
                moe_unpack_q45_scales_(h_[1], h_[2], h_[3], chunk, sc_sh, &sc0_, &sc1_, &m0_, &m1_); \\
                {{ u32 soa_sh_ = (0u - (chunk << 3)) & 31u; \\
                   u32 hi_ = (chunk >= 2u) ? h_[3] : h_[2]; \\
                   u32 lo_ = (chunk < 2u) ? h_[1] : ((chunk == 2u) ? h_[2] : h_[3]); \\
                   u32 pk_ = __builtin_amdgcn_alignbit(hi_, lo_, soa_sh_); \\
                   sc0_ = is_soa_v ? (pk_ & 63u) : sc0_; \\
                   m0_  = is_soa_v ? ((pk_ >> 6u) & 63u) : m0_; \\
                   sc1_ = is_soa_v ? ((pk_ >> 12u) & 63u) : sc1_; \\
                   m1_  = is_soa_v ? ((pk_ >> 18u) & 63u) : m1_; }} \\
                float d_ = fp16_to_f32((u16)h_[0]), dm_ = fp16_to_f32((u16)(h_[0] >> 16)); \\
                float slo_ = dot4_u8_f32x4_(moe_q5_pack4_(q_[0], hm_[0], hb_lo), b0_) \\
                           + dot4_u8_f32x4_(moe_q5_pack4_(q_[1], hm_[1], hb_lo), b1_); \\
                float shi_ = dot4_u8_f32x4_(moe_q5_pack4_(q_[0] >> 4, hm_[0], hb_hi), b2_) \\
                           + dot4_u8_f32x4_(moe_q5_pack4_(q_[1] >> 4, hm_[1], hb_hi), b3_); \\
                (ACC_) += d_ * ((float)sc0_ * slo_ + (float)sc1_ * shi_) - dm_ * ((float)m0_ * blo_s_ + (float)m1_ * bhi_s_); \\
            }} while (0)
{rcalls}
            #undef MOE_Q5K_ROW_
            {voff_adv}
        }}"""
            def _q5_r_soffs(r, rn, ro, rl):
                ro0 = ro if ro else "0u"
                return (
                    f"        const u32 sh{r}_  = uni_u32_(is_soa ? (2560u + ({rl}) * 16u) : ({ro0}));\n"
                    f"        const u32 shm{r}_ = uni_u32_(is_soa ? (2048u + ({rl}) * 32u) : (({ro0}) + 16u));\n"
                    f"        const u32 sq{r}_  = uni_u32_(is_soa ? (({rl}) * 128u)        : (({ro0}) + 48u));"
                )
            soff_decls = "\n".join(_q5_r_soffs(r, *item) for r, item in enumerate(rsrcs))
            if not burst:
                rcalls = "\n".join(
                    f"            MOE_Q5K_ROW_(acc{r}, {item[0]}, sh{r}_, shm{r}_, sq{r}_);"
                    for r, item in enumerate(rsrcs))
                return f"""
        const u32 nblocks = k >> 8, sb = lane >> 4, g16 = lane & 15u;
        const u32 chunk = g16 >> 2, pos = (g16 & 3u) * 8u, sc_sh = (chunk & 1u) * 16u, b_off = chunk * 64u + pos;
        const u32 hb_lo = 2u * chunk, hb_hi = 2u * chunk + 1u, hm_o = pos, q_o = chunk * 32u + pos;
        const u32 blk_stride = uni_u32_(is_soa ? 2816u : 176u);
        const u32 step_o = uni_u32_(is_soa ? 5632u : 352u);
{soff_decls}
        u32 o_c = sb * blk_stride;
        #pragma clang loop unroll(disable)
        for (u32 i_c = sb; i_c < nblocks; i_c += 2u) {{
            moe_cf32p_t bp_ = bf + i_c * 256u + b_off;
            f32x4 b0_ = *(moe_cf32x4p_t)(bp_ + 0u),  b1_ = *(moe_cf32x4p_t)(bp_ + 4u);
            f32x4 b2_ = *(moe_cf32x4p_t)(bp_ + 32u), b3_ = *(moe_cf32x4p_t)(bp_ + 36u);
            float blo_s_ = ((b0_[0]+b0_[1])+(b0_[2]+b0_[3])) + ((b1_[0]+b1_[1])+(b1_[2]+b1_[3]));
            float bhi_s_ = ((b2_[0]+b2_[1])+(b2_[2]+b2_[3])) + ((b3_[0]+b3_[1])+(b3_[2]+b3_[3]));
            #define MOE_Q5K_ROW_(ACC_, RA_, SH_, SHM_, SQ_) do {{ \\
                u32x4 h_; u32x2 hm_, q_; \\
                if (__builtin_expect(use_dlc, 1)) {{ \\
                    h_  = moe_ld_dec_slc_so_b128_((RA_), o_c, (SH_)); \\
                    hm_ = moe_ld_dec_slc_so_b64_((RA_), o_c + hm_o, (SHM_)); \\
                    q_  = moe_ld_dec_slc_so_b64_((RA_), o_c + q_o, (SQ_)); \\
                }} else {{ \\
                    h_  = moe_ld_c_so_b128_((RA_), o_c, (SH_)); \\
                    hm_ = moe_ld_c_so_b64_((RA_), o_c + hm_o, (SHM_)); \\
                    q_  = moe_ld_c_so_b64_((RA_), o_c + q_o, (SQ_)); \\
                }} \\
                u32 sc0_, sc1_, m0_, m1_; \\
                if (is_soa) {{ \\
                    u32 soa_sh_ = (0u - (chunk << 3)) & 31u; \\
                    u32 hi_ = (chunk >= 2u) ? h_[3] : h_[2]; \\
                    u32 lo_ = (chunk < 2u) ? h_[1] : ((chunk == 2u) ? h_[2] : h_[3]); \\
                    u32 pk_ = __builtin_amdgcn_alignbit(hi_, lo_, soa_sh_); \\
                    sc0_ = pk_ & 63u; m0_ = (pk_ >> 6u) & 63u; sc1_ = (pk_ >> 12u) & 63u; m1_ = (pk_ >> 18u) & 63u; \\
                }} else {{ \\
                    moe_unpack_q45_scales_(h_[1], h_[2], h_[3], chunk, sc_sh, &sc0_, &sc1_, &m0_, &m1_); \\
                }} \\
                float d_ = fp16_to_f32((u16)h_[0]), dm_ = fp16_to_f32((u16)(h_[0] >> 16)); \\
                float slo_ = dot4_u8_f32x4_(moe_q5_pack4_(q_[0], hm_[0], hb_lo), b0_) \\
                           + dot4_u8_f32x4_(moe_q5_pack4_(q_[1], hm_[1], hb_lo), b1_); \\
                float shi_ = dot4_u8_f32x4_(moe_q5_pack4_(q_[0] >> 4, hm_[0], hb_hi), b2_) \\
                           + dot4_u8_f32x4_(moe_q5_pack4_(q_[1] >> 4, hm_[1], hb_hi), b3_); \\
                (ACC_) += d_ * ((float)sc0_ * slo_ + (float)sc1_ * shi_) - dm_ * ((float)m0_ * blo_s_ + (float)m1_ * bhi_s_); \\
            }} while (0)
{rcalls}
            #undef MOE_Q5K_ROW_
            o_c += step_o;
        }}"""
            q5_decls = " ".join(f"u32x4 h{r}_; u32x2 hm{r}_, q{r}_;" for r in range(nrows))
            def _q5_ld_arm(fn):
                return "\n".join(
                    f"                h{r}_ = {fn}_so_b128_({item[0]}, o_c, sh{r}_); hm{r}_ = {fn}_so_b64_({item[0]}, o_c + hm_o, shm{r}_); q{r}_ = {fn}_so_b64_({item[0]}, o_c + q_o, sq{r}_);"
                    for r, item in enumerate(rsrcs))
            q5_lds = (
                f"            {q5_decls}\n"
                f"            if (__builtin_expect(use_dlc, 1)) {{\n"
                f"{_q5_ld_arm('moe_ld_dec_slc')}\n"
                f"            }} else {{\n"
                f"{_q5_ld_arm('moe_ld_c')}\n"
                f"            }}"
            )
            rcalls = "\n".join(
                f"            MOE_Q5K_ROW_(acc{r}, h{r}_, hm{r}_, q{r}_);"
                for r in range(nrows))
            return f"""
        const u32 nblocks = k >> 8, sb = lane >> 4, g16 = lane & 15u;
        const u32 chunk = g16 >> 2, pos = (g16 & 3u) * 8u, sc_sh = (chunk & 1u) * 16u, b_off = chunk * 64u + pos;
        const u32 hb_lo = 2u * chunk, hb_hi = 2u * chunk + 1u, hm_o = pos, q_o = chunk * 32u + pos;
        const u32 blk_stride = uni_u32_(is_soa ? 2816u : 176u);
        const u32 step_o = uni_u32_(is_soa ? 5632u : 352u);
{soff_decls}
        u32 o_c = sb * blk_stride;
        #pragma clang loop unroll(disable)
        for (u32 i_c = sb; i_c < nblocks; i_c += 2u) {{
            moe_cf32p_t bp_ = bf + i_c * 256u + b_off;
            f32x4 b0_ = *(moe_cf32x4p_t)(bp_ + 0u),  b1_ = *(moe_cf32x4p_t)(bp_ + 4u);
            f32x4 b2_ = *(moe_cf32x4p_t)(bp_ + 32u), b3_ = *(moe_cf32x4p_t)(bp_ + 36u);
{q5_lds}
            __builtin_amdgcn_sched_barrier(0);
            float blo_s_ = ((b0_[0]+b0_[1])+(b0_[2]+b0_[3])) + ((b1_[0]+b1_[1])+(b1_[2]+b1_[3]));
            float bhi_s_ = ((b2_[0]+b2_[1])+(b2_[2]+b2_[3])) + ((b3_[0]+b3_[1])+(b3_[2]+b3_[3]));
            #define MOE_Q5K_ROW_(ACC_, H_, HM_, Q_) do {{ \\
                u32 sc0_, sc1_, m0_, m1_; \\
                if (is_soa) {{ \\
                    u32 soa_sh_ = (0u - (chunk << 3)) & 31u; \\
                    u32 hi_ = (chunk >= 2u) ? (H_)[3] : (H_)[2]; \\
                    u32 lo_ = (chunk < 2u) ? (H_)[1] : ((chunk == 2u) ? (H_)[2] : (H_)[3]); \\
                    u32 pk_ = __builtin_amdgcn_alignbit(hi_, lo_, soa_sh_); \\
                    sc0_ = pk_ & 63u; m0_ = (pk_ >> 6u) & 63u; sc1_ = (pk_ >> 12u) & 63u; m1_ = (pk_ >> 18u) & 63u; \\
                }} else {{ \\
                    moe_unpack_q45_scales_((H_)[1], (H_)[2], (H_)[3], chunk, sc_sh, &sc0_, &sc1_, &m0_, &m1_); \\
                }} \\
                float d_ = fp16_to_f32((u16)(H_)[0]), dm_ = fp16_to_f32((u16)((H_)[0] >> 16)); \\
                float slo_ = dot4_u8_f32x4_(moe_q5_pack4_((Q_)[0], (HM_)[0], hb_lo), b0_) \\
                           + dot4_u8_f32x4_(moe_q5_pack4_((Q_)[1], (HM_)[1], hb_lo), b1_); \\
                float shi_ = dot4_u8_f32x4_(moe_q5_pack4_((Q_)[0] >> 4, (HM_)[0], hb_hi), b2_) \\
                           + dot4_u8_f32x4_(moe_q5_pack4_((Q_)[1] >> 4, (HM_)[1], hb_hi), b3_); \\
                (ACC_) += d_ * ((float)sc0_ * slo_ + (float)sc1_ * shi_) - dm_ * ((float)m0_ * blo_s_ + (float)m1_ * bhi_s_); \\
                __builtin_amdgcn_sched_barrier(0); \\
            }} while (0)
{rcalls}
            #undef MOE_Q5K_ROW_
            o_c += step_o;
        }}"""

        # q6_k
        if use_voff:
            def _q6_r_voffs(r, rn, ro, rl):
                ro0 = ro if ro else "0u"
                return (
                    f"        u32 vd{r}_  = o_c + ((kfd_slc & 2u) ? (832u + ({rl}) * 2u)  : (({ro0}) + 208u));\n"
                    f"        u32 vsl{r}_ = o_c + s_lo_o + ((kfd_slc & 2u) ? (768u + ({rl}) * 16u) : (({ro0}) + 192u));\n"
                    f"        u32 vql{r}_ = o_c + ql_o + ((kfd_slc & 2u) ? (({rl}) * 128u)       : ({ro0}));\n"
                    f"        u32 vqh{r}_ = o_c + qh_o + ((kfd_slc & 2u) ? (512u + ({rl}) * 64u) : (({ro0}) + 128u));"
                )
            voff_decls = "\n".join(_q6_r_voffs(r, *item) for r, item in enumerate(rsrcs))
            voff_adv = " ".join(f"vd{r}_ += step_o; vsl{r}_ += step_o; vql{r}_ += step_o; vqh{r}_ += step_o;" for r in range(len(rsrcs)))
            q6_decls = " ".join(f"u16 d{r}; i8 sl{r}, sh{r}; u32x2 ql{r}, qh{r};" for r in range(nrows))
            def _q6_vld_arm(fn):
                return "\n".join(
                    f"                d{r} = {fn}_b16_({item[0]}, vd{r}_); sl{r} = (i8){fn}_b8_({item[0]}, vsl{r}_); sh{r} = (i8){fn}_b8_({item[0]}, vsl{r}_ + 4u); ql{r} = {fn}_b64_({item[0]}, vql{r}_); qh{r} = {fn}_b64_({item[0]}, vqh{r}_);"
                    for r, item in enumerate(rsrcs))
            lds = (
                f"            {q6_decls}\n"
                f"            if (__builtin_expect((kfd_slc & 1u) != 0u, 1)) {{\n"
                f"{_q6_vld_arm('moe_ld_dec_slc')}\n"
                f"            }} else {{\n"
                f"{_q6_vld_arm('moe_ld_c')}\n"
                f"            }}"
            )
            rcalls = " ".join(f"MOE_Q6K_ROW_(acc{r}, d{r}, sl{r}, sh{r}, ql{r}, qh{r});" for r in range(nrows))
            return f"""
        const u32 nblocks = k >> 8, sb = lane >> 4, g16 = lane & 15u;
        const u32 h = g16 >> 3, p = (g16 >> 2) & 1u, l0 = (g16 & 3u) * 8u;
        const u32 seg_lo = p, seg_hi = p + 2u, b_off = h * 128u + p * 32u + l0;
        const u32 s_lo_o = h * 8u + seg_lo * 2u + (l0 >> 4);
        const u32 ql_o = h * 64u + p * 32u + l0, qh_o = h * 32u + l0;
        const u32 qh_sh_lo = 2u * seg_lo, qh_sh_hi = 2u * seg_hi;
        const u32 o_c = sb * ((kfd_slc & 2u) ? 840u : 210u);
        u32 step_o = (kfd_slc & 2u) ? 1680u : 420u; __asm__("" : "+v"(step_o));
{voff_decls}
        #pragma clang loop unroll(disable)
        for (u32 i_c = sb; i_c < nblocks; i_c += 2u) {{
{lds}
            moe_cf32p_t bp_ = bf + i_c * 256u + b_off;
            f32x4 b0_ = *(moe_cf32x4p_t)(bp_ + 0u),  b1_ = *(moe_cf32x4p_t)(bp_ + 4u);
            f32x4 b2_ = *(moe_cf32x4p_t)(bp_ + 64u), b3_ = *(moe_cf32x4p_t)(bp_ + 68u);
            __builtin_amdgcn_sched_barrier(0);
            float blo32_ = 32.0f * (((b0_[0]+b0_[1])+(b0_[2]+b0_[3])) + ((b1_[0]+b1_[1])+(b1_[2]+b1_[3])));
            float bhi32_ = 32.0f * (((b2_[0]+b2_[1])+(b2_[2]+b2_[3])) + ((b3_[0]+b3_[1])+(b3_[2]+b3_[3])));
            #define MOE_Q6K_ROW_(ACC_, D_, SL_, SH_, QL_, QH_) do {{ \\
                float slo_ = dot4_u8_f32x4_(moe_q6_pack4_((QL_)[0], (QH_)[0], qh_sh_lo), b0_) \\
                           + dot4_u8_f32x4_(moe_q6_pack4_((QL_)[1], (QH_)[1], qh_sh_lo), b1_); \\
                float shi_ = dot4_u8_f32x4_(moe_q6_pack4_((QL_)[0] >> 4, (QH_)[0], qh_sh_hi), b2_) \\
                           + dot4_u8_f32x4_(moe_q6_pack4_((QL_)[1] >> 4, (QH_)[1], qh_sh_hi), b3_); \\
                (ACC_) += fp16_to_f32(D_) * ((float)(SL_) * (slo_ - blo32_) + (float)(SH_) * (shi_ - bhi32_)); \\
            }} while (0)
            {rcalls}
            #undef MOE_Q6K_ROW_
            {voff_adv}
        }}"""
        def _q6_r_soffs(r, rn, ro, rl):
            ro0 = ro if ro else "0u"
            return (
                f"        const u32 sd{r}_  = uni_u32_(is_soa ? (3328u + ({rl}) * 2u)  : (({ro0}) + 208u));\n"
                f"        const u32 ss{r}_  = uni_u32_(is_soa ? (3072u + ({rl}) * 16u) : (({ro0}) + 192u));\n"
                f"        const u32 sql{r}_ = uni_u32_(is_soa ? (({rl}) * 128u)        : ({ro0}));\n"
                f"        const u32 sqh{r}_ = uni_u32_(is_soa ? (2048u + ({rl}) * 64u) : (({ro0}) + 128u));"
            )
        soff_decls = "\n".join(_q6_r_soffs(r, *item) for r, item in enumerate(rsrcs))
        if not burst:
            q6_decls = " ".join(f"u16 d{r}; i8 sl{r}, sh{r}; u32x2 ql{r}, qh{r};" for r in range(nrows))
            def _q6_ld_arm_orig(fn):
                return "\n".join(
                    f"                d{r} = {fn}_so_b16_({item[0]}, o_c, sd{r}_); sl{r} = (i8){fn}_so_b8_({item[0]}, o_c + s_lo_o, ss{r}_); sh{r} = (i8){fn}_so_b8_({item[0]}, o_c + s_lo_o + 4u, ss{r}_); ql{r} = {fn}_so_b64_({item[0]}, o_c + ql_o, sql{r}_); qh{r} = {fn}_so_b64_({item[0]}, o_c + qh_o, sqh{r}_);"
                    for r, item in enumerate(rsrcs))
            lds = (
                f"            {q6_decls}\n"
                f"            if (__builtin_expect(use_dlc, 1)) {{\n"
                f"{_q6_ld_arm_orig('moe_ld_dec_slc')}\n"
                f"            }} else {{\n"
                f"{_q6_ld_arm_orig('moe_ld_c')}\n"
                f"            }}"
            )
            rcalls = " ".join(f"MOE_Q6K_ROW_(acc{r}, d{r}, sl{r}, sh{r}, ql{r}, qh{r});" for r in range(nrows))
            return f"""
        const u32 nblocks = k >> 8, sb = lane >> 4, g16 = lane & 15u;
        const u32 h = g16 >> 3, p = (g16 >> 2) & 1u, l0 = (g16 & 3u) * 8u;
        const u32 seg_lo = p, seg_hi = p + 2u, b_off = h * 128u + p * 32u + l0;
        const u32 s_lo_o = h * 8u + seg_lo * 2u + (l0 >> 4);
        const u32 ql_o = h * 64u + p * 32u + l0, qh_o = h * 32u + l0;
        const u32 qh_sh_lo = 2u * seg_lo, qh_sh_hi = 2u * seg_hi;
        const u32 blk_stride = uni_u32_(is_soa ? 3360u : 210u);
        const u32 step_o = uni_u32_(is_soa ? 6720u : 420u);
{soff_decls}
        u32 o_c = sb * blk_stride;
        #pragma clang loop unroll(disable)
        for (u32 i_c = sb; i_c < nblocks; i_c += 2u) {{
{lds}
            moe_cf32p_t bp_ = bf + i_c * 256u + b_off;
            f32x4 b0_ = *(moe_cf32x4p_t)(bp_ + 0u),  b1_ = *(moe_cf32x4p_t)(bp_ + 4u);
            f32x4 b2_ = *(moe_cf32x4p_t)(bp_ + 64u), b3_ = *(moe_cf32x4p_t)(bp_ + 68u);
            __builtin_amdgcn_sched_barrier(0);
            float blo32_ = 32.0f * (((b0_[0]+b0_[1])+(b0_[2]+b0_[3])) + ((b1_[0]+b1_[1])+(b1_[2]+b1_[3])));
            float bhi32_ = 32.0f * (((b2_[0]+b2_[1])+(b2_[2]+b2_[3])) + ((b3_[0]+b3_[1])+(b3_[2]+b3_[3])));
            #define MOE_Q6K_ROW_(ACC_, D_, SL_, SH_, QL_, QH_) do {{ \\
                float slo_ = dot4_u8_f32x4_(moe_q6_pack4_((QL_)[0], (QH_)[0], qh_sh_lo), b0_) \\
                           + dot4_u8_f32x4_(moe_q6_pack4_((QL_)[1], (QH_)[1], qh_sh_lo), b1_); \\
                float shi_ = dot4_u8_f32x4_(moe_q6_pack4_((QL_)[0] >> 4, (QH_)[0], qh_sh_hi), b2_) \\
                           + dot4_u8_f32x4_(moe_q6_pack4_((QL_)[1] >> 4, (QH_)[1], qh_sh_hi), b3_); \\
                (ACC_) += fp16_to_f32(D_) * ((float)(SL_) * (slo_ - blo32_) + (float)(SH_) * (shi_ - bhi32_)); \\
            }} while (0)
            {rcalls}
            #undef MOE_Q6K_ROW_
            o_c += step_o;
        }}"""
        q6_decls = " ".join(f"u16 d{r}; u32x2 sc{r}, ql{r}, qh{r};" for r in range(nrows))
        def _q6_ld_arm(fn):
            return "\n".join(
                f"                d{r} = {fn}_so_b16_({item[0]}, o_c, sd{r}_); sc{r} = {fn}_so_b64_({item[0]}, o_c + sc_o, ss{r}_); ql{r} = {fn}_so_b64_({item[0]}, o_c + ql_o, sql{r}_); qh{r} = {fn}_so_b64_({item[0]}, o_c + qh_o, sqh{r}_);"
                for r, item in enumerate(rsrcs))
        lds = (
            f"            {q6_decls}\n"
            f"            if (__builtin_expect(use_dlc, 1)) {{\n"
            f"{_q6_ld_arm('moe_ld_dec_slc')}\n"
            f"            }} else {{\n"
            f"{_q6_ld_arm('moe_ld_c')}\n"
            f"            }}"
        )
        rcalls = " ".join(f"MOE_Q6K_ROW_(acc{r}, d{r}, sc{r}, ql{r}, qh{r});" for r in range(nrows))
        return f"""
        const u32 nblocks = k >> 8, sb = lane >> 4, g16 = lane & 15u;
        const u32 h = g16 >> 3, p = (g16 >> 2) & 1u, l0 = (g16 & 3u) * 8u;
        const u32 seg_lo = p, seg_hi = p + 2u, b_off = h * 128u + p * 32u + l0;
        const u32 sc_o = h * 8u, sc_sh = (p * 2u + (l0 >> 4)) * 8u;
        const u32 ql_o = h * 64u + p * 32u + l0, qh_o = h * 32u + l0;
        const u32 qh_sh_lo = 2u * seg_lo, qh_sh_hi = 2u * seg_hi;
        const u32 blk_stride = uni_u32_(is_soa ? 3360u : 210u);
        const u32 step_o = uni_u32_(is_soa ? 6720u : 420u);
{soff_decls}
        u32 o_c = sb * blk_stride;
        #pragma clang loop unroll(disable)
        for (u32 i_c = sb; i_c < nblocks; i_c += 2u) {{
            moe_cf32p_t bp_ = bf + i_c * 256u + b_off;
            f32x4 b0_ = *(moe_cf32x4p_t)(bp_ + 0u),  b1_ = *(moe_cf32x4p_t)(bp_ + 4u);
            f32x4 b2_ = *(moe_cf32x4p_t)(bp_ + 64u), b3_ = *(moe_cf32x4p_t)(bp_ + 68u);
{lds}
            __builtin_amdgcn_sched_barrier(0);
            float blo32_ = 32.0f * (((b0_[0]+b0_[1])+(b0_[2]+b0_[3])) + ((b1_[0]+b1_[1])+(b1_[2]+b1_[3])));
            float bhi32_ = 32.0f * (((b2_[0]+b2_[1])+(b2_[2]+b2_[3])) + ((b3_[0]+b3_[1])+(b3_[2]+b3_[3])));
            #define MOE_Q6K_ROW_(ACC_, D_, SC_, QL_, QH_) do {{ \\
                i8 sl_ = (i8)((SC_)[0] >> sc_sh), sh_ = (i8)((SC_)[1] >> sc_sh); \\
                float slo_ = dot4_u8_f32x4_(moe_q6_pack4_((QL_)[0], (QH_)[0], qh_sh_lo), b0_) \\
                           + dot4_u8_f32x4_(moe_q6_pack4_((QL_)[1], (QH_)[1], qh_sh_lo), b1_); \\
                float shi_ = dot4_u8_f32x4_(moe_q6_pack4_((QL_)[0] >> 4, (QH_)[0], qh_sh_hi), b2_) \\
                           + dot4_u8_f32x4_(moe_q6_pack4_((QL_)[1] >> 4, (QH_)[1], qh_sh_hi), b3_); \\
                (ACC_) += fp16_to_f32(D_) * ((float)sl_ * (slo_ - blo32_) + (float)sh_ * (shi_ - bhi32_)); \\
            }} while (0)
            {rcalls}
            #undef MOE_Q6K_ROW_
            o_c += step_o;
        }}"""

    # =========================================================================
    # 1A. DECODE M=1 STANDALONE MUL_MAT_ID (4 rows/wave, optional scale_as!)
    # =========================================================================
    mv1_params = [
        "moe_cptr_t as", "moe_cptr_t b", "moe_ptr_t c",
        "moe_ci32p_t ids", "moe_cptr_t scale_as",
        "u32 n", "u32 k", "u32 n_slots", "u32 b_ne1", "u32 sa_mode",
        "u64 ids_nb0", "u64 a_nb1", "u64 a_nb2",
        "u64 b_nb1", "u64 c_nb0", "u64 c_nb1",
        "u64 sa_nb0", "u64 sa_nb1",
    ]
    # k_moe_mv1_* unified into k_moe_down_wsum_m1_* (probs == nullptr -> direct per-slot store, 0 extra K-loop ops)

    def _m4_q56_row_dot4(tname, rsrc_nm, ro_e, rl_e, max_cnt=4):
        q5_hi = ("""                    if (cnt > 4u) {{
                        MOE_Q5K_T_(d4, (moe_cf32p_t)lds_bp[4]);
                        if (cnt > 5u) MOE_Q5K_T_(d5, (moe_cf32p_t)lds_bp[5]);
                        if (cnt > 6u) MOE_Q5K_T_(d6, (moe_cf32p_t)lds_bp[6]);
                        if (cnt > 7u) MOE_Q5K_T_(d7, (moe_cf32p_t)lds_bp[7]);
                    }}\n""" if max_cnt > 4 else "")
        q6_hi = ("""                    if (cnt > 4u) {{
                        MOE_Q6K_T_(d4, (moe_cf32p_t)lds_bp[4]);
                        if (cnt > 5u) MOE_Q6K_T_(d5, (moe_cf32p_t)lds_bp[5]);
                        if (cnt > 6u) MOE_Q6K_T_(d6, (moe_cf32p_t)lds_bp[6]);
                        if (cnt > 7u) MOE_Q6K_T_(d7, (moe_cf32p_t)lds_bp[7]);
                    }}\n""" if max_cnt > 4 else "")
        sb_line = "                        __builtin_amdgcn_sched_barrier(0); \\\n" if max_cnt > 4 else ""
        if tname == "q5_k":
            return f"""            {{
                const u32 nblocks = k >> 8, sb = lane >> 4, g16 = lane & 15u;
                const u32 chunk = g16 >> 2, pos = (g16 & 3u) * 8u, sc_sh = (chunk & 1u) * 16u, b_off = chunk * 64u + pos;
                const u32 hb_lo = 2u * chunk, hb_hi = 2u * chunk + 1u, hm_o = pos, q_o = chunk * 32u + pos;
                const u32 blk_stride = uni_u32_(is_soa ? 2816u : 176u);
                const u32 step_o = uni_u32_(is_soa ? 5632u : 352u);
                const u32 sh_  = uni_u32_(is_soa ? (2560u + ({rl_e}) * 16u) : ({ro_e}));
                const u32 shm_ = uni_u32_(is_soa ? (2048u + ({rl_e}) * 32u) : (({ro_e}) + 16u));
                const u32 sq_  = uni_u32_(is_soa ? (({rl_e}) * 128u)        : (({ro_e}) + 48u));
                u32 o_c = sb * blk_stride;
                #pragma clang loop unroll(disable)
                for (u32 i_c = sb; i_c < nblocks; i_c += 2u) {{
                    u32x4 h_; u32x2 hm_, q_;
                    if (__builtin_expect(use_dlc, 1)) {{
                        h_  = moe_ld_dec_slc_so_b128_({rsrc_nm}, o_c, sh_);
                        hm_ = moe_ld_dec_slc_so_b64_({rsrc_nm}, o_c + hm_o, shm_);
                        q_  = moe_ld_dec_slc_so_b64_({rsrc_nm}, o_c + q_o, sq_);
                    }} else {{
                        h_  = moe_ld_c_so_b128_({rsrc_nm}, o_c, sh_);
                        hm_ = moe_ld_c_so_b64_({rsrc_nm}, o_c + hm_o, shm_);
                        q_  = moe_ld_c_so_b64_({rsrc_nm}, o_c + q_o, sq_);
                    }}
                    u32 sc0_, sc1_, m0_, m1_;
                    if (is_soa) {{
                        u32 soa_sh_ = (0u - (chunk << 3)) & 31u;
                        u32 hi_ = (chunk >= 2u) ? h_[3] : h_[2];
                        u32 lo_ = (chunk < 2u) ? h_[1] : ((chunk == 2u) ? h_[2] : h_[3]);
                        u32 pk_ = __builtin_amdgcn_alignbit(hi_, lo_, soa_sh_);
                        sc0_ = pk_ & 63u; m0_ = (pk_ >> 6u) & 63u; sc1_ = (pk_ >> 12u) & 63u; m1_ = (pk_ >> 18u) & 63u;
                    }} else {{
                        moe_unpack_q45_scales_(h_[1], h_[2], h_[3], chunk, sc_sh, &sc0_, &sc1_, &m0_, &m1_);
                    }}
                    float d_ = fp16_to_f32((u16)h_[0]), dm_ = fp16_to_f32((u16)(h_[0] >> 16));
                    u32 ql0_ = moe_q5_pack4_(q_[0], hm_[0], hb_lo);
                    u32 ql1_ = moe_q5_pack4_(q_[1], hm_[1], hb_lo);
                    u32 qh0_ = moe_q5_pack4_(q_[0] >> 4, hm_[0], hb_hi);
                    u32 qh1_ = moe_q5_pack4_(q_[1] >> 4, hm_[1], hb_hi);
                    float dsc0_ = d_ * (float)sc0_, dsc1_ = d_ * (float)sc1_, dm0_ = dm_ * (float)m0_, dm1_ = dm_ * (float)m1_;
                    u32 kb_ = i_c * 256u + b_off;
                    #define MOE_Q5K_T_(ACC_, BP_) do {{ \\
                        moe_cf32p_t p_ = (BP_) + kb_; \\
                        f32x4 b0_ = *(moe_cf32x4p_t)(p_ + 0u),  b1_ = *(moe_cf32x4p_t)(p_ + 4u); \\
                        f32x4 b2_ = *(moe_cf32x4p_t)(p_ + 32u), b3_ = *(moe_cf32x4p_t)(p_ + 36u); \\
                        float blo_ = ((b0_[0]+b0_[1])+(b0_[2]+b0_[3])) + ((b1_[0]+b1_[1])+(b1_[2]+b1_[3])); \\
                        float bhi_ = ((b2_[0]+b2_[1])+(b2_[2]+b2_[3])) + ((b3_[0]+b3_[1])+(b3_[2]+b3_[3])); \\
                        float slo_ = dot4_u8_f32x4_(ql0_, b0_) + dot4_u8_f32x4_(ql1_, b1_); \\
                        float shi_ = dot4_u8_f32x4_(qh0_, b2_) + dot4_u8_f32x4_(qh1_, b3_); \\
                        (ACC_) += (dsc0_ * slo_ + dsc1_ * shi_) - (dm0_ * blo_ + dm1_ * bhi_); \\
{sb_line}                    }} while (0)
                    MOE_Q5K_T_(d0, (moe_cf32p_t)lds_bp[0]);
                    if (cnt > 1u) MOE_Q5K_T_(d1, (moe_cf32p_t)lds_bp[1]);
                    if (cnt > 2u) MOE_Q5K_T_(d2, (moe_cf32p_t)lds_bp[2]);
                    if (cnt > 3u) MOE_Q5K_T_(d3, (moe_cf32p_t)lds_bp[3]);
{q5_hi}                    #undef MOE_Q5K_T_
                    o_c += step_o;
                }}
            }}"""
        return f"""            {{
                const u32 nblocks = k >> 8, sb = lane >> 4, g16 = lane & 15u;
                const u32 h = g16 >> 3, p = (g16 >> 2) & 1u, l0 = (g16 & 3u) * 8u;
                const u32 seg_lo = p, seg_hi = p + 2u, b_off = h * 128u + p * 32u + l0;
                const u32 sc_o = h * 8u, sc_sh = (p * 2u + (l0 >> 4)) * 8u;
                const u32 ql_o = h * 64u + p * 32u + l0, qh_o = h * 32u + l0;
                const u32 qh_sh_lo = 2u * seg_lo, qh_sh_hi = 2u * seg_hi;
                const u32 blk_stride = uni_u32_(is_soa ? 3360u : 210u);
                const u32 step_o = uni_u32_(is_soa ? 6720u : 420u);
                const u32 sd_  = uni_u32_(is_soa ? (3328u + ({rl_e}) * 2u)  : (({ro_e}) + 208u));
                const u32 ss_  = uni_u32_(is_soa ? (3072u + ({rl_e}) * 16u) : (({ro_e}) + 192u));
                const u32 sql_ = uni_u32_(is_soa ? (({rl_e}) * 128u)        : ({ro_e}));
                const u32 sqh_ = uni_u32_(is_soa ? (2048u + ({rl_e}) * 64u) : (({ro_e}) + 128u));
                u32 o_c = sb * blk_stride;
                #pragma clang loop unroll(disable)
                for (u32 i_c = sb; i_c < nblocks; i_c += 2u) {{
                    u16 dd_; u32x2 sc_, ql_, qh_;
                    if (__builtin_expect(use_dlc, 1)) {{
                        dd_ = moe_ld_dec_slc_so_b16_({rsrc_nm}, o_c, sd_);
                        sc_ = moe_ld_dec_slc_so_b64_({rsrc_nm}, o_c + sc_o, ss_);
                        ql_ = moe_ld_dec_slc_so_b64_({rsrc_nm}, o_c + ql_o, sql_);
                        qh_ = moe_ld_dec_slc_so_b64_({rsrc_nm}, o_c + qh_o, sqh_);
                    }} else {{
                        dd_ = moe_ld_c_so_b16_({rsrc_nm}, o_c, sd_);
                        sc_ = moe_ld_c_so_b64_({rsrc_nm}, o_c + sc_o, ss_);
                        ql_ = moe_ld_c_so_b64_({rsrc_nm}, o_c + ql_o, sql_);
                        qh_ = moe_ld_c_so_b64_({rsrc_nm}, o_c + qh_o, sqh_);
                    }}
                    float d_ = fp16_to_f32(dd_);
                    float dsl_ = d_ * (float)(i8)(sc_[0] >> sc_sh), dsh_ = d_ * (float)(i8)(sc_[1] >> sc_sh);
                    u32 ql0_ = moe_q6_pack4_(ql_[0], qh_[0], qh_sh_lo);
                    u32 ql1_ = moe_q6_pack4_(ql_[1], qh_[1], qh_sh_lo);
                    u32 qh0_ = moe_q6_pack4_(ql_[0] >> 4, qh_[0], qh_sh_hi);
                    u32 qh1_ = moe_q6_pack4_(ql_[1] >> 4, qh_[1], qh_sh_hi);
                    u32 kb_ = i_c * 256u + b_off;
                    #define MOE_Q6K_T_(ACC_, BP_) do {{ \\
                        moe_cf32p_t p_ = (BP_) + kb_; \\
                        f32x4 b0_ = *(moe_cf32x4p_t)(p_ + 0u),  b1_ = *(moe_cf32x4p_t)(p_ + 4u); \\
                        f32x4 b2_ = *(moe_cf32x4p_t)(p_ + 64u), b3_ = *(moe_cf32x4p_t)(p_ + 68u); \\
                        float blo32_ = 32.0f * (((b0_[0]+b0_[1])+(b0_[2]+b0_[3])) + ((b1_[0]+b1_[1])+(b1_[2]+b1_[3]))); \\
                        float bhi32_ = 32.0f * (((b2_[0]+b2_[1])+(b2_[2]+b2_[3])) + ((b3_[0]+b3_[1])+(b3_[2]+b3_[3]))); \\
                        float slo_ = dot4_u8_f32x4_(ql0_, b0_) + dot4_u8_f32x4_(ql1_, b1_); \\
                        float shi_ = dot4_u8_f32x4_(qh0_, b2_) + dot4_u8_f32x4_(qh1_, b3_); \\
                        (ACC_) += dsl_ * (slo_ - blo32_) + dsh_ * (shi_ - bhi32_); \\
{sb_line}                    }} while (0)
                    MOE_Q6K_T_(d0, (moe_cf32p_t)lds_bp[0]);
                    if (cnt > 1u) MOE_Q6K_T_(d1, (moe_cf32p_t)lds_bp[1]);
                    if (cnt > 2u) MOE_Q6K_T_(d2, (moe_cf32p_t)lds_bp[2]);
                    if (cnt > 3u) MOE_Q6K_T_(d3, (moe_cf32p_t)lds_bp[3]);
{q6_hi}                    #undef MOE_Q6K_T_
                    o_c += step_o;
                }}
            }}"""

    def _dedup_burst4_iq4xs(rsrcs, max_cnt):
        """_dedup_burst4 for IQ4_XS (never in SoA panels)."""
        R = range(len(rsrcs))
        c = []
        c.append("        " + " ".join(f"float D{t}_{r} = 0.0f;" for t in range(max_cnt) for r in R))
        c.append("        {")
        c.append("            const u32 nblocks = k >> 8, sb = lane >> 4, g16 = lane & 15u, ib = g16 >> 1;")
        c.append("            const u32 b_off = ib * 32u + (g16 & 1u) * 8u, q_o = 8u + g16 * 8u, ls_sh = 4u * ib, hs_sh = 16u + 2u * ib;")
        c.append("            u32 o_c = sb * 136u;")
        c.append("            #pragma clang loop unroll(disable)")
        c.append("            for (u32 i_c = sb; i_c < nblocks; i_c += 2u) {")
        c.append("                " + " ".join(f"u32x2 h{r}_, q{r}_;" for r in R))
        def arm(fn):
            return " ".join(f"h{r}_ = {fn}_so_b64_({rn}, o_c, {ro}); q{r}_ = {fn}_so_b64_({rn}, o_c + q_o, {ro});" for r, (rn, ro, _) in enumerate(rsrcs))
        c.append("                if (__builtin_expect(use_dlc, 1)) { " + arm("moe_ld_dec_slc") + " }")
        c.append("                else { " + arm("moe_ld_c") + " }")
        c.append("                const u32 kb_ = i_c * 256u + b_off;")
        c.append("                f32x4 A0, A1, A2, A3, N0 = {0,0,0,0}, N1 = {0,0,0,0}, N2 = {0,0,0,0}, N3 = {0,0,0,0};")
        def ldb(v, t):
            return f"{{ moe_cf32p_t p_ = (moe_cf32p_t)lds_bp[{t}] + kb_; {v}0 = *(moe_cf32x4p_t)(p_); {v}1 = *(moe_cf32x4p_t)(p_ + 4u); {v}2 = *(moe_cf32x4p_t)(p_ + 16u); {v}3 = *(moe_cf32x4p_t)(p_ + 20u); }}"
        c.append("                " + ldb("A", 0))
        c.append("                if (cnt > 1u) " + ldb("N", 1))
        c.append("                __builtin_amdgcn_sched_barrier(0);")
        for r in R:
            c.append(f"                const float dl{r}_ = fp16_to_f32((u16)h{r}_[0]) * (float)((i32)(((h{r}_[1] >> ls_sh) & 15u) | (((h{r}_[0] >> hs_sh) & 3u) << 4)) - 32);")
            c.append(f"                const u32 ql0{r}_ = moe_iq4nl_u8x4_(q{r}_[0] & 0x0f0f0f0fu), ql1{r}_ = moe_iq4nl_u8x4_(q{r}_[1] & 0x0f0f0f0fu);")
            c.append(f"                const u32 qh0{r}_ = moe_iq4nl_u8x4_((q{r}_[0] >> 4) & 0x0f0f0f0fu), qh1{r}_ = moe_iq4nl_u8x4_((q{r}_[1] >> 4) & 0x0f0f0f0fu);")
        for t in range(max_cnt):
            v = "A" if t % 2 == 0 else "N"
            c.append(f"                if (cnt > {t}u) {{" if t else "                {")
            c.append(f"                    const float b_ = 128.0f * (((({v}0[0]+{v}0[1])+({v}0[2]+{v}0[3])) + (({v}1[0]+{v}1[1])+({v}1[2]+{v}1[3]))) + ((({v}2[0]+{v}2[1])+({v}2[2]+{v}2[3])) + (({v}3[0]+{v}3[1])+({v}3[2]+{v}3[3]))));")
            for r in R:
                c.append(f"                    D{t}_{r} += dl{r}_ * (((dot4_u8_f32x4_(ql0{r}_, {v}0) + dot4_u8_f32x4_(ql1{r}_, {v}1)) + (dot4_u8_f32x4_(qh0{r}_, {v}2) + dot4_u8_f32x4_(qh1{r}_, {v}3))) - b_);")
            if t + 2 < max_cnt:
                c.append(f"                    if (cnt > {t + 2}u) " + ldb(v, t + 2))
            c.append("                    __builtin_amdgcn_sched_barrier(0);")
            c.append("                }")
        c.append("                o_c += 272u;")
        c.append("            }")
        c.append("        }")
        return "\n".join(c)

    def _dedup_burst4_q4k(rsrcs, max_cnt):
        """_dedup_burst4 for Q4_K, in float32."""
        R = range(len(rsrcs))
        c = []
        c.append("        " + " ".join(f"float D{t}_{r} = 0.0f;" for t in range(max_cnt) for r in R))
        c.append("        {")
        c.append("            const u32 nblocks = k >> 8, sb = lane >> 4, g16 = lane & 15u;")
        c.append("            const u32 chunk = g16 >> 2, pos = (g16 & 3u) * 8u, sc_sh = (chunk & 1u) * 16u, b_off = chunk * 64u + pos, q_o = chunk * 32u + pos;")
        c.append("            const u32 blk_stride = uni_u32_(is_soa ? 2304u : 144u), step_o = uni_u32_(is_soa ? 4608u : 288u);")
        for r, (_, ro, rl) in enumerate(rsrcs):
            c.append(f"            const u32 sh{r}_ = uni_u32_(is_soa ? (2048u + ({rl}) * 16u) : ({ro})), sq{r}_ = uni_u32_(is_soa ? (({rl}) * 128u) : (({ro}) + 16u));")
        c.append("            u32 o_c = sb * blk_stride;")
        c.append("            #pragma clang loop unroll(disable)")
        c.append("            for (u32 i_c = sb; i_c < nblocks; i_c += 2u) {")
        def arm(fn):
            return " ".join(f"h{r}_ = {fn}_so_b128_({x[0]}, o_c, sh{r}_); q{r}_ = {fn}_so_b64_({x[0]}, o_c + q_o, sq{r}_);" for r, x in enumerate(rsrcs))
        c.append("                " + " ".join(f"u32x4 h{r}_; u32x2 q{r}_;" for r in R))
        c.append("                if (__builtin_expect(use_dlc, 1)) { " + arm("moe_ld_dec_slc") + " }")
        c.append("                else { " + arm("moe_ld_c") + " }")
        c.append("                const u32 kb_ = i_c * 256u + b_off;")
        c.append("                f32x4 A0, A1, A2, A3, N0 = {0,0,0,0}, N1 = {0,0,0,0}, N2 = {0,0,0,0}, N3 = {0,0,0,0};")
        def ldb(v, t):
            return f"{{ moe_cf32p_t p_ = (moe_cf32p_t)lds_bp[{t}] + kb_; {v}0 = *(moe_cf32x4p_t)(p_); {v}1 = *(moe_cf32x4p_t)(p_ + 4u); {v}2 = *(moe_cf32x4p_t)(p_ + 32u); {v}3 = *(moe_cf32x4p_t)(p_ + 36u); }}"
        c.append("                " + ldb("A", 0))
        c.append("                if (cnt > 1u) " + ldb("N", 1))
        c.append("                __builtin_amdgcn_sched_barrier(0);")
        for r in R:
            c.append(f"""                u32 sc0{r}_, sc1{r}_, m0{r}_, m1{r}_;
                if (is_soa) {{
                    u32 hi_ = (chunk >= 2u) ? h{r}_[3] : h{r}_[2];
                    u32 lo_ = (chunk < 2u) ? h{r}_[1] : ((chunk == 2u) ? h{r}_[2] : h{r}_[3]);
                    u32 pk_ = __builtin_amdgcn_alignbit(hi_, lo_, (0u - (chunk << 3)) & 31u);
                    sc0{r}_ = pk_ & 63u; m0{r}_ = (pk_ >> 6u) & 63u; sc1{r}_ = (pk_ >> 12u) & 63u; m1{r}_ = (pk_ >> 18u) & 63u;
                }} else {{
                    moe_unpack_q45_scales_(h{r}_[1], h{r}_[2], h{r}_[3], chunk, sc_sh, &sc0{r}_, &sc1{r}_, &m0{r}_, &m1{r}_);
                }}
                const float d{r}_ = fp16_to_f32((u16)h{r}_[0]), dm{r}_ = fp16_to_f32((u16)(h{r}_[0] >> 16));
                const float dsc0{r}_ = d{r}_ * (float)sc0{r}_, dsc1{r}_ = d{r}_ * (float)sc1{r}_, dm0{r}_ = dm{r}_ * (float)m0{r}_, dm1{r}_ = dm{r}_ * (float)m1{r}_;
                const u32 ql0{r}_ = q{r}_[0] & 0x0f0f0f0fu, ql1{r}_ = q{r}_[1] & 0x0f0f0f0fu, qh0{r}_ = (q{r}_[0] >> 4) & 0x0f0f0f0fu, qh1{r}_ = (q{r}_[1] >> 4) & 0x0f0f0f0fu;""")
        for t in range(max_cnt):
            v = "A" if t % 2 == 0 else "N"
            c.append(f"                if (cnt > {t}u) {{" if t else "                {")
            c.append(f"                    const float blo_ = (({v}0[0]+{v}0[1])+({v}0[2]+{v}0[3])) + (({v}1[0]+{v}1[1])+({v}1[2]+{v}1[3]));")
            c.append(f"                    const float bhi_ = (({v}2[0]+{v}2[1])+({v}2[2]+{v}2[3])) + (({v}3[0]+{v}3[1])+({v}3[2]+{v}3[3]));")
            for r in R:
                c.append(f"                    {{ const float slo_ = dot4_u8_f32x4_(ql0{r}_, {v}0) + dot4_u8_f32x4_(ql1{r}_, {v}1), shi_ = dot4_u8_f32x4_(qh0{r}_, {v}2) + dot4_u8_f32x4_(qh1{r}_, {v}3); "
                         f"D{t}_{r} += (dsc0{r}_ * slo_ + dsc1{r}_ * shi_) - (dm0{r}_ * blo_ + dm1{r}_ * bhi_); }}")
            if t + 2 < max_cnt:
                c.append(f"                    if (cnt > {t + 2}u) " + ldb(v, t + 2))
            c.append("                    __builtin_amdgcn_sched_barrier(0);")
            c.append("                }")
        c.append("                o_c += step_o;")
        c.append("            }")
        c.append("        }")
        return "\n".join(c)

    def _dedup_burst4(tname, rsrcs, max_cnt, inline_row_off=False):
        """Dot products of 4 rows with all the tokens of an expert, weights read once, into D<token>_<row>.
        rsrcs: (buffer, row offset, row in the SoA panel) for each row."""
        if tname == "iq4_xs":
            return _dedup_burst4_iq4xs(rsrcs, max_cnt)
        if tname == "q4_k":
            return _dedup_burst4_q4k(rsrcs, max_cnt)
        R = range(len(rsrcs))
        q5 = tname == "q5_k"
        b1, b2, b3 = (4, 32, 36) if q5 else (4, 64, 68)
        c = []
        c.append("        " + " ".join(f"float D{t}_{r} = 0.0f;" for t in range(max_cnt) for r in R))
        c.append("        {")
        c.append("            const u32 nblocks = k >> 8, sb = lane >> 4, g16 = lane & 15u;")
        if q5:
            c.append("            const u32 chunk = g16 >> 2, pos = (g16 & 3u) * 8u, sc_sh = (chunk & 1u) * 16u, b_off = chunk * 64u + pos;")
            c.append("            const u32 hb_lo = 2u * chunk, hb_hi = 2u * chunk + 1u, hm_o = pos, q_o = chunk * 32u + pos;")
            c.append("            const u32 blk_stride = uni_u32_(is_soa ? 2816u : 176u), step_o = uni_u32_(is_soa ? 5632u : 352u);")
            if not inline_row_off:
                for r, (_, ro, rl) in enumerate(rsrcs):
                    c.append(f"            const u32 sh{r}_ = uni_u32_(is_soa ? (2560u + ({rl}) * 16u) : ({ro})), shm{r}_ = uni_u32_(is_soa ? (2048u + ({rl}) * 32u) : (({ro}) + 16u)), sq{r}_ = uni_u32_(is_soa ? (({rl}) * 128u) : (({ro}) + 48u));")
        else:
            c.append("            const u32 h = g16 >> 3, p = (g16 >> 2) & 1u, l0 = (g16 & 3u) * 8u;")
            c.append("            const u32 b_off = h * 128u + p * 32u + l0, sc_o = h * 8u, sc_sh = (p * 2u + (l0 >> 4)) * 8u;")
            c.append("            const u32 ql_o = h * 64u + p * 32u + l0, qh_o = h * 32u + l0, qh_sh_lo = 2u * p, qh_sh_hi = 2u * p + 4u;")
            c.append("            const u32 blk_stride = uni_u32_(is_soa ? 3360u : 210u), step_o = uni_u32_(is_soa ? 6720u : 420u);")
            if not inline_row_off:
                for r, (_, ro, rl) in enumerate(rsrcs):
                    c.append(f"            const u32 sd{r}_ = uni_u32_(is_soa ? (3328u + ({rl}) * 2u) : (({ro}) + 208u)), ss{r}_ = uni_u32_(is_soa ? (3072u + ({rl}) * 16u) : (({ro}) + 192u)), sql{r}_ = uni_u32_(is_soa ? (({rl}) * 128u) : ({ro})), sqh{r}_ = uni_u32_(is_soa ? (2048u + ({rl}) * 64u) : (({ro}) + 128u));")
        c.append("            u32 o_c = sb * blk_stride;")
        c.append("            #pragma clang loop unroll(disable)")
        c.append("            for (u32 i_c = sb; i_c < nblocks; i_c += 2u) {")
        def arm(fn):
            if q5:
                if inline_row_off:
                    # Fold row soffset into voffset (soff=0) to drop live soffset SGPRs and fix ROCm 24 ssp=1.
                    parts = []
                    for r, (buf, ro, rl) in enumerate(rsrcs):
                        parts.append(
                            f"h{r}_ = {fn}_so_b128_({buf}, o_c + (is_soa ? (2560u + ({rl}) * 16u) : ({ro})), 0u); "
                            f"hm{r}_ = {fn}_so_b64_({buf}, o_c + hm_o + (is_soa ? (2048u + ({rl}) * 32u) : (({ro}) + 16u)), 0u); "
                            f"q{r}_ = {fn}_so_b64_({buf}, o_c + q_o + (is_soa ? (({rl}) * 128u) : (({ro}) + 48u)), 0u);"
                        )
                    return " ".join(parts)
                return " ".join(f"h{r}_ = {fn}_so_b128_({x[0]}, o_c, sh{r}_); hm{r}_ = {fn}_so_b64_({x[0]}, o_c + hm_o, shm{r}_); q{r}_ = {fn}_so_b64_({x[0]}, o_c + q_o, sq{r}_);" for r, x in enumerate(rsrcs))
            if inline_row_off:
                # Fold row soffset into voffset (soff=0) to drop live soffset SGPRs and fix ROCm 24 ssp=1.
                parts = []
                for r, (buf, ro, rl) in enumerate(rsrcs):
                    parts.append(
                        f"dd{r}_ = {fn}_so_b16_({buf}, o_c + (is_soa ? (3328u + ({rl}) * 2u) : (({ro}) + 208u)), 0u); "
                        f"sc{r}_ = {fn}_so_b64_({buf}, o_c + sc_o + (is_soa ? (3072u + ({rl}) * 16u) : (({ro}) + 192u)), 0u); "
                        f"ql{r}_ = {fn}_so_b64_({buf}, o_c + ql_o + (is_soa ? (({rl}) * 128u) : ({ro})), 0u); "
                        f"qh{r}_ = {fn}_so_b64_({buf}, o_c + qh_o + (is_soa ? (2048u + ({rl}) * 64u) : (({ro}) + 128u)), 0u);"
                    )
                return " ".join(parts)
            return " ".join(f"dd{r}_ = {fn}_so_b16_({x[0]}, o_c, sd{r}_); sc{r}_ = {fn}_so_b64_({x[0]}, o_c + sc_o, ss{r}_); ql{r}_ = {fn}_so_b64_({x[0]}, o_c + ql_o, sql{r}_); qh{r}_ = {fn}_so_b64_({x[0]}, o_c + qh_o, sqh{r}_);" for r, x in enumerate(rsrcs))
        c.append("                " + " ".join((f"u32x4 h{r}_; u32x2 hm{r}_, q{r}_;" if q5 else f"u16 dd{r}_; u32x2 sc{r}_, ql{r}_, qh{r}_;") for r in R))
        c.append("                if (__builtin_expect(use_dlc, 1)) { " + arm("moe_ld_dec_slc") + " }")
        c.append("                else { " + arm("moe_ld_c") + " }")
        c.append("                const u32 kb_ = i_c * 256u + b_off;")
        c.append("                f32x4 A0, A1, A2, A3, N0 = {0,0,0,0}, N1 = {0,0,0,0}, N2 = {0,0,0,0}, N3 = {0,0,0,0};")
        def ldb(v, t):
            return f"{{ moe_cf32p_t p_ = (moe_cf32p_t)lds_bp[{t}] + kb_; {v}0 = *(moe_cf32x4p_t)(p_); {v}1 = *(moe_cf32x4p_t)(p_ + {b1}u); {v}2 = *(moe_cf32x4p_t)(p_ + {b2}u); {v}3 = *(moe_cf32x4p_t)(p_ + {b3}u); }}"
        c.append("                " + ldb("A", 0))
        c.append("                if (cnt > 1u) " + ldb("N", 1))
        c.append("                __builtin_amdgcn_sched_barrier(0);")
        for r in R:
            if q5:
                c.append(f"""                u32 sc0{r}_, sc1{r}_, m0{r}_, m1{r}_;
                if (is_soa) {{
                    u32 soa_sh_ = (0u - (chunk << 3)) & 31u;
                    u32 hi_ = (chunk >= 2u) ? h{r}_[3] : h{r}_[2];
                    u32 lo_ = (chunk < 2u) ? h{r}_[1] : ((chunk == 2u) ? h{r}_[2] : h{r}_[3]);
                    u32 pk_ = __builtin_amdgcn_alignbit(hi_, lo_, soa_sh_);
                    sc0{r}_ = pk_ & 63u; m0{r}_ = (pk_ >> 6u) & 63u; sc1{r}_ = (pk_ >> 12u) & 63u; m1{r}_ = (pk_ >> 18u) & 63u;
                }} else {{
                    moe_unpack_q45_scales_(h{r}_[1], h{r}_[2], h{r}_[3], chunk, sc_sh, &sc0{r}_, &sc1{r}_, &m0{r}_, &m1{r}_);
                }}
                const float d{r}_ = fp16_to_f32((u16)h{r}_[0]), dm{r}_ = fp16_to_f32((u16)(h{r}_[0] >> 16));
                const float dsc0{r}_ = d{r}_ * (float)sc0{r}_, dsc1{r}_ = d{r}_ * (float)sc1{r}_, dm0{r}_ = dm{r}_ * (float)m0{r}_, dm1{r}_ = dm{r}_ * (float)m1{r}_;
                const u32 ql0{r}_ = moe_q5_pack4_(q{r}_[0], hm{r}_[0], hb_lo), ql1{r}_ = moe_q5_pack4_(q{r}_[1], hm{r}_[1], hb_lo);
                const u32 qh0{r}_ = moe_q5_pack4_(q{r}_[0] >> 4, hm{r}_[0], hb_hi), qh1{r}_ = moe_q5_pack4_(q{r}_[1] >> 4, hm{r}_[1], hb_hi);""")
            else:
                c.append(f"""                const float d{r}_ = fp16_to_f32(dd{r}_);
                const float dsl{r}_ = d{r}_ * (float)(i8)(sc{r}_[0] >> sc_sh), dsh{r}_ = d{r}_ * (float)(i8)(sc{r}_[1] >> sc_sh);
                const u32 ql0{r}_ = moe_q6_pack4_(ql{r}_[0], qh{r}_[0], qh_sh_lo), ql1{r}_ = moe_q6_pack4_(ql{r}_[1], qh{r}_[1], qh_sh_lo);
                const u32 qh0{r}_ = moe_q6_pack4_(ql{r}_[0] >> 4, qh{r}_[0], qh_sh_hi), qh1{r}_ = moe_q6_pack4_(ql{r}_[1] >> 4, qh{r}_[1], qh_sh_hi);""")
        sc32 = "" if q5 else "32.0f * "
        for t in range(max_cnt):
            v = "A" if t % 2 == 0 else "N"
            c.append(f"                if (cnt > {t}u) {{" if t else "                {")
            c.append(f"                    const float blo_ = {sc32}((({v}0[0]+{v}0[1])+({v}0[2]+{v}0[3])) + (({v}1[0]+{v}1[1])+({v}1[2]+{v}1[3])));")
            c.append(f"                    const float bhi_ = {sc32}((({v}2[0]+{v}2[1])+({v}2[2]+{v}2[3])) + (({v}3[0]+{v}3[1])+({v}3[2]+{v}3[3])));")
            for r in R:
                dots = f"const float slo_ = dot4_u8_f32x4_(ql0{r}_, {v}0) + dot4_u8_f32x4_(ql1{r}_, {v}1), shi_ = dot4_u8_f32x4_(qh0{r}_, {v}2) + dot4_u8_f32x4_(qh1{r}_, {v}3);"
                acc = (f"D{t}_{r} += (dsc0{r}_ * slo_ + dsc1{r}_ * shi_) - (dm0{r}_ * blo_ + dm1{r}_ * bhi_);" if q5 else
                       f"D{t}_{r} += dsl{r}_ * (slo_ - blo_) + dsh{r}_ * (shi_ - bhi_);")
                c.append(f"                    {{ {dots} {acc} }}")
            if t + 2 < max_cnt:
                c.append(f"                    if (cnt > {t + 2}u) " + ldb(v, t + 2))
            c.append("                    __builtin_amdgcn_sched_barrier(0);")
            c.append("                }")
        c.append("                o_c += step_o;")
        c.append("            }")
        c.append("        }")
        return "\n".join(c)

    # =========================================================================
    # 1B. DECODE M=1 FUSED MoE GATE + UP + (BIAS) + ALL-7 GLU (4 wt rows/wave!)
    # =========================================================================
    glu_m1_params = [
        "moe_cptr_t ag", "moe_cptr_t au", "moe_cptr_t b", "moe_ptr_t c",
        "moe_ci32p_t ids", "moe_cptr_t bg", "moe_cptr_t bu",
        "u32 n", "u32 k", "u32 n_slots", "u32 b_ne1", "u32 glu_op", "float alpha", "float limit",
        "u64 ids_nb0", "u64 ag_nb1", "u64 ag_nb2", "u64 au_nb1", "u64 au_nb2",
        "u64 b_nb1", "u64 c_nb0", "u64 c_nb1", "u64 bg_nb1", "u64 bu_nb1",
    ]
    for tname in MOE_GLU_EXT:
        for csfx, ld in (("", "moe_ld_rt"),):
            if tname in ("q5_k", "q6_k"):
                glu_m4_branch = f"""    if (uni_u32_(kfd_slc & 4u) != 0u) {{
        __attribute__((address_space(3), aligned(8))) static u64 lds_bp[4];
        moe_cu32p_t tasks_buf = (moe_cu32p_t)ids;
        const u32 task_id = uni_u32_(WG_Y());
        if (task_id >= uni_u32_(tasks_buf[0])) return;
        const u32 tbase  = 4u + task_id * 6u;
        const i32 expert = (i32)uni_u32_(tasks_buf[tbase + 0u]);
        const u32 cnt    = uni_u32_(tasks_buf[tbase + 1u]);
        if (LID_X() < cnt) {{
            u32 pt = tasks_buf[tbase + 2u + LID_X()];
            lds_bp[LID_X()] = (u64)(b + (u64)((b_ne1 == 1u) ? 0u : ((pt & 0xffffu) % b_ne1)) * b_nb1 + (u64)(pt >> 16) * ids_nb0);
        }}
        BARRIER();
        if (ni0 >= n) return;
        const u32 ni1 = ni0 + 1u;
        const bool has1 = (ni1 < n);
        if (expert < 0) {{
            if (lane == 0u) {{
                float zv = glu_eval_(0.0f, 0.0f, glu_op, alpha, limit);
                for (u32 ti = 0u; ti < cnt; ++ti) {{
                    u32 pt = tasks_buf[tbase + 2u + ti];
                    u64 coff = (u64)(pt & 0xffffu) * c_nb1 + (u64)(pt >> 16) * c_nb0;
                    *(moe_f32p_t)(c + (u64)ni0 * 4u + coff) = zv;
                    if (has1) *(moe_f32p_t)(c + (u64)ni1 * 4u + coff) = zv;
                }}
            }}
            return;
        }}
        const bool use_dlc = (uni_u32_(kfd_slc & 1u) != 0u);
        const bool is_soa  = (uni_u32_(kfd_slc & 2u) != 0u);
        const u32 rbytes = {rbytes_expr(tname)};
        const u32 rl0 = uni_u32_(ni0 & 15u);
        const u32 ni_base = is_soa ? (ni0 & ~15u) : ni0;
        #pragma clang loop unroll(disable)
        for (u32 rr = 0u; rr < 2u; ++rr) {{
            if (rr == 1u && !has1) break;
            const u32 ni_r = ni0 + rr;
            const u32 rl_r = rl0 + rr;
            float g0, g1, g2, g3, u0, u1, u2, u3;
            {{
                const u32 gro_r = (rr == 0u) ? 0u : (u32)ag_nb1;
                const __amdgpu_buffer_rsrc_t rg = moe_buf_rsrc_(ag + (u64)ni_base * ag_nb1 + (u64)(u32)expert * ag_nb2, is_soa ? (rbytes * 16u) : (rbytes + (has1 ? (u32)ag_nb1 : 0u)));
                float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
{_m4_q56_row_dot4(tname, "rg", "gro_r", "rl_r", 4)}
                moe_warp_sum4_dpp_(&g0, &g1, &g2, &g3, d0, d1, d2, d3);
            }}
            {{
                const u32 uro_r = (rr == 0u) ? 0u : (u32)au_nb1;
                const __amdgpu_buffer_rsrc_t ru = moe_buf_rsrc_(au + (u64)ni_base * au_nb1 + (u64)(u32)expert * au_nb2, is_soa ? (rbytes * 16u) : (rbytes + (has1 ? (u32)au_nb1 : 0u)));
                float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
{_m4_q56_row_dot4(tname, "ru", "uro_r", "rl_r", 4)}
                moe_warp_sum4_dpp_(&u0, &u1, &u2, &u3, d0, d1, d2, d3);
            }}
            if (lane == 0u) {{
                float bg_v = bg ? *(moe_cf32p_t)(bg + (u64)(u32)expert * bg_nb1 + (u64)ni_r * 4u) : 0.0f;
                float bu_v = bu ? *(moe_cf32p_t)(bu + (u64)(u32)expert * bu_nb1 + (u64)ni_r * 4u) : 0.0f;
                u32 pt0 = tasks_buf[tbase + 2u];
                *(moe_f32p_t)(c + (u64)ni_r * 4u + (u64)(pt0 & 0xffffu) * c_nb1 + (u64)(pt0 >> 16) * c_nb0) = glu_eval_(g0 + bg_v, u0 + bu_v, glu_op, alpha, limit);
                if (cnt > 1u) {{ u32 pt1 = tasks_buf[tbase + 3u]; *(moe_f32p_t)(c + (u64)ni_r * 4u + (u64)(pt1 & 0xffffu) * c_nb1 + (u64)(pt1 >> 16) * c_nb0) = glu_eval_(g1 + bg_v, u1 + bu_v, glu_op, alpha, limit); }}
                if (cnt > 2u) {{ u32 pt2 = tasks_buf[tbase + 4u]; *(moe_f32p_t)(c + (u64)ni_r * 4u + (u64)(pt2 & 0xffffu) * c_nb1 + (u64)(pt2 >> 16) * c_nb0) = glu_eval_(g2 + bg_v, u2 + bu_v, glu_op, alpha, limit); }}
                if (cnt > 3u) {{ u32 pt3 = tasks_buf[tbase + 5u]; *(moe_f32p_t)(c + (u64)ni_r * 4u + (u64)(pt3 & 0xffffu) * c_nb1 + (u64)(pt3 >> 16) * c_nb0) = glu_eval_(g3 + bg_v, u3 + bu_v, glu_op, alpha, limit); }}
            }}
        }}
        return;
    }}
"""
                glu_m1_setup = f"""        const bool use_dlc = (uni_u32_(kfd_slc & 1u) != 0u);
        const bool is_soa  = (uni_u32_(kfd_slc & 2u) != 0u);
        const u32 rbytes = {rbytes_expr(tname)};
        const u32 rl0 = uni_u32_(ni0 & 15u);
        const u32 rl1 = uni_u32_(has1 ? (rl0 + 1u) : rl0);
        const u32 g_roff1 = uni_u32_(has1 ? (u32)ag_nb1 : 0u);
        const u32 u_roff1 = uni_u32_(has1 ? (u32)au_nb1 : 0u);
        const u32 ni_base = is_soa ? (ni0 & ~15u) : ni0;
        const __amdgpu_buffer_rsrc_t rg = moe_buf_rsrc_(ag + (u64)ni_base * ag_nb1 + (u64)(u32)expert * ag_nb2, is_soa ? (rbytes * 16u) : (rbytes + g_roff1));
        const __amdgpu_buffer_rsrc_t ru = moe_buf_rsrc_(au + (u64)ni_base * au_nb1 + (u64)(u32)expert * au_nb2, is_soa ? (rbytes * 16u) : (rbytes + u_roff1));
        moe_cf32p_t bf = (moe_cf32p_t)(b + (u64)((b_ne1 == 1u) ? 0u : (slot % b_ne1)) * b_nb1);
{_m1_inner(tname, ld, [("rg", "", "rl0"), ("rg", "g_roff1", "rl1"), ("ru", "", "rl0"), ("ru", "u_roff1", "rl1")])}"""
            else:
                glu_m4_branch = ""
                glu_m1_setup = f"""        const u32 rbytes = {rbytes_expr(tname)};
        moe_cptr_t g0p = ag + (u64)ni0 * ag_nb1 + (u64)(u32)expert * ag_nb2;
        moe_cptr_t u0p = au + (u64)ni0 * au_nb1 + (u64)(u32)expert * au_nb2;
        __amdgpu_buffer_rsrc_t ra0 = moe_buf_rsrc_(g0p, rbytes);
        __amdgpu_buffer_rsrc_t ra1 = moe_buf_rsrc_(has1 ? (g0p + ag_nb1) : g0p, rbytes);
        __amdgpu_buffer_rsrc_t ra2 = moe_buf_rsrc_(u0p, rbytes);
        __amdgpu_buffer_rsrc_t ra3 = moe_buf_rsrc_(has1 ? (u0p + au_nb1) : u0p, rbytes);
        moe_cf32p_t bf = (moe_cf32p_t)(b + (u64)((b_ne1 == 1u) ? 0u : (slot % b_ne1)) * b_nb1);
{_m1_inner(tname, ld)}"""
            body = f"""    const u32 lane = LID_X() & 31u;
    const u32 wid  = uni_u32_(LID_X() >> 5);
    const u32 ni0  = uni_u32_((WG_X() * 2u + wid) * 2u);
{glu_m4_branch}    const u32 slot = uni_u32_(WG_Y());
    if (ni0 >= n || slot >= n_slots) return;
    const u32 ni1 = ni0 + 1u;
    const bool has1 = (ni1 < n);
    const i32 expert = (i32)uni_u32_((u32)(*(const __attribute__((address_space(1))) i32 *)((moe_cptr_t)ids + (u64)slot * ids_nb0)));
    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    if (expert >= 0) {{
{glu_m1_setup}
    }}
    float sg0, sg1, su0, su1;
    moe_warp_sum4_dpp_(&sg0, &sg1, &su0, &su1, acc0, acc1, acc2, acc3);
    if (lane == 0u) {{
        u64 s_off = (u64)slot * c_nb1;
        if (expert >= 0) {{
            if (bg) {{
                moe_cptr_t bgp = bg + (u64)(u32)expert * bg_nb1;
                sg0 += *(moe_cf32p_t)(bgp + (u64)ni0 * 4u);
                if (has1) sg1 += *(moe_cf32p_t)(bgp + (u64)ni1 * 4u);
            }}
            if (bu) {{
                moe_cptr_t bup = bu + (u64)(u32)expert * bu_nb1;
                su0 += *(moe_cf32p_t)(bup + (u64)ni0 * 4u);
                if (has1) su1 += *(moe_cf32p_t)(bup + (u64)ni1 * 4u);
            }}
            *(moe_f32p_t)(c + (u64)ni0 * c_nb0 + s_off) = glu_eval_(sg0, su0, glu_op, alpha, limit);
            if (has1) *(moe_f32p_t)(c + (u64)ni1 * c_nb0 + s_off) = glu_eval_(sg1, su1, glu_op, alpha, limit);
        }} else {{
            float zv = glu_eval_(0.0f, 0.0f, glu_op, alpha, limit);
            *(moe_f32p_t)(c + (u64)ni0 * c_nb0 + s_off) = zv;
            if (has1) *(moe_f32p_t)(c + (u64)ni1 * c_nb0 + s_off) = zv;
        }}
    }}
"""
            out.append(emit_kernel(f"k_moe_glu_m1_{tname}", glu_m1_params + ["u32 kfd_slc"], body, occ_64))

    # 1B2. SMALL-BATCH M=2..16 GATE + UP: one task = one expert and up to 4 tokens, 4 weight rows at a time
    #      (same arguments as the task mode of k_moe_glu_m1_*)
    for tname in ("q5_k", "q6_k", "iq4_xs"):
        body = f"""    __attribute__((address_space(3), aligned(8))) static u64 lds_bp[4];
    const u32 lane = LID_X() & 31u;
    const u32 wid  = uni_u32_(LID_X() >> 5);
    const u32 ni0  = uni_u32_((WG_X() * 2u + wid) * 2u);
    moe_cu32p_t tasks_buf = (moe_cu32p_t)ids;
    const u32 task_id = uni_u32_(WG_Y());
    if (task_id >= uni_u32_(tasks_buf[0])) return;
    const u32 tbase  = 4u + task_id * 6u;
    const i32 expert = (i32)uni_u32_(tasks_buf[tbase + 0u]);
    const u32 cnt    = uni_u32_(tasks_buf[tbase + 1u]);
    if (LID_X() < cnt) {{
        u32 pt = tasks_buf[tbase + 2u + LID_X()];
        lds_bp[LID_X()] = (u64)(b + (u64)((b_ne1 == 1u) ? 0u : ((pt & 0xffffu) % b_ne1)) * b_nb1 + (u64)(pt >> 16) * ids_nb0);
    }}
    BARRIER();
    if (ni0 >= n) return;
    const u32 ni1 = ni0 + 1u;
    const bool has1 = (ni1 < n);
    float g0 = 0.0f, g1 = 0.0f, g2 = 0.0f, g3 = 0.0f, u0 = 0.0f, u1 = 0.0f, u2 = 0.0f, u3 = 0.0f;
    float g4 = 0.0f, g5 = 0.0f, g6 = 0.0f, g7 = 0.0f, u4 = 0.0f, u5 = 0.0f, u6 = 0.0f, u7 = 0.0f;
    if (expert >= 0) {{
        const bool use_dlc = (uni_u32_(kfd_slc & 1u) != 0u);
        const bool is_soa  = (uni_u32_(kfd_slc & 2u) != 0u);
        const u32 rbytes = {rbytes_expr(tname)};
        const u32 rl0 = uni_u32_(ni0 & 15u), rl1 = uni_u32_(has1 ? (rl0 + 1u) : rl0);
        const u32 g_ro1 = uni_u32_(has1 ? (u32)ag_nb1 : 0u), u_ro1 = uni_u32_(has1 ? (u32)au_nb1 : 0u);
        const u32 ni_base = is_soa ? (ni0 & ~15u) : ni0;
        const __amdgpu_buffer_rsrc_t rg = moe_buf_rsrc_(ag + (u64)ni_base * ag_nb1 + (u64)(u32)expert * ag_nb2, is_soa ? (rbytes * 16u) : (rbytes + g_ro1));
        const __amdgpu_buffer_rsrc_t ru = moe_buf_rsrc_(au + (u64)ni_base * au_nb1 + (u64)(u32)expert * au_nb2, is_soa ? (rbytes * 16u) : (rbytes + u_ro1));
{_dedup_burst4(tname, [("rg", "0u", "rl0"), ("rg", "g_ro1", "rl1"), ("ru", "0u", "rl0"), ("ru", "u_ro1", "rl1")], 4)}
        moe_warp_sum4_dpp_(&g0, &g1, &g2, &g3, D0_0, D1_0, D2_0, D3_0);
        moe_warp_sum4_dpp_(&g4, &g5, &g6, &g7, D0_1, D1_1, D2_1, D3_1);
        moe_warp_sum4_dpp_(&u0, &u1, &u2, &u3, D0_2, D1_2, D2_2, D3_2);
        moe_warp_sum4_dpp_(&u4, &u5, &u6, &u7, D0_3, D1_3, D2_3, D3_3);
    }}
    if (lane == 0u) {{
        const float bg0 = (bg && expert >= 0) ? *(moe_cf32p_t)(bg + (u64)(u32)expert * bg_nb1 + (u64)ni0 * 4u) : 0.0f;
        const float bu0 = (bu && expert >= 0) ? *(moe_cf32p_t)(bu + (u64)(u32)expert * bu_nb1 + (u64)ni0 * 4u) : 0.0f;
        const float bg1 = (bg && expert >= 0 && has1) ? *(moe_cf32p_t)(bg + (u64)(u32)expert * bg_nb1 + (u64)ni1 * 4u) : 0.0f;
        const float bu1 = (bu && expert >= 0 && has1) ? *(moe_cf32p_t)(bu + (u64)(u32)expert * bu_nb1 + (u64)ni1 * 4u) : 0.0f;
        #define MOE_GLU_ST_(T_, G0_, U0_, G1_, U1_) do {{ \\
            const u32 pt_ = tasks_buf[tbase + 2u + (T_)]; \\
            moe_f32p_t o_ = (moe_f32p_t)(c + (u64)ni0 * 4u + (u64)(pt_ & 0xffffu) * c_nb1 + (u64)(pt_ >> 16) * c_nb0); \\
            o_[0] = glu_eval_((G0_) + bg0, (U0_) + bu0, glu_op, alpha, limit); \\
            if (has1) o_[1] = glu_eval_((G1_) + bg1, (U1_) + bu1, glu_op, alpha, limit); \\
        }} while (0)
        MOE_GLU_ST_(0u, g0, u0, g4, u4);
        if (cnt > 1u) MOE_GLU_ST_(1u, g1, u1, g5, u5);
        if (cnt > 2u) MOE_GLU_ST_(2u, g2, u2, g6, u6);
        if (cnt > 3u) MOE_GLU_ST_(3u, g3, u3, g7, u7);
        #undef MOE_GLU_ST_
    }}
"""
        out.append(emit_kernel(f"k_moe_glu_dedup_{tname}", glu_m1_params + ["u32 kfd_slc"], body, occ_64))

    # Universal rare-quant M=1 GLU (replaces 13 rare glu_m1_* + 13 rare glu_m4_* = -25 kernels; uniform-SGPR u32 qtype)
    rare_glu_m1_body = """    const u32 lane = LID_X() & 31u;
    const u32 wid  = uni_u32_(LID_X() >> 5);
    const u32 ni0  = uni_u32_((WG_X() * 2u + wid) * 2u);
    const u32 slot = uni_u32_(WG_Y());
    if (ni0 >= n || slot >= n_slots) return;
    const u32 ni1 = ni0 + 1u;
    const bool has1 = (ni1 < n);
    const i32 expert = (i32)uni_u32_((u32)(*(const __attribute__((address_space(1))) i32 *)((moe_cptr_t)ids + (u64)slot * ids_nb0)));
    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    if (expert >= 0) {
        u32 BLK, BLKB, BSH;
        flash_type_info_(qtype, &BLK, &BLKB, &BSH);
        const u32 nblocks = (k + BLK - 1u) / BLK;
        const u8 * g0p = ag + (u64)ni0 * ag_nb1 + (u64)(u32)expert * ag_nb2;
        const u8 * g1p = has1 ? (g0p + ag_nb1) : g0p;
        const u8 * u0p = au + (u64)ni0 * au_nb1 + (u64)(u32)expert * au_nb2;
        const u8 * u1p = has1 ? (u0p + au_nb1) : u0p;
        moe_cf32p_t bf = (moe_cf32p_t)(b + (u64)((b_ne1 == 1u) ? 0u : (slot % b_ne1)) * b_nb1);
        #pragma clang loop unroll(disable)
        for (u32 bi = 0u; bi < nblocks; ++bi) {
            const u32 kbase = bi * BLK;
            const u64 boff = (u64)bi * BLKB;
            const u8 * gb0 = g0p + boff, * gb1 = g1p + boff;
            const u8 * ub0 = u0p + boff, * ub1 = u1p + boff;
            #pragma clang loop unroll(disable)
            for (u32 e = 0u; e < BLK; e += 32u) {
                const u32 j = e + lane;
                const u32 kk = kbase + j;
                if (kk < k) {
                    const float bv = bf[kk];
                    acc0 += flash_dq_type_(qtype, gb0, j) * bv;
                    if (has1) acc1 += flash_dq_type_(qtype, gb1, j) * bv;
                    acc2 += flash_dq_type_(qtype, ub0, j) * bv;
                    if (has1) acc3 += flash_dq_type_(qtype, ub1, j) * bv;
                }
            }
        }
    }
    float sg0, sg1, su0, su1;
    moe_warp_sum4_dpp_(&sg0, &sg1, &su0, &su1, acc0, acc1, acc2, acc3);
    if (lane == 0u) {
        u64 s_off = (u64)slot * c_nb1;
        if (expert >= 0) {
            if (bg) {
                moe_cptr_t bgp = bg + (u64)(u32)expert * bg_nb1;
                sg0 += *(moe_cf32p_t)(bgp + (u64)ni0 * 4u);
                if (has1) sg1 += *(moe_cf32p_t)(bgp + (u64)ni1 * 4u);
            }
            if (bu) {
                moe_cptr_t bup = bu + (u64)(u32)expert * bu_nb1;
                su0 += *(moe_cf32p_t)(bup + (u64)ni0 * 4u);
                if (has1) su1 += *(moe_cf32p_t)(bup + (u64)ni1 * 4u);
            }
            *(moe_f32p_t)(c + (u64)ni0 * c_nb0 + s_off) = glu_eval_(sg0, su0, glu_op, alpha, limit);
            if (has1) *(moe_f32p_t)(c + (u64)ni1 * c_nb0 + s_off) = glu_eval_(sg1, su1, glu_op, alpha, limit);
        } else {
            float zv = glu_eval_(0.0f, 0.0f, glu_op, alpha, limit);
            *(moe_f32p_t)(c + (u64)ni0 * c_nb0 + s_off) = zv;
            if (has1) *(moe_f32p_t)(c + (u64)ni1 * c_nb0 + s_off) = zv;
        }
    }
"""
    out.append(emit_kernel("k_moe_glu_m1_rare",
                           ["const u8 * ag", "const u8 * au"] + glu_m1_params[2:] + ["u32 kfd_slc", "u32 qtype"],
                           rare_glu_m1_body, occ_64))

    # =========================================================================
    # 1C. DECODE M=1 FUSED MoE DOWN + (BIAS) + (SCALE) + PROBS + WSUM (4 rows/wave!)
    # =========================================================================
    dn_m1_params = [
        "moe_cptr_t as", "moe_cptr_t b", "moe_cf32p_t probs", "moe_ptr_t c",
        "moe_ci32p_t ids", "moe_cptr_t bd", "moe_cptr_t scale_as",
        "u32 n", "u32 k", "u32 n_slots", "u32 b_ne1", "u32 sa_mode",
        "u64 ids_nb0", "u64 a_nb1", "u64 a_nb2", "u64 b_nb1", "u64 c_nb0",
        "u64 bd_nb1", "u64 sa_nb0", "u64 sa_nb1",
    ]
    for tname in MOE_DN_EXT:
        for csfx, ld in (("", "moe_ld_rt"),):
            if tname in ("q5_k", "q6_k"):
                dn_m4_branch = f"""    if (uni_u32_(kfd_slc & 4u) != 0u) {{
        __attribute__((address_space(3), aligned(8))) static u64 lds_bp[8];
        __attribute__((address_space(3), aligned(4))) static u32 lds_lt[8];
        __attribute__((address_space(3), aligned(4))) static float lds_pr[8];
        __attribute__((address_space(3), aligned(4))) static float lds_tot[2][4][8];
        lds_tot[wid][lane >> 3][lane & 7u] = 0.0f;
        const u32 rbytes = {rbytes_expr(tname)};
        const bool use_dlc = (uni_u32_(kfd_slc & 1u) != 0u);
        const bool is_soa  = (uni_u32_(kfd_slc & 2u) != 0u);
        const u32 rl0 = uni_u32_(r0 & 15u);
        const u32 r_base = is_soa ? (r0 & ~15u) : r0;
        const u32 valid_r_m1 = uni_u32_((r0 + 3u < n) ? 3u : ((r0 + 2u < n) ? 2u : ((r0 + 1u < n) ? 1u : 0u)));
        const u32 rbytes_all = uni_u32_(is_soa ? (rbytes * 16u) : (rbytes + valid_r_m1 * (u32)a_nb1));
        moe_cu32p_t tasks_buf = (moe_cu32p_t)ids;
        const u32 m = n_slots;
        const u32 p_stride_f32 = uni_u32_(kfd_slc >> 16);
        const u32 n_valid = uni_u32_(tasks_buf[1]);
        const u32 tb_ = uni_u32_(WG_Y() * 8u);
        #pragma clang loop unroll(disable)
        for (u32 u = 0u; u < n_valid; ++u) {{
            const u32 tbase  = 4u + u * 6u;
            const i32 expert = (i32)uni_u32_(tasks_buf[tbase + 0u]);
            const u32 cnt0   = uni_u32_(tasks_buf[tbase + 1u]);
            const bool merge2 = (u + 1u < n_valid) && ((i32)uni_u32_(tasks_buf[tbase + 6u]) == expert);
            const u32 cnt    = cnt0 + (merge2 ? uni_u32_(tasks_buf[tbase + 7u]) : 0u);
            if (merge2) ++u;
            if (m > 8u) {{
                bool any_in = false;
                for (u32 ti_ = 0u; ti_ < cnt; ++ti_) {{
                    u32 pt_ = (ti_ < cnt0) ? uni_u32_(tasks_buf[tbase + 2u + ti_]) : uni_u32_(tasks_buf[tbase + 8u + (ti_ - cnt0)]);
                    if (((pt_ >> 16) - tb_) < 8u) {{ any_in = true; break; }}
                }}
                if (!any_in) continue;
            }}
            if (LID_X() < 8u) {{
                u32 ti_ = LID_X();
                if (ti_ < cnt) {{
                    u32 pt = (ti_ < cnt0) ? tasks_buf[tbase + 2u + ti_] : tasks_buf[tbase + 8u + (ti_ - cnt0)];
                    u32 sl_ = pt & 0xffffu, tk_ = pt >> 16;
                    lds_bp[ti_] = (u64)(b + (u64)((b_ne1 == 1u) ? 0u : (sl_ % b_ne1)) * b_nb1 + (u64)tk_ * ids_nb0);
                    lds_lt[ti_] = tk_ - tb_;
                    lds_pr[ti_] = probs[(u64)tk_ * p_stride_f32 + sl_];
                }} else {{
                    lds_lt[ti_] = 99u;
                    lds_pr[ti_] = 0.0f;
                }}
            }}
            BARRIER();
            if (r0 < n) {{
                const __amdgpu_buffer_rsrc_t ra = moe_buf_rsrc_(as + (u64)r_base * a_nb1 + (u64)(u32)expert * a_nb2, rbytes_all);
                #pragma clang loop unroll(disable)
                for (u32 rr = 0u; rr < 4u; ++rr) {{
                    if (r0 + rr >= n) break;
                    const u32 rl_r = rl0 + rr;
                    const u32 ro_r = rr * (u32)a_nb1;
                    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f, d4 = 0.0f, d5 = 0.0f, d6 = 0.0f, d7 = 0.0f;
{_m4_q56_row_dot4(tname, "ra", "ro_r", "rl_r", 8)}
                    moe_warp_sum4_dpp_(&d0, &d1, &d2, &d3, d0, d1, d2, d3);
                    if (cnt > 4u) moe_warp_sum4_dpp_(&d4, &d5, &d6, &d7, d4, d5, d6, d7);
                    if (lane == 0u) {{
                        float sv_ = (scale_as && sa_mode != 0u) ? moe_load_sa_(scale_as, sa_mode, (u32)expert, r0 + rr, sa_nb0, sa_nb1) : 1.0f;
                        float bv_ = bd ? *(moe_cf32p_t)(bd + (u64)(u32)expert * bd_nb1 + (u64)(r0 + rr) * 4u) : 0.0f;
                        #define MOE_DN_ACC_(J_, DV_) do {{ u32 lt_ = lds_lt[(J_)]; if (lt_ < 8u) lds_tot[wid][rr][lt_] += lds_pr[(J_)] * ((DV_) * sv_ + bv_); }} while (0)
                        MOE_DN_ACC_(0u, d0);
                        if (cnt > 1u) MOE_DN_ACC_(1u, d1);
                        if (cnt > 2u) MOE_DN_ACC_(2u, d2);
                        if (cnt > 3u) MOE_DN_ACC_(3u, d3);
                        if (cnt > 4u) {{
                            MOE_DN_ACC_(4u, d4);
                            if (cnt > 5u) MOE_DN_ACC_(5u, d5);
                            if (cnt > 6u) MOE_DN_ACC_(6u, d6);
                            if (cnt > 7u) MOE_DN_ACC_(7u, d7);
                        }}
                        #undef MOE_DN_ACC_
                    }}
                }}
            }}
            BARRIER();
        }}
        if (r0 < n) {{
            u32 rr_ = lane >> 3, tt_ = lane & 7u;
            if (r0 + rr_ < n && tb_ + tt_ < m) {{
                *(moe_f32p_t)(c + (u64)(tb_ + tt_) * c_nb0 + (u64)(r0 + rr_) * 4u) = lds_tot[wid][rr_][tt_];
            }}
        }}
        return;
    }}
"""
                dn_m1_pre = """    const bool use_dlc = (uni_u32_(kfd_slc & 1u) != 0u);
    const bool is_soa  = (uni_u32_(kfd_slc & 2u) != 0u);
    const u32 rl0 = uni_u32_(r0 & 15u);
    const u32 rl1 = uni_u32_(has1 ? (rl0 + 1u) : rl0);
    const u32 rl2 = uni_u32_(has2 ? (rl0 + 2u) : rl0);
    const u32 rl3 = uni_u32_(has3 ? (rl0 + 3u) : rl0);
    const u32 r_base = is_soa ? (r0 & ~15u) : r0;
    const u32 roff1 = uni_u32_(has1 ? (u32)a_nb1 : 0u);
    const u32 roff2 = uni_u32_(has2 ? (u32)(a_nb1 * 2u) : 0u);
    const u32 roff3 = uni_u32_(has3 ? (u32)(a_nb1 * 3u) : 0u);
    const u32 rbytes_all = uni_u32_(is_soa ? (rbytes * 16u) : (rbytes + (has3 ? roff3 : (has2 ? roff2 : roff1))));"""
                dn_m1_loop_body = f"""        const __amdgpu_buffer_rsrc_t ra = moe_buf_rsrc_(a0, rbytes_all);
        moe_cf32p_t bf = (moe_cf32p_t)(b + (u64)((b_ne1 == 1u) ? 0u : (sl % b_ne1)) * b_nb1);
        float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
{_m1_inner(tname, ld, [("ra", "", "rl0"), ("ra", "roff1", "rl1"), ("ra", "roff2", "rl2"), ("ra", "roff3", "rl3")], burst=True)}"""
            else:
                dn_m4_branch = ""
                dn_m1_pre = "    const u32 r_base = r0;"
                dn_m1_loop_body = f"""        __amdgpu_buffer_rsrc_t ra0 = moe_buf_rsrc_(a0, rbytes);
        __amdgpu_buffer_rsrc_t ra1 = moe_buf_rsrc_(has1 ? (a0 + a_nb1)      : a0, rbytes);
        __amdgpu_buffer_rsrc_t ra2 = moe_buf_rsrc_(has2 ? (a0 + a_nb1 * 2u) : a0, rbytes);
        __amdgpu_buffer_rsrc_t ra3 = moe_buf_rsrc_(has3 ? (a0 + a_nb1 * 3u) : a0, rbytes);
        moe_cf32p_t bf = (moe_cf32p_t)(b + (u64)((b_ne1 == 1u) ? 0u : (sl % b_ne1)) * b_nb1);
        float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
{_m1_inner(tname, ld)}"""
            body = f"""    const u32 lane = LID_X() & 31u;
    const u32 wid  = uni_u32_(LID_X() >> 5);
    const u32 r0   = uni_u32_((WG_X() * 2u + wid) * 4u);
{dn_m4_branch}    const u32 sl_lo = probs ? 0u : uni_u32_(WG_Y());
    const u32 sl_hi = probs ? n_slots : (sl_lo + 1u);
    if (r0 >= n || (!probs && sl_lo >= n_slots)) return;
    const bool has1 = (r0 + 1u < n), has2 = (r0 + 2u < n), has3 = (r0 + 3u < n);
    const u32 rbytes = {rbytes_expr(tname)};
{dn_m1_pre}
    moe_cptr_t a_row0 = as + (u64)r_base * a_nb1;
    float tot0 = 0.0f, tot1 = 0.0f, tot2 = 0.0f, tot3 = 0.0f;
    #pragma clang loop unroll(disable)
    for (u32 sl = sl_lo; sl < sl_hi; ++sl) {{
        i32 expert = (i32)uni_u32_((u32)(*(const __attribute__((address_space(1))) i32 *)((moe_cptr_t)ids + (u64)sl * ids_nb0)));
        if (expert < 0) continue;
        float pr = probs ? probs[sl] : 1.0f;
        moe_cptr_t a0 = a_row0 + (u64)(u32)expert * a_nb2;
{dn_m1_loop_body}
        float ps0 = pr, ps1 = pr, ps2 = pr, ps3 = pr;
        if (scale_as && sa_mode != 0u) {{
            if (sa_mode <= 2u) {{
                float sv = moe_load_sa_(scale_as, sa_mode, (u32)expert, r0, sa_nb0, sa_nb1);
                ps0 = pr * sv; ps1 = ps0; ps2 = ps0; ps3 = ps0;
            }} else {{
                ps0 = pr * moe_load_sa_(scale_as, 3u, (u32)expert, r0 + 0u, sa_nb0, sa_nb1);
                if (has1) ps1 = pr * moe_load_sa_(scale_as, 3u, (u32)expert, r0 + 1u, sa_nb0, sa_nb1);
                if (has2) ps2 = pr * moe_load_sa_(scale_as, 3u, (u32)expert, r0 + 2u, sa_nb0, sa_nb1);
                if (has3) ps3 = pr * moe_load_sa_(scale_as, 3u, (u32)expert, r0 + 3u, sa_nb0, sa_nb1);
            }}
        }}
        tot0 += ps0 * acc0; tot1 += ps1 * acc1; tot2 += ps2 * acc2; tot3 += ps3 * acc3;
        if (bd && lane == 0u) {{
            moe_cptr_t bdp = bd + (u64)(u32)expert * bd_nb1;
            tot0 += pr * (*(moe_cf32p_t)(bdp + (u64)(r0 + 0u) * 4u));
            if (has1) tot1 += pr * (*(moe_cf32p_t)(bdp + (u64)(r0 + 1u) * 4u));
            if (has2) tot2 += pr * (*(moe_cf32p_t)(bdp + (u64)(r0 + 2u) * 4u));
            if (has3) tot3 += pr * (*(moe_cf32p_t)(bdp + (u64)(r0 + 3u) * 4u));
        }}
    }}
    float s0, s1, s2, s3;
    moe_warp_sum4_dpp_(&s0, &s1, &s2, &s3, tot0, tot1, tot2, tot3);
    if (lane == 0u) {{
        const u64 s_off = probs ? 0ULL : ((u64)sl_lo * bd_nb1);
        *(moe_f32p_t)(c + s_off + (u64)(r0 + 0u) * c_nb0) = s0;
        if (has1) *(moe_f32p_t)(c + s_off + (u64)(r0 + 1u) * c_nb0) = s1;
        if (has2) *(moe_f32p_t)(c + s_off + (u64)(r0 + 2u) * c_nb0) = s2;
        if (has3) *(moe_f32p_t)(c + s_off + (u64)(r0 + 3u) * c_nb0) = s3;
    }}
"""
            out.append(emit_kernel(f"k_moe_down_wsum_m1_{tname}", dn_m1_params + ["u32 kfd_slc"], body, occ_64))

    # 1C2. SMALL-BATCH M=2..16 DOWN + WSUM: 4 weight rows at a time (same arguments as the task mode of k_moe_down_wsum_m1_*)
    for tname in ("q5_k", "q6_k", "q4_k"):
        use_lds_ep = tname in ("q5_k", "q6_k")
        lds_ep_decl = "\n    __attribute__((address_space(3), aligned(8))) volatile static u64 lds_ep[6];" if use_lds_ep else ""
        lds_ep_init = (
            "\n    if (LID_X() == 0u) {"
            " lds_ep[0] = (u64)c + (u64)uni_u32_(WG_Y() * 8u) * c_nb0;"
            " lds_ep[1] = (u64)bd;"
            " lds_ep[2] = (u64)scale_as;"
            " lds_ep[3] = (u64)probs;"
            " lds_ep[4] = (u64)as + (u64)r_base * a_nb1;"
            " lds_ep[5] = (u64)b; }"
            "\n    BARRIER();"
        ) if use_lds_ep else ""
        b_base_e = "(moe_cptr_t)lds_ep[5]" if use_lds_ep else "b"
        pr_base_e = "((moe_cf32p_t)lds_ep[3])" if use_lds_ep else "probs"
        a_base_e = "(moe_cptr_t)lds_ep[4]" if use_lds_ep else "as + (u64)r_base * a_nb1"
        sa_decl_e = "const u64 sa_u_ = lds_ep[2]; const u64 bd_u_ = lds_ep[1];\n            " if use_lds_ep else ""
        sa_expr_e = "(sa_u_ && sa_mode != 0u) ? moe_load_sa_((moe_cptr_t)sa_u_," if use_lds_ep else "(scale_as && sa_mode != 0u) ? moe_load_sa_(scale_as,"
        bd_expr_e = "bd_u_ ? *(moe_cf32p_t)((moe_cptr_t)bd_u_ +" if use_lds_ep else "bd ? *(moe_cf32p_t)(bd +"
        c_dst_e = "(moe_ptr_t)lds_ep[0] + (u64)tt_ * c_nb0 + (u64)(r0 + rr_) * 4u" if use_lds_ep else "c + (u64)(tb_ + tt_) * c_nb0 + (u64)(r0 + rr_) * 4u"
        rows4 = [("ra", "0u", "rl0"), ("ra", "ro1", "rl1"), ("ra", "ro2", "rl2"), ("ra", "ro3", "rl3")]
        body = f"""    __attribute__((address_space(3), aligned(8))) static u64 lds_bp[8];
    __attribute__((address_space(3), aligned(4))) static u32 lds_lt[8];
    __attribute__((address_space(3), aligned(4))) static float lds_pr[8];
    __attribute__((address_space(3), aligned(4))) static float lds_tot[2][4][8];{lds_ep_decl}
    const u32 lane = LID_X() & 31u;
    const u32 wid  = uni_u32_(LID_X() >> 5);
    const u32 r0   = uni_u32_((WG_X() * 2u + wid) * 4u);
    lds_tot[wid][lane >> 3][lane & 7u] = 0.0f;
    const u32 rbytes = {rbytes_expr(tname)};
    const bool use_dlc = (uni_u32_(kfd_slc & 1u) != 0u);
    const bool is_soa  = (uni_u32_(kfd_slc & 2u) != 0u);
    const bool has1 = (r0 + 1u < n), has2 = (r0 + 2u < n), has3 = (r0 + 3u < n);
    const u32 rl0 = uni_u32_(r0 & 15u), rl1 = uni_u32_(has1 ? rl0 + 1u : rl0), rl2 = uni_u32_(has2 ? rl0 + 2u : rl0), rl3 = uni_u32_(has3 ? rl0 + 3u : rl0);
    const u32 ro1 = uni_u32_(has1 ? (u32)a_nb1 : 0u), ro2 = uni_u32_(has2 ? (u32)a_nb1 * 2u : 0u), ro3 = uni_u32_(has3 ? (u32)a_nb1 * 3u : 0u);
    const u32 r_base = is_soa ? (r0 & ~15u) : r0;
    const u32 rbytes_all = uni_u32_(is_soa ? (rbytes * 16u) : (rbytes + (has3 ? ro3 : (has2 ? ro2 : ro1))));{lds_ep_init}
    moe_cu32p_t tasks_buf = (moe_cu32p_t)ids;
    const u32 m = n_slots;
    const u32 p_stride_f32 = uni_u32_(kfd_slc >> 16);
    const u32 n_valid = uni_u32_(tasks_buf[1]);
    const u32 tb_ = uni_u32_(WG_Y() * 8u);
    #pragma clang loop unroll(disable)
    for (u32 u = 0u; u < n_valid; ++u) {{
        const u32 tbase  = 4u + u * 6u;
        const i32 expert = (i32)uni_u32_(tasks_buf[tbase + 0u]);
        const u32 cnt0   = uni_u32_(tasks_buf[tbase + 1u]);
        const bool merge2 = (u + 1u < n_valid) && ((i32)uni_u32_(tasks_buf[tbase + 6u]) == expert);
        const u32 cnt    = cnt0 + (merge2 ? uni_u32_(tasks_buf[tbase + 7u]) : 0u);
        if (merge2) ++u;
        if (m > 8u) {{
            bool any_in = false;
            for (u32 ti_ = 0u; ti_ < cnt; ++ti_) {{
                u32 pt_ = (ti_ < cnt0) ? uni_u32_(tasks_buf[tbase + 2u + ti_]) : uni_u32_(tasks_buf[tbase + 8u + (ti_ - cnt0)]);
                if (((pt_ >> 16) - tb_) < 8u) {{ any_in = true; break; }}
            }}
            if (!any_in) continue;
        }}
        if (LID_X() < 8u) {{
            u32 ti_ = LID_X();
            if (ti_ < cnt) {{
                u32 pt = (ti_ < cnt0) ? tasks_buf[tbase + 2u + ti_] : tasks_buf[tbase + 8u + (ti_ - cnt0)];
                u32 sl_ = pt & 0xffffu, tk_ = pt >> 16;
                lds_bp[ti_] = (u64)({b_base_e} + (u64)((b_ne1 == 1u) ? 0u : (sl_ % b_ne1)) * b_nb1 + (u64)tk_ * ids_nb0);
                lds_lt[ti_] = tk_ - tb_;
                lds_pr[ti_] = {pr_base_e}[(u64)tk_ * p_stride_f32 + sl_];
            }} else {{
                lds_lt[ti_] = 99u;
                lds_pr[ti_] = 0.0f;
            }}
        }}
        BARRIER();
        if (r0 < n) {{
        const __amdgpu_buffer_rsrc_t ra = moe_buf_rsrc_({a_base_e} + (u64)(u32)expert * a_nb2, rbytes_all);
{_dedup_burst4(tname, rows4, 8, inline_row_off=True)}
{chr(10).join(f'''        moe_warp_sum4_dpp_(&D0_{r}, &D1_{r}, &D2_{r}, &D3_{r}, D0_{r}, D1_{r}, D2_{r}, D3_{r});
        if (cnt > 4u) moe_warp_sum4_dpp_(&D4_{r}, &D5_{r}, &D6_{r}, &D7_{r}, D4_{r}, D5_{r}, D6_{r}, D7_{r});''' for r in range(4))}
        if (lane == 0u) {{
            {sa_decl_e}#define MOE_DN_ACC_(R_, J_, DV_) do {{ u32 lt_ = lds_lt[(J_)]; if (lt_ < 8u) lds_tot[wid][(R_)][lt_] += lds_pr[(J_)] * ((DV_) * sv_ + bv_); }} while (0)
{chr(10).join(f'''            if (r0 + {r}u < n) {{
                const float sv_ = {sa_expr_e} sa_mode, (u32)expert, r0 + {r}u, sa_nb0, sa_nb1) : 1.0f;
                const float bv_ = {bd_expr_e} (u64)(u32)expert * bd_nb1 + (u64)(r0 + {r}u) * 4u) : 0.0f;
                MOE_DN_ACC_({r}u, 0u, D0_{r});
                if (cnt > 1u) MOE_DN_ACC_({r}u, 1u, D1_{r});
                if (cnt > 2u) MOE_DN_ACC_({r}u, 2u, D2_{r});
                if (cnt > 3u) MOE_DN_ACC_({r}u, 3u, D3_{r});
                if (cnt > 4u) {{
                    MOE_DN_ACC_({r}u, 4u, D4_{r});
                    if (cnt > 5u) MOE_DN_ACC_({r}u, 5u, D5_{r});
                    if (cnt > 6u) MOE_DN_ACC_({r}u, 6u, D6_{r});
                    if (cnt > 7u) MOE_DN_ACC_({r}u, 7u, D7_{r});
                }}
            }}''' for r in range(4))}
            #undef MOE_DN_ACC_
        }}
        }}
        BARRIER();
    }}
    if (r0 < n) {{
        const u32 rr_ = lane >> 3, tt_ = lane & 7u;
        if (r0 + rr_ < n && tb_ + tt_ < m) {{
            *(moe_f32p_t)({c_dst_e}) = lds_tot[wid][rr_][tt_];
        }}
    }}
"""
        out.append(emit_kernel(f"k_moe_down_dedup_{tname}", dn_m1_params + ["u32 kfd_slc"], body, occ_64))

    # Universal rare-quant M=1 DOWN+WSUM (replaces 13 rare down_wsum_m1_* + 13 rare down_wsum_m4_* = -25 kernels; uniform-SGPR u32 qtype)
    rare_dn_m1_body = """    const u32 lane = LID_X() & 31u;
    const u32 wid  = uni_u32_(LID_X() >> 5);
    const u32 r0   = uni_u32_((WG_X() * 2u + wid) * 4u);
    const u32 sl_lo = probs ? 0u : uni_u32_(WG_Y());
    const u32 sl_hi = probs ? n_slots : (sl_lo + 1u);
    if (r0 >= n || (!probs && sl_lo >= n_slots)) return;
    const bool has1 = (r0 + 1u < n), has2 = (r0 + 2u < n), has3 = (r0 + 3u < n);
    u32 BLK, BLKB, BSH;
    flash_type_info_(qtype, &BLK, &BLKB, &BSH);
    const u32 nblocks = (k + BLK - 1u) / BLK;
    const u8 * a_row0 = as + (u64)r0 * a_nb1;
    float tot0 = 0.0f, tot1 = 0.0f, tot2 = 0.0f, tot3 = 0.0f;
    #pragma clang loop unroll(disable)
    for (u32 sl = sl_lo; sl < sl_hi; ++sl) {
        i32 expert = (i32)uni_u32_((u32)(*(const __attribute__((address_space(1))) i32 *)((moe_cptr_t)ids + (u64)sl * ids_nb0)));
        if (expert < 0) continue;
        float pr = probs ? probs[sl] : 1.0f;
        const u8 * a0 = a_row0 + (u64)(u32)expert * a_nb2;
        const u8 * a1 = has1 ? (a0 + a_nb1) : a0;
        const u8 * a2 = has2 ? (a0 + a_nb1 * 2u) : a0;
        const u8 * a3 = has3 ? (a0 + a_nb1 * 3u) : a0;
        moe_cf32p_t bf = (moe_cf32p_t)(b + (u64)((b_ne1 == 1u) ? 0u : (sl % b_ne1)) * b_nb1);
        float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
        #pragma clang loop unroll(disable)
        for (u32 bi = 0u; bi < nblocks; ++bi) {
            const u32 kbase = bi * BLK;
            const u64 boff = (u64)bi * BLKB;
            const u8 * p0 = a0 + boff, * p1 = a1 + boff, * p2 = a2 + boff, * p3 = a3 + boff;
            #pragma clang loop unroll(disable)
            for (u32 e = 0u; e < BLK; e += 32u) {
                const u32 j = e + lane;
                const u32 kk = kbase + j;
                if (kk < k) {
                    const float bv = bf[kk];
                    acc0 += flash_dq_type_(qtype, p0, j) * bv;
                    if (has1) acc1 += flash_dq_type_(qtype, p1, j) * bv;
                    if (has2) acc2 += flash_dq_type_(qtype, p2, j) * bv;
                    if (has3) acc3 += flash_dq_type_(qtype, p3, j) * bv;
                }
            }
        }
        float ps0 = pr, ps1 = pr, ps2 = pr, ps3 = pr;
        if (scale_as && sa_mode != 0u) {
            if (sa_mode <= 2u) {
                float sv = moe_load_sa_(scale_as, sa_mode, (u32)expert, r0, sa_nb0, sa_nb1);
                ps0 = pr * sv; ps1 = ps0; ps2 = ps0; ps3 = ps0;
            } else {
                ps0 = pr * moe_load_sa_(scale_as, 3u, (u32)expert, r0 + 0u, sa_nb0, sa_nb1);
                if (has1) ps1 = pr * moe_load_sa_(scale_as, 3u, (u32)expert, r0 + 1u, sa_nb0, sa_nb1);
                if (has2) ps2 = pr * moe_load_sa_(scale_as, 3u, (u32)expert, r0 + 2u, sa_nb0, sa_nb1);
                if (has3) ps3 = pr * moe_load_sa_(scale_as, 3u, (u32)expert, r0 + 3u, sa_nb0, sa_nb1);
            }
        }
        tot0 += ps0 * acc0; tot1 += ps1 * acc1; tot2 += ps2 * acc2; tot3 += ps3 * acc3;
        if (bd && lane == 0u) {
            moe_cptr_t bdp = bd + (u64)(u32)expert * bd_nb1;
            tot0 += pr * (*(moe_cf32p_t)(bdp + (u64)(r0 + 0u) * 4u));
            if (has1) tot1 += pr * (*(moe_cf32p_t)(bdp + (u64)(r0 + 1u) * 4u));
            if (has2) tot2 += pr * (*(moe_cf32p_t)(bdp + (u64)(r0 + 2u) * 4u));
            if (has3) tot3 += pr * (*(moe_cf32p_t)(bdp + (u64)(r0 + 3u) * 4u));
        }
    }
    float s0, s1, s2, s3;
    moe_warp_sum4_dpp_(&s0, &s1, &s2, &s3, tot0, tot1, tot2, tot3);
    if (lane == 0u) {
        const u64 s_off = probs ? 0ULL : ((u64)sl_lo * bd_nb1);
        *(moe_f32p_t)(c + s_off + (u64)(r0 + 0u) * c_nb0) = s0;
        if (has1) *(moe_f32p_t)(c + s_off + (u64)(r0 + 1u) * c_nb0) = s1;
        if (has2) *(moe_f32p_t)(c + s_off + (u64)(r0 + 2u) * c_nb0) = s2;
        if (has3) *(moe_f32p_t)(c + s_off + (u64)(r0 + 3u) * c_nb0) = s3;
    }
"""
    out.append(emit_kernel("k_moe_down_wsum_m1_rare",
                           ["const u8 * as"] + dn_m1_params[1:] + ["u32 kfd_slc", "u32 qtype"],
                           rare_dn_m1_body, occ_64))

    # =========================================================================
    # SECTION 2: SMALL-BATCH M=2..8 EXPERT-DEDUPLICATED KERNELS (0 SGPR SPILLS, LOW VGPRs!)
    # =========================================================================
    def _moe_dlc_grp(arm_fn, ind="            "):
        return (
            f"{ind}if (__builtin_expect(use_dlc, 1)) {{\n"
            f"{arm_fn('moe_ld_dec_slc')}\n"
            f"{ind}}} else {{\n"
            f"{arm_fn('moe_ld_c')}\n"
            f"{ind}}}"
        )

    def _q40_m1_soa_inner(rsrc_list):
        """SoA-aware M=1 / cnt==1 q4_0 inner loop for Section 2B/2C (4 logical rows, single K-loop)."""
        def _ld_call(fn, kind, rn, vo, ro):
            return f"{fn}_so_{kind}_({rn}, {vo}, {ro})" if ro else f"{fn}_{kind}_({rn}, {vo})"
        def _arm(fn):
            hs = [f"d{r}_c = {_ld_call(fn, 'b16', rn, 'o_d', dro)};" for r, (rn, dro, qro) in enumerate(rsrc_list)]
            qs = [f"q{r}_c = {_ld_call(fn, 'b64', rn, 'qo_c', qro)};" for r, (rn, dro, qro) in enumerate(rsrc_list)]
            return "                " + " ".join(hs) + "\n                " + " ".join(qs)
        lds = (
            "            u16 d0_c, d1_c, d2_c, d3_c; u32x2 q0_c, q1_c, q2_c, q3_c;\n"
            "            u32 qo_c = o_d + q_delta;\n"
            + _moe_dlc_grp(_arm, "            ")
        )
        return f"""
        const u32 nblocks = k >> 5, bi_l = lane >> 1, half = lane & 1u, sub = bi_l & 1u;
        u32 o_d = is_soa ? ((bi_l >> 1) * 144u + 128u + sub * 2u) : (bi_l * 18u);
        const u32 q_delta = (is_soa ? ((bi_l >> 1) * 144u + sub * 16u + half * 8u) : (bi_l * 18u + 2u + half * 8u)) - o_d;
        const u32 step_o = uni_u32_(is_soa ? 1152u : 288u);
        #pragma clang loop unroll(disable)
        for (u32 b_c = bi_l; b_c < nblocks; b_c += 16u) {{
            moe_cf32p_t bp_ = bf + b_c * 32u + half * 8u;
            f32x4 bl0_ = *(moe_cf32x4p_t)(bp_ + 0u),  bl1_ = *(moe_cf32x4p_t)(bp_ + 4u);
            f32x4 bh0_ = *(moe_cf32x4p_t)(bp_ + 16u), bh1_ = *(moe_cf32x4p_t)(bp_ + 20u);
{lds}
            __builtin_amdgcn_sched_barrier(0);
            float bsum_ = 8.0f * (((bl0_[0]+bl0_[1])+(bl0_[2]+bl0_[3])) + ((bl1_[0]+bl1_[1])+(bl1_[2]+bl1_[3]))
                                + ((bh0_[0]+bh0_[1])+(bh0_[2]+bh0_[3])) + ((bh1_[0]+bh1_[1])+(bh1_[2]+bh1_[3])));
            #define MOE_ONE_(ACC_, D_, Q_) do {{ \\
                float p_ = dot4_u8_f32x4_((Q_)[0] & 0x0f0f0f0fu, bl0_) + dot4_u8_f32x4_(((Q_)[0] >> 4) & 0x0f0f0f0fu, bh0_) \\
                         + dot4_u8_f32x4_((Q_)[1] & 0x0f0f0f0fu, bl1_) + dot4_u8_f32x4_(((Q_)[1] >> 4) & 0x0f0f0f0fu, bh1_); \\
                (ACC_) += fp16_to_f32(D_) * (p_ - bsum_); \\
            }} while (0)
            MOE_ONE_(acc0, d0_c, q0_c); MOE_ONE_(acc1, d1_c, q1_c);
            __builtin_amdgcn_sched_barrier(0);
            MOE_ONE_(acc2, d2_c, q2_c); MOE_ONE_(acc3, d3_c, q3_c);
            #undef MOE_ONE_
            o_d += step_o;
        }}"""

    def _blk32_m4_clean_loop(tname, ld, nrows, acc_fn, rsrc_list):
        """Dequant-ONCE f16x2 + v_dot2_f32_f16 + hardware soffset + grouped kfd_slc (<=115 VGPRs, 0 spills!)."""
        _, bby = BLK_INFO[tname]
        is_q40_soa = (tname == "q4_0")
        def _ld_call(fn, kind, rn, vo, ro):
            return f"{fn}_so_{kind}_({rn}, {vo}, {ro})" if ro else f"{fn}_{kind}_({rn}, {vo})"
        decls = []
        for r in range(nrows):
            if tname in ("q4_0", "iq4_nl"): decls.append(f"u16 d{r}_c;")
            elif tname == "q4_1": decls.append(f"u32 dm{r}_c;")
            elif tname == "q5_0": decls.append(f"u16 d{r}_c; u32 h{r}_c;")
            else: decls.append(f"u32x2 h{r}_c;")
        decls.append(" ".join(f"u32x2 q{r}_c;" for r in range(nrows)))
        vo_d_nm = "o_d" if is_q40_soa else "o_c"
        qo_expr = "o_d + q_delta" if is_q40_soa else "o_c + q_add"
        decl_str = "                " + " ".join(decls) + f"\n                u32 qo_c = {qo_expr};\n"
        def _arm(fn):
            hs = []
            qs = []
            for r, item in enumerate(rsrc_list):
                if len(item) == 3:
                    rn, dro, qro = item
                else:
                    rn, dro = item
                    qro = dro
                if tname in ("q4_0", "iq4_nl"): hs.append(f"d{r}_c = {_ld_call(fn, 'b16', rn, vo_d_nm, dro)};")
                elif tname == "q4_1": hs.append(f"dm{r}_c = {_ld_call(fn, 'b32', rn, vo_d_nm, dro)};")
                elif tname == "q5_0": hs.append(f"d{r}_c = {_ld_call(fn, 'b16', rn, vo_d_nm, dro)}; h{r}_c = {_ld_call(fn, 'b32', rn, f'{vo_d_nm} + 2u', dro)};")
                else: hs.append(f"h{r}_c = {_ld_call(fn, 'b64', rn, vo_d_nm, dro)};")
                qs.append(f"q{r}_c = {_ld_call(fn, 'b64', rn, 'qo_c', qro)};")
            return "                    " + " ".join(hs) + "\n                    " + " ".join(qs)
        lds = decl_str + _moe_dlc_grp(_arm, "                ")

        sc_lines = []
        for r in range(nrows):
            if tname in ("q4_0", "iq4_nl"):
                sc_lines.append(f"                float df{r}_ = fp16_to_f32(d{r}_c);")
            elif tname == "q4_1":
                sc_lines.append(f"                float df{r}_ = fp16_to_f32((u16)dm{r}_c), mf{r}_ = fp16_to_f32((u16)(dm{r}_c >> 16));")
            elif tname == "q5_0":
                sc_lines.append(f"                float df{r}_ = fp16_to_f32(d{r}_c); u32 hl{r}_ = h{r}_c >> qh_lo, hh{r}_ = h{r}_c >> qh_hi;")
            else:
                sc_lines.append(f"                float df{r}_ = fp16_to_f32((u16)h{r}_c[0]), mf{r}_ = fp16_to_f32((u16)(h{r}_c[0] >> 16)); u32 hl{r}_ = h{r}_c[1] >> qh_lo, hh{r}_ = h{r}_c[1] >> qh_hi;")
        pre_sc = "\n".join(sc_lines)

        nb_map = {"q4_0": "-1032.0f", "q4_1": "-1024.0f", "q5_0": "-1040.0f", "q5_1": "-1024.0f", "iq4_nl": "-1152.0f"}
        need_bsum = tname in ("q4_1", "q5_1")
        nb_val = nb_map[tname]

        def _u8_expr(r, ci):
            wi = ci >> 1
            is_hi = ci & 1
            q_ex = f"((q{r}_c[{wi}] >> 4) & 0x0f0f0f0fu)" if is_hi else f"(q{r}_c[{wi}] & 0x0f0f0f0fu)"
            if tname in ("q4_0", "q4_1"):
                return q_ex
            if tname in ("q5_0", "q5_1"):
                hvar = f"hh{r}_" if is_hi else f"hl{r}_"
                hsh = f"({hvar} >> 4)" if wi else hvar
                return f"({q_ex} | moe_q5_hb4_({hsh}))"
            return f"moe_iq4nl_u8x4_({q_ex})"

        ch_offs = (0, 16, 4, 20)
        def _chunk_body(ci, b_already_loaded=False):
            bo = ch_offs[ci]
            b_ld = "" if b_already_loaded else f"""                    f32x4 b0_ = *(moe_cf32x4p_t)(bp0 + kb + {bo}u), b1_ = *(moe_cf32x4p_t)(bp1 + kb + {bo}u);
                    f32x4 b2_ = *(moe_cf32x4p_t)(bp2 + kb + {bo}u), b3_ = *(moe_cf32x4p_t)(bp3 + kb + {bo}u);"""
            bs_add = """                    bsum0_ += (b0_[0]+b0_[1])+(b0_[2]+b0_[3]); bsum1_ += (b1_[0]+b1_[1])+(b1_[2]+b1_[3]);
                    bsum2_ += (b2_[0]+b2_[1])+(b2_[2]+b2_[3]); bsum3_ += (b3_[0]+b3_[1])+(b3_[2]+b3_[3]);""" if need_bsum else ""
            row_lines = []
            for r in range(nrows):
                a0, a1, a2, a3 = acc_fn(r)
                row_lines.append(
                    f"                    {{ u32 wa_, wb_; moe_u8x4_f16x2_({_u8_expr(r, ci)}, nb_, &wa_, &wb_); "
                    f"float s0_=0.0f, s1_=0.0f, s2_=0.0f, s3_=0.0f; "
                    f"s0_=moe_dot2_(wa_, b0a_, s0_); s0_=moe_dot2_(wb_, b0b_, s0_); "
                    f"s1_=moe_dot2_(wa_, b1a_, s1_); s1_=moe_dot2_(wb_, b1b_, s1_); "
                    f"s2_=moe_dot2_(wa_, b2a_, s2_); s2_=moe_dot2_(wb_, b2b_, s2_); "
                    f"s3_=moe_dot2_(wa_, b3a_, s3_); s3_=moe_dot2_(wb_, b3b_, s3_); "
                    f"{a0} += df{r}_ * s0_; {a1} += df{r}_ * s1_; {a2} += df{r}_ * s2_; {a3} += df{r}_ * s3_; }}"
                )
                if nrows == 4 and r == 1:
                    row_lines.append("                    __builtin_amdgcn_sched_barrier(0);")
            rows_s = "\n".join(row_lines)
            return f"""                {{
{b_ld}
{bs_add}
                    u32 b0a_ = moe_pk_f16_(b0_[0], b0_[1]), b0b_ = moe_pk_f16_(b0_[2], b0_[3]);
                    u32 b1a_ = moe_pk_f16_(b1_[0], b1_[1]), b1b_ = moe_pk_f16_(b1_[2], b1_[3]);
                    u32 b2a_ = moe_pk_f16_(b2_[0], b2_[1]), b2b_ = moe_pk_f16_(b2_[2], b2_[3]);
                    u32 b3a_ = moe_pk_f16_(b3_[0], b3_[1]), b3b_ = moe_pk_f16_(b3_[2], b3_[3]);
{rows_s}
                    __builtin_amdgcn_sched_barrier(0);
                }}"""

        bs_decl = "                float bsum0_ = 0.0f, bsum1_ = 0.0f, bsum2_ = 0.0f, bsum3_ = 0.0f;\n" if need_bsum else ""
        bs_fold = ("\n".join(
            f"                {acc_fn(r)[0]} += mf{r}_ * bsum0_; {acc_fn(r)[1]} += mf{r}_ * bsum1_; {acc_fn(r)[2]} += mf{r}_ * bsum2_; {acc_fn(r)[3]} += mf{r}_ * bsum3_;"
            for r in range(nrows)
        ) + "\n") if need_bsum else ""
        qh_d = "            const u32 qh_lo = half * 8u, qh_hi = 16u + half * 8u;\n" if tname in ("q5_0", "q5_1") else ""
        if is_q40_soa:
            loop_init = """            const u32 bi_l = lane >> 1, half = lane & 1u, sub = bi_l & 1u;
            u32 o_d = is_soa ? ((bi_l >> 1) * 144u + 128u + sub * 2u) : (bi_l * 18u);
            const u32 q_delta = (is_soa ? ((bi_l >> 1) * 144u + sub * 16u + half * 8u) : (bi_l * 18u + 2u + half * 8u)) - o_d;
            const u32 step_o = uni_u32_(is_soa ? 1152u : 288u);"""
            loop_oc = ""
            loop_adv = "                o_d += step_o;\n"
        else:
            loop_init = f"            const u32 bi_l = lane >> 1, half = lane & 1u, q_add = {q_base_map[tname]}u + half * 8u;"
            loop_oc = f"                u32 o_c = b_c * {bby}u;\n"
            loop_adv = ""
        return f"""{loop_init}
            const f16x2 nb_ = {{(f16){nb_val}, (f16){nb_val}}};
{qh_d}            #pragma clang loop unroll(disable)
            for (u32 b_c = bi_l; b_c < nblocks; b_c += 16u) {{
{loop_oc}                u32 kb  = b_c * 32u + half * 8u;
                // Issue chunk 0 B BEFORE DRAM A loads (zero vmcnt(0) B-after-A stall!)
                f32x4 b0_ = *(moe_cf32x4p_t)(bp0 + kb), b1_ = *(moe_cf32x4p_t)(bp1 + kb);
                f32x4 b2_ = *(moe_cf32x4p_t)(bp2 + kb), b3_ = *(moe_cf32x4p_t)(bp3 + kb);
{lds}
                __builtin_amdgcn_sched_barrier(0);
{pre_sc}
{bs_decl}{_chunk_body(0, True)}
{_chunk_body(1, False)}
{_chunk_body(2, False)}
{_chunk_body(3, False)}
{bs_fold}{loop_adv}            }}"""

    def _sb256_deq16_f32x4(tname, ld, rsrc_e, off_e, roff_e="", rl_e="", voffs=None):
        if tname == "iq1_m":
            return f"""                u32x2 scw_ = {ld}_b64_({rsrc_e}, {off_e} + 48u);
                u16 qs_ = {ld}_b16_({rsrc_e}, {off_e} + g16 * 2u);
                u8 qh_  = {ld}_b8_({rsrc_e}, {off_e} + 32u + g16);
                u16 sc0_=(u16)scw_[0], sc1_=(u16)(scw_[0]>>16), sc2_=(u16)scw_[1], sc3_=(u16)(scw_[1]>>16);
                u16 sf_ = (u16)((sc0_>>12) | ((sc1_>>8)&0x00f0u) | ((sc2_>>4)&0x0f00u) | (sc3_&0xf000u));
                u32 sc_u_ = (scw_[ib >> 2] >> (((ib >> 1) & 1u) * 16u)) & 0xffffu;
                float dl_ = fp16_to_f32(sf_) * (float)(2u * ((sc_u_ >> (6u * (ib & 1u) + 3u * half)) & 7u) + 1u);
                u32 g0_ = moe_iq1s_grid_u32[((u32)qs_ & 0xffu) | (((u32)qh_ << 8) & 0x700u)];
                u32 g1_ = moe_iq1s_grid_u32[((u32)qs_ >> 8)    | (((u32)qh_ << 4) & 0x700u)];
                float m0_ = dl_ * ((qh_ & 0x08u) ? -1.125f : -0.875f);
                float m1_ = dl_ * ((qh_ & 0x80u) ? -1.125f : -0.875f);
                __builtin_amdgcn_sched_barrier(0);
                f32x4 w0_ = moe_u8x4_fma_f32x4_(g0_ & 0x03030303u, dl_, m0_);
                f32x4 w1_ = moe_u8x4_fma_f32x4_((g0_ >> 4) & 0x03030303u, dl_, m0_);
                f32x4 w2_ = moe_u8x4_fma_f32x4_(g1_ & 0x03030303u, dl_, m1_);
                f32x4 w3_ = moe_u8x4_fma_f32x4_((g1_ >> 4) & 0x03030303u, dl_, m1_);"""
        if tname == "iq1_s":
            return f"""                u16 d_ = {ld}_b16_({rsrc_e}, {off_e});
                u16 qs_ = {ld}_b16_({rsrc_e}, {off_e} + 2u + g16 * 2u);
                u16 qh_ = {ld}_b16_({rsrc_e}, {off_e} + 34u + ib * 2u);
                float dl_ = fp16_to_f32(d_) * (float)(2u * (((u32)qh_ >> 12) & 7u) + 1u);
                float m0_ = dl_ * ((qh_ & 0x8000u) ? -1.125f : -0.875f);
                u32 qh_sh_ = half * 6u;
                u32 g0_ = moe_iq1s_grid_u32[((u32)qs_ & 0xffu) | ((((u32)qh_ >> qh_sh_) & 7u) << 8)];
                u32 g1_ = moe_iq1s_grid_u32[((u32)qs_ >> 8)    | ((((u32)qh_ >> (qh_sh_ + 3u)) & 7u) << 8)];
                f32x4 w0_ = moe_u8x4_fma_f32x4_(g0_ & 0x03030303u, dl_, m0_);
                f32x4 w1_ = moe_u8x4_fma_f32x4_((g0_ >> 4) & 0x03030303u, dl_, m0_);
                f32x4 w2_ = moe_u8x4_fma_f32x4_(g1_ & 0x03030303u, dl_, m0_);
                f32x4 w3_ = moe_u8x4_fma_f32x4_((g1_ >> 4) & 0x03030303u, dl_, m0_);"""
        if tname == "iq2_xxs":
            return f"""                u16 d_ = {ld}_b16_({rsrc_e}, {off_e});
                u16 qs_ = {ld}_b16_({rsrc_e}, {off_e} + 2u + ib * 8u + half * 2u);
                u32 ax_ = {ld}_b32_({rsrc_e}, {off_e} + 6u + ib * 8u);
                float db_ = fp16_to_f32(d_) * (0.5f + (float)(ax_ >> 28)) * 0.25f;
                u32 g0_ = moe_iq2xxs_grid_u32[(u32)qs_ & 0xffu], g1_ = moe_iq2xxs_grid_u32[(u32)qs_ >> 8];
                u32 s_sh_ = half * 14u;
                u32 s0_ = moe_ksigns7_((ax_ >> s_sh_) & 127u), s1_ = moe_ksigns7_((ax_ >> (s_sh_ + 7u)) & 127u);
                f32x4 w0_ = moe_u8x4_sgn_f32x4_(moe_iq2_u8x4_(g0_ & 0x03030303u), s0_, db_);
                f32x4 w1_ = moe_u8x4_sgn_f32x4_(moe_iq2_u8x4_((g0_ >> 4) & 0x03030303u), s0_ >> 4, db_);
                f32x4 w2_ = moe_u8x4_sgn_f32x4_(moe_iq2_u8x4_(g1_ & 0x03030303u), s1_, db_);
                f32x4 w3_ = moe_u8x4_sgn_f32x4_(moe_iq2_u8x4_((g1_ >> 4) & 0x03030303u), s1_ >> 4, db_);"""
        if tname == "iq2_xs":
            return f"""                u16 d_ = {ld}_b16_({rsrc_e}, {off_e});
                u32 qs_ = {ld}_b32_({rsrc_e}, {off_e} + 2u + g16 * 4u);
                u8 sc_ = {ld}_b8_({rsrc_e}, {off_e} + 66u + ib);
                float db_ = fp16_to_f32(d_) * (0.5f + (float)(half ? ((u32)sc_ >> 4) : ((u32)sc_ & 15u))) * 0.25f;
                u32 q0_ = qs_ & 0xffffu, q1_ = qs_ >> 16;
                u32 g0_ = moe_iq2xs_grid_u32[q0_ & 511u], g1_ = moe_iq2xs_grid_u32[q1_ & 511u];
                u32 s0_ = moe_ksigns7_((q0_ >> 9) & 127u), s1_ = moe_ksigns7_((q1_ >> 9) & 127u);
                f32x4 w0_ = moe_u8x4_sgn_f32x4_(moe_iq2_u8x4_(g0_ & 0x03030303u), s0_, db_);
                f32x4 w1_ = moe_u8x4_sgn_f32x4_(moe_iq2_u8x4_((g0_ >> 4) & 0x03030303u), s0_ >> 4, db_);
                f32x4 w2_ = moe_u8x4_sgn_f32x4_(moe_iq2_u8x4_(g1_ & 0x03030303u), s1_, db_);
                f32x4 w3_ = moe_u8x4_sgn_f32x4_(moe_iq2_u8x4_((g1_ >> 4) & 0x03030303u), s1_ >> 4, db_);"""
        if tname == "iq2_s":
            return f"""                u16 d_ = {ld}_b16_({rsrc_e}, {off_e});
                u16 ql_ = {ld}_b16_({rsrc_e}, {off_e} + 2u + g16 * 2u);
                u16 sg_ = {ld}_b16_({rsrc_e}, {off_e} + 34u + g16 * 2u);
                u8 qh_ = {ld}_b8_({rsrc_e}, {off_e} + 66u + ib), sc_ = {ld}_b8_({rsrc_e}, {off_e} + 74u + ib);
                float db_ = fp16_to_f32(d_) * (0.5f + (float)(half ? ((u32)sc_ >> 4) : ((u32)sc_ & 15u))) * 0.25f;
                u32 qhh_ = (u32)qh_ >> (half * 4u);
                u32 g0_ = moe_iq2s_grid_u32[((u32)ql_ & 0xffu) | ((qhh_ << 8) & 0x300u)];
                u32 g1_ = moe_iq2s_grid_u32[((u32)ql_ >> 8)    | ((qhh_ << 6) & 0x300u)];
                u32 s0_ = (u32)sg_ & 0xffu, s1_ = (u32)sg_ >> 8;
                f32x4 w0_ = moe_u8x4_sgn_f32x4_(moe_iq2_u8x4_(g0_ & 0x03030303u), s0_, db_);
                f32x4 w1_ = moe_u8x4_sgn_f32x4_(moe_iq2_u8x4_((g0_ >> 4) & 0x03030303u), s0_ >> 4, db_);
                f32x4 w2_ = moe_u8x4_sgn_f32x4_(moe_iq2_u8x4_(g1_ & 0x03030303u), s1_, db_);
                f32x4 w3_ = moe_u8x4_sgn_f32x4_(moe_iq2_u8x4_((g1_ >> 4) & 0x03030303u), s1_ >> 4, db_);"""
        if tname == "iq3_xxs":
            return f"""                u16 d_ = {ld}_b16_({rsrc_e}, {off_e});
                u32 qs_ = {ld}_b32_({rsrc_e}, {off_e} + 2u + g16 * 4u);
                u32 ss_ = {ld}_b32_({rsrc_e}, {off_e} + 66u + ib * 4u);
                float db_ = fp16_to_f32(d_) * (0.5f + (float)(ss_ >> 28)) * 0.5f;
                u32 g0_ = iq3xxs_grid[qs_ & 0xffu], g1_ = iq3xxs_grid[(qs_ >> 8) & 0xffu];
                u32 g2_ = iq3xxs_grid[(qs_ >> 16) & 0xffu], g3_ = iq3xxs_grid[qs_ >> 24];
                u32 s_sh_ = half * 14u;
                u32 s0_ = moe_ksigns7_((ss_ >> s_sh_) & 127u), s1_ = moe_ksigns7_((ss_ >> (s_sh_ + 7u)) & 127u);
                f32x4 w0_ = moe_u8x4_sgn_f32x4_(g0_, s0_, db_);
                f32x4 w1_ = moe_u8x4_sgn_f32x4_(g1_, s0_ >> 4, db_);
                f32x4 w2_ = moe_u8x4_sgn_f32x4_(g2_, s1_, db_);
                f32x4 w3_ = moe_u8x4_sgn_f32x4_(g3_, s1_ >> 4, db_);"""
        if tname == "iq3_s":
            return f"""                u16 d_ = {ld}_b16_({rsrc_e}, {off_e});
                u32 qs_ = {ld}_b32_({rsrc_e}, {off_e} + 2u + g16 * 4u);
                u8 qh_ = {ld}_b8_({rsrc_e}, {off_e} + 66u + ib);
                u16 sg_ = {ld}_b16_({rsrc_e}, {off_e} + 74u + g16 * 2u);
                u8 sc_ = {ld}_b8_({rsrc_e}, {off_e} + 106u + (ib >> 1));
                float db_ = fp16_to_f32(d_) * (1.0f + 2.0f * (float)((ib & 1u) ? ((u32)sc_ >> 4) : ((u32)sc_ & 15u)));
                u32 qh4_ = (u32)qh_ >> (half * 4u);
                u32 g0_ = iq3s_grid[(qs_ & 0xffu)         | ((qh4_ & 1u) << 8)];
                u32 g1_ = iq3s_grid[((qs_ >> 8) & 0xffu)  | (((qh4_ >> 1) & 1u) << 8)];
                u32 g2_ = iq3s_grid[((qs_ >> 16) & 0xffu) | (((qh4_ >> 2) & 1u) << 8)];
                u32 g3_ = iq3s_grid[(qs_ >> 24)           | (((qh4_ >> 3) & 1u) << 8)];
                u32 s0_ = (u32)sg_ & 0xffu, s1_ = (u32)sg_ >> 8;
                f32x4 w0_ = moe_u8x4_sgn_f32x4_(g0_, s0_, db_);
                f32x4 w1_ = moe_u8x4_sgn_f32x4_(g1_, s0_ >> 4, db_);
                f32x4 w2_ = moe_u8x4_sgn_f32x4_(g2_, s1_, db_);
                f32x4 w3_ = moe_u8x4_sgn_f32x4_(g3_, s1_ >> 4, db_);"""
        if tname == "iq4_xs":
            return f"""                u32x2 h_ = {ld}_b64_({rsrc_e}, {off_e});
                u32x2 q_ = {ld}_b64_({rsrc_e}, {off_e} + 8u + ib * 16u + half * 8u);
                i32 ls_ = (i32)(((h_[1] >> (4u * ib)) & 15u) | (((h_[0] >> (16u + 2u * ib)) & 3u) << 4)) - 32;
                float dl_ = fp16_to_f32((u16)h_[0]) * (float)ls_, m_ = -128.0f * dl_;
                f32x4 w0_ = moe_u8x4_fma_f32x4_(moe_iq4nl_u8x4_(q_[0] & 0x0f0f0f0fu), dl_, m_);
                f32x4 w1_ = moe_u8x4_fma_f32x4_(moe_iq4nl_u8x4_(q_[1] & 0x0f0f0f0fu), dl_, m_);
                f32x4 w2_ = moe_u8x4_fma_f32x4_(moe_iq4nl_u8x4_((q_[0] >> 4) & 0x0f0f0f0fu), dl_, m_);
                f32x4 w3_ = moe_u8x4_fma_f32x4_(moe_iq4nl_u8x4_((q_[1] >> 4) & 0x0f0f0f0fu), dl_, m_);"""
        if tname == "q2_k":
            return f"""                u32 dm_ = {ld}_b32_({rsrc_e}, {off_e} + 80u);
                u8 sc_  = {ld}_b8_({rsrc_e}, {off_e} + g16);
                u32x4 q_ = {ld}_b128_({rsrc_e}, {off_e} + 16u + (g16 >> 3) * 32u + half * 16u);
                u32 q_sh_ = 2u * ((g16 >> 1) & 3u);
                float dl_ = fp16_to_f32((u16)dm_) * (float)((u32)sc_ & 15u);
                float ml_ = -fp16_to_f32((u16)(dm_ >> 16)) * (float)((u32)sc_ >> 4);
                f32x4 w0_ = moe_u8x4_fma_f32x4_((q_[0] >> q_sh_) & 0x03030303u, dl_, ml_);
                f32x4 w1_ = moe_u8x4_fma_f32x4_((q_[1] >> q_sh_) & 0x03030303u, dl_, ml_);
                f32x4 w2_ = moe_u8x4_fma_f32x4_((q_[2] >> q_sh_) & 0x03030303u, dl_, ml_);
                f32x4 w3_ = moe_u8x4_fma_f32x4_((q_[3] >> q_sh_) & 0x03030303u, dl_, ml_);"""
        if tname == "q3_k":
            return f"""                u16 d_ = {ld}_b16_({rsrc_e}, {off_e} + 108u);
                u8 slo_ = {ld}_b8_({rsrc_e}, {off_e} + 96u + (g16 & 7u));
                u8 shi_ = {ld}_b8_({rsrc_e}, {off_e} + 104u + (g16 & 3u));
                u32x4 hm_ = {ld}_b128_({rsrc_e}, {off_e} + half * 16u);
                u32x4 q_  = {ld}_b128_({rsrc_e}, {off_e} + 32u + (g16 >> 3) * 32u + half * 16u);
                u32 sc_lo4_ = (g16 < 8u) ? ((u32)slo_ & 15u) : ((u32)slo_ >> 4);
                i32 sc_ = (i32)(sc_lo4_ | ((((u32)shi_ >> (2u * (g16 >> 2))) & 3u) << 4)) - 32;
                float dl_ = fp16_to_f32(d_) * (float)sc_, m_ = -4.0f * dl_;
                u32 q_sh_ = 2u * ((g16 >> 1) & 3u), hb_sh_ = g16 >> 1;
                f32x4 w0_ = moe_u8x4_fma_f32x4_(((q_[0] >> q_sh_) & 0x03030303u) | (((hm_[0] >> hb_sh_) & 0x01010101u) << 2), dl_, m_);
                f32x4 w1_ = moe_u8x4_fma_f32x4_(((q_[1] >> q_sh_) & 0x03030303u) | (((hm_[1] >> hb_sh_) & 0x01010101u) << 2), dl_, m_);
                f32x4 w2_ = moe_u8x4_fma_f32x4_(((q_[2] >> q_sh_) & 0x03030303u) | (((hm_[2] >> hb_sh_) & 0x01010101u) << 2), dl_, m_);
                f32x4 w3_ = moe_u8x4_fma_f32x4_(((q_[3] >> q_sh_) & 0x03030303u) | (((hm_[3] >> hb_sh_) & 0x01010101u) << 2), dl_, m_);"""
        if tname == "q5_k":
            if voffs is not None:
                vh_e, vhm_e, vq_e = voffs
                ld_q5 = (
                    f"                if (__builtin_expect((kfd_slc & 1u) != 0u, 1)) {{\n"
                    f"                    h_  = moe_ld_dec_slc_b128_({rsrc_e}, {vh_e});\n"
                    f"                    hm_ = moe_ld_dec_slc_b64_({rsrc_e}, {vhm_e});\n"
                    f"                    q_  = moe_ld_dec_slc_b64_({rsrc_e}, {vq_e});\n"
                    f"                }} else {{\n"
                    f"                    h_  = moe_ld_c_b128_({rsrc_e}, {vh_e});\n"
                    f"                    hm_ = moe_ld_c_b64_({rsrc_e}, {vhm_e});\n"
                    f"                    q_  = moe_ld_c_b64_({rsrc_e}, {vq_e});\n"
                    f"                }}"
                )
                q5_pre = "                u32x4 h_; u32x2 hm_, q_;"
                q5_sc = """                u32 sc0_, sc1_, m0_, m1_;
                moe_unpack_q45_scales_(h_[1], h_[2], h_[3], chunk, sc_sh, &sc0_, &sc1_, &m0_, &m1_);
                { u32 is_soa_v_ = kfd_slc & 2u; __asm__("" : "+v"(is_soa_v_));
                  u32 soa_sh_ = (0u - (chunk << 3)) & 31u;
                  u32 hi_ = (chunk >= 2u) ? h_[3] : h_[2];
                  u32 lo_ = (chunk < 2u) ? h_[1] : ((chunk == 2u) ? h_[2] : h_[3]);
                  u32 pk_ = __builtin_amdgcn_alignbit(hi_, lo_, soa_sh_);
                  sc0_ = is_soa_v_ ? (pk_ & 63u) : sc0_;
                  m0_  = is_soa_v_ ? ((pk_ >> 6u) & 63u) : m0_;
                  sc1_ = is_soa_v_ ? ((pk_ >> 12u) & 63u) : sc1_;
                  m1_  = is_soa_v_ ? ((pk_ >> 18u) & 63u) : m1_; }"""
            else:
                ld_q5 = _moe_dlc_grp(lambda fn: (
                    f"                    h_  = {fn}_so_b128_({rsrc_e}, {off_e}, sh_);\n"
                    f"                    hm_ = {fn}_so_b64_({rsrc_e}, {off_e} + pos, shm_);\n"
                    f"                    q_  = {fn}_so_b64_({rsrc_e}, {off_e} + chunk * 32u + pos, sq_);"
                ), "                ")
                q5_pre = f"""                u32 sh_  = uni_u32_(is_soa ? (640u + ({rl_e}) * 16u) : ({roff_e}));
                u32 shm_ = uni_u32_(is_soa ? (512u + ({rl_e}) * 32u) : (({roff_e}) + 16u));
                u32 sq_  = uni_u32_(is_soa ? (({rl_e}) * 128u)       : (({roff_e}) + 48u));
                u32x4 h_; u32x2 hm_, q_;"""
                q5_sc = """                u32 sc0_, sc1_, m0_, m1_;
                if (is_soa) {
                    u32 soa_sh_ = (0u - (chunk << 3)) & 31u;
                    u32 hi_ = (chunk >= 2u) ? h_[3] : h_[2];
                    u32 lo_ = (chunk < 2u) ? h_[1] : ((chunk == 2u) ? h_[2] : h_[3]);
                    u32 pk_ = __builtin_amdgcn_alignbit(hi_, lo_, soa_sh_);
                    sc0_ = pk_ & 63u; m0_ = (pk_ >> 6u) & 63u; sc1_ = (pk_ >> 12u) & 63u; m1_ = (pk_ >> 18u) & 63u;
                } else {
                    moe_unpack_q45_scales_(h_[1], h_[2], h_[3], chunk, sc_sh, &sc0_, &sc1_, &m0_, &m1_);
                }"""
            return f"""{q5_pre}
{ld_q5}
{q5_sc}
                float d_ = fp16_to_f32((u16)h_[0]), dm_ = fp16_to_f32((u16)(h_[0] >> 16));
                float dl0_ = d_ * (float)sc0_, ml0_ = -dm_ * (float)m0_;
                float dl1_ = d_ * (float)sc1_, ml1_ = -dm_ * (float)m1_;
                u32 hb_lo_ = 2u * chunk, hb_hi_ = 2u * chunk + 1u;
                f32x4 w0_ = moe_u8x4_fma_f32x4_((q_[0] & 0x0f0f0f0fu) | (((hm_[0] >> hb_lo_) & 0x01010101u) << 4), dl0_, ml0_);
                f32x4 w1_ = moe_u8x4_fma_f32x4_((q_[1] & 0x0f0f0f0fu) | (((hm_[1] >> hb_lo_) & 0x01010101u) << 4), dl0_, ml0_);
                f32x4 w2_ = moe_u8x4_fma_f32x4_(((q_[0] >> 4) & 0x0f0f0f0fu) | (((hm_[0] >> hb_hi_) & 0x01010101u) << 4), dl1_, ml1_);
                f32x4 w3_ = moe_u8x4_fma_f32x4_(((q_[1] >> 4) & 0x0f0f0f0fu) | (((hm_[1] >> hb_hi_) & 0x01010101u) << 4), dl1_, ml1_);"""
        if voffs is not None:
            vd_e, vsl_e, vql_e, vqh_e = voffs
            ld_q6 = (
                f"                if (__builtin_expect((kfd_slc & 1u) != 0u, 1)) {{\n"
                f"                    d_  = moe_ld_dec_slc_b16_({rsrc_e}, {vd_e});\n"
                f"                    sl_ = (i8)moe_ld_dec_slc_b8_({rsrc_e}, {vsl_e});\n"
                f"                    sh_ = (i8)moe_ld_dec_slc_b8_({rsrc_e}, {vsl_e} + 4u);\n"
                f"                    ql_ = moe_ld_dec_slc_b64_({rsrc_e}, {vql_e});\n"
                f"                    qh_ = moe_ld_dec_slc_b64_({rsrc_e}, {vqh_e});\n"
                f"                }} else {{\n"
                f"                    d_  = moe_ld_c_b16_({rsrc_e}, {vd_e});\n"
                f"                    sl_ = (i8)moe_ld_c_b8_({rsrc_e}, {vsl_e});\n"
                f"                    sh_ = (i8)moe_ld_c_b8_({rsrc_e}, {vsl_e} + 4u);\n"
                f"                    ql_ = moe_ld_c_b64_({rsrc_e}, {vql_e});\n"
                f"                    qh_ = moe_ld_c_b64_({rsrc_e}, {vqh_e});\n"
                f"                }}"
            )
            q6_pre = "                u16 d_; i8 sl_, sh_; u32x2 ql_, qh_;"
        else:
            ld_q6 = _moe_dlc_grp(lambda fn: (
                f"                    d_  = {fn}_so_b16_({rsrc_e}, {off_e}, sd_);\n"
                f"                    sl_ = (i8){fn}_so_b8_({rsrc_e}, {off_e} + h * 8u + seg_lo * 2u + (l0 >> 4), ss_);\n"
                f"                    sh_ = (i8){fn}_so_b8_({rsrc_e}, {off_e} + h * 8u + seg_hi * 2u + (l0 >> 4), ss_);\n"
                f"                    ql_ = {fn}_so_b64_({rsrc_e}, {off_e} + h * 64u + p * 32u + l0, sql_);\n"
                f"                    qh_ = {fn}_so_b64_({rsrc_e}, {off_e} + h * 32u + l0, sqh_);"
            ), "                ")
            q6_pre = f"""                u32 sd_  = uni_u32_(is_soa ? (832u + ({rl_e}) * 2u)  : (({roff_e}) + 208u));
                u32 ss_  = uni_u32_(is_soa ? (768u + ({rl_e}) * 16u) : (({roff_e}) + 192u));
                u32 sql_ = uni_u32_(is_soa ? (({rl_e}) * 128u)       : ({roff_e}));
                u32 sqh_ = uni_u32_(is_soa ? (512u + ({rl_e}) * 64u) : (({roff_e}) + 128u));
                u16 d_; i8 sl_, sh_; u32x2 ql_, qh_;"""
        return f"""{q6_pre}
{ld_q6}
                float df_ = fp16_to_f32(d_);
                float dl0_ = df_ * (float)sl_, ml0_ = -32.0f * dl0_;
                float dl1_ = df_ * (float)sh_, ml1_ = -32.0f * dl1_;
                u32 qh_sh_lo_ = 2u * seg_lo, qh_sh_hi_ = 2u * seg_hi;
                f32x4 w0_ = moe_u8x4_fma_f32x4_((ql_[0] & 0x0f0f0f0fu) | (((qh_[0] >> qh_sh_lo_) & 0x03030303u) << 4), dl0_, ml0_);
                f32x4 w1_ = moe_u8x4_fma_f32x4_((ql_[1] & 0x0f0f0f0fu) | (((qh_[1] >> qh_sh_lo_) & 0x03030303u) << 4), dl0_, ml0_);
                f32x4 w2_ = moe_u8x4_fma_f32x4_(((ql_[0] >> 4) & 0x0f0f0f0fu) | (((qh_[0] >> qh_sh_hi_) & 0x03030303u) << 4), dl1_, ml1_);
                f32x4 w3_ = moe_u8x4_fma_f32x4_(((ql_[1] >> 4) & 0x0f0f0f0fu) | (((qh_[1] >> qh_sh_hi_) & 0x03030303u) << 4), dl1_, ml1_);"""

    def _sb256_b_info(tname):
        if tname == "iq4_xs":
            return "        const u32 ib = g16 >> 1, half = g16 & 1u;\n        const u32 b_off = ib * 32u + half * 8u;\n", 16
        if tname == "q5_k":
            return "        const u32 chunk = g16 >> 2, pos = (g16 & 3u) * 8u, sc_sh = (chunk & 1u) * 16u;\n        const u32 b_off = chunk * 64u + pos;\n", 32
        if tname == "q6_k":
            return "        const u32 h = g16 >> 3, p = (g16 >> 2) & 1u, l0 = (g16 & 3u) * 8u;\n        const u32 seg_lo = p, seg_hi = p + 2u;\n        const u32 b_off = h * 128u + p * 32u + l0;\n", 64
        return "        const u32 ib = g16 >> 1, half = g16 & 1u;\n        const u32 b_off = g16 * 16u;\n", 8

    def _sb256_dot4_tokens(a0, a1, a2, a3, hi_off):
        return f"""                {{
                    u32 kb_ = i_c * 256u + b_off;
                    {a0} += moe_dot_f32x4_(w0_, *(moe_cf32x4p_t)(bp0 + kb_)) + moe_dot_f32x4_(w1_, *(moe_cf32x4p_t)(bp0 + kb_ + 4u))
                          + moe_dot_f32x4_(w2_, *(moe_cf32x4p_t)(bp0 + kb_ + {hi_off}u)) + moe_dot_f32x4_(w3_, *(moe_cf32x4p_t)(bp0 + kb_ + {hi_off + 4}u));
                    {a1} += moe_dot_f32x4_(w0_, *(moe_cf32x4p_t)(bp1 + kb_)) + moe_dot_f32x4_(w1_, *(moe_cf32x4p_t)(bp1 + kb_ + 4u))
                          + moe_dot_f32x4_(w2_, *(moe_cf32x4p_t)(bp1 + kb_ + {hi_off}u)) + moe_dot_f32x4_(w3_, *(moe_cf32x4p_t)(bp1 + kb_ + {hi_off + 4}u));
                    if (cnt > 2u) {{
                        {a2} += moe_dot_f32x4_(w0_, *(moe_cf32x4p_t)(bp2 + kb_)) + moe_dot_f32x4_(w1_, *(moe_cf32x4p_t)(bp2 + kb_ + 4u))
                              + moe_dot_f32x4_(w2_, *(moe_cf32x4p_t)(bp2 + kb_ + {hi_off}u)) + moe_dot_f32x4_(w3_, *(moe_cf32x4p_t)(bp2 + kb_ + {hi_off + 4}u));
                    }}
                    if (cnt > 3u) {{
                        {a3} += moe_dot_f32x4_(w0_, *(moe_cf32x4p_t)(bp3 + kb_)) + moe_dot_f32x4_(w1_, *(moe_cf32x4p_t)(bp3 + kb_ + 4u))
                              + moe_dot_f32x4_(w2_, *(moe_cf32x4p_t)(bp3 + kb_ + {hi_off}u)) + moe_dot_f32x4_(w3_, *(moe_cf32x4p_t)(bp3 + kb_ + {hi_off + 4}u));
                    }}
                }}"""

    # =========================================================================
    # 2A. SMALL-BATCH M=2..8 EXPERT-DEDUP STANDALONE MUL_MAT_ID (ALL 17 TYPES!)
    # =========================================================================
    m4_dedup_params = [
        "moe_cptr_t as", "moe_cptr_t b", "moe_ptr_t c", "moe_cu32p_t tasks_buf",
        "moe_cptr_t scale_as",
        "u32 n", "u32 k", "u32 b_ne1", "u32 sa_mode",
        "u64 a_nb1", "u64 a_nb2", "u64 b_nb1", "u64 b_nb2",
        "u64 c_nb0", "u64 c_nb1", "u64 c_nb2",
        "u64 sa_nb0", "u64 sa_nb1",
    ]
    # k_moe_m4_dedup_* (17 kernels) unified into k_moe_down_wsum_m4_* (probs == nullptr)

    # =========================================================================
    # 2B. SMALL-BATCH M=2..8 EXPERT-DEDUP FUSED MoE GATE + UP + (BIAS) + ALL-7 GLU
    #     Compact u32 strides + re-read tasks_buf at epilogue -> ZERO SGPR SPILLS!
    # =========================================================================
    glu_m4_params = [
        "moe_cptr_t ag", "moe_cptr_t au", "moe_cptr_t b", "moe_ptr_t c",
        "moe_cu32p_t tasks_buf", "moe_cptr_t bg", "moe_cptr_t bu",
        "u32 n", "u32 k", "u32 b_ne1", "u32 glu_op", "float alpha", "float limit",
        "u32 ag_nb1", "u64 ag_nb2", "u32 au_nb1", "u64 au_nb2",
        "u32 b_nb1", "u32 b_nb2", "u32 c_nb1", "u32 c_nb2",
        "u32 bg_nb1", "u32 bu_nb1",
    ]
    # k_moe_glu_m4_iq2_s kept for flagship lfm25 (IQ2_S Gate+Up MoE)
    for tname in ("iq2_s",):
        bsz, bby = BLK_INFO[tname]
        for csfx, ld in (("", "moe_ld_rt"),):
            if bsz == 32:
                glu_rsrcs_m4 = (
                    [("rg", "g_doff0", "g_qoff0"), ("rg", "g_doff1", "g_qoff1"), ("ru", "u_doff0", "u_qoff0"), ("ru", "u_doff1", "u_qoff1")]
                    if tname == "q4_0" else
                    [("rg", ""), ("rg", "g_roff1"), ("ru", ""), ("ru", "u_roff1")]
                )
                glu_multi_body = f"""        u32 p1_ = uni_u32_(tasks_buf[tbase + 3u]);
        u32 p2_ = (cnt > 2u) ? uni_u32_(tasks_buf[tbase + 4u]) : p0;
        u32 p3_ = (cnt > 3u) ? uni_u32_(tasks_buf[tbase + 5u]) : p0;
        moe_cf32p_t bp1 = (moe_cf32p_t)(b + (u64)((b_ne1 == 1u) ? 0u : ((p1_ & 0xffffu) % b_ne1)) * b_nb1 + (u64)(p1_ >> 16) * b_nb2);
        moe_cf32p_t bp2 = (moe_cf32p_t)(b + (u64)((b_ne1 == 1u) ? 0u : ((p2_ & 0xffffu) % b_ne1)) * b_nb1 + (u64)(p2_ >> 16) * b_nb2);
        moe_cf32p_t bp3 = (moe_cf32p_t)(b + (u64)((b_ne1 == 1u) ? 0u : ((p3_ & 0xffffu) % b_ne1)) * b_nb1 + (u64)(p3_ >> 16) * b_nb2);
        float g00=0,g01=0,g02=0,g03=0, g10=0,g11=0,g12=0,g13=0;
        float u00=0,u01=0,u02=0,u03=0, u10=0,u11=0,u12=0,u13=0;
        const u32 nblocks = k >> 5;
{_blk32_m4_clean_loop(tname, ld, 4, lambda r: (f"{'g' if r < 2 else 'u'}{r & 1}0", f"{'g' if r < 2 else 'u'}{r & 1}1", f"{'g' if r < 2 else 'u'}{r & 1}2", f"{'g' if r < 2 else 'u'}{r & 1}3"), glu_rsrcs_m4)}
        float sg00,sg01,sg02,sg03, sg10,sg11,sg12,sg13, su00,su01,su02,su03, su10,su11,su12,su13;
        moe_warp_sum4_dpp_(&sg00,&sg01,&sg02,&sg03, g00,g01,g02,g03);
        moe_warp_sum4_dpp_(&su00,&su01,&su02,&su03, u00,u01,u02,u03);
        moe_warp_sum4_dpp_(&sg10,&sg11,&sg12,&sg13, g10,g11,g12,g13);
        moe_warp_sum4_dpp_(&su10,&su11,&su12,&su13, u10,u11,u12,u13);
        if (lane == 0u) {{
            u32 q0 = tasks_buf[tbase + 2u], q1 = tasks_buf[tbase + 3u];
            u32 q2 = (cnt > 2u) ? tasks_buf[tbase + 4u] : q0;
            u32 q3 = (cnt > 3u) ? tasks_buf[tbase + 5u] : q0;
            #define MOE_GM4S_(ROW_, OK_, G0_,G1_,G2_,G3_, U0_,U1_,U2_,U3_) do {{ if (OK_) {{ \\
                float bgv_ = bg ? *(moe_cf32p_t)(bg + (u64)(u32)expert * bg_nb1 + (u64)(ROW_) * 4u) : 0.0f; \\
                float buv_ = bu ? *(moe_cf32p_t)(bu + (u64)(u32)expert * bu_nb1 + (u64)(ROW_) * 4u) : 0.0f; \\
                u64 ro_ = (u64)(ROW_) * 4u; \\
                *(moe_f32p_t)(c + ro_ + (u64)(q0 & 0xffffu) * c_nb1 + (u64)(q0 >> 16) * c_nb2) = glu_eval_((G0_)+bgv_, (U0_)+buv_, glu_op, alpha, limit); \\
                *(moe_f32p_t)(c + ro_ + (u64)(q1 & 0xffffu) * c_nb1 + (u64)(q1 >> 16) * c_nb2) = glu_eval_((G1_)+bgv_, (U1_)+buv_, glu_op, alpha, limit); \\
                if (cnt > 2u) *(moe_f32p_t)(c + ro_ + (u64)(q2 & 0xffffu) * c_nb1 + (u64)(q2 >> 16) * c_nb2) = glu_eval_((G2_)+bgv_, (U2_)+buv_, glu_op, alpha, limit); \\
                if (cnt > 3u) *(moe_f32p_t)(c + ro_ + (u64)(q3 & 0xffffu) * c_nb1 + (u64)(q3 >> 16) * c_nb2) = glu_eval_((G3_)+bgv_, (U3_)+buv_, glu_op, alpha, limit); \\
            }} }} while (0)
            MOE_GM4S_(ni0, true, sg00,sg01,sg02,sg03, su00,su01,su02,su03);
            MOE_GM4S_(ni1, has1, sg10,sg11,sg12,sg13, su10,su11,su12,su13);
            #undef MOE_GM4S_
        }}"""
            else:
                b_setup, hi_off = _sb256_b_info(tname)
                is_q56 = tname in ("q5_k", "q6_k")
                is_glu_voff = (tname == "q5_k")
                glu_stride_decl = f"        const u32 blk_stride = uni_u32_(is_soa ? {bby * 4}u : {bby}u);\n" + (f"        const u32 step_o = uni_u32_(is_soa ? {bby * 8}u : {bby * 2}u);\n" if is_glu_voff else "") if is_q56 else ""
                glu_rl_decl = "            const u32 rl_r = uni_u32_(row & 3u);\n" if is_q56 else ""
                if is_glu_voff:
                    glu_voff_init = """            const u32 o_c0 = sb * blk_stride;
            u32 g_vh_  = o_c0 + (is_soa ? (640u + rl_r * 16u) : goff_r);
            u32 g_vhm_ = o_c0 + pos + (is_soa ? (512u + rl_r * 32u) : (goff_r + 16u));
            u32 g_vq_  = o_c0 + chunk * 32u + pos + (is_soa ? (rl_r * 128u) : (goff_r + 48u));
            u32 u_vh_  = o_c0 + (is_soa ? (640u + rl_r * 16u) : uoff_r);
            u32 u_vhm_ = o_c0 + pos + (is_soa ? (512u + rl_r * 32u) : (uoff_r + 16u));
            u32 u_vq_  = o_c0 + chunk * 32u + pos + (is_soa ? (rl_r * 128u) : (uoff_r + 48u));\n"""
                    glu_oc_line = ""
                    glu_voff_adv = "                g_vh_ += step_o; g_vhm_ += step_o; g_vq_ += step_o; u_vh_ += step_o; u_vhm_ += step_o; u_vq_ += step_o;\n"
                    glu_deq_g = _sb256_deq16_f32x4(tname, ld, "rg", "", voffs=("g_vh_", "g_vhm_", "g_vq_"))
                    glu_deq_u = _sb256_deq16_f32x4(tname, ld, "ru", "", voffs=("u_vh_", "u_vhm_", "u_vq_"))
                else:
                    glu_voff_init = ""
                    glu_oc_line = f"                u32 o_c = {'i_c * blk_stride' if is_q56 else f'i_c * {bby}u'};\n"
                    glu_voff_adv = ""
                    glu_deq_g = _sb256_deq16_f32x4(tname, ld, "rg", "o_c", "goff_r", "rl_r") if is_q56 else _sb256_deq16_f32x4(tname, ld, "rg", "o_c + goff_r")
                    glu_deq_u = _sb256_deq16_f32x4(tname, ld, "ru", "o_c", "uoff_r", "rl_r") if is_q56 else _sb256_deq16_f32x4(tname, ld, "ru", "o_c + uoff_r")
                glu_multi_body = f"""        u32 p1_ = uni_u32_(tasks_buf[tbase + 3u]);
        u32 p2_ = (cnt > 2u) ? uni_u32_(tasks_buf[tbase + 4u]) : p0;
        u32 p3_ = (cnt > 3u) ? uni_u32_(tasks_buf[tbase + 5u]) : p0;
        moe_cf32p_t bp1 = (moe_cf32p_t)(b + (u64)((b_ne1 == 1u) ? 0u : ((p1_ & 0xffffu) % b_ne1)) * b_nb1 + (u64)(p1_ >> 16) * b_nb2);
        moe_cf32p_t bp2 = (moe_cf32p_t)(b + (u64)((b_ne1 == 1u) ? 0u : ((p2_ & 0xffffu) % b_ne1)) * b_nb1 + (u64)(p2_ >> 16) * b_nb2);
        moe_cf32p_t bp3 = (moe_cf32p_t)(b + (u64)((b_ne1 == 1u) ? 0u : ((p3_ & 0xffffu) % b_ne1)) * b_nb1 + (u64)(p3_ >> 16) * b_nb2);
        const u32 nblocks = k >> 8;
        const u32 sb = lane >> 4, g16 = lane & 15u;
{glu_stride_decl}{b_setup}        #pragma clang loop unroll(disable)
        for (u32 rr = 0u; rr < 2u; ++rr) {{
            const u32 row = ni0 + rr;
            if (row >= n) break;
            const u32 goff_r = (rr == 0u) ? 0u : g_roff1;
            const u32 uoff_r = (rr == 0u) ? 0u : u_roff1;
{glu_rl_decl}{glu_voff_init}            float g0 = 0.0f, g1 = 0.0f, g2 = 0.0f, g3 = 0.0f;
            float u0 = 0.0f, u1 = 0.0f, u2 = 0.0f, u3 = 0.0f;
            #pragma clang loop unroll(disable)
            for (u32 i_c = sb; i_c < nblocks; i_c += 2u) {{
{glu_oc_line}                {{
{glu_deq_g}
{_sb256_dot4_tokens("g0", "g1", "g2", "g3", hi_off)}
                }}
                {{
{glu_deq_u}
{_sb256_dot4_tokens("u0", "u1", "u2", "u3", hi_off)}
                }}
{glu_voff_adv}            }}
            float sg0, sg1, sg2, sg3, su0, su1, su2, su3;
            moe_warp_sum4_dpp_(&sg0, &sg1, &sg2, &sg3, g0, g1, g2, g3);
            moe_warp_sum4_dpp_(&su0, &su1, &su2, &su3, u0, u1, u2, u3);
            if (lane == 0u) {{
                u32 q0 = tasks_buf[tbase + 2u], q1 = tasks_buf[tbase + 3u];
                u32 q2 = (cnt > 2u) ? tasks_buf[tbase + 4u] : q0;
                u32 q3 = (cnt > 3u) ? tasks_buf[tbase + 5u] : q0;
                float bgv = bg ? *(moe_cf32p_t)(bg + (u64)(u32)expert * bg_nb1 + (u64)row * 4u) : 0.0f;
                float buv = bu ? *(moe_cf32p_t)(bu + (u64)(u32)expert * bu_nb1 + (u64)row * 4u) : 0.0f;
                u64 ro_ = (u64)row * 4u;
                *(moe_f32p_t)(c + ro_ + (u64)(q0 & 0xffffu) * c_nb1 + (u64)(q0 >> 16) * c_nb2) = glu_eval_(sg0 + bgv, su0 + buv, glu_op, alpha, limit);
                *(moe_f32p_t)(c + ro_ + (u64)(q1 & 0xffffu) * c_nb1 + (u64)(q1 >> 16) * c_nb2) = glu_eval_(sg1 + bgv, su1 + buv, glu_op, alpha, limit);
                if (cnt > 2u) *(moe_f32p_t)(c + ro_ + (u64)(q2 & 0xffffu) * c_nb1 + (u64)(q2 >> 16) * c_nb2) = glu_eval_(sg2 + bgv, su2 + buv, glu_op, alpha, limit);
                if (cnt > 3u) *(moe_f32p_t)(c + ro_ + (u64)(q3 & 0xffffu) * c_nb1 + (u64)(q3 >> 16) * c_nb2) = glu_eval_(sg3 + bgv, su3 + buv, glu_op, alpha, limit);
            }}
        }}"""
            body = f"""    const u32 lane = LID_X() & 31u;
    const u32 wid  = uni_u32_(LID_X() >> 5);
    const u32 ni0  = uni_u32_((WG_X() * 2u + wid) * 2u);
    const u32 task_id = uni_u32_(WG_Y());
    const u32 n_tasks = uni_u32_(tasks_buf[0]);
    if (task_id >= n_tasks || ni0 >= n) return;
    const u32 ni1 = ni0 + 1u;
    const bool has1 = (ni1 < n);
    const u32 tbase  = 4u + task_id * 6u;
    const i32 expert = (i32)uni_u32_(tasks_buf[tbase + 0u]);
    const u32 cnt    = uni_u32_(tasks_buf[tbase + 1u]);
    if (expert < 0) {{
        if (lane == 0u) {{
            float zv = glu_eval_(0.0f, 0.0f, glu_op, alpha, limit);
            for (u32 ti = 0u; ti < cnt; ++ti) {{
                u32 pt = tasks_buf[tbase + 2u + ti];
                u64 po = (u64)(pt & 0xffffu) * c_nb1 + (u64)(pt >> 16) * c_nb2;
                *(moe_f32p_t)(c + (u64)ni0 * 4u + po) = zv;
                if (has1) *(moe_f32p_t)(c + (u64)ni1 * 4u + po) = zv;
            }}
        }}
        return;
    }}
    const bool use_dlc = (uni_u32_(kfd_slc & 1u) != 0u);
    const bool is_soa  = (uni_u32_(kfd_slc & 2u) != 0u);
    const u32 p0 = uni_u32_(tasks_buf[tbase + 2u]);
    moe_cf32p_t bp0 = (moe_cf32p_t)(b + (u64)((b_ne1 == 1u) ? 0u : ((p0 & 0xffffu) % b_ne1)) * b_nb1 + (u64)(p0 >> 16) * b_nb2);
    const u32 rbytes  = {rbytes_expr(tname)};
{'''    const u32 rl0     = uni_u32_(ni0 & 3u);
    const u32 rl1     = uni_u32_(has1 ? (rl0 + 1u) : rl0);
    const u32 g_doff0 = uni_u32_(is_soa ? (rl0 * 4u)  : 0u);
    const u32 g_doff1 = uni_u32_(is_soa ? (rl1 * 4u)  : (has1 ? ag_nb1 : 0u));
    const u32 u_doff0 = uni_u32_(is_soa ? (rl0 * 4u)  : 0u);
    const u32 u_doff1 = uni_u32_(is_soa ? (rl1 * 4u)  : (has1 ? au_nb1 : 0u));
    const u32 g_qoff0 = uni_u32_(is_soa ? (rl0 * 32u) : 0u);
    const u32 g_qoff1 = uni_u32_(is_soa ? (rl1 * 32u) : (has1 ? ag_nb1 : 0u));
    const u32 u_qoff0 = uni_u32_(is_soa ? (rl0 * 32u) : 0u);
    const u32 u_qoff1 = uni_u32_(is_soa ? (rl1 * 32u) : (has1 ? au_nb1 : 0u));
    const u32 ni_base = is_soa ? (ni0 & ~3u) : ni0;
    const __amdgpu_buffer_rsrc_t rg = moe_buf_rsrc_(ag + (u64)ni_base * ag_nb1 + (u64)(u32)expert * ag_nb2, is_soa ? (rbytes * 4u) : (rbytes + g_doff1));
    const __amdgpu_buffer_rsrc_t ru = moe_buf_rsrc_(au + (u64)ni_base * au_nb1 + (u64)(u32)expert * au_nb2, is_soa ? (rbytes * 4u) : (rbytes + u_doff1));''' if tname == "q4_0" else ('''    const u32 rl0     = uni_u32_(ni0 & 3u);
    const u32 rl1     = uni_u32_(has1 ? (rl0 + 1u) : rl0);
    const u32 g_roff1 = uni_u32_(has1 ? ag_nb1 : 0u);
    const u32 u_roff1 = uni_u32_(has1 ? au_nb1 : 0u);
    const u32 ni_base = is_soa ? (ni0 & ~3u) : ni0;
    const __amdgpu_buffer_rsrc_t rg = moe_buf_rsrc_(ag + (u64)ni_base * ag_nb1 + (u64)(u32)expert * ag_nb2, is_soa ? (rbytes * 4u) : (rbytes + g_roff1));
    const __amdgpu_buffer_rsrc_t ru = moe_buf_rsrc_(au + (u64)ni_base * au_nb1 + (u64)(u32)expert * au_nb2, is_soa ? (rbytes * 4u) : (rbytes + u_roff1));''' if tname in ("q5_k", "q6_k") else '''    const u32 g_roff1 = uni_u32_(has1 ? ag_nb1 : 0u);
    const u32 u_roff1 = uni_u32_(has1 ? au_nb1 : 0u);
    const __amdgpu_buffer_rsrc_t rg = moe_buf_rsrc_(ag + (u64)ni0 * ag_nb1 + (u64)(u32)expert * ag_nb2, rbytes + g_roff1);
    const __amdgpu_buffer_rsrc_t ru = moe_buf_rsrc_(au + (u64)ni0 * au_nb1 + (u64)(u32)expert * au_nb2, rbytes + u_roff1);''')}
    if (cnt == 1u) {{
        moe_cf32p_t bf = bp0;
        float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
{_q40_m1_soa_inner([("rg", "g_doff0", "g_qoff0"), ("rg", "g_doff1", "g_qoff1"), ("ru", "u_doff0", "u_qoff0"), ("ru", "u_doff1", "u_qoff1")]) if tname == "q4_0" else _m1_inner(tname, ld, [("rg", "", "rl0"), ("rg", "g_roff1", "rl1"), ("ru", "", "rl0"), ("ru", "u_roff1", "rl1")] if tname in ("q5_k", "q6_k") else [("rg", ""), ("rg", "g_roff1"), ("ru", ""), ("ru", "u_roff1")], sw_pipe=False, use_voff=(tname == "q5_k"))}
        float sg0, sg1, su0, su1;
        moe_warp_sum4_dpp_(&sg0, &sg1, &su0, &su1, acc0, acc1, acc2, acc3);
        if (lane == 0u) {{
            if (bg) {{
                moe_cptr_t bgp = bg + (u64)(u32)expert * bg_nb1;
                sg0 += *(moe_cf32p_t)(bgp + (u64)ni0 * 4u);
                if (has1) sg1 += *(moe_cf32p_t)(bgp + (u64)ni1 * 4u);
            }}
            if (bu) {{
                moe_cptr_t bup = bu + (u64)(u32)expert * bu_nb1;
                su0 += *(moe_cf32p_t)(bup + (u64)ni0 * 4u);
                if (has1) su1 += *(moe_cf32p_t)(bup + (u64)ni1 * 4u);
            }}
            u32 q0 = tasks_buf[tbase + 2u];
            u64 po = (u64)(q0 & 0xffffu) * c_nb1 + (u64)(q0 >> 16) * c_nb2;
            *(moe_f32p_t)(c + (u64)ni0 * 4u + po) = glu_eval_(sg0, su0, glu_op, alpha, limit);
            if (has1) *(moe_f32p_t)(c + (u64)ni1 * 4u + po) = glu_eval_(sg1, su1, glu_op, alpha, limit);
        }}
    }} else {{
{glu_multi_body}
    }}
"""
            out.append(emit_kernel(f"k_moe_glu_m4_{tname}", glu_m4_params + ["u32 kfd_slc"], body, occ_64))

    # =========================================================================
    # 2C. SMALL-BATCH M=2..8 EXPERT-DEDUP FUSED MoE DOWN + (BIAS) + (SCALE) + PROBS + WSUM
    #     Compact u32 strides + 1 shared rsrc + branchless token accum + deferred sa/bd/probs
    #     -> ZERO SGPR SPILLS AND LOW VGPRs ACROSS ALL 64 KERNELS!
    # =========================================================================
    dn_m4_params = [
        "moe_cptr_t as", "moe_cptr_t b", "moe_cptr_t probs", "moe_ptr_t c",
        "moe_cu32p_t tasks_buf", "moe_cptr_t bd", "moe_cptr_t scale_as",
        "u32 n", "u32 k", "u32 m_sa_bne1",
        "u32 a_nb1", "u64 a_nb2", "u32 b_nb1", "u32 b_nb2",
        "u32 p_nb1", "u32 p_nb2", "u32 c_nb1",
        "u32 bd_nb1", "u32 sa_nb0", "u32 sa_nb1",
    ]
    # k_moe_down_wsum_m4_iq4_xs kept for flagship lfm25 (IQ4_XS Down MoE)
    for mmax in (4,):
        for tname in ("iq4_xs",):
            bsz, bby = BLK_INFO[tname]
            nrows = 4 if (bsz == 32 and mmax == 4) else 2
            has_decls = "\n".join(f"    const bool has{r} = (ni0 + {r}u < n);" for r in range(1, nrows))
            if tname == "q4_0":
                roff_decls = """    const u32 doff1 = uni_u32_(is_soa ? (has1 ? 4u  : 0u) : (has1 ? a_nb1 : 0u));
    const u32 doff2 = uni_u32_(is_soa ? (has2 ? 8u  : 0u) : (has2 ? (a_nb1 * 2u) : 0u));
    const u32 doff3 = uni_u32_(is_soa ? (has3 ? 12u : 0u) : (has3 ? (a_nb1 * 3u) : 0u));
    const u32 qoff1 = uni_u32_(is_soa ? (has1 ? 32u : 0u) : (has1 ? a_nb1 : 0u));
    const u32 qoff2 = uni_u32_(is_soa ? (has2 ? 64u : 0u) : (has2 ? (a_nb1 * 2u) : 0u));
    const u32 qoff3 = uni_u32_(is_soa ? (has3 ? 96u : 0u) : (has3 ? (a_nb1 * 3u) : 0u));
    const u32 rbytes_all = uni_u32_(is_soa ? (rbytes * 4u) : (rbytes + (has3 ? doff3 : (has2 ? doff2 : doff1))));"""
                rsrc_list_dn = [("ra", "", ""), ("ra", "doff1", "qoff1"), ("ra", "doff2", "qoff2"), ("ra", "doff3", "qoff3")]
            elif nrows == 4:
                roff_decls = """    const u32 roff1 = uni_u32_(has1 ? a_nb1 : 0u);
    const u32 roff2 = uni_u32_(has2 ? (a_nb1 * 2u) : 0u);
    const u32 roff3 = uni_u32_(has3 ? (a_nb1 * 3u) : 0u);
    const u32 rbytes_all = rbytes + (has3 ? roff3 : (has2 ? roff2 : roff1));"""
                rsrc_list_dn = [("ra", ""), ("ra", "roff1"), ("ra", "roff2"), ("ra", "roff3")]
            elif tname in ("q5_k", "q6_k"):
                roff_decls = """    const moe_cptr_t as_row = as + (u64)((kfd_slc & 2u) ? (ni0 & ~3u) : ni0) * a_nb1;
    const u32 rbytes_all = uni_u32_((kfd_slc & 2u) ? (rbytes * 4u) : (rbytes + (has1 ? a_nb1 : 0u)));"""
                rsrc_list_dn = [("ra", "", "(ni0 & 3u)"), ("ra", "(has1 ? a_nb1 : 0u)", "(has1 ? ((ni0 & 3u) + 1u) : (ni0 & 3u))")]
            else:
                roff_decls = """    const u32 roff1 = uni_u32_(has1 ? a_nb1 : 0u);
    const u32 rbytes_all = rbytes + roff1;"""
                rsrc_list_dn = [("ra", ""), ("ra", "roff1")]

            tot_decls = "\n".join(
                "    " + " ".join(f"float tot{r}_{t} = 0.0f;" for t in range(mmax))
                for r in range(nrows)
            )
            red_lines = []
            for r in range(nrows):
                for g4 in range(0, mmax, 4):
                    red_lines.append(
                        f"    moe_warp_sum4_dpp_(&tot{r}_{g4}, &tot{r}_{g4+1}, &tot{r}_{g4+2}, &tot{r}_{g4+3}, "
                        f"tot{r}_{g4}, tot{r}_{g4+1}, tot{r}_{g4+2}, tot{r}_{g4+3});"
                    )
            tot_reds = "\n".join(red_lines)
            st_lines = ["        const u32 tb_ = uni_u32_(WG_Y() * 4u);"]
            for t in range(mmax):
                st_lines.append(f"        if (tb_ + {t}u < m) {{")
                for r in range(nrows):
                    cond = "" if r == 0 else f"if (has{r}) "
                    st_lines.append(f"            {cond}*(moe_f32p_t)(c + (u64)(tb_ + {t}u) * c_nb1 + (u64)(ni0 + {r}u) * 4u) = tot{r}_{t};")
                st_lines.append("        }")
            tot_stores = "\n".join(st_lines)

            c1_accum_lines = ["            const u32 lt0_ = t0_ - uni_u32_(WG_Y() * 4u);"]
            for t in range(mmax):
                adds = " ".join(f"tot{r}_{t} += pt_ * acc{r};" for r in range(nrows))
                c1_accum_lines.append(f"            {{ float pt_ = (lt0_ == {t}u) ? pr0 : 0.0f; {adds} }}")
            c1_accum_str = "\n".join(c1_accum_lines)

            c1_sa_str = " ".join(
                f"{'' if r == 0 else f'if (has{r}) '}acc{r} *= moe_load_sa_(scale_as, sa_mode, (u32)expert, ni0 + {r}u, (u64)sa_nb0, (u64)sa_nb1);"
                for r in range(nrows))
            c1_bd_str = " ".join(
                f"{'' if r == 0 else f'if (has{r}) '}acc{r} += *(moe_cf32p_t)(bdp_ + (u64)(ni0 + {r}u) * 4u);"
                for r in range(nrows))

            cm_blk32_sa = "\n".join(
                f"                {'' if r == 0 else f'if (has{r}) '}{{ float sv_ = moe_load_sa_(scale_as, sa_mode, (u32)expert, ni0 + {r}u, (u64)sa_nb0, (u64)sa_nb1); d{r}_0 *= sv_; d{r}_1 *= sv_; d{r}_2 *= sv_; d{r}_3 *= sv_; }}"
                for r in range(nrows))
            cm_blk32_bd = "\n".join(
                f"                {'' if r == 0 else f'if (has{r}) '}{{ float bv_ = *(moe_cf32p_t)(bdp_ + (u64)(ni0 + {r}u) * 4u); d{r}_0 += bv_; d{r}_1 += bv_; d{r}_2 += bv_; d{r}_3 += bv_; }}"
                for r in range(nrows))
            cm_blk32_acc = ["            const u32 tb_ = uni_u32_(WG_Y() * 4u); const u32 lt0_ = t0_ - tb_, lt1_ = t1_ - tb_, lt2_ = t2_ - tb_, lt3_ = t3_ - tb_;"]
            for t in range(mmax):
                adds = " ".join(f"tot{r}_{t} += w0_ * d{r}_0 + w1_ * d{r}_1 + w2_ * d{r}_2 + w3_ * d{r}_3;" for r in range(nrows))
                cm_blk32_acc.append(f"            {{ float w0_ = (lt0_ == {t}u) ? pr0 : 0.0f, w1_ = (lt1_ == {t}u) ? pr1 : 0.0f, w2_ = (lt2_ == {t}u) ? pr2 : 0.0f, w3_ = (lt3_ == {t}u) ? pr3 : 0.0f; {adds} }}")
            cm_blk32_acc_str = "\n".join(cm_blk32_acc)

            cm_sb256_acc = ["                const u32 tb_ = uni_u32_(WG_Y() * 4u); const u32 lt0_ = t0_ - tb_, lt1_ = t1_ - tb_, lt2_ = t2_ - tb_, lt3_ = t3_ - tb_;"]
            for t in range(mmax):
                cm_sb256_acc.append(
                    f"                {{ float dt_ = ((lt0_ == {t}u) ? pr0 : 0.0f) * d0 + ((lt1_ == {t}u) ? pr1 : 0.0f) * d1 + ((lt2_ == {t}u) ? pr2 : 0.0f) * d2 + ((lt3_ == {t}u) ? pr3 : 0.0f) * d3; "
                    + " ".join(f"tot{r}_{t} += (rr == {r}u) ? dt_ : 0.0f;" for r in range(nrows))
                    + " }"
                )
            cm_sb256_acc_str = "\n".join(cm_sb256_acc)

            for csfx, ld in (("", "moe_ld_rt"),):
                acc_decl_c1 = ", ".join(f"acc{r} = 0.0f" for r in range(nrows))
                c1_code = f"""            moe_cf32p_t bf = bp0;
            float {acc_decl_c1};
{_q40_m1_soa_inner(rsrc_list_dn) if tname == "q4_0" else _m1_inner(tname, ld, rsrc_list_dn, sw_pipe=False, use_voff=(tname in ("q5_k", "q6_k")))}
            if (scale_as && sa_mode != 0u) {{ {c1_sa_str} }}
            if (bd && lane == 0u) {{ moe_cptr_t bdp_ = bd + (u64)(u32)expert * bd_nb1; {c1_bd_str} }}
            u32 q0_ = uni_u32_(tasks_buf[tbase + 2u]);
            u32 t0_ = q0_ >> 16, s0_ = q0_ & 0xffffu;

            float pr0 = *(moe_cf32p_t)(probs + (u64)s0_ * p_nb1 + (u64)t0_ * p_nb2);
{c1_accum_str}"""

                if bsz == 32:
                    d_decls = " ".join(f"float d{r}_0=0,d{r}_1=0,d{r}_2=0,d{r}_3=0;" for r in range(nrows))
                    cm_code = f"""            u32 p1_ = uni_u32_(tasks_buf[tbase + 3u]);
            u32 p2_ = (cnt > 2u) ? uni_u32_(tasks_buf[tbase + 4u]) : p0;
            u32 p3_ = (cnt > 3u) ? uni_u32_(tasks_buf[tbase + 5u]) : p0;
            moe_cf32p_t bp0 = (moe_cf32p_t)(b + (u64)((b_ne1 == 1u) ? 0u : ((p0 & 0xffffu) % b_ne1)) * b_nb1 + (u64)(p0 >> 16) * b_nb2);
            moe_cf32p_t bp1 = (moe_cf32p_t)(b + (u64)((b_ne1 == 1u) ? 0u : ((p1_ & 0xffffu) % b_ne1)) * b_nb1 + (u64)(p1_ >> 16) * b_nb2);
            moe_cf32p_t bp2 = (moe_cf32p_t)(b + (u64)((b_ne1 == 1u) ? 0u : ((p2_ & 0xffffu) % b_ne1)) * b_nb1 + (u64)(p2_ >> 16) * b_nb2);
            moe_cf32p_t bp3 = (moe_cf32p_t)(b + (u64)((b_ne1 == 1u) ? 0u : ((p3_ & 0xffffu) % b_ne1)) * b_nb1 + (u64)(p3_ >> 16) * b_nb2);
            {d_decls}
            const u32 nblocks = k >> 5;
{_blk32_m4_clean_loop(tname, ld, nrows, lambda r: (f"d{r}_0", f"d{r}_1", f"d{r}_2", f"d{r}_3"), rsrc_list_dn)}
            if (scale_as && sa_mode != 0u) {{
{cm_blk32_sa}
            }}
            if (bd && lane == 0u) {{
                moe_cptr_t bdp_ = bd + (u64)(u32)expert * bd_nb1;
{cm_blk32_bd}
            }}
            u32 q0_ = uni_u32_(tasks_buf[tbase + 2u]), q1_ = uni_u32_(tasks_buf[tbase + 3u]);

            u32 t0_ = q0_ >> 16, t1_ = q1_ >> 16, t2_ = 99u, t3_ = 99u;
            float pr0 = *(moe_cf32p_t)(probs + (u64)(q0_ & 0xffffu) * p_nb1 + (u64)t0_ * p_nb2);
            float pr1 = *(moe_cf32p_t)(probs + (u64)(q1_ & 0xffffu) * p_nb1 + (u64)t1_ * p_nb2);
            float pr2 = 0.0f, pr3 = 0.0f;
            if (cnt > 2u) {{ u32 q2_ = uni_u32_(tasks_buf[tbase + 4u]); t2_ = q2_ >> 16; pr2 = *(moe_cf32p_t)(probs + (u64)(q2_ & 0xffffu) * p_nb1 + (u64)t2_ * p_nb2); }}
            if (cnt > 3u) {{ u32 q3_ = uni_u32_(tasks_buf[tbase + 5u]); t3_ = q3_ >> 16; pr3 = *(moe_cf32p_t)(probs + (u64)(q3_ & 0xffffu) * p_nb1 + (u64)t3_ * p_nb2); }}
{cm_blk32_acc_str}"""
                else:
                    b_setup, hi_off = _sb256_b_info(tname)
                    is_q56 = tname in ("q5_k", "q6_k")
                    dn_stride_decl = f"            const u32 o_c0 = sb * ((kfd_slc & 2u) ? {bby * 4}u : {bby}u);\n            u32 step_o = (kfd_slc & 2u) ? {bby * 8}u : {bby * 2}u; __asm__(\"\" : \"+v\"(step_o));\n" if is_q56 else ""
                    dn_rl_decl = "                const u32 rl_r = (ni0 + rr) & 3u;\n" if is_q56 else ""
                    if tname == "q5_k":
                        dn_voff_init = """                u32 vh_  = o_c0 + ((kfd_slc & 2u) ? (640u + rl_r * 16u) : roff_r);
                u32 vhm_ = o_c0 + pos + ((kfd_slc & 2u) ? (512u + rl_r * 32u) : (roff_r + 16u));
                u32 vq_  = o_c0 + chunk * 32u + pos + ((kfd_slc & 2u) ? (rl_r * 128u) : (roff_r + 48u));\n"""
                        dn_oc_line = ""
                        dn_voff_adv = "                    vh_ += step_o; vhm_ += step_o; vq_ += step_o;\n"
                        dn_deq = _sb256_deq16_f32x4(tname, ld, "ra", "", voffs=("vh_", "vhm_", "vq_"))
                    elif tname == "q6_k":
                        dn_voff_init = """                u32 vd_  = o_c0 + ((kfd_slc & 2u) ? (832u + rl_r * 2u)  : (roff_r + 208u));
                u32 vsl_ = o_c0 + h * 8u + seg_lo * 2u + (l0 >> 4) + ((kfd_slc & 2u) ? (768u + rl_r * 16u) : (roff_r + 192u));
                u32 vql_ = o_c0 + h * 64u + p * 32u + l0 + ((kfd_slc & 2u) ? (rl_r * 128u) : roff_r);
                u32 vqh_ = o_c0 + h * 32u + l0 + ((kfd_slc & 2u) ? (512u + rl_r * 64u) : (roff_r + 128u));\n"""
                        dn_oc_line = ""
                        dn_voff_adv = "                    vd_ += step_o; vsl_ += step_o; vql_ += step_o; vqh_ += step_o;\n"
                        dn_deq = _sb256_deq16_f32x4(tname, ld, "ra", "", voffs=("vd_", "vsl_", "vql_", "vqh_"))
                    else:
                        dn_voff_init = ""
                        dn_oc_line = f"                    u32 o_c = i_c * {bby}u;\n"
                        dn_voff_adv = ""
                        dn_deq = _sb256_deq16_f32x4(tname, ld, "ra", "o_c + roff_r")
                    cm_code = f"""            u32 p1_ = uni_u32_(tasks_buf[tbase + 3u]);
            u32 p2_ = (cnt > 2u) ? uni_u32_(tasks_buf[tbase + 4u]) : p0;
            u32 p3_ = (cnt > 3u) ? uni_u32_(tasks_buf[tbase + 5u]) : p0;
            moe_cf32p_t bp0 = (moe_cf32p_t)(b + (u64)((b_ne1 == 1u) ? 0u : ((p0 & 0xffffu) % b_ne1)) * b_nb1 + (u64)(p0 >> 16) * b_nb2);
            moe_cf32p_t bp1 = (moe_cf32p_t)(b + (u64)((b_ne1 == 1u) ? 0u : ((p1_ & 0xffffu) % b_ne1)) * b_nb1 + (u64)(p1_ >> 16) * b_nb2);
            moe_cf32p_t bp2 = (moe_cf32p_t)(b + (u64)((b_ne1 == 1u) ? 0u : ((p2_ & 0xffffu) % b_ne1)) * b_nb1 + (u64)(p2_ >> 16) * b_nb2);
            moe_cf32p_t bp3 = (moe_cf32p_t)(b + (u64)((b_ne1 == 1u) ? 0u : ((p3_ & 0xffffu) % b_ne1)) * b_nb1 + (u64)(p3_ >> 16) * b_nb2);
            const u32 nblocks = k >> 8;
            const u32 sb = lane >> 4, g16 = lane & 15u;
{dn_stride_decl}{b_setup}            #pragma clang loop unroll(disable)
            for (u32 rr = 0u; rr < {nrows}u; ++rr) {{
                if (ni0 + rr >= n) break;
                const u32 roff_r = rr * a_nb1;
{dn_rl_decl}{dn_voff_init}                float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
                #pragma clang loop unroll(disable)
                for (u32 i_c = sb; i_c < nblocks; i_c += 2u) {{
{dn_oc_line}{dn_deq}
{_sb256_dot4_tokens("d0", "d1", "d2", "d3", hi_off)}
{dn_voff_adv}                }}
                if (scale_as && sa_mode != 0u) {{
                    float sv_ = moe_load_sa_(scale_as, sa_mode, (u32)expert, ni0 + rr, (u64)sa_nb0, (u64)sa_nb1);
                    d0 *= sv_; d1 *= sv_; d2 *= sv_; d3 *= sv_;
                }}
                if (bd && lane == 0u) {{
                    float bv_ = *(moe_cf32p_t)(bd + (u64)(u32)expert * bd_nb1 + (u64)(ni0 + rr) * 4u);
                    d0 += bv_; d1 += bv_; d2 += bv_; d3 += bv_;
                }}
                u32 q0_ = uni_u32_(tasks_buf[tbase + 2u]), q1_ = uni_u32_(tasks_buf[tbase + 3u]);

                u32 t0_ = q0_ >> 16, t1_ = q1_ >> 16, t2_ = 99u, t3_ = 99u;
                float pr0 = *(moe_cf32p_t)(probs + (u64)(q0_ & 0xffffu) * p_nb1 + (u64)t0_ * p_nb2);
                float pr1 = *(moe_cf32p_t)(probs + (u64)(q1_ & 0xffffu) * p_nb1 + (u64)t1_ * p_nb2);
                float pr2 = 0.0f, pr3 = 0.0f;
                if (cnt > 2u) {{ u32 q2_ = uni_u32_(tasks_buf[tbase + 4u]); t2_ = q2_ >> 16; pr2 = *(moe_cf32p_t)(probs + (u64)(q2_ & 0xffffu) * p_nb1 + (u64)t2_ * p_nb2); }}
                if (cnt > 3u) {{ u32 q3_ = uni_u32_(tasks_buf[tbase + 5u]); t3_ = q3_ >> 16; pr3 = *(moe_cf32p_t)(probs + (u64)(q3_ & 0xffffu) * p_nb1 + (u64)t3_ * p_nb2); }}
{cm_sb256_acc_str}
            }}"""

                body = f"""    const u32 lane    = LID_X() & 31u;
    const u32 wid     = uni_u32_(LID_X() >> 5);
    const u32 ni0     = uni_u32_((WG_X() * 2u + wid) * {nrows}u);
    if (ni0 >= n) return;
    const u32 m       = m_sa_bne1 & 31u;
    const u32 sa_mode = (m_sa_bne1 >> 5) & 3u;
    const u32 b_ne1   = m_sa_bne1 >> 7;
{has_decls}
    const u32 n_valid = uni_u32_(tasks_buf[1]);
{"" if tname in ("q5_k", "q6_k") else "    const bool use_dlc = (uni_u32_(kfd_slc & 1u) != 0u);\n    const bool is_soa  = (uni_u32_(kfd_slc & 2u) != 0u);\n"}    const u32 rbytes  = {rbytes_expr(tname)};
{roff_decls}
{tot_decls}
    #pragma clang loop unroll(disable)
    for (u32 u = 0u; u < n_valid; ++u) {{
        const u32 tbase  = 4u + u * 6u;
        const i32 expert = (i32)uni_u32_(tasks_buf[tbase + 0u]);
        const u32 cnt    = uni_u32_(tasks_buf[tbase + 1u]);
        const u32 p0     = uni_u32_(tasks_buf[tbase + 2u]);
        if (m > 4u) {{
            const u32 tb_ = uni_u32_(WG_Y() * 4u);
            bool any_in = ((p0 >> 16) - tb_) < 4u;
            if (!any_in && cnt > 1u) any_in = ((uni_u32_(tasks_buf[tbase + 3u]) >> 16) - tb_) < 4u;
            if (!any_in && cnt > 2u) any_in = ((uni_u32_(tasks_buf[tbase + 4u]) >> 16) - tb_) < 4u;
            if (!any_in && cnt > 3u) any_in = ((uni_u32_(tasks_buf[tbase + 5u]) >> 16) - tb_) < 4u;
            if (!any_in) continue;
        }}
        const __amdgpu_buffer_rsrc_t ra = moe_buf_rsrc_({'as_row' if tname in ('q5_k', 'q6_k') else 'as + (u64)ni0 * a_nb1'} + (u64)(u32)expert * a_nb2, rbytes_all);
        if (cnt == 1u) {{
            moe_cf32p_t bp0 = (moe_cf32p_t)(b + (u64)((b_ne1 == 1u) ? 0u : ((p0 & 0xffffu) % b_ne1)) * b_nb1 + (u64)(p0 >> 16) * b_nb2);
{c1_code}
        }} else {{
{cm_code}
        }}
    }}
{tot_reds}
    if (lane == 0u) {{
{tot_stores}
    }}
"""
                out.append(emit_kernel(f"k_moe_down_wsum_m{mmax}_{tname}", dn_m4_params + ["u32 kfd_slc"], body,
                                       occ_64_w12 if tname == "iq1_m" else occ_64))

    # =========================================================================
    # SECTION 2D: CORE-5 (q4_k, q5_1, q8_0, q4_0, mxfp4) M=1 & CORE-4 M=2..8
    # =========================================================================
    def m1_r4_inner(tname, ld, rl_exprs=("0u", "(has1 ? 1u : 0u)", "(has2 ? 2u : 0u)", "(has3 ? 3u : 0u)"), sparse_b=False):
        if tname == "q4_k":
            # Upfront B burst BEFORE single grouped DRAM h0..h3 + q0..q3 burst + upfront blo_s_/bhi_s_
            # + 1-row-at-a-time compute (kills slo0..3/shi0..3 live ranges!) + o_c += step_o (no v_mul in loop!)
            ld_hq = _moe_dlc_grp(lambda fn: (
                f"                h0_c = {fn}_so_b128_(ra0, o_c, sh0); h1_c = {fn}_so_b128_(ra1, o_c, sh1);\n"
                f"                h2_c = {fn}_so_b128_(ra2, o_c, sh2); h3_c = {fn}_so_b128_(ra3, o_c, sh3);\n"
                f"                q0_c = {fn}_b128_(ra0, qo_); q1_c = {fn}_b128_(ra1, qo_);\n"
                f"                q2_c = {fn}_b128_(ra2, qo_); q3_c = {fn}_b128_(ra3, qo_);"
            ), "            ")
            return f"""
        const u32 nblocks = k >> 8;
        const u32 sb      = lane >> 3;
        const u32 g       = lane & 7u;
        const u32 chunk   = g >> 1;
        const u32 half    = g & 1u;
        const u32 q_off   = (is_soa ? 0u : 16u) + chunk * 32u + half * 16u;
        const u32 b_off   = chunk * 64u + half * 16u;
        const u32 sh0 = uni_u32_(is_soa ? (2048u - ({rl_exprs[0]}) * 112u) : 0u);
        const u32 sh1 = uni_u32_(is_soa ? (2048u - ({rl_exprs[1]}) * 112u) : 0u);
        const u32 sh2 = uni_u32_(is_soa ? (2048u - ({rl_exprs[2]}) * 112u) : 0u);
        const u32 sh3 = uni_u32_(is_soa ? (2048u - ({rl_exprs[3]}) * 112u) : 0u);
        const u32 stride = uni_u32_(is_soa ? 2304u : 144u);
        const u32 step_o = uni_u32_(is_soa ? 9216u : 576u);
        const u32 sc_sh_ = (chunk & 1u) * 16u;
        const u32 soa_sh_ = (0u - (chunk << 3)) & 31u;
        u32 o_c = sb * stride;
        #pragma clang loop unroll(disable)
        for (u32 i_c = sb; i_c < nblocks; i_c += 4u) {{
            u32 qo_ = o_c + q_off;
            moe_cf32p_t bp_ = bf + i_c * 256u + b_off;
            f32x4 bl0_ = *(moe_cf32x4p_t)(bp_ + 0u),  bl1_ = *(moe_cf32x4p_t)(bp_ + 4u);
            f32x4 bl2_ = *(moe_cf32x4p_t)(bp_ + 8u),  bl3_ = *(moe_cf32x4p_t)(bp_ + 12u);
            f32x4 bh0_ = *(moe_cf32x4p_t)(bp_ + 32u), bh1_ = *(moe_cf32x4p_t)(bp_ + 36u);
            f32x4 bh2_ = *(moe_cf32x4p_t)(bp_ + 40u), bh3_ = *(moe_cf32x4p_t)(bp_ + 44u);
            u32x4 h0_c, h1_c, h2_c, h3_c, q0_c, q1_c, q2_c, q3_c;
{ld_hq}
            __builtin_amdgcn_sched_barrier(0);
            float blo_s_ = (((bl0_[0]+bl0_[1])+(bl0_[2]+bl0_[3])) + ((bl1_[0]+bl1_[1])+(bl1_[2]+bl1_[3])))
                         + (((bl2_[0]+bl2_[1])+(bl2_[2]+bl2_[3])) + ((bl3_[0]+bl3_[1])+(bl3_[2]+bl3_[3])));
            float bhi_s_ = (((bh0_[0]+bh0_[1])+(bh0_[2]+bh0_[3])) + ((bh1_[0]+bh1_[1])+(bh1_[2]+bh1_[3])))
                         + (((bh2_[0]+bh2_[1])+(bh2_[2]+bh2_[3])) + ((bh3_[0]+bh3_[1])+(bh3_[2]+bh3_[3])));
            #define W13D_Q4K_ONE_(ACC_, H_, Q_) do {{ \\
                u32 sc0_, sc1_, m0_, m1_; \\
                if (is_soa) {{ \\
                    u32 hi_ = (chunk >= 2u) ? (H_)[3] : (H_)[2]; \\
                    u32 lo_ = (chunk < 2u) ? (H_)[1] : ((chunk == 2u) ? (H_)[2] : (H_)[3]); \\
                    u32 pk_ = __builtin_amdgcn_alignbit(hi_, lo_, soa_sh_); \\
                    sc0_ = pk_ & 63u; m0_ = (pk_ >> 6u) & 63u; sc1_ = (pk_ >> 12u) & 63u; m1_ = (pk_ >> 18u) & 63u; \\
                }} else {{ \\
                    w12_mall_unpack_q45_scales_((H_)[1], (H_)[2], (H_)[3], chunk, sc_sh_, &sc0_, &sc1_, &m0_, &m1_); \\
                }} \\
                float slo_ = dot4_u8_f32x4_(moe_nib_mask_((Q_)[0]), bl0_) + dot4_u8_f32x4_(moe_nib_mask_((Q_)[1]), bl1_) \\
                           + dot4_u8_f32x4_(moe_nib_mask_((Q_)[2]), bl2_) + dot4_u8_f32x4_(moe_nib_mask_((Q_)[3]), bl3_); \\
                float shi_ = dot4_u8_f32x4_(moe_nib_mask_((Q_)[0] >> 4), bh0_) + dot4_u8_f32x4_(moe_nib_mask_((Q_)[1] >> 4), bh1_) \\
                           + dot4_u8_f32x4_(moe_nib_mask_((Q_)[2] >> 4), bh2_) + dot4_u8_f32x4_(moe_nib_mask_((Q_)[3] >> 4), bh3_); \\
                float d_ = fp16_to_f32((u16)(H_)[0]), dm_ = -fp16_to_f32((u16)((H_)[0] >> 16)); \\
                (ACC_) += d_ * ((float)sc0_ * slo_ + (float)sc1_ * shi_) + dm_ * ((float)m0_ * blo_s_ + (float)m1_ * bhi_s_); \\
            }} while (0)
            W13D_Q4K_ONE_(acc0, h0_c, q0_c);
            W13D_Q4K_ONE_(acc1, h1_c, q1_c);
            __builtin_amdgcn_sched_barrier(0);
            W13D_Q4K_ONE_(acc2, h2_c, q2_c);
            W13D_Q4K_ONE_(acc3, h3_c, q3_c);
            #undef W13D_Q4K_ONE_
            o_c += step_o;
        }}"""
        if tname == "q5_1":
            r0, r1, r2, r3 = rl_exprs
            ld_hq = _moe_dlc_grp(lambda fn: (
                f"                h0_c = {fn}_so_b64_(ra0, o_h, sh0); h1_c = {fn}_so_b64_(ra1, o_h, sh1);\n"
                f"                h2_c = {fn}_so_b64_(ra2, o_h, sh2); h3_c = {fn}_so_b64_(ra3, o_h, sh3);\n"
                f"                q0_c = {fn}_b64_(ra0, qo_); q1_c = {fn}_b64_(ra1, qo_);\n"
                f"                q2_c = {fn}_b64_(ra2, qo_); q3_c = {fn}_b64_(ra3, qo_);"
            ), "            ")
            return f"""
        const u32 nblocks = k >> 5;
        const u32 bi_l    = lane >> 1;
        const u32 half    = lane & 1u;
        const u32 sub     = bi_l & 1u;
        const u32 sh0 = uni_u32_(is_soa ? (512u - ({r0}) * 16u) : 0u);
        const u32 sh1 = uni_u32_(is_soa ? (512u - ({r1}) * 16u) : 0u);
        const u32 sh2 = uni_u32_(is_soa ? (512u - ({r2}) * 16u) : 0u);
        const u32 sh3 = uni_u32_(is_soa ? (512u - ({r3}) * 16u) : 0u);
        u32 o_h = is_soa ? ((bi_l >> 1) * 768u + sub * 8u) : (bi_l * 24u);
        const u32 q_delta = is_soa ? (sub * 8u + half * 8u) : (8u + half * 8u);
        const u32 step_o = uni_u32_(is_soa ? 6144u : 384u);
        const u32 qh_lo   = half * 8u;
        const u32 qh_hi   = 16u + half * 8u;
        #pragma clang loop unroll(disable)
        for (u32 b_c = bi_l; b_c < nblocks; b_c += 16u) {{
            u32 qo_ = o_h + q_delta;
            moe_cf32p_t bp_ = bf + b_c * 32u + half * 8u;
            f32x4 bl0_ = *(moe_cf32x4p_t)(bp_ + 0u),  bl1_ = *(moe_cf32x4p_t)(bp_ + 4u);
            f32x4 bh0_ = *(moe_cf32x4p_t)(bp_ + 16u), bh1_ = *(moe_cf32x4p_t)(bp_ + 20u);
            u32x2 h0_c, h1_c, h2_c, h3_c, q0_c, q1_c, q2_c, q3_c;
{ld_hq}
            __builtin_amdgcn_sched_barrier(0);
            float bsum_ = ((bl0_[0] + bl0_[1]) + (bl0_[2] + bl0_[3]))
                        + ((bl1_[0] + bl1_[1]) + (bl1_[2] + bl1_[3]))
                        + ((bh0_[0] + bh0_[1]) + (bh0_[2] + bh0_[3]))
                        + ((bh1_[0] + bh1_[1]) + (bh1_[2] + bh1_[3]));
            #define W13D_Q51_ONE_(ACC_, H_, Q_) do {{ \\
                u32 hlo_ = (H_)[1] >> qh_lo; \\
                u32 hhi_ = (H_)[1] >> qh_hi; \\
                float p_ = dot4_u8_f32x4_(moe_nib_mask_((Q_)[0]) | moe_q5_hb4_(hlo_), bl0_) \\
                         + dot4_u8_f32x4_(moe_nib_mask_((Q_)[0] >> 4) | moe_q5_hb4_(hhi_), bh0_) \\
                         + dot4_u8_f32x4_(moe_nib_mask_((Q_)[1]) | moe_q5_hb4_(hlo_ >> 4), bl1_) \\
                         + dot4_u8_f32x4_(moe_nib_mask_((Q_)[1] >> 4) | moe_q5_hb4_(hhi_ >> 4), bh1_); \\
                (ACC_) += fp16_to_f32((u16)(H_)[0]) * p_ + fp16_to_f32((u16)((H_)[0] >> 16)) * bsum_; \\
            }} while (0)
            W13D_Q51_ONE_(acc0, h0_c, q0_c);
            W13D_Q51_ONE_(acc1, h1_c, q1_c);
            __builtin_amdgcn_sched_barrier(0);
            W13D_Q51_ONE_(acc2, h2_c, q2_c);
            W13D_Q51_ONE_(acc3, h3_c, q3_c);
            #undef W13D_Q51_ONE_
            o_h += step_o;
        }}"""
        if tname == "q8_0":
            ld_dq = _moe_dlc_grp(lambda fn: (
                f"                d0_c = {fn}_so_b16_(ra0, o_d, sd0); d1_c = {fn}_so_b16_(ra1, o_d, sd1);\n"
                f"                d2_c = {fn}_so_b16_(ra2, o_d, sd2); d3_c = {fn}_so_b16_(ra3, o_d, sd3);\n"
                f"                q0_c = {fn}_b128_(ra0, qo_); q1_c = {fn}_b128_(ra1, qo_);\n"
                f"                q2_c = {fn}_b128_(ra2, qo_); q3_c = {fn}_b128_(ra3, qo_);"
            ), "            ")
            return f"""
        const u32 nblocks = k >> 5;
        const u32 bi_l    = lane >> 1;
        const u32 half    = lane & 1u;
        const u32 sub     = bi_l & 1u;
        const u32 sd0 = uni_u32_(is_soa ? (1024u - ({rl_exprs[0]}) * 60u) : 0u);
        const u32 sd1 = uni_u32_(is_soa ? (1024u - ({rl_exprs[1]}) * 60u) : 0u);
        const u32 sd2 = uni_u32_(is_soa ? (1024u - ({rl_exprs[2]}) * 60u) : 0u);
        const u32 sd3 = uni_u32_(is_soa ? (1024u - ({rl_exprs[3]}) * 60u) : 0u);
        u32 o_d = is_soa ? ((bi_l >> 1) * 1088u + sub * 2u) : (bi_l * 34u);
        const u32 q_delta = (is_soa ? ((bi_l >> 1) * 1088u + sub * 32u + half * 16u) : (bi_l * 34u + 2u + half * 16u)) - o_d;
        const u32 step_o = uni_u32_(is_soa ? 8704u : 544u);
        #pragma clang loop unroll(disable)
        for (u32 b_c = bi_l; b_c < nblocks; b_c += 16u) {{
            u32 qo_ = o_d + q_delta;
            moe_cf32p_t bp_ = bf + b_c * 32u + half * 16u;
            f32x4 v0_ = *(moe_cf32x4p_t)(bp_ + 0u), v1_ = *(moe_cf32x4p_t)(bp_ + 4u);
            f32x4 v2_ = *(moe_cf32x4p_t)(bp_ + 8u), v3_ = *(moe_cf32x4p_t)(bp_ + 12u);
            u16 d0_c, d1_c, d2_c, d3_c;
            u32x4 q0_c, q1_c, q2_c, q3_c;
{ld_dq}
            __builtin_amdgcn_sched_barrier(0);
            float b128_ = 128.0f * (((v0_[0]+v0_[1]+v0_[2]+v0_[3]) + (v1_[0]+v1_[1]+v1_[2]+v1_[3]))
                                  + ((v2_[0]+v2_[1]+v2_[2]+v2_[3]) + (v3_[0]+v3_[1]+v3_[2]+v3_[3])));
            #define W13D_Q8_ONE_(ACC_, D_, Q_) do {{ \\
                float p_ = dot4_u8_f32x4_((Q_)[0] ^ 0x80808080u, v0_) \\
                         + dot4_u8_f32x4_((Q_)[1] ^ 0x80808080u, v1_) \\
                         + dot4_u8_f32x4_((Q_)[2] ^ 0x80808080u, v2_) \\
                         + dot4_u8_f32x4_((Q_)[3] ^ 0x80808080u, v3_); \\
                (ACC_) += fp16_to_f32(D_) * (p_ - b128_); \\
            }} while (0)
            W13D_Q8_ONE_(acc0, d0_c, q0_c);
            W13D_Q8_ONE_(acc1, d1_c, q1_c);
            __builtin_amdgcn_sched_barrier(0);
            W13D_Q8_ONE_(acc2, d2_c, q2_c);
            W13D_Q8_ONE_(acc3, d3_c, q3_c);
            #undef W13D_Q8_ONE_
            o_d += step_o;
        }}"""
        if tname == "q4_0":
            def _ld_q40(sfx, o_e, ind):
                return (
                    f"{ind}u16 d0_{sfx}, d1_{sfx}, d2_{sfx}, d3_{sfx};\n"
                    f"{ind}u32x2 q0_{sfx}, q1_{sfx}, q2_{sfx}, q3_{sfx};\n"
                    f"{ind}u32 _qo_{sfx} = ({o_e}) + q_delta;\n"
                    + _moe_dlc_grp(lambda fn: (
                        f"{ind}    d0_{sfx} = {fn}_so_b16_(ra0, {o_e}, sd0); d1_{sfx} = {fn}_so_b16_(ra1, {o_e}, sd1);\n"
                        f"{ind}    d2_{sfx} = {fn}_so_b16_(ra2, {o_e}, sd2); d3_{sfx} = {fn}_so_b16_(ra3, {o_e}, sd3);\n"
                        f"{ind}    q0_{sfx} = {fn}_b64_(ra0, _qo_{sfx}); q1_{sfx} = {fn}_b64_(ra1, _qo_{sfx});\n"
                        f"{ind}    q2_{sfx} = {fn}_b64_(ra2, _qo_{sfx}); q3_{sfx} = {fn}_b64_(ra3, _qo_{sfx});"
                    ), ind)
                )
            ld_b = """            moe_cf32p_t bp_ = bf + b_c * 32u + half * 8u;
            f32x4 bl0_ = *(moe_cf32x4p_t)(bp_ + 0u),  bl1_ = *(moe_cf32x4p_t)(bp_ + 4u);
            f32x4 bh0_ = *(moe_cf32x4p_t)(bp_ + 16u), bh1_ = *(moe_cf32x4p_t)(bp_ + 20u);"""
            comp = """            float bsum_ = 8.0f * (((bl0_[0] + bl0_[1]) + (bl0_[2] + bl0_[3]))
                                + ((bl1_[0] + bl1_[1]) + (bl1_[2] + bl1_[3]))
                                + ((bh0_[0] + bh0_[1]) + (bh0_[2] + bh0_[3]))
                                + ((bh1_[0] + bh1_[1]) + (bh1_[2] + bh1_[3])));
            #define W13D_Q40_ONE_(ACC_, D_, Q_) do { \\
                float p_ = dot4_u8_f32x4_(moe_nib_mask_((Q_)[0]), bl0_) \\
                         + dot4_u8_f32x4_(moe_nib_mask_((Q_)[0] >> 4), bh0_) \\
                         + dot4_u8_f32x4_(moe_nib_mask_((Q_)[1]), bl1_) \\
                         + dot4_u8_f32x4_(moe_nib_mask_((Q_)[1] >> 4), bh1_); \\
                (ACC_) += fp16_to_f32(D_) * (p_ - bsum_); \\
            } while (0)
            W13D_Q40_ONE_(acc0, d0_c, q0_c);
            W13D_Q40_ONE_(acc1, d1_c, q1_c);
            __builtin_amdgcn_sched_barrier(0);
            W13D_Q40_ONE_(acc2, d2_c, q2_c);
            W13D_Q40_ONE_(acc3, d3_c, q3_c);
            #undef W13D_Q40_ONE_"""
            return f"""
        const u32 nblocks = k >> 5;
        const u32 nsteps  = nblocks >> 4;
        const u32 bi_l    = lane >> 1;
        const u32 half    = lane & 1u;
        const u32 sub     = bi_l & 1u;
        const u32 sd0 = uni_u32_(is_soa ? (512u - ({rl_exprs[0]}) * 28u) : 0u);
        const u32 sd1 = uni_u32_(is_soa ? (512u - ({rl_exprs[1]}) * 28u) : 0u);
        const u32 sd2 = uni_u32_(is_soa ? (512u - ({rl_exprs[2]}) * 28u) : 0u);
        const u32 sd3 = uni_u32_(is_soa ? (512u - ({rl_exprs[3]}) * 28u) : 0u);
        const u32 o_d0    = is_soa ? ((bi_l >> 1) * 576u + sub * 2u) : (bi_l * 18u);
        const u32 q_delta = (is_soa ? ((bi_l >> 1) * 576u + sub * 16u + half * 8u) : (bi_l * 18u + 2u + half * 8u)) - o_d0;
        const u32 step_o  = uni_u32_(is_soa ? 4608u : 288u);
        if (nsteps > 0u) {{
            u32 b_c = bi_l;
            u32 o_c = o_d0;
{_ld_q40("c", "o_c", "            ")}
            #pragma clang loop unroll(disable)
            for (u32 s = 1u; s < nsteps; ++s) {{
                // vmcnt FIFO: B_curr BEFORE A_next -> s_waitcnt vmcnt(8), ZERO stall on A_next!
{ld_b}
                u32 b_n = s * 16u + bi_l;
                u32 o_n = o_c + step_o;
{_ld_q40("n", "o_n", "                ")}
                __builtin_amdgcn_sched_barrier(0);
{comp}
                b_c = b_n; o_c = o_n; d0_c = d0_n; d1_c = d1_n; d2_c = d2_n; d3_c = d3_n;
                q0_c = q0_n; q1_c = q1_n; q2_c = q2_n; q3_c = q3_n;
            }}
            {{
{ld_b}
{comp}
            }}
        }}
        u32 o_t = o_d0 + nsteps * step_o;
        for (u32 b_c = (nsteps << 4) + bi_l; b_c < nblocks; b_c += 16u) {{
{ld_b}
{_ld_q40("c", "o_t", "            ")}
            __builtin_amdgcn_sched_barrier(0);
{comp}
            o_t += step_o;
        }}"""
        # mxfp4
        def _ld_mx4(sfx, o_e, ind):
            return (
                f"{ind}u8 e0_{sfx}, e1_{sfx}, e2_{sfx}, e3_{sfx};\n"
                f"{ind}u32x2 q0_{sfx}, q1_{sfx}, q2_{sfx}, q3_{sfx};\n"
                f"{ind}u32 _qo_{sfx} = ({o_e}) + q_delta;\n"
                + _moe_dlc_grp(lambda fn: (
                    f"{ind}    e0_{sfx} = {fn}_so_b8_(ra0, {o_e}, se0); e1_{sfx} = {fn}_so_b8_(ra1, {o_e}, se1);\n"
                    f"{ind}    e2_{sfx} = {fn}_so_b8_(ra2, {o_e}, se2); e3_{sfx} = {fn}_so_b8_(ra3, {o_e}, se3);\n"
                    f"{ind}    q0_{sfx} = {fn}_b64_(ra0, _qo_{sfx}); q1_{sfx} = {fn}_b64_(ra1, _qo_{sfx});\n"
                    f"{ind}    q2_{sfx} = {fn}_b64_(ra2, _qo_{sfx}); q3_{sfx} = {fn}_b64_(ra3, _qo_{sfx});"
                ), ind)
            )
        ld_b = """            moe_cf32p_t bp_ = bf + b_c * 32u + half * 8u;
            f32x4 bl0_ = *(moe_cf32x4p_t)(bp_ + 0u),  bl1_ = *(moe_cf32x4p_t)(bp_ + 4u);
            f32x4 bh0_ = *(moe_cf32x4p_t)(bp_ + 16u), bh1_ = *(moe_cf32x4p_t)(bp_ + 20u);"""
        if not sparse_b:
            comp = """            #define W13D_MXFP4_ONE_(ACC_, E_, Q_) do { \\
                float s0_ = 0.0f, s1_ = 0.0f; \\
                moe_fp4_dot4_lo_((Q_)[0], bl0_, &s0_, &s1_); \\
                moe_fp4_dot4_hi_((Q_)[0], bh0_, &s0_, &s1_); \\
                moe_fp4_dot4_lo_((Q_)[1], bl1_, &s0_, &s1_); \\
                moe_fp4_dot4_hi_((Q_)[1], bh1_, &s0_, &s1_); \\
                (ACC_) += e8m0_half(E_) * (s0_ + s1_); \\
            } while (0)
            W13D_MXFP4_ONE_(acc0, e0_c, q0_c);
            W13D_MXFP4_ONE_(acc1, e1_c, q1_c);
            __builtin_amdgcn_sched_barrier(0);
            W13D_MXFP4_ONE_(acc2, e2_c, q2_c);
            W13D_MXFP4_ONE_(acc3, e3_c, q3_c);
            #undef W13D_MXFP4_ONE_"""
            return f"""
        const u32 nblocks = k >> 5;
        const u32 bi_l    = lane >> 1;
        const u32 half    = lane & 1u;
        const u32 sub     = bi_l & 1u;
        const u32 se0 = uni_u32_(is_soa ? (128u - ({rl_exprs[0]}) * 30u) : 0u);
        const u32 se1 = uni_u32_(is_soa ? (128u - ({rl_exprs[1]}) * 30u) : 0u);
        const u32 se2 = uni_u32_(is_soa ? (128u - ({rl_exprs[2]}) * 30u) : 0u);
        const u32 se3 = uni_u32_(is_soa ? (128u - ({rl_exprs[3]}) * 30u) : 0u);
        const u32 o_e0    = is_soa ? ((bi_l >> 1) * 136u + sub) : (bi_l * 17u);
        const u32 q_delta = (is_soa ? ((bi_l >> 1) * 136u + sub * 16u + half * 8u) : (bi_l * 17u + 1u + half * 8u)) - o_e0;
        const u32 step_o  = uni_u32_(is_soa ? 1088u : 272u);
        const u32 n_iters = (nblocks + 15u) >> 4;
        if (n_iters > 0u) {{
            // Unified SW-pipelined loop for ALL nblocks (incl. k=768 -> nblocks=24, n_iters=2):
            // OOB-clamp inactive tail lanes to oob_off (num_records <= oob_off) so there is NO
            // divergent branch between B_curr and A_next -> SIInsertWaitcnts emits vmcnt(8), ZERO stall!
            const u32 oob_off = nblocks * (is_soa ? 68u : 17u);
            u32 b_c = bi_l;
            u32 o_c = o_e0;
            u32 _o_c0 = (b_c < nblocks) ? o_c : oob_off;
{_ld_mx4("c", "_o_c0", "            ")}
            #pragma clang loop unroll(disable)
            for (u32 s = 1u; s < n_iters; ++s) {{
                // vmcnt FIFO: B_curr BEFORE A_next -> s_waitcnt vmcnt(8), ZERO stall on A_next!
{ld_b}
                u32 b_n = s * 16u + bi_l;
                u32 o_n = o_c + step_o;
                u32 _o_nm = (b_n < nblocks) ? o_n : oob_off;
{_ld_mx4("n", "_o_nm", "                ")}
                __builtin_amdgcn_sched_barrier(0);
{comp}
                b_c = b_n; o_c = o_n; e0_c = e0_n; e1_c = e1_n; e2_c = e2_n; e3_c = e3_n;
                q0_c = q0_n; q1_c = q1_n; q2_c = q2_n; q3_c = q3_n;
            }}
            if (b_c < nblocks) {{
{ld_b}
{comp}
            }}
        }}"""
        # sparse_b=True (k_moe_down_wsum_m1_mxfp4):
        # - Branchless exact v_perm_b32 FP4 decode (nibble 8 -> +0.0h, identical to moe_regw_dec_fp4_pure_)
        # - probs != nullptr (ffn_down_exps, ~87% exact zeros after ReLU^2):
        #     Coarse skip: per-lane b_any_ before loading ra0..ra3 + wave-uniform ballot_w32(b_any_) == 0u continue
        #     Fine skip:   4-word SGPR masks (nz_bl0_, nz_bh0_, nz_bl1_, nz_bh1_) grouped across all 4 rows
        # - probs == nullptr (ffn_up_exps, dense): ZERO zero-check/branch overhead, SW-pipelined FIFO
        comp_dense = """                #define W13D_MXFP4_ONE_(ACC_, E_, Q_) do { \\
                    float s0_ = 0.0f, s1_ = 0.0f; \\
                    W13D_MXFP4_DOT4_LO_((Q_)[0], bl0_, &s0_, &s1_); \\
                    W13D_MXFP4_DOT4_HI_((Q_)[0], bh0_, &s0_, &s1_); \\
                    W13D_MXFP4_DOT4_LO_((Q_)[1], bl1_, &s0_, &s1_); \\
                    W13D_MXFP4_DOT4_HI_((Q_)[1], bh1_, &s0_, &s1_); \\
                    (ACC_) += e8m0_half(E_) * (s0_ + s1_); \\
                } while (0)
                W13D_MXFP4_ONE_(acc0, e0_c, q0_c);
                W13D_MXFP4_ONE_(acc1, e1_c, q1_c);
                __builtin_amdgcn_sched_barrier(0);
                W13D_MXFP4_ONE_(acc2, e2_c, q2_c);
                W13D_MXFP4_ONE_(acc3, e3_c, q3_c);
                #undef W13D_MXFP4_ONE_"""
        ld_b_d = """                moe_cf32p_t bp_ = bf + b_c * 32u + half * 8u;
                f32x4 bl0_ = *(moe_cf32x4p_t)(bp_ + 0u),  bl1_ = *(moe_cf32x4p_t)(bp_ + 4u);
                f32x4 bh0_ = *(moe_cf32x4p_t)(bp_ + 16u), bh1_ = *(moe_cf32x4p_t)(bp_ + 20u);"""
        ld_mx4_sp = _moe_dlc_grp(lambda fn: (
            f"                        e0_c = {fn}_so_b8_(ra0, o_c, se0); e1_c = {fn}_so_b8_(ra1, o_c, se1);\n"
            f"                        e2_c = {fn}_so_b8_(ra2, o_c, se2); e3_c = {fn}_so_b8_(ra3, o_c, se3);\n"
            f"                        q0_c = {fn}_b64_(ra0, _qo_c); q1_c = {fn}_b64_(ra1, _qo_c);\n"
            f"                        q2_c = {fn}_b64_(ra2, _qo_c); q3_c = {fn}_b64_(ra3, _qo_c);"
        ), "                    ")
        return f"""
        const u32 nblocks = k >> 5;
        const u32 bi_l    = lane >> 1;
        const u32 half    = lane & 1u;
        const u32 sub     = bi_l & 1u;
        const u32 se0 = uni_u32_(is_soa ? (128u - ({rl_exprs[0]}) * 30u) : 0u);
        const u32 se1 = uni_u32_(is_soa ? (128u - ({rl_exprs[1]}) * 30u) : 0u);
        const u32 se2 = uni_u32_(is_soa ? (128u - ({rl_exprs[2]}) * 30u) : 0u);
        const u32 se3 = uni_u32_(is_soa ? (128u - ({rl_exprs[3]}) * 30u) : 0u);
        const u32 o_e0    = is_soa ? ((bi_l >> 1) * 136u + sub) : (bi_l * 17u);
        const u32 q_delta = (is_soa ? ((bi_l >> 1) * 136u + sub * 16u + half * 8u) : (bi_l * 17u + 1u + half * 8u)) - o_e0;
        const u32 step_o  = uni_u32_(is_soa ? 1088u : 272u);
        #define W13D_MXFP4_DOT4_LO_(Q_, V_, S0_, S1_) do {{ \\
            u32 _q = (Q_); \\
            u32 _mag = __builtin_amdgcn_perm(0x4a484644u, 0x42403c00u, _q & 0x07070707u); \\
            u32 _hi4 = _mag | (((_q << 4) & 0x80808080u) & (_mag + 0x7f7f7f7fu)); \\
            u32 _h01 = __builtin_amdgcn_perm(0u, _hi4, 0x010c000cu); \\
            u32 _h23 = __builtin_amdgcn_perm(0u, _hi4, 0x030c020cu); \\
            *(S0_) = moe_fma_mix_lo_(_h01, (V_)[0], *(S0_)); \\
            *(S1_) = moe_fma_mix_hi_(_h01, (V_)[1], *(S1_)); \\
            *(S0_) = moe_fma_mix_lo_(_h23, (V_)[2], *(S0_)); \\
            *(S1_) = moe_fma_mix_hi_(_h23, (V_)[3], *(S1_)); \\
        }} while (0)
        #define W13D_MXFP4_DOT4_HI_(Q_, V_, S0_, S1_) do {{ \\
            u32 _q = (Q_); \\
            u32 _mag = __builtin_amdgcn_perm(0x4a484644u, 0x42403c00u, (_q >> 4) & 0x07070707u); \\
            u32 _hi4 = _mag | ((_q & 0x80808080u) & (_mag + 0x7f7f7f7fu)); \\
            u32 _h01 = __builtin_amdgcn_perm(0u, _hi4, 0x010c000cu); \\
            u32 _h23 = __builtin_amdgcn_perm(0u, _hi4, 0x030c020cu); \\
            *(S0_) = moe_fma_mix_lo_(_h01, (V_)[0], *(S0_)); \\
            *(S1_) = moe_fma_mix_hi_(_h01, (V_)[1], *(S1_)); \\
            *(S0_) = moe_fma_mix_lo_(_h23, (V_)[2], *(S0_)); \\
            *(S1_) = moe_fma_mix_hi_(_h23, (V_)[3], *(S1_)); \\
        }} while (0)
        if (probs) {{
            u32 o_c = o_e0;
            #pragma clang loop unroll(disable)
            for (u32 b_c = bi_l; b_c < nblocks; b_c += 16u) {{
                moe_cf32p_t bp_ = bf + b_c * 32u + half * 8u;
                f32x4 bl0_ = *(moe_cf32x4p_t)(bp_ + 0u),  bl1_ = *(moe_cf32x4p_t)(bp_ + 4u);
                f32x4 bh0_ = *(moe_cf32x4p_t)(bp_ + 16u), bh1_ = *(moe_cf32x4p_t)(bp_ + 20u);
                const bool nz_bl0_ = (((__builtin_bit_cast(u32, bl0_[0]) | __builtin_bit_cast(u32, bl0_[1]))
                                     | (__builtin_bit_cast(u32, bl0_[2]) | __builtin_bit_cast(u32, bl0_[3]))) & 0x7fffffffu) != 0u;
                const bool nz_bl1_ = (((__builtin_bit_cast(u32, bl1_[0]) | __builtin_bit_cast(u32, bl1_[1]))
                                     | (__builtin_bit_cast(u32, bl1_[2]) | __builtin_bit_cast(u32, bl1_[3]))) & 0x7fffffffu) != 0u;
                const bool nz_bh0_ = (((__builtin_bit_cast(u32, bh0_[0]) | __builtin_bit_cast(u32, bh0_[1]))
                                     | (__builtin_bit_cast(u32, bh0_[2]) | __builtin_bit_cast(u32, bh0_[3]))) & 0x7fffffffu) != 0u;
                const bool nz_bh1_ = (((__builtin_bit_cast(u32, bh1_[0]) | __builtin_bit_cast(u32, bh1_[1]))
                                     | (__builtin_bit_cast(u32, bh1_[2]) | __builtin_bit_cast(u32, bh1_[3]))) & 0x7fffffffu) != 0u;
                const bool b_any_ = (nz_bl0_ || nz_bl1_ || nz_bh0_ || nz_bh1_);
                if (__builtin_amdgcn_ballot_w32(b_any_) == 0u) {{
                    o_c += step_o;
                    continue;
                }}
                if (b_any_) {{
                    u8 e0_c, e1_c, e2_c, e3_c;
                    u32x2 q0_c, q1_c, q2_c, q3_c;
                    u32 _qo_c = o_c + q_delta;
{ld_mx4_sp}
                    __builtin_amdgcn_sched_barrier(0);
                    float s0_0 = 0.0f, s1_0 = 0.0f, s0_1 = 0.0f, s1_1 = 0.0f;
                    float s0_2 = 0.0f, s1_2 = 0.0f, s0_3 = 0.0f, s1_3 = 0.0f;
                    if (nz_bl0_) {{
                        W13D_MXFP4_DOT4_LO_(q0_c[0], bl0_, &s0_0, &s1_0);
                        W13D_MXFP4_DOT4_LO_(q1_c[0], bl0_, &s0_1, &s1_1);
                        W13D_MXFP4_DOT4_LO_(q2_c[0], bl0_, &s0_2, &s1_2);
                        W13D_MXFP4_DOT4_LO_(q3_c[0], bl0_, &s0_3, &s1_3);
                    }}
                    if (nz_bh0_) {{
                        W13D_MXFP4_DOT4_HI_(q0_c[0], bh0_, &s0_0, &s1_0);
                        W13D_MXFP4_DOT4_HI_(q1_c[0], bh0_, &s0_1, &s1_1);
                        W13D_MXFP4_DOT4_HI_(q2_c[0], bh0_, &s0_2, &s1_2);
                        W13D_MXFP4_DOT4_HI_(q3_c[0], bh0_, &s0_3, &s1_3);
                    }}
                    if (nz_bl1_) {{
                        W13D_MXFP4_DOT4_LO_(q0_c[1], bl1_, &s0_0, &s1_0);
                        W13D_MXFP4_DOT4_LO_(q1_c[1], bl1_, &s0_1, &s1_1);
                        W13D_MXFP4_DOT4_LO_(q2_c[1], bl1_, &s0_2, &s1_2);
                        W13D_MXFP4_DOT4_LO_(q3_c[1], bl1_, &s0_3, &s1_3);
                    }}
                    if (nz_bh1_) {{
                        W13D_MXFP4_DOT4_HI_(q0_c[1], bh1_, &s0_0, &s1_0);
                        W13D_MXFP4_DOT4_HI_(q1_c[1], bh1_, &s0_1, &s1_1);
                        W13D_MXFP4_DOT4_HI_(q2_c[1], bh1_, &s0_2, &s1_2);
                        W13D_MXFP4_DOT4_HI_(q3_c[1], bh1_, &s0_3, &s1_3);
                    }}
                    acc0 += e8m0_half(e0_c) * (s0_0 + s1_0);
                    acc1 += e8m0_half(e1_c) * (s0_1 + s1_1);
                    acc2 += e8m0_half(e2_c) * (s0_2 + s1_2);
                    acc3 += e8m0_half(e3_c) * (s0_3 + s1_3);
                }}
                o_c += step_o;
            }}
        }} else {{
            const u32 nsteps = nblocks >> 4;
            if (nsteps > 0u) {{
                u32 b_c = bi_l;
                u32 o_c = o_e0;
{_ld_mx4("c", "o_c", "                ")}
                #pragma clang loop unroll(disable)
                for (u32 s = 1u; s < nsteps; ++s) {{
                    // vmcnt FIFO: B_curr BEFORE A_next -> s_waitcnt vmcnt(8), ZERO stall on A_next!
{ld_b_d}
                    u32 b_n = s * 16u + bi_l;
                    u32 o_n = o_c + step_o;
{_ld_mx4("n", "o_n", "                    ")}
                    __builtin_amdgcn_sched_barrier(0);
{comp_dense}
                    b_c = b_n; o_c = o_n; e0_c = e0_n; e1_c = e1_n; e2_c = e2_n; e3_c = e3_n;
                    q0_c = q0_n; q1_c = q1_n; q2_c = q2_n; q3_c = q3_n;
                }}
                {{
{ld_b_d}
{comp_dense}
                }}
            }}
            u32 o_t = o_e0 + nsteps * step_o;
            for (u32 b_c = (nsteps << 4) + bi_l; b_c < nblocks; b_c += 16u) {{
{ld_b_d}
{_ld_mx4("c", "o_t", "                ")}
                __builtin_amdgcn_sched_barrier(0);
{comp_dense}
                o_t += step_o;
            }}
        }}
        #undef W13D_MXFP4_DOT4_LO_
        #undef W13D_MXFP4_DOT4_HI_"""

    rbytes_map = {
        "q4_k": "(k >> 8) * 144u",
        "q5_1": "(k >> 5) * 24u",
        "q8_0": "(k >> 5) * 34u",
        "q4_0": "(k >> 5) * 18u",
        "mxfp4": "(k >> 5) * 17u",
    }

    # =========================================================================
    # 1. DECODE M=1 FUSED MoE GATE + UP + (OPTIONAL BIAS) + ALL-GLU (2 rows/wave = 4 weight rows!)
    # =========================================================================
    core_glu_m1_params = [
        "moe_cptr_t ag", "moe_cptr_t au", "moe_cptr_t b", "moe_ptr_t c",
        "moe_ci32p_t ids", "moe_cptr_t bg", "moe_cptr_t bu",
        "u32 n", "u32 k", "u32 n_slots", "u32 b_ne1", "u32 glu_op",
        "float alpha", "float limit",
        "u64 ids_nb0", "u64 ag_nb1", "u64 ag_nb2", "u64 au_nb1", "u64 au_nb2",
        "u64 b_nb1", "u64 c_nb0", "u64 c_nb1", "u64 bg_nb1", "u64 bu_nb1",
    ]
    for tname in ("q4_k", "q5_1", "q8_0", "mxfp4"):
        for csfx, ld in (("", "moe_ld_rt"),):
            if tname == "q8_0":
                ld_ag = _moe_dlc_grp(lambda fn: (
                    f"                d0_ = {fn}_so_b16_(rg0, o_d, sd0); d1_ = {fn}_so_b16_(rg1, o_d, sd1);\n"
                    f"                d2_ = {fn}_so_b16_(rg2, o_d, sd2); d3_ = {fn}_so_b16_(rg3, o_d, sd3);\n"
                    f"                q0_ = {fn}_b128_(rg0, qo_); q1_ = {fn}_b128_(rg1, qo_);\n"
                    f"                q2_ = {fn}_b128_(rg2, qo_); q3_ = {fn}_b128_(rg3, qo_);"
                ), "            ")
                ld_au = _moe_dlc_grp(lambda fn: (
                    f"                d0_ = {fn}_so_b16_(ru0, o_d, sd0); d1_ = {fn}_so_b16_(ru1, o_d, sd1);\n"
                    f"                d2_ = {fn}_so_b16_(ru2, o_d, sd2); d3_ = {fn}_so_b16_(ru3, o_d, sd3);\n"
                    f"                q0_ = {fn}_b128_(ru0, qo_); q1_ = {fn}_b128_(ru1, qo_);\n"
                    f"                q2_ = {fn}_b128_(ru2, qo_); q3_ = {fn}_b128_(ru3, qo_);"
                ), "            ")
                body = f"""    const u32 lane = LID_X() & 31u;
    const u32 wid  = uni_u32_(LID_X() >> 5);
    const u32 n4   = (n + 3u) >> 2;
    const u64 total = (u64)n4 * n_slots;
    const u64 wave  = (u64)WG_X() * 2u + wid;
    if (wave >= total) return;
    u32 t = uni_u32_((u32)wave);
    const u32 ni0  = uni_u32_((t % n4) * 4u);
    const u32 slot = uni_u32_(t / n4);
    const bool has1 = (ni0 + 1u < n), has2 = (ni0 + 2u < n), has3 = (ni0 + 3u < n);
    const bool use_dlc = (uni_u32_(kfd_slc & 1u) != 0u);
    const bool is_soa  = (uni_u32_(kfd_slc & 2u) != 0u);
    const i32 expert = (i32)uni_u32_((u32)(*(const __attribute__((address_space(1))) i32 *)((moe_cptr_t)ids + (u64)slot * ids_nb0)));
    float g0 = 0.0f, g1 = 0.0f, g2 = 0.0f, g3 = 0.0f;
    float u0 = 0.0f, u1 = 0.0f, u2 = 0.0f, u3 = 0.0f;
    if (expert >= 0) {{
        const u32 rbytes = {rbytes_map["q8_0"]};
        const u32 rb_r   = is_soa ? (rbytes * 16u) : rbytes;
        const u32 rl0    = uni_u32_(ni0 & 15u);
        const u32 rl1    = uni_u32_(has1 ? (rl0 + 1u) : rl0);
        const u32 rl2    = uni_u32_(has2 ? (rl0 + 2u) : rl0);
        const u32 rl3    = uni_u32_(has3 ? (rl0 + 3u) : rl0);
        const u32 ni_base = is_soa ? (ni0 & ~15u) : ni0;
        moe_cptr_t ag0p = ag + (u64)ni_base * ag_nb1 + (u64)(u32)expert * ag_nb2;
        moe_cptr_t au0p = au + (u64)ni_base * au_nb1 + (u64)(u32)expert * au_nb2;
        __amdgpu_buffer_rsrc_t rg0 = moe_buf_rsrc_(is_soa ? (ag0p + rl0 * 64u) : ag0p, is_soa ? (rb_r - rl0 * 64u) : rbytes);
        __amdgpu_buffer_rsrc_t rg1 = moe_buf_rsrc_(is_soa ? (ag0p + rl1 * 64u) : (has1 ? (ag0p + ag_nb1)      : ag0p), is_soa ? (rb_r - rl1 * 64u) : rbytes);
        __amdgpu_buffer_rsrc_t rg2 = moe_buf_rsrc_(is_soa ? (ag0p + rl2 * 64u) : (has2 ? (ag0p + ag_nb1 * 2u) : ag0p), is_soa ? (rb_r - rl2 * 64u) : rbytes);
        __amdgpu_buffer_rsrc_t rg3 = moe_buf_rsrc_(is_soa ? (ag0p + rl3 * 64u) : (has3 ? (ag0p + ag_nb1 * 3u) : ag0p), is_soa ? (rb_r - rl3 * 64u) : rbytes);
        __amdgpu_buffer_rsrc_t ru0 = moe_buf_rsrc_(is_soa ? (au0p + rl0 * 64u) : au0p, is_soa ? (rb_r - rl0 * 64u) : rbytes);
        __amdgpu_buffer_rsrc_t ru1 = moe_buf_rsrc_(is_soa ? (au0p + rl1 * 64u) : (has1 ? (au0p + au_nb1)      : au0p), is_soa ? (rb_r - rl1 * 64u) : rbytes);
        __amdgpu_buffer_rsrc_t ru2 = moe_buf_rsrc_(is_soa ? (au0p + rl2 * 64u) : (has2 ? (au0p + au_nb1 * 2u) : au0p), is_soa ? (rb_r - rl2 * 64u) : rbytes);
        __amdgpu_buffer_rsrc_t ru3 = moe_buf_rsrc_(is_soa ? (au0p + rl3 * 64u) : (has3 ? (au0p + au_nb1 * 3u) : au0p), is_soa ? (rb_r - rl3 * 64u) : rbytes);
        moe_cf32p_t bf = (moe_cf32p_t)(b + (u64)((b_ne1 == 1u) ? 0u : (slot % b_ne1)) * b_nb1);
        const u32 nblocks = k >> 5;
        const u32 bi_l    = lane >> 1;
        const u32 half    = lane & 1u;
        const u32 sub     = bi_l & 1u;
        const u32 sd0 = uni_u32_(is_soa ? (1024u - rl0 * 60u) : 0u);
        const u32 sd1 = uni_u32_(is_soa ? (1024u - rl1 * 60u) : 0u);
        const u32 sd2 = uni_u32_(is_soa ? (1024u - rl2 * 60u) : 0u);
        const u32 sd3 = uni_u32_(is_soa ? (1024u - rl3 * 60u) : 0u);
        u32 o_d = is_soa ? ((bi_l >> 1) * 1088u + sub * 2u) : (bi_l * 34u);
        const u32 q_delta = (is_soa ? ((bi_l >> 1) * 1088u + sub * 32u + half * 16u) : (bi_l * 34u + 2u + half * 16u)) - o_d;
        const u32 step_o = uni_u32_(is_soa ? 8704u : 544u);
        #pragma clang loop unroll(disable)
        for (u32 b_c = bi_l; b_c < nblocks; b_c += 16u) {{
            u32 qo_ = o_d + q_delta;
            moe_cf32p_t bp_ = bf + b_c * 32u + half * 16u;
            f32x4 b0_ = *(moe_cf32x4p_t)(bp_ + 0u), b1_ = *(moe_cf32x4p_t)(bp_ + 4u);
            f32x4 b2_ = *(moe_cf32x4p_t)(bp_ + 8u), b3_ = *(moe_cf32x4p_t)(bp_ + 12u);
            u16 d0_, d1_, d2_, d3_;
            u32x4 q0_, q1_, q2_, q3_;
{ld_ag}
            __builtin_amdgcn_sched_barrier(0);
            float bsum128_ = 128.0f * (((b0_[0]+b0_[1]+b0_[2]+b0_[3]) + (b1_[0]+b1_[1]+b1_[2]+b1_[3]))
                                     + ((b2_[0]+b2_[1]+b2_[2]+b2_[3]) + (b3_[0]+b3_[1]+b3_[2]+b3_[3])));
            #define W13D_Q8_GLU_ONE_(ACC_, D_, Q_) do {{ \\
                float p_ = dot4_u8_f32x4_((Q_)[0] ^ 0x80808080u, b0_) \\
                         + dot4_u8_f32x4_((Q_)[1] ^ 0x80808080u, b1_) \\
                         + dot4_u8_f32x4_((Q_)[2] ^ 0x80808080u, b2_) \\
                         + dot4_u8_f32x4_((Q_)[3] ^ 0x80808080u, b3_); \\
                (ACC_) += fp16_to_f32(D_) * (p_ - bsum128_); \\
            }} while (0)
            W13D_Q8_GLU_ONE_(g0, d0_, q0_);
            W13D_Q8_GLU_ONE_(g1, d1_, q1_);
            __builtin_amdgcn_sched_barrier(0);
            W13D_Q8_GLU_ONE_(g2, d2_, q2_);
            W13D_Q8_GLU_ONE_(g3, d3_, q3_);
{ld_au}
            __builtin_amdgcn_sched_barrier(0);
            W13D_Q8_GLU_ONE_(u0, d0_, q0_);
            W13D_Q8_GLU_ONE_(u1, d1_, q1_);
            __builtin_amdgcn_sched_barrier(0);
            W13D_Q8_GLU_ONE_(u2, d2_, q2_);
            W13D_Q8_GLU_ONE_(u3, d3_, q3_);
            #undef W13D_Q8_GLU_ONE_
            o_d += step_o;
        }}
    }}
    float sg0, sg1, sg2, sg3, su0, su1, su2, su3;
    moe_warp_sum4_dpp_(&sg0, &sg1, &sg2, &sg3, g0, g1, g2, g3);
    moe_warp_sum4_dpp_(&su0, &su1, &su2, &su3, u0, u1, u2, u3);
    if (lane == 0u) {{
        u64 s_off = (u64)slot * c_nb1;
        if (expert >= 0) {{
            if (bg) {{
                moe_cptr_t bgp = bg + (u64)(u32)expert * bg_nb1;
                sg0 += *(moe_cf32p_t)(bgp + (u64)ni0 * 4u);
                if (has1) sg1 += *(moe_cf32p_t)(bgp + (u64)(ni0 + 1u) * 4u);
                if (has2) sg2 += *(moe_cf32p_t)(bgp + (u64)(ni0 + 2u) * 4u);
                if (has3) sg3 += *(moe_cf32p_t)(bgp + (u64)(ni0 + 3u) * 4u);
            }}
            if (bu) {{
                moe_cptr_t bup = bu + (u64)(u32)expert * bu_nb1;
                su0 += *(moe_cf32p_t)(bup + (u64)ni0 * 4u);
                if (has1) su1 += *(moe_cf32p_t)(bup + (u64)(ni0 + 1u) * 4u);
                if (has2) su2 += *(moe_cf32p_t)(bup + (u64)(ni0 + 2u) * 4u);
                if (has3) su3 += *(moe_cf32p_t)(bup + (u64)(ni0 + 3u) * 4u);
            }}
            *(moe_f32p_t)(c + (u64)ni0 * c_nb0 + s_off) = glu_eval_(sg0, su0, glu_op, alpha, limit);
            if (has1) *(moe_f32p_t)(c + (u64)(ni0 + 1u) * c_nb0 + s_off) = glu_eval_(sg1, su1, glu_op, alpha, limit);
            if (has2) *(moe_f32p_t)(c + (u64)(ni0 + 2u) * c_nb0 + s_off) = glu_eval_(sg2, su2, glu_op, alpha, limit);
            if (has3) *(moe_f32p_t)(c + (u64)(ni0 + 3u) * c_nb0 + s_off) = glu_eval_(sg3, su3, glu_op, alpha, limit);
        }} else {{
            float zv = glu_eval_(0.0f, 0.0f, glu_op, alpha, limit);
            *(moe_f32p_t)(c + (u64)ni0 * c_nb0 + s_off) = zv;
            if (has1) *(moe_f32p_t)(c + (u64)(ni0 + 1u) * c_nb0 + s_off) = zv;
            if (has2) *(moe_f32p_t)(c + (u64)(ni0 + 2u) * c_nb0 + s_off) = zv;
            if (has3) *(moe_f32p_t)(c + (u64)(ni0 + 3u) * c_nb0 + s_off) = zv;
        }}
    }}
"""
                out.append(emit_kernel(f"k_moe_glu_m1_{tname}", core_glu_m1_params + ["u32 kfd_slc"], body, occ_64_w12))
                continue
            body = f"""    const u32 lane = LID_X() & 31u;
    const u32 wid  = uni_u32_(LID_X() >> 5);
    const u32 n2   = (n + 1u) >> 1;
    const u64 total = (u64)n2 * n_slots;
    const u64 wave  = (u64)WG_X() * 2u + wid;
    if (wave >= total) return;
    u32 t = uni_u32_((u32)wave);
    const u32 ni0  = uni_u32_((t % n2) * 2u);
    const u32 slot = uni_u32_(t / n2);
    const u32 ni1  = ni0 + 1u;
    const bool has1 = (ni1 < n);
    const bool use_dlc = (uni_u32_(kfd_slc & 1u) != 0u);
    const bool is_soa  = (uni_u32_(kfd_slc & 2u) != 0u);
    const i32 expert = (i32)uni_u32_((u32)(*(const __attribute__((address_space(1))) i32 *)((moe_cptr_t)ids + (u64)slot * ids_nb0)));
    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    if (expert >= 0) {{
        const u32 rbytes = {rbytes_map[tname]};
        const u32 rl0 = uni_u32_(ni0 & {3 if tname == "mxfp4" else 15}u);
        const u32 rl1 = uni_u32_(has1 ? (rl0 + 1u) : rl0);
        const u32 qst = {128 if tname == "q4_k" else (64 if tname == "q8_0" else 32)}u;
        const u32 ni_base = is_soa ? (ni0 & ~{3 if tname == "mxfp4" else 15}u) : ni0;
        const u32 rb_r = is_soa ? (rbytes * {4 if tname == "mxfp4" else 16}u) : rbytes;
        moe_cptr_t g0p = ag + (u64)ni_base * ag_nb1 + (u64)(u32)expert * ag_nb2;
        moe_cptr_t u0p = au + (u64)ni_base * au_nb1 + (u64)(u32)expert * au_nb2;
        __amdgpu_buffer_rsrc_t ra0 = moe_buf_rsrc_(is_soa ? (g0p + rl0 * qst) : g0p, is_soa ? (rb_r - rl0 * qst) : rbytes);
        __amdgpu_buffer_rsrc_t ra1 = moe_buf_rsrc_(is_soa ? (g0p + rl1 * qst) : (has1 ? (g0p + ag_nb1) : g0p), is_soa ? (rb_r - rl1 * qst) : rbytes);
        __amdgpu_buffer_rsrc_t ra2 = moe_buf_rsrc_(is_soa ? (u0p + rl0 * qst) : u0p, is_soa ? (rb_r - rl0 * qst) : rbytes);
        __amdgpu_buffer_rsrc_t ra3 = moe_buf_rsrc_(is_soa ? (u0p + rl1 * qst) : (has1 ? (u0p + au_nb1) : u0p), is_soa ? (rb_r - rl1 * qst) : rbytes);
        moe_cf32p_t bf = (moe_cf32p_t)(b + (u64)((b_ne1 == 1u) ? 0u : (slot % b_ne1)) * b_nb1);
{m1_r4_inner(tname, ld, ("rl0", "rl1", "rl0", "rl1"))}
    }}
    float sg0, sg1, su0, su1;
    moe_warp_sum4_dpp_(&sg0, &sg1, &su0, &su1, acc0, acc1, acc2, acc3);
    if (lane == 0u) {{
        u64 s_off = (u64)slot * c_nb1;
        if (expert >= 0) {{
            if (bg) {{
                moe_cptr_t bgp = bg + (u64)(u32)expert * bg_nb1;
                sg0 += *(moe_cf32p_t)(bgp + (u64)ni0 * 4u);
                if (has1) sg1 += *(moe_cf32p_t)(bgp + (u64)ni1 * 4u);
            }}
            if (bu) {{
                moe_cptr_t bup = bu + (u64)(u32)expert * bu_nb1;
                su0 += *(moe_cf32p_t)(bup + (u64)ni0 * 4u);
                if (has1) su1 += *(moe_cf32p_t)(bup + (u64)ni1 * 4u);
            }}
            *(moe_f32p_t)(c + (u64)ni0 * c_nb0 + s_off) = glu_eval_(sg0, su0, glu_op, alpha, limit);
            if (has1) *(moe_f32p_t)(c + (u64)ni1 * c_nb0 + s_off) = glu_eval_(sg1, su1, glu_op, alpha, limit);
        }} else {{
            float zv = glu_eval_(0.0f, 0.0f, glu_op, alpha, limit);
            *(moe_f32p_t)(c + (u64)ni0 * c_nb0 + s_off) = zv;
            if (has1) *(moe_f32p_t)(c + (u64)ni1 * c_nb0 + s_off) = zv;
        }}
    }}
"""
            out.append(emit_kernel(f"k_moe_glu_m1_{tname}", core_glu_m1_params + ["u32 kfd_slc"], body,
                                   occ_64_w16 if tname in ("q8_0", "q5_1") else occ_64_w12))

    # =========================================================================
    # 2. SMALL-BATCH M=2..8 EXPERT-DEDUP FUSED MoE GATE + UP + (BIAS) + ALL-GLU
    # =========================================================================
    core_glu_m4_params = [
        "moe_cptr_t ag", "moe_cptr_t au", "moe_cptr_t b", "moe_ptr_t c",
        "moe_cu32p_t tasks_buf", "moe_cptr_t bg", "moe_cptr_t bu",
        "u32 n", "u32 k", "u32 b_ne1", "u32 glu_op", "float alpha", "float limit",
        "u64 ag_nb1", "u64 ag_nb2", "u64 au_nb1", "u64 au_nb2",
        "u64 b_nb1", "u64 b_nb2", "u64 c_nb0", "u64 c_nb1", "u64 c_nb2",
        "u64 bg_nb1", "u64 bu_nb1",
    ]
    pair_ptrs_w13d = r"""
    const u32 t0_ = p0 >> 16, s0_ = p0 & 0xffffu;
    const u32 t1_ = p1 >> 16, s1_ = p1 & 0xffffu;
    const u32 t2_ = p2 >> 16, s2_ = p2 & 0xffffu;
    const u32 t3_ = p3 >> 16, s3_ = p3 & 0xffffu;
    moe_cf32p_t bp0 = (moe_cf32p_t)(b + (u64)((b_ne1 == 1u) ? 0u : (s0_ % b_ne1)) * b_nb1 + (u64)t0_ * b_nb2);
    moe_cf32p_t bp1 = (moe_cf32p_t)(b + (u64)((b_ne1 == 1u) ? 0u : (s1_ % b_ne1)) * b_nb1 + (u64)t1_ * b_nb2);
    moe_cf32p_t bp2 = (moe_cf32p_t)(b + (u64)((b_ne1 == 1u) ? 0u : (s2_ % b_ne1)) * b_nb1 + (u64)t2_ * b_nb2);
    moe_cf32p_t bp3 = (moe_cf32p_t)(b + (u64)((b_ne1 == 1u) ? 0u : (s3_ % b_ne1)) * b_nb1 + (u64)t3_ * b_nb2);
"""

    def m4_glu_loop(tname, ld, is_multi):
        # cnt==1: 1-step SW-pipelined with B-before-A_next FIFO + grouped use_dlc (full FP32)
        # cnt>=2: dequant weights ONCE into f16x2 + v_dot2_f32_f16 across all 4 tokens (<=96 VGPRs!)
        if tname == "q4_k":
            if not is_multi:
                def _ld_q4k_gu(sfx, o_e, ind):
                    return (
                        f"{ind}u32x4 hg_{sfx}, qg_{sfx}, hu_{sfx}, qu_{sfx};\n"
                        f"{ind}u32 _qo_{sfx} = ({o_e}) + q_off;\n"
                        + _moe_dlc_grp(lambda fn: (
                            f"{ind}    hg_{sfx} = {fn}_so_b128_(rg, {o_e}, soff_h); qg_{sfx} = {fn}_so_b128_(rg, _qo_{sfx}, soff_q);\n"
                            f"{ind}    hu_{sfx} = {fn}_so_b128_(ru, {o_e}, soff_h); qu_{sfx} = {fn}_so_b128_(ru, _qo_{sfx}, soff_q);"
                        ), ind)
                    )
                ld_b1 = """                u32 kb_ = i_c * 256u + b_off;
                f32x4 bl0_ = *(moe_cf32x4p_t)(bp0 + kb_),       bl1_ = *(moe_cf32x4p_t)(bp0 + kb_ + 4u);
                f32x4 bl2_ = *(moe_cf32x4p_t)(bp0 + kb_ + 8u),  bl3_ = *(moe_cf32x4p_t)(bp0 + kb_ + 12u);
                f32x4 bh0_ = *(moe_cf32x4p_t)(bp0 + kb_ + 32u), bh1_ = *(moe_cf32x4p_t)(bp0 + kb_ + 36u);
                f32x4 bh2_ = *(moe_cf32x4p_t)(bp0 + kb_ + 40u), bh3_ = *(moe_cf32x4p_t)(bp0 + kb_ + 44u);"""
                comp1 = """                u32 gsc0_, gsc1_, gm0_, gm1_, usc0_, usc1_, um0_, um1_;
                if (is_soa) {
                    u32 soa_sh_ = (0u - (chunk << 3)) & 31u;
                    u32 ghi_ = (chunk >= 2u) ? hg_c[3] : hg_c[2];
                    u32 glo_ = (chunk < 2u) ? hg_c[1] : ((chunk == 2u) ? hg_c[2] : hg_c[3]);
                    u32 gpk_ = __builtin_amdgcn_alignbit(ghi_, glo_, soa_sh_);
                    gsc0_ = gpk_ & 63u; gm0_ = (gpk_ >> 6u) & 63u; gsc1_ = (gpk_ >> 12u) & 63u; gm1_ = (gpk_ >> 18u) & 63u;
                    u32 uhi_ = (chunk >= 2u) ? hu_c[3] : hu_c[2];
                    u32 ulo_ = (chunk < 2u) ? hu_c[1] : ((chunk == 2u) ? hu_c[2] : hu_c[3]);
                    u32 upk_ = __builtin_amdgcn_alignbit(uhi_, ulo_, soa_sh_);
                    usc0_ = upk_ & 63u; um0_ = (upk_ >> 6u) & 63u; usc1_ = (upk_ >> 12u) & 63u; um1_ = (upk_ >> 18u) & 63u;
                } else {
                    w12_mall_unpack_q45_scales_(hg_c[1], hg_c[2], hg_c[3], chunk, sc_sh, &gsc0_, &gsc1_, &gm0_, &gm1_);
                    w12_mall_unpack_q45_scales_(hu_c[1], hu_c[2], hu_c[3], chunk, sc_sh, &usc0_, &usc1_, &um0_, &um1_);
                }
                float gd_ = fp16_to_f32((u16)hg_c[0]), gdm_ = -fp16_to_f32((u16)(hg_c[0] >> 16));
                float ud_ = fp16_to_f32((u16)hu_c[0]), udm_ = -fp16_to_f32((u16)(hu_c[0] >> 16));
                float bls_ = ((bl0_[0]+bl0_[1])+(bl0_[2]+bl0_[3])) + ((bl1_[0]+bl1_[1])+(bl1_[2]+bl1_[3]))
                           + ((bl2_[0]+bl2_[1])+(bl2_[2]+bl2_[3])) + ((bl3_[0]+bl3_[1])+(bl3_[2]+bl3_[3]));
                float gls_ = dot4_u8_f32x4_(moe_nib_mask_(qg_c[0]), bl0_) + dot4_u8_f32x4_(moe_nib_mask_(qg_c[1]), bl1_)
                           + dot4_u8_f32x4_(moe_nib_mask_(qg_c[2]), bl2_) + dot4_u8_f32x4_(moe_nib_mask_(qg_c[3]), bl3_);
                float uls_ = dot4_u8_f32x4_(moe_nib_mask_(qu_c[0]), bl0_) + dot4_u8_f32x4_(moe_nib_mask_(qu_c[1]), bl1_)
                           + dot4_u8_f32x4_(moe_nib_mask_(qu_c[2]), bl2_) + dot4_u8_f32x4_(moe_nib_mask_(qu_c[3]), bl3_);
                g0 += (gd_ * (float)gsc0_) * gls_ + (gdm_ * (float)gm0_) * bls_;
                u0 += (ud_ * (float)usc0_) * uls_ + (udm_ * (float)um0_) * bls_;
                __builtin_amdgcn_sched_barrier(0);
                float bhs_ = ((bh0_[0]+bh0_[1])+(bh0_[2]+bh0_[3])) + ((bh1_[0]+bh1_[1])+(bh1_[2]+bh1_[3]))
                           + ((bh2_[0]+bh2_[1])+(bh2_[2]+bh2_[3])) + ((bh3_[0]+bh3_[1])+(bh3_[2]+bh3_[3]));
                float ghs_ = dot4_u8_f32x4_(moe_nib_mask_(qg_c[0]>>4), bh0_) + dot4_u8_f32x4_(moe_nib_mask_(qg_c[1]>>4), bh1_)
                           + dot4_u8_f32x4_(moe_nib_mask_(qg_c[2]>>4), bh2_) + dot4_u8_f32x4_(moe_nib_mask_(qg_c[3]>>4), bh3_);
                float uhs_ = dot4_u8_f32x4_(moe_nib_mask_(qu_c[0]>>4), bh0_) + dot4_u8_f32x4_(moe_nib_mask_(qu_c[1]>>4), bh1_)
                           + dot4_u8_f32x4_(moe_nib_mask_(qu_c[2]>>4), bh2_) + dot4_u8_f32x4_(moe_nib_mask_(qu_c[3]>>4), bh3_);
                g0 += (gd_ * (float)gsc1_) * ghs_ + (gdm_ * (float)gm1_) * bhs_;
                u0 += (ud_ * (float)usc1_) * uhs_ + (udm_ * (float)um1_) * bhs_;"""
                return f"""
        const u32 nblocks = k >> 8;
        const u32 nsteps  = nblocks >> 2;
        const u32 sb = lane >> 3, g = lane & 7u, chunk = g >> 1, half = g & 1u;
        const u32 sc_sh = (chunk & 1u) * 16u;
        const u32 q_off = chunk * 32u + half * 16u;
        const u32 b_off = chunk * 64u + half * 16u;
        const u32 soff_h = uni_u32_(is_soa ? (2048u + rl * 16u) : 0u);
        const u32 soff_q = uni_u32_(is_soa ? (rl * 128u) : 16u);
        const u32 stride = uni_u32_(is_soa ? 2304u : 144u);
        const u32 step_o = uni_u32_(is_soa ? 9216u : 576u);
        const u32 rb_r   = nblocks * stride;
        __amdgpu_buffer_rsrc_t rg = moe_buf_rsrc_(ag + (u64)ni_base * ag_nb1 + (u64)(u32)expert * ag_nb2, rb_r);
        __amdgpu_buffer_rsrc_t ru = moe_buf_rsrc_(au + (u64)ni_base * au_nb1 + (u64)(u32)expert * au_nb2, rb_r);
        if (nsteps > 0u) {{
            u32 i_c = sb, o_c = i_c * stride;
{_ld_q4k_gu("c", "o_c", "            ")}
            #pragma clang loop unroll(disable)
            for (u32 s = 1u; s < nsteps; ++s) {{
{ld_b1}
                u32 i_n = s * 4u + sb, o_n = o_c + step_o;
{_ld_q4k_gu("n", "o_n", "                ")}
                __builtin_amdgcn_sched_barrier(0);
{comp1}
                i_c = i_n; o_c = o_n; hg_c = hg_n; qg_c = qg_n; hu_c = hu_n; qu_c = qu_n;
            }}
            {{
{ld_b1}
                __builtin_amdgcn_sched_barrier(0);
{comp1}
            }}
        }}
        {{
            u32 i_c = (nsteps << 2) + sb;
            if (i_c < nblocks) {{
                u32 o_c = i_c * stride;
{ld_b1}
{_ld_q4k_gu("c", "o_c", "                ")}
                __builtin_amdgcn_sched_barrier(0);
{comp1}
            }}
        }}"""
            # cnt >= 2: single grouped use_dlc burst + two-pass LOW/HIGH dequant-ONCE + v_dot2_f32_f16 (<=85 VGPRs!)
            ld_hq = _moe_dlc_grp(lambda fn: (
                f"                hg = {fn}_so_b128_(rg, o0, soff_h); qg = {fn}_so_b128_(rg, qo_, soff_q);\n"
                f"                hu = {fn}_so_b128_(ru, o0, soff_h); qu = {fn}_so_b128_(ru, qo_, soff_q);"
            ), "            ")
            return f"""
        const u32 nblocks = k >> 8;
        const u32 sb = lane >> 3, g = lane & 7u, chunk = g >> 1, half = g & 1u;
        const u32 sc_sh = (chunk & 1u) * 16u;
        const u32 q_off = chunk * 32u + half * 16u;
        const u32 b_off = chunk * 64u + half * 16u;
        const u32 soff_h = uni_u32_(is_soa ? (2048u + rl * 16u) : 0u);
        const u32 soff_q = uni_u32_(is_soa ? (rl * 128u) : 16u);
        const u32 stride = uni_u32_(is_soa ? 2304u : 144u);
        const u32 step_o = uni_u32_(is_soa ? 9216u : 576u);
        const u32 rb_r   = nblocks * stride;
        const f16x2 nb_ = {{(f16)-1024.0f, (f16)-1024.0f}};
        __amdgpu_buffer_rsrc_t rg = moe_buf_rsrc_(ag + (u64)ni_base * ag_nb1 + (u64)(u32)expert * ag_nb2, rb_r);
        __amdgpu_buffer_rsrc_t ru = moe_buf_rsrc_(au + (u64)ni_base * au_nb1 + (u64)(u32)expert * au_nb2, rb_r);
        u32 o0 = sb * stride;
        #pragma clang loop unroll(disable)
        for (u32 i0 = sb; i0 < nblocks; i0 += 4u) {{
            u32 qo_ = o0 + q_off, kb = i0 * 256u + b_off;
            // Issue w=0 LOW B BEFORE single grouped DRAM hg, qg, hu, qu burst!
            f32x4 b0_ = *(moe_cf32x4p_t)(bp0 + kb), b1_ = *(moe_cf32x4p_t)(bp1 + kb);
            f32x4 b2_ = *(moe_cf32x4p_t)(bp2 + kb), b3_ = *(moe_cf32x4p_t)(bp3 + kb);
            u32x4 qg, qu, hg, hu;
{ld_hq}
            __builtin_amdgcn_sched_barrier(0);
            float gl0_=0, gl1_=0, gl2_=0, gl3_=0, ul0_=0, ul1_=0, ul2_=0, ul3_=0;
            float bs0_=0, bs1_=0, bs2_=0, bs3_=0;
            #define M4G_Q4K_W_(QGW_, QUW_, B0_, B1_, B2_, B3_) do {{ \\
                bs0_ += ((B0_)[0]+(B0_)[1])+((B0_)[2]+(B0_)[3]); bs1_ += ((B1_)[0]+(B1_)[1])+((B1_)[2]+(B1_)[3]); \\
                bs2_ += ((B2_)[0]+(B2_)[1])+((B2_)[2]+(B2_)[3]); bs3_ += ((B3_)[0]+(B3_)[1])+((B3_)[2]+(B3_)[3]); \\
                u32 b0a_=moe_pk_f16_((B0_)[0],(B0_)[1]), b0b_=moe_pk_f16_((B0_)[2],(B0_)[3]); \\
                u32 b1a_=moe_pk_f16_((B1_)[0],(B1_)[1]), b1b_=moe_pk_f16_((B1_)[2],(B1_)[3]); \\
                u32 b2a_=moe_pk_f16_((B2_)[0],(B2_)[1]), b2b_=moe_pk_f16_((B2_)[2],(B2_)[3]); \\
                u32 b3a_=moe_pk_f16_((B3_)[0],(B3_)[1]), b3b_=moe_pk_f16_((B3_)[2],(B3_)[3]); \\
                u32 wa_, wb_; \\
                moe_u8x4_f16x2_((QGW_), nb_, &wa_, &wb_); \\
                gl0_=moe_dot2_(wa_,b0a_,gl0_); gl0_=moe_dot2_(wb_,b0b_,gl0_); \\
                gl1_=moe_dot2_(wa_,b1a_,gl1_); gl1_=moe_dot2_(wb_,b1b_,gl1_); \\
                gl2_=moe_dot2_(wa_,b2a_,gl2_); gl2_=moe_dot2_(wb_,b2b_,gl2_); \\
                gl3_=moe_dot2_(wa_,b3a_,gl3_); gl3_=moe_dot2_(wb_,b3b_,gl3_); \\
                moe_u8x4_f16x2_((QUW_), nb_, &wa_, &wb_); \\
                ul0_=moe_dot2_(wa_,b0a_,ul0_); ul0_=moe_dot2_(wb_,b0b_,ul0_); \\
                ul1_=moe_dot2_(wa_,b1a_,ul1_); ul1_=moe_dot2_(wb_,b1b_,ul1_); \\
                ul2_=moe_dot2_(wa_,b2a_,ul2_); ul2_=moe_dot2_(wb_,b2b_,ul2_); \\
                ul3_=moe_dot2_(wa_,b3a_,ul3_); ul3_=moe_dot2_(wb_,b3b_,ul3_); \\
                __builtin_amdgcn_sched_barrier(0); \\
            }} while (0)
            M4G_Q4K_W_(qg[0] & 0x0f0f0f0fu, qu[0] & 0x0f0f0f0fu, b0_, b1_, b2_, b3_);
            #pragma unroll
            for (u32 w_ = 1u; w_ < 4u; ++w_) {{
                u32 kw_ = kb + w_ * 4u;
                f32x4 w0_=*(moe_cf32x4p_t)(bp0+kw_), w1_=*(moe_cf32x4p_t)(bp1+kw_);
                f32x4 w2_=*(moe_cf32x4p_t)(bp2+kw_), w3_=*(moe_cf32x4p_t)(bp3+kw_);
                __builtin_amdgcn_sched_barrier(0);
                M4G_Q4K_W_(qg[w_] & 0x0f0f0f0fu, qu[w_] & 0x0f0f0f0fu, w0_, w1_, w2_, w3_);
            }}
            u32 gsc0_, gsc1_, gm0_, gm1_, usc0_, usc1_, um0_, um1_;
            if (is_soa) {{
                u32 soa_sh_ = (0u - (chunk << 3)) & 31u;
                u32 ghi_ = (chunk >= 2u) ? hg[3] : hg[2];
                u32 glo_ = (chunk < 2u) ? hg[1] : ((chunk == 2u) ? hg[2] : hg[3]);
                u32 gpk_ = __builtin_amdgcn_alignbit(ghi_, glo_, soa_sh_);
                gsc0_ = gpk_ & 63u; gm0_ = (gpk_ >> 6u) & 63u; gsc1_ = (gpk_ >> 12u) & 63u; gm1_ = (gpk_ >> 18u) & 63u;
                u32 uhi_ = (chunk >= 2u) ? hu[3] : hu[2];
                u32 ulo_ = (chunk < 2u) ? hu[1] : ((chunk == 2u) ? hu[2] : hu[3]);
                u32 upk_ = __builtin_amdgcn_alignbit(uhi_, ulo_, soa_sh_);
                usc0_ = upk_ & 63u; um0_ = (upk_ >> 6u) & 63u; usc1_ = (upk_ >> 12u) & 63u; um1_ = (upk_ >> 18u) & 63u;
            }} else {{
                w12_mall_unpack_q45_scales_(hg[1], hg[2], hg[3], chunk, sc_sh, &gsc0_, &gsc1_, &gm0_, &gm1_);
                w12_mall_unpack_q45_scales_(hu[1], hu[2], hu[3], chunk, sc_sh, &usc0_, &usc1_, &um0_, &um1_);
            }}
            float gd_ = fp16_to_f32((u16)hg[0]), gdm_ = -fp16_to_f32((u16)(hg[0] >> 16));
            float ud_ = fp16_to_f32((u16)hu[0]), udm_ = -fp16_to_f32((u16)(hu[0] >> 16));
            {{
                float gd0_=gd_*(float)gsc0_, gn0_=gdm_*(float)gm0_, ud0_=ud_*(float)usc0_, un0_=udm_*(float)um0_;
                g0 += gd0_*gl0_ + gn0_*bs0_; g1 += gd0_*gl1_ + gn0_*bs1_; g2 += gd0_*gl2_ + gn0_*bs2_; g3 += gd0_*gl3_ + gn0_*bs3_;
                u0 += ud0_*ul0_ + un0_*bs0_; u1 += ud0_*ul1_ + un0_*bs1_; u2 += ud0_*ul2_ + un0_*bs2_; u3 += ud0_*ul3_ + un0_*bs3_;
            }}
            gl0_=0; gl1_=0; gl2_=0; gl3_=0; ul0_=0; ul1_=0; ul2_=0; ul3_=0; bs0_=0; bs1_=0; bs2_=0; bs3_=0;
            __builtin_amdgcn_sched_barrier(0);
            #pragma unroll
            for (u32 w_ = 0u; w_ < 4u; ++w_) {{
                u32 kw_ = kb + 32u + w_ * 4u;
                f32x4 w0_=*(moe_cf32x4p_t)(bp0+kw_), w1_=*(moe_cf32x4p_t)(bp1+kw_);
                f32x4 w2_=*(moe_cf32x4p_t)(bp2+kw_), w3_=*(moe_cf32x4p_t)(bp3+kw_);
                __builtin_amdgcn_sched_barrier(0);
                M4G_Q4K_W_((qg[w_] >> 4) & 0x0f0f0f0fu, (qu[w_] >> 4) & 0x0f0f0f0fu, w0_, w1_, w2_, w3_);
            }}
            #undef M4G_Q4K_W_
            {{
                float gd1_=gd_*(float)gsc1_, gn1_=gdm_*(float)gm1_, ud1_=ud_*(float)usc1_, un1_=udm_*(float)um1_;
                g0 += gd1_*gl0_ + gn1_*bs0_; g1 += gd1_*gl1_ + gn1_*bs1_; g2 += gd1_*gl2_ + gn1_*bs2_; g3 += gd1_*gl3_ + gn1_*bs3_;
                u0 += ud1_*ul0_ + un1_*bs0_; u1 += ud1_*ul1_ + un1_*bs1_; u2 += ud1_*ul2_ + un1_*bs2_; u3 += ud1_*ul3_ + un1_*bs3_;
            }}
            o0 += step_o;
        }}"""

        if tname == "q5_1":
            def _ld_q51_gu(sfx, o_e, ind):
                return (
                    f"{ind}u32x2 hg_{sfx}, qg_{sfx}, hu_{sfx}, qu_{sfx};\n"
                    f"{ind}u32 _qo_{sfx} = ({o_e}) + q_delta;\n"
                    + _moe_dlc_grp(lambda fn: (
                        f"{ind}    hg_{sfx} = {fn}_so_b64_(rg, {o_e}, soff_h); qg_{sfx} = {fn}_so_b64_(rg, _qo_{sfx}, soff_q);\n"
                        f"{ind}    hu_{sfx} = {fn}_so_b64_(ru, {o_e}, soff_h); qu_{sfx} = {fn}_so_b64_(ru, _qo_{sfx}, soff_q);"
                    ), ind)
                )
            if not is_multi:
                ld_b1 = """                u32 kb_ = b_c * 32u + half * 8u;
                f32x4 bl0_ = *(moe_cf32x4p_t)(bp0 + kb_),       bl1_ = *(moe_cf32x4p_t)(bp0 + kb_ + 4u);
                f32x4 bh0_ = *(moe_cf32x4p_t)(bp0 + kb_ + 16u), bh1_ = *(moe_cf32x4p_t)(bp0 + kb_ + 20u);"""
                comp1 = """                float bsum_ = ((bl0_[0]+bl0_[1])+(bl0_[2]+bl0_[3])) + ((bl1_[0]+bl1_[1])+(bl1_[2]+bl1_[3]))
                            + ((bh0_[0]+bh0_[1])+(bh0_[2]+bh0_[3])) + ((bh1_[0]+bh1_[1])+(bh1_[2]+bh1_[3]));
                u32 ghlo_ = hg_c[1] >> qh_lo, ghhi_ = hg_c[1] >> qh_hi;
                u32 uhlo_ = hu_c[1] >> qh_lo, uhhi_ = hu_c[1] >> qh_hi;
                g0 += fp16_to_f32((u16)hg_c[0]) * (dot4_u8_f32x4_(moe_nib_mask_(qg_c[0])|moe_q5_hb4_(ghlo_), bl0_)
                    + dot4_u8_f32x4_(moe_nib_mask_(qg_c[0]>>4)|moe_q5_hb4_(ghhi_), bh0_)
                    + dot4_u8_f32x4_(moe_nib_mask_(qg_c[1])|moe_q5_hb4_(ghlo_>>4), bl1_)
                    + dot4_u8_f32x4_(moe_nib_mask_(qg_c[1]>>4)|moe_q5_hb4_(ghhi_>>4), bh1_)) + fp16_to_f32((u16)(hg_c[0]>>16)) * bsum_;
                u0 += fp16_to_f32((u16)hu_c[0]) * (dot4_u8_f32x4_(moe_nib_mask_(qu_c[0])|moe_q5_hb4_(uhlo_), bl0_)
                    + dot4_u8_f32x4_(moe_nib_mask_(qu_c[0]>>4)|moe_q5_hb4_(uhhi_), bh0_)
                    + dot4_u8_f32x4_(moe_nib_mask_(qu_c[1])|moe_q5_hb4_(uhlo_>>4), bl1_)
                    + dot4_u8_f32x4_(moe_nib_mask_(qu_c[1]>>4)|moe_q5_hb4_(uhhi_>>4), bh1_)) + fp16_to_f32((u16)(hu_c[0]>>16)) * bsum_;"""
                return f"""
        const u32 nblocks = k >> 5, nsteps = nblocks >> 4;
        const u32 bi_l = lane >> 1, half = lane & 1u, sub = bi_l & 1u;
        const u32 soff_h  = uni_u32_(is_soa ? (512u + rl * 16u) : 0u);
        const u32 soff_q  = uni_u32_(is_soa ? (rl * 32u) : 8u);
        const u32 o_h0    = is_soa ? ((bi_l >> 1) * 768u + sub * 8u) : (bi_l * 24u);
        const u32 q_delta = is_soa ? (sub * 8u + half * 8u) : (half * 8u);
        const u32 step_o  = uni_u32_(is_soa ? 6144u : 384u);
        const u32 rb_r    = nblocks * uni_u32_(is_soa ? 384u : 24u);
        const u32 qh_lo = half * 8u, qh_hi = 16u + half * 8u;
        __amdgpu_buffer_rsrc_t rg = moe_buf_rsrc_(ag + (u64)ni_base * ag_nb1 + (u64)(u32)expert * ag_nb2, rb_r);
        __amdgpu_buffer_rsrc_t ru = moe_buf_rsrc_(au + (u64)ni_base * au_nb1 + (u64)(u32)expert * au_nb2, rb_r);
        if (nsteps > 0u) {{
            u32 b_c = bi_l, o_c = o_h0;
{_ld_q51_gu("c", "o_c", "            ")}
            #pragma clang loop unroll(disable)
            for (u32 s = 1u; s < nsteps; ++s) {{
{ld_b1}
                u32 b_n = s * 16u + bi_l, o_n = o_c + step_o;
{_ld_q51_gu("n", "o_n", "                ")}
                __builtin_amdgcn_sched_barrier(0);
{comp1}
                b_c = b_n; o_c = o_n; hg_c = hg_n; qg_c = qg_n; hu_c = hu_n; qu_c = qu_n;
            }}
            {{
{ld_b1}
                __builtin_amdgcn_sched_barrier(0);
{comp1}
            }}
        }}
        u32 o_t = o_h0 + nsteps * step_o;
        for (u32 b_c = (nsteps << 4) + bi_l; b_c < nblocks; b_c += 16u) {{
{ld_b1}
{_ld_q51_gu("c", "o_t", "            ")}
            __builtin_amdgcn_sched_barrier(0);
{comp1}
            o_t += step_o;
        }}"""
            return f"""
        const u32 nblocks = k >> 5;
        const u32 bi_l = lane >> 1, half = lane & 1u, sub = bi_l & 1u;
        const u32 soff_h  = uni_u32_(is_soa ? (512u + rl * 16u) : 0u);
        const u32 soff_q  = uni_u32_(is_soa ? (rl * 32u) : 8u);
        u32 off = is_soa ? ((bi_l >> 1) * 768u + sub * 8u) : (bi_l * 24u);
        const u32 q_delta = is_soa ? (sub * 8u + half * 8u) : (half * 8u);
        const u32 step_o  = uni_u32_(is_soa ? 6144u : 384u);
        const u32 rb_r    = nblocks * uni_u32_(is_soa ? 384u : 24u);
        const u32 qh_lo = half * 8u, qh_hi = 16u + half * 8u;
        const f16x2 nb_ = {{(f16)-1024.0f, (f16)-1024.0f}};
        __amdgpu_buffer_rsrc_t rg = moe_buf_rsrc_(ag + (u64)ni_base * ag_nb1 + (u64)(u32)expert * ag_nb2, rb_r);
        __amdgpu_buffer_rsrc_t ru = moe_buf_rsrc_(au + (u64)ni_base * au_nb1 + (u64)(u32)expert * au_nb2, rb_r);
        #pragma clang loop unroll(disable)
        for (u32 b0 = bi_l; b0 < nblocks; b0 += 16u) {{
            u32 kb = b0 * 32u + half * 8u;
            f32x4 b0_ = *(moe_cf32x4p_t)(bp0 + kb), b1_ = *(moe_cf32x4p_t)(bp1 + kb);
            f32x4 b2_ = *(moe_cf32x4p_t)(bp2 + kb), b3_ = *(moe_cf32x4p_t)(bp3 + kb);
{_ld_q51_gu("c", "off", "            ")}
            __builtin_amdgcn_sched_barrier(0);
            float gd = fp16_to_f32((u16)hg_c[0]), gm = fp16_to_f32((u16)(hg_c[0] >> 16));
            float ud = fp16_to_f32((u16)hu_c[0]), um = fp16_to_f32((u16)(hu_c[0] >> 16));
            u32 ghlo = hg_c[1] >> qh_lo, ghhi = hg_c[1] >> qh_hi;
            u32 uhlo = hu_c[1] >> qh_lo, uhhi = hu_c[1] >> qh_hi;
            float gs0_=0, gs1_=0, gs2_=0, gs3_=0, us0_=0, us1_=0, us2_=0, us3_=0;
            float bs0_=0, bs1_=0, bs2_=0, bs3_=0;
            #define M4G_Q51_C_(GW_, UW_, B0_, B1_, B2_, B3_) do {{ \\
                bs0_ += ((B0_)[0]+(B0_)[1])+((B0_)[2]+(B0_)[3]); bs1_ += ((B1_)[0]+(B1_)[1])+((B1_)[2]+(B1_)[3]); \\
                bs2_ += ((B2_)[0]+(B2_)[1])+((B2_)[2]+(B2_)[3]); bs3_ += ((B3_)[0]+(B3_)[1])+((B3_)[2]+(B3_)[3]); \\
                u32 b0a_=moe_pk_f16_((B0_)[0],(B0_)[1]), b0b_=moe_pk_f16_((B0_)[2],(B0_)[3]); \\
                u32 b1a_=moe_pk_f16_((B1_)[0],(B1_)[1]), b1b_=moe_pk_f16_((B1_)[2],(B1_)[3]); \\
                u32 b2a_=moe_pk_f16_((B2_)[0],(B2_)[1]), b2b_=moe_pk_f16_((B2_)[2],(B2_)[3]); \\
                u32 b3a_=moe_pk_f16_((B3_)[0],(B3_)[1]), b3b_=moe_pk_f16_((B3_)[2],(B3_)[3]); \\
                u32 wa_, wb_; \\
                moe_u8x4_f16x2_((GW_), nb_, &wa_, &wb_); \\
                gs0_=moe_dot2_(wa_,b0a_,gs0_); gs0_=moe_dot2_(wb_,b0b_,gs0_); \\
                gs1_=moe_dot2_(wa_,b1a_,gs1_); gs1_=moe_dot2_(wb_,b1b_,gs1_); \\
                gs2_=moe_dot2_(wa_,b2a_,gs2_); gs2_=moe_dot2_(wb_,b2b_,gs2_); \\
                gs3_=moe_dot2_(wa_,b3a_,gs3_); gs3_=moe_dot2_(wb_,b3b_,gs3_); \\
                moe_u8x4_f16x2_((UW_), nb_, &wa_, &wb_); \\
                us0_=moe_dot2_(wa_,b0a_,us0_); us0_=moe_dot2_(wb_,b0b_,us0_); \\
                us1_=moe_dot2_(wa_,b1a_,us1_); us1_=moe_dot2_(wb_,b1b_,us1_); \\
                us2_=moe_dot2_(wa_,b2a_,us2_); us2_=moe_dot2_(wb_,b2b_,us2_); \\
                us3_=moe_dot2_(wa_,b3a_,us3_); us3_=moe_dot2_(wb_,b3b_,us3_); \\
                __builtin_amdgcn_sched_barrier(0); \\
            }} while (0)
            M4G_Q51_C_((qg_c[0]&0x0f0f0f0fu)|moe_q5_hb4_(ghlo), (qu_c[0]&0x0f0f0f0fu)|moe_q5_hb4_(uhlo), b0_, b1_, b2_, b3_);
            {{
                f32x4 w0_=*(moe_cf32x4p_t)(bp0+kb+16u), w1_=*(moe_cf32x4p_t)(bp1+kb+16u);
                f32x4 w2_=*(moe_cf32x4p_t)(bp2+kb+16u), w3_=*(moe_cf32x4p_t)(bp3+kb+16u);
                __builtin_amdgcn_sched_barrier(0);
                M4G_Q51_C_(((qg_c[0]>>4)&0x0f0f0f0fu)|moe_q5_hb4_(ghhi), ((qu_c[0]>>4)&0x0f0f0f0fu)|moe_q5_hb4_(uhhi), w0_, w1_, w2_, w3_);
            }}
            {{
                f32x4 w0_=*(moe_cf32x4p_t)(bp0+kb+4u), w1_=*(moe_cf32x4p_t)(bp1+kb+4u);
                f32x4 w2_=*(moe_cf32x4p_t)(bp2+kb+4u), w3_=*(moe_cf32x4p_t)(bp3+kb+4u);
                __builtin_amdgcn_sched_barrier(0);
                M4G_Q51_C_((qg_c[1]&0x0f0f0f0fu)|moe_q5_hb4_(ghlo>>4), (qu_c[1]&0x0f0f0f0fu)|moe_q5_hb4_(uhlo>>4), w0_, w1_, w2_, w3_);
            }}
            {{
                f32x4 w0_=*(moe_cf32x4p_t)(bp0+kb+20u), w1_=*(moe_cf32x4p_t)(bp1+kb+20u);
                f32x4 w2_=*(moe_cf32x4p_t)(bp2+kb+20u), w3_=*(moe_cf32x4p_t)(bp3+kb+20u);
                __builtin_amdgcn_sched_barrier(0);
                M4G_Q51_C_(((qg_c[1]>>4)&0x0f0f0f0fu)|moe_q5_hb4_(ghhi>>4), ((qu_c[1]>>4)&0x0f0f0f0fu)|moe_q5_hb4_(uhhi>>4), w0_, w1_, w2_, w3_);
            }}
            #undef M4G_Q51_C_
            g0 += gd*gs0_ + gm*bs0_; g1 += gd*gs1_ + gm*bs1_; g2 += gd*gs2_ + gm*bs2_; g3 += gd*gs3_ + gm*bs3_;
            u0 += ud*us0_ + um*bs0_; u1 += ud*us1_ + um*bs1_; u2 += ud*us2_ + um*bs2_; u3 += ud*us3_ + um*bs3_;
            off += step_o;
        }}"""

        if tname == "q8_0":
            def _ld_q8_gu(sfx, o_e, ind):
                return (
                    f"{ind}u16 gd_{sfx}, ud_{sfx}; u32x4 qg_{sfx}, qu_{sfx};\n"
                    f"{ind}u32 _qo_{sfx} = ({o_e}) + q_delta;\n"
                    + _moe_dlc_grp(lambda fn: (
                        f"{ind}    gd_{sfx} = {fn}_so_b16_(rg, {o_e}, soff_d); qg_{sfx} = {fn}_so_b128_(rg, _qo_{sfx}, soff_q);\n"
                        f"{ind}    ud_{sfx} = {fn}_so_b16_(ru, {o_e}, soff_d); qu_{sfx} = {fn}_so_b128_(ru, _qo_{sfx}, soff_q);"
                    ), ind)
                )
            if not is_multi:
                ld_b1 = """                u32 kb_ = b_c * 32u + gh2 * 16u;
                f32x4 v0_ = *(moe_cf32x4p_t)(bp0 + kb_),      v1_ = *(moe_cf32x4p_t)(bp0 + kb_ + 4u);
                f32x4 v2_ = *(moe_cf32x4p_t)(bp0 + kb_ + 8u), v3_ = *(moe_cf32x4p_t)(bp0 + kb_ + 12u);"""
                comp1 = """                float b128_ = 128.0f * (((v0_[0]+v0_[1]+v0_[2]+v0_[3]) + (v1_[0]+v1_[1]+v1_[2]+v1_[3]))
                                      + ((v2_[0]+v2_[1]+v2_[2]+v2_[3]) + (v3_[0]+v3_[1]+v3_[2]+v3_[3])));
                g0 += fp16_to_f32(gd_c) * (dot4_u8_f32x4_(qg_c[0]^0x80808080u, v0_) + dot4_u8_f32x4_(qg_c[1]^0x80808080u, v1_)
                                         + dot4_u8_f32x4_(qg_c[2]^0x80808080u, v2_) + dot4_u8_f32x4_(qg_c[3]^0x80808080u, v3_) - b128_);
                u0 += fp16_to_f32(ud_c) * (dot4_u8_f32x4_(qu_c[0]^0x80808080u, v0_) + dot4_u8_f32x4_(qu_c[1]^0x80808080u, v1_)
                                         + dot4_u8_f32x4_(qu_c[2]^0x80808080u, v2_) + dot4_u8_f32x4_(qu_c[3]^0x80808080u, v3_) - b128_);"""
                return f"""
        const u32 nblocks = k >> 5, nsteps = nblocks >> 4;
        const u32 bi_l = lane >> 1, gh2 = lane & 1u, sub = bi_l & 1u;
        const u32 soff_d  = uni_u32_(is_soa ? (1024u + rl * 4u) : 0u);
        const u32 soff_q  = uni_u32_(is_soa ? (rl * 64u) : 2u);
        const u32 o_d0    = is_soa ? ((bi_l >> 1) * 1088u + sub * 2u) : (bi_l * 34u);
        const u32 q_delta = (is_soa ? ((bi_l >> 1) * 1088u + sub * 32u + gh2 * 16u) : (bi_l * 34u + gh2 * 16u)) - o_d0;
        const u32 step_o  = uni_u32_(is_soa ? 8704u : 544u);
        const u32 rb_r    = nblocks * uni_u32_(is_soa ? 544u : 34u);
        __amdgpu_buffer_rsrc_t rg = moe_buf_rsrc_(ag + (u64)ni_base * ag_nb1 + (u64)(u32)expert * ag_nb2, rb_r);
        __amdgpu_buffer_rsrc_t ru = moe_buf_rsrc_(au + (u64)ni_base * au_nb1 + (u64)(u32)expert * au_nb2, rb_r);
        if (nsteps > 0u) {{
            u32 b_c = bi_l, o_c = o_d0;
{_ld_q8_gu("c", "o_c", "            ")}
            #pragma clang loop unroll(disable)
            for (u32 s = 1u; s < nsteps; ++s) {{
{ld_b1}
                u32 b_n = s * 16u + bi_l, o_n = o_c + step_o;
{_ld_q8_gu("n", "o_n", "                ")}
                __builtin_amdgcn_sched_barrier(0);
{comp1}
                b_c = b_n; o_c = o_n; gd_c = gd_n; qg_c = qg_n; ud_c = ud_n; qu_c = qu_n;
            }}
            {{
{ld_b1}
                __builtin_amdgcn_sched_barrier(0);
{comp1}
            }}
        }}
        u32 o_t = o_d0 + nsteps * step_o;
        for (u32 b_c = (nsteps << 4) + bi_l; b_c < nblocks; b_c += 16u) {{
{ld_b1}
{_ld_q8_gu("c", "o_t", "            ")}
            __builtin_amdgcn_sched_barrier(0);
{comp1}
            o_t += step_o;
        }}"""
            return f"""
        const u32 nblocks = k >> 5, nsteps = nblocks >> 4;
        const u32 bi_l = lane >> 1, gh2 = lane & 1u, sub = bi_l & 1u;
        const u32 soff_d  = uni_u32_(is_soa ? (1024u + rl * 4u) : 0u);
        const u32 soff_q  = uni_u32_(is_soa ? (rl * 64u) : 2u);
        const u32 o_d0    = is_soa ? ((bi_l >> 1) * 1088u + sub * 2u) : (bi_l * 34u);
        const u32 q_delta = (is_soa ? ((bi_l >> 1) * 1088u + sub * 32u + gh2 * 16u) : (bi_l * 34u + gh2 * 16u)) - o_d0;
        const u32 step_o  = uni_u32_(is_soa ? 8704u : 544u);
        const u32 rb_r    = nblocks * uni_u32_(is_soa ? 544u : 34u);
        const f16x2 nb_ = {{(f16)-1152.0f, (f16)-1152.0f}};
        __amdgpu_buffer_rsrc_t rg = moe_buf_rsrc_(ag + (u64)ni_base * ag_nb1 + (u64)(u32)expert * ag_nb2, rb_r);
        __amdgpu_buffer_rsrc_t ru = moe_buf_rsrc_(au + (u64)ni_base * au_nb1 + (u64)(u32)expert * au_nb2, rb_r);
        #define M4G_Q8_W_(QGW_, QUW_, B0V_, B1V_, B2V_, B3V_) do {{ \\
            u32 b0a_=moe_pk_f16_((B0V_)[0],(B0V_)[1]), b0b_=moe_pk_f16_((B0V_)[2],(B0V_)[3]); \\
            u32 b1a_=moe_pk_f16_((B1V_)[0],(B1V_)[1]), b1b_=moe_pk_f16_((B1V_)[2],(B1V_)[3]); \\
            u32 b2a_=moe_pk_f16_((B2V_)[0],(B2V_)[1]), b2b_=moe_pk_f16_((B2V_)[2],(B2V_)[3]); \\
            u32 b3a_=moe_pk_f16_((B3V_)[0],(B3V_)[1]), b3b_=moe_pk_f16_((B3V_)[2],(B3V_)[3]); \\
            u32 wa_, wb_; \\
            moe_u8x4_f16x2_((QGW_) ^ 0x80808080u, nb_, &wa_, &wb_); \\
            gs0_=moe_dot2_(wa_,b0a_,gs0_); gs0_=moe_dot2_(wb_,b0b_,gs0_); \\
            gs1_=moe_dot2_(wa_,b1a_,gs1_); gs1_=moe_dot2_(wb_,b1b_,gs1_); \\
            gs2_=moe_dot2_(wa_,b2a_,gs2_); gs2_=moe_dot2_(wb_,b2b_,gs2_); \\
            gs3_=moe_dot2_(wa_,b3a_,gs3_); gs3_=moe_dot2_(wb_,b3b_,gs3_); \\
            moe_u8x4_f16x2_((QUW_) ^ 0x80808080u, nb_, &wa_, &wb_); \\
            us0_=moe_dot2_(wa_,b0a_,us0_); us0_=moe_dot2_(wb_,b0b_,us0_); \\
            us1_=moe_dot2_(wa_,b1a_,us1_); us1_=moe_dot2_(wb_,b1b_,us1_); \\
            us2_=moe_dot2_(wa_,b2a_,us2_); us2_=moe_dot2_(wb_,b2b_,us2_); \\
            us3_=moe_dot2_(wa_,b3a_,us3_); us3_=moe_dot2_(wb_,b3b_,us3_); \\
            __builtin_amdgcn_sched_barrier(0); \\
        }} while (0)
        #define M4G_Q8_STEP_(B0_) do {{ \\
            u32 kb = (B0_) * 32u + gh2 * 16u; \\
            f32x4 b0_ = *(moe_cf32x4p_t)(bp0 + kb), b1_ = *(moe_cf32x4p_t)(bp1 + kb); \\
            f32x4 b2_ = *(moe_cf32x4p_t)(bp2 + kb), b3_ = *(moe_cf32x4p_t)(bp3 + kb); \\
            float gd = fp16_to_f32(gd_c), ud = fp16_to_f32(ud_c); \\
            float gs0_=0, gs1_=0, gs2_=0, gs3_=0, us0_=0, us1_=0, us2_=0, us3_=0; \\
            M4G_Q8_W_(qg_c[0], qu_c[0], b0_, b1_, b2_, b3_); \\
            for (u32 w_ = 1u; w_ < 4u; ++w_) {{ \\
                u32 kw_ = kb + w_ * 4u; \\
                f32x4 w0_=*(moe_cf32x4p_t)(bp0+kw_), w1_=*(moe_cf32x4p_t)(bp1+kw_); \\
                f32x4 w2_=*(moe_cf32x4p_t)(bp2+kw_), w3_=*(moe_cf32x4p_t)(bp3+kw_); \\
                __builtin_amdgcn_sched_barrier(0); \\
                M4G_Q8_W_(qg_c[w_], qu_c[w_], w0_, w1_, w2_, w3_); \\
            }} \\
            g0 += gd*gs0_; g1 += gd*gs1_; g2 += gd*gs2_; g3 += gd*gs3_; \\
            u0 += ud*us0_; u1 += ud*us1_; u2 += ud*us2_; u3 += ud*us3_; \\
        }} while (0)
        if (nsteps > 0u) {{
            u32 b_c = bi_l, o_c = o_d0;
{_ld_q8_gu("c", "o_c", "            ")}
            #pragma clang loop unroll(disable)
            for (u32 s = 1u; s < nsteps; ++s) {{
                u32 b_n = s * 16u + bi_l, o_n = o_c + step_o;
{_ld_q8_gu("n", "o_n", "                ")}
                __builtin_amdgcn_sched_barrier(0);
                M4G_Q8_STEP_(b_c);
                b_c = b_n; o_c = o_n; gd_c = gd_n; qg_c = qg_n; ud_c = ud_n; qu_c = qu_n;
            }}
            M4G_Q8_STEP_(b_c);
        }}
        u32 o_t = o_d0 + nsteps * step_o;
        for (u32 b_c = (nsteps << 4) + bi_l; b_c < nblocks; b_c += 16u) {{
{_ld_q8_gu("c", "o_t", "            ")}
            __builtin_amdgcn_sched_barrier(0);
            M4G_Q8_STEP_(b_c);
            o_t += step_o;
        }}
        #undef M4G_Q8_STEP_
        #undef M4G_Q8_W_"""

        # mxfp4
        def _ld_mx4_gu(sfx, o_e, ind):
            return (
                f"{ind}u8 eg_{sfx}, eu_{sfx}; u32x2 qg_{sfx}, qu_{sfx};\n"
                f"{ind}u32 _qo_{sfx} = ({o_e}) + q_delta;\n"
                + _moe_dlc_grp(lambda fn: (
                    f"{ind}    eg_{sfx} = {fn}_so_b8_(rg, {o_e}, soff_e); qg_{sfx} = {fn}_so_b64_(rg, _qo_{sfx}, soff_q);\n"
                    f"{ind}    eu_{sfx} = {fn}_so_b8_(ru, {o_e}, soff_e); qu_{sfx} = {fn}_so_b64_(ru, _qo_{sfx}, soff_q);"
                ), ind)
            )
        if not is_multi:
            ld_b1 = """                u32 kb_ = b_c * 32u + half * 8u;
                f32x4 bl0_ = *(moe_cf32x4p_t)(bp0 + kb_),       bl1_ = *(moe_cf32x4p_t)(bp0 + kb_ + 4u);
                f32x4 bh0_ = *(moe_cf32x4p_t)(bp0 + kb_ + 16u), bh1_ = *(moe_cf32x4p_t)(bp0 + kb_ + 20u);"""
            comp1 = """                float gs0_ = 0.0f, gs1_ = 0.0f, us0_ = 0.0f, us1_ = 0.0f;
                moe_fp4_dot4_lo_(qg_c[0], bl0_, &gs0_, &gs1_);
                moe_fp4_dot4_hi_(qg_c[0], bh0_, &gs0_, &gs1_);
                moe_fp4_dot4_lo_(qg_c[1], bl1_, &gs0_, &gs1_);
                moe_fp4_dot4_hi_(qg_c[1], bh1_, &gs0_, &gs1_);
                g0 += e8m0_half(eg_c) * (gs0_ + gs1_);
                moe_fp4_dot4_lo_(qu_c[0], bl0_, &us0_, &us1_);
                moe_fp4_dot4_hi_(qu_c[0], bh0_, &us0_, &us1_);
                moe_fp4_dot4_lo_(qu_c[1], bl1_, &us0_, &us1_);
                moe_fp4_dot4_hi_(qu_c[1], bh1_, &us0_, &us1_);
                u0 += e8m0_half(eu_c) * (us0_ + us1_);"""
            return f"""
        const u32 nblocks = k >> 5, nsteps = nblocks >> 4;
        const u32 bi_l = lane >> 1, half = lane & 1u, sub = bi_l & 1u;
        const u32 soff_e  = uni_u32_(is_soa ? (128u + rl * 2u) : 0u);
        const u32 soff_q  = uni_u32_(is_soa ? (rl * 32u) : 1u);
        const u32 o_e0    = is_soa ? ((bi_l >> 1) * 136u + sub) : (bi_l * 17u);
        const u32 q_delta = (is_soa ? ((bi_l >> 1) * 136u + sub * 16u + half * 8u) : (bi_l * 17u + half * 8u)) - o_e0;
        const u32 step_o  = uni_u32_(is_soa ? 1088u : 272u);
        const u32 rb_r    = nblocks * uni_u32_(is_soa ? 68u : 17u);
        __amdgpu_buffer_rsrc_t rg = moe_buf_rsrc_(ag + (u64)ni_base * ag_nb1 + (u64)(u32)expert * ag_nb2, rb_r);
        __amdgpu_buffer_rsrc_t ru = moe_buf_rsrc_(au + (u64)ni_base * au_nb1 + (u64)(u32)expert * au_nb2, rb_r);
        if (nsteps > 0u) {{
            u32 b_c = bi_l, o_c = o_e0;
{_ld_mx4_gu("c", "o_c", "            ")}
            #pragma clang loop unroll(disable)
            for (u32 s = 1u; s < nsteps; ++s) {{
{ld_b1}
                u32 b_n = s * 16u + bi_l, o_n = o_c + step_o;
{_ld_mx4_gu("n", "o_n", "                ")}
                __builtin_amdgcn_sched_barrier(0);
{comp1}
                b_c = b_n; o_c = o_n; eg_c = eg_n; qg_c = qg_n; eu_c = eu_n; qu_c = qu_n;
            }}
            {{
{ld_b1}
                __builtin_amdgcn_sched_barrier(0);
{comp1}
            }}
        }}
        u32 o_t = o_e0 + nsteps * step_o;
        for (u32 b_c = (nsteps << 4) + bi_l; b_c < nblocks; b_c += 16u) {{
{ld_b1}
{_ld_mx4_gu("c", "o_t", "            ")}
            __builtin_amdgcn_sched_barrier(0);
{comp1}
            o_t += step_o;
        }}"""
        return f"""
        const u32 nblocks = k >> 5;
        const u32 bi_l = lane >> 1, half = lane & 1u, sub = bi_l & 1u;
        const u32 soff_e  = uni_u32_(is_soa ? (128u + rl * 2u) : 0u);
        const u32 soff_q  = uni_u32_(is_soa ? (rl * 32u) : 1u);
        u32 off = is_soa ? ((bi_l >> 1) * 136u + sub) : (bi_l * 17u);
        const u32 q_delta = (is_soa ? ((bi_l >> 1) * 136u + sub * 16u + half * 8u) : (bi_l * 17u + half * 8u)) - off;
        const u32 step_o  = uni_u32_(is_soa ? 1088u : 272u);
        const u32 rb_r    = nblocks * uni_u32_(is_soa ? 68u : 17u);
        __amdgpu_buffer_rsrc_t rg = moe_buf_rsrc_(ag + (u64)ni_base * ag_nb1 + (u64)(u32)expert * ag_nb2, rb_r);
        __amdgpu_buffer_rsrc_t ru = moe_buf_rsrc_(au + (u64)ni_base * au_nb1 + (u64)(u32)expert * au_nb2, rb_r);
        #pragma clang loop unroll(disable)
        for (u32 b0 = bi_l; b0 < nblocks; b0 += 16u) {{
            u32 kb = b0 * 32u + half * 8u;
            f32x4 b0_ = *(moe_cf32x4p_t)(bp0 + kb), b1_ = *(moe_cf32x4p_t)(bp1 + kb);
            f32x4 b2_ = *(moe_cf32x4p_t)(bp2 + kb), b3_ = *(moe_cf32x4p_t)(bp3 + kb);
{_ld_mx4_gu("c", "off", "            ")}
            __builtin_amdgcn_sched_barrier(0);
            float gd = e8m0_half(eg_c), ud = e8m0_half(eu_c);
            float gs0_=0, gs1_=0, gs2_=0, gs3_=0, us0_=0, us1_=0, us2_=0, us3_=0;
            #define M4G_MX_C_(FN_, QGW_, QUW_, B0_, B1_, B2_, B3_) do {{ \\
                u32 b0a_=moe_pk_f16_((B0_)[0],(B0_)[1]), b0b_=moe_pk_f16_((B0_)[2],(B0_)[3]); \\
                u32 b1a_=moe_pk_f16_((B1_)[0],(B1_)[1]), b1b_=moe_pk_f16_((B1_)[2],(B1_)[3]); \\
                u32 b2a_=moe_pk_f16_((B2_)[0],(B2_)[1]), b2b_=moe_pk_f16_((B2_)[2],(B2_)[3]); \\
                u32 b3a_=moe_pk_f16_((B3_)[0],(B3_)[1]), b3b_=moe_pk_f16_((B3_)[2],(B3_)[3]); \\
                u32 wa_, wb_; \\
                FN_((QGW_), &wa_, &wb_); \\
                gs0_=moe_dot2_(wa_,b0a_,gs0_); gs0_=moe_dot2_(wb_,b0b_,gs0_); \\
                gs1_=moe_dot2_(wa_,b1a_,gs1_); gs1_=moe_dot2_(wb_,b1b_,gs1_); \\
                gs2_=moe_dot2_(wa_,b2a_,gs2_); gs2_=moe_dot2_(wb_,b2b_,gs2_); \\
                gs3_=moe_dot2_(wa_,b3a_,gs3_); gs3_=moe_dot2_(wb_,b3b_,gs3_); \\
                FN_((QUW_), &wa_, &wb_); \\
                us0_=moe_dot2_(wa_,b0a_,us0_); us0_=moe_dot2_(wb_,b0b_,us0_); \\
                us1_=moe_dot2_(wa_,b1a_,us1_); us1_=moe_dot2_(wb_,b1b_,us1_); \\
                us2_=moe_dot2_(wa_,b2a_,us2_); us2_=moe_dot2_(wb_,b2b_,us2_); \\
                us3_=moe_dot2_(wa_,b3a_,us3_); us3_=moe_dot2_(wb_,b3b_,us3_); \\
                __builtin_amdgcn_sched_barrier(0); \\
            }} while (0)
            M4G_MX_C_(moe_fp4_lo_f16x2_, qg_c[0], qu_c[0], b0_, b1_, b2_, b3_);
            {{
                f32x4 w0_=*(moe_cf32x4p_t)(bp0+kb+16u), w1_=*(moe_cf32x4p_t)(bp1+kb+16u);
                f32x4 w2_=*(moe_cf32x4p_t)(bp2+kb+16u), w3_=*(moe_cf32x4p_t)(bp3+kb+16u);
                __builtin_amdgcn_sched_barrier(0);
                M4G_MX_C_(moe_fp4_hi_f16x2_, qg_c[0], qu_c[0], w0_, w1_, w2_, w3_);
            }}
            {{
                f32x4 w0_=*(moe_cf32x4p_t)(bp0+kb+4u), w1_=*(moe_cf32x4p_t)(bp1+kb+4u);
                f32x4 w2_=*(moe_cf32x4p_t)(bp2+kb+4u), w3_=*(moe_cf32x4p_t)(bp3+kb+4u);
                __builtin_amdgcn_sched_barrier(0);
                M4G_MX_C_(moe_fp4_lo_f16x2_, qg_c[1], qu_c[1], w0_, w1_, w2_, w3_);
            }}
            {{
                f32x4 w0_=*(moe_cf32x4p_t)(bp0+kb+20u), w1_=*(moe_cf32x4p_t)(bp1+kb+20u);
                f32x4 w2_=*(moe_cf32x4p_t)(bp2+kb+20u), w3_=*(moe_cf32x4p_t)(bp3+kb+20u);
                __builtin_amdgcn_sched_barrier(0);
                M4G_MX_C_(moe_fp4_hi_f16x2_, qg_c[1], qu_c[1], w0_, w1_, w2_, w3_);
            }}
            #undef M4G_MX_C_
            g0 += gd*gs0_; g1 += gd*gs1_; g2 += gd*gs2_; g3 += gd*gs3_;
            u0 += ud*us0_; u1 += ud*us1_; u2 += ud*us2_; u3 += ud*us3_;
            off += step_o;
        }}"""

    for tname in ("q4_k", "q8_0", "mxfp4"):
        for csfx, ld in (("", "moe_ld_rt"),):
            body = f"""    const u32 lane = LID_X() & 31u;
    const u32 wid  = uni_u32_(LID_X() >> 5);
    const u32 ni   = uni_u32_(WG_X() * 4u + wid);
    const u32 task_id = uni_u32_(WG_Y());
    const u32 n_tasks = uni_u32_(tasks_buf[0]);
    if (task_id >= n_tasks || ni >= n) return;
    const bool use_dlc = (uni_u32_(kfd_slc & 1u) != 0u);
    const bool is_soa  = (uni_u32_(kfd_slc & 2u) != 0u);
    const u32 rl       = uni_u32_(ni & {3 if tname == "mxfp4" else 15}u);
    const u32 ni_base  = is_soa ? (ni & ~{3 if tname == "mxfp4" else 15}u) : ni;
    const u32 tbase  = 4u + task_id * 6u;
    const i32 expert = (i32)uni_u32_(tasks_buf[tbase + 0u]);
    const u32 cnt    = uni_u32_(tasks_buf[tbase + 1u]);
    const u32 p0     = uni_u32_(tasks_buf[tbase + 2u]);
    const u32 p1     = (cnt > 1u) ? uni_u32_(tasks_buf[tbase + 3u]) : p0;
    const u32 p2     = (cnt > 2u) ? uni_u32_(tasks_buf[tbase + 4u]) : p0;
    const u32 p3     = (cnt > 3u) ? uni_u32_(tasks_buf[tbase + 5u]) : p0;
{pair_ptrs_w13d}
    if (expert < 0) {{
        if (lane == 0u) {{
            float zv = glu_eval_(0.0f, 0.0f, glu_op, alpha, limit);
            *(moe_f32p_t)(c + (u64)ni * c_nb0 + (u64)s0_ * c_nb1 + (u64)t0_ * c_nb2) = zv;
            if (cnt > 1u) *(moe_f32p_t)(c + (u64)ni * c_nb0 + (u64)s1_ * c_nb1 + (u64)t1_ * c_nb2) = zv;
            if (cnt > 2u) *(moe_f32p_t)(c + (u64)ni * c_nb0 + (u64)s2_ * c_nb1 + (u64)t2_ * c_nb2) = zv;
            if (cnt > 3u) *(moe_f32p_t)(c + (u64)ni * c_nb0 + (u64)s3_ * c_nb1 + (u64)t3_ * c_nb2) = zv;
        }}
        return;
    }}
    if (cnt == 1u) {{
        float g0 = 0.0f, u0 = 0.0f;
{m4_glu_loop(tname, ld, False)}
        float sg0, su0;
        moe_warp_sum2_lane0_(&sg0, &su0, g0, u0);
        if (lane == 0u) {{
            if (bg) sg0 += *(moe_cf32p_t)(bg + (u64)(u32)expert * bg_nb1 + (u64)ni * 4u);
            if (bu) su0 += *(moe_cf32p_t)(bu + (u64)(u32)expert * bu_nb1 + (u64)ni * 4u);
            *(moe_f32p_t)(c + (u64)ni * c_nb0 + (u64)s0_ * c_nb1 + (u64)t0_ * c_nb2) = glu_eval_(sg0, su0, glu_op, alpha, limit);
        }}
    }} else {{
        float g0 = 0.0f, u0 = 0.0f, g1 = 0.0f, u1 = 0.0f, g2 = 0.0f, u2 = 0.0f, g3 = 0.0f, u3 = 0.0f;
{m4_glu_loop(tname, ld, True)}
        float sg0, sg1, su0, su1;
        moe_warp_sum4_dpp_(&sg0, &sg1, &su0, &su1, g0, g1, u0, u1);
        float sg2 = 0.0f, su2 = 0.0f, sg3 = 0.0f, su3 = 0.0f;
        if (cnt > 2u) moe_warp_sum2_lane0_(&sg2, &su2, g2, u2);
        if (cnt > 3u) moe_warp_sum2_lane0_(&sg3, &su3, g3, u3);
        if (lane == 0u) {{
            float bgv = bg ? *(moe_cf32p_t)(bg + (u64)(u32)expert * bg_nb1 + (u64)ni * 4u) : 0.0f;
            float buv = bu ? *(moe_cf32p_t)(bu + (u64)(u32)expert * bu_nb1 + (u64)ni * 4u) : 0.0f;
            *(moe_f32p_t)(c + (u64)ni * c_nb0 + (u64)s0_ * c_nb1 + (u64)t0_ * c_nb2) = glu_eval_(sg0 + bgv, su0 + buv, glu_op, alpha, limit);
            *(moe_f32p_t)(c + (u64)ni * c_nb0 + (u64)s1_ * c_nb1 + (u64)t1_ * c_nb2) = glu_eval_(sg1 + bgv, su1 + buv, glu_op, alpha, limit);
            if (cnt > 2u) *(moe_f32p_t)(c + (u64)ni * c_nb0 + (u64)s2_ * c_nb1 + (u64)t2_ * c_nb2) = glu_eval_(sg2 + bgv, su2 + buv, glu_op, alpha, limit);
            if (cnt > 3u) *(moe_f32p_t)(c + (u64)ni * c_nb0 + (u64)s3_ * c_nb1 + (u64)t3_ * c_nb2) = glu_eval_(sg3 + bgv, su3 + buv, glu_op, alpha, limit);
        }}
    }}
"""
            out.append(emit_kernel(f"k_moe_glu_m4_{tname}", core_glu_m4_params + ["u32 kfd_slc"], body, occ_128_w12))

    # =========================================================================
    # 3. DECODE M=1 FUSED MoE DOWN + (OPTIONAL BIAS) + (OPTIONAL SCALE_AS) + PROBS * SUM_ROWS
    #    4 rows/wave (bx=64 -> 8 rows/WG), 4x input reuse, ONE 4-way DPP reduction at exit!
    # =========================================================================
    core_dn_m1_params = [
        "moe_cptr_t as", "moe_cptr_t b", "moe_cf32p_t probs", "moe_ptr_t c",
        "moe_ci32p_t ids", "moe_cptr_t bd", "moe_cptr_t scale_as",
        "u32 n", "u32 k", "u32 n_slots", "u32 b_ne1", "u32 sa_mode",
        "u64 ids_nb0", "u64 a_nb1", "u64 a_nb2", "u64 b_nb1", "u64 c_nb0",
        "u64 bd_nb1", "u64 sa_nb0", "u64 sa_nb1",
    ]
    for tname in ("q5_1", "q4_k", "q8_0", "mxfp4"):
        for csfx, ld in (("", "moe_ld_rt"),):
            body = f"""    const u32 lane = LID_X() & 31u;
    const u32 wid  = uni_u32_(LID_X() >> 5);
    const u32 r0   = uni_u32_((WG_X() * 2u + wid) * 4u);
    const u32 sl_lo = probs ? 0u : uni_u32_(WG_Y());
    const u32 sl_hi = probs ? n_slots : (sl_lo + 1u);
    if (r0 >= n || (!probs && sl_lo >= n_slots)) return;
    const bool has1 = (r0 + 1u < n);
    const bool has2 = (r0 + 2u < n);
    const bool has3 = (r0 + 3u < n);
    const bool use_dlc = (uni_u32_(kfd_slc & 1u) != 0u);
    const bool is_soa  = (uni_u32_(kfd_slc & 2u) != 0u);
    const u32 rbytes = {rbytes_map[tname]};
    const u32 rb_r   = is_soa ? (rbytes * {4 if tname == "mxfp4" else 16}u) : rbytes;
    const u32 rl0    = uni_u32_(r0 & {3 if tname == "mxfp4" else 15}u);
    const u32 rl1    = uni_u32_(has1 ? (rl0 + 1u) : rl0);
    const u32 rl2    = uni_u32_(has2 ? (rl0 + 2u) : rl0);
    const u32 rl3    = uni_u32_(has3 ? (rl0 + 3u) : rl0);
    const u32 r_base = is_soa ? (r0 & ~{3 if tname == "mxfp4" else 15}u) : r0;
    moe_cptr_t a_row0 = as + (u64)r_base * a_nb1;
    float tot0 = 0.0f, tot1 = 0.0f, tot2 = 0.0f, tot3 = 0.0f;
    #pragma clang loop unroll(disable)
    for (u32 sl = sl_lo; sl < sl_hi; ++sl) {{
        i32 expert = (i32)uni_u32_((u32)(*(const __attribute__((address_space(1))) i32 *)((moe_cptr_t)ids + (u64)sl * ids_nb0)));
        if (expert < 0) continue;
        float pr = probs ? probs[sl] : 1.0f;
        moe_cptr_t a0 = a_row0 + (u64)(u32)expert * a_nb2;
        const u32 qst = {128 if tname == "q4_k" else (64 if tname == "q8_0" else 32)}u;
        __amdgpu_buffer_rsrc_t ra0 = moe_buf_rsrc_(is_soa ? (a0 + rl0 * qst) : a0, is_soa ? (rb_r - rl0 * qst) : rbytes);
        __amdgpu_buffer_rsrc_t ra1 = moe_buf_rsrc_(is_soa ? (a0 + rl1 * qst) : (has1 ? (a0 + a_nb1)      : a0), is_soa ? (rb_r - rl1 * qst) : rbytes);
        __amdgpu_buffer_rsrc_t ra2 = moe_buf_rsrc_(is_soa ? (a0 + rl2 * qst) : (has2 ? (a0 + a_nb1 * 2u) : a0), is_soa ? (rb_r - rl2 * qst) : rbytes);
        __amdgpu_buffer_rsrc_t ra3 = moe_buf_rsrc_(is_soa ? (a0 + rl3 * qst) : (has3 ? (a0 + a_nb1 * 3u) : a0), is_soa ? (rb_r - rl3 * qst) : rbytes);
        moe_cf32p_t bf = (moe_cf32p_t)(b + (u64)((b_ne1 == 1u) ? 0u : (sl % b_ne1)) * b_nb1);
        float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
{m1_r4_inner(tname, ld, ("rl0", "rl1", "rl2", "rl3"), sparse_b=False)}
        float ps0 = pr, ps1 = pr, ps2 = pr, ps3 = pr;
        if (scale_as && sa_mode != 0u) {{
            if (sa_mode <= 2u) {{
                float sv = moe_load_sa_(scale_as, sa_mode, (u32)expert, r0, sa_nb0, sa_nb1);
                ps0 = pr * sv; ps1 = ps0; ps2 = ps0; ps3 = ps0;
            }} else {{
                ps0 = pr * moe_load_sa_(scale_as, 3u, (u32)expert, r0 + 0u, sa_nb0, sa_nb1);
                if (has1) ps1 = pr * moe_load_sa_(scale_as, 3u, (u32)expert, r0 + 1u, sa_nb0, sa_nb1);
                if (has2) ps2 = pr * moe_load_sa_(scale_as, 3u, (u32)expert, r0 + 2u, sa_nb0, sa_nb1);
                if (has3) ps3 = pr * moe_load_sa_(scale_as, 3u, (u32)expert, r0 + 3u, sa_nb0, sa_nb1);
            }}
        }}
        tot0 += ps0 * acc0;
        tot1 += ps1 * acc1;
        tot2 += ps2 * acc2;
        tot3 += ps3 * acc3;
        if (bd && lane == 0u) {{
            moe_cptr_t bdp = bd + (u64)(u32)expert * bd_nb1;
            tot0 += pr * (*(moe_cf32p_t)(bdp + (u64)(r0 + 0u) * 4u));
            if (has1) tot1 += pr * (*(moe_cf32p_t)(bdp + (u64)(r0 + 1u) * 4u));
            if (has2) tot2 += pr * (*(moe_cf32p_t)(bdp + (u64)(r0 + 2u) * 4u));
            if (has3) tot3 += pr * (*(moe_cf32p_t)(bdp + (u64)(r0 + 3u) * 4u));
        }}
    }}
    float s0, s1, s2, s3;
    moe_warp_sum4_dpp_(&s0, &s1, &s2, &s3, tot0, tot1, tot2, tot3);
    if (lane == 0u) {{
        const u64 s_off = probs ? 0ULL : ((u64)sl_lo * bd_nb1);
        *(moe_f32p_t)(c + s_off + (u64)(r0 + 0u) * c_nb0) = s0;
        if (has1) *(moe_f32p_t)(c + s_off + (u64)(r0 + 1u) * c_nb0) = s1;
        if (has2) *(moe_f32p_t)(c + s_off + (u64)(r0 + 2u) * c_nb0) = s2;
        if (has3) *(moe_f32p_t)(c + s_off + (u64)(r0 + 3u) * c_nb0) = s3;
    }}
"""
            out.append(emit_kernel(f"k_moe_down_wsum_m1_{tname}", core_dn_m1_params + ["u32 kfd_slc"], body,
                                   occ_64_w16 if tname in ("q8_0", "q5_1") else occ_64_w12))

    # =========================================================================
    # 4. SMALL-BATCH M=2..8 EXPERT-DEDUP FUSED MoE DOWN + (BIAS) + (SCALE_AS) + PROBS * SUM_ROWS
    #    ZERO atomics, bx=64 (2 rows/warp, 16 lanes/row), single DPP16 reduction at exit!
    # =========================================================================
    core_dn_m4_params = [
        "moe_cptr_t as", "moe_cptr_t b", "moe_cptr_t probs", "moe_ptr_t c",
        "moe_cu32p_t tasks_buf", "moe_cptr_t bd", "moe_cptr_t scale_as",
        "u32 n", "u32 m", "u32 k", "u32 b_ne1", "u32 sa_mode",
        "u64 a_nb1", "u64 a_nb2", "u64 b_nb1", "u64 b_nb2",
        "u64 p_nb1", "u64 p_nb2", "u64 c_nb0", "u64 c_nb1",
        "u64 bd_nb1", "u64 sa_nb0", "u64 sa_nb1",
    ]

    def dn_m4_accum(mmax, tok_var, val_expr):
        return "{ u32 _lt = (" + tok_var + ") - uni_u32_(WG_Y() * 8u); " + " ".join(
            f"{'if' if t == 0 else 'else if'} (_lt == {t}u) tot{t} += ({val_expr});"
            for t in range(mmax)) + " }"

    def dn_m4_loop(tname, ld, is_multi):
        # cnt==1: 1-step SW-pipelined with B-before-A_next FIFO + grouped use_dlc (full FP32)
        # cnt>=2: dequant weights ONCE into f16x2 + v_dot2_f32_f16 across all 4 tokens (<=96 VGPRs!)
        if tname == "q4_k":
            if not is_multi:
                def _ld_q4k_dn(sfx, vo_e, qo_e, ind):
                    return (
                        f"{ind}u32x4 ha_{sfx}, qa_{sfx};\n"
                        + _moe_dlc_grp(lambda fn: (
                            f"{ind}    ha_{sfx} = {fn}_b128_(r, {vo_e}); qa_{sfx} = {fn}_b128_(r, {qo_e});"
                        ), ind)
                    )
                ld_b1 = """                u32 kb_ = i_c * 256u + b_off;
                f32x4 bl0_ = *(moe_cf32x4p_t)(bp0 + kb_),       bl1_ = *(moe_cf32x4p_t)(bp0 + kb_ + 4u);
                f32x4 bl2_ = *(moe_cf32x4p_t)(bp0 + kb_ + 8u),  bl3_ = *(moe_cf32x4p_t)(bp0 + kb_ + 12u);
                f32x4 bh0_ = *(moe_cf32x4p_t)(bp0 + kb_ + 32u), bh1_ = *(moe_cf32x4p_t)(bp0 + kb_ + 36u);
                f32x4 bh2_ = *(moe_cf32x4p_t)(bp0 + kb_ + 40u), bh3_ = *(moe_cf32x4p_t)(bp0 + kb_ + 44u);"""
                comp1 = """                u32 sc0_, sc1_, m0_, m1_;
                if (is_soa) {
                    u32 hi_ = (ch_ >= 2u) ? ha_c[3] : ha_c[2];
                    u32 lo_ = (ch_ < 2u) ? ha_c[1] : ((ch_ == 2u) ? ha_c[2] : ha_c[3]);
                    u32 pk_ = __builtin_amdgcn_alignbit(hi_, lo_, soa_sh_);
                    sc0_ = pk_ & 63u; m0_ = (pk_ >> 6u) & 63u; sc1_ = (pk_ >> 12u) & 63u; m1_ = (pk_ >> 18u) & 63u;
                } else {
                    w12_mall_unpack_q45_scales_(ha_c[1], ha_c[2], ha_c[3], ch_, sc_sh_, &sc0_, &sc1_, &m0_, &m1_);
                }
                float d_ = fp16_to_f32((u16)ha_c[0]), dm_ = -fp16_to_f32((u16)(ha_c[0] >> 16));
                float bls_ = ((bl0_[0]+bl0_[1])+(bl0_[2]+bl0_[3])) + ((bl1_[0]+bl1_[1])+(bl1_[2]+bl1_[3]))
                           + ((bl2_[0]+bl2_[1])+(bl2_[2]+bl2_[3])) + ((bl3_[0]+bl3_[1])+(bl3_[2]+bl3_[3]));
                float ls_  = dot4_u8_f32x4_(moe_nib_mask_(qa_c[0]), bl0_) + dot4_u8_f32x4_(moe_nib_mask_(qa_c[1]), bl1_)
                           + dot4_u8_f32x4_(moe_nib_mask_(qa_c[2]), bl2_) + dot4_u8_f32x4_(moe_nib_mask_(qa_c[3]), bl3_);
                float bhs_ = ((bh0_[0]+bh0_[1])+(bh0_[2]+bh0_[3])) + ((bh1_[0]+bh1_[1])+(bh1_[2]+bh1_[3]))
                           + ((bh2_[0]+bh2_[1])+(bh2_[2]+bh2_[3])) + ((bh3_[0]+bh3_[1])+(bh3_[2]+bh3_[3]));
                float hs_  = dot4_u8_f32x4_(moe_nib_mask_(qa_c[0]>>4), bh0_) + dot4_u8_f32x4_(moe_nib_mask_(qa_c[1]>>4), bh1_)
                           + dot4_u8_f32x4_(moe_nib_mask_(qa_c[2]>>4), bh2_) + dot4_u8_f32x4_(moe_nib_mask_(qa_c[3]>>4), bh3_);
                d_0 += d_ * ((float)sc0_ * ls_ + (float)sc1_ * hs_) + dm_ * ((float)m0_ * bls_ + (float)m1_ * bhs_);"""
                return f"""
        const u32 i_l     = sub_lane >> 3;
        const u32 g_      = sub_lane & 7u;
        const u32 ch_     = g_ >> 1;
        const u32 sc_sh_  = (ch_ & 1u) * 16u;
        const u32 soa_sh_ = (0u - (ch_ << 3)) & 31u;
        const u32 b_off   = (ch_ << 6) + ((g_ & 1u) << 4);
        const u32 stride  = uni_u32_(is_soa ? 2304u : 144u);
        const u32 step_o  = uni_u32_(is_soa ? 4608u : 288u);
        if (i_l < nblocks) {{
            u32 i_c  = i_l;
            u32 vo_c = (is_soa ? (2048u + (my_rl << 4)) : row_voff) + i_l * stride;
            u32 qo_c = (is_soa ? ((my_rl << 7) + (g_ << 4)) : (row_voff + 16u + (g_ << 4))) + i_l * stride;
{_ld_q4k_dn("c", "vo_c", "qo_c", "            ")}
            #pragma clang loop unroll(disable)
            for (u32 i_n = i_l + 2u; i_n < nblocks; i_n += 2u) {{
{ld_b1}
                u32 vo_n = vo_c + step_o, qo_n = qo_c + step_o;
{_ld_q4k_dn("n", "vo_n", "qo_n", "                ")}
                __builtin_amdgcn_sched_barrier(0);
{comp1}
                i_c = i_n; vo_c = vo_n; qo_c = qo_n; ha_c = ha_n; qa_c = qa_n;
            }}
            {{
{ld_b1}
                __builtin_amdgcn_sched_barrier(0);
{comp1}
            }}
        }}"""
            ld_hq = _moe_dlc_grp(lambda fn: (
                f"                ha = {fn}_b128_(r, vo_); qa = {fn}_b128_(r, qo_);"
            ), "            ")
            return f"""
        const u32 i_l    = sub_lane >> 3;
        const u32 g_     = sub_lane & 7u;
        const u32 ch_    = g_ >> 1;
        const u32 b_off  = (ch_ << 6) + ((g_ & 1u) << 4);
        const u32 stride = uni_u32_(is_soa ? 2304u : 144u);
        const u32 step_o = uni_u32_(is_soa ? 4608u : 288u);
        const f16x2 nb_  = {{(f16)-1024.0f, (f16)-1024.0f}};
        u32 vo_ = (is_soa ? (2048u + (my_rl << 4)) : row_voff) + i_l * stride;
        u32 qo_ = (is_soa ? ((my_rl << 7) + (g_ << 4)) : (row_voff + 16u + (g_ << 4))) + i_l * stride;
        #pragma clang loop unroll(disable)
        for (u32 i0 = i_l; i0 < nblocks; i0 += 2u) {{
            u32 kb = i0 * 256u + b_off;
            f32x4 b0_ = *(moe_cf32x4p_t)(bp0 + kb), b1_ = *(moe_cf32x4p_t)(bp1 + kb);
            f32x4 b2_ = *(moe_cf32x4p_t)(bp2 + kb), b3_ = *(moe_cf32x4p_t)(bp3 + kb);
            u32x4 qa, ha;
{ld_hq}
            __builtin_amdgcn_sched_barrier(0);
            u32 sc0_, sc1_, m0_, m1_;
            if (is_soa) {{
                u32 soa_sh_ = (0u - (ch_ << 3)) & 31u;
                u32 hi_ = (ch_ >= 2u) ? ha[3] : ha[2];
                u32 lo_ = (ch_ < 2u) ? ha[1] : ((ch_ == 2u) ? ha[2] : ha[3]);
                u32 pk_ = __builtin_amdgcn_alignbit(hi_, lo_, soa_sh_);
                sc0_ = pk_ & 63u; m0_ = (pk_ >> 6u) & 63u; sc1_ = (pk_ >> 12u) & 63u; m1_ = (pk_ >> 18u) & 63u;
            }} else {{
                w12_mall_unpack_q45_scales_(ha[1], ha[2], ha[3], ch_, (ch_ & 1u) * 16u, &sc0_, &sc1_, &m0_, &m1_);
            }}
            float d_ = fp16_to_f32((u16)ha[0]), dm_ = -fp16_to_f32((u16)(ha[0] >> 16));
            float d0_ = d_*(float)sc0_, n0_ = dm_*(float)m0_, d1_ = d_*(float)sc1_, n1_ = dm_*(float)m1_;
            float sl0_=0, sl1_=0, sl2_=0, sl3_=0, bs0_=0, bs1_=0, bs2_=0, bs3_=0;
            #define M4D_Q4K_W_(QW_, KW_) do {{ \\
                u32 wa_, wb_; \\
                moe_u8x4_f16x2_((QW_), nb_, &wa_, &wb_); \\
                {{ f32x4 t0_=*(moe_cf32x4p_t)(bp0+(KW_)); \\
                  bs0_ += (t0_[0]+t0_[1])+(t0_[2]+t0_[3]); \\
                  sl0_=moe_dot2_(wa_,moe_pk_f16_(t0_[0],t0_[1]),sl0_); sl0_=moe_dot2_(wb_,moe_pk_f16_(t0_[2],t0_[3]),sl0_); }} \\
                __builtin_amdgcn_sched_barrier(0); \\
                {{ f32x4 t1_=*(moe_cf32x4p_t)(bp1+(KW_)); \\
                  bs1_ += (t1_[0]+t1_[1])+(t1_[2]+t1_[3]); \\
                  sl1_=moe_dot2_(wa_,moe_pk_f16_(t1_[0],t1_[1]),sl1_); sl1_=moe_dot2_(wb_,moe_pk_f16_(t1_[2],t1_[3]),sl1_); }} \\
                __builtin_amdgcn_sched_barrier(0); \\
                {{ f32x4 t2_=*(moe_cf32x4p_t)(bp2+(KW_)); \\
                  bs2_ += (t2_[0]+t2_[1])+(t2_[2]+t2_[3]); \\
                  sl2_=moe_dot2_(wa_,moe_pk_f16_(t2_[0],t2_[1]),sl2_); sl2_=moe_dot2_(wb_,moe_pk_f16_(t2_[2],t2_[3]),sl2_); }} \\
                __builtin_amdgcn_sched_barrier(0); \\
                {{ f32x4 t3_=*(moe_cf32x4p_t)(bp3+(KW_)); \\
                  bs3_ += (t3_[0]+t3_[1])+(t3_[2]+t3_[3]); \\
                  sl3_=moe_dot2_(wa_,moe_pk_f16_(t3_[0],t3_[1]),sl3_); sl3_=moe_dot2_(wb_,moe_pk_f16_(t3_[2],t3_[3]),sl3_); }} \\
                __builtin_amdgcn_sched_barrier(0); \\
            }} while (0)
            {{
                u32 wa_, wb_;
                moe_u8x4_f16x2_(qa[0] & 0x0f0f0f0fu, nb_, &wa_, &wb_);
                bs0_ += (b0_[0]+b0_[1])+(b0_[2]+b0_[3]); bs1_ += (b1_[0]+b1_[1])+(b1_[2]+b1_[3]);
                bs2_ += (b2_[0]+b2_[1])+(b2_[2]+b2_[3]); bs3_ += (b3_[0]+b3_[1])+(b3_[2]+b3_[3]);
                sl0_=moe_dot2_(wa_,moe_pk_f16_(b0_[0],b0_[1]),sl0_); sl0_=moe_dot2_(wb_,moe_pk_f16_(b0_[2],b0_[3]),sl0_);
                sl1_=moe_dot2_(wa_,moe_pk_f16_(b1_[0],b1_[1]),sl1_); sl1_=moe_dot2_(wb_,moe_pk_f16_(b1_[2],b1_[3]),sl1_);
                sl2_=moe_dot2_(wa_,moe_pk_f16_(b2_[0],b2_[1]),sl2_); sl2_=moe_dot2_(wb_,moe_pk_f16_(b2_[2],b2_[3]),sl2_);
                sl3_=moe_dot2_(wa_,moe_pk_f16_(b3_[0],b3_[1]),sl3_); sl3_=moe_dot2_(wb_,moe_pk_f16_(b3_[2],b3_[3]),sl3_);
                __builtin_amdgcn_sched_barrier(0);
            }}
            #pragma unroll
            for (u32 w_ = 1u; w_ < 4u; ++w_) {{
                M4D_Q4K_W_(qa[w_] & 0x0f0f0f0fu, kb + w_ * 4u);
            }}
            d_0 += d0_*sl0_ + n0_*bs0_; d_1 += d0_*sl1_ + n0_*bs1_; d_2 += d0_*sl2_ + n0_*bs2_; d_3 += d0_*sl3_ + n0_*bs3_;
            sl0_=0; sl1_=0; sl2_=0; sl3_=0; bs0_=0; bs1_=0; bs2_=0; bs3_=0;
            __builtin_amdgcn_sched_barrier(0);
            #pragma unroll
            for (u32 w_ = 0u; w_ < 4u; ++w_) {{
                M4D_Q4K_W_((qa[w_] >> 4) & 0x0f0f0f0fu, kb + 32u + w_ * 4u);
            }}
            #undef M4D_Q4K_W_
            d_0 += d1_*sl0_ + n1_*bs0_; d_1 += d1_*sl1_ + n1_*bs1_; d_2 += d1_*sl2_ + n1_*bs2_; d_3 += d1_*sl3_ + n1_*bs3_;
            vo_ += step_o; qo_ += step_o;
        }}"""

        if tname == "q5_1":
            def _ld_q51_dn(sfx, vo_e, ind):
                return (
                    f"{ind}u32x2 ha_{sfx}, qa_{sfx};\n"
                    f"{ind}u32 _qo_{sfx} = ({vo_e}) + q_delta;\n"
                    + _moe_dlc_grp(lambda fn: (
                        f"{ind}    ha_{sfx} = {fn}_b64_(r, {vo_e}); qa_{sfx} = {fn}_b64_(r, _qo_{sfx});"
                    ), ind)
                )
            if not is_multi:
                ld_b1 = """                u32 kb_ = b_c * 32u + half * 8u;
                f32x4 bl0_ = *(moe_cf32x4p_t)(bp0 + kb_),       bl1_ = *(moe_cf32x4p_t)(bp0 + kb_ + 4u);
                f32x4 bh0_ = *(moe_cf32x4p_t)(bp0 + kb_ + 16u), bh1_ = *(moe_cf32x4p_t)(bp0 + kb_ + 20u);"""
                comp1 = """                float bsum_ = ((bl0_[0]+bl0_[1])+(bl0_[2]+bl0_[3])) + ((bl1_[0]+bl1_[1])+(bl1_[2]+bl1_[3]))
                            + ((bh0_[0]+bh0_[1])+(bh0_[2]+bh0_[3])) + ((bh1_[0]+bh1_[1])+(bh1_[2]+bh1_[3]));
                u32 hlo_ = ha_c[1] >> qh_lo, hhi_ = ha_c[1] >> qh_hi;
                d_0 += fp16_to_f32((u16)ha_c[0]) * (dot4_u8_f32x4_(moe_nib_mask_(qa_c[0])|moe_q5_hb4_(hlo_), bl0_)
                    + dot4_u8_f32x4_(moe_nib_mask_(qa_c[0]>>4)|moe_q5_hb4_(hhi_), bh0_)
                    + dot4_u8_f32x4_(moe_nib_mask_(qa_c[1])|moe_q5_hb4_(hlo_>>4), bl1_)
                    + dot4_u8_f32x4_(moe_nib_mask_(qa_c[1]>>4)|moe_q5_hb4_(hhi_>>4), bh1_)) + fp16_to_f32((u16)(ha_c[0]>>16)) * bsum_;"""
                return f"""
        const u32 bi_l = sub_lane >> 1, half = sub_lane & 1u, sub = bi_l & 1u;
        const u32 vo0     = is_soa ? ((bi_l >> 1) * 768u + 512u + my_rl * 16u + sub * 8u) : (row_voff + bi_l * 24u);
        const u32 q_delta = (is_soa ? ((bi_l >> 1) * 768u + my_rl * 32u + sub * 16u + half * 8u) : (row_voff + bi_l * 24u + 8u + half * 8u)) - vo0;
        const u32 step_o  = uni_u32_(is_soa ? 3072u : 192u);
        const u32 qh_lo = half * 8u, qh_hi = 16u + half * 8u;
        if (bi_l < nblocks) {{
            u32 b_c = bi_l, vo_c = vo0;
{_ld_q51_dn("c", "vo_c", "            ")}
            #pragma clang loop unroll(disable)
            for (u32 b_n = bi_l + 8u; b_n < nblocks; b_n += 8u) {{
{ld_b1}
                u32 vo_n = vo_c + step_o;
{_ld_q51_dn("n", "vo_n", "                ")}
                __builtin_amdgcn_sched_barrier(0);
{comp1}
                b_c = b_n; vo_c = vo_n; ha_c = ha_n; qa_c = qa_n;
            }}
            {{
{ld_b1}
                __builtin_amdgcn_sched_barrier(0);
{comp1}
            }}
        }}"""
            return f"""
        const u32 bi_l = sub_lane >> 1, half = sub_lane & 1u, sub = bi_l & 1u;
        u32 vo = is_soa ? ((bi_l >> 1) * 768u + 512u + my_rl * 16u + sub * 8u) : (row_voff + bi_l * 24u);
        const u32 q_delta = (is_soa ? ((bi_l >> 1) * 768u + my_rl * 32u + sub * 16u + half * 8u) : (row_voff + bi_l * 24u + 8u + half * 8u)) - vo;
        const u32 step_o  = uni_u32_(is_soa ? 3072u : 192u);
        const u32 qh_lo = half * 8u, qh_hi = 16u + half * 8u;
        const f16x2 nb_ = {{(f16)-1024.0f, (f16)-1024.0f}};
        #pragma clang loop unroll(disable)
        for (u32 b0 = bi_l; b0 < nblocks; b0 += 8u) {{
            u32 kb = b0 * 32u + half * 8u;
            f32x4 b0_ = *(moe_cf32x4p_t)(bp0 + kb), b1_ = *(moe_cf32x4p_t)(bp1 + kb);
            f32x4 b2_ = *(moe_cf32x4p_t)(bp2 + kb), b3_ = *(moe_cf32x4p_t)(bp3 + kb);
{_ld_q51_dn("c", "vo", "            ")}
            __builtin_amdgcn_sched_barrier(0);
            float dd = fp16_to_f32((u16)ha_c[0]), dm = fp16_to_f32((u16)(ha_c[0] >> 16));
            u32 hlo = ha_c[1] >> qh_lo, hhi = ha_c[1] >> qh_hi;
            float s0_=0, s1_=0, s2_=0, s3_=0, bs0_=0, bs1_=0, bs2_=0, bs3_=0;
            #define M4D_Q51_C_(QW_, B0_, B1_, B2_, B3_) do {{ \\
                bs0_ += ((B0_)[0]+(B0_)[1])+((B0_)[2]+(B0_)[3]); bs1_ += ((B1_)[0]+(B1_)[1])+((B1_)[2]+(B1_)[3]); \\
                bs2_ += ((B2_)[0]+(B2_)[1])+((B2_)[2]+(B2_)[3]); bs3_ += ((B3_)[0]+(B3_)[1])+((B3_)[2]+(B3_)[3]); \\
                u32 b0a_=moe_pk_f16_((B0_)[0],(B0_)[1]), b0b_=moe_pk_f16_((B0_)[2],(B0_)[3]); \\
                u32 b1a_=moe_pk_f16_((B1_)[0],(B1_)[1]), b1b_=moe_pk_f16_((B1_)[2],(B1_)[3]); \\
                u32 b2a_=moe_pk_f16_((B2_)[0],(B2_)[1]), b2b_=moe_pk_f16_((B2_)[2],(B2_)[3]); \\
                u32 b3a_=moe_pk_f16_((B3_)[0],(B3_)[1]), b3b_=moe_pk_f16_((B3_)[2],(B3_)[3]); \\
                u32 wa_, wb_; \\
                moe_u8x4_f16x2_((QW_), nb_, &wa_, &wb_); \\
                s0_=moe_dot2_(wa_,b0a_,s0_); s0_=moe_dot2_(wb_,b0b_,s0_); \\
                s1_=moe_dot2_(wa_,b1a_,s1_); s1_=moe_dot2_(wb_,b1b_,s1_); \\
                s2_=moe_dot2_(wa_,b2a_,s2_); s2_=moe_dot2_(wb_,b2b_,s2_); \\
                s3_=moe_dot2_(wa_,b3a_,s3_); s3_=moe_dot2_(wb_,b3b_,s3_); \\
                __builtin_amdgcn_sched_barrier(0); \\
            }} while (0)
            M4D_Q51_C_((qa_c[0]&0x0f0f0f0fu)|moe_q5_hb4_(hlo), b0_, b1_, b2_, b3_);
            {{
                f32x4 w0_=*(moe_cf32x4p_t)(bp0+kb+16u), w1_=*(moe_cf32x4p_t)(bp1+kb+16u);
                f32x4 w2_=*(moe_cf32x4p_t)(bp2+kb+16u), w3_=*(moe_cf32x4p_t)(bp3+kb+16u);
                __builtin_amdgcn_sched_barrier(0);
                M4D_Q51_C_(((qa_c[0]>>4)&0x0f0f0f0fu)|moe_q5_hb4_(hhi), w0_, w1_, w2_, w3_);
            }}
            {{
                f32x4 w0_=*(moe_cf32x4p_t)(bp0+kb+4u), w1_=*(moe_cf32x4p_t)(bp1+kb+4u);
                f32x4 w2_=*(moe_cf32x4p_t)(bp2+kb+4u), w3_=*(moe_cf32x4p_t)(bp3+kb+4u);
                __builtin_amdgcn_sched_barrier(0);
                M4D_Q51_C_((qa_c[1]&0x0f0f0f0fu)|moe_q5_hb4_(hlo>>4), w0_, w1_, w2_, w3_);
            }}
            {{
                f32x4 w0_=*(moe_cf32x4p_t)(bp0+kb+20u), w1_=*(moe_cf32x4p_t)(bp1+kb+20u);
                f32x4 w2_=*(moe_cf32x4p_t)(bp2+kb+20u), w3_=*(moe_cf32x4p_t)(bp3+kb+20u);
                __builtin_amdgcn_sched_barrier(0);
                M4D_Q51_C_(((qa_c[1]>>4)&0x0f0f0f0fu)|moe_q5_hb4_(hhi>>4), w0_, w1_, w2_, w3_);
            }}
            #undef M4D_Q51_C_
            d_0 += dd*s0_ + dm*bs0_; d_1 += dd*s1_ + dm*bs1_; d_2 += dd*s2_ + dm*bs2_; d_3 += dd*s3_ + dm*bs3_;
            vo += step_o;
        }}"""

        if tname == "q8_0":
            def _ld_q8_dn(sfx, vo_e, ind):
                return (
                    f"{ind}u16 d_{sfx}; u32x4 qa_{sfx};\n"
                    f"{ind}u32 _qo_{sfx} = ({vo_e}) + q_delta;\n"
                    + _moe_dlc_grp(lambda fn: (
                        f"{ind}    d_{sfx} = {fn}_b16_(r, {vo_e}); qa_{sfx} = {fn}_b128_(r, _qo_{sfx});"
                    ), ind)
                )
            if not is_multi:
                ld_b1 = """                u32 kb_ = b_c * 32u + g2 * 16u;
                f32x4 v0_ = *(moe_cf32x4p_t)(bp0 + kb_),      v1_ = *(moe_cf32x4p_t)(bp0 + kb_ + 4u);
                f32x4 v2_ = *(moe_cf32x4p_t)(bp0 + kb_ + 8u), v3_ = *(moe_cf32x4p_t)(bp0 + kb_ + 12u);"""
                comp1 = """                float b128_ = 128.0f * (((v0_[0]+v0_[1]+v0_[2]+v0_[3]) + (v1_[0]+v1_[1]+v1_[2]+v1_[3]))
                                      + ((v2_[0]+v2_[1]+v2_[2]+v2_[3]) + (v3_[0]+v3_[1]+v3_[2]+v3_[3])));
                d_0 += fp16_to_f32(d_c) * (dot4_u8_f32x4_(qa_c[0]^0x80808080u, v0_) + dot4_u8_f32x4_(qa_c[1]^0x80808080u, v1_)
                                         + dot4_u8_f32x4_(qa_c[2]^0x80808080u, v2_) + dot4_u8_f32x4_(qa_c[3]^0x80808080u, v3_) - b128_);"""
                return f"""
        const u32 bi_l = sub_lane >> 1, g2 = sub_lane & 1u, sub = bi_l & 1u;
        const u32 ho_0    = is_soa ? ((bi_l >> 1) * 1088u + 1024u + my_rl * 4u + sub * 2u) : (row_voff + bi_l * 34u);
        const u32 q_delta = (is_soa ? ((bi_l >> 1) * 1088u + my_rl * 64u + sub * 32u + g2 * 16u) : (row_voff + bi_l * 34u + 2u + g2 * 16u)) - ho_0;
        const u32 step_o  = uni_u32_(is_soa ? 4352u : 272u);
        if (bi_l < nblocks) {{
            u32 b_c = bi_l, vo_c = ho_0;
{_ld_q8_dn("c", "vo_c", "            ")}
            #pragma clang loop unroll(disable)
            for (u32 b_n = bi_l + 8u; b_n < nblocks; b_n += 8u) {{
{ld_b1}
                u32 vo_n = vo_c + step_o;
{_ld_q8_dn("n", "vo_n", "                ")}
                __builtin_amdgcn_sched_barrier(0);
{comp1}
                b_c = b_n; vo_c = vo_n; d_c = d_n; qa_c = qa_n;
            }}
            {{
{ld_b1}
                __builtin_amdgcn_sched_barrier(0);
{comp1}
            }}
        }}"""
            return f"""
        const u32 bi_l = sub_lane >> 1, g2 = sub_lane & 1u, sub = bi_l & 1u;
        u32 vo = is_soa ? ((bi_l >> 1) * 1088u + 1024u + my_rl * 4u + sub * 2u) : (row_voff + bi_l * 34u);
        const u32 q_delta = (is_soa ? ((bi_l >> 1) * 1088u + my_rl * 64u + sub * 32u + g2 * 16u) : (row_voff + bi_l * 34u + 2u + g2 * 16u)) - vo;
        const u32 step_o  = uni_u32_(is_soa ? 4352u : 272u);
        const f16x2 nb_ = {{(f16)-1152.0f, (f16)-1152.0f}};
        #pragma clang loop unroll(disable)
        for (u32 b0 = bi_l; b0 < nblocks; b0 += 8u) {{
            u32 kb = b0 * 32u + g2 * 16u;
            f32x4 b0_ = *(moe_cf32x4p_t)(bp0 + kb), b1_ = *(moe_cf32x4p_t)(bp1 + kb);
            f32x4 b2_ = *(moe_cf32x4p_t)(bp2 + kb), b3_ = *(moe_cf32x4p_t)(bp3 + kb);
{_ld_q8_dn("c", "vo", "            ")}
            __builtin_amdgcn_sched_barrier(0);
            float dd = fp16_to_f32(d_c);
            float s0_=0, s1_=0, s2_=0, s3_=0;
            #define M4D_Q8_W_(QW_, B0_, B1_, B2_, B3_) do {{ \\
                u32 b0a_=moe_pk_f16_((B0_)[0],(B0_)[1]), b0b_=moe_pk_f16_((B0_)[2],(B0_)[3]); \\
                u32 b1a_=moe_pk_f16_((B1_)[0],(B1_)[1]), b1b_=moe_pk_f16_((B1_)[2],(B1_)[3]); \\
                u32 b2a_=moe_pk_f16_((B2_)[0],(B2_)[1]), b2b_=moe_pk_f16_((B2_)[2],(B2_)[3]); \\
                u32 b3a_=moe_pk_f16_((B3_)[0],(B3_)[1]), b3b_=moe_pk_f16_((B3_)[2],(B3_)[3]); \\
                u32 wa_, wb_; \\
                moe_u8x4_f16x2_((QW_) ^ 0x80808080u, nb_, &wa_, &wb_); \\
                s0_=moe_dot2_(wa_,b0a_,s0_); s0_=moe_dot2_(wb_,b0b_,s0_); \\
                s1_=moe_dot2_(wa_,b1a_,s1_); s1_=moe_dot2_(wb_,b1b_,s1_); \\
                s2_=moe_dot2_(wa_,b2a_,s2_); s2_=moe_dot2_(wb_,b2b_,s2_); \\
                s3_=moe_dot2_(wa_,b3a_,s3_); s3_=moe_dot2_(wb_,b3b_,s3_); \\
                __builtin_amdgcn_sched_barrier(0); \\
            }} while (0)
            M4D_Q8_W_(qa_c[0], b0_, b1_, b2_, b3_);
            #pragma unroll
            for (u32 w_ = 1u; w_ < 4u; ++w_) {{
                u32 kw_ = kb + w_ * 4u;
                f32x4 w0_=*(moe_cf32x4p_t)(bp0+kw_), w1_=*(moe_cf32x4p_t)(bp1+kw_);
                f32x4 w2_=*(moe_cf32x4p_t)(bp2+kw_), w3_=*(moe_cf32x4p_t)(bp3+kw_);
                __builtin_amdgcn_sched_barrier(0);
                M4D_Q8_W_(qa_c[w_], w0_, w1_, w2_, w3_);
            }}
            #undef M4D_Q8_W_
            d_0 += dd*s0_; d_1 += dd*s1_; d_2 += dd*s2_; d_3 += dd*s3_;
            vo += step_o;
        }}"""

        # mxfp4
        def _ld_mx4_dn(sfx, vo_e, ind):
            return (
                f"{ind}u8 e_{sfx}; u32x2 qa_{sfx};\n"
                f"{ind}u32 _qo_{sfx} = ({vo_e}) + q_delta;\n"
                + _moe_dlc_grp(lambda fn: (
                    f"{ind}    e_{sfx} = {fn}_b8_(r, {vo_e}); qa_{sfx} = {fn}_b64_(r, _qo_{sfx});"
                ), ind)
            )
        if not is_multi:
            ld_b1 = """                u32 kb_ = b_c * 32u + half * 8u;
                f32x4 bl0_ = *(moe_cf32x4p_t)(bp0 + kb_),       bl1_ = *(moe_cf32x4p_t)(bp0 + kb_ + 4u);
                f32x4 bh0_ = *(moe_cf32x4p_t)(bp0 + kb_ + 16u), bh1_ = *(moe_cf32x4p_t)(bp0 + kb_ + 20u);"""
            comp1 = """                float s0_ = 0.0f, s1_ = 0.0f;
                moe_fp4_dot4_lo_(qa_c[0], bl0_, &s0_, &s1_);
                moe_fp4_dot4_hi_(qa_c[0], bh0_, &s0_, &s1_);
                moe_fp4_dot4_lo_(qa_c[1], bl1_, &s0_, &s1_);
                moe_fp4_dot4_hi_(qa_c[1], bh1_, &s0_, &s1_);
                d_0 += e8m0_half(e_c) * (s0_ + s1_);"""
            return f"""
        const u32 bi_l = sub_lane >> 1, half = sub_lane & 1u, sub = bi_l & 1u;
        const u32 ho_0    = is_soa ? ((bi_l >> 1) * 136u + 128u + my_rl * 2u + sub) : (row_voff + bi_l * 17u);
        const u32 q_delta = (is_soa ? ((bi_l >> 1) * 136u + my_rl * 32u + sub * 16u + half * 8u) : (row_voff + bi_l * 17u + 1u + half * 8u)) - ho_0;
        const u32 step_o  = uni_u32_(is_soa ? 544u : 136u);
        if (bi_l < nblocks) {{
            u32 b_c = bi_l, vo_c = ho_0;
{_ld_mx4_dn("c", "vo_c", "            ")}
            #pragma clang loop unroll(disable)
            for (u32 b_n = bi_l + 8u; b_n < nblocks; b_n += 8u) {{
{ld_b1}
                u32 vo_n = vo_c + step_o;
{_ld_mx4_dn("n", "vo_n", "                ")}
                __builtin_amdgcn_sched_barrier(0);
{comp1}
                b_c = b_n; vo_c = vo_n; e_c = e_n; qa_c = qa_n;
            }}
            {{
{ld_b1}
                __builtin_amdgcn_sched_barrier(0);
{comp1}
            }}
        }}"""
        return f"""
        const u32 bi_l = sub_lane >> 1, half = sub_lane & 1u, sub = bi_l & 1u;
        u32 vo = is_soa ? ((bi_l >> 1) * 136u + 128u + my_rl * 2u + sub) : (row_voff + bi_l * 17u);
        const u32 q_delta = (is_soa ? ((bi_l >> 1) * 136u + my_rl * 32u + sub * 16u + half * 8u) : (row_voff + bi_l * 17u + 1u + half * 8u)) - vo;
        const u32 step_o  = uni_u32_(is_soa ? 544u : 136u);
        #pragma clang loop unroll(disable)
        for (u32 b0 = bi_l; b0 < nblocks; b0 += 8u) {{
            u32 kb = b0 * 32u + half * 8u;
            f32x4 b0_ = *(moe_cf32x4p_t)(bp0 + kb), b1_ = *(moe_cf32x4p_t)(bp1 + kb);
            f32x4 b2_ = *(moe_cf32x4p_t)(bp2 + kb), b3_ = *(moe_cf32x4p_t)(bp3 + kb);
{_ld_mx4_dn("c", "vo", "            ")}
            __builtin_amdgcn_sched_barrier(0);
            float dd = e8m0_half(e_c);
            float s0_=0, s1_=0, s2_=0, s3_=0;
            #define M4D_MX_C_(FN_, QW_, B0_, B1_, B2_, B3_) do {{ \\
                u32 b0a_=moe_pk_f16_((B0_)[0],(B0_)[1]), b0b_=moe_pk_f16_((B0_)[2],(B0_)[3]); \\
                u32 b1a_=moe_pk_f16_((B1_)[0],(B1_)[1]), b1b_=moe_pk_f16_((B1_)[2],(B1_)[3]); \\
                u32 b2a_=moe_pk_f16_((B2_)[0],(B2_)[1]), b2b_=moe_pk_f16_((B2_)[2],(B2_)[3]); \\
                u32 b3a_=moe_pk_f16_((B3_)[0],(B3_)[1]), b3b_=moe_pk_f16_((B3_)[2],(B3_)[3]); \\
                u32 wa_, wb_; \\
                FN_((QW_), &wa_, &wb_); \\
                s0_=moe_dot2_(wa_,b0a_,s0_); s0_=moe_dot2_(wb_,b0b_,s0_); \\
                s1_=moe_dot2_(wa_,b1a_,s1_); s1_=moe_dot2_(wb_,b1b_,s1_); \\
                s2_=moe_dot2_(wa_,b2a_,s2_); s2_=moe_dot2_(wb_,b2b_,s2_); \\
                s3_=moe_dot2_(wa_,b3a_,s3_); s3_=moe_dot2_(wb_,b3b_,s3_); \\
                __builtin_amdgcn_sched_barrier(0); \\
            }} while (0)
            M4D_MX_C_(moe_fp4_lo_f16x2_, qa_c[0], b0_, b1_, b2_, b3_);
            {{
                f32x4 w0_=*(moe_cf32x4p_t)(bp0+kb+16u), w1_=*(moe_cf32x4p_t)(bp1+kb+16u);
                f32x4 w2_=*(moe_cf32x4p_t)(bp2+kb+16u), w3_=*(moe_cf32x4p_t)(bp3+kb+16u);
                __builtin_amdgcn_sched_barrier(0);
                M4D_MX_C_(moe_fp4_hi_f16x2_, qa_c[0], w0_, w1_, w2_, w3_);
            }}
            {{
                f32x4 w0_=*(moe_cf32x4p_t)(bp0+kb+4u), w1_=*(moe_cf32x4p_t)(bp1+kb+4u);
                f32x4 w2_=*(moe_cf32x4p_t)(bp2+kb+4u), w3_=*(moe_cf32x4p_t)(bp3+kb+4u);
                __builtin_amdgcn_sched_barrier(0);
                M4D_MX_C_(moe_fp4_lo_f16x2_, qa_c[1], w0_, w1_, w2_, w3_);
            }}
            {{
                f32x4 w0_=*(moe_cf32x4p_t)(bp0+kb+20u), w1_=*(moe_cf32x4p_t)(bp1+kb+20u);
                f32x4 w2_=*(moe_cf32x4p_t)(bp2+kb+20u), w3_=*(moe_cf32x4p_t)(bp3+kb+20u);
                __builtin_amdgcn_sched_barrier(0);
                M4D_MX_C_(moe_fp4_hi_f16x2_, qa_c[1], w0_, w1_, w2_, w3_);
            }}
            #undef M4D_MX_C_
            d_0 += dd*s0_; d_1 += dd*s1_; d_2 += dd*s2_; d_3 += dd*s3_;
            vo += step_o;
        }}"""

    for mmax in (4,):
        m_acc = 8
        tot_decls = " ".join(f"float tot{t} = 0.0f;" for t in range(m_acc))
        tot_reds = (
            "\n".join(f"    tot{t} = w9a_warp_sum16_dpp_(tot{t});" for t in range(4))
            + "\n    if (m > 4u) {\n"
            + "\n".join(f"        tot{t} = w9a_warp_sum16_dpp_(tot{t});" for t in range(4, 8))
            + "\n    }"
        )
        tot_sts = (
            "        const u32 tok_base_e = uni_u32_(WG_Y() * 8u);\n"
            + "\n".join(
                f"        if (tok_base_e + {t}u < m) *(moe_f32p_t)(c + (u64)(tok_base_e + {t}u) * c_nb1 + (u64)my_row * c_nb0) = tot{t};"
                for t in range(m_acc))
        )
        for tname in ("q5_1", "q4_k", "q8_0", "mxfp4"):
            nblk_decl = "const u32 nblocks = k >> 8;" if tname == "q4_k" else "const u32 nblocks = k >> 5;"
            std_hdr = """    const u32 u_lo = probs ? 0u : uni_u32_(WG_Y());
    const u32 u_hi = probs ? n_valid : (u_lo + 1u);
    if (!probs && u_lo >= uni_u32_(tasks_buf[0])) return;"""
            std_neg = """        if (!probs && expert < 0) {
            if (sub_lane == 15u && (row_half == 0u || has1)) {
                u64 _ro = (u64)my_row * c_nb0;
                *(moe_f32p_t)(c + (u64)(p0 & 0xffffu) * p_nb1 + (u64)(p0 >> 16) * p_nb2 + _ro) = 0.0f;
                if (cnt > 1u) *(moe_f32p_t)(c + (u64)(p1 & 0xffffu) * p_nb1 + (u64)(p1 >> 16) * p_nb2 + _ro) = 0.0f;
                if (cnt > 2u) *(moe_f32p_t)(c + (u64)(p2 & 0xffffu) * p_nb1 + (u64)(p2 >> 16) * p_nb2 + _ro) = 0.0f;
                if (cnt > 3u) *(moe_f32p_t)(c + (u64)(p3 & 0xffffu) * p_nb1 + (u64)(p3 >> 16) * p_nb2 + _ro) = 0.0f;
            }
            return;
        }"""
            std_c1 = """            if (!probs) {
                const u32 act_op = uni_u32_((kfd_slc >> 8) & 7u);
                float v0 = moe_act_eval_(w9a_warp_sum16_dpp_(sa_v * d_0 + bd_v), act_op);
                if (sub_lane == 15u && (row_half == 0u || has1))
                    *(moe_f32p_t)(c + (u64)s0_ * p_nb1 + (u64)t0_ * p_nb2 + (u64)my_row * c_nb0) = v0;
                return;
            }"""
            std_cm = """            if (!probs) {
                const u32 act_op = uni_u32_((kfd_slc >> 8) & 7u);
                float v0 = moe_act_eval_(w9a_warp_sum16_dpp_(sa_v * d_0 + bd_v), act_op);
                float v1 = moe_act_eval_(w9a_warp_sum16_dpp_(sa_v * d_1 + bd_v), act_op);
                float v2 = (cnt > 2u) ? moe_act_eval_(w9a_warp_sum16_dpp_(sa_v * d_2 + bd_v), act_op) : 0.0f;
                float v3 = (cnt > 3u) ? moe_act_eval_(w9a_warp_sum16_dpp_(sa_v * d_3 + bd_v), act_op) : 0.0f;
                if (sub_lane == 15u && (row_half == 0u || has1)) {
                    u64 _ro = (u64)my_row * c_nb0;
                    *(moe_f32p_t)(c + (u64)s0_ * p_nb1 + (u64)t0_ * p_nb2 + _ro) = v0;
                    *(moe_f32p_t)(c + (u64)s1_ * p_nb1 + (u64)t1_ * p_nb2 + _ro) = v1;
                    if (cnt > 2u) *(moe_f32p_t)(c + (u64)s2_ * p_nb1 + (u64)t2_ * p_nb2 + _ro) = v2;
                    if (cnt > 3u) *(moe_f32p_t)(c + (u64)s3_ * p_nb1 + (u64)t3_ * p_nb2 + _ro) = v3;
                }
                return;
            }"""
            flt_cond = "probs && m > 8u"
            for csfx, ld in (("", "moe_ld_rt"),):
                body = f"""    const u32 lane = LID_X() & 31u;
    const u32 wid  = uni_u32_(LID_X() >> 5);
    const u32 ni0  = uni_u32_((WG_X() * 2u + wid) * 2u);
    if (ni0 >= n) return;
    const bool has1 = (ni0 + 1u) < n;
    const u32 row_half = lane >> 4;
    const u32 sub_lane = lane & 15u;
    const u32 my_row   = (row_half != 0u && has1) ? (ni0 + 1u) : ni0;
    const u32 my_rl    = my_row & {3 if tname == "mxfp4" else 15}u;
    const bool use_dlc = (uni_u32_(kfd_slc & 1u) != 0u);
    const bool is_soa  = (uni_u32_(kfd_slc & 2u) != 0u);
    const u32 n_valid  = uni_u32_(tasks_buf[1]);
{std_hdr}
    {nblk_decl}
    const u32 row_bytes = {rbytes_map[tname]};
    const u32 rbytes    = is_soa ? (row_bytes * {4 if tname == "mxfp4" else 16}u) : (u32)(has1 ? (a_nb1 + row_bytes) : row_bytes);
    const u32 row_voff  = (row_half != 0u && has1) ? (u32)a_nb1 : 0u;
    moe_cptr_t row0_base = as + (u64)(is_soa ? (ni0 & ~{3 if tname == "mxfp4" else 15}u) : ni0) * a_nb1;
    {tot_decls}
    #pragma clang loop unroll(disable)
    for (u32 u = u_lo; u < u_hi; ++u) {{
        const u32 tbase  = 4u + u * 6u;
        const i32 expert = (i32)uni_u32_(tasks_buf[tbase + 0u]);
        const u32 cnt    = uni_u32_(tasks_buf[tbase + 1u]);
        const u32 p0     = uni_u32_(tasks_buf[tbase + 2u]);
        const u32 p1     = (cnt > 1u) ? uni_u32_(tasks_buf[tbase + 3u]) : p0;
        const u32 p2     = (cnt > 2u) ? uni_u32_(tasks_buf[tbase + 4u]) : p0;
        const u32 p3     = (cnt > 3u) ? uni_u32_(tasks_buf[tbase + 5u]) : p0;
{std_neg}
        if ({flt_cond}) {{
            const u32 tok_base_f = uni_u32_(WG_Y() * 8u);
            bool any_in = ((p0 >> 16) - tok_base_f) < 8u;
            if (!any_in && cnt > 1u) any_in = ((p1 >> 16) - tok_base_f) < 8u;
            if (!any_in && cnt > 2u) any_in = ((p2 >> 16) - tok_base_f) < 8u;
            if (!any_in && cnt > 3u) any_in = ((p3 >> 16) - tok_base_f) < 8u;
            if (!any_in) continue;
        }}
{pair_ptrs_w13d}
        __amdgpu_buffer_rsrc_t r = moe_buf_rsrc_(row0_base + (u64)(u32)expert * a_nb2, rbytes);
        float sa_v = (scale_as && sa_mode != 0u) ? moe_load_sa_(scale_as, sa_mode, (u32)expert, my_row, sa_nb0, sa_nb1) : 1.0f;
        float bd_v = (bd && sub_lane == 0u) ? *(moe_cf32p_t)(bd + (u64)(u32)expert * bd_nb1 + (u64)my_row * 4u) : 0.0f;
        if (cnt == 1u) {{
            float d_0 = 0.0f;
{dn_m4_loop(tname, ld, False)}
{std_c1}
            float pr0 = *(moe_cf32p_t)(probs + (u64)s0_ * p_nb1 + (u64)t0_ * p_nb2);
            float w0  = (pr0 * sa_v) * d_0 + pr0 * bd_v;
            {dn_m4_accum(m_acc, "t0_", "w0")}
        }} else {{
            float d_0 = 0.0f, d_1 = 0.0f, d_2 = 0.0f, d_3 = 0.0f;
{dn_m4_loop(tname, ld, True)}
{std_cm}
            float pr0 = *(moe_cf32p_t)(probs + (u64)s0_ * p_nb1 + (u64)t0_ * p_nb2);
            float pr1 = *(moe_cf32p_t)(probs + (u64)s1_ * p_nb1 + (u64)t1_ * p_nb2);
            float w0  = (pr0 * sa_v) * d_0 + pr0 * bd_v;
            float w1  = (pr1 * sa_v) * d_1 + pr1 * bd_v;
            {dn_m4_accum(m_acc, "t0_", "w0")}
            {dn_m4_accum(m_acc, "t1_", "w1")}
            if (cnt > 2u) {{
                float pr2 = *(moe_cf32p_t)(probs + (u64)s2_ * p_nb1 + (u64)t2_ * p_nb2);
                float w2  = (pr2 * sa_v) * d_2 + pr2 * bd_v;
                {dn_m4_accum(m_acc, "t2_", "w2")}
            }}
            if (cnt > 3u) {{
                float pr3 = *(moe_cf32p_t)(probs + (u64)s3_ * p_nb1 + (u64)t3_ * p_nb2);
                float w3  = (pr3 * sa_v) * d_3 + pr3 * bd_v;
                {dn_m4_accum(m_acc, "t3_", "w3")}
            }}
        }}
    }}
{tot_reds}
    if (sub_lane == 15u && (row_half == 0u || has1)) {{
{tot_sts}
    }}
"""
                out.append(emit_kernel(f"k_moe_down_wsum_m{mmax}_{tname}", core_dn_m4_params + ["u32 kfd_slc"], body, occ_64_w12))


    # =========================================================================
    # SECTION 3: PREFILL WMMA BK=32 A-LOADER CODEGEN FOR ALL 20 QUANTS!
    # =========================================================================
    MOE_NIBBLE_SPLIT = ("q5_1", "mxfp4", "q4_0", "q4_1", "q5_0", "iq4_nl", "iq4_xs")
    MOE_IQ_LDS_GRIDS = {
        "iq1_m":   ("moe_iq1s_grid_u32",   2048),  # 8192 B -> 24+8 = 32 KiB (2 WGs/CU!)
        "iq1_s":   ("moe_iq1s_grid_u32",   2048),  # 8192 B -> 24+8 = 32 KiB (2 WGs/CU!)
        "iq2_s":   ("moe_iq2s_grid_u32",   1024),  # 4096 B -> 24+4 = 28 KiB (2 WGs/CU!)
        "iq2_xs":  ("moe_iq2xs_grid_u32",  512),   # 2048 B -> 24+2 = 26 KiB (2 WGs/CU!)
        "iq2_xxs": ("moe_iq2xxs_grid_u32", 256),   # 1024 B -> 24+1 = 25 KiB (2 WGs/CU!)
        "iq3_s":   ("iq3s_grid",           512),   # 2048 B -> 24+2 = 26 KiB (2 WGs/CU!)
        "iq3_xxs": ("iq3xxs_grid",         256),   # 1024 B -> 24+1 = 25 KiB (2 WGs/CU!)
    }

    def _moe_iq_grid_lds(tname):
        if tname not in MOE_IQ_LDS_GRIDS:
            return "", ""
        gname, cnt = MOE_IQ_LDS_GRIDS[tname]
        iters = cnt // 256
        decl = f"    __attribute__((address_space(3), aligned(16))) static u32 lds_g[{cnt}];"
        init = f"""    #pragma unroll
    for (u32 _gi = 0u; _gi < {iters}u; ++_gi) lds_g[tid + _gi * 256u] = {gname}[tid + _gi * 256u];
    BARRIER();"""
        return decl, init

    def _moe_a_codegen(tname, base_nm, rsrc_nm, slc_nm, nb1_nm, pfx, use_lds_g=True):
        bsz, bby = BLK_INFO[tname]
        rb = f"(u64)(k >> {5 if bsz == 32 else 8}) * {bby}u"

        def _ld(kind, bo_e):
            if kind == "b8":
                return f"({slc_nm} ? moe_ld_slc_b8_({rsrc_nm}, (u32)({bo_e})) : *({base_nm} + ({bo_e})))"
            if kind == "b16":
                return f"({slc_nm} ? moe_ld_slc_b16_({rsrc_nm}, (u32)({bo_e})) : *(const __attribute__((address_space(1))) moe_u16_u *)({base_nm} + ({bo_e})))"
            if kind == "b32":
                return f"({slc_nm} ? moe_ld_slc_b32_({rsrc_nm}, (u32)({bo_e})) : *(const __attribute__((address_space(1))) moe_u32_u *)({base_nm} + ({bo_e})))"
            if kind == "b64":
                return f"({slc_nm} ? moe_ld_slc_b64_({rsrc_nm}, (u32)({bo_e})) : *(const __attribute__((address_space(1))) moe_u32x2_u *)({base_nm} + ({bo_e})))"
            return f"({slc_nm} ? moe_ld_slc_b128_({rsrc_nm}, (u32)({bo_e})) : *(const __attribute__((address_space(1))) moe_u32x4_u *)({base_nm} + ({bo_e})))"

        if tname == "q4_k":
            row_bytes = "(u64)(k >> 8) * 144u"
            decls = f"u32x4 {pfx}hdr = {{0,0,0,0}}, {pfx}q0 = {{0,0,0,0}};"
            def load_fn(sb_e, ch_e, is_pro):
                c_hdr = "true" if is_pro else f"({ch_e} == 0u)"
                c_q0  = "true" if is_pro else f"(({ch_e} & 1u) == 0u)"
                return f"""
            if (a_row_ok) {{
                const u64 sbo_ = a_row_off + (u64)({sb_e}) * (is_soa_a ? 2304u : 144u);
                if ({c_hdr}) {{
                    const u64 ho_ = sbo_ + (u64)(is_soa_a ? (2048u + (sr2 & 15u) * 16u) : 0u);
                    {pfx}hdr = {slc_nm} ? moe_ld_slc_b128_({rsrc_nm}, (u32)ho_)
                                        : *(const __attribute__((address_space(1))) moe_u32x4_u *)({base_nm} + ho_);
                }}
                if ({c_q0}) {{
                    const u64 qo_ = sbo_ + (u64)((is_soa_a ? ((sr2 & 15u) * 128u) : 16u) + ((u32)({ch_e}) >> 1) * 32u + g2 * 16u);
                    {pfx}q0 = {slc_nm} ? moe_ld_slc_b128_({rsrc_nm}, (u32)qo_)
                                       : *(const __attribute__((address_space(1))) moe_u32x4_u *)({base_nm} + qo_);
                }}
            }}"""
            def commit_fn(lds_dst, ch_e):
                return f"""
            if (a_row_ok) {{
                float d_ = fp16_to_f32((u16){pfx}hdr[0]);
                float dm_ = -fp16_to_f32((u16)({pfx}hdr[0] >> 16));
                u32 j_ = {ch_e};
                u32 sc_, mv_;
                if (is_soa_a) {{
                    u32 c_ = j_ >> 1;
                    u32 soa_sh_ = (0u - (c_ << 3)) & 31u;
                    u32 hi_ = (c_ >= 2u) ? {pfx}hdr[3] : {pfx}hdr[2];
                    u32 lo_ = (c_ < 2u) ? {pfx}hdr[1] : ((c_ == 2u) ? {pfx}hdr[2] : {pfx}hdr[3]);
                    u32 pk_ = __builtin_amdgcn_alignbit(hi_, lo_, soa_sh_);
                    if (j_ & 1u) pk_ >>= 12u;
                    sc_ = pk_ & 63u;
                    mv_ = (pk_ >> 6u) & 63u;
                }} else {{
                    u32 sw0_ = {pfx}hdr[1], sw1_ = {pfx}hdr[2], sw2_ = {pfx}hdr[3];
                    u32 sh8_ = (j_ & 3u) * 8u;
                    if (j_ < 4u) {{ sc_ = (sw0_ >> sh8_) & 63u; mv_ = (sw1_ >> sh8_) & 63u; }}
                    else {{ sc_ = ((sw2_ >> sh8_) & 15u) | ((sw0_ >> (sh8_ + 2u)) & 48u); mv_ = ((sw2_ >> (sh8_ + 4u)) & 15u) | ((sw1_ >> (sh8_ + 2u)) & 48u); }}
                }}
                f16 dl_ = (f16)(d_ * (float)sc_), ml_ = (f16)(dm_ * (float)mv_);
                f16x2 dl2_ = {{dl_, dl_}}, ml2_ = {{ml_, ml_}};
                u32 sh_ = (j_ & 1u) * 4u;
                u32x2 a0_ = w9b_pack_u8_fma_(({pfx}q0[0] >> sh_) & 0x0f0f0f0fu, dl2_, ml2_);
                u32x2 a1_ = w9b_pack_u8_fma_(({pfx}q0[1] >> sh_) & 0x0f0f0f0fu, dl2_, ml2_);
                *(__attribute__((address_space(3))) u32x4 *)({lds_dst} + la_o0) = (u32x4){{a0_[0], a0_[1], a1_[0], a1_[1]}};
                a0_ = w9b_pack_u8_fma_(({pfx}q0[2] >> sh_) & 0x0f0f0f0fu, dl2_, ml2_);
                a1_ = w9b_pack_u8_fma_(({pfx}q0[3] >> sh_) & 0x0f0f0f0fu, dl2_, ml2_);
                *(__attribute__((address_space(3))) u32x4 *)({lds_dst} + la_o1) = (u32x4){{a0_[0], a0_[1], a1_[0], a1_[1]}};
            }} else {{
                *(__attribute__((address_space(3))) u32x4 *)({lds_dst} + la_o0) = (u32x4){{0,0,0,0}};
                *(__attribute__((address_space(3))) u32x4 *)({lds_dst} + la_o1) = (u32x4){{0,0,0,0}};
            }}"""
            return row_bytes, True, decls, load_fn, commit_fn

        if tname == "q5_1":
            row_bytes = "(u64)(k >> 5) * 24u"
            decls = f"u32x2 {pfx}hdr = {{0,0}}, {pfx}q0 = {{0,0}};"
            def load_fn(kblk_e, ch_e, is_pro):
                return f"""
            if (a_row_ok) {{
                u64 ho_, qo_;
                if (is_soa_a) {{
                    const u32 kb_ = (u32)({kblk_e});
                    const u64 tb_ = a_row_off + (u64)(kb_ >> 1) * 768u;
                    const u32 rl_ = sr2 & 15u, sub_ = kb_ & 1u;
                    ho_ = tb_ + (u64)(512u + rl_ * 16u + sub_ * 8u);
                    qo_ = tb_ + (u64)(rl_ * 32u + sub_ * 16u + g2 * 8u);
                }} else {{
                    const u64 bo_ = a_row_off + (u64)({kblk_e}) * 24u;
                    ho_ = bo_;
                    qo_ = bo_ + (u64)(8u + g2 * 8u);
                }}
                if ({slc_nm}) {{
                    {pfx}hdr = moe_ld_slc_b64_({rsrc_nm}, (u32)ho_);
                    {pfx}q0  = moe_ld_slc_b64_({rsrc_nm}, (u32)qo_);
                }} else {{
                    {pfx}hdr = *(const __attribute__((address_space(1))) moe_u32x2_u *)({base_nm} + ho_);
                    {pfx}q0  = *(const __attribute__((address_space(1))) moe_u32x2_u *)({base_nm} + qo_);
                }}
            }} else {{ {pfx}hdr = (u32x2){{0,0}}; {pfx}q0 = (u32x2){{0,0}}; }}"""
            def commit_fn(lds_dst, ch_e):
                return f"""
            if (a_row_ok) {{
                union {{ u16 u; f16 f; }} hd_, hm_;
                hd_.u = (u16){pfx}hdr[0]; hm_.u = (u16)({pfx}hdr[0] >> 16);
                f16x2 dl2_ = {{hd_.f, hd_.f}}, ml2_ = {{hm_.f, hm_.f}};
                u32 hlo_ = {pfx}hdr[1] >> (g2 * 8u), hhi_ = {pfx}hdr[1] >> (16u + g2 * 8u);
                u32x2 a0_ = w9b_pack_u8_fma_(({pfx}q0[0] & 0x0f0f0f0fu) | moe_q5_hb4_(hlo_), dl2_, ml2_);
                u32x2 a1_ = w9b_pack_u8_fma_(({pfx}q0[1] & 0x0f0f0f0fu) | moe_q5_hb4_(hlo_ >> 4), dl2_, ml2_);
                *(__attribute__((address_space(3))) u32x4 *)({lds_dst} + la_lo) = (u32x4){{a0_[0], a0_[1], a1_[0], a1_[1]}};
                a0_ = w9b_pack_u8_fma_((({pfx}q0[0] >> 4) & 0x0f0f0f0fu) | moe_q5_hb4_(hhi_), dl2_, ml2_);
                a1_ = w9b_pack_u8_fma_((({pfx}q0[1] >> 4) & 0x0f0f0f0fu) | moe_q5_hb4_(hhi_ >> 4), dl2_, ml2_);
                *(__attribute__((address_space(3))) u32x4 *)({lds_dst} + la_hi) = (u32x4){{a0_[0], a0_[1], a1_[0], a1_[1]}};
            }} else {{
                *(__attribute__((address_space(3))) u32x4 *)({lds_dst} + la_lo) = (u32x4){{0,0,0,0}};
                *(__attribute__((address_space(3))) u32x4 *)({lds_dst} + la_hi) = (u32x4){{0,0,0,0}};
            }}"""
            return row_bytes, False, decls, load_fn, commit_fn

        if tname == "mxfp4":
            row_bytes = "(u64)(k >> 5) * 17u"
            decls = f"u8 {pfx}e = 0u; u32x2 {pfx}q0 = {{0,0}};"
            def load_fn(kblk_e, ch_e, is_pro):
                return f"""
            if (a_row_ok) {{
                u64 eo_, qo_;
                if (is_soa_a) {{
                    const u32 kb_ = (u32)({kblk_e});
                    const u64 tb_ = a_row_off + (u64)(kb_ >> 1) * 136u;
                    const u32 rl_ = sr2 & 3u, sub_ = kb_ & 1u;
                    eo_ = tb_ + (u64)(128u + rl_ * 2u + sub_);
                    qo_ = tb_ + (u64)(rl_ * 32u + sub_ * 16u + g2 * 8u);
                }} else {{
                    const u64 bo_ = a_row_off + (u64)({kblk_e}) * 17u;
                    eo_ = bo_;
                    qo_ = bo_ + (u64)(1u + g2 * 8u);
                }}
                if ({slc_nm}) {{
                    {pfx}e  = moe_ld_slc_b8_({rsrc_nm}, (u32)eo_);
                    {pfx}q0 = moe_ld_slc_b64_({rsrc_nm}, (u32)qo_);
                }} else {{
                    {pfx}e  = *({base_nm} + eo_);
                    {pfx}q0 = *(const __attribute__((address_space(1))) moe_u32x2_u *)({base_nm} + qo_);
                }}
            }} else {{ {pfx}e = 0u; {pfx}q0 = (u32x2){{0,0}}; }}"""
            def commit_fn(lds_dst, ch_e):
                return f"""
            if (a_row_ok) {{
                const u32 e8_ = {pfx}e;
                if (__builtin_expect(e8_ >= 114u && e8_ <= 140u, 1)) {{
                    union {{ u16 u; f16 f; }} hd_; hd_.u = (u16)((e8_ - 113u) << 10);
                    f16x2 dv_ = {{hd_.f, hd_.f}};
                    u32x2 a0_ = w13c_fp4_lo_f16x4_({pfx}q0[0], dv_), a1_ = w13c_fp4_lo_f16x4_({pfx}q0[1], dv_);
                    *(__attribute__((address_space(3))) u32x4 *)({lds_dst} + la_lo) = (u32x4){{a0_[0], a0_[1], a1_[0], a1_[1]}};
                    a0_ = w13c_fp4_hi_f16x4_({pfx}q0[0], dv_); a1_ = w13c_fp4_hi_f16x4_({pfx}q0[1], dv_);
                    *(__attribute__((address_space(3))) u32x4 *)({lds_dst} + la_hi) = (u32x4){{a0_[0], a0_[1], a1_[0], a1_[1]}};
                }} else {{
                    f16 dh_ = (f16)e8m0_half((u8)e8_);
                    f16x2 dv_ = {{dh_, dh_}};
                    *(__attribute__((address_space(3))) u32x4 *)({lds_dst} + la_lo) = (u32x4){{
                        pack_fp4_pair_e_(e8_, dv_, {pfx}q0[0]&15u, ({pfx}q0[0]>>8)&15u),
                        pack_fp4_pair_e_(e8_, dv_, ({pfx}q0[0]>>16)&15u, ({pfx}q0[0]>>24)&15u),
                        pack_fp4_pair_e_(e8_, dv_, {pfx}q0[1]&15u, ({pfx}q0[1]>>8)&15u),
                        pack_fp4_pair_e_(e8_, dv_, ({pfx}q0[1]>>16)&15u, ({pfx}q0[1]>>24)&15u)}};
                    *(__attribute__((address_space(3))) u32x4 *)({lds_dst} + la_hi) = (u32x4){{
                        pack_fp4_pair_e_(e8_, dv_, ({pfx}q0[0]>>4)&15u, ({pfx}q0[0]>>12)&15u),
                        pack_fp4_pair_e_(e8_, dv_, ({pfx}q0[0]>>20)&15u, ({pfx}q0[0]>>28)&15u),
                        pack_fp4_pair_e_(e8_, dv_, ({pfx}q0[1]>>4)&15u, ({pfx}q0[1]>>12)&15u),
                        pack_fp4_pair_e_(e8_, dv_, ({pfx}q0[1]>>20)&15u, ({pfx}q0[1]>>28)&15u)}};
                }}
            }} else {{
                *(__attribute__((address_space(3))) u32x4 *)({lds_dst} + la_lo) = (u32x4){{0,0,0,0}};
                *(__attribute__((address_space(3))) u32x4 *)({lds_dst} + la_hi) = (u32x4){{0,0,0,0}};
            }}"""
            return row_bytes, False, decls, load_fn, commit_fn

        if tname == "q8_0":
            row_bytes = "(u64)(k >> 5) * 34u"
            decls = f"u16 {pfx}d = 0u; u32x4 {pfx}q = {{0,0,0,0}};"
            def load_fn(kblk_e, ch_e, is_pro):
                return f"""
            if (a_row_ok) {{
                u64 do_, qo_;
                if (is_soa_a) {{
                    const u32 kb_ = (u32)({kblk_e});
                    const u64 tb_ = a_row_off + (u64)(kb_ >> 1) * 1088u;
                    const u32 rl_ = sr2 & 15u, sub_ = kb_ & 1u;
                    do_ = tb_ + (u64)(1024u + rl_ * 4u + sub_ * 2u);
                    qo_ = tb_ + (u64)(rl_ * 64u + sub_ * 32u + g2 * 16u);
                }} else {{
                    const u64 bo_ = a_row_off + (u64)({kblk_e}) * 34u;
                    do_ = bo_;
                    qo_ = bo_ + (u64)(2u + g2 * 16u);
                }}
                if ({slc_nm}) {{
                    {pfx}d = moe_ld_slc_b16_({rsrc_nm}, (u32)do_);
                    {pfx}q = moe_ld_slc_b128_({rsrc_nm}, (u32)qo_);
                }} else {{
                    {pfx}d = *(const __attribute__((address_space(1))) moe_u16_u *)({base_nm} + do_);
                    {pfx}q = *(const __attribute__((address_space(1))) moe_u32x4_u *)({base_nm} + qo_);
                }}
            }} else {{ {pfx}d = 0u; {pfx}q = (u32x4){{0,0,0,0}}; }}"""
            def commit_fn(lds_dst, ch_e):
                return f"""
            if (a_row_ok) {{
                union {{ u16 u; f16 f; }} hd_; hd_.u = {pfx}d;
                f16x2 d2_ = {{hd_.f, hd_.f}};
                u32x2 a0_ = w9b_pack_q8_({pfx}q[0], d2_), a1_ = w9b_pack_q8_({pfx}q[1], d2_);
                *(__attribute__((address_space(3))) u32x4 *)({lds_dst} + la_o0) = (u32x4){{a0_[0], a0_[1], a1_[0], a1_[1]}};
                a0_ = w9b_pack_q8_({pfx}q[2], d2_); a1_ = w9b_pack_q8_({pfx}q[3], d2_);
                *(__attribute__((address_space(3))) u32x4 *)({lds_dst} + la_o1) = (u32x4){{a0_[0], a0_[1], a1_[0], a1_[1]}};
            }} else {{
                *(__attribute__((address_space(3))) u32x4 *)({lds_dst} + la_o0) = (u32x4){{0,0,0,0}};
                *(__attribute__((address_space(3))) u32x4 *)({lds_dst} + la_o1) = (u32x4){{0,0,0,0}};
            }}"""
            return row_bytes, False, decls, load_fn, commit_fn

        if tname == "q4_0":
            row_bytes = "(u64)(k >> 5) * 18u"
            decls = f"u16 {pfx}d = 0u; u32x2 {pfx}q0 = {{0,0}};"
            def load_fn(kblk_e, ch_e, is_pro):
                return f"""
                if (a_row_ok) {{
                    u64 do_, qo_;
                    if (is_soa_a) {{
                        const u32 kb_ = (u32)({kblk_e});
                        const u64 tb_ = a_row_off + (u64)(kb_ >> 1) * 576u;
                        const u32 rl_ = sr2 & 15u, sub_ = kb_ & 1u;
                        do_ = tb_ + (u64)(512u + rl_ * 4u + sub_ * 2u);
                        qo_ = tb_ + (u64)(rl_ * 32u + sub_ * 16u + g2 * 8u);
                    }} else {{
                        const u64 bo_ = a_row_off + (u64)({kblk_e}) * 18u;
                        do_ = bo_;
                        qo_ = bo_ + (u64)(2u + g2 * 8u);
                    }}
                    if ({slc_nm}) {{
                        {pfx}d  = moe_ld_slc_b16_({rsrc_nm}, (u32)do_);
                        {pfx}q0 = moe_ld_slc_b64_({rsrc_nm}, (u32)qo_);
                    }} else {{
                        {pfx}d  = *(const __attribute__((address_space(1))) moe_u16_u *)({base_nm} + do_);
                        {pfx}q0 = *(const __attribute__((address_space(1))) moe_u32x2_u *)({base_nm} + qo_);
                    }}
                }} else {{ {pfx}d = 0u; {pfx}q0 = (u32x2){{0,0}}; }}"""
            def commit_fn(lds_dst, ch_e):
                return f"""
                if (a_row_ok) {{
                    union {{ u16 u; f16 f; }} hd_; hd_.u = {pfx}d;
                    f16x2 d2_ = {{hd_.f, hd_.f}};
                    u32x2 a0_ = w9b_pack_q4_lo_({pfx}q0[0], d2_), a1_ = w9b_pack_q4_lo_({pfx}q0[1], d2_);
                    *(__attribute__((address_space(3))) u32x4 *)({lds_dst} + la_lo) = (u32x4){{a0_[0], a0_[1], a1_[0], a1_[1]}};
                    a0_ = w9b_pack_q4_hi_({pfx}q0[0], d2_); a1_ = w9b_pack_q4_hi_({pfx}q0[1], d2_);
                    *(__attribute__((address_space(3))) u32x4 *)({lds_dst} + la_hi) = (u32x4){{a0_[0], a0_[1], a1_[0], a1_[1]}};
                }} else {{
                    *(__attribute__((address_space(3))) u32x4 *)({lds_dst} + la_lo) = (u32x4){{0,0,0,0}};
                    *(__attribute__((address_space(3))) u32x4 *)({lds_dst} + la_hi) = (u32x4){{0,0,0,0}};
                }}"""
            return row_bytes, False, decls, load_fn, commit_fn


        if tname == "q4_1":
            decls = f"u32 {pfx}dm = 0u; u32x2 {pfx}q0 = {{0,0}};"
            def load_fn(kblk_e, ch_e, is_pro):
                return f"""            if (a_row_ok) {{
                const u64 bo_ = (u64)sr2 * {nb1_nm} + (u64)({kblk_e}) * 20u;
                {pfx}dm = {_ld("b32", "bo_")};
                {pfx}q0 = {_ld("b64", "bo_ + 4u + g2 * 8u")};
            }}"""
            def commit_fn(lds_dst, ch_e):
                return f"""            if (a_row_ok) {{
                union {{ u16 u; f16 f; }} hd_, hm_;
                hd_.u = (u16){pfx}dm; hm_.u = (u16)({pfx}dm >> 16);
                f16x2 dl2_ = {{hd_.f, hd_.f}}, ml2_ = {{hm_.f, hm_.f}};
                u32x2 a0_ = moe_pack_u8_fma_f16_({pfx}q0[0] & 0x0f0f0f0fu, dl2_, ml2_);
                u32x2 a1_ = moe_pack_u8_fma_f16_({pfx}q0[1] & 0x0f0f0f0fu, dl2_, ml2_);
                *(__attribute__((address_space(3))) u32x4 *)({lds_dst} + la_lo) = (u32x4){{a0_[0], a0_[1], a1_[0], a1_[1]}};
                a0_ = moe_pack_u8_fma_f16_(({pfx}q0[0] >> 4) & 0x0f0f0f0fu, dl2_, ml2_);
                a1_ = moe_pack_u8_fma_f16_(({pfx}q0[1] >> 4) & 0x0f0f0f0fu, dl2_, ml2_);
                *(__attribute__((address_space(3))) u32x4 *)({lds_dst} + la_hi) = (u32x4){{a0_[0], a0_[1], a1_[0], a1_[1]}};
            }} else {{
                *(__attribute__((address_space(3))) u32x4 *)({lds_dst} + la_lo) = (u32x4){{0,0,0,0}};
                *(__attribute__((address_space(3))) u32x4 *)({lds_dst} + la_hi) = (u32x4){{0,0,0,0}};
            }}"""
            return rb, False, decls, load_fn, commit_fn

        if tname == "q5_0":
            decls = f"u16 {pfx}d = 0u; u32 {pfx}qh = 0u; u32x2 {pfx}q0 = {{0,0}};"
            def load_fn(kblk_e, ch_e, is_pro):
                return f"""            if (a_row_ok) {{
                const u64 bo_ = (u64)sr2 * {nb1_nm} + (u64)({kblk_e}) * 22u;
                {pfx}d  = {_ld("b16", "bo_")};
                {pfx}qh = {_ld("b32", "bo_ + 2u")};
                {pfx}q0 = {_ld("b64", "bo_ + 6u + g2 * 8u")};
            }}"""
            def commit_fn(lds_dst, ch_e):
                return f"""            if (a_row_ok) {{
                union {{ u16 u; f16 f; }} hd_; hd_.u = {pfx}d;
                f16x2 dl2_ = {{hd_.f, hd_.f}}, off2_ = {{(f16)-1040.0f, (f16)-1040.0f}};
                u32 hlo_ = {pfx}qh >> (g2 * 8u), hhi_ = {pfx}qh >> (16u + g2 * 8u);
                u32x2 a0_ = moe_pack_u8_sub_mul_f16_(({pfx}q0[0] & 0x0f0f0f0fu) | moe_q5_hb4_(hlo_), dl2_, off2_);
                u32x2 a1_ = moe_pack_u8_sub_mul_f16_(({pfx}q0[1] & 0x0f0f0f0fu) | moe_q5_hb4_(hlo_ >> 4), dl2_, off2_);
                *(__attribute__((address_space(3))) u32x4 *)({lds_dst} + la_lo) = (u32x4){{a0_[0], a0_[1], a1_[0], a1_[1]}};
                a0_ = moe_pack_u8_sub_mul_f16_((({pfx}q0[0] >> 4) & 0x0f0f0f0fu) | moe_q5_hb4_(hhi_), dl2_, off2_);
                a1_ = moe_pack_u8_sub_mul_f16_((({pfx}q0[1] >> 4) & 0x0f0f0f0fu) | moe_q5_hb4_(hhi_ >> 4), dl2_, off2_);
                *(__attribute__((address_space(3))) u32x4 *)({lds_dst} + la_hi) = (u32x4){{a0_[0], a0_[1], a1_[0], a1_[1]}};
            }} else {{
                *(__attribute__((address_space(3))) u32x4 *)({lds_dst} + la_lo) = (u32x4){{0,0,0,0}};
                *(__attribute__((address_space(3))) u32x4 *)({lds_dst} + la_hi) = (u32x4){{0,0,0,0}};
            }}"""
            return rb, False, decls, load_fn, commit_fn

        if tname == "iq4_nl":
            decls = f"u16 {pfx}d = 0u; u32x2 {pfx}q0 = {{0,0}};"
            def load_fn(kblk_e, ch_e, is_pro):
                return f"""            if (a_row_ok) {{
                const u64 bo_ = (u64)sr2 * {nb1_nm} + (u64)({kblk_e}) * 18u;
                {pfx}d  = {_ld("b16", "bo_")};
                {pfx}q0 = {_ld("b64", "bo_ + 2u + g2 * 8u")};
            }}"""
            def commit_fn(lds_dst, ch_e):
                return f"""            if (a_row_ok) {{
                union {{ u16 u; f16 f; }} hd_; hd_.u = {pfx}d;
                f16x2 dl2_ = {{hd_.f, hd_.f}}, off2_ = {{(f16)-1152.0f, (f16)-1152.0f}};
                u32x2 a0_ = moe_pack_u8_sub_mul_f16_(moe_iq4nl_u8x4_({pfx}q0[0] & 0x0f0f0f0fu), dl2_, off2_);
                u32x2 a1_ = moe_pack_u8_sub_mul_f16_(moe_iq4nl_u8x4_({pfx}q0[1] & 0x0f0f0f0fu), dl2_, off2_);
                *(__attribute__((address_space(3))) u32x4 *)({lds_dst} + la_lo) = (u32x4){{a0_[0], a0_[1], a1_[0], a1_[1]}};
                a0_ = moe_pack_u8_sub_mul_f16_(moe_iq4nl_u8x4_(({pfx}q0[0] >> 4) & 0x0f0f0f0fu), dl2_, off2_);
                a1_ = moe_pack_u8_sub_mul_f16_(moe_iq4nl_u8x4_(({pfx}q0[1] >> 4) & 0x0f0f0f0fu), dl2_, off2_);
                *(__attribute__((address_space(3))) u32x4 *)({lds_dst} + la_hi) = (u32x4){{a0_[0], a0_[1], a1_[0], a1_[1]}};
            }} else {{
                *(__attribute__((address_space(3))) u32x4 *)({lds_dst} + la_lo) = (u32x4){{0,0,0,0}};
                *(__attribute__((address_space(3))) u32x4 *)({lds_dst} + la_hi) = (u32x4){{0,0,0,0}};
            }}"""
            return rb, False, decls, load_fn, commit_fn

        if tname == "iq4_xs":
            decls = f"u32x2 {pfx}hdr = {{0,0}}, {pfx}q0 = {{0,0}};"
            def load_fn(sb_e, ch_e, is_pro):
                c_hdr = "true" if is_pro else f"({ch_e} == 0u)"
                return f"""            if (a_row_ok) {{
                const u64 sbo_ = (u64)sr2 * {nb1_nm} + (u64)({sb_e}) * 136u;
                if ({c_hdr}) {{ {pfx}hdr = {_ld("b64", "sbo_")}; }}
                {pfx}q0 = {_ld("b64", f"sbo_ + 8u + (u64)({ch_e}) * 16u + g2 * 8u")};
            }}"""
            def commit_fn(lds_dst, ch_e):
                return f"""            if (a_row_ok) {{
                u32 ib_ = {ch_e};
                i32 ls_ = (i32)((({pfx}hdr[1] >> (4u * ib_)) & 15u) | ((({pfx}hdr[0] >> (16u + 2u * ib_)) & 3u) << 4)) - 32;
                f16 dh_ = (f16)(fp16_to_f32((u16){pfx}hdr[0]) * (float)ls_);
                f16x2 dl2_ = {{dh_, dh_}}, off2_ = {{(f16)-1152.0f, (f16)-1152.0f}};
                u32x2 a0_ = moe_pack_u8_sub_mul_f16_(moe_iq4nl_u8x4_({pfx}q0[0] & 0x0f0f0f0fu), dl2_, off2_);
                u32x2 a1_ = moe_pack_u8_sub_mul_f16_(moe_iq4nl_u8x4_({pfx}q0[1] & 0x0f0f0f0fu), dl2_, off2_);
                *(__attribute__((address_space(3))) u32x4 *)({lds_dst} + la_lo) = (u32x4){{a0_[0], a0_[1], a1_[0], a1_[1]}};
                a0_ = moe_pack_u8_sub_mul_f16_(moe_iq4nl_u8x4_(({pfx}q0[0] >> 4) & 0x0f0f0f0fu), dl2_, off2_);
                a1_ = moe_pack_u8_sub_mul_f16_(moe_iq4nl_u8x4_(({pfx}q0[1] >> 4) & 0x0f0f0f0fu), dl2_, off2_);
                *(__attribute__((address_space(3))) u32x4 *)({lds_dst} + la_hi) = (u32x4){{a0_[0], a0_[1], a1_[0], a1_[1]}};
            }} else {{
                *(__attribute__((address_space(3))) u32x4 *)({lds_dst} + la_lo) = (u32x4){{0,0,0,0}};
                *(__attribute__((address_space(3))) u32x4 *)({lds_dst} + la_hi) = (u32x4){{0,0,0,0}};
            }}"""
            return rb, True, decls, load_fn, commit_fn

        if tname == "iq1_m":
            decls = f"u32x2 {pfx}scw = {{0,0}}; u32x4 {pfx}qh16 = {{0,0,0,0}}; u16 {pfx}qs = 0u;"
            def load_fn(sb_e, ch_e, is_pro):
                c_hdr = "true" if is_pro else f"({ch_e} == 0u)"
                return f"""            if (a_row_ok) {{
                const u64 sbo_ = (u64)sr2 * {nb1_nm} + (u64)({sb_e}) * 56u;
                if ({c_hdr}) {{ {pfx}scw = {_ld("b64", "sbo_ + 48u")}; {pfx}qh16 = {_ld("b128", "sbo_ + 32u")}; }}
                {pfx}qs = {_ld("b16", f"sbo_ + (u64)({ch_e}) * 4u + g2 * 2u")};
            }}"""
            def commit_fn(lds_dst, ch_e):
                return f"""            if (a_row_ok) {{
                u32 ib_ = {ch_e};
                u16 sc0_=(u16){pfx}scw[0], sc1_=(u16)({pfx}scw[0]>>16), sc2_=(u16){pfx}scw[1], sc3_=(u16)({pfx}scw[1]>>16);
                u16 sf_ = (u16)((sc0_>>12) | ((sc1_>>8)&0x00f0u) | ((sc2_>>4)&0x0f00u) | (sc3_&0xf000u));
                u32 sc_u_ = ({pfx}scw[ib_ >> 2] >> (((ib_ >> 1) & 1u) * 16u)) & 0xffffu;
                float dl_ = fp16_to_f32(sf_) * (float)(2u * ((sc_u_ >> (6u * (ib_ & 1u) + 3u * g2)) & 7u) + 1u);
                u32 qh_ = ({pfx}qh16[ib_ >> 1] >> (((ib_ & 1u) * 2u + g2) * 8u)) & 0xffu;
                u32 g0_ = {"lds_g" if use_lds_g else "moe_iq1s_grid_u32"}[((u32){pfx}qs & 0xffu) | ((qh_ << 8) & 0x700u)];
                u32 g1_ = {"lds_g" if use_lds_g else "moe_iq1s_grid_u32"}[((u32){pfx}qs >> 8)    | ((qh_ << 4) & 0x700u)];
                float m0_ = dl_ * ((qh_ & 0x08u) ? -1.125f : -0.875f);
                float m1_ = dl_ * ((qh_ & 0x80u) ? -1.125f : -0.875f);
                u32x2 a0_ = moe_pack_u8_fma_f32_(g0_ & 0x03030303u, dl_, m0_);
                u32x2 a1_ = moe_pack_u8_fma_f32_((g0_ >> 4) & 0x03030303u, dl_, m0_);
                *(__attribute__((address_space(3))) u32x4 *)({lds_dst} + la_o0) = (u32x4){{a0_[0], a0_[1], a1_[0], a1_[1]}};
                a0_ = moe_pack_u8_fma_f32_(g1_ & 0x03030303u, dl_, m1_);
                a1_ = moe_pack_u8_fma_f32_((g1_ >> 4) & 0x03030303u, dl_, m1_);
                *(__attribute__((address_space(3))) u32x4 *)({lds_dst} + la_o1) = (u32x4){{a0_[0], a0_[1], a1_[0], a1_[1]}};
            }} else {{
                *(__attribute__((address_space(3))) u32x4 *)({lds_dst} + la_o0) = (u32x4){{0,0,0,0}};
                *(__attribute__((address_space(3))) u32x4 *)({lds_dst} + la_o1) = (u32x4){{0,0,0,0}};
            }}"""
            return rb, True, decls, load_fn, commit_fn

        if tname == "iq1_s":
            decls = f"u16 {pfx}d = 0u, {pfx}qs = 0u; u32x4 {pfx}qh16 = {{0,0,0,0}};"
            def load_fn(sb_e, ch_e, is_pro):
                c_hdr = "true" if is_pro else f"({ch_e} == 0u)"
                return f"""            if (a_row_ok) {{
                const u64 sbo_ = (u64)sr2 * {nb1_nm} + (u64)({sb_e}) * 50u;
                if ({c_hdr}) {{ {pfx}d = {_ld("b16", "sbo_")}; {pfx}qh16 = {_ld("b128", "sbo_ + 34u")}; }}
                {pfx}qs = {_ld("b16", f"sbo_ + 2u + (u64)({ch_e}) * 4u + g2 * 2u")};
            }}"""
            def commit_fn(lds_dst, ch_e):
                return f"""            if (a_row_ok) {{
                u32 ib_ = {ch_e};
                u32 qh_ = ({pfx}qh16[ib_ >> 1] >> ((ib_ & 1u) * 16u)) & 0xffffu;
                float dl_ = fp16_to_f32({pfx}d) * (float)(2u * ((qh_ >> 12) & 7u) + 1u);
                float m0_ = dl_ * ((qh_ & 0x8000u) ? -1.125f : -0.875f);
                u32 qh_sh_ = g2 * 6u;
                u32 g0_ = {"lds_g" if use_lds_g else "moe_iq1s_grid_u32"}[((u32){pfx}qs & 0xffu) | (((qh_ >> qh_sh_) & 7u) << 8)];
                u32 g1_ = {"lds_g" if use_lds_g else "moe_iq1s_grid_u32"}[((u32){pfx}qs >> 8)    | (((qh_ >> (qh_sh_ + 3u)) & 7u) << 8)];
                u32x2 a0_ = moe_pack_u8_fma_f32_(g0_ & 0x03030303u, dl_, m0_);
                u32x2 a1_ = moe_pack_u8_fma_f32_((g0_ >> 4) & 0x03030303u, dl_, m0_);
                *(__attribute__((address_space(3))) u32x4 *)({lds_dst} + la_o0) = (u32x4){{a0_[0], a0_[1], a1_[0], a1_[1]}};
                a0_ = moe_pack_u8_fma_f32_(g1_ & 0x03030303u, dl_, m0_);
                a1_ = moe_pack_u8_fma_f32_((g1_ >> 4) & 0x03030303u, dl_, m0_);
                *(__attribute__((address_space(3))) u32x4 *)({lds_dst} + la_o1) = (u32x4){{a0_[0], a0_[1], a1_[0], a1_[1]}};
            }} else {{
                *(__attribute__((address_space(3))) u32x4 *)({lds_dst} + la_o0) = (u32x4){{0,0,0,0}};
                *(__attribute__((address_space(3))) u32x4 *)({lds_dst} + la_o1) = (u32x4){{0,0,0,0}};
            }}"""
            return rb, True, decls, load_fn, commit_fn

        if tname == "iq2_xxs":
            decls = f"u16 {pfx}d = 0u, {pfx}qs = 0u; u32 {pfx}ax = 0u;"
            def load_fn(sb_e, ch_e, is_pro):
                c_hdr = "true" if is_pro else f"({ch_e} == 0u)"
                return f"""            if (a_row_ok) {{
                const u64 sbo_ = (u64)sr2 * {nb1_nm} + (u64)({sb_e}) * 66u;
                if ({c_hdr}) {{ {pfx}d = {_ld("b16", "sbo_")}; }}
                {pfx}qs = {_ld("b16", f"sbo_ + 2u + (u64)({ch_e}) * 8u + g2 * 2u")};
                {pfx}ax = {_ld("b32", f"sbo_ + 6u + (u64)({ch_e}) * 8u")};
            }}"""
            def commit_fn(lds_dst, ch_e):
                return f"""            if (a_row_ok) {{
                float db_ = fp16_to_f32({pfx}d) * (0.5f + (float)({pfx}ax >> 28)) * 0.25f;
                u32 g0_ = {"lds_g" if use_lds_g else "moe_iq2xxs_grid_u32"}[(u32){pfx}qs & 0xffu], g1_ = {"lds_g" if use_lds_g else "moe_iq2xxs_grid_u32"}[(u32){pfx}qs >> 8];
                u32 s_sh_ = g2 * 14u;
                u32 s0_ = moe_ksigns7_(({pfx}ax >> s_sh_) & 127u), s1_ = moe_ksigns7_(({pfx}ax >> (s_sh_ + 7u)) & 127u);
                u32x2 a0_ = moe_pack_u8_sgn_f32_(moe_iq2_u8x4_(g0_ & 0x03030303u), s0_, db_);
                u32x2 a1_ = moe_pack_u8_sgn_f32_(moe_iq2_u8x4_((g0_ >> 4) & 0x03030303u), s0_ >> 4, db_);
                *(__attribute__((address_space(3))) u32x4 *)({lds_dst} + la_o0) = (u32x4){{a0_[0], a0_[1], a1_[0], a1_[1]}};
                a0_ = moe_pack_u8_sgn_f32_(moe_iq2_u8x4_(g1_ & 0x03030303u), s1_, db_);
                a1_ = moe_pack_u8_sgn_f32_(moe_iq2_u8x4_((g1_ >> 4) & 0x03030303u), s1_ >> 4, db_);
                *(__attribute__((address_space(3))) u32x4 *)({lds_dst} + la_o1) = (u32x4){{a0_[0], a0_[1], a1_[0], a1_[1]}};
            }} else {{
                *(__attribute__((address_space(3))) u32x4 *)({lds_dst} + la_o0) = (u32x4){{0,0,0,0}};
                *(__attribute__((address_space(3))) u32x4 *)({lds_dst} + la_o1) = (u32x4){{0,0,0,0}};
            }}"""
            return rb, True, decls, load_fn, commit_fn

        if tname == "iq2_xs":
            decls = f"u16 {pfx}d = 0u; u32 {pfx}qs = 0u; u32x2 {pfx}sc8 = {{0,0}};"
            def load_fn(sb_e, ch_e, is_pro):
                c_hdr = "true" if is_pro else f"({ch_e} == 0u)"
                return f"""            if (a_row_ok) {{
                const u64 sbo_ = (u64)sr2 * {nb1_nm} + (u64)({sb_e}) * 74u;
                if ({c_hdr}) {{ {pfx}d = {_ld("b16", "sbo_")}; {pfx}sc8 = {_ld("b64", "sbo_ + 66u")}; }}
                {pfx}qs = {_ld("b32", f"sbo_ + 2u + (u64)({ch_e}) * 8u + g2 * 4u")};
            }}"""
            def commit_fn(lds_dst, ch_e):
                return f"""            if (a_row_ok) {{
                u32 ib_ = {ch_e};
                u32 sc_ = ({pfx}sc8[ib_ >> 2] >> ((ib_ & 3u) * 8u)) & 0xffu;
                float db_ = fp16_to_f32({pfx}d) * (0.5f + (float)(g2 ? (sc_ >> 4) : (sc_ & 15u))) * 0.25f;
                u32 q0_ = {pfx}qs & 0xffffu, q1_ = {pfx}qs >> 16;
                u32 g0_ = {"lds_g" if use_lds_g else "moe_iq2xs_grid_u32"}[q0_ & 511u], g1_ = {"lds_g" if use_lds_g else "moe_iq2xs_grid_u32"}[q1_ & 511u];
                u32 s0_ = moe_ksigns7_((q0_ >> 9) & 127u), s1_ = moe_ksigns7_((q1_ >> 9) & 127u);
                u32x2 a0_ = moe_pack_u8_sgn_f32_(moe_iq2_u8x4_(g0_ & 0x03030303u), s0_, db_);
                u32x2 a1_ = moe_pack_u8_sgn_f32_(moe_iq2_u8x4_((g0_ >> 4) & 0x03030303u), s0_ >> 4, db_);
                *(__attribute__((address_space(3))) u32x4 *)({lds_dst} + la_o0) = (u32x4){{a0_[0], a0_[1], a1_[0], a1_[1]}};
                a0_ = moe_pack_u8_sgn_f32_(moe_iq2_u8x4_(g1_ & 0x03030303u), s1_, db_);
                a1_ = moe_pack_u8_sgn_f32_(moe_iq2_u8x4_((g1_ >> 4) & 0x03030303u), s1_ >> 4, db_);
                *(__attribute__((address_space(3))) u32x4 *)({lds_dst} + la_o1) = (u32x4){{a0_[0], a0_[1], a1_[0], a1_[1]}};
            }} else {{
                *(__attribute__((address_space(3))) u32x4 *)({lds_dst} + la_o0) = (u32x4){{0,0,0,0}};
                *(__attribute__((address_space(3))) u32x4 *)({lds_dst} + la_o1) = (u32x4){{0,0,0,0}};
            }}"""
            return rb, True, decls, load_fn, commit_fn

        if tname == "iq2_s":
            decls = f"u16 {pfx}d = 0u, {pfx}ql = 0u, {pfx}sg = 0u; u32x2 {pfx}qh8 = {{0,0}}, {pfx}sc8 = {{0,0}};"
            def load_fn(sb_e, ch_e, is_pro):
                c_hdr = "true" if is_pro else f"({ch_e} == 0u)"
                return f"""            if (a_row_ok) {{
                const u64 sbo_ = (u64)sr2 * {nb1_nm} + (u64)({sb_e}) * 82u;
                if ({c_hdr}) {{ {pfx}d = {_ld("b16", "sbo_")}; {pfx}qh8 = {_ld("b64", "sbo_ + 66u")}; {pfx}sc8 = {_ld("b64", "sbo_ + 74u")}; }}
                {pfx}ql = {_ld("b16", f"sbo_ + 2u + (u64)({ch_e}) * 4u + g2 * 2u")};
                {pfx}sg = {_ld("b16", f"sbo_ + 34u + (u64)({ch_e}) * 4u + g2 * 2u")};
            }}"""
            def commit_fn(lds_dst, ch_e):
                return f"""            if (a_row_ok) {{
                u32 ib_ = {ch_e};
                u32 bsh_ = (ib_ & 3u) * 8u;
                u32 qh_ = ({pfx}qh8[ib_ >> 2] >> bsh_) & 0xffu;
                u32 sc_ = ({pfx}sc8[ib_ >> 2] >> bsh_) & 0xffu;
                float db_ = fp16_to_f32({pfx}d) * (0.5f + (float)(g2 ? (sc_ >> 4) : (sc_ & 15u))) * 0.25f;
                u32 qhh_ = qh_ >> (g2 * 4u);
                u32 g0_ = {"lds_g" if use_lds_g else "moe_iq2s_grid_u32"}[((u32){pfx}ql & 0xffu) | ((qhh_ << 8) & 0x300u)];
                u32 g1_ = {"lds_g" if use_lds_g else "moe_iq2s_grid_u32"}[((u32){pfx}ql >> 8)    | ((qhh_ << 6) & 0x300u)];
                u32 s0_ = (u32){pfx}sg & 0xffu, s1_ = (u32){pfx}sg >> 8;
                u32x2 a0_ = moe_pack_u8_sgn_f32_(moe_iq2_u8x4_(g0_ & 0x03030303u), s0_, db_);
                u32x2 a1_ = moe_pack_u8_sgn_f32_(moe_iq2_u8x4_((g0_ >> 4) & 0x03030303u), s0_ >> 4, db_);
                *(__attribute__((address_space(3))) u32x4 *)({lds_dst} + la_o0) = (u32x4){{a0_[0], a0_[1], a1_[0], a1_[1]}};
                a0_ = moe_pack_u8_sgn_f32_(moe_iq2_u8x4_(g1_ & 0x03030303u), s1_, db_);
                a1_ = moe_pack_u8_sgn_f32_(moe_iq2_u8x4_((g1_ >> 4) & 0x03030303u), s1_ >> 4, db_);
                *(__attribute__((address_space(3))) u32x4 *)({lds_dst} + la_o1) = (u32x4){{a0_[0], a0_[1], a1_[0], a1_[1]}};
            }} else {{
                *(__attribute__((address_space(3))) u32x4 *)({lds_dst} + la_o0) = (u32x4){{0,0,0,0}};
                *(__attribute__((address_space(3))) u32x4 *)({lds_dst} + la_o1) = (u32x4){{0,0,0,0}};
            }}"""
            return rb, True, decls, load_fn, commit_fn

        if tname == "iq3_xxs":
            decls = f"u16 {pfx}d = 0u; u32 {pfx}qs = 0u, {pfx}ss = 0u;"
            def load_fn(sb_e, ch_e, is_pro):
                c_hdr = "true" if is_pro else f"({ch_e} == 0u)"
                return f"""            if (a_row_ok) {{
                const u64 sbo_ = (u64)sr2 * {nb1_nm} + (u64)({sb_e}) * 98u;
                if ({c_hdr}) {{ {pfx}d = {_ld("b16", "sbo_")}; }}
                {pfx}qs = {_ld("b32", f"sbo_ + 2u + (u64)({ch_e}) * 8u + g2 * 4u")};
                {pfx}ss = {_ld("b32", f"sbo_ + 66u + (u64)({ch_e}) * 4u")};
            }}"""
            def commit_fn(lds_dst, ch_e):
                return f"""            if (a_row_ok) {{
                float db_ = fp16_to_f32({pfx}d) * (0.5f + (float)({pfx}ss >> 28)) * 0.5f;
                u32 g0_ = {"lds_g" if use_lds_g else "iq3xxs_grid"}[{pfx}qs & 0xffu], g1_ = {"lds_g" if use_lds_g else "iq3xxs_grid"}[({pfx}qs >> 8) & 0xffu];
                u32 g2_ = {"lds_g" if use_lds_g else "iq3xxs_grid"}[({pfx}qs >> 16) & 0xffu], g3_ = {"lds_g" if use_lds_g else "iq3xxs_grid"}[{pfx}qs >> 24];
                u32 s_sh_ = g2 * 14u;
                u32 s0_ = moe_ksigns7_(({pfx}ss >> s_sh_) & 127u), s1_ = moe_ksigns7_(({pfx}ss >> (s_sh_ + 7u)) & 127u);
                u32x2 a0_ = moe_pack_u8_sgn_f32_(g0_, s0_, db_);
                u32x2 a1_ = moe_pack_u8_sgn_f32_(g1_, s0_ >> 4, db_);
                *(__attribute__((address_space(3))) u32x4 *)({lds_dst} + la_o0) = (u32x4){{a0_[0], a0_[1], a1_[0], a1_[1]}};
                a0_ = moe_pack_u8_sgn_f32_(g2_, s1_, db_);
                a1_ = moe_pack_u8_sgn_f32_(g3_, s1_ >> 4, db_);
                *(__attribute__((address_space(3))) u32x4 *)({lds_dst} + la_o1) = (u32x4){{a0_[0], a0_[1], a1_[0], a1_[1]}};
            }} else {{
                *(__attribute__((address_space(3))) u32x4 *)({lds_dst} + la_o0) = (u32x4){{0,0,0,0}};
                *(__attribute__((address_space(3))) u32x4 *)({lds_dst} + la_o1) = (u32x4){{0,0,0,0}};
            }}"""
            return rb, True, decls, load_fn, commit_fn

        if tname == "iq3_s":
            decls = f"u16 {pfx}d = 0u, {pfx}sg = 0u; u32 {pfx}qs = 0u, {pfx}sc4 = 0u; u32x2 {pfx}qh8 = {{0,0}};"
            def load_fn(sb_e, ch_e, is_pro):
                c_hdr = "true" if is_pro else f"({ch_e} == 0u)"
                return f"""            if (a_row_ok) {{
                const u64 sbo_ = (u64)sr2 * {nb1_nm} + (u64)({sb_e}) * 110u;
                if ({c_hdr}) {{ {pfx}d = {_ld("b16", "sbo_")}; {pfx}qh8 = {_ld("b64", "sbo_ + 66u")}; {pfx}sc4 = {_ld("b32", "sbo_ + 106u")}; }}
                {pfx}qs = {_ld("b32", f"sbo_ + 2u + (u64)({ch_e}) * 8u + g2 * 4u")};
                {pfx}sg = {_ld("b16", f"sbo_ + 74u + (u64)({ch_e}) * 4u + g2 * 2u")};
            }}"""
            def commit_fn(lds_dst, ch_e):
                return f"""            if (a_row_ok) {{
                u32 ib_ = {ch_e};
                u32 nib_ = ({pfx}sc4 >> (ib_ * 4u)) & 15u;
                float db_ = fp16_to_f32({pfx}d) * (1.0f + 2.0f * (float)nib_);
                u32 qh_ = ({pfx}qh8[ib_ >> 2] >> ((ib_ & 3u) * 8u)) & 0xffu;
                u32 qh4_ = qh_ >> (g2 * 4u);
                u32 g0_ = {"lds_g" if use_lds_g else "iq3s_grid"}[({pfx}qs & 0xffu)         | ((qh4_ & 1u) << 8)];
                u32 g1_ = {"lds_g" if use_lds_g else "iq3s_grid"}[(({pfx}qs >> 8) & 0xffu)  | (((qh4_ >> 1) & 1u) << 8)];
                u32 g2_ = {"lds_g" if use_lds_g else "iq3s_grid"}[(({pfx}qs >> 16) & 0xffu) | (((qh4_ >> 2) & 1u) << 8)];
                u32 g3_ = {"lds_g" if use_lds_g else "iq3s_grid"}[({pfx}qs >> 24)           | (((qh4_ >> 3) & 1u) << 8)];
                u32 s0_ = (u32){pfx}sg & 0xffu, s1_ = (u32){pfx}sg >> 8;
                u32x2 a0_ = moe_pack_u8_sgn_f32_(g0_, s0_, db_);
                u32x2 a1_ = moe_pack_u8_sgn_f32_(g1_, s0_ >> 4, db_);
                *(__attribute__((address_space(3))) u32x4 *)({lds_dst} + la_o0) = (u32x4){{a0_[0], a0_[1], a1_[0], a1_[1]}};
                a0_ = moe_pack_u8_sgn_f32_(g2_, s1_, db_);
                a1_ = moe_pack_u8_sgn_f32_(g3_, s1_ >> 4, db_);
                *(__attribute__((address_space(3))) u32x4 *)({lds_dst} + la_o1) = (u32x4){{a0_[0], a0_[1], a1_[0], a1_[1]}};
            }} else {{
                *(__attribute__((address_space(3))) u32x4 *)({lds_dst} + la_o0) = (u32x4){{0,0,0,0}};
                *(__attribute__((address_space(3))) u32x4 *)({lds_dst} + la_o1) = (u32x4){{0,0,0,0}};
            }}"""
            return rb, True, decls, load_fn, commit_fn

        if tname == "q2_k":
            decls = f"u32 {pfx}dm = 0u; u32x4 {pfx}sc16 = {{0,0,0,0}}, {pfx}q = {{0,0,0,0}};"
            def load_fn(sb_e, ch_e, is_pro):
                c_hdr = "true" if is_pro else f"({ch_e} == 0u)"
                c_q   = "true" if is_pro else f"(({ch_e} & 3u) == 0u)"
                return f"""            if (a_row_ok) {{
                const u64 sbo_ = (u64)sr2 * {nb1_nm} + (u64)({sb_e}) * 84u;
                if ({c_hdr}) {{ {pfx}dm = {_ld("b32", "sbo_ + 80u")}; {pfx}sc16 = {_ld("b128", "sbo_")}; }}
                if ({c_q})   {{ {pfx}q  = {_ld("b128", f"sbo_ + 16u + (u64)(({ch_e}) >> 2) * 32u + g2 * 16u")}; }}
            }}"""
            def commit_fn(lds_dst, ch_e):
                return f"""            if (a_row_ok) {{
                u32 ib_ = {ch_e};
                u32 sc_ = ({pfx}sc16[ib_ >> 1] >> (((ib_ & 1u) * 2u + g2) * 8u)) & 0xffu;
                f16 dl_ = (f16)(fp16_to_f32((u16){pfx}dm) * (float)(sc_ & 15u));
                f16 ml_ = (f16)(-fp16_to_f32((u16)({pfx}dm >> 16)) * (float)(sc_ >> 4));
                f16x2 dl2_ = {{dl_, dl_}}, ml2_ = {{ml_, ml_}};
                u32 sh_ = (ib_ & 3u) * 2u;
                u32x2 a0_ = moe_pack_u8_fma_f16_(({pfx}q[0] >> sh_) & 0x03030303u, dl2_, ml2_);
                u32x2 a1_ = moe_pack_u8_fma_f16_(({pfx}q[1] >> sh_) & 0x03030303u, dl2_, ml2_);
                *(__attribute__((address_space(3))) u32x4 *)({lds_dst} + la_o0) = (u32x4){{a0_[0], a0_[1], a1_[0], a1_[1]}};
                a0_ = moe_pack_u8_fma_f16_(({pfx}q[2] >> sh_) & 0x03030303u, dl2_, ml2_);
                a1_ = moe_pack_u8_fma_f16_(({pfx}q[3] >> sh_) & 0x03030303u, dl2_, ml2_);
                *(__attribute__((address_space(3))) u32x4 *)({lds_dst} + la_o1) = (u32x4){{a0_[0], a0_[1], a1_[0], a1_[1]}};
            }} else {{
                *(__attribute__((address_space(3))) u32x4 *)({lds_dst} + la_o0) = (u32x4){{0,0,0,0}};
                *(__attribute__((address_space(3))) u32x4 *)({lds_dst} + la_o1) = (u32x4){{0,0,0,0}};
            }}"""
            return rb, True, decls, load_fn, commit_fn

        if tname == "q3_k":
            decls = f"u16 {pfx}d = 0u; u32 {pfx}ax0 = 0u, {pfx}ax1 = 0u, {pfx}tmp = 0u; u32x4 {pfx}hm = {{0,0,0,0}}, {pfx}q = {{0,0,0,0}};"
            def load_fn(sb_e, ch_e, is_pro):
                c_hdr = "true" if is_pro else f"({ch_e} == 0u)"
                c_q   = "true" if is_pro else f"(({ch_e} & 3u) == 0u)"
                return f"""            if (a_row_ok) {{
                const u64 sbo_ = (u64)sr2 * {nb1_nm} + (u64)({sb_e}) * 110u;
                if ({c_hdr}) {{
                    {pfx}d   = {_ld("b16", "sbo_ + 108u")};
                    {pfx}ax0 = {_ld("b32", "sbo_ + 96u")};
                    {pfx}ax1 = {_ld("b32", "sbo_ + 100u")};
                    {pfx}tmp = {_ld("b32", "sbo_ + 104u")};
                    {pfx}hm  = {_ld("b128", "sbo_ + g2 * 16u")};
                }}
                if ({c_q}) {{ {pfx}q = {_ld("b128", f"sbo_ + 32u + (u64)(({ch_e}) >> 2) * 32u + g2 * 16u")}; }}
            }}"""
            def commit_fn(lds_dst, ch_e):
                return f"""            if (a_row_ok) {{
                u32 g_ = ({ch_e}) * 2u + g2;
                u32 wlo_ = ((g_ & 4u) ? {pfx}ax1 : {pfx}ax0) >> ((g_ & 3u) * 8u);
                u32 slo_ = (g_ < 8u) ? (wlo_ & 15u) : ((wlo_ >> 4) & 15u);
                u32 shi_ = (({pfx}tmp >> ((g_ & 3u) * 8u)) >> (2u * (g_ >> 2))) & 3u;
                i32 sc_  = (i32)(slo_ | (shi_ << 4)) - 32;
                f16 dl_ = (f16)(fp16_to_f32({pfx}d) * (float)sc_);
                f16x2 dl2_ = {{dl_, dl_}}, off2_ = {{(f16)-1028.0f, (f16)-1028.0f}};
                u32 qsh_ = (({ch_e}) & 3u) * 2u, hsh_ = ({ch_e});
                u32x2 a0_ = moe_pack_u8_sub_mul_f16_((({pfx}q[0] >> qsh_) & 0x03030303u) | ((({pfx}hm[0] >> hsh_) & 0x01010101u) << 2), dl2_, off2_);
                u32x2 a1_ = moe_pack_u8_sub_mul_f16_((({pfx}q[1] >> qsh_) & 0x03030303u) | ((({pfx}hm[1] >> hsh_) & 0x01010101u) << 2), dl2_, off2_);
                *(__attribute__((address_space(3))) u32x4 *)({lds_dst} + la_o0) = (u32x4){{a0_[0], a0_[1], a1_[0], a1_[1]}};
                a0_ = moe_pack_u8_sub_mul_f16_((({pfx}q[2] >> qsh_) & 0x03030303u) | ((({pfx}hm[2] >> hsh_) & 0x01010101u) << 2), dl2_, off2_);
                a1_ = moe_pack_u8_sub_mul_f16_((({pfx}q[3] >> qsh_) & 0x03030303u) | ((({pfx}hm[3] >> hsh_) & 0x01010101u) << 2), dl2_, off2_);
                *(__attribute__((address_space(3))) u32x4 *)({lds_dst} + la_o1) = (u32x4){{a0_[0], a0_[1], a1_[0], a1_[1]}};
            }} else {{
                *(__attribute__((address_space(3))) u32x4 *)({lds_dst} + la_o0) = (u32x4){{0,0,0,0}};
                *(__attribute__((address_space(3))) u32x4 *)({lds_dst} + la_o1) = (u32x4){{0,0,0,0}};
            }}"""
            return rb, True, decls, load_fn, commit_fn

        if tname == "q5_k":
            decls = f"u32x4 {pfx}hdr = {{0,0,0,0}}, {pfx}hm = {{0,0,0,0}}, {pfx}q = {{0,0,0,0}};"
            def load_fn(sb_e, ch_e, is_pro):
                c_hdr = "true" if is_pro else f"({ch_e} == 0u)"
                c_q   = "true" if is_pro else f"(({ch_e} & 1u) == 0u)"
                return f"""            if (a_row_ok) {{
                const u64 sbo_ = a_row_off + (u64)({sb_e}) * (is_soa_a ? 2816u : 176u);
                if ({c_hdr}) {{
                    const u64 ho_  = sbo_ + (u64)(is_soa_a ? (2560u + (sr2 & 15u) * 16u) : 0u);
                    const u64 hmo_ = sbo_ + (u64)((is_soa_a ? (2048u + (sr2 & 15u) * 32u) : 16u) + g2 * 16u);
                    {pfx}hdr = {_ld("b128", "ho_")};
                    {pfx}hm  = {_ld("b128", "hmo_")};
                }}
                if ({c_q}) {{
                    const u64 qo_ = sbo_ + (u64)((is_soa_a ? ((sr2 & 15u) * 128u) : 48u) + ((u32)({ch_e}) >> 1) * 32u + g2 * 16u);
                    {pfx}q = {_ld("b128", "qo_")};
                }}
            }}"""
            def commit_fn(lds_dst, ch_e):
                return f"""            if (a_row_ok) {{
                float d_ = fp16_to_f32((u16){pfx}hdr[0]), dm_ = -fp16_to_f32((u16)({pfx}hdr[0] >> 16));
                u32 j_ = ({ch_e}), sc_, mv_;
                if (is_soa_a) {{
                    u32 c_ = j_ >> 1;
                    u32 soa_sh_ = (0u - (c_ << 3)) & 31u;
                    u32 hi_ = (c_ >= 2u) ? {pfx}hdr[3] : {pfx}hdr[2];
                    u32 lo_ = (c_ < 2u) ? {pfx}hdr[1] : ((c_ == 2u) ? {pfx}hdr[2] : {pfx}hdr[3]);
                    u32 pk_ = __builtin_amdgcn_alignbit(hi_, lo_, soa_sh_);
                    if (j_ & 1u) pk_ >>= 12u;
                    sc_ = pk_ & 63u;
                    mv_ = (pk_ >> 6u) & 63u;
                }} else {{
                    u32 sw0_ = {pfx}hdr[1], sw1_ = {pfx}hdr[2], sw2_ = {pfx}hdr[3];
                    u32 sh8_ = (j_ & 3u) * 8u;
                    if (j_ < 4u) {{ sc_ = (sw0_ >> sh8_) & 63u; mv_ = (sw1_ >> sh8_) & 63u; }}
                    else {{ sc_ = ((sw2_ >> sh8_) & 15u) | ((sw0_ >> (sh8_ + 2u)) & 48u); mv_ = ((sw2_ >> (sh8_ + 4u)) & 15u) | ((sw1_ >> (sh8_ + 2u)) & 48u); }}
                }}
                f16 dl_ = (f16)(d_ * (float)sc_), ml_ = (f16)(dm_ * (float)mv_);
                f16x2 dl2_ = {{dl_, dl_}}, ml2_ = {{ml_, ml_}};
                u32 qsh_ = (j_ & 1u) * 4u;
                u32x2 a0_ = moe_pack_u8_fma_f16_((({pfx}q[0] >> qsh_) & 0x0f0f0f0fu) | ((({pfx}hm[0] >> j_) & 0x01010101u) << 4), dl2_, ml2_);
                u32x2 a1_ = moe_pack_u8_fma_f16_((({pfx}q[1] >> qsh_) & 0x0f0f0f0fu) | ((({pfx}hm[1] >> j_) & 0x01010101u) << 4), dl2_, ml2_);
                *(__attribute__((address_space(3))) u32x4 *)({lds_dst} + la_o0) = (u32x4){{a0_[0], a0_[1], a1_[0], a1_[1]}};
                a0_ = moe_pack_u8_fma_f16_((({pfx}q[2] >> qsh_) & 0x0f0f0f0fu) | ((({pfx}hm[2] >> j_) & 0x01010101u) << 4), dl2_, ml2_);
                a1_ = moe_pack_u8_fma_f16_((({pfx}q[3] >> qsh_) & 0x0f0f0f0fu) | ((({pfx}hm[3] >> j_) & 0x01010101u) << 4), dl2_, ml2_);
                *(__attribute__((address_space(3))) u32x4 *)({lds_dst} + la_o1) = (u32x4){{a0_[0], a0_[1], a1_[0], a1_[1]}};
            }} else {{
                *(__attribute__((address_space(3))) u32x4 *)({lds_dst} + la_o0) = (u32x4){{0,0,0,0}};
                *(__attribute__((address_space(3))) u32x4 *)({lds_dst} + la_o1) = (u32x4){{0,0,0,0}};
            }}"""
            return rb, True, decls, load_fn, commit_fn

        decls = f"u16 {pfx}d = 0u; u32x4 {pfx}sc16 = {{0,0,0,0}}, {pfx}ql = {{0,0,0,0}}, {pfx}qh = {{0,0,0,0}};"
        def load_fn(sb_e, ch_e, is_pro):
            c_hdr = "true" if is_pro else f"({ch_e} == 0u)"
            c_qh  = "true" if is_pro else f"(({ch_e} & 3u) == 0u)"
            return f"""            if (a_row_ok) {{
                const u64 sbo_ = a_row_off + (u64)({sb_e}) * (is_soa_a ? 3360u : 210u);
                if ({c_hdr}) {{
                    const u64 do_  = sbo_ + (u64)(is_soa_a ? (3328u + (sr2 & 15u) * 2u) : 208u);
                    const u64 sco_ = sbo_ + (u64)(is_soa_a ? (3072u + (sr2 & 15u) * 16u) : 192u);
                    {pfx}d = {_ld("b16", "do_")};
                    {pfx}sc16 = {_ld("b128", "sco_")};
                }}
                if ({c_qh}) {{
                    const u64 qho_ = sbo_ + (u64)((is_soa_a ? (2048u + (sr2 & 15u) * 64u) : 128u) + ((u32)({ch_e}) >> 2) * 32u + g2 * 16u);
                    {pfx}qh = {_ld("b128", "qho_")};
                }}
                const u64 qlo_ = sbo_ + (u64)((is_soa_a ? ((sr2 & 15u) * 128u) : 0u) + ((u32)({ch_e}) >> 2) * 64u + ((u32)({ch_e}) & 1u) * 32u + g2 * 16u);
                {pfx}ql = {_ld("b128", "qlo_")};
            }}"""
        def commit_fn(lds_dst, ch_e):
            return f"""            if (a_row_ok) {{
                u32 ib_ = {ch_e};
                i8 sc_ = (i8)({pfx}sc16[ib_ >> 1] >> (((ib_ & 1u) * 2u + g2) * 8u));
                f16 dl_ = (f16)(fp16_to_f32({pfx}d) * (float)sc_);
                f16x2 dl2_ = {{dl_, dl_}}, off2_ = {{(f16)-1056.0f, (f16)-1056.0f}};
                u32 seg_ = ib_ & 3u, qlsh_ = (seg_ >= 2u) ? 4u : 0u, qhsh_ = seg_ * 2u;
                u32x2 a0_ = moe_pack_u8_sub_mul_f16_((({pfx}ql[0] >> qlsh_) & 0x0f0f0f0fu) | ((({pfx}qh[0] >> qhsh_) & 0x03030303u) << 4), dl2_, off2_);
                u32x2 a1_ = moe_pack_u8_sub_mul_f16_((({pfx}ql[1] >> qlsh_) & 0x0f0f0f0fu) | ((({pfx}qh[1] >> qhsh_) & 0x03030303u) << 4), dl2_, off2_);
                *(__attribute__((address_space(3))) u32x4 *)({lds_dst} + la_o0) = (u32x4){{a0_[0], a0_[1], a1_[0], a1_[1]}};
                a0_ = moe_pack_u8_sub_mul_f16_((({pfx}ql[2] >> qlsh_) & 0x0f0f0f0fu) | ((({pfx}qh[2] >> qhsh_) & 0x03030303u) << 4), dl2_, off2_);
                a1_ = moe_pack_u8_sub_mul_f16_((({pfx}ql[3] >> qlsh_) & 0x0f0f0f0fu) | ((({pfx}qh[3] >> qhsh_) & 0x03030303u) << 4), dl2_, off2_);
                *(__attribute__((address_space(3))) u32x4 *)({lds_dst} + la_o1) = (u32x4){{a0_[0], a0_[1], a1_[0], a1_[1]}};
            }} else {{
                *(__attribute__((address_space(3))) u32x4 *)({lds_dst} + la_o0) = (u32x4){{0,0,0,0}};
                *(__attribute__((address_space(3))) u32x4 *)({lds_dst} + la_o1) = (u32x4){{0,0,0,0}};
            }}"""
        return rb, True, decls, load_fn, commit_fn

    # Dead _emit_moe_wmma_std removed (unified into k_moe_wmma_64_down_wsum_*)

    # =========================================================================
    # 3B. PREFILL WMMA FUSED MoE GATE + UP + (OPTIONAL BIAS) + ALL-7 GLU (BN=64, 2x2 paired)
    # =========================================================================
    wmma_glu_params = [
        "moe_cptr_t ag", "moe_cptr_t au", "moe_cptr_t b_f16", "moe_ptr_t c",
        "moe_cu32p_t meta", "moe_cu32p_t sorted_pairs", "moe_cu32p_t tile_desc",
        "moe_cptr_t bg", "moe_cptr_t bu",
        "u32 n", "u32 k", "u32 m_tiles", "u32 flags", "u32 glu_op",
        "float alpha", "float limit",
        "u64 ag_nb1", "u64 ag_nb2", "u64 au_nb1", "u64 au_nb2", "u64 b_nb1",
        "u64 c_nb0", "u64 c_nb1", "u64 c_nb2", "u64 bg_nb1", "u64 bu_nb1",
    ]
    def _emit_moe_wmma_glu(tname, bn, split_gu=False):
        is_bn128 = (bn == 128)
        bx = 256
        is_nib = (tname in MOE_NIBBLE_SPLIT)
        sw_a_e = "((sr2 & 2u) | ((sr2 >> 2) & 1u))" if is_nib else "((sr2 >> 1) & 3u)"
        lf_a = "lds_load_f16x16_bk32_s2_" if is_nib else "lds_load_f16x16_bk32_s_"
        g_decl, g_init = _moe_iq_grid_lds(tname)
        row_bytes, is_sb, a_decl_all, a_load_all, da_commit = _moe_a_codegen(tname, "a_tile", "rsrc_a", "use_slc_a", "a_nb1_my", "ta_", use_lds_g=True)
        a_commit_all = lambda buf_e, ch_e: da_commit(f"(lds_a[{buf_e}] + la_half)", ch_e)
        soa_setup = (
            "\n    const bool is_soa_a = (uni_u32_(flags & 16u) != 0u);"
            + ("\n    const u64 a_row_off = is_soa_a ? ((u64)(sr2 >> 2) * (a_nb1_my * 4u)) : ((u64)sr2 * a_nb1_my);"
               if tname == "mxfp4" else
               "\n    const u64 a_row_off = is_soa_a ? ((u64)(sr2 >> 4) * (a_nb1_my * 16u)) : ((u64)sr2 * a_nb1_my);")
            if tname in ("q4_k", "q5_k", "q6_k", "q8_0", "q4_0", "q5_1", "mxfp4") else ""
        )
        n_base_mul = 64 if is_bn128 else 32
        has_tn_decl = (
            "    const bool has_tn1 = (uni_u32_(n_base + 16u < m) != 0u);\n"
            "    const bool has_tn2 = (uni_u32_(n_base + 32u < m) != 0u);\n"
            "    const bool has_tn3 = (uni_u32_(n_base + 48u < m) != 0u);"
            if is_bn128 else
            "    const bool has_tn1 = (uni_u32_(n_base + 16u < m) != 0u);"
        )
        a_setup = f"""    const u32 wm = uni_u32_(wid & 3u), wn = uni_u32_(wid >> 2), n_base = uni_u32_(wn * {n_base_mul}u), tid_h = tid & 127u;
    const bool wave_active = (uni_u32_(n_base < m) != 0u);
{has_tn_decl}
    const u32 sr2 = tid_h >> 1, g2 = tid_h & 1u, sw_a = {sw_a_e};
    const u32 la_o0 = sr2 * 32u + ((g2 * 2u + 0u) ^ sw_a) * 8u;
    const u32 la_o1 = sr2 * 32u + ((g2 * 2u + 1u) ^ sw_a) * 8u;
    const u32 la_lo = sr2 * 32u + (g2 ^ sw_a) * 8u;
    const u32 la_hi = sr2 * 32u + ((2u + g2) ^ sw_a) * 8u;
    const u32 la_half = wn * 2048u;
    const u32 valid_rows = uni_u32_((m0 < n) ? ((n - m0 < 64u) ? (n - m0) : 64u) : 0u);
    const bool a_row_ok  = (valid_rows == 64u) || (sr2 < valid_rows);
    const u64 a_nb1_my   = (wn == 0u) ? ag_nb1 : au_nb1;
    const u64 row_bytes  = {row_bytes};
    const u64 a_tile_sz  = (valid_rows > 0u) ? ((u64)(valid_rows - 1u) * a_nb1_my + row_bytes) : 0u;
    const bool use_slc_a = (uni_u32_(((flags & 1u) != 0u) && (a_tile_sz > 0u) && (a_tile_sz <= 0x7fffffffULL)) != 0u);
    moe_cptr_t a_tile = (wn == 0u) ? (ag + (u64)exp_id * ag_nb2 + (u64)m0 * ag_nb1)
                                    : (au + (u64)exp_id * au_nb2 + (u64)m0 * au_nb1);
    const __amdgpu_buffer_rsrc_t rsrc_a = moe_buf_rsrc_(a_tile, use_slc_a ? (u32)a_tile_sz : 0u);{soa_setup}"""
        if split_gu:
            if is_bn128:
                acc_i = (
                    "    f32x8 acc_0 = {0,0,0,0,0,0,0,0}, acc_1 = {0,0,0,0,0,0,0,0}, acc_2 = {0,0,0,0,0,0,0,0}, acc_3 = {0,0,0,0,0,0,0,0},\n"
                    "          acc_4 = {0,0,0,0,0,0,0,0}, acc_5 = {0,0,0,0,0,0,0,0}, acc_6 = {0,0,0,0,0,0,0,0}, acc_7 = {0,0,0,0,0,0,0,0};"
                )
                has_d = (
                    "    const bool has1 = (uni_u32_(m > 16u) != 0u), has2 = (uni_u32_(m > 32u) != 0u), has3 = (uni_u32_(m > 48u) != 0u),\n"
                    "               has4 = (uni_u32_(m > 64u) != 0u), has5 = (uni_u32_(m > 80u) != 0u), has6 = (uni_u32_(m > 96u) != 0u), has7 = (uni_u32_(m > 112u) != 0u);"
                )
            else:
                acc_i = "    f32x8 acc_0 = {0,0,0,0,0,0,0,0}, acc_1 = {0,0,0,0,0,0,0,0}, acc_2 = {0,0,0,0,0,0,0,0}, acc_3 = {0,0,0,0,0,0,0,0};"
                has_d = "    const bool has1 = (uni_u32_(m > 16u) != 0u), has2 = (uni_u32_(m > 32u) != 0u), has3 = (uni_u32_(m > 48u) != 0u);"
        else:
            acc_i = (
                "    f32x8 ag_0 = {0,0,0,0,0,0,0,0}, au_0 = {0,0,0,0,0,0,0,0}, ag_1 = {0,0,0,0,0,0,0,0}, au_1 = {0,0,0,0,0,0,0,0},\n"
                "          ag_2 = {0,0,0,0,0,0,0,0}, au_2 = {0,0,0,0,0,0,0,0}, ag_3 = {0,0,0,0,0,0,0,0}, au_3 = {0,0,0,0,0,0,0,0};"
                if is_bn128 else
                "    f32x8 ag_0 = {0,0,0,0,0,0,0,0}, au_0 = {0,0,0,0,0,0,0,0}, ag_1 = {0,0,0,0,0,0,0,0}, au_1 = {0,0,0,0,0,0,0,0};"
            )
            has_d = ""
        def wmma_sw_block(buf_e):
            if split_gu:
                if is_bn128:
                    return f"""            #pragma unroll
            for (u32 ks = 0u; ks < 32u; ks += 16u) {{
                f16x16 fa  = {lf_a}(lds_a[{buf_e}] + la_half, wm * 16u + lane_rc, ks);
                f16x16 fb0 = lds_load_f16x16_bk32_s_(lds_b[{buf_e}], lane_rc, ks);
                __builtin_amdgcn_s_setprio(1);
                acc_0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fb0, fa, acc_0);
                if (has1) {{ fb0 = lds_load_f16x16_bk32_s_(lds_b[{buf_e}], 16u + lane_rc, ks); acc_1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fb0, fa, acc_1); }}
                if (has2) {{ fb0 = lds_load_f16x16_bk32_s_(lds_b[{buf_e}], 32u + lane_rc, ks); acc_2 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fb0, fa, acc_2); }}
                if (has3) {{ fb0 = lds_load_f16x16_bk32_s_(lds_b[{buf_e}], 48u + lane_rc, ks); acc_3 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fb0, fa, acc_3); }}
                if (has4) {{ fb0 = lds_load_f16x16_bk32_s_(lds_b[{buf_e}], 64u + lane_rc, ks); acc_4 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fb0, fa, acc_4); }}
                if (has5) {{ fb0 = lds_load_f16x16_bk32_s_(lds_b[{buf_e}], 80u + lane_rc, ks); acc_5 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fb0, fa, acc_5); }}
                if (has6) {{ fb0 = lds_load_f16x16_bk32_s_(lds_b[{buf_e}], 96u + lane_rc, ks); acc_6 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fb0, fa, acc_6); }}
                if (has7) {{ fb0 = lds_load_f16x16_bk32_s_(lds_b[{buf_e}], 112u + lane_rc, ks); acc_7 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fb0, fa, acc_7); }}
                __builtin_amdgcn_s_setprio(0);
            }}"""
                return f"""            #pragma unroll
            for (u32 ks = 0u; ks < 32u; ks += 16u) {{
                f16x16 fa  = {lf_a}(lds_a[{buf_e}] + la_half, wm * 16u + lane_rc, ks);
                f16x16 fb0 = lds_load_f16x16_bk32_s_(lds_b[{buf_e}], lane_rc, ks);
                __builtin_amdgcn_s_setprio(1);
                acc_0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fb0, fa, acc_0);
                if (has1) {{ fb0 = lds_load_f16x16_bk32_s_(lds_b[{buf_e}], 16u + lane_rc, ks); acc_1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fb0, fa, acc_1); }}
                if (has2) {{ fb0 = lds_load_f16x16_bk32_s_(lds_b[{buf_e}], 32u + lane_rc, ks); acc_2 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fb0, fa, acc_2); }}
                if (has3) {{ fb0 = lds_load_f16x16_bk32_s_(lds_b[{buf_e}], 48u + lane_rc, ks); acc_3 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fb0, fa, acc_3); }}
                __builtin_amdgcn_s_setprio(0);
            }}"""
            if is_bn128:
                return f"""            if (wave_active) {{
                #pragma unroll
                for (u32 ks = 0u; ks < 32u; ks += 16u) {{
                    f16x16 fg  = {lf_a}(lds_a[{buf_e}], wm * 16u + lane_rc, ks);
                    f16x16 fu  = {lf_a}(lds_a[{buf_e}] + 2048u, wm * 16u + lane_rc, ks);
                    f16x16 fb0 = lds_load_f16x16_bk32_s_(lds_b[{buf_e}], n_base + lane_rc, ks);
                    __builtin_amdgcn_s_setprio(1);
                    ag_0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fb0, fg, ag_0);
                    au_0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fb0, fu, au_0);
                    if (has_tn1) {{
                        f16x16 fb1 = lds_load_f16x16_bk32_s_(lds_b[{buf_e}], n_base + 16u + lane_rc, ks);
                        ag_1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fb1, fg, ag_1);
                        au_1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fb1, fu, au_1);
                        if (has_tn2) {{
                            f16x16 fb2 = lds_load_f16x16_bk32_s_(lds_b[{buf_e}], n_base + 32u + lane_rc, ks);
                            ag_2 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fb2, fg, ag_2);
                            au_2 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fb2, fu, au_2);
                            if (has_tn3) {{
                                f16x16 fb3 = lds_load_f16x16_bk32_s_(lds_b[{buf_e}], n_base + 48u + lane_rc, ks);
                                ag_3 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fb3, fg, ag_3);
                                au_3 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fb3, fu, au_3);
                            }}
                        }}
                    }}
                    __builtin_amdgcn_s_setprio(0);
                }}
            }}"""
            return f"""            if (wave_active) {{
                #pragma unroll
                for (u32 ks = 0u; ks < 32u; ks += 16u) {{
                    f16x16 fg  = {lf_a}(lds_a[{buf_e}], wm * 16u + lane_rc, ks);
                    f16x16 fu  = {lf_a}(lds_a[{buf_e}] + 2048u, wm * 16u + lane_rc, ks);
                    f16x16 fb0 = lds_load_f16x16_bk32_s_(lds_b[{buf_e}], n_base + lane_rc, ks);
                    __builtin_amdgcn_s_setprio(1);
                    ag_0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fb0, fg, ag_0);
                    au_0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fb0, fu, au_0);
                    if (has_tn1) {{
                        f16x16 fb1 = lds_load_f16x16_bk32_s_(lds_b[{buf_e}], n_base + 16u + lane_rc, ks);
                        ag_1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fb1, fg, ag_1);
                        au_1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fb1, fu, au_1);
                    }}
                    __builtin_amdgcn_s_setprio(0);
                }}
            }}"""
        epi_tn23 = """            if (has_tn2) {
                #pragma clang loop unroll(disable)
                for (u32 ii = 0u; ii < 8u; ++ii) {
                    u32 tok = n_base + 32u + lane_half + ii * 2u;
                    if (tok < m) {
                        float val = glu_eval_(ag_2[ii] + bg_v, au_2[ii] + bu_v, glu_op, alpha, limit);
                        if (out_sorted_f16) {
                            cf16[(u64)(t_start + tok) * n + row] = (f16)val;
                        } else {
                            u32 pair = lds_pr[tok];
                            moe_f32p_t cp = (moe_f32p_t)(c + roff + (u64)(pair & 0xffffu) * c_nb1 + (u64)(pair >> 16) * c_nb2);
                            if (use_nt_c) moe_st_slc_f32_(val, cp); else *cp = val;
                        }
                    }
                }
            }
            if (has_tn3) {
                #pragma clang loop unroll(disable)
                for (u32 ii = 0u; ii < 8u; ++ii) {
                    u32 tok = n_base + 48u + lane_half + ii * 2u;
                    if (tok < m) {
                        float val = glu_eval_(ag_3[ii] + bg_v, au_3[ii] + bu_v, glu_op, alpha, limit);
                        if (out_sorted_f16) {
                            cf16[(u64)(t_start + tok) * n + row] = (f16)val;
                        } else {
                            u32 pair = lds_pr[tok];
                            moe_f32p_t cp = (moe_f32p_t)(c + roff + (u64)(pair & 0xffffu) * c_nb1 + (u64)(pair >> 16) * c_nb2);
                            if (use_nt_c) moe_st_slc_f32_(val, cp); else *cp = val;
                        }
                    }
                }
            }""" if is_bn128 else ""
        sgu_hi_epi = """        if (has4) {
            BARRIER();
            if (wn == 0u) {
                SGU_WR_(0u, acc_4);
                if (has5) SGU_WR_(1u, acc_5);
                if (has6) SGU_WR_(2u, acc_6);
                if (has7) SGU_WR_(3u, acc_7);
            }
            BARRIER();
            if (wn != 0u && row < n) {
                SGU_RD_ST_(0u, 64u, acc_4);
                if (has5) SGU_RD_ST_(1u, 80u, acc_5);
                if (has6) SGU_RD_ST_(2u, 96u, acc_6);
                if (has7) SGU_RD_ST_(3u, 112u, acc_7);
            }
        }
""" if is_bn128 else ""
        epilogue = ("""    {
        // Split-GU exact FP32 epilogue: waves 0..3 (gate) exchange FP32 accumulators with waves 4..7 (up)
        // via lds_a (16 KiB = 4 wm * 4 tiles * 8 ii * 32 lanes * 4 B, zero bank conflicts, zero extra LDS).
        const bool out_panel64    = (uni_u32_(flags & 128u) != 0u);
        const bool out_sorted_f16 = out_panel64 || (uni_u32_(flags & 32u) != 0u);
        __attribute__((address_space(3))) float * lds_gu = (__attribute__((address_space(3))) float *)lds_a;
        __attribute__((address_space(3))) u32 * lds_pr = (__attribute__((address_space(3))) u32 *)lds_b[0];
        const u32 slot_base = wm * 1024u;
        const u32 row = m0 + wm * 16u + lane_rc;
        const u64 roff = (u64)row * c_nb0;
        const u64 p64_base = (u64)t_start * n + (u64)(row >> 6) * (u64)m * 64ULL + (u64)(row & 63u);
        const float bg_v = (wn != 0u && row < n && bg) ? *(moe_cf32p_t)(bg + (u64)exp_id * bg_nb1 + (u64)row * 4u) : 0.0f;
        const float bu_v = (wn != 0u && row < n && bu) ? *(moe_cf32p_t)(bu + (u64)exp_id * bu_nb1 + (u64)row * 4u) : 0.0f;
        __attribute__((address_space(1))) f16 * cf16 = (__attribute__((address_space(1))) f16 *)c;
        #define SGU_WR_(T_, ACC_) do { \\
            _Pragma("unroll") \\
            for (u32 ii = 0u; ii < 8u; ++ii) lds_gu[slot_base + (T_) * 256u + ii * 32u + lane] = (ACC_)[ii]; \\
        } while (0)
        #define SGU_RD_ST_(T_, BASE_, ACC_) do { \\
            _Pragma("clang loop unroll(disable)") \\
            for (u32 ii = 0u; ii < 8u; ++ii) { \\
                u32 tok = (BASE_) + lane_half + ii * 2u; \\
                if (tok < m) { \\
                    float gv = lds_gu[slot_base + (T_) * 256u + ii * 32u + lane]; \\
                    float val = glu_eval_(gv + bg_v, (ACC_)[ii] + bu_v, glu_op, alpha, limit); \\
                    if (out_panel64) { \\
                        cf16[p64_base + (u64)tok * 64ULL] = (f16)val; \\
                    } else if (out_sorted_f16) { \\
                        cf16[(u64)(t_start + tok) * n + row] = (f16)val; \\
                    } else { \\
                        u32 pair = lds_pr[tok]; \\
                        moe_f32p_t cp = (moe_f32p_t)(c + roff + (u64)(pair & 0xffffu) * c_nb1 + (u64)(pair >> 16) * c_nb2); \\
                        if (use_nt_c) moe_st_slc_f32_(val, cp); else *cp = val; \\
                    } \\
                } \\
            } \\
        } while (0)
        BARRIER();
        if (!out_sorted_f16 && tid < m) lds_pr[tid] = sorted_pairs[t_start + tid];
        if (wn == 0u) {
            SGU_WR_(0u, acc_0);
            if (has1) SGU_WR_(1u, acc_1);
            if (has2) SGU_WR_(2u, acc_2);
            if (has3) SGU_WR_(3u, acc_3);
        }
        BARRIER();
        if (wn != 0u && row < n) {
            SGU_RD_ST_(0u, 0u, acc_0);
            if (has1) SGU_RD_ST_(1u, 16u, acc_1);
            if (has2) SGU_RD_ST_(2u, 32u, acc_2);
            if (has3) SGU_RD_ST_(3u, 48u, acc_3);
        }
""" + sgu_hi_epi + """        #undef SGU_WR_
        #undef SGU_RD_ST_
    }""") if split_gu else ("""    {
        const bool out_sorted_f16 = (uni_u32_(flags & 32u) != 0u);
        __attribute__((address_space(3))) u32 * lds_pr = (__attribute__((address_space(3))) u32 *)lds_b[0];
        if (!out_sorted_f16) {
            BARRIER();
            if (tid < m) lds_pr[tid] = sorted_pairs[t_start + tid];
            BARRIER();
        }
        const u32 row = m0 + wm * 16u + lane_rc;
        if (wave_active && row < n) {
            const u64 roff = (u64)row * c_nb0;
            const float bg_v = bg ? *(moe_cf32p_t)(bg + (u64)exp_id * bg_nb1 + (u64)row * 4u) : 0.0f;
            const float bu_v = bu ? *(moe_cf32p_t)(bu + (u64)exp_id * bu_nb1 + (u64)row * 4u) : 0.0f;
            __attribute__((address_space(1))) f16 * cf16 = (__attribute__((address_space(1))) f16 *)c;
            #pragma clang loop unroll(disable)
            for (u32 ii = 0u; ii < 8u; ++ii) {
                u32 tok = n_base + lane_half + ii * 2u;
                if (tok < m) {
                    float val = glu_eval_(ag_0[ii] + bg_v, au_0[ii] + bu_v, glu_op, alpha, limit);
                    if (out_sorted_f16) {
                        cf16[(u64)(t_start + tok) * n + row] = (f16)val;
                    } else {
                        u32 pair = lds_pr[tok];
                        moe_f32p_t cp = (moe_f32p_t)(c + roff + (u64)(pair & 0xffffu) * c_nb1 + (u64)(pair >> 16) * c_nb2);
                        if (use_nt_c) moe_st_slc_f32_(val, cp); else *cp = val;
                    }
                }
            }
            if (has_tn1) {
                #pragma clang loop unroll(disable)
                for (u32 ii = 0u; ii < 8u; ++ii) {
                    u32 tok = n_base + 16u + lane_half + ii * 2u;
                    if (tok < m) {
                        float val = glu_eval_(ag_1[ii] + bg_v, au_1[ii] + bu_v, glu_op, alpha, limit);
                        if (out_sorted_f16) {
                            cf16[(u64)(t_start + tok) * n + row] = (f16)val;
                        } else {
                            u32 pair = lds_pr[tok];
                            moe_f32p_t cp = (moe_f32p_t)(c + roff + (u64)(pair & 0xffffu) * c_nb1 + (u64)(pair >> 16) * c_nb2);
                            if (use_nt_c) moe_st_slc_f32_(val, cp); else *cp = val;
                        }
                    }
                }
            }
""" + epi_tn23 + """
        }
    }""")

        if is_bn128:
            b_decl = "        u32x4 pb0 = {0,0,0,0}, pb1 = {0,0,0,0};"
            b_load_fn = lambda kb_e: f"            if (bp0) pb0 = *(const __attribute__((address_space(1))) u32x4 *)(bp0 + (u64)({kb_e}) * 2u);\n            if (bp1) pb1 = *(const __attribute__((address_space(1))) u32x4 *)(bp1 + (u64)({kb_e}) * 2u);"
            b_commit = lambda buf_e: f"            if (b_wr_wave) *(__attribute__((address_space(3))) u32x4 *)(lds_b[{buf_e}] + lb_o0) = pb0;\n            if (b_wr_wave1) *(__attribute__((address_space(3))) u32x4 *)(lds_b[{buf_e}] + lb_o1) = pb1;"
            b_ptr_setup = """    const bool b_wr_wave = (wid * 8u < ((m + 15u) & ~15u));
    const bool b_wr_wave1 = (64u + wid * 8u < ((m + 15u) & ~15u));
    const bool b_active = (sr4 < m);
    const bool b_active1 = (sr4 + 64u < m);
    const u32 b_row0 = b_active ? (b_is_uniq ? (sorted_pairs[t_start + sr4] >> 16) : (t_start + sr4)) : 0u;
    const u32 b_row1 = b_active1 ? (b_is_uniq ? (sorted_pairs[t_start + sr4 + 64u] >> 16) : (t_start + sr4 + 64u)) : 0u;
    moe_cptr_t bp0 = b_active ? (b_f16 + (u64)b_row0 * b_nb1 + (u64)g4 * 16u) : (moe_cptr_t)0;
    moe_cptr_t bp1 = b_active1 ? (b_f16 + (u64)b_row1 * b_nb1 + (u64)g4 * 16u) : (moe_cptr_t)0;
    const u32 lb_o0 = sr4 * 32u + (g4 ^ ((sr4 >> 1) & 3u)) * 8u;
    const u32 lb_o1 = lb_o0 + 64u * 32u;"""
        else:
            b_decl = "        u32x4 pb0 = {0,0,0,0};"
            b_load_fn = lambda kb_e: f"            if (bp0) pb0 = *(const __attribute__((address_space(1))) u32x4 *)(bp0 + (u64)({kb_e}) * 2u);"
            b_commit = lambda buf_e: f"            if (b_wr_wave) *(__attribute__((address_space(3))) u32x4 *)(lds_b[{buf_e}] + lb_o0) = pb0;"
            b_ptr_setup = """    const bool b_wr_wave = (wid * 8u < ((m + 15u) & ~15u));
    const bool b_active = (sr4 < 64u) && (sr4 < m);
    const u32 b_row0 = b_active ? (b_is_uniq ? (sorted_pairs[t_start + sr4] >> 16) : (t_start + sr4)) : 0u;
    moe_cptr_t bp0 = b_active ? (b_f16 + (u64)b_row0 * b_nb1 + (u64)g4 * 16u) : (moe_cptr_t)0;
    const u32 lb_o0 = sr4 * 32u + (g4 ^ ((sr4 >> 1) & 3u)) * 8u;"""

        if is_sb:
            kloop = f"""    const u32 nsb = k >> 8;
    const u32 sb_off = uni_u32_((nsb >= 8u) ? ((exp_id * 5u) & 7u) : 0u);
    if (nsb > 0u) {{
        {a_decl_all}
{b_decl}
        {{
            const u32 sb0 = sb_off;
            {a_load_all("sb0", "0u", True)}
{b_load_fn("(sb0 << 8)")}
            {a_commit_all("0u", "0u")}
            {b_commit("0u")}
        }}
        BARRIER();
        const u32 total_ch = nsb * 8u;
        for (u32 ci = 0u; ci + 1u < total_ch; ++ci) {{
            const u32 cur = ci & 1u, nxt = cur ^ 1u, ni = ci + 1u, ch_n = ni & 7u;
            u32 sb_n = (ni >> 3) + sb_off;
            if (sb_n >= nsb) sb_n -= nsb;
            const u32 kb_n = (sb_n << 8) + (ch_n << 5);
            {a_load_all("sb_n", "ch_n", False)}
{b_load_fn("kb_n")}
            __builtin_amdgcn_sched_barrier(0);
{wmma_sw_block("cur")}
            {a_commit_all("nxt", "ch_n")}
            {b_commit("nxt")}
            BARRIER();
        }}
        {{
            const u32 last = (total_ch - 1u) & 1u;
{wmma_sw_block("last")}
        }}
    }}"""
        else:
            kloop = f"""    const u32 nk = k >> 5;
    const u32 k_off = uni_u32_((nk >= 32u) ? ((exp_id * 11u) & 31u) : ((nk > 8u) ? ((exp_id * 5u) & 7u) : 0u));
    if (nk > 0u) {{
        {a_decl_all}
{b_decl}
        {{
            const u32 kb0 = k_off << 5;
            {a_load_all("k_off", "0u", True)}
{b_load_fn("kb0")}
            {a_commit_all("0u", "0u")}
            {b_commit("0u")}
        }}
        BARRIER();
        for (u32 ki = 0u; ki + 1u < nk; ++ki) {{
            const u32 cur = ki & 1u, nxt = cur ^ 1u;
            u32 kn = ki + 1u + k_off;
            if (kn >= nk) kn -= nk;
            const u32 kb_n = kn << 5;
            {a_load_all("kn", "0u", False)}
{b_load_fn("kb_n")}
            __builtin_amdgcn_sched_barrier(0);
{wmma_sw_block("cur")}
            {a_commit_all("nxt", "0u")}
            {b_commit("nxt")}
            BARRIER();
        }}
        {{
            const u32 last = (nk - 1u) & 1u;
{wmma_sw_block("last")}
        }}
    }}"""

        body = f"""
    __attribute__((address_space(3), aligned(16))) static f16 lds_a[2][2 * 64 * 32];
    __attribute__((address_space(3), aligned(16))) static f16 lds_b[2][{bn} * 32];
{g_decl}
    const u32 wg     = uni_u32_(WG_X());
    const u32 m_tile = uni_u32_(wg % m_tiles);
    const u32 t_idx  = uni_u32_(wg / m_tiles);
    if (t_idx >= uni_u32_(meta[3])) return;
    const u32 exp_id  = uni_u32_(tile_desc[t_idx * 3u + 0u]);
    const u32 t_start = uni_u32_(tile_desc[t_idx * 3u + 1u]);
    const u32 m       = uni_u32_(tile_desc[t_idx * 3u + 2u]);
    const u32 tid     = LID_X();
    const u32 m0      = uni_u32_(m_tile * 64u);
    if (exp_id == 0xffffffffu) {{
        const float zv = glu_eval_(0.0f, 0.0f, glu_op, alpha, limit);
        const bool p64_z  = ((flags & 128u) != 0u);
        const bool sf16_z = p64_z || ((flags & 32u) != 0u);
        __attribute__((address_space(1))) f16 * cf16 = (__attribute__((address_space(1))) f16 *)c;
        for (u32 tok = tid >> 4; tok < m; tok += {bx // 16}u) {{
            if (p64_z) {{
                const u64 pb = (u64)t_start * n + (u64)m_tile * (u64)m * 64ULL + (u64)tok * 64ULL;
                for (u32 r = (tid & 15u); r < 64u; r += 16u) {{
                    if (m0 + r < n) cf16[pb + r] = (f16)zv;
                }}
            }} else if (sf16_z) {{
                for (u32 r = (tid & 15u); r < 64u; r += 16u) {{
                    u32 row = m0 + r;
                    if (row < n) cf16[(u64)(t_start + tok) * n + row] = (f16)zv;
                }}
            }} else {{
                u32 pair = sorted_pairs[t_start + tok];
                u64 poff = (u64)(pair & 0xffffu) * c_nb1 + (u64)(pair >> 16) * c_nb2;
                for (u32 r = (tid & 15u); r < 64u; r += 16u) {{
                    u32 row = m0 + r;
                    if (row < n) *(moe_f32p_t)(c + (u64)row * c_nb0 + poff) = zv;
                }}
            }}
        }}
        return;
    }}
{g_init}
    const u32 wid       = uni_u32_(tid >> 5);
    const u32 lane      = tid & 31u;
    const u32 lane_rc   = lane & 15u;
    const u32 lane_half = lane >> 4;
    const bool use_nt_c = ((flags & 2u) != 0u);
    const bool b_is_uniq = ((flags & 4u) != 0u);
{a_setup}
{has_d}
    const u32 sr4 = tid >> 2, g4 = tid & 3u;
{b_ptr_setup}
{acc_i}
{kloop}
{epilogue}
"""
        return emit_kernel(f"k_moe_wmma_{bn}_glu{'_splitgu' if split_gu else ''}_{tname}", wmma_glu_params, body, occ_256)

    MOE_WMMA_128 = ("q4_k", "q5_k", "q6_k", "iq4_xs", "q8_0", "mxfp4", "q5_1")
    MOE_WMMA_64_SGU = ("q8_0", "q4_k", "q5_k", "q6_k", "iq4_xs")
    for bn in (64,):
        for tname in MOE_WMMA_GLU:
            out.append(_emit_moe_wmma_glu(tname, bn))
    for tname in MOE_WMMA_64_SGU:
        out.append(_emit_moe_wmma_glu(tname, 64, split_gu=True))
    for tname in MOE_WMMA_128:
        out.append(_emit_moe_wmma_glu(tname, 128))
        out.append(_emit_moe_wmma_glu(tname, 128, split_gu=True))

    # --- RegW paired Gate+Up+GLU (MIT Gufo RoutedPair{Q8,F16}Kernel adapted for Q8_0/Q4_K/Q5_K/IQ4_XS) ---
    # Exact 26-arg wmma_glu_params ABI, m_tiles=(n+63)/64, grid, block=(256,1,1) as k_moe_wmma_128_glu_splitgu_*.
    # Zero lds_a, zero gate/up LDS exchange (same lane owns gate [0..3] & up [4..7]!), BK=2 (K=64/stage),
    # half-wave permlanex16(0,v,fi=true), superblock-hoist on Q4_K/Q5_K/IQ4_XS, IQ4_XS peer_q swap (2x less B/W),
    # single-buffered s_act[2*4*129*16] = 16,512 B (16,896 B LDS total vs 32,768 B in splitgu).
    # Supports AoS + SoA (flags&16), b_is_uniq (flags&4), panel64 (flags&128), sorted_f16 (flags&32),
    # F32 scatter fallback, odd n, bg/bu bias, all 7 GLU ops, and exp_id==0xffffffffu zero fill.
    out.append("""
static inline u32 moe_pair_swap_(u32 v) {
    return (u32)__builtin_amdgcn_permlanex16(0, (int)v, 0x76543210u, 0xfedcba98u, true, false);
}
static inline f16x16 moe_pair_swap_h_(f16x16 v) {
    union { f16x16 h; u32 u[8]; } s, d;
    s.h = v;
    #pragma unroll
    for (u32 i = 0u; i < 8u; ++i) d.u[i] = moe_pair_swap_(s.u[i]);
    return d.h;
}
static inline f16x16 moe_pair_pack_u8_fma_(u32x4 q, f16x2 d2, f16x2 m2) {
    union { u32 u[8]; f16x16 h; } r;
    #pragma unroll
    for (u32 i = 0u; i < 4u; ++i) {
        u32x2 p = w9b_pack_u8_fma_(q[i], d2, m2);
        r.u[2u * i] = p[0]; r.u[2u * i + 1u] = p[1];
    }
    return r.h;
}
static inline f16x16 moe_pair_pack_u8_sub_(u32x4 q, f16x2 d2, f16x2 o2) {
    union { u32 u[8]; f16x16 h; } r;
    #pragma unroll
    for (u32 i = 0u; i < 4u; ++i) {
        u32x2 p = moe_pack_u8_sub_mul_f16_(q[i], d2, o2);
        r.u[2u * i] = p[0]; r.u[2u * i + 1u] = p[1];
    }
    return r.h;
}
static inline f16x16 moe_pair_pack_q8_(u32x4 q, f16x2 d2) {
    union { u32 u[8]; f16x16 h; } r;
    #pragma unroll
    for (u32 i = 0u; i < 4u; ++i) {
        u32x2 p = w9b_pack_q8_(q[i], d2);
        r.u[2u * i] = p[0]; r.u[2u * i + 1u] = p[1];
    }
    return r.h;
}
static inline u32 moe_pair_q45k_sb_(u32x4 hdr, u32 sb32, bool is_soa_a, bool row_live) {
    if (!row_live) return 0u;
    u32 sc, mv;
    if (is_soa_a) {
        u32 c = sb32 >> 1;
        u32 sh = (0u - (c << 3)) & 31u;
        u32 hi = (c >= 2u) ? hdr[3] : hdr[2];
        u32 lo = (c < 2u) ? hdr[1] : ((c == 2u) ? hdr[2] : hdr[3]);
        u32 pk = __builtin_amdgcn_alignbit(hi, lo, sh);
        if (sb32 & 1u) pk >>= 12u;
        sc = pk & 63u;
        mv = (pk >> 6u) & 63u;
    } else {
        u32 sw0 = hdr[1], sw1 = hdr[2], sw2 = hdr[3];
        u32 sh8 = (sb32 & 3u) * 8u;
        if (sb32 < 4u) { sc = (sw0 >> sh8) & 63u; mv = (sw1 >> sh8) & 63u; }
        else { sc = ((sw2 >> sh8) & 15u) | ((sw0 >> (sh8 + 2u)) & 48u); mv = ((sw2 >> (sh8 + 4u)) & 15u) | ((sw1 >> (sh8 + 2u)) & 48u); }
    }
    f16 dl = (f16)(fp16_to_f32((u16)hdr[0]) * (float)sc);
    f16 ml = (f16)(-fp16_to_f32((u16)(hdr[0] >> 16)) * (float)mv);
    union { f16x2 h; u32 u; } p;
    p.h = (f16x2){dl, ml};
    return p.u;
}
""")

    # Universal rare-quant WMMA BN=64 GLU (replaces 13 rare wmma_64_glu_* = -12 kernels; uniform-SGPR u32 qtype)
    rare_wmma_glu_body = """
    __attribute__((address_space(3), aligned(16))) static f16 lds_a[2 * 64 * 32];
    __attribute__((address_space(3), aligned(16))) static f16 lds_b[64 * 32];
    const u32 wg     = uni_u32_(WG_X());
    const u32 m_tile = uni_u32_(wg % m_tiles);
    const u32 t_idx  = uni_u32_(wg / m_tiles);
    if (t_idx >= uni_u32_(meta[3])) return;
    const u32 exp_id  = uni_u32_(tile_desc[t_idx * 3u + 0u]);
    const u32 t_start = uni_u32_(tile_desc[t_idx * 3u + 1u]);
    const u32 m       = uni_u32_(tile_desc[t_idx * 3u + 2u]);
    const u32 tid     = LID_X();
    const u32 m0      = uni_u32_(m_tile * 64u);
    if (exp_id == 0xffffffffu) {
        const float zv = glu_eval_(0.0f, 0.0f, glu_op, alpha, limit);
        const bool sf16_z = ((flags & 32u) != 0u);
        __attribute__((address_space(1))) f16 * cf16 = (__attribute__((address_space(1))) f16 *)c;
        for (u32 tok = tid >> 4; tok < m; tok += 16u) {
            if (sf16_z) {
                for (u32 r = (tid & 15u); r < 64u; r += 16u) {
                    u32 row = m0 + r;
                    if (row < n) cf16[(u64)(t_start + tok) * n + row] = (f16)zv;
                }
            } else {
                u32 pair = sorted_pairs[t_start + tok];
                u64 poff = (u64)(pair & 0xffffu) * c_nb1 + (u64)(pair >> 16) * c_nb2;
                for (u32 r = (tid & 15u); r < 64u; r += 16u) {
                    u32 row = m0 + r;
                    if (row < n) *(moe_f32p_t)(c + (u64)row * c_nb0 + poff) = zv;
                }
            }
        }
        return;
    }
    const u32 wid       = uni_u32_(tid >> 5);
    const u32 lane      = tid & 31u;
    const u32 lane_rc   = lane & 15u;
    const u32 lane_half = lane >> 4;
    const bool use_nt_c = ((flags & 2u) != 0u);
    const bool b_is_uniq = ((flags & 4u) != 0u);
    const u32 wm = uni_u32_(wid & 3u), wn = uni_u32_(wid >> 2), n_base = uni_u32_(wn * 32u), tid_h = tid & 127u;
    const bool wave_active = (uni_u32_(n_base < m) != 0u);
    const bool has_tn1 = (uni_u32_(n_base + 16u < m) != 0u);
    const u32 sr2 = tid_h >> 1, g2 = tid_h & 1u, sw_a = (sr2 >> 1) & 3u;
    const u32 la_o0 = sr2 * 32u + ((g2 * 2u + 0u) ^ sw_a) * 8u;
    const u32 la_o1 = sr2 * 32u + ((g2 * 2u + 1u) ^ sw_a) * 8u;
    const u32 la_half = wn * 2048u;
    const u32 valid_rows = uni_u32_((m0 < n) ? ((n - m0 < 64u) ? (n - m0) : 64u) : 0u);
    const bool a_row_ok  = (valid_rows == 64u) || (sr2 < valid_rows);
    const u64 a_nb1_my   = (wn == 0u) ? ag_nb1 : au_nb1;
    const u8 * a_row_ptr = ((wn == 0u) ? (ag + (u64)exp_id * ag_nb2 + (u64)m0 * ag_nb1)
                                       : (au + (u64)exp_id * au_nb2 + (u64)m0 * au_nb1)) + (u64)sr2 * a_nb1_my;
    u32 BLK, BLKB, BSH;
    flash_type_info_(qtype, &BLK, &BLKB, &BSH);
    const u32 bmask = BLK - 1u;
    const u32 sr4 = tid >> 2, g4 = tid & 3u;
    const bool b_wr_wave = (wid * 8u < ((m + 15u) & ~15u));
    const bool b_active = (sr4 < 64u) && (sr4 < m);
    const u32 b_row0 = b_active ? (b_is_uniq ? (sorted_pairs[t_start + sr4] >> 16) : (t_start + sr4)) : 0u;
    moe_cptr_t bp0 = b_active ? (b_f16 + (u64)b_row0 * b_nb1 + (u64)g4 * 16u) : (moe_cptr_t)0;
    const u32 lb_o0 = sr4 * 32u + (g4 ^ ((sr4 >> 1) & 3u)) * 8u;
    f32x8 ag_0 = {0,0,0,0,0,0,0,0}, au_0 = {0,0,0,0,0,0,0,0}, ag_1 = {0,0,0,0,0,0,0,0}, au_1 = {0,0,0,0,0,0,0,0};
    const u32 nk = k >> 5;
    #pragma clang loop unroll(disable)
    for (u32 ki = 0u; ki < nk; ++ki) {
        const u32 kb = ki << 5;
        __attribute__((address_space(3))) u32 * dst0 = (__attribute__((address_space(3))) u32 *)(lds_a + la_half + la_o0);
        __attribute__((address_space(3))) u32 * dst1 = (__attribute__((address_space(3))) u32 *)(lds_a + la_half + la_o1);
        if (a_row_ok) {
            const u32 k0 = kb + g2 * 16u;
            #pragma clang loop unroll(disable)
            for (u32 p = 0u; p < 4u; ++p) {
                u32 kk0 = k0 + p * 2u, kk1 = kk0 + 1u;
                float f0 = flash_dq_type_(qtype, a_row_ptr + (u64)(kk0 >> BSH) * BLKB, kk0 & bmask);
                float f1 = flash_dq_type_(qtype, a_row_ptr + (u64)(kk1 >> BSH) * BLKB, kk1 & bmask);
                dst0[p] = pack_f16x2_(f0, f1);
            }
            #pragma clang loop unroll(disable)
            for (u32 p = 0u; p < 4u; ++p) {
                u32 kk0 = k0 + 8u + p * 2u, kk1 = kk0 + 1u;
                float f0 = flash_dq_type_(qtype, a_row_ptr + (u64)(kk0 >> BSH) * BLKB, kk0 & bmask);
                float f1 = flash_dq_type_(qtype, a_row_ptr + (u64)(kk1 >> BSH) * BLKB, kk1 & bmask);
                dst1[p] = pack_f16x2_(f0, f1);
            }
        } else {
            *(__attribute__((address_space(3))) u32x4 *)dst0 = (u32x4){0,0,0,0};
            *(__attribute__((address_space(3))) u32x4 *)dst1 = (u32x4){0,0,0,0};
        }
        if (b_wr_wave) {
            u32x4 pb0 = bp0 ? *(const __attribute__((address_space(1))) u32x4 *)(bp0 + (u64)kb * 2u) : (u32x4){0,0,0,0};
            *(__attribute__((address_space(3))) u32x4 *)(lds_b + lb_o0) = pb0;
        }
        BARRIER();
        if (wave_active) {
            #pragma unroll
            for (u32 ks = 0u; ks < 32u; ks += 16u) {
                f16x16 fg  = lds_load_f16x16_bk32_s_(lds_a, wm * 16u + lane_rc, ks);
                f16x16 fu  = lds_load_f16x16_bk32_s_(lds_a + 2048u, wm * 16u + lane_rc, ks);
                f16x16 fb0 = lds_load_f16x16_bk32_s_(lds_b, n_base + lane_rc, ks);
                ag_0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fb0, fg, ag_0);
                au_0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fb0, fu, au_0);
                if (has_tn1) {
                    f16x16 fb1 = lds_load_f16x16_bk32_s_(lds_b, n_base + 16u + lane_rc, ks);
                    ag_1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fb1, fg, ag_1);
                    au_1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fb1, fu, au_1);
                }
            }
        }
        BARRIER();
    }
    {
        const bool out_sorted_f16 = (uni_u32_(flags & 32u) != 0u);
        __attribute__((address_space(3))) u32 * lds_pr = (__attribute__((address_space(3))) u32 *)lds_b;
        if (!out_sorted_f16) {
            if (tid < m) lds_pr[tid] = sorted_pairs[t_start + tid];
            BARRIER();
        }
        const u32 row = m0 + wm * 16u + lane_rc;
        if (wave_active && row < n) {
            const u64 roff = (u64)row * c_nb0;
            const float bg_v = bg ? *(moe_cf32p_t)(bg + (u64)exp_id * bg_nb1 + (u64)row * 4u) : 0.0f;
            const float bu_v = bu ? *(moe_cf32p_t)(bu + (u64)exp_id * bu_nb1 + (u64)row * 4u) : 0.0f;
            __attribute__((address_space(1))) f16 * cf16 = (__attribute__((address_space(1))) f16 *)c;
            #pragma unroll
            for (u32 ii = 0u; ii < 8u; ++ii) {
                u32 tok = n_base + lane_half + ii * 2u;
                if (tok < m) {
                    float val = glu_eval_(ag_0[ii] + bg_v, au_0[ii] + bu_v, glu_op, alpha, limit);
                    if (out_sorted_f16) {
                        cf16[(u64)(t_start + tok) * n + row] = (f16)val;
                    } else {
                        u32 pair = lds_pr[tok];
                        moe_f32p_t cp = (moe_f32p_t)(c + roff + (u64)(pair & 0xffffu) * c_nb1 + (u64)(pair >> 16) * c_nb2);
                        if (use_nt_c) moe_st_slc_f32_(val, cp); else *cp = val;
                    }
                }
            }
            if (has_tn1) {
                #pragma unroll
                for (u32 ii = 0u; ii < 8u; ++ii) {
                    u32 tok = n_base + 16u + lane_half + ii * 2u;
                    if (tok < m) {
                        float val = glu_eval_(ag_1[ii] + bg_v, au_1[ii] + bu_v, glu_op, alpha, limit);
                        if (out_sorted_f16) {
                            cf16[(u64)(t_start + tok) * n + row] = (f16)val;
                        } else {
                            u32 pair = lds_pr[tok];
                            moe_f32p_t cp = (moe_f32p_t)(c + roff + (u64)(pair & 0xffffu) * c_nb1 + (u64)(pair >> 16) * c_nb2);
                            if (use_nt_c) moe_st_slc_f32_(val, cp); else *cp = val;
                        }
                    }
                }
            }
        }
    }
"""
    out.append(emit_kernel("k_moe_wmma_64_glu_rare",
                           ["const u8 * ag", "const u8 * au"] + wmma_glu_params[2:] + ["u32 qtype"],
                           rare_wmma_glu_body, occ_256))

    # =========================================================================
    # 3C. PREFILL WMMA FUSED MoE DOWN + (BIAS) + (SCALE) + PROBS + WSUM (BN=64)
    # =========================================================================
    wmma_dn_params = [
        "moe_cptr_t as", "moe_cptr_t b", "moe_cptr_t probs", "moe_ptr_t c",
        "moe_cu32p_t meta", "moe_cu32p_t sorted_pairs", "moe_cu32p_t tile_desc",
        "moe_cptr_t bd", "moe_cptr_t scale_as",
        "u32 n", "u32 k", "u32 m_tiles", "u32 b_ne1", "u32 flags", "u32 sa_mode",
        "u64 a_nb1", "u64 a_nb2", "u64 b_nb1", "u64 b_nb2",
        "u64 p_nb1", "u64 p_nb2", "u64 c_nb0", "u64 c_nb1",
        "u64 bd_nb1", "u64 sa_nb0", "u64 sa_nb1",
    ]
    def _emit_moe_wmma_down(tname, bn):
        is_bn128 = (bn == 128)
        is_64 = (bn == 64) or is_bn128
        bm = 128 if is_64 else 64
        bx = 256 if is_64 else 128
        is_nib = (tname in MOE_NIBBLE_SPLIT)
        sw_a_e = "((sr2 & 2u) | ((sr2 >> 2) & 1u))" if is_nib else "((sr2 >> 1) & 3u)"
        lf_a = "lds_load_f16x16_bk32_s2_" if is_nib else "lds_load_f16x16_bk32_s_"
        g_decl, g_init = _moe_iq_grid_lds(tname)
        row_bytes, is_sb, da_decl, da_load, da_commit = _moe_a_codegen(tname, "a_tile", "rsrc_a", "use_slc_a", "a_nb1", "ta_", use_lds_g=True)
        if is_bn128:
            acc_i = (
                "    f32x8 acc_0 = {0,0,0,0,0,0,0,0}, acc_1 = {0,0,0,0,0,0,0,0}, acc_2 = {0,0,0,0,0,0,0,0}, acc_3 = {0,0,0,0,0,0,0,0},\n"
                "          acc_4 = {0,0,0,0,0,0,0,0}, acc_5 = {0,0,0,0,0,0,0,0}, acc_6 = {0,0,0,0,0,0,0,0}, acc_7 = {0,0,0,0,0,0,0,0};"
            )
            has_d = (
                "    const bool has1 = (uni_u32_(m > 16u) != 0u), has2 = (uni_u32_(m > 32u) != 0u), has3 = (uni_u32_(m > 48u) != 0u),\n"
                "               has4 = (uni_u32_(m > 64u) != 0u), has5 = (uni_u32_(m > 80u) != 0u), has6 = (uni_u32_(m > 96u) != 0u), has7 = (uni_u32_(m > 112u) != 0u);"
            )
            def wmma_dn_blk(buf_e):
                return f"""            #pragma unroll
            for (u32 ks = 0u; ks < 32u; ks += 16u) {{
                f16x16 fa  = {lf_a}(lds_a[{buf_e}], wid * 16u + lane_rc, ks);
                f16x16 fb0 = lds_load_f16x16_bk32_s_(lds_b[{buf_e}], lane_rc, ks);
                __builtin_amdgcn_s_setprio(1);
                acc_0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fb0, fa, acc_0);
                if (has1) {{ fb0 = lds_load_f16x16_bk32_s_(lds_b[{buf_e}], 16u + lane_rc, ks); acc_1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fb0, fa, acc_1); }}
                if (has2) {{ fb0 = lds_load_f16x16_bk32_s_(lds_b[{buf_e}], 32u + lane_rc, ks); acc_2 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fb0, fa, acc_2); }}
                if (has3) {{ fb0 = lds_load_f16x16_bk32_s_(lds_b[{buf_e}], 48u + lane_rc, ks); acc_3 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fb0, fa, acc_3); }}
                if (has4) {{ fb0 = lds_load_f16x16_bk32_s_(lds_b[{buf_e}], 64u + lane_rc, ks); acc_4 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fb0, fa, acc_4); }}
                if (has5) {{ fb0 = lds_load_f16x16_bk32_s_(lds_b[{buf_e}], 80u + lane_rc, ks); acc_5 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fb0, fa, acc_5); }}
                if (has6) {{ fb0 = lds_load_f16x16_bk32_s_(lds_b[{buf_e}], 96u + lane_rc, ks); acc_6 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fb0, fa, acc_6); }}
                if (has7) {{ fb0 = lds_load_f16x16_bk32_s_(lds_b[{buf_e}], 112u + lane_rc, ks); acc_7 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fb0, fa, acc_7); }}
                __builtin_amdgcn_s_setprio(0);
            }}"""
            epi_body = """        const u32 row = m0 + wid * 16u + lane_rc;
        if (row < n) {
            const u64 roff = (u64)row * c_nb0;
            const float sa_v = (scale_as && sa_mode != 0u) ? moe_load_sa_(scale_as, sa_mode, exp_id, row, sa_nb0, sa_nb1) : 1.0f;
            const float bd_v = bd ? *(moe_cf32p_t)(bd + (u64)exp_id * bd_nb1 + (u64)row * 4u) : 0.0f;
            if (probs) {
                #define MOE_DN_AT_(BASE_, ACC_) do { \\
                    _Pragma("clang loop unroll(disable)") \\
                    for (u32 ii = 0u; ii < 8u; ++ii) { \\
                        u32 tok = (BASE_) + lane_half + ii * 2u; \\
                        if (tok < m) { \\
                            __builtin_amdgcn_global_atomic_fadd_f32( \\
                                (moe_f32p_t)(c + roff + (u64)lds_tk[tok] * c_nb1), \\
                                ((ACC_)[ii] * sa_v + bd_v) * lds_pr[tok]); \\
                        } \\
                    } \\
                } while (0)
                MOE_DN_AT_(0u, acc_0);
                if (has1) MOE_DN_AT_(16u, acc_1);
                if (has2) MOE_DN_AT_(32u, acc_2);
                if (has3) MOE_DN_AT_(48u, acc_3);
                if (has4) MOE_DN_AT_(64u, acc_4);
                if (has5) MOE_DN_AT_(80u, acc_5);
                if (has6) MOE_DN_AT_(96u, acc_6);
                if (has7) MOE_DN_AT_(112u, acc_7);
                #undef MOE_DN_AT_
            } else {
                const u32 act_op = uni_u32_((flags >> 8) & 7u);
                const bool out_sorted_f16 = (uni_u32_(flags & 64u) != 0u);
                __attribute__((address_space(1))) f16 * cf16 = (__attribute__((address_space(1))) f16 *)c;
                #define MOE_DN_ST_(BASE_, ACC_) do { \\
                    _Pragma("clang loop unroll(disable)") \\
                    for (u32 ii = 0u; ii < 8u; ++ii) { \\
                        u32 tok = (BASE_) + lane_half + ii * 2u; \\
                        if (tok < m) { \\
                            float val_ = moe_act_eval_((ACC_)[ii] * sa_v + bd_v, act_op); \\
                            if (out_sorted_f16) { \\
                                __builtin_nontemporal_store((f16)val_, &cf16[(u64)(t_start + tok) * n + row]); \\
                            } else { \\
                                *(moe_f32p_t)(c + roff + (u64)lds_sl[tok] * p_nb1 + (u64)lds_tk[tok] * p_nb2) = val_; \\
                            } \\
                        } \\
                    } \\
                } while (0)
                MOE_DN_ST_(0u, acc_0);
                if (has1) MOE_DN_ST_(16u, acc_1);
                if (has2) MOE_DN_ST_(32u, acc_2);
                if (has3) MOE_DN_ST_(48u, acc_3);
                if (has4) MOE_DN_ST_(64u, acc_4);
                if (has5) MOE_DN_ST_(80u, acc_5);
                if (has6) MOE_DN_ST_(96u, acc_6);
                if (has7) MOE_DN_ST_(112u, acc_7);
                #undef MOE_DN_ST_
            }
        }"""
        elif is_64:
            acc_i = "    f32x8 acc_0 = {0,0,0,0,0,0,0,0}, acc_1 = {0,0,0,0,0,0,0,0}, acc_2 = {0,0,0,0,0,0,0,0}, acc_3 = {0,0,0,0,0,0,0,0};"
            has_d = "    const bool has1 = (uni_u32_(m > 16u) != 0u), has2 = (uni_u32_(m > 32u) != 0u), has3 = (uni_u32_(m > 48u) != 0u);"
            def wmma_dn_blk(buf_e):
                if tname == "q8_0":
                    return f"""            #pragma unroll
            for (u32 ks = 0u; ks < 32u; ks += 16u) {{
                f16x16 fa  = {lf_a}(lds_a[{buf_e}], wid * 16u + lane_rc, ks);
                f16x16 fb0 = lds_load_f16x16_bk32_s_(lds_b[{buf_e}], lane_rc, ks);
                __builtin_amdgcn_s_setprio(1);
                acc_0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fb0, fa, acc_0);
                if (has1) {{
                    fb0 = lds_load_f16x16_bk32_s_(lds_b[{buf_e}], 16u + lane_rc, ks);
                    acc_1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fb0, fa, acc_1);
                    if (has2) {{
                        fb0 = lds_load_f16x16_bk32_s_(lds_b[{buf_e}], 32u + lane_rc, ks);
                        acc_2 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fb0, fa, acc_2);
                        if (has3) {{
                            fb0 = lds_load_f16x16_bk32_s_(lds_b[{buf_e}], 48u + lane_rc, ks);
                            acc_3 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fb0, fa, acc_3);
                        }}
                    }}
                }}
                __builtin_amdgcn_s_setprio(0);
            }}"""
                return f"""            #pragma unroll
            for (u32 ks = 0u; ks < 32u; ks += 16u) {{
                f16x16 fa  = {lf_a}(lds_a[{buf_e}], wid * 16u + lane_rc, ks);
                f16x16 fb0 = lds_load_f16x16_bk32_s_(lds_b[{buf_e}], lane_rc, ks);
                __builtin_amdgcn_s_setprio(1);
                acc_0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fb0, fa, acc_0);
                if (has1) {{
                    f16x16 fb1 = lds_load_f16x16_bk32_s_(lds_b[{buf_e}], 16u + lane_rc, ks);
                    if (has2) fb0 = lds_load_f16x16_bk32_s_(lds_b[{buf_e}], 32u + lane_rc, ks);
                    acc_1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fb1, fa, acc_1);
                    if (has2) {{
                        if (has3) fb1 = lds_load_f16x16_bk32_s_(lds_b[{buf_e}], 48u + lane_rc, ks);
                        acc_2 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fb0, fa, acc_2);
                        if (has3) {{
                            acc_3 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fb1, fa, acc_3);
                        }}
                    }}
                }}
                __builtin_amdgcn_s_setprio(0);
            }}"""
            epi_body = """        const u32 row = m0 + wid * 16u + lane_rc;
        if (row < n) {
            const u64 roff = (u64)row * c_nb0;
            const float sa_v = (scale_as && sa_mode != 0u) ? moe_load_sa_(scale_as, sa_mode, exp_id, row, sa_nb0, sa_nb1) : 1.0f;
            const float bd_v = bd ? *(moe_cf32p_t)(bd + (u64)exp_id * bd_nb1 + (u64)row * 4u) : 0.0f;
            if (probs) {
                #define MOE_DN_AT_(BASE_, ACC_) do { \\
                    _Pragma("clang loop unroll(disable)") \\
                    for (u32 ii = 0u; ii < 8u; ++ii) { \\
                        u32 tok = (BASE_) + lane_half + ii * 2u; \\
                        if (tok < m) { \\
                            __builtin_amdgcn_global_atomic_fadd_f32( \\
                                (moe_f32p_t)(c + roff + (u64)lds_tk[tok] * c_nb1), \\
                                ((ACC_)[ii] * sa_v + bd_v) * lds_pr[tok]); \\
                        } \\
                    } \\
                } while (0)
                MOE_DN_AT_(0u, acc_0);
                if (has1) MOE_DN_AT_(16u, acc_1);
                if (has2) MOE_DN_AT_(32u, acc_2);
                if (has3) MOE_DN_AT_(48u, acc_3);
                #undef MOE_DN_AT_
            } else {
                const u32 act_op = uni_u32_((flags >> 8) & 7u);
                const bool out_sorted_f16 = (uni_u32_(flags & 64u) != 0u);
                __attribute__((address_space(1))) f16 * cf16 = (__attribute__((address_space(1))) f16 *)c;
                #define MOE_DN_ST_(BASE_, ACC_) do { \\
                    _Pragma("clang loop unroll(disable)") \\
                    for (u32 ii = 0u; ii < 8u; ++ii) { \\
                        u32 tok = (BASE_) + lane_half + ii * 2u; \\
                        if (tok < m) { \\
                            float val_ = moe_act_eval_((ACC_)[ii] * sa_v + bd_v, act_op); \\
                            if (out_sorted_f16) { \\
                                __builtin_nontemporal_store((f16)val_, &cf16[(u64)(t_start + tok) * n + row]); \\
                            } else { \\
                                *(moe_f32p_t)(c + roff + (u64)lds_sl[tok] * p_nb1 + (u64)lds_tk[tok] * p_nb2) = val_; \\
                            } \\
                        } \\
                    } \\
                } while (0)
                MOE_DN_ST_(0u, acc_0);
                if (has1) MOE_DN_ST_(16u, acc_1);
                if (has2) MOE_DN_ST_(32u, acc_2);
                if (has3) MOE_DN_ST_(48u, acc_3);
                #undef MOE_DN_ST_
            }
        }"""
        else:
            acc_i = "    f32x8 acc_0 = {0,0,0,0,0,0,0,0};"
            has_d = ""
            def wmma_dn_blk(buf_e):
                return f"""            #pragma unroll
            for (u32 ks = 0u; ks < 32u; ks += 16u) {{
                f16x16 fa  = lds_load_f16x16_bk32_s_(lds_a[{buf_e}], wid * 16u + lane_rc, ks);
                f16x16 fb0 = lds_load_f16x16_bk32_s_(lds_b[{buf_e}], lane_rc, ks);
                __builtin_amdgcn_s_setprio(1);
                acc_0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fb0, fa, acc_0);
                __builtin_amdgcn_s_setprio(0);
            }}"""
            epi_body = """        const u32 row = m0 + wid * 16u + lane_rc;
        if (row < n) {
            const u64 roff = (u64)row * c_nb0;
            const float sa_v = (scale_as && sa_mode != 0u) ? moe_load_sa_(scale_as, sa_mode, exp_id, row, sa_nb0, sa_nb1) : 1.0f;
            const float bd_v = bd ? *(moe_cf32p_t)(bd + (u64)exp_id * bd_nb1 + (u64)row * 4u) : 0.0f;
            #pragma unroll
            for (u32 ii = 0u; ii < 8u; ++ii) {
                u32 tok = lane_half + ii * 2u;
                if (tok < m) {
                    __builtin_amdgcn_global_atomic_fadd_f32(
                        (moe_f32p_t)(c + roff + (u64)lds_tk[tok] * c_nb1),
                        (acc_0[ii] * sa_v + bd_v) * lds_pr[tok]);
                }
            }
        }"""

        if is_bn128:
            b_ld_step = lambda kb_e: f"""            if (bp0 || bp1) {{
                const u64 _bkb = b_panel64
                    ? (((u64)(({kb_e}) >> 6) * (u64)m) * 128u + (u64)(({kb_e}) & 63u) * 2u)
                    : ((u64)({kb_e}) * 2u);
                if (bp0) {{
                    if (b_sorted_f16) {{
                        b0a.u = *(const __attribute__((address_space(1))) u32x4 *)(bp0 + _bkb);
                    }} else {{
                        moe_cptr_t p_ = bp0 + (u64)({kb_e}) * 4u;
                        b0a.f = *(const __attribute__((address_space(1))) moe_f32x4_u *)(p_);
                        b0b   = *(const __attribute__((address_space(1))) moe_f32x4_u *)(p_ + 16u);
                    }}
                }}
                if (bp1) {{
                    if (b_sorted_f16) {{
                        b1a.u = *(const __attribute__((address_space(1))) u32x4 *)(bp1 + _bkb);
                    }} else {{
                        moe_cptr_t p_ = bp1 + (u64)({kb_e}) * 4u;
                        b1a.f = *(const __attribute__((address_space(1))) moe_f32x4_u *)(p_);
                        b1b   = *(const __attribute__((address_space(1))) moe_f32x4_u *)(p_ + 16u);
                    }}
                }}
            }}"""
            b_cm_step = lambda buf_e: f"""            if (b_wr_wave) {{
                if (b_sorted_f16) {{
                    *(__attribute__((address_space(3))) u32x4 *)(lds_b[{buf_e}] + lb_o0) = b0a.u;
                }} else {{
                    *(__attribute__((address_space(3))) u32x4 *)(lds_b[{buf_e}] + lb_o0) = (u32x4){{
                        pack_f16x2_(b0a.f[0], b0a.f[1]), pack_f16x2_(b0a.f[2], b0a.f[3]),
                        pack_f16x2_(b0b[0], b0b[1]), pack_f16x2_(b0b[2], b0b[3])}};
                }}
            }}
            if (b_wr_wave1) {{
                if (b_sorted_f16) {{
                    *(__attribute__((address_space(3))) u32x4 *)(lds_b[{buf_e}] + lb_o1) = b1a.u;
                }} else {{
                    *(__attribute__((address_space(3))) u32x4 *)(lds_b[{buf_e}] + lb_o1) = (u32x4){{
                        pack_f16x2_(b1a.f[0], b1a.f[1]), pack_f16x2_(b1a.f[2], b1a.f[3]),
                        pack_f16x2_(b1b[0], b1b[1]), pack_f16x2_(b1b[2], b1b[3])}};
                }}
            }}"""
            b_reg_decl = """        union { f32x4 f; u32x4 u; } b0a; b0a.u = (u32x4){0,0,0,0};
        f32x4 b0b = {0,0,0,0};
        union { f32x4 f; u32x4 u; } b1a; b1a.u = (u32x4){0,0,0,0};
        f32x4 b1b = {0,0,0,0};"""
            b_dn_setup = """    const bool b_wr_wave = (wid * 8u < ((m + 15u) & ~15u));
    const bool b_wr_wave1 = (64u + wid * 8u < ((m + 15u) & ~15u));
    const bool b_active = (sr4 < m);
    const bool b_active1 = (sr4 + 64u < m);
    moe_cptr_t bp0 = (moe_cptr_t)0;
    moe_cptr_t bp1 = (moe_cptr_t)0;
    if (b_active) {
        if (b_panel64) {
            bp0 = b + (u64)t_start * ((u64)k * 2u) + (u64)sr4 * 128u + (u64)g4 * 16u;
        } else if (b_sorted_f16) {
            bp0 = b + (u64)(t_start + sr4) * ((u64)k * 2u) + (u64)g4 * 16u;
        } else {
            u32 pair = sorted_pairs[t_start + sr4];
            u32 sl = pair & 0xffffu, tk = pair >> 16;
            u32 b_sl = (b_ne1 == 1u) ? 0u : ((sl < b_ne1) ? sl : (sl % b_ne1));
            bp0 = b + (u64)b_sl * b_nb1 + (u64)tk * b_nb2 + (u64)g4 * 32u;
        }
    }
    if (b_active1) {
        if (b_panel64) {
            bp1 = b + (u64)t_start * ((u64)k * 2u) + (u64)(sr4 + 64u) * 128u + (u64)g4 * 16u;
        } else if (b_sorted_f16) {
            bp1 = b + (u64)(t_start + sr4 + 64u) * ((u64)k * 2u) + (u64)g4 * 16u;
        } else {
            u32 pair = sorted_pairs[t_start + sr4 + 64u];
            u32 sl = pair & 0xffffu, tk = pair >> 16;
            u32 b_sl = (b_ne1 == 1u) ? 0u : ((sl < b_ne1) ? sl : (sl % b_ne1));
            bp1 = b + (u64)b_sl * b_nb1 + (u64)tk * b_nb2 + (u64)g4 * 32u;
        }
    }
    const u32 lb_o0 = sr4 * 32u + (g4 ^ ((sr4 >> 1) & 3u)) * 8u;
    const u32 lb_o1 = lb_o0 + 64u * 32u;"""
        else:
            b_ld_step = lambda kb_e: f"""            if (bp0) {{
                if (b_sorted_f16) {{
                    b0a.u = *(const __attribute__((address_space(1))) u32x4 *)(bp0 + (u64)({kb_e}) * 2u);
                }} else {{
                    moe_cptr_t p_ = bp0 + (u64)({kb_e}) * 4u;
                    b0a.f = *(const __attribute__((address_space(1))) moe_f32x4_u *)(p_);
                    b0b   = *(const __attribute__((address_space(1))) moe_f32x4_u *)(p_ + 16u);
                }}
            }}"""
            b_cm_step = lambda buf_e: f"""            if (b_wr_wave) {{
                if (b_sorted_f16) {{
                    *(__attribute__((address_space(3))) u32x4 *)(lds_b[{buf_e}] + lb_o0) = b0a.u;
                }} else {{
                    *(__attribute__((address_space(3))) u32x4 *)(lds_b[{buf_e}] + lb_o0) = (u32x4){{
                        pack_f16x2_(b0a.f[0], b0a.f[1]), pack_f16x2_(b0a.f[2], b0a.f[3]),
                        pack_f16x2_(b0b[0], b0b[1]), pack_f16x2_(b0b[2], b0b[3])}};
                }}
            }}"""
            b_reg_decl = """        union { f32x4 f; u32x4 u; } b0a; b0a.u = (u32x4){0,0,0,0};
        f32x4 b0b = {0,0,0,0};"""
            b_dn_setup = f"""    const bool b_wr_wave = (wid * 8u < ((m + 15u) & ~15u));
    const bool b_active = (sr4 < {bn}u) && (sr4 < m);
    moe_cptr_t bp0 = (moe_cptr_t)0;
    if (b_active) {{
        if (b_sorted_f16) {{
            bp0 = b + (u64)(t_start + sr4) * ((u64)k * 2u) + (u64)g4 * 16u;
        }} else {{
            u32 pair = sorted_pairs[t_start + sr4];
            u32 sl = pair & 0xffffu, tk = pair >> 16;
            u32 b_sl = (b_ne1 == 1u) ? 0u : ((sl < b_ne1) ? sl : (sl % b_ne1));
            bp0 = b + (u64)b_sl * b_nb1 + (u64)tk * b_nb2 + (u64)g4 * 32u;
        }}
    }}
    const u32 lb_o0 = sr4 * 32u + (g4 ^ ((sr4 >> 1) & 3u)) * 8u;"""


        if is_sb:
            kloop = f"""    const u32 nsb = k >> 8;
    const u32 sb_off = uni_u32_((nsb >= 8u) ? ((exp_id * 5u) & 7u) : 0u);
    if (nsb > 0u) {{
        {da_decl}
{b_reg_decl}
        {{
            const u32 sb0 = sb_off;
            {da_load("sb0", "0u", True)}
            {b_ld_step("(sb0 << 8)")}
            {da_commit("lds_a[0]", "0u")}
            {b_cm_step("0u")}
        }}
        BARRIER();
        const u32 total_ch = nsb * 8u;
        for (u32 ci = 0u; ci + 1u < total_ch; ++ci) {{
            const u32 cur = ci & 1u, nxt = cur ^ 1u, ni = ci + 1u, ch_n = ni & 7u;
            u32 sb_n = (ni >> 3) + sb_off;
            if (sb_n >= nsb) sb_n -= nsb;
            const u32 kb_n = (sb_n << 8) + (ch_n << 5);
            {da_load("sb_n", "ch_n", False)}
            {b_ld_step("kb_n")}
            __builtin_amdgcn_sched_barrier(0);
{wmma_dn_blk("cur")}
            {da_commit("lds_a[nxt]", "ch_n")}
            {b_cm_step("nxt")}
            BARRIER();
        }}
        {{
            const u32 last = (total_ch - 1u) & 1u;
{wmma_dn_blk("last")}
        }}
    }}"""
        else:
            kloop = f"""    const u32 nk = k >> 5;
    const u32 k_off = uni_u32_((nk >= 32u) ? ((exp_id * 11u) & 31u) : ((nk > 8u) ? ((exp_id * 5u) & 7u) : 0u));
    if (nk > 0u) {{
        {da_decl}
{b_reg_decl}
        {{
            const u32 kb0 = k_off << 5;
            {da_load("k_off", "0u", True)}
            {b_ld_step("kb0")}
            {da_commit("lds_a[0]", "0u")}
            {b_cm_step("0u")}
        }}
        BARRIER();
        for (u32 ki = 0u; ki + 1u < nk; ++ki) {{
            const u32 cur = ki & 1u, nxt = cur ^ 1u;
            u32 kn = ki + 1u + k_off;
            if (kn >= nk) kn -= nk;
            const u32 kb_n = kn << 5;
            {da_load("kn", "0u", False)}
            {b_ld_step("kb_n")}
            __builtin_amdgcn_sched_barrier(0);
{wmma_dn_blk("cur")}
            {da_commit("lds_a[nxt]", "0u")}
            {b_cm_step("nxt")}
            BARRIER();
        }}
        {{
            const u32 last = (nk - 1u) & 1u;
{wmma_dn_blk("last")}
        }}
    }}"""

        soa_setup = (
            "\n    const bool is_soa_a = (uni_u32_(flags & 16u) != 0u);"
            + ("\n    const u64 a_row_off = is_soa_a ? ((u64)(sr2 >> 2) * (a_nb1 * 4u)) : ((u64)sr2 * a_nb1);"
               if tname == "mxfp4" else
               "\n    const u64 a_row_off = is_soa_a ? ((u64)(sr2 >> 4) * (a_nb1 * 16u)) : ((u64)sr2 * a_nb1);")
            if tname in ("q4_k", "q5_k", "q6_k", "q8_0", "q4_0", "q5_1", "mxfp4") else ""
        )
        body = f"""
    __attribute__((address_space(3), aligned(16))) static f16 lds_a[2][{bm} * 32];
    __attribute__((address_space(3), aligned(16))) static f16 lds_b[2][{bn} * 32];
{g_decl}
    const u32 wg     = uni_u32_(WG_X());
    const u32 m_tile = uni_u32_(wg % m_tiles);
    const u32 t_idx  = uni_u32_(wg / m_tiles);
    const u32 n_tiles = uni_u32_(probs ? meta[0] : meta[3]);
    if (t_idx >= n_tiles) return;
    const u32 exp_id  = uni_u32_(tile_desc[t_idx * 3u + 0u]);
    const u32 t_start = uni_u32_(tile_desc[t_idx * 3u + 1u]);
    const u32 m       = uni_u32_(tile_desc[t_idx * 3u + 2u]);
    const u32 tid     = LID_X();
    const u32 m0      = uni_u32_(m_tile * {bm}u);
    if (!probs && exp_id == 0xffffffffu) {{
        const bool out_sorted_f16 = (uni_u32_(flags & 64u) != 0u);
        __attribute__((address_space(1))) f16 * cf16 = (__attribute__((address_space(1))) f16 *)c;
        for (u32 tok = tid >> 4; tok < m; tok += {bx // 16}u) {{
            if (out_sorted_f16) {{
                for (u32 r = (tid & 15u); r < {bm}u; r += 16u) {{
                    u32 row = m0 + r;
                    if (row < n) cf16[(u64)(t_start + tok) * n + row] = (f16)0.0f;
                }}
            }} else {{
                u32 pair = sorted_pairs[t_start + tok];
                u64 poff = (u64)(pair & 0xffffu) * p_nb1 + (u64)(pair >> 16) * p_nb2;
                for (u32 r = (tid & 15u); r < {bm}u; r += 16u) {{
                    u32 row = m0 + r;
                    if (row < n) *(moe_f32p_t)(c + (u64)row * c_nb0 + poff) = 0.0f;
                }}
            }}
        }}
        return;
    }}
{g_init}
    const u32 wid     = uni_u32_(tid >> 5);
    const u32 lane    = tid & 31u;
    const u32 lane_rc = lane & 15u;
    const u32 lane_half = lane >> 4;
{has_d}
    const u32 sr2     = tid >> 1, g2 = tid & 1u, sw_a = {sw_a_e};
    const u32 la_o0   = sr2 * 32u + ((g2 * 2u + 0u) ^ sw_a) * 8u;
    const u32 la_o1   = la_o0 ^ 8u;
    const u32 la_lo   = sr2 * 32u + (g2 ^ sw_a) * 8u;
    const u32 la_hi   = sr2 * 32u + ((2u + g2) ^ sw_a) * 8u;
    const u32 valid_rows = uni_u32_((m0 < n) ? ((n - m0 < {bm}u) ? (n - m0) : {bm}u) : 0u);
    const bool a_row_ok  = (valid_rows == {bm}u) || (sr2 < valid_rows);
    const u64 row_bytes  = {row_bytes};
    const u64 a_tile_sz  = (valid_rows > 0u) ? ((u64)(valid_rows - 1u) * a_nb1 + row_bytes) : 0u;
    const bool use_slc_a = (uni_u32_(((flags & 1u) != 0u) && (a_tile_sz > 0u) && (a_tile_sz <= 0x7fffffffULL)) != 0u);
    moe_cptr_t a_tile   = as + (u64)exp_id * a_nb2 + (u64)m0 * a_nb1;
    const __amdgpu_buffer_rsrc_t rsrc_a = moe_buf_rsrc_(a_tile, use_slc_a ? (u32)a_tile_sz : 0u);{soa_setup}
    const bool b_panel64    = (uni_u32_(flags & 128u) != 0u);
    const bool b_sorted_f16 = b_panel64 || (uni_u32_(flags & 32u) != 0u);
    (void)b_panel64;
    const u32 sr4 = tid >> 2, g4 = tid & 3u;
{b_dn_setup}
{acc_i}
{kloop}
    {{
        __attribute__((address_space(3))) u32   * lds_tk = (__attribute__((address_space(3))) u32 *)lds_b[0];
        __attribute__((address_space(3))) float * lds_pr = (__attribute__((address_space(3))) float *)(lds_tk + {bn});
        __attribute__((address_space(3))) u32   * lds_sl = (__attribute__((address_space(3))) u32 *)(lds_tk + {bn});
        if (probs || (uni_u32_(flags & 64u) == 0u)) {{
            BARRIER();
            if (tid < m) {{
                u32 pair = sorted_pairs[t_start + tid];
                u32 sl = pair & 0xffffu, tk = pair >> 16;
                lds_tk[tid] = tk;
                if (probs) lds_pr[tid] = *(moe_cf32p_t)(probs + (u64)sl * p_nb1 + (u64)tk * p_nb2);
                else lds_sl[tid] = sl;
            }}
            BARRIER();
        }}
{epi_body}
    }}
"""
        return emit_kernel(f"k_moe_wmma_{bn}_down_wsum_{tname}", wmma_dn_params, body,
                           occ_256 if is_64 else occ_128)

    for bn in (64,):
        for tname in MOE_WMMA_DN:
            out.append(_emit_moe_wmma_down(tname, bn))
    for tname in MOE_WMMA_128:
        out.append(_emit_moe_wmma_down(tname, 128))

    # --- RegW MoE Down+WSUM (MIT Gufo RoutedDownF16Kernel adapted for Q8_0/Q4_K/Q5_K/Q6_K/IQ4_XS) ---
    # Exact 26-arg wmma_dn_params ABI, m_tiles=(n+127)/128, grid, block=(256,1,1) as k_moe_wmma_128_down_wsum_*.
    # Zero lds_a, BK=2 (K=64/stage), single-buffered s_act[2*4*129*16] = 16,512 B (vs 32,768 B),
    # superblock-hoist on Q4_K/Q5_K/Q6_K/IQ4_XS, IQ4_XS peer_q swap, direct Q6_K w_sc lookup,
    # Double-buffered 0-BC stride-130 LDS epilogue transpose (17,664 B <= 32 KiB) -> 100% coalesced 128B atomic_fadd_f32.
    def _emit_moe_wmma_down_regw(tname, bn=128):
        kname = f"k_moe_wmma_{bn}_down_regw_{tname}"
        ntiles_n = bn // 16
        b_chunks = (bn * 8) // 256
        act_stride = bn + 1
        is_sb = tname in ("q4_k", "q5_k", "q6_k", "iq4_xs")
        has_soa = tname in ("q8_0", "q4_k", "q5_k", "q6_k")

        def _ld128(off_e):
            return f"*(const __attribute__((address_space(1))) moe_u32x4_u *)(a_tile + ({off_e}))"
        def _ld64(off_e):
            return f"*(const __attribute__((address_space(1))) moe_u32x2_u *)(a_tile + ({off_e}))"
        def _ld16(off_e):
            return f"*(const __attribute__((address_space(1))) moe_u16_u *)(a_tile + ({off_e}))"

        if tname == "q8_0":
            w_decls = "    u32 w_d[2][2]; u32x4 w_q[2][2];"
        elif tname == "q4_k":
            w_decls = "    u32x4 w_rhdr, w_rc[4], w_hdr, w_c[4]; u32 w_own_sc;"
        elif tname == "q5_k":
            w_decls = "    u32x4 w_rhdr, w_rhm, w_rc[4], w_hdr, w_hm, w_c[4]; u32 w_own_sc;"
        elif tname == "q6_k":
            w_decls = "    u16 w_rd, w_d; u32x4 w_rsc, w_sc, w_rqh[2], w_qh[2], w_rql[4], w_ql[4];"
        else:  # iq4_xs
            w_decls = "    u32x2 w_rhdr, w_rc[8], w_hdr, w_c[8]; u32 w_own_d;"

        def _fetch_b():
            return f"""        #pragma unroll
        for (u32 i = 0u; i < {b_chunks}u; ++i) {{
            if (b_src[i]) {{
                if (b_sorted_f16) {{
                    a_data[i] = moe_ld_mall_b128_ptr_(b_src[i] + (u64)st_act_ * b_step);
                }} else {{
                    moe_cptr_t p_ = b_src[i] + (u64)st_act_ * 256u;
                    f32x4 v0_ = *(const __attribute__((address_space(1))) moe_f32x4_u *)p_;
                    f32x4 v1_ = *(const __attribute__((address_space(1))) moe_f32x4_u *)(p_ + 16u);
                    a_data[i] = (u32x4){{pack_f16x2_(v0_[0], v0_[1]), pack_f16x2_(v0_[2], v0_[3]),
                                        pack_f16x2_(v1_[0], v1_[1]), pack_f16x2_(v1_[2], v1_[3])}};
                }}
            }}
        }}"""

        def _fetch(buf_s, kb0_e, g_idx=None):
            lines = []
            if tname == "q8_0":
                for b in range(2):
                    lines.append(f"""        if (row_live) {{
            u32 kb_ = ({kb0_e}) + {b}u;
            u64 do_, qo_;
            if (is_soa_a) {{
                u64 tb_ = w_row_off + (u64)(kb_ >> 1) * 1088u;
                u32 sub_ = kb_ & 1u;
                do_ = tb_ + (u64)(1024u + (row_cl & 15u) * 4u + sub_ * 2u);
                qo_ = tb_ + (u64)((row_cl & 15u) * 64u + sub_ * 32u + f_c * 16u);
            }} else {{
                u64 bo_ = w_row_off + (u64)kb_ * 34u;
                do_ = bo_; qo_ = bo_ + (u64)(2u + f_c * 16u);
            }}
            w_d[{buf_s}][{b}] = {_ld16("do_")};
            w_q[{buf_s}][{b}] = {_ld128("qo_")};
        }} else {{ w_d[{buf_s}][{b}] = 0u; w_q[{buf_s}][{b}] = (u32x4){{0,0,0,0}}; }}""")
            elif tname in ("q4_k", "q5_k") and g_idx == 0:
                sb_sz_soa = 2304 if tname == "q4_k" else 2816
                sb_sz_aos = 144 if tname == "q4_k" else 176
                hdr_off_soa = 2048 if tname == "q4_k" else 2560
                q_off_aos = 16 if tname == "q4_k" else 48
                lines.append(f"""        if (row_live) {{
            u64 sbo_ = w_row_off + (u64)(sb_e_) * (is_soa_a ? {sb_sz_soa}u : {sb_sz_aos}u);
            w_rhdr = {_ld128(f"sbo_ + (u64)(is_soa_a ? ({hdr_off_soa}u + (row_cl & 15u) * 16u) : 0u)")};""")
                if tname == "q5_k":
                    lines.append(f"            w_rhm = {_ld128('sbo_ + (u64)((is_soa_a ? (2048u + (row_cl & 15u) * 32u) : 16u) + f_c * 16u)')};")
                for g in range(4):
                    lines.append(f"            w_rc[{g}] = {_ld128(f'sbo_ + (u64)((is_soa_a ? ((row_cl & 15u) * 128u) : {q_off_aos}u) + {g * 32}u + f_c * 16u)')};")
                lines.append("        }")
            elif tname == "q6_k" and g_idx == 0:
                lines.append(f"""        if (row_live) {{
            u64 sbo_ = w_row_off + (u64)(sb_e_) * (is_soa_a ? 3360u : 210u);
            w_rd  = {_ld16("sbo_ + (u64)(is_soa_a ? (3328u + (row_cl & 15u) * 2u) : 208u)")};
            w_rsc = {_ld128("sbo_ + (u64)(is_soa_a ? (3072u + (row_cl & 15u) * 16u) : 192u)")};
            w_rqh[0] = {_ld128("sbo_ + (u64)((is_soa_a ? (2048u + (row_cl & 15u) * 64u) : 128u) + f_c * 16u)")};
            w_rqh[1] = {_ld128("sbo_ + (u64)((is_soa_a ? (2048u + (row_cl & 15u) * 64u) : 128u) + 32u + f_c * 16u)")};
            w_rql[0] = {_ld128("sbo_ + (u64)((is_soa_a ? ((row_cl & 15u) * 128u) : 0u) + f_c * 16u)")};
            w_rql[1] = {_ld128("sbo_ + (u64)((is_soa_a ? ((row_cl & 15u) * 128u) : 0u) + 32u + f_c * 16u)")};
            w_rql[2] = {_ld128("sbo_ + (u64)((is_soa_a ? ((row_cl & 15u) * 128u) : 0u) + 64u + f_c * 16u)")};
            w_rql[3] = {_ld128("sbo_ + (u64)((is_soa_a ? ((row_cl & 15u) * 128u) : 0u) + 96u + f_c * 16u)")};
        }}""")
            elif tname == "iq4_xs" and g_idx == 0:
                lines.append(f"""        if (row_live) {{
            u64 sbo_ = w_row_off + (u64)(sb_e_) * 136u;
            w_rhdr = {_ld64("sbo_")};""")
                for b in range(8):
                    lines.append(f"            w_rc[{b}] = {_ld64(f'sbo_ + 8u + {b * 16}u + f_c * 8u')};")
                lines.append("        }")
            lines.append(_fetch_b())
            return "\n".join(lines)

        def _commit(g_idx=None):
            lines = []
            if is_sb and g_idx == 0:
                if tname == "q4_k":
                    lines.append("        w_hdr = w_rhdr; w_c[0] = w_rc[0]; w_c[1] = w_rc[1]; w_c[2] = w_rc[2]; w_c[3] = w_rc[3];")
                elif tname == "q5_k":
                    lines.append("        w_hdr = w_rhdr; w_hm = w_rhm; w_c[0] = w_rc[0]; w_c[1] = w_rc[1]; w_c[2] = w_rc[2]; w_c[3] = w_rc[3];")
                elif tname == "q6_k":
                    lines.append("        w_d = w_rd; w_sc = w_rsc; w_qh[0] = w_rqh[0]; w_qh[1] = w_rqh[1]; w_ql[0] = w_rql[0]; w_ql[1] = w_rql[1]; w_ql[2] = w_rql[2]; w_ql[3] = w_rql[3];")
                else:  # iq4_xs
                    lines.append("        w_hdr = w_rhdr;")
                    for b in range(8):
                        lines.append(f"        w_c[{b}] = w_rc[{b}];")
            if tname in ("q4_k", "q5_k"):
                lines.append(f"        w_own_sc = moe_pair_q45k_sb_(w_hdr, {g_idx * 2}u + f_c, is_soa_a, row_live);")
            elif tname == "iq4_xs":
                lines.append(f"""        if (row_live) {{
            u32 ib_ = {g_idx * 2}u + f_c;
            i32 ls_ = (i32)(((w_hdr[1] >> (4u * ib_)) & 15u) | (((w_hdr[0] >> (16u + 2u * ib_)) & 3u) << 4)) - 32;
            f16 dh_ = (f16)(fp16_to_f32((u16)w_hdr[0]) * (float)ls_);
            union {{ f16 f; u16 u; }} hh_; hh_.f = dh_;
            w_own_d = hh_.u;
        }} else {{ w_own_d = 0u; }}""")
            lines.append(f"""        #pragma unroll
        for (u32 i = 0u; i < {b_chunks}u; ++i) s_act[a_slot[i]] = a_data[i];""")
            return "\n".join(lines)

        def _compute(buf_s, g_idx=None):
            lines = []
            if tname in ("q4_k", "q5_k"):
                lines.append("        u32 peer_sc = moe_pair_swap_(w_own_sc);")
            elif tname == "iq4_xs":
                lines.append("        u32 peer_d = moe_pair_swap_(w_own_d);")
            for kb in range(2):
                lines.append("        {")
                lines.append("            f16x16 a_lo, a_hi;")
                if tname == "q8_0":
                    lines.append(f"""            union {{ u16 u; f16 f; }} hd_; hd_.u = (u16)w_d[{buf_s}][{kb}];
            f16x2 d2_ = {{hd_.f, hd_.f}};
            a_lo = moe_pair_pack_q8_(w_q[{buf_s}][{kb}], d2_);""")
                elif tname == "q4_k":
                    sh = kb * 4
                    lines.append(f"""            union {{ u32 u; f16x2 h; }} sb_; sb_.u = (f_c == {kb}u) ? w_own_sc : peer_sc;
            f16x2 d2_ = {{sb_.h[0], sb_.h[0]}}, m2_ = {{sb_.h[1], sb_.h[1]}};
            u32x4 nib_ = {{(w_c[{g_idx}][0] >> {sh}u) & 0x0f0f0f0fu, (w_c[{g_idx}][1] >> {sh}u) & 0x0f0f0f0fu,
                           (w_c[{g_idx}][2] >> {sh}u) & 0x0f0f0f0fu, (w_c[{g_idx}][3] >> {sh}u) & 0x0f0f0f0fu}};
            a_lo = moe_pair_pack_u8_fma_(nib_, d2_, m2_);""")
                elif tname == "q5_k":
                    sh = kb * 4
                    bit = g_idx * 2 + kb
                    lines.append(f"""            union {{ u32 u; f16x2 h; }} sb_; sb_.u = (f_c == {kb}u) ? w_own_sc : peer_sc;
            f16x2 d2_ = {{sb_.h[0], sb_.h[0]}}, m2_ = {{sb_.h[1], sb_.h[1]}};
            u32x4 nib_ = {{((w_c[{g_idx}][0] >> {sh}u) & 0x0f0f0f0fu) | (((w_hm[0] >> {bit}u) & 0x01010101u) << 4),
                           ((w_c[{g_idx}][1] >> {sh}u) & 0x0f0f0f0fu) | (((w_hm[1] >> {bit}u) & 0x01010101u) << 4),
                           ((w_c[{g_idx}][2] >> {sh}u) & 0x0f0f0f0fu) | (((w_hm[2] >> {bit}u) & 0x01010101u) << 4),
                           ((w_c[{g_idx}][3] >> {sh}u) & 0x0f0f0f0fu) | (((w_hm[3] >> {bit}u) & 0x01010101u) << 4)}};
            a_lo = moe_pair_pack_u8_fma_(nib_, d2_, m2_);""")
                elif tname == "q6_k":
                    ib = g_idx * 2 + kb
                    ql_i = (g_idx // 2) * 2 + kb
                    qh_i = g_idx // 2
                    ql_sh = 4 if (g_idx & 1) else 0
                    qh_sh = (g_idx & 1) * 4 + kb * 2
                    sc_sh = (ib & 1) * 2
                    lines.append(f"""            i8 sc_ = (i8)(w_sc[{ib >> 1}u] >> (({sc_sh}u + f_c) * 8u));
            f16 dh_ = row_live ? (f16)(fp16_to_f32(w_d) * (float)sc_) : (f16)0.0f;
            f16x2 d2_ = {{dh_, dh_}}, o2_ = {{(f16)-1056.0f, (f16)-1056.0f}};
            u32x4 nib_ = {{((w_ql[{ql_i}][0] >> {ql_sh}u) & 0x0f0f0f0fu) | (((w_qh[{qh_i}][0] >> {qh_sh}u) & 0x03030303u) << 4),
                           ((w_ql[{ql_i}][1] >> {ql_sh}u) & 0x0f0f0f0fu) | (((w_qh[{qh_i}][1] >> {qh_sh}u) & 0x03030303u) << 4),
                           ((w_ql[{ql_i}][2] >> {ql_sh}u) & 0x0f0f0f0fu) | (((w_qh[{qh_i}][2] >> {qh_sh}u) & 0x03030303u) << 4),
                           ((w_ql[{ql_i}][3] >> {ql_sh}u) & 0x0f0f0f0fu) | (((w_qh[{qh_i}][3] >> {qh_sh}u) & 0x03030303u) << 4)}};
            a_lo = moe_pair_pack_u8_sub_(nib_, d2_, o2_);""")
                else:  # iq4_xs: peer_q swap
                    ib = g_idx * 2 + kb
                    lines.append(f"""            union {{ u16 u; f16 f; }} hd_; hd_.u = (u16)((f_c == {kb}u) ? w_own_d : peer_d);
            f16x2 d2_ = {{hd_.f, hd_.f}}, o2_ = {{(f16)-1152.0f, (f16)-1152.0f}};
            u32x2 oq_ = w_c[{ib}], pq_ = {{moe_pair_swap_(oq_[0]), moe_pair_swap_(oq_[1])}};
            u32 sh_ = f_c * 4u;
            u32 q0_ = (f_c == 0u) ? oq_[0] : pq_[0], q1_ = (f_c == 0u) ? oq_[1] : pq_[1];
            u32 q2_ = (f_c == 0u) ? pq_[0] : oq_[0], q3_ = (f_c == 0u) ? pq_[1] : oq_[1];
            u32x4 nib_ = {{moe_iq4nl_u8x4_((q0_ >> sh_) & 0x0f0f0f0fu),
                           moe_iq4nl_u8x4_((q1_ >> sh_) & 0x0f0f0f0fu),
                           moe_iq4nl_u8x4_((q2_ >> sh_) & 0x0f0f0f0fu),
                           moe_iq4nl_u8x4_((q3_ >> sh_) & 0x0f0f0f0fu)}};
            a_lo = moe_pair_pack_u8_sub_(nib_, d2_, o2_);""")
                lines.append(f"""            a_hi = moe_pair_swap_h_(a_lo);""")
                for j in range(ntiles_n):
                    lines.append(f"""            __asm__ volatile("" ::: "memory");
            if ({j}u < live_tt) {{
                const __attribute__((address_space(3))) u32x4 * frag = s_act + ({kb * 4}u * {act_stride}u) + {j * 16}u + sub_lane;
                union {{ u32x4 u[2]; f16x16 h; }} b0, b1;
                b0.u[0] = frag[0u]; b0.u[1] = frag[{act_stride}u];
                b1.u[0] = frag[2u * {act_stride}u]; b1.u[1] = frag[3u * {act_stride}u];
                __builtin_amdgcn_s_setprio(1);
                acc_{j} = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a_lo, b0.h, acc_{j});
                acc_{j} = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a_hi, b1.h, acc_{j});
                __builtin_amdgcn_s_setprio(0);{' __builtin_amdgcn_sched_barrier(0);' if bn == 64 else ''}
            }}""")
                lines.append("        }")
            return "\n".join(lines)

        if is_sb:
            kloop = f"""    const u32 nsb = uni_u32_(k >> 8);
    if (nsb > 0u) {{
        {{
            const u32 sb_e_ = 0u, st_act_ = 0u;
{_fetch("0u", "0u", g_idx=0)}
        }}
        for (u32 sb = 0u; sb < nsb; ++sb) {{"""
            for g in range(4):
                nxt = (
                    f"            const u32 sb_e_ = sb, st_act_ = sb * 4u + {g + 1}u;\n" + _fetch("0u", "0u", g_idx=g + 1)
                    if g < 3 else
                    f"            if (sb + 1u < nsb) {{\n                const u32 sb_e_ = sb + 1u, st_act_ = (sb + 1u) * 4u;\n" + _fetch("0u", "0u", g_idx=0) + "\n            }"
                )
                kloop += f"""
            {{
{_commit(g_idx=g)}
                BARRIER();
{nxt}
                __builtin_amdgcn_sched_barrier(0);
{_compute("0u", g_idx=g)}
                BARRIER();
            }}"""
            kloop += "\n        }\n    }"
        else:
            kloop = f"""    const u32 nk = uni_u32_(k >> 5);
    if (nk > 0u) {{
        {{
            const u32 st_act_ = 0u;
{_fetch("0u", "0u")}
        }}
        for (u32 kb0 = 0u; kb0 < nk; kb0 += 4u) {{
{_commit()}
            BARRIER();
            if (kb0 + 2u < nk) {{
                const u32 st_act_ = (kb0 + 2u) >> 1;
{_fetch("1u", "kb0 + 2u")}
            }}
            __builtin_amdgcn_sched_barrier(0);
{_compute("0u")}
            BARRIER();
            if (kb0 + 2u < nk) {{
{_commit()}
                BARRIER();
                if (kb0 + 4u < nk) {{
                    const u32 st_act_ = (kb0 + 4u) >> 1;
{_fetch("0u", "kb0 + 4u")}
                }}
                __builtin_amdgcn_sched_barrier(0);
{_compute("1u")}
                BARRIER();
            }}
        }}
    }}"""

        a_data_init = ", ".join("{0,0,0,0}" for _ in range(b_chunks))
        acc_decls = "\n".join(f"    f32x8 acc_{j} = (f32x8){{0,0,0,0,0,0,0,0}};" for j in range(ntiles_n))
        epi_probs_j = []
        for j in range(ntiles_n):
            nxt_store = ""
            nxt_bar = ""
            if j + 1 < ntiles_n:
                nxt_store = f"""
                    if ({j + 1}u < live_tt) {{
                        __attribute__((address_space(3))) float * lds_nxt = lds_c0 + {((j + 1) & 1) * 2080}u;
                        #pragma unroll
                        for (u32 i = 0u; i < 8u; ++i) {{
                            lds_nxt[sub_lane * 130u + wid * 16u + 2u * i + half_id] = acc_{j + 1}[i] * sa_v[i] + bd_v[i];
                        }}
                    }}"""
                nxt_bar = f"\n                    if ({j + 1}u < live_tt) BARRIER();"
            epi_probs_j.append(f"""                if ({j}u < live_tt) {{
                    __attribute__((address_space(3))) float * lds_cur = lds_c0 + {(j & 1) * 2080}u;{nxt_store}
                    {'#pragma clang loop unroll(disable)' if bn == 64 else '#pragma unroll'}
                    for (u32 u_ = 0u; u_ < 8u; ++u_) {{
                        u32 idx_ = u_ * 256u + tid;
                        u32 tl_ = idx_ >> 7, rl_ = idx_ & 127u;
                        u32 tok_ = {j * 16}u + tl_;
                        u32 row_ = m0 + rl_;
                        if (tok_ < m && row_ < n) {{
                            float pr_ = lds_pr[tok_];
                            float val_ = lds_cur[tl_ * 130u + rl_] * pr_;
                            u32 tk_ = lds_tk[tok_];
                            __builtin_amdgcn_global_atomic_fadd_f32((moe_f32p_t)(c + (u64)row_ * c_nb0 + (u64)tk_ * c_nb1), val_);
                        }}
                    }}{nxt_bar}
                }}""")
        epi_probs_body = "\n".join(epi_probs_j)
        epi_else_j = []
        for j in range(ntiles_n):
            epi_else_j.append(f"""            if ({j}u < live_tt) {{
                u32 tok_ = {j * 16}u + sub_lane;
                if (tok_ < m) {{
                    u64 poff_ = out_sorted_f16 ? 0u : ((u64)lds_sl[tok_] * p_nb1 + (u64)lds_tk[tok_] * p_nb2);
                    #pragma unroll
                    for (u32 i = 0u; i < 8u; ++i) {{
                        u32 r_ = m0 + wid * 16u + 2u * i + half_id;
                        if (r_ < n) {{
                            float val_ = moe_act_eval_(acc_{j}[i] * sa_v[i] + bd_v[i], act_op);
                            if (out_sorted_f16) cf16[(u64)(t_start + tok_) * n + r_] = (f16)val_;
                            else *(moe_f32p_t)(c + (u64)r_ * c_nb0 + poff_) = val_;
                        }}
                    }}
                }}
            }}""")
        epi_else_body = "\n".join(epi_else_j)
        body = f"""
    __attribute__((address_space(3), aligned(16))) static u8 lds[17664];
    __attribute__((address_space(3))) u32x4 * s_act = (__attribute__((address_space(3))) u32x4 *)lds;
    const u32 wg      = uni_u32_(WG_X());
    const u32 m_tile  = uni_u32_(wg % m_tiles);
    const u32 t_idx   = uni_u32_(wg / m_tiles);
    const u32 n_tiles = uni_u32_(probs ? meta[0] : meta[3]);
    if (t_idx >= n_tiles) return;
    const u32 exp_id  = uni_u32_(tile_desc[t_idx * 3u + 0u]);
    const u32 t_start = uni_u32_(tile_desc[t_idx * 3u + 1u]);
    const u32 m       = uni_u32_(tile_desc[t_idx * 3u + 2u]);
    const u32 tid     = LID_X();
    const u32 m0      = uni_u32_(m_tile * 128u);
    if (n == 0u) return;
    if (!probs && exp_id == 0xffffffffu) {{
        const bool out_sorted_f16 = (uni_u32_(flags & 64u) != 0u);
        __attribute__((address_space(1))) f16 * cf16 = (__attribute__((address_space(1))) f16 *)c;
        for (u32 tok = tid >> 4; tok < m; tok += 16u) {{
            if (out_sorted_f16) {{
                for (u32 r = (tid & 15u); r < 128u; r += 16u) {{
                    u32 row = m0 + r;
                    if (row < n) cf16[(u64)(t_start + tok) * n + row] = (f16)0.0f;
                }}
            }} else {{
                u32 pair = sorted_pairs[t_start + tok];
                u64 poff = (u64)(pair & 0xffffu) * p_nb1 + (u64)(pair >> 16) * p_nb2;
                for (u32 r = (tid & 15u); r < 128u; r += 16u) {{
                    u32 row = m0 + r;
                    if (row < n) *(moe_f32p_t)(c + (u64)row * c_nb0 + poff) = 0.0f;
                }}
            }}
        }}
        return;
    }}
    const u32 wid      = uni_u32_(tid >> 5);
    const u32 lane     = tid & 31u;
    const u32 sub_lane = lane & 15u;
    const u32 half_id  = lane >> 4;
    const u32 f_c      = half_id ^ (sub_lane & 1u);
    const u32 live_tt  = uni_u32_(((m + 15u) >> 4) < {ntiles_n}u ? ((m + 15u) >> 4) : {ntiles_n}u);
    const bool is_soa_a     = {'(uni_u32_(flags & 16u) != 0u)' if has_soa else 'false'};
    const bool b_panel64    = (uni_u32_(flags & 128u) != 0u);
    const bool b_sorted_f16 = b_panel64 || (uni_u32_(flags & 32u) != 0u);
    const u32 row_i         = m0 + wid * 16u + sub_lane;
    const bool row_live     = (row_i < n);
    const u32 row_cl        = row_live ? row_i : (n - 1u);
    moe_cptr_t a_tile       = as + (u64)exp_id * a_nb2;
    const u64 w_row_off     = is_soa_a ? ((u64)(row_cl >> 4) * (a_nb1 * 16u)) : ((u64)row_cl * a_nb1);
    const u64 b_step        = b_panel64 ? ((u64)m * 128u) : 128u;
    moe_cptr_t b_src[{b_chunks}];
    u32 a_slot[{b_chunks}];
    #pragma unroll
    for (u32 i = 0u; i < {b_chunks}u; ++i) {{
        u32 ch_ = tid + i * 256u;
        u32 t_ = ch_ >> 3, sub_ = ch_ & 7u;
        bool ok_ = (t_ < m);
        moe_cptr_t bp_ = (moe_cptr_t)0;
        if (ok_) {{
            if (b_panel64) {{
                bp_ = b + (u64)t_start * ((u64)k * 2u) + (u64)t_ * 128u + (u64)sub_ * 16u;
            }} else if (b_sorted_f16) {{
                bp_ = b + (u64)(t_start + t_) * ((u64)k * 2u) + (u64)sub_ * 16u;
            }} else {{
                u32 pair_ = sorted_pairs[t_start + t_];
                u32 sl_ = pair_ & 0xffffu, tk_ = pair_ >> 16;
                u32 bsl_ = (b_ne1 == 1u) ? 0u : ((sl_ < b_ne1) ? sl_ : (sl_ % b_ne1));
                bp_ = b + (u64)bsl_ * b_nb1 + (u64)tk_ * b_nb2 + (u64)sub_ * 32u;
            }}
        }}
        b_src[i] = bp_;
        a_slot[i] = sub_ * {act_stride}u + t_;
    }}
    u32x4 a_data[{b_chunks}] = {{{a_data_init}}};
{w_decls}
{acc_decls}
{kloop}
    {{
        __attribute__((address_space(3))) u32 * lds_tk   = (__attribute__((address_space(3))) u32 *)lds;
        __attribute__((address_space(3))) float * lds_pr = (__attribute__((address_space(3))) float *)(lds_tk + 128);
        __attribute__((address_space(3))) u32 * lds_sl   = (__attribute__((address_space(3))) u32 *)(lds_tk + 128);
        __attribute__((address_space(3))) float * lds_c0 = lds_pr + 128;
        const bool out_sorted_f16 = (uni_u32_(flags & 64u) != 0u);
        if (probs || !out_sorted_f16) {{
            if (tid < m) {{
                u32 pair_ = sorted_pairs[t_start + tid];
                u32 sl_ = pair_ & 0xffffu, tk_ = pair_ >> 16;
                lds_tk[tid] = tk_;
                if (probs) lds_pr[tid] = *(moe_cf32p_t)(probs + (u64)sl_ * p_nb1 + (u64)tk_ * p_nb2);
                else lds_sl[tid] = sl_;
            }}
        }}
        float sa_v[8], bd_v[8];
        #pragma unroll
        for (u32 i = 0u; i < 8u; ++i) {{
            u32 r_ = m0 + wid * 16u + 2u * i + half_id;
            sa_v[i] = (scale_as && sa_mode != 0u && r_ < n) ? moe_load_sa_(scale_as, sa_mode, exp_id, r_, sa_nb0, sa_nb1) : 1.0f;
            bd_v[i] = (bd && r_ < n) ? *(moe_cf32p_t)(bd + (u64)exp_id * bd_nb1 + (u64)r_ * 4u) : 0.0f;
        }}
        if (probs) {{
            if (live_tt > 0u) {{
                #pragma unroll
                for (u32 i = 0u; i < 8u; ++i) {{
                    lds_c0[sub_lane * 130u + wid * 16u + 2u * i + half_id] = acc_0[i] * sa_v[i] + bd_v[i];
                }}
                BARRIER();
{epi_probs_body}
            }}
        }} else {{
            const u32 act_op = uni_u32_((flags >> 8) & 7u);
            __attribute__((address_space(1))) f16 * cf16 = (__attribute__((address_space(1))) f16 *)c;
            if (!out_sorted_f16) BARRIER();
{epi_else_body}
        }}
    }}
"""
        return emit_kernel(kname, wmma_dn_params, body, occ_256 if bn == 64 else occ_256_w8)

    for bn_d in (128, 64):
        for tname in ("q8_0", "q4_k", "q5_k", "q6_k", "iq4_xs"):
            out.append(_emit_moe_wmma_down_regw(tname, bn_d))

    # --- Gufo-style RegW MXFP4 MoE Down+WSUM (MIT): zero lds_a, BK=64 (2x fewer barriers),
    #     2x global_load_b128 + 1x global_load_u16 (Panel4 SOA), half-wave v_permlanex16(0,v,fi=true),
    #     fa ping-pong with sched_barrier(0), BM=256 (32 rows/wave), 100% bit-exact ---
    out.append("""
static inline u32 moe_regw_swap_halves_(u32 v) {
    return (u32)__builtin_amdgcn_permlanex16(0, (int)v, 0x76543210u, 0xfedcba98u, true, false);
}
static inline f16x16 moe_regw_swap_f16x16_(f16x16 v) {
    union { f16x16 h; u32 u[8]; } s, d;
    s.h = v;
    #pragma unroll
    for (u32 i = 0u; i < 8u; ++i) d.u[i] = moe_regw_swap_halves_(s.u[i]);
    return d.h;
}
static inline f16x16 moe_regw_dec_fp4_pure_(u32x4 q, u32 hi_part) {
    union { u32 u[8]; f16x16 f; } r;
    u32 sh = hi_part ? 4u : 0u;
    #pragma unroll
    for (u32 i = 0u; i < 4u; ++i) {
        u32 wi = q[i];
        u32 mag = __builtin_amdgcn_perm(0x4a484644u, 0x42403c00u, (wi >> sh) & 0x07070707u);
        u32 sgn = (hi_part ? wi : (wi << 4)) & (mag + 0x7f7f7f7fu);
        u32 m   = mag | (sgn & 0x80808080u);
        r.u[2u * i]      = __builtin_amdgcn_perm(0u, m, 0x010c000cu);
        r.u[2u * i + 1u] = __builtin_amdgcn_perm(0u, m, 0x030c020cu);
    }
    return r.f;
}
static inline f16x16 moe_regw_dec_fp4_fold_(u32x4 q, u32 e8_, u32 hi_part, int fb_row) {
    int d = (int)e8_ - fb_row;
    __asm__("v_med3_i32 %0, %1, -14, 12" : "=v"(d) : "v"(d));
    const u32 d4 = (u32)(d * 4);
    const u32 t0 = 0x42403c00u + d4 * 0x01010100u;
    const u32 t1 = 0x4a484644u + d4 * 0x01010101u;
    const u32 sh = hi_part ? 4u : 0u;
    union { u32 u[8]; f16x16 f; } r;
    #pragma unroll
    for (u32 i = 0u; i < 4u; ++i) {
        const u32 w = q[i];
        const u32 mag = __builtin_amdgcn_perm(t1, t0, (w >> sh) & 0x07070707u);
        u32 sgn = hi_part ? w : (w << 4);
        sgn &= (mag + 0x7f7f7f7fu);
        const u32 m = mag | (sgn & 0x80808080u);
        r.u[2u * i]      = __builtin_amdgcn_perm(0u, m, 0x010c000cu);
        r.u[2u * i + 1u] = __builtin_amdgcn_perm(0u, m, 0x030c020cu);
    }
    return r.f;
}
static inline f16x16 moe_regw_dec_fp4_half_(u32x4 q, u32 e8_, u32 hi_part) {
    if (__builtin_expect(e8_ >= 114u && e8_ <= 140u, 1)) {
        union { u16 u; f16 f; } hd; hd.u = (u16)((e8_ - 113u) << 10);
        f16x2 dv = {hd.f, hd.f};
        u32x2 a0 = hi_part ? w13c_fp4_hi_f16x4_(q[0], dv) : w13c_fp4_lo_f16x4_(q[0], dv);
        u32x2 a1 = hi_part ? w13c_fp4_hi_f16x4_(q[1], dv) : w13c_fp4_lo_f16x4_(q[1], dv);
        u32x2 a2 = hi_part ? w13c_fp4_hi_f16x4_(q[2], dv) : w13c_fp4_lo_f16x4_(q[2], dv);
        u32x2 a3 = hi_part ? w13c_fp4_hi_f16x4_(q[3], dv) : w13c_fp4_lo_f16x4_(q[3], dv);
        union { u32 u[8]; f16x16 f; } r;
        r.u[0] = a0[0]; r.u[1] = a0[1]; r.u[2] = a1[0]; r.u[3] = a1[1];
        r.u[4] = a2[0]; r.u[5] = a2[1]; r.u[6] = a3[0]; r.u[7] = a3[1];
        return r.f;
    }
    union { u32 u; float f; } su;
    su.u = (e8_ < 2u) ? (0x00200000u << e8_) : ((e8_ - 1u) << 23);
    float s = su.f;
    f16x16 raw = moe_regw_dec_fp4_pure_(q, hi_part);
    union { f16x16 h; u32 u[8]; } rr;
    rr.h = raw;
    #pragma unroll
    for (u32 i = 0u; i < 8u; ++i) {
        union { u32 u; f16x2 f; } p; p.u = rr.u[i];
        float v0 = __builtin_fminf(__builtin_fmaxf((float)p.f[0] * s, -65504.0f), 65504.0f);
        float v1 = __builtin_fminf(__builtin_fmaxf((float)p.f[1] * s, -65504.0f), 65504.0f);
        rr.u[i] = pack_f16x2_(v0, v1);
    }
    return rr.h;
}
static inline f16x16 moe_regw_dec_fp4_half_fast_(u32x4 q, u32 e8_, u32 hi_part) {
    if (__builtin_expect(e8_ <= 140u, 1)) {
        const bool is_sub = (e8_ < 114u);
        const u32 e_base = e8_ - (is_sub ? 99u : 113u);
        const u32 e_adj  = (e8_ < 100u) ? 0u : (e_base << 10);
        union { u16 u; f16 f; } hd; hd.u = (u16)e_adj;
        f16x2 dv = {hd.f, hd.f};
        u32x2 a0 = hi_part ? w13c_fp4_hi_f16x4_(q[0], dv) : w13c_fp4_lo_f16x4_(q[0], dv);
        u32x2 a1 = hi_part ? w13c_fp4_hi_f16x4_(q[1], dv) : w13c_fp4_lo_f16x4_(q[1], dv);
        u32x2 a2 = hi_part ? w13c_fp4_hi_f16x4_(q[2], dv) : w13c_fp4_lo_f16x4_(q[2], dv);
        u32x2 a3 = hi_part ? w13c_fp4_hi_f16x4_(q[3], dv) : w13c_fp4_lo_f16x4_(q[3], dv);
        union { u32 u[8]; f16x16 f; } r;
        r.u[0] = a0[0]; r.u[1] = a0[1]; r.u[2] = a1[0]; r.u[3] = a1[1];
        r.u[4] = a2[0]; r.u[5] = a2[1]; r.u[6] = a3[0]; r.u[7] = a3[1];
        if (__builtin_expect(__builtin_amdgcn_ballot_w32(is_sub) != 0u, 0)) {
            if (is_sub) {
                union { u16 u; f16 f; } h2; h2.u = 0x0400u;
                f16x2 d2 = {h2.f, h2.f};
                #pragma unroll
                for (u32 i = 0u; i < 8u; ++i) {
                    union { u32 u; f16x2 f; } p; p.u = r.u[i];
                    p.f = p.f * d2;
                    r.u[i] = p.u;
                }
            }
        }
        return r.f;
    }
    union { u32 u; float f; } su;
    su.u = (e8_ - 1u) << 23;
    float s = su.f;
    f16x16 raw = moe_regw_dec_fp4_pure_(q, hi_part);
    union { f16x16 h; u32 u[8]; } rr;
    rr.h = raw;
    #pragma unroll
    for (u32 i = 0u; i < 8u; ++i) {
        union { u32 u; f16x2 f; } p; p.u = rr.u[i];
        float v0 = __builtin_fminf(__builtin_fmaxf((float)p.f[0] * s, -65504.0f), 65504.0f);
        float v1 = __builtin_fminf(__builtin_fmaxf((float)p.f[1] * s, -65504.0f), 65504.0f);
        rr.u[i] = pack_f16x2_(v0, v1);
    }
    return rr.h;
}
struct MoeRegWFp4Blk_ { u32x4 q0, q1; u32 e01; };
""")
    def _emit_moe_regw_mxfp4_dn(bn, nt_w=False):
        ft = bn // 16
        b_chunks = (bn * 8) // 256
        lds_buf_sz = bn * 8
        kname = f"k_moe_regw_{bn}_mall_mxfp4" if nt_w else f"k_moe_regw_{bn}_down_wsum_mxfp4"
        ld_u16_w = (lambda p: f"__builtin_nontemporal_load((const __attribute__((address_space(1))) u16_u *)({p}))") if nt_w else (lambda p: f"*(const __attribute__((address_space(1))) u16_u *)({p})")
        ld_u32x4_w = (lambda p: f"__builtin_nontemporal_load((const __attribute__((address_space(1))) u32x4_u *)({p}))") if nt_w else (lambda p: f"*(const __attribute__((address_space(1))) u32x4_u *)({p})")
        b_body = f"""
    __attribute__((address_space(3), aligned(16))) static u32x4 lds_b[2][{lds_buf_sz}];
    const u32 wg     = uni_u32_(WG_X());
    const u32 h_mall = (uni_u32_(flags & 128u) != 0u);
    const u32 t_off  = h_mall ? uni_u32_(flags >> 12) : 0u;
    const u32 m_tile = uni_u32_(wg % m_tiles);
    const u32 t_idx  = t_off + uni_u32_(wg / m_tiles);
    const u32 n_tiles = uni_u32_(probs ? meta[0] : meta[3]);
    if (t_idx >= n_tiles) return;
    const u32 exp_id     = uni_u32_(tile_desc[t_idx * 3u + 0u]);
    const u32 t_start    = uni_u32_(tile_desc[t_idx * 3u + 1u]);
    const u32 m          = uni_u32_(tile_desc[t_idx * 3u + 2u]);
    const u32 h_row_base = h_mall ? uni_u32_((t_idx - t_off) * {bn}u) : t_start;
    const u32 tid        = LID_X();
    const u32 m0         = uni_u32_(m_tile * 256u);
    if (!probs && exp_id == 0xffffffffu) {{
        const bool out_sorted_f16 = (uni_u32_(flags & 64u) != 0u);
        __attribute__((address_space(1))) f16 * cf16 = (__attribute__((address_space(1))) f16 *)c;
        for (u32 tok = tid >> 4; tok < m; tok += 16u) {{
            if (out_sorted_f16) {{
                for (u32 r = (tid & 15u); r < 256u; r += 16u) {{
                    u32 row = m0 + r;
                    if (row < n) cf16[(u64)(h_row_base + tok) * n + row] = (f16)0.0f;
                }}
            }} else {{
                u32 pair = sorted_pairs[t_start + tok];
                u64 poff = (u64)(pair & 0xffffu) * p_nb1 + (u64)(pair >> 16) * p_nb2;
                for (u32 r = (tid & 15u); r < 256u; r += 16u) {{
                    u32 row = m0 + r;
                    if (row < n) *(moe_f32p_t)(c + (u64)row * c_nb0 + poff) = 0.0f;
                }}
            }}
        }}
        return;
    }}
    const u32 lane = tid & 31u;
    const u32 sub  = lane & 15u;
    const u32 half = lane >> 4;
    const u32 ch   = m0 + tid;
    const u32 ch_ld = (ch < n) ? ch : (n - 1u);
    const bool is_soa_a = (uni_u32_(flags & 16u) != 0u);
    const bool b_sorted_f16 = (uni_u32_(flags & 32u) != 0u);
    const u32 stages = uni_u32_(k >> 6);
    moe_cptr_t a_base = (moe_cptr_t)((u64)as + (u64)exp_id * a_nb2);
    const u32 a_rt_stride_u = (u32)(a_nb1 * 4u);
    const u32 w_off_soa = (ch_ld >> 2) * a_rt_stride_u + (ch_ld & 3u) * 32u;
    const u32 e_off_soa = (ch_ld >> 2) * a_rt_stride_u + 128u + (ch_ld & 3u) * 2u;
    const u32 w_off_aos = ch_ld * (u32)a_nb1;

    // Stage BN x 64 f16 activations (BK=64 -> 2x fewer barriers than BK=32!)
    moe_cptr_t bp[{b_chunks}];
    u32 b_slot[{b_chunks}];
    bool b_ok[{b_chunks}];
    #pragma unroll
    for (u32 p = 0u; p < {b_chunks}u; ++p) {{
        u32 unit = tid + p * 256u;
        u32 tok  = unit >> 3;
        u32 cc   = unit & 7u;
        b_ok[p]   = (tok < m);
        b_slot[p] = (tok << 3) + (cc ^ (tok & 7u));
        if (b_ok[p]) {{
            if (b_sorted_f16) {{
                bp[p] = b + (u64)(h_row_base + tok) * ((u64)k * 2u) + (u64)cc * 16u;
            }} else {{
                u32 pair = sorted_pairs[t_start + tok];
                u32 sl = pair & 0xffffu, tk = pair >> 16;
                u32 b_sl = (b_ne1 == 1u) ? 0u : ((sl < b_ne1) ? sl : (sl % b_ne1));
                bp[p] = b + (u64)b_sl * b_nb1 + (u64)tk * b_nb2 + (u64)cc * 32u;
            }}
        }} else {{
            bp[p] = (moe_cptr_t)0;
        }}
    }}
    u32x4 bv[{b_chunks}];
    #define MRW_LOAD_B_F16_(STG_) do {{ \\
        u32 sc_ = ((STG_) < stages) ? (STG_) : (stages - 1u); \\
        _Pragma("unroll") \\
        for (u32 p = 0u; p < {b_chunks}u; ++p) {{ \\
            bv[p] = b_ok[p] ? *(const __attribute__((address_space(1))) u32x4_u *)(bp[p] + (u64)sc_ * 128u) : (u32x4){{0,0,0,0}}; \\
        }} \\
    }} while (0)
    #define MRW_LOAD_B_F32_(STG_) do {{ \\
        u32 sc_ = ((STG_) < stages) ? (STG_) : (stages - 1u); \\
        _Pragma("unroll") \\
        for (u32 p = 0u; p < {b_chunks}u; ++p) {{ \\
            if (b_ok[p]) {{ \\
                const __attribute__((address_space(1))) f32x4 * fp_ = (const __attribute__((address_space(1))) f32x4 *)(bp[p] + (u64)sc_ * 256u); \\
                f32x4 v0_ = fp_[0], v1_ = fp_[1]; \\
                bv[p] = (u32x4){{pack_f16x2_(v0_[0], v0_[1]), pack_f16x2_(v0_[2], v0_[3]), pack_f16x2_(v1_[0], v1_[1]), pack_f16x2_(v1_[2], v1_[3])}}; \\
            }} else {{ bv[p] = (u32x4){{0,0,0,0}}; }} \\
        }} \\
    }} while (0)
    #define MRW_STAGE_B_(BUF_) do {{ \\
        __attribute__((address_space(3))) u32x4 * bd_ = lds_b[(BUF_)]; \\
        _Pragma("unroll") \\
        for (u32 p = 0u; p < {b_chunks}u; ++p) bd_[b_slot[p]] = bv[p]; \\
    }} while (0)
    #define MRW_LOAD_W_(STG_, BLK_, SOA_) do {{ \\
        u32 sc_ = ((STG_) < stages) ? (STG_) : (stages - 1u); \\
        if (SOA_) {{ \\
            moe_cptr_t wb_ = a_base + (u64)sc_ * 136ULL; \\
            u32 wo_ = w_off_soa, eo_ = e_off_soa; \\
            __asm__ volatile("" : "+v"(wo_), "+v"(eo_)); \\
            (BLK_).e01 = {ld_u16_w("wb_ + eo_")}; \\
            (BLK_).q0  = {ld_u32x4_w("wb_ + wo_")}; \\
            (BLK_).q1  = {ld_u32x4_w("wb_ + wo_ + 16u")}; \\
        }} else {{ \\
            moe_cptr_t wb_ = a_base + (u64)sc_ * 34ULL; \\
            u32 wo_ = w_off_aos; \\
            __asm__ volatile("" : "+v"(wo_)); \\
            u32 e0_ = *(wb_ + wo_); \\
            u32 e1_ = *(wb_ + wo_ + 17u); \\
            (BLK_).e01 = e0_ | (e1_ << 8); \\
            (BLK_).q0  = {ld_u32x4_w("wb_ + wo_ + 1u")}; \\
            (BLK_).q1  = {ld_u32x4_w("wb_ + wo_ + 18u")}; \\
        }} \\
    }} while (0)

    f32x8 acc[{ft}][2];
    #pragma unroll
    for (u32 f = 0u; f < {ft}u; ++f) {{
        acc[f][0] = (f32x8){{0,0,0,0,0,0,0,0}};
        acc[f][1] = (f32x8){{0,0,0,0,0,0,0,0}};
    }}

    const u32 nf_ = uni_u32_((m + 15u) >> 4);
    #define MRW_LD_FB_(BUF_, F_, DST_) do {{ \\
        const __attribute__((address_space(3))) u32x4 * tk_ = lds_b[(BUF_)] + (F_) * 128u; \\
        union {{ u32x4 u[2]; f16x16 h; }} _fb; \\
        _fb.u[0] = tk_[s0]; _fb.u[1] = tk_[s1]; \\
        (DST_) = _fb.h; \\
    }} while (0)
    #define MRW_COMPUTE_(BUF_, BLK_) do {{ \\
        _Pragma("unroll") \\
        for (u32 kb = 0u; kb < 2u; ++kb) {{ \\
            u32 e8_ = (kb == 0u) ? ((BLK_).e01 & 0xffu) : (((BLK_).e01 >> 8) & 0xffu); \\
            u32x4 q_ = (kb == 0u) ? (BLK_).q0 : (BLK_).q1; \\
            _Pragma("unroll") \\
            for (u32 part = 0u; part < 2u; ++part) {{ \\
                _Pragma("unroll") \\
                for (u32 f = 0u; f < {ft}u; ++f) {{ __asm__ volatile("" : "+v"(acc[f][0]), "+v"(acc[f][1])); }} \\
                f16x16 w_own = moe_regw_dec_fp4_half_(q_, e8_, part); \\
                f16x16 w_oth = moe_regw_swap_f16x16_(w_own); \\
                u32 ch0 = kb * 4u + part * 2u; \\
                u32 s0  = (sub << 3) + (ch0 ^ (sub & 7u)); \\
                u32 s1  = (sub << 3) + ((ch0 + 1u) ^ (sub & 7u)); \\
                f16x16 fb_c, fb_n; \\
                MRW_LD_FB_((BUF_), 0u, fb_c); \\
                __builtin_amdgcn_s_setprio(1); \\
                _Pragma("unroll") \\
                for (u32 f = 0u; f < {ft}u; ++f) {{ \\
                    if (f >= nf_) break; \\
                    if (f + 1u < {ft}u && f + 1u < nf_) MRW_LD_FB_((BUF_), f + 1u, fb_n); \\
                    __builtin_amdgcn_sched_barrier(0); \\
                    acc[f][0] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fb_c, w_own, acc[f][0]); \\
                    acc[f][1] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fb_c, w_oth, acc[f][1]); \\
                    fb_c = fb_n; \\
                }} \\
                __builtin_amdgcn_s_setprio(0); \\
            }} \\
        }} \\
    }} while (0)

    if (stages > 0u) {{
        struct MoeRegWFp4Blk_ w_cur, w_nxt;
        if (is_soa_a && b_sorted_f16) {{
            MRW_LOAD_W_(0u, w_cur, 1);
            MRW_LOAD_B_F16_(0u);
            MRW_STAGE_B_(0u);
            BARRIER();
            for (u32 st = 0u; st < stages; ++st) {{
                if (st + 1u < stages) {{
                    MRW_LOAD_W_(st + 1u, w_nxt, 1);
                    MRW_LOAD_B_F16_(st + 1u);
                }}
                MRW_COMPUTE_(st & 1u, w_cur);
                if (st + 1u < stages) {{
                    w_cur = w_nxt;
                    MRW_STAGE_B_((st + 1u) & 1u);
                    BARRIER();
                }}
            }}
        }} else if (is_soa_a) {{
            MRW_LOAD_W_(0u, w_cur, 1);
            MRW_LOAD_B_F32_(0u);
            MRW_STAGE_B_(0u);
            BARRIER();
            for (u32 st = 0u; st < stages; ++st) {{
                if (st + 1u < stages) {{
                    MRW_LOAD_W_(st + 1u, w_nxt, 1);
                    MRW_LOAD_B_F32_(st + 1u);
                }}
                MRW_COMPUTE_(st & 1u, w_cur);
                if (st + 1u < stages) {{
                    w_cur = w_nxt;
                    MRW_STAGE_B_((st + 1u) & 1u);
                    BARRIER();
                }}
            }}
        }} else if (b_sorted_f16) {{
            MRW_LOAD_W_(0u, w_cur, 0);
            MRW_LOAD_B_F16_(0u);
            MRW_STAGE_B_(0u);
            BARRIER();
            for (u32 st = 0u; st < stages; ++st) {{
                if (st + 1u < stages) {{
                    MRW_LOAD_W_(st + 1u, w_nxt, 0);
                    MRW_LOAD_B_F16_(st + 1u);
                }}
                MRW_COMPUTE_(st & 1u, w_cur);
                if (st + 1u < stages) {{
                    w_cur = w_nxt;
                    MRW_STAGE_B_((st + 1u) & 1u);
                    BARRIER();
                }}
            }}
        }} else {{
            MRW_LOAD_W_(0u, w_cur, 0);
            MRW_LOAD_B_F32_(0u);
            MRW_STAGE_B_(0u);
            BARRIER();
            for (u32 st = 0u; st < stages; ++st) {{
                if (st + 1u < stages) {{
                    MRW_LOAD_W_(st + 1u, w_nxt, 0);
                    MRW_LOAD_B_F32_(st + 1u);
                }}
                MRW_COMPUTE_(st & 1u, w_cur);
                if (st + 1u < stages) {{
                    w_cur = w_nxt;
                    MRW_STAGE_B_((st + 1u) & 1u);
                    BARRIER();
                }}
            }}
        }}
    }}
    #undef MRW_LOAD_B_F16_
    #undef MRW_LOAD_B_F32_
    #undef MRW_STAGE_B_
    #undef MRW_LOAD_W_
    #undef MRW_LD_FB_
    #undef MRW_COMPUTE_

    {{
        __attribute__((address_space(3))) u32   * lds_tk = (__attribute__((address_space(3))) u32 *)lds_b[0];
        __attribute__((address_space(3))) float * lds_pr = (__attribute__((address_space(3))) float *)(lds_tk + {bn});
        __attribute__((address_space(3))) u32   * lds_sl = (__attribute__((address_space(3))) u32 *)(lds_tk + {bn});
        const bool out_sorted_f16 = (uni_u32_(flags & 64u) != 0u);
        if (probs || !out_sorted_f16) {{
            BARRIER();
            if (tid < m) {{
                u32 pair = sorted_pairs[t_start + tid];
                u32 sl = pair & 0xffffu, tk = pair >> 16;
                lds_tk[tid] = tk;
                if (probs) lds_pr[tid] = *(moe_cf32p_t)(probs + (u64)sl * p_nb1 + (u64)tk * p_nb2);
                else lds_sl[tid] = sl;
            }}
            BARRIER();
        }}
        __attribute__((address_space(1))) f16 * cf16 = (__attribute__((address_space(1))) f16 *)c;
        #pragma unroll
        for (u32 j = 0u; j < 2u; ++j) {{
            const u32 row = ch ^ (16u * j);
            if (row < n) {{
                const u64 roff = (u64)row * c_nb0;
                const float sa_v = (scale_as && sa_mode != 0u) ? moe_load_sa_(scale_as, sa_mode, exp_id, row, sa_nb0, sa_nb1) : 1.0f;
                const float bd_v = bd ? *(moe_cf32p_t)(bd + (u64)exp_id * bd_nb1 + (u64)row * 4u) : 0.0f;
                if (probs) {{
                    #pragma unroll
                    for (u32 f = 0u; f < {ft}u; ++f) {{
                        #pragma clang loop unroll(disable)
                        for (u32 ii = 0u; ii < 8u; ++ii) {{
                            u32 tok = f * 16u + half + ii * 2u;
                            if (tok < m) {{
                                __builtin_amdgcn_global_atomic_fadd_f32(
                                    (moe_f32p_t)(c + roff + (u64)lds_tk[tok] * c_nb1),
                                    (acc[f][j][ii] * sa_v + bd_v) * lds_pr[tok]);
                            }}
                        }}
                    }}
                }} else if (out_sorted_f16) {{
                    const u32 act_op = uni_u32_((flags >> 8) & 7u);
                    #pragma unroll
                    for (u32 f = 0u; f < {ft}u; ++f) {{
                        #pragma clang loop unroll(disable)
                        for (u32 ii = 0u; ii < 8u; ++ii) {{
                            u32 tok = f * 16u + half + ii * 2u;
                            if (tok < m) {{
                                const f16 hv_ = (f16)moe_act_eval_(acc[f][j][ii] * sa_v + bd_v, act_op);
                                if (h_mall) cf16[(u64)(h_row_base + tok) * n + row] = hv_;
                                else __builtin_nontemporal_store(hv_, &cf16[(u64)(t_start + tok) * n + row]);
                            }}
                        }}
                    }}
                }} else {{
                    const u32 act_op = uni_u32_((flags >> 8) & 7u);
                    #pragma unroll
                    for (u32 f = 0u; f < {ft}u; ++f) {{
                        #pragma clang loop unroll(disable)
                        for (u32 ii = 0u; ii < 8u; ++ii) {{
                            u32 tok = f * 16u + half + ii * 2u;
                            if (tok < m) {{
                                *(moe_f32p_t)(c + roff + (u64)lds_sl[tok] * p_nb1 + (u64)lds_tk[tok] * p_nb2) = moe_act_eval_(acc[f][j][ii] * sa_v + bd_v, act_op);
                            }}
                        }}
                    }}
                }}
            }}
        }}
    }}
"""
        occ_attr = "amdgpu_flat_work_group_size(256, 256), amdgpu_waves_per_eu(6, 6)" if bn == 128 else "amdgpu_flat_work_group_size(256, 256), amdgpu_waves_per_eu(8, 8)"
        return emit_kernel(kname, wmma_dn_params, b_body, occ_attr)

    out.append(_emit_moe_regw_mxfp4_dn(64, False))
    out.append(_emit_moe_regw_mxfp4_dn(128, False))

    # Chunk-Major MXFP4 (CM64: [expert][k/64][q0|q1][n][16B] + [stages][n][2B], 0 extra VRAM, 100% coalesced!).
    # Eliminates the 1,632 B (up) / 8,704 B (down) 4-row stride & 136 B unaligned sector amplification.
    # fold=True adds MIT Gufo FoldTablesBias + Fp4Lookup + FoldUnscale (24-inst pure v_perm_b32, 0 f32/mul/med3!).
    def _emit_moe_regw_mxfp4_cm(bn, fold=False, e2=False, e3=False):
        ft = bn // 16
        b_chunks = (bn * 8) // 256
        lds_buf_sz = bn * 8
        if e3:
            kname = f"k_moe_regw_{bn}_cm_e3_mxfp4"
        elif e2:
            kname = f"k_moe_regw_{bn}_cm_e2_mxfp4"
        elif fold:
            kname = f"k_moe_regw_{bn}_cm_fold_mxfp4"
        else:
            kname = f"k_moe_regw_{bn}_cm_mxfp4"
        fb_decl = "    int fb_row = 120;" if fold else ""
        fb_init = "        fb_row = (int)(((w_cur.e01 & 0xffu) + ((w_cur.e01 >> 8) & 0xffu)) >> 1) + 1;" if fold else ""
        dec_expr = "moe_regw_dec_fp4_fold_(q_, e8_, part, fb_row)" if fold else "moe_regw_dec_fp4_half_(q_, e8_, part)"
        unscale_decl = """        const float unscale0 = __builtin_bit_cast(float, (u32)(fb_row - 1) << 23);
        const float unscale1 = __builtin_bit_cast(float, (u32)__builtin_amdgcn_permlanex16(0, __builtin_bit_cast(int, unscale0), 0x76543210, 0xfedcba98, 0, 0));""" if fold else ""
        sa_mul = " * ((j == 0u) ? unscale0 : unscale1)" if fold else ""
        if e3:
            e_base_decl = "    const u32 e3_stride = uni_u32_(n * 4u);\n    moe_cptr_t e_base  = a_base + e_plane_off + (u64)ch_ld * 4u;\n    u32 e3_pk = 0u, e3_sh = 8u;"
            e_load_expr = """        if ((STG_) == 0u) {{ e3_pk = *(const __attribute__((address_space(1))) u32_u *)e_base; e3_sh = 8u; }} \\
        else if (e3_sh == 26u) {{ e_base += e3_stride; e3_pk = *(const __attribute__((address_space(1))) u32_u *)e_base; e3_sh = 8u; }} \\
        else {{ e3_sh += 6u; }} \\
        u32 bs_ = e3_pk & 0xffu; \\
        (BLK_).e01 = (bs_ + ((e3_pk >> e3_sh) & 7u)) | ((bs_ + ((e3_pk >> (e3_sh + 3u)) & 7u)) << 8);"""
        elif e2:
            e_base_decl = "    const u32 e2_stride = uni_u32_(n * 4u);\n    moe_cptr_t e_base  = a_base + e_plane_off + (u64)ch_ld * 4u;\n    u32 e2_pk = 0u, e2_sh = 8u;"
            e_load_expr = """        if ((STG_) == 0u) {{ e2_pk = *(const __attribute__((address_space(1))) u32_u *)e_base; e2_sh = 8u; }} \\
        else if (e2_sh == 28u) {{ e_base += e2_stride; e2_pk = *(const __attribute__((address_space(1))) u32_u *)e_base; e2_sh = 8u; }} \\
        else {{ e2_sh += 4u; }} \\
        u32 bs_ = e2_pk & 0xffu; \\
        (BLK_).e01 = (bs_ + ((e2_pk >> e2_sh) & 3u)) | ((bs_ + ((e2_pk >> (e2_sh + 2u)) & 3u)) << 8);"""
        else:
            e_base_decl = "    const u32 e_st_stride = uni_u32_(n * 2u);\n    moe_cptr_t e_base  = a_base + e_plane_off + (u64)ch_ld * 2u;"
            e_load_expr = "        u64 eo_ = (u64)sc_ * (u64)e_st_stride; \\\n        (BLK_).e01 = *(const __attribute__((address_space(1))) u16_u *)(e_base + eo_);"
        c_body = f"""
    __attribute__((address_space(3), aligned(16))) static u32x4 lds_b[2][{lds_buf_sz}];
    const u32 wg      = uni_u32_(WG_X());
    const u32 m_tile  = uni_u32_(wg % m_tiles);
    const u32 t_idx   = uni_u32_(wg / m_tiles);
    const u32 n_tiles = uni_u32_(probs ? meta[0] : meta[3]);
    if (t_idx >= n_tiles) return;
    const u32 exp_id  = uni_u32_(tile_desc[t_idx * 3u + 0u]);
    const u32 t_start = uni_u32_(tile_desc[t_idx * 3u + 1u]);
    const u32 m       = uni_u32_(tile_desc[t_idx * 3u + 2u]);
    const u32 tid     = LID_X();
    const u32 m0      = uni_u32_(m_tile * 256u);
    if (!probs && exp_id == 0xffffffffu) {{
        const bool out_sorted_f16 = (uni_u32_(flags & 64u) != 0u);
        __attribute__((address_space(1))) f16 * cf16 = (__attribute__((address_space(1))) f16 *)c;
        for (u32 tok = tid >> 4; tok < m; tok += 16u) {{
            if (out_sorted_f16) {{
                for (u32 r = (tid & 15u); r < 256u; r += 16u) {{
                    u32 row = m0 + r;
                    if (row < n) cf16[(u64)(t_start + tok) * n + row] = (f16)0.0f;
                }}
            }} else {{
                u32 pair = sorted_pairs[t_start + tok];
                u64 poff = (u64)(pair & 0xffffu) * p_nb1 + (u64)(pair >> 16) * p_nb2;
                for (u32 r = (tid & 15u); r < 256u; r += 16u) {{
                    u32 row = m0 + r;
                    if (row < n) *(moe_f32p_t)(c + (u64)row * c_nb0 + poff) = 0.0f;
                }}
            }}
        }}
        return;
    }}
    const u32 lane = tid & 31u;
    const u32 sub  = lane & 15u;
    const u32 half = lane >> 4;
    const u32 ch   = m0 + tid;
    const u32 ch_ld = (ch < n) ? ch : (n - 1u);
    const bool b_sorted_f16 = (uni_u32_(flags & 32u) != 0u);
    const u32 stages = uni_u32_(k >> 6);
    moe_cptr_t a_base = (moe_cptr_t)((u64)as + (u64)exp_id * a_nb2);
    const u32 q_st_stride = uni_u32_(n * 32u);
    const u64 e_plane_off = (u64)stages * (u64)q_st_stride;
    moe_cptr_t q0_base = a_base + (u64)ch_ld * 16u;
    moe_cptr_t q1_base = q0_base + (u64)n * 16u;
{e_base_decl}

    moe_cptr_t bp[{b_chunks}];
    u32 b_slot[{b_chunks}];
    bool b_ok[{b_chunks}];
    #pragma unroll
    for (u32 p = 0u; p < {b_chunks}u; ++p) {{
        u32 unit = tid + p * 256u;
        u32 tok  = unit >> 3;
        u32 cc   = unit & 7u;
        b_ok[p]   = (tok < m);
        b_slot[p] = (tok << 3) + (cc ^ (tok & 7u));
        if (b_ok[p]) {{
            if (b_sorted_f16) {{
                bp[p] = b + (u64)(t_start + tok) * ((u64)k * 2u) + (u64)cc * 16u;
            }} else {{
                u32 pair = sorted_pairs[t_start + tok];
                u32 sl = pair & 0xffffu, tk = pair >> 16;
                u32 b_sl = (b_ne1 == 1u) ? 0u : ((sl < b_ne1) ? sl : (sl % b_ne1));
                bp[p] = b + (u64)b_sl * b_nb1 + (u64)tk * b_nb2 + (u64)cc * 32u;
            }}
        }} else {{
            bp[p] = (moe_cptr_t)0;
        }}
    }}
    u32x4 bv[{b_chunks}];
    #define MRWC_LOAD_B_F16_(STG_) do {{ \\
        u32 sc_ = ((STG_) < stages) ? (STG_) : (stages - 1u); \\
        _Pragma("unroll") \\
        for (u32 p = 0u; p < {b_chunks}u; ++p) {{ \\
            bv[p] = b_ok[p] ? *(const __attribute__((address_space(1))) u32x4_u *)(bp[p] + (u64)sc_ * 128u) : (u32x4){{0,0,0,0}}; \\
        }} \\
    }} while (0)
    #define MRWC_LOAD_B_F32_(STG_) do {{ \\
        u32 sc_ = ((STG_) < stages) ? (STG_) : (stages - 1u); \\
        _Pragma("unroll") \\
        for (u32 p = 0u; p < {b_chunks}u; ++p) {{ \\
            if (b_ok[p]) {{ \\
                const __attribute__((address_space(1))) f32x4 * fp_ = (const __attribute__((address_space(1))) f32x4 *)(bp[p] + (u64)sc_ * 256u); \\
                f32x4 v0_ = fp_[0], v1_ = fp_[1]; \\
                bv[p] = (u32x4){{pack_f16x2_(v0_[0], v0_[1]), pack_f16x2_(v0_[2], v0_[3]), pack_f16x2_(v1_[0], v1_[1]), pack_f16x2_(v1_[2], v1_[3])}}; \\
            }} else {{ bv[p] = (u32x4){{0,0,0,0}}; }} \\
        }} \\
    }} while (0)
    #define MRWC_STAGE_B_(BUF_) do {{ \\
        __attribute__((address_space(3))) u32x4 * bd_ = lds_b[(BUF_)]; \\
        _Pragma("unroll") \\
        for (u32 p = 0u; p < {b_chunks}u; ++p) bd_[b_slot[p]] = bv[p]; \\
    }} while (0)
    #define MRWC_LOAD_W_(STG_, BLK_) do {{ \\
        u32 sc_ = ((STG_) < stages) ? (STG_) : (stages - 1u); \\
        u64 qo_ = (u64)sc_ * (u64)q_st_stride; \\
{e_load_expr} \\
        (BLK_).q0  = *(const __attribute__((address_space(1))) u32x4_u *)(q0_base + qo_); \\
        (BLK_).q1  = *(const __attribute__((address_space(1))) u32x4_u *)(q1_base + qo_); \\
    }} while (0)

    f32x8 acc[{ft}][2];
    #pragma unroll
    for (u32 f = 0u; f < {ft}u; ++f) {{
        acc[f][0] = (f32x8){{0,0,0,0,0,0,0,0}};
        acc[f][1] = (f32x8){{0,0,0,0,0,0,0,0}};
    }}
    const u32 nf_ = uni_u32_((m + 15u) >> 4);
{fb_decl}
    #define MRWC_LD_FB_(BUF_, F_, DST_) do {{ \\
        const __attribute__((address_space(3))) u32x4 * tk_ = lds_b[(BUF_)] + (F_) * 128u; \\
        union {{ u32x4 u[2]; f16x16 h; }} _fb; \\
        _fb.u[0] = tk_[s0]; _fb.u[1] = tk_[s1]; \\
        (DST_) = _fb.h; \\
    }} while (0)
    #define MRWC_COMPUTE_(BUF_, BLK_) do {{ \\
        _Pragma("unroll") \\
        for (u32 kb = 0u; kb < 2u; ++kb) {{ \\
            u32 e8_ = (kb == 0u) ? ((BLK_).e01 & 0xffu) : (((BLK_).e01 >> 8) & 0xffu); \\
            u32x4 q_ = (kb == 0u) ? (BLK_).q0 : (BLK_).q1; \\
            _Pragma("unroll") \\
            for (u32 part = 0u; part < 2u; ++part) {{ \\
                _Pragma("unroll") \\
                for (u32 f = 0u; f < {ft}u; ++f) {{ __asm__ volatile("" : "+v"(acc[f][0]), "+v"(acc[f][1])); }} \\
                f16x16 w_own = {dec_expr}; \\
                f16x16 w_oth = moe_regw_swap_f16x16_(w_own); \\
                u32 ch0 = kb * 4u + part * 2u; \\
                u32 s0  = (sub << 3) + (ch0 ^ (sub & 7u)); \\
                u32 s1  = (sub << 3) + ((ch0 + 1u) ^ (sub & 7u)); \\
                f16x16 fb_c, fb_n; \\
                MRWC_LD_FB_((BUF_), 0u, fb_c); \\
                __builtin_amdgcn_s_setprio(1); \\
                _Pragma("unroll") \\
                for (u32 f = 0u; f < {ft}u; ++f) {{ \\
                    if (f >= nf_) break; \\
                    if (f + 1u < {ft}u && f + 1u < nf_) MRWC_LD_FB_((BUF_), f + 1u, fb_n); \\
                    __builtin_amdgcn_sched_barrier(0); \\
                    acc[f][0] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fb_c, w_own, acc[f][0]); \\
                    acc[f][1] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fb_c, w_oth, acc[f][1]); \\
                    fb_c = fb_n; \\
                }} \\
                __builtin_amdgcn_s_setprio(0); \\
            }} \\
        }} \\
    }} while (0)

    if (stages > 0u) {{
        struct MoeRegWFp4Blk_ w_cur, w_nxt;
        MRWC_LOAD_W_(0u, w_cur);
{fb_init}
        if (b_sorted_f16) {{
            MRWC_LOAD_B_F16_(0u);
            MRWC_STAGE_B_(0u);
            BARRIER();
            for (u32 st = 0u; st < stages; ++st) {{
                if (st + 1u < stages) {{
                    MRWC_LOAD_W_(st + 1u, w_nxt);
                    MRWC_LOAD_B_F16_(st + 1u);
                }}
                MRWC_COMPUTE_(st & 1u, w_cur);
                if (st + 1u < stages) {{
                    w_cur = w_nxt;
                    MRWC_STAGE_B_((st + 1u) & 1u);
                    BARRIER();
                }}
            }}
        }} else {{
            MRWC_LOAD_B_F32_(0u);
            MRWC_STAGE_B_(0u);
            BARRIER();
            for (u32 st = 0u; st < stages; ++st) {{
                if (st + 1u < stages) {{
                    MRWC_LOAD_W_(st + 1u, w_nxt);
                    MRWC_LOAD_B_F32_(st + 1u);
                }}
                MRWC_COMPUTE_(st & 1u, w_cur);
                if (st + 1u < stages) {{
                    w_cur = w_nxt;
                    MRWC_STAGE_B_((st + 1u) & 1u);
                    BARRIER();
                }}
            }}
        }}
    }}
    #undef MRWC_LOAD_B_F16_
    #undef MRWC_LOAD_B_F32_
    #undef MRWC_STAGE_B_
    #undef MRWC_LOAD_W_
    #undef MRWC_LD_FB_
    #undef MRWC_COMPUTE_

    {{
        __attribute__((address_space(3))) u32   * lds_tk = (__attribute__((address_space(3))) u32 *)lds_b[0];
        __attribute__((address_space(3))) float * lds_pr = (__attribute__((address_space(3))) float *)(lds_tk + {bn});
        __attribute__((address_space(3))) u32   * lds_sl = (__attribute__((address_space(3))) u32 *)(lds_tk + {bn});
        const bool out_sorted_f16 = (uni_u32_(flags & 64u) != 0u);
        if (probs || !out_sorted_f16) {{
            BARRIER();
            if (tid < m) {{
                u32 pair = sorted_pairs[t_start + tid];
                u32 sl = pair & 0xffffu, tk = pair >> 16;
                lds_tk[tid] = tk;
                if (probs) lds_pr[tid] = *(moe_cf32p_t)(probs + (u64)sl * p_nb1 + (u64)tk * p_nb2);
                else lds_sl[tid] = sl;
            }}
            BARRIER();
        }}
{unscale_decl}
        __attribute__((address_space(1))) f16 * cf16 = (__attribute__((address_space(1))) f16 *)c;
        #pragma unroll
        for (u32 j = 0u; j < 2u; ++j) {{
            const u32 row = ch ^ (16u * j);
            if (row < n) {{
                const u64 roff = (u64)row * c_nb0;
                const float sa_v = ((scale_as && sa_mode != 0u) ? moe_load_sa_(scale_as, sa_mode, exp_id, row, sa_nb0, sa_nb1) : 1.0f){sa_mul};
                const float bd_v = bd ? *(moe_cf32p_t)(bd + (u64)exp_id * bd_nb1 + (u64)row * 4u) : 0.0f;
                if (probs) {{
                    #pragma unroll
                    for (u32 f = 0u; f < {ft}u; ++f) {{
                        #pragma clang loop unroll(disable)
                        for (u32 ii = 0u; ii < 8u; ++ii) {{
                            u32 tok = f * 16u + half + ii * 2u;
                            if (tok < m) {{
                                __builtin_amdgcn_global_atomic_fadd_f32(
                                    (moe_f32p_t)(c + roff + (u64)lds_tk[tok] * c_nb1),
                                    (acc[f][j][ii] * sa_v + bd_v) * lds_pr[tok]);
                            }}
                        }}
                    }}
                }} else if (out_sorted_f16) {{
                    const u32 act_op = uni_u32_((flags >> 8) & 7u);
                    #pragma unroll
                    for (u32 f = 0u; f < {ft}u; ++f) {{
                        #pragma clang loop unroll(disable)
                        for (u32 ii = 0u; ii < 8u; ++ii) {{
                            u32 tok = f * 16u + half + ii * 2u;
                            if (tok < m) {{
                                __builtin_nontemporal_store((f16)moe_act_eval_(acc[f][j][ii] * sa_v + bd_v, act_op), &cf16[(u64)(t_start + tok) * n + row]);
                            }}
                        }}
                    }}
                }} else {{
                    const u32 act_op = uni_u32_((flags >> 8) & 7u);
                    #pragma unroll
                    for (u32 f = 0u; f < {ft}u; ++f) {{
                        #pragma clang loop unroll(disable)
                        for (u32 ii = 0u; ii < 8u; ++ii) {{
                            u32 tok = f * 16u + half + ii * 2u;
                            if (tok < m) {{
                                *(moe_f32p_t)(c + roff + (u64)lds_sl[tok] * p_nb1 + (u64)lds_tk[tok] * p_nb2) = moe_act_eval_(acc[f][j][ii] * sa_v + bd_v, act_op);
                            }}
                        }}
                    }}
                }}
            }}
        }}
    }}
"""
        occ_attr = "amdgpu_flat_work_group_size(256, 256), amdgpu_waves_per_eu(6, 6)" if (bn == 128 and not fold) else ("amdgpu_flat_work_group_size(256, 256), amdgpu_waves_per_eu(4, 6)" if (bn == 128 and fold) else "amdgpu_flat_work_group_size(256, 256), amdgpu_waves_per_eu(8, 8)")
        return emit_kernel(kname, wmma_dn_params, c_body, occ_attr)

    out.append(_emit_moe_regw_mxfp4_cm(64, False, False, False))
    out.append(_emit_moe_regw_mxfp4_cm(128, False, False, False))
    out.append(_emit_moe_regw_mxfp4_cm(64, False, True, False))
    out.append(_emit_moe_regw_mxfp4_cm(128, False, True, False))
    out.append(_emit_moe_regw_mxfp4_cm(64, False, False, True))
    out.append(_emit_moe_regw_mxfp4_cm(128, False, False, True))

    # Cooperative group_size=4 persistent UP(act) -> MALL h_slot[gid] -> DOWN(wsum) on CM64 MXFP4 (BN=64).
    # 16..20 groups * 4 WGs = 64..80 WGs (100% occupancy!), h_buf = 8..10 MiB max (5..6.25 MiB avg!), 4x less x set!
    def _emit_moe_regw_64_grp4_cm_mxfp4(up_e2=False, dn_em=0, dn_k2=False):
        k2_tag = "k2_" if dn_k2 else ""
        if up_e2 and dn_em == 2:
            kname = f"k_moe_regw_64_grp4_{k2_tag}e2_cm_mxfp4"
        elif up_e2 and dn_em == 3:
            kname = f"k_moe_regw_64_grp4_{k2_tag}e2e3_cm_mxfp4"
        elif up_e2 and dn_em == 4:
            kname = f"k_moe_regw_64_grp4_{k2_tag}e2e3s_cm_mxfp4"
        elif up_e2 and dn_em == 5:
            kname = f"k_moe_regw_64_grp4_{k2_tag}e2er4_cm_mxfp4"
        elif up_e2:
            kname = f"k_moe_regw_64_grp4_{k2_tag}e2u_cm_mxfp4"
        else:
            kname = f"k_moe_regw_64_grp4_{k2_tag}cm_mxfp4"
        is_e2u = (up_e2 and dn_em == 0)
        dn_dec_fn = "moe_regw_dec_fp4_half_fast_" if (is_e2u or dn_em == 5) else "moe_regw_dec_fp4_half_"
        up_e_init = """            const u32 e2_st_up = uni_u32_(n_up * 4u);""" if up_e2 else """            const u32 e_st_up    = uni_u32_(n_up * 2u);"""
        up_e_loop_init = """                moe_cptr_t e_ptr_up = a_base + e_pl_up + (u64)ch_ld * 4u;
                u32 e2_pk_up = 0u, e2_sh_up = 8u;""" if up_e2 else ""
        up_w_load = (lambda stg: f"""{{ u32 sc_ = ({stg} < stages_up) ? ({stg}) : (stages_up - 1u); u64 qo_ = (u64)sc_ * (u64)q_st_up + (u64)ch_ld * 16u; if (({stg}) == 0u) {{ e2_pk_up = *(const __attribute__((address_space(1))) u32_u *)e_ptr_up; e2_sh_up = 8u; }} else if (e2_sh_up == 28u) {{ e_ptr_up += e2_st_up; e2_pk_up = *(const __attribute__((address_space(1))) u32_u *)e_ptr_up; e2_sh_up = 8u; }} else {{ e2_sh_up += 4u; }} u32 bs_ = e2_pk_up & 0xffu; (BLK_).e01 = (bs_ + ((e2_pk_up >> e2_sh_up) & 3u)) | ((bs_ + ((e2_pk_up >> (e2_sh_up + 2u)) & 3u)) << 8); (BLK_).q0 = *(const __attribute__((address_space(1))) u32x4_u *)(a_base + qo_); (BLK_).q1 = *(const __attribute__((address_space(1))) u32x4_u *)(a_base + qo_ + (u64)n_up * 16u); }}""") if up_e2 else (lambda stg: f"MG4_LOAD_W_CM_(a_base, ch_ld, n_up, e_pl_up, q_st_up, e_st_up, {stg}, stages_up, BLK_)")
        dn_q_lds_decl = """    __attribute__((address_space(3), aligned(16))) static u8 lds_q[2][16 * 256];""" if dn_k2 else ""
        dn_q_load_macro = ("""    #define MG4_PREFETCH_Q_K2_(ST_IDX_, BLK_) do { \\
        u64 _stb = (u64)(ST_IDX_) * (u64)q_st_dn; \\
        u32 _gn = tid & 15u, _go = tid >> 4; \\
        u64 _p0 = _stb + (u64)_go * (u64)n_dn + (u64)m_tile * 256u + (u64)_gn * 16u; \\
        (BLK_).q0 = *(const __attribute__((address_space(1))) u32x4_u *)(a_base + _p0); \\
        (BLK_).q1 = *(const __attribute__((address_space(1))) u32x4_u *)(a_base + _p0 + (u64)n_dn * 16u); \\
    } while (0)
    #define MG4_WRITE_Q_K2_(BLK_) do { \\
        u32 _gn = tid & 15u, _go = tid >> 4; \\
        u32 _gn_sw = _gn ^ (((_go >> 2) & 3u) << 1); \\
        u32 _wo = _go * 256u + _gn_sw * 16u; \\
        *(__attribute__((address_space(3))) u32x4 *)(lds_q[0] + _wo) = (BLK_).q0; \\
        *(__attribute__((address_space(3))) u32x4 *)(lds_q[1] + _wo) = (BLK_).q1; \\
    } while (0)
    #define MG4_READ_Q_K2_(BLK_) do { \\
        u32 _nb4_sw = (tid & ~3u) ^ ((tid & 3u) << 5); \\
        u32 _os = (tid & 3u) * 4u; \\
        _Pragma("unroll") \\
        for (u32 _kb = 0u; _kb < 2u; ++_kb) { \\
            u32 _r0 = *(const __attribute__((address_space(3))) u32 *)(lds_q[_kb] + (_os + 0u) * 256u + _nb4_sw); \\
            u32 _r1 = *(const __attribute__((address_space(3))) u32 *)(lds_q[_kb] + (_os + 1u) * 256u + _nb4_sw); \\
            u32 _r2 = *(const __attribute__((address_space(3))) u32 *)(lds_q[_kb] + (_os + 2u) * 256u + _nb4_sw); \\
            u32 _r3 = *(const __attribute__((address_space(3))) u32 *)(lds_q[_kb] + (_os + 3u) * 256u + _nb4_sw); \\
            u32 _t0 = __builtin_amdgcn_perm(_r1, _r0, 0x05010400u); \\
            u32 _t1 = __builtin_amdgcn_perm(_r3, _r2, 0x05010400u); \\
            u32 _t2 = __builtin_amdgcn_perm(_r1, _r0, 0x07030602u); \\
            u32 _t3 = __builtin_amdgcn_perm(_r3, _r2, 0x07030602u); \\
            u32 _c0 = __builtin_amdgcn_perm(_t1, _t0, 0x05040100u); \\
            u32 _c1 = __builtin_amdgcn_perm(_t1, _t0, 0x07060302u); \\
            u32 _c2 = __builtin_amdgcn_perm(_t3, _t2, 0x05040100u); \\
            u32 _c3 = __builtin_amdgcn_perm(_t3, _t2, 0x07060302u); \\
            bool _odd = ((lane & 1u) != 0u); \\
            u32 _ty0 = (u32)__builtin_amdgcn_ds_bpermute((int)((lane ^ 1u) << 2), (int)(_odd ? _c0 : _c1)); \\
            u32 _ty1 = (u32)__builtin_amdgcn_ds_bpermute((int)((lane ^ 1u) << 2), (int)(_odd ? _c2 : _c3)); \\
            u32 _a0 = _odd ? _ty0 : _c0, _a1 = _odd ? _c1 : _ty0; \\
            u32 _a2 = _odd ? _ty1 : _c2, _a3 = _odd ? _c3 : _ty1; \\
            bool _hi2 = ((lane & 2u) != 0u); \\
            u32 _uy0 = (u32)__builtin_amdgcn_ds_bpermute((int)((lane ^ 2u) << 2), (int)(_hi2 ? _a0 : _a2)); \\
            u32 _uy1 = (u32)__builtin_amdgcn_ds_bpermute((int)((lane ^ 2u) << 2), (int)(_hi2 ? _a1 : _a3)); \\
            u32x4 _out = (u32x4){ _hi2 ? _uy0 : _a0, _hi2 ? _uy1 : _a1, _hi2 ? _a2 : _uy0, _hi2 ? _a3 : _uy1 }; \\
            if (_kb == 0u) (BLK_).q0 = _out; else (BLK_).q1 = _out; \\
        } \\
    } while (0)""") if dn_k2 else ""
        dn_q_0 = "MG4_PREFETCH_Q_K2_(dn_st0, w_cur);" if dn_k2 else "w_cur.q0 = *(const __attribute__((address_space(1))) u32x4_u *)(a_base + qo_); w_cur.q1 = *(const __attribute__((address_space(1))) u32x4_u *)(a_base + qo_ + (u64)n_dn * 16u);"
        dn_q_n = "MG4_PREFETCH_Q_K2_(st + 1u, w_nxt);" if dn_k2 else "w_nxt.q0 = *(const __attribute__((address_space(1))) u32x4_u *)(a_base + qo_); w_nxt.q1 = *(const __attribute__((address_space(1))) u32x4_u *)(a_base + qo_ + (u64)n_dn * 16u);"
        dn_k2_pro_wr = "MG4_WRITE_Q_K2_(w_cur);" if dn_k2 else ""
        dn_k2_pro_rd = "MG4_READ_Q_K2_(w_cur);" if dn_k2 else ""
        dn_k2_mid_step = """MG4_WRITE_Q_K2_(w_nxt);
                        BARRIER();
                        MG4_READ_Q_K2_(w_cur);
                        w_cur.e01 = w_nxt.e01;""" if dn_k2 else ""
        dn_k2_cur_assign = "" if dn_k2 else "w_cur = w_nxt;"
        if dn_em == 4:
            dn_e_init = """            const u32 e3_st_dn = uni_u32_(n_dn * 4u);
            const u64 e3_pl_sz_dn = (u64)(stages_dn >> 2) * (u64)e3_st_dn;"""
            dn_e_loop_init = """                const u32 gi0_dn = uni_u32_(dn_st0 >> 2);
                moe_cptr_t e_ptr_dn = a_base + e_pl_dn + (u64)gi0_dn * (u64)e3_st_dn + (u64)ch_ld * 4u;
                moe_cptr_t esc_base_dn = a_base + e_pl_dn + e3_pl_sz_dn;
                u32 e3_pk_dn = 0u, e3_sh_dn = uni_u32_(8u + 6u * (dn_st0 & 3u));"""
            dn_w_load_0 = f"""{{ u64 qo_ = (u64)dn_st0 * (u64)q_st_dn + (u64)ch_ld * 16u; (void)qo_; e3_pk_dn = *(const __attribute__((address_space(1))) u32_u *)e_ptr_dn; u32 bs_ = e3_pk_dn & 0xffu; if (__builtin_expect(bs_ == 0xffu, 0)) {{ w_cur.e01 = *(const __attribute__((address_space(1))) u16_u *)(esc_base_dn + (u64)(e3_pk_dn >> 8) * 8u + (u64)(dn_st0 & 3u) * 2u); }} else {{ w_cur.e01 = (bs_ + ((e3_pk_dn >> e3_sh_dn) & 7u)) | ((bs_ + ((e3_pk_dn >> (e3_sh_dn + 3u)) & 7u)) << 8); }} {dn_q_0} }}"""
            dn_w_load_n = f"""{{ u64 qo_ = (u64)(st + 1u) * (u64)q_st_dn + (u64)ch_ld * 16u; (void)qo_; if (e3_sh_dn == 26u) {{ e_ptr_dn += e3_st_dn; e3_pk_dn = *(const __attribute__((address_space(1))) u32_u *)e_ptr_dn; e3_sh_dn = 8u; }} else {{ e3_sh_dn += 6u; }} u32 bs_ = e3_pk_dn & 0xffu; if (__builtin_expect(bs_ == 0xffu, 0)) {{ w_nxt.e01 = *(const __attribute__((address_space(1))) u16_u *)(esc_base_dn + (u64)(e3_pk_dn >> 8) * 8u + (u64)((st + 1u) & 3u) * 2u); }} else {{ w_nxt.e01 = (bs_ + ((e3_pk_dn >> e3_sh_dn) & 7u)) | ((bs_ + ((e3_pk_dn >> (e3_sh_dn + 3u)) & 7u)) << 8); }} {dn_q_n} }}"""
        elif dn_em == 3:
            dn_e_init = """            const u32 e3_st_dn = uni_u32_(n_dn * 4u);"""
            dn_e_loop_init = """                const u32 gi0_dn = uni_u32_(dn_st0 >> 2);
                moe_cptr_t e_ptr_dn = a_base + e_pl_dn + (u64)gi0_dn * (u64)e3_st_dn + (u64)ch_ld * 4u;
                u32 e3_pk_dn = 0u, e3_sh_dn = uni_u32_(8u + 6u * (dn_st0 & 3u));"""
            dn_w_load_0 = f"""{{ u64 qo_ = (u64)dn_st0 * (u64)q_st_dn + (u64)ch_ld * 16u; (void)qo_; e3_pk_dn = *(const __attribute__((address_space(1))) u32_u *)e_ptr_dn; u32 bs_ = e3_pk_dn & 0xffu; w_cur.e01 = (bs_ + ((e3_pk_dn >> e3_sh_dn) & 7u)) | ((bs_ + ((e3_pk_dn >> (e3_sh_dn + 3u)) & 7u)) << 8); {dn_q_0} }}"""
            dn_w_load_n = f"""{{ u64 qo_ = (u64)(st + 1u) * (u64)q_st_dn + (u64)ch_ld * 16u; (void)qo_; if (e3_sh_dn == 26u) {{ e_ptr_dn += e3_st_dn; e3_pk_dn = *(const __attribute__((address_space(1))) u32_u *)e_ptr_dn; e3_sh_dn = 8u; }} else {{ e3_sh_dn += 6u; }} u32 bs_ = e3_pk_dn & 0xffu; w_nxt.e01 = (bs_ + ((e3_pk_dn >> e3_sh_dn) & 7u)) | ((bs_ + ((e3_pk_dn >> (e3_sh_dn + 3u)) & 7u)) << 8); {dn_q_n} }}"""
        elif dn_em == 2:
            dn_e_init = """            const u32 e2_st_dn = uni_u32_(n_dn * 4u);"""
            dn_e_loop_init = """                const u32 gi0_dn = uni_u32_(dn_st0 / 6u);
                moe_cptr_t e_ptr_dn = a_base + e_pl_dn + (u64)gi0_dn * (u64)e2_st_dn + (u64)ch_ld * 4u;
                u32 e2_pk_dn = 0u, e2_sh_dn = uni_u32_(8u + 4u * (dn_st0 - gi0_dn * 6u));"""
            dn_w_load_0 = f"""{{ u64 qo_ = (u64)dn_st0 * (u64)q_st_dn + (u64)ch_ld * 16u; (void)qo_; e2_pk_dn = *(const __attribute__((address_space(1))) u32_u *)e_ptr_dn; u32 bs_ = e2_pk_dn & 0xffu; w_cur.e01 = (bs_ + ((e2_pk_dn >> e2_sh_dn) & 3u)) | ((bs_ + ((e2_pk_dn >> (e2_sh_dn + 2u)) & 3u)) << 8); {dn_q_0} }}"""
            dn_w_load_n = f"""{{ u64 qo_ = (u64)(st + 1u) * (u64)q_st_dn + (u64)ch_ld * 16u; (void)qo_; if (e2_sh_dn == 28u) {{ e_ptr_dn += e2_st_dn; e2_pk_dn = *(const __attribute__((address_space(1))) u32_u *)e_ptr_dn; e2_sh_dn = 8u; }} else {{ e2_sh_dn += 4u; }} u32 bs_ = e2_pk_dn & 0xffu; w_nxt.e01 = (bs_ + ((e2_pk_dn >> e2_sh_dn) & 3u)) | ((bs_ + ((e2_pk_dn >> (e2_sh_dn + 2u)) & 3u)) << 8); {dn_q_n} }}"""
        elif dn_em == 5:
            dn_e_init = """            const u32 er4_st_dn = uni_u32_(n_dn * 8u);"""
            dn_e_loop_init = """                const u32 gi0_dn = uni_u32_(dn_st0 >> 2);
                moe_cptr_t e_ptr_dn = a_base + e_pl_dn + (u64)gi0_dn * (u64)er4_st_dn + (u64)ch_ld * 8u;
                u32x2 er4_pk_dn = {0u, 0u};
                u32 er4_sub_dn = uni_u32_(dn_st0 & 3u);"""
            dn_w_load_0 = f"""{{ u64 qo_ = (u64)dn_st0 * (u64)q_st_dn + (u64)ch_ld * 16u; (void)qo_; er4_pk_dn = *(const __attribute__((address_space(1))) moe_u32x2_u *)e_ptr_dn; u32 ew_ = (er4_sub_dn >= 2u) ? er4_pk_dn[1] : er4_pk_dn[0]; w_cur.e01 = (ew_ >> ((er4_sub_dn & 1u) * 16u)) & 0xffffu; {dn_q_0} }}"""
            dn_w_load_n = f"""{{ u64 qo_ = (u64)(st + 1u) * (u64)q_st_dn + (u64)ch_ld * 16u; (void)qo_; if (er4_sub_dn == 3u) {{ e_ptr_dn += er4_st_dn; er4_pk_dn = *(const __attribute__((address_space(1))) moe_u32x2_u *)e_ptr_dn; er4_sub_dn = 0u; }} else {{ er4_sub_dn += 1u; }} u32 ew_ = (er4_sub_dn >= 2u) ? er4_pk_dn[1] : er4_pk_dn[0]; w_nxt.e01 = (ew_ >> ((er4_sub_dn & 1u) * 16u)) & 0xffffu; {dn_q_n} }}"""
        elif is_e2u:
            dn_e_init = """            const u32 e_st_dn   = uni_u32_(n_dn * 2u);"""
            dn_e_loop_init = """                moe_cptr_t e_base_dn = a_base + e_pl_dn + (u64)dn_st0 * (u64)e_st_dn;
                const u32 e_off_dn = ch_ld * 2u;"""
            dn_w_load_0 = """{ u64 qo_ = (u64)dn_st0 * (u64)q_st_dn + (u64)ch_ld * 16u; w_cur.e01 = *(const __attribute__((address_space(1))) u16_u *)(e_base_dn + e_off_dn); w_cur.q0 = *(const __attribute__((address_space(1))) u32x4_u *)(a_base + qo_); w_cur.q1 = *(const __attribute__((address_space(1))) u32x4_u *)(a_base + qo_ + (u64)n_dn * 16u); }"""
            dn_w_load_n = """{ u64 qo_ = (u64)(st + 1u) * (u64)q_st_dn + (u64)ch_ld * 16u; e_base_dn += e_st_dn; w_nxt.e01 = *(const __attribute__((address_space(1))) u16_u *)(e_base_dn + e_off_dn); w_nxt.q0 = *(const __attribute__((address_space(1))) u32x4_u *)(a_base + qo_); w_nxt.q1 = *(const __attribute__((address_space(1))) u32x4_u *)(a_base + qo_ + (u64)n_dn * 16u); }"""
        else:
            dn_e_init = """            const u32 e_st_dn   = uni_u32_(n_dn * 2u);"""
            dn_e_loop_init = ""
            dn_w_load_0 = "MG4_LOAD_W_CM_(a_base, ch_ld, n_dn, e_pl_dn, q_st_dn, e_st_dn, dn_st0, stages_dn, w_cur);"
            dn_w_load_n = "MG4_LOAD_W_CM_(a_base, ch_ld, n_dn, e_pl_dn, q_st_dn, e_st_dn, st + 1u, stages_dn, w_nxt);"
        up_w_load_0 = up_w_load("0u").replace("BLK_", "w_cur") + ";"
        up_w_load_n = up_w_load("st + 1u").replace("BLK_", "w_nxt") + ";"
        # Pack 11 u64 strides (unused up_nb1/dn_nb1 dropped) + 7 u32 dims into one 16B-aligned
        # read-only 128 B buffer (cast to address_space(4) for K$ s_load; cuts SGPRs 107 -> 89..91, ssp -> 0).
        #   0..80  u64: up_nb2, dn_nb2, b_nb1, b_nb2, p_nb1, p_nb2, c_nb0, c_nb1, bd_nb1, sa_nb0, sa_nb1
        #  88..112 u32: n_up, k_up, n_dn, b_ne1, n_wgs, flags, sa_mode (+ u32 pad at 116 -> 120 B, align 16 -> 128 B)
        params = [
            "const u8 * as_up", "const u8 * as_dn", "const u8 * b_up",
            "const u8 * probs", "u8 * c_out", "u8 * h_buf",
            "const u32 * meta", "const u32 * sorted_pairs", "const u32 * tile_desc",
            "const u8 * bd", "const u8 * scale_as",
            "const u64 * grp4_params",
        ]
        g_body = f"""
    const __attribute__((address_space(4))) u64 * gp_  = (const __attribute__((address_space(4))) u64 *)grp4_params;
    const __attribute__((address_space(4))) u32 * gpu_ = (const __attribute__((address_space(4))) u32 *)gp_;
    __attribute__((address_space(3), aligned(16))) static u32x4 lds_b[2][512];
{dn_q_lds_decl}
    __attribute__((address_space(3))) static u32 lds_claim;
    __attribute__((address_space(3))) static u32 lds_tk[64];
    __attribute__((address_space(3))) static float lds_pr[64];
    const u32 tid     = LID_X();
    const u32 lane    = tid & 31u;
    const u32 sub     = lane & 15u;
    const u32 half    = lane >> 4;
    const u32 wg      = uni_u32_(WG_X());
    const u32 gid     = uni_u32_(wg >> 2);
    const u32 g_sub   = uni_u32_(wg & 3u);
    const u32 n_tiles = uni_u32_(meta[0]);
    // Header page (4096 B): ctr[0]=next_tile, ctr[1]=leave_cnt, per-group 8-u32 state at offset 64 + gid*32
    __attribute__((address_space(1))) u32 * ctr = (__attribute__((address_space(1))) u32 *)h_buf;
    // gs[0]=go0, gs[1]=go1, gs[2]=tidx0, gs[3]=tidx1, gs[4]=up_done, gs[5]=dn_done
{dn_q_load_macro}

    #define MG4_LD_FB_(BUF_, F_, DST_) do {{ \\
        const __attribute__((address_space(3))) u32x4 * tk_ = lds_b[(BUF_)] + (F_) * 128u; \\
        union {{ u32x4 u[2]; f16x16 h; }} _fb; \\
        _fb.u[0] = tk_[s0]; _fb.u[1] = tk_[s1]; \\
        (DST_) = _fb.h; \\
    }} while (0)
    #define MG4_LOAD_W_CM_(AB_, CHLD_, NROWS_, EPL_, QS_, ES_, STG_, STAGES_, BLK_) do {{ \\
        u32 sc_ = ((STG_) < (STAGES_)) ? (STG_) : ((STAGES_) - 1u); \\
        u64 qo_ = (u64)sc_ * (u64)(QS_) + (u64)(CHLD_) * 16u; \\
        u64 eo_ = (u64)(EPL_) + (u64)sc_ * (u64)(ES_) + (u64)(CHLD_) * 2u; \\
        (BLK_).e01 = *(const __attribute__((address_space(1))) u16_u *)((AB_) + eo_); \\
        (BLK_).q0  = *(const __attribute__((address_space(1))) u32x4_u *)((AB_) + qo_); \\
        (BLK_).q1  = *(const __attribute__((address_space(1))) u32x4_u *)((AB_) + qo_ + (u64)(NROWS_) * 16u); \\
    }} while (0)
    #define MG4_COMPUTE_(BUF_, BLK_, DEC_) do {{ \\
        _Pragma("unroll") \\
        for (u32 kb = 0u; kb < 2u; ++kb) {{ \\
            u32 e8_ = (kb == 0u) ? ((BLK_).e01 & 0xffu) : (((BLK_).e01 >> 8) & 0xffu); \\
            u32x4 q_ = (kb == 0u) ? (BLK_).q0 : (BLK_).q1; \\
            _Pragma("unroll") \\
            for (u32 part = 0u; part < 2u; ++part) {{ \\
                _Pragma("unroll") \\
                for (u32 f = 0u; f < 4u; ++f) {{ __asm__ volatile("" : "+v"(acc[f][0]), "+v"(acc[f][1])); }} \\
                f16x16 w_own = (DEC_)(q_, e8_, part); \\
                f16x16 w_oth = moe_regw_swap_f16x16_(w_own); \\
                u32 ch0 = kb * 4u + part * 2u; \\
                u32 s0  = (sub << 3) + (ch0 ^ (sub & 7u)); \\
                u32 s1  = (sub << 3) + ((ch0 + 1u) ^ (sub & 7u)); \\
                __builtin_amdgcn_s_setprio(1); \\
                _Pragma("unroll") \\
                for (u32 f = 0u; f < 4u; ++f) {{ \\
                    if (f >= nf_) break; \\
                    f16x16 fb_c; \\
                    MG4_LD_FB_((BUF_), f, fb_c); \\
                    __builtin_amdgcn_sched_barrier(0); \\
                    acc[f][0] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fb_c, w_own, acc[f][0]); \\
                    acc[f][1] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fb_c, w_oth, acc[f][1]); \\
                }} \\
                __builtin_amdgcn_s_setprio(0); \\
            }} \\
        }} \\
    }} while (0)

    for (u32 iter = 0u; ; ++iter) {{
        const u32 gen = iter & 1u;
        if (tid == 0u) {{
            __attribute__((address_space(1))) u32 * gs = ctr + 16u + gid * 8u;
            if (g_sub == 0u) {{
                u32 tc = __atomic_fetch_add(&ctr[0], 1u, __ATOMIC_RELAXED);
                __atomic_store_n(&gs[2u + gen], tc, __ATOMIC_RELAXED);
                __atomic_store_n(&gs[gen], iter + 1u, __ATOMIC_RELEASE);
                lds_claim = tc;
            }} else {{
                #pragma clang loop unroll(disable)
                while (__atomic_load_n(&gs[gen], __ATOMIC_RELAXED) != iter + 1u) {{ __builtin_amdgcn_s_sleep(1); }}
                __atomic_thread_fence(__ATOMIC_ACQUIRE);
                lds_claim = __atomic_load_n(&gs[2u + gen], __ATOMIC_RELAXED);
            }}
        }}
        BARRIER();
        const u32 t_idx = uni_u32_(lds_claim);
        if (t_idx >= n_tiles) break;
        const u32 exp_id  = uni_u32_(tile_desc[t_idx * 3u + 0u]);
        const u32 t_start = uni_u32_(tile_desc[t_idx * 3u + 1u]);
        const u32 m       = uni_u32_(tile_desc[t_idx * 3u + 2u]);
        const u32 nf_     = uni_u32_((m + 15u) >> 4);

        // Phase 1: cooperative UP (4 tiles per WG for n_up=4096) -> MALL h_slot[gid]
        {{
            const u32 stages_up  = uni_u32_(k_up >> 6);
            const u32 m_tiles_up = uni_u32_((n_up + 255u) >> 8);
            const u32 q_st_up    = uni_u32_(n_up * 32u);
{up_e_init}
            const u64 e_pl_up    = (u64)stages_up * (u64)q_st_up;
            const u32 act_op     = uni_u32_((flags >> 8) & 7u);
            __attribute__((address_space(1))) f16 * h_slot = (__attribute__((address_space(1))) f16 *)(h_buf + 4096ULL + (u64)gid * (u64)n_up * 128ULL);
            const u32 tok0 = tid >> 3, cc0 = tid & 7u, tok1 = (tid + 256u) >> 3;
            const bool ok0 = (tok0 < m), ok1 = (tok1 < m);
            moe_cptr_t bp0 = (moe_cptr_t)0, bp1 = (moe_cptr_t)0;
            if (ok0) {{
                u32 pair = sorted_pairs[t_start + tok0];
                u32 sl = pair & 0xffffu, tk = pair >> 16;
                u32 b_sl = (b_ne1 == 1u) ? 0u : ((sl < b_ne1) ? sl : (sl % b_ne1));
                bp0 = (moe_cptr_t)b_up + (u64)b_sl * b_nb1 + (u64)tk * b_nb2 + (u64)cc0 * 32u;
            }}
            if (ok1) {{
                u32 pair = sorted_pairs[t_start + tok1];
                u32 sl = pair & 0xffffu, tk = pair >> 16;
                u32 b_sl = (b_ne1 == 1u) ? 0u : ((sl < b_ne1) ? sl : (sl % b_ne1));
                bp1 = (moe_cptr_t)b_up + (u64)b_sl * b_nb1 + (u64)tk * b_nb2 + (u64)cc0 * 32u;
            }}
            moe_cptr_t a_base = (moe_cptr_t)((u64)as_up + (u64)exp_id * up_nb2);
            #pragma clang loop unroll(disable)
            for (u32 m_tile = g_sub; m_tile < m_tiles_up; m_tile += 4u) {{
                const u32 ch = uni_u32_(m_tile * 256u) + tid;
                const u32 ch_ld = (ch < n_up) ? ch : (n_up - 1u);
{up_e_loop_init}
                f32x8 acc[4][2];
                #pragma unroll
                for (u32 f = 0u; f < 4u; ++f) {{
                    acc[f][0] = (f32x8){{0,0,0,0,0,0,0,0}};
                    acc[f][1] = (f32x8){{0,0,0,0,0,0,0,0}};
                }}
                u32x4 bv0, bv1;
                #define MG4_LD_B_F32_(STG_) do {{ \\
                    u32 sc_ = ((STG_) < stages_up) ? (STG_) : (stages_up - 1u); \\
                    if (ok0) {{ \\
                        const __attribute__((address_space(1))) f32x4 * fp_ = (const __attribute__((address_space(1))) f32x4 *)(bp0 + (u64)sc_ * 256u); \\
                        f32x4 v0_ = fp_[0], v1_ = fp_[1]; \\
                        bv0 = (u32x4){{pack_f16x2_(v0_[0], v0_[1]), pack_f16x2_(v0_[2], v0_[3]), pack_f16x2_(v1_[0], v1_[1]), pack_f16x2_(v1_[2], v1_[3])}}; \\
                    }} else bv0 = (u32x4){{0,0,0,0}}; \\
                    if (ok1) {{ \\
                        const __attribute__((address_space(1))) f32x4 * fp_ = (const __attribute__((address_space(1))) f32x4 *)(bp1 + (u64)sc_ * 256u); \\
                        f32x4 v0_ = fp_[0], v1_ = fp_[1]; \\
                        bv1 = (u32x4){{pack_f16x2_(v0_[0], v0_[1]), pack_f16x2_(v0_[2], v0_[3]), pack_f16x2_(v1_[0], v1_[1]), pack_f16x2_(v1_[2], v1_[3])}}; \\
                    }} else bv1 = (u32x4){{0,0,0,0}}; \\
                }} while (0)
                struct MoeRegWFp4Blk_ w_cur, w_nxt;
                {up_w_load_0}
                MG4_LD_B_F32_(0u);
                {{
                    const u32 bs0_ = (tok0 << 3) + (cc0 ^ (tok0 & 7u));
                    const u32 bs1_ = (tok1 << 3) + (cc0 ^ (tok1 & 7u));
                    lds_b[0][bs0_] = bv0; lds_b[0][bs1_] = bv1;
                }}
                BARRIER();
                #pragma clang loop unroll(disable)
                for (u32 st = 0u; st < stages_up; ++st) {{
                    if (st + 1u < stages_up) {{
                        {up_w_load_n}
                        MG4_LD_B_F32_(st + 1u);
                    }}
                    MG4_COMPUTE_(st & 1u, w_cur, moe_regw_dec_fp4_half_);
                    if (st + 1u < stages_up) {{
                        w_cur = w_nxt;
                        __attribute__((address_space(3))) u32x4 * bd_ = lds_b[(st + 1u) & 1u];
                        const u32 bs0_ = (tok0 << 3) + (cc0 ^ (tok0 & 7u));
                        const u32 bs1_ = (tok1 << 3) + (cc0 ^ (tok1 & 7u));
                        bd_[bs0_] = bv0; bd_[bs1_] = bv1;
                        BARRIER();
                    }}
                }}
                #undef MG4_LD_B_F32_
                if (act_op == 1u) {{
                    if (m == 64u) {{
                        #pragma unroll
                        for (u32 j = 0u; j < 2u; ++j) {{
                            const u32 row = ch ^ (16u * j);
                            if (row < n_up) {{
                                #pragma unroll
                                for (u32 f = 0u; f < 4u; ++f) {{
                                    #pragma clang loop unroll(disable)
                                    for (u32 ii = 0u; ii < 8u; ++ii) {{
                                        u32 tok = f * 16u + half + ii * 2u;
                                        float x_ = acc[f][j][ii];
                                        float r_ = (x_ > 0.0f) ? x_ : 0.0f;
                                        h_slot[(u64)tok * n_up + row] = (f16)(r_ * r_);
                                    }}
                                }}
                            }}
                        }}
                    }} else {{
                        #pragma unroll
                        for (u32 j = 0u; j < 2u; ++j) {{
                            const u32 row = ch ^ (16u * j);
                            if (row < n_up) {{
                                #pragma unroll
                                for (u32 f = 0u; f < 4u; ++f) {{
                                    #pragma clang loop unroll(disable)
                                    for (u32 ii = 0u; ii < 8u; ++ii) {{
                                        u32 tok = f * 16u + half + ii * 2u;
                                        if (tok < m) {{
                                            float x_ = acc[f][j][ii];
                                            float r_ = (x_ > 0.0f) ? x_ : 0.0f;
                                            h_slot[(u64)tok * n_up + row] = (f16)(r_ * r_);
                                        }}
                                    }}
                                }}
                            }}
                        }}
                    }}
                }} else {{
                    #pragma unroll
                    for (u32 j = 0u; j < 2u; ++j) {{
                        const u32 row = ch ^ (16u * j);
                        if (row < n_up) {{
                            #pragma unroll
                            for (u32 f = 0u; f < 4u; ++f) {{
                                #pragma clang loop unroll(disable)
                                for (u32 ii = 0u; ii < 8u; ++ii) {{
                                    u32 tok = f * 16u + half + ii * 2u;
                                    if (tok < m) {{
                                        h_slot[(u64)tok * n_up + row] = (f16)moe_act_eval_(acc[f][j][ii], act_op);
                                    }}
                                }}
                            }}
                        }}
                    }}
                }}
                BARRIER();
            }}
        }}
        // Sync all 4 WGs of group gid so h_slot[gid] is complete in MALL before DOWN reads
        if (tid == 0u) {{
            __attribute__((address_space(1))) u32 * gs = ctr + 16u + gid * 8u;
            __atomic_thread_fence(__ATOMIC_RELEASE);
            const u32 target = (iter + 1u) * 4u;
            __atomic_fetch_add(&gs[4u], 1u, __ATOMIC_RELEASE);
            #pragma clang loop unroll(disable)
            while (__atomic_load_n(&gs[4u], __ATOMIC_RELAXED) < target) {{ __builtin_amdgcn_s_sleep(1); }}
            __atomic_thread_fence(__ATOMIC_ACQUIRE);
        }}
        BARRIER();

        // Phase 2: cooperative DOWN with Split-K=4 across all 4 WGs (0% idle WG! 3x16=48 stages/WG == UP 4x12!)
        const u32 m_tiles_dn = uni_u32_((n_dn + 255u) >> 8);
        const u32 stages_dn  = uni_u32_(n_up >> 6);
        const u32 dn_st0     = uni_u32_((stages_dn * g_sub) >> 2);
        const u32 dn_st1     = uni_u32_((stages_dn * (g_sub + 1u)) >> 2);
        if (dn_st0 < dn_st1) {{
            const u32 q_st_dn   = uni_u32_(n_dn * 32u);
{dn_e_init}
            const u64 e_pl_dn   = (u64)stages_dn * (u64)q_st_dn;
            __attribute__((address_space(1))) f16 * h_slot = (__attribute__((address_space(1))) f16 *)(h_buf + 4096ULL + (u64)gid * (u64)n_up * 128ULL);
            const u32 tok0 = tid >> 3, cc0 = tid & 7u, tok1 = (tid + 256u) >> 3;
            const bool ok0 = (tok0 < m), ok1 = (tok1 < m);
            if (tid < m) {{
                u32 pair = sorted_pairs[t_start + tid];
                u32 sl = pair & 0xffffu, tk = pair >> 16;
                lds_tk[tid] = tk;
                lds_pr[tid] = *(moe_cf32p_t)((moe_cptr_t)probs + (u64)sl * p_nb1 + (u64)tk * p_nb2);
            }}
            BARRIER();
            moe_cptr_t bp0 = ok0 ? (((moe_cptr_t)h_slot) + (u64)tok0 * ((u64)n_up * 2u) + (u64)cc0 * 16u) : (moe_cptr_t)0;
            moe_cptr_t bp1 = ok1 ? (((moe_cptr_t)h_slot) + (u64)tok1 * ((u64)n_up * 2u) + (u64)cc0 * 16u) : (moe_cptr_t)0;
            moe_cptr_t a_base = (moe_cptr_t)((u64)as_dn + (u64)exp_id * dn_nb2);
            #pragma clang loop unroll(disable)
            for (u32 m_tile = 0u; m_tile < m_tiles_dn; ++m_tile) {{
                const u32 ch = uni_u32_(m_tile * 256u) + tid;
                const u32 ch_ld = (ch < n_dn) ? ch : (n_dn - 1u);
{dn_e_loop_init}
                f32x8 acc[4][2];
                #pragma unroll
                for (u32 f = 0u; f < 4u; ++f) {{
                    acc[f][0] = (f32x8){{0,0,0,0,0,0,0,0}};
                    acc[f][1] = (f32x8){{0,0,0,0,0,0,0,0}};
                }}
                u32x4 bv0, bv1;
                #define MG4_LD_B_F16_(STG_) do {{ \\
                    u32 sc_ = ((STG_) < stages_dn) ? (STG_) : (stages_dn - 1u); \\
                    bv0 = ok0 ? *(const __attribute__((address_space(1))) u32x4_u *)(bp0 + (u64)sc_ * 128u) : (u32x4){{0,0,0,0}}; \\
                    bv1 = ok1 ? *(const __attribute__((address_space(1))) u32x4_u *)(bp1 + (u64)sc_ * 128u) : (u32x4){{0,0,0,0}}; \\
                }} while (0)
                struct MoeRegWFp4Blk_ w_cur, w_nxt;
                {dn_w_load_0}
                MG4_LD_B_F16_(dn_st0);
                {{
                    const u32 bs0_ = (tok0 << 3) + (cc0 ^ (tok0 & 7u));
                    const u32 bs1_ = (tok1 << 3) + (cc0 ^ (tok1 & 7u));
                    lds_b[0][bs0_] = bv0; lds_b[0][bs1_] = bv1;
                }}
                {dn_k2_pro_wr}
                BARRIER();
                {dn_k2_pro_rd}
                #pragma clang loop unroll(disable)
                for (u32 st = dn_st0; st < dn_st1; ++st) {{
                    const u32 srel = st - dn_st0;
                    if (st + 1u < dn_st1) {{
                        {dn_w_load_n}
                        MG4_LD_B_F16_(st + 1u);
                    }}
                    MG4_COMPUTE_(srel & 1u, w_cur, {dn_dec_fn});
                    if (st + 1u < dn_st1) {{
                        {dn_k2_cur_assign}
                        __attribute__((address_space(3))) u32x4 * bd_ = lds_b[(srel + 1u) & 1u];
                        const u32 bs0_ = (tok0 << 3) + (cc0 ^ (tok0 & 7u));
                        const u32 bs1_ = (tok1 << 3) + (cc0 ^ (tok1 & 7u));
                        bd_[bs0_] = bv0; bd_[bs1_] = bv1;
                        BARRIER();
                        {dn_k2_mid_step}
                    }}
                }}
                #undef MG4_LD_B_F16_
                #pragma unroll
                for (u32 j = 0u; j < 2u; ++j) {{
                    const u32 row = ch ^ (16u * j);
                    if (row < n_dn) {{
                        const u64 roff = (u64)row * c_nb0;
                        const float sa_v = (scale_as && sa_mode != 0u) ? moe_load_sa_((moe_cptr_t)scale_as, sa_mode, exp_id, row, sa_nb0, sa_nb1) : 1.0f;
                        const float bd_v = (bd && g_sub == 0u) ? *(moe_cf32p_t)((moe_cptr_t)bd + (u64)exp_id * bd_nb1 + (u64)row * 4u) : 0.0f;
                        #pragma unroll
                        for (u32 f = 0u; f < 4u; ++f) {{
                            #pragma clang loop unroll(disable)
                            for (u32 ii = 0u; ii < 8u; ++ii) {{
                                u32 tok = f * 16u + half + ii * 2u;
                                if (tok < m) {{
                                    __builtin_amdgcn_global_atomic_fadd_f32(
                                        (moe_f32p_t)(c_out + roff + (u64)lds_tk[tok] * c_nb1),
                                        (acc[f][j][ii] * sa_v + bd_v) * lds_pr[tok]);
                                }}
                            }}
                        }}
                    }}
                }}
                if (m_tile + 1u < m_tiles_dn) BARRIER();
            }}
        }}
        // Wait for all 4 WGs of group gid to finish reading h_slot[gid] before reusing it!
        if (tid == 0u) {{
            __attribute__((address_space(1))) u32 * gs = ctr + 16u + gid * 8u;
            const u32 target = (iter + 1u) * 4u;
            __atomic_fetch_add(&gs[5u], 1u, __ATOMIC_RELEASE);
            #pragma clang loop unroll(disable)
            while (__atomic_load_n(&gs[5u], __ATOMIC_RELAXED) < target) {{ __builtin_amdgcn_s_sleep(1); }}
            __atomic_thread_fence(__ATOMIC_ACQUIRE);
        }}
        BARRIER();
    }}
    #undef MG4_LD_FB_
    #undef MG4_LOAD_W_CM_
    #undef MG4_COMPUTE_
    #undef MG4_PREFETCH_Q_K2_
    #undef MG4_WRITE_Q_K2_
    #undef MG4_READ_Q_K2_
    if (tid == 0u) {{
        __atomic_thread_fence(__ATOMIC_RELEASE);
        if (__atomic_fetch_add(&ctr[1], 1u, __ATOMIC_ACQ_REL) == n_wgs - 1u) {{
            const u32 n_grps = uni_u32_(n_wgs >> 2);
            for (u32 g_ = 0u; g_ < n_grps; ++g_) {{
                __attribute__((address_space(1))) u32 * gst = ctr + 16u + g_ * 8u;
                __atomic_store_n(&gst[0u], 0u, __ATOMIC_RELAXED);
                __atomic_store_n(&gst[1u], 0u, __ATOMIC_RELAXED);
                __atomic_store_n(&gst[4u], 0u, __ATOMIC_RELAXED);
                __atomic_store_n(&gst[5u], 0u, __ATOMIC_RELAXED);
            }}
            __atomic_store_n(&ctr[0], 0u, __ATOMIC_RELAXED);
            __atomic_store_n(&ctr[1], 0u, __ATOMIC_RELAXED);
        }}
    }}
"""
        for _i, _nm in enumerate(("up_nb2", "dn_nb2", "b_nb1", "b_nb2", "p_nb1", "p_nb2",
                                  "c_nb0", "c_nb1", "bd_nb1", "sa_nb0", "sa_nb1")):
            g_body = re.sub(rf"\b{_nm}\b", f"gp_[{_i}]", g_body)
        for _i, _nm in enumerate(("n_up", "k_up", "n_dn", "b_ne1", "n_wgs", "flags", "sa_mode")):
            g_body = re.sub(rf"\b{_nm}\b", f"gpu_[{22 + _i}]", g_body)
        return emit_kernel(kname, params, g_body,
                           "amdgpu_flat_work_group_size(256, 256), amdgpu_waves_per_eu(8, 8)")

    out.append(_emit_moe_regw_64_grp4_cm_mxfp4(False, 0))
    out.append(_emit_moe_regw_64_grp4_cm_mxfp4(True, 0))
    out.append(_emit_moe_regw_64_grp4_cm_mxfp4(True, 2))
    out.append(_emit_moe_regw_64_grp4_cm_mxfp4(True, 3))
    out.append(_emit_moe_regw_64_grp4_cm_mxfp4(True, 4))
    out.append(_emit_moe_regw_64_grp4_cm_mxfp4(True, 5))
    out.append(_emit_moe_regw_64_grp4_cm_mxfp4(True, 2, True))
    out.append(_emit_moe_regw_64_grp4_cm_mxfp4(True, 3, True))
    out.append(_emit_moe_regw_64_grp4_cm_mxfp4(True, 4, True))
    out.append(_emit_moe_regw_64_grp4_cm_mxfp4(True, 5, True))


    # Decode M=1 ReLU^2 sparse DOWN on K2-CM MXFP4 ([k/64][kb][o][n] + E2/E3/E3S/raw e_plane):
    # - 0 extra VRAM, 64 rows/WG x 8 waves x n_slots WGs (100% coalesced 64B cache lines!)
    # - NT loads grouped by 8 + exact v_perm_b32/v_fma_mix_f32 -> 390-515 GB/s eff on gfx1151!
    # - Deterministic 2nd-pass reduce over n_slots (0 atomics, 100% bit-exact!)
    k2_m1_dn_body = r"""
    __attribute__((address_space(3), aligned(16))) static float lds_red[8 * 64];
    const u32 tid   = LID_X();
    const u32 lane  = tid & 31u;
    const u32 wid   = uni_u32_(tid >> 5);
    const u32 r0    = uni_u32_(WG_X() * 64u) + lane * 2u;
    const u32 sl    = uni_u32_(WG_Y());
    const bool r_ok = (r0 + 1u < n);
    float a0 = 0.0f, a1 = 0.0f;
    i32 expert = -1;
    if (sl < n_slots) {
        expert = (i32)uni_u32_((u32)(*(const __attribute__((address_space(1))) i32 *)((moe_cptr_t)ids + (u64)sl * ids_nb0)));
    }
    if (expert >= 0) {
        const u32 cm_em = uni_u32_((kfd_slc >> 1) & 7u);
        const u32 stages = uni_u32_(k >> 6);
        const u32 nb = uni_u32_(k >> 5);
        const u32 n2 = uni_u32_(n >> 1);
        const u64 q_st_stride = (u64)n * 32ULL;
        const u64 e_plane_off = (u64)stages * q_st_stride;
        const u64 e_st_stride = (u64)n * 2ULL;
        const u64 e_stride = (u64)n * 4ULL;
        const u64 esc_plane_off = e_plane_off + (u64)(stages >> 2) * e_stride;
        moe_cptr_t a_base = as + (u64)(u32)expert * a_nb2;
        moe_cptr_t e_base = a_base + e_plane_off;
        moe_cptr_t esc_base = a_base + esc_plane_off;
        moe_cf32p_t bf = (moe_cf32p_t)(b + (u64)((b_ne1 == 1u) ? 0u : (sl % b_ne1)) * b_nb1);
        #pragma clang loop unroll(disable)
        for (u32 bi = wid; bi < nb; bi += 8u) {
            moe_cf32p_t hb = bf + (u64)bi * 32u;
            float v0 = (lane < 16u) ? hb[lane] : 0.0f;
            float v1 = (lane < 16u) ? hb[lane + 16u] : 0.0f;
            u32 m = __builtin_amdgcn_ballot_w32(v0 != 0.0f || v1 != 0.0f) & 0xffffu;
            if (m == 0u) continue;
            if (r_ok) {
                /* Overlap exponent (ep) DRAM loads with qb weight loads & FP4 decode/FMA loop! */
                u32 pk0 = 0u, pk1 = 0u, e0_raw = 0u, e1_raw = 0u, e_sh = 0u, e_b_in = 0u;
                if (cm_em == 0u) {
                    const u32 st = bi >> 1, kb = bi & 1u;
                    e0_raw = (u32)(*(const __attribute__((address_space(1))) u8 *)(e_base + (u64)st * e_st_stride + (u64)(r0 + 0u) * 2u + kb));
                    e1_raw = (u32)(*(const __attribute__((address_space(1))) u8 *)(e_base + (u64)st * e_st_stride + (u64)(r0 + 1u) * 2u + kb));
                } else if (cm_em == 5u) {
                    u32 gi = bi >> 3, b_in = bi & 7u;
                    e0_raw = (u32)(*(const __attribute__((address_space(1))) u8 *)(e_base + (u64)gi * (e_stride * 2u) + (u64)(r0 + 0u) * 8u + b_in));
                    e1_raw = (u32)(*(const __attribute__((address_space(1))) u8 *)(e_base + (u64)gi * (e_stride * 2u) + (u64)(r0 + 1u) * 8u + b_in));
                } else if (cm_em == 2u) {
                    u32 gi = bi / 12u;
                    e_sh = 8u + 2u * (bi - gi * 12u);
                    const u32 * ep = (const u32 *)(e_base + (u64)gi * e_stride + (u64)r0 * 4u);
                    pk0 = __builtin_nontemporal_load(ep);
                    pk1 = __builtin_nontemporal_load(ep + 1);
                } else {
                    u32 gi = bi >> 3;
                    e_b_in = bi & 7u;
                    e_sh = 8u + 3u * e_b_in;
                    const u32 * ep = (const u32 *)(e_base + (u64)gi * e_stride + (u64)r0 * 4u);
                    pk0 = __builtin_nontemporal_load(ep);
                    pk1 = __builtin_nontemporal_load(ep + 1);
                }
                const u32 st = bi >> 1, kb = bi & 1u;
                const u16 * __restrict__ qb = (const u16 *)(a_base + (u64)st * q_st_stride + (kb ? ((u64)n * 16ULL) : 0ULL) + r0);
                float b0 = 0.0f, b1 = 0.0f;
                while (m) {
                    u32 os[8];
                    int cnt = 0;
                    #pragma unroll
                    for (int j = 0; j < 8; ++j) if (m) { os[cnt++] = (u32)__builtin_ctz(m); m &= m - 1u; }
                    u16 qs[8];
                    #pragma unroll
                    for (int j = 0; j < 8; ++j) if (j < cnt) qs[j] = __builtin_nontemporal_load(&qb[(u64)os[j] * n2]);
                    __builtin_amdgcn_sched_barrier(0);
                    #pragma unroll
                    for (int j = 0; j < 8; ++j) if (j < cnt) {
                        float hv0 = __builtin_bit_cast(float, __builtin_amdgcn_readlane(__builtin_bit_cast(int, v0), (int)os[j]));
                        float hv1 = __builtin_bit_cast(float, __builtin_amdgcn_readlane(__builtin_bit_cast(int, v1), (int)os[j]));
                        u32 w = (u32)qs[j];
                        if (hv0 != 0.0f) {
                            u32 hi4 = __builtin_amdgcn_perm(0x4a484644u, 0x42403c00u, w & 0x0707u) | ((w & 0x0808u) << 4);
                            u32 h01 = __builtin_amdgcn_perm(0u, hi4, 0x010c000cu);
                            b0 = moe_fma_mix_lo_(h01, hv0, b0);
                            b1 = moe_fma_mix_hi_(h01, hv0, b1);
                        }
                        if (hv1 != 0.0f) {
                            u32 hi4 = __builtin_amdgcn_perm(0x4a484644u, 0x42403c00u, (w >> 4) & 0x0707u) | (w & 0x8080u);
                            u32 h01 = __builtin_amdgcn_perm(0u, hi4, 0x010c000cu);
                            b0 = moe_fma_mix_lo_(h01, hv1, b0);
                            b1 = moe_fma_mix_hi_(h01, hv1, b1);
                        }
                    }
                }
                u32 e0_v, e1_v;
                if (cm_em == 0u || cm_em == 5u) {
                    e0_v = e0_raw;
                    e1_v = e1_raw;
                } else if (cm_em == 2u) {
                    e0_v = (pk0 & 0xffu) + ((pk0 >> e_sh) & 3u);
                    e1_v = (pk1 & 0xffu) + ((pk1 >> e_sh) & 3u);
                } else if (cm_em == 3u) {
                    e0_v = (pk0 & 0xffu) + ((pk0 >> e_sh) & 7u);
                    e1_v = (pk1 & 0xffu) + ((pk1 >> e_sh) & 7u);
                } else {
                    u32 bs0 = pk0 & 0xffu, bs1 = pk1 & 0xffu;
                    e0_v = __builtin_expect(bs0 == 0xffu, 0) ? (u32)(*(const __attribute__((address_space(1))) u8 *)(esc_base + (u64)(pk0 >> 8) * 8u + e_b_in)) : (bs0 + ((pk0 >> e_sh) & 7u));
                    e1_v = __builtin_expect(bs1 == 0xffu, 0) ? (u32)(*(const __attribute__((address_space(1))) u8 *)(esc_base + (u64)(pk1 >> 8) * 8u + e_b_in)) : (bs1 + ((pk1 >> e_sh) & 7u));
                }
                float s0 = e8m0_half((u8)e0_v), s1 = e8m0_half((u8)e1_v);
                a0 += s0 * b0;
                a1 += s1 * b1;
            }
        }
    }
    lds_red[wid * 64u + lane * 2u + 0u] = a0;
    lds_red[wid * 64u + lane * 2u + 1u] = a1;
    BARRIER();
    if (wid == 0u && sl < n_slots && r_ok) {
        float t0 = a0, t1 = a1;
        #pragma unroll
        for (u32 w = 1u; w < 8u; ++w) {
            t0 += lds_red[w * 64u + lane * 2u + 0u];
            t1 += lds_red[w * 64u + lane * 2u + 1u];
        }
        float pr = probs ? probs[sl] : 1.0f;
        float ps0 = pr, ps1 = pr;
        if (expert >= 0 && scale_as && sa_mode != 0u) {
            ps0 = pr * moe_load_sa_(scale_as, sa_mode, (u32)expert, r0 + 0u, sa_nb0, sa_nb1);
            ps1 = pr * moe_load_sa_(scale_as, sa_mode, (u32)expert, r0 + 1u, sa_nb0, sa_nb1);
        }
        float o0 = ps0 * t0, o1 = ps1 * t1;
        if (expert >= 0 && bd) {
            o0 += pr * (*(moe_cf32p_t)(bd + (u64)(u32)expert * bd_nb1 + (u64)(r0 + 0u) * 4u));
            o1 += pr * (*(moe_cf32p_t)(bd + (u64)(u32)expert * bd_nb1 + (u64)(r0 + 1u) * 4u));
        }
        if (probs) {
            *(moe_f32p_t)(c + ((u64)sl * n + r0 + 0u) * 4u) = o0;
            *(moe_f32p_t)(c + ((u64)sl * n + r0 + 1u) * 4u) = o1;
        } else {
            const u64 s_off = (u64)sl * bd_nb1;
            *(moe_f32p_t)(c + s_off + (u64)(r0 + 0u) * c_nb0) = o0;
            *(moe_f32p_t)(c + s_off + (u64)(r0 + 1u) * c_nb0) = o1;
        }
    }
"""
    out.append(emit_kernel("k_moe_down_wsum_m1_k2_mxfp4", core_dn_m1_params + ["u32 kfd_slc"], k2_m1_dn_body,
                           "amdgpu_flat_work_group_size(256, 256), amdgpu_waves_per_eu(8, 16)"))

    k2_red_body = r"""
    const u32 r = uni_u32_(WG_X() * 256u) + LID_X();
    if (r >= n) return;
    float s = 0.0f;
    for (u32 sl = 0u; sl < n_slots; ++sl) {
        s += part[(u64)sl * n + r];
    }
    *(moe_f32p_t)(c + (u64)r * c_nb0) = s;
"""
    out.append(emit_kernel("k_moe_down_wsum_m1_k2_red",
                           ["const float * part", "moe_ptr_t c", "u32 n", "u32 n_slots", "u64 c_nb0"],
                           k2_red_body,
                           "amdgpu_flat_work_group_size(256, 256)"))

    # Decode/Verify M=2..16 expert-grouped ReLU^2 union-skip DOWN on K2-CM MXFP4:
    # - Reuses w9a_ensure_moe_tasks (tasks_buf: cnt=1..4 (tok, slot) pairs sharing expert)
    # - Reads each expert weight & E8M0 scale ONCE per task, skips pairs where ALL cnt tokens are 0
    # - Writes deterministically to part[(tok * n_slots + slot) * n + r] (0 atomics, 1 barrier total!)
    k2_u4_dn_body = r"""
    __attribute__((address_space(3), aligned(16))) static float lds_red[4][8 * 64];
    const u32 tid   = LID_X();
    const u32 lane  = tid & 31u;
    const u32 wid   = uni_u32_(tid >> 5);
    const u32 r0    = uni_u32_(WG_X() * 64u) + lane * 2u;
    const u32 u     = uni_u32_(WG_Y());
    const bool r_ok = (r0 + 1u < n);
    const u32 n_valid = uni_u32_(tasks_buf[1]);
    if (u >= n_valid) return;
    const u32 tbase  = 4u + u * 6u;
    const i32 expert = (i32)uni_u32_(tasks_buf[tbase + 0u]);
    const u32 cnt    = uni_u32_(tasks_buf[tbase + 1u]);
    u32 pk_ts[4];
    pk_ts[0] = uni_u32_(tasks_buf[tbase + 2u]);
    pk_ts[1] = (cnt > 1u) ? uni_u32_(tasks_buf[tbase + 3u]) : pk_ts[0];
    pk_ts[2] = (cnt > 2u) ? uni_u32_(tasks_buf[tbase + 4u]) : pk_ts[0];
    pk_ts[3] = (cnt > 3u) ? uni_u32_(tasks_buf[tbase + 5u]) : pk_ts[0];
    if (expert < 0) {
        if (wid == 0u && r_ok) {
            #pragma unroll
            for (u32 t = 0u; t < 4u; ++t) {
                if (t < cnt) {
                    u32 tok = pk_ts[t] >> 16, sl = pk_ts[t] & 0xffffu;
                    u64 off = ((u64)(tok * n_slots + sl) * n + r0) * 4ULL;
                    *(moe_f32p_t)(c + off + 0u) = 0.0f;
                    *(moe_f32p_t)(c + off + 4u) = 0.0f;
                }
            }
        }
        return;
    }
    float a0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float a1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    {
        const u32 cm_em = uni_u32_((kfd_slc >> 1) & 7u);
        const u32 stages = uni_u32_(k >> 6);
        const u32 nb = uni_u32_(k >> 5);
        const u32 n2 = uni_u32_(n >> 1);
        const u64 q_st_stride = (u64)n * 32ULL;
        const u64 e_plane_off = (u64)stages * q_st_stride;
        const u64 e_st_stride = (u64)n * 2ULL;
        const u64 e_stride = (u64)n * 4ULL;
        const u64 esc_plane_off = e_plane_off + (u64)(stages >> 2) * e_stride;
        moe_cptr_t a_base = as + (u64)(u32)expert * a_nb2;
        moe_cptr_t e_base = a_base + e_plane_off;
        moe_cptr_t esc_base = a_base + esc_plane_off;
        moe_cf32p_t bf[4];
        #pragma unroll
        for (u32 t = 0u; t < 4u; ++t) {
            u32 tok = pk_ts[t] >> 16, sl = pk_ts[t] & 0xffffu;
            bf[t] = (moe_cf32p_t)(b + (u64)((b_ne1 == 1u) ? 0u : (sl % b_ne1)) * b_nb1 + (u64)tok * b_nb2);
        }
        if (cnt == 1u) {
            moe_cf32p_t bf0 = bf[0];
            #pragma clang loop unroll(disable)
            for (u32 bi = wid; bi < nb; bi += 8u) {
                moe_cf32p_t hb = bf0 + (u64)bi * 32u;
                float v0 = (lane < 16u) ? hb[lane] : 0.0f;
                float v1 = (lane < 16u) ? hb[lane + 16u] : 0.0f;
                u32 mm = __builtin_amdgcn_ballot_w32(v0 != 0.0f || v1 != 0.0f) & 0xffffu;
                if (mm == 0u) continue;
                if (r_ok) {
                    u32 e0_v, e1_v;
                    if (cm_em == 0u) {
                        const u32 st = bi >> 1, kb = bi & 1u;
                        e0_v = (u32)(*(const __attribute__((address_space(1))) u8 *)(e_base + (u64)st * e_st_stride + (u64)(r0 + 0u) * 2u + kb));
                        e1_v = (u32)(*(const __attribute__((address_space(1))) u8 *)(e_base + (u64)st * e_st_stride + (u64)(r0 + 1u) * 2u + kb));
                    } else if (cm_em == 5u) {
                        u32 gi = bi >> 3, b_in = bi & 7u;
                        e0_v = (u32)(*(const __attribute__((address_space(1))) u8 *)(e_base + (u64)gi * (e_stride * 2u) + (u64)(r0 + 0u) * 8u + b_in));
                        e1_v = (u32)(*(const __attribute__((address_space(1))) u8 *)(e_base + (u64)gi * (e_stride * 2u) + (u64)(r0 + 1u) * 8u + b_in));
                    } else if (cm_em == 2u) {
                        u32 gi = bi / 12u;
                        u32 sh = 8u + 2u * (bi - gi * 12u);
                        const u32 * ep = (const u32 *)(e_base + (u64)gi * e_stride + (u64)r0 * 4u);
                        u32 pk0 = __builtin_nontemporal_load(ep);
                        u32 pk1 = __builtin_nontemporal_load(ep + 1);
                        e0_v = (pk0 & 0xffu) + ((pk0 >> sh) & 3u);
                        e1_v = (pk1 & 0xffu) + ((pk1 >> sh) & 3u);
                    } else if (cm_em == 3u) {
                        u32 gi = bi >> 3;
                        u32 sh = 8u + 3u * (bi & 7u);
                        const u32 * ep = (const u32 *)(e_base + (u64)gi * e_stride + (u64)r0 * 4u);
                        u32 pk0 = __builtin_nontemporal_load(ep);
                        u32 pk1 = __builtin_nontemporal_load(ep + 1);
                        e0_v = (pk0 & 0xffu) + ((pk0 >> sh) & 7u);
                        e1_v = (pk1 & 0xffu) + ((pk1 >> sh) & 7u);
                    } else {
                        u32 gi = bi >> 3;
                        u32 b_in = bi & 7u;
                        u32 sh = 8u + 3u * b_in;
                        const u32 * ep = (const u32 *)(e_base + (u64)gi * e_stride + (u64)r0 * 4u);
                        u32 pk0 = __builtin_nontemporal_load(ep);
                        u32 pk1 = __builtin_nontemporal_load(ep + 1);
                        u32 bs0 = pk0 & 0xffu, bs1 = pk1 & 0xffu;
                        e0_v = __builtin_expect(bs0 == 0xffu, 0) ? (u32)(*(const __attribute__((address_space(1))) u8 *)(esc_base + (u64)(pk0 >> 8) * 8u + b_in)) : (bs0 + ((pk0 >> sh) & 7u));
                        e1_v = __builtin_expect(bs1 == 0xffu, 0) ? (u32)(*(const __attribute__((address_space(1))) u8 *)(esc_base + (u64)(pk1 >> 8) * 8u + b_in)) : (bs1 + ((pk1 >> sh) & 7u));
                    }
                    float s0 = e8m0_half((u8)e0_v), s1 = e8m0_half((u8)e1_v);
                    const u32 st = bi >> 1, kb = bi & 1u;
                    const u16 * __restrict__ qb = (const u16 *)(a_base + (u64)st * q_st_stride + (kb ? ((u64)n * 16ULL) : 0ULL) + r0);
                    float b0 = 0.0f, b1 = 0.0f;
                    while (mm) {
                        u32 os[8];
                        int cnt_b = 0;
                        #pragma unroll
                        for (int j = 0; j < 8; ++j) if (mm) { os[cnt_b++] = (u32)__builtin_ctz(mm); mm &= mm - 1u; }
                        u16 qs[8];
                        #pragma unroll
                        for (int j = 0; j < 8; ++j) if (j < cnt_b) qs[j] = __builtin_nontemporal_load(&qb[(u64)os[j] * n2]);
                        #pragma unroll
                        for (int j = 0; j < 8; ++j) if (j < cnt_b) {
                            float hv0 = __builtin_bit_cast(float, __builtin_amdgcn_readlane(__builtin_bit_cast(int, v0), (int)os[j]));
                            float hv1 = __builtin_bit_cast(float, __builtin_amdgcn_readlane(__builtin_bit_cast(int, v1), (int)os[j]));
                            u32 w = (u32)qs[j];
                            if (hv0 != 0.0f) {
                                u32 hi4 = __builtin_amdgcn_perm(0x4a484644u, 0x42403c00u, w & 0x0707u) | ((w & 0x0808u) << 4);
                                u32 h01 = __builtin_amdgcn_perm(0u, hi4, 0x010c000cu);
                                b0 = moe_fma_mix_lo_(h01, hv0, b0);
                                b1 = moe_fma_mix_hi_(h01, hv0, b1);
                            }
                            if (hv1 != 0.0f) {
                                u32 hi4 = __builtin_amdgcn_perm(0x4a484644u, 0x42403c00u, (w >> 4) & 0x0707u) | (w & 0x8080u);
                                u32 h01 = __builtin_amdgcn_perm(0u, hi4, 0x010c000cu);
                                b0 = moe_fma_mix_lo_(h01, hv1, b0);
                                b1 = moe_fma_mix_hi_(h01, hv1, b1);
                            }
                        }
                    }
                    a0[0] += s0 * b0;
                    a1[0] += s1 * b1;
                }
            }
        } else {
            #pragma clang loop unroll(disable)
            for (u32 bi = wid; bi < nb; bi += 8u) {
                float v0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                float v1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                u32 m_un = 0u;
                #pragma unroll
                for (u32 t = 0u; t < 4u; ++t) {
                    if (t < cnt) {
                        moe_cf32p_t hb = bf[t] + (u64)bi * 32u;
                        float lv0 = (lane < 16u) ? hb[lane] : 0.0f;
                        float lv1 = (lane < 16u) ? hb[lane + 16u] : 0.0f;
                        v0[t] = lv0; v1[t] = lv1;
                        m_un |= __builtin_amdgcn_ballot_w32(lv0 != 0.0f || lv1 != 0.0f) & 0xffffu;
                    }
                }
                if (m_un == 0u) continue;
                if (r_ok) {
                    u32 e0_v, e1_v;
                    if (cm_em == 0u) {
                        const u32 st = bi >> 1, kb = bi & 1u;
                        e0_v = (u32)(*(const __attribute__((address_space(1))) u8 *)(e_base + (u64)st * e_st_stride + (u64)(r0 + 0u) * 2u + kb));
                        e1_v = (u32)(*(const __attribute__((address_space(1))) u8 *)(e_base + (u64)st * e_st_stride + (u64)(r0 + 1u) * 2u + kb));
                    } else if (cm_em == 5u) {
                        u32 gi = bi >> 3, b_in = bi & 7u;
                        e0_v = (u32)(*(const __attribute__((address_space(1))) u8 *)(e_base + (u64)gi * (e_stride * 2u) + (u64)(r0 + 0u) * 8u + b_in));
                        e1_v = (u32)(*(const __attribute__((address_space(1))) u8 *)(e_base + (u64)gi * (e_stride * 2u) + (u64)(r0 + 1u) * 8u + b_in));
                    } else if (cm_em == 2u) {
                        u32 gi = bi / 12u;
                        u32 sh = 8u + 2u * (bi - gi * 12u);
                        const u32 * ep = (const u32 *)(e_base + (u64)gi * e_stride + (u64)r0 * 4u);
                        u32 pk0 = __builtin_nontemporal_load(ep);
                        u32 pk1 = __builtin_nontemporal_load(ep + 1);
                        e0_v = (pk0 & 0xffu) + ((pk0 >> sh) & 3u);
                        e1_v = (pk1 & 0xffu) + ((pk1 >> sh) & 3u);
                    } else if (cm_em == 3u) {
                        u32 gi = bi >> 3;
                        u32 sh = 8u + 3u * (bi & 7u);
                        const u32 * ep = (const u32 *)(e_base + (u64)gi * e_stride + (u64)r0 * 4u);
                        u32 pk0 = __builtin_nontemporal_load(ep);
                        u32 pk1 = __builtin_nontemporal_load(ep + 1);
                        e0_v = (pk0 & 0xffu) + ((pk0 >> sh) & 7u);
                        e1_v = (pk1 & 0xffu) + ((pk1 >> sh) & 7u);
                    } else {
                        u32 gi = bi >> 3;
                        u32 b_in = bi & 7u;
                        u32 sh = 8u + 3u * b_in;
                        const u32 * ep = (const u32 *)(e_base + (u64)gi * e_stride + (u64)r0 * 4u);
                        u32 pk0 = __builtin_nontemporal_load(ep);
                        u32 pk1 = __builtin_nontemporal_load(ep + 1);
                        u32 bs0 = pk0 & 0xffu, bs1 = pk1 & 0xffu;
                        e0_v = __builtin_expect(bs0 == 0xffu, 0) ? (u32)(*(const __attribute__((address_space(1))) u8 *)(esc_base + (u64)(pk0 >> 8) * 8u + b_in)) : (bs0 + ((pk0 >> sh) & 7u));
                        e1_v = __builtin_expect(bs1 == 0xffu, 0) ? (u32)(*(const __attribute__((address_space(1))) u8 *)(esc_base + (u64)(pk1 >> 8) * 8u + b_in)) : (bs1 + ((pk1 >> sh) & 7u));
                    }
                    float s0 = e8m0_half((u8)e0_v), s1 = e8m0_half((u8)e1_v);
                    const u32 st = bi >> 1, kb = bi & 1u;
                    const u16 * __restrict__ qb = (const u16 *)(a_base + (u64)st * q_st_stride + (kb ? ((u64)n * 16ULL) : 0ULL) + r0);
                    float b0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                    float b1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                    while (m_un) {
                        u32 os[8];
                        int cnt_b = 0;
                        #pragma unroll
                        for (int j = 0; j < 8; ++j) if (m_un) { os[cnt_b++] = (u32)__builtin_ctz(m_un); m_un &= m_un - 1u; }
                        u16 qs[8];
                        #pragma unroll
                        for (int j = 0; j < 8; ++j) if (j < cnt_b) qs[j] = __builtin_nontemporal_load(&qb[(u64)os[j] * n2]);
                        #pragma unroll
                        for (int j = 0; j < 8; ++j) if (j < cnt_b) {
                            u32 w = (u32)qs[j];
                            float hv0[4], hv1[4];
                            bool any0 = false, any1 = false;
                            #pragma unroll
                            for (u32 t = 0u; t < 4u; ++t) {
                                if (t < cnt) {
                                    hv0[t] = __builtin_bit_cast(float, __builtin_amdgcn_readlane(__builtin_bit_cast(int, v0[t]), (int)os[j]));
                                    hv1[t] = __builtin_bit_cast(float, __builtin_amdgcn_readlane(__builtin_bit_cast(int, v1[t]), (int)os[j]));
                                    any0 = any0 || (hv0[t] != 0.0f);
                                    any1 = any1 || (hv1[t] != 0.0f);
                                }
                            }
                            if (any0) {
                                u32 hi4 = __builtin_amdgcn_perm(0x4a484644u, 0x42403c00u, w & 0x0707u) | ((w & 0x0808u) << 4);
                                u32 h01 = __builtin_amdgcn_perm(0u, hi4, 0x010c000cu);
                                #pragma unroll
                                for (u32 t = 0u; t < 4u; ++t) {
                                    if (t < cnt && hv0[t] != 0.0f) {
                                        b0[t] = moe_fma_mix_lo_(h01, hv0[t], b0[t]);
                                        b1[t] = moe_fma_mix_hi_(h01, hv0[t], b1[t]);
                                    }
                                }
                            }
                            if (any1) {
                                u32 hi4 = __builtin_amdgcn_perm(0x4a484644u, 0x42403c00u, (w >> 4) & 0x0707u) | (w & 0x8080u);
                                u32 h01 = __builtin_amdgcn_perm(0u, hi4, 0x010c000cu);
                                #pragma unroll
                                for (u32 t = 0u; t < 4u; ++t) {
                                    if (t < cnt && hv1[t] != 0.0f) {
                                        b0[t] = moe_fma_mix_lo_(h01, hv1[t], b0[t]);
                                        b1[t] = moe_fma_mix_hi_(h01, hv1[t], b1[t]);
                                    }
                                }
                            }
                        }
                    }
                    #pragma unroll
                    for (u32 t = 0u; t < 4u; ++t) {
                        if (t < cnt) { a0[t] += s0 * b0[t]; a1[t] += s1 * b1[t]; }
                    }
                }
            }
        }
    }
    #pragma unroll
    for (u32 t = 0u; t < 4u; ++t) {
        if (t < cnt) {
            lds_red[t][wid * 64u + lane * 2u + 0u] = a0[t];
            lds_red[t][wid * 64u + lane * 2u + 1u] = a1[t];
        }
    }
    BARRIER();
    if (wid == 0u && r_ok) {
        float sa0 = 1.0f, sa1 = 1.0f;
        if (scale_as && sa_mode != 0u) {
            sa0 = moe_load_sa_(scale_as, sa_mode, (u32)expert, r0 + 0u, sa_nb0, sa_nb1);
            sa1 = moe_load_sa_(scale_as, sa_mode, (u32)expert, r0 + 1u, sa_nb0, sa_nb1);
        }
        float bd0 = 0.0f, bd1 = 0.0f;
        if (bd) {
            bd0 = *(moe_cf32p_t)(bd + (u64)(u32)expert * bd_nb1 + (u64)(r0 + 0u) * 4u);
            bd1 = *(moe_cf32p_t)(bd + (u64)(u32)expert * bd_nb1 + (u64)(r0 + 1u) * 4u);
        }
        #pragma unroll
        for (u32 t = 0u; t < 4u; ++t) {
            if (t < cnt) {
                float t0 = a0[t], t1 = a1[t];
                #pragma unroll
                for (u32 w = 1u; w < 8u; ++w) {
                    t0 += lds_red[t][w * 64u + lane * 2u + 0u];
                    t1 += lds_red[t][w * 64u + lane * 2u + 1u];
                }
                u32 tok = pk_ts[t] >> 16, sl = pk_ts[t] & 0xffffu;
                float pr = *(moe_cf32p_t)(probs + (u64)sl * p_nb1 + (u64)tok * p_nb2);
                u64 off = ((u64)(tok * n_slots + sl) * n + r0) * 4ULL;
                *(moe_f32p_t)(c + off + 0u) = pr * (sa0 * t0 + bd0);
                *(moe_f32p_t)(c + off + 4u) = pr * (sa1 * t1 + bd1);
            }
        }
    }
"""
    k2_u4_params = [
        "moe_cptr_t as", "moe_cptr_t b", "moe_cptr_t probs", "moe_ptr_t c",
        "moe_cu32p_t tasks_buf", "moe_cptr_t bd", "moe_cptr_t scale_as",
        "u32 n", "u32 k", "u32 n_slots", "u32 b_ne1", "u32 sa_mode",
        "u64 a_nb2", "u64 b_nb1", "u64 b_nb2",
        "u64 p_nb1", "u64 p_nb2",
        "u64 bd_nb1", "u64 sa_nb0", "u64 sa_nb1",
        "u32 kfd_slc",
    ]
    out.append(emit_kernel("k_moe_down_wsum_u4_k2_mxfp4", k2_u4_params, k2_u4_dn_body,
                           "amdgpu_flat_work_group_size(256, 256), amdgpu_waves_per_eu(8, 16)"))

    k2_u4_red_body = r"""
    const u32 r = uni_u32_(WG_X() * 256u) + LID_X();
    const u32 tok = uni_u32_(WG_Y());
    if (r >= n) return;
    const float * p = part + (u64)(tok * n_slots) * n;
    float s = 0.0f;
    for (u32 sl = 0u; sl < n_slots; ++sl) {
        s += p[(u64)sl * n + r];
    }
    *(moe_f32p_t)(c + (u64)tok * c_nb1 + (u64)r * c_nb0) = s;
"""
    out.append(emit_kernel("k_moe_down_wsum_u4_k2_red",
                           ["const float * part", "moe_ptr_t c", "u32 n", "u32 n_slots", "u64 c_nb0", "u64 c_nb1"],
                           k2_u4_red_body,
                           "amdgpu_flat_work_group_size(256, 256)"))

    # Decode M=1 DOWN+WSUM directly on CM64/E2/E3 MXFP4:
    # - 8 rows/WG -> 96 WGs for n=768 (ALL 40 CUs saturated, ZERO atomics!)
    # - 8 lanes/sub = 8 consecutive rows * 16 B = 128 B (2 FULL 64 B cache lines, 100% coalesced!)
    # - sub = tid >> 3 (0..7) = 4 stages x 2 kb slices in parallel -> 1 E3 u32 load/4 stages!
    # - 2-stage vmcnt software pipeline (overlap q_next + e_next DRAM loads with dot4_curr)
    # - Branch-free hot inner loop with tight VGPR live range (b loaded in 4 tiny halves, NO serial nz stall!)
    cm_m1_dn_body = r"""
    __attribute__((address_space(3), aligned(16))) static float lds_red[64];
    const u32 tid   = LID_X();
    const u32 r_loc = tid & 7u;
    const u32 sub   = tid >> 3;
    const u32 row   = uni_u32_(WG_X() * 8u) + r_loc;
    const u32 sl_lo = probs ? 0u : uni_u32_(WG_Y());
    const u32 sl_hi = probs ? n_slots : (sl_lo + 1u);
    if (!probs && sl_lo >= n_slots) return;
    const bool r_ok = (row < n);
    const u32 row_ld = r_ok ? row : (n - 1u);
    const u32 cm_em = uni_u32_((kfd_slc >> 1) & 7u);
    const u32 stages = uni_u32_(k >> 6);
    const u32 q_st_stride = uni_u32_(n * 32u);
    const u64 q1_off = (u64)n * 16u;
    const u64 e_plane_off = (u64)stages * (u64)q_st_stride;
    const u32 e_st_stride = uni_u32_(n * 2u);
    const u32 e2_stride = uni_u32_(n * 4u);
    const u64 esc_plane_off = e_plane_off + (u64)(stages >> 2) * (u64)e2_stride;
    const u32 st_off = sub >> 1;
    const u32 kb = sub & 1u;
    const u32 e3_sh = 8u + 6u * st_off + 3u * kb;
    const u64 q_sub_off = (u64)st_off * (u64)q_st_stride + (kb ? q1_off : 0ULL);
    const u64 b_sub_off = (u64)st_off * 64u + (u64)kb * 32u;
    const u64 q_step4 = (u64)4u * (u64)q_st_stride;
    const u32 n_full = (stages > st_off) ? (((stages - 1u - st_off) >> 2) + 1u) : 0u;
    float tot = 0.0f;
    #define CM_LD_E_(ST0_, DST_E_) do { \
        if (cm_em == 0u) { \
            (DST_E_) = (u32)(*(const __attribute__((address_space(1))) u8 *)(e_ptr + (u64)((ST0_) + st_off) * (u64)e_st_stride + kb)); \
        } else if (cm_em == 5u) { \
            (DST_E_) = (u32)(*(const __attribute__((address_space(1))) u8 *)(e_ptr + (u64)((ST0_) >> 2) * (u64)(e2_stride * 2u) + (u64)(st_off * 2u + kb))); \
        } else if (cm_em == 2u) { \
            u32 _bi = ((ST0_) + st_off) * 2u + kb; \
            u32 _gi = _bi / 12u; \
            u32 _s0 = 8u + 2u * (_bi - _gi * 12u); \
            u32 _pk = *(const __attribute__((address_space(1))) u32_u *)(e_ptr + (u64)_gi * (u64)e2_stride); \
            (DST_E_) = (_pk & 0xffu) + ((_pk >> _s0) & 3u); \
        } else if (cm_em == 3u) { \
            u32 _pk = *(const __attribute__((address_space(1))) u32_u *)(e_ptr + (u64)((ST0_) >> 2) * (u64)e2_stride); \
            (DST_E_) = (_pk & 0xffu) + ((_pk >> e3_sh) & 7u); \
        } else { \
            u32 _pk = *(const __attribute__((address_space(1))) u32_u *)(e_ptr + (u64)((ST0_) >> 2) * (u64)e2_stride); \
            u32 _bs = _pk & 0xffu; \
            if (__builtin_expect(_bs == 0xffu, 0)) { \
                (DST_E_) = (u32)(*(const __attribute__((address_space(1))) u8 *)(esc_base + (u64)(_pk >> 8) * 8u + (u64)(st_off * 2u + kb))); \
            } else { \
                (DST_E_) = _bs + ((_pk >> e3_sh) & 7u); \
            } \
        } \
    } while (0)
    #define CM_DOT_(Q_, E_, BP_) do { \
        float _s0 = 0.0f, _s1 = 0.0f; \
        f32x4 _bl, _bh; \
        _bl = *(moe_cf32x4p_t)((BP_) +  0u); _bh = *(moe_cf32x4p_t)((BP_) + 16u); \
        moe_fp4_dot4_lo_((Q_)[0], _bl, &_s0, &_s1); moe_fp4_dot4_hi_((Q_)[0], _bh, &_s0, &_s1); \
        _bl = *(moe_cf32x4p_t)((BP_) +  4u); _bh = *(moe_cf32x4p_t)((BP_) + 20u); \
        moe_fp4_dot4_lo_((Q_)[1], _bl, &_s0, &_s1); moe_fp4_dot4_hi_((Q_)[1], _bh, &_s0, &_s1); \
        _bl = *(moe_cf32x4p_t)((BP_) +  8u); _bh = *(moe_cf32x4p_t)((BP_) + 24u); \
        moe_fp4_dot4_lo_((Q_)[2], _bl, &_s0, &_s1); moe_fp4_dot4_hi_((Q_)[2], _bh, &_s0, &_s1); \
        _bl = *(moe_cf32x4p_t)((BP_) + 12u); _bh = *(moe_cf32x4p_t)((BP_) + 28u); \
        moe_fp4_dot4_lo_((Q_)[3], _bl, &_s0, &_s1); moe_fp4_dot4_hi_((Q_)[3], _bh, &_s0, &_s1); \
        acc += e8m0_half((u8)(E_)) * (_s0 + _s1); \
    } while (0)
    #pragma clang loop unroll(disable)
    for (u32 sl = sl_lo; sl < sl_hi; ++sl) {
        i32 expert = (i32)uni_u32_((u32)(*(const __attribute__((address_space(1))) i32 *)((moe_cptr_t)ids + (u64)sl * ids_nb0)));
        if (expert < 0) continue;
        float pr = probs ? probs[sl] : 1.0f;
        moe_cptr_t a_base = as + (u64)(u32)expert * a_nb2;
        moe_cptr_t q_ptr = a_base + (u64)row_ld * 16u + q_sub_off;
        moe_cptr_t e_ptr = a_base + e_plane_off + (u64)row_ld * ((cm_em == 0u) ? 2u : ((cm_em == 5u) ? 8u : 4u));
        moe_cptr_t esc_base = a_base + esc_plane_off;
        moe_cf32p_t bf = (moe_cf32p_t)(b + (u64)((b_ne1 == 1u) ? 0u : (sl % b_ne1)) * b_nb1) + b_sub_off;
        float acc = 0.0f;
        if (n_full > 0u) {
            u32x4 q_c = *(const __attribute__((address_space(1))) u32x4 *)q_ptr;
            u32 e_c;
            CM_LD_E_(0u, e_c);
            q_ptr += q_step4;
            moe_cf32p_t bp = bf;
            #pragma clang loop unroll(disable)
            for (u32 it = 1u; it < n_full; ++it) {
                u32x4 q_n = *(const __attribute__((address_space(1))) u32x4 *)q_ptr;
                u32 e_n;
                CM_LD_E_(it * 4u, e_n);
                __builtin_amdgcn_sched_barrier(0);
                CM_DOT_(q_c, e_c, bp);
                q_c = q_n;
                e_c = e_n;
                q_ptr += q_step4;
                bp += 256u;
            }
            CM_DOT_(q_c, e_c, bp);
        }
        float ps = pr;
        if (scale_as && sa_mode != 0u) ps = pr * moe_load_sa_(scale_as, sa_mode, (u32)expert, row_ld, sa_nb0, sa_nb1);
        tot += ps * acc;
        if (bd && sub == 0u) tot += pr * (*(moe_cf32p_t)(bd + (u64)(u32)expert * bd_nb1 + (u64)row_ld * 4u));
    }
    #undef CM_DOT_
    #undef CM_LD_E_
    lds_red[sub * 8u + r_loc] = tot;
    BARRIER();
    if (sub == 0u && r_ok) {
        float sum = (((lds_red[0u + r_loc] + lds_red[8u + r_loc]) + (lds_red[16u + r_loc] + lds_red[24u + r_loc]))
                  +  ((lds_red[32u + r_loc] + lds_red[40u + r_loc]) + (lds_red[48u + r_loc] + lds_red[56u + r_loc])));
        const u64 s_off = probs ? 0ULL : ((u64)sl_lo * bd_nb1);
        *(moe_f32p_t)(c + s_off + (u64)row * c_nb0) = sum;
    }
"""
    out.append(emit_kernel("k_moe_down_wsum_m1_cm_mxfp4", core_dn_m1_params + ["u32 kfd_slc"], cm_m1_dn_body, occ_64_w12))

    # Small-batch M=2..8 expert-dedup DOWN+WSUM directly on CM64/E2/E3 MXFP4:
    # - Exact same signature as k_moe_down_wsum_m4_mxfp4 (drop-in dispatch swap!).
    # - 8 rows/WG (bx=64, r_loc=tid&7, sub=tid>>3) -> 128 B coalesced bursts, 4 stages x 2 kb slices.
    # - Loads each CM64 weight row (q_c, e_c) ONCE per expert task and reuses across all cnt (1..4) tokens.
    # - Keeps b base pointers in uniform SGPRs + 1 KiB LDS (lds_red[4][64]) -> 0 VGPR/SGPR spills at w12,16!
    # - Exact e8m0_half() + v_fma_mix_f32 (full FP32 activations, bit-exact with m1_cm_mxfp4 order!).
    # - Handles cm_em = 0, 2, 3, 4 (E3S), 5 (ER4), scale_as (sa_mode=0..3), bd bias, probs, and !probs (act_op in kfd_slc[10:8]).
    # - Deterministic balanced-tree LDS reduction over sub=0..7 (ZERO atomics!).
    cm_m4_dn_body = r"""
    if (n == 0u) return;
    __attribute__((address_space(3), aligned(16))) static float lds_red[4][64];
    const u32 tid   = LID_X();
    const u32 r_loc = tid & 7u;
    const u32 sub   = tid >> 3;
    const u32 row   = uni_u32_(WG_X() * 8u) + r_loc;
    const bool r_ok = (row < n);
    const u32 row_ld = r_ok ? row : (n - 1u);
    const u32 n_valid = uni_u32_(tasks_buf[1]);
    const u32 u_lo = probs ? 0u : uni_u32_(WG_Y());
    const u32 u_hi = probs ? n_valid : (u_lo + 1u);
    if (!probs && u_lo >= uni_u32_(tasks_buf[0])) return;
    const u32 cm_em = uni_u32_((kfd_slc >> 1) & 7u);
    const u32 stages = uni_u32_(k >> 6);
    const u32 st_off = sub >> 1;
    const u32 kb = sub & 1u;
    const u32 e3_sh = 8u + 6u * st_off + 3u * kb;
    const u32 b_off0 = st_off * 64u + kb * 32u;
    const u32 n_full = (stages > st_off) ? (((stages - 1u - st_off) >> 2) + 1u) : 0u;
    float tot0 = 0.0f, tot1 = 0.0f, tot2 = 0.0f, tot3 = 0.0f;
    float tot4 = 0.0f, tot5 = 0.0f, tot6 = 0.0f, tot7 = 0.0f;
    #define CM4_LD_E_(ST0_, DST_E_) do { \
        if (cm_em == 0u) { \
            (DST_E_) = (u32)(*(const __attribute__((address_space(1))) u8 *)(e_ptr + (u64)((ST0_) + st_off) * (u64)(n * 2u) + kb)); \
        } else if (cm_em == 5u) { \
            (DST_E_) = (u32)(*(const __attribute__((address_space(1))) u8 *)(e_ptr + (u64)((ST0_) >> 2) * (u64)(n * 8u) + (u64)(st_off * 2u + kb))); \
        } else if (cm_em == 2u) { \
            u32 _bi = ((ST0_) + st_off) * 2u + kb; \
            u32 _gi = _bi / 12u; \
            u32 _s0 = 8u + 2u * (_bi - _gi * 12u); \
            u32 _pk = *(const __attribute__((address_space(1))) u32_u *)(e_ptr + (u64)_gi * (u64)(n * 4u)); \
            (DST_E_) = (_pk & 0xffu) + ((_pk >> _s0) & 3u); \
        } else if (cm_em == 3u) { \
            u32 _pk = *(const __attribute__((address_space(1))) u32_u *)(e_ptr + (u64)((ST0_) >> 2) * (u64)(n * 4u)); \
            (DST_E_) = (_pk & 0xffu) + ((_pk >> e3_sh) & 7u); \
        } else { \
            u32 _pk = *(const __attribute__((address_space(1))) u32_u *)(e_ptr + (u64)((ST0_) >> 2) * (u64)(n * 4u)); \
            u32 _bs = _pk & 0xffu; \
            if (__builtin_expect(_bs == 0xffu, 0)) { \
                moe_cptr_t _esc_b = as + (u64)(u32)expert * a_nb2 + (u64)stages * (u64)(n * 32u) + (u64)(stages >> 2) * (u64)(n * 4u); \
                (DST_E_) = (u32)(*(const __attribute__((address_space(1))) u8 *)(_esc_b + (u64)(_pk >> 8) * 8u + (u64)(st_off * 2u + kb))); \
            } else { \
                (DST_E_) = _bs + ((_pk >> e3_sh) & 7u); \
            } \
        } \
    } while (0)
    #define CM4_RED_(T_) ((((lds_red[(T_)][0u + r_loc] + lds_red[(T_)][8u + r_loc]) + (lds_red[(T_)][16u + r_loc] + lds_red[(T_)][24u + r_loc])) \
                         + ((lds_red[(T_)][32u + r_loc] + lds_red[(T_)][40u + r_loc]) + (lds_red[(T_)][48u + r_loc] + lds_red[(T_)][56u + r_loc]))))
    #pragma clang loop unroll(disable)
    for (u32 u = u_lo; u < u_hi; ++u) {
        const u32 tbase  = 4u + u * 6u;
        const i32 expert = (i32)uni_u32_(tasks_buf[tbase + 0u]);
        const u32 cnt    = uni_u32_(tasks_buf[tbase + 1u]);
        const u32 p0     = uni_u32_(tasks_buf[tbase + 2u]);
        const u32 p1     = (cnt > 1u) ? uni_u32_(tasks_buf[tbase + 3u]) : p0;
        const u32 p2     = (cnt > 2u) ? uni_u32_(tasks_buf[tbase + 4u]) : p0;
        const u32 p3     = (cnt > 3u) ? uni_u32_(tasks_buf[tbase + 5u]) : p0;
        if (!probs && expert < 0) {
            if (sub == 0u && r_ok) {
                u64 _ro = (u64)row * c_nb0;
                *(moe_f32p_t)(c + (u64)(p0 & 0xffffu) * p_nb1 + (u64)(p0 >> 16) * p_nb2 + _ro) = 0.0f;
                if (cnt > 1u) *(moe_f32p_t)(c + (u64)(p1 & 0xffffu) * p_nb1 + (u64)(p1 >> 16) * p_nb2 + _ro) = 0.0f;
                if (cnt > 2u) *(moe_f32p_t)(c + (u64)(p2 & 0xffffu) * p_nb1 + (u64)(p2 >> 16) * p_nb2 + _ro) = 0.0f;
                if (cnt > 3u) *(moe_f32p_t)(c + (u64)(p3 & 0xffffu) * p_nb1 + (u64)(p3 >> 16) * p_nb2 + _ro) = 0.0f;
            }
            return;
        }
        if (expert < 0) continue;
        if (probs && m > 8u) {
            const u32 tok_base_f = uni_u32_(WG_Y() * 8u);
            bool any_in = ((p0 >> 16) - tok_base_f) < 8u;
            if (!any_in && cnt > 1u) any_in = ((p1 >> 16) - tok_base_f) < 8u;
            if (!any_in && cnt > 2u) any_in = ((p2 >> 16) - tok_base_f) < 8u;
            if (!any_in && cnt > 3u) any_in = ((p3 >> 16) - tok_base_f) < 8u;
            if (!any_in) continue;
        }
        moe_cf32p_t bf0 = (moe_cf32p_t)(b + (u64)((b_ne1 == 1u) ? 0u : ((p0 & 0xffffu) % b_ne1)) * b_nb1 + (u64)(p0 >> 16) * b_nb2);
        moe_cf32p_t bf1 = (moe_cf32p_t)(b + (u64)((b_ne1 == 1u) ? 0u : ((p1 & 0xffffu) % b_ne1)) * b_nb1 + (u64)(p1 >> 16) * b_nb2);
        moe_cf32p_t bf2 = (moe_cf32p_t)(b + (u64)((b_ne1 == 1u) ? 0u : ((p2 & 0xffffu) % b_ne1)) * b_nb1 + (u64)(p2 >> 16) * b_nb2);
        moe_cf32p_t bf3 = (moe_cf32p_t)(b + (u64)((b_ne1 == 1u) ? 0u : ((p3 & 0xffffu) % b_ne1)) * b_nb1 + (u64)(p3 >> 16) * b_nb2);
        moe_cptr_t a_base = as + (u64)(u32)expert * a_nb2;
        moe_cptr_t q_ptr = a_base + (u64)row_ld * 16u + (u64)st_off * (u64)(n * 32u) + (kb ? ((u64)n * 16u) : 0ULL);
        moe_cptr_t e_ptr = a_base + (u64)stages * (u64)(n * 32u) + (u64)row_ld * ((cm_em == 0u) ? 2u : ((cm_em == 5u) ? 8u : 4u));
        float d_0 = 0.0f, d_1 = 0.0f, d_2 = 0.0f, d_3 = 0.0f;
        if (cnt == 1u) {
            if (n_full > 0u) {
                u32x4 q_c = *(const __attribute__((address_space(1))) u32x4 *)q_ptr;
                u32 e_c;
                CM4_LD_E_(0u, e_c);
                u32 bo = b_off0;
                #pragma clang loop unroll(disable)
                for (u32 it = 1u; it < n_full; ++it) {
                    u32x4 q_n = *(const __attribute__((address_space(1))) u32x4 *)(q_ptr + (u64)it * (u64)(n * 128u));
                    u32 e_n;
                    CM4_LD_E_(it * 4u, e_n);
                    __builtin_amdgcn_sched_barrier(0);
                    float _s0 = 0.0f, _s1 = 0.0f;
                    f32x4 _bl, _bh;
                    _bl = *(moe_cf32x4p_t)(bf0 + bo +  0u); _bh = *(moe_cf32x4p_t)(bf0 + bo + 16u);
                    moe_fp4_dot4_lo_(q_c[0], _bl, &_s0, &_s1); moe_fp4_dot4_hi_(q_c[0], _bh, &_s0, &_s1);
                    _bl = *(moe_cf32x4p_t)(bf0 + bo +  4u); _bh = *(moe_cf32x4p_t)(bf0 + bo + 20u);
                    moe_fp4_dot4_lo_(q_c[1], _bl, &_s0, &_s1); moe_fp4_dot4_hi_(q_c[1], _bh, &_s0, &_s1);
                    _bl = *(moe_cf32x4p_t)(bf0 + bo +  8u); _bh = *(moe_cf32x4p_t)(bf0 + bo + 24u);
                    moe_fp4_dot4_lo_(q_c[2], _bl, &_s0, &_s1); moe_fp4_dot4_hi_(q_c[2], _bh, &_s0, &_s1);
                    _bl = *(moe_cf32x4p_t)(bf0 + bo + 12u); _bh = *(moe_cf32x4p_t)(bf0 + bo + 28u);
                    moe_fp4_dot4_lo_(q_c[3], _bl, &_s0, &_s1); moe_fp4_dot4_hi_(q_c[3], _bh, &_s0, &_s1);
                    d_0 += e8m0_half((u8)e_c) * (_s0 + _s1);
                    q_c = q_n; e_c = e_n; bo += 256u;
                }
                {
                    float _s0 = 0.0f, _s1 = 0.0f;
                    f32x4 _bl, _bh;
                    _bl = *(moe_cf32x4p_t)(bf0 + bo +  0u); _bh = *(moe_cf32x4p_t)(bf0 + bo + 16u);
                    moe_fp4_dot4_lo_(q_c[0], _bl, &_s0, &_s1); moe_fp4_dot4_hi_(q_c[0], _bh, &_s0, &_s1);
                    _bl = *(moe_cf32x4p_t)(bf0 + bo +  4u); _bh = *(moe_cf32x4p_t)(bf0 + bo + 20u);
                    moe_fp4_dot4_lo_(q_c[1], _bl, &_s0, &_s1); moe_fp4_dot4_hi_(q_c[1], _bh, &_s0, &_s1);
                    _bl = *(moe_cf32x4p_t)(bf0 + bo +  8u); _bh = *(moe_cf32x4p_t)(bf0 + bo + 24u);
                    moe_fp4_dot4_lo_(q_c[2], _bl, &_s0, &_s1); moe_fp4_dot4_hi_(q_c[2], _bh, &_s0, &_s1);
                    _bl = *(moe_cf32x4p_t)(bf0 + bo + 12u); _bh = *(moe_cf32x4p_t)(bf0 + bo + 28u);
                    moe_fp4_dot4_lo_(q_c[3], _bl, &_s0, &_s1); moe_fp4_dot4_hi_(q_c[3], _bh, &_s0, &_s1);
                    d_0 += e8m0_half((u8)e_c) * (_s0 + _s1);
                }
            }
        } else {
            #pragma clang loop unroll(disable)
            for (u32 it = 0u; it < n_full; ++it) {
                u32x4 q_c = *(const __attribute__((address_space(1))) u32x4 *)(q_ptr + (u64)it * (u64)(n * 128u));
                u32 e_c;
                CM4_LD_E_(it * 4u, e_c);
                u32 bo = b_off0 + it * 256u;
                __builtin_amdgcn_sched_barrier(0);
                float _de = e8m0_half((u8)e_c);
                float s00 = 0.0f, s10 = 0.0f, s01 = 0.0f, s11 = 0.0f;
                float s02 = 0.0f, s12 = 0.0f, s03 = 0.0f, s13 = 0.0f;
                #pragma clang loop unroll(disable)
                for (u32 w = 0u; w < 4u; ++w) {
                    u32 qw = q_c[w];
                    u32 wo = bo + w * 4u;
                    u32 hl = __builtin_amdgcn_perm(0x4a484644u, 0x42403c00u, qw & 0x07070707u) | ((qw & 0x08080808u) << 4);
                    u32 hl01 = __builtin_amdgcn_perm(0u, hl, 0x010c000cu);
                    u32 hl23 = __builtin_amdgcn_perm(0u, hl, 0x030c020cu);
                    { f32x4 v = *(moe_cf32x4p_t)(bf0 + wo); s00 = moe_fma_mix_lo_(hl01, v[0], s00); s10 = moe_fma_mix_hi_(hl01, v[1], s10); s00 = moe_fma_mix_lo_(hl23, v[2], s00); s10 = moe_fma_mix_hi_(hl23, v[3], s10); }
                    { f32x4 v = *(moe_cf32x4p_t)(bf1 + wo); s01 = moe_fma_mix_lo_(hl01, v[0], s01); s11 = moe_fma_mix_hi_(hl01, v[1], s11); s01 = moe_fma_mix_lo_(hl23, v[2], s01); s11 = moe_fma_mix_hi_(hl23, v[3], s11); }
                    if (cnt > 2u) { f32x4 v = *(moe_cf32x4p_t)(bf2 + wo); s02 = moe_fma_mix_lo_(hl01, v[0], s02); s12 = moe_fma_mix_hi_(hl01, v[1], s12); s02 = moe_fma_mix_lo_(hl23, v[2], s02); s12 = moe_fma_mix_hi_(hl23, v[3], s12); }
                    if (cnt > 3u) { f32x4 v = *(moe_cf32x4p_t)(bf3 + wo); s03 = moe_fma_mix_lo_(hl01, v[0], s03); s13 = moe_fma_mix_hi_(hl01, v[1], s13); s03 = moe_fma_mix_lo_(hl23, v[2], s03); s13 = moe_fma_mix_hi_(hl23, v[3], s13); }
                    u32 hh = __builtin_amdgcn_perm(0x4a484644u, 0x42403c00u, (qw >> 4) & 0x07070707u) | (qw & 0x80808080u);
                    u32 hh01 = __builtin_amdgcn_perm(0u, hh, 0x010c000cu);
                    u32 hh23 = __builtin_amdgcn_perm(0u, hh, 0x030c020cu);
                    { f32x4 v = *(moe_cf32x4p_t)(bf0 + wo + 16u); s00 = moe_fma_mix_lo_(hh01, v[0], s00); s10 = moe_fma_mix_hi_(hh01, v[1], s10); s00 = moe_fma_mix_lo_(hh23, v[2], s00); s10 = moe_fma_mix_hi_(hh23, v[3], s10); }
                    { f32x4 v = *(moe_cf32x4p_t)(bf1 + wo + 16u); s01 = moe_fma_mix_lo_(hh01, v[0], s01); s11 = moe_fma_mix_hi_(hh01, v[1], s11); s01 = moe_fma_mix_lo_(hh23, v[2], s01); s11 = moe_fma_mix_hi_(hh23, v[3], s11); }
                    if (cnt > 2u) { f32x4 v = *(moe_cf32x4p_t)(bf2 + wo + 16u); s02 = moe_fma_mix_lo_(hh01, v[0], s02); s12 = moe_fma_mix_hi_(hh01, v[1], s12); s02 = moe_fma_mix_lo_(hh23, v[2], s02); s12 = moe_fma_mix_hi_(hh23, v[3], s12); }
                    if (cnt > 3u) { f32x4 v = *(moe_cf32x4p_t)(bf3 + wo + 16u); s03 = moe_fma_mix_lo_(hh01, v[0], s03); s13 = moe_fma_mix_hi_(hh01, v[1], s13); s03 = moe_fma_mix_lo_(hh23, v[2], s03); s13 = moe_fma_mix_hi_(hh23, v[3], s13); }
                }
                d_0 += _de * (s00 + s10);
                d_1 += _de * (s01 + s11);
                if (cnt > 2u) d_2 += _de * (s02 + s12);
                if (cnt > 3u) d_3 += _de * (s03 + s13);
            }
        }
        const u32 ep0 = uni_u32_(tasks_buf[tbase + 2u]);
        const u32 ep1 = (cnt > 1u) ? uni_u32_(tasks_buf[tbase + 3u]) : ep0;
        const u32 ep2 = (cnt > 2u) ? uni_u32_(tasks_buf[tbase + 4u]) : ep0;
        const u32 ep3 = (cnt > 3u) ? uni_u32_(tasks_buf[tbase + 5u]) : ep0;
        const u32 t0_ = ep0 >> 16, s0_ = ep0 & 0xffffu;
        const u32 t1_ = ep1 >> 16, s1_ = ep1 & 0xffffu;
        const u32 t2_ = ep2 >> 16, s2_ = ep2 & 0xffffu;
        const u32 t3_ = ep3 >> 16, s3_ = ep3 & 0xffffu;
        float sa_v = (scale_as && sa_mode != 0u) ? moe_load_sa_(scale_as, sa_mode, (u32)expert, row_ld, sa_nb0, sa_nb1) : 1.0f;
        float bd_v = (bd && sub == 0u) ? *(moe_cf32p_t)(bd + (u64)(u32)expert * bd_nb1 + (u64)row_ld * 4u) : 0.0f;
        if (!probs) {
            const u32 act_op = uni_u32_((kfd_slc >> 8) & 7u);
            lds_red[0][sub * 8u + r_loc] = d_0;
            if (cnt > 1u) lds_red[1][sub * 8u + r_loc] = d_1;
            if (cnt > 2u) lds_red[2][sub * 8u + r_loc] = d_2;
            if (cnt > 3u) lds_red[3][sub * 8u + r_loc] = d_3;
            BARRIER();
            if (sub == 0u && r_ok) {
                const u64 _ro = (u64)row * c_nb0;
                *(moe_f32p_t)(c + (u64)s0_ * p_nb1 + (u64)t0_ * p_nb2 + _ro) = moe_act_eval_(sa_v * CM4_RED_(0u) + bd_v, act_op);
                if (cnt > 1u) *(moe_f32p_t)(c + (u64)s1_ * p_nb1 + (u64)t1_ * p_nb2 + _ro) = moe_act_eval_(sa_v * CM4_RED_(1u) + bd_v, act_op);
                if (cnt > 2u) *(moe_f32p_t)(c + (u64)s2_ * p_nb1 + (u64)t2_ * p_nb2 + _ro) = moe_act_eval_(sa_v * CM4_RED_(2u) + bd_v, act_op);
                if (cnt > 3u) *(moe_f32p_t)(c + (u64)s3_ * p_nb1 + (u64)t3_ * p_nb2 + _ro) = moe_act_eval_(sa_v * CM4_RED_(3u) + bd_v, act_op);
            }
            return;
        }
        const u32 tb_ = uni_u32_(WG_Y() * 8u);
        { float pr = *(moe_cf32p_t)(probs + (u64)s0_ * p_nb1 + (u64)t0_ * p_nb2); float w = (pr * sa_v) * d_0 + pr * bd_v;
          u32 lt = t0_ - tb_; if (lt==0u) tot0+=w; else if (lt==1u) tot1+=w; else if (lt==2u) tot2+=w; else if (lt==3u) tot3+=w; else if (lt==4u) tot4+=w; else if (lt==5u) tot5+=w; else if (lt==6u) tot6+=w; else if (lt==7u) tot7+=w; }
        if (cnt > 1u) { float pr = *(moe_cf32p_t)(probs + (u64)s1_ * p_nb1 + (u64)t1_ * p_nb2); float w = (pr * sa_v) * d_1 + pr * bd_v;
          u32 lt = t1_ - tb_; if (lt==0u) tot0+=w; else if (lt==1u) tot1+=w; else if (lt==2u) tot2+=w; else if (lt==3u) tot3+=w; else if (lt==4u) tot4+=w; else if (lt==5u) tot5+=w; else if (lt==6u) tot6+=w; else if (lt==7u) tot7+=w; }
        if (cnt > 2u) { float pr = *(moe_cf32p_t)(probs + (u64)s2_ * p_nb1 + (u64)t2_ * p_nb2); float w = (pr * sa_v) * d_2 + pr * bd_v;
          u32 lt = t2_ - tb_; if (lt==0u) tot0+=w; else if (lt==1u) tot1+=w; else if (lt==2u) tot2+=w; else if (lt==3u) tot3+=w; else if (lt==4u) tot4+=w; else if (lt==5u) tot5+=w; else if (lt==6u) tot6+=w; else if (lt==7u) tot7+=w; }
        if (cnt > 3u) { float pr = *(moe_cf32p_t)(probs + (u64)s3_ * p_nb1 + (u64)t3_ * p_nb2); float w = (pr * sa_v) * d_3 + pr * bd_v;
          u32 lt = t3_ - tb_; if (lt==0u) tot0+=w; else if (lt==1u) tot1+=w; else if (lt==2u) tot2+=w; else if (lt==3u) tot3+=w; else if (lt==4u) tot4+=w; else if (lt==5u) tot5+=w; else if (lt==6u) tot6+=w; else if (lt==7u) tot7+=w; }
    }
    const u32 tok_base_e = uni_u32_(WG_Y() * 8u);
    lds_red[0][sub * 8u + r_loc] = tot0;
    lds_red[1][sub * 8u + r_loc] = tot1;
    lds_red[2][sub * 8u + r_loc] = tot2;
    lds_red[3][sub * 8u + r_loc] = tot3;
    BARRIER();
    if (sub == 0u && r_ok) {
        if (tok_base_e + 0u < m) *(moe_f32p_t)(c + (u64)(tok_base_e + 0u) * c_nb1 + (u64)row * c_nb0) = CM4_RED_(0u);
        if (tok_base_e + 1u < m) *(moe_f32p_t)(c + (u64)(tok_base_e + 1u) * c_nb1 + (u64)row * c_nb0) = CM4_RED_(1u);
        if (tok_base_e + 2u < m) *(moe_f32p_t)(c + (u64)(tok_base_e + 2u) * c_nb1 + (u64)row * c_nb0) = CM4_RED_(2u);
        if (tok_base_e + 3u < m) *(moe_f32p_t)(c + (u64)(tok_base_e + 3u) * c_nb1 + (u64)row * c_nb0) = CM4_RED_(3u);
    }
    if (m > 4u) {
        BARRIER();
        lds_red[0][sub * 8u + r_loc] = tot4;
        lds_red[1][sub * 8u + r_loc] = tot5;
        lds_red[2][sub * 8u + r_loc] = tot6;
        lds_red[3][sub * 8u + r_loc] = tot7;
        BARRIER();
        if (sub == 0u && r_ok) {
            if (tok_base_e + 4u < m) *(moe_f32p_t)(c + (u64)(tok_base_e + 4u) * c_nb1 + (u64)row * c_nb0) = CM4_RED_(0u);
            if (tok_base_e + 5u < m) *(moe_f32p_t)(c + (u64)(tok_base_e + 5u) * c_nb1 + (u64)row * c_nb0) = CM4_RED_(1u);
            if (tok_base_e + 6u < m) *(moe_f32p_t)(c + (u64)(tok_base_e + 6u) * c_nb1 + (u64)row * c_nb0) = CM4_RED_(2u);
            if (tok_base_e + 7u < m) *(moe_f32p_t)(c + (u64)(tok_base_e + 7u) * c_nb1 + (u64)row * c_nb0) = CM4_RED_(3u);
        }
    }
    #undef CM4_RED_
    #undef CM4_LD_E_
"""
    out.append(emit_kernel("k_moe_down_wsum_m4_cm_mxfp4", core_dn_m4_params + ["u32 kfd_slc"], cm_m4_dn_body, occ_64_w12))

    # Universal rare-quant WMMA BN=64 DOWN+WSUM (replaces 13 rare wmma_64_down_wsum_* = -12 kernels; uniform-SGPR u32 qtype)
    rare_wmma_dn_body = """
    __attribute__((address_space(3), aligned(16))) static f16 lds_a[128 * 32];
    __attribute__((address_space(3), aligned(16))) static f16 lds_b[64 * 32];
    const u32 wg     = uni_u32_(WG_X());
    const u32 m_tile = uni_u32_(wg % m_tiles);
    const u32 t_idx  = uni_u32_(wg / m_tiles);
    const u32 n_tiles = uni_u32_(probs ? meta[0] : meta[3]);
    if (t_idx >= n_tiles) return;
    const u32 exp_id  = uni_u32_(tile_desc[t_idx * 3u + 0u]);
    const u32 t_start = uni_u32_(tile_desc[t_idx * 3u + 1u]);
    const u32 m       = uni_u32_(tile_desc[t_idx * 3u + 2u]);
    const u32 tid     = LID_X();
    const u32 m0      = uni_u32_(m_tile * 128u);
    if (!probs && exp_id == 0xffffffffu) {
        const bool out_sorted_f16 = (uni_u32_(flags & 64u) != 0u);
        __attribute__((address_space(1))) f16 * cf16 = (__attribute__((address_space(1))) f16 *)c;
        for (u32 tok = tid >> 4; tok < m; tok += 16u) {
            if (out_sorted_f16) {
                for (u32 r = (tid & 15u); r < 128u; r += 16u) {
                    u32 row = m0 + r;
                    if (row < n) cf16[(u64)(t_start + tok) * n + row] = (f16)0.0f;
                }
            } else {
                u32 pair = sorted_pairs[t_start + tok];
                u64 poff = (u64)(pair & 0xffffu) * p_nb1 + (u64)(pair >> 16) * p_nb2;
                for (u32 r = (tid & 15u); r < 128u; r += 16u) {
                    u32 row = m0 + r;
                    if (row < n) *(moe_f32p_t)(c + (u64)row * c_nb0 + poff) = 0.0f;
                }
            }
        }
        return;
    }
    const u32 wid       = uni_u32_(tid >> 5);
    const u32 lane      = tid & 31u;
    const u32 lane_rc   = lane & 15u;
    const u32 lane_half = lane >> 4;
    const bool has1 = (uni_u32_(m > 16u) != 0u), has2 = (uni_u32_(m > 32u) != 0u), has3 = (uni_u32_(m > 48u) != 0u);
    const u32 sr2     = tid >> 1, g2 = tid & 1u, sw_a = (sr2 >> 1) & 3u;
    const u32 la_o0   = sr2 * 32u + ((g2 * 2u + 0u) ^ sw_a) * 8u;
    const u32 la_o1   = la_o0 ^ 8u;
    const u32 valid_rows = uni_u32_((m0 < n) ? ((n - m0 < 128u) ? (n - m0) : 128u) : 0u);
    const bool a_row_ok  = (valid_rows == 128u) || (sr2 < valid_rows);
    const u8 * a_row_ptr = as + (u64)exp_id * a_nb2 + (u64)(m0 + sr2) * a_nb1;
    u32 BLK, BLKB, BSH;
    flash_type_info_(qtype, &BLK, &BLKB, &BSH);
    const u32 bmask = BLK - 1u;
    const bool b_sorted_f16 = (uni_u32_(flags & 32u) != 0u);
    const u32 sr4 = tid >> 2, g4 = tid & 3u;
    const bool b_wr_wave = (wid * 8u < ((m + 15u) & ~15u));
    const bool b_active = (sr4 < 64u) && (sr4 < m);
    moe_cptr_t bp0 = (moe_cptr_t)0;
    if (b_active) {
        if (b_sorted_f16) {
            bp0 = b + (u64)(t_start + sr4) * ((u64)k * 2u) + (u64)g4 * 16u;
        } else {
            u32 pair = sorted_pairs[t_start + sr4];
            u32 sl = pair & 0xffffu, tk = pair >> 16;
            u32 b_sl = (b_ne1 == 1u) ? 0u : ((sl < b_ne1) ? sl : (sl % b_ne1));
            bp0 = b + (u64)b_sl * b_nb1 + (u64)tk * b_nb2 + (u64)g4 * 32u;
        }
    }
    const u32 lb_o0 = sr4 * 32u + (g4 ^ ((sr4 >> 1) & 3u)) * 8u;
    f32x8 acc_0 = {0,0,0,0,0,0,0,0}, acc_1 = {0,0,0,0,0,0,0,0}, acc_2 = {0,0,0,0,0,0,0,0}, acc_3 = {0,0,0,0,0,0,0,0};
    const u32 nk = k >> 5;
    #pragma clang loop unroll(disable)
    for (u32 ki = 0u; ki < nk; ++ki) {
        const u32 kb = ki << 5;
        __attribute__((address_space(3))) u32 * dst0 = (__attribute__((address_space(3))) u32 *)(lds_a + la_o0);
        __attribute__((address_space(3))) u32 * dst1 = (__attribute__((address_space(3))) u32 *)(lds_a + la_o1);
        if (a_row_ok) {
            const u32 k0 = kb + g2 * 16u;
            #pragma clang loop unroll(disable)
            for (u32 p = 0u; p < 4u; ++p) {
                u32 kk0 = k0 + p * 2u, kk1 = kk0 + 1u;
                float f0 = flash_dq_type_(qtype, a_row_ptr + (u64)(kk0 >> BSH) * BLKB, kk0 & bmask);
                float f1 = flash_dq_type_(qtype, a_row_ptr + (u64)(kk1 >> BSH) * BLKB, kk1 & bmask);
                dst0[p] = pack_f16x2_(f0, f1);
            }
            #pragma clang loop unroll(disable)
            for (u32 p = 0u; p < 4u; ++p) {
                u32 kk0 = k0 + 8u + p * 2u, kk1 = kk0 + 1u;
                float f0 = flash_dq_type_(qtype, a_row_ptr + (u64)(kk0 >> BSH) * BLKB, kk0 & bmask);
                float f1 = flash_dq_type_(qtype, a_row_ptr + (u64)(kk1 >> BSH) * BLKB, kk1 & bmask);
                dst1[p] = pack_f16x2_(f0, f1);
            }
        } else {
            *(__attribute__((address_space(3))) u32x4 *)dst0 = (u32x4){0,0,0,0};
            *(__attribute__((address_space(3))) u32x4 *)dst1 = (u32x4){0,0,0,0};
        }
        if (b_wr_wave) {
            if (!bp0) {
                *(__attribute__((address_space(3))) u32x4 *)(lds_b + lb_o0) = (u32x4){0,0,0,0};
            } else if (b_sorted_f16) {
                *(__attribute__((address_space(3))) u32x4 *)(lds_b + lb_o0) = *(const __attribute__((address_space(1))) u32x4 *)(bp0 + (u64)kb * 2u);
            } else {
                moe_cptr_t p_ = bp0 + (u64)kb * 4u;
                f32x4 b0a = *(const __attribute__((address_space(1))) moe_f32x4_u *)(p_);
                f32x4 b0b = *(const __attribute__((address_space(1))) moe_f32x4_u *)(p_ + 16u);
                *(__attribute__((address_space(3))) u32x4 *)(lds_b + lb_o0) = (u32x4){
                    pack_f16x2_(b0a[0], b0a[1]), pack_f16x2_(b0a[2], b0a[3]),
                    pack_f16x2_(b0b[0], b0b[1]), pack_f16x2_(b0b[2], b0b[3])};
            }
        }
        BARRIER();
        #pragma unroll
        for (u32 ks = 0u; ks < 32u; ks += 16u) {
            f16x16 fa  = lds_load_f16x16_bk32_s_(lds_a, wid * 16u + lane_rc, ks);
            f16x16 fb0 = lds_load_f16x16_bk32_s_(lds_b, lane_rc, ks);
            acc_0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fb0, fa, acc_0);
            if (has1) {
                fb0 = lds_load_f16x16_bk32_s_(lds_b, 16u + lane_rc, ks);
                acc_1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fb0, fa, acc_1);
                if (has2) {
                    fb0 = lds_load_f16x16_bk32_s_(lds_b, 32u + lane_rc, ks);
                    acc_2 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fb0, fa, acc_2);
                    if (has3) {
                        fb0 = lds_load_f16x16_bk32_s_(lds_b, 48u + lane_rc, ks);
                        acc_3 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fb0, fa, acc_3);
                    }
                }
            }
        }
        BARRIER();
    }
    {
        __attribute__((address_space(3))) u32   * lds_tk = (__attribute__((address_space(3))) u32 *)lds_b;
        __attribute__((address_space(3))) float * lds_pr = (__attribute__((address_space(3))) float *)(lds_tk + 64);
        __attribute__((address_space(3))) u32   * lds_sl = (__attribute__((address_space(3))) u32 *)(lds_tk + 64);
        if (probs || (uni_u32_(flags & 64u) == 0u)) {
            if (tid < m) {
                u32 pair = sorted_pairs[t_start + tid];
                u32 sl = pair & 0xffffu, tk = pair >> 16;
                lds_tk[tid] = tk;
                if (probs) lds_pr[tid] = *(moe_cf32p_t)(probs + (u64)sl * p_nb1 + (u64)tk * p_nb2);
                else lds_sl[tid] = sl;
            }
            BARRIER();
        }
        const u32 row = m0 + wid * 16u + lane_rc;
        if (row < n) {
            const u64 roff = (u64)row * c_nb0;
            const float sa_v = (scale_as && sa_mode != 0u) ? moe_load_sa_(scale_as, sa_mode, exp_id, row, sa_nb0, sa_nb1) : 1.0f;
            const float bd_v = bd ? *(moe_cf32p_t)(bd + (u64)exp_id * bd_nb1 + (u64)row * 4u) : 0.0f;
            if (probs) {
                #define MOE_DN_AT_(BASE_, ACC_) do { \\
                    _Pragma("clang loop unroll(disable)") \\
                    for (u32 ii = 0u; ii < 8u; ++ii) { \\
                        u32 tok = (BASE_) + lane_half + ii * 2u; \\
                        if (tok < m) { \\
                            __builtin_amdgcn_global_atomic_fadd_f32( \\
                                (moe_f32p_t)(c + roff + (u64)lds_tk[tok] * c_nb1), \\
                                ((ACC_)[ii] * sa_v + bd_v) * lds_pr[tok]); \\
                        } \\
                    } \\
                } while (0)
                MOE_DN_AT_(0u, acc_0);
                if (has1) MOE_DN_AT_(16u, acc_1);
                if (has2) MOE_DN_AT_(32u, acc_2);
                if (has3) MOE_DN_AT_(48u, acc_3);
                #undef MOE_DN_AT_
            } else {
                const u32 act_op = uni_u32_((flags >> 8) & 7u);
                const bool out_sorted_f16 = (uni_u32_(flags & 64u) != 0u);
                __attribute__((address_space(1))) f16 * cf16 = (__attribute__((address_space(1))) f16 *)c;
                #define MOE_DN_ST_(BASE_, ACC_) do { \\
                    _Pragma("clang loop unroll(disable)") \\
                    for (u32 ii = 0u; ii < 8u; ++ii) { \\
                        u32 tok = (BASE_) + lane_half + ii * 2u; \\
                        if (tok < m) { \\
                            float val_ = moe_act_eval_((ACC_)[ii] * sa_v + bd_v, act_op); \\
                            if (out_sorted_f16) { \\
                                __builtin_nontemporal_store((f16)val_, &cf16[(u64)(t_start + tok) * n + row]); \\
                            } else { \\
                                *(moe_f32p_t)(c + roff + (u64)lds_sl[tok] * p_nb1 + (u64)lds_tk[tok] * p_nb2) = val_; \\
                            } \\
                        } \\
                    } \\
                } while (0)
                MOE_DN_ST_(0u, acc_0);
                if (has1) MOE_DN_ST_(16u, acc_1);
                if (has2) MOE_DN_ST_(32u, acc_2);
                if (has3) MOE_DN_ST_(48u, acc_3);
                #undef MOE_DN_ST_
            }
        }
    }
"""
    out.append(emit_kernel("k_moe_wmma_64_down_wsum_rare",
                           ["const u8 * as"] + wmma_dn_params[1:] + ["u32 qtype"],
                           rare_wmma_dn_body, occ_256))

    # =========================================================================
    # Persistent 16-block Q8_0 Fused MoE (gate + up + SwiGLU + Q8_1 + down + wsum)
    # for M=1, K=2048, n_ff=512, n_slots=8. Zero extra VRAM (72 KiB ws), 1 launch!
    # =========================================================================
    out.append(r"""
static inline u32 mfq8_ld_acq_u32_(const __attribute__((address_space(1))) u32 * p) {
    return __atomic_load_n(p, __ATOMIC_RELAXED);
}
/* Explicit 32-bit shift + v_add_co_u32/v_add_co_ci_u32 avoids ROCm LLVM s_lshl_b64 hi-word miscompile on ws + idx. */
static inline u32 mfq8_ld_acq_idx_(const __attribute__((address_space(1))) u32 * base, u32 idx) {
    u64 addr = (u64)base;
    u32 lo = (u32)addr, hi = (u32)(addr >> 32), off = idx << 2;
    u32 rlo, rhi, c_;
    __asm__("v_add_co_u32 %0, %2, %3, %5\n\tv_add_co_ci_u32_e64 %1, null, 0, %4, %2"
            : "=&v"(rlo), "=&v"(rhi), "=&s"(c_) : "v"(lo), "v"(hi), "v"(off));
    const __attribute__((address_space(1))) u32 * p = (const __attribute__((address_space(1))) u32 *)__builtin_bit_cast(u64, (u32x2){rlo, rhi});
    return __atomic_load_n(p, __ATOMIC_RELAXED);
}
static inline u32 mfq8_wait_u32_(u32 v) {
    return v;
}
static inline u32 mfq8_ld_acq_nowait_idx_(const __attribute__((address_space(1))) u32 * base, u32 idx) {
    return mfq8_ld_acq_idx_(base, idx);
}
static inline u32 mfq8_rel_add_idx_(__attribute__((address_space(1))) u32 * base, u32 idx, u32 val) {
    u64 addr = (u64)base;
    u32 lo = (u32)addr, hi = (u32)(addr >> 32), off = idx << 2;
    u32 rlo, rhi, c_;
    __asm__("v_add_co_u32 %0, %2, %3, %5\n\tv_add_co_ci_u32_e64 %1, null, 0, %4, %2"
            : "=&v"(rlo), "=&v"(rhi), "=&s"(c_) : "v"(lo), "v"(hi), "v"(off));
    __attribute__((address_space(1))) u32 * p = (__attribute__((address_space(1))) u32 *)__builtin_bit_cast(u64, (u32x2){rlo, rhi});
    __asm__ volatile("s_waitcnt_vscnt null, 0" ::: "memory");
    return __atomic_fetch_add(p, val, __ATOMIC_RELAXED);
}
static inline void mfq8_st_f32_idx_(__attribute__((address_space(1))) float * base, u32 idx, float val) {
    u64 addr = (u64)base;
    u32 lo = (u32)addr, hi = (u32)(addr >> 32), off = idx << 2;
    u32 rlo, rhi, c_;
    __asm__ volatile("v_add_co_u32 %0, %2, %3, %5\n\tv_add_co_ci_u32_e64 %1, null, 0, %4, %2"
                     : "=&v"(rlo), "=&v"(rhi), "=&s"(c_) : "v"(lo), "v"(hi), "v"(off));
    __attribute__((address_space(1))) float * p = (__attribute__((address_space(1))) float *)__builtin_bit_cast(u64, (u32x2){rlo, rhi});
    *p = val;
}
static inline void mfq8_st_glc_idx_(__attribute__((address_space(1))) u32 * base, u32 idx, u32 val) {
    u64 addr = (u64)base;
    u32 lo = (u32)addr, hi = (u32)(addr >> 32), off = idx << 2;
    u32 rlo, rhi, c_;
    __asm__ volatile("v_add_co_u32 %0, %2, %3, %5\n\tv_add_co_ci_u32_e64 %1, null, 0, %4, %2"
                     : "=&v"(rlo), "=&v"(rhi), "=&s"(c_) : "v"(lo), "v"(hi), "v"(off));
    __attribute__((address_space(1))) u32 * p = (__attribute__((address_space(1))) u32 *)__builtin_bit_cast(u64, (u32x2){rlo, rhi});
    __asm__ volatile("global_store_b32 %0, %1, off glc" :: "v"(p), "v"(val) : "memory");
}
static inline i32 mfq8_ld_i32_byte_(const i32 * base, u64 off) {
    u64 addr = (u64)base;
    u32 lo = (u32)addr, hi = (u32)(addr >> 32), olo = (u32)off, ohi = (u32)(off >> 32);
    u32 rlo, rhi, c_;
    __asm__("v_add_co_u32 %0, %2, %3, %5\n\tv_add_co_ci_u32_e64 %1, null, %6, %4, %2"
            : "=&v"(rlo), "=&v"(rhi), "=&s"(c_) : "v"(lo), "v"(hi), "v"(olo), "v"(ohi));
    return *(const __attribute__((address_space(1))) i32 *)__builtin_bit_cast(u64, (u32x2){rlo, rhi});
}
static inline float mfq8_ld_f32_byte_(const float * base, u64 off) {
    u64 addr = (u64)base;
    u32 lo = (u32)addr, hi = (u32)(addr >> 32), olo = (u32)off, ohi = (u32)(off >> 32);
    u32 rlo, rhi, c_;
    __asm__("v_add_co_u32 %0, %2, %3, %5\n\tv_add_co_ci_u32_e64 %1, null, %6, %4, %2"
            : "=&v"(rlo), "=&v"(rhi), "=&s"(c_) : "v"(lo), "v"(hi), "v"(olo), "v"(ohi));
    return *(const __attribute__((address_space(1))) float *)__builtin_bit_cast(u64, (u32x2){rlo, rhi});
}
static inline const u8 * mfq8_row_ptr_(const u8 * base, u32 row_idx, u32 stride) {
    u64 addr = (u64)base;
    u32 blo = (u32)addr, bhi = (u32)(addr >> 32);
    u32 olo, ohi, rlo, rhi, c_;
    __asm__("v_mul_lo_u32 %0, %5, %6\n\tv_mul_hi_u32 %1, %5, %6\n\tv_add_co_u32 %2, %4, %7, %0\n\tv_add_co_ci_u32_e64 %3, null, %1, %8, %4"
            : "=&v"(olo), "=&v"(ohi), "=&v"(rlo), "=&v"(rhi), "=&s"(c_)
            : "v"(row_idx), "v"(stride), "v"(blo), "v"(bhi));
    return (const u8 *)__builtin_bit_cast(u64, (u32x2){rlo, rhi});
}
static inline float mfq8_ld_f32_idx_(const __attribute__((address_space(1))) float * base, u32 idx) {
    u64 addr = (u64)base;
    u32 lo = (u32)addr, hi = (u32)(addr >> 32), off = idx << 2;
    u32 rlo, rhi, c_;
    __asm__("v_add_co_u32 %0, %2, %3, %5\n\tv_add_co_ci_u32_e64 %1, null, 0, %4, %2"
            : "=&v"(rlo), "=&v"(rhi), "=&s"(c_) : "v"(lo), "v"(hi), "v"(off));
    return *(const __attribute__((address_space(1))) float *)__builtin_bit_cast(u64, (u32x2){rlo, rhi});
}
static inline void mfq8_acq_fence_(void) {
    /* On gfx1151 (2 SE x 2 SA), GL1 sits between GL0 and GL2/MALL: invalidate both GL1 and GL0 on acquire! */
    __asm__ volatile("s_waitcnt vmcnt(0)\n\tbuffer_gl1_inv\n\tbuffer_gl0_inv" ::: "memory");
}
static inline u32 mfq8_rel_add_u32_(__attribute__((address_space(1))) u32 * p, u32 val) {
    __asm__ volatile("s_waitcnt_vscnt null, 0" ::: "memory");
    return __atomic_fetch_add(p, val, __ATOMIC_RELAXED);
}
static inline u32 mfq8_atomic_add_u32_(__attribute__((address_space(1))) u32 * p, u32 val) {
    return __atomic_fetch_add(p, val, __ATOMIC_RELAXED);
}
static inline void mfq8_st_glc_u32_(__attribute__((address_space(1))) u32 * p, u32 val) {
    __asm__ volatile("global_store_b32 %0, %1, off glc" :: "v"(p), "v"(val) : "memory");
}
typedef u32x2 mfq8_u32x2_a2 __attribute__((aligned(2)));
static inline void mfq8_load_gu_(const u8 * a, const u8 * b, u32 lane,
                                 i32 lo[16], i32 hi[16], f16 d[16]) {
    const u32 lb = lane >> 2;
    const u32 lq = (lane & 3u) * 8u;
    const u64 blk_off = (u64)lb * 34u;
    const u8 * a0  = a + blk_off;
    const u8 * aq0 = a0 + (u64)(2u + lq);
    const u8 * b0  = b + blk_off;
    const u8 * bq0 = b0 + (u64)(2u + lq);
    #pragma unroll
    for (u32 j = 0u; j < 8u; ++j) {
        const u32 off = j * 272u;
        u32x2 qva = __builtin_nontemporal_load((const __attribute__((address_space(1))) mfq8_u32x2_a2 *)(aq0 + off));
        lo[j] = (i32)qva[0];
        hi[j] = (i32)qva[1];
        d[j]  = __builtin_bit_cast(f16, __builtin_nontemporal_load((const __attribute__((address_space(1))) u16_u *)(a0 + off)));
    }
    #pragma unroll
    for (u32 j = 0u; j < 8u; ++j) {
        const u32 off = j * 272u;
        u32x2 qvb = __builtin_nontemporal_load((const __attribute__((address_space(1))) mfq8_u32x2_a2 *)(bq0 + off));
        lo[j + 8u] = (i32)qvb[0];
        hi[j + 8u] = (i32)qvb[1];
        d[j + 8u]  = __builtin_bit_cast(f16, __builtin_nontemporal_load((const __attribute__((address_space(1))) u16_u *)(b0 + off)));
    }
}
static inline i32 mfq8_slot_of_(u64 slots, u32 t) {
    u32 own = (u32)(slots >> (t * 8u)) & 0xffu;
    return (own == 0u) ? -1 : (i32)(t * 8u + (u32)__builtin_ctz(own));
}
static inline float mfq8_add_dot_(float sum, i32 wlo, i32 whi, f16 wd, i32 xlo, i32 xhi, float dx) {
    i32 dot = __builtin_amdgcn_sudot4(1, wlo, 1, xlo, 0, 0);
    dot = __builtin_amdgcn_sudot4(1, whi, 1, xhi, dot, 0);
    float scaled = (float)wd * (float)dot;
    return __builtin_fmaf(scaled, dx, sum);
}
static inline float mfq8_warp_max_abs_(float v) {
    float a = v < 0.0f ? -v : v;
    union { float f; i32 i; } u, o;
    u.f = a;
    o.i = __builtin_amdgcn_permlanex16(u.i, u.i, 0x76543210, 0xfedcba98, false, false);
    if (o.f > u.f) u.f = o.f;
    o.i = __builtin_amdgcn_update_dpp(0, u.i, 0x168, 0xF, 0xF, false); if (o.f > u.f) u.f = o.f;
    o.i = __builtin_amdgcn_update_dpp(0, u.i, 0x164, 0xF, 0xF, false); if (o.f > u.f) u.f = o.f;
    o.i = __builtin_amdgcn_update_dpp(0, u.i, 0x162, 0xF, 0xF, false); if (o.f > u.f) u.f = o.f;
    o.i = __builtin_amdgcn_update_dpp(0, u.i, 0x161, 0xF, 0xF, false); if (o.f > u.f) u.f = o.f;
    return u.f;
}
""")

    def _emit_moe_fused_q8_body(t_count):
        is_m1 = (t_count == 1)
        k_blocks = 16 if is_m1 else 40
        k_waves = k_blocks * 8
        two_parts = (t_count >= 5)
        y_q_off = 512
        y_d_off = 512 + t_count * 4096
        dn_off = (y_d_off + t_count * 512 + 255) & ~255
        st_cl_off = 256
        st_ex_off = 320
        st_rd_off = 384
        if is_m1:
            return r"""
    __attribute__((address_space(3), aligned(16))) static i8 lds_xq[2048];
    __attribute__((address_space(3), aligned(16))) static float lds_xd[64];
    __attribute__((address_space(3), aligned(16))) static float lds_glu[2][32];
    __attribute__((address_space(3), aligned(16))) static i32 lds_ids[8];
    __attribute__((address_space(3), aligned(16))) static float lds_probs[8];

    const u32 tid   = LID_X();
    const u32 lane  = tid & 31u;
    const u32 wave  = uni_u32_(tid >> 5);
    const u32 block = uni_u32_(WG_X());
    const u32 lb    = lane >> 2;
    const u32 lq    = (lane & 3u) * 8u;

    __attribute__((address_space(1))) u32   * st_done    = (__attribute__((address_space(1))) u32 *)(ws + 0u);
    __attribute__((address_space(1))) u32   * st_claims  = (__attribute__((address_space(1))) u32 *)(ws + 256u);
    __attribute__((address_space(1))) u32   * st_exited  = (__attribute__((address_space(1))) u32 *)(ws + 320u);
    __attribute__((address_space(1))) u32   * st_reduced = (__attribute__((address_space(1))) u32 *)(ws + 384u);
    __attribute__((address_space(1))) i8    * y_q        = (__attribute__((address_space(1))) i8 *)(ws + 512u);
    __attribute__((address_space(1))) float * y_d        = (__attribute__((address_space(1))) float *)(ws + 4608u);
    __attribute__((address_space(1))) float * down_out   = (__attribute__((address_space(1))) float *)(ws + 5120u);

    /* Deduplicate ids & launch gate0/up0 weight loads FIRST so 4.3 KiB DRAM burst overlaps x_f32 quantize! */
    i32 route = (lane < 8u) ? ids[lane] : -2147483647;
    u32 e_id = 0u, e_slot = 0u, e_cnt = 0u;
    #pragma clang loop unroll(disable)
    for (u32 s = 0u; s < 8u; ++s) {
        i32 ex = __builtin_amdgcn_readlane(route, (int)s);
        u32 self = 1u << s;
        if (ex >= 0) {
            u32 same = (u32)__builtin_amdgcn_ballot_w32(route == ex);
            u32 lowb = same & (u32)(-(i32)same);
            if ((same & self) && lowb != self) continue;
        }
        if (lane == e_cnt) { e_id = (u32)ex; e_slot = s; }
        ++e_cnt;
    }
    const u32 n_exp = uni_u32_(e_cnt);
    const u32 groups = n_exp * 16u;
    const u32 units  = n_exp * 256u;
    const u32 gate_rows = ((groups - block + 15u) / 16u) * 4u;

    i32 wlo[16], whi[16];
    f16 wd[16];
    {
        u32 g0 = block;
        u32 e0 = g0 >> 4;
        i32 id0 = __builtin_amdgcn_readlane((i32)e_id, (int)e0);
        u32 ex0 = (id0 >= 0) ? (u32)id0 : 0u;
        u32 row0 = (g0 & 15u) * 32u + wave * 4u;
        u32 gu_idx0 = (ex0 << 9) + row0;
        mfq8_load_gu_(mfq8_row_ptr_(gate, gu_idx0, 2176u), mfq8_row_ptr_(up, gu_idx0, 2176u), lane, wlo, whi, wd);
    }

    float xv[8];
    #pragma unroll
    for (u32 jb = 0u; jb < 8u; ++jb) {
        xv[jb] = x_f32[(wave + jb * 8u) * 32u + lane];
    }
    if (tid < 8u) {
        lds_ids[tid] = ids[tid];
        lds_probs[tid] = probs[tid];
    }
    #pragma unroll
    for (u32 jb = 0u; jb < 8u; ++jb) {
        u32 blk_i = wave + jb * 8u;
        float v = xv[jb];
        float amax = mfq8_warp_max_abs_(v);
        float d = amax / 127.0f;
        i32 q = 0;
        if (amax > 0.0f) {
            q = (i32)__builtin_rintf(v / d);
            if (q > 127) q = 127;
            if (q < -127) q = -127;
        }
        lds_xq[blk_i * 32u + lane] = (i8)q;
        if (lane == 0u) lds_xd[blk_i] = d;
    }
    BARRIER();

    u32 unit  = block * 8u + wave;
    u32 after = unit + 128u;
    u32 claimed = 0u;
    u32 ready = 0u;
    u32 asked_ue = 0xffffffffu;
    u32 seen_done = 0u;
    u32 prev_ue = 0xffffffffu;
    i32 ylo[2], yhi[2];
    float yd[2];
    u32 d_slot = 0u;
    i32 d_id = -1;

    #define MFQ8_ASK_(U_) do { \
        u32 aue_ = uni_u32_((U_) >> 8); \
        asked_ue = aue_; \
        if (lane == 0u) ready = mfq8_ld_acq_nowait_idx_(st_done, aue_); \
    } while (0)
    #define MFQ8_CLAIM_() do { \
        if (lane == 0u) claimed = mfq8_atomic_add_u32_(st_claims, 1u); \
    } while (0)
    #define MFQ8_LOAD_DOWN_(U_) do { \
        u32 ue_ = uni_u32_((U_) >> 8); \
        u32 ebit_ = 1u << ue_; \
        if ((seen_done & ebit_) == 0u) { \
            u32 r_ = 0u; \
            if (asked_ue == ue_) { \
                r_ = mfq8_wait_u32_(ready); \
            } else { \
                if (lane == 0u) r_ = mfq8_ld_acq_idx_(st_done, ue_); \
            } \
            while (__builtin_amdgcn_readfirstlane((int)r_) < 16) { \
                __builtin_amdgcn_s_sleep(4); \
                if (lane == 0u) r_ = mfq8_ld_acq_idx_(st_done, ue_); \
            } \
            mfq8_acq_fence_(); \
            seen_done |= ebit_; \
        } \
        if (ue_ != prev_ue) { \
            d_id   = __builtin_amdgcn_readlane((i32)e_id, (int)ue_); \
            d_slot = (u32)__builtin_amdgcn_readlane((i32)e_slot, (int)ue_); \
            u32 blk0_ = d_slot * 16u + lb; \
            __attribute__((address_space(1))) const i8 * yqb0_ = y_q + (u64)blk0_ * 32u + lq; \
            __attribute__((address_space(1))) const i8 * yqb1_ = yqb0_ + 256u; \
            u32x2 yv0_ = *(const __attribute__((address_space(1))) u32x2 *)yqb0_; \
            u32x2 yv1_ = *(const __attribute__((address_space(1))) u32x2 *)yqb1_; \
            ylo[0] = (i32)yv0_[0]; yhi[0] = (i32)yv0_[1]; \
            ylo[1] = (i32)yv1_[0]; yhi[1] = (i32)yv1_[1]; \
            yd[0]  = mfq8_ld_f32_idx_(y_d, blk0_); \
            yd[1]  = mfq8_ld_f32_idx_(y_d, blk0_ + 8u); \
            prev_ue = ue_; \
        } \
        u32 dex_ = (d_id >= 0) ? (u32)d_id : 0u; \
        u32 dn_idx_ = (dex_ << 11) + ((U_) & 255u) * 8u; \
        mfq8_load_gu_(mfq8_row_ptr_(down, dn_idx_, 544u), mfq8_row_ptr_(down, dn_idx_ + 4u, 544u), lane, wlo, whi, wd); \
    } while (0)

    #pragma clang loop unroll(disable)
    for (u32 n = 0u; n < gate_rows; ++n) {
        u32 grp  = block + (n >> 2) * 16u;
        u32 expi = grp >> 4;
        i32 eid  = __builtin_amdgcn_readlane((i32)e_id, (int)expi);
        u32 slot = (u32)__builtin_amdgcn_readlane((i32)e_slot, (int)expi);
        float gsum = 0.0f, usum = 0.0f;
        if (eid >= 0) {
            #pragma unroll
            for (u32 j = 0u; j < 8u; ++j) {
                u32 xb = lb + 8u * j;
                __attribute__((address_space(3))) const i8 * xp = lds_xq + xb * 32u + lq;
                i32 xlo = (i32)(*(__attribute__((address_space(3))) const u32x2 *)xp)[0];
                i32 xhi = (i32)(*(__attribute__((address_space(3))) const u32x2 *)xp)[1];
                float dx = lds_xd[xb];
                gsum = mfq8_add_dot_(gsum, wlo[j],      whi[j],      wd[j],      xlo, xhi, dx);
                usum = mfq8_add_dot_(usum, wlo[j + 8u], whi[j + 8u], wd[j + 8u], xlo, xhi, dx);
            }
        }
        bool defer_down = (n == gate_rows - 1u) && (expi == (unit >> 8));
        if (n + 2u == gate_rows) {
            MFQ8_ASK_(unit);
        }
        if (n + 1u < gate_rows) {
            u32 ng = block + ((n + 1u) >> 2) * 16u;
            u32 ne = ng >> 4;
            i32 nid = __builtin_amdgcn_readlane((i32)e_id, (int)ne);
            u32 nex = (nid >= 0) ? (u32)nid : 0u;
            u32 nrow = (ng & 15u) * 32u + wave * 4u + ((n + 1u) & 3u);
            u32 gu_idxn = (nex << 9) + nrow;
            mfq8_load_gu_(mfq8_row_ptr_(gate, gu_idxn, 2176u), mfq8_row_ptr_(up, gu_idxn, 2176u), lane, wlo, whi, wd);
        } else if (!defer_down) {
            MFQ8_LOAD_DOWN_(unit);
            if (after < units) {
                if ((seen_done & (1u << (after >> 8))) == 0u) MFQ8_ASK_(after);
                if (units > 256u) MFQ8_CLAIM_();
            }
        }
        u32 half = (n >> 2) & 1u;
        float gs = warp_sum_dpp_(gsum);
        float us = warp_sum_dpp_(usum);
        if (lane == 0u) {
            float gv = (gs == gs && gs > -1e38f && gs < 1e38f) ? gs : 0.0f;
            float uv = (us == us && us > -1e38f && us < 1e38f) ? us : 0.0f;
            lds_glu[half][wave * 4u + (n & 3u)] = (eid >= 0) ? (silu_f32_(gv) * uv) : 0.0f;
        }
        if ((n & 3u) == 3u) {
            BARRIER();
            if (wave == (grp & 7u)) {
                u32 gidx = slot * 16u + (grp & 15u);
                float v = lds_glu[half][lane];
                float amax = mfq8_warp_max_abs_(v);
                float d = amax / 127.0f;
                i32 q = 0;
                if (amax > 0.0f) {
                    q = (i32)__builtin_rintf(v / d);
                    if (q > 127) q = 127;
                    if (q < -127) q = -127;
                }
                y_q[gidx * 32u + lane] = (i8)q;
                if (lane == 0u) {
                    mfq8_st_f32_idx_(y_d, gidx, d);
                    (void)mfq8_rel_add_idx_(st_done, expi, 1u);
                }
            }
            if (defer_down) {
                MFQ8_LOAD_DOWN_(unit);
                if (after < units) {
                    if ((seen_done & (1u << (after >> 8))) == 0u) MFQ8_ASK_(after);
                    if (units > 256u) MFQ8_CLAIM_();
                }
            }
        }
    }

    #pragma clang loop unroll(disable)
    while (true) {
        float sum[8];
        #pragma unroll
        for (u32 r = 0u; r < 8u; ++r) {
            sum[r] = 0.0f;
            if (d_id >= 0) {
                float a0 = mfq8_add_dot_(0.0f, wlo[2u * r],      whi[2u * r],      wd[2u * r],      ylo[0], yhi[0], yd[0]);
                sum[r]   = mfq8_add_dot_(a0,   wlo[2u * r + 1u], whi[2u * r + 1u], wd[2u * r + 1u], ylo[1], yhi[1], yd[1]);
            }
        }
        u32 row = (unit & 255u) * 8u;
        u32 s_save = d_slot;
        i32 id_save = d_id;
        bool more = (after < units);
        u32 nxt_after = units;
        if (more && units > 256u) {
            nxt_after = uni_u32_(256u + (u32)__builtin_amdgcn_readlane((int)mfq8_wait_u32_(claimed), 0));
        }
        if (more) {
            MFQ8_LOAD_DOWN_(after);
            unit = after;
            after = nxt_after;
            if (after < units && units > 256u) {
                if ((seen_done & (1u << (after >> 8))) == 0u) MFQ8_ASK_(after);
                MFQ8_CLAIM_();
            }
        }
        #pragma unroll
        for (u32 r = 0u; r < 8u; ++r) {
            float v = warp_sum_dpp_(sum[r]);
            if (lane == 0u) {
                bool okv = (id_save >= 0) && (v == v && v > -1e38f && v < 1e38f);
                down_out[s_save * 2064u + row + r] = okv ? v : 0.0f;
            }
        }
        if (!more) break;
    }
    #undef MFQ8_LOAD_DOWN_
    #undef MFQ8_CLAIM_
    #undef MFQ8_ASK_

    /* Barrier 1: check atomic return before sleeping (skips wasted 256-cycle sleep & lets last wave proceed immediately!) */
    u32 ex_cnt = 0u;
    if (lane == 0u) ex_cnt = mfq8_rel_add_u32_(st_exited, 1u) + 1u;
    while (__builtin_amdgcn_readfirstlane((int)ex_cnt) < 128) {
        __builtin_amdgcn_s_sleep(4);
        if (lane == 0u) ex_cnt = mfq8_ld_acq_u32_(st_exited);
    }
    mfq8_acq_fence_();

    u32 out_r = (block * 8u + wave) * 16u + lane;
    if (lane < 16u) {
        float dv[8];
        #pragma unroll
        for (u32 s = 0u; s < 8u; ++s) {
            dv[s] = (lds_ids[s] >= 0) ? down_out[s * 2064u + out_r] : 0.0f;
        }
        float acc = 0.0f;
        #pragma unroll
        for (u32 s = 0u; s < 8u; ++s) {
            if (lds_ids[s] >= 0) acc += lds_probs[s] * dv[s];
        }
        dst[out_r] = acc;
    }

    u32 prev_r = 0u;
    if (lane == 0u) prev_r = mfq8_rel_add_u32_(st_reduced, 1u);
    if (__builtin_amdgcn_readfirstlane((int)prev_r) == 127) {
        if (lane < 8u) mfq8_st_glc_idx_(st_done, lane, 0u);
        if (lane == 0u) {
            mfq8_st_glc_u32_(st_claims, 0u);
            mfq8_st_glc_u32_(st_exited, 0u);
            mfq8_st_glc_u32_(st_reduced, 0u);
        }
        __asm__ volatile("s_waitcnt_vscnt null, 0" ::: "memory");
    }"""

        exp_dedup = ("""    i32 route0 = ids_at_(lane);
    i32 route1 = ids_at_(lane + 32u);
    u32 e_id0 = 0u, e_id1 = 0u, e_lo0 = 0u, e_lo1 = 0u, e_hi0 = 0u, e_hi1 = 0u, e_cnt = 0u;
    #pragma clang loop unroll(disable)
    for (u32 s = 0u; s < """ + str(t_count * 8) + r"""u; ++s) {
        i32 ex = (s < 32u) ? __builtin_amdgcn_readlane(route0, (int)s) : __builtin_amdgcn_readlane(route1, (int)(s - 32u));
        u64 self = 1ULL << s;
        u64 same = self;
        if (ex >= 0) {
            same = (u64)(u32)__builtin_amdgcn_ballot_w32(route0 == ex)
                 | ((u64)(u32)__builtin_amdgcn_ballot_w32(route1 == ex) << 32);
            const u64 kOnes = 0x0101010101010101ULL;
            same &= ((~same & (0x7fULL * kOnes)) + kOnes) ^ (~same & (0x80ULL * kOnes));
            if (!(same & self)) same = self;
            else if (same & (self - 1ULL)) continue;
        }
        if (lane == e_cnt) { e_id0 = (u32)ex; e_lo0 = (u32)same; e_hi0 = (u32)(same >> 32); }
        if (lane + 32u == e_cnt) { e_id1 = (u32)ex; e_lo1 = (u32)same; e_hi1 = (u32)(same >> 32); }
        ++e_cnt;
    }
    #define MFQ8_E_ID_(E_)    (((E_) < 32u) ? __builtin_amdgcn_readlane((i32)e_id0, (int)(E_)) : __builtin_amdgcn_readlane((i32)e_id1, (int)((E_) - 32u)))
    #define MFQ8_E_SLOTS_(E_) (((E_) < 32u) ? ((u64)(u32)__builtin_amdgcn_readlane((i32)e_lo0, (int)(E_)) | ((u64)(u32)__builtin_amdgcn_readlane((i32)e_hi0, (int)(E_)) << 32)) : ((u64)(u32)__builtin_amdgcn_readlane((i32)e_lo1, (int)((E_) - 32u)) | ((u64)(u32)__builtin_amdgcn_readlane((i32)e_hi1, (int)((E_) - 32u)) << 32)))""") if two_parts else ("""    i32 route0 = (lane < """ + str(t_count * 8) + r"""u) ? ids_at_(lane) : -2147483647;
    u32 e_id0 = 0u, e_lo0 = 0u, e_cnt = 0u;
    #pragma clang loop unroll(disable)
    for (u32 s = 0u; s < """ + str(t_count * 8) + r"""u; ++s) {
        i32 ex = __builtin_amdgcn_readlane(route0, (int)s);
        u64 self = 1ULL << s;
        u64 same = self;
        if (ex >= 0) {
            same = (u64)(u32)__builtin_amdgcn_ballot_w32(route0 == ex);
            const u64 kOnes = 0x0101010101010101ULL;
            same &= ((~same & (0x7fULL * kOnes)) + kOnes) ^ (~same & (0x80ULL * kOnes));
            if (!(same & self)) same = self;
            else if (same & (self - 1ULL)) continue;
        }
        if (lane == e_cnt) { e_id0 = (u32)ex; e_lo0 = (u32)same; }
        ++e_cnt;
    }
    #define MFQ8_E_ID_(E_)    __builtin_amdgcn_readlane((i32)e_id0, (int)(E_))
    #define MFQ8_E_SLOTS_(E_) ((u64)(u32)__builtin_amdgcn_readlane((i32)e_lo0, (int)(E_)))""")

        return f"""
    __attribute__((address_space(3), aligned(16))) static i8 lds_xq[{t_count} * 2048];
    __attribute__((address_space(3), aligned(16))) static float lds_xd[{t_count} * 64];
    __attribute__((address_space(3), aligned(16))) static float lds_glu[2][{t_count}][32];
    __attribute__((address_space(3), aligned(16))) static i32 lds_ids[{t_count} * 8];
    __attribute__((address_space(3), aligned(16))) static float lds_probs[{t_count} * 8];

    const u32 tid   = LID_X();
    const u32 lane  = tid & 31u;
    const u32 wave  = uni_u32_(tid >> 5);
    const u32 block = uni_u32_(WG_X());
    const u32 lb    = lane >> 2;
    const u32 lq    = (lane & 3u) * 8u;

    __attribute__((address_space(1))) u32   * st_done    = (__attribute__((address_space(1))) u32 *)(ws + 0u);
    __attribute__((address_space(1))) u32   * st_claims  = (__attribute__((address_space(1))) u32 *)(ws + {st_cl_off}u);
    __attribute__((address_space(1))) u32   * st_exited  = (__attribute__((address_space(1))) u32 *)(ws + {st_ex_off}u);
    __attribute__((address_space(1))) u32   * st_reduced = (__attribute__((address_space(1))) u32 *)(ws + {st_rd_off}u);
    __attribute__((address_space(1))) i8    * y_q        = (__attribute__((address_space(1))) i8 *)(ws + {y_q_off}u);
    __attribute__((address_space(1))) float * y_d        = (__attribute__((address_space(1))) float *)(ws + {y_d_off}u);
    __attribute__((address_space(1))) float * down_out   = (__attribute__((address_space(1))) float *)(ws + {dn_off}u);
    __attribute__((address_space(1))) u32   * dbg_u      = (__attribute__((address_space(1))) u32 *)(ws + 585728u);

    #define ids_at_(SL_) (((SL_) < {t_count * 8}u) ? mfq8_ld_i32_byte_(ids, (u64)((SL_) >> 3) * ids_nb1 + (u64)((SL_) & 7u) * 4u) : -2147483647)

    for (u32 jb = 0u; jb < {t_count * 8}u; ++jb) {{
        u32 blk_i = wave + jb * 8u;
        u32 tk = blk_i >> 6;
        u32 bi = blk_i & 63u;
        const float * xp = (const float *)((const u8 *)x_f32 + (u64)tk * x_nb1);
        float v = xp[bi * 32u + lane];
        float amax = mfq8_warp_max_abs_(v);
        float d = amax / 127.0f;
        i32 q = 0;
        if (amax > 0.0f) {{
            q = (i32)__builtin_rintf(v / d);
            if (q > 127) q = 127;
            if (q < -127) q = -127;
        }}
        lds_xq[blk_i * 32u + lane] = (i8)q;
        if (lane == 0u) lds_xd[blk_i] = d;
    }}
    if (tid < {t_count * 8}u) {{
        u32 tk = tid >> 3, sl = tid & 7u;
        lds_ids[tid] = mfq8_ld_i32_byte_(ids, (u64)tk * ids_nb1 + (u64)sl * 4u);
        lds_probs[tid] = mfq8_ld_f32_byte_(probs, (u64)tk * probs_nb1 + (u64)sl * 4u);
    }}

{exp_dedup}
    #undef ids_at_
    const u32 n_exp = uni_u32_(e_cnt);
    const u32 groups = n_exp * 16u;
    const u32 units  = n_exp * 256u;
    const u32 gate_rows = (groups > block) ? (((groups - block + {k_blocks - 1}u) / {k_blocks}u) * 4u) : 0u;

    i32 wlo[16], whi[16];
    f16 wd[16];
    if (gate_rows > 0u) {{
        u32 g0 = block;
        u32 e0 = g0 >> 4;
        i32 id0 = MFQ8_E_ID_(e0);
        u32 ex0 = (id0 >= 0) ? (u32)id0 : 0u;
        u32 row0 = (g0 & 15u) * 32u + wave * 4u;
        u32 gu_idx0 = (ex0 << 9) + row0;
        mfq8_load_gu_(mfq8_row_ptr_(gate, gu_idx0, 2176u), mfq8_row_ptr_(up, gu_idx0, 2176u), lane, wlo, whi, wd);
    }}
    BARRIER();

    u32 unit  = block * 8u + wave;
    u32 after = unit + {k_waves}u;
    u64 seen_done = 0ULL;
    u64 d_users = 0ULL;
    i32 d_id = -1;

    #define MFQ8_LOAD_DOWN_(U_) do {{ \\
        u32 ue_ = uni_u32_((U_) >> 8); \\
        u64 ebit_ = 1ULL << ue_; \\
        d_users = MFQ8_E_SLOTS_(ue_); \\
        if ((seen_done & ebit_) == 0ULL) {{ \\
            u32 need_ = (u32)__builtin_popcountll(d_users) * 16u; \\
            u32 r_ = 0u, spins_ = 0u; \\
            while (1) {{ \\
                if (lane == 0u) r_ = mfq8_ld_acq_idx_(st_done, ue_); \\
                if (__builtin_amdgcn_readfirstlane((int)r_) >= (int)need_) break; \\
                __builtin_amdgcn_s_sleep(4); \\
                if (++spins_ > 1000000u) {{ \\
                    if (lane == 0u) {{ \\
                        u32 rv_ = r_; \\
                        u32 widx_ = (block * 8u + wave) & 255u; \\
                        mfq8_st_glc_idx_(dbg_u, widx_, (1u << 28) | ((ue_ & 0x3fu) << 22) | ((need_ & 0xffu) << 14) | ((rv_ & 0xffu) << 6) | (n_exp & 0x3fu)); \\
                        mfq8_st_glc_idx_(dbg_u, 256u + widx_, (1u << 28) | (((U_) & 0x3fffu) << 14) | (gate_rows & 0x3fffu)); \\
                        mfq8_st_glc_idx_(dbg_u, 768u, 0xdead0001u); \\
                    }} \\
                    break; \\
                }} \\
            }} \\
            mfq8_acq_fence_(); \\
            seen_done |= ebit_; \\
        }} \\
        d_id = MFQ8_E_ID_(ue_); \\
        u32 dex_ = (d_id >= 0) ? (u32)d_id : 0u; \\
        u32 dn_idx_ = (dex_ << 11) + ((U_) & 255u) * 8u; \\
        mfq8_load_gu_(mfq8_row_ptr_(down, dn_idx_, 544u), mfq8_row_ptr_(down, dn_idx_ + 4u, 544u), lane, wlo, whi, wd); \\
    }} while (0)

    #pragma clang loop unroll(disable)
    for (u32 n = 0u; n < gate_rows; ++n) {{
        u32 grp  = block + (n >> 2) * {k_blocks}u;
        u32 expi = grp >> 4;
        i32 eid  = MFQ8_E_ID_(expi);
        u64 slots = MFQ8_E_SLOTS_(expi);
        bool defer_down = (n == gate_rows - 1u) && (expi == (unit >> 8));
        float gs_t[{t_count}], us_t[{t_count}];
        #pragma unroll
        for (u32 t = 0u; t < {t_count}u; ++t) {{
            gs_t[t] = 0.0f; us_t[t] = 0.0f;
            if (eid >= 0 && mfq8_slot_of_(slots, t) >= 0) {{
                #pragma unroll
                for (u32 j = 0u; j < 8u; ++j) {{
                    u32 xb = t * 64u + lb + 8u * j;
                    __attribute__((address_space(3))) const i8 * xp = lds_xq + xb * 32u + lq;
                    i32 xlo = (i32)(*(__attribute__((address_space(3))) const u32x2 *)xp)[0];
                    i32 xhi = (i32)(*(__attribute__((address_space(3))) const u32x2 *)xp)[1];
                    float dx = lds_xd[xb];
                    gs_t[t] = mfq8_add_dot_(gs_t[t], wlo[j],      whi[j],      wd[j],      xlo, xhi, dx);
                    us_t[t] = mfq8_add_dot_(us_t[t], wlo[j + 8u], whi[j + 8u], wd[j + 8u], xlo, xhi, dx);
                }}
            }}
        }}
        if (n + 1u < gate_rows) {{
            u32 ng = block + ((n + 1u) >> 2) * {k_blocks}u;
            u32 ne = ng >> 4;
            i32 nid = MFQ8_E_ID_(ne);
            u32 nex = (nid >= 0) ? (u32)nid : 0u;
            u32 nrow = (ng & 15u) * 32u + wave * 4u + ((n + 1u) & 3u);
            u32 gu_idxn = (nex << 9) + nrow;
            mfq8_load_gu_(mfq8_row_ptr_(gate, gu_idxn, 2176u), mfq8_row_ptr_(up, gu_idxn, 2176u), lane, wlo, whi, wd);
        }} else if (!defer_down) {{
            MFQ8_LOAD_DOWN_(unit);
        }}
        u32 half = (n >> 2) & 1u;
        #pragma unroll
        for (u32 t = 0u; t < {t_count}u; ++t) {{
            if (mfq8_slot_of_(slots, t) < 0) continue;
            float gs = warp_sum_dpp_(gs_t[t]);
            float us = warp_sum_dpp_(us_t[t]);
            if (lane == 0u) {{
                float gv = (gs == gs && gs > -1e38f && gs < 1e38f) ? gs : 0.0f;
                float uv = (us == us && us > -1e38f && us < 1e38f) ? us : 0.0f;
                lds_glu[half][t][wave * 4u + (n & 3u)] = (eid >= 0) ? (silu_f32_(gv) * uv) : 0.0f;
            }}
        }}
        if ((n & 3u) == 3u) {{
            BARRIER();
            u32 t_q = (wave + 8u - (grp & 7u)) & 7u;
            i32 slot_q = (t_q < {t_count}u) ? mfq8_slot_of_(slots, t_q) : -1;
            if (slot_q >= 0) {{
                u32 gidx = (u32)slot_q * 16u + (grp & 15u);
                float v = lds_glu[half][t_q][lane];
                float amax = mfq8_warp_max_abs_(v);
                float d = amax / 127.0f;
                i32 q = 0;
                if (amax > 0.0f) {{
                    q = (i32)__builtin_rintf(v / d);
                    if (q > 127) q = 127;
                    if (q < -127) q = -127;
                }}
                y_q[gidx * 32u + lane] = (i8)q;
                if (lane == 0u) {{
                    mfq8_st_f32_idx_(y_d, gidx, d);
                    (void)mfq8_rel_add_idx_(st_done, expi, 1u);
                }}
            }}
            if (defer_down) {{
                MFQ8_LOAD_DOWN_(unit);
            }}
        }}
    }}
    if (gate_rows == 0u) {{
        MFQ8_LOAD_DOWN_(unit);
    }}

    /* Static strided down loop (zero st_claims atomic, zero starvation, <= 86 iters even at T=8!) */
    #pragma clang loop unroll(disable)
    while (true) {{
        u32 row = (unit & 255u) * 8u;
        u64 users_save = d_users;
        i32 id_save = d_id;
        #pragma clang loop unroll(disable)
        for (u32 t = 0u; t < {t_count}u; ++t) {{
            i32 sl = mfq8_slot_of_(users_save, t);
            if (sl < 0) continue;
            i32 ylo0 = 0, yhi0 = 0, ylo1 = 0, yhi1 = 0;
            float yd0 = 0.0f, yd1 = 0.0f;
            if (id_save >= 0) {{
                u32 blk0 = (u32)sl * 16u + lb;
                __attribute__((address_space(1))) const i8 * yqb0 = y_q + (u64)blk0 * 32u + lq;
                u32x2 yv0 = *(const __attribute__((address_space(1))) u32x2 *)yqb0;
                u32x2 yv1 = *(const __attribute__((address_space(1))) u32x2 *)(yqb0 + 256u);
                ylo0 = (i32)yv0[0]; yhi0 = (i32)yv0[1];
                ylo1 = (i32)yv1[0]; yhi1 = (i32)yv1[1];
                yd0 = mfq8_ld_f32_idx_(y_d, blk0);
                yd1 = mfq8_ld_f32_idx_(y_d, blk0 + 8u);
            }}
            float sum[8];
            #pragma unroll
            for (u32 r = 0u; r < 8u; ++r) {{
                sum[r] = 0.0f;
                if (id_save >= 0) {{
                    float a0 = mfq8_add_dot_(0.0f, wlo[2u * r],      whi[2u * r],      wd[2u * r],      ylo0, yhi0, yd0);
                    sum[r]   = mfq8_add_dot_(a0,   wlo[2u * r + 1u], whi[2u * r + 1u], wd[2u * r + 1u], ylo1, yhi1, yd1);
                }}
            }}
            #pragma unroll
            for (u32 r = 0u; r < 8u; ++r) {{
                float v = warp_sum_dpp_(sum[r]);
                if (lane == 0u) {{
                    bool okv = (id_save >= 0) && (v == v && v > -1e38f && v < 1e38f);
                    mfq8_st_f32_idx_(down_out, (u32)sl * 2048u + row + r, okv ? v : 0.0f);
                }}
            }}
        }}
        bool more = (after < units);
        if (!more) break;
        MFQ8_LOAD_DOWN_(after);
        unit = after;
        after = uni_u32_(after + {k_waves}u);
    }}
    #undef MFQ8_LOAD_DOWN_
    #undef MFQ8_E_ID_
    #undef MFQ8_E_SLOTS_

    u32 ex_cnt = 0u, ex_spins = 0u;
    if (lane == 0u) ex_cnt = mfq8_rel_add_u32_(st_exited, 1u) + 1u;
    while (__builtin_amdgcn_readfirstlane((int)ex_cnt) < {k_waves}) {{
        __builtin_amdgcn_s_sleep(4);
        if (lane == 0u) ex_cnt = mfq8_ld_acq_u32_(st_exited);
        if (++ex_spins > 1000000u) {{
            if (lane == 0u) {{
                mfq8_st_glc_idx_(dbg_u, 512u + ((block * 8u + wave) & 255u), (2u << 28) | ((n_exp & 0x3fu) << 22) | ((units & 0x3fffu) << 8) | (ex_cnt & 0xffu));
                mfq8_st_glc_idx_(dbg_u, 768u, 0xdead0002u);
            }}
            break;
        }}
    }}
    mfq8_acq_fence_();

    u32 out_r = (block * 8u + wave) * 16u + lane;
    if (out_r < 2048u && lane < 16u) {{
        #pragma unroll
        for (u32 t = 0u; t < {t_count}u; ++t) {{
            float acc = 0.0f;
            #pragma unroll
            for (u32 s = 0u; s < 8u; ++s) {{
                if (lds_ids[t * 8u + s] >= 0) acc += lds_probs[t * 8u + s] * down_out[(t * 8u + s) * 2048u + out_r];
            }}
            *(float *)((u8 *)dst + (u64)t * dst_nb1 + (u64)out_r * 4u) = acc;
        }}
    }}

    u32 prev_r = 0u;
    if (lane == 0u) prev_r = mfq8_rel_add_u32_(st_reduced, 1u);
    if (__builtin_amdgcn_readfirstlane((int)prev_r) == {k_waves - 1}) {{
        if (lane < n_exp) mfq8_st_glc_idx_(st_done, lane, 0u);
        if (lane + 32u < n_exp) mfq8_st_glc_idx_(st_done, lane + 32u, 0u);
        if (lane == 0u) {{
            mfq8_st_glc_u32_(st_claims, 0u);
            mfq8_st_glc_u32_(st_exited, 0u);
            mfq8_st_glc_u32_(st_reduced, 0u);
        }}
        __asm__ volatile("s_waitcnt_vscnt null, 0" ::: "memory");
    }}"""

    mfq8_params_m1 = [
        "const u8 * gate", "const u8 * up", "const u8 * down",
        "const float * x_f32", "const i32 * ids", "const float * probs",
        "float * dst", "u8 * ws"
    ]
    mfq8_params_m = mfq8_params_m1 + ["u64 x_nb1", "u64 ids_nb1", "u64 probs_nb1", "u64 dst_nb1"]
    out.append(emit_kernel(
        "k_moe_fused_q8_m1",
        mfq8_params_m1,
        _emit_moe_fused_q8_body(1),
        "amdgpu_flat_work_group_size(256, 256)"))
    for t_cnt in range(2, 9):
        out.append(emit_kernel(
            f"k_moe_fused_q8_m{t_cnt}",
            mfq8_params_m,
            _emit_moe_fused_q8_body(t_cnt),
            "amdgpu_flat_work_group_size(256, 256)"))

    # Persistent 40-block Q8_0 Fused MoE for M=9..16 (K=2048, n_ff=512, n_slots=8).
    # Single-pass unique-expert deduplication with 128-bit slot masks in LDS (44,544 B <= 64 KiB).
    # Requires ws >= 1,179,648 B (1.125 MiB): st_done[128], claims/exited/reduced, y_q, y_d, down_out, dbg_u.
    def _emit_moe_fused_q8_m16_body():
        return r"""
    __attribute__((address_space(3), aligned(16))) static i8 lds_xq[16 * 2048];
    __attribute__((address_space(3), aligned(16))) static float lds_xd[16 * 64];
    __attribute__((address_space(3), aligned(16))) static float lds_glu[2][16][32];
    __attribute__((address_space(3), aligned(16))) static i32 lds_ids[128];
    __attribute__((address_space(3), aligned(16))) static float lds_probs[128];
    __attribute__((address_space(3), aligned(16))) static i32 lds_eid[128];
    __attribute__((address_space(3), aligned(16))) static u32 lds_eslots[128 * 4];
    __attribute__((address_space(3), aligned(16))) static u32 lds_nexp;

    const u32 tid   = LID_X();
    const u32 lane  = tid & 31u;
    const u32 wave  = uni_u32_(tid >> 5);
    const u32 block = uni_u32_(WG_X());
    const u32 lb    = lane >> 2;
    const u32 lq    = (lane & 3u) * 8u;
    const u32 mt    = uni_u32_(m_tok <= 16u ? m_tok : 16u);

    __attribute__((address_space(1))) u32   * st_done    = (__attribute__((address_space(1))) u32 *)(ws + 0u);
    __attribute__((address_space(1))) u32   * st_claims  = (__attribute__((address_space(1))) u32 *)(ws + 512u);
    __attribute__((address_space(1))) u32   * st_exited  = (__attribute__((address_space(1))) u32 *)(ws + 576u);
    __attribute__((address_space(1))) u32   * st_reduced = (__attribute__((address_space(1))) u32 *)(ws + 640u);
    __attribute__((address_space(1))) i8    * y_q        = (__attribute__((address_space(1))) i8 *)(ws + 1024u);
    __attribute__((address_space(1))) float * y_d        = (__attribute__((address_space(1))) float *)(ws + 66560u);
    __attribute__((address_space(1))) float * down_out   = (__attribute__((address_space(1))) float *)(ws + 74752u);
    __attribute__((address_space(1))) u32   * dbg_u      = (__attribute__((address_space(1))) u32 *)(ws + 1123328u);

    #define MFQ8_SLOT16_(E0_, E1_, E2_, E3_, T_) ({ \
        u32 _t = (T_); \
        u32 _w = (_t < 4u) ? (E0_) : ((_t < 8u) ? (E1_) : ((_t < 12u) ? (E2_) : (E3_))); \
        u32 _o = (_w >> ((_t & 3u) * 8u)) & 0xffu; \
        (_o == 0u) ? -1 : (i32)(_t * 8u + (u32)__builtin_ctz(_o)); \
    })

    if (tid < 128u) {
        u32 tk = tid >> 3, sl = tid & 7u;
        bool ok = (tk < mt);
        lds_ids[tid] = ok ? mfq8_ld_i32_byte_(ids, (u64)tk * ids_nb1 + (u64)sl * 4u) : -1;
        lds_probs[tid] = ok ? mfq8_ld_f32_byte_(probs, (u64)tk * probs_nb1 + (u64)sl * 4u) : 0.0f;
    }
    for (u32 jb = 0u; jb < 128u; ++jb) {
        u32 blk_i = wave + jb * 8u;
        u32 tk = blk_i >> 6;
        if (tk >= mt) break;
        u32 bi = blk_i & 63u;
        const float * xp = (const float *)((const u8 *)x_f32 + (u64)tk * x_nb1);
        float v = xp[bi * 32u + lane];
        float amax = mfq8_warp_max_abs_(v);
        float d = amax / 127.0f;
        i32 q = 0;
        if (amax > 0.0f) {
            q = (i32)__builtin_rintf(v / d);
            if (q > 127) q = 127;
            if (q < -127) q = -127;
        }
        lds_xq[blk_i * 32u + lane] = (i8)q;
        if (lane == 0u) lds_xd[blk_i] = d;
    }
    BARRIER();

    if (wave == 0u) {
        i32 r0 = lds_ids[lane];
        i32 r1 = lds_ids[lane + 32u];
        i32 r2 = lds_ids[lane + 64u];
        i32 r3 = lds_ids[lane + 96u];
        u32 e_cnt = 0u;
        u32 s_lim = mt * 8u;
        #pragma clang loop unroll(disable)
        for (u32 s = 0u; s < s_lim; ++s) {
            u32 w = s >> 5, sl = s & 31u;
            i32 ex = (w == 0u) ? __builtin_amdgcn_readlane(r0, (int)sl)
                   : (w == 1u) ? __builtin_amdgcn_readlane(r1, (int)sl)
                   : (w == 2u) ? __builtin_amdgcn_readlane(r2, (int)sl)
                               : __builtin_amdgcn_readlane(r3, (int)sl);
            if (ex < 0) continue;
            u32 m0 = (u32)__builtin_amdgcn_ballot_w32(r0 == ex);
            u32 m1 = (u32)__builtin_amdgcn_ballot_w32(r1 == ex);
            u32 m2 = (u32)__builtin_amdgcn_ballot_w32(r2 == ex);
            u32 m3 = (u32)__builtin_amdgcn_ballot_w32(r3 == ex);
            const u32 kOnes = 0x01010101u;
            m0 &= ((~m0 & 0x7f7f7f7fu) + kOnes) ^ (~m0 & 0x80808080u);
            m1 &= ((~m1 & 0x7f7f7f7fu) + kOnes) ^ (~m1 & 0x80808080u);
            m2 &= ((~m2 & 0x7f7f7f7fu) + kOnes) ^ (~m2 & 0x80808080u);
            m3 &= ((~m3 & 0x7f7f7f7fu) + kOnes) ^ (~m3 & 0x80808080u);
            u32 mw = (w == 0u) ? m0 : ((w == 1u) ? m1 : ((w == 2u) ? m2 : m3));
            u32 self_bit = 1u << sl;
            if ((mw & self_bit) == 0u) {
                m0 = (w == 0u) ? self_bit : 0u;
                m1 = (w == 1u) ? self_bit : 0u;
                m2 = (w == 2u) ? self_bit : 0u;
                m3 = (w == 3u) ? self_bit : 0u;
            } else {
                bool earlier = ((w > 0u) && m0 != 0u) || ((w > 1u) && m1 != 0u)
                            || ((w > 2u) && m2 != 0u) || ((mw & (self_bit - 1u)) != 0u);
                if (earlier) continue;
            }
            if (lane == 0u) {
                lds_eid[e_cnt] = ex;
                lds_eslots[e_cnt * 4u + 0u] = m0;
                lds_eslots[e_cnt * 4u + 1u] = m1;
                lds_eslots[e_cnt * 4u + 2u] = m2;
                lds_eslots[e_cnt * 4u + 3u] = m3;
            }
            ++e_cnt;
        }
        if (lane == 0u) lds_nexp = e_cnt;
    }
    BARRIER();

    const u32 n_exp = uni_u32_(lds_nexp);
    const u32 groups = n_exp * 16u;
    const u32 units  = n_exp * 256u;
    const u32 gate_rows = (groups > block) ? (((groups - block + 39u) / 40u) * 4u) : 0u;

    i32 wlo[16], whi[16];
    f16 wd[16];
    if (gate_rows > 0u) {
        u32 g0 = block;
        u32 e0 = g0 >> 4;
        u32 ex0 = (u32)lds_eid[e0];
        u32 row0 = (g0 & 15u) * 32u + wave * 4u;
        u32 gu_idx0 = (ex0 << 9) + row0;
        mfq8_load_gu_(mfq8_row_ptr_(gate, gu_idx0, 2176u), mfq8_row_ptr_(up, gu_idx0, 2176u), lane, wlo, whi, wd);
    }

    u32 unit  = block * 8u + wave;
    u32 after = unit + 320u;
    u64 seen0 = 0ULL, seen1 = 0ULL;
    u32 d_es0 = 0u, d_es1 = 0u, d_es2 = 0u, d_es3 = 0u;
    i32 d_id = -1;

    #define MFQ8_LOAD_DOWN16_(U_) do { \
        u32 ue_ = uni_u32_((U_) >> 8); \
        u32 eb_ = (ue_ < 64u) ? ((seen0 & (1ULL << ue_)) != 0ULL) : ((seen1 & (1ULL << (ue_ - 64u))) != 0ULL); \
        d_es0 = lds_eslots[ue_ * 4u + 0u]; \
        d_es1 = lds_eslots[ue_ * 4u + 1u]; \
        d_es2 = lds_eslots[ue_ * 4u + 2u]; \
        d_es3 = lds_eslots[ue_ * 4u + 3u]; \
        if (!eb_) { \
            u32 need_ = (u32)(__builtin_popcount(d_es0) + __builtin_popcount(d_es1) + __builtin_popcount(d_es2) + __builtin_popcount(d_es3)) * 16u; \
            u32 r_ = 0u, spins_ = 0u; \
            while (1) { \
                if (lane == 0u) r_ = mfq8_ld_acq_idx_(st_done, ue_); \
                if (__builtin_amdgcn_readfirstlane((int)r_) >= (int)need_) break; \
                __builtin_amdgcn_s_sleep(4); \
                if (++spins_ > 1000000u) { \
                    if (lane == 0u) { \
                        u32 widx_ = (block * 8u + wave) & 255u; \
                        mfq8_st_glc_idx_(dbg_u, widx_, (1u << 28) | ((ue_ & 0x7fu) << 21) | ((need_ & 0xffu) << 13) | ((r_ & 0xffu) << 5)); \
                        mfq8_st_glc_idx_(dbg_u, 256u + widx_, (1u << 28) | (((U_) & 0x7fffu) << 13) | (gate_rows & 0x1fffu)); \
                        mfq8_st_glc_idx_(dbg_u, 768u, 0xdead0016u); \
                    } \
                    break; \
                } \
            } \
            mfq8_acq_fence_(); \
            if (ue_ < 64u) seen0 |= (1ULL << ue_); \
            else seen1 |= (1ULL << (ue_ - 64u)); \
        } \
        d_id = lds_eid[ue_]; \
        u32 dex_ = (d_id >= 0) ? (u32)d_id : 0u; \
        u32 dn_idx_ = (dex_ << 11) + ((U_) & 255u) * 8u; \
        mfq8_load_gu_(mfq8_row_ptr_(down, dn_idx_, 544u), mfq8_row_ptr_(down, dn_idx_ + 4u, 544u), lane, wlo, whi, wd); \
    } while (0)

    #pragma clang loop unroll(disable)
    for (u32 n = 0u; n < gate_rows; ++n) {
        u32 grp  = block + (n >> 2) * 40u;
        u32 expi = grp >> 4;
        u32 es0 = lds_eslots[expi * 4u + 0u];
        u32 es1 = lds_eslots[expi * 4u + 1u];
        u32 es2 = lds_eslots[expi * 4u + 2u];
        u32 es3 = lds_eslots[expi * 4u + 3u];
        bool defer_down = (n == gate_rows - 1u) && (units > 0u) && (unit < units) && (expi == (unit >> 8));
        u32 half = (n >> 2) & 1u;
        #pragma clang loop unroll(disable)
        for (u32 t = 0u; t < mt; ++t) {
            if (MFQ8_SLOT16_(es0, es1, es2, es3, t) < 0) continue;
            float gs_ = 0.0f, us_ = 0.0f;
            #pragma unroll
            for (u32 j = 0u; j < 8u; ++j) {
                u32 xb = t * 64u + lb + 8u * j;
                __attribute__((address_space(3))) const i8 * xp = lds_xq + xb * 32u + lq;
                i32 xlo = (i32)(*(__attribute__((address_space(3))) const u32x2 *)xp)[0];
                i32 xhi = (i32)(*(__attribute__((address_space(3))) const u32x2 *)xp)[1];
                float dx = lds_xd[xb];
                gs_ = mfq8_add_dot_(gs_, wlo[j],      whi[j],      wd[j],      xlo, xhi, dx);
                us_ = mfq8_add_dot_(us_, wlo[j + 8u], whi[j + 8u], wd[j + 8u], xlo, xhi, dx);
            }
            float gs = warp_sum_dpp_(gs_);
            float us = warp_sum_dpp_(us_);
            if (lane == 0u) {
                float gv = (gs == gs && gs > -1e38f && gs < 1e38f) ? gs : 0.0f;
                float uv = (us == us && us > -1e38f && us < 1e38f) ? us : 0.0f;
                lds_glu[half][t][wave * 4u + (n & 3u)] = silu_f32_(gv) * uv;
            }
        }
        if (n + 1u < gate_rows) {
            u32 ng = block + ((n + 1u) >> 2) * 40u;
            u32 ne = ng >> 4;
            u32 nex = (u32)lds_eid[ne];
            u32 nrow = (ng & 15u) * 32u + wave * 4u + ((n + 1u) & 3u);
            u32 gu_idxn = (nex << 9) + nrow;
            mfq8_load_gu_(mfq8_row_ptr_(gate, gu_idxn, 2176u), mfq8_row_ptr_(up, gu_idxn, 2176u), lane, wlo, whi, wd);
        } else if (!defer_down && unit < units) {
            MFQ8_LOAD_DOWN16_(unit);
        }
        if ((n & 3u) == 3u) {
            BARRIER();
            #pragma unroll
            for (u32 tb = 0u; tb < 2u; ++tb) {
                u32 t_q = tb * 8u + ((wave + 8u - (grp & 7u)) & 7u);
                i32 slot_q = (t_q < mt) ? MFQ8_SLOT16_(es0, es1, es2, es3, t_q) : -1;
                if (slot_q >= 0) {
                    u32 gidx = (u32)slot_q * 16u + (grp & 15u);
                    float v = lds_glu[half][t_q][lane];
                    float amax = mfq8_warp_max_abs_(v);
                    float d = amax / 127.0f;
                    i32 q = 0;
                    if (amax > 0.0f) {
                        q = (i32)__builtin_rintf(v / d);
                        if (q > 127) q = 127;
                        if (q < -127) q = -127;
                    }
                    y_q[gidx * 32u + lane] = (i8)q;
                    if (lane == 0u) {
                        mfq8_st_f32_idx_(y_d, gidx, d);
                        (void)mfq8_rel_add_idx_(st_done, expi, 1u);
                    }
                }
            }
            if (defer_down) {
                MFQ8_LOAD_DOWN16_(unit);
            }
        }
    }
    if (gate_rows == 0u && unit < units) {
        MFQ8_LOAD_DOWN16_(unit);
    }

    if (unit < units) {
        #pragma clang loop unroll(disable)
        while (true) {
            u32 row = (unit & 255u) * 8u;
            u32 es0_s = d_es0, es1_s = d_es1, es2_s = d_es2, es3_s = d_es3;
            i32 id_save = d_id;
            #pragma clang loop unroll(disable)
            for (u32 t = 0u; t < mt; ++t) {
                i32 sl = MFQ8_SLOT16_(es0_s, es1_s, es2_s, es3_s, t);
                if (sl < 0) continue;
                i32 ylo0 = 0, yhi0 = 0, ylo1 = 0, yhi1 = 0;
                float yd0 = 0.0f, yd1 = 0.0f;
                if (id_save >= 0) {
                    u32 blk0 = (u32)sl * 16u + lb;
                    __attribute__((address_space(1))) const i8 * yqb0 = y_q + (u64)blk0 * 32u + lq;
                    u32x2 yv0 = *(const __attribute__((address_space(1))) u32x2 *)yqb0;
                    u32x2 yv1 = *(const __attribute__((address_space(1))) u32x2 *)(yqb0 + 256u);
                    ylo0 = (i32)yv0[0]; yhi0 = (i32)yv0[1];
                    ylo1 = (i32)yv1[0]; yhi1 = (i32)yv1[1];
                    yd0 = mfq8_ld_f32_idx_(y_d, blk0);
                    yd1 = mfq8_ld_f32_idx_(y_d, blk0 + 8u);
                }
                float sum[8];
                #pragma unroll
                for (u32 r = 0u; r < 8u; ++r) {
                    sum[r] = 0.0f;
                    if (id_save >= 0) {
                        float a0 = mfq8_add_dot_(0.0f, wlo[2u * r],      whi[2u * r],      wd[2u * r],      ylo0, yhi0, yd0);
                        sum[r]   = mfq8_add_dot_(a0,   wlo[2u * r + 1u], whi[2u * r + 1u], wd[2u * r + 1u], ylo1, yhi1, yd1);
                    }
                }
                #pragma unroll
                for (u32 r = 0u; r < 8u; ++r) {
                    float v = warp_sum_dpp_(sum[r]);
                    if (lane == 0u) {
                        bool okv = (id_save >= 0) && (v == v && v > -1e38f && v < 1e38f);
                        mfq8_st_f32_idx_(down_out, (u32)sl * 2048u + row + r, okv ? v : 0.0f);
                    }
                }
            }
            bool more = (after < units);
            if (!more) break;
            MFQ8_LOAD_DOWN16_(after);
            unit = after;
            after = uni_u32_(after + 320u);
        }
    }
    #undef MFQ8_LOAD_DOWN16_
    #undef MFQ8_SLOT16_

    u32 ex_cnt = 0u, ex_spins = 0u;
    if (lane == 0u) ex_cnt = mfq8_rel_add_u32_(st_exited, 1u) + 1u;
    while (__builtin_amdgcn_readfirstlane((int)ex_cnt) < 320) {
        __builtin_amdgcn_s_sleep(4);
        if (lane == 0u) ex_cnt = mfq8_ld_acq_u32_(st_exited);
        if (++ex_spins > 1000000u) {
            if (lane == 0u) {
                mfq8_st_glc_idx_(dbg_u, 512u + ((block * 8u + wave) & 255u), (2u << 28) | ((n_exp & 0x7fu) << 21) | ((units & 0x1fffu) << 8) | (ex_cnt & 0xffu));
                mfq8_st_glc_idx_(dbg_u, 768u, 0xdead0017u);
            }
            break;
        }
    }
    mfq8_acq_fence_();

    u32 out_r = (block * 8u + wave) * 16u + lane;
    if (out_r < 2048u && lane < 16u) {
        #pragma clang loop unroll(disable)
        for (u32 t = 0u; t < mt; ++t) {
            float acc = 0.0f;
            #pragma unroll
            for (u32 s = 0u; s < 8u; ++s) {
                if (lds_ids[t * 8u + s] >= 0) acc += lds_probs[t * 8u + s] * down_out[(t * 8u + s) * 2048u + out_r];
            }
            *(float *)((u8 *)dst + (u64)t * dst_nb1 + (u64)out_r * 4u) = acc;
        }
    }

    u32 prev_r = 0u;
    if (lane == 0u) prev_r = mfq8_rel_add_u32_(st_reduced, 1u);
    if (__builtin_amdgcn_readfirstlane((int)prev_r) == 319) {
        if (lane < n_exp) mfq8_st_glc_idx_(st_done, lane, 0u);
        if (lane + 32u < n_exp) mfq8_st_glc_idx_(st_done, lane + 32u, 0u);
        if (lane + 64u < n_exp) mfq8_st_glc_idx_(st_done, lane + 64u, 0u);
        if (lane + 96u < n_exp) mfq8_st_glc_idx_(st_done, lane + 96u, 0u);
        if (lane == 0u) {
            mfq8_st_glc_u32_(st_claims, 0u);
            mfq8_st_glc_u32_(st_exited, 0u);
            mfq8_st_glc_u32_(st_reduced, 0u);
        }
        __asm__ volatile("s_waitcnt_vscnt null, 0" ::: "memory");
    }"""

    out.append(emit_kernel(
        "k_moe_fused_q8_m16",
        mfq8_params_m + ["u32 m_tok"],
        _emit_moe_fused_q8_m16_body(),
        "amdgpu_flat_work_group_size(256, 256)"))

    return out
