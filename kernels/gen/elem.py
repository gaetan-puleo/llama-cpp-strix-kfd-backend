"""gfx1151 KFD kernel family module: elem (consolidated <= 26 kernels)."""

from __future__ import annotations

import math
import re
from pathlib import Path

from .common import *  # noqa: F401,F403

# ---------------------------------------------------------------------------
# Basic kernels (15 -> 1: k_fill_f32; also absorbs k_fill_f32_v4x4 from norm_rope)
# ---------------------------------------------------------------------------

def emit_basic_kernels():
    out = []
    # mode: 0 = scalar fill (n elems, wg=256), 1 = v4 fill (n elems, 4/thread), 2 = v4x4 fill (n4 f32x4 vecs, 4x256/WG)
    out.append(emit_kernel("k_fill_f32", ["float * out", "float value", "u32 n", "u32 mode"], r"""
    if (mode == 2u) {
        const u64 wg_base = (u64)WG_X() * 1024ull;
        const u32 tid = LID_X();
        f32x4 * dp = (f32x4 *)out;
        const f32x4 v = {value, value, value, value};
        if (wg_base + 1024ull <= (u64)n) {
            const u64 c0 = wg_base + tid;
            dp[c0 +   0u] = v;
            dp[c0 + 256u] = v;
            dp[c0 + 512u] = v;
            dp[c0 + 768u] = v;
        } else {
            #pragma unroll
            for (u32 k = 0u; k < 4u; ++k) {
                const u64 c = wg_base + (u64)k * 256ull + tid;
                if (c < (u64)n) dp[c] = v;
            }
        }
        return;
    }
    if (mode == 1u) {
        u64 i = ((u64)WG_X() * 256ull + LID_X()) * 4ull;
        if (i < (u64)n) {
            f32x4 v = {value, value, value, value};
            *((f32x4 *)(out + i)) = v;
        }
        return;
    }
    u64 i = (u64)WG_X() * 256ull + LID_X();
    if (i < (u64)n) out[i] = value;
"""))
    return out


# ---------------------------------------------------------------------------
# Unary ops (flagship k_unary_contig_f32_v4 isolated; scalar/f16/bf16 in k_unary_generic)
# ---------------------------------------------------------------------------

def emit_unary_ops():
    out = []
    u_params = ["const u8 * a", "u8 * dst", "u32 op",
                "float p0", "float p1", "float p2", "float p3", "u32 n"]
    out.append(emit_kernel("k_unary_contig_f32_v4", u_params, """
    u64 i = ((u64)WG_X() * 256ull + LID_X()) * 4ull;
    if (i < (u64)n) {
        f32x4 v = *(const f32x4 *) (a + i * 4ull);
        f32x4 r;
        r[0] = unary_eval_(op, v[0], p0, p1, p2, p3);
        r[1] = unary_eval_(op, v[1], p0, p1, p2, p3);
        r[2] = unary_eval_(op, v[2], p0, p1, p2, p3);
        r[3] = unary_eval_(op, v[3], p0, p1, p2, p3);
        *(f32x4 *) (dst + (u64) i * 4u) = r;
    }
"""))
    return out


# ---------------------------------------------------------------------------
# Strided / generic unary, copy, concat (15 -> 4: k_unary_generic, k_copy_contig0_u32_v4,
#   k_copy_generic, k_concat_generic)
# ---------------------------------------------------------------------------

def emit_strided_generic_kernels():
    out = []
    # Vectorized 128-bit (8-elem) and 64/128-bit (4-elem) F32 <-> F16/BF16 conversion helpers
    out.append(r"""
static inline void elem_cvt8_f32_16_(const u8 * sp, u8 * dp, u32 stype, u32 dtype) {
    if (stype == 0u) {
        const f32x4 v0 = *(const f32x4 *) sp;
        const f32x4 v1 = *(const f32x4 *) (sp + 16u);
        u32x4 pk;
        if (dtype == 1u) {
            pk = (u32x4){pack_f16x2_(v0[0], v0[1]), pack_f16x2_(v0[2], v0[3]),
                         pack_f16x2_(v1[0], v1[1]), pack_f16x2_(v1[2], v1[3])};
        } else {
            pk = (u32x4){pack_bf16x2_(v0[0], v0[1]), pack_bf16x2_(v0[2], v0[3]),
                         pack_bf16x2_(v1[0], v1[1]), pack_bf16x2_(v1[2], v1[3])};
        }
        *(u32x4 *) dp = pk;
    } else {
        const u32x4 pk = *(const u32x4 *) sp;
        f32x4 v0, v1;
        if (stype == 1u) {
            v0 = (f32x4){fp16_to_f32((u16)pk[0]), fp16_to_f32((u16)(pk[0] >> 16)),
                         fp16_to_f32((u16)pk[1]), fp16_to_f32((u16)(pk[1] >> 16))};
            v1 = (f32x4){fp16_to_f32((u16)pk[2]), fp16_to_f32((u16)(pk[2] >> 16)),
                         fp16_to_f32((u16)pk[3]), fp16_to_f32((u16)(pk[3] >> 16))};
        } else {
            v0 = (f32x4){bf16_to_f32((u16)pk[0]), bf16_to_f32((u16)(pk[0] >> 16)),
                         bf16_to_f32((u16)pk[1]), bf16_to_f32((u16)(pk[1] >> 16))};
            v1 = (f32x4){bf16_to_f32((u16)pk[2]), bf16_to_f32((u16)(pk[2] >> 16)),
                         bf16_to_f32((u16)pk[3]), bf16_to_f32((u16)(pk[3] >> 16))};
        }
        *(f32x4 *) dp = v0;
        *(f32x4 *) (dp + 16u) = v1;
    }
}
static inline void elem_cvt4_f32_16_(const u8 * sp, u8 * dp, u32 stype, u32 dtype) {
    if (stype == 0u) {
        const f32x4 v = *(const f32x4 *) sp;
        u32x2 pk = (dtype == 1u)
            ? (u32x2){pack_f16x2_(v[0], v[1]), pack_f16x2_(v[2], v[3])}
            : (u32x2){pack_bf16x2_(v[0], v[1]), pack_bf16x2_(v[2], v[3])};
        *(u32x2 *) dp = pk;
    } else {
        const u32x2 pk = *(const u32x2 *) sp;
        f32x4 v;
        if (stype == 1u) {
            v = (f32x4){fp16_to_f32((u16)pk[0]), fp16_to_f32((u16)(pk[0] >> 16)),
                        fp16_to_f32((u16)pk[1]), fp16_to_f32((u16)(pk[1] >> 16))};
        } else {
            v = (f32x4){bf16_to_f32((u16)pk[0]), bf16_to_f32((u16)(pk[0] >> 16)),
                        bf16_to_f32((u16)pk[1]), bf16_to_f32((u16)(pk[1] >> 16))};
        }
        *(f32x4 *) dp = v;
    }
}
""")

    # mode: 0 = generic strided, 1 = contiguous any float type (ne0=n, supports op==30 fill p0), 2 = strided f32 v4
    out.append(emit_kernel("k_unary_generic",
        ["const u8 * a", "u8 * dst", "u32 type", "u32 op",
         "float p0", "float p1", "float p2", "float p3",
         "u32 ne0", "u32 ne1", "u32 ne2", "u32 ne3",
         "u64 a_nb0", "u64 a_nb1", "u64 a_nb2", "u64 a_nb3",
         "u64 d_nb0", "u64 d_nb1", "u64 d_nb2", "u64 d_nb3",
         "u32 mode"], r"""
    if (mode == 1u) {
        u64 i = (u64)WG_X() * 256ull + LID_X();
        if (i >= (u64)ne0) return;
        float y;
        if (op == 30u) {
            y = p0;
        } else {
            u64 off = (type == 0u) ? (i * 4ull) : (i * 2ull);
            float x = load_float_type(a, off, type);
            y = unary_eval_(op, x, p0, p1, p2, p3);
        }
        u64 doff = (type == 0u) ? (i * 4ull) : (i * 2ull);
        store_float_type(dst, doff, type, y);
        return;
    }
    if (mode == 2u) {
        const u32 ne0_4 = ne0 >> 2;
        const u64 total = (u64)ne0_4 * ne1 * ne2 * ne3;
        const u64 gid = (u64)WG_X() * 256u + LID_X();
        if (gid >= total) return;
        u32 i0_4, row;
        if ((ne0_4 & (ne0_4 - 1u)) == 0u) {
            i0_4 = (u32)gid & (ne0_4 - 1u);
            row  = (u32)(gid >> __builtin_ctz(ne0_4));
        } else {
            i0_4 = (u32)(gid % ne0_4);
            row  = (u32)(gid / ne0_4);
        }
        const u32 i1 = row % ne1;
        const u32 rt = row / ne1;
        const u32 i2 = rt % ne2;
        const u32 i3 = rt / ne2;
        f32x4 v = ((const f32x4 *)(a + (u64)i1 * a_nb1 + (u64)i2 * a_nb2 + (u64)i3 * a_nb3))[i0_4];
        f32x4 r;
        #pragma unroll
        for (u32 c = 0u; c < 4u; ++c) {
            float x = v[c];
            if (op == 10u) r[c] = x / (1.0f + fast_expf_(-x));
            else if (op == 7u) r[c] = 1.0f / (1.0f + fast_expf_(-x));
            else if (op == 4u) r[c] = tanhf_(x);
            else if (op == 13u) r[c] = fast_expf_(x);
            else if (op == 15u) r[c] = softplusf_(x);
            else if (op == 6u) r[c] = x > 0.0f ? x : 0.0f;
            else if (op == 2u) r[c] = -x;
            else if (op == 0u) r[c] = fabsf(x);
            else if (op == 29u) r[c] = x * p0 + p1;
            else r[c] = unary_eval_(op, x, p0, p1, p2, p3);
        }
        ((f32x4 *)(dst + (u64)i1 * d_nb1 + (u64)i2 * d_nb2 + (u64)i3 * d_nb3))[i0_4] = r;
        return;
    }
    u64 i = (u64)WG_X() * 256u + LID_X();
    u64 total = (u64)ne0 * ne1 * ne2 * ne3;
    if (i >= total) return;
    u64 t = i;
    u32 i0 = (u32)(t % ne0); t /= ne0;
    u32 i1 = (u32)(t % ne1); t /= ne1;
    u32 i2 = (u32)(t % ne2); t /= ne2;
    u32 i3 = (u32)t;
    u64 ao = (u64)i0 * a_nb0 + (u64)i1 * a_nb1 + (u64)i2 * a_nb2 + (u64)i3 * a_nb3;
    u64 doff = (u64)i0 * d_nb0 + (u64)i1 * d_nb1 + (u64)i2 * d_nb2 + (u64)i3 * d_nb3;
    float x = load_float_type(a, ao, type);
    float y = unary_eval_(op, x, p0, p1, p2, p3);
    store_float_type(dst, doff, type, y);
"""))

    # Flagship isolated hot loop
    out.append(emit_kernel("k_copy_contig0_u32_v4",
        ["const u8 * src", "u8 * dst",
         "u32 ne0", "u32 ne1", "u32 ne2", "u32 ne3",
         "u64 s_nb1", "u64 s_nb2", "u64 s_nb3",
         "u64 d_nb1", "u64 d_nb2", "u64 d_nb3"], """
    const u32 col4 = WG_X() * 256u + LID_X();
    const u32 row = WG_Y();
    if (col4 >= (ne0 >> 2)) return;
    u32 i1 = (ne1 == 1u) ? 0u : (row % ne1);
    u32 rt = (ne1 == 1u) ? row : (row / ne1);
    u32 i2 = (ne2 == 1u) ? 0u : (rt % ne2);
    u32 i3 = (ne2 == 1u) ? rt : (rt / ne2);
    if (i3 >= ne3) return;
    const f32x4 * sp = (const f32x4 *) (src + (u64) i1 * s_nb1 + (u64) i2 * s_nb2 + (u64) i3 * s_nb3);
    f32x4 * dp = (f32x4 *) (dst + (u64) i1 * d_nb1 + (u64) i2 * d_nb2 + (u64) i3 * d_nb3);
    dp[col4] = sp[col4];
"""))

    # mode: 0=copy_raw (stype=unit_bytes), 1=copy_convert, 2=copy_contig0_u32, 3=copy_contig0_u16, 4=copy_cvt_v4 (s_ne0=n, stype=cvt_mode)
    out.append(emit_kernel("k_copy_generic",
        ["const u8 * src", "u8 * dst", "u32 stype", "u32 dtype",
         "u32 s_ne0", "u32 s_ne1", "u32 s_ne2", "u32 s_ne3",
         "u32 d_ne0", "u32 d_ne1", "u32 d_ne2", "u32 d_ne3",
         "u64 s_nb0", "u64 s_nb1", "u64 s_nb2", "u64 s_nb3",
         "u64 d_nb0", "u64 d_nb1", "u64 d_nb2", "u64 d_nb3",
         "u32 mode"], r"""
    if (mode == 4u) {
        const u64 tid_g = (u64)WG_X() * 256ull + LID_X();
        const u32 cm = stype;
        const u32 st = (cm == 0u || cm == 2u) ? 0u : ((cm == 1u) ? 1u : 2u);
        const u32 dt = (cm == 0u) ? 1u : ((cm == 2u) ? 2u : 0u);
        const u32 es_s = (st == 0u) ? 4u : 2u;
        const u32 es_d = (dt == 0u) ? 4u : 2u;
        if (s_ne0 >= 131072u && (s_ne0 & 7u) == 0u && ((((u64)src) | ((u64)dst)) & 15u) == 0u) {
            const u64 i8 = tid_g * 8ull;
            if (i8 < (u64)s_ne0) elem_cvt8_f32_16_(src + i8 * es_s, dst + i8 * es_d, st, dt);
            return;
        }
        const u64 i4 = tid_g * 4ull;
        if (i4 < (u64)s_ne0) elem_cvt4_f32_16_(src + i4 * es_s, dst + i4 * es_d, st, dt);
        return;
    }
    if (mode == 2u || mode == 3u) {
        u32 col = WG_X() * 256u + LID_X();
        u32 row = WG_Y();
        if (col >= s_ne0) return;
        u32 i1 = row % s_ne1;
        u32 rt = row / s_ne1;
        u32 i2 = rt % s_ne2;
        u32 i3 = rt / s_ne2;
        if (i3 >= s_ne3) return;
        const u8 * sp = src + (u64)i1 * s_nb1 + (u64)i2 * s_nb2 + (u64)i3 * s_nb3;
        u8 * dp = dst + (u64)i1 * d_nb1 + (u64)i2 * d_nb2 + (u64)i3 * d_nb3;
        if (mode == 2u) ((u32 *)dp)[col] = ((const u32 *)sp)[col];
        else            ((u16 *)dp)[col] = ((const u16 *)sp)[col];
        return;
    }
    const u64 i = (u64)WG_X() * 256u + LID_X();
    const u64 total = (u64)s_ne0 * s_ne1 * s_ne2 * s_ne3;
    if (i >= total) return;

    if (mode == 1u) {
        const bool f32_to_16 = (stype == 0u) && (dtype == 1u || dtype == 2u);
        const bool f16_to_32 = (dtype == 0u) && (stype == 1u || stype == 2u);
        if (f32_to_16 || f16_to_32) {
            const u32 es_s = f32_to_16 ? 4u : 2u;
            const u32 es_d = f32_to_16 ? 2u : 4u;
            if (s_nb0 == es_s && d_nb0 == es_d) {
                const bool s_contig = (s_ne1 == 1u || s_nb1 == (u64)s_ne0 * es_s)
                    && (s_ne2 == 1u || s_nb2 == (u64)s_ne0 * s_ne1 * es_s)
                    && (s_ne3 == 1u || s_nb3 == (u64)s_ne0 * s_ne1 * s_ne2 * es_s);
                const bool d_contig = (d_ne1 == 1u || d_nb1 == (u64)d_ne0 * es_d)
                    && (d_ne2 == 1u || d_nb2 == (u64)d_ne0 * d_ne1 * es_d)
                    && (d_ne3 == 1u || d_nb3 == (u64)d_ne0 * d_ne1 * d_ne2 * es_d);
                if (s_contig && d_contig) {
                    if (((((u64)src) | ((u64)dst)) & 15u) == 0u) {
                        const u64 base = i * 8ull;
                        if (base >= total) return;
                        if (base + 8ull <= total) elem_cvt8_f32_16_(src + base * es_s, dst + base * es_d, stype, dtype);
                        else for (u64 k = base; k < total; ++k) store_float_type(dst, k * es_d, dtype, load_float_type(src, k * es_s, stype));
                        return;
                    }
                    const bool al4 = f32_to_16 ? ((((u64)src) & 15u) == 0u && (((u64)dst) & 7u) == 0u)
                                               : ((((u64)src) & 7u) == 0u && (((u64)dst) & 15u) == 0u);
                    if (al4) {
                        const u64 base = i * 4ull;
                        if (base >= total) return;
                        if (base + 4ull <= total) elem_cvt4_f32_16_(src + base * es_s, dst + base * es_d, stype, dtype);
                        else for (u64 k = base; k < total; ++k) store_float_type(dst, k * es_d, dtype, load_float_type(src, k * es_s, stype));
                        return;
                    }
                }
                if (s_ne0 == d_ne0 && s_ne1 == d_ne1 && s_ne2 == d_ne2 && s_ne3 == d_ne3) {
                    const u64 s_al = (u64)src | (s_ne1 > 1u ? s_nb1 : 0ull) | (s_ne2 > 1u ? s_nb2 : 0ull) | (s_ne3 > 1u ? s_nb3 : 0ull);
                    const u64 d_al = (u64)dst | (d_ne1 > 1u ? d_nb1 : 0ull) | (d_ne2 > 1u ? d_nb2 : 0ull) | (d_ne3 > 1u ? d_nb3 : 0ull);
                    if ((s_ne0 & 7u) == 0u && ((s_al | d_al) & 15u) == 0u) {
                        const u64 total8 = total >> 3;
                        if (i >= total8) return;
                        const u32 n8 = s_ne0 >> 3;
                        u32 c8, i1, i2, i3;
                        if (total8 <= 0xffffffffull) {
                            u32 t = (u32)i;
                            if ((n8 & (n8 - 1u)) == 0u) { c8 = t & (n8 - 1u); t >>= __builtin_ctz(n8); }
                            else { c8 = t % n8; t /= n8; }
                            i1 = (s_ne1 == 1u) ? 0u : (t % s_ne1); t = (s_ne1 == 1u) ? t : (t / s_ne1);
                            i2 = (s_ne2 == 1u) ? 0u : (t % s_ne2);
                            i3 = (s_ne2 == 1u) ? t : (t / s_ne2);
                        } else {
                            u64 t = i;
                            c8 = (u32)(t % n8); t /= n8;
                            i1 = (u32)(t % s_ne1); t /= s_ne1;
                            i2 = (u32)(t % s_ne2);
                            i3 = (u32)(t / s_ne2);
                        }
                        elem_cvt8_f32_16_(src + (u64)i1*s_nb1 + (u64)i2*s_nb2 + (u64)i3*s_nb3 + (u64)c8*(8u*es_s),
                                          dst + (u64)i1*d_nb1 + (u64)i2*d_nb2 + (u64)i3*d_nb3 + (u64)c8*(8u*es_d), stype, dtype);
                        return;
                    }
                    const bool al4 = f32_to_16 ? ((s_al & 15u) == 0u && (d_al & 7u) == 0u)
                                               : ((s_al & 7u) == 0u && (d_al & 15u) == 0u);
                    if ((s_ne0 & 3u) == 0u && al4) {
                        const u64 total4 = total >> 2;
                        if (i >= total4) return;
                        const u32 n4 = s_ne0 >> 2;
                        u32 c4, i1, i2, i3;
                        if (total4 <= 0xffffffffull) {
                            u32 t = (u32)i;
                            if ((n4 & (n4 - 1u)) == 0u) { c4 = t & (n4 - 1u); t >>= __builtin_ctz(n4); }
                            else { c4 = t % n4; t /= n4; }
                            i1 = (s_ne1 == 1u) ? 0u : (t % s_ne1); t = (s_ne1 == 1u) ? t : (t / s_ne1);
                            i2 = (s_ne2 == 1u) ? 0u : (t % s_ne2);
                            i3 = (s_ne2 == 1u) ? t : (t / s_ne2);
                        } else {
                            u64 t = i;
                            c4 = (u32)(t % n4); t /= n4;
                            i1 = (u32)(t % s_ne1); t /= s_ne1;
                            i2 = (u32)(t % s_ne2);
                            i3 = (u32)(t / s_ne2);
                        }
                        elem_cvt4_f32_16_(src + (u64)i1*s_nb1 + (u64)i2*s_nb2 + (u64)i3*s_nb3 + (u64)c4*(4u*es_s),
                                          dst + (u64)i1*d_nb1 + (u64)i2*d_nb2 + (u64)i3*d_nb3 + (u64)c4*(4u*es_d), stype, dtype);
                        return;
                    }
                }
            }
        }
    }

    u32 s0, s1, s2, s3, d0, d1, d2, d3;
    const bool same_shape = (s_ne0 == d_ne0 && s_ne1 == d_ne1 && s_ne2 == d_ne2);
    if (total <= 0xffffffffull) {
        u32 t = (u32)i;
        s0 = t % s_ne0; t /= s_ne0;
        s1 = t % s_ne1; t /= s_ne1;
        s2 = t % s_ne2; s3 = t / s_ne2;
        if (same_shape) { d0 = s0; d1 = s1; d2 = s2; d3 = s3; }
        else {
            t = (u32)i;
            d0 = t % d_ne0; t /= d_ne0;
            d1 = t % d_ne1; t /= d_ne1;
            d2 = t % d_ne2; d3 = t / d_ne2;
        }
    } else {
        u64 t = i;
        s0 = (u32)(t % s_ne0); t /= s_ne0;
        s1 = (u32)(t % s_ne1); t /= s_ne1;
        s2 = (u32)(t % s_ne2); s3 = (u32)(t / s_ne2);
        if (same_shape) { d0 = s0; d1 = s1; d2 = s2; d3 = s3; }
        else {
            t = i;
            d0 = (u32)(t % d_ne0); t /= d_ne0;
            d1 = (u32)(t % d_ne1); t /= d_ne1;
            d2 = (u32)(t % d_ne2); d3 = (u32)(t / d_ne2);
        }
    }
    u64 so = (u64)s0 * s_nb0 + (u64)s1 * s_nb1 + (u64)s2 * s_nb2 + (u64)s3 * s_nb3;
    u64 doff = (u64)d0 * d_nb0 + (u64)d1 * d_nb1 + (u64)d2 * d_nb2 + (u64)d3 * d_nb3;
    if (mode == 1u) {
        float v = load_float_type(src, so, stype);
        store_float_type(dst, doff, dtype, v);
        return;
    }
    const u32 unit_bytes = stype;
    const u8 * sp = src + so;
    u8 * dp = dst + doff;
    if (unit_bytes == 4u && (((u64)sp | (u64)dp) & 3u) == 0u) *(u32 *)dp = *(const u32 *)sp;
    else if (unit_bytes == 2u && (((u64)sp | (u64)dp) & 1u) == 0u) *(u16 *)dp = *(const u16 *)sp;
    else if (unit_bytes == 8u && (((u64)sp | (u64)dp) & 7u) == 0u) *(u64 *)dp = *(const u64 *)sp;
    else for (u32 b = 0u; b < unit_bytes; ++b) dp[b] = sp[b];
"""))

    # Zero-LDS fast path for mode=5 (es==4, stride0==4, 4B-aligned pointers/strides).
    out.append(emit_kernel("k_concat_contig0_u32x4",
        ["const u8 * s0", "const u8 * s1", "u8 * dst",
         "u32 dim", "u32 split_at", "u32 d_ne0", "u32 ne1", "u32 ne2", "u32 ne3",
         "u64 s0_nb1", "u64 s0_nb2", "u64 s0_nb3",
         "u64 s1_nb1", "u64 s1_nb2", "u64 s1_nb3",
         "u64 d_nb1", "u64 d_nb2", "u64 d_nb3"], r"""
    typedef u32x4 u32x4_a4 __attribute__((aligned(4)));
    const u32 i0 = (WG_X() * 256u + LID_X()) * 4u;
    if (i0 >= d_ne0) return;
    const u32 row = WG_Y();
    u32 i1 = row, i2 = 0u, i3 = 0u;
    if (ne2 > 1u || ne3 > 1u) {
        i1 = row % ne1;
        const u32 rt = row / ne1;
        i2 = rt % ne2;
        i3 = rt / ne2;
        if (i3 >= ne3) return;
    } else if (row >= ne1) {
        return;
    }
    u8 * dp = dst + (u64)i1 * d_nb1 + (u64)i2 * d_nb2 + (u64)i3 * d_nb3;
    if (dim == 0u) {
        if (i0 + 4u <= split_at) {
            const u8 * sp = s0 + (u64)i1 * s0_nb1 + (u64)i2 * s0_nb2 + (u64)i3 * s0_nb3;
            *(u32x4_a4 *)(dp + (u64)i0 * 4u) = *(const u32x4_a4 *)(sp + (u64)i0 * 4u);
        } else if (i0 >= split_at && i0 + 4u <= d_ne0) {
            const u8 * sp = s1 + (u64)i1 * s1_nb1 + (u64)i2 * s1_nb2 + (u64)i3 * s1_nb3;
            *(u32x4_a4 *)(dp + (u64)i0 * 4u) = *(const u32x4_a4 *)(sp + (u64)(i0 - split_at) * 4u);
        } else {
            const u8 * sp0 = s0 + (u64)i1 * s0_nb1 + (u64)i2 * s0_nb2 + (u64)i3 * s0_nb3;
            const u8 * sp1 = s1 + (u64)i1 * s1_nb1 + (u64)i2 * s1_nb2 + (u64)i3 * s1_nb3;
            const u32 end = (i0 + 4u < d_ne0) ? (i0 + 4u) : d_ne0;
            for (u32 k = i0; k < end; ++k) {
                ((u32 *)dp)[k] = (k < split_at) ? ((const u32 *)sp0)[k] : ((const u32 *)sp1)[k - split_at];
            }
        }
    } else {
        const u32 coord = (dim == 1u) ? i1 : (dim == 2u) ? i2 : i3;
        const u8 * sp;
        if (coord < split_at) {
            sp = s0 + (u64)i1 * s0_nb1 + (u64)i2 * s0_nb2 + (u64)i3 * s0_nb3;
        } else {
            const u32 j1 = i1 - (dim == 1u ? split_at : 0u);
            const u32 j2 = i2 - (dim == 2u ? split_at : 0u);
            const u32 j3 = i3 - (dim == 3u ? split_at : 0u);
            sp = s1 + (u64)j1 * s1_nb1 + (u64)j2 * s1_nb2 + (u64)j3 * s1_nb3;
        }
        if (i0 + 4u <= d_ne0) {
            *(u32x4_a4 *)(dp + (u64)i0 * 4u) = *(const u32x4_a4 *)(sp + (u64)i0 * 4u);
        } else {
            for (u32 k = i0; k < d_ne0; ++k) ((u32 *)dp)[k] = ((const u32 *)sp)[k];
        }
    }
""", attrs="amdgpu_flat_work_group_size(256, 256)"))

    # mode: 0=raw, 1=contig0_u32, 2=contig0_u16, 3=dim0_small_u32, 4=dim0_trans_u32, 5=contig0_u32x4_a4
    out.append(emit_kernel("k_concat_generic",
        ["const u8 * s0", "const u8 * s1", "u8 * dst",
         "u32 dim", "u32 split_at", "u32 d_ne0", "u32 ne1", "u32 ne2", "u32 ne3",
         "u32 unit_bytes",
         "u64 s0_nb0", "u64 s0_nb1", "u64 s0_nb2", "u64 s0_nb3",
         "u64 s1_nb0", "u64 s1_nb1", "u64 s1_nb2", "u64 s1_nb3",
         "u64 d_nb0", "u64 d_nb1", "u64 d_nb2", "u64 d_nb3",
         "u32 mode"], r"""
    typedef u32x4 u32x4_a4 __attribute__((aligned(4)));
    __attribute__((address_space(3), aligned(16))) static u32 tile[32 * 33];
    if (mode == 4u) {
        const u32 tid = LID_X();
        const u32 lx = tid & 31u;
        const u32 ly = tid >> 5;
        const u32 ty = WG_X();
        const u32 tx = WG_Y();
        const u32 z = WG_Z();
        const u32 i2 = z % ne2;
        const u32 i3 = z / ne2;
        if (i3 >= ne3) return;
        const u32 i0_base = tx * 32u;
        const u32 i1_base = ty * 32u;
        const u8 * s0b = s0 + (u64)i2 * s0_nb2 + (u64)i3 * s0_nb3;
        const u8 * s1b = s1 + (u64)i2 * s1_nb2 + (u64)i3 * s1_nb3;
        u8 * db = dst + (u64)i2 * d_nb2 + (u64)i3 * d_nb3;
        if (i0_base >= split_at) {
            if (i1_base + 32u <= ne1 && i0_base + 32u <= d_ne0) {
                const u32 sr0 = ((tid >> 3) + tx * 3u + ty * 5u) & 31u;
                const u32 g8  = tid & 7u;
                u32x4 v = *(const u32x4_a4 *)(s1b + (u64)(i0_base + sr0 - split_at) * s1_nb0 + (u64)(i1_base + g8 * 4u) * 4u);
                tile[sr0 * 33u + g8 * 4u + 0u] = v[0];
                tile[sr0 * 33u + g8 * 4u + 1u] = v[1];
                tile[sr0 * 33u + g8 * 4u + 2u] = v[2];
                tile[sr0 * 33u + g8 * 4u + 3u] = v[3];
                BARRIER();
                const u32 r1 = ((tid >> 3) + ty * 3u) & 31u;
                const u32 c4 = g8 * 4u;
                u32x4 wv = {tile[(c4 + 0u) * 33u + r1], tile[(c4 + 1u) * 33u + r1],
                            tile[(c4 + 2u) * 33u + r1], tile[(c4 + 3u) * 33u + r1]};
                *(u32x4_a4 *)(db + (u64)(i1_base + r1) * d_nb1 + (u64)(i0_base + c4) * 4u) = wv;
                return;
            }
            const u32 i1_r = i1_base + lx;
            if (i1_r < ne1) {
                #pragma unroll
                for (u32 p0 = 0u; p0 < 4u; ++p0) {
                    u32 p = (p0 + tx) & 3u;
                    u32 r0 = ly + p * 8u;
                    u32 i0_r = i0_base + r0;
                    if (i0_r < d_ne0) tile[r0 * 33u + lx] = *(const u32 *)(s1b + (u64)(i0_r - split_at) * s1_nb0 + (u64)i1_r * 4u);
                }
            }
            BARRIER();
            const u32 i0_w = i0_base + lx;
            if (i0_w < d_ne0) {
                #pragma unroll
                for (u32 p0 = 0u; p0 < 4u; ++p0) {
                    u32 p = (p0 + ty) & 3u;
                    u32 r1 = ly + p * 8u;
                    u32 i1_w = i1_base + r1;
                    if (i1_w < ne1) *(u32 *)(db + (u64)i1_w * d_nb1 + (u64)i0_w * 4u) = tile[lx * 33u + r1];
                }
            }
            return;
        }
        const u32 i1_r = i1_base + lx;
        if (i1_r < ne1) {
            #pragma unroll
            for (u32 p = 0u; p < 4u; ++p) {
                u32 r0 = ly + p * 8u;
                u32 i0_r = i0_base + r0;
                if (i0_r >= split_at && i0_r < d_ne0) tile[r0 * 33u + lx] = *(const u32 *)(s1b + (u64)(i0_r - split_at) * s1_nb0 + (u64)i1_r * 4u);
            }
        }
        BARRIER();
        const u32 i0_w = i0_base + lx;
        if (i0_w < d_ne0) {
            #pragma unroll
            for (u32 p = 0u; p < 4u; ++p) {
                u32 r1 = ly + p * 8u;
                u32 i1_w = i1_base + r1;
                if (i1_w < ne1) {
                    u32 val = (i0_w < split_at)
                        ? *(const u32 *)(s0b + (u64)i0_w * s0_nb0 + (u64)i1_w * s0_nb1)
                        : tile[lx * 33u + r1];
                    *(u32 *)(db + (u64)i1_w * d_nb1 + (u64)i0_w * 4u) = val;
                }
            }
        }
        return;
    }
    if (mode == 3u) {
        const u32 i1 = WG_X() * 256u + LID_X();
        if (i1 >= ne1) return;
        const u32 bz = WG_Z();
        const u32 i2 = bz % ne2;
        const u32 i3 = bz / ne2;
        const u8 * ap = s0 + (u64)i1 * s0_nb1 + (u64)i2 * s0_nb2 + (u64)i3 * s0_nb3;
        const u8 * bp = s1 + (u64)i1 * 4u     + (u64)i2 * s1_nb2 + (u64)i3 * s1_nb3;
        u32 * dp = (u32 *)(dst + (u64)i1 * d_nb1 + (u64)i2 * d_nb2 + (u64)i3 * d_nb3);
        if (d_ne0 == 4u && split_at == 3u && ((((u64)dp) & 15u) == 0u)) {
            u32x4 out4 = {
                *(const u32 *)(ap + 0u * s0_nb0),
                *(const u32 *)(ap + 1u * s0_nb0),
                *(const u32 *)(ap + 2u * s0_nb0),
                *(const u32 *)(bp)
            };
            *(u32x4 *)dp = out4;
            return;
        }
        for (u32 i0 = 0u; i0 < split_at; ++i0) dp[i0] = *(const u32 *)(ap + (u64)i0 * s0_nb0);
        for (u32 i0 = split_at; i0 < d_ne0; ++i0) dp[i0] = *(const u32 *)(bp + (u64)(i0 - split_at) * s1_nb0);
        return;
    }
    if (mode == 5u) {
        const u32 i0 = (WG_X() * 256u + LID_X()) * 4u;
        if (i0 >= d_ne0) return;
        const u32 row = WG_Y();
        u32 i1 = row, i2 = 0u, i3 = 0u;
        if (ne2 > 1u || ne3 > 1u) {
            i1 = row % ne1;
            u32 rt = row / ne1;
            i2 = rt % ne2;
            i3 = rt / ne2;
            if (i3 >= ne3) return;
        } else if (row >= ne1) {
            return;
        }
        u8 * dp = dst + (u64)i1 * d_nb1 + (u64)i2 * d_nb2 + (u64)i3 * d_nb3;
        if (dim == 0u) {
            if (i0 + 4u <= split_at) {
                const u8 * sp = s0 + (u64)i1 * s0_nb1 + (u64)i2 * s0_nb2 + (u64)i3 * s0_nb3;
                *(u32x4_a4 *)(dp + (u64)i0 * 4u) = *(const u32x4_a4 *)(sp + (u64)i0 * 4u);
            } else if (i0 >= split_at && i0 + 4u <= d_ne0) {
                const u8 * sp = s1 + (u64)i1 * s1_nb1 + (u64)i2 * s1_nb2 + (u64)i3 * s1_nb3;
                *(u32x4_a4 *)(dp + (u64)i0 * 4u) = *(const u32x4_a4 *)(sp + (u64)(i0 - split_at) * 4u);
            } else {
                const u8 * sp0 = s0 + (u64)i1 * s0_nb1 + (u64)i2 * s0_nb2 + (u64)i3 * s0_nb3;
                const u8 * sp1 = s1 + (u64)i1 * s1_nb1 + (u64)i2 * s1_nb2 + (u64)i3 * s1_nb3;
                const u32 end = (i0 + 4u < d_ne0) ? (i0 + 4u) : d_ne0;
                for (u32 k = i0; k < end; ++k) {
                    ((u32 *)dp)[k] = (k < split_at) ? ((const u32 *)sp0)[k] : ((const u32 *)sp1)[k - split_at];
                }
            }
        } else {
            const u32 coord = (dim == 1u) ? i1 : (dim == 2u) ? i2 : i3;
            const u8 * sp;
            if (coord < split_at) {
                sp = s0 + (u64)i1 * s0_nb1 + (u64)i2 * s0_nb2 + (u64)i3 * s0_nb3;
            } else {
                u32 j1 = i1 - (dim == 1u ? split_at : 0u);
                u32 j2 = i2 - (dim == 2u ? split_at : 0u);
                u32 j3 = i3 - (dim == 3u ? split_at : 0u);
                sp = s1 + (u64)j1 * s1_nb1 + (u64)j2 * s1_nb2 + (u64)j3 * s1_nb3;
            }
            if (i0 + 4u <= d_ne0) {
                *(u32x4_a4 *)(dp + (u64)i0 * 4u) = *(const u32x4_a4 *)(sp + (u64)i0 * 4u);
            } else {
                for (u32 k = i0; k < d_ne0; ++k) ((u32 *)dp)[k] = ((const u32 *)sp)[k];
            }
        }
        return;
    }
    if (mode == 1u || mode == 2u) {
        u32 i0 = WG_X() * 256u + LID_X();
        u32 row = WG_Y();
        if (i0 >= d_ne0) return;
        u32 i1 = row % ne1;
        u32 rt = row / ne1;
        u32 i2 = rt % ne2;
        u32 i3 = rt / ne2;
        if (i3 >= ne3) return;
        u8 * dp = dst + (u64)i1 * d_nb1 + (u64)i2 * d_nb2 + (u64)i3 * d_nb3;
        const u8 * sp;
        u32 si0 = i0;
        if (dim == 0u) {
            if (i0 < split_at) {
                sp = s0 + (u64)i1 * s0_nb1 + (u64)i2 * s0_nb2 + (u64)i3 * s0_nb3;
            } else {
                sp = s1 + (u64)i1 * s1_nb1 + (u64)i2 * s1_nb2 + (u64)i3 * s1_nb3;
                si0 = i0 - split_at;
            }
        } else {
            u32 coord = (dim == 1u) ? i1 : (dim == 2u) ? i2 : i3;
            if (coord < split_at) {
                sp = s0 + (u64)i1 * s0_nb1 + (u64)i2 * s0_nb2 + (u64)i3 * s0_nb3;
            } else {
                u32 j1 = i1 - (dim == 1u ? split_at : 0u);
                u32 j2 = i2 - (dim == 2u ? split_at : 0u);
                u32 j3 = i3 - (dim == 3u ? split_at : 0u);
                sp = s1 + (u64)j1 * s1_nb1 + (u64)j2 * s1_nb2 + (u64)j3 * s1_nb3;
            }
        }
        if (mode == 1u) ((u32 *)dp)[i0] = ((const u32 *)sp)[si0];
        else            ((u16 *)dp)[i0] = ((const u16 *)sp)[si0];
        return;
    }
    u64 i = (u64)WG_X() * 256u + LID_X();
    u64 total = (u64)d_ne0 * ne1 * ne2 * ne3;
    if (i >= total) return;
    u32 i0, i1, i2, i3;
    if (total <= 0xffffffffull) {
        u32 t = (u32)i;
        i0 = t % d_ne0; t /= d_ne0;
        i1 = t % ne1; t /= ne1;
        i2 = t % ne2; i3 = t / ne2;
    } else {
        u64 t = i;
        i0 = (u32)(t % d_ne0); t /= d_ne0;
        i1 = (u32)(t % ne1); t /= ne1;
        i2 = (u32)(t % ne2); i3 = (u32)(t / ne2);
    }
    u32 coord = (dim == 0u) ? i0 : (dim == 1u) ? i1 : (dim == 2u) ? i2 : i3;
    const u8 * src;
    u64 so;
    if (coord < split_at) {
        src = s0;
        so = (u64)i0 * s0_nb0 + (u64)i1 * s0_nb1 + (u64)i2 * s0_nb2 + (u64)i3 * s0_nb3;
    } else {
        src = s1;
        u32 j0 = i0 - (dim == 0u ? split_at : 0u);
        u32 j1 = i1 - (dim == 1u ? split_at : 0u);
        u32 j2 = i2 - (dim == 2u ? split_at : 0u);
        u32 j3 = i3 - (dim == 3u ? split_at : 0u);
        so = (u64)j0 * s1_nb0 + (u64)j1 * s1_nb1 + (u64)j2 * s1_nb2 + (u64)j3 * s1_nb3;
    }
    u64 dof = (u64)i0 * d_nb0 + (u64)i1 * d_nb1 + (u64)i2 * d_nb2 + (u64)i3 * d_nb3;
    const u8 * sp = src + so;
    u8 * dp = dst + dof;
    if (unit_bytes == 4u && (((u64)sp | (u64)dp) & 3u) == 0u) *(u32 *)dp = *(const u32 *)sp;
    else if (unit_bytes == 2u && (((u64)sp | (u64)dp) & 1u) == 0u) *(u16 *)dp = *(const u16 *)sp;
    else if (unit_bytes == 8u && (((u64)sp | (u64)dp) & 7u) == 0u) *(u64 *)dp = *(const u64 *)sp;
    else for (u32 b = 0u; b < unit_bytes; ++b) dp[b] = sp[b];
"""))
    return out


# ---------------------------------------------------------------------------
# GLU generic (1)
# ---------------------------------------------------------------------------

def emit_glu_kernels():
    out = []
    glu_params = [
        "const u8 * a", "const u8 * b", "u8 * dst",
        "u32 glu_op", "u32 nc", "u32 swapped", "u32 split",
        "float alpha", "float limit",
        "u32 ne1", "u32 ne2", "u32 ne3",
        "u64 a_nb1", "u64 a_nb2", "u64 a_nb3",
        "u64 b_nb1", "u64 b_nb2", "u64 b_nb3",
        "u64 d_nb1", "u64 d_nb2", "u64 d_nb3", "u32 dtype"]
    body = """
    u32 col = WG_X() * 256u + LID_X();
    u32 row = WG_Y();
    u32 rows = ne1 * ne2 * ne3;
    if (col >= nc || row >= rows) return;
    u32 r1 = row % ne1;
    u32 rt = row / ne1;
    u32 r2 = rt % ne2;
    u32 r3 = rt / ne2;
    u64 a_off = (u64) r1 * a_nb1 + (u64) r2 * a_nb2 + (u64) r3 * a_nb3;
    u64 b_off = split ? ((u64) r1 * b_nb1 + (u64) r2 * b_nb2 + (u64) r3 * b_nb3) : a_off;
    u64 d_off = (u64) r1 * d_nb1 + (u64) r2 * d_nb2 + (u64) r3 * d_nb3;
    u32 es = (dtype == 0u) ? 4u : 2u;
    const u8 * ap = split ? (a + a_off) : (a + a_off + (u64) (swapped ? nc : 0u) * es);
    const u8 * bp = split ? (b + b_off) : (a + a_off + (u64) (swapped ? 0u : nc) * es);
    u8 * dp = dst + d_off;
    float x = load_float_type(ap, (u64) col * es, dtype);
    float g = load_float_type(bp, (u64) col * es, dtype);
    float y = glu_eval_(x, g, glu_op, alpha, limit);
    store_float_type(dp, (u64) col * es, dtype, y);
"""
    out.append(emit_kernel("k_glu_any", glu_params, body))
    return out


# ---------------------------------------------------------------------------
# Binary generic (5 -> 1: generic + row_f32_v4 + bcast_f32 + bcast_f32_v4 + saxpy)
# ---------------------------------------------------------------------------

def emit_binary_generic():
    # mode: 0=generic, 1=row_f32_v4, 2=bcast_f32, 3=bcast_f32_v4, 4=saxpy (ne0=n, dst[i]=alpha*a[i]+b[i])
    return emit_kernel("k_binary_generic",
        ["const u8 * a", "const u8 * b", "u8 * dst",
         "u32 atype", "u32 btype", "u32 dtype", "u32 op",
         "u32 ne0", "u32 ne1", "u32 ne2", "u32 ne3",
         "u32 b_ne0", "u32 b_ne1", "u32 b_ne2", "u32 b_ne3",
         "u64 a_nb0", "u64 a_nb1", "u64 a_nb2", "u64 a_nb3",
         "u64 b_nb0", "u64 b_nb1", "u64 b_nb2", "u64 b_nb3",
         "u64 d_nb0", "u64 d_nb1", "u64 d_nb2", "u64 d_nb3",
         "float alpha", "u32 mode"], r"""
    if (mode == 4u) {
        u32 i = WG_X() * 256u + LID_X();
        if (i < ne0) ((float *)dst)[i] = alpha * ((const float *)a)[i] + ((const float *)b)[i];
        return;
    }
    if (mode == 1u) {
        const u32 ne0_4 = ne0 >> 2;
        const u64 total = (u64)ne0_4 * ne1 * ne2 * ne3;
        const u64 gid = (u64)WG_X() * 256u + LID_X();
        if (gid >= total) return;
        u32 i0_4, row;
        if ((ne0_4 & (ne0_4 - 1u)) == 0u) {
            i0_4 = (u32)gid & (ne0_4 - 1u);
            row  = (u32)(gid >> __builtin_ctz(ne0_4));
        } else {
            i0_4 = (u32)(gid % ne0_4);
            row  = (u32)(gid / ne0_4);
        }
        const u32 col = i0_4 * 4u;
        u32 i1 = row % ne1;
        u32 rt = row / ne1;
        u32 i2 = rt % ne2;
        u32 i3 = rt / ne2;
        if (i3 >= ne3) return;
        const float * ap = (const float *)(a + (u64)i1 * a_nb1 + (u64)i2 * a_nb2 + (u64)i3 * a_nb3);
        const float * bp = (const float *)b;
        float * dp = (float *)(dst + (u64)i1 * d_nb1 + (u64)i2 * d_nb2 + (u64)i3 * d_nb3);
        f32x4 vx = *(const f32x4 *)(ap + col);
        f32x4 vy = *(const f32x4 *)(bp + col);
        f32x4 vr = (op == 0u) ? (vx + vy) : (op == 1u) ? (vx - vy) : (op == 2u) ? (vx * vy) : (vx / vy);
        *(f32x4 *)(dp + col) = vr;
        return;
    }
    if (mode == 2u) {
        u32 i0 = WG_X() * 256u + LID_X();
        u32 row = WG_Y();
        if (i0 >= ne0) return;
        u32 i1 = row % ne1;
        u32 rt = row / ne1;
        u32 i2 = rt % ne2;
        u32 i3 = rt / ne2;
        if (i3 >= ne3) return;
        const float * ap = (const float *)(a + (u64)i1 * a_nb1 + (u64)i2 * a_nb2 + (u64)i3 * a_nb3);
        float * dp = (float *)(dst + (u64)i1 * d_nb1 + (u64)i2 * d_nb2 + (u64)i3 * d_nb3);
        u32 j0 = (b_ne0 == 1u) ? 0u : (i0 % b_ne0);
        u32 j1 = (b_ne1 == 1u) ? 0u : (i1 % b_ne1);
        u32 j2 = (b_ne2 == 1u) ? 0u : (i2 % b_ne2);
        u32 j3 = (b_ne3 == 1u) ? 0u : (i3 % b_ne3);
        float x = ap[i0];
        float y = *(const float *)(b + (u64)j0 * b_nb0 + (u64)j1 * b_nb1 + (u64)j2 * b_nb2 + (u64)j3 * b_nb3);
        dp[i0] = (op == 0u) ? (x + y) : (op == 1u) ? (x - y) : (op == 2u) ? (x * y) : (x / y);
        return;
    }
    if (mode == 3u) {
        const u32 ne0_4 = ne0 >> 2;
        const u64 total = (u64)ne0_4 * ne1 * ne2 * ne3;
        const u64 gid = (u64)WG_X() * 256u + LID_X();
        if (gid >= total) return;
        u32 i0_4, row;
        if ((ne0_4 & (ne0_4 - 1u)) == 0u) {
            i0_4 = (u32)gid & (ne0_4 - 1u);
            row  = (u32)(gid >> __builtin_ctz(ne0_4));
        } else {
            i0_4 = (u32)(gid % ne0_4);
            row  = (u32)(gid / ne0_4);
        }
        const u32 i1 = row % ne1;
        const u32 rt = row / ne1;
        const u32 i2 = rt % ne2;
        const u32 i3 = rt / ne2;
        if (i3 >= ne3) return;
        const f32x4 * ap = (const f32x4 *)(a + (u64)i1 * a_nb1 + (u64)i2 * a_nb2 + (u64)i3 * a_nb3);
        f32x4 * dp = (f32x4 *)(dst + (u64)i1 * d_nb1 + (u64)i2 * d_nb2 + (u64)i3 * d_nb3);
        const u32 j1 = (b_ne1 == 1u) ? 0u : (i1 % b_ne1);
        const u32 j2 = (b_ne2 == 1u) ? 0u : (i2 % b_ne2);
        const u32 j3 = (b_ne3 == 1u) ? 0u : (i3 % b_ne3);
        const u8 * bp = b + (u64)j1 * b_nb1 + (u64)j2 * b_nb2 + (u64)j3 * b_nb3;
        f32x4 xv = ap[i0_4];
        f32x4 yv;
        if (b_ne0 == 1u) {
            float s = *(const float *)bp;
            yv = (f32x4){s, s, s, s};
        } else {
            u32 j0_4 = (b_ne0 == ne0) ? i0_4 : (i0_4 % (b_ne0 >> 2));
            yv = ((const f32x4 *)bp)[j0_4];
        }
        dp[i0_4] = (op == 0u) ? (xv + yv) : (op == 1u) ? (xv - yv) : (op == 2u) ? (xv * yv) : (xv / yv);
        return;
    }
    u64 i = (u64)WG_X() * 256u + LID_X();
    u64 total = (u64)ne0 * ne1 * ne2 * ne3;
    if (i >= total) return;
    u64 t = i;
    u32 i0 = (u32)(t % ne0); t /= ne0;
    u32 i1 = (u32)(t % ne1); t /= ne1;
    u32 i2 = (u32)(t % ne2); t /= ne2;
    u32 i3 = (u32)t;
    u32 j0 = i0 % b_ne0;
    u32 j1 = i1 % b_ne1;
    u32 j2 = i2 % b_ne2;
    u32 j3 = i3 % b_ne3;
    u64 ao = (u64)i0 * a_nb0 + (u64)i1 * a_nb1 + (u64)i2 * a_nb2 + (u64)i3 * a_nb3;
    u64 bo = (u64)j0 * b_nb0 + (u64)j1 * b_nb1 + (u64)j2 * b_nb2 + (u64)j3 * b_nb3;
    u64 doff = (u64)i0 * d_nb0 + (u64)i1 * d_nb1 + (u64)i2 * d_nb2 + (u64)i3 * d_nb3;
    float x = load_float_type(a, ao, atype);
    float y = load_float_type(b, bo, btype);
    float r;
    switch (op) {
        case 0u: r = x + y; break;
        case 1u: r = x - y; break;
        case 2u: r = x * y; break;
        default: r = x / y; break;
    }
    store_float_type(dst, doff, dtype, r);
""")


# ---------------------------------------------------------------------------
# GET_ROWS (3 -> 2: k_get_rows_generic [+i32], k_get_rows_f32_v4 isolated)
# ---------------------------------------------------------------------------

def emit_get_rows_kernels():
    qidx_map = {m[0]: i for i, m in enumerate(QTYPE_META)}
    out = []
    # atype == 0xffffffffu -> raw i32 copy (absorbs k_get_rows_i32)
    # atype != 0xffffffffu && (atype & 0x40000000u) -> u32x4 16B vectorized F16/BF16 -> F32 fast path:
    #   col_tiles == 0u: 8 rows/WG (1 warp/row, nc <= 256, gx = grid_for(nr_total, 8))
    #   col_tiles >  0u: 256t/tile (nc > 256, gx = nr_total * col_tiles)
    out.append(emit_kernel("k_get_rows_generic",
                           ["const u8 * a", "const i32 * idx", "u8 * dst",
                            "u32 nc", "u32 nr_total", "u32 ne10", "u32 ne11", "u32 col_tiles",
                            "u64 idx_nb0", "u64 idx_nb1", "u64 idx_nb2",
                            "u64 a_nb1", "u64 a_nb2", "u64 a_nb3",
                            "u64 d_nb1", "u64 d_nb2", "u64 d_nb3",
                            "u32 atype"], f"""
    if (atype != 0xffffffffu && (atype & 0x40000000u) != 0u) {{
        const u32 base_at = atype & 0x3fffffffu;
        const u32 tid     = LID_X();
        const bool w32    = (col_tiles == 0u);
        const u32 r       = w32 ? (WG_X() * 8u + (tid >> 5)) : (WG_X() / col_tiles);
        if (r >= nr_total) return;
        const u32 col8    = w32 ? (tid & 31u) : ((WG_X() % col_tiles) * 256u + tid);
        if (col8 >= (nc >> 3)) return;
        u32 i10 = r, i11 = 0u, i12 = 0u;
        if (ne11 > 1u || nr_total > ne10) {{
            const u32 ne101 = ne10 * ne11;
            i12 = r / ne101;
            const u32 rem = r - i12 * ne101;
            i11 = rem / ne10;
            i10 = rem - i11 * ne10;
        }}
        const u64 idx_off = (u64) i10 * idx_nb0 + (u64) i11 * idx_nb1 + (u64) i12 * idx_nb2;
        const i32 row = *(const i32 *) ((const u8 *) idx + idx_off);
        if (row < 0) return;
        const u32x4 * s4 = (const u32x4 *) (a + (u64) (u32) row * a_nb1 + (u64) i11 * a_nb2 + (u64) i12 * a_nb3);
        f32x4 * d4       = (f32x4 *) (dst + (u64) i10 * d_nb1 + (u64) i11 * d_nb2 + (u64) i12 * d_nb3);
        const u32x4 v = s4[col8];
        f32x4 o0, o1;
        if (base_at == {qidx_map["bf16"]}u) {{
            o0 = (f32x4){{ u32_as_f32_(v[0] << 16), u32_as_f32_(v[0] & 0xffff0000u),
                           u32_as_f32_(v[1] << 16), u32_as_f32_(v[1] & 0xffff0000u) }};
            o1 = (f32x4){{ u32_as_f32_(v[2] << 16), u32_as_f32_(v[2] & 0xffff0000u),
                           u32_as_f32_(v[3] << 16), u32_as_f32_(v[3] & 0xffff0000u) }};
        }} else {{
            o0 = (f32x4){{ fp16_to_f32((u16)(v[0] & 0xffffu)), fp16_to_f32((u16)(v[0] >> 16)),
                           fp16_to_f32((u16)(v[1] & 0xffffu)), fp16_to_f32((u16)(v[1] >> 16)) }};
            o1 = (f32x4){{ fp16_to_f32((u16)(v[2] & 0xffffu)), fp16_to_f32((u16)(v[2] >> 16)),
                           fp16_to_f32((u16)(v[3] & 0xffffu)), fp16_to_f32((u16)(v[3] >> 16)) }};
        }}
        d4[col8 * 2u + 0u] = o0;
        d4[col8 * 2u + 1u] = o1;
        return;
    }}
    const u32 col_tile = WG_X() % col_tiles;
    const u32 r = WG_X() / col_tiles;
    if (r >= nr_total) return;
    const u32 i12 = r / (ne10 * ne11);
    const u32 rem = r - i12 * ne10 * ne11;
    const u32 i11 = rem / ne10;
    const u32 i10 = rem - i11 * ne10;
    const u64 idx_off = (u64) i10 * idx_nb0 + (u64) i11 * idx_nb1 + (u64) i12 * idx_nb2;
    const i32 row = *(const i32 *) ((const u8 *) idx + idx_off);
    if (row < 0) return;
    const u8 * srow = a + (u64) (u32) row * a_nb1 + (u64) i11 * a_nb2 + (u64) i12 * a_nb3;
    u8 * drow_b = dst + (u64) i10 * d_nb1 + (u64) i11 * d_nb2 + (u64) i12 * d_nb3;
    const u32 col = col_tile * 256u + LID_X();
    if (col >= nc) return;
    if (atype == 0xffffffffu) {{
        ((i32 *)drow_b)[col] = ((const i32 *)srow)[col];
        return;
    }}
    float * drow = (float *)drow_b;
    if (atype == {qidx_map["f16"]}u) {{
        drow[col] = fp16_to_f32(((const u16 *)srow)[col]);
        return;
    }}
    if (atype == {qidx_map["bf16"]}u) {{
        drow[col] = bf16_to_f32(((const u16 *)srow)[col]);
        return;
    }}
    if (atype == {qidx_map["q8_0"]}u) {{
        const u8 * bp = srow + (u64)(col >> 5) * 34u;
        u16 dh = (u16)bp[0] | ((u16)bp[1] << 8);
        drow[col] = fp16_to_f32(dh) * (float)(i8)bp[2u + (col & 31u)];
        return;
    }}
    if (atype == {qidx_map["q4_0"]}u) {{
        const u8 * bp = srow + (u64)(col >> 5) * 18u;
        u16 dh = (u16)bp[0] | ((u16)bp[1] << 8);
        u32 j = col & 31u;
        u8 qb = bp[2u + (j & 15u)];
        i32 qv = (j < 16u) ? ((i32)(qb & 15u) - 8) : ((i32)(qb >> 4) - 8);
        drow[col] = fp16_to_f32(dh) * (float)qv;
        return;
    }}
    u32 BLK, BLKB, BSH;
    flash_type_info_(atype, &BLK, &BLKB, &BSH);
    u32 b = col >> BSH;
    u32 j = col & (BLK - 1u);
    drow[col] = flash_dq_type_(atype, srow + (u64) b * BLKB, j);
"""))
    out.append(emit_kernel("k_get_rows_f32_v4",
                           ["const u8 * a", "const i32 * idx", "u8 * dst",
                            "u32 nc", "u32 nr_total", "u32 ne10", "u32 ne11", "u32 col_tiles",
                            "u64 idx_nb0", "u64 idx_nb1", "u64 idx_nb2",
                            "u64 a_nb1", "u64 a_nb2", "u64 a_nb3",
                            "u64 d_nb1", "u64 d_nb2", "u64 d_nb3"], """
    const u32 col_tile = WG_X() % col_tiles;
    const u32 r = WG_X() / col_tiles;
    if (r >= nr_total) return;
    const u32 i12 = r / (ne10 * ne11);
    const u32 rem = r - i12 * ne10 * ne11;
    const u32 i11 = rem / ne10;
    const u32 i10 = rem - i11 * ne10;
    const u64 idx_off = (u64) i10 * idx_nb0 + (u64) i11 * idx_nb1 + (u64) i12 * idx_nb2;
    const i32 row = *(const i32 *) ((const u8 *) idx + idx_off);
    if (row < 0) return;
    const f32x4 * srow = (const f32x4 *) (a + (u64) (u32) row * a_nb1 + (u64) i11 * a_nb2 + (u64) i12 * a_nb3);
    f32x4 * drow = (f32x4 *) (dst + (u64) i10 * d_nb1 + (u64) i11 * d_nb2 + (u64) i12 * d_nb3);
    const u32 col4 = col_tile * 256u + LID_X();
    if (col4 < (nc >> 2)) drow[col4] = srow[col4];
"""))
    return out


# ---------------------------------------------------------------------------
# ADD_ID (3 -> 1: scalar + v4_64 + v4_256); row_reduce/argmax moved to k_tbo_math_op
# ---------------------------------------------------------------------------

def emit_misc_kernels():
    out = []
    # mode: 0 = scalar generic (ne0=ne0, wg=256), 1 = v4_64 (ne0=n4, wg=64), 2 = v4_256 (ne0=n4, wg=256, 2x unrolled, kfd_slc)
    out.append(emit_kernel("k_add_id_f32",
        ["const u8 * a", "const u8 * b", "const i32 * ids", "u8 * dst",
         "u32 ne0", "u32 ne1", "u32 ne2", "u32 ne3",
         "u64 ids_nb0", "u64 ids_nb1",
         "u64 a_nb0", "u64 a_nb1", "u64 a_nb2", "u64 a_nb3",
         "u64 b_nb0", "u64 b_nb1",
         "u64 d_nb0", "u64 d_nb1", "u64 d_nb2", "u64 d_nb3",
         "u32 mode", "u32 kfd_slc"], r"""
    if (mode == 1u || mode == 2u) {
        const u32 row = WG_Y();
        const u32 rows = ne1 * ne2 * ne3;
        if (row >= rows) return;
        u32 i1 = row % ne1;
        u32 tmp = row / ne1;
        u32 i2 = tmp % ne2;
        u32 i3 = tmp / ne2;
        const i32 id = *(const i32 *)((const u8 *)ids + (u64)i1 * ids_nb0 + (u64)i2 * ids_nb1);
        const f32x4 * ap = (const f32x4 *)(a + (u64)i1 * a_nb1 + (u64)i2 * a_nb2 + (u64)i3 * a_nb3);
        f32x4 * dp       = (f32x4 *)(dst + (u64)i1 * d_nb1 + (u64)i2 * d_nb2 + (u64)i3 * d_nb3);
        const f32x4 * bp = (id >= 0) ? (const f32x4 *)(b + (u64)(u32)id * b_nb1) : (const f32x4 *)0;
        if (mode == 1u) {
            const u32 col = WG_X() * 64u + LID_X();
            if (col >= ne0) return;
            f32x4 v = ap[col];
            if (bp) v += bp[col];
            dp[col] = v;
            return;
        }
        const u32 c0 = WG_X() * 512u + LID_X();
        const u32 c1 = c0 + 256u;
        if (c0 >= ne0) return;
        const bool has1 = (c1 < ne0);
        f32x4 v0, v1 = {0,0,0,0};
        if (kfd_slc && ((u64)ne0 * 16ull <= 0x70000000ull)) {
            typedef int el_i32x4_ __attribute__((ext_vector_type(4)));
            __amdgpu_buffer_rsrc_t ar = __builtin_amdgcn_make_buffer_rsrc((__attribute__((address_space(1))) void *)(u64)ap, 0, 0x7fffffff, 0x31004000u);
            union { el_i32x4_ i; f32x4 f; } u0, u1;
            u0.i = __builtin_amdgcn_raw_buffer_load_b128(ar, c0 << 4, 0u, 4);
            v0 = u0.f;
            if (has1) {
                u1.i = __builtin_amdgcn_raw_buffer_load_b128(ar, c1 << 4, 0u, 4);
                v1 = u1.f;
            }
        } else {
            v0 = ap[c0];
            if (has1) v1 = ap[c1];
        }
        if (bp) {
            v0 += bp[c0];
            if (has1) v1 += bp[c1];
        }
        if (kfd_slc) {
            __asm__ volatile("global_store_b128 %0, %1, off slc" :: "v"((__attribute__((address_space(1))) f32x4 *)(dp + c0)), "v"(v0) : "memory");
            if (has1) __asm__ volatile("global_store_b128 %0, %1, off slc" :: "v"((__attribute__((address_space(1))) f32x4 *)(dp + c1)), "v"(v1) : "memory");
        } else {
            dp[c0] = v0;
            if (has1) dp[c1] = v1;
        }
        return;
    }
    u64 i = (u64)WG_X() * 256u + LID_X();
    u64 total = (u64)ne0 * ne1 * ne2 * ne3;
    if (i >= total) return;
    u64 t = i;
    u32 i0 = (u32)(t % ne0); t /= ne0;
    u32 i1 = (u32)(t % ne1); t /= ne1;
    u32 i2 = (u32)(t % ne2); t /= ne2;
    u32 i3 = (u32)t;
    u64 ao = (u64)i0 * a_nb0 + (u64)i1 * a_nb1 + (u64)i2 * a_nb2 + (u64)i3 * a_nb3;
    u64 dof = (u64)i0 * d_nb0 + (u64)i1 * d_nb1 + (u64)i2 * d_nb2 + (u64)i3 * d_nb3;
    i32 id = *(const i32 *)((const u8 *)ids + (u64)i1 * ids_nb0 + (u64)i2 * ids_nb1);
    float v = *(const float *)(a + ao);
    if (id >= 0) v += *(const float *)(b + (u64)(u32)id * b_nb1 + (u64)i0 * b_nb0);
    *(float *)(dst + dof) = v;
""", attrs="amdgpu_flat_work_group_size(64, 256)"))
    return out


# ---------------------------------------------------------------------------
# Cold TBO Layout Dispatcher: k_tbo_layout_op (21 ops -> 1)
# Opcodes:
#   0: acc_add          1: set_region        2: diag_generic      3: out_prod_generic
#   4: pad_f32          5: pad_reflect_f32   6: pad_contig0_v4_2d 7: pad_contig0_v4_1d
#   8: pad_contig0_1d   9: roll_f32         10: arange_f32       11: timestep_embedding_f32
#  12: tri_generic     13: solve_tri_f32    14: win_part_f32     15: win_unpart_f32
#  16: get_rel_pos_f16 17: add_rel_pos_f32  18: upscale_f32      19: transpose_u32
#  20: transpose_u16
# ---------------------------------------------------------------------------

def emit_layout_kernels():
    out = []
    out.append(emit_kernel("k_tbo_layout_op",
        ["const u8 * p0", "const u8 * p1", "const u8 * p2", "u8 * dst",
         "u32 a0", "u32 a1", "u32 a2", "u32 a3",
         "u32 a4", "u32 a5", "u32 a6", "u32 a7",
         "u32 a8", "u32 a9", "u32 a10", "u32 a11",
         "u64 s0", "u64 s1", "u64 s2", "u64 s3",
         "u64 s4", "u64 s5", "u64 s6", "u64 s7",
         "u64 s8", "u64 s9", "u64 s10", "u64 s11",
         "float f0", "float f1", "u32 opcode"], r"""
    union tbo_layout_lds_t {
        float solve_x[64 * 256];
        u32   tr32[64 * 65];
        u16   tr16[64 * 66];
    };
    __attribute__((address_space(3), aligned(16))) static union tbo_layout_lds_t lds_u;

    if (opcode == 0u || opcode == 1u) {
        // 0: acc_add, 1: set_region
        // p0=src1, dst=dst, a0..a3=ne10..ne13, s0..s2=r_nb1..3, s3=offset, s4..s6=s_nb1..3
        u64 i = (u64)WG_X() * 256u + LID_X();
        u64 total = (u64)a0 * a1 * a2 * a3;
        if (i >= total) return;
        u64 t = i;
        u32 i0 = (u32)(t % a0); t /= a0;
        u32 i1 = (u32)(t % a1); t /= a1;
        u32 i2 = (u32)(t % a2); t /= a2;
        u32 i3 = (u32)t;
        u64 soff = (u64)i0 * 4u + (u64)i1 * s4 + (u64)i2 * s5 + (u64)i3 * s6;
        u64 doff = s3 + (u64)i0 * 4u + (u64)i1 * s0 + (u64)i2 * s1 + (u64)i3 * s2;
        if (opcode == 0u) *(float *)(dst + doff) += *(const float *)(p0 + soff);
        else              *(u32 *)(dst + doff)   =  *(const u32 *)(p0 + soff);
        return;
    }
    if (opcode == 2u) {
        // diag_generic: p0=a, dst=dst, a0..a3=ne0..3, a4=type, s0..s1=s_nb2..3, s2..s5=d_nb0..3
        u64 i = (u64)WG_X() * 256u + LID_X();
        u64 total = (u64)a0 * a1 * a2 * a3;
        if (i >= total) return;
        u64 t = i;
        u32 i0 = (u32)(t % a0); t /= a0;
        u32 i1 = (u32)(t % a1); t /= a1;
        u32 i2 = (u32)(t % a2); t /= a2;
        u32 i3 = (u32)t;
        u32 es = (a4 == 0u) ? 4u : (a4 == 4u ? 1u : 2u);
        u64 doff = (u64)i0 * s2 + (u64)i1 * s3 + (u64)i2 * s4 + (u64)i3 * s5;
        if (i0 == i1) {
            u64 soff = (u64)i0 * es + (u64)i2 * s0 + (u64)i3 * s1;
            store_float_type(dst, doff, a4, load_float_type(p0, soff, a4));
        } else {
            store_float_type(dst, doff, a4, 0.0f);
        }
        return;
    }
    if (opcode == 3u) {
        // out_prod_generic: p0=a, p1=b, dst=c, a0=m, a1=n, a2=k, a3=batch2, a4=batch3,
        //   a5=dps2, a6=dps3, a7=btype, a8=atype, s0..s2=a_nb1..3, s3..s6=b_nb0..3, s7..s10=c_nb0..3
        u64 i = (u64)WG_X() * 256u + LID_X();
        u64 total = (u64)a0 * a1 * a3 * a4;
        if (i >= total) return;
        u64 t = i;
        u32 i0 = (u32)(t % a0); t /= a0;
        u32 i1 = (u32)(t % a1); t /= a1;
        u32 i2 = (u32)(t % a3); t /= a3;
        u32 i3 = (u32)t;
        u32 a2_i = i2 / a5;
        u32 a3_i = i3 / a6;
        u32 BLK, BLKB, BSH;
        flash_type_info_(a8, &BLK, &BLKB, &BSH);
        float acc = 0.0f;
        u32 bi = i0 >> BSH;
        u32 jj = i0 & (BLK - 1u);
        for (u32 i01 = 0u; i01 < a2; ++i01) {
            u64 aoff = (u64)bi * (u64)BLKB + (u64)i01 * s0 + (u64)a2_i * s1 + (u64)a3_i * s2;
            float av = flash_dq_type_(a8, p0 + aoff, jj);
            u64 boff = (u64)i1 * s3 + (u64)i01 * s4 + (u64)i2 * s5 + (u64)i3 * s6;
            float bv = load_float_type(p1, boff, a7);
            acc += av * bv;
        }
        u64 coff = (u64)i0 * s7 + (u64)i1 * s8 + (u64)i2 * s9 + (u64)i3 * s10;
        *(float *)(dst + coff) = acc;
        return;
    }
    if (opcode == 4u) {
        // pad_f32: p0=src, dst=dst, a0..a3=ne0..3, a4..a7=s_ne0..3,
        //   a8..a11=lp0..3 (as i32), s4=circular, s0..s3=s_nb0..3
        u64 idx = (u64)WG_X() * 256u + LID_X();
        u64 total = (u64)a0 * a1 * a2 * a3;
        if (idx >= total) return;
        u64 t = idx;
        u32 i0 = (u32)(t % a0); t /= a0;
        u32 i1 = (u32)(t % a1); t /= a1;
        u32 i2 = (u32)(t % a2); t /= a2;
        u32 i3 = (u32)t;
        i32 lp0 = (i32)a8, lp1 = (i32)a9, lp2 = (i32)a10, lp3 = (i32)a11;
        i64 s_0, s_1, s_2, s_3;
        if (s4 != 0ull) {
            i64 c0 = (i64)i0 - (i64)lp0; c0 %= (i64)a4; if (c0 < 0) c0 += a4;
            i64 c1 = (i64)i1 - (i64)lp1; c1 %= (i64)a5; if (c1 < 0) c1 += a5;
            i64 c2 = (i64)i2 - (i64)lp2; c2 %= (i64)a6; if (c2 < 0) c2 += a6;
            i64 c3 = (i64)i3 - (i64)lp3; c3 %= (i64)a7; if (c3 < 0) c3 += a7;
            s_0 = c0; s_1 = c1; s_2 = c2; s_3 = c3;
        } else {
            i64 c0 = (i64)i0 - (i64)lp0, c1 = (i64)i1 - (i64)lp1, c2 = (i64)i2 - (i64)lp2, c3 = (i64)i3 - (i64)lp3;
            if (c0 < 0 || c0 >= (i64)a4 || c1 < 0 || c1 >= (i64)a5 ||
                c2 < 0 || c2 >= (i64)a6 || c3 < 0 || c3 >= (i64)a7) {
                *(float *)(dst + idx * 4u) = 0.0f;
                return;
            }
            s_0 = c0; s_1 = c1; s_2 = c2; s_3 = c3;
        }
        u64 off = (u64)s_0 * s0 + (u64)s_1 * s1 + (u64)s_2 * s2 + (u64)s_3 * s3;
        *(float *)(dst + idx * 4u) = *(const float *)(p0 + off);
        return;
    }
    if (opcode == 5u) {
        // pad_reflect_f32: p0=src, dst=dst, a0..a3=ne0..3, a4=s_ne0, a5=pad0, a6=pad1, s0..s3=s_nb0..3
        u64 idx = (u64)WG_X() * 256u + LID_X();
        u64 total = (u64)a0 * a1 * a2 * a3;
        if (idx >= total) return;
        u64 t = idx;
        u32 i0 = (u32)(t % a0); t /= a0;
        u32 i1 = (u32)(t % a1); t /= a1;
        u32 i2 = (u32)(t % a2); t /= a2;
        u32 i3 = (u32)t;
        u32 sv0;
        if (a4 <= 1u) {
            sv0 = 0u;
        } else if (i0 < a5) {
            u32 d = a5 - i0;
            sv0 = (d < a4) ? d : (a4 - 1u);
        } else if (i0 >= a5 + a4) {
            u32 tt = i0 - (a5 + a4 - 1u);
            sv0 = (tt < a4) ? (a4 - 1u - tt) : 0u;
        } else {
            sv0 = i0 - a5;
        }
        u64 off = (u64)sv0 * s0 + (u64)i1 * s1 + (u64)i2 * s2 + (u64)i3 * s3;
        *(float *)(dst + idx * 4u) = *(const float *)(p0 + off);
        return;
    }
    if (opcode == 6u) {
        // pad_contig0_f32_v4 (2D): p0=src, dst=dst, a0..a3=ne0..3, a4..a7=s_ne0..3,
        //   a8..a11=lp0..3 (i32), s0..s2=s_nb1..3, s3=kfd_slc
        const u32 row = WG_Y();
        u32 i1 = row % a1;
        u32 rt = row / a1;
        u32 i2 = rt % a2;
        u32 i3 = rt / a2;
        if (i3 >= a3) return;
        const u32 n4 = a0 >> 2, sn4 = a4 >> 2, lp0_4 = a8 >> 2;
        const u32 wg_base = WG_X() * 1024u, tid = LID_X();
        f32x4 * dp4 = ((f32x4 *)dst) + (u64)row * n4;
        const i32 c1 = (i32)i1 - (i32)a9, c2 = (i32)i2 - (i32)a10, c3 = (i32)i3 - (i32)a11;
        const bool row_in = (c1 >= 0 && (u32)c1 < a5 && c2 >= 0 && (u32)c2 < a6 && c3 >= 0 && (u32)c3 < a7);
        const f32x4 z4 = {0.0f, 0.0f, 0.0f, 0.0f};
        if (!row_in) {
            #pragma unroll
            #define EL_ST_F4_SLC_(V_, P_) __asm__ volatile("global_store_b128 %0, %1, off slc" :: "v"((__attribute__((address_space(1))) f32x4 *)(P_)), "v"(V_) : "memory")
            for (u32 k = 0u; k < 4u; ++k) {
                const u32 c = wg_base + k * 256u + tid;
                if (c < n4) { if (s3) EL_ST_F4_SLC_(z4, dp4 + c); else dp4[c] = z4; }
            }
            #undef EL_ST_F4_SLC_
            return;
        }
        #define EL_ST_F4_SLC_(V_, P_) __asm__ volatile("global_store_b128 %0, %1, off slc" :: "v"((__attribute__((address_space(1))) f32x4 *)(P_)), "v"(V_) : "memory")
        const f32x4 * sp4 = (const f32x4 *)(p0 + (u64)c1 * s0 + (u64)c2 * s1 + (u64)c3 * s2);
        const bool use_buf_s = (s3 != 0u) && ((u64)sn4 * 16ull <= 0x70000000ull);
        typedef int el_i32x4_ __attribute__((ext_vector_type(4)));
        __amdgpu_buffer_rsrc_t sr_ = __builtin_amdgcn_make_buffer_rsrc((__attribute__((address_space(1))) void *)(u64)sp4, 0, 0x7fffffff, 0x31004000u);
        #pragma unroll
        for (u32 k = 0u; k < 4u; ++k) {
            const u32 c = wg_base + k * 256u + tid;
            if (c < n4) {
                f32x4 v = z4;
                if (c >= lp0_4 && (c - lp0_4) < sn4) {
                    if (use_buf_s) {
                        union { el_i32x4_ i; f32x4 f; } uv_;
                        uv_.i = __builtin_amdgcn_raw_buffer_load_b128(sr_, (c - lp0_4) << 4, 0u, 4);
                        v = uv_.f;
                    } else {
                        v = sp4[c - lp0_4];
                    }
                }
                if (s3) EL_ST_F4_SLC_(v, dp4 + c); else dp4[c] = v;
            }
        }
        #undef EL_ST_F4_SLC_
        return;
    }
    if (opcode == 7u || opcode == 8u) {
        // 7: pad_contig0_f32_v4_1d, 8: pad_contig0_f32
        // p0=src, dst=dst, a0..a3=ne0..3, a4..a7=s_ne0..3, a8..a11=lp0..3, s0..s2=s_nb1..3, s3=total_u, s4=kfd_slc
        const u32 wg_base = WG_X() * 1024u, tid = LID_X();
        const u32 total_u = (u32)s3;
        if (opcode == 7u) {
            const u32 n4 = a0 >> 2, sn4 = a4 >> 2, lp0_4 = a8 >> 2;
            f32x4 * dp4 = (f32x4 *)dst;
            const f32x4 z4 = {0.0f, 0.0f, 0.0f, 0.0f};
            #pragma unroll
            for (u32 k = 0u; k < 4u; ++k) {
                const u32 gid = wg_base + k * 256u + tid;
                if (gid >= total_u) return;
                u32 c0 = gid % n4, row = gid / n4;
                u32 i1 = row % a1, rt = row / a1;
                u32 i2 = rt % a2, i3 = rt / a2;
                const i32 c1 = (i32)i1 - (i32)a9, c2 = (i32)i2 - (i32)a10, c3 = (i32)i3 - (i32)a11;
                f32x4 v = z4;
                if (c0 >= lp0_4 && (c0 - lp0_4) < sn4 &&
                    c1 >= 0 && (u32)c1 < a5 && c2 >= 0 && (u32)c2 < a6 && c3 >= 0 && (u32)c3 < a7) {
                    const f32x4 * sp4 = (const f32x4 *)(p0 + (u64)c1 * s0 + (u64)c2 * s1 + (u64)c3 * s2);
                    v = sp4[c0 - lp0_4];
                }
                if (s4) {
                    __asm__ volatile("global_store_b128 %0, %1, off slc" :: "v"((__attribute__((address_space(1))) f32x4 *)(dp4 + gid)), "v"(v) : "memory");
                } else {
                    dp4[gid] = v;
                }
            }
        } else {
            float * dp = (float *)dst;
            #pragma unroll
            for (u32 k = 0u; k < 4u; ++k) {
                const u32 gid = wg_base + k * 256u + tid;
                if (gid >= total_u) return;
                u32 i0 = gid % a0, row = gid / a0;
                u32 i1 = row % a1, rt = row / a1;
                u32 i2 = rt % a2, i3 = rt / a2;
                const i32 c0 = (i32)i0 - (i32)a8, c1 = (i32)i1 - (i32)a9, c2 = (i32)i2 - (i32)a10, c3 = (i32)i3 - (i32)a11;
                float v = 0.0f;
                if (c0 >= 0 && (u32)c0 < a4 && c1 >= 0 && (u32)c1 < a5 &&
                    c2 >= 0 && (u32)c2 < a6 && c3 >= 0 && (u32)c3 < a7) {
                    v = ((const float *)(p0 + (u64)c1 * s0 + (u64)c2 * s1 + (u64)c3 * s2))[c0];
                }
                dp[gid] = v;
            }
        }
        return;
    }
    if (opcode == 9u) {
        // roll_f32: p0=src, dst=dst, a0..a3=ne0..3, a4..a7=sh0..3 (i32), s0..s3=s_nb0..3
        u64 idx = (u64)WG_X() * 256u + LID_X();
        u64 total = (u64)a0 * a1 * a2 * a3;
        if (idx >= total) return;
        u64 t = idx;
        u32 i0 = (u32)(t % a0); t /= a0;
        u32 i1 = (u32)(t % a1); t /= a1;
        u32 i2 = (u32)(t % a2); t /= a2;
        u32 i3 = (u32)t;
        i64 c0 = (i64)i0 - (i32)a4; c0 %= (i64)a0; if (c0 < 0) c0 += a0;
        i64 c1 = (i64)i1 - (i32)a5; c1 %= (i64)a1; if (c1 < 0) c1 += a1;
        i64 c2 = (i64)i2 - (i32)a6; c2 %= (i64)a2; if (c2 < 0) c2 += a2;
        i64 c3 = (i64)i3 - (i32)a7; c3 %= (i64)a3; if (c3 < 0) c3 += a3;
        u64 off = (u64)c0 * s0 + (u64)c1 * s1 + (u64)c2 * s2 + (u64)c3 * s3;
        *(float *)(dst + idx * 4u) = *(const float *)(p0 + off);
        return;
    }
    if (opcode == 10u) {
        // arange_f32: dst=dst, f0=start, f1=step, a0=n
        u64 i = (u64)WG_X() * 256u + LID_X();
        if (i < a0) ((float *)dst)[i] = f0 + f1 * (float)i;
        return;
    }
    if (opcode == 11u) {
        // timestep_embedding_f32: p0=src, dst=dst, a0=ne0, a1=dim, a2=max_period
        u64 idx = (u64)WG_X() * 256u + LID_X();
        u64 total = (u64)a0 * a1;
        if (idx >= total) return;
        u32 j = (u32)(idx % a1);
        u32 i = (u32)(idx / a1);
        u32 half = a1 / 2u;
        float val = 0.0f;
        if (j < 2u * half) {
            u32 jj = (j < half) ? j : (j - half);
            float timestep = ((const float *)p0)[i];
            float freq = (half > 0u) ? expf(-logf((float)a2) * (float)jj / (float)half) : 0.0f;
            float arg = timestep * freq;
            val = (j < half) ? cosf(arg) : sinf(arg);
        }
        ((float *)dst)[idx] = val;
        return;
    }
    if (opcode == 12u) {
        // tri_generic: p0=src, dst=dst, a0..a3=ne0..3, a4=type, a5=tri_type, s0..s3=s_nb0..3, s4..s7=d_nb0..3
        u64 idx = (u64)WG_X() * 256u + LID_X();
        u64 total = (u64)a0 * a1 * a2 * a3;
        if (idx >= total) return;
        u64 t = idx;
        u32 i0 = (u32)(t % a0); t /= a0;
        u32 i1 = (u32)(t % a1); t /= a1;
        u32 i2 = (u32)(t % a2); t /= a2;
        u32 i3 = (u32)t;
        bool keep = (a5 == 0u) ? (i0 >= i1) : (a5 == 1u) ? (i0 > i1) : (a5 == 2u) ? (i0 <= i1) : (i0 < i1);
        u64 soff = (u64)i0 * s0 + (u64)i1 * s1 + (u64)i2 * s2 + (u64)i3 * s3;
        u64 doff = (u64)i0 * s4 + (u64)i1 * s5 + (u64)i2 * s6 + (u64)i3 * s7;
        store_float_type(dst, doff, a4, keep ? load_float_type(p0, soff, a4) : 0.0f);
        return;
    }
    if (opcode == 13u) {
        // solve_tri_f32: p0=A, p1=B, dst=X, a0=n, a1=k, a2=ne2, a3=ne3, s0..s1=a_nb2..3, s2..s3=b_nb2..3, s4..s5=x_nb2..3
        u64 idx = (u64)WG_X() * 256u + LID_X();
        u64 total = (u64)a1 * a2 * a3;
        if (idx >= total) return;
        u64 t = idx;
        u32 col = (u32)(t % a1); t /= a1;
        u32 i02 = (u32)(t % a2); t /= a2;
        u32 i03 = (u32)t;
        const float * Ap = (const float *)(p0 + (u64)i02 * s0 + (u64)i03 * s1);
        const float * Bp = (const float *)(p1 + (u64)i02 * s2 + (u64)i03 * s3);
        float * Xp = (float *)(dst + (u64)i02 * s4 + (u64)i03 * s5);
        if (a0 <= 64u) {
            const u32 tid = LID_X();
            for (u32 row = 0u; row < a0; ++row) {
                const float * Arow = Ap + (u64)row * a0;
                float sum = 0.0f;
                for (u32 tt = 0u; tt < row; ++tt) sum += Arow[tt] * lds_u.solve_x[tt * 256u + tid];
                float xv = (Bp[(u64)row * a1 + col] - sum) / Arow[row];
                lds_u.solve_x[row * 256u + tid] = xv;
                Xp[(u64)row * a1 + col] = xv;
            }
            return;
        }
        for (u32 row = 0u; row < a0; ++row) {
            const float * Arow = Ap + (u64)row * a0;
            float sum = 0.0f;
            for (u32 tt = 0u; tt < row; ++tt) sum += Arow[tt] * Xp[(u64)tt * a1 + col];
            Xp[(u64)row * a1 + col] = (Bp[(u64)row * a1 + col] - sum) / Arow[row];
        }
        return;
    }
    if (opcode == 14u) {
        // win_part_f32: p0=src, dst=dst, a0..a3=ne0..3, a4=s_ne1, a5=s_ne2, a6=nep0, a7=nep1, a8=w, s0..s3=s_nb0..3
        u64 idx = (u64)WG_X() * 256u + LID_X();
        u64 total = (u64)a0 * a1 * a2 * a3;
        if (idx >= total) return;
        u64 t = idx;
        u32 i0 = (u32)(t % a0); t /= a0;
        u32 i1 = (u32)(t % a1); t /= a1;
        u32 i2 = (u32)(t % a2); t /= a2;
        u32 i3 = (u32)t;
        u32 px = i3 % a6, py = i3 / a6;
        u32 si2 = py * a8 + i2, si1 = px * a8 + i1;
        float v = 0.0f;
        if (si1 < a4 && si2 < a5) v = *(const float *)(p0 + (u64)i0 * s0 + (u64)si1 * s1 + (u64)si2 * s2);
        *(float *)(dst + idx * 4u) = v;
        return;
    }
    if (opcode == 15u) {
        // win_unpart_f32: p0=src, dst=dst, a0..a2=ne0..2, a3=w, s0..s3=s_nb0..3
        u64 idx = (u64)WG_X() * 256u + LID_X();
        u64 total = (u64)a0 * a1 * a2;
        if (idx >= total) return;
        u64 t = idx;
        u32 i0 = (u32)(t % a0); t /= a0;
        u32 i1 = (u32)(t % a1); t /= a1;
        u32 i2 = (u32)t;
        u32 px = (a3 - (a1 % a3)) % a3;
        u32 npx = (px + a1) / a3;
        u32 ip2 = i2 / a3, ip1 = i1 / a3;
        u32 si02 = i2 % a3, si01 = i1 % a3;
        u64 off = (u64)i0 * s0 + (u64)si01 * s1 + (u64)si02 * s2 + (u64)(ip2 * npx + ip1) * s3;
        *(float *)(dst + idx * 4u) = *(const float *)(p0 + off);
        return;
    }
    if (opcode == 16u) {
        // get_rel_pos_f16: p0=src, dst=dst, a0=ne00, a1=ne1, a2=ne2
        u64 idx = (u64)WG_X() * 256u + LID_X();
        u64 total = (u64)a0 * a1 * a2;
        if (idx >= total) return;
        u32 i0 = (u32)(idx % a0);
        u64 rem = idx / a0;
        u32 i1 = (u32)(rem % a1), i2 = (u32)(rem / a1);
        u32 pos = (a1 - i1 - 1u) + i2;
        *(u16 *)(dst + idx * 2u) = *(const u16 *)(p0 + ((u64)pos * a0 + i0) * 2u);
        return;
    }
    if (opcode == 17u) {
        // add_rel_pos_f32: p0=a, p1=pw, p2=ph, dst=dst, a0=ne10, a1=nblocks
        u64 idx = (u64)WG_X() * 256u + LID_X();
        u64 total = (u64)a1 * a0 * a0;
        if (idx >= total) return;
        u64 block = idx / ((u64)a0 * a0);
        u64 rem = idx - block * (u64)a0 * a0;
        u32 r = (u32)(rem / a0), c = (u32)(rem % a0);
        ((float *)dst)[idx] = ((const float *)p0)[idx] + ((const float *)p2)[block * a0 + r] + ((const float *)p1)[block * a0 + c];
        return;
    }
    if (opcode == 18u) {
        // upscale_f32: p0=src, dst=dst, a0..a3=ne0..3, a4..a7=sne0..3, a8=mode_flags, s0..s3=s_nb0..3
        u64 idx = (u64)WG_X() * 256u + LID_X();
        u64 total = (u64)a0 * a1 * a2 * a3;
        if (idx >= total) return;
        u64 t = idx;
        u32 i0 = (u32)(t % a0); t /= a0;
        u32 i1 = (u32)(t % a1); t /= a1;
        u32 i2 = (u32)(t % a2); t /= a2;
        u32 i3 = (u32)t;
        u32 mode = a8 & 0xFFu;
        float sf0 = (float)a0 / (float)a4, sf1 = (float)a1 / (float)a5;
        float sf2 = (float)a2 / (float)a6, sf3 = (float)a3 / (float)a7;
        float pixel_offset = 0.5f;
        if (a8 & 256u) {
            pixel_offset = 0.0f;
            sf0 = (a0 > 1u && a4 > 1u) ? (float)(a0 - 1u) / (float)(a4 - 1u) : sf0;
            sf1 = (a1 > 1u && a5 > 1u) ? (float)(a1 - 1u) / (float)(a5 - 1u) : sf1;
        }
        u32 i03 = (u32)((float)i3 / sf3); if (i03 >= a7) i03 = a7 - 1u;
        u32 i02 = (u32)((float)i2 / sf2); if (i02 >= a6) i02 = a6 - 1u;
        #define UPS_SRC(xx, yy) fetch_upscale_clamped_(p0, s0, s1, s2, s3, (i32)(xx), (i32)(yy), i02, i03, a4, a5)
        float val = 0.0f;
        if (mode == 0u) {
            u32 i01 = (u32)((float)i1 / sf1); if (i01 >= a5) i01 = a5 - 1u;
            u32 i00 = (u32)((float)i0 / sf0); if (i00 >= a4) i00 = a4 - 1u;
            val = UPS_SRC(i00, i01);
        } else if (mode == 1u && (a8 & 512u)) {
            float support1 = fmaxf_(1.0f, 1.0f / sf1), invscale1 = 1.0f / support1;
            float support0 = fmaxf_(1.0f, 1.0f / sf0), invscale0 = 1.0f / support0;
            float y = ((float)i1 + pixel_offset) / sf1, x = ((float)i0 + pixel_offset) / sf0;
            i64 x_min = (i64)(x - support0 + pixel_offset); if (x_min < 0) x_min = 0;
            i64 x_max = (i64)(x + support0 + pixel_offset); if (x_max > (i64)a4) x_max = a4;
            i64 y_min = (i64)(y - support1 + pixel_offset); if (y_min < 0) y_min = 0;
            i64 y_max = (i64)(y + support1 + pixel_offset); if (y_max > (i64)a5) y_max = a5;
            float sum = 0.0f, tw = 0.0f;
            for (i64 sy = y_min; sy < y_max; ++sy) {
                float wy = fmaxf_(1.0f - fabsf((float)sy - y + pixel_offset) * invscale1, 0.0f);
                for (i64 sx = x_min; sx < x_max; ++sx) {
                    float wx = fmaxf_(1.0f - fabsf((float)sx - x + pixel_offset) * invscale0, 0.0f);
                    float w = wx * wy;
                    if (w <= 0.0f) continue;
                    sum += UPS_SRC((u32)sx, (u32)sy) * w;
                    tw += w;
                }
            }
            val = tw > 0.0f ? sum / tw : 0.0f;
        } else if (mode == 1u) {
            float y = ((float)i1 + pixel_offset) / sf1 - pixel_offset;
            i64 y0 = (i64)floorf(y), y1 = y0 + 1;
            if (y0 < 0) y0 = 0; if (y0 > (i64)a5 - 1) y0 = a5 - 1;
            if (y1 < 0) y1 = 0; if (y1 > (i64)a5 - 1) y1 = a5 - 1;
            float dy = fminf_(1.0f, fmaxf_(0.0f, y - (float)y0));
            float x = ((float)i0 + pixel_offset) / sf0 - pixel_offset;
            i64 x0 = (i64)floorf(x), x1 = x0 + 1;
            if (x0 < 0) x0 = 0; if (x0 > (i64)a4 - 1) x0 = a4 - 1;
            if (x1 < 0) x1 = 0; if (x1 > (i64)a4 - 1) x1 = a4 - 1;
            float dx = fminf_(1.0f, fmaxf_(0.0f, x - (float)x0));
            val = UPS_SRC((u32)x0, (u32)y0) * (1.0f - dx) * (1.0f - dy)
                + UPS_SRC((u32)x1, (u32)y0) * dx * (1.0f - dy)
                + UPS_SRC((u32)x0, (u32)y1) * (1.0f - dx) * dy
                + UPS_SRC((u32)x1, (u32)y1) * dx * dy;
        } else if (mode == 2u) {
            float y = ((float)i1 + pixel_offset) / sf1 - pixel_offset;
            i32 y0 = (i32)floorf(y); float dy = y - (float)y0;
            float x = ((float)i0 + pixel_offset) / sf0 - pixel_offset;
            i32 x0 = (i32)floorf(x); float dx = x - (float)x0;
            float r0 = bicubic_interp_(UPS_SRC(x0-1,y0-1), UPS_SRC(x0,y0-1), UPS_SRC(x0+1,y0-1), UPS_SRC(x0+2,y0-1), dx);
            float r1 = bicubic_interp_(UPS_SRC(x0-1,y0+0), UPS_SRC(x0,y0+0), UPS_SRC(x0+1,y0+0), UPS_SRC(x0+2,y0+0), dx);
            float r2 = bicubic_interp_(UPS_SRC(x0-1,y0+1), UPS_SRC(x0,y0+1), UPS_SRC(x0+1,y0+1), UPS_SRC(x0+2,y0+1), dx);
            float r3 = bicubic_interp_(UPS_SRC(x0-1,y0+2), UPS_SRC(x0,y0+2), UPS_SRC(x0+1,y0+2), UPS_SRC(x0+2,y0+2), dx);
            val = bicubic_interp_(r0, r1, r2, r3, dy);
        }
        #undef UPS_SRC
        *(float *)(dst + idx * 4u) = val;
        return;
    }
    if (opcode == 19u || opcode == 20u) {
        // 19: transpose_u32, 20: transpose_u16
        // p0=src, dst=dst, a0..a3=ne0..3, a4=tx_tiles, a5=ty_tiles, a6=kfd_slc,
        // s0=s_nb0, s1=s_nb2, s2=s_nb3, s3=d_nb1, s4=d_nb2, s5=d_nb3
        const u32 tid = LID_X();
        const u32 ty = WG_X(), gy = WG_Y(), z = WG_Z();
        if (ty >= a5 || gy >= a4) return;
        u32 i2 = z % a2, i3 = z / a2;
        if (i3 >= a3) return;
        const u32 tx = (gy + ty) % a4;
        const u32 i0_base = tx * 64u, i1_base = ty * 64u;
        const u8 * sb = p0 + (u64)i2 * s1 + (u64)i3 * s2;
        u8 * db = dst + (u64)i2 * s4 + (u64)i3 * s5;
        const u32 g8 = tid & 7u, r32 = tid >> 3;
        const bool full_tile = (i0_base + 64u <= a0) && (i1_base + 64u <= a1);
        if (opcode == 19u) {
            if (full_tile && ((((u64)sb) | s0) & 15u) == 0u) {
                const u32 sr = (r32 + tx * 3u + ty * 5u) & 31u;
                const u8 * q0 = sb + (u64)(i0_base + sr) * s0 + (u64)(i1_base + g8 * 4u) * 4u;
                const u8 * q1 = sb + (u64)(i0_base + 32u + sr) * s0 + (u64)(i1_base + g8 * 4u) * 4u;
                u32x4 v00, v01, v10, v11;
                if (a6 && ((u64)(i0_base + 64u) * s0 + (u64)(i1_base + 64u) * 4ull <= 0x70000000ull)) {
                    typedef int el_i32x4_ __attribute__((ext_vector_type(4)));
                    __amdgpu_buffer_rsrc_t sr_ = __builtin_amdgcn_make_buffer_rsrc((__attribute__((address_space(1))) void *)(u64)sb, 0, 0x7fffffff, 0x31004000u);
                    const u32 o0_ = (u32)(q0 - sb), o1_ = (u32)(q1 - sb);
                    union { el_i32x4_ i; u32x4 u; } u00_, u01_, u10_, u11_;
                    u00_.i = __builtin_amdgcn_raw_buffer_load_b128(sr_, o0_, 0u, 4);
                    u01_.i = __builtin_amdgcn_raw_buffer_load_b128(sr_, o0_ + 128u, 0u, 4);
                    u10_.i = __builtin_amdgcn_raw_buffer_load_b128(sr_, o1_, 0u, 4);
                    u11_.i = __builtin_amdgcn_raw_buffer_load_b128(sr_, o1_ + 128u, 0u, 4);
                    v00 = u00_.u; v01 = u01_.u; v10 = u10_.u; v11 = u11_.u;
                } else {
                    v00 = *(const u32x4 *)q0; v01 = *(const u32x4 *)(q0 + 128u);
                    v10 = *(const u32x4 *)q1; v11 = *(const u32x4 *)(q1 + 128u);
                }
                const u32 o0 = sr * 65u + g8 * 4u, o1 = (32u + sr) * 65u + g8 * 4u;
                lds_u.tr32[o0+0u]=v00[0]; lds_u.tr32[o0+1u]=v00[1]; lds_u.tr32[o0+2u]=v00[2]; lds_u.tr32[o0+3u]=v00[3];
                lds_u.tr32[o0+32u]=v01[0]; lds_u.tr32[o0+33u]=v01[1]; lds_u.tr32[o0+34u]=v01[2]; lds_u.tr32[o0+35u]=v01[3];
                lds_u.tr32[o1+0u]=v10[0]; lds_u.tr32[o1+1u]=v10[1]; lds_u.tr32[o1+2u]=v10[2]; lds_u.tr32[o1+3u]=v10[3];
                lds_u.tr32[o1+32u]=v11[0]; lds_u.tr32[o1+33u]=v11[1]; lds_u.tr32[o1+34u]=v11[2]; lds_u.tr32[o1+35u]=v11[3];
            } else {
                const u32 lx = tid & 31u, ly = tid >> 5;
                #pragma unroll
                for (u32 cb = 0u; cb < 2u; ++cb) {
                    const u32 i1_r = i1_base + cb * 32u + lx;
                    if (i1_r < a1) {
                        #pragma unroll
                        for (u32 rb = 0u; rb < 2u; ++rb)
                            for (u32 p = 0u; p < 4u; ++p) {
                                const u32 r0 = rb * 32u + ly + p * 8u, i0_r = i0_base + r0;
                                if (i0_r < a0) lds_u.tr32[r0 * 65u + cb * 32u + lx] = *(const u32 *)(sb + (u64)i0_r * s0 + (u64)i1_r * 4u);
                            }
                    }
                }
            }
            BARRIER();
            if (full_tile && ((((u64)db) | s3) & 15u) == 0u) {
                const u32 wr = (r32 + ty * 3u + tx * 5u) & 31u;
                const u32 c0 = g8 * 4u, c1 = 32u + g8 * 4u;
                u32x4 w00 = {lds_u.tr32[(c0+0u)*65u+wr], lds_u.tr32[(c0+1u)*65u+wr], lds_u.tr32[(c0+2u)*65u+wr], lds_u.tr32[(c0+3u)*65u+wr]};
                u32x4 w01 = {lds_u.tr32[(c1+0u)*65u+wr], lds_u.tr32[(c1+1u)*65u+wr], lds_u.tr32[(c1+2u)*65u+wr], lds_u.tr32[(c1+3u)*65u+wr]};
                u32x4 w10 = {lds_u.tr32[(c0+0u)*65u+32u+wr], lds_u.tr32[(c0+1u)*65u+32u+wr], lds_u.tr32[(c0+2u)*65u+32u+wr], lds_u.tr32[(c0+3u)*65u+32u+wr]};
                u32x4 w11 = {lds_u.tr32[(c1+0u)*65u+32u+wr], lds_u.tr32[(c1+1u)*65u+32u+wr], lds_u.tr32[(c1+2u)*65u+32u+wr], lds_u.tr32[(c1+3u)*65u+32u+wr]};
                u8 * q0 = db + (u64)(i1_base + wr) * s3 + (u64)(i0_base + c0) * 4u;
                u8 * q1 = db + (u64)(i1_base + 32u + wr) * s3 + (u64)(i0_base + c0) * 4u;
                if (a6) {
                    #define EL_ST_U4_SLC_(V_, P_) __asm__ volatile("global_store_b128 %0, %1, off slc" :: "v"((__attribute__((address_space(1))) u32x4 *)(P_)), "v"(V_) : "memory")
                    EL_ST_U4_SLC_(w00, q0); EL_ST_U4_SLC_(w01, q0 + 128u);
                    EL_ST_U4_SLC_(w10, q1); EL_ST_U4_SLC_(w11, q1 + 128u);
                    #undef EL_ST_U4_SLC_
                } else {
                    *(u32x4 *)q0 = w00; *(u32x4 *)(q0 + 128u) = w01;
                    *(u32x4 *)q1 = w10; *(u32x4 *)(q1 + 128u) = w11;
                }
            } else {
                const u32 lx = tid & 31u, ly = tid >> 5;
                #pragma unroll
                for (u32 cb = 0u; cb < 2u; ++cb) {
                    const u32 i0_w = i0_base + cb * 32u + lx;
                    if (i0_w < a0) {
                        #pragma unroll
                        for (u32 rb = 0u; rb < 2u; ++rb)
                            for (u32 p = 0u; p < 4u; ++p) {
                                const u32 r1 = rb * 32u + ly + p * 8u, i1_w = i1_base + r1;
                                if (i1_w < a1) *(u32 *)(db + (u64)i1_w * s3 + (u64)i0_w * 4u) = lds_u.tr32[(cb * 32u + lx) * 65u + r1];
                            }
                    }
                }
            }
        } else {
            if (full_tile && ((((u64)sb) | s0) & 7u) == 0u) {
                const u32 sr = (r32 + tx * 3u + ty * 5u) & 31u;
                const u8 * q0 = sb + (u64)(i0_base + sr) * s0 + (u64)(i1_base + g8 * 4u) * 2u;
                const u8 * q1 = sb + (u64)(i0_base + 32u + sr) * s0 + (u64)(i1_base + g8 * 4u) * 2u;
                u32x2 v00, v01, v10, v11;
                if (a6 && ((u64)(i0_base + 64u) * s0 + (u64)(i1_base + 64u) * 2ull <= 0x70000000ull)) {
                    typedef int el_i32x2_ __attribute__((ext_vector_type(2)));
                    __amdgpu_buffer_rsrc_t sr_ = __builtin_amdgcn_make_buffer_rsrc((__attribute__((address_space(1))) void *)(u64)sb, 0, 0x7fffffff, 0x31004000u);
                    const u32 o0_ = (u32)(q0 - sb), o1_ = (u32)(q1 - sb);
                    union { el_i32x2_ i; u32x2 u; } u00_, u01_, u10_, u11_;
                    u00_.i = __builtin_amdgcn_raw_buffer_load_b64(sr_, o0_, 0u, 4);
                    u01_.i = __builtin_amdgcn_raw_buffer_load_b64(sr_, o0_ + 64u, 0u, 4);
                    u10_.i = __builtin_amdgcn_raw_buffer_load_b64(sr_, o1_, 0u, 4);
                    u11_.i = __builtin_amdgcn_raw_buffer_load_b64(sr_, o1_ + 64u, 0u, 4);
                    v00 = u00_.u; v01 = u01_.u; v10 = u10_.u; v11 = u11_.u;
                } else {
                    v00 = *(const u32x2 *)q0; v01 = *(const u32x2 *)(q0 + 64u);
                    v10 = *(const u32x2 *)q1; v11 = *(const u32x2 *)(q1 + 64u);
                }
                __attribute__((address_space(3))) u32 * t32 = (__attribute__((address_space(3))) u32 *)lds_u.tr16;
                const u32 o0 = sr * 33u + g8 * 2u, o1 = (32u + sr) * 33u + g8 * 2u;
                t32[o0+0u]=v00[0]; t32[o0+1u]=v00[1]; t32[o0+16u]=v01[0]; t32[o0+17u]=v01[1];
                t32[o1+0u]=v10[0]; t32[o1+1u]=v10[1]; t32[o1+16u]=v11[0]; t32[o1+17u]=v11[1];
            } else {
                const u32 lx = tid & 31u, ly = tid >> 5;
                #pragma unroll
                for (u32 cb = 0u; cb < 2u; ++cb) {
                    const u32 i1_r = i1_base + cb * 32u + lx;
                    if (i1_r < a1) {
                        #pragma unroll
                        for (u32 rb = 0u; rb < 2u; ++rb)
                            for (u32 p = 0u; p < 4u; ++p) {
                                const u32 r0 = rb * 32u + ly + p * 8u, i0_r = i0_base + r0;
                                if (i0_r < a0) lds_u.tr16[r0 * 66u + cb * 32u + lx] = *(const u16 *)(sb + (u64)i0_r * s0 + (u64)i1_r * 2u);
                            }
                    }
                }
            }
            BARRIER();
            if (full_tile && ((((u64)db) | s3) & 7u) == 0u) {
                const u32 r32_sw = ((r32 & 1u) << 1) | ((r32 & 2u) >> 1) | (r32 & ~3u);
                const u32 wr = (r32_sw + ((ty * 2u + tx * 4u) & 30u)) & 31u;
                const u32 c0 = g8 * 4u, c1 = 32u + g8 * 4u;
                u32x2 w00 = {(u32)lds_u.tr16[(c0+0u)*66u+wr] | ((u32)lds_u.tr16[(c0+1u)*66u+wr]<<16),
                             (u32)lds_u.tr16[(c0+2u)*66u+wr] | ((u32)lds_u.tr16[(c0+3u)*66u+wr]<<16)};
                u32x2 w01 = {(u32)lds_u.tr16[(c1+0u)*66u+wr] | ((u32)lds_u.tr16[(c1+1u)*66u+wr]<<16),
                             (u32)lds_u.tr16[(c1+2u)*66u+wr] | ((u32)lds_u.tr16[(c1+3u)*66u+wr]<<16)};
                u32x2 w10 = {(u32)lds_u.tr16[(c0+0u)*66u+32u+wr] | ((u32)lds_u.tr16[(c0+1u)*66u+32u+wr]<<16),
                             (u32)lds_u.tr16[(c0+2u)*66u+32u+wr] | ((u32)lds_u.tr16[(c0+3u)*66u+32u+wr]<<16)};
                u32x2 w11 = {(u32)lds_u.tr16[(c1+0u)*66u+32u+wr] | ((u32)lds_u.tr16[(c1+1u)*66u+32u+wr]<<16),
                             (u32)lds_u.tr16[(c1+2u)*66u+32u+wr] | ((u32)lds_u.tr16[(c1+3u)*66u+32u+wr]<<16)};
                u8 * q0 = db + (u64)(i1_base + wr) * s3 + (u64)(i0_base + c0) * 2u;
                u8 * q1 = db + (u64)(i1_base + 32u + wr) * s3 + (u64)(i0_base + c0) * 2u;
                if (a6) {
                    #define EL_ST_U2_SLC_(V_, P_) __asm__ volatile("global_store_b64 %0, %1, off slc" :: "v"((__attribute__((address_space(1))) u32x2 *)(P_)), "v"(V_) : "memory")
                    EL_ST_U2_SLC_(w00, q0); EL_ST_U2_SLC_(w01, q0 + 64u);
                    EL_ST_U2_SLC_(w10, q1); EL_ST_U2_SLC_(w11, q1 + 64u);
                    #undef EL_ST_U2_SLC_
                } else {
                    *(u32x2 *)q0 = w00; *(u32x2 *)(q0 + 64u) = w01;
                    *(u32x2 *)q1 = w10; *(u32x2 *)(q1 + 64u) = w11;
                }
            } else {
                const u32 lx = tid & 31u, ly = tid >> 5;
                #pragma unroll
                for (u32 cb = 0u; cb < 2u; ++cb) {
                    const u32 i0_w = i0_base + cb * 32u + lx;
                    if (i0_w < a0) {
                        #pragma unroll
                        for (u32 rb = 0u; rb < 2u; ++rb)
                            for (u32 p = 0u; p < 4u; ++p) {
                                const u32 r1 = rb * 32u + ly + p * 8u, i1_w = i1_base + r1;
                                if (i1_w < a1) *(u16 *)(db + (u64)i1_w * s3 + (u64)i0_w * 2u) = lds_u.tr16[(cb * 32u + lx) * 66u + r1];
                            }
                    }
                }
            }
        }
        return;
    }
"""))
    return out


# ---------------------------------------------------------------------------
# Copy-dequant, Copy-quant, Set-rows (elem_quant shard: 3 kernels here + 1 in w12_quant)
# ---------------------------------------------------------------------------

def emit_copy_quant_kernels():
    out = []
    out.append(emit_kernel("k_copy_dequant_generic",
        ["const u8 * src", "u8 * dst",
         "u32 s_ne0", "u32 s_ne1", "u32 s_ne2", "u32 s_ne3",
         "u32 d_ne0", "u32 d_ne1", "u32 d_ne2", "u32 d_ne3",
         "u32 total_blocks", "u32 dst_contig",
         "u64 s_nb0", "u64 s_nb1", "u64 s_nb2", "u64 s_nb3",
         "u64 d_nb0", "u64 d_nb1", "u64 d_nb2", "u64 d_nb3",
         "u32 stype"], """
    u32 BLK, BLKB, BSH;
    flash_type_info_(stype, &BLK, &BLKB, &BSH);
    if (dst_contig) {
        u64 e = (u64) WG_X() * 256u + LID_X();
        u64 total_elems = (u64) total_blocks << BSH;
        if (e >= total_elems) return;
        u64 jb = e >> BSH;
        u32 j = (u32) (e & (BLK - 1u));
        u32 b0, i1, i2, i3;
        if (jb <= 0xffffffffull) {
            u32 t = (u32) jb;
            b0 = t % s_ne0; t /= s_ne0;
            i1 = t % s_ne1; t /= s_ne1;
            i2 = t % s_ne2; i3 = t / s_ne2;
        } else {
            u64 t = jb;
            b0 = (u32) (t % s_ne0); t /= s_ne0;
            i1 = (u32) (t % s_ne1); t /= s_ne1;
            i2 = (u32) (t % s_ne2); i3 = (u32) (t / s_ne2);
        }
        u64 soff = (u64) b0 * s_nb0 + (u64) i1 * s_nb1 + (u64) i2 * s_nb2 + (u64) i3 * s_nb3;
        ((float *) dst)[e] = flash_dq_type_(stype, src + soff, j);
        return;
    }
    u64 jb = (u64) WG_X() * 256u + LID_X();
    if (jb >= total_blocks) return;
    u64 t = jb;
    u32 b0 = (u32) (t % s_ne0); t /= s_ne0;
    u32 i1 = (u32) (t % s_ne1); t /= s_ne1;
    u32 i2 = (u32) (t % s_ne2); t /= s_ne2;
    u32 i3 = (u32) t;
    u64 soff = (u64) b0 * s_nb0 + (u64) i1 * s_nb1 + (u64) i2 * s_nb2 + (u64) i3 * s_nb3;
    const u8 * sp = src + soff;
    u64 base = jb << BSH;
    for (u32 j = 0; j < BLK; ++j) {
        u64 e = base + j;
        u64 tt = e;
        u32 d0 = (u32) (tt % d_ne0); tt /= d_ne0;
        u32 d1 = (u32) (tt % d_ne1); tt /= d_ne1;
        u32 d2 = (u32) (tt % d_ne2); tt /= d_ne2;
        u32 d3 = (u32) tt;
        u64 doff = (u64) d0 * d_nb0 + (u64) d1 * d_nb1 + (u64) d2 * d_nb2 + (u64) d3 * d_nb3;
        *(float *) (dst + doff) = flash_dq_type_(stype, sp, j);
    }
"""))

    QCOPY_K1 = {"q2_k", "q3_k", "q4_k"}
    QCOPY_K2 = {"q5_k", "q6_k", "iq4_nl", "iq4_xs"}
    qcases_s, qcases_k1, qcases_k2 = [], [], []
    for qi, (qn, _, _, _) in enumerate(QTYPE_META):
        if qn in QCOPY_QUANT:
            dst_expr = "dst_p" if qn in ("q2_k", "q3_k") else "(__attribute__((address_space(1))) u8 *)dst_p"
            line = f"        case {qi}u: q_{qn}_(lbuf, {dst_expr}); break;"
            if qn in QCOPY_K1: qcases_k1.append(line)
            elif qn in QCOPY_K2: qcases_k2.append(line)
            else: qcases_s.append(line)
    out.append(f"""
static inline void quant_block_simple_(u32 qtype, float * lbuf, u8 * dst_p) {{
    switch (qtype) {{
{chr(10).join(qcases_s)}
        default: break;
    }}
}}
static inline void quant_block_k1_(u32 qtype, float * lbuf, u8 * dst_p) {{
    switch (qtype) {{
{chr(10).join(qcases_k1)}
        default: break;
    }}
}}
static inline void quant_block_k2_(u32 qtype, float * lbuf, u8 * dst_p) {{
    switch (qtype) {{
{chr(10).join(qcases_k2)}
        default: break;
    }}
}}
""")

    cq_params = ["const u8 * src", "u8 * dst", "u32 s_esize", "u32 stype",
                 "u32 d_ne0", "u32 d_ne1", "u32 d_ne2", "u32 d_ne3",
                 "u32 total_blocks",
                 "u64 s_nb0", "u64 s_nb1", "u64 s_nb2", "u64 s_nb3",
                 "u64 d_nb0", "u64 d_nb1", "u64 d_nb2", "u64 d_nb3",
                 "u32 qtype"]
    cq_tail = r"""
    if (jb >= total_blocks) return;
    u32 t = jb;
    u32 i0 = t % d_ne0; t /= d_ne0;
    u32 i1 = t % d_ne1; t /= d_ne1;
    u32 i2 = t % d_ne2;
    u32 i3 = t / d_ne2;
    u64 soff = (u64)(i0 * BLK) * s_nb0 + (u64)i1 * s_nb1 + (u64)i2 * s_nb2 + (u64)i3 * s_nb3;
    u64 doff = (u64)i0 * d_nb0 + (u64)i1 * d_nb1 + (u64)i2 * d_nb2 + (u64)i3 * d_nb3;
    if (stype == 0u && s_esize == 4u) {
        const float * sf = (const float *)(src + soff);
        for (u32 j = 0u; j < BLK; ++j) lbuf[j] = sf[j];
    } else {
        for (u32 j = 0u; j < BLK; ++j) lbuf[j] = load_float_type(src, soff + (u64)j * s_esize, stype);
    }"""
    out.append("#pragma clang fp contract(off)\n#pragma clang fp reciprocal(off)\n" + emit_kernel("k_copy_quant_generic", cq_params, r"""
    __attribute__((address_space(3), aligned(16))) static float lds_q[32 * 256];
    u32 BLK, BLKB, BSH;
    flash_type_info_(qtype, &BLK, &BLKB, &BSH);
    const u32 lane = LID_X();
    const u32 jb = WG_X() * 32u + lane;
    float * lbuf = (BLK <= 64u) ? (lds_mm + lane * BLK) : (lds_q + lane * BLK);""" + cq_tail + "\n    quant_block_simple_(qtype, lbuf, dst + doff);\n",
        "amdgpu_flat_work_group_size(32, 32)") + "\n#pragma clang fp contract(fast)\n#pragma clang fp reciprocal(on)\n")
    for ktag, qfn in (("k1", "quant_block_k1_"), ("k2", "quant_block_k2_")):
        out.append("#pragma clang fp contract(off)\n#pragma clang fp reciprocal(off)\n" + emit_kernel(f"k_copy_quant_{ktag}_generic", cq_params, r"""
    if (LID_X() != 0u) return;
    u32 BLK, BLKB, BSH;
    flash_type_info_(qtype, &BLK, &BLKB, &BSH);
    const u32 jb = WG_X();
    float * lbuf = lds_mm;""" + cq_tail + f"\n    {qfn}(qtype, lbuf, dst + doff);\n",
            "amdgpu_flat_work_group_size(32, 32), amdgpu_waves_per_eu(1, 2)") + "\n#pragma clang fp contract(fast)\n#pragma clang fp reciprocal(on)\n")

    # k_set_rows_generic (0 LDS, 0 spills: float + warp_q, mode 0..9)
    # mode: 0=float_generic(32t), 1=f32_to_f16(128t), 2=f32_to_f32(128t), 3=f32_to_bf16(128t),
    #       4=warp_q8_0(128t), 5=warp_q4_0(128t), 6=warp_q4_1(128t), 7=warp_q5_0(128t), 8=warp_q5_1(128t),
    #       9=warp_iq4_nl(128t)
    sr_q_params = ["const u8 * src", "u8 * dst", "const u8 * c",
                   "u32 stype", "u32 dtype", "u32 idx_is_i64",
                   "u32 nc", "u32 nr_total", "u32 b_ne1", "u32 b_ne2",
                   "u32 c_ne1", "u32 c_ne2",
                   "u64 c_nb0", "u64 c_nb1", "u64 c_nb2",
                   "u64 s_nb1", "u64 s_nb2", "u64 s_nb3",
                   "u64 d_nb1", "u64 d_nb2", "u64 d_nb3"]
    sr_params = sr_q_params + ["u32 mode"]
    out.append("#pragma clang fp contract(off)\n#pragma clang fp reciprocal(off)\n" + emit_kernel("k_set_rows_generic", sr_params, r"""
    if (mode >= 4u && mode <= 9u) {
        const u32 tid = LID_X();
        const u32 lane = tid & 31u;
        const u32 wid = tid >> 5;
        const u32 nblocks = nc >> 5;
        u32 r, b_start, b_end, b_step;
        if (nr_total <= 32u) {
            const u32 jb = WG_X() * 4u + wid;
            if (jb >= nr_total * nblocks) return;
            r = jb / nblocks;
            b_start = jb - r * nblocks;
            b_end = b_start + 1u;
            b_step = 1u;
        } else {
            r = WG_X();
            if (r >= nr_total) return;
            b_start = wid;
            b_end = nblocks;
            b_step = 4u;
        }
        const u32 i03 = r / (b_ne2 * b_ne1);
        const u32 rem = r - i03 * b_ne2 * b_ne1;
        const u32 i02 = rem / b_ne1;
        const u32 i01 = rem - i02 * b_ne1;
        const u32 i11 = i02 % c_ne1;
        const u32 i12 = i03 % c_ne2;
        const u64 idx_off = (u64)i01 * c_nb0 + (u64)i11 * c_nb1 + (u64)i12 * c_nb2;
        const i64 target = idx_is_i64 ? *(const i64 *)(c + idx_off) : (i64)(*(const i32 *)(c + idx_off));
        if (target < 0) return;
        const float * srow = (const float *)(src + (u64)i01 * s_nb1 + (u64)i02 * s_nb2 + (u64)i03 * s_nb3);
        u8 * drow = dst + (u64)target * d_nb1 + (u64)i02 * d_nb2 + (u64)i03 * d_nb3;
        const u32 nbytes = (mode == 4u) ? 34u : (mode == 5u || mode == 9u) ? 18u : (mode == 6u) ? 20u : (mode == 7u) ? 22u : 24u;
        for (u32 b = b_start; b < b_end; b += b_step) {
            const float * sf = srow + b * 32u;
            u8 * dp = drow + (u64)b * nbytes;
            const float v = sf[lane];
            if (mode == 4u) {
                float amax = warp_max_(fabsf(v), lane);
                float d = amax / 127.0f;
                float id = amax != 0.0f ? (127.0f / amax) : 0.0f;
                if (lane == 0u) q_st16_(dp, d);
                int q = q_round_even_(v * id);
                if (q > 127) q = 127; if (q < -127) q = -127;
                u32 b0 = (u32)(u8)(i8)q;
                u32 b1 = (u32)__builtin_amdgcn_ds_bpermute((int)((lane | 1u) * 4u), (int)b0);
                u32 b2 = (u32)__builtin_amdgcn_ds_bpermute((int)((lane | 2u) * 4u), (int)b0);
                u32 b3 = (u32)__builtin_amdgcn_ds_bpermute((int)((lane | 3u) * 4u), (int)b0);
                if ((lane & 3u) == 0u) *(u32_u *)(dp + 2u + lane) = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
            } else if (mode == 5u) {
                float maxv = warp_max_abs_val_(v, lane);
                float d = maxv / -8.0f;
                float id = d ? (1.0f / d) : 0.0f;
                int qv = (int)fmaxf_(0.0f, fminf_(15.0f, v * id + 8.5f)) & 15;
                int qhi = __builtin_amdgcn_ds_bpermute((int)((lane | 16u) * 4u), qv);
                u32 b0 = (u32)(qv | (qhi << 4));
                u32 b1 = (u32)__builtin_amdgcn_ds_bpermute((int)((lane | 1u) * 4u), (int)b0);
                u32 b2 = (u32)__builtin_amdgcn_ds_bpermute((int)((lane | 2u) * 4u), (int)b0);
                u32 b3 = (u32)__builtin_amdgcn_ds_bpermute((int)((lane | 3u) * 4u), (int)b0);
                if (lane == 0u) q_st16_(dp, d);
                if (lane < 16u && (lane & 3u) == 0u) *(u32_u *)(dp + 2u + lane) = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
            } else if (mode == 6u) {
                float mn = warp_min_(v, lane), mx = warp_max_(v, lane);
                float d = (mx - mn) / 15.0f;
                float id = d ? (1.0f / d) : 0.0f;
                int qv = (int)fmaxf_(0.0f, fminf_(15.0f, (v - mn) * id + 0.5f)) & 15;
                int qhi = __builtin_amdgcn_ds_bpermute((int)((lane | 16u) * 4u), qv);
                u32 b0 = (u32)(qv | (qhi << 4));
                u32 b1 = (u32)__builtin_amdgcn_ds_bpermute((int)((lane | 1u) * 4u), (int)b0);
                u32 b2 = (u32)__builtin_amdgcn_ds_bpermute((int)((lane | 2u) * 4u), (int)b0);
                u32 b3 = (u32)__builtin_amdgcn_ds_bpermute((int)((lane | 3u) * 4u), (int)b0);
                if (lane == 0u) { q_st16_(dp, d); q_st16_(dp + 2u, mn); }
                if (lane < 16u && (lane & 3u) == 0u) *(u32_u *)(dp + 4u + lane) = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
            } else if (mode == 7u) {
                float maxv = warp_max_abs_val_(v, lane);
                float d = maxv / -16.0f;
                float id = d ? (1.0f / d) : 0.0f;
                int qv = (int)fmaxf_(0.0f, fminf_(31.0f, v * id + 16.5f));
                u32 qh = (u32)__builtin_amdgcn_ballot_w32((qv & 16) != 0);
                int ql = qv & 15;
                int qhi = __builtin_amdgcn_ds_bpermute((int)((lane | 16u) * 4u), ql);
                u32 b0 = (u32)(ql | (qhi << 4));
                u32 b1 = (u32)__builtin_amdgcn_ds_bpermute((int)((lane | 1u) * 4u), (int)b0);
                u32 b2 = (u32)__builtin_amdgcn_ds_bpermute((int)((lane | 2u) * 4u), (int)b0);
                u32 b3 = (u32)__builtin_amdgcn_ds_bpermute((int)((lane | 3u) * 4u), (int)b0);
                if (lane == 0u) { q_st16_(dp, d); *(u32_u *)(dp + 2u) = qh; }
                if (lane < 16u && (lane & 3u) == 0u) *(u32_u *)(dp + 6u + lane) = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
            } else if (mode == 8u) {
                float mn = warp_min_(v, lane), mx = warp_max_(v, lane);
                float d = (mx - mn) / 31.0f;
                float id = d ? (1.0f / d) : 0.0f;
                int qv = (int)fmaxf_(0.0f, fminf_(31.0f, (v - mn) * id + 0.5f));
                u32 qh = (u32)__builtin_amdgcn_ballot_w32((qv & 16) != 0);
                int ql = qv & 15;
                int qhi = __builtin_amdgcn_ds_bpermute((int)((lane | 16u) * 4u), ql);
                u32 b0 = (u32)(ql | (qhi << 4));
                u32 b1 = (u32)__builtin_amdgcn_ds_bpermute((int)((lane | 1u) * 4u), (int)b0);
                u32 b2 = (u32)__builtin_amdgcn_ds_bpermute((int)((lane | 2u) * 4u), (int)b0);
                u32 b3 = (u32)__builtin_amdgcn_ds_bpermute((int)((lane | 3u) * 4u), (int)b0);
                if (lane == 0u) { q_st16_(dp, d); q_st16_(dp + 2u, mn); *(u32_u *)(dp + 4u) = qh; }
                if (lane < 16u && (lane & 3u) == 0u) *(u32_u *)(dp + 8u + lane) = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
            } else {
                float maxv = warp_max_abs_val_(v, lane);
                float amax = fabsf(maxv);
                if (amax < QEPS) {
                    if (lane == 0u) { dp[0] = 0u; dp[1] = 0u; }
                    if (lane < 16u && (lane & 3u) == 0u) *(u32_u *)(dp + 2u + lane) = 0u;
                } else {
                    float d = maxv / (float)iq4nl_val(0u);
                    float idt = 1.0f / d;
                    int qv = q_best_iq4_(idt * v);
                    float qf = (float)iq4nl_val((u32)qv);
                    float w = v * v;
                    float t_sqx = (w * qf) * v;
                    float t_sq2 = (w * qf) * qf;
                    union { float f; u32 u; } ux_in, u2_in;
                    ux_in.f = t_sqx; u2_in.f = t_sq2;
                    float sqx = 0.0f, sq2 = 0.0f;
                    #pragma unroll 4
                    for (u32 j = 0u; j < 32u; ++j) {
                        union { float f; u32 u; } ux_, u2_;
                        ux_.u = (u32)__builtin_amdgcn_ds_bpermute((int)(j * 4u), (int)ux_in.u);
                        u2_.u = (u32)__builtin_amdgcn_ds_bpermute((int)(j * 4u), (int)u2_in.u);
                        sqx += ux_.f;
                        sq2 += u2_.f;
                    }
                    int qhi = __builtin_amdgcn_ds_bpermute((int)((lane | 16u) * 4u), qv);
                    u32 b0 = (u32)(qv | (qhi << 4));
                    u32 b1 = (u32)__builtin_amdgcn_ds_bpermute((int)((lane | 1u) * 4u), (int)b0);
                    u32 b2 = (u32)__builtin_amdgcn_ds_bpermute((int)((lane | 2u) * 4u), (int)b0);
                    u32 b3 = (u32)__builtin_amdgcn_ds_bpermute((int)((lane | 3u) * 4u), (int)b0);
                    if (lane == 0u) q_st16_(dp, sq2 > 0.0f ? (sqx / sq2) : 0.0f);
                    if (lane < 16u && (lane & 3u) == 0u) *(u32_u *)(dp + 2u + lane) = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
                }
            }
        }
        return;
    }

    const u32 tid = LID_X();
    const u32 r = WG_X();
    if (r >= nr_total) return;
    u32 i03 = r / (b_ne2 * b_ne1);
    u32 rem = r - i03 * b_ne2 * b_ne1;
    u32 i02 = rem / b_ne1;
    u32 i01 = rem - i02 * b_ne1;
    u32 i11 = i02 % c_ne1;
    u32 i12 = i03 % c_ne2;
    u64 idx_off = (u64)i01 * c_nb0 + (u64)i11 * c_nb1 + (u64)i12 * c_nb2;
    i64 target = idx_is_i64 ? *(const i64 *)(c + idx_off) : (i64)(*(const i32 *)(c + idx_off));
    if (target < 0) return;
    const u8 * srow = src + (u64)i01 * s_nb1 + (u64)i02 * s_nb2 + (u64)i03 * s_nb3;
    u8 * drow = dst + (u64)target * d_nb1 + (u64)i02 * d_nb2 + (u64)i03 * d_nb3;

    if (mode == 0u) {
        u32 se = type_elem_size_(stype), de = type_elem_size_(dtype);
        for (u32 col = tid; col < nc; col += 32u) {
            store_float_type(drow, (u64)col * de, dtype, load_float_type(srow, (u64)col * se, stype));
        }
        return;
    }
    if (mode == 1u || mode == 3u) {
        const float * sp = (const float *)srow;
        u16 * dp = (u16 *)drow;
        if ((nc & 7u) == 0u && ((((u64)sp) | ((u64)dp)) & 15u) == 0u) {
            const u32 n8 = nc >> 3;
            const f32x4 * s4 = (const f32x4 *)sp;
            u32x4 * d4 = (u32x4 *)dp;
            for (u32 i = tid; i < n8; i += 128u) {
                f32x4 va = s4[i * 2u], vb = s4[i * 2u + 1u];
                d4[i] = (mode == 1u)
                    ? (u32x4){pack_f16x2_(va[0], va[1]), pack_f16x2_(va[2], va[3]), pack_f16x2_(vb[0], vb[1]), pack_f16x2_(vb[2], vb[3])}
                    : (u32x4){pack_bf16x2_(va[0], va[1]), pack_bf16x2_(va[2], va[3]), pack_bf16x2_(vb[0], vb[1]), pack_bf16x2_(vb[2], vb[3])};
            }
        } else if ((nc & 3u) == 0u && ((((u64)sp) & 15u) == 0u) && ((((u64)dp) & 7u) == 0u)) {
            const u32 n4 = nc >> 2;
            const f32x4 * s4 = (const f32x4 *)sp;
            u32x2 * d2 = (u32x2 *)dp;
            for (u32 i = tid; i < n4; i += 128u) {
                f32x4 v = s4[i];
                d2[i] = (mode == 1u)
                    ? (u32x2){pack_f16x2_(v[0], v[1]), pack_f16x2_(v[2], v[3])}
                    : (u32x2){pack_bf16x2_(v[0], v[1]), pack_bf16x2_(v[2], v[3])};
            }
        } else {
            for (u32 col = tid; col < nc; col += 128u) dp[col] = (mode == 1u) ? f32_to_fp16(sp[col]) : f32_to_bf16(sp[col]);
        }
        return;
    }
    const float * sp = (const float *)srow;
    float * dp = (float *)drow;
    if ((nc & 3u) == 0u && ((((u64)sp) | ((u64)dp)) & 15u) == 0u) {
        const u32 n4 = nc >> 2;
        for (u32 i = tid; i < n4; i += 128u) ((f32x4 *)dp)[i] = ((const f32x4 *)sp)[i];
    } else {
        for (u32 col = tid; col < nc; col += 128u) dp[col] = sp[col];
    }
""", attrs="amdgpu_flat_work_group_size(32, 128)") + "\n#pragma clang fp contract(fast)\n#pragma clang fp reciprocal(on)\n")

    sr_mid = r"""
    u32 i03 = r / (b_ne2 * b_ne1);
    u32 rem = r - i03 * b_ne2 * b_ne1;
    u32 i02 = rem / b_ne1;
    u32 i01 = rem - i02 * b_ne1;
    u32 i11 = i02 % c_ne1;
    u32 i12 = i03 % c_ne2;
    u64 idx_off = (u64) i01 * c_nb0 + (u64) i11 * c_nb1 + (u64) i12 * c_nb2;
    i64 target = idx_is_i64 ? *(const i64 *)(c + idx_off) : (i64)(*(const i32 *)(c + idx_off));
    if (target < 0) return;
    const u8 * srow = src + (u64) i01 * s_nb1 + (u64) i02 * s_nb2 + (u64) i03 * s_nb3;
    u8 * drow = dst + (u64) target * d_nb1 + (u64) i02 * d_nb2 + (u64) i03 * d_nb3;
    u32 se = type_elem_size_(stype);
    u32 nblocks = nc >> BSH;"""
    sr_load = r"""
        if (stype == 0u) {
            const float * sf = (const float *) srow + (u64) b * BLK;
            for (u32 j = 0; j < BLK; ++j) lbuf[j] = sf[j];
        } else {
            for (u32 j = 0; j < BLK; ++j) lbuf[j] = load_float_type(srow, (u64)(b * BLK + j) * se, stype);
        }"""
    out.append("#pragma clang fp contract(off)\n#pragma clang fp reciprocal(off)\n" + emit_kernel("k_set_rows_quant_generic", sr_q_params, r"""
    __attribute__((address_space(3), aligned(16))) static float lds_q[32 * 256];
    u32 BLK, BLKB, BSH;
    flash_type_info_(dtype, &BLK, &BLKB, &BSH);
    const u32 lane = LID_X();
    const u32 r = WG_X();
    if (r >= nr_total) return;
    float * lbuf = (BLK <= 64u) ? (lds_mm + lane * BLK) : (lds_q + lane * BLK);""" + sr_mid + "\n    for (u32 b = lane; b < nblocks; b += 32u) {" + sr_load + "\n        quant_block_simple_(dtype, lbuf, drow + (u64) b * BLKB);\n    }\n",
        "amdgpu_flat_work_group_size(32, 32)") + "\n#pragma clang fp contract(fast)\n#pragma clang fp reciprocal(on)\n")
    for ktag, qfn in (("k1", "quant_block_k1_"), ("k2", "quant_block_k2_")):
        out.append("#pragma clang fp contract(off)\n#pragma clang fp reciprocal(off)\n" + emit_kernel(f"k_set_rows_quant_{ktag}_generic", sr_q_params, r"""
    if (LID_X() != 0u) return;
    u32 BLK, BLKB, BSH;
    flash_type_info_(dtype, &BLK, &BLKB, &BSH);
    const u32 r = WG_X();
    if (r >= nr_total) return;
    float * lbuf = lds_mm;""" + sr_mid + "\n    for (u32 b = 0u; b < nblocks; ++b) {" + sr_load + f"\n        {qfn}(dtype, lbuf, drow + (u64) b * BLKB);\n    }}\n",
            "amdgpu_flat_work_group_size(32, 32), amdgpu_waves_per_eu(1, 2)") + "\n#pragma clang fp contract(fast)\n#pragma clang fp reciprocal(on)\n")
    return out


# ---------------------------------------------------------------------------
# Cold TBO Math / Reduce / Norm / Back / FWHT / Opt-Step Dispatcher: k_tbo_math_op (22 ops -> 1)
# Opcodes:
#   0: row_reduce_f32 (32t)     1: row_reduce_f32_256 (256t)  2: argmax_f32 (256t)
#   3: sum_generic (256t)       4: cumsum_f32 (32t)           5: count_equal_i32 (256t)
#   6: repeat_back_f32 (256t)   7: act_back_f32 (256t)        8: rms_norm_back_f32 (32t)
#   9: group_norm_f32 (256t)   10: l2_norm_f32_v4_256 (256t) 11: l2_norm_f32 (32t)
#  12: softmax_back_f32 (32t)  13: get_rows_back_f32 (256t)  14: fwht_lds_f32 (256t)
#  15: fwht_global_f32 (256t)  16: cross_entropy_loss (256t) 17: cross_entropy_loss_back (256t)
#  18: opt_step_adamw_v4       19: opt_step_sgd_v4           20: opt_step_adamw
#  21: opt_step_sgd
# ---------------------------------------------------------------------------

def emit_training_math_kernels():
    out = []
    out.append(emit_kernel("k_tbo_math_op",
        ["u8 * p0", "const u8 * p1", "u8 * p2", "u8 * p3", "const u8 * p4",
         "u32 u0", "u32 u1", "u32 u2", "u32 u3",
         "u32 u4", "u32 u5", "u32 u6", "u32 u7",
         "u64 s0", "u64 s1", "u64 s2", "u64 s3",
         "u64 s4", "u64 s5", "u64 s6", "u64 s7",
         "u64 s8", "u64 s9", "u64 s10", "u64 s11",
         "float f0", "u32 opcode"], r"""
    __attribute__((address_space(3), aligned(16))) static float lds_a[8];
    __attribute__((address_space(3), aligned(16))) static float lds_b[8];
    __attribute__((address_space(3), aligned(16))) static i32   lds_i[8];
    __attribute__((address_space(3), aligned(16))) static double lds_d[8];

    if (opcode == 0u || opcode == 1u) {
        // 0: row_reduce_f32 (32t), 1: row_reduce_f32_256 (256t)
        // p1=src, p0=dst, u0..u3=ne0..3, u4=is_mean, s0..s2=s_nb1..3, s3..s5=d_nb1..3
        u32 row = WG_X(), rows = u1 * u2 * u3;
        if (row >= rows) return;
        u32 t = row, i1 = t % u1; t /= u1; u32 i2 = t % u2, i3 = t / u2;
        const float * sp = (const float *)(p1 + (u64)i1 * s0 + (u64)i2 * s1 + (u64)i3 * s2);
        if (opcode == 0u) {
            u32 lane = LID_X();
            float acc = 0.0f;
            for (u32 i = lane; i < u0; i += 32u) acc += sp[i];
            acc = w12_23_warp_sum_dpp_(acc);
            if (lane == 0u) *(float *)(p0 + (u64)i1 * s3 + (u64)i2 * s4 + (u64)i3 * s5) = u4 ? (acc / (float)u0) : acc;
        } else {
            u32 tid = LID_X(), lane = tid & 31u, wid = tid >> 5;
            float acc = 0.0f;
            if ((u0 & 3u) == 0u && (((u64)sp) & 15u) == 0u) {
                const f32x4 * sp4 = (const f32x4 *)sp;
                for (u32 i = tid; i < (u0 >> 2); i += 256u) { f32x4 v = sp4[i]; acc += v[0]+v[1]+v[2]+v[3]; }
            } else {
                for (u32 i = tid; i < u0; i += 256u) acc += sp[i];
            }
            float ws = w12_23_warp_sum_dpp_(acc);
            if (lane == 0u) lds_a[wid] = ws;
            BARRIER();
            if (tid == 0u) {
                float tot = lds_a[0]+lds_a[1]+lds_a[2]+lds_a[3]+lds_a[4]+lds_a[5]+lds_a[6]+lds_a[7];
                *(float *)(p0 + (u64)i1 * s3 + (u64)i2 * s4 + (u64)i3 * s5) = u4 ? (tot / (float)u0) : tot;
            }
        }
        return;
    }
    if (opcode == 2u) {
        // argmax_f32: p1=a, p0=dst, u0=ne0, u1=ne1, s0=s_nb1, s1=d_nb1
        const u32 tid = LID_X(), lane = tid & 31u, wid = tid >> 5, row = WG_X();
        if (row >= u1) return;
        const u8 * spb = p1 + (u64)row * s0;
        const float * sp = (const float *)spb;
        float best = neg_inf_f(); i32 besti = 0x7fffffff;
        if ((u0 & 3u) == 0u && (((u64)spb) & 15u) == 0u) {
            const f32x4 * sp4 = (const f32x4 *)spb;
            for (u32 idx4 = tid; idx4 < (u0 >> 2); idx4 += 256u) {
                f32x4 v = sp4[idx4]; i32 base = (i32)(idx4 << 2);
                if (v[0] > best || (v[0] == best && base < besti)) { best = v[0]; besti = base; }
                if (v[1] > best || (v[1] == best && base+1 < besti)) { best = v[1]; besti = base+1; }
                if (v[2] > best || (v[2] == best && base+2 < besti)) { best = v[2]; besti = base+2; }
                if (v[3] > best || (v[3] == best && base+3 < besti)) { best = v[3]; besti = base+3; }
            }
        } else {
            for (u32 idx = tid; idx < u0; idx += 256u) {
                float v = sp[idx];
                if (v > best || (v == best && (i32)idx < besti)) { best = v; besti = (i32)idx; }
            }
        }
        {
            float bf = dpp_quad_xor1_(best); i32 bi = (i32)dpp_quad_xor1_u32_((u32)besti);
            if (bf > best || (bf == best && bi < besti)) { best = bf; besti = bi; }
            bf = dpp_quad_xor2_(best); bi = (i32)dpp_quad_xor2_u32_((u32)besti);
            if (bf > best || (bf == best && bi < besti)) { best = bf; besti = bi; }
        }
        #pragma unroll
        for (u32 mask = 16u; mask >= 4u; mask >>= 1) {
            u32 peer = (lane ^ mask) * 4u;
            union { float f; u32 u; } av, bv; av.f = best;
            bv.u = (u32)__builtin_amdgcn_ds_bpermute((int)peer, (int)av.u);
            i32 bi = (i32)__builtin_amdgcn_ds_bpermute((int)peer, besti);
            if (bv.f > best || (bv.f == best && bi < besti)) { best = bv.f; besti = bi; }
        }
        if (lane == 0u) { lds_a[wid] = best; lds_i[wid] = besti; }
        BARRIER();
        if (tid == 0u) {
            float bv = lds_a[0]; i32 bi = lds_i[0];
            for (u32 k = 1u; k < 8u; ++k) if (lds_a[k] > bv || (lds_a[k] == bv && lds_i[k] < bi)) { bv = lds_a[k]; bi = lds_i[k]; }
            *(i32 *)(p0 + (u64)row * s1) = (bi == 0x7fffffff) ? 0 : bi;
        }
        return;
    }
    if (opcode == 3u) {
        // sum_generic: p1=a, p0=dst, u0..u3=ne0..3, u4=type, s0..s3=a_nb0..3
        const u32 tid = LID_X(), lane = tid & 31u, wid = tid >> 5;
        const u64 total = (u64)u0 * u1 * u2 * u3;
        const u64 esz = (u64)type_elem_size_(u4);
        const bool contig = (s0 == esz) && (s1 == (u64)u0 * s0) && (s2 == (u64)u1 * s1) && (s3 == (u64)u2 * s2);
        double sum = 0.0;
        if (contig && u4 == 0u && (((u64)p1 & 15u) == 0u)) {
            const u64 n4 = total >> 2;
            const f32x4 * ap4 = (const f32x4 *)p1;
            for (u64 i4 = tid; i4 < n4; i4 += 256u) { f32x4 v = ap4[i4]; sum += ((double)v[0]+(double)v[1])+((double)v[2]+(double)v[3]); }
            const u64 base = n4 << 2;
            if (base + tid < total) sum += (double)((const float *)p1)[base + tid];
        } else if (contig) {
            for (u64 idx = tid; idx < total; idx += 256u) sum += (double)load_float_type(p1, idx * esz, u4);
        } else {
            for (u64 idx = tid; idx < total; idx += 256u) {
                u64 t = idx; u32 i0 = (u32)(t % u0); t /= u0; u32 i1 = (u32)(t % u1); t /= u1; u32 i2 = (u32)(t % u2), i3 = (u32)(t / u2);
                sum += (double)load_float_type(p1, (u64)i0*s0 + (u64)i1*s1 + (u64)i2*s2 + (u64)i3*s3, u4);
            }
        }
        double ws = warp_sum_f64_(sum, lane);
        if (lane == 0u) lds_double[wid] = ws;
        BARRIER();
        if (tid == 0u) {
            double tot = lds_double[0]+lds_double[1]+lds_double[2]+lds_double[3]+lds_double[4]+lds_double[5]+lds_double[6]+lds_double[7];
            store_float_type(p0, 0, u4, (float)tot);
        }
        return;
    }
    if (opcode == 4u) {
        // cumsum_f32: p1=a, p0=dst, u0..u3=ne0..3, s0..s2=s_nb1..3, s3..s5=d_nb1..3
        const u32 lane = LID_X(), row = WG_X(), rows = u1 * u2 * u3;
        if (row >= rows) return;
        u32 t = row, i1 = t % u1; t /= u1; u32 i2 = t % u2, i3 = t / u2;
        const float * sp = (const float *)(p1 + (u64)i1 * s0 + (u64)i2 * s1 + (u64)i3 * s2);
        float * dp = (float *)(p0 + (u64)i1 * s3 + (u64)i2 * s4 + (u64)i3 * s5);
        float carry = 0.0f;
        for (u32 base = 0u; base < u0; base += 32u) {
            u32 idx = base + lane;
            union { float f; u32 u; } a_, b_;
            a_.f = (idx < u0) ? sp[idx] : 0.0f;
            for (u32 d = 1u; d < 32u; d <<= 1) {
                u32 sl = lane >= d ? (lane - d) : 0u;
                b_.u = (u32)__builtin_amdgcn_ds_bpermute((int)(sl * 4u), (int)a_.u);
                if (lane >= d) a_.f += b_.f;
            }
            if (idx < u0) dp[idx] = a_.f + carry;
            b_.u = (u32)__builtin_amdgcn_ds_bpermute(31 * 4, (int)a_.u);
            carry += b_.f;
        }
        return;
    }
    if (opcode == 5u) {
        // count_equal_i32: p1=a, p4=b, p0=dst, u0..u3=ne0..3, s0..s3=a_nb0..3, s4..s7=b_nb0..3
        const u32 tid = LID_X(), lane = tid & 31u, wid = tid >> 5;
        const u64 total = (u64)u0 * u1 * u2 * u3;
        const bool contig = (s0 == 4u && s4 == 4u && s1 == (u64)u0*4u && s5 == (u64)u0*4u &&
                             s2 == (u64)u1*s1 && s6 == (u64)u1*s5 && s3 == (u64)u2*s2 && s7 == (u64)u2*s6);
        i64 count = 0;
        if (contig && ((((u64)p1 | (u64)p4) & 15u) == 0u)) {
            const u64 n4 = total >> 2;
            const u32x4 * ap4 = (const u32x4 *)p1, * bp4 = (const u32x4 *)p4;
            for (u64 i4 = tid; i4 < n4; i4 += 256u) {
                u32x4 va = ap4[i4], vb = bp4[i4];
                count += (i64)(va[0]==vb[0]) + (i64)(va[1]==vb[1]) + (i64)(va[2]==vb[2]) + (i64)(va[3]==vb[3]);
            }
            const u64 base = n4 << 2;
            if (base + tid < total && ((const i32 *)p1)[base + tid] == ((const i32 *)p4)[base + tid]) count++;
        } else if (contig) {
            for (u64 idx = tid; idx < total; idx += 256u) if (((const i32 *)p1)[idx] == ((const i32 *)p4)[idx]) count++;
        } else {
            for (u64 idx = tid; idx < total; idx += 256u) {
                u64 t = idx; u32 i0 = (u32)(t % u0); t /= u0; u32 i1 = (u32)(t % u1); t /= u1; u32 i2 = (u32)(t % u2), i3 = (u32)(t / u2);
                u64 ao = (u64)i0*s0 + (u64)i1*s1 + (u64)i2*s2 + (u64)i3*s3;
                u64 bo = (u64)i0*s4 + (u64)i1*s5 + (u64)i2*s6 + (u64)i3*s7;
                if (*(const i32 *)(p1 + ao) == *(const i32 *)(p4 + bo)) count++;
            }
        }
        i64 wc = warp_sum_i64_(count, lane);
        if (lane == 0u) ((i64 *)lds_double)[wid] = wc;
        BARRIER();
        if (tid == 0u) {
            i64 * ld = (i64 *)lds_double;
            *(i64 *)p0 = ld[0]+ld[1]+ld[2]+ld[3]+ld[4]+ld[5]+ld[6]+ld[7];
        }
        return;
    }
    if (opcode == 6u) {
        // repeat_back_f32: p1=a, p0=dst, u0..u3=ne0..3, u4..u7=nr0..3, s0..s3=a_nb0..3, s4..s7=d_nb0..3
        u64 i = (u64)WG_X() * 256u + LID_X();
        u64 total = (u64)u0 * u1 * u2 * u3;
        if (i >= total) return;
        u64 t = i; u32 i0 = (u32)(t % u0); t /= u0; u32 i1 = (u32)(t % u1); t /= u1; u32 i2 = (u32)(t % u2), i3 = (u32)(t / u2);
        float sum = 0.0f;
        for (u32 k3 = 0u; k3 < u7; ++k3)
        for (u32 k2 = 0u; k2 < u6; ++k2)
        for (u32 k1 = 0u; k1 < u5; ++k1)
        for (u32 k0 = 0u; k0 < u4; ++k0) {
            u64 off = (u64)(i0 + k0*u0)*s0 + (u64)(i1 + k1*u1)*s1 + (u64)(i2 + k2*u2)*s2 + (u64)(i3 + k3*u3)*s3;
            sum += *(const float *)(p1 + off);
        }
        *(float *)(p0 + (u64)i0*s4 + (u64)i1*s5 + (u64)i2*s6 + (u64)i3*s7) = sum;
        return;
    }
    if (opcode == 7u) {
        // act_back_f32: p1=grad, p4=xp, p0=dst, u0..u3=ne0..3, u4=type, u5=is_silu,
        //   s0..s3=g_nb0..3, s4..s7=x_nb0..3, s8..s11=d_nb0..3
        u64 i = (u64)WG_X() * 256u + LID_X();
        u64 total = (u64)u0 * u1 * u2 * u3;
        if (i >= total) return;
        u64 t = i; u32 i0 = (u32)(t % u0); t /= u0; u32 i1 = (u32)(t % u1); t /= u1; u32 i2 = (u32)(t % u2), i3 = (u32)(t / u2);
        float dy = load_float_type(p1, (u64)i0*s0 + (u64)i1*s1 + (u64)i2*s2 + (u64)i3*s3, u4);
        float x  = load_float_type(p4, (u64)i0*s4 + (u64)i1*s5 + (u64)i2*s6 + (u64)i3*s7, u4);
        float s  = 1.0f / (1.0f + expf(-x));
        float y  = u5 ? (dy * s * (1.0f + x * (1.0f - s))) : (dy * s * (1.0f - s));
        store_float_type(p0, (u64)i0*s8 + (u64)i1*s9 + (u64)i2*s10 + (u64)i3*s11, u4, y);
        return;
    }
    if (opcode == 8u) {
        // rms_norm_back_f32: p1=grad, p4=x, p0=dst, u0..u3=ne0..3, f0=eps, s0..s2=g_nb1..3, s3..s5=x_nb1..3, s6..s8=d_nb1..3
        u32 lane = LID_X(), row = WG_X(), rows = u1 * u2 * u3;
        if (row >= rows) return;
        u32 t = row, i1 = t % u1; t /= u1; u32 i2 = t % u2, i3 = t / u2;
        const float * dz = (const float *)(p1 + (u64)i1*s0 + (u64)i2*s1 + (u64)i3*s2);
        const float * xp = (const float *)(p4 + (u64)i1*s3 + (u64)i2*s4 + (u64)i3*s5);
        float * dx       = (float *)(p0 + (u64)i1*s6 + (u64)i2*s7 + (u64)i3*s8);
        double sum_xx = 0.0, sum_xdz = 0.0;
        for (u32 i = lane; i < u0; i += 32u) { double xv = (double)xp[i]; sum_xx += xv*xv; sum_xdz += xv*(double)dz[i]; }
        double sxx = warp_sum_f64_(sum_xx, lane), sxdz = warp_sum_f64_(sum_xdz, lane);
        float mean_eps = (float)(sxx / (double)u0) + f0;
        float sum_eps  = (float)(sxx + (double)f0 * (double)u0);
        float rrms = (mean_eps > 0.0f) ? (1.0f / sqrtf(mean_eps)) : 0.0f;
        float scale_x = (sum_eps > 0.0f) ? ((float)(-sxdz) / sum_eps) : 0.0f;
        for (u32 i = lane; i < u0; i += 32u) dx[i] = (dz[i] + xp[i] * scale_x) * rrms;
        return;
    }
    if (opcode == 9u) {
        // group_norm_f32: p1=a, p0=dst, u0..u3=ne0..3, u4=n_groups, f0=eps, s0..s2=s_nb1..3, s3..s5=d_nb1..3
        const u32 tid = LID_X(), lane = tid & 31u, wid = tid >> 5, wg = WG_X();
        const u32 g = wg % u4, i3 = wg / u4;
        if (i3 >= u3) return;
        const u32 step = (u2 + u4 - 1u) / u4, c0 = g * step;
        u32 c1 = c0 + step; if (c1 > u2) c1 = u2;
        if (c0 >= c1) return;
        const u32 nc = c1 - c0;
        const u64 total_group = (u64)u0 * u1 * nc;
        const u8 * a3 = p1 + (u64)i3 * s2, * ag = a3 + (u64)c0 * s1;
        u8 * d3 = p0 + (u64)i3 * s5, * dg = d3 + (u64)c0 * s4;
        const bool contig = (s0 == (u64)u0*4u && s3 == (u64)u0*4u && (nc == 1u || (s1 == (u64)u0*u1*4u && s4 == (u64)u0*u1*4u)));
        if (contig && (total_group & 3ull) == 0ull && ((((u64)ag) | ((u64)dg)) & 15u) == 0u) {
            const f32x4 * sp4 = (const f32x4 *)ag; f32x4 * dp4 = (f32x4 *)dg;
            const u64 n4 = total_group >> 2;
            float sum = 0.0f;
            for (u64 idx = tid; idx < n4; idx += 256u) { f32x4 v = sp4[idx]; sum += v[0]+v[1]+v[2]+v[3]; }
            { float wr_ = warp_sum_(sum, lane); if (lane == 0u) lds_a[wid] = wr_; }
            BARRIER();
            float mean = (lds_a[0]+lds_a[1]+lds_a[2]+lds_a[3]+lds_a[4]+lds_a[5]+lds_a[6]+lds_a[7]) / (float)total_group;
            float sum2 = 0.0f;
            for (u64 idx = tid; idx < n4; idx += 256u) { f32x4 d = sp4[idx] - mean; sum2 += d[0]*d[0]+d[1]*d[1]+d[2]*d[2]+d[3]*d[3]; }
            { float wr_ = warp_sum_(sum2, lane); if (lane == 0u) lds_b[wid] = wr_; }
            BARRIER();
            float scale = fast_rsqrtf_((lds_b[0]+lds_b[1]+lds_b[2]+lds_b[3]+lds_b[4]+lds_b[5]+lds_b[6]+lds_b[7]) / (float)total_group + f0);
            for (u64 idx = tid; idx < n4; idx += 256u) dp4[idx] = (sp4[idx] - mean) * scale;
            return;
        }
        const u64 plane = (u64)u0 * (u64)u1;
        float sum = 0.0f;
        for (u64 k = tid; k < total_group; k += 256u) {
            u32 c = (u32)(k / plane); u64 rem = k - (u64)c * plane; u32 i1 = (u32)(rem / u0), i0 = (u32)(rem - (u64)i1 * u0);
            sum += ((const float *)(a3 + (u64)(c0 + c) * s1 + (u64)i1 * s0))[i0];
        }
        { float wr_ = warp_sum_(sum, lane); if (lane == 0u) lds_a[wid] = wr_; }
        BARRIER();
        float mean = (lds_a[0]+lds_a[1]+lds_a[2]+lds_a[3]+lds_a[4]+lds_a[5]+lds_a[6]+lds_a[7]) / (float)total_group;
        float sum2 = 0.0f;
        for (u64 k = tid; k < total_group; k += 256u) {
            u32 c = (u32)(k / plane); u64 rem = k - (u64)c * plane; u32 i1 = (u32)(rem / u0), i0 = (u32)(rem - (u64)i1 * u0);
            float v = ((const float *)(a3 + (u64)(c0 + c) * s1 + (u64)i1 * s0))[i0] - mean; sum2 += v * v;
        }
        { float wr_ = warp_sum_(sum2, lane); if (lane == 0u) lds_b[wid] = wr_; }
        BARRIER();
        float scale = fast_rsqrtf_((lds_b[0]+lds_b[1]+lds_b[2]+lds_b[3]+lds_b[4]+lds_b[5]+lds_b[6]+lds_b[7]) / (float)total_group + f0);
        for (u64 k = tid; k < total_group; k += 256u) {
            u32 c = (u32)(k / plane); u64 rem = k - (u64)c * plane; u32 i1 = (u32)(rem / u0), i0 = (u32)(rem - (u64)i1 * u0);
            float v = ((const float *)(a3 + (u64)(c0 + c) * s1 + (u64)i1 * s0))[i0];
            ((float *)(d3 + (u64)(c0 + c) * s4 + (u64)i1 * s3))[i0] = (v - mean) * scale;
        }
        return;
    }
    if (opcode == 10u || opcode == 11u) {
        // 10: l2_norm_f32_v4_256 (s0..s2=s_nb1..3, s3..s5=d_nb1..3), 11: l2_norm_f32 (s0..s3=s_nb0..3, s4..s7=d_nb0..3)
        // p1=a, p0=dst, u0..u3=ne0..3, f0=eps
        u32 row = WG_X(), rows = u1 * u2 * u3;
        if (row >= rows) return;
        u32 t = row, i1 = t % u1; t /= u1; u32 i2 = t % u2, i3 = t / u2;
        if (opcode == 10u) {
            const u32 tid = LID_X(), lane = tid & 31u, wid = tid >> 5, n4 = u0 >> 2;
            const f32x4 * xp4 = (const f32x4 *)(p1 + (u64)i1*s0 + (u64)i2*s1 + (u64)i3*s2);
            f32x4 * yp4       = (f32x4 *)(p0 + (u64)i1*s3 + (u64)i2*s4 + (u64)i3*s5);
            double sum = 0.0;
            for (u32 idx = tid; idx < n4; idx += 256u) {
                f32x4 v = xp4[idx];
                double d0 = (double)v[0], d1 = (double)v[1], d2 = (double)v[2], d3 = (double)v[3];
                sum += d0*d0 + d1*d1 + d2*d2 + d3*d3;
            }
            { double wr_ = warp_sum_f64_(sum, lane); if (lane == 0u) lds_d[wid] = wr_; }
            BARRIER();
            double tot = (lds_d[0]+lds_d[1]+lds_d[2]+lds_d[3]) + (lds_d[4]+lds_d[5]+lds_d[6]+lds_d[7]);
            float norm = (float)__builtin_sqrt(tot);
            float denom = fmaxf_(norm, f0); float scale = (denom > 0.0f) ? (1.0f / denom) : 0.0f;
            for (u32 idx = tid; idx < n4; idx += 256u) yp4[idx] = xp4[idx] * scale;
        } else {
            u32 lane = LID_X();
            u64 sbase = (u64)i1*s1 + (u64)i2*s2 + (u64)i3*s3;
            u64 dbase = (u64)i1*s5 + (u64)i2*s6 + (u64)i3*s7;
            double sum = 0.0;
            for (u32 i = lane; i < u0; i += 32u) { double x = (double)*(const float *)(p1 + sbase + (u64)i*s0); sum += x*x; }
            float norm = sqrtf((float)warp_sum_f64_(sum, lane));
            float denom = fmaxf_(norm, f0); float scale = (denom > 0.0f) ? (1.0f / denom) : 0.0f;
            for (u32 i = lane; i < u0; i += 32u) *(float *)(p0 + dbase + (u64)i*s4) = (*(const float *)(p1 + sbase + (u64)i*s0)) * scale;
        }
        return;
    }
    if (opcode == 12u) {
        // softmax_back_f32: p1=dy, p4=y, p0=dx, u0..u3=ne0..3, f0=scale, s0..s2=dy_nb1..3, s3..s5=y_nb1..3, s6..s8=d_nb1..3
        u32 lane = LID_X(), row = WG_X(), rows = u1 * u2 * u3;
        if (row >= rows) return;
        u32 t = row, i1 = t % u1; t /= u1; u32 i2 = t % u2, i3 = t / u2;
        const float * dyp = (const float *)(p1 + (u64)i1*s0 + (u64)i2*s1 + (u64)i3*s2);
        const float * yp  = (const float *)(p4 + (u64)i1*s3 + (u64)i2*s4 + (u64)i3*s5);
        float * dxp       = (float *)(p0 + (u64)i1*s6 + (u64)i2*s7 + (u64)i3*s8);
        double dot = 0.0;
        for (u32 i = lane; i < u0; i += 32u) dot += (double)yp[i] * (double)dyp[i];
        float d = (float)warp_sum_f64_(dot, lane);
        for (u32 i = lane; i < u0; i += 32u) dxp[i] = f0 * (dyp[i] - d) * yp[i];
        return;
    }
    if (opcode == 13u) {
        // get_rows_back_f32: p1=a, p4=rows, p0=dst, u0=ne0, u1=ne1, u2=nr_total, u3=rows_ne0, u4=stype, s0=a_nb1, s1=rows_nb0, s2=rows_nb1
        u64 i = (u64)WG_X() * 256u + LID_X();
        u64 total = (u64)u0 * u1;
        if (i >= total) return;
        u32 col = (u32)(i % u0), row = (u32)(i / u0);
        float sum = 0.0f;
        for (u32 r = 0u; r < u2; ++r) {
            u32 r0 = r % u3, r1 = r / u3;
            i32 target = *(const i32 *)(p4 + (u64)r0 * s1 + (u64)r1 * s2);
            if ((u32)target == row) sum += load_float_type(p1, (u64)r * s0 + (u64)col * ((u4 == 0u) ? 4u : 2u), u4);
        }
        *(float *)(p0 + i * 4u) = sum;
        return;
    }
    if (opcode == 14u || opcode == 15u) {
        // 14: fwht_lds_f32, 15: fwht_global_f32
        // p1=src, p0=dst, u0=n, u1=ne11, u2=ne12, u3=ne13, u4=stype, s0..s2=s_nb1..3, s3..s5=d_nb1..3
        u32 tid = LID_X(), row = WG_X(), rows = u1 * u2 * u3;
        if (row >= rows) return;
        u32 i11 = row % u1, t = row / u1, i12 = t % u2, i13 = t / u2;
        const u8 * sr = p1 + (u64)i11*s0 + (u64)i12*s1 + (u64)i13*s2;
        u8 * dr       = p0 + (u64)i11*s3 + (u64)i12*s4 + (u64)i13*s5;
        float scale = 1.0f / sqrtf((float)u0);
        u32 esize = type_elem_size_(u4);
        if (opcode == 14u) {
            for (u32 j = tid; j < u0; j += 256u) lds_mm[j] = load_float_type(sr, (u64)j * esize, u4) * scale;
            BARRIER();
            for (u32 len = 1u; len < u0; len <<= 1) {
                for (u32 idx = tid; idx < u0 / 2u; idx += 256u) {
                    u32 grp = idx / len, off = idx - grp * len, i0 = grp * 2u * len + off, i1 = i0 + len;
                    float u = lds_mm[i0], v = lds_mm[i1];
                    lds_mm[i0] = u + v; lds_mm[i1] = u - v;
                }
                BARRIER();
            }
            for (u32 j = tid; j < u0; j += 256u) *(float *)(dr + (u64)j * 4u) = lds_mm[j];
        } else {
            for (u32 j = tid; j < u0; j += 256u) *(float *)(dr + (u64)j * 4u) = load_float_type(sr, (u64)j * esize, u4) * scale;
            GBARRIER();
            for (u32 len = 1u; len < u0; len <<= 1) {
                for (u32 idx = tid; idx < u0 / 2u; idx += 256u) {
                    u32 grp = idx / len, off = idx - grp * len, i0 = grp * 2u * len + off, i1 = i0 + len;
                    float u = *(float *)(dr + (u64)i0 * 4u), v = *(float *)(dr + (u64)i1 * 4u);
                    *(float *)(dr + (u64)i0 * 4u) = u + v; *(float *)(dr + (u64)i1 * 4u) = u - v;
                }
                GBARRIER();
            }
        }
        return;
    }
    if (opcode == 16u) {
        // cross_entropy_loss_f32: p1=s0, p4=s1, p0=dst, u0..u3=ne0..3, s0..s2=s0_nb1..3, s3..s5=s1_nb1..3
        const u32 tid = LID_X(), lane = tid & 31u, wid = tid >> 5, nr = u1 * u2 * u3;
        float acc = 0.0f;
        for (u32 row = 0u; row < nr; ++row) {
            u32 i1 = row % u1, t = row / u1, i2 = t % u2, i3 = t / u2;
            const float * q0 = (const float *)(p1 + (u64)i1*s0 + (u64)i2*s1 + (u64)i3*s2);
            const float * q1 = (const float *)(p4 + (u64)i1*s3 + (u64)i2*s4 + (u64)i3*s5);
            float lmax = neg_inf_f(), lsum = 0.0f, lp01 = 0.0f, lp1 = 0.0f;
            for (u32 i = tid; i < u0; i += 256u) {
                float v = q0[i], y = q1[i];
                if (y != 0.0f) { lp01 += v * y; lp1 += y; }
                if (v > lmax) { lsum = (lmax == neg_inf_f() && lsum == lsum) ? 1.0f : (lsum * fast_expf_(lmax - v) + 1.0f); lmax = v; }
                else if (v != neg_inf_f()) lsum += (v == lmax) ? 1.0f : fast_expf_(v - lmax);
            }
            { float wr_ = w12_23_warp_max_dpp_(lmax); if (lane == 0u) lds_a[wid] = wr_; }
            BARRIER();
            float mx = fmaxf_(fmaxf_(fmaxf_(lds_a[0],lds_a[1]), fmaxf_(lds_a[2],lds_a[3])),
                              fmaxf_(fmaxf_(lds_a[4],lds_a[5]), fmaxf_(lds_a[6],lds_a[7])));
            float rsum = (lmax == neg_inf_f() && lsum == lsum) ? 0.0f : ((lmax == mx) ? lsum : (lsum * fast_expf_(lmax - mx)));
            { float wr_ = w12_23_warp_sum_dpp_(rsum); if (lane == 0u) lds_b[wid] = wr_; }
            BARRIER();
            float sm = (lds_b[0]+lds_b[1]+lds_b[2]+lds_b[3]) + (lds_b[4]+lds_b[5]+lds_b[6]+lds_b[7]);
            const float pos_inf = -neg_inf_f();
            if (__builtin_expect(u0 > 0u && sm != sm, 0)) {
                acc += sm;
            } else if (__builtin_expect(u0 > 0u && mx == pos_inf && sm > 0.0f, 0)) {
                float lp_inf = 0.0f;
                for (u32 i = tid; i < u0; i += 256u) {
                    float y = q1[i];
                    if (y != 0.0f) lp_inf += ((q0[i] == pos_inf) ? 0.0f : neg_inf_f()) * y;
                }
                acc += lp_inf - ((lp1 != 0.0f) ? (logf(sm) * lp1) : 0.0f);
            } else if (u0 > 0u && mx != neg_inf_f() && sm > 0.0f && lp1 != 0.0f) {
                acc += lp01 - (mx + logf(sm)) * lp1;
            } else {
                acc += lp01;
            }
            BARRIER();
        }
        { float wr_ = w12_23_warp_sum_dpp_(acc); if (lane == 0u) lds_b[wid] = wr_; }
        BARRIER();
        if (tid == 0u) *(float *)p0 = -((lds_b[0]+lds_b[1]+lds_b[2]+lds_b[3]) + (lds_b[4]+lds_b[5]+lds_b[6]+lds_b[7])) / (float)nr;
        return;
    }
    if (opcode == 17u) {
        // cross_entropy_loss_back_f32: p1=grad, p2=logits(const), p4=labels, p0=dst,
        //   u0..u3=ne0..3, s0..s2=l_nb1..3, s3..s5=y_nb1..3, s6..s8=d_nb1..3
        const u32 tid = LID_X(), lane = tid & 31u, wid = tid >> 5, row = WG_X(), rows = u1 * u2 * u3;
        if (row >= rows) return;
        u32 i1 = row % u1, t = row / u1, i2 = t % u2, i3 = t / u2;
        const float * sp = (const float *)(p2 + (u64)i1*s0 + (u64)i2*s1 + (u64)i3*s2);
        const float * lp = (const float *)(p4 + (u64)i1*s3 + (u64)i2*s4 + (u64)i3*s5);
        float * dp       = (float *)(p0 + (u64)i1*s6 + (u64)i2*s7 + (u64)i3*s8);
        float d_by_nr = (*(const float *)p1) / (float)rows;
        float lmax = neg_inf_f();
        for (u32 i = tid; i < u0; i += 256u) { float v = sp[i]; if (v > lmax) lmax = v; }
        { float wr_ = w12_23_warp_max_dpp_(lmax); if (lane == 0u) lds_a[wid] = wr_; }
        BARRIER();
        float mx = fmax_hw_(fmax_hw_(fmax_hw_(lds_a[0],lds_a[1]), fmax_hw_(lds_a[2],lds_a[3])),
                            fmax_hw_(fmax_hw_(lds_a[4],lds_a[5]), fmax_hw_(lds_a[6],lds_a[7])));
        float lsum = 0.0f;
        for (u32 i = tid; i < u0; i += 256u) {
            float v = sp[i];
            if (mx != neg_inf_f() && v != neg_inf_f()) lsum += (v == mx) ? 1.0f : fast_expf_(v - mx);
        }
        { float wr_ = w12_23_warp_sum_dpp_(lsum); if (lane == 0u) lds_b[wid] = wr_; }
        BARRIER();
        float sum = w12_23_lds8_sum_(lds_b);
        float inv = (sum > 0.0f) ? fast_rcpf_(sum) : 0.0f;
        for (u32 i = tid; i < u0; i += 256u) {
            float v = sp[i];
            float e = (mx == neg_inf_f() || v == neg_inf_f()) ? 0.0f : ((v == mx) ? 1.0f : fast_expf_(v - mx));
            dp[i] = (e * inv - lp[i]) * d_by_nr;
        }
        return;
    }
    if (opcode == 18u || opcode == 19u) {
        // 18: opt_step_adamw_v4, 19: opt_step_sgd_v4
        // p0=wbuf, p1=gbuf, p2=mbuf, p3=vbuf, p4=params, u0=n4
        const u32 i = WG_X() * 256u + LID_X();
        if (i >= u0) return;
        const float * pp = (const float *)p4;
        if (opcode == 18u) {
            const float alpha = pp[0], beta1 = pp[1], beta2 = pp[2], eps = pp[3];
            const float keep = 1.0f - alpha * pp[4], beta1h = pp[5], beta2h = pp[6];
            f32x4 w = ((f32x4 *)p0)[i], g = ((const f32x4 *)p1)[i], m = ((f32x4 *)p2)[i], v = ((f32x4 *)p3)[i];
            m = m * beta1 + g * (1.0f - beta1);
            v = v * beta2 + g * g * (1.0f - beta2);
            ((f32x4 *)p2)[i] = m; ((f32x4 *)p3)[i] = v;
            f32x4 mh = m * beta1h;
            ((f32x4 *)p0)[i] = (f32x4){
                w[0]*keep - alpha*mh[0]*fast_rcpf_(sqrtf(v[0]*beta2h)+eps),
                w[1]*keep - alpha*mh[1]*fast_rcpf_(sqrtf(v[1]*beta2h)+eps),
                w[2]*keep - alpha*mh[2]*fast_rcpf_(sqrtf(v[2]*beta2h)+eps),
                w[3]*keep - alpha*mh[3]*fast_rcpf_(sqrtf(v[3]*beta2h)+eps)};
        } else {
            const float alpha = pp[0], keep = 1.0f - alpha * pp[1];
            ((f32x4 *)p0)[i] = ((f32x4 *)p0)[i] * keep - ((const f32x4 *)p1)[i] * alpha;
        }
        return;
    }
    if (opcode == 20u || opcode == 21u) {
        // 20: opt_step_adamw, 21: opt_step_sgd
        // p0=wbuf, p1=gbuf, p2=mbuf, p3=vbuf, p4=params, u0..u3=ne0..3, s0..s3=nb0..3
        u64 i = (u64)WG_X() * 256u + LID_X();
        u64 total = (u64)u0 * u1 * u2 * u3;
        if (i >= total) return;
        u64 t = i; u32 i0 = (u32)(t % u0); t /= u0; u32 i1 = (u32)(t % u1); t /= u1; u32 i2 = (u32)(t % u2), i3 = (u32)(t / u2);
        u64 off = (u64)i0*s0 + (u64)i1*s1 + (u64)i2*s2 + (u64)i3*s3;
        const float * pp = (const float *)p4;
        float * w = (float *)(p0 + off);
        const float * g = (const float *)(p1 + off);
        if (opcode == 20u) {
            float alpha = pp[0], beta1 = pp[1], beta2 = pp[2], eps = pp[3], keep = 1.0f - alpha * pp[4];
            float * m = (float *)(p2 + off), * v = (float *)(p3 + off);
            m[0] = m[0] * beta1 + g[0] * (1.0f - beta1);
            v[0] = v[0] * beta2 + g[0] * g[0] * (1.0f - beta2);
            w[0] = w[0] * keep - alpha * (m[0] * pp[5]) / (sqrtf(v[0] * pp[6]) + eps);
        } else {
            w[0] = w[0] * (1.0f - pp[0] * pp[1]) - pp[0] * g[0];
        }
        return;
    }
""", attrs="amdgpu_flat_work_group_size(32, 256)"))
    return out


# ---------------------------------------------------------------------------
# Argsort / Bitonic Dispatcher: k_argsort_op (14 -> 1)
# mode:
#   0: bitonic_init    (scratch=dst, n, P=p0, n_rows)
#   1: bitonic_stage   (src, scratch=dst, P=p0, ksz=p1, j=p2, asc, s_row=s_nb1, n_rows)
#   2: bitonic_out     (scratch=src, dst, P=p0, out_count, n_rows, d_row=d_nb1)
#   3..7: bitonic_warp {32,64,128,256,512} (p0=wpr)
#   8..10: bitonic_lds {256,512,1024}
#  11..13: argsort_radix {2k,4k,8k}
# ---------------------------------------------------------------------------

def emit_w12_argsort_kernels():
    out = []

    def _gen_ballot8_pair_asm():
        lines = [
            '"v_and_b32_e32 %2, 1, %6\\n\\t"',
            '"v_and_b32_e32 %3, 1, %7\\n\\t"',
            '"v_cmp_ne_u32_e64 %4, 0, %2\\n\\t"',
            '"v_cmp_ne_u32_e64 %5, 0, %3\\n\\t"',
            '"v_cndmask_b32_e64 %2, -1, 0, %4\\n\\t"',
            '"v_cndmask_b32_e64 %3, -1, 0, %5\\n\\t"',
            '"v_xor_b32_e32 %0, %4, %2\\n\\t"',
            '"v_xor_b32_e32 %1, %5, %3\\n\\t"',
        ]
        for bit in range(1, 8):
            if bit < 7:
                m = 1 << bit
                lines.append(f'"v_and_b32_e32 %2, {m}, %6\\n\\t"')
                lines.append(f'"v_and_b32_e32 %3, {m}, %7\\n\\t"')
                lines.append('"v_cmp_ne_u32_e64 %4, 0, %2\\n\\t"')
                lines.append('"v_cmp_ne_u32_e64 %5, 0, %3\\n\\t"')
            else:
                lines.append('"v_cmp_lt_u32_e64 %4, 0x7f, %6\\n\\t"')
                lines.append('"v_cmp_lt_u32_e64 %5, 0x7f, %7\\n\\t"')
            lines.extend([
                '"v_cndmask_b32_e64 %2, -1, 0, %4\\n\\t"',
                '"v_cndmask_b32_e64 %3, -1, 0, %5\\n\\t"',
                '"v_xor_b32_e32 %2, %4, %2\\n\\t"',
                '"v_xor_b32_e32 %3, %5, %3\\n\\t"',
                '"v_and_b32_e32 %0, %0, %2\\n\\t"',
                '"v_and_b32_e32 %1, %1, %3' + ('\\n\\t"' if bit < 7 else '"'),
            ])
        return "\n        ".join(lines)

    out.append(f"""
static inline u32 w12_sort_xor1_u32_(u32 x) {{ return (u32)__builtin_amdgcn_mov_dpp((int)x, 0xb1, 0xf, 0xf, 1); }}
static inline u32 w12_sort_xor2_u32_(u32 x) {{ return (u32)__builtin_amdgcn_mov_dpp((int)x, 0x4e, 0xf, 0xf, 1); }}
static inline u32 w12_sort_xor4_u32_(u32 x) {{ return (u32)__builtin_amdgcn_permlane16(x, x, 0x32107654u, 0xba98fedcu, 1, 0); }}
static inline u32 w12_sort_xor8_u32_(u32 x) {{ return (u32)__builtin_amdgcn_permlane16(x, x, 0xfedcba98u, 0x76543210u, 1, 0); }}
static inline u32 w12_sort_xor16_u32_(u32 x) {{ return (u32)__builtin_amdgcn_permlanex16(x, x, 0x76543210u, 0xfedcba98u, 1, 0); }}
static inline u64 w12_sort_shfl_u64_1_(u64 p) {{ return ((u64)w12_sort_xor1_u32_((u32)(p >> 32)) << 32) | (u64)w12_sort_xor1_u32_((u32)p); }}
static inline u64 w12_sort_shfl_u64_2_(u64 p) {{ return ((u64)w12_sort_xor2_u32_((u32)(p >> 32)) << 32) | (u64)w12_sort_xor2_u32_((u32)p); }}
static inline u64 w12_sort_shfl_u64_4_(u64 p) {{ return ((u64)w12_sort_xor4_u32_((u32)(p >> 32)) << 32) | (u64)w12_sort_xor4_u32_((u32)p); }}
static inline u64 w12_sort_shfl_u64_8_(u64 p) {{ return ((u64)w12_sort_xor8_u32_((u32)(p >> 32)) << 32) | (u64)w12_sort_xor8_u32_((u32)p); }}
static inline u64 w12_sort_shfl_u64_16_(u64 p) {{ return ((u64)w12_sort_xor16_u32_((u32)(p >> 32)) << 32) | (u64)w12_sort_xor16_u32_((u32)p); }}
static inline u64 w12_sort_cex_lane_(u64 a, u64 b, bool want_max) {{ return ((a < b) == want_max) ? b : a; }}
static inline u32 w12_sort_warp_scan_inc_u32_(u32 v, u32 lane) {{
    u32 t;
    t = (u32)__builtin_amdgcn_mov_dpp((int)v, 0x111, 0xf, 0xf, 1); if ((lane & 15u) >= 1u) v += t;
    t = (u32)__builtin_amdgcn_mov_dpp((int)v, 0x112, 0xf, 0xf, 1); if ((lane & 15u) >= 2u) v += t;
    t = (u32)__builtin_amdgcn_mov_dpp((int)v, 0x114, 0xf, 0xf, 1); if ((lane & 15u) >= 4u) v += t;
    t = (u32)__builtin_amdgcn_mov_dpp((int)v, 0x118, 0xf, 0xf, 1); if ((lane & 15u) >= 8u) v += t;
    u32 lo_sum = (u32)__builtin_amdgcn_permlanex16(v, v, 0xffffffffu, 0xffffffffu, 1, 0);
    if (lane >= 16u) v += lo_sum;
    return v;
}}
static inline void w12_sort_ballot8_pair_(u32 d0, u32 d1, u32 * s0_out, u32 * s1_out) {{
    u32 s0, s1, t0, t1, sb0, sb1;
    __asm__(
        {_gen_ballot8_pair_asm()}
        : "=&v"(s0), "=&v"(s1), "=&v"(t0), "=&v"(t1), "=&s"(sb0), "=&s"(sb1)
        : "v"(d0), "v"(d1)
    );
    *s0_out = s0; *s1_out = s1;
}}
static inline u32 w12_sort_leader_lds_add_rtn_async_(
    __attribute__((address_space(3))) u32 * addr, u32 cnt, u32 rank) {{
    u32 base = 0u, s_mask, s_save;
    __asm__ volatile(
        "v_cmp_eq_u32_e64 %1, 0, %5\\n\\t"
        "s_and_saveexec_b32 %2, %1\\n\\t"
        "ds_add_rtn_u32 %0, %3, %4\\n\\t"
        "s_mov_b32 exec_lo, %2"
        : "=&v"(base), "=&s"(s_mask), "=&s"(s_save)
        : "v"(addr), "v"(cnt), "v"(rank)
        : "memory", "scc"
    );
    return base;
}}
static inline void w12_sort_hist_p3_add_(
    __attribute__((address_space(3))) u32 * wh_my, u32 d, u32 lane) {{
    u32 fd = (u32)__builtin_amdgcn_readfirstlane((int)d);
    bool all_eq = ((u32)__builtin_amdgcn_ballot_w32(d == fd) == 0xffffffffu);
    u32 inc = all_eq ? 32u : 1u, do_add = (!all_eq || lane == 0u) ? 1u : 0u;
    u32 s_mask, s_save;
    __asm__ volatile(
        "v_cmp_ne_u32_e64 %0, 0, %4\\n\\t"
        "s_and_saveexec_b32 %1, %0\\n\\t"
        "ds_add_u32 %2, %3\\n\\t"
        "s_mov_b32 exec_lo, %1"
        : "=&s"(s_mask), "=&s"(s_save)
        : "v"(&wh_my[d]), "v"(inc), "v"(do_add)
        : "memory", "scc"
    );
}}
""")

    def _gen_warp_bitonic_net(K, base_expr="0u", max_ksz=None):
        P = 32 * K
        if max_ksz is None:
            max_ksz = P
        lines = []
        ksz = 2
        while ksz <= max_ksz:
            j = min(ksz >> 1, P >> 1)
            while j >= 1:
                if j >= 32:
                    jk = j >> 5
                    km = jk - 1
                    for p in range(K >> 1):
                        k0 = ((p & ~km) << 1) | (p & km)
                        k1 = k0 | jk
                        if base_expr == "0u":
                            cond = "(b_ < a_)" if (((k0 * 32) & ksz) == 0) else "(a_ < b_)"
                            lines.append(f"        {{ u64 a_=pv[{k0}], b_=pv[{k1}]; bool sw_={cond}; pv[{k0}]=sw_?b_:a_; pv[{k1}]=sw_?a_:b_; }}")
                        else:
                            lines.append(f"        {{ u64 a_=pv[{k0}], b_=pv[{k1}]; bool asc_=((({base_expr}+{k0*32}u)&{ksz}u)==0u); bool sw_=asc_?(b_<a_):(a_<b_); pv[{k0}]=sw_?b_:a_; pv[{k1}]=sw_?a_:b_; }}")
                else:
                    shfl = f"w12_sort_shfl_u64_{j}_"
                    if ksz < 32:
                        lines.append(f"        {{ bool wm_=(((lane&{j}u)!=0u)!=((lane&{ksz}u)!=0u));")
                        for k in range(K):
                            lines.append(f"          pv[{k}] = w12_sort_cex_lane_(pv[{k}], {shfl}(pv[{k}]), wm_);")
                        lines.append("        }")
                    else:
                        lines.append(f"        {{ bool bj_=((lane&{j}u)!=0u);")
                        for k in range(K):
                            if base_expr == "0u":
                                wm_e = "(!bj_)" if (((k * 32) & ksz) != 0) else "bj_"
                            else:
                                wm_e = f"(bj_!=((({base_expr}+{k*32}u)&{ksz}u)!=0u))"
                            lines.append(f"          pv[{k}] = w12_sort_cex_lane_(pv[{k}], {shfl}(pv[{k}]), {wm_e});")
                        lines.append("        }")
                j >>= 1
            ksz <<= 1
        return "\n".join(lines)

    def _gen_warp_merge(K, ksz_val, base_expr):
        P = 32 * K
        lines = []
        j = P >> 1
        while j >= 32:
            jk = j >> 5
            km = jk - 1
            for p in range(K >> 1):
                k0 = ((p & ~km) << 1) | (p & km)
                k1 = k0 | jk
                lines.append(f"        {{ u64 a_=pv[{k0}], b_=pv[{k1}]; bool asc_=((({base_expr}+{k0*32}u)&{ksz_val}u)==0u); bool sw_=asc_?(b_<a_):(a_<b_); pv[{k0}]=sw_?b_:a_; pv[{k1}]=sw_?a_:b_; }}")
            j >>= 1
        for j in (16, 8, 4, 2, 1):
            shfl = f"w12_sort_shfl_u64_{j}_"
            lines.append(f"        {{ bool bj_=((lane&{j}u)!=0u);")
            for k in range(K):
                lines.append(f"          pv[{k}] = w12_sort_cex_lane_(pv[{k}], {shfl}(pv[{k}]), bj_!=((({base_expr}+{k*32}u)&{ksz_val}u)!=0u));")
            lines.append("        }")
        return "\n".join(lines)

    row_addr = """        u64 s_off = (u64)row * s_nb1, d_off = (u64)row * d_nb1;
        if (row >= ne1) {
            u32 i1_ = row % ne1, t_ = row / ne1, i2_ = t_ % ne2, i3_ = t_ / ne2;
            s_off = (u64)i1_*s_nb1 + (u64)i2_*s_nb2 + (u64)i3_*s_nb3;
            d_off = (u64)i1_*d_nb1 + (u64)i2_*d_nb2 + (u64)i3_*d_nb3;
        }
        const float * sr = (const float *)((const u8 *)src + s_off);
        u8 * drow = dst + d_off;"""

    warp_branches = []
    for idx_m, P in enumerate((32, 64, 128, 256, 512), start=3):
        K = P // 32
        warp_branches.append(f"""    if (mode == {idx_m}u) {{
        const u32 tid = LID_X(), lane = tid & 31u, wid = tid >> 5;
        const u32 row = WG_X() * p0 + wid;
        if (row >= n_rows) return;
{row_addr}
        u64 pv[{K}];
        if (n == {P}u) {{
            float fv[{K}];
            #pragma unroll
            for (u32 k = 0u; k < {K}u; ++k) fv[k] = sr[k * 32u + lane];
            #pragma unroll
            for (u32 k = 0u; k < {K}u; ++k) pv[k] = ((u64)f32_radix_key_(fv[k], asc) << 32) | (u64)(k * 32u + lane);
        }} else {{
            #pragma unroll
            for (u32 k = 0u; k < {K}u; ++k) {{
                u32 g = k * 32u + lane;
                pv[k] = (g < n) ? (((u64)f32_radix_key_(sr[g], asc) << 32) | (u64)g) : 0xffffffff0000ffffull;
            }}
        }}
{_gen_warp_bitonic_net(K, "0u", P)}
        #pragma unroll
        for (u32 k = 0u; k < {K}u; ++k) {{
            u32 g = k * 32u + lane;
            if (g < out_count) *(i32 *)(drow + (u64)g * 4u) = (i32)(u32)pv[k];
        }}
        return;
    }}""")

    lds_branches = [f"""    if (mode == 8u) {{
        __attribute__((address_space(3))) u64 * lds_p = (__attribute__((address_space(3))) u64 *)lds_buf;
        const u32 tid = LID_X(), lane = tid & 31u, wid = tid >> 5, row = WG_X();
        if (row >= n_rows) return;
{row_addr}
        const u32 base_w = wid * 128u;
        u64 pv[4];
        #pragma unroll
        for (u32 k = 0u; k < 4u; ++k) {{
            u32 g = base_w + k * 32u + lane;
            pv[k] = (g < n) ? (((u64)f32_radix_key_(sr[g], asc) << 32) | (u64)g) : 0xffffffff0000ffffull;
        }}
{_gen_warp_bitonic_net(4, "base_w", 128)}
        #pragma unroll
        for (u32 k = 0u; k < 4u; ++k) lds_p[base_w + k * 32u + lane] = pv[k];
        BARRIER();
        {{ const u32 pb = (wid ^ 1u) * 128u; const bool wm = (wid != 0u);
           #pragma unroll
           for (u32 k = 0u; k < 4u; ++k) pv[k] = w12_sort_cex_lane_(pv[k], lds_p[pb + k * 32u + lane], wm); }}
{_gen_warp_merge(4, 256, "base_w")}
        #pragma unroll
        for (u32 k = 0u; k < 4u; ++k) {{
            u32 g = base_w + k * 32u + lane;
            if (g < out_count) *(i32 *)(drow + (u64)g * 4u) = (i32)(u32)pv[k];
        }}
        return;
    }}"""]
    for idx_m, P, K in ((9, 512, 4), (10, 1024, 8)):
        W = 32 * K
        lds_branches.append(f"""    if (mode == {idx_m}u) {{
        __attribute__((address_space(3))) u64 * lds_p0 = (__attribute__((address_space(3))) u64 *)lds_buf;
        __attribute__((address_space(3))) u64 * lds_p1 = lds_p0 + {P}u;
        const u32 tid = LID_X(), lane = tid & 31u, wid = tid >> 5, row = WG_X();
        if (row >= n_rows) return;
{row_addr}
        const u32 base_w = wid * {W}u;
        u64 pv[{K}];
        #pragma unroll
        for (u32 k = 0u; k < {K}u; ++k) {{
            u32 g = base_w + k * 32u + lane;
            pv[k] = (g < n) ? (((u64)f32_radix_key_(sr[g], asc) << 32) | (u64)g) : 0xffffffff0000ffffull;
        }}
{_gen_warp_bitonic_net(K, "base_w", W)}
        #pragma unroll
        for (u32 k = 0u; k < {K}u; ++k) lds_p0[base_w + k * 32u + lane] = pv[k];
        BARRIER();
        {{ const u32 pb = (wid ^ 1u) * {W}u; const bool wm = ((wid & 1u) != 0u) != ((wid & 2u) != 0u);
           #pragma unroll
           for (u32 k = 0u; k < {K}u; ++k) pv[k] = w12_sort_cex_lane_(pv[k], lds_p0[pb + k * 32u + lane], wm); }}
{_gen_warp_merge(K, 2 * W, "base_w")}
        #pragma unroll
        for (u32 k = 0u; k < {K}u; ++k) lds_p1[base_w + k * 32u + lane] = pv[k];
        BARRIER();
        {{ const u32 pb = (wid ^ 2u) * {W}u; const bool wm = ((wid & 2u) != 0u);
           #pragma unroll
           for (u32 k = 0u; k < {K}u; ++k) pv[k] = w12_sort_cex_lane_(pv[k], lds_p1[pb + k * 32u + lane], wm); }}
        #pragma unroll
        for (u32 k = 0u; k < {K}u; ++k) lds_p0[base_w + k * 32u + lane] = pv[k];
        BARRIER();
        {{ const u32 pb = (wid ^ 1u) * {W}u; const bool wm = ((wid & 1u) != 0u);
           #pragma unroll
           for (u32 k = 0u; k < {K}u; ++k) pv[k] = w12_sort_cex_lane_(pv[k], lds_p0[pb + k * 32u + lane], wm); }}
{_gen_warp_merge(K, P, "base_w")}
        #pragma unroll
        for (u32 k = 0u; k < {K}u; ++k) {{
            u32 g = base_w + k * 32u + lane;
            if (g < out_count) *(i32 *)(drow + (u64)g * 4u) = (i32)(u32)pv[k];
        }}
        return;
    }}""")

    radix_branches = []
    for idx_m, max_n in ((11, 2048), (12, 4096), (13, 8192)):
        K = max_n // 256
        K2 = K // 2
        wh_stride = 260 if max_n == 8192 else 256
        scatter_steps = []
        for g4 in range(0, K, 4):
            p0_, p1_ = g4 // 2, g4 // 2 + 1
            scatter_steps.append(f"""            {{
                u32 d0_ = (mk[{g4}]   >> shift) & 255u, d1_ = (mk[{g4+1}] >> shift) & 255u, s0_, s1_;
                w12_sort_ballot8_pair_(d0_, d1_, &s0_, &s1_);
                u32 r0_ = (u32)__builtin_amdgcn_mbcnt_lo((int)s0_, 0), c0_ = (u32)__builtin_popcount(s0_), l0_ = (u32)__builtin_ctz(s0_);
                u32 b0_ = w12_sort_leader_lds_add_rtn_async_(&wh_my[d0_], c0_, r0_);
                u32 r1_ = (u32)__builtin_amdgcn_mbcnt_lo((int)s1_, 0), c1_ = (u32)__builtin_popcount(s1_), l1_ = (u32)__builtin_ctz(s1_);
                u32 b1_ = w12_sort_leader_lds_add_rtn_async_(&wh_my[d1_], c1_, r1_);
                u32 d2_ = (mk[{g4+2}] >> shift) & 255u, d3_ = (mk[{g4+3}] >> shift) & 255u, s2_, s3_;
                w12_sort_ballot8_pair_(d2_, d3_, &s2_, &s3_);
                u32 r2_ = (u32)__builtin_amdgcn_mbcnt_lo((int)s2_, 0), c2_ = (u32)__builtin_popcount(s2_), l2_ = (u32)__builtin_ctz(s2_);
                u32 b2_ = w12_sort_leader_lds_add_rtn_async_(&wh_my[d2_], c2_, r2_);
                u32 r3_ = (u32)__builtin_amdgcn_mbcnt_lo((int)s3_, 0), c3_ = (u32)__builtin_popcount(s3_), l3_ = (u32)__builtin_ctz(s3_);
                u32 b3_ = w12_sort_leader_lds_add_rtn_async_(&wh_my[d3_], c3_, r3_);
                __asm__ volatile("s_waitcnt lgkmcnt(0)" : "+v"(b0_), "+v"(b1_), "+v"(b2_), "+v"(b3_) :: "memory");
                u32 dp0_ = (u32)__builtin_amdgcn_ds_bpermute((int)(l0_ << 2), (int)b0_) + r0_;
                u32 dp1_ = (u32)__builtin_amdgcn_ds_bpermute((int)(l1_ << 2), (int)b1_) + r1_;
                u32 dp2_ = (u32)__builtin_amdgcn_ds_bpermute((int)(l2_ << 2), (int)b2_) + r2_;
                u32 dp3_ = (u32)__builtin_amdgcn_ds_bpermute((int)(l3_ << 2), (int)b3_) + r3_;
                lds_idx[dp0_] = (u16)(mi[{p0_}] & 0xffffu); lds_idx[dp1_] = (u16)(mi[{p0_}] >> 16);
                lds_idx[dp2_] = (u16)(mi[{p1_}] & 0xffffu); lds_idx[dp3_] = (u16)(mi[{p1_}] >> 16);
                mdp[{p0_}] = (dp0_ & 0xffffu) | (dp1_ << 16);
                mdp[{p1_}] = (dp2_ & 0xffffu) | (dp3_ << 16);
            }}""")
        radix_branches.append(f"""    if (mode == {idx_m}u) {{
        __attribute__((address_space(3))) u16 * lds_idx  = (__attribute__((address_space(3))) u16 *)lds_buf;
        __attribute__((address_space(3))) u32 * lds_wh   = &lds_buf[{max_n // 2}];
        __attribute__((address_space(3))) u32 * lds_wsum = lds_buf;
        const u32 row = WG_X(), tid = LID_X(), lane = tid & 31u, wid = tid >> 5;
{row_addr}
        const u32 w_start = wid * {K * 32}u;
        __attribute__((address_space(3))) u32 * wh_my = lds_wh + wid * {wh_stride}u;
        u32 mk[{K}], mi[{K2}], mdp[{K2}];
        if (w_start + {K * 32}u <= n) {{
            float fv[{K}];
            #pragma unroll
            for (u32 k = 0u; k < {K}u; ++k) fv[k] = sr[w_start + k * 32u + lane];
            #pragma unroll
            for (u32 k = 0u; k < {K}u; ++k) mk[k] = f32_radix_key_(fv[k], asc);
            #pragma unroll
            for (u32 k = 0u; k < {K2}u; ++k) {{ u32 p0_ = w_start + (k * 2u) * 32u + lane; mi[k] = p0_ | ((p0_ + 32u) << 16); }}
        }} else {{
            #pragma unroll
            for (u32 k = 0u; k < {K}u; ++k) {{ u32 p = w_start + k * 32u + lane; mk[k] = (p < n) ? f32_radix_key_(sr[p], asc) : 0xffffffffu; }}
            #pragma unroll
            for (u32 k = 0u; k < {K2}u; ++k) {{
                u32 p0_ = w_start + (k * 2u) * 32u + lane, p1_ = p0_ + 32u;
                mi[k] = ((p0_ < n) ? p0_ : 0xffffu) | (((p1_ < n) ? p1_ : 0xffffu) << 16);
            }}
        }}
        #pragma clang loop unroll(disable)
        for (u32 pass = 0u; pass < 4u; ++pass) {{
            const u32 shift = pass * 8u;
            #pragma unroll
            for (u32 b = 0u; b < 8u; ++b) wh_my[b * 32u + lane] = 0u;
            WAVE_LDS_SYNC();
            if (pass < 3u) {{
                #pragma unroll
                for (u32 k = 0u; k < {K}u; ++k) __atomic_fetch_add(&wh_my[(mk[k] >> shift) & 255u], 1u, __ATOMIC_RELAXED);
            }} else {{
                #pragma unroll
                for (u32 k = 0u; k < {K}u; ++k) w12_sort_hist_p3_add_(wh_my, (mk[k] >> 24u) & 255u, lane);
            }}
            BARRIER();
            u32 wsum = 0u;
            #pragma unroll
            for (u32 w = 0u; w < 8u; ++w) {{ u32 c = lds_wh[w * {wh_stride}u + tid]; lds_wh[w * {wh_stride}u + tid] = wsum; wsum += c; }}
            u32 scan = w12_sort_warp_scan_inc_u32_(wsum, lane);
            if (lane == 31u) lds_wsum[wid] = scan;
            BARRIER();
            u32 w_off = 0u;
            #pragma unroll
            for (u32 w = 0u; w < 8u; ++w) if (w < wid) w_off += lds_wsum[w];
            u32 bin_base = w_off + scan - wsum;
            #pragma unroll
            for (u32 w = 0u; w < 8u; ++w) lds_wh[w * {wh_stride}u + tid] += bin_base;
            BARRIER();
{chr(10).join(scatter_steps)}
            BARRIER();
            if (pass < 3u) {{
                #pragma unroll
                for (u32 k = 0u; k < {K2}u; ++k) {{ u32 p0_ = w_start + (k * 2u) * 32u + lane; mi[k] = (u32)lds_idx[p0_] | ((u32)lds_idx[p0_ + 32u] << 16); }}
                BARRIER();
                #pragma unroll
                for (u32 k = 0u; k < {K2}u; ++k) {{ lds_buf[mdp[k] & 0xffffu] = mk[k * 2u]; lds_buf[mdp[k] >> 16] = mk[k * 2u + 1u]; }}
                BARRIER();
                #pragma unroll
                for (u32 k = 0u; k < {K}u; ++k) mk[k] = lds_buf[w_start + k * 32u + lane];
                BARRIER();
            }}
        }}
        const u32 oc4 = out_count >> 2;
        if ((((u64)drow) & 15u) == 0u) {{
            u32x4 * dp4 = (u32x4 *)drow;
            const __attribute__((address_space(3))) u32x2 * idx_p2 = (const __attribute__((address_space(3))) u32x2 *)lds_idx;
            for (u32 i = tid; i < oc4; i += 256u) {{ u32x2 w2 = idx_p2[i]; dp4[i] = (u32x4){{w2[0]&0xffffu, w2[0]>>16, w2[1]&0xffffu, w2[1]>>16}}; }}
            for (u32 i = (oc4 << 2) + tid; i < out_count; i += 256u) *(i32 *)(drow + (u64)i * 4u) = (i32)lds_idx[i];
        }} else {{
            for (u32 i = tid; i < out_count; i += 256u) *(i32 *)(drow + (u64)i * 4u) = (i32)lds_idx[i];
        }}
        return;
    }}""")

    out.append(emit_kernel("k_argsort_op",
        ["const float * src", "u8 * dst",
         "u32 n", "u32 out_count", "u32 asc", "u32 n_rows",
         "u32 p0", "u32 p1", "u32 p2",
         "u32 ne1", "u32 ne2",
         "u64 s_nb1", "u64 s_nb2", "u64 s_nb3",
         "u64 d_nb1", "u64 d_nb2", "u64 d_nb3",
         "u32 mode"],
        """
    __attribute__((address_space(3), aligned(16))) static u32 lds_buf[8192];
    if (mode == 0u) {
        u32 row = WG_X(); if (row >= n_rows) return;
        u32 * arr = (u32 *)(dst + (u64)row * p0 * 4u);
        for (u32 i = LID_X(); i < p0; i += 256u) arr[i] = (i < n) ? i : 0xffffffffu;
        return;
    }
    if (mode == 1u) {
        u32 row = WG_X(); if (row >= n_rows) return;
        u32 i1 = (ne1 > 0u) ? (row % ne1) : row;
        u32 t  = (ne1 > 0u) ? (row / ne1) : 0u;
        u32 i2 = (ne2 > 0u) ? (t % ne2) : 0u;
        u32 i3 = (ne2 > 0u) ? (t / ne2) : 0u;
        const float * sr = (const float *)((const u8 *)src + (u64)i1 * s_nb1 + (u64)i2 * s_nb2 + (u64)i3 * s_nb3);
        u32 * arr = (u32 *)(dst + (u64)row * p0 * 4u);
        for (u32 i = LID_X(); i < p0; i += 256u) {
            u32 ip = i ^ p2;
            if (ip > i) {
                u32 a = arr[i], b = arr[ip];
                bool ab = idx_better_(sr, a, b, asc), dir = ((i & p1) == 0u);
                if (dir ? !ab : ab) { arr[i] = b; arr[ip] = a; }
            }
        }
        return;
    }
    if (mode == 2u) {
        u32 row = WG_X(); if (row >= n_rows) return;
        const u32 * arr = (const u32 *)((const u8 *)src + (u64)row * p0 * 4u);
        u32 i1 = (ne1 > 0u) ? (row % ne1) : row;
        u32 t  = (ne1 > 0u) ? (row / ne1) : 0u;
        u32 i2 = (ne2 > 0u) ? (t % ne2) : 0u;
        u32 i3 = (ne2 > 0u) ? (t / ne2) : 0u;
        u8 * drow = dst + (u64)i1 * d_nb1 + (u64)i2 * d_nb2 + (u64)i3 * d_nb3;
        for (u32 i = LID_X(); i < out_count; i += 256u) *(i32 *)(drow + (u64)i * 4u) = (i32)arr[i];
        return;
    }
""" + "\n".join(warp_branches) + "\n" + "\n".join(lds_branches) + "\n" + "\n".join(radix_branches) + "\n",
        attrs="amdgpu_flat_work_group_size(32, 256)"))
    return out


# ---------------------------------------------------------------------------
# Warp-cooperative quantizer: k_quant_warp (5 -> 1: q8_0, q4_0, q4_k, q5_k, q6_k)
# Absorbs k_quant_warp_{q4_k,q5_k} from fa.py!
# ---------------------------------------------------------------------------

def emit_w12_quant_q4k_q6k_iq4xs_kernels():
    out = []
    out.append("""
static inline __amdgpu_buffer_rsrc_t w12_q_buf_rsrc_(const void * p, u32 nbytes) {
    return __builtin_amdgcn_make_buffer_rsrc((void *)p, (short)0, (int)nbytes, 0x31004000);
}
static inline f32x4 w12_q_ld_slc_f32x4_(__amdgpu_buffer_rsrc_t r, u32 off) {
    union { u32x4 u; f32x4 f; } v;
    v.u = (u32x4)__builtin_amdgcn_raw_buffer_load_b128(r, (int)off, 0, 4);
    return v.f;
}
static inline float w12_q_fmed3_(float a, float b, float c) {
    return __builtin_fminf(c, __builtin_fmaxf(a, b));
}
""")

    wq_params = [
        "const u8 * src", "u8 * dst",
        "u32 d_ne0", "u32 d_ne1", "u32 d_ne2", "u32 d_ne3", "u32 total_blocks",
        "u64 s_nb1", "u64 s_nb2", "u64 s_nb3",
        "u64 d_nb0", "u64 d_nb1", "u64 d_nb2", "u64 d_nb3",
        "u32 qmode",
    ]
    # qmode: 0=q8_0, 1=q4_0, 2=q4_k, 3=q5_k, 4=q6_k (all bx=128)
    out.append("#pragma clang fp contract(off)\n#pragma clang fp reciprocal(off)\n" + emit_kernel("k_quant_warp", wq_params, r"""
    union w12_qw_lds_t {
        float x[4 * 320];
        u8    out[4 * 420];
    };
    __attribute__((address_space(3), aligned(16))) static union w12_qw_lds_t lds_u;
    const u32 tid  = LID_X();
    const u32 lane = tid & 31u;
    const u32 wid  = tid >> 5;

    if (qmode == 0u) {
        const u32 sub = lane & 7u, b_in_w = lane >> 3, jb_w0 = WG_X() * 32u + wid * 8u;
        if (jb_w0 >= total_blocks) return;
        const bool contig = (s_nb1 == (u64)d_ne0 * 128u && d_nb0 == 34u && d_nb1 == (u64)d_ne0 * 34u &&
                             (d_ne2 == 1u || (s_nb2 == (u64)d_ne1 * s_nb1 && d_nb2 == (u64)d_ne1 * d_nb1)) &&
                             (d_ne3 == 1u || (s_nb3 == (u64)d_ne2 * s_nb2 && d_nb3 == (u64)d_ne2 * d_nb2)));
        if (contig && jb_w0 + 8u <= total_blocks) {
            const f32x4_u * s4 = (const f32x4_u *)(src + (u64)jb_w0 * 128u);
            f32x4 v0 = s4[lane], v1 = s4[32u + lane];
            __attribute__((address_space(3))) u8 * lw = lds_u.out + wid * 272u;
            #define Q8_DO_4_(VV, ITER) do { \
                float amax = __builtin_fmaxf(__builtin_fmaxf(fabsf((VV)[0]), fabsf((VV)[1])), __builtin_fmaxf(fabsf((VV)[2]), fabsf((VV)[3]))); \
                union { float f; u32 u; } a_, b_; \
                a_.f = amax; b_.u = (u32)__builtin_amdgcn_ds_bpermute((int)((lane ^ 4u) * 4u), (int)a_.u); if (b_.f > amax) amax = b_.f; \
                a_.f = amax; b_.u = (u32)__builtin_amdgcn_ds_bpermute((int)((lane ^ 2u) * 4u), (int)a_.u); if (b_.f > amax) amax = b_.f; \
                a_.f = amax; b_.u = (u32)__builtin_amdgcn_ds_bpermute((int)((lane ^ 1u) * 4u), (int)a_.u); if (b_.f > amax) amax = b_.f; \
                float d = amax / 127.0f, id = d ? (1.0f / d) : 0.0f; \
                int q0 = (int)__builtin_rintf((VV)[0] * id); if (q0 > 127) q0 = 127; if (q0 < -127) q0 = -127; \
                int q1 = (int)__builtin_rintf((VV)[1] * id); if (q1 > 127) q1 = 127; if (q1 < -127) q1 = -127; \
                int q2 = (int)__builtin_rintf((VV)[2] * id); if (q2 > 127) q2 = 127; if (q2 < -127) q2 = -127; \
                int q3 = (int)__builtin_rintf((VV)[3] * id); if (q3 > 127) q3 = 127; if (q3 < -127) q3 = -127; \
                u32 q4 = (u32)(u8)(i8)q0 | ((u32)(u8)(i8)q1 << 8) | ((u32)(u8)(i8)q2 << 16) | ((u32)(u8)(i8)q3 << 24); \
                u32 boff = ((ITER) * 4u + b_in_w) * 34u; \
                if (sub == 0u) *(__attribute__((address_space(3))) u16 *)(lw + boff) = f32_to_fp16(d); \
                *(__attribute__((address_space(3))) u16 *)(lw + boff + 2u + sub * 4u) = (u16)(q4 & 0xffffu); \
                *(__attribute__((address_space(3))) u16 *)(lw + boff + 4u + sub * 4u) = (u16)(q4 >> 16); \
            } while (0)
            Q8_DO_4_(v0, 0u); Q8_DO_4_(v1, 1u);
            #undef Q8_DO_4_
            __builtin_amdgcn_wave_barrier();
            __asm__ volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
            const __attribute__((address_space(3))) u32 * lu = (const __attribute__((address_space(3))) u32 *)lw;
            u8 * dw = dst + (u64)jb_w0 * 34u;
            *(u32_u *)(dw + lane * 4u) = lu[lane];
            *(u32_u *)(dw + 128u + lane * 4u) = lu[32u + lane];
            if (lane < 4u) *(u32_u *)(dw + 256u + lane * 4u) = lu[64u + lane];
            return;
        }
        for (u32 it = 0u; it < 2u; ++it) {
            u32 jb = jb_w0 + it * 4u + b_in_w;
            if (jb < total_blocks) {
                u32 t = jb, i0 = t % d_ne0; t /= d_ne0; u32 i1 = t % d_ne1; t /= d_ne1; u32 i2 = t % d_ne2, i3 = t / d_ne2;
                const float * sf = (const float *)(src + (u64)(i0 * 32u) * 4u + (u64)i1 * s_nb1 + (u64)i2 * s_nb2 + (u64)i3 * s_nb3);
                u8 * dp = dst + (u64)i0 * d_nb0 + (u64)i1 * d_nb1 + (u64)i2 * d_nb2 + (u64)i3 * d_nb3;
                f32x4 vv = *(const f32x4_u *)(sf + sub * 4u);
                float amax = __builtin_fmaxf(__builtin_fmaxf(fabsf(vv[0]), fabsf(vv[1])), __builtin_fmaxf(fabsf(vv[2]), fabsf(vv[3])));
                union { float f; u32 u; } a_, b_;
                a_.f = amax; b_.u = (u32)__builtin_amdgcn_ds_bpermute((int)((lane ^ 4u) * 4u), (int)a_.u); if (b_.f > amax) amax = b_.f;
                a_.f = amax; b_.u = (u32)__builtin_amdgcn_ds_bpermute((int)((lane ^ 2u) * 4u), (int)a_.u); if (b_.f > amax) amax = b_.f;
                a_.f = amax; b_.u = (u32)__builtin_amdgcn_ds_bpermute((int)((lane ^ 1u) * 4u), (int)a_.u); if (b_.f > amax) amax = b_.f;
                float d = amax / 127.0f, id = d ? (1.0f / d) : 0.0f;
                if (sub == 0u) q_st16_(dp, d);
                int q0 = (int)__builtin_rintf(vv[0]*id); if (q0>127) q0=127; if (q0<-127) q0=-127;
                int q1 = (int)__builtin_rintf(vv[1]*id); if (q1>127) q1=127; if (q1<-127) q1=-127;
                int q2 = (int)__builtin_rintf(vv[2]*id); if (q2>127) q2=127; if (q2<-127) q2=-127;
                int q3 = (int)__builtin_rintf(vv[3]*id); if (q3>127) q3=127; if (q3<-127) q3=-127;
                *(u32_u *)(dp + 2u + sub * 4u) = (u32)(u8)(i8)q0 | ((u32)(u8)(i8)q1 << 8) | ((u32)(u8)(i8)q2 << 16) | ((u32)(u8)(i8)q3 << 24);
            }
        }
        return;
    }

    if (qmode == 1u) {
        const u32 sub = lane & 7u, b_in_w = lane >> 3, jb_w0 = WG_X() * 32u + wid * 8u;
        if (jb_w0 >= total_blocks) return;
        const bool contig = (s_nb1 == (u64)d_ne0 * 128u && d_nb0 == 18u && d_nb1 == (u64)d_ne0 * 18u &&
                             (d_ne2 == 1u || (s_nb2 == (u64)d_ne1 * s_nb1 && d_nb2 == (u64)d_ne1 * d_nb1)) &&
                             (d_ne3 == 1u || (s_nb3 == (u64)d_ne2 * s_nb2 && d_nb3 == (u64)d_ne2 * d_nb2)));
        #define Q4_MAX4_(VV, OUT_MV) do { \
            float mv_ = (VV)[0], am_ = fabsf(mv_); \
            float a1_ = fabsf((VV)[1]); if (a1_ > am_) { am_ = a1_; mv_ = (VV)[1]; } \
            float a2_ = fabsf((VV)[2]); if (a2_ > am_) { am_ = a2_; mv_ = (VV)[2]; } \
            float a3_ = fabsf((VV)[3]); if (a3_ > am_) { am_ = a3_; mv_ = (VV)[3]; } \
            union { float f; u32 u; } av_, bv_, aa_, ba_; \
            av_.f = mv_; aa_.f = am_; u32 ai_ = sub; \
            for (u32 m_ = 4u; m_ >= 1u; m_ >>= 1) { \
                int pa_ = (int)((lane ^ m_) * 4u); \
                bv_.u = (u32)__builtin_amdgcn_ds_bpermute(pa_, (int)av_.u); \
                ba_.u = (u32)__builtin_amdgcn_ds_bpermute(pa_, (int)aa_.u); \
                u32 bi_ = (u32)__builtin_amdgcn_ds_bpermute(pa_, (int)ai_); \
                if (ba_.f > aa_.f || (ba_.f == aa_.f && bi_ < ai_)) { av_.u = bv_.u; aa_.u = ba_.u; ai_ = bi_; } \
            } \
            (OUT_MV) = av_.f; \
        } while (0)
        if (contig && jb_w0 + 8u <= total_blocks) {
            const f32x4_u * s4 = (const f32x4_u *)(src + (u64)jb_w0 * 128u);
            f32x4 v0 = s4[lane], v1 = s4[32u + lane];
            __attribute__((address_space(3))) u8 * lw = lds_u.out + wid * 144u;
            #define Q4_DO_4_(VV, ITER) do { \
                float maxv; Q4_MAX4_(VV, maxv); \
                float d = maxv / -8.0f, id = d ? (1.0f / d) : 0.0f; \
                int q0 = (int)floorf((VV)[0]*id+8.5f); if (q0<0) q0=0; else if (q0>15) q0=15; \
                int q1 = (int)floorf((VV)[1]*id+8.5f); if (q1<0) q1=0; else if (q1>15) q1=15; \
                int q2 = (int)floorf((VV)[2]*id+8.5f); if (q2<0) q2=0; else if (q2>15) q2=15; \
                int q3 = (int)floorf((VV)[3]*id+8.5f); if (q3<0) q3=0; else if (q3>15) q3=15; \
                u32 qlo = (u32)q0 | ((u32)q1 << 8) | ((u32)q2 << 16) | ((u32)q3 << 24); \
                u32 qhi = (u32)__builtin_amdgcn_ds_bpermute((int)((lane | 4u) * 4u), (int)qlo); \
                u32 boff = ((ITER) * 4u + b_in_w) * 18u; \
                if (sub == 0u) *(__attribute__((address_space(3))) u16 *)(lw + boff) = f32_to_fp16(d); \
                if (sub < 4u) { u32 pk = qlo | (qhi << 4); \
                    *(__attribute__((address_space(3))) u16 *)(lw + boff + 2u + sub * 4u) = (u16)(pk & 0xffffu); \
                    *(__attribute__((address_space(3))) u16 *)(lw + boff + 4u + sub * 4u) = (u16)(pk >> 16); } \
            } while (0)
            Q4_DO_4_(v0, 0u); Q4_DO_4_(v1, 1u);
            #undef Q4_DO_4_
            __builtin_amdgcn_wave_barrier();
            __asm__ volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
            const __attribute__((address_space(3))) u32 * lu = (const __attribute__((address_space(3))) u32 *)lw;
            u8 * dw = dst + (u64)jb_w0 * 18u;
            *(u32_u *)(dw + lane * 4u) = lu[lane];
            if (lane < 4u) *(u32_u *)(dw + 128u + lane * 4u) = lu[32u + lane];
            #undef Q4_MAX4_
            return;
        }
        #define Q4_MAX4_(VV, OUT_MV) do { \
            float mv_ = (VV)[0], am_ = fabsf(mv_); \
            float a1_ = fabsf((VV)[1]); if (a1_ > am_) { am_ = a1_; mv_ = (VV)[1]; } \
            float a2_ = fabsf((VV)[2]); if (a2_ > am_) { am_ = a2_; mv_ = (VV)[2]; } \
            float a3_ = fabsf((VV)[3]); if (a3_ > am_) { am_ = a3_; mv_ = (VV)[3]; } \
            union { float f; u32 u; } av_, bv_, aa_, ba_; \
            av_.f = mv_; aa_.f = am_; u32 ai_ = sub; \
            for (u32 m_ = 4u; m_ >= 1u; m_ >>= 1) { \
                int pa_ = (int)((lane ^ m_) * 4u); \
                bv_.u = (u32)__builtin_amdgcn_ds_bpermute(pa_, (int)av_.u); \
                ba_.u = (u32)__builtin_amdgcn_ds_bpermute(pa_, (int)aa_.u); \
                u32 bi_ = (u32)__builtin_amdgcn_ds_bpermute(pa_, (int)ai_); \
                if (ba_.f > aa_.f || (ba_.f == aa_.f && bi_ < ai_)) { av_.u = bv_.u; aa_.u = ba_.u; ai_ = bi_; } \
            } \
            (OUT_MV) = av_.f; \
        } while (0)
        for (u32 it = 0u; it < 2u; ++it) {
            u32 jb = jb_w0 + it * 4u + b_in_w;
            if (jb < total_blocks) {
                u32 t = jb, i0 = t % d_ne0; t /= d_ne0; u32 i1 = t % d_ne1; t /= d_ne1; u32 i2 = t % d_ne2, i3 = t / d_ne2;
                const float * sf = (const float *)(src + (u64)(i0 * 32u) * 4u + (u64)i1 * s_nb1 + (u64)i2 * s_nb2 + (u64)i3 * s_nb3);
                u8 * dp = dst + (u64)i0 * d_nb0 + (u64)i1 * d_nb1 + (u64)i2 * d_nb2 + (u64)i3 * d_nb3;
                f32x4 vv = *(const f32x4_u *)(sf + sub * 4u);
                float maxv; Q4_MAX4_(vv, maxv);
                float d = maxv / -8.0f, id = d ? (1.0f / d) : 0.0f;
                if (sub == 0u) q_st16_(dp, d);
                int q0 = (int)floorf(vv[0]*id+8.5f); if (q0<0) q0=0; else if (q0>15) q0=15;
                int q1 = (int)floorf(vv[1]*id+8.5f); if (q1<0) q1=0; else if (q1>15) q1=15;
                int q2 = (int)floorf(vv[2]*id+8.5f); if (q2<0) q2=0; else if (q2>15) q2=15;
                int q3 = (int)floorf(vv[3]*id+8.5f); if (q3<0) q3=0; else if (q3>15) q3=15;
                u32 qlo = (u32)q0 | ((u32)q1 << 8) | ((u32)q2 << 16) | ((u32)q3 << 24);
                u32 qhi = (u32)__builtin_amdgcn_ds_bpermute((int)((lane | 4u) * 4u), (int)qlo);
                if (sub < 4u) *(u32_u *)(dp + 2u + sub * 4u) = qlo | (qhi << 4);
            }
        }
        #undef Q4_MAX4_
        return;
    }

    if (qmode == 2u || qmode == 3u) {
        // q4_k (qmode==2) and q5_k (qmode==3), absorbed from fa.py
        const bool is_q5 = (qmode == 3u);
        const float nmax_f = is_q5 ? 31.0f : 15.0f;
        const int   nmax_i = is_q5 ? 31 : 15;
        const float rmin_f = is_q5 ? -0.5f : -1.0f;
        const int   nstep  = is_q5 ? 15 : 20;
        const u32 jb_w0 = (WG_X() * 4u + wid) * 4u;
        if (jb_w0 >= total_blocks) return;
        __attribute__((address_space(3))) float * lds_w = lds_u.x + wid * 256u;
        const u32 sb = lane >> 3, j = lane & 7u, jb_my = jb_w0 + sb;
        const bool valid = (jb_my < total_blocks);
        float xv[32];
        #pragma unroll
        for (u32 sbi = 0u; sbi < 4u; ++sbi) {
            u32 jb_ = jb_w0 + sbi;
            if (jb_ < total_blocks) {
                u32 t = jb_, i0 = t % d_ne0; t /= d_ne0; u32 i1 = t % d_ne1; t /= d_ne1; u32 i2 = t % d_ne2, i3 = t / d_ne2;
                const float * sf_ = (const float *)(src + (u64)(i0 * 256u) * 4u + (u64)i1 * s_nb1 + (u64)i2 * s_nb2 + (u64)i3 * s_nb3);
                *(__attribute__((address_space(3))) f32x4 *)(lds_w + lane * 4u) = *(const f32x4_u *)(sf_ + lane * 4u);
                *(__attribute__((address_space(3))) f32x4 *)(lds_w + 128u + lane * 4u) = *(const f32x4_u *)(sf_ + 128u + lane * 4u);
            }
            __builtin_amdgcn_wave_barrier();
            __asm__ volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
            if (sb == sbi && valid) {
                const __attribute__((address_space(3))) f32x4 * lp = (const __attribute__((address_space(3))) f32x4 *)(lds_w + j * 32u);
                #pragma unroll
                for (u32 q = 0u; q < 8u; ++q) { f32x4 v = lp[q]; xv[q*4u]=v[0]; xv[q*4u+1u]=v[1]; xv[q*4u+2u]=v[2]; xv[q*4u+3u]=v[3]; }
            }
            __asm__ volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
            __builtin_amdgcn_wave_barrier();
        }
        __attribute__((address_space(1))) u8 * dp_my = (__attribute__((address_space(1))) u8 *)dst;
        if (valid) {
            u32 t = jb_my, i0 = t % d_ne0; t /= d_ne0; u32 i1 = t % d_ne1; t /= d_ne1; u32 i2 = t % d_ne2, i3 = t / d_ne2;
            dp_my = (__attribute__((address_space(1))) u8 *)(dst + (u64)i0 * d_nb0 + (u64)i1 * d_nb1 + (u64)i2 * d_nb2 + (u64)i3 * d_nb3);
        }
        float sc_my = 0.0f, mn_my = 0.0f;
        if (valid) {
            float sum_x2 = 0.0f, mn = xv[0], mx = xv[0];
            #pragma unroll
            for (u32 i = 0u; i < 32u; ++i) { float x = xv[i]; sum_x2 += x*x; mn = __builtin_fminf(mn, x); mx = __builtin_fmaxf(mx, x); }
            float rms = sqrtf(sum_x2 * (1.0f / 32.0f));
            float wv[32], sum_w = 0.0f, sum_x = 0.0f, sum_wx2 = 0.0f;
            #pragma unroll
            for (u32 i = 0u; i < 32u; ++i) { float x = xv[i], w = rms + fabsf(x); wv[i] = w; sum_w += w; sum_x += w*x; sum_wx2 += (w*x)*x; }
            if (mn > 0.0f) mn = 0.0f;
            if (mx != mn) {
                float iscale = nmax_f / (mx - mn), scale = 1.0f / iscale, best_err = 0.0f;
                #pragma unroll
                for (u32 i = 0u; i < 32u; ++i) {
                    float fl = __builtin_fminf(nmax_f, __builtin_fmaxf(0.0f, __builtin_rintf(iscale * (xv[i] - mn))));
                    float diff = scale * fl + mn - xv[i];
                    best_err += (wv[i] * diff) * diff;
                }
                sc_my = scale; float best_mn = mn;
                const float eps_err = 5.0e-3f * sum_wx2;
                float prev_sl = -1.0f, prev_sl2 = -1.0f, prev_sxl = -1.0f;
                for (int is = 0; is <= nstep; ++is) {
                    float isc = (rmin_f + 0.1f * (float)is + nmax_f) / (mx - best_mn);
                    float sum_l = 0.0f, sum_l2 = 0.0f, sum_xl = 0.0f;
                    #pragma unroll
                    for (u32 i = 0u; i < 32u; ++i) {
                        float fl = __builtin_fminf(nmax_f, __builtin_fmaxf(0.0f, __builtin_rintf(isc * (xv[i] - best_mn))));
                        float wl = wv[i] * fl; sum_l += wl; sum_l2 += wl * fl; sum_xl += wl * xv[i];
                    }
                    if (sum_l == prev_sl && sum_l2 == prev_sl2 && sum_xl == prev_sxl) continue;
                    prev_sl = sum_l; prev_sl2 = sum_l2; prev_sxl = sum_xl;
                    float D = sum_w * sum_l2 - sum_l * sum_l;
                    if (D > 0.0f) {
                        float ts = (sum_w * sum_xl - sum_x * sum_l) / D, tm = (sum_l2 * sum_x - sum_l * sum_xl) / D;
                        if (tm > 0.0f) { tm = 0.0f; ts = sum_xl / sum_l2; }
                        float est_err = sum_wx2 + ts * (ts * sum_l2 + 2.0f * (tm * sum_l - sum_xl)) + tm * (tm * sum_w - 2.0f * sum_x);
                        if (est_err < best_err + eps_err) {
                            float err = 0.0f;
                            #pragma unroll
                            for (u32 i = 0u; i < 32u; ++i) {
                                float fl = __builtin_fminf(nmax_f, __builtin_fmaxf(0.0f, __builtin_rintf(isc * (xv[i] - best_mn))));
                                float df = ts * fl + tm - xv[i]; err += (wv[i] * df) * df;
                            }
                            if (err < best_err) { best_err = err; sc_my = ts; best_mn = tm; }
                        }
                    }
                }
                mn_my = -best_mn;
            }
        }
        float max_sc = sc_my, max_mn = mn_my;
        #pragma unroll
        for (u32 m_ = 4u; m_ >= 1u; m_ >>= 1) {
            int pa_ = (int)((lane ^ m_) * 4u);
            union { float f; u32 u; } a_, b_;
            a_.f = max_sc; b_.u = (u32)__builtin_amdgcn_ds_bpermute(pa_, (int)a_.u); max_sc = __builtin_fmaxf(max_sc, b_.f);
            a_.f = max_mn; b_.u = (u32)__builtin_amdgcn_ds_bpermute(pa_, (int)a_.u); max_mn = __builtin_fmaxf(max_mn, b_.f);
        }
        float inv_sc = max_sc > 0.0f ? (63.0f / max_sc) : 0.0f, inv_mn = max_mn > 0.0f ? (63.0f / max_mn) : 0.0f;
        int ls_i = q_nearest_(inv_sc * sc_my); if (ls_i > 63) ls_i = 63; if (ls_i < 0) ls_i = 0;
        int lm_i = q_nearest_(inv_mn * mn_my); if (lm_i > 63) lm_i = 63; if (lm_i < 0) lm_i = 0;
        u16 h_d = f32_to_fp16(max_sc / 63.0f), h_dm = f32_to_fp16(max_mn / 63.0f);
        float d_j = fp16_to_f32(h_d) * (float)ls_i, dm_j = fp16_to_f32(h_dm) * (float)lm_i;
        u32 ls_all[8], lm_all[8];
        #pragma unroll
        for (u32 k_ = 0u; k_ < 8u; ++k_) {
            ls_all[k_] = (u32)__builtin_amdgcn_ds_bpermute((int)((sb * 8u + k_) * 4u), ls_i);
            lm_all[k_] = (u32)__builtin_amdgcn_ds_bpermute((int)((sb * 8u + k_) * 4u), lm_i);
        }
        if (valid && j == 0u) {
            *(__attribute__((address_space(1))) u16_u *)(dp_my) = h_d;
            *(__attribute__((address_space(1))) u16_u *)(dp_my + 2u) = h_dm;
            u32 w4 = 0u, w8 = 0u, w12 = 0u;
            #pragma unroll
            for (u32 k_ = 0u; k_ < 4u; ++k_) {
                w4  |= (((ls_all[k_] & 63u) | ((ls_all[k_ + 4u] >> 4) << 6)) << (k_ * 8u));
                w8  |= (((lm_all[k_] & 63u) | ((lm_all[k_ + 4u] >> 4) << 6)) << (k_ * 8u));
                w12 |= (((ls_all[k_ + 4u] & 15u) | ((lm_all[k_ + 4u] & 15u) << 4)) << (k_ * 8u));
            }
            *(__attribute__((address_space(1))) u32_u *)(dp_my + 4u) = w4;
            *(__attribute__((address_space(1))) u32_u *)(dp_my + 8u) = w8;
            *(__attribute__((address_space(1))) u32_u *)(dp_my + 12u) = w12;
        }
        u32 qs_w[4] = {0u, 0u, 0u, 0u}, qh_lo = 0u, qh_hi = 0u;
        if (valid) {
            #pragma unroll
            for (u32 w_ = 0u; w_ < 4u; ++w_) {
                u32 pw = 0u;
                #pragma unroll
                for (u32 b_ = 0u; b_ < 4u; ++b_) {
                    u32 idx = w_ * 4u + b_;
                    int l0 = (d_j == 0.0f) ? 0 : q_max_i_(0, q_min_i_(nmax_i, q_nearest_((xv[idx] + dm_j) / d_j)));
                    int l1 = (d_j == 0.0f) ? 0 : q_max_i_(0, q_min_i_(nmax_i, q_nearest_((xv[idx + 16u] + dm_j) / d_j)));
                    pw |= (((u32)(l0 & 15) | ((u32)(l1 & 15) << 4)) << (b_ * 8u));
                    if (is_q5) { if (l0 & 16) qh_lo |= (1u << idx); if (l1 & 16) qh_hi |= (1u << idx); }
                }
                qs_w[w_] = pw;
            }
        }
        u32 j_pair = lane ^ 1u;
        u32 p0 = (u32)__builtin_amdgcn_ds_bpermute((int)(j_pair * 4u), (int)qs_w[0]);
        u32 p1 = (u32)__builtin_amdgcn_ds_bpermute((int)(j_pair * 4u), (int)qs_w[1]);
        u32 p2 = (u32)__builtin_amdgcn_ds_bpermute((int)(j_pair * 4u), (int)qs_w[2]);
        u32 p3 = (u32)__builtin_amdgcn_ds_bpermute((int)(j_pair * 4u), (int)qs_w[3]);
        if (valid && (j & 1u) == 0u) {
            u32 off = (is_q5 ? 48u : 16u) + (j >> 1) * 32u;
            *(__attribute__((address_space(1))) u32_u *)(dp_my + off +  0u) = (qs_w[0] & 0x0f0f0f0fu) | ((p0 & 0x0f0f0f0fu) << 4);
            *(__attribute__((address_space(1))) u32_u *)(dp_my + off +  4u) = (qs_w[1] & 0x0f0f0f0fu) | ((p1 & 0x0f0f0f0fu) << 4);
            *(__attribute__((address_space(1))) u32_u *)(dp_my + off +  8u) = (qs_w[2] & 0x0f0f0f0fu) | ((p2 & 0x0f0f0f0fu) << 4);
            *(__attribute__((address_space(1))) u32_u *)(dp_my + off + 12u) = (qs_w[3] & 0x0f0f0f0fu) | ((p3 & 0x0f0f0f0fu) << 4);
            *(__attribute__((address_space(1))) u32_u *)(dp_my + off + 16u) = ((qs_w[0] >> 4) & 0x0f0f0f0fu) | (p0 & 0xf0f0f0f0u);
            *(__attribute__((address_space(1))) u32_u *)(dp_my + off + 20u) = ((qs_w[1] >> 4) & 0x0f0f0f0fu) | (p1 & 0xf0f0f0f0u);
            *(__attribute__((address_space(1))) u32_u *)(dp_my + off + 24u) = ((qs_w[2] >> 4) & 0x0f0f0f0fu) | (p2 & 0xf0f0f0f0u);
            *(__attribute__((address_space(1))) u32_u *)(dp_my + off + 28u) = ((qs_w[3] >> 4) & 0x0f0f0f0fu) | (p3 & 0xf0f0f0f0u);
        }
        if (is_q5) {
            u32 qh_all_lo[8], qh_all_hi[8];
            #pragma unroll
            for (u32 k_ = 0u; k_ < 8u; ++k_) {
                qh_all_lo[k_] = (u32)__builtin_amdgcn_ds_bpermute((int)((sb * 8u + k_) * 4u), (int)qh_lo);
                qh_all_hi[k_] = (u32)__builtin_amdgcn_ds_bpermute((int)((sb * 8u + k_) * 4u), (int)qh_hi);
            }
            if (valid) {
                u32 w = 0u, b0 = j * 4u;
                if (b0 < 16u) {
                    #pragma unroll
                    for (u32 bi = 0u; bi < 4u; ++bi) {
                        u32 bv = 0u;
                        #pragma unroll
                        for (u32 k_ = 0u; k_ < 8u; ++k_) bv |= (((qh_all_lo[k_] >> (b0 + bi)) & 1u) << k_);
                        w |= (bv << (bi * 8u));
                    }
                } else {
                    u32 b1 = b0 - 16u;
                    #pragma unroll
                    for (u32 bi = 0u; bi < 4u; ++bi) {
                        u32 bv = 0u;
                        #pragma unroll
                        for (u32 k_ = 0u; k_ < 8u; ++k_) bv |= (((qh_all_hi[k_] >> (b1 + bi)) & 1u) << k_);
                        w |= (bv << (bi * 8u));
                    }
                }
                *(__attribute__((address_space(1))) u32_u *)(dp_my + 16u + b0) = w;
            }
        }
        return;
    }

    // qmode == 4: q6_k
    const u32 jb_w0 = (WG_X() * 4u + wid) * 2u;
    if (jb_w0 >= total_blocks) return;
    __attribute__((address_space(3))) float * const lds_w = lds_u.x + wid * 320u;
    const u32 sb = lane >> 4, ib = lane & 15u, jb_my = jb_w0 + sb;
    const bool valid = (jb_my < total_blocks);
    const u64 n01 = (u64)d_ne0 * (u64)d_ne1, n012 = n01 * (u64)d_ne2;
    const bool contig =
        (d_nb0 == 210u) &&
        (d_ne1 == 1u || (s_nb1 == (u64)d_ne0 * 1024u && d_nb1 == (u64)d_ne0 * 210u)) &&
        (d_ne2 == 1u || (s_nb2 == n01 * 1024u        && d_nb2 == n01 * 210u)) &&
        (d_ne3 == 1u || (s_nb3 == n012 * 1024u       && d_nb3 == n012 * 210u));
    const bool full_contig = contig && (jb_w0 + 2u <= total_blocks);
    const u32 ib0_ = lane >> 2, o0_ = (lane & 3u) * 4u;
    const u32 lds_st0 = ib0_ * 20u + o0_, lds_st1 = (ib0_ + 8u) * 20u + o0_;
    float xn[16];
    if (full_contig && ((((u64)src) & 3u) == 0u)) {
        __amdgpu_buffer_rsrc_t sr = w12_q_buf_rsrc_(src + (u64)jb_w0 * 1024u, 2048u);
        u32 voff = lane * 16u;
        f32x4 a0 = w12_q_ld_slc_f32x4_(sr, voff), a1 = w12_q_ld_slc_f32x4_(sr, voff + 512u);
        f32x4 b0 = w12_q_ld_slc_f32x4_(sr, voff + 1024u), b1 = w12_q_ld_slc_f32x4_(sr, voff + 1536u);
        *(__attribute__((address_space(3))) f32x4 *)(lds_w + lds_st0) = a0;
        *(__attribute__((address_space(3))) f32x4 *)(lds_w + lds_st1) = a1;
        __builtin_amdgcn_wave_barrier(); WAVE_LDS_SYNC();
        if (sb == 0u) {
            const __attribute__((address_space(3))) f32x4 * lp = (const __attribute__((address_space(3))) f32x4 *)(lds_w + ib * 20u);
            #pragma unroll
            for (u32 q = 0u; q < 4u; ++q) { f32x4 v = lp[q]; xn[q*4u]=v[0]; xn[q*4u+1u]=v[1]; xn[q*4u+2u]=v[2]; xn[q*4u+3u]=v[3]; }
        }
        WAVE_LDS_SYNC(); __builtin_amdgcn_wave_barrier();
        *(__attribute__((address_space(3))) f32x4 *)(lds_w + lds_st0) = b0;
        *(__attribute__((address_space(3))) f32x4 *)(lds_w + lds_st1) = b1;
        __builtin_amdgcn_wave_barrier(); WAVE_LDS_SYNC();
        if (sb == 1u) {
            const __attribute__((address_space(3))) f32x4 * lp = (const __attribute__((address_space(3))) f32x4 *)(lds_w + ib * 20u);
            #pragma unroll
            for (u32 q = 0u; q < 4u; ++q) { f32x4 v = lp[q]; xn[q*4u]=v[0]; xn[q*4u+1u]=v[1]; xn[q*4u+2u]=v[2]; xn[q*4u+3u]=v[3]; }
        }
        WAVE_LDS_SYNC(); __builtin_amdgcn_wave_barrier();
    } else {
        #pragma unroll
        for (u32 sbi = 0u; sbi < 2u; ++sbi) {
            u32 jb_ = jb_w0 + sbi;
            if (jb_ < total_blocks) {
                const __attribute__((address_space(1))) u8 * sf_b;
                if (contig) sf_b = (const __attribute__((address_space(1))) u8 *)(src + (u64)jb_ * 1024u);
                else {
                    u32 t = jb_, i0 = t % d_ne0; t /= d_ne0; u32 i1 = t % d_ne1; t /= d_ne1; u32 i2 = t % d_ne2, i3 = t / d_ne2;
                    sf_b = (const __attribute__((address_space(1))) u8 *)(src + (u64)(i0 * 256u) * 4u + (u64)i1 * s_nb1 + (u64)i2 * s_nb2 + (u64)i3 * s_nb3);
                }
                *(__attribute__((address_space(3))) f32x4 *)(lds_w + lds_st0) = *(const __attribute__((address_space(1))) f32x4_u *)(sf_b + lane * 16u);
                *(__attribute__((address_space(3))) f32x4 *)(lds_w + lds_st1) = *(const __attribute__((address_space(1))) f32x4_u *)(sf_b + 512u + lane * 16u);
            }
            __builtin_amdgcn_wave_barrier(); WAVE_LDS_SYNC();
            if (sb == sbi && valid) {
                const __attribute__((address_space(3))) f32x4 * lp = (const __attribute__((address_space(3))) f32x4 *)(lds_w + ib * 20u);
                #pragma unroll
                for (u32 q = 0u; q < 4u; ++q) { f32x4 v = lp[q]; xn[q*4u]=v[0]; xn[q*4u+1u]=v[1]; xn[q*4u+2u]=v[2]; xn[q*4u+3u]=v[3]; }
            }
            WAVE_LDS_SYNC(); __builtin_amdgcn_wave_barrier();
        }
    }
    float sc_best = 0.0f, maxv = 0.0f;
    if (valid) {
        float amax = 0.0f;
        #pragma unroll
        for (u32 i = 0u; i < 16u; ++i) { float ax = fabsf(xn[i]); if (ax > amax) { amax = ax; maxv = xn[i]; } }
        if (amax >= 1.0e-15f) {
            float inv_maxv = 1.0f / maxv, wv[16], wxv[16], sumlx = 0.0f, suml2 = 0.0f, isc0 = -32.0f * inv_maxv;
            #pragma unroll
            for (u32 i = 0u; i < 16u; ++i) {
                float x = xn[i], w = x * x, wx = w * x; wv[i] = w; wxv[i] = wx;
                float fl = w12_q_fmed3_(-32.0f, __builtin_rintf(isc0 * x), 31.0f);
                sumlx += wx * fl; suml2 += (w * fl) * fl;
            }
            sc_best = (suml2 != 0.0f) ? (sumlx / suml2) : 0.0f;
            float best = sc_best * sumlx;
            #pragma clang loop unroll(disable)
            for (int k = 0; k < 18; ++k) {
                int is_v = (k < 9) ? (k - 9) : (k - 8);
                float isc = (-32.0f - 0.1f * (float)is_v) * inv_maxv, slx = 0.0f, sl2 = 0.0f;
                #pragma unroll
                for (u32 i = 0u; i < 16u; ++i) {
                    float fl = w12_q_fmed3_(-32.0f, __builtin_rintf(isc * xn[i]), 31.0f);
                    slx += wxv[i] * fl; sl2 += (wv[i] * fl) * fl;
                }
                if (sl2 > 0.0f && slx * slx > best * sl2) { sc_best = slx / sl2; best = sc_best * slx; }
            }
        }
    }
    float gmax = sc_best; u32 gib = ib;
    {
        float b1 = dpp_quad_xor1_(gmax); u32 i1 = dpp_quad_xor1_u32_(gib);
        if (fabsf(b1) > fabsf(gmax) || (fabsf(b1) == fabsf(gmax) && i1 < gib)) { gmax = b1; gib = i1; }
        float b2 = dpp_quad_xor2_(gmax); u32 i2 = dpp_quad_xor2_u32_(gib);
        if (fabsf(b2) > fabsf(gmax) || (fabsf(b2) == fabsf(gmax) && i2 < gib)) { gmax = b2; gib = i2; }
    }
    #pragma unroll
    for (u32 mask = 4u; mask <= 8u; mask <<= 1) {
        int pa = (int)((lane ^ mask) * 4u);
        union { float f; u32 u; } a, b; a.f = gmax;
        b.u = (u32)__builtin_amdgcn_ds_bpermute(pa, (int)a.u);
        u32 oib = (u32)__builtin_amdgcn_ds_bpermute(pa, (int)gib);
        if (fabsf(b.f) > fabsf(gmax) || (fabsf(b.f) == fabsf(gmax) && oib < gib)) { gmax = b.f; gib = oib; }
    }
    u16 h_d = 0u; i32 sq_i = 0; u32 lo_w[4] = {0u,0u,0u,0u}, hi_w[4] = {0u,0u,0u,0u};
    if (valid && fabsf(gmax) >= 1.0e-15f) {
        float iscale = -128.0f / gmax;
        h_d = f32_to_fp16(1.0f / iscale);
        sq_i = q_max_i_(-128, q_min_i_(127, q_nearest_(iscale * sc_best)));
        float d = fp16_to_f32(h_d) * (float)sq_i;
        #pragma unroll
        for (u32 q = 0u; q < 4u; ++q) {
            u32 l0 = (d == 0.0f) ? 32u : (u32)(q_max_i_(-32, q_min_i_(31, q_nearest_(xn[q*4u+0u] / d))) + 32);
            u32 l1 = (d == 0.0f) ? 32u : (u32)(q_max_i_(-32, q_min_i_(31, q_nearest_(xn[q*4u+1u] / d))) + 32);
            u32 l2 = (d == 0.0f) ? 32u : (u32)(q_max_i_(-32, q_min_i_(31, q_nearest_(xn[q*4u+2u] / d))) + 32);
            u32 l3 = (d == 0.0f) ? 32u : (u32)(q_max_i_(-32, q_min_i_(31, q_nearest_(xn[q*4u+3u] / d))) + 32);
            lo_w[q] = (l0 & 15u) | ((l1 & 15u) << 8) | ((l2 & 15u) << 16) | ((l3 & 15u) << 24);
            hi_w[q] = (l0 >> 4)  | ((l1 >> 4)  << 8) | ((l2 >> 4)  << 16) | ((l3 >> 4)  << 24);
        }
    }
    u32 ql_pk[4], qh_pk[4];
    #pragma unroll
    for (u32 q = 0u; q < 4u; ++q) {
        u32 p_lo = (u32)__builtin_amdgcn_ds_bpermute((int)((lane ^ 4u) * 4u), (int)lo_w[q]);
        ql_pk[q] = lo_w[q] | (p_lo << 4);
        u32 h1 = dpp_quad_xor2_u32_(hi_w[q]);
        u32 h2 = (u32)__builtin_amdgcn_ds_bpermute((int)((lane ^ 4u) * 4u), (int)hi_w[q]);
        u32 h3 = (u32)__builtin_amdgcn_ds_bpermute((int)((lane ^ 6u) * 4u), (int)hi_w[q]);
        qh_pk[q] = hi_w[q] | (h1 << 2) | (h2 << 4) | (h3 << 6);
    }
    u32 sq_b0 = (u32)(u8)(i8)sq_i, sq_b1 = dpp_quad_xor1_u32_(sq_b0);
    u16 sq_p2 = (u16)(sq_b0 | (sq_b1 << 8));
    if (full_contig) {
        __attribute__((address_space(3))) u8 * lw = lds_u.out + wid * 420u, * lsb = lw + sb * 210u;
        if ((ib & 4u) == 0u) {
            u32 qoff = (ib >> 3) * 64u + (ib & 3u) * 16u;
            #pragma unroll
            for (u32 q = 0u; q < 4u; ++q) {
                *(__attribute__((address_space(3))) u16 *)(lsb + qoff + q * 4u + 0u) = (u16)(ql_pk[q] & 0xffffu);
                *(__attribute__((address_space(3))) u16 *)(lsb + qoff + q * 4u + 2u) = (u16)(ql_pk[q] >> 16);
            }
        }
        if ((ib & 6u) == 0u) {
            u32 hoff = 128u + (ib >> 3) * 32u + (ib & 1u) * 16u;
            #pragma unroll
            for (u32 q = 0u; q < 4u; ++q) {
                *(__attribute__((address_space(3))) u16 *)(lsb + hoff + q * 4u + 0u) = (u16)(qh_pk[q] & 0xffffu);
                *(__attribute__((address_space(3))) u16 *)(lsb + hoff + q * 4u + 2u) = (u16)(qh_pk[q] >> 16);
            }
        }
        if ((ib & 1u) == 0u) *(__attribute__((address_space(3))) u16 *)(lsb + 192u + ib) = sq_p2;
        if (ib == 0u) *(__attribute__((address_space(3))) u16 *)(lsb + 208u) = h_d;
        __builtin_amdgcn_wave_barrier(); WAVE_LDS_SYNC();
        const __attribute__((address_space(3))) u32 * lu = (const __attribute__((address_space(3))) u32 *)lw;
        __attribute__((address_space(1))) u8 * dw = (__attribute__((address_space(1))) u8 *)(dst + (u64)jb_w0 * 210u);
        *(__attribute__((address_space(1))) u32_u *)(dw +   0u + lane * 4u) = lu[ 0u + lane];
        *(__attribute__((address_space(1))) u32_u *)(dw + 128u + lane * 4u) = lu[32u + lane];
        *(__attribute__((address_space(1))) u32_u *)(dw + 256u + lane * 4u) = lu[64u + lane];
        if (lane < 9u) *(__attribute__((address_space(1))) u32_u *)(dw + 384u + lane * 4u) = lu[96u + lane];
        return;
    }
    if (valid) {
        __attribute__((address_space(1))) u8 * dp_my;
        if (contig) dp_my = (__attribute__((address_space(1))) u8 *)(dst + (u64)jb_my * 210u);
        else {
            u32 t = jb_my, i0 = t % d_ne0; t /= d_ne0; u32 i1 = t % d_ne1; t /= d_ne1; u32 i2 = t % d_ne2, i3 = t / d_ne2;
            dp_my = (__attribute__((address_space(1))) u8 *)(dst + (u64)i0 * d_nb0 + (u64)i1 * d_nb1 + (u64)i2 * d_nb2 + (u64)i3 * d_nb3);
        }
        if ((ib & 4u) == 0u) {
            u32 qoff = (ib >> 3) * 64u + (ib & 3u) * 16u;
            #pragma unroll
            for (u32 q = 0u; q < 4u; ++q) *(__attribute__((address_space(1))) u32_u *)(dp_my + qoff + q * 4u) = ql_pk[q];
        }
        if ((ib & 6u) == 0u) {
            u32 hoff = 128u + (ib >> 3) * 32u + (ib & 1u) * 16u;
            #pragma unroll
            for (u32 q = 0u; q < 4u; ++q) *(__attribute__((address_space(1))) u32_u *)(dp_my + hoff + q * 4u) = qh_pk[q];
        }
        if ((ib & 1u) == 0u) *(__attribute__((address_space(1))) u16_u *)(dp_my + 192u + ib) = sq_p2;
        if (ib == 0u) *(__attribute__((address_space(1))) u16_u *)(dp_my + 208u) = h_d;
    }
""", attrs="amdgpu_flat_work_group_size(128, 128)") + "\n#pragma clang fp contract(fast)\n#pragma clang fp reciprocal(on)\n")
    return out


def _emit_w12_rt_kernel(name, params, body, attrs=""):
    """Emit a kfd_slc kernel with a single top-level hoisted branch (pure _ca_ vs _nt_)
    instead of per-load/store inline branches, keeping static LDS decls before the branch."""
    _rt_ca = (
        ("w12_23_ld_f32x4_rt_", "w12_23_ld_f32x4_ca_"),
        ("w12_23_st_f32x4_rt_", "w12_23_st_f32x4_ca_"),
        ("w12_23_ld_u32x4_rt_", "w12_23_ld_u32x4_ca_"),
        ("w12_23_st_u32x4_rt_", "w12_23_st_u32x4_ca_"),
        ("w12_23_ld_u32x2_rt_", "w12_23_ld_u32x2_ca_"),
        ("w12_23_st_u32x2_rt_", "w12_23_st_u32x2_ca_"),
    )
    _rt_nt = (
        ("w12_23_ld_f32x4_rt_", "w12_23_ld_f32x4_nt_"),
        ("w12_23_st_f32x4_rt_", "w12_23_st_f32x4_nt_"),
        ("w12_23_ld_u32x4_rt_", "w12_23_ld_u32x4_nt_"),
        ("w12_23_st_u32x4_rt_", "w12_23_st_u32x4_nt_"),
        ("w12_23_ld_u32x2_rt_", "w12_23_ld_u32x2_nt_"),
        ("w12_23_st_u32x2_rt_", "w12_23_st_u32x2_nt_"),
    )
    if not any(k in body for k, _ in _rt_ca):
        return emit_kernel(name, params, body, attrs)
    lds_lines, rest_lines = [], []
    in_hdr = True
    for ln in body.splitlines():
        s = ln.strip()
        if in_hdr and (not s or s.startswith("//") or ("address_space(3)" in s and "static" in s)):
            lds_lines.append(ln)
        else:
            in_hdr = False
            rest_lines.append(ln)
    rest = "\n".join(rest_lines)
    ca_body = rest
    nt_body = rest
    for a, b in _rt_ca:
        ca_body = ca_body.replace(a, b)
    for a, b in _rt_nt:
        nt_body = nt_body.replace(a, b)
    hdr = "\n".join(lds_lines)
    merged = f"{hdr}\n    if (__builtin_expect(kfd_slc == 0u, 1)) {{\n{ca_body}\n    }} else {{\n{nt_body}\n    }}\n"
    return emit_kernel(name, params, merged, attrs)


# ---------------------------------------------------------------------------
# Shared w12_23 helpers + Repeat + Hot Flagship Loops:
#   k_repeat_generic, k_rms_norm_mul_f32_v4, k_bin_f32_v4x4,
#   k_act_strided_mul_f32_v4, k_rms_norm_mul_rope_f32
# ---------------------------------------------------------------------------

def emit_w12_23_layout_transpose_repeat_norms_kernels():
    out = []

    # Shared w12_23 helper chunk (referenced by norm_rope shard as well!)
    out.append(r"""
typedef const __attribute__((address_space(1))) u8 * w12_23_cptr_t;
typedef __attribute__((address_space(1))) u8 * w12_23_ptr_t;

static inline u32 w12_23_divmod_u32_(u32 x, u32 d, u32 mul, u32 sh, u32 * rem_out) {
    if (d <= 1u) { *rem_out = 0u; return x; }
    u32 t = (u32)(((u64)x * (u64)mul) >> 32);
    u32 q = (t + ((x - t) >> 1)) >> sh;
    *rem_out = x - q * d;
    return q;
}
static inline u32 w12_23_mod_u32_(u32 x, u32 d, u32 mul, u32 sh) {
    if (d <= 1u) return 0u;
    u32 t = (u32)(((u64)x * (u64)mul) >> 32);
    u32 q = (t + ((x - t) >> 1)) >> sh;
    return x - q * d;
}
static inline f32x4 w12_23_ld_f32x4_ca_(const __attribute__((address_space(1))) f32x4 * p) { return *p; }
static inline f32x4 w12_23_ld_f32x4_nt_(const __attribute__((address_space(1))) f32x4 * p) { return *p; }
static inline void  w12_23_st_f32x4_ca_(f32x4 v, __attribute__((address_space(1))) f32x4 * p) { *p = v; }
static inline void  w12_23_st_f32x4_nt_(f32x4 v, __attribute__((address_space(1))) f32x4 * p) { __asm__ volatile("global_store_b128 %0, %1, off slc" :: "v"(p), "v"(v) : "memory"); }
static inline u32x4 w12_23_ld_u32x4_ca_(const __attribute__((address_space(1))) u32x4 * p) { return *p; }
static inline u32x4 w12_23_ld_u32x4_nt_(const __attribute__((address_space(1))) u32x4 * p) { return *p; }
static inline void  w12_23_st_u32x4_ca_(u32x4 v, __attribute__((address_space(1))) u32x4 * p) { *p = v; }
static inline void  w12_23_st_u32x4_nt_(u32x4 v, __attribute__((address_space(1))) u32x4 * p) { __asm__ volatile("global_store_b128 %0, %1, off slc" :: "v"(p), "v"(v) : "memory"); }
static inline u32x2 w12_23_ld_u32x2_ca_(const __attribute__((address_space(1))) u32x2 * p) { return *p; }
static inline u32x2 w12_23_ld_u32x2_nt_(const __attribute__((address_space(1))) u32x2 * p) { return *p; }
static inline void  w12_23_st_u32x2_ca_(u32x2 v, __attribute__((address_space(1))) u32x2 * p) { *p = v; }
static inline void  w12_23_st_u32x2_nt_(u32x2 v, __attribute__((address_space(1))) u32x2 * p) { __asm__ volatile("global_store_b64 %0, %1, off slc" :: "v"(p), "v"(v) : "memory"); }
static inline void  w12_23_st_f32x4_rt_fn_(u32 slc, f32x4 v, __attribute__((address_space(1))) f32x4 * p) { if (slc) w12_23_st_f32x4_nt_(v, p); else w12_23_st_f32x4_ca_(v, p); }
static inline void  w12_23_st_u32x4_rt_fn_(u32 slc, u32x4 v, __attribute__((address_space(1))) u32x4 * p) { if (slc) w12_23_st_u32x4_nt_(v, p); else w12_23_st_u32x4_ca_(v, p); }
static inline void  w12_23_st_u32x2_rt_fn_(u32 slc, u32x2 v, __attribute__((address_space(1))) u32x2 * p) { if (slc) w12_23_st_u32x2_nt_(v, p); else w12_23_st_u32x2_ca_(v, p); }
#define w12_23_ld_f32x4_rt_(p)    (kfd_slc ? w12_23_ld_f32x4_nt_(p) : w12_23_ld_f32x4_ca_(p))
#define w12_23_st_f32x4_rt_(...)  w12_23_st_f32x4_rt_fn_(kfd_slc, __VA_ARGS__)
#define w12_23_ld_u32x4_rt_(p)    (kfd_slc ? w12_23_ld_u32x4_nt_(p) : w12_23_ld_u32x4_ca_(p))
#define w12_23_st_u32x4_rt_(...)  w12_23_st_u32x4_rt_fn_(kfd_slc, __VA_ARGS__)
#define w12_23_ld_u32x2_rt_(p)    (kfd_slc ? w12_23_ld_u32x2_nt_(p) : w12_23_ld_u32x2_ca_(p))
#define w12_23_st_u32x2_rt_(...)  w12_23_st_u32x2_rt_fn_(kfd_slc, __VA_ARGS__)

/* Zero-ds_bpermute 32-lane warp reductions via DPP + v_permlanex16_b32 (gfx1151) */
static inline __attribute__((always_inline)) float w12_23_warp_sum_dpp_(float v) {
    float t;
    __asm__("v_add_f32_dpp %0, %1, %1 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf" : "=v"(t) : "v"(v));
    __asm__("v_add_f32_dpp %0, %1, %1 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf" : "=v"(v) : "v"(t));
    __asm__("v_add_f32_dpp %0, %1, %1 row_half_mirror row_mask:0xf bank_mask:0xf" : "=v"(t) : "v"(v));
    __asm__("v_add_f32_dpp %0, %1, %1 row_mirror row_mask:0xf bank_mask:0xf" : "=v"(v) : "v"(t));
    __asm__("v_permlanex16_b32 %0, %1, 0, 0" : "=v"(t) : "v"(v));
    return v + t;
}
static inline __attribute__((always_inline)) float w12_23_warp_max_dpp_(float v) {
    float t;
    __asm__("v_max_f32_dpp %0, %1, %1 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf" : "=v"(t) : "v"(v));
    __asm__("v_max_f32_dpp %0, %1, %1 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf" : "=v"(v) : "v"(t));
    __asm__("v_max_f32_dpp %0, %1, %1 row_half_mirror row_mask:0xf bank_mask:0xf" : "=v"(t) : "v"(v));
    __asm__("v_max_f32_dpp %0, %1, %1 row_mirror row_mask:0xf bank_mask:0xf" : "=v"(v) : "v"(t));
    __asm__("v_permlanex16_b32 %0, %1, 0, 0" : "=v"(t) : "v"(v));
    return fmax_hw_(v, t);
}
static inline __attribute__((always_inline)) float w12_23_lds8_sum_(__attribute__((address_space(3))) const float * lds) {
    const f32x4 a = *(__attribute__((address_space(3))) const f32x4 *)(lds);
    const f32x4 b = *(__attribute__((address_space(3))) const f32x4 *)(lds + 4u);
    return ((a[0] + a[1]) + (a[2] + a[3])) + ((b[0] + b[1]) + (b[2] + b[3]));
}

static inline float w12_23_shfl_f32_(float v, u32 src_lane) {
    union { float f; u32 u; } a, b;
    a.f = v;
    b.u = (u32)__builtin_amdgcn_ds_bpermute((int)(src_lane * 4u), (int)a.u);
    return b.f;
}
static inline f32x4 w12_23_shfl_f32x4_(f32x4 v, u32 src_lane) {
    return (f32x4){
        w12_23_shfl_f32_(v[0], src_lane), w12_23_shfl_f32_(v[1], src_lane),
        w12_23_shfl_f32_(v[2], src_lane), w12_23_shfl_f32_(v[3], src_lane)};
}
static inline void w12_23_rope_cs_(
    u32 p, bool mrope_used, bool is_imrope,
    float pos_t, float pos_h, float pos_w, float pos_e,
    u32 s0, u32 s1, u32 s2, u32 sec_w, u32 sect_dims,
    u32 m_sect, u32 sh_sect,
    float log2_ts, float freq_scale, float ext_factor, float mscale,
    float corr0, float inv_corr, float sin_sign,
    const __attribute__((address_space(1))) float * freq,
    float * c_out, float * s_out) {
    float pow_p = exp2f_hw_((float)p * log2_ts);
    float base_pos = pos_t;
    if (mrope_used && sect_dims > 0u) {
        u32 sector = (p < sect_dims) ? p : w12_23_mod_u32_(p, sect_dims, m_sect, sh_sect);
        if (is_imrope) {
            u32 q3 = (u32)(((u64)sector * 0xaaaaaaabull) >> 33);
            u32 r3 = sector - q3 * 3u;
            if (r3 == 1u && sector < 3u * s1) base_pos = pos_h;
            else if (r3 == 2u && sector < 3u * s2) base_pos = pos_w;
            else if (r3 == 0u && sector < 3u * s0) base_pos = pos_t;
            else base_pos = pos_e;
        } else {
            if (sector >= s0 && sector < sec_w) base_pos = pos_h;
            else if (sector >= sec_w && sector < sec_w + s2) base_pos = pos_w;
            else if (sector >= sec_w + s2) base_pos = pos_e;
            else base_pos = pos_t;
        }
    }
    float theta_raw = base_pos * pow_p;
    if (freq != (const __attribute__((address_space(1))) float *)0) theta_raw /= freq[p];
    float theta = freq_scale * theta_raw;
    if (ext_factor != 0.0f) {
        float y = ((float)p - corr0) * inv_corr;
        float ramp = 1.0f - fminf_(1.0f, fmaxf_(0.0f, y));
        float mix = ramp * ext_factor;
        theta = theta * (1.0f - mix) + theta_raw * mix;
    }
    *c_out = cosf(theta) * mscale;
    *s_out = sinf(theta) * mscale * sin_sign;
}
static inline void w12_23_store_f16x4_(__attribute__((address_space(1))) u16 * kdp, u32 idx4, f32x4 y, bool al8) {
    if (al8) {
        u32x2 pk = {pack_f16x2_(y[0], y[1]), pack_f16x2_(y[2], y[3])};
        ((__attribute__((address_space(1))) u32x2 *)kdp)[idx4] = pk;
    } else {
        u32 b = idx4 * 4u;
        kdp[b + 0u] = f32_to_fp16(y[0]); kdp[b + 1u] = f32_to_fp16(y[1]);
        kdp[b + 2u] = f32_to_fp16(y[2]); kdp[b + 3u] = f32_to_fp16(y[3]);
    }
}
""")

    wg256_attr = "amdgpu_flat_work_group_size(256, 256)"

    # 1. k_repeat_generic (7 -> 1):
    # mode: 0=generic, 1=contig0_u32_v4_2d, 2=contig0_u32_v4_1d, 3=contig0_u16_v8_2d, 4=contig0_u16_v8_1d, 5=fast_u32, 6=fast_u16
    # total_flags: for mode 2/4: bits[0..30]=total_v, bit31=d_flat; for mode 5/6: total
    out.append(emit_kernel("k_repeat_generic",
        ["w12_23_cptr_t a", "w12_23_ptr_t dst", "u32 type",
         "u32 ne0", "u32 ne1", "u32 ne2", "u32 ne3",
         "u32 a_ne0", "u32 a_ne1", "u32 a_ne2", "u32 a_ne3",
         "u64 a_nb0", "u64 a_nb1", "u64 a_nb2", "u64 a_nb3",
         "u64 d_nb0", "u64 d_nb1", "u64 d_nb2", "u64 d_nb3",
         "u32 total_flags", "u32 mode", "u32 kfd_slc"], r"""
    if (mode == 1u || mode == 3u) {
        const u32 shift_v = (mode == 1u) ? 2u : 3u;
        const u32 row = WG_Y();
        u32 i1 = row % ne1, rt = row / ne1, i2 = rt % ne2, i3 = rt / ne2;
        if (i3 >= ne3) return;
        const u32 j1 = (a_ne1 == 1u) ? 0u : ((a_ne1 == ne1) ? i1 : (i1 % a_ne1));
        const u32 j2 = (a_ne2 == 1u) ? 0u : ((a_ne2 == ne2) ? i2 : (i2 % a_ne2));
        const u32 j3 = (a_ne3 == 1u) ? 0u : ((a_ne3 == ne3) ? i3 : (i3 % a_ne3));
        w12_23_cptr_t sp = a + (u64)j1 * a_nb1 + (u64)j2 * a_nb2 + (u64)j3 * a_nb3;
        __attribute__((address_space(1))) u32x4 * dp4 = (__attribute__((address_space(1))) u32x4 *)(dst + (u64)i1 * d_nb1 + (u64)i2 * d_nb2 + (u64)i3 * d_nb3);
        const u32 nv = ne0 >> shift_v, wg_base = WG_X() * 1024u, tid = LID_X();
        if (a_ne0 == 1u) {
            u32 sw_ = (mode == 1u) ? *(const __attribute__((address_space(1))) u32 *)sp
                                   : ((u32)(*(const __attribute__((address_space(1))) u16 *)sp) | ((u32)(*(const __attribute__((address_space(1))) u16 *)sp) << 16));
            u32x4 sv = {sw_, sw_, sw_, sw_};
            #pragma unroll
            for (u32 k = 0u; k < 4u; ++k) { const u32 c = wg_base + k * 256u + tid; if (c < nv) w12_23_st_u32x4_rt_(sv, dp4 + c); }
            return;
        }
        const __attribute__((address_space(1))) u32x4 * sp4 = (const __attribute__((address_space(1))) u32x4 *)sp;
        const u32 av = a_ne0 >> shift_v;
        if (av == 0u) return;
        #pragma unroll
        for (u32 k = 0u; k < 4u; ++k) {
            const u32 c = wg_base + k * 256u + tid;
            if (c < nv) w12_23_st_u32x4_rt_(sp4[(a_ne0 == ne0) ? c : (c % av)], dp4 + c);
        }
        return;
    }
    if (mode == 2u || mode == 4u) {
        const u32 shift_v = (mode == 2u) ? 2u : 3u;
        const u32 nv = ne0 >> shift_v, av = a_ne0 >> shift_v;
        const u32 total_v = total_flags & 0x7fffffffu;
        const bool d_flat = (total_flags >> 31) != 0u;
        const u32 wg_base = WG_X() * 1024u, tid = LID_X();
        #pragma unroll
        for (u32 k = 0u; k < 4u; ++k) {
            const u32 gid = wg_base + k * 256u + tid;
            if (gid >= total_v) return;
            u32 c0 = gid % nv, row = gid / nv, i1 = row % ne1, rt = row / ne1, i2 = rt % ne2, i3 = rt / ne2;
            const u32 j1 = (a_ne1 == 1u) ? 0u : ((a_ne1 == ne1) ? i1 : (i1 % a_ne1));
            const u32 j2 = (a_ne2 == 1u) ? 0u : ((a_ne2 == ne2) ? i2 : (i2 % a_ne2));
            const u32 j3 = (a_ne3 == 1u) ? 0u : ((a_ne3 == ne3) ? i3 : (i3 % a_ne3));
            w12_23_cptr_t sp = a + (u64)j1 * a_nb1 + (u64)j2 * a_nb2 + (u64)j3 * a_nb3;
            u32x4 val;
            if (a_ne0 == 1u) {
                u32 sw_ = (mode == 2u) ? *(const __attribute__((address_space(1))) u32 *)sp
                                       : ((u32)(*(const __attribute__((address_space(1))) u16 *)sp) | ((u32)(*(const __attribute__((address_space(1))) u16 *)sp) << 16));
                val = (u32x4){sw_, sw_, sw_, sw_};
            } else {
                if (av == 0u) return;
                val = ((const __attribute__((address_space(1))) u32x4 *)sp)[(a_ne0 == ne0) ? c0 : (c0 % av)];
            }
            __attribute__((address_space(1))) u32x4 * dp = d_flat
                ? (((__attribute__((address_space(1))) u32x4 *)dst) + gid)
                : (((__attribute__((address_space(1))) u32x4 *)(dst + (u64)i1 * d_nb1 + (u64)i2 * d_nb2 + (u64)i3 * d_nb3)) + c0);
            w12_23_st_u32x4_rt_(val, dp);
        }
        return;
    }
    if (mode == 5u || mode == 6u) {
        const u32 wg_base = WG_X() * 1024u, tid = LID_X();
        #pragma unroll
        for (u32 k = 0u; k < 4u; ++k) {
            const u32 gid = wg_base + k * 256u + tid;
            if (gid >= total_flags) return;
            u32 i0 = gid % ne0, t1 = gid / ne0, i1 = t1 % ne1, t2 = t1 / ne1, i2 = t2 % ne2, i3 = t2 / ne2;
            u32 j0 = (a_ne0==1u)?0u:((a_ne0==ne0)?i0:(i0%a_ne0));
            u32 j1 = (a_ne1==1u)?0u:((a_ne1==ne1)?i1:(i1%a_ne1));
            u32 j2 = (a_ne2==1u)?0u:((a_ne2==ne2)?i2:(i2%a_ne2));
            u32 j3 = (a_ne3==1u)?0u:((a_ne3==ne3)?i3:(i3%a_ne3));
            u64 soff = (u64)j0*a_nb0 + (u64)j1*a_nb1 + (u64)j2*a_nb2 + (u64)j3*a_nb3;
            u64 doff = (u64)i0*d_nb0 + (u64)i1*d_nb1 + (u64)i2*d_nb2 + (u64)i3*d_nb3;
            if (mode == 5u) *(__attribute__((address_space(1))) u32 *)(dst + doff) = *(const __attribute__((address_space(1))) u32 *)(a + soff);
            else            *(__attribute__((address_space(1))) u16 *)(dst + doff) = *(const __attribute__((address_space(1))) u16 *)(a + soff);
        }
        return;
    }
    u64 i = (u64)WG_X() * 256u + LID_X();
    u64 total = (u64)ne0 * ne1 * ne2 * ne3;
    if (i >= total) return;
    u64 t = i;
    u32 i0 = (u32)(t % ne0); t /= ne0; u32 i1 = (u32)(t % ne1); t /= ne1; u32 i2 = (u32)(t % ne2), i3 = (u32)(t / ne2);
    u64 soff = (u64)(i0%a_ne0)*a_nb0 + (u64)(i1%a_ne1)*a_nb1 + (u64)(i2%a_ne2)*a_nb2 + (u64)(i3%a_ne3)*a_nb3;
    u64 doff = (u64)i0*d_nb0 + (u64)i1*d_nb1 + (u64)i2*d_nb2 + (u64)i3*d_nb3;
    if (type == 3u) { *(i32 *)(dst + doff) = *(const i32 *)(a + soff); return; }
    if (type == 5u) { *(i16 *)(dst + doff) = *(const i16 *)(a + soff); return; }
    store_float_type((u8 *)dst, doff, type, load_float_type((const u8 *)a, soff, type));
""", attrs=wg256_attr))

    # 2. FLAGSHIP HOT LOOP: k_rms_norm_mul_f32_v4 (10 -> 1 via uniform SGPR mode)
    # mode:
    #   0: rms_norm_mul_f32_v4_256 (1 row/WG)
    #   1: rms_norm_mul_f32_v4_32  (8 rows/WG, 1 warp/row; replaces norm_rope.py's k_rms_norm_mul_f32_v4_32)
    #   2: rms_norm_mul_add_f32_v4_256 (aux=res nullable, scale_mult)
    #   3: rms_norm_mul_add_f32_v4_32  (aux=res nullable, scale_mult)
    #   4: add_rms_norm_mul_f32_v4_256 (aux=b, aux_dst=h_dst nullable)
    #   5: add_rms_norm_mul_f32_v4_32  (aux=b, aux_dst=h_dst nullable)
    #   6: rms_norm_mul_gate_f32_v4_r4 (aux=z, flags=umode)
    #   7: rms_norm_mul_gate_f32_v4_32 (aux=z, flags=umode)
    #   8: rms_norm_scale_f32_v4_r4    (scale_mult=sc, bias=bias)
    #   9: rms_norm_scale_f32_v4_32    (scale_mult=sc, bias=bias)
    rnm_u_params = [
        "w12_23_cptr_t src", "w12_23_cptr_t w", "w12_23_cptr_t aux",
        "w12_23_ptr_t aux_dst", "w12_23_ptr_t dst",
        "u32 ne0", "u32 ne1", "u32 ne2", "u32 ne3",
        "u64 nb1", "u64 nb2", "u64 nb3",
        "u64 w_nb1", "u64 w_nb2", "u64 w_nb3",
        "u64 a_nb1", "u64 a_nb2", "u64 a_nb3",
        "u64 h_nb1", "u64 h_nb2", "u64 h_nb3",
        "u64 d_nb1", "u64 d_nb2", "u64 d_nb3",
        "float eps", "float inv_ne0", "float scale_mult", "float bias",
        "u32 m_ne1", "u32 sh_ne1", "u32 m_ne2", "u32 sh_ne2",
        "u32 flags", "u32 mode", "u32 kfd_slc"]
    out.append(emit_kernel("k_rms_norm_mul_f32_v4", rnm_u_params, r"""
    __attribute__((address_space(3), aligned(16))) static float lds_w[8];
    const u32 tid  = LID_X();
    const u32 wid  = tid >> 5;
    const u32 lane = tid & 31u;
    const u32 rows = ne1 * ne2 * ne3;
    const u32 n4   = ne0 >> 2;

    if (mode == 0u || mode == 2u || mode == 4u) {
        // 256-thread 1-row-per-WG hot paths (rms_norm_mul / rms_norm_mul_add / add_rms_norm_mul)
        const u32 row = WG_X();
        if (row >= rows) return;
        u32 i1, i2, i3;
        u32 tmp = w12_23_divmod_u32_(row, ne1, m_ne1, sh_ne1, &i1);
        i3      = w12_23_divmod_u32_(tmp, ne2, m_ne2, sh_ne2, &i2);
        const __attribute__((address_space(1))) f32x4 * sp = (const __attribute__((address_space(1))) f32x4 *)(src + (u64)i1*nb1 + (u64)i2*nb2 + (u64)i3*nb3);
        const __attribute__((address_space(1))) f32x4 * wp = (const __attribute__((address_space(1))) f32x4 *)(w   + (u64)i1*w_nb1 + (u64)i2*w_nb2 + (u64)i3*w_nb3);
        const __attribute__((address_space(1))) f32x4 * ap = aux     ? (const __attribute__((address_space(1))) f32x4 *)(aux     + (u64)i1*a_nb1 + (u64)i2*a_nb2 + (u64)i3*a_nb3) : 0;
        __attribute__((address_space(1))) f32x4 * hp       = aux_dst ? (__attribute__((address_space(1))) f32x4 *)(aux_dst + (u64)i1*h_nb1 + (u64)i2*h_nb2 + (u64)i3*h_nb3) : 0;
        __attribute__((address_space(1))) f32x4 * dp       = (__attribute__((address_space(1))) f32x4 *)(dst + (u64)i1*d_nb1 + (u64)i2*d_nb2 + (u64)i3*d_nb3);
        const bool pre_add  = (mode == 4u);
        const bool post_add = (mode == 2u) && (ap != 0);
        const float smult   = (mode == 2u) ? scale_mult : 1.0f;
        #define RNM_LD_(IDX_) (pre_add ? (w12_23_ld_f32x4_rt_(sp + (IDX_)) + w12_23_ld_f32x4_rt_(ap + (IDX_))) : w12_23_ld_f32x4_rt_(sp + (IDX_)))
        #define RNM_ST_(V_, IDX_) do { f32x4 o_ = (V_) * (wp[(IDX_)] * scale); if (post_add) o_ += w12_23_ld_f32x4_rt_(ap + (IDX_)); w12_23_st_f32x4_rt_(o_, dp + (IDX_)); } while (0)
        if (n4 <= 256u) {
            f32x4 v = (tid < n4) ? RNM_LD_(tid) : (f32x4){0,0,0,0};
            if (pre_add && hp && tid < n4) w12_23_st_f32x4_rt_(v, hp + tid);
            float ws = w12_23_warp_sum_dpp_(v[0]*v[0] + v[1]*v[1] + v[2]*v[2] + v[3]*v[3]);
            if (lane == 0u) lds_w[wid] = ws;
            BARRIER();
            float scale = smult * fast_rsqrtf_(w12_23_lds8_sum_(lds_w) * inv_ne0 + eps);
            if (tid < n4) RNM_ST_(v, tid);
            return;
        }
        if (n4 <= 512u) {
            f32x4 v0 = RNM_LD_(tid);
            f32x4 v1 = (tid + 256u < n4) ? RNM_LD_(tid + 256u) : (f32x4){0,0,0,0};
            if (pre_add && hp) { w12_23_st_f32x4_rt_(v0, hp + tid); if (tid + 256u < n4) w12_23_st_f32x4_rt_(v1, hp + tid + 256u); }
            float ws = w12_23_warp_sum_dpp_(v0[0]*v0[0]+v0[1]*v0[1]+v0[2]*v0[2]+v0[3]*v0[3]+v1[0]*v1[0]+v1[1]*v1[1]+v1[2]*v1[2]+v1[3]*v1[3]);
            if (lane == 0u) lds_w[wid] = ws;
            BARRIER();
            float scale = smult * fast_rsqrtf_(w12_23_lds8_sum_(lds_w) * inv_ne0 + eps);
            RNM_ST_(v0, tid);
            if (tid + 256u < n4) RNM_ST_(v1, tid + 256u);
            return;
        }
        if (n4 <= 1024u) {
            f32x4 v0 = RNM_LD_(tid), v1 = RNM_LD_(tid + 256u);
            f32x4 v2 = (tid + 512u < n4) ? RNM_LD_(tid + 512u) : (f32x4){0,0,0,0};
            f32x4 v3 = (tid + 768u < n4) ? RNM_LD_(tid + 768u) : (f32x4){0,0,0,0};
            if (pre_add && hp) {
                w12_23_st_f32x4_rt_(v0, hp + tid); w12_23_st_f32x4_rt_(v1, hp + tid + 256u);
                if (tid + 512u < n4) w12_23_st_f32x4_rt_(v2, hp + tid + 512u);
                if (tid + 768u < n4) w12_23_st_f32x4_rt_(v3, hp + tid + 768u);
            }
            float sum = v0[0]*v0[0]+v0[1]*v0[1]+v0[2]*v0[2]+v0[3]*v0[3]
                      + v1[0]*v1[0]+v1[1]*v1[1]+v1[2]*v1[2]+v1[3]*v1[3]
                      + v2[0]*v2[0]+v2[1]*v2[1]+v2[2]*v2[2]+v2[3]*v2[3]
                      + v3[0]*v3[0]+v3[1]*v3[1]+v3[2]*v3[2]+v3[3]*v3[3];
            { float ws_ = w12_23_warp_sum_dpp_(sum); if (lane == 0u) lds_w[wid] = ws_; }
            BARRIER();
            float scale = smult * fast_rsqrtf_(w12_23_lds8_sum_(lds_w) * inv_ne0 + eps);
            RNM_ST_(v0, tid); RNM_ST_(v1, tid + 256u);
            if (tid + 512u < n4) RNM_ST_(v2, tid + 512u);
            if (tid + 768u < n4) RNM_ST_(v3, tid + 768u);
            return;
        }
        if (n4 <= 2048u) {
            f32x4 v0 = RNM_LD_(tid +    0u), v1 = RNM_LD_(tid +  256u);
            f32x4 v2 = RNM_LD_(tid +  512u), v3 = RNM_LD_(tid +  768u);
            f32x4 v4 = (tid + 1024u < n4) ? RNM_LD_(tid + 1024u) : (f32x4){0,0,0,0};
            f32x4 v5 = (tid + 1280u < n4) ? RNM_LD_(tid + 1280u) : (f32x4){0,0,0,0};
            f32x4 v6 = (tid + 1536u < n4) ? RNM_LD_(tid + 1536u) : (f32x4){0,0,0,0};
            f32x4 v7 = (tid + 1792u < n4) ? RNM_LD_(tid + 1792u) : (f32x4){0,0,0,0};
            if (pre_add && hp) {
                w12_23_st_f32x4_rt_(v0, hp+tid+  0u); w12_23_st_f32x4_rt_(v1, hp+tid+256u);
                w12_23_st_f32x4_rt_(v2, hp+tid+512u); w12_23_st_f32x4_rt_(v3, hp+tid+768u);
                if (tid+1024u<n4) w12_23_st_f32x4_rt_(v4, hp+tid+1024u);
                if (tid+1280u<n4) w12_23_st_f32x4_rt_(v5, hp+tid+1280u);
                if (tid+1536u<n4) w12_23_st_f32x4_rt_(v6, hp+tid+1536u);
                if (tid+1792u<n4) w12_23_st_f32x4_rt_(v7, hp+tid+1792u);
            }
            float sum = (v0[0]*v0[0]+v0[1]*v0[1]+v0[2]*v0[2]+v0[3]*v0[3]) + (v1[0]*v1[0]+v1[1]*v1[1]+v1[2]*v1[2]+v1[3]*v1[3])
                      + (v2[0]*v2[0]+v2[1]*v2[1]+v2[2]*v2[2]+v2[3]*v2[3]) + (v3[0]*v3[0]+v3[1]*v3[1]+v3[2]*v3[2]+v3[3]*v3[3])
                      + (v4[0]*v4[0]+v4[1]*v4[1]+v4[2]*v4[2]+v4[3]*v4[3]) + (v5[0]*v5[0]+v5[1]*v5[1]+v5[2]*v5[2]+v5[3]*v5[3])
                      + (v6[0]*v6[0]+v6[1]*v6[1]+v6[2]*v6[2]+v6[3]*v6[3]) + (v7[0]*v7[0]+v7[1]*v7[1]+v7[2]*v7[2]+v7[3]*v7[3]);
            { float ws_ = w12_23_warp_sum_dpp_(sum); if (lane == 0u) lds_w[wid] = ws_; }
            BARRIER();
            float scale = smult * fast_rsqrtf_(w12_23_lds8_sum_(lds_w) * inv_ne0 + eps);
            RNM_ST_(v0, tid+  0u); RNM_ST_(v1, tid+256u); RNM_ST_(v2, tid+512u); RNM_ST_(v3, tid+768u);
            if (tid+1024u<n4) RNM_ST_(v4, tid+1024u);
            if (tid+1280u<n4) RNM_ST_(v5, tid+1280u);
            if (tid+1536u<n4) RNM_ST_(v6, tid+1536u);
            if (tid+1792u<n4) RNM_ST_(v7, tid+1792u);
            return;
        }
        float sum = 0.0f;
        for (u32 i = tid; i < n4; i += 256u) {
            f32x4 v = pre_add ? (sp[i] + ap[i]) : sp[i];
            if (pre_add && hp) hp[i] = v;
            sum += v[0]*v[0] + v[1]*v[1] + v[2]*v[2] + v[3]*v[3];
        }
        { float ws_ = w12_23_warp_sum_dpp_(sum); if (lane == 0u) lds_w[wid] = ws_; }
        BARRIER();
        float scale = smult * fast_rsqrtf_(w12_23_lds8_sum_(lds_w) * inv_ne0 + eps);
        for (u32 i = tid; i < n4; i += 256u) {
            f32x4 v = (pre_add && hp) ? hp[i] : RNM_LD_(i);
            RNM_ST_(v, i);
        }
        #undef RNM_LD_
        #undef RNM_ST_
        return;
    }

    if (mode == 1u || mode == 3u || mode == 5u) {
        // 32-lane-per-row (8 rows/WG) paths: rms_norm_mul / rms_norm_mul_add / add_rms_norm_mul
        const u32 row = WG_X() * 8u + wid;
        if (row >= rows) return;
        u32 i1, i2, i3;
        u32 tmp = w12_23_divmod_u32_(row, ne1, m_ne1, sh_ne1, &i1);
        i3      = w12_23_divmod_u32_(tmp, ne2, m_ne2, sh_ne2, &i2);
        const __attribute__((address_space(1))) f32x4 * sp = (const __attribute__((address_space(1))) f32x4 *)(src + (u64)i1*nb1 + (u64)i2*nb2 + (u64)i3*nb3);
        const __attribute__((address_space(1))) f32x4 * wp = (const __attribute__((address_space(1))) f32x4 *)(w   + (u64)i1*w_nb1 + (u64)i2*w_nb2 + (u64)i3*w_nb3);
        const __attribute__((address_space(1))) f32x4 * ap = aux     ? (const __attribute__((address_space(1))) f32x4 *)(aux     + (u64)i1*a_nb1 + (u64)i2*a_nb2 + (u64)i3*a_nb3) : 0;
        __attribute__((address_space(1))) f32x4 * hp       = aux_dst ? (__attribute__((address_space(1))) f32x4 *)(aux_dst + (u64)i1*h_nb1 + (u64)i2*h_nb2 + (u64)i3*h_nb3) : 0;
        __attribute__((address_space(1))) f32x4 * dp       = (__attribute__((address_space(1))) f32x4 *)(dst + (u64)i1*d_nb1 + (u64)i2*d_nb2 + (u64)i3*d_nb3);
        const bool pre_add  = (mode == 5u);
        const bool post_add = (mode == 3u) && (ap != 0);
        const float smult   = (mode == 3u) ? scale_mult : 1.0f;
        if (n4 <= 32u) {
            f32x4 v = (lane < n4) ? (pre_add ? (sp[lane] + ap[lane]) : sp[lane]) : (f32x4){0,0,0,0};
            if (pre_add && hp && lane < n4) hp[lane] = v;
            float scale = smult * fast_rsqrtf_(w12_23_warp_sum_dpp_(v[0]*v[0]+v[1]*v[1]+v[2]*v[2]+v[3]*v[3]) * inv_ne0 + eps);
            if (lane < n4) { f32x4 o = v * (wp[lane] * scale); if (post_add) o += ap[lane]; dp[lane] = o; }
            return;
        }
        if (n4 <= 64u) {
            f32x4 v0 = pre_add ? (sp[lane] + ap[lane]) : sp[lane];
            f32x4 v1 = (lane + 32u < n4) ? (pre_add ? (sp[lane + 32u] + ap[lane + 32u]) : sp[lane + 32u]) : (f32x4){0,0,0,0};
            if (pre_add && hp) { hp[lane] = v0; if (lane + 32u < n4) hp[lane + 32u] = v1; }
            float scale = smult * fast_rsqrtf_(w12_23_warp_sum_dpp_(v0[0]*v0[0]+v0[1]*v0[1]+v0[2]*v0[2]+v0[3]*v0[3]+v1[0]*v1[0]+v1[1]*v1[1]+v1[2]*v1[2]+v1[3]*v1[3]) * inv_ne0 + eps);
            f32x4 o0 = v0 * (wp[lane] * scale); if (post_add) o0 += ap[lane]; dp[lane] = o0;
            if (lane + 32u < n4) { f32x4 o1 = v1 * (wp[lane + 32u] * scale); if (post_add) o1 += ap[lane + 32u]; dp[lane + 32u] = o1; }
            return;
        }
        float sum = 0.0f;
        for (u32 i = lane; i < n4; i += 32u) {
            f32x4 v = pre_add ? (sp[i] + ap[i]) : sp[i];
            if (pre_add && hp) hp[i] = v;
            sum += v[0]*v[0] + v[1]*v[1] + v[2]*v[2] + v[3]*v[3];
        }
        float scale = smult * fast_rsqrtf_(w12_23_warp_sum_dpp_(sum) * inv_ne0 + eps);
        for (u32 i = lane; i < n4; i += 32u) {
            f32x4 v = (pre_add && hp) ? hp[i] : (pre_add ? (sp[i] + ap[i]) : sp[i]);
            f32x4 o = v * (wp[i] * scale); if (post_add) o += ap[i]; dp[i] = o;
        }
        return;
    }

    if (mode == 6u || mode == 7u) {
        // rms_norm_mul_gate (6=r4, 7=32), aux=z, flags=umode (0=sigmoid, 1=silu)
        #define APPLY_G_(Z_) (flags == 0u ? fast_rcpf_(1.0f + fast_expf_(-(Z_))) : ((Z_) * fast_rcpf_(1.0f + fast_expf_(-(Z_)))))
        if (mode == 6u) {
            const u32 r0 = (WG_X() * 8u + wid) * 4u;
            if (r0 >= rows) return;
            const bool active = (lane < n4);
            const bool w_bcast = (w_nb1 == 0u && w_nb2 == 0u && w_nb3 == 0u);
            f32x4 wv_c = (w_bcast && active) ? ((const __attribute__((address_space(1))) f32x4 *)w)[lane] : (f32x4){0,0,0,0};
            for (u32 rr = r0; rr < r0 + 4u && rr < rows; ++rr) {
                u32 i1, i2, i3;
                u32 t_ = w12_23_divmod_u32_(rr, ne1, m_ne1, sh_ne1, &i1);
                i3 = w12_23_divmod_u32_(t_, ne2, m_ne2, sh_ne2, &i2);
                const __attribute__((address_space(1))) f32x4 * sp = (const __attribute__((address_space(1))) f32x4 *)(src + (u64)i1*nb1 + (u64)i2*nb2 + (u64)i3*nb3);
                const __attribute__((address_space(1))) f32x4 * wp = (const __attribute__((address_space(1))) f32x4 *)(w   + (u64)i1*w_nb1 + (u64)i2*w_nb2 + (u64)i3*w_nb3);
                const __attribute__((address_space(1))) f32x4 * zp = (const __attribute__((address_space(1))) f32x4 *)(aux + (u64)i1*a_nb1 + (u64)i2*a_nb2 + (u64)i3*a_nb3);
                __attribute__((address_space(1))) f32x4 * dp       = (__attribute__((address_space(1))) f32x4 *)(dst + (u64)i1*d_nb1 + (u64)i2*d_nb2 + (u64)i3*d_nb3);
                f32x4 v = active ? w12_23_ld_f32x4_rt_(sp + lane) : (f32x4){0,0,0,0};
                f32x4 zv = active ? w12_23_ld_f32x4_rt_(zp + lane) : (f32x4){0,0,0,0};
                f32x4 wv = w_bcast ? wv_c : (active ? wp[lane] : (f32x4){0,0,0,0});
                float sc = fast_rsqrtf_(w12_23_warp_sum_dpp_(v[0]*v[0]+v[1]*v[1]+v[2]*v[2]+v[3]*v[3]) * inv_ne0 + eps);
                if (active) w12_23_st_f32x4_rt_((f32x4){v[0]*sc*wv[0]*APPLY_G_(zv[0]), v[1]*sc*wv[1]*APPLY_G_(zv[1]), v[2]*sc*wv[2]*APPLY_G_(zv[2]), v[3]*sc*wv[3]*APPLY_G_(zv[3])}, dp + lane);
            }
            #undef APPLY_G_
            return;
        }
        const u32 row = WG_X() * 8u + wid;
        if (row >= rows) return;
        u32 i1, i2, i3;
        u32 tmp = w12_23_divmod_u32_(row, ne1, m_ne1, sh_ne1, &i1);
        i3      = w12_23_divmod_u32_(tmp, ne2, m_ne2, sh_ne2, &i2);
        const __attribute__((address_space(1))) f32x4 * sp = (const __attribute__((address_space(1))) f32x4 *)(src + (u64)i1*nb1 + (u64)i2*nb2 + (u64)i3*nb3);
        const __attribute__((address_space(1))) f32x4 * wp = (const __attribute__((address_space(1))) f32x4 *)(w   + (u64)i1*w_nb1 + (u64)i2*w_nb2 + (u64)i3*w_nb3);
        const __attribute__((address_space(1))) f32x4 * zp = (const __attribute__((address_space(1))) f32x4 *)(aux + (u64)i1*a_nb1 + (u64)i2*a_nb2 + (u64)i3*a_nb3);
        __attribute__((address_space(1))) f32x4 * dp       = (__attribute__((address_space(1))) f32x4 *)(dst + (u64)i1*d_nb1 + (u64)i2*d_nb2 + (u64)i3*d_nb3);
        #define APPLY_G_(Z_) (flags == 0u ? fast_rcpf_(1.0f + fast_expf_(-(Z_))) : ((Z_) * fast_rcpf_(1.0f + fast_expf_(-(Z_)))))
        float sum = 0.0f;
        for (u32 i = lane; i < n4; i += 32u) { f32x4 v = sp[i]; sum += v[0]*v[0]+v[1]*v[1]+v[2]*v[2]+v[3]*v[3]; }
        float sc = fast_rsqrtf_(w12_23_warp_sum_dpp_(sum) * inv_ne0 + eps);
        for (u32 i = lane; i < n4; i += 32u) {
            f32x4 v = w12_23_ld_f32x4_rt_(sp + i), wv = wp[i], zv = w12_23_ld_f32x4_rt_(zp + i);
            w12_23_st_f32x4_rt_((f32x4){v[0]*sc*wv[0]*APPLY_G_(zv[0]), v[1]*sc*wv[1]*APPLY_G_(zv[1]), v[2]*sc*wv[2]*APPLY_G_(zv[2]), v[3]*sc*wv[3]*APPLY_G_(zv[3])}, dp + i);
        }
        #undef APPLY_G_
        return;
    }

    // mode 8 (r4) and 9 (32): rms_norm_scale (scale_mult=sc, bias=bias)
    if (mode == 8u) {
        const u32 r0 = (WG_X() * 8u + wid) * 4u;
        if (r0 >= rows) return;
        const bool active = (lane < n4);
        for (u32 rr = r0; rr < r0 + 4u && rr < rows; ++rr) {
            u32 i1, i2, i3;
            u32 t_ = w12_23_divmod_u32_(rr, ne1, m_ne1, sh_ne1, &i1);
            i3 = w12_23_divmod_u32_(t_, ne2, m_ne2, sh_ne2, &i2);
            const __attribute__((address_space(1))) f32x4 * sp = (const __attribute__((address_space(1))) f32x4 *)(src + (u64)i1*nb1 + (u64)i2*nb2 + (u64)i3*nb3);
            __attribute__((address_space(1))) f32x4 * dp       = (__attribute__((address_space(1))) f32x4 *)(dst + (u64)i1*d_nb1 + (u64)i2*d_nb2 + (u64)i3*d_nb3);
            f32x4 v = active ? w12_23_ld_f32x4_rt_(sp + lane) : (f32x4){0,0,0,0};
            float s = scale_mult * fast_rsqrtf_(w12_23_warp_sum_dpp_(v[0]*v[0]+v[1]*v[1]+v[2]*v[2]+v[3]*v[3]) * inv_ne0 + eps);
            if (active) w12_23_st_f32x4_rt_(v * s + bias, dp + lane);
        }
        return;
    }
    const u32 row = WG_X() * 8u + wid;
    if (row >= rows) return;
    u32 i1, i2, i3;
    u32 tmp = w12_23_divmod_u32_(row, ne1, m_ne1, sh_ne1, &i1);
    i3      = w12_23_divmod_u32_(tmp, ne2, m_ne2, sh_ne2, &i2);
    const __attribute__((address_space(1))) f32x4 * sp = (const __attribute__((address_space(1))) f32x4 *)(src + (u64)i1*nb1 + (u64)i2*nb2 + (u64)i3*nb3);
    __attribute__((address_space(1))) f32x4 * dp       = (__attribute__((address_space(1))) f32x4 *)(dst + (u64)i1*d_nb1 + (u64)i2*d_nb2 + (u64)i3*d_nb3);
    if (n4 <= 32u) {
        const bool active = (lane < n4);
        f32x4 v = active ? w12_23_ld_f32x4_rt_(sp + lane) : (f32x4){0,0,0,0};
        float s = scale_mult * fast_rsqrtf_(w12_23_warp_sum_dpp_(v[0]*v[0]+v[1]*v[1]+v[2]*v[2]+v[3]*v[3]) * inv_ne0 + eps);
        if (active) w12_23_st_f32x4_rt_(v * s + bias, dp + lane);
        return;
    }
    float sum = 0.0f;
    for (u32 i = lane; i < n4; i += 32u) { f32x4 v = sp[i]; sum += v[0]*v[0]+v[1]*v[1]+v[2]*v[2]+v[3]*v[3]; }
    float s = scale_mult * fast_rsqrtf_(w12_23_warp_sum_dpp_(sum) * inv_ne0 + eps);
    for (u32 i = lane; i < n4; i += 32u) w12_23_st_f32x4_rt_(w12_23_ld_f32x4_rt_(sp + i) * s + bias, dp + i);
""", attrs=wg256_attr))

    # 3. FLAGSHIP ISOLATED HOT LOOP: k_bin_f32_v4x4
    ld_f4 = "w12_23_ld_f32x4_rt_"
    st_f4 = "w12_23_st_f32x4_rt_"
    out.append(_emit_w12_rt_kernel("k_bin_f32_v4x4",
        ["w12_23_cptr_t a", "w12_23_cptr_t b", "w12_23_ptr_t dst", "u32 n4", "u32 op", "u32 kfd_slc"], f"""
    const __attribute__((address_space(1))) f32x4 * ap = (const __attribute__((address_space(1))) f32x4 *)a;
    const __attribute__((address_space(1))) f32x4 * bp = (const __attribute__((address_space(1))) f32x4 *)b;
    __attribute__((address_space(1))) f32x4 * dp       = (__attribute__((address_space(1))) f32x4 *)dst;
    const u64 wg_base = (u64)WG_X() * 1024ull;
    const u32 tid     = LID_X();
    if (wg_base + 1024ull <= (u64)n4) {{
        const u32 c0 = wg_base + tid;
        f32x4 a0 = {ld_f4}(ap + c0 +   0u); f32x4 b0 = {ld_f4}(bp + c0 +   0u);
        f32x4 a1 = {ld_f4}(ap + c0 + 256u); f32x4 b1 = {ld_f4}(bp + c0 + 256u);
        f32x4 a2 = {ld_f4}(ap + c0 + 512u); f32x4 b2 = {ld_f4}(bp + c0 + 512u);
        f32x4 a3 = {ld_f4}(ap + c0 + 768u); f32x4 b3 = {ld_f4}(bp + c0 + 768u);
        if (op == 0u) {{
            {st_f4}(a0 + b0, dp + c0 +   0u); {st_f4}(a1 + b1, dp + c0 + 256u);
            {st_f4}(a2 + b2, dp + c0 + 512u); {st_f4}(a3 + b3, dp + c0 + 768u);
        }} else if (op == 1u) {{
            {st_f4}(a0 - b0, dp + c0 +   0u); {st_f4}(a1 - b1, dp + c0 + 256u);
            {st_f4}(a2 - b2, dp + c0 + 512u); {st_f4}(a3 - b3, dp + c0 + 768u);
        }} else {{
            {st_f4}(a0 * b0, dp + c0 +   0u); {st_f4}(a1 * b1, dp + c0 + 256u);
            {st_f4}(a2 * b2, dp + c0 + 512u); {st_f4}(a3 * b3, dp + c0 + 768u);
        }}
    }} else {{
        #pragma unroll
        for (u32 k = 0u; k < 4u; ++k) {{
            const u32 c = wg_base + k * 256u + tid;
            if (c < n4) {{
                f32x4 va = {ld_f4}(ap + c), vb = {ld_f4}(bp + c);
                f32x4 vr = (op == 0u) ? (va + vb) : ((op == 1u) ? (va - vb) : (va * vb));
                {st_f4}(vr, dp + c);
            }}
        }}
    }}
""", attrs=wg256_attr))

    # 4. FLAGSHIP ISOLATED HOT LOOP: k_act_strided_mul_f32_v4
    sm_params = [
        "w12_23_cptr_t x", "w12_23_cptr_t y", "w12_23_ptr_t dst",
        "u32 ne0", "u32 ne1", "u32 ne2", "u32 ne3",
        "u64 x_nb1", "u64 x_nb2", "u64 x_nb3",
        "u32 m_n4", "u32 sh_n4",
        "u32 m_ne1", "u32 sh_ne1", "u32 m_ne2", "u32 sh_ne2",
        "u32 total4", "u32 is_silu", "u32 kfd_slc"]
    out.append(_emit_w12_rt_kernel("k_act_strided_mul_f32_v4", sm_params, f"""
    const u32 n4_row  = ne0 >> 2;
    const u32 wg_base = WG_X() * 1024u;
    const u32 tid     = LID_X();
    const __attribute__((address_space(1))) f32x4 * yp = (const __attribute__((address_space(1))) f32x4 *)y;
    __attribute__((address_space(1))) f32x4 * dp       = (__attribute__((address_space(1))) f32x4 *)dst;
    const bool x_row_linear =
        (ne2 == 1u || x_nb2 == (u64)ne1 * x_nb1) &&
        (ne3 == 1u || x_nb3 == (u64)ne2 * (u64)ne1 * x_nb1);
    #define W12_SM_GATE_(V_) ((is_silu ? (V_) : 1.0f) * fast_rcpf_(1.0f + fast_expf_(-(V_))))
    #define W12_SM_XP_(ROW_) (x_row_linear ? (x + (u64)(ROW_) * x_nb1) : ({{ \\
        u32 i1_, i2_, i3_, t_; \\
        t_  = w12_23_divmod_u32_((ROW_), ne1, m_ne1, sh_ne1, &i1_); \\
        i3_ = w12_23_divmod_u32_(t_,     ne2, m_ne2, sh_ne2, &i2_); \\
        (x + (u64)i1_ * x_nb1 + (u64)i2_ * x_nb2 + (u64)i3_ * x_nb3); \\
    }}))
    #define W12_SM_COMP_(XV_, YV_) ((f32x4){{ \\
        W12_SM_GATE_((XV_)[0]) * (YV_)[0], W12_SM_GATE_((XV_)[1]) * (YV_)[1], \\
        W12_SM_GATE_((XV_)[2]) * (YV_)[2], W12_SM_GATE_((XV_)[3]) * (YV_)[3]}})
    if (wg_base + 1024u <= total4) {{
        const u32 c0 = wg_base + tid;
        u32 i0_0, i0_1, i0_2, i0_3, r0, r1, r2, r3;
        if ((n4_row & (n4_row - 1u)) == 0u && n4_row <= 256u) {{
            const u32 mask = n4_row - 1u, sh = (u32)__builtin_ctz(n4_row), rstep = 256u >> sh;
            i0_0 = tid & mask; i0_1 = i0_0; i0_2 = i0_0; i0_3 = i0_0;
            r0 = c0 >> sh; r1 = r0 + rstep; r2 = r0 + rstep * 2u; r3 = r0 + rstep * 3u;
        }} else {{
            r0 = w12_23_divmod_u32_(c0 +   0u, n4_row, m_n4, sh_n4, &i0_0);
            r1 = w12_23_divmod_u32_(c0 + 256u, n4_row, m_n4, sh_n4, &i0_1);
            r2 = w12_23_divmod_u32_(c0 + 512u, n4_row, m_n4, sh_n4, &i0_2);
            r3 = w12_23_divmod_u32_(c0 + 768u, n4_row, m_n4, sh_n4, &i0_3);
        }}
        f32x4 x0 = {ld_f4}((const __attribute__((address_space(1))) f32x4 *)W12_SM_XP_(r0) + i0_0), y0 = {ld_f4}(yp + c0 +   0u);
        f32x4 x1 = {ld_f4}((const __attribute__((address_space(1))) f32x4 *)W12_SM_XP_(r1) + i0_1), y1 = {ld_f4}(yp + c0 + 256u);
        f32x4 x2 = {ld_f4}((const __attribute__((address_space(1))) f32x4 *)W12_SM_XP_(r2) + i0_2), y2 = {ld_f4}(yp + c0 + 512u);
        f32x4 x3 = {ld_f4}((const __attribute__((address_space(1))) f32x4 *)W12_SM_XP_(r3) + i0_3), y3 = {ld_f4}(yp + c0 + 768u);
        {st_f4}(W12_SM_COMP_(x0, y0), dp + c0 +   0u); {st_f4}(W12_SM_COMP_(x1, y1), dp + c0 + 256u);
        {st_f4}(W12_SM_COMP_(x2, y2), dp + c0 + 512u); {st_f4}(W12_SM_COMP_(x3, y3), dp + c0 + 768u);
    }} else {{
        #pragma unroll
        for (u32 k = 0u; k < 4u; ++k) {{
            const u32 c = wg_base + k * 256u + tid;
            if (c < total4) {{
                u32 i0; u32 r = w12_23_divmod_u32_(c, n4_row, m_n4, sh_n4, &i0);
                {st_f4}(W12_SM_COMP_({ld_f4}((const __attribute__((address_space(1))) f32x4 *)W12_SM_XP_(r) + i0), {ld_f4}(yp + c)), dp + c);
            }}
        }}
    }}
    #undef W12_SM_GATE_
    #undef W12_SM_XP_
    #undef W12_SM_COMP_
""", attrs=wg256_attr))

    # 5. FLAGSHIP HOT LOOP: k_rms_norm_mul_rope_f32 (2 -> 1: reg [use_lds=0] + lds [use_lds=1])
    rope_params = [
        "w12_23_cptr_t src", "w12_23_cptr_t w", "w12_23_ptr_t dst",
        "const __attribute__((address_space(1))) i32 * pos",
        "const __attribute__((address_space(1))) float * freq",
        "w12_23_ptr_t kv_dst", "w12_23_cptr_t kv_idx",
        "u32 ne0", "u32 ne1", "u32 ne2", "u32 ne3",
        "u32 n_dims", "u32 mode", "u32 n_offs",
        "u32 s0", "u32 s1", "u32 s2", "u32 s3",
        "u32 m_sect", "u32 sh_sect",
        "float eps", "float inv_ne0", "float log2_ts", "float freq_scale",
        "float ext_factor", "float mscale", "float corr0", "float inv_corr", "float sin_sign",
        "u32 kv_idx_i64", "u32 wpw", "u32 h_chunk", "u32 h_groups",
        "u32 m_hg", "u32 sh_hg", "u32 m_ne2", "u32 sh_ne2",
        "u64 s_nb1", "u64 s_nb2", "u64 s_nb3",
        "u64 w_nb1", "u64 w_nb2", "u64 w_nb3",
        "u64 d_nb1", "u64 d_nb2", "u64 d_nb3",
        "u64 kv_nb1", "u64 kv_idx_nb0",
        "u32 use_lds", "u32 kfd_slc"]
    out.append(emit_kernel("k_rms_norm_mul_rope_f32", rope_params, r"""
    __attribute__((address_space(3), aligned(16))) static float lds_r[4 * 512];
    const u32 tid  = LID_X(), lane = tid & 31u, wid = tid >> 5;
    const u32 work = WG_X() * wpw + wid;
    if (work >= h_groups * ne2 * ne3) return;
    u32 hg, i2, i3;
    u32 t = w12_23_divmod_u32_(work, h_groups, m_hg, sh_hg, &hg);
    i3    = w12_23_divmod_u32_(t,    ne2,      m_ne2, sh_ne2, &i2);
    const u32 h0 = hg * h_chunk, h1 = (h0 + h_chunk < ne1) ? (h0 + h_chunk) : ne1;
    const u32 n4 = ne0 >> 2, npairs = n_dims >> 1;
    const bool do_norm = (eps >= 0.0f), has_w = (w != (w12_23_cptr_t)0), do_rope = (n_dims > 0u);
    const bool mrope_used = do_rope && ((mode & 8u) != 0u), is_imrope = (mode == 40u);
    const float pos_t = do_rope ? (float)pos[i2] : 0.0f;
    const float pos_h = mrope_used ? (float)pos[i2 + ne2] : 0.0f;
    const float pos_w = mrope_used ? (float)pos[i2 + 2u * ne2] : 0.0f;
    const float pos_e = mrope_used ? (float)pos[i2 + 3u * ne2] : 0.0f;
    const u32 sect_dims = s0 + s1 + s2 + s3, sec_w = s0 + s1;
    const bool use_kv = (kv_dst != (w12_23_ptr_t)0);
    __attribute__((address_space(1))) u16 * kv_tok = (__attribute__((address_space(1))) u16 *)0;
    bool kv_al8 = false;
    if (use_kv) {
        u64 idx_off = (u64)i2 * kv_idx_nb0;
        i64 target = kv_idx_i64 ? *(const __attribute__((address_space(1))) i64 *)(kv_idx + idx_off)
                                : (i64)(*(const __attribute__((address_space(1))) i32 *)(kv_idx + idx_off));
        if (target < 0) return;
        kv_tok = (__attribute__((address_space(1))) u16 *)(kv_dst + (u64)target * kv_nb1);
        kv_al8 = (((u64)kv_tok) & 7u) == 0u;
    }
    w12_23_cptr_t src_tok = src + (u64)i2 * s_nb2 + (u64)i3 * s_nb3;
    w12_23_cptr_t w_tok   = has_w ? (w + (u64)i2 * w_nb2 + (u64)i3 * w_nb3) : (w12_23_cptr_t)0;
    w12_23_ptr_t  dst_tok = dst + (u64)i2 * d_nb2 + (u64)i3 * d_nb3;

    if (use_lds != 0u) {
        __attribute__((address_space(3))) float * my_lds = lds_r + wid * 512u;
        if (!do_rope) {
            for (u32 i1 = h0; i1 < h1; ++i1) {
                const __attribute__((address_space(1))) f32x4 * sp = (const __attribute__((address_space(1))) f32x4 *)(src_tok + (u64)i1 * s_nb1);
                const __attribute__((address_space(1))) f32x4 * wp = has_w ? (const __attribute__((address_space(1))) f32x4 *)(w_tok + (u64)i1 * w_nb1) : 0;
                float sum = 0.0f;
                #pragma unroll
                for (u32 c = 0u; c < 4u; ++c) {
                    u32 idx = lane + c * 32u;
                    f32x4 v = (idx < n4) ? sp[idx] : (f32x4){0,0,0,0};
                    if (idx < n4) ((__attribute__((address_space(3))) f32x4 *)my_lds)[idx] = v;
                    if (do_norm) sum += v[0]*v[0]+v[1]*v[1]+v[2]*v[2]+v[3]*v[3];
                }
                float scale = do_norm ? fast_rsqrtf_(w12_23_warp_sum_dpp_(sum) * inv_ne0 + eps) : 1.0f;
                __attribute__((address_space(1))) u16 * kdp = use_kv ? (kv_tok + (u64)i1 * ne0) : 0;
                __attribute__((address_space(1))) f32x4 * fdp = use_kv ? 0 : (__attribute__((address_space(1))) f32x4 *)(dst_tok + (u64)i1 * d_nb1);
                #pragma unroll
                for (u32 c = 0u; c < 4u; ++c) {
                    u32 idx = lane + c * 32u;
                    if (idx < n4) {
                        f32x4 r = ((__attribute__((address_space(3))) f32x4 *)my_lds)[idx] * scale;
                        if (has_w) r *= wp[idx];
                        if (use_kv) w12_23_store_f16x4_(kdp, idx, r, kv_al8); else fdp[idx] = r;
                    }
                }
            }
            return;
        }
        float cs_c[8], cs_s[8];
        if (npairs <= 256u) {
            #pragma clang loop unroll(disable)
            for (u32 k = 0u; k < 8u; ++k) {
                u32 p = lane + k * 32u;
                if (p < npairs) w12_23_rope_cs_(p, mrope_used, is_imrope, pos_t, pos_h, pos_w, pos_e,
                    s0, s1, s2, sec_w, sect_dims, m_sect, sh_sect, log2_ts, freq_scale, ext_factor, mscale, corr0, inv_corr, sin_sign, freq, &cs_c[k], &cs_s[k]);
            }
        }
        for (u32 i1 = h0; i1 < h1; ++i1) {
            const __attribute__((address_space(1))) f32x4 * sp = (const __attribute__((address_space(1))) f32x4 *)(src_tok + (u64)i1 * s_nb1);
            const __attribute__((address_space(1))) f32x4 * wp = has_w ? (const __attribute__((address_space(1))) f32x4 *)(w_tok + (u64)i1 * w_nb1) : 0;
            float sum = 0.0f;
            #pragma unroll
            for (u32 c = 0u; c < 4u; ++c) {
                u32 idx = lane + c * 32u;
                f32x4 v = (idx < n4) ? sp[idx] : (f32x4){0,0,0,0};
                if (idx < n4) ((__attribute__((address_space(3))) f32x4 *)my_lds)[idx] = v;
                if (do_norm) sum += v[0]*v[0]+v[1]*v[1]+v[2]*v[2]+v[3]*v[3];
            }
            float scale = do_norm ? fast_rsqrtf_(w12_23_warp_sum_dpp_(sum) * inv_ne0 + eps) : 1.0f;
            if (do_norm || has_w) {
                #pragma unroll
                for (u32 c = 0u; c < 4u; ++c) {
                    u32 idx = lane + c * 32u;
                    if (idx < n4) {
                        f32x4 r = ((__attribute__((address_space(3))) f32x4 *)my_lds)[idx] * scale;
                        if (has_w) r *= wp[idx];
                        ((__attribute__((address_space(3))) f32x4 *)my_lds)[idx] = r;
                    }
                }
            }
            WAVE_LDS_SYNC();
            __attribute__((address_space(1))) u16 * kdp = use_kv ? (kv_tok + (u64)i1 * ne0) : 0;
            __attribute__((address_space(1))) float * fdp = use_kv ? 0 : (__attribute__((address_space(1))) float *)(dst_tok + (u64)i1 * d_nb1);
            if (npairs <= 256u) {
                #pragma unroll
                for (u32 k = 0u; k < 8u; ++k) {
                    u32 p = lane + k * 32u;
                    if (p < npairs) {
                        float c = cs_c[k], sn = cs_s[k];
                        u32 idx0 = (mode == 0u) ? (n_offs + 2u * p) : (n_offs + p);
                        u32 idx1 = (mode == 0u) ? (idx0 + 1u) : (idx0 + npairs);
                        float x0 = my_lds[idx0], x1 = my_lds[idx1];
                        float y0 = x0 * c - x1 * sn, y1 = x0 * sn + x1 * c;
                        if (use_kv) { kdp[idx0] = f32_to_fp16(y0); kdp[idx1] = f32_to_fp16(y1); }
                        else        { fdp[idx0] = y0; fdp[idx1] = y1; }
                    }
                }
            } else {
                for (u32 p = lane; p < npairs; p += 32u) {
                    float c, sn;
                    w12_23_rope_cs_(p, mrope_used, is_imrope, pos_t, pos_h, pos_w, pos_e,
                        s0, s1, s2, sec_w, sect_dims, m_sect, sh_sect, log2_ts, freq_scale, ext_factor, mscale, corr0, inv_corr, sin_sign, freq, &c, &sn);
                    u32 idx0 = (mode == 0u) ? (n_offs + 2u * p) : (n_offs + p);
                    u32 idx1 = (mode == 0u) ? (idx0 + 1u) : (idx0 + npairs);
                    float x0 = my_lds[idx0], x1 = my_lds[idx1];
                    float y0 = x0 * c - x1 * sn, y1 = x0 * sn + x1 * c;
                    if (use_kv) { kdp[idx0] = f32_to_fp16(y0); kdp[idx1] = f32_to_fp16(y1); }
                    else        { fdp[idx0] = y0; fdp[idx1] = y1; }
                }
            }
            if (n_offs > 0u || n_offs + n_dims < ne0) {
                for (u32 idx = lane; idx < ne0; idx += 32u) {
                    if (idx < n_offs || idx >= n_offs + n_dims) {
                        float v = my_lds[idx];
                        if (use_kv) kdp[idx] = f32_to_fp16(v); else fdp[idx] = v;
                    }
                }
            }
            WAVE_LDS_SYNC();
        }
        return;
    }

    // use_lds == 0: Register-direct hot path
    const bool has_hi = (n4 > 32u), act0 = (lane < n4), act1 = (lane + 32u < n4);
    const bool w_bcast = has_w && (w_nb1 == 0u && w_nb2 == 0u && w_nb3 == 0u);
    f32x4 w0_c = (w_bcast && act0) ? ((const __attribute__((address_space(1))) f32x4 *)w)[lane] : (f32x4){1,1,1,1};
    f32x4 w1_c = (w_bcast && act1) ? ((const __attribute__((address_space(1))) f32x4 *)w)[lane + 32u] : (f32x4){1,1,1,1};
    if (!do_rope) {
        for (u32 i1 = h0; i1 < h1; ++i1) {
            const __attribute__((address_space(1))) f32x4 * sp = (const __attribute__((address_space(1))) f32x4 *)(src_tok + (u64)i1 * s_nb1);
            f32x4 v0 = act0 ? w12_23_ld_f32x4_rt_(sp + lane) : (f32x4){0,0,0,0};
            f32x4 v1 = act1 ? w12_23_ld_f32x4_rt_(sp + lane + 32u) : (f32x4){0,0,0,0};
            float scale = do_norm ? fast_rsqrtf_(w12_23_warp_sum_dpp_(v0[0]*v0[0]+v0[1]*v0[1]+v0[2]*v0[2]+v0[3]*v0[3]+v1[0]*v1[0]+v1[1]*v1[1]+v1[2]*v1[2]+v1[3]*v1[3]) * inv_ne0 + eps) : 1.0f;
            f32x4 r0 = v0 * scale, r1 = v1 * scale;
            if (has_w) {
                r0 *= w_bcast ? w0_c : (act0 ? ((const __attribute__((address_space(1))) f32x4 *)(w_tok + (u64)i1 * w_nb1))[lane] : (f32x4){1,1,1,1});
                r1 *= w_bcast ? w1_c : (act1 ? ((const __attribute__((address_space(1))) f32x4 *)(w_tok + (u64)i1 * w_nb1))[lane + 32u] : (f32x4){1,1,1,1});
            }
            if (use_kv) {
                __attribute__((address_space(1))) u16 * kdp = kv_tok + (u64)i1 * ne0;
                if (act0) w12_23_store_f16x4_(kdp, lane, r0, kv_al8);
                if (has_hi && act1) w12_23_store_f16x4_(kdp, lane + 32u, r1, kv_al8);
            } else {
                __attribute__((address_space(1))) f32x4 * fdp = (__attribute__((address_space(1))) f32x4 *)(dst_tok + (u64)i1 * d_nb1);
                if (act0) w12_23_st_f32x4_rt_(r0, fdp + lane);
                if (has_hi && act1) w12_23_st_f32x4_rt_(r1, fdp + lane + 32u);
            }
        }
        return;
    }
    if (mode == 0u) {
        float ca=1.0f,sa=0.0f,cb=1.0f,sb_=0.0f,cc=1.0f,sc=0.0f,cd=1.0f,sd=0.0f;
        const u32 pa = lane * 2u;
        if (pa < npairs) w12_23_rope_cs_(pa, mrope_used, is_imrope, pos_t, pos_h, pos_w, pos_e, s0, s1, s2, sec_w, sect_dims, m_sect, sh_sect, log2_ts, freq_scale, ext_factor, mscale, corr0, inv_corr, sin_sign, freq, &ca, &sa);
        if (pa+1u < npairs) w12_23_rope_cs_(pa+1u, mrope_used, is_imrope, pos_t, pos_h, pos_w, pos_e, s0, s1, s2, sec_w, sect_dims, m_sect, sh_sect, log2_ts, freq_scale, ext_factor, mscale, corr0, inv_corr, sin_sign, freq, &cb, &sb_);
        if (has_hi) {
            const u32 pc = 64u + lane * 2u;
            if (pc < npairs) w12_23_rope_cs_(pc, mrope_used, is_imrope, pos_t, pos_h, pos_w, pos_e, s0, s1, s2, sec_w, sect_dims, m_sect, sh_sect, log2_ts, freq_scale, ext_factor, mscale, corr0, inv_corr, sin_sign, freq, &cc, &sc);
            if (pc+1u < npairs) w12_23_rope_cs_(pc+1u, mrope_used, is_imrope, pos_t, pos_h, pos_w, pos_e, s0, s1, s2, sec_w, sect_dims, m_sect, sh_sect, log2_ts, freq_scale, ext_factor, mscale, corr0, inv_corr, sin_sign, freq, &cd, &sd);
        }
        for (u32 i1 = h0; i1 < h1; ++i1) {
            const __attribute__((address_space(1))) f32x4 * sp = (const __attribute__((address_space(1))) f32x4 *)(src_tok + (u64)i1 * s_nb1);
            f32x4 v0 = act0 ? w12_23_ld_f32x4_rt_(sp + lane) : (f32x4){0,0,0,0};
            f32x4 v1 = act1 ? w12_23_ld_f32x4_rt_(sp + lane + 32u) : (f32x4){0,0,0,0};
            float scale = do_norm ? fast_rsqrtf_(w12_23_warp_sum_dpp_(v0[0]*v0[0]+v0[1]*v0[1]+v0[2]*v0[2]+v0[3]*v0[3]+v1[0]*v1[0]+v1[1]*v1[1]+v1[2]*v1[2]+v1[3]*v1[3]) * inv_ne0 + eps) : 1.0f;
            f32x4 r0 = v0 * scale;
            if (has_w) r0 *= w_bcast ? w0_c : (act0 ? ((const __attribute__((address_space(1))) f32x4 *)(w_tok + (u64)i1 * w_nb1))[lane] : (f32x4){1,1,1,1});
            f32x4 y0 = (f32x4){r0[0]*ca - r0[1]*sa, r0[0]*sa + r0[1]*ca, r0[2]*cb - r0[3]*sb_, r0[2]*sb_ + r0[3]*cb};
            if (use_kv) { if (act0) w12_23_store_f16x4_(kv_tok + (u64)i1 * ne0, lane, y0, kv_al8); }
            else        { if (act0) w12_23_st_f32x4_rt_(y0, (__attribute__((address_space(1))) f32x4 *)(dst_tok + (u64)i1 * d_nb1) + lane); }
            if (has_hi) {
                f32x4 r1 = v1 * scale;
                if (has_w) r1 *= w_bcast ? w1_c : (act1 ? ((const __attribute__((address_space(1))) f32x4 *)(w_tok + (u64)i1 * w_nb1))[lane + 32u] : (f32x4){1,1,1,1});
                f32x4 y1 = (f32x4){r1[0]*cc - r1[1]*sc, r1[0]*sc + r1[1]*cc, r1[2]*cd - r1[3]*sd, r1[2]*sd + r1[3]*cd};
                if (use_kv) { if (act1) w12_23_store_f16x4_(kv_tok + (u64)i1 * ne0, lane + 32u, y1, kv_al8); }
                else        { if (act1) w12_23_st_f32x4_rt_(y1, (__attribute__((address_space(1))) f32x4 *)(dst_tok + (u64)i1 * d_nb1) + lane + 32u); }
            }
        }
        return;
    }
    if (npairs == 128u) {
        float c0, s0_, c1, s1_, c2, s2_, c3, s3_;
        const u32 p0 = lane * 4u;
        w12_23_rope_cs_(p0+0u, mrope_used, is_imrope, pos_t, pos_h, pos_w, pos_e, s0, s1, s2, sec_w, sect_dims, m_sect, sh_sect, log2_ts, freq_scale, ext_factor, mscale, corr0, inv_corr, sin_sign, freq, &c0, &s0_);
        w12_23_rope_cs_(p0+1u, mrope_used, is_imrope, pos_t, pos_h, pos_w, pos_e, s0, s1, s2, sec_w, sect_dims, m_sect, sh_sect, log2_ts, freq_scale, ext_factor, mscale, corr0, inv_corr, sin_sign, freq, &c1, &s1_);
        w12_23_rope_cs_(p0+2u, mrope_used, is_imrope, pos_t, pos_h, pos_w, pos_e, s0, s1, s2, sec_w, sect_dims, m_sect, sh_sect, log2_ts, freq_scale, ext_factor, mscale, corr0, inv_corr, sin_sign, freq, &c2, &s2_);
        w12_23_rope_cs_(p0+3u, mrope_used, is_imrope, pos_t, pos_h, pos_w, pos_e, s0, s1, s2, sec_w, sect_dims, m_sect, sh_sect, log2_ts, freq_scale, ext_factor, mscale, corr0, inv_corr, sin_sign, freq, &c3, &s3_);
        for (u32 i1 = h0; i1 < h1; ++i1) {
            const __attribute__((address_space(1))) f32x4 * sp = (const __attribute__((address_space(1))) f32x4 *)(src_tok + (u64)i1 * s_nb1);
            f32x4 v0 = w12_23_ld_f32x4_rt_(sp + lane), v1 = w12_23_ld_f32x4_rt_(sp + lane + 32u);
            float scale = do_norm ? fast_rsqrtf_(w12_23_warp_sum_dpp_(v0[0]*v0[0]+v0[1]*v0[1]+v0[2]*v0[2]+v0[3]*v0[3]+v1[0]*v1[0]+v1[1]*v1[1]+v1[2]*v1[2]+v1[3]*v1[3]) * inv_ne0 + eps) : 1.0f;
            f32x4 r0 = v0 * scale, r1 = v1 * scale;
            if (has_w) {
                r0 *= w_bcast ? w0_c : ((const __attribute__((address_space(1))) f32x4 *)(w_tok + (u64)i1 * w_nb1))[lane];
                r1 *= w_bcast ? w1_c : ((const __attribute__((address_space(1))) f32x4 *)(w_tok + (u64)i1 * w_nb1))[lane + 32u];
            }
            f32x4 y0 = {r0[0]*c0 - r1[0]*s0_, r0[1]*c1 - r1[1]*s1_, r0[2]*c2 - r1[2]*s2_, r0[3]*c3 - r1[3]*s3_};
            f32x4 y1 = {r0[0]*s0_ + r1[0]*c0, r0[1]*s1_ + r1[1]*c1, r0[2]*s2_ + r1[2]*c2, r0[3]*s3_ + r1[3]*c3};
            if (use_kv) {
                __attribute__((address_space(1))) u16 * kdp = kv_tok + (u64)i1 * ne0;
                w12_23_store_f16x4_(kdp, lane, y0, kv_al8); w12_23_store_f16x4_(kdp, lane + 32u, y1, kv_al8);
            } else {
                __attribute__((address_space(1))) f32x4 * fdp = (__attribute__((address_space(1))) f32x4 *)(dst_tok + (u64)i1 * d_nb1);
                w12_23_st_f32x4_rt_(y0, fdp + lane); w12_23_st_f32x4_rt_(y1, fdp + lane + 32u);
            }
        }
        return;
    }
    const u32 half_lanes = npairs >> 2, peer_lane = lane ^ half_lanes;
    const bool in_rot = (lane < (half_lanes * 2u)), is_hi_rot = ((lane & half_lanes) != 0u);
    float c0=1.0f,s0_=0.0f,c1=1.0f,s1_=0.0f,c2=1.0f,s2_=0.0f,c3=1.0f,s3_=0.0f;
    if (in_rot) {
        const u32 p0 = (lane & (half_lanes - 1u)) * 4u;
        w12_23_rope_cs_(p0+0u, mrope_used, is_imrope, pos_t, pos_h, pos_w, pos_e, s0, s1, s2, sec_w, sect_dims, m_sect, sh_sect, log2_ts, freq_scale, ext_factor, mscale, corr0, inv_corr, sin_sign, freq, &c0, &s0_);
        w12_23_rope_cs_(p0+1u, mrope_used, is_imrope, pos_t, pos_h, pos_w, pos_e, s0, s1, s2, sec_w, sect_dims, m_sect, sh_sect, log2_ts, freq_scale, ext_factor, mscale, corr0, inv_corr, sin_sign, freq, &c1, &s1_);
        w12_23_rope_cs_(p0+2u, mrope_used, is_imrope, pos_t, pos_h, pos_w, pos_e, s0, s1, s2, sec_w, sect_dims, m_sect, sh_sect, log2_ts, freq_scale, ext_factor, mscale, corr0, inv_corr, sin_sign, freq, &c2, &s2_);
        w12_23_rope_cs_(p0+3u, mrope_used, is_imrope, pos_t, pos_h, pos_w, pos_e, s0, s1, s2, sec_w, sect_dims, m_sect, sh_sect, log2_ts, freq_scale, ext_factor, mscale, corr0, inv_corr, sin_sign, freq, &c3, &s3_);
    }
    for (u32 i1 = h0; i1 < h1; ++i1) {
        const __attribute__((address_space(1))) f32x4 * sp = (const __attribute__((address_space(1))) f32x4 *)(src_tok + (u64)i1 * s_nb1);
        f32x4 v0 = act0 ? w12_23_ld_f32x4_rt_(sp + lane) : (f32x4){0,0,0,0};
        f32x4 v1 = act1 ? w12_23_ld_f32x4_rt_(sp + lane + 32u) : (f32x4){0,0,0,0};
        float scale = do_norm ? fast_rsqrtf_(w12_23_warp_sum_dpp_(v0[0]*v0[0]+v0[1]*v0[1]+v0[2]*v0[2]+v0[3]*v0[3]+v1[0]*v1[0]+v1[1]*v1[1]+v1[2]*v1[2]+v1[3]*v1[3]) * inv_ne0 + eps) : 1.0f;
        f32x4 r0 = v0 * scale;
        if (has_w) r0 *= w_bcast ? w0_c : (act0 ? ((const __attribute__((address_space(1))) f32x4 *)(w_tok + (u64)i1 * w_nb1))[lane] : (f32x4){1,1,1,1});
        f32x4 pr = w12_23_shfl_f32x4_(r0, peer_lane);
        f32x4 y0 = r0;
        if (in_rot) {
            y0 = (!is_hi_rot)
                ? (f32x4){r0[0]*c0 - pr[0]*s0_, r0[1]*c1 - pr[1]*s1_, r0[2]*c2 - pr[2]*s2_, r0[3]*c3 - pr[3]*s3_}
                : (f32x4){pr[0]*s0_ + r0[0]*c0, pr[1]*s1_ + r0[1]*c1, pr[2]*s2_ + r0[2]*c2, pr[3]*s3_ + r0[3]*c3};
        }
        if (use_kv) {
            __attribute__((address_space(1))) u16 * kdp = kv_tok + (u64)i1 * ne0;
            if (act0) w12_23_store_f16x4_(kdp, lane, y0, kv_al8);
            if (act1) {
                f32x4 r1 = v1 * scale;
                if (has_w) r1 *= w_bcast ? w1_c : ((const __attribute__((address_space(1))) f32x4 *)(w_tok + (u64)i1 * w_nb1))[lane + 32u];
                w12_23_store_f16x4_(kdp, lane + 32u, r1, kv_al8);
            }
        } else {
            __attribute__((address_space(1))) f32x4 * fdp = (__attribute__((address_space(1))) f32x4 *)(dst_tok + (u64)i1 * d_nb1);
            if (act0) w12_23_st_f32x4_rt_(y0, fdp + lane);
            if (act1) {
                f32x4 r1 = v1 * scale;
                if (has_w) r1 *= w_bcast ? w1_c : ((const __attribute__((address_space(1))) f32x4 *)(w_tok + (u64)i1 * w_nb1))[lane + 32u];
                w12_23_st_f32x4_rt_(r1, fdp + lane + 32u);
            }
        }
    }
""", attrs="amdgpu_flat_work_group_size(32, 128)"))

    return out


# ---------------------------------------------------------------------------
# Wave-13F: k_glu_f32_v4_flat (2->1), k_elem_chain_f32_v4 (2->1), k_softmax_small_f32 (4->1)
# ---------------------------------------------------------------------------

def emit_w13f_elem_replay_kernels():
    out = []

    out.append(r"""
typedef const __attribute__((address_space(1))) u8 * w13f_cptr_t;
typedef __attribute__((address_space(1))) u8 * w13f_ptr_t;

static inline float w13f_gelu_fast_(float x) {
    float u = -1.5957691216057308f * x * (1.0f + 0.044715f * x * x);
    return x * fast_rcpf_(1.0f + fast_expf_(u));
}
static inline float w13f_tanh_fast_(float x) {
    float a = fabsf(x), e = fast_expf_(-2.0f * a), t = (1.0f - e) * fast_rcpf_(1.0f + e);
    return x < 0.0f ? -t : t;
}
static inline f32x4 w13f_glu_v4_(f32x4 vx, f32x4 vg, u32 glu_op, float alpha, float limit) {
    if (glu_op == 2u) {
        return (f32x4){
            vx[0] * fast_rcpf_(1.0f + fast_expf_(-vx[0])) * vg[0],
            vx[1] * fast_rcpf_(1.0f + fast_expf_(-vx[1])) * vg[1],
            vx[2] * fast_rcpf_(1.0f + fast_expf_(-vx[2])) * vg[2],
            vx[3] * fast_rcpf_(1.0f + fast_expf_(-vx[3])) * vg[3]};
    }
    if (glu_op == 1u) {
        return (f32x4){
            w13f_gelu_fast_(vx[0]) * vg[0], w13f_gelu_fast_(vx[1]) * vg[1],
            w13f_gelu_fast_(vx[2]) * vg[2], w13f_gelu_fast_(vx[3]) * vg[3]};
    }
    if (glu_op == 3u) {
        float x0 = fminf_(vx[0], limit), y0 = fclamp_(vg[0], -limit, limit);
        float x1 = fminf_(vx[1], limit), y1 = fclamp_(vg[1], -limit, limit);
        float x2 = fminf_(vx[2], limit), y2 = fclamp_(vg[2], -limit, limit);
        float x3 = fminf_(vx[3], limit), y3 = fclamp_(vg[3], -limit, limit);
        return (f32x4){
            x0 * fast_rcpf_(1.0f + fast_expf_(-alpha * x0)) * (y0 + 1.0f),
            x1 * fast_rcpf_(1.0f + fast_expf_(-alpha * x1)) * (y1 + 1.0f),
            x2 * fast_rcpf_(1.0f + fast_expf_(-alpha * x2)) * (y2 + 1.0f),
            x3 * fast_rcpf_(1.0f + fast_expf_(-alpha * x3)) * (y3 + 1.0f)};
    }
    return (f32x4){
        glu_eval_(vx[0], vg[0], glu_op, alpha, limit), glu_eval_(vx[1], vg[1], glu_op, alpha, limit),
        glu_eval_(vx[2], vg[2], glu_op, alpha, limit), glu_eval_(vx[3], vg[3], glu_op, alpha, limit)};
}
static inline f32x4 w13f_apply_v4_(u32 op, f32x4 v, float p0, float p1) {
    switch (op) {
        case 1u:  return v * p0 + p1;
        case 2u:  return (f32x4){fminf_(fmaxf_(v[0],p0),p1), fminf_(fmaxf_(v[1],p0),p1), fminf_(fmaxf_(v[2],p0),p1), fminf_(fmaxf_(v[3],p0),p1)};
        case 3u:  return v * v;
        case 4u:  return (f32x4){sqrtf(v[0]), sqrtf(v[1]), sqrtf(v[2]), sqrtf(v[3])};
        case 5u:  return (f32x4){v[0]>0.0f?v[0]:0.0f, v[1]>0.0f?v[1]:0.0f, v[2]>0.0f?v[2]:0.0f, v[3]>0.0f?v[3]:0.0f};
        case 6u:  return (f32x4){v[0]*fast_rcpf_(1.0f+fast_expf_(-v[0])), v[1]*fast_rcpf_(1.0f+fast_expf_(-v[1])), v[2]*fast_rcpf_(1.0f+fast_expf_(-v[2])), v[3]*fast_rcpf_(1.0f+fast_expf_(-v[3]))};
        case 7u:  return (f32x4){fast_rcpf_(1.0f+fast_expf_(-v[0])), fast_rcpf_(1.0f+fast_expf_(-v[1])), fast_rcpf_(1.0f+fast_expf_(-v[2])), fast_rcpf_(1.0f+fast_expf_(-v[3]))};
        case 8u:  return (f32x4){w13f_tanh_fast_(v[0]), w13f_tanh_fast_(v[1]), w13f_tanh_fast_(v[2]), w13f_tanh_fast_(v[3])};
        case 9u:  return (f32x4){fast_expf_(v[0]), fast_expf_(v[1]), fast_expf_(v[2]), fast_expf_(v[3])};
        case 10u: return (f32x4){w13f_gelu_fast_(v[0]), w13f_gelu_fast_(v[1]), w13f_gelu_fast_(v[2]), w13f_gelu_fast_(v[3])};
        case 11u: return (f32x4){gelu_erf_f32_(v[0]), gelu_erf_f32_(v[1]), gelu_erf_f32_(v[2]), gelu_erf_f32_(v[3])};
        case 12u: return (f32x4){v[0]*fast_rcpf_(1.0f+fast_expf_(-1.702f*v[0])), v[1]*fast_rcpf_(1.0f+fast_expf_(-1.702f*v[1])), v[2]*fast_rcpf_(1.0f+fast_expf_(-1.702f*v[2])), v[3]*fast_rcpf_(1.0f+fast_expf_(-1.702f*v[3]))};
        case 13u: return (f32x4){softplusf_(v[0]), softplusf_(v[1]), softplusf_(v[2]), softplusf_(v[3])};
        case 14u: return -v;
        case 15u: return (f32x4){fabsf(v[0]), fabsf(v[1]), fabsf(v[2]), fabsf(v[3])};
        case 16u: return (f32x4){v[0]>0.0f?v[0]:v[0]*p0, v[1]>0.0f?v[1]:v[1]*p0, v[2]>0.0f?v[2]:v[2]*p0, v[3]>0.0f?v[3]:v[3]*p0};
        default:  return v;
    }
}
static inline float w13f_quad_max_dpp_(float v) {
    float t, m;
    __asm__("v_max_f32_dpp %0, %1, %1 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf" : "=v"(t) : "v"(v));
    __asm__("v_max_f32_dpp %0, %1, %1 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf" : "=v"(m) : "v"(t));
    return m;
}
static inline float w13f_quad_sum_dpp_(float v) {
    float t, s;
    __asm__("v_add_f32_dpp %0, %1, %1 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf" : "=v"(t) : "v"(v));
    __asm__("v_add_f32_dpp %0, %1, %1 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf" : "=v"(s) : "v"(t));
    return s;
}
static inline float w13f_sub8_max_dpp_(float v, u32 lane) {
    float m4 = w13f_quad_max_dpp_(v);
    union { float f; u32 u; } a, b; a.f = m4;
    b.u = (u32)__builtin_amdgcn_ds_bpermute((int)((lane ^ 4u) * 4u), (int)a.u);
    return (a.f > b.f) ? a.f : b.f;
}
static inline float w13f_sub8_sum_dpp_(float v, u32 lane) {
    float s4 = w13f_quad_sum_dpp_(v);
    union { float f; u32 u; } a, b; a.f = s4;
    b.u = (u32)__builtin_amdgcn_ds_bpermute((int)((lane ^ 4u) * 4u), (int)a.u);
    return a.f + b.f;
}
""")

    # 1. FLAGSHIP HOT LOOP: k_glu_f32_v4_flat (mode 0 = 1D flat [total4], mode 1 = 2D strided [n4=(u32)total4])
    out.append(emit_kernel("k_glu_f32_v4_flat",
        ["w13f_cptr_t a", "w13f_cptr_t b", "w13f_ptr_t dst",
         "u64 total4", "u32 glu_op", "u32 swapped", "u32 split",
         "float alpha", "float limit",
         "u32 ne1", "u32 ne2", "u32 ne3",
         "u32 m_ne1", "u32 sh_ne1", "u32 m_ne2", "u32 sh_ne2",
         "u64 a_nb1", "u64 a_nb2", "u64 a_nb3",
         "u64 b_nb1", "u64 b_nb2", "u64 b_nb3",
         "u64 d_nb1", "u64 d_nb2", "u64 d_nb3",
         "u32 mode", "u32 kfd_slc"], r"""
    if (mode == 0u) {
        const __attribute__((address_space(1))) f32x4 * ap = (const __attribute__((address_space(1))) f32x4 *)a;
        const __attribute__((address_space(1))) f32x4 * bp = (const __attribute__((address_space(1))) f32x4 *)b;
        __attribute__((address_space(1))) f32x4 * dp       = (__attribute__((address_space(1))) f32x4 *)dst;
        const u64 c0 = (u64)WG_X() * 512u + LID_X(), c1 = c0 + 256u;
        if (c1 < total4) {
            f32x4 x0 = w12_23_ld_f32x4_rt_(ap + c0), g0 = w12_23_ld_f32x4_rt_(bp + c0);
            f32x4 x1 = w12_23_ld_f32x4_rt_(ap + c1), g1 = w12_23_ld_f32x4_rt_(bp + c1);
            w12_23_st_f32x4_rt_(w13f_glu_v4_(x0, g0, glu_op, alpha, limit), dp + c0);
            w12_23_st_f32x4_rt_(w13f_glu_v4_(x1, g1, glu_op, alpha, limit), dp + c1);
        } else if (c0 < total4) {
            w12_23_st_f32x4_rt_(w13f_glu_v4_(w12_23_ld_f32x4_rt_(ap + c0), w12_23_ld_f32x4_rt_(bp + c0), glu_op, alpha, limit), dp + c0);
        }
        return;
    }
    const u32 n4 = (u32)total4;
    const u32 col = WG_X() * 256u + LID_X(), row = WG_Y(), rows = ne1 * ne2 * ne3;
    if (col >= n4 || row >= rows) return;
    u32 r1, r2, r3;
    u32 tmp = w12_23_divmod_u32_(row, ne1, m_ne1, sh_ne1, &r1);
    r3      = w12_23_divmod_u32_(tmp, ne2, m_ne2, sh_ne2, &r2);
    const u64 a_off = (u64)r1 * a_nb1 + (u64)r2 * a_nb2 + (u64)r3 * a_nb3;
    const u64 b_off = split ? ((u64)r1 * b_nb1 + (u64)r2 * b_nb2 + (u64)r3 * b_nb3) : a_off;
    const u64 d_off = (u64)r1 * d_nb1 + (u64)r2 * d_nb2 + (u64)r3 * d_nb3;
    const u64 half_b = (u64)n4 * 16u;
    const __attribute__((address_space(1))) f32x4 * ap = (const __attribute__((address_space(1))) f32x4 *)(split ? (a + a_off) : (a + a_off + (swapped ? half_b : 0u)));
    const __attribute__((address_space(1))) f32x4 * bp = (const __attribute__((address_space(1))) f32x4 *)(split ? (b + b_off) : (a + a_off + (swapped ? 0u : half_b)));
    __attribute__((address_space(1))) f32x4 * dp       = (__attribute__((address_space(1))) f32x4 *)(dst + d_off);
    w12_23_st_f32x4_rt_(w13f_glu_v4_(w12_23_ld_f32x4_rt_(ap + col), w12_23_ld_f32x4_rt_(bp + col), glu_op, alpha, limit), dp + col);
""", attrs="amdgpu_flat_work_group_size(256, 256)"))

    # 2. k_elem_chain_f32_v4 (is_64=0: 256t x2, is_64=1: 64t x1)
    out.append(emit_kernel("k_elem_chain_f32_v4",
        ["w13f_cptr_t a", "w13f_ptr_t dst", "u64 ops_packed", "u32 n4", "u32 n_stages",
         "float p0_0", "float p1_0", "float p0_1", "float p1_1",
         "float p0_2", "float p1_2", "float p0_3", "float p1_3",
         "float p0_4", "float p1_4", "float p0_5", "float p1_5",
         "u32 is_64", "u32 kfd_slc"], r"""
    const __attribute__((address_space(1))) f32x4 * ap = (const __attribute__((address_space(1))) f32x4 *)a;
    __attribute__((address_space(1))) f32x4 * dp       = (__attribute__((address_space(1))) f32x4 *)dst;
    if (is_64 != 0u) {
        const u32 c0 = WG_X() * 64u + LID_X();
        if (c0 >= n4) return;
        f32x4 v0 = ap[c0];
        #pragma clang loop unroll(disable)
        for (u32 st = 0u; st < n_stages; ++st) {
            const u32 op = (u32)((ops_packed >> (st * 8u)) & 0xffULL);
            const float p0 = (st==0u)?p0_0:(st==1u)?p0_1:(st==2u)?p0_2:(st==3u)?p0_3:(st==4u)?p0_4:p0_5;
            const float p1 = (st==0u)?p1_0:(st==1u)?p1_1:(st==2u)?p1_2:(st==3u)?p1_3:(st==4u)?p1_4:p1_5;
            v0 = w13f_apply_v4_(op, v0, p0, p1);
        }
        dp[c0] = v0;
        return;
    }
    const u32 c0 = WG_X() * 512u + LID_X(), c1 = c0 + 256u;
    if (c0 >= n4) return;
    const bool has1 = (c1 < n4);
    f32x4 v0 = w12_23_ld_f32x4_rt_(ap + c0);
    f32x4 v1 = has1 ? w12_23_ld_f32x4_rt_(ap + c1) : (f32x4){0,0,0,0};
    #pragma clang loop unroll(disable)
    for (u32 st = 0u; st < n_stages; ++st) {
        const u32 op = (u32)((ops_packed >> (st * 8u)) & 0xffULL);
        const float p0 = (st==0u)?p0_0:(st==1u)?p0_1:(st==2u)?p0_2:(st==3u)?p0_3:(st==4u)?p0_4:p0_5;
        const float p1 = (st==0u)?p1_0:(st==1u)?p1_1:(st==2u)?p1_2:(st==3u)?p1_3:(st==4u)?p1_4:p1_5;
        v0 = w13f_apply_v4_(op, v0, p0, p1);
        if (has1) v1 = w13f_apply_v4_(op, v1, p0, p1);
    }
    w12_23_st_f32x4_rt_(v0, dp + c0);
    if (has1) w12_23_st_f32x4_rt_(v1, dp + c1);
""", attrs="amdgpu_flat_work_group_size(64, 256)"))

    # 3. k_softmax_small_f32 (4 -> 1: mode 0=sub4 [wg32], 1=sub8 [wg32], 2=w32_1w [wg32], 3=w32_4w [wg128])
    sm_small_params = [
        "w13f_cptr_t a", "w13f_cptr_t mask", "const __attribute__((address_space(1))) float * sinks", "w13f_ptr_t dst",
        "u32 ne0", "u32 ne1", "u32 ne2", "u32 ne3",
        "u32 mask_type", "u32 mask_ne2", "u32 mask_ne3", "u32 n_head_log2",
        "float scale", "float max_bias",
        "u64 a_nb1", "u64 a_nb2", "u64 a_nb3",
        "u64 m_nb1", "u64 m_nb2", "u64 m_nb3",
        "u64 d_nb1", "u64 d_nb2", "u64 d_nb3",
        "u32 m_ne1", "u32 sh_ne1", "u32 m_ne2", "u32 sh_ne2",
        "u32 m_mne2", "u32 sh_mne2", "u32 m_mne3", "u32 sh_mne3",
        "u32 mode"]
    out.append(emit_kernel("k_softmax_small_f32", sm_small_params, r"""
    const u32 tid  = LID_X(), lane = tid & 31u;
    const u32 rows = ne1 * ne2 * ne3;
    const u32 row  = (mode == 0u) ? (WG_X() * 8u + (lane >> 2))
                   : (mode == 1u) ? (WG_X() * 4u + (lane >> 3))
                   : (mode == 2u) ? WG_X()
                   : (WG_X() * 4u + (tid >> 5));
    if (row >= rows) return;
    u32 i1, i2, i3;
    u32 tmp = w12_23_divmod_u32_(row, ne1, m_ne1, sh_ne1, &i1);
    i3      = w12_23_divmod_u32_(tmp, ne2, m_ne2, sh_ne2, &i2);
    const __attribute__((address_space(1))) float * ap = (const __attribute__((address_space(1))) float *)(a + (u64)i1 * a_nb1 + (u64)i2 * a_nb2 + (u64)i3 * a_nb3);
    __attribute__((address_space(1))) float * dp       = (__attribute__((address_space(1))) float *)(dst + (u64)i1 * d_nb1 + (u64)i2 * d_nb2 + (u64)i3 * d_nb3);
    w13f_cptr_t mp = 0;
    if (mask) {
        u32 mi2 = w12_23_mod_u32_(i2, mask_ne2, m_mne2, sh_mne2);
        u32 mi3 = w12_23_mod_u32_(i3, mask_ne3, m_mne3, sh_mne3);
        mp = mask + (u64)i1 * m_nb1 + (u64)mi2 * m_nb2 + (u64)mi3 * m_nb3;
    }
    float slope = 1.0f;
    if (max_bias > 0.0f) {
        float e = -max_bias / (float)n_head_log2;
        slope = (i2 < n_head_log2) ? exp2f(e * (float)(i2 + 1u)) : exp2f(e * 0.5f * (float)(2u * (i2 - n_head_log2) + 1u));
    }
    const float sc_l2 = scale * 1.4426950408889634f;
    const float sl_l2 = slope * 1.4426950408889634f;
    const float sink  = sinks ? (sinks[i2] * 1.4426950408889634f) : neg_inf_f();

    if (mode == 0u || mode == 1u) {
        const u32 j = (mode == 0u) ? (lane & 3u) : (lane & 7u);
        float v = neg_inf_f();
        if (j < ne0) {
            v = ap[j] * sc_l2;
            if (mp) v += sl_l2 * ((mask_type == 1u) ? fp16_to_f32(*(const __attribute__((address_space(1))) u16 *)(mp + (u64)j * 2u))
                                                    : *(const __attribute__((address_space(1))) float *)(mp + (u64)j * 4u));
        }
        float mx = (mode == 0u) ? w13f_quad_max_dpp_(v) : w13f_sub8_max_dpp_(v, lane);
        if (sinks && sink > mx) mx = sink;
        float e = (j < ne0 && v != neg_inf_f()) ? exp2f_hw_(v - mx) : 0.0f;
        float sum = (mode == 0u) ? w13f_quad_sum_dpp_(e) : w13f_sub8_sum_dpp_(e, lane);
        if (sinks && sink != neg_inf_f()) sum += exp2f_hw_(sink - mx);
        float inv = (sum == 0.0f) ? 0.0f : fast_rcpf_(sum);
        if (j < ne0) dp[j] = e * inv;
        return;
    }

    if (ne0 <= 32u) {
        float v0 = neg_inf_f();
        if (lane < ne0) {
            v0 = ap[lane] * sc_l2;
            if (mp) v0 += sl_l2 * ((mask_type == 1u) ? fp16_to_f32(*(const __attribute__((address_space(1))) u16 *)(mp + (u64)lane * 2u))
                                                     : *(const __attribute__((address_space(1))) float *)(mp + (u64)lane * 4u));
        }
        float mx = w12_23_warp_max_dpp_(v0);
        if (sinks && sink > mx) mx = sink;
        float e0 = (lane < ne0 && v0 != neg_inf_f()) ? exp2f_hw_(v0 - mx) : 0.0f;
        float sum = w12_23_warp_sum_dpp_(e0);
        if (sinks && sink != neg_inf_f()) sum += exp2f_hw_(sink - mx);
        float inv = (sum == 0.0f) ? 0.0f : fast_rcpf_(sum);
        if (lane < ne0) dp[lane] = e0 * inv;
        return;
    }
    if (ne0 <= 64u) {
        float v0 = ap[lane] * sc_l2, v1 = neg_inf_f();
        const u32 k1 = lane + 32u;
        if (k1 < ne0) v1 = ap[k1] * sc_l2;
        if (mp) {
            if (mask_type == 1u) {
                v0 += sl_l2 * fp16_to_f32(*(const __attribute__((address_space(1))) u16 *)(mp + (u64)lane * 2u));
                if (k1 < ne0) v1 += sl_l2 * fp16_to_f32(*(const __attribute__((address_space(1))) u16 *)(mp + (u64)k1 * 2u));
            } else {
                v0 += sl_l2 * *(const __attribute__((address_space(1))) float *)(mp + (u64)lane * 4u);
                if (k1 < ne0) v1 += sl_l2 * *(const __attribute__((address_space(1))) float *)(mp + (u64)k1 * 4u);
            }
        }
        float mx = w12_23_warp_max_dpp_(fmax_hw_(v0, v1));
        if (sinks && sink > mx) mx = sink;
        float e0 = (v0 != neg_inf_f()) ? exp2f_hw_(v0 - mx) : 0.0f;
        float e1 = (k1 < ne0 && v1 != neg_inf_f()) ? exp2f_hw_(v1 - mx) : 0.0f;
        float sum = w12_23_warp_sum_dpp_(e0 + e1);
        if (sinks && sink != neg_inf_f()) sum += exp2f_hw_(sink - mx);
        float inv = (sum == 0.0f) ? 0.0f : fast_rcpf_(sum);
        dp[lane] = e0 * inv;
        if (k1 < ne0) dp[k1] = e1 * inv;
        return;
    }
    float v0 = ap[lane] * sc_l2, v1 = ap[lane + 32u] * sc_l2, v2 = neg_inf_f(), v3 = neg_inf_f();
    const u32 k2 = lane + 64u, k3 = lane + 96u;
    if (k2 < ne0) v2 = ap[k2] * sc_l2;
    if (k3 < ne0) v3 = ap[k3] * sc_l2;
    if (mp) {
        if (mask_type == 1u) {
            v0 += sl_l2 * fp16_to_f32(*(const __attribute__((address_space(1))) u16 *)(mp + (u64)lane * 2u));
            v1 += sl_l2 * fp16_to_f32(*(const __attribute__((address_space(1))) u16 *)(mp + (u64)(lane + 32u) * 2u));
            if (k2 < ne0) v2 += sl_l2 * fp16_to_f32(*(const __attribute__((address_space(1))) u16 *)(mp + (u64)k2 * 2u));
            if (k3 < ne0) v3 += sl_l2 * fp16_to_f32(*(const __attribute__((address_space(1))) u16 *)(mp + (u64)k3 * 2u));
        } else {
            v0 += sl_l2 * *(const __attribute__((address_space(1))) float *)(mp + (u64)lane * 4u);
            v1 += sl_l2 * *(const __attribute__((address_space(1))) float *)(mp + (u64)(lane + 32u) * 4u);
            if (k2 < ne0) v2 += sl_l2 * *(const __attribute__((address_space(1))) float *)(mp + (u64)k2 * 4u);
            if (k3 < ne0) v3 += sl_l2 * *(const __attribute__((address_space(1))) float *)(mp + (u64)k3 * 4u);
        }
    }
    float mx = w12_23_warp_max_dpp_(fmax_hw_(fmax_hw_(v0, v1), fmax_hw_(v2, v3)));
    if (sinks && sink > mx) mx = sink;
    float e0 = (v0 != neg_inf_f()) ? exp2f_hw_(v0 - mx) : 0.0f;
    float e1 = (v1 != neg_inf_f()) ? exp2f_hw_(v1 - mx) : 0.0f;
    float e2 = (k2 < ne0 && v2 != neg_inf_f()) ? exp2f_hw_(v2 - mx) : 0.0f;
    float e3 = (k3 < ne0 && v3 != neg_inf_f()) ? exp2f_hw_(v3 - mx) : 0.0f;
    float sum = w12_23_warp_sum_dpp_((e0 + e1) + (e2 + e3));
    if (sinks && sink != neg_inf_f()) sum += exp2f_hw_(sink - mx);
    float inv = (sum == 0.0f) ? 0.0f : fast_rcpf_(sum);
    dp[lane] = e0 * inv; dp[lane + 32u] = e1 * inv;
    if (k2 < ne0) dp[k2] = e2 * inv;
    if (k3 < ne0) dp[k3] = e3 * inv;
""", attrs="amdgpu_flat_work_group_size(32, 128)"))

    return out
