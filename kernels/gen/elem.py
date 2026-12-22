"""gfx1151 KFD kernel family module: elem."""

from __future__ import annotations

import math
import re
from pathlib import Path

from .common import *  # noqa: F401,F403

# ---------------------------------------------------------------------------
# Basic kernels
# ---------------------------------------------------------------------------

def emit_basic_kernels():
    out = []
    out.append(emit_kernel("k_fill", ["u32 * buf", "u32 value", "u32 n"], """
    u32 i = WG_X() * 256u + LID_X();
    if (i < n) buf[i] = value + i;
"""))
    out.append(emit_kernel("k_inc", ["u32 * buf", "u32 n"], """
    u32 i = WG_X() * 256u + LID_X();
    if (i < n) buf[i] += 1u;
"""))
    out.append(emit_kernel("k_copy_f32", ["const float * a", "float * out", "u32 n"], """
    u32 i = WG_X() * 256u + LID_X();
    if (i < n) out[i] = a[i];
"""))
    out.append(emit_kernel("k_copy_f32_v4", ["const float * a", "float * out", "u32 n"], """
    u64 i = ((u64)WG_X() * 256ull + LID_X()) * 4ull;
    if (i < (u64)n) {
        f32x4 v = *((const f32x4 *) (a + i));
        *((f32x4 *) (out + i)) = v;
    }
"""))
    out.append(emit_kernel("k_scale_f32", ["const float * a", "float * out", "float s", "u32 n"], """
    u64 i = (u64)WG_X() * 256ull + LID_X();
    if (i < (u64)n) out[i] = a[i] * s;
"""))
    out.append(emit_kernel("k_scale_f32_v4", ["const float * a", "float * out", "float s", "u32 n"], """
    u64 i = ((u64)WG_X() * 256ull + LID_X()) * 4ull;
    if (i < (u64)n) {
        f32x4 v = *((const f32x4 *) (a + i));
        v *= s;
        *((f32x4 *) (out + i)) = v;
    }
"""))
    for opname, op in (("add", "+"), ("sub", "-"), ("mul", "*")):
        out.append(emit_kernel(f"k_{opname}_f32",
                               ["const float * a", "const float * b", "float * out", "u32 n"],
                               f"""
    u64 i = (u64)WG_X() * 256ull + LID_X();
    if (i < (u64)n) out[i] = a[i] {op} b[i];
"""))
        out.append(emit_kernel(f"k_{opname}_f32_v4",
                               ["const float * a", "const float * b", "float * out", "u32 n"],
                               f"""
    u64 i = ((u64)WG_X() * 256ull + LID_X()) * 4ull;
    if (i < (u64)n) {{
        f32x4 va = *((const f32x4 *) (a + i));
        f32x4 vb = *((const f32x4 *) (b + i));
        *((f32x4 *) (out + i)) = va {op} vb;
    }}
"""))
    out.append(emit_kernel("k_fill_f32", ["float * out", "float value", "u32 n"], """
    u64 i = (u64)WG_X() * 256ull + LID_X();
    if (i < (u64)n) out[i] = value;
"""))
    out.append(emit_kernel("k_fill_f32_v4", ["float * out", "float value", "u32 n"], """
    u64 i = ((u64)WG_X() * 256ull + LID_X()) * 4ull;
    if (i < (u64)n) {
        f32x4 v = {value, value, value, value};
        *((f32x4 *) (out + i)) = v;
    }
"""))
    out.append(emit_kernel("k_mul_mat_f32_lane0",
                           ["const float * a", "const float * b", "float * c",
                            "u32 n", "u32 m", "u32 k"], """
    if (LID_X() != 0u) return;
    u32 ni = WG_X();
    u32 mi = WG_Y();
    const float * ap = a + (u64) ni * k;
    const float * bp = b + (u64) mi * k;
    float sum = 0.0f;
    for (u32 kk = 0; kk < k; ++kk) sum += ap[kk] * bp[kk];
    c[(u64) mi * n + ni] = sum;
"""))
    out.append(emit_kernel("k_mul_mat_f32",
                           ["const float * a", "const float * b", "float * c",
                            "u32 n", "u32 m", "u32 k"], """
    u32 lane = LID_X();
    u32 ni = WG_X();
    u32 mi = WG_Y();
    const float * ap = a + (u64) ni * k;
    const float * bp = b + (u64) mi * k;
    float sum = 0.0f;
    for (u32 kk = lane; kk < k; kk += 32u) sum += ap[kk] * bp[kk];
    lds_small[lane] = sum;
    BARRIER();
    if (lane == 0u) {
        float total = 0.0f;
        for (u32 i = 0; i < 32u; ++i) total += lds_small[i];
        c[(u64) mi * n + ni] = total;
    }
"""))
    return out

def emit_unary_ops():
    out = []
    # Universal contiguous unary / math / clamp / scale_bias / leaky_relu / xielu (all 30 opcodes via unary_eval_)
    u_params = ["const u8 * a", "u8 * dst", "u32 op",
                "float p0", "float p1", "float p2", "float p3", "u32 n"]
    for tname, ctype, off, _ in FLOAT_TYPES:
        load = "*(const float *) (a + (u64) i * 4u)" if tname == "f32" else \
               ("fp16_to_f32(*(const u16 *) (a + (u64) i * 2u))" if tname == "f16" else
                "bf16_to_f32(*(const u16 *) (a + (u64) i * 2u))")
        store = "*(float *) (dst + (u64) i * 4u) = y;" if tname == "f32" else \
                ("*(u16 *) (dst + (u64) i * 2u) = f32_to_fp16(y);" if tname == "f16" else
                 "*(u16 *) (dst + (u64) i * 2u) = f32_to_bf16(y);")
        out.append(emit_kernel(f"k_unary_contig_{tname}", u_params, f"""
    u64 i = (u64)WG_X() * 256ull + LID_X();
    if (i < (u64)n) {{
        float y;
        if (op == 30u) {{
            y = p0;
        }} else {{
            float x = {load};
            y = unary_eval_(op, x, p0, p1, p2, p3);
        }}
        {store}
    }}
"""))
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

def emit_strided_generic_kernels():
    out = []
    out.append(emit_kernel("k_unary_generic",
        ["const u8 * a", "u8 * dst", "u32 type", "u32 op",
         "float p0", "float p1", "float p2", "float p3",
         "u32 ne0", "u32 ne1", "u32 ne2", "u32 ne3",
         "u64 a_nb0", "u64 a_nb1", "u64 a_nb2", "u64 a_nb3",
         "u64 d_nb0", "u64 d_nb1", "u64 d_nb2", "u64 d_nb3"], """
    u64 i = (u64) WG_X() * 256u + LID_X();
    u64 total = (u64) ne0 * ne1 * ne2 * ne3;
    if (i >= total) return;
    u64 t = i;
    u32 i0 = (u32) (t % ne0); t /= ne0;
    u32 i1 = (u32) (t % ne1); t /= ne1;
    u32 i2 = (u32) (t % ne2); t /= ne2;
    u32 i3 = (u32) t;
    u64 ao = (u64) i0 * a_nb0 + (u64) i1 * a_nb1 + (u64) i2 * a_nb2 + (u64) i3 * a_nb3;
    u64 doff = (u64) i0 * d_nb0 + (u64) i1 * d_nb1 + (u64) i2 * d_nb2 + (u64) i3 * d_nb3;
    float x = load_float_type(a, ao, type);
    float y = unary_eval_(op, x, p0, p1, p2, p3);
    store_float_type(dst, doff, type, y);
"""))
    out.append(emit_kernel("k_copy_raw",
        ["const u8 * src", "u8 * dst", "u32 unit_bytes",
         "u32 s_ne0", "u32 s_ne1", "u32 s_ne2", "u32 s_ne3",
         "u32 d_ne0", "u32 d_ne1", "u32 d_ne2", "u32 d_ne3",
         "u64 s_nb0", "u64 s_nb1", "u64 s_nb2", "u64 s_nb3",
         "u64 d_nb0", "u64 d_nb1", "u64 d_nb2", "u64 d_nb3"], """
    u64 i = (u64) WG_X() * 256u + LID_X();
    u64 total = (u64) s_ne0 * s_ne1 * s_ne2 * s_ne3;
    if (i >= total) return;
    u32 s0, s1, s2, s3, d0, d1, d2, d3;
    if (total <= 0xffffffffull) {
        u32 t = (u32) i;
        s0 = t % s_ne0; t /= s_ne0;
        s1 = t % s_ne1; t /= s_ne1;
        s2 = t % s_ne2; s3 = t / s_ne2;
        t = (u32) i;
        d0 = t % d_ne0; t /= d_ne0;
        d1 = t % d_ne1; t /= d_ne1;
        d2 = t % d_ne2; d3 = t / d_ne2;
    } else {
        u64 t = i;
        s0 = (u32) (t % s_ne0); t /= s_ne0;
        s1 = (u32) (t % s_ne1); t /= s_ne1;
        s2 = (u32) (t % s_ne2); s3 = (u32) (t / s_ne2);
        t = i;
        d0 = (u32) (t % d_ne0); t /= d_ne0;
        d1 = (u32) (t % d_ne1); t /= d_ne1;
        d2 = (u32) (t % d_ne2); d3 = (u32) (t / d_ne2);
    }
    u64 so = (u64) s0 * s_nb0 + (u64) s1 * s_nb1 + (u64) s2 * s_nb2 + (u64) s3 * s_nb3;
    u64 doff = (u64) d0 * d_nb0 + (u64) d1 * d_nb1 + (u64) d2 * d_nb2 + (u64) d3 * d_nb3;
    const u8 * sp = src + so;
    u8 * dp = dst + doff;
    if (unit_bytes == 4u && (((u64) sp | (u64) dp) & 3u) == 0u) {
        *(u32 *) dp = *(const u32 *) sp;
    } else if (unit_bytes == 2u && (((u64) sp | (u64) dp) & 1u) == 0u) {
        *(u16 *) dp = *(const u16 *) sp;
    } else if (unit_bytes == 8u && (((u64) sp | (u64) dp) & 7u) == 0u) {
        *(u64 *) dp = *(const u64 *) sp;
    } else {
        for (u32 b = 0; b < unit_bytes; ++b) dp[b] = sp[b];
    }
"""))
    out.append(emit_kernel("k_unary_strided_f32_v4",
        ["const u8 * a", "u8 * dst", "u32 op", "float p0", "float p1",
         "u32 ne0", "u32 ne1", "u32 ne2", "u32 ne3",
         "u64 a_nb1", "u64 a_nb2", "u64 a_nb3",
         "u64 d_nb1", "u64 d_nb2", "u64 d_nb3"], r"""
    const u32 ne0_4 = ne0 >> 2;
    const u64 total = (u64) ne0_4 * ne1 * ne2 * ne3;
    const u64 gid = (u64) WG_X() * 256u + LID_X();
    if (gid >= total) return;
    u32 i0_4, row;
    if ((ne0_4 & (ne0_4 - 1u)) == 0u) {
        i0_4 = (u32) gid & (ne0_4 - 1u);
        row  = (u32) (gid >> __builtin_ctz(ne0_4));
    } else {
        i0_4 = (u32) (gid % ne0_4);
        row  = (u32) (gid / ne0_4);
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
        else r[c] = x;
    }
    ((f32x4 *)(dst + (u64)i1 * d_nb1 + (u64)i2 * d_nb2 + (u64)i3 * d_nb3))[i0_4] = r;
"""))
    out.append(emit_kernel("k_saxpy",
        ["const float * x", "const float * y", "float * dst", "float a", "u32 n"], r"""
    u32 i = WG_X() * 256u + LID_X();
    if (i < n) dst[i] = a * x[i] + y[i];
"""))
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
    for es, ctype in ((4, "u32"), (2, "u16")):
        out.append(emit_kernel(f"k_copy_contig0_{ctype}",
            ["const u8 * src", "u8 * dst",
             "u32 ne0", "u32 ne1", "u32 ne2", "u32 ne3",
             "u64 s_nb1", "u64 s_nb2", "u64 s_nb3",
             "u64 d_nb1", "u64 d_nb2", "u64 d_nb3"], f"""
    u32 col = WG_X() * 256u + LID_X();
    u32 row = WG_Y();
    if (col >= ne0) return;
    u32 i1 = row % ne1;
    u32 rt = row / ne1;
    u32 i2 = rt % ne2;
    u32 i3 = rt / ne2;
    if (i3 >= ne3) return;
    const {ctype} * sp = (const {ctype} *) (src + (u64) i1 * s_nb1 + (u64) i2 * s_nb2 + (u64) i3 * s_nb3);
    {ctype} * dp = ({ctype} *) (dst + (u64) i1 * d_nb1 + (u64) i2 * d_nb2 + (u64) i3 * d_nb3);
    dp[col] = sp[col];
"""))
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
    # Fast contiguous F32 <-> F16 / BF16 v4/v8 conversion kernel
    out.append(emit_kernel("k_copy_cvt_v4", ["const u8 * src", "u8 * dst", "u32 n", "u32 mode"], """
    const u64 tid_g = (u64)WG_X() * 256ull + LID_X();
    const u32 stype = (mode == 0u || mode == 2u) ? 0u : ((mode == 1u) ? 1u : 2u);
    const u32 dtype = (mode == 0u) ? 1u : ((mode == 2u) ? 2u : 0u);
    if (n >= 131072u && (n & 7u) == 0u && ((((u64)src) | ((u64)dst)) & 15u) == 0u) {
        const u64 i8 = tid_g * 8ull;
        if (i8 < (u64)n) {
            const u32 es_s = (stype == 0u) ? 4u : 2u;
            const u32 es_d = (dtype == 0u) ? 4u : 2u;
            elem_cvt8_f32_16_(src + i8 * es_s, dst + i8 * es_d, stype, dtype);
        }
        return;
    }
    const u64 i = tid_g * 4ull;
    if (i < (u64)n) {
        const u32 es_s = (stype == 0u) ? 4u : 2u;
        const u32 es_d = (dtype == 0u) ? 4u : 2u;
        elem_cvt4_f32_16_(src + i * es_s, dst + i * es_d, stype, dtype);
    }
"""))
    out.append(emit_kernel("k_copy_convert",
        ["const u8 * src", "u8 * dst", "u32 stype", "u32 dtype",
         "u32 s_ne0", "u32 s_ne1", "u32 s_ne2", "u32 s_ne3",
         "u32 d_ne0", "u32 d_ne1", "u32 d_ne2", "u32 d_ne3",
         "u64 s_nb0", "u64 s_nb1", "u64 s_nb2", "u64 s_nb3",
         "u64 d_nb0", "u64 d_nb1", "u64 d_nb2", "u64 d_nb3"], """
    const u64 i = (u64) WG_X() * 256u + LID_X();
    const u64 total = (u64) s_ne0 * s_ne1 * s_ne2 * s_ne3;
    if (i >= total) return;

    // Vectorized u32x4 / f32x4 fast paths for aligned F32 <-> F16/BF16 copies (contiguous or dim0-contiguous strided!)
    const bool f32_to_16 = (stype == 0u) && (dtype == 1u || dtype == 2u);
    const bool f16_to_32 = (dtype == 0u) && (stype == 1u || stype == 2u);
    if (f32_to_16 || f16_to_32) {
        const u32 es_s = f32_to_16 ? 4u : 2u;
        const u32 es_d = f32_to_16 ? 2u : 4u;
        if (s_nb0 == es_s && d_nb0 == es_d) {
            // Fast path 1: fully contiguous (including reshaped views)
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
                    if (base + 8ull <= total) {
                        elem_cvt8_f32_16_(src + base * es_s, dst + base * es_d, stype, dtype);
                    } else {
                        for (u64 k = base; k < total; ++k) {
                            store_float_type(dst, k * es_d, dtype, load_float_type(src, k * es_s, stype));
                        }
                    }
                    return;
                }
                const bool al4 = f32_to_16 ? ((((u64)src) & 15u) == 0u && (((u64)dst) & 7u) == 0u)
                                           : ((((u64)src) & 7u) == 0u && (((u64)dst) & 15u) == 0u);
                if (al4) {
                    const u64 base = i * 4ull;
                    if (base >= total) return;
                    if (base + 4ull <= total) {
                        elem_cvt4_f32_16_(src + base * es_s, dst + base * es_d, stype, dtype);
                    } else {
                        for (u64 k = base; k < total; ++k) {
                            store_float_type(dst, k * es_d, dtype, load_float_type(src, k * es_s, stype));
                        }
                    }
                    return;
                }
            }
            // Fast path 2: dim0-contiguous with matching shapes (e.g. KV cache F32->F16/BF16 writes!)
            if (s_ne0 == d_ne0 && s_ne1 == d_ne1 && s_ne2 == d_ne2 && s_ne3 == d_ne3) {
                const u64 s_al = (u64)src | (s_ne1 > 1u ? s_nb1 : 0ull) | (s_ne2 > 1u ? s_nb2 : 0ull) | (s_ne3 > 1u ? s_nb3 : 0ull);
                const u64 d_al = (u64)dst | (d_ne1 > 1u ? d_nb1 : 0ull) | (d_ne2 > 1u ? d_nb2 : 0ull) | (d_ne3 > 1u ? d_nb3 : 0ull);
                if ((s_ne0 & 7u) == 0u && ((s_al | d_al) & 15u) == 0u) {
                    const u64 total8 = total >> 3;
                    if (i >= total8) return;
                    const u32 n8 = s_ne0 >> 3;
                    u32 c8, i1, i2, i3;
                    if (total8 <= 0xffffffffull) {
                        u32 t = (u32) i;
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
                    const u8 * sp = src + (u64)i1 * s_nb1 + (u64)i2 * s_nb2 + (u64)i3 * s_nb3 + (u64)c8 * (8u * es_s);
                    u8 * dp       = dst + (u64)i1 * d_nb1 + (u64)i2 * d_nb2 + (u64)i3 * d_nb3 + (u64)c8 * (8u * es_d);
                    elem_cvt8_f32_16_(sp, dp, stype, dtype);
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
                        u32 t = (u32) i;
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
                    const u8 * sp = src + (u64)i1 * s_nb1 + (u64)i2 * s_nb2 + (u64)i3 * s_nb3 + (u64)c4 * (4u * es_s);
                    u8 * dp       = dst + (u64)i1 * d_nb1 + (u64)i2 * d_nb2 + (u64)i3 * d_nb3 + (u64)c4 * (4u * es_d);
                    elem_cvt4_f32_16_(sp, dp, stype, dtype);
                    return;
                }
            }
        }
    }

    u32 s0, s1, s2, s3, d0, d1, d2, d3;
    const bool same_shape = (s_ne0 == d_ne0 && s_ne1 == d_ne1 && s_ne2 == d_ne2);
    if (total <= 0xffffffffull) {
        u32 t = (u32) i;
        s0 = t % s_ne0; t /= s_ne0;
        s1 = t % s_ne1; t /= s_ne1;
        s2 = t % s_ne2; s3 = t / s_ne2;
        if (same_shape) {
            d0 = s0; d1 = s1; d2 = s2; d3 = s3;
        } else {
            t = (u32) i;
            d0 = t % d_ne0; t /= d_ne0;
            d1 = t % d_ne1; t /= d_ne1;
            d2 = t % d_ne2; d3 = t / d_ne2;
        }
    } else {
        u64 t = i;
        s0 = (u32) (t % s_ne0); t /= s_ne0;
        s1 = (u32) (t % s_ne1); t /= s_ne1;
        s2 = (u32) (t % s_ne2); s3 = (u32) (t / s_ne2);
        if (same_shape) {
            d0 = s0; d1 = s1; d2 = s2; d3 = s3;
        } else {
            t = i;
            d0 = (u32) (t % d_ne0); t /= d_ne0;
            d1 = (u32) (t % d_ne1); t /= d_ne1;
            d2 = (u32) (t % d_ne2); d3 = (u32) (t / d_ne2);
        }
    }
    u64 so = (u64) s0 * s_nb0 + (u64) s1 * s_nb1 + (u64) s2 * s_nb2 + (u64) s3 * s_nb3;
    u64 doff = (u64) d0 * d_nb0 + (u64) d1 * d_nb1 + (u64) d2 * d_nb2 + (u64) d3 * d_nb3;
    float v = load_float_type(src, so, stype);
    store_float_type(dst, doff, dtype, v);
"""))
    out.append(emit_kernel("k_concat_raw",
        ["const u8 * s0", "const u8 * s1", "u8 * dst",
         "u32 dim", "u32 split_at", "u32 d_ne0", "u32 ne1", "u32 ne2", "u32 ne3",
         "u32 unit_bytes",
         "u64 s0_nb0", "u64 s0_nb1", "u64 s0_nb2", "u64 s0_nb3",
         "u64 s1_nb0", "u64 s1_nb1", "u64 s1_nb2", "u64 s1_nb3",
         "u64 d_nb0", "u64 d_nb1", "u64 d_nb2", "u64 d_nb3"], """
    u64 i = (u64) WG_X() * 256u + LID_X();
    u64 total = (u64) d_ne0 * ne1 * ne2 * ne3;
    if (i >= total) return;
    u32 i0, i1, i2, i3;
    if (total <= 0xffffffffull) {
        u32 t = (u32) i;
        i0 = t % d_ne0; t /= d_ne0;
        i1 = t % ne1; t /= ne1;
        i2 = t % ne2; i3 = t / ne2;
    } else {
        u64 t = i;
        i0 = (u32) (t % d_ne0); t /= d_ne0;
        i1 = (u32) (t % ne1); t /= ne1;
        i2 = (u32) (t % ne2); i3 = (u32) (t / ne2);
    }
    u32 coord = (dim == 0u) ? i0 : (dim == 1u) ? i1 : (dim == 2u) ? i2 : i3;
    const u8 * src;
    u64 so;
    if (coord < split_at) {
        src = s0;
        so = (u64) i0 * s0_nb0 + (u64) i1 * s0_nb1 + (u64) i2 * s0_nb2 + (u64) i3 * s0_nb3;
    } else {
        src = s1;
        u32 j0 = i0 - (dim == 0u ? split_at : 0u);
        u32 j1 = i1 - (dim == 1u ? split_at : 0u);
        u32 j2 = i2 - (dim == 2u ? split_at : 0u);
        u32 j3 = i3 - (dim == 3u ? split_at : 0u);
        so = (u64) j0 * s1_nb0 + (u64) j1 * s1_nb1 + (u64) j2 * s1_nb2 + (u64) j3 * s1_nb3;
    }
    u64 dof = (u64) i0 * d_nb0 + (u64) i1 * d_nb1 + (u64) i2 * d_nb2 + (u64) i3 * d_nb3;
    const u8 * sp = src + so;
    u8 * dp = dst + dof;
    if (unit_bytes == 4u && (((u64) sp | (u64) dp) & 3u) == 0u) {
        *(u32 *) dp = *(const u32 *) sp;
    } else if (unit_bytes == 2u && (((u64) sp | (u64) dp) & 1u) == 0u) {
        *(u16 *) dp = *(const u16 *) sp;
    } else if (unit_bytes == 8u && (((u64) sp | (u64) dp) & 7u) == 0u) {
        *(u64 *) dp = *(const u64 *) sp;
    } else {
        for (u32 b = 0; b < unit_bytes; ++b) dp[b] = sp[b];
    }
"""))
    for es, ctype in ((4, "u32"), (2, "u16")):
        out.append(emit_kernel(f"k_concat_contig0_{ctype}",
            ["const u8 * s0", "const u8 * s1", "u8 * dst",
             "u32 dim", "u32 split_at", "u32 d_ne0", "u32 ne1", "u32 ne2", "u32 ne3",
             "u64 s0_nb1", "u64 s0_nb2", "u64 s0_nb3",
             "u64 s1_nb1", "u64 s1_nb2", "u64 s1_nb3",
             "u64 d_nb1", "u64 d_nb2", "u64 d_nb3"], f"""
    u32 i0 = WG_X() * 256u + LID_X();
    u32 row = WG_Y();
    if (i0 >= d_ne0) return;
    u32 i1 = row % ne1;
    u32 rt = row / ne1;
    u32 i2 = rt % ne2;
    u32 i3 = rt / ne2;
    if (i3 >= ne3) return;
    {ctype} * dp = ({ctype} *) (dst + (u64) i1 * d_nb1 + (u64) i2 * d_nb2 + (u64) i3 * d_nb3);
    if (dim == 0u) {{
        if (i0 < split_at) {{
            const {ctype} * sp = (const {ctype} *) (s0 + (u64) i1 * s0_nb1 + (u64) i2 * s0_nb2 + (u64) i3 * s0_nb3);
            dp[i0] = sp[i0];
        }} else {{
            const {ctype} * sp = (const {ctype} *) (s1 + (u64) i1 * s1_nb1 + (u64) i2 * s1_nb2 + (u64) i3 * s1_nb3);
            dp[i0] = sp[i0 - split_at];
        }}
    }} else {{
        u32 coord = (dim == 1u) ? i1 : (dim == 2u) ? i2 : i3;
        if (coord < split_at) {{
            const {ctype} * sp = (const {ctype} *) (s0 + (u64) i1 * s0_nb1 + (u64) i2 * s0_nb2 + (u64) i3 * s0_nb3);
            dp[i0] = sp[i0];
        }} else {{
            u32 j1 = i1 - (dim == 1u ? split_at : 0u);
            u32 j2 = i2 - (dim == 2u ? split_at : 0u);
            u32 j3 = i3 - (dim == 3u ? split_at : 0u);
            const {ctype} * sp = (const {ctype} *) (s1 + (u64) j1 * s1_nb1 + (u64) j2 * s1_nb2 + (u64) j3 * s1_nb3);
            dp[i0] = sp[i0];
        }}
    }}
"""))
    # Fast 32x32 LDS tiled concat when dim==0 and s1 has contiguous dim1 (transposed view, e.g. Qwen3.5 conv_state concat!)
    out.append(emit_kernel("k_concat_dim0_small_u32",
        ["const u8 * a", "const u8 * b", "u8 * dst",
         "u32 split_at", "u32 d_ne0", "u32 d_ne1", "u32 d_ne2", "u32 d_ne3",
         "u64 a_nb0", "u64 a_nb1", "u64 a_nb2", "u64 a_nb3",
         "u64 b_nb0", "u64 b_nb2", "u64 b_nb3",
         "u64 d_nb1", "u64 d_nb2", "u64 d_nb3"], r"""
    const u32 i1 = WG_X() * 256u + LID_X();
    if (i1 >= d_ne1) return;
    const u32 bz = WG_Z();
    const u32 i2 = bz % d_ne2;
    const u32 i3 = bz / d_ne2;
    const u8 * ap = a + (u64) i1 * a_nb1 + (u64) i2 * a_nb2 + (u64) i3 * a_nb3;
    const u8 * bp = b + (u64) i1 * 4u    + (u64) i2 * b_nb2 + (u64) i3 * b_nb3;
    u32 * dp = (u32 *) (dst + (u64) i1 * d_nb1 + (u64) i2 * d_nb2 + (u64) i3 * d_nb3);
    if (d_ne0 == 4u && split_at == 3u && ((((u64)dp) & 15u) == 0u)) {
        u32x4 out4 = {
            *(const u32 *)(ap + 0u * a_nb0),
            *(const u32 *)(ap + 1u * a_nb0),
            *(const u32 *)(ap + 2u * a_nb0),
            *(const u32 *)(bp)
        };
        *(u32x4 *)dp = out4;
        return;
    }
    for (u32 i0 = 0u; i0 < split_at; ++i0) {
        dp[i0] = *(const u32 *) (ap + (u64) i0 * a_nb0);
    }
    for (u32 i0 = split_at; i0 < d_ne0; ++i0) {
        dp[i0] = *(const u32 *) (bp + (u64) (i0 - split_at) * b_nb0);
    }
"""))
    out.append(emit_kernel("k_concat_dim0_trans_u32",
        ["const u8 * s0", "const u8 * s1", "u8 * dst",
         "u32 split_at", "u32 d_ne0", "u32 ne1", "u32 ne2", "u32 ne3",
         "u64 s0_nb0", "u64 s0_nb1", "u64 s0_nb2", "u64 s0_nb3",
         "u64 s1_nb0", "u64 s1_nb2", "u64 s1_nb3",
         "u64 d_nb1", "u64 d_nb2", "u64 d_nb3"], """
    __attribute__((address_space(3), aligned(16))) static u32 tile[32 * 33];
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
    const u8 * s0b = s0 + (u64) i2 * s0_nb2 + (u64) i3 * s0_nb3;
    const u8 * s1b = s1 + (u64) i2 * s1_nb2 + (u64) i3 * s1_nb3;
    u8 * db = dst + (u64) i2 * d_nb2 + (u64) i3 * d_nb3;
    // Fast pure-s1 tile (most tiles: i0_base >= split_at!)
    if (i0_base >= split_at) {
        if (i1_base + 32u <= ne1 && i0_base + 32u <= d_ne0 &&
            ((((u64)s1b) | s1_nb0) & 15u) == 0u) {
            const u32 sr0 = ((tid >> 3) + tx * 3u + ty * 5u) & 31u;
            const u32 g8  = tid & 7u;
            u32x4 v = *(const u32x4 *)(s1b + (u64)(i0_base + sr0 - split_at) * s1_nb0 + (u64)(i1_base + g8 * 4u) * 4u);
            tile[sr0 * 33u + g8 * 4u + 0u] = v[0];
            tile[sr0 * 33u + g8 * 4u + 1u] = v[1];
            tile[sr0 * 33u + g8 * 4u + 2u] = v[2];
            tile[sr0 * 33u + g8 * 4u + 3u] = v[3];
            BARRIER();
            if (((((u64)db) | d_nb1) & 15u) == 0u) {
                const u32 r1 = ((tid >> 3) + ty * 3u) & 31u;
                const u32 c4 = g8 * 4u;
                u32x4 wv = {tile[(c4 + 0u) * 33u + r1], tile[(c4 + 1u) * 33u + r1],
                            tile[(c4 + 2u) * 33u + r1], tile[(c4 + 3u) * 33u + r1]};
                *(u32x4 *)(db + (u64)(i1_base + r1) * d_nb1 + (u64)(i0_base + c4) * 4u) = wv;
            } else {
                const u32 i0_w = i0_base + lx;
                #pragma unroll
                for (u32 p0 = 0u; p0 < 4u; ++p0) {
                    u32 p = (p0 + ty) & 3u;
                    u32 r1 = ly + p * 8u;
                    *(u32 *)(db + (u64)(i1_base + r1) * d_nb1 + (u64)i0_w * 4u) = tile[lx * 33u + r1];
                }
            }
            return;
        }
        const u32 i1_r = i1_base + lx;
        if (i1_r < ne1) {
            #pragma unroll
            for (u32 p0 = 0u; p0 < 4u; ++p0) {
                u32 p = (p0 + tx) & 3u;
                u32 r0 = ly + p * 8u;
                u32 i0_r = i0_base + r0;
                if (i0_r < d_ne0) {
                    tile[r0 * 33u + lx] = *(const u32 *)(s1b + (u64)(i0_r - split_at) * s1_nb0 + (u64) i1_r * 4u);
                }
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
                if (i1_w < ne1) {
                    *(u32 *)(db + (u64) i1_w * d_nb1 + (u64) i0_w * 4u) = tile[lx * 33u + r1];
                }
            }
        }
        return;
    }
    // Boundary tile (overlaps split_at): still load s1 coalesced into LDS, handle s0 directly
    const u32 i1_r = i1_base + lx;
    if (i1_r < ne1) {
        #pragma unroll
        for (u32 p = 0u; p < 4u; ++p) {
            u32 r0 = ly + p * 8u;
            u32 i0_r = i0_base + r0;
            if (i0_r >= split_at && i0_r < d_ne0) {
                tile[r0 * 33u + lx] = *(const u32 *)(s1b + (u64)(i0_r - split_at) * s1_nb0 + (u64) i1_r * 4u);
            }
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
                    ? *(const u32 *)(s0b + (u64) i0_w * s0_nb0 + (u64) i1_w * s0_nb1)
                    : tile[lx * 33u + r1];
                *(u32 *)(db + (u64) i1_w * d_nb1 + (u64) i0_w * 4u) = val;
            }
        }
    }
"""))
    out.append(emit_kernel("k_get_rows_i32",
        ["const u8 * a", "const u8 * idx", "u8 * dst",
         "u32 nc", "u32 nr_total", "u32 ne10", "u32 ne11", "u32 col_tiles",
         "u64 idx_nb0", "u64 idx_nb1", "u64 idx_nb2",
         "u64 a_nb1", "u64 a_nb2", "u64 a_nb3",
         "u64 d_nb1", "u64 d_nb2", "u64 d_nb3"], """
    u32 col_tile = WG_X() % col_tiles;
    u32 r = WG_X() / col_tiles;
    if (r >= nr_total) return;
    u32 i12 = r / (ne10 * ne11);
    u32 rem = r - i12 * ne10 * ne11;
    u32 i11 = rem / ne10;
    u32 i10 = rem - i11 * ne10;
    u64 idx_off = (u64) i10 * idx_nb0 + (u64) i11 * idx_nb1 + (u64) i12 * idx_nb2;
    i32 row = *(const i32 *) (idx + idx_off);
    if (row < 0) return;
    const u8 * srow = a + (u64) row * a_nb1 + (u64) i11 * a_nb2 + (u64) i12 * a_nb3;
    u8 * drow = dst + (u64) i10 * d_nb1 + (u64) i11 * d_nb2 + (u64) i12 * d_nb3;
    u32 col = col_tile * 256u + LID_X();
    if (col < nc) {
        ((i32 *) drow)[col] = ((const i32 *) srow)[col];
    }
"""))
    return out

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

def emit_binary_generic():
    body = """
    u64 i = (u64) WG_X() * 256u + LID_X();
    u64 total = (u64) ne0 * ne1 * ne2 * ne3;
    if (i >= total) return;
    u64 t = i;
    u32 i0 = (u32) (t % ne0); t /= ne0;
    u32 i1 = (u32) (t % ne1); t /= ne1;
    u32 i2 = (u32) (t % ne2); t /= ne2;
    u32 i3 = (u32) t;
    u32 j0 = i0 % b_ne0;
    u32 j1 = i1 % b_ne1;
    u32 j2 = i2 % b_ne2;
    u32 j3 = i3 % b_ne3;
    u64 ao = (u64) i0 * a_nb0 + (u64) i1 * a_nb1 + (u64) i2 * a_nb2 + (u64) i3 * a_nb3;
    u64 bo = (u64) j0 * b_nb0 + (u64) j1 * b_nb1 + (u64) j2 * b_nb2 + (u64) j3 * b_nb3;
    u64 doff = (u64) i0 * d_nb0 + (u64) i1 * d_nb1 + (u64) i2 * d_nb2 + (u64) i3 * d_nb3;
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
"""
    out_bin = [emit_kernel("k_binary_generic",
                       ["const u8 * a", "const u8 * b", "u8 * dst",
                        "u32 atype", "u32 btype", "u32 dtype", "u32 op",
                        "u32 ne0", "u32 ne1", "u32 ne2", "u32 ne3",
                        "u32 b_ne0", "u32 b_ne1", "u32 b_ne2", "u32 b_ne3",
                        "u64 a_nb0", "u64 a_nb1", "u64 a_nb2", "u64 a_nb3",
                        "u64 b_nb0", "u64 b_nb1", "u64 b_nb2", "u64 b_nb3",
                        "u64 d_nb0", "u64 d_nb1", "u64 d_nb2", "u64 d_nb3"], body)]
    out_bin.append(emit_kernel("k_binary_row_f32_v4",
                       ["const u8 * a", "const u8 * b", "u8 * dst",
                        "u32 op", "u32 ne0", "u32 ne1", "u32 ne2", "u32 ne3",
                        "u64 a_nb1", "u64 a_nb2", "u64 a_nb3",
                        "u64 d_nb1", "u64 d_nb2", "u64 d_nb3"], """
    const u32 ne0_4 = ne0 >> 2;
    const u64 total = (u64) ne0_4 * ne1 * ne2 * ne3;
    const u64 gid = (u64) WG_X() * 256u + LID_X();
    if (gid >= total) return;
    u32 i0_4, row;
    if ((ne0_4 & (ne0_4 - 1u)) == 0u) {
        i0_4 = (u32) gid & (ne0_4 - 1u);
        row  = (u32) (gid >> __builtin_ctz(ne0_4));
    } else {
        i0_4 = (u32) (gid % ne0_4);
        row  = (u32) (gid / ne0_4);
    }
    const u32 col = i0_4 * 4u;
    u32 i1 = row % ne1;
    u32 rt = row / ne1;
    u32 i2 = rt % ne2;
    u32 i3 = rt / ne2;
    if (i3 >= ne3) return;
    const float * ap = (const float *) (a + (u64) i1 * a_nb1 + (u64) i2 * a_nb2 + (u64) i3 * a_nb3);
    const float * bp = (const float *) b;
    float * dp = (float *) (dst + (u64) i1 * d_nb1 + (u64) i2 * d_nb2 + (u64) i3 * d_nb3);
    f32x4 vx = *(const f32x4 *) (ap + col);
    f32x4 vy = *(const f32x4 *) (bp + col);
    f32x4 vr;
    if (op == 0u) vr = vx + vy;
    else if (op == 1u) vr = vx - vy;
    else if (op == 2u) vr = vx * vy;
    else vr = vx / vy;
    *(f32x4 *) (dp + col) = vr;
"""))
    out_bin.append(emit_kernel("k_binary_bcast_f32",
                       ["const u8 * a", "const u8 * b", "u8 * dst",
                        "u32 op", "u32 ne0", "u32 ne1", "u32 ne2", "u32 ne3",
                        "u32 b_ne0", "u32 b_ne1", "u32 b_ne2", "u32 b_ne3",
                        "u64 a_nb1", "u64 a_nb2", "u64 a_nb3",
                        "u64 b_nb0", "u64 b_nb1", "u64 b_nb2", "u64 b_nb3",
                        "u64 d_nb1", "u64 d_nb2", "u64 d_nb3"], """
    u32 i0 = WG_X() * 256u + LID_X();
    u32 row = WG_Y();
    if (i0 >= ne0) return;
    u32 i1 = row % ne1;
    u32 rt = row / ne1;
    u32 i2 = rt % ne2;
    u32 i3 = rt / ne2;
    if (i3 >= ne3) return;
    const float * ap = (const float *) (a + (u64) i1 * a_nb1 + (u64) i2 * a_nb2 + (u64) i3 * a_nb3);
    float * dp = (float *) (dst + (u64) i1 * d_nb1 + (u64) i2 * d_nb2 + (u64) i3 * d_nb3);
    u32 j0 = (b_ne0 == 1u) ? 0u : (i0 % b_ne0);
    u32 j1 = (b_ne1 == 1u) ? 0u : (i1 % b_ne1);
    u32 j2 = (b_ne2 == 1u) ? 0u : (i2 % b_ne2);
    u32 j3 = (b_ne3 == 1u) ? 0u : (i3 % b_ne3);
    float x = ap[i0];
    float y = *(const float *) (b + (u64) j0 * b_nb0 + (u64) j1 * b_nb1 + (u64) j2 * b_nb2 + (u64) j3 * b_nb3);
    float r;
    if (op == 0u) r = x + y;
    else if (op == 1u) r = x - y;
    else if (op == 2u) r = x * y;
    else r = x / y;
    dp[i0] = r;
"""))
    out_bin.append(emit_kernel("k_binary_bcast_f32_v4",
                       ["const u8 * a", "const u8 * b", "u8 * dst",
                        "u32 op", "u32 ne0", "u32 ne1", "u32 ne2", "u32 ne3",
                        "u32 b_ne0", "u32 b_ne1", "u32 b_ne2", "u32 b_ne3",
                        "u64 a_nb1", "u64 a_nb2", "u64 a_nb3",
                        "u64 b_nb1", "u64 b_nb2", "u64 b_nb3",
                        "u64 d_nb1", "u64 d_nb2", "u64 d_nb3"], """
    const u32 ne0_4 = ne0 >> 2;
    const u64 total = (u64) ne0_4 * ne1 * ne2 * ne3;
    const u64 gid = (u64) WG_X() * 256u + LID_X();
    if (gid >= total) return;
    u32 i0_4, row;
    if ((ne0_4 & (ne0_4 - 1u)) == 0u) {
        i0_4 = (u32) gid & (ne0_4 - 1u);
        row  = (u32) (gid >> __builtin_ctz(ne0_4));
    } else {
        i0_4 = (u32) (gid % ne0_4);
        row  = (u32) (gid / ne0_4);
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
    f32x4 rv;
    if (op == 0u) rv = xv + yv;
    else if (op == 1u) rv = xv - yv;
    else if (op == 2u) rv = xv * yv;
    else rv = xv / yv;
    dp[i0_4] = rv;
"""))
    return "\n".join(out_bin)

# ---------------------------------------------------------------------------
# GET_ROWS / SET_ROWS / matmul / matmul_id
# ---------------------------------------------------------------------------

def emit_get_rows_kernels():
    qidx_map = {m[0]: i for i, m in enumerate(QTYPE_META)}
    out = []
    out.append(emit_kernel("k_get_rows_generic",
                           ["const u8 * a", "const i32 * idx", "u8 * dst",
                            "u32 nc", "u32 nr_total", "u32 ne10", "u32 ne11", "u32 col_tiles",
                            "u64 idx_nb0", "u64 idx_nb1", "u64 idx_nb2",
                            "u64 a_nb1", "u64 a_nb2", "u64 a_nb3",
                            "u64 d_nb1", "u64 d_nb2", "u64 d_nb3",
                            "u32 atype"], f"""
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
    float * drow = (float *) (dst + (u64) i10 * d_nb1 + (u64) i11 * d_nb2 + (u64) i12 * d_nb3);
    const u32 col = col_tile * 256u + LID_X();
    if (col >= nc) return;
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

def emit_set_rows_kernel():
    body = r"""
    u32 lane = LID_X();
    u32 r = WG_X();
    if (r >= nr_total) return;
    u32 i03 = r / (b_ne2 * b_ne1);
    u32 rem = r - i03 * b_ne2 * b_ne1;
    u32 i02 = rem / b_ne1;
    u32 i01 = rem - i02 * b_ne1;
    u32 i11 = i02 % c_ne1;
    u32 i12 = i03 % c_ne2;
    u64 idx_off = (u64) i01 * c_nb0 + (u64) i11 * c_nb1 + (u64) i12 * c_nb2;
    i64 target;
    if (idx_is_i64) target = *(const i64 *) (c + idx_off);
    else target = (i64) *(const i32 *) (c + idx_off);
    if (target < 0) return;
    const u8 * srow = src + (u64) i01 * s_nb1 + (u64) i02 * s_nb2 + (u64) i03 * s_nb3;
    u8 * drow = dst + (u64) target * d_nb1 + (u64) i02 * d_nb2 + (u64) i03 * d_nb3;
    u32 se = type_elem_size_(stype);
    u32 de = type_elem_size_(dtype);
    for (u32 col = lane; col < nc; col += 32u) {
        float v = load_float_type(srow, (u64) col * se, stype);
        store_float_type(drow, (u64) col * de, dtype, v);
    }
"""

    body_f16 = r"""
    const u32 tid = LID_X();
    const u32 r = WG_X();
    if (r >= nr_total) return;
    u32 i03 = r / (b_ne2 * b_ne1);
    u32 rem = r - i03 * b_ne2 * b_ne1;
    u32 i02 = rem / b_ne1;
    u32 i01 = rem - i02 * b_ne1;
    u32 i11 = i02 % c_ne1;
    u32 i12 = i03 % c_ne2;
    u64 idx_off = (u64) i01 * c_nb0 + (u64) i11 * c_nb1 + (u64) i12 * c_nb2;
    i64 target = idx_is_i64 ? *(const i64 *)(c + idx_off) : (i64)(*(const i32 *)(c + idx_off));
    if (target < 0) return;
    const float * sp = (const float *)(src + (u64) i01 * s_nb1 + (u64) i02 * s_nb2 + (u64) i03 * s_nb3);
    u16 * dp = (u16 *)(dst + (u64) target * d_nb1 + (u64) i02 * d_nb2 + (u64) i03 * d_nb3);
    if ((nc & 7u) == 0u && ((((u64)sp) | ((u64)dp)) & 15u) == 0u) {
        const u32 n8 = nc >> 3;
        const f32x4 * s4 = (const f32x4 *) sp;
        u32x4 * d4 = (u32x4 *) dp;
        for (u32 i = tid; i < n8; i += 128u) {
            f32x4 va = s4[i * 2u];
            f32x4 vb = s4[i * 2u + 1u];
            d4[i] = (u32x4){
                pack_f16x2_(va[0], va[1]), pack_f16x2_(va[2], va[3]),
                pack_f16x2_(vb[0], vb[1]), pack_f16x2_(vb[2], vb[3])
            };
        }
    } else if ((nc & 3u) == 0u && ((((u64)sp) & 15u) == 0u) && ((((u64)dp) & 7u) == 0u)) {
        const u32 n4 = nc >> 2;
        const f32x4 * s4 = (const f32x4 *) sp;
        u32x2 * d2 = (u32x2 *) dp;
        for (u32 i = tid; i < n4; i += 128u) {
            f32x4 v = s4[i];
            d2[i] = (u32x2){pack_f16x2_(v[0], v[1]), pack_f16x2_(v[2], v[3])};
        }
    } else {
        for (u32 col = tid; col < nc; col += 128u) {
            dp[col] = f32_to_fp16(sp[col]);
        }
    }
"""
    body_f32 = r"""
    const u32 tid = LID_X();
    const u32 r = WG_X();
    if (r >= nr_total) return;
    u32 i03 = r / (b_ne2 * b_ne1);
    u32 rem = r - i03 * b_ne2 * b_ne1;
    u32 i02 = rem / b_ne1;
    u32 i01 = rem - i02 * b_ne1;
    u32 i11 = i02 % c_ne1;
    u32 i12 = i03 % c_ne2;
    u64 idx_off = (u64) i01 * c_nb0 + (u64) i11 * c_nb1 + (u64) i12 * c_nb2;
    i64 target = idx_is_i64 ? *(const i64 *)(c + idx_off) : (i64)(*(const i32 *)(c + idx_off));
    if (target < 0) return;
    const float * sp = (const float *)(src + (u64) i01 * s_nb1 + (u64) i02 * s_nb2 + (u64) i03 * s_nb3);
    float * dp = (float *)(dst + (u64) target * d_nb1 + (u64) i02 * d_nb2 + (u64) i03 * d_nb3);
    if ((nc & 3u) == 0u && ((((u64)sp) | ((u64)dp)) & 15u) == 0u) {
        const u32 n4 = nc >> 2;
        const f32x4 * s4 = (const f32x4 *) sp;
        f32x4 * d4 = (f32x4 *) dp;
        for (u32 i = tid; i < n4; i += 128u) d4[i] = s4[i];
    } else {
        for (u32 col = tid; col < nc; col += 128u) dp[col] = sp[col];
    }
"""
    body_bf16 = r"""
    const u32 tid = LID_X();
    const u32 r = WG_X();
    if (r >= nr_total) return;
    u32 i03 = r / (b_ne2 * b_ne1);
    u32 rem = r - i03 * b_ne2 * b_ne1;
    u32 i02 = rem / b_ne1;
    u32 i01 = rem - i02 * b_ne1;
    u32 i11 = i02 % c_ne1;
    u32 i12 = i03 % c_ne2;
    u64 idx_off = (u64) i01 * c_nb0 + (u64) i11 * c_nb1 + (u64) i12 * c_nb2;
    i64 target = idx_is_i64 ? *(const i64 *)(c + idx_off) : (i64)(*(const i32 *)(c + idx_off));
    if (target < 0) return;
    const float * sp = (const float *)(src + (u64) i01 * s_nb1 + (u64) i02 * s_nb2 + (u64) i03 * s_nb3);
    u16 * dp = (u16 *)(dst + (u64) target * d_nb1 + (u64) i02 * d_nb2 + (u64) i03 * d_nb3);
    if ((nc & 7u) == 0u && ((((u64)sp) | ((u64)dp)) & 15u) == 0u) {
        const u32 n8 = nc >> 3;
        const f32x4 * s4 = (const f32x4 *) sp;
        u32x4 * d4 = (u32x4 *) dp;
        for (u32 i = tid; i < n8; i += 128u) {
            f32x4 va = s4[i * 2u];
            f32x4 vb = s4[i * 2u + 1u];
            d4[i] = (u32x4){
                pack_bf16x2_(va[0], va[1]), pack_bf16x2_(va[2], va[3]),
                pack_bf16x2_(vb[0], vb[1]), pack_bf16x2_(vb[2], vb[3])
            };
        }
    } else if ((nc & 3u) == 0u && ((((u64)sp) & 15u) == 0u) && ((((u64)dp) & 7u) == 0u)) {
        const u32 n4 = nc >> 2;
        const f32x4 * s4 = (const f32x4 *) sp;
        u32x2 * d2 = (u32x2 *) dp;
        for (u32 i = tid; i < n4; i += 128u) {
            f32x4 v = s4[i];
            d2[i] = (u32x2){pack_bf16x2_(v[0], v[1]), pack_bf16x2_(v[2], v[3])};
        }
    } else {
        for (u32 col = tid; col < nc; col += 128u) dp[col] = f32_to_bf16(sp[col]);
    }
"""
    sr_params = ["const u8 * src", "u8 * dst", "const u8 * c",
                 "u32 stype", "u32 dtype", "u32 idx_is_i64",
                 "u32 nc", "u32 nr_total", "u32 b_ne1", "u32 b_ne2",
                 "u32 c_ne1", "u32 c_ne2",
                 "u64 c_nb0", "u64 c_nb1", "u64 c_nb2",
                 "u64 s_nb1", "u64 s_nb2", "u64 s_nb3",
                 "u64 d_nb1", "u64 d_nb2", "u64 d_nb3"]
    return (emit_kernel("k_set_rows", sr_params, body)
          + emit_kernel("k_set_rows_f32_to_f16", sr_params, body_f16)
          + emit_kernel("k_set_rows_f32_to_f32", sr_params, body_f32)
          + emit_kernel("k_set_rows_f32_to_bf16", sr_params, body_bf16))

# ---------------------------------------------------------------------------
# Reductions / indexing ops
# ---------------------------------------------------------------------------

def emit_misc_kernels():
    out = []
    sr_p = ["const u8 * src", "u8 * dst",
            "u32 ne0", "u32 ne1", "u32 ne2", "u32 ne3",
            "u64 s_nb1", "u64 s_nb2", "u64 s_nb3",
            "u64 d_nb1", "u64 d_nb2", "u64 d_nb3", "u32 is_mean"]
    body32 = """
    u32 lane = LID_X();
    u32 row = WG_X();
    u32 rows = ne1 * ne2 * ne3;
    if (row >= rows) return;
    u32 t = row;
    u32 i1 = t % ne1; t /= ne1;
    u32 i2 = t % ne2;
    u32 i3 = t / ne2;
    const float * sp = (const float *) (src + (u64) i1 * s_nb1 + (u64) i2 * s_nb2 + (u64) i3 * s_nb3);
    float acc = 0.0f;
    for (u32 i = lane; i < ne0; i += 32u) acc += sp[i];
    acc = warp_sum_dpp_(acc);
    if (lane == 0u) {
        *(float *) (dst + (u64) i1 * d_nb1 + (u64) i2 * d_nb2 + (u64) i3 * d_nb3) =
            is_mean ? (acc / (float) ne0) : acc;
    }
"""
    body256 = """
    __attribute__((address_space(3))) static float lds[8];
    u32 tid = LID_X();
    u32 lane = tid & 31u;
    u32 wid = tid >> 5;
    u32 row = WG_X();
    u32 rows = ne1 * ne2 * ne3;
    if (row >= rows) return;
    u32 t = row;
    u32 i1 = t % ne1; t /= ne1;
    u32 i2 = t % ne2;
    u32 i3 = t / ne2;
    const float * sp = (const float *) (src + (u64) i1 * s_nb1 + (u64) i2 * s_nb2 + (u64) i3 * s_nb3);
    float acc = 0.0f;
    if ((ne0 & 3u) == 0u && (((u64) sp) & 15u) == 0u) {
        const f32x4 * sp4 = (const f32x4 *) sp;
        u32 n4 = ne0 >> 2;
        for (u32 i = tid; i < n4; i += 256u) {
            f32x4 v = sp4[i];
            acc += v[0] + v[1] + v[2] + v[3];
        }
    } else {
        for (u32 i = tid; i < ne0; i += 256u) acc += sp[i];
    }
    float ws = warp_sum_dpp_(acc);
    if (lane == 0u) lds[wid] = ws;
    BARRIER();
    if (tid == 0u) {
        float tot = lds[0] + lds[1] + lds[2] + lds[3] + lds[4] + lds[5] + lds[6] + lds[7];
        *(float *) (dst + (u64) i1 * d_nb1 + (u64) i2 * d_nb2 + (u64) i3 * d_nb3) =
            is_mean ? (tot / (float) ne0) : tot;
    }
"""
    out.append(emit_kernel("k_row_reduce_f32", sr_p, body32))
    out.append(emit_kernel("k_row_reduce_f32_256", sr_p, body256))
    # argmax F32: 256-thread f32x4 + warp shuffle reduction (64B LDS, exact i32 tie-breaking -> 35x+ faster!)
    body = """
    __attribute__((address_space(3), aligned(16))) static float lds_v[8];
    __attribute__((address_space(3), aligned(16))) static i32   lds_i[8];
    const u32 tid = LID_X();
    const u32 lane = tid & 31u;
    const u32 wid = tid >> 5;
    const u32 row = WG_X();
    if (row >= ne1) return;
    const u8 * spb = a + (u64) row * s_nb1;
    const float * sp = (const float *) spb;
    float best = neg_inf_f();
    i32 besti = 0x7fffffff;
    if ((ne0 & 3u) == 0u && (((u64)spb) & 15u) == 0u) {
        const f32x4 * sp4 = (const f32x4 *) spb;
        const u32 n4 = ne0 >> 2;
        for (u32 idx4 = tid; idx4 < n4; idx4 += 256u) {
            f32x4 v = sp4[idx4];
            i32 base = (i32)(idx4 << 2);
            if (v[0] > best || (v[0] == best && base < besti)) { best = v[0]; besti = base; }
            if (v[1] > best || (v[1] == best && base + 1 < besti)) { best = v[1]; besti = base + 1; }
            if (v[2] > best || (v[2] == best && base + 2 < besti)) { best = v[2]; besti = base + 2; }
            if (v[3] > best || (v[3] == best && base + 3 < besti)) { best = v[3]; besti = base + 3; }
        }
    } else {
        for (u32 idx = tid; idx < ne0; idx += 256u) {
            float v = sp[idx];
            if (v > best || (v == best && (i32)idx < besti)) { best = v; besti = (i32) idx; }
        }
    }
    #pragma unroll
    for (u32 mask = 16u; mask >= 1u; mask >>= 1) {
        u32 peer = (lane ^ mask) * 4u;
        union { float f; u32 u; } av, bv;
        av.f = best;
        bv.u = (u32) __builtin_amdgcn_ds_bpermute((int)peer, (int)av.u);
        i32 bi = (i32) __builtin_amdgcn_ds_bpermute((int)peer, besti);
        if (bv.f > best || (bv.f == best && bi < besti)) { best = bv.f; besti = bi; }
    }
    if (lane == 0u) { lds_v[wid] = best; lds_i[wid] = besti; }
    BARRIER();
    if (tid == 0u) {
        float bv = lds_v[0];
        i32 bi = lds_i[0];
        for (u32 k = 1u; k < 8u; ++k) {
            float v = lds_v[k];
            i32 idx = lds_i[k];
            if (v > bv || (v == bv && idx < bi)) { bv = v; bi = idx; }
        }
        *(i32 *) (dst + (u64) row * d_nb1) = (bi == 0x7fffffff) ? 0 : bi;
    }
"""
    out.append(emit_kernel("k_argmax_f32",
                           ["const u8 * a", "u8 * dst", "u32 ne0", "u32 ne1",
                            "u64 s_nb1", "u64 d_nb1"], body))
    # add_id F32
    body = """
    u64 i = (u64) WG_X() * 256u + LID_X();
    u64 total = (u64) ne0 * ne1 * ne2 * ne3;
    if (i >= total) return;
    u64 t = i;
    u32 i0 = (u32) (t % ne0); t /= ne0;
    u32 i1 = (u32) (t % ne1); t /= ne1;
    u32 i2 = (u32) (t % ne2); t /= ne2;
    u32 i3 = (u32) t;
    u64 ao = (u64) i0 * a_nb0 + (u64) i1 * a_nb1 + (u64) i2 * a_nb2 + (u64) i3 * a_nb3;
    u64 dof = (u64) i0 * d_nb0 + (u64) i1 * d_nb1 + (u64) i2 * d_nb2 + (u64) i3 * d_nb3;
    i32 id = *(const i32 *) ((const u8 *) ids + (u64) i1 * ids_nb0 + (u64) i2 * ids_nb1);
    float v = *(const float *) (a + ao);
    if (id >= 0) {
        v += *(const float *) (b + (u64) (u32) id * b_nb1 + (u64) i0 * b_nb0);
    }
    *(float *) (dst + dof) = v;
"""
    out.append(emit_kernel("k_add_id_f32",
                           ["const u8 * a", "const u8 * b", "const i32 * ids", "u8 * dst",
                            "u32 ne0", "u32 ne1", "u32 ne2", "u32 ne3",
                            "u64 ids_nb0", "u64 ids_nb1",
                            "u64 a_nb0", "u64 a_nb1", "u64 a_nb2", "u64 a_nb3",
                            "u64 b_nb0", "u64 b_nb1",
                            "u64 d_nb0", "u64 d_nb1", "u64 d_nb2", "u64 d_nb3"], body))
    return out

# ---------------------------------------------------------------------------
# Extra generic ops: accelerations, layout, reductions, backward helpers
# ---------------------------------------------------------------------------

def emit_extra_ops_kernels():
    out = []

    # ACC: dst[offset + coord] += src1[coord] (src1 region overlays a contiguous dst)
    out.append(emit_kernel("k_acc_add",
        ["const u8 * src1", "u8 * dst",
         "u32 ne10", "u32 ne11", "u32 ne12", "u32 ne13",
         "u64 r_nb1", "u64 r_nb2", "u64 r_nb3", "u64 offset",
         "u64 s_nb1", "u64 s_nb2", "u64 s_nb3"], """
    u64 i = (u64) WG_X() * 256u + LID_X();
    u64 total = (u64) ne10 * ne11 * ne12 * ne13;
    if (i >= total) return;
    u64 t = i;
    u32 i0 = (u32) (t % ne10); t /= ne10;
    u32 i1 = (u32) (t % ne11); t /= ne11;
    u32 i2 = (u32) (t % ne12); t /= ne12;
    u32 i3 = (u32) t;
    u64 soff = (u64) i0 * 4u + (u64) i1 * s_nb1 + (u64) i2 * s_nb2 + (u64) i3 * s_nb3;
    u64 doff = offset + (u64) i0 * 4u + (u64) i1 * r_nb1 + (u64) i2 * r_nb2 + (u64) i3 * r_nb3;
    *(float *) (dst + doff) += *(const float *) (src1 + soff);
"""))

    # SET region: raw 4-byte copy into strided region
    out.append(emit_kernel("k_set_region",
        ["const u8 * src1", "u8 * dst",
         "u32 ne10", "u32 ne11", "u32 ne12", "u32 ne13",
         "u64 r_nb1", "u64 r_nb2", "u64 r_nb3", "u64 offset",
         "u64 s_nb1", "u64 s_nb2", "u64 s_nb3"], """
    u64 i = (u64) WG_X() * 256u + LID_X();
    u64 total = (u64) ne10 * ne11 * ne12 * ne13;
    if (i >= total) return;
    u64 t = i;
    u32 i0 = (u32) (t % ne10); t /= ne10;
    u32 i1 = (u32) (t % ne11); t /= ne11;
    u32 i2 = (u32) (t % ne12); t /= ne12;
    u32 i3 = (u32) t;
    u64 soff = (u64) i0 * 4u + (u64) i1 * s_nb1 + (u64) i2 * s_nb2 + (u64) i3 * s_nb3;
    u64 doff = offset + (u64) i0 * 4u + (u64) i1 * r_nb1 + (u64) i2 * r_nb2 + (u64) i3 * r_nb3;
    *(u32 *) (dst + doff) = *(const u32 *) (src1 + soff);
"""))

    # SUM: 256-thread parallel double-precision reduction (fast contiguous f32x4 + general)
    out.append(emit_kernel("k_sum_generic",
        ["const u8 * a", "u8 * dst", "u32 type",
         "u32 ne0", "u32 ne1", "u32 ne2", "u32 ne3",
         "u64 a_nb0", "u64 a_nb1", "u64 a_nb2", "u64 a_nb3"], """
    const u32 tid = LID_X();
    const u32 lane = tid & 31u;
    const u32 wid = tid >> 5;
    const u64 total = (u64) ne0 * ne1 * ne2 * ne3;
    const u64 esz = (u64)type_elem_size_(type);
    const bool contig = (a_nb0 == esz) && (a_nb1 == (u64)ne0 * a_nb0) &&
                        (a_nb2 == (u64)ne1 * a_nb1) && (a_nb3 == (u64)ne2 * a_nb2);
    double sum = 0.0;
    if (contig && type == 0u && (((u64)a & 15u) == 0u)) {
        const u64 n4 = total >> 2;
        const f32x4 * ap4 = (const f32x4 *)a;
        for (u64 i4 = tid; i4 < n4; i4 += 256u) {
            f32x4 v = ap4[i4];
            sum += ((double)v[0] + (double)v[1]) + ((double)v[2] + (double)v[3]);
        }
        const u64 base = n4 << 2;
        if (base + tid < total) sum += (double)((const float *)a)[base + tid];
    } else if (contig) {
        for (u64 idx = tid; idx < total; idx += 256u) {
            sum += (double) load_float_type(a, idx * esz, type);
        }
    } else if (total <= 0xffffffffull) {
        u32 tot32 = (u32) total;
        for (u32 idx = tid; idx < tot32; idx += 256u) {
            u32 t = idx;
            u32 i0 = t % ne0; t /= ne0;
            u32 i1 = t % ne1; t /= ne1;
            u32 i2 = t % ne2; u32 i3 = t / ne2;
            u64 off = (u64) i0 * a_nb0 + (u64) i1 * a_nb1 + (u64) i2 * a_nb2 + (u64) i3 * a_nb3;
            sum += (double) load_float_type(a, off, type);
        }
    } else {
        for (u64 idx = tid; idx < total; idx += 256u) {
            u64 t = idx;
            u32 i0 = (u32) (t % ne0); t /= ne0;
            u32 i1 = (u32) (t % ne1); t /= ne1;
            u32 i2 = (u32) (t % ne2); u32 i3 = (u32) (t / ne2);
            u64 off = (u64) i0 * a_nb0 + (u64) i1 * a_nb1 + (u64) i2 * a_nb2 + (u64) i3 * a_nb3;
            sum += (double) load_float_type(a, off, type);
        }
    }
    double ws = warp_sum_f64_(sum, lane);
    if (lane == 0u) lds_double[wid] = ws;
    BARRIER();
    if (tid == 0u) {
        double tot = lds_double[0] + lds_double[1] + lds_double[2] + lds_double[3]
                   + lds_double[4] + lds_double[5] + lds_double[6] + lds_double[7];
        store_float_type(dst, 0, type, (float) tot);
    }
"""))

    # CUMSUM F32: parallel 32-lane warp inclusive prefix scan
    out.append(emit_kernel("k_cumsum_f32",
        ["const u8 * a", "u8 * dst",
         "u32 ne0", "u32 ne1", "u32 ne2", "u32 ne3",
         "u64 s_nb1", "u64 s_nb2", "u64 s_nb3",
         "u64 d_nb1", "u64 d_nb2", "u64 d_nb3"], """
    const u32 lane = LID_X();
    const u32 row = WG_X();
    const u32 rows = ne1 * ne2 * ne3;
    if (row >= rows) return;
    u32 t = row;
    u32 i1 = t % ne1; t /= ne1;
    u32 i2 = t % ne2;
    u32 i3 = t / ne2;
    const float * sp = (const float *) (a + (u64) i1 * s_nb1 + (u64) i2 * s_nb2 + (u64) i3 * s_nb3);
    float * dp = (float *) (dst + (u64) i1 * d_nb1 + (u64) i2 * d_nb2 + (u64) i3 * d_nb3);
    float carry = 0.0f;
    for (u32 base = 0u; base < ne0; base += 32u) {
        u32 idx = base + lane;
        float v = (idx < ne0) ? sp[idx] : 0.0f;
        union { float f; u32 u; } a_, b_;
        a_.f = v;
        for (u32 d = 1u; d < 32u; d <<= 1) {
            u32 src_lane = lane >= d ? (lane - d) : 0u;
            b_.u = (u32) __builtin_amdgcn_ds_bpermute((int) (src_lane * 4u), (int) a_.u);
            if (lane >= d) a_.f += b_.f;
        }
        float outv = a_.f + carry;
        if (idx < ne0) dp[idx] = outv;
        b_.u = (u32) __builtin_amdgcn_ds_bpermute(31 * 4, (int) a_.u);
        carry += b_.f;
    }
"""))

    # COUNT_EQUAL I32 -> I64 (256-thread parallel, fast contiguous u32x4)
    out.append(emit_kernel("k_count_equal_i32",
        ["const u8 * a", "const u8 * b", "u8 * dst",
         "u32 ne0", "u32 ne1", "u32 ne2", "u32 ne3",
         "u64 a_nb0", "u64 a_nb1", "u64 a_nb2", "u64 a_nb3",
         "u64 b_nb0", "u64 b_nb1", "u64 b_nb2", "u64 b_nb3"], """
    const u32 tid = LID_X();
    const u32 lane = tid & 31u;
    const u32 wid = tid >> 5;
    const u64 total = (u64) ne0 * ne1 * ne2 * ne3;
    const bool contig = (a_nb0 == 4u) && (b_nb0 == 4u) &&
                        (a_nb1 == (u64)ne0 * 4u) && (b_nb1 == (u64)ne0 * 4u) &&
                        (a_nb2 == (u64)ne1 * a_nb1) && (b_nb2 == (u64)ne1 * b_nb1) &&
                        (a_nb3 == (u64)ne2 * a_nb2) && (b_nb3 == (u64)ne2 * b_nb2);
    i64 count = 0;
    if (contig && ((((u64)a | (u64)b) & 15u) == 0u)) {
        const u64 n4 = total >> 2;
        const u32x4 * ap4 = (const u32x4 *)a;
        const u32x4 * bp4 = (const u32x4 *)b;
        for (u64 i4 = tid; i4 < n4; i4 += 256u) {
            u32x4 va = ap4[i4], vb = bp4[i4];
            count += (i64)(va[0] == vb[0]) + (i64)(va[1] == vb[1])
                   + (i64)(va[2] == vb[2]) + (i64)(va[3] == vb[3]);
        }
        const u64 base = n4 << 2;
        if (base + tid < total && ((const i32 *)a)[base + tid] == ((const i32 *)b)[base + tid]) count++;
    } else if (contig) {
        const i32 * ap = (const i32 *)a, * bp = (const i32 *)b;
        for (u64 idx = tid; idx < total; idx += 256u) {
            if (ap[idx] == bp[idx]) count++;
        }
    } else {
        for (u64 idx = tid; idx < total; idx += 256u) {
            u64 t = idx;
            u32 i0 = (u32) (t % ne0); t /= ne0;
            u32 i1 = (u32) (t % ne1); t /= ne1;
            u32 i2 = (u32) (t % ne2); u32 i3 = (u32) (t / ne2);
            u64 ao = (u64) i0 * a_nb0 + (u64) i1 * a_nb1 + (u64) i2 * a_nb2 + (u64) i3 * a_nb3;
            u64 bo = (u64) i0 * b_nb0 + (u64) i1 * b_nb1 + (u64) i2 * b_nb2 + (u64) i3 * b_nb3;
            if (*(const i32 *) (a + ao) == *(const i32 *) (b + bo)) count++;
        }
    }
    i64 wc = warp_sum_i64_(count, lane);
    if (lane == 0u) ((i64 *) lds_double)[wid] = wc;
    BARRIER();
    if (tid == 0u) {
        i64 * ld = (i64 *) lds_double;
        *(i64 *) dst = ld[0] + ld[1] + ld[2] + ld[3] + ld[4] + ld[5] + ld[6] + ld[7];
    }
"""))

    # REPEAT: dst is src tiled
    out.append(emit_kernel("k_repeat_generic",
        ["const u8 * a", "u8 * dst", "u32 type",
         "u32 ne0", "u32 ne1", "u32 ne2", "u32 ne3",
         "u32 a_ne0", "u32 a_ne1", "u32 a_ne2", "u32 a_ne3",
         "u64 a_nb0", "u64 a_nb1", "u64 a_nb2", "u64 a_nb3",
         "u64 d_nb0", "u64 d_nb1", "u64 d_nb2", "u64 d_nb3"], """
    u64 i = (u64) WG_X() * 256u + LID_X();
    u64 total = (u64) ne0 * ne1 * ne2 * ne3;
    if (i >= total) return;
    u64 t = i;
    u32 i0 = (u32) (t % ne0); t /= ne0;
    u32 i1 = (u32) (t % ne1); t /= ne1;
    u32 i2 = (u32) (t % ne2); t /= ne2;
    u32 i3 = (u32) t;
    u32 j0 = i0 % a_ne0, j1 = i1 % a_ne1, j2 = i2 % a_ne2, j3 = i3 % a_ne3;
    u64 soff = (u64) j0 * a_nb0 + (u64) j1 * a_nb1 + (u64) j2 * a_nb2 + (u64) j3 * a_nb3;
    u64 doff = (u64) i0 * d_nb0 + (u64) i1 * d_nb1 + (u64) i2 * d_nb2 + (u64) i3 * d_nb3;
    if (type == 3u) { *(i32 *) (dst + doff) = *(const i32 *) (a + soff); return; }
    if (type == 5u) { *(i16 *) (dst + doff) = *(const i16 *) (a + soff); return; }
    float v = load_float_type(a, soff, type);
    store_float_type(dst, doff, type, v);
"""))

    # REPEAT_BACK F32: sum repeated source entries
    out.append(emit_kernel("k_repeat_back_f32",
        ["const u8 * a", "u8 * dst",
         "u32 ne0", "u32 ne1", "u32 ne2", "u32 ne3",
         "u32 nr0", "u32 nr1", "u32 nr2", "u32 nr3",
         "u64 a_nb0", "u64 a_nb1", "u64 a_nb2", "u64 a_nb3",
         "u64 d_nb0", "u64 d_nb1", "u64 d_nb2", "u64 d_nb3"], """
    u64 i = (u64) WG_X() * 256u + LID_X();
    u64 total = (u64) ne0 * ne1 * ne2 * ne3;
    if (i >= total) return;
    u64 t = i;
    u32 i0 = (u32) (t % ne0); t /= ne0;
    u32 i1 = (u32) (t % ne1); t /= ne1;
    u32 i2 = (u32) (t % ne2); t /= ne2;
    u32 i3 = (u32) t;
    float sum = 0.0f;
    for (u32 k3 = 0; k3 < nr3; ++k3)
    for (u32 k2 = 0; k2 < nr2; ++k2)
    for (u32 k1 = 0; k1 < nr1; ++k1)
    for (u32 k0 = 0; k0 < nr0; ++k0) {
        u64 off = (u64) (i0 + k0 * ne0) * a_nb0 + (u64) (i1 + k1 * ne1) * a_nb1
                + (u64) (i2 + k2 * ne2) * a_nb2 + (u64) (i3 + k3 * ne3) * a_nb3;
        sum += *(const float *) (a + off);
    }
    u64 doff = (u64) i0 * d_nb0 + (u64) i1 * d_nb1 + (u64) i2 * d_nb2 + (u64) i3 * d_nb3;
    *(float *) (dst + doff) = sum;
"""))

    out.append(emit_kernel("k_act_back_f32",
        ["const u8 * grad", "const u8 * xp", "u8 * dst", "u32 type",
         "u32 ne0", "u32 ne1", "u32 ne2", "u32 ne3",
         "u64 g_nb0", "u64 g_nb1", "u64 g_nb2", "u64 g_nb3",
         "u64 x_nb0", "u64 x_nb1", "u64 x_nb2", "u64 x_nb3",
         "u64 d_nb0", "u64 d_nb1", "u64 d_nb2", "u64 d_nb3", "u32 is_silu"], """
    u64 i = (u64) WG_X() * 256u + LID_X();
    u64 total = (u64) ne0 * ne1 * ne2 * ne3;
    if (i >= total) return;
    u64 t = i;
    u32 i0 = (u32) (t % ne0); t /= ne0;
    u32 i1 = (u32) (t % ne1); t /= ne1;
    u32 i2 = (u32) (t % ne2); t /= ne2;
    u32 i3 = (u32) t;
    u64 go = (u64) i0 * g_nb0 + (u64) i1 * g_nb1 + (u64) i2 * g_nb2 + (u64) i3 * g_nb3;
    u64 xo = (u64) i0 * x_nb0 + (u64) i1 * x_nb1 + (u64) i2 * x_nb2 + (u64) i3 * x_nb3;
    u64 doff = (u64) i0 * d_nb0 + (u64) i1 * d_nb1 + (u64) i2 * d_nb2 + (u64) i3 * d_nb3;
    float dy = load_float_type(grad, go, type);
    float x = load_float_type(xp, xo, type);
    float s = 1.0f / (1.0f + expf(-x));
    float y = is_silu ? (dy * s * (1.0f + x * (1.0f - s))) : (dy * s * (1.0f - s));
    store_float_type(dst, doff, type, y);
"""))

    # RMS_NORM_BACK F32
    out.append(emit_kernel("k_rms_norm_back_f32",
        ["const u8 * grad", "const u8 * x", "u8 * dst",
         "u32 ne0", "u32 ne1", "u32 ne2", "u32 ne3",
         "u64 g_nb1", "u64 g_nb2", "u64 g_nb3",
         "u64 x_nb1", "u64 x_nb2", "u64 x_nb3",
         "u64 d_nb1", "u64 d_nb2", "u64 d_nb3", "float eps"], """
    u32 lane = LID_X();
    u32 row = WG_X();
    u32 rows = ne1 * ne2 * ne3;
    if (row >= rows) return;
    u32 t = row;
    u32 i1 = t % ne1; t /= ne1;
    u32 i2 = t % ne2;
    u32 i3 = t / ne2;
    const float * dz = (const float *) (grad + (u64) i1 * g_nb1 + (u64) i2 * g_nb2 + (u64) i3 * g_nb3);
    const float * xp = (const float *) (x + (u64) i1 * x_nb1 + (u64) i2 * x_nb2 + (u64) i3 * x_nb3);
    float * dx = (float *) (dst + (u64) i1 * d_nb1 + (u64) i2 * d_nb2 + (u64) i3 * d_nb3);
    double sum_xx = 0.0, sum_xdz = 0.0;
    for (u32 i = lane; i < ne0; i += 32u) {
        double xv = (double) xp[i];
        sum_xx += xv * xv;
        sum_xdz += xv * (double) dz[i];
    }
    double sxx = warp_sum_f64_(sum_xx, lane);
    double sxdz = warp_sum_f64_(sum_xdz, lane);
    float mean_eps = (float) (sxx / (double) ne0) + eps;
    float sum_eps = (float) (sxx + (double) eps * (double) ne0);
    float rrms = (mean_eps > 0.0f) ? (1.0f / sqrtf(mean_eps)) : 0.0f;
    float scale_x = (sum_eps > 0.0f) ? ((float) (-sxdz) / sum_eps) : 0.0f;
    for (u32 i = lane; i < ne0; i += 32u) {
        dx[i] = (dz[i] + xp[i] * scale_x) * rrms;
    }
"""))

    # GROUP_NORM F32: flattened 256-thread coalesced f32x4 (100% lane utilization, FP32, 64B LDS -> 10x+ faster!)
    out.append(emit_kernel("k_group_norm_f32",
        ["const u8 * a", "u8 * dst",
         "u32 ne0", "u32 ne1", "u32 ne2", "u32 ne3",
         "u32 n_groups", "float eps",
         "u64 s_nb1", "u64 s_nb2", "u64 s_nb3",
         "u64 d_nb1", "u64 d_nb2", "u64 d_nb3"], """
    __attribute__((address_space(3), aligned(16))) static float lds_s[8];
    __attribute__((address_space(3), aligned(16))) static float lds_v[8];
    const u32 tid = LID_X();
    const u32 lane = tid & 31u;
    const u32 wid = tid >> 5;
    const u32 wg = WG_X();
    const u32 g = wg % n_groups;
    const u32 i3 = wg / n_groups;
    if (i3 >= ne3) return;
    const u32 step = (ne2 + n_groups - 1u) / n_groups;
    const u32 c0 = g * step;
    u32 c1 = c0 + step;
    if (c1 > ne2) c1 = ne2;
    if (c0 >= c1) return;
    const u32 nc = c1 - c0;
    const u64 total_group = (u64) ne0 * ne1 * nc;
    const u8 * a3 = a + (u64) i3 * s_nb3;
    u8 * d3 = dst + (u64) i3 * d_nb3;
    const u8 * ag = a3 + (u64) c0 * s_nb2;
    u8 * dg = d3 + (u64) c0 * d_nb2;
    const bool contig = (s_nb1 == (u64)ne0 * 4u && d_nb1 == (u64)ne0 * 4u &&
                         (nc == 1u || (s_nb2 == (u64)ne0 * ne1 * 4u && d_nb2 == (u64)ne0 * ne1 * 4u)));
    if (contig && (total_group & 3ull) == 0ull && ((((u64)ag) | ((u64)dg)) & 15u) == 0u) {
        const f32x4 * sp4 = (const f32x4 *) ag;
        f32x4 * dp4 = (f32x4 *) dg;
        const u64 n4 = total_group >> 2;
        float sum = 0.0f;
        for (u64 idx = tid; idx < n4; idx += 256u) {
            f32x4 v = sp4[idx];
            sum += v[0] + v[1] + v[2] + v[3];
        }
        float ws = warp_sum_(sum, lane);
        if (lane == 0u) lds_s[wid] = ws;
        BARRIER();
        float mean = (lds_s[0] + lds_s[1] + lds_s[2] + lds_s[3]
                    + lds_s[4] + lds_s[5] + lds_s[6] + lds_s[7]) / (float) total_group;
        float sum2 = 0.0f;
        for (u64 idx = tid; idx < n4; idx += 256u) {
            f32x4 d = sp4[idx] - mean;
            sum2 += d[0]*d[0] + d[1]*d[1] + d[2]*d[2] + d[3]*d[3];
        }
        float wv = warp_sum_(sum2, lane);
        if (lane == 0u) lds_v[wid] = wv;
        BARRIER();
        float tot_v = lds_v[0] + lds_v[1] + lds_v[2] + lds_v[3]
                    + lds_v[4] + lds_v[5] + lds_v[6] + lds_v[7];
        float scale = fast_rsqrtf_(tot_v / (float) total_group + eps);
        for (u64 idx = tid; idx < n4; idx += 256u) dp4[idx] = (sp4[idx] - mean) * scale;
        return;
    }
    const u64 plane = (u64)ne0 * (u64)ne1;
    float sum = 0.0f;
    for (u64 k = tid; k < total_group; k += 256u) {
        u32 c = (u32)(k / plane);
        u64 rem = k - (u64)c * plane;
        u32 i1 = rem / ne0;
        u32 i0 = rem - i1 * ne0;
        sum += ((const float *)(a3 + (u64)(c0 + c) * s_nb2 + (u64)i1 * s_nb1))[i0];
    }
    float ws = warp_sum_(sum, lane);
    if (lane == 0u) lds_s[wid] = ws;
    BARRIER();
    float mean = (lds_s[0] + lds_s[1] + lds_s[2] + lds_s[3]
                + lds_s[4] + lds_s[5] + lds_s[6] + lds_s[7]) / (float) total_group;
    float sum2 = 0.0f;
    for (u64 k = tid; k < total_group; k += 256u) {
        u32 c = (u32)(k / plane);
        u32 rem = (u32)(k - (u64)c * plane);
        u32 i1 = rem / ne0;
        u32 i0 = rem - i1 * ne0;
        float v = ((const float *)(a3 + (u64)(c0 + c) * s_nb2 + (u64)i1 * s_nb1))[i0] - mean;
        sum2 += v * v;
    }
    float wv = warp_sum_(sum2, lane);
    if (lane == 0u) lds_v[wid] = wv;
    BARRIER();
    float tot_v = lds_v[0] + lds_v[1] + lds_v[2] + lds_v[3]
                + lds_v[4] + lds_v[5] + lds_v[6] + lds_v[7];
    float scale = fast_rsqrtf_(tot_v / (float) total_group + eps);
    for (u64 k = tid; k < total_group; k += 256u) {
        u32 c = (u32)(k / plane);
        u32 rem = (u32)(k - (u64)c * plane);
        u32 i1 = rem / ne0;
        u32 i0 = rem - i1 * ne0;
        float v = ((const float *)(a3 + (u64)(c0 + c) * s_nb2 + (u64)i1 * s_nb1))[i0];
        ((float *)(d3 + (u64)(c0 + c) * d_nb2 + (u64)i1 * d_nb1))[i0] = (v - mean) * scale;
    }
"""))

    # L2_NORM F32 (fast 256-thread f32x4 register-cached + generic fallback)
    out.append(emit_kernel("k_l2_norm_f32_v4_256",
        ["const u8 * a", "u8 * dst",
         "u32 ne0", "u32 ne1", "u32 ne2", "u32 ne3", "float eps",
         "u64 s_nb1", "u64 s_nb2", "u64 s_nb3",
         "u64 d_nb1", "u64 d_nb2", "u64 d_nb3"], """
    __attribute__((address_space(3), aligned(16))) static float lds_w[8];
    const u32 tid = LID_X();
    const u32 lane = tid & 31u;
    const u32 wid = tid >> 5;
    const u32 row = WG_X();
    const u32 rows = ne1 * ne2 * ne3;
    if (row >= rows) return;
    u32 t = row;
    u32 i1 = t % ne1; t /= ne1;
    u32 i2 = t % ne2;
    u32 i3 = t / ne2;
    const f32x4 * xp4 = (const f32x4 *)(a + (u64)i1 * s_nb1 + (u64)i2 * s_nb2 + (u64)i3 * s_nb3);
    f32x4 * yp4 = (f32x4 *)(dst + (u64)i1 * d_nb1 + (u64)i2 * d_nb2 + (u64)i3 * d_nb3);
    const u32 n4 = ne0 >> 2;
    if (n4 <= 1024u) {
        f32x4 buf[4];
        float sum = 0.0f;
        u32 cnt = 0u;
        for (u32 idx = tid; idx < n4; idx += 256u) {
            f32x4 v = xp4[idx];
            buf[cnt++] = v;
            sum += v[0]*v[0] + v[1]*v[1] + v[2]*v[2] + v[3]*v[3];
        }
        float ws = warp_sum_(sum, lane);
        if (lane == 0u) lds_w[wid] = ws;
        BARRIER();
        float tot = lds_w[0] + lds_w[1] + lds_w[2] + lds_w[3]
                  + lds_w[4] + lds_w[5] + lds_w[6] + lds_w[7];
        float denom_ = fmaxf_(tot, eps * eps); float scale = (denom_ > 0.0f) ? fast_rsqrtf_(denom_) : 0.0f;
        u32 j = 0u;
        for (u32 idx = tid; idx < n4; idx += 256u) yp4[idx] = buf[j++] * scale;
    } else {
        float sum = 0.0f;
        for (u32 idx = tid; idx < n4; idx += 256u) {
            f32x4 v = xp4[idx];
            sum += v[0]*v[0] + v[1]*v[1] + v[2]*v[2] + v[3]*v[3];
        }
        float ws = warp_sum_(sum, lane);
        if (lane == 0u) lds_w[wid] = ws;
        BARRIER();
        float tot = lds_w[0] + lds_w[1] + lds_w[2] + lds_w[3]
                  + lds_w[4] + lds_w[5] + lds_w[6] + lds_w[7];
        float denom_ = fmaxf_(tot, eps * eps); float scale = (denom_ > 0.0f) ? fast_rsqrtf_(denom_) : 0.0f;
        for (u32 idx = tid; idx < n4; idx += 256u) yp4[idx] = xp4[idx] * scale;
    }
"""))
    out.append(emit_kernel("k_l2_norm_f32",
        ["const u8 * a", "u8 * dst",
         "u32 ne0", "u32 ne1", "u32 ne2", "u32 ne3", "float eps",
         "u64 s_nb0", "u64 s_nb1", "u64 s_nb2", "u64 s_nb3",
         "u64 d_nb0", "u64 d_nb1", "u64 d_nb2", "u64 d_nb3"], """
    u32 lane = LID_X();
    u32 row = WG_X();
    u32 rows = ne1 * ne2 * ne3;
    if (row >= rows) return;
    u32 t = row;
    u32 i1 = t % ne1; t /= ne1;
    u32 i2 = t % ne2;
    u32 i3 = t / ne2;
    u64 sbase = (u64) i1 * s_nb1 + (u64) i2 * s_nb2 + (u64) i3 * s_nb3;
    u64 dbase = (u64) i1 * d_nb1 + (u64) i2 * d_nb2 + (u64) i3 * d_nb3;
    double sum = 0.0;
    for (u32 i = lane; i < ne0; i += 32u) {
        double x = (double) *(const float *) (a + sbase + (u64) i * s_nb0);
        sum += x * x;
    }
    float norm = sqrtf((float) warp_sum_f64_(sum, lane));
    float denom_ = fmaxf_(norm, eps); float scale = (denom_ > 0.0f) ? (1.0f / denom_) : 0.0f;
    for (u32 i = lane; i < ne0; i += 32u) {
        float x = *(const float *) (a + sbase + (u64) i * s_nb0);
        *(float *) (dst + dbase + (u64) i * d_nb0) = x * scale;
    }
"""))

    # SOFT_MAX_BACK F32
    out.append(emit_kernel("k_softmax_back_f32",
        ["const u8 * dy", "const u8 * y", "u8 * dx",
         "u32 ne0", "u32 ne1", "u32 ne2", "u32 ne3",
         "u64 dy_nb1", "u64 dy_nb2", "u64 dy_nb3",
         "u64 y_nb1", "u64 y_nb2", "u64 y_nb3",
         "u64 d_nb1", "u64 d_nb2", "u64 d_nb3",
         "float scale"], """
    u32 lane = LID_X();
    u32 row = WG_X();
    u32 rows = ne1 * ne2 * ne3;
    if (row >= rows) return;
    u32 t = row;
    u32 i1 = t % ne1; t /= ne1;
    u32 i2 = t % ne2;
    u32 i3 = t / ne2;
    const float * dyp = (const float *) (dy + (u64) i1 * dy_nb1 + (u64) i2 * dy_nb2 + (u64) i3 * dy_nb3);
    const float * yp = (const float *) (y + (u64) i1 * y_nb1 + (u64) i2 * y_nb2 + (u64) i3 * y_nb3);
    float * dxp = (float *) (dx + (u64) i1 * d_nb1 + (u64) i2 * d_nb2 + (u64) i3 * d_nb3);
    double dot = 0.0;
    for (u32 i = lane; i < ne0; i += 32u) dot += (double) yp[i] * (double) dyp[i];
    float d = (float) warp_sum_f64_(dot, lane);
    for (u32 i = lane; i < ne0; i += 32u) dxp[i] = scale * (dyp[i] - d) * yp[i];
"""))

    # DIAG for float types
    out.append(emit_kernel("k_diag_generic",
        ["const u8 * a", "u8 * dst", "u32 type",
         "u32 ne0", "u32 ne1", "u32 ne2", "u32 ne3",
         "u64 s_nb2", "u64 s_nb3",
         "u64 d_nb0", "u64 d_nb1", "u64 d_nb2", "u64 d_nb3"], """
    u64 i = (u64) WG_X() * 256u + LID_X();
    u64 total = (u64) ne0 * ne1 * ne2 * ne3;
    if (i >= total) return;
    u64 t = i;
    u32 i0 = (u32) (t % ne0); t /= ne0;
    u32 i1 = (u32) (t % ne1); t /= ne1;
    u32 i2 = (u32) (t % ne2); t /= ne2;
    u32 i3 = (u32) t;
    u32 es = (type == 0u) ? 4u : (type == 4u ? 1u : 2u);
    u64 doff = (u64) i0 * d_nb0 + (u64) i1 * d_nb1 + (u64) i2 * d_nb2 + (u64) i3 * d_nb3;
    if (i0 == i1) {
        u64 soff = (u64) i0 * es + (u64) i2 * s_nb2 + (u64) i3 * s_nb3;
        float v = load_float_type(a, soff, type);
        store_float_type(dst, doff, type, v);
    } else {
        store_float_type(dst, doff, type, 0.0f);
    }
"""))

    # OUT_PROD generic (all 30 quant/FP src0 types via flash_dq_type_)
    out.append(emit_kernel("k_out_prod_generic",
        ["const u8 * a", "const u8 * b", "u8 * c",
         "u32 m", "u32 n", "u32 k", "u32 batch2", "u32 batch3",
         "u32 dps2", "u32 dps3", "u32 btype",
         "u64 a_nb1", "u64 a_nb2", "u64 a_nb3",
         "u64 b_nb0", "u64 b_nb1", "u64 b_nb2", "u64 b_nb3",
         "u64 c_nb0", "u64 c_nb1", "u64 c_nb2", "u64 c_nb3",
         "u32 atype"], """
    u64 i = (u64) WG_X() * 256u + LID_X();
    u64 total = (u64) m * n * batch2 * batch3;
    if (i >= total) return;
    u64 t = i;
    u32 i0 = (u32) (t % m); t /= m;
    u32 i1 = (u32) (t % n); t /= n;
    u32 i2 = (u32) (t % batch2); t /= batch2;
    u32 i3 = (u32) t;
    u32 a2 = i2 / dps2;
    u32 a3 = i3 / dps3;
    u32 BLK, BLKB, BSH;
    flash_type_info_(atype, &BLK, &BLKB, &BSH);
    float acc = 0.0f;
    u32 bi = i0 >> BSH;
    u32 jj = i0 & (BLK - 1u);
    for (u32 i01 = 0; i01 < k; ++i01) {
        u64 aoff = (u64) bi * (u64) BLKB + (u64) i01 * a_nb1 + (u64) a2 * a_nb2 + (u64) a3 * a_nb3;
        float av = flash_dq_type_(atype, a + aoff, jj);
        u64 boff = (u64) i1 * b_nb0 + (u64) i01 * b_nb1 + (u64) i2 * b_nb2 + (u64) i3 * b_nb3;
        float bv = load_float_type(b, boff, btype);
        acc += av * bv;
    }
    u64 coff = (u64) i0 * c_nb0 + (u64) i1 * c_nb1 + (u64) i2 * c_nb2 + (u64) i3 * c_nb3;
    *(float *) (c + coff) = acc;
"""))

    # GET_ROWS_BACK F32 output (src0 grad F32/F16)
    out.append(emit_kernel("k_get_rows_back_f32",
        ["const u8 * a", "const u8 * rows", "u8 * dst",
         "u32 stype", "u32 ne0", "u32 ne1", "u32 nr_total",
         "u64 a_nb1", "u64 rows_nb0", "u64 rows_nb1", "u32 rows_ne0"], """
    u64 i = (u64) WG_X() * 256u + LID_X();
    u64 total = (u64) ne0 * ne1;
    if (i >= total) return;
    u32 col = (u32) (i % ne0);
    u32 row = (u32) (i / ne0);
    float sum = 0.0f;
    for (u32 r = 0; r < nr_total; ++r) {
        u32 r0 = r % rows_ne0;
        u32 r1 = r / rows_ne0;
        i32 target = *(const i32 *) (rows + (u64) r0 * rows_nb0 + (u64) r1 * rows_nb1);
        if ((u32) target == row) {
            u64 off = (u64) r * a_nb1 + (u64) col * ((stype == 0u) ? 4u : 2u);
            sum += load_float_type(a, off, stype);
        }
    }
    *(float *) (dst + i * 4u) = sum;
"""))

    return out

def emit_layout_kernels():
    out = []

    out.append(emit_kernel("k_pad_f32",
        ["const u8 * src", "u8 * dst",
         "u32 ne0", "u32 ne1", "u32 ne2", "u32 ne3",
         "u32 s_ne0", "u32 s_ne1", "u32 s_ne2", "u32 s_ne3",
         "i32 lp0", "i32 lp1", "i32 lp2", "i32 lp3", "u32 circular",
         "u64 s_nb0", "u64 s_nb1", "u64 s_nb2", "u64 s_nb3"], """
    u64 idx = (u64) WG_X() * 256u + LID_X();
    u64 total = (u64) ne0 * ne1 * ne2 * ne3;
    if (idx >= total) return;
    u64 t = idx;
    u32 i0 = (u32) (t % ne0); t /= ne0;
    u32 i1 = (u32) (t % ne1); t /= ne1;
    u32 i2 = (u32) (t % ne2); t /= ne2;
    u32 i3 = (u32) t;
    i64 s0, s1, s2, s3;
    if (circular) {
        i64 c0 = (i64) i0 - (i64) lp0; c0 %= (i64) s_ne0; if (c0 < 0) c0 += s_ne0;
        i64 c1 = (i64) i1 - (i64) lp1; c1 %= (i64) s_ne1; if (c1 < 0) c1 += s_ne1;
        i64 c2 = (i64) i2 - (i64) lp2; c2 %= (i64) s_ne2; if (c2 < 0) c2 += s_ne2;
        i64 c3 = (i64) i3 - (i64) lp3; c3 %= (i64) s_ne3; if (c3 < 0) c3 += s_ne3;
        s0 = c0; s1 = c1; s2 = c2; s3 = c3;
    } else {
        i64 c0 = (i64) i0 - (i64) lp0;
        i64 c1 = (i64) i1 - (i64) lp1;
        i64 c2 = (i64) i2 - (i64) lp2;
        i64 c3 = (i64) i3 - (i64) lp3;
        if (c0 < 0 || c0 >= (i64) s_ne0 || c1 < 0 || c1 >= (i64) s_ne1 ||
            c2 < 0 || c2 >= (i64) s_ne2 || c3 < 0 || c3 >= (i64) s_ne3) {
            *(float *) (dst + idx * 4u) = 0.0f;
            return;
        }
        s0 = c0; s1 = c1; s2 = c2; s3 = c3;
    }
    u64 off = (u64) s0 * s_nb0 + (u64) s1 * s_nb1 + (u64) s2 * s_nb2 + (u64) s3 * s_nb3;
    *(float *) (dst + idx * 4u) = *(const float *) (src + off);
"""))

    out.append(emit_kernel("k_pad_reflect_f32",
        ["const u8 * src", "u8 * dst",
         "u32 ne0", "u32 ne1", "u32 ne2", "u32 ne3",
         "u32 s_ne0", "u32 p0", "u32 p1",
         "u64 s_nb0", "u64 s_nb1", "u64 s_nb2", "u64 s_nb3"], """
    u64 idx = (u64) WG_X() * 256u + LID_X();
    u64 total = (u64) ne0 * ne1 * ne2 * ne3;
    if (idx >= total) return;
    u64 t = idx;
    u32 i0 = (u32) (t % ne0); t /= ne0;
    u32 i1 = (u32) (t % ne1); t /= ne1;
    u32 i2 = (u32) (t % ne2); t /= ne2;
    u32 i3 = (u32) t;
    u32 s0;
    if (i0 < p0) s0 = p0 - i0;
    else if (i0 >= p0 + s_ne0) {
        u32 tt = i0 - (p0 + s_ne0 - 1u);
        s0 = s_ne0 - 1u - tt;
    } else s0 = i0 - p0;
    u64 off = (u64) s0 * s_nb0 + (u64) i1 * s_nb1 + (u64) i2 * s_nb2 + (u64) i3 * s_nb3;
    *(float *) (dst + idx * 4u) = *(const float *) (src + off);
"""))

    out.append(emit_kernel("k_roll_f32",
        ["const u8 * src", "u8 * dst",
         "u32 ne0", "u32 ne1", "u32 ne2", "u32 ne3",
         "i32 sh0", "i32 sh1", "i32 sh2", "i32 sh3",
         "u64 s_nb0", "u64 s_nb1", "u64 s_nb2", "u64 s_nb3"], """
    u64 idx = (u64) WG_X() * 256u + LID_X();
    u64 total = (u64) ne0 * ne1 * ne2 * ne3;
    if (idx >= total) return;
    u64 t = idx;
    u32 i0 = (u32) (t % ne0); t /= ne0;
    u32 i1 = (u32) (t % ne1); t /= ne1;
    u32 i2 = (u32) (t % ne2); t /= ne2;
    u32 i3 = (u32) t;
    i64 c0 = (i64) i0 - sh0; c0 %= (i64) ne0; if (c0 < 0) c0 += ne0;
    i64 c1 = (i64) i1 - sh1; c1 %= (i64) ne1; if (c1 < 0) c1 += ne1;
    i64 c2 = (i64) i2 - sh2; c2 %= (i64) ne2; if (c2 < 0) c2 += ne2;
    i64 c3 = (i64) i3 - sh3; c3 %= (i64) ne3; if (c3 < 0) c3 += ne3;
    u64 off = (u64) c0 * s_nb0 + (u64) c1 * s_nb1 + (u64) c2 * s_nb2 + (u64) c3 * s_nb3;
    *(float *) (dst + idx * 4u) = *(const float *) (src + off);
"""))

    out.append(emit_kernel("k_arange_f32",
        ["u8 * dst", "float start", "float step", "u32 n"], """
    u64 i = (u64) WG_X() * 256u + LID_X();
    if (i >= n) return;
    ((float *) dst)[i] = start + step * (float) i;
"""))

    out.append(emit_kernel("k_timestep_embedding_f32",
        ["const float * src", "float * dst", "u32 ne0", "u32 dim", "u32 max_period"], """
    u64 idx = (u64) WG_X() * 256u + LID_X();
    u64 total = (u64) ne0 * dim;
    if (idx >= total) return;
    u32 j = (u32) (idx % dim);
    u32 i = (u32) (idx / dim);
    u32 half = dim / 2u;
    float val = 0.0f;
    if (j < 2u * half) {
        u32 jj = (j < half) ? j : (j - half);
        float timestep = src[i];
        float freq = (half > 0u) ? expf(-logf((float) max_period) * (float) jj / (float) half) : 0.0f;
        float arg = timestep * freq;
        val = (j < half) ? cosf(arg) : sinf(arg);
    }
    dst[idx] = val;
"""))

    out.append(emit_kernel("k_tri_generic",
        ["const u8 * src", "u8 * dst", "u32 type", "u32 tri_type",
         "u32 ne0", "u32 ne1", "u32 ne2", "u32 ne3",
         "u64 s_nb0", "u64 s_nb1", "u64 s_nb2", "u64 s_nb3",
         "u64 d_nb0", "u64 d_nb1", "u64 d_nb2", "u64 d_nb3"], """
    u64 idx = (u64) WG_X() * 256u + LID_X();
    u64 total = (u64) ne0 * ne1 * ne2 * ne3;
    if (idx >= total) return;
    u64 t = idx;
    u32 i0 = (u32) (t % ne0); t /= ne0;
    u32 i1 = (u32) (t % ne1); t /= ne1;
    u32 i2 = (u32) (t % ne2); t /= ne2;
    u32 i3 = (u32) t;
    bool keep = false;
    if (tri_type == 0u) keep = (i0 >= i1);
    else if (tri_type == 1u) keep = (i0 > i1);
    else if (tri_type == 2u) keep = (i0 <= i1);
    else keep = (i0 < i1);
    u64 soff = (u64) i0 * s_nb0 + (u64) i1 * s_nb1 + (u64) i2 * s_nb2 + (u64) i3 * s_nb3;
    u64 doff = (u64) i0 * d_nb0 + (u64) i1 * d_nb1 + (u64) i2 * d_nb2 + (u64) i3 * d_nb3;
    if (keep) {
        float v = load_float_type(src, soff, type);
        store_float_type(dst, doff, type, v);
    } else {
        store_float_type(dst, doff, type, 0.0f);
    }
"""))

    out.append(emit_kernel("k_solve_tri_f32",
        ["const u8 * A", "const u8 * B", "u8 * X",
         "u32 n", "u32 k", "u32 ne2", "u32 ne3",
         "u64 a_nb2", "u64 a_nb3", "u64 b_nb2", "u64 b_nb3",
         "u64 x_nb2", "u64 x_nb3"], """
    u64 idx = (u64) WG_X() * 256u + LID_X();
    u64 total = (u64) k * ne2 * ne3;
    if (idx >= total) return;
    u64 t = idx;
    u32 col = (u32) (t % k); t /= k;
    u32 i02 = (u32) (t % ne2); t /= ne2;
    u32 i03 = (u32) t;
    const float * Ap = (const float *) (A + (u64) i02 * a_nb2 + (u64) i03 * a_nb3);
    const float * Bp = (const float *) (B + (u64) i02 * b_nb2 + (u64) i03 * b_nb3);
    float * Xp = (float *) (X + (u64) i02 * x_nb2 + (u64) i03 * x_nb3);
    if (n <= 64u) {
        __attribute__((address_space(3), aligned(16))) static float lds_x[64 * 256];
        const u32 tid = LID_X();
        for (u32 row = 0u; row < n; ++row) {
            const float * Arow = Ap + (u64) row * n;
            float sum = 0.0f;
            for (u32 tt = 0u; tt < row; ++tt) {
                sum += Arow[tt] * lds_x[tt * 256u + tid];
            }
            float xv = (Bp[(u64) row * k + col] - sum) / Arow[row];
            lds_x[row * 256u + tid] = xv;
            Xp[(u64) row * k + col] = xv;
        }
        return;
    }
    for (u32 row = 0; row < n; ++row) {
        const float * Arow = Ap + (u64) row * n;
        float sum = 0.0f;
        for (u32 tt = 0; tt < row; ++tt) {
            sum += Arow[tt] * Xp[(u64) tt * k + col];
        }
        Xp[(u64) row * k + col] = (Bp[(u64) row * k + col] - sum) / Arow[row];
    }
"""))

    out.append(emit_kernel("k_win_part_f32",
        ["const u8 * src", "u8 * dst",
         "u32 ne0", "u32 ne1", "u32 ne2", "u32 ne3",
         "u32 s_ne1", "u32 s_ne2", "u32 nep0", "u32 nep1", "u32 w",
         "u64 s_nb0", "u64 s_nb1", "u64 s_nb2", "u64 s_nb3"], """
    u64 idx = (u64) WG_X() * 256u + LID_X();
    u64 total = (u64) ne0 * ne1 * ne2 * ne3;
    if (idx >= total) return;
    u64 t = idx;
    u32 i0 = (u32) (t % ne0); t /= ne0;
    u32 i1 = (u32) (t % ne1); t /= ne1;
    u32 i2 = (u32) (t % ne2); t /= ne2;
    u32 i3 = (u32) t;
    u32 px = i3 % nep0;
    u32 py = i3 / nep0;
    u32 si2 = py * w + i2;
    u32 si1 = px * w + i1;
    float v = 0.0f;
    if (si1 < s_ne1 && si2 < s_ne2) {
        u64 off = (u64) i0 * s_nb0 + (u64) si1 * s_nb1 + (u64) si2 * s_nb2;
        v = *(const float *) (src + off);
    }
    *(float *) (dst + idx * 4u) = v;
"""))

    out.append(emit_kernel("k_win_unpart_f32",
        ["const u8 * src", "u8 * dst",
         "u32 ne0", "u32 ne1", "u32 ne2", "u32 w",
         "u64 s_nb0", "u64 s_nb1", "u64 s_nb2", "u64 s_nb3"], """
    u64 idx = (u64) WG_X() * 256u + LID_X();
    u64 total = (u64) ne0 * ne1 * ne2;
    if (idx >= total) return;
    u64 t = idx;
    u32 i0 = (u32) (t % ne0); t /= ne0;
    u32 i1 = (u32) (t % ne1); t /= ne1;
    u32 i2 = (u32) t;
    u32 px = (w - (ne1 % w)) % w;
    u32 npx = (px + ne1) / w;
    u32 ip2 = i2 / w;
    u32 ip1 = i1 / w;
    u32 si02 = i2 % w;
    u32 si01 = i1 % w;
    u64 off = (u64) i0 * s_nb0 + (u64) si01 * s_nb1 + (u64) si02 * s_nb2
            + (u64) (ip2 * npx + ip1) * s_nb3;
    *(float *) (dst + idx * 4u) = *(const float *) (src + off);
"""))

    out.append(emit_kernel("k_get_rel_pos_f16",
        ["const u8 * src", "u8 * dst", "u32 ne00", "u32 ne1", "u32 ne2"], """
    u64 idx = (u64) WG_X() * 256u + LID_X();
    u64 total = (u64) ne00 * ne1 * ne2;
    if (idx >= total) return;
    u32 i0 = (u32) (idx % ne00);
    u64 rem = idx / ne00;
    u32 i1 = (u32) (rem % ne1);
    u32 i2 = (u32) (rem / ne1);
    u32 pos = (ne1 - i1 - 1u) + i2;
    u64 soff = ((u64) pos * ne00 + i0) * 2u;
    *(u16 *) (dst + idx * 2u) = *(const u16 *) (src + soff);
"""))

    out.append(emit_kernel("k_add_rel_pos_f32",
        ["const float * a", "const float * pw", "const float * ph", "float * dst",
         "u32 ne10", "u32 nblocks"], """
    u64 idx = (u64) WG_X() * 256u + LID_X();
    u64 total = (u64) nblocks * ne10 * ne10;
    if (idx >= total) return;
    u64 block = idx / ((u64) ne10 * ne10);
    u64 rem = idx - block * (u64) ne10 * ne10;
    u32 r = (u32) (rem / ne10);
    u32 c = (u32) (rem % ne10);
    dst[idx] = a[idx] + ph[block * ne10 + r] + pw[block * ne10 + c];
"""))

    out.append(emit_kernel("k_upscale_f32",
        ["const u8 * src", "u8 * dst", "u32 mode_flags",
         "u32 ne0", "u32 ne1", "u32 ne2", "u32 ne3",
         "u32 sne0", "u32 sne1", "u32 sne2", "u32 sne3",
         "u64 s_nb0", "u64 s_nb1", "u64 s_nb2", "u64 s_nb3"], r"""
    u64 idx = (u64) WG_X() * 256u + LID_X();
    u64 total = (u64) ne0 * ne1 * ne2 * ne3;
    if (idx >= total) return;
    u64 t = idx;
    u32 i0 = (u32) (t % ne0); t /= ne0;
    u32 i1 = (u32) (t % ne1); t /= ne1;
    u32 i2 = (u32) (t % ne2); t /= ne2;
    u32 i3 = (u32) t;
    u32 mode = mode_flags & 0xFFu;
    float sf0 = (float) ne0 / (float) sne0;
    float sf1 = (float) ne1 / (float) sne1;
    float sf2 = (float) ne2 / (float) sne2;
    float sf3 = (float) ne3 / (float) sne3;
    float pixel_offset = 0.5f;
    if (mode_flags & 256u) {
        pixel_offset = 0.0f;
        sf0 = (ne0 > 1u && sne0 > 1u) ? (float) (ne0 - 1u) / (float) (sne0 - 1u) : sf0;
        sf1 = (ne1 > 1u && sne1 > 1u) ? (float) (ne1 - 1u) / (float) (sne1 - 1u) : sf1;
    }
    u32 i03 = (u32) ((float) i3 / sf3);
    if (i03 >= sne3) i03 = sne3 - 1u;
    u32 i02 = (u32) ((float) i2 / sf2);
    if (i02 >= sne2) i02 = sne2 - 1u;
    #define UPS_SRC(xx, yy) fetch_upscale_clamped_(src, s_nb0, s_nb1, s_nb2, s_nb3, (i32) (xx), (i32) (yy), i02, i03, sne0, sne1)
    float val = 0.0f;
    if (mode == 0u) {
        u32 i01 = (u32) ((float) i1 / sf1);
        u32 i00 = (u32) ((float) i0 / sf0);
        if (i01 >= sne1) i01 = sne1 - 1u;
        if (i00 >= sne0) i00 = sne0 - 1u;
        val = UPS_SRC(i00, i01);
    } else if (mode == 1u && (mode_flags & 512u)) {
        float support1 = fmaxf_(1.0f, 1.0f / sf1);
        float invscale1 = 1.0f / support1;
        float support0 = fmaxf_(1.0f, 1.0f / sf0);
        float invscale0 = 1.0f / support0;
        float y = ((float) i1 + pixel_offset) / sf1;
        float x = ((float) i0 + pixel_offset) / sf0;
        i64 x_min = (i64) (x - support0 + pixel_offset); if (x_min < 0) x_min = 0;
        i64 x_max = (i64) (x + support0 + pixel_offset); if (x_max > (i64) sne0) x_max = sne0;
        i64 y_min = (i64) (y - support1 + pixel_offset); if (y_min < 0) y_min = 0;
        i64 y_max = (i64) (y + support1 + pixel_offset); if (y_max > (i64) sne1) y_max = sne1;
        float sum = 0.0f;
        float total_weight = 0.0f;
        for (i64 sy = y_min; sy < y_max; ++sy) {
            float wy = fmaxf_(1.0f - fabsf((float) sy - y + pixel_offset) * invscale1, 0.0f);
            for (i64 sx = x_min; sx < x_max; ++sx) {
                float wx = fmaxf_(1.0f - fabsf((float) sx - x + pixel_offset) * invscale0, 0.0f);
                float w = wx * wy;
                if (w <= 0.0f) continue;
                sum += UPS_SRC((u32) sx, (u32) sy) * w;
                total_weight += w;
            }
        }
        val = total_weight > 0.0f ? sum / total_weight : 0.0f;
    } else if (mode == 1u) {
        float y = ((float) i1 + pixel_offset) / sf1 - pixel_offset;
        i64 y0 = (i64) floorf(y);
        i64 y1 = y0 + 1;
        if (y0 < 0) y0 = 0;
        if (y0 > (i64) sne1 - 1) y0 = sne1 - 1;
        if (y1 < 0) y1 = 0;
        if (y1 > (i64) sne1 - 1) y1 = sne1 - 1;
        float dy = y - (float) y0;
        if (dy < 0.0f) dy = 0.0f;
        if (dy > 1.0f) dy = 1.0f;
        float x = ((float) i0 + pixel_offset) / sf0 - pixel_offset;
        i64 x0 = (i64) floorf(x);
        i64 x1 = x0 + 1;
        if (x0 < 0) x0 = 0;
        if (x0 > (i64) sne0 - 1) x0 = sne0 - 1;
        if (x1 < 0) x1 = 0;
        if (x1 > (i64) sne0 - 1) x1 = sne0 - 1;
        float dx = x - (float) x0;
        if (dx < 0.0f) dx = 0.0f;
        if (dx > 1.0f) dx = 1.0f;
        float a = UPS_SRC((u32) x0, (u32) y0);
        float b = UPS_SRC((u32) x1, (u32) y0);
        float c = UPS_SRC((u32) x0, (u32) y1);
        float d = UPS_SRC((u32) x1, (u32) y1);
        val = a * (1.0f - dx) * (1.0f - dy) + b * dx * (1.0f - dy) + c * (1.0f - dx) * dy + d * dx * dy;
    } else if (mode == 2u) {
        float y = ((float) i1 + pixel_offset) / sf1 - pixel_offset;
        i32 y0 = (i32) floorf(y);
        float dy = y - (float) y0;
        float x = ((float) i0 + pixel_offset) / sf0 - pixel_offset;
        i32 x0 = (i32) floorf(x);
        float dx = x - (float) x0;
        float r0 = bicubic_interp_(
            fetch_upscale_clamped_(src, s_nb0, s_nb1, s_nb2, s_nb3, x0 - 1, y0 - 1, i02, i03, sne0, sne1),
            fetch_upscale_clamped_(src, s_nb0, s_nb1, s_nb2, s_nb3, x0 + 0, y0 - 1, i02, i03, sne0, sne1),
            fetch_upscale_clamped_(src, s_nb0, s_nb1, s_nb2, s_nb3, x0 + 1, y0 - 1, i02, i03, sne0, sne1),
            fetch_upscale_clamped_(src, s_nb0, s_nb1, s_nb2, s_nb3, x0 + 2, y0 - 1, i02, i03, sne0, sne1), dx);
        float r1 = bicubic_interp_(
            fetch_upscale_clamped_(src, s_nb0, s_nb1, s_nb2, s_nb3, x0 - 1, y0 + 0, i02, i03, sne0, sne1),
            fetch_upscale_clamped_(src, s_nb0, s_nb1, s_nb2, s_nb3, x0 + 0, y0 + 0, i02, i03, sne0, sne1),
            fetch_upscale_clamped_(src, s_nb0, s_nb1, s_nb2, s_nb3, x0 + 1, y0 + 0, i02, i03, sne0, sne1),
            fetch_upscale_clamped_(src, s_nb0, s_nb1, s_nb2, s_nb3, x0 + 2, y0 + 0, i02, i03, sne0, sne1), dx);
        float r2 = bicubic_interp_(
            fetch_upscale_clamped_(src, s_nb0, s_nb1, s_nb2, s_nb3, x0 - 1, y0 + 1, i02, i03, sne0, sne1),
            fetch_upscale_clamped_(src, s_nb0, s_nb1, s_nb2, s_nb3, x0 + 0, y0 + 1, i02, i03, sne0, sne1),
            fetch_upscale_clamped_(src, s_nb0, s_nb1, s_nb2, s_nb3, x0 + 1, y0 + 1, i02, i03, sne0, sne1),
            fetch_upscale_clamped_(src, s_nb0, s_nb1, s_nb2, s_nb3, x0 + 2, y0 + 1, i02, i03, sne0, sne1), dx);
        float r3 = bicubic_interp_(
            fetch_upscale_clamped_(src, s_nb0, s_nb1, s_nb2, s_nb3, x0 - 1, y0 + 2, i02, i03, sne0, sne1),
            fetch_upscale_clamped_(src, s_nb0, s_nb1, s_nb2, s_nb3, x0 + 0, y0 + 2, i02, i03, sne0, sne1),
            fetch_upscale_clamped_(src, s_nb0, s_nb1, s_nb2, s_nb3, x0 + 1, y0 + 2, i02, i03, sne0, sne1),
            fetch_upscale_clamped_(src, s_nb0, s_nb1, s_nb2, s_nb3, x0 + 2, y0 + 2, i02, i03, sne0, sne1), dx);
        val = bicubic_interp_(r0, r1, r2, r3, dy);
    }
    #undef UPS_SRC
    *(float *) (dst + idx * 4u) = val;
"""))
    return out

def emit_bitonic_stage_kernels():
    out = []
    out.append(emit_kernel("k_bitonic_init_f32",
        ["u8 * scratch", "u32 n", "u32 P", "u32 n_rows"], """
    u32 row = WG_X();
    if (row >= n_rows) return;
    u32 tid = LID_X();
    u32 * arr = (u32 *) (scratch + (u64) row * P * 4u);
    for (u32 i = tid; i < P; i += 256u) arr[i] = (i < n) ? i : 0xffffffffu;
"""))
    out.append(emit_kernel("k_bitonic_stage_f32",
        ["const float * src", "u8 * scratch", "u32 P", "u32 ksz", "u32 j", "u32 asc",
         "u64 s_row", "u32 n_rows"], """
    u32 row = WG_X();
    if (row >= n_rows) return;
    u32 tid = LID_X();
    const float * sr = (const float *) ((const u8 *) src + (u64) row * s_row);
    u32 * arr = (u32 *) (scratch + (u64) row * P * 4u);
    for (u32 i = tid; i < P; i += 256u) {
        u32 ip = i ^ j;
        if (ip > i) {
            u32 a = arr[i];
            u32 b = arr[ip];
            bool ab = idx_better_(sr, a, b, asc);
            bool dir = ((i & ksz) == 0u);
            if (dir ? !ab : ab) {
                arr[i] = b;
                arr[ip] = a;
            }
        }
    }
"""))
    out.append(emit_kernel("k_bitonic_out_f32",
        ["const u8 * scratch", "u8 * dst", "u32 P", "u32 out_count", "u32 n_rows", "u64 d_row"], """
    u32 row = WG_X();
    if (row >= n_rows) return;
    u32 tid = LID_X();
    const u32 * arr = (const u32 *) (scratch + (u64) row * P * 4u);
    u8 * drow = dst + (u64) row * d_row;
    for (u32 i = tid; i < out_count; i += 256u) {
        *(i32 *) (drow + (u64) i * 4u) = (i32) arr[i];
    }
"""))
    return out

def emit_copy_quant_kernels():
    out = []
    # Universal dequant copy (all 26 quantized types via flash_dq_type_): 1 thread/elem when dst_contig==1!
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
    # Universal quant dispatch helpers: split scratch-free (32/wave) vs k1/k2 lds_mm-scratch (1/WG) for 0 VGPR spills!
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
    u64 soff = (u64) (i0 * BLK) * s_nb0 + (u64) i1 * s_nb1 + (u64) i2 * s_nb2 + (u64) i3 * s_nb3;
    u64 doff = (u64) i0 * d_nb0 + (u64) i1 * d_nb1 + (u64) i2 * d_nb2 + (u64) i3 * d_nb3;
    if (stype == 0u && s_esize == 4u) {
        const float * sf = (const float *) (src + soff);
        for (u32 j = 0; j < BLK; ++j) lbuf[j] = sf[j];
    } else {
        for (u32 j = 0; j < BLK; ++j) {
            lbuf[j] = load_float_type(src, soff + (u64) j * s_esize, stype);
        }
    }"""
    out.append(emit_kernel("k_copy_quant_generic", cq_params, r"""
    __attribute__((address_space(3), aligned(16))) static float lds_q[32 * 256];
    u32 BLK, BLKB, BSH;
    flash_type_info_(qtype, &BLK, &BLKB, &BSH);
    const u32 lane = LID_X();
    const u32 jb = WG_X() * 32u + lane;
    float * lbuf = (BLK <= 64u) ? (lds_mm + lane * BLK) : (lds_q + lane * BLK);""" + cq_tail + "\n    quant_block_simple_(qtype, lbuf, dst + doff);\n"))
    for ktag, qfn in (("k1", "quant_block_k1_"), ("k2", "quant_block_k2_")):
        out.append(emit_kernel(f"k_copy_quant_{ktag}_generic", cq_params, r"""
    if (LID_X() != 0u) return;
    u32 BLK, BLKB, BSH;
    flash_type_info_(qtype, &BLK, &BLKB, &BSH);
    const u32 jb = WG_X();
    float * lbuf = lds_mm;""" + cq_tail + f"\n    {qfn}(qtype, lbuf, dst + doff);\n",
            "amdgpu_flat_work_group_size(32, 32), amdgpu_waves_per_eu(1, 2)"))
    # 32-lane warp-parallel GPU quantizers (F32 contiguous dim0 -> q8_0, q4_0, q4_k, q5_k, q6_k, iq4_xs)
    out.append("#pragma clang fp contract(off)\n#pragma clang fp reciprocal(off)\n")
    wq_params = ["const u8 * src", "u8 * dst",
                 "u32 d_ne0", "u32 d_ne1", "u32 d_ne2", "u32 d_ne3",
                 "u32 total_blocks",
                 "u64 s_nb1", "u64 s_nb2", "u64 s_nb3",
                 "u64 d_nb0", "u64 d_nb1", "u64 d_nb2", "u64 d_nb3"]
    def wq_hdr(blk, wpw=4):
        return f"""
    const u32 tid = LID_X();
    const u32 lane = tid & 31u;
    const u32 wid = tid >> 5;
    const u32 jb = WG_X() * {wpw}u + wid;
    if (jb >= total_blocks) return;
    const float * sf;
    u8 * dp;
    if (s_nb1 == (u64)d_ne0 * {blk * 4}u && d_nb1 == (u64)d_ne0 * d_nb0 &&
        (d_ne2 == 1u || (s_nb2 == (u64)d_ne1 * s_nb1 && d_nb2 == (u64)d_ne1 * d_nb1)) &&
        (d_ne3 == 1u || (s_nb3 == (u64)d_ne2 * s_nb2 && d_nb3 == (u64)d_ne2 * d_nb2))) {{
        sf = (const float *)src + (u64)jb * {blk}u;
        dp = dst + (u64)jb * d_nb0;
    }} else {{
        u32 t = jb;
        u32 i0 = t % d_ne0; t /= d_ne0;
        u32 i1 = t % d_ne1; t /= d_ne1;
        u32 i2 = t % d_ne2;
        u32 i3 = t / d_ne2;
        sf = (const float *)(src + (u64)(i0 * {blk}u) * 4u + (u64)i1 * s_nb1 + (u64)i2 * s_nb2 + (u64)i3 * s_nb3);
        dp = dst + (u64)i0 * d_nb0 + (u64)i1 * d_nb1 + (u64)i2 * d_nb2 + (u64)i3 * d_nb3;
    }}
"""
    # q8_0: 8 lanes/block (f32x4 load/lane -> 4 blocks/warp x 2 iters = 8 blocks/warp, 32 blocks/WG!)
    # Coalesced 512B global_load_b128 reads + coalesced u32 LDS-packed stores -> 220-240 GB/s!
    out.append(emit_kernel("k_quant_warp_q8_0", wq_params, r"""
    __attribute__((address_space(3), aligned(16))) static u8 lds_out[4 * 272];
    const u32 tid = LID_X();
    const u32 lane = tid & 31u;
    const u32 wid = tid >> 5;
    const u32 sub = lane & 7u;
    const u32 b_in_w = lane >> 3;
    const u32 jb_w0 = WG_X() * 32u + wid * 8u;
    if (jb_w0 >= total_blocks) return;
    const bool contig = (s_nb1 == (u64)d_ne0 * 128u && d_nb0 == 34u && d_nb1 == (u64)d_ne0 * 34u &&
                         (d_ne2 == 1u || (s_nb2 == (u64)d_ne1 * s_nb1 && d_nb2 == (u64)d_ne1 * d_nb1)) &&
                         (d_ne3 == 1u || (s_nb3 == (u64)d_ne2 * s_nb2 && d_nb3 == (u64)d_ne2 * d_nb2)));
    if (contig && jb_w0 + 8u <= total_blocks) {
        const f32x4_u * s4 = (const f32x4_u *)(src + (u64)jb_w0 * 128u);
        f32x4 v0 = s4[lane];
        f32x4 v1 = s4[32u + lane];
        __attribute__((address_space(3))) u8 * lw = lds_out + wid * 272u;
        #define Q8_DO_4_(VV, ITER) do { \
            float amax = __builtin_fmaxf(__builtin_fmaxf(fabsf((VV)[0]), fabsf((VV)[1])), __builtin_fmaxf(fabsf((VV)[2]), fabsf((VV)[3]))); \
            union { float f; u32 u; } a_, b_; \
            a_.f = amax; b_.u = (u32)__builtin_amdgcn_ds_bpermute((int)((lane ^ 4u) * 4u), (int)a_.u); if (b_.f > amax) amax = b_.f; \
            a_.f = amax; b_.u = (u32)__builtin_amdgcn_ds_bpermute((int)((lane ^ 2u) * 4u), (int)a_.u); if (b_.f > amax) amax = b_.f; \
            a_.f = amax; b_.u = (u32)__builtin_amdgcn_ds_bpermute((int)((lane ^ 1u) * 4u), (int)a_.u); if (b_.f > amax) amax = b_.f; \
            float d = amax / 127.0f; \
            float id = d ? (1.0f / d) : 0.0f; \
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
        Q8_DO_4_(v0, 0u);
        Q8_DO_4_(v1, 1u);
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
            u32 t = jb;
            u32 i0 = t % d_ne0; t /= d_ne0;
            u32 i1 = t % d_ne1; t /= d_ne1;
            u32 i2 = t % d_ne2;
            u32 i3 = t / d_ne2;
            const float * sf = (const float *)(src + (u64)(i0 * 32u) * 4u + (u64)i1 * s_nb1 + (u64)i2 * s_nb2 + (u64)i3 * s_nb3);
            u8 * dp = dst + (u64)i0 * d_nb0 + (u64)i1 * d_nb1 + (u64)i2 * d_nb2 + (u64)i3 * d_nb3;
            f32x4 vv = *(const f32x4_u *)(sf + sub * 4u);
            float amax = __builtin_fmaxf(__builtin_fmaxf(fabsf(vv[0]), fabsf(vv[1])), __builtin_fmaxf(fabsf(vv[2]), fabsf(vv[3])));
            union { float f; u32 u; } a_, b_;
            a_.f = amax; b_.u = (u32)__builtin_amdgcn_ds_bpermute((int)((lane ^ 4u) * 4u), (int)a_.u); if (b_.f > amax) amax = b_.f;
            a_.f = amax; b_.u = (u32)__builtin_amdgcn_ds_bpermute((int)((lane ^ 2u) * 4u), (int)a_.u); if (b_.f > amax) amax = b_.f;
            a_.f = amax; b_.u = (u32)__builtin_amdgcn_ds_bpermute((int)((lane ^ 1u) * 4u), (int)a_.u); if (b_.f > amax) amax = b_.f;
            float d = amax / 127.0f;
            float id = d ? (1.0f / d) : 0.0f;
            if (sub == 0u) q_st16_(dp, d);
            int q0 = (int)__builtin_rintf(vv[0] * id); if (q0 > 127) q0 = 127; if (q0 < -127) q0 = -127;
            int q1 = (int)__builtin_rintf(vv[1] * id); if (q1 > 127) q1 = 127; if (q1 < -127) q1 = -127;
            int q2 = (int)__builtin_rintf(vv[2] * id); if (q2 > 127) q2 = 127; if (q2 < -127) q2 = -127;
            int q3 = (int)__builtin_rintf(vv[3] * id); if (q3 > 127) q3 = 127; if (q3 < -127) q3 = -127;
            *(u32_u *)(dp + 2u + sub * 4u) = (u32)(u8)(i8)q0 | ((u32)(u8)(i8)q1 << 8) | ((u32)(u8)(i8)q2 << 16) | ((u32)(u8)(i8)q3 << 24);
        }
    }
"""))
    # q4_0: 8 lanes/block (f32x4 load/lane -> 4 blocks/warp x 2 iters = 8 blocks/warp, 32 blocks/WG!)
    out.append(emit_kernel("k_quant_warp_q4_0", wq_params, r"""
    __attribute__((address_space(3), aligned(16))) static u8 lds_out[4 * 144];
    const u32 tid = LID_X();
    const u32 lane = tid & 31u;
    const u32 wid = tid >> 5;
    const u32 sub = lane & 7u;
    const u32 b_in_w = lane >> 3;
    const u32 jb_w0 = WG_X() * 32u + wid * 8u;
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
        f32x4 v0 = s4[lane];
        f32x4 v1 = s4[32u + lane];
        __attribute__((address_space(3))) u8 * lw = lds_out + wid * 144u;
        #define Q4_DO_4_(VV, ITER) do { \
            float maxv; Q4_MAX4_(VV, maxv); \
            float d = maxv / -8.0f; \
            float id = d ? (1.0f / d) : 0.0f; \
            int q0 = (int)floorf((VV)[0] * id + 8.5f); if (q0 < 0) q0 = 0; else if (q0 > 15) q0 = 15; \
            int q1 = (int)floorf((VV)[1] * id + 8.5f); if (q1 < 0) q1 = 0; else if (q1 > 15) q1 = 15; \
            int q2 = (int)floorf((VV)[2] * id + 8.5f); if (q2 < 0) q2 = 0; else if (q2 > 15) q2 = 15; \
            int q3 = (int)floorf((VV)[3] * id + 8.5f); if (q3 < 0) q3 = 0; else if (q3 > 15) q3 = 15; \
            u32 qlo = (u32)q0 | ((u32)q1 << 8) | ((u32)q2 << 16) | ((u32)q3 << 24); \
            u32 qhi = (u32)__builtin_amdgcn_ds_bpermute((int)((lane | 4u) * 4u), (int)qlo); \
            u32 boff = ((ITER) * 4u + b_in_w) * 18u; \
            if (sub == 0u) *(__attribute__((address_space(3))) u16 *)(lw + boff) = f32_to_fp16(d); \
            if (sub < 4u) { \
                u32 pk = qlo | (qhi << 4); \
                *(__attribute__((address_space(3))) u16 *)(lw + boff + 2u + sub * 4u) = (u16)(pk & 0xffffu); \
                *(__attribute__((address_space(3))) u16 *)(lw + boff + 4u + sub * 4u) = (u16)(pk >> 16); \
            } \
        } while (0)
        Q4_DO_4_(v0, 0u);
        Q4_DO_4_(v1, 1u);
        #undef Q4_DO_4_
        __builtin_amdgcn_wave_barrier();
        __asm__ volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
        const __attribute__((address_space(3))) u32 * lu = (const __attribute__((address_space(3))) u32 *)lw;
        u8 * dw = dst + (u64)jb_w0 * 18u;
        *(u32_u *)(dw + lane * 4u) = lu[lane];
        if (lane < 4u) *(u32_u *)(dw + 128u + lane * 4u) = lu[32u + lane];
        return;
    }
    for (u32 it = 0u; it < 2u; ++it) {
        u32 jb = jb_w0 + it * 4u + b_in_w;
        if (jb < total_blocks) {
            u32 t = jb;
            u32 i0 = t % d_ne0; t /= d_ne0;
            u32 i1 = t % d_ne1; t /= d_ne1;
            u32 i2 = t % d_ne2;
            u32 i3 = t / d_ne2;
            const float * sf = (const float *)(src + (u64)(i0 * 32u) * 4u + (u64)i1 * s_nb1 + (u64)i2 * s_nb2 + (u64)i3 * s_nb3);
            u8 * dp = dst + (u64)i0 * d_nb0 + (u64)i1 * d_nb1 + (u64)i2 * d_nb2 + (u64)i3 * d_nb3;
            f32x4 vv = *(const f32x4_u *)(sf + sub * 4u);
            float maxv; Q4_MAX4_(vv, maxv);
            float d = maxv / -8.0f;
            float id = d ? (1.0f / d) : 0.0f;
            if (sub == 0u) q_st16_(dp, d);
            int q0 = (int)floorf(vv[0] * id + 8.5f); if (q0 < 0) q0 = 0; else if (q0 > 15) q0 = 15;
            int q1 = (int)floorf(vv[1] * id + 8.5f); if (q1 < 0) q1 = 0; else if (q1 > 15) q1 = 15;
            int q2 = (int)floorf(vv[2] * id + 8.5f); if (q2 < 0) q2 = 0; else if (q2 > 15) q2 = 15;
            int q3 = (int)floorf(vv[3] * id + 8.5f); if (q3 < 0) q3 = 0; else if (q3 > 15) q3 = 15;
            u32 qlo = (u32)q0 | ((u32)q1 << 8) | ((u32)q2 << 16) | ((u32)q3 << 24);
            u32 qhi = (u32)__builtin_amdgcn_ds_bpermute((int)((lane | 4u) * 4u), (int)qlo);
            if (sub < 4u) *(u32_u *)(dp + 2u + sub * 4u) = qlo | (qhi << 4);
        }
    }
    #undef Q4_MAX4_
"""))
    # Warp-cooperative quantized SET_ROWS (32 lanes/block, 4 blocks/WG, 0 LDS, coalesced reads + u32_u stores!)
    sr_warp_params = ["const u8 * src", "u8 * dst", "const u8 * c",
                      "u32 stype", "u32 dtype", "u32 idx_is_i64",
                      "u32 nc", "u32 nr_total", "u32 b_ne1", "u32 b_ne2",
                      "u32 c_ne1", "u32 c_ne2",
                      "u64 c_nb0", "u64 c_nb1", "u64 c_nb2",
                      "u64 s_nb1", "u64 s_nb2", "u64 s_nb3",
                      "u64 d_nb1", "u64 d_nb2", "u64 d_nb3"]
    def sr_warp_hdr(nbytes):
        return f"""
    const u32 tid = LID_X();
    const u32 lane = tid & 31u;
    const u32 wid = tid >> 5;
    const u32 nblocks = nc >> 5;
    u32 r, b_start, b_end, b_step;
    if (nr_total <= 32u) {{
        const u32 jb = WG_X() * 4u + wid;
        if (jb >= nr_total * nblocks) return;
        r = jb / nblocks;
        b_start = jb - r * nblocks;
        b_end = b_start + 1u;
        b_step = 1u;
    }} else {{
        r = WG_X();
        if (r >= nr_total) return;
        b_start = wid;
        b_end = nblocks;
        b_step = 4u;
    }}
    const u32 i03 = r / (b_ne2 * b_ne1);
    const u32 rem = r - i03 * b_ne2 * b_ne1;
    const u32 i02 = rem / b_ne1;
    const u32 i01 = rem - i02 * b_ne1;
    const u32 i11 = i02 % c_ne1;
    const u32 i12 = i03 % c_ne2;
    const u64 idx_off = (u64) i01 * c_nb0 + (u64) i11 * c_nb1 + (u64) i12 * c_nb2;
    const i64 target = idx_is_i64 ? *(const i64 *)(c + idx_off) : (i64)(*(const i32 *)(c + idx_off));
    if (target < 0) return;
    const float * srow = (const float *)(src + (u64) i01 * s_nb1 + (u64) i02 * s_nb2 + (u64) i03 * s_nb3);
    u8 * drow = dst + (u64) target * d_nb1 + (u64) i02 * d_nb2 + (u64) i03 * d_nb3;
    for (u32 b = b_start; b < b_end; b += b_step) {{
        const float * sf = srow + b * 32u;
        u8 * dp = drow + (u64) b * {nbytes}u;
        const float v = sf[lane];
"""
    out.append(emit_kernel("k_set_rows_warp_q8_0", sr_warp_params, sr_warp_hdr(34) + r"""
        float amax = warp_max_(fabsf(v), lane);
        float d = amax / 127.0f;
        float id = amax != 0.0f ? (127.0f / amax) : 0.0f;
        if (lane == 0u) q_st16_(dp, d);
        int q = q_round_even_(v * id);
        if (q > 127) q = 127;
        if (q < -127) q = -127;
        u32 b0 = (u32)(u8)(i8) q;
        u32 b1 = (u32) __builtin_amdgcn_ds_bpermute((int)((lane | 1u) * 4u), (int) b0);
        u32 b2 = (u32) __builtin_amdgcn_ds_bpermute((int)((lane | 2u) * 4u), (int) b0);
        u32 b3 = (u32) __builtin_amdgcn_ds_bpermute((int)((lane | 3u) * 4u), (int) b0);
        if ((lane & 3u) == 0u) *(u32_u *)(dp + 2u + lane) = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
    }
"""))
    out.append(emit_kernel("k_set_rows_warp_q4_0", sr_warp_params, sr_warp_hdr(18) + r"""
        float maxv = warp_max_abs_val_(v, lane);
        float d = maxv / -8.0f;
        float id = d ? (1.0f / d) : 0.0f;
        int qv = (int) fmaxf_(0.0f, fminf_(15.0f, v * id + 8.5f));
        qv &= 15;
        int qhi = __builtin_amdgcn_ds_bpermute((int)((lane | 16u) * 4u), qv);
        u32 b0 = (u32)(qv | (qhi << 4));
        u32 b1 = (u32) __builtin_amdgcn_ds_bpermute((int)((lane | 1u) * 4u), (int) b0);
        u32 b2 = (u32) __builtin_amdgcn_ds_bpermute((int)((lane | 2u) * 4u), (int) b0);
        u32 b3 = (u32) __builtin_amdgcn_ds_bpermute((int)((lane | 3u) * 4u), (int) b0);
        if (lane == 0u) q_st16_(dp, d);
        if (lane < 16u && (lane & 3u) == 0u) *(u32_u *)(dp + 2u + lane) = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
    }
"""))
    out.append(emit_kernel("k_set_rows_warp_q4_1", sr_warp_params, sr_warp_hdr(20) + r"""
        float mn = warp_min_(v, lane);
        float mx = warp_max_(v, lane);
        float d = (mx - mn) / 15.0f;
        float id = d ? (1.0f / d) : 0.0f;
        int qv = (int) fmaxf_(0.0f, fminf_(15.0f, (v - mn) * id + 0.5f));
        qv &= 15;
        int qhi = __builtin_amdgcn_ds_bpermute((int)((lane | 16u) * 4u), qv);
        u32 b0 = (u32)(qv | (qhi << 4));
        u32 b1 = (u32) __builtin_amdgcn_ds_bpermute((int)((lane | 1u) * 4u), (int) b0);
        u32 b2 = (u32) __builtin_amdgcn_ds_bpermute((int)((lane | 2u) * 4u), (int) b0);
        u32 b3 = (u32) __builtin_amdgcn_ds_bpermute((int)((lane | 3u) * 4u), (int) b0);
        if (lane == 0u) { q_st16_(dp, d); q_st16_(dp + 2u, mn); }
        if (lane < 16u && (lane & 3u) == 0u) *(u32_u *)(dp + 4u + lane) = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
    }
"""))
    out.append(emit_kernel("k_set_rows_warp_q5_0", sr_warp_params, sr_warp_hdr(22) + r"""
        float maxv = warp_max_abs_val_(v, lane);
        float d = maxv / -16.0f;
        float id = d ? (1.0f / d) : 0.0f;
        int qv = (int) fmaxf_(0.0f, fminf_(31.0f, v * id + 16.5f));
        u32 qh = (u32) __builtin_amdgcn_ballot_w32((qv & 16) != 0);
        int ql = qv & 15;
        int qhi = __builtin_amdgcn_ds_bpermute((int)((lane | 16u) * 4u), ql);
        u32 b0 = (u32)(ql | (qhi << 4));
        u32 b1 = (u32) __builtin_amdgcn_ds_bpermute((int)((lane | 1u) * 4u), (int) b0);
        u32 b2 = (u32) __builtin_amdgcn_ds_bpermute((int)((lane | 2u) * 4u), (int) b0);
        u32 b3 = (u32) __builtin_amdgcn_ds_bpermute((int)((lane | 3u) * 4u), (int) b0);
        if (lane == 0u) { q_st16_(dp, d); *(u32_u *)(dp + 2u) = qh; }
        if (lane < 16u && (lane & 3u) == 0u) *(u32_u *)(dp + 6u + lane) = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
    }
"""))
    out.append(emit_kernel("k_set_rows_warp_q5_1", sr_warp_params, sr_warp_hdr(24) + r"""
        float mn = warp_min_(v, lane);
        float mx = warp_max_(v, lane);
        float d = (mx - mn) / 31.0f;
        float id = d ? (1.0f / d) : 0.0f;
        int qv = (int) fmaxf_(0.0f, fminf_(31.0f, (v - mn) * id + 0.5f));
        u32 qh = (u32) __builtin_amdgcn_ballot_w32((qv & 16) != 0);
        int ql = qv & 15;
        int qhi = __builtin_amdgcn_ds_bpermute((int)((lane | 16u) * 4u), ql);
        u32 b0 = (u32)(ql | (qhi << 4));
        u32 b1 = (u32) __builtin_amdgcn_ds_bpermute((int)((lane | 1u) * 4u), (int) b0);
        u32 b2 = (u32) __builtin_amdgcn_ds_bpermute((int)((lane | 2u) * 4u), (int) b0);
        u32 b3 = (u32) __builtin_amdgcn_ds_bpermute((int)((lane | 3u) * 4u), (int) b0);
        if (lane == 0u) { q_st16_(dp, d); q_st16_(dp + 2u, mn); *(u32_u *)(dp + 4u) = qh; }
        if (lane < 16u && (lane & 3u) == 0u) *(u32_u *)(dp + 8u + lane) = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
    }
"""))
    out.append("#pragma clang fp contract(fast)\n#pragma clang fp reciprocal(on)\n")
    # Universal set_rows quantized: split scratch-free (32/wave) vs lds_mm-scratch (1/WG) for 0 VGPR spills!
    sr_q_params = ["const u8 * src", "u8 * dst", "const u8 * c",
                   "u32 stype", "u32 dtype", "u32 idx_is_i64",
                   "u32 nc", "u32 nr_total", "u32 b_ne1", "u32 b_ne2",
                   "u32 c_ne1", "u32 c_ne2",
                   "u64 c_nb0", "u64 c_nb1", "u64 c_nb2",
                   "u64 s_nb1", "u64 s_nb2", "u64 s_nb3",
                   "u64 d_nb1", "u64 d_nb2", "u64 d_nb3"]
    sr_mid = r"""
    u32 i03 = r / (b_ne2 * b_ne1);
    u32 rem = r - i03 * b_ne2 * b_ne1;
    u32 i02 = rem / b_ne1;
    u32 i01 = rem - i02 * b_ne1;
    u32 i11 = i02 % c_ne1;
    u32 i12 = i03 % c_ne2;
    u64 idx_off = (u64) i01 * c_nb0 + (u64) i11 * c_nb1 + (u64) i12 * c_nb2;
    i64 target;
    if (idx_is_i64) target = *(const i64 *) (c + idx_off);
    else target = (i64) *(const i32 *) (c + idx_off);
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
            for (u32 j = 0; j < BLK; ++j) {
                lbuf[j] = load_float_type(srow, (u64) (b * BLK + j) * se, stype);
            }
        }"""
    out.append(emit_kernel("k_set_rows_quant_generic", sr_q_params, r"""
    __attribute__((address_space(3), aligned(16))) static float lds_q[32 * 256];
    u32 BLK, BLKB, BSH;
    flash_type_info_(dtype, &BLK, &BLKB, &BSH);
    const u32 lane = LID_X();
    const u32 r = WG_X();
    if (r >= nr_total) return;
    float * lbuf = (BLK <= 64u) ? (lds_mm + lane * BLK) : (lds_q + lane * BLK);""" + sr_mid + "\n    for (u32 b = lane; b < nblocks; b += 32u) {" + sr_load + "\n        quant_block_simple_(dtype, lbuf, drow + (u64) b * BLKB);\n    }\n"))
    for ktag, qfn in (("k1", "quant_block_k1_"), ("k2", "quant_block_k2_")):
        out.append(emit_kernel(f"k_set_rows_quant_{ktag}_generic", sr_q_params, r"""
    if (LID_X() != 0u) return;
    u32 BLK, BLKB, BSH;
    flash_type_info_(dtype, &BLK, &BLKB, &BSH);
    const u32 r = WG_X();
    if (r >= nr_total) return;
    float * lbuf = lds_mm;""" + sr_mid + "\n    for (u32 b = 0u; b < nblocks; ++b) {" + sr_load + f"\n        {qfn}(dtype, lbuf, drow + (u64) b * BLKB);\n    }}\n",
            "amdgpu_flat_work_group_size(32, 32), amdgpu_waves_per_eu(1, 2)"))
    return out

def emit_training_math_kernels():
    out = []
    # FWHT (GGML_HINT_SRC0_IS_HADAMARD) with LDS and global variants.
    for use_lds in (True, False):
        name = "k_fwht_lds_f32" if use_lds else "k_fwht_global_f32"
        init = """
    for (u32 j = tid; j < n; j += 256u) {
        lds_mm[j] = load_float_type(sr, (u64) j * esize, stype) * scale;
    }
    BARRIER();
    for (u32 len = 1u; len < n; len <<= 1) {
        for (u32 idx = tid; idx < n / 2u; idx += 256u) {
            u32 group = idx / len;
            u32 off = idx - group * len;
            u32 i0 = group * 2u * len + off;
            u32 i1 = i0 + len;
            float u = lds_mm[i0];
            float v = lds_mm[i1];
            lds_mm[i0] = u + v;
            lds_mm[i1] = u - v;
        }
        BARRIER();
    }
    for (u32 j = tid; j < n; j += 256u) {
        *(float *) (dr + (u64) j * 4u) = lds_mm[j];
    }
""" if use_lds else """
    for (u32 j = tid; j < n; j += 256u) {
        *(float *) (dr + (u64) j * 4u) = load_float_type(sr, (u64) j * esize, stype) * scale;
    }
    GBARRIER();
    for (u32 len = 1u; len < n; len <<= 1) {
        for (u32 idx = tid; idx < n / 2u; idx += 256u) {
            u32 group = idx / len;
            u32 off = idx - group * len;
            u32 i0 = group * 2u * len + off;
            u32 i1 = i0 + len;
            float u = *(float *) (dr + (u64) i0 * 4u);
            float v = *(float *) (dr + (u64) i1 * 4u);
            *(float *) (dr + (u64) i0 * 4u) = u + v;
            *(float *) (dr + (u64) i1 * 4u) = u - v;
        }
        GBARRIER();
    }
"""
        body = f"""
    u32 tid = LID_X();
    u32 row = WG_X();
    u32 rows = ne11 * ne12 * ne13;
    if (row >= rows) return;
    u32 i11 = row % ne11;
    u32 t = row / ne11;
    u32 i12 = t % ne12;
    u32 i13 = t / ne12;
    const u8 * sr = src + (u64) i11 * s_nb1 + (u64) i12 * s_nb2 + (u64) i13 * s_nb3;
    u8 * dr = dst + (u64) i11 * d_nb1 + (u64) i12 * d_nb2 + (u64) i13 * d_nb3;
    float scale = 1.0f / sqrtf((float) n);
    u32 esize = type_elem_size_(stype);
{init}
"""
        out.append(emit_kernel(name,
            ["const u8 * src", "u8 * dst", "u32 n", "u32 stype",
             "u32 ne11", "u32 ne12", "u32 ne13",
             "u64 s_nb1", "u64 s_nb2", "u64 s_nb3",
             "u64 d_nb1", "u64 d_nb2", "u64 d_nb3"], body))

    out.append(emit_kernel("k_cross_entropy_loss_f32",
        ["const u8 * s0", "const u8 * s1", "u8 * dst",
         "u32 ne0", "u32 ne1", "u32 ne2", "u32 ne3",
         "u64 s0_nb1", "u64 s0_nb2", "u64 s0_nb3",
         "u64 s1_nb1", "u64 s1_nb2", "u64 s1_nb3"], """
    __attribute__((address_space(3), aligned(16))) static float lds_m[8];
    __attribute__((address_space(3), aligned(16))) static float lds_s[8];
    const u32 tid = LID_X();
    const u32 lane = tid & 31u;
    const u32 wid = tid >> 5;
    const u32 nr = ne1 * ne2 * ne3;
    float acc = 0.0f;
    for (u32 row = 0; row < nr; ++row) {
        u32 i1 = row % ne1;
        u32 t = row / ne1;
        u32 i2 = t % ne2;
        u32 i3 = t / ne2;
        const float * p0 = (const float *) (s0 + (u64) i1 * s0_nb1 + (u64) i2 * s0_nb2 + (u64) i3 * s0_nb3);
        const float * p1 = (const float *) (s1 + (u64) i1 * s1_nb1 + (u64) i2 * s1_nb2 + (u64) i3 * s1_nb3);
        // Online single-pass max + exp-sum + weighted logit dot -> eliminates 2 full DRAM passes!
        float lmax = neg_inf_f();
        float lsum = 0.0f;
        float lp01 = 0.0f;
        float lp1  = 0.0f;
        for (u32 i = tid; i < ne0; i += 256u) {
            float v = p0[i];
            float y = p1[i];
            lp01 += v * y;
            lp1  += y;
            if (v > lmax) {
                lsum = (lmax == neg_inf_f()) ? 1.0f : (lsum * fast_expf_(lmax - v) + 1.0f);
                lmax = v;
            } else {
                lsum += fast_expf_(v - lmax);
            }
        }
        float wm = warp_max_dpp_(lmax);
        if (lane == 0u) lds_m[wid] = wm;
        BARRIER();
        float mx = fmaxf_(fmaxf_(fmaxf_(lds_m[0], lds_m[1]), fmaxf_(lds_m[2], lds_m[3])),
                          fmaxf_(fmaxf_(lds_m[4], lds_m[5]), fmaxf_(lds_m[6], lds_m[7])));
        float rsum = (lmax == neg_inf_f()) ? 0.0f : (lsum * fast_expf_(lmax - mx));
        float ws = warp_sum_dpp_(rsum);
        if (lane == 0u) lds_s[wid] = ws;
        BARRIER();
        float sm = (lds_s[0] + lds_s[1] + lds_s[2] + lds_s[3])
                 + (lds_s[4] + lds_s[5] + lds_s[6] + lds_s[7]);
        float lse = logf(sm);
        acc += lp01 - (mx + lse) * lp1;
        BARRIER();
    }
    float wa = warp_sum_dpp_(acc);
    if (lane == 0u) lds_s[wid] = wa;
    BARRIER();
    if (tid == 0u) {
        float tot = (lds_s[0] + lds_s[1] + lds_s[2] + lds_s[3])
                  + (lds_s[4] + lds_s[5] + lds_s[6] + lds_s[7]);
        *(float *) dst = -tot / (float) nr;
    }
"""))

    out.append(emit_kernel("k_cross_entropy_loss_back_f32",
        ["const u8 * grad", "const u8 * logits", "const u8 * labels", "u8 * dst",
         "u32 ne0", "u32 ne1", "u32 ne2", "u32 ne3",
         "u64 l_nb1", "u64 l_nb2", "u64 l_nb3",
         "u64 y_nb1", "u64 y_nb2", "u64 y_nb3",
         "u64 d_nb1", "u64 d_nb2", "u64 d_nb3"], """
    __attribute__((address_space(3), aligned(16))) static float lds_m[8];
    __attribute__((address_space(3), aligned(16))) static float lds_s[8];
    const u32 tid = LID_X();
    const u32 lane = tid & 31u;
    const u32 wid = tid >> 5;
    const u32 row = WG_X();
    const u32 rows = ne1 * ne2 * ne3;
    if (row >= rows) return;
    u32 i1 = row % ne1;
    u32 t = row / ne1;
    u32 i2 = t % ne2;
    u32 i3 = t / ne2;
    const float * sp = (const float *) (logits + (u64) i1 * l_nb1 + (u64) i2 * l_nb2 + (u64) i3 * l_nb3);
    const float * lp = (const float *) (labels + (u64) i1 * y_nb1 + (u64) i2 * y_nb2 + (u64) i3 * y_nb3);
    float * dp = (float *) (dst + (u64) i1 * d_nb1 + (u64) i2 * d_nb2 + (u64) i3 * d_nb3);
    float d_by_nr = (*(const float *) grad) / (float) rows;
    float lmax = neg_inf_f();
    for (u32 i = tid; i < ne0; i += 256u) {
        float v = sp[i];
        if (v > lmax) lmax = v;
    }
    float wm = warp_max_(lmax, lane);
    if (lane == 0u) lds_m[wid] = wm;
    BARRIER();
    float mx = fmaxf_(fmaxf_(fmaxf_(lds_m[0], lds_m[1]), fmaxf_(lds_m[2], lds_m[3])),
                      fmaxf_(fmaxf_(lds_m[4], lds_m[5]), fmaxf_(lds_m[6], lds_m[7])));
    float lsum = 0.0f;
    for (u32 i = tid; i < ne0; i += 256u) lsum += fast_expf_(sp[i] - mx);
    float ws = warp_sum_(lsum, lane);
    if (lane == 0u) lds_s[wid] = ws;
    BARRIER();
    float sm = lds_s[0] + lds_s[1] + lds_s[2] + lds_s[3]
             + lds_s[4] + lds_s[5] + lds_s[6] + lds_s[7];
    float inv = fast_rcpf_(sm);
    for (u32 i = tid; i < ne0; i += 256u) {
        dp[i] = (fast_expf_(sp[i] - mx) * inv - lp[i]) * d_by_nr;
    }
"""))

    out.append(emit_kernel("k_opt_step_adamw_f32_v4",
        ["u8 * wbuf", "const u8 * gbuf", "u8 * mbuf", "u8 * vbuf",
         "const u8 * params", "u32 n4"], """
    const u32 i = WG_X() * 256u + LID_X();
    if (i >= n4) return;
    const float * pp = (const float *) params;
    const float alpha = pp[0], beta1 = pp[1], beta2 = pp[2], eps = pp[3];
    const float keep = 1.0f - alpha * pp[4];
    const float beta1h = pp[5], beta2h = pp[6];
    const float omb1 = 1.0f - beta1, omb2 = 1.0f - beta2;
    f32x4 w = ((f32x4 *)wbuf)[i];
    const f32x4 g = ((const f32x4 *)gbuf)[i];
    f32x4 m = ((f32x4 *)mbuf)[i];
    f32x4 v = ((f32x4 *)vbuf)[i];
    m = m * beta1 + g * omb1;
    v = v * beta2 + g * g * omb2;
    ((f32x4 *)mbuf)[i] = m;
    ((f32x4 *)vbuf)[i] = v;
    f32x4 mh = m * beta1h;
    f32x4 out_w = {
        w[0] * keep - alpha * mh[0] * fast_rcpf_(sqrtf(v[0] * beta2h) + eps),
        w[1] * keep - alpha * mh[1] * fast_rcpf_(sqrtf(v[1] * beta2h) + eps),
        w[2] * keep - alpha * mh[2] * fast_rcpf_(sqrtf(v[2] * beta2h) + eps),
        w[3] * keep - alpha * mh[3] * fast_rcpf_(sqrtf(v[3] * beta2h) + eps)
    };
    ((f32x4 *)wbuf)[i] = out_w;
"""))
    out.append(emit_kernel("k_opt_step_sgd_f32_v4",
        ["u8 * wbuf", "const u8 * gbuf", "const u8 * params", "u32 n4"], """
    const u32 i = WG_X() * 256u + LID_X();
    if (i >= n4) return;
    const float * pp = (const float *) params;
    const float alpha = pp[0];
    const float keep = 1.0f - alpha * pp[1];
    f32x4 w = ((f32x4 *)wbuf)[i];
    const f32x4 g = ((const f32x4 *)gbuf)[i];
    ((f32x4 *)wbuf)[i] = w * keep - g * alpha;
"""))
    out.append(emit_kernel("k_opt_step_adamw_f32",
        ["u8 * wbuf", "const u8 * gbuf", "u8 * mbuf", "u8 * vbuf",
         "const u8 * params", "u32 ne0", "u32 ne1", "u32 ne2", "u32 ne3",
         "u64 nb0", "u64 nb1", "u64 nb2", "u64 nb3"], """
    u64 i = (u64) WG_X() * 256u + LID_X();
    u64 total = (u64) ne0 * ne1 * ne2 * ne3;
    if (i >= total) return;
    u64 t = i;
    u32 i0 = (u32) (t % ne0); t /= ne0;
    u32 i1 = (u32) (t % ne1); t /= ne1;
    u32 i2 = (u32) (t % ne2); t /= ne2;
    u32 i3 = (u32) t;
    u64 off = (u64) i0 * nb0 + (u64) i1 * nb1 + (u64) i2 * nb2 + (u64) i3 * nb3;
    const float * pp = (const float *) params;
    float alpha = pp[0], beta1 = pp[1], beta2 = pp[2], eps = pp[3];
    float wd = pp[4], beta1h = pp[5], beta2h = pp[6];
    float keep = 1.0f - alpha * wd;
    float * w = (float *) (wbuf + off);
    const float * g = (const float *) (gbuf + off);
    float * m = (float *) (mbuf + off);
    float * v = (float *) (vbuf + off);
    m[0] = m[0] * beta1 + g[0] * (1.0f - beta1);
    v[0] = v[0] * beta2 + g[0] * g[0] * (1.0f - beta2);
    float mh = m[0] * beta1h;
    float vh = sqrtf(v[0] * beta2h) + eps;
    w[0] = w[0] * keep - alpha * mh / vh;
"""))

    out.append(emit_kernel("k_opt_step_sgd_f32",
        ["u8 * wbuf", "const u8 * gbuf", "const u8 * params",
         "u32 ne0", "u32 ne1", "u32 ne2", "u32 ne3",
         "u64 nb0", "u64 nb1", "u64 nb2", "u64 nb3"], """
    u64 i = (u64) WG_X() * 256u + LID_X();
    u64 total = (u64) ne0 * ne1 * ne2 * ne3;
    if (i >= total) return;
    u64 t = i;
    u32 i0 = (u32) (t % ne0); t /= ne0;
    u32 i1 = (u32) (t % ne1); t /= ne1;
    u32 i2 = (u32) (t % ne2); t /= ne2;
    u32 i3 = (u32) t;
    u64 off = (u64) i0 * nb0 + (u64) i1 * nb1 + (u64) i2 * nb2 + (u64) i3 * nb3;
    const float * pp = (const float *) params;
    float alpha = pp[0];
    float keep = 1.0f - alpha * pp[1];
    float * w = (float *) (wbuf + off);
    const float * g = (const float *) (gbuf + off);
    w[0] = w[0] * keep - alpha * g[0];
"""))
    return out

# === WAVE-12 PACK-B & MOE-GATHER KERNELS END ===

# === WAVE-12 BATCH 2: 15_ssm_conv ===
# === WAVE-12 SSM SCAN & CONCAT-CONV-SILU KERNELS START ===
# === WAVE-12 SSM SCAN & CONCAT-CONV-SILU KERNELS END ===

# === WAVE-12 BATCH 2: 22_argsort ===
# === WAVE-12 ARGSORT RADIX (<=32 KiB LDS) & PURE-VALU BITONIC SORT KERNELS ===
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
static inline u32 w12_sort_xor1_u32_(u32 x) {{
    return (u32)__builtin_amdgcn_mov_dpp((int)x, 0xb1, 0xf, 0xf, 1);
}}
static inline u32 w12_sort_xor2_u32_(u32 x) {{
    return (u32)__builtin_amdgcn_mov_dpp((int)x, 0x4e, 0xf, 0xf, 1);
}}
static inline u32 w12_sort_xor4_u32_(u32 x) {{
    return (u32)__builtin_amdgcn_permlane16(x, x, 0x32107654u, 0xba98fedcu, 1, 0);
}}
static inline u32 w12_sort_xor8_u32_(u32 x) {{
    return (u32)__builtin_amdgcn_permlane16(x, x, 0xfedcba98u, 0x76543210u, 1, 0);
}}
static inline u32 w12_sort_xor16_u32_(u32 x) {{
    return (u32)__builtin_amdgcn_permlanex16(x, x, 0x76543210u, 0xfedcba98u, 1, 0);
}}
static inline u64 w12_sort_shfl_u64_1_(u64 p) {{
    return ((u64)w12_sort_xor1_u32_((u32)(p >> 32)) << 32) | (u64)w12_sort_xor1_u32_((u32)p);
}}
static inline u64 w12_sort_shfl_u64_2_(u64 p) {{
    return ((u64)w12_sort_xor2_u32_((u32)(p >> 32)) << 32) | (u64)w12_sort_xor2_u32_((u32)p);
}}
static inline u64 w12_sort_shfl_u64_4_(u64 p) {{
    return ((u64)w12_sort_xor4_u32_((u32)(p >> 32)) << 32) | (u64)w12_sort_xor4_u32_((u32)p);
}}
static inline u64 w12_sort_shfl_u64_8_(u64 p) {{
    return ((u64)w12_sort_xor8_u32_((u32)(p >> 32)) << 32) | (u64)w12_sort_xor8_u32_((u32)p);
}}
static inline u64 w12_sort_shfl_u64_16_(u64 p) {{
    return ((u64)w12_sort_xor16_u32_((u32)(p >> 32)) << 32) | (u64)w12_sort_xor16_u32_((u32)p);
}}
static inline u64 w12_sort_cex_lane_(u64 a, u64 b, bool want_max) {{
    return ((a < b) == want_max) ? b : a;
}}
static inline u32 w12_sort_warp_scan_inc_u32_(u32 v, u32 lane) {{
    u32 t;
    t = (u32)__builtin_amdgcn_mov_dpp((int)v, 0x111, 0xf, 0xf, 1);
    if ((lane & 15u) >= 1u) v += t;
    t = (u32)__builtin_amdgcn_mov_dpp((int)v, 0x112, 0xf, 0xf, 1);
    if ((lane & 15u) >= 2u) v += t;
    t = (u32)__builtin_amdgcn_mov_dpp((int)v, 0x114, 0xf, 0xf, 1);
    if ((lane & 15u) >= 4u) v += t;
    t = (u32)__builtin_amdgcn_mov_dpp((int)v, 0x118, 0xf, 0xf, 1);
    if ((lane & 15u) >= 8u) v += t;
    u32 lo_sum = (u32)__builtin_amdgcn_permlanex16(v, v, 0xffffffffu, 0xffffffffu, 1, 0);
    if (lane >= 16u) v += lo_sum;
    return v;
}}
static inline void w12_sort_ballot8_pair_(u32 d0, u32 d1, u32 * s0_out, u32 * s1_out) {{
    u32 s0, s1, t0, t1;
    u32 sb0, sb1;
    __asm__(
        {_gen_ballot8_pair_asm()}
        : "=&v"(s0), "=&v"(s1), "=&v"(t0), "=&v"(t1),
          "=&s"(sb0), "=&s"(sb1)
        : "v"(d0), "v"(d1)
    );
    *s0_out = s0; *s1_out = s1;
}}
static inline u32 w12_sort_leader_lds_add_rtn_async_(
    __attribute__((address_space(3))) u32 * addr, u32 cnt, u32 rank) {{
    u32 base = 0u;
    u32 s_mask, s_save;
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
    u32 inc = all_eq ? 32u : 1u;
    u32 do_add = (!all_eq || lane == 0u) ? 1u : 0u;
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
                            if (((k0 * 32) & ksz) == 0):
                                lines.append(f"    {{ u64 a_ = pv[{k0}], b_ = pv[{k1}]; bool sw_ = (b_ < a_); pv[{k0}] = sw_ ? b_ : a_; pv[{k1}] = sw_ ? a_ : b_; }}")
                            else:
                                lines.append(f"    {{ u64 a_ = pv[{k0}], b_ = pv[{k1}]; bool sw_ = (a_ < b_); pv[{k0}] = sw_ ? b_ : a_; pv[{k1}] = sw_ ? a_ : b_; }}")
                        else:
                            lines.append(f"    {{ u64 a_ = pv[{k0}], b_ = pv[{k1}]; bool asc_ = ((({base_expr} + {k0*32}u) & {ksz}u) == 0u); bool sw_ = asc_ ? (b_ < a_) : (a_ < b_); pv[{k0}] = sw_ ? b_ : a_; pv[{k1}] = sw_ ? a_ : b_; }}")
                else:
                    shfl = f"w12_sort_shfl_u64_{j}_"
                    if ksz < 32:
                        lines.append(f"    {{ bool wm_ = (((lane & {j}u) != 0u) != ((lane & {ksz}u) != 0u));")
                        for k in range(K):
                            lines.append(f"      pv[{k}] = w12_sort_cex_lane_(pv[{k}], {shfl}(pv[{k}]), wm_);")
                        lines.append("    }")
                    else:
                        lines.append(f"    {{ bool bj_ = ((lane & {j}u) != 0u);")
                        for k in range(K):
                            if base_expr == "0u":
                                wm_e = "(!bj_)" if (((k * 32) & ksz) != 0) else "bj_"
                            else:
                                wm_e = f"(bj_ != ((({base_expr} + {k*32}u) & {ksz}u) != 0u))"
                            lines.append(f"      pv[{k}] = w12_sort_cex_lane_(pv[{k}], {shfl}(pv[{k}]), {wm_e});")
                        lines.append("    }")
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
                lines.append(f"    {{ u64 a_ = pv[{k0}], b_ = pv[{k1}]; bool asc_ = ((({base_expr} + {k0*32}u) & {ksz_val}u) == 0u); bool sw_ = asc_ ? (b_ < a_) : (a_ < b_); pv[{k0}] = sw_ ? b_ : a_; pv[{k1}] = sw_ ? a_ : b_; }}")
            j >>= 1
        for j in (16, 8, 4, 2, 1):
            shfl = f"w12_sort_shfl_u64_{j}_"
            lines.append(f"    {{ bool bj_ = ((lane & {j}u) != 0u);")
            for k in range(K):
                lines.append(f"      pv[{k}] = w12_sort_cex_lane_(pv[{k}], {shfl}(pv[{k}]), bj_ != ((({base_expr} + {k*32}u) & {ksz_val}u) != 0u));")
            lines.append("    }")
        return "\n".join(lines)

    row_addr_snippet = """    u64 s_off = (u64)row * s_nb1;
    u64 d_off = (u64)row * d_nb1;
    if (row >= ne1) {
        u32 i1_ = row % ne1; u32 t_ = row / ne1;
        u32 i2_ = t_ % ne2;  u32 i3_ = t_ / ne2;
        s_off = (u64)i1_ * s_nb1 + (u64)i2_ * s_nb2 + (u64)i3_ * s_nb3;
        d_off = (u64)i1_ * d_nb1 + (u64)i2_ * d_nb2 + (u64)i3_ * d_nb3;
    }
    const float * sr = (const float *)((const u8 *)src + s_off);
    u8 * drow = dst + d_off;"""

    # 1. Zero-LDS, Zero-Barrier Pure-VALU Warp Bitonic Kernels (P = 32, 64, 128, 256, 512)
    warp_params = [
        "const float * src", "u8 * dst",
        "u32 n", "u32 out_count", "u32 asc", "u32 n_rows", "u32 wpr",
        "u32 ne1", "u32 ne2",
        "u64 s_nb1", "u64 s_nb2", "u64 s_nb3",
        "u64 d_nb1", "u64 d_nb2", "u64 d_nb3",
    ]
    for P in (32, 64, 128, 256, 512):
        K = P // 32
        net = _gen_warp_bitonic_net(K, "0u", P)
        body = f"""
    const u32 tid  = LID_X();
    const u32 lane = tid & 31u;
    const u32 wid  = tid >> 5;
    const u32 row  = WG_X() * wpr + wid;
    if (row >= n_rows) return;
{row_addr_snippet}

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

{net}

    if (out_count == {P}u) {{
        #pragma unroll
        for (u32 k = 0u; k < {K}u; ++k) {{
            *(i32 *)(drow + (u64)(k * 32u + lane) * 4u) = (i32)(u32)pv[k];
        }}
    }} else {{
        #pragma unroll
        for (u32 k = 0u; k < {K}u; ++k) {{
            u32 g = k * 32u + lane;
            if (g < out_count) *(i32 *)(drow + (u64)g * 4u) = (i32)(u32)pv[k];
        }}
    }}
"""
        out.append(emit_kernel(f"k_bitonic_warp{P}_f32", warp_params, body,
                               attrs="amdgpu_flat_work_group_size(32, 128)"))

    # 2. Low-Latency Multi-Warp Double-Buffered LDS Bitonic Kernels (P = 256: 1 bar, P = 512/1024: 3 bars)
    lds_bitonic_params = [
        "const float * src", "u8 * dst",
        "u32 n", "u32 out_count", "u32 asc", "u32 n_rows",
        "u32 ne1", "u32 ne2",
        "u64 s_nb1", "u64 s_nb2", "u64 s_nb3",
        "u64 d_nb1", "u64 d_nb2", "u64 d_nb3",
    ]
    body_lds256 = f"""
    __attribute__((address_space(3), aligned(16))) static u64 lds_p[256];
    const u32 tid  = LID_X();
    const u32 lane = tid & 31u;
    const u32 wid  = tid >> 5;
    const u32 row  = WG_X();
    if (row >= n_rows) return;
{row_addr_snippet}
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
    {{
        const u32 pb = (wid ^ 1u) * 128u;
        const bool wm = (wid != 0u);
        #pragma unroll
        for (u32 k = 0u; k < 4u; ++k) pv[k] = w12_sort_cex_lane_(pv[k], lds_p[pb + k * 32u + lane], wm);
    }}
{_gen_warp_merge(4, 256, "base_w")}
    #pragma unroll
    for (u32 k = 0u; k < 4u; ++k) {{
        u32 g = base_w + k * 32u + lane;
        if (g < out_count) *(i32 *)(drow + (u64)g * 4u) = (i32)(u32)pv[k];
    }}
"""
    out.append(emit_kernel("k_bitonic_lds256_f32", lds_bitonic_params, body_lds256,
                           attrs="amdgpu_flat_work_group_size(64, 64)"))

    for P, K in ((512, 4), (1024, 8)):
        W = 32 * K
        body_4w = f"""
    __attribute__((address_space(3), aligned(16))) static u64 lds_p0[{P}];
    __attribute__((address_space(3), aligned(16))) static u64 lds_p1[{P}];
    const u32 tid  = LID_X();
    const u32 lane = tid & 31u;
    const u32 wid  = tid >> 5;
    const u32 row  = WG_X();
    if (row >= n_rows) return;
{row_addr_snippet}
    const u32 base_w = wid * {W}u;
    u64 pv[{K}];
    if (base_w + {W}u <= n) {{
        float fv[{K}];
        #pragma unroll
        for (u32 k = 0u; k < {K}u; ++k) fv[k] = sr[base_w + k * 32u + lane];
        #pragma unroll
        for (u32 k = 0u; k < {K}u; ++k) pv[k] = ((u64)f32_radix_key_(fv[k], asc) << 32) | (u64)(base_w + k * 32u + lane);
    }} else {{
        #pragma unroll
        for (u32 k = 0u; k < {K}u; ++k) {{
            u32 g = base_w + k * 32u + lane;
            pv[k] = (g < n) ? (((u64)f32_radix_key_(sr[g], asc) << 32) | (u64)g) : 0xffffffff0000ffffull;
        }}
    }}
{_gen_warp_bitonic_net(K, "base_w", W)}
    #pragma unroll
    for (u32 k = 0u; k < {K}u; ++k) lds_p0[base_w + k * 32u + lane] = pv[k];
    BARRIER();
    {{
        const u32 pb = (wid ^ 1u) * {W}u;
        const bool wm = ((wid & 1u) != 0u) != ((wid & 2u) != 0u);
        #pragma unroll
        for (u32 k = 0u; k < {K}u; ++k) pv[k] = w12_sort_cex_lane_(pv[k], lds_p0[pb + k * 32u + lane], wm);
    }}
{_gen_warp_merge(K, 2 * W, "base_w")}
    #pragma unroll
    for (u32 k = 0u; k < {K}u; ++k) lds_p1[base_w + k * 32u + lane] = pv[k];
    BARRIER();
    {{
        const u32 pb = (wid ^ 2u) * {W}u;
        const bool wm = ((wid & 2u) != 0u);
        #pragma unroll
        for (u32 k = 0u; k < {K}u; ++k) pv[k] = w12_sort_cex_lane_(pv[k], lds_p1[pb + k * 32u + lane], wm);
    }}
    #pragma unroll
    for (u32 k = 0u; k < {K}u; ++k) lds_p0[base_w + k * 32u + lane] = pv[k];
    BARRIER();
    {{
        const u32 pb = (wid ^ 1u) * {W}u;
        const bool wm = ((wid & 1u) != 0u);
        #pragma unroll
        for (u32 k = 0u; k < {K}u; ++k) pv[k] = w12_sort_cex_lane_(pv[k], lds_p0[pb + k * 32u + lane], wm);
    }}
{_gen_warp_merge(K, P, "base_w")}
    #pragma unroll
    for (u32 k = 0u; k < {K}u; ++k) {{
        u32 g = base_w + k * 32u + lane;
        if (g < out_count) *(i32 *)(drow + (u64)g * 4u) = (i32)(u32)pv[k];
    }}
"""
        out.append(emit_kernel(f"k_bitonic_lds{P}_f32", lds_bitonic_params, body_4w,
                               attrs="amdgpu_flat_work_group_size(128, 128)"))

    # 3. <=32 KiB LDS 4-Pass 8-bit Software-Pipelined LSD Radix Sort (2k / 4k / 8k, bx = 256)
    radix_params = [
        "const float * src", "u8 * dst",
        "u32 n", "u32 out_count", "u32 asc", "u32 ne1", "u32 ne2",
        "u64 s_nb1", "u64 s_nb2", "u64 s_nb3",
        "u64 d_nb1", "u64 d_nb2", "u64 d_nb3",
    ]
    for max_n, sfx, wpe_attr in (
        (2048, "2k", "amdgpu_flat_work_group_size(256, 256), amdgpu_waves_per_eu(8, 16)"),
        (4096, "4k", "amdgpu_flat_work_group_size(256, 256), amdgpu_waves_per_eu(8, 16)"),
        (8192, "8k", "amdgpu_flat_work_group_size(256, 256), amdgpu_waves_per_eu(8, 8)"),
    ):
        K = max_n // 256
        K2 = K // 2
        wh_stride = 260 if max_n == 8192 else 256
        lds_words = max(max_n, max_n // 2 + 8 * wh_stride)

        scatter_steps = []
        for g4 in range(0, K, 4):
            p0, p1 = g4 // 2, g4 // 2 + 1
            scatter_steps.append(f"""
        {{
            u32 d0_ = (mk[{g4}]   >> shift) & 255u;
            u32 d1_ = (mk[{g4+1}] >> shift) & 255u;
            u32 s0_, s1_;
            w12_sort_ballot8_pair_(d0_, d1_, &s0_, &s1_);
            u32 r0_ = (u32)__builtin_amdgcn_mbcnt_lo((int)s0_, 0);
            u32 c0_ = (u32)__builtin_popcount(s0_);
            u32 l0_ = (u32)__builtin_ctz(s0_);
            u32 b0_ = w12_sort_leader_lds_add_rtn_async_(&wh_my[d0_], c0_, r0_);

            u32 r1_ = (u32)__builtin_amdgcn_mbcnt_lo((int)s1_, 0);
            u32 c1_ = (u32)__builtin_popcount(s1_);
            u32 l1_ = (u32)__builtin_ctz(s1_);
            u32 b1_ = w12_sort_leader_lds_add_rtn_async_(&wh_my[d1_], c1_, r1_);

            u32 d2_ = (mk[{g4+2}] >> shift) & 255u;
            u32 d3_ = (mk[{g4+3}] >> shift) & 255u;
            u32 s2_, s3_;
            w12_sort_ballot8_pair_(d2_, d3_, &s2_, &s3_);
            u32 r2_ = (u32)__builtin_amdgcn_mbcnt_lo((int)s2_, 0);
            u32 c2_ = (u32)__builtin_popcount(s2_);
            u32 l2_ = (u32)__builtin_ctz(s2_);
            u32 b2_ = w12_sort_leader_lds_add_rtn_async_(&wh_my[d2_], c2_, r2_);

            u32 r3_ = (u32)__builtin_amdgcn_mbcnt_lo((int)s3_, 0);
            u32 c3_ = (u32)__builtin_popcount(s3_);
            u32 l3_ = (u32)__builtin_ctz(s3_);
            u32 b3_ = w12_sort_leader_lds_add_rtn_async_(&wh_my[d3_], c3_, r3_);

            __asm__ volatile("s_waitcnt lgkmcnt(0)" : "+v"(b0_), "+v"(b1_), "+v"(b2_), "+v"(b3_) :: "memory");

            u32 dp0_ = (u32)__builtin_amdgcn_ds_bpermute((int)(l0_ << 2), (int)b0_) + r0_;
            u32 dp1_ = (u32)__builtin_amdgcn_ds_bpermute((int)(l1_ << 2), (int)b1_) + r1_;
            u32 dp2_ = (u32)__builtin_amdgcn_ds_bpermute((int)(l2_ << 2), (int)b2_) + r2_;
            u32 dp3_ = (u32)__builtin_amdgcn_ds_bpermute((int)(l3_ << 2), (int)b3_) + r3_;

            lds_idx[dp0_] = (u16)(mi[{p0}] & 0xffffu);
            lds_idx[dp1_] = (u16)(mi[{p0}] >> 16);
            lds_idx[dp2_] = (u16)(mi[{p1}] & 0xffffu);
            lds_idx[dp3_] = (u16)(mi[{p1}] >> 16);
            mdp[{p0}] = (dp0_ & 0xffffu) | (dp1_ << 16);
            mdp[{p1}] = (dp2_ & 0xffffu) | (dp3_ << 16);
        }}""")

        body_radix = f"""
    __attribute__((address_space(3), aligned(16))) static u32 lds_buf[{lds_words}];
    __attribute__((address_space(3))) u16 * lds_idx  = (__attribute__((address_space(3))) u16 *)lds_buf;
    __attribute__((address_space(3))) u32 * lds_wh   = &lds_buf[{max_n // 2}];
    __attribute__((address_space(3))) u32 * lds_wsum = lds_buf;
    const u32 row  = WG_X();
    const u32 tid  = LID_X();
    const u32 lane = tid & 31u;
    const u32 wid  = tid >> 5;
{row_addr_snippet}

    const u32 w_start = wid * {K * 32}u;
    __attribute__((address_space(3))) u32 * wh_my = lds_wh + wid * {wh_stride}u;

    u32 mk[{K}];
    u32 mi[{K2}];
    u32 mdp[{K2}];
    if (w_start + {K * 32}u <= n) {{
        float fv[{K}];
        #pragma unroll
        for (u32 k = 0u; k < {K}u; ++k) fv[k] = sr[w_start + k * 32u + lane];
        #pragma unroll
        for (u32 k = 0u; k < {K}u; ++k) mk[k] = f32_radix_key_(fv[k], asc);
        #pragma unroll
        for (u32 k = 0u; k < {K2}u; ++k) {{
            u32 p0 = w_start + (k * 2u) * 32u + lane;
            mi[k] = p0 | ((p0 + 32u) << 16);
        }}
    }} else {{
        #pragma unroll
        for (u32 k = 0u; k < {K}u; ++k) {{
            u32 p = w_start + k * 32u + lane;
            mk[k] = (p < n) ? f32_radix_key_(sr[p], asc) : 0xffffffffu;
        }}
        #pragma unroll
        for (u32 k = 0u; k < {K2}u; ++k) {{
            u32 p0 = w_start + (k * 2u) * 32u + lane;
            u32 p1 = p0 + 32u;
            mi[k] = ((p0 < n) ? p0 : 0xffffu) | (((p1 < n) ? p1 : 0xffffu) << 16);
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
            for (u32 k = 0u; k < {K}u; ++k) {{
                __atomic_fetch_add(&wh_my[(mk[k] >> shift) & 255u], 1u, __ATOMIC_RELAXED);
            }}
        }} else {{
            #pragma unroll
            for (u32 k = 0u; k < {K}u; ++k) {{
                w12_sort_hist_p3_add_(wh_my, (mk[k] >> 24u) & 255u, lane);
            }}
        }}
        BARRIER();

        u32 wsum = 0u;
        #pragma unroll
        for (u32 w = 0u; w < 8u; ++w) {{
            u32 c = lds_wh[w * {wh_stride}u + tid];
            lds_wh[w * {wh_stride}u + tid] = wsum;
            wsum += c;
        }}
        u32 scan = w12_sort_warp_scan_inc_u32_(wsum, lane);
        if (lane == 31u) lds_wsum[wid] = scan;
        BARRIER();
        u32 w_off = 0u;
        #pragma unroll
        for (u32 w = 0u; w < 8u; ++w) {{
            if (w < wid) w_off += lds_wsum[w];
        }}
        u32 bin_base = w_off + scan - wsum;
        #pragma unroll
        for (u32 w = 0u; w < 8u; ++w) {{
            lds_wh[w * {wh_stride}u + tid] += bin_base;
        }}
        BARRIER();

{"".join(scatter_steps)}
        BARRIER();

        if (pass < 3u) {{
            #pragma unroll
            for (u32 k = 0u; k < {K2}u; ++k) {{
                u32 p0 = w_start + (k * 2u) * 32u + lane;
                mi[k] = (u32)lds_idx[p0] | ((u32)lds_idx[p0 + 32u] << 16);
            }}
            BARRIER();
            #pragma unroll
            for (u32 k = 0u; k < {K2}u; ++k) {{
                lds_buf[mdp[k] & 0xffffu] = mk[k * 2u];
                lds_buf[mdp[k] >> 16]     = mk[k * 2u + 1u];
            }}
            BARRIER();
            #pragma unroll
            for (u32 k = 0u; k < {K}u; ++k) {{
                mk[k] = lds_buf[w_start + k * 32u + lane];
            }}
            BARRIER();
        }}
    }}

    const u32 oc4 = out_count >> 2;
    if ((((u64)drow) & 15u) == 0u) {{
        u32x4 * dp4 = (u32x4 *)drow;
        const __attribute__((address_space(3))) u32x2 * idx_p2 = (const __attribute__((address_space(3))) u32x2 *)lds_idx;
        for (u32 i = tid; i < oc4; i += 256u) {{
            u32x2 w2 = idx_p2[i];
            dp4[i] = (u32x4){{w2[0] & 0xffffu, w2[0] >> 16, w2[1] & 0xffffu, w2[1] >> 16}};
        }}
        for (u32 i = (oc4 << 2) + tid; i < out_count; i += 256u) {{
            *(i32 *)(drow + (u64)i * 4u) = (i32)lds_idx[i];
        }}
    }} else {{
        for (u32 i = tid; i < out_count; i += 256u) {{
            *(i32 *)(drow + (u64)i * 4u) = (i32)lds_idx[i];
        }}
    }}
"""
        out.append(emit_kernel(f"k_argsort_radix{sfx}_f32", radix_params, body_radix,
                               attrs=wpe_attr))

    return out

# === WAVE-12 BATCH 3: 21_quant ===
def emit_w12_quant_q4k_q6k_iq4xs_kernels():
    """Wave-12 high-throughput warp-cooperative quantizers for Q4_K, Q6_K, IQ4_XS.
    Strictly additive (k_quant_*), 0 spills, 0 private mem, 0 flat_*, 0 ds_load_u8,
    exact IEEE NR reciprocals & bit-exact search steps (<1e-6 CPY TBO).
    """
    out = []

    out.append("#pragma clang fp contract(off)\n#pragma clang fp reciprocal(off)\n")
    out.append("""
/* Wave-12 Quantization Helpers (k_quant_*) */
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
    ]

    # -------------------------------------------------------------------------
    # 1. k_quant_q6_k: 2 SBs/warp (8 SBs/WG, bx=128), 100% bit-exact 19/19 steps
    #    - Normalized xn[16] in-place (<=96 VGPR -> 16 waves/SIMD MAX occupancy!)
    #    - Zero divisions inside 18-iter loop (cross-mult slx^2 * best_l2 > best_lx2 * sl2)
    #    - Register-only ds_bpermute bit-packing (zero lds_L, zero ds_load_u8!)
    #    - Stride-20 LDS transpose (5120 B) + SLC=1 loads + coalesced 420B (105 u32) writes
    # -------------------------------------------------------------------------
    out.append(emit_kernel("k_quant_q6_k", wq_params, r"""
    union w12_q6k_lds_t {
        float x[4 * 320];
        u8    out[4 * 420];
    };
    __attribute__((address_space(3), aligned(16))) static union w12_q6k_lds_t lds_u;
    const u32 tid   = LID_X();
    const u32 lane  = tid & 31u;
    const u32 wid   = tid >> 5;
    const u32 jb_w0 = (WG_X() * 4u + wid) * 2u;
    if (jb_w0 >= total_blocks) return;
    __attribute__((address_space(3))) float * const lds_w = lds_u.x + wid * 320u;
    const u32 sb    = lane >> 4;
    const u32 ib    = lane & 15u;
    const u32 jb_my = jb_w0 + sb;
    const bool valid = (jb_my < total_blocks);
    const u64 n01  = (u64)d_ne0 * (u64)d_ne1;
    const u64 n012 = n01 * (u64)d_ne2;
    const bool contig =
        (d_nb0 == 210u) &&
        (d_ne1 == 1u || (s_nb1 == (u64)d_ne0 * 1024u && d_nb1 == (u64)d_ne0 * 210u)) &&
        (d_ne2 == 1u || (s_nb2 == n01 * 1024u        && d_nb2 == n01 * 210u)) &&
        (d_ne3 == 1u || (s_nb3 == n012 * 1024u       && d_nb3 == n012 * 210u));
    const bool full_contig = contig && (jb_w0 + 2u <= total_blocks);
    const u32 ib0_ = lane >> 2;
    const u32 o0_  = (lane & 3u) * 4u;
    const u32 lds_st0 = ib0_ * 20u + o0_;
    const u32 lds_st1 = (ib0_ + 8u) * 20u + o0_;
    float xn[16];
    if (full_contig && ((((u64)src) & 3u) == 0u)) {
        __amdgpu_buffer_rsrc_t sr = w12_q_buf_rsrc_(src + (u64)jb_w0 * 1024u, 2048u);
        u32 voff = lane * 16u;
        f32x4 a0 = w12_q_ld_slc_f32x4_(sr, voff);
        f32x4 a1 = w12_q_ld_slc_f32x4_(sr, voff + 512u);
        f32x4 b0 = w12_q_ld_slc_f32x4_(sr, voff + 1024u);
        f32x4 b1 = w12_q_ld_slc_f32x4_(sr, voff + 1536u);
        *(__attribute__((address_space(3))) f32x4 *)(lds_w + lds_st0) = a0;
        *(__attribute__((address_space(3))) f32x4 *)(lds_w + lds_st1) = a1;
        __builtin_amdgcn_wave_barrier();
        WAVE_LDS_SYNC();
        if (sb == 0u) {
            const __attribute__((address_space(3))) f32x4 * lp = (const __attribute__((address_space(3))) f32x4 *)(lds_w + ib * 20u);
            #pragma unroll
            for (u32 q = 0u; q < 4u; ++q) {
                f32x4 v = lp[q];
                xn[q*4u+0u] = v[0]; xn[q*4u+1u] = v[1]; xn[q*4u+2u] = v[2]; xn[q*4u+3u] = v[3];
            }
        }
        WAVE_LDS_SYNC();
        __builtin_amdgcn_wave_barrier();
        *(__attribute__((address_space(3))) f32x4 *)(lds_w + lds_st0) = b0;
        *(__attribute__((address_space(3))) f32x4 *)(lds_w + lds_st1) = b1;
        __builtin_amdgcn_wave_barrier();
        WAVE_LDS_SYNC();
        if (sb == 1u) {
            const __attribute__((address_space(3))) f32x4 * lp = (const __attribute__((address_space(3))) f32x4 *)(lds_w + ib * 20u);
            #pragma unroll
            for (u32 q = 0u; q < 4u; ++q) {
                f32x4 v = lp[q];
                xn[q*4u+0u] = v[0]; xn[q*4u+1u] = v[1]; xn[q*4u+2u] = v[2]; xn[q*4u+3u] = v[3];
            }
        }
        WAVE_LDS_SYNC();
        __builtin_amdgcn_wave_barrier();
    } else {
        #pragma unroll
        for (u32 sbi = 0u; sbi < 2u; ++sbi) {
            u32 jb_ = jb_w0 + sbi;
            if (jb_ < total_blocks) {
                const __attribute__((address_space(1))) u8 * sf_b;
                if (contig) {
                    sf_b = (const __attribute__((address_space(1))) u8 *)(src + (u64)jb_ * 1024u);
                } else {
                    u32 t = jb_;
                    u32 i0 = t % d_ne0; t /= d_ne0;
                    u32 i1 = t % d_ne1; t /= d_ne1;
                    u32 i2 = t % d_ne2;
                    u32 i3 = t / d_ne2;
                    sf_b = (const __attribute__((address_space(1))) u8 *)(src + (u64)(i0 * 256u) * 4u + (u64)i1 * s_nb1 + (u64)i2 * s_nb2 + (u64)i3 * s_nb3);
                }
                *(__attribute__((address_space(3))) f32x4 *)(lds_w + lds_st0) = *(const __attribute__((address_space(1))) f32x4_u *)(sf_b + lane * 16u);
                *(__attribute__((address_space(3))) f32x4 *)(lds_w + lds_st1) = *(const __attribute__((address_space(1))) f32x4_u *)(sf_b + 512u + lane * 16u);
            }
            __builtin_amdgcn_wave_barrier();
            WAVE_LDS_SYNC();
            if (sb == sbi && valid) {
                const __attribute__((address_space(3))) f32x4 * lp = (const __attribute__((address_space(3))) f32x4 *)(lds_w + ib * 20u);
                #pragma unroll
                for (u32 q = 0u; q < 4u; ++q) {
                    f32x4 v = lp[q];
                    xn[q*4u+0u] = v[0]; xn[q*4u+1u] = v[1]; xn[q*4u+2u] = v[2]; xn[q*4u+3u] = v[3];
                }
            }
            WAVE_LDS_SYNC();
            __builtin_amdgcn_wave_barrier();
        }
    }
    float sc_best = 0.0f, maxv = 0.0f;
    if (valid) {
        float amax = 0.0f;
        #pragma unroll
        for (u32 i = 0u; i < 16u; ++i) {
            float ax = fabsf(xn[i]);
            if (ax > amax) { amax = ax; maxv = xn[i]; }
        }
        if (amax >= 1.0e-15f) {
            float inv_maxv = 1.0f / maxv;
            float wv[16], wxv[16];
            float sumlx = 0.0f, suml2 = 0.0f;
            float isc0 = -32.0f * inv_maxv;
            #pragma unroll
            for (u32 i = 0u; i < 16u; ++i) {
                float x = xn[i];
                float w = x * x;
                float wx = w * x;
                wv[i] = w;
                wxv[i] = wx;
                float fl = w12_q_fmed3_(-32.0f, __builtin_rintf(isc0 * x), 31.0f);
                sumlx += wx * fl;
                suml2 += (w * fl) * fl;
            }
            sc_best = (suml2 != 0.0f) ? (sumlx / suml2) : 0.0f;
            float best = sc_best * sumlx;
            #pragma clang loop unroll(disable)
            for (int k = 0; k < 18; ++k) {
                int is_v = (k < 9) ? (k - 9) : (k - 8);
                float isc = (-32.0f - 0.1f * (float)is_v) * inv_maxv;
                float slx = 0.0f, sl2 = 0.0f;
                #pragma unroll
                for (u32 i = 0u; i < 16u; ++i) {
                    float fl = w12_q_fmed3_(-32.0f, __builtin_rintf(isc * xn[i]), 31.0f);
                    slx += wxv[i] * fl;
                    sl2 += (wv[i] * fl) * fl;
                }
                if (sl2 > 0.0f && slx * slx > best * sl2) {
                    sc_best = slx / sl2;
                    best = sc_best * slx;
                }
            }
        }
    }
    float gmax = sc_best;
    u32 gib = ib;
    {
        float b1 = dpp_quad_xor1_(gmax); u32 i1 = dpp_quad_xor1_u32_(gib);
        float a0 = fabsf(gmax), a1 = fabsf(b1);
        if (a1 > a0 || (a1 == a0 && i1 < gib)) { gmax = b1; gib = i1; }
        float b2 = dpp_quad_xor2_(gmax); u32 i2 = dpp_quad_xor2_u32_(gib);
        a0 = fabsf(gmax); a1 = fabsf(b2);
        if (a1 > a0 || (a1 == a0 && i2 < gib)) { gmax = b2; gib = i2; }
    }
    #pragma unroll
    for (u32 mask = 4u; mask <= 8u; mask <<= 1) {
        int pa = (int)((lane ^ mask) * 4u);
        union { float f; u32 u; } a, b;
        a.f = gmax;
        b.u = (u32)__builtin_amdgcn_ds_bpermute(pa, (int)a.u);
        u32 oib = (u32)__builtin_amdgcn_ds_bpermute(pa, (int)gib);
        float a0 = fabsf(gmax), a1 = fabsf(b.f);
        if (a1 > a0 || (a1 == a0 && oib < gib)) { gmax = b.f; gib = oib; }
    }
    u16 h_d = 0u;
    i32 sq_i = 0;
    u32 lo_w[4] = {0u, 0u, 0u, 0u};
    u32 hi_w[4] = {0u, 0u, 0u, 0u};
    if (valid && fabsf(gmax) >= 1.0e-15f) {
        float iscale = -128.0f / gmax;
        h_d = f32_to_fp16(1.0f / iscale);
        float dv = fp16_to_f32(h_d);
        sq_i = q_max_i_(-128, q_min_i_(127, q_nearest_(iscale * sc_best)));
        float d = dv * (float)sq_i;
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
    u32 sq_b0 = (u32)(u8)(i8)sq_i;
    u32 sq_b1 = dpp_quad_xor1_u32_(sq_b0);
    u16 sq_p2 = (u16)(sq_b0 | (sq_b1 << 8));
    if (full_contig) {
        __attribute__((address_space(3))) u8 * lw  = lds_u.out + wid * 420u;
        __attribute__((address_space(3))) u8 * lsb = lw + sb * 210u;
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
        if ((ib & 1u) == 0u) {
            *(__attribute__((address_space(3))) u16 *)(lsb + 192u + ib) = sq_p2;
        }
        if (ib == 0u) {
            *(__attribute__((address_space(3))) u16 *)(lsb + 208u) = h_d;
        }
        __builtin_amdgcn_wave_barrier();
        WAVE_LDS_SYNC();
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
        if (contig) {
            dp_my = (__attribute__((address_space(1))) u8 *)(dst + (u64)jb_my * 210u);
        } else {
            u32 t = jb_my;
            u32 i0 = t % d_ne0; t /= d_ne0;
            u32 i1 = t % d_ne1; t /= d_ne1;
            u32 i2 = t % d_ne2;
            u32 i3 = t / d_ne2;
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
""", attrs="amdgpu_flat_work_group_size(128, 128)"))

    # k_quant_iq4_xs removed: non-associative parallel sub-block reduction diverged from CPU reference
    # on ~1/5 random seeds (NMSE > 1e-6); CPY f32->iq4_xs routes to bit-exact k_copy_quant_k2_generic.

    out.append("#pragma clang fp contract(fast)\n#pragma clang fp reciprocal(on)\n")
    return out

# === WAVE-12 HC-POST + SIGMOID + RMS (+ HC-DOWN) KERNELS END ===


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

# === WAVE-12 (23_layout_transpose_repeat_norms) KERNELS START ===
def emit_w12_23_layout_transpose_repeat_norms_kernels():
    out = []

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
static inline f32x4 w12_23_ld_f32x4_nt_(const __attribute__((address_space(1))) f32x4 * p) { return __builtin_nontemporal_load(p); }
static inline void  w12_23_st_f32x4_ca_(f32x4 v, __attribute__((address_space(1))) f32x4 * p) { *p = v; }
static inline void  w12_23_st_f32x4_nt_(f32x4 v, __attribute__((address_space(1))) f32x4 * p) { __builtin_nontemporal_store(v, p); }
static inline u32x4 w12_23_ld_u32x4_ca_(const __attribute__((address_space(1))) u32x4 * p) { return *p; }
static inline u32x4 w12_23_ld_u32x4_nt_(const __attribute__((address_space(1))) u32x4 * p) { return __builtin_nontemporal_load(p); }
static inline void  w12_23_st_u32x4_ca_(u32x4 v, __attribute__((address_space(1))) u32x4 * p) { *p = v; }
static inline void  w12_23_st_u32x4_nt_(u32x4 v, __attribute__((address_space(1))) u32x4 * p) { __builtin_nontemporal_store(v, p); }
static inline u32x2 w12_23_ld_u32x2_ca_(const __attribute__((address_space(1))) u32x2 * p) { return *p; }
static inline u32x2 w12_23_ld_u32x2_nt_(const __attribute__((address_space(1))) u32x2 * p) { return __builtin_nontemporal_load(p); }
static inline void  w12_23_st_u32x2_ca_(u32x2 v, __attribute__((address_space(1))) u32x2 * p) { *p = v; }
static inline void  w12_23_st_u32x2_nt_(u32x2 v, __attribute__((address_space(1))) u32x2 * p) { __builtin_nontemporal_store(v, p); }
static inline void  w12_23_st_f32x4_rt_fn_(u32 slc, f32x4 v, __attribute__((address_space(1))) f32x4 * p) { if (slc) w12_23_st_f32x4_nt_(v, p); else w12_23_st_f32x4_ca_(v, p); }
static inline void  w12_23_st_u32x4_rt_fn_(u32 slc, u32x4 v, __attribute__((address_space(1))) u32x4 * p) { if (slc) w12_23_st_u32x4_nt_(v, p); else w12_23_st_u32x4_ca_(v, p); }
static inline void  w12_23_st_u32x2_rt_fn_(u32 slc, u32x2 v, __attribute__((address_space(1))) u32x2 * p) { if (slc) w12_23_st_u32x2_nt_(v, p); else w12_23_st_u32x2_ca_(v, p); }
#define w12_23_ld_f32x4_rt_(p)    (kfd_slc ? w12_23_ld_f32x4_nt_(p) : w12_23_ld_f32x4_ca_(p))
#define w12_23_st_f32x4_rt_(...)  w12_23_st_f32x4_rt_fn_(kfd_slc, __VA_ARGS__)
#define w12_23_ld_u32x4_rt_(p)    (kfd_slc ? w12_23_ld_u32x4_nt_(p) : w12_23_ld_u32x4_ca_(p))
#define w12_23_st_u32x4_rt_(...)  w12_23_st_u32x4_rt_fn_(kfd_slc, __VA_ARGS__)
#define w12_23_ld_u32x2_rt_(p)    (kfd_slc ? w12_23_ld_u32x2_nt_(p) : w12_23_ld_u32x2_ca_(p))
#define w12_23_st_u32x2_rt_(...)  w12_23_st_u32x2_rt_fn_(kfd_slc, __VA_ARGS__)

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

    # ------------------------------------------------------------------
    # 1. 64x64 Padded-LDS Bank-Conflict-Free Diagonal-Swizzled Transpose
    # ------------------------------------------------------------------
    tr_params = [
        "w12_23_cptr_t src", "w12_23_ptr_t dst",
        "u32 ne0", "u32 ne1", "u32 ne2", "u32 ne3",
        "u64 s_nb0", "u64 s_nb2", "u64 s_nb3",
        "u64 d_nb1", "u64 d_nb2", "u64 d_nb3",
        "u32 tx_tiles", "u32 ty_tiles",
        "u32 m_tx", "u32 sh_tx",
        "u32 m_ne2", "u32 sh_ne2"]

    for nt_sfx, is_nt in (("", True),):
        ld_u4 = "w12_23_ld_u32x4_rt_"
        st_u4 = "w12_23_st_u32x4_rt_"
        ld_u2 = "w12_23_ld_u32x2_rt_"
        st_u2 = "w12_23_st_u32x2_rt_"

        out.append(_emit_w12_rt_kernel("k_transpose_u32", tr_params + ["u32 kfd_slc"], f"""
    __attribute__((address_space(3), aligned(16))) static u32 tile[64 * 65];
    const u32 tid = LID_X();
    const u32 ty = WG_X();
    const u32 gy = WG_Y();
    const u32 z  = WG_Z();
    if (ty >= ty_tiles || gy >= tx_tiles) return;
    u32 i2, i3;
    i3 = w12_23_divmod_u32_(z, ne2, m_ne2, sh_ne2, &i2);
    if (i3 >= ne3) return;
    const u32 tx = w12_23_mod_u32_(gy + ty, tx_tiles, m_tx, sh_tx);
    const u32 i0_base = tx * 64u;
    const u32 i1_base = ty * 64u;
    w12_23_cptr_t sb = src + (u64)i2 * s_nb2 + (u64)i3 * s_nb3;
    w12_23_ptr_t  db = dst + (u64)i2 * d_nb2 + (u64)i3 * d_nb3;
    const u32 g8  = tid & 7u;
    const u32 r32 = tid >> 3;
    const bool full_tile = (i0_base + 64u <= ne0) && (i1_base + 64u <= ne1);

    if (full_tile && ((((u64)sb) | s_nb0) & 15u) == 0u) {{
        const u32 sr = (r32 + tx * 3u + ty * 5u) & 31u;
        w12_23_cptr_t p0 = sb + (u64)(i0_base + sr) * s_nb0 + (u64)(i1_base + g8 * 4u) * 4u;
        w12_23_cptr_t p1 = sb + (u64)(i0_base + 32u + sr) * s_nb0 + (u64)(i1_base + g8 * 4u) * 4u;
        u32x4 v00 = {ld_u4}((const __attribute__((address_space(1))) u32x4 *)p0);
        u32x4 v01 = {ld_u4}((const __attribute__((address_space(1))) u32x4 *)(p0 + 128u));
        u32x4 v10 = {ld_u4}((const __attribute__((address_space(1))) u32x4 *)p1);
        u32x4 v11 = {ld_u4}((const __attribute__((address_space(1))) u32x4 *)(p1 + 128u));
        const u32 o0 = sr * 65u + g8 * 4u;
        const u32 o1 = (32u + sr) * 65u + g8 * 4u;
        tile[o0 + 0u]  = v00[0]; tile[o0 + 1u]  = v00[1]; tile[o0 + 2u]  = v00[2]; tile[o0 + 3u]  = v00[3];
        tile[o0 + 32u] = v01[0]; tile[o0 + 33u] = v01[1]; tile[o0 + 34u] = v01[2]; tile[o0 + 35u] = v01[3];
        tile[o1 + 0u]  = v10[0]; tile[o1 + 1u]  = v10[1]; tile[o1 + 2u]  = v10[2]; tile[o1 + 3u]  = v10[3];
        tile[o1 + 32u] = v11[0]; tile[o1 + 33u] = v11[1]; tile[o1 + 34u] = v11[2]; tile[o1 + 35u] = v11[3];
    }} else {{
        const u32 lx = tid & 31u;
        const u32 ly = tid >> 5;
        #pragma unroll
        for (u32 cb = 0u; cb < 2u; ++cb) {{
            const u32 i1_r = i1_base + cb * 32u + lx;
            if (i1_r < ne1) {{
                #pragma unroll
                for (u32 rb = 0u; rb < 2u; ++rb) {{
                    #pragma unroll
                    for (u32 p = 0u; p < 4u; ++p) {{
                        const u32 r0 = rb * 32u + ly + p * 8u;
                        const u32 i0_r = i0_base + r0;
                        if (i0_r < ne0) {{
                            tile[r0 * 65u + cb * 32u + lx] =
                                *(const __attribute__((address_space(1))) u32 *)(sb + (u64)i0_r * s_nb0 + (u64)i1_r * 4u);
                        }}
                    }}
                }}
            }}
        }}
    }}
    BARRIER();
    if (full_tile && ((((u64)db) | d_nb1) & 15u) == 0u) {{
        const u32 wr = (r32 + ty * 3u + tx * 5u) & 31u;
        const u32 c0 = g8 * 4u;
        const u32 c1 = 32u + g8 * 4u;
        u32x4 w00 = {{tile[(c0 + 0u) * 65u + wr],       tile[(c0 + 1u) * 65u + wr],
                      tile[(c0 + 2u) * 65u + wr],       tile[(c0 + 3u) * 65u + wr]}};
        u32x4 w01 = {{tile[(c1 + 0u) * 65u + wr],       tile[(c1 + 1u) * 65u + wr],
                      tile[(c1 + 2u) * 65u + wr],       tile[(c1 + 3u) * 65u + wr]}};
        u32x4 w10 = {{tile[(c0 + 0u) * 65u + 32u + wr], tile[(c0 + 1u) * 65u + 32u + wr],
                      tile[(c0 + 2u) * 65u + 32u + wr], tile[(c0 + 3u) * 65u + 32u + wr]}};
        u32x4 w11 = {{tile[(c1 + 0u) * 65u + 32u + wr], tile[(c1 + 1u) * 65u + 32u + wr],
                      tile[(c1 + 2u) * 65u + 32u + wr], tile[(c1 + 3u) * 65u + 32u + wr]}};
        w12_23_ptr_t q0 = db + (u64)(i1_base + wr) * d_nb1 + (u64)(i0_base + c0) * 4u;
        w12_23_ptr_t q1 = db + (u64)(i1_base + 32u + wr) * d_nb1 + (u64)(i0_base + c0) * 4u;
        {st_u4}(w00, (__attribute__((address_space(1))) u32x4 *)q0);
        {st_u4}(w01, (__attribute__((address_space(1))) u32x4 *)(q0 + 128u));
        {st_u4}(w10, (__attribute__((address_space(1))) u32x4 *)q1);
        {st_u4}(w11, (__attribute__((address_space(1))) u32x4 *)(q1 + 128u));
    }} else {{
        const u32 lx = tid & 31u;
        const u32 ly = tid >> 5;
        #pragma unroll
        for (u32 cb = 0u; cb < 2u; ++cb) {{
            const u32 i0_w = i0_base + cb * 32u + lx;
            if (i0_w < ne0) {{
                #pragma unroll
                for (u32 rb = 0u; rb < 2u; ++rb) {{
                    #pragma unroll
                    for (u32 p = 0u; p < 4u; ++p) {{
                        const u32 r1 = rb * 32u + ly + p * 8u;
                        const u32 i1_w = i1_base + r1;
                        if (i1_w < ne1) {{
                            *(__attribute__((address_space(1))) u32 *)(db + (u64)i1_w * d_nb1 + (u64)i0_w * 4u) =
                                tile[(cb * 32u + lx) * 65u + r1];
                        }}
                    }}
                }}
            }}
        }}
    }}
""", attrs=wg256_attr))

        out.append(_emit_w12_rt_kernel("k_transpose_u16", tr_params + ["u32 kfd_slc"], f"""
    __attribute__((address_space(3), aligned(16))) static u16 tile[64 * 66];
    const u32 tid = LID_X();
    const u32 ty = WG_X();
    const u32 gy = WG_Y();
    const u32 z  = WG_Z();
    if (ty >= ty_tiles || gy >= tx_tiles) return;
    u32 i2, i3;
    i3 = w12_23_divmod_u32_(z, ne2, m_ne2, sh_ne2, &i2);
    if (i3 >= ne3) return;
    const u32 tx = w12_23_mod_u32_(gy + ty, tx_tiles, m_tx, sh_tx);
    const u32 i0_base = tx * 64u;
    const u32 i1_base = ty * 64u;
    w12_23_cptr_t sb = src + (u64)i2 * s_nb2 + (u64)i3 * s_nb3;
    w12_23_ptr_t  db = dst + (u64)i2 * d_nb2 + (u64)i3 * d_nb3;
    const u32 g8  = tid & 7u;
    const u32 r32 = tid >> 3;
    const bool full_tile = (i0_base + 64u <= ne0) && (i1_base + 64u <= ne1);

    if (full_tile && ((((u64)sb) | s_nb0) & 7u) == 0u) {{
        const u32 sr = (r32 + tx * 3u + ty * 5u) & 31u;
        w12_23_cptr_t p0 = sb + (u64)(i0_base + sr) * s_nb0 + (u64)(i1_base + g8 * 4u) * 2u;
        w12_23_cptr_t p1 = sb + (u64)(i0_base + 32u + sr) * s_nb0 + (u64)(i1_base + g8 * 4u) * 2u;
        u32x2 v00 = {ld_u2}((const __attribute__((address_space(1))) u32x2 *)p0);
        u32x2 v01 = {ld_u2}((const __attribute__((address_space(1))) u32x2 *)(p0 + 64u));
        u32x2 v10 = {ld_u2}((const __attribute__((address_space(1))) u32x2 *)p1);
        u32x2 v11 = {ld_u2}((const __attribute__((address_space(1))) u32x2 *)(p1 + 64u));
        __attribute__((address_space(3))) u32 * t32 = (__attribute__((address_space(3))) u32 *)tile;
        const u32 o0 = sr * 33u + g8 * 2u;
        const u32 o1 = (32u + sr) * 33u + g8 * 2u;
        t32[o0 + 0u]  = v00[0]; t32[o0 + 1u]  = v00[1];
        t32[o0 + 16u] = v01[0]; t32[o0 + 17u] = v01[1];
        t32[o1 + 0u]  = v10[0]; t32[o1 + 1u]  = v10[1];
        t32[o1 + 16u] = v11[0]; t32[o1 + 17u] = v11[1];
    }} else {{
        const u32 lx = tid & 31u;
        const u32 ly = tid >> 5;
        #pragma unroll
        for (u32 cb = 0u; cb < 2u; ++cb) {{
            const u32 i1_r = i1_base + cb * 32u + lx;
            if (i1_r < ne1) {{
                #pragma unroll
                for (u32 rb = 0u; rb < 2u; ++rb) {{
                    #pragma unroll
                    for (u32 p = 0u; p < 4u; ++p) {{
                        const u32 r0 = rb * 32u + ly + p * 8u;
                        const u32 i0_r = i0_base + r0;
                        if (i0_r < ne0) {{
                            tile[r0 * 66u + cb * 32u + lx] =
                                *(const __attribute__((address_space(1))) u16 *)(sb + (u64)i0_r * s_nb0 + (u64)i1_r * 2u);
                        }}
                    }}
                }}
            }}
        }}
    }}
    BARRIER();
    if (full_tile && ((((u64)db) | d_nb1) & 7u) == 0u) {{
        const u32 r32_sw = ((r32 & 1u) << 1) | ((r32 & 2u) >> 1) | (r32 & ~3u);
        const u32 wr = (r32_sw + ((ty * 2u + tx * 4u) & 30u)) & 31u;
        const u32 c0 = g8 * 4u;
        const u32 c1 = 32u + g8 * 4u;
        u32x2 w00 = {{
            (u32)tile[(c0 + 0u) * 66u + wr] | ((u32)tile[(c0 + 1u) * 66u + wr] << 16),
            (u32)tile[(c0 + 2u) * 66u + wr] | ((u32)tile[(c0 + 3u) * 66u + wr] << 16)}};
        u32x2 w01 = {{
            (u32)tile[(c1 + 0u) * 66u + wr] | ((u32)tile[(c1 + 1u) * 66u + wr] << 16),
            (u32)tile[(c1 + 2u) * 66u + wr] | ((u32)tile[(c1 + 3u) * 66u + wr] << 16)}};
        u32x2 w10 = {{
            (u32)tile[(c0 + 0u) * 66u + 32u + wr] | ((u32)tile[(c0 + 1u) * 66u + 32u + wr] << 16),
            (u32)tile[(c0 + 2u) * 66u + 32u + wr] | ((u32)tile[(c0 + 3u) * 66u + 32u + wr] << 16)}};
        u32x2 w11 = {{
            (u32)tile[(c1 + 0u) * 66u + 32u + wr] | ((u32)tile[(c1 + 1u) * 66u + 32u + wr] << 16),
            (u32)tile[(c1 + 2u) * 66u + 32u + wr] | ((u32)tile[(c1 + 3u) * 66u + 32u + wr] << 16)}};
        w12_23_ptr_t q0 = db + (u64)(i1_base + wr) * d_nb1 + (u64)(i0_base + c0) * 2u;
        w12_23_ptr_t q1 = db + (u64)(i1_base + 32u + wr) * d_nb1 + (u64)(i0_base + c0) * 2u;
        {st_u2}(w00, (__attribute__((address_space(1))) u32x2 *)q0);
        {st_u2}(w01, (__attribute__((address_space(1))) u32x2 *)(q0 + 64u));
        {st_u2}(w10, (__attribute__((address_space(1))) u32x2 *)q1);
        {st_u2}(w11, (__attribute__((address_space(1))) u32x2 *)(q1 + 64u));
    }} else {{
        const u32 lx = tid & 31u;
        const u32 ly = tid >> 5;
        #pragma unroll
        for (u32 cb = 0u; cb < 2u; ++cb) {{
            const u32 i0_w = i0_base + cb * 32u + lx;
            if (i0_w < ne0) {{
                #pragma unroll
                for (u32 rb = 0u; rb < 2u; ++rb) {{
                    #pragma unroll
                    for (u32 p = 0u; p < 4u; ++p) {{
                        const u32 r1 = rb * 32u + ly + p * 8u;
                        const u32 i1_w = i1_base + r1;
                        if (i1_w < ne1) {{
                            *(__attribute__((address_space(1))) u16 *)(db + (u64)i1_w * d_nb1 + (u64)i0_w * 2u) =
                                tile[(cb * 32u + lx) * 66u + r1];
                        }}
                    }}
                }}
            }}
        }}
    }}
""", attrs=wg256_attr))

    # ------------------------------------------------------------------
    # 2. Fast Vectorized & Zero-64bit-Div REPEAT Kernels
    # ------------------------------------------------------------------
    rep_2d_params = [
        "w12_23_cptr_t a", "w12_23_ptr_t dst",
        "u32 ne0", "u32 ne1", "u32 ne2", "u32 ne3",
        "u32 a_ne0", "u32 a_ne1", "u32 a_ne2", "u32 a_ne3",
        "u64 a_nb1", "u64 a_nb2", "u64 a_nb3",
        "u64 d_nb1", "u64 d_nb2", "u64 d_nb3",
        "u32 m_ne1", "u32 sh_ne1", "u32 m_ne2", "u32 sh_ne2",
        "u32 m_a0",  "u32 sh_a0",  "u32 m_a1",  "u32 sh_a1",
        "u32 m_a2",  "u32 sh_a2",  "u32 m_a3",  "u32 sh_a3"]

    rep_1d_params = [
        "w12_23_cptr_t a", "w12_23_ptr_t dst",
        "u32 ne0", "u32 ne1", "u32 ne2", "u32 ne3",
        "u32 a_ne0", "u32 a_ne1", "u32 a_ne2", "u32 a_ne3",
        "u64 a_nb1", "u64 a_nb2", "u64 a_nb3",
        "u64 d_nb1", "u64 d_nb2", "u64 d_nb3",
        "u32 m_nv",  "u32 sh_nv",
        "u32 m_ne1", "u32 sh_ne1", "u32 m_ne2", "u32 sh_ne2",
        "u32 m_a0",  "u32 sh_a0",  "u32 m_a1",  "u32 sh_a1",
        "u32 m_a2",  "u32 sh_a2",  "u32 m_a3",  "u32 sh_a3",
        "u32 total_v", "u32 d_flat"]

    for nt_sfx, is_nt in (("", True),):
        st_u4 = "w12_23_st_u32x4_rt_"
        for vname, shift_v, splat_code, splat_1d in (
            ("u32_v4", 2,
             "u32 sv_ = *(const __attribute__((address_space(1))) u32 *)sp; u32x4 sv = {sv_, sv_, sv_, sv_};",
             "u32 sv_ = *(const __attribute__((address_space(1))) u32 *)sp; val = (u32x4){sv_, sv_, sv_, sv_};"),
            ("u16_v8", 3,
             "u16 sh_ = *(const __attribute__((address_space(1))) u16 *)sp; u32 sw_ = (u32)sh_ | ((u32)sh_ << 16); u32x4 sv = {sw_, sw_, sw_, sw_};",
             "u16 sh_ = *(const __attribute__((address_space(1))) u16 *)sp; u32 sw_ = (u32)sh_ | ((u32)sh_ << 16); val = (u32x4){sw_, sw_, sw_, sw_};"),
        ):
            out.append(_emit_w12_rt_kernel(f"k_repeat_contig0_{vname}", rep_2d_params + ["u32 kfd_slc"], f"""
    const u32 row = WG_Y();
    u32 i1, i2, i3;
    u32 rt = w12_23_divmod_u32_(row, ne1, m_ne1, sh_ne1, &i1);
    i3 = w12_23_divmod_u32_(rt, ne2, m_ne2, sh_ne2, &i2);
    if (i3 >= ne3) return;
    const u32 j1 = (a_ne1 == 1u) ? 0u : ((a_ne1 == ne1) ? i1 : w12_23_mod_u32_(i1, a_ne1, m_a1, sh_a1));
    const u32 j2 = (a_ne2 == 1u) ? 0u : ((a_ne2 == ne2) ? i2 : w12_23_mod_u32_(i2, a_ne2, m_a2, sh_a2));
    const u32 j3 = (a_ne3 == 1u) ? 0u : ((a_ne3 == ne3) ? i3 : w12_23_mod_u32_(i3, a_ne3, m_a3, sh_a3));
    w12_23_cptr_t sp = a + (u64)j1 * a_nb1 + (u64)j2 * a_nb2 + (u64)j3 * a_nb3;
    __attribute__((address_space(1))) u32x4 * dp4 =
        (__attribute__((address_space(1))) u32x4 *)(dst + (u64)i1 * d_nb1 + (u64)i2 * d_nb2 + (u64)i3 * d_nb3);
    const u32 nv = ne0 >> {shift_v};
    const u32 wg_base = WG_X() * 1024u;
    const u32 tid = LID_X();
    if (a_ne0 == 1u) {{
        {splat_code}
        if (wg_base + 1024u <= nv) {{
            const u32 c0 = wg_base + tid;
            {st_u4}(sv, dp4 + c0 +   0u);
            {st_u4}(sv, dp4 + c0 + 256u);
            {st_u4}(sv, dp4 + c0 + 512u);
            {st_u4}(sv, dp4 + c0 + 768u);
        }} else {{
            #pragma unroll
            for (u32 k = 0u; k < 4u; ++k) {{
                const u32 c = wg_base + k * 256u + tid;
                if (c < nv) {st_u4}(sv, dp4 + c);
            }}
        }}
        return;
    }}
    const __attribute__((address_space(1))) u32x4 * sp4 = (const __attribute__((address_space(1))) u32x4 *)sp;
    if (a_ne0 == ne0) {{
        if (wg_base + 1024u <= nv) {{
            const u32 c0 = wg_base + tid;
            u32x4 v0 = sp4[c0 +   0u];
            u32x4 v1 = sp4[c0 + 256u];
            u32x4 v2 = sp4[c0 + 512u];
            u32x4 v3 = sp4[c0 + 768u];
            {st_u4}(v0, dp4 + c0 +   0u);
            {st_u4}(v1, dp4 + c0 + 256u);
            {st_u4}(v2, dp4 + c0 + 512u);
            {st_u4}(v3, dp4 + c0 + 768u);
        }} else {{
            #pragma unroll
            for (u32 k = 0u; k < 4u; ++k) {{
                const u32 c = wg_base + k * 256u + tid;
                if (c < nv) {st_u4}(sp4[c], dp4 + c);
            }}
        }}
        return;
    }}
    const u32 av = a_ne0 >> {shift_v};
    if (wg_base + 1024u <= nv) {{
        const u32 c0 = wg_base + tid;
        u32x4 v0 = sp4[w12_23_mod_u32_(c0 +   0u, av, m_a0, sh_a0)];
        u32x4 v1 = sp4[w12_23_mod_u32_(c0 + 256u, av, m_a0, sh_a0)];
        u32x4 v2 = sp4[w12_23_mod_u32_(c0 + 512u, av, m_a0, sh_a0)];
        u32x4 v3 = sp4[w12_23_mod_u32_(c0 + 768u, av, m_a0, sh_a0)];
        {st_u4}(v0, dp4 + c0 +   0u);
        {st_u4}(v1, dp4 + c0 + 256u);
        {st_u4}(v2, dp4 + c0 + 512u);
        {st_u4}(v3, dp4 + c0 + 768u);
    }} else {{
        #pragma unroll
        for (u32 k = 0u; k < 4u; ++k) {{
            const u32 c = wg_base + k * 256u + tid;
            if (c < nv) {{
                {st_u4}(sp4[w12_23_mod_u32_(c, av, m_a0, sh_a0)], dp4 + c);
            }}
        }}
    }}
""", attrs=wg256_attr))

            out.append(_emit_w12_rt_kernel(f"k_repeat_contig0_{vname}_1d", rep_1d_params + ["u32 kfd_slc"], f"""
    const u32 nv = ne0 >> {shift_v};
    const u32 av = a_ne0 >> {shift_v};
    const u32 wg_base = WG_X() * 1024u;
    const u32 tid = LID_X();
    const bool a0_one = (a_ne0 == 1u);
    const bool a0_eq  = (a_ne0 == ne0);
    #pragma unroll
    for (u32 k = 0u; k < 4u; ++k) {{
        const u32 gid = wg_base + k * 256u + tid;
        if (gid >= total_v) return;
        u32 c0, i1, i2, i3;
        u32 row = w12_23_divmod_u32_(gid, nv, m_nv, sh_nv, &c0);
        u32 rt  = w12_23_divmod_u32_(row, ne1, m_ne1, sh_ne1, &i1);
        i3      = w12_23_divmod_u32_(rt, ne2, m_ne2, sh_ne2, &i2);
        const u32 j1 = (a_ne1 == 1u) ? 0u : ((a_ne1 == ne1) ? i1 : w12_23_mod_u32_(i1, a_ne1, m_a1, sh_a1));
        const u32 j2 = (a_ne2 == 1u) ? 0u : ((a_ne2 == ne2) ? i2 : w12_23_mod_u32_(i2, a_ne2, m_a2, sh_a2));
        const u32 j3 = (a_ne3 == 1u) ? 0u : ((a_ne3 == ne3) ? i3 : w12_23_mod_u32_(i3, a_ne3, m_a3, sh_a3));
        w12_23_cptr_t sp = a + (u64)j1 * a_nb1 + (u64)j2 * a_nb2 + (u64)j3 * a_nb3;
        u32x4 val;
        if (a0_one) {{
            {splat_1d}
        }} else {{
            const u32 s0 = a0_eq ? c0 : w12_23_mod_u32_(c0, av, m_a0, sh_a0);
            val = ((const __attribute__((address_space(1))) u32x4 *)sp)[s0];
        }}
        __attribute__((address_space(1))) u32x4 * dp = d_flat
            ? (((__attribute__((address_space(1))) u32x4 *)dst) + gid)
            : (((__attribute__((address_space(1))) u32x4 *)(dst + (u64)i1 * d_nb1 + (u64)i2 * d_nb2 + (u64)i3 * d_nb3)) + c0);
        {st_u4}(val, dp);
    }}
""", attrs=wg256_attr))

    rep_fast_params = [
        "w12_23_cptr_t a", "w12_23_ptr_t dst",
        "u32 ne0", "u32 ne1", "u32 ne2", "u32 ne3",
        "u32 a_ne0", "u32 a_ne1", "u32 a_ne2", "u32 a_ne3",
        "u64 a_nb0", "u64 a_nb1", "u64 a_nb2", "u64 a_nb3",
        "u64 d_nb0", "u64 d_nb1", "u64 d_nb2", "u64 d_nb3",
        "u32 m_ne0", "u32 sh_ne0", "u32 m_ne1", "u32 sh_ne1", "u32 m_ne2", "u32 sh_ne2",
        "u32 m_a0",  "u32 sh_a0",  "u32 m_a1",  "u32 sh_a1",
        "u32 m_a2",  "u32 sh_a2",  "u32 m_a3",  "u32 sh_a3",
        "u32 total"]

    for ctype in ("u32", "u16"):
        out.append(emit_kernel(f"k_repeat_fast_{ctype}", rep_fast_params, f"""
    const u32 wg_base = WG_X() * 1024u;
    const u32 tid = LID_X();
    #pragma unroll
    for (u32 k = 0u; k < 4u; ++k) {{
        const u32 gid = wg_base + k * 256u + tid;
        if (gid >= total) return;
        u32 i0, i1, i2, i3;
        u32 t1 = w12_23_divmod_u32_(gid, ne0, m_ne0, sh_ne0, &i0);
        u32 t2 = w12_23_divmod_u32_(t1,  ne1, m_ne1, sh_ne1, &i1);
        i3     = w12_23_divmod_u32_(t2,  ne2, m_ne2, sh_ne2, &i2);
        const u32 j0 = (a_ne0 == 1u) ? 0u : ((a_ne0 == ne0) ? i0 : w12_23_mod_u32_(i0, a_ne0, m_a0, sh_a0));
        const u32 j1 = (a_ne1 == 1u) ? 0u : ((a_ne1 == ne1) ? i1 : w12_23_mod_u32_(i1, a_ne1, m_a1, sh_a1));
        const u32 j2 = (a_ne2 == 1u) ? 0u : ((a_ne2 == ne2) ? i2 : w12_23_mod_u32_(i2, a_ne2, m_a2, sh_a2));
        const u32 j3 = (a_ne3 == 1u) ? 0u : ((a_ne3 == ne3) ? i3 : w12_23_mod_u32_(i3, a_ne3, m_a3, sh_a3));
        const u64 soff = (u64)j0 * a_nb0 + (u64)j1 * a_nb1 + (u64)j2 * a_nb2 + (u64)j3 * a_nb3;
        const u64 doff = (u64)i0 * d_nb0 + (u64)i1 * d_nb1 + (u64)i2 * d_nb2 + (u64)i3 * d_nb3;
        *(__attribute__((address_space(1))) {ctype} *)(dst + doff) =
            *(const __attribute__((address_space(1))) {ctype} *)(a + soff);
    }}
""", attrs=wg256_attr))

    # ------------------------------------------------------------------
    # 3. Multi-Row Overlapped RMSNorm+Mul+Gate (GDN output norm+gate)
    # ------------------------------------------------------------------
    rng_params = [
        "w12_23_cptr_t src", "w12_23_cptr_t w", "w12_23_cptr_t z", "w12_23_ptr_t dst",
        "u32 ne0", "u32 ne1", "u32 ne2", "u32 ne3",
        "u64 nb1", "u64 nb2", "u64 nb3",
        "u64 w_nb1", "u64 w_nb2", "u64 w_nb3",
        "u64 z_nb1", "u64 z_nb2", "u64 z_nb3",
        "u64 d_nb1", "u64 d_nb2", "u64 d_nb3",
        "float eps", "float inv_ne0", "u32 umode",
        "u32 m_ne1", "u32 sh_ne1", "u32 m_ne2", "u32 sh_ne2"]

    for nt_sfx, is_nt in (("", True),):
        ld_f4 = "w12_23_ld_f32x4_rt_"
        st_f4 = "w12_23_st_f32x4_rt_"

        out.append(_emit_w12_rt_kernel("k_rms_norm_mul_gate_f32_v4_r4", rng_params + ["u32 kfd_slc"], f"""
    const u32 tid  = LID_X();
    const u32 lane = tid & 31u;
    const u32 wid  = tid >> 5;
    const u32 r0   = (WG_X() * 8u + wid) * 4u;
    const u32 rows = ne1 * ne2 * ne3;
    if (r0 >= rows) return;
    const u32 n4 = ne0 >> 2;
    const bool active = (lane < n4);
    const bool w_bcast = (w_nb1 == 0u && w_nb2 == 0u && w_nb3 == 0u);
    const bool linear_rows =
        (ne2 == 1u || nb2 == (u64)ne1 * nb1) && (ne3 == 1u || nb3 == (u64)ne2 * (u64)ne1 * nb1) &&
        (ne2 == 1u || z_nb2 == (u64)ne1 * z_nb1) && (ne3 == 1u || z_nb3 == (u64)ne2 * (u64)ne1 * z_nb1) &&
        (ne2 == 1u || d_nb2 == (u64)ne1 * d_nb1) && (ne3 == 1u || d_nb3 == (u64)ne2 * (u64)ne1 * d_nb1);

    f32x4 wv_c = (w_bcast && active)
        ? ((const __attribute__((address_space(1))) f32x4 *)w)[lane]
        : (f32x4){{0,0,0,0}};

    #define W12_RNG_PTRS_(ROW_, SP_, WP_, ZP_, DP_) do {{ \\
        if (linear_rows && w_bcast) {{ \\
            SP_ = (const __attribute__((address_space(1))) f32x4 *)(src + (u64)(ROW_) * nb1); \\
            WP_ = (const __attribute__((address_space(1))) f32x4 *)w; \\
            ZP_ = (const __attribute__((address_space(1))) f32x4 *)(z   + (u64)(ROW_) * z_nb1); \\
            DP_ = (__attribute__((address_space(1))) f32x4 *)(dst + (u64)(ROW_) * d_nb1); \\
        }} else {{ \\
            u32 i1_, i2_, i3_, t_; \\
            t_  = w12_23_divmod_u32_((ROW_), ne1, m_ne1, sh_ne1, &i1_); \\
            i3_ = w12_23_divmod_u32_(t_,     ne2, m_ne2, sh_ne2, &i2_); \\
            SP_ = (const __attribute__((address_space(1))) f32x4 *)(src + (u64)i1_*nb1   + (u64)i2_*nb2   + (u64)i3_*nb3); \\
            WP_ = (const __attribute__((address_space(1))) f32x4 *)(w   + (u64)i1_*w_nb1 + (u64)i2_*w_nb2 + (u64)i3_*w_nb3); \\
            ZP_ = (const __attribute__((address_space(1))) f32x4 *)(z   + (u64)i1_*z_nb1 + (u64)i2_*z_nb2 + (u64)i3_*z_nb3); \\
            DP_ = (__attribute__((address_space(1))) f32x4 *)(dst + (u64)i1_*d_nb1 + (u64)i2_*d_nb2 + (u64)i3_*d_nb3); \\
        }} \\
    }} while (0)

    #define W12_RNG_EMIT_(V_, WV_, ZV_, DP_) do {{ \\
        float sum_ = (V_)[0]*(V_)[0] + (V_)[1]*(V_)[1] + (V_)[2]*(V_)[2] + (V_)[3]*(V_)[3]; \\
        float sc_  = fast_rsqrtf_(warp_sum_dpp_(sum_) * inv_ne0 + eps); \\
        if (active) {{ \\
            f32x4 g_; \\
            if (umode == 0u) {{ \\
                g_ = (f32x4){{ \\
                    fast_rcpf_(1.0f + fast_expf_(-(ZV_)[0])), fast_rcpf_(1.0f + fast_expf_(-(ZV_)[1])), \\
                    fast_rcpf_(1.0f + fast_expf_(-(ZV_)[2])), fast_rcpf_(1.0f + fast_expf_(-(ZV_)[3]))}}; \\
            }} else {{ \\
                g_ = (f32x4){{ \\
                    (ZV_)[0] * fast_rcpf_(1.0f + fast_expf_(-(ZV_)[0])), (ZV_)[1] * fast_rcpf_(1.0f + fast_expf_(-(ZV_)[1])), \\
                    (ZV_)[2] * fast_rcpf_(1.0f + fast_expf_(-(ZV_)[2])), (ZV_)[3] * fast_rcpf_(1.0f + fast_expf_(-(ZV_)[3]))}}; \\
            }} \\
            f32x4 out_ = (f32x4){{ \\
                (V_)[0] * sc_ * (WV_)[0] * g_[0], (V_)[1] * sc_ * (WV_)[1] * g_[1], \\
                (V_)[2] * sc_ * (WV_)[2] * g_[2], (V_)[3] * sc_ * (WV_)[3] * g_[3]}}; \\
            {st_f4}(out_, (DP_) + lane); \\
        }} \\
    }} while (0)

    if (r0 + 3u < rows) {{
        const __attribute__((address_space(1))) f32x4 *sp0, *wp0, *zp0; __attribute__((address_space(1))) f32x4 *dp0;
        const __attribute__((address_space(1))) f32x4 *sp1, *wp1, *zp1; __attribute__((address_space(1))) f32x4 *dp1;
        const __attribute__((address_space(1))) f32x4 *sp2, *wp2, *zp2; __attribute__((address_space(1))) f32x4 *dp2;
        const __attribute__((address_space(1))) f32x4 *sp3, *wp3, *zp3; __attribute__((address_space(1))) f32x4 *dp3;
        W12_RNG_PTRS_(r0 + 0u, sp0, wp0, zp0, dp0);
        if (linear_rows && w_bcast) {{
            sp1 = (const __attribute__((address_space(1))) f32x4 *)((w12_23_cptr_t)sp0 + nb1);
            sp2 = (const __attribute__((address_space(1))) f32x4 *)((w12_23_cptr_t)sp0 + nb1 * 2u);
            sp3 = (const __attribute__((address_space(1))) f32x4 *)((w12_23_cptr_t)sp0 + nb1 * 3u);
            zp1 = (const __attribute__((address_space(1))) f32x4 *)((w12_23_cptr_t)zp0 + z_nb1);
            zp2 = (const __attribute__((address_space(1))) f32x4 *)((w12_23_cptr_t)zp0 + z_nb1 * 2u);
            zp3 = (const __attribute__((address_space(1))) f32x4 *)((w12_23_cptr_t)zp0 + z_nb1 * 3u);
            dp1 = (__attribute__((address_space(1))) f32x4 *)((w12_23_ptr_t)dp0 + d_nb1);
            dp2 = (__attribute__((address_space(1))) f32x4 *)((w12_23_ptr_t)dp0 + d_nb1 * 2u);
            dp3 = (__attribute__((address_space(1))) f32x4 *)((w12_23_ptr_t)dp0 + d_nb1 * 3u);
            wp1 = wp0; wp2 = wp0; wp3 = wp0;
        }} else {{
            W12_RNG_PTRS_(r0 + 1u, sp1, wp1, zp1, dp1);
            W12_RNG_PTRS_(r0 + 2u, sp2, wp2, zp2, dp2);
            W12_RNG_PTRS_(r0 + 3u, sp3, wp3, zp3, dp3);
        }}
        f32x4 v0 = active ? {ld_f4}(sp0 + lane) : (f32x4){{0,0,0,0}};
        f32x4 z0 = active ? {ld_f4}(zp0 + lane) : (f32x4){{0,0,0,0}};
        f32x4 w0 = w_bcast ? wv_c : (active ? wp0[lane] : (f32x4){{0,0,0,0}});
        f32x4 v1 = active ? {ld_f4}(sp1 + lane) : (f32x4){{0,0,0,0}};
        f32x4 z1 = active ? {ld_f4}(zp1 + lane) : (f32x4){{0,0,0,0}};
        f32x4 w1 = w_bcast ? wv_c : (active ? wp1[lane] : (f32x4){{0,0,0,0}});
        W12_RNG_EMIT_(v0, w0, z0, dp0);
        f32x4 v2 = active ? {ld_f4}(sp2 + lane) : (f32x4){{0,0,0,0}};
        f32x4 z2 = active ? {ld_f4}(zp2 + lane) : (f32x4){{0,0,0,0}};
        f32x4 w2 = w_bcast ? wv_c : (active ? wp2[lane] : (f32x4){{0,0,0,0}});
        W12_RNG_EMIT_(v1, w1, z1, dp1);
        f32x4 v3 = active ? {ld_f4}(sp3 + lane) : (f32x4){{0,0,0,0}};
        f32x4 z3 = active ? {ld_f4}(zp3 + lane) : (f32x4){{0,0,0,0}};
        f32x4 w3 = w_bcast ? wv_c : (active ? wp3[lane] : (f32x4){{0,0,0,0}});
        W12_RNG_EMIT_(v2, w2, z2, dp2);
        W12_RNG_EMIT_(v3, w3, z3, dp3);
    }} else {{
        for (u32 rr = r0; rr < rows; ++rr) {{
            const __attribute__((address_space(1))) f32x4 *sp, *wp, *zp;
            __attribute__((address_space(1))) f32x4 *dp;
            W12_RNG_PTRS_(rr, sp, wp, zp, dp);
            f32x4 v  = active ? {ld_f4}(sp + lane) : (f32x4){{0,0,0,0}};
            f32x4 zv = active ? {ld_f4}(zp + lane) : (f32x4){{0,0,0,0}};
            f32x4 wv = w_bcast ? wv_c : (active ? wp[lane] : (f32x4){{0,0,0,0}});
            W12_RNG_EMIT_(v, wv, zv, dp);
        }}
    }}
    #undef W12_RNG_PTRS_
    #undef W12_RNG_EMIT_
""", attrs=wg256_attr))

        out.append(_emit_w12_rt_kernel("k_rms_norm_mul_gate_f32_v4_32", rng_params + ["u32 kfd_slc"], f"""
    const u32 tid  = LID_X();
    const u32 lane = tid & 31u;
    const u32 row  = WG_X() * 8u + (tid >> 5);
    const u32 rows = ne1 * ne2 * ne3;
    if (row >= rows) return;
    u32 i1, i2, i3;
    u32 tmp = w12_23_divmod_u32_(row, ne1, m_ne1, sh_ne1, &i1);
    i3      = w12_23_divmod_u32_(tmp, ne2, m_ne2, sh_ne2, &i2);
    const __attribute__((address_space(1))) f32x4 * sp = (const __attribute__((address_space(1))) f32x4 *)(src + (u64)i1*nb1   + (u64)i2*nb2   + (u64)i3*nb3);
    const __attribute__((address_space(1))) f32x4 * wp = (const __attribute__((address_space(1))) f32x4 *)(w   + (u64)i1*w_nb1 + (u64)i2*w_nb2 + (u64)i3*w_nb3);
    const __attribute__((address_space(1))) f32x4 * zp = (const __attribute__((address_space(1))) f32x4 *)(z   + (u64)i1*z_nb1 + (u64)i2*z_nb2 + (u64)i3*z_nb3);
    __attribute__((address_space(1))) f32x4 * dp       = (__attribute__((address_space(1))) f32x4 *)(dst + (u64)i1*d_nb1 + (u64)i2*d_nb2 + (u64)i3*d_nb3);
    const u32 n4 = ne0 >> 2;
    #define W12_APPLY_G_(Z_) (umode == 0u ? fast_rcpf_(1.0f + fast_expf_(-(Z_))) : ((Z_) * fast_rcpf_(1.0f + fast_expf_(-(Z_)))))
    if (n4 <= 32u) {{
        f32x4 v  = (lane < n4) ? {ld_f4}(sp + lane) : (f32x4){{0,0,0,0}};
        f32x4 wv = (lane < n4) ? wp[lane] : (f32x4){{0,0,0,0}};
        f32x4 zv = (lane < n4) ? {ld_f4}(zp + lane) : (f32x4){{0,0,0,0}};
        float sum = v[0]*v[0] + v[1]*v[1] + v[2]*v[2] + v[3]*v[3];
        float sc  = fast_rsqrtf_(warp_sum_dpp_(sum) * inv_ne0 + eps);
        if (lane < n4) {{
            f32x4 out_ = {{v[0]*sc*wv[0]*W12_APPLY_G_(zv[0]), v[1]*sc*wv[1]*W12_APPLY_G_(zv[1]),
                           v[2]*sc*wv[2]*W12_APPLY_G_(zv[2]), v[3]*sc*wv[3]*W12_APPLY_G_(zv[3])}};
            {st_f4}(out_, dp + lane);
        }}
        return;
    }}
    if (n4 <= 64u) {{
        f32x4 v0 = {ld_f4}(sp + lane), w0 = wp[lane], z0 = {ld_f4}(zp + lane);
        f32x4 v1 = (lane + 32u < n4) ? {ld_f4}(sp + lane + 32u) : (f32x4){{0,0,0,0}};
        f32x4 w1 = (lane + 32u < n4) ? wp[lane + 32u] : (f32x4){{0,0,0,0}};
        f32x4 z1 = (lane + 32u < n4) ? {ld_f4}(zp + lane + 32u) : (f32x4){{0,0,0,0}};
        float sum = v0[0]*v0[0]+v0[1]*v0[1]+v0[2]*v0[2]+v0[3]*v0[3]
                  + v1[0]*v1[0]+v1[1]*v1[1]+v1[2]*v1[2]+v1[3]*v1[3];
        float sc  = fast_rsqrtf_(warp_sum_dpp_(sum) * inv_ne0 + eps);
        f32x4 o0  = {{v0[0]*sc*w0[0]*W12_APPLY_G_(z0[0]), v0[1]*sc*w0[1]*W12_APPLY_G_(z0[1]),
                      v0[2]*sc*w0[2]*W12_APPLY_G_(z0[2]), v0[3]*sc*w0[3]*W12_APPLY_G_(z0[3])}};
        {st_f4}(o0, dp + lane);
        if (lane + 32u < n4) {{
            f32x4 o1 = {{v1[0]*sc*w1[0]*W12_APPLY_G_(z1[0]), v1[1]*sc*w1[1]*W12_APPLY_G_(z1[1]),
                         v1[2]*sc*w1[2]*W12_APPLY_G_(z1[2]), v1[3]*sc*w1[3]*W12_APPLY_G_(z1[3])}};
            {st_f4}(o1, dp + lane + 32u);
        }}
        return;
    }}
    float sum = 0.0f;
    for (u32 i = lane; i < n4; i += 32u) {{
        f32x4 v = sp[i];
        sum += v[0]*v[0] + v[1]*v[1] + v[2]*v[2] + v[3]*v[3];
    }}
    float sc = fast_rsqrtf_(warp_sum_dpp_(sum) * inv_ne0 + eps);
    for (u32 i = lane; i < n4; i += 32u) {{
        f32x4 v = {ld_f4}(sp + i), wv = wp[i], zv = {ld_f4}(zp + i);
        f32x4 o = {{v[0]*sc*wv[0]*W12_APPLY_G_(zv[0]), v[1]*sc*wv[1]*W12_APPLY_G_(zv[1]),
                    v[2]*sc*wv[2]*W12_APPLY_G_(zv[2]), v[3]*sc*wv[3]*W12_APPLY_G_(zv[3])}};
        {st_f4}(o, dp + i);
    }}
    #undef W12_APPLY_G_
""", attrs=wg256_attr))

    # ------------------------------------------------------------------
    # 4. Multi-Row 4x-MLP RMSNorm+Scale (GDN Q/K norm)
    # ------------------------------------------------------------------
    rns_params = [
        "w12_23_cptr_t src", "w12_23_ptr_t dst",
        "u32 ne0", "u32 ne1", "u32 ne2", "u32 ne3",
        "u64 nb1", "u64 nb2", "u64 nb3",
        "u64 d_nb1", "u64 d_nb2", "u64 d_nb3",
        "float eps", "float inv_ne0", "float sc", "float bias",
        "u32 m_ne1", "u32 sh_ne1", "u32 m_ne2", "u32 sh_ne2"]

    for nt_sfx, is_nt in (("", True),):
        ld_f4 = "w12_23_ld_f32x4_rt_"
        st_f4 = "w12_23_st_f32x4_rt_"

        out.append(_emit_w12_rt_kernel("k_rms_norm_scale_f32_v4_r4", rns_params + ["u32 kfd_slc"], f"""
    const u32 tid  = LID_X();
    const u32 lane = tid & 31u;
    const u32 wid  = tid >> 5;
    const u32 r0   = (WG_X() * 8u + wid) * 4u;
    const u32 rows = ne1 * ne2 * ne3;
    if (r0 >= rows) return;
    const u32 n4 = ne0 >> 2;
    const bool active = (lane < n4);

    #define W12_RNS_PTRS_(ROW_, SP_, DP_) do {{ \\
        u32 i1_, i2_, i3_, t_; \\
        t_  = w12_23_divmod_u32_((ROW_), ne1, m_ne1, sh_ne1, &i1_); \\
        i3_ = w12_23_divmod_u32_(t_,     ne2, m_ne2, sh_ne2, &i2_); \\
        SP_ = (const __attribute__((address_space(1))) f32x4 *)(src + (u64)i1_*nb1   + (u64)i2_*nb2   + (u64)i3_*nb3); \\
        DP_ = (__attribute__((address_space(1))) f32x4 *)(dst + (u64)i1_*d_nb1 + (u64)i2_*d_nb2 + (u64)i3_*d_nb3); \\
    }} while (0)

    if (r0 + 3u < rows) {{
        u32 i1, i2, i3;
        u32 tmp = w12_23_divmod_u32_(r0, ne1, m_ne1, sh_ne1, &i1);
        i3      = w12_23_divmod_u32_(tmp, ne2, m_ne2, sh_ne2, &i2);
        const __attribute__((address_space(1))) f32x4 *sp0, *sp1, *sp2, *sp3;
        __attribute__((address_space(1))) f32x4 *dp0, *dp1, *dp2, *dp3;
        sp0 = (const __attribute__((address_space(1))) f32x4 *)(src + (u64)i1*nb1   + (u64)i2*nb2   + (u64)i3*nb3);
        dp0 = (__attribute__((address_space(1))) f32x4 *)(dst + (u64)i1*d_nb1 + (u64)i2*d_nb2 + (u64)i3*d_nb3);
        if (i1 + 3u < ne1) {{
            sp1 = (const __attribute__((address_space(1))) f32x4 *)((w12_23_cptr_t)sp0 + nb1);
            sp2 = (const __attribute__((address_space(1))) f32x4 *)((w12_23_cptr_t)sp0 + nb1 * 2u);
            sp3 = (const __attribute__((address_space(1))) f32x4 *)((w12_23_cptr_t)sp0 + nb1 * 3u);
            dp1 = (__attribute__((address_space(1))) f32x4 *)((w12_23_ptr_t)dp0 + d_nb1);
            dp2 = (__attribute__((address_space(1))) f32x4 *)((w12_23_ptr_t)dp0 + d_nb1 * 2u);
            dp3 = (__attribute__((address_space(1))) f32x4 *)((w12_23_ptr_t)dp0 + d_nb1 * 3u);
        }} else {{
            W12_RNS_PTRS_(r0 + 1u, sp1, dp1);
            W12_RNS_PTRS_(r0 + 2u, sp2, dp2);
            W12_RNS_PTRS_(r0 + 3u, sp3, dp3);
        }}
        f32x4 v0 = active ? {ld_f4}(sp0 + lane) : (f32x4){{0,0,0,0}};
        f32x4 v1 = active ? {ld_f4}(sp1 + lane) : (f32x4){{0,0,0,0}};
        f32x4 v2 = active ? {ld_f4}(sp2 + lane) : (f32x4){{0,0,0,0}};
        f32x4 v3 = active ? {ld_f4}(sp3 + lane) : (f32x4){{0,0,0,0}};
        float s0 = sc * fast_rsqrtf_(warp_sum_dpp_(v0[0]*v0[0]+v0[1]*v0[1]+v0[2]*v0[2]+v0[3]*v0[3]) * inv_ne0 + eps);
        float s1 = sc * fast_rsqrtf_(warp_sum_dpp_(v1[0]*v1[0]+v1[1]*v1[1]+v1[2]*v1[2]+v1[3]*v1[3]) * inv_ne0 + eps);
        float s2 = sc * fast_rsqrtf_(warp_sum_dpp_(v2[0]*v2[0]+v2[1]*v2[1]+v2[2]*v2[2]+v2[3]*v2[3]) * inv_ne0 + eps);
        float s3 = sc * fast_rsqrtf_(warp_sum_dpp_(v3[0]*v3[0]+v3[1]*v3[1]+v3[2]*v3[2]+v3[3]*v3[3]) * inv_ne0 + eps);
        if (active) {{
            {st_f4}(v0 * s0 + bias, dp0 + lane);
            {st_f4}(v1 * s1 + bias, dp1 + lane);
            {st_f4}(v2 * s2 + bias, dp2 + lane);
            {st_f4}(v3 * s3 + bias, dp3 + lane);
        }}
    }} else {{
        for (u32 rr = r0; rr < rows; ++rr) {{
            const __attribute__((address_space(1))) f32x4 *sp;
            __attribute__((address_space(1))) f32x4 *dp;
            W12_RNS_PTRS_(rr, sp, dp);
            f32x4 v = active ? {ld_f4}(sp + lane) : (f32x4){{0,0,0,0}};
            float s = sc * fast_rsqrtf_(warp_sum_dpp_(v[0]*v[0]+v[1]*v[1]+v[2]*v[2]+v[3]*v[3]) * inv_ne0 + eps);
            if (active) {st_f4}(v * s + bias, dp + lane);
        }}
    }}
    #undef W12_RNS_PTRS_
""", attrs=wg256_attr))

        out.append(_emit_w12_rt_kernel("k_rms_norm_scale_f32_v4_32", rns_params + ["u32 kfd_slc"], f"""
    const u32 tid  = LID_X();
    const u32 lane = tid & 31u;
    const u32 row  = WG_X() * 8u + (tid >> 5);
    const u32 rows = ne1 * ne2 * ne3;
    if (row >= rows) return;
    u32 i1, i2, i3;
    u32 tmp = w12_23_divmod_u32_(row, ne1, m_ne1, sh_ne1, &i1);
    i3      = w12_23_divmod_u32_(tmp, ne2, m_ne2, sh_ne2, &i2);
    const __attribute__((address_space(1))) f32x4 * sp = (const __attribute__((address_space(1))) f32x4 *)(src + (u64)i1*nb1   + (u64)i2*nb2   + (u64)i3*nb3);
    __attribute__((address_space(1))) f32x4 * dp       = (__attribute__((address_space(1))) f32x4 *)(dst + (u64)i1*d_nb1 + (u64)i2*d_nb2 + (u64)i3*d_nb3);
    const u32 n4 = ne0 >> 2;
    if (n4 <= 32u) {{
        f32x4 v = (lane < n4) ? {ld_f4}(sp + lane) : (f32x4){{0,0,0,0}};
        float s = sc * fast_rsqrtf_(warp_sum_dpp_(v[0]*v[0]+v[1]*v[1]+v[2]*v[2]+v[3]*v[3]) * inv_ne0 + eps);
        if (lane < n4) {st_f4}(v * s + bias, dp + lane);
        return;
    }}
    if (n4 <= 64u) {{
        f32x4 v0 = {ld_f4}(sp + lane);
        f32x4 v1 = (lane + 32u < n4) ? {ld_f4}(sp + lane + 32u) : (f32x4){{0,0,0,0}};
        float sum = v0[0]*v0[0]+v0[1]*v0[1]+v0[2]*v0[2]+v0[3]*v0[3]
                  + v1[0]*v1[0]+v1[1]*v1[1]+v1[2]*v1[2]+v1[3]*v1[3];
        float s = sc * fast_rsqrtf_(warp_sum_dpp_(sum) * inv_ne0 + eps);
        {st_f4}(v0 * s + bias, dp + lane);
        if (lane + 32u < n4) {st_f4}(v1 * s + bias, dp + lane + 32u);
        return;
    }}
    float sum = 0.0f;
    for (u32 i = lane; i < n4; i += 32u) {{
        f32x4 v = sp[i];
        sum += v[0]*v[0] + v[1]*v[1] + v[2]*v[2] + v[3]*v[3];
    }}
    float s = sc * fast_rsqrtf_(warp_sum_dpp_(sum) * inv_ne0 + eps);
    for (u32 i = lane; i < n4; i += 32u) {{
        {st_f4}({ld_f4}(sp + i) * s + bias, dp + i);
    }}
""", attrs=wg256_attr))

    # ------------------------------------------------------------------
    # 5. Upgraded RMSNorm+Mul 256-thread (ne0 >= 1024, DPP + FastDiv32 + _nt)
    # ------------------------------------------------------------------
    rnm_params = [
        "w12_23_cptr_t src", "w12_23_cptr_t w", "w12_23_ptr_t dst",
        "u32 ne0", "u32 ne1", "u32 ne2", "u32 ne3",
        "u64 nb1", "u64 nb2", "u64 nb3",
        "u64 w_nb1", "u64 w_nb2", "u64 w_nb3",
        "u64 d_nb1", "u64 d_nb2", "u64 d_nb3",
        "float eps", "float inv_ne0",
        "u32 m_ne1", "u32 sh_ne1", "u32 m_ne2", "u32 sh_ne2"]

    for nt_sfx, is_nt in (("", True),):
        ld_f4 = "w12_23_ld_f32x4_rt_"
        st_f4 = "w12_23_st_f32x4_rt_"
        out.append(_emit_w12_rt_kernel("k_rms_norm_mul_f32_v4_256", rnm_params + ["u32 kfd_slc"], f"""
    __attribute__((address_space(3), aligned(16))) static float lds_w[8];
    const u32 tid  = LID_X();
    const u32 wid  = tid >> 5;
    const u32 lane = tid & 31u;
    const u32 row  = WG_X();
    const u32 rows = ne1 * ne2 * ne3;
    if (row >= rows) return;
    u32 i1, i2, i3;
    u32 tmp = w12_23_divmod_u32_(row, ne1, m_ne1, sh_ne1, &i1);
    i3      = w12_23_divmod_u32_(tmp, ne2, m_ne2, sh_ne2, &i2);
    const __attribute__((address_space(1))) f32x4 * sp = (const __attribute__((address_space(1))) f32x4 *)(src + (u64)i1*nb1   + (u64)i2*nb2   + (u64)i3*nb3);
    const __attribute__((address_space(1))) f32x4 * wp = (const __attribute__((address_space(1))) f32x4 *)(w   + (u64)i1*w_nb1 + (u64)i2*w_nb2 + (u64)i3*w_nb3);
    __attribute__((address_space(1))) f32x4 * dp       = (__attribute__((address_space(1))) f32x4 *)(dst + (u64)i1*d_nb1 + (u64)i2*d_nb2 + (u64)i3*d_nb3);
    const u32 n4 = ne0 >> 2;
    if (n4 <= 256u) {{
        f32x4 v  = (tid < n4) ? {ld_f4}(sp + tid) : (f32x4){{0,0,0,0}};
        f32x4 wv = (tid < n4) ? wp[tid] : (f32x4){{0,0,0,0}};
        float ws = warp_sum_dpp_(v[0]*v[0] + v[1]*v[1] + v[2]*v[2] + v[3]*v[3]);
        if (lane == 0u) lds_w[wid] = ws;
        BARRIER();
        float total = lds_w[0]+lds_w[1]+lds_w[2]+lds_w[3]+lds_w[4]+lds_w[5]+lds_w[6]+lds_w[7];
        float scale = fast_rsqrtf_(total * inv_ne0 + eps);
        if (tid < n4) {{
            {st_f4}((f32x4){{v[0]*scale*wv[0], v[1]*scale*wv[1], v[2]*scale*wv[2], v[3]*scale*wv[3]}}, dp + tid);
        }}
        return;
    }}
    if (n4 <= 512u) {{
        f32x4 v0 = {ld_f4}(sp + tid), w0 = wp[tid];
        f32x4 v1 = (tid + 256u < n4) ? {ld_f4}(sp + tid + 256u) : (f32x4){{0,0,0,0}};
        f32x4 w1 = (tid + 256u < n4) ? wp[tid + 256u] : (f32x4){{0,0,0,0}};
        float sum = v0[0]*v0[0]+v0[1]*v0[1]+v0[2]*v0[2]+v0[3]*v0[3]
                  + v1[0]*v1[0]+v1[1]*v1[1]+v1[2]*v1[2]+v1[3]*v1[3];
        float ws = warp_sum_dpp_(sum);
        if (lane == 0u) lds_w[wid] = ws;
        BARRIER();
        float total = lds_w[0]+lds_w[1]+lds_w[2]+lds_w[3]+lds_w[4]+lds_w[5]+lds_w[6]+lds_w[7];
        float scale = fast_rsqrtf_(total * inv_ne0 + eps);
        {st_f4}((f32x4){{v0[0]*scale*w0[0], v0[1]*scale*w0[1], v0[2]*scale*w0[2], v0[3]*scale*w0[3]}}, dp + tid);
        if (tid + 256u < n4) {{
            {st_f4}((f32x4){{v1[0]*scale*w1[0], v1[1]*scale*w1[1], v1[2]*scale*w1[2], v1[3]*scale*w1[3]}}, dp + tid + 256u);
        }}
        return;
    }}
    if (n4 <= 1024u) {{
        f32x4 v0 = {ld_f4}(sp + tid),        w0 = wp[tid];
        f32x4 v1 = {ld_f4}(sp + tid + 256u), w1 = wp[tid + 256u];
        f32x4 v2 = (tid + 512u < n4) ? {ld_f4}(sp + tid + 512u) : (f32x4){{0,0,0,0}};
        f32x4 w2 = (tid + 512u < n4) ? wp[tid + 512u] : (f32x4){{0,0,0,0}};
        f32x4 v3 = (tid + 768u < n4) ? {ld_f4}(sp + tid + 768u) : (f32x4){{0,0,0,0}};
        f32x4 w3 = (tid + 768u < n4) ? wp[tid + 768u] : (f32x4){{0,0,0,0}};
        float sum = v0[0]*v0[0]+v0[1]*v0[1]+v0[2]*v0[2]+v0[3]*v0[3]
                  + v1[0]*v1[0]+v1[1]*v1[1]+v1[2]*v1[2]+v1[3]*v1[3]
                  + v2[0]*v2[0]+v2[1]*v2[1]+v2[2]*v2[2]+v2[3]*v2[3]
                  + v3[0]*v3[0]+v3[1]*v3[1]+v3[2]*v3[2]+v3[3]*v3[3];
        float ws = warp_sum_dpp_(sum);
        if (lane == 0u) lds_w[wid] = ws;
        BARRIER();
        float total = lds_w[0]+lds_w[1]+lds_w[2]+lds_w[3]+lds_w[4]+lds_w[5]+lds_w[6]+lds_w[7];
        float scale = fast_rsqrtf_(total * inv_ne0 + eps);
        {st_f4}((f32x4){{v0[0]*scale*w0[0], v0[1]*scale*w0[1], v0[2]*scale*w0[2], v0[3]*scale*w0[3]}}, dp + tid);
        {st_f4}((f32x4){{v1[0]*scale*w1[0], v1[1]*scale*w1[1], v1[2]*scale*w1[2], v1[3]*scale*w1[3]}}, dp + tid + 256u);
        if (tid + 512u < n4) {st_f4}((f32x4){{v2[0]*scale*w2[0], v2[1]*scale*w2[1], v2[2]*scale*w2[2], v2[3]*scale*w2[3]}}, dp + tid + 512u);
        if (tid + 768u < n4) {st_f4}((f32x4){{v3[0]*scale*w3[0], v3[1]*scale*w3[1], v3[2]*scale*w3[2], v3[3]*scale*w3[3]}}, dp + tid + 768u);
        return;
    }}
    if (n4 <= 2048u) {{
        f32x4 v0 = {ld_f4}(sp + tid +    0u);
        f32x4 v1 = {ld_f4}(sp + tid +  256u);
        f32x4 v2 = {ld_f4}(sp + tid +  512u);
        f32x4 v3 = {ld_f4}(sp + tid +  768u);
        f32x4 v4 = (tid + 1024u < n4) ? {ld_f4}(sp + tid + 1024u) : (f32x4){{0,0,0,0}};
        f32x4 v5 = (tid + 1280u < n4) ? {ld_f4}(sp + tid + 1280u) : (f32x4){{0,0,0,0}};
        f32x4 v6 = (tid + 1536u < n4) ? {ld_f4}(sp + tid + 1536u) : (f32x4){{0,0,0,0}};
        f32x4 v7 = (tid + 1792u < n4) ? {ld_f4}(sp + tid + 1792u) : (f32x4){{0,0,0,0}};
        float sum = (v0[0]*v0[0]+v0[1]*v0[1]+v0[2]*v0[2]+v0[3]*v0[3])
                  + (v1[0]*v1[0]+v1[1]*v1[1]+v1[2]*v1[2]+v1[3]*v1[3])
                  + (v2[0]*v2[0]+v2[1]*v2[1]+v2[2]*v2[2]+v2[3]*v2[3])
                  + (v3[0]*v3[0]+v3[1]*v3[1]+v3[2]*v3[2]+v3[3]*v3[3])
                  + (v4[0]*v4[0]+v4[1]*v4[1]+v4[2]*v4[2]+v4[3]*v4[3])
                  + (v5[0]*v5[0]+v5[1]*v5[1]+v5[2]*v5[2]+v5[3]*v5[3])
                  + (v6[0]*v6[0]+v6[1]*v6[1]+v6[2]*v6[2]+v6[3]*v6[3])
                  + (v7[0]*v7[0]+v7[1]*v7[1]+v7[2]*v7[2]+v7[3]*v7[3]);
        float ws = warp_sum_dpp_(sum);
        if (lane == 0u) lds_w[wid] = ws;
        BARRIER();
        float total = lds_w[0]+lds_w[1]+lds_w[2]+lds_w[3]+lds_w[4]+lds_w[5]+lds_w[6]+lds_w[7];
        float scale = fast_rsqrtf_(total * inv_ne0 + eps);
        {st_f4}(v0 * (wp[tid +   0u] * scale), dp + tid +   0u);
        {st_f4}(v1 * (wp[tid + 256u] * scale), dp + tid + 256u);
        {st_f4}(v2 * (wp[tid + 512u] * scale), dp + tid + 512u);
        {st_f4}(v3 * (wp[tid + 768u] * scale), dp + tid + 768u);
        if (tid + 1024u < n4) {st_f4}(v4 * (wp[tid + 1024u] * scale), dp + tid + 1024u);
        if (tid + 1280u < n4) {st_f4}(v5 * (wp[tid + 1280u] * scale), dp + tid + 1280u);
        if (tid + 1536u < n4) {st_f4}(v6 * (wp[tid + 1536u] * scale), dp + tid + 1536u);
        if (tid + 1792u < n4) {st_f4}(v7 * (wp[tid + 1792u] * scale), dp + tid + 1792u);
        return;
    }}
    float sum = 0.0f;
    for (u32 i = tid; i < n4; i += 256u) {{
        f32x4 v = sp[i];
        sum += v[0]*v[0] + v[1]*v[1] + v[2]*v[2] + v[3]*v[3];
    }}
    float ws = warp_sum_dpp_(sum);
    if (lane == 0u) lds_w[wid] = ws;
    BARRIER();
    float total = lds_w[0]+lds_w[1]+lds_w[2]+lds_w[3]+lds_w[4]+lds_w[5]+lds_w[6]+lds_w[7];
    float scale = fast_rsqrtf_(total * inv_ne0 + eps);
    for (u32 i = tid; i < n4; i += 256u) {{
        f32x4 v = {ld_f4}(sp + i), wv = wp[i];
        {st_f4}((f32x4){{v[0]*scale*wv[0], v[1]*scale*wv[1], v[2]*scale*wv[2], v[3]*scale*wv[3]}}, dp + i);
    }}
""", attrs=wg256_attr))

    # ------------------------------------------------------------------
    # 6. 4x-Unrolled NT-Aware Contiguous Binary Elementwise (add/sub/mul)
    # ------------------------------------------------------------------
    for nt_sfx, is_nt in (("", True),):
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
                f32x4 va = {ld_f4}(ap + c);
                f32x4 vb = {ld_f4}(bp + c);
                f32x4 vr = (op == 0u) ? (va + vb) : ((op == 1u) ? (va - vb) : (va * vb));
                {st_f4}(vr, dp + c);
            }}
        }}
    }}
""", attrs=wg256_attr))

    # ------------------------------------------------------------------
    # 7. 4x-MLP Zero-Div Strided SIGMOID/SILU * Contiguous Y -> DST
    # ------------------------------------------------------------------
    sm_params = [
        "w12_23_cptr_t x", "w12_23_cptr_t y", "w12_23_ptr_t dst",
        "u32 ne0", "u32 ne1", "u32 ne2", "u32 ne3",
        "u64 x_nb1", "u64 x_nb2", "u64 x_nb3",
        "u32 m_n4", "u32 sh_n4",
        "u32 m_ne1", "u32 sh_ne1", "u32 m_ne2", "u32 sh_ne2",
        "u32 total4"]

    for nt_sfx, is_nt in (("", True),):
        ld_f4 = "w12_23_ld_f32x4_rt_"
        st_f4 = "w12_23_st_f32x4_rt_"
        out.append(_emit_w12_rt_kernel("k_act_strided_mul_f32_v4", sm_params + ["u32 is_silu", "u32 kfd_slc"], f"""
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
        u32 i0_0, i0_1, i0_2, i0_3;
        u32 r0, r1, r2, r3;
        if ((n4_row & (n4_row - 1u)) == 0u && n4_row <= 256u) {{
            const u32 mask  = n4_row - 1u;
            const u32 sh    = (u32)__builtin_ctz(n4_row);
            const u32 rstep = 256u >> sh;
            i0_0 = tid & mask; i0_1 = i0_0; i0_2 = i0_0; i0_3 = i0_0;
            r0 = c0 >> sh;
            r1 = r0 + rstep; r2 = r0 + rstep * 2u; r3 = r0 + rstep * 3u;
        }} else {{
            r0 = w12_23_divmod_u32_(c0 +   0u, n4_row, m_n4, sh_n4, &i0_0);
            r1 = w12_23_divmod_u32_(c0 + 256u, n4_row, m_n4, sh_n4, &i0_1);
            r2 = w12_23_divmod_u32_(c0 + 512u, n4_row, m_n4, sh_n4, &i0_2);
            r3 = w12_23_divmod_u32_(c0 + 768u, n4_row, m_n4, sh_n4, &i0_3);
        }}
        f32x4 x0 = {ld_f4}((const __attribute__((address_space(1))) f32x4 *)W12_SM_XP_(r0) + i0_0);
        f32x4 y0 = {ld_f4}(yp + c0 +   0u);
        f32x4 x1 = {ld_f4}((const __attribute__((address_space(1))) f32x4 *)W12_SM_XP_(r1) + i0_1);
        f32x4 y1 = {ld_f4}(yp + c0 + 256u);
        f32x4 x2 = {ld_f4}((const __attribute__((address_space(1))) f32x4 *)W12_SM_XP_(r2) + i0_2);
        f32x4 y2 = {ld_f4}(yp + c0 + 512u);
        f32x4 x3 = {ld_f4}((const __attribute__((address_space(1))) f32x4 *)W12_SM_XP_(r3) + i0_3);
        f32x4 y3 = {ld_f4}(yp + c0 + 768u);
        {st_f4}(W12_SM_COMP_(x0, y0), dp + c0 +   0u);
        {st_f4}(W12_SM_COMP_(x1, y1), dp + c0 + 256u);
        {st_f4}(W12_SM_COMP_(x2, y2), dp + c0 + 512u);
        {st_f4}(W12_SM_COMP_(x3, y3), dp + c0 + 768u);
    }} else {{
        #pragma unroll
        for (u32 k = 0u; k < 4u; ++k) {{
            const u32 c = wg_base + k * 256u + tid;
            if (c < total4) {{
                u32 i0;
                u32 r = w12_23_divmod_u32_(c, n4_row, m_n4, sh_n4, &i0);
                f32x4 xv = {ld_f4}((const __attribute__((address_space(1))) f32x4 *)W12_SM_XP_(r) + i0);
                f32x4 yv = {ld_f4}(yp + c);
                {st_f4}(W12_SM_COMP_(xv, yv), dp + c);
            }}
        }}
    }}
    #undef W12_SM_GATE_
    #undef W12_SM_XP_
    #undef W12_SM_COMP_
""", attrs=wg256_attr))

    # ------------------------------------------------------------------
    # 8. Register-Direct Zero-LDS Multi-Head RMSNorm + Mul + RoPE (+ F16 KV)
    # ------------------------------------------------------------------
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
        "u64 kv_nb1", "u64 kv_idx_nb0"]

    for nt_sfx, is_nt in (("", True),):
        ld_f4 = "w12_23_ld_f32x4_rt_"
        st_f4 = "w12_23_st_f32x4_rt_"

        out.append(_emit_w12_rt_kernel("k_rms_norm_mul_rope_f32_reg", rope_params + ["u32 kfd_slc"], f"""
    const u32 tid  = LID_X();
    const u32 lane = tid & 31u;
    const u32 wid  = tid >> 5;
    const u32 work = WG_X() * wpw + wid;
    const u32 total_work = h_groups * ne2 * ne3;
    if (work >= total_work) return;

    u32 hg, i2, i3;
    u32 t = w12_23_divmod_u32_(work, h_groups, m_hg, sh_hg, &hg);
    i3    = w12_23_divmod_u32_(t,    ne2,      m_ne2, sh_ne2, &i2);
    const u32 h0 = hg * h_chunk;
    const u32 h1 = (h0 + h_chunk < ne1) ? (h0 + h_chunk) : ne1;

    const u32 n4     = ne0 >> 2;
    const u32 npairs = n_dims >> 1;
    const bool has_hi = (n4 > 32u);
    const bool act0   = (lane < n4);
    const bool act1   = (lane + 32u < n4);

    const bool do_norm = (eps >= 0.0f);
    const bool has_w   = (w != (w12_23_cptr_t)0);
    const bool do_rope = (n_dims > 0u);
    const bool w_bcast = has_w && (w_nb1 == 0u && w_nb2 == 0u && w_nb3 == 0u);
    f32x4 w0_c = (w_bcast && act0) ? ((const __attribute__((address_space(1))) f32x4 *)w)[lane] : (f32x4){{1,1,1,1}};
    f32x4 w1_c = (w_bcast && act1) ? ((const __attribute__((address_space(1))) f32x4 *)w)[lane + 32u] : (f32x4){{1,1,1,1}};

    const bool mrope_used = do_rope && ((mode & 8u) != 0u);
    const bool is_imrope  = (mode == 40u);
    const float pos_t = do_rope ? (float)pos[i2] : 0.0f;
    const float pos_h = mrope_used ? (float)pos[i2 + ne2] : 0.0f;
    const float pos_w = mrope_used ? (float)pos[i2 + 2u * ne2] : 0.0f;
    const float pos_e = mrope_used ? (float)pos[i2 + 3u * ne2] : 0.0f;
    const u32 sect_dims = s0 + s1 + s2 + s3;
    const u32 sec_w     = s0 + s1;

    const bool use_kv = (kv_dst != (w12_23_ptr_t)0);
    __attribute__((address_space(1))) u16 * kv_tok = (__attribute__((address_space(1))) u16 *)0;
    bool kv_al8 = false;
    if (use_kv) {{
        u64 idx_off = (u64)i2 * kv_idx_nb0;
        i64 target = kv_idx_i64
            ? *(const __attribute__((address_space(1))) i64 *)(kv_idx + idx_off)
            : (i64)(*(const __attribute__((address_space(1))) i32 *)(kv_idx + idx_off));
        if (target < 0) return;
        kv_tok = (__attribute__((address_space(1))) u16 *)(kv_dst + (u64)target * kv_nb1);
        kv_al8 = (((u64)kv_tok) & 7u) == 0u;
    }}

    w12_23_cptr_t src_tok = src + (u64)i2 * s_nb2 + (u64)i3 * s_nb3;
    w12_23_cptr_t w_tok   = has_w ? (w + (u64)i2 * w_nb2 + (u64)i3 * w_nb3) : (w12_23_cptr_t)0;
    w12_23_ptr_t  dst_tok = dst + (u64)i2 * d_nb2 + (u64)i3 * d_nb3;

    if (!do_rope) {{
        for (u32 i1 = h0; i1 < h1; ++i1) {{
            const __attribute__((address_space(1))) f32x4 * sp = (const __attribute__((address_space(1))) f32x4 *)(src_tok + (u64)i1 * s_nb1);
            f32x4 v0 = act0 ? {ld_f4}(sp + lane) : (f32x4){{0,0,0,0}};
            f32x4 v1 = act1 ? {ld_f4}(sp + lane + 32u) : (f32x4){{0,0,0,0}};
            float scale = 1.0f;
            if (do_norm) {{
                float sum = v0[0]*v0[0]+v0[1]*v0[1]+v0[2]*v0[2]+v0[3]*v0[3]
                          + v1[0]*v1[0]+v1[1]*v1[1]+v1[2]*v1[2]+v1[3]*v1[3];
                scale = fast_rsqrtf_(warp_sum_dpp_(sum) * inv_ne0 + eps);
            }}
            f32x4 r0 = v0 * scale;
            f32x4 r1 = v1 * scale;
            if (has_w) {{
                f32x4 w0 = w_bcast ? w0_c : (act0 ? ((const __attribute__((address_space(1))) f32x4 *)(w_tok + (u64)i1 * w_nb1))[lane] : (f32x4){{1,1,1,1}});
                f32x4 w1 = w_bcast ? w1_c : (act1 ? ((const __attribute__((address_space(1))) f32x4 *)(w_tok + (u64)i1 * w_nb1))[lane + 32u] : (f32x4){{1,1,1,1}});
                r0 *= w0; r1 *= w1;
            }}
            if (use_kv) {{
                __attribute__((address_space(1))) u16 * kdp = kv_tok + (u64)i1 * ne0;
                if (act0) w12_23_store_f16x4_(kdp, lane, r0, kv_al8);
                if (has_hi && act1) w12_23_store_f16x4_(kdp, lane + 32u, r1, kv_al8);
            }} else {{
                __attribute__((address_space(1))) f32x4 * fdp = (__attribute__((address_space(1))) f32x4 *)(dst_tok + (u64)i1 * d_nb1);
                if (act0) {st_f4}(r0, fdp + lane);
                if (has_hi && act1) {st_f4}(r1, fdp + lane + 32u);
            }}
        }}
        return;
    }}

    if (mode == 0u) {{
        float ca = 1.0f, sa = 0.0f, cb = 1.0f, sb_ = 0.0f;
        float cc = 1.0f, sc = 0.0f, cd = 1.0f, sd  = 0.0f;
        const u32 pa = lane * 2u;
        if (pa < npairs)
            w12_23_rope_cs_(pa, mrope_used, is_imrope, pos_t, pos_h, pos_w, pos_e,
                            s0, s1, s2, sec_w, sect_dims, m_sect, sh_sect, log2_ts, freq_scale, ext_factor,
                            mscale, corr0, inv_corr, sin_sign, freq, &ca, &sa);
        if (pa + 1u < npairs)
            w12_23_rope_cs_(pa + 1u, mrope_used, is_imrope, pos_t, pos_h, pos_w, pos_e,
                            s0, s1, s2, sec_w, sect_dims, m_sect, sh_sect, log2_ts, freq_scale, ext_factor,
                            mscale, corr0, inv_corr, sin_sign, freq, &cb, &sb_);
        if (has_hi) {{
            const u32 pc = 64u + lane * 2u;
            if (pc < npairs)
                w12_23_rope_cs_(pc, mrope_used, is_imrope, pos_t, pos_h, pos_w, pos_e,
                                s0, s1, s2, sec_w, sect_dims, m_sect, sh_sect, log2_ts, freq_scale, ext_factor,
                                mscale, corr0, inv_corr, sin_sign, freq, &cc, &sc);
            if (pc + 1u < npairs)
                w12_23_rope_cs_(pc + 1u, mrope_used, is_imrope, pos_t, pos_h, pos_w, pos_e,
                                s0, s1, s2, sec_w, sect_dims, m_sect, sh_sect, log2_ts, freq_scale, ext_factor,
                                mscale, corr0, inv_corr, sin_sign, freq, &cd, &sd);
        }}
        for (u32 i1 = h0; i1 < h1; ++i1) {{
            const __attribute__((address_space(1))) f32x4 * sp = (const __attribute__((address_space(1))) f32x4 *)(src_tok + (u64)i1 * s_nb1);
            f32x4 v0 = act0 ? {ld_f4}(sp + lane) : (f32x4){{0,0,0,0}};
            f32x4 v1 = act1 ? {ld_f4}(sp + lane + 32u) : (f32x4){{0,0,0,0}};
            float scale = 1.0f;
            if (do_norm) {{
                float sum = v0[0]*v0[0]+v0[1]*v0[1]+v0[2]*v0[2]+v0[3]*v0[3]
                          + v1[0]*v1[0]+v1[1]*v1[1]+v1[2]*v1[2]+v1[3]*v1[3];
                scale = fast_rsqrtf_(warp_sum_dpp_(sum) * inv_ne0 + eps);
            }}
            f32x4 r0 = v0 * scale;
            if (has_w) {{
                f32x4 w0 = w_bcast ? w0_c : (act0 ? ((const __attribute__((address_space(1))) f32x4 *)(w_tok + (u64)i1 * w_nb1))[lane] : (f32x4){{1,1,1,1}});
                r0 *= w0;
            }}
            f32x4 y0 = (f32x4){{r0[0]*ca - r0[1]*sa, r0[0]*sa + r0[1]*ca,
                                r0[2]*cb - r0[3]*sb_, r0[2]*sb_ + r0[3]*cb}};
            if (use_kv) {{
                __attribute__((address_space(1))) u16 * kdp = kv_tok + (u64)i1 * ne0;
                if (act0) w12_23_store_f16x4_(kdp, lane, y0, kv_al8);
            }} else {{
                __attribute__((address_space(1))) f32x4 * fdp = (__attribute__((address_space(1))) f32x4 *)(dst_tok + (u64)i1 * d_nb1);
                if (act0) {st_f4}(y0, fdp + lane);
            }}
            if (has_hi) {{
                f32x4 r1 = v1 * scale;
                if (has_w) {{
                    f32x4 w1 = w_bcast ? w1_c : (act1 ? ((const __attribute__((address_space(1))) f32x4 *)(w_tok + (u64)i1 * w_nb1))[lane + 32u] : (f32x4){{1,1,1,1}});
                    r1 *= w1;
                }}
                f32x4 y1 = (f32x4){{r1[0]*cc - r1[1]*sc, r1[0]*sc + r1[1]*cc,
                                    r1[2]*cd - r1[3]*sd, r1[2]*sd + r1[3]*cd}};
                if (use_kv) {{
                    __attribute__((address_space(1))) u16 * kdp = kv_tok + (u64)i1 * ne0;
                    if (act1) w12_23_store_f16x4_(kdp, lane + 32u, y1, kv_al8);
                }} else {{
                    __attribute__((address_space(1))) f32x4 * fdp = (__attribute__((address_space(1))) f32x4 *)(dst_tok + (u64)i1 * d_nb1);
                    if (act1) {st_f4}(y1, fdp + lane + 32u);
                }}
            }}
        }}
        return;
    }}

    if (npairs == 128u) {{
        float c0, s0_, c1, s1_, c2, s2_, c3, s3_;
        const u32 p0 = lane * 4u;
        w12_23_rope_cs_(p0 + 0u, mrope_used, is_imrope, pos_t, pos_h, pos_w, pos_e,
                        s0, s1, s2, sec_w, sect_dims, m_sect, sh_sect, log2_ts, freq_scale, ext_factor,
                        mscale, corr0, inv_corr, sin_sign, freq, &c0, &s0_);
        w12_23_rope_cs_(p0 + 1u, mrope_used, is_imrope, pos_t, pos_h, pos_w, pos_e,
                        s0, s1, s2, sec_w, sect_dims, m_sect, sh_sect, log2_ts, freq_scale, ext_factor,
                        mscale, corr0, inv_corr, sin_sign, freq, &c1, &s1_);
        w12_23_rope_cs_(p0 + 2u, mrope_used, is_imrope, pos_t, pos_h, pos_w, pos_e,
                        s0, s1, s2, sec_w, sect_dims, m_sect, sh_sect, log2_ts, freq_scale, ext_factor,
                        mscale, corr0, inv_corr, sin_sign, freq, &c2, &s2_);
        w12_23_rope_cs_(p0 + 3u, mrope_used, is_imrope, pos_t, pos_h, pos_w, pos_e,
                        s0, s1, s2, sec_w, sect_dims, m_sect, sh_sect, log2_ts, freq_scale, ext_factor,
                        mscale, corr0, inv_corr, sin_sign, freq, &c3, &s3_);
        for (u32 i1 = h0; i1 < h1; ++i1) {{
            const __attribute__((address_space(1))) f32x4 * sp = (const __attribute__((address_space(1))) f32x4 *)(src_tok + (u64)i1 * s_nb1);
            f32x4 v0 = {ld_f4}(sp + lane);
            f32x4 v1 = {ld_f4}(sp + lane + 32u);
            float scale = 1.0f;
            if (do_norm) {{
                float sum = v0[0]*v0[0]+v0[1]*v0[1]+v0[2]*v0[2]+v0[3]*v0[3]
                          + v1[0]*v1[0]+v1[1]*v1[1]+v1[2]*v1[2]+v1[3]*v1[3];
                scale = fast_rsqrtf_(warp_sum_dpp_(sum) * inv_ne0 + eps);
            }}
            f32x4 r0 = v0 * scale;
            f32x4 r1 = v1 * scale;
            if (has_w) {{
                f32x4 w0 = w_bcast ? w0_c : ((const __attribute__((address_space(1))) f32x4 *)(w_tok + (u64)i1 * w_nb1))[lane];
                f32x4 w1 = w_bcast ? w1_c : ((const __attribute__((address_space(1))) f32x4 *)(w_tok + (u64)i1 * w_nb1))[lane + 32u];
                r0 *= w0; r1 *= w1;
            }}
            f32x4 y0 = (f32x4){{r0[0]*c0 - r1[0]*s0_, r0[1]*c1 - r1[1]*s1_, r0[2]*c2 - r1[2]*s2_, r0[3]*c3 - r1[3]*s3_}};
            f32x4 y1 = (f32x4){{r0[0]*s0_ + r1[0]*c0, r0[1]*s1_ + r1[1]*c1, r0[2]*s2_ + r1[2]*c2, r0[3]*s3_ + r1[3]*c3}};
            if (use_kv) {{
                __attribute__((address_space(1))) u16 * kdp = kv_tok + (u64)i1 * ne0;
                w12_23_store_f16x4_(kdp, lane, y0, kv_al8);
                w12_23_store_f16x4_(kdp, lane + 32u, y1, kv_al8);
            }} else {{
                __attribute__((address_space(1))) f32x4 * fdp = (__attribute__((address_space(1))) f32x4 *)(dst_tok + (u64)i1 * d_nb1);
                {st_f4}(y0, fdp + lane);
                {st_f4}(y1, fdp + lane + 32u);
            }}
        }}
        return;
    }}

    const u32 half_lanes = npairs >> 2;
    const u32 peer_lane  = lane ^ half_lanes;
    const bool in_rot    = (lane < (half_lanes * 2u));
    const bool is_hi_rot = ((lane & half_lanes) != 0u);
    float c0 = 1.0f, s0_ = 0.0f, c1 = 1.0f, s1_ = 0.0f, c2 = 1.0f, s2_ = 0.0f, c3 = 1.0f, s3_ = 0.0f;
    if (in_rot) {{
        const u32 p0 = (lane & (half_lanes - 1u)) * 4u;
        w12_23_rope_cs_(p0 + 0u, mrope_used, is_imrope, pos_t, pos_h, pos_w, pos_e,
                        s0, s1, s2, sec_w, sect_dims, m_sect, sh_sect, log2_ts, freq_scale, ext_factor,
                        mscale, corr0, inv_corr, sin_sign, freq, &c0, &s0_);
        w12_23_rope_cs_(p0 + 1u, mrope_used, is_imrope, pos_t, pos_h, pos_w, pos_e,
                        s0, s1, s2, sec_w, sect_dims, m_sect, sh_sect, log2_ts, freq_scale, ext_factor,
                        mscale, corr0, inv_corr, sin_sign, freq, &c1, &s1_);
        w12_23_rope_cs_(p0 + 2u, mrope_used, is_imrope, pos_t, pos_h, pos_w, pos_e,
                        s0, s1, s2, sec_w, sect_dims, m_sect, sh_sect, log2_ts, freq_scale, ext_factor,
                        mscale, corr0, inv_corr, sin_sign, freq, &c2, &s2_);
        w12_23_rope_cs_(p0 + 3u, mrope_used, is_imrope, pos_t, pos_h, pos_w, pos_e,
                        s0, s1, s2, sec_w, sect_dims, m_sect, sh_sect, log2_ts, freq_scale, ext_factor,
                        mscale, corr0, inv_corr, sin_sign, freq, &c3, &s3_);
    }}
    for (u32 i1 = h0; i1 < h1; ++i1) {{
        const __attribute__((address_space(1))) f32x4 * sp = (const __attribute__((address_space(1))) f32x4 *)(src_tok + (u64)i1 * s_nb1);
        f32x4 v0 = act0 ? {ld_f4}(sp + lane) : (f32x4){{0,0,0,0}};
        f32x4 v1 = act1 ? {ld_f4}(sp + lane + 32u) : (f32x4){{0,0,0,0}};
        float scale = 1.0f;
        if (do_norm) {{
            float sum = v0[0]*v0[0]+v0[1]*v0[1]+v0[2]*v0[2]+v0[3]*v0[3]
                      + v1[0]*v1[0]+v1[1]*v1[1]+v1[2]*v1[2]+v1[3]*v1[3];
            scale = fast_rsqrtf_(warp_sum_dpp_(sum) * inv_ne0 + eps);
        }}
        f32x4 r0 = v0 * scale;
        if (has_w) {{
            f32x4 w0 = w_bcast ? w0_c : (act0 ? ((const __attribute__((address_space(1))) f32x4 *)(w_tok + (u64)i1 * w_nb1))[lane] : (f32x4){{1,1,1,1}});
            r0 *= w0;
        }}
        f32x4 pr = w12_23_shfl_f32x4_(r0, peer_lane);
        f32x4 y0 = r0;
        if (in_rot) {{
            if (!is_hi_rot) {{
                y0 = (f32x4){{r0[0]*c0 - pr[0]*s0_, r0[1]*c1 - pr[1]*s1_, r0[2]*c2 - pr[2]*s2_, r0[3]*c3 - pr[3]*s3_}};
            }} else {{
                y0 = (f32x4){{pr[0]*s0_ + r0[0]*c0, pr[1]*s1_ + r0[1]*c1, pr[2]*s2_ + r0[2]*c2, pr[3]*s3_ + r0[3]*c3}};
            }}
        }}
        if (use_kv) {{
            __attribute__((address_space(1))) u16 * kdp = kv_tok + (u64)i1 * ne0;
            if (act0) w12_23_store_f16x4_(kdp, lane, y0, kv_al8);
            if (act1) {{
                f32x4 r1 = v1 * scale;
                if (has_w) {{
                    f32x4 w1 = w_bcast ? w1_c : ((const __attribute__((address_space(1))) f32x4 *)(w_tok + (u64)i1 * w_nb1))[lane + 32u];
                    r1 *= w1;
                }}
                w12_23_store_f16x4_(kdp, lane + 32u, r1, kv_al8);
            }}
        }} else {{
            __attribute__((address_space(1))) f32x4 * fdp = (__attribute__((address_space(1))) f32x4 *)(dst_tok + (u64)i1 * d_nb1);
            if (act0) {st_f4}(y0, fdp + lane);
            if (act1) {{
                f32x4 r1 = v1 * scale;
                if (has_w) {{
                    f32x4 w1 = w_bcast ? w1_c : ((const __attribute__((address_space(1))) f32x4 *)(w_tok + (u64)i1 * w_nb1))[lane + 32u];
                    r1 *= w1;
                }}
                {st_f4}(r1, fdp + lane + 32u);
            }}
        }}
    }}
""", attrs="amdgpu_flat_work_group_size(32, 128)"))

    out.append(emit_kernel("k_rms_norm_mul_rope_f32_lds", rope_params, r"""
    __attribute__((address_space(3), aligned(16))) static float lds_r[4 * 512];
    const u32 tid  = LID_X();
    const u32 lane = tid & 31u;
    const u32 wid  = tid >> 5;
    const u32 work = WG_X() * wpw + wid;
    const u32 total_work = h_groups * ne2 * ne3;
    if (work >= total_work) return;

    u32 hg, i2, i3;
    u32 t = w12_23_divmod_u32_(work, h_groups, m_hg, sh_hg, &hg);
    i3    = w12_23_divmod_u32_(t,    ne2,      m_ne2, sh_ne2, &i2);
    const u32 h0 = hg * h_chunk;
    const u32 h1 = (h0 + h_chunk < ne1) ? (h0 + h_chunk) : ne1;

    __attribute__((address_space(3))) float * my_lds = lds_r + wid * 512u;
    const u32 n4     = ne0 >> 2;
    const u32 npairs = n_dims >> 1;
    const bool do_norm = (eps >= 0.0f);
    const bool has_w   = (w != (w12_23_cptr_t)0);
    const bool do_rope = (n_dims > 0u);

    const bool mrope_used = do_rope && ((mode & 8u) != 0u);
    const bool is_imrope  = (mode == 40u);
    const float pos_t = do_rope ? (float)pos[i2] : 0.0f;
    const float pos_h = mrope_used ? (float)pos[i2 + ne2] : 0.0f;
    const float pos_w = mrope_used ? (float)pos[i2 + 2u * ne2] : 0.0f;
    const float pos_e = mrope_used ? (float)pos[i2 + 3u * ne2] : 0.0f;
    const u32 sect_dims = s0 + s1 + s2 + s3;
    const u32 sec_w     = s0 + s1;

    const bool use_kv = (kv_dst != (w12_23_ptr_t)0);
    __attribute__((address_space(1))) u16 * kv_tok = (__attribute__((address_space(1))) u16 *)0;
    bool kv_al8 = false;
    if (use_kv) {
        u64 idx_off = (u64)i2 * kv_idx_nb0;
        i64 target = kv_idx_i64
            ? *(const __attribute__((address_space(1))) i64 *)(kv_idx + idx_off)
            : (i64)(*(const __attribute__((address_space(1))) i32 *)(kv_idx + idx_off));
        if (target < 0) return;
        kv_tok = (__attribute__((address_space(1))) u16 *)(kv_dst + (u64)target * kv_nb1);
        kv_al8 = (((u64)kv_tok) & 7u) == 0u;
    }

    w12_23_cptr_t src_tok = src + (u64)i2 * s_nb2 + (u64)i3 * s_nb3;
    w12_23_cptr_t w_tok   = has_w ? (w + (u64)i2 * w_nb2 + (u64)i3 * w_nb3) : (w12_23_cptr_t)0;
    w12_23_ptr_t  dst_tok = dst + (u64)i2 * d_nb2 + (u64)i3 * d_nb3;

    if (!do_rope) {
        for (u32 i1 = h0; i1 < h1; ++i1) {
            const __attribute__((address_space(1))) f32x4 * sp = (const __attribute__((address_space(1))) f32x4 *)(src_tok + (u64)i1 * s_nb1);
            const __attribute__((address_space(1))) f32x4 * wp = has_w ? (const __attribute__((address_space(1))) f32x4 *)(w_tok + (u64)i1 * w_nb1) : (const __attribute__((address_space(1))) f32x4 *)0;
            float sum = 0.0f;
            #pragma unroll
            for (u32 c = 0u; c < 4u; ++c) {
                const u32 idx = lane + c * 32u;
                f32x4 v = (idx < n4) ? sp[idx] : (f32x4){0,0,0,0};
                if (idx < n4) ((__attribute__((address_space(3))) f32x4 *)my_lds)[idx] = v;
                if (do_norm) sum += v[0]*v[0] + v[1]*v[1] + v[2]*v[2] + v[3]*v[3];
            }
            float scale = do_norm ? fast_rsqrtf_(warp_sum_dpp_(sum) * inv_ne0 + eps) : 1.0f;
            __attribute__((address_space(1))) u16 * kdp = use_kv ? (kv_tok + (u64)i1 * ne0) : (__attribute__((address_space(1))) u16 *)0;
            __attribute__((address_space(1))) f32x4 * fdp = use_kv ? (__attribute__((address_space(1))) f32x4 *)0 : (__attribute__((address_space(1))) f32x4 *)(dst_tok + (u64)i1 * d_nb1);
            #pragma unroll
            for (u32 c = 0u; c < 4u; ++c) {
                const u32 idx = lane + c * 32u;
                if (idx < n4) {
                    f32x4 r = ((__attribute__((address_space(3))) f32x4 *)my_lds)[idx] * scale;
                    if (has_w) r *= wp[idx];
                    if (use_kv) w12_23_store_f16x4_(kdp, idx, r, kv_al8);
                    else fdp[idx] = r;
                }
            }
        }
        return;
    }

    // Hoist per-token RoPE cos/sin across all heads in [h0, h1) (up to 8 pairs/lane = 256 pairs / ne0<=512)
    float cs_c[8], cs_s[8];
    if (npairs <= 256u) {
        #pragma clang loop unroll(disable)
        for (u32 k = 0u; k < 8u; ++k) {
            u32 p = lane + k * 32u;
            if (p < npairs) {
                w12_23_rope_cs_(p, mrope_used, is_imrope, pos_t, pos_h, pos_w, pos_e,
                                s0, s1, s2, sec_w, sect_dims, m_sect, sh_sect, log2_ts, freq_scale, ext_factor,
                                mscale, corr0, inv_corr, sin_sign, freq, &cs_c[k], &cs_s[k]);
            }
        }
    }

    for (u32 i1 = h0; i1 < h1; ++i1) {
        const __attribute__((address_space(1))) f32x4 * sp = (const __attribute__((address_space(1))) f32x4 *)(src_tok + (u64)i1 * s_nb1);
        const __attribute__((address_space(1))) f32x4 * wp = has_w ? (const __attribute__((address_space(1))) f32x4 *)(w_tok + (u64)i1 * w_nb1) : (const __attribute__((address_space(1))) f32x4 *)0;
        float sum = 0.0f;
        #pragma unroll
        for (u32 c = 0u; c < 4u; ++c) {
            const u32 idx = lane + c * 32u;
            f32x4 v = (idx < n4) ? sp[idx] : (f32x4){0,0,0,0};
            if (idx < n4) ((__attribute__((address_space(3))) f32x4 *)my_lds)[idx] = v;
            if (do_norm) sum += v[0]*v[0] + v[1]*v[1] + v[2]*v[2] + v[3]*v[3];
        }
        float scale = do_norm ? fast_rsqrtf_(warp_sum_dpp_(sum) * inv_ne0 + eps) : 1.0f;
        if (do_norm || has_w) {
            #pragma unroll
            for (u32 c = 0u; c < 4u; ++c) {
                const u32 idx = lane + c * 32u;
                if (idx < n4) {
                    f32x4 r = ((__attribute__((address_space(3))) f32x4 *)my_lds)[idx] * scale;
                    if (has_w) r *= wp[idx];
                    ((__attribute__((address_space(3))) f32x4 *)my_lds)[idx] = r;
                }
            }
        }
        WAVE_LDS_SYNC();

        __attribute__((address_space(1))) u16   * kdp = use_kv ? (kv_tok + (u64)i1 * ne0) : (__attribute__((address_space(1))) u16 *)0;
        __attribute__((address_space(1))) float * fdp = use_kv ? (__attribute__((address_space(1))) float *)0 : (__attribute__((address_space(1))) float *)(dst_tok + (u64)i1 * d_nb1);

        if (npairs <= 256u) {
            #pragma unroll
            for (u32 k = 0u; k < 8u; ++k) {
                u32 p = lane + k * 32u;
                if (p < npairs) {
                    float c = cs_c[k], sn = cs_s[k];
                    u32 idx0 = (mode == 0u) ? (n_offs + 2u * p) : (n_offs + p);
                    u32 idx1 = (mode == 0u) ? (idx0 + 1u) : (idx0 + npairs);
                    float x0 = my_lds[idx0], x1 = my_lds[idx1];
                    float y0 = x0 * c - x1 * sn;
                    float y1 = x0 * sn + x1 * c;
                    if (use_kv) {
                        kdp[idx0] = f32_to_fp16(y0);
                        kdp[idx1] = f32_to_fp16(y1);
                    } else {
                        fdp[idx0] = y0;
                        fdp[idx1] = y1;
                    }
                }
            }
        } else {
            for (u32 p = lane; p < npairs; p += 32u) {
                float c, sn;
                w12_23_rope_cs_(p, mrope_used, is_imrope, pos_t, pos_h, pos_w, pos_e,
                                s0, s1, s2, sec_w, sect_dims, m_sect, sh_sect, log2_ts, freq_scale, ext_factor,
                                mscale, corr0, inv_corr, sin_sign, freq, &c, &sn);
                u32 idx0 = (mode == 0u) ? (n_offs + 2u * p) : (n_offs + p);
                u32 idx1 = (mode == 0u) ? (idx0 + 1u) : (idx0 + npairs);
                float x0 = my_lds[idx0], x1 = my_lds[idx1];
                float y0 = x0 * c - x1 * sn;
                float y1 = x0 * sn + x1 * c;
                if (use_kv) {
                    kdp[idx0] = f32_to_fp16(y0);
                    kdp[idx1] = f32_to_fp16(y1);
                } else {
                    fdp[idx0] = y0;
                    fdp[idx1] = y1;
                }
            }
        }
        if (n_offs > 0u || n_offs + n_dims < ne0) {
            for (u32 idx = lane; idx < ne0; idx += 32u) {
                if (idx < n_offs || idx >= n_offs + n_dims) {
                    float v = my_lds[idx];
                    if (use_kv) kdp[idx] = f32_to_fp16(v);
                    else fdp[idx] = v;
                }
            }
        }
        WAVE_LDS_SYNC();
    }
""", attrs="amdgpu_flat_work_group_size(32, 128)"))

    # ------------------------------------------------------------------
    # 9. Fast Vectorized & Zero-64bit-Div Zero-PAD Kernels
    # ------------------------------------------------------------------
    pad_2d_params = [
        "w12_23_cptr_t src", "w12_23_ptr_t dst",
        "u32 ne0", "u32 ne1", "u32 ne2", "u32 ne3",
        "u32 s_ne0", "u32 s_ne1", "u32 s_ne2", "u32 s_ne3",
        "i32 lp0", "i32 lp1", "i32 lp2", "i32 lp3",
        "u64 s_nb1", "u64 s_nb2", "u64 s_nb3",
        "u32 m_ne1", "u32 sh_ne1", "u32 m_ne2", "u32 sh_ne2"]

    pad_1d_params = [
        "w12_23_cptr_t src", "w12_23_ptr_t dst",
        "u32 ne0", "u32 ne1", "u32 ne2", "u32 ne3",
        "u32 s_ne0", "u32 s_ne1", "u32 s_ne2", "u32 s_ne3",
        "i32 lp0", "i32 lp1", "i32 lp2", "i32 lp3",
        "u64 s_nb1", "u64 s_nb2", "u64 s_nb3",
        "u32 m_n0", "u32 sh_n0", "u32 m_ne1", "u32 sh_ne1", "u32 m_ne2", "u32 sh_ne2",
        "u32 total_u"]

    for nt_sfx, is_nt in (("", True),):
        ld_f4 = "w12_23_ld_f32x4_rt_"
        st_f4 = "w12_23_st_f32x4_rt_"

        out.append(_emit_w12_rt_kernel("k_pad_contig0_f32_v4", pad_2d_params + ["u32 kfd_slc"], f"""
    const u32 row = WG_Y();
    u32 i1, i2, i3;
    u32 rt = w12_23_divmod_u32_(row, ne1, m_ne1, sh_ne1, &i1);
    i3     = w12_23_divmod_u32_(rt,  ne2, m_ne2, sh_ne2, &i2);
    if (i3 >= ne3) return;
    const u32 n4      = ne0 >> 2;
    const u32 sn4     = s_ne0 >> 2;
    const u32 lp0_4   = (u32)lp0 >> 2;
    const u32 wg_base = WG_X() * 1024u;
    const u32 tid     = LID_X();
    __attribute__((address_space(1))) f32x4 * dp4 =
        ((__attribute__((address_space(1))) f32x4 *)dst) + (u64)row * n4;

    const i32 c1 = (i32)i1 - lp1;
    const i32 c2 = (i32)i2 - lp2;
    const i32 c3 = (i32)i3 - lp3;
    const bool row_in = (c1 >= 0 && (u32)c1 < s_ne1 && c2 >= 0 && (u32)c2 < s_ne2 && c3 >= 0 && (u32)c3 < s_ne3);
    const f32x4 z4 = {{0.0f, 0.0f, 0.0f, 0.0f}};

    if (!row_in) {{
        if (wg_base + 1024u <= n4) {{
            const u32 c0 = wg_base + tid;
            {st_f4}(z4, dp4 + c0 +   0u);
            {st_f4}(z4, dp4 + c0 + 256u);
            {st_f4}(z4, dp4 + c0 + 512u);
            {st_f4}(z4, dp4 + c0 + 768u);
        }} else {{
            #pragma unroll
            for (u32 k = 0u; k < 4u; ++k) {{
                const u32 c = wg_base + k * 256u + tid;
                if (c < n4) {st_f4}(z4, dp4 + c);
            }}
        }}
        return;
    }}

    const __attribute__((address_space(1))) f32x4 * sp4 =
        (const __attribute__((address_space(1))) f32x4 *)(src + (u64)c1 * s_nb1 + (u64)c2 * s_nb2 + (u64)c3 * s_nb3);

    if (wg_base >= lp0_4 && wg_base + 1024u <= n4 && (wg_base - lp0_4) + 1024u <= sn4) {{
        const u32 c0 = wg_base + tid;
        const u32 s0 = c0 - lp0_4;
        f32x4 v0 = {ld_f4}(sp4 + s0 +   0u);
        f32x4 v1 = {ld_f4}(sp4 + s0 + 256u);
        f32x4 v2 = {ld_f4}(sp4 + s0 + 512u);
        f32x4 v3 = {ld_f4}(sp4 + s0 + 768u);
        {st_f4}(v0, dp4 + c0 +   0u);
        {st_f4}(v1, dp4 + c0 + 256u);
        {st_f4}(v2, dp4 + c0 + 512u);
        {st_f4}(v3, dp4 + c0 + 768u);
    }} else {{
        #pragma unroll
        for (u32 k = 0u; k < 4u; ++k) {{
            const u32 c = wg_base + k * 256u + tid;
            if (c < n4) {{
                f32x4 v = (c >= lp0_4 && (c - lp0_4) < sn4) ? {ld_f4}(sp4 + (c - lp0_4)) : z4;
                {st_f4}(v, dp4 + c);
            }}
        }}
    }}
""", attrs=wg256_attr))

        out.append(_emit_w12_rt_kernel("k_pad_contig0_f32_v4_1d", pad_1d_params + ["u32 kfd_slc"], f"""
    const u32 n4      = ne0 >> 2;
    const u32 sn4     = s_ne0 >> 2;
    const u32 lp0_4   = (u32)lp0 >> 2;
    const u32 wg_base = WG_X() * 1024u;
    const u32 tid     = LID_X();
    __attribute__((address_space(1))) f32x4 * dp4 = (__attribute__((address_space(1))) f32x4 *)dst;
    const f32x4 z4 = {{0.0f, 0.0f, 0.0f, 0.0f}};
    #pragma unroll
    for (u32 k = 0u; k < 4u; ++k) {{
        const u32 gid = wg_base + k * 256u + tid;
        if (gid >= total_u) return;
        u32 c0, i1, i2, i3;
        u32 row = w12_23_divmod_u32_(gid, n4,  m_n0,  sh_n0,  &c0);
        u32 rt  = w12_23_divmod_u32_(row, ne1, m_ne1, sh_ne1, &i1);
        i3      = w12_23_divmod_u32_(rt,  ne2, m_ne2, sh_ne2, &i2);
        const i32 c1 = (i32)i1 - lp1;
        const i32 c2 = (i32)i2 - lp2;
        const i32 c3 = (i32)i3 - lp3;
        f32x4 v = z4;
        if (c0 >= lp0_4 && (c0 - lp0_4) < sn4 &&
            c1 >= 0 && (u32)c1 < s_ne1 && c2 >= 0 && (u32)c2 < s_ne2 && c3 >= 0 && (u32)c3 < s_ne3) {{
            const __attribute__((address_space(1))) f32x4 * sp4 =
                (const __attribute__((address_space(1))) f32x4 *)(src + (u64)c1 * s_nb1 + (u64)c2 * s_nb2 + (u64)c3 * s_nb3);
            v = {ld_f4}(sp4 + (c0 - lp0_4));
        }}
        {st_f4}(v, dp4 + gid);
    }}
""", attrs=wg256_attr))

    out.append(emit_kernel("k_pad_contig0_f32", pad_1d_params, r"""
    const u32 wg_base = WG_X() * 1024u;
    const u32 tid     = LID_X();
    __attribute__((address_space(1))) float * dp = (__attribute__((address_space(1))) float *)dst;
    #pragma unroll
    for (u32 k = 0u; k < 4u; ++k) {
        const u32 gid = wg_base + k * 256u + tid;
        if (gid >= total_u) return;
        u32 i0, i1, i2, i3;
        u32 row = w12_23_divmod_u32_(gid, ne0, m_n0,  sh_n0,  &i0);
        u32 rt  = w12_23_divmod_u32_(row, ne1, m_ne1, sh_ne1, &i1);
        i3      = w12_23_divmod_u32_(rt,  ne2, m_ne2, sh_ne2, &i2);
        const i32 c0 = (i32)i0 - lp0;
        const i32 c1 = (i32)i1 - lp1;
        const i32 c2 = (i32)i2 - lp2;
        const i32 c3 = (i32)i3 - lp3;
        float v = 0.0f;
        if (c0 >= 0 && (u32)c0 < s_ne0 &&
            c1 >= 0 && (u32)c1 < s_ne1 && c2 >= 0 && (u32)c2 < s_ne2 && c3 >= 0 && (u32)c3 < s_ne3) {
            const __attribute__((address_space(1))) float * sp =
                (const __attribute__((address_space(1))) float *)(src + (u64)c1 * s_nb1 + (u64)c2 * s_nb2 + (u64)c3 * s_nb3);
            v = sp[c0];
        }
        dp[gid] = v;
    }
""", attrs=wg256_attr))

    return out

# === WAVE-13A UNIVERSAL SMALL-K / SMALL-N / SKINNY F32 MUL_MAT KERNELS END ===


# === WAVE-13F UNIVERSAL ELEMENTWISE VECTORIZATION, CHAIN FUSIONS & SMALL-ROW SOFTMAX ===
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
    float a = fabsf(x);
    float e = fast_expf_(-2.0f * a);
    float t = (1.0f - e) * fast_rcpf_(1.0f + e);
    return x < 0.0f ? -t : t;
}

static inline f32x4 w13f_glu_v4_(f32x4 vx, f32x4 vg, u32 glu_op, float alpha, float limit) {
    if (glu_op == 2u) {
        return (f32x4){
            vx[0] * fast_rcpf_(1.0f + fast_expf_(-vx[0])) * vg[0],
            vx[1] * fast_rcpf_(1.0f + fast_expf_(-vx[1])) * vg[1],
            vx[2] * fast_rcpf_(1.0f + fast_expf_(-vx[2])) * vg[2],
            vx[3] * fast_rcpf_(1.0f + fast_expf_(-vx[3])) * vg[3]
        };
    }
    if (glu_op == 1u) {
        return (f32x4){
            w13f_gelu_fast_(vx[0]) * vg[0], w13f_gelu_fast_(vx[1]) * vg[1],
            w13f_gelu_fast_(vx[2]) * vg[2], w13f_gelu_fast_(vx[3]) * vg[3]
        };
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
            x3 * fast_rcpf_(1.0f + fast_expf_(-alpha * x3)) * (y3 + 1.0f)
        };
    }
    return (f32x4){
        glu_eval_(vx[0], vg[0], glu_op, alpha, limit),
        glu_eval_(vx[1], vg[1], glu_op, alpha, limit),
        glu_eval_(vx[2], vg[2], glu_op, alpha, limit),
        glu_eval_(vx[3], vg[3], glu_op, alpha, limit)
    };
}

static inline f32x4 w13f_apply_v4_(u32 op, f32x4 v, float p0, float p1) {
    switch (op) {
        case 1u:  return v * p0 + p1;
        case 2u:  return (f32x4){fminf_(fmaxf_(v[0], p0), p1), fminf_(fmaxf_(v[1], p0), p1),
                                 fminf_(fmaxf_(v[2], p0), p1), fminf_(fmaxf_(v[3], p0), p1)};
        case 3u:  return v * v;
        case 4u:  return (f32x4){sqrtf(v[0]), sqrtf(v[1]), sqrtf(v[2]), sqrtf(v[3])};
        case 5u:  return (f32x4){v[0] > 0.0f ? v[0] : 0.0f, v[1] > 0.0f ? v[1] : 0.0f,
                                 v[2] > 0.0f ? v[2] : 0.0f, v[3] > 0.0f ? v[3] : 0.0f};
        case 6u:  return (f32x4){v[0] * fast_rcpf_(1.0f + fast_expf_(-v[0])),
                                 v[1] * fast_rcpf_(1.0f + fast_expf_(-v[1])),
                                 v[2] * fast_rcpf_(1.0f + fast_expf_(-v[2])),
                                 v[3] * fast_rcpf_(1.0f + fast_expf_(-v[3]))};
        case 7u:  return (f32x4){fast_rcpf_(1.0f + fast_expf_(-v[0])),
                                 fast_rcpf_(1.0f + fast_expf_(-v[1])),
                                 fast_rcpf_(1.0f + fast_expf_(-v[2])),
                                 fast_rcpf_(1.0f + fast_expf_(-v[3]))};
        case 8u:  return (f32x4){w13f_tanh_fast_(v[0]), w13f_tanh_fast_(v[1]),
                                 w13f_tanh_fast_(v[2]), w13f_tanh_fast_(v[3])};
        case 9u:  return (f32x4){fast_expf_(v[0]), fast_expf_(v[1]), fast_expf_(v[2]), fast_expf_(v[3])};
        case 10u: return (f32x4){w13f_gelu_fast_(v[0]), w13f_gelu_fast_(v[1]),
                                 w13f_gelu_fast_(v[2]), w13f_gelu_fast_(v[3])};
        case 11u: return (f32x4){gelu_erf_f32_(v[0]), gelu_erf_f32_(v[1]),
                                 gelu_erf_f32_(v[2]), gelu_erf_f32_(v[3])};
        case 12u: return (f32x4){v[0] * fast_rcpf_(1.0f + fast_expf_(-1.702f * v[0])),
                                 v[1] * fast_rcpf_(1.0f + fast_expf_(-1.702f * v[1])),
                                 v[2] * fast_rcpf_(1.0f + fast_expf_(-1.702f * v[2])),
                                 v[3] * fast_rcpf_(1.0f + fast_expf_(-1.702f * v[3]))};
        case 13u: return (f32x4){softplusf_(v[0]), softplusf_(v[1]), softplusf_(v[2]), softplusf_(v[3])};
        case 14u: return -v;
        case 15u: return (f32x4){fabsf(v[0]), fabsf(v[1]), fabsf(v[2]), fabsf(v[3])};
        case 16u: return (f32x4){v[0] > 0.0f ? v[0] : v[0] * p0, v[1] > 0.0f ? v[1] : v[1] * p0,
                                 v[2] > 0.0f ? v[2] : v[2] * p0, v[3] > 0.0f ? v[3] : v[3] * p0};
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
    union { float f; u32 u; } a, b;
    a.f = m4;
    b.u = (u32)__builtin_amdgcn_ds_bpermute((int)((lane ^ 4u) * 4u), (int)a.u);
    return (a.f > b.f) ? a.f : b.f;
}
static inline float w13f_sub8_sum_dpp_(float v, u32 lane) {
    float s4 = w13f_quad_sum_dpp_(v);
    union { float f; u32 u; } a, b;
    a.f = s4;
    b.u = (u32)__builtin_amdgcn_ds_bpermute((int)((lane ^ 4u) * 4u), (int)a.u);
    return a.f + b.f;
}
""")

    wg32_attr  = "amdgpu_flat_work_group_size(32, 32)"
    wg64_attr  = "amdgpu_flat_work_group_size(64, 64)"
    wg128_attr = "amdgpu_flat_work_group_size(128, 128)"
    wg256_attr = "amdgpu_flat_work_group_size(256, 256)"

    # ------------------------------------------------------------------
    # 1. Vectorized float4 ADD_ID (64-thread decode/small + 256-thread 2x unrolled + _nt)
    # ------------------------------------------------------------------
    add_id_params = [
        "w13f_cptr_t a", "w13f_cptr_t b", "w13f_cptr_t ids", "w13f_ptr_t dst",
        "u32 n4", "u32 ne1", "u32 ne2", "u32 ne3",
        "u32 m_ne1", "u32 sh_ne1", "u32 m_ne2", "u32 sh_ne2",
        "u64 ids_nb0", "u64 ids_nb1",
        "u64 a_nb1", "u64 a_nb2", "u64 a_nb3",
        "u64 b_nb1",
        "u64 d_nb1", "u64 d_nb2", "u64 d_nb3"]

    out.append(emit_kernel("k_add_id_f32_v4_64", add_id_params, r"""
    const u32 col = WG_X() * 64u + LID_X();
    const u32 row = WG_Y();
    const u32 rows = ne1 * ne2 * ne3;
    if (col >= n4 || row >= rows) return;
    u32 i1, i2, i3;
    u32 tmp = w12_23_divmod_u32_(row, ne1, m_ne1, sh_ne1, &i1);
    i3      = w12_23_divmod_u32_(tmp, ne2, m_ne2, sh_ne2, &i2);
    const i32 id = *(const __attribute__((address_space(1))) i32 *)(ids + (u64)i1 * ids_nb0 + (u64)i2 * ids_nb1);
    const __attribute__((address_space(1))) f32x4 * ap = (const __attribute__((address_space(1))) f32x4 *)(a + (u64)i1 * a_nb1 + (u64)i2 * a_nb2 + (u64)i3 * a_nb3);
    __attribute__((address_space(1))) f32x4 * dp       = (__attribute__((address_space(1))) f32x4 *)(dst + (u64)i1 * d_nb1 + (u64)i2 * d_nb2 + (u64)i3 * d_nb3);
    f32x4 v = ap[col];
    if (id >= 0) {
        const __attribute__((address_space(1))) f32x4 * bp = (const __attribute__((address_space(1))) f32x4 *)(b + (u64)(u32)id * b_nb1);
        v += bp[col];
    }
    dp[col] = v;
""", attrs=wg64_attr))

    for nt_sfx, is_nt in (("", True),):
        ld_f4 = "w12_23_ld_f32x4_rt_"
        st_f4 = "w12_23_st_f32x4_rt_"
        out.append(_emit_w12_rt_kernel("k_add_id_f32_v4_256", add_id_params + ["u32 kfd_slc"], f"""
    const u32 c0 = WG_X() * 512u + LID_X();
    const u32 c1 = c0 + 256u;
    const u32 row = WG_Y();
    const u32 rows = ne1 * ne2 * ne3;
    if (c0 >= n4 || row >= rows) return;
    u32 i1, i2, i3;
    u32 tmp = w12_23_divmod_u32_(row, ne1, m_ne1, sh_ne1, &i1);
    i3      = w12_23_divmod_u32_(tmp, ne2, m_ne2, sh_ne2, &i2);
    const i32 id = *(const __attribute__((address_space(1))) i32 *)(ids + (u64)i1 * ids_nb0 + (u64)i2 * ids_nb1);
    const __attribute__((address_space(1))) f32x4 * ap = (const __attribute__((address_space(1))) f32x4 *)(a + (u64)i1 * a_nb1 + (u64)i2 * a_nb2 + (u64)i3 * a_nb3);
    __attribute__((address_space(1))) f32x4 * dp       = (__attribute__((address_space(1))) f32x4 *)(dst + (u64)i1 * d_nb1 + (u64)i2 * d_nb2 + (u64)i3 * d_nb3);
    f32x4 v0 = {ld_f4}(ap + c0);
    const bool has1 = (c1 < n4);
    f32x4 v1 = has1 ? {ld_f4}(ap + c1) : (f32x4){{0,0,0,0}};
    if (id >= 0) {{
        const __attribute__((address_space(1))) f32x4 * bp = (const __attribute__((address_space(1))) f32x4 *)(b + (u64)(u32)id * b_nb1);
        v0 += bp[c0];
        if (has1) v1 += bp[c1];
    }}
    {st_f4}(v0, dp + c0);
    if (has1) {st_f4}(v1, dp + c1);
""", attrs=wg256_attr))

    # ------------------------------------------------------------------
    # 2. Universal Vectorized float4 GLU (ALL 7 GGML_GLU_OP variants: 1D flat + 2D strided FastDiv32 + _nt)
    # ------------------------------------------------------------------
    glu_flat_params = ["w13f_cptr_t a", "w13f_cptr_t b", "w13f_ptr_t dst", "u64 total4",
                       "u32 glu_op", "float alpha", "float limit"]
    glu_2d_params = [
        "w13f_cptr_t a", "w13f_cptr_t b", "w13f_ptr_t dst",
        "u32 glu_op", "u32 n4", "u32 swapped", "u32 split",
        "float alpha", "float limit",
        "u32 ne1", "u32 ne2", "u32 ne3",
        "u32 m_ne1", "u32 sh_ne1", "u32 m_ne2", "u32 sh_ne2",
        "u64 a_nb1", "u64 a_nb2", "u64 a_nb3",
        "u64 b_nb1", "u64 b_nb2", "u64 b_nb3",
        "u64 d_nb1", "u64 d_nb2", "u64 d_nb3"]

    # k_glu_f32_v4_flat_64 removed (unified into k_glu_f32_v4_flat)

    for nt_sfx, is_nt in (("", True),):
        ld_f4 = "w12_23_ld_f32x4_rt_"
        st_f4 = "w12_23_st_f32x4_rt_"
        out.append(_emit_w12_rt_kernel("k_glu_f32_v4_flat", glu_flat_params + ["u32 kfd_slc"], f"""
    const __attribute__((address_space(1))) f32x4 * ap = (const __attribute__((address_space(1))) f32x4 *)a;
    const __attribute__((address_space(1))) f32x4 * bp = (const __attribute__((address_space(1))) f32x4 *)b;
    __attribute__((address_space(1))) f32x4 * dp       = (__attribute__((address_space(1))) f32x4 *)dst;
    const u64 c0 = (u64)WG_X() * 512u + LID_X();
    const u64 c1 = c0 + 256u;
    if (c1 < total4) {{
        f32x4 x0 = {ld_f4}(ap + c0), g0 = {ld_f4}(bp + c0);
        f32x4 x1 = {ld_f4}(ap + c1), g1 = {ld_f4}(bp + c1);
        {st_f4}(w13f_glu_v4_(x0, g0, glu_op, alpha, limit), dp + c0);
        {st_f4}(w13f_glu_v4_(x1, g1, glu_op, alpha, limit), dp + c1);
    }} else if (c0 < total4) {{
        {st_f4}(w13f_glu_v4_({ld_f4}(ap + c0), {ld_f4}(bp + c0), glu_op, alpha, limit), dp + c0);
    }}
""", attrs=wg256_attr))

        for bx, attr in ((256, wg256_attr),):
            out.append(_emit_w12_rt_kernel(f"k_glu_f32_v4_{bx}", glu_2d_params + ["u32 kfd_slc"], f"""
    const u32 col = WG_X() * {bx}u + LID_X();
    const u32 row = WG_Y();
    const u32 rows = ne1 * ne2 * ne3;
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
    f32x4 vx = {ld_f4}(ap + col);
    f32x4 vg = {ld_f4}(bp + col);
    {st_f4}(w13f_glu_v4_(vx, vg, glu_op, alpha, limit), dp + col);
""", attrs=attr))

    # ------------------------------------------------------------------
    # 3. Vectorized Standalone SQR, CLAMP + Universal 2..4 Op Elementwise Chain
    # ------------------------------------------------------------------
    for nt_sfx, is_nt in (("", True),):
        ld_f4 = "w12_23_ld_f32x4_rt_"
        st_f4 = "w12_23_st_f32x4_rt_"
        # k_sqr_f32_v4 & k_clamp_f32_v4 removed (routed to launch_unary_contig)

        out.append(_emit_w12_rt_kernel("k_elem_chain_f32_v4",
            ["w13f_cptr_t a", "w13f_ptr_t dst", "u64 ops_packed", "u32 n4", "u32 n_stages",
             "float p0_0", "float p1_0", "float p0_1", "float p1_1",
             "float p0_2", "float p1_2", "float p0_3", "float p1_3",
             "float p0_4", "float p1_4", "float p0_5", "float p1_5", "u32 kfd_slc"], f"""
    const __attribute__((address_space(1))) f32x4 * ap = (const __attribute__((address_space(1))) f32x4 *)a;
    __attribute__((address_space(1))) f32x4 * dp       = (__attribute__((address_space(1))) f32x4 *)dst;
    const u32 c0 = WG_X() * 512u + LID_X();
    const u32 c1 = c0 + 256u;
    if (c0 >= n4) return;
    const bool has1 = (c1 < n4);
    f32x4 v0 = {ld_f4}(ap + c0);
    f32x4 v1 = has1 ? {ld_f4}(ap + c1) : (f32x4){{0,0,0,0}};
    #pragma clang loop unroll(disable)
    for (u32 st = 0u; st < n_stages; ++st) {{
        const u32 op = (u32)((ops_packed >> (st * 8u)) & 0xffULL);
        const float p0 = (st == 0u) ? p0_0 : (st == 1u) ? p0_1 : (st == 2u) ? p0_2
                       : (st == 3u) ? p0_3 : (st == 4u) ? p0_4 : p0_5;
        const float p1 = (st == 0u) ? p1_0 : (st == 1u) ? p1_1 : (st == 2u) ? p1_2
                       : (st == 3u) ? p1_3 : (st == 4u) ? p1_4 : p1_5;
        v0 = w13f_apply_v4_(op, v0, p0, p1);
        if (has1) v1 = w13f_apply_v4_(op, v1, p0, p1);
    }}
    {st_f4}(v0, dp + c0);
    if (has1) {st_f4}(v1, dp + c1);
""", attrs=wg256_attr))

    out.append(emit_kernel("k_elem_chain_f32_v4_64",
        ["w13f_cptr_t a", "w13f_ptr_t dst", "u64 ops_packed", "u32 n4", "u32 n_stages",
         "float p0_0", "float p1_0", "float p0_1", "float p1_1",
         "float p0_2", "float p1_2", "float p0_3", "float p1_3",
         "float p0_4", "float p1_4", "float p0_5", "float p1_5"], r"""
    const __attribute__((address_space(1))) f32x4 * ap = (const __attribute__((address_space(1))) f32x4 *)a;
    __attribute__((address_space(1))) f32x4 * dp       = (__attribute__((address_space(1))) f32x4 *)dst;
    const u32 c0 = WG_X() * 64u + LID_X();
    if (c0 >= n4) return;
    f32x4 v0 = ap[c0];
    #pragma clang loop unroll(disable)
    for (u32 st = 0u; st < n_stages; ++st) {
        const u32 op = (u32)((ops_packed >> (st * 8u)) & 0xffULL);
        const float p0 = (st == 0u) ? p0_0 : (st == 1u) ? p0_1 : (st == 2u) ? p0_2
                       : (st == 3u) ? p0_3 : (st == 4u) ? p0_4 : p0_5;
        const float p1 = (st == 0u) ? p1_0 : (st == 1u) ? p1_1 : (st == 2u) ? p1_2
                       : (st == 3u) ? p1_3 : (st == 4u) ? p1_4 : p1_5;
        v0 = w13f_apply_v4_(op, v0, p0, p1);
    }
    dp[c0] = v0;
""", attrs=wg64_attr))

    # ------------------------------------------------------------------
    # 4. Universal Fused RMS_NORM + [SCALE] + MUL(w) [+ ADD(res)]
    # ------------------------------------------------------------------
    rnma_params = [
        "w13f_cptr_t src", "w13f_cptr_t w", "w13f_cptr_t res", "w13f_ptr_t dst",
        "u32 ne0", "u32 ne1", "u32 ne2", "u32 ne3",
        "u64 nb1", "u64 nb2", "u64 nb3",
        "u64 w_nb1", "u64 w_nb2", "u64 w_nb3",
        "u64 r_nb1", "u64 r_nb2", "u64 r_nb3",
        "u64 d_nb1", "u64 d_nb2", "u64 d_nb3",
        "float eps", "float inv_ne0", "float scale_mult",
        "u32 m_ne1", "u32 sh_ne1", "u32 m_ne2", "u32 sh_ne2"]

    for nt_sfx, is_nt in (("", True),):
        ld_f4 = "w12_23_ld_f32x4_rt_"
        st_f4 = "w12_23_st_f32x4_rt_"
        out.append(_emit_w12_rt_kernel("k_rms_norm_mul_add_f32_v4_256", rnma_params + ["u32 kfd_slc"], f"""
    __attribute__((address_space(3), aligned(16))) static float lds_w[8];
    const u32 tid  = LID_X();
    const u32 wid  = tid >> 5;
    const u32 lane = tid & 31u;
    const u32 row  = WG_X();
    const u32 rows = ne1 * ne2 * ne3;
    if (row >= rows) return;
    u32 i1, i2, i3;
    u32 tmp = w12_23_divmod_u32_(row, ne1, m_ne1, sh_ne1, &i1);
    i3      = w12_23_divmod_u32_(tmp, ne2, m_ne2, sh_ne2, &i2);
    const __attribute__((address_space(1))) f32x4 * sp = (const __attribute__((address_space(1))) f32x4 *)(src + (u64)i1*nb1   + (u64)i2*nb2   + (u64)i3*nb3);
    const __attribute__((address_space(1))) f32x4 * wp = (const __attribute__((address_space(1))) f32x4 *)(w   + (u64)i1*w_nb1 + (u64)i2*w_nb2 + (u64)i3*w_nb3);
    const __attribute__((address_space(1))) f32x4 * rp = res ? (const __attribute__((address_space(1))) f32x4 *)(res + (u64)i1*r_nb1 + (u64)i2*r_nb2 + (u64)i3*r_nb3) : 0;
    __attribute__((address_space(1))) f32x4 * dp       = (__attribute__((address_space(1))) f32x4 *)(dst + (u64)i1*d_nb1 + (u64)i2*d_nb2 + (u64)i3*d_nb3);
    const u32 n4 = ne0 >> 2;
    if (n4 <= 256u) {{
        f32x4 v = (tid < n4) ? {ld_f4}(sp + tid) : (f32x4){{0,0,0,0}};
        float ws = warp_sum_dpp_(v[0]*v[0] + v[1]*v[1] + v[2]*v[2] + v[3]*v[3]);
        if (lane == 0u) lds_w[wid] = ws;
        BARRIER();
        float total = lds_w[0]+lds_w[1]+lds_w[2]+lds_w[3]+lds_w[4]+lds_w[5]+lds_w[6]+lds_w[7];
        float scale = scale_mult * fast_rsqrtf_(total * inv_ne0 + eps);
        if (tid < n4) {{
            f32x4 wv = wp[tid] * scale;
            f32x4 o = v * wv;
            if (rp) o += {ld_f4}(rp + tid);
            {st_f4}(o, dp + tid);
        }}
        return;
    }}
    if (n4 <= 512u) {{
        f32x4 v0 = {ld_f4}(sp + tid);
        f32x4 v1 = (tid + 256u < n4) ? {ld_f4}(sp + tid + 256u) : (f32x4){{0,0,0,0}};
        float sum = v0[0]*v0[0]+v0[1]*v0[1]+v0[2]*v0[2]+v0[3]*v0[3]
                  + v1[0]*v1[0]+v1[1]*v1[1]+v1[2]*v1[2]+v1[3]*v1[3];
        float ws = warp_sum_dpp_(sum);
        if (lane == 0u) lds_w[wid] = ws;
        BARRIER();
        float total = lds_w[0]+lds_w[1]+lds_w[2]+lds_w[3]+lds_w[4]+lds_w[5]+lds_w[6]+lds_w[7];
        float scale = scale_mult * fast_rsqrtf_(total * inv_ne0 + eps);
        f32x4 o0 = v0 * (wp[tid] * scale);
        if (rp) o0 += {ld_f4}(rp + tid);
        {st_f4}(o0, dp + tid);
        if (tid + 256u < n4) {{
            f32x4 o1 = v1 * (wp[tid + 256u] * scale);
            if (rp) o1 += {ld_f4}(rp + tid + 256u);
            {st_f4}(o1, dp + tid + 256u);
        }}
        return;
    }}
    if (n4 <= 1024u) {{
        f32x4 v0 = {ld_f4}(sp + tid);
        f32x4 v1 = {ld_f4}(sp + tid + 256u);
        f32x4 v2 = (tid + 512u < n4) ? {ld_f4}(sp + tid + 512u) : (f32x4){{0,0,0,0}};
        f32x4 v3 = (tid + 768u < n4) ? {ld_f4}(sp + tid + 768u) : (f32x4){{0,0,0,0}};
        float sum = v0[0]*v0[0]+v0[1]*v0[1]+v0[2]*v0[2]+v0[3]*v0[3]
                  + v1[0]*v1[0]+v1[1]*v1[1]+v1[2]*v1[2]+v1[3]*v1[3]
                  + v2[0]*v2[0]+v2[1]*v2[1]+v2[2]*v2[2]+v2[3]*v2[3]
                  + v3[0]*v3[0]+v3[1]*v3[1]+v3[2]*v3[2]+v3[3]*v3[3];
        float ws = warp_sum_dpp_(sum);
        if (lane == 0u) lds_w[wid] = ws;
        BARRIER();
        float total = lds_w[0]+lds_w[1]+lds_w[2]+lds_w[3]+lds_w[4]+lds_w[5]+lds_w[6]+lds_w[7];
        float scale = scale_mult * fast_rsqrtf_(total * inv_ne0 + eps);
        f32x4 o0 = v0 * (wp[tid] * scale);
        f32x4 o1 = v1 * (wp[tid + 256u] * scale);
        if (rp) {{ o0 += {ld_f4}(rp + tid); o1 += {ld_f4}(rp + tid + 256u); }}
        {st_f4}(o0, dp + tid);
        {st_f4}(o1, dp + tid + 256u);
        if (tid + 512u < n4) {{
            f32x4 o2 = v2 * (wp[tid + 512u] * scale);
            if (rp) o2 += {ld_f4}(rp + tid + 512u);
            {st_f4}(o2, dp + tid + 512u);
        }}
        if (tid + 768u < n4) {{
            f32x4 o3 = v3 * (wp[tid + 768u] * scale);
            if (rp) o3 += {ld_f4}(rp + tid + 768u);
            {st_f4}(o3, dp + tid + 768u);
        }}
        return;
    }}
    if (n4 <= 2048u) {{
        f32x4 v0 = {ld_f4}(sp + tid +    0u);
        f32x4 v1 = {ld_f4}(sp + tid +  256u);
        f32x4 v2 = {ld_f4}(sp + tid +  512u);
        f32x4 v3 = {ld_f4}(sp + tid +  768u);
        f32x4 v4 = (tid + 1024u < n4) ? {ld_f4}(sp + tid + 1024u) : (f32x4){{0,0,0,0}};
        f32x4 v5 = (tid + 1280u < n4) ? {ld_f4}(sp + tid + 1280u) : (f32x4){{0,0,0,0}};
        f32x4 v6 = (tid + 1536u < n4) ? {ld_f4}(sp + tid + 1536u) : (f32x4){{0,0,0,0}};
        f32x4 v7 = (tid + 1792u < n4) ? {ld_f4}(sp + tid + 1792u) : (f32x4){{0,0,0,0}};
        float sum = (v0[0]*v0[0]+v0[1]*v0[1]+v0[2]*v0[2]+v0[3]*v0[3])
                  + (v1[0]*v1[0]+v1[1]*v1[1]+v1[2]*v1[2]+v1[3]*v1[3])
                  + (v2[0]*v2[0]+v2[1]*v2[1]+v2[2]*v2[2]+v2[3]*v2[3])
                  + (v3[0]*v3[0]+v3[1]*v3[1]+v3[2]*v3[2]+v3[3]*v3[3])
                  + (v4[0]*v4[0]+v4[1]*v4[1]+v4[2]*v4[2]+v4[3]*v4[3])
                  + (v5[0]*v5[0]+v5[1]*v5[1]+v5[2]*v5[2]+v5[3]*v5[3])
                  + (v6[0]*v6[0]+v6[1]*v6[1]+v6[2]*v6[2]+v6[3]*v6[3])
                  + (v7[0]*v7[0]+v7[1]*v7[1]+v7[2]*v7[2]+v7[3]*v7[3]);
        float ws = warp_sum_dpp_(sum);
        if (lane == 0u) lds_w[wid] = ws;
        BARRIER();
        float total = lds_w[0]+lds_w[1]+lds_w[2]+lds_w[3]+lds_w[4]+lds_w[5]+lds_w[6]+lds_w[7];
        float scale = scale_mult * fast_rsqrtf_(total * inv_ne0 + eps);
        #define RNMA_ST_(V_, OFF_) do {{ f32x4 o_ = (V_) * (wp[tid + (OFF_)] * scale); if (rp) o_ += {ld_f4}(rp + tid + (OFF_)); {st_f4}(o_, dp + tid + (OFF_)); }} while (0)
        RNMA_ST_(v0,   0u); RNMA_ST_(v1, 256u); RNMA_ST_(v2, 512u); RNMA_ST_(v3, 768u);
        if (tid + 1024u < n4) RNMA_ST_(v4, 1024u);
        if (tid + 1280u < n4) RNMA_ST_(v5, 1280u);
        if (tid + 1536u < n4) RNMA_ST_(v6, 1536u);
        if (tid + 1792u < n4) RNMA_ST_(v7, 1792u);
        #undef RNMA_ST_
        return;
    }}
    float sum = 0.0f;
    for (u32 i = tid; i < n4; i += 256u) {{
        f32x4 v = sp[i];
        sum += v[0]*v[0] + v[1]*v[1] + v[2]*v[2] + v[3]*v[3];
    }}
    float ws = warp_sum_dpp_(sum);
    if (lane == 0u) lds_w[wid] = ws;
    BARRIER();
    float total = lds_w[0]+lds_w[1]+lds_w[2]+lds_w[3]+lds_w[4]+lds_w[5]+lds_w[6]+lds_w[7];
    float scale = scale_mult * fast_rsqrtf_(total * inv_ne0 + eps);
    for (u32 i = tid; i < n4; i += 256u) {{
        f32x4 o = {ld_f4}(sp + i) * (wp[i] * scale);
        if (rp) o += {ld_f4}(rp + i);
        {st_f4}(o, dp + i);
    }}
""", attrs=wg256_attr))

    out.append(emit_kernel("k_rms_norm_mul_add_f32_v4_32", rnma_params, r"""
    const u32 lane = LID_X() & 31u;
    const u32 row  = WG_X() * 8u + (LID_X() >> 5);
    const u32 rows = ne1 * ne2 * ne3;
    if (row >= rows) return;
    u32 i1, i2, i3;
    u32 tmp = w12_23_divmod_u32_(row, ne1, m_ne1, sh_ne1, &i1);
    i3      = w12_23_divmod_u32_(tmp, ne2, m_ne2, sh_ne2, &i2);
    const __attribute__((address_space(1))) f32x4 * sp = (const __attribute__((address_space(1))) f32x4 *)(src + (u64)i1*nb1   + (u64)i2*nb2   + (u64)i3*nb3);
    const __attribute__((address_space(1))) f32x4 * wp = (const __attribute__((address_space(1))) f32x4 *)(w   + (u64)i1*w_nb1 + (u64)i2*w_nb2 + (u64)i3*w_nb3);
    const __attribute__((address_space(1))) f32x4 * rp = res ? (const __attribute__((address_space(1))) f32x4 *)(res + (u64)i1*r_nb1 + (u64)i2*r_nb2 + (u64)i3*r_nb3) : 0;
    __attribute__((address_space(1))) f32x4 * dp       = (__attribute__((address_space(1))) f32x4 *)(dst + (u64)i1*d_nb1 + (u64)i2*d_nb2 + (u64)i3*d_nb3);
    const u32 n4 = ne0 >> 2;
    if (n4 <= 32u) {
        f32x4 v = (lane < n4) ? sp[lane] : (f32x4){0,0,0,0};
        float total = warp_sum_dpp_(v[0]*v[0] + v[1]*v[1] + v[2]*v[2] + v[3]*v[3]);
        float scale = scale_mult * fast_rsqrtf_(total * inv_ne0 + eps);
        if (lane < n4) {
            f32x4 o = v * (wp[lane] * scale);
            if (rp) o += rp[lane];
            dp[lane] = o;
        }
        return;
    }
    if (n4 <= 64u) {
        f32x4 v0 = sp[lane];
        f32x4 v1 = (lane + 32u < n4) ? sp[lane + 32u] : (f32x4){0,0,0,0};
        float total = warp_sum_dpp_(v0[0]*v0[0]+v0[1]*v0[1]+v0[2]*v0[2]+v0[3]*v0[3]
                                  + v1[0]*v1[0]+v1[1]*v1[1]+v1[2]*v1[2]+v1[3]*v1[3]);
        float scale = scale_mult * fast_rsqrtf_(total * inv_ne0 + eps);
        f32x4 o0 = v0 * (wp[lane] * scale);
        if (rp) o0 += rp[lane];
        dp[lane] = o0;
        if (lane + 32u < n4) {
            f32x4 o1 = v1 * (wp[lane + 32u] * scale);
            if (rp) o1 += rp[lane + 32u];
            dp[lane + 32u] = o1;
        }
        return;
    }
    float sum = 0.0f;
    for (u32 i = lane; i < n4; i += 32u) {
        f32x4 v = sp[i];
        sum += v[0]*v[0] + v[1]*v[1] + v[2]*v[2] + v[3]*v[3];
    }
    float scale = scale_mult * fast_rsqrtf_(warp_sum_dpp_(sum) * inv_ne0 + eps);
    for (u32 i = lane; i < n4; i += 32u) {
        f32x4 o = sp[i] * (wp[i] * scale);
        if (rp) o += rp[i];
        dp[i] = o;
    }
""", attrs=wg256_attr))

    # ------------------------------------------------------------------
    # 5. Universal Fused ADD(a, b) + RMS_NORM + MUL(w) (optional dual output h_dst!)
    # ------------------------------------------------------------------
    arm_params = [
        "w13f_cptr_t a", "w13f_cptr_t b", "w13f_cptr_t w", "w13f_ptr_t h_dst", "w13f_ptr_t n_dst",
        "u32 ne0", "u32 ne1", "u32 ne2", "u32 ne3",
        "u64 a_nb1", "u64 a_nb2", "u64 a_nb3",
        "u64 b_nb1", "u64 b_nb2", "u64 b_nb3",
        "u64 w_nb1", "u64 w_nb2", "u64 w_nb3",
        "u64 h_nb1", "u64 h_nb2", "u64 h_nb3",
        "u64 d_nb1", "u64 d_nb2", "u64 d_nb3",
        "float eps", "float inv_ne0",
        "u32 m_ne1", "u32 sh_ne1", "u32 m_ne2", "u32 sh_ne2"]

    for nt_sfx, is_nt in (("", True),):
        ld_f4 = "w12_23_ld_f32x4_rt_"
        st_f4 = "w12_23_st_f32x4_rt_"
        out.append(_emit_w12_rt_kernel("k_add_rms_norm_mul_f32_v4_256", arm_params + ["u32 kfd_slc"], f"""
    __attribute__((address_space(3), aligned(16))) static float lds_w[8];
    const u32 tid  = LID_X();
    const u32 wid  = tid >> 5;
    const u32 lane = tid & 31u;
    const u32 row  = WG_X();
    const u32 rows = ne1 * ne2 * ne3;
    if (row >= rows) return;
    u32 i1, i2, i3;
    u32 tmp = w12_23_divmod_u32_(row, ne1, m_ne1, sh_ne1, &i1);
    i3      = w12_23_divmod_u32_(tmp, ne2, m_ne2, sh_ne2, &i2);
    const __attribute__((address_space(1))) f32x4 * ap = (const __attribute__((address_space(1))) f32x4 *)(a     + (u64)i1*a_nb1 + (u64)i2*a_nb2 + (u64)i3*a_nb3);
    const __attribute__((address_space(1))) f32x4 * bp = (const __attribute__((address_space(1))) f32x4 *)(b     + (u64)i1*b_nb1 + (u64)i2*b_nb2 + (u64)i3*b_nb3);
    const __attribute__((address_space(1))) f32x4 * wp = (const __attribute__((address_space(1))) f32x4 *)(w     + (u64)i1*w_nb1 + (u64)i2*w_nb2 + (u64)i3*w_nb3);
    __attribute__((address_space(1))) f32x4 * hp       = h_dst ? (__attribute__((address_space(1))) f32x4 *)(h_dst + (u64)i1*h_nb1 + (u64)i2*h_nb2 + (u64)i3*h_nb3) : 0;
    __attribute__((address_space(1))) f32x4 * dp       = (__attribute__((address_space(1))) f32x4 *)(n_dst + (u64)i1*d_nb1 + (u64)i2*d_nb2 + (u64)i3*d_nb3);
    const u32 n4 = ne0 >> 2;
    if (n4 <= 256u) {{
        f32x4 v = (tid < n4) ? ({ld_f4}(ap + tid) + {ld_f4}(bp + tid)) : (f32x4){{0,0,0,0}};
        if (hp && tid < n4) {st_f4}(v, hp + tid);
        float ws = warp_sum_dpp_(v[0]*v[0] + v[1]*v[1] + v[2]*v[2] + v[3]*v[3]);
        if (lane == 0u) lds_w[wid] = ws;
        BARRIER();
        float total = lds_w[0]+lds_w[1]+lds_w[2]+lds_w[3]+lds_w[4]+lds_w[5]+lds_w[6]+lds_w[7];
        float scale = fast_rsqrtf_(total * inv_ne0 + eps);
        if (tid < n4) {{
            {st_f4}(v * (wp[tid] * scale), dp + tid);
        }}
        return;
    }}
    if (n4 <= 512u) {{
        f32x4 v0 = {ld_f4}(ap + tid) + {ld_f4}(bp + tid);
        f32x4 v1 = (tid + 256u < n4) ? ({ld_f4}(ap + tid + 256u) + {ld_f4}(bp + tid + 256u)) : (f32x4){{0,0,0,0}};
        if (hp) {{
            {st_f4}(v0, hp + tid);
            if (tid + 256u < n4) {st_f4}(v1, hp + tid + 256u);
        }}
        float sum = v0[0]*v0[0]+v0[1]*v0[1]+v0[2]*v0[2]+v0[3]*v0[3]
                  + v1[0]*v1[0]+v1[1]*v1[1]+v1[2]*v1[2]+v1[3]*v1[3];
        float ws = warp_sum_dpp_(sum);
        if (lane == 0u) lds_w[wid] = ws;
        BARRIER();
        float total = lds_w[0]+lds_w[1]+lds_w[2]+lds_w[3]+lds_w[4]+lds_w[5]+lds_w[6]+lds_w[7];
        float scale = fast_rsqrtf_(total * inv_ne0 + eps);
        {st_f4}(v0 * (wp[tid] * scale), dp + tid);
        if (tid + 256u < n4) {st_f4}(v1 * (wp[tid + 256u] * scale), dp + tid + 256u);
        return;
    }}
    if (n4 <= 1024u) {{
        f32x4 v0 = {ld_f4}(ap + tid) + {ld_f4}(bp + tid);
        f32x4 v1 = {ld_f4}(ap + tid + 256u) + {ld_f4}(bp + tid + 256u);
        f32x4 v2 = (tid + 512u < n4) ? ({ld_f4}(ap + tid + 512u) + {ld_f4}(bp + tid + 512u)) : (f32x4){{0,0,0,0}};
        f32x4 v3 = (tid + 768u < n4) ? ({ld_f4}(ap + tid + 768u) + {ld_f4}(bp + tid + 768u)) : (f32x4){{0,0,0,0}};
        if (hp) {{
            {st_f4}(v0, hp + tid);
            {st_f4}(v1, hp + tid + 256u);
            if (tid + 512u < n4) {st_f4}(v2, hp + tid + 512u);
            if (tid + 768u < n4) {st_f4}(v3, hp + tid + 768u);
        }}
        float sum = v0[0]*v0[0]+v0[1]*v0[1]+v0[2]*v0[2]+v0[3]*v0[3]
                  + v1[0]*v1[0]+v1[1]*v1[1]+v1[2]*v1[2]+v1[3]*v1[3]
                  + v2[0]*v2[0]+v2[1]*v2[1]+v2[2]*v2[2]+v2[3]*v2[3]
                  + v3[0]*v3[0]+v3[1]*v3[1]+v3[2]*v3[2]+v3[3]*v3[3];
        float ws = warp_sum_dpp_(sum);
        if (lane == 0u) lds_w[wid] = ws;
        BARRIER();
        float total = lds_w[0]+lds_w[1]+lds_w[2]+lds_w[3]+lds_w[4]+lds_w[5]+lds_w[6]+lds_w[7];
        float scale = fast_rsqrtf_(total * inv_ne0 + eps);
        {st_f4}(v0 * (wp[tid] * scale), dp + tid);
        {st_f4}(v1 * (wp[tid + 256u] * scale), dp + tid + 256u);
        if (tid + 512u < n4) {st_f4}(v2 * (wp[tid + 512u] * scale), dp + tid + 512u);
        if (tid + 768u < n4) {st_f4}(v3 * (wp[tid + 768u] * scale), dp + tid + 768u);
        return;
    }}
    if (n4 <= 2048u) {{
        f32x4 v0 = {ld_f4}(ap + tid +    0u) + {ld_f4}(bp + tid +    0u);
        f32x4 v1 = {ld_f4}(ap + tid +  256u) + {ld_f4}(bp + tid +  256u);
        f32x4 v2 = {ld_f4}(ap + tid +  512u) + {ld_f4}(bp + tid +  512u);
        f32x4 v3 = {ld_f4}(ap + tid +  768u) + {ld_f4}(bp + tid +  768u);
        f32x4 v4 = (tid + 1024u < n4) ? ({ld_f4}(ap + tid + 1024u) + {ld_f4}(bp + tid + 1024u)) : (f32x4){{0,0,0,0}};
        f32x4 v5 = (tid + 1280u < n4) ? ({ld_f4}(ap + tid + 1280u) + {ld_f4}(bp + tid + 1280u)) : (f32x4){{0,0,0,0}};
        f32x4 v6 = (tid + 1536u < n4) ? ({ld_f4}(ap + tid + 1536u) + {ld_f4}(bp + tid + 1536u)) : (f32x4){{0,0,0,0}};
        f32x4 v7 = (tid + 1792u < n4) ? ({ld_f4}(ap + tid + 1792u) + {ld_f4}(bp + tid + 1792u)) : (f32x4){{0,0,0,0}};
        if (hp) {{
            {st_f4}(v0, hp + tid +   0u); {st_f4}(v1, hp + tid + 256u);
            {st_f4}(v2, hp + tid + 512u); {st_f4}(v3, hp + tid + 768u);
            if (tid + 1024u < n4) {st_f4}(v4, hp + tid + 1024u);
            if (tid + 1280u < n4) {st_f4}(v5, hp + tid + 1280u);
            if (tid + 1536u < n4) {st_f4}(v6, hp + tid + 1536u);
            if (tid + 1792u < n4) {st_f4}(v7, hp + tid + 1792u);
        }}
        float sum = (v0[0]*v0[0]+v0[1]*v0[1]+v0[2]*v0[2]+v0[3]*v0[3])
                  + (v1[0]*v1[0]+v1[1]*v1[1]+v1[2]*v1[2]+v1[3]*v1[3])
                  + (v2[0]*v2[0]+v2[1]*v2[1]+v2[2]*v2[2]+v2[3]*v2[3])
                  + (v3[0]*v3[0]+v3[1]*v3[1]+v3[2]*v3[2]+v3[3]*v3[3])
                  + (v4[0]*v4[0]+v4[1]*v4[1]+v4[2]*v4[2]+v4[3]*v4[3])
                  + (v5[0]*v5[0]+v5[1]*v5[1]+v5[2]*v5[2]+v5[3]*v5[3])
                  + (v6[0]*v6[0]+v6[1]*v6[1]+v6[2]*v6[2]+v6[3]*v6[3])
                  + (v7[0]*v7[0]+v7[1]*v7[1]+v7[2]*v7[2]+v7[3]*v7[3]);
        float ws = warp_sum_dpp_(sum);
        if (lane == 0u) lds_w[wid] = ws;
        BARRIER();
        float total = lds_w[0]+lds_w[1]+lds_w[2]+lds_w[3]+lds_w[4]+lds_w[5]+lds_w[6]+lds_w[7];
        float scale = fast_rsqrtf_(total * inv_ne0 + eps);
        {st_f4}(v0 * (wp[tid +   0u] * scale), dp + tid +   0u);
        {st_f4}(v1 * (wp[tid + 256u] * scale), dp + tid + 256u);
        {st_f4}(v2 * (wp[tid + 512u] * scale), dp + tid + 512u);
        {st_f4}(v3 * (wp[tid + 768u] * scale), dp + tid + 768u);
        if (tid + 1024u < n4) {st_f4}(v4 * (wp[tid + 1024u] * scale), dp + tid + 1024u);
        if (tid + 1280u < n4) {st_f4}(v5 * (wp[tid + 1280u] * scale), dp + tid + 1280u);
        if (tid + 1536u < n4) {st_f4}(v6 * (wp[tid + 1536u] * scale), dp + tid + 1536u);
        if (tid + 1792u < n4) {st_f4}(v7 * (wp[tid + 1792u] * scale), dp + tid + 1792u);
        return;
    }}
    float sum = 0.0f;
    for (u32 i = tid; i < n4; i += 256u) {{
        f32x4 v = ap[i] + bp[i];
        if (hp) hp[i] = v;
        sum += v[0]*v[0] + v[1]*v[1] + v[2]*v[2] + v[3]*v[3];
    }}
    float ws = warp_sum_dpp_(sum);
    if (lane == 0u) lds_w[wid] = ws;
    BARRIER();
    float total = lds_w[0]+lds_w[1]+lds_w[2]+lds_w[3]+lds_w[4]+lds_w[5]+lds_w[6]+lds_w[7];
    float scale = fast_rsqrtf_(total * inv_ne0 + eps);
    for (u32 i = tid; i < n4; i += 256u) {{
        f32x4 v = hp ? hp[i] : ({ld_f4}(ap + i) + {ld_f4}(bp + i));
        {st_f4}(v * (wp[i] * scale), dp + i);
    }}
""", attrs=wg256_attr))

    out.append(emit_kernel("k_add_rms_norm_mul_f32_v4_32", arm_params, r"""
    const u32 lane = LID_X() & 31u;
    const u32 row  = WG_X() * 8u + (LID_X() >> 5);
    const u32 rows = ne1 * ne2 * ne3;
    if (row >= rows) return;
    u32 i1, i2, i3;
    u32 tmp = w12_23_divmod_u32_(row, ne1, m_ne1, sh_ne1, &i1);
    i3      = w12_23_divmod_u32_(tmp, ne2, m_ne2, sh_ne2, &i2);
    const __attribute__((address_space(1))) f32x4 * ap = (const __attribute__((address_space(1))) f32x4 *)(a     + (u64)i1*a_nb1 + (u64)i2*a_nb2 + (u64)i3*a_nb3);
    const __attribute__((address_space(1))) f32x4 * bp = (const __attribute__((address_space(1))) f32x4 *)(b     + (u64)i1*b_nb1 + (u64)i2*b_nb2 + (u64)i3*b_nb3);
    const __attribute__((address_space(1))) f32x4 * wp = (const __attribute__((address_space(1))) f32x4 *)(w     + (u64)i1*w_nb1 + (u64)i2*w_nb2 + (u64)i3*w_nb3);
    __attribute__((address_space(1))) f32x4 * hp       = h_dst ? (__attribute__((address_space(1))) f32x4 *)(h_dst + (u64)i1*h_nb1 + (u64)i2*h_nb2 + (u64)i3*h_nb3) : 0;
    __attribute__((address_space(1))) f32x4 * dp       = (__attribute__((address_space(1))) f32x4 *)(n_dst + (u64)i1*d_nb1 + (u64)i2*d_nb2 + (u64)i3*d_nb3);
    const u32 n4 = ne0 >> 2;
    if (n4 <= 32u) {
        f32x4 v = (lane < n4) ? (ap[lane] + bp[lane]) : (f32x4){0,0,0,0};
        if (hp && lane < n4) hp[lane] = v;
        float total = warp_sum_dpp_(v[0]*v[0] + v[1]*v[1] + v[2]*v[2] + v[3]*v[3]);
        float scale = fast_rsqrtf_(total * inv_ne0 + eps);
        if (lane < n4) dp[lane] = v * (wp[lane] * scale);
        return;
    }
    if (n4 <= 64u) {
        f32x4 v0 = ap[lane] + bp[lane];
        f32x4 v1 = (lane + 32u < n4) ? (ap[lane + 32u] + bp[lane + 32u]) : (f32x4){0,0,0,0};
        if (hp) {
            hp[lane] = v0;
            if (lane + 32u < n4) hp[lane + 32u] = v1;
        }
        float total = warp_sum_dpp_(v0[0]*v0[0]+v0[1]*v0[1]+v0[2]*v0[2]+v0[3]*v0[3]
                                  + v1[0]*v1[0]+v1[1]*v1[1]+v1[2]*v1[2]+v1[3]*v1[3]);
        float scale = fast_rsqrtf_(total * inv_ne0 + eps);
        dp[lane] = v0 * (wp[lane] * scale);
        if (lane + 32u < n4) dp[lane + 32u] = v1 * (wp[lane + 32u] * scale);
        return;
    }
    float sum = 0.0f;
    for (u32 i = lane; i < n4; i += 32u) {
        f32x4 v = ap[i] + bp[i];
        if (hp) hp[i] = v;
        sum += v[0]*v[0] + v[1]*v[1] + v[2]*v[2] + v[3]*v[3];
    }
    float scale = fast_rsqrtf_(warp_sum_dpp_(sum) * inv_ne0 + eps);
    for (u32 i = lane; i < n4; i += 32u) {
        f32x4 v = hp ? hp[i] : (ap[i] + bp[i]);
        dp[i] = v * (wp[i] * scale);
    }
""", attrs=wg256_attr))

    # ------------------------------------------------------------------
    # 6. Universal Small-Row SOFT_MAX (ne0 <= 128): sub4, sub8, w32 (1w & 4w)
    # ------------------------------------------------------------------
    sm_small_params = [
        "w13f_cptr_t a", "w13f_cptr_t mask", "const __attribute__((address_space(1))) float * sinks", "w13f_ptr_t dst",
        "u32 ne0", "u32 ne1", "u32 ne2", "u32 ne3",
        "u32 mask_type", "u32 mask_ne2", "u32 mask_ne3", "u32 n_head_log2",
        "float scale", "float max_bias",
        "u64 a_nb1", "u64 a_nb2", "u64 a_nb3",
        "u64 m_nb1", "u64 m_nb2", "u64 m_nb3",
        "u64 d_nb1", "u64 d_nb2", "u64 d_nb3",
        "u32 m_ne1", "u32 sh_ne1", "u32 m_ne2", "u32 sh_ne2",
        "u32 m_mne2", "u32 sh_mne2", "u32 m_mne3", "u32 sh_mne3"]

    sm_row_setup = r"""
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
        if (i2 < n_head_log2) slope = exp2f(e * (float)(i2 + 1u));
        else slope = exp2f(e * 0.5f * (float)(2u * (i2 - n_head_log2) + 1u));
    }
"""

    out.append(emit_kernel("k_softmax_sub4_f32", sm_small_params, f"""
    const u32 lane = LID_X();
    const u32 j    = lane & 3u;
    const u32 row  = WG_X() * 8u + (lane >> 2);
    const u32 rows = ne1 * ne2 * ne3;
    if (row >= rows) return;
{sm_row_setup}
    const float sc_l2 = scale * 1.4426950408889634f;
    const float sl_l2 = slope * 1.4426950408889634f;
    float v = neg_inf_f();
    if (j < ne0) {{
        v = ap[j] * sc_l2;
        if (mp) {{
            float mv = (mask_type == 1u) ? fp16_to_f32(*(const __attribute__((address_space(1))) u16 *)(mp + (u64)j * 2u))
                                         : *(const __attribute__((address_space(1))) float *)(mp + (u64)j * 4u);
            v += sl_l2 * mv;
        }}
    }}
    float mx = w13f_quad_max_dpp_(v);
    float sink = sinks ? (sinks[i2] * 1.4426950408889634f) : neg_inf_f();
    if (sinks && sink > mx) mx = sink;
    float e = (j < ne0 && v > neg_inf_f()) ? exp2f_hw_(v - mx) : 0.0f;
    float sum = w13f_quad_sum_dpp_(e);
    if (sinks && sink > neg_inf_f()) sum += exp2f_hw_(sink - mx);
    float inv = (sum == 0.0f) ? 0.0f : fast_rcpf_(sum);
    if (j < ne0) dp[j] = e * inv;
""", attrs=wg32_attr))

    out.append(emit_kernel("k_softmax_sub8_f32", sm_small_params, f"""
    const u32 lane = LID_X();
    const u32 j    = lane & 7u;
    const u32 row  = WG_X() * 4u + (lane >> 3);
    const u32 rows = ne1 * ne2 * ne3;
    if (row >= rows) return;
{sm_row_setup}
    const float sc_l2 = scale * 1.4426950408889634f;
    const float sl_l2 = slope * 1.4426950408889634f;
    float v = neg_inf_f();
    if (j < ne0) {{
        v = ap[j] * sc_l2;
        if (mp) {{
            float mv = (mask_type == 1u) ? fp16_to_f32(*(const __attribute__((address_space(1))) u16 *)(mp + (u64)j * 2u))
                                         : *(const __attribute__((address_space(1))) float *)(mp + (u64)j * 4u);
            v += sl_l2 * mv;
        }}
    }}
    float mx = w13f_sub8_max_dpp_(v, lane);
    float sink = sinks ? (sinks[i2] * 1.4426950408889634f) : neg_inf_f();
    if (sinks && sink > mx) mx = sink;
    float e = (j < ne0 && v > neg_inf_f()) ? exp2f_hw_(v - mx) : 0.0f;
    float sum = w13f_sub8_sum_dpp_(e, lane);
    if (sinks && sink > neg_inf_f()) sum += exp2f_hw_(sink - mx);
    float inv = (sum == 0.0f) ? 0.0f : fast_rcpf_(sum);
    if (j < ne0) dp[j] = e * inv;
""", attrs=wg32_attr))

    for tag, nwaves, attr in (("1w", 1, wg32_attr), ("4w", 4, wg128_attr)):
        row_expr = "WG_X()" if nwaves == 1 else "WG_X() * 4u + (LID_X() >> 5)"
        out.append(emit_kernel(f"k_softmax_w32_{tag}_f32", sm_small_params, f"""
    const u32 lane = LID_X() & 31u;
    const u32 row  = {row_expr};
    const u32 rows = ne1 * ne2 * ne3;
    if (row >= rows) return;
{sm_row_setup}
    const float sc_l2 = scale * 1.4426950408889634f;
    const float sl_l2 = slope * 1.4426950408889634f;
    if (ne0 <= 32u) {{
        float v0 = neg_inf_f();
        if (lane < ne0) {{
            v0 = ap[lane] * sc_l2;
            if (mp) {{
                float mv = (mask_type == 1u) ? fp16_to_f32(*(const __attribute__((address_space(1))) u16 *)(mp + (u64)lane * 2u))
                                             : *(const __attribute__((address_space(1))) float *)(mp + (u64)lane * 4u);
                v0 += sl_l2 * mv;
            }}
        }}
        float mx = warp_max_dpp_(v0);
        float sink = sinks ? (sinks[i2] * 1.4426950408889634f) : neg_inf_f();
        if (sinks && sink > mx) mx = sink;
        float e0 = (lane < ne0 && v0 > neg_inf_f()) ? exp2f_hw_(v0 - mx) : 0.0f;
        float sum = warp_sum_dpp_(e0);
        if (sinks && sink > neg_inf_f()) sum += exp2f_hw_(sink - mx);
        float inv = (sum == 0.0f) ? 0.0f : fast_rcpf_(sum);
        if (lane < ne0) dp[lane] = e0 * inv;
        return;
    }}
    if (ne0 <= 64u) {{
        float v0 = ap[lane] * sc_l2;
        if (mp) {{
            float mv = (mask_type == 1u) ? fp16_to_f32(*(const __attribute__((address_space(1))) u16 *)(mp + (u64)lane * 2u))
                                         : *(const __attribute__((address_space(1))) float *)(mp + (u64)lane * 4u);
            v0 += sl_l2 * mv;
        }}
        float v1 = neg_inf_f();
        const u32 k1 = lane + 32u;
        if (k1 < ne0) {{
            v1 = ap[k1] * sc_l2;
            if (mp) {{
                float mv = (mask_type == 1u) ? fp16_to_f32(*(const __attribute__((address_space(1))) u16 *)(mp + (u64)k1 * 2u))
                                             : *(const __attribute__((address_space(1))) float *)(mp + (u64)k1 * 4u);
                v1 += sl_l2 * mv;
            }}
        }}
        float mx = warp_max_dpp_(fmaxf_(v0, v1));
        float sink = sinks ? (sinks[i2] * 1.4426950408889634f) : neg_inf_f();
        if (sinks && sink > mx) mx = sink;
        float e0 = (v0 > neg_inf_f()) ? exp2f_hw_(v0 - mx) : 0.0f;
        float e1 = (k1 < ne0 && v1 > neg_inf_f()) ? exp2f_hw_(v1 - mx) : 0.0f;
        float sum = warp_sum_dpp_(e0 + e1);
        if (sinks && sink > neg_inf_f()) sum += exp2f_hw_(sink - mx);
        float inv = (sum == 0.0f) ? 0.0f : fast_rcpf_(sum);
        dp[lane] = e0 * inv;
        if (k1 < ne0) dp[k1] = e1 * inv;
        return;
    }}
    float v0 = ap[lane] * sc_l2;
    float v1 = ap[lane + 32u] * sc_l2;
    float v2 = neg_inf_f();
    float v3 = neg_inf_f();
    const u32 k2 = lane + 64u;
    const u32 k3 = lane + 96u;
    if (k2 < ne0) v2 = ap[k2] * sc_l2;
    if (k3 < ne0) v3 = ap[k3] * sc_l2;
    if (mp) {{
        if (mask_type == 1u) {{
            v0 += sl_l2 * fp16_to_f32(*(const __attribute__((address_space(1))) u16 *)(mp + (u64)lane * 2u));
            v1 += sl_l2 * fp16_to_f32(*(const __attribute__((address_space(1))) u16 *)(mp + (u64)(lane + 32u) * 2u));
            if (k2 < ne0) v2 += sl_l2 * fp16_to_f32(*(const __attribute__((address_space(1))) u16 *)(mp + (u64)k2 * 2u));
            if (k3 < ne0) v3 += sl_l2 * fp16_to_f32(*(const __attribute__((address_space(1))) u16 *)(mp + (u64)k3 * 2u));
        }} else {{
            v0 += sl_l2 * *(const __attribute__((address_space(1))) float *)(mp + (u64)lane * 4u);
            v1 += sl_l2 * *(const __attribute__((address_space(1))) float *)(mp + (u64)(lane + 32u) * 4u);
            if (k2 < ne0) v2 += sl_l2 * *(const __attribute__((address_space(1))) float *)(mp + (u64)k2 * 4u);
            if (k3 < ne0) v3 += sl_l2 * *(const __attribute__((address_space(1))) float *)(mp + (u64)k3 * 4u);
        }}
    }}
    float mx = warp_max_dpp_(fmaxf_(fmaxf_(v0, v1), fmaxf_(v2, v3)));
    float sink = sinks ? (sinks[i2] * 1.4426950408889634f) : neg_inf_f();
    if (sinks && sink > mx) mx = sink;
    float e0 = (v0 > neg_inf_f()) ? exp2f_hw_(v0 - mx) : 0.0f;
    float e1 = (v1 > neg_inf_f()) ? exp2f_hw_(v1 - mx) : 0.0f;
    float e2 = (k2 < ne0 && v2 > neg_inf_f()) ? exp2f_hw_(v2 - mx) : 0.0f;
    float e3 = (k3 < ne0 && v3 > neg_inf_f()) ? exp2f_hw_(v3 - mx) : 0.0f;
    float sum = warp_sum_dpp_((e0 + e1) + (e2 + e3));
    if (sinks && sink > neg_inf_f()) sum += exp2f_hw_(sink - mx);
    float inv = (sum == 0.0f) ? 0.0f : fast_rcpf_(sum);
    dp[lane] = e0 * inv;
    dp[lane + 32u] = e1 * inv;
    if (k2 < ne0) dp[k2] = e2 * inv;
    if (k3 < ne0) dp[k3] = e3 * inv;
""", attrs=attr))

    return out
