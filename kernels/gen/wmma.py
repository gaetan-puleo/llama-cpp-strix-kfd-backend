"""gfx1151 KFD kernel family module: wmma."""

from __future__ import annotations

import math
import re
from pathlib import Path

from .common import *  # noqa: F401,F403

def emit_wmma_gemm_kernels():
    # Strix Halo (gfx1151 / RDNA 3.5 / Radeon 8060S) peak-throughput WMMA GEMM suite:
    #  - Pre-converts B (F32 -> padded F16) into GPU-written MALL cache (900 GB/s, zero pow2 stride aliasing!)
    #  - Zero-bank-conflict XOR swizzled LDS + 2-slice/4-slice split raw-load -> WMMA -> dequant overlap
    #  - Double-buffered BK=32 (16 KiB LDS, 4 WGs/CU) for k_wmma_64_{bf16,f16,quants}
    #  - Covers ALL 30 GGML weight formats
    out = []

    out.append(f"""
typedef u32 wmma_u32x2_u __attribute__((ext_vector_type(2), aligned(1)));

static inline u32x2 wmma_pack_u8_off_(u32 u, f16x2 d2, f16x2 off) {{
    union {{ u32 u; f16x2 f; }} ua, ub;
    ua.u = __builtin_amdgcn_perm(0x64006400u, u, 0x05010500u);
    ub.u = __builtin_amdgcn_perm(0x64006400u, u, 0x05030502u);
    ua.f = (ua.f + off) * d2;
    ub.f = (ub.f + off) * d2;
    return (u32x2){{ua.u, ub.u}};
}}

static inline u32 wmma_tq_swar4_(u32 w, u32 p3) {{
    u32 lo = ((((w & 0x00ff00ffu) * p3) & 0x00ff00ffu) * 3u) >> 8;
    u32 hi = ((((w >> 8) & 0x00ff00ffu) * p3) & 0x00ff00ffu) * 3u;
    return (lo & 0x00030003u) | (hi & 0x03000300u);
}}

static inline u32x2 wmma_pack_iq4nl4_(u32 nib4, f16x2 dv) {{
    u32 sel = nib4 & 0x07070707u;
    u32 lo  = __builtin_amdgcn_perm({IQ4NL_HI}u, {IQ4NL_LO}u, sel);
    u32 hi  = __builtin_amdgcn_perm({IQ4NL_HI2}u, {IQ4NL_LO2}u, sel);
    u32 msk = ((nib4 & 0x08080808u) >> 3) * 0xffu;
    u32 q4  = (lo & ~msk) | (hi & msk);
    return w9b_pack_q8_(q4, dv);
}}

static inline void wmma_unpack_k4_aos_pair_(u32x4 hdr, u32 chunk,
                                            u32 * sc0, u32 * mn0, u32 * sc1, u32 * mn1) {{
    const u32 sh16 = (chunk & 1u) * 16u;
    if (chunk < 2u) {{
        u32 s1 = hdr[1] >> sh16, s2 = hdr[2] >> sh16;
        *sc0 = s1 & 63u;         *mn0 = s2 & 63u;
        *sc1 = (s1 >> 8u) & 63u; *mn1 = (s2 >> 8u) & 63u;
    }} else {{
        u32 s1 = hdr[1] >> sh16, s2 = hdr[2] >> sh16, s3 = hdr[3] >> sh16;
        *sc0 = (s3 & 15u) | (((s1 >> 6u) & 3u) << 4);
        *mn0 = ((s3 >> 4u) & 15u) | (((s2 >> 6u) & 3u) << 4);
        *sc1 = ((s3 >> 8u) & 15u) | (((s1 >> 14u) & 3u) << 4);
        *mn1 = ((s3 >> 12u) & 15u) | (((s2 >> 14u) & 3u) << 4);
    }}
}}

""")

    dq1_cases = "\n".join(
        f"        case {idx}u: return dq_{tn}(row_p + (u64)(k_idx >> {bsz.bit_length() - 1}) * {bbytes}u, (i32)(k_idx & {bsz - 1}u));"
        for idx, (tn, _, bsz, bbytes) in enumerate(QTYPE_META)
    )
    out.append(f"""
static inline float wmma_dq1_any_(const u8 * row_p, u32 k_idx, u32 atype) {{
    switch (atype) {{
{dq1_cases}
        default: return 0.0f;
    }}
}}

static inline u32x4 wmma_dq8_any_f16_(const u8 * row_p, u32 k0, u32 k, u32 atype) {{
    u32 w[4] = {{0u, 0u, 0u, 0u}};
    #pragma clang loop unroll(disable)
    for (u32 j = 0u; j < 4u; ++j) {{
        const u32 c0 = k0 + j * 2u;
        float f0 = (c0 < k) ? wmma_dq1_any_(row_p, c0, atype) : 0.0f;
        float f1 = (c0 + 1u < k) ? wmma_dq1_any_(row_p, c0 + 1u, atype) : 0.0f;
        w[j] = pack_f16x2_(f0, f1);
    }}
    return (u32x4){{w[0], w[1], w[2], w[3]}};
}}
""")

    # Fast 128-bit vectorized F32 -> padded F16 B-packer (keeps B 100% inside Strix Halo 32MB MALL!)
    # Post-multiply output C[n, m, b2, b3] by broadcastable scale_a (unlocks 30x WMMA on nvfp4/f8_e4m3!)
    # Unified 8-elem/thread pre-dequant A -> odd-256B padded FP16 kernel (wave-uniform atype switch)
    pack_a_cases = []
    qtype_id_map = {tn: idx for idx, (tn, _, _, _) in enumerate(QTYPE_META)}
    def _emit_pack_a_f16(tname, dequant8_body):
        pack_a_cases.append((qtype_id_map[tname], dequant8_body))

    _emit_pack_a_f16("f8_e4m3", """
        u32x2 wv = *(const wmma_u32x2_u *)(row_p + k0);
        u32 w0 = wv[0], w1 = wv[1];
        u32x4 val = (u32x4){
            f8_e4m3_to_h16_fast_(w0 & 255u) | (f8_e4m3_to_h16_fast_((w0 >> 8) & 255u) << 16),
            f8_e4m3_to_h16_fast_((w0 >> 16) & 255u) | (f8_e4m3_to_h16_fast_(w0 >> 24) << 16),
            f8_e4m3_to_h16_fast_(w1 & 255u) | (f8_e4m3_to_h16_fast_((w1 >> 8) & 255u) << 16),
            f8_e4m3_to_h16_fast_((w1 >> 16) & 255u) | (f8_e4m3_to_h16_fast_(w1 >> 24) << 16)};""")

    _emit_pack_a_f16("q5_0", """
        const u8 * bp = row_p + (u64)(k0 >> 5) * 22u;
        const u32 g4 = (k0 >> 3) & 3u;
        f16 dh = *(const f16_u *)bp;
        f16x2 d2 = {dh, dh}, off = {(f16)-1040.0f, (f16)-1040.0f};
        u32 qh = (*(const u32_u *)(bp + 2u)) >> (g4 * 8u);
        u32x2 wv = *(const wmma_u32x2_u *)(bp + 6u + (g4 & 1u) * 8u);
        u32 sh = (g4 & 2u) ? 4u : 0u;
        u32 q0 = ((wv[0] >> sh) & 0x0f0f0f0fu) | (((qh & 15u) * 0x02040810u) & 0x10101010u);
        u32 q1 = ((wv[1] >> sh) & 0x0f0f0f0fu) | ((((qh >> 4) & 15u) * 0x02040810u) & 0x10101010u);
        u32x2 p0 = wmma_pack_u8_off_(q0, d2, off), p1 = wmma_pack_u8_off_(q1, d2, off);
        u32x4 val = (u32x4){p0[0], p0[1], p1[0], p1[1]};""")

    _emit_pack_a_f16("q5_1", """
        const u8 * bp = row_p + (u64)(k0 >> 5) * 24u;
        const u32 g4 = (k0 >> 3) & 3u;
        u32x2 hdr = *(const wmma_u32x2_u *)bp;
        union { u32 u; f16x2 f; } dm_; dm_.u = hdr[0];
        f16x2 dv = {dm_.f[0], dm_.f[0]}, mv = {dm_.f[1], dm_.f[1]};
        u32 qh = hdr[1] >> (g4 * 8u);
        u32x2 wv = *(const wmma_u32x2_u *)(bp + 8u + (g4 & 1u) * 8u);
        u32 sh = (g4 & 2u) ? 4u : 0u;
        u32 q0 = ((wv[0] >> sh) & 0x0f0f0f0fu) | (((qh & 15u) * 0x02040810u) & 0x10101010u);
        u32 q1 = ((wv[1] >> sh) & 0x0f0f0f0fu) | ((((qh >> 4) & 15u) * 0x02040810u) & 0x10101010u);
        u32x2 p0 = w9b_pack_u8_fma_(q0, dv, mv), p1 = w9b_pack_u8_fma_(q1, dv, mv);
        u32x4 val = (u32x4){p0[0], p0[1], p1[0], p1[1]};""")

    _emit_pack_a_f16("q3_k", """
        const u8 * bp = row_p + (u64)(k0 >> 8) * 110u;
        const u32 off = k0 & 255u, h = off >> 7, jl = off & 127u, j4 = jl >> 5, pos = jl & 31u;
        const u32 g = h * 8u + j4 * 2u + (pos >> 4);
        u32 sc_lo = (g < 8u) ? ((u32)bp[96u + g] & 15u) : ((u32)bp[96u + (g - 8u)] >> 4);
        u32 sc_hi = ((u32)bp[104u + (g & 3u)] >> (2u * (g >> 2))) & 3u;
        i32 sc = (i32)(sc_lo | (sc_hi << 4)) - 32;
        f16 dsh = (*(const f16_u *)(bp + 108u)) * (f16)sc;
        f16x2 dshv = {dsh, dsh}, m4v = {(f16)-1028.0f, (f16)-1028.0f};
        u32x2 qv = *(const wmma_u32x2_u *)(bp + 32u + h * 32u + pos);
        u32x2 hv = *(const wmma_u32x2_u *)(bp + pos);
        const u32 qsh = 2u * j4, hsh = h * 4u + j4;
        u32 u0 = ((qv[0] >> qsh) & 0x03030303u) | (((hv[0] >> hsh) & 0x01010101u) << 2);
        u32 u1 = ((qv[1] >> qsh) & 0x03030303u) | (((hv[1] >> hsh) & 0x01010101u) << 2);
        u32x2 p0 = wmma_pack_u8_off_(u0, dshv, m4v), p1 = wmma_pack_u8_off_(u1, dshv, m4v);
        u32x4 val = (u32x4){p0[0], p0[1], p1[0], p1[1]};""")

    _emit_pack_a_f16("q4_k", """
        const u8 * bp = row_p + (u64)(k0 >> 8) * 144u;
        const u32 off = k0 & 255u, is = off >> 5, chunk = is >> 1, sub = off & 31u;
        u32x4 hdr = *(const u32x4_u *)bp;
        u32 sc0, mn0, sc1, mn1;
        wmma_unpack_k4_aos_pair_(hdr, chunk, &sc0, &mn0, &sc1, &mn1);
        const u32 sc = (is & 1u) ? sc1 : sc0, mn = (is & 1u) ? mn1 : mn0;
        union { u32 u; f16x2 f; } dm_; dm_.u = hdr[0];
        f16 dsc = dm_.f[0] * (f16)(u16)sc;
        f16 dmn = -dm_.f[1] * (f16)(u16)mn;
        f16x2 dscv = {dsc, dsc}, dmnv = {dmn, dmn};
        u32x2 wv = *(const wmma_u32x2_u *)(bp + 16u + chunk * 32u + sub);
        u32 sh = (is & 1u) ? 4u : 0u;
        u32 w0 = (wv[0] >> sh) & 0x0f0f0f0fu, w1 = (wv[1] >> sh) & 0x0f0f0f0fu;
        u32x2 p0 = w9b_pack_u8_fma_(w0, dscv, dmnv), p1 = w9b_pack_u8_fma_(w1, dscv, dmnv);
        u32x4 val = (u32x4){p0[0], p0[1], p1[0], p1[1]};""")

    _emit_pack_a_f16("q5_k", """
        const u8 * bp = row_p + (u64)(k0 >> 8) * 176u;
        const u32 off = k0 & 255u, j = off >> 6, is_hi = (off >> 5) & 1u, sbi = j * 2u + is_hi;
        u32x4 hdr = *(const u32x4_u *)bp;
        u32 sc0, mn0, sc1, mn1;
        wmma_unpack_k4_aos_pair_(hdr, j, &sc0, &mn0, &sc1, &mn1);
        const u32 sc = is_hi ? sc1 : sc0, mm = is_hi ? mn1 : mn0;
        union { u32 u; f16x2 f; } dm_; dm_.u = hdr[0];
        f16 dsc = dm_.f[0] * (f16)(u16)sc;
        f16 dmn = -dm_.f[1] * (f16)(u16)mm;
        f16x2 dscv = {dsc, dsc}, dmnv = {dmn, dmn};
        u32 qoff = off & 31u;
        u32 sh = is_hi ? 4u : 0u;
        u32x2 wv = *(const wmma_u32x2_u *)(bp + 48u + j * 32u + qoff);
        u32x2 hv = *(const wmma_u32x2_u *)(bp + 16u + qoff);
        u32 q0 = ((wv[0] >> sh) & 0x0f0f0f0fu) | (((hv[0] >> sbi) & 0x01010101u) << 4);
        u32 q1 = ((wv[1] >> sh) & 0x0f0f0f0fu) | (((hv[1] >> sbi) & 0x01010101u) << 4);
        u32x2 p0 = w9b_pack_u8_fma_(q0, dscv, dmnv), p1 = w9b_pack_u8_fma_(q1, dscv, dmnv);
        u32x4 val = (u32x4){p0[0], p0[1], p1[0], p1[1]};""")

    _emit_pack_a_f16("q6_k", """
        const u8 * bp = row_p + (u64)(k0 >> 8) * 210u;
        const u32 off = k0 & 255u, h = off >> 7, rem = off & 127u, q_idx = rem >> 5, l0 = rem & 31u;
        f16 dsh = (*(const f16_u *)(bp + 208u)) * (f16)((const i8 *)(bp + 192u))[h * 8u + (rem >> 4)];
        f16x2 dshv = {dsh, dsh}, m32v = {(f16)-1056.0f, (f16)-1056.0f};
        u32x2 qlv = *(const wmma_u32x2_u *)(bp + h * 64u + ((q_idx & 1u) ? 32u : 0u) + l0);
        u32x2 qhv = *(const wmma_u32x2_u *)(bp + 128u + h * 32u + l0);
        const u32 ql_sh = (q_idx >= 2u) ? 4u : 0u, qh_sh = q_idx * 2u;
        u32 q0 = ((qlv[0] >> ql_sh) & 0x0f0f0f0fu) | (((qhv[0] >> qh_sh) & 0x03030303u) << 4);
        u32 q1 = ((qlv[1] >> ql_sh) & 0x0f0f0f0fu) | (((qhv[1] >> qh_sh) & 0x03030303u) << 4);
        u32x2 p0 = wmma_pack_u8_off_(q0, dshv, m32v), p1 = wmma_pack_u8_off_(q1, dshv, m32v);
        u32x4 val = (u32x4){p0[0], p0[1], p1[0], p1[1]};""")

    _emit_pack_a_f16("mxfp4", """
        const u8 * bp = row_p + (u64)(k0 >> 5) * 17u;
        const u32 g4 = (k0 >> 3) & 3u;
        const u32 e8 = bp[0];
        u32x2 wv = *(const wmma_u32x2_u *)(bp + 1u + (g4 & 1u) * 8u);
        u32x4 val;
        if (__builtin_expect(e8 >= 114u && e8 <= 140u, 1)) {
            union { u16 u; f16 f; } hd_; hd_.u = (u16)((e8 - 113u) << 10);
            f16x2 dv = {hd_.f, hd_.f};
            u32x2 a0 = (g4 & 2u) ? w13c_fp4_hi_f16x4_(wv[0], dv) : w13c_fp4_lo_f16x4_(wv[0], dv);
            u32x2 a1 = (g4 & 2u) ? w13c_fp4_hi_f16x4_(wv[1], dv) : w13c_fp4_lo_f16x4_(wv[1], dv);
            val = (u32x4){a0[0], a0[1], a1[0], a1[1]};
        } else {
            f16 dh = (f16) e8m0_half((u8)e8);
            f16x2 dv = {dh, dh};
            u32 sh = (g4 & 2u) ? 4u : 0u;
            u32 w0 = wv[0] >> sh, w1 = wv[1] >> sh;
            val = (u32x4){
                pack_fp4_pair_e_(e8, dv, w0&15u, (w0>>8)&15u), pack_fp4_pair_e_(e8, dv, (w0>>16)&15u, (w0>>24)&15u),
                pack_fp4_pair_e_(e8, dv, w1&15u, (w1>>8)&15u), pack_fp4_pair_e_(e8, dv, (w1>>16)&15u, (w1>>24)&15u)};
        }""")

    _emit_pack_a_f16("iq4_nl", """
        const u8 * bp = row_p + (u64)(k0 >> 5) * 18u;
        const u32 g4 = (k0 >> 3) & 3u;
        f16 dh = *(const f16_u *)bp;
        f16x2 dv = {dh, dh};
        u32x2 wv = *(const wmma_u32x2_u *)(bp + 2u + (g4 & 1u) * 8u);
        u32 sh = (g4 & 2u) ? 4u : 0u;
        u32x2 p0 = wmma_pack_iq4nl4_((wv[0] >> sh) & 0x0f0f0f0fu, dv);
        u32x2 p1 = wmma_pack_iq4nl4_((wv[1] >> sh) & 0x0f0f0f0fu, dv);
        u32x4 val = (u32x4){p0[0], p0[1], p1[0], p1[1]};""")

    _emit_pack_a_f16("iq4_xs", """
        const u8 * bp = row_p + (u64)(k0 >> 8) * 136u;
        const u32 ib = (k0 & 255u) >> 5, g4 = (k0 >> 3) & 3u;
        u32 sh_u = *(const u16_u *)(bp + 2u);
        u32 ls = (((u32)bp[4u + (ib >> 1)] >> (4u * (ib & 1u))) & 15u) | (((sh_u >> (2u * ib)) & 3u) << 4);
        f16 dl = (*(const f16_u *)bp) * (f16)((i32)ls - 32);
        f16x2 dv = {dl, dl};
        u32x2 wv = *(const wmma_u32x2_u *)(bp + 8u + ib * 16u + (g4 & 1u) * 8u);
        u32 sh = (g4 & 2u) ? 4u : 0u;
        u32x2 p0 = wmma_pack_iq4nl4_((wv[0] >> sh) & 0x0f0f0f0fu, dv);
        u32x2 p1 = wmma_pack_iq4nl4_((wv[1] >> sh) & 0x0f0f0f0fu, dv);
        u32x4 val = (u32x4){p0[0], p0[1], p1[0], p1[1]};""")

    _emit_pack_a_f16("nvfp4", """
        const u8 * bp = row_p + (u64)(k0 >> 6) * 36u;
        const u32 off = k0 & 63u, sub = off >> 4;
        f16 dh = ue4m3_to_f16_fast_(bp[sub]);
        f16x2 dv = {dh, dh};
        u32x2 wv = *(const wmma_u32x2_u *)(bp + 4u + sub * 8u);
        u32x2 a0 = (off & 8u) ? w13c_fp4_hi_f16x4_(wv[0], dv) : w13c_fp4_lo_f16x4_(wv[0], dv);
        u32x2 a1 = (off & 8u) ? w13c_fp4_hi_f16x4_(wv[1], dv) : w13c_fp4_lo_f16x4_(wv[1], dv);
        u32x4 val = (u32x4){a0[0], a0[1], a1[0], a1[1]};""")

    _emit_pack_a_f16("tq1_0", """
        const u8 * bp = row_p + (u64)(k0 >> 8) * 54u;
        f16 dh = *(const f16_u *)(bp + 52u);
        const u32 j = k0 & 255u;
        u32x4 val;
        if (j < 240u) {
            const u8 * qp; u32 p3;
            if (j < 160u) { qp = bp + (j & 31u); p3 = pow3_(j >> 5); }
            else { u32 jj = j - 160u; qp = bp + 32u + (jj & 15u); p3 = pow3_(jj >> 4); }
            u32 w0 = *(const u32_u *)qp, w1 = *(const u32_u *)(qp + 4u);
            #define TQ1_V_(B_) ((i8)(((((u32)((u8)((B_)*p3))*3u)>>8)) - 1))
            val = (u32x4){
                pack_f16_mul_i8_(dh, TQ1_V_(w0&255u), TQ1_V_((w0>>8)&255u)),
                pack_f16_mul_i8_(dh, TQ1_V_((w0>>16)&255u), TQ1_V_(w0>>24)),
                pack_f16_mul_i8_(dh, TQ1_V_(w1&255u), TQ1_V_((w1>>8)&255u)),
                pack_f16_mul_i8_(dh, TQ1_V_((w1>>16)&255u), TQ1_V_(w1>>24))};
            #undef TQ1_V_
        } else {
            u32 w = *(const u32_u *)(bp + 48u);
            u32 jj = j - 240u;
            u32 p3a = pow3_(jj >> 2), p3b = pow3_((jj + 4u) >> 2);
            #define TQ1_W_(B_,P_) ((i8)(((((u32)((u8)((B_)*(P_)))*3u)>>8)) - 1))
            val = (u32x4){
                pack_f16_mul_i8_(dh, TQ1_W_(w&255u, p3a), TQ1_W_((w>>8)&255u, p3a)),
                pack_f16_mul_i8_(dh, TQ1_W_((w>>16)&255u, p3a), TQ1_W_(w>>24, p3a)),
                pack_f16_mul_i8_(dh, TQ1_W_(w&255u, p3b), TQ1_W_((w>>8)&255u, p3b)),
                pack_f16_mul_i8_(dh, TQ1_W_((w>>16)&255u, p3b), TQ1_W_(w>>24, p3b))};
            #undef TQ1_W_
        }""")

    _emit_pack_a_f16("iq3_s", """
        const u8 * bp = row_p + (u64)(k0 >> 8) * 110u;
        const u32 off = k0 & 255u, p = off >> 6, sub = (off >> 5) & 1u, l = (off >> 3) & 3u;
        u32 sc = bp[106u + p];
        u32 nib = sub ? (sc >> 4) : (sc & 15u);
        f16 db = (*(const f16_u *)bp) * (f16)(1u + 2u * nib);
        u32 qh = bp[66u + 2u * p + sub];
        u32 sb = bp[74u + (off >> 3)];
        const u8 * lp = bp + 2u + 16u * p + 8u * sub + 2u * l;
        u32 g0 = iq3s_grid[(u32)lp[0] | (((qh >> (2u * l)) & 1u) << 8)];
        u32 g1 = iq3s_grid[(u32)lp[1] | (((qh >> (2u * l + 1u)) & 1u) << 8)];
        #define IQ3S_V_(G_,B_,S_) ((i8)(((S_) ? -(i32)(((G_)>>(B_))&255u) : (i32)(((G_)>>(B_))&255u))))
        u32x4 val = (u32x4){
            pack_f16_mul_i8_(db, IQ3S_V_(g0,0u,sb&1u), IQ3S_V_(g0,8u,sb&2u)),
            pack_f16_mul_i8_(db, IQ3S_V_(g0,16u,sb&4u), IQ3S_V_(g0,24u,sb&8u)),
            pack_f16_mul_i8_(db, IQ3S_V_(g1,0u,sb&16u), IQ3S_V_(g1,8u,sb&32u)),
            pack_f16_mul_i8_(db, IQ3S_V_(g1,16u,sb&64u), IQ3S_V_(g1,24u,sb&128u))};
        #undef IQ3S_V_""")

    _emit_pack_a_f16("iq2_xxs", """
        const u8 * bp = row_p + (u64)(k0 >> 8) * 66u;
        const u32 off = k0 & 255u, ib = off >> 5, l = (off >> 3) & 3u;
        const u8 * base = bp + 2u + 8u * ib;
        u32 aux1 = *(const u32_u *)(base + 4u);
        f16 db = (f16)(fp16_to_f32(*(const u16_u *)bp) * (0.5f + (float)(aux1 >> 28)) * 0.25f);
        u32 signs = ksigns_iq2xs[(aux1 >> (7u * l)) & 127u];
        u64 g = iq2xxs_grid[base[l]];
        u32 g0 = (u32)g, g1 = (u32)(g >> 32);
        #define IQ2_V_(G_,B_,S_) ((i8)((S_) ? -(i32)(((G_)>>(B_))&255u) : (i32)(((G_)>>(B_))&255u)))
        u32x4 val = (u32x4){
            pack_f16_mul_i8_(db, IQ2_V_(g0,0u,signs&1u), IQ2_V_(g0,8u,signs&2u)),
            pack_f16_mul_i8_(db, IQ2_V_(g0,16u,signs&4u), IQ2_V_(g0,24u,signs&8u)),
            pack_f16_mul_i8_(db, IQ2_V_(g1,0u,signs&16u), IQ2_V_(g1,8u,signs&32u)),
            pack_f16_mul_i8_(db, IQ2_V_(g1,16u,signs&64u), IQ2_V_(g1,24u,signs&128u))};
        #undef IQ2_V_""")

    _emit_pack_a_f16("iq1_s", """
        const u8 * bp = row_p + (u64)(k0 >> 8) * 50u;
        const u32 off = k0 & 255u, ib = off >> 5, l = (off >> 3) & 3u;
        u32 qh = *(const u16_u *)(bp + 34u + 2u * ib);
        u32 grid_idx = (u32)bp[2u + 4u * ib + l] | (((qh >> (3u * l)) & 7u) << 8);
        f16 dl = (*(const f16_u *)bp) * (f16)(2u * ((qh >> 12) & 7u) + 1u);
        f16 delta = (qh & 0x8000u) ? (f16)(-0.125f) : (f16)(0.125f);
        f16 off_v = dl * delta;
        f16x2 dlv = {dl, dl}, ov = {off_v, off_v};
        u64 g = iq1s_grid[grid_idx];
        u32 g0 = (u32)g, g1 = (u32)(g >> 32);
        #define IQ1_P_(A_,B_) ({ f16x2 qv = {(f16)(i8)(A_), (f16)(i8)(B_)}; union { f16x2 f; u32 w; } u_; u_.f = dlv * qv + ov; u_.w; })
        u32x4 val = (u32x4){
            IQ1_P_(g0&255u, (g0>>8)&255u), IQ1_P_((g0>>16)&255u, g0>>24),
            IQ1_P_(g1&255u, (g1>>8)&255u), IQ1_P_((g1>>16)&255u, g1>>24)};
        #undef IQ1_P_""")
    pack_a_sw = "\n".join(
        f"        case {qid}u: {{\n{bd}\n            *dp = val;\n        }} break;"
        for qid, bd in pack_a_cases
    )
    out.append(emit_kernel("k_pack_a_generic_to_f16_pad",
        ["const u8 * src", "u8 * dst", "u32 n", "u32 k", "u32 k_pad", "u64 s_nb1", "u64 d_nb1", "u32 atype"],
        f"""
    const u32 col8 = WG_X() * 32u + (LID_X() & 31u);
    const u32 row = WG_Y() * 8u + (LID_X() >> 5);
    const u32 k0 = col8 * 8u;
    if (row >= n || k0 >= k_pad) return;
    u32x4 * dp = (u32x4 *)(dst + (u64) row * d_nb1 + (u64) k0 * 2u);
    if (k0 < k) {{
        const u8 * row_p = src + (u64) row * s_nb1;
        switch (atype) {{
{pack_a_sw}
            default: *dp = wmma_dq8_any_f16_(row_p, k0, k, atype); break;
        }}
    }} else {{
        *dp = (u32x4){{0, 0, 0, 0}};
    }}
"""))

    params = [
        "const u8 * a", "const u8 * b", "u8 * c",
        "u32 n", "u32 m", "u32 k",
        "u32 batch2", "u32 r2", "u32 r3", "u32 n_tiles",
        "u64 a_nb1", "u64 a_nb2", "u64 a_nb3",
        "u64 b_nb1", "u64 b_nb2", "u64 b_nb3",
        "u64 c_nb0", "u64 c_nb1", "u64 c_nb2", "u64 c_nb3",
    ]

    def a_pass_code(tname, BM, stride_r):
        if tname == "f16":
            decl = "u32x4 tmp_a;"
            def load_p(p, kb):
                return f"""
            {{
                const u32 row = m_tile * {BM}u + sr0 + {p * stride_r}u;
                const u32 k0 = {kb} + g8 * 8u;
                if (a_inb) {{
                    tmp_a = *(const u32x4 *)(a_b + (u64) row * a_nb1 + (u64) k0 * 2u);
                }} else {{
                    union {{ u32x4 v; f16 f[8]; }} cv_;
                    const u16 * ap = (const u16 *)(a_b + (u64) row * a_nb1);
                    #pragma unroll
                    for (u32 j = 0u; j < 8u; ++j) {{
                        f16 v = (f16)0.0f;
                        if (row < n && k0 + j < k) {{ union {{ u16 u; f16 f; }} h; h.u = ap[k0 + j]; v = h.f; }}
                        cv_.f[j] = v;
                    }}
                    tmp_a = cv_.v;
                }}
            }}"""
            def pack_p(p, kb, dst_var):
                return f"            {dst_var} = tmp_a;"
            return decl, load_p, pack_p

        if tname == "bf16":
            decl = "u32x4 tmp_a;"
            def load_p(p, kb):
                return f"""
            {{
                const u32 row = m_tile * {BM}u + sr0 + {p * stride_r}u;
                const u32 k0 = {kb} + g8 * 8u;
                if (a_inb) {{
                    tmp_a = *(const u32x4 *)(a_b + (u64) row * a_nb1 + (u64) k0 * 2u);
                }} else {{
                    union {{ u32x4 v; u16 u[8]; }} cv_;
                    const u16 * ap = (const u16 *)(a_b + (u64) row * a_nb1);
                    #pragma unroll
                    for (u32 j = 0u; j < 8u; ++j) cv_.u[j] = (row < n && k0 + j < k) ? ap[k0 + j] : 0u;
                    tmp_a = cv_.v;
                }}
            }}"""
            def pack_p(p, kb, dst_var):
                return f"            {dst_var} = tmp_a;" 
            return decl, load_p, pack_p

        if tname == "f32":
            decl = "f32x4 tmp_a0, tmp_a1;"
            def load_p(p, kb):
                return f"""
            {{
                const u32 row = m_tile * {BM}u + sr0 + {p * stride_r}u;
                const u32 k0 = {kb} + g8 * 8u;
                if (a_inb) {{
                    const float * ap = (const float *)(a_b + (u64) row * a_nb1 + (u64) k0 * 4u);
                    tmp_a0 = *(const f32x4 *)ap;
                    tmp_a1 = *(const f32x4 *)(ap + 4u);
                }} else {{
                    const float * ap = (const float *)(a_b + (u64) row * a_nb1);
                    tmp_a0 = (f32x4){{(row<n&&k0+0u<k)?ap[k0+0u]:0.0f,(row<n&&k0+1u<k)?ap[k0+1u]:0.0f,(row<n&&k0+2u<k)?ap[k0+2u]:0.0f,(row<n&&k0+3u<k)?ap[k0+3u]:0.0f}};
                    tmp_a1 = (f32x4){{(row<n&&k0+4u<k)?ap[k0+4u]:0.0f,(row<n&&k0+5u<k)?ap[k0+5u]:0.0f,(row<n&&k0+6u<k)?ap[k0+6u]:0.0f,(row<n&&k0+7u<k)?ap[k0+7u]:0.0f}};
                }}
            }}"""
            def pack_p(p, kb, dst_var):
                return f"""
            {dst_var} = (u32x4){{
                pack_f16x2_(tmp_a0[0], tmp_a0[1]), pack_f16x2_(tmp_a0[2], tmp_a0[3]),
                pack_f16x2_(tmp_a1[0], tmp_a1[1]), pack_f16x2_(tmp_a1[2], tmp_a1[3])}};"""
            return decl, load_p, pack_p

        if tname == "q8_0":
            decl = "u16 tmp_d; u32x2 tmp_q;"
            def load_p(p, kb):
                return f"""
            {{
                const u32 row = m_tile * {BM}u + sr0 + {p * stride_r}u;
                const u32 k0 = {kb} + g8 * 8u;
                if (a_inb || (row < n && k0 < k)) {{
                    const u32 bi = k0 >> 5;
                    const u32 off = (g8 & 3u) * 8u;
                    const u8 * blkp = a_b + (u64) row * a_nb1 + (u64) bi * 34u;
                    tmp_d = *(const u16_u *)blkp;
                    tmp_q = *(const wmma_u32x2_u *)(blkp + 2u + off);
                }} else {{
                    tmp_d = 0u; tmp_q = (u32x2){{0u, 0u}};
                }}
            }}"""
            def pack_p(p, kb, dst_var):
                return f"""
            {{
                union {{ u16 u; f16 f; }} hd; hd.u = tmp_d;
                f16x2 d2 = {{hd.f, hd.f}};
                u32x2 p0 = w9b_pack_q8_(tmp_q[0], d2), p1 = w9b_pack_q8_(tmp_q[1], d2);
                {dst_var} = (u32x4){{p0[0], p0[1], p1[0], p1[1]}};
            }}"""
            return decl, load_p, pack_p

        if tname == "q4_0":
            decl = "u16 tmp_d; u32x2 tmp_q;"
            def load_p(p, kb):
                return f"""
            {{
                const u32 row = m_tile * {BM}u + sr0 + {p * stride_r}u;
                const u32 k0 = {kb} + g8 * 8u;
                if (a_inb || (row < n && k0 < k)) {{
                    const u32 bi = k0 >> 5;
                    const u32 boff = (g8 & 1u) * 8u;
                    const u8 * blkp = a_b + (u64) row * a_nb1 + (u64) bi * 18u;
                    tmp_d = *(const u16_u *)blkp;
                    tmp_q = *(const wmma_u32x2_u *)(blkp + 2u + boff);
                }} else {{
                    tmp_d = 0u; tmp_q = (u32x2){{0u, 0u}};
                }}
            }}"""
            def pack_p(p, kb, dst_var):
                return f"""
            {{
                union {{ u16 u; f16 f; }} hd; hd.u = tmp_d;
                f16x2 d2 = {{hd.f, hd.f}};
                u32x2 p0 = (g8 & 2u) ? w9b_pack_q4_hi_(tmp_q[0], d2) : w9b_pack_q4_lo_(tmp_q[0], d2);
                u32x2 p1 = (g8 & 2u) ? w9b_pack_q4_hi_(tmp_q[1], d2) : w9b_pack_q4_lo_(tmp_q[1], d2);
                {dst_var} = (u32x4){{p0[0], p0[1], p1[0], p1[1]}};
            }}"""
            return decl, load_p, pack_p

        if tname == "q4_k":
            decl = "u32x4 tmp_hdr; u32x2 tmp_q; bool tmp_ok;"
            def load_p(p, kb):
                return f"""
            {{
                const u32 row = m_tile * {BM}u + sr0 + {p * stride_r}u;
                const u32 k0 = {kb} + g8 * 8u;
                tmp_ok = a_inb || (row < n && k0 < k);
                if (tmp_ok) {{
                    const u32 bi = k0 >> 8;
                    const u32 chunk = (k0 >> 6) & 3u;
                    const u32 boff = (g8 & 3u) * 8u;
                    const u8 * blkp = a_b + (u64) row * a_nb1 + (u64) bi * 144u;
                    tmp_hdr = *(const u32x4_u *)blkp;
                    tmp_q   = *(const wmma_u32x2_u *)(blkp + 16u + chunk * 32u + boff);
                }}
            }}"""
            def pack_p(p, kb, dst_var):
                return f"""
            if (tmp_ok) {{
                const u32 sub = (({kb} >> 5) + (g8 >> 2)) & 7u;
                const u32 sh = (sub & 1u) * 4u;
                u32 sc0, mn0, sc1, mn1;
                wmma_unpack_k4_aos_pair_(tmp_hdr, sub >> 1, &sc0, &mn0, &sc1, &mn1);
                const u32 sc = (sub & 1u) ? sc1 : sc0, mn = (sub & 1u) ? mn1 : mn0;
                union {{ u32 u; f16x2 f; }} dm_; dm_.u = tmp_hdr[0];
                f16 dsc = dm_.f[0] * (f16)(u16)sc, dmn = -dm_.f[1] * (f16)(u16)mn;
                f16x2 dscv = {{dsc, dsc}}, dmnv = {{dmn, dmn}};
                u32 q0 = (tmp_q[0] >> sh) & 0x0f0f0f0fu, q1 = (tmp_q[1] >> sh) & 0x0f0f0f0fu;
                u32x2 p0 = w9b_pack_u8_fma_(q0, dscv, dmnv), p1 = w9b_pack_u8_fma_(q1, dscv, dmnv);
                {dst_var} = (u32x4){{p0[0], p0[1], p1[0], p1[1]}};
            }} else {{ {dst_var} = (u32x4){{0,0,0,0}}; }}"""
            return decl, load_p, pack_p

        if tname == "q5_k":
            decl = "u32x4 tmp_hdr; u32x2 tmp_q, tmp_h; bool tmp_ok;"
            def load_p(p, kb):
                return f"""
            {{
                const u32 row = m_tile * {BM}u + sr0 + {p * stride_r}u;
                const u32 k0 = {kb} + g8 * 8u;
                tmp_ok = a_inb || (row < n && k0 < k);
                if (tmp_ok) {{
                    const u32 bi = k0 >> 8;
                    const u32 chunk = (k0 >> 6) & 3u;
                    const u32 boff = (g8 & 3u) * 8u;
                    const u8 * blkp = a_b + (u64) row * a_nb1 + (u64) bi * 176u;
                    tmp_hdr = *(const u32x4_u *)blkp;
                    tmp_q   = *(const wmma_u32x2_u *)(blkp + 48u + chunk * 32u + boff);
                    tmp_h   = *(const wmma_u32x2_u *)(blkp + 16u + boff);
                }}
            }}"""
            def pack_p(p, kb, dst_var):
                return f"""
            if (tmp_ok) {{
                const u32 sub = (({kb} >> 5) + (g8 >> 2)) & 7u;
                const u32 sh = (sub & 1u) * 4u;
                u32 sc0, mn0, sc1, mn1;
                wmma_unpack_k4_aos_pair_(tmp_hdr, sub >> 1, &sc0, &mn0, &sc1, &mn1);
                const u32 sc = (sub & 1u) ? sc1 : sc0, mm = (sub & 1u) ? mn1 : mn0;
                union {{ u32 u; f16x2 f; }} dm_; dm_.u = tmp_hdr[0];
                f16 dsc = dm_.f[0] * (f16)(u16)sc, dmn = -dm_.f[1] * (f16)(u16)mm;
                f16x2 dscv = {{dsc, dsc}}, dmnv = {{dmn, dmn}};
                u32 q0 = ((tmp_q[0] >> sh) & 0x0f0f0f0fu) | (((tmp_h[0] >> sub) & 0x01010101u) << 4);
                u32 q1 = ((tmp_q[1] >> sh) & 0x0f0f0f0fu) | (((tmp_h[1] >> sub) & 0x01010101u) << 4);
                u32x2 p0 = w9b_pack_u8_fma_(q0, dscv, dmnv), p1 = w9b_pack_u8_fma_(q1, dscv, dmnv);
                {dst_var} = (u32x4){{p0[0], p0[1], p1[0], p1[1]}};
            }} else {{ {dst_var} = (u32x4){{0,0,0,0}}; }}"""
            return decl, load_p, pack_p

        if tname == "q6_k":
            decl = "u16 tmp_d; i8 tmp_s; u32x2 tmp_ql, tmp_qh; bool tmp_ok;"
            def load_p(p, kb):
                return f"""
            {{
                const u32 row = m_tile * {BM}u + sr0 + {p * stride_r}u;
                const u32 k0 = {kb} + g8 * 8u;
                tmp_ok = a_inb || (row < n && k0 < k);
                if (tmp_ok) {{
                    const u32 bi = k0 >> 8;
                    const u32 sub = (k0 >> 5) & 7u;
                    const u32 h = sub >> 2;
                    const u32 seg = sub & 3u;
                    const u32 boff = (g8 & 3u) * 8u;
                    const u32 ql_off = h * 64u + ((seg == 1u || seg == 3u) ? 32u : 0u) + boff;
                    const u32 qh_off = 128u + h * 32u + boff;
                    const u32 s_off = 192u + h * 8u + seg * 2u + ((g8 & 2u) ? 1u : 0u);
                    const u8 * blkp = a_b + (u64) row * a_nb1 + (u64) bi * 210u;
                    tmp_d  = *(const u16_u *)(blkp + 208u);
                    tmp_s  = (i8) blkp[s_off];
                    tmp_ql = *(const wmma_u32x2_u *)(blkp + ql_off);
                    tmp_qh = *(const wmma_u32x2_u *)(blkp + qh_off);
                }}
            }}"""
            def pack_p(p, kb, dst_var):
                return f"""
            if (tmp_ok) {{
                const u32 seg = (({kb} >> 5) + (g8 >> 2)) & 3u;
                const u32 lsh = (seg < 2u) ? 0u : 4u;
                const u32 hsh = 2u * seg;
                union {{ u16 u; f16 f; }} hd; hd.u = tmp_d;
                f16 dsh = hd.f * (f16)tmp_s;
                f16x2 dshv = {{dsh, dsh}}, m32v = {{(f16)-1056.0f, (f16)-1056.0f}};
                u32 q0 = ((tmp_ql[0] >> lsh) & 0x0f0f0f0fu) | (((tmp_qh[0] >> hsh) & 0x03030303u) << 4);
                u32 q1 = ((tmp_ql[1] >> lsh) & 0x0f0f0f0fu) | (((tmp_qh[1] >> hsh) & 0x03030303u) << 4);
                u32x2 p0 = wmma_pack_u8_off_(q0, dshv, m32v), p1 = wmma_pack_u8_off_(q1, dshv, m32v);
                {dst_var} = (u32x4){{p0[0], p0[1], p1[0], p1[1]}};
            }} else {{ {dst_var} = (u32x4){{0,0,0,0}}; }}"""
            return decl, load_p, pack_p

        _, _, blk, nbytes = qmeta(tname)
        blk_shift = blk.bit_length() - 1
        blk_mask = blk - 1
        decl = ""
        def load_p(p, kb):
            return ""
        def pack_p(p, kb, dst_var):
            return f"""
            {{
                const u32 row = m_tile * {BM}u + sr0 + {p * stride_r}u;
                const u32 k0 = {kb} + g8 * 8u;
                if (a_inb || (row < n && k0 < k)) {{
                    const u32 bi = k0 >> {blk_shift};
                    const u32 j0 = k0 & {blk_mask}u;
                    const u8 * blkp = a_b + (u64) row * a_nb1 + (u64) bi * {nbytes}u;
                    {dst_var} = (u32x4){{
                        pack_f16x2_(dq_{tname}(blkp, (i32)(j0+0u)), dq_{tname}(blkp, (i32)(j0+1u))),
                        pack_f16x2_(dq_{tname}(blkp, (i32)(j0+2u)), dq_{tname}(blkp, (i32)(j0+3u))),
                        pack_f16x2_(dq_{tname}(blkp, (i32)(j0+4u)), dq_{tname}(blkp, (i32)(j0+5u))),
                        pack_f16x2_(dq_{tname}(blkp, (i32)(j0+6u)), dq_{tname}(blkp, (i32)(j0+7u)))}};
                }} else {{
                    {dst_var} = (u32x4){{0, 0, 0, 0}};
                }}
            }}"""
        return decl, load_p, pack_p

    # Pre-packed F16 B (zero conversion, single global_load_b128 directly into pb{p}!) for 128 & 64
    def b_f16_pass_code(BN, stride_b, n_passes_b):
        decl = ""
        def load_p(p, kb, dst_var):
            if p >= n_passes_b:
                return ""
            return f"""
            {{
                const u32 tok = n_tile * {BN}u + sr0 + {p * stride_b}u;
                const u32 k0 = {kb} + g8 * 8u;
                if (n_full || tok < m) {{
                    {dst_var} = *(const u32x4 *)(b_b + (u64) tok * b_nb1 + (u64) k0 * 2u);
                }} else {{
                    {dst_var} = (u32x4){{0, 0, 0, 0}};
                }}
            }}"""
        return decl, load_p

    WMMA_TYPES = [t[0] for t in QTYPE_META]
    W14D_REPLACED_WMMA_TYPES = {"q2_k", "tq2_0", "iq2_xxs", "iq2_xs", "iq2_s", "iq3_xxs", "iq3_s", "iq1_s", "iq1_m"}
    blk_map_all = {t[0]: (t[2], t[3]) for t in QTYPE_META}

    # Split raw-load / dequant generator for BK=32 (8 elems/thread, g4 = tid & 3).
    # Keeps raw global loads decoupled from VALU dequant so 100% of VMEM latency hides behind WMMA!
    def bk32_split_a(tname, row_ptr_e, row_idx_e, kb_e, inb_fast, pfx):
        if tname in ("f16", "bf16"):
            if inb_fast:
                ld = f"            u32x4 {pfx}v = *(const u32x4 *)({row_ptr_e} + (u64)(({kb_e}) + g4 * 8u) * 2u);"
                pk = lambda dst: f"            {dst} = {pfx}v;"
                return ld, pk
            ld = f"""            u32x4 {pfx}v = {{0,0,0,0}};
            {{
                const u32 k0_ = ({kb_e}) + g4 * 8u;
                if ({row_idx_e} < n && k0_ + 8u <= k) {{
                    {pfx}v = *(const u32x4_u *)({row_ptr_e} + (u64)k0_ * 2u);
                }} else if ({row_idx_e} < n && k0_ < k) {{
                    const u8 * rp_ = ({row_ptr_e});
                    u16 t_[8];
                    #pragma unroll
                    for (u32 j_ = 0u; j_ < 8u; ++j_) t_[j_] = (k0_ + j_ < k) ? *(const u16_u *)(rp_ + (u64)(k0_ + j_) * 2u) : (u16)0u;
                    {pfx}v = (u32x4){{(u32)t_[0]|((u32)t_[1]<<16),(u32)t_[2]|((u32)t_[3]<<16),(u32)t_[4]|((u32)t_[5]<<16),(u32)t_[6]|((u32)t_[7]<<16)}};
                }}
            }}"""
            pk = lambda dst: f"            {dst} = {pfx}v;"
            return ld, pk
        if tname == "f32":
            if inb_fast:
                ld = f"""            const float * {pfx}fp = (const float *)({row_ptr_e} + (u64)(({kb_e}) + g4 * 8u) * 4u);
            f32x4 {pfx}0 = *(const f32x4 *){pfx}fp;
            f32x4 {pfx}1 = *(const f32x4 *)({pfx}fp + 4u);"""
                pk = lambda dst: f"            {dst} = (u32x4){{pack_f16x2_({pfx}0[0],{pfx}0[1]),pack_f16x2_({pfx}0[2],{pfx}0[3]),pack_f16x2_({pfx}1[0],{pfx}1[1]),pack_f16x2_({pfx}1[2],{pfx}1[3])}};"
                return ld, pk
            ld = f"""            f32x4 {pfx}0 = {{0,0,0,0}}, {pfx}1 = {{0,0,0,0}};
            {{
                const u32 k0_ = ({kb_e}) + g4 * 8u;
                if ({row_idx_e} < n && k0_ + 8u <= k) {{
                    const float * fp_ = (const float *)({row_ptr_e} + (u64)k0_ * 4u);
                    {pfx}0 = *(const f32x4_u *)fp_;
                    {pfx}1 = *(const f32x4_u *)(fp_ + 4u);
                }} else if ({row_idx_e} < n && k0_ < k) {{
                    const float * fp_ = (const float *)({row_ptr_e});
                    float f_[8];
                    #pragma unroll
                    for (u32 j_ = 0u; j_ < 8u; ++j_) f_[j_] = (k0_ + j_ < k) ? fp_[k0_ + j_] : 0.0f;
                    {pfx}0 = (f32x4){{f_[0],f_[1],f_[2],f_[3]}};
                    {pfx}1 = (f32x4){{f_[4],f_[5],f_[6],f_[7]}};
                }}
            }}"""
            pk = lambda dst: f"            {dst} = (u32x4){{pack_f16x2_({pfx}0[0],{pfx}0[1]),pack_f16x2_({pfx}0[2],{pfx}0[3]),pack_f16x2_({pfx}1[0],{pfx}1[1]),pack_f16x2_({pfx}1[2],{pfx}1[3])}};"
            return ld, pk
        if tname == "q8_0":
            if inb_fast:
                ld = f"""            const u8 * {pfx}bp = ({row_ptr_e}) + (u64)(({kb_e}) >> 5) * 34u;
            u16 {pfx}d = *(const u16_u *){pfx}bp;
            u32x2 {pfx}q = *(const wmma_u32x2_u *)({pfx}bp + 2u + g4 * 8u);"""
            else:
                ld = f"""            u16 {pfx}d = 0u; u32x2 {pfx}q = {{0u, 0u}};
            if ({row_idx_e} < n && ({kb_e}) < k) {{
                const u8 * bp_ = ({row_ptr_e}) + (u64)(({kb_e}) >> 5) * 34u;
                {pfx}d = *(const u16_u *)bp_;
                {pfx}q = *(const wmma_u32x2_u *)(bp_ + 2u + g4 * 8u);
            }}"""
            pk = lambda dst: f"""            {{
                union {{ u16 u; f16 f; }} hd_; hd_.u = {pfx}d;
                f16x2 d2_ = {{hd_.f, hd_.f}};
                u32x2 p0_ = w9b_pack_q8_({pfx}q[0], d2_), p1_ = w9b_pack_q8_({pfx}q[1], d2_);
                {dst} = (u32x4){{p0_[0], p0_[1], p1_[0], p1_[1]}};
            }}"""
            return ld, pk
        if tname == "q4_0":
            if inb_fast:
                ld = f"""            const u8 * {pfx}bp = ({row_ptr_e}) + (u64)(({kb_e}) >> 5) * 18u;
            u16 {pfx}d = *(const u16_u *){pfx}bp;
            u32x2 {pfx}w = *(const wmma_u32x2_u *)({pfx}bp + 2u + (g4 & 1u) * 8u);"""
            else:
                ld = f"""            u16 {pfx}d = 0u; u32x2 {pfx}w = {{0u, 0u}};
            if ({row_idx_e} < n && ({kb_e}) < k) {{
                const u8 * bp_ = ({row_ptr_e}) + (u64)(({kb_e}) >> 5) * 18u;
                {pfx}d = *(const u16_u *)bp_;
                {pfx}w = *(const wmma_u32x2_u *)(bp_ + 2u + (g4 & 1u) * 8u);
            }}"""
            pk = lambda dst: f"""            {{
                union {{ u16 u; f16 f; }} hd_; hd_.u = {pfx}d;
                f16x2 d2_ = {{hd_.f, hd_.f}};
                u32x2 p0_ = (g4 & 2u) ? w9b_pack_q4_hi_({pfx}w[0], d2_) : w9b_pack_q4_lo_({pfx}w[0], d2_);
                u32x2 p1_ = (g4 & 2u) ? w9b_pack_q4_hi_({pfx}w[1], d2_) : w9b_pack_q4_lo_({pfx}w[1], d2_);
                {dst} = (u32x4){{p0_[0], p0_[1], p1_[0], p1_[1]}};
            }}"""
            return ld, pk
        if tname == "q4_1":
            if inb_fast:
                ld = f"""            const u8 * {pfx}bp = ({row_ptr_e}) + (u64)(({kb_e}) >> 5) * 20u;
            u32 {pfx}dm = *(const u32_u *){pfx}bp;
            u32x2 {pfx}w = *(const wmma_u32x2_u *)({pfx}bp + 4u + (g4 & 1u) * 8u);"""
            else:
                ld = f"""            u32 {pfx}dm = 0u; u32x2 {pfx}w = {{0u, 0u}};
            if ({row_idx_e} < n && ({kb_e}) < k) {{
                const u8 * bp_ = ({row_ptr_e}) + (u64)(({kb_e}) >> 5) * 20u;
                {pfx}dm = *(const u32_u *)bp_;
                {pfx}w  = *(const wmma_u32x2_u *)(bp_ + 4u + (g4 & 1u) * 8u);
            }}"""
            pk = lambda dst: f"""            {{
                union {{ u32 u; f16x2 f; }} dm_; dm_.u = {pfx}dm;
                f16x2 dv_ = {{dm_.f[0], dm_.f[0]}}, mv_ = {{dm_.f[1], dm_.f[1]}};
                u32 sh_ = (g4 & 2u) ? 4u : 0u;
                u32x2 p0_ = w9b_pack_u8_fma_(({pfx}w[0] >> sh_) & 0x0f0f0f0fu, dv_, mv_);
                u32x2 p1_ = w9b_pack_u8_fma_(({pfx}w[1] >> sh_) & 0x0f0f0f0fu, dv_, mv_);
                {dst} = (u32x4){{p0_[0], p0_[1], p1_[0], p1_[1]}};
            }}"""
            return ld, pk
        if tname == "q5_0":
            if inb_fast:
                ld = f"""            const u8 * {pfx}bp = ({row_ptr_e}) + (u64)(({kb_e}) >> 5) * 22u;
            u16 {pfx}d = *(const u16_u *){pfx}bp;
            u32 {pfx}qh = *(const u32_u *)({pfx}bp + 2u);
            u32x2 {pfx}w = *(const wmma_u32x2_u *)({pfx}bp + 6u + (g4 & 1u) * 8u);"""
            else:
                ld = f"""            u16 {pfx}d = 0u; u32 {pfx}qh = 0u; u32x2 {pfx}w = {{0u, 0u}};
            if ({row_idx_e} < n && ({kb_e}) < k) {{
                const u8 * bp_ = ({row_ptr_e}) + (u64)(({kb_e}) >> 5) * 22u;
                {pfx}d  = *(const u16_u *)bp_;
                {pfx}qh = *(const u32_u *)(bp_ + 2u);
                {pfx}w  = *(const wmma_u32x2_u *)(bp_ + 6u + (g4 & 1u) * 8u);
            }}"""
            pk = lambda dst: f"""            {{
                union {{ u16 u; f16 f; }} hd_; hd_.u = {pfx}d;
                f16x2 d2_ = {{hd_.f, hd_.f}}, off_ = {{(f16)-1040.0f, (f16)-1040.0f}};
                u32 qh_ = {pfx}qh >> (g4 * 8u);
                u32 sh_ = (g4 & 2u) ? 4u : 0u;
                u32 q0_ = (({pfx}w[0] >> sh_) & 0x0f0f0f0fu) | (((qh_ & 15u) * 0x02040810u) & 0x10101010u);
                u32 q1_ = (({pfx}w[1] >> sh_) & 0x0f0f0f0fu) | ((((qh_ >> 4) & 15u) * 0x02040810u) & 0x10101010u);
                u32x2 p0_ = wmma_pack_u8_off_(q0_, d2_, off_), p1_ = wmma_pack_u8_off_(q1_, d2_, off_);
                {dst} = (u32x4){{p0_[0], p0_[1], p1_[0], p1_[1]}};
            }}"""
            return ld, pk
        if tname == "q5_1":
            if inb_fast:
                ld = f"""            const u8 * {pfx}bp = ({row_ptr_e}) + (u64)(({kb_e}) >> 5) * 24u;
            u32x2 {pfx}hdr = *(const wmma_u32x2_u *){pfx}bp;
            u32x2 {pfx}w = *(const wmma_u32x2_u *)({pfx}bp + 8u + (g4 & 1u) * 8u);"""
            else:
                ld = f"""            u32x2 {pfx}hdr = {{0u, 0u}}, {pfx}w = {{0u, 0u}};
            if ({row_idx_e} < n && ({kb_e}) < k) {{
                const u8 * bp_ = ({row_ptr_e}) + (u64)(({kb_e}) >> 5) * 24u;
                {pfx}hdr = *(const wmma_u32x2_u *)bp_;
                {pfx}w   = *(const wmma_u32x2_u *)(bp_ + 8u + (g4 & 1u) * 8u);
            }}"""
            pk = lambda dst: f"""            {{
                union {{ u32 u; f16x2 f; }} dm_; dm_.u = {pfx}hdr[0];
                f16x2 dv_ = {{dm_.f[0], dm_.f[0]}}, mv_ = {{dm_.f[1], dm_.f[1]}};
                u32 qh_ = {pfx}hdr[1] >> (g4 * 8u);
                u32 sh_ = (g4 & 2u) ? 4u : 0u;
                u32 q0_ = (({pfx}w[0] >> sh_) & 0x0f0f0f0fu) | (((qh_ & 15u) * 0x02040810u) & 0x10101010u);
                u32 q1_ = (({pfx}w[1] >> sh_) & 0x0f0f0f0fu) | ((((qh_ >> 4) & 15u) * 0x02040810u) & 0x10101010u);
                u32x2 p0_ = w9b_pack_u8_fma_(q0_, dv_, mv_), p1_ = w9b_pack_u8_fma_(q1_, dv_, mv_);
                {dst} = (u32x4){{p0_[0], p0_[1], p1_[0], p1_[1]}};
            }}"""
            return ld, pk
        if tname == "q4_k":
            if inb_fast:
                ld = f"""            const u32 {pfx}kb = ({kb_e});
            const u8 * {pfx}bp = ({row_ptr_e}) + (u64)({pfx}kb >> 8) * 144u;
            u32x4 {pfx}hdr = *(const u32x4_u *){pfx}bp;
            u32x2 {pfx}w   = *(const wmma_u32x2_u *)({pfx}bp + 16u + (({pfx}kb >> 6) & 3u) * 32u + g4 * 8u);"""
            else:
                ld = f"""            const u32 {pfx}kb = ({kb_e});
            u32x4 {pfx}hdr = {{0,0,0,0}}; u32x2 {pfx}w = {{0u, 0u}};
            const bool {pfx}ok = ({row_idx_e} < n && {pfx}kb < k);
            if ({pfx}ok) {{
                const u8 * bp_ = ({row_ptr_e}) + (u64)({pfx}kb >> 8) * 144u;
                {pfx}hdr = *(const u32x4_u *)bp_;
                {pfx}w   = *(const wmma_u32x2_u *)(bp_ + 16u + (({pfx}kb >> 6) & 3u) * 32u + g4 * 8u);
            }}"""
            def pk(dst):
                inner = f"""                const u32 is_ = ({pfx}kb >> 5) & 7u, sh_ = (is_ & 1u) * 4u;
                u32 sc0_, mn0_, sc1_, mn1_;
                wmma_unpack_k4_aos_pair_({pfx}hdr, is_ >> 1, &sc0_, &mn0_, &sc1_, &mn1_);
                const u32 sc_ = (is_ & 1u) ? sc1_ : sc0_, mn_ = (is_ & 1u) ? mn1_ : mn0_;
                union {{ u32 u; f16x2 f; }} dm_; dm_.u = {pfx}hdr[0];
                f16 dsc_ = dm_.f[0] * (f16)(u16)sc_, dmn_ = -dm_.f[1] * (f16)(u16)mn_;
                f16x2 dscv_ = {{dsc_, dsc_}}, dmnv_ = {{dmn_, dmn_}};
                u32x2 p0_ = w9b_pack_u8_fma_(({pfx}w[0] >> sh_) & 0x0f0f0f0fu, dscv_, dmnv_);
                u32x2 p1_ = w9b_pack_u8_fma_(({pfx}w[1] >> sh_) & 0x0f0f0f0fu, dscv_, dmnv_);
                {dst} = (u32x4){{p0_[0], p0_[1], p1_[0], p1_[1]}};"""
                return f"            {{\n{inner}\n            }}" if inb_fast else f"            if ({pfx}ok) {{\n{inner}\n            }} else {{ {dst} = (u32x4){{0,0,0,0}}; }}"
            return ld, pk
        if tname == "q5_k":
            if inb_fast:
                ld = f"""            const u32 {pfx}kb = ({kb_e});
            const u8 * {pfx}bp = ({row_ptr_e}) + (u64)({pfx}kb >> 8) * 176u;
            u32x4 {pfx}hdr = *(const u32x4_u *){pfx}bp;
            u32x2 {pfx}w   = *(const wmma_u32x2_u *)({pfx}bp + 48u + (({pfx}kb >> 6) & 3u) * 32u + g4 * 8u);
            u32x2 {pfx}h   = *(const wmma_u32x2_u *)({pfx}bp + 16u + g4 * 8u);"""
            else:
                ld = f"""            const u32 {pfx}kb = ({kb_e});
            u32x4 {pfx}hdr = {{0,0,0,0}}; u32x2 {pfx}w = {{0u, 0u}}, {pfx}h = {{0u, 0u}};
            const bool {pfx}ok = ({row_idx_e} < n && {pfx}kb < k);
            if ({pfx}ok) {{
                const u8 * bp_ = ({row_ptr_e}) + (u64)({pfx}kb >> 8) * 176u;
                {pfx}hdr = *(const u32x4_u *)bp_;
                {pfx}w   = *(const wmma_u32x2_u *)(bp_ + 48u + (({pfx}kb >> 6) & 3u) * 32u + g4 * 8u);
                {pfx}h   = *(const wmma_u32x2_u *)(bp_ + 16u + g4 * 8u);
            }}"""
            def pk(dst):
                inner = f"""                const u32 sbi_ = ({pfx}kb >> 5) & 7u, sh_ = (sbi_ & 1u) * 4u;
                u32 sc0_, mn0_, sc1_, mn1_;
                wmma_unpack_k4_aos_pair_({pfx}hdr, sbi_ >> 1, &sc0_, &mn0_, &sc1_, &mn1_);
                const u32 sc_ = (sbi_ & 1u) ? sc1_ : sc0_, mm_ = (sbi_ & 1u) ? mn1_ : mn0_;
                union {{ u32 u; f16x2 f; }} dm_; dm_.u = {pfx}hdr[0];
                f16 dsc_ = dm_.f[0] * (f16)(u16)sc_, dmn_ = -dm_.f[1] * (f16)(u16)mm_;
                f16x2 dscv_ = {{dsc_, dsc_}}, dmnv_ = {{dmn_, dmn_}};
                u32 q0_ = (({pfx}w[0] >> sh_) & 0x0f0f0f0fu) | ((({pfx}h[0] >> sbi_) & 0x01010101u) << 4);
                u32 q1_ = (({pfx}w[1] >> sh_) & 0x0f0f0f0fu) | ((({pfx}h[1] >> sbi_) & 0x01010101u) << 4);
                u32x2 p0_ = w9b_pack_u8_fma_(q0_, dscv_, dmnv_), p1_ = w9b_pack_u8_fma_(q1_, dscv_, dmnv_);
                {dst} = (u32x4){{p0_[0], p0_[1], p1_[0], p1_[1]}};"""
                return f"            {{\n{inner}\n            }}" if inb_fast else f"            if ({pfx}ok) {{\n{inner}\n            }} else {{ {dst} = (u32x4){{0,0,0,0}}; }}"
            return ld, pk
        if tname == "q6_k":
            if inb_fast:
                ld = f"""            const u32 {pfx}kb = ({kb_e});
            const u32 {pfx}h = ({pfx}kb >> 7) & 1u, {pfx}qi = ({pfx}kb >> 5) & 3u;
            const u8 * {pfx}bp = ({row_ptr_e}) + (u64)({pfx}kb >> 8) * 210u;
            u16 {pfx}d  = *(const u16_u *)({pfx}bp + 208u);
            i8  {pfx}sc = (i8){pfx}bp[192u + (({pfx}kb >> 4) & 14u) + (g4 >> 1)];
            u32x2 {pfx}ql = *(const wmma_u32x2_u *)({pfx}bp + {pfx}h * 64u + (({pfx}qi & 1u) ? 32u : 0u) + g4 * 8u);
            u32x2 {pfx}qh = *(const wmma_u32x2_u *)({pfx}bp + 128u + {pfx}h * 32u + g4 * 8u);"""
            else:
                ld = f"""            const u32 {pfx}kb = ({kb_e});
            const u32 {pfx}h = ({pfx}kb >> 7) & 1u, {pfx}qi = ({pfx}kb >> 5) & 3u;
            u16 {pfx}d = 0u; i8 {pfx}sc = 0; u32x2 {pfx}ql = {{0u, 0u}}, {pfx}qh = {{0u, 0u}};
            if ({row_idx_e} < n && {pfx}kb < k) {{
                const u8 * bp_ = ({row_ptr_e}) + (u64)({pfx}kb >> 8) * 210u;
                {pfx}d  = *(const u16_u *)(bp_ + 208u);
                {pfx}sc = (i8)bp_[192u + (({pfx}kb >> 4) & 14u) + (g4 >> 1)];
                {pfx}ql = *(const wmma_u32x2_u *)(bp_ + {pfx}h * 64u + (({pfx}qi & 1u) ? 32u : 0u) + g4 * 8u);
                {pfx}qh = *(const wmma_u32x2_u *)(bp_ + 128u + {pfx}h * 32u + g4 * 8u);
            }}"""
            pk = lambda dst: f"""            {{
                union {{ u16 u; f16 f; }} hd_; hd_.u = {pfx}d;
                f16 dsh_ = hd_.f * (f16){pfx}sc;
                f16x2 dshv_ = {{dsh_, dsh_}}, m32v_ = {{(f16)-1056.0f, (f16)-1056.0f}};
                const u32 lsh_ = ({pfx}qi >= 2u) ? 4u : 0u, hsh_ = {pfx}qi * 2u;
                u32 q0_ = (({pfx}ql[0] >> lsh_) & 0x0f0f0f0fu) | ((({pfx}qh[0] >> hsh_) & 0x03030303u) << 4);
                u32 q1_ = (({pfx}ql[1] >> lsh_) & 0x0f0f0f0fu) | ((({pfx}qh[1] >> hsh_) & 0x03030303u) << 4);
                u32x2 p0_ = wmma_pack_u8_off_(q0_, dshv_, m32v_), p1_ = wmma_pack_u8_off_(q1_, dshv_, m32v_);
                {dst} = (u32x4){{p0_[0], p0_[1], p1_[0], p1_[1]}};
            }}"""
            return ld, pk
        if tname == "q3_k":
            if inb_fast:
                ld = f"""            const u32 {pfx}kb = ({kb_e});
            const u32 {pfx}h = ({pfx}kb >> 7) & 1u, {pfx}j4 = ({pfx}kb >> 5) & 3u, {pfx}g = (({pfx}kb >> 4) & 14u) + (g4 >> 1);
            const u8 * {pfx}bp = ({row_ptr_e}) + (u64)({pfx}kb >> 8) * 110u;
            u16 {pfx}d   = *(const u16_u *)({pfx}bp + 108u);
            u8  {pfx}slo = {pfx}bp[96u + (({pfx}g < 8u) ? {pfx}g : ({pfx}g - 8u))];
            u8  {pfx}shi = {pfx}bp[104u + ({pfx}g & 3u)];
            u32x2 {pfx}q = *(const wmma_u32x2_u *)({pfx}bp + 32u + {pfx}h * 32u + g4 * 8u);
            u32x2 {pfx}m = *(const wmma_u32x2_u *)({pfx}bp + g4 * 8u);"""
            else:
                ld = f"""            const u32 {pfx}kb = ({kb_e});
            const u32 {pfx}h = ({pfx}kb >> 7) & 1u, {pfx}j4 = ({pfx}kb >> 5) & 3u, {pfx}g = (({pfx}kb >> 4) & 14u) + (g4 >> 1);
            u16 {pfx}d = 0u; u8 {pfx}slo = 0u, {pfx}shi = 0u; u32x2 {pfx}q = {{0u, 0u}}, {pfx}m = {{0u, 0u}};
            if ({row_idx_e} < n && {pfx}kb < k) {{
                const u8 * bp_ = ({row_ptr_e}) + (u64)({pfx}kb >> 8) * 110u;
                {pfx}d   = *(const u16_u *)(bp_ + 108u);
                {pfx}slo = bp_[96u + (({pfx}g < 8u) ? {pfx}g : ({pfx}g - 8u))];
                {pfx}shi = bp_[104u + ({pfx}g & 3u)];
                {pfx}q   = *(const wmma_u32x2_u *)(bp_ + 32u + {pfx}h * 32u + g4 * 8u);
                {pfx}m   = *(const wmma_u32x2_u *)(bp_ + g4 * 8u);
            }}"""
            pk = lambda dst: f"""            {{
                u32 sc_lo_ = ({pfx}g < 8u) ? ((u32){pfx}slo & 15u) : ((u32){pfx}slo >> 4);
                u32 sc_hi_ = ((u32){pfx}shi >> (2u * ({pfx}g >> 2))) & 3u;
                i32 sc_ = (i32)(sc_lo_ | (sc_hi_ << 4)) - 32;
                union {{ u16 u; f16 f; }} hd_; hd_.u = {pfx}d;
                f16 dsh_ = hd_.f * (f16)sc_;
                f16x2 dshv_ = {{dsh_, dsh_}}, m4v_ = {{(f16)-1028.0f, (f16)-1028.0f}};
                const u32 qsh_ = 2u * {pfx}j4, hsh_ = {pfx}h * 4u + {pfx}j4;
                u32 u0_ = (({pfx}q[0] >> qsh_) & 0x03030303u) | ((({pfx}m[0] >> hsh_) & 0x01010101u) << 2);
                u32 u1_ = (({pfx}q[1] >> qsh_) & 0x03030303u) | ((({pfx}m[1] >> hsh_) & 0x01010101u) << 2);
                u32x2 p0_ = wmma_pack_u8_off_(u0_, dshv_, m4v_), p1_ = wmma_pack_u8_off_(u1_, dshv_, m4v_);
                {dst} = (u32x4){{p0_[0], p0_[1], p1_[0], p1_[1]}};
            }}"""
            return ld, pk
        if tname == "mxfp4":
            if inb_fast:
                ld = f"""            const u8 * {pfx}bp = ({row_ptr_e}) + (u64)(({kb_e}) >> 5) * 17u;
            u32 {pfx}e8 = (u32){pfx}bp[0];
            u32x2 {pfx}w = *(const wmma_u32x2_u *)({pfx}bp + 1u + (g4 & 1u) * 8u);"""
            else:
                ld = f"""            u32 {pfx}e8 = 0u; u32x2 {pfx}w = {{0u, 0u}};
            const bool {pfx}ok = ({row_idx_e} < n && ({kb_e}) < k);
            if ({pfx}ok) {{
                const u8 * bp_ = ({row_ptr_e}) + (u64)(({kb_e}) >> 5) * 17u;
                {pfx}e8 = (u32)bp_[0];
                {pfx}w  = *(const wmma_u32x2_u *)(bp_ + 1u + (g4 & 1u) * 8u);
            }}"""
            def pk(dst):
                inner = f"""                if (__builtin_expect({pfx}e8 >= 114u && {pfx}e8 <= 140u, 1)) {{
                    union {{ u16 u; f16 f; }} hd_; hd_.u = (u16)(({pfx}e8 - 113u) << 10);
                    f16x2 dv_ = {{hd_.f, hd_.f}};
                    u32x2 a0_ = (g4 & 2u) ? w13c_fp4_hi_f16x4_({pfx}w[0], dv_) : w13c_fp4_lo_f16x4_({pfx}w[0], dv_);
                    u32x2 a1_ = (g4 & 2u) ? w13c_fp4_hi_f16x4_({pfx}w[1], dv_) : w13c_fp4_lo_f16x4_({pfx}w[1], dv_);
                    {dst} = (u32x4){{a0_[0], a0_[1], a1_[0], a1_[1]}};
                }} else {{
                    f16 dh_ = (f16) e8m0_half((u8){pfx}e8);
                    f16x2 dv_ = {{dh_, dh_}};
                    u32 sh_ = (g4 & 2u) ? 4u : 0u;
                    u32 w0_ = {pfx}w[0] >> sh_, w1_ = {pfx}w[1] >> sh_;
                    {dst} = (u32x4){{
                        pack_fp4_pair_e_({pfx}e8, dv_, w0_&15u, (w0_>>8)&15u), pack_fp4_pair_e_({pfx}e8, dv_, (w0_>>16)&15u, (w0_>>24)&15u),
                        pack_fp4_pair_e_({pfx}e8, dv_, w1_&15u, (w1_>>8)&15u), pack_fp4_pair_e_({pfx}e8, dv_, (w1_>>16)&15u, (w1_>>24)&15u)}};
                }}"""
                return f"            {{\n{inner}\n            }}" if inb_fast else f"            if ({pfx}ok) {{\n{inner}\n            }} else {{ {dst} = (u32x4){{0,0,0,0}}; }}"
            return ld, pk
        if tname == "iq4_nl":
            if inb_fast:
                ld = f"""            const u8 * {pfx}bp = ({row_ptr_e}) + (u64)(({kb_e}) >> 5) * 18u;
            u16 {pfx}d = *(const u16_u *){pfx}bp;
            u32x2 {pfx}w = *(const wmma_u32x2_u *)({pfx}bp + 2u + (g4 & 1u) * 8u);"""
            else:
                ld = f"""            u16 {pfx}d = 0u; u32x2 {pfx}w = {{0u, 0u}};
            if ({row_idx_e} < n && ({kb_e}) < k) {{
                const u8 * bp_ = ({row_ptr_e}) + (u64)(({kb_e}) >> 5) * 18u;
                {pfx}d = *(const u16_u *)bp_;
                {pfx}w = *(const wmma_u32x2_u *)(bp_ + 2u + (g4 & 1u) * 8u);
            }}"""
            pk = lambda dst: f"""            {{
                union {{ u16 u; f16 f; }} hd_; hd_.u = {pfx}d;
                f16x2 dv_ = {{hd_.f, hd_.f}};
                u32 sh_ = (g4 & 2u) ? 4u : 0u;
                u32x2 p0_ = wmma_pack_iq4nl4_(({pfx}w[0] >> sh_) & 0x0f0f0f0fu, dv_);
                u32x2 p1_ = wmma_pack_iq4nl4_(({pfx}w[1] >> sh_) & 0x0f0f0f0fu, dv_);
                {dst} = (u32x4){{p0_[0], p0_[1], p1_[0], p1_[1]}};
            }}"""
            return ld, pk
        if tname == "iq4_xs":
            if inb_fast:
                ld = f"""            const u32 {pfx}kb = ({kb_e}), {pfx}ib = ({pfx}kb >> 5) & 7u;
            const u8 * {pfx}bp = ({row_ptr_e}) + (u64)({pfx}kb >> 8) * 136u;
            u32 {pfx}dh = *(const u32_u *){pfx}bp;
            u8  {pfx}lb = {pfx}bp[4u + ({pfx}ib >> 1)];
            u32x2 {pfx}w = *(const wmma_u32x2_u *)({pfx}bp + 8u + {pfx}ib * 16u + (g4 & 1u) * 8u);"""
            else:
                ld = f"""            const u32 {pfx}kb = ({kb_e}), {pfx}ib = ({pfx}kb >> 5) & 7u;
            u32 {pfx}dh = 0u; u8 {pfx}lb = 0u; u32x2 {pfx}w = {{0u, 0u}};
            if ({row_idx_e} < n && {pfx}kb < k) {{
                const u8 * bp_ = ({row_ptr_e}) + (u64)({pfx}kb >> 8) * 136u;
                {pfx}dh = *(const u32_u *)bp_;
                {pfx}lb = bp_[4u + ({pfx}ib >> 1)];
                {pfx}w  = *(const wmma_u32x2_u *)(bp_ + 8u + {pfx}ib * 16u + (g4 & 1u) * 8u);
            }}"""
            pk = lambda dst: f"""            {{
                u32 ls_ = (((u32){pfx}lb >> (4u * ({pfx}ib & 1u))) & 15u) | (((({pfx}dh >> 16) >> (2u * {pfx}ib)) & 3u) << 4);
                union {{ u16 u; f16 f; }} hd_; hd_.u = (u16){pfx}dh;
                f16 dl_ = hd_.f * (f16)((i32)ls_ - 32);
                f16x2 dv_ = {{dl_, dl_}};
                u32 sh_ = (g4 & 2u) ? 4u : 0u;
                u32x2 p0_ = wmma_pack_iq4nl4_(({pfx}w[0] >> sh_) & 0x0f0f0f0fu, dv_);
                u32x2 p1_ = wmma_pack_iq4nl4_(({pfx}w[1] >> sh_) & 0x0f0f0f0fu, dv_);
                {dst} = (u32x4){{p0_[0], p0_[1], p1_[0], p1_[1]}};
            }}"""
            return ld, pk
        if tname == "f8_e4m3":
            if inb_fast:
                ld = f"            u32x2 {pfx}w = *(const wmma_u32x2_u *)(({row_ptr_e}) + (u64)(({kb_e}) + g4 * 8u));"
            else:
                ld = f"""            u32x2 {pfx}w = {{0u, 0u}};
            if ({row_idx_e} < n && ({kb_e}) + g4 * 8u < k) {{
                {pfx}w = *(const wmma_u32x2_u *)(({row_ptr_e}) + (u64)(({kb_e}) + g4 * 8u));
            }}"""
            pk = lambda dst: f"""            {{
                u32 w0_ = {pfx}w[0], w1_ = {pfx}w[1];
                {dst} = (u32x4){{
                    f8_e4m3_to_h16_fast_(w0_ & 255u) | (f8_e4m3_to_h16_fast_((w0_ >> 8) & 255u) << 16),
                    f8_e4m3_to_h16_fast_((w0_ >> 16) & 255u) | (f8_e4m3_to_h16_fast_(w0_ >> 24) << 16),
                    f8_e4m3_to_h16_fast_(w1_ & 255u) | (f8_e4m3_to_h16_fast_((w1_ >> 8) & 255u) << 16),
                    f8_e4m3_to_h16_fast_((w1_ >> 16) & 255u) | (f8_e4m3_to_h16_fast_(w1_ >> 24) << 16)}};
            }}"""
            return ld, pk
        if tname == "nvfp4":
            if inb_fast:
                ld = f"""            const u32 {pfx}k0 = ({kb_e}) + g4 * 8u, {pfx}sub = ({pfx}k0 & 63u) >> 4;
            const u8 * {pfx}bp = ({row_ptr_e}) + (u64)({pfx}k0 >> 6) * 36u;
            u32 {pfx}sc = (u32){pfx}bp[{pfx}sub];
            u32x2 {pfx}w = *(const wmma_u32x2_u *)({pfx}bp + 4u + {pfx}sub * 8u);"""
            else:
                ld = f"""            const u32 {pfx}k0 = ({kb_e}) + g4 * 8u, {pfx}sub = ({pfx}k0 & 63u) >> 4;
            u32 {pfx}sc = 0u; u32x2 {pfx}w = {{0u, 0u}};
            const bool {pfx}ok = ({row_idx_e} < n && {pfx}k0 < k);
            if ({pfx}ok) {{
                const u8 * bp_ = ({row_ptr_e}) + (u64)({pfx}k0 >> 6) * 36u;
                {pfx}sc = (u32)bp_[{pfx}sub];
                {pfx}w  = *(const wmma_u32x2_u *)(bp_ + 4u + {pfx}sub * 8u);
            }}"""
            def pk(dst):
                inner = f"""                f16 dh_ = ue4m3_to_f16_fast_({pfx}sc);
                f16x2 dv_ = {{dh_, dh_}};
                u32x2 a0_ = ({pfx}k0 & 8u) ? w13c_fp4_hi_f16x4_({pfx}w[0], dv_) : w13c_fp4_lo_f16x4_({pfx}w[0], dv_);
                u32x2 a1_ = ({pfx}k0 & 8u) ? w13c_fp4_hi_f16x4_({pfx}w[1], dv_) : w13c_fp4_lo_f16x4_({pfx}w[1], dv_);
                {dst} = (u32x4){{a0_[0], a0_[1], a1_[0], a1_[1]}};"""
                return f"            {{\n{inner}\n            }}" if inb_fast else f"            if ({pfx}ok) {{\n{inner}\n            }} else {{ {dst} = (u32x4){{0,0,0,0}}; }}"
            return ld, pk
        if tname == "tq1_0":
            cond = "true" if inb_fast else f"({row_idx_e} < n && k0_ < k)"
            ld = ""
            pk = lambda dst: f"""            {dst} = (u32x4){{0,0,0,0}};
            {{
                const u32 k0_ = ({kb_e}) + g4 * 8u;
                if ({cond}) {{
                    const u8 * bp_ = ({row_ptr_e}) + (u64)(k0_ >> 8) * 54u;
                    f16 dh_ = *(const f16_u *)(bp_ + 52u);
                    const u32 j_ = k0_ & 255u;
                    if (j_ < 240u) {{
                        const u8 * qp_; u32 p3_;
                        if (j_ < 160u) {{ qp_ = bp_ + (j_ & 31u); p3_ = pow3_(j_ >> 5); }}
                        else {{ u32 jj_ = j_ - 160u; qp_ = bp_ + 32u + (jj_ & 15u); p3_ = pow3_(jj_ >> 4); }}
                        u32x2 wv_ = *(const wmma_u32x2_u *)qp_;
                        u32 w0_ = wv_[0], w1_ = wv_[1];
                        #define TQ1_V_(B_) ((i8)(((((u32)((u8)((B_)*p3_))*3u)>>8)) - 1))
                        {dst} = (u32x4){{
                            pack_f16_mul_i8_(dh_, TQ1_V_(w0_&255u), TQ1_V_((w0_>>8)&255u)),
                            pack_f16_mul_i8_(dh_, TQ1_V_((w0_>>16)&255u), TQ1_V_(w0_>>24)),
                            pack_f16_mul_i8_(dh_, TQ1_V_(w1_&255u), TQ1_V_((w1_>>8)&255u)),
                            pack_f16_mul_i8_(dh_, TQ1_V_((w1_>>16)&255u), TQ1_V_(w1_>>24))}};
                        #undef TQ1_V_
                    }} else {{
                        u32 w_ = *(const u32_u *)(bp_ + 48u);
                        u32 jj_ = j_ - 240u;
                        u32 p3a_ = pow3_(jj_ >> 2), p3b_ = pow3_((jj_ + 4u) >> 2);
                        #define TQ1_W_(B_,P_) ((i8)(((((u32)((u8)((B_)*(P_)))*3u)>>8)) - 1))
                        {dst} = (u32x4){{
                            pack_f16_mul_i8_(dh_, TQ1_W_(w_&255u, p3a_), TQ1_W_((w_>>8)&255u, p3a_)),
                            pack_f16_mul_i8_(dh_, TQ1_W_((w_>>16)&255u, p3a_), TQ1_W_(w_>>24, p3a_)),
                            pack_f16_mul_i8_(dh_, TQ1_W_(w_&255u, p3b_), TQ1_W_((w_>>8)&255u, p3b_)),
                            pack_f16_mul_i8_(dh_, TQ1_W_((w_>>16)&255u, p3b_), TQ1_W_(w_>>24, p3b_))}};
                        #undef TQ1_W_
                    }}
                }}
            }}"""
            return ld, pk
        b_sz, b_bytes = blk_map_all[tname]
        blk_shift = b_sz.bit_length() - 1
        blk_mask = b_sz - 1
        cond = "true" if inb_fast else f"({row_idx_e} < n && k0_ < k)"
        ld = ""
        pk = lambda dst: f"""            {dst} = (u32x4){{0,0,0,0}};
            {{
                const u32 k0_ = ({kb_e}) + g4 * 8u;
                if ({cond}) {{
                    const u8 * bp_ = ({row_ptr_e}) + (u64)(k0_ >> {blk_shift}) * {b_bytes}u;
                    const u32 j0_ = k0_ & {blk_mask}u;
                    {dst} = (u32x4){{
                        pack_f16x2_(dq_{tname}(bp_, (i32)(j0_+0u)), dq_{tname}(bp_, (i32)(j0_+1u))),
                        pack_f16x2_(dq_{tname}(bp_, (i32)(j0_+2u)), dq_{tname}(bp_, (i32)(j0_+3u))),
                        pack_f16x2_(dq_{tname}(bp_, (i32)(j0_+4u)), dq_{tname}(bp_, (i32)(j0_+5u))),
                        pack_f16x2_(dq_{tname}(bp_, (i32)(j0_+6u)), dq_{tname}(bp_, (i32)(j0_+7u)))}};
                }}
            }}"""
        return ld, pk

    # --- High-Occupancy 4-WG/CU Double-Buffered BK=32 0-Bank-Conflict 64x64 WMMA (fp16/bf16 + 3 flagship + 1 generic = 5) ---
    # 16 KiB LDS (la[2*64*32] + lb[2*64*32]) -> 4 WGs/CU = 16 waves/CU, 2-half split load->WMMA->dequant!
    WMMA64_FLAGSHIP_TYPES = ("f32", "q8_0", "q4_k")
    for tname in WMMA64_FLAGSHIP_TYPES:
        if tname == "f32":
            # Reverted to 8573481 BK=64 path (verified faster on qwen4_q8 pp512 than BK=32)
            a_decl_f32, a_load_f32, a_pack_f32 = a_pass_code("f32", 64, 16)
            b_decl_f32, b_load_f16_f32 = b_f16_pass_code(64, 16, 4)
            def wmma_slice_f32(ks_val):
                lines = [
                    "            if (wn_live) {",
                    f"                f16x16 fa0 = lds_load_f16x16_bk64_s_(lds_a, wm * 32u + 0u + lane_rc, {ks_val}u);",
                    f"                f16x16 fa1 = lds_load_f16x16_bk64_s_(lds_a, wm * 32u + 16u + lane_rc, {ks_val}u);",
                    f"                f16x16 fb_cur = lds_load_f16x16_bk64_s_(lds_b, wn * 32u + lane_rc, {ks_val}u);",
                    "                __builtin_amdgcn_s_setprio(1);",
                    "                acc_0_0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fb_cur, fa0, acc_0_0);",
                    "                acc_0_1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fb_cur, fa1, acc_0_1);",
                    "                __builtin_amdgcn_s_setprio(0);",
                    "                if (wn_hi) {",
                    f"                    f16x16 fb_nxt_0 = lds_load_f16x16_bk64_s_(lds_b, wn * 32u + 16u + lane_rc, {ks_val}u);",
                    "                    __builtin_amdgcn_s_setprio(1);",
                    "                    acc_1_0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fb_nxt_0, fa0, acc_1_0);",
                    "                    acc_1_1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fb_nxt_0, fa1, acc_1_1);",
                    "                    __builtin_amdgcn_s_setprio(0);",
                    "                }",
                    "            }",
                ]
                return "\n".join(lines)
            commit_a_f32 = "\n".join(
                f"            {{ u32 rl = sr0 + {p * 16}u; *(__attribute__((address_space(3))) u32x4 *)(lds_a + rl * 64u + (g8 ^ (rl & 7u)) * 8u) = pa{p}; }}"
                for p in range(4))
            commit_b_f32 = "\n".join(
                f"            {{ u32 rl = sr0 + {p * 16}u; *(__attribute__((address_space(3))) u32x4 *)(lds_b + rl * 64u + (g8 ^ (rl & 7u)) * 8u) = pb{p}; }}"
                for p in range(4))
            prol_f32 = []
            for p in range(4):
                prol_f32.append(a_load_f32(p, "kbase0"))
                prol_f32.append(a_pack_f32(p, "kbase0", f"pa{p}"))
            for p in range(4):
                prol_f32.append(b_load_f16_f32(p, "kbase0", f"pb{p}"))
            inter_f32 = []
            for p in range(4):
                inter_f32.append(a_load_f32(p, "kbase_nxt"))
                inter_f32.append(b_load_f16_f32(p, "kbase_nxt", f"pb{p}"))
                inter_f32.append(f"            {{\n{wmma_slice_f32(p * 16)}\n            }}")
                inter_f32.append(a_pack_f32(p, "kbase_nxt", f"pa{p}"))
            epil_f32 = "\n".join(f"            {{\n{wmma_slice_f32(p * 16)}\n            }}" for p in range(4))
            stores_f32 = []
            for tn in range(2):
                stores_f32.append(f"    {{ const u32 tok_b = n_tile * 64u + wn * 32u + {tn*16}u + lane_half;")
                for tm in range(2):
                    stores_f32.append(f"      {{ const u32 row = m_tile * 64u + wm * 32u + {tm*16}u + lane_rc;")
                    stores_f32.append("        if (row < n) {")
                    stores_f32.append("            #pragma unroll")
                    stores_f32.append("            for (u32 ii = 0u; ii < 8u; ++ii) {")
                    stores_f32.append("                u32 tok = tok_b + ii * 2u;")
                    stores_f32.append(f"                if (tok < m) *(float *)(c_b + (u64) tok * c_nb1 + (u64) row * c_nb0) = acc_{tn}_{tm}[ii];")
                    stores_f32.append("            }")
                    stores_f32.append("        } }")
                stores_f32.append("    }")
            body_64_f32 = f"""
    __attribute__((address_space(3), aligned(16))) static f16 lds_a[64 * 64];
    __attribute__((address_space(3), aligned(16))) static f16 lds_b[64 * 64];
    const u32 tid = LID_X();
    const u32 wid = uni_u32_(tid >> 5);
    const u32 lane = tid & 31u;
    const u32 sr0 = tid >> 3;
    const u32 g8 = tid & 7u;
    const u32 wg = WG_X();
    const u32 m_tiles = (n + 63u) / 64u;
    const u32 grp_wgs = 8u * n_tiles;
    const u32 grp_id = wg / grp_wgs;
    const u32 first_m = grp_id * 8u;
    const u32 grp_m = (m_tiles - first_m < 8u) ? (m_tiles - first_m) : 8u;
    const u32 in_grp = wg - grp_id * grp_wgs;
    const u32 m_tile = first_m + (in_grp % grp_m);
    const u32 n_tile = in_grp / grp_m;
    const u32 bz = WG_Z();
    const u32 b2 = (bz == 0u) ? 0u : (bz % batch2);
    const u32 b3 = (bz == 0u) ? 0u : (bz / batch2);
    const u32 a2 = b2 / r2;
    const u32 a3 = b3 / r3;
    const u8 * a_b = a + (u64) a2 * a_nb2 + (u64) a3 * a_nb3;
    const u8 * b_b = b + (u64) b2 * b_nb2 + (u64) b3 * b_nb3;
    u8 * c_b = c + (u64) b2 * c_nb2 + (u64) b3 * c_nb3;
    const u32 wm = wid & 1u;
    const u32 wn = wid >> 1;
    const u32 lane_rc = lane & 15u;
    const u32 lane_half = lane >> 4;
    const bool m_full = (m_tile * 64u + 64u <= n);
    const bool n_full = (n_tile * 64u + 64u <= m);
    const bool wn_live = (uni_u32_(n_tile * 64u + wn * 32u) < m);
    const bool wn_hi   = (uni_u32_(n_tile * 64u + wn * 32u + 16u) < m);
    f32x8 acc_0_0 = {{0,0,0,0,0,0,0,0}};
    f32x8 acc_0_1 = {{0,0,0,0,0,0,0,0}};
    f32x8 acc_1_0 = {{0,0,0,0,0,0,0,0}};
    f32x8 acc_1_1 = {{0,0,0,0,0,0,0,0}};
    const u32 nk = (k + 63u) >> 6;
    const u32 k_off = (nk > 8u) ? (nk >= 32u ? ((m_tile * 7u + n_tile * 13u) & 31u) : ((m_tile * 3u + n_tile * 5u) & 7u)) : 0u;
    if (nk > 0u) {{
        u32x4 pa0, pa1, pa2, pa3;
        u32x4 pb0, pb1, pb2, pb3;
        {a_decl_f32}
        {b_decl_f32}
        {{
            const u32 kbase0 = k_off << 6;
            const bool a_inb = m_full && (kbase0 + 64u <= k);
            const bool b_inb = n_full && (kbase0 + 64u <= k);
{chr(10).join(prol_f32)}
{commit_a_f32}
{commit_b_f32}
        }}
        BARRIER();
        for (u32 ki = 0u; ki + 1u < nk; ++ki) {{
            u32 ks_blk = ki + 1u + k_off;
            if (ks_blk >= nk) ks_blk -= nk;
            const u32 kbase_nxt = ks_blk << 6;
            const bool a_inb = m_full && (kbase_nxt + 64u <= k);
            const bool b_inb = n_full && (kbase_nxt + 64u <= k);
{chr(10).join(inter_f32)}
            BARRIER();
{commit_a_f32}
{commit_b_f32}
            BARRIER();
        }}
        {{
{epil_f32}
        }}
    }}
{chr(10).join(stores_f32)}
"""
            out.append(emit_kernel("k_wmma_64_f32", params, body_64_f32))
            continue
        is_bf16 = (tname == "bf16")
        vt = "i16x16" if is_bf16 else "f16x16"
        lf = "lds_ld2_i16_" if is_bf16 else "lds_ld2_f16_"
        wi = "__builtin_amdgcn_wmma_f32_16x16x16_bf16_w32" if is_bf16 else "__builtin_amdgcn_wmma_f32_16x16x16_f16_w32"
        fp_align_chk = " && ((((u64)a_b | a_nb1) & 15u) == 0u)" if tname in ("f16", "bf16", "f32") else ""
        koff64_expr = "0u"

        def slice64(buf_e, ks_v, partial=False):
            c0 = f"(({ks_v // 8}u ^ sw_r) * 8u)"
            c1 = f"(({ks_v // 8 + 1}u ^ sw_r) * 8u)"
            if partial:
                return f"""            if (wn_live) {{
                const __attribute__((address_space(3))) f16 * ap0 = la + ({buf_e}) * 2048u + a_r_off + {c0};
                const __attribute__((address_space(3))) f16 * ap1 = la + ({buf_e}) * 2048u + a_r_off + {c1};
                const __attribute__((address_space(3))) f16 * bp0 = lb + ({buf_e}) * 2048u + b_r_off + {c0};
                const __attribute__((address_space(3))) f16 * bp1 = lb + ({buf_e}) * 2048u + b_r_off + {c1};
                {vt} fa0 = {lf}(ap0,           ap1);
                {vt} fa1 = {lf}(ap0 + 16u*32u, ap1 + 16u*32u);
                {vt} fb0 = {lf}(bp0,           bp1);
                __builtin_amdgcn_s_setprio(1);
                acc_0_0 = {wi}(fb0, fa0, acc_0_0);
                acc_0_1 = {wi}(fb0, fa1, acc_0_1);
                __builtin_amdgcn_s_setprio(0);
                if (wn_hi) {{
                    {vt} fb1 = {lf}(bp0 + 16u*32u, bp1 + 16u*32u);
                    __builtin_amdgcn_s_setprio(1);
                    acc_1_0 = {wi}(fb1, fa0, acc_1_0);
                    acc_1_1 = {wi}(fb1, fa1, acc_1_1);
                    __builtin_amdgcn_s_setprio(0);
                }}
            }}"""
            return f"""            {{
                const __attribute__((address_space(3))) f16 * ap0 = la + ({buf_e}) * 2048u + a_r_off + {c0};
                const __attribute__((address_space(3))) f16 * ap1 = la + ({buf_e}) * 2048u + a_r_off + {c1};
                const __attribute__((address_space(3))) f16 * bp0 = lb + ({buf_e}) * 2048u + b_r_off + {c0};
                const __attribute__((address_space(3))) f16 * bp1 = lb + ({buf_e}) * 2048u + b_r_off + {c1};
                {vt} fa0 = {lf}(ap0,           ap1);
                {vt} fa1 = {lf}(ap0 + 16u*32u, ap1 + 16u*32u);
                {vt} fb0 = {lf}(bp0,           bp1);
                {vt} fb1 = {lf}(bp0 + 16u*32u, bp1 + 16u*32u);
                __builtin_amdgcn_s_setprio(1);
                acc_0_0 = {wi}(fb0, fa0, acc_0_0);
                acc_0_1 = {wi}(fb0, fa1, acc_0_1);
                acc_1_0 = {wi}(fb1, fa0, acc_1_0);
                acc_1_1 = {wi}(fb1, fa1, acc_1_1);
                __builtin_amdgcn_s_setprio(0);
            }}"""

        ld_p0_f, pk_p0_f = bk32_split_a(tname, "a_row0", "row0", "kb0", True, "r0_")
        ld_p1_f, pk_p1_f = bk32_split_a(tname, "a_row1", "row1", "kb0", True, "r1_")
        ld_n0_f, pk_n0_f = bk32_split_a(tname, "a_row0", "row0", "kbn", True, "n0_")
        ld_n1_f, pk_n1_f = bk32_split_a(tname, "a_row1", "row1", "kbn", True, "n1_")
        ld_t0_s, pk_t0_s = bk32_split_a(tname, "a_b + (u64)row0 * a_nb1", "row0", "kb", False, "t0_")
        ld_t1_s, pk_t1_s = bk32_split_a(tname, "a_b + (u64)row1 * a_nb1", "row1", "kb", False, "t1_")

        body_64 = f"""
    __attribute__((address_space(3), aligned(16))) static f16 la[2 * 64 * 32];
    __attribute__((address_space(3), aligned(16))) static f16 lb[2 * 64 * 32];
    const u32 tid = LID_X();
    const u32 wid = uni_u32_(tid >> 5);
    const u32 lane = tid & 31u;
    const u32 sr0 = tid >> 2;
    const u32 g4 = tid & 3u;
    const u32 wg = WG_X();
    const u32 m_tiles = (n + 63u) / 64u;
    const u32 grp_wgs = 8u * n_tiles;
    const u32 grp_id = wg / grp_wgs;
    const u32 first_m = grp_id * 8u;
    const u32 grp_m = (m_tiles - first_m < 8u) ? (m_tiles - first_m) : 8u;
    const u32 in_grp = wg - grp_id * grp_wgs;
    const u32 m_tile = first_m + (in_grp % grp_m);
    const u32 n_tile = in_grp / grp_m;
    const u32 bz = WG_Z();
    const u32 b2 = (bz == 0u) ? 0u : (bz % batch2);
    const u32 b3 = (bz == 0u) ? 0u : (bz / batch2);
    const u8 * a_b = a + (u64)(b2 / r2) * a_nb2 + (u64)(b3 / r3) * a_nb3;
    const u8 * b_b = b + (u64) b2 * b_nb2 + (u64) b3 * b_nb3;
    u8 * c_b = c + (u64) b2 * c_nb2 + (u64) b3 * c_nb3;
    const u32 wm = wid & 1u;
    const u32 wn = wid >> 1;
    const u32 lane_rc = lane & 15u;
    const u32 lane_half = lane >> 4;
    const u32 sw_r = (lane_rc >> 1) & 3u;
    const u32 a_r_off = (wm * 32u + lane_rc) * 32u;
    const u32 b_r_off = (wn * 32u + lane_rc) * 32u;
    const u32 s_off = sr0 * 32u + (g4 ^ ((sr0 >> 1) & 3u)) * 8u;
    const u32 row0 = m_tile * 64u + sr0;
    const u32 row1 = row0 + 32u;
    const u32 tok0 = n_tile * 64u + sr0;
    const u32 tok1 = tok0 + 32u;
    const bool m_full = (m_tile * 64u + 64u <= n);
    const bool n_full = (n_tile * 64u + 64u <= m);
    const bool wn_live = (uni_u32_(n_tile * 64u + wn * 32u) < m);
    const bool wn_hi   = (uni_u32_(n_tile * 64u + wn * 32u + 16u) < m);
    f32x8 acc_0_0 = {{0,0,0,0,0,0,0,0}};
    f32x8 acc_0_1 = {{0,0,0,0,0,0,0,0}};
    f32x8 acc_1_0 = {{0,0,0,0,0,0,0,0}};
    f32x8 acc_1_1 = {{0,0,0,0,0,0,0,0}};
    const u32 nk = (k + 31u) >> 5;
    if (nk > 0u) {{
        const bool full_tile = m_full && n_full && ((k & 31u) == 0u) && ((((u64)b_b | b_nb1) & 15u) == 0u){fp_align_chk};
        if (full_tile) {{
            const u8 * a_row0 = a_b + (u64)row0 * a_nb1;
            const u8 * a_row1 = a_row0 + 32ULL * a_nb1;
            const u8 * b_row0 = b_b + (u64)tok0 * b_nb1 + (u64)(g4 * 8u) * 2u;
            const u8 * b_row1 = b_row0 + 32ULL * b_nb1;
            const u32 k_off = {koff64_expr};
            {{
                const u32 kb0 = k_off << 5;
{ld_p0_f}
{ld_p1_f}
                u32x4 pb0 = *(const u32x4 *)(b_row0 + (u64)kb0 * 2u);
                u32x4 pb1 = *(const u32x4 *)(b_row1 + (u64)kb0 * 2u);
                u32x4 pa0, pa1;
{pk_p0_f("pa0")}
{pk_p1_f("pa1")}
                *(__attribute__((address_space(3))) u32x4 *)(la + s_off)            = pa0;
                *(__attribute__((address_space(3))) u32x4 *)(la + s_off + 32u*32u)  = pa1;
                *(__attribute__((address_space(3))) u32x4 *)(lb + s_off)            = pb0;
                *(__attribute__((address_space(3))) u32x4 *)(lb + s_off + 32u*32u)  = pb1;
            }}
            BARRIER();
            u32 kc = k_off, cur = 0u;
            for (u32 ki = 0u; ki + 1u < nk; ++ki) {{
                u32 kn = kc + 1u; if (kn >= nk) kn -= nk;
                const u32 kbn = kn << 5;
                const u32 nxt = 1u - cur;
                {{
{ld_n0_f}
                    u32x4 pb0 = *(const u32x4 *)(b_row0 + (u64)kbn * 2u);
{slice64("cur", 0)}
                    u32x4 pa0;
{pk_n0_f("pa0")}
                    *(__attribute__((address_space(3))) u32x4 *)(la + nxt * 2048u + s_off) = pa0;
                    *(__attribute__((address_space(3))) u32x4 *)(lb + nxt * 2048u + s_off) = pb0;
                }}
                {{
{ld_n1_f}
                    u32x4 pb1 = *(const u32x4 *)(b_row1 + (u64)kbn * 2u);
{slice64("cur", 16)}
                    u32x4 pa1;
{pk_n1_f("pa1")}
                    *(__attribute__((address_space(3))) u32x4 *)(la + nxt * 2048u + s_off + 32u*32u) = pa1;
                    *(__attribute__((address_space(3))) u32x4 *)(lb + nxt * 2048u + s_off + 32u*32u) = pb1;
                }}
                BARRIER();
                kc = kn; cur = nxt;
            }}
{slice64("cur", 0)}
{slice64("cur", 16)}
        }} else {{
            for (u32 ki = 0u; ki < nk; ++ki) {{
                const u32 kb = ki << 5;
                const u32 bk0 = kb + g4 * 8u;
                {{
{ld_t0_s}
{ld_t1_s}
                    u32x4 pa0, pa1;
{pk_t0_s("pa0")}
{pk_t1_s("pa1")}
                    *(__attribute__((address_space(3))) u32x4 *)(la + s_off)           = pa0;
                    *(__attribute__((address_space(3))) u32x4 *)(la + s_off + 32u*32u) = pa1;
                }}
                {{
                    u32x4 pb0 = {{0,0,0,0}}, pb1 = {{0,0,0,0}};
                    if (tok0 < m) {{
                        if (bk0 + 8u <= k) pb0 = *(const u32x4_u *)(b_b + (u64)tok0 * b_nb1 + (u64)bk0 * 2u);
                        else if (bk0 < k) {{
                            const u8 * bp_ = b_b + (u64)tok0 * b_nb1;
                            u16 tb_[8];
                            #pragma unroll
                            for (u32 j_ = 0u; j_ < 8u; ++j_) tb_[j_] = (bk0 + j_ < k) ? *(const u16_u *)(bp_ + (u64)(bk0 + j_) * 2u) : (u16)0u;
                            pb0 = (u32x4){{(u32)tb_[0]|((u32)tb_[1]<<16),(u32)tb_[2]|((u32)tb_[3]<<16),(u32)tb_[4]|((u32)tb_[5]<<16),(u32)tb_[6]|((u32)tb_[7]<<16)}};
                        }}
                    }}
                    if (tok1 < m) {{
                        if (bk0 + 8u <= k) pb1 = *(const u32x4_u *)(b_b + (u64)tok1 * b_nb1 + (u64)bk0 * 2u);
                        else if (bk0 < k) {{
                            const u8 * bp_ = b_b + (u64)tok1 * b_nb1;
                            u16 tb_[8];
                            #pragma unroll
                            for (u32 j_ = 0u; j_ < 8u; ++j_) tb_[j_] = (bk0 + j_ < k) ? *(const u16_u *)(bp_ + (u64)(bk0 + j_) * 2u) : (u16)0u;
                            pb1 = (u32x4){{(u32)tb_[0]|((u32)tb_[1]<<16),(u32)tb_[2]|((u32)tb_[3]<<16),(u32)tb_[4]|((u32)tb_[5]<<16),(u32)tb_[6]|((u32)tb_[7]<<16)}};
                        }}
                    }}
                    *(__attribute__((address_space(3))) u32x4 *)(lb + s_off)           = pb0;
                    *(__attribute__((address_space(3))) u32x4 *)(lb + s_off + 32u*32u) = pb1;
                }}
                BARRIER();
{slice64("0u", 0, True)}
{slice64("0u", 16, True)}
                BARRIER();
            }}
        }}
    }}
    if (m_full && n_full) {{
        const u32 r_0 = m_tile * 64u + wm * 32u + lane_rc;
        const u32 r_1 = r_0 + 16u;
        const u32 t_0 = n_tile * 64u + wn * 32u + lane_half;
        const u32 t_1 = t_0 + 16u;
        #pragma unroll
        for (u32 ii = 0u; ii < 8u; ++ii) {{
            const u32 ta = t_0 + ii * 2u;
            const u32 tb = t_1 + ii * 2u;
            *(float *)(c_b + (u64)ta * c_nb1 + (u64)r_0 * c_nb0) = acc_0_0[ii];
            *(float *)(c_b + (u64)ta * c_nb1 + (u64)r_1 * c_nb0) = acc_0_1[ii];
            *(float *)(c_b + (u64)tb * c_nb1 + (u64)r_0 * c_nb0) = acc_1_0[ii];
            *(float *)(c_b + (u64)tb * c_nb1 + (u64)r_1 * c_nb0) = acc_1_1[ii];
        }}
    }} else {{
        const u32 r_0 = m_tile * 64u + wm * 32u + lane_rc;
        const u32 r_1 = r_0 + 16u;
        const u32 t_0 = n_tile * 64u + wn * 32u + lane_half;
        const u32 t_1 = t_0 + 16u;
        #pragma unroll
        for (u32 ii = 0u; ii < 8u; ++ii) {{
            const u32 ta = t_0 + ii * 2u;
            const u32 tb = t_1 + ii * 2u;
            if (ta < m) {{
                if (r_0 < n) *(float *)(c_b + (u64)ta * c_nb1 + (u64)r_0 * c_nb0) = acc_0_0[ii];
                if (r_1 < n) *(float *)(c_b + (u64)ta * c_nb1 + (u64)r_1 * c_nb0) = acc_0_1[ii];
            }}
            if (tb < m) {{
                if (r_0 < n) *(float *)(c_b + (u64)tb * c_nb1 + (u64)r_0 * c_nb0) = acc_1_0[ii];
                if (r_1 < n) *(float *)(c_b + (u64)tb * c_nb1 + (u64)r_1 * c_nb0) = acc_1_1[ii];
            }}
        }}
    }}
"""
        out.append(emit_kernel(f"k_wmma_64_{tname}", params, body_64,
                               attrs="amdgpu_flat_work_group_size(128, 128)"))

    # Unified F16/BF16 64x64 Double-Buffered BK=32 WMMA (top-level is_bf16 split -> 0 inner-loop overhead!)
    def _wmma64_fp16_loop(is_bf):
        vt = "i16x16" if is_bf else "f16x16"
        lf = "lds_ld2_i16_" if is_bf else "lds_ld2_f16_"
        wi = "__builtin_amdgcn_wmma_f32_16x16x16_bf16_w32" if is_bf else "__builtin_amdgcn_wmma_f32_16x16x16_f16_w32"
        def sl64(buf_e, ks_v, partial=False):
            c0 = f"(({ks_v // 8}u ^ sw_r) * 8u)"
            c1 = f"(({ks_v // 8 + 1}u ^ sw_r) * 8u)"
            if partial:
                return f"""                if (wn_live) {{
                    const __attribute__((address_space(3))) f16 * ap0 = la + ({buf_e}) * 2048u + a_r_off + {c0};
                    const __attribute__((address_space(3))) f16 * ap1 = la + ({buf_e}) * 2048u + a_r_off + {c1};
                    const __attribute__((address_space(3))) f16 * bp0 = lb + ({buf_e}) * 2048u + b_r_off + {c0};
                    const __attribute__((address_space(3))) f16 * bp1 = lb + ({buf_e}) * 2048u + b_r_off + {c1};
                    {vt} fa0 = {lf}(ap0,           ap1);
                    {vt} fa1 = {lf}(ap0 + 16u*32u, ap1 + 16u*32u);
                    {vt} fb0 = {lf}(bp0,           bp1);
                    __builtin_amdgcn_s_setprio(1);
                    acc_0_0 = {wi}(fb0, fa0, acc_0_0);
                    acc_0_1 = {wi}(fb0, fa1, acc_0_1);
                    __builtin_amdgcn_s_setprio(0);
                    if (wn_hi) {{
                        {vt} fb1 = {lf}(bp0 + 16u*32u, bp1 + 16u*32u);
                        __builtin_amdgcn_s_setprio(1);
                        acc_1_0 = {wi}(fb1, fa0, acc_1_0);
                        acc_1_1 = {wi}(fb1, fa1, acc_1_1);
                        __builtin_amdgcn_s_setprio(0);
                    }}
                }}"""
            return f"""                {{
                    const __attribute__((address_space(3))) f16 * ap0 = la + ({buf_e}) * 2048u + a_r_off + {c0};
                    const __attribute__((address_space(3))) f16 * ap1 = la + ({buf_e}) * 2048u + a_r_off + {c1};
                    const __attribute__((address_space(3))) f16 * bp0 = lb + ({buf_e}) * 2048u + b_r_off + {c0};
                    const __attribute__((address_space(3))) f16 * bp1 = lb + ({buf_e}) * 2048u + b_r_off + {c1};
                    {vt} fa0 = {lf}(ap0,           ap1);
                    {vt} fa1 = {lf}(ap0 + 16u*32u, ap1 + 16u*32u);
                    {vt} fb0 = {lf}(bp0,           bp1);
                    {vt} fb1 = {lf}(bp0 + 16u*32u, bp1 + 16u*32u);
                    __builtin_amdgcn_s_setprio(1);
                    acc_0_0 = {wi}(fb0, fa0, acc_0_0);
                    acc_0_1 = {wi}(fb0, fa1, acc_0_1);
                    acc_1_0 = {wi}(fb1, fa0, acc_1_0);
                    acc_1_1 = {wi}(fb1, fa1, acc_1_1);
                    __builtin_amdgcn_s_setprio(0);
                }}"""
        return f"""        if (full_tile) {{
            const u8 * a_row0 = a_b + (u64)row0 * a_nb1 + (u64)(g4 * 8u) * 2u;
            const u8 * a_row1 = a_row0 + 32ULL * a_nb1;
            const u8 * b_row0 = b_b + (u64)tok0 * b_nb1 + (u64)(g4 * 8u) * 2u;
            const u8 * b_row1 = b_row0 + 32ULL * b_nb1;
            const u32 k_off = (nk >= 32u) ? ((m_tile * 7u) & 31u) : ((nk >= 16u) ? ((m_tile * 7u) & 15u) : 0u);
            u32 kc = k_off;
            {{
                const u32 kb0 = kc << 5;
                u32x4 pa0 = *(const u32x4 *)(a_row0 + (u64)kb0 * 2u);
                u32x4 pa1 = *(const u32x4 *)(a_row1 + (u64)kb0 * 2u);
                u32x4 pb0 = *(const u32x4 *)(b_row0 + (u64)kb0 * 2u);
                u32x4 pb1 = *(const u32x4 *)(b_row1 + (u64)kb0 * 2u);
                *(__attribute__((address_space(3))) u32x4 *)(la + s_off)           = pa0;
                *(__attribute__((address_space(3))) u32x4 *)(la + s_off + 32u*32u) = pa1;
                *(__attribute__((address_space(3))) u32x4 *)(lb + s_off)           = pb0;
                *(__attribute__((address_space(3))) u32x4 *)(lb + s_off + 32u*32u) = pb1;
            }}
            BARRIER();
            u32 cur = 0u;
            for (u32 ki = 0u; ki + 1u < nk; ++ki) {{
                u32 kn = kc + 1u; if (kn >= nk) kn -= nk;
                const u32 kbn = kn << 5;
                const u32 nxt = 1u - cur;
                {{
                    u32x4 pa0 = *(const u32x4 *)(a_row0 + (u64)kbn * 2u);
                    u32x4 pb0 = *(const u32x4 *)(b_row0 + (u64)kbn * 2u);
{sl64("cur", 0)}
                    *(__attribute__((address_space(3))) u32x4 *)(la + nxt * 2048u + s_off) = pa0;
                    *(__attribute__((address_space(3))) u32x4 *)(lb + nxt * 2048u + s_off) = pb0;
                }}
                {{
                    u32x4 pa1 = *(const u32x4 *)(a_row1 + (u64)kbn * 2u);
                    u32x4 pb1 = *(const u32x4 *)(b_row1 + (u64)kbn * 2u);
{sl64("cur", 16)}
                    *(__attribute__((address_space(3))) u32x4 *)(la + nxt * 2048u + s_off + 32u*32u) = pa1;
                    *(__attribute__((address_space(3))) u32x4 *)(lb + nxt * 2048u + s_off + 32u*32u) = pb1;
                }}
                BARRIER();
                kc = kn; cur = nxt;
            }}
{sl64("cur", 0)}
{sl64("cur", 16)}
        }} else {{
            for (u32 ki = 0u; ki < nk; ++ki) {{
                const u32 bk0 = (ki << 5) + g4 * 8u;
                u32x4 pa0 = {{0,0,0,0}}, pa1 = {{0,0,0,0}}, pb0 = {{0,0,0,0}}, pb1 = {{0,0,0,0}};
                if (row0 < n) {{
                    if (bk0 + 8u <= k) pa0 = *(const u32x4_u *)(a_b + (u64)row0 * a_nb1 + (u64)bk0 * 2u);
                    else if (bk0 < k) {{
                        const u8 * rp = a_b + (u64)row0 * a_nb1; u16 t_[8];
                        #pragma unroll
                        for (u32 j_=0u; j_<8u; ++j_) t_[j_] = (bk0+j_<k) ? *(const u16_u *)(rp + (u64)(bk0+j_)*2u) : (u16)0u;
                        pa0 = (u32x4){{(u32)t_[0]|((u32)t_[1]<<16),(u32)t_[2]|((u32)t_[3]<<16),(u32)t_[4]|((u32)t_[5]<<16),(u32)t_[6]|((u32)t_[7]<<16)}}; }}
                }}
                if (row1 < n) {{
                    if (bk0 + 8u <= k) pa1 = *(const u32x4_u *)(a_b + (u64)row1 * a_nb1 + (u64)bk0 * 2u);
                    else if (bk0 < k) {{
                        const u8 * rp = a_b + (u64)row1 * a_nb1; u16 t_[8];
                        #pragma unroll
                        for (u32 j_=0u; j_<8u; ++j_) t_[j_] = (bk0+j_<k) ? *(const u16_u *)(rp + (u64)(bk0+j_)*2u) : (u16)0u;
                        pa1 = (u32x4){{(u32)t_[0]|((u32)t_[1]<<16),(u32)t_[2]|((u32)t_[3]<<16),(u32)t_[4]|((u32)t_[5]<<16),(u32)t_[6]|((u32)t_[7]<<16)}}; }}
                }}
                if (tok0 < m) {{
                    if (bk0 + 8u <= k) pb0 = *(const u32x4_u *)(b_b + (u64)tok0 * b_nb1 + (u64)bk0 * 2u);
                    else if (bk0 < k) {{
                        const u8 * bp = b_b + (u64)tok0 * b_nb1; u16 t_[8];
                        #pragma unroll
                        for (u32 j_=0u; j_<8u; ++j_) t_[j_] = (bk0+j_<k) ? *(const u16_u *)(bp + (u64)(bk0+j_)*2u) : (u16)0u;
                        pb0 = (u32x4){{(u32)t_[0]|((u32)t_[1]<<16),(u32)t_[2]|((u32)t_[3]<<16),(u32)t_[4]|((u32)t_[5]<<16),(u32)t_[6]|((u32)t_[7]<<16)}}; }}
                }}
                if (tok1 < m) {{
                    if (bk0 + 8u <= k) pb1 = *(const u32x4_u *)(b_b + (u64)tok1 * b_nb1 + (u64)bk0 * 2u);
                    else if (bk0 < k) {{
                        const u8 * bp = b_b + (u64)tok1 * b_nb1; u16 t_[8];
                        #pragma unroll
                        for (u32 j_=0u; j_<8u; ++j_) t_[j_] = (bk0+j_<k) ? *(const u16_u *)(bp + (u64)(bk0+j_)*2u) : (u16)0u;
                        pb1 = (u32x4){{(u32)t_[0]|((u32)t_[1]<<16),(u32)t_[2]|((u32)t_[3]<<16),(u32)t_[4]|((u32)t_[5]<<16),(u32)t_[6]|((u32)t_[7]<<16)}}; }}
                }}
                *(__attribute__((address_space(3))) u32x4 *)(la + s_off)           = pa0;
                *(__attribute__((address_space(3))) u32x4 *)(la + s_off + 32u*32u) = pa1;
                *(__attribute__((address_space(3))) u32x4 *)(lb + s_off)           = pb0;
                *(__attribute__((address_space(3))) u32x4 *)(lb + s_off + 32u*32u) = pb1;
                BARRIER();
{sl64("0u", 0, True)}
{sl64("0u", 16, True)}
                BARRIER();
            }}
        }}"""

    body_64_fp16 = f"""
    __attribute__((address_space(3), aligned(16))) static f16 la[2 * 64 * 32];
    __attribute__((address_space(3), aligned(16))) static f16 lb[2 * 64 * 32];
    const u32 tid = LID_X();
    const u32 wid = uni_u32_(tid >> 5);
    const u32 lane = tid & 31u;
    const u32 sr0 = tid >> 2;
    const u32 g4 = tid & 3u;
    const u32 wg = WG_X();
    const u32 m_tiles = (n + 63u) / 64u;
    const u32 grp_wgs = 8u * n_tiles;
    const u32 grp_id = wg / grp_wgs;
    const u32 first_m = grp_id * 8u;
    const u32 grp_m = (m_tiles - first_m < 8u) ? (m_tiles - first_m) : 8u;
    const u32 in_grp = wg - grp_id * grp_wgs;
    const u32 m_tile = first_m + (in_grp % grp_m);
    const u32 n_tile = in_grp / grp_m;
    const u32 bz = WG_Z();
    const u32 b2 = (bz == 0u) ? 0u : (bz % batch2);
    const u32 b3 = (bz == 0u) ? 0u : (bz / batch2);
    const u8 * a_b = a + (u64)(b2 / r2) * a_nb2 + (u64)(b3 / r3) * a_nb3;
    const u8 * b_b = b + (u64)b2 * b_nb2 + (u64)b3 * b_nb3;
    u8 * c_b = c + (u64)b2 * c_nb2 + (u64)b3 * c_nb3;
    const u32 wm = wid & 1u;
    const u32 wn = wid >> 1;
    const u32 lane_rc = lane & 15u;
    const u32 lane_half = lane >> 4;
    const u32 sw_r = (lane_rc >> 1) & 3u;
    const u32 a_r_off = (wm * 32u + lane_rc) * 32u;
    const u32 b_r_off = (wn * 32u + lane_rc) * 32u;
    const u32 s_off = sr0 * 32u + (g4 ^ ((sr0 >> 1) & 3u)) * 8u;
    const u32 row0 = m_tile * 64u + sr0;
    const u32 row1 = row0 + 32u;
    const u32 tok0 = n_tile * 64u + sr0;
    const u32 tok1 = tok0 + 32u;
    const bool m_full = (m_tile * 64u + 64u <= n);
    const bool n_full = (n_tile * 64u + 64u <= m);
    const bool wn_live = (uni_u32_(n_tile * 64u + wn * 32u) < m);
    const bool wn_hi   = (uni_u32_(n_tile * 64u + wn * 32u + 16u) < m);
    f32x8 acc_0_0 = {{0,0,0,0,0,0,0,0}};
    f32x8 acc_0_1 = {{0,0,0,0,0,0,0,0}};
    f32x8 acc_1_0 = {{0,0,0,0,0,0,0,0}};
    f32x8 acc_1_1 = {{0,0,0,0,0,0,0,0}};
    const u32 nk = (k + 31u) >> 5;
    if (nk > 0u) {{
        const bool full_tile = m_full && n_full && ((k & 31u) == 0u) &&
                               ((((u64)b_b | b_nb1 | (u64)a_b | a_nb1) & 15u) == 0u);
        if (is_bf16) {{
{_wmma64_fp16_loop(True)}
        }} else {{
{_wmma64_fp16_loop(False)}
        }}
    }}
    if (m_full && n_full) {{
        const u32 r_0 = m_tile * 64u + wm * 32u + lane_rc;
        const u32 r_1 = r_0 + 16u;
        const u32 t_0 = n_tile * 64u + wn * 32u + lane_half;
        const u32 t_1 = t_0 + 16u;
        #pragma unroll
        for (u32 ii = 0u; ii < 8u; ++ii) {{
            const u32 ta = t_0 + ii * 2u;
            const u32 tb = t_1 + ii * 2u;
            *(float *)(c_b + (u64)ta * c_nb1 + (u64)r_0 * c_nb0) = acc_0_0[ii];
            *(float *)(c_b + (u64)ta * c_nb1 + (u64)r_1 * c_nb0) = acc_0_1[ii];
            *(float *)(c_b + (u64)tb * c_nb1 + (u64)r_0 * c_nb0) = acc_1_0[ii];
            *(float *)(c_b + (u64)tb * c_nb1 + (u64)r_1 * c_nb0) = acc_1_1[ii];
        }}
    }} else {{
        const u32 r_0 = m_tile * 64u + wm * 32u + lane_rc;
        const u32 r_1 = r_0 + 16u;
        const u32 t_0 = n_tile * 64u + wn * 32u + lane_half;
        const u32 t_1 = t_0 + 16u;
        #pragma unroll
        for (u32 ii = 0u; ii < 8u; ++ii) {{
            const u32 ta = t_0 + ii * 2u;
            const u32 tb = t_1 + ii * 2u;
            if (ta < m) {{
                if (r_0 < n) *(float *)(c_b + (u64)ta * c_nb1 + (u64)r_0 * c_nb0) = acc_0_0[ii];
                if (r_1 < n) *(float *)(c_b + (u64)ta * c_nb1 + (u64)r_1 * c_nb0) = acc_0_1[ii];
            }}
            if (tb < m) {{
                if (r_0 < n) *(float *)(c_b + (u64)tb * c_nb1 + (u64)r_0 * c_nb0) = acc_1_0[ii];
                if (r_1 < n) *(float *)(c_b + (u64)tb * c_nb1 + (u64)r_1 * c_nb0) = acc_1_1[ii];
            }}
        }}
    }}
"""
    out.append(emit_kernel("k_wmma_64_fp16", params + ["u32 is_bf16"], body_64_fp16,
                           attrs="amdgpu_flat_work_group_size(128, 128)"))

    # Universal 64x64 BK=32 WMMA fallback for all secondary/rare GGML types (uniform-SGPR atype = kv_type_id)
    body_64_generic = r"""
    __attribute__((address_space(3), aligned(16))) static f16 la[64 * 32];
    __attribute__((address_space(3), aligned(16))) static f16 lb[64 * 32];
    const u32 tid = LID_X();
    const u32 wid = uni_u32_(tid >> 5);
    const u32 lane = tid & 31u;
    const u32 sr0 = tid >> 2;
    const u32 g4 = tid & 3u;
    const u32 wg = WG_X();
    const u32 m_tiles = (n + 63u) / 64u;
    const u32 grp_wgs = 8u * n_tiles;
    const u32 grp_id = wg / grp_wgs;
    const u32 first_m = grp_id * 8u;
    const u32 grp_m = (m_tiles - first_m < 8u) ? (m_tiles - first_m) : 8u;
    const u32 in_grp = wg - grp_id * grp_wgs;
    const u32 m_tile = first_m + (in_grp % grp_m);
    const u32 n_tile = in_grp / grp_m;
    const u32 bz = WG_Z();
    const u32 b2 = (bz == 0u) ? 0u : (bz % batch2);
    const u32 b3 = (bz == 0u) ? 0u : (bz / batch2);
    const u8 * a_b = a + (u64)(b2 / r2) * a_nb2 + (u64)(b3 / r3) * a_nb3;
    const u8 * b_b = b + (u64)b2 * b_nb2 + (u64)b3 * b_nb3;
    u8 * c_b = c + (u64)b2 * c_nb2 + (u64)b3 * c_nb3;
    const u32 wm = wid & 1u;
    const u32 wn = wid >> 1;
    const u32 lane_rc = lane & 15u;
    const u32 lane_half = lane >> 4;
    const u32 sw_r = (lane_rc >> 1) & 3u;
    const u32 a_r_off = (wm * 32u + lane_rc) * 32u;
    const u32 b_r_off = (wn * 32u + lane_rc) * 32u;
    const u32 s_off = sr0 * 32u + (g4 ^ ((sr0 >> 1) & 3u)) * 8u;
    const u32 row0 = m_tile * 64u + sr0;
    const u32 row1 = row0 + 32u;
    const u32 tok0 = n_tile * 64u + sr0;
    const u32 tok1 = tok0 + 32u;
    const bool wn_live = (uni_u32_(n_tile * 64u + wn * 32u) < m);
    const bool wn_hi   = (uni_u32_(n_tile * 64u + wn * 32u + 16u) < m);
    f32x8 acc_0_0 = {0,0,0,0,0,0,0,0};
    f32x8 acc_0_1 = {0,0,0,0,0,0,0,0};
    f32x8 acc_1_0 = {0,0,0,0,0,0,0,0};
    f32x8 acc_1_1 = {0,0,0,0,0,0,0,0};
    const u32 nk = (k + 31u) >> 5;
    for (u32 ki = 0u; ki < nk; ++ki) {
        const u32 kb = ki << 5;
        const u32 bk0 = kb + g4 * 8u;
        u32x4 pa0 = (row0 < n) ? wmma_dq8_any_f16_(a_b + (u64)row0 * a_nb1, bk0, k, atype) : (u32x4){0,0,0,0};
        u32x4 pa1 = (row1 < n) ? wmma_dq8_any_f16_(a_b + (u64)row1 * a_nb1, bk0, k, atype) : (u32x4){0,0,0,0};
        *(__attribute__((address_space(3))) u32x4 *)(la + s_off)           = pa0;
        *(__attribute__((address_space(3))) u32x4 *)(la + s_off + 32u*32u) = pa1;
        u32x4 pb0 = {0,0,0,0}, pb1 = {0,0,0,0};
        if (tok0 < m) {
            if (bk0 + 8u <= k) pb0 = *(const u32x4_u *)(b_b + (u64)tok0 * b_nb1 + (u64)bk0 * 2u);
            else if (bk0 < k) {
                const u8 * bp_ = b_b + (u64)tok0 * b_nb1;
                u16 tb_[8];
                #pragma unroll
                for (u32 j_ = 0u; j_ < 8u; ++j_) tb_[j_] = (bk0 + j_ < k) ? *(const u16_u *)(bp_ + (u64)(bk0 + j_) * 2u) : (u16)0u;
                pb0 = (u32x4){(u32)tb_[0]|((u32)tb_[1]<<16),(u32)tb_[2]|((u32)tb_[3]<<16),(u32)tb_[4]|((u32)tb_[5]<<16),(u32)tb_[6]|((u32)tb_[7]<<16)};
            }
        }
        if (tok1 < m) {
            if (bk0 + 8u <= k) pb1 = *(const u32x4_u *)(b_b + (u64)tok1 * b_nb1 + (u64)bk0 * 2u);
            else if (bk0 < k) {
                const u8 * bp_ = b_b + (u64)tok1 * b_nb1;
                u16 tb_[8];
                #pragma unroll
                for (u32 j_ = 0u; j_ < 8u; ++j_) tb_[j_] = (bk0 + j_ < k) ? *(const u16_u *)(bp_ + (u64)(bk0 + j_) * 2u) : (u16)0u;
                pb1 = (u32x4){(u32)tb_[0]|((u32)tb_[1]<<16),(u32)tb_[2]|((u32)tb_[3]<<16),(u32)tb_[4]|((u32)tb_[5]<<16),(u32)tb_[6]|((u32)tb_[7]<<16)};
            }
        }
        *(__attribute__((address_space(3))) u32x4 *)(lb + s_off)           = pb0;
        *(__attribute__((address_space(3))) u32x4 *)(lb + s_off + 32u*32u) = pb1;
        BARRIER();
        if (wn_live) {
            #pragma unroll
            for (u32 ks = 0u; ks < 32u; ks += 16u) {
                const u32 c0 = ((ks >> 3) ^ sw_r) * 8u;
                const u32 c1 = (((ks >> 3) + 1u) ^ sw_r) * 8u;
                const __attribute__((address_space(3))) f16 * ap0 = la + a_r_off + c0;
                const __attribute__((address_space(3))) f16 * ap1 = la + a_r_off + c1;
                const __attribute__((address_space(3))) f16 * bp0 = lb + b_r_off + c0;
                const __attribute__((address_space(3))) f16 * bp1 = lb + b_r_off + c1;
                f16x16 fa0 = lds_ld2_f16_(ap0,           ap1);
                f16x16 fa1 = lds_ld2_f16_(ap0 + 16u*32u, ap1 + 16u*32u);
                f16x16 fb0 = lds_ld2_f16_(bp0,           bp1);
                __builtin_amdgcn_s_setprio(1);
                acc_0_0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fb0, fa0, acc_0_0);
                acc_0_1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fb0, fa1, acc_0_1);
                __builtin_amdgcn_s_setprio(0);
                if (wn_hi) {
                    f16x16 fb1 = lds_ld2_f16_(bp0 + 16u*32u, bp1 + 16u*32u);
                    __builtin_amdgcn_s_setprio(1);
                    acc_1_0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fb1, fa0, acc_1_0);
                    acc_1_1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fb1, fa1, acc_1_1);
                    __builtin_amdgcn_s_setprio(0);
                }
            }
        }
        BARRIER();
    }
    const u32 r_0 = m_tile * 64u + wm * 32u + lane_rc;
    const u32 r_1 = r_0 + 16u;
    const u32 t_0 = n_tile * 64u + wn * 32u + lane_half;
    const u32 t_1 = t_0 + 16u;
    #pragma unroll
    for (u32 ii = 0u; ii < 8u; ++ii) {
        const u32 ta = t_0 + ii * 2u;
        const u32 tb = t_1 + ii * 2u;
        if (ta < m) {
            if (r_0 < n) *(float *)(c_b + (u64)ta * c_nb1 + (u64)r_0 * c_nb0) = acc_0_0[ii];
            if (r_1 < n) *(float *)(c_b + (u64)ta * c_nb1 + (u64)r_1 * c_nb0) = acc_0_1[ii];
        }
        if (tb < m) {
            if (r_0 < n) *(float *)(c_b + (u64)tb * c_nb1 + (u64)r_0 * c_nb0) = acc_1_0[ii];
            if (r_1 < n) *(float *)(c_b + (u64)tb * c_nb1 + (u64)r_1 * c_nb0) = acc_1_1[ii];
        }
    }
"""
    out.append(emit_kernel("k_wmma_64_generic", params + ["u32 atype"], body_64_generic,
                           attrs="amdgpu_flat_work_group_size(128, 128)"))
    # --- 47+ TFLOPS 128x256 Double-Buffered BK=32 Zero-XOR Pad40 Unrolled-2x WMMA GEMM (ALL 30 formats!) ---
    params_256 = params + ["const float * sa_ptr"]
    def a_load_bk32_expr(tname, pass_idx, kb_expr, dst_var, inb_fast, soa_mode=0, nb1_var="a_nb1"):
        row_off = pass_idx * 64
        def _wrap_soa(cond, aos_body, soa_body):
            if soa_mode == 0:
                inner = aos_body
            elif soa_mode == 1:
                inner = soa_body
            else:
                inner = f"""                    if (is_soa) {{
{soa_body}
                    }} else {{
{aos_body}
                    }}"""
            return f"""            u32x4 {dst_var} = {{0,0,0,0}};
            {{
                const u32 row = m_tile * 128u + sr0 + {row_off}u;
                if ({cond}) {{
{inner}
                }}
            }}"""
        if tname == "f16" or tname == "bf16":
            if inb_fast:
                return f"            u32x4 {dst_var} = *(const u32x4 *)(a_b + (u64)(m_tile*128u + sr0 + {row_off}u) * a_nb1 + (u64)(({kb_expr}) + g4*8u) * 2u);"
            return f"""            u32x4 {dst_var} = {{0,0,0,0}};
            {{
                const u32 row = m_tile * 128u + sr0 + {row_off}u;
                const u32 k0 = ({kb_expr}) + g4 * 8u;
                if (row < n && k0 + 8u <= k) {{ {dst_var} = *(const u32x4 *)(a_b + (u64)row * a_nb1 + (u64)k0 * 2u); }}
                else if (row < n) {{
                    const u16 * rp = (const u16 *)(a_b + (u64)row * a_nb1);
                    u16 t[8];
                    #pragma unroll
                    for (u32 j = 0u; j < 8u; ++j) t[j] = (k0 + j < k) ? rp[k0 + j] : (u16)0u;
                    {dst_var} = (u32x4){{(u32)t[0]|((u32)t[1]<<16),(u32)t[2]|((u32)t[3]<<16),(u32)t[4]|((u32)t[5]<<16),(u32)t[6]|((u32)t[7]<<16)}};
                }}
            }}"""
        if tname == "f32":
            if inb_fast:
                return f"""            u32x4 {dst_var};
            {{
                const float * fp = (const float *)(a_b + (u64)(m_tile*128u + sr0 + {row_off}u) * a_nb1 + (u64)(({kb_expr}) + g4*8u) * 4u);
                f32x4 v0 = *(const f32x4 *)fp, v1 = *(const f32x4 *)(fp + 4u);
                {dst_var} = (u32x4){{pack_f16x2_(v0[0],v0[1]),pack_f16x2_(v0[2],v0[3]),pack_f16x2_(v1[0],v1[1]),pack_f16x2_(v1[2],v1[3])}};
            }}"""
            return f"""            u32x4 {dst_var} = {{0,0,0,0}};
            {{
                const u32 row = m_tile * 128u + sr0 + {row_off}u;
                const u32 k0 = ({kb_expr}) + g4 * 8u;
                if (row < n && k0 + 8u <= k) {{
                    const float * fp = (const float *)(a_b + (u64)row * a_nb1 + (u64)k0 * 4u);
                    f32x4 v0 = *(const f32x4 *)fp, v1 = *(const f32x4 *)(fp + 4u);
                    {dst_var} = (u32x4){{pack_f16x2_(v0[0],v0[1]),pack_f16x2_(v0[2],v0[3]),pack_f16x2_(v1[0],v1[1]),pack_f16x2_(v1[2],v1[3])}};
                }} else if (row < n) {{
                    const float * fp = (const float *)(a_b + (u64)row * a_nb1);
                    float f[8];
                    #pragma unroll
                    for (u32 j = 0u; j < 8u; ++j) f[j] = (k0 + j < k) ? fp[k0 + j] : 0.0f;
                    {dst_var} = (u32x4){{pack_f16x2_(f[0],f[1]),pack_f16x2_(f[2],f[3]),pack_f16x2_(f[4],f[5]),pack_f16x2_(f[6],f[7])}};
                }}
            }}"""
        if tname == "q8_0":
            cond = "true" if inb_fast else f"(row < n && ({kb_expr}) < k)"
            aos_body = f"""                    const u8 * bp = a_b + (u64)row * {nb1_var} + (u64)(({kb_expr}) >> 5) * 34u;
                    f16 dh = *(const f16_u *)bp;
                    f16x2 d2 = {{dh, dh}};
                    u32 q0 = *(const u32_u *)(bp + 2u + g4*8u), q1 = *(const u32_u *)(bp + 6u + g4*8u);
                    u32x2 p0 = w9b_pack_q8_(q0, d2), p1 = w9b_pack_q8_(q1, d2);
                    {dst_var} = (u32x4){{p0[0], p0[1], p1[0], p1[1]}};"""
            soa_body = f"""                    const u32 kb_u = ({kb_expr});
                    const u32 kt = kb_u >> 6, sub = (kb_u >> 5) & 1u, rl = row & 15u;
                    const u8 * tbase = a_rt_base{pass_idx} + (u64)kt * 1088u;
                    f16 dh = *(const f16 *)(tbase + 1024u + rl * 4u + sub * 2u);
                    f16x2 d2 = {{dh, dh}};
                    u32x2 qv = *(const u32x2 *)(tbase + rl * 64u + sub * 32u + g4 * 8u);
                    u32x2 p0 = w9b_pack_q8_(qv[0], d2), p1 = w9b_pack_q8_(qv[1], d2);
                    {dst_var} = (u32x4){{p0[0], p0[1], p1[0], p1[1]}};"""
            return _wrap_soa(cond, aos_body, soa_body)
        if tname == "q4_0":
            cond = "true" if inb_fast else f"(row < n && ({kb_expr}) < k)"
            aos_body = f"""                    const u8 * bp = a_b + (u64)row * {nb1_var} + (u64)(({kb_expr}) >> 5) * 18u;
                    f16 dh = *(const f16_u *)bp;
                    f16x2 d2 = {{dh, dh}};
                    const u8 * qp = bp + 2u + (g4 & 1u) * 8u;
                    u32 w0 = *(const u32_u *)qp, w1 = *(const u32_u *)(qp + 4u);
                    u32x2 p0 = (g4 & 2u) ? w9b_pack_q4_hi_(w0, d2) : w9b_pack_q4_lo_(w0, d2);
                    u32x2 p1 = (g4 & 2u) ? w9b_pack_q4_hi_(w1, d2) : w9b_pack_q4_lo_(w1, d2);
                    {dst_var} = (u32x4){{p0[0], p0[1], p1[0], p1[1]}};"""
            soa_body = f"""                    const u32 kb_u = ({kb_expr});
                    const u32 kt = kb_u >> 6, sub = (kb_u >> 5) & 1u, rl = row & 15u;
                    const u8 * tbase = a_rt_base{pass_idx} + (u64)kt * 576u;
                    f16 dh = *(const f16 *)(tbase + 512u + rl * 4u + sub * 2u);
                    f16x2 d2 = {{dh, dh}};
                    u32x2 wv = *(const u32x2 *)(tbase + rl * 32u + sub * 16u + (g4 & 1u) * 8u);
                    u32x2 p0 = (g4 & 2u) ? w9b_pack_q4_hi_(wv[0], d2) : w9b_pack_q4_lo_(wv[0], d2);
                    u32x2 p1 = (g4 & 2u) ? w9b_pack_q4_hi_(wv[1], d2) : w9b_pack_q4_lo_(wv[1], d2);
                    {dst_var} = (u32x4){{p0[0], p0[1], p1[0], p1[1]}};"""
            return _wrap_soa(cond, aos_body, soa_body)
        if tname == "q4_1":
            cond = "true" if inb_fast else f"(row < n && ({kb_expr}) < k)"
            return f"""            u32x4 {dst_var} = {{0,0,0,0}};
            {{
                const u32 row = m_tile * 128u + sr0 + {row_off}u;
                if ({cond}) {{
                    const u8 * bp = a_b + (u64)row * a_nb1 + (u64)(({kb_expr}) >> 5) * 20u;
                    f16 dh = *(const f16_u *)bp, mh = *(const f16_u *)(bp + 2u);
                    f16x2 dv = {{dh, dh}}, mv = {{mh, mh}};
                    const u8 * qp = bp + 4u + (g4 & 1u) * 8u;
                    u32 sh = (g4 & 2u) ? 4u : 0u;
                    u32 w0 = ((*(const u32_u *)qp) >> sh) & 0x0f0f0f0fu;
                    u32 w1 = ((*(const u32_u *)(qp + 4u)) >> sh) & 0x0f0f0f0fu;
                    u32x2 p0 = w9b_pack_u8_fma_(w0, dv, mv), p1 = w9b_pack_u8_fma_(w1, dv, mv);
                    {dst_var} = (u32x4){{p0[0], p0[1], p1[0], p1[1]}};
                }}
            }}"""
        if tname == "q5_0":
            cond = "true" if inb_fast else f"(row < n && ({kb_expr}) < k)"
            return f"""            u32x4 {dst_var} = {{0,0,0,0}};
            {{
                const u32 row = m_tile * 128u + sr0 + {row_off}u;
                if ({cond}) {{
                    const u8 * bp = a_b + (u64)row * a_nb1 + (u64)(({kb_expr}) >> 5) * 22u;
                    f16 dh = *(const f16_u *)bp;
                    u32 qh = (*(const u32_u *)(bp + 2u)) >> (g4 * 8u);
                    const u8 * qp = bp + 6u + (g4 & 1u) * 8u;
                    u32 sh = (g4 & 2u) ? 4u : 0u;
                    u32 w0 = (*(const u32_u *)qp) >> sh, w1 = (*(const u32_u *)(qp + 4u)) >> sh;
                    {dst_var} = (u32x4){{
                        pack_f16_mul_i8_(dh,(i8)((i32)((w0&15u)|((qh&1u)<<4))-16),(i8)((i32)(((w0>>8)&15u)|(((qh>>1)&1u)<<4))-16)),
                        pack_f16_mul_i8_(dh,(i8)((i32)(((w0>>16)&15u)|(((qh>>2)&1u)<<4))-16),(i8)((i32)(((w0>>24)&15u)|(((qh>>3)&1u)<<4))-16)),
                        pack_f16_mul_i8_(dh,(i8)((i32)((w1&15u)|(((qh>>4)&1u)<<4))-16),(i8)((i32)(((w1>>8)&15u)|(((qh>>5)&1u)<<4))-16)),
                        pack_f16_mul_i8_(dh,(i8)((i32)(((w1>>16)&15u)|(((qh>>6)&1u)<<4))-16),(i8)((i32)(((w1>>24)&15u)|(((qh>>7)&1u)<<4))-16))}};
                }}
            }}"""
        if tname == "q5_1":
            cond = "true" if inb_fast else f"(row < n && ({kb_expr}) < k)"
            aos_body = f"""                    const u8 * bp = a_b + (u64)row * {nb1_var} + (u64)(({kb_expr}) >> 5) * 24u;
                    f16 dh = *(const f16_u *)bp, mh = *(const f16_u *)(bp + 2u);
                    f16x2 dv = {{dh, dh}}, mv = {{mh, mh}};
                    u32 qh = (*(const u32_u *)(bp + 4u)) >> (g4 * 8u);
                    const u8 * qp = bp + 8u + (g4 & 1u) * 8u;
                    u32 sh = (g4 & 2u) ? 4u : 0u;
                    u32 w0 = (*(const u32_u *)qp) >> sh, w1 = (*(const u32_u *)(qp + 4u)) >> sh;
                    {dst_var} = (u32x4){{
                        pack_f16_fma_u4_(dv, mv, (w0&15u)|((qh&1u)<<4), ((w0>>8)&15u)|(((qh>>1)&1u)<<4)),
                        pack_f16_fma_u4_(dv, mv, ((w0>>16)&15u)|(((qh>>2)&1u)<<4), ((w0>>24)&15u)|(((qh>>3)&1u)<<4)),
                        pack_f16_fma_u4_(dv, mv, (w1&15u)|(((qh>>4)&1u)<<4), ((w1>>8)&15u)|(((qh>>5)&1u)<<4)),
                        pack_f16_fma_u4_(dv, mv, ((w1>>16)&15u)|(((qh>>6)&1u)<<4), ((w1>>24)&15u)|(((qh>>7)&1u)<<4))}};"""
            soa_body = f"""                    const u32 kb_u = ({kb_expr});
                    const u32 kt = kb_u >> 6, sub = (kb_u >> 5) & 1u, rl = row & 15u;
                    const u8 * tbase = a_rt_base{pass_idx} + (u64)kt * 768u;
                    u32x2 hdr = *(const u32x2 *)(tbase + 512u + rl * 16u + sub * 8u);
                    union {{ u16 u; f16 f; }} hd_, hm_; hd_.u = (u16)hdr[0]; hm_.u = (u16)(hdr[0] >> 16);
                    f16x2 dv = {{hd_.f, hd_.f}}, mv = {{hm_.f, hm_.f}};
                    u32 qh = hdr[1] >> (g4 * 8u);
                    u32x2 wv = *(const u32x2 *)(tbase + rl * 32u + sub * 16u + (g4 & 1u) * 8u);
                    u32 sh = (g4 & 2u) ? 4u : 0u;
                    u32 w0 = wv[0] >> sh, w1 = wv[1] >> sh;
                    {dst_var} = (u32x4){{
                        pack_f16_fma_u4_(dv, mv, (w0&15u)|((qh&1u)<<4), ((w0>>8)&15u)|(((qh>>1)&1u)<<4)),
                        pack_f16_fma_u4_(dv, mv, ((w0>>16)&15u)|(((qh>>2)&1u)<<4), ((w0>>24)&15u)|(((qh>>3)&1u)<<4)),
                        pack_f16_fma_u4_(dv, mv, (w1&15u)|(((qh>>4)&1u)<<4), ((w1>>8)&15u)|(((qh>>5)&1u)<<4)),
                        pack_f16_fma_u4_(dv, mv, ((w1>>16)&15u)|(((qh>>6)&1u)<<4), ((w1>>24)&15u)|(((qh>>7)&1u)<<4))}};"""
            return _wrap_soa(cond, aos_body, soa_body)
        if tname == "q3_k":
            cond = "true" if inb_fast else f"(row < n && ({kb_expr}) < k)"
            return f"""            u32x4 {dst_var} = {{0,0,0,0}};
            {{
                const u32 row = m_tile * 128u + sr0 + {row_off}u;
                if ({cond}) {{
                    const u32 kb_u = ({kb_expr});
                    const u8 * bp = a_b + (u64)row * a_nb1 + (u64)(kb_u >> 8) * 110u;
                    const u32 h = (kb_u >> 7) & 1u, j4 = (kb_u >> 5) & 3u, pos = g4 * 8u;
                    const u32 g = ((kb_u >> 4) & 14u) + (g4 >> 1);
                    u32 sc_lo = (g < 8u) ? ((u32)bp[96u + g] & 15u) : ((u32)bp[96u + (g - 8u)] >> 4);
                    u32 sc_hi = ((u32)bp[104u + (g & 3u)] >> (2u * (g >> 2))) & 3u;
                    i32 sc = (i32)(sc_lo | (sc_hi << 4)) - 32;
                    f16 dsh = (*(const f16_u *)(bp + 108u)) * (f16)sc;
                    u32 q0 = (*(const u32_u *)(bp + 32u + h*32u + pos)) >> (2u * j4);
                    u32 q1 = (*(const u32_u *)(bp + 36u + h*32u + pos)) >> (2u * j4);
                    u32 h0 = *(const u32_u *)(bp + pos), h1 = *(const u32_u *)(bp + pos + 4u);
                    u32 mb = 1u << (h * 4u + j4);
                    {dst_var} = (u32x4){{
                        pack_f16_mul_i8_(dsh, (i8)((i32)(q0&3u)-((h0&mb)?0:4)), (i8)((i32)((q0>>8)&3u)-(((h0>>8)&mb)?0:4))),
                        pack_f16_mul_i8_(dsh, (i8)((i32)((q0>>16)&3u)-(((h0>>16)&mb)?0:4)), (i8)((i32)((q0>>24)&3u)-(((h0>>24)&mb)?0:4))),
                        pack_f16_mul_i8_(dsh, (i8)((i32)(q1&3u)-((h1&mb)?0:4)), (i8)((i32)((q1>>8)&3u)-(((h1>>8)&mb)?0:4))),
                        pack_f16_mul_i8_(dsh, (i8)((i32)((q1>>16)&3u)-(((h1>>16)&mb)?0:4)), (i8)((i32)((q1>>24)&3u)-(((h1>>24)&mb)?0:4)))}};
                }}
            }}"""
        if tname == "q4_k":
            cond = "true" if inb_fast else f"(row < n && ({kb_expr}) < k)"
            aos_body = f"""                    const u32 kb_u = ({kb_expr});
                    const u8 * bp = a_b + (u64)row * {nb1_var} + (u64)(kb_u >> 8) * 144u;
                    const u32 is = (kb_u >> 5) & 7u, chunk = is >> 1;
                    u32 sc, mn; get_scale_min_k4((i32)is, bp + 4u, &sc, &mn);
                    f16 dsc = (*(const f16_u *)bp) * (f16)(u16)sc;
                    f16 dmn = -(*(const f16_u *)(bp + 2u)) * (f16)(u16)mn;
                    f16x2 dscv = {{dsc, dsc}}, dmnv = {{dmn, dmn}};
                    const u8 * qp = bp + 16u + chunk * 32u + g4 * 8u;
                    u32 sh = (is & 1u) ? 4u : 0u;
                    u32 w0 = ((*(const u32_u *)qp) >> sh) & 0x0f0f0f0fu;
                    u32 w1 = ((*(const u32_u *)(qp + 4u)) >> sh) & 0x0f0f0f0fu;
                    u32x2 p0 = w9b_pack_u8_fma_(w0, dscv, dmnv), p1 = w9b_pack_u8_fma_(w1, dscv, dmnv);
                    {dst_var} = (u32x4){{p0[0], p0[1], p1[0], p1[1]}};"""
            soa_body = f"""                    const u32 kb_u = ({kb_expr});
                    const u32 sb = kb_u >> 8, rl = row & 15u;
                    const u32 is = (kb_u >> 5) & 7u, chunk = is >> 1;
                    const u8 * tbase = a_rt_base{pass_idx} + (u64)sb * 2304u;
                    u32x4 hdr = *(const u32x4 *)(tbase + 2048u + rl * 16u);
                    union {{ u32 u; f16x2 f; }} h0u; h0u.u = hdr[0];
                    u32 p01 = (chunk == 0u) ? hdr[1] : __builtin_amdgcn_alignbit(hdr[2], hdr[1], 24u);
                    u32 p23 = (chunk == 2u) ? __builtin_amdgcn_alignbit(hdr[3], hdr[2], 16u) : (hdr[3] >> 8u);
                    u32 pk = ((chunk < 2u) ? p01 : p23) >> ((is & 1u) ? 12u : 0u);
                    const u32 sc = pk & 63u, mn = (pk >> 6u) & 63u;
                    f16 dsc = h0u.f[0] * (f16)(u16)sc;
                    f16 dmn = -h0u.f[1] * (f16)(u16)mn;
                    f16x2 dscv = {{dsc, dsc}}, dmnv = {{dmn, dmn}};
                    u32x2 wv = *(const u32x2 *)(tbase + rl * 128u + chunk * 32u + g4 * 8u);
                    u32 sh = (is & 1u) ? 4u : 0u;
                    u32 w0 = (wv[0] >> sh) & 0x0f0f0f0fu;
                    u32 w1 = (wv[1] >> sh) & 0x0f0f0f0fu;
                    u32x2 p0 = w9b_pack_u8_fma_(w0, dscv, dmnv), p1 = w9b_pack_u8_fma_(w1, dscv, dmnv);
                    {dst_var} = (u32x4){{p0[0], p0[1], p1[0], p1[1]}};"""
            return _wrap_soa(cond, aos_body, soa_body)
        if tname == "q5_k":
            cond = "true" if inb_fast else f"(row < n && ({kb_expr}) < k)"
            aos_body = f"""                    const u32 kb_u = ({kb_expr});
                    const u8 * bp = a_b + (u64)row * {nb1_var} + (u64)(kb_u >> 8) * 176u;
                    const u32 sbi = (kb_u >> 5) & 7u, j = sbi >> 1, is_hi = sbi & 1u;
                    u32 sc, mm; get_scale_min_k4((i32)sbi, bp + 4u, &sc, &mm);
                    f16 dsc = (*(const f16_u *)bp) * (f16)(u16)sc;
                    f16 dmn = -(*(const f16_u *)(bp + 2u)) * (f16)(u16)mm;
                    f16x2 dscv = {{dsc, dsc}}, dmnv = {{dmn, dmn}};
                    u32 qoff = g4 * 8u;
                    u32 sh = is_hi ? 4u : 0u;
                    u32 w0 = (*(const u32_u *)(bp + 48u + j * 32u + qoff)) >> sh;
                    u32 w1 = (*(const u32_u *)(bp + 52u + j * 32u + qoff)) >> sh;
                    u32 h0 = *(const u32_u *)(bp + 16u + qoff), h1 = *(const u32_u *)(bp + 20u + qoff);
                    u32 q0 = (w0 & 0x0f0f0f0fu) | (((h0 >> sbi) & 0x01010101u) << 4);
                    u32 q1 = (w1 & 0x0f0f0f0fu) | (((h1 >> sbi) & 0x01010101u) << 4);
                    u32x2 p0 = w9b_pack_u8_fma_(q0, dscv, dmnv), p1 = w9b_pack_u8_fma_(q1, dscv, dmnv);
                    {dst_var} = (u32x4){{p0[0], p0[1], p1[0], p1[1]}};"""
            soa_body = f"""                    const u32 kb_u = ({kb_expr});
                    const u32 sb = kb_u >> 8, rl = row & 15u;
                    const u32 sbi = (kb_u >> 5) & 7u, j = sbi >> 1, is_hi = sbi & 1u;
                    const u8 * tbase = a_rt_base{pass_idx} + (u64)sb * 2816u;
                    u32x4 hdr = *(const u32x4 *)(tbase + 2560u + rl * 16u);
                    union {{ u32 u; f16x2 f; }} h0u; h0u.u = hdr[0];
                    u32 p01 = (j == 0u) ? hdr[1] : __builtin_amdgcn_alignbit(hdr[2], hdr[1], 24u);
                    u32 p23 = (j == 2u) ? __builtin_amdgcn_alignbit(hdr[3], hdr[2], 16u) : (hdr[3] >> 8u);
                    u32 pk = ((j < 2u) ? p01 : p23) >> (is_hi ? 12u : 0u);
                    const u32 sc = pk & 63u, mm = (pk >> 6u) & 63u;
                    f16 dsc = h0u.f[0] * (f16)(u16)sc;
                    f16 dmn = -h0u.f[1] * (f16)(u16)mm;
                    f16x2 dscv = {{dsc, dsc}}, dmnv = {{dmn, dmn}};
                    u32 qoff = g4 * 8u;
                    u32 sh = is_hi ? 4u : 0u;
                    u32x2 wv = *(const u32x2 *)(tbase + rl * 128u + j * 32u + qoff);
                    u32x2 hv = *(const u32x2 *)(tbase + 2048u + rl * 32u + qoff);
                    u32 w0 = wv[0] >> sh, w1 = wv[1] >> sh;
                    u32 q0 = (w0 & 0x0f0f0f0fu) | (((hv[0] >> sbi) & 0x01010101u) << 4);
                    u32 q1 = (w1 & 0x0f0f0f0fu) | (((hv[1] >> sbi) & 0x01010101u) << 4);
                    u32x2 p0 = w9b_pack_u8_fma_(q0, dscv, dmnv), p1 = w9b_pack_u8_fma_(q1, dscv, dmnv);
                    {dst_var} = (u32x4){{p0[0], p0[1], p1[0], p1[1]}};"""
            return _wrap_soa(cond, aos_body, soa_body)
        if tname == "q6_k":
            cond = "true" if inb_fast else f"(row < n && ({kb_expr}) < k)"
            aos_body = f"""                    const u32 kb_u = ({kb_expr});
                    const u8 * bp = a_b + (u64)row * {nb1_var} + (u64)(kb_u >> 8) * 210u;
                    const u32 h = (kb_u >> 7) & 1u, q_idx = (kb_u >> 5) & 3u, l0 = g4 * 8u;
                    f16 dsh = (*(const f16_u *)(bp + 208u)) * (f16)((const i8 *)(bp + 192u))[((kb_u >> 4) & 14u) + (g4 >> 1)];
                    f16 m32 = dsh * (f16)(-32.0f);
                    f16x2 dshv = {{dsh, dsh}}, m32v = {{m32, m32}};
                    const u8 * qlp = bp + h * 64u + ((q_idx & 1u) ? 32u : 0u) + l0;
                    const u8 * qhp = bp + 128u + h * 32u + l0;
                    const u32 ql_sh = (q_idx >= 2u) ? 4u : 0u, qh_sh = q_idx * 2u;
                    u32 ql0 = (*(const u32_u *)qlp) >> ql_sh, ql1 = (*(const u32_u *)(qlp + 4u)) >> ql_sh;
                    u32 qh0 = (*(const u32_u *)qhp) >> qh_sh, qh1 = (*(const u32_u *)(qhp + 4u)) >> qh_sh;
                    u32 q0 = (ql0 & 0x0f0f0f0fu) | ((qh0 & 0x03030303u) << 4);
                    u32 q1 = (ql1 & 0x0f0f0f0fu) | ((qh1 & 0x03030303u) << 4);
                    u32x2 p0 = w9b_pack_u8_fma_(q0, dshv, m32v), p1 = w9b_pack_u8_fma_(q1, dshv, m32v);
                    {dst_var} = (u32x4){{p0[0], p0[1], p1[0], p1[1]}};"""
            soa_body = f"""                    const u32 kb_u = ({kb_expr});
                    const u32 sb = kb_u >> 8, rl = row & 15u;
                    const u32 h = (kb_u >> 7) & 1u, q_idx = (kb_u >> 5) & 3u, l0 = g4 * 8u;
                    const u8 * tbase = a_rt_base{pass_idx} + (u64)sb * 3360u;
                    f16 dsh = (*(const f16 *)(tbase + 3328u + rl * 2u)) * (f16)((const i8 *)(tbase + 3072u + rl * 16u))[((kb_u >> 4) & 14u) + (g4 >> 1)];
                    f16 m32 = dsh * (f16)(-32.0f);
                    f16x2 dshv = {{dsh, dsh}}, m32v = {{m32, m32}};
                    u32x2 qlv = *(const u32x2 *)(tbase + rl * 128u + h * 64u + ((q_idx & 1u) ? 32u : 0u) + l0);
                    u32x2 qhv = *(const u32x2 *)(tbase + 2048u + rl * 64u + h * 32u + l0);
                    const u32 ql_sh = (q_idx >= 2u) ? 4u : 0u, qh_sh = q_idx * 2u;
                    u32 ql0 = qlv[0] >> ql_sh, ql1 = qlv[1] >> ql_sh;
                    u32 qh0 = qhv[0] >> qh_sh, qh1 = qhv[1] >> qh_sh;
                    u32 q0 = (ql0 & 0x0f0f0f0fu) | ((qh0 & 0x03030303u) << 4);
                    u32 q1 = (ql1 & 0x0f0f0f0fu) | ((qh1 & 0x03030303u) << 4);
                    u32x2 p0 = w9b_pack_u8_fma_(q0, dshv, m32v), p1 = w9b_pack_u8_fma_(q1, dshv, m32v);
                    {dst_var} = (u32x4){{p0[0], p0[1], p1[0], p1[1]}};"""
            return _wrap_soa(cond, aos_body, soa_body)
        if tname == "mxfp4":
            cond = "true" if inb_fast else f"(row < n && ({kb_expr}) < k)"
            aos_body = f"""                    const u8 * bp = a_b + (u64)row * {nb1_var} + (u64)(({kb_expr}) >> 5) * 17u;
                    const u32 e8 = bp[0];
                    f16 dh = (f16) e8m0_half((u8)e8);
                    f16x2 dv = {{dh, dh}};
                    const u8 * qp = bp + 1u + (g4 & 1u) * 8u;
                    u32 w0 = *(const u32_u *)qp, w1 = *(const u32_u *)(qp + 4u);
                    if (__builtin_expect(e8 >= 113u && e8 <= 140u, 1)) {{
                        u32x2 a0 = (g4 & 2u) ? w13c_fp4_hi_f16x4_(w0, dv) : w13c_fp4_lo_f16x4_(w0, dv);
                        u32x2 a1 = (g4 & 2u) ? w13c_fp4_hi_f16x4_(w1, dv) : w13c_fp4_lo_f16x4_(w1, dv);
                        {dst_var} = (u32x4){{a0[0], a0[1], a1[0], a1[1]}};
                    }} else {{
                        u32 sh = (g4 & 2u) ? 4u : 0u;
                        w0 >>= sh; w1 >>= sh;
                        {dst_var} = (u32x4){{
                            pack_fp4_pair_e_(e8, dv, w0&15u, (w0>>8)&15u), pack_fp4_pair_e_(e8, dv, (w0>>16)&15u, (w0>>24)&15u),
                            pack_fp4_pair_e_(e8, dv, w1&15u, (w1>>8)&15u), pack_fp4_pair_e_(e8, dv, (w1>>16)&15u, (w1>>24)&15u)}};
                    }}"""
            soa_body = f"""                    const u32 kb_u = ({kb_expr});
                    const u32 kt = kb_u >> 6, sub = (kb_u >> 5) & 1u, rl = row & 3u;
                    const u8 * tbase = a_rt_base{pass_idx} + (u64)kt * 136u;
                    const u32 e8 = (u32)tbase[128u + rl * 2u + sub];
                    f16 dh = (f16) e8m0_half((u8)e8);
                    f16x2 dv = {{dh, dh}};
                    u32x2 wv = *(const u32x2 *)(tbase + rl * 32u + sub * 16u + (g4 & 1u) * 8u);
                    u32 w0 = wv[0], w1 = wv[1];
                    if (__builtin_expect(e8 >= 113u && e8 <= 140u, 1)) {{
                        u32x2 a0 = (g4 & 2u) ? w13c_fp4_hi_f16x4_(w0, dv) : w13c_fp4_lo_f16x4_(w0, dv);
                        u32x2 a1 = (g4 & 2u) ? w13c_fp4_hi_f16x4_(w1, dv) : w13c_fp4_lo_f16x4_(w1, dv);
                        {dst_var} = (u32x4){{a0[0], a0[1], a1[0], a1[1]}};
                    }} else {{
                        u32 sh = (g4 & 2u) ? 4u : 0u;
                        w0 >>= sh; w1 >>= sh;
                        {dst_var} = (u32x4){{
                            pack_fp4_pair_e_(e8, dv, w0&15u, (w0>>8)&15u), pack_fp4_pair_e_(e8, dv, (w0>>16)&15u, (w0>>24)&15u),
                            pack_fp4_pair_e_(e8, dv, w1&15u, (w1>>8)&15u), pack_fp4_pair_e_(e8, dv, (w1>>16)&15u, (w1>>24)&15u)}};
                    }}"""
            return _wrap_soa(cond, aos_body, soa_body)
        if tname == "iq4_nl":
            cond = "true" if inb_fast else f"(row < n && ({kb_expr}) < k)"
            return f"""            u32x4 {dst_var} = {{0,0,0,0}};
            {{
                const u32 row = m_tile * 128u + sr0 + {row_off}u;
                if ({cond}) {{
                    const u8 * bp = a_b + (u64)row * a_nb1 + (u64)(({kb_expr}) >> 5) * 18u;
                    f16 dh = *(const f16_u *)bp;
                    f16x2 dv = {{dh, dh}};
                    const u8 * qp = bp + 2u + (g4 & 1u) * 8u;
                    u32 sh = (g4 & 2u) ? 4u : 0u;
                    u32 w0 = (*(const u32_u *)qp) >> sh, w1 = (*(const u32_u *)(qp + 4u)) >> sh;
                    {dst_var} = (u32x4){{
                        pack_iq4nl_pair_(dv, w0&15u, (w0>>8)&15u), pack_iq4nl_pair_(dv, (w0>>16)&15u, (w0>>24)&15u),
                        pack_iq4nl_pair_(dv, w1&15u, (w1>>8)&15u), pack_iq4nl_pair_(dv, (w1>>16)&15u, (w1>>24)&15u)}};
                }}
            }}"""
        if tname == "iq4_xs":
            cond = "true" if inb_fast else f"(row < n && ({kb_expr}) < k)"
            return f"""            u32x4 {dst_var} = {{0,0,0,0}};
            {{
                const u32 row = m_tile * 128u + sr0 + {row_off}u;
                if ({cond}) {{
                    const u32 kb_u = ({kb_expr});
                    const u8 * bp = a_b + (u64)row * a_nb1 + (u64)(kb_u >> 8) * 136u;
                    const u32 ib = (kb_u >> 5) & 7u;
                    u32 sh_u = *(const u16_u *)(bp + 2u);
                    u32 ls = (((u32)bp[4u + (ib >> 1)] >> (4u * (ib & 1u))) & 15u) | (((sh_u >> (2u * ib)) & 3u) << 4);
                    f16 dl = (*(const f16_u *)bp) * (f16)((i32)ls - 32);
                    f16x2 dv = {{dl, dl}};
                    const u8 * qp = bp + 8u + ib * 16u + (g4 & 1u) * 8u;
                    u32 sh = (g4 & 2u) ? 4u : 0u;
                    u32 w0 = (*(const u32_u *)qp) >> sh, w1 = (*(const u32_u *)(qp + 4u)) >> sh;
                    {dst_var} = (u32x4){{
                        pack_iq4nl_pair_(dv, w0&15u, (w0>>8)&15u), pack_iq4nl_pair_(dv, (w0>>16)&15u, (w0>>24)&15u),
                        pack_iq4nl_pair_(dv, w1&15u, (w1>>8)&15u), pack_iq4nl_pair_(dv, (w1>>16)&15u, (w1>>24)&15u)}};
                }}
            }}"""
        if tname == "f8_e4m3":
            cond = "true" if inb_fast else f"(row < n && k0 < k)"
            return f"""            u32x4 {dst_var} = {{0,0,0,0}};
            {{
                const u32 row = m_tile * 128u + sr0 + {row_off}u;
                const u32 k0 = ({kb_expr}) + g4 * 8u;
                if ({cond}) {{
                    const u8 * bp = a_b + (u64)row * a_nb1 + (u64)k0;
                    u32 w0 = *(const u32_u *)bp, w1 = *(const u32_u *)(bp + 4u);
                    {dst_var} = (u32x4){{
                        f8_e4m3_to_h16_fast_(w0 & 255u) | (f8_e4m3_to_h16_fast_((w0 >> 8) & 255u) << 16),
                        f8_e4m3_to_h16_fast_((w0 >> 16) & 255u) | (f8_e4m3_to_h16_fast_(w0 >> 24) << 16),
                        f8_e4m3_to_h16_fast_(w1 & 255u) | (f8_e4m3_to_h16_fast_((w1 >> 8) & 255u) << 16),
                        f8_e4m3_to_h16_fast_((w1 >> 16) & 255u) | (f8_e4m3_to_h16_fast_(w1 >> 24) << 16)}};
                }}
            }}"""
        if tname == "nvfp4":
            cond = "true" if inb_fast else f"(row < n && k0 < k)"
            return f"""            u32x4 {dst_var} = {{0,0,0,0}};
            {{
                const u32 row = m_tile * 128u + sr0 + {row_off}u;
                const u32 k0 = ({kb_expr}) + g4 * 8u;
                if ({cond}) {{
                    const u8 * bp = a_b + (u64)row * a_nb1 + (u64)(k0 >> 6) * 36u;
                    const u32 off = k0 & 63u, sub = off >> 4;
                    f16 dh = ue4m3_to_f16_fast_(bp[sub]);
                    f16x2 dv = {{dh, dh}};
                    const u8 * qp = bp + 4u + sub * 8u;
                    u32 w0 = *(const u32_u *)qp, w1 = *(const u32_u *)(qp + 4u);
                    u32x2 a0 = (off & 8u) ? w13c_fp4_hi_f16x4_(w0, dv) : w13c_fp4_lo_f16x4_(w0, dv);
                    u32x2 a1 = (off & 8u) ? w13c_fp4_hi_f16x4_(w1, dv) : w13c_fp4_lo_f16x4_(w1, dv);
                    {dst_var} = (u32x4){{a0[0], a0[1], a1[0], a1[1]}};
                }}
            }}"""
        if tname == "tq1_0":
            cond = "true" if inb_fast else f"(row < n && k0 < k)"
            return f"""            u32x4 {dst_var} = {{0,0,0,0}};
            {{
                const u32 row = m_tile * 128u + sr0 + {row_off}u;
                const u32 k0 = ({kb_expr}) + g4 * 8u;
                if ({cond}) {{
                    const u8 * bp = a_b + (u64)row * a_nb1 + (u64)(k0 >> 8) * 54u;
                    f16 dh = *(const f16_u *)(bp + 52u);
                    f16x2 d2 = {{dh, dh}}, m1v = {{(f16)-1025.0f, (f16)-1025.0f}};
                    const u32 j = k0 & 255u;
                    const bool is_t = (j >= 240u);
                    const bool is_m = (j >= 160u);
                    const u32 jj_m = j - 160u, jj_t = j - 240u;
                    const u8 * qp = is_t ? (bp + 48u) : (is_m ? (bp + 32u + (jj_m & 15u)) : (bp + (j & 31u)));
                    const u32 p3a = is_t ? pow3_(jj_t >> 2) : (is_m ? pow3_(jj_m >> 4) : pow3_(j >> 5));
                    const u32 p3b = is_t ? pow3_((jj_t + 4u) >> 2) : p3a;
                    u32 w0 = *(const u32_u *)qp;
                    u32 w1 = *(const u32_u *)(is_t ? qp : (qp + 4u));
                    u32x2 p0 = wmma_pack_u8_off_(wmma_tq_swar4_(w0, p3a), d2, m1v);
                    u32x2 p1 = wmma_pack_u8_off_(wmma_tq_swar4_(w1, p3b), d2, m1v);
                    {dst_var} = (u32x4){{p0[0], p0[1], p1[0], p1[1]}};
                }}
            }}"""
        if tname == "ptq1_0":
            cond = "true" if inb_fast else f"(row < n && k0 < k)"
            return f"""            u32x4 {dst_var} = {{0,0,0,0}};
            {{
                const u32 row = m_tile * 128u + sr0 + {row_off}u;
                const u32 k0 = ({kb_expr}) + g4 * 8u;
                if ({cond}) {{
                    const u8 * bp = a_b + (u64)row * a_nb1 + (u64)(k0 >> 7) * 28u;
                    f16 dh = *(const f16_u *)(bp + 26u);
                    f16x2 d2 = {{dh, dh}}, m1v = {{(f16)-1025.0f, (f16)-1025.0f}};
                    const u32 j = k0 & 127u;
                    u32 q0, q1;
                    if (j < 120u) {{
                        const bool is_m = (j >= 80u);
                        const u32 jj_m = j - 80u;
                        const u8 * qp = is_m ? (bp + 16u + (jj_m & 7u)) : (bp + (j & 15u));
                        const u32 p3 = is_m ? pow3_(jj_m >> 3) : pow3_(j >> 4);
                        q0 = wmma_tq_swar4_(*(const u32_u *)qp, p3);
                        q1 = wmma_tq_swar4_(*(const u32_u *)(qp + 4u), p3);
                    }} else {{
                        u32 q24 = (u32)*(const u16_u *)(bp + 24u);
                        q0 = (wmma_tq_swar4_(q24, 1u) & 0xffffu) | ((wmma_tq_swar4_(q24, 3u) & 0xffffu) << 16);
                        q1 = (wmma_tq_swar4_(q24, 9u) & 0xffffu) | ((wmma_tq_swar4_(q24, 27u) & 0xffffu) << 16);
                    }}
                    u32x2 p0 = wmma_pack_u8_off_(q0, d2, m1v);
                    u32x2 p1 = wmma_pack_u8_off_(q1, d2, m1v);
                    {dst_var} = (u32x4){{p0[0], p0[1], p1[0], p1[1]}};
                }}
            }}"""
        if tname == "q1_0":
            cond = "true" if inb_fast else f"(row < n && k0 < k)"
            return f"""            u32x4 {dst_var} = {{0,0,0,0}};
            {{
                const u32 row = m_tile * 128u + sr0 + {row_off}u;
                const u32 k0 = ({kb_expr}) + g4 * 8u;
                if ({cond}) {{
                    const u8 * bp = a_b + (u64)row * a_nb1 + (u64)(k0 >> 7) * 18u;
                    const u16 dp = *(const u16_u *)bp;
                    const u16 dn = (u16)(dp ^ 0x8000u);
                    const u32 qb = bp[2u + ((k0 & 127u) >> 3)];
                    {dst_var} = (u32x4){{
                        (u32)((qb &  1u) ? dp : dn) | ((u32)((qb &   2u) ? dp : dn) << 16),
                        (u32)((qb &  4u) ? dp : dn) | ((u32)((qb &   8u) ? dp : dn) << 16),
                        (u32)((qb & 16u) ? dp : dn) | ((u32)((qb &  32u) ? dp : dn) << 16),
                        (u32)((qb & 64u) ? dp : dn) | ((u32)((qb & 128u) ? dp : dn) << 16)}};
                }}
            }}"""
        if tname == "q2_0":
            cond = "true" if inb_fast else f"(row < n && k0 < k)"
            return f"""            u32x4 {dst_var} = {{0,0,0,0}};
            {{
                const u32 row = m_tile * 128u + sr0 + {row_off}u;
                const u32 k0 = ({kb_expr}) + g4 * 8u;
                if ({cond}) {{
                    const u8 * bp = a_b + (u64)row * a_nb1 + (u64)(k0 >> 6) * 18u;
                    f16 dh = *(const f16_u *)bp;
                    f16x2 d2 = {{dh, dh}}, m1v = {{(f16)-1025.0f, (f16)-1025.0f}};
                    const u32 q16 = (u32)*(const u16_u *)(bp + 2u + ((k0 & 63u) >> 2));
                    const u32 b0 = q16 & 255u, b1 = q16 >> 8;
                    const u32 q0 = (((b0 & 0xfu) * 0x41u) & 0x0303u) | (((b0 & 0xf0u) * 0x41000u) & 0x03030000u);
                    const u32 q1 = (((b1 & 0xfu) * 0x41u) & 0x0303u) | (((b1 & 0xf0u) * 0x41000u) & 0x03030000u);
                    u32x2 p0 = wmma_pack_u8_off_(q0, d2, m1v), p1 = wmma_pack_u8_off_(q1, d2, m1v);
                    {dst_var} = (u32x4){{p0[0], p0[1], p1[0], p1[1]}};
                }}
            }}"""
        if tname == "q2_k":
            cond = "true" if inb_fast else f"(row < n && k0 < k)"
            return f"""            u32x4 {dst_var} = {{0,0,0,0}};
            {{
                const u32 row = m_tile * 128u + sr0 + {row_off}u;
                const u32 k0 = ({kb_expr}) + g4 * 8u;
                if ({cond}) {{
                    const u8 * bp = a_b + (u64)row * a_nb1 + (u64)(k0 >> 8) * 84u;
                    const u32 off = k0 & 255u, h = off >> 7, jl = off & 127u, j4 = jl >> 5, pos = jl & 31u;
                    const u32 sc = bp[h * 8u + j4 * 2u + (pos >> 4)];
                    f16 dsc = (*(const f16_u *)(bp + 80u)) * (f16)(u16)(sc & 15u);
                    f16 dmn = -(*(const f16_u *)(bp + 82u)) * (f16)(u16)(sc >> 4);
                    f16x2 dscv = {{dsc, dsc}}, dmnv = {{dmn, dmn}};
                    u32x2 wv = *(const wmma_u32x2_u *)(bp + 16u + h * 32u + pos);
                    const u32 sh = 2u * j4;
                    u32x2 p0 = w9b_pack_u8_fma_((wv[0] >> sh) & 0x03030303u, dscv, dmnv);
                    u32x2 p1 = w9b_pack_u8_fma_((wv[1] >> sh) & 0x03030303u, dscv, dmnv);
                    {dst_var} = (u32x4){{p0[0], p0[1], p1[0], p1[1]}};
                }}
            }}"""
        if tname == "iq3_xxs":
            cond = "true" if inb_fast else f"(row < n && k0 < k)"
            return f"""            u32x4 {dst_var} = {{0,0,0,0}};
            {{
                const u32 row = m_tile * 128u + sr0 + {row_off}u;
                const u32 k0 = ({kb_expr}) + g4 * 8u;
                if ({cond}) {{
                    const u8 * bp = a_b + (u64)row * a_nb1 + (u64)(k0 >> 8) * 98u;
                    const u32 off = k0 & 255u, ib = off >> 5, l = (off >> 3) & 3u;
                    const u32 ss = *(const u32_u *)(bp + 66u + 4u * ib);
                    f16 db = (f16)(fp16_to_f32(*(const u16_u *)bp) * (0.5f + (float)(ss >> 28)) * 0.5f);
                    const u32 signs = ksigns_iq2xs[(ss >> (7u * l)) & 127u];
                    const u32 idx = (u32)*(const u16_u *)(bp + 2u + 8u * ib + 2u * l);
                    const u32 g0 = iq3xxs_grid[idx & 255u], g1 = iq3xxs_grid[idx >> 8];
                    #define IQ3X_V_(G_,B_,S_) ((i8)((S_) ? -(i32)(((G_)>>(B_))&255u) : (i32)(((G_)>>(B_))&255u)))
                    {dst_var} = (u32x4){{
                        pack_f16_mul_i8_(db, IQ3X_V_(g0,0u,signs&1u), IQ3X_V_(g0,8u,signs&2u)),
                        pack_f16_mul_i8_(db, IQ3X_V_(g0,16u,signs&4u), IQ3X_V_(g0,24u,signs&8u)),
                        pack_f16_mul_i8_(db, IQ3X_V_(g1,0u,signs&16u), IQ3X_V_(g1,8u,signs&32u)),
                        pack_f16_mul_i8_(db, IQ3X_V_(g1,16u,signs&64u), IQ3X_V_(g1,24u,signs&128u))}};
                    #undef IQ3X_V_
                }}
            }}"""
        if tname == "iq2_xxs":
            cond = "true" if inb_fast else f"(row < n && k0 < k)"
            return f"""            u32x4 {dst_var} = {{0,0,0,0}};
            {{
                const u32 row = m_tile * 128u + sr0 + {row_off}u;
                const u32 k0 = ({kb_expr}) + g4 * 8u;
                if ({cond}) {{
                    const u8 * bp = a_b + (u64)row * a_nb1 + (u64)(k0 >> 8) * 66u;
                    const u32 off = k0 & 255u, ib = off >> 5, l = (off >> 3) & 3u;
                    const u8 * base = bp + 2u + 8u * ib;
                    const u32 aux1 = *(const u32_u *)(base + 4u);
                    f16 db = (f16)(fp16_to_f32(*(const u16_u *)bp) * (0.5f + (float)(aux1 >> 28)) * 0.25f);
                    const u32 signs = ksigns_iq2xs[(aux1 >> (7u * l)) & 127u];
                    const u64 g = iq2xxs_grid[base[l]];
                    const u32 g0 = (u32)g, g1 = (u32)(g >> 32);
                    #define IQ2X_V_(G_,B_,S_) ((i8)((S_) ? -(i32)(((G_)>>(B_))&255u) : (i32)(((G_)>>(B_))&255u)))
                    {dst_var} = (u32x4){{
                        pack_f16_mul_i8_(db, IQ2X_V_(g0,0u,signs&1u), IQ2X_V_(g0,8u,signs&2u)),
                        pack_f16_mul_i8_(db, IQ2X_V_(g0,16u,signs&4u), IQ2X_V_(g0,24u,signs&8u)),
                        pack_f16_mul_i8_(db, IQ2X_V_(g1,0u,signs&16u), IQ2X_V_(g1,8u,signs&32u)),
                        pack_f16_mul_i8_(db, IQ2X_V_(g1,16u,signs&64u), IQ2X_V_(g1,24u,signs&128u))}};
                    #undef IQ2X_V_
                }}
            }}"""
        if tname == "iq2_xs":
            cond = "true" if inb_fast else f"(row < n && k0 < k)"
            return f"""            u32x4 {dst_var} = {{0,0,0,0}};
            {{
                const u32 row = m_tile * 128u + sr0 + {row_off}u;
                const u32 k0 = ({kb_expr}) + g4 * 8u;
                if ({cond}) {{
                    const u8 * bp = a_b + (u64)row * a_nb1 + (u64)(k0 >> 8) * 74u;
                    const u32 off = k0 & 255u, ib = off >> 5, l = (off >> 3) & 3u;
                    const u32 q = (u32)*(const u16_u *)(bp + 2u + 2u * (4u * ib + l));
                    const u32 sc = bp[66u + ib];
                    const u32 nib = (l < 2u) ? (sc & 15u) : (sc >> 4);
                    f16 db = (f16)(fp16_to_f32(*(const u16_u *)bp) * (0.5f + (float)nib) * 0.25f);
                    const u32 signs = ksigns_iq2xs[(q >> 9) & 127u];
                    const u64 g = iq2xs_grid[q & 511u];
                    const u32 g0 = (u32)g, g1 = (u32)(g >> 32);
                    #define IQ2XS_V_(G_,B_,S_) ((i8)((S_) ? -(i32)(((G_)>>(B_))&255u) : (i32)(((G_)>>(B_))&255u)))
                    {dst_var} = (u32x4){{
                        pack_f16_mul_i8_(db, IQ2XS_V_(g0,0u,signs&1u), IQ2XS_V_(g0,8u,signs&2u)),
                        pack_f16_mul_i8_(db, IQ2XS_V_(g0,16u,signs&4u), IQ2XS_V_(g0,24u,signs&8u)),
                        pack_f16_mul_i8_(db, IQ2XS_V_(g1,0u,signs&16u), IQ2XS_V_(g1,8u,signs&32u)),
                        pack_f16_mul_i8_(db, IQ2XS_V_(g1,16u,signs&64u), IQ2XS_V_(g1,24u,signs&128u))}};
                    #undef IQ2XS_V_
                }}
            }}"""
        if tname == "iq2_s":
            cond = "true" if inb_fast else f"(row < n && k0 < k)"
            return f"""            u32x4 {dst_var} = {{0,0,0,0}};
            {{
                const u32 row = m_tile * 128u + sr0 + {row_off}u;
                const u32 k0 = ({kb_expr}) + g4 * 8u;
                if ({cond}) {{
                    const u8 * bp = a_b + (u64)row * a_nb1 + (u64)(k0 >> 8) * 82u;
                    const u32 off = k0 & 255u, ib = off >> 5, l = (off >> 3) & 3u;
                    const u32 qh = bp[66u + ib];
                    const u32 grid_idx = (u32)bp[2u + 4u * ib + l] | ((qh << (8u - 2u * l)) & 0x300u);
                    const u32 sc = bp[74u + ib];
                    const u32 nib = (l < 2u) ? (sc & 15u) : (sc >> 4);
                    f16 db = (f16)(fp16_to_f32(*(const u16_u *)bp) * (0.5f + (float)nib) * 0.25f);
                    const u32 signs = bp[34u + 4u * ib + l];
                    const u64 g = iq2s_grid[grid_idx];
                    const u32 g0 = (u32)g, g1 = (u32)(g >> 32);
                    #define IQ2S_V_(G_,B_,S_) ((i8)((S_) ? -(i32)(((G_)>>(B_))&255u) : (i32)(((G_)>>(B_))&255u)))
                    {dst_var} = (u32x4){{
                        pack_f16_mul_i8_(db, IQ2S_V_(g0,0u,signs&1u), IQ2S_V_(g0,8u,signs&2u)),
                        pack_f16_mul_i8_(db, IQ2S_V_(g0,16u,signs&4u), IQ2S_V_(g0,24u,signs&8u)),
                        pack_f16_mul_i8_(db, IQ2S_V_(g1,0u,signs&16u), IQ2S_V_(g1,8u,signs&32u)),
                        pack_f16_mul_i8_(db, IQ2S_V_(g1,16u,signs&64u), IQ2S_V_(g1,24u,signs&128u))}};
                    #undef IQ2S_V_
                }}
            }}"""
        if tname == "iq1_s":
            cond = "true" if inb_fast else f"(row < n && k0 < k)"
            return f"""            u32x4 {dst_var} = {{0,0,0,0}};
            {{
                const u32 row = m_tile * 128u + sr0 + {row_off}u;
                const u32 k0 = ({kb_expr}) + g4 * 8u;
                if ({cond}) {{
                    const u8 * bp = a_b + (u64)row * a_nb1 + (u64)(k0 >> 8) * 50u;
                    const u32 off = k0 & 255u, ib = off >> 5, l = (off >> 3) & 3u;
                    const u32 qh = *(const u16_u *)(bp + 34u + 2u * ib);
                    const u32 grid_idx = (u32)bp[2u + 4u * ib + l] | (((qh >> (3u * l)) & 7u) << 8);
                    f16 dl = (*(const f16_u *)bp) * (f16)(2u * ((qh >> 12) & 7u) + 1u);
                    f16 delta = (qh & 0x8000u) ? (f16)(-0.125f) : (f16)(0.125f);
                    f16 off_v = dl * delta;
                    f16x2 dlv = {{dl, dl}}, ov = {{off_v, off_v}};
                    const u64 g = iq1s_grid[grid_idx];
                    const u32 g0 = (u32)g, g1 = (u32)(g >> 32);
                    #define IQ1S_P_(A_,B_) ({{ f16x2 qv = {{(f16)(i8)(A_), (f16)(i8)(B_)}}; union {{ f16x2 f; u32 w; }} u_; u_.f = dlv * qv + ov; u_.w; }})
                    {dst_var} = (u32x4){{
                        IQ1S_P_(g0&255u, (g0>>8)&255u), IQ1S_P_((g0>>16)&255u, g0>>24),
                        IQ1S_P_(g1&255u, (g1>>8)&255u), IQ1S_P_((g1>>16)&255u, g1>>24)}};
                    #undef IQ1S_P_
                }}
            }}"""
        if tname == "iq1_m":
            cond = "true" if inb_fast else f"(row < n && k0 < k)"
            return f"""            u32x4 {dst_var} = {{0,0,0,0}};
            {{
                const u32 row = m_tile * 128u + sr0 + {row_off}u;
                const u32 k0 = ({kb_expr}) + g4 * 8u;
                if ({cond}) {{
                    const u8 * bp = a_b + (u64)row * a_nb1 + (u64)(k0 >> 8) * 56u;
                    const u32 off = k0 & 255u, ib = off >> 5, l = (off >> 3) & 3u;
                    const u32 sc01 = *(const u32_u *)(bp + 48u), sc23 = *(const u32_u *)(bp + 52u);
                    union {{ u16 u; f16 f; }} du_;
                    du_.u = (u16)(((sc01 >> 12) & 0x000fu) | ((sc01 >> 24) & 0x00f0u) |
                                  ((sc23 >> 4)  & 0x0f00u) | ((sc23 >> 16) & 0xf000u));
                    const u32 sc = (u32)*(const u16_u *)(bp + 48u + 2u * (ib >> 1));
                    const u32 sh = sc >> (6u * (ib & 1u));
                    const u32 sc3 = (l < 2u) ? (sh & 7u) : ((sh >> 3) & 7u);
                    f16 dl = du_.f * (f16)(2u * sc3 + 1u);
                    const u32 qhb = bp[32u + 2u * ib + (l >> 1)];
                    const u32 qh_sh = (l & 1u) ? 4u : 0u;
                    const u32 grid_idx = (u32)bp[4u * ib + l] | ((((u32)qhb >> qh_sh) & 7u) << 8);
                    f16 delta = ((qhb >> (qh_sh + 3u)) & 1u) ? (f16)(-0.125f) : (f16)(0.125f);
                    f16 off_v = dl * delta;
                    f16x2 dlv = {{dl, dl}}, ov = {{off_v, off_v}};
                    const u64 g = iq1s_grid[grid_idx];
                    const u32 g0 = (u32)g, g1 = (u32)(g >> 32);
                    #define IQ1M_P_(A_,B_) ({{ f16x2 qv = {{(f16)(i8)(A_), (f16)(i8)(B_)}}; union {{ f16x2 f; u32 w; }} u_; u_.f = dlv * qv + ov; u_.w; }})
                    {dst_var} = (u32x4){{
                        IQ1M_P_(g0&255u, (g0>>8)&255u), IQ1M_P_((g0>>16)&255u, g0>>24),
                        IQ1M_P_(g1&255u, (g1>>8)&255u), IQ1M_P_((g1>>16)&255u, g1>>24)}};
                    #undef IQ1M_P_
                }}
            }}"""
        blk_map = {t[0]: (t[2], t[3]) for t in QTYPE_META}
        b_sz, b_bytes = blk_map[tname]
        cond = "true" if inb_fast else f"(row < n && k0 < k)"
        return f"""            u32x4 {dst_var} = {{0,0,0,0}};
            {{
                const u32 row = m_tile * 128u + sr0 + {row_off}u;
                const u32 k0 = ({kb_expr}) + g4 * 8u;
                if ({cond}) {{
                    const u8 * blk_p = a_b + (u64)row * a_nb1 + (u64)(k0 / {b_sz}u) * {b_bytes}u;
                    const u32 j0 = k0 % {b_sz}u;
                    u32 p0_ = pack_f16x2_(dq_{tname}(blk_p,(i32)(j0+0u)), dq_{tname}(blk_p,(i32)(j0+1u)));
                    u32 p1_ = pack_f16x2_(dq_{tname}(blk_p,(i32)(j0+2u)), dq_{tname}(blk_p,(i32)(j0+3u)));
                    u32 p2_ = pack_f16x2_(dq_{tname}(blk_p,(i32)(j0+4u)), dq_{tname}(blk_p,(i32)(j0+5u)));
                    u32 p3_ = pack_f16x2_(dq_{tname}(blk_p,(i32)(j0+6u)), dq_{tname}(blk_p,(i32)(j0+7u)));
                    {dst_var} = (u32x4){{p0_, p1_, p2_, p3_}};
                }}
            }}"""

    def b_load_bk32_expr(pass_idx, kb_expr, dst_var, inb_fast):
        row_off = pass_idx * 64
        if inb_fast:
            return f"            u32x4 {dst_var} = *(const u32x4 *)(b_b + (u64)(n_tile*256u + sr0 + {row_off}u) * b_nb1 + (u64)(({kb_expr}) + g4*8u) * 2u);"
        return f"            u32x4 {dst_var} = (n_tile*256u + sr0 + {row_off}u < m) ? *(const u32x4 *)(b_b + (u64)(n_tile*256u + sr0 + {row_off}u) * b_nb1 + (u64)(({kb_expr}) + g4*8u) * 2u) : (u32x4){{0,0,0,0}};"

    def run_slice_bk32(la_nm, lb_nm, ks_val, is_bf16=False):
        vt = "i16x16" if is_bf16 else "f16x16"
        lf = "lds_ld2_i16_" if is_bf16 else "lds_ld2_f16_"
        wi = "__builtin_amdgcn_wmma_f32_16x16x16_bf16_w32" if is_bf16 else "__builtin_amdgcn_wmma_f32_16x16x16_f16_w32"
        c0 = f"(({ks_val // 8}u ^ sw_r) * 8u)"
        c1 = f"(({ks_val // 8 + 1}u ^ sw_r) * 8u)"
        return f"""            {{
                const __attribute__((address_space(3))) f16 * ap0 = {la_nm} + a_r_off + {c0};
                const __attribute__((address_space(3))) f16 * ap1 = {la_nm} + a_r_off + {c1};
                const __attribute__((address_space(3))) f16 * bp0 = {lb_nm} + b_r_off + {c0};
                const __attribute__((address_space(3))) f16 * bp1 = {lb_nm} + b_r_off + {c1};
                {vt} fa0 = {lf}(ap0,           ap1);
                {vt} fa1 = {lf}(ap0 + 16u*32u, ap1 + 16u*32u);
                {vt} fa2 = {lf}(ap0 + 32u*32u, ap1 + 32u*32u);
                {vt} fa3 = {lf}(ap0 + 48u*32u, ap1 + 48u*32u);
                {vt} fb_c = {lf}(bp0,           bp1);
                {vt} fb_n = {lf}(bp0 + 16u*32u, bp1 + 16u*32u);
                __builtin_amdgcn_s_setprio(1);
                acc_0_0 = {wi}(fb_c, fa0, acc_0_0);
                acc_0_1 = {wi}(fb_c, fa1, acc_0_1);
                acc_0_2 = {wi}(fb_c, fa2, acc_0_2);
                acc_0_3 = {wi}(fb_c, fa3, acc_0_3);
                __builtin_amdgcn_s_setprio(0);
                fb_c = {lf}(bp0 + 32u*32u, bp1 + 32u*32u);
                __builtin_amdgcn_s_setprio(1);
                acc_1_0 = {wi}(fb_n, fa0, acc_1_0);
                acc_1_1 = {wi}(fb_n, fa1, acc_1_1);
                acc_1_2 = {wi}(fb_n, fa2, acc_1_2);
                acc_1_3 = {wi}(fb_n, fa3, acc_1_3);
                __builtin_amdgcn_s_setprio(0);
                fb_n = {lf}(bp0 + 48u*32u, bp1 + 48u*32u);
                __builtin_amdgcn_s_setprio(1);
                acc_2_0 = {wi}(fb_c, fa0, acc_2_0);
                acc_2_1 = {wi}(fb_c, fa1, acc_2_1);
                acc_2_2 = {wi}(fb_c, fa2, acc_2_2);
                acc_2_3 = {wi}(fb_c, fa3, acc_2_3);
                acc_3_0 = {wi}(fb_n, fa0, acc_3_0);
                acc_3_1 = {wi}(fb_n, fa1, acc_3_1);
                acc_3_2 = {wi}(fb_n, fa2, acc_3_2);
                acc_3_3 = {wi}(fb_n, fa3, acc_3_3);
                __builtin_amdgcn_s_setprio(0);
            }}"""

    acc_init_128x256 = "\n".join(f"    f32x8 acc_{tn}_{tm} = {{0,0,0,0,0,0,0,0}};" for tn in range(4) for tm in range(4))
    stores_128x256 = ["    if (sa_ptr) {", "        const float sa_scale = *sa_ptr;", "        #pragma unroll", "        for (u32 ii = 0u; ii < 8u; ++ii) {"]
    for tn in range(4):
        for tm in range(4):
            stores_128x256.append(f"            acc_{tn}_{tm}[ii] *= sa_scale;")
    stores_128x256.append("        }")
    stores_128x256.append("    }")
    stores_128x256.append("    if (m_full && n_full) {")
    for tn in range(4):
        stores_128x256.append(f"        {{ const u32 tok_b = n_tile * 256u + wn * 64u + {tn*16}u + lane_half;")
        for tm in range(4):
            stores_128x256.append(f"          {{ const u32 row = m_tile * 128u + wm * 64u + {tm*16}u + lane_rc;")
            stores_128x256.append(f"            #pragma unroll")
            stores_128x256.append(f"            for (u32 ii = 0u; ii < 8u; ++ii) {{")
            stores_128x256.append(f"                *(float *)(c_b + (u64) (tok_b + ii * 2u) * c_nb1 + (u64) row * c_nb0) = acc_{tn}_{tm}[ii];")
            stores_128x256.append(f"            }} }}")
        stores_128x256.append("        }")
    stores_128x256.append("    } else {")
    for tn in range(4):
        stores_128x256.append(f"        {{ const u32 tok_b = n_tile * 256u + wn * 64u + {tn*16}u + lane_half;")
        for tm in range(4):
            stores_128x256.append(f"          {{ const u32 row = m_tile * 128u + wm * 64u + {tm*16}u + lane_rc;")
            stores_128x256.append(f"            if (row < n) {{")
            stores_128x256.append(f"                #pragma unroll")
            stores_128x256.append(f"                for (u32 ii = 0u; ii < 8u; ++ii) {{")
            stores_128x256.append(f"                    u32 tok = tok_b + ii * 2u;")
            stores_128x256.append(f"                    if (tok < m) *(float *)(c_b + (u64) tok * c_nb1 + (u64) row * c_nb0) = acc_{tn}_{tm}[ii];")
            stores_128x256.append(f"                }}")
            stores_128x256.append(f"            }} }}")
        stores_128x256.append("        }")
    stores_128x256.append("    }")

    # --- 128x256 dbA64_B32 unified F16/BF16 (top-level is_bf16 split -> 0 inner-loop overhead!) ---
    def _db64_body(is_bf16):
        vt = "i16x16" if is_bf16 else "f16x16"
        lf = "lds_ld2_i16_" if is_bf16 else "lds_ld2_f16_"
        wi = "__builtin_amdgcn_wmma_f32_16x16x16_bf16_w32" if is_bf16 else "__builtin_amdgcn_wmma_f32_16x16x16_f16_w32"
        def slice_db64(la_nm, lb_nm, ks_a, ks_b):
            ca0 = f"(({ks_a//8}u ^ sw_a) * 8u)"
            ca1 = f"(({ks_a//8 + 1}u ^ sw_a) * 8u)"
            cb0 = f"(({ks_b//8}u ^ sw_b) * 8u)"
            cb1 = f"(({ks_b//8 + 1}u ^ sw_b) * 8u)"
            return f"""            {{
                const __attribute__((address_space(3))) f16 * ap0 = {la_nm} + a_row_b + {ca0};
                const __attribute__((address_space(3))) f16 * ap1 = {la_nm} + a_row_b + {ca1};
                const __attribute__((address_space(3))) f16 * bp0 = {lb_nm} + b_row_b + {cb0};
                const __attribute__((address_space(3))) f16 * bp1 = {lb_nm} + b_row_b + {cb1};
                {vt} fa0 = {lf}(ap0,           ap1);
                {vt} fa1 = {lf}(ap0 + 16u*64u, ap1 + 16u*64u);
                {vt} fa2 = {lf}(ap0 + 32u*64u, ap1 + 32u*64u);
                {vt} fa3 = {lf}(ap0 + 48u*64u, ap1 + 48u*64u);
                {vt} fb_c = {lf}(bp0,           bp1);
                {vt} fb_n = {lf}(bp0 + 16u*32u, bp1 + 16u*32u);
                __builtin_amdgcn_s_setprio(1);
                acc_0_0 = {wi}(fb_c, fa0, acc_0_0);
                acc_0_1 = {wi}(fb_c, fa1, acc_0_1);
                acc_0_2 = {wi}(fb_c, fa2, acc_0_2);
                acc_0_3 = {wi}(fb_c, fa3, acc_0_3);
                __builtin_amdgcn_s_setprio(0);
                fb_c = {lf}(bp0 + 32u*32u, bp1 + 32u*32u);
                __builtin_amdgcn_s_setprio(1);
                acc_1_0 = {wi}(fb_n, fa0, acc_1_0);
                acc_1_1 = {wi}(fb_n, fa1, acc_1_1);
                acc_1_2 = {wi}(fb_n, fa2, acc_1_2);
                acc_1_3 = {wi}(fb_n, fa3, acc_1_3);
                __builtin_amdgcn_s_setprio(0);
                fb_n = {lf}(bp0 + 48u*32u, bp1 + 48u*32u);
                __builtin_amdgcn_s_setprio(1);
                acc_2_0 = {wi}(fb_c, fa0, acc_2_0);
                acc_2_1 = {wi}(fb_c, fa1, acc_2_1);
                acc_2_2 = {wi}(fb_c, fa2, acc_2_2);
                acc_2_3 = {wi}(fb_c, fa3, acc_2_3);
                acc_3_0 = {wi}(fb_n, fa0, acc_3_0);
                acc_3_1 = {wi}(fb_n, fa1, acc_3_1);
                acc_3_2 = {wi}(fb_n, fa2, acc_3_2);
                acc_3_3 = {wi}(fb_n, fa3, acc_3_3);
                __builtin_amdgcn_s_setprio(0);
            }}"""
        return f"""    if (m_full && n_full && (k & 63u) == 0u && nk >= 2u && ((((u64)a_b | a_nb1 | (u64)b_b | b_nb1) & 15u) == 0u)) {{
        const u8 * a_row_base = a_b + (u64)(m_tile * 128u + sr8) * a_nb1;
        const u8 * b_row_base = b_b + (u64)(n_tile * 256u + sr4) * b_nb1;
        const u32 k_off = (nk >= 64u) ? ((m_tile * 7u) & 63u) : ((nk >= 32u) ? ((m_tile * 7u) & 31u) : 0u);
        {{
            const u32 kb0 = k_off << 6;
            const u8 * ap_k = a_row_base + (u64)(kb0 + g8 * 8u) * 2u;
            *(__attribute__((address_space(3))) u32x4 *)(la + s_off_a +  0u*64u) = *(const u32x4 *)(ap_k);
            *(__attribute__((address_space(3))) u32x4 *)(la + s_off_a + 32u*64u) = *(const u32x4 *)(ap_k + 32u * a_nb1);
            *(__attribute__((address_space(3))) u32x4 *)(la + s_off_a + 64u*64u) = *(const u32x4 *)(ap_k + 64u * a_nb1);
            *(__attribute__((address_space(3))) u32x4 *)(la + s_off_a + 96u*64u) = *(const u32x4 *)(ap_k + 96u * a_nb1);
            const u8 * bp_k = b_row_base + (u64)(kb0 + g4 * 8u) * 2u;
            *(__attribute__((address_space(3))) u32x4 *)(lb0 + s_off_b +   0u*32u) = *(const u32x4 *)(bp_k);
            *(__attribute__((address_space(3))) u32x4 *)(lb0 + s_off_b +  64u*32u) = *(const u32x4 *)(bp_k +  64u * b_nb1);
            *(__attribute__((address_space(3))) u32x4 *)(lb0 + s_off_b + 128u*32u) = *(const u32x4 *)(bp_k + 128u * b_nb1);
            *(__attribute__((address_space(3))) u32x4 *)(lb0 + s_off_b + 192u*32u) = *(const u32x4 *)(bp_k + 192u * b_nb1);
        }}
        BARRIER();
        u32 kc = k_off;
        u32 cur_buf = 0u;
        for (u32 ki = 0u; ki + 1u < nk; ++ki) {{
            u32 kn = kc + 1u; if (kn >= nk) kn -= nk;
            const u32 kbc = kc << 6, kbn = kn << 6;
            __attribute__((address_space(3))) f16 * la_rd = la + cur_buf * (128u * 64u);
            __attribute__((address_space(3))) f16 * la_wr = la + (1u - cur_buf) * (128u * 64u);
            {{
                const u8 * ap_k = a_row_base + (u64)(kbn + g8 * 8u) * 2u;
                u32x4 ta0 = *(const u32x4 *)(ap_k);
                u32x4 ta1 = *(const u32x4 *)(ap_k + 32u * a_nb1);
                const u8 * bp_k = b_row_base + (u64)(kbc + 32u + g4 * 8u) * 2u;
                u32x4 tb0 = *(const u32x4 *)(bp_k);
                u32x4 tb1 = *(const u32x4 *)(bp_k +  64u * b_nb1);
                u32x4 tb2 = *(const u32x4 *)(bp_k + 128u * b_nb1);
                u32x4 tb3 = *(const u32x4 *)(bp_k + 192u * b_nb1);
{slice_db64("la_rd", "lb0", 0, 0)}
{slice_db64("la_rd", "lb0", 16, 16)}
                *(__attribute__((address_space(3))) u32x4 *)(la_wr + s_off_a +  0u*64u) = ta0;
                *(__attribute__((address_space(3))) u32x4 *)(la_wr + s_off_a + 32u*64u) = ta1;
                *(__attribute__((address_space(3))) u32x4 *)(lb1 + s_off_b +   0u*32u) = tb0;
                *(__attribute__((address_space(3))) u32x4 *)(lb1 + s_off_b +  64u*32u) = tb1;
                *(__attribute__((address_space(3))) u32x4 *)(lb1 + s_off_b + 128u*32u) = tb2;
                *(__attribute__((address_space(3))) u32x4 *)(lb1 + s_off_b + 192u*32u) = tb3;
                BARRIER();
            }}
            {{
                const u8 * ap_k = a_row_base + (u64)(kbn + g8 * 8u) * 2u;
                u32x4 ta0 = *(const u32x4 *)(ap_k + 64u * a_nb1);
                u32x4 ta1 = *(const u32x4 *)(ap_k + 96u * a_nb1);
                const u8 * bp_k = b_row_base + (u64)(kbn + g4 * 8u) * 2u;
                u32x4 tb0 = *(const u32x4 *)(bp_k);
                u32x4 tb1 = *(const u32x4 *)(bp_k +  64u * b_nb1);
                u32x4 tb2 = *(const u32x4 *)(bp_k + 128u * b_nb1);
                u32x4 tb3 = *(const u32x4 *)(bp_k + 192u * b_nb1);
{slice_db64("la_rd", "lb1", 32, 0)}
{slice_db64("la_rd", "lb1", 48, 16)}
                *(__attribute__((address_space(3))) u32x4 *)(la_wr + s_off_a + 64u*64u) = ta0;
                *(__attribute__((address_space(3))) u32x4 *)(la_wr + s_off_a + 96u*64u) = ta1;
                *(__attribute__((address_space(3))) u32x4 *)(lb0 + s_off_b +   0u*32u) = tb0;
                *(__attribute__((address_space(3))) u32x4 *)(lb0 + s_off_b +  64u*32u) = tb1;
                *(__attribute__((address_space(3))) u32x4 *)(lb0 + s_off_b + 128u*32u) = tb2;
                *(__attribute__((address_space(3))) u32x4 *)(lb0 + s_off_b + 192u*32u) = tb3;
                BARRIER();
            }}
            kc = kn;
            cur_buf ^= 1u;
        }}
        {{
            const u32 kbc = kc << 6;
            __attribute__((address_space(3))) f16 * la_rd = la + cur_buf * (128u * 64u);
            {{
                const u8 * bp_k = b_row_base + (u64)(kbc + 32u + g4 * 8u) * 2u;
                u32x4 tb0 = *(const u32x4 *)(bp_k);
                u32x4 tb1 = *(const u32x4 *)(bp_k +  64u * b_nb1);
                u32x4 tb2 = *(const u32x4 *)(bp_k + 128u * b_nb1);
                u32x4 tb3 = *(const u32x4 *)(bp_k + 192u * b_nb1);
{slice_db64("la_rd", "lb0", 0, 0)}
{slice_db64("la_rd", "lb0", 16, 16)}
                *(__attribute__((address_space(3))) u32x4 *)(lb1 + s_off_b +   0u*32u) = tb0;
                *(__attribute__((address_space(3))) u32x4 *)(lb1 + s_off_b +  64u*32u) = tb1;
                *(__attribute__((address_space(3))) u32x4 *)(lb1 + s_off_b + 128u*32u) = tb2;
                *(__attribute__((address_space(3))) u32x4 *)(lb1 + s_off_b + 192u*32u) = tb3;
                BARRIER();
            }}
{slice_db64("la_rd", "lb1", 32, 0)}
{slice_db64("la_rd", "lb1", 48, 16)}
        }}
    }} else if (nk > 0u) {{
        for (u32 ki = 0u; ki < nk; ++ki) {{
            const u32 kb = ki << 6;
            #pragma unroll
            for (u32 p = 0u; p < 4u; ++p) {{
                const u32 row = m_tile * 128u + sr8 + p * 32u;
                const u32 k0 = kb + g8 * 8u;
                u32x4 va = {{0,0,0,0}};
                if (row < n && k0 + 8u <= k) {{ va = *(const u32x4_u *)(a_b + (u64)row * a_nb1 + (u64)k0 * 2u); }}
                else if (row < n && k0 < k) {{
                    const u8 * rp = a_b + (u64)row * a_nb1;
                    u16 t[8];
                    #pragma unroll
                    for (u32 j = 0u; j < 8u; ++j) t[j] = (k0 + j < k) ? *(const u16_u *)(rp + (u64)(k0 + j) * 2u) : (u16)0u;
                    va = (u32x4){{(u32)t[0]|((u32)t[1]<<16),(u32)t[2]|((u32)t[3]<<16),(u32)t[4]|((u32)t[5]<<16),(u32)t[6]|((u32)t[7]<<16)}};
                }}
                *(__attribute__((address_space(3))) u32x4 *)(la + s_off_a + p * 32u * 64u) = va;
            }}
            #pragma unroll
            for (u32 p = 0u; p < 4u; ++p) {{
                const u32 tok = n_tile * 256u + sr4 + p * 64u;
                const u32 k0_0 = kb + g4 * 8u;
                const u32 k0_1 = k0_0 + 32u;
                u32x4 vb0 = {{0,0,0,0}}, vb1 = {{0,0,0,0}};
                if (tok < m) {{
                    const u8 * bp = b_b + (u64)tok * b_nb1;
                    if (k0_0 + 8u <= k) {{ vb0 = *(const u32x4_u *)(bp + (u64)k0_0 * 2u); }}
                    else if (k0_0 < k) {{
                        u16 t[8];
                        #pragma unroll
                        for (u32 j = 0u; j < 8u; ++j) t[j] = (k0_0 + j < k) ? *(const u16_u *)(bp + (u64)(k0_0 + j) * 2u) : (u16)0u;
                        vb0 = (u32x4){{(u32)t[0]|((u32)t[1]<<16),(u32)t[2]|((u32)t[3]<<16),(u32)t[4]|((u32)t[5]<<16),(u32)t[6]|((u32)t[7]<<16)}};
                    }}
                    if (k0_1 + 8u <= k) {{ vb1 = *(const u32x4_u *)(bp + (u64)k0_1 * 2u); }}
                    else if (k0_1 < k) {{
                        u16 t[8];
                        #pragma unroll
                        for (u32 j = 0u; j < 8u; ++j) t[j] = (k0_1 + j < k) ? *(const u16_u *)(bp + (u64)(k0_1 + j) * 2u) : (u16)0u;
                        vb1 = (u32x4){{(u32)t[0]|((u32)t[1]<<16),(u32)t[2]|((u32)t[3]<<16),(u32)t[4]|((u32)t[5]<<16),(u32)t[6]|((u32)t[7]<<16)}};
                    }}
                }}
                *(__attribute__((address_space(3))) u32x4 *)(lb0 + s_off_b + p * 64u * 32u) = vb0;
                *(__attribute__((address_space(3))) u32x4 *)(lb1 + s_off_b + p * 64u * 32u) = vb1;
            }}
            BARRIER();
{slice_db64("la", "lb0", 0, 0)}
{slice_db64("la", "lb0", 16, 16)}
{slice_db64("la", "lb1", 32, 0)}
{slice_db64("la", "lb1", 48, 16)}
            BARRIER();
        }}
    }}"""

    body_db64_fp16 = f"""
    __attribute__((address_space(3), aligned(16))) static f16 la[2 * 128 * 64];
    __attribute__((address_space(3), aligned(16))) static f16 lb0[256 * 32];
    __attribute__((address_space(3), aligned(16))) static f16 lb1[256 * 32];
    const u32 tid = LID_X(), wid = tid >> 5, lane = tid & 31u;
    const u32 sr8 = tid >> 3, g8 = tid & 7u;
    const u32 sr4 = tid >> 2, g4 = tid & 3u;
    const u32 s_off_a = sr8 * 64u + (g8 ^ (sr8 & 7u)) * 8u;
    const u32 s_off_b = sr4 * 32u + (g4 ^ ((sr4 >> 1) & 3u)) * 8u;
    const u32 wg = WG_X();
    const u32 m_tiles = (n + 127u) / 128u;
    const u32 grp_sz = (n_tiles <= 2u) ? 20u : 16u;
    const u32 grp_wgs = grp_sz * n_tiles;
    const u32 grp_id = wg / grp_wgs;
    const u32 first_m = grp_id * grp_sz;
    const u32 grp_m = (m_tiles - first_m < grp_sz) ? (m_tiles - first_m) : grp_sz;
    const u32 in_grp = wg - grp_id * grp_wgs;
    const u32 m_tile = first_m + (in_grp % grp_m);
    const u32 nt_raw = in_grp / grp_m;
    const u32 n_tile = (grp_id & 1u) ? (n_tiles - 1u - nt_raw) : nt_raw;
    const u32 bz = WG_Z(), b2 = bz % batch2, b3 = bz / batch2;
    const u8 * a_b = a + (u64)(b2 / r2) * a_nb2 + (u64)(b3 / r3) * a_nb3;
    const u8 * b_b = b + (u64)b2 * b_nb2 + (u64)b3 * b_nb3;
    u8 * c_b = c + (u64)b2 * c_nb2 + (u64)b3 * c_nb3;
    const u32 wm = wid & 1u, wn = wid >> 1;
    const u32 lane_rc = lane & 15u, lane_half = lane >> 4;
    const u32 a_row_b = (wm * 64u + lane_rc) * 64u;
    const u32 b_row_b = (wn * 64u + lane_rc) * 32u;
    const u32 sw_a = lane_rc & 7u;
    const u32 sw_b = (lane_rc >> 1) & 3u;
    const bool m_full = (m_tile * 128u + 128u <= n);
    const bool n_full = (n_tile * 256u + 256u <= m);
{acc_init_128x256}
    const u32 nk = (k + 63u) >> 6;
    if (is_bf16) {{
{_db64_body(True)}
    }} else {{
{_db64_body(False)}
    }}
{chr(10).join(stores_128x256)}
"""
    out.append(emit_kernel("k_wmma_128x256_dbA64_fp16", params_256 + ["u32 is_bf16"], body_db64_fp16).replace(
        "__attribute__((amdgpu_kernel))",
        "__attribute__((amdgpu_kernel, amdgpu_flat_work_group_size(256, 256)))"))

    # Fused 4-tap depthwise causal conv + SiLU epilogue for 128x256 WMMA kernels (Q8_K_XL BF16 & IQ4_XS).
    # Reuses 3,072 B of `la_nm` for wn=0->1 and wn=2->3 3-token history, emits 128-tok raw_out slots
    # (tt_128 = n_tile*2 + (wn>>1)) so k_gdp_conv_fix works unmodified; ch_g >= conv_nr writes raw orig_dst.
    def _conv_epi_128x256(la_nm, unroll_e=True):
        _e_pragma = '_Pragma("unroll")' if unroll_e else '_Pragma("clang loop unroll(disable)")'
        def _st_hist_tm(tm):
            return f"""            #pragma unroll
            for (u32 _e = 6u; _e < 8u; ++_e) {{
                union {{ float f; u32 u; }} _os, _od; _os.f = acc_3_{tm}[_e];
                _od.u = regw_swap_halves_fast_(_os.u);
                if (!sub_hi_ && lane_half == {tm >> 1}u) {{
                    const u32 _ch = m_tile * 128u + wm * 64u + {tm * 16}u + lane_rc;
                    if (_ch < n && (!orig_dst || (c_off_ch + _ch) < conv_nr)) {{
                        __attribute__((address_space(3))) float * _hp = _lds_h + ((wn >> 1) * 128u + wm * 64u + {tm * 16}u + lane_rc) * 3u;
                        const float _ev = lane_half ? _od.f : acc_3_{tm}[_e];
                        const float _odv = lane_half ? acc_3_{tm}[_e] : _od.f;
                        if (_e == 6u) _hp[0] = _odv;
                        else {{ _hp[1] = _ev; _hp[2] = _odv; }}
                    }}
                }}
            }}"""

        def _emit_pair(p):
            tm_lo = p
            tm_hi = p + 2
            return f"""        {{
            const u32 _ch = m_tile * 128u + wm * 64u + (lane_half ? {tm_hi * 16}u : {tm_lo * 16}u) + lane_rc;
            const u32 _cg = c_off_ch + _ch;
            const bool _ok_ch_ = (_ch < n);
            const bool _is_raw_ = (orig_dst != 0 && _cg >= conv_nr);
            float _cw0 = 0.0f, _cw1 = 0.0f, _cw2 = 0.0f, _cw3 = 0.0f;
            float _h0 = 0.0f, _h1 = 0.0f, _h2 = 0.0f;
            const u64 _roff_ = (u64)_cg * 4ULL;
            __attribute__((address_space(1))) u8 * _crow_ = (__attribute__((address_space(1))) u8 *)c_b + (u64)(_t_sub0_ + (_sub_hi_ ? 64u : 3u)) * c_nb1 + (u64)_ch * c_nb0;
            __attribute__((address_space(1))) u8 * _orow_ = (__attribute__((address_space(1))) u8 *)orig_dst + (u64)(_t_sub0_ + (_sub_hi_ ? 64u : 0u)) * orig_nb1 + _roff_;
            if (_ok_ch_ && !_is_raw_) {{
                const f32x4 _cw = *(const __attribute__((address_space(1))) f32x4 *)(coef + (u64)_cg * coef_nb1);
                _cw0 = _cw[0]; _cw1 = _cw[1]; _cw2 = _cw[2]; _cw3 = _cw[3];
                __asm__ volatile("" : "+v"(_cw0), "+v"(_cw1), "+v"(_cw2), "+v"(_cw3));
                if (_sub_hi_) {{
                    const __attribute__((address_space(3))) float * _hp = _lds_h + ((wn >> 1) * 128u + wm * 64u + (lane_half ? {tm_hi * 16}u : {tm_lo * 16}u) + lane_rc) * 3u;
                    _h0 = _hp[0]; _h1 = _hp[1]; _h2 = _hp[2];
                }}
            }}
            #define _C256_CONV_ST_(V_) do {{ \
                float _sv = ((_h0 * _cw0 + _h1 * _cw1) + _h2 * _cw2) + (V_) * _cw3; \
                _sv = _sv * fast_rcpf_(1.0f + fast_expf_(-_sv)); \
                *(float __attribute__((address_space(1))) *)_crow_ = _sv; \
                _crow_ += c_nb1; \
                _h0 = _h1; _h1 = _h2; _h2 = (V_); \
            }} while (0)
            #define _C256_PAIR_FAST_(TN_, ALO_, AHI_) do {{ \
                {_e_pragma} \
                for (u32 _e = 0u; _e < 8u; ++_e) {{ \
                    const float _lo_v = (ALO_)[_e], _hi_v = (AHI_)[_e]; \
                    union {{ float f; u32 u; }} _ol, _oh; \
                    _ol.u = regw_swap_halves_fast_(__builtin_bit_cast(u32, _lo_v)); \
                    _oh.u = regw_swap_halves_fast_(__builtin_bit_cast(u32, _hi_v)); \
                    const float _ev  = lane_half ? _oh.f : _lo_v; \
                    const float _odv = lane_half ? _hi_v : _ol.f; \
                    const u32 _tr0 = _sub_off_ + (TN_) * 16u + 2u * _e; \
                    if (!_sub_hi_) {{ \
                        if ((TN_) == 0u && _e == 0u) {{ \
                            *(float __attribute__((address_space(1))) *)(_rpb_ + 0ULL * raw_nb1 + _roff_) = _ev; \
                            *(float __attribute__((address_space(1))) *)(_rpb_ + 1ULL * raw_nb1 + _roff_) = _odv; \
                            _h0 = _ev; _h1 = _odv; \
                        }} else if ((TN_) == 0u && _e == 1u) {{ \
                            *(float __attribute__((address_space(1))) *)(_rpb_ + 2ULL * raw_nb1 + _roff_) = _ev; \
                            _h2 = _ev; \
                            _C256_CONV_ST_(_odv); \
                        }} else {{ \
                            _C256_CONV_ST_(_ev); \
                            _C256_CONV_ST_(_odv); \
                        }} \
                    }} else {{ \
                        _C256_CONV_ST_(_ev); \
                        if ((TN_) == 3u && _e == 6u) *(float __attribute__((address_space(1))) *)(_rpb_ + 3ULL * raw_nb1 + _roff_) = _odv; \
                        if ((TN_) == 3u && _e == 7u) {{ \
                            *(float __attribute__((address_space(1))) *)(_rpb_ + 4ULL * raw_nb1 + _roff_) = _ev; \
                            *(float __attribute__((address_space(1))) *)(_rpb_ + 5ULL * raw_nb1 + _roff_) = _odv; \
                        }} \
                        _C256_CONV_ST_(_odv); \
                    }} \
                    (void)_tr0; \
                }} \
            }} while (0)
            #define _C256_PAIR_GEN_(TN_, ALO_, AHI_) do {{ \
                {_e_pragma} \
                for (u32 _e = 0u; _e < 8u; ++_e) {{ \
                    const float _lo_v = (ALO_)[_e], _hi_v = (AHI_)[_e]; \
                    union {{ float f; u32 u; }} _ol, _oh; \
                    _ol.u = regw_swap_halves_fast_(__builtin_bit_cast(u32, _lo_v)); \
                    _oh.u = regw_swap_halves_fast_(__builtin_bit_cast(u32, _hi_v)); \
                    const float _ev  = lane_half ? _oh.f : _lo_v; \
                    const float _odv = lane_half ? _hi_v : _ol.f; \
                    if (_ok_ch_) {{ \
                        if (!_is_raw_) {{ \
                            const u32 _tr0 = _sub_off_ + (TN_) * 16u + 2u * _e; \
                            const u32 _tr1 = _tr0 + 1u; \
                            if (_tr0 < _cnt128_) {{ \
                                if (_tr0 < 3u) *(float __attribute__((address_space(1))) *)(_rpb_ + (u64)_tr0 * raw_nb1 + _roff_) = _ev; \
                                if (_tr0 >= _last3_) *(float __attribute__((address_space(1))) *)(_rpb_ + (u64)(3u + (_tr0 - _last3_)) * raw_nb1 + _roff_) = _ev; \
                                if (_tr0 >= 3u) _C256_CONV_ST_(_ev); \
                                else {{ _h0 = _h1; _h1 = _h2; _h2 = _ev; }} \
                            }} \
                            if (_tr1 < _cnt128_) {{ \
                                if (_tr1 < 3u) *(float __attribute__((address_space(1))) *)(_rpb_ + (u64)_tr1 * raw_nb1 + _roff_) = _odv; \
                                if (_tr1 >= _last3_) *(float __attribute__((address_space(1))) *)(_rpb_ + (u64)(3u + (_tr1 - _last3_)) * raw_nb1 + _roff_) = _odv; \
                                if (_tr1 >= 3u) _C256_CONV_ST_(_odv); \
                                else {{ _h0 = _h1; _h1 = _h2; _h2 = _odv; }} \
                            }} \
                        }} else {{ \
                            const u32 _tr0 = _sub_off_ + (TN_) * 16u + 2u * _e; \
                            if (_tr0 < _cnt128_) *(float __attribute__((address_space(1))) *)_orow_ = _ev; \
                            _orow_ += orig_nb1; \
                            if (_tr0 + 1u < _cnt128_) *(float __attribute__((address_space(1))) *)_orow_ = _odv; \
                            _orow_ += orig_nb1; \
                        }} \
                    }} \
                }} \
            }} while (0)
            if (_ok_ch_ && !_is_raw_ && _cnt128_ == 128u) {{
                _C256_PAIR_FAST_(0u, acc_0_{tm_lo}, acc_0_{tm_hi});
                _C256_PAIR_FAST_(1u, acc_1_{tm_lo}, acc_1_{tm_hi});
                _C256_PAIR_FAST_(2u, acc_2_{tm_lo}, acc_2_{tm_hi});
                _C256_PAIR_FAST_(3u, acc_3_{tm_lo}, acc_3_{tm_hi});
            }} else {{
                _C256_PAIR_GEN_(0u, acc_0_{tm_lo}, acc_0_{tm_hi});
                _C256_PAIR_GEN_(1u, acc_1_{tm_lo}, acc_1_{tm_hi});
                _C256_PAIR_GEN_(2u, acc_2_{tm_lo}, acc_2_{tm_hi});
                _C256_PAIR_GEN_(3u, acc_3_{tm_lo}, acc_3_{tm_hi});
            }}
            #undef _C256_CONV_ST_
            #undef _C256_PAIR_FAST_
            #undef _C256_PAIR_GEN_
        }}"""

        body = [
            f"    __attribute__((address_space(3))) float * _lds_h = (__attribute__((address_space(3))) float *)({la_nm});",
            "    const bool sub_hi_ = ((wn & 1u) != 0u);",
            "    BARRIER();",
            _st_hist_tm(0),
            _st_hist_tm(1),
            _st_hist_tm(2),
            _st_hist_tm(3),
            "    BARRIER();",
            "    {",
            "        const bool _sub_hi_ = sub_hi_;",
            "        const u32 _t_sub0_ = n_tile * 256u + (wn >> 1) * 128u;",
            "        const u32 _sub_off_ = _sub_hi_ ? 64u : 0u;",
            "        const u32 _cnt128_ = (m > _t_sub0_) ? ((m - _t_sub0_ < 128u) ? (m - _t_sub0_) : 128u) : 0u;",
            "        const u32 _last3_ = (_cnt128_ >= 3u) ? (_cnt128_ - 3u) : 0u;",
            "        const u32 _tt128_ = n_tile * 2u + (wn >> 1);",
            "        __attribute__((address_space(1))) u8 * _rpb_ = (__attribute__((address_space(1))) u8 *)raw_out + (u64)(_tt128_ * 6u) * raw_nb1;",
            "        if (_cnt128_ > 0u) {",
            _emit_pair(0),
            _emit_pair(1),
            "        }",
            "    }",
        ]
        return "\n".join(body)

    conv_tail_params = ["const u8 * coef", "u8 * raw_out", "u64 coef_nb1", "u64 raw_nb1",
                        "u32 c_off_ch", "u32 conv_nr", "u8 * orig_dst", "u64 orig_nb1"]
    _fp16_epi = "\n".join(stores_128x256)
    body_db64_fp16_conv = body_db64_fp16.replace(_fp16_epi, _conv_epi_128x256("la"))
    out.append(emit_kernel("k_wmma_128x256_dbA64_fp16_conv", params_256 + ["u32 is_bf16"] + conv_tail_params, body_db64_fp16_conv).replace(
        "__attribute__((amdgpu_kernel))",
        "__attribute__((amdgpu_kernel, amdgpu_flat_work_group_size(256, 256)))"))

    # Memory-map variant: cached A (aux=0; m_tile is inner so A is reused n_tiles x in MALL) + B (aux=2 slc)
    # via UNIFORM tile base buffer descriptors (ZERO waterfall loops, compiler-tracked vmcnt!).
    # Selected per (dtype, m, n, k) by KfdAutotuneCache TUNE_DBA64_FP16_MALL (never hardcoded!).
    _old_base = (
        'const u8 * a_row_base = a_b + (u64)(m_tile * 128u + sr8) * a_nb1;\n'
        '        const u8 * b_row_base = b_b + (u64)(n_tile * 256u + sr4) * b_nb1;'
    )
    _new_base = (
        'const u8 * a_tile_base = a_b + (u64)(m_tile * 128u) * a_nb1;\n'
        '        const u8 * b_tile_base = b_b + (u64)(n_tile * 256u) * b_nb1;\n'
        '        const __amdgpu_buffer_rsrc_t ra_tile = __builtin_amdgcn_make_buffer_rsrc((void *)a_tile_base, 0, 0x7fffffffu, 0x31004000u);\n'
        '        const __amdgpu_buffer_rsrc_t rb_tile = __builtin_amdgcn_make_buffer_rsrc((void *)b_tile_base, 0, 0x7fffffffu, 0x31004000u);\n'
        '        const u32 a_lane_off = (u32)((u64)sr8 * a_nb1 + (u64)g8 * 16u);\n'
        '        const u32 b_lane_off = (u32)((u64)sr4 * b_nb1 + (u64)g4 * 16u);\n'
        '        const u8 * a_row_base = a_tile_base + (u64)sr8 * a_nb1;\n'
        '        const u8 * b_row_base = b_tile_base + (u64)sr4 * b_nb1;'
    )
    _old_a1 = (
        'const u8 * ap_k = a_row_base + (u64)(kbn + g8 * 8u) * 2u;\n'
        '                u32x4 ta0 = *(const u32x4 *)(ap_k);\n'
        '                u32x4 ta1 = *(const u32x4 *)(ap_k + 32u * a_nb1);'
    )
    _new_a1 = (
        'const u64 ao_ = (u64)a_lane_off + ((u64)kbn << 1);\n'
        '                u32x4 ta0 = (u32x4)__builtin_amdgcn_raw_buffer_load_b128(ra_tile, (int)ao_, 0, 2);\n'
        '                u32x4 ta1 = (u32x4)__builtin_amdgcn_raw_buffer_load_b128(ra_tile, (int)(ao_ + 32ULL * a_nb1), 0, 2);'
    )
    _old_a2 = (
        'const u8 * ap_k = a_row_base + (u64)(kbn + g8 * 8u) * 2u;\n'
        '                u32x4 ta0 = *(const u32x4 *)(ap_k + 64u * a_nb1);\n'
        '                u32x4 ta1 = *(const u32x4 *)(ap_k + 96u * a_nb1);'
    )
    _new_a2 = (
        'const u64 ao_ = (u64)a_lane_off + ((u64)kbn << 1);\n'
        '                u32x4 ta0 = (u32x4)__builtin_amdgcn_raw_buffer_load_b128(ra_tile, (int)(ao_ + 64ULL * a_nb1), 0, 2);\n'
        '                u32x4 ta1 = (u32x4)__builtin_amdgcn_raw_buffer_load_b128(ra_tile, (int)(ao_ + 96ULL * a_nb1), 0, 2);'
    )
    _old_b_c32 = (
        'const u8 * bp_k = b_row_base + (u64)(kbc + 32u + g4 * 8u) * 2u;\n'
        '                u32x4 tb0 = *(const u32x4 *)(bp_k);\n'
        '                u32x4 tb1 = *(const u32x4 *)(bp_k +  64u * b_nb1);\n'
        '                u32x4 tb2 = *(const u32x4 *)(bp_k + 128u * b_nb1);\n'
        '                u32x4 tb3 = *(const u32x4 *)(bp_k + 192u * b_nb1);'
    )
    _new_b_c32 = (
        'const u64 bo_ = (u64)b_lane_off + (((u64)kbc + 32ULL) << 1);\n'
        '                u32x4 tb0 = (u32x4)__builtin_amdgcn_raw_buffer_load_b128(rb_tile, (int)bo_, 0, 2);\n'
        '                u32x4 tb1 = (u32x4)__builtin_amdgcn_raw_buffer_load_b128(rb_tile, (int)(bo_ +  64ULL * b_nb1), 0, 2);\n'
        '                u32x4 tb2 = (u32x4)__builtin_amdgcn_raw_buffer_load_b128(rb_tile, (int)(bo_ + 128ULL * b_nb1), 0, 2);\n'
        '                u32x4 tb3 = (u32x4)__builtin_amdgcn_raw_buffer_load_b128(rb_tile, (int)(bo_ + 192ULL * b_nb1), 0, 2);'
    )
    _old_b_n = (
        'const u8 * bp_k = b_row_base + (u64)(kbn + g4 * 8u) * 2u;\n'
        '                u32x4 tb0 = *(const u32x4 *)(bp_k);\n'
        '                u32x4 tb1 = *(const u32x4 *)(bp_k +  64u * b_nb1);\n'
        '                u32x4 tb2 = *(const u32x4 *)(bp_k + 128u * b_nb1);\n'
        '                u32x4 tb3 = *(const u32x4 *)(bp_k + 192u * b_nb1);'
    )
    _new_b_n = (
        'const u64 bo_ = (u64)b_lane_off + ((u64)kbn << 1);\n'
        '                u32x4 tb0 = (u32x4)__builtin_amdgcn_raw_buffer_load_b128(rb_tile, (int)bo_, 0, 2);\n'
        '                u32x4 tb1 = (u32x4)__builtin_amdgcn_raw_buffer_load_b128(rb_tile, (int)(bo_ +  64ULL * b_nb1), 0, 2);\n'
        '                u32x4 tb2 = (u32x4)__builtin_amdgcn_raw_buffer_load_b128(rb_tile, (int)(bo_ + 128ULL * b_nb1), 0, 2);\n'
        '                u32x4 tb3 = (u32x4)__builtin_amdgcn_raw_buffer_load_b128(rb_tile, (int)(bo_ + 192ULL * b_nb1), 0, 2);'
    )
    body_db64_fp16_mallb = (body_db64_fp16
                            .replace(_old_base, _new_base)
                            .replace(_old_a1, _new_a1)
                            .replace(_old_a2, _new_a2)
                            .replace(_old_b_c32, _new_b_c32)
                            .replace(_old_b_n, _new_b_n))
    out.append(emit_kernel("k_wmma_128x256_dbA64_fp16_mallb", params_256 + ["u32 is_bf16"], body_db64_fp16_mallb).replace(
        "__attribute__((amdgpu_kernel))",
        "__attribute__((amdgpu_kernel, amdgpu_flat_work_group_size(256, 256)))"))

    # Fused conv+SiLU variant of mallb (cached A aux=0 + B aux=2 slc, unroll_e=False -> 2.8x smaller I-cache, -14 VGPR!)
    body_db64_fp16_mallb_conv = (body_db64_fp16_mallb
        .replace("(void *)a_tile_base", "(__attribute__((address_space(1))) void *)a_tile_base")
        .replace("(void *)b_tile_base", "(__attribute__((address_space(1))) void *)b_tile_base")
        .replace(_fp16_epi, _conv_epi_128x256("la", unroll_e=False)))
    out.append(emit_kernel("k_wmma_128x256_dbA64_fp16_mallb_conv",
                           params_256 + ["u32 is_bf16"] + conv_tail_params,
                           body_db64_fp16_mallb_conv).replace(
        "__attribute__((amdgpu_kernel))",
        "__attribute__((amdgpu_kernel, amdgpu_flat_work_group_size(256, 256)))"))

    # --- 128x256 dbA64_B32 Quant (AoS + SoA, 64 KiB LDS, 32 WMMAs/half-step, 2x fewer barriers!) ---
    # Verified winners: q8_0 (+140 t/s Q4_K_XL pp2048, +700 t/s 0.8B Q8_0 pp2048) & mxfp4 (+513/+561 t/s 0.8B)!
    DBA64_Q_CFG = {
        "q8_0":  (6, 1088, 16),
        "mxfp4": (6, 136,  4),
    }

    def _dba64_q_ld(tn, dst_v, p_idx, kn_var, sm):
        row_add = p_idx * 32
        if tn == "q8_0":
            if sm == 1:
                return f"""                u32x4 {dst_v};
                {{
                    const u8 * tb_ = a_rt_base{p_idx} + (u64)({kn_var}) * 1088ULL;
                    f16 dh_ = *(const f16 *)(tb_ + 1024u + rl_a * 4u + sub_a * 2u);
                    u32x2 qv_ = *(const u32x2 *)(tb_ + rl_a * 64u + sub_a * 32u + q_off_a);
                    f16x2 d2_ = {{dh_, dh_}};
                    u32x2 p0_ = w9b_pack_q8_(qv_[0], d2_), p1_ = w9b_pack_q8_(qv_[1], d2_);
                    {dst_v} = (u32x4){{p0_[0], p0_[1], p1_[0], p1_[1]}};
                }}"""
            return f"""                u32x4 {dst_v};
                {{
                    const u8 * bp_ = a_b + (u64)(m_tile * 128u + sr8 + {row_add}u) * a_nb1_eff + (u64)(({kn_var}) * 2u + sub_a) * 34ULL;
                    f16 dh_ = *(const f16_u *)bp_;
                    u32 q0_ = *(const u32_u *)(bp_ + 2u + q_off_a), q1_ = *(const u32_u *)(bp_ + 6u + q_off_a);
                    f16x2 d2_ = {{dh_, dh_}};
                    u32x2 p0_ = w9b_pack_q8_(q0_, d2_), p1_ = w9b_pack_q8_(q1_, d2_);
                    {dst_v} = (u32x4){{p0_[0], p0_[1], p1_[0], p1_[1]}};
                }}"""
        if tn == "q4_0":
            if sm == 1:
                return f"""                u32x4 {dst_v};
                {{
                    const u8 * tb_ = a_rt_base{p_idx} + (u64)({kn_var}) * 576ULL;
                    f16 dh_ = *(const f16 *)(tb_ + 512u + rl_a * 4u + sub_a * 2u);
                    f16x2 d2_ = {{dh_, dh_}};
                    u32x2 wv_ = *(const u32x2 *)(tb_ + rl_a * 32u + sub_a * 16u + (g4_a & 1u) * 8u);
                    u32x2 p0_ = (g4_a & 2u) ? w9b_pack_q4_hi_(wv_[0], d2_) : w9b_pack_q4_lo_(wv_[0], d2_);
                    u32x2 p1_ = (g4_a & 2u) ? w9b_pack_q4_hi_(wv_[1], d2_) : w9b_pack_q4_lo_(wv_[1], d2_);
                    {dst_v} = (u32x4){{p0_[0], p0_[1], p1_[0], p1_[1]}};
                }}"""
            return f"""                u32x4 {dst_v};
                {{
                    const u8 * bp_ = a_b + (u64)(m_tile * 128u + sr8 + {row_add}u) * a_nb1_eff + (u64)(({kn_var}) * 2u + sub_a) * 18ULL;
                    f16 dh_ = *(const f16_u *)bp_;
                    f16x2 d2_ = {{dh_, dh_}};
                    const u8 * qp_ = bp_ + 2u + (g4_a & 1u) * 8u;
                    u32 w0_ = *(const u32_u *)qp_, w1_ = *(const u32_u *)(qp_ + 4u);
                    u32x2 p0_ = (g4_a & 2u) ? w9b_pack_q4_hi_(w0_, d2_) : w9b_pack_q4_lo_(w0_, d2_);
                    u32x2 p1_ = (g4_a & 2u) ? w9b_pack_q4_hi_(w1_, d2_) : w9b_pack_q4_lo_(w1_, d2_);
                    {dst_v} = (u32x4){{p0_[0], p0_[1], p1_[0], p1_[1]}};
                }}"""
        if tn == "q5_1":
            if sm == 1:
                return f"""                u32x4 {dst_v};
                {{
                    const u8 * tb_ = a_rt_base{p_idx} + (u64)({kn_var}) * 768ULL;
                    u32x2 hdr_ = *(const u32x2 *)(tb_ + 512u + rl_a * 16u + sub_a * 8u);
                    union {{ u16 u; f16 f; }} hd_, hm_; hd_.u = (u16)hdr_[0]; hm_.u = (u16)(hdr_[0] >> 16);
                    f16x2 dv_ = {{hd_.f, hd_.f}}, mv_ = {{hm_.f, hm_.f}};
                    u32 qh_ = hdr_[1] >> q_off_a;
                    u32x2 wv_ = *(const u32x2 *)(tb_ + rl_a * 32u + sub_a * 16u + (g4_a & 1u) * 8u);
                    u32 sh_ = (g4_a & 2u) ? 4u : 0u;
                    u32 w0_ = wv_[0] >> sh_, w1_ = wv_[1] >> sh_;
                    {dst_v} = (u32x4){{
                        pack_f16_fma_u4_(dv_, mv_, (w0_&15u)|((qh_&1u)<<4), ((w0_>>8)&15u)|(((qh_>>1)&1u)<<4)),
                        pack_f16_fma_u4_(dv_, mv_, ((w0_>>16)&15u)|(((qh_>>2)&1u)<<4), ((w0_>>24)&15u)|(((qh_>>3)&1u)<<4)),
                        pack_f16_fma_u4_(dv_, mv_, (w1_&15u)|(((qh_>>4)&1u)<<4), ((w1_>>8)&15u)|(((qh_>>5)&1u)<<4)),
                        pack_f16_fma_u4_(dv_, mv_, ((w1_>>16)&15u)|(((qh_>>6)&1u)<<4), ((w1_>>24)&15u)|(((qh_>>7)&1u)<<4))}};
                }}"""
            return f"""                u32x4 {dst_v};
                {{
                    const u8 * bp_ = a_b + (u64)(m_tile * 128u + sr8 + {row_add}u) * a_nb1_eff + (u64)(({kn_var}) * 2u + sub_a) * 24ULL;
                    f16 dh_ = *(const f16_u *)bp_, mh_ = *(const f16_u *)(bp_ + 2u);
                    f16x2 dv_ = {{dh_, dh_}}, mv_ = {{mh_, mh_}};
                    u32 qh_ = (*(const u32_u *)(bp_ + 4u)) >> q_off_a;
                    const u8 * qp_ = bp_ + 8u + (g4_a & 1u) * 8u;
                    u32 sh_ = (g4_a & 2u) ? 4u : 0u;
                    u32 w0_ = (*(const u32_u *)qp_) >> sh_, w1_ = (*(const u32_u *)(qp_ + 4u)) >> sh_;
                    {dst_v} = (u32x4){{
                        pack_f16_fma_u4_(dv_, mv_, (w0_&15u)|((qh_&1u)<<4), ((w0_>>8)&15u)|(((qh_>>1)&1u)<<4)),
                        pack_f16_fma_u4_(dv_, mv_, ((w0_>>16)&15u)|(((qh_>>2)&1u)<<4), ((w0_>>24)&15u)|(((qh_>>3)&1u)<<4)),
                        pack_f16_fma_u4_(dv_, mv_, (w1_&15u)|(((qh_>>4)&1u)<<4), ((w1_>>8)&15u)|(((qh_>>5)&1u)<<4)),
                        pack_f16_fma_u4_(dv_, mv_, ((w1_>>16)&15u)|(((qh_>>6)&1u)<<4), ((w1_>>24)&15u)|(((qh_>>7)&1u)<<4))}};
                }}"""
        if tn == "mxfp4":
            if sm == 1:
                return f"""                u32x4 {dst_v};
                {{
                    const u8 * tb_ = a_rt_base{p_idx} + (u64)({kn_var}) * 136ULL;
                    const u32 e8_ = (u32)tb_[128u + rl_a * 2u + sub_a];
                    f16 dh_ = (f16)e8m0_half((u8)e8_);
                    f16x2 dv_ = {{dh_, dh_}};
                    u32x2 wv_ = *(const u32x2 *)(tb_ + rl_a * 32u + sub_a * 16u + (g4_a & 1u) * 8u);
                    u32 w0_ = wv_[0], w1_ = wv_[1];
                    if (__builtin_expect(e8_ >= 113u && e8_ <= 140u, 1)) {{
                        u32x2 a0_ = (g4_a & 2u) ? w13c_fp4_hi_f16x4_(w0_, dv_) : w13c_fp4_lo_f16x4_(w0_, dv_);
                        u32x2 a1_ = (g4_a & 2u) ? w13c_fp4_hi_f16x4_(w1_, dv_) : w13c_fp4_lo_f16x4_(w1_, dv_);
                        {dst_v} = (u32x4){{a0_[0], a0_[1], a1_[0], a1_[1]}};
                    }} else {{
                        u32 sh_ = (g4_a & 2u) ? 4u : 0u; w0_ >>= sh_; w1_ >>= sh_;
                        {dst_v} = (u32x4){{
                            pack_fp4_pair_e_(e8_, dv_, w0_&15u, (w0_>>8)&15u), pack_fp4_pair_e_(e8_, dv_, (w0_>>16)&15u, (w0_>>24)&15u),
                            pack_fp4_pair_e_(e8_, dv_, w1_&15u, (w1_>>8)&15u), pack_fp4_pair_e_(e8_, dv_, (w1_>>16)&15u, (w1_>>24)&15u)}};
                    }}
                }}"""
            return f"""                u32x4 {dst_v};
                {{
                    const u8 * bp_ = a_b + (u64)(m_tile * 128u + sr8 + {row_add}u) * a_nb1_eff + (u64)(({kn_var}) * 2u + sub_a) * 17ULL;
                    const u32 e8_ = bp_[0];
                    f16 dh_ = (f16)e8m0_half((u8)e8_);
                    f16x2 dv_ = {{dh_, dh_}};
                    const u8 * qp_ = bp_ + 1u + (g4_a & 1u) * 8u;
                    u32 w0_ = *(const u32_u *)qp_, w1_ = *(const u32_u *)(qp_ + 4u);
                    if (__builtin_expect(e8_ >= 113u && e8_ <= 140u, 1)) {{
                        u32x2 a0_ = (g4_a & 2u) ? w13c_fp4_hi_f16x4_(w0_, dv_) : w13c_fp4_lo_f16x4_(w0_, dv_);
                        u32x2 a1_ = (g4_a & 2u) ? w13c_fp4_hi_f16x4_(w1_, dv_) : w13c_fp4_lo_f16x4_(w1_, dv_);
                        {dst_v} = (u32x4){{a0_[0], a0_[1], a1_[0], a1_[1]}};
                    }} else {{
                        u32 sh_ = (g4_a & 2u) ? 4u : 0u; w0_ >>= sh_; w1_ >>= sh_;
                        {dst_v} = (u32x4){{
                            pack_fp4_pair_e_(e8_, dv_, w0_&15u, (w0_>>8)&15u), pack_fp4_pair_e_(e8_, dv_, (w0_>>16)&15u, (w0_>>24)&15u),
                            pack_fp4_pair_e_(e8_, dv_, w1_&15u, (w1_>>8)&15u), pack_fp4_pair_e_(e8_, dv_, (w1_>>16)&15u, (w1_>>24)&15u)}};
                    }}
                }}"""
        if tn == "q4_k":
            if sm == 1:
                return f"""                u32x4 {dst_v};
                {{
                    const u32 sb_ = ({kn_var}) >> 2, is_ = ((({kn_var}) & 3u) << 1) + sub_a, ch_ = is_ >> 1;
                    const u8 * tb_ = a_rt_base{p_idx} + (u64)sb_ * 2304ULL;
                    u32x4 hdr_ = *(const u32x4 *)(tb_ + 2048u + rl_a * 16u);
                    union {{ u32 u; f16x2 f; }} h0u_; h0u_.u = hdr_[0];
                    u32 p01_ = (ch_ == 0u) ? hdr_[1] : __builtin_amdgcn_alignbit(hdr_[2], hdr_[1], 24u);
                    u32 p23_ = (ch_ == 2u) ? __builtin_amdgcn_alignbit(hdr_[3], hdr_[2], 16u) : (hdr_[3] >> 8u);
                    u32 pk_ = ((ch_ < 2u) ? p01_ : p23_) >> (sub_a ? 12u : 0u);
                    f16 dsc_ = h0u_.f[0] * (f16)(u16)(pk_ & 63u);
                    f16 dmn_ = -h0u_.f[1] * (f16)(u16)((pk_ >> 6u) & 63u);
                    f16x2 dscv_ = {{dsc_, dsc_}}, dmnv_ = {{dmn_, dmn_}};
                    u32x2 wv_ = *(const u32x2 *)(tb_ + rl_a * 128u + ch_ * 32u + q_off_a);
                    u32 sh_ = sub_a ? 4u : 0u;
                    u32x2 p0_ = w9b_pack_u8_fma_((wv_[0] >> sh_) & 0x0f0f0f0fu, dscv_, dmnv_);
                    u32x2 p1_ = w9b_pack_u8_fma_((wv_[1] >> sh_) & 0x0f0f0f0fu, dscv_, dmnv_);
                    {dst_v} = (u32x4){{p0_[0], p0_[1], p1_[0], p1_[1]}};
                }}"""
            return f"""                u32x4 {dst_v};
                {{
                    const u32 sb_ = ({kn_var}) >> 2, is_ = ((({kn_var}) & 3u) << 1) + sub_a, ch_ = is_ >> 1;
                    const u8 * bp_ = a_b + (u64)(m_tile * 128u + sr8 + {row_add}u) * a_nb1_eff + (u64)sb_ * 144ULL;
                    u32 sc_, mn_; get_scale_min_k4((i32)is_, bp_ + 4u, &sc_, &mn_);
                    f16 dsc_ = (*(const f16_u *)bp_) * (f16)(u16)sc_;
                    f16 dmn_ = -(*(const f16_u *)(bp_ + 2u)) * (f16)(u16)mn_;
                    f16x2 dscv_ = {{dsc_, dsc_}}, dmnv_ = {{dmn_, dmn_}};
                    const u8 * qp_ = bp_ + 16u + ch_ * 32u + q_off_a;
                    u32 sh_ = sub_a ? 4u : 0u;
                    u32x2 p0_ = w9b_pack_u8_fma_(((*(const u32_u *)qp_) >> sh_) & 0x0f0f0f0fu, dscv_, dmnv_);
                    u32x2 p1_ = w9b_pack_u8_fma_(((*(const u32_u *)(qp_ + 4u)) >> sh_) & 0x0f0f0f0fu, dscv_, dmnv_);
                    {dst_v} = (u32x4){{p0_[0], p0_[1], p1_[0], p1_[1]}};
                }}"""
        if tn == "q5_k":
            if sm == 1:
                return f"""                u32x4 {dst_v};
                {{
                    const u32 sb_ = ({kn_var}) >> 2, sbi_ = ((({kn_var}) & 3u) << 1) + sub_a, j_ = sbi_ >> 1;
                    const u8 * tb_ = a_rt_base{p_idx} + (u64)sb_ * 2816ULL;
                    u32x4 hdr_ = *(const u32x4 *)(tb_ + 2560u + rl_a * 16u);
                    union {{ u32 u; f16x2 f; }} h0u_; h0u_.u = hdr_[0];
                    u32 p01_ = (j_ == 0u) ? hdr_[1] : __builtin_amdgcn_alignbit(hdr_[2], hdr_[1], 24u);
                    u32 p23_ = (j_ == 2u) ? __builtin_amdgcn_alignbit(hdr_[3], hdr_[2], 16u) : (hdr_[3] >> 8u);
                    u32 pk_ = ((j_ < 2u) ? p01_ : p23_) >> (sub_a ? 12u : 0u);
                    f16 dsc_ = h0u_.f[0] * (f16)(u16)(pk_ & 63u);
                    f16 dmn_ = -h0u_.f[1] * (f16)(u16)((pk_ >> 6u) & 63u);
                    f16x2 dscv_ = {{dsc_, dsc_}}, dmnv_ = {{dmn_, dmn_}};
                    u32 sh_ = sub_a ? 4u : 0u;
                    u32x2 wv_ = *(const u32x2 *)(tb_ + rl_a * 128u + j_ * 32u + q_off_a);
                    u32x2 hv_ = *(const u32x2 *)(tb_ + 2048u + rl_a * 32u + q_off_a);
                    u32 q0_ = ((wv_[0] >> sh_) & 0x0f0f0f0fu) | (((hv_[0] >> sbi_) & 0x01010101u) << 4);
                    u32 q1_ = ((wv_[1] >> sh_) & 0x0f0f0f0fu) | (((hv_[1] >> sbi_) & 0x01010101u) << 4);
                    u32x2 p0_ = w9b_pack_u8_fma_(q0_, dscv_, dmnv_), p1_ = w9b_pack_u8_fma_(q1_, dscv_, dmnv_);
                    {dst_v} = (u32x4){{p0_[0], p0_[1], p1_[0], p1_[1]}};
                }}"""
            return f"""                u32x4 {dst_v};
                {{
                    const u32 sb_ = ({kn_var}) >> 2, sbi_ = ((({kn_var}) & 3u) << 1) + sub_a, j_ = sbi_ >> 1;
                    const u8 * bp_ = a_b + (u64)(m_tile * 128u + sr8 + {row_add}u) * a_nb1_eff + (u64)sb_ * 176ULL;
                    u32 sc_, mm_; get_scale_min_k4((i32)sbi_, bp_ + 4u, &sc_, &mm_);
                    f16 dsc_ = (*(const f16_u *)bp_) * (f16)(u16)sc_;
                    f16 dmn_ = -(*(const f16_u *)(bp_ + 2u)) * (f16)(u16)mm_;
                    f16x2 dscv_ = {{dsc_, dsc_}}, dmnv_ = {{dmn_, dmn_}};
                    u32 sh_ = sub_a ? 4u : 0u;
                    u32 w0_ = (*(const u32_u *)(bp_ + 48u + j_ * 32u + q_off_a)) >> sh_;
                    u32 w1_ = (*(const u32_u *)(bp_ + 52u + j_ * 32u + q_off_a)) >> sh_;
                    u32 h0_ = *(const u32_u *)(bp_ + 16u + q_off_a), h1_ = *(const u32_u *)(bp_ + 20u + q_off_a);
                    u32 q0_ = (w0_ & 0x0f0f0f0fu) | (((h0_ >> sbi_) & 0x01010101u) << 4);
                    u32 q1_ = (w1_ & 0x0f0f0f0fu) | (((h1_ >> sbi_) & 0x01010101u) << 4);
                    u32x2 p0_ = w9b_pack_u8_fma_(q0_, dscv_, dmnv_), p1_ = w9b_pack_u8_fma_(q1_, dscv_, dmnv_);
                    {dst_v} = (u32x4){{p0_[0], p0_[1], p1_[0], p1_[1]}};
                }}"""
        # q6_k
        if sm == 1:
            return f"""                u32x4 {dst_v};
                {{
                    const u32 sb_ = ({kn_var}) >> 2, h_ = (({kn_var}) >> 1) & 1u, qi_ = ((({kn_var}) & 1u) << 1) + sub_a;
                    const u8 * tb_ = a_rt_base{p_idx} + (u64)sb_ * 3360ULL;
                    f16 dsh_ = (*(const f16 *)(tb_ + 3328u + rl_a * 2u)) * (f16)((const i8 *)(tb_ + 3072u + rl_a * 16u))[((({kn_var}) & 3u) << 2) + (g8 >> 1)];
                    f16 m32_ = dsh_ * (f16)(-32.0f);
                    f16x2 dshv_ = {{dsh_, dsh_}}, m32v_ = {{m32_, m32_}};
                    u32x2 qlv_ = *(const u32x2 *)(tb_ + rl_a * 128u + h_ * 64u + ((qi_ & 1u) ? 32u : 0u) + q_off_a);
                    u32x2 qhv_ = *(const u32x2 *)(tb_ + 2048u + rl_a * 64u + h_ * 32u + q_off_a);
                    const u32 qls_ = (qi_ >= 2u) ? 4u : 0u, qhs_ = qi_ * 2u;
                    u32 q0_ = ((qlv_[0] >> qls_) & 0x0f0f0f0fu) | (((qhv_[0] >> qhs_) & 0x03030303u) << 4);
                    u32 q1_ = ((qlv_[1] >> qls_) & 0x0f0f0f0fu) | (((qhv_[1] >> qhs_) & 0x03030303u) << 4);
                    u32x2 p0_ = w9b_pack_u8_fma_(q0_, dshv_, m32v_), p1_ = w9b_pack_u8_fma_(q1_, dshv_, m32v_);
                    {dst_v} = (u32x4){{p0_[0], p0_[1], p1_[0], p1_[1]}};
                }}"""
        return f"""                u32x4 {dst_v};
                {{
                    const u32 sb_ = ({kn_var}) >> 2, h_ = (({kn_var}) >> 1) & 1u, qi_ = ((({kn_var}) & 1u) << 1) + sub_a;
                    const u8 * bp_ = a_b + (u64)(m_tile * 128u + sr8 + {row_add}u) * a_nb1_eff + (u64)sb_ * 210ULL;
                    f16 dsh_ = (*(const f16_u *)(bp_ + 208u)) * (f16)((const i8 *)(bp_ + 192u))[((({kn_var}) & 3u) << 2) + (g8 >> 1)];
                    f16 m32_ = dsh_ * (f16)(-32.0f);
                    f16x2 dshv_ = {{dsh_, dsh_}}, m32v_ = {{m32_, m32_}};
                    const u8 * qlp_ = bp_ + h_ * 64u + ((qi_ & 1u) ? 32u : 0u) + q_off_a;
                    const u8 * qhp_ = bp_ + 128u + h_ * 32u + q_off_a;
                    const u32 qls_ = (qi_ >= 2u) ? 4u : 0u, qhs_ = qi_ * 2u;
                    u32 q0_ = (((*(const u32_u *)qlp_) >> qls_) & 0x0f0f0f0fu) | ((((*(const u32_u *)qhp_) >> qhs_) & 0x03030303u) << 4);
                    u32 q1_ = (((*(const u32_u *)(qlp_ + 4u)) >> qls_) & 0x0f0f0f0fu) | ((((*(const u32_u *)(qhp_ + 4u)) >> qhs_) & 0x03030303u) << 4);
                    u32x2 p0_ = w9b_pack_u8_fma_(q0_, dshv_, m32v_), p1_ = w9b_pack_u8_fma_(q1_, dshv_, m32v_);
                    {dst_v} = (u32x4){{p0_[0], p0_[1], p1_[0], p1_[1]}};
                }}"""

    def _q8_db64_slice(la_nm, lb_nm, ks_a, ks_b):
        ca0 = f"(({ks_a//8}u ^ sw_a) * 8u)"
        ca1 = f"(({ks_a//8 + 1}u ^ sw_a) * 8u)"
        cb0 = f"(({ks_b//8}u ^ sw_b) * 8u)"
        cb1 = f"(({ks_b//8 + 1}u ^ sw_b) * 8u)"
        return f"""            {{
                const __attribute__((address_space(3))) f16 * ap0 = {la_nm} + a_row_b + {ca0};
                const __attribute__((address_space(3))) f16 * ap1 = {la_nm} + a_row_b + {ca1};
                const __attribute__((address_space(3))) f16 * bp0 = {lb_nm} + b_row_b + {cb0};
                const __attribute__((address_space(3))) f16 * bp1 = {lb_nm} + b_row_b + {cb1};
                f16x16 fa0 = lds_ld2_f16_(ap0,           ap1);
                f16x16 fa1 = lds_ld2_f16_(ap0 + 16u*64u, ap1 + 16u*64u);
                f16x16 fa2 = lds_ld2_f16_(ap0 + 32u*64u, ap1 + 32u*64u);
                f16x16 fa3 = lds_ld2_f16_(ap0 + 48u*64u, ap1 + 48u*64u);
                f16x16 fb_c = lds_ld2_f16_(bp0,           bp1);
                f16x16 fb_n = lds_ld2_f16_(bp0 + 16u*32u, bp1 + 16u*32u);
                __builtin_amdgcn_s_setprio(1);
                acc_0_0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fb_c, fa0, acc_0_0);
                acc_0_1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fb_c, fa1, acc_0_1);
                acc_0_2 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fb_c, fa2, acc_0_2);
                acc_0_3 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fb_c, fa3, acc_0_3);
                __builtin_amdgcn_s_setprio(0);
                fb_c = lds_ld2_f16_(bp0 + 32u*32u, bp1 + 32u*32u);
                __builtin_amdgcn_s_setprio(1);
                acc_1_0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fb_n, fa0, acc_1_0);
                acc_1_1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fb_n, fa1, acc_1_1);
                acc_1_2 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fb_n, fa2, acc_1_2);
                acc_1_3 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fb_n, fa3, acc_1_3);
                __builtin_amdgcn_s_setprio(0);
                fb_n = lds_ld2_f16_(bp0 + 48u*32u, bp1 + 48u*32u);
                __builtin_amdgcn_s_setprio(1);
                acc_2_0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fb_c, fa0, acc_2_0);
                acc_2_1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fb_c, fa1, acc_2_1);
                acc_2_2 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fb_c, fa2, acc_2_2);
                acc_2_3 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fb_c, fa3, acc_2_3);
                acc_3_0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fb_n, fa0, acc_3_0);
                acc_3_1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fb_n, fa1, acc_3_1);
                acc_3_2 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fb_n, fa2, acc_3_2);
                acc_3_3 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fb_n, fa3, acc_3_3);
                __builtin_amdgcn_s_setprio(0);
            }}"""

    for tn, (k_sh, t_bytes, rpt) in DBA64_Q_CFG.items():
        def _dba64_loop(sm, tn=tn):
            return f"""        const u32 k_off = 0u;
        {{
            const u32 kb0 = k_off << 6;
{_dba64_q_ld(tn, "ta0", 0, "k_off", sm)}
{_dba64_q_ld(tn, "ta1", 1, "k_off", sm)}
{_dba64_q_ld(tn, "ta2", 2, "k_off", sm)}
{_dba64_q_ld(tn, "ta3", 3, "k_off", sm)}
            *(__attribute__((address_space(3))) u32x4 *)(la + s_off_a +  0u*64u) = ta0;
            *(__attribute__((address_space(3))) u32x4 *)(la + s_off_a + 32u*64u) = ta1;
            *(__attribute__((address_space(3))) u32x4 *)(la + s_off_a + 64u*64u) = ta2;
            *(__attribute__((address_space(3))) u32x4 *)(la + s_off_a + 96u*64u) = ta3;
            const u8 * bp_k = b_row_base + (u64)(kb0 + g4 * 8u) * 2u;
            *(__attribute__((address_space(3))) u32x4 *)(lb0 + s_off_b +   0u*32u) = *(const u32x4 *)(bp_k);
            *(__attribute__((address_space(3))) u32x4 *)(lb0 + s_off_b +  64u*32u) = *(const u32x4 *)(bp_k +  64u * b_nb1);
            *(__attribute__((address_space(3))) u32x4 *)(lb0 + s_off_b + 128u*32u) = *(const u32x4 *)(bp_k + 128u * b_nb1);
            *(__attribute__((address_space(3))) u32x4 *)(lb0 + s_off_b + 192u*32u) = *(const u32x4 *)(bp_k + 192u * b_nb1);
        }}
        BARRIER();
        u32 kc = k_off;
        u32 cur_buf = 0u;
        for (u32 ki = 0u; ki + 1u < nk; ++ki) {{
            u32 kn = kc + 1u; if (kn >= nk) kn -= nk;
            const u32 kbc = kc << 6, kbn = kn << 6;
            __attribute__((address_space(3))) f16 * la_rd = la + cur_buf * (128u * 64u);
            __attribute__((address_space(3))) f16 * la_wr = la + (1u - cur_buf) * (128u * 64u);
            {{
{_dba64_q_ld(tn, "ta0", 0, "kn", sm)}
{_dba64_q_ld(tn, "ta1", 1, "kn", sm)}
                const u8 * bp_k = b_row_base + (u64)(kbc + 32u + g4 * 8u) * 2u;
                u32x4 tb0 = *(const u32x4 *)(bp_k);
                u32x4 tb1 = *(const u32x4 *)(bp_k +  64u * b_nb1);
                u32x4 tb2 = *(const u32x4 *)(bp_k + 128u * b_nb1);
                u32x4 tb3 = *(const u32x4 *)(bp_k + 192u * b_nb1);
{_q8_db64_slice("la_rd", "lb0", 0, 0)}
{_q8_db64_slice("la_rd", "lb0", 16, 16)}
                *(__attribute__((address_space(3))) u32x4 *)(la_wr + s_off_a +  0u*64u) = ta0;
                *(__attribute__((address_space(3))) u32x4 *)(la_wr + s_off_a + 32u*64u) = ta1;
                *(__attribute__((address_space(3))) u32x4 *)(lb1 + s_off_b +   0u*32u) = tb0;
                *(__attribute__((address_space(3))) u32x4 *)(lb1 + s_off_b +  64u*32u) = tb1;
                *(__attribute__((address_space(3))) u32x4 *)(lb1 + s_off_b + 128u*32u) = tb2;
                *(__attribute__((address_space(3))) u32x4 *)(lb1 + s_off_b + 192u*32u) = tb3;
                BARRIER();
            }}
            {{
{_dba64_q_ld(tn, "ta2", 2, "kn", sm)}
{_dba64_q_ld(tn, "ta3", 3, "kn", sm)}
                const u8 * bp_k = b_row_base + (u64)(kbn + g4 * 8u) * 2u;
                u32x4 tb0 = *(const u32x4 *)(bp_k);
                u32x4 tb1 = *(const u32x4 *)(bp_k +  64u * b_nb1);
                u32x4 tb2 = *(const u32x4 *)(bp_k + 128u * b_nb1);
                u32x4 tb3 = *(const u32x4 *)(bp_k + 192u * b_nb1);
{_q8_db64_slice("la_rd", "lb1", 32, 0)}
{_q8_db64_slice("la_rd", "lb1", 48, 16)}
                *(__attribute__((address_space(3))) u32x4 *)(la_wr + s_off_a + 64u*64u) = ta2;
                *(__attribute__((address_space(3))) u32x4 *)(la_wr + s_off_a + 96u*64u) = ta3;
                *(__attribute__((address_space(3))) u32x4 *)(lb0 + s_off_b +   0u*32u) = tb0;
                *(__attribute__((address_space(3))) u32x4 *)(lb0 + s_off_b +  64u*32u) = tb1;
                *(__attribute__((address_space(3))) u32x4 *)(lb0 + s_off_b + 128u*32u) = tb2;
                *(__attribute__((address_space(3))) u32x4 *)(lb0 + s_off_b + 192u*32u) = tb3;
                BARRIER();
            }}
            kc = kn;
            cur_buf ^= 1u;
        }}
        {{
            const u32 kbc = kc << 6;
            __attribute__((address_space(3))) f16 * la_rd = la + cur_buf * (128u * 64u);
            {{
                const u8 * bp_k = b_row_base + (u64)(kbc + 32u + g4 * 8u) * 2u;
                u32x4 tb0 = *(const u32x4 *)(bp_k);
                u32x4 tb1 = *(const u32x4 *)(bp_k +  64u * b_nb1);
                u32x4 tb2 = *(const u32x4 *)(bp_k + 128u * b_nb1);
                u32x4 tb3 = *(const u32x4 *)(bp_k + 192u * b_nb1);
{_q8_db64_slice("la_rd", "lb0", 0, 0)}
{_q8_db64_slice("la_rd", "lb0", 16, 16)}
                *(__attribute__((address_space(3))) u32x4 *)(lb1 + s_off_b +   0u*32u) = tb0;
                *(__attribute__((address_space(3))) u32x4 *)(lb1 + s_off_b +  64u*32u) = tb1;
                *(__attribute__((address_space(3))) u32x4 *)(lb1 + s_off_b + 128u*32u) = tb2;
                *(__attribute__((address_space(3))) u32x4 *)(lb1 + s_off_b + 192u*32u) = tb3;
                BARRIER();
            }}
{_q8_db64_slice("la_rd", "lb1", 32, 0)}
{_q8_db64_slice("la_rd", "lb1", 48, 16)}
        }}"""
        if rpt == 4:
            rt_setup = f"""    const u32 rl_a = sr8 & 3u;
    const u64 a_rt_stride = (u64)(k >> {k_sh}) * {t_bytes}ULL;
    const u8 * a_rt_base0 = a_b + (u64)((m_tile * 128u + sr8) >> 2) * a_rt_stride;
    const u8 * a_rt_base1 = a_rt_base0 + 8ULL * a_rt_stride;
    const u8 * a_rt_base2 = a_rt_base0 + 16ULL * a_rt_stride;
    const u8 * a_rt_base3 = a_rt_base0 + 24ULL * a_rt_stride;"""
        else:
            rt_setup = f"""    const u32 rl_a = sr8 & 15u;
    const u64 a_rt_stride = (u64)(k >> {k_sh}) * {t_bytes}ULL;
    const u8 * a_rt_base0 = a_b + (u64)(m_tile * 8u + (sr8 >> 4)) * a_rt_stride;
    const u8 * a_rt_base1 = a_rt_base0 + 2ULL * a_rt_stride;
    const u8 * a_rt_base2 = a_rt_base0 + 4ULL * a_rt_stride;
    const u8 * a_rt_base3 = a_rt_base0 + 6ULL * a_rt_stride;"""
        # Drop 4x base pointer live regs for non-tail vs tail: compute base0 + stride offsets!
        body_db64_q = f"""
    __attribute__((address_space(3), aligned(16))) static f16 la[2 * 128 * 64];
    __attribute__((address_space(3), aligned(16))) static f16 lb0[256 * 32];
    __attribute__((address_space(3), aligned(16))) static f16 lb1[256 * 32];
    const u32 tid = LID_X(), wid = tid >> 5, lane = tid & 31u;
    const u32 sr8 = tid >> 3, g8 = tid & 7u;
    const u32 sr4 = tid >> 2, g4 = tid & 3u;
    const u32 sub_a = g8 >> 2, g4_a = g8 & 3u, q_off_a = g4_a * 8u;
    const u32 s_off_a = sr8 * 64u + (g8 ^ (sr8 & 7u)) * 8u;
    const u32 s_off_b = sr4 * 32u + (g4 ^ ((sr4 >> 1) & 3u)) * 8u;
    const u32 wg = uni_u32_(WG_X());
    const u32 m_tiles = uni_u32_((n + 127u) / 128u);
    const u32 grp_sz = uni_u32_((n_tiles <= 2u) ? 20u : 16u);
    const u32 grp_wgs = uni_u32_(grp_sz * n_tiles);
    const u32 grp_id = uni_u32_(wg / grp_wgs);
    const u32 first_m = uni_u32_(grp_id * grp_sz);
    const u32 grp_m = uni_u32_((m_tiles - first_m < grp_sz) ? (m_tiles - first_m) : grp_sz);
    const u32 in_grp = uni_u32_(wg - grp_id * grp_wgs);
    const u32 m_tile = uni_u32_(first_m + (in_grp % grp_m));
    const u32 nt_raw = uni_u32_(in_grp / grp_m);
    const u32 n_tile = uni_u32_((grp_id & 1u) ? (n_tiles - 1u - nt_raw) : nt_raw);
    const u32 bz = uni_u32_(WG_Z()), b2 = uni_u32_(bz % batch2), b3 = uni_u32_(bz / batch2);
    const bool is_soa = (uni_u32_((u32)(a_nb1 >> 63)) != 0u);
    const u64 a_nb1_eff = a_nb1 & ~(1ULL << 63);
    const u8 * a_b = a + (u64)(b2 / r2) * a_nb2 + (u64)(b3 / r3) * a_nb3;
    const u8 * b_b = b + (u64)b2 * b_nb2 + (u64)b3 * b_nb3;
    u8 * c_b = c + (u64)b2 * c_nb2 + (u64)b3 * c_nb3;
    const u8 * b_row_base = b_b + (u64)(n_tile * 256u + sr4) * b_nb1;
    const u32 wm = wid & 1u, wn = wid >> 1;
    const u32 lane_rc = lane & 15u, lane_half = lane >> 4;
    const u32 a_row_b = (wm * 64u + lane_rc) * 64u;
    const u32 b_row_b = (wn * 64u + lane_rc) * 32u;
    const u32 sw_a = lane_rc & 7u, sw_b = (lane_rc >> 1) & 3u;
    const bool m_full = true, n_full = true;
{acc_init_128x256}
    const u32 nk = k >> 6;
    if (is_soa) {{
{rt_setup}
{_dba64_loop(1)}
    }} else {{
{_dba64_loop(0)}
    }}
{chr(10).join(stores_128x256)}
"""
        out.append(emit_kernel(f"k_wmma_128x256_dbA64_{tn}", params_256, body_db64_q).replace(
            "__attribute__((amdgpu_kernel))",
            "__attribute__((amdgpu_kernel, amdgpu_flat_work_group_size(256, 256)))"))

    # --- Gufo-style RegW Q8_0 WMMA GEMM (MIT): weights in registers, 32 KiB B-only LDS,
    #     half-wave v_permlanex16(0, v, ..., fi=true) sharing (2 WMMAs / decoded weight),
    #     GroupedRasterTile, handles arbitrary n/m (including n=2880!), k%64==0 ---
    out.append("""
static inline u32 regw_swap_halves_(u32 v) {
    return (u32)__builtin_amdgcn_permlanex16(0, (int)v, 0x76543210u, 0xfedcba98u, true, false);
}
static inline f16x16 regw_swap_f16x16_(f16x16 v) {
    union { f16x16 h; u32 u[8]; } src, dst;
    src.h = v;
    #pragma unroll
    for (u32 i = 0u; i < 8u; ++i) dst.u[i] = regw_swap_halves_(src.u[i]);
    return dst.h;
}
struct RegWQ8Blk_ { u32x4 q0, q1; u32 d; };
static inline f16x16 regw_dec_q8_half_(u32x4 q, u32 d_u) {
    union { u16 u; f16 f; } hd; hd.u = (u16)d_u;
    f16x2 d2 = {hd.f, hd.f};
    u32x2 p0 = w9b_pack_q8_(q[0], d2);
    u32x2 p1 = w9b_pack_q8_(q[1], d2);
    u32x2 p2 = w9b_pack_q8_(q[2], d2);
    u32x2 p3 = w9b_pack_q8_(q[3], d2);
    union { u32 u[8]; f16x16 f; } r;
    r.u[0] = p0[0]; r.u[1] = p0[1]; r.u[2] = p1[0]; r.u[3] = p1[1];
    r.u[4] = p2[0]; r.u[5] = p2[1]; r.u[6] = p3[0]; r.u[7] = p3[1];
    return r.f;
}
static inline const __attribute__((address_space(1))) u8 * regw_uni_ptr_(const __attribute__((address_space(1))) u8 * p) {
    u64 v = (u64)p;
    u32 lo = __builtin_amdgcn_readfirstlane((u32)v);
    u32 hi = __builtin_amdgcn_readfirstlane((u32)(v >> 32));
    return (const __attribute__((address_space(1))) u8 *)(((u64)hi << 32) | (u64)lo);
}
static inline __attribute__((address_space(1))) u8 * regw_uni_wptr_(__attribute__((address_space(1))) u8 * p) {
    u64 v = (u64)p;
    u32 lo = __builtin_amdgcn_readfirstlane((u32)v);
    u32 hi = __builtin_amdgcn_readfirstlane((u32)(v >> 32));
    return (__attribute__((address_space(1))) u8 *)(((u64)hi << 32) | (u64)lo);
}
static inline __amdgpu_buffer_rsrc_t regw_rsrc_b_(const __attribute__((address_space(1))) u8 * p) {
    return __builtin_amdgcn_make_buffer_rsrc(
        (__attribute__((address_space(1))) void *)(u64)p,
        (short)0, 0x7fffffff, 0x31004000u);
}
static inline u32x4 regw_ld_dlc_b128_(__amdgpu_buffer_rsrc_t r, u32 off) {
    typedef int _i32x4 __attribute__((ext_vector_type(4)));
    union { _i32x4 iv; u32x4 uv; } u;
    u.iv = __builtin_amdgcn_raw_buffer_load_b128(r, (int)off, 0, 4);
    return u.uv;
}
static inline u32 regw_ld_dlc_b32_(__amdgpu_buffer_rsrc_t r, u32 off) {
    return (u32)__builtin_amdgcn_raw_buffer_load_b32(r, (int)off, 0, 4);
}
static inline void regw_st_f32_(__attribute__((address_space(1))) u8 * row_base, u32 off, float val) {
    u64 rb_u = (u64)row_base;
    __asm__ volatile("global_store_b32 %0, %1, %2" :: "v"(off), "v"(val), "s"(rb_u) : "memory");
}
""")
    regw_conv_params = ["const u8 * coef", "u8 * raw_out", "u64 coef_nb1", "u64 raw_nb1",
                        "u32 c_off_ch", "u32 conv_nr", "u8 * orig_dst", "u64 orig_nb1"]
    regw_attrs = "amdgpu_flat_work_group_size(256, 256), amdgpu_waves_per_eu(6, 6)"
    regw_raster_common = r"""    // Grid: ceil(m/128) token tiles x ceil(n/256) row tiles (GroupedRasterTile)
    const u32 t_tiles = uni_u32_((m + 127u) >> 7);
    const u32 r_tiles = uni_u32_((n + 255u) >> 8);
    const u64 w_bytes = (u64)n * (u64)(k >> 5) * 34ULL;
    const u32 grp_tok = uni_u32_((w_bytes <= (8ULL << 20)) ? 256u : ((m >= 4096u) ? 1024u : 4096u));
    const u32 grp_t   = uni_u32_((grp_tok >> 7) ? (grp_tok >> 7) : 1u);
    const u32 per_grp = uni_u32_(grp_t * r_tiles);
    const u32 grp_id  = uni_u32_(wg / per_grp);
    const u32 t_first = uni_u32_(grp_id * grp_t);
    const u32 grp_w   = uni_u32_((t_tiles - t_first < grp_t) ? (t_tiles - t_first) : grp_t);
    const u32 rem     = uni_u32_(wg - grp_id * per_grp);
    const u32 t_tile  = uni_u32_(t_first + (rem % grp_w));
    const u32 r_tile  = uni_u32_(rem / grp_w);
    const u32 t0      = uni_u32_(t_tile * 128u);
    const u32 r0      = uni_u32_(r_tile * 256u);
    const u32 count   = uni_u32_((m - t0 < 128u) ? (m - t0) : 128u);"""
    regw_acc_init = r"""    f32x8 acc[8][2];
    #pragma unroll
    for (u32 f = 0u; f < 8u; ++f) {
        acc[f][0] = (f32x8){0,0,0,0,0,0,0,0};
        acc[f][1] = (f32x8){0,0,0,0,0,0,0,0};
    }"""
    regw_sa_scale = r"""    if (sa_ptr) {
        const float sc = *sa_ptr;
        #pragma unroll
        for (u32 f = 0u; f < 8u; ++f) { acc[f][0] *= sc; acc[f][1] *= sc; }
    }"""
    # MIT Gufo ConvEpilogue port: fused Q8_0 GEMM + 4-tap depthwise causal conv + SiLU in registers!
    # Writes conv_out[3..count-1] directly (0 intermediate proj DRAM traffic!) and only 6 raw boundary rows/tile to raw_out.
    regw_conv_epi = r"""    #pragma unroll
    for (u32 f = 0u; f < 8u; ++f) {
        float rr_[16];
        #pragma unroll
        for (u32 e = 0u; e < 8u; ++e) {
            float own_ = acc[f][0][e];
            union { float f; u32 u; } os_, od_; os_.f = acc[f][1][e];
            od_.u = regw_swap_halves_fast_(os_.u);
            float oth_ = od_.f;
            rr_[2u * e]      = half ? oth_ : own_;
            rr_[2u * e + 1u] = half ? own_ : oth_;
        }
        #pragma unroll
        for (u32 i = 0u; i < 16u; ++i) {
            __asm__ volatile("" : "+v"(rr_[i]));
            acc[f][i >> 3][i & 7u] = rr_[i];
        }
    }
    if (channel < n) {
        const u32 ch_g = c_off_ch + channel;
        const bool full_tile = (uni_u32_(count) == 128u);
        const bool c_u32_ok  = (uni_u32_(((u64)n * c_nb0) < (1ULL << 32)) != 0u);
        u32 ch_g_off = ch_g * 4u;
        __asm__ volatile("" : "+v"(ch_g_off));
        if (!orig_dst || ch_g < conv_nr) {
            const f32x4 cw = *(const __attribute__((address_space(1))) f32x4 *)(coef + (u64)ch_g * coef_nb1);
            float cw0 = cw[0], cw1 = cw[1], cw2 = cw[2], cw3 = cw[3];
            __asm__ volatile("" : "+v"(cw0), "+v"(cw1), "+v"(cw2), "+v"(cw3));
            const u64 raw_nb1_s = ((u64)uni_u32_((u32)(raw_nb1 >> 32)) << 32) | (u64)uni_u32_((u32)raw_nb1);
            __attribute__((address_space(1))) u8 * rp_b = regw_uni_wptr_((__attribute__((address_space(1))) u8 *)raw_out + (u64)(t_tile * 6u) * raw_nb1_s);
            if (full_tile) {
                regw_st_f32_(rp_b, ch_g_off, acc[0][0][0]); rp_b += raw_nb1_s;
                regw_st_f32_(rp_b, ch_g_off, acc[0][0][1]); rp_b += raw_nb1_s;
                regw_st_f32_(rp_b, ch_g_off, acc[0][0][2]); rp_b += raw_nb1_s;
                regw_st_f32_(rp_b, ch_g_off, acc[7][1][5]); rp_b += raw_nb1_s;
                regw_st_f32_(rp_b, ch_g_off, acc[7][1][6]); rp_b += raw_nb1_s;
                regw_st_f32_(rp_b, ch_g_off, acc[7][1][7]);
            } else {
                const u32 last3_lo = uni_u32_((count >= 3u) ? (count - 3u) : 0u);
                __attribute__((address_space(1))) u8 * rp_h = rp_b;
                #pragma unroll
                for (u32 t_ = 0u; t_ < 3u; ++t_) {
                    if (t_ < count) regw_st_f32_(rp_h, ch_g_off, acc[0][0][t_]);
                    rp_h += raw_nb1_s;
                }
                __attribute__((address_space(1))) u8 * rp_t = rp_b + 3ULL * raw_nb1_s;
                #pragma unroll
                for (u32 f = 0u; f < 8u; ++f) {
                    if (16u * f + 16u > last3_lo && 16u * f < count) {
                        #pragma unroll
                        for (u32 i = 0u; i < 16u; ++i) {
                            const u32 t_ = 16u * f + i;
                            if (t_ >= last3_lo && t_ < count) {
                                regw_st_f32_(regw_uni_wptr_(rp_t + (u64)(t_ - last3_lo) * raw_nb1_s), ch_g_off, acc[f][i >> 3][i & 7u]);
                            }
                        }
                    }
                }
            }
            const u64 c_nb1_s = ((u64)uni_u32_((u32)(c_nb1 >> 32)) << 32) | (u64)uni_u32_((u32)c_nb1);
            __attribute__((address_space(1))) u8 * c_row = regw_uni_wptr_(c_b + (u64)(t0 + 3u) * c_nb1_s);
            u32 c_off_u = channel * uni_u32_((u32)c_nb0);
            if (c_u32_ok) { __asm__ volatile("" : "+v"(c_off_u)); }
            const u64 c_off_b = (u64)channel * c_nb0;
            float h0 = 0.0f, h1 = 0.0f, h2 = 0.0f;
            #pragma unroll
            for (u32 f = 0u; f < 8u; ++f) {
                __asm__ volatile("" : "+v"(acc[f][0]), "+v"(acc[f][1]));
                float x_[19];
                x_[0] = h0; x_[1] = h1; x_[2] = h2;
                #pragma unroll
                for (u32 i = 0u; i < 16u; ++i) x_[3u + i] = acc[f][i >> 3][i & 7u];
                h0 = x_[16]; h1 = x_[17]; h2 = x_[18];
                const u32 i0_ = (f == 0u) ? 3u : 0u;
                #pragma unroll
                for (u32 i = i0_; i < 16u; ++i) {
                    if (full_tile || (16u * f + i < count)) {
                        float s_ = ((x_[i] * cw0 + x_[i + 1u] * cw1) + x_[i + 2u] * cw2) + x_[i + 3u] * cw3;
                        s_ = s_ * fast_rcpf_(1.0f + fast_expf_(-s_));
                        if (c_u32_ok) regw_st_f32_(c_row, c_off_u, s_);
                        else          *(float __attribute__((address_space(1))) *)(c_row + c_off_b) = s_;
                        c_row += c_nb1_s;
                    }
                }
            }
        } else {
            const u64 orig_nb1_s = ((u64)uni_u32_((u32)(orig_nb1 >> 32)) << 32) | (u64)uni_u32_((u32)orig_nb1);
            __attribute__((address_space(1))) u8 * o_row = regw_uni_wptr_((__attribute__((address_space(1))) u8 *)orig_dst + (u64)t0 * orig_nb1_s);
            #pragma unroll
            for (u32 f = 0u; f < 8u; ++f) {
                __asm__ volatile("" : "+v"(acc[f][0]), "+v"(acc[f][1]));
                if (full_tile || 16u * f + 16u <= count) {
                    #pragma unroll
                    for (u32 i = 0u; i < 16u; ++i) {
                        regw_st_f32_(o_row, ch_g_off, acc[f][i >> 3][i & 7u]);
                        o_row += orig_nb1_s;
                    }
                } else if (16u * f < count) {
                    #pragma unroll
                    for (u32 i = 0u; i < 16u; ++i) {
                        if (16u * f + i < count) regw_st_f32_(o_row, ch_g_off, acc[f][i >> 3][i & 7u]);
                        o_row += orig_nb1_s;
                    }
                }
            }
        }
    }"""

    def _regw_ld_fa_macro(name):
        return (f"    #define {name}(BUF_, F_, DST_) do {{ \\\n"
                f"        const __attribute__((address_space(3))) u32x4 * tk_ = s_lds + ((BUF_) * 1024u + (F_) * 128u); \\\n"
                f"        union {{ u32x4 u[2]; f16x16 h; }} _fa; \\\n"
                f"        _fa.u[0] = tk_[s0]; _fa.u[1] = tk_[s1]; \\\n"
                f"        (DST_) = _fa.h; \\\n"
                f"    }} while (0)")

    def _regw_x_macros(stage_var, x_base):
        return (f"    #define REGW_LOAD_X_(STG_) do {{ \\\n"
                f"        u32 s_c_ = ((STG_) < {stage_var}) ? (STG_) : ({stage_var} - 1u); \\\n"
                f"        const __attribute__((address_space(1))) u8 * xb_ = regw_uni_ptr_({x_base} + (u64)s_c_ * 128ULL); \\\n"
                f"        _Pragma(\"unroll\") \\\n"
                f"        for (u32 p = 0u; p < 4u; ++p) {{ \\\n"
                f"            u32 xo_ = x_off[p]; __asm__ volatile(\"\" : \"+v\"(xo_)); \\\n"
                f"            xv[p] = *(const __attribute__((address_space(1))) u32x4 *)(xb_ + xo_); \\\n"
                f"        }} \\\n"
                f"    }} while (0)\n"
                f"    #define REGW_STAGE_X_(BUF_) do {{ \\\n"
                f"        __attribute__((address_space(3))) u32x4 * xd_ = s_lds + (BUF_) * 1024u; \\\n"
                f"        _Pragma(\"unroll\") \\\n"
                f"        for (u32 p = 0u; p < 4u; ++p) xd_[x_slot[p]] = xv[p]; \\\n"
                f"    }} while (0)")

    def _regw_mul_macro(macro_name, ld_fa, swap_fn, extra_arg, du_decl, dec_lines):
        return (f"    #define {macro_name}(BUF_, KB_, BLK_{extra_arg}) do {{ \\\n"
                f"{du_decl}"
                f"        _Pragma(\"unroll\") \\\n"
                f"        for (u32 part = 0u; part < 2u; ++part) {{ \\\n"
                f"            _Pragma(\"unroll\") \\\n"
                f"            for (u32 f = 0u; f < 8u; ++f) {{ __asm__ volatile(\"\" : \"+v\"(acc[f][0]), \"+v\"(acc[f][1])); }} \\\n"
                f"{dec_lines}"
                f"            f16x16 w_oth = {swap_fn}(w_own); \\\n"
                f"            u32 ch0 = (KB_) * 4u + part * 2u; \\\n"
                f"            u32 s0  = (sub << 3) + (ch0 ^ (sub & 7u)); \\\n"
                f"            u32 s1  = (sub << 3) + ((ch0 + 1u) ^ (sub & 7u)); \\\n"
                f"            f16x16 fa_c, fa_n; \\\n"
                f"            {ld_fa}((BUF_), 0u, fa_c); \\\n"
                f"            __builtin_amdgcn_s_setprio(1); \\\n"
                f"            _Pragma(\"unroll\") \\\n"
                f"            for (u32 f = 0u; f < 8u; ++f) {{ \\\n"
                f"                if (f + 1u < 8u) {ld_fa}((BUF_), f + 1u, fa_n); \\\n"
                f"                __builtin_amdgcn_sched_barrier(0); \\\n"
                f"                acc[f][0] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fa_c, w_own, acc[f][0]); \\\n"
                f"                acc[f][1] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fa_c, w_oth, acc[f][1]); \\\n"
                f"                fa_c = fa_n; \\\n"
                f"            }} \\\n"
                f"            __builtin_amdgcn_s_setprio(0); \\\n"
                f"        }} \\\n"
                f"    }} while (0)")

    # Format specs for _emit_regw_128x256; future formats plug in via one dict entry here.
    regw_fmts = {
        "q8_0": {
            "params": params_256,
            "wid_decl": "    const u32 wid   = uni_u32_(tid >> 5);\n",
            "ptr_setup": (
                "    const bool is_soa = (uni_u32_((u32)(a_nb1 >> 63)) != 0u);\n"
                "    const u64 a_nb1_eff = a_nb1 & ~(1ULL << 63);\n"
                "    const __attribute__((address_space(1))) u8 * a_b = regw_uni_ptr_((const __attribute__((address_space(1))) u8 *)a + (u64)(b2 / r2) * a_nb2 + (u64)(b3 / r3) * a_nb3);\n"
                "    const __attribute__((address_space(1))) u8 * b_b = regw_uni_ptr_((const __attribute__((address_space(1))) u8 *)b + (u64)b2 * b_nb2 + (u64)b3 * b_nb3);\n"
                "    __attribute__((address_space(1))) u8 * c_b       = (__attribute__((address_space(1))) u8 *)(c + (u64)b2 * c_nb2 + (u64)b3 * c_nb3);"
            ),
            "stage_decl": "    const u32 stages  = uni_u32_(k >> 6);",
            "x_setup": r"""    // 4 chunks/thread to stage 128 tokens x 64 f16 values (= 1024 u32x4)
    u32 x_off[4];
    u32 x_slot[4];
    #pragma unroll
    for (u32 p = 0u; p < 4u; ++p) {
        u32 unit  = tid + p * 256u;
        u32 tok   = unit >> 3;
        u32 ch    = unit & 7u;
        u32 tk_c  = (tok < count) ? tok : (count - 1u);
        x_off[p]  = (u32)((u64)(t0 + tk_c) * b_nb1 + (u64)ch * 16ULL);
        x_slot[p] = (tok << 3) + (ch ^ (tok & 7u));
    }""",
            "x_macros": _regw_x_macros("stages", "b_b"),
            "w_setup": r"""    const u64 w_row_off_aos = (u64)ch_ld * a_nb1_eff;
    const u32 a_rt_stride_u = (u32)((u64)(k >> 6) * 1088ULL);
    const u32 w_tile_off_soa = (ch_ld >> 4) * a_rt_stride_u + (ch_ld & 15u) * 64u;
    const u32 d_tile_off_soa = (ch_ld >> 4) * a_rt_stride_u + 1024u + (ch_ld & 15u) * 4u;
    const u32 nkb = uni_u32_(k >> 5);
    #define REGW_LOAD_W_(KB_, BLK_, IS_SOA_) do { \
        u32 kbc_ = ((KB_) < nkb) ? (KB_) : (nkb - 1u); \
        if (IS_SOA_) { \
            const __attribute__((address_space(1))) u8 * wb_ = regw_uni_ptr_(a_b + (u64)(kbc_ >> 1) * 1088ULL); \
            u32 subk_ = (kbc_ & 1u); \
            u32 wo_ = w_tile_off_soa + subk_ * 32u; \
            u32 do_ = d_tile_off_soa + subk_ * 2u; \
            __asm__ volatile("" : "+v"(wo_), "+v"(do_)); \
            (BLK_).d  = *(const __attribute__((address_space(1))) u16_u *)(wb_ + do_); \
            (BLK_).q0 = *(const __attribute__((address_space(1))) u32x4_u *)(wb_ + wo_); \
            (BLK_).q1 = *(const __attribute__((address_space(1))) u32x4_u *)(wb_ + wo_ + 16u); \
        } else { \
            const __attribute__((address_space(1))) u8 * wb_ = regw_uni_ptr_(a_b + (u64)kbc_ * 34ULL); \
            u64 wo_ = w_row_off_aos; \
            __asm__ volatile("" : "+v"(wo_)); \
            (BLK_).d  = *(const __attribute__((address_space(1))) u16_u *)(wb_ + wo_); \
            (BLK_).q0 = *(const __attribute__((address_space(1))) u32x4_u *)(wb_ + wo_ + 2u); \
            (BLK_).q1 = *(const __attribute__((address_space(1))) u32x4_u *)(wb_ + wo_ + 18u); \
        } \
    } while (0)""",
            "k_macros": "\n".join([
                _regw_ld_fa_macro("REGW_LD_FA_"),
                _regw_mul_macro(
                    "REGW_MUL_", "REGW_LD_FA_", "regw_swap_f16x16_", "", "",
                    "            f16x16 w_own = regw_dec_q8_half_((part == 0u) ? (BLK_).q0 : (BLK_).q1, (BLK_).d); \\\n"),
            ]),
            "k_loop": r"""    if (is_soa) {
        struct RegWQ8Blk_ blk0, blk1;
        REGW_LOAD_W_(0u, blk0, 1);
        REGW_LOAD_W_(1u, blk1, 1);
        REGW_LOAD_X_(0u);
        REGW_STAGE_X_(0u);
        BARRIER();
        for (u32 st = 0u; st < stages; ++st) {
            REGW_LOAD_X_(st + 1u);
            REGW_MUL_(st & 1u, 0u, blk0);
            REGW_LOAD_W_(st * 2u + 2u, blk0, 1);
            REGW_MUL_(st & 1u, 1u, blk1);
            REGW_LOAD_W_(st * 2u + 3u, blk1, 1);
            REGW_STAGE_X_((st + 1u) & 1u);
            BARRIER();
        }
    } else {
        struct RegWQ8Blk_ blk0, blk1;
        REGW_LOAD_W_(0u, blk0, 0);
        REGW_LOAD_W_(1u, blk1, 0);
        REGW_LOAD_X_(0u);
        REGW_STAGE_X_(0u);
        BARRIER();
        for (u32 st = 0u; st < stages; ++st) {
            REGW_LOAD_X_(st + 1u);
            REGW_MUL_(st & 1u, 0u, blk0);
            REGW_LOAD_W_(st * 2u + 2u, blk0, 0);
            REGW_MUL_(st & 1u, 1u, blk1);
            REGW_LOAD_W_(st * 2u + 3u, blk1, 0);
            REGW_STAGE_X_((st + 1u) & 1u);
            BARRIER();
        }
    }
    #undef REGW_LOAD_X_
    #undef REGW_STAGE_X_
    #undef REGW_LOAD_W_
    #undef REGW_MUL_""",
        },
        "q8_0_dc": {
            "params": params_256 + ["const u8 * dc"],
            "wid_decl": "",
            "ptr_setup": (
                "    const __attribute__((address_space(1))) u8 * a_b  = regw_uni_ptr_((const __attribute__((address_space(1))) u8 *)a + (u64)(b2 / r2) * a_nb2 + (u64)(b3 / r3) * a_nb3);\n"
                "    const __attribute__((address_space(1))) u8 * dc_b = regw_uni_ptr_((const __attribute__((address_space(1))) u8 *)dc);\n"
                "    const __attribute__((address_space(1))) u8 * b_b  = regw_uni_ptr_((const __attribute__((address_space(1))) u8 *)b + (u64)b2 * b_nb2 + (u64)b3 * b_nb3);\n"
                "    __attribute__((address_space(1))) u8 * c_b        = (__attribute__((address_space(1))) u8 *)(c + (u64)b2 * c_nb2 + (u64)b3 * c_nb3);"
            ),
            "stage_decl": "    const u32 nc      = uni_u32_(k >> 6);",
            "x_setup": r"""    const u32 b_nb1_u = uni_u32_((u32)b_nb1);
    const __attribute__((address_space(1))) u8 * b_t0 = regw_uni_ptr_(b_b + (u64)t0 * b_nb1);
    u32 x_off[4];
    u32 x_slot[4];
    #pragma unroll
    for (u32 p = 0u; p < 4u; ++p) {
        u32 unit = tid + p * 256u;
        u32 tok  = unit >> 3;
        u32 ch   = unit & 7u;
        u32 tk_c = (tok < count) ? tok : (count - 1u);
        x_off[p]  = tk_c * b_nb1_u + (ch << 4);
        x_slot[p] = (tok << 3) + (ch ^ (tok & 7u));
    }
""",
            "x_macros": _regw_x_macros("nc", "b_t0"),
            "w_setup": r"""    const u32 s_chunk = uni_u32_(n * 4u);
    const u32 q_chunk = uni_u32_(n * 64u);
    const bool use_dlc_a = (uni_u32_((w_bytes > (8ULL << 20)) && (m <= grp_tok)) != 0u);
    const u32 w_off_dc = ch_ld * 64u;
    #define REGW_DC_LOAD_PAIR_(QB_, C_, B0_, B1_, SC_) do { \
        u32 _wo = w_off_dc; __asm__ volatile("" : "+v"(_wo)); \
        u32 _so = ch_ld * 4u; __asm__ volatile("" : "+v"(_so)); \
        u32 _cc = ((C_) < nc) ? (C_) : (nc - 1u); \
        const __attribute__((address_space(1))) u8 * _sb = regw_uni_ptr_(dc_b + (u64)_cc * (u64)s_chunk); \
        if (use_dlc_a) { \
            const __amdgpu_buffer_rsrc_t _rq = regw_rsrc_b_(QB_); \
            const __amdgpu_buffer_rsrc_t _rs = regw_rsrc_b_(_sb); \
            (B0_).q0 = regw_ld_dlc_b128_(_rq, _wo + 0u); \
            (B0_).q1 = regw_ld_dlc_b128_(_rq, _wo + 16u); \
            (B1_).q0 = regw_ld_dlc_b128_(_rq, _wo + 32u); \
            (B1_).q1 = regw_ld_dlc_b128_(_rq, _wo + 48u); \
            (SC_)    = regw_ld_dlc_b32_(_rs, _so); \
        } else { \
            (B0_).q0 = *(const __attribute__((address_space(1))) u32x4 *)((QB_) + _wo + 0u); \
            (B0_).q1 = *(const __attribute__((address_space(1))) u32x4 *)((QB_) + _wo + 16u); \
            (B1_).q0 = *(const __attribute__((address_space(1))) u32x4 *)((QB_) + _wo + 32u); \
            (B1_).q1 = *(const __attribute__((address_space(1))) u32x4 *)((QB_) + _wo + 48u); \
            (SC_)    = *(const __attribute__((address_space(1))) u32 *)(_sb + _so); \
        } \
    } while (0)""",
            "k_macros": "\n".join([
                _regw_ld_fa_macro("REGW_DC_LD_FA_"),
                _regw_mul_macro(
                    "REGW_DC_BLK_", "REGW_DC_LD_FA_", "regw_swap_f16x16_fast_", ", D_U_",
                    "        const u32 _du = (D_U_); \\\n",
                    "            u32x4 _qw = (part == 0u) ? (BLK_).q0 : (BLK_).q1; \\\n"
                    "            __asm__ volatile(\"\" : \"+v\"(_qw[0]), \"+v\"(_qw[1]), \"+v\"(_qw[2]), \"+v\"(_qw[3])); \\\n"
                    "            f16x16 w_own = regw_dec_q8_half_(_qw, _du); \\\n"),
            ]),
            "k_loop": r"""    if (nc > 0u) {
        struct RegWQ8DcBlk_ b0, b1;
        u32 sc;
        const __attribute__((address_space(1))) u8 * qb0 = regw_uni_ptr_(a_b);
        REGW_DC_LOAD_PAIR_(qb0, 0u, b0, b1, sc);
        REGW_LOAD_X_(0u);
        REGW_STAGE_X_(0u);
        BARRIER();
        for (u32 c = 0u; c < nc; ++c) {
            const u32 buf_  = c & 1u;
            const u32 nbuf_ = buf_ ^ 1u;
            const u32 c_nxt = (c + 1u < nc) ? (c + 1u) : (nc - 1u);
            const __attribute__((address_space(1))) u8 * qbn = regw_uni_ptr_(a_b + (u64)c_nxt * (u64)q_chunk);
            struct RegWQ8DcBlk_ n0, n1;
            u32 sc_n;
            REGW_LOAD_X_(c + 1u);
            if (c + 1u < nc) {
                REGW_DC_LOAD_PAIR_(qbn, c + 1u, n0, n1, sc_n);
            }
            REGW_DC_BLK_(buf_, 0u, b0, sc & 0xffffu);
            REGW_DC_BLK_(buf_, 1u, b1, sc >> 16);
            if (c + 1u < nc) { b0 = n0; b1 = n1; sc = sc_n; }
            REGW_STAGE_X_(nbuf_);
            BARRIER();
        }
    }
    #undef REGW_LOAD_X_
    #undef REGW_STAGE_X_
    #undef REGW_DC_LOAD_PAIR_
    #undef REGW_DC_LD_FA_
    #undef REGW_DC_BLK_""",
        },
    }

    def _regw_epilogue(fmt_key, epi_mode):
        if epi_mode == "conv":
            return regw_conv_epi
        if fmt_key == "q8_0":
            if epi_mode == "plain":
                store_body = "                        *(float *)(c_b + (u64)(t0 + t_rel) * c_nb1 + r_off) = acc[f][j][e];"
            else:
                store_body = """                        float _v = acc[f][j][e];
                        float _o = 0.0f;
                        if (_v > 0.0f) {
                            if (act_op == 1u) {
                                _o = _v * _v;
                            } else if (act_op == 5u) {
                                float _e = fast_expf_(-0.125f * _v);
                                float _t = 16.0f * ((1.0f - _e) * fast_rcpf_(1.0f + _e));
                                _o = _t * _t;
                            } else {
                                _o = _v;
                            }
                        } else if (act_op == 0u) {
                            _o = _v;
                        }
                        *(float *)(c_b + (u64)(t0 + t_rel) * c_nb1 + r_off) = _o;"""
            return f"""    #pragma unroll
    for (u32 j = 0u; j < 2u; ++j) {{
        const u32 out_r = channel ^ (16u * j);
        if (out_r < n) {{
            u64 r_off = (u64)out_r * c_nb0;
            #pragma unroll
            for (u32 f = 0u; f < 8u; ++f) {{
                __asm__ volatile("" : "+v"(acc[f][j]));
                bool whole = (f * 16u + 16u <= count);
                #pragma unroll
                for (u32 e = 0u; e < 8u; ++e) {{
                    u32 t_rel = f * 16u + e * 2u + half;
                    if (whole || t_rel < count) {{
{store_body}
                    }}
                }}
            }}
        }}
    }}"""
        if epi_mode == "plain":
            act_block = ""
            out_expr = "acc[f][j][e]"
        else:
            act_block = """                float _ov[8];
                if (act_op == 1u) {
                    #pragma unroll
                    for (u32 e = 0u; e < 8u; ++e) {
                        const float _v = acc[f][j][e];
                        _ov[e] = (_v > 0.0f) ? (_v * _v) : 0.0f;
                    }
                } else if (act_op == 5u) {
                    #pragma unroll
                    for (u32 e = 0u; e < 8u; ++e) {
                        const float _v = acc[f][j][e];
                        float _o = 0.0f;
                        if (_v > 0.0f) {
                            const float _e = fast_expf_(-0.125f * _v);
                            const float _t = 16.0f * ((1.0f - _e) * fast_rcpf_(1.0f + _e));
                            _o = _t * _t;
                        }
                        _ov[e] = _o;
                    }
                } else if (act_op == 0u) {
                    #pragma unroll
                    for (u32 e = 0u; e < 8u; ++e) _ov[e] = acc[f][j][e];
                } else {
                    #pragma unroll
                    for (u32 e = 0u; e < 8u; ++e) {
                        const float _v = acc[f][j][e];
                        _ov[e] = (_v > 0.0f) ? _v : 0.0f;
                    }
                }
"""
            out_expr = "_ov[e]"
        return f"""    const bool epi_u32_ok = (uni_u32_(((u64)n * c_nb0 + c_nb1) < (1ULL << 32)) != 0u);
    const bool full_tile  = (uni_u32_(count) == 128u);
    const u32 c_nb0_u = uni_u32_((u32)c_nb0);
    const u32 c_nb1_u = uni_u32_((u32)c_nb1);
    const u64 c_nb1_s = ((u64)uni_u32_((u32)(c_nb1 >> 32)) << 32) | (u64)c_nb1_u;
    const u64 c_step2_s = c_nb1_s * 2ULL;
    const u64 c_step16_s = c_nb1_s * 16ULL;
    __attribute__((address_space(1))) u8 * c_row_base = regw_uni_wptr_(c_b + (u64)t0 * c_nb1_s);
    #pragma unroll
    for (u32 j = 0u; j < 2u; ++j) {{
        const u32 out_r = channel ^ (16u * j);
        if (out_r < n) {{
            u32 out_off = out_r * c_nb0_u + half * c_nb1_u;
            if (epi_u32_ok) {{ __asm__ volatile("" : "+v"(out_off)); }}
            const u64 r_off_b = (u64)out_r * c_nb0 + (u64)half * c_nb1_s;
            __attribute__((address_space(1))) u8 * c_row_f = c_row_base;
            #pragma unroll
            for (u32 f = 0u; f < 8u; ++f) {{
                __asm__ volatile("" : "+v"(acc[f][j]));
{act_block}                __attribute__((address_space(1))) u8 * c_row = c_row_f;
                if (epi_u32_ok && (full_tile || f * 16u + 16u <= count)) {{
                    #pragma unroll
                    for (u32 e = 0u; e < 8u; ++e) {{
                        regw_st_f32_(c_row, out_off, {out_expr});
                        c_row += c_step2_s;
                    }}
                }} else {{
                    #pragma unroll
                    for (u32 e = 0u; e < 8u; ++e) {{
                        if (f * 16u + e * 2u + half < count) {{
                            if (epi_u32_ok) regw_st_f32_(regw_uni_wptr_(c_row), out_off, {out_expr});
                            else            *(float __attribute__((address_space(1))) *)(c_row + r_off_b) = {out_expr};
                        }}
                        c_row += c_step2_s;
                    }}
                }}
                c_row_f += c_step16_s;
            }}
        }}
    }}"""

    def _emit_regw_128x256(kname, fmt_key, epi_mode="plain"):
        spec = regw_fmts[fmt_key]
        params = list(spec["params"])
        w_setup = spec["w_setup"]
        if epi_mode == "plain" and fmt_key == "q8_0_dc":
            params.append("u32 n_stride")
            w_setup = w_setup.replace(
                "const u32 s_chunk = uni_u32_(n * 4u);\n    const u32 q_chunk = uni_u32_(n * 64u);",
                "const u32 s_chunk = uni_u32_(n_stride ? (n_stride * 4u) : (n * 4u));\n    const u32 q_chunk = uni_u32_(n_stride ? (n_stride * 64u) : (n * 64u));")
        elif epi_mode == "act":
            params.append("u32 act_op")
        elif epi_mode == "conv":
            params.extend(regw_conv_params)
            if fmt_key == "q8_0_dc":
                w_setup = w_setup.replace(
                    "const bool use_dlc_a = (uni_u32_((w_bytes > (8ULL << 20)) && (m <= grp_tok)) != 0u);",
                    "const bool use_dlc_a = false;")
        body = (
            "\n    __attribute__((address_space(3), aligned(16))) static u32x4 s_lds[2 * 128 * 8];\n"
            "    const u32 tid   = LID_X();\n"
            + spec["wid_decl"]
            + "    const u32 lane  = tid & 31u;\n"
            "    const u32 sub   = lane & 15u;\n"
            "    const u32 half  = lane >> 4;\n"
            "    const u32 wg    = uni_u32_(WG_X());\n"
            "    const u32 bz    = uni_u32_(WG_Z());\n"
            "    const u32 b2    = uni_u32_(bz % batch2);\n"
            "    const u32 b3    = uni_u32_(bz / batch2);\n"
            + spec["ptr_setup"] + "\n\n"
            + regw_raster_common + "\n"
            + spec["stage_decl"] + "\n"
            "    const u32 channel = r0 + tid;\n"
            "    const u32 ch_ld   = (channel < n) ? channel : (n - 1u);\n"
            + ("\n" if fmt_key == "q8_0" else "")
            + spec["x_setup"] + "\n"
            "    u32x4 xv[4];\n"
            + spec["x_macros"] + "\n\n"
            + w_setup + "\n\n"
            + regw_acc_init + "\n\n"
            + spec["k_macros"] + "\n\n"
            + spec["k_loop"] + "\n\n"
            + regw_sa_scale + ("\n\n" if epi_mode == "conv" or (epi_mode == "act" and fmt_key == "q8_0_dc") else "\n")
            + _regw_epilogue(fmt_key, epi_mode) + "\n"
        )
        return emit_kernel(kname, params, body, attrs=regw_attrs)

    out.append(_emit_regw_128x256("k_wmma_regw_q8_0", "q8_0", "plain"))

    # --- Q8_0 planar qs + chunk-major dc scales (1-shot GPU repack + 128B full-line double-load RegW, MIT Gufo) ---
    out.append("""
static inline u32 regw_swap_halves_fast_(u32 v) {
    return (u32)__builtin_amdgcn_permlanex16(0, (int)v, 0x76543210u, 0xfedcba98u, true, false);
}
static inline f16x16 regw_swap_f16x16_fast_(f16x16 v) {
    union { f16x16 h; u32 u[8]; } src, dst;
    src.h = v;
    #pragma unroll
    for (u32 i = 0u; i < 8u; ++i) dst.u[i] = regw_swap_halves_fast_(src.u[i]);
    return dst.h;
}
struct RegWQ8DcBlk_ { u32x4 q0, q1; };
""")
    out.append(emit_kernel(
        "k_repack_q8_0_dc",
        ["const u8 * src", "u8 * dst_q", "u8 * dst_dc", "u32 n", "u32 k", "u64 src_nb1"],
        r"""
    const u32 tid = LID_X();
    const u32 sub = tid & 3u;
    const u32 lc  = (tid >> 2) & 1u;
    const u32 lr  = tid >> 3;
    const u32 n_chunks = k >> 6;
    const u32 c = WG_X() * 2u + lc;
    const u32 r = WG_Y() * 32u + lr;
    if (c >= n_chunks || r >= n) return;
    const __attribute__((address_space(1))) u8 * sb =
        (const __attribute__((address_space(1))) u8 *)src + (u64)r * src_nb1 + (u64)c * 68ULL;
    const u64 s_off = (sub < 2u) ? (2ULL + (u64)sub * 16ULL) : (36ULL + (u64)(sub - 2u) * 16ULL);
    const u32x4 qv = *(const __attribute__((address_space(1))) u32x4_u *)(sb + s_off);
    *(__attribute__((address_space(1))) u32x4 *)(dst_q + ((u64)c * (u64)n + (u64)r) * 64ULL + (u64)sub * 16ULL) = qv;
    if (sub == 0u) {
        const u32 d0 = *(const __attribute__((address_space(1))) u16_u *)sb;
        const u32 d1 = *(const __attribute__((address_space(1))) u16_u *)(sb + 34ULL);
        *(__attribute__((address_space(1))) u32 *)(dst_dc + ((u64)c * (u64)n + (u64)r) * 4ULL) = d0 | (d1 << 16);
    }
""",
        attrs="amdgpu_flat_work_group_size(256, 256)"))

    out.append(_emit_regw_128x256("k_wmma_regw_q8_0_dc", "q8_0_dc", "plain"))
    out.append(_emit_regw_128x256("k_wmma_regw_q8_0_dc_act", "q8_0_dc", "act"))
    # Fused activation epilogue variant (act_op: 1 = relu^2, 5 = softcap-16 relu^2; zero overhead on k_wmma_regw_q8_0)
    out.append(_emit_regw_128x256("k_wmma_regw_q8_0_act", "q8_0", "act"))
    out.append(_emit_regw_128x256("k_wmma_regw_q8_0_conv", "q8_0", "conv"))
    out.append(_emit_regw_128x256("k_wmma_regw_q8_0_dc_conv", "q8_0_dc", "conv"))

    # Zero-LDS/zero-barrier planar-dc Q8_0 GEMM tail for small row remainders (e.g. n=257/260 -> rem=1..32).
    # Grid: (ceil(m/32), ceil(rem/4), 1), block: (256, 1, 1).
    # 8 waves x 4 tokens/wave = 32 tok/WG. Each wave loads 512 B coalesced bursts of b (32 lanes x 16 B)
    # and reuses each loaded Q8_0 block + scale + i8->f32 decode across all 4 tokens (4x fewer weight loads/convs!).
    out.append(emit_kernel(
        "k_mm_q8_dc_tail",
        ["const u8 * a", "const u8 * dc", "const u8 * b", "u8 * c",
         "u32 n_main", "u32 rem", "u32 n_tot", "u32 m", "u32 k",
         "u64 b_nb1", "u64 c_nb0", "u64 c_nb1", "const float * sa_ptr"],
        r"""
    const u32 tid    = LID_X();
    const u32 lane   = tid & 31u;
    const u32 wid    = tid >> 5;
    const u32 r_base = WG_Y() * 4u;
    const u32 r_cnt  = (rem > r_base) ? ((rem - r_base < 4u) ? (rem - r_base) : 4u) : 0u;
    if (r_cnt == 0u) return;
    const u32 t_base = WG_X() * 32u + wid * 4u;
    if (t_base >= m) return;
    const bool ok0 = true;
    const bool ok1 = (t_base + 1u < m);
    const bool ok2 = (t_base + 2u < m);
    const bool ok3 = (t_base + 3u < m);
    const u32 nc     = k >> 6;
    const u32 lane_k = lane & 7u;
    const u32 ci_lan = lane >> 3;
    const u32 d_hi   = lane_k >> 2;
    const u32 r0     = n_main + r_base;
    const __attribute__((address_space(1))) u8 * a_b  = (const __attribute__((address_space(1))) u8 *)a;
    const __attribute__((address_space(1))) u8 * dc_b = (const __attribute__((address_space(1))) u8 *)dc;
    const __attribute__((address_space(1))) u8 * b_p0 = (const __attribute__((address_space(1))) u8 *)b + (u64)t_base * b_nb1 + (u64)lane * 16ULL;
    const __attribute__((address_space(1))) u8 * b_p1 = b_p0 + (ok1 ? b_nb1 : 0ULL);
    const __attribute__((address_space(1))) u8 * b_p2 = b_p0 + (ok2 ? (b_nb1 * 2ULL) : 0ULL);
    const __attribute__((address_space(1))) u8 * b_p3 = b_p0 + (ok3 ? (b_nb1 * 3ULL) : 0ULL);

    #define Q8DT_DEC_W_(RI_, CI_, W0_, W1_, DF_) do { \
        const u64 _cr = (u64)(CI_) * (u64)n_tot + (u64)(r0 + (RI_)); \
        const u32x2 _qw = *(const __attribute__((address_space(1))) u32x2 *)(a_b + _cr * 64ULL + (u64)lane_k * 8ULL); \
        const u32 _du   = *(const __attribute__((address_space(1))) u32 *)(dc_b + _cr * 4ULL); \
        union { u16 u; f16 f; } _dh; _dh.u = (u16)(d_hi ? (_du >> 16) : (_du & 0xffffu)); \
        (DF_) = (float)_dh.f; \
        (W0_) = _qw[0]; (W1_) = _qw[1]; \
    } while (0)
    #define Q8DT_DOT8_(W0_, W1_, XH_, DF_, ACC_) do { \
        float _s = 0.0f; \
        _s = __builtin_fmaf((float)(i8)((W0_)),       (float)(XH_).h[0], _s); \
        _s = __builtin_fmaf((float)(i8)((W0_) >> 8),  (float)(XH_).h[1], _s); \
        _s = __builtin_fmaf((float)(i8)((W0_) >> 16), (float)(XH_).h[2], _s); \
        _s = __builtin_fmaf((float)(i8)((W0_) >> 24), (float)(XH_).h[3], _s); \
        _s = __builtin_fmaf((float)(i8)((W1_)),       (float)(XH_).h[4], _s); \
        _s = __builtin_fmaf((float)(i8)((W1_) >> 8),  (float)(XH_).h[5], _s); \
        _s = __builtin_fmaf((float)(i8)((W1_) >> 16), (float)(XH_).h[6], _s); \
        _s = __builtin_fmaf((float)(i8)((W1_) >> 24), (float)(XH_).h[7], _s); \
        (ACC_) = __builtin_fmaf((DF_), _s, (ACC_)); \
    } while (0)
    #define Q8DT_WSUM_(V_) do { \
        float _t; \
        __asm__("v_add_f32_dpp %0, %1, %1 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf" : "=v"(_t) : "v"(V_)); \
        __asm__("v_add_f32_dpp %0, %1, %1 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf" : "=v"(V_) : "v"(_t)); \
        __asm__("v_add_f32_dpp %0, %1, %1 row_half_mirror row_mask:0xf bank_mask:0xf" : "=v"(_t) : "v"(V_)); \
        __asm__("v_add_f32_dpp %0, %1, %1 row_mirror row_mask:0xf bank_mask:0xf" : "=v"(V_) : "v"(_t)); \
        union { float f; u32 u; } _a, _b; _a.f = (V_); \
        _b.u = (u32)__builtin_amdgcn_permlanex16(0, (int)_a.u, 0x76543210u, 0xfedcba98u, true, false); \
        (V_) = _a.f + _b.f; \
    } while (0)
    #define Q8DT_STORE4_(RI_, A0_, A1_, A2_, A3_) do { \
        float _v0 = (A0_), _v1 = (A1_), _v2 = (A2_), _v3 = (A3_); \
        Q8DT_WSUM_(_v0); Q8DT_WSUM_(_v1); Q8DT_WSUM_(_v2); Q8DT_WSUM_(_v3); \
        if (lane == 0u) { \
            const u64 _ro = (u64)(r0 + (RI_)) * c_nb0; \
            __attribute__((address_space(1))) u8 * _cp = (__attribute__((address_space(1))) u8 *)c + (u64)t_base * c_nb1 + _ro; \
            if (ok0) *(float __attribute__((address_space(1))) *)(_cp) = _v0 * sc; \
            if (ok1) *(float __attribute__((address_space(1))) *)(_cp + c_nb1) = _v1 * sc; \
            if (ok2) *(float __attribute__((address_space(1))) *)(_cp + c_nb1 * 2ULL) = _v2 * sc; \
            if (ok3) *(float __attribute__((address_space(1))) *)(_cp + c_nb1 * 3ULL) = _v3 * sc; \
        } \
    } while (0)

    const float sc = sa_ptr ? *sa_ptr : 1.0f;
    if (r_cnt == 1u) {
        float a00 = 0.0f, a01 = 0.0f, a02 = 0.0f, a03 = 0.0f;
        #pragma clang loop unroll(disable)
        for (u32 ci_base = 0u; ci_base < nc; ci_base += 4u) {
            const u32 ci = ci_base + ci_lan;
            if (ci < nc) {
                union { u32x4 u; f16 h[8]; } x0, x1, x2, x3;
                const u64 bo = (u64)ci_base * 128ULL;
                x0.u = *(const __attribute__((address_space(1))) u32x4 *)(b_p0 + bo);
                x1.u = ok1 ? *(const __attribute__((address_space(1))) u32x4 *)(b_p1 + bo) : (u32x4){0,0,0,0};
                x2.u = ok2 ? *(const __attribute__((address_space(1))) u32x4 *)(b_p2 + bo) : (u32x4){0,0,0,0};
                x3.u = ok3 ? *(const __attribute__((address_space(1))) u32x4 *)(b_p3 + bo) : (u32x4){0,0,0,0};
                u32 w0, w1; float df;
                Q8DT_DEC_W_(0u, ci, w0, w1, df);
                Q8DT_DOT8_(w0, w1, x0, df, a00);
                if (ok1) Q8DT_DOT8_(w0, w1, x1, df, a01);
                if (ok2) Q8DT_DOT8_(w0, w1, x2, df, a02);
                if (ok3) Q8DT_DOT8_(w0, w1, x3, df, a03);
            }
        }
        Q8DT_STORE4_(0u, a00, a01, a02, a03);
    } else {
        float acc[4][4] = {{0}};
        #pragma clang loop unroll(disable)
        for (u32 ci_base = 0u; ci_base < nc; ci_base += 4u) {
            const u32 ci = ci_base + ci_lan;
            if (ci < nc) {
                union { u32x4 u; f16 h[8]; } x0, x1, x2, x3;
                const u64 bo = (u64)ci_base * 128ULL;
                x0.u = *(const __attribute__((address_space(1))) u32x4 *)(b_p0 + bo);
                x1.u = ok1 ? *(const __attribute__((address_space(1))) u32x4 *)(b_p1 + bo) : (u32x4){0,0,0,0};
                x2.u = ok2 ? *(const __attribute__((address_space(1))) u32x4 *)(b_p2 + bo) : (u32x4){0,0,0,0};
                x3.u = ok3 ? *(const __attribute__((address_space(1))) u32x4 *)(b_p3 + bo) : (u32x4){0,0,0,0};
                #pragma unroll
                for (u32 ri = 0u; ri < 4u; ++ri) {
                    if (ri < r_cnt) {
                        u32 w0, w1; float df;
                        Q8DT_DEC_W_(ri, ci, w0, w1, df);
                        Q8DT_DOT8_(w0, w1, x0, df, acc[ri][0]);
                        if (ok1) Q8DT_DOT8_(w0, w1, x1, df, acc[ri][1]);
                        if (ok2) Q8DT_DOT8_(w0, w1, x2, df, acc[ri][2]);
                        if (ok3) Q8DT_DOT8_(w0, w1, x3, df, acc[ri][3]);
                    }
                }
            }
        }
        #pragma unroll
        for (u32 ri = 0u; ri < 4u; ++ri) {
            if (ri < r_cnt) Q8DT_STORE4_(ri, acc[ri][0], acc[ri][1], acc[ri][2], acc[ri][3]);
        }
    }
    #undef Q8DT_DEC_W_
    #undef Q8DT_DOT8_
    #undef Q8DT_WSUM_
    #undef Q8DT_STORE4_
""",
        attrs="amdgpu_flat_work_group_size(256, 256)"))

    # Boundary-row fixer for k_wmma_regw_q8_0_conv (fixes rows 0..2 of every 128-row tile + writes state_out!)
    out.append(emit_kernel(
        "k_gdp_conv_fix",
        ["const u8 * raw_in", "const u8 * coef", "const u8 * state_in",
         "u8 * dst", "u8 * state_out",
         "u32 nr", "u32 nt", "u32 n_tiles_t",
         "u64 raw_nb1", "u64 coef_nb1", "u64 st_nb1", "u64 d_nb1", "u64 so_nb1"],
        r"""
    const u32 ch = WG_X() * 128u + LID_X();
    const u32 tt = WG_Y();
    if (ch >= nr || tt >= n_tiles_t) return;
    const u32 t0 = tt * 128u;
    const u32 cnt = (nt - t0 < 128u) ? (nt - t0) : 128u;
    const f32x4 cw = *(const __attribute__((address_space(1))) f32x4 *)(coef + (u64)ch * coef_nb1);
    float hist[3];
    if (tt == 0u) {
        const float * sp = (const float *)(state_in + (u64)ch * st_nb1);
        hist[0] = sp[0]; hist[1] = sp[1]; hist[2] = sp[2];
    } else {
        const u8 * pr = raw_in + (u64)((tt - 1u) * 6u + 3u) * raw_nb1 + (u64)ch * 4ULL;
        hist[0] = *(const float *)(pr + 0ULL * raw_nb1);
        hist[1] = *(const float *)(pr + 1ULL * raw_nb1);
        hist[2] = *(const float *)(pr + 2ULL * raw_nb1);
    }
    const u8 * cr = raw_in + (u64)(tt * 6u) * raw_nb1 + (u64)ch * 4ULL;
    float cur0 = (cnt > 0u) ? *(const float *)(cr + 0ULL * raw_nb1) : 0.0f;
    float cur1 = (cnt > 1u) ? *(const float *)(cr + 1ULL * raw_nb1) : 0.0f;
    float cur2 = (cnt > 2u) ? *(const float *)(cr + 2ULL * raw_nb1) : 0.0f;
    float xbuf[6] = {hist[0], hist[1], hist[2], cur0, cur1, cur2};
    const u32 nfix = (cnt < 3u) ? cnt : 3u;
    for (u32 i = 0u; i < nfix; ++i) {
        float s_ = ((xbuf[i] * cw[0] + xbuf[i + 1u] * cw[1]) + xbuf[i + 2u] * cw[2]) + xbuf[i + 3u] * cw[3];
        s_ = s_ * fast_rcpf_(1.0f + fast_expf_(-s_));
        *(float *)(dst + (u64)(t0 + i) * d_nb1 + (u64)ch * 4ULL) = s_;
    }
    if (state_out && tt + 1u == n_tiles_t) {
        float * sop = (float *)(state_out + (u64)ch * so_nb1);
        const u8 * lr = raw_in + (u64)(tt * 6u + 3u) * raw_nb1 + (u64)ch * 4ULL;
        if (cnt >= 3u) {
            sop[0] = *(const float *)(lr + 0ULL * raw_nb1);
            sop[1] = *(const float *)(lr + 1ULL * raw_nb1);
            sop[2] = *(const float *)(lr + 2ULL * raw_nb1);
        } else {
            sop[0] = xbuf[cnt]; sop[1] = xbuf[cnt + 1u]; sop[2] = xbuf[cnt + 2u];
        }
    }
""",
        attrs="amdgpu_flat_work_group_size(128, 128)"))

    # f16/bf16 unified into k_wmma_128x256_dbA64_fp16; keep 4 hot AoSoA quant formats dedicated (R=16 Panel16)
    SOA_128x256_CFG = {
        "q8_0":  (6, 1088),
        "q4_0":  (6, 576),
        "q5_1":  (6, 768),
        "mxfp4": (6, 136),
        "q4_k":  (8, 2304),
        "q5_k":  (8, 2816),
        "q6_k":  (8, 3360),
    }
    DB256_PIPE_TYPES = (
        "q8_0", "q4_0", "q4_1", "q5_0", "q5_1", "mxfp4",
        "q3_k", "q4_k", "q5_k", "q6_k", "iq4_nl", "iq4_xs", "tq1_0",
        "q2_k", "q2_0", "q1_0", "iq3_xxs", "iq2_xxs", "iq2_xs", "iq2_s", "iq1_s",
        "ptq1_0", "iq1_m", "f8_e4m3", "nvfp4",
    )
    DB256_DIRECT_A_TYPES = ()
    for tname in DB256_PIPE_TYPES:
        direct_a = (tname in DB256_DIRECT_A_TYPES)
        soa_ok = (tname in SOA_128x256_CFG)
        nb1_v = "a_nb1_eff" if soa_ok else "a_nb1"
        if soa_ok:
            k_sh, tile_bytes = SOA_128x256_CFG[tname]
            if tname == "mxfp4":
                soa_setup = f"""    const bool is_soa = (uni_u32_((u32)(a_nb1 >> 63)) != 0u);
    const u64 a_nb1_eff = a_nb1 & ~(1ULL << 63);
    const u64 a_rt_stride = (u64)(k >> {k_sh}) * {tile_bytes}ULL;
    const u8 * a_rt_base0 = a_b + (u64)((m_tile * 128u + sr0) >> 2) * a_rt_stride;
    const u8 * a_rt_base1 = a_rt_base0 + 16ULL * a_rt_stride;"""
            else:
                soa_setup = f"""    const bool is_soa = (uni_u32_((u32)(a_nb1 >> 63)) != 0u);
    const u64 a_nb1_eff = a_nb1 & ~(1ULL << 63);
    const u64 a_rt_stride = (u64)(k >> {k_sh}) * {tile_bytes}ULL;
    const u8 * a_rt_base0 = a_b + (u64)(m_tile * 8u + uni_u32_(wid >> 1)) * a_rt_stride;
    const u8 * a_rt_base1 = a_rt_base0 + 4ULL * a_rt_stride;"""
        else:
            soa_setup = ""
        def commit_a(la_nm):
            return f"""            *(__attribute__((address_space(3))) u32x4 *)(({la_nm}) + s_off)           = ta0;
            *(__attribute__((address_space(3))) u32x4 *)(({la_nm}) + s_off +  64u*32u) = ta1;"""
        def commit_b(lb_nm):
            return f"""            *(__attribute__((address_space(3))) u32x4 *)(({lb_nm}) + s_off)           = tb0;
            *(__attribute__((address_space(3))) u32x4 *)(({lb_nm}) + s_off +  64u*32u) = tb1;
            *(__attribute__((address_space(3))) u32x4 *)(({lb_nm}) + s_off + 128u*32u) = tb2;
            *(__attribute__((address_space(3))) u32x4 *)(({lb_nm}) + s_off + 192u*32u) = tb3;"""
        def step_blk(la_rd, lb_rd, la_wr, lb_wr, kb_var, sm=0):
            if tname == "q8_0":
                if sm == 1:
                    a_raw = f"""                const u32 kb_u_ = ({kb_var});
                const u32 kt_ = kb_u_ >> 6, sub_ = (kb_u_ >> 5) & 1u, rl_ = sr0 & 15u;
                const u8 * tb0_a = a_rt_base0 + (u64)kt_ * 1088u;
                const u8 * tb1_a = a_rt_base1 + (u64)kt_ * 1088u;
                f16   dh0_a = *(const f16 *)(tb0_a + 1024u + rl_ * 4u + sub_ * 2u);
                u32x2 qv0_a = *(const u32x2 *)(tb0_a + rl_ * 64u + sub_ * 32u + g4 * 8u);
                f16   dh1_a = *(const f16 *)(tb1_a + 1024u + rl_ * 4u + sub_ * 2u);
                u32x2 qv1_a = *(const u32x2 *)(tb1_a + rl_ * 64u + sub_ * 32u + g4 * 8u);"""
                    a_deq = """                f16x2 d2_0 = {dh0_a, dh0_a}, d2_1 = {dh1_a, dh1_a};
                u32x2 p0_0 = w9b_pack_q8_(qv0_a[0], d2_0), p1_0 = w9b_pack_q8_(qv0_a[1], d2_0);
                u32x2 p0_1 = w9b_pack_q8_(qv1_a[0], d2_1), p1_1 = w9b_pack_q8_(qv1_a[1], d2_1);
                u32x4 ta0 = {p0_0[0], p0_0[1], p1_0[0], p1_0[1]};
                u32x4 ta1 = {p0_1[0], p0_1[1], p1_1[0], p1_1[1]};"""
                else:
                    a_raw = f"""                const u8 * bp0_a = a_b + (u64)(m_tile * 128u + sr0) * {nb1_v} + (u64)(({kb_var}) >> 5) * 34u;
                const u8 * bp1_a = bp0_a + 64u * {nb1_v};
                f16 dh0_a = *(const f16_u *)bp0_a;
                u32 q0_0 = *(const u32_u *)(bp0_a + 2u + g4 * 8u), q1_0 = *(const u32_u *)(bp0_a + 6u + g4 * 8u);
                f16 dh1_a = *(const f16_u *)bp1_a;
                u32 q0_1 = *(const u32_u *)(bp1_a + 2u + g4 * 8u), q1_1 = *(const u32_u *)(bp1_a + 6u + g4 * 8u);"""
                    a_deq = """                f16x2 d2_0 = {dh0_a, dh0_a}, d2_1 = {dh1_a, dh1_a};
                u32x2 p0_0 = w9b_pack_q8_(q0_0, d2_0), p1_0 = w9b_pack_q8_(q1_0, d2_0);
                u32x2 p0_1 = w9b_pack_q8_(q0_1, d2_1), p1_1 = w9b_pack_q8_(q1_1, d2_1);
                u32x4 ta0 = {p0_0[0], p0_0[1], p1_0[0], p1_0[1]};
                u32x4 ta1 = {p0_1[0], p0_1[1], p1_1[0], p1_1[1]};"""
                return f"""            {{
{a_raw}
{b_load_bk32_expr(0, kb_var, "tb0", True)}
{b_load_bk32_expr(1, kb_var, "tb1", True)}
{run_slice_bk32(la_rd, lb_rd, 0, False)}
{a_deq}
{commit_a(la_wr)}
                *(__attribute__((address_space(3))) u32x4 *)(({lb_wr}) + s_off)           = tb0;
                *(__attribute__((address_space(3))) u32x4 *)(({lb_wr}) + s_off +  64u*32u) = tb1;
            }}
            {{
{b_load_bk32_expr(2, kb_var, "tb2", True)}
{b_load_bk32_expr(3, kb_var, "tb3", True)}
{run_slice_bk32(la_rd, lb_rd, 16, False)}
                *(__attribute__((address_space(3))) u32x4 *)(({lb_wr}) + s_off + 128u*32u) = tb2;
                *(__attribute__((address_space(3))) u32x4 *)(({lb_wr}) + s_off + 192u*32u) = tb3;
            }}"""
            if direct_a:
                return f"""            {{
{a_load_bk32_expr(tname, 0, kb_var, "ta0", True, sm, nb1_v)}
{a_load_bk32_expr(tname, 1, kb_var, "ta1", True, sm, nb1_v)}
{commit_a(la_wr)}
            }}
            {{
{b_load_bk32_expr(0, kb_var, "tb0", True)}
{b_load_bk32_expr(1, kb_var, "tb1", True)}
{run_slice_bk32(la_rd, lb_rd, 0, tname == "bf16")}
                *(__attribute__((address_space(3))) u32x4 *)(({lb_wr}) + s_off)           = tb0;
                *(__attribute__((address_space(3))) u32x4 *)(({lb_wr}) + s_off +  64u*32u) = tb1;
            }}
            {{
{b_load_bk32_expr(2, kb_var, "tb2", True)}
{b_load_bk32_expr(3, kb_var, "tb3", True)}
{run_slice_bk32(la_rd, lb_rd, 16, tname == "bf16")}
                *(__attribute__((address_space(3))) u32x4 *)(({lb_wr}) + s_off + 128u*32u) = tb2;
                *(__attribute__((address_space(3))) u32x4 *)(({lb_wr}) + s_off + 192u*32u) = tb3;
            }}"""
            else:
                return f"""            {{
{a_load_bk32_expr(tname, 0, kb_var, "ta0", True, sm, nb1_v)}
{a_load_bk32_expr(tname, 1, kb_var, "ta1", True, sm, nb1_v)}
{b_load_bk32_expr(0, kb_var, "tb0", True)}
{b_load_bk32_expr(1, kb_var, "tb1", True)}
{run_slice_bk32(la_rd, lb_rd, 0, tname == "bf16")}
{commit_a(la_wr)}
                *(__attribute__((address_space(3))) u32x4 *)(({lb_wr}) + s_off)           = tb0;
                *(__attribute__((address_space(3))) u32x4 *)(({lb_wr}) + s_off +  64u*32u) = tb1;
            }}
            {{
{b_load_bk32_expr(2, kb_var, "tb2", True)}
{b_load_bk32_expr(3, kb_var, "tb3", True)}
{run_slice_bk32(la_rd, lb_rd, 16, tname == "bf16")}
                *(__attribute__((address_space(3))) u32x4 *)(({lb_wr}) + s_off + 128u*32u) = tb2;
                *(__attribute__((address_space(3))) u32x4 *)(({lb_wr}) + s_off + 192u*32u) = tb3;
            }}"""
        def fast_loop_256(sm=0):
            return f"""        const u32 k_off = 0u;
        {{
            const u32 kb0 = k_off << 5;
{a_load_bk32_expr(tname, 0, "kb0", "ta0", True, sm, nb1_v)}
{a_load_bk32_expr(tname, 1, "kb0", "ta1", True, sm, nb1_v)}
{commit_a("la0")}
{b_load_bk32_expr(0, "kb0", "tb0", True)}
{b_load_bk32_expr(1, "kb0", "tb1", True)}
{b_load_bk32_expr(2, "kb0", "tb2", True)}
{b_load_bk32_expr(3, "kb0", "tb3", True)}
{commit_b("lb0")}
        }}
        BARRIER();
        u32 kc = k_off;
        for (u32 ki = 0u; ki + 2u < nk; ki += 2u) {{
            {{
                const u32 kb1 = (kc + 1u) << 5;
{step_blk("la0", "lb0", "la1", "lb1", "kb1", sm)}
                BARRIER();
            }}
            {{
                kc += 2u; if (kc >= nk) kc -= nk;
                const u32 kb2 = kc << 5;
{step_blk("la1", "lb1", "la0", "lb0", "kb2", sm)}
                BARRIER();
            }}
        }}
        {{
            const u32 kbl = (kc + 1u) << 5;
{step_blk("la0", "lb0", "la1", "lb1", "kbl", sm)}
            BARRIER();
{run_slice_bk32("la1", "lb1", 0, tname == "bf16")}
{run_slice_bk32("la1", "lb1", 16, tname == "bf16")}
        }}"""
        fast_body_256 = (
            f"""        if (is_soa) {{
{fast_loop_256(1)}
        }} else {{
{fast_loop_256(0)}
        }}"""
            if soa_ok else fast_loop_256(0)
        )
        tail_sm = 2 if soa_ok else 0

        body_256 = f"""
    __attribute__((address_space(3), aligned(16))) static f16 la0[128 * 32];
    __attribute__((address_space(3), aligned(16))) static f16 la1[128 * 32];
    __attribute__((address_space(3), aligned(16))) static f16 lb0[256 * 32];
    __attribute__((address_space(3), aligned(16))) static f16 lb1[256 * 32];
    const u32 tid = LID_X();
    const u32 wid = uni_u32_(tid >> 5);
    const u32 lane = tid & 31u;
    const u32 sr0 = tid >> 2;
    const u32 g4 = tid & 3u;
    const u32 wg = WG_X();
    const u32 m_tiles = (n + 127u) / 128u;
    const u32 grp_sz = (n_tiles <= 2u) ? 20u : 16u;
    const u32 grp_wgs = grp_sz * n_tiles;
    const u32 grp_id = wg / grp_wgs;
    const u32 first_m = grp_id * grp_sz;
    const u32 grp_m = (m_tiles - first_m < grp_sz) ? (m_tiles - first_m) : grp_sz;
    const u32 in_grp = wg - grp_id * grp_wgs;
    const u32 m_tile = first_m + (in_grp % grp_m);
    const u32 nt_raw = in_grp / grp_m;
    const u32 n_tile = (grp_id & 1u) ? (n_tiles - 1u - nt_raw) : nt_raw;
    const u32 bz = WG_Z();
    const u32 b2 = bz % batch2;
    const u32 b3 = bz / batch2;
    const u32 a2 = b2 / r2;
    const u32 a3 = b3 / r3;
    const u8 * a_b = a + (u64) a2 * a_nb2 + (u64) a3 * a_nb3;
    const u8 * b_b = b + (u64) b2 * b_nb2 + (u64) b3 * b_nb3;
    u8 * c_b = c + (u64) b2 * c_nb2 + (u64) b3 * c_nb3;
{soa_setup}
    const u32 wm = wid & 1u;
    const u32 wn = wid >> 1;
    const u32 lane_rc = lane & 15u;
    const u32 lane_half = lane >> 4;
    const u32 sw_r = (lane_rc >> 1) & 3u;
    const u32 a_r_off = (wm * 64u + lane_rc) * 32u;
    const u32 b_r_off = (wn * 64u + lane_rc) * 32u;
    const u32 s_off = sr0 * 32u + (g4 ^ ((sr0 >> 1) & 3u)) * 8u;
    const bool m_full = (m_tile * 128u + 128u <= n);
    const bool n_full = (n_tile * 256u + 256u <= m);
{acc_init_128x256}
    const u32 nk = (k + 31u) >> 5;
    if (m_full && n_full && (k & 31u) == 0u && nk >= 4u && (nk & 1u) == 0u) {{
{fast_body_256}
    }} else if (nk > 0u) {{
        for (u32 ki = 0u; ki < nk; ++ki) {{
            const u32 kb = ki << 5;
            {{
{a_load_bk32_expr(tname, 0, "kb", "ta0", False, tail_sm, nb1_v)}
{a_load_bk32_expr(tname, 1, "kb", "ta1", False, tail_sm, nb1_v)}
{commit_a("la0")}
            }}
            {{
{b_load_bk32_expr(0, "kb", "tb0", False)}
{b_load_bk32_expr(1, "kb", "tb1", False)}
{b_load_bk32_expr(2, "kb", "tb2", False)}
{b_load_bk32_expr(3, "kb", "tb3", False)}
{commit_b("lb0")}
            }}
            BARRIER();
{run_slice_bk32("la0", "lb0", 0, tname == "bf16")}
{run_slice_bk32("la0", "lb0", 16, tname == "bf16")}
            BARRIER();
        }}
    }}
{chr(10).join(stores_128x256)}
"""
        out.append(emit_kernel(f"k_wmma_128x256_{tname}", params_256, body_256).replace(
            "__attribute__((amdgpu_kernel))",
            "__attribute__((amdgpu_kernel, amdgpu_flat_work_group_size(256, 256)))"))
        if tname in ("iq4_xs", "q4_k", "q5_k", "q6_k",
                     "q4_0", "q4_1", "q5_0", "q5_1", "q3_k",
                     "q1_0", "q2_0", "tq1_0", "ptq1_0", "iq4_nl"):
            _q_epi = "\n".join(stores_128x256)
            body_256_conv = body_256.replace(_q_epi, _conv_epi_128x256("la0", unroll_e=(tname in ("iq4_xs", "q6_k"))))
            out.append(emit_kernel(f"k_wmma_128x256_{tname}_conv", params_256 + conv_tail_params, body_256_conv).replace(
                "__attribute__((amdgpu_kernel))",
                "__attribute__((amdgpu_kernel, amdgpu_flat_work_group_size(256, 256)))"))


    # --- Wave 25: Q8_0 m=9..16 single-weight-read kernel (exact ABI match to k_sp_mm_r8_q8_0_m8_slc) ---
    # lds_b[2][8][128] f32x4 = 32 KiB (2 WGs/CU on gfx1151, exact FP32, 0 pack_b step).
    # Ping-pongs m_lo (0..7) in buf 0 and m_hi (8..15) in buf 1 while prefetching next Q8_0
    # weight step (aux=4 dlc) across both halves.
    q8m16_helpers = r"""
static inline __amdgpu_buffer_rsrc_t q8m16_buf_rsrc_(const void * p, u32 nbytes) {
    return __builtin_amdgcn_make_buffer_rsrc((void *)p, (short)0, (int)nbytes, 0x31004000);
}
static inline u32x4 q8m16_ld_dlc_b128_(__amdgpu_buffer_rsrc_t r, u32 off) {
    return (u32x4)__builtin_amdgcn_raw_buffer_load_b128(r, (int)off, 0, 4);
}
static inline u16 q8m16_ld_dlc_b16_(__amdgpu_buffer_rsrc_t r, u32 off) {
    return (u16)__builtin_amdgcn_raw_buffer_load_b16(r, (int)off, 0, 4);
}
static inline u32 q8m16_dpp_even_u32_(u32 v) {
    return (u32)__builtin_amdgcn_mov_dpp((int)v, 0xa0, 0xf, 0xf, 1);
}
static inline __attribute__((always_inline)) void q8m16_u8x4_f32_(u32 u, float df, float n128,
                                                                   float * f0, float * f1, float * f2, float * f3) {
    float c0, c1, c2, c3;
    __asm__("v_cvt_f32_ubyte0 %0, %1" : "=v"(c0) : "v"(u));
    __asm__("v_cvt_f32_ubyte1 %0, %1" : "=v"(c1) : "v"(u));
    __asm__("v_cvt_f32_ubyte2 %0, %1" : "=v"(c2) : "v"(u));
    __asm__("v_cvt_f32_ubyte3 %0, %1" : "=v"(c3) : "v"(u));
    *f0 = c0 * df + n128;
    *f1 = c1 * df + n128;
    *f2 = c2 * df + n128;
    *f3 = c3 * df + n128;
}
"""
    q8m16_params = [
        "const u8 * a", "const u8 * b", "u8 * c", "const float * add_p",
        "u32 n", "u32 m", "u32 k", "u32 batch2", "u32 r2", "u32 r3",
        "u64 a_nb1", "u64 a_nb2", "u64 a_nb3",
        "u64 b_nb1", "u64 b_nb2", "u64 b_nb3",
        "u64 c_nb0", "u64 c_nb1", "u64 c_nb2", "u64 c_nb3",
        "u32 add_stride_m",
    ]
    def _q8m16_put(cond, buf, slot, src):
        return (f"{cond} {{ lds_b[{buf}][{slot}][w_sw + 0u  + b_sw] = {src[0]}; "
                f"lds_b[{buf}][{slot}][w_sw + 8u  + b_sw] = {src[1]}; "
                f"lds_b[{buf}][{slot}][w_sw + 16u + b_sw] = {src[2]}; "
                f"lds_b[{buf}][{slot}][w_sw + 24u + b_sw] = {src[3]}; }}")
    def _q8m16_fma(buf_e, t_base):
        lines = []
        for ti in range(8):
            t = t_base + ti
            g = f"if (m_rem > {t}u) " if t else ""
            lines.append(
                f"                    {g}{{ const f32x4 bt_ = lds_b[{buf_e}][{ti}u][w_ * 32u + (lane ^ (w_ * 2u))]; "
                f"acc0_{t} += f00_*bt_[0] + f01_*bt_[1] + f02_*bt_[2] + f03_*bt_[3]; "
                f"acc1_{t} += f10_*bt_[0] + f11_*bt_[1] + f12_*bt_[2] + f13_*bt_[3]; }}")
        return "\n".join(lines)
    q8m16_b_lo0 = [f"my_bv0_lo[{i * 32}u + lane]" for i in range(4)]
    q8m16_b_lo1 = [f"my_bv1_lo[{i * 32}u + lane]" for i in range(4)]
    q8m16_b_hi_s = [f"my_bv0_hi[sb + {i * 32}u + lane]" for i in range(4)]
    q8m16_b_hi1_s = [f"my_bv1_hi[sb + {i * 32}u + lane]" for i in range(4)]
    q8m16_b_lo0_n = [f"my_bv0_lo[sbn + {i * 32}u + lane]" for i in range(4)]
    q8m16_b_lo1_n = [f"my_bv1_lo[sbn + {i * 32}u + lane]" for i in range(4)]
    q8m16_stores = "\n".join(
        f"""            if ({t}u < m_rem) {{
                *(float *)(cr_ + c_nb1 * {t}u) = add_b ? (s0_{t} + add_b[(u64)add_stride_m * {t}u]) : s0_{t};
                if (row1_ok) *(float *)(cr_ + c_nb0 + c_nb1 * {t}u) = add_b ? (s1_{t} + add_b[1u + (u64)add_stride_m * {t}u]) : s1_{t};
            }}""" for t in range(16))
    q8m16_body = f"""    __attribute__((address_space(3), aligned(16))) static f32x4 lds_b[2][8][128];
    const u32 lane = LID_X() & 31u;
    const u32 wid  = uni_u32_(LID_X() >> 5);
    const u32 row  = uni_u32_(WG_X() * 8u + wid * 2u);
    const bool row_ok = (row < n), row1_ok = (row + 1u < n);
    const u32 bz = uni_u32_(WG_Z());
    u32 ib2 = 0u, ib3 = 0u, ia2 = 0u, ia3 = 0u;
    if (bz != 0u) {{
        ib2 = uni_u32_(bz % batch2);
        ib3 = uni_u32_(bz / batch2);
        ia2 = uni_u32_(ib2 / r2);
        ia3 = uni_u32_(ib3 / r3);
    }}
    const u8 * b_b = b + (u64)ib2 * b_nb2 + (u64)ib3 * b_nb3;
    u8 * c_b       = c + (u64)ib2 * c_nb2 + (u64)ib3 * c_nb3;
    const u32 nblocks = k >> 5;
    const u32 nsteps  = nblocks >> 4;
    const u32 m_u = uni_u32_(m);
    const u32 m_off = uni_u32_(WG_Y() * 16u);
    if (m_off >= m_u || nsteps == 0u) return;
    const u32 m_rem = uni_u32_(m_u - m_off);
    const bool has_hi = (m_rem > 8u);
    const u8 * arow = a + (u64)ia2 * a_nb2 + (u64)ia3 * a_nb3 + (u64)(row_ok ? row : 0u) * a_nb1;
    const u32 ro1 = uni_u32_(row1_ok ? (u32)a_nb1 : 0u);
    __amdgpu_buffer_rsrc_t r_a = q8m16_buf_rsrc_(arow, row_ok ? (nblocks * 34u + ro1) : 0u);
    const u32 bi_l = lane >> 1;
    const u32 g2   = lane & 1u;
    const u32 q_add = 2u + g2 * 16u;
    const u32 w_sw = (lane & 3u) * 32u;
    const u32 b_sw = (lane >> 2) ^ ((lane & 3u) * 2u);
    const u8 * b_m = b_b + (u64)m_off * b_nb1;
    const bool t0_lo_ok = wid < m_rem, t1_lo_ok = wid + 4u < m_rem;
    const bool t0_hi_ok = wid + 8u < m_rem, t1_hi_ok = wid + 12u < m_rem;
    const f32x4 * my_bv0_lo = (const f32x4 *)(b_m + (u64)uni_u32_(t0_lo_ok ? wid : 0u) * b_nb1);
    const f32x4 * my_bv1_lo = (const f32x4 *)(b_m + (u64)uni_u32_(t1_lo_ok ? (wid + 4u) : 0u) * b_nb1);
    const f32x4 * my_bv0_hi = (const f32x4 *)(b_m + (u64)uni_u32_(t0_hi_ok ? (wid + 8u) : 0u) * b_nb1);
    const f32x4 * my_bv1_hi = (const f32x4 *)(b_m + (u64)uni_u32_(t1_hi_ok ? (wid + 12u) : 0u) * b_nb1);
    {" ".join(f"float acc{r}_{t} = 0.0f;" for r in range(2) for t in range(16))}
    u32x4 q0_c = {{0,0,0,0}}, q1_c = {{0,0,0,0}};
    u32 d0_c = 0u, d1_c = 0u;
    if (row_ok) {{
        const u32 off_c = bi_l * 34u;
        q0_c = q8m16_ld_dlc_b128_(r_a, off_c + q_add);
        q1_c = q8m16_ld_dlc_b128_(r_a, off_c + q_add + ro1);
        if (g2 == 0u) {{ d0_c = (u32)q8m16_ld_dlc_b16_(r_a, off_c); d1_c = (u32)q8m16_ld_dlc_b16_(r_a, off_c + ro1); }}
    }}
    {_q8m16_put("if (t0_lo_ok)", "0u", "wid", q8m16_b_lo0)}
    {_q8m16_put("if (t1_lo_ok)", "0u", "wid + 4u", q8m16_b_lo1)}
    BARRIER();
    if (__builtin_expect(has_hi, 1)) {{
        #pragma clang loop unroll(disable)
        for (u32 s = 0u; s < nsteps; ++s) {{
            const u32 sb = s * 128u;
            const u32 sbn = (s + 1u) * 128u;
            const bool has_n = (s + 1u < nsteps);
            u32x4 q0_n = {{0,0,0,0}}, q1_n = {{0,0,0,0}};
            u32 d0_n = 0u, d1_n = 0u;
            f32x4 n0 = {{0,0,0,0}}, n1 = {{0,0,0,0}}, n2 = {{0,0,0,0}}, n3 = {{0,0,0,0}};
            f32x4 n4 = {{0,0,0,0}}, n5 = {{0,0,0,0}}, n6 = {{0,0,0,0}}, n7 = {{0,0,0,0}};
            if (has_n && row_ok) {{
                const u32 off_n = ((s + 1u) * 16u + bi_l) * 34u;
                q0_n = q8m16_ld_dlc_b128_(r_a, off_n + q_add);
                q1_n = q8m16_ld_dlc_b128_(r_a, off_n + q_add + ro1);
                if (g2 == 0u) {{ d0_n = (u32)q8m16_ld_dlc_b16_(r_a, off_n); d1_n = (u32)q8m16_ld_dlc_b16_(r_a, off_n + ro1); }}
            }}
            if (t0_hi_ok) {{ {" ".join(f"n{i} = {q8m16_b_hi_s[i]};" for i in range(4))} }}
            if (t1_hi_ok) {{ {" ".join(f"n{i + 4} = {q8m16_b_hi1_s[i]};" for i in range(4))} }}
            __builtin_amdgcn_sched_barrier(0);
            float df0_ = 0.0f, df1_ = 0.0f, n0_ = 0.0f, n1_ = 0.0f;
            if (row_ok) {{
                df0_ = fp16_to_f32((u16)q8m16_dpp_even_u32_(d0_c));
                df1_ = fp16_to_f32((u16)q8m16_dpp_even_u32_(d1_c));
                n0_ = -128.0f * df0_; n1_ = -128.0f * df1_;
                _Pragma("unroll")
                for (u32 w_ = 0u; w_ < 4u; ++w_) {{
                    float f00_, f01_, f02_, f03_, f10_, f11_, f12_, f13_;
                    q8m16_u8x4_f32_(q0_c[w_] ^ 0x80808080u, df0_, n0_, &f00_, &f01_, &f02_, &f03_);
                    q8m16_u8x4_f32_(q1_c[w_] ^ 0x80808080u, df1_, n1_, &f10_, &f11_, &f12_, &f13_);
{_q8m16_fma("0u", 0)}
                    __builtin_amdgcn_sched_barrier(0);
                }}
            }}
            {_q8m16_put("if (t0_hi_ok)", "1u", "wid", ["n0", "n1", "n2", "n3"])}
            {_q8m16_put("if (t1_hi_ok)", "1u", "wid + 4u", ["n4", "n5", "n6", "n7"])}
            BARRIER();
            if (has_n) {{
                if (t0_lo_ok) {{ {" ".join(f"n{i} = {q8m16_b_lo0_n[i]};" for i in range(4))} }}
                if (t1_lo_ok) {{ {" ".join(f"n{i + 4} = {q8m16_b_lo1_n[i]};" for i in range(4))} }}
            }}
            __builtin_amdgcn_sched_barrier(0);
            if (row_ok) {{
                _Pragma("unroll")
                for (u32 w_ = 0u; w_ < 4u; ++w_) {{
                    float f00_, f01_, f02_, f03_, f10_, f11_, f12_, f13_;
                    q8m16_u8x4_f32_(q0_c[w_] ^ 0x80808080u, df0_, n0_, &f00_, &f01_, &f02_, &f03_);
                    q8m16_u8x4_f32_(q1_c[w_] ^ 0x80808080u, df1_, n1_, &f10_, &f11_, &f12_, &f13_);
{_q8m16_fma("1u", 8)}
                    __builtin_amdgcn_sched_barrier(0);
                }}
            }}
            if (has_n) {{
                {_q8m16_put("if (t0_lo_ok)", "0u", "wid", ["n0", "n1", "n2", "n3"])}
                {_q8m16_put("if (t1_lo_ok)", "0u", "wid + 4u", ["n4", "n5", "n6", "n7"])}
                BARRIER();
                q0_c = q0_n; q1_c = q1_n; d0_c = d0_n; d1_c = d1_n;
            }}
        }}
    }} else {{
        #pragma clang loop unroll(disable)
        for (u32 s = 0u; s < nsteps; ++s) {{
            const u32 cur = s & 1u, nxt = cur ^ 1u;
            const u32 sbn = (s + 1u) * 128u;
            const bool has_n = (s + 1u < nsteps);
            u32x4 q0_n = {{0,0,0,0}}, q1_n = {{0,0,0,0}};
            u32 d0_n = 0u, d1_n = 0u;
            f32x4 n0 = {{0,0,0,0}}, n1 = {{0,0,0,0}}, n2 = {{0,0,0,0}}, n3 = {{0,0,0,0}};
            f32x4 n4 = {{0,0,0,0}}, n5 = {{0,0,0,0}}, n6 = {{0,0,0,0}}, n7 = {{0,0,0,0}};
            if (has_n) {{
                if (row_ok) {{
                    const u32 off_n = ((s + 1u) * 16u + bi_l) * 34u;
                    q0_n = q8m16_ld_dlc_b128_(r_a, off_n + q_add);
                    q1_n = q8m16_ld_dlc_b128_(r_a, off_n + q_add + ro1);
                    if (g2 == 0u) {{ d0_n = (u32)q8m16_ld_dlc_b16_(r_a, off_n); d1_n = (u32)q8m16_ld_dlc_b16_(r_a, off_n + ro1); }}
                }}
                if (t0_lo_ok) {{ {" ".join(f"n{i} = {q8m16_b_lo0_n[i]};" for i in range(4))} }}
                if (t1_lo_ok) {{ {" ".join(f"n{i + 4} = {q8m16_b_lo1_n[i]};" for i in range(4))} }}
            }}
            __builtin_amdgcn_sched_barrier(0);
            if (row_ok) {{
                const float df0_ = fp16_to_f32((u16)q8m16_dpp_even_u32_(d0_c));
                const float df1_ = fp16_to_f32((u16)q8m16_dpp_even_u32_(d1_c));
                const float n0_ = -128.0f * df0_, n1_ = -128.0f * df1_;
                _Pragma("unroll")
                for (u32 w_ = 0u; w_ < 4u; ++w_) {{
                    float f00_, f01_, f02_, f03_, f10_, f11_, f12_, f13_;
                    q8m16_u8x4_f32_(q0_c[w_] ^ 0x80808080u, df0_, n0_, &f00_, &f01_, &f02_, &f03_);
                    q8m16_u8x4_f32_(q1_c[w_] ^ 0x80808080u, df1_, n1_, &f10_, &f11_, &f12_, &f13_);
{_q8m16_fma("cur", 0)}
                    __builtin_amdgcn_sched_barrier(0);
                }}
            }}
            if (has_n) {{
                {_q8m16_put("if (t0_lo_ok)", "nxt", "wid", ["n0", "n1", "n2", "n3"])}
                {_q8m16_put("if (t1_lo_ok)", "nxt", "wid + 4u", ["n4", "n5", "n6", "n7"])}
                BARRIER();
                q0_c = q0_n; q1_c = q1_n; d0_c = d0_n; d1_c = d1_n;
            }}
        }}
    }}
    if (row_ok) {{
        {" ".join(f"float s{r}_{t} = 0.0f;" for r in range(2) for t in range(16))}
        warp_sum4_dpp_(&s0_0, &s0_1, &s0_2, &s0_3, acc0_0, acc0_1, acc0_2, acc0_3);
        warp_sum4_dpp_(&s1_0, &s1_1, &s1_2, &s1_3, acc1_0, acc1_1, acc1_2, acc1_3);
        if (m_rem > 4u) {{
            warp_sum4_dpp_(&s0_4, &s0_5, &s0_6, &s0_7, acc0_4, acc0_5, acc0_6, acc0_7);
            warp_sum4_dpp_(&s1_4, &s1_5, &s1_6, &s1_7, acc1_4, acc1_5, acc1_6, acc1_7);
        }}
        if (m_rem > 8u) {{
            warp_sum4_dpp_(&s0_8, &s0_9, &s0_10, &s0_11, acc0_8, acc0_9, acc0_10, acc0_11);
            warp_sum4_dpp_(&s1_8, &s1_9, &s1_10, &s1_11, acc1_8, acc1_9, acc1_10, acc1_11);
        }}
        if (m_rem > 12u) {{
            warp_sum4_dpp_(&s0_12, &s0_13, &s0_14, &s0_15, acc0_12, acc0_13, acc0_14, acc0_15);
            warp_sum4_dpp_(&s1_12, &s1_13, &s1_14, &s1_15, acc1_12, acc1_13, acc1_14, acc1_15);
        }}
        if (lane == 0u) {{
            u8 * cr_ = c_b + (u64)row * c_nb0 + (u64)m_off * c_nb1;
            const float * add_b = add_p ? (add_p + (u64)row + (u64)m_off * (u64)add_stride_m) : (const float *)0;
{q8m16_stores}
        }}
    }}
"""
    out.append(q8m16_helpers)
    out.append(emit_kernel("k_sp_mm_r8_q8_0_m16_slc", q8m16_params, q8m16_body,
                           attrs="amdgpu_flat_work_group_size(128, 128), amdgpu_waves_per_eu(1, 16)"))

    # Wave 26: Small-K, small-N F16 x F32 MUL_MAT (exact ABI match to k_mm_smallk_f32: 31u/224u).
    # Converts F16 weights to FP32 with exact FP32 accumulation (eliminates k_mm_generic fallback).
    body_mm_smallk_f16 = r"""    const u32 mi = WG_X() * 256u + LID_X();
    if (mi >= m) return;
    const u32 bz  = uni_u32_(WG_Y());
    const u32 i3  = uni_u32_(bz / batch2);
    const u32 i2  = uni_u32_(bz - i3 * batch2);
    const u32 ia2 = uni_u32_(i2 / r2);
    const u32 ia3 = uni_u32_(i3 / r3);
    const __attribute__((address_space(1))) u8 * ap = (const __attribute__((address_space(1))) u8 *)(a + (u64)ia2 * a_nb2 + (u64)ia3 * a_nb3);
    const __attribute__((address_space(1))) float * bp = (const __attribute__((address_space(1))) float *)(b + (u64)i2 * b_nb2 + (u64)i3 * b_nb3 + (u64)mi * b_nb1);
    __attribute__((address_space(1))) float * dp       = (__attribute__((address_space(1))) float *)(dst + (u64)i2 * d_nb2 + (u64)i3 * d_nb3 + (u64)mi * d_nb1);
    const u32 ku = uni_u32_(k);
    const u32 nu = uni_u32_(n);
    const bool has_add  = (add_p != (const u8 *)0);
    const bool has_dst2 = (dst2  != (u8 *)0);
    const bool use_nt   = ((u64)m * (u64)nu * 4ULL) >= (24ULL << 20);
    if (!has_add && !has_dst2) {
        if (ku == 3u) {
            const float b0 = bp[0], b1 = bp[1], b2 = bp[2];
            if (nu == 1u) {
                const __attribute__((address_space(1))) u16 * a0 = (const __attribute__((address_space(1))) u16 *)ap;
                const float y0 = (fp16_to_f32(a0[0]) * b0 + fp16_to_f32(a0[1]) * b1) + fp16_to_f32(a0[2]) * b2;
                if (use_nt) __builtin_nontemporal_store(y0, dp); else dp[0] = y0;
            } else if (nu == 3u) {
                const __attribute__((address_space(1))) u16 * a0 = (const __attribute__((address_space(1))) u16 *)ap;
                const __attribute__((address_space(1))) u16 * a1 = (const __attribute__((address_space(1))) u16 *)(ap + a_nb1);
                const __attribute__((address_space(1))) u16 * a2r = (const __attribute__((address_space(1))) u16 *)(ap + 2u * a_nb1);
                const float y0 = (fp16_to_f32(a0[0]) * b0 + fp16_to_f32(a0[1]) * b1) + fp16_to_f32(a0[2]) * b2;
                const float y1 = (fp16_to_f32(a1[0]) * b0 + fp16_to_f32(a1[1]) * b1) + fp16_to_f32(a1[2]) * b2;
                const float y2 = (fp16_to_f32(a2r[0]) * b0 + fp16_to_f32(a2r[1]) * b1) + fp16_to_f32(a2r[2]) * b2;
                if (use_nt) {
                    __builtin_nontemporal_store(y0, dp + 0);
                    __builtin_nontemporal_store(y1, dp + 1);
                    __builtin_nontemporal_store(y2, dp + 2);
                } else {
                    dp[0] = y0; dp[1] = y1; dp[2] = y2;
                }
            } else {
                for (u32 ni = 0u; ni < nu; ++ni) {
                    const __attribute__((address_space(1))) u16 * ar = (const __attribute__((address_space(1))) u16 *)(ap + (u64)ni * a_nb1);
                    dp[ni] = (fp16_to_f32(ar[0]) * b0 + fp16_to_f32(ar[1]) * b1) + fp16_to_f32(ar[2]) * b2;
                }
            }
        } else {
            for (u32 ni = 0u; ni < nu; ++ni) {
                const __attribute__((address_space(1))) u16 * ar = (const __attribute__((address_space(1))) u16 *)(ap + (u64)ni * a_nb1);
                float acc = 0.0f;
                for (u32 ki = 0u; ki < ku; ++ki) acc += fp16_to_f32(ar[ki]) * bp[ki];
                dp[ni] = acc;
            }
        }
        return;
    }
    const __attribute__((address_space(1))) float * rp = has_add ? (const __attribute__((address_space(1))) float *)(add_p + (u64)i2 * add_nb2 + (u64)i3 * add_nb3 + (u64)mi * add_nb1) : (const __attribute__((address_space(1))) float *)0;
    if (ku == 3u) {
        const float b0 = bp[0], b1 = bp[1], b2 = bp[2];
        for (u32 ni = 0u; ni < nu; ++ni) {
            const __attribute__((address_space(1))) u16 * ar = (const __attribute__((address_space(1))) u16 *)(ap + (u64)ni * a_nb1);
            float acc = (fp16_to_f32(ar[0]) * b0 + fp16_to_f32(ar[1]) * b1) + fp16_to_f32(ar[2]) * b2;
            const float yv = has_add ? (acc + rp[ni]) : acc;
            if (use_nt) __builtin_nontemporal_store(yv, dp + ni); else dp[ni] = yv;
        }
        if (has_dst2) {
            const __attribute__((address_space(1))) u8 * ap2 = (const __attribute__((address_space(1))) u8 *)(a2 + (u64)ia2 * a2_nb2 + (u64)ia3 * a2_nb3);
            __attribute__((address_space(1))) float * dp2    = (__attribute__((address_space(1))) float *)(dst2 + (u64)i2 * d2_nb2 + (u64)i3 * d2_nb3 + (u64)mi * d2_nb1);
            const u32 n2u  = uni_u32_(n2);
            for (u32 ni = 0u; ni < n2u; ++ni) {
                const __attribute__((address_space(1))) u16 * ar = (const __attribute__((address_space(1))) u16 *)(ap2 + (u64)ni * a2_nb1);
                const float yv = (fp16_to_f32(ar[0]) * b0 + fp16_to_f32(ar[1]) * b1) + fp16_to_f32(ar[2]) * b2;
                if (use_nt) __builtin_nontemporal_store(yv, dp2 + ni); else dp2[ni] = yv;
            }
        }
    } else {
        for (u32 ni = 0u; ni < nu; ++ni) {
            const __attribute__((address_space(1))) u16 * ar = (const __attribute__((address_space(1))) u16 *)(ap + (u64)ni * a_nb1);
            float acc = 0.0f;
            for (u32 ki = 0u; ki < ku; ++ki) acc += fp16_to_f32(ar[ki]) * bp[ki];
            dp[ni] = has_add ? (acc + rp[ni]) : acc;
        }
        if (has_dst2) {
            const __attribute__((address_space(1))) u8 * ap2 = (const __attribute__((address_space(1))) u8 *)(a2 + (u64)ia2 * a2_nb2 + (u64)ia3 * a2_nb3);
            __attribute__((address_space(1))) float * dp2    = (__attribute__((address_space(1))) float *)(dst2 + (u64)i2 * d2_nb2 + (u64)i3 * d2_nb3 + (u64)mi * d2_nb1);
            const u32 n2u  = uni_u32_(n2);
            for (u32 ni = 0u; ni < n2u; ++ni) {
                const __attribute__((address_space(1))) u16 * ar = (const __attribute__((address_space(1))) u16 *)(ap2 + (u64)ni * a2_nb1);
                float acc = 0.0f;
                for (u32 ki = 0u; ki < ku; ++ki) acc += fp16_to_f32(ar[ki]) * bp[ki];
                dp2[ni] = acc;
            }
        }
    }"""
    out.append(emit_kernel(
        "k_mm_smallk_f16",
        ["const u8 * a", "const u8 * b", "u8 * dst",
         "u32 n", "u32 m", "u32 k", "u32 batch2", "u32 r2", "u32 r3",
         "u64 a_nb1", "u64 a_nb2", "u64 a_nb3",
         "u64 b_nb1", "u64 b_nb2", "u64 b_nb3",
         "u64 d_nb1", "u64 d_nb2", "u64 d_nb3",
         "const u8 * add_p", "u64 add_nb1", "u64 add_nb2", "u64 add_nb3",
         "const u8 * a2", "u8 * dst2", "u32 n2",
         "u64 a2_nb1", "u64 a2_nb2", "u64 a2_nb3",
         "u64 d2_nb1", "u64 d2_nb2", "u64 d2_nb3"],
        body_mm_smallk_f16,
        attrs="amdgpu_flat_work_group_size(256, 256), amdgpu_waves_per_eu(8, 16)"))

    # --- GPU-driven Expert-Grouped Strix Halo BK=64 WMMA MUL_MAT_ID ---
    return out

# === WAVE-8B KERNELS START ===
def emit_wave8b_kernels():
    out = []

    out.append(r"""
typedef const __attribute__((address_space(1))) u8 * w8b_cptr_t;
typedef __attribute__((address_space(1))) u8 * w8b_ptr_t;
typedef float f32x2 __attribute__((ext_vector_type(2)));

static inline i16x16 w8b_lds_load_i16x16_bk64_s_(const __attribute__((address_space(3))) f16 * base, u32 r, u32 ks) {
    const u32 sw = r & 7u;
    const u32 c0 = (ks >> 3) ^ sw;
    const u32 c1 = ((ks >> 3) + 1u) ^ sw;
    u32x4 lo = *(const __attribute__((address_space(3))) u32x4 *)(base + r * 64u + c0 * 8u);
    u32x4 hi = *(const __attribute__((address_space(3))) u32x4 *)(base + r * 64u + c1 * 8u);
    union { u32 u[8]; i16x16 i; } res;
    res.u[0] = lo[0]; res.u[1] = lo[1]; res.u[2] = lo[2]; res.u[3] = lo[3];
    res.u[4] = hi[0]; res.u[5] = hi[1]; res.u[6] = hi[2]; res.u[7] = hi[3];
    return res.i;
}
""")

    # 3. Prefill Fusion 22: 5-in-1 SIGMOID + SCALE + DSV4_HC_POST + per-stream RMS_NORM + MUL (nt >= 2, hc=4, n_embd<=2048)
    # =========================================================================
    # k_gdn_fast_s128 removed (0 refs in src/; superseded by k_gated_delta_net_wmma_c64 in ssm_gdn.py)

    # =========================================================================
    out.append(r"""
static inline i16x16 w8b_lds_load_i16x16_bk32_(const __attribute__((address_space(3))) f16 * base, u32 r, u32 ks) {
    const u32 sw = (r >> 2) & 3u;
    const u32 c0 = (ks >> 3) ^ sw;
    const u32 c1 = ((ks >> 3) + 1u) ^ sw;
    u32x4 lo = *(const __attribute__((address_space(3))) u32x4 *)(base + r * 32u + c0 * 8u);
    u32x4 hi = *(const __attribute__((address_space(3))) u32x4 *)(base + r * 32u + c1 * 8u);
    union { u32 u[8]; i16x16 f; } res;
    res.u[0] = lo[0]; res.u[1] = lo[1]; res.u[2] = lo[2]; res.u[3] = lo[3];
    res.u[4] = hi[0]; res.u[5] = hi[1]; res.u[6] = hi[2]; res.u[7] = hi[3];
    return res.f;
}
""")

    # TARGET 3A: SPLIT-K REDUCE + DOUBLE-BUFFERED 64x64 SPLIT-K WMMA (16 KB LDS -> 4 WGs/CU!)
    # =========================================================================
    out.append(emit_kernel("k_splitk_reduce_f32",
        ["w8b_cptr_t scratch", "w8b_ptr_t dst", "w8b_cptr_t sa",
         "u32 n", "u32 m", "u32 bz", "u32 split_k",
         "u64 c_nb0", "u64 c_nb1", "u64 c_nb2", "u64 c_nb3", "u32 batch2"], r"""
    const u64 idx = (u64)WG_X() * 256u + LID_X();
    const u64 plane = (u64)n * m * bz;
    if (idx >= plane) return;
    const __attribute__((address_space(1))) float * sp = (const __attribute__((address_space(1))) float *)scratch;
    float acc = 0.0f;
    #pragma clang loop unroll(disable)
    for (u32 sk = 0u; sk < split_k; ++sk) {
        acc += sp[(u64)sk * plane + idx];
    }
    if (sa) acc *= *(const __attribute__((address_space(1))) float *)sa;
    const u32 col = (u32)(idx % n);
    const u64 rem = idx / n;
    const u32 tok = (u32)(rem % m);
    const u32 b   = (u32)(rem / m);
    const u32 b2  = b % batch2;
    const u32 b3  = b / batch2;
    *(__attribute__((address_space(1))) float *)(dst + (u64)b3 * c_nb3 + (u64)b2 * c_nb2 + (u64)tok * c_nb1 + (u64)col * c_nb0) = acc;
""", attrs="amdgpu_flat_work_group_size(256, 256)"))

    def w8b_a_load_bk32_(tname, row_var, kb_var, g4_var, dst_var, inb_fast, use_slc=False):
        if tname in ("f16", "bf16"):
            if inb_fast:
                if use_slc:
                    return f"            u32x4 {dst_var} = w7_ld_slc_b128_(a_rsrc, (u32)((u64){row_var} * a_nb1 + (u64)(({kb_var}) + {g4_var} * 8u) * 2u));"
                return f"            u32x4 {dst_var} = *(const __attribute__((address_space(1))) u32x4 *)(a_b + (u64){row_var} * a_nb1 + (u64)(({kb_var}) + {g4_var} * 8u) * 2u);"
            return f"""            u32x4 {dst_var} = {{0,0,0,0}};
            {{
                const u32 k0_ = ({kb_var}) + {g4_var} * 8u;
                if ({row_var} < n && k0_ + 8u <= k) {{
                    {dst_var} = *(const __attribute__((address_space(1))) u32x4_u *)(a_b + (u64){row_var} * a_nb1 + (u64)k0_ * 2u);
                }} else if ({row_var} < n) {{
                    const __attribute__((address_space(1))) u16 * rp = (const __attribute__((address_space(1))) u16 *)(a_b + (u64){row_var} * a_nb1);
                    u16 t[8];
                    #pragma unroll
                    for (u32 j = 0u; j < 8u; ++j) t[j] = (k0_ + j < k) ? rp[k0_ + j] : (u16)0u;
                    {dst_var} = (u32x4){{(u32)t[0]|((u32)t[1]<<16),(u32)t[2]|((u32)t[3]<<16),(u32)t[4]|((u32)t[5]<<16),(u32)t[6]|((u32)t[7]<<16)}};
                }}
            }}"""
        if tname == "f32":
            if inb_fast:
                return f"""            u32x4 {dst_var};
            {{
                const __attribute__((address_space(1))) float * fp = (const __attribute__((address_space(1))) float *)(a_b + (u64){row_var} * a_nb1 + (u64)(({kb_var}) + {g4_var} * 8u) * 4u);
                f32x4 v0 = *(const __attribute__((address_space(1))) f32x4 *)fp;
                f32x4 v1 = *(const __attribute__((address_space(1))) f32x4 *)(fp + 4u);
                {dst_var} = (u32x4){{pack_f16x2_(v0[0],v0[1]),pack_f16x2_(v0[2],v0[3]),pack_f16x2_(v1[0],v1[1]),pack_f16x2_(v1[2],v1[3])}};
            }}"""
            return f"""            u32x4 {dst_var} = {{0,0,0,0}};
            {{
                const u32 k0_ = ({kb_var}) + {g4_var} * 8u;
                if ({row_var} < n && k0_ + 8u <= k) {{
                    const __attribute__((address_space(1))) float * fp = (const __attribute__((address_space(1))) float *)(a_b + (u64){row_var} * a_nb1 + (u64)k0_ * 4u);
                    f32x4 v0 = *(const __attribute__((address_space(1))) f32x4_u *)fp;
                    f32x4 v1 = *(const __attribute__((address_space(1))) f32x4_u *)(fp + 4u);
                    {dst_var} = (u32x4){{pack_f16x2_(v0[0],v0[1]),pack_f16x2_(v0[2],v0[3]),pack_f16x2_(v1[0],v1[1]),pack_f16x2_(v1[2],v1[3])}};
                }} else if ({row_var} < n) {{
                    const __attribute__((address_space(1))) float * fp = (const __attribute__((address_space(1))) float *)(a_b + (u64){row_var} * a_nb1);
                    float f[8];
                    #pragma unroll
                    for (u32 j = 0u; j < 8u; ++j) f[j] = (k0_ + j < k) ? fp[k0_ + j] : 0.0f;
                    {dst_var} = (u32x4){{pack_f16x2_(f[0],f[1]),pack_f16x2_(f[2],f[3]),pack_f16x2_(f[4],f[5]),pack_f16x2_(f[6],f[7])}};
                }}
            }}"""
        if tname == "q8_0":
            cond = "true" if inb_fast else f"({row_var} < n && ({kb_var}) < k)"
            if use_slc and inb_fast:
                return f"""            u32x4 {dst_var};
            {{
                const u32 bo = (u32)((u64){row_var} * a_nb1 + (u64)(({kb_var}) >> 5) * 34u);
                union {{ u16 u; f16 f; }} du; du.u = w7_ld_slc_b16_(a_rsrc, bo);
                f16x2 d2 = {{du.f, du.f}};
                const u32 q0 = w7_ld_slc_b32_(a_rsrc, bo + 2u + {g4_var} * 8u);
                const u32 q1 = w7_ld_slc_b32_(a_rsrc, bo + 6u + {g4_var} * 8u);
                u32x2 p0 = w9b_pack_q8_(q0, d2), p1 = w9b_pack_q8_(q1, d2);
                {dst_var} = (u32x4){{p0[0], p0[1], p1[0], p1[1]}};
            }}"""
            return f"""            u32x4 {dst_var} = {{0,0,0,0}};
            if ({cond}) {{
                w8b_cptr_t bp = a_b + (u64){row_var} * a_nb1 + (u64)(({kb_var}) >> 5) * 34u;
                f16 dh = *(const __attribute__((address_space(1))) f16_u *)bp;
                f16x2 d2 = {{dh, dh}};
                u32 q0 = *(const __attribute__((address_space(1))) u32_u *)(bp + 2u + {g4_var} * 8u);
                u32 q1 = *(const __attribute__((address_space(1))) u32_u *)(bp + 6u + {g4_var} * 8u);
                u32x2 p0 = w9b_pack_q8_(q0, d2), p1 = w9b_pack_q8_(q1, d2);
                {dst_var} = (u32x4){{p0[0], p0[1], p1[0], p1[1]}};
            }}"""
        if tname == "q4_0":
            cond = "true" if inb_fast else f"({row_var} < n && ({kb_var}) < k)"
            if use_slc and inb_fast:
                return f"""            u32x4 {dst_var};
            {{
                const u32 bo = (u32)((u64){row_var} * a_nb1 + (u64)(({kb_var}) >> 5) * 18u);
                union {{ u16 u; f16 f; }} du; du.u = w7_ld_slc_b16_(a_rsrc, bo);
                f16x2 d2 = {{du.f, du.f}};
                const u32 qo = bo + 2u + ({g4_var} & 1u) * 8u;
                const u32 w0 = w7_ld_slc_b32_(a_rsrc, qo);
                const u32 w1 = w7_ld_slc_b32_(a_rsrc, qo + 4u);
                u32x2 p0 = ({g4_var} & 2u) ? w9b_pack_q4_hi_(w0, d2) : w9b_pack_q4_lo_(w0, d2);
                u32x2 p1 = ({g4_var} & 2u) ? w9b_pack_q4_hi_(w1, d2) : w9b_pack_q4_lo_(w1, d2);
                {dst_var} = (u32x4){{p0[0], p0[1], p1[0], p1[1]}};
            }}"""
            return f"""            u32x4 {dst_var} = {{0,0,0,0}};
            if ({cond}) {{
                w8b_cptr_t bp = a_b + (u64){row_var} * a_nb1 + (u64)(({kb_var}) >> 5) * 18u;
                f16 dh = *(const __attribute__((address_space(1))) f16_u *)bp;
                f16x2 d2 = {{dh, dh}};
                w8b_cptr_t qp = bp + 2u + ({g4_var} & 1u) * 8u;
                u32 w0 = *(const __attribute__((address_space(1))) u32_u *)qp;
                u32 w1 = *(const __attribute__((address_space(1))) u32_u *)(qp + 4u);
                u32x2 p0 = ({g4_var} & 2u) ? w9b_pack_q4_hi_(w0, d2) : w9b_pack_q4_lo_(w0, d2);
                u32x2 p1 = ({g4_var} & 2u) ? w9b_pack_q4_hi_(w1, d2) : w9b_pack_q4_lo_(w1, d2);
                {dst_var} = (u32x4){{p0[0], p0[1], p1[0], p1[1]}};
            }}"""
        if tname == "q4_k":
            cond = "true" if inb_fast else f"({row_var} < n && ({kb_var}) < k)"
            if use_slc and inb_fast:
                return f"""            u32x4 {dst_var};
            {{
                const u32 kb_u = ({kb_var});
                const u32 bo = (u32)((u64){row_var} * a_nb1 + (u64)(kb_u >> 8) * 144u);
                const u32 is = (kb_u >> 5) & 7u, chunk = is >> 1;
                u32 sc, mn;
                {{
                    u8 sbuf[12];
                    u32 sw0 = w7_ld_slc_b32_(a_rsrc, bo + 4u);
                    u32 sw1 = w7_ld_slc_b32_(a_rsrc, bo + 8u);
                    u32 sw2 = w7_ld_slc_b32_(a_rsrc, bo + 12u);
                    sbuf[0]=sw0&255; sbuf[1]=(sw0>>8)&255; sbuf[2]=(sw0>>16)&255; sbuf[3]=sw0>>24;
                    sbuf[4]=sw1&255; sbuf[5]=(sw1>>8)&255; sbuf[6]=(sw1>>16)&255; sbuf[7]=sw1>>24;
                    sbuf[8]=sw2&255; sbuf[9]=(sw2>>8)&255; sbuf[10]=(sw2>>16)&255; sbuf[11]=sw2>>24;
                    if (is < 4u) {{ sc = sbuf[is] & 63u; mn = sbuf[is + 4u] & 63u; }}
                    else {{ sc = (sbuf[is + 4u] & 15u) | ((sbuf[is - 4u] >> 6) << 4); mn = (sbuf[is + 4u] >> 4) | ((sbuf[is] >> 6) << 4); }}
                }}
                union {{ u16 u; f16 f; }} d0u, d1u;
                d0u.u = w7_ld_slc_b16_(a_rsrc, bo);
                d1u.u = w7_ld_slc_b16_(a_rsrc, bo + 2u);
                f16 dsc = d0u.f * (f16)(u16)sc, dmn = -d1u.f * (f16)(u16)mn;
                f16x2 dscv = {{dsc, dsc}}, dmnv = {{dmn, dmn}};
                const u32 qo = bo + 16u + chunk * 32u + {g4_var} * 8u;
                const u32 sh = (is & 1u) ? 4u : 0u;
                const u32 w0 = (w7_ld_slc_b32_(a_rsrc, qo) >> sh) & 0x0f0f0f0fu;
                const u32 w1 = (w7_ld_slc_b32_(a_rsrc, qo + 4u) >> sh) & 0x0f0f0f0fu;
                u32x2 p0 = w9b_pack_u8_fma_(w0, dscv, dmnv), p1 = w9b_pack_u8_fma_(w1, dscv, dmnv);
                {dst_var} = (u32x4){{p0[0], p0[1], p1[0], p1[1]}};
            }}"""
            return f"""            u32x4 {dst_var} = {{0,0,0,0}};
            if ({cond}) {{
                const u32 kb_u = ({kb_var});
                w8b_cptr_t bp = a_b + (u64){row_var} * a_nb1 + (u64)(kb_u >> 8) * 144u;
                const u32 is = (kb_u >> 5) & 7u, chunk = is >> 1;
                u32 sc, mn;
                if (is < 4u) {{ sc = bp[4u + is] & 63u; mn = bp[8u + is] & 63u; }}
                else {{ sc = (bp[8u + is] & 15u) | ((bp[is] >> 6) << 4); mn = (bp[8u + is] >> 4) | ((bp[4u + is] >> 6) << 4); }}
                f16 dsc = (*(const __attribute__((address_space(1))) f16_u *)bp) * (f16)(u16)sc;
                f16 dmn = -(*(const __attribute__((address_space(1))) f16_u *)(bp + 2u)) * (f16)(u16)mn;
                f16x2 dscv = {{dsc, dsc}}, dmnv = {{dmn, dmn}};
                w8b_cptr_t qp = bp + 16u + chunk * 32u + {g4_var} * 8u;
                u32 sh = (is & 1u) ? 4u : 0u;
                u32 w0 = ((*(const __attribute__((address_space(1))) u32_u *)qp) >> sh) & 0x0f0f0f0fu;
                u32 w1 = ((*(const __attribute__((address_space(1))) u32_u *)(qp + 4u)) >> sh) & 0x0f0f0f0fu;
                u32x2 p0 = w9b_pack_u8_fma_(w0, dscv, dmnv), p1 = w9b_pack_u8_fma_(w1, dscv, dmnv);
                {dst_var} = (u32x4){{p0[0], p0[1], p1[0], p1[1]}};
            }}"""
        if tname == "q6_k":
            cond = "true" if inb_fast else f"({row_var} < n && ({kb_var}) < k)"
            if use_slc and inb_fast:
                return f"""            u32x4 {dst_var};
            {{
                const u32 kb_u = ({kb_var});
                const u32 bo = (u32)((u64){row_var} * a_nb1 + (u64)(kb_u >> 8) * 210u);
                const u32 h = (kb_u >> 7) & 1u, q_idx = (kb_u >> 5) & 3u, l0 = {g4_var} * 8u;
                union {{ u16 u; f16 f; }} du; du.u = w7_ld_slc_b16_(a_rsrc, bo + 208u);
                const i8 scb = (i8)w7_ld_slc_b8_(a_rsrc, bo + 192u + ((kb_u >> 4) & 14u) + ({g4_var} >> 1));
                f16 dsh = du.f * (f16)scb;
                f16 m32 = dsh * (f16)(-32.0f);
                f16x2 dshv = {{dsh, dsh}}, m32v = {{m32, m32}};
                const u32 qlo = bo + h * 64u + ((q_idx & 1u) ? 32u : 0u) + l0;
                const u32 qho = bo + 128u + h * 32u + l0;
                const u32 ql_sh = (q_idx >= 2u) ? 4u : 0u, qh_sh = q_idx * 2u;
                const u32 ql0 = w7_ld_slc_b32_(a_rsrc, qlo) >> ql_sh;
                const u32 ql1 = w7_ld_slc_b32_(a_rsrc, qlo + 4u) >> ql_sh;
                const u32 qh0 = w7_ld_slc_b32_(a_rsrc, qho) >> qh_sh;
                const u32 qh1 = w7_ld_slc_b32_(a_rsrc, qho + 4u) >> qh_sh;
                const u32 q0 = (ql0 & 0x0f0f0f0fu) | ((qh0 & 0x03030303u) << 4);
                const u32 q1 = (ql1 & 0x0f0f0f0fu) | ((qh1 & 0x03030303u) << 4);
                u32x2 p0 = w9b_pack_u8_fma_(q0, dshv, m32v), p1 = w9b_pack_u8_fma_(q1, dshv, m32v);
                {dst_var} = (u32x4){{p0[0], p0[1], p1[0], p1[1]}};
            }}"""
            return f"""            u32x4 {dst_var} = {{0,0,0,0}};
            if ({cond}) {{
                const u32 kb_u = ({kb_var});
                w8b_cptr_t bp = a_b + (u64){row_var} * a_nb1 + (u64)(kb_u >> 8) * 210u;
                const u32 h = (kb_u >> 7) & 1u, q_idx = (kb_u >> 5) & 3u, l0 = {g4_var} * 8u;
                f16 dsh = (*(const __attribute__((address_space(1))) f16_u *)(bp + 208u)) * (f16)((const __attribute__((address_space(1))) i8 *)(bp + 192u))[((kb_u >> 4) & 14u) + ({g4_var} >> 1)];
                f16 m32 = dsh * (f16)(-32.0f);
                f16x2 dshv = {{dsh, dsh}}, m32v = {{m32, m32}};
                w8b_cptr_t qlp = bp + h * 64u + ((q_idx & 1u) ? 32u : 0u) + l0;
                w8b_cptr_t qhp = bp + 128u + h * 32u + l0;
                const u32 ql_sh = (q_idx >= 2u) ? 4u : 0u, qh_sh = q_idx * 2u;
                u32 ql0 = (*(const __attribute__((address_space(1))) u32_u *)qlp) >> ql_sh;
                u32 ql1 = (*(const __attribute__((address_space(1))) u32_u *)(qlp + 4u)) >> ql_sh;
                u32 qh0 = (*(const __attribute__((address_space(1))) u32_u *)qhp) >> qh_sh;
                u32 qh1 = (*(const __attribute__((address_space(1))) u32_u *)(qhp + 4u)) >> qh_sh;
                u32 q0 = (ql0 & 0x0f0f0f0fu) | ((qh0 & 0x03030303u) << 4);
                u32 q1 = (ql1 & 0x0f0f0f0fu) | ((qh1 & 0x03030303u) << 4);
                u32x2 p0 = w9b_pack_u8_fma_(q0, dshv, m32v), p1 = w9b_pack_u8_fma_(q1, dshv, m32v);
                {dst_var} = (u32x4){{p0[0], p0[1], p1[0], p1[1]}};
            }}"""
        raise ValueError(tname)

    # 3A: Double-buffered 64x64 Split-K WMMA (16 KB LDS -> 4 WGs/CU!)
    sk64_params = [
        "w8b_cptr_t a", "w8b_cptr_t b", "w8b_ptr_t c_scr",
        "u32 n", "u32 m", "u32 k", "u32 n_tiles", "u32 split_k", "u32 bz_tot",
        "u32 batch2", "u32 r2", "u32 r3",
        "u64 a_nb1", "u64 a_nb2", "u64 a_nb3",
        "u64 b_nb1", "u64 b_nb2", "u64 b_nb3",
        "u32 atype",
    ]
    def _sk64_slice(is_bf, buf_expr, ks_v):
        vt = "i16x16" if is_bf else "f16x16"
        wi = "__builtin_amdgcn_wmma_f32_16x16x16_bf16_w32" if is_bf else "__builtin_amdgcn_wmma_f32_16x16x16_f16_w32"
        lf = "lds_ld2_i16_" if is_bf else "lds_ld2_f16_"
        c0 = f"(({ks_v // 8}u ^ sw_r) * 8u)"
        c1 = f"(({ks_v // 8 + 1}u ^ sw_r) * 8u)"
        return f"""                {{
                    const __attribute__((address_space(3))) f16 * ap0 = la + ({buf_expr}) * 2048u + a_r_off + {c0};
                    const __attribute__((address_space(3))) f16 * ap1 = la + ({buf_expr}) * 2048u + a_r_off + {c1};
                    const __attribute__((address_space(3))) f16 * bp0 = lb + ({buf_expr}) * 2048u + b_r_off + {c0};
                    const __attribute__((address_space(3))) f16 * bp1 = lb + ({buf_expr}) * 2048u + b_r_off + {c1};
                    {vt} fa0 = {lf}(ap0,           ap1);
                    {vt} fa1 = {lf}(ap0 + 16u*32u, ap1 + 16u*32u);
                    {vt} fb0 = {lf}(bp0,           bp1);
                    {vt} fb1 = {lf}(bp0 + 16u*32u, bp1 + 16u*32u);
                    __builtin_amdgcn_s_setprio(1);
                    acc00 = {wi}(fb0, fa0, acc00);
                    acc01 = {wi}(fb0, fa1, acc01);
                    acc10 = {wi}(fb1, fa0, acc10);
                    acc11 = {wi}(fb1, fa1, acc11);
                    __builtin_amdgcn_s_setprio(0);
                }}"""

    def w8b_b_load_slow_(tok_var, kb_var, g4_var, dst_var):
        return f"""            u32x4 {dst_var} = {{0,0,0,0}};
            {{
                const u32 k0_ = ({kb_var}) + {g4_var} * 8u;
                if ({tok_var} < m && k0_ + 8u <= k) {{
                    {dst_var} = *(const __attribute__((address_space(1))) u32x4_u *)(b_b + (u64){tok_var} * b_nb1 + (u64)k0_ * 2u);
                }} else if ({tok_var} < m && k0_ < k) {{
                    const __attribute__((address_space(1))) u16 * rp = (const __attribute__((address_space(1))) u16 *)(b_b + (u64){tok_var} * b_nb1);
                    u16 t[8];
                    #pragma unroll
                    for (u32 j = 0u; j < 8u; ++j) t[j] = (k0_ + j < k) ? rp[k0_ + j] : (u16)0u;
                    {dst_var} = (u32x4){{(u32)t[0]|((u32)t[1]<<16),(u32)t[2]|((u32)t[3]<<16),(u32)t[4]|((u32)t[5]<<16),(u32)t[6]|((u32)t[7]<<16)}};
                }}
            }}"""

    def w8b_a_raw_split_(tname, row_ptr, kb_e, pfx):
        if tname in ("f16", "bf16"):
            ld = f"                    u32x4 {pfx}v = *(const __attribute__((address_space(1))) u32x4 *)({row_ptr} + (u64)({kb_e}) * 2u);"
            def pk(dst): return f"                    {dst} = {pfx}v;"
            return ld, pk
        ld = f"""                    f32x4 {pfx}v0 = *(const __attribute__((address_space(1))) f32x4 *)({row_ptr} + (u64)({kb_e}) * 4u);
                    f32x4 {pfx}v1 = *(const __attribute__((address_space(1))) f32x4 *)({row_ptr} + (u64)({kb_e}) * 4u + 16u);"""
        def pk(dst):
            return f"                    {dst} = (u32x4){{pack_f16x2_({pfx}v0[0],{pfx}v0[1]),pack_f16x2_({pfx}v0[2],{pfx}v0[3]),pack_f16x2_({pfx}v1[0],{pfx}v1[1]),pack_f16x2_({pfx}v1[2],{pfx}v1[3])}};"
        return ld, pk

    def _sk64_loop(tname):
        is_bf = (tname == "bf16")
        a_col_add = " + (u64)(g4 * 8u) * 4u" if tname == "f32" else " + (u64)(g4 * 8u) * 2u"
        ld_p0, pk_p0 = w8b_a_raw_split_(tname, "a_row0", "kb", "p0_")
        ld_p1, pk_p1 = w8b_a_raw_split_(tname, "a_row1", "kb", "p1_")
        ld_n0, pk_n0 = w8b_a_raw_split_(tname, "a_row0", "kbn", "n0_")
        ld_n1, pk_n1 = w8b_a_raw_split_(tname, "a_row1", "kbn", "n1_")
        return f"""        if (full_tile) {{
            w8b_cptr_t a_row0 = a_b + (u64)row0 * a_nb1{a_col_add};
            w8b_cptr_t a_row1 = a_row0 + 32ULL * a_nb1;
            w8b_cptr_t b_row0 = b_b + (u64)tok0 * b_nb1 + (u64)(g4 * 8u) * 2u;
            w8b_cptr_t b_row1 = b_row0 + 32ULL * b_nb1;
            u32 kb = blk_lo << 5;
            {{
{ld_p0}
{ld_p1}
                u32x4 pb0 = *(const __attribute__((address_space(1))) u32x4 *)(b_row0 + (u64)kb * 2u);
                u32x4 pb1 = *(const __attribute__((address_space(1))) u32x4 *)(b_row1 + (u64)kb * 2u);
                u32x4 pa0, pa1;
{pk_p0("pa0")}
{pk_p1("pa1")}
                *(__attribute__((address_space(3))) u32x4 *)(la + s_off)            = pa0;
                *(__attribute__((address_space(3))) u32x4 *)(la + s_off + 32u*32u)  = pa1;
                *(__attribute__((address_space(3))) u32x4 *)(lb + s_off)            = pb0;
                *(__attribute__((address_space(3))) u32x4 *)(lb + s_off + 32u*32u)  = pb1;
            }}
            BARRIER();
            u32 cur = 0u;
            for (u32 bi = blk_lo; bi + 1u < blk_hi; ++bi) {{
                const u32 kbn = (bi + 1u) << 5;
                const u32 nxt = 1u - cur;
                {{
{ld_n0}
                    u32x4 pb0 = *(const __attribute__((address_space(1))) u32x4 *)(b_row0 + (u64)kbn * 2u);
{_sk64_slice(is_bf, "cur", 0)}
                    u32x4 pa0;
{pk_n0("pa0")}
                    *(__attribute__((address_space(3))) u32x4 *)(la + nxt * 2048u + s_off) = pa0;
                    *(__attribute__((address_space(3))) u32x4 *)(lb + nxt * 2048u + s_off) = pb0;
                }}
                {{
{ld_n1}
                    u32x4 pb1 = *(const __attribute__((address_space(1))) u32x4 *)(b_row1 + (u64)kbn * 2u);
{_sk64_slice(is_bf, "cur", 16)}
                    u32x4 pa1;
{pk_n1("pa1")}
                    *(__attribute__((address_space(3))) u32x4 *)(la + nxt * 2048u + s_off + 32u*32u) = pa1;
                    *(__attribute__((address_space(3))) u32x4 *)(lb + nxt * 2048u + s_off + 32u*32u) = pb1;
                }}
                BARRIER();
                cur = nxt;
            }}
{_sk64_slice(is_bf, "cur", 0)}
{_sk64_slice(is_bf, "cur", 16)}
        }} else {{
            for (u32 bi = blk_lo; bi < blk_hi; ++bi) {{
                const u32 kb = bi << 5;
{w8b_a_load_bk32_(tname, "row0", "kb", "g4", "pa0", False)}
{w8b_a_load_bk32_(tname, "row1", "kb", "g4", "pa1", False)}
{w8b_b_load_slow_("tok0", "kb", "g4", "pb0")}
{w8b_b_load_slow_("tok1", "kb", "g4", "pb1")}
                *(__attribute__((address_space(3))) u32x4 *)(la + s_off)            = pa0;
                *(__attribute__((address_space(3))) u32x4 *)(la + s_off + 32u*32u)  = pa1;
                *(__attribute__((address_space(3))) u32x4 *)(lb + s_off)            = pb0;
                *(__attribute__((address_space(3))) u32x4 *)(lb + s_off + 32u*32u)  = pb1;
                BARRIER();
{_sk64_slice(is_bf, "0u", 0)}
{_sk64_slice(is_bf, "0u", 16)}
                BARRIER();
            }}
        }}"""

    body_sk64_any = f"""
    __attribute__((address_space(3), aligned(16))) static f16 la[2 * 64 * 32];
    __attribute__((address_space(3), aligned(16))) static f16 lb[2 * 64 * 32];
    const u32 tid  = LID_X();
    const u32 wid  = tid >> 5;
    const u32 lane = tid & 31u;
    const u32 sr0  = tid >> 2;
    const u32 g4   = tid & 3u;
    const u32 sw_s = (sr0 >> 1) & 3u;
    const u32 s_off = sr0 * 32u + (g4 ^ sw_s) * 8u;

    const u32 wg     = WG_X();
    const u32 m_tile = wg / n_tiles;
    const u32 n_tile = wg % n_tiles;
    const u32 sk_id  = WG_Y();
    const u32 bz     = WG_Z();
    const u32 b2     = bz % batch2;
    const u32 b3     = bz / batch2;
    w8b_cptr_t a_b = a + (u64)(b2 / r2) * a_nb2 + (u64)(b3 / r3) * a_nb3;
    w8b_cptr_t b_b = b + (u64)b2 * b_nb2 + (u64)b3 * b_nb3;

    const u32 k_blks = (k + 31u) >> 5;
    const u32 blk_per_sk = (k_blks + split_k - 1u) / split_k;
    const u32 blk_lo = sk_id * blk_per_sk;
    const u32 blk_hi = (blk_lo + blk_per_sk < k_blks) ? (blk_lo + blk_per_sk) : k_blks;

    const u32 wm  = wid & 1u;
    const u32 wn  = wid >> 1;
    const u32 lrc = lane & 15u;
    const u32 lh  = lane >> 4;
    const u32 sw_r = (lrc >> 1) & 3u;
    const u32 a_r_off = (wm * 32u + lrc) * 32u;
    const u32 b_r_off = (wn * 32u + lrc) * 32u;
    f32x8 acc00 = {{0,0,0,0,0,0,0,0}}, acc01 = {{0,0,0,0,0,0,0,0}};
    f32x8 acc10 = {{0,0,0,0,0,0,0,0}}, acc11 = {{0,0,0,0,0,0,0,0}};

    const u32 row0 = m_tile * 64u + sr0;
    const u32 row1 = row0 + 32u;
    const u32 tok0 = n_tile * 64u + sr0;
    const u32 tok1 = tok0 + 32u;
    const bool full_tile = (m_tile * 64u + 64u <= n) && (n_tile * 64u + 64u <= m) && ((k & 31u) == 0u) &&
                           ((((u64)a_b | a_nb1 | (u64)b_b | b_nb1) & 15u) == 0u);

    if (blk_lo < blk_hi) {{
        const u32 at_u = uni_u32_(atype);
        if (at_u == 2u) {{
{_sk64_loop("bf16")}
        }} else if (at_u == 1u) {{
{_sk64_loop("f16")}
        }} else {{
{_sk64_loop("f32")}
        }}
    }}

    const u64 plane = (u64)n * m * (u64)bz_tot;
    __attribute__((address_space(1))) float * dst_p = (__attribute__((address_space(1))) float *)c_scr
        + (u64)sk_id * plane + (u64)bz * (u64)m * n;
    const u32 r_0 = m_tile * 64u + wm * 32u +  0u + lrc;
    const u32 r_1 = m_tile * 64u + wm * 32u + 16u + lrc;
    const u32 t_0 = n_tile * 64u + wn * 32u +  0u + lh;
    const u32 t_1 = n_tile * 64u + wn * 32u + 16u + lh;
    #pragma unroll
    for (u32 ii = 0u; ii < 8u; ++ii) {{
        const u32 ta = t_0 + ii * 2u;
        const u32 tb = t_1 + ii * 2u;
        if (ta < m) {{
            if (r_0 < n) dst_p[(u64)ta * n + r_0] = acc00[ii];
            if (r_1 < n) dst_p[(u64)ta * n + r_1] = acc01[ii];
        }}
        if (tb < m) {{
            if (r_0 < n) dst_p[(u64)tb * n + r_0] = acc10[ii];
            if (r_1 < n) dst_p[(u64)tb * n + r_1] = acc11[ii];
        }}
    }}
"""
    out.append(emit_kernel("k_wmma_64_sk_any", sk64_params, body_sk64_any,
                           attrs="amdgpu_flat_work_group_size(128, 128)"))

    # =========================================================================
    # TARGET 4A: 5-BARRIER BR=16 WMMA SSM_SCAN (64 WGs -> 100% CU saturation, 22 KB LDS -> 2 WGs/CU!)
    # =========================================================================
    out.append(emit_kernel("k_ssm_scan_wmma_f32",
        ["w8b_cptr_t s_in", "w8b_cptr_t x", "w8b_cptr_t dt", "w8b_cptr_t A",
         "w8b_cptr_t B", "w8b_cptr_t C", "w8b_cptr_t ids", "w8b_ptr_t dst", "w8b_ptr_t state_dst",
         "u32 nc", "u32 nr", "u32 nh", "u32 ng", "u32 nt", "u32 ns",
         "u64 s_off",
         "u64 s_nb2", "u64 s_nb3",
         "u64 x_nb2", "u64 x_nb3",
         "u64 dt_nb1", "u64 dt_nb2",
         "u64 b_nb2", "u64 b_nb3",
         "u64 c_nb2", "u64 c_nb3"], r"""
    __attribute__((address_space(3), aligned(16))) static f16   lds_B[32 * 128];   // 8192 B (bk128)
    __attribute__((address_space(3), aligned(16))) static f16   lds_C[32 * 128];   // 8192 B (bk128 -> B_T 128x32 bk32)
    __attribute__((address_space(3), aligned(16))) static float lds_fa[4 * 32 * 16]; // 8192 B -> 4 warps write non-overlapping!
    __attribute__((address_space(3), aligned(16))) static f16   lds_L[32 * 32];    // 2048 B (bk32)
    __attribute__((address_space(3), aligned(16))) static f16   lds_X[16 * 32];    // 1024 B (bk32)
    __attribute__((address_space(3), aligned(16))) static float lds_dt[32];
    __attribute__((address_space(3), aligned(16))) static float lds_gam[32];
    __attribute__((address_space(3), aligned(16))) static float lds_eg[32];
    __attribute__((address_space(3), aligned(16))) static float lds_red[8];        // Total 28,064 B <= 32 KB (2 WGs/CU!)

    const u32 rbase = WG_X() * 16u;
    const u32 h     = WG_Y();
    const u32 seq   = WG_Z();
    if (rbase >= nr || h >= nh || seq >= ns) return;

    const i32 slot_in = ((const __attribute__((address_space(1))) i32 *)ids)[seq];
    const u32 g = h / (nh / ng);
    const float ah = ((const __attribute__((address_space(1))) float *)A)[h];
    w8b_cptr_t s_in_h = (slot_in >= 0) ? (s_in + (u64)(u32)slot_in * s_nb3 + (u64)h * s_nb2) : s_in;
    w8b_cptr_t x_seq  = x  + (u64)seq * x_nb3 + (u64)h * nr * 4u;
    w8b_cptr_t dt_seq = dt + (u64)seq * dt_nb2 + (u64)h * 4u;
    w8b_cptr_t b_seq  = B  + (u64)seq * b_nb3 + (u64)g * nc * 4u;
    w8b_cptr_t c_seq  = C  + (u64)seq * c_nb3 + (u64)g * nc * 4u;
    const bool fast_bc = (nc == 128u) && ((((u64)b_seq | (u64)c_seq | b_nb2 | c_nb2) & 15u) == 0u);

    f32x8 st0 = {0,0,0,0,0,0,0,0}, st1 = {0,0,0,0,0,0,0,0};
    {
        const u32 tid0 = LID_X(), lane0 = tid0 & 31u, wid0 = tid0 >> 5;
        const u32 lrc0 = lane0 & 15u, lh0 = lane0 >> 4;
        const u32 my_r = rbase + lrc0;
        if (my_r < nr && slot_in >= 0) {
            const __attribute__((address_space(1))) float * sp = (const __attribute__((address_space(1))) float *)(s_in_h + (u64)my_r * nc * 4u);
            #pragma unroll
            for (u32 ii = 0u; ii < 8u; ++ii) {
                const u32 d0 = wid0 * 32u + lh0 + ii * 2u;
                if (d0 +  0u < nc) st0[ii] = sp[d0 +  0u];
                if (d0 + 16u < nc) st1[ii] = sp[d0 + 16u];
            }
        }
    }

    #pragma clang loop unroll(disable)
    for (u32 t0 = 0u; t0 < nt; t0 += 32u) {
        u32 tid = LID_X();
        __asm__ volatile("" : "+v"(tid));
        const u32 lane = tid & 31u, wid = tid >> 5;
        const u32 lrc = lane & 15u, lh = lane >> 4;
        const u32 clen = (t0 + 32u <= nt) ? 32u : (nt - t0);

        // === BARRIER 1: Warp 0 dt/gam/eg + all 128 load B,C + all 128 coalesced load x -> lds_fa[0..511] ===
        if (wid == 0u) {
            float dt_sp = (lane < clen) ? softplusf_(*(const __attribute__((address_space(1))) float *)(dt_seq + (u64)(t0 + lane) * dt_nb1)) : 0.0f;
            lds_dt[lane] = dt_sp;
            float gam = dt_sp * ah;
            #pragma unroll
            for (u32 off = 1u; off < 32u; off <<= 1) {
                union { float f; u32 u; } gu, pu; gu.f = gam;
                u32 src_l = (lane >= off) ? (lane - off) : lane;
                pu.u = (u32)__builtin_amdgcn_ds_bpermute((int)(src_l * 4u), (int)gu.u);
                if (lane >= off) gam += pu.f;
            }
            lds_gam[lane] = gam;
            float gmin = -warp_max_(-gam, lane);
            union { float f; u32 u; } ge; ge.f = gam;
            ge.u = (u32)__builtin_amdgcn_ds_bpermute(31 * 4, (int)ge.u);
            float gend = ge.f;
            float gdshift = (gend - gmin > 6.0f) ? (gend - gmin - 6.0f) : 0.0f;
            lds_eg[lane] = fast_expf_(gend - gam - gdshift);
            if (lane == 0u) { lds_red[4] = gend; lds_red[5] = gdshift; }
        }
        {
            const u32 r0 = tid >> 4, c8 = tid & 15u, d0 = c8 * 8u;
            #pragma clang loop unroll(disable)
            for (u32 p = 0u; p < 4u; ++p) {
                const u32 r = r0 + p * 8u;
                u32x4 vb = {0,0,0,0}, vc = {0,0,0,0};
                if (r < clen) {
                    const __attribute__((address_space(1))) float * bp = (const __attribute__((address_space(1))) float *)(b_seq + (u64)(t0 + r) * b_nb2);
                    const __attribute__((address_space(1))) float * cp = (const __attribute__((address_space(1))) float *)(c_seq + (u64)(t0 + r) * c_nb2);
                    if (fast_bc) {
                        f32x4 b0 = *(const __attribute__((address_space(1))) f32x4 *)(bp + d0), b1 = *(const __attribute__((address_space(1))) f32x4 *)(bp + d0 + 4u);
                        f32x4 c0 = *(const __attribute__((address_space(1))) f32x4 *)(cp + d0), c1 = *(const __attribute__((address_space(1))) f32x4 *)(cp + d0 + 4u);
                        vb = (u32x4){pack_f16x2_(b0[0],b0[1]), pack_f16x2_(b0[2],b0[3]), pack_f16x2_(b1[0],b1[1]), pack_f16x2_(b1[2],b1[3])};
                        vc = (u32x4){pack_f16x2_(c0[0],c0[1]), pack_f16x2_(c0[2],c0[3]), pack_f16x2_(c1[0],c1[1]), pack_f16x2_(c1[2],c1[3])};
                    } else {
                        f32x4 b0 = {0,0,0,0}, b1 = {0,0,0,0}, c0 = {0,0,0,0}, c1 = {0,0,0,0};
                        #pragma unroll
                        for (u32 q = 0u; q < 4u; ++q) {
                            if (d0 + q      < nc) { b0[q] = bp[d0 + q];      c0[q] = cp[d0 + q]; }
                            if (d0 + q + 4u < nc) { b1[q] = bp[d0 + q + 4u]; c1[q] = cp[d0 + q + 4u]; }
                        }
                        vb = (u32x4){pack_f16x2_(b0[0],b0[1]), pack_f16x2_(b0[2],b0[3]), pack_f16x2_(b1[0],b1[1]), pack_f16x2_(b1[2],b1[3])};
                        vc = (u32x4){pack_f16x2_(c0[0],c0[1]), pack_f16x2_(c0[2],c0[3]), pack_f16x2_(c1[0],c1[1]), pack_f16x2_(c1[2],c1[3])};
                    }
                }
                const u32 sw_c = (c8 ^ (r & 15u)) * 8u;
                *(__attribute__((address_space(3))) u32x4 *)(lds_B + r * 128u + sw_c) = vb;
                *(__attribute__((address_space(3))) u32x4 *)(lds_C + r * 128u + sw_c) = vc;
            }
            // Coalesced load x[32 x 16] into lds_fa[0..511] (raw x before * dt!)
            const u32 xr = tid >> 2, xc = (tid & 3u) * 4u;
            const __attribute__((address_space(1))) float * xp = (const __attribute__((address_space(1))) float *)(x_seq + (u64)(t0 + xr) * x_nb2) + rbase + xc;
            #pragma unroll
            for (u32 q = 0u; q < 4u; ++q) {
                lds_fa[xr * 16u + xc + q] = (xr < clen && (rbase + xc + q) < nr) ? xp[q] : 0.0f;
            }
        }
        BARRIER();

        // === BARRIER 2: Pack lds_X (with lds_dt!) + CB -> lds_L + Y_state = C @ S^T -> lds_fa[512 + wid*512]! ===
        // 1. Warp 0/1 pack lds_X from lds_fa[0..511] * lds_dt (read BEFORE Y_state writes lds_fa[512..2047]!)
        // Wait: lds_fa has 2048 floats = 4 x 512 floats! Keep raw x in lds_fa[0..511], compute x_scale with warp_max on tid < 64?
        // Actually: all 64 threads (warps 0,1) read 8 tokens each -> warp_max -> 2 warps? Use 1 warp (wid==3, 32 thr x 16 toks) -> 0 BARRIERS for x_scale!
        if (wid == 3u) {
            const u32 dj = lane >> 1;   // 0..15
            const u32 half = lane & 1u; // 0: r=0..15, 1: r=16..31
            const u32 r0 = half * 16u;
            f32x4 xa, xb, xc, xd;
            #pragma unroll
            for (u32 q = 0u; q < 4u; ++q) {
                xa[q] = lds_fa[(r0 +  0u + q) * 16u + dj] * lds_dt[r0 +  0u + q];
                xb[q] = lds_fa[(r0 +  4u + q) * 16u + dj] * lds_dt[r0 +  4u + q];
                xc[q] = lds_fa[(r0 +  8u + q) * 16u + dj] * lds_dt[r0 +  8u + q];
                xd[q] = lds_fa[(r0 + 12u + q) * 16u + dj] * lds_dt[r0 + 12u + q];
            }
            float xm = 0.0f;
            #pragma unroll
            for (u32 q = 0u; q < 4u; ++q) xm = fmaxf_(xm, fmaxf_(fmaxf_(fabsf(xa[q]), fabsf(xb[q])), fmaxf_(fabsf(xc[q]), fabsf(xd[q]))));
            xm = warp_max_(xm, lane);
            const float xs = (xm > 256.0f) ? (xm * 0.00390625f) : ((xm > 1e-25f && xm < 1e-2f) ? (xm * 16.0f) : 1.0f);
            const float xi = 1.0f / xs;
            if (lane == 0u) lds_red[6] = xs;
            const u32 sw = (dj >> 2) & 3u;
            *(__attribute__((address_space(3))) u32x4 *)(lds_X + dj * 32u + ((half * 2u + 0u) ^ sw) * 8u) = (u32x4){
                pack_f16x2_(xa[0]*xi, xa[1]*xi), pack_f16x2_(xa[2]*xi, xa[3]*xi),
                pack_f16x2_(xb[0]*xi, xb[1]*xi), pack_f16x2_(xb[2]*xi, xb[3]*xi)};
            *(__attribute__((address_space(3))) u32x4 *)(lds_X + dj * 32u + ((half * 2u + 1u) ^ sw) * 8u) = (u32x4){
                pack_f16x2_(xc[0]*xi, xc[1]*xi), pack_f16x2_(xc[2]*xi, xc[3]*xi),
                pack_f16x2_(xd[0]*xi, xd[1]*xi), pack_f16x2_(xd[2]*xi, xd[3]*xi)};
            // Also zero upper-right block of lds_L!
            const u32 m_col = 16u + lrc;
            #pragma unroll
            for (u32 ii = 0u; ii < 8u; ++ii) {
                const u32 r = lh + ii * 2u;
                lds_L[r * 32u + ((m_col >> 3) ^ ((r >> 2) & 3u)) * 8u + (m_col & 7u)] = (f16)0.0f;
            }
        } else {
            // Warps 0, 1, 2 compute the 3 lower-tri 16x16 blocks of CB -> lds_L IN PARALLEL with Warp 3!
            const u32 tm = (wid == 0u) ? 0u : 1u;
            const u32 tn = (wid == 2u) ? 1u : 0u;
            f32x8 cb = {0,0,0,0,0,0,0,0};
            __builtin_amdgcn_s_setprio(1);
            #pragma clang loop unroll(disable)
            for (u32 ks = 0u; ks < 128u; ks += 16u) {
                cb = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(
                    lds_load_f16x16_bk128_(lds_C, tm * 16u + lrc, ks),
                    lds_load_f16x16_bk128_(lds_B, tn * 16u + lrc, ks), cb);
            }
            __builtin_amdgcn_s_setprio(0);
            const u32 m_col = tn * 16u + lrc;
            const float gam_m = lds_gam[m_col];
            #pragma unroll
            for (u32 ii = 0u; ii < 8u; ++ii) {
                const u32 r = tm * 16u + lh + ii * 2u;
                const float val = (r >= m_col) ? (fast_expf_(lds_gam[r] - gam_m) * cb[ii]) : 0.0f;
                lds_L[r * 32u + ((m_col >> 3) ^ ((r >> 2) & 3u)) * 8u + (m_col & 7u)] = (f16)val;
            }
        }
        // Y_state = C @ S^T (all 4 warps! Write non-overlapping slots: wid 1->512, wid 2->1024, wid 3->1536; wid 0 keeps in regs? Even cleaner: all 4 warps wait for BARRIER 2, then wid 0 writes 0..511? No, wid 3 ALREADY finished reading lds_fa[0..511]! Keep y0,y1 in regs for wid=0, write wid=1,2,3 to 512,1024,1536 -> ZERO overlap with 0..511!)
        f32x8 ys0, ys1;
        {
            float smax = 0.0f;
            #pragma unroll
            for (u32 ii = 0u; ii < 8u; ++ii) smax = fmaxf_(smax, fmaxf_(fabsf(st0[ii]), fabsf(st1[ii])));
            smax = warp_max_(smax, lane);
            const float s_sc  = (smax > 1e-25f) ? (smax * (1.0f / 256.0f)) : 1.0f;
            const float s_inv = (smax > 1e-25f) ? (256.0f / smax) : 0.0f;
            const u32 ib = wid * 32u;
            ys0 = (f32x8){0,0,0,0,0,0,0,0}; ys1 = (f32x8){0,0,0,0,0,0,0,0};
            __builtin_amdgcn_s_setprio(1);
            {
                f16x16 fs0 = wmma_acc_to_f16x16_(st0 * s_inv, lane);
                ys0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(lds_load_f16x16_bk128_(lds_C,  0u + lrc, ib +  0u), fs0, ys0);
                ys1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(lds_load_f16x16_bk128_(lds_C, 16u + lrc, ib +  0u), fs0, ys1);
                f16x16 fs1 = wmma_acc_to_f16x16_(st1 * s_inv, lane);
                ys0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(lds_load_f16x16_bk128_(lds_C,  0u + lrc, ib + 16u), fs1, ys0);
                ys1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(lds_load_f16x16_bk128_(lds_C, 16u + lrc, ib + 16u), fs1, ys1);
            }
            __builtin_amdgcn_s_setprio(0);
            ys0 *= s_sc; ys1 *= s_sc;
            if (wid >= 1u) {
                #pragma unroll
                for (u32 ii = 0u; ii < 8u; ++ii) {
                    lds_fa[wid * 512u + ( 0u + lh + ii * 2u) * 16u + lrc] = ys0[ii];
                    lds_fa[wid * 512u + (16u + lh + ii * 2u) * 16u + lrc] = ys1[ii];
                }
            }
        }
        BARRIER();

        // === BARRIER 3: Warp 0 writes Y_out (0..31 -> 3 WMMAs!) AND all 128 transpose B*eg -> lds_C IN PARALLEL! ===
        if (wid == 0u) {
            const float xs = lds_red[6];
            const f16x16 fx0 = lds_load_f16x16_bk32_(lds_X, lrc,  0u);
            const f16x16 fx1 = lds_load_f16x16_bk32_(lds_X, lrc, 16u);
            f32x8 yi0 = {0,0,0,0,0,0,0,0}, yi1 = {0,0,0,0,0,0,0,0};
            __builtin_amdgcn_s_setprio(1);
            yi0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(lds_load_f16x16_bk32_(lds_L,  0u + lrc,  0u), fx0, yi0);
            yi1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(lds_load_f16x16_bk32_(lds_L, 16u + lrc,  0u), fx0, yi1);
            yi1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(lds_load_f16x16_bk32_(lds_L, 16u + lrc, 16u), fx1, yi1);
            __builtin_amdgcn_s_setprio(0);
            const u32 i1 = rbase + lrc;
            if (i1 < nr) {
                #pragma unroll
                for (u32 ii = 0u; ii < 8u; ++ii) {
                    const u32 r0 =  0u + lh + ii * 2u;
                    const u32 r1 = 16u + lh + ii * 2u;
                    if (r0 < clen) {
                        const float ys = (ys0[ii] + lds_fa[512u + r0*16u + lrc] + lds_fa[1024u + r0*16u + lrc] + lds_fa[1536u + r0*16u + lrc]) * fast_expf_(lds_gam[r0]);
                        *(__attribute__((address_space(1))) float *)(dst + (((u64)seq * nt + t0 + r0) * (u64)nh * nr + (u64)h * nr + i1) * 4u) = ys + yi0[ii] * xs;
                    }
                    if (r1 < clen) {
                        const float ys = (ys1[ii] + lds_fa[512u + r1*16u + lrc] + lds_fa[1024u + r1*16u + lrc] + lds_fa[1536u + r1*16u + lrc]) * fast_expf_(lds_gam[r1]);
                        *(__attribute__((address_space(1))) float *)(dst + (((u64)seq * nt + t0 + r1) * (u64)nh * nr + (u64)h * nr + i1) * 4u) = ys + yi1[ii] * xs;
                    }
                }
            }
        }
        {
            const u32 ki = tid, ki_g = ki >> 3, ki_l = ki & 7u, sw_b = (ki >> 2) & 3u;
            #pragma clang loop unroll(disable)
            for (u32 r4 = 0u; r4 < 4u; ++r4) {
                const u32 rb = r4 * 8u;
                f32x4 v0, v1;
                #pragma unroll
                for (u32 q = 0u; q < 4u; ++q) {
                    const u32 ra = rb + q, rb_ = rb + 4u + q;
                    v0[q] = (float)lds_B[ra  * 128u + ((ki_g ^ (ra  & 15u)) << 3) + ki_l] * lds_eg[ra];
                    v1[q] = (float)lds_B[rb_ * 128u + ((ki_g ^ (rb_ & 15u)) << 3) + ki_l] * lds_eg[rb_];
                }
                *(__attribute__((address_space(3))) u32x4 *)(lds_C + ki * 32u + (r4 ^ sw_b) * 8u) = (u32x4){
                    pack_f16x2_(v0[0],v0[1]), pack_f16x2_(v0[2],v0[3]), pack_f16x2_(v1[0],v1[1]), pack_f16x2_(v1[2],v1[3])};
            }
        }
        BARRIER();

        // === BARRIER 4: Update st0, st1 ===
        {
            const float dec    = fast_expf_(lds_red[4]);
            const float upd_sc = lds_red[6] * fast_expf_(lds_red[5]);
            const u32 ib = wid * 32u;
            const f16x16 fx0 = lds_load_f16x16_bk32_(lds_X, lrc,  0u);
            const f16x16 fx1 = lds_load_f16x16_bk32_(lds_X, lrc, 16u);
            f32x8 d0 = {0,0,0,0,0,0,0,0}, d1 = {0,0,0,0,0,0,0,0};
            __builtin_amdgcn_s_setprio(1);
            d0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(lds_load_f16x16_bk32_(lds_C, ib +  0u + lrc,  0u), fx0, d0);
            d0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(lds_load_f16x16_bk32_(lds_C, ib +  0u + lrc, 16u), fx1, d0);
            d1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(lds_load_f16x16_bk32_(lds_C, ib + 16u + lrc,  0u), fx0, d1);
            d1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(lds_load_f16x16_bk32_(lds_C, ib + 16u + lrc, 16u), fx1, d1);
            __builtin_amdgcn_s_setprio(0);
            st0 = st0 * dec + d0 * upd_sc;
            st1 = st1 * dec + d1 * upd_sc;
        }
        BARRIER();
    }

    {
        const u32 tid0 = LID_X(), lane0 = tid0 & 31u, wid0 = tid0 >> 5;
        const u32 lrc0 = lane0 & 15u, lh0 = lane0 >> 4;
        const u32 my_r = rbase + lrc0;
        if (my_r < nr) {
            w8b_ptr_t st_base = state_dst ? state_dst : (dst + s_off);
            __attribute__((address_space(1))) float * sp_out =
                (__attribute__((address_space(1))) float *)(st_base + (u64)seq * s_nb3 + (u64)h * s_nb2 + (u64)my_r * nc * 4u);
            #pragma unroll
            for (u32 ii = 0u; ii < 8u; ++ii) {
                const u32 d0 = wid0 * 32u + lh0 + ii * 2u;
                if (d0 +  0u < nc) sp_out[d0 +  0u] = st0[ii];
                if (d0 + 16u < nc) sp_out[d0 + 16u] = st1[ii];
            }
        }
    }
""", attrs="amdgpu_flat_work_group_size(128, 128)"))


    return out

# === WAVE-12 DECODE M=1 QUANT GEMV & FUSED FFN SWIGLU KERNELS END ===


# === WAVE-12 BATCH 2: 01_pack_b ===
# === WAVE-12 PACK-B & MOE-GATHER KERNELS START ===
def emit_w12_pack_b_and_gather_kernels():
    out = []
    occ_w12 = "amdgpu_flat_work_group_size(256, 256), amdgpu_waves_per_eu(8, 16)"

    out.append(r"""
typedef int w12_i32x4 __attribute__((ext_vector_type(4)));
static inline __amdgpu_buffer_rsrc_t w12_buf_rsrc_(w8b_cptr_t p, u32 nbytes) {
    return __builtin_amdgcn_make_buffer_rsrc(
        (__attribute__((address_space(1))) void *)(u64)p,
        (short)0, (int)nbytes, 0x31004000);
}
static inline u32x4 w12_ld_slc_b128_(__amdgpu_buffer_rsrc_t r, u32 off) {
    union { w12_i32x4 iv; u32x4 uv; } u;
    u.iv = __builtin_amdgcn_raw_buffer_load_b128(r, (int)off, 0, 4);
    return u.uv;
}
static inline f32x4 w12_ld_slc_f32x4_(__amdgpu_buffer_rsrc_t r, u32 off) {
    union { w12_i32x4 iv; f32x4 fv; } u;
    u.iv = __builtin_amdgcn_raw_buffer_load_b128(r, (int)off, 0, 4);
    return u.fv;
}
static inline void w12_st_nt_u32x4_(u32x4 v, w8b_ptr_t p) {
    __asm__ volatile("global_store_b128 %0, %1, off slc" :: "v"(p), "v"(v) : "memory");
}
static inline void w12_st_nt_u64_(u64 v, w8b_ptr_t p) {
    __asm__ volatile("global_store_b64 %0, %1, off slc" :: "v"(p), "v"(v) : "memory");
}
static inline float w12_load_f32_(w8b_cptr_t sp, u32 idx, u32 btype) {
    if (btype == 0u) return *(const __attribute__((address_space(1))) float *)(sp + (u64)idx * 4u);
    if (btype == 1u) return fp16_to_f32(*(const __attribute__((address_space(1))) u16 *)(sp + (u64)idx * 2u));
    return bf16_to_f32(*(const __attribute__((address_space(1))) u16 *)(sp + (u64)idx * 2u));
}
""")

    # Common wave-uniform (row, kc) decode with zero-div pow2 fast path + anti-aliasing stagger
    WAVE_DECODE = r"""
    const u32 wid  = uni_u32_(LID_X() >> 5);
    const u32 lane = LID_X() & 31u;
    const u32 w_idx = uni_u32_(WG_X() * 8u + wid);
    const u32 cpr   = (k_pad + 255u) >> 8;
    u32 row, kc;
    if ((cpr & (cpr - 1u)) == 0u) {
        const u32 sh = (u32)__builtin_ctz(cpr);
        row = w_idx >> sh;
        kc  = w_idx & (cpr - 1u);
    } else {
        row = w_idx / cpr;
        kc  = w_idx - row * cpr;
    }
    if (cpr == 2u) kc ^= (row & 1u);
    else if (cpr == 4u) kc = (kc + (row & 3u)) & 3u;
    const u32 k0 = kc << 8;
"""

    # 1. Unified single-output B-packer: k_pack_b_pad
    #    btype: 0=F32, 1=F16, 2=BF16
    #    flags: bit0=SLC read, bit1=NT write, bit2=dst_bf16 (0=F16, 1=BF16), bit3=unaligned fallback
    pack_b_body = f"""    const u32 uflags = uni_u32_(flags);
    const bool dst_bf = (uflags & 4u) != 0u;
    if (uflags & 8u) {{
        const u32 col8 = WG_X() * 32u + (LID_X() & 31u);
        const u32 row  = WG_Y() * 8u + (LID_X() >> 5);
        const u32 bz   = WG_Z();
        const u32 k0   = col8 * 8u;
        if (row >= m || k0 >= k_pad) return;
        const u32 b2 = (bz == 0u) ? 0u : (bz % batch2);
        const u32 b3 = (bz == 0u) ? 0u : (bz / batch2);
        w8b_cptr_t sp = b     + (u64)b2 * s_nb2 + (u64)b3 * s_nb3 + (u64)row * s_nb1;
        __attribute__((address_space(1))) u32x4 * dp = (__attribute__((address_space(1))) u32x4 *)(b_pad + (u64)b2 * d_nb2 + (u64)b3 * d_nb3 + (u64)row * d_nb1 + (u64)k0 * 2u);
        const u32 tgt_code = dst_bf ? 2u : 1u;
        const u32 oth_code = dst_bf ? 1u : 2u;
        if (btype == tgt_code && k0 + 8u <= k) {{
            *dp = *(const __attribute__((address_space(1))) u32x4_u *)(sp + (u64)k0 * 2u);
        }} else if (btype == oth_code && k0 + 8u <= k) {{
            u32x4 r0 = *(const __attribute__((address_space(1))) u32x4_u *)(sp + (u64)k0 * 2u);
            if (dst_bf) {{
                *dp = (u32x4){{
                    pack_bf16x2_(fp16_to_f32((u16)r0[0]), fp16_to_f32((u16)(r0[0]>>16))),
                    pack_bf16x2_(fp16_to_f32((u16)r0[1]), fp16_to_f32((u16)(r0[1]>>16))),
                    pack_bf16x2_(fp16_to_f32((u16)r0[2]), fp16_to_f32((u16)(r0[2]>>16))),
                    pack_bf16x2_(fp16_to_f32((u16)r0[3]), fp16_to_f32((u16)(r0[3]>>16)))}};
            }} else {{
                *dp = (u32x4){{
                    pack_f16x2_(bf16_to_f32((u16)r0[0]), bf16_to_f32((u16)(r0[0]>>16))),
                    pack_f16x2_(bf16_to_f32((u16)r0[1]), bf16_to_f32((u16)(r0[1]>>16))),
                    pack_f16x2_(bf16_to_f32((u16)r0[2]), bf16_to_f32((u16)(r0[2]>>16))),
                    pack_f16x2_(bf16_to_f32((u16)r0[3]), bf16_to_f32((u16)(r0[3]>>16)))}};
            }}
        }} else {{
            float f[8];
            #pragma unroll
            for (u32 j = 0u; j < 8u; ++j) {{
                f[j] = (k0 + j < k) ? w12_load_f32_(sp, k0 + j, btype) : 0.0f;
            }}
            *dp = dst_bf
                ? (u32x4){{pack_bf16x2_(f[0],f[1]), pack_bf16x2_(f[2],f[3]), pack_bf16x2_(f[4],f[5]), pack_bf16x2_(f[6],f[7])}}
                : (u32x4){{pack_f16x2_(f[0],f[1]),  pack_f16x2_(f[2],f[3]),  pack_f16x2_(f[4],f[5]),  pack_f16x2_(f[6],f[7])}};
        }}
        return;
    }}
{WAVE_DECODE}
    if (row >= m) return;
    const u32 bz = uni_u32_(WG_Z());
    const u32 b2 = (bz == 0u) ? 0u : (bz % batch2);
    const u32 b3 = (bz == 0u) ? 0u : (bz / batch2);
    w8b_cptr_t sp = b     + (u64)row * s_nb1 + (u64)b2 * s_nb2 + (u64)b3 * s_nb3;
    w8b_ptr_t  dp = b_pad + (u64)row * d_nb1 + (u64)b2 * d_nb2 + (u64)b3 * d_nb3;
    const u32 tgt_code = dst_bf ? 2u : 1u;
    const u32 oth_code = dst_bf ? 1u : 2u;
    const bool use_slc = ((uflags & 1u) != 0u) || ((u64)m * (u64)k >= 7864320ULL);
    const bool use_nt  = ((uflags & 2u) != 0u) || ((u64)m * (u64)k_pad >= 15728640ULL);
    if (k0 + 256u <= k && btype == 0u) {{
        f32x4 v0, v1;
        w8b_cptr_t s0 = sp + (u64)k0 * 4u;
        if (use_slc) {{
            __amdgpu_buffer_rsrc_t rs = w12_buf_rsrc_(s0, 1024u);
            v0 = w12_ld_slc_f32x4_(rs, lane * 16u);
            v1 = w12_ld_slc_f32x4_(rs, 512u + lane * 16u);
        }} else {{
            v0 = *(const __attribute__((address_space(1))) f32x4 *)(s0 + (u64)lane * 16u);
            v1 = *(const __attribute__((address_space(1))) f32x4 *)(s0 + 512u + (u64)lane * 16u);
        }}
        u64 h0, h1;
        if (dst_bf) {{
            h0 = (u64)pack_bf16x2_(v0[0], v0[1]) | ((u64)pack_bf16x2_(v0[2], v0[3]) << 32);
            h1 = (u64)pack_bf16x2_(v1[0], v1[1]) | ((u64)pack_bf16x2_(v1[2], v1[3]) << 32);
        }} else {{
            h0 = (u64)pack_f16x2_(v0[0], v0[1])  | ((u64)pack_f16x2_(v0[2], v0[3])  << 32);
            h1 = (u64)pack_f16x2_(v1[0], v1[1])  | ((u64)pack_f16x2_(v1[2], v1[3])  << 32);
        }}
        w8b_ptr_t d0 = dp + (u64)k0 * 2u;
        if (use_nt) {{
            w12_st_nt_u64_(h0, d0 + (u64)lane * 8u);
            w12_st_nt_u64_(h1, d0 + 256u + (u64)lane * 8u);
        }} else {{
            *(__attribute__((address_space(1))) u64 *)(d0 + (u64)lane * 8u) = h0;
            *(__attribute__((address_space(1))) u64 *)(d0 + 256u + (u64)lane * 8u) = h1;
        }}
    }} else if (k0 + 256u <= k && btype == tgt_code) {{
        w8b_cptr_t s0 = sp + (u64)k0 * 2u;
        u32x4 r0;
        if (use_slc) {{
            __amdgpu_buffer_rsrc_t rs = w12_buf_rsrc_(s0, 512u);
            r0 = w12_ld_slc_b128_(rs, lane * 16u);
        }} else {{
            r0 = *(const __attribute__((address_space(1))) u32x4 *)(s0 + (u64)lane * 16u);
        }}
        w8b_ptr_t d0 = dp + (u64)k0 * 2u + (u64)lane * 16u;
        if (use_nt) w12_st_nt_u32x4_(r0, d0);
        else *(__attribute__((address_space(1))) u32x4 *)d0 = r0;
    }} else if (k0 + 256u <= k && btype == oth_code) {{
        w8b_cptr_t s0 = sp + (u64)k0 * 2u;
        u32x4 r0;
        if (use_slc) {{
            __amdgpu_buffer_rsrc_t rs = w12_buf_rsrc_(s0, 512u);
            r0 = w12_ld_slc_b128_(rs, lane * 16u);
        }} else {{
            r0 = *(const __attribute__((address_space(1))) u32x4 *)(s0 + (u64)lane * 16u);
        }}
        u32x4 cv = dst_bf ? (u32x4){{
            pack_bf16x2_(fp16_to_f32((u16)r0[0]), fp16_to_f32((u16)(r0[0] >> 16))),
            pack_bf16x2_(fp16_to_f32((u16)r0[1]), fp16_to_f32((u16)(r0[1] >> 16))),
            pack_bf16x2_(fp16_to_f32((u16)r0[2]), fp16_to_f32((u16)(r0[2] >> 16))),
            pack_bf16x2_(fp16_to_f32((u16)r0[3]), fp16_to_f32((u16)(r0[3] >> 16)))}}
        : (u32x4){{
            pack_f16x2_(bf16_to_f32((u16)r0[0]), bf16_to_f32((u16)(r0[0] >> 16))),
            pack_f16x2_(bf16_to_f32((u16)r0[1]), bf16_to_f32((u16)(r0[1] >> 16))),
            pack_f16x2_(bf16_to_f32((u16)r0[2]), bf16_to_f32((u16)(r0[2] >> 16))),
            pack_f16x2_(bf16_to_f32((u16)r0[3]), bf16_to_f32((u16)(r0[3] >> 16)))}};
        w8b_ptr_t d0 = dp + (u64)k0 * 2u + (u64)lane * 16u;
        if (use_nt) w12_st_nt_u32x4_(cv, d0);
        else *(__attribute__((address_space(1))) u32x4 *)d0 = cv;
    }} else {{
        const u32 rem = k_pad - k0;
        #pragma unroll
        for (u32 sub = 0u; sub < 256u; sub += 64u) {{
            if (sub < rem) {{
                const u32 c0 = k0 + sub + lane * 2u;
                if (c0 + 1u < k_pad) {{
                    float f0 = (c0 < k) ? w12_load_f32_(sp, c0, btype) : 0.0f;
                    float f1 = (c0 + 1u < k) ? w12_load_f32_(sp, c0 + 1u, btype) : 0.0f;
                    *(__attribute__((address_space(1))) u32 *)(dp + (u64)c0 * 2u) = dst_bf ? pack_bf16x2_(f0, f1) : pack_f16x2_(f0, f1);
                }}
            }}
        }}
    }}
"""
    out.append(emit_kernel("k_pack_b_pad",
        ["w8b_cptr_t b", "w8b_ptr_t b_pad",
         "u32 btype", "u32 m", "u32 k", "u32 k_pad", "u32 batch2", "u32 batch3",
         "u64 s_nb1", "u64 s_nb2", "u64 s_nb3",
         "u64 d_nb1", "u64 d_nb2", "u64 d_nb3",
         "u32 flags"], pack_b_body, attrs=occ_w12))

    # 6. Enhanced MoE Group Pairs: also writes coalesced tok_pos[tok * n_slots + slot] = pos (or 0xffffffffu)
    out.append(emit_kernel("k_moe_group_pairs_tokpos",
        ["w8b_cptr_t ids",
         "__attribute__((address_space(1))) u32 * meta",
         "__attribute__((address_space(1))) u32 * sorted_pairs",
         "__attribute__((address_space(1))) u32 * tok_pos",
         "__attribute__((address_space(1))) u32 * tile_desc",
         "u32 n_experts", "u32 n_slots", "u32 n_tokens", "u32 tile_bn",
         "u64 ids_nb0", "u64 ids_nb1"], r"""
    __attribute__((address_space(3))) static u32 lds_cnt[512];
    __attribute__((address_space(3))) static u32 lds_off[512];
    __attribute__((address_space(3))) static u32 lds_cur[512];
    __attribute__((address_space(3))) static u32 lds_toff[512];
    const u32 tid = LID_X();
    const u32 P = n_slots * n_tokens;
    const bool contig = (ids_nb0 == 4u) && (ids_nb1 == (u64)n_slots * 4u);
    const bool pow2_sl = (n_slots > 0u) && ((n_slots & (n_slots - 1u)) == 0u);
    const u32 sl_mask = n_slots - 1u;
    const u32 sl_sh = pow2_sl ? (u32)__builtin_ctz(n_slots) : 0u;
    for (u32 e = tid; e < n_experts; e += 256u) lds_cnt[e] = 0u;
    if (tid == 0u) { meta[0] = 0u; meta[1] = 0u; meta[2] = 0u; }
    BARRIER();
    if (contig) {
        const __attribute__((address_space(1))) i32 * idp = (const __attribute__((address_space(1))) i32 *)ids;
        for (u32 p = tid; p < P; p += 256u) {
            i32 e = idp[p];
            if (e >= 0 && (u32)e < n_experts) {
                __atomic_fetch_add(&lds_cnt[(u32)e], 1u, __ATOMIC_RELAXED);
            } else {
                meta[1] = 1u;
            }
        }
    } else {
        for (u32 p = tid; p < P; p += 256u) {
            u32 tok  = pow2_sl ? (p >> sl_sh) : (p / n_slots);
            u32 slot = pow2_sl ? (p & sl_mask) : (p - tok * n_slots);
            i32 e = *(const __attribute__((address_space(1))) i32 *)(ids + (u64)slot * ids_nb0 + (u64)tok * ids_nb1);
            if (e >= 0 && (u32)e < n_experts) {
                __atomic_fetch_add(&lds_cnt[(u32)e], 1u, __ATOMIC_RELAXED);
            } else {
                meta[1] = 1u;
            }
        }
    }
    BARRIER();
    {
        // Parallel 256-thread prefix sum over n_experts <= 512 (replaces serial tid==0 loop!)
        const bool pow2_bn = (tile_bn > 0u) && ((tile_bn & (tile_bn - 1u)) == 0u);
        const u32 bn_sh = pow2_bn ? (u32)__builtin_ctz(tile_bn) : 0u;
        const u32 wid = tid >> 5, lane = tid & 31u;
        __attribute__((address_space(3))) static u32 lds_wc[8];
        __attribute__((address_space(3))) static u32 lds_wt[8];
        u32 e0 = tid * 2u, e1 = e0 + 1u;
        u32 c0 = (e0 < n_experts) ? lds_cnt[e0] : 0u;
        u32 c1 = (e1 < n_experts) ? lds_cnt[e1] : 0u;
        u32 t0 = (e0 < n_experts && c0 > 0u) ? (pow2_bn ? ((c0 + tile_bn - 1u) >> bn_sh) : ((c0 + tile_bn - 1u) / tile_bn)) : 0u;
        u32 t1 = (e1 < n_experts && c1 > 0u) ? (pow2_bn ? ((c1 + tile_bn - 1u) >> bn_sh) : ((c1 + tile_bn - 1u) / tile_bn)) : 0u;
        u32 cp = c0 + c1, tp = t0 + t1;
        #pragma unroll
        for (u32 off = 1u; off < 32u; off <<= 1) {
            u32 pc = (u32)__builtin_amdgcn_ds_bpermute((int)((lane >= off ? lane - off : 0u) * 4u), (int)cp);
            u32 pt = (u32)__builtin_amdgcn_ds_bpermute((int)((lane >= off ? lane - off : 0u) * 4u), (int)tp);
            if (lane >= off) { cp += pc; tp += pt; }
        }
        if (lane == 31u) { lds_wc[wid] = cp; lds_wt[wid] = tp; }
        BARRIER();
        u32 wbase_c = 0u, wbase_t = 0u;
        #pragma unroll
        for (u32 w = 0u; w < 8u; ++w) {
            if (w < wid) { wbase_c += lds_wc[w]; wbase_t += lds_wt[w]; }
        }
        u32 base_c = wbase_c + (cp - (c0 + c1));
        u32 base_t = wbase_t + (tp - (t0 + t1));
        if (e0 < n_experts) { lds_off[e0] = base_c; lds_cur[e0] = base_c; lds_toff[e0] = base_t; }
        if (e1 < n_experts) { lds_off[e1] = base_c + c0; lds_cur[e1] = base_c + c0; lds_toff[e1] = base_t + t0; }
        if (tid == 255u) { meta[0] = wbase_t + tp; meta[2] = wbase_c + cp; }
    }
    BARRIER();
    if (contig) {
        const __attribute__((address_space(1))) i32 * idp = (const __attribute__((address_space(1))) i32 *)ids;
        for (u32 p = tid; p < P; p += 256u) {
            i32 e = idp[p];
            if (e >= 0 && (u32)e < n_experts) {
                u32 tok  = pow2_sl ? (p >> sl_sh) : (p / n_slots);
                u32 slot = pow2_sl ? (p & sl_mask) : (p - tok * n_slots);
                u32 pos = __atomic_fetch_add(&lds_cur[(u32)e], 1u, __ATOMIC_RELAXED);
                sorted_pairs[pos] = (tok << 16) | (slot & 0xffffu);
                tok_pos[p] = pos;
            } else {
                tok_pos[p] = 0xffffffffu;
            }
        }
    } else {
        for (u32 p = tid; p < P; p += 256u) {
            u32 tok  = pow2_sl ? (p >> sl_sh) : (p / n_slots);
            u32 slot = pow2_sl ? (p & sl_mask) : (p - tok * n_slots);
            i32 e = *(const __attribute__((address_space(1))) i32 *)(ids + (u64)slot * ids_nb0 + (u64)tok * ids_nb1);
            if (e >= 0 && (u32)e < n_experts) {
                u32 pos = __atomic_fetch_add(&lds_cur[(u32)e], 1u, __ATOMIC_RELAXED);
                sorted_pairs[pos] = (tok << 16) | (slot & 0xffffu);
                tok_pos[p] = pos;
            } else {
                tok_pos[p] = 0xffffffffu;
            }
        }
    }
    for (u32 e = tid; e < n_experts; e += 256u) {
        u32 c = lds_cnt[e];
        u32 off = lds_off[e];
        u32 toff = lds_toff[e];
        u32 nt = (c + tile_bn - 1u) / tile_bn;
        for (u32 t = 0u; t < nt; ++t) {
            u32 st = t * tile_bn;
            u32 len = (c - st > tile_bn) ? tile_bn : (c - st);
            u32 idx3 = (toff + t) * 3u;
            tile_desc[idx3 + 0u] = e;
            tile_desc[idx3 + 1u] = off + st;
            tile_desc[idx3 + 2u] = len;
        }
    }
""", attrs="amdgpu_flat_work_group_size(256, 256)"))

    # 7. Unified MoE B-Packer: k_moe_pack_b_pad
    #    flags: bit0=SLC, bit1=NT, bit2=dst_bf16, bit3=unaligned_gather, bit4=scatter (b_ne1==1 token-order)
    #    When scatter (flags & 16u): pairs_or_tokpos = tok_pos, meta = nullptr, n_tokens_or_ne1 = n_tokens, n_slots_val = n_slots (b_nb1 unused)
    #    When gather  (!(flags & 16u)): pairs_or_tokpos = sorted_pairs, meta = meta, n_tokens_or_ne1 = b_ne1, n_slots_val = 0
    moe_pack_body = f"""    const bool dst_bf = (flags & 4u) != 0u;
    const u32 tgt_code = dst_bf ? 2u : 1u;
    const u32 oth_code = dst_bf ? 1u : 2u;
    if (flags & 16u) {{
{WAVE_DECODE}
        const u32 tok = row;
        if (tok >= n_tokens_or_ne1) return;
        w8b_cptr_t sp = b + (u64)tok * b_nb2;
        const __attribute__((address_space(1))) u32 * tp = pairs_or_tokpos + (u64)tok * n_slots_val;
        if (k0 + 256u <= k) {{
            u32x4 packed;
            if (btype == tgt_code) {{
                w8b_cptr_t s0 = sp + (u64)k0 * 2u;
                if (flags & 1u) {{
                    __amdgpu_buffer_rsrc_t rs = w12_buf_rsrc_(s0, 512u);
                    packed = w12_ld_slc_b128_(rs, lane * 16u);
                }} else {{
                    packed = *(const __attribute__((address_space(1))) u32x4 *)(s0 + (u64)lane * 16u);
                }}
            }} else if (btype == 0u) {{
                f32x4 v0, v1;
                w8b_cptr_t s0 = sp + (u64)k0 * 4u;
                if (flags & 1u) {{
                    __amdgpu_buffer_rsrc_t rs = w12_buf_rsrc_(s0, 1024u);
                    v0 = w12_ld_slc_f32x4_(rs, lane * 16u);
                    v1 = w12_ld_slc_f32x4_(rs, 512u + lane * 16u);
                }} else {{
                    v0 = *(const __attribute__((address_space(1))) f32x4 *)(s0 + (u64)lane * 16u);
                    v1 = *(const __attribute__((address_space(1))) f32x4 *)(s0 + 512u + (u64)lane * 16u);
                }}
                u32 a0 = dst_bf ? pack_bf16x2_(v0[0], v0[1]) : pack_f16x2_(v0[0], v0[1]);
                u32 a1 = dst_bf ? pack_bf16x2_(v0[2], v0[3]) : pack_f16x2_(v0[2], v0[3]);
                u32 b0 = dst_bf ? pack_bf16x2_(v1[0], v1[1]) : pack_f16x2_(v1[0], v1[1]);
                u32 b1 = dst_bf ? pack_bf16x2_(v1[2], v1[3]) : pack_f16x2_(v1[2], v1[3]);
                const u32 p_even = (lane & 15u) * 2u;
                const u32 p_odd  = p_even + 1u;
                u32 ea0 = shfl_u32_(a0, p_even), ea1 = shfl_u32_(a1, p_even);
                u32 oa0 = shfl_u32_(a0, p_odd),  oa1 = shfl_u32_(a1, p_odd);
                u32 eb0 = shfl_u32_(b0, p_even), eb1 = shfl_u32_(b1, p_even);
                u32 ob0 = shfl_u32_(b0, p_odd),  ob1 = shfl_u32_(b1, p_odd);
                packed = (lane < 16u) ? (u32x4){{ea0, ea1, oa0, oa1}} : (u32x4){{eb0, eb1, ob0, ob1}};
            }} else {{
                w8b_cptr_t s0 = sp + (u64)k0 * 2u;
                u32x4 r0;
                if (flags & 1u) {{
                    __amdgpu_buffer_rsrc_t rs = w12_buf_rsrc_(s0, 512u);
                    r0 = w12_ld_slc_b128_(rs, lane * 16u);
                }} else {{
                    r0 = *(const __attribute__((address_space(1))) u32x4 *)(s0 + (u64)lane * 16u);
                }}
                packed = dst_bf ? (u32x4){{
                    pack_bf16x2_(fp16_to_f32((u16)r0[0]), fp16_to_f32((u16)(r0[0] >> 16))),
                    pack_bf16x2_(fp16_to_f32((u16)r0[1]), fp16_to_f32((u16)(r0[1] >> 16))),
                    pack_bf16x2_(fp16_to_f32((u16)r0[2]), fp16_to_f32((u16)(r0[2] >> 16))),
                    pack_bf16x2_(fp16_to_f32((u16)r0[3]), fp16_to_f32((u16)(r0[3] >> 16)))}}
                : (u32x4){{
                    pack_f16x2_(bf16_to_f32((u16)r0[0]), bf16_to_f32((u16)(r0[0] >> 16))),
                    pack_f16x2_(bf16_to_f32((u16)r0[1]), bf16_to_f32((u16)(r0[1] >> 16))),
                    pack_f16x2_(bf16_to_f32((u16)r0[2]), bf16_to_f32((u16)(r0[2] >> 16))),
                    pack_f16x2_(bf16_to_f32((u16)r0[3]), bf16_to_f32((u16)(r0[3] >> 16)))}};
            }}
            const u64 k_off_b = (u64)k0 * 2u + (u64)lane * 16u;
            if (flags & 2u) {{
                for (u32 s = 0u; s < n_slots_val; ++s) {{
                    u32 pos = uni_u32_(tp[s]);
                    if (pos != 0xffffffffu) w12_st_nt_u32x4_(packed, b_pad + (u64)pos * d_nb1 + k_off_b);
                }}
            }} else {{
                for (u32 s = 0u; s < n_slots_val; ++s) {{
                    u32 pos = uni_u32_(tp[s]);
                    if (pos != 0xffffffffu) *(__attribute__((address_space(1))) u32x4 *)(b_pad + (u64)pos * d_nb1 + k_off_b) = packed;
                }}
            }}
        }} else {{
            const u32 rem = k_pad - k0;
            u32 p0 = 0u, p1 = 0u, p2 = 0u, p3 = 0u;
            if (rem > 0u) {{ const u32 c0 = k0 + lane * 2u; float f0 = (c0 < k) ? w12_load_f32_(sp, c0, btype) : 0.0f; float f1 = (c0 + 1u < k) ? w12_load_f32_(sp, c0 + 1u, btype) : 0.0f; p0 = dst_bf ? pack_bf16x2_(f0, f1) : pack_f16x2_(f0, f1); }}
            if (rem > 64u) {{ const u32 c0 = k0 + 64u + lane * 2u; float f0 = (c0 < k) ? w12_load_f32_(sp, c0, btype) : 0.0f; float f1 = (c0 + 1u < k) ? w12_load_f32_(sp, c0 + 1u, btype) : 0.0f; p1 = dst_bf ? pack_bf16x2_(f0, f1) : pack_f16x2_(f0, f1); }}
            if (rem > 128u) {{ const u32 c0 = k0 + 128u + lane * 2u; float f0 = (c0 < k) ? w12_load_f32_(sp, c0, btype) : 0.0f; float f1 = (c0 + 1u < k) ? w12_load_f32_(sp, c0 + 1u, btype) : 0.0f; p2 = dst_bf ? pack_bf16x2_(f0, f1) : pack_f16x2_(f0, f1); }}
            if (rem > 192u) {{ const u32 c0 = k0 + 192u + lane * 2u; float f0 = (c0 < k) ? w12_load_f32_(sp, c0, btype) : 0.0f; float f1 = (c0 + 1u < k) ? w12_load_f32_(sp, c0 + 1u, btype) : 0.0f; p3 = dst_bf ? pack_bf16x2_(f0, f1) : pack_f16x2_(f0, f1); }}
            const u64 k_off_b = (u64)k0 * 2u + (u64)lane * 4u;
            for (u32 s = 0u; s < n_slots_val; ++s) {{
                u32 pos = uni_u32_(tp[s]);
                if (pos != 0xffffffffu) {{
                    w8b_ptr_t dp = b_pad + (u64)pos * d_nb1 + k_off_b;
                    if (lane * 2u + 1u < rem)          *(__attribute__((address_space(1))) u32 *)(dp + 0u)   = p0;
                    if (64u  + lane * 2u + 1u < rem)   *(__attribute__((address_space(1))) u32 *)(dp + 128u) = p1;
                    if (128u + lane * 2u + 1u < rem)   *(__attribute__((address_space(1))) u32 *)(dp + 256u) = p2;
                    if (192u + lane * 2u + 1u < rem)   *(__attribute__((address_space(1))) u32 *)(dp + 384u) = p3;
                }}
            }}
        }}
        return;
    }}
    const u32 b_ne1 = n_tokens_or_ne1;
    if (flags & 8u) {{
        const u32 col8 = WG_X() * 32u + (LID_X() & 31u);
        const u32 pos  = WG_Y() * 8u + (LID_X() >> 5);
        const u32 k0 = col8 * 8u;
        if (pos >= meta[2] || k0 >= k_pad) return;
        const u32 pair = pairs_or_tokpos[pos];
        const u32 slot = pair & 0xffffu;
        const u32 tok  = pair >> 16;
        const u32 bslot = slot % b_ne1;
        w8b_cptr_t sp = b + (u64)bslot * b_nb1 + (u64)tok * b_nb2;
        __attribute__((address_space(1))) u32x4 * dp = (__attribute__((address_space(1))) u32x4 *)(b_pad + (u64)pos * d_nb1 + (u64)k0 * 2u);
        if (btype == 0u && k0 + 8u <= k) {{
            f32x4 v0 = *(const __attribute__((address_space(1))) f32x4_u *)(sp + (u64)k0 * 4u);
            f32x4 v1 = *(const __attribute__((address_space(1))) f32x4_u *)(sp + (u64)(k0 + 4u) * 4u);
            *dp = dst_bf
                ? (u32x4){{pack_bf16x2_(v0[0],v0[1]), pack_bf16x2_(v0[2],v0[3]), pack_bf16x2_(v1[0],v1[1]), pack_bf16x2_(v1[2],v1[3])}}
                : (u32x4){{pack_f16x2_(v0[0],v0[1]),  pack_f16x2_(v0[2],v0[3]),  pack_f16x2_(v1[0],v1[1]),  pack_f16x2_(v1[2],v1[3])}};
        }} else if (btype == tgt_code && k0 + 8u <= k) {{
            *dp = *(const __attribute__((address_space(1))) u32x4_u *)(sp + (u64)k0 * 2u);
        }} else if (btype == oth_code && k0 + 8u <= k) {{
            u32x4 r0 = *(const __attribute__((address_space(1))) u32x4_u *)(sp + (u64)k0 * 2u);
            *dp = dst_bf ? (u32x4){{
                pack_bf16x2_(fp16_to_f32((u16)r0[0]), fp16_to_f32((u16)(r0[0]>>16))),
                pack_bf16x2_(fp16_to_f32((u16)r0[1]), fp16_to_f32((u16)(r0[1]>>16))),
                pack_bf16x2_(fp16_to_f32((u16)r0[2]), fp16_to_f32((u16)(r0[2]>>16))),
                pack_bf16x2_(fp16_to_f32((u16)r0[3]), fp16_to_f32((u16)(r0[3]>>16)))}}
            : (u32x4){{
                pack_f16x2_(bf16_to_f32((u16)r0[0]), bf16_to_f32((u16)(r0[0]>>16))),
                pack_f16x2_(bf16_to_f32((u16)r0[1]), bf16_to_f32((u16)(r0[1]>>16))),
                pack_f16x2_(bf16_to_f32((u16)r0[2]), bf16_to_f32((u16)(r0[2]>>16))),
                pack_f16x2_(bf16_to_f32((u16)r0[3]), bf16_to_f32((u16)(r0[3]>>16)))}};
        }} else {{
            float f[8];
            #pragma unroll
            for (u32 j = 0u; j < 8u; ++j) f[j] = (k0 + j < k) ? w12_load_f32_(sp, k0 + j, btype) : 0.0f;
            *dp = dst_bf
                ? (u32x4){{pack_bf16x2_(f[0],f[1]), pack_bf16x2_(f[2],f[3]), pack_bf16x2_(f[4],f[5]), pack_bf16x2_(f[6],f[7])}}
                : (u32x4){{pack_f16x2_(f[0],f[1]),  pack_f16x2_(f[2],f[3]),  pack_f16x2_(f[4],f[5]),  pack_f16x2_(f[6],f[7])}};
        }}
        return;
    }}
{WAVE_DECODE}
    const u32 pos = row;
    if (pos >= uni_u32_(meta[2])) return;
    const u32 pair  = uni_u32_(pairs_or_tokpos[pos]);
    const u32 slot  = pair & 0xffffu;
    const u32 tok   = pair >> 16;
    const u32 bslot = (b_ne1 == 1u) ? 0u : (((b_ne1 & (b_ne1 - 1u)) == 0u) ? (slot & (b_ne1 - 1u)) : (slot % b_ne1));
    w8b_cptr_t sp = b     + (u64)bslot * b_nb1 + (u64)tok * b_nb2;
    w8b_ptr_t  dp = b_pad + (u64)pos * d_nb1;
    const bool use_slc = (uni_u32_(flags & 1u) != 0u);
    const bool use_nt  = (uni_u32_(flags & 2u) != 0u);
    if (k0 + 256u <= k && btype == 0u) {{
        f32x4 v0, v1;
        w8b_cptr_t s0 = sp + (u64)k0 * 4u;
        if (use_slc) {{
            __amdgpu_buffer_rsrc_t rs = w12_buf_rsrc_(s0, 1024u);
            v0 = w12_ld_slc_f32x4_(rs, lane * 16u);
            v1 = w12_ld_slc_f32x4_(rs, 512u + lane * 16u);
        }} else {{
            v0 = *(const __attribute__((address_space(1))) f32x4 *)(s0 + (u64)lane * 16u);
            v1 = *(const __attribute__((address_space(1))) f32x4 *)(s0 + 512u + (u64)lane * 16u);
        }}
        u64 h0, h1;
        if (dst_bf) {{
            h0 = (u64)pack_bf16x2_(v0[0], v0[1]) | ((u64)pack_bf16x2_(v0[2], v0[3]) << 32);
            h1 = (u64)pack_bf16x2_(v1[0], v1[1]) | ((u64)pack_bf16x2_(v1[2], v1[3]) << 32);
        }} else {{
            h0 = (u64)pack_f16x2_(v0[0], v0[1])  | ((u64)pack_f16x2_(v0[2], v0[3])  << 32);
            h1 = (u64)pack_f16x2_(v1[0], v1[1])  | ((u64)pack_f16x2_(v1[2], v1[3])  << 32);
        }}
        w8b_ptr_t d0 = dp + (u64)k0 * 2u;
        if (use_nt) {{
            w12_st_nt_u64_(h0, d0 + (u64)lane * 8u);
            w12_st_nt_u64_(h1, d0 + 256u + (u64)lane * 8u);
        }} else {{
            *(__attribute__((address_space(1))) u64 *)(d0 + (u64)lane * 8u) = h0;
            *(__attribute__((address_space(1))) u64 *)(d0 + 256u + (u64)lane * 8u) = h1;
        }}
    }} else if (k0 + 256u <= k && btype == tgt_code) {{
        w8b_cptr_t s0 = sp + (u64)k0 * 2u;
        u32x4 r0;
        if (use_slc) {{
            __amdgpu_buffer_rsrc_t rs = w12_buf_rsrc_(s0, 512u);
            r0 = w12_ld_slc_b128_(rs, lane * 16u);
        }} else {{
            r0 = *(const __attribute__((address_space(1))) u32x4 *)(s0 + (u64)lane * 16u);
        }}
        w8b_ptr_t d0 = dp + (u64)k0 * 2u + (u64)lane * 16u;
        if (use_nt) w12_st_nt_u32x4_(r0, d0);
        else *(__attribute__((address_space(1))) u32x4 *)d0 = r0;
    }} else if (k0 + 256u <= k && btype == oth_code) {{
        w8b_cptr_t s0 = sp + (u64)k0 * 2u;
        u32x4 r0;
        if (use_slc) {{
            __amdgpu_buffer_rsrc_t rs = w12_buf_rsrc_(s0, 512u);
            r0 = w12_ld_slc_b128_(rs, lane * 16u);
        }} else {{
            r0 = *(const __attribute__((address_space(1))) u32x4 *)(s0 + (u64)lane * 16u);
        }}
        u32x4 cv = dst_bf ? (u32x4){{
            pack_bf16x2_(fp16_to_f32((u16)r0[0]), fp16_to_f32((u16)(r0[0] >> 16))),
            pack_bf16x2_(fp16_to_f32((u16)r0[1]), fp16_to_f32((u16)(r0[1] >> 16))),
            pack_bf16x2_(fp16_to_f32((u16)r0[2]), fp16_to_f32((u16)(r0[2] >> 16))),
            pack_bf16x2_(fp16_to_f32((u16)r0[3]), fp16_to_f32((u16)(r0[3] >> 16)))}}
        : (u32x4){{
            pack_f16x2_(bf16_to_f32((u16)r0[0]), bf16_to_f32((u16)(r0[0] >> 16))),
            pack_f16x2_(bf16_to_f32((u16)r0[1]), bf16_to_f32((u16)(r0[1] >> 16))),
            pack_f16x2_(bf16_to_f32((u16)r0[2]), bf16_to_f32((u16)(r0[2] >> 16))),
            pack_f16x2_(bf16_to_f32((u16)r0[3]), bf16_to_f32((u16)(r0[3] >> 16)))}};
        w8b_ptr_t d0 = dp + (u64)k0 * 2u + (u64)lane * 16u;
        if (use_nt) w12_st_nt_u32x4_(cv, d0);
        else *(__attribute__((address_space(1))) u32x4 *)d0 = cv;
    }} else {{
        const u32 rem = k_pad - k0;
        #pragma unroll
        for (u32 sub = 0u; sub < 256u; sub += 64u) {{
            if (sub < rem) {{
                const u32 c0 = k0 + sub + lane * 2u;
                if (c0 + 1u < k_pad) {{
                    float f0 = (c0 < k) ? w12_load_f32_(sp, c0, btype) : 0.0f;
                    float f1 = (c0 + 1u < k) ? w12_load_f32_(sp, c0 + 1u, btype) : 0.0f;
                    *(__attribute__((address_space(1))) u32 *)(dp + (u64)c0 * 2u) = dst_bf ? pack_bf16x2_(f0, f1) : pack_f16x2_(f0, f1);
                }}
            }}
        }}
    }}
"""
    out.append(emit_kernel("k_moe_pack_b_pad",
        ["w8b_cptr_t b",
         "const __attribute__((address_space(1))) u32 * pairs_or_tokpos",
         "const __attribute__((address_space(1))) u32 * meta",
         "w8b_ptr_t b_pad",
         "u32 n_tokens_or_ne1", "u32 n_slots_val", "u32 k", "u32 k_pad", "u32 btype",
         "u64 b_nb1", "u64 b_nb2", "u64 d_nb1", "u32 flags"], moe_pack_body, attrs=occ_w12))
    return out

# === WAVE-13B UNIVERSAL FLASH ATTENTION D > 256 (D <= 512) KERNELS END ===
