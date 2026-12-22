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

static inline i16x16 wmma_lds_load_i16x16_bk64_s_(const __attribute__((address_space(3))) f16 * base, u32 r, u32 ks) {{
    const u32 sw = r & 7u;
    const u32 c0 = (ks >> 3) ^ sw;
    const u32 c1 = ((ks >> 3) + 1u) ^ sw;
    u32x4 lo = *(const __attribute__((address_space(3))) u32x4 *)(base + r * 64u + c0 * 8u);
    u32x4 hi = *(const __attribute__((address_space(3))) u32x4 *)(base + r * 64u + c1 * 8u);
    union {{ u32 u[8]; i16x16 v; }} res;
    res.u[0] = lo[0]; res.u[1] = lo[1]; res.u[2] = lo[2]; res.u[3] = lo[3];
    res.u[4] = hi[0]; res.u[5] = hi[1]; res.u[6] = hi[2]; res.u[7] = hi[3];
    return res.v;
}}
""")

    # Fast 128-bit vectorized F32 -> padded F16 B-packer (keeps B 100% inside Strix Halo 32MB MALL!)
    # Post-multiply output C[n, m, b2, b3] by broadcastable scale_a (unlocks 30x WMMA on nvfp4/f8_e4m3!)
    out.append(emit_kernel("k_post_scale_a_f32",
        ["u8 * c", "const u8 * sa",
         "u32 n", "u32 m", "u32 batch2", "u32 batch3",
         "u32 sa_ne0", "u32 sa_ne1", "u32 sa_ne2", "u32 sa_ne3",
         "u64 c_nb0", "u64 c_nb1", "u64 c_nb2", "u64 c_nb3",
         "u64 sa_nb0", "u64 sa_nb1", "u64 sa_nb2", "u64 sa_nb3"], r"""
    const u64 idx = (u64) WG_X() * 256u + LID_X();
    const u64 total = (u64) n * m * batch2 * batch3;
    if (idx >= total) return;
    u64 t = idx;
    u32 i0 = (u32)(t % n); t /= n;
    u32 i1 = (u32)(t % m); t /= m;
    u32 b2 = (u32)(t % batch2);
    u32 b3 = (u32)(t / batch2);
    u64 soff = (u64)(i0 % sa_ne0) * sa_nb0 + (u64)(i1 % sa_ne1) * sa_nb1
             + (u64)(b2 % sa_ne2) * sa_nb2 + (u64)(b3 % sa_ne3) * sa_nb3;
    u64 coff = (u64)i0 * c_nb0 + (u64)i1 * c_nb1 + (u64)b2 * c_nb2 + (u64)b3 * c_nb3;
    float * cp = (float *)(c + coff);
    *cp *= *(const float *)(sa + soff);
"""))

    # CONV_TRANSPOSE_1D -> WMMA packers + scatter (20-30x faster!)
    # A_f16[N_g = cout*s0, K_g = cin*P] where row = oc*s0 + r, col = p*cin + ic
    out.append(emit_kernel("k_ct1d_pack_a_f16",
        ["const u8 * ker", "u8 * dst", "u32 ktype", "u32 K", "u32 cout", "u32 cin", "u32 s0", "u32 P", "u32 k_stride",
         "u64 k_nb0", "u64 k_nb1", "u64 k_nb2"], r"""
    const u32 col = WG_X() * 256u + LID_X();
    const u32 row = WG_Y();
    const u32 K_g = cin * P;
    if (row >= cout * s0 || col >= k_stride) return;
    f16 v = (f16) 0.0f;
    if (col < K_g) {
        u32 oc = row / s0;
        u32 r  = row - oc * s0;
        u32 p  = col / cin;
        u32 ic = col - p * cin;
        u32 kp = p * s0 + r;
        if (kp < K) {
            const u8 * ptr = ker + (u64)kp * k_nb0 + (u64)oc * k_nb1 + (u64)ic * k_nb2;
            float fv = (ktype == 0u) ? *(const float *)ptr : fp16_to_f32(*(const u16 *)ptr);
            v = (f16) fv;
        }
    }
    ((f16 *)(dst + (u64)row * k_stride * 2u))[col] = v;
"""))
    # B_f16[M_g = t_max, K_g = cin*P] where row = t, col = p*cin + ic -> src[t - p, ic]
    out.append(emit_kernel("k_ct1d_pack_b_f16",
        ["const u8 * src", "u8 * dst", "u32 L", "u32 cin", "u32 P", "u32 t_max", "u32 k_stride",
         "u64 s_nb0", "u64 s_nb1"], r"""
    const u32 col = WG_X() * 256u + LID_X();
    const u32 t   = WG_Y();
    const u32 K_g = cin * P;
    if (t >= t_max || col >= k_stride) return;
    f16 v = (f16) 0.0f;
    if (col < K_g) {
        u32 p  = col / cin;
        u32 ic = col - p * cin;
        i32 ts = (i32)t - (i32)p;
        if (ts >= 0 && ts < (i32) L) {
            v = (f16)(*(const float *)(src + (u64)(u32)ts * s_nb0 + (u64)ic * s_nb1));
        }
    }
    ((f16 *)(dst + (u64)t * k_stride * 2u))[col] = v;
"""))
    # Unpack C_tmp[cout*s0, t_max] -> dst[lout, cout]: dst[t*s0 + r, oc] = C_tmp[oc*s0 + r, t]
    out.append(emit_kernel("k_ct1d_unpack_f32",
        ["const float * c_tmp", "u8 * dst", "u32 cout", "u32 s0", "u32 lout", "u64 d_nb1"], r"""
    const u32 o  = WG_X() * 256u + LID_X();
    const u32 oc = WG_Y();
    if (o >= lout || oc >= cout) return;
    const u32 t = o / s0;
    const u32 r = o - t * s0;
    const u32 N_g = cout * s0;
    *(float *)(dst + (u64)o * 4u + (u64)oc * d_nb1) = c_tmp[(u64)t * N_g + (u64)oc * s0 + r];
"""))

    out.append(emit_kernel("k_pack_b_any_to_f16_pad",
        ["const u8 * b", "u8 * b_pad",
         "u32 btype", "u32 m", "u32 k", "u32 k_pad", "u32 batch2", "u32 batch3",
         "u64 s_nb1", "u64 s_nb2", "u64 s_nb3",
         "u64 d_nb1", "u64 d_nb2", "u64 d_nb3"], r"""
    const u32 col8 = WG_X() * 32u + (LID_X() & 31u);
    const u32 row  = WG_Y() * 8u + (LID_X() >> 5);
    const u32 bz   = WG_Z();
    const u32 k0   = col8 * 8u;
    if (row >= m || k0 >= k_pad) return;
    const u32 b2 = (bz == 0u) ? 0u : (bz % batch2);
    const u32 b3 = (bz == 0u) ? 0u : (bz / batch2);
    const u8 * sp = b + (u64)b2 * s_nb2 + (u64)b3 * s_nb3 + (u64)row * s_nb1;
    u32x4 * dp = (u32x4 *)(b_pad + (u64)b2 * d_nb2 + (u64)b3 * d_nb3 + (u64)row * d_nb1 + (u64)k0 * 2u);
    if (btype == 1u && k0 + 8u <= k) {
        *dp = *(const u32x4_u *)(sp + (u64)k0 * 2u);
    } else if (btype == 2u && k0 + 8u <= k) {
        u32x4 r0 = *(const u32x4_u *)(sp + (u64)k0 * 2u);
        *dp = (u32x4){
            pack_f16x2_(bf16_to_f32((u16)r0[0]), bf16_to_f32((u16)(r0[0]>>16))),
            pack_f16x2_(bf16_to_f32((u16)r0[1]), bf16_to_f32((u16)(r0[1]>>16))),
            pack_f16x2_(bf16_to_f32((u16)r0[2]), bf16_to_f32((u16)(r0[2]>>16))),
            pack_f16x2_(bf16_to_f32((u16)r0[3]), bf16_to_f32((u16)(r0[3]>>16)))};
    } else {
        float f[8];
        #pragma unroll
        for (u32 j = 0u; j < 8u; ++j) {
            f[j] = (k0 + j < k) ? load_float_type(sp, (u64)(k0 + j) * ((btype == 0u) ? 4u : 2u), btype) : 0.0f;
        }
        *dp = (u32x4){pack_f16x2_(f[0],f[1]), pack_f16x2_(f[2],f[3]),
                      pack_f16x2_(f[4],f[5]), pack_f16x2_(f[6],f[7])};
    }
"""))
    out.append(emit_kernel("k_moe_gather_b_bf16_pad",
        ["const u8 * b", "const u32 * sorted_pairs", "const u32 * meta", "u8 * b_pad",
         "u32 k", "u32 k_pad", "u32 b_ne1", "u32 btype",
         "u64 b_nb1", "u64 b_nb2", "u64 d_nb1"], r"""
    const u32 col8 = WG_X() * 32u + (LID_X() & 31u);
    const u32 pos  = WG_Y() * 8u + (LID_X() >> 5);
    const u32 k0 = col8 * 8u;
    if (pos >= meta[2] || k0 >= k_pad) return;
    const u32 pair = sorted_pairs[pos];
    const u32 slot = pair & 0xffffu;
    const u32 tok  = pair >> 16;
    const u32 bslot = slot % b_ne1;
    const u8 * sp = b + (u64)bslot * b_nb1 + (u64)tok * b_nb2;
    u32x4 * dp = (u32x4 *)(b_pad + (u64)pos * d_nb1 + (u64)k0 * 2u);
    if (btype == 0u && k0 + 8u <= k) {
        const float * fp = (const float *) sp;
        f32x4 v0 = *(const f32x4_u *)(fp + k0);
        f32x4 v1 = *(const f32x4_u *)(fp + k0 + 4u);
        *dp = (u32x4){pack_bf16x2_(v0[0],v0[1]), pack_bf16x2_(v0[2],v0[3]),
                      pack_bf16x2_(v1[0],v1[1]), pack_bf16x2_(v1[2],v1[3])};
    } else if (btype == 2u && k0 + 8u <= k) {
        *dp = *(const u32x4_u *)(sp + (u64)k0 * 2u);
    } else if (btype == 1u && k0 + 8u <= k) {
        u32x4 r0 = *(const u32x4_u *)(sp + (u64)k0 * 2u);
        *dp = (u32x4){
            pack_bf16x2_(fp16_to_f32((u16)r0[0]), fp16_to_f32((u16)(r0[0]>>16))),
            pack_bf16x2_(fp16_to_f32((u16)r0[1]), fp16_to_f32((u16)(r0[1]>>16))),
            pack_bf16x2_(fp16_to_f32((u16)r0[2]), fp16_to_f32((u16)(r0[2]>>16))),
            pack_bf16x2_(fp16_to_f32((u16)r0[3]), fp16_to_f32((u16)(r0[3]>>16)))};
    } else {
        float f[8];
        #pragma unroll
        for (u32 j = 0u; j < 8u; ++j) {
            f[j] = (k0 + j < k) ? load_float_type(sp, (u64)(k0 + j) * ((btype == 0u) ? 4u : 2u), btype) : 0.0f;
        }
        *dp = (u32x4){pack_bf16x2_(f[0],f[1]), pack_bf16x2_(f[2],f[3]),
                      pack_bf16x2_(f[4],f[5]), pack_bf16x2_(f[6],f[7])};
    }
"""))
    out.append(emit_kernel("k_pack_b_any_to_bf16_pad",
        ["const u8 * b", "u8 * b_pad",
         "u32 btype", "u32 m", "u32 k", "u32 k_pad", "u32 batch2", "u32 batch3",
         "u64 s_nb1", "u64 s_nb2", "u64 s_nb3",
         "u64 d_nb1", "u64 d_nb2", "u64 d_nb3"], r"""
    const u32 col8 = WG_X() * 32u + (LID_X() & 31u);
    const u32 row  = WG_Y() * 8u + (LID_X() >> 5);
    const u32 bz   = WG_Z();
    const u32 k0   = col8 * 8u;
    if (row >= m || k0 >= k_pad) return;
    const u32 b2 = (bz == 0u) ? 0u : (bz % batch2);
    const u32 b3 = (bz == 0u) ? 0u : (bz / batch2);
    const u8 * sp = b + (u64)b2 * s_nb2 + (u64)b3 * s_nb3 + (u64)row * s_nb1;
    u32x4 * dp = (u32x4 *)(b_pad + (u64)b2 * d_nb2 + (u64)b3 * d_nb3 + (u64)row * d_nb1 + (u64)k0 * 2u);
    if (btype == 2u && k0 + 8u <= k) {
        *dp = *(const u32x4_u *)(sp + (u64)k0 * 2u);
    } else if (btype == 1u && k0 + 8u <= k) {
        u32x4 r0 = *(const u32x4_u *)(sp + (u64)k0 * 2u);
        *dp = (u32x4){
            pack_bf16x2_(fp16_to_f32((u16)r0[0]), fp16_to_f32((u16)(r0[0]>>16))),
            pack_bf16x2_(fp16_to_f32((u16)r0[1]), fp16_to_f32((u16)(r0[1]>>16))),
            pack_bf16x2_(fp16_to_f32((u16)r0[2]), fp16_to_f32((u16)(r0[2]>>16))),
            pack_bf16x2_(fp16_to_f32((u16)r0[3]), fp16_to_f32((u16)(r0[3]>>16)))};
    } else {
        float f[8];
        #pragma unroll
        for (u32 j = 0u; j < 8u; ++j) {
            f[j] = (k0 + j < k) ? load_float_type(sp, (u64)(k0 + j) * ((btype == 0u) ? 4u : 2u), btype) : 0.0f;
        }
        *dp = (u32x4){pack_bf16x2_(f[0],f[1]), pack_bf16x2_(f[2],f[3]),
                      pack_bf16x2_(f[4],f[5]), pack_bf16x2_(f[6],f[7])};
    }
"""))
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
            default: *dp = (u32x4){{0, 0, 0, 0}}; break;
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

    # Direct F32 B for sm (small batch m=2..23 -> avoids extra kernel launch!)
    def b_f32_pass_code(BN, stride_b, n_passes_b):
        decl = "f32x4 tmp_b0, tmp_b1;"
        def load_p(p, kb):
            if p >= n_passes_b:
                return ""
            return f"""
            {{
                const u32 tok = n_tile * {BN}u + sr0 + {p * stride_b}u;
                const u32 k0 = {kb} + g8 * 8u;
                if (b_inb) {{
                    const float * bp = (const float *)(b_b + (u64) tok * b_nb1 + (u64) k0 * 4u);
                    tmp_b0 = *(const f32x4 *)bp;
                    tmp_b1 = *(const f32x4 *)(bp + 4u);
                }} else {{
                    const float * bp = (const float *)(b_b + (u64) tok * b_nb1);
                    tmp_b0 = (f32x4){{(tok<m&&k0+0u<k)?bp[k0+0u]:0.0f,(tok<m&&k0+1u<k)?bp[k0+1u]:0.0f,(tok<m&&k0+2u<k)?bp[k0+2u]:0.0f,(tok<m&&k0+3u<k)?bp[k0+3u]:0.0f}};
                    tmp_b1 = (f32x4){{(tok<m&&k0+4u<k)?bp[k0+4u]:0.0f,(tok<m&&k0+5u<k)?bp[k0+5u]:0.0f,(tok<m&&k0+6u<k)?bp[k0+6u]:0.0f,(tok<m&&k0+7u<k)?bp[k0+7u]:0.0f}};
                }}
            }}"""
        def pack_p(p, kb, dst_var, is_bf16=False):
            if p >= n_passes_b:
                return ""
            pfn = "pack_bf16x2_" if is_bf16 else "pack_f16x2_"
            return f"""
            {dst_var} = (u32x4){{
                {pfn}(tmp_b0[0], tmp_b0[1]), {pfn}(tmp_b0[2], tmp_b0[3]),
                {pfn}(tmp_b1[0], tmp_b1[1]), {pfn}(tmp_b1[2], tmp_b1[3])}};"""
        return decl, load_p, pack_p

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

    # --- High-Occupancy 4-WG/CU Double-Buffered BK=32 0-Bank-Conflict 64x64 WMMA (21 formats) ---
    # 16 KiB LDS (la[2*64*32] + lb[2*64*32]) -> 4 WGs/CU = 16 waves/CU, 2-half split load->WMMA->dequant!
    for tname in WMMA_TYPES:
        if tname in W14D_REPLACED_WMMA_TYPES:
            continue
        if tname == "f32":
            # Reverted to 8573481 BK=64 path (verified faster on qwen4_q8 pp512 than BK=32)
            a_decl_f32, a_load_f32, a_pack_f32 = a_pass_code("f32", 64, 16)
            b_decl_f32, b_load_f16_f32 = b_f16_pass_code(64, 16, 4)
            def wmma_slice_f32(ks_val):
                lines = [
                    f"            f16x16 fa0 = lds_load_f16x16_bk64_(lds_a, wm * 32u + 0u + lane_rc, {ks_val}u);",
                    f"            f16x16 fa1 = lds_load_f16x16_bk64_(lds_a, wm * 32u + 16u + lane_rc, {ks_val}u);",
                    f"            f16x16 fb_cur = lds_load_f16x16_bk64_(lds_b, wn * 32u + lane_rc, {ks_val}u);",
                    f"            f16x16 fb_nxt_0 = lds_load_f16x16_bk64_(lds_b, wn * 32u + 16u + lane_rc, {ks_val}u);",
                    "            __builtin_amdgcn_s_setprio(1);",
                    "            acc_0_0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fb_cur, fa0, acc_0_0);",
                    "            acc_0_1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fb_cur, fa1, acc_0_1);",
                    "            __builtin_amdgcn_s_setprio(0);",
                    "            fb_cur = fb_nxt_0;",
                    "            __builtin_amdgcn_s_setprio(1);",
                    "            acc_1_0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fb_cur, fa0, acc_1_0);",
                    "            acc_1_1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fb_cur, fa1, acc_1_1);",
                    "            __builtin_amdgcn_s_setprio(0);",
                ]
                return "\n".join(lines)
            commit_a_f32 = "\n".join(
                f"            {{ u32 rl = sr0 + {p * 16}u; *(__attribute__((address_space(3))) u32x4 *)(lds_a + rl * 64u + (g8 ^ ((rl >> 1) & 7u)) * 8u) = pa{p}; }}"
                for p in range(4))
            commit_b_f32 = "\n".join(
                f"            {{ u32 rl = sr0 + {p * 16}u; *(__attribute__((address_space(3))) u32x4 *)(lds_b + rl * 64u + (g8 ^ ((rl >> 1) & 7u)) * 8u) = pb{p}; }}"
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
    const u32 wid = tid >> 5;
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
        koff64_expr = "((nk >= 32u) ? ((m_tile * 7u) & 31u) : ((nk >= 16u) ? ((m_tile * 7u) & 15u) : 0u))" if tname in ("f16", "bf16", "f32") else "0u"

        def slice64(buf_e, ks_v):
            c0 = f"(({ks_v // 8}u ^ sw_r) * 8u)"
            c1 = f"(({ks_v // 8 + 1}u ^ sw_r) * 8u)"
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
    const u32 wid = tid >> 5;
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
{slice64("0u", 0)}
{slice64("0u", 16)}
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
                    const u32 kt = kb_u >> 6, sub = (kb_u >> 5) & 1u, rl = row & 3u;
                    const u8 * tbase = a_rt_base{pass_idx} + (u64)kt * 272u;
                    f16 dh = *(const f16 *)(tbase + 256u + rl * 4u + sub * 2u);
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
                    const u32 kt = kb_u >> 6, sub = (kb_u >> 5) & 1u, rl = row & 3u;
                    const u8 * tbase = a_rt_base{pass_idx} + (u64)kt * 144u;
                    f16 dh = *(const f16 *)(tbase + 128u + rl * 4u + sub * 2u);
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
                    const u32 kt = kb_u >> 6, sub = (kb_u >> 5) & 1u, rl = row & 3u;
                    const u8 * tbase = a_rt_base{pass_idx} + (u64)kt * 192u;
                    u32x2 hdr = *(const u32x2 *)(tbase + 128u + rl * 16u + sub * 8u);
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
                    const u32 sb = kb_u >> 8, rl = row & 3u;
                    const u32 is = (kb_u >> 5) & 7u, chunk = is >> 1;
                    const u8 * tbase = a_rt_base{pass_idx} + (u64)sb * 576u;
                    u32x4 hdr = *(const u32x4 *)(tbase + 512u + rl * 16u);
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
                    const u32 sb = kb_u >> 8, rl = row & 3u;
                    const u32 sbi = (kb_u >> 5) & 7u, j = sbi >> 1, is_hi = sbi & 1u;
                    const u8 * tbase = a_rt_base{pass_idx} + (u64)sb * 704u;
                    u32x4 hdr = *(const u32x4 *)(tbase + 640u + rl * 16u);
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
                    u32x2 hv = *(const u32x2 *)(tbase + 512u + rl * 32u + qoff);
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
                    const u32 sb = kb_u >> 8, rl = row & 3u;
                    const u32 h = (kb_u >> 7) & 1u, q_idx = (kb_u >> 5) & 3u, l0 = g4 * 8u;
                    const u8 * tbase = a_rt_base{pass_idx} + (u64)sb * 840u;
                    f16 dsh = (*(const f16 *)(tbase + 832u + rl * 2u)) * (f16)((const i8 *)(tbase + 768u + rl * 16u))[((kb_u >> 4) & 14u) + (g4 >> 1)];
                    f16 m32 = dsh * (f16)(-32.0f);
                    f16x2 dshv = {{dsh, dsh}}, m32v = {{m32, m32}};
                    u32x2 qlv = *(const u32x2 *)(tbase + rl * 128u + h * 64u + ((q_idx & 1u) ? 32u : 0u) + l0);
                    u32x2 qhv = *(const u32x2 *)(tbase + 512u + rl * 64u + h * 32u + l0);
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
                    const u32 j = k0 & 255u;
                    if (j < 240u) {{
                        const u8 * qp; u32 p3;
                        if (j < 160u) {{ qp = bp + (j & 31u); p3 = pow3_(j >> 5); }}
                        else {{ u32 jj = j - 160u; qp = bp + 32u + (jj & 15u); p3 = pow3_(jj >> 4); }}
                        u32 w0 = *(const u32_u *)qp, w1 = *(const u32_u *)(qp + 4u);
                        #define TQ1_V_(B_) ((i8)(((((u32)((u8)((B_)*p3))*3u)>>8)) - 1))
                        {dst_var} = (u32x4){{
                            pack_f16_mul_i8_(dh, TQ1_V_(w0&255u), TQ1_V_((w0>>8)&255u)),
                            pack_f16_mul_i8_(dh, TQ1_V_((w0>>16)&255u), TQ1_V_(w0>>24)),
                            pack_f16_mul_i8_(dh, TQ1_V_(w1&255u), TQ1_V_((w1>>8)&255u)),
                            pack_f16_mul_i8_(dh, TQ1_V_((w1>>16)&255u), TQ1_V_(w1>>24))}};
                        #undef TQ1_V_
                    }} else {{
                        u32 w = *(const u32_u *)(bp + 48u);
                        u32 jj = j - 240u;
                        u32 p3a = pow3_(jj >> 2), p3b = pow3_((jj + 4u) >> 2);
                        #define TQ1_W_(B_,P_) ((i8)(((((u32)((u8)((B_)*(P_)))*3u)>>8)) - 1))
                        {dst_var} = (u32x4){{
                            pack_f16_mul_i8_(dh, TQ1_W_(w&255u, p3a), TQ1_W_((w>>8)&255u, p3a)),
                            pack_f16_mul_i8_(dh, TQ1_W_((w>>16)&255u, p3a), TQ1_W_(w>>24, p3a)),
                            pack_f16_mul_i8_(dh, TQ1_W_(w&255u, p3b), TQ1_W_((w>>8)&255u, p3b)),
                            pack_f16_mul_i8_(dh, TQ1_W_((w>>16)&255u, p3b), TQ1_W_(w>>24, p3b))}};
                        #undef TQ1_W_
                    }}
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

    # --- 128x256 dbA64_B32 (128B full-cache-line A loads + m_tile-only k_off) for pow2-strided F16/BF16 (e.g. PP512) ---
    for is_bf16, sfx in ((False, "f16"), (True, "bf16")):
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
        body_db64 = f"""
    __attribute__((address_space(3), aligned(16))) static f16 la[2 * 128 * 64];
    __attribute__((address_space(3), aligned(16))) static f16 lb0[256 * 32];
    __attribute__((address_space(3), aligned(16))) static f16 lb1[256 * 32];
    const u32 tid = LID_X(), wid = tid >> 5, lane = tid & 31u;
    const u32 sr8 = tid >> 3, g8 = tid & 7u;
    const u32 sr4 = tid >> 2, g4 = tid & 3u;
    const u32 s_off_a = sr8 * 64u + (g8 ^ ((sr8 >> 1) & 7u)) * 8u;
    const u32 s_off_b = sr4 * 32u + (g4 ^ ((sr4 >> 1) & 3u)) * 8u;
    const u32 wg = WG_X();
    const u32 m_tiles = (n + 127u) / 128u;
    const u32 grp_sz = (n_tiles <= 2u) ? 20u : ((n_tiles >= 4u) ? 8u : 16u);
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
    const u32 sw_a = (lane_rc >> 1) & 7u;
    const u32 sw_b = (lane_rc >> 1) & 3u;
    const bool m_full = (m_tile * 128u + 128u <= n);
    const bool n_full = (n_tile * 256u + 256u <= m);
{acc_init_128x256}
    const u32 nk = (k + 63u) >> 6;
    if (m_full && n_full && (k & 63u) == 0u && nk >= 2u && ((((u64)a_b | a_nb1 | (u64)b_b | b_nb1) & 15u) == 0u)) {{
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
    }}
{chr(10).join(stores_128x256)}
"""
        out.append(emit_kernel(f"k_wmma_128x256_dbA64_{sfx}", params_256, body_db64).replace(
            "__attribute__((amdgpu_kernel))",
            "__attribute__((amdgpu_kernel, amdgpu_flat_work_group_size(256, 256)))"))

    # f16/bf16 pruned (-2 kernels): unified into universal k_wmma_128x256_dbA64_{f16,bf16}!
    SOA_128x256_CFG = {
        "q8_0":  (6, 272),
        "q4_0":  (6, 144),
        "q5_1":  (6, 192),
        "mxfp4": (6, 136),
        "q4_k":  (8, 576),
        "q5_k":  (8, 704),
        "q6_k":  (8, 840),
    }
    DB256_PIPE_TYPES = ("f32", "q8_0", "q4_0", "q4_1", "q5_0", "q5_1", "q3_k", "q4_k", "q5_k", "q6_k", "mxfp4", "iq4_nl", "iq4_xs", "nvfp4", "tq1_0")
    DB256_DIRECT_A_TYPES = tuple(t for t in WMMA_TYPES if t not in ("f16", "bf16") and t not in DB256_PIPE_TYPES and t not in W14D_REPLACED_WMMA_TYPES)
    for tname in DB256_PIPE_TYPES + DB256_DIRECT_A_TYPES:
        direct_a = (tname in DB256_DIRECT_A_TYPES)
        soa_ok = (tname in SOA_128x256_CFG)
        nb1_v = "a_nb1_eff" if soa_ok else "a_nb1"
        if soa_ok:
            k_sh, tile_bytes = SOA_128x256_CFG[tname]
            soa_setup = f"""    const bool is_soa = (uni_u32_((u32)(a_nb1 >> 63)) != 0u);
    const u64 a_nb1_eff = a_nb1 & ~(1ULL << 63);
    const u64 a_rt_stride = (u64)(k >> {k_sh}) * {tile_bytes}ULL;
    const u8 * a_rt_base0 = a_b + (u64)((m_tile * 128u + sr0) >> 2) * a_rt_stride;
    const u8 * a_rt_base1 = a_rt_base0 + 16ULL * a_rt_stride;"""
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
            return f"""        {{
            const u32 kb0 = 0u;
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
        for (u32 ki = 0u; ki + 2u < nk; ki += 2u) {{
            {{
                const u32 kb1 = (ki + 1u) << 5;
{step_blk("la0", "lb0", "la1", "lb1", "kb1", sm)}
                BARRIER();
            }}
            {{
                const u32 kb2 = (ki + 2u) << 5;
{step_blk("la1", "lb1", "la0", "lb0", "kb2", sm)}
                BARRIER();
            }}
        }}
        {{
            const u32 kbl = (nk - 1u) << 5;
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
    const u32 wid = tid >> 5;
    const u32 lane = tid & 31u;
    const u32 sr0 = tid >> 2;
    const u32 g4 = tid & 3u;
    const u32 wg = WG_X();
    const u32 m_tiles = (n + 127u) / 128u;
    const u32 grp_sz = (n_tiles <= 2u) ? 20u : ((n_tiles >= 4u) ? 8u : 16u);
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


    # --- GPU-driven Expert-Grouped Strix Halo BK=64 WMMA MUL_MAT_ID ---
    out.append(emit_kernel("k_moe_gather_b_f16_pad",
        ["const u8 * b", "const u32 * sorted_pairs", "const u32 * meta", "u8 * b_pad",
         "u32 k", "u32 k_pad", "u32 b_ne1", "u32 btype",
         "u64 b_nb1", "u64 b_nb2", "u64 d_nb1"], r"""
    const u32 col8 = WG_X() * 32u + (LID_X() & 31u);
    const u32 pos  = WG_Y() * 8u + (LID_X() >> 5);
    const u32 k0 = col8 * 8u;
    if (pos >= meta[2] || k0 >= k_pad) return;
    const u32 pair = sorted_pairs[pos];
    const u32 slot = pair & 0xffffu;
    const u32 tok  = pair >> 16;
    const u32 bslot = slot % b_ne1;
    const u8 * sp = b + (u64)bslot * b_nb1 + (u64)tok * b_nb2;
    u32x4 * dp = (u32x4 *)(b_pad + (u64)pos * d_nb1 + (u64)k0 * 2u);
    if (btype == 0u && k0 + 8u <= k) {
        const float * fp = (const float *) sp;
        f32x4 v0 = *(const f32x4_u *)(fp + k0);
        f32x4 v1 = *(const f32x4_u *)(fp + k0 + 4u);
        *dp = (u32x4){pack_f16x2_(v0[0],v0[1]), pack_f16x2_(v0[2],v0[3]),
                      pack_f16x2_(v1[0],v1[1]), pack_f16x2_(v1[2],v1[3])};
    } else if (btype == 1u && k0 + 8u <= k) {
        *dp = *(const u32x4_u *)(sp + (u64)k0 * 2u);
    } else if (btype == 2u && k0 + 8u <= k) {
        u32x4 r0 = *(const u32x4_u *)(sp + (u64)k0 * 2u);
        *dp = (u32x4){
            pack_f16x2_(bf16_to_f32((u16)r0[0]), bf16_to_f32((u16)(r0[0]>>16))),
            pack_f16x2_(bf16_to_f32((u16)r0[1]), bf16_to_f32((u16)(r0[1]>>16))),
            pack_f16x2_(bf16_to_f32((u16)r0[2]), bf16_to_f32((u16)(r0[2]>>16))),
            pack_f16x2_(bf16_to_f32((u16)r0[3]), bf16_to_f32((u16)(r0[3]>>16)))};
    } else {
        float f[8];
        #pragma unroll
        for (u32 j = 0u; j < 8u; ++j) {
            f[j] = (k0 + j < k) ? load_float_type(sp, (u64)(k0 + j) * ((btype == 0u) ? 4u : 2u), btype) : 0.0f;
        }
        *dp = (u32x4){pack_f16x2_(f[0],f[1]), pack_f16x2_(f[2],f[3]),
                      pack_f16x2_(f[4],f[5]), pack_f16x2_(f[6],f[7])};
    }
"""))

    out.append(emit_kernel("k_moe_zero_neg",
        ["const u8 * ids", "const u32 * meta", "u8 * c",
         "u32 n", "u32 n_slots", "u32 n_tokens", "u32 n_experts",
         "u64 ids_nb0", "u64 ids_nb1", "u64 c_nb0", "u64 c_nb1", "u64 c_nb2"], r"""
    if (meta[1] == 0u) return;
    const u32 P = n_slots * n_tokens;
    for (u32 p = WG_X(); p < P; p += 80u) {
        const u32 slot = p % n_slots;
        const u32 tok  = p / n_slots;
        i32 e = *(const i32 *)(ids + (u64)slot * ids_nb0 + (u64)tok * ids_nb1);
        if (e < 0 || (u32)e >= n_experts) {
            for (u32 row = LID_X(); row < n; row += 256u) {
                *(float *)(c + (u64)row * c_nb0 + (u64)slot * c_nb1 + (u64)tok * c_nb2) = 0.0f;
            }
        }
    }
"""))

    moe_params = [
        "const u8 * as", "const u8 * b_pad", "u8 * c",
        "const u32 * meta", "const u32 * sorted_pairs", "const u32 * tile_desc",
        "const u8 * scale_as",
        "u32 n", "u32 k", "u32 m_tiles", "u32 sa_mode",
        "u64 a_nb1", "u64 a_nb2", "u64 b_nb1",
        "u64 c_nb0", "u64 c_nb1", "u64 c_nb2",
        "u64 sa_nb0", "u64 sa_nb1",
    ]
    # Multi-BN MoE WMMA: BN=16 (256e8u pp512, 10KB LDS!), BN=32 (128e8u, 12KB LDS!), BN=64 (dense MoE, 16KB LDS!)
    MOE64_EXCL = {
        "f8_e4m3", "iq1_m", "iq1_s", "iq2_s", "iq2_xs", "iq2_xxs", "iq3_s", "iq3_xxs",
        "iq4_nl", "iq4_xs", "mxfp4", "nvfp4", "ptq1_0", "q1_0", "q2_0", "q2_k",
        "q3_k", "q4_1", "q4_k", "q5_0", "q5_1", "q5_k", "q6_k", "tq1_0", "tq2_0",
    }
    MOE_CFGS = [
        ("64", 64, 64, 128, 2, 2, 2, 2, tuple(t for t in WMMA_TYPES if t not in MOE64_EXCL)),
    ]
    for mcfg, BM, BN, THREADS, WM_W, WN_W, TM_T, TN_T, mtypes in MOE_CFGS:
        stride_a = THREADS // 8  # 16 -> 4 passes
        stride_b = THREADS // 8  # 16
        n_passes_b = BN // 16    # 1, 2, or 4 passes!
        b_decl_m, b_load_m = b_f16_pass_code(BN, stride_b, n_passes_b)
        wm_e = f"wid & {WM_W - 1}u" if WM_W > 1 else "0u"
        wn_e = f"wid >> {WM_W.bit_length() - 1}" if WN_W > 1 else "0u"
        acc_init_m = [f"    f32x8 acc_{tn}_{tm} = {{0,0,0,0,0,0,0,0}};" for tn in range(TN_T) for tm in range(TM_T)]
        def wmma_slice_m(ks_val, is_bf16=False, la_nm="la_cur", lb_nm="lb_cur"):
            vt = "i16x16" if is_bf16 else "f16x16"
            lf = "wmma_lds_load_i16x16_bk64_s_" if is_bf16 else "lds_load_f16x16_bk64_s_"
            wi = "__builtin_amdgcn_wmma_f32_16x16x16_bf16_w32" if is_bf16 else "__builtin_amdgcn_wmma_f32_16x16x16_f16_w32"
            lines = []
            for tm in range(TM_T):
                lines.append(f"            {vt} fa{tm} = {lf}({la_nm}, wm * {TM_T*16}u + {tm*16}u + lane_rc, {ks_val}u);")
            lines.append(f"            {vt} fb_cur = {lf}({lb_nm}, wn * {TN_T*16}u + lane_rc, {ks_val}u);")
            for tn in range(TN_T):
                if tn + 1 < TN_T:
                    lines.append(f"            {vt} fb_nxt_{tn} = {lf}({lb_nm}, wn * {TN_T*16}u + {(tn+1)*16}u + lane_rc, {ks_val}u);")
                lines.append("            __builtin_amdgcn_s_setprio(1);")
                for tm in range(TM_T):
                    lines.append(f"            acc_{tn}_{tm} = {wi}(fb_cur, fa{tm}, acc_{tn}_{tm});")
                lines.append("            __builtin_amdgcn_s_setprio(0);")
                if tn + 1 < TN_T:
                    lines.append(f"            fb_cur = fb_nxt_{tn};")
            return "\n".join(lines)
        def commit_a_m_fn(la_nm):
            return "\n".join(
                f"            {{ u32 rl = sr0 + {p * stride_a}u; *(__attribute__((address_space(3))) u32x4 *)({la_nm} + rl * 64u + (g8 ^ (rl & 7u)) * 8u) = pa{p}; }}"
                for p in range(4))
        def commit_b_m_fn(lb_nm):
            return "\n".join(
                f"            {{ u32 rl = sr0 + {p * stride_b}u; *(__attribute__((address_space(3))) u32x4 *)({lb_nm} + rl * 64u + (g8 ^ (rl & 7u)) * 8u) = pb{p}; }}"
                for p in range(n_passes_b))
        pb_decl_m = ", ".join(f"pb{p}" for p in range(n_passes_b))
        stores_m = []
        for tn in range(TN_T):
            stores_m.append(f"    {{ const u32 tok_b = wn * {TN_T*16}u + {tn*16}u + lane_half;")
            for tm in range(TM_T):
                stores_m.append(f"      {{ const u32 row = m_tile * 64u + wm * {TM_T*16}u + {tm*16}u + lane_rc;")
                stores_m.append(f"        if (row < n) {{")
                stores_m.append(f"            float sa_val = 1.0f;")
                stores_m.append(f"            if (scale_as) {{")
                stores_m.append(f"                if (sa_mode == 1u) sa_val = *(const float *)scale_as;")
                stores_m.append(f"                else if (sa_mode == 2u) sa_val = *(const float *)(scale_as + (u64)exp_id * sa_nb0);")
                stores_m.append(f"                else sa_val = *(const float *)(scale_as + (u64)exp_id * sa_nb1 + (u64)row * sa_nb0);")
                stores_m.append(f"            }}")
                stores_m.append(f"            #pragma unroll")
                stores_m.append(f"            for (u32 ii = 0u; ii < 8u; ++ii) {{")
                stores_m.append(f"                u32 tok = tok_b + ii * 2u;")
                stores_m.append(f"                if (tok < m) {{")
                stores_m.append(f"                    u32 pair = sorted_pairs[t_start + tok];")
                stores_m.append(f"                    u32 sl = pair & 0xffffu; u32 tk = pair >> 16;")
                stores_m.append(f"                    *(float *)(c + (u64)row * c_nb0 + (u64)sl * c_nb1 + (u64)tk * c_nb2) = acc_{tn}_{tm}[ii] * sa_val;")
                stores_m.append(f"                }}")
                stores_m.append(f"            }}")
                stores_m.append(f"        }} }}")
            stores_m.append("    }")
        for tname in mtypes:
            a_decl_m, a_load_m, a_pack_m = a_pass_code(tname, BM, stride_a)
            pro_m = []
            for p in range(4):
                pro_m.append(a_load_m(p, "kbase0"))
                pro_m.append(a_pack_m(p, "kbase0", f"pa{p}"))
            for p in range(n_passes_b):
                pro_m.append(b_load_m(p, "kbase0", f"pb{p}"))
            inter_m = []
            for p in range(4):
                inter_m.append(a_load_m(p, "kbase_nxt"))
                if p < n_passes_b:
                    inter_m.append(b_load_m(p, "kbase_nxt", f"pb{p}"))
                inter_m.append(f"            {{\n{wmma_slice_m(p * 16, tname == "bf16")}\n            }}")
                inter_m.append(a_pack_m(p, "kbase_nxt", f"pa{p}"))
            epi_m = "\n".join(f"            {{\n{wmma_slice_m(p * 16, tname == 'bf16', 'la_end', 'lb_end')}\n            }}" for p in range(4))
            body_m = f"""
    __attribute__((address_space(3), aligned(16))) static f16 lds_a0[64 * 64];
    __attribute__((address_space(3), aligned(16))) static f16 lds_a1[64 * 64];
    __attribute__((address_space(3), aligned(16))) static f16 lds_b0[{BN} * 64];
    __attribute__((address_space(3), aligned(16))) static f16 lds_b1[{BN} * 64];
    const u32 wg = WG_X();
    const u32 m_tile = wg % m_tiles;
    const u32 t_idx  = wg / m_tiles;
    if (t_idx >= meta[0]) return;
    const u32 exp_id  = tile_desc[t_idx * 3u + 0u];
    const u32 t_start = tile_desc[t_idx * 3u + 1u];
    const u32 m       = tile_desc[t_idx * 3u + 2u];
    const u32 n_tile  = 0u;
    const u32 tid = LID_X();
    const u32 wid = tid >> 5;
    const u32 lane = tid & 31u;
    const u32 sr0 = tid >> 3;
    const u32 g8 = tid & 7u;
    const u8 * a_b = as + (u64) exp_id * a_nb2;
    const u8 * b_b = b_pad + (u64) t_start * b_nb1;
    const u32 wm = {wm_e};
    const u32 wn = {wn_e};
    const u32 lane_rc = lane & 15u;
    const u32 lane_half = lane >> 4;
    const bool m_full = (m_tile * 64u + 64u <= n);
    const bool n_full = (m >= {BN}u);
{chr(10).join(acc_init_m)}
    const u32 nk = (k + 63u) >> 6;
    const u32 k_off = (nk >= 32u) ? ((exp_id * 11u) & 31u)
                    : ((nk > 8u) ? ((exp_id * 5u) & 7u) : 0u);
    if (nk > 0u) {{
        u32x4 pa0, pa1, pa2, pa3;
        u32x4 {pb_decl_m};
        {a_decl_m}
        {{
            const u32 kbase0 = k_off << 6;
            const bool a_inb = m_full && (kbase0 + 64u <= k);
{chr(10).join(pro_m)}
{commit_a_m_fn("lds_a0")}
{commit_b_m_fn("lds_b0")}
        }}
        BARRIER();
        for (u32 ki = 0u; ki + 1u < nk; ++ki) {{
            __attribute__((address_space(3))) f16 * la_cur = (ki & 1u) ? lds_a1 : lds_a0;
            __attribute__((address_space(3))) f16 * lb_cur = (ki & 1u) ? lds_b1 : lds_b0;
            __attribute__((address_space(3))) f16 * la_nxt = (ki & 1u) ? lds_a0 : lds_a1;
            __attribute__((address_space(3))) f16 * lb_nxt = (ki & 1u) ? lds_b0 : lds_b1;
            u32 ks_blk = ki + 1u + k_off;
            if (ks_blk >= nk) ks_blk -= nk;
            const u32 kbase_nxt = ks_blk << 6;
            const bool a_inb = m_full && (kbase_nxt + 64u <= k);
{chr(10).join(inter_m)}
{commit_a_m_fn("la_nxt")}
{commit_b_m_fn("lb_nxt")}
            BARRIER();
        }}
        {{
            __attribute__((address_space(3))) f16 * la_end = ((nk - 1u) & 1u) ? lds_a1 : lds_a0;
            __attribute__((address_space(3))) f16 * lb_end = ((nk - 1u) & 1u) ? lds_b1 : lds_b0;
{epi_m}
        }}
    }}
{chr(10).join(stores_m)}
"""
            out.append(emit_kernel(f"k_wmma_moe_{mcfg}_{tname}", moe_params, body_m))


    # Dead _emit_moe_32_db removed (superseded by Wave-11A/Wave-14C)

    # --- High-throughput MoE BN=128 WMMA (BM=128, BN=128, BK=64, 256 threads, 32KB LDS = 2 WGs/CU!) for pp2048+ ---
    def _emit_moe_128(tname):
        is_bf = (tname == "bf16")
        vt = "i16x16" if is_bf else "f16x16"
        lf = "wmma_lds_load_i16x16_bk64_s_" if is_bf else "lds_load_f16x16_bk64_s_"
        wi = "__builtin_amdgcn_wmma_f32_16x16x16_bf16_w32" if is_bf else "__builtin_amdgcn_wmma_f32_16x16x16_f16_w32"
        a_decl_128, a_load_128, a_pack_128 = a_pass_code(tname, 128, 32)
        b_decl_128, b_load_128 = b_f16_pass_code(128, 32, 4)
        acc_i = "\n".join(f"    f32x8 acc_{tn}_{tm} = {{0,0,0,0,0,0,0,0}};" for tn in range(4) for tm in range(2))
        def sl64m(ks_v):
            ls = [
                f"            {vt} fa0 = {lf}(lds_a, wm * 32u + lane_rc, {ks_v}u);",
                f"            {vt} fa1 = {lf}(lds_a, wm * 32u + 16u + lane_rc, {ks_v}u);",
                f"            {vt} fb_cur = {lf}(lds_b, wn * 64u + lane_rc, {ks_v}u);",
            ]
            for tn in range(4):
                if tn + 1 < 4:
                    ls.append(f"            {vt} fb_nxt_{tn} = {lf}(lds_b, wn * 64u + {(tn+1)*16}u + lane_rc, {ks_v}u);")
                ls.append("            __builtin_amdgcn_s_setprio(1);")
                ls.append(f"            acc_{tn}_0 = {wi}(fb_cur, fa0, acc_{tn}_0);")
                ls.append(f"            acc_{tn}_1 = {wi}(fb_cur, fa1, acc_{tn}_1);")
                ls.append("            __builtin_amdgcn_s_setprio(0);")
                if tn + 1 < 4:
                    ls.append(f"            fb_cur = fb_nxt_{tn};")
            return "\n".join(ls)
        cm_a = "\n".join(f"            {{ u32 rl = sr0 + {p*32}u; *(__attribute__((address_space(3))) u32x4 *)(lds_a + rl*64u + (g8 ^ (rl & 7u))*8u) = pa{p}; }}" for p in range(4))
        cm_b = "\n".join(f"            {{ u32 rl = sr0 + {p*32}u; *(__attribute__((address_space(3))) u32x4 *)(lds_b + rl*64u + (g8 ^ (rl & 7u))*8u) = pb{p}; }}" for p in range(4))
        pro = "\n".join([a_load_128(p, "kbase0") + "\n" + a_pack_128(p, "kbase0", f"pa{p}") + "\n" + b_load_128(p, "kbase0", f"pb{p}") for p in range(4)])
        inter = "\n".join([a_load_128(p, "kbase_nxt") + "\n" + b_load_128(p, "kbase_nxt", f"pb{p}") + "\n            {\n" + sl64m(p*16) + "\n            }\n" + a_pack_128(p, "kbase_nxt", f"pa{p}") for p in range(4)])
        epi = "\n".join(f"            {{\n{sl64m(p*16)}\n            }}" for p in range(4))
        sts = []
        for tn in range(4):
            sts.append(f"    {{ const u32 tok_b = wn * 64u + {tn*16}u + lane_half;")
            for tm in range(2):
                sts.append(f"      {{ const u32 row = m_tile * 128u + wm * 32u + {tm*16}u + lane_rc;")
                sts.append("        if (row < n) {")
                sts.append("            float sa_r = (sa_mode == 1u) ? *(const float *)scale_as : ((sa_mode == 2u) ? *(const float *)(scale_as + (u64)exp_id * sa_nb0) : ((sa_mode == 3u) ? *(const float *)(scale_as + (u64)row * sa_nb0 + (u64)exp_id * sa_nb1) : 1.0f));")
                sts.append("            #pragma unroll")
                sts.append("            for (u32 ii = 0u; ii < 8u; ++ii) {")
                sts.append("                u32 tok = tok_b + ii * 2u;")
                sts.append("                if (tok < m) { u32 pair = sorted_pairs[t_start + tok]; u32 sl = pair & 0xffffu; u32 tk = pair >> 16;")
                sts.append(f"                    *(float *)(c + (u64)row*c_nb0 + (u64)sl*c_nb1 + (u64)tk*c_nb2) = acc_{tn}_{tm}[ii] * sa_r; }}")
                sts.append("            }")
                sts.append("        } }")
            sts.append("    }")
        body = f"""
    __attribute__((address_space(3), aligned(16))) static f16 lds_a[128 * 64];
    __attribute__((address_space(3), aligned(16))) static f16 lds_b[128 * 64];
    const u32 wg = WG_X();
    const u32 m_tile = wg % m_tiles;
    const u32 t_idx  = wg / m_tiles;
    if (t_idx >= meta[0]) return;
    const u32 exp_id  = tile_desc[t_idx * 3u + 0u];
    const u32 t_start = tile_desc[t_idx * 3u + 1u];
    const u32 m       = tile_desc[t_idx * 3u + 2u];
    const u32 n_tile  = 0u;
    const u32 tid = LID_X();
    const u32 wid = tid >> 5;
    const u32 lane = tid & 31u;
    const u32 sr0 = tid >> 3;
    const u32 g8 = tid & 7u;
    const u8 * a_b = as + (u64) exp_id * a_nb2;
    const u8 * b_b = b_pad + (u64) t_start * b_nb1;
    const u32 wm = wid & 3u;
    const u32 wn = wid >> 2;
    const u32 lane_rc = lane & 15u;
    const u32 lane_half = lane >> 4;
    const bool m_full = (m_tile * 128u + 128u <= n);
    const bool n_full = (m >= 128u);
{acc_i}
    const u32 nk = (k + 63u) >> 6;
    const u32 k_off = (nk >= 32u) ? ((exp_id * 11u) & 31u)
                    : ((nk > 8u) ? ((exp_id * 5u) & 7u) : 0u);
    if (nk > 0u) {{
        u32x4 pa0, pa1, pa2, pa3;
        u32x4 pb0, pb1, pb2, pb3;
        {a_decl_128}
        {b_decl_128}
        {{
            const u32 kbase0 = k_off << 6;
            const bool a_inb = m_full && (kbase0 + 64u <= k);
            const bool b_inb = n_full && (kbase0 + 64u <= k);
{pro}
{cm_a}
{cm_b}
        }}
        BARRIER();
        for (u32 ki = 0u; ki + 1u < nk; ++ki) {{
            u32 ks_blk = ki + 1u + k_off;
            if (ks_blk >= nk) ks_blk -= nk;
            const u32 kbase_nxt = ks_blk << 6;
            const bool a_inb = m_full && (kbase_nxt + 64u <= k);
            const bool b_inb = n_full && (kbase_nxt + 64u <= k);
{inter}
            BARRIER();
{cm_a}
{cm_b}
            BARRIER();
        }}
        {{
{epi}
        }}
    }}
{chr(10).join(sts)}
"""
        return emit_kernel(f"k_wmma_moe_128_{tname}", moe_params, body).replace(
            "__attribute__((amdgpu_kernel))",
            "__attribute__((amdgpu_kernel, amdgpu_flat_work_group_size(256, 256)))")
    for tn128 in ("q8_0", "bf16", "f16", "q4_k", "q4_0"):
        out.append(_emit_moe_128(tn128))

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

    # 2. Low-VGPR High-Occupancy Prefill Fusion 17: WMMA MUL_MAT(hc_up BF16, k=256) + DSV4_HC_PRE(gated, hc=4, nt>=2)
    #    BM=64 (n_embd), BN=32 (nt), bx=256 (8 warps: 4 along BM x 2 along BN),
    #    lb[32*256] (16 KB) holds ALL K=256 ONCE! la[2*64*64] (16 KB) double-buffered -> 32 KB LDS = 2 WGs/CU!
    #    Outer loop over s=0..3 -> ONLY 16 accumulator VGPRs (sum_acc + g_acc) -> ~72 VGPRs total!
    hc_pre_body = r"""
    __attribute__((address_space(3), aligned(16))) static f16 lb[32 * 256];
    __attribute__((address_space(3), aligned(16))) static f16 la[2 * 64 * 64];

    const u32 tid  = LID_X();
    const u32 wid  = tid >> 5;
    const u32 lane = tid & 31u;
    const u32 lrc  = lane & 15u;
    const u32 lh   = lane >> 4;
    const u32 wm   = wid & 3u;
    const u32 wn   = wid >> 2;

    const u32 n_tiles = (nt + 31u) >> 5;
    const u32 wg      = WG_X();
    const u32 m_tile  = wg / n_tiles;
    const u32 n_tile  = wg - m_tile * n_tiles;
    const u32 m_base  = m_tile * 64u;
    const u32 t_base  = n_tile * 32u;

    // 1. Load ALL K=256 of B (lo F32 -> BF16) for 32 tokens ONCE into lb[32 x 256] (4 blocks of 64)!
    //    256 threads: br = tid >> 3 (0..31 tokens), g8 = tid & 7 (0..7 chunks of 8 = 64 elems per pass x 4 passes = 256)
    const u32 br  = tid >> 3;
    const u32 g8  = tid & 7u;
    const u32 tok_ld = t_base + br;
    const u32 sw_br  = br & 7u;
    const u32 b_sw_c = (g8 ^ sw_br) * 8u;
    #pragma clang loop unroll(disable)
    for (u32 kb = 0u; kb < 4u; ++kb) {
        u32x4 vb = {0,0,0,0};
        if (tok_ld < nt) {
            w8b_cptr_t bp = lo + (u64)tok_ld * lo_nb1 + (u64)(kb * 64u + g8 * 8u) * 4u;
            f32x4 f0 = *(const __attribute__((address_space(1))) f32x4 *)(bp);
            f32x4 f1 = *(const __attribute__((address_space(1))) f32x4 *)(bp + 16u);
            vb = (u32x4){pack_bf16x2_(f0[0], f0[1]), pack_bf16x2_(f0[2], f0[3]),
                         pack_bf16x2_(f1[0], f1[1]), pack_bf16x2_(f1[2], f1[3])};
        }
        *(__attribute__((address_space(3))) u32x4 *)(lb + (kb * 32u + br) * 64u + b_sw_c) = vb;
    }

    const u32 r0   = br;
    const u32 r1   = br + 32u;
    const u32 row0 = m_base + r0;
    const u32 row1 = m_base + r1;
    const u32 s_off0 = r0 * 64u + (g8 ^ (r0 & 7u)) * 8u;
    const u32 s_off1 = r1 * 64u + (g8 ^ (r1 & 7u)) * 8u;
    const u32 em     = m_base + wm * 16u + lrc;
    const u32 tb     = t_base + wn * 16u + lh;

    f32x8 sum_acc = {0,0,0,0,0,0,0,0};

    #pragma clang loop unroll(disable)
    for (u32 s = 0u; s < 4u; ++s) {
        const u64 w_s_base = (u64)(s * n_embd);
        // Load k0 = 0 of stream s into la[0]
        {
            u32x4 wa0 = (row0 < n_embd) ? *(const __attribute__((address_space(1))) u32x4 *)(w_up + (w_s_base + row0) * w_nb1 + (u64)(g8 * 8u) * 2u) : (u32x4){0,0,0,0};
            u32x4 wa1 = (row1 < n_embd) ? *(const __attribute__((address_space(1))) u32x4 *)(w_up + (w_s_base + row1) * w_nb1 + (u64)(g8 * 8u) * 2u) : (u32x4){0,0,0,0};
            *(__attribute__((address_space(3))) u32x4 *)(la + s_off0) = wa0;
            *(__attribute__((address_space(3))) u32x4 *)(la + s_off1) = wa1;
        }
        BARRIER();

        f32x8 g_acc = {0,0,0,0,0,0,0,0};
        u32 cur = 0u;
        #pragma clang loop unroll(disable)
        for (u32 kb = 0u; kb < 4u; ++kb) {
            u32x4 na0 = {0,0,0,0}, na1 = {0,0,0,0};
            if (kb + 1u < 4u) {
                const u64 koff = (u64)((kb + 1u) * 64u + g8 * 8u) * 2u;
                if (row0 < n_embd) na0 = *(const __attribute__((address_space(1))) u32x4 *)(w_up + (w_s_base + row0) * w_nb1 + koff);
                if (row1 < n_embd) na1 = *(const __attribute__((address_space(1))) u32x4 *)(w_up + (w_s_base + row1) * w_nb1 + koff);
            }
            const __attribute__((address_space(3))) f16 * la_rd = la + cur * 4096u;
            const __attribute__((address_space(3))) f16 * lb_rd = lb + kb * 2048u;
            {
                const u32 rb_l = wn * 16u + lrc;
                const u32 ra_l = wm * 16u + lrc;
                i16x16 fb_c = w8b_lds_load_i16x16_bk64_s_(lb_rd, rb_l, 0u);
                i16x16 fa_c = w8b_lds_load_i16x16_bk64_s_(la_rd, ra_l, 0u);
                i16x16 fb_n = w8b_lds_load_i16x16_bk64_s_(lb_rd, rb_l, 16u);
                i16x16 fa_n = w8b_lds_load_i16x16_bk64_s_(la_rd, ra_l, 16u);
                __builtin_amdgcn_s_setprio(1);
                g_acc = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(fb_c, fa_c, g_acc);
                __builtin_amdgcn_s_setprio(0);
                fb_c = w8b_lds_load_i16x16_bk64_s_(lb_rd, rb_l, 32u);
                fa_c = w8b_lds_load_i16x16_bk64_s_(la_rd, ra_l, 32u);
                __builtin_amdgcn_s_setprio(1);
                g_acc = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(fb_n, fa_n, g_acc);
                __builtin_amdgcn_s_setprio(0);
                fb_n = w8b_lds_load_i16x16_bk64_s_(lb_rd, rb_l, 48u);
                fa_n = w8b_lds_load_i16x16_bk64_s_(la_rd, ra_l, 48u);
                __builtin_amdgcn_s_setprio(1);
                g_acc = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(fb_c, fa_c, g_acc);
                g_acc = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(fb_n, fa_n, g_acc);
                __builtin_amdgcn_s_setprio(0);
            }
            if (kb + 1u < 4u) {
                cur ^= 1u;
                *(__attribute__((address_space(3))) u32x4 *)(la + cur * 4096u + s_off0) = na0;
                *(__attribute__((address_space(3))) u32x4 *)(la + cur * 4096u + s_off1) = na1;
                BARRIER();
            }
        }

        if (em < n_embd) {
            w8b_cptr_t x_s = x_hc + (u64)s * x_nb1 + (u64)em * 4u;
            #pragma unroll
            for (u32 ii = 0u; ii < 8u; ++ii) {
                const u32 tok = tb + ii * 2u;
                if (tok < nt) {
                    float xv = *(const __attribute__((address_space(1))) float *)(x_s + (u64)tok * x_nb2);
                    sum_acc[ii] += xv * fast_rcpf_(1.0f + fast_expf_(-g_acc[ii]));
                }
            }
        }
        if (s + 1u < 4u) BARRIER();
    }

    if (em < n_embd) {
        w8b_ptr_t d_em = dst + (u64)em * 4u;
        #pragma unroll
        for (u32 ii = 0u; ii < 8u; ++ii) {
            const u32 tok = tb + ii * 2u;
            if (tok < nt) {
                *(__attribute__((address_space(1))) float *)(d_em + (u64)tok * d_nb1) = sum_acc[ii] * scale;
            }
        }
    }
"""
    out.append(emit_kernel("k_wmma_hc_pre_bf16",
        ["w8b_cptr_t w_up", "w8b_cptr_t lo", "w8b_cptr_t x_hc", "w8b_ptr_t dst",
         "u32 n_embd", "u32 nt", "float scale",
         "u64 w_nb1", "u64 lo_nb1", "u64 x_nb1", "u64 x_nb2", "u64 d_nb1"],
        hc_pre_body, attrs="amdgpu_flat_work_group_size(256, 256)"))

    # 3. Prefill Fusion 22: 5-in-1 SIGMOID + SCALE + DSV4_HC_POST + per-stream RMS_NORM + MUL (nt >= 2, hc=4, n_embd<=2048)
    # =========================================================================
    # TARGET 2 (Round 4g): ULTRA-LEAN HIGH-OCCUPANCY (2 WGs/CU, <=175 VGPR, <=30KB LDS)
    #   ZERO-SCRATCH PURE-WMMA CHUNKWISE WY GDN (S=128, C=32, BJ=64, bx=256)
    #   Zero per-row/per-col scale bloat, 256-thread coalesced direct transpose,
    #   1-insn v_perm_b32 interleave, 22-bit S_hi+S_lo & D_hi+D_lo -> 104/104 PASS!
    # =========================================================================
    out.append(r"""
static inline void w8b_pack_f32x8_hi_lo_(f32x8 reg, float inv_sc, u32 lane, f16x16 * out_hi, f16x16 * out_lo) {
    const u32 lh = lane >> 4;
    const u32 partner = (lane ^ 16u) * 4u;
    u32 mh[4], ml[4];
    #pragma unroll
    for (u32 q = 0u; q < 4u; ++q) {
        const float x0 = reg[2u * q + 0u] * inv_sc;
        const float x1 = reg[2u * q + 1u] * inv_sc;
        const f16   h0 = (f16)x0;
        const f16   h1 = (f16)x1;
        mh[q] = pack_f16x2_((float)h0, (float)h1);
        ml[q] = pack_f16x2_((x0 - (float)h0) * 2048.0f, (x1 - (float)h1) * 2048.0f);
    }
    union { u32 u[8]; f16x16 f; } rh, rl;
    #pragma unroll
    for (u32 q = 0u; q < 4u; ++q) {
        const u32 ph = (u32)__builtin_amdgcn_ds_bpermute((int)partner, (int)mh[q]);
        const u32 evh = (lh == 0u) ? mh[q] : ph;
        const u32 odh = (lh == 0u) ? ph    : mh[q];
        rh.u[2u * q + 0u] = __builtin_amdgcn_perm(odh, evh, 0x05040100u);
        rh.u[2u * q + 1u] = __builtin_amdgcn_perm(odh, evh, 0x07060302u);

        const u32 pl = (u32)__builtin_amdgcn_ds_bpermute((int)partner, (int)ml[q]);
        const u32 evl = (lh == 0u) ? ml[q] : pl;
        const u32 odl = (lh == 0u) ? pl    : ml[q];
        rl.u[2u * q + 0u] = __builtin_amdgcn_perm(odl, evl, 0x05040100u);
        rl.u[2u * q + 1u] = __builtin_amdgcn_perm(odl, evl, 0x07060302u);
    }
    *out_hi = rh.f;
    *out_lo = rl.f;
}
""")

    out.append(emit_kernel("k_gdn_fast_s128",
        ["w8b_cptr_t q", "w8b_cptr_t k", "w8b_cptr_t v",
         "w8b_cptr_t g", "w8b_cptr_t beta", "w8b_cptr_t state_in",
         "w8b_ptr_t dst", "w8b_ptr_t state_dst",
         "u32 H", "u32 nt", "u32 ns", "u32 neq1", "u32 nek1", "u32 rq3", "u32 rk3",
         "u64 state_seq_stride",
         "u64 q_nb1", "u64 q_nb2", "u64 q_nb3",
         "u64 k_nb1", "u64 k_nb2", "u64 k_nb3",
         "u64 v_nb1", "u64 v_nb2", "u64 v_nb3",
         "u64 g_nb1", "u64 g_nb2", "u64 g_nb3",
         "u64 b_nb1", "u64 b_nb2", "u64 b_nb3",
         "float q_eps", "float q_sc_l2", "float k_eps", "float k_sc_l2"], r"""
    // Total LDS = 29,316 B <= 32,768 B -> 2 WGs/CU = 80 CONCURRENT WGs!!
    __attribute__((address_space(3), aligned(16))) static f16   lds_A[32 * 128];   //  8192 B: Q(bk128) -> V_b_T(64x32, 4KB) -> K_dec_T(bk32, 8KB)
    __attribute__((address_space(3), aligned(16))) static f16   lds_B[32 * 128];   //  8192 B: K(bk128) -> K_be_T(bk32) -> W(bk128) -> ws/qs red(8KB f32)
    __attribute__((address_space(3), aligned(16))) static float lds_R[2048];       //  8192 B: A(0..1023)|T(1024..2047) -> D(32x64)
    __attribute__((address_space(3), aligned(16))) static f16   lds_T16[32 * 32];  //  2048 B: T (bk32)
    __attribute__((address_space(3), aligned(16))) static f16   lds_M16[32 * 32];  //  2048 B: M hi (bk32)
    __attribute__((address_space(3), aligned(16))) static f16   lds_M16_lo[32 * 32]; // 2048 B: M lo (bk32)
    __attribute__((address_space(3), aligned(16))) static float lds_G[32];
    __attribute__((address_space(3), aligned(16))) static float lds_b[32];
    __attribute__((address_space(3), aligned(16))) static float lds_eg[32];
    __attribute__((address_space(3), aligned(16))) static float lds_ege[32];
    __attribute__((address_space(3), aligned(16))) static float lds_kl2[32];
    __attribute__((address_space(3), aligned(16))) static float lds_exp_end[1];

    const u32 wg    = WG_X();
    const u32 jwg   = wg & 1u;
    const u32 hs    = wg >> 1;
    const u32 h     = hs % H;
    const u32 seq   = hs / H;
    if (seq >= ns) return;
    const u32 jbase = jwg * 64u;

    const u32 iq1 = h % neq1;
    const u32 ik1 = h % nek1;
    const u32 iq3 = seq / rq3;
    const u32 ik3 = seq / rk3;

    const u64 attn_elems = (u64)128u * H * nt * ns;
    const __attribute__((address_space(1))) float * s_in = (const __attribute__((address_space(1))) float *)state_in
        + (u64)seq * state_seq_stride + (u64)h * 16384u;
    __attribute__((address_space(1))) float * out_p = (__attribute__((address_space(1))) float *)dst;
    __attribute__((address_space(1))) float * s_out = state_dst
        ? ((__attribute__((address_space(1))) float *)state_dst + (u64)seq * state_seq_stride + (u64)h * 16384u)
        : (out_p + attn_elems + ((u64)seq * H + h) * 16384u);
    w8b_cptr_t q_seq = q    + (u64)iq3 * q_nb3 + (u64)iq1 * q_nb1;
    w8b_cptr_t k_seq = k    + (u64)ik3 * k_nb3 + (u64)ik1 * k_nb1;
    w8b_cptr_t v_seq = v    + (u64)seq * v_nb3 + (u64)h   * v_nb1;
    w8b_cptr_t g_seq = g    + (u64)seq * g_nb3 + (u64)h   * g_nb1;
    w8b_cptr_t b_seq = beta + (u64)seq * b_nb3 + (u64)h   * b_nb1;
    const float out_scale = 0.08838834764831845f;

    f32x8 st_0, st_1, st_2, st_3;
    {
        const u32 tid0  = LID_X();
        const u32 lane0 = tid0 & 31u;
        const u32 wid0  = tid0 >> 5;
        const u32 wm0   = wid0 & 3u;
        const u32 wn0   = wid0 >> 2;
        const u32 lr0   = lane0 & 15u;
        const u32 lh0   = lane0 >> 4;
        if ((((u64)s_in) & 15u) == 0u) {
            __attribute__((address_space(3))) float * lds_Af = (__attribute__((address_space(3))) float *)lds_A;
            __attribute__((address_space(3))) float * lds_Bf = (__attribute__((address_space(3))) float *)lds_B;
            const u32 r_ld = tid0 >> 5;
            const u32 c_ld = tid0 & 31u;
            const u32 sw0  = c_ld ^ (r_ld & 7u);
            const __attribute__((address_space(1))) f32x4 * s4 = (const __attribute__((address_space(1))) f32x4 *)(s_in + (u64)jbase * 128u);
            // Half 0: rows 0..31 -> wm0 = 0 (lds_Af), wm0 = 1 (lds_Bf)
            ((__attribute__((address_space(3))) f32x4 *)lds_Af)[r_ld * 32u + sw0]        = s4[r_ld * 32u + c_ld];
            ((__attribute__((address_space(3))) f32x4 *)lds_Af)[(r_ld + 8u) * 32u + sw0] = s4[(r_ld + 8u) * 32u + c_ld];
            ((__attribute__((address_space(3))) f32x4 *)lds_Bf)[r_ld * 32u + sw0]        = s4[(r_ld + 16u) * 32u + c_ld];
            ((__attribute__((address_space(3))) f32x4 *)lds_Bf)[(r_ld + 8u) * 32u + sw0] = s4[(r_ld + 24u) * 32u + c_ld];
            BARRIER();
            if (wm0 < 2u) {
                const __attribute__((address_space(3))) float * rp = ((wm0 == 0u) ? lds_Af : lds_Bf) + lr0 * 128u;
                const u32 swr = lr0 & 7u;
                const u32 d_base = wn0 * 64u;
                #pragma unroll
                for (u32 ii = 0u; ii < 8u; ++ii) {
                    const u32 d0 = d_base + lh0 + ii * 2u;
                    const u32 c4a = ((d0 +  0u) >> 2) ^ swr, sub = d0 & 3u;
                    const u32 c4b = ((d0 + 16u) >> 2) ^ swr;
                    const u32 c4c = ((d0 + 32u) >> 2) ^ swr;
                    const u32 c4d = ((d0 + 48u) >> 2) ^ swr;
                    st_0[ii] = rp[(c4a << 2) + sub]; st_1[ii] = rp[(c4b << 2) + sub];
                    st_2[ii] = rp[(c4c << 2) + sub]; st_3[ii] = rp[(c4d << 2) + sub];
                }
            }
            BARRIER();
            // Half 1: rows 32..63 -> wm0 = 2 (lds_Af), wm0 = 3 (lds_Bf)
            ((__attribute__((address_space(3))) f32x4 *)lds_Af)[r_ld * 32u + sw0]        = s4[(r_ld + 32u) * 32u + c_ld];
            ((__attribute__((address_space(3))) f32x4 *)lds_Af)[(r_ld + 8u) * 32u + sw0] = s4[(r_ld + 40u) * 32u + c_ld];
            ((__attribute__((address_space(3))) f32x4 *)lds_Bf)[r_ld * 32u + sw0]        = s4[(r_ld + 48u) * 32u + c_ld];
            ((__attribute__((address_space(3))) f32x4 *)lds_Bf)[(r_ld + 8u) * 32u + sw0] = s4[(r_ld + 56u) * 32u + c_ld];
            BARRIER();
            if (wm0 >= 2u) {
                const __attribute__((address_space(3))) float * rp = ((wm0 == 2u) ? lds_Af : lds_Bf) + lr0 * 128u;
                const u32 swr = lr0 & 7u;
                const u32 d_base = wn0 * 64u;
                #pragma unroll
                for (u32 ii = 0u; ii < 8u; ++ii) {
                    const u32 d0 = d_base + lh0 + ii * 2u;
                    const u32 c4a = ((d0 +  0u) >> 2) ^ swr, sub = d0 & 3u;
                    const u32 c4b = ((d0 + 16u) >> 2) ^ swr;
                    const u32 c4c = ((d0 + 32u) >> 2) ^ swr;
                    const u32 c4d = ((d0 + 48u) >> 2) ^ swr;
                    st_0[ii] = rp[(c4a << 2) + sub]; st_1[ii] = rp[(c4b << 2) + sub];
                    st_2[ii] = rp[(c4c << 2) + sub]; st_3[ii] = rp[(c4d << 2) + sub];
                }
            }
            BARRIER();
        } else {
            const u32 jg0 = jbase + wm0 * 16u + lr0;
            const __attribute__((address_space(1))) float * sp = s_in + (u64)jg0 * 128u + wn0 * 64u;
            #pragma unroll
            for (u32 ii = 0u; ii < 8u; ++ii) {
                const u32 d0 = lh0 + ii * 2u;
                st_0[ii] = sp[ 0u + d0]; st_1[ii] = sp[16u + d0];
                st_2[ii] = sp[32u + d0]; st_3[ii] = sp[48u + d0];
            }
        }
    }

    #pragma clang loop unroll(disable)
    for (u32 t0 = 0u; t0 < nt; t0 += 32u) {
        u32 tid = LID_X();
        __asm__ volatile("" : "+v"(tid));
        const u32 lane  = tid & 31u;
        const u32 wid   = tid >> 5;
        const u32 wm    = wid & 3u;
        const u32 wn    = wid >> 2;
        const u32 lrc   = lane & 15u;
        const u32 lh    = lane >> 4;
        const u32 j_loc = wm * 16u + lrc;
        const u32 j_glb = jbase + j_loc;
        const u32 partner = (lane ^ 16u) * 4u;
        const u32 clen  = (t0 + 32u <= nt) ? 32u : (nt - t0);
        __attribute__((address_space(3))) float * lds_Bf = (__attribute__((address_space(3))) float *)lds_B;

        // 1. Warp 0 loads g, beta -> G, exp(G), exp(G_end - G)
        if (wid == 0u) {
            const float gv = (lane < clen) ? *(const __attribute__((address_space(1))) float *)(g_seq + (u64)(t0 + lane) * g_nb2) : 0.0f;
            const float bv = (lane < clen) ? *(const __attribute__((address_space(1))) float *)(b_seq + (u64)(t0 + lane) * b_nb2) : 0.0f;
            float Gv = gv;
            #pragma unroll
            for (u32 off = 1u; off < 32u; off <<= 1) {
                union { float f; u32 u; } cur, prev;
                cur.f = Gv;
                const u32 src_l = (lane >= off) ? (lane - off) : 0u;
                prev.u = (u32)__builtin_amdgcn_ds_bpermute((int)(src_l * 4u), (int)cur.u);
                if (lane >= off) Gv += prev.f;
            }
            union { float f; u32 u; } ge_u;
            ge_u.f = Gv;
            ge_u.u = (u32)__builtin_amdgcn_ds_bpermute((int)((clen - 1u) * 4u), (int)ge_u.u);
            const float G_end = ge_u.f;
            lds_G[lane]   = Gv;
            lds_b[lane]   = bv;
            lds_eg[lane]  = (lane < clen) ? fast_expf_(Gv) : 0.0f;
            lds_ege[lane] = (lane < clen) ? fast_expf_(G_end - Gv) : 0.0f;
            if (lane == 0u) lds_exp_end[0] = fast_expf_(G_end);
        }

        // 2. ALL 8 warps load Q -> lds_A (bk128) & K -> lds_B (bk128) directly as f16 (bursted global loads -> ZERO serial vmcnt(0)!)
        {
            const u32 cg = lane >> 1;
            const u32 ch_half = lane & 1u;
            f32x4 vq_a[4], vk_a[4];
            #pragma unroll
            for (u32 p = 0u; p < 4u; ++p) {
                const u32 r = wid * 4u + p;
                if (r < clen) {
                    vq_a[p] = *(const __attribute__((address_space(1))) f32x4 *)(q_seq + (u64)(t0 + r) * q_nb2 + (u64)lane * 16u);
                    vk_a[p] = *(const __attribute__((address_space(1))) f32x4 *)(k_seq + (u64)(t0 + r) * k_nb2 + (u64)lane * 16u);
                } else {
                    vq_a[p] = (f32x4){0.0f, 0.0f, 0.0f, 0.0f};
                    vk_a[p] = (f32x4){0.0f, 0.0f, 0.0f, 0.0f};
                }
            }
            #pragma unroll
            for (u32 p = 0u; p < 4u; ++p) {
                const u32 r = wid * 4u + p;
                f32x4 vq = vq_a[p];
                f32x4 vk = vk_a[p];
                float kl2 = 1.0f;
                if (r < clen) {
                    if (q_eps > 0.0f) {
                        const float ss = warp_sum_dpp_(vq[0]*vq[0] + vq[1]*vq[1] + vq[2]*vq[2] + vq[3]*vq[3]);
                        const float inv = fast_rsqrtf_(ss * (1.0f / 128.0f) + q_eps) * q_sc_l2;
                        vq[0] *= inv; vq[1] *= inv; vq[2] *= inv; vq[3] *= inv;
                    }
                    if (k_eps > 0.0f) {
                        const float ss = warp_sum_dpp_(vk[0]*vk[0] + vk[1]*vk[1] + vk[2]*vk[2] + vk[3]*vk[3]);
                        kl2 = fast_rsqrtf_(ss * (1.0f / 128.0f) + k_eps) * k_sc_l2;
                        vk[0] *= kl2; vk[1] *= kl2; vk[2] *= kl2; vk[3] *= kl2;
                    }
                }
                if (lane == 0u) lds_kl2[r] = (r < clen) ? kl2 : 0.0f;
                const u32 sw_cg = cg ^ (r & 15u);
                *(__attribute__((address_space(3))) u32x2 *)(lds_A + r * 128u + sw_cg * 8u + ch_half * 4u) = (u32x2){
                    pack_f16x2_(vq[0] * 16.0f, vq[1] * 16.0f), pack_f16x2_(vq[2] * 16.0f, vq[3] * 16.0f)
                };
                *(__attribute__((address_space(3))) u32x2 *)(lds_B + r * 128u + sw_cg * 8u + ch_half * 4u) = (u32x2){
                    pack_f16x2_(vk[0] * 16.0f, vk[1] * 16.0f), pack_f16x2_(vk[2] * 16.0f, vk[3] * 16.0f)
                };
            }
        }
        BARRIER();

        // 3. Warps 0..5 compute A -> lds_R[0..1023] and M -> lds_M16 DIRECTLY as f16 (upper-right A/M never read!)
        if (wid < 6u) {
            const u32 is_m = (wid >= 3u) ? 1u : 0u;
            const u32 sub  = is_m ? (wid - 3u) : wid;
            const u32 tm   = (sub == 0u) ? 0u : 1u;
            const u32 tn   = (sub == 2u) ? 1u : 0u;
            f32x8 acc = {0,0,0,0,0,0,0,0};
            __builtin_amdgcn_s_setprio(1);
            #pragma unroll
            for (u32 ks = 0u; ks < 128u; ks += 16u) {
                f16x16 fn = lds_load_f16x16_bk128_(lds_B, tn * 16u + lrc, ks);
                f16x16 fm = lds_load_f16x16_bk128_(is_m ? lds_A : lds_B, tm * 16u + lrc, ks);
                acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fm, fn, acc);
            }
            __builtin_amdgcn_s_setprio(0);
            const u32 u = tn * 16u + lrc;
            const float gu = lds_G[u];
            if (!is_m) {
                #pragma unroll
                for (u32 ii = 0u; ii < 8u; ++ii) {
                    const u32 r = tm * 16u + lh + ii * 2u;
                    lds_R[r * 32u + u] = (r > u) ? (lds_b[r] * fast_expf_(lds_G[r] - gu) * (acc[ii] * (1.0f / 256.0f))) : 0.0f;
                }
            } else {
                #pragma unroll
                for (u32 ii = 0u; ii < 8u; ++ii) {
                    const u32 r = tm * 16u + lh + ii * 2u;
                    float val = 0.0f;
                    if (r > u)       val = fast_expf_(lds_G[r] - gu) * (acc[ii] * (1.0f / 16.0f));
                    else if (r == u) val = acc[ii] * (1.0f / 16.0f);
                    const u32 c8 = (u >> 3) ^ ((r >> 2) & 3u);
                    const f16 mh = (f16)val;
                    lds_M16[r * 32u + c8 * 8u + (u & 7u)] = mh;
                    lds_M16_lo[r * 32u + c8 * 8u + (u & 7u)] = (f16)((val - (float)mh) * 2048.0f);
                }
            }
        }
        BARRIER();

        // 4a+4b+4c fused:
        //  - Warps 0..2 compute exact F32 diagonal block inverses T_00, T_11 -> lds_R & directly pack T_00/T_11/T_01 -> lds_T16 (-1 BARRIER!)
        //  - Warps 4..7 simultaneously pack K_be_T from L1-hot k_seq into dead lds_B (-1 BARRIER, overlapped with T_00/T_11!)
        if (wid == 0u) {
            if (lane < 16u) {
                const float v0 = (lane == 0u) ? 1.0f : 0.0f;
                lds_R[1024u + 0u * 32u + lane] = v0;
                lds_T16[0u * 32u + ((lane >> 3) << 3) + (lane & 7u)] = (lane == 0u) ? (f16)16.0f : (f16)0.0f;
                #pragma clang loop unroll(disable)
                for (u32 r = 1u; r < 16u; ++r) {
                    float val = (lane == r) ? 1.0f : 0.0f;
                    if (lane < r) {
                        float acc = -lds_R[r * 32u + lane];
                        for (u32 m = lane + 1u; m < r; ++m) acc -= lds_R[r * 32u + m] * lds_R[1024u + m * 32u + lane];
                        val = acc;
                    }
                    lds_R[1024u + r * 32u + lane] = val;
                    lds_T16[r * 32u + (((lane >> 3) ^ ((r >> 2) & 3u)) << 3) + (lane & 7u)] = (f16)(val * 16.0f);
                }
            }
        } else if (wid == 1u) {
            if (lane < 16u) {
                const float v0 = (lane == 0u) ? 1.0f : 0.0f;
                lds_R[1024u + 16u * 32u + 16u + lane] = v0;
                lds_T16[16u * 32u + ((2u + (lane >> 3)) << 3) + (lane & 7u)] = (lane == 0u) ? (f16)16.0f : (f16)0.0f;
                #pragma clang loop unroll(disable)
                for (u32 r = 1u; r < 16u; ++r) {
                    float val = (lane == r) ? 1.0f : 0.0f;
                    if (lane < r) {
                        float acc = -lds_R[(16u + r) * 32u + (16u + lane)];
                        for (u32 m = lane + 1u; m < r; ++m) acc -= lds_R[(16u + r) * 32u + (16u + m)] * lds_R[1024u + (16u + m) * 32u + (16u + lane)];
                        val = acc;
                    }
                    lds_R[1024u + (16u + r) * 32u + (16u + lane)] = val;
                    lds_T16[(16u + r) * 32u + (((2u + (lane >> 3)) ^ ((r >> 2) & 3u)) << 3) + (lane & 7u)] = (f16)(val * 16.0f);
                }
            }
        } else if (wid == 2u) {
            if (lane < 16u) {
                const u32 c_hi = 2u + (lane >> 3);
                const u32 c_lo = lane & 7u;
                #pragma unroll
                for (u32 r = 0u; r < 16u; ++r) {
                    lds_T16[r * 32u + ((c_hi ^ ((r >> 2) & 3u)) << 3) + c_lo] = (f16)0.0f;
                }
            }
        } else if (wid >= 4u) {
            // Overlapped Step 4c: Warps 4..7 (128 threads, 1 per ki=0..127) pack K_be_T into dead lds_B!
            const u32 ki   = tid - 128u;
            const u32 sw_b = (ki >> 2) & 3u;
            w8b_cptr_t kp_base = k_seq + (u64)t0 * k_nb2 + (u64)ki * 4u;
            #pragma clang loop unroll(disable)
            for (u32 r4 = 0u; r4 < 4u; ++r4) {
                const u32 rb = r4 * 8u;
                u32 pb[4];
                #pragma unroll
                for (u32 q = 0u; q < 4u; ++q) {
                    const u32 r0 = rb + 2u * q, r1 = rb + 2u * q + 1u;
                    const u32 s0 = (r0 < clen) ? r0 : 0u;
                    const u32 s1 = (r1 < clen) ? r1 : 0u;
                    const float k0 = *(const __attribute__((address_space(1))) float *)(kp_base + (u64)s0 * k_nb2) * (lds_kl2[r0] * lds_b[r0] * lds_eg[r0] * 64.0f);
                    const float k1 = *(const __attribute__((address_space(1))) float *)(kp_base + (u64)s1 * k_nb2) * (lds_kl2[r1] * lds_b[r1] * lds_eg[r1] * 64.0f);
                    pb[q] = pack_f16x2_(k0, k1);
                }
                *(__attribute__((address_space(3))) u32x4 *)(lds_B + ki * 32u + (r4 ^ sw_b) * 8u) = (u32x4){pb[0], pb[1], pb[2], pb[3]};
            }
        }
        BARRIER();
        {
            const u32 r = tid >> 4;
            const u32 col = tid & 15u;
            float s = 0.0f;
            for (u32 m = col; m < 16u; ++m) s += lds_R[(16u + r) * 32u + m] * lds_R[1024u + m * 32u + col];
            lds_R[r * 32u + col] = s;
        }
        BARRIER();
        {
            const u32 r = tid >> 4;
            const u32 col = tid & 15u;
            float s = 0.0f;
            for (u32 m = 0u; m <= r; ++m) s += lds_R[1024u + (16u + r) * 32u + (16u + m)] * lds_R[m * 32u + col];
            lds_T16[(16u + r) * 32u + (((col >> 3) ^ ((r >> 2) & 3u)) << 3) + (col & 7u)] = (f16)((-s) * 16.0f);
        }
        BARRIER();

        // 5. Compute W = T @ K_be_T (reading K_be_T from lds_B!) -> write W directly to dead lds_Rh ((f16*)lds_R)
        __attribute__((address_space(3))) f16 * lds_Rh = (__attribute__((address_space(3))) f16 *)lds_R;
        {
            const u32 col = wid * 16u + lrc;
            f32x8 w0 = {0,0,0,0,0,0,0,0}, w1 = {0,0,0,0,0,0,0,0};
            __builtin_amdgcn_s_setprio(1);
            {
                const f16x16 fb0 = lds_load_f16x16_bk32_(lds_B, col,  0u);
                const f16x16 fb1 = lds_load_f16x16_bk32_(lds_B, col, 16u);
                w0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(lds_load_f16x16_bk32_(lds_T16,  0u + lrc,  0u), fb0, w0);
                w0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(lds_load_f16x16_bk32_(lds_T16,  0u + lrc, 16u), fb1, w0);
                w1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(lds_load_f16x16_bk32_(lds_T16, 16u + lrc,  0u), fb0, w1);
                w1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(lds_load_f16x16_bk32_(lds_T16, 16u + lrc, 16u), fb1, w1);
            }
            __builtin_amdgcn_s_setprio(0);
            #pragma unroll
            for (u32 ii = 0u; ii < 8u; ++ii) {
                const u32 r0 =  0u + lh + ii * 2u;
                const u32 r1 = 16u + lh + ii * 2u;
                lds_Rh[r0 * 128u + (((col >> 3) ^ (r0 & 15u)) << 3) + (col & 7u)] = (f16)(w0[ii] * (1.0f / 16.0f));
                lds_Rh[r1 * 128u + (((col >> 3) ^ (r1 & 15u)) << 3) + (col & 7u)] = (f16)(w1[ii] * (1.0f / 16.0f));
            }
        }
        BARRIER();

        // 6a. Compute ws = W @ S^T (W in lds_Rh, S_hi+S_lo) AND qs = Q @ S^T (Q in lds_A, S_hi+S_lo)
        //     Keep only own-half ws_own / qs_own via 1-BARRIER cross-half exchange (-2 barriers/chunk!)
        f32x8 qs_own;
        {
            float smx = 0.0f;
            #pragma unroll
            for (u32 ii = 0u; ii < 8u; ++ii) {
                smx = fmaxf_(smx, fmaxf_(fmaxf_(fabsf(st_0[ii]), fabsf(st_1[ii])), fmaxf_(fabsf(st_2[ii]), fabsf(st_3[ii]))));
            }
            {
                union { float f; u32 u; } a, b;
                a.f = smx;
                b.u = (u32)__builtin_amdgcn_ds_bpermute((int)partner, (int)a.u);
                smx = fmaxf_(smx, b.f);
            }
            const float s_sc  = (smx > 1e-25f) ? (smx * (1.0f / 256.0f)) : 1.0f;
            const float s_inv = (smx > 1e-25f) ? (256.0f * fast_rcp_nr_(smx)) : 0.0f;
            const u32 kb = wn * 64u;
            f32x8 ws0_hi = {0,0,0,0,0,0,0,0}, ws1_hi = {0,0,0,0,0,0,0,0};
            f32x8 ws0_lo = {0,0,0,0,0,0,0,0}, ws1_lo = {0,0,0,0,0,0,0,0};
            f32x8 qs0_hi = {0,0,0,0,0,0,0,0}, qs1_hi = {0,0,0,0,0,0,0,0};
            f32x8 qs0_lo = {0,0,0,0,0,0,0,0}, qs1_lo = {0,0,0,0,0,0,0,0};
            __builtin_amdgcn_s_setprio(1);
            {
                f16x16 s_hi, s_lo;
                w8b_pack_f32x8_hi_lo_(st_0, s_inv, lane, &s_hi, &s_lo);
                const f16x16 fw0 = lds_load_f16x16_bk128_(lds_Rh,  0u + lrc, kb +  0u);
                const f16x16 fw1 = lds_load_f16x16_bk128_(lds_Rh, 16u + lrc, kb +  0u);
                const f16x16 fq0 = lds_load_f16x16_bk128_(lds_A,   0u + lrc, kb +  0u);
                const f16x16 fq1 = lds_load_f16x16_bk128_(lds_A,  16u + lrc, kb +  0u);
                ws0_hi = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fw0, s_hi, ws0_hi);
                ws1_hi = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fw1, s_hi, ws1_hi);
                ws0_lo = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fw0, s_lo, ws0_lo);
                ws1_lo = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fw1, s_lo, ws1_lo);
                qs0_hi = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fq0, s_hi, qs0_hi);
                qs1_hi = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fq1, s_hi, qs1_hi);
                qs0_lo = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fq0, s_lo, qs0_lo);
                qs1_lo = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fq1, s_lo, qs1_lo);
            }
            {
                f16x16 s_hi, s_lo;
                w8b_pack_f32x8_hi_lo_(st_1, s_inv, lane, &s_hi, &s_lo);
                const f16x16 fw0 = lds_load_f16x16_bk128_(lds_Rh,  0u + lrc, kb + 16u);
                const f16x16 fw1 = lds_load_f16x16_bk128_(lds_Rh, 16u + lrc, kb + 16u);
                const f16x16 fq0 = lds_load_f16x16_bk128_(lds_A,   0u + lrc, kb + 16u);
                const f16x16 fq1 = lds_load_f16x16_bk128_(lds_A,  16u + lrc, kb + 16u);
                ws0_hi = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fw0, s_hi, ws0_hi);
                ws1_hi = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fw1, s_hi, ws1_hi);
                ws0_lo = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fw0, s_lo, ws0_lo);
                ws1_lo = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fw1, s_lo, ws1_lo);
                qs0_hi = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fq0, s_hi, qs0_hi);
                qs1_hi = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fq1, s_hi, qs1_hi);
                qs0_lo = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fq0, s_lo, qs0_lo);
                qs1_lo = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fq1, s_lo, qs1_lo);
            }
            {
                f16x16 s_hi, s_lo;
                w8b_pack_f32x8_hi_lo_(st_2, s_inv, lane, &s_hi, &s_lo);
                const f16x16 fw0 = lds_load_f16x16_bk128_(lds_Rh,  0u + lrc, kb + 32u);
                const f16x16 fw1 = lds_load_f16x16_bk128_(lds_Rh, 16u + lrc, kb + 32u);
                const f16x16 fq0 = lds_load_f16x16_bk128_(lds_A,   0u + lrc, kb + 32u);
                const f16x16 fq1 = lds_load_f16x16_bk128_(lds_A,  16u + lrc, kb + 32u);
                ws0_hi = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fw0, s_hi, ws0_hi);
                ws1_hi = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fw1, s_hi, ws1_hi);
                ws0_lo = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fw0, s_lo, ws0_lo);
                ws1_lo = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fw1, s_lo, ws1_lo);
                qs0_hi = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fq0, s_hi, qs0_hi);
                qs1_hi = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fq1, s_hi, qs1_hi);
                qs0_lo = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fq0, s_lo, qs0_lo);
                qs1_lo = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fq1, s_lo, qs1_lo);
            }
            {
                f16x16 s_hi, s_lo;
                w8b_pack_f32x8_hi_lo_(st_3, s_inv, lane, &s_hi, &s_lo);
                const f16x16 fw0 = lds_load_f16x16_bk128_(lds_Rh,  0u + lrc, kb + 48u);
                const f16x16 fw1 = lds_load_f16x16_bk128_(lds_Rh, 16u + lrc, kb + 48u);
                const f16x16 fq0 = lds_load_f16x16_bk128_(lds_A,   0u + lrc, kb + 48u);
                const f16x16 fq1 = lds_load_f16x16_bk128_(lds_A,  16u + lrc, kb + 48u);
                ws0_hi = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fw0, s_hi, ws0_hi);
                ws1_hi = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fw1, s_hi, ws1_hi);
                ws0_lo = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fw0, s_lo, ws0_lo);
                ws1_lo = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fw1, s_lo, ws1_lo);
                qs0_hi = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fq0, s_hi, qs0_hi);
                qs1_hi = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fq1, s_hi, qs1_hi);
                qs0_lo = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fq0, s_lo, qs0_lo);
                qs1_lo = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fq1, s_lo, qs1_lo);
            }
            __builtin_amdgcn_s_setprio(0);

            const float s_w = s_sc * (1.0f / 64.0f);
            f32x8 ws_own, ws_oth, qs_oth;
            #pragma unroll
            for (u32 ii = 0u; ii < 8u; ++ii) {
                const u32 r0 =  0u + lh + ii * 2u;
                const u32 r1 = 16u + lh + ii * 2u;
                const float w0 = (ws0_hi[ii] + ws0_lo[ii] * (1.0f / 2048.0f)) * s_w;
                const float w1 = (ws1_hi[ii] + ws1_lo[ii] * (1.0f / 2048.0f)) * s_w;
                const float q0 = (qs0_hi[ii] + qs0_lo[ii] * (1.0f / 2048.0f)) * (lds_eg[r0] * s_sc * (1.0f / 16.0f));
                const float q1 = (qs1_hi[ii] + qs1_lo[ii] * (1.0f / 2048.0f)) * (lds_eg[r1] * s_sc * (1.0f / 16.0f));
                ws_own[ii] = (wn == 0u) ? w0 : w1;
                ws_oth[ii] = (wn == 0u) ? w1 : w0;
                qs_own[ii] = (wn == 0u) ? q0 : q1;
                qs_oth[ii] = (wn == 0u) ? q1 : q0;
            }
            BARRIER();

            // 1-BARRIER cross-half exchange of BOTH ws_oth (lds_Bf[0..1023] / [1024..2047]!) AND qs_oth (lds_R[0..2047]!)
            // AND ALL 256 threads directly load beta*V coalesced -> V_b_T in lds_A[0..2047]!
            const u32 wr_off = (1u - wn) * 1024u;
            const u32 rd_off = wn * 1024u;
            #pragma unroll
            for (u32 ii = 0u; ii < 8u; ++ii) {
                const u32 row16 = lh + ii * 2u;
                lds_Bf[wr_off + row16 * 64u + j_loc] = ws_oth[ii];
                lds_R[wr_off  + row16 * 64u + j_loc] = qs_oth[ii];
            }
            {
                const u32 vi   = tid & 63u;
                const u32 r4   = tid >> 6;
                const u32 rb   = r4 * 8u;
                const u32 sw_b = (vi >> 2) & 3u;
                w8b_cptr_t vp_base = v_seq + (u64)t0 * v_nb2 + (u64)(jbase + vi) * 4u;
                u32 pv[4];
                #pragma unroll
                for (u32 q = 0u; q < 4u; ++q) {
                    const u32 r0 = rb + 2u * q, r1 = rb + 2u * q + 1u;
                    const u32 s0 = (r0 < clen) ? r0 : 0u;
                    const u32 s1 = (r1 < clen) ? r1 : 0u;
                    const float v0 = *(const __attribute__((address_space(1))) float *)(vp_base + (u64)s0 * v_nb2) * (lds_b[r0] * 16.0f);
                    const float v1 = *(const __attribute__((address_space(1))) float *)(vp_base + (u64)s1 * v_nb2) * (lds_b[r1] * 16.0f);
                    pv[q] = pack_f16x2_(v0, v1);
                }
                *(__attribute__((address_space(3))) u32x4 *)(lds_A + vi * 32u + (r4 ^ sw_b) * 8u) = (u32x4){pv[0], pv[1], pv[2], pv[3]};
            }
            BARRIER();

            // 6b. ALL 8 warps compute U = T @ V_b_T (2 WMMAs/warp), finish ws_own + qs_own, write D = U - ws -> lds_Bf!
            //     (Note: read lds_Bf[rd_off] & lds_R[rd_off] FIRST, then overwrite lds_Bf[rd_off] with D[own half] — ZERO hazard!)
            f32x8 u_acc = {0,0,0,0,0,0,0,0};
            u_acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(
                lds_load_f16x16_bk32_(lds_T16, wn * 16u + lrc,  0u),
                lds_load_f16x16_bk32_(lds_A,   j_loc,           0u), u_acc);
            u_acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(
                lds_load_f16x16_bk32_(lds_T16, wn * 16u + lrc, 16u),
                lds_load_f16x16_bk32_(lds_A,   j_loc,          16u), u_acc);
            #pragma unroll
            for (u32 ii = 0u; ii < 8u; ++ii) {
                const u32 row16 = lh + ii * 2u;
                const u32 r = wn * 16u + row16;
                const float ws_tot = ws_own[ii] + lds_Bf[rd_off + row16 * 64u + j_loc];
                qs_own[ii] += lds_R[rd_off + row16 * 64u + j_loc];
                lds_Bf[r * 64u + j_loc] = (r < clen) ? (u_acc[ii] * (1.0f / 256.0f) - ws_tot) : 0.0f;
            }
        }
        BARRIER();

        // 6c. Load D from lds_Bf -> pack D_hi/D_lo in registers, compute M @ (D_hi+D_lo) -> Y_out,
        //     AND ALL 256 threads directly load L1-hot K -> K_dec_T in lds_A!
        f16x16 d0_hi, d0_lo, d1_hi, d1_lo;
        float d_sc;
        {
            f32x8 d0, d1;
            float dmx = 0.0f;
            #pragma unroll
            for (u32 ii = 0u; ii < 8u; ++ii) {
                const float v0 = lds_Bf[( 0u + lh + ii * 2u) * 64u + j_loc];
                const float v1 = lds_Bf[(16u + lh + ii * 2u) * 64u + j_loc];
                d0[ii] = v0; d1[ii] = v1;
                dmx = fmaxf_(dmx, fmaxf_(fabsf(v0), fabsf(v1)));
            }
            {
                union { float f; u32 u; } a, b;
                a.f = dmx;
                b.u = (u32)__builtin_amdgcn_ds_bpermute((int)partner, (int)a.u);
                dmx = fmaxf_(dmx, b.f);
            }
            d_sc = (dmx > 1e-25f) ? (dmx * (1.0f / 256.0f)) : 1.0f;
            const float d_inv = (dmx > 1e-25f) ? (256.0f * fast_rcp_nr_(dmx)) : 0.0f;
            w8b_pack_f32x8_hi_lo_(d0, d_inv, lane, &d0_hi, &d0_lo);
            w8b_pack_f32x8_hi_lo_(d1, d_inv, lane, &d1_hi, &d1_lo);
        }
        {
            f32x8 yi = {0,0,0,0,0,0,0,0}, yl = {0,0,0,0,0,0,0,0};
            {
                const f16x16 fm0 = lds_load_f16x16_bk32_(lds_M16, wn * 16u + lrc, 0u);
                const f16x16 fm0l = lds_load_f16x16_bk32_(lds_M16_lo, wn * 16u + lrc, 0u);
                yi = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fm0,  d0_hi, yi);
                yl = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fm0,  d0_lo, yl);
                yl = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fm0l, d0_hi, yl);
            }
            if (wn == 1u) {
                const f16x16 fm1 = lds_load_f16x16_bk32_(lds_M16, 16u + lrc, 16u);
                const f16x16 fm1l = lds_load_f16x16_bk32_(lds_M16_lo, 16u + lrc, 16u);
                yi = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fm1,  d1_hi, yi);
                yl = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fm1,  d1_lo, yl);
                yl = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fm1l, d1_hi, yl);
            }
            const u64 y_stride = (u64)H * 128u;
            __attribute__((address_space(1))) float * yp = out_p + (((u64)seq * nt + t0 + wn * 16u + lh) * H + h) * 128u + j_glb;
            #pragma unroll
            for (u32 ii = 0u; ii < 8u; ++ii) {
                const u32 r = wn * 16u + lh + ii * 2u;
                if (r < clen) {
                    yp[(u64)(ii * 2u) * y_stride] = (qs_own[ii] + (yi[ii] + yl[ii] * (1.0f / 2048.0f)) * (d_sc * (1.0f / 16.0f))) * out_scale;
                }
            }
            // Single branchless L1-hot K -> K_dec_T into lds_A!
            const u32 ki   = tid & 127u;
            const u32 half = tid >> 7;
            const u32 sw_b = (ki >> 2) & 3u;
            w8b_cptr_t kp_base = k_seq + (u64)t0 * k_nb2 + (u64)ki * 4u;
            #pragma clang loop unroll(disable)
            for (u32 r8 = 0u; r8 < 2u; ++r8) {
                const u32 r4 = half * 2u + r8;
                const u32 rb = r4 * 8u;
                u32 pk[4], pkl[4];
                #pragma unroll
                for (u32 q = 0u; q < 4u; ++q) {
                    const u32 r0 = rb + 2u * q, r1 = rb + 2u * q + 1u;
                    const u32 s0 = (r0 < clen) ? r0 : 0u;
                    const u32 s1 = (r1 < clen) ? r1 : 0u;
                    const float k0 = *(const __attribute__((address_space(1))) float *)(kp_base + (u64)s0 * k_nb2) * (lds_kl2[r0] * lds_ege[r0] * 64.0f);
                    const float k1 = *(const __attribute__((address_space(1))) float *)(kp_base + (u64)s1 * k_nb2) * (lds_kl2[r1] * lds_ege[r1] * 64.0f);
                    const f16 kh0 = (f16)k0, kh1 = (f16)k1;
                    pk[q]  = pack_f16x2_(k0, k1);
                    pkl[q] = pack_f16x2_((k0 - (float)kh0) * 2048.0f, (k1 - (float)kh1) * 2048.0f);
                }
                const u32 koff = ki * 32u + (r4 ^ sw_b) * 8u;
                *(__attribute__((address_space(3))) u32x4 *)(lds_A  + koff) = (u32x4){pk[0],  pk[1],  pk[2],  pk[3]};
                *(__attribute__((address_space(3))) u32x4 *)(lds_Rh + koff) = (u32x4){pkl[0], pkl[1], pkl[2], pkl[3]};
            }
        }
        BARRIER();

        // 7. Update st_0..st_3 = exp_G_end * st + K_dec_T @ (D_hi + D_lo) (16 WMMAs/warp, ONE hi+lo pair per ks!)
        {
            const u32 kb = wn * 64u;
            const float exp_G_end = lds_exp_end[0];
            const float d_k = d_sc * (1.0f / 64.0f);
            __builtin_amdgcn_s_setprio(1);
            {
                const f16x16 fk0  = lds_load_f16x16_bk32_(lds_A,  kb +  0u + lrc,  0u);
                const f16x16 fk1  = lds_load_f16x16_bk32_(lds_A,  kb +  0u + lrc, 16u);
                const f16x16 fk0l = lds_load_f16x16_bk32_(lds_Rh, kb +  0u + lrc,  0u);
                const f16x16 fk1l = lds_load_f16x16_bk32_(lds_Rh, kb +  0u + lrc, 16u);
                f32x8 h = {0,0,0,0,0,0,0,0}, l = {0,0,0,0,0,0,0,0};
                h = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fk0,  d0_hi, h);
                h = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fk1,  d1_hi, h);
                l = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fk0,  d0_lo, l);
                l = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fk1,  d1_lo, l);
                l = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fk0l, d0_hi, l);
                l = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fk1l, d1_hi, l);
                st_0 = st_0 * exp_G_end + (h + l * (1.0f / 2048.0f)) * d_k;
            }
            {
                const f16x16 fk0  = lds_load_f16x16_bk32_(lds_A,  kb + 16u + lrc,  0u);
                const f16x16 fk1  = lds_load_f16x16_bk32_(lds_A,  kb + 16u + lrc, 16u);
                const f16x16 fk0l = lds_load_f16x16_bk32_(lds_Rh, kb + 16u + lrc,  0u);
                const f16x16 fk1l = lds_load_f16x16_bk32_(lds_Rh, kb + 16u + lrc, 16u);
                f32x8 h = {0,0,0,0,0,0,0,0}, l = {0,0,0,0,0,0,0,0};
                h = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fk0,  d0_hi, h);
                h = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fk1,  d1_hi, h);
                l = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fk0,  d0_lo, l);
                l = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fk1,  d1_lo, l);
                l = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fk0l, d0_hi, l);
                l = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fk1l, d1_hi, l);
                st_1 = st_1 * exp_G_end + (h + l * (1.0f / 2048.0f)) * d_k;
            }
            {
                const f16x16 fk0  = lds_load_f16x16_bk32_(lds_A,  kb + 32u + lrc,  0u);
                const f16x16 fk1  = lds_load_f16x16_bk32_(lds_A,  kb + 32u + lrc, 16u);
                const f16x16 fk0l = lds_load_f16x16_bk32_(lds_Rh, kb + 32u + lrc,  0u);
                const f16x16 fk1l = lds_load_f16x16_bk32_(lds_Rh, kb + 32u + lrc, 16u);
                f32x8 h = {0,0,0,0,0,0,0,0}, l = {0,0,0,0,0,0,0,0};
                h = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fk0,  d0_hi, h);
                h = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fk1,  d1_hi, h);
                l = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fk0,  d0_lo, l);
                l = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fk1,  d1_lo, l);
                l = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fk0l, d0_hi, l);
                l = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fk1l, d1_hi, l);
                st_2 = st_2 * exp_G_end + (h + l * (1.0f / 2048.0f)) * d_k;
            }
            {
                const f16x16 fk0  = lds_load_f16x16_bk32_(lds_A,  kb + 48u + lrc,  0u);
                const f16x16 fk1  = lds_load_f16x16_bk32_(lds_A,  kb + 48u + lrc, 16u);
                const f16x16 fk0l = lds_load_f16x16_bk32_(lds_Rh, kb + 48u + lrc,  0u);
                const f16x16 fk1l = lds_load_f16x16_bk32_(lds_Rh, kb + 48u + lrc, 16u);
                f32x8 h = {0,0,0,0,0,0,0,0}, l = {0,0,0,0,0,0,0,0};
                h = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fk0,  d0_hi, h);
                h = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fk1,  d1_hi, h);
                l = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fk0,  d0_lo, l);
                l = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fk1,  d1_lo, l);
                l = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fk0l, d0_hi, l);
                l = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fk1l, d1_hi, l);
                st_3 = st_3 * exp_G_end + (h + l * (1.0f / 2048.0f)) * d_k;
            }
            __builtin_amdgcn_s_setprio(0);
        }
        BARRIER();
    }

    // Store final state S_out (coalesced f32x4 via free lds_A/lds_B!)
    {
        const u32 tid0  = LID_X();
        const u32 lane0 = tid0 & 31u;
        const u32 wid0  = tid0 >> 5;
        const u32 wm0   = wid0 & 3u;
        const u32 wn0   = wid0 >> 2;
        const u32 lr0   = lane0 & 15u;
        const u32 lh0   = lane0 >> 4;
        if ((((u64)s_out) & 15u) == 0u) {
            __attribute__((address_space(3))) float * lds_Af = (__attribute__((address_space(3))) float *)lds_A;
            __attribute__((address_space(3))) float * lds_Bf = (__attribute__((address_space(3))) float *)lds_B;
            const u32 r_st = tid0 >> 5;
            const u32 c_st = tid0 & 31u;
            const u32 sw0  = c_st ^ (r_st & 7u);
            __attribute__((address_space(1))) f32x4 * s4 = (__attribute__((address_space(1))) f32x4 *)(s_out + (u64)jbase * 128u);
            if (wm0 < 2u) {
                __attribute__((address_space(3))) float * wp = ((wm0 == 0u) ? lds_Af : lds_Bf) + lr0 * 128u;
                const u32 swr = lr0 & 7u;
                const u32 d_base = wn0 * 64u;
                #pragma unroll
                for (u32 ii = 0u; ii < 8u; ++ii) {
                    const u32 d0 = d_base + lh0 + ii * 2u;
                    const u32 c4a = ((d0 +  0u) >> 2) ^ swr, sub = d0 & 3u;
                    const u32 c4b = ((d0 + 16u) >> 2) ^ swr;
                    const u32 c4c = ((d0 + 32u) >> 2) ^ swr;
                    const u32 c4d = ((d0 + 48u) >> 2) ^ swr;
                    wp[(c4a << 2) + sub] = st_0[ii]; wp[(c4b << 2) + sub] = st_1[ii];
                    wp[(c4c << 2) + sub] = st_2[ii]; wp[(c4d << 2) + sub] = st_3[ii];
                }
            }
            BARRIER();
            s4[r_st * 32u + c_st]        = ((__attribute__((address_space(3))) f32x4 *)lds_Af)[r_st * 32u + sw0];
            s4[(r_st + 8u) * 32u + c_st] = ((__attribute__((address_space(3))) f32x4 *)lds_Af)[(r_st + 8u) * 32u + sw0];
            s4[(r_st + 16u) * 32u + c_st] = ((__attribute__((address_space(3))) f32x4 *)lds_Bf)[r_st * 32u + sw0];
            s4[(r_st + 24u) * 32u + c_st] = ((__attribute__((address_space(3))) f32x4 *)lds_Bf)[(r_st + 8u) * 32u + sw0];
            BARRIER();
            if (wm0 >= 2u) {
                __attribute__((address_space(3))) float * wp = ((wm0 == 2u) ? lds_Af : lds_Bf) + lr0 * 128u;
                const u32 swr = lr0 & 7u;
                const u32 d_base = wn0 * 64u;
                #pragma unroll
                for (u32 ii = 0u; ii < 8u; ++ii) {
                    const u32 d0 = d_base + lh0 + ii * 2u;
                    const u32 c4a = ((d0 +  0u) >> 2) ^ swr, sub = d0 & 3u;
                    const u32 c4b = ((d0 + 16u) >> 2) ^ swr;
                    const u32 c4c = ((d0 + 32u) >> 2) ^ swr;
                    const u32 c4d = ((d0 + 48u) >> 2) ^ swr;
                    wp[(c4a << 2) + sub] = st_0[ii]; wp[(c4b << 2) + sub] = st_1[ii];
                    wp[(c4c << 2) + sub] = st_2[ii]; wp[(c4d << 2) + sub] = st_3[ii];
                }
            }
            BARRIER();
            s4[(r_st + 32u) * 32u + c_st] = ((__attribute__((address_space(3))) f32x4 *)lds_Af)[r_st * 32u + sw0];
            s4[(r_st + 40u) * 32u + c_st] = ((__attribute__((address_space(3))) f32x4 *)lds_Af)[(r_st + 8u) * 32u + sw0];
            s4[(r_st + 48u) * 32u + c_st] = ((__attribute__((address_space(3))) f32x4 *)lds_Bf)[r_st * 32u + sw0];
            s4[(r_st + 56u) * 32u + c_st] = ((__attribute__((address_space(3))) f32x4 *)lds_Bf)[(r_st + 8u) * 32u + sw0];
        } else {
            const u32 jg0 = jbase + wm0 * 16u + lr0;
            __attribute__((address_space(1))) float * sp = s_out + (u64)jg0 * 128u + wn0 * 64u;
            #pragma unroll
            for (u32 ii = 0u; ii < 8u; ++ii) {
                const u32 d0 = lh0 + ii * 2u;
                sp[ 0u + d0] = st_0[ii]; sp[16u + d0] = st_1[ii];
                sp[32u + d0] = st_2[ii]; sp[48u + d0] = st_3[ii];
            }
        }
    }
""", attrs="amdgpu_flat_work_group_size(256, 256), amdgpu_waves_per_eu(8, 8)"))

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
                    {dst_var} = *(const __attribute__((address_space(1))) u32x4 *)(a_b + (u64){row_var} * a_nb1 + (u64)k0_ * 2u);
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
                    f32x4 v0 = *(const __attribute__((address_space(1))) f32x4 *)fp;
                    f32x4 v1 = *(const __attribute__((address_space(1))) f32x4 *)(fp + 4u);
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
        "u64 b_nb1", "u64 b_nb2", "u64 b_nb3"
    ]
    def w8b_b_load_slow_(tok_var, kb_var, g4_var, dst_var):
        return f"""            u32x4 {dst_var} = {{0,0,0,0}};
            {{
                const u32 bk0_ = ({kb_var}) + {g4_var} * 8u;
                if ({tok_var} < m && bk0_ + 8u <= k) {{
                    {dst_var} = *(const __attribute__((address_space(1))) u32x4 *)(b_b + (u64){tok_var} * b_nb1 + (u64)bk0_ * 2u);
                }} else if ({tok_var} < m) {{
                    const __attribute__((address_space(1))) u16 * bp_ = (const __attribute__((address_space(1))) u16 *)(b_b + (u64){tok_var} * b_nb1);
                    u16 tb_[8];
                    #pragma unroll
                    for (u32 j = 0u; j < 8u; ++j) tb_[j] = (bk0_ + j < k) ? bp_[bk0_ + j] : (u16)0u;
                    {dst_var} = (u32x4){{(u32)tb_[0]|((u32)tb_[1]<<16),(u32)tb_[2]|((u32)tb_[3]<<16),(u32)tb_[4]|((u32)tb_[5]<<16),(u32)tb_[6]|((u32)tb_[7]<<16)}};
                }}
            }}"""
    def w8b_a_raw_split_(tname, row_ptr_e, kb_e, pfx):
        if tname in ("f16", "bf16"):
            ld = f"                u32x4 {pfx}v = *(const __attribute__((address_space(1))) u32x4 *)({row_ptr_e} + (u64)({kb_e}) * 2u);"
            pk = lambda dst: f"                {dst} = {pfx}v;"
            return ld, pk
        if tname == "f32":
            ld = f"""                const __attribute__((address_space(1))) float * {pfx}fp = (const __attribute__((address_space(1))) float *)({row_ptr_e} + (u64)({kb_e}) * 4u);
                f32x4 {pfx}0 = *(const __attribute__((address_space(1))) f32x4 *){pfx}fp;
                f32x4 {pfx}1 = *(const __attribute__((address_space(1))) f32x4 *)({pfx}fp + 4u);"""
            pk = lambda dst: f"                {dst} = (u32x4){{pack_f16x2_({pfx}0[0],{pfx}0[1]),pack_f16x2_({pfx}0[2],{pfx}0[3]),pack_f16x2_({pfx}1[0],{pfx}1[1]),pack_f16x2_({pfx}1[2],{pfx}1[3])}};"
            return ld, pk
        if tname == "q8_0":
            ld = f"""                w8b_cptr_t {pfx}bp = ({row_ptr_e}) + (u64)(({kb_e}) >> 5) * 34u;
                u16 {pfx}d = *(const __attribute__((address_space(1))) u16_u *){pfx}bp;
                u32x2 {pfx}q = *(const __attribute__((address_space(1))) wmma_u32x2_u *)({pfx}bp + 2u + g4 * 8u);"""
            pk = lambda dst: f"""                {{
                    union {{ u16 u; f16 f; }} hd_; hd_.u = {pfx}d;
                    f16x2 d2_ = {{hd_.f, hd_.f}};
                    u32x2 p0_ = w9b_pack_q8_({pfx}q[0], d2_), p1_ = w9b_pack_q8_({pfx}q[1], d2_);
                    {dst} = (u32x4){{p0_[0], p0_[1], p1_[0], p1_[1]}};
                }}"""
            return ld, pk
        raise ValueError(tname)

    for tname in ("bf16", "f16", "f32"):
        is_bf = (tname == "bf16")
        vt = "i16x16" if is_bf else "f16x16"
        wi = "__builtin_amdgcn_wmma_f32_16x16x16_bf16_w32" if is_bf else "__builtin_amdgcn_wmma_f32_16x16x16_f16_w32"
        lf = "lds_ld2_i16_" if is_bf else "lds_ld2_f16_"
        a_col_add = " + (u64)(g4 * 8u) * 4u" if tname == "f32" else " + (u64)(g4 * 8u) * 2u"

        def sk64_slice(buf_expr, ks_v):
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

        ld_p0, pk_p0 = w8b_a_raw_split_(tname, "a_row0", "kb", "p0_")
        ld_p1, pk_p1 = w8b_a_raw_split_(tname, "a_row1", "kb", "p1_")
        ld_n0, pk_n0 = w8b_a_raw_split_(tname, "a_row0", "kbn", "n0_")
        ld_n1, pk_n1 = w8b_a_raw_split_(tname, "a_row1", "kbn", "n1_")

        body_sk64 = f"""
    __attribute__((address_space(3), aligned(16))) static f16 la[2 * 64 * 32]; // 8192 B
    __attribute__((address_space(3), aligned(16))) static f16 lb[2 * 64 * 32]; // 8192 B (total 16 KB -> 4 WGs/CU!)
    const u32 tid  = LID_X();
    const u32 wid  = tid >> 5;
    const u32 lane = tid & 31u;
    const u32 sr0  = tid >> 2;   // 0..31 (32 rows per pass x 2 passes = 64 rows!)
    const u32 g4   = tid & 3u;   // 0..3 (8 elems each = 32 cols)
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
        if (full_tile) {{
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
{sk64_slice("cur", 0)}
                    u32x4 pa0;
{pk_n0("pa0")}
                    *(__attribute__((address_space(3))) u32x4 *)(la + nxt * 2048u + s_off) = pa0;
                    *(__attribute__((address_space(3))) u32x4 *)(lb + nxt * 2048u + s_off) = pb0;
                }}
                {{
{ld_n1}
                    u32x4 pb1 = *(const __attribute__((address_space(1))) u32x4 *)(b_row1 + (u64)kbn * 2u);
{sk64_slice("cur", 16)}
                    u32x4 pa1;
{pk_n1("pa1")}
                    *(__attribute__((address_space(3))) u32x4 *)(la + nxt * 2048u + s_off + 32u*32u) = pa1;
                    *(__attribute__((address_space(3))) u32x4 *)(lb + nxt * 2048u + s_off + 32u*32u) = pb1;
                }}
                BARRIER();
                cur = nxt;
            }}
{sk64_slice("cur", 0)}
{sk64_slice("cur", 16)}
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
{sk64_slice("0u", 0)}
{sk64_slice("0u", 16)}
                BARRIER();
            }}
        }}
    }}

    // Store contiguous partial [sk_id, bz, tok, row] into scratch!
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
        out.append(emit_kernel(f"k_wmma_64_sk_{tname}", sk64_params, body_sk64,
                               attrs="amdgpu_flat_work_group_size(128, 128)"))

    # =========================================================================
    # TARGET 3B: DOUBLE-BUFFERED 128x128 2-WG/CU WMMA (32,768 B LDS -> 80 CONCURRENT WGs!)
    #   Saturates 40 CUs on starved wgs_256 < 40 (e.g., n=2048 m=512 -> gx=64 in 1 wave!)
    # =========================================================================
    db128_params = [
        "w8b_cptr_t a", "w8b_cptr_t b", "w8b_ptr_t c",
        "u32 n", "u32 m", "u32 k", "u32 n_tiles",
        "u32 batch2", "u32 r2", "u32 r3",
        "u64 a_nb1", "u64 a_nb2", "u64 a_nb3",
        "u64 b_nb1", "u64 b_nb2", "u64 b_nb3",
        "u64 c_nb0", "u64 c_nb1", "u64 c_nb2", "u64 c_nb3",
        "w8b_cptr_t sa"
    ]
    for tname in ("bf16", "f16", "q8_0"):
        is_bf = (tname == "bf16")
        vt = "i16x16" if is_bf else "f16x16"
        wi = "__builtin_amdgcn_wmma_f32_16x16x16_bf16_w32" if is_bf else "__builtin_amdgcn_wmma_f32_16x16x16_f16_w32"
        lf = "lds_ld2_i16_" if is_bf else "lds_ld2_f16_"
        a_col_add = " + (u64)(g4 * 8u) * 2u" if tname in ("f16", "bf16") else ""
        a_al_chk = " && ((((u64)a_b | a_nb1) & 15u) == 0u)" if tname in ("f16", "bf16") else ""
        koff128 = "((nk >= 32u) ? ((m_tile * 7u) & 31u) : ((nk >= 16u) ? ((m_tile * 7u) & 15u) : 0u))" if tname in ("f16", "bf16") else "0u"

        def db128_slice(buf_expr, ks_v):
            c0 = f"(({ks_v // 8}u ^ sw_r) * 8u)"
            c1 = f"(({ks_v // 8 + 1}u ^ sw_r) * 8u)"
            return f"""                {{
                    const __attribute__((address_space(3))) f16 * ap0 = la + ({buf_expr}) * 4096u + a_r_off + {c0};
                    const __attribute__((address_space(3))) f16 * ap1 = la + ({buf_expr}) * 4096u + a_r_off + {c1};
                    const __attribute__((address_space(3))) f16 * bp0 = lb + ({buf_expr}) * 4096u + b_r_off + {c0};
                    const __attribute__((address_space(3))) f16 * bp1 = lb + ({buf_expr}) * 4096u + b_r_off + {c1};
                    {vt} fa0 = {lf}(ap0,           ap1);
                    {vt} fa1 = {lf}(ap0 + 16u*32u, ap1 + 16u*32u);
                    {vt} fb_c = {lf}(bp0,           bp1);
                    {vt} fb_n = {lf}(bp0 + 16u*32u, bp1 + 16u*32u);
                    __builtin_amdgcn_s_setprio(1);
                    acc00 = {wi}(fb_c, fa0, acc00); acc01 = {wi}(fb_c, fa1, acc01);
                    __builtin_amdgcn_s_setprio(0);
                    fb_c = {lf}(bp0 + 32u*32u, bp1 + 32u*32u);
                    __builtin_amdgcn_s_setprio(1);
                    acc10 = {wi}(fb_n, fa0, acc10); acc11 = {wi}(fb_n, fa1, acc11);
                    __builtin_amdgcn_s_setprio(0);
                    fb_n = {lf}(bp0 + 48u*32u, bp1 + 48u*32u);
                    __builtin_amdgcn_s_setprio(1);
                    acc20 = {wi}(fb_c, fa0, acc20); acc21 = {wi}(fb_c, fa1, acc21);
                    acc30 = {wi}(fb_n, fa0, acc30); acc31 = {wi}(fb_n, fa1, acc31);
                    __builtin_amdgcn_s_setprio(0);
                }}"""

        ld_p0, pk_p0 = w8b_a_raw_split_(tname, "a_row0", "kb0", "p0_")
        ld_p1, pk_p1 = w8b_a_raw_split_(tname, "a_row1", "kb0", "p1_")
        ld_n0, pk_n0 = w8b_a_raw_split_(tname, "a_row0", "kbn", "n0_")
        ld_n1, pk_n1 = w8b_a_raw_split_(tname, "a_row1", "kbn", "n1_")

        body_db128 = f"""
    __attribute__((address_space(3), aligned(16))) static f16 la[2 * 128 * 32]; // 16384 B
    __attribute__((address_space(3), aligned(16))) static f16 lb[2 * 128 * 32]; // 16384 B (32768 B exact -> 2 WGs/CU!)
    const u32 tid  = LID_X();
    const u32 wid  = tid >> 5;
    const u32 lane = tid & 31u;
    const u32 sr0  = tid >> 2;   // 0..63 (64 rows/pass x 2 passes = 128 rows!)
    const u32 g4   = tid & 3u;
    const u32 sw_s = (sr0 >> 1) & 3u;
    const u32 s_off = sr0 * 32u + (g4 ^ sw_s) * 8u;

    const u32 wg      = WG_X();
    const u32 m_tiles = (n + 127u) / 128u;
    const u32 grp_sz  = (n_tiles <= 2u) ? 16u : 8u;
    const u32 grp_wgs = grp_sz * n_tiles;
    const u32 grp_id  = wg / grp_wgs;
    const u32 first_m = grp_id * grp_sz;
    const u32 grp_m   = (m_tiles - first_m < grp_sz) ? (m_tiles - first_m) : grp_sz;
    const u32 in_grp  = wg - grp_id * grp_wgs;
    const u32 m_tile  = first_m + (in_grp % grp_m);
    const u32 nt_raw  = in_grp / grp_m;
    const u32 n_tile  = (grp_id & 1u) ? (n_tiles - 1u - nt_raw) : nt_raw;
    const u32 bz      = WG_Z();
    const u32 b2      = bz % batch2;
    const u32 b3      = bz / batch2;
    w8b_cptr_t a_b = a + (u64)(b2 / r2) * a_nb2 + (u64)(b3 / r3) * a_nb3;
    w8b_cptr_t b_b = b + (u64)b2 * b_nb2 + (u64)b3 * b_nb3;
    w8b_ptr_t  c_b = c + (u64)b2 * c_nb2 + (u64)b3 * c_nb3;

    const u32 wm  = wid & 3u;   // 4 M-warps x 32 = 128
    const u32 wn  = wid >> 2;   // 2 N-warps x 64 = 128
    const u32 lrc = lane & 15u;
    const u32 lh  = lane >> 4;
    const u32 sw_r = (lrc >> 1) & 3u;
    const u32 a_r_off = (wm * 32u + lrc) * 32u;
    const u32 b_r_off = (wn * 64u + lrc) * 32u;
    f32x8 acc00 = {{0,0,0,0,0,0,0,0}}, acc01 = {{0,0,0,0,0,0,0,0}};
    f32x8 acc10 = {{0,0,0,0,0,0,0,0}}, acc11 = {{0,0,0,0,0,0,0,0}};
    f32x8 acc20 = {{0,0,0,0,0,0,0,0}}, acc21 = {{0,0,0,0,0,0,0,0}};
    f32x8 acc30 = {{0,0,0,0,0,0,0,0}}, acc31 = {{0,0,0,0,0,0,0,0}};

    const u32 row0 = m_tile * 128u + sr0;
    const u32 row1 = row0 + 64u;
    const u32 tok0 = n_tile * 128u + sr0;
    const u32 tok1 = tok0 + 64u;
    const u32 nk   = (k + 31u) >> 5;
    const bool m_full = (m_tile * 128u + 128u <= n);
    const bool n_full = (n_tile * 128u + 128u <= m);
    const bool full_tile = m_full && n_full && ((k & 31u) == 0u) && ((((u64)b_b | b_nb1) & 15u) == 0u){a_al_chk};

    if (nk > 0u) {{
        if (full_tile) {{
            w8b_cptr_t a_row0 = a_b + (u64)row0 * a_nb1{a_col_add};
            w8b_cptr_t a_row1 = a_row0 + 64ULL * a_nb1;
            w8b_cptr_t b_row0 = b_b + (u64)tok0 * b_nb1 + (u64)(g4 * 8u) * 2u;
            w8b_cptr_t b_row1 = b_row0 + 64ULL * b_nb1;
            const u32 k_off = {koff128};
            {{
                const u32 kb0 = k_off << 5;
{ld_p0}
{ld_p1}
                u32x4 pb0 = *(const __attribute__((address_space(1))) u32x4 *)(b_row0 + (u64)kb0 * 2u);
                u32x4 pb1 = *(const __attribute__((address_space(1))) u32x4 *)(b_row1 + (u64)kb0 * 2u);
                u32x4 pa0, pa1;
{pk_p0("pa0")}
{pk_p1("pa1")}
                *(__attribute__((address_space(3))) u32x4 *)(la + s_off)            = pa0;
                *(__attribute__((address_space(3))) u32x4 *)(la + s_off + 64u*32u)  = pa1;
                *(__attribute__((address_space(3))) u32x4 *)(lb + s_off)            = pb0;
                *(__attribute__((address_space(3))) u32x4 *)(lb + s_off + 64u*32u)  = pb1;
            }}
            BARRIER();
            u32 kc = k_off, cur = 0u;
            for (u32 ki = 0u; ki + 1u < nk; ++ki) {{
                u32 kn = kc + 1u; if (kn >= nk) kn -= nk;
                const u32 kbn = kn << 5;
                const u32 nxt = 1u - cur;
                {{
{ld_n0}
                    u32x4 pb0 = *(const __attribute__((address_space(1))) u32x4 *)(b_row0 + (u64)kbn * 2u);
{db128_slice("cur", 0)}
                    u32x4 pa0;
{pk_n0("pa0")}
                    *(__attribute__((address_space(3))) u32x4 *)(la + nxt * 4096u + s_off) = pa0;
                    *(__attribute__((address_space(3))) u32x4 *)(lb + nxt * 4096u + s_off) = pb0;
                }}
                {{
{ld_n1}
                    u32x4 pb1 = *(const __attribute__((address_space(1))) u32x4 *)(b_row1 + (u64)kbn * 2u);
{db128_slice("cur", 16)}
                    u32x4 pa1;
{pk_n1("pa1")}
                    *(__attribute__((address_space(3))) u32x4 *)(la + nxt * 4096u + s_off + 64u*32u) = pa1;
                    *(__attribute__((address_space(3))) u32x4 *)(lb + nxt * 4096u + s_off + 64u*32u) = pb1;
                }}
                BARRIER();
                kc = kn; cur = nxt;
            }}
{db128_slice("cur", 0)}
{db128_slice("cur", 16)}
        }} else {{
            for (u32 ki = 0u; ki < nk; ++ki) {{
                const u32 kb = ki << 5;
{w8b_a_load_bk32_(tname, "row0", "kb", "g4", "pa0", False)}
{w8b_a_load_bk32_(tname, "row1", "kb", "g4", "pa1", False)}
{w8b_b_load_slow_("tok0", "kb", "g4", "pb0")}
{w8b_b_load_slow_("tok1", "kb", "g4", "pb1")}
                *(__attribute__((address_space(3))) u32x4 *)(la + s_off)            = pa0;
                *(__attribute__((address_space(3))) u32x4 *)(la + s_off + 64u*32u)  = pa1;
                *(__attribute__((address_space(3))) u32x4 *)(lb + s_off)            = pb0;
                *(__attribute__((address_space(3))) u32x4 *)(lb + s_off + 64u*32u)  = pb1;
                BARRIER();
{db128_slice("0u", 0)}
{db128_slice("0u", 16)}
                BARRIER();
            }}
        }}
    }}

    if (sa) {{
        const float sc = *(const __attribute__((address_space(1))) float *)sa;
        #pragma unroll
        for (u32 ii = 0u; ii < 8u; ++ii) {{
            acc00[ii] *= sc; acc01[ii] *= sc; acc10[ii] *= sc; acc11[ii] *= sc;
            acc20[ii] *= sc; acc21[ii] *= sc; acc30[ii] *= sc; acc31[ii] *= sc;
        }}
    }}
    const u32 r_0 = m_tile * 128u + wm * 32u +  0u + lrc;
    const u32 r_1 = m_tile * 128u + wm * 32u + 16u + lrc;
    const u32 tb_base = n_tile * 128u + wn * 64u + lh;
    if (m_full && n_full) {{
        #pragma unroll
        for (u32 ii = 0u; ii < 8u; ++ii) {{
            const u32 t0 = tb_base +  0u + ii * 2u;
            const u32 t1 = tb_base + 16u + ii * 2u;
            const u32 t2 = tb_base + 32u + ii * 2u;
            const u32 t3 = tb_base + 48u + ii * 2u;
            *(__attribute__((address_space(1))) float *)(c_b + (u64)t0 * c_nb1 + (u64)r_0 * c_nb0) = acc00[ii];
            *(__attribute__((address_space(1))) float *)(c_b + (u64)t0 * c_nb1 + (u64)r_1 * c_nb0) = acc01[ii];
            *(__attribute__((address_space(1))) float *)(c_b + (u64)t1 * c_nb1 + (u64)r_0 * c_nb0) = acc10[ii];
            *(__attribute__((address_space(1))) float *)(c_b + (u64)t1 * c_nb1 + (u64)r_1 * c_nb0) = acc11[ii];
            *(__attribute__((address_space(1))) float *)(c_b + (u64)t2 * c_nb1 + (u64)r_0 * c_nb0) = acc20[ii];
            *(__attribute__((address_space(1))) float *)(c_b + (u64)t2 * c_nb1 + (u64)r_1 * c_nb0) = acc21[ii];
            *(__attribute__((address_space(1))) float *)(c_b + (u64)t3 * c_nb1 + (u64)r_0 * c_nb0) = acc30[ii];
            *(__attribute__((address_space(1))) float *)(c_b + (u64)t3 * c_nb1 + (u64)r_1 * c_nb0) = acc31[ii];
        }}
    }} else {{
        #pragma unroll
        for (u32 ii = 0u; ii < 8u; ++ii) {{
            const u32 t0 = tb_base +  0u + ii * 2u;
            const u32 t1 = tb_base + 16u + ii * 2u;
            const u32 t2 = tb_base + 32u + ii * 2u;
            const u32 t3 = tb_base + 48u + ii * 2u;
            if (t0 < m) {{ if (r_0 < n) *(__attribute__((address_space(1))) float *)(c_b + (u64)t0 * c_nb1 + (u64)r_0 * c_nb0) = acc00[ii]; if (r_1 < n) *(__attribute__((address_space(1))) float *)(c_b + (u64)t0 * c_nb1 + (u64)r_1 * c_nb0) = acc01[ii]; }}
            if (t1 < m) {{ if (r_0 < n) *(__attribute__((address_space(1))) float *)(c_b + (u64)t1 * c_nb1 + (u64)r_0 * c_nb0) = acc10[ii]; if (r_1 < n) *(__attribute__((address_space(1))) float *)(c_b + (u64)t1 * c_nb1 + (u64)r_1 * c_nb0) = acc11[ii]; }}
            if (t2 < m) {{ if (r_0 < n) *(__attribute__((address_space(1))) float *)(c_b + (u64)t2 * c_nb1 + (u64)r_0 * c_nb0) = acc20[ii]; if (r_1 < n) *(__attribute__((address_space(1))) float *)(c_b + (u64)t2 * c_nb1 + (u64)r_1 * c_nb0) = acc21[ii]; }}
            if (t3 < m) {{ if (r_0 < n) *(__attribute__((address_space(1))) float *)(c_b + (u64)t3 * c_nb1 + (u64)r_0 * c_nb0) = acc30[ii]; if (r_1 < n) *(__attribute__((address_space(1))) float *)(c_b + (u64)t3 * c_nb1 + (u64)r_1 * c_nb0) = acc31[ii]; }}
        }}
    }}
"""
        out.append(emit_kernel(f"k_wmma_128x128_db_{tname}", db128_params, body_db128,
                               attrs="amdgpu_flat_work_group_size(256, 256)"))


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
    w8b_cptr_t s_in_h = s_in + (u64)(u32)slot_in * s_nb3 + (u64)h * s_nb2;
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
        if (my_r < nr) {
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

    # =========================================================================
    # TARGET 4B: LDS-CACHED 8-J-ROW EXACT F32 GLA (S=128, BJ=32 -> 64 WGs, 26.6 KB LDS -> 2 WGs/CU!)
    #   4x fewer redundant k/q/g DRAM reads + 2x higher arithmetic intensity + coalesced f32x4 flush!
    # =========================================================================
    out.append(emit_kernel("k_gla_fast128_lds_f32",
        ["w8b_cptr_t k_p", "w8b_cptr_t v_p", "w8b_cptr_t q_p", "w8b_cptr_t g_p",
         "w8b_cptr_t s_in_p", "w8b_ptr_t dst_p",
         "u32 H", "u32 T", "u32 ns", "u32 nt", "float scale"], r"""
    __attribute__((address_space(3), aligned(16))) static float lds_k[16 * 128];  // 8192 B
    __attribute__((address_space(3), aligned(16))) static float lds_q[16 * 128];  // 8192 B
    __attribute__((address_space(3), aligned(16))) static float lds_g[16 * 128];  // 8192 B
    __attribute__((address_space(3), aligned(16))) static float lds_y[16 * 32];   // 2048 B (total 26,624 B <= 32 KB -> 2 WGs/CU!)

    const u32 tid  = LID_X();
    const u32 lane = tid & 31u;
    const u32 wid  = tid >> 5;
    const u32 wg   = WG_X();
    const u32 jwg  = wg & 3u;     // 4 WGs/head x 32 j-rows = 128!
    const u32 hs   = wg >> 2;
    const u32 h    = hs % H;
    const u32 seq  = hs / H;
    if (seq >= ns) return;

    const u32 jbase_wg = jwg * 32u;
    const u32 jbase    = jbase_wg + wid * 8u;
    const u32 c4       = lane * 4u;
    const u64 out_elems = (u64)128u * H * T;
    const __attribute__((address_space(1))) float * kp  = (const __attribute__((address_space(1))) float *)k_p;
    const __attribute__((address_space(1))) float * vp  = (const __attribute__((address_space(1))) float *)v_p;
    const __attribute__((address_space(1))) float * qp  = (const __attribute__((address_space(1))) float *)q_p;
    const __attribute__((address_space(1))) float * gp  = (const __attribute__((address_space(1))) float *)g_p;
    const __attribute__((address_space(1))) float * s0_in = (const __attribute__((address_space(1))) float *)s_in_p + ((u64)seq * H + h) * 16384u;
    __attribute__((address_space(1))) float * dst       = (__attribute__((address_space(1))) float *)dst_p;
    __attribute__((address_space(1))) float * s0_out    = dst + out_elems + ((u64)seq * H + h) * 16384u;

    // 8 j-rows/warp x 4 floats/lane = 32 VGPRs of state (canonical state[i*128+j] via 4x4 reg transpose!)
    f32x4 a0 = *(const __attribute__((address_space(1))) f32x4 *)(s0_in + (u64)(c4 + 0u) * 128u + jbase + 0u);
    f32x4 a1 = *(const __attribute__((address_space(1))) f32x4 *)(s0_in + (u64)(c4 + 1u) * 128u + jbase + 0u);
    f32x4 a2 = *(const __attribute__((address_space(1))) f32x4 *)(s0_in + (u64)(c4 + 2u) * 128u + jbase + 0u);
    f32x4 a3 = *(const __attribute__((address_space(1))) f32x4 *)(s0_in + (u64)(c4 + 3u) * 128u + jbase + 0u);
    f32x4 b0 = *(const __attribute__((address_space(1))) f32x4 *)(s0_in + (u64)(c4 + 0u) * 128u + jbase + 4u);
    f32x4 b1 = *(const __attribute__((address_space(1))) f32x4 *)(s0_in + (u64)(c4 + 1u) * 128u + jbase + 4u);
    f32x4 b2 = *(const __attribute__((address_space(1))) f32x4 *)(s0_in + (u64)(c4 + 2u) * 128u + jbase + 4u);
    f32x4 b3 = *(const __attribute__((address_space(1))) f32x4 *)(s0_in + (u64)(c4 + 3u) * 128u + jbase + 4u);
    f32x4 s0 = {a0[0], a1[0], a2[0], a3[0]}, s1 = {a0[1], a1[1], a2[1], a3[1]};
    f32x4 s2 = {a0[2], a1[2], a2[2], a3[2]}, s3 = {a0[3], a1[3], a2[3], a3[3]};
    f32x4 s4 = {b0[0], b1[0], b2[0], b3[0]}, s5 = {b0[1], b1[1], b2[1], b3[1]};
    f32x4 s6 = {b0[2], b1[2], b2[2], b3[2]}, s7 = {b0[3], b1[3], b2[3], b3[3]};

    const u32 t_seq = seq * nt;
    const u32 ld_t0 = tid >> 5;          // 0..3 (4 passes -> 16 tokens)
    const u32 ld_c4 = (tid & 31u) * 4u;  // 0..124 (128 floats coalesced!)

    #pragma clang loop unroll(disable)
    for (u32 tl0 = 0u; tl0 < nt; tl0 += 16u) {
        const u32 clen = (tl0 + 16u <= nt) ? 16u : (nt - tl0);
        #pragma unroll
        for (u32 p = 0u; p < 4u; ++p) {
            const u32 bt = ld_t0 + p * 4u;
            if (bt < clen) {
                const u64 base = ((u64)(t_seq + tl0 + bt) * H + h) * 128u + ld_c4;
                *(__attribute__((address_space(3))) f32x4 *)(lds_k + bt * 128u + ld_c4) = *(const __attribute__((address_space(1))) f32x4 *)(kp + base);
                *(__attribute__((address_space(3))) f32x4 *)(lds_q + bt * 128u + ld_c4) = *(const __attribute__((address_space(1))) f32x4 *)(qp + base);
                *(__attribute__((address_space(3))) f32x4 *)(lds_g + bt * 128u + ld_c4) = *(const __attribute__((address_space(1))) f32x4 *)(gp + base);
            }
        }
        BARRIER();

        #pragma clang loop unroll(disable)
        for (u32 bt = 0u; bt < clen; ++bt) {
            const u64 vbase = ((u64)(t_seq + tl0 + bt) * H + h) * 128u + jbase;
            const f32x4 va = *(const __attribute__((address_space(1))) f32x4 *)(vp + vbase);
            const f32x4 vb = *(const __attribute__((address_space(1))) f32x4 *)(vp + vbase + 4u);
            const f32x4 kv = *(const __attribute__((address_space(3))) f32x4 *)(lds_k + bt * 128u + c4);
            const f32x4 qv = *(const __attribute__((address_space(3))) f32x4 *)(lds_q + bt * 128u + c4);
            const f32x4 gv = *(const __attribute__((address_space(3))) f32x4 *)(lds_g + bt * 128u + c4);
            s0 = s0 * gv + kv * va[0]; s1 = s1 * gv + kv * va[1];
            s2 = s2 * gv + kv * va[2]; s3 = s3 * gv + kv * va[3];
            s4 = s4 * gv + kv * vb[0]; s5 = s5 * gv + kv * vb[1];
            s6 = s6 * gv + kv * vb[2]; s7 = s7 * gv + kv * vb[3];
            const float p0 = s0[0]*qv[0] + s0[1]*qv[1] + s0[2]*qv[2] + s0[3]*qv[3];
            const float p1 = s1[0]*qv[0] + s1[1]*qv[1] + s1[2]*qv[2] + s1[3]*qv[3];
            const float p2 = s2[0]*qv[0] + s2[1]*qv[1] + s2[2]*qv[2] + s2[3]*qv[3];
            const float p3 = s3[0]*qv[0] + s3[1]*qv[1] + s3[2]*qv[2] + s3[3]*qv[3];
            const float p4 = s4[0]*qv[0] + s4[1]*qv[1] + s4[2]*qv[2] + s4[3]*qv[3];
            const float p5 = s5[0]*qv[0] + s5[1]*qv[1] + s5[2]*qv[2] + s5[3]*qv[3];
            const float p6 = s6[0]*qv[0] + s6[1]*qv[1] + s6[2]*qv[2] + s6[3]*qv[3];
            const float p7 = s7[0]*qv[0] + s7[1]*qv[1] + s7[2]*qv[2] + s7[3]*qv[3];
            float y0, y1, y2, y3, y4, y5, y6, y7;
            warp_sum4_dpp_(&y0, &y1, &y2, &y3, p0, p1, p2, p3);
            warp_sum4_dpp_(&y4, &y5, &y6, &y7, p4, p5, p6, p7);
            if (lane == 0u) {
                *(__attribute__((address_space(3))) f32x4 *)(lds_y + bt * 32u + wid * 8u)      = (f32x4){y0*scale, y1*scale, y2*scale, y3*scale};
                *(__attribute__((address_space(3))) f32x4 *)(lds_y + bt * 32u + wid * 8u + 4u) = (f32x4){y4*scale, y5*scale, y6*scale, y7*scale};
            }
        }
        BARRIER();

        // Coalesced f32x4 flush: 128 thr = 16 tokens x 8 f32x4 (32 cols) in 1 SINGLE PASS!
        {
            const u32 ft = tid >> 3;         // 0..15
            const u32 fc = (tid & 7u) * 4u;  // 0..28
            if (ft < clen) {
                const u64 off = ((u64)(t_seq + tl0 + ft) * H + h) * 128u + jbase_wg + fc;
                *(__attribute__((address_space(1))) f32x4 *)(dst + off) = *(const __attribute__((address_space(3))) f32x4 *)(lds_y + ft * 32u + fc);
            }
        }
        BARRIER();
    }

    *(__attribute__((address_space(1))) f32x4 *)(s0_out + (u64)(c4 + 0u) * 128u + jbase + 0u) = (f32x4){s0[0], s1[0], s2[0], s3[0]};
    *(__attribute__((address_space(1))) f32x4 *)(s0_out + (u64)(c4 + 1u) * 128u + jbase + 0u) = (f32x4){s0[1], s1[1], s2[1], s3[1]};
    *(__attribute__((address_space(1))) f32x4 *)(s0_out + (u64)(c4 + 2u) * 128u + jbase + 0u) = (f32x4){s0[2], s1[2], s2[2], s3[2]};
    *(__attribute__((address_space(1))) f32x4 *)(s0_out + (u64)(c4 + 3u) * 128u + jbase + 0u) = (f32x4){s0[3], s1[3], s2[3], s3[3]};
    *(__attribute__((address_space(1))) f32x4 *)(s0_out + (u64)(c4 + 0u) * 128u + jbase + 4u) = (f32x4){s4[0], s5[0], s6[0], s7[0]};
    *(__attribute__((address_space(1))) f32x4 *)(s0_out + (u64)(c4 + 1u) * 128u + jbase + 4u) = (f32x4){s4[1], s5[1], s6[1], s7[1]};
    *(__attribute__((address_space(1))) f32x4 *)(s0_out + (u64)(c4 + 2u) * 128u + jbase + 4u) = (f32x4){s4[2], s5[2], s6[2], s7[2]};
    *(__attribute__((address_space(1))) f32x4 *)(s0_out + (u64)(c4 + 3u) * 128u + jbase + 4u) = (f32x4){s4[3], s5[3], s6[3], s7[3]};
""", attrs="amdgpu_flat_work_group_size(128, 128)"))

    # =========================================================================
    # TARGET 4E: 2-WG/CU BANK-FREE ow=64 x oh=8 WMMA CONV_TRANSPOSE_2D (28.3 KB LDS + BURST PREFETCH!)
    # =========================================================================
    out.append(emit_kernel("k_ct2d_wmma_16x512_f16",
        ["w8b_cptr_t w_pk", "w8b_cptr_t src", "w8b_ptr_t dst",
         "u32 KW", "u32 KH", "u32 CIN", "u32 COUT", "u32 ic_pad",
         "u32 SW", "u32 SH", "u32 OW", "u32 OH",
         "u32 n_oc_t", "u32 n_ow_t",
         "u64 s_nb1", "u64 s_nb2", "u64 s_nb3",
         "u64 d_nb1", "u64 d_nb2", "u64 d_nb3"], r"""
    // Single-buffered lds_x[10 * 66 * 18] (23,760 B, stride 18 = 9 banks -> ZERO bank conflicts!)
    // + lds_w[9 * 16 * 16] (4,608 B) = 28,368 B <= 32,768 B -> 2 WGs/CU = 16 waves/CU!!
    __attribute__((address_space(3), aligned(16))) static f16 lds_x[10 * 66 * 18];
    __attribute__((address_space(3), aligned(16))) static f16 lds_w[9 * 16 * 16];

    const u32 tid = LID_X();
    const u32 wid = tid >> 5;
    const u32 lane = tid & 31u;
    const u32 lane_rc = lane & 15u;
    const u32 lane_half = lane >> 4;
    const u32 wg = WG_X();
    const u32 oc_tile = wg % n_oc_t;
    const u32 sp_tile = wg / n_oc_t;
    const u32 ow_tile = sp_tile % n_ow_t;
    const u32 oh_tile = sp_tile / n_ow_t;
    const u32 oc_base = oc_tile * 16u;
    const u32 ow_base = ow_tile * 64u;
    const u32 oh_base = oh_tile * 8u;
    const u32 b = WG_Z();
    w8b_cptr_t src_b = src + (u64)b * s_nb3;
    w8b_ptr_t  dst_b = dst + (u64)b * d_nb3;
    const u32 k_tot = KH * KW;
    const u32 in_h = 8u + KH - 1u;
    const u32 in_w = 64u + KW - 1u;
    const i32 ix0 = (i32)ow_base - (i32)(KW - 1u) + (i32)lane;
    const i32 ix1 = ix0 + 32;
    const i32 ix2 = ix0 + 64;
    const bool ix0_ok = (ix0 >= 0 && ix0 < (i32)SW);
    const bool ix1_ok = (ix1 >= 0 && ix1 < (i32)SW);
    const bool ix2_ok = (lane + 64u < in_w && ix2 >= 0 && ix2 < (i32)SW);
    const u64 w_kstride = (u64)COUT * ic_pad * 2u;
    const u32 wl_k0 = tid >> 5;
    const u32 wl_c0 = (tid >> 1) & 15u;
    const u32 wl_f0 = (tid & 1u) * 8u;
    const bool wl_ok0 = (wl_k0 < k_tot && oc_base + wl_c0 < COUT);
    const bool wl_ok1 = (tid < 32u && 8u < k_tot && oc_base + wl_c0 < COUT);
    const u64 wl_off0 = (u64)wl_k0 * w_kstride + ((u64)(oc_base + wl_c0) * ic_pad + wl_f0) * 2u;
    const u64 wl_off1 = (u64)8u * w_kstride + ((u64)(oc_base + wl_c0) * ic_pad + wl_f0) * 2u;

    f32x8 acc0 = {0,0,0,0,0,0,0,0}, acc1 = {0,0,0,0,0,0,0,0};
    f32x8 acc2 = {0,0,0,0,0,0,0,0}, acc3 = {0,0,0,0,0,0,0,0};

    // Prologue burst load for ic0 = 0
    {
        float ra0[10], rb0[10], ra1[10], rb1[10], ra2[10], rb2[10];
        const u32 ic_a = wid, ic_b = wid + 8u;
        w8b_cptr_t sc_a = (ic_a < CIN) ? (src_b + (u64)ic_a * s_nb2) : (w8b_cptr_t)0;
        w8b_cptr_t sc_b = (ic_b < CIN) ? (src_b + (u64)ic_b * s_nb2) : (w8b_cptr_t)0;
        #pragma unroll
        for (u32 sy = 0u; sy < 10u; ++sy) {
            if (sy < in_h) {
                const i32 iy = (i32)oh_base - (i32)(KH - 1u) + (i32)sy;
                const bool h_ok = (iy >= 0 && iy < (i32)SH);
                const u64 yoff = h_ok ? (u64)(u32)iy * s_nb1 : 0ull;
                ra0[sy] = (h_ok && ix0_ok && ic_a < CIN) ? *(const __attribute__((address_space(1))) float *)(sc_a + yoff + (u64)(u32)ix0 * 4u) : 0.0f;
                rb0[sy] = (h_ok && ix0_ok && ic_b < CIN) ? *(const __attribute__((address_space(1))) float *)(sc_b + yoff + (u64)(u32)ix0 * 4u) : 0.0f;
                ra1[sy] = (h_ok && ix1_ok && ic_a < CIN) ? *(const __attribute__((address_space(1))) float *)(sc_a + yoff + (u64)(u32)ix1 * 4u) : 0.0f;
                rb1[sy] = (h_ok && ix1_ok && ic_b < CIN) ? *(const __attribute__((address_space(1))) float *)(sc_b + yoff + (u64)(u32)ix1 * 4u) : 0.0f;
                ra2[sy] = (h_ok && ix2_ok && ic_a < CIN) ? *(const __attribute__((address_space(1))) float *)(sc_a + yoff + (u64)(u32)ix2 * 4u) : 0.0f;
                rb2[sy] = (h_ok && ix2_ok && ic_b < CIN) ? *(const __attribute__((address_space(1))) float *)(sc_b + yoff + (u64)(u32)ix2 * 4u) : 0.0f;
            }
        }
        u32x4 wv0 = wl_ok0 ? *(const __attribute__((address_space(1))) u32x4_u *)(w_pk + wl_off0) : (u32x4){0,0,0,0};
        u32x4 wv1 = wl_ok1 ? *(const __attribute__((address_space(1))) u32x4_u *)(w_pk + wl_off1) : (u32x4){0,0,0,0};
        #pragma unroll
        for (u32 sy = 0u; sy < 10u; ++sy) {
            if (sy < in_h) {
                const u32 rb = sy * 66u;
                lds_x[(rb + lane) * 18u + wid]            = (f16)ra0[sy];
                lds_x[(rb + lane) * 18u + wid + 8u]       = (f16)rb0[sy];
                lds_x[(rb + 32u + lane) * 18u + wid]      = (f16)ra1[sy];
                lds_x[(rb + 32u + lane) * 18u + wid + 8u] = (f16)rb1[sy];
                if (lane + 64u < in_w) {
                    lds_x[(rb + 64u + lane) * 18u + wid]      = (f16)ra2[sy];
                    lds_x[(rb + 64u + lane) * 18u + wid + 8u] = (f16)rb2[sy];
                }
            }
        }
        if (wl_k0 < k_tot) *(__attribute__((address_space(3))) u32x4 *)(lds_w + (wl_k0 * 16u + wl_c0) * 16u + wl_f0) = wv0;
        if (tid < 32u && 8u < k_tot) *(__attribute__((address_space(3))) u32x4 *)(lds_w + (8u * 16u + wl_c0) * 16u + wl_f0) = wv1;
    }
    BARRIER();

    #pragma clang loop unroll(disable)
    for (u32 ic0 = 0u; ic0 < CIN; ic0 += 16u) {
        float ra0[10], rb0[10], ra1[10], rb1[10], ra2[10], rb2[10];
        u32x4 wn0 = {0,0,0,0}, wn1 = {0,0,0,0};
        const bool has_next = (ic0 + 16u < CIN);
        if (has_next) {
            const u32 ic_a = ic0 + 16u + wid, ic_b = ic0 + 16u + wid + 8u;
            w8b_cptr_t sc_a = (ic_a < CIN) ? (src_b + (u64)ic_a * s_nb2) : (w8b_cptr_t)0;
            w8b_cptr_t sc_b = (ic_b < CIN) ? (src_b + (u64)ic_b * s_nb2) : (w8b_cptr_t)0;
            #pragma unroll
            for (u32 sy = 0u; sy < 10u; ++sy) {
                if (sy < in_h) {
                    const i32 iy = (i32)oh_base - (i32)(KH - 1u) + (i32)sy;
                    const bool h_ok = (iy >= 0 && iy < (i32)SH);
                    const u64 yoff = h_ok ? (u64)(u32)iy * s_nb1 : 0ull;
                    ra0[sy] = (h_ok && ix0_ok && ic_a < CIN) ? *(const __attribute__((address_space(1))) float *)(sc_a + yoff + (u64)(u32)ix0 * 4u) : 0.0f;
                    rb0[sy] = (h_ok && ix0_ok && ic_b < CIN) ? *(const __attribute__((address_space(1))) float *)(sc_b + yoff + (u64)(u32)ix0 * 4u) : 0.0f;
                    ra1[sy] = (h_ok && ix1_ok && ic_a < CIN) ? *(const __attribute__((address_space(1))) float *)(sc_a + yoff + (u64)(u32)ix1 * 4u) : 0.0f;
                    rb1[sy] = (h_ok && ix1_ok && ic_b < CIN) ? *(const __attribute__((address_space(1))) float *)(sc_b + yoff + (u64)(u32)ix1 * 4u) : 0.0f;
                    ra2[sy] = (h_ok && ix2_ok && ic_a < CIN) ? *(const __attribute__((address_space(1))) float *)(sc_a + yoff + (u64)(u32)ix2 * 4u) : 0.0f;
                    rb2[sy] = (h_ok && ix2_ok && ic_b < CIN) ? *(const __attribute__((address_space(1))) float *)(sc_b + yoff + (u64)(u32)ix2 * 4u) : 0.0f;
                }
            }
            wn0 = wl_ok0 ? *(const __attribute__((address_space(1))) u32x4_u *)(w_pk + wl_off0 + (u64)(ic0 + 16u) * 2u) : (u32x4){0,0,0,0};
            wn1 = wl_ok1 ? *(const __attribute__((address_space(1))) u32x4_u *)(w_pk + wl_off1 + (u64)(ic0 + 16u) * 2u) : (u32x4){0,0,0,0};
        }

        // 36 WMMAs overlapping ALL prefetched global loads!
        #pragma unroll
        for (u32 ky = 0u; ky < 3u; ++ky) {
            if (ky < KH) {
                const u32 sy_off = (wid + (KH - 1u - ky)) * 66u;
                #pragma unroll
                for (u32 kx = 0u; kx < 3u; ++kx) {
                    if (kx < KW) {
                        const u32 kidx = ky * KW + kx;
                        const u32 sx0 = (KW - 1u - kx) + lane_rc;
                        const __attribute__((address_space(3))) u32x4 * wp_l = (const __attribute__((address_space(3))) u32x4 *)(lds_w + (kidx * 16u + lane_rc) * 16u);
                        union { u32 u[8]; f16x16 f; } fw, fx0, fx1, fx2, fx3;
                        u32x4 w0 = wp_l[0], w1 = wp_l[1];
                        fw.u[0]=w0[0]; fw.u[1]=w0[1]; fw.u[2]=w0[2]; fw.u[3]=w0[3]; fw.u[4]=w1[0]; fw.u[5]=w1[1]; fw.u[6]=w1[2]; fw.u[7]=w1[3];
                        const __attribute__((address_space(3))) u32x4_u * xp0 = (const __attribute__((address_space(3))) u32x4_u *)(lds_x + (sy_off + sx0 +  0u) * 18u);
                        const __attribute__((address_space(3))) u32x4_u * xp1 = (const __attribute__((address_space(3))) u32x4_u *)(lds_x + (sy_off + sx0 + 16u) * 18u);
                        const __attribute__((address_space(3))) u32x4_u * xp2 = (const __attribute__((address_space(3))) u32x4_u *)(lds_x + (sy_off + sx0 + 32u) * 18u);
                        const __attribute__((address_space(3))) u32x4_u * xp3 = (const __attribute__((address_space(3))) u32x4_u *)(lds_x + (sy_off + sx0 + 48u) * 18u);
                        u32x4 a0 = xp0[0], a1 = xp0[1], b0 = xp1[0], b1 = xp1[1];
                        u32x4 c0 = xp2[0], c1 = xp2[1], d0 = xp3[0], d1 = xp3[1];
                        fx0.u[0]=a0[0]; fx0.u[1]=a0[1]; fx0.u[2]=a0[2]; fx0.u[3]=a0[3]; fx0.u[4]=a1[0]; fx0.u[5]=a1[1]; fx0.u[6]=a1[2]; fx0.u[7]=a1[3];
                        fx1.u[0]=b0[0]; fx1.u[1]=b0[1]; fx1.u[2]=b0[2]; fx1.u[3]=b0[3]; fx1.u[4]=b1[0]; fx1.u[5]=b1[1]; fx1.u[6]=b1[2]; fx1.u[7]=b1[3];
                        fx2.u[0]=c0[0]; fx2.u[1]=c0[1]; fx2.u[2]=c0[2]; fx2.u[3]=c0[3]; fx2.u[4]=c1[0]; fx2.u[5]=c1[1]; fx2.u[6]=c1[2]; fx2.u[7]=c1[3];
                        fx3.u[0]=d0[0]; fx3.u[1]=d0[1]; fx3.u[2]=d0[2]; fx3.u[3]=d0[3]; fx3.u[4]=d1[0]; fx3.u[5]=d1[1]; fx3.u[6]=d1[2]; fx3.u[7]=d1[3];
                        __builtin_amdgcn_s_setprio(1);
                        acc0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fw.f, fx0.f, acc0);
                        acc1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fw.f, fx1.f, acc1);
                        acc2 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fw.f, fx2.f, acc2);
                        acc3 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fw.f, fx3.f, acc3);
                        __builtin_amdgcn_s_setprio(0);
                    }
                }
            }
        }
        if (has_next) {
            BARRIER();
            #pragma unroll
            for (u32 sy = 0u; sy < 10u; ++sy) {
                if (sy < in_h) {
                    const u32 rb = sy * 66u;
                    lds_x[(rb + lane) * 18u + wid]            = (f16)ra0[sy];
                    lds_x[(rb + lane) * 18u + wid + 8u]       = (f16)rb0[sy];
                    lds_x[(rb + 32u + lane) * 18u + wid]      = (f16)ra1[sy];
                    lds_x[(rb + 32u + lane) * 18u + wid + 8u] = (f16)rb1[sy];
                    if (lane + 64u < in_w) {
                        lds_x[(rb + 64u + lane) * 18u + wid]      = (f16)ra2[sy];
                        lds_x[(rb + 64u + lane) * 18u + wid + 8u] = (f16)rb2[sy];
                    }
                }
            }
            if (wl_k0 < k_tot) *(__attribute__((address_space(3))) u32x4 *)(lds_w + (wl_k0 * 16u + wl_c0) * 16u + wl_f0) = wn0;
            if (tid < 32u && 8u < k_tot) *(__attribute__((address_space(3))) u32x4 *)(lds_w + (8u * 16u + wl_c0) * 16u + wl_f0) = wn1;
            BARRIER();
        }
    }

    const u32 oh = oh_base + wid;
    if (oh < OH) {
        const u32 ow0 = ow_base + lane_rc;
        const u32 ow1 = ow0 + 16u, ow2 = ow0 + 32u, ow3 = ow0 + 48u;
        w8b_ptr_t dp0 = dst_b + (u64)ow0 * 4u + (u64)oh * d_nb1;
        w8b_ptr_t dp1 = dst_b + (u64)ow1 * 4u + (u64)oh * d_nb1;
        w8b_ptr_t dp2 = dst_b + (u64)ow2 * 4u + (u64)oh * d_nb1;
        w8b_ptr_t dp3 = dst_b + (u64)ow3 * 4u + (u64)oh * d_nb1;
        #pragma unroll
        for (u32 ii = 0u; ii < 8u; ++ii) {
            const u32 co = oc_base + lane_half + ii * 2u;
            if (co < COUT) {
                if (ow0 < OW) *(__attribute__((address_space(1))) float *)(dp0 + (u64)co * d_nb2) = acc0[ii];
                if (ow1 < OW) *(__attribute__((address_space(1))) float *)(dp1 + (u64)co * d_nb2) = acc1[ii];
                if (ow2 < OW) *(__attribute__((address_space(1))) float *)(dp2 + (u64)co * d_nb2) = acc2[ii];
                if (ow3 < OW) *(__attribute__((address_space(1))) float *)(dp3 + (u64)co * d_nb2) = acc3[ii];
            }
        }
    }
""", attrs="amdgpu_flat_work_group_size(256, 256)"))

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
    u.iv = __builtin_amdgcn_raw_buffer_load_b128(r, (int)off, 0, 2);
    return u.uv;
}
static inline f32x4 w12_ld_slc_f32x4_(__amdgpu_buffer_rsrc_t r, u32 off) {
    union { w12_i32x4 iv; f32x4 fv; } u;
    u.iv = __builtin_amdgcn_raw_buffer_load_b128(r, (int)off, 0, 2);
    return u.fv;
}
static inline void w12_st_nt_u32x4_(u32x4 v, w8b_ptr_t p) {
    union { u32x4 u; f32x4 f; } x;
    x.u = v;
    __builtin_nontemporal_store(x.f, (__attribute__((address_space(1))) f32x4 *)p);
}
static inline void w12_st_nt_u64_(u64 v, w8b_ptr_t p) {
    __builtin_nontemporal_store(v, (__attribute__((address_space(1))) u64 *)p);
}
static inline float w12_load_f32_(w8b_cptr_t sp, u32 idx, u32 btype) {
    if (btype == 0u) return *(const __attribute__((address_space(1))) float *)(sp + (u64)idx * 4u);
    if (btype == 1u) return fp16_to_f32(*(const __attribute__((address_space(1))) u16 *)(sp + (u64)idx * 2u));
    return bf16_to_f32(*(const __attribute__((address_space(1))) u16 *)(sp + (u64)idx * 2u));
}
""")

    # Common wave-uniform (row, kc) decode with zero-div pow2 fast path + anti-aliasing stagger
    WAVE_DECODE = r"""
    const u32 wid  = LID_X() >> 5;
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

    # 1 & 2. Coalesced 256-elem/wave F32 -> F16 / BF16 B-packers (0 LDS, 0 flat_*, adaptive SLC/NT)
    for sfx, pfn in (("f16", "pack_f16x2_"), ("bf16", "pack_bf16x2_")):
        body = f"""{WAVE_DECODE}
    if (row >= m) return;
    const u32 bz = uni_u32_(WG_Z());
    const u32 b2 = (bz == 0u) ? 0u : (bz % batch2);
    const u32 b3 = (bz == 0u) ? 0u : (bz / batch2);
    w8b_cptr_t sp = src + (u64)row * s_nb1 + (u64)b2 * s_nb2 + (u64)b3 * s_nb3;
    w8b_ptr_t  dp = dst + (u64)row * d_nb1 + (u64)b2 * d_nb2 + (u64)b3 * d_nb3;
    if (k0 + 256u <= k) {{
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
        u64 h0 = (u64){pfn}(v0[0], v0[1]) | ((u64){pfn}(v0[2], v0[3]) << 32);
        u64 h1 = (u64){pfn}(v1[0], v1[1]) | ((u64){pfn}(v1[2], v1[3]) << 32);
        w8b_ptr_t d0 = dp + (u64)k0 * 2u;
        if (flags & 2u) {{
            w12_st_nt_u64_(h0, d0 + (u64)lane * 8u);
            w12_st_nt_u64_(h1, d0 + 256u + (u64)lane * 8u);
        }} else {{
            *(__attribute__((address_space(1))) u64 *)(d0 + (u64)lane * 8u) = h0;
            *(__attribute__((address_space(1))) u64 *)(d0 + 256u + (u64)lane * 8u) = h1;
        }}
    }} else {{
        const u32 rem = k_pad - k0;
        #pragma unroll
        for (u32 sub = 0u; sub < 256u; sub += 64u) {{
            if (sub < rem) {{
                const u32 c0 = k0 + sub + lane * 2u;
                float f0 = (c0 < k) ? *(const __attribute__((address_space(1))) float *)(sp + (u64)c0 * 4u) : 0.0f;
                float f1 = (c0 + 1u < k) ? *(const __attribute__((address_space(1))) float *)(sp + (u64)(c0 + 1u) * 4u) : 0.0f;
                *(__attribute__((address_space(1))) u32 *)(dp + (u64)c0 * 2u) = {pfn}(f0, f1);
            }}
        }}
    }}
"""
        out.append(emit_kernel(f"k_pack_b_f32_to_{sfx}_pad",
            ["w8b_cptr_t src", "w8b_ptr_t dst",
             "u32 m", "u32 k", "u32 k_pad", "u32 batch2", "u32 batch3",
             "u64 s_nb1", "u64 s_nb2", "u64 s_nb3",
             "u64 d_nb1", "u64 d_nb2", "u64 d_nb3",
             "u32 flags"], body, attrs=occ_w12))

    # 3. Fused Dual-Target F32 -> (F16 + BF16) B-packer (reads F32 src ONCE, populates BOTH slots!)
    dual_body = f"""{WAVE_DECODE}
    if (row >= m) return;
    const u32 bz = uni_u32_(WG_Z());
    const u32 b2 = (bz == 0u) ? 0u : (bz % batch2);
    const u32 b3 = (bz == 0u) ? 0u : (bz / batch2);
    w8b_cptr_t sp  = src      + (u64)row * s_nb1 + (u64)b2 * s_nb2 + (u64)b3 * s_nb3;
    w8b_ptr_t  df  = dst_f16  + (u64)row * d_nb1 + (u64)b2 * d_nb2 + (u64)b3 * d_nb3;
    w8b_ptr_t  db  = dst_bf16 + (u64)row * d_nb1 + (u64)b2 * d_nb2 + (u64)b3 * d_nb3;
    if (k0 + 256u <= k) {{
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
        u64 hf0 = (u64)pack_f16x2_(v0[0], v0[1])  | ((u64)pack_f16x2_(v0[2], v0[3])  << 32);
        u64 hf1 = (u64)pack_f16x2_(v1[0], v1[1])  | ((u64)pack_f16x2_(v1[2], v1[3])  << 32);
        u64 hb0 = (u64)pack_bf16x2_(v0[0], v0[1]) | ((u64)pack_bf16x2_(v0[2], v0[3]) << 32);
        u64 hb1 = (u64)pack_bf16x2_(v1[0], v1[1]) | ((u64)pack_bf16x2_(v1[2], v1[3]) << 32);
        w8b_ptr_t df0 = df + (u64)k0 * 2u;
        w8b_ptr_t db0 = db + (u64)k0 * 2u;
        if (flags & 2u) {{
            w12_st_nt_u64_(hf0, df0 + (u64)lane * 8u);
            w12_st_nt_u64_(hf1, df0 + 256u + (u64)lane * 8u);
        }} else {{
            *(__attribute__((address_space(1))) u64 *)(df0 + (u64)lane * 8u) = hf0;
            *(__attribute__((address_space(1))) u64 *)(df0 + 256u + (u64)lane * 8u) = hf1;
        }}
        if (flags & 4u) {{
            w12_st_nt_u64_(hb0, db0 + (u64)lane * 8u);
            w12_st_nt_u64_(hb1, db0 + 256u + (u64)lane * 8u);
        }} else {{
            *(__attribute__((address_space(1))) u64 *)(db0 + (u64)lane * 8u) = hb0;
            *(__attribute__((address_space(1))) u64 *)(db0 + 256u + (u64)lane * 8u) = hb1;
        }}
    }} else {{
        const u32 rem = k_pad - k0;
        #pragma unroll
        for (u32 sub = 0u; sub < 256u; sub += 64u) {{
            if (sub < rem) {{
                const u32 c0 = k0 + sub + lane * 2u;
                float f0 = (c0 < k) ? *(const __attribute__((address_space(1))) float *)(sp + (u64)c0 * 4u) : 0.0f;
                float f1 = (c0 + 1u < k) ? *(const __attribute__((address_space(1))) float *)(sp + (u64)(c0 + 1u) * 4u) : 0.0f;
                *(__attribute__((address_space(1))) u32 *)(df + (u64)c0 * 2u) = pack_f16x2_(f0, f1);
                *(__attribute__((address_space(1))) u32 *)(db + (u64)c0 * 2u) = pack_bf16x2_(f0, f1);
            }}
        }}
    }}
"""
    out.append(emit_kernel("k_pack_b_f32_to_f16_bf16_pad",
        ["w8b_cptr_t src", "w8b_ptr_t dst_f16", "w8b_ptr_t dst_bf16",
         "u32 m", "u32 k", "u32 k_pad", "u32 batch2", "u32 batch3",
         "u64 s_nb1", "u64 s_nb2", "u64 s_nb3",
         "u64 d_nb1", "u64 d_nb2", "u64 d_nb3",
         "u32 flags"], dual_body, attrs=occ_w12))

    # 4 & 5. Coalesced 256-elem/wave ANY(F32/F16/BF16) -> F16 / BF16 B-packers
    for sfx, tgt_code, oth_code, pfn, cfn in (
        ("f16",  "1u", "2u", "pack_f16x2_",  "bf16_to_f32"),
        ("bf16", "2u", "1u", "pack_bf16x2_", "fp16_to_f32"),
    ):
        any_body = f"""{WAVE_DECODE}
    if (row >= m) return;
    const u32 bz = uni_u32_(WG_Z());
    const u32 b2 = (bz == 0u) ? 0u : (bz % batch2);
    const u32 b3 = (bz == 0u) ? 0u : (bz / batch2);
    w8b_cptr_t sp = b     + (u64)row * s_nb1 + (u64)b2 * s_nb2 + (u64)b3 * s_nb3;
    w8b_ptr_t  dp = b_pad + (u64)row * d_nb1 + (u64)b2 * d_nb2 + (u64)b3 * d_nb3;
    if (k0 + 256u <= k && btype == {tgt_code}) {{
        w8b_cptr_t s0 = sp + (u64)k0 * 2u;
        u32x4 r0;
        if (flags & 1u) {{
            __amdgpu_buffer_rsrc_t rs = w12_buf_rsrc_(s0, 512u);
            r0 = w12_ld_slc_b128_(rs, lane * 16u);
        }} else {{
            r0 = *(const __attribute__((address_space(1))) u32x4 *)(s0 + (u64)lane * 16u);
        }}
        w8b_ptr_t d0 = dp + (u64)k0 * 2u + (u64)lane * 16u;
        if (flags & 2u) w12_st_nt_u32x4_(r0, d0);
        else *(__attribute__((address_space(1))) u32x4 *)d0 = r0;
    }} else if (k0 + 256u <= k && btype == {oth_code}) {{
        w8b_cptr_t s0 = sp + (u64)k0 * 2u;
        u32x4 r0;
        if (flags & 1u) {{
            __amdgpu_buffer_rsrc_t rs = w12_buf_rsrc_(s0, 512u);
            r0 = w12_ld_slc_b128_(rs, lane * 16u);
        }} else {{
            r0 = *(const __attribute__((address_space(1))) u32x4 *)(s0 + (u64)lane * 16u);
        }}
        u32x4 cv = (u32x4){{
            {pfn}({cfn}((u16)r0[0]), {cfn}((u16)(r0[0] >> 16))),
            {pfn}({cfn}((u16)r0[1]), {cfn}((u16)(r0[1] >> 16))),
            {pfn}({cfn}((u16)r0[2]), {cfn}((u16)(r0[2] >> 16))),
            {pfn}({cfn}((u16)r0[3]), {cfn}((u16)(r0[3] >> 16)))}};
        w8b_ptr_t d0 = dp + (u64)k0 * 2u + (u64)lane * 16u;
        if (flags & 2u) w12_st_nt_u32x4_(cv, d0);
        else *(__attribute__((address_space(1))) u32x4 *)d0 = cv;
    }} else if (k0 + 256u <= k && btype == 0u) {{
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
        u64 h0 = (u64){pfn}(v0[0], v0[1]) | ((u64){pfn}(v0[2], v0[3]) << 32);
        u64 h1 = (u64){pfn}(v1[0], v1[1]) | ((u64){pfn}(v1[2], v1[3]) << 32);
        w8b_ptr_t d0 = dp + (u64)k0 * 2u;
        if (flags & 2u) {{
            w12_st_nt_u64_(h0, d0 + (u64)lane * 8u);
            w12_st_nt_u64_(h1, d0 + 256u + (u64)lane * 8u);
        }} else {{
            *(__attribute__((address_space(1))) u64 *)(d0 + (u64)lane * 8u) = h0;
            *(__attribute__((address_space(1))) u64 *)(d0 + 256u + (u64)lane * 8u) = h1;
        }}
    }} else {{
        const u32 rem = k_pad - k0;
        #pragma unroll
        for (u32 sub = 0u; sub < 256u; sub += 64u) {{
            if (sub < rem) {{
                const u32 c0 = k0 + sub + lane * 2u;
                float f0 = (c0 < k) ? w12_load_f32_(sp, c0, btype) : 0.0f;
                float f1 = (c0 + 1u < k) ? w12_load_f32_(sp, c0 + 1u, btype) : 0.0f;
                *(__attribute__((address_space(1))) u32 *)(dp + (u64)c0 * 2u) = {pfn}(f0, f1);
            }}
        }}
    }}
"""
        out.append(emit_kernel(f"k_pack_b_any_to_fast_{sfx}_pad",
            ["w8b_cptr_t b", "w8b_ptr_t b_pad",
             "u32 btype", "u32 m", "u32 k", "u32 k_pad", "u32 batch2", "u32 batch3",
             "u64 s_nb1", "u64 s_nb2", "u64 s_nb3",
             "u64 d_nb1", "u64 d_nb2", "u64 d_nb3",
             "u32 flags"], any_body, attrs=occ_w12))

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

    # 7 & 8. Token-Order 1-Read-N-Scatter MoE B-Packer for b_ne1 == 1 (8x-16x read traffic reduction!)
    for sfx, tgt_code, oth_code, pfn, cfn in (
        ("f16",  "1u", "2u", "pack_f16x2_",  "bf16_to_f32"),
        ("bf16", "2u", "1u", "pack_bf16x2_", "fp16_to_f32"),
    ):
        scat_body = f"""{WAVE_DECODE}
    const u32 tok = row;
    if (tok >= n_tokens) return;
    w8b_cptr_t sp = b + (u64)tok * b_nb2;
    const __attribute__((address_space(1))) u32 * tp = tok_pos + (u64)tok * n_slots;
    if (k0 + 256u <= k) {{
        u32x4 packed;
        if (btype == {tgt_code}) {{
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
            u32 a0 = {pfn}(v0[0], v0[1]), a1 = {pfn}(v0[2], v0[3]);
            u32 b0 = {pfn}(v1[0], v1[1]), b1 = {pfn}(v1[2], v1[3]);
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
            packed = (u32x4){{
                {pfn}({cfn}((u16)r0[0]), {cfn}((u16)(r0[0] >> 16))),
                {pfn}({cfn}((u16)r0[1]), {cfn}((u16)(r0[1] >> 16))),
                {pfn}({cfn}((u16)r0[2]), {cfn}((u16)(r0[2] >> 16))),
                {pfn}({cfn}((u16)r0[3]), {cfn}((u16)(r0[3] >> 16)))}};
        }}
        const u64 k_off_b = (u64)k0 * 2u + (u64)lane * 16u;
        if (flags & 2u) {{
            for (u32 s = 0u; s < n_slots; ++s) {{
                u32 pos = uni_u32_(tp[s]);
                if (pos != 0xffffffffu) {{
                    w12_st_nt_u32x4_(packed, b_pad + (u64)pos * d_nb1 + k_off_b);
                }}
            }}
        }} else {{
            for (u32 s = 0u; s < n_slots; ++s) {{
                u32 pos = uni_u32_(tp[s]);
                if (pos != 0xffffffffu) {{
                    *(__attribute__((address_space(1))) u32x4 *)(b_pad + (u64)pos * d_nb1 + k_off_b) = packed;
                }}
            }}
        }}
    }} else {{
        const u32 rem = k_pad - k0;
        u32 p0 = 0u, p1 = 0u, p2 = 0u, p3 = 0u;
        if (rem > 0u) {{
            const u32 c0 = k0 + lane * 2u;
            p0 = {pfn}((c0 < k) ? w12_load_f32_(sp, c0, btype) : 0.0f,
                       (c0 + 1u < k) ? w12_load_f32_(sp, c0 + 1u, btype) : 0.0f);
        }}
        if (rem > 64u) {{
            const u32 c0 = k0 + 64u + lane * 2u;
            p1 = {pfn}((c0 < k) ? w12_load_f32_(sp, c0, btype) : 0.0f,
                       (c0 + 1u < k) ? w12_load_f32_(sp, c0 + 1u, btype) : 0.0f);
        }}
        if (rem > 128u) {{
            const u32 c0 = k0 + 128u + lane * 2u;
            p2 = {pfn}((c0 < k) ? w12_load_f32_(sp, c0, btype) : 0.0f,
                       (c0 + 1u < k) ? w12_load_f32_(sp, c0 + 1u, btype) : 0.0f);
        }}
        if (rem > 192u) {{
            const u32 c0 = k0 + 192u + lane * 2u;
            p3 = {pfn}((c0 < k) ? w12_load_f32_(sp, c0, btype) : 0.0f,
                       (c0 + 1u < k) ? w12_load_f32_(sp, c0 + 1u, btype) : 0.0f);
        }}
        const u64 k_off_b = (u64)k0 * 2u + (u64)lane * 4u;
        for (u32 s = 0u; s < n_slots; ++s) {{
            u32 pos = uni_u32_(tp[s]);
            if (pos != 0xffffffffu) {{
                w8b_ptr_t dp = b_pad + (u64)pos * d_nb1 + k_off_b;
                if (rem > 0u)   *(__attribute__((address_space(1))) u32 *)(dp + 0u)   = p0;
                if (rem > 64u)  *(__attribute__((address_space(1))) u32 *)(dp + 128u) = p1;
                if (rem > 128u) *(__attribute__((address_space(1))) u32 *)(dp + 256u) = p2;
                if (rem > 192u) *(__attribute__((address_space(1))) u32 *)(dp + 384u) = p3;
            }}
        }}
    }}
"""
        out.append(emit_kernel(f"k_moe_scatter_b_{sfx}_pad",
            ["w8b_cptr_t b",
             "const __attribute__((address_space(1))) u32 * tok_pos",
             "w8b_ptr_t b_pad",
             "u32 n_tokens", "u32 n_slots", "u32 k", "u32 k_pad", "u32 btype",
             "u64 b_nb2", "u64 d_nb1", "u32 flags"], scat_body, attrs=occ_w12))

    # 9 & 10. Coalesced pos-order MoE B-Gather for b_ne1 > 1 (e.g., MoE Down K=512, b_ne1=8)
    for sfx, tgt_code, oth_code, pfn, cfn in (
        ("f16",  "1u", "2u", "pack_f16x2_",  "bf16_to_f32"),
        ("bf16", "2u", "1u", "pack_bf16x2_", "fp16_to_f32"),
    ):
        gath_body = f"""{WAVE_DECODE}
    const u32 pos = row;
    if (pos >= uni_u32_(meta[2])) return;
    const u32 pair  = uni_u32_(sorted_pairs[pos]);
    const u32 slot  = pair & 0xffffu;
    const u32 tok   = pair >> 16;
    const u32 bslot = (b_ne1 == 1u) ? 0u : (((b_ne1 & (b_ne1 - 1u)) == 0u) ? (slot & (b_ne1 - 1u)) : (slot % b_ne1));
    w8b_cptr_t sp = b     + (u64)bslot * b_nb1 + (u64)tok * b_nb2;
    w8b_ptr_t  dp = b_pad + (u64)pos * d_nb1;
    if (k0 + 256u <= k && btype == 0u) {{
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
        u64 h0 = (u64){pfn}(v0[0], v0[1]) | ((u64){pfn}(v0[2], v0[3]) << 32);
        u64 h1 = (u64){pfn}(v1[0], v1[1]) | ((u64){pfn}(v1[2], v1[3]) << 32);
        w8b_ptr_t d0 = dp + (u64)k0 * 2u;
        if (flags & 2u) {{
            w12_st_nt_u64_(h0, d0 + (u64)lane * 8u);
            w12_st_nt_u64_(h1, d0 + 256u + (u64)lane * 8u);
        }} else {{
            *(__attribute__((address_space(1))) u64 *)(d0 + (u64)lane * 8u) = h0;
            *(__attribute__((address_space(1))) u64 *)(d0 + 256u + (u64)lane * 8u) = h1;
        }}
    }} else if (k0 + 256u <= k && btype == {tgt_code}) {{
        w8b_cptr_t s0 = sp + (u64)k0 * 2u;
        u32x4 r0;
        if (flags & 1u) {{
            __amdgpu_buffer_rsrc_t rs = w12_buf_rsrc_(s0, 512u);
            r0 = w12_ld_slc_b128_(rs, lane * 16u);
        }} else {{
            r0 = *(const __attribute__((address_space(1))) u32x4 *)(s0 + (u64)lane * 16u);
        }}
        w8b_ptr_t d0 = dp + (u64)k0 * 2u + (u64)lane * 16u;
        if (flags & 2u) w12_st_nt_u32x4_(r0, d0);
        else *(__attribute__((address_space(1))) u32x4 *)d0 = r0;
    }} else if (k0 + 256u <= k && btype == {oth_code}) {{
        w8b_cptr_t s0 = sp + (u64)k0 * 2u;
        u32x4 r0;
        if (flags & 1u) {{
            __amdgpu_buffer_rsrc_t rs = w12_buf_rsrc_(s0, 512u);
            r0 = w12_ld_slc_b128_(rs, lane * 16u);
        }} else {{
            r0 = *(const __attribute__((address_space(1))) u32x4 *)(s0 + (u64)lane * 16u);
        }}
        u32x4 cv = (u32x4){{
            {pfn}({cfn}((u16)r0[0]), {cfn}((u16)(r0[0] >> 16))),
            {pfn}({cfn}((u16)r0[1]), {cfn}((u16)(r0[1] >> 16))),
            {pfn}({cfn}((u16)r0[2]), {cfn}((u16)(r0[2] >> 16))),
            {pfn}({cfn}((u16)r0[3]), {cfn}((u16)(r0[3] >> 16)))}};
        w8b_ptr_t d0 = dp + (u64)k0 * 2u + (u64)lane * 16u;
        if (flags & 2u) w12_st_nt_u32x4_(cv, d0);
        else *(__attribute__((address_space(1))) u32x4 *)d0 = cv;
    }} else {{
        const u32 rem = k_pad - k0;
        #pragma unroll
        for (u32 sub = 0u; sub < 256u; sub += 64u) {{
            if (sub < rem) {{
                const u32 c0 = k0 + sub + lane * 2u;
                float f0 = (c0 < k) ? w12_load_f32_(sp, c0, btype) : 0.0f;
                float f1 = (c0 + 1u < k) ? w12_load_f32_(sp, c0 + 1u, btype) : 0.0f;
                *(__attribute__((address_space(1))) u32 *)(dp + (u64)c0 * 2u) = {pfn}(f0, f1);
            }}
        }}
    }}
"""
        out.append(emit_kernel(f"k_moe_gather_b_tokpos_{sfx}_pad",
            ["w8b_cptr_t b",
             "const __attribute__((address_space(1))) u32 * sorted_pairs",
             "const __attribute__((address_space(1))) u32 * meta",
             "w8b_ptr_t b_pad",
             "u32 k", "u32 k_pad", "u32 b_ne1", "u32 btype",
             "u64 b_nb1", "u64 b_nb2", "u64 d_nb1", "u32 flags"], gath_body, attrs=occ_w12))

    return out

# === WAVE-13B UNIVERSAL FLASH ATTENTION D > 256 (D <= 512) KERNELS END ===


# === WAVE-13A UNIVERSAL SMALL-K / SMALL-N / SKINNY F32 MUL_MAT KERNELS ===
def emit_w13a_mm_f32_kernels():
    """Wave 13A: Universal Small-K / Small-N / Skinny F32xF32->F32 MUL_MAT & Fused ADD kernels.
    Strictly additive (k_*), 0 VGPR spills, 0 private mem, 0 flat_*, 0 ds_u8, LDS <= 65536.
    """
    out = []
    occ_64  = "amdgpu_flat_work_group_size(64, 64), amdgpu_waves_per_eu(8, 16)"
    occ_128 = "amdgpu_flat_work_group_size(128, 128), amdgpu_waves_per_eu(8, 16)"

    out.append(r"""
/* Wave-13A Global/LDS Address-Space Helpers (0 flat_*, 0 ds_u8) */
static inline float w13a_ld_f32_(w8b_cptr_t p) {
    return *(const __attribute__((address_space(1))) float *)p;
}
static inline void w13a_st_f32_(w8b_ptr_t p, float v) {
    *(__attribute__((address_space(1))) float *)p = v;
}
static inline f32x4 w13a_ld_f32x4_(w8b_cptr_t p) {
    return *(const __attribute__((address_space(1))) f32x4 *)p;
}
static inline void w13a_st_f32x4_(w8b_ptr_t p, f32x4 v) {
    *(__attribute__((address_space(1))) f32x4 *)p = v;
}
static inline f32x4 w13a_lds_ld4_(const __attribute__((address_space(3))) float * p) {
    return *(const __attribute__((address_space(3))) f32x4 *)p;
}
static inline void w13a_lds_st4_(__attribute__((address_space(3))) float * p, f32x4 v) {
    *(__attribute__((address_space(3))) f32x4 *)p = v;
}
static inline u32x2 w13a_lds_ld2_(const __attribute__((address_space(3))) float * p) {
    return *(const __attribute__((address_space(3))) u32x2 *)p;
}
static inline void w13a_lds_st2_(__attribute__((address_space(3))) float * p, u32x2 v) {
    *(__attribute__((address_space(3))) u32x2 *)p = v;
}
static inline u32x2 w13a_pack2f_(float a, float b) {
    union { float f; u32 u; } ua, ub;
    ua.f = a; ub.f = b;
    return (u32x2){ua.u, ub.u};
}
static inline float w13a_u32_to_f_(u32 u) {
    union { float f; u32 u; } v;
    v.u = u;
    return v.f;
}
""")

    def load_a4(pfx, base, nb1, n_v, k_v):
        return f"""    float {pfx}00=0.0f,{pfx}01=0.0f,{pfx}02=0.0f,{pfx}03=0.0f;
    float {pfx}10=0.0f,{pfx}11=0.0f,{pfx}12=0.0f,{pfx}13=0.0f;
    float {pfx}20=0.0f,{pfx}21=0.0f,{pfx}22=0.0f,{pfx}23=0.0f;
    float {pfx}30=0.0f,{pfx}31=0.0f,{pfx}32=0.0f,{pfx}33=0.0f;
    {{
        w8b_cptr_t r_ = {base};
        {pfx}00 = w13a_ld_f32_(r_);
        if ({k_v} > 1u) {pfx}01 = w13a_ld_f32_(r_ + 4u);
        if ({k_v} > 2u) {pfx}02 = w13a_ld_f32_(r_ + 8u);
        if ({k_v} > 3u) {pfx}03 = w13a_ld_f32_(r_ + 12u);
    }}
    if ({n_v} > 1u) {{
        w8b_cptr_t r_ = {base} + {nb1};
        {pfx}10 = w13a_ld_f32_(r_);
        if ({k_v} > 1u) {pfx}11 = w13a_ld_f32_(r_ + 4u);
        if ({k_v} > 2u) {pfx}12 = w13a_ld_f32_(r_ + 8u);
        if ({k_v} > 3u) {pfx}13 = w13a_ld_f32_(r_ + 12u);
    }}
    if ({n_v} > 2u) {{
        w8b_cptr_t r_ = {base} + {nb1} * 2u;
        {pfx}20 = w13a_ld_f32_(r_);
        if ({k_v} > 1u) {pfx}21 = w13a_ld_f32_(r_ + 4u);
        if ({k_v} > 2u) {pfx}22 = w13a_ld_f32_(r_ + 8u);
        if ({k_v} > 3u) {pfx}23 = w13a_ld_f32_(r_ + 12u);
    }}
    if ({n_v} > 3u) {{
        w8b_cptr_t r_ = {base} + {nb1} * 3u;
        {pfx}30 = w13a_ld_f32_(r_);
        if ({k_v} > 1u) {pfx}31 = w13a_ld_f32_(r_ + 4u);
        if ({k_v} > 2u) {pfx}32 = w13a_ld_f32_(r_ + 8u);
        if ({k_v} > 3u) {pfx}33 = w13a_ld_f32_(r_ + 12u);
    }}"""

    def read_b4_lds(lw, col, k_v):
        return f"""            float b0_, b1_ = 0.0f, b2_ = 0.0f, b3_ = 0.0f;
            if ({k_v} == 1u) {{
                b0_ = {lw}[{col}];
            }} else if ({k_v} == 2u) {{
                u32x2 p_ = w13a_lds_ld2_({lw} + ({col}) * 2u);
                b0_ = w13a_u32_to_f_(p_[0]); b1_ = w13a_u32_to_f_(p_[1]);
            }} else if ({k_v} == 3u) {{
                u32 o_ = ({col}) * 3u;
                b0_ = {lw}[o_]; b1_ = {lw}[o_ + 1u]; b2_ = {lw}[o_ + 2u];
            }} else {{
                f32x4 v_ = w13a_lds_ld4_({lw} + ({col}) * 4u);
                b0_ = v_[0]; b1_ = v_[1]; b2_ = v_[2]; b3_ = v_[3];
            }}"""

    def compute4(pfx, r0, r1, r2, r3, n_v, k_v, op="="):
        def row_expr(ri):
            return (f"if ({k_v} == 1u) {ri} {op} {pfx}R0*b0_; "
                    f"else if ({k_v} == 2u) {ri} {op} {pfx}R0*b0_ + {pfx}R1*b1_; "
                    f"else if ({k_v} == 3u) {ri} {op} {pfx}R0*b0_ + {pfx}R1*b1_ + {pfx}R2*b2_; "
                    f"else {ri} {op} ({pfx}R0*b0_ + {pfx}R1*b1_) + ({pfx}R2*b2_ + {pfx}R3*b3_);")
        e0 = row_expr(r0).replace("R", "0")
        e1 = row_expr(r1).replace("R", "1")
        e2 = row_expr(r2).replace("R", "2")
        e3 = row_expr(r3).replace("R", "3")
        return f"""            {e0}
            if ({n_v} > 1u) {{ {e1} }}
            if ({n_v} > 2u) {{ {e2} }}
            if ({n_v} > 3u) {{ {e3} }}"""

    def write_c4_lds(lw, col, n_v, r0, r1, r2, r3):
        return f"""            if ({n_v} == 1u) {{
                {lw}[{col}] = {r0};
            }} else if ({n_v} == 2u) {{
                w13a_lds_st2_({lw} + ({col}) * 2u, w13a_pack2f_({r0}, {r1}));
            }} else if ({n_v} == 3u) {{
                u32 o_ = ({col}) * 3u;
                {lw}[o_] = {r0}; {lw}[o_ + 1u] = {r1}; {lw}[o_ + 2u] = {r2};
            }} else {{
                w13a_lds_st4_({lw} + ({col}) * 4u, (f32x4){{{r0}, {r1}, {r2}, {r3}}});
            }}"""

    # ------------------------------------------------------------------
    # 1 & 2. k == 1, n <= 16: k_mm_f32_k1 (M_WG=512, bx=128) & _sm (M_WG=64, bx=64)
    # ------------------------------------------------------------------
    k1_params = [
        "w8b_cptr_t a", "w8b_cptr_t b", "w8b_ptr_t c",
        "u64 a_nb1", "u64 a_nb2", "u64 a_nb3",
        "u64 b_nb1", "u64 b_nb2", "u64 b_nb3",
        "u64 c_nb1", "u64 c_nb2", "u64 c_nb3",
        "u32 n", "u32 m", "u32 batch2", "u32 r2", "u32 r3",
    ]
    body_k1 = r"""    __attribute__((address_space(3), aligned(16))) static float lds_a[16];
    __attribute__((address_space(3), aligned(16))) static float lds_w[4 * 512];
    const u32 lid  = LID_X();
    const u32 wid  = lid >> 5;
    const u32 lane = lid & 31u;
    const u32 bz   = uni_u32_(WG_Z());
    u32 b2 = 0u, b3 = 0u;
    if (bz != 0u) { b2 = bz % batch2; b3 = bz / batch2; }
    const u32 a2 = (r2 == 1u) ? b2 : (b2 / r2);
    const u32 a3 = (r3 == 1u) ? b3 : (b3 / r3);
    w8b_cptr_t abase = a + (u64)a2 * a_nb2 + (u64)a3 * a_nb3;
    if (lid < n) lds_a[lid] = w13a_ld_f32_(abase + (u64)lid * a_nb1);
    BARRIER();

    const u32 m0 = (uni_u32_(WG_X()) * 4u + wid) * 128u;
    if (m0 >= m) return;
    w8b_cptr_t b_slice = b + (u64)b2 * b_nb2 + (u64)b3 * b_nb3;
    w8b_ptr_t  c_slice = c + (u64)b2 * c_nb2 + (u64)b3 * c_nb3;
    w8b_cptr_t bp = b_slice + (u64)m0 * b_nb1;
    w8b_ptr_t  cp = c_slice + (u64)m0 * c_nb1;
    const bool fast_bc = (b_nb1 == 4u) && (c_nb1 == (u64)n * 4u) && (m0 + 128u <= m) &&
                         ((((u64)bp | (u64)cp) & 15u) == 0u);
    if (fast_bc) {
        if (n == 1u) {
            const float a0 = lds_a[0];
            f32x4 v = w13a_ld_f32x4_(bp + (u64)lane * 16u);
            w13a_st_f32x4_(cp + (u64)lane * 16u, (f32x4){a0 * v[0], a0 * v[1], a0 * v[2], a0 * v[3]});
            return;
        }
        __attribute__((address_space(3))) float * lw = lds_w + wid * 512u;
        if (n <= 4u) {
            const float a0 = lds_a[0];
            const float a1 = lds_a[1];
            const float a2v = (n > 2u) ? lds_a[2] : 0.0f;
            const float a3v = (n > 3u) ? lds_a[3] : 0.0f;
            const float bv0 = w13a_ld_f32_(bp + (u64)lane * 4u);
            const float bv1 = w13a_ld_f32_(bp + (u64)(32u + lane) * 4u);
            const float bv2 = w13a_ld_f32_(bp + (u64)(64u + lane) * 4u);
            const float bv3 = w13a_ld_f32_(bp + (u64)(96u + lane) * 4u);
            if (n == 2u) {
                w13a_lds_st2_(lw + (lane) * 2u, w13a_pack2f_(a0 * bv0, a1 * bv0));
                w13a_lds_st2_(lw + (32u + lane) * 2u, w13a_pack2f_(a0 * bv1, a1 * bv1));
                w13a_lds_st2_(lw + (64u + lane) * 2u, w13a_pack2f_(a0 * bv2, a1 * bv2));
                w13a_lds_st2_(lw + (96u + lane) * 2u, w13a_pack2f_(a0 * bv3, a1 * bv3));
            } else if (n == 3u) {
                u32 o0 = lane * 3u;           lw[o0] = a0*bv0; lw[o0+1u] = a1*bv0; lw[o0+2u] = a2v*bv0;
                u32 o1 = (32u + lane) * 3u;   lw[o1] = a0*bv1; lw[o1+1u] = a1*bv1; lw[o1+2u] = a2v*bv1;
                u32 o2 = (64u + lane) * 3u;   lw[o2] = a0*bv2; lw[o2+1u] = a1*bv2; lw[o2+2u] = a2v*bv2;
                u32 o3 = (96u + lane) * 3u;   lw[o3] = a0*bv3; lw[o3+1u] = a1*bv3; lw[o3+2u] = a2v*bv3;
            } else {
                w13a_lds_st4_(lw + (lane) * 4u,       (f32x4){a0*bv0, a1*bv0, a2v*bv0, a3v*bv0});
                w13a_lds_st4_(lw + (32u + lane) * 4u, (f32x4){a0*bv1, a1*bv1, a2v*bv1, a3v*bv1});
                w13a_lds_st4_(lw + (64u + lane) * 4u, (f32x4){a0*bv2, a1*bv2, a2v*bv2, a3v*bv2});
                w13a_lds_st4_(lw + (96u + lane) * 4u, (f32x4){a0*bv3, a1*bv3, a2v*bv3, a3v*bv3});
            }
            WAVE_LDS_SYNC();
            for (u32 i = 0u; i < n; ++i) {
                w13a_st_f32x4_(cp + (u64)(i * 32u + lane) * 16u, w13a_lds_ld4_(lw + (i * 32u + lane) * 4u));
            }
            return;
        }
        // 5 <= n <= 16: 4 chunks of 32 columns, 100% coalesced 128B loads & stores
        for (u32 j = 0u; j < 4u; ++j) {
            const float bv = w13a_ld_f32_(bp + (u64)(j * 32u + lane) * 4u);
            for (u32 ni = 0u; ni < n; ++ni) {
                lw[lane * n + ni] = lds_a[ni] * bv;
            }
            WAVE_LDS_SYNC();
            w8b_ptr_t c_ch = cp + (u64)(j * 32u * n) * 4u;
            for (u32 i = 0u; i < n; ++i) {
                w13a_st_f32_(c_ch + (u64)(i * 32u + lane) * 4u, lw[i * 32u + lane]);
            }
            WAVE_LDS_SYNC();
        }
        return;
    }
    for (u32 j = 0u; j < 4u; ++j) {
        const u32 col = m0 + j * 32u + lane;
        if (col < m) {
            const float bv = w13a_ld_f32_(b_slice + (u64)col * b_nb1);
            w8b_ptr_t ccol = c_slice + (u64)col * c_nb1;
            for (u32 ni = 0u; ni < n; ++ni) {
                w13a_st_f32_(ccol + (u64)ni * 4u, lds_a[ni] * bv);
            }
        }
    }
"""
    out.append(emit_kernel("k_mm_f32_k1", k1_params, body_k1, occ_128))

    body_k1_sm = r"""    __attribute__((address_space(3), aligned(16))) static float lds_a[16];
    __attribute__((address_space(3), aligned(16))) static float lds_w[2 * 512];
    const u32 lid  = LID_X();
    const u32 wid  = lid >> 5;
    const u32 lane = lid & 31u;
    const u32 bz   = uni_u32_(WG_Z());
    u32 b2 = 0u, b3 = 0u;
    if (bz != 0u) { b2 = bz % batch2; b3 = bz / batch2; }
    const u32 a2 = (r2 == 1u) ? b2 : (b2 / r2);
    const u32 a3 = (r3 == 1u) ? b3 : (b3 / r3);
    w8b_cptr_t abase = a + (u64)a2 * a_nb2 + (u64)a3 * a_nb3;
    if (lid < n) lds_a[lid] = w13a_ld_f32_(abase + (u64)lid * a_nb1);
    BARRIER();

    const u32 m0 = (uni_u32_(WG_X()) * 2u + wid) * 32u;
    if (m0 >= m) return;
    w8b_cptr_t b_slice = b + (u64)b2 * b_nb2 + (u64)b3 * b_nb3;
    w8b_ptr_t  c_slice = c + (u64)b2 * c_nb2 + (u64)b3 * c_nb3;
    if (b_nb1 == 4u && c_nb1 == (u64)n * 4u && m0 + 32u <= m) {
        w8b_cptr_t bp = b_slice + (u64)m0 * 4u;
        w8b_ptr_t  cp = c_slice + (u64)m0 * c_nb1;
        const float bv = w13a_ld_f32_(bp + (u64)lane * 4u);
        if (n == 1u) {
            w13a_st_f32_(cp + (u64)lane * 4u, lds_a[0] * bv);
            return;
        }
        __attribute__((address_space(3))) float * lw = lds_w + wid * 512u;
        for (u32 ni = 0u; ni < n; ++ni) {
            lw[lane * n + ni] = lds_a[ni] * bv;
        }
        WAVE_LDS_SYNC();
        for (u32 i = 0u; i < n; ++i) {
            w13a_st_f32_(cp + (u64)(i * 32u + lane) * 4u, lw[i * 32u + lane]);
        }
        return;
    }
    const u32 col = m0 + lane;
    if (col < m) {
        const float bv = w13a_ld_f32_(b_slice + (u64)col * b_nb1);
        w8b_ptr_t ccol = c_slice + (u64)col * c_nb1;
        for (u32 ni = 0u; ni < n; ++ni) {
            w13a_st_f32_(ccol + (u64)ni * 4u, lds_a[ni] * bv);
        }
    }
"""
    out.append(emit_kernel("k_mm_f32_k1_sm", k1_params, body_k1_sm, occ_64))

    # ------------------------------------------------------------------
    # 3 & 4. k <= 4, n <= 4: k_mm_f32_kn4 (M_WG=512, bx=128) & _sm (M_WG=64, bx=64)
    # ------------------------------------------------------------------
    kn4_params = [
        "w8b_cptr_t a", "w8b_cptr_t b", "w8b_ptr_t c",
        "u64 a_nb1", "u64 a_nb2", "u64 a_nb3",
        "u64 b_nb1", "u64 b_nb2", "u64 b_nb3",
        "u64 c_nb1", "u64 c_nb2", "u64 c_nb3",
        "u32 n", "u32 m", "u32 k", "u32 batch2", "u32 r2", "u32 r3",
    ]
    kn4_cols_comp = []
    for j in range(4):
        col_e = f"lane + {j * 32}u" if j > 0 else "lane"
        kn4_cols_comp.append(f"""        {{
{read_b4_lds("lw", col_e, "k")}
{compute4("a", f"r{j}0", f"r{j}1", f"r{j}2", f"r{j}3", "n", "k", "=")}
        }}""")
    kn4_cols_st = []
    for j in range(4):
        col_e = f"lane + {j * 32}u" if j > 0 else "lane"
        kn4_cols_st.append(f"""        {{
{write_c4_lds("lw", col_e, "n", f"r{j}0", f"r{j}1", f"r{j}2", f"r{j}3")}
        }}""")

    body_kn4 = f"""    __attribute__((address_space(3), aligned(16))) static float lds[4 * 512];
    const u32 lid  = LID_X();
    const u32 wid  = lid >> 5;
    const u32 lane = lid & 31u;
    const u32 m0   = (uni_u32_(WG_X()) * 4u + wid) * 128u;
    if (m0 >= m) return;
    const u32 bz   = uni_u32_(WG_Z());
    u32 b2 = 0u, b3 = 0u;
    if (bz != 0u) {{ b2 = bz % batch2; b3 = bz / batch2; }}
    const u32 a2 = (r2 == 1u) ? b2 : (b2 / r2);
    const u32 a3 = (r3 == 1u) ? b3 : (b3 / r3);
    w8b_cptr_t abase = a + (u64)a2 * a_nb2 + (u64)a3 * a_nb3;
{load_a4("a", "abase", "a_nb1", "n", "k")}

    w8b_cptr_t b_slice = b + (u64)b2 * b_nb2 + (u64)b3 * b_nb3;
    w8b_ptr_t  c_slice = c + (u64)b2 * c_nb2 + (u64)b3 * c_nb3;
    w8b_cptr_t bp = b_slice + (u64)m0 * b_nb1;
    w8b_ptr_t  cp = c_slice + (u64)m0 * c_nb1;
    const bool fast_bc = (b_nb1 == (u64)k * 4u) && (c_nb1 == (u64)n * 4u) && (m0 + 128u <= m) &&
                         ((((u64)bp | (u64)cp) & 15u) == 0u);
    if (fast_bc) {{
        if (k == 4u && n == 4u) {{
            #pragma unroll
            for (u32 j = 0u; j < 4u; ++j) {{
                f32x4 bv = w13a_ld_f32x4_(bp + (u64)(j * 32u + lane) * 16u);
                f32x4 cv;
                cv[0] = (a00*bv[0] + a01*bv[1]) + (a02*bv[2] + a03*bv[3]);
                cv[1] = (a10*bv[0] + a11*bv[1]) + (a12*bv[2] + a13*bv[3]);
                cv[2] = (a20*bv[0] + a21*bv[1]) + (a22*bv[2] + a23*bv[3]);
                cv[3] = (a30*bv[0] + a31*bv[1]) + (a32*bv[2] + a33*bv[3]);
                w13a_st_f32x4_(cp + (u64)(j * 32u + lane) * 16u, cv);
            }}
            return;
        }}
        __attribute__((address_space(3))) float * lw = lds + wid * 512u;
        for (u32 i = 0u; i < k; ++i) {{
            w13a_lds_st4_(lw + (i * 32u + lane) * 4u, w13a_ld_f32x4_(bp + (u64)(i * 32u + lane) * 16u));
        }}
        WAVE_LDS_SYNC();
        float r00=0.0f,r01=0.0f,r02=0.0f,r03=0.0f;
        float r10=0.0f,r11=0.0f,r12=0.0f,r13=0.0f;
        float r20=0.0f,r21=0.0f,r22=0.0f,r23=0.0f;
        float r30=0.0f,r31=0.0f,r32=0.0f,r33=0.0f;
{"".join(kn4_cols_comp)}
        WAVE_LDS_SYNC();
{"".join(kn4_cols_st)}
        WAVE_LDS_SYNC();
        for (u32 i = 0u; i < n; ++i) {{
            w13a_st_f32x4_(cp + (u64)(i * 32u + lane) * 16u, w13a_lds_ld4_(lw + (i * 32u + lane) * 4u));
        }}
        return;
    }}
    for (u32 j = 0u; j < 4u; ++j) {{
        const u32 col = m0 + j * 32u + lane;
        if (col < m) {{
            w8b_cptr_t bcol = b_slice + (u64)col * b_nb1;
            const float b0_ = w13a_ld_f32_(bcol);
            const float b1_ = (k > 1u) ? w13a_ld_f32_(bcol + 4u) : 0.0f;
            const float b2_ = (k > 2u) ? w13a_ld_f32_(bcol + 8u) : 0.0f;
            const float b3_ = (k > 3u) ? w13a_ld_f32_(bcol + 12u) : 0.0f;
            float r0=0.0f, r1=0.0f, r2=0.0f, r3=0.0f;
{compute4("a", "r0", "r1", "r2", "r3", "n", "k", "=")}
            w8b_ptr_t ccol = c_slice + (u64)col * c_nb1;
            w13a_st_f32_(ccol, r0);
            if (n > 1u) w13a_st_f32_(ccol + 4u, r1);
            if (n > 2u) w13a_st_f32_(ccol + 8u, r2);
            if (n > 3u) w13a_st_f32_(ccol + 12u, r3);
        }}
    }}
"""
    out.append(emit_kernel("k_mm_f32_kn4", kn4_params, body_kn4, occ_128))

    body_kn4_sm = f"""    __attribute__((address_space(3), aligned(16))) static float lds[2 * 128];
    const u32 lid  = LID_X();
    const u32 wid  = lid >> 5;
    const u32 lane = lid & 31u;
    const u32 m0   = (uni_u32_(WG_X()) * 2u + wid) * 32u;
    if (m0 >= m) return;
    const u32 bz   = uni_u32_(WG_Z());
    u32 b2 = 0u, b3 = 0u;
    if (bz != 0u) {{ b2 = bz % batch2; b3 = bz / batch2; }}
    const u32 a2 = (r2 == 1u) ? b2 : (b2 / r2);
    const u32 a3 = (r3 == 1u) ? b3 : (b3 / r3);
    w8b_cptr_t abase = a + (u64)a2 * a_nb2 + (u64)a3 * a_nb3;
{load_a4("a", "abase", "a_nb1", "n", "k")}

    w8b_cptr_t b_slice = b + (u64)b2 * b_nb2 + (u64)b3 * b_nb3;
    w8b_ptr_t  c_slice = c + (u64)b2 * c_nb2 + (u64)b3 * c_nb3;
    if (b_nb1 == (u64)k * 4u && c_nb1 == (u64)n * 4u && m0 + 32u <= m) {{
        w8b_cptr_t bp = b_slice + (u64)m0 * b_nb1;
        w8b_ptr_t  cp = c_slice + (u64)m0 * c_nb1;
        __attribute__((address_space(3))) float * lw = lds + wid * 128u;
        for (u32 i = 0u; i < k; ++i) {{
            lw[i * 32u + lane] = w13a_ld_f32_(bp + (u64)(i * 32u + lane) * 4u);
        }}
        WAVE_LDS_SYNC();
        float r0=0.0f, r1=0.0f, r2=0.0f, r3=0.0f;
        {{
{read_b4_lds("lw", "lane", "k")}
{compute4("a", "r0", "r1", "r2", "r3", "n", "k", "=")}
        }}
        WAVE_LDS_SYNC();
        {{
{write_c4_lds("lw", "lane", "n", "r0", "r1", "r2", "r3")}
        }}
        WAVE_LDS_SYNC();
        for (u32 i = 0u; i < n; ++i) {{
            w13a_st_f32_(cp + (u64)(i * 32u + lane) * 4u, lw[i * 32u + lane]);
        }}
        return;
    }}
    const u32 col = m0 + lane;
    if (col < m) {{
        w8b_cptr_t bcol = b_slice + (u64)col * b_nb1;
        const float b0_ = w13a_ld_f32_(bcol);
        const float b1_ = (k > 1u) ? w13a_ld_f32_(bcol + 4u) : 0.0f;
        const float b2_ = (k > 2u) ? w13a_ld_f32_(bcol + 8u) : 0.0f;
        const float b3_ = (k > 3u) ? w13a_ld_f32_(bcol + 12u) : 0.0f;
        float r0=0.0f, r1=0.0f, r2=0.0f, r3=0.0f;
{compute4("a", "r0", "r1", "r2", "r3", "n", "k", "=")}
        w8b_ptr_t ccol = c_slice + (u64)col * c_nb1;
        w13a_st_f32_(ccol, r0);
        if (n > 1u) w13a_st_f32_(ccol + 4u, r1);
        if (n > 2u) w13a_st_f32_(ccol + 8u, r2);
        if (n > 3u) w13a_st_f32_(ccol + 12u, r3);
    }}
"""
    out.append(emit_kernel("k_mm_f32_kn4_sm", kn4_params, body_kn4_sm, occ_64))

    # ------------------------------------------------------------------
    # 5 & 6. Universal 3-op Fused C = A1*B1 + A2*B2 (n, k1, k2 <= 4)
    # ------------------------------------------------------------------
    mm2_params = [
        "w8b_cptr_t a1", "w8b_cptr_t b1", "w8b_cptr_t a2", "w8b_cptr_t b2", "w8b_ptr_t c",
        "u64 a1_nb1", "u64 a1_nb2", "u64 a1_nb3",
        "u64 b1_nb1", "u64 b1_nb2", "u64 b1_nb3",
        "u64 a2_nb1", "u64 a2_nb2", "u64 a2_nb3",
        "u64 b2_nb1", "u64 b2_nb2", "u64 b2_nb3",
        "u64 c_nb1", "u64 c_nb2", "u64 c_nb3",
        "u32 n", "u32 m", "u32 k1", "u32 k2",
        "u32 batch2", "u32 r12", "u32 r13", "u32 r22", "u32 r23",
    ]
    mm2_b1_comp = []
    mm2_b2_k1_comp = []
    mm2_b2_kn_comp = []
    for j in range(4):
        col_e = f"lane + {j * 32}u" if j > 0 else "lane"
        mm2_b1_comp.append(f"""        {{
{read_b4_lds("lw", col_e, "k1")}
{compute4("a", f"r{j}0", f"r{j}1", f"r{j}2", f"r{j}3", "n", "k1", "=")}
        }}""")
        mm2_b2_k1_comp.append(f"""            {{
                const float v_ = w13a_ld_f32_(bp2 + (u64)({col_e}) * 4u);
                r{j}0 += p00 * v_;
                if (n > 1u) r{j}1 += p10 * v_;
                if (n > 2u) r{j}2 += p20 * v_;
                if (n > 3u) r{j}3 += p30 * v_;
            }}""")
        mm2_b2_kn_comp.append(f"""            {{
{read_b4_lds("lw", col_e, "k2")}
{compute4("p", f"r{j}0", f"r{j}1", f"r{j}2", f"r{j}3", "n", "k2", "+=")}
            }}""")

    body_mm2 = f"""    __attribute__((address_space(3), aligned(16))) static float lds[4 * 512];
    const u32 lid  = LID_X();
    const u32 wid  = lid >> 5;
    const u32 lane = lid & 31u;
    const u32 m0   = (uni_u32_(WG_X()) * 4u + wid) * 128u;
    if (m0 >= m) return;
    const u32 bz   = uni_u32_(WG_Z());
    u32 bi2 = 0u, bi3 = 0u;
    if (bz != 0u) {{ bi2 = bz % batch2; bi3 = bz / batch2; }}
    const u32 a1i2 = (r12 == 1u) ? bi2 : (bi2 / r12);
    const u32 a1i3 = (r13 == 1u) ? bi3 : (bi3 / r13);
    const u32 a2i2 = (r22 == 1u) ? bi2 : (bi2 / r22);
    const u32 a2i3 = (r23 == 1u) ? bi3 : (bi3 / r23);
    w8b_cptr_t a1base = a1 + (u64)a1i2 * a1_nb2 + (u64)a1i3 * a1_nb3;
    w8b_cptr_t a2base = a2 + (u64)a2i2 * a2_nb2 + (u64)a2i3 * a2_nb3;
{load_a4("a", "a1base", "a1_nb1", "n", "k1")}
{load_a4("p", "a2base", "a2_nb1", "n", "k2")}

    w8b_cptr_t b1_slice = b1 + (u64)bi2 * b1_nb2 + (u64)bi3 * b1_nb3;
    w8b_cptr_t b2_slice = b2 + (u64)bi2 * b2_nb2 + (u64)bi3 * b2_nb3;
    w8b_ptr_t  c_slice  = c  + (u64)bi2 * c_nb2  + (u64)bi3 * c_nb3;
    w8b_cptr_t bp1 = b1_slice + (u64)m0 * b1_nb1;
    w8b_cptr_t bp2 = b2_slice + (u64)m0 * b2_nb1;
    w8b_ptr_t  cp  = c_slice  + (u64)m0 * c_nb1;
    const bool fast_all = (b1_nb1 == (u64)k1 * 4u) && (b2_nb1 == (u64)k2 * 4u) &&
                          (c_nb1 == (u64)n * 4u) && (m0 + 128u <= m) &&
                          (((u64)cp & 15u) == 0u) &&
                          ((k1 == 1u) || (((u64)bp1 & 15u) == 0u)) &&
                          ((k2 == 1u) || (((u64)bp2 & 15u) == 0u));
    if (fast_all) {{
        __attribute__((address_space(3))) float * lw = lds + wid * 512u;
        float r00=0.0f,r01=0.0f,r02=0.0f,r03=0.0f;
        float r10=0.0f,r11=0.0f,r12=0.0f,r13=0.0f;
        float r20=0.0f,r21=0.0f,r22=0.0f,r23=0.0f;
        float r30=0.0f,r31=0.0f,r32=0.0f,r33=0.0f;
        if (k1 == 1u) {{
            const float u0 = w13a_ld_f32_(bp1 + (u64)lane * 4u);
            const float u1 = w13a_ld_f32_(bp1 + (u64)(32u + lane) * 4u);
            const float u2 = w13a_ld_f32_(bp1 + (u64)(64u + lane) * 4u);
            const float u3 = w13a_ld_f32_(bp1 + (u64)(96u + lane) * 4u);
            r00 = a00*u0; r10 = a00*u1; r20 = a00*u2; r30 = a00*u3;
            if (n > 1u) {{ r01 = a10*u0; r11 = a10*u1; r21 = a10*u2; r31 = a10*u3; }}
            if (n > 2u) {{ r02 = a20*u0; r12 = a20*u1; r22 = a20*u2; r32 = a20*u3; }}
            if (n > 3u) {{ r03 = a30*u0; r13 = a30*u1; r23 = a30*u2; r33 = a30*u3; }}
        }} else {{
            for (u32 i = 0u; i < k1; ++i) {{
                w13a_lds_st4_(lw + (i * 32u + lane) * 4u, w13a_ld_f32x4_(bp1 + (u64)(i * 32u + lane) * 16u));
            }}
            WAVE_LDS_SYNC();
{"".join(mm2_b1_comp)}
            WAVE_LDS_SYNC();
        }}
        if (k2 == 1u) {{
{"".join(mm2_b2_k1_comp)}
        }} else {{
            for (u32 i = 0u; i < k2; ++i) {{
                w13a_lds_st4_(lw + (i * 32u + lane) * 4u, w13a_ld_f32x4_(bp2 + (u64)(i * 32u + lane) * 16u));
            }}
            WAVE_LDS_SYNC();
{"".join(mm2_b2_kn_comp)}
            WAVE_LDS_SYNC();
        }}
{"".join(kn4_cols_st)}
        WAVE_LDS_SYNC();
        for (u32 i = 0u; i < n; ++i) {{
            w13a_st_f32x4_(cp + (u64)(i * 32u + lane) * 16u, w13a_lds_ld4_(lw + (i * 32u + lane) * 4u));
        }}
        return;
    }}
    for (u32 j = 0u; j < 4u; ++j) {{
        const u32 col = m0 + j * 32u + lane;
        if (col < m) {{
            w8b_cptr_t b1c = b1_slice + (u64)col * b1_nb1;
            w8b_cptr_t b2c = b2_slice + (u64)col * b2_nb1;
            float r0=0.0f, r1=0.0f, r2=0.0f, r3=0.0f;
            {{
                const float b0_ = w13a_ld_f32_(b1c);
                const float b1_ = (k1 > 1u) ? w13a_ld_f32_(b1c + 4u) : 0.0f;
                const float b2_ = (k1 > 2u) ? w13a_ld_f32_(b1c + 8u) : 0.0f;
                const float b3_ = (k1 > 3u) ? w13a_ld_f32_(b1c + 12u) : 0.0f;
{compute4("a", "r0", "r1", "r2", "r3", "n", "k1", "=")}
            }}
            {{
                const float b0_ = w13a_ld_f32_(b2c);
                const float b1_ = (k2 > 1u) ? w13a_ld_f32_(b2c + 4u) : 0.0f;
                const float b2_ = (k2 > 2u) ? w13a_ld_f32_(b2c + 8u) : 0.0f;
                const float b3_ = (k2 > 3u) ? w13a_ld_f32_(b2c + 12u) : 0.0f;
{compute4("p", "r0", "r1", "r2", "r3", "n", "k2", "+=")}
            }}
            w8b_ptr_t ccol = c_slice + (u64)col * c_nb1;
            w13a_st_f32_(ccol, r0);
            if (n > 1u) w13a_st_f32_(ccol + 4u, r1);
            if (n > 2u) w13a_st_f32_(ccol + 8u, r2);
            if (n > 3u) w13a_st_f32_(ccol + 12u, r3);
        }}
    }}
"""
    out.append(emit_kernel("k_mm2_add_f32_kn4", mm2_params, body_mm2, occ_128))

    body_mm2_sm = f"""    __attribute__((address_space(3), aligned(16))) static float lds[2 * 128];
    const u32 lid  = LID_X();
    const u32 wid  = lid >> 5;
    const u32 lane = lid & 31u;
    const u32 m0   = (uni_u32_(WG_X()) * 2u + wid) * 32u;
    if (m0 >= m) return;
    const u32 bz   = uni_u32_(WG_Z());
    u32 bi2 = 0u, bi3 = 0u;
    if (bz != 0u) {{ bi2 = bz % batch2; bi3 = bz / batch2; }}
    const u32 a1i2 = (r12 == 1u) ? bi2 : (bi2 / r12);
    const u32 a1i3 = (r13 == 1u) ? bi3 : (bi3 / r13);
    const u32 a2i2 = (r22 == 1u) ? bi2 : (bi2 / r22);
    const u32 a2i3 = (r23 == 1u) ? bi3 : (bi3 / r23);
    w8b_cptr_t a1base = a1 + (u64)a1i2 * a1_nb2 + (u64)a1i3 * a1_nb3;
    w8b_cptr_t a2base = a2 + (u64)a2i2 * a2_nb2 + (u64)a2i3 * a2_nb3;
{load_a4("a", "a1base", "a1_nb1", "n", "k1")}
{load_a4("p", "a2base", "a2_nb1", "n", "k2")}

    w8b_cptr_t b1_slice = b1 + (u64)bi2 * b1_nb2 + (u64)bi3 * b1_nb3;
    w8b_cptr_t b2_slice = b2 + (u64)bi2 * b2_nb2 + (u64)bi3 * b2_nb3;
    w8b_ptr_t  c_slice  = c  + (u64)bi2 * c_nb2  + (u64)bi3 * c_nb3;
    if (b1_nb1 == (u64)k1 * 4u && b2_nb1 == (u64)k2 * 4u && c_nb1 == (u64)n * 4u && m0 + 32u <= m) {{
        w8b_cptr_t bp1 = b1_slice + (u64)m0 * b1_nb1;
        w8b_cptr_t bp2 = b2_slice + (u64)m0 * b2_nb1;
        w8b_ptr_t  cp  = c_slice  + (u64)m0 * c_nb1;
        __attribute__((address_space(3))) float * lw = lds + wid * 128u;
        float r0=0.0f, r1=0.0f, r2=0.0f, r3=0.0f;
        if (k1 == 1u) {{
            const float v_ = w13a_ld_f32_(bp1 + (u64)lane * 4u);
            r0 = a00*v_;
            if (n > 1u) r1 = a10*v_;
            if (n > 2u) r2 = a20*v_;
            if (n > 3u) r3 = a30*v_;
        }} else {{
            for (u32 i = 0u; i < k1; ++i) lw[i * 32u + lane] = w13a_ld_f32_(bp1 + (u64)(i * 32u + lane) * 4u);
            WAVE_LDS_SYNC();
            {{
{read_b4_lds("lw", "lane", "k1")}
{compute4("a", "r0", "r1", "r2", "r3", "n", "k1", "=")}
            }}
            WAVE_LDS_SYNC();
        }}
        if (k2 == 1u) {{
            const float v_ = w13a_ld_f32_(bp2 + (u64)lane * 4u);
            r0 += p00*v_;
            if (n > 1u) r1 += p10*v_;
            if (n > 2u) r2 += p20*v_;
            if (n > 3u) r3 += p30*v_;
        }} else {{
            for (u32 i = 0u; i < k2; ++i) lw[i * 32u + lane] = w13a_ld_f32_(bp2 + (u64)(i * 32u + lane) * 4u);
            WAVE_LDS_SYNC();
            {{
{read_b4_lds("lw", "lane", "k2")}
{compute4("p", "r0", "r1", "r2", "r3", "n", "k2", "+=")}
            }}
            WAVE_LDS_SYNC();
        }}
        {{
{write_c4_lds("lw", "lane", "n", "r0", "r1", "r2", "r3")}
        }}
        WAVE_LDS_SYNC();
        for (u32 i = 0u; i < n; ++i) w13a_st_f32_(cp + (u64)(i * 32u + lane) * 4u, lw[i * 32u + lane]);
        return;
    }}
    const u32 col = m0 + lane;
    if (col < m) {{
        w8b_cptr_t b1c = b1_slice + (u64)col * b1_nb1;
        w8b_cptr_t b2c = b2_slice + (u64)col * b2_nb1;
        float r0=0.0f, r1=0.0f, r2=0.0f, r3=0.0f;
        {{
            const float b0_ = w13a_ld_f32_(b1c);
            const float b1_ = (k1 > 1u) ? w13a_ld_f32_(b1c + 4u) : 0.0f;
            const float b2_ = (k1 > 2u) ? w13a_ld_f32_(b1c + 8u) : 0.0f;
            const float b3_ = (k1 > 3u) ? w13a_ld_f32_(b1c + 12u) : 0.0f;
{compute4("a", "r0", "r1", "r2", "r3", "n", "k1", "=")}
        }}
        {{
            const float b0_ = w13a_ld_f32_(b2c);
            const float b1_ = (k2 > 1u) ? w13a_ld_f32_(b2c + 4u) : 0.0f;
            const float b2_ = (k2 > 2u) ? w13a_ld_f32_(b2c + 8u) : 0.0f;
            const float b3_ = (k2 > 3u) ? w13a_ld_f32_(b2c + 12u) : 0.0f;
{compute4("p", "r0", "r1", "r2", "r3", "n", "k2", "+=")}
        }}
        w8b_ptr_t ccol = c_slice + (u64)col * c_nb1;
        w13a_st_f32_(ccol, r0);
        if (n > 1u) w13a_st_f32_(ccol + 4u, r1);
        if (n > 2u) w13a_st_f32_(ccol + 8u, r2);
        if (n > 3u) w13a_st_f32_(ccol + 12u, r3);
    }}
"""
    out.append(emit_kernel("k_mm2_add_f32_kn4_sm", mm2_params, body_mm2_sm, occ_64))

    # ------------------------------------------------------------------
    # 7 & 8. Universal 2-op Fused C = A*B + D (n, k <= 4, D same-shape or broadcast)
    # ------------------------------------------------------------------
    mm_add_params = [
        "w8b_cptr_t a", "w8b_cptr_t b", "w8b_cptr_t d", "w8b_ptr_t c",
        "u64 a_nb1", "u64 a_nb2", "u64 a_nb3",
        "u64 b_nb1", "u64 b_nb2", "u64 b_nb3",
        "u64 d_nb1", "u64 d_nb2", "u64 d_nb3",
        "u64 c_nb1", "u64 c_nb2", "u64 c_nb3",
        "u32 n", "u32 m", "u32 k", "u32 batch2", "u32 r2", "u32 r3",
        "u32 d_ne0", "u32 d_ne1", "u32 d_ne2", "u32 d_ne3",
    ]
    mm_add_d_add = []
    for j in range(4):
        col_e = f"lane + {j * 32}u" if j > 0 else "lane"
        mm_add_d_add.append(f"""            {{
{read_b4_lds("lw", col_e, "n")}
                r{j}0 += b0_;
                if (n > 1u) r{j}1 += b1_;
                if (n > 2u) r{j}2 += b2_;
                if (n > 3u) r{j}3 += b3_;
            }}""")

    body_mm_add = f"""    __attribute__((address_space(3), aligned(16))) static float lds[4 * 512];
    const u32 lid  = LID_X();
    const u32 wid  = lid >> 5;
    const u32 lane = lid & 31u;
    const u32 m0   = (uni_u32_(WG_X()) * 4u + wid) * 128u;
    if (m0 >= m) return;
    const u32 bz   = uni_u32_(WG_Z());
    u32 b2 = 0u, b3 = 0u;
    if (bz != 0u) {{ b2 = bz % batch2; b3 = bz / batch2; }}
    const u32 a2 = (r2 == 1u) ? b2 : (b2 / r2);
    const u32 a3 = (r3 == 1u) ? b3 : (b3 / r3);
    w8b_cptr_t abase = a + (u64)a2 * a_nb2 + (u64)a3 * a_nb3;
{load_a4("a", "abase", "a_nb1", "n", "k")}

    w8b_cptr_t b_slice = b + (u64)b2 * b_nb2 + (u64)b3 * b_nb3;
    w8b_ptr_t  c_slice = c + (u64)b2 * c_nb2 + (u64)b3 * c_nb3;
    const u32 db2 = (d_ne2 == 1u) ? 0u : b2;
    const u32 db3 = (d_ne3 == 1u) ? 0u : b3;
    w8b_cptr_t d_slice = d + (u64)db2 * d_nb2 + (u64)db3 * d_nb3;
    w8b_cptr_t bp = b_slice + (u64)m0 * b_nb1;
    w8b_ptr_t  cp = c_slice + (u64)m0 * c_nb1;
    const bool d_same_contig = (d_ne0 == n) && (d_ne1 == m) && (d_nb1 == (u64)n * 4u);
    const bool d_bias = (d_ne1 == 1u);
    const bool fast_bc = (b_nb1 == (u64)k * 4u) && (c_nb1 == (u64)n * 4u) && (m0 + 128u <= m) &&
                         ((((u64)bp | (u64)cp) & 15u) == 0u) &&
                         (d_bias || (d_same_contig && (((u64)(d_slice + (u64)m0 * d_nb1) & 15u) == 0u)));
    if (fast_bc) {{
        __attribute__((address_space(3))) float * lw = lds + wid * 512u;
        for (u32 i = 0u; i < k; ++i) {{
            w13a_lds_st4_(lw + (i * 32u + lane) * 4u, w13a_ld_f32x4_(bp + (u64)(i * 32u + lane) * 16u));
        }}
        WAVE_LDS_SYNC();
        float r00=0.0f,r01=0.0f,r02=0.0f,r03=0.0f;
        float r10=0.0f,r11=0.0f,r12=0.0f,r13=0.0f;
        float r20=0.0f,r21=0.0f,r22=0.0f,r23=0.0f;
        float r30=0.0f,r31=0.0f,r32=0.0f,r33=0.0f;
{"".join(kn4_cols_comp)}
        WAVE_LDS_SYNC();
        if (d_bias) {{
            const float d0 = w13a_ld_f32_(d_slice);
            const float d1 = (d_ne0 == 1u) ? d0 : ((n > 1u) ? w13a_ld_f32_(d_slice + 4u) : 0.0f);
            const float d2 = (d_ne0 == 1u) ? d0 : ((n > 2u) ? w13a_ld_f32_(d_slice + 8u) : 0.0f);
            const float d3 = (d_ne0 == 1u) ? d0 : ((n > 3u) ? w13a_ld_f32_(d_slice + 12u) : 0.0f);
            r00 += d0; r10 += d0; r20 += d0; r30 += d0;
            if (n > 1u) {{ r01 += d1; r11 += d1; r21 += d1; r31 += d1; }}
            if (n > 2u) {{ r02 += d2; r12 += d2; r22 += d2; r32 += d2; }}
            if (n > 3u) {{ r03 += d3; r13 += d3; r23 += d3; r33 += d3; }}
        }} else {{
            w8b_cptr_t dp = d_slice + (u64)m0 * d_nb1;
            for (u32 i = 0u; i < n; ++i) {{
                w13a_lds_st4_(lw + (i * 32u + lane) * 4u, w13a_ld_f32x4_(dp + (u64)(i * 32u + lane) * 16u));
            }}
            WAVE_LDS_SYNC();
{"".join(mm_add_d_add)}
            WAVE_LDS_SYNC();
        }}
{"".join(kn4_cols_st)}
        WAVE_LDS_SYNC();
        for (u32 i = 0u; i < n; ++i) {{
            w13a_st_f32x4_(cp + (u64)(i * 32u + lane) * 16u, w13a_lds_ld4_(lw + (i * 32u + lane) * 4u));
        }}
        return;
    }}
    for (u32 j = 0u; j < 4u; ++j) {{
        const u32 col = m0 + j * 32u + lane;
        if (col < m) {{
            w8b_cptr_t bcol = b_slice + (u64)col * b_nb1;
            const float b0_ = w13a_ld_f32_(bcol);
            const float b1_ = (k > 1u) ? w13a_ld_f32_(bcol + 4u) : 0.0f;
            const float b2_ = (k > 2u) ? w13a_ld_f32_(bcol + 8u) : 0.0f;
            const float b3_ = (k > 3u) ? w13a_ld_f32_(bcol + 12u) : 0.0f;
            float r0=0.0f, r1=0.0f, r2=0.0f, r3=0.0f;
{compute4("a", "r0", "r1", "r2", "r3", "n", "k", "=")}
            w8b_cptr_t dcol = d_slice + (u64)((d_ne1 == 1u) ? 0u : col) * d_nb1;
            const float d0_ = w13a_ld_f32_(dcol);
            r0 += d0_;
            if (n > 1u) r1 += (d_ne0 == 1u) ? d0_ : w13a_ld_f32_(dcol + 4u);
            if (n > 2u) r2 += (d_ne0 == 1u) ? d0_ : w13a_ld_f32_(dcol + 8u);
            if (n > 3u) r3 += (d_ne0 == 1u) ? d0_ : w13a_ld_f32_(dcol + 12u);
            w8b_ptr_t ccol = c_slice + (u64)col * c_nb1;
            w13a_st_f32_(ccol, r0);
            if (n > 1u) w13a_st_f32_(ccol + 4u, r1);
            if (n > 2u) w13a_st_f32_(ccol + 8u, r2);
            if (n > 3u) w13a_st_f32_(ccol + 12u, r3);
        }}
    }}
"""
    out.append(emit_kernel("k_mm_add_f32_kn4", mm_add_params, body_mm_add, occ_128))

    body_mm_add_sm = f"""    __attribute__((address_space(3), aligned(16))) static float lds[2 * 128];
    const u32 lid  = LID_X();
    const u32 wid  = lid >> 5;
    const u32 lane = lid & 31u;
    const u32 m0   = (uni_u32_(WG_X()) * 2u + wid) * 32u;
    if (m0 >= m) return;
    const u32 bz   = uni_u32_(WG_Z());
    u32 b2 = 0u, b3 = 0u;
    if (bz != 0u) {{ b2 = bz % batch2; b3 = bz / batch2; }}
    const u32 a2 = (r2 == 1u) ? b2 : (b2 / r2);
    const u32 a3 = (r3 == 1u) ? b3 : (b3 / r3);
    w8b_cptr_t abase = a + (u64)a2 * a_nb2 + (u64)a3 * a_nb3;
{load_a4("a", "abase", "a_nb1", "n", "k")}

    w8b_cptr_t b_slice = b + (u64)b2 * b_nb2 + (u64)b3 * b_nb3;
    w8b_ptr_t  c_slice = c + (u64)b2 * c_nb2 + (u64)b3 * c_nb3;
    const u32 db2 = (d_ne2 == 1u) ? 0u : b2;
    const u32 db3 = (d_ne3 == 1u) ? 0u : b3;
    w8b_cptr_t d_slice = d + (u64)db2 * d_nb2 + (u64)db3 * d_nb3;
    const bool d_same_contig = (d_ne0 == n) && (d_ne1 == m) && (d_nb1 == (u64)n * 4u);
    const bool d_bias = (d_ne1 == 1u);
    if (b_nb1 == (u64)k * 4u && c_nb1 == (u64)n * 4u && m0 + 32u <= m && (d_bias || d_same_contig)) {{
        w8b_cptr_t bp = b_slice + (u64)m0 * b_nb1;
        w8b_ptr_t  cp = c_slice + (u64)m0 * c_nb1;
        __attribute__((address_space(3))) float * lw = lds + wid * 128u;
        for (u32 i = 0u; i < k; ++i) lw[i * 32u + lane] = w13a_ld_f32_(bp + (u64)(i * 32u + lane) * 4u);
        WAVE_LDS_SYNC();
        float r0=0.0f, r1=0.0f, r2=0.0f, r3=0.0f;
        {{
{read_b4_lds("lw", "lane", "k")}
{compute4("a", "r0", "r1", "r2", "r3", "n", "k", "=")}
        }}
        WAVE_LDS_SYNC();
        if (d_bias) {{
            const float d0_ = w13a_ld_f32_(d_slice);
            r0 += d0_;
            if (n > 1u) r1 += (d_ne0 == 1u) ? d0_ : w13a_ld_f32_(d_slice + 4u);
            if (n > 2u) r2 += (d_ne0 == 1u) ? d0_ : w13a_ld_f32_(d_slice + 8u);
            if (n > 3u) r3 += (d_ne0 == 1u) ? d0_ : w13a_ld_f32_(d_slice + 12u);
        }} else {{
            w8b_cptr_t dp = d_slice + (u64)m0 * d_nb1;
            for (u32 i = 0u; i < n; ++i) lw[i * 32u + lane] = w13a_ld_f32_(dp + (u64)(i * 32u + lane) * 4u);
            WAVE_LDS_SYNC();
            {{
{read_b4_lds("lw", "lane", "n")}
                r0 += b0_;
                if (n > 1u) r1 += b1_;
                if (n > 2u) r2 += b2_;
                if (n > 3u) r3 += b3_;
            }}
            WAVE_LDS_SYNC();
        }}
        {{
{write_c4_lds("lw", "lane", "n", "r0", "r1", "r2", "r3")}
        }}
        WAVE_LDS_SYNC();
        for (u32 i = 0u; i < n; ++i) w13a_st_f32_(cp + (u64)(i * 32u + lane) * 4u, lw[i * 32u + lane]);
        return;
    }}
    const u32 col = m0 + lane;
    if (col < m) {{
        w8b_cptr_t bcol = b_slice + (u64)col * b_nb1;
        const float b0_ = w13a_ld_f32_(bcol);
        const float b1_ = (k > 1u) ? w13a_ld_f32_(bcol + 4u) : 0.0f;
        const float b2_ = (k > 2u) ? w13a_ld_f32_(bcol + 8u) : 0.0f;
        const float b3_ = (k > 3u) ? w13a_ld_f32_(bcol + 12u) : 0.0f;
        float r0=0.0f, r1=0.0f, r2=0.0f, r3=0.0f;
{compute4("a", "r0", "r1", "r2", "r3", "n", "k", "=")}
        w8b_cptr_t dcol = d_slice + (u64)((d_ne1 == 1u) ? 0u : col) * d_nb1;
        const float d0_ = w13a_ld_f32_(dcol);
        r0 += d0_;
        if (n > 1u) r1 += (d_ne0 == 1u) ? d0_ : w13a_ld_f32_(dcol + 4u);
        if (n > 2u) r2 += (d_ne0 == 1u) ? d0_ : w13a_ld_f32_(dcol + 8u);
        if (n > 3u) r3 += (d_ne0 == 1u) ? d0_ : w13a_ld_f32_(dcol + 12u);
        w8b_ptr_t ccol = c_slice + (u64)col * c_nb1;
        w13a_st_f32_(ccol, r0);
        if (n > 1u) w13a_st_f32_(ccol + 4u, r1);
        if (n > 2u) w13a_st_f32_(ccol + 8u, r2);
        if (n > 3u) w13a_st_f32_(ccol + 12u, r3);
    }}
"""
    out.append(emit_kernel("k_mm_add_f32_kn4_sm", mm_add_params, body_mm_add_sm, occ_64))

    # ------------------------------------------------------------------
    # 9. General k <= 16, n <= 16 (+ optional nullable D add): k_mm_f32_kn16 (bx=128, M_WG=128)
    # ------------------------------------------------------------------
    kn16_fma = []
    for g in range(4):
        base_r = g * 4
        lines = "\n".join(
            f"                c{base_r + i} += lds_a[({base_r + i}u) * 16u + ki] * bv;"
            for i in range(4)
        )
        if g == 0:
            kn16_fma.append(lines)
        else:
            kn16_fma.append(f"            if (n > {base_r}u) {{\n{lines}\n            }}")
    kn16_fma_s = "\n".join(kn16_fma)

    kn16_add_d_lds = "\n".join(
        f"            if (n > {i}u) c{i} += lw[lane * n + {i}u];" for i in range(16)
    )
    kn16_add_d_bias = "\n".join(
        f"            if (n > {i}u) c{i} += (d_ne0 == 1u) ? d0_ : w13a_ld_f32_(d_slice + {i * 4}u);" for i in range(16)
    )
    kn16_add_d_gen = "\n".join(
        f"            if (n > {i}u) c{i} += (d_ne0 == 1u) ? d0_ : w13a_ld_f32_(dcol + {i * 4}u);" for i in range(16)
    )
    kn16_st_lds = "\n".join(
        f"            if (n > {i}u) lw[lane * n + {i}u] = c{i};" for i in range(16)
    )
    kn16_st_gen = "\n".join(
        f"            if (n > {i}u) w13a_st_f32_(ccol + {i * 4}u, c{i});" for i in range(16)
    )

    body_kn16 = f"""    __attribute__((address_space(3), aligned(16))) static float lds_a[16 * 16];
    __attribute__((address_space(3), aligned(16))) static float lds_w[4 * 32 * 16];
    const u32 lid  = LID_X();
    const u32 wid  = lid >> 5;
    const u32 lane = lid & 31u;
    const u32 bz   = uni_u32_(WG_Z());
    u32 b2 = 0u, b3 = 0u;
    if (bz != 0u) {{ b2 = bz % batch2; b3 = bz / batch2; }}
    const u32 a2 = (r2 == 1u) ? b2 : (b2 / r2);
    const u32 a3 = (r3 == 1u) ? b3 : (b3 / r3);
    w8b_cptr_t abase = a + (u64)a2 * a_nb2 + (u64)a3 * a_nb3;
    for (u32 idx = lid; idx < 256u; idx += 128u) {{
        const u32 ri = idx >> 4;
        const u32 ki = idx & 15u;
        lds_a[idx] = (ri < n && ki < k) ? w13a_ld_f32_(abase + (u64)ri * a_nb1 + (u64)ki * 4u) : 0.0f;
    }}
    BARRIER();

    const u32 m0 = (uni_u32_(WG_X()) * 4u + wid) * 32u;
    if (m0 >= m) return;
    w8b_cptr_t b_slice = b + (u64)b2 * b_nb2 + (u64)b3 * b_nb3;
    w8b_ptr_t  c_slice = c + (u64)b2 * c_nb2 + (u64)b3 * c_nb3;
    __attribute__((address_space(3))) float * lw = lds_w + wid * 512u;
    const bool b_fast = (b_nb1 == (u64)k * 4u) && (m0 + 32u <= m);
    if (b_fast) {{
        w8b_cptr_t bp = b_slice + (u64)m0 * b_nb1;
        for (u32 i = 0u; i < k; ++i) {{
            lw[i * 32u + lane] = w13a_ld_f32_(bp + (u64)(i * 32u + lane) * 4u);
        }}
        WAVE_LDS_SYNC();
    }}
    const u32 col = m0 + lane;
    if (col >= m) return;
    float c0=0.0f,c1=0.0f,c2=0.0f,c3=0.0f,c4=0.0f,c5=0.0f,c6=0.0f,c7=0.0f;
    float c8=0.0f,c9=0.0f,c10=0.0f,c11=0.0f,c12=0.0f,c13=0.0f,c14=0.0f,c15=0.0f;
    w8b_cptr_t bcol = b_slice + (u64)col * b_nb1;
    for (u32 ki = 0u; ki < k; ++ki) {{
        const float bv = b_fast ? lw[lane * k + ki] : w13a_ld_f32_(bcol + (u64)ki * 4u);
{kn16_fma_s}
    }}
    if (d != (w8b_cptr_t)0) {{
        const u32 db2 = (d_ne2 == 1u) ? 0u : b2;
        const u32 db3 = (d_ne3 == 1u) ? 0u : b3;
        w8b_cptr_t d_slice = d + (u64)db2 * d_nb2 + (u64)db3 * d_nb3;
        if (d_ne1 == 1u) {{
            const float d0_ = w13a_ld_f32_(d_slice);
{kn16_add_d_bias}
        }} else if (d_ne0 == n && d_ne1 == m && d_nb1 == (u64)n * 4u && m0 + 32u <= m) {{
            WAVE_LDS_SYNC();
            w8b_cptr_t dp = d_slice + (u64)m0 * d_nb1;
            for (u32 i = 0u; i < n; ++i) {{
                lw[i * 32u + lane] = w13a_ld_f32_(dp + (u64)(i * 32u + lane) * 4u);
            }}
            WAVE_LDS_SYNC();
{kn16_add_d_lds}
        }} else {{
            w8b_cptr_t dcol = d_slice + (u64)col * d_nb1;
            const float d0_ = w13a_ld_f32_(dcol);
{kn16_add_d_gen}
        }}
    }}
    if (c_nb1 == (u64)n * 4u && m0 + 32u <= m) {{
        WAVE_LDS_SYNC();
{kn16_st_lds}
        WAVE_LDS_SYNC();
        w8b_ptr_t cp = c_slice + (u64)m0 * c_nb1;
        for (u32 i = 0u; i < n; ++i) {{
            w13a_st_f32_(cp + (u64)(i * 32u + lane) * 4u, lw[i * 32u + lane]);
        }}
    }} else {{
        w8b_ptr_t ccol = c_slice + (u64)col * c_nb1;
{kn16_st_gen}
    }}
"""
    out.append(emit_kernel("k_mm_f32_kn16", mm_add_params, body_kn16, occ_128))

    # ------------------------------------------------------------------
    # 10. General k <= 32, n <= 32: k_mm_f32_kn32 (bx=64, M_WG=64, 20 KB LDS)
    # ------------------------------------------------------------------
    kn32_fma = []
    for g in range(4):
        base_r = g * 4
        lines = "\n".join(
            f"                c{base_r + i} += lds_a[(ni0 + {base_r + i}u) * 32u + ki] * bv;"
            for i in range(4)
        )
        if g == 0:
            kn32_fma.append(lines)
        else:
            kn32_fma.append(f"            if (ni_lim > {base_r}u) {{\n{lines}\n            }}")
    kn32_fma_s = "\n".join(kn32_fma)
    kn32_st_lds = "\n".join(
        f"            if (ni_lim > {i}u) lc[lane * n + ni0 + {i}u] = c{i};" for i in range(16)
    )
    kn32_st_gen = "\n".join(
        f"            if (ni_lim > {i}u) w13a_st_f32_(ccol + (u64)(ni0 + {i}u) * 4u, c{i});" for i in range(16)
    )

    body_kn32 = f"""    __attribute__((address_space(3), aligned(16))) static float lds_a[32 * 32];
    __attribute__((address_space(3), aligned(16))) static float lds_b[2 * 32 * 32];
    __attribute__((address_space(3), aligned(16))) static float lds_c[2 * 32 * 32];
    const u32 lid  = LID_X();
    const u32 wid  = lid >> 5;
    const u32 lane = lid & 31u;
    const u32 bz   = uni_u32_(WG_Z());
    u32 b2 = 0u, b3 = 0u;
    if (bz != 0u) {{ b2 = bz % batch2; b3 = bz / batch2; }}
    const u32 a2 = (r2 == 1u) ? b2 : (b2 / r2);
    const u32 a3 = (r3 == 1u) ? b3 : (b3 / r3);
    w8b_cptr_t abase = a + (u64)a2 * a_nb2 + (u64)a3 * a_nb3;
    for (u32 idx = lid; idx < 1024u; idx += 64u) {{
        const u32 ri = idx >> 5;
        const u32 ki = idx & 31u;
        lds_a[idx] = (ri < n && ki < k) ? w13a_ld_f32_(abase + (u64)ri * a_nb1 + (u64)ki * 4u) : 0.0f;
    }}
    BARRIER();

    const u32 m0 = (uni_u32_(WG_X()) * 2u + wid) * 32u;
    if (m0 >= m) return;
    w8b_cptr_t b_slice = b + (u64)b2 * b_nb2 + (u64)b3 * b_nb3;
    w8b_ptr_t  c_slice = c + (u64)b2 * c_nb2 + (u64)b3 * c_nb3;
    __attribute__((address_space(3))) float * lb = lds_b + wid * 1024u;
    __attribute__((address_space(3))) float * lc = lds_c + wid * 1024u;
    const bool b_fast = (b_nb1 == (u64)k * 4u) && (m0 + 32u <= m);
    if (b_fast) {{
        w8b_cptr_t bp = b_slice + (u64)m0 * b_nb1;
        for (u32 i = 0u; i < k; ++i) {{
            lb[i * 32u + lane] = w13a_ld_f32_(bp + (u64)(i * 32u + lane) * 4u);
        }}
        WAVE_LDS_SYNC();
    }}
    const u32 col = m0 + lane;
    if (col >= m) return;
    const bool c_fast = (c_nb1 == (u64)n * 4u) && (m0 + 32u <= m);
    w8b_cptr_t bcol = b_slice + (u64)col * b_nb1;
    w8b_ptr_t  ccol = c_slice + (u64)col * c_nb1;
    for (u32 ni0 = 0u; ni0 < n; ni0 += 16u) {{
        u32 ni_lim = n - ni0;
        if (ni_lim > 16u) ni_lim = 16u;
        float c0=0.0f,c1=0.0f,c2=0.0f,c3=0.0f,c4=0.0f,c5=0.0f,c6=0.0f,c7=0.0f;
        float c8=0.0f,c9=0.0f,c10=0.0f,c11=0.0f,c12=0.0f,c13=0.0f,c14=0.0f,c15=0.0f;
        for (u32 ki = 0u; ki < k; ++ki) {{
            const float bv = b_fast ? lb[lane * k + ki] : w13a_ld_f32_(bcol + (u64)ki * 4u);
{kn32_fma_s}
        }}
        if (c_fast) {{
{kn32_st_lds}
        }} else {{
{kn32_st_gen}
        }}
    }}
    if (c_fast) {{
        WAVE_LDS_SYNC();
        w8b_ptr_t cp = c_slice + (u64)m0 * c_nb1;
        for (u32 i = 0u; i < n; ++i) {{
            w13a_st_f32_(cp + (u64)(i * 32u + lane) * 4u, lc[i * 32u + lane]);
        }}
    }}
"""
    occ_kn32 = "amdgpu_flat_work_group_size(64, 64), amdgpu_waves_per_eu(3, 16)"
    out.append(emit_kernel("k_mm_f32_kn32", kn4_params, body_kn32, occ_kn32))

    # ------------------------------------------------------------------
    # 11. Small-K Skinny GEMM (k <= 16, arbitrary n > 16, arbitrary m): BN=64, BM=32, bx=128
    # ------------------------------------------------------------------
    smallk_params = [
        "w8b_cptr_t a", "w8b_cptr_t b", "w8b_ptr_t c",
        "u64 a_nb1", "u64 a_nb2", "u64 a_nb3",
        "u64 b_nb1", "u64 b_nb2", "u64 b_nb3",
        "u64 c_nb1", "u64 c_nb2", "u64 c_nb3",
        "u32 n", "u32 m", "u32 k", "u32 nt", "u32 batch2", "u32 r2", "u32 r3",
    ]
    body_smallk = r"""    __attribute__((address_space(3), aligned(16))) static float lds_a[64 * 17];
    __attribute__((address_space(3), aligned(16))) static float lds_b[32 * 17];
    const u32 lid  = LID_X();
    const u32 wid  = lid >> 5;
    const u32 lane = lid & 31u;
    const u32 wg   = uni_u32_(WG_X());
    const u32 nt_i = wg % nt;
    const u32 mt_i = wg / nt;
    const u32 n0   = nt_i * 64u;
    const u32 m0   = mt_i * 32u;
    const u32 bz   = uni_u32_(WG_Z());
    u32 b2 = 0u, b3 = 0u;
    if (bz != 0u) { b2 = bz % batch2; b3 = bz / batch2; }
    const u32 a2 = (r2 == 1u) ? b2 : (b2 / r2);
    const u32 a3 = (r3 == 1u) ? b3 : (b3 / r3);
    w8b_cptr_t a_slice = a + (u64)a2 * a_nb2 + (u64)a3 * a_nb3;
    w8b_cptr_t b_slice = b + (u64)b2 * b_nb2 + (u64)b3 * b_nb3;
    w8b_ptr_t  c_slice = c + (u64)b2 * c_nb2 + (u64)b3 * c_nb3;

    if (k == 1u) {
        if (lid < 64u) {
            const u32 ri = n0 + lid;
            lds_a[lid * 17u] = (ri < n) ? w13a_ld_f32_(a_slice + (u64)ri * a_nb1) : 0.0f;
        } else if (lid < 96u) {
            const u32 ci = lid - 64u;
            const u32 mi = m0 + ci;
            lds_b[ci * 17u] = (mi < m) ? w13a_ld_f32_(b_slice + (u64)mi * b_nb1) : 0.0f;
        }
    } else {
        for (u32 idx = lid; idx < 64u * 16u; idx += 128u) {
            const u32 r = idx >> 4;
            const u32 ki = idx & 15u;
            if (ki < k) {
                const u32 ri = n0 + r;
                lds_a[r * 17u + ki] = (ri < n) ? w13a_ld_f32_(a_slice + (u64)ri * a_nb1 + (u64)ki * 4u) : 0.0f;
            }
        }
        for (u32 idx = lid; idx < 32u * 16u; idx += 128u) {
            const u32 ci = idx >> 4;
            const u32 ki = idx & 15u;
            if (ki < k) {
                const u32 mi = m0 + ci;
                lds_b[ci * 17u + ki] = (mi < m) ? w13a_ld_f32_(b_slice + (u64)mi * b_nb1 + (u64)ki * 4u) : 0.0f;
            }
        }
    }
    BARRIER();

    float s00=0.0f,s01=0.0f,s02=0.0f,s03=0.0f,s04=0.0f,s05=0.0f,s06=0.0f,s07=0.0f;
    float s10=0.0f,s11=0.0f,s12=0.0f,s13=0.0f,s14=0.0f,s15=0.0f,s16=0.0f,s17=0.0f;
    const u32 wcol = wid * 8u;
    for (u32 ki = 0u; ki < k; ++ki) {
        const float ar0 = lds_a[lane * 17u + ki];
        const float ar1 = lds_a[(lane + 32u) * 17u + ki];
        const float b0 = lds_b[(wcol + 0u) * 17u + ki];
        const float b1 = lds_b[(wcol + 1u) * 17u + ki];
        const float b2v = lds_b[(wcol + 2u) * 17u + ki];
        const float b3v = lds_b[(wcol + 3u) * 17u + ki];
        const float b4 = lds_b[(wcol + 4u) * 17u + ki];
        const float b5 = lds_b[(wcol + 5u) * 17u + ki];
        const float b6 = lds_b[(wcol + 6u) * 17u + ki];
        const float b7 = lds_b[(wcol + 7u) * 17u + ki];
        s00 += ar0 * b0;  s10 += ar1 * b0;
        s01 += ar0 * b1;  s11 += ar1 * b1;
        s02 += ar0 * b2v; s12 += ar1 * b2v;
        s03 += ar0 * b3v; s13 += ar1 * b3v;
        s04 += ar0 * b4;  s14 += ar1 * b4;
        s05 += ar0 * b5;  s15 += ar1 * b5;
        s06 += ar0 * b6;  s16 += ar1 * b6;
        s07 += ar0 * b7;  s17 += ar1 * b7;
    }
    const u32 r0 = n0 + lane;
    const u32 r1 = n0 + 32u + lane;
    const bool ok0 = r0 < n;
    const bool ok1 = r1 < n;
    const u32 mc0 = m0 + wcol;
    #define W13A_ST_COL_(J_, V0_, V1_) do { \
        const u32 mc_ = mc0 + (J_); \
        if (mc_ < m) { \
            w8b_ptr_t cc_ = c_slice + (u64)mc_ * c_nb1; \
            if (ok0) w13a_st_f32_(cc_ + (u64)r0 * 4u, (V0_)); \
            if (ok1) w13a_st_f32_(cc_ + (u64)r1 * 4u, (V1_)); \
        } \
    } while (0)
    W13A_ST_COL_(0u, s00, s10);
    W13A_ST_COL_(1u, s01, s11);
    W13A_ST_COL_(2u, s02, s12);
    W13A_ST_COL_(3u, s03, s13);
    W13A_ST_COL_(4u, s04, s14);
    W13A_ST_COL_(5u, s05, s15);
    W13A_ST_COL_(6u, s06, s16);
    W13A_ST_COL_(7u, s07, s17);
    #undef W13A_ST_COL_
"""
    out.append(emit_kernel("k_mm_f32_smallk", smallk_params, body_smallk, occ_128))

    # ------------------------------------------------------------------
    # 12. Small-N Skinny GEMM (n <= 16, k > 16, arbitrary m): BN=16, BM=32, BK=32, bx=128
    # ------------------------------------------------------------------
    body_smalln = r"""    __attribute__((address_space(3), aligned(16))) static float lds_a[16 * 33];
    __attribute__((address_space(3), aligned(16))) static float lds_b[32 * 33];
    const u32 lid  = LID_X();
    const u32 wid  = lid >> 5;
    const u32 lane = lid & 31u;
    const u32 m0   = uni_u32_(WG_X()) * 32u;
    if (m0 >= m) return;
    const u32 bz   = uni_u32_(WG_Z());
    u32 b2 = 0u, b3 = 0u;
    if (bz != 0u) { b2 = bz % batch2; b3 = bz / batch2; }
    const u32 a2 = (r2 == 1u) ? b2 : (b2 / r2);
    const u32 a3 = (r3 == 1u) ? b3 : (b3 / r3);
    w8b_cptr_t a_slice = a + (u64)a2 * a_nb2 + (u64)a3 * a_nb3;
    w8b_cptr_t b_slice = b + (u64)b2 * b_nb2 + (u64)b3 * b_nb3;
    w8b_ptr_t  c_slice = c + (u64)b2 * c_nb2 + (u64)b3 * c_nb3;

    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    const u32 rbase = wid * 4u;
    for (u32 k0 = 0u; k0 < k; k0 += 32u) {
        const u32 kk = k0 + lane;
        const bool k_ok = kk < k;
        #pragma unroll
        for (u32 j = 0u; j < 4u; ++j) {
            const u32 ri = rbase + j;
            lds_a[ri * 33u + lane] = (ri < n && k_ok)
                ? w13a_ld_f32_(a_slice + (u64)ri * a_nb1 + (u64)kk * 4u) : 0.0f;
        }
        #pragma unroll
        for (u32 j = 0u; j < 8u; ++j) {
            const u32 ci = wid * 8u + j;
            const u32 mi = m0 + ci;
            lds_b[ci * 33u + lane] = (mi < m && k_ok)
                ? w13a_ld_f32_(b_slice + (u64)mi * b_nb1 + (u64)kk * 4u) : 0.0f;
        }
        BARRIER();
        u32 ke = k - k0;
        if (ke > 32u) ke = 32u;
        const u32 a0o = (rbase + 0u) * 33u;
        const u32 a1o = (rbase + 1u) * 33u;
        const u32 a2o = (rbase + 2u) * 33u;
        const u32 a3o = (rbase + 3u) * 33u;
        const u32 bo  = lane * 33u;
        if (ke == 32u) {
            #pragma unroll 4
            for (u32 ki = 0u; ki < 32u; ++ki) {
                const float bv = lds_b[bo + ki];
                acc0 += lds_a[a0o + ki] * bv;
                acc1 += lds_a[a1o + ki] * bv;
                acc2 += lds_a[a2o + ki] * bv;
                acc3 += lds_a[a3o + ki] * bv;
            }
        } else {
            for (u32 ki = 0u; ki < ke; ++ki) {
                const float bv = lds_b[bo + ki];
                acc0 += lds_a[a0o + ki] * bv;
                acc1 += lds_a[a1o + ki] * bv;
                acc2 += lds_a[a2o + ki] * bv;
                acc3 += lds_a[a3o + ki] * bv;
            }
        }
        BARRIER();
    }
    if (c_nb1 == (u64)n * 4u && m0 + 32u <= m) {
        if (rbase + 0u < n) lds_b[lane * n + rbase + 0u] = acc0;
        if (rbase + 1u < n) lds_b[lane * n + rbase + 1u] = acc1;
        if (rbase + 2u < n) lds_b[lane * n + rbase + 2u] = acc2;
        if (rbase + 3u < n) lds_b[lane * n + rbase + 3u] = acc3;
        BARRIER();
        const u32 tot_c = 32u * n;
        w8b_ptr_t cp = c_slice + (u64)m0 * c_nb1;
        for (u32 idx = lid; idx < tot_c; idx += 128u) {
            w13a_st_f32_(cp + (u64)idx * 4u, lds_b[idx]);
        }
    } else {
        const u32 col = m0 + lane;
        if (col < m) {
            w8b_ptr_t cc = c_slice + (u64)col * c_nb1;
            if (rbase + 0u < n) w13a_st_f32_(cc + (u64)(rbase + 0u) * 4u, acc0);
            if (rbase + 1u < n) w13a_st_f32_(cc + (u64)(rbase + 1u) * 4u, acc1);
            if (rbase + 2u < n) w13a_st_f32_(cc + (u64)(rbase + 2u) * 4u, acc2);
            if (rbase + 3u < n) w13a_st_f32_(cc + (u64)(rbase + 3u) * 4u, acc3);
        }
    }
"""
    out.append(emit_kernel("k_mm_f32_smalln", kn4_params, body_smalln, occ_128))

    return out
