"""gfx1151 KFD kernel family module: zip_mall."""

from __future__ import annotations

import math
import re
from pathlib import Path

from .common import *  # noqa: F401,F403

# === WAVE-12 BEYOND_BUS / 900 GB/s MALL ROOFLINE KERNELS START ===
def emit_w12_mall_peak_kernels():
    out = []
    occ_64  = "amdgpu_flat_work_group_size(64, 64), amdgpu_waves_per_eu(8, 16)"
    occ_128 = "amdgpu_flat_work_group_size(128, 128), amdgpu_waves_per_eu(8, 16)"
    occ_256 = "amdgpu_flat_work_group_size(256, 256), amdgpu_waves_per_eu(8, 16)"

    out.append(r"""
/* === WAVE-12 BEYOND_BUS / 900 GB/s MALL ROOFLINE KERNELS === */
static inline __amdgpu_buffer_rsrc_t w12_mall_buf_rsrc_(const void * p, u32 nbytes) {
    return __builtin_amdgcn_make_buffer_rsrc((void *)p, (short)0, (int)nbytes, 0x31004000);
}
static inline u32x4 w12_mall_ld_c_b128_(__amdgpu_buffer_rsrc_t r, u32 off) {
    return (u32x4)__builtin_amdgcn_raw_buffer_load_b128(r, (int)off, 0, 0);
}
static inline u32x2 w12_mall_ld_c_b64_(__amdgpu_buffer_rsrc_t r, u32 off) {
    return (u32x2)__builtin_amdgcn_raw_buffer_load_b64(r, (int)off, 0, 0);
}
static inline u32 w12_mall_ld_c_b32_(__amdgpu_buffer_rsrc_t r, u32 off) {
    return (u32)__builtin_amdgcn_raw_buffer_load_b32(r, (int)off, 0, 0);
}
static inline u16 w12_mall_ld_c_b16_(__amdgpu_buffer_rsrc_t r, u32 off) {
    return (u16)__builtin_amdgcn_raw_buffer_load_b16(r, (int)off, 0, 0);
}
static inline u8 w12_mall_ld_c_b8_(__amdgpu_buffer_rsrc_t r, u32 off) {
    return (u8)__builtin_amdgcn_raw_buffer_load_b8(r, (int)off, 0, 0);
}
static inline u32x4 w12_mall_ld_slc_b128_(__amdgpu_buffer_rsrc_t r, u32 off) {
    return (u32x4)__builtin_amdgcn_raw_buffer_load_b128(r, (int)off, 0, 4);
}
static inline u32x2 w12_mall_ld_slc_b64_(__amdgpu_buffer_rsrc_t r, u32 off) {
    return (u32x2)__builtin_amdgcn_raw_buffer_load_b64(r, (int)off, 0, 4);
}
static inline u32 w12_mall_ld_slc_b32_(__amdgpu_buffer_rsrc_t r, u32 off) {
    return (u32)__builtin_amdgcn_raw_buffer_load_b32(r, (int)off, 0, 4);
}
static inline u16 w12_mall_ld_slc_b16_(__amdgpu_buffer_rsrc_t r, u32 off) {
    return (u16)__builtin_amdgcn_raw_buffer_load_b16(r, (int)off, 0, 4);
}
static inline u8 w12_mall_ld_slc_b8_(__amdgpu_buffer_rsrc_t r, u32 off) {
    return (u8)__builtin_amdgcn_raw_buffer_load_b8(r, (int)off, 0, 4);
}
#define w12_mall_ld_rt_b128_(r, o) w12_mall_ld_slc_b128_((r), (o))
#define w12_mall_ld_rt_b64_(r, o)  w12_mall_ld_slc_b64_((r), (o))
#define w12_mall_ld_rt_b32_(r, o)  w12_mall_ld_slc_b32_((r), (o))
#define w12_mall_ld_rt_b16_(r, o)  w12_mall_ld_slc_b16_((r), (o))
#define w12_mall_ld_rt_b8_(r, o)   w12_mall_ld_slc_b8_((r), (o))

/* Zero-ds_bpermute 4-way SWAR FP4 LUT via v_perm_b32 (+12 unsigned bias: [0..24]).
 * Exact map: {0,1,2,3,4,6,8,12, 0,-1,-2,-3,-4,-6,-8,-12} + 12. */
static inline u32 w12_mall_fp4_u8x4_(u32 q4) {
    u32 sel  = q4 & 0x07070707u;
    u32 sb   = (q4 >> 3) & 0x01010101u;
    u32 pos  = __builtin_amdgcn_perm(0x18141210u, 0x0f0e0d0cu, sel);
    u32 neg  = __builtin_amdgcn_perm(0x00040608u, 0x090a0b0cu, sel);
    u32 mask = 0x80808080u - sb;
    return pos ^ ((pos ^ neg) & mask);
}

/* Zero-ds_bpermute 4-way SWAR IQ4NL LUT via v_perm_b32 (+128 unsigned bias: [1..241]).
 * Exact map: {-127,-104,-83,-65,-49,-35,-22,-10, 1,13,25,38,53,69,89,113} + 128. */
static inline u32 w12_mall_iq4nl_u8x4_(u32 q4) {
    u32 sel  = q4 & 0x07070707u;
    u32 sb   = (q4 >> 3) & 0x01010101u;
    u32 lo   = __builtin_amdgcn_perm(0x766a5d4fu, 0x3f2d1801u, sel);
    u32 hi7  = __builtin_amdgcn_perm(0x71594535u, 0x26190d01u, sel);
    u32 mask = 0x80808080u - sb;
    return (lo ^ ((lo ^ hi7) & mask)) | (sb << 7);
}

/* Branchless Q4_K / Q5_K 6-bit scale+min unpacker (0 branch divergence). */
static inline void w12_mall_unpack_q45_scales_(u32 h1, u32 h2, u32 h3, u32 chunk, u32 sc_sh,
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

/* Batched 4-way Wave32 DPP reduction: overlaps all 4 DPP chains and all 8 ds_bpermutes. */
static inline void w12_mall_warp_sum4_dpp_(float * o0, float * o1, float * o2, float * o3,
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

static inline u32 w12_mall_bfi_exp_(u32 exp_sh, u32 sm_perm) {
    u32 r, m = 0x7f800000u;
    __asm__("v_bfi_b32 %0, %1, %2, %3" : "=v"(r) : "s"(m), "v"(exp_sh), "v"(sm_perm));
    return r;
}

static inline __attribute__((always_inline)) void w12_mall_u8x4_f32_(u32 u, float * f0, float * f1, float * f2, float * f3) {
    __asm__("v_cvt_f32_ubyte0 %0, %1" : "=v"(*f0) : "v"(u));
    __asm__("v_cvt_f32_ubyte1 %0, %1" : "=v"(*f1) : "v"(u));
    __asm__("v_cvt_f32_ubyte2 %0, %1" : "=v"(*f2) : "v"(u));
    __asm__("v_cvt_f32_ubyte3 %0, %1" : "=v"(*f3) : "v"(u));
}

static inline __attribute__((always_inline)) u32 w12_mall_sload_u16_(const __attribute__((address_space(1))) u32 * p32, u32 idx) {
    u64 addr = (u64)uni_u32_((u32)(u64)p32) | ((u64)uni_u32_((u32)((u64)p32 >> 32)) << 32);
    u32 w = ((const __attribute__((address_space(4))) u32 *)addr)[uni_u32_(idx) >> 1];
    return (w >> ((idx & 1u) << 4)) & 0xffffu;
}

static inline __attribute__((always_inline)) void w12_mall_zip3_unpack8_bulk_(
    u32x2 sm, u32 ex_raw, u32 pal_lo, u32 pal_hi,
    u32 w_lo, u32 w_hi, u32 b_sh,
    u32 n_esc, u32 eb_ok, u32 eb4, u32 eb_base,
    __amdgpu_buffer_rsrc_t r_row, u32 esc_tile_off, u32 is_slc,
    f32x4 * wa, f32x4 * wb)
{
    u32 lo = (u32)__builtin_amdgcn_ds_bpermute((int)w_lo, (int)ex_raw);
    u32 hi = (u32)__builtin_amdgcn_ds_bpermute((int)w_hi, (int)ex_raw);
    u32 ex24 = __builtin_amdgcn_alignbit(hi, lo, b_sh);
    u32 lo12 = ex24 & 0x0fffu;
    u32 hi12 = (ex24 >> 12) & 0x0fffu;
    u32 u0   = lo12 | (lo12 << 10);
    u32 u1   = hi12 | (hi12 << 10);
    u32 sel0 = (u0 & 0x00070007u) | ((u0 << 5) & 0x07000700u);
    u32 sel1 = (u1 & 0x00070007u) | ((u1 << 5) & 0x07000700u);
    u32 ep0 = __builtin_amdgcn_perm(pal_hi, pal_lo, sel0);
    u32 ep1 = __builtin_amdgcn_perm(pal_hi, pal_lo, sel1);
    if (__builtin_expect(n_esc != 0u, 0)) {
        u32 is7 = ex24 & (ex24 >> 1) & (ex24 >> 2) & 0x00249249u;
        if (__builtin_expect(eb_ok != 0u, 1)) {
            u32 cur = eb_base, m;
            #define W12MB_PR_(BIT_, EP_, MSK_, SH_) do { \
                m = (u32)__builtin_amdgcn_ballot_w32((is7 & (BIT_)) != 0u); \
                if (m) { \
                    u32 idx_ = __builtin_amdgcn_mbcnt_lo(m, cur); \
                    u32 w_   = (u32)__builtin_amdgcn_ds_bpermute((int)(idx_ & 0x7cu), (int)eb4); \
                    u32 r_   = (w_ >> ((idx_ & 3u) << 3)) & 0xffu; \
                    if (is7 & (BIT_)) (EP_) = ((EP_) & (MSK_)) | (r_ << (SH_)); \
                    cur += (u32)__builtin_popcount(m); \
                } \
            } while (0)
            W12MB_PR_(0x000001u, ep0, 0xffffff00u,  0u);
            W12MB_PR_(0x000008u, ep0, 0xffff00ffu,  8u);
            W12MB_PR_(0x000040u, ep0, 0xff00ffffu, 16u);
            W12MB_PR_(0x000200u, ep0, 0x00ffffffu, 24u);
            W12MB_PR_(0x001000u, ep1, 0xffffff00u,  0u);
            W12MB_PR_(0x008000u, ep1, 0xffff00ffu,  8u);
            W12MB_PR_(0x040000u, ep1, 0xff00ffffu, 16u);
            W12MB_PR_(0x200000u, ep1, 0x00ffffffu, 24u);
            #undef W12MB_PR_
        } else {
            u32 cur = 0u, m;
            #define W12MB_PM_(BIT_, EP_, MSK_, SH_) do { \
                m = (u32)__builtin_amdgcn_ballot_w32((is7 & (BIT_)) != 0u); \
                if (m) { \
                    if (is7 & (BIT_)) { \
                        u32 off_ = esc_tile_off + __builtin_amdgcn_mbcnt_lo(m, cur); \
                        u32 r_ = is_slc ? (u32)w12_mall_ld_slc_b8_(r_row, off_) : (u32)w12_mall_ld_c_b8_(r_row, off_); \
                        (EP_) = ((EP_) & (MSK_)) | (r_ << (SH_)); \
                    } \
                    cur += (u32)__builtin_popcount(m); \
                } \
            } while (0)
            W12MB_PM_(0x000001u, ep0, 0xffffff00u,  0u);
            W12MB_PM_(0x000008u, ep0, 0xffff00ffu,  8u);
            W12MB_PM_(0x000040u, ep0, 0xff00ffffu, 16u);
            W12MB_PM_(0x000200u, ep0, 0x00ffffffu, 24u);
            W12MB_PM_(0x001000u, ep1, 0xffffff00u,  0u);
            W12MB_PM_(0x008000u, ep1, 0xffff00ffu,  8u);
            W12MB_PM_(0x040000u, ep1, 0xff00ffffu, 16u);
            W12MB_PM_(0x200000u, ep1, 0x00ffffffu, 24u);
            #undef W12MB_PM_
        }
    }
    u32 s0 = sm[0], s1 = sm[1];
    u32 f0 = w12_mall_bfi_exp_(ep0 << 23, __builtin_amdgcn_perm(0u, s0, 0x00000c0cu));
    u32 f1 = w12_mall_bfi_exp_(ep0 << 15, __builtin_amdgcn_perm(0u, s0, 0x01010c0cu));
    u32 f2 = w12_mall_bfi_exp_(ep0 <<  7, __builtin_amdgcn_perm(0u, s0, 0x02020c0cu));
    u32 f3 = w12_mall_bfi_exp_(ep0 >>  1, __builtin_amdgcn_perm(0u, s0, 0x03030c0cu));
    u32 f4 = w12_mall_bfi_exp_(ep1 << 23, __builtin_amdgcn_perm(0u, s1, 0x00000c0cu));
    u32 f5 = w12_mall_bfi_exp_(ep1 << 15, __builtin_amdgcn_perm(0u, s1, 0x01010c0cu));
    u32 f6 = w12_mall_bfi_exp_(ep1 <<  7, __builtin_amdgcn_perm(0u, s1, 0x02020c0cu));
    u32 f7 = w12_mall_bfi_exp_(ep1 >>  1, __builtin_amdgcn_perm(0u, s1, 0x03030c0cu));
    *wa = (f32x4){ u32_as_f32_(f0), u32_as_f32_(f1), u32_as_f32_(f2), u32_as_f32_(f3) };
    *wb = (f32x4){ u32_as_f32_(f4), u32_as_f32_(f5), u32_as_f32_(f6), u32_as_f32_(f7) };
}

/* Zero-ds_bpermute ZipBF16-3c 8-weight unpacker using v_perm_b32 exponent palette + v_bfi_b32. */
static inline __attribute__((always_inline)) void w12_mall_zip3_unpack8_(
    u32x2 sm, u32 ex_raw, u32 pal_lo, u32 pal_hi,
    u32 w_lo, u32 w_hi, u32 b_sh,
    u32 n_esc, u32 esc_b, const u8 * esc_tile,
    f32x4 * wa, f32x4 * wb)
{
    u32 lo = (u32)__builtin_amdgcn_ds_bpermute((int)w_lo, (int)ex_raw);
    u32 hi = (u32)__builtin_amdgcn_ds_bpermute((int)w_hi, (int)ex_raw);
    u32 ex24 = __builtin_amdgcn_alignbit(hi, lo, b_sh);
    u32 lo12 = ex24 & 0x0fffu;
    u32 hi12 = (ex24 >> 12) & 0x0fffu;
    u32 u0   = lo12 | (lo12 << 10);
    u32 u1   = hi12 | (hi12 << 10);
    u32 sel0 = (u0 & 0x00070007u) | ((u0 << 5) & 0x07000700u);
    u32 sel1 = (u1 & 0x00070007u) | ((u1 << 5) & 0x07000700u);
    u32 ep0 = __builtin_amdgcn_perm(pal_hi, pal_lo, sel0);
    u32 ep1 = __builtin_amdgcn_perm(pal_hi, pal_lo, sel1);
    if (__builtin_expect(n_esc != 0u, 0)) {
        u32 is7 = ex24 & (ex24 >> 1) & (ex24 >> 2) & 0x00249249u;
        if (__builtin_expect(n_esc <= 32u, 1)) {
            u32 cur = 0u, m;
            #define W12M_E32_(BIT_, EP_, MSK_, SH_) do { \
                m = (u32)__builtin_amdgcn_ballot_w32((is7 & (BIT_)) != 0u); \
                if (m) { \
                    u32 r_ = (u32)__builtin_amdgcn_ds_bpermute((int)((__builtin_amdgcn_mbcnt_lo(m, cur) & 31u) * 4u), (int)esc_b); \
                    if (is7 & (BIT_)) (EP_) = ((EP_) & (MSK_)) | ((r_ & 0xffu) << (SH_)); \
                    cur += (u32)__builtin_popcount(m); \
                } \
            } while (0)
            W12M_E32_(0x000001u, ep0, 0xffffff00u,  0u);
            W12M_E32_(0x000008u, ep0, 0xffff00ffu,  8u);
            W12M_E32_(0x000040u, ep0, 0xff00ffffu, 16u);
            W12M_E32_(0x000200u, ep0, 0x00ffffffu, 24u);
            W12M_E32_(0x001000u, ep1, 0xffffff00u,  0u);
            W12M_E32_(0x008000u, ep1, 0xffff00ffu,  8u);
            W12M_E32_(0x040000u, ep1, 0xff00ffffu, 16u);
            W12M_E32_(0x200000u, ep1, 0x00ffffffu, 24u);
            #undef W12M_E32_
        } else {
            u32 cur = 0u, m;
            #define W12M_EG_(BIT_, EP_, MSK_, SH_) do { \
                m = (u32)__builtin_amdgcn_ballot_w32((is7 & (BIT_)) != 0u); \
                if (m) { \
                    if (is7 & (BIT_)) { \
                        u32 r_ = (u32)esc_tile[__builtin_amdgcn_mbcnt_lo(m, cur)]; \
                        (EP_) = ((EP_) & (MSK_)) | (r_ << (SH_)); \
                    } \
                    cur += (u32)__builtin_popcount(m); \
                } \
            } while (0)
            W12M_EG_(0x000001u, ep0, 0xffffff00u,  0u);
            W12M_EG_(0x000008u, ep0, 0xffff00ffu,  8u);
            W12M_EG_(0x000040u, ep0, 0xff00ffffu, 16u);
            W12M_EG_(0x000200u, ep0, 0x00ffffffu, 24u);
            W12M_EG_(0x001000u, ep1, 0xffffff00u,  0u);
            W12M_EG_(0x008000u, ep1, 0xffff00ffu,  8u);
            W12M_EG_(0x040000u, ep1, 0xff00ffffu, 16u);
            W12M_EG_(0x200000u, ep1, 0x00ffffffu, 24u);
            #undef W12M_EG_
        }
    }
    u32 s0 = sm[0], s1 = sm[1];
    u32 f0 = w12_mall_bfi_exp_(ep0 << 23, __builtin_amdgcn_perm(0u, s0, 0x00000c0cu));
    u32 f1 = w12_mall_bfi_exp_(ep0 << 15, __builtin_amdgcn_perm(0u, s0, 0x01010c0cu));
    u32 f2 = w12_mall_bfi_exp_(ep0 <<  7, __builtin_amdgcn_perm(0u, s0, 0x02020c0cu));
    u32 f3 = w12_mall_bfi_exp_(ep0 >>  1, __builtin_amdgcn_perm(0u, s0, 0x03030c0cu));
    u32 f4 = w12_mall_bfi_exp_(ep1 << 23, __builtin_amdgcn_perm(0u, s1, 0x00000c0cu));
    u32 f5 = w12_mall_bfi_exp_(ep1 << 15, __builtin_amdgcn_perm(0u, s1, 0x01010c0cu));
    u32 f6 = w12_mall_bfi_exp_(ep1 <<  7, __builtin_amdgcn_perm(0u, s1, 0x02020c0cu));
    u32 f7 = w12_mall_bfi_exp_(ep1 >>  1, __builtin_amdgcn_perm(0u, s1, 0x03030c0cu));
    *wa = (f32x4){ u32_as_f32_(f0), u32_as_f32_(f1), u32_as_f32_(f2), u32_as_f32_(f3) };
    *wb = (f32x4){ u32_as_f32_(f4), u32_as_f32_(f5), u32_as_f32_(f6), u32_as_f32_(f7) };
}
""")

    # 2. MALL-PEAK & DRAM-PEAK MATVEC M=2..4: 4 rows x 4 tokens (16x register tile!)
    #    - 4x fewer B loads, MALL-aware _c vs _slc, vmcnt-ordered prefetch, zero-bpermute SWAR
    # =========================================================================
    mm_params = [
        "const u8 * a", "const u8 * b", "u8 * c", "const float * add_p",
        "u32 n", "u32 m", "u32 k", "u32 batch2", "u32 r2", "u32 r3",
        "u64 a_nb1", "u64 a_nb2", "u64 a_nb3",
        "u64 b_nb1", "u64 b_nb2", "u64 b_nb3",
        "u64 c_nb0", "u64 c_nb1", "u64 c_nb2", "u64 c_nb3",
        "u32 add_stride_m"
    ]

    def mm_r4_prologue(row_bytes_expr):
        return f"""    const u32 lane = LID_X() & 31u;
    const u32 wid  = uni_u32_(LID_X() >> 5);
    const u32 r0   = uni_u32_((WG_X() * 4u + wid) * 4u);
    if (r0 >= n) return;
    const u32 m_off = uni_u32_(WG_Y() * 4u);
    if (m_off >= m) return;
    const u32 m_rem = uni_u32_(m - m_off);
    const bool has1 = (r0 + 1u < n);
    const bool has2 = (r0 + 2u < n);
    const bool has3 = (r0 + 3u < n);
    const u32 bz = uni_u32_(WG_Z());
    u32 ib2 = 0u, ib3 = 0u, ia2 = 0u, ia3 = 0u;
    if (bz != 0u) {{
        ib2 = uni_u32_(bz % batch2);
        ib3 = uni_u32_(bz / batch2);
        ia2 = uni_u32_(ib2 / r2);
        ia3 = uni_u32_(ib3 / r3);
    }}
    const u32 rbytes = {row_bytes_expr};
    const u8 * a0 = a + (u64)ia2 * a_nb2 + (u64)ia3 * a_nb3 + (u64)r0 * a_nb1;
    __amdgpu_buffer_rsrc_t ra0 = w12_mall_buf_rsrc_(a0, rbytes);
    __amdgpu_buffer_rsrc_t ra1 = w12_mall_buf_rsrc_(has1 ? (a0 + a_nb1)      : a0, rbytes);
    __amdgpu_buffer_rsrc_t ra2 = w12_mall_buf_rsrc_(has2 ? (a0 + a_nb1 * 2u) : a0, rbytes);
    __amdgpu_buffer_rsrc_t ra3 = w12_mall_buf_rsrc_(has3 ? (a0 + a_nb1 * 3u) : a0, rbytes);
    const u8 * b_b = b + (u64)ib2 * b_nb2 + (u64)ib3 * b_nb3 + (u64)m_off * b_nb1;
    u8 * c_b       = c + (u64)ib2 * c_nb2 + (u64)ib3 * c_nb3 + (u64)m_off * c_nb1;
    const float * bp0 = (const float *)(b_b);
    const float * bp1 = (const float *)(b_b + (u64)(m_rem > 1u ? 1u : 0u) * b_nb1);
    const float * bp2 = (const float *)(b_b + (u64)(m_rem > 2u ? 2u : 0u) * b_nb1);
    const float * bp3 = (const float *)(b_b + (u64)(m_rem > 3u ? 3u : 0u) * b_nb1);
    float acc00 = 0.0f, acc01 = 0.0f, acc02 = 0.0f, acc03 = 0.0f;
    float acc10 = 0.0f, acc11 = 0.0f, acc12 = 0.0f, acc13 = 0.0f;
    float acc20 = 0.0f, acc21 = 0.0f, acc22 = 0.0f, acc23 = 0.0f;
    float acc30 = 0.0f, acc31 = 0.0f, acc32 = 0.0f, acc33 = 0.0f;"""

    mm_r4_epilogue = """    float s00, s01, s02, s03, s10, s11, s12, s13, s20, s21, s22, s23, s30, s31, s32, s33;
    w12_mall_warp_sum4_dpp_(&s00, &s01, &s02, &s03, acc00, acc01, acc02, acc03);
    w12_mall_warp_sum4_dpp_(&s10, &s11, &s12, &s13, acc10, acc11, acc12, acc13);
    w12_mall_warp_sum4_dpp_(&s20, &s21, &s22, &s23, acc20, acc21, acc22, acc23);
    w12_mall_warp_sum4_dpp_(&s30, &s31, &s32, &s33, acc30, acc31, acc32, acc33);
    if (lane == 0u) {
        const float * add_b = add_p ? (add_p + (u64)m_off * (u64)add_stride_m) : (const float *)0;
        #define W12_M4_ST_(RR_, COND_, V0_, V1_, V2_, V3_) do { \\
            if (COND_) { \\
                u8 * cr_ = c_b + (u64)(RR_) * c_nb0; \\
                *(float *)(cr_) = add_b ? ((V0_) + add_b[(u64)(RR_)]) : (V0_); \\
                if (1u < m_rem) *(float *)(cr_ + c_nb1)      = add_b ? ((V1_) + add_b[(u64)(RR_) + (u64)add_stride_m])      : (V1_); \\
                if (2u < m_rem) *(float *)(cr_ + c_nb1 * 2u) = add_b ? ((V2_) + add_b[(u64)(RR_) + (u64)add_stride_m * 2u]) : (V2_); \\
                if (3u < m_rem) *(float *)(cr_ + c_nb1 * 3u) = add_b ? ((V3_) + add_b[(u64)(RR_) + (u64)add_stride_m * 3u]) : (V3_); \\
            } \\
        } while (0)
        W12_M4_ST_(r0 + 0u, true, s00, s01, s02, s03);
        W12_M4_ST_(r0 + 1u, has1, s10, s11, s12, s13);
        W12_M4_ST_(r0 + 2u, has2, s20, s21, s22, s23);
        W12_M4_ST_(r0 + 3u, has3, s30, s31, s32, s33);
        #undef W12_M4_ST_
    }"""

    for csfx, _ld_unused in (("", "w12_mall_ld_rt"),):
        # --- 2D) MXFP4 M=4 ---
        mxfp4_m4_dot = """        #define W12_M4_MXFP4_ROW_(A0_, A1_, A2_, A3_, E_, Q_) do { \\
            float df_ = e8m0_half(E_); \\
            float n12_ = -12.0f * df_; \\
            float f0_, f1_, f2_, f3_, g0_, g1_, g2_, g3_; \\
            w12_mall_u8x4_f32_(w12_mall_fp4_u8x4_((Q_) & 0x0f0f0f0fu), &f0_, &f1_, &f2_, &f3_); \\
            f0_ = f0_ * df_ + n12_; f1_ = f1_ * df_ + n12_; f2_ = f2_ * df_ + n12_; f3_ = f3_ * df_ + n12_; \\
            (A0_) += f0_*bl0[0] + f1_*bl0[1] + f2_*bl0[2] + f3_*bl0[3]; \\
            (A1_) += f0_*bl1[0] + f1_*bl1[1] + f2_*bl1[2] + f3_*bl1[3]; \\
            (A2_) += f0_*bl2[0] + f1_*bl2[1] + f2_*bl2[2] + f3_*bl2[3]; \\
            (A3_) += f0_*bl3[0] + f1_*bl3[1] + f2_*bl3[2] + f3_*bl3[3]; \\
            w12_mall_u8x4_f32_(w12_mall_fp4_u8x4_(((Q_) >> 4) & 0x0f0f0f0fu), &g0_, &g1_, &g2_, &g3_); \\
            g0_ = g0_ * df_ + n12_; g1_ = g1_ * df_ + n12_; g2_ = g2_ * df_ + n12_; g3_ = g3_ * df_ + n12_; \\
            (A0_) += g0_*bh0[0] + g1_*bh0[1] + g2_*bh0[2] + g3_*bh0[3]; \\
            (A1_) += g0_*bh1[0] + g1_*bh1[1] + g2_*bh1[2] + g3_*bh1[3]; \\
            (A2_) += g0_*bh2[0] + g1_*bh2[1] + g2_*bh2[2] + g3_*bh2[3]; \\
            (A3_) += g0_*bh3[0] + g1_*bh3[1] + g2_*bh3[2] + g3_*bh3[3]; \\
        } while (0)
        W12_M4_MXFP4_ROW_(acc00, acc01, acc02, acc03, e0_c, q0_c);
        W12_M4_MXFP4_ROW_(acc10, acc11, acc12, acc13, e1_c, q1_c);
        W12_M4_MXFP4_ROW_(acc20, acc21, acc22, acc23, e2_c, q2_c);
        W12_M4_MXFP4_ROW_(acc30, acc31, acc32, acc33, e3_c, q3_c);
        #undef W12_M4_MXFP4_ROW_"""
        def _mk_mxfp4_m4_loops(ld):
            return f"""    if (uni_u32_(kfd_slc & 2u) != 0u) {{
        const u32 rt       = uni_u32_(r0 >> 2);
        const u32 rl0      = uni_u32_(r0 & 3u);
        const u32 rt_bytes = (k >> 6) * 136u;
        const u8 * a_t     = a + (u64)ia2 * a_nb2 + (u64)ia3 * a_nb3 + (u64)rt * (u64)rt_bytes;
        __amdgpu_buffer_rsrc_t ra = w12_mall_buf_rsrc_(a_t, rt_bytes);
        const u32 rl_q     = rl0 * 32u + g * 4u;
        const u32 rl_e     = 128u + rl0 * 2u;
        if (nsteps > 0u) {{
            u32 b_c = bi_l;
            u32 t_c = (b_c >> 1) * 136u, sub_c = b_c & 1u;
            u32 oq_c = t_c + rl_q + sub_c * 16u, oe_c = t_c + rl_e + sub_c;
            u8  e0_c = {ld}_b8_(ra, oe_c), e1_c = {ld}_b8_(ra, oe_c + 2u);
            u8  e2_c = {ld}_b8_(ra, oe_c + 4u), e3_c = {ld}_b8_(ra, oe_c + 6u);
            u32 q0_c = {ld}_b32_(ra, oq_c), q1_c = {ld}_b32_(ra, oq_c + 32u);
            u32 q2_c = {ld}_b32_(ra, oq_c + 64u), q3_c = {ld}_b32_(ra, oq_c + 96u);
            #pragma clang loop unroll(disable)
            for (u32 s = 1u; s < nsteps; ++s) {{
                u32 kb = b_c * 32u + g * 4u;
                f32x4 bl0 = *(const f32x4 *)(bp0 + kb), bh0 = *(const f32x4 *)(bp0 + kb + 16u);
                f32x4 bl1 = *(const f32x4 *)(bp1 + kb), bh1 = *(const f32x4 *)(bp1 + kb + 16u);
                f32x4 bl2 = *(const f32x4 *)(bp2 + kb), bh2 = *(const f32x4 *)(bp2 + kb + 16u);
                f32x4 bl3 = *(const f32x4 *)(bp3 + kb), bh3 = *(const f32x4 *)(bp3 + kb + 16u);
                __builtin_amdgcn_sched_barrier(0);
                u32 b_n = s * 8u + bi_l;
                u32 t_n = (b_n >> 1) * 136u, sub_n = b_n & 1u;
                u32 oq_n = t_n + rl_q + sub_n * 16u, oe_n = t_n + rl_e + sub_n;
                u8  e0_n = {ld}_b8_(ra, oe_n), e1_n = {ld}_b8_(ra, oe_n + 2u);
                u8  e2_n = {ld}_b8_(ra, oe_n + 4u), e3_n = {ld}_b8_(ra, oe_n + 6u);
                u32 q0_n = {ld}_b32_(ra, oq_n), q1_n = {ld}_b32_(ra, oq_n + 32u);
                u32 q2_n = {ld}_b32_(ra, oq_n + 64u), q3_n = {ld}_b32_(ra, oq_n + 96u);
                __builtin_amdgcn_sched_barrier(0);
{mxfp4_m4_dot}
                b_c = b_n; e0_c = e0_n; e1_c = e1_n; e2_c = e2_n; e3_c = e3_n;
                q0_c = q0_n; q1_c = q1_n; q2_c = q2_n; q3_c = q3_n;
            }}
            {{
                u32 kb = b_c * 32u + g * 4u;
                f32x4 bl0 = *(const f32x4 *)(bp0 + kb), bh0 = *(const f32x4 *)(bp0 + kb + 16u);
                f32x4 bl1 = *(const f32x4 *)(bp1 + kb), bh1 = *(const f32x4 *)(bp1 + kb + 16u);
                f32x4 bl2 = *(const f32x4 *)(bp2 + kb), bh2 = *(const f32x4 *)(bp2 + kb + 16u);
                f32x4 bl3 = *(const f32x4 *)(bp3 + kb), bh3 = *(const f32x4 *)(bp3 + kb + 16u);
{mxfp4_m4_dot}
            }}
        }}
        for (u32 b_c = (nsteps << 3) + bi_l; b_c < nblocks; b_c += 8u) {{
            u32 t_c = (b_c >> 1) * 136u, sub_c = b_c & 1u;
            u32 oq_c = t_c + rl_q + sub_c * 16u, oe_c = t_c + rl_e + sub_c;
            u8  e0_c = {ld}_b8_(ra, oe_c), e1_c = {ld}_b8_(ra, oe_c + 2u);
            u8  e2_c = {ld}_b8_(ra, oe_c + 4u), e3_c = {ld}_b8_(ra, oe_c + 6u);
            u32 q0_c = {ld}_b32_(ra, oq_c), q1_c = {ld}_b32_(ra, oq_c + 32u);
            u32 q2_c = {ld}_b32_(ra, oq_c + 64u), q3_c = {ld}_b32_(ra, oq_c + 96u);
            u32 kb = b_c * 32u + g * 4u;
            f32x4 bl0 = *(const f32x4 *)(bp0 + kb), bh0 = *(const f32x4 *)(bp0 + kb + 16u);
            f32x4 bl1 = *(const f32x4 *)(bp1 + kb), bh1 = *(const f32x4 *)(bp1 + kb + 16u);
            f32x4 bl2 = *(const f32x4 *)(bp2 + kb), bh2 = *(const f32x4 *)(bp2 + kb + 16u);
            f32x4 bl3 = *(const f32x4 *)(bp3 + kb), bh3 = *(const f32x4 *)(bp3 + kb + 16u);
{mxfp4_m4_dot}
        }}
    }} else {{
        if (nsteps > 0u) {{
            u32 b_c = bi_l;
            u32 o_c = b_c * 17u;
            u8  e0_c = {ld}_b8_(ra0, o_c), e1_c = {ld}_b8_(ra1, o_c);
            u8  e2_c = {ld}_b8_(ra2, o_c), e3_c = {ld}_b8_(ra3, o_c);
            u32 q0_c = {ld}_b32_(ra0, o_c + q_add), q1_c = {ld}_b32_(ra1, o_c + q_add);
            u32 q2_c = {ld}_b32_(ra2, o_c + q_add), q3_c = {ld}_b32_(ra3, o_c + q_add);
            #pragma clang loop unroll(disable)
            for (u32 s = 1u; s < nsteps; ++s) {{
                u32 kb = b_c * 32u + g * 4u;
                f32x4 bl0 = *(const f32x4 *)(bp0 + kb), bh0 = *(const f32x4 *)(bp0 + kb + 16u);
                f32x4 bl1 = *(const f32x4 *)(bp1 + kb), bh1 = *(const f32x4 *)(bp1 + kb + 16u);
                f32x4 bl2 = *(const f32x4 *)(bp2 + kb), bh2 = *(const f32x4 *)(bp2 + kb + 16u);
                f32x4 bl3 = *(const f32x4 *)(bp3 + kb), bh3 = *(const f32x4 *)(bp3 + kb + 16u);
                __builtin_amdgcn_sched_barrier(0);
                u32 b_n = s * 8u + bi_l;
                u32 o_n = b_n * 17u;
                u8  e0_n = {ld}_b8_(ra0, o_n), e1_n = {ld}_b8_(ra1, o_n);
                u8  e2_n = {ld}_b8_(ra2, o_n), e3_n = {ld}_b8_(ra3, o_n);
                u32 q0_n = {ld}_b32_(ra0, o_n + q_add), q1_n = {ld}_b32_(ra1, o_n + q_add);
                u32 q2_n = {ld}_b32_(ra2, o_n + q_add), q3_n = {ld}_b32_(ra3, o_n + q_add);
                __builtin_amdgcn_sched_barrier(0);
{mxfp4_m4_dot}
                b_c = b_n; e0_c = e0_n; e1_c = e1_n; e2_c = e2_n; e3_c = e3_n;
                q0_c = q0_n; q1_c = q1_n; q2_c = q2_n; q3_c = q3_n;
            }}
            {{
                u32 kb = b_c * 32u + g * 4u;
                f32x4 bl0 = *(const f32x4 *)(bp0 + kb), bh0 = *(const f32x4 *)(bp0 + kb + 16u);
                f32x4 bl1 = *(const f32x4 *)(bp1 + kb), bh1 = *(const f32x4 *)(bp1 + kb + 16u);
                f32x4 bl2 = *(const f32x4 *)(bp2 + kb), bh2 = *(const f32x4 *)(bp2 + kb + 16u);
                f32x4 bl3 = *(const f32x4 *)(bp3 + kb), bh3 = *(const f32x4 *)(bp3 + kb + 16u);
{mxfp4_m4_dot}
            }}
        }}
        for (u32 b_c = (nsteps << 3) + bi_l; b_c < nblocks; b_c += 8u) {{
            u32 o_c = b_c * 17u;
            u8  e0_c = {ld}_b8_(ra0, o_c), e1_c = {ld}_b8_(ra1, o_c);
            u8  e2_c = {ld}_b8_(ra2, o_c), e3_c = {ld}_b8_(ra3, o_c);
            u32 q0_c = {ld}_b32_(ra0, o_c + q_add), q1_c = {ld}_b32_(ra1, o_c + q_add);
            u32 q2_c = {ld}_b32_(ra2, o_c + q_add), q3_c = {ld}_b32_(ra3, o_c + q_add);
            u32 kb = b_c * 32u + g * 4u;
            f32x4 bl0 = *(const f32x4 *)(bp0 + kb), bh0 = *(const f32x4 *)(bp0 + kb + 16u);
            f32x4 bl1 = *(const f32x4 *)(bp1 + kb), bh1 = *(const f32x4 *)(bp1 + kb + 16u);
            f32x4 bl2 = *(const f32x4 *)(bp2 + kb), bh2 = *(const f32x4 *)(bp2 + kb + 16u);
            f32x4 bl3 = *(const f32x4 *)(bp3 + kb), bh3 = *(const f32x4 *)(bp3 + kb + 16u);
{mxfp4_m4_dot}
        }}
    }}"""
        body_m4_mxfp4 = f"""{mm_r4_prologue("(k >> 5) * 17u")}
    const u32 nblocks = k >> 5;
    const u32 nsteps  = nblocks >> 3;
    const u32 bi_l    = lane >> 2;
    const u32 g       = lane & 3u;
    const u32 q_add   = 1u + g * 4u;
    if (__builtin_expect(uni_u32_(kfd_slc & 1u) != 0u, 1)) {{
{_mk_mxfp4_m4_loops("w12_mall_ld_slc")}
    }} else {{
{_mk_mxfp4_m4_loops("w12_mall_ld_c")}
    }}
{mm_r4_epilogue}"""
        out.append(emit_kernel("k_mall_mm_r4_mxfp4_m4", mm_params + ["u32 kfd_slc"], body_m4_mxfp4, occ_128))


        # --- 2G) ZipBF16-3c M=4 (2 rows x 4 tokens, zero-bpermute v_perm_b32 palette, vmcnt-ordered!) ---
        z3c_mm_params = [
            "const u8 * zbuf", "const u8 * b", "u8 * c", "const float * add_p",
            "u32 n", "u32 m", "u32 k",
            "u64 row_off_byte", "u32 rel_pad",
            "u64 b_nb1", "u64 c_nb0", "u64 c_nb1", "u32 add_stride_m"
        ]
        def _mk_z3c_m4_body(ld, is_slc_u):
            return f"""    if (__builtin_expect(m_u <= 4u, 1)) {{
        const u32 m_off = uni_u32_(WG_Y() * 4u);
        if (m_off >= m_u) return;
        const u32 m_rem = uni_u32_(m_u - m_off);
        const u8 * b_b = b + (u64)m_off * b_nb1;
        const float * bp0 = (const float *)(b_b);
        const float * bp1 = (const float *)(b_b + (u64)(m_rem > 1u ? 1u : 0u) * b_nb1);
        const float * bp2 = (const float *)(b_b + (u64)(m_rem > 2u ? 2u : 0u) * b_nb1);
        const float * bp3 = (const float *)(b_b + (u64)(m_rem > 3u ? 3u : 0u) * b_nb1);
        float acc00 = 0.0f, acc01 = 0.0f, acc02 = 0.0f, acc03 = 0.0f;
        float acc10 = 0.0f, acc11 = 0.0f, acc12 = 0.0f, acc13 = 0.0f;
        if (nsteps > 0u) {{
            const __attribute__((address_space(1))) u32 * rel_p0 = (const __attribute__((address_space(1))) u32 *)(rp0 + rel_base);
            const __attribute__((address_space(1))) u32 * rel_p1 = (const __attribute__((address_space(1))) u32 *)(rp1 + rel_base);
            const u32 e0_end = w12_mall_sload_u16_(rel_p0, nsteps);
            const u32 e1_end = w12_mall_sload_u16_(rel_p1, nsteps);
            u32x2 sm0_c = {ld}_b64_(rr0, sm_off), sm1_c = {ld}_b64_(rr1, sm_off);
            u32   ex0_c = {ld}_b32_(rr0, ex_off), ex1_c = {ld}_b32_(rr1, ex_off);
            if (__builtin_expect((e0_end | e1_end) == 0u, 1)) {{
                #pragma clang loop unroll(disable)
                for (u32 s_c = 0u; s_c + 1u < nsteps; ++s_c) {{
                    u32 kb = (s_c * 32u + lane) * 8u;
                    f32x4 ba0 = *(const f32x4 *)(bp0 + kb), bb0 = *(const f32x4 *)(bp0 + kb + 4u);
                    f32x4 ba1 = *(const f32x4 *)(bp1 + kb), bb1 = *(const f32x4 *)(bp1 + kb + 4u);
                    f32x4 ba2 = *(const f32x4 *)(bp2 + kb), bb2 = *(const f32x4 *)(bp2 + kb + 4u);
                    f32x4 ba3 = *(const f32x4 *)(bp3 + kb), bb3 = *(const f32x4 *)(bp3 + kb + 4u);
                    __builtin_amdgcn_sched_barrier(0);
                    u32 tn = (s_c + 1u) * 352u;
                    u32x2 sm0_n = {ld}_b64_(rr0, tn + sm_off), sm1_n = {ld}_b64_(rr1, tn + sm_off);
                    u32   ex0_n = {ld}_b32_(rr0, tn + ex_off), ex1_n = {ld}_b32_(rr1, tn + ex_off);
                    __builtin_amdgcn_sched_barrier(0);
                    f32x4 wa0, wb0, wa1, wb1;
                    w12_mall_zip3_unpack8_bulk_(sm0_c, ex0_c, pal_lo, pal_hi, w_lo, w_hi, b_sh, 0u, 1u, 0u, 0u, rr0, esc_base, {is_slc_u}, &wa0, &wb0);
                    w12_mall_zip3_unpack8_bulk_(sm1_c, ex1_c, pal_lo, pal_hi, w_lo, w_hi, b_sh, 0u, 1u, 0u, 0u, rr1, esc_base, {is_slc_u}, &wa1, &wb1);
                    acc00 += wa0[0]*ba0[0] + wa0[1]*ba0[1] + wa0[2]*ba0[2] + wa0[3]*ba0[3] + wb0[0]*bb0[0] + wb0[1]*bb0[1] + wb0[2]*bb0[2] + wb0[3]*bb0[3];
                    acc01 += wa0[0]*ba1[0] + wa0[1]*ba1[1] + wa0[2]*ba1[2] + wa0[3]*ba1[3] + wb0[0]*bb1[0] + wb0[1]*bb1[1] + wb0[2]*bb1[2] + wb0[3]*bb1[3];
                    acc02 += wa0[0]*ba2[0] + wa0[1]*ba2[1] + wa0[2]*ba2[2] + wa0[3]*ba2[3] + wb0[0]*bb2[0] + wb0[1]*bb2[1] + wb0[2]*bb2[2] + wb0[3]*bb2[3];
                    acc03 += wa0[0]*ba3[0] + wa0[1]*ba3[1] + wa0[2]*ba3[2] + wa0[3]*ba3[3] + wb0[0]*bb3[0] + wb0[1]*bb3[1] + wb0[2]*bb3[2] + wb0[3]*bb3[3];
                    acc10 += wa1[0]*ba0[0] + wa1[1]*ba0[1] + wa1[2]*ba0[2] + wa1[3]*ba0[3] + wb1[0]*bb0[0] + wb1[1]*bb0[1] + wb1[2]*bb0[2] + wb1[3]*bb0[3];
                    acc11 += wa1[0]*ba1[0] + wa1[1]*ba1[1] + wa1[2]*ba1[2] + wa1[3]*ba1[3] + wb1[0]*bb1[0] + wb1[1]*bb1[1] + wb1[2]*bb1[2] + wb1[3]*bb1[3];
                    acc12 += wa1[0]*ba2[0] + wa1[1]*ba2[1] + wa1[2]*ba2[2] + wa1[3]*ba2[3] + wb1[0]*bb2[0] + wb1[1]*bb2[1] + wb1[2]*bb2[2] + wb1[3]*bb2[3];
                    acc13 += wa1[0]*ba3[0] + wa1[1]*ba3[1] + wa1[2]*ba3[2] + wa1[3]*ba3[3] + wb1[0]*bb3[0] + wb1[1]*bb3[1] + wb1[2]*bb3[2] + wb1[3]*bb3[3];
                    sm0_c = sm0_n; sm1_c = sm1_n; ex0_c = ex0_n; ex1_c = ex1_n;
                }}
                {{
                    u32 kb = ((nsteps - 1u) * 32u + lane) * 8u;
                    f32x4 ba0 = *(const f32x4 *)(bp0 + kb), bb0 = *(const f32x4 *)(bp0 + kb + 4u);
                    f32x4 ba1 = *(const f32x4 *)(bp1 + kb), bb1 = *(const f32x4 *)(bp1 + kb + 4u);
                    f32x4 ba2 = *(const f32x4 *)(bp2 + kb), bb2 = *(const f32x4 *)(bp2 + kb + 4u);
                    f32x4 ba3 = *(const f32x4 *)(bp3 + kb), bb3 = *(const f32x4 *)(bp3 + kb + 4u);
                    f32x4 wa0, wb0, wa1, wb1;
                    w12_mall_zip3_unpack8_bulk_(sm0_c, ex0_c, pal_lo, pal_hi, w_lo, w_hi, b_sh, 0u, 1u, 0u, 0u, rr0, esc_base, {is_slc_u}, &wa0, &wb0);
                    w12_mall_zip3_unpack8_bulk_(sm1_c, ex1_c, pal_lo, pal_hi, w_lo, w_hi, b_sh, 0u, 1u, 0u, 0u, rr1, esc_base, {is_slc_u}, &wa1, &wb1);
                    acc00 += wa0[0]*ba0[0] + wa0[1]*ba0[1] + wa0[2]*ba0[2] + wa0[3]*ba0[3] + wb0[0]*bb0[0] + wb0[1]*bb0[1] + wb0[2]*bb0[2] + wb0[3]*bb0[3];
                    acc01 += wa0[0]*ba1[0] + wa0[1]*ba1[1] + wa0[2]*ba1[2] + wa0[3]*ba1[3] + wb0[0]*bb1[0] + wb0[1]*bb1[1] + wb0[2]*bb1[2] + wb0[3]*bb1[3];
                    acc02 += wa0[0]*ba2[0] + wa0[1]*ba2[1] + wa0[2]*ba2[2] + wa0[3]*ba2[3] + wb0[0]*bb2[0] + wb0[1]*bb2[1] + wb0[2]*bb2[2] + wb0[3]*bb2[3];
                    acc03 += wa0[0]*ba3[0] + wa0[1]*ba3[1] + wa0[2]*ba3[2] + wa0[3]*ba3[3] + wb0[0]*bb3[0] + wb0[1]*bb3[1] + wb0[2]*bb3[2] + wb0[3]*bb3[3];
                    acc10 += wa1[0]*ba0[0] + wa1[1]*ba0[1] + wa1[2]*ba0[2] + wa1[3]*ba0[3] + wb1[0]*bb0[0] + wb1[1]*bb0[1] + wb1[2]*bb0[2] + wb1[3]*bb0[3];
                    acc11 += wa1[0]*ba1[0] + wa1[1]*ba1[1] + wa1[2]*ba1[2] + wa1[3]*ba1[3] + wb1[0]*bb1[0] + wb1[1]*bb1[1] + wb1[2]*bb1[2] + wb1[3]*bb1[3];
                    acc12 += wa1[0]*ba2[0] + wa1[1]*ba2[1] + wa1[2]*ba2[2] + wa1[3]*ba2[3] + wb1[0]*bb2[0] + wb1[1]*bb2[1] + wb1[2]*bb2[2] + wb1[3]*bb2[3];
                    acc13 += wa1[0]*ba3[0] + wa1[1]*ba3[1] + wa1[2]*ba3[2] + wa1[3]*ba3[3] + wb1[0]*bb3[0] + wb1[1]*bb3[1] + wb1[2]*bb3[2] + wb1[3]*bb3[3];
                }}
            }} else {{
                const u32 eb0_ok = (e0_end <= 128u) ? 1u : 0u;
                const u32 eb1_ok = (e1_end <= 128u) ? 1u : 0u;
                u32 eb4_0 = 0u, eb4_1 = 0u;
                if (e0_end != 0u && eb0_ok != 0u) {{
                    const u32 nw0 = (e0_end + 3u) >> 2;
                    eb4_0 = {ld}_b32_(rr0, esc_base + ((lane < nw0) ? lane : 0u) * 4u);
                }}
                if (e1_end != 0u && eb1_ok != 0u) {{
                    const u32 nw1 = (e1_end + 3u) >> 2;
                    eb4_1 = {ld}_b32_(rr1, esc_base + ((lane < nw1) ? lane : 0u) * 4u);
                }}
                u32 e00_t = 0u, e01_t = 0u;
                #pragma clang loop unroll(disable)
                for (u32 s_c = 0u; s_c + 1u < nsteps; ++s_c) {{
                    u32 kb = (s_c * 32u + lane) * 8u;
                    f32x4 ba0 = *(const f32x4 *)(bp0 + kb), bb0 = *(const f32x4 *)(bp0 + kb + 4u);
                    f32x4 ba1 = *(const f32x4 *)(bp1 + kb), bb1 = *(const f32x4 *)(bp1 + kb + 4u);
                    f32x4 ba2 = *(const f32x4 *)(bp2 + kb), bb2 = *(const f32x4 *)(bp2 + kb + 4u);
                    f32x4 ba3 = *(const f32x4 *)(bp3 + kb), bb3 = *(const f32x4 *)(bp3 + kb + 4u);
                    const u32 e10_t = w12_mall_sload_u16_(rel_p0, s_c + 1u);
                    const u32 e11_t = w12_mall_sload_u16_(rel_p1, s_c + 1u);
                    __builtin_amdgcn_sched_barrier(0);
                    u32 tn = (s_c + 1u) * 352u;
                    u32x2 sm0_n = {ld}_b64_(rr0, tn + sm_off), sm1_n = {ld}_b64_(rr1, tn + sm_off);
                    u32   ex0_n = {ld}_b32_(rr0, tn + ex_off), ex1_n = {ld}_b32_(rr1, tn + ex_off);
                    __builtin_amdgcn_sched_barrier(0);
                    f32x4 wa0, wb0, wa1, wb1;
                    w12_mall_zip3_unpack8_bulk_(sm0_c, ex0_c, pal_lo, pal_hi, w_lo, w_hi, b_sh, e10_t - e00_t, eb0_ok, eb4_0, e00_t, rr0, esc_base + e00_t, {is_slc_u}, &wa0, &wb0);
                    w12_mall_zip3_unpack8_bulk_(sm1_c, ex1_c, pal_lo, pal_hi, w_lo, w_hi, b_sh, e11_t - e01_t, eb1_ok, eb4_1, e01_t, rr1, esc_base + e01_t, {is_slc_u}, &wa1, &wb1);
                    acc00 += wa0[0]*ba0[0] + wa0[1]*ba0[1] + wa0[2]*ba0[2] + wa0[3]*ba0[3] + wb0[0]*bb0[0] + wb0[1]*bb0[1] + wb0[2]*bb0[2] + wb0[3]*bb0[3];
                    acc01 += wa0[0]*ba1[0] + wa0[1]*ba1[1] + wa0[2]*ba1[2] + wa0[3]*ba1[3] + wb0[0]*bb1[0] + wb0[1]*bb1[1] + wb0[2]*bb1[2] + wb0[3]*bb1[3];
                    acc02 += wa0[0]*ba2[0] + wa0[1]*ba2[1] + wa0[2]*ba2[2] + wa0[3]*ba2[3] + wb0[0]*bb2[0] + wb0[1]*bb2[1] + wb0[2]*bb2[2] + wb0[3]*bb2[3];
                    acc03 += wa0[0]*ba3[0] + wa0[1]*ba3[1] + wa0[2]*ba3[2] + wa0[3]*ba3[3] + wb0[0]*bb3[0] + wb0[1]*bb3[1] + wb0[2]*bb3[2] + wb0[3]*bb3[3];
                    acc10 += wa1[0]*ba0[0] + wa1[1]*ba0[1] + wa1[2]*ba0[2] + wa1[3]*ba0[3] + wb1[0]*bb0[0] + wb1[1]*bb0[1] + wb1[2]*bb0[2] + wb1[3]*bb0[3];
                    acc11 += wa1[0]*ba1[0] + wa1[1]*ba1[1] + wa1[2]*ba1[2] + wa1[3]*ba1[3] + wb1[0]*bb1[0] + wb1[1]*bb1[1] + wb1[2]*bb1[2] + wb1[3]*bb1[3];
                    acc12 += wa1[0]*ba2[0] + wa1[1]*ba2[1] + wa1[2]*ba2[2] + wa1[3]*ba2[3] + wb1[0]*bb2[0] + wb1[1]*bb2[1] + wb1[2]*bb2[2] + wb1[3]*bb2[3];
                    acc13 += wa1[0]*ba3[0] + wa1[1]*ba3[1] + wa1[2]*ba3[2] + wa1[3]*ba3[3] + wb1[0]*bb3[0] + wb1[1]*bb3[1] + wb1[2]*bb3[2] + wb1[3]*bb3[3];
                    sm0_c = sm0_n; sm1_c = sm1_n; ex0_c = ex0_n; ex1_c = ex1_n; e00_t = e10_t; e01_t = e11_t;
                }}
                {{
                    u32 kb = ((nsteps - 1u) * 32u + lane) * 8u;
                    f32x4 ba0 = *(const f32x4 *)(bp0 + kb), bb0 = *(const f32x4 *)(bp0 + kb + 4u);
                    f32x4 ba1 = *(const f32x4 *)(bp1 + kb), bb1 = *(const f32x4 *)(bp1 + kb + 4u);
                    f32x4 ba2 = *(const f32x4 *)(bp2 + kb), bb2 = *(const f32x4 *)(bp2 + kb + 4u);
                    f32x4 ba3 = *(const f32x4 *)(bp3 + kb), bb3 = *(const f32x4 *)(bp3 + kb + 4u);
                    f32x4 wa0, wb0, wa1, wb1;
                    w12_mall_zip3_unpack8_bulk_(sm0_c, ex0_c, pal_lo, pal_hi, w_lo, w_hi, b_sh, e0_end - e00_t, eb0_ok, eb4_0, e00_t, rr0, esc_base + e00_t, {is_slc_u}, &wa0, &wb0);
                    w12_mall_zip3_unpack8_bulk_(sm1_c, ex1_c, pal_lo, pal_hi, w_lo, w_hi, b_sh, e1_end - e01_t, eb1_ok, eb4_1, e01_t, rr1, esc_base + e01_t, {is_slc_u}, &wa1, &wb1);
                    acc00 += wa0[0]*ba0[0] + wa0[1]*ba0[1] + wa0[2]*ba0[2] + wa0[3]*ba0[3] + wb0[0]*bb0[0] + wb0[1]*bb0[1] + wb0[2]*bb0[2] + wb0[3]*bb0[3];
                    acc01 += wa0[0]*ba1[0] + wa0[1]*ba1[1] + wa0[2]*ba1[2] + wa0[3]*ba1[3] + wb0[0]*bb1[0] + wb0[1]*bb1[1] + wb0[2]*bb1[2] + wb0[3]*bb1[3];
                    acc02 += wa0[0]*ba2[0] + wa0[1]*ba2[1] + wa0[2]*ba2[2] + wa0[3]*ba2[3] + wb0[0]*bb2[0] + wb0[1]*bb2[1] + wb0[2]*bb2[2] + wb0[3]*bb2[3];
                    acc03 += wa0[0]*ba3[0] + wa0[1]*ba3[1] + wa0[2]*ba3[2] + wa0[3]*ba3[3] + wb0[0]*bb3[0] + wb0[1]*bb3[1] + wb0[2]*bb3[2] + wb0[3]*bb3[3];
                    acc10 += wa1[0]*ba0[0] + wa1[1]*ba0[1] + wa1[2]*ba0[2] + wa1[3]*ba0[3] + wb1[0]*bb0[0] + wb1[1]*bb0[1] + wb1[2]*bb0[2] + wb1[3]*bb0[3];
                    acc11 += wa1[0]*ba1[0] + wa1[1]*ba1[1] + wa1[2]*ba1[2] + wa1[3]*ba1[3] + wb1[0]*bb1[0] + wb1[1]*bb1[1] + wb1[2]*bb1[2] + wb1[3]*bb1[3];
                    acc12 += wa1[0]*ba2[0] + wa1[1]*ba2[1] + wa1[2]*ba2[2] + wa1[3]*ba2[3] + wb1[0]*bb2[0] + wb1[1]*bb2[1] + wb1[2]*bb2[2] + wb1[3]*bb2[3];
                    acc13 += wa1[0]*ba3[0] + wa1[1]*ba3[1] + wa1[2]*ba3[2] + wa1[3]*ba3[3] + wb1[0]*bb3[0] + wb1[1]*bb3[1] + wb1[2]*bb3[2] + wb1[3]*bb3[3];
                }}
            }}
        }}
        float s00, s01, s02, s03, s10, s11, s12, s13;
        w12_mall_warp_sum4_dpp_(&s00, &s01, &s02, &s03, acc00, acc01, acc02, acc03);
        w12_mall_warp_sum4_dpp_(&s10, &s11, &s12, &s13, acc10, acc11, acc12, acc13);
        if (lane == 0u) {{
            u8 * c_b = c + (u64)m_off * c_nb1;
            const float * add_b = add_p ? (add_p + (u64)m_off * (u64)add_stride_m) : (const float *)0;
            u8 * cr0 = c_b + (u64)r0 * c_nb0;
            *(float *)(cr0) = add_b ? (s00 + add_b[r0]) : s00;
            if (1u < m_rem) *(float *)(cr0 + c_nb1)      = add_b ? (s01 + add_b[(u64)r0 + (u64)add_stride_m])      : s01;
            if (2u < m_rem) *(float *)(cr0 + c_nb1 * 2u) = add_b ? (s02 + add_b[(u64)r0 + (u64)add_stride_m * 2u]) : s02;
            if (3u < m_rem) *(float *)(cr0 + c_nb1 * 3u) = add_b ? (s03 + add_b[(u64)r0 + (u64)add_stride_m * 3u]) : s03;
            if (has1) {{
                u8 * cr1 = c_b + (u64)r1 * c_nb0;
                *(float *)(cr1) = add_b ? (s10 + add_b[r1]) : s10;
                if (1u < m_rem) *(float *)(cr1 + c_nb1)      = add_b ? (s11 + add_b[(u64)r1 + (u64)add_stride_m])      : s11;
                if (2u < m_rem) *(float *)(cr1 + c_nb1 * 2u) = add_b ? (s12 + add_b[(u64)r1 + (u64)add_stride_m * 2u]) : s12;
                if (3u < m_rem) *(float *)(cr1 + c_nb1 * 3u) = add_b ? (s13 + add_b[(u64)r1 + (u64)add_stride_m * 3u]) : s13;
            }}
        }}
    }} else {{
        const u32 m_off = uni_u32_(WG_Y() * 8u);
        if (m_off >= m_u) return;
        const u32 m_rem = uni_u32_(m_u - m_off);
        const u8 * b_b = b + (u64)m_off * b_nb1;
        const float * bp0 = (const float *)(b_b);
        const float * bp1 = (const float *)(b_b + (u64)(m_rem > 1u ? 1u : 0u) * b_nb1);
        const float * bp2 = (const float *)(b_b + (u64)(m_rem > 2u ? 2u : 0u) * b_nb1);
        const float * bp3 = (const float *)(b_b + (u64)(m_rem > 3u ? 3u : 0u) * b_nb1);
        const float * bp4 = (const float *)(b_b + (u64)(m_rem > 4u ? 4u : 0u) * b_nb1);
        const float * bp5 = (const float *)(b_b + (u64)(m_rem > 5u ? 5u : 0u) * b_nb1);
        const float * bp6 = (const float *)(b_b + (u64)(m_rem > 6u ? 6u : 0u) * b_nb1);
        const float * bp7 = (const float *)(b_b + (u64)(m_rem > 7u ? 7u : 0u) * b_nb1);
        float acc00 = 0.0f, acc01 = 0.0f, acc02 = 0.0f, acc03 = 0.0f;
        float acc04 = 0.0f, acc05 = 0.0f, acc06 = 0.0f, acc07 = 0.0f;
        float acc10 = 0.0f, acc11 = 0.0f, acc12 = 0.0f, acc13 = 0.0f;
        float acc14 = 0.0f, acc15 = 0.0f, acc16 = 0.0f, acc17 = 0.0f;
        #define Z3C_DOT8_TOK_(BP_, A0_, A1_) do {{ \\
            f32x4 ba_ = *(const f32x4 *)((BP_) + kb), bb_ = *(const f32x4 *)((BP_) + kb + 4u); \\
            (A0_) += wa0[0]*ba_[0] + wa0[1]*ba_[1] + wa0[2]*ba_[2] + wa0[3]*ba_[3] + wb0[0]*bb_[0] + wb0[1]*bb_[1] + wb0[2]*bb_[2] + wb0[3]*bb_[3]; \\
            (A1_) += wa1[0]*ba_[0] + wa1[1]*ba_[1] + wa1[2]*ba_[2] + wa1[3]*ba_[3] + wb1[0]*bb_[0] + wb1[1]*bb_[1] + wb1[2]*bb_[2] + wb1[3]*bb_[3]; \\
            __builtin_amdgcn_sched_barrier(0); \\
        }} while (0)
        if (nsteps > 0u) {{
            const __attribute__((address_space(1))) u32 * rel_p0 = (const __attribute__((address_space(1))) u32 *)(rp0 + rel_base);
            const __attribute__((address_space(1))) u32 * rel_p1 = (const __attribute__((address_space(1))) u32 *)(rp1 + rel_base);
            const u32 e0_end = w12_mall_sload_u16_(rel_p0, nsteps);
            const u32 e1_end = w12_mall_sload_u16_(rel_p1, nsteps);
            const u32 eb0_ok = (e0_end <= 128u) ? 1u : 0u;
            const u32 eb1_ok = (e1_end <= 128u) ? 1u : 0u;
            u32 eb4_0 = 0u, eb4_1 = 0u;
            if (e0_end != 0u && eb0_ok != 0u) {{
                const u32 nw0 = (e0_end + 3u) >> 2;
                eb4_0 = {ld}_b32_(rr0, esc_base + ((lane < nw0) ? lane : 0u) * 4u);
            }}
            if (e1_end != 0u && eb1_ok != 0u) {{
                const u32 nw1 = (e1_end + 3u) >> 2;
                eb4_1 = {ld}_b32_(rr1, esc_base + ((lane < nw1) ? lane : 0u) * 4u);
            }}
            const bool no_esc = ((e0_end | e1_end) == 0u);
            u32 e00_t = 0u, e01_t = 0u;
            #pragma clang loop unroll(disable)
            for (u32 s_c = 0u; s_c < nsteps; ++s_c) {{
                const u32 tc = s_c * 352u;
                const u32x2 sm0_c = {ld}_b64_(rr0, tc + sm_off), sm1_c = {ld}_b64_(rr1, tc + sm_off);
                const u32   ex0_c = {ld}_b32_(rr0, tc + ex_off), ex1_c = {ld}_b32_(rr1, tc + ex_off);
                const u32 e10_t = no_esc ? 0u : w12_mall_sload_u16_(rel_p0, s_c + 1u);
                const u32 e11_t = no_esc ? 0u : w12_mall_sload_u16_(rel_p1, s_c + 1u);
                __builtin_amdgcn_sched_barrier(0);
                f32x4 wa0, wb0, wa1, wb1;
                w12_mall_zip3_unpack8_bulk_(sm0_c, ex0_c, pal_lo, pal_hi, w_lo, w_hi, b_sh, e10_t - e00_t, eb0_ok, eb4_0, e00_t, rr0, esc_base + e00_t, {is_slc_u}, &wa0, &wb0);
                w12_mall_zip3_unpack8_bulk_(sm1_c, ex1_c, pal_lo, pal_hi, w_lo, w_hi, b_sh, e11_t - e01_t, eb1_ok, eb4_1, e01_t, rr1, esc_base + e01_t, {is_slc_u}, &wa1, &wb1);
                const u32 kb = (s_c * 32u + lane) * 8u;
                Z3C_DOT8_TOK_(bp0, acc00, acc10); Z3C_DOT8_TOK_(bp1, acc01, acc11);
                Z3C_DOT8_TOK_(bp2, acc02, acc12); Z3C_DOT8_TOK_(bp3, acc03, acc13);
                Z3C_DOT8_TOK_(bp4, acc04, acc14); Z3C_DOT8_TOK_(bp5, acc05, acc15);
                Z3C_DOT8_TOK_(bp6, acc06, acc16); Z3C_DOT8_TOK_(bp7, acc07, acc17);
                e00_t = e10_t; e01_t = e11_t;
            }}
        }}
        #undef Z3C_DOT8_TOK_
        float s00, s01, s02, s03, s04, s05, s06, s07;
        float s10, s11, s12, s13, s14, s15, s16, s17;
        w12_mall_warp_sum4_dpp_(&s00, &s01, &s02, &s03, acc00, acc01, acc02, acc03);
        w12_mall_warp_sum4_dpp_(&s04, &s05, &s06, &s07, acc04, acc05, acc06, acc07);
        w12_mall_warp_sum4_dpp_(&s10, &s11, &s12, &s13, acc10, acc11, acc12, acc13);
        w12_mall_warp_sum4_dpp_(&s14, &s15, &s16, &s17, acc14, acc15, acc16, acc17);
        if (lane == 0u) {{
            u8 * c_b = c + (u64)m_off * c_nb1;
            const float * add_b = add_p ? (add_p + (u64)m_off * (u64)add_stride_m) : (const float *)0;
            #define Z3C_ST8_(RR_, V0_, V1_, V2_, V3_, V4_, V5_, V6_, V7_) do {{ \\
                u8 * cr_ = c_b + (u64)(RR_) * c_nb0; \\
                *(float *)(cr_) = add_b ? ((V0_) + add_b[(u64)(RR_)]) : (V0_); \\
                if (1u < m_rem) *(float *)(cr_ + c_nb1 * 1u) = add_b ? ((V1_) + add_b[(u64)(RR_) + (u64)add_stride_m * 1u]) : (V1_); \\
                if (2u < m_rem) *(float *)(cr_ + c_nb1 * 2u) = add_b ? ((V2_) + add_b[(u64)(RR_) + (u64)add_stride_m * 2u]) : (V2_); \\
                if (3u < m_rem) *(float *)(cr_ + c_nb1 * 3u) = add_b ? ((V3_) + add_b[(u64)(RR_) + (u64)add_stride_m * 3u]) : (V3_); \\
                if (4u < m_rem) *(float *)(cr_ + c_nb1 * 4u) = add_b ? ((V4_) + add_b[(u64)(RR_) + (u64)add_stride_m * 4u]) : (V4_); \\
                if (5u < m_rem) *(float *)(cr_ + c_nb1 * 5u) = add_b ? ((V5_) + add_b[(u64)(RR_) + (u64)add_stride_m * 5u]) : (V5_); \\
                if (6u < m_rem) *(float *)(cr_ + c_nb1 * 6u) = add_b ? ((V6_) + add_b[(u64)(RR_) + (u64)add_stride_m * 6u]) : (V6_); \\
                if (7u < m_rem) *(float *)(cr_ + c_nb1 * 7u) = add_b ? ((V7_) + add_b[(u64)(RR_) + (u64)add_stride_m * 7u]) : (V7_); \\
            }} while (0)
            Z3C_ST8_(r0, s00, s01, s02, s03, s04, s05, s06, s07);
            if (has1) Z3C_ST8_(r1, s10, s11, s12, s13, s14, s15, s16, s17);
            #undef Z3C_ST8_
        }}
    }}"""
        body_m4_z3c = f"""    const u32 lane = LID_X() & 31u;
    const u32 wid  = uni_u32_(LID_X() >> 5);
    const u32 r0   = uni_u32_((WG_X() * 4u + wid) * 2u);
    if (r0 >= n) return;
    const u32 m_u  = uni_u32_(m);
    const bool has1 = (r0 + 1u < n);
    const u32 r1 = has1 ? (r0 + 1u) : r0;
    const u32 * pal_p = (const u32 *)zbuf;
    const u32 pal_lo = uni_u32_(((pal_p[0] >> 23) & 0xffu)
                              | (((pal_p[1] >> 23) & 0xffu) << 8)
                              | (((pal_p[2] >> 23) & 0xffu) << 16)
                              | (((pal_p[3] >> 23) & 0xffu) << 24));
    const u32 pal_hi = uni_u32_(((pal_p[4] >> 23) & 0xffu)
                              | (((pal_p[5] >> 23) & 0xffu) << 8)
                              | (((pal_p[6] >> 23) & 0xffu) << 16)
                              | (((pal_p[7] >> 23) & 0xffu) << 24));
    const u32 w_lo   = ((lane * 3u) >> 2) * 4u;
    const u32 w_hi   = (w_lo < 92u) ? (w_lo + 4u) : 92u;
    const u32 b_sh   = ((lane * 3u) & 3u) * 8u;
    const u32 nsteps = k >> 8;
    const u32 sm_off = lane * 8u;
    const u32 ex_off = (lane < 24u) ? (256u + lane * 4u) : 256u;
    const u32 * roff_p = (const u32 *)(zbuf + row_off_byte);
    const u32 roff0 = uni_u32_(roff_p[r0]);
    const u32 roff1 = uni_u32_(roff_p[r1]);
    const u8 * rp0 = zbuf + ((u64)roff0 << 5);
    const u8 * rp1 = zbuf + ((u64)roff1 << 5);
    __amdgpu_buffer_rsrc_t rr0 = w12_mall_buf_rsrc_(rp0, 0x7fffffffu);
    __amdgpu_buffer_rsrc_t rr1 = w12_mall_buf_rsrc_(rp1, 0x7fffffffu);
    const u32 rel_base = nsteps * 352u;
    const u32 esc_base = rel_base + rel_pad;
    if (__builtin_expect(uni_u32_(kfd_slc & 1u) != 0u, 1)) {{
{_mk_z3c_m4_body("w12_mall_ld_slc", "1u")}
    }} else {{
{_mk_z3c_m4_body("w12_mall_ld_c", "0u")}
    }}"""
        out.append(emit_kernel("k_mall_mm_r2_zip3c_bf16_m4", z3c_mm_params + ["u32 kfd_slc"], body_m4_z3c, occ_128))

        # --- 2H) ZipBF16-3c M=16 (2 rows x 16 tokens, 1x zipped weight read, 16 KiB per-lane LDS acc, 0 barriers!) ---
        def _mk_z3c_m16_loop(ld, is_slc_u):
            return f"""        if (e0_end != 0u && eb0_ok != 0u) {{
            const u32 nw0 = (e0_end + 3u) >> 2;
            eb4_0 = {ld}_b32_(rr0, esc_base + ((lane < nw0) ? lane : 0u) * 4u);
        }}
        if (e1_end != 0u && eb1_ok != 0u) {{
            const u32 nw1 = (e1_end + 3u) >> 2;
            eb4_1 = {ld}_b32_(rr1, esc_base + ((lane < nw1) ? lane : 0u) * 4u);
        }}
        const bool no_esc = ((e0_end | e1_end) == 0u);
        u32 e00_t = 0u, e01_t = 0u;
        u32x2 sm0_c = {ld}_b64_(rr0, sm_off), sm1_c = {ld}_b64_(rr1, sm_off);
        u32   ex0_c = {ld}_b32_(rr0, ex_off), ex1_c = {ld}_b32_(rr1, ex_off);
        #pragma clang loop unroll(disable)
        for (u32 s_c = 0u; s_c < nsteps; ++s_c) {{
            const u32 kb = (s_c * 32u + lane) * 8u;
            const u8 * _bcur = b_b;
            f32x4 ba0_ = *(const f32x4 *)((const float *)_bcur + kb), bb0_ = *(const f32x4 *)((const float *)_bcur + kb + 4u);
            const u32 e10_t = no_esc ? 0u : w12_mall_sload_u16_(rel_p0, s_c + 1u);
            const u32 e11_t = no_esc ? 0u : w12_mall_sload_u16_(rel_p1, s_c + 1u);
            __builtin_amdgcn_sched_barrier(0);
            u32x2 sm0_n = sm0_c, sm1_n = sm1_c;
            u32   ex0_n = ex0_c, ex1_n = ex1_c;
            if (s_c + 1u < nsteps) {{
                const u32 tn = (s_c + 1u) * 352u;
                sm0_n = {ld}_b64_(rr0, tn + sm_off); sm1_n = {ld}_b64_(rr1, tn + sm_off);
                ex0_n = {ld}_b32_(rr0, tn + ex_off); ex1_n = {ld}_b32_(rr1, tn + ex_off);
            }}
            __builtin_amdgcn_sched_barrier(0);
            f32x4 wa0, wb0, wa1, wb1;
            w12_mall_zip3_unpack8_bulk_(sm0_c, ex0_c, pal_lo, pal_hi, w_lo, w_hi, b_sh, e10_t - e00_t, eb0_ok, eb4_0, e00_t, rr0, esc_base + e00_t, {is_slc_u}, &wa0, &wb0);
            w12_mall_zip3_unpack8_bulk_(sm1_c, ex1_c, pal_lo, pal_hi, w_lo, w_hi, b_sh, e11_t - e01_t, eb1_ok, eb4_1, e01_t, rr1, esc_base + e01_t, {is_slc_u}, &wa1, &wb1);
            lds_acc[tid]               += wa0[0]*ba0_[0] + wa0[1]*ba0_[1] + wa0[2]*ba0_[2] + wa0[3]*ba0_[3] + wb0[0]*bb0_[0] + wb0[1]*bb0_[1] + wb0[2]*bb0_[2] + wb0[3]*bb0_[3];
            lds_acc[16u * 128u + tid]  += wa1[0]*ba0_[0] + wa1[1]*ba0_[1] + wa1[2]*ba0_[2] + wa1[3]*ba0_[3] + wb1[0]*bb0_[0] + wb1[1]*bb0_[1] + wb1[2]*bb0_[2] + wb1[3]*bb0_[3];
            _bcur += b_nb1;
            #pragma clang loop unroll(disable)
            for (u32 ti = 1u; ti < m_cnt; ++ti) {{
                const float * _bp = (const float *)_bcur + kb;
                f32x4 ba_ = *(const f32x4 *)(_bp), bb_ = *(const f32x4 *)(_bp + 4u);
                float d0 = wa0[0]*ba_[0] + wa0[1]*ba_[1] + wa0[2]*ba_[2] + wa0[3]*ba_[3] + wb0[0]*bb_[0] + wb0[1]*bb_[1] + wb0[2]*bb_[2] + wb0[3]*bb_[3];
                float d1 = wa1[0]*ba_[0] + wa1[1]*ba_[1] + wa1[2]*ba_[2] + wa1[3]*ba_[3] + wb1[0]*bb_[0] + wb1[1]*bb_[1] + wb1[2]*bb_[2] + wb1[3]*bb_[3];
                lds_acc[ti * 128u + tid]         += d0;
                lds_acc[(ti + 16u) * 128u + tid] += d1;
                _bcur += b_nb1;
            }}
            sm0_c = sm0_n; sm1_c = sm1_n; ex0_c = ex0_n; ex1_c = ex1_n; e00_t = e10_t; e01_t = e11_t;
        }}"""
        body_m16_z3c = f"""    __attribute__((address_space(3), aligned(16))) static float lds_acc[32 * 128];
    const u32 tid  = LID_X();
    const u32 lane = tid & 31u;
    const u32 wid  = uni_u32_(tid >> 5);
    const u32 r0   = uni_u32_((WG_X() * 4u + wid) * 2u);
    if (r0 >= n) return;
    const u32 m_u   = uni_u32_(m);
    const u32 m_off = uni_u32_(WG_Y() * 16u);
    if (m_off >= m_u) return;
    const u32 m_rem = uni_u32_(m_u - m_off);
    const u32 m_cnt = uni_u32_((m_rem > 16u) ? 16u : m_rem);
    const bool has1 = (r0 + 1u < n);
    const u32 r1 = has1 ? (r0 + 1u) : r0;
    const u32 * pal_p = (const u32 *)zbuf;
    const u32 pal_lo = uni_u32_(((pal_p[0] >> 23) & 0xffu)
                              | (((pal_p[1] >> 23) & 0xffu) << 8)
                              | (((pal_p[2] >> 23) & 0xffu) << 16)
                              | (((pal_p[3] >> 23) & 0xffu) << 24));
    const u32 pal_hi = uni_u32_(((pal_p[4] >> 23) & 0xffu)
                              | (((pal_p[5] >> 23) & 0xffu) << 8)
                              | (((pal_p[6] >> 23) & 0xffu) << 16)
                              | (((pal_p[7] >> 23) & 0xffu) << 24));
    const u32 w_lo   = ((lane * 3u) >> 2) * 4u;
    const u32 w_hi   = (w_lo < 92u) ? (w_lo + 4u) : 92u;
    const u32 b_sh   = ((lane * 3u) & 3u) * 8u;
    const u32 nsteps = k >> 8;
    const u32 sm_off = lane * 8u;
    const u32 ex_off = (lane < 24u) ? (256u + lane * 4u) : 256u;
    const u32 * roff_p = (const u32 *)(zbuf + row_off_byte);
    const u32 roff0 = uni_u32_(roff_p[r0]);
    const u32 roff1 = uni_u32_(roff_p[r1]);
    const u8 * rp0 = zbuf + ((u64)roff0 << 5);
    const u8 * rp1 = zbuf + ((u64)roff1 << 5);
    __amdgpu_buffer_rsrc_t rr0 = w12_mall_buf_rsrc_(rp0, 0x7fffffffu);
    __amdgpu_buffer_rsrc_t rr1 = w12_mall_buf_rsrc_(rp1, 0x7fffffffu);
    const u32 rel_base = nsteps * 352u;
    const u32 esc_base = rel_base + rel_pad;
    const u8 * b_b = b + (u64)m_off * b_nb1;
    #pragma clang loop unroll(disable)
    for (u32 ti = 0u; ti < m_cnt; ++ti) {{
        lds_acc[ti * 128u + tid]         = 0.0f;
        lds_acc[(ti + 16u) * 128u + tid] = 0.0f;
    }}
    if (nsteps > 0u) {{
        const __attribute__((address_space(1))) u32 * rel_p0 = (const __attribute__((address_space(1))) u32 *)(rp0 + rel_base);
        const __attribute__((address_space(1))) u32 * rel_p1 = (const __attribute__((address_space(1))) u32 *)(rp1 + rel_base);
        const u32 e0_end = w12_mall_sload_u16_(rel_p0, nsteps);
        const u32 e1_end = w12_mall_sload_u16_(rel_p1, nsteps);
        const u32 eb0_ok = (e0_end <= 128u) ? 1u : 0u;
        const u32 eb1_ok = (e1_end <= 128u) ? 1u : 0u;
        u32 eb4_0 = 0u, eb4_1 = 0u;
        if (__builtin_expect(uni_u32_(kfd_slc & 1u) != 0u, 1)) {{
{_mk_z3c_m16_loop("w12_mall_ld_slc", "1u")}
        }} else {{
{_mk_z3c_m16_loop("w12_mall_ld_c", "0u")}
        }}
    }}
    u8 * c_b = c + (u64)m_off * c_nb1;
    const float * add_b = add_p ? (add_p + (u64)m_off * (u64)add_stride_m) : (const float *)0;
    #pragma clang loop unroll(disable)
    for (u32 ti = 0u; ti < m_cnt; ti += 2u) {{
        const bool has_t1 = (ti + 1u < m_cnt);
        float v0 = lds_acc[ti * 128u + tid];
        float v1 = lds_acc[(ti + 16u) * 128u + tid];
        float v2 = has_t1 ? lds_acc[(ti + 1u) * 128u + tid] : 0.0f;
        float v3 = has_t1 ? lds_acc[(ti + 17u) * 128u + tid] : 0.0f;
        float s0, s1, s2, s3;
        w12_mall_warp_sum4_dpp_(&s0, &s1, &s2, &s3, v0, v1, v2, v3);
        if (lane == 0u) {{
            u8 * cr0 = c_b + (u64)ti * c_nb1 + (u64)r0 * c_nb0;
            *(float *)(cr0) = add_b ? (s0 + add_b[(u64)ti * (u64)add_stride_m + r0]) : s0;
            if (has1) *(float *)(cr0 + c_nb0) = add_b ? (s1 + add_b[(u64)ti * (u64)add_stride_m + r1]) : s1;
            if (has_t1) {{
                u8 * cr1 = cr0 + c_nb1;
                *(float *)(cr1) = add_b ? (s2 + add_b[(u64)(ti + 1u) * (u64)add_stride_m + r0]) : s2;
                if (has1) *(float *)(cr1 + c_nb0) = add_b ? (s3 + add_b[(u64)(ti + 1u) * (u64)add_stride_m + r1]) : s3;
            }}
        }}
    }}"""
        out.append(emit_kernel("k_mall_mm_r2_zip3c_bf16_m16", z3c_mm_params + ["u32 kfd_slc"], body_m16_z3c, occ_128))


    # =========================================================================
    # 6. MALL-PEAK 64x64 VECTORIZED SSM_CONV (nc == 4, b128 load + 0-conflict XOR LDS + b128 store)
    #    Supports optional fused CONCAT(conv_state, x) + CPY(state_out) + SiLU epilogue via flags:
    #      flags & 1u: apply SiLU epilogue in-register
    #      flags & 2u: fused CONCAT(state_in[3,nr,ns], src) -> SSM_CONV
    #      flags & 4u: when (flags & 2u), 0 = src is channel-major [nr,nt,ns] (transposed CONCAT src1),
    #                                     1 = src is time-contiguous [nt,nr,ns] (non-transposed CONCAT src1)
    #      flags & 8u: in-place sequential-time mode (gy=1, gx=ceil(nr/64), gz=ns): loops t0=0,64,... in LDS
    #                  so dst == src is 100% race-free with zero extra VRAM!
    #      state_out != NULL: writes last 3 concatenated tokens [nt..nt+2] to state_out[3,nr,ns]
    # =========================================================================
    ssm_params = [
        "const u8 * src", "const u8 * coef", "u8 * dst",
        "u32 nc", "u32 nr", "u32 nt", "u32 ns",
        "u64 s_nb1", "u64 s_nb2", "u64 c_nb1",
        "u64 d_nb1", "u64 d_nb2",
        "u32 flags",
        "const u8 * state_in", "u64 st_nb1", "u64 st_nb2",
        "u8 * state_out", "u64 so_nb1", "u64 so_nb2"
    ]
    body_ssm_64 = r"""    typedef f32x4 f32x4_a4_ __attribute__((aligned(4)));
    __attribute__((address_space(3), aligned(16))) static float tile[68 * 64];
    __attribute__((address_space(3), aligned(16))) static float halo[3 * 64];
    const u32 tid   = LID_X();
    const u32 flg   = uni_u32_(flags);
    const u32 i3    = WG_Z();
    if (i3 >= ns) return;
    const u8 * sb = src + (u64)i3 * s_nb2;
    u8 * db       = dst + (u64)i3 * d_nb2;

    if ((flg & 8u) != 0u) {
        // In-place sequential-time mode: gy = 1, gx = ceil(nr/64), 1 WG owns 64 channels across all t0 = 0, 64, ...
        const u32 r0 = WG_X() * 64u;
        if (r0 >= nr) return;
        const u8 * st_b = state_in + (u64)i3 * st_nb2;
        const bool do_silu = ((flg & 1u) != 0u);
        const bool x_tcontig = ((flg & 4u) != 0u);
        if (tid < 64u) {
            const u32 rr = r0 + tid;
            if (rr < nr) {
                const float * stf = (const float *)(st_b + (u64)rr * st_nb1);
                halo[0u * 64u + tid] = stf[0];
                halo[1u * 64u + tid] = stf[1];
                halo[2u * 64u + tid] = stf[2];
            } else {
                halo[0u * 64u + tid] = 0.0f;
                halo[1u * 64u + tid] = 0.0f;
                halo[2u * 64u + tid] = 0.0f;
            }
        }
        const u32 r4  = tid & 15u;
        const u32 tg  = tid >> 4;
        const u32 rr0 = r0 + r4 * 4u;
        const u32 tl0 = tg * 4u;
        const bool vec4_ok = (rr0 + 3u < nr);
        f32x4 c0 = {0.0f, 0.0f, 0.0f, 0.0f}, c1 = c0, c2 = c0, c3 = c0;
        if (vec4_ok) {
            const float * cp0 = (const float *)(coef + (u64)(rr0 + 0u) * c_nb1);
            const float * cp1 = (const float *)(coef + (u64)(rr0 + 1u) * c_nb1);
            const float * cp2 = (const float *)(coef + (u64)(rr0 + 2u) * c_nb1);
            const float * cp3 = (const float *)(coef + (u64)(rr0 + 3u) * c_nb1);
            c0 = (f32x4){cp0[0], cp1[0], cp2[0], cp3[0]};
            c1 = (f32x4){cp0[1], cp1[1], cp2[1], cp3[1]};
            c2 = (f32x4){cp0[2], cp1[2], cp2[2], cp3[2]};
            c3 = (f32x4){cp0[3], cp1[3], cp2[3], cp3[3]};
        }
        const u32 col_a = (r4 ^ tg) << 2;
        const u32 col_b = (r4 ^ (tg + 1u)) << 2;
        __attribute__((address_space(3))) f32x4 * lds4_w = (__attribute__((address_space(3))) f32x4 *)tile;
        const __attribute__((address_space(3))) f32x4 * lds4 = (const __attribute__((address_space(3))) f32x4 *)tile;
        BARRIER();
        for (u32 t0 = 0u; t0 < nt; t0 += 64u) {
            const u32 tn = (t0 + 64u <= nt) ? 64u : (nt - t0);
            if (tid < 64u) {
                const u32 hr4 = tid >> 2;
                const u32 hch = tid & 3u;
                const u32 hcol = (hr4 << 2) + hch;
                tile[0u * 64u + hcol] = halo[0u * 64u + tid];
                tile[1u * 64u + hcol] = halo[1u * 64u + tid];
                tile[2u * 64u + hcol] = halo[2u * 64u + tid];
            }
            if (!x_tcontig) {
                if (vec4_ok) {
                    #pragma unroll
                    for (u32 dt = 0u; dt < 4u; ++dt) {
                        const u32 xtl = tl0 + dt;
                        const u32 tl  = xtl + 3u;
                        const u32 col_t = (r4 ^ (tl >> 2)) << 2;
                        f32x4 sv = {0.0f, 0.0f, 0.0f, 0.0f};
                        if (xtl < tn) {
                            sv = *(const f32x4_a4_ *)(sb + (u64)(t0 + xtl) * s_nb1 + (u64)rr0 * 4u);
                        }
                        lds4_w[(tl * 64u + col_t) >> 2] = sv;
                    }
                } else if (rr0 < nr) {
                    for (u32 dt = 0u; dt < 4u; ++dt) {
                        const u32 xtl = tl0 + dt;
                        const u32 tl  = xtl + 3u;
                        const u32 col_t = (r4 ^ (tl >> 2)) << 2;
                        for (u32 c = 0u; c < 4u; ++c) {
                            float v = 0.0f;
                            if (rr0 + c < nr && xtl < tn) {
                                v = *(const float *)(sb + (u64)(t0 + xtl) * s_nb1 + (u64)(rr0 + c) * 4u);
                            }
                            tile[tl * 64u + col_t + c] = v;
                        }
                    }
                }
            } else {
                const u32 ch_s = tid & 3u;
                const u32 t_q  = (tid >> 2) & 3u;
                const u32 grp  = tid >> 4;
                const u32 r4_b = grp & 3u;
                const u32 t4_b = (grp >> 2) * 4u;
                const u32 t4   = t4_b + t_q;
                const u32 xtl0 = t4 * 4u;
                const bool fvec = (xtl0 + 3u < tn);
                #pragma unroll
                for (u32 p = 0u; p < 4u; ++p) {
                    u32 pr4 = p * 4u + r4_b;
                    u32 rr  = r0 + pr4 * 4u + ch_s;
                    if (rr < nr) {
                        const u8 * srow = sb + (u64)rr * s_nb1;
                        f32x4 sv = {0.0f, 0.0f, 0.0f, 0.0f};
                        if (fvec) {
                            sv = *(const f32x4_a4_ *)(srow + (u64)(t0 + xtl0) * 4u);
                        } else {
                            const float * sf = (const float *)srow;
                            if (xtl0 + 0u < tn) sv[0] = sf[t0 + xtl0 + 0u];
                            if (xtl0 + 1u < tn) sv[1] = sf[t0 + xtl0 + 1u];
                            if (xtl0 + 2u < tn) sv[2] = sf[t0 + xtl0 + 2u];
                            if (xtl0 + 3u < tn) sv[3] = sf[t0 + xtl0 + 3u];
                        }
                        #pragma unroll
                        for (u32 k = 0u; k < 4u; ++k) {
                            u32 tl = xtl0 + k + 3u;
                            tile[tl * 64u + (((pr4 ^ (tl >> 2)) << 2) + ch_s)] = sv[k];
                        }
                    }
                }
            }
            BARRIER();
            if (tid < 64u) {
                const u32 hr4 = tid >> 2;
                const u32 hch = tid & 3u;
                halo[0u * 64u + tid] = tile[(tn + 0u) * 64u + (((hr4 ^ ((tn + 0u) >> 2)) << 2) + hch)];
                halo[1u * 64u + tid] = tile[(tn + 1u) * 64u + (((hr4 ^ ((tn + 1u) >> 2)) << 2) + hch)];
                halo[2u * 64u + tid] = tile[(tn + 2u) * 64u + (((hr4 ^ ((tn + 2u) >> 2)) << 2) + hch)];
            }
            if (vec4_ok) {
                f32x4 x0 = lds4[((tl0 + 0u) * 64u + col_a) >> 2];
                f32x4 x1 = lds4[((tl0 + 1u) * 64u + col_a) >> 2];
                f32x4 x2 = lds4[((tl0 + 2u) * 64u + col_a) >> 2];
                f32x4 x3 = lds4[((tl0 + 3u) * 64u + col_a) >> 2];
                f32x4 x4 = lds4[((tl0 + 4u) * 64u + col_b) >> 2];
                f32x4 x5 = lds4[((tl0 + 5u) * 64u + col_b) >> 2];
                f32x4 x6 = lds4[((tl0 + 6u) * 64u + col_b) >> 2];
                f32x4 y0 = x0 * c0 + x1 * c1 + x2 * c2 + x3 * c3;
                f32x4 y1 = x1 * c0 + x2 * c1 + x3 * c2 + x4 * c3;
                f32x4 y2 = x2 * c0 + x3 * c1 + x4 * c2 + x5 * c3;
                f32x4 y3 = x3 * c0 + x4 * c1 + x5 * c2 + x6 * c3;
                if (do_silu) {
                    #define SSM_SEQ_SILU4_(V_) do { \
                        (V_)[0] = (V_)[0] * fast_rcpf_(1.0f + fast_expf_(-(V_)[0])); \
                        (V_)[1] = (V_)[1] * fast_rcpf_(1.0f + fast_expf_(-(V_)[1])); \
                        (V_)[2] = (V_)[2] * fast_rcpf_(1.0f + fast_expf_(-(V_)[2])); \
                        (V_)[3] = (V_)[3] * fast_rcpf_(1.0f + fast_expf_(-(V_)[3])); \
                    } while (0)
                    SSM_SEQ_SILU4_(y0); SSM_SEQ_SILU4_(y1); SSM_SEQ_SILU4_(y2); SSM_SEQ_SILU4_(y3);
                    #undef SSM_SEQ_SILU4_
                }
                const u32 tt0 = t0 + tl0;
                if (tt0 + 0u < nt) *(f32x4 *)(db + (u64)(tt0 + 0u) * d_nb1 + (u64)rr0 * 4u) = y0;
                if (tt0 + 1u < nt) *(f32x4 *)(db + (u64)(tt0 + 1u) * d_nb1 + (u64)rr0 * 4u) = y1;
                if (tt0 + 2u < nt) *(f32x4 *)(db + (u64)(tt0 + 2u) * d_nb1 + (u64)rr0 * 4u) = y2;
                if (tt0 + 3u < nt) *(f32x4 *)(db + (u64)(tt0 + 3u) * d_nb1 + (u64)rr0 * 4u) = y3;
            } else if (rr0 < nr) {
                for (u32 c = 0u; c < 4u && (rr0 + c) < nr; ++c) {
                    const float * cp = (const float *)(coef + (u64)(rr0 + c) * c_nb1);
                    float k0 = cp[0], k1 = cp[1], k2 = cp[2], k3 = cp[3];
                    for (u32 dt = 0u; dt < 4u && (t0 + tl0 + dt) < nt; ++dt) {
                        u32 tl = tl0 + dt;
                        float s = 0.0f;
                        s += tile[(tl + 0u) * 64u + (((r4 ^ ((tl + 0u) >> 2)) << 2) + c)] * k0;
                        s += tile[(tl + 1u) * 64u + (((r4 ^ ((tl + 1u) >> 2)) << 2) + c)] * k1;
                        s += tile[(tl + 2u) * 64u + (((r4 ^ ((tl + 2u) >> 2)) << 2) + c)] * k2;
                        s += tile[(tl + 3u) * 64u + (((r4 ^ ((tl + 3u) >> 2)) << 2) + c)] * k3;
                        if (do_silu) s = s * fast_rcpf_(1.0f + fast_expf_(-s));
                        ((float *)(db + (u64)(t0 + tl) * d_nb1))[rr0 + c] = s;
                    }
                }
            }
            BARRIER();
        }
        if (state_out != (u8 *)0 && tid < 64u) {
            const u32 rr = r0 + tid;
            if (rr < nr) {
                float * so_r = (float *)(state_out + (u64)i3 * so_nb2 + (u64)rr * so_nb1);
                so_r[0] = halo[0u * 64u + tid];
                so_r[1] = halo[1u * 64u + tid];
                so_r[2] = halo[2u * 64u + tid];
            }
        }
        return;
    }

    const u32 nr_blks = (nr + 63u) >> 6;
    const u32 ty    = WG_Y() + ((flg >> 16) & 0xffffu);
    u32 rx = WG_X() + ty;
    if ((nr_blks & (nr_blks - 1u)) == 0u) rx &= (nr_blks - 1u);
    else rx %= nr_blks;
    const u32 r0 = rx * 64u;
    const u32 t0 = ty * 64u;
    if (r0 >= nr || t0 >= nt) return;
    const u32 t_limit = nt + 3u;

    if ((flg & 2u) != 0u && (flg & 4u) == 0u) {
        // Fused CONCAT with channel-major x [nr, nt, ns]: coalesced b128 along channel, 0 transpose!
        const u8 * st_b = state_in + (u64)i3 * st_nb2;
        const u32 r4  = tid & 15u;
        const u32 tg  = tid >> 4;
        const u32 rr0 = r0 + r4 * 4u;
        const u32 tl0 = tg * 4u;
        __attribute__((address_space(3))) f32x4 * lds4_w = (__attribute__((address_space(3))) f32x4 *)tile;
        if (rr0 + 3u < nr) {
            const u32 col_a = (r4 ^ tg) << 2;
            #pragma unroll
            for (u32 dt = 0u; dt < 4u; ++dt) {
                const u32 ct = t0 + tl0 + dt;
                f32x4 sv = {0.0f, 0.0f, 0.0f, 0.0f};
                if (ct < 3u) {
                    sv = (f32x4){
                        *(const float *)(st_b + (u64)(rr0 + 0u) * st_nb1 + ct * 4u),
                        *(const float *)(st_b + (u64)(rr0 + 1u) * st_nb1 + ct * 4u),
                        *(const float *)(st_b + (u64)(rr0 + 2u) * st_nb1 + ct * 4u),
                        *(const float *)(st_b + (u64)(rr0 + 3u) * st_nb1 + ct * 4u)
                    };
                } else if (ct < t_limit) {
                    sv = *(const __attribute__((address_space(1))) f32x4_a4_ *)(sb + (u64)(ct - 3u) * s_nb1 + (u64)rr0 * 4u);
                }
                lds4_w[((tl0 + dt) * 64u + col_a) >> 2] = sv;
            }
            if (tg == 0u) {
                const u32 col_h = (r4 ^ 16u) << 2;
                #pragma unroll
                for (u32 dt = 0u; dt < 3u; ++dt) {
                    const u32 ct = t0 + 64u + dt;
                    f32x4 sv = {0.0f, 0.0f, 0.0f, 0.0f};
                    if (ct < t_limit) {
                        sv = *(const __attribute__((address_space(1))) f32x4_a4_ *)(sb + (u64)(ct - 3u) * s_nb1 + (u64)rr0 * 4u);
                    }
                    lds4_w[((64u + dt) * 64u + col_h) >> 2] = sv;
                }
            }
        } else if (rr0 < nr) {
            const u32 col_a = (r4 ^ tg) << 2;
            for (u32 dt = 0u; dt < 4u; ++dt) {
                const u32 ct = t0 + tl0 + dt;
                for (u32 c = 0u; c < 4u; ++c) {
                    float v = 0.0f;
                    if (rr0 + c < nr) {
                        if (ct < 3u) v = *(const float *)(st_b + (u64)(rr0 + c) * st_nb1 + ct * 4u);
                        else if (ct < t_limit) v = *(const float *)(sb + (u64)(ct - 3u) * s_nb1 + (u64)(rr0 + c) * 4u);
                    }
                    tile[(tl0 + dt) * 64u + col_a + c] = v;
                }
            }
            if (tg == 0u) {
                const u32 col_h = (r4 ^ 16u) << 2;
                for (u32 dt = 0u; dt < 3u; ++dt) {
                    const u32 ct = t0 + 64u + dt;
                    for (u32 c = 0u; c < 4u; ++c) {
                        float v = 0.0f;
                        if (rr0 + c < nr && ct < t_limit) {
                            v = *(const float *)(sb + (u64)(ct - 3u) * s_nb1 + (u64)(rr0 + c) * 4u);
                        }
                        tile[(64u + dt) * 64u + col_h + c] = v;
                    }
                }
            }
        }
    } else if ((flg & 2u) != 0u) {
        // Fused CONCAT with time-contiguous x [nt, nr, ns]
        const u8 * st_b = state_in + (u64)i3 * st_nb2;
        const u32 ch_s = tid & 3u;
        const u32 t_q  = (tid >> 2) & 3u;
        const u32 grp  = tid >> 4;
        const u32 r4_b = grp & 3u;
        const u32 t4_b = (grp >> 2) * 4u;
        const u32 t4   = t4_b + t_q;
        const u32 tl_w = t4 * 4u;
        const bool fast_x = (t0 + tl_w >= 3u) && (t0 + tl_w + 3u < t_limit);
        _Pragma("unroll")
        for (u32 p = 0u; p < 4u; ++p) {
            u32 r4 = p * 4u + r4_b;
            u32 ch = r4 * 4u + ch_s;
            u32 rr = r0 + ch;
            if (rr < nr) {
                const u8 * srow = sb + (u64)rr * s_nb1;
                f32x4 sv = {0.0f, 0.0f, 0.0f, 0.0f};
                if (fast_x) {
                    sv = *(const f32x4_a4_ *)(srow + (u64)(t0 + tl_w - 3u) * 4u);
                } else {
                    const float * stf = (const float *)(st_b + (u64)rr * st_nb1);
                    const float * sf  = (const float *)srow;
                    #pragma unroll
                    for (u32 k = 0u; k < 4u; ++k) {
                        u32 ct = t0 + tl_w + k;
                        if (ct < 3u) sv[k] = stf[ct];
                        else if (ct < t_limit) sv[k] = sf[ct - 3u];
                    }
                }
                u32 col = ((r4 ^ t4) << 2) + ch_s;
                tile[(tl_w + 0u) * 64u + col] = sv[0];
                tile[(tl_w + 1u) * 64u + col] = sv[1];
                tile[(tl_w + 2u) * 64u + col] = sv[2];
                tile[(tl_w + 3u) * 64u + col] = sv[3];
                if (t4 < 3u && (t0 + 64u + t4) < t_limit) {
                    u32 ht = 64u + t4;
                    u32 hcol = ((r4 ^ (ht >> 2)) << 2) + ch_s;
                    tile[ht * 64u + hcol] = ((const float *)srow)[t0 + ht - 3u];
                }
            }
        }
    } else {
        // Standalone SSM_CONV: 0-bank-conflict coalesced b128 load along time!
        const u32 sb_bytes = (u32)((u64)(nr - 1u) * s_nb1 + (u64)t_limit * 4u);
        const __amdgpu_buffer_rsrc_t rs_sb = w12_mall_buf_rsrc_(sb, sb_bytes);
        const u32 ch_s = tid & 3u;
        const u32 t_q  = (tid >> 2) & 3u;
        const u32 grp  = tid >> 4;
        const u32 r4_b = grp & 3u;
        const u32 t4_b = (grp >> 2) * 4u;
        const u32 t4   = t4_b + t_q;
        const u32 tl_w = t4 * 4u;
        const bool full_vec = (t0 + tl_w + 3u < t_limit);
        _Pragma("unroll")
        for (u32 p = 0u; p < 4u; ++p) {
            u32 r4 = p * 4u + r4_b;
            u32 ch = r4 * 4u + ch_s;
            u32 rr = r0 + ch;
            if (rr < nr) {
                const u32 row_off_b = (u32)((u64)rr * s_nb1);
                f32x4 sv = {0.0f, 0.0f, 0.0f, 0.0f};
                if (full_vec) {
                    u32x4 raw = w12_mall_ld_c_b128_(rs_sb, row_off_b + (t0 + tl_w) * 4u);
                    sv = (f32x4){u32_as_f32_(raw[0]), u32_as_f32_(raw[1]), u32_as_f32_(raw[2]), u32_as_f32_(raw[3])};
                } else {
                    const float * sf = (const float *)(sb + row_off_b);
                    if (t0 + tl_w + 0u < t_limit) sv[0] = sf[t0 + tl_w + 0u];
                    if (t0 + tl_w + 1u < t_limit) sv[1] = sf[t0 + tl_w + 1u];
                    if (t0 + tl_w + 2u < t_limit) sv[2] = sf[t0 + tl_w + 2u];
                    if (t0 + tl_w + 3u < t_limit) sv[3] = sf[t0 + tl_w + 3u];
                }
                u32 col = ((r4 ^ t4) << 2) + ch_s;
                tile[(tl_w + 0u) * 64u + col] = sv[0];
                tile[(tl_w + 1u) * 64u + col] = sv[1];
                tile[(tl_w + 2u) * 64u + col] = sv[2];
                tile[(tl_w + 3u) * 64u + col] = sv[3];
                if (t4 < 3u && (t0 + 64u + t4) < t_limit) {
                    u32 ht = 64u + t4;
                    u32 hcol = ((r4 ^ (ht >> 2)) << 2) + ch_s;
                    tile[ht * 64u + hcol] = ((const float *)(sb + row_off_b))[t0 + ht];
                }
            }
        }
    }
    BARRIER();

    // Optional fused state_out write (last time-tile copies C[nt..nt+2] directly from LDS!)
    if (state_out != (u8 *)0 && (t0 + 64u) >= nt && tid < 64u) {
        const u32 rr = r0 + tid;
        if (rr < nr) {
            const u32 r4 = tid >> 2;
            const u32 ch_s = tid & 3u;
            const u32 tl_s = nt - t0;
            float * so_r = (float *)(state_out + (u64)i3 * so_nb2 + (u64)rr * so_nb1);
            so_r[0] = tile[(tl_s + 0u) * 64u + (((r4 ^ ((tl_s + 0u) >> 2)) << 2) + ch_s)];
            so_r[1] = tile[(tl_s + 1u) * 64u + (((r4 ^ ((tl_s + 1u) >> 2)) << 2) + ch_s)];
            so_r[2] = tile[(tl_s + 2u) * 64u + (((r4 ^ ((tl_s + 2u) >> 2)) << 2) + ch_s)];
        }
    }

    // Phase 2: 0-bank-conflict ds_load_b128 sliding window (7 loads -> 4 outputs!) + optional SiLU + f32x4 coalesced stores!
    const u32 r4 = tid & 15u;
    const u32 tg = tid >> 4;
    const u32 rr0 = r0 + r4 * 4u;
    const bool do_silu = ((flg & 1u) != 0u);
    if (rr0 + 3u < nr) {
        const float * cp0 = (const float *)(coef + (u64)(rr0 + 0u) * c_nb1);
        const float * cp1 = (const float *)(coef + (u64)(rr0 + 1u) * c_nb1);
        const float * cp2 = (const float *)(coef + (u64)(rr0 + 2u) * c_nb1);
        const float * cp3 = (const float *)(coef + (u64)(rr0 + 3u) * c_nb1);
        f32x4 c0 = {cp0[0], cp1[0], cp2[0], cp3[0]};
        f32x4 c1 = {cp0[1], cp1[1], cp2[1], cp3[1]};
        f32x4 c2 = {cp0[2], cp1[2], cp2[2], cp3[2]};
        f32x4 c3 = {cp0[3], cp1[3], cp2[3], cp3[3]};
        const u32 tl0 = tg * 4u;
        const u32 col_a = (r4 ^ tg) << 2;
        const u32 col_b = (r4 ^ (tg + 1u)) << 2;
        const __attribute__((address_space(3))) f32x4 * lds4 = (const __attribute__((address_space(3))) f32x4 *)tile;
        f32x4 x0 = lds4[((tl0 + 0u) * 64u + col_a) >> 2];
        f32x4 x1 = lds4[((tl0 + 1u) * 64u + col_a) >> 2];
        f32x4 x2 = lds4[((tl0 + 2u) * 64u + col_a) >> 2];
        f32x4 x3 = lds4[((tl0 + 3u) * 64u + col_a) >> 2];
        f32x4 x4 = lds4[((tl0 + 4u) * 64u + col_b) >> 2];
        f32x4 x5 = lds4[((tl0 + 5u) * 64u + col_b) >> 2];
        f32x4 x6 = lds4[((tl0 + 6u) * 64u + col_b) >> 2];
        f32x4 y0 = x0 * c0 + x1 * c1 + x2 * c2 + x3 * c3;
        f32x4 y1 = x1 * c0 + x2 * c1 + x3 * c2 + x4 * c3;
        f32x4 y2 = x2 * c0 + x3 * c1 + x4 * c2 + x5 * c3;
        f32x4 y3 = x3 * c0 + x4 * c1 + x5 * c2 + x6 * c3;
        if (do_silu) {
            #define SSM_SILU4_(V_) do { \
                (V_)[0] = (V_)[0] * fast_rcpf_(1.0f + fast_expf_(-(V_)[0])); \
                (V_)[1] = (V_)[1] * fast_rcpf_(1.0f + fast_expf_(-(V_)[1])); \
                (V_)[2] = (V_)[2] * fast_rcpf_(1.0f + fast_expf_(-(V_)[2])); \
                (V_)[3] = (V_)[3] * fast_rcpf_(1.0f + fast_expf_(-(V_)[3])); \
            } while (0)
            SSM_SILU4_(y0); SSM_SILU4_(y1); SSM_SILU4_(y2); SSM_SILU4_(y3);
            #undef SSM_SILU4_
        }
        const u32 tt0 = t0 + tl0;
        const bool use_nt_ssm = (((u64)nr * (u64)nt * 4ULL) >= (24ULL << 20)) && ((((u64)db | d_nb1) & 15u) == 0u);
        if (use_nt_ssm) {
            #define SSM_ST_SLC_(V_, OFF_) do { \
                f32x4 _v = (V_); \
                __attribute__((address_space(1))) f32x4 * _p = (__attribute__((address_space(1))) f32x4 *)(db + (OFF_)); \
                __asm__ volatile("global_store_b128 %0, %1, off slc" :: "v"(_p), "v"(_v) : "memory"); \
            } while (0)
            if (tt0 + 0u < nt) SSM_ST_SLC_(y0, (u64)(tt0 + 0u) * d_nb1 + (u64)rr0 * 4u);
            if (tt0 + 1u < nt) SSM_ST_SLC_(y1, (u64)(tt0 + 1u) * d_nb1 + (u64)rr0 * 4u);
            if (tt0 + 2u < nt) SSM_ST_SLC_(y2, (u64)(tt0 + 2u) * d_nb1 + (u64)rr0 * 4u);
            if (tt0 + 3u < nt) SSM_ST_SLC_(y3, (u64)(tt0 + 3u) * d_nb1 + (u64)rr0 * 4u);
            #undef SSM_ST_SLC_
        } else {
            if (tt0 + 0u < nt) *(__attribute__((address_space(1))) f32x4 *)(db + (u64)(tt0 + 0u) * d_nb1 + (u64)rr0 * 4u) = y0;
            if (tt0 + 1u < nt) *(__attribute__((address_space(1))) f32x4 *)(db + (u64)(tt0 + 1u) * d_nb1 + (u64)rr0 * 4u) = y1;
            if (tt0 + 2u < nt) *(__attribute__((address_space(1))) f32x4 *)(db + (u64)(tt0 + 2u) * d_nb1 + (u64)rr0 * 4u) = y2;
            if (tt0 + 3u < nt) *(__attribute__((address_space(1))) f32x4 *)(db + (u64)(tt0 + 3u) * d_nb1 + (u64)rr0 * 4u) = y3;
        }
    } else if (rr0 < nr) {
        const u32 tl0 = tg * 4u;
        for (u32 c = 0u; c < 4u && (rr0 + c) < nr; ++c) {
            const float * cp = (const float *)(coef + (u64)(rr0 + c) * c_nb1);
            float k0 = cp[0], k1 = cp[1], k2 = cp[2], k3 = cp[3];
            for (u32 dt = 0u; dt < 4u && (t0 + tl0 + dt) < nt; ++dt) {
                u32 tl = tl0 + dt;
                float s = 0.0f;
                s += tile[(tl + 0u) * 64u + (((r4 ^ ((tl + 0u) >> 2)) << 2) + c)] * k0;
                s += tile[(tl + 1u) * 64u + (((r4 ^ ((tl + 1u) >> 2)) << 2) + c)] * k1;
                s += tile[(tl + 2u) * 64u + (((r4 ^ ((tl + 2u) >> 2)) << 2) + c)] * k2;
                s += tile[(tl + 3u) * 64u + (((r4 ^ ((tl + 3u) >> 2)) << 2) + c)] * k3;
                if (do_silu) s = s * fast_rcpf_(1.0f + fast_expf_(-s));
                ((float *)(db + (u64)(t0 + tl) * d_nb1))[rr0 + c] = s;
            }
        }
    }"""
    out.append(emit_kernel("k_mall_ssm_conv_f32_64x64", ssm_params, body_ssm_64, occ_256))

    # =========================================================================
    # 7. MALL-PEAK GATED_DELTA_NET S=128 T=1..31 (bx=64, 3D grid (16,H,ns))
    # =========================================================================
    gdn_params = [
        "const u8 * q", "const u8 * k", "const u8 * v",
        "const u8 * g", "const u8 * beta", "const float * state_in",
        "u8 * dst", "float * state_dst",
        "u32 H", "u32 nt", "u32 ns", "u32 neq1", "u32 nek1", "u32 rq3", "u32 rk3",
        "u64 state_seq_stride",
        "u64 q_nb1", "u64 q_nb2", "u64 q_nb3",
        "u64 k_nb1", "u64 k_nb2", "u64 k_nb3",
        "u64 v_nb1", "u64 v_nb2", "u64 v_nb3",
        "u64 g_nb1", "u64 g_nb2", "u64 g_nb3",
        "u64 b_nb1", "u64 b_nb2", "u64 b_nb3"
    ]
    body_gdn_t1 = r"""    const u32 tid  = LID_X();
    const u32 lane = tid & 31u;
    const u32 wid  = tid >> 5;
    const u32 h    = uni_u32_(WG_Y());
    const u32 seq  = uni_u32_(WG_Z());
    if (h >= H || seq >= ns) return;
    const u32 rb    = ((WG_X() * 2u + wid) + (h & 31u)) & 31u;
    const u32 jbase = rb * 4u;
    const u32 c4    = lane * 4u;
    const float * s_in = state_in + (u64)seq * state_seq_stride + (u64)h * 16384u;
    f32x4 s0 = *(const f32x4 *)(s_in + (u64)(jbase + 0u) * 128u + c4);
    f32x4 s1 = *(const f32x4 *)(s_in + (u64)(jbase + 1u) * 128u + c4);
    f32x4 s2 = *(const f32x4 *)(s_in + (u64)(jbase + 2u) * 128u + c4);
    f32x4 s3 = *(const f32x4 *)(s_in + (u64)(jbase + 3u) * 128u + c4);
    const u32 iq1 = (neq1 == H) ? h : (h % neq1);
    const u32 ik1 = (nek1 == H) ? h : (h % nek1);
    const u32 iq3 = (rq3 == 1u) ? seq : (seq / rq3);
    const u32 ik3 = (rk3 == 1u) ? seq : (seq / rk3);
    const u8 * q_seq = q + (u64)iq3 * q_nb3 + (u64)iq1 * q_nb1;
    const u8 * k_seq = k + (u64)ik3 * k_nb3 + (u64)ik1 * k_nb1;
    const u8 * v_seq = v + (u64)seq * v_nb3 + (u64)h * v_nb1;
    const u8 * g_seq = g + (u64)seq * g_nb3 + (u64)h * g_nb1;
    const u8 * b_seq = beta + (u64)seq * b_nb3 + (u64)h * b_nb1;
    float * out_p = (float *)dst;
    const u64 attn_elems = (u64)128u * H * nt * ns;
    float * s_out = state_dst ? (state_dst + (u64)seq * state_seq_stride + (u64)h * 16384u)
                              : (out_p + attn_elems + ((u64)seq * H + h) * 16384u);
    const float scale = 0.08838834764831845f;

    if (nt == 1u) {
        const f32x4 qv = *(const f32x4 *)(q_seq + c4 * 4u);
        const f32x4 kv = *(const f32x4 *)(k_seq + c4 * 4u);
        const f32x4 vv = *(const f32x4 *)(v_seq + jbase * 4u);
        const float gsc = fast_expf_(*(const float *)g_seq);
        const float bv  = *(const float *)b_seq;
        s0 *= gsc; s1 *= gsc; s2 *= gsc; s3 *= gsc;
        float pk0 = (s0[0]*kv[0] + s0[1]*kv[1]) + (s0[2]*kv[2] + s0[3]*kv[3]);
        float pk1 = (s1[0]*kv[0] + s1[1]*kv[1]) + (s1[2]*kv[2] + s1[3]*kv[3]);
        float pk2 = (s2[0]*kv[0] + s2[1]*kv[1]) + (s2[2]*kv[2] + s2[3]*kv[3]);
        float pk3 = (s3[0]*kv[0] + s3[1]*kv[1]) + (s3[2]*kv[2] + s3[3]*kv[3]);
        float sk0, sk1, sk2, sk3;
        w12_mall_warp_sum4_dpp_(&sk0, &sk1, &sk2, &sk3, pk0, pk1, pk2, pk3);
        s0 += kv * ((vv[0] - sk0) * bv);
        s1 += kv * ((vv[1] - sk1) * bv);
        s2 += kv * ((vv[2] - sk2) * bv);
        s3 += kv * ((vv[3] - sk3) * bv);
        float pq0 = (s0[0]*qv[0] + s0[1]*qv[1]) + (s0[2]*qv[2] + s0[3]*qv[3]);
        float pq1 = (s1[0]*qv[0] + s1[1]*qv[1]) + (s1[2]*qv[2] + s1[3]*qv[3]);
        float pq2 = (s2[0]*qv[0] + s2[1]*qv[1]) + (s2[2]*qv[2] + s2[3]*qv[3]);
        float pq3 = (s3[0]*qv[0] + s3[1]*qv[1]) + (s3[2]*qv[2] + s3[3]*qv[3]);
        *(f32x4 *)(s_out + (u64)(jbase + 0u) * 128u + c4) = s0;
        *(f32x4 *)(s_out + (u64)(jbase + 1u) * 128u + c4) = s1;
        *(f32x4 *)(s_out + (u64)(jbase + 2u) * 128u + c4) = s2;
        *(f32x4 *)(s_out + (u64)(jbase + 3u) * 128u + c4) = s3;
        float sq0, sq1, sq2, sq3;
        w12_mall_warp_sum4_dpp_(&sq0, &sq1, &sq2, &sq3, pq0, pq1, pq2, pq3);
        if (lane == 0u) {
            float * y_t = out_p + ((u64)seq * H + h) * 128u + jbase;
            *(f32x4 *)y_t = (f32x4){sq0 * scale, sq1 * scale, sq2 * scale, sq3 * scale};
        }
        return;
    }
    for (u32 t = 0u; t < nt; ++t) {
        const f32x4 qv = *(const f32x4 *)(q_seq + (u64)t * q_nb2 + c4 * 4u);
        const f32x4 kv = *(const f32x4 *)(k_seq + (u64)t * k_nb2 + c4 * 4u);
        const f32x4 vv = *(const f32x4 *)(v_seq + (u64)t * v_nb2 + jbase * 4u);
        const float gsc = fast_expf_(*(const float *)(g_seq + (u64)t * g_nb2));
        const float bv  = *(const float *)(b_seq + (u64)t * b_nb2);
        s0 *= gsc; s1 *= gsc; s2 *= gsc; s3 *= gsc;
        float pk0 = (s0[0]*kv[0] + s0[1]*kv[1]) + (s0[2]*kv[2] + s0[3]*kv[3]);
        float pk1 = (s1[0]*kv[0] + s1[1]*kv[1]) + (s1[2]*kv[2] + s1[3]*kv[3]);
        float pk2 = (s2[0]*kv[0] + s2[1]*kv[1]) + (s2[2]*kv[2] + s2[3]*kv[3]);
        float pk3 = (s3[0]*kv[0] + s3[1]*kv[1]) + (s3[2]*kv[2] + s3[3]*kv[3]);
        float sk0, sk1, sk2, sk3;
        w12_mall_warp_sum4_dpp_(&sk0, &sk1, &sk2, &sk3, pk0, pk1, pk2, pk3);
        s0 += kv * ((vv[0] - sk0) * bv);
        s1 += kv * ((vv[1] - sk1) * bv);
        s2 += kv * ((vv[2] - sk2) * bv);
        s3 += kv * ((vv[3] - sk3) * bv);
        float pq0 = (s0[0]*qv[0] + s0[1]*qv[1]) + (s0[2]*qv[2] + s0[3]*qv[3]);
        float pq1 = (s1[0]*qv[0] + s1[1]*qv[1]) + (s1[2]*qv[2] + s1[3]*qv[3]);
        float pq2 = (s2[0]*qv[0] + s2[1]*qv[1]) + (s2[2]*qv[2] + s2[3]*qv[3]);
        float pq3 = (s3[0]*qv[0] + s3[1]*qv[1]) + (s3[2]*qv[2] + s3[3]*qv[3]);
        float sq0, sq1, sq2, sq3;
        w12_mall_warp_sum4_dpp_(&sq0, &sq1, &sq2, &sq3, pq0, pq1, pq2, pq3);
        if (lane == 0u) {
            float * y_t = out_p + (((u64)seq * nt + t) * H + h) * 128u + jbase;
            *(f32x4 *)y_t = (f32x4){sq0 * scale, sq1 * scale, sq2 * scale, sq3 * scale};
        }
    }
    *(f32x4 *)(s_out + (u64)(jbase + 0u) * 128u + c4) = s0;
    *(f32x4 *)(s_out + (u64)(jbase + 1u) * 128u + c4) = s1;
    *(f32x4 *)(s_out + (u64)(jbase + 2u) * 128u + c4) = s2;
    *(f32x4 *)(s_out + (u64)(jbase + 3u) * 128u + c4) = s3;"""
    out.append(emit_kernel("k_mall_gdn_s128_t1", gdn_params, body_gdn_t1, occ_64))

    return out
