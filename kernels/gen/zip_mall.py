"""gfx1151 KFD kernel family module: zip_mall."""

from __future__ import annotations

import math
import re
from pathlib import Path

from .common import *  # noqa: F401,F403

# === WAVE-12 RUNTIME FUSIONS & DISPATCH KERNELS END ===


# === WAVE-12 LOSSLESS ZIP EXTENSIONS (F16 / 3D MOE BF16 / F32 / FP8) START ===
def emit_w12_zip_ext_kernels():
    # Non-BF16 Zip3c ext kernels (f16/f32/fp8) removed; non-BF16 weights use native F16/F32/FP8 paths
    return []
    out = []
    occ16_128 = "amdgpu_flat_work_group_size(128, 128), amdgpu_waves_per_eu(13, 16)"
    occ16_64  = "amdgpu_flat_work_group_size(64, 64), amdgpu_waves_per_eu(13, 16)"
    occ_wmma  = "amdgpu_flat_work_group_size(128, 128), amdgpu_waves_per_eu(4, 16)"

    out.append(r"""
typedef int w12z_i32x2 __attribute__((ext_vector_type(2)));
typedef int w12z_i32x4 __attribute__((ext_vector_type(4)));
typedef const __attribute__((address_space(1))) u8    * w12z_cu8_p;
typedef const __attribute__((address_space(1))) u16   * w12z_cu16_p;
typedef const __attribute__((address_space(1))) u32   * w12z_cu32_p;
typedef const __attribute__((address_space(1))) i32   * w12z_ci32_p;
typedef const __attribute__((address_space(1))) float * w12z_cf32_p;
typedef const __attribute__((address_space(1))) f32x4 * w12z_cf32x4_p;
typedef const __attribute__((address_space(1))) u32x4 * w12z_cu32x4_p;
typedef       __attribute__((address_space(1))) float * w12z_f32_p;
typedef       __attribute__((address_space(3))) u32x4 * w12z_lu32x4_p;
typedef       __attribute__((address_space(3))) float * w12z_lf32_p;

static inline __amdgpu_buffer_rsrc_t w12z_buf_rsrc_(const void * p, u32 nbytes) {
    return __builtin_amdgcn_make_buffer_rsrc(
        (__attribute__((address_space(1))) void *)(u64)p,
        0, nbytes, 0x31004000u);
}
static inline u32x4 w12z_ld_slc_b128_(__amdgpu_buffer_rsrc_t r, u32 voff) {
    union { w12z_i32x4 iv; u32x4 uv; } u;
    u.iv = __builtin_amdgcn_raw_buffer_load_b128(r, (int)voff, 0, 4);
    return u.uv;
}
static inline u32x2 w12z_ld_slc_b64_(__amdgpu_buffer_rsrc_t r, u32 voff) {
    union { w12z_i32x2 iv; u32x2 uv; } u;
    u.iv = __builtin_amdgcn_raw_buffer_load_b64(r, (int)voff, 0, 4);
    return u.uv;
}
static inline u32 w12z_ld_slc_b32_(__amdgpu_buffer_rsrc_t r, u32 voff) {
    return (u32)__builtin_amdgcn_raw_buffer_load_b32(r, (int)voff, 0, 4);
}
static inline u16 w12z_ld_slc_b16_(__amdgpu_buffer_rsrc_t r, u32 voff) {
    return (u16)__builtin_amdgcn_raw_buffer_load_b16(r, (int)voff, 0, 4);
}
static inline u8 w12z_ld_slc_b8_(__amdgpu_buffer_rsrc_t r, u32 voff) {
    return (u8)__builtin_amdgcn_raw_buffer_load_b8(r, (int)voff, 0, 4);
}
static inline u32x4 w12z_ld_c_b128_(__amdgpu_buffer_rsrc_t r, u32 voff) {
    union { w12z_i32x4 iv; u32x4 uv; } u;
    u.iv = __builtin_amdgcn_raw_buffer_load_b128(r, (int)voff, 0, 0);
    return u.uv;
}
static inline u32x2 w12z_ld_c_b64_(__amdgpu_buffer_rsrc_t r, u32 voff) {
    union { w12z_i32x2 iv; u32x2 uv; } u;
    u.iv = __builtin_amdgcn_raw_buffer_load_b64(r, (int)voff, 0, 0);
    return u.uv;
}
static inline u32 w12z_ld_c_b32_(__amdgpu_buffer_rsrc_t r, u32 voff) {
    return (u32)__builtin_amdgcn_raw_buffer_load_b32(r, (int)voff, 0, 0);
}
static inline u16 w12z_ld_c_b16_(__amdgpu_buffer_rsrc_t r, u32 voff) {
    return (u16)__builtin_amdgcn_raw_buffer_load_b16(r, (int)voff, 0, 0);
}
static inline u8 w12z_ld_c_b8_(__amdgpu_buffer_rsrc_t r, u32 voff) {
    return (u8)__builtin_amdgcn_raw_buffer_load_b8(r, (int)voff, 0, 0);
}
static inline u32 w12z_bfi_exp_(u32 exp_sh, u32 sm_perm) {
    u32 r, m = 0x7f800000u;
    __asm__("v_bfi_b32 %0, %1, %2, %3" : "=v"(r) : "s"(m), "v"(exp_sh), "v"(sm_perm));
    return r;
}

/* Scalar aligned u16 load via SMEM s_load_b32 (address_space(4)): 0 VMEM FIFO, 0 ds_bpermute! */
static inline __attribute__((always_inline)) u32 w12z_sload_u16_(w12z_cu32_p p32, u32 idx) {
    u64 addr = (u64)uni_u32_((u32)(u64)p32) | ((u64)uni_u32_((u32)((u64)p32 >> 32)) << 32);
    u32 w = ((const __attribute__((address_space(4))) u32 *)addr)[uni_u32_(idx) >> 1];
    return (w >> ((idx & 1u) << 4)) & 0xffffu;
}

/* Pack 7-entry exponent palette stored as 8 x u32 (byte in bits [7:0] or [30:23]) into 2 SGPRs */
static inline void w12z_pack_pal3_sh23_(const u8 * zbuf, u32 * pal_lo, u32 * pal_hi) {
    w12z_cu32_p zp = (w12z_cu32_p)zbuf;
    *pal_lo = ((zp[0] >> 23) & 0xffu)
            | (((zp[1] >> 23) & 0xffu) << 8)
            | (((zp[2] >> 23) & 0xffu) << 16)
            | (((zp[3] >> 23) & 0xffu) << 24);
    *pal_hi = ((zp[4] >> 23) & 0xffu)
            | (((zp[5] >> 23) & 0xffu) << 8)
            | (((zp[6] >> 23) & 0xffu) << 16);
}
static inline void w12z_pack_pal3_raw_(const u8 * zbuf, u32 * pal_lo, u32 * pal_hi) {
    w12z_cu32_p zp = (w12z_cu32_p)zbuf;
    *pal_lo = (zp[0] & 0xffu)
            | ((zp[1] & 0xffu) << 8)
            | ((zp[2] & 0xffu) << 16)
            | ((zp[3] & 0xffu) << 24);
    *pal_hi = (zp[4] & 0xffu)
            | ((zp[5] & 0xffu) << 8)
            | ((zp[6] & 0xffu) << 16);
}
static inline u32 w12z_pack_pal2_raw_(const u8 * zbuf) {
    w12z_cu32_p zp = (w12z_cu32_p)zbuf;
    return (zp[0] & 0xffu)
         | ((zp[1] & 0xffu) << 8)
         | ((zp[2] & 0xffu) << 16);
}

/* Shared 8-slot escape patching into ep0 (bytes 0..3) and ep1 (bytes 4..7) */
static inline __attribute__((always_inline)) void w12z_patch_esc8_impl_(
    u32 * ep0_p, u32 * ep1_p, u32 is_esc,
    u32 m0, u32 m1, u32 m2, u32 m3, u32 m4, u32 m5, u32 m6, u32 m7,
    u32 eb_in_reg, u32 eb4, u32 eb_base,
    __amdgpu_buffer_rsrc_t r_row, u32 esc_tile_off, u32 is_slc)
{
    u32 ep0 = *ep0_p, ep1 = *ep1_p;
    if (__builtin_expect(eb_in_reg != 0u, 1)) {
        u32 cur = eb_base;
        u32 m;
        #define W12Z_PR_(MASK_, EP_, SH_) do { \
            m = (u32)__builtin_amdgcn_ballot_w32((is_esc & (MASK_)) != 0u); \
            if (m) { \
                u32 idx_ = __builtin_amdgcn_mbcnt_lo(m, cur); \
                u32 w_   = (u32)__builtin_amdgcn_ds_bpermute((int)(idx_ & 0x7cu), (int)eb4); \
                u32 r_   = (w_ >> ((idx_ & 3u) << 3)) & 0xffu; \
                if (is_esc & (MASK_)) (EP_) |= (r_ << (SH_)); \
                cur += (u32)__builtin_popcount(m); \
            } \
        } while (0)
        W12Z_PR_(m0, ep0,  0u); W12Z_PR_(m1, ep0,  8u);
        W12Z_PR_(m2, ep0, 16u); W12Z_PR_(m3, ep0, 24u);
        W12Z_PR_(m4, ep1,  0u); W12Z_PR_(m5, ep1,  8u);
        W12Z_PR_(m6, ep1, 16u); W12Z_PR_(m7, ep1, 24u);
        #undef W12Z_PR_
    } else {
        u32 cur = 0u;
        u32 m;
        #define W12Z_PM_(MASK_, EP_, SH_) do { \
            m = (u32)__builtin_amdgcn_ballot_w32((is_esc & (MASK_)) != 0u); \
            if (m) { \
                if (is_esc & (MASK_)) { \
                    u32 off_ = esc_tile_off + __builtin_amdgcn_mbcnt_lo(m, cur); \
                    u32 r_ = is_slc ? (u32)w12z_ld_slc_b8_(r_row, off_) : (u32)w12z_ld_c_b8_(r_row, off_); \
                    (EP_) |= (r_ << (SH_)); \
                } \
                cur += (u32)__builtin_popcount(m); \
            } \
        } while (0)
        W12Z_PM_(m0, ep0,  0u); W12Z_PM_(m1, ep0,  8u);
        W12Z_PM_(m2, ep0, 16u); W12Z_PM_(m3, ep0, 24u);
        W12Z_PM_(m4, ep1,  0u); W12Z_PM_(m5, ep1,  8u);
        W12Z_PM_(m6, ep1, 16u); W12Z_PM_(m7, ep1, 24u);
        #undef W12Z_PM_
    }
    *ep0_p = ep0; *ep1_p = ep1;
}
static inline void w12z_patch_esc8_(
    u32 * ep0_p, u32 * ep1_p, u32 is_esc,
    u32 m0, u32 m1, u32 m2, u32 m3, u32 m4, u32 m5, u32 m6, u32 m7,
    u32 eb_in_reg, u32 eb4, u32 eb_base,
    __amdgpu_buffer_rsrc_t r_row, u32 esc_tile_off)
{
    w12z_patch_esc8_impl_(ep0_p, ep1_p, is_esc, m0, m1, m2, m3, m4, m5, m6, m7,
                          eb_in_reg, eb4, eb_base, r_row, esc_tile_off, 1u);
}

/* ---------- 1) Bit-Exact ZipBF16-3c Decode Helpers (FP32 dot8 & BF16x8 WMMA pack) ---------- */
static inline __attribute__((always_inline)) void w12z_zip3_ex24_ep_impl_(
    u32 ex_raw, u32 pal_lo, u32 pal_hi, u32 w_lo, u32 w_hi, u32 b_sh,
    u32 n_esc, u32 eb_in_reg, u32 eb4, u32 eb_base,
    __amdgpu_buffer_rsrc_t r_row, u32 esc_tile_off,
    u32 * ep0_out, u32 * ep1_out, u32 is_slc)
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
        w12z_patch_esc8_impl_(&ep0, &ep1, is7,
            0x000001u, 0x000008u, 0x000040u, 0x000200u,
            0x001000u, 0x008000u, 0x040000u, 0x200000u,
            eb_in_reg, eb4, eb_base, r_row, esc_tile_off, is_slc);
    }
    *ep0_out = ep0; *ep1_out = ep1;
}
static inline void w12z_zip3_ex24_ep_(
    u32 ex_raw, u32 pal_lo, u32 pal_hi, u32 w_lo, u32 w_hi, u32 b_sh,
    u32 n_esc, u32 eb_in_reg, u32 eb4, u32 eb_base,
    __amdgpu_buffer_rsrc_t r_row, u32 esc_tile_off,
    u32 * ep0_out, u32 * ep1_out)
{
    w12z_zip3_ex24_ep_impl_(ex_raw, pal_lo, pal_hi, w_lo, w_hi, b_sh,
                            n_esc, eb_in_reg, eb4, eb_base, r_row, esc_tile_off, ep0_out, ep1_out, 1u);
}

static inline f32x4 w12z_bf16_unpack4_f32_(u32 s_bytes, u32 ep) {
    u32 p0 = __builtin_amdgcn_perm(0u, s_bytes, 0x00000c0cu);
    u32 p1 = __builtin_amdgcn_perm(0u, s_bytes, 0x01010c0cu);
    u32 p2 = __builtin_amdgcn_perm(0u, s_bytes, 0x02020c0cu);
    u32 p3 = __builtin_amdgcn_perm(0u, s_bytes, 0x03030c0cu);
    u32 f0 = w12z_bfi_exp_(ep << 23, p0);
    u32 f1 = w12z_bfi_exp_(ep << 15, p1);
    u32 f2 = w12z_bfi_exp_(ep <<  7, p2);
    u32 f3 = w12z_bfi_exp_(ep >>  1, p3);
    return (f32x4){u32_as_f32_(f0), u32_as_f32_(f1), u32_as_f32_(f2), u32_as_f32_(f3)};
}

static inline __attribute__((always_inline)) float w12z_zip3_bf16_dot8_(
    u32x2 sm, u32 ex_raw, u32 pal_lo, u32 pal_hi,
    u32 w_lo, u32 w_hi, u32 b_sh,
    u32 n_esc, u32 eb_in_reg, u32 eb4, u32 eb_base,
    __amdgpu_buffer_rsrc_t r_row, u32 esc_tile_off,
    f32x4 ba, f32x4 bb)
{
    u32 ep0, ep1;
    w12z_zip3_ex24_ep_impl_(ex_raw, pal_lo, pal_hi, w_lo, w_hi, b_sh,
                            n_esc, eb_in_reg, eb4, eb_base, r_row, esc_tile_off, &ep0, &ep1, 1u);
    f32x4 wa = w12z_bf16_unpack4_f32_(sm[0], ep0);
    f32x4 wb = w12z_bf16_unpack4_f32_(sm[1], ep1);
    return wa[0]*ba[0] + wa[1]*ba[1] + wa[2]*ba[2] + wa[3]*ba[3]
         + wb[0]*bb[0] + wb[1]*bb[1] + wb[2]*bb[2] + wb[3]*bb[3];
}

static inline __attribute__((always_inline)) float w12z_zip3_bf16_dot8_c_(
    u32x2 sm, u32 ex_raw, u32 pal_lo, u32 pal_hi,
    u32 w_lo, u32 w_hi, u32 b_sh,
    u32 n_esc, u32 eb_in_reg, u32 eb4, u32 eb_base,
    __amdgpu_buffer_rsrc_t r_row, u32 esc_tile_off,
    f32x4 ba, f32x4 bb)
{
    u32 ep0, ep1;
    w12z_zip3_ex24_ep_impl_(ex_raw, pal_lo, pal_hi, w_lo, w_hi, b_sh,
                            n_esc, eb_in_reg, eb4, eb_base, r_row, esc_tile_off, &ep0, &ep1, 0u);
    f32x4 wa = w12z_bf16_unpack4_f32_(sm[0], ep0);
    f32x4 wb = w12z_bf16_unpack4_f32_(sm[1], ep1);
    return wa[0]*ba[0] + wa[1]*ba[1] + wa[2]*ba[2] + wa[3]*ba[3]
         + wb[0]*bb[0] + wb[1]*bb[1] + wb[2]*bb[2] + wb[3]*bb[3];
}

static inline u32x4 w12z_zip3_bf16_unpack8_u16_(
    u32x2 sm, u32 ex_raw, u32 pal_lo, u32 pal_hi,
    u32 w_lo, u32 w_hi, u32 b_sh,
    u32 n_esc, u32 eb_in_reg, u32 eb4, u32 eb_base,
    __amdgpu_buffer_rsrc_t r_row, u32 esc_tile_off)
{
    u32 ep0, ep1;
    w12z_zip3_ex24_ep_impl_(ex_raw, pal_lo, pal_hi, w_lo, w_hi, b_sh,
                            n_esc, eb_in_reg, eb4, eb_base, r_row, esc_tile_off, &ep0, &ep1, 1u);
    u32 s0 = sm[0], s1 = sm[1];
    u32 f0 = w12z_bfi_exp_(ep0 << 23, __builtin_amdgcn_perm(0u, s0, 0x00000c0cu));
    u32 f1 = w12z_bfi_exp_(ep0 << 15, __builtin_amdgcn_perm(0u, s0, 0x01010c0cu));
    u32 f2 = w12z_bfi_exp_(ep0 <<  7, __builtin_amdgcn_perm(0u, s0, 0x02020c0cu));
    u32 f3 = w12z_bfi_exp_(ep0 >>  1, __builtin_amdgcn_perm(0u, s0, 0x03030c0cu));
    u32 f4 = w12z_bfi_exp_(ep1 << 23, __builtin_amdgcn_perm(0u, s1, 0x00000c0cu));
    u32 f5 = w12z_bfi_exp_(ep1 << 15, __builtin_amdgcn_perm(0u, s1, 0x01010c0cu));
    u32 f6 = w12z_bfi_exp_(ep1 <<  7, __builtin_amdgcn_perm(0u, s1, 0x02020c0cu));
    u32 f7 = w12z_bfi_exp_(ep1 >>  1, __builtin_amdgcn_perm(0u, s1, 0x03030c0cu));
    return (u32x4){
        __builtin_amdgcn_perm(f1, f0, 0x07060302u),
        __builtin_amdgcn_perm(f3, f2, 0x07060302u),
        __builtin_amdgcn_perm(f5, f4, 0x07060302u),
        __builtin_amdgcn_perm(f7, f6, 0x07060302u)
    };
}

/* ---------- 2) Bit-Exact ZipF16-3 (448B/tile) & ZipF16-2 (416B/tile) Decode Helpers ---------- */
static inline float w12z_f16x8_dot_(u32 h01, u32 h23, u32 h45, u32 h67, f32x4 ba, f32x4 bb) {
    return fp16_to_f32((u16)h01) * ba[0] + fp16_to_f32((u16)(h01 >> 16)) * ba[1]
         + fp16_to_f32((u16)h23) * ba[2] + fp16_to_f32((u16)(h23 >> 16)) * ba[3]
         + fp16_to_f32((u16)h45) * bb[0] + fp16_to_f32((u16)(h45 >> 16)) * bb[1]
         + fp16_to_f32((u16)h67) * bb[2] + fp16_to_f32((u16)(h67 >> 16)) * bb[3];
}

static inline __attribute__((always_inline)) void w12z_zip3_f16_unpack8_impl_(
    u32x2 mlo8, u32 hi4, u32 mhi2, u32 pal_lo, u32 pal_hi,
    u32 n_esc, u32 eb_in_reg, u32 eb4, u32 eb_base,
    __amdgpu_buffer_rsrc_t r_row, u32 esc_tile_off,
    u32 * h01, u32 * h23, u32 * h45, u32 * h67, u32 is_slc)
{
    u32 sel0 = hi4 & 0x07070707u;
    u32 sel1 = (hi4 >> 4) & 0x07070707u;
    u32 ep0  = __builtin_amdgcn_perm(pal_hi, pal_lo, sel0);
    u32 ep1  = __builtin_amdgcn_perm(pal_hi, pal_lo, sel1);
    if (__builtin_expect(n_esc != 0u, 0)) {
        u32 is7 = hi4 & (hi4 >> 1) & (hi4 >> 2) & 0x11111111u;
        w12z_patch_esc8_impl_(&ep0, &ep1, is7,
            0x00000001u, 0x00000100u, 0x00010000u, 0x01000000u,
            0x00000010u, 0x00001000u, 0x00100000u, 0x10000000u,
            eb_in_reg, eb4, eb_base, r_row, esc_tile_off, is_slc);
    }
    u32 mh0 = (mhi2 & 0x00000303u) | ((mhi2 << 14) & 0x03030000u);
    u32 mh1 = ((mhi2 >> 4) & 0x00000303u) | ((mhi2 << 10) & 0x03030000u);
    u32 hb0 = ep0 | ((hi4 << 4) & 0x80808080u) | mh0;
    u32 hb1 = ep1 | (hi4 & 0x80808080u) | mh1;
    *h01 = __builtin_amdgcn_perm(hb0, mlo8[0], 0x05010400u);
    *h23 = __builtin_amdgcn_perm(hb0, mlo8[0], 0x07030602u);
    *h45 = __builtin_amdgcn_perm(hb1, mlo8[1], 0x05010400u);
    *h67 = __builtin_amdgcn_perm(hb1, mlo8[1], 0x07030602u);
}
static inline __attribute__((always_inline)) void w12z_zip3_f16_unpack8_(
    u32x2 mlo8, u32 hi4, u32 mhi2, u32 pal_lo, u32 pal_hi,
    u32 n_esc, u32 eb_in_reg, u32 eb4, u32 eb_base,
    __amdgpu_buffer_rsrc_t r_row, u32 esc_tile_off,
    u32 * h01, u32 * h23, u32 * h45, u32 * h67)
{
    w12z_zip3_f16_unpack8_impl_(mlo8, hi4, mhi2, pal_lo, pal_hi,
                                n_esc, eb_in_reg, eb4, eb_base, r_row, esc_tile_off,
                                h01, h23, h45, h67, 1u);
}
static inline __attribute__((always_inline)) void w12z_zip3_f16_unpack8_c_(
    u32x2 mlo8, u32 hi4, u32 mhi2, u32 pal_lo, u32 pal_hi,
    u32 n_esc, u32 eb_in_reg, u32 eb4, u32 eb_base,
    __amdgpu_buffer_rsrc_t r_row, u32 esc_tile_off,
    u32 * h01, u32 * h23, u32 * h45, u32 * h67)
{
    w12z_zip3_f16_unpack8_impl_(mlo8, hi4, mhi2, pal_lo, pal_hi,
                                n_esc, eb_in_reg, eb4, eb_base, r_row, esc_tile_off,
                                h01, h23, h45, h67, 0u);
}

static inline void w12z_zip2_f16_unpack8_(
    u32x2 mlo8, u32 em4, u32 sg8, u32 pal2,
    u32 n_esc, u32 eb_in_reg, u32 eb4, u32 eb_base,
    __amdgpu_buffer_rsrc_t r_row, u32 esc_tile_off,
    u32 * h01, u32 * h23, u32 * h45, u32 * h67)
{
    u32 ep0 = __builtin_amdgcn_perm(0u, pal2, em4 & 0x03030303u);
    u32 ep1 = __builtin_amdgcn_perm(0u, pal2, (em4 >> 4) & 0x03030303u);
    if (__builtin_expect(n_esc != 0u, 0)) {
        u32 is3 = em4 & (em4 >> 1) & 0x11111111u;
        w12z_patch_esc8_(&ep0, &ep1, is3,
            0x00000001u, 0x00000100u, 0x00010000u, 0x01000000u,
            0x00000010u, 0x00001000u, 0x00100000u, 0x10000000u,
            eb_in_reg, eb4, eb_base, r_row, esc_tile_off);
    }
    u32 sg0 = (((sg8 & 0x0fu) * 0x00204081u) << 7) & 0x80808080u;
    u32 sg1 = (((sg8 >> 4)    * 0x00204081u) << 7) & 0x80808080u;
    u32 hb0 = ep0 | sg0 | ((em4 >> 2) & 0x03030303u);
    u32 hb1 = ep1 | sg1 | ((em4 >> 6) & 0x03030303u);
    *h01 = __builtin_amdgcn_perm(hb0, mlo8[0], 0x05010400u);
    *h23 = __builtin_amdgcn_perm(hb0, mlo8[0], 0x07030602u);
    *h45 = __builtin_amdgcn_perm(hb1, mlo8[1], 0x05010400u);
    *h67 = __builtin_amdgcn_perm(hb1, mlo8[1], 0x07030602u);
}

/* ---------- 3) Bit-Exact ZipF32-3 (864B/tile) Decode Helper ---------- */
static inline f32x4 w12z_f32_unpack4_(u32 sm_hi, u32 lo01, u32 lo23, u32 ep) {
    u32 p0 = __builtin_amdgcn_perm(sm_hi, lo01, 0x04040100u);
    u32 p1 = __builtin_amdgcn_perm(sm_hi, lo01, 0x05050302u);
    u32 p2 = __builtin_amdgcn_perm(sm_hi, lo23, 0x06060100u);
    u32 p3 = __builtin_amdgcn_perm(sm_hi, lo23, 0x07070302u);
    u32 f0 = w12z_bfi_exp_(ep << 23, p0);
    u32 f1 = w12z_bfi_exp_(ep << 15, p1);
    u32 f2 = w12z_bfi_exp_(ep <<  7, p2);
    u32 f3 = w12z_bfi_exp_(ep >>  1, p3);
    return (f32x4){u32_as_f32_(f0), u32_as_f32_(f1), u32_as_f32_(f2), u32_as_f32_(f3)};
}

static inline __attribute__((always_inline)) void w12z_zip3_f32_unpack8_(
    u32x4 sm_lo, u32x2 sm_hi, u32 ex_raw, u32 pal_lo, u32 pal_hi,
    u32 w_lo, u32 w_hi, u32 b_sh,
    u32 n_esc, u32 eb_in_reg, u32 eb4, u32 eb_base,
    __amdgpu_buffer_rsrc_t r_row, u32 esc_tile_off,
    f32x4 * wa_out, f32x4 * wb_out)
{
    u32 ep0, ep1;
    w12z_zip3_ex24_ep_impl_(ex_raw, pal_lo, pal_hi, w_lo, w_hi, b_sh,
                            n_esc, eb_in_reg, eb4, eb_base, r_row, esc_tile_off, &ep0, &ep1, 1u);
    *wa_out = w12z_f32_unpack4_(sm_hi[0], sm_lo[0], sm_lo[1], ep0);
    *wb_out = w12z_f32_unpack4_(sm_hi[1], sm_lo[2], sm_lo[3], ep1);
}
static inline __attribute__((always_inline)) void w12z_zip3_f32_unpack8_c_(
    u32x4 sm_lo, u32x2 sm_hi, u32 ex_raw, u32 pal_lo, u32 pal_hi,
    u32 w_lo, u32 w_hi, u32 b_sh,
    u32 n_esc, u32 eb_in_reg, u32 eb4, u32 eb_base,
    __amdgpu_buffer_rsrc_t r_row, u32 esc_tile_off,
    f32x4 * wa_out, f32x4 * wb_out)
{
    u32 ep0, ep1;
    w12z_zip3_ex24_ep_impl_(ex_raw, pal_lo, pal_hi, w_lo, w_hi, b_sh,
                            n_esc, eb_in_reg, eb4, eb_base, r_row, esc_tile_off, &ep0, &ep1, 0u);
    *wa_out = w12z_f32_unpack4_(sm_hi[0], sm_lo[0], sm_lo[1], ep0);
    *wb_out = w12z_f32_unpack4_(sm_hi[1], sm_lo[2], sm_lo[3], ep1);
}

/* ---------- 4) Bit-Exact ZipFP8-2 (192B/tile) & ZipFP8-3 (224B/tile) Decode Helpers ---------- */
static inline float w12z_fp8x8_dot_(u32 b03, u32 b47, f32x4 ba, f32x4 bb) {
    return fp16_to_f32((u16)f8_e4m3_to_h16_fast_(b03 & 0xffu)) * ba[0]
         + fp16_to_f32((u16)f8_e4m3_to_h16_fast_((b03 >> 8) & 0xffu)) * ba[1]
         + fp16_to_f32((u16)f8_e4m3_to_h16_fast_((b03 >> 16) & 0xffu)) * ba[2]
         + fp16_to_f32((u16)f8_e4m3_to_h16_fast_(b03 >> 24)) * ba[3]
         + fp16_to_f32((u16)f8_e4m3_to_h16_fast_(b47 & 0xffu)) * bb[0]
         + fp16_to_f32((u16)f8_e4m3_to_h16_fast_((b47 >> 8) & 0xffu)) * bb[1]
         + fp16_to_f32((u16)f8_e4m3_to_h16_fast_((b47 >> 16) & 0xffu)) * bb[2]
         + fp16_to_f32((u16)f8_e4m3_to_h16_fast_(b47 >> 24)) * bb[3];
}

/* 4-bit nibble escape patching for ZipFP8-2 / ZipFP8-3 (256 escapes fit in 1 VGPR eb4!) */
static inline __attribute__((always_inline)) void w12z_patch_esc8_nib4_impl_(
    u32 * ep0_p, u32 * ep1_p, u32 is_esc,
    u32 m0, u32 m1, u32 m2, u32 m3, u32 m4, u32 m5, u32 m6, u32 m7,
    u32 eb_in_reg, u32 eb4, u32 eb_base_nib,
    __amdgpu_buffer_rsrc_t r_row, u32 esc_base, u32 esc_tile_nib, u32 is_slc)
{
    u32 ep0 = *ep0_p, ep1 = *ep1_p;
    if (__builtin_expect(eb_in_reg != 0u, 1)) {
        u32 cur = eb_base_nib;
        u32 m;
        #define W12Z_PR4_(MASK_, EP_, SH_) do { \
            m = (u32)__builtin_amdgcn_ballot_w32((is_esc & (MASK_)) != 0u); \
            if (m) { \
                u32 idx_ = __builtin_amdgcn_mbcnt_lo(m, cur); \
                u32 w_   = (u32)__builtin_amdgcn_ds_bpermute((int)((idx_ & 0xf8u) >> 1), (int)eb4); \
                u32 r_   = ((w_ >> ((idx_ & 7u) << 2)) & 0x0fu) << 3; \
                if (is_esc & (MASK_)) (EP_) |= (r_ << (SH_)); \
                cur += (u32)__builtin_popcount(m); \
            } \
        } while (0)
        W12Z_PR4_(m0, ep0,  0u); W12Z_PR4_(m1, ep0,  8u);
        W12Z_PR4_(m2, ep0, 16u); W12Z_PR4_(m3, ep0, 24u);
        W12Z_PR4_(m4, ep1,  0u); W12Z_PR4_(m5, ep1,  8u);
        W12Z_PR4_(m6, ep1, 16u); W12Z_PR4_(m7, ep1, 24u);
        #undef W12Z_PR4_
    } else {
        u32 cur = 0u;
        u32 m;
        #define W12Z_PM4_(MASK_, EP_, SH_) do { \
            m = (u32)__builtin_amdgcn_ballot_w32((is_esc & (MASK_)) != 0u); \
            if (m) { \
                if (is_esc & (MASK_)) { \
                    u32 ni_ = esc_tile_nib + __builtin_amdgcn_mbcnt_lo(m, cur); \
                    u32 off_ = esc_base + (ni_ >> 1); \
                    u32 by_ = is_slc ? (u32)w12z_ld_slc_b8_(r_row, off_) : (u32)w12z_ld_c_b8_(r_row, off_); \
                    u32 r_  = ((by_ >> ((ni_ & 1u) << 2)) & 0x0fu) << 3; \
                    (EP_) |= (r_ << (SH_)); \
                } \
                cur += (u32)__builtin_popcount(m); \
            } \
        } while (0)
        W12Z_PM4_(m0, ep0,  0u); W12Z_PM4_(m1, ep0,  8u);
        W12Z_PM4_(m2, ep0, 16u); W12Z_PM4_(m3, ep0, 24u);
        W12Z_PM4_(m4, ep1,  0u); W12Z_PM4_(m5, ep1,  8u);
        W12Z_PM4_(m6, ep1, 16u); W12Z_PM4_(m7, ep1, 24u);
        #undef W12Z_PM4_
    }
    *ep0_p = ep0; *ep1_p = ep1;
}
static inline void w12z_patch_esc8_nib4_(
    u32 * ep0_p, u32 * ep1_p, u32 is_esc,
    u32 m0, u32 m1, u32 m2, u32 m3, u32 m4, u32 m5, u32 m6, u32 m7,
    u32 eb_in_reg, u32 eb4, u32 eb_base_nib,
    __amdgpu_buffer_rsrc_t r_row, u32 esc_base, u32 esc_tile_nib)
{
    w12z_patch_esc8_nib4_impl_(ep0_p, ep1_p, is_esc, m0, m1, m2, m3, m4, m5, m6, m7,
                               eb_in_reg, eb4, eb_base_nib, r_row, esc_base, esc_tile_nib, 1u);
}

static inline float w12z_zip2_fp8_dot8_(
    u32 sm4, u32 ex2, u32 pal2,
    u32 n_esc, u32 eb_in_reg, u32 eb4, u32 eb_base_nib,
    __amdgpu_buffer_rsrc_t r_row, u32 esc_base, u32 esc_tile_nib,
    f32x4 ba, f32x4 bb)
{
    u32 sel0 = (ex2 & 0x00000303u) | ((ex2 << 14) & 0x03030000u);
    u32 sel1 = ((ex2 >> 4) & 0x00000303u) | ((ex2 << 10) & 0x03030000u);
    u32 ep0  = __builtin_amdgcn_perm(0u, pal2, sel0);
    u32 ep1  = __builtin_amdgcn_perm(0u, pal2, sel1);
    if (__builtin_expect(n_esc != 0u, 0)) {
        u32 is3 = ex2 & (ex2 >> 1) & 0x5555u;
        w12z_patch_esc8_nib4_(&ep0, &ep1, is3,
            0x0001u, 0x0100u, 0x0004u, 0x0400u,
            0x0010u, 0x1000u, 0x0040u, 0x4000u,
            eb_in_reg, eb4, eb_base_nib, r_row, esc_base, esc_tile_nib);
    }
    u32 b03 = ((sm4 << 4) & 0x80808080u) | ep0 | (sm4 & 0x07070707u);
    u32 b47 = (sm4 & 0x80808080u) | ep1 | ((sm4 >> 4) & 0x07070707u);
    return w12z_fp8x8_dot_(b03, b47, ba, bb);
}

static inline __attribute__((always_inline)) float w12z_zip3_fp8_dot8_impl_(
    u32 sm4, u32 ex_raw, u32 pal_lo, u32 pal_hi,
    u32 w_lo, u32 w_hi, u32 b_sh,
    u32 n_esc, u32 eb_in_reg, u32 eb4, u32 eb_base_nib,
    __amdgpu_buffer_rsrc_t r_row, u32 esc_base, u32 esc_tile_nib,
    f32x4 ba, f32x4 bb, u32 is_slc)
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
        w12z_patch_esc8_nib4_impl_(&ep0, &ep1, is7,
            0x000001u, 0x000008u, 0x000040u, 0x000200u,
            0x001000u, 0x008000u, 0x040000u, 0x200000u,
            eb_in_reg, eb4, eb_base_nib, r_row, esc_base, esc_tile_nib, is_slc);
    }
    u32 b03 = ((sm4 << 4) & 0x80808080u) | ep0 | (sm4 & 0x07070707u);
    u32 b47 = (sm4 & 0x80808080u) | ep1 | ((sm4 >> 4) & 0x07070707u);
    return w12z_fp8x8_dot_(b03, b47, ba, bb);
}
static inline __attribute__((always_inline)) float w12z_zip3_fp8_dot8_(
    u32 sm4, u32 ex_raw, u32 pal_lo, u32 pal_hi,
    u32 w_lo, u32 w_hi, u32 b_sh,
    u32 n_esc, u32 eb_in_reg, u32 eb4, u32 eb_base_nib,
    __amdgpu_buffer_rsrc_t r_row, u32 esc_base, u32 esc_tile_nib,
    f32x4 ba, f32x4 bb)
{
    return w12z_zip3_fp8_dot8_impl_(sm4, ex_raw, pal_lo, pal_hi, w_lo, w_hi, b_sh,
                                    n_esc, eb_in_reg, eb4, eb_base_nib, r_row, esc_base, esc_tile_nib, ba, bb, 1u);
}
static inline __attribute__((always_inline)) float w12z_zip3_fp8_dot8_c_(
    u32 sm4, u32 ex_raw, u32 pal_lo, u32 pal_hi,
    u32 w_lo, u32 w_hi, u32 b_sh,
    u32 n_esc, u32 eb_in_reg, u32 eb4, u32 eb_base_nib,
    __amdgpu_buffer_rsrc_t r_row, u32 esc_base, u32 esc_tile_nib,
    f32x4 ba, f32x4 bb)
{
    return w12z_zip3_fp8_dot8_impl_(sm4, ex_raw, pal_lo, pal_hi, w_lo, w_hi, b_sh,
                                    n_esc, eb_in_reg, eb4, eb_base_nib, r_row, esc_base, esc_tile_nib, ba, bb, 0u);
}

static inline i16x16 w12z_lds_load_i16x16_bk256_(const __attribute__((address_space(3))) u16 * base, u32 r, u32 ks) {
    const u32 sw = (r >> 1) & 7u;
    const u32 c0 = (ks >> 3) ^ sw;
    const u32 c1 = ((ks >> 3) + 1u) ^ sw;
    u32x4 lo = *(const __attribute__((address_space(3))) u32x4 *)(base + r * 256u + c0 * 8u);
    u32x4 hi = *(const __attribute__((address_space(3))) u32x4 *)(base + r * 256u + c1 * 8u);
    union { u32 u[8]; i16x16 v; } res;
    res.u[0]=lo[0]; res.u[1]=lo[1]; res.u[2]=lo[2]; res.u[3]=lo[3];
    res.u[4]=hi[0]; res.u[5]=hi[1]; res.u[6]=hi[2]; res.u[7]=hi[3];
    return res.v;
}
""")

    # -------------------------------------------------------------------------
    # Helper to emit M=1 Zip MatVec triples (sk2_bx64, sk4, r4) with runtime kfd_slc
    # -------------------------------------------------------------------------
    z_mv_params = [
        "const u8 * zbuf", "const u8 * b", "u8 * c", "const float * add_p",
        "u32 n", "u32 k", "u64 row_off_byte", "u32 rel_pad", "u64 c_nb0",
        "u32 kfd_slc"
    ]
    def emit_zip_mv_triple(prefix, core_code_fn, emit_sk4=True):
        def wrap_sk2(core_code):
            return f"""
    __attribute__((address_space(3), aligned(16))) static float lds_r[2];
    const u32 lane = LID_X() & 31u;
    const u32 wid  = uni_u32_(LID_X() >> 5);
    const u32 row  = uni_u32_(WG_X());
    if (row >= n) return;
    const u32 nsteps = k >> 8;
    const u32 mid    = nsteps >> 1;
    const u32 t_beg  = (wid == 0u) ? 0u : mid;
    const u32 t_end  = (wid == 0u) ? mid : nsteps;
{core_code}
    float wsum = warp_sum_dpp_(acc);
    if (lane == 0u) lds_r[wid] = wsum;
    BARRIER();
    if (LID_X() == 0u) {{
        float res = lds_r[0] + lds_r[1];
        w12z_cf32_p ap = (w12z_cf32_p)add_p;
        *(w12z_f32_p)(c + (u64)row * c_nb0) = ap ? (res + ap[row]) : res;
    }}
"""
        out.append(emit_kernel(f"{prefix}_sk2_bx64_slc", z_mv_params,
            _emit_slc_split(wrap_sk2(core_code_fn("slc")), wrap_sk2(core_code_fn("c")), expect_slc=True), occ16_64))
        if emit_sk4:
            def wrap_sk4(core_code):
                return f"""
    __attribute__((address_space(3), aligned(16))) static float lds_r[4];
    const u32 lane = LID_X() & 31u;
    const u32 wid  = uni_u32_(LID_X() >> 5);
    const u32 row  = uni_u32_(WG_X());
    if (row >= n) return;
    const u32 nsteps = k >> 8;
    const u32 t_beg  = (wid * nsteps) >> 2;
    const u32 t_end  = ((wid + 1u) * nsteps) >> 2;
{core_code}
    float wsum = warp_sum_dpp_(acc);
    if (lane == 0u) lds_r[wid] = wsum;
    BARRIER();
    if (LID_X() == 0u) {{
        float res = (lds_r[0] + lds_r[1]) + (lds_r[2] + lds_r[3]);
        w12z_cf32_p ap = (w12z_cf32_p)add_p;
        *(w12z_f32_p)(c + (u64)row * c_nb0) = ap ? (res + ap[row]) : res;
    }}
"""
            out.append(emit_kernel(f"{prefix}_sk4_slc", z_mv_params,
                _emit_slc_split(wrap_sk4(core_code_fn("slc")), wrap_sk4(core_code_fn("c")), expect_slc=True), occ16_128))
        def wrap_r4(core_code):
            return f"""
    const u32 lane = LID_X() & 31u;
    const u32 wid  = uni_u32_(LID_X() >> 5);
    const u32 row  = uni_u32_(WG_X() * 4u + wid);
    if (row >= n) return;
    const u32 nsteps = k >> 8;
    const u32 t_beg  = 0u;
    const u32 t_end  = nsteps;
{core_code}
    float res = warp_sum_dpp_(acc);
    if (lane == 0u) {{
        w12z_cf32_p ap = (w12z_cf32_p)add_p;
        *(w12z_f32_p)(c + (u64)row * c_nb0) = ap ? (res + ap[row]) : res;
    }}
"""
        out.append(emit_kernel(f"{prefix}_r4_slc", z_mv_params,
            _emit_slc_split(wrap_r4(core_code_fn("slc")), wrap_r4(core_code_fn("c")), expect_slc=True), occ16_128))

    # -------------------------------------------------------------------------
    # GROUP 1: ZipF16-3 (fmt=4, 448B/tile) & ZipF16-2 (fmt=5, 416B/tile)
    # -------------------------------------------------------------------------
    def f16_z3_core_fn(mode):
        ld = f"w12z_ld_{mode}"
        up = "w12z_zip3_f16_unpack8_" if mode == "slc" else "w12z_zip3_f16_unpack8_c_"
        return f"""
    u32 pal_lo, pal_hi;
    w12z_pack_pal3_raw_(zbuf, &pal_lo, &pal_hi);
    const u32 roff32 = uni_u32_(((w12z_cu32_p)(zbuf + row_off_byte))[row]);
    const u8 * row_ptr = zbuf + ((u64)roff32 << 5);
    __amdgpu_buffer_rsrc_t r_row = w12z_buf_rsrc_(row_ptr, 0x7fffffffu);
    const u32 rel_base = nsteps * 448u;
    const u32 esc_base = rel_base + rel_pad;
    w12z_cu32_p rel_p32 = (w12z_cu32_p)(row_ptr + rel_base);
    const u32 mlo_off = lane * 8u;
    const u32 hi4_off = 256u + lane * 4u;
    const u32 mhi_off = 384u + lane * 2u;
    w12z_cf32x4_p bv = (w12z_cf32x4_p)b;
    float acc = 0.0f;
    if (t_beg < t_end) {{
        const u32 e_cbeg = w12z_sload_u16_(rel_p32, t_beg);
        const u32 e_cend = w12z_sload_u16_(rel_p32, t_end);
        const u32 e_al   = e_cbeg & ~3u;
        const u32 e_span = e_cend - e_al;
        const u32 eb_ok  = (e_span <= 128u) ? 1u : 0u;
        u32 eb4 = 0u;
        if ((e_cend - e_cbeg) != 0u && eb_ok != 0u) {{
            const u32 nw = (e_span + 3u) >> 2;
            eb4 = {ld}_b32_(r_row, esc_base + e_al + ((lane < nw) ? lane : 0u) * 4u);
        }}
        u32 toff0 = t_beg * 448u;
        u32x2 mlo_c = {ld}_b64_(r_row, toff0 + mlo_off);
        u32   hi4_c = {ld}_b32_(r_row, toff0 + hi4_off);
        u32   mhi_c = (u32){ld}_b16_(r_row, toff0 + mhi_off);
        if (__builtin_expect(e_cend == e_cbeg, 1)) {{
            #pragma clang loop unroll(disable)
            for (u32 t = t_beg; t + 1u < t_end; ++t) {{
                const u32 bi = (t * 32u + lane) * 2u;
                const f32x4 ba = bv[bi];
                const f32x4 bb = bv[bi + 1u];
                __builtin_amdgcn_sched_barrier(0);
                const u32 toff_n = (t + 1u) * 448u;
                const u32x2 mlo_n = {ld}_b64_(r_row, toff_n + mlo_off);
                const u32   hi4_n = {ld}_b32_(r_row, toff_n + hi4_off);
                const u32   mhi_n = (u32){ld}_b16_(r_row, toff_n + mhi_off);
                __builtin_amdgcn_sched_barrier(0);
                u32 h01, h23, h45, h67;
                {up}(mlo_c, hi4_c, mhi_c, pal_lo, pal_hi,
                     0u, 1u, 0u, 0u, r_row, esc_base,
                     &h01, &h23, &h45, &h67);
                acc += w12z_f16x8_dot_(h01, h23, h45, h67, ba, bb);
                mlo_c = mlo_n; hi4_c = hi4_n; mhi_c = mhi_n;
            }}
            {{
                const u32 bi = ((t_end - 1u) * 32u + lane) * 2u;
                const f32x4 ba = bv[bi];
                const f32x4 bb = bv[bi + 1u];
                u32 h01, h23, h45, h67;
                {up}(mlo_c, hi4_c, mhi_c, pal_lo, pal_hi,
                     0u, 1u, 0u, 0u, r_row, esc_base,
                     &h01, &h23, &h45, &h67);
                acc += w12z_f16x8_dot_(h01, h23, h45, h67, ba, bb);
            }}
        }} else {{
            u32 e0_t = e_cbeg;
            #pragma clang loop unroll(disable)
            for (u32 t = t_beg; t + 1u < t_end; ++t) {{
                const u32 bi = (t * 32u + lane) * 2u;
                const f32x4 ba = bv[bi];
                const f32x4 bb = bv[bi + 1u];
                const u32 e1_t = w12z_sload_u16_(rel_p32, t + 1u);
                __builtin_amdgcn_sched_barrier(0);
                const u32 toff_n = (t + 1u) * 448u;
                const u32x2 mlo_n = {ld}_b64_(r_row, toff_n + mlo_off);
                const u32   hi4_n = {ld}_b32_(r_row, toff_n + hi4_off);
                const u32   mhi_n = (u32){ld}_b16_(r_row, toff_n + mhi_off);
                __builtin_amdgcn_sched_barrier(0);
                u32 h01, h23, h45, h67;
                {up}(mlo_c, hi4_c, mhi_c, pal_lo, pal_hi,
                     e1_t - e0_t, eb_ok, eb4, e0_t - e_al, r_row, esc_base + e0_t,
                     &h01, &h23, &h45, &h67);
                acc += w12z_f16x8_dot_(h01, h23, h45, h67, ba, bb);
                mlo_c = mlo_n; hi4_c = hi4_n; mhi_c = mhi_n; e0_t = e1_t;
            }}
            {{
                const u32 bi = ((t_end - 1u) * 32u + lane) * 2u;
                const f32x4 ba = bv[bi];
                const f32x4 bb = bv[bi + 1u];
                u32 h01, h23, h45, h67;
                {up}(mlo_c, hi4_c, mhi_c, pal_lo, pal_hi,
                     e_cend - e0_t, eb_ok, eb4, e0_t - e_al, r_row, esc_base + e0_t,
                     &h01, &h23, &h45, &h67);
                acc += w12z_f16x8_dot_(h01, h23, h45, h67, ba, bb);
            }}
        }}
    }}
"""
    # Emit unified Zip3c Ext M=1 Split-K (fmt=0:F16, 1:F32, 2:FP8) + M=2..4 (fmt=0:F16, 1:F32)
    z_mm_params = [
        "const u8 * zbuf", "const u8 * b", "u8 * c", "const float * add_p",
        "u32 n", "u32 m", "u32 k",
        "u64 row_off_byte", "u32 rel_pad",
        "u64 b_nb1", "u64 c_nb0", "u64 c_nb1", "u32 add_stride_m", "u32 fmt"
    ]
    z_ext_mv_params = [
        "const u8 * zbuf", "const u8 * b", "u8 * c", "const float * scale_a", "const float * add_p",
        "u32 n", "u32 k", "u32 sa_ne0", "u64 row_off_byte", "u32 rel_pad", "u64 c_nb0",
        "u32 kfd_slc", "u32 fmt"
    ]
    def _mk_zip_ext_mm_f16():
        bp_d = "    const u32 m_off_p = uni_u32_(WG_Y() * 4u); const u32 m_rem_p = uni_u32_((m > m_off_p) ? (m - m_off_p) : 0u); const u8 * b_m = b + (u64)uni_u32_(m_off_p < m ? m_off_p : 0u) * b_nb1;\n" + "\n".join(f"    w12z_cf32x4_p bp{i} = (w12z_cf32x4_p)(b_m + (u64)(m_rem_p > {i}u ? {i}u : 0u) * b_nb1); float acc{i} = 0.0f;" for i in range(4))
        ld_b_m4 = "\n".join(f"        f32x4 ba{i}_ = bp{i}[bi], bb{i}_ = bp{i}[bi + 1u];" for i in range(4))
        fma_f16 = "\n".join(f"        acc{i} += w12z_f16x8_dot_(h01, h23, h45, h67, ba{i}_, bb{i}_);" for i in range(4))
        epi_m = "\n".join(
            f"    {{ float s_ = warp_sum_dpp_(acc{i}); const u32 m_off = uni_u32_(WG_Y() * 4u); if (lane == 0u && (m_off + {i}u) < m) {{ "
            f"w12z_cf32_p ap_ = (w12z_cf32_p)add_p; "
            f"*(w12z_f32_p)(c + (u64)row * c_nb0 + (u64)(m_off + {i}u) * c_nb1) = ap_ ? (s_ + ap_[(u64)(m_off + {i}u) * add_stride_m + row]) : s_; }} }}"
            for i in range(4)
        )
        return f"""
    const u32 lane = LID_X() & 31u;
    const u32 wid  = uni_u32_(LID_X() >> 5);
    const u32 row  = uni_u32_(WG_X() * 4u + wid);
    if (row >= n) return;
{bp_d}
    u32 pal_lo, pal_hi;
    w12z_pack_pal3_raw_(zbuf, &pal_lo, &pal_hi);
    const u32 nsteps = k >> 8;
    const u32 roff32 = uni_u32_(((w12z_cu32_p)(zbuf + row_off_byte))[row]);
    const u8 * row_ptr = zbuf + ((u64)roff32 << 5);
    __amdgpu_buffer_rsrc_t r_row = w12z_buf_rsrc_(row_ptr, 0x7fffffffu);
    const u32 rel_base = nsteps * 448u, esc_base = rel_base + rel_pad;
    w12z_cu32_p rel_p32 = (w12z_cu32_p)(row_ptr + rel_base);
    const u32 mlo_off = lane * 8u, hi4_off = 256u + lane * 4u, mhi_off = 384u + lane * 2u;
    if (nsteps > 0u) {{
        const u32 e_cend = w12z_sload_u16_(rel_p32, nsteps);
        const u32 eb_ok  = (e_cend <= 128u) ? 1u : 0u;
        u32 eb4 = 0u;
        if (e_cend != 0u && eb_ok) {{
            const u32 nw = (e_cend + 3u) >> 2;
            eb4 = w12z_ld_slc_b32_(r_row, esc_base + ((lane < nw) ? lane : 0u) * 4u);
        }}
        u32x2 mlo_c = w12z_ld_slc_b64_(r_row, mlo_off);
        u32   hi4_c = w12z_ld_slc_b32_(r_row, hi4_off);
        u32   mhi_c = (u32)w12z_ld_slc_b16_(r_row, mhi_off);
        if (__builtin_expect(e_cend == 0u, 1)) {{
            #pragma clang loop unroll(disable)
            for (u32 t = 0u; t + 1u < nsteps; ++t) {{
                const u32 bi = (t * 32u + lane) * 2u;
{ld_b_m4}
                __builtin_amdgcn_sched_barrier(0);
                const u32 toff_n = (t + 1u) * 448u;
                const u32x2 mlo_n = w12z_ld_slc_b64_(r_row, toff_n + mlo_off);
                const u32   hi4_n = w12z_ld_slc_b32_(r_row, toff_n + hi4_off);
                const u32   mhi_n = (u32)w12z_ld_slc_b16_(r_row, toff_n + mhi_off);
                __builtin_amdgcn_sched_barrier(0);
                u32 h01, h23, h45, h67;
                w12z_zip3_f16_unpack8_(mlo_c, hi4_c, mhi_c, pal_lo, pal_hi,
                                       0u, 1u, 0u, 0u, r_row, esc_base,
                                       &h01, &h23, &h45, &h67);
{fma_f16}
                mlo_c = mlo_n; hi4_c = hi4_n; mhi_c = mhi_n;
            }}
            {{
                const u32 bi = ((nsteps - 1u) * 32u + lane) * 2u;
{ld_b_m4}
                u32 h01, h23, h45, h67;
                w12z_zip3_f16_unpack8_(mlo_c, hi4_c, mhi_c, pal_lo, pal_hi,
                                       0u, 1u, 0u, 0u, r_row, esc_base,
                                       &h01, &h23, &h45, &h67);
{fma_f16}
            }}
        }} else {{
            u32 e0_t = 0u;
            #pragma clang loop unroll(disable)
            for (u32 t = 0u; t + 1u < nsteps; ++t) {{
                const u32 bi = (t * 32u + lane) * 2u;
{ld_b_m4}
                const u32 e1_t = w12z_sload_u16_(rel_p32, t + 1u);
                __builtin_amdgcn_sched_barrier(0);
                const u32 toff_n = (t + 1u) * 448u;
                const u32x2 mlo_n = w12z_ld_slc_b64_(r_row, toff_n + mlo_off);
                const u32   hi4_n = w12z_ld_slc_b32_(r_row, toff_n + hi4_off);
                const u32   mhi_n = (u32)w12z_ld_slc_b16_(r_row, toff_n + mhi_off);
                __builtin_amdgcn_sched_barrier(0);
                u32 h01, h23, h45, h67;
                w12z_zip3_f16_unpack8_(mlo_c, hi4_c, mhi_c, pal_lo, pal_hi,
                                       e1_t - e0_t, eb_ok, eb4, e0_t, r_row, esc_base + e0_t,
                                       &h01, &h23, &h45, &h67);
{fma_f16}
                mlo_c = mlo_n; hi4_c = hi4_n; mhi_c = mhi_n; e0_t = e1_t;
            }}
            {{
                const u32 bi = ((nsteps - 1u) * 32u + lane) * 2u;
{ld_b_m4}
                u32 h01, h23, h45, h67;
                w12z_zip3_f16_unpack8_(mlo_c, hi4_c, mhi_c, pal_lo, pal_hi,
                                       e_cend - e0_t, eb_ok, eb4, e0_t, r_row, esc_base + e0_t,
                                       &h01, &h23, &h45, &h67);
{fma_f16}
            }}
        }}
    }}
{epi_m}
"""

    # -------------------------------------------------------------------------
    # GROUP 2: 3D MoE ZipBF16-3c (fmt=13) — M=1, M=2..8, Fused SwiGLU, Down+WSum, WMMA Prefill
    # -------------------------------------------------------------------------
    bf16_z3_core = r"""
    u32 pal_lo, pal_hi;
    w12z_pack_pal3_sh23_(zbuf, &pal_lo, &pal_hi);
    const u32 roff32 = uni_u32_(((w12z_cu32_p)(zbuf + row_off_byte))[row]);
    const u8 * row_ptr = zbuf + ((u64)roff32 << 5);
    __amdgpu_buffer_rsrc_t r_row = w12z_buf_rsrc_(row_ptr, 0x7fffffffu);
    const u32 rel_base = nsteps * 352u;
    const u32 esc_base = rel_base + rel_pad;
    w12z_cu32_p rel_p32 = (w12z_cu32_p)(row_ptr + rel_base);
    const u32 w_lo  = ((lane * 3u) >> 2) * 4u;
    const u32 w_hi  = (w_lo < 92u) ? (w_lo + 4u) : 92u;
    const u32 b_sh  = ((lane * 3u) & 3u) * 8u;
    const u32 sm_off = lane * 8u;
    const u32 ex_off = (lane < 24u) ? (256u + lane * 4u) : 256u;
    w12z_cf32x4_p bv = (w12z_cf32x4_p)b;
    float acc = 0.0f;
    if (t_beg < t_end) {
        const u32 e_cbeg = w12z_sload_u16_(rel_p32, t_beg);
        const u32 e_cend = w12z_sload_u16_(rel_p32, t_end);
        const u32 e_al   = e_cbeg & ~3u;
        const u32 e_span = e_cend - e_al;
        const u32 eb_ok  = (e_span <= 128u) ? 1u : 0u;
        u32 eb4 = 0u;
        if ((e_cend - e_cbeg) != 0u && eb_ok != 0u) {
            const u32 nw = (e_span + 3u) >> 2;
            eb4 = w12z_ld_slc_b32_(r_row, esc_base + e_al + ((lane < nw) ? lane : 0u) * 4u);
        }
        u32 toff0 = t_beg * 352u;
        u32x2 sm_c = w12z_ld_slc_b64_(r_row, toff0 + sm_off);
        u32   ex_c = w12z_ld_slc_b32_(r_row, toff0 + ex_off);
        u32x2 sm_n = {0u, 0u}; u32 ex_n = 0u;
        if (t_beg + 1u < t_end) {
            u32 toff1 = (t_beg + 1u) * 352u;
            sm_n = w12z_ld_slc_b64_(r_row, toff1 + sm_off);
            ex_n = w12z_ld_slc_b32_(r_row, toff1 + ex_off);
        }
        u32 e0_t = e_cbeg;
        #pragma clang loop unroll(disable)
        for (u32 t = t_beg; t < t_end; ++t) {
            const u32 bi = (t * 32u + lane) * 2u;
            const f32x4 ba = bv[bi], bb = bv[bi + 1u];
            u32x2 sm_nn = {0u, 0u}; u32 ex_nn = 0u;
            if (t + 2u < t_end) {
                u32 toff_nn = (t + 2u) * 352u;
                sm_nn = w12z_ld_slc_b64_(r_row, toff_nn + sm_off);
                ex_nn = w12z_ld_slc_b32_(r_row, toff_nn + ex_off);
            }
            const u32 e1_t = w12z_sload_u16_(rel_p32, t + 1u);
            acc += w12z_zip3_bf16_dot8_(sm_c, ex_c, pal_lo, pal_hi, w_lo, w_hi, b_sh,
                                        e1_t - e0_t, eb_ok, eb4, e0_t - e_al, r_row, esc_base + e0_t, ba, bb);
            sm_c = sm_n; ex_c = ex_n; sm_n = sm_nn; ex_n = ex_nn; e0_t = e1_t;
        }
    }
"""
    # Standalone M=1 ZipBF16-3c (used by F32 zero-low16 Tier 3A fmt=6, self-contained!)
    # k_zip3c_mv_bf16_{sk2_bx64,sk4,r4}_slc (3 kernels) unified into k_mv{1,_sk2_bx64,_sk}_zip3c_bf16_slc

    # 2A) Standalone 3D MoE MUL_MAT_ID (M=1 / small n_tokens)
    # -------------------------------------------------------------------------
    # GROUP 3: ZipF32 (Tier 3A raw BF16 fallback fmt=7 + Tier 3B General ZipF32-3 fmt=8)
    # -------------------------------------------------------------------------
    raw_bf16_params = [
        "const u8 * a", "const u8 * b", "u8 * c", "const float * add_p",
        "u32 n", "u32 k", "u64 a_nb1", "u64 c_nb0"
    ]
    raw_bf16_loop = r"""
    __amdgpu_buffer_rsrc_t r_a = w12z_buf_rsrc_(a + (u64)row * a_nb1, k * 2u);
    w12z_cf32x4_p bv = (w12z_cf32x4_p)b;
    float acc = 0.0f;
    if (t_beg < t_end) {
        u32x4 w_c = w12z_ld_slc_b128_(r_a, (t_beg * 32u + lane) * 16u);
        #pragma clang loop unroll(disable)
        for (u32 t = t_beg; t < t_end; ++t) {
            u32 bi = (t * 32u + lane) * 2u;
            f32x4 ba = bv[bi], bb = bv[bi + 1u];
            u32x4 w_n = (t + 1u < t_end) ? w12z_ld_slc_b128_(r_a, ((t + 1u) * 32u + lane) * 16u) : (u32x4){0u,0u,0u,0u};
            acc += bf16_to_f32((u16)w_c[0])*ba[0] + bf16_to_f32((u16)(w_c[0]>>16))*ba[1]
                 + bf16_to_f32((u16)w_c[1])*ba[2] + bf16_to_f32((u16)(w_c[1]>>16))*ba[3]
                 + bf16_to_f32((u16)w_c[2])*bb[0] + bf16_to_f32((u16)(w_c[2]>>16))*bb[1]
                 + bf16_to_f32((u16)w_c[3])*bb[2] + bf16_to_f32((u16)(w_c[3]>>16))*bb[3];
            w_c = w_n;
        }
    }
"""
    # k_zip_raw_bf16_* (2 kernels) removed

    # General True-F32 ZipF32-3 (fmt=8, 864B/tile = 512B sm_lo16 + 256B sm_hi8 + 96B ex3)
    def f32_z3_core_fn(mode):
        ld = f"w12z_ld_{mode}"
        up = "w12z_zip3_f32_unpack8_" if mode == "slc" else "w12z_zip3_f32_unpack8_c_"
        return f"""
    u32 pal_lo, pal_hi;
    w12z_pack_pal3_sh23_(zbuf, &pal_lo, &pal_hi);
    const u32 roff32 = uni_u32_(((w12z_cu32_p)(zbuf + row_off_byte))[row]);
    const u8 * row_ptr = zbuf + ((u64)roff32 << 5);
    __amdgpu_buffer_rsrc_t r_row = w12z_buf_rsrc_(row_ptr, 0x7fffffffu);
    const u32 rel_base = nsteps * 864u;
    const u32 esc_base = rel_base + rel_pad;
    w12z_cu32_p rel_p32 = (w12z_cu32_p)(row_ptr + rel_base);
    const u32 w_lo = ((lane * 3u) >> 2) * 4u, w_hi = (w_lo < 92u) ? (w_lo + 4u) : 92u;
    const u32 b_sh = ((lane * 3u) & 3u) * 8u;
    const u32 lo_off = lane * 16u;
    const u32 hi_off = 512u + lane * 8u;
    const u32 ex_off = (lane < 24u) ? (768u + lane * 4u) : 768u;
    w12z_cf32x4_p bv = (w12z_cf32x4_p)b;
    float acc = 0.0f;
    if (t_beg < t_end) {{
        const u32 e_cbeg = w12z_sload_u16_(rel_p32, t_beg);
        const u32 e_cend = w12z_sload_u16_(rel_p32, t_end);
        const u32 e_al   = e_cbeg & ~3u;
        const u32 e_span = e_cend - e_al;
        const u32 eb_ok  = (e_span <= 128u) ? 1u : 0u;
        u32 eb4 = 0u;
        if ((e_cend - e_cbeg) != 0u && eb_ok != 0u) {{
            const u32 nw = (e_span + 3u) >> 2;
            eb4 = {ld}_b32_(r_row, esc_base + e_al + ((lane < nw) ? lane : 0u) * 4u);
        }}
        u32 toff0 = t_beg * 864u;
        u32x4 lo_c = {ld}_b128_(r_row, toff0 + lo_off);
        u32x2 hi_c = {ld}_b64_(r_row, toff0 + hi_off);
        u32   ex_c = {ld}_b32_(r_row, toff0 + ex_off);
        if (__builtin_expect(e_cend == e_cbeg, 1)) {{
            #pragma clang loop unroll(disable)
            for (u32 t = t_beg; t + 1u < t_end; ++t) {{
                const u32 bi = (t * 32u + lane) * 2u;
                const f32x4 ba = bv[bi], bb = bv[bi + 1u];
                __builtin_amdgcn_sched_barrier(0);
                const u32 toff_n = (t + 1u) * 864u;
                const u32x4 lo_n = {ld}_b128_(r_row, toff_n + lo_off);
                const u32x2 hi_n = {ld}_b64_(r_row, toff_n + hi_off);
                const u32   ex_n = {ld}_b32_(r_row, toff_n + ex_off);
                __builtin_amdgcn_sched_barrier(0);
                f32x4 wa, wb;
                {up}(lo_c, hi_c, ex_c, pal_lo, pal_hi, w_lo, w_hi, b_sh,
                     0u, 1u, 0u, 0u, r_row, esc_base, &wa, &wb);
                acc += wa[0]*ba[0] + wa[1]*ba[1] + wa[2]*ba[2] + wa[3]*ba[3]
                     + wb[0]*bb[0] + wb[1]*bb[1] + wb[2]*bb[2] + wb[3]*bb[3];
                lo_c = lo_n; hi_c = hi_n; ex_c = ex_n;
            }}
            {{
                const u32 bi = ((t_end - 1u) * 32u + lane) * 2u;
                const f32x4 ba = bv[bi], bb = bv[bi + 1u];
                f32x4 wa, wb;
                {up}(lo_c, hi_c, ex_c, pal_lo, pal_hi, w_lo, w_hi, b_sh,
                     0u, 1u, 0u, 0u, r_row, esc_base, &wa, &wb);
                acc += wa[0]*ba[0] + wa[1]*ba[1] + wa[2]*ba[2] + wa[3]*ba[3]
                     + wb[0]*bb[0] + wb[1]*bb[1] + wb[2]*bb[2] + wb[3]*bb[3];
            }}
        }} else {{
            u32 e0_t = e_cbeg;
            #pragma clang loop unroll(disable)
            for (u32 t = t_beg; t + 1u < t_end; ++t) {{
                const u32 bi = (t * 32u + lane) * 2u;
                const f32x4 ba = bv[bi], bb = bv[bi + 1u];
                const u32 e1_t = w12z_sload_u16_(rel_p32, t + 1u);
                __builtin_amdgcn_sched_barrier(0);
                const u32 toff_n = (t + 1u) * 864u;
                const u32x4 lo_n = {ld}_b128_(r_row, toff_n + lo_off);
                const u32x2 hi_n = {ld}_b64_(r_row, toff_n + hi_off);
                const u32   ex_n = {ld}_b32_(r_row, toff_n + ex_off);
                __builtin_amdgcn_sched_barrier(0);
                f32x4 wa, wb;
                {up}(lo_c, hi_c, ex_c, pal_lo, pal_hi, w_lo, w_hi, b_sh,
                     e1_t - e0_t, eb_ok, eb4, e0_t - e_al, r_row, esc_base + e0_t, &wa, &wb);
                acc += wa[0]*ba[0] + wa[1]*ba[1] + wa[2]*ba[2] + wa[3]*ba[3]
                     + wb[0]*bb[0] + wb[1]*bb[1] + wb[2]*bb[2] + wb[3]*bb[3];
                lo_c = lo_n; hi_c = hi_n; ex_c = ex_n; e0_t = e1_t;
            }}
            {{
                const u32 bi = ((t_end - 1u) * 32u + lane) * 2u;
                const f32x4 ba = bv[bi], bb = bv[bi + 1u];
                f32x4 wa, wb;
                {up}(lo_c, hi_c, ex_c, pal_lo, pal_hi, w_lo, w_hi, b_sh,
                     e_cend - e0_t, eb_ok, eb4, e0_t - e_al, r_row, esc_base + e0_t, &wa, &wb);
                acc += wa[0]*ba[0] + wa[1]*ba[1] + wa[2]*ba[2] + wa[3]*ba[3]
                     + wb[0]*bb[0] + wb[1]*bb[1] + wb[2]*bb[2] + wb[3]*bb[3];
            }}
        }}
    }}
"""
    def _mk_zip_ext_mm_f32():
        bp_d = "    const u32 m_off_p = uni_u32_(WG_Y() * 4u); const u32 m_rem_p = uni_u32_((m > m_off_p) ? (m - m_off_p) : 0u); const u8 * b_m = b + (u64)uni_u32_(m_off_p < m ? m_off_p : 0u) * b_nb1;\n" + "\n".join(f"    w12z_cf32x4_p bp{i} = (w12z_cf32x4_p)(b_m + (u64)(m_rem_p > {i}u ? {i}u : 0u) * b_nb1); float acc{i} = 0.0f;" for i in range(4))
        ld_b_m4 = "\n".join(f"            f32x4 ba{i}_ = bp{i}[bi], bb{i}_ = bp{i}[bi + 1u];" for i in range(4))
        fma_f32 = "\n".join(
            f"            acc{i} += wa[0]*ba{i}_[0]+wa[1]*ba{i}_[1]+wa[2]*ba{i}_[2]+wa[3]*ba{i}_[3]+wb[0]*bb{i}_[0]+wb[1]*bb{i}_[1]+wb[2]*bb{i}_[2]+wb[3]*bb{i}_[3];"
            for i in range(4)
        )
        epi_m = "\n".join(
            f"    {{ float s_ = warp_sum_dpp_(acc{i}); const u32 m_off = uni_u32_(WG_Y() * 4u); if (lane == 0u && (m_off + {i}u) < m) {{ "
            f"w12z_cf32_p ap_ = (w12z_cf32_p)add_p; "
            f"*(w12z_f32_p)(c + (u64)row * c_nb0 + (u64)(m_off + {i}u) * c_nb1) = ap_ ? (s_ + ap_[(u64)(m_off + {i}u) * add_stride_m + row]) : s_; }} }}"
            for i in range(4)
        )
        return f"""
    const u32 lane = LID_X() & 31u, wid = uni_u32_(LID_X() >> 5);
    const u32 row  = uni_u32_(WG_X() * 4u + wid);
    if (row >= n) return;
{bp_d}
    u32 pal_lo, pal_hi;
    w12z_pack_pal3_sh23_(zbuf, &pal_lo, &pal_hi);
    const u32 nsteps = k >> 8;
    const u32 roff32 = uni_u32_(((w12z_cu32_p)(zbuf + row_off_byte))[row]);
    const u8 * row_ptr = zbuf + ((u64)roff32 << 5);
    __amdgpu_buffer_rsrc_t r_row = w12z_buf_rsrc_(row_ptr, 0x7fffffffu);
    const u32 rel_base = nsteps * 864u, esc_base = rel_base + rel_pad;
    w12z_cu32_p rel_p32 = (w12z_cu32_p)(row_ptr + rel_base);
    const u32 w_lo = ((lane * 3u) >> 2) * 4u, w_hi = (w_lo < 92u) ? (w_lo + 4u) : 92u;
    const u32 b_sh = ((lane * 3u) & 3u) * 8u;
    const u32 lo_off = lane * 16u, hi_off = 512u + lane * 8u, ex_off = (lane < 24u) ? (768u + lane * 4u) : 768u;
    if (nsteps > 0u) {{
        const u32 e_cend = w12z_sload_u16_(rel_p32, nsteps);
        const u32 eb_ok  = (e_cend <= 128u) ? 1u : 0u;
        u32 eb4 = 0u;
        if (e_cend != 0u && eb_ok) {{
            const u32 nw = (e_cend + 3u) >> 2;
            eb4 = w12z_ld_slc_b32_(r_row, esc_base + ((lane < nw) ? lane : 0u) * 4u);
        }}
        u32x4 lo_c = w12z_ld_slc_b128_(r_row, lo_off);
        u32x2 hi_c = w12z_ld_slc_b64_(r_row, hi_off);
        u32   ex_c = w12z_ld_slc_b32_(r_row, ex_off);
        if (__builtin_expect(e_cend == 0u, 1)) {{
            #pragma clang loop unroll(disable)
            for (u32 t = 0u; t + 1u < nsteps; ++t) {{
                const u32 bi = (t * 32u + lane) * 2u;
{ld_b_m4}
                __builtin_amdgcn_sched_barrier(0);
                const u32 toff_n = (t + 1u) * 864u;
                const u32x4 lo_n = w12z_ld_slc_b128_(r_row, toff_n + lo_off);
                const u32x2 hi_n = w12z_ld_slc_b64_(r_row, toff_n + hi_off);
                const u32   ex_n = w12z_ld_slc_b32_(r_row, toff_n + ex_off);
                __builtin_amdgcn_sched_barrier(0);
                f32x4 wa, wb;
                w12z_zip3_f32_unpack8_(lo_c, hi_c, ex_c, pal_lo, pal_hi, w_lo, w_hi, b_sh,
                                       0u, 1u, 0u, 0u, r_row, esc_base, &wa, &wb);
{fma_f32}
                lo_c = lo_n; hi_c = hi_n; ex_c = ex_n;
            }}
            {{
                const u32 bi = ((nsteps - 1u) * 32u + lane) * 2u;
{ld_b_m4}
                f32x4 wa, wb;
                w12z_zip3_f32_unpack8_(lo_c, hi_c, ex_c, pal_lo, pal_hi, w_lo, w_hi, b_sh,
                                       0u, 1u, 0u, 0u, r_row, esc_base, &wa, &wb);
{fma_f32}
            }}
        }} else {{
            u32 e0_t = 0u;
            #pragma clang loop unroll(disable)
            for (u32 t = 0u; t + 1u < nsteps; ++t) {{
                const u32 bi = (t * 32u + lane) * 2u;
{ld_b_m4}
                const u32 e1_t = w12z_sload_u16_(rel_p32, t + 1u);
                __builtin_amdgcn_sched_barrier(0);
                const u32 toff_n = (t + 1u) * 864u;
                const u32x4 lo_n = w12z_ld_slc_b128_(r_row, toff_n + lo_off);
                const u32x2 hi_n = w12z_ld_slc_b64_(r_row, toff_n + hi_off);
                const u32   ex_n = w12z_ld_slc_b32_(r_row, toff_n + ex_off);
                __builtin_amdgcn_sched_barrier(0);
                f32x4 wa, wb;
                w12z_zip3_f32_unpack8_(lo_c, hi_c, ex_c, pal_lo, pal_hi, w_lo, w_hi, b_sh,
                                       e1_t - e0_t, eb_ok, eb4, e0_t, r_row, esc_base + e0_t, &wa, &wb);
{fma_f32}
                lo_c = lo_n; hi_c = hi_n; ex_c = ex_n; e0_t = e1_t;
            }}
            {{
                const u32 bi = ((nsteps - 1u) * 32u + lane) * 2u;
{ld_b_m4}
                f32x4 wa, wb;
                w12z_zip3_f32_unpack8_(lo_c, hi_c, ex_c, pal_lo, pal_hi, w_lo, w_hi, b_sh,
                                       e_cend - e0_t, eb_ok, eb4, e0_t, r_row, esc_base + e0_t, &wa, &wb);
{fma_f32}
            }}
        }}
    }}
{epi_m}
"""
    out.append(emit_kernel("k_zip3c_mm_r4_ext_m4_slc", z_mm_params, f"""
    if (uni_u32_(fmt) == 0u) {{
{_mk_zip_ext_mm_f16()}
    }} else {{
{_mk_zip_ext_mm_f32()}
    }}
""", occ16_128))

    # -------------------------------------------------------------------------
    # GROUP 4: ZipFP8-2 (fmt=9, 192B/tile), ZipFP8-3 (fmt=10, 224B/tile), & Raw FP8 SLC M=1
    # -------------------------------------------------------------------------
    fp8_z_params = [
        "const u8 * zbuf", "const u8 * b", "u8 * c", "const float * scale_a", "const float * add_p",
        "u32 n", "u32 k", "u32 sa_ne0", "u64 row_off_byte", "u32 rel_pad", "u64 c_nb0",
        "u32 kfd_slc"
    ]
    fp8_epi_sk2 = r"""
    float wsum = warp_sum_dpp_(acc);
    if (lane == 0u) lds_r[wid] = wsum;
    BARRIER();
    if (LID_X() == 0u) {
        float res = lds_r[0] + lds_r[1];
        w12z_cf32_p sp = (w12z_cf32_p)scale_a;
        if (sp) res *= (sa_ne0 > 1u) ? sp[row] : sp[0];
        w12z_cf32_p ap = (w12z_cf32_p)add_p;
        *(w12z_f32_p)(c + (u64)row * c_nb0) = ap ? (res + ap[row]) : res;
    }
"""
    fp8_epi_r4 = r"""
    float res = warp_sum_dpp_(acc);
    if (lane == 0u) {
        w12z_cf32_p sp = (w12z_cf32_p)scale_a;
        if (sp) res *= (sa_ne0 > 1u) ? sp[row] : sp[0];
        w12z_cf32_p ap = (w12z_cf32_p)add_p;
        *(w12z_f32_p)(c + (u64)row * c_nb0) = ap ? (res + ap[row]) : res;
    }
"""
    def fp8_z3_core_fn(mode):
        ld = f"w12z_ld_{mode}"
        dot = "w12z_zip3_fp8_dot8_" if mode == "slc" else "w12z_zip3_fp8_dot8_c_"
        return f"""
    u32 pal_lo, pal_hi;
    w12z_pack_pal3_raw_(zbuf, &pal_lo, &pal_hi);
    const u32 roff32 = uni_u32_(((w12z_cu32_p)(zbuf + row_off_byte))[row]);
    const u8 * row_ptr = zbuf + ((u64)roff32 << 5);
    __amdgpu_buffer_rsrc_t r_row = w12z_buf_rsrc_(row_ptr, 0x7fffffffu);
    const u32 rel_base = nsteps * 224u, esc_base = rel_base + rel_pad;
    w12z_cu32_p rel_p32 = (w12z_cu32_p)(row_ptr + rel_base);
    const u32 w_lo = ((lane * 3u) >> 2) * 4u, w_hi = (w_lo < 92u) ? (w_lo + 4u) : 92u;
    const u32 b_sh = ((lane * 3u) & 3u) * 8u;
    const u32 sm_off = lane * 4u, ex_off = (lane < 24u) ? (128u + lane * 4u) : 128u;
    w12z_cf32x4_p bv = (w12z_cf32x4_p)b;
    float acc = 0.0f;
    if (t_beg < t_end) {{
        const u32 e_cbeg = w12z_sload_u16_(rel_p32, t_beg);
        const u32 e_cend = w12z_sload_u16_(rel_p32, t_end);
        const u32 e_al_nib = e_cbeg & ~7u;
        const u32 e_span_nib = e_cend - e_al_nib;
        const u32 eb_ok  = (e_span_nib <= 256u) ? 1u : 0u;
        u32 eb4 = 0u;
        if ((e_cend - e_cbeg) != 0u && eb_ok) {{
            const u32 e_span_by = (e_span_nib + 1u) >> 1;
            const u32 nw = (e_span_by + 3u) >> 2;
            eb4 = {ld}_b32_(r_row, esc_base + (e_al_nib >> 1) + ((lane < nw) ? lane : 0u) * 4u);
        }}
        u32 toff0 = t_beg * 224u;
        u32 sm_c = {ld}_b32_(r_row, toff0 + sm_off);
        u32 ex_c = {ld}_b32_(r_row, toff0 + ex_off);
        if (__builtin_expect(e_cend == e_cbeg, 1)) {{
            #pragma clang loop unroll(disable)
            for (u32 t = t_beg; t + 1u < t_end; ++t) {{
                const u32 bi = (t * 32u + lane) * 2u;
                const f32x4 ba = bv[bi], bb = bv[bi + 1u];
                __builtin_amdgcn_sched_barrier(0);
                const u32 toff_n = (t + 1u) * 224u;
                const u32 sm_n = {ld}_b32_(r_row, toff_n + sm_off);
                const u32 ex_n = {ld}_b32_(r_row, toff_n + ex_off);
                __builtin_amdgcn_sched_barrier(0);
                acc += {dot}(sm_c, ex_c, pal_lo, pal_hi, w_lo, w_hi, b_sh,
                             0u, 1u, 0u, 0u, r_row, esc_base, 0u, ba, bb);
                sm_c = sm_n; ex_c = ex_n;
            }}
            {{
                const u32 bi = ((t_end - 1u) * 32u + lane) * 2u;
                const f32x4 ba = bv[bi], bb = bv[bi + 1u];
                acc += {dot}(sm_c, ex_c, pal_lo, pal_hi, w_lo, w_hi, b_sh,
                             0u, 1u, 0u, 0u, r_row, esc_base, 0u, ba, bb);
            }}
        }} else {{
            u32 e0_t = e_cbeg;
            #pragma clang loop unroll(disable)
            for (u32 t = t_beg; t + 1u < t_end; ++t) {{
                const u32 bi = (t * 32u + lane) * 2u;
                const f32x4 ba = bv[bi], bb = bv[bi + 1u];
                const u32 e1_t = w12z_sload_u16_(rel_p32, t + 1u);
                __builtin_amdgcn_sched_barrier(0);
                const u32 toff_n = (t + 1u) * 224u;
                const u32 sm_n = {ld}_b32_(r_row, toff_n + sm_off);
                const u32 ex_n = {ld}_b32_(r_row, toff_n + ex_off);
                __builtin_amdgcn_sched_barrier(0);
                acc += {dot}(sm_c, ex_c, pal_lo, pal_hi, w_lo, w_hi, b_sh,
                             e1_t - e0_t, eb_ok, eb4, e0_t - e_al_nib, r_row, esc_base, e0_t, ba, bb);
                sm_c = sm_n; ex_c = ex_n; e0_t = e1_t;
            }}
            {{
                const u32 bi = ((t_end - 1u) * 32u + lane) * 2u;
                const f32x4 ba = bv[bi], bb = bv[bi + 1u];
                acc += {dot}(sm_c, ex_c, pal_lo, pal_hi, w_lo, w_hi, b_sh,
                             e_cend - e0_t, eb_ok, eb4, e0_t - e_al_nib, r_row, esc_base, e0_t, ba, bb);
            }}
        }}
    }}
"""
    def _wrap_ext_mv_sk4(mode):
        return f"""
    __attribute__((address_space(3), aligned(16))) static float lds_r[4];
    const u32 lane = LID_X() & 31u;
    const u32 wid  = uni_u32_(LID_X() >> 5);
    const u32 row  = uni_u32_(WG_X());
    if (row >= n) return;
    const u32 nsteps = k >> 8;
    const u32 t_beg  = (wid * nsteps) >> 2;
    const u32 t_end  = ((wid + 1u) * nsteps) >> 2;
    const u32 fmt_u  = uni_u32_(fmt);
    float acc_out = 0.0f;
    if (fmt_u == 0u) {{
{f16_z3_core_fn(mode)}
        acc_out = acc;
    }} else if (fmt_u == 1u) {{
{f32_z3_core_fn(mode)}
        acc_out = acc;
    }} else {{
{fp8_z3_core_fn(mode)}
        acc_out = acc;
    }}
    float wsum = warp_sum_dpp_(acc_out);
    if (lane == 0u) lds_r[wid] = wsum;
    BARRIER();
    if (LID_X() == 0u) {{
        float res = (lds_r[0] + lds_r[1]) + (lds_r[2] + lds_r[3]);
        w12z_cf32_p sp = (w12z_cf32_p)scale_a;
        if (sp) res *= (sa_ne0 > 1u) ? sp[row] : sp[0];
        w12z_cf32_p ap = (w12z_cf32_p)add_p;
        *(w12z_f32_p)(c + (u64)row * c_nb0) = ap ? (res + ap[row]) : res;
    }}
"""
    out.append(emit_kernel("k_zip3c_mv_ext_sk4_slc", z_ext_mv_params,
        _emit_slc_split(_wrap_ext_mv_sk4("slc"), _wrap_ext_mv_sk4("c"), expect_slc=True), occ16_128))

    # Fast SLC=1 uncompressed FP8 M=1 matvec (closes slow k_mm_f8_e4m3 fallback!)
    raw_fp8_params = [
        "const u8 * a", "const u8 * b", "u8 * c", "const float * scale_a", "const float * add_p",
        "u32 n", "u32 k", "u32 sa_ne0", "u64 a_nb1", "u64 c_nb0"
    ]
    raw_fp8_loop = r"""
    __amdgpu_buffer_rsrc_t r_a = w12z_buf_rsrc_(a + (u64)row * a_nb1, k);
    w12z_cf32x4_p bv = (w12z_cf32x4_p)b;
    w12z_cf32_p bf = (w12z_cf32_p)b;
    float acc = 0.0f;
    if (t_beg < t_end) {
        u32x2 w_c = w12z_ld_slc_b64_(r_a, (t_beg * 32u + lane) * 8u);
        #pragma clang loop unroll(disable)
        for (u32 t = t_beg; t < t_end; ++t) {
            u32 bi = (t * 32u + lane) * 2u;
            f32x4 ba = bv[bi], bb = bv[bi + 1u];
            u32x2 w_n = (t + 1u < t_end) ? w12z_ld_slc_b64_(r_a, ((t + 1u) * 32u + lane) * 8u) : (u32x2){0u,0u};
            acc += w12z_fp8x8_dot_(w_c[0], w_c[1], ba, bb);
            w_c = w_n;
        }
    }
    if (do_tail) {
        for (u32 kk = (nsteps << 8) + lane; kk < k; kk += 32u) {
            u8 xb = w12z_ld_slc_b8_(r_a, kk);
            acc += fp16_to_f32((u16)f8_e4m3_to_h16_fast_((u32)xb)) * bf[kk];
        }
    }
"""
    # k_zip_raw_fp8_* (2 kernels) removed

    return out

# === WAVE-12 LOSSLESS ZIP EXTENSIONS (F16 / 3D MOE BF16 / F32 / FP8) END ===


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

    # =========================================================================
    # 1. MALL-PEAK QUANT GEMV M=1: 4 rows/wave (4x bf & bsum reuse, 0 LDS, 0 barriers)
    #    Formats: q4_0, mxfp4 (zero-bpermute SWAR), iq4_xs (zero-bpermute SWAR), q4_k
    # =========================================================================
    mv_params = ["const u8 * a", "const u8 * b", "u8 * c", "const float * add_p",
                 "u32 n", "u32 k", "u64 a_nb1", "u64 c_nb0"]

    def mv1_r4_prologue(row_bytes_expr):
        return f"""    const u32 lane = LID_X() & 31u;
    const u32 wid  = uni_u32_(LID_X() >> 5);
    const u32 r0   = uni_u32_((WG_X() * 4u + wid) * 4u);
    if (r0 >= n) return;
    const bool has1 = (r0 + 1u < n);
    const bool has2 = (r0 + 2u < n);
    const bool has3 = (r0 + 3u < n);
    const u32 rbytes = {row_bytes_expr};
    const u8 * a0 = a + (u64)r0 * a_nb1;
    __amdgpu_buffer_rsrc_t ra0 = w12_mall_buf_rsrc_(a0, rbytes);
    __amdgpu_buffer_rsrc_t ra1 = w12_mall_buf_rsrc_(has1 ? (a0 + a_nb1)       : a0, rbytes);
    __amdgpu_buffer_rsrc_t ra2 = w12_mall_buf_rsrc_(has2 ? (a0 + a_nb1 * 2u)  : a0, rbytes);
    __amdgpu_buffer_rsrc_t ra3 = w12_mall_buf_rsrc_(has3 ? (a0 + a_nb1 * 3u)  : a0, rbytes);
    const float * bf = (const float *)b;
    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;"""

    mv1_r4_epilogue = """    float s0, s1, s2, s3;
    w12_mall_warp_sum4_dpp_(&s0, &s1, &s2, &s3, acc0, acc1, acc2, acc3);
    if (lane == 0u) {
        *(float *)(c + (u64)(r0 + 0u) * c_nb0) = add_p ? (s0 + add_p[r0 + 0u]) : s0;
        if (has1) *(float *)(c + (u64)(r0 + 1u) * c_nb0) = add_p ? (s1 + add_p[r0 + 1u]) : s1;
        if (has2) *(float *)(c + (u64)(r0 + 2u) * c_nb0) = add_p ? (s2 + add_p[r0 + 2u]) : s2;
        if (has3) *(float *)(c + (u64)(r0 + 3u) * c_nb0) = add_p ? (s3 + add_p[r0 + 3u]) : s3;
    }"""

    for csfx, ld in (("", "w12_mall_ld_rt"),):
        # --- 1A) Q4_0: 2 lanes/block (b64 qs + b16 d), 4 rows/wave, 1-step pipelined ---
        q40_comp = """        const float * bp_ = bf + b_c * 32u + half * 8u;
        f32x4 bl0_ = *(const f32x4 *)(bp_ + 0u),  bl1_ = *(const f32x4 *)(bp_ + 4u);
        f32x4 bh0_ = *(const f32x4 *)(bp_ + 16u), bh1_ = *(const f32x4 *)(bp_ + 20u);
        float bsum_ = 8.0f * ((bl0_[0] + bl0_[1] + bl0_[2] + bl0_[3])
                            + (bl1_[0] + bl1_[1] + bl1_[2] + bl1_[3])
                            + (bh0_[0] + bh0_[1] + bh0_[2] + bh0_[3])
                            + (bh1_[0] + bh1_[1] + bh1_[2] + bh1_[3]));
        #define W12_Q40_ONE_(ACC_, D_, Q_) do { \\
            float p_ = dot4_u8_f32x4_((Q_)[0] & 0x0f0f0f0fu, bl0_) \\
                     + dot4_u8_f32x4_(((Q_)[0] >> 4) & 0x0f0f0f0fu, bh0_) \\
                     + dot4_u8_f32x4_((Q_)[1] & 0x0f0f0f0fu, bl1_) \\
                     + dot4_u8_f32x4_(((Q_)[1] >> 4) & 0x0f0f0f0fu, bh1_); \\
            (ACC_) += fp16_to_f32(D_) * (p_ - bsum_); \\
        } while (0)
        W12_Q40_ONE_(acc0, d0_c, q0_c);
        W12_Q40_ONE_(acc1, d1_c, q1_c);
        W12_Q40_ONE_(acc2, d2_c, q2_c);
        W12_Q40_ONE_(acc3, d3_c, q3_c);
        #undef W12_Q40_ONE_"""
        # --- 1D) Q4_K: 8 lanes/superblock (b128 h + b128 q), 4 rows/wave, branchless scales! ---
        q4k_comp = """        u32 sc0_0, sc1_0, m0_0, m1_0; w12_mall_unpack_q45_scales_(h0_c[1], h0_c[2], h0_c[3], chunk, sc_sh, &sc0_0, &sc1_0, &m0_0, &m1_0);
        u32 sc0_1, sc1_1, m0_1, m1_1; w12_mall_unpack_q45_scales_(h1_c[1], h1_c[2], h1_c[3], chunk, sc_sh, &sc0_1, &sc1_1, &m0_1, &m1_1);
        u32 sc0_2, sc1_2, m0_2, m1_2; w12_mall_unpack_q45_scales_(h2_c[1], h2_c[2], h2_c[3], chunk, sc_sh, &sc0_2, &sc1_2, &m0_2, &m1_2);
        u32 sc0_3, sc1_3, m0_3, m1_3; w12_mall_unpack_q45_scales_(h3_c[1], h3_c[2], h3_c[3], chunk, sc_sh, &sc0_3, &sc1_3, &m0_3, &m1_3);
        float d0_ = fp16_to_f32((u16)h0_c[0]), dm0_ = fp16_to_f32((u16)(h0_c[0] >> 16));
        float d1_ = fp16_to_f32((u16)h1_c[0]), dm1_ = fp16_to_f32((u16)(h1_c[0] >> 16));
        float d2_ = fp16_to_f32((u16)h2_c[0]), dm2_ = fp16_to_f32((u16)(h2_c[0] >> 16));
        float d3_ = fp16_to_f32((u16)h3_c[0]), dm3_ = fp16_to_f32((u16)(h3_c[0] >> 16));
        float dsc0_0 = d0_ * (float)sc0_0, dsc1_0 = d0_ * (float)sc1_0, mdm0_0 = -dm0_ * (float)m0_0, mdm1_0 = -dm0_ * (float)m1_0;
        float dsc0_1 = d1_ * (float)sc0_1, dsc1_1 = d1_ * (float)sc1_1, mdm0_1 = -dm1_ * (float)m0_1, mdm1_1 = -dm1_ * (float)m1_1;
        float dsc0_2 = d2_ * (float)sc0_2, dsc1_2 = d2_ * (float)sc1_2, mdm0_2 = -dm2_ * (float)m0_2, mdm1_2 = -dm2_ * (float)m1_2;
        float dsc0_3 = d3_ * (float)sc0_3, dsc1_3 = d3_ * (float)sc1_3, mdm0_3 = -dm3_ * (float)m0_3, mdm1_3 = -dm3_ * (float)m1_3;
        float slo0_ = 0.0f, shi0_ = 0.0f, slo1_ = 0.0f, shi1_ = 0.0f;
        float slo2_ = 0.0f, shi2_ = 0.0f, slo3_ = 0.0f, shi3_ = 0.0f;
        float blo_s_ = 0.0f, bhi_s_ = 0.0f;
        const float * bp_ = bf + i_c * 256u + b_off;
        _Pragma("unroll")
        for (u32 w_ = 0u; w_ < 4u; ++w_) {
            f32x4 bl_ = *(const f32x4 *)(bp_ + w_ * 4u);
            f32x4 bh_ = *(const f32x4 *)(bp_ + 32u + w_ * 4u);
            __builtin_amdgcn_sched_barrier(0);
            blo_s_ += (bl_[0] + bl_[1]) + (bl_[2] + bl_[3]);
            bhi_s_ += (bh_[0] + bh_[1]) + (bh_[2] + bh_[3]);
            slo0_ += dot4_u8_f32x4_(q0_c[w_] & 0x0f0f0f0fu, bl_);
            shi0_ += dot4_u8_f32x4_((q0_c[w_] >> 4) & 0x0f0f0f0fu, bh_);
            slo1_ += dot4_u8_f32x4_(q1_c[w_] & 0x0f0f0f0fu, bl_);
            shi1_ += dot4_u8_f32x4_((q1_c[w_] >> 4) & 0x0f0f0f0fu, bh_);
            slo2_ += dot4_u8_f32x4_(q2_c[w_] & 0x0f0f0f0fu, bl_);
            shi2_ += dot4_u8_f32x4_((q2_c[w_] >> 4) & 0x0f0f0f0fu, bh_);
            slo3_ += dot4_u8_f32x4_(q3_c[w_] & 0x0f0f0f0fu, bl_);
            shi3_ += dot4_u8_f32x4_((q3_c[w_] >> 4) & 0x0f0f0f0fu, bh_);
            __builtin_amdgcn_sched_barrier(0);
        }
        acc0 += (dsc0_0 * slo0_ + dsc1_0 * shi0_) + (mdm0_0 * blo_s_ + mdm1_0 * bhi_s_);
        acc1 += (dsc0_1 * slo1_ + dsc1_1 * shi1_) + (mdm0_1 * blo_s_ + mdm1_1 * bhi_s_);
        acc2 += (dsc0_2 * slo2_ + dsc1_2 * shi2_) + (mdm0_2 * blo_s_ + mdm1_2 * bhi_s_);
        acc3 += (dsc0_3 * slo3_ + dsc1_3 * shi3_) + (mdm0_3 * blo_s_ + mdm1_3 * bhi_s_);"""
    # =========================================================================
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

    for csfx, ld in (("", "w12_mall_ld_rt"),):
        # --- 2A) Q4_0 M=4 ---
        q40_m4_dot = """        #define W12_M4_Q40_ROW_(A0_, A1_, A2_, A3_, D_, Q_) do { \\
            float df_ = fp16_to_f32(D_); \\
            float n8_ = -8.0f * df_; \\
            float f0_, f1_, f2_, f3_, g0_, g1_, g2_, g3_; \\
            w12_mall_u8x4_f32_((Q_) & 0x0f0f0f0fu, &f0_, &f1_, &f2_, &f3_); \\
            f0_ = f0_ * df_ + n8_; f1_ = f1_ * df_ + n8_; f2_ = f2_ * df_ + n8_; f3_ = f3_ * df_ + n8_; \\
            (A0_) += f0_*bl0[0] + f1_*bl0[1] + f2_*bl0[2] + f3_*bl0[3]; \\
            (A1_) += f0_*bl1[0] + f1_*bl1[1] + f2_*bl1[2] + f3_*bl1[3]; \\
            (A2_) += f0_*bl2[0] + f1_*bl2[1] + f2_*bl2[2] + f3_*bl2[3]; \\
            (A3_) += f0_*bl3[0] + f1_*bl3[1] + f2_*bl3[2] + f3_*bl3[3]; \\
            w12_mall_u8x4_f32_(((Q_) >> 4) & 0x0f0f0f0fu, &g0_, &g1_, &g2_, &g3_); \\
            g0_ = g0_ * df_ + n8_; g1_ = g1_ * df_ + n8_; g2_ = g2_ * df_ + n8_; g3_ = g3_ * df_ + n8_; \\
            (A0_) += g0_*bh0[0] + g1_*bh0[1] + g2_*bh0[2] + g3_*bh0[3]; \\
            (A1_) += g0_*bh1[0] + g1_*bh1[1] + g2_*bh1[2] + g3_*bh1[3]; \\
            (A2_) += g0_*bh2[0] + g1_*bh2[1] + g2_*bh2[2] + g3_*bh2[3]; \\
            (A3_) += g0_*bh3[0] + g1_*bh3[1] + g2_*bh3[2] + g3_*bh3[3]; \\
        } while (0)
        W12_M4_Q40_ROW_(acc00, acc01, acc02, acc03, d0_c, q0_c);
        W12_M4_Q40_ROW_(acc10, acc11, acc12, acc13, d1_c, q1_c);
        W12_M4_Q40_ROW_(acc20, acc21, acc22, acc23, d2_c, q2_c);
        W12_M4_Q40_ROW_(acc30, acc31, acc32, acc33, d3_c, q3_c);
        #undef W12_M4_Q40_ROW_"""
        body_m4_q40 = f"""{mm_r4_prologue("(k >> 5) * 18u")}
    const u32 nblocks = k >> 5;
    const u32 nsteps  = nblocks >> 3;
    const u32 bi_l    = lane >> 2;
    const u32 g       = lane & 3u;
    const u32 q_add   = 2u + g * 4u;
    if (nsteps > 0u) {{
        u32 b_c = bi_l;
        u32 o_c = b_c * 18u;
        u16 d0_c = {ld}_b16_(ra0, o_c), d1_c = {ld}_b16_(ra1, o_c);
        u16 d2_c = {ld}_b16_(ra2, o_c), d3_c = {ld}_b16_(ra3, o_c);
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
            u32 o_n = b_n * 18u;
            u16 d0_n = {ld}_b16_(ra0, o_n), d1_n = {ld}_b16_(ra1, o_n);
            u16 d2_n = {ld}_b16_(ra2, o_n), d3_n = {ld}_b16_(ra3, o_n);
            u32 q0_n = {ld}_b32_(ra0, o_n + q_add), q1_n = {ld}_b32_(ra1, o_n + q_add);
            u32 q2_n = {ld}_b32_(ra2, o_n + q_add), q3_n = {ld}_b32_(ra3, o_n + q_add);
            __builtin_amdgcn_sched_barrier(0);
{q40_m4_dot}
            b_c = b_n; d0_c = d0_n; d1_c = d1_n; d2_c = d2_n; d3_c = d3_n;
            q0_c = q0_n; q1_c = q1_n; q2_c = q2_n; q3_c = q3_n;
        }}
        {{
            u32 kb = b_c * 32u + g * 4u;
            f32x4 bl0 = *(const f32x4 *)(bp0 + kb), bh0 = *(const f32x4 *)(bp0 + kb + 16u);
            f32x4 bl1 = *(const f32x4 *)(bp1 + kb), bh1 = *(const f32x4 *)(bp1 + kb + 16u);
            f32x4 bl2 = *(const f32x4 *)(bp2 + kb), bh2 = *(const f32x4 *)(bp2 + kb + 16u);
            f32x4 bl3 = *(const f32x4 *)(bp3 + kb), bh3 = *(const f32x4 *)(bp3 + kb + 16u);
{q40_m4_dot}
        }}
    }}
    for (u32 b_c = (nsteps << 3) + bi_l; b_c < nblocks; b_c += 8u) {{
        u32 o_c = b_c * 18u;
        u16 d0_c = {ld}_b16_(ra0, o_c), d1_c = {ld}_b16_(ra1, o_c);
        u16 d2_c = {ld}_b16_(ra2, o_c), d3_c = {ld}_b16_(ra3, o_c);
        u32 q0_c = {ld}_b32_(ra0, o_c + q_add), q1_c = {ld}_b32_(ra1, o_c + q_add);
        u32 q2_c = {ld}_b32_(ra2, o_c + q_add), q3_c = {ld}_b32_(ra3, o_c + q_add);
        u32 kb = b_c * 32u + g * 4u;
        f32x4 bl0 = *(const f32x4 *)(bp0 + kb), bh0 = *(const f32x4 *)(bp0 + kb + 16u);
        f32x4 bl1 = *(const f32x4 *)(bp1 + kb), bh1 = *(const f32x4 *)(bp1 + kb + 16u);
        f32x4 bl2 = *(const f32x4 *)(bp2 + kb), bh2 = *(const f32x4 *)(bp2 + kb + 16u);
        f32x4 bl3 = *(const f32x4 *)(bp3 + kb), bh3 = *(const f32x4 *)(bp3 + kb + 16u);
{q40_m4_dot}
    }}
{mm_r4_epilogue}"""
        # k_mall_mm_r4_q4_0_m4 removed (routed to k_wmma_64_generic / k_mm_generic)

        # --- 2B) Q4_K M=4 ---
        occ_128_q4 = "amdgpu_flat_work_group_size(128, 128), amdgpu_waves_per_eu(4, 16)"
        q4k_m4_comp = """        u32 sc0_0, sc1_0, m0_0, m1_0; w12_mall_unpack_q45_scales_(h0_c[1], h0_c[2], h0_c[3], chunk, sc_sh, &sc0_0, &sc1_0, &m0_0, &m1_0);
        u32 sc0_1, sc1_1, m0_1, m1_1; w12_mall_unpack_q45_scales_(h1_c[1], h1_c[2], h1_c[3], chunk, sc_sh, &sc0_1, &sc1_1, &m0_1, &m1_1);
        u32 sc0_2, sc1_2, m0_2, m1_2; w12_mall_unpack_q45_scales_(h2_c[1], h2_c[2], h2_c[3], chunk, sc_sh, &sc0_2, &sc1_2, &m0_2, &m1_2);
        u32 sc0_3, sc1_3, m0_3, m1_3; w12_mall_unpack_q45_scales_(h3_c[1], h3_c[2], h3_c[3], chunk, sc_sh, &sc0_3, &sc1_3, &m0_3, &m1_3);
        float d0_ = fp16_to_f32((u16)h0_c[0]), dmin0_ = fp16_to_f32((u16)(h0_c[0] >> 16));
        float d1_ = fp16_to_f32((u16)h1_c[0]), dmin1_ = fp16_to_f32((u16)(h1_c[0] >> 16));
        float d2_ = fp16_to_f32((u16)h2_c[0]), dmin2_ = fp16_to_f32((u16)(h2_c[0] >> 16));
        float d3_ = fp16_to_f32((u16)h3_c[0]), dmin3_ = fp16_to_f32((u16)(h3_c[0] >> 16));
        float dsc0_0 = d0_ * (float)sc0_0, dsc1_0 = d0_ * (float)sc1_0, dm0_0 = -dmin0_ * (float)m0_0, dm1_0 = -dmin0_ * (float)m1_0;
        float dsc0_1 = d1_ * (float)sc0_1, dsc1_1 = d1_ * (float)sc1_1, dm0_1 = -dmin1_ * (float)m0_1, dm1_1 = -dmin1_ * (float)m1_1;
        float dsc0_2 = d2_ * (float)sc0_2, dsc1_2 = d2_ * (float)sc1_2, dm0_2 = -dmin2_ * (float)m0_2, dm1_2 = -dmin2_ * (float)m1_2;
        float dsc0_3 = d3_ * (float)sc0_3, dsc1_3 = d3_ * (float)sc1_3, dm0_3 = -dmin3_ * (float)m0_3, dm1_3 = -dmin3_ * (float)m1_3;
        u32 kb_ = i_c * 256u + b_off;
        #define W12_M4_Q4K_HALF_(A0_, A1_, A2_, A3_, U_, DSC_, DM_, B0_, B1_, B2_, B3_) do { \\
            float f0_ = (float)((U_) & 0xffu) * (DSC_) + (DM_); \\
            float f1_ = (float)(((U_) >> 8) & 0xffu) * (DSC_) + (DM_); \\
            float f2_ = (float)(((U_) >> 16) & 0xffu) * (DSC_) + (DM_); \\
            float f3_ = (float)((U_) >> 24) * (DSC_) + (DM_); \\
            (A0_) += f0_*(B0_)[0] + f1_*(B0_)[1] + f2_*(B0_)[2] + f3_*(B0_)[3]; \\
            (A1_) += f0_*(B1_)[0] + f1_*(B1_)[1] + f2_*(B1_)[2] + f3_*(B1_)[3]; \\
            (A2_) += f0_*(B2_)[0] + f1_*(B2_)[1] + f2_*(B2_)[2] + f3_*(B2_)[3]; \\
            (A3_) += f0_*(B3_)[0] + f1_*(B3_)[1] + f2_*(B3_)[2] + f3_*(B3_)[3]; \\
        } while (0)
        #define W12_M4_Q4K_W_(WI_) do { \\
            u32 kw_ = kb_ + (WI_) * 4u; \\
            f32x4 b0_ = *(const f32x4 *)(bp0 + kw_), b1_ = *(const f32x4 *)(bp1 + kw_); \\
            f32x4 b2_ = *(const f32x4 *)(bp2 + kw_), b3_ = *(const f32x4 *)(bp3 + kw_); \\
            __builtin_amdgcn_sched_barrier(0); \\
            W12_M4_Q4K_HALF_(acc00, acc01, acc02, acc03, q0_c[(WI_)] & 0x0f0f0f0fu, dsc0_0, dm0_0, b0_, b1_, b2_, b3_); \\
            W12_M4_Q4K_HALF_(acc10, acc11, acc12, acc13, q1_c[(WI_)] & 0x0f0f0f0fu, dsc0_1, dm0_1, b0_, b1_, b2_, b3_); \\
            W12_M4_Q4K_HALF_(acc20, acc21, acc22, acc23, q2_c[(WI_)] & 0x0f0f0f0fu, dsc0_2, dm0_2, b0_, b1_, b2_, b3_); \\
            W12_M4_Q4K_HALF_(acc30, acc31, acc32, acc33, q3_c[(WI_)] & 0x0f0f0f0fu, dsc0_3, dm0_3, b0_, b1_, b2_, b3_); \\
            __builtin_amdgcn_sched_barrier(0); \\
            u32 kh_ = kw_ + 32u; \\
            f32x4 h0_ = *(const f32x4 *)(bp0 + kh_), h1_ = *(const f32x4 *)(bp1 + kh_); \\
            f32x4 h2_ = *(const f32x4 *)(bp2 + kh_), h3_ = *(const f32x4 *)(bp3 + kh_); \\
            __builtin_amdgcn_sched_barrier(0); \\
            W12_M4_Q4K_HALF_(acc00, acc01, acc02, acc03, (q0_c[(WI_)] >> 4) & 0x0f0f0f0fu, dsc1_0, dm1_0, h0_, h1_, h2_, h3_); \\
            W12_M4_Q4K_HALF_(acc10, acc11, acc12, acc13, (q1_c[(WI_)] >> 4) & 0x0f0f0f0fu, dsc1_1, dm1_1, h0_, h1_, h2_, h3_); \\
            W12_M4_Q4K_HALF_(acc20, acc21, acc22, acc23, (q2_c[(WI_)] >> 4) & 0x0f0f0f0fu, dsc1_2, dm1_2, h0_, h1_, h2_, h3_); \\
            W12_M4_Q4K_HALF_(acc30, acc31, acc32, acc33, (q3_c[(WI_)] >> 4) & 0x0f0f0f0fu, dsc1_3, dm1_3, h0_, h1_, h2_, h3_); \\
            __builtin_amdgcn_sched_barrier(0); \\
        } while (0)
        W12_M4_Q4K_W_(0u);
        W12_M4_Q4K_W_(1u);
        W12_M4_Q4K_W_(2u);
        W12_M4_Q4K_W_(3u);
        #undef W12_M4_Q4K_W_
        #undef W12_M4_Q4K_HALF_"""
        body_m4_q4k = f"""{mm_r4_prologue("(k >> 8) * 144u")}
    const u32 nblocks = k >> 8;
    const u32 nsteps  = nblocks >> 2;
    const u32 sb      = lane >> 3;
    const u32 g       = lane & 7u;
    const u32 chunk   = g >> 1;
    const u32 half    = g & 1u;
    const u32 sc_sh   = (chunk & 1u) * 16u;
    const u32 q_off   = 16u + chunk * 32u + half * 16u;
    const u32 b_off   = chunk * 64u + half * 16u;
    #pragma clang loop unroll(disable)
    for (u32 s = 0u; s < nsteps; ++s) {{
        u32 i_c = s * 4u + sb;
        u32 o_c = i_c * 144u;
        u32x4 h0_c = {ld}_b128_(ra0, o_c), h1_c = {ld}_b128_(ra1, o_c);
        u32x4 h2_c = {ld}_b128_(ra2, o_c), h3_c = {ld}_b128_(ra3, o_c);
        u32x4 q0_c = {ld}_b128_(ra0, o_c + q_off), q1_c = {ld}_b128_(ra1, o_c + q_off);
        u32x4 q2_c = {ld}_b128_(ra2, o_c + q_off), q3_c = {ld}_b128_(ra3, o_c + q_off);
        __builtin_amdgcn_sched_barrier(0);
{q4k_m4_comp}
    }}
    {{
        u32 i_c = (nsteps << 2) + sb;
        if (i_c < nblocks) {{
            u32 o_c = i_c * 144u;
            u32x4 h0_c = {ld}_b128_(ra0, o_c), h1_c = {ld}_b128_(ra1, o_c);
            u32x4 h2_c = {ld}_b128_(ra2, o_c), h3_c = {ld}_b128_(ra3, o_c);
            u32x4 q0_c = {ld}_b128_(ra0, o_c + q_off), q1_c = {ld}_b128_(ra1, o_c + q_off);
            u32x4 q2_c = {ld}_b128_(ra2, o_c + q_off), q3_c = {ld}_b128_(ra3, o_c + q_off);
{q4k_m4_comp}
        }}
    }}
{mm_r4_epilogue}"""
        # Legacy k_mall_mm_r4_q4_k_m4 removed (-1; superseded by Wave 14D k_mm_r2_q4_k_m4)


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
        body_m4_mxfp4 = f"""{mm_r4_prologue("(k >> 5) * 17u")}
    const u32 nblocks = k >> 5;
    const u32 nsteps  = nblocks >> 3;
    const u32 bi_l    = lane >> 2;
    const u32 g       = lane & 3u;
    const u32 q_add   = 1u + g * 4u;
    if (uni_u32_(kfd_slc & 2u) != 0u) {{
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
    if (__builtin_expect(m_u <= 4u, 1)) {{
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
                    w12_mall_zip3_unpack8_bulk_(sm0_c, ex0_c, pal_lo, pal_hi, w_lo, w_hi, b_sh, 0u, 1u, 0u, 0u, rr0, esc_base, 1u, &wa0, &wb0);
                    w12_mall_zip3_unpack8_bulk_(sm1_c, ex1_c, pal_lo, pal_hi, w_lo, w_hi, b_sh, 0u, 1u, 0u, 0u, rr1, esc_base, 1u, &wa1, &wb1);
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
                    w12_mall_zip3_unpack8_bulk_(sm0_c, ex0_c, pal_lo, pal_hi, w_lo, w_hi, b_sh, 0u, 1u, 0u, 0u, rr0, esc_base, 1u, &wa0, &wb0);
                    w12_mall_zip3_unpack8_bulk_(sm1_c, ex1_c, pal_lo, pal_hi, w_lo, w_hi, b_sh, 0u, 1u, 0u, 0u, rr1, esc_base, 1u, &wa1, &wb1);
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
                const u32 is_slc_u = (kfd_slc != 0u) ? 1u : 0u;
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
                    w12_mall_zip3_unpack8_bulk_(sm0_c, ex0_c, pal_lo, pal_hi, w_lo, w_hi, b_sh, e10_t - e00_t, eb0_ok, eb4_0, e00_t, rr0, esc_base + e00_t, is_slc_u, &wa0, &wb0);
                    w12_mall_zip3_unpack8_bulk_(sm1_c, ex1_c, pal_lo, pal_hi, w_lo, w_hi, b_sh, e11_t - e01_t, eb1_ok, eb4_1, e01_t, rr1, esc_base + e01_t, is_slc_u, &wa1, &wb1);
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
                    w12_mall_zip3_unpack8_bulk_(sm0_c, ex0_c, pal_lo, pal_hi, w_lo, w_hi, b_sh, e0_end - e00_t, eb0_ok, eb4_0, e00_t, rr0, esc_base + e00_t, is_slc_u, &wa0, &wb0);
                    w12_mall_zip3_unpack8_bulk_(sm1_c, ex1_c, pal_lo, pal_hi, w_lo, w_hi, b_sh, e1_end - e01_t, eb1_ok, eb4_1, e01_t, rr1, esc_base + e01_t, is_slc_u, &wa1, &wb1);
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
            const u32 is_slc_u = (kfd_slc != 0u) ? 1u : 0u;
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
                w12_mall_zip3_unpack8_bulk_(sm0_c, ex0_c, pal_lo, pal_hi, w_lo, w_hi, b_sh, e10_t - e00_t, eb0_ok, eb4_0, e00_t, rr0, esc_base + e00_t, is_slc_u, &wa0, &wb0);
                w12_mall_zip3_unpack8_bulk_(sm1_c, ex1_c, pal_lo, pal_hi, w_lo, w_hi, b_sh, e11_t - e01_t, eb1_ok, eb4_1, e01_t, rr1, esc_base + e01_t, is_slc_u, &wa1, &wb1);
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
        out.append(emit_kernel("k_mall_mm_r2_zip3c_bf16_m4", z3c_mm_params + ["u32 kfd_slc"], body_m4_z3c, occ_128))

    # =========================================================================
    # 3. MALL-PEAK SINGLE-PASS SOFTMAX (ne0 <= 8192 & <= 16384, f32x4, DPP, anti-camping)
    # =========================================================================
    sm_params = [
        "const u8 * a", "const u8 * mask", "const float * sinks", "u8 * dst",
        "u32 ne0", "u32 ne1", "u32 ne2", "u32 ne3",
        "u32 mask_type", "u32 mask_ne2", "u32 mask_ne3", "u32 n_head_log2",
        "float scale", "float max_bias",
        "u64 a_nb1", "u64 a_nb2", "u64 a_nb3",
        "u64 m_nb1", "u64 m_nb2", "u64 m_nb3",
        "u64 d_nb1", "u64 d_nb2", "u64 d_nb3"
    ]
    for max_vec, tag in ((16, "r16k"),):
        exact_n4 = max_vec * 256
        fast_loads, fast_exps, fast_stores = [], [], []
        for j in range(max_vec):
            fast_loads.append(f"        f32x4 v{j} = ap4[t_sw + (((u32){j}u + rot_c) & {max_vec - 1}u) * 256u] * sc_l2;")
            fast_loads.append(f"        lmax = fmax_hw_(lmax, fmax_hw_(fmax_hw_(v{j}[0], v{j}[1]), fmax_hw_(v{j}[2], v{j}[3])));")
            fast_exps.append(f"        v{j} = (f32x4){{exp2f_hw_(v{j}[0] - mx), exp2f_hw_(v{j}[1] - mx), exp2f_hw_(v{j}[2] - mx), exp2f_hw_(v{j}[3] - mx)}};")
            fast_exps.append(f"        lsum += (v{j}[0] + v{j}[1]) + (v{j}[2] + v{j}[3]);")
            fast_stores.append(f"        dp4[t_sw + (((u32){j}u + rot_c) & {max_vec - 1}u) * 256u] = v{j} * inv;")
        load_unroll, exp_unroll, store_unroll = [], [], []
        for j in range(max_vec):
            load_unroll.append(f"""        u32 idx{j} = t_sw + {j}u * 256u;
        f32x4 v{j} = (f32x4){{neg_inf_f(), neg_inf_f(), neg_inf_f(), neg_inf_f()}};
        if (idx{j} < n4) {{
            v{j} = ap4[idx{j}] * sc_l2;
            if (mask) {{
                if (mask_type == 1u) {{
                    u32x2 mh_ = *(const u32x2 *)(mp + (u64)idx{j} * 8u);
                    v{j}[0] += sl_l2 * fp16_to_f32((u16)mh_[0]);
                    v{j}[1] += sl_l2 * fp16_to_f32((u16)(mh_[0] >> 16));
                    v{j}[2] += sl_l2 * fp16_to_f32((u16)mh_[1]);
                    v{j}[3] += sl_l2 * fp16_to_f32((u16)(mh_[1] >> 16));
                }} else {{
                    v{j} += *(const f32x4 *)(mp + (u64)idx{j} * 16u) * sl_l2;
                }}
            }}
            lmax = fmax_hw_(lmax, fmax_hw_(fmax_hw_(v{j}[0], v{j}[1]), fmax_hw_(v{j}[2], v{j}[3])));
        }}""")
            exp_unroll.append(f"""        if (idx{j} < n4) {{
            v{j} = (f32x4){{exp2f_hw_(v{j}[0] - mx), exp2f_hw_(v{j}[1] - mx),
                            exp2f_hw_(v{j}[2] - mx), exp2f_hw_(v{j}[3] - mx)}};
            lsum += (v{j}[0] + v{j}[1]) + (v{j}[2] + v{j}[3]);
        }}""")
            store_unroll.append(f"        if (idx{j} < n4) dp4[idx{j}] = v{j} * inv;")
        body_sm = f"""    __attribute__((address_space(3), aligned(16))) static float lds_m[8];
    __attribute__((address_space(3), aligned(16))) static float lds_s[8];
    const u32 tid  = LID_X();
    const u32 lane = tid & 31u;
    const u32 wid  = tid >> 5;
    const u32 row  = WG_X();
    const u32 rows = ne1 * ne2 * ne3;
    if (row >= rows) return;
    u32 i1 = row, i2 = 0u, i3 = 0u;
    if (ne2 != 1u || ne3 != 1u) {{
        i1 = row % ne1;
        u32 rt = row / ne1;
        i2 = rt % ne2;
        i3 = rt / ne2;
    }}
    const f32x4 * ap4 = (const f32x4 *)(a + (u64)i1 * a_nb1 + (u64)i2 * a_nb2 + (u64)i3 * a_nb3);
    f32x4 * dp4       = (f32x4 *)(dst + (u64)i1 * d_nb1 + (u64)i2 * d_nb2 + (u64)i3 * d_nb3);
    const u32 n4   = ne0 >> 2;
    const u32 t_sw = lane | (((wid ^ (row & 7u)) & 7u) << 5);
    const float sc_l2 = scale * 1.4426950408889634f;
    if (!mask && n4 == {exact_n4}u) {{
        const u32 rot_c = (row * 3u) & {max_vec - 1}u;
        float lmax = neg_inf_f();
{chr(10).join(fast_loads)}
        float wm = warp_max_dpp_(lmax);
        if (lane == 0u) lds_m[wid] = wm;
        BARRIER();
        float mx = fmax_hw_(fmax_hw_(fmax_hw_(lds_m[0], lds_m[1]), fmax_hw_(lds_m[2], lds_m[3])),
                            fmax_hw_(fmax_hw_(lds_m[4], lds_m[5]), fmax_hw_(lds_m[6], lds_m[7])));
        float sink = sinks ? (sinks[i2] * 1.4426950408889634f) : neg_inf_f();
        if (sinks && sink > mx) mx = sink;
        if (mx == neg_inf_f()) {{
            for (u32 j = 0u; j < {max_vec}u; ++j) dp4[t_sw + j * 256u] = (f32x4){{0,0,0,0}};
            return;
        }}
        float lsum = 0.0f;
{chr(10).join(fast_exps)}
        float ws = warp_sum_dpp_(lsum);
        if (lane == 0u) lds_s[wid] = ws;
        BARRIER();
        float sum = ((lds_s[0] + lds_s[1]) + (lds_s[2] + lds_s[3]))
                  + ((lds_s[4] + lds_s[5]) + (lds_s[6] + lds_s[7]));
        if (sinks && sink != neg_inf_f()) sum += exp2f_hw_(sink - mx);
        float inv = (sum == 0.0f) ? 0.0f : fast_rcpf_(sum);
{chr(10).join(fast_stores)}
        return;
    }}
    const u64 m_row_off = mask ? ((u64)i1 * m_nb1 + (u64)(i2 % mask_ne2) * m_nb2 + (u64)(i3 % mask_ne3) * m_nb3) : 0u;
    const u8 * mp = mask + m_row_off;
    float slope = 1.0f;
    if (max_bias > 0.0f) {{
        float e = -max_bias / (float)n_head_log2;
        slope = (i2 < n_head_log2) ? exp2f_hw_(e * (float)(i2 + 1u))
                                   : exp2f_hw_(e * 0.5f * (float)(2u * (i2 - n_head_log2) + 1u));
    }}
    const float sl_l2 = slope * 1.4426950408889634f;
    float lmax = neg_inf_f();
{chr(10).join(load_unroll)}
    float wm = warp_max_dpp_(lmax);
    if (lane == 0u) lds_m[wid] = wm;
    BARRIER();
    float mx = fmax_hw_(fmax_hw_(fmax_hw_(lds_m[0], lds_m[1]), fmax_hw_(lds_m[2], lds_m[3])),
                        fmax_hw_(fmax_hw_(lds_m[4], lds_m[5]), fmax_hw_(lds_m[6], lds_m[7])));
    float sink = sinks ? (sinks[i2] * 1.4426950408889634f) : neg_inf_f();
    if (sinks && sink > mx) mx = sink;
    if (mx == neg_inf_f()) {{
        for (u32 j = 0u; j < {max_vec}u; ++j) {{
            u32 idx = t_sw + j * 256u;
            if (idx < n4) dp4[idx] = (f32x4){{0,0,0,0}};
        }}
        return;
    }}
    float lsum = 0.0f;
{chr(10).join(exp_unroll)}
    float ws = warp_sum_dpp_(lsum);
    if (lane == 0u) lds_s[wid] = ws;
    BARRIER();
    float sum = ((lds_s[0] + lds_s[1]) + (lds_s[2] + lds_s[3]))
              + ((lds_s[4] + lds_s[5]) + (lds_s[6] + lds_s[7]));
    if (sinks && sink != neg_inf_f()) sum += exp2f_hw_(sink - mx);
    float inv = (sum == 0.0f) ? 0.0f : fast_rcpf_(sum);
{chr(10).join(store_unroll)}"""
        # k_mall_softmax_f32_r16k removed (covered by elem.py / norm_rope.py)

    # =========================================================================
    # 4. MALL-PEAK SINGLE-PASS RMS_NORM (bx=64 <=4096, bx=128 <=8192)
    # =========================================================================
    rms_params = [
        "const u8 * a", "u8 * dst",
        "u32 ne0", "u32 ne1", "u32 ne2", "u32 ne3",
        "u64 a_nb1", "u64 a_nb2", "u64 a_nb3",
        "u64 d_nb1", "u64 d_nb2", "u64 d_nb3",
        "float eps"
    ]
    for bx_val, nwarps, occ_attr in ((128, 4, occ_128),):
        exact_n4 = 16 * bx_val
        fast_loads, fast_stores, loads, stores = [], [], [], []
        for j in range(16):
            fast_loads.append(f"""        f32x4 v{j} = xp[t_sw + (((u32){j}u + rot_c) & 15u) * {bx_val}u];
        sum += (v{j}[0]*v{j}[0] + v{j}[1]*v{j}[1]) + (v{j}[2]*v{j}[2] + v{j}[3]*v{j}[3]);""")
            fast_stores.append(f"        yp[t_sw + (((u32){j}u + rot_c) & 15u) * {bx_val}u] = v{j} * inv;")
            loads.append(f"""    u32 idx{j} = t_sw + {j}u * {bx_val}u;
    f32x4 v{j} = (idx{j} < n4) ? xp[idx{j}] : (f32x4){{0.0f, 0.0f, 0.0f, 0.0f}};
    sum += (v{j}[0]*v{j}[0] + v{j}[1]*v{j}[1]) + (v{j}[2]*v{j}[2] + v{j}[3]*v{j}[3]);""")
            stores.append(f"    if (idx{j} < n4) yp[idx{j}] = v{j} * inv;")
        red_expr = "lds_w[0] + lds_w[1]" if nwarps == 2 else "(lds_w[0] + lds_w[1]) + (lds_w[2] + lds_w[3])"
        body_rms = f"""    __attribute__((address_space(3), aligned(16))) static float lds_w[{nwarps}];
    const u32 tid  = LID_X();
    const u32 lane = tid & 31u;
    const u32 wid  = tid >> 5;
    const u32 row  = WG_X();
    const u32 rows = ne1 * ne2 * ne3;
    if (row >= rows) return;
    u32 i1 = row, i2 = 0u, i3 = 0u;
    if (ne2 != 1u || ne3 != 1u) {{
        i1 = row % ne1;
        u32 rt = row / ne1;
        i2 = rt % ne2;
        i3 = rt / ne2;
    }}
    const f32x4 * xp = (const f32x4 *)(a + (u64)i1 * a_nb1 + (u64)i2 * a_nb2 + (u64)i3 * a_nb3);
    f32x4 * yp       = (f32x4 *)(dst + (u64)i1 * d_nb1 + (u64)i2 * d_nb2 + (u64)i3 * d_nb3);
    const u32 n4   = ne0 >> 2;
    const u32 t_sw = lane | (((wid ^ (row & {nwarps - 1}u)) & {nwarps - 1}u) << 5);
    if (n4 == {exact_n4}u) {{
        const u32 rot_c = (row * 5u) & 15u;
        float sum = 0.0f;
{chr(10).join(fast_loads)}
        float ws = warp_sum_dpp_(sum);
        if (lane == 0u) lds_w[wid] = ws;
        BARRIER();
        float tot = {red_expr};
        float inv = fast_rsqrtf_(tot * (1.0f / (float){exact_n4 * 4}u) + eps);
{chr(10).join(fast_stores)}
        return;
    }}
    float sum = 0.0f;
{chr(10).join(loads)}
    float ws = warp_sum_dpp_(sum);
    if (lane == 0u) lds_w[wid] = ws;
    BARRIER();
    float tot = {red_expr};
    float inv = fast_rsqrtf_(tot / (float)ne0 + eps);
{chr(10).join(stores)}"""
        # k_mall_rms_norm_f32_bx128 removed (covered by norm_rope.py)

    # =========================================================================
    # 5. MALL-PEAK MULTI-ROW BINARY ROW-BROADCAST (4 rows/thr, 0 divs, anti-camping)
    # =========================================================================
    bin_row_params = [
        "const u8 * a", "const u8 * b", "u8 * dst",
        "u32 op", "u32 ne0", "u32 ne1", "u32 ne2", "u32 ne3",
        "u64 a_nb1", "u64 a_nb2", "u64 a_nb3",
        "u64 d_nb1", "u64 d_nb2", "u64 d_nb3"
    ]
    body_bin_r4 = r"""    const u32 ne0_4  = ne0 >> 2;
    const u32 gx_cnt = (ne0_4 + 127u) >> 7;
    const u32 wgy    = WG_Y();
    const u32 wgx    = WG_X();
    u32 bx_rot = wgx + wgy;
    if ((gx_cnt & (gx_cnt - 1u)) == 0u) bx_rot &= (gx_cnt - 1u);
    else bx_rot %= gx_cnt;
    const u32 i0_4 = bx_rot * 128u + LID_X();
    const u32 r0   = wgy * 4u;
    const u32 rows = ne1 * ne2 * ne3;
    if (i0_4 >= ne0_4 || r0 >= rows) return;
    const f32x4 vy = ((const f32x4 *)b)[i0_4];
    const u64 col_b = (u64)i0_4 * 16u;
    if (ne2 == 1u && ne3 == 1u) {
        if (r0 + 3u < ne1) {
            const u8 * ap0 = a + (u64)(r0 + 0u) * a_nb1 + col_b;
            const u8 * ap1 = ap0 + a_nb1;
            const u8 * ap2 = ap1 + a_nb1;
            const u8 * ap3 = ap2 + a_nb1;
            f32x4 x0 = *(const f32x4 *)ap0;
            f32x4 x1 = *(const f32x4 *)ap1;
            f32x4 x2 = *(const f32x4 *)ap2;
            f32x4 x3 = *(const f32x4 *)ap3;
            f32x4 y0, y1, y2, y3;
            if (op == 0u)      { y0 = x0 + vy; y1 = x1 + vy; y2 = x2 + vy; y3 = x3 + vy; }
            else if (op == 1u) { y0 = x0 - vy; y1 = x1 - vy; y2 = x2 - vy; y3 = x3 - vy; }
            else if (op == 2u) { y0 = x0 * vy; y1 = x1 * vy; y2 = x2 * vy; y3 = x3 * vy; }
            else               { y0 = x0 / vy; y1 = x1 / vy; y2 = x2 / vy; y3 = x3 / vy; }
            u8 * dp0 = dst + (u64)(r0 + 0u) * d_nb1 + col_b;
            *(f32x4 *)(dp0)               = y0;
            *(f32x4 *)(dp0 + d_nb1)       = y1;
            *(f32x4 *)(dp0 + d_nb1 * 2u)  = y2;
            *(f32x4 *)(dp0 + d_nb1 * 3u)  = y3;
        } else {
            for (u32 k = 0u; k < 4u && (r0 + k) < ne1; ++k) {
                f32x4 x = *(const f32x4 *)(a + (u64)(r0 + k) * a_nb1 + col_b);
                f32x4 y = (op == 0u) ? (x + vy) : (op == 1u) ? (x - vy) : (op == 2u) ? (x * vy) : (x / vy);
                *(f32x4 *)(dst + (u64)(r0 + k) * d_nb1 + col_b) = y;
            }
        }
        return;
    }
    for (u32 k = 0u; k < 4u && (r0 + k) < rows; ++k) {
        u32 rw = r0 + k;
        u32 i1 = rw % ne1;
        u32 rt = rw / ne1;
        u32 i2 = rt % ne2;
        u32 i3 = rt / ne2;
        f32x4 x = *(const f32x4 *)(a + (u64)i1 * a_nb1 + (u64)i2 * a_nb2 + (u64)i3 * a_nb3 + col_b);
        f32x4 y = (op == 0u) ? (x + vy) : (op == 1u) ? (x - vy) : (op == 2u) ? (x * vy) : (x / vy);
        *(f32x4 *)(dst + (u64)i1 * d_nb1 + (u64)i2 * d_nb2 + (u64)i3 * d_nb3 + col_b) = y;
    }"""
    # k_mall_binary_row_f32_v4_r4 removed (covered by elem.py)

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
    const u32 ty    = WG_Y();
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
                    sv = *(const f32x4_a4_ *)(sb + (u64)(ct - 3u) * s_nb1 + (u64)rr0 * 4u);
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
                        sv = *(const f32x4_a4_ *)(sb + (u64)(ct - 3u) * s_nb1 + (u64)rr0 * 4u);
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
        if (tt0 + 0u < nt) *(f32x4 *)(db + (u64)(tt0 + 0u) * d_nb1 + (u64)rr0 * 4u) = y0;
        if (tt0 + 1u < nt) *(f32x4 *)(db + (u64)(tt0 + 1u) * d_nb1 + (u64)rr0 * 4u) = y1;
        if (tt0 + 2u < nt) *(f32x4 *)(db + (u64)(tt0 + 2u) * d_nb1 + (u64)rr0 * 4u) = y2;
        if (tt0 + 3u < nt) *(f32x4 *)(db + (u64)(tt0 + 3u) * d_nb1 + (u64)rr0 * 4u) = y3;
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


    # =========================================================================
    # 9. MALL-PEAK MoE n=1 MULTI-ROW DECODE (bx=64, 4 rows/wave, 8 rows/WG)
    #    Formats: q4_0, q4_k (8L b128), q8_0 (2L b128), bf16 (s_rot b128)
    # =========================================================================
    moe_params = [
        "const u8 * as", "const u8 * b", "u8 * c", "const i32 * ids",
        "u32 n", "u32 k", "u32 n_slots", "u32 n_tokens", "u32 b_ne1",
        "u64 ids_nb0", "u64 ids_nb1", "u64 a_nb1", "u64 a_nb2",
        "u64 b_nb1", "u64 b_nb2", "u64 c_nb0", "u64 c_nb1", "u64 c_nb2"
    ]

    def moe_r4_prologue(row_bytes_expr):
        return f"""    const u32 lane = LID_X() & 31u;
    const u32 wid  = uni_u32_(LID_X() >> 5);
    const u32 n4   = (n + 3u) >> 2;
    const u64 total = (u64)n4 * n_slots * n_tokens;
    const u64 wave  = (u64)WG_X() * 2u + wid;
    if (wave >= total) return;
    u32 t = (u32)wave;
    const u32 ni0   = uni_u32_((t % n4) * 4u); t /= n4;
    const u32 slot  = uni_u32_(t % n_slots);
    const u32 token = uni_u32_(t / n_slots);
    const bool has1 = (ni0 + 1u < n);
    const bool has2 = (ni0 + 2u < n);
    const bool has3 = (ni0 + 3u < n);
    const i32 expert = (i32)uni_u32_((u32)(*(const i32 *)((const u8 *)ids + (u64)slot * ids_nb0 + (u64)token * ids_nb1)));
    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    if (expert >= 0) {{
        const u32 rbytes = {row_bytes_expr};
        const u8 * a0 = as + (u64)ni0 * a_nb1 + (u64)(u32)expert * a_nb2;
        __amdgpu_buffer_rsrc_t ra0 = w12_mall_buf_rsrc_(a0, rbytes);
        __amdgpu_buffer_rsrc_t ra1 = w12_mall_buf_rsrc_(has1 ? (a0 + a_nb1)      : a0, rbytes);
        __amdgpu_buffer_rsrc_t ra2 = w12_mall_buf_rsrc_(has2 ? (a0 + a_nb1 * 2u) : a0, rbytes);
        __amdgpu_buffer_rsrc_t ra3 = w12_mall_buf_rsrc_(has3 ? (a0 + a_nb1 * 3u) : a0, rbytes);
        const float * bf = (const float *)(b + (u64)(slot % b_ne1) * b_nb1 + (u64)token * b_nb2);"""

    moe_r4_epilogue = """    }
    float s0, s1, s2, s3;
    w12_mall_warp_sum4_dpp_(&s0, &s1, &s2, &s3, acc0, acc1, acc2, acc3);
    if (lane == 0u) {
        u64 base = (u64)slot * c_nb1 + (u64)token * c_nb2;
        *(float *)(c + (u64)(ni0 + 0u) * c_nb0 + base) = (expert >= 0) ? s0 : 0.0f;
        if (has1) *(float *)(c + (u64)(ni0 + 1u) * c_nb0 + base) = (expert >= 0) ? s1 : 0.0f;
        if (has2) *(float *)(c + (u64)(ni0 + 2u) * c_nb0 + base) = (expert >= 0) ? s2 : 0.0f;
        if (has3) *(float *)(c + (u64)(ni0 + 3u) * c_nb0 + base) = (expert >= 0) ? s3 : 0.0f;
    }"""

    for csfx, ld in (("", "w12_mall_ld_rt"),):
        # --- 9A) MoE Q4_0 ---
        body_moe_q40 = f"""{moe_r4_prologue("(k >> 5) * 18u")}
        const u32 nblocks = k >> 5;
        const u32 nsteps  = nblocks >> 4;
        const u32 bi_l    = lane >> 1;
        const u32 half    = lane & 1u;
        const u32 q_add   = 2u + half * 8u;
        if (nsteps > 0u) {{
            u32 b_c = bi_l;
            u32 o_c = b_c * 18u;
            u16   d0_c = {ld}_b16_(ra0, o_c), d1_c = {ld}_b16_(ra1, o_c);
            u16   d2_c = {ld}_b16_(ra2, o_c), d3_c = {ld}_b16_(ra3, o_c);
            u32x2 q0_c = {ld}_b64_(ra0, o_c + q_add), q1_c = {ld}_b64_(ra1, o_c + q_add);
            u32x2 q2_c = {ld}_b64_(ra2, o_c + q_add), q3_c = {ld}_b64_(ra3, o_c + q_add);
            #pragma clang loop unroll(disable)
            for (u32 s = 1u; s < nsteps; ++s) {{
                u32 b_n = s * 16u + bi_l;
                u32 o_n = b_n * 18u;
                u16   d0_n = {ld}_b16_(ra0, o_n), d1_n = {ld}_b16_(ra1, o_n);
                u16   d2_n = {ld}_b16_(ra2, o_n), d3_n = {ld}_b16_(ra3, o_n);
                u32x2 q0_n = {ld}_b64_(ra0, o_n + q_add), q1_n = {ld}_b64_(ra1, o_n + q_add);
                u32x2 q2_n = {ld}_b64_(ra2, o_n + q_add), q3_n = {ld}_b64_(ra3, o_n + q_add);
                __builtin_amdgcn_sched_barrier(0);
{q40_comp}
                b_c = b_n; d0_c = d0_n; d1_c = d1_n; d2_c = d2_n; d3_c = d3_n;
                q0_c = q0_n; q1_c = q1_n; q2_c = q2_n; q3_c = q3_n;
            }}
{q40_comp}
        }}
        for (u32 b_c = (nsteps << 4) + bi_l; b_c < nblocks; b_c += 16u) {{
            u32 o_c = b_c * 18u;
            u16   d0_c = {ld}_b16_(ra0, o_c), d1_c = {ld}_b16_(ra1, o_c);
            u16   d2_c = {ld}_b16_(ra2, o_c), d3_c = {ld}_b16_(ra3, o_c);
            u32x2 q0_c = {ld}_b64_(ra0, o_c + q_add), q1_c = {ld}_b64_(ra1, o_c + q_add);
            u32x2 q2_c = {ld}_b64_(ra2, o_c + q_add), q3_c = {ld}_b64_(ra3, o_c + q_add);
{q40_comp}
        }}
{moe_r4_epilogue}"""
        # Legacy k_mall_moe_r4_q4_0 removed (-1; superseded by Wave 14 k_moe_down_wsum_m1_q4_0)

        # --- 9B) MoE Q4_K ---
        body_moe_q4k = f"""{moe_r4_prologue("(k >> 8) * 144u")}
        const u32 nblocks = k >> 8;
        const u32 nsteps  = nblocks >> 2;
        const u32 sb      = lane >> 3;
        const u32 g       = lane & 7u;
        const u32 chunk   = g >> 1;
        const u32 half    = g & 1u;
        const u32 sc_sh   = (chunk & 1u) * 16u;
        const u32 q_off   = 16u + chunk * 32u + half * 16u;
        const u32 b_off   = chunk * 64u + half * 16u;
        #pragma clang loop unroll(disable)
        for (u32 s = 0u; s < nsteps; ++s) {{
            u32 i_c = s * 4u + sb;
            u32 o_c = i_c * 144u;
            u32x4 h0_c = {ld}_b128_(ra0, o_c), h1_c = {ld}_b128_(ra1, o_c);
            u32x4 h2_c = {ld}_b128_(ra2, o_c), h3_c = {ld}_b128_(ra3, o_c);
            u32x4 q0_c = {ld}_b128_(ra0, o_c + q_off), q1_c = {ld}_b128_(ra1, o_c + q_off);
            u32x4 q2_c = {ld}_b128_(ra2, o_c + q_off), q3_c = {ld}_b128_(ra3, o_c + q_off);
            __builtin_amdgcn_sched_barrier(0);
{q4k_comp}
        }}
        {{
            u32 i_c = (nsteps << 2) + sb;
            if (i_c < nblocks) {{
                u32 o_c = i_c * 144u;
                u32x4 h0_c = {ld}_b128_(ra0, o_c), h1_c = {ld}_b128_(ra1, o_c);
                u32x4 h2_c = {ld}_b128_(ra2, o_c), h3_c = {ld}_b128_(ra3, o_c);
                u32x4 q0_c = {ld}_b128_(ra0, o_c + q_off), q1_c = {ld}_b128_(ra1, o_c + q_off);
                u32x4 q2_c = {ld}_b128_(ra2, o_c + q_off), q3_c = {ld}_b128_(ra3, o_c + q_off);
{q4k_comp}
            }}
        }}
{moe_r4_epilogue}"""
        # Legacy k_mall_moe_r4_q4_k removed (-1; superseded by Wave 14 k_moe_down_wsum_m1_q4_k)

        # --- 9D) MoE BF16 ---
        bf16_moe_comp = """        const float * bp_ = bf + i_c * 8u;
        f32x4 ba_ = *(const f32x4 *)(bp_ + 0u), bb_ = *(const f32x4 *)(bp_ + 4u);
        #define W12_BF16_ONE_(ACC_, W_) do { \\
            (ACC_) += bf16_to_f32((u16)(W_)[0])*ba_[0] + bf16_to_f32((u16)((W_)[0]>>16))*ba_[1] \\
                    + bf16_to_f32((u16)(W_)[1])*ba_[2] + bf16_to_f32((u16)((W_)[1]>>16))*ba_[3] \\
                    + bf16_to_f32((u16)(W_)[2])*bb_[0] + bf16_to_f32((u16)((W_)[2]>>16))*bb_[1] \\
                    + bf16_to_f32((u16)(W_)[3])*bb_[2] + bf16_to_f32((u16)((W_)[3]>>16))*bb_[3]; \\
        } while (0)
        W12_BF16_ONE_(acc0, w0_c);
        W12_BF16_ONE_(acc1, w1_c);
        W12_BF16_ONE_(acc2, w2_c);
        W12_BF16_ONE_(acc3, w3_c);
        #undef W12_BF16_ONE_"""
        body_moe_bf16 = f"""{moe_r4_prologue("k * 2u")}
        const u32 nsteps = k >> 8;
        const u32 s_rot  = (nsteps >= 8u) ? (((ni0 + (u32)expert * 5u) * 3u) & 7u) : 0u;
        if (nsteps > 0u) {{
            u32 sc_ = s_rot; if (sc_ >= nsteps) sc_ -= nsteps;
            u32 i_c = sc_ * 32u + lane;
            u32 o_c = i_c * 16u;
            u32x4 w0_c = {ld}_b128_(ra0, o_c), w1_c = {ld}_b128_(ra1, o_c);
            u32x4 w2_c = {ld}_b128_(ra2, o_c), w3_c = {ld}_b128_(ra3, o_c);
            #pragma clang loop unroll(disable)
            for (u32 s = 1u; s < nsteps; ++s) {{
                u32 sn_ = s + s_rot; if (sn_ >= nsteps) sn_ -= nsteps;
                u32 i_n = sn_ * 32u + lane;
                u32 o_n = i_n * 16u;
                u32x4 w0_n = {ld}_b128_(ra0, o_n), w1_n = {ld}_b128_(ra1, o_n);
                u32x4 w2_n = {ld}_b128_(ra2, o_n), w3_n = {ld}_b128_(ra3, o_n);
                __builtin_amdgcn_sched_barrier(0);
{bf16_moe_comp}
                i_c = i_n; w0_c = w0_n; w1_c = w1_n; w2_c = w2_n; w3_c = w3_n;
            }}
{bf16_moe_comp}
        }}
        for (u32 kk = (nsteps << 8) + lane; kk < k; kk += 32u) {{
            float bv_ = bf[kk];
            acc0 += bf16_to_f32({ld}_b16_(ra0, kk * 2u)) * bv_;
            acc1 += bf16_to_f32({ld}_b16_(ra1, kk * 2u)) * bv_;
            acc2 += bf16_to_f32({ld}_b16_(ra2, kk * 2u)) * bv_;
            acc3 += bf16_to_f32({ld}_b16_(ra3, kk * 2u)) * bv_;
        }}
{moe_r4_epilogue}"""
        # k_mall_moe_r4_bf16 removed (consolidated into moe.py / k_mm_id_generic)

    return out
