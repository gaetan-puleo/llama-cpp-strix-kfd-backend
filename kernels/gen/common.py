"""Shared prelude, dequantization helpers, quant metadata, and emit_kernel()."""

from __future__ import annotations

import math
import re
import sys
from pathlib import Path
from string import Template

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def pack_bytes(vals):
    v = 0
    for i, x in enumerate(vals):
        v |= (x & 0xff) << (8 * i)
    return v

IQ4NL_LO = pack_bytes([-127, -104, -83, -65])

IQ4NL_HI = pack_bytes([-49, -35, -22, -10])

IQ4NL_LO2 = pack_bytes([1, 13, 25, 38])

IQ4NL_HI2 = pack_bytes([53, 69, 89, 113])

FP4_LO = pack_bytes([0, 1, 2, 3, 4, 6, 8, 12])

FP4_HI = pack_bytes([0, -1, -2, -3, -4, -6, -8, -12])

PRELUDE = r"""
/* Freestanding AMDGPU kernel support (no libc, no HIP headers). */
typedef unsigned char u8;
typedef signed char i8;
typedef unsigned short u16;
typedef short i16;
typedef unsigned int u32;
typedef int i32;
typedef unsigned long u64;
typedef long i64;
typedef _Float16 f16;
typedef _Bool bool;
#define true 1
#define false 0
typedef float f32x4 __attribute__((ext_vector_type(4)));
typedef float f32x8 __attribute__((ext_vector_type(8)));
typedef unsigned int u32x2 __attribute__((ext_vector_type(2)));
typedef unsigned int u32x4 __attribute__((ext_vector_type(4)));
static inline u32 pack_f16x2_(float a, float b) {
    union { u16 u[2]; f16 f[2]; u32 w; } v;
    v.f[0] = (f16) a; v.f[1] = (f16) b;
    return v.w;
}
typedef _Float16 f16x16 __attribute__((ext_vector_type(16)));
typedef i16 i16x16 __attribute__((ext_vector_type(16)));

static inline u16 f32_to_bf16_u16_(float a) {
    union { float f; u32 u; } v;
    v.f = a;
    if ((v.u & 0x7fffffffu) > 0x7f800000u) return (u16)((v.u >> 16) | 0x0040u);
    u32 r = v.u + 0x7fffu + ((v.u >> 16) & 1u);
    return (u16)(r >> 16);
}
static inline u32 pack_bf16x2_(float a, float b) {
    return (u32)f32_to_bf16_u16_(a) | ((u32)f32_to_bf16_u16_(b) << 16);
}

static inline f16x16 lds_load_f16x16_(const __attribute__((address_space(3))) f16 * p) {
    const __attribute__((address_space(3))) u32x4 * vp = (const __attribute__((address_space(3))) u32x4 *) p;
    u32x4 lo = vp[0], hi = vp[1];
    union { u32 u[8]; f16x16 f; } r;
    r.u[0] = lo[0]; r.u[1] = lo[1]; r.u[2] = lo[2]; r.u[3] = lo[3];
    r.u[4] = hi[0]; r.u[5] = hi[1]; r.u[6] = hi[2]; r.u[7] = hi[3];
    return r.f;
}
static inline f16x16 lds_load_f16x16_b64_(const __attribute__((address_space(3))) f16 * p) {
    const __attribute__((address_space(3))) u32x2 * vp = (const __attribute__((address_space(3))) u32x2 *) p;
    u32x2 a0 = vp[0], a1 = vp[1], a2 = vp[2], a3 = vp[3];
    union { u32 u[8]; f16x16 f; } r;
    r.u[0] = a0[0]; r.u[1] = a0[1]; r.u[2] = a1[0]; r.u[3] = a1[1];
    r.u[4] = a2[0]; r.u[5] = a2[1]; r.u[6] = a3[0]; r.u[7] = a3[1];
    return r.f;
}
static inline u32 w11_warp_min_u32_(u32 v, u32 lane) {
    u32 o;
    o = (u32)__builtin_amdgcn_ds_bpermute((int)((lane ^ 16u) * 4u), (int)v); if (o < v) v = o;
    o = (u32)__builtin_amdgcn_ds_bpermute((int)((lane ^  8u) * 4u), (int)v); if (o < v) v = o;
    o = (u32)__builtin_amdgcn_ds_bpermute((int)((lane ^  4u) * 4u), (int)v); if (o < v) v = o;
    o = (u32)__builtin_amdgcn_ds_bpermute((int)((lane ^  2u) * 4u), (int)v); if (o < v) v = o;
    o = (u32)__builtin_amdgcn_ds_bpermute((int)((lane ^  1u) * 4u), (int)v); if (o < v) v = o;
    return v;
}
static inline u32 w11_warp_max_u32_(u32 v, u32 lane) {
    u32 o;
    o = (u32)__builtin_amdgcn_ds_bpermute((int)((lane ^ 16u) * 4u), (int)v); if (o > v) v = o;
    o = (u32)__builtin_amdgcn_ds_bpermute((int)((lane ^  8u) * 4u), (int)v); if (o > v) v = o;
    o = (u32)__builtin_amdgcn_ds_bpermute((int)((lane ^  4u) * 4u), (int)v); if (o > v) v = o;
    o = (u32)__builtin_amdgcn_ds_bpermute((int)((lane ^  2u) * 4u), (int)v); if (o > v) v = o;
    o = (u32)__builtin_amdgcn_ds_bpermute((int)((lane ^  1u) * 4u), (int)v); if (o > v) v = o;
    return v;
}
static inline f16x16 w14e_ld_q_f16x16_bperm_(
    const float * qp, u32 d0, u32 dk_, bool row_active, u32 lane, u32 half) {
    u32x4 my8 = {0u, 0u, 0u, 0u};
    const u32 d_my = d0 + half * 8u;
    if (row_active && d_my < dk_) {
        if (d_my + 8u <= dk_ && ((((u64)(qp + d_my)) & 15u) == 0u)) {
            f32x4 a_ = *(const f32x4 *)(qp + d_my);
            f32x4 b_ = *(const f32x4 *)(qp + d_my + 4u);
            my8 = (u32x4){pack_f16x2_(a_[0], a_[1]), pack_f16x2_(a_[2], a_[3]),
                          pack_f16x2_(b_[0], b_[1]), pack_f16x2_(b_[2], b_[3])};
        } else {
            float f0 = (d_my + 0u < dk_) ? qp[d_my + 0u] : 0.0f;
            float f1 = (d_my + 1u < dk_) ? qp[d_my + 1u] : 0.0f;
            float f2 = (d_my + 2u < dk_) ? qp[d_my + 2u] : 0.0f;
            float f3 = (d_my + 3u < dk_) ? qp[d_my + 3u] : 0.0f;
            float f4 = (d_my + 4u < dk_) ? qp[d_my + 4u] : 0.0f;
            float f5 = (d_my + 5u < dk_) ? qp[d_my + 5u] : 0.0f;
            float f6 = (d_my + 6u < dk_) ? qp[d_my + 6u] : 0.0f;
            float f7 = (d_my + 7u < dk_) ? qp[d_my + 7u] : 0.0f;
            my8 = (u32x4){pack_f16x2_(f0, f1), pack_f16x2_(f2, f3),
                          pack_f16x2_(f4, f5), pack_f16x2_(f6, f7)};
        }
    }
    int peer = (int)((lane ^ 16u) * 4u);
    u32 o0 = (u32)__builtin_amdgcn_ds_bpermute(peer, (int)my8[0]);
    u32 o1 = (u32)__builtin_amdgcn_ds_bpermute(peer, (int)my8[1]);
    u32 o2 = (u32)__builtin_amdgcn_ds_bpermute(peer, (int)my8[2]);
    u32 o3 = (u32)__builtin_amdgcn_ds_bpermute(peer, (int)my8[3]);
    union { u32 u[8]; f16x16 f; } res;
    if (half == 0u) {
        res.u[0] = my8[0]; res.u[1] = my8[1]; res.u[2] = my8[2]; res.u[3] = my8[3];
        res.u[4] = o0;     res.u[5] = o1;     res.u[6] = o2;     res.u[7] = o3;
    } else {
        res.u[0] = o0;     res.u[1] = o1;     res.u[2] = o2;     res.u[3] = o3;
        res.u[4] = my8[0]; res.u[5] = my8[1]; res.u[6] = my8[2]; res.u[7] = my8[3];
    }
    return res.f;
}
typedef _Float16 f16x2 __attribute__((ext_vector_type(2)));
typedef u32 u32_u __attribute__((aligned(1)));
typedef u64 u64_u __attribute__((aligned(1)));
typedef u32 u32x4_u __attribute__((ext_vector_type(4), aligned(1)));
typedef float f32x4_u __attribute__((ext_vector_type(4), aligned(1)));
typedef u16 u16_u __attribute__((aligned(1)));

static inline u32x4 ld_nt_u32x4_(const u32x4 * p) {
    return __builtin_nontemporal_load((const __attribute__((address_space(1))) u32x4 *) p);
}
static inline f32x4 ld_nt_f32x4_(const f32x4 * p) {
    return __builtin_nontemporal_load((const __attribute__((address_space(1))) f32x4 *) p);
}
static inline u32x4 ld_nt_u32x4_u_(const void * p) {
    return __builtin_nontemporal_load((const __attribute__((address_space(1))) u32x4_u *) p);
}
static inline u32 ld_nt_u32_u_(const void * p) {
    return __builtin_nontemporal_load((const __attribute__((address_space(1))) u32_u *) p);
}
static inline u32x2 ld_nt_u32x2_(const void * p) {
    return __builtin_nontemporal_load((const __attribute__((address_space(1))) u32x2 *) p);
}
static inline u32 ld_nt_u32_(const void * p) {
    return __builtin_nontemporal_load((const __attribute__((address_space(1))) u32 *) p);
}
static inline u16 ld_nt_u16_u_(const void * p) {
    return __builtin_nontemporal_load((const __attribute__((address_space(1))) u16_u *) p);
}
static inline u32 shfl_u32_(u32 v, u32 src_lane) {
    return (u32) __builtin_amdgcn_ds_bpermute((int)(src_lane * 4u), (int)v);
}
static inline void st_nt_f32x4_(f32x4 v, f32x4 * p) {
    __builtin_nontemporal_store(v, (__attribute__((address_space(1))) f32x4 *) p);
}
#define LD_RT_F32X4_(p)   ld_nt_f32x4_(p)
#define LD_RT_U32X4_(p)   ld_nt_u32x4_(p)
#define LD_RT_U32X4_U_(p) ld_nt_u32x4_u_(p)
#define LD_RT_U32X2_(p)   ld_nt_u32x2_(p)
#define LD_RT_U32_(p)     ld_nt_u32_(p)
#define LD_RT_U32_U_(p)   ld_nt_u32_u_(p)
#define LD_RT_U16_U_(p)   ld_nt_u16_u_(p)
#define LD_C_F32X4_(p)    (*(const f32x4 *)(p))
#define LD_C_U32X4_(p)    (*(const u32x4 *)(p))
#define LD_C_U32X4_U_(p)  (*(const u32x4_u *)(p))
#define LD_C_U32X2_(p)    (*(const u32x2 *)(p))
#define LD_C_U32_(p)      (*(const u32 *)(p))
#define LD_C_U32_U_(p)    (*(const u32_u *)(p))
#define LD_C_U16_U_(p)    (*(const u16_u *)(p))
#define LD_GDN_RT_F32X4_(p) (kfd_slc ? ld_nt_f32x4_(p) : *(const f32x4 *)(p))
#define ST_RT_F32X4_(v, p) do { if (kfd_slc) st_nt_f32x4_((v), (p)); else *(p) = (v); } while (0)
static inline f32x4 ld_glc_f32x4_(const f32x4 * p) {
    f32x4 v;
    __asm__ volatile("global_load_b128 %0, %1, off glc\n\ts_waitcnt vmcnt(0)"
                     : "=&v"(v) : "v"((const __attribute__((address_space(1))) f32x4 *)p) : "memory");
    return v;
}
static inline float ld_glc_f32_(const float * p) {
    float v;
    __asm__ volatile("global_load_b32 %0, %1, off glc\n\ts_waitcnt vmcnt(0)"
                     : "=&v"(v) : "v"((const __attribute__((address_space(1))) float *)p) : "memory");
    return v;
}
static inline void ld_glc_f32x4_2_(const f32x4 * p0, const f32x4 * p1, f32x4 * o0, f32x4 * o1) {
    f32x4 v0, v1;
    __asm__ volatile("global_load_b128 %0, %2, off glc\n\tglobal_load_b128 %1, %3, off glc\n\ts_waitcnt vmcnt(0)"
                     : "=&v"(v0), "=&v"(v1)
                     : "v"((const __attribute__((address_space(1))) f32x4 *)p0),
                       "v"((const __attribute__((address_space(1))) f32x4 *)p1)
                     : "memory");
    *o0 = v0; *o1 = v1;
}

static inline u32 pack_f16_mul_i8_(f16 d, i8 q0, i8 q1) {
    f16x2 dv = {d, d};
    f16x2 qv = {(f16) q0, (f16) q1};
    f16x2 rv = dv * qv;
    union { f16x2 f; u32 w; } u;
    u.f = rv;
    return u.w;
}
typedef f16 f16_u __attribute__((aligned(1)));

static inline u32 f8_e4m3_to_h16_fast_(u32 b) {
    u32 s = (b & 0x80u) << 8;
    u32 ax = b & 0x7fu;
    u32 sub_h = __builtin_amdgcn_perm(0x23222120u, 0x1e1c1800u, (ax << 8) | 0x0cu);
    u32 norm_h = (ax + 0x40u) << 7;
    u32 h = (ax < 8u) ? sub_h : ((ax == 0x7fu) ? 0x7e00u : norm_h);
    return s | h;
}

static inline f16 ue4m3_to_f16_fast_(u32 x) {
    u32 ax = x & 0x7fu;
    u32 sub_h = __builtin_amdgcn_perm(0x1f1e1d1cu, 0x1a181400u, (ax << 8) | 0x0cu);
    u32 norm_h = (ax + 0x38u) << 7;
    u32 h = (x == 0x7fu) ? 0u : ((ax < 8u) ? sub_h : norm_h);
    union { u16 u; f16 f; } v;
    v.u = (u16) h;
    return v.f;
}

static inline u32 pack_fp4_pair_(f16x2 dv, u32 n0, u32 n1) {
    u32 sel = 0x000c000cu | ((n0 & 7u) << 8) | ((n1 & 7u) << 24);
    u32 h2 = __builtin_amdgcn_perm(0x4a484644u, 0x42403c00u, sel);
    h2 |= ((n0 & 8u) << 12) | ((n1 & 8u) << 28);
    union { u32 w; f16x2 f; } u;
    u.w = h2;
    u.f = u.f * dv;
    return u.w;
}

static inline float fp4_val_f32_(u32 nib) {
    static const float kfp4[16] = {
        0.0f, 1.0f, 2.0f, 3.0f, 4.0f, 6.0f, 8.0f, 12.0f,
        0.0f, -1.0f, -2.0f, -3.0f, -4.0f, -6.0f, -8.0f, -12.0f
    };
    return kfp4[nib & 15u];
}

static inline u32 pack_fp4_pair_e_(u32 e, f16x2 dv, u32 n0, u32 n1) {
    if (__builtin_expect(e >= 113u && e <= 140u, 1)) return pack_fp4_pair_(dv, n0, n1);
    union { u32 u; float f; } su;
    su.u = (e < 2u) ? (0x00200000u << e) : ((e - 1u) << 23);
    float s = su.f;
    float v0 = fp4_val_f32_(n0) * s;
    float v1 = fp4_val_f32_(n1) * s;
    if (v0 > 65504.0f) v0 = 65504.0f; else if (v0 < -65504.0f) v0 = -65504.0f;
    if (v1 > 65504.0f) v1 = 65504.0f; else if (v1 < -65504.0f) v1 = -65504.0f;
    return pack_f16x2_(v0, v1);
}

/* Branchless 7-inst 4-way SWAR FP4 E2M1 (low or high nibbles of u32) -> 2x f16x2 scaled by dv! */
static inline u32x2 w13c_fp4_lo_f16x4_(u32 qw, f16x2 dv) {
    u32 m4  = qw & 0x07070707u;
    u32 s4  = (qw << 4) & 0x80808080u;
    u32 hi4 = __builtin_amdgcn_perm(0x4a484644u, 0x42403c00u, m4) | s4;
    union { u32 u; f16x2 f; } p0, p1;
    p0.u = __builtin_amdgcn_perm(0u, hi4, 0x01040004u);
    p1.u = __builtin_amdgcn_perm(0u, hi4, 0x03040204u);
    p0.f = p0.f * dv;
    p1.f = p1.f * dv;
    return (u32x2){p0.u, p1.u};
}
static inline u32x2 w13c_fp4_hi_f16x4_(u32 qw, f16x2 dv) {
    u32 m4  = (qw >> 4) & 0x07070707u;
    u32 s4  = qw & 0x80808080u;
    u32 hi4 = __builtin_amdgcn_perm(0x4a484644u, 0x42403c00u, m4) | s4;
    union { u32 u; f16x2 f; } p0, p1;
    p0.u = __builtin_amdgcn_perm(0u, hi4, 0x01040004u);
    p1.u = __builtin_amdgcn_perm(0u, hi4, 0x03040204u);
    p0.f = p0.f * dv;
    p1.f = p1.f * dv;
    return (u32x2){p0.u, p1.u};
}

static inline u32 pack_iq4nl_pair_(f16x2 dv, u32 n0, u32 n1) {
    u32 sel = (n0 & 7u) | ((n1 & 7u) << 8);
    u32 lo = __builtin_amdgcn_perm(@@IQ4NL_HI@@u, @@IQ4NL_LO@@u, sel);
    u32 hi = __builtin_amdgcn_perm(@@IQ4NL_HI2@@u, @@IQ4NL_LO2@@u, sel);
    i8 q0 = (i8) ((n0 & 8u) ? (hi & 255u) : (lo & 255u));
    i8 q1 = (i8) ((n1 & 8u) ? ((hi >> 8) & 255u) : ((lo >> 8) & 255u));
    f16x2 qv = {(f16) q0, (f16) q1};
    union { f16x2 f; u32 w; } u;
    u.f = dv * qv;
    return u.w;
}

static inline u32 pack_f16_fma_u4_(f16x2 dscv, f16x2 dmnv, u32 q0, u32 q1) {
    f16x2 qv = {(f16) (u16) q0, (f16) (u16) q1};
    union { f16x2 f; u32 w; } u;
    u.f = dscv * qv + dmnv;
    return u.w;
}

static inline f16x16 lds_ld2_f16_(const __attribute__((address_space(3))) f16 * p0,
                                  const __attribute__((address_space(3))) f16 * p1) {
    u32x4 lo = *(const __attribute__((address_space(3))) u32x4 *) p0;
    u32x4 hi = *(const __attribute__((address_space(3))) u32x4 *) p1;
    union { u32 u[8]; f16x16 f; } res;
    res.u[0]=lo[0]; res.u[1]=lo[1]; res.u[2]=lo[2]; res.u[3]=lo[3];
    res.u[4]=hi[0]; res.u[5]=hi[1]; res.u[6]=hi[2]; res.u[7]=hi[3];
    return res.f;
}

static inline i16x16 lds_ld2_i16_(const __attribute__((address_space(3))) f16 * p0,
                                  const __attribute__((address_space(3))) f16 * p1) {
    u32x4 lo = *(const __attribute__((address_space(3))) u32x4 *) p0;
    u32x4 hi = *(const __attribute__((address_space(3))) u32x4 *) p1;
    union { u32 u[8]; i16x16 v; } res;
    res.u[0]=lo[0]; res.u[1]=lo[1]; res.u[2]=lo[2]; res.u[3]=lo[3];
    res.u[4]=hi[0]; res.u[5]=hi[1]; res.u[6]=hi[2]; res.u[7]=hi[3];
    return res.v;
}

static inline u32 pack_f16_fma_u4_sc_(f16 dl, f16 ml, u32 q0, u32 q1) {
    f16x2 dv = {dl, dl};
    f16x2 mv = {ml, ml};
    f16x2 qv = {(f16) q0, (f16) q1};
    f16x2 rv = dv * qv + mv;
    union { f16x2 f; u32 w; } u;
    u.f = rv;
    return u.w;
}

static inline i16x16 lds_load_i16x16_(const __attribute__((address_space(3))) f16 * p) {
    u32x4 lo = *(const __attribute__((address_space(3))) u32x4 *)(p);
    u32x4 hi = *(const __attribute__((address_space(3))) u32x4 *)(p + 8u);
    union { u32 u[8]; i16x16 f; } res;
    res.u[0] = lo[0]; res.u[1] = lo[1]; res.u[2] = lo[2]; res.u[3] = lo[3];
    res.u[4] = hi[0]; res.u[5] = hi[1]; res.u[6] = hi[2]; res.u[7] = hi[3];
    return res.f;
}

static inline f16x16 lds_load_f16x16_bk64_(const __attribute__((address_space(3))) f16 * base, u32 r, u32 ks) {
    const u32 sw = (r >> 1) & 7u;
    const u32 c0 = (ks >> 3) ^ sw;
    const u32 c1 = ((ks >> 3) + 1u) ^ sw;
    u32x4 lo = *(const __attribute__((address_space(3))) u32x4 *)(base + r * 64u + c0 * 8u);
    u32x4 hi = *(const __attribute__((address_space(3))) u32x4 *)(base + r * 64u + c1 * 8u);
    union { u32 u[8]; f16x16 f; } res;
    res.u[0] = lo[0]; res.u[1] = lo[1]; res.u[2] = lo[2]; res.u[3] = lo[3];
    res.u[4] = hi[0]; res.u[5] = hi[1]; res.u[6] = hi[2]; res.u[7] = hi[3];
    return res.f;
}

static inline f16x16 lds_load_f16x16_pad40_(const __attribute__((address_space(3))) f16 * row_ptr, u32 ks) {
    const __attribute__((address_space(3))) u32x4 * vp = (const __attribute__((address_space(3))) u32x4 *)(row_ptr + ks);
    u32x4 lo = vp[0], hi = vp[1];
    union { u32 u[8]; f16x16 f; } res;
    res.u[0] = lo[0]; res.u[1] = lo[1]; res.u[2] = lo[2]; res.u[3] = lo[3];
    res.u[4] = hi[0]; res.u[5] = hi[1]; res.u[6] = hi[2]; res.u[7] = hi[3];
    return res.f;
}

static inline i16x16 lds_load_i16x16_bk64_(const __attribute__((address_space(3))) f16 * base, u32 r, u32 ks) {
    const u32 sw = (r >> 1) & 7u;
    const u32 c0 = (ks >> 3) ^ sw;
    const u32 c1 = ((ks >> 3) + 1u) ^ sw;
    u32x4 lo = *(const __attribute__((address_space(3))) u32x4 *)(base + r * 64u + c0 * 8u);
    u32x4 hi = *(const __attribute__((address_space(3))) u32x4 *)(base + r * 64u + c1 * 8u);
    union { u32 u[8]; i16x16 v; } res;
    res.u[0] = lo[0]; res.u[1] = lo[1]; res.u[2] = lo[2]; res.u[3] = lo[3];
    res.u[4] = hi[0]; res.u[5] = hi[1]; res.u[6] = hi[2]; res.u[7] = hi[3];
    return res.v;
}

static inline i16x16 lds_load_i16x16_bk128_(const __attribute__((address_space(3))) f16 * base, u32 r, u32 ks) {
    u32 g0 = ((ks >> 3) ^ (r & 15u));
    u32 g1 = (((ks >> 3) + 1u) ^ (r & 15u));
    u32x4 v0 = *(const __attribute__((address_space(3))) u32x4 *)(base + r * 128u + g0 * 8u);
    u32x4 v1 = *(const __attribute__((address_space(3))) u32x4 *)(base + r * 128u + g1 * 8u);
    union { u32 u[8]; i16x16 h; } u;
    u.u[0]=v0[0]; u.u[1]=v0[1]; u.u[2]=v0[2]; u.u[3]=v0[3];
    u.u[4]=v1[0]; u.u[5]=v1[1]; u.u[6]=v1[2]; u.u[7]=v1[3];
    return u.h;
}

static inline f16x16 lds_load_f16x16_bk128_(const __attribute__((address_space(3))) f16 * base, u32 r, u32 ks) {
    u32 g0 = ((ks >> 3) ^ (r & 15u));
    u32 g1 = (((ks >> 3) + 1u) ^ (r & 15u));
    u32x4 v0 = *(const __attribute__((address_space(3))) u32x4 *)(base + r * 128u + g0 * 8u);
    u32x4 v1 = *(const __attribute__((address_space(3))) u32x4 *)(base + r * 128u + g1 * 8u);
    union { u32 u[8]; f16x16 h; } u;
    u.u[0]=v0[0]; u.u[1]=v0[1]; u.u[2]=v0[2]; u.u[3]=v0[3];
    u.u[4]=v1[0]; u.u[5]=v1[1]; u.u[6]=v1[2]; u.u[7]=v1[3];
    return u.h;
}

static inline i16x16 lds_load_i16x16_pad40_(const __attribute__((address_space(3))) f16 * row_ptr, u32 ks) {
    const __attribute__((address_space(3))) u32x4 * vp = (const __attribute__((address_space(3))) u32x4 *)(row_ptr + ks);
    u32x4 lo = vp[0], hi = vp[1];
    union { u32 u[8]; i16x16 v; } res;
    res.u[0] = lo[0]; res.u[1] = lo[1]; res.u[2] = lo[2]; res.u[3] = lo[3];
    res.u[4] = hi[0]; res.u[5] = hi[1]; res.u[6] = hi[2]; res.u[7] = hi[3];
    return res.v;
}

static inline f16x16 lds_load_f16x16_bk32_(const __attribute__((address_space(3))) f16 * base, u32 r, u32 ks) {
    const u32 sw = (r >> 2) & 3u;
    const u32 c0 = (ks >> 3) ^ sw;
    const u32 c1 = ((ks >> 3) + 1u) ^ sw;
    u32x4 lo = *(const __attribute__((address_space(3))) u32x4 *)(base + r * 32u + c0 * 8u);
    u32x4 hi = *(const __attribute__((address_space(3))) u32x4 *)(base + r * 32u + c1 * 8u);
    union { u32 u[8]; f16x16 f; } res;
    res.u[0] = lo[0]; res.u[1] = lo[1]; res.u[2] = lo[2]; res.u[3] = lo[3];
    res.u[4] = hi[0]; res.u[5] = hi[1]; res.u[6] = hi[2]; res.u[7] = hi[3];
    return res.f;
}

static inline f16x16 wmma_acc_to_f16x16_(f32x8 acc, u32 lane) {
    // Converts a wave32 WMMA C/D accumulator (lane_rc=row, lane_half=even/odd cols 0..15)
    // into the replicated f16x16 A-fragment (every lane_rc holds all 16 cols 0..15)!
    u32 p0 = pack_f16x2_(acc[0], acc[1]);
    u32 p1 = pack_f16x2_(acc[2], acc[3]);
    u32 p2 = pack_f16x2_(acc[4], acc[5]);
    u32 p3 = pack_f16x2_(acc[6], acc[7]);
    int peer = (int)((lane ^ 16u) * 4u);
    u32 o0 = (u32) __builtin_amdgcn_ds_bpermute(peer, (int) p0);
    u32 o1 = (u32) __builtin_amdgcn_ds_bpermute(peer, (int) p1);
    u32 o2 = (u32) __builtin_amdgcn_ds_bpermute(peer, (int) p2);
    u32 o3 = (u32) __builtin_amdgcn_ds_bpermute(peer, (int) p3);
    const bool hi = (lane >= 16u);
    u32 e0 = hi ? o0 : p0, d0 = hi ? p0 : o0;
    u32 e1 = hi ? o1 : p1, d1 = hi ? p1 : o1;
    u32 e2 = hi ? o2 : p2, d2 = hi ? p2 : o2;
    u32 e3 = hi ? o3 : p3, d3 = hi ? p3 : o3;
    // Interleave even (e) and odd (d) f16s: (e_lo, d_lo), (e_hi, d_hi)
    union { u32 u[8]; f16x16 f; } r;
    r.u[0] = (e0 & 0xffffu) | (d0 << 16);
    r.u[1] = (e0 >> 16)     | (d0 & 0xffff0000u);
    r.u[2] = (e1 & 0xffffu) | (d1 << 16);
    r.u[3] = (e1 >> 16)     | (d1 & 0xffff0000u);
    r.u[4] = (e2 & 0xffffu) | (d2 << 16);
    r.u[5] = (e2 >> 16)     | (d2 & 0xffff0000u);
    r.u[6] = (e3 & 0xffffu) | (d3 << 16);
    r.u[7] = (e3 >> 16)     | (d3 & 0xffff0000u);
    return r.f;
}

static inline f16x16 lds_load_f16x16_bk64_s_(const __attribute__((address_space(3))) f16 * base, u32 r, u32 ks) {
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

static inline f16x16 lds_load_f16x16_bk32_s_(const __attribute__((address_space(3))) f16 * base, u32 r, u32 ks) {
    const u32 sw = (r >> 1) & 3u;
    const u32 c0 = (ks >> 3) ^ sw;
    const u32 c1 = ((ks >> 3) + 1u) ^ sw;
    u32x4 lo = *(const __attribute__((address_space(3))) u32x4 *)(base + r * 32u + c0 * 8u);
    u32x4 hi = *(const __attribute__((address_space(3))) u32x4 *)(base + r * 32u + c1 * 8u);
    union { u32 u[8]; f16x16 f; } res;
    res.u[0] = lo[0]; res.u[1] = lo[1]; res.u[2] = lo[2]; res.u[3] = lo[3];
    res.u[4] = hi[0]; res.u[5] = hi[1]; res.u[6] = hi[2]; res.u[7] = hi[3];
    return res.f;
}

static inline i16x16 lds_load_i16x16_bk32_s_(const __attribute__((address_space(3))) f16 * base, u32 r, u32 ks) {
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

static inline f16x16 lds_load_f16x16_bk32_s2_(const __attribute__((address_space(3))) f16 * base, u32 r, u32 ks) {
    const u32 sw = (r & 2u) | ((r >> 2) & 1u);
    const u32 c0 = (ks >> 3) ^ sw;
    const u32 c1 = ((ks >> 3) + 1u) ^ sw;
    u32x4 lo = *(const __attribute__((address_space(3))) u32x4 *)(base + r * 32u + c0 * 8u);
    u32x4 hi = *(const __attribute__((address_space(3))) u32x4 *)(base + r * 32u + c1 * 8u);
    union { u32 u[8]; f16x16 f; } res;
    res.u[0] = lo[0]; res.u[1] = lo[1]; res.u[2] = lo[2]; res.u[3] = lo[3];
    res.u[4] = hi[0]; res.u[5] = hi[1]; res.u[6] = hi[2]; res.u[7] = hi[3];
    return res.f;
}

// 6-instruction IEEE-754 FP16 magic 0x6400 + v_perm_b32 dequant (4x fewer VALU ops!)
static inline u32x2 w9b_pack_q8_(u32 w, f16x2 d2) {
    u32 u = w ^ 0x80808080u;
    f16x2 off = {(f16)-1152.0f, (f16)-1152.0f};
    union { u32 u; f16x2 f; } ua, ub;
    ua.u = __builtin_amdgcn_perm(0x64006400u, u, 0x05010500u);
    ub.u = __builtin_amdgcn_perm(0x64006400u, u, 0x05030502u);
    ua.f = (ua.f + off) * d2;
    ub.f = (ub.f + off) * d2;
    return (u32x2){ua.u, ub.u};
}
static inline u32x2 w9b_pack_q4_lo_(u32 w, f16x2 d2) {
    u32 u = w & 0x0f0f0f0fu;
    f16x2 off = {(f16)-1032.0f, (f16)-1032.0f};
    union { u32 u; f16x2 f; } ua, ub;
    ua.u = __builtin_amdgcn_perm(0x64006400u, u, 0x05010500u);
    ub.u = __builtin_amdgcn_perm(0x64006400u, u, 0x05030502u);
    ua.f = (ua.f + off) * d2;
    ub.f = (ub.f + off) * d2;
    return (u32x2){ua.u, ub.u};
}
static inline u32x2 w9b_pack_q4_hi_(u32 w, f16x2 d2) {
    u32 u = (w >> 4) & 0x0f0f0f0fu;
    f16x2 off = {(f16)-1032.0f, (f16)-1032.0f};
    union { u32 u; f16x2 f; } ua, ub;
    ua.u = __builtin_amdgcn_perm(0x64006400u, u, 0x05010500u);
    ub.u = __builtin_amdgcn_perm(0x64006400u, u, 0x05030502u);
    ua.f = (ua.f + off) * d2;
    ub.f = (ub.f + off) * d2;
    return (u32x2){ua.u, ub.u};
}
static inline u32x2 w9b_pack_u8_fma_(u32 u, f16x2 dl2, f16x2 ml2) {
    f16x2 off = {(f16)-1024.0f, (f16)-1024.0f};
    union { u32 u; f16x2 f; } ua, ub;
    ua.u = __builtin_amdgcn_perm(0x64006400u, u, 0x05010500u);
    ub.u = __builtin_amdgcn_perm(0x64006400u, u, 0x05030502u);
    ua.f = (ua.f + off) * dl2 + ml2;
    ub.f = (ub.f + off) * dl2 + ml2;
    return (u32x2){ua.u, ub.u};
}

static inline void lds_store_f16x16_bk32_s_(__attribute__((address_space(3))) f16 * base, u32 r, u32 ks, f16x16 val) {
    union { f16x16 f; u32x4 v[2]; } u;
    u.f = val;
    const u32 sw = (r >> 1) & 3u;
    const u32 c0 = (ks >> 3) ^ sw;
    const u32 c1 = ((ks >> 3) + 1u) ^ sw;
    *(__attribute__((address_space(3))) u32x4 *)(base + r * 32u + c0 * 8u) = u.v[0];
    *(__attribute__((address_space(3))) u32x4 *)(base + r * 32u + c1 * 8u) = u.v[1];
}


static inline f16x16 lds_load_f16x16_bk256_(const __attribute__((address_space(3))) f16 * base, u32 r, u32 ks) {
    const u32 sw = r & 7u;
    const u32 g0 = (ks >> 3) ^ sw;
    const u32 g1 = ((ks >> 3) + 1u) ^ sw;
    u32x4 v0 = *(const __attribute__((address_space(3))) u32x4 *)(base + r * 256u + g0 * 8u);
    u32x4 v1 = *(const __attribute__((address_space(3))) u32x4 *)(base + r * 256u + g1 * 8u);
    union { u32 u[8]; f16x16 f; } res;
    res.u[0] = v0[0]; res.u[1] = v0[1]; res.u[2] = v0[2]; res.u[3] = v0[3];
    res.u[4] = v1[0]; res.u[5] = v1[1]; res.u[6] = v1[2]; res.u[7] = v1[3];
    return res.f;
}

static inline f16x16 lds_load_f16x16_bk16_(const __attribute__((address_space(3))) f16 * base, u32 r) {
    const u32 sw = (r >> 2) & 1u;
    u32x4 v0 = *(const __attribute__((address_space(3))) u32x4 *)(base + r * 16u + sw * 8u);
    u32x4 v1 = *(const __attribute__((address_space(3))) u32x4 *)(base + r * 16u + (1u ^ sw) * 8u);
    union { u32 u[8]; f16x16 f; } res;
    res.u[0] = v0[0]; res.u[1] = v0[1]; res.u[2] = v0[2]; res.u[3] = v0[3];
    res.u[4] = v1[0]; res.u[5] = v1[1]; res.u[6] = v1[2]; res.u[7] = v1[3];
    return res.f;
}

static inline f16x16 global_load_f16x16_(const f16 * p) {
    const u32x4 * vp = (const u32x4 *) p;
    u32x4 lo = vp[0], hi = vp[1];
    union { u32 u[8]; f16x16 f; } res;
    res.u[0] = lo[0]; res.u[1] = lo[1]; res.u[2] = lo[2]; res.u[3] = lo[3];
    res.u[4] = hi[0]; res.u[5] = hi[1]; res.u[6] = hi[2]; res.u[7] = hi[3];
    return res.f;
}

static inline float exp2f_hw_(float x) {
    float r;
    __asm__("v_exp_f32 %0, %1" : "=v"(r) : "v"(x));
    return r;
}

static inline float fmax_hw_(float a, float b) {
    float r;
    __asm__("v_max_f32 %0, %1, %2" : "=v"(r) : "v"(a), "v"(b));
    return r;
}

static inline float fmax3_hw_(float a, float b, float c) {
    float r;
    __asm__("v_max3_f32 %0, %1, %2, %3" : "=v"(r) : "v"(a), "v"(b), "v"(c));
    return r;
}

static inline float max_f32x8_(f32x8 s) {
    float a = fmax3_hw_(s[0], s[1], s[2]);
    float b = fmax3_hw_(s[3], s[4], s[5]);
    float c = fmax_hw_(s[6], s[7]);
    return fmax3_hw_(a, b, c);
}

static inline u32x2 pack_q4_lo_(u32 w, f16x2 d2) {
    f16x2 a = {(f16)((i32)(w & 15u) - 8), (f16)((i32)((w >> 8) & 15u) - 8)};
    f16x2 b = {(f16)((i32)((w >> 16) & 15u) - 8), (f16)((i32)((w >> 24) & 15u) - 8)};
    union { f16x2 f; u32 u; } ua, ub;
    ua.f = a * d2; ub.f = b * d2;
    return (u32x2){ua.u, ub.u};
}

static inline u32x2 pack_q4_hi_(u32 w, f16x2 d2) {
    f16x2 a = {(f16)((i32)((w >> 4) & 15u) - 8), (f16)((i32)((w >> 12) & 15u) - 8)};
    f16x2 b = {(f16)((i32)((w >> 20) & 15u) - 8), (f16)((i32)((w >> 28) & 15u) - 8)};
    union { f16x2 f; u32 u; } ua, ub;
    ua.f = a * d2; ub.f = b * d2;
    return (u32x2){ua.u, ub.u};
}

static inline u32x2 pack_q8_(u32 w, f16x2 d2) {
    f16x2 a = {(f16)(i8)w, (f16)(i8)(w >> 8)};
    f16x2 b = {(f16)(i8)(w >> 16), (f16)(i8)(w >> 24)};
    union { f16x2 f; u32 u; } ua, ub;
    ua.f = a * d2; ub.f = b * d2;
    return (u32x2){ua.u, ub.u};
}

#define WAVE_LDS_SYNC() __asm__ volatile("s_waitcnt lgkmcnt(0)" ::: "memory")

static inline float fast_expf_(float x) {
    float y = x * 1.4426950408889634f;
    float r;
    __asm__("v_exp_f32 %0, %1" : "=v"(r) : "v"(y));
    return r;
}
static inline float fast_rcpf_(float x) {
    float r;
    __asm__("v_rcp_f32 %0, %1" : "=v"(r) : "v"(x));
    return r;
}
static inline float fast_rsqrtf_(float x) {
    float r;
    __asm__("v_rsq_f32 %0, %1" : "=v"(r) : "v"(x));
    return r;
}

static inline u32 uni_u32_(u32 x) {
    return (u32) __builtin_amdgcn_readfirstlane((int) x);
}

static inline float dot4_u8_f32x4_(u32 u, f32x4 v) {
    return (float)(u & 0xffu) * v[0]
         + (float)((u >> 8) & 0xffu) * v[1]
         + (float)((u >> 16) & 0xffu) * v[2]
         + (float)(u >> 24) * v[3];
}

static inline float dot8_i8_f32x4_(u32 qa, u32 qb, f32x4 va, f32x4 vb, float vsum128) {
    return (dot4_u8_f32x4_(qa ^ 0x80808080u, va) + dot4_u8_f32x4_(qb ^ 0x80808080u, vb)) - vsum128;
}

static inline float dot16_i8_f32_(u32x4 q, const float * bp) {
    f32x4 v0 = *(const f32x4 *)(bp + 0u);
    f32x4 v1 = *(const f32x4 *)(bp + 4u);
    f32x4 v2 = *(const f32x4 *)(bp + 8u);
    f32x4 v3 = *(const f32x4 *)(bp + 12u);
    float s = dot4_u8_f32x4_(q[0] ^ 0x80808080u, v0)
            + dot4_u8_f32x4_(q[1] ^ 0x80808080u, v1)
            + dot4_u8_f32x4_(q[2] ^ 0x80808080u, v2)
            + dot4_u8_f32x4_(q[3] ^ 0x80808080u, v3);
    float bsum = (v0[0]+v0[1]+v0[2]+v0[3]) + (v1[0]+v1[1]+v1[2]+v1[3])
               + (v2[0]+v2[1]+v2[2]+v2[3]) + (v3[0]+v3[1]+v3[2]+v3[3]);
    return s - 128.0f * bsum;
}

static inline float lut16_bpermute_(u32 lut_u, u32 idx4) {
    union { u32 u; float f; } r;
    r.u = (u32) __builtin_amdgcn_ds_bpermute((int)(idx4 << 2), (int) lut_u);
    return r.f;
}

extern u32 __builtin_amdgcn_workitem_id_x(void);
extern u32 __builtin_amdgcn_workitem_id_y(void);
extern u32 __builtin_amdgcn_workitem_id_z(void);
extern u32 __builtin_amdgcn_workgroup_id_x(void);
extern u32 __builtin_amdgcn_workgroup_id_y(void);
extern u32 __builtin_amdgcn_workgroup_id_z(void);
extern void __builtin_amdgcn_s_barrier(void);

extern float expf(float);
extern float exp2f(float);
extern float logf(float);
extern float log2f(float);
extern float sinf(float);
extern float cosf(float);
extern float sqrtf(float);
extern float floorf(float);
extern float ceilf(float);
extern float roundf(float);
extern float truncf(float);
extern float fabsf(float);

#define BARRIER() __asm__ volatile("s_waitcnt lgkmcnt(0)\n\ts_barrier" ::: "memory")
#define GBARRIER() __asm__ volatile("s_waitcnt vmcnt(0)\n\ts_waitcnt lgkmcnt(0)\n\ts_waitcnt_vscnt null, 0\n\tbuffer_gl0_inv\n\ts_barrier" ::: "memory")
#define LID_X() __builtin_amdgcn_workitem_id_x()
#define LID_Y() __builtin_amdgcn_workitem_id_y()
#define WG_X() __builtin_amdgcn_workgroup_id_x()
#define WG_Y() __builtin_amdgcn_workgroup_id_y()
#define WG_Z() __builtin_amdgcn_workgroup_id_z()

static inline float fminf_(float a, float b) { return a < b ? a : b; }
static inline float fmaxf_(float a, float b) { return a > b ? a : b; }
static inline float fclamp_(float x, float lo, float hi) {
    return fminf_(fmaxf_(x, lo), hi);
}
static inline float neg_inf_f(void) {
    union { u32 u; float f; } v;
    v.u = 0xff800000u;
    return v.f;
}
static inline float pos_inf_f(void) {
    union { u32 u; float f; } v;
    v.u = 0x7f800000u;
    return v.f;
}
static inline float nan_f(void) {
    union { u32 u; float f; } v;
    v.u = 0x7fc00000u;
    return v.f;
}
static inline float pow2i(int e) {
    union { u32 u; float f; } v;
    v.u = (u32) (e + 127) << 23;
    return v.f;
}

/* Type conversions. */
static inline u16 load_u16(const void * p) {
    return *(const u16_u *) p;
}
static inline u32 load_u32(const void * p) {
    return *(const u32_u *) p;
}
static inline u64 load_u64(const void * p) {
    return (u64) (*(const u32_u *) p) | ((u64) (*(const u32_u *) ((const u8 *) p + 4)) << 32);
}
static inline float fp16_to_f32(u16 h) {
    union { u16 u; _Float16 f; } v;
    v.u = h;
    return (float) v.f;
}
static inline u16 f32_to_fp16(float x) {
    union { u16 u; _Float16 f; } v;
    v.f = (_Float16) x;
    return v.u;
}
static inline float bf16_to_f32(u16 h) {
    union { u32 u; float f; } v;
    v.u = ((u32) h) << 16;
    return v.f;
}
static inline u16 f32_to_bf16(float x) {
    union { u32 u; float f; } v;
    v.f = x;
    u32 i = v.u;
    if ((i & 0x7fffffffu) > 0x7f800000u) {
        return (u16) ((i >> 16) | 64u);
    }
    return (u16) ((i + (0x7fffu + ((i >> 16) & 1u))) >> 16);
}

static inline float u32_as_f32_(u32 u) {
    union { u32 u; float f; } v;
    v.u = u;
    return v.f;
}
static inline float zip_bf16_dot8_(u32x2 sm, u32 ex, u32 pal_v, f32x4 ba, f32x4 bb) {
    u32 s0 = sm[0], s1 = sm[1];
    u32 e0 = (u32) __builtin_amdgcn_ds_bpermute((int)((ex << 2) & 0x3cu), (int) pal_v);
    u32 e1 = (u32) __builtin_amdgcn_ds_bpermute((int)((ex >> 2) & 0x3cu), (int) pal_v);
    u32 e2 = (u32) __builtin_amdgcn_ds_bpermute((int)((ex >> 6) & 0x3cu), (int) pal_v);
    u32 e3 = (u32) __builtin_amdgcn_ds_bpermute((int)((ex >> 10) & 0x3cu), (int) pal_v);
    u32 f0 = e0 | ((s0 << 24) & 0x80000000u) | ((s0 & 0x7fu) << 16);
    u32 f1 = e1 | ((s0 << 16) & 0x80000000u) | ((s0 << 8) & 0x007f0000u);
    u32 f2 = e2 | ((s0 << 8)  & 0x80000000u) | (s0 & 0x007f0000u);
    u32 f3 = e3 | (s0         & 0x80000000u) | ((s0 >> 8) & 0x007f0000u);
    float r = u32_as_f32_(f0) * ba[0] + u32_as_f32_(f1) * ba[1]
            + u32_as_f32_(f2) * ba[2] + u32_as_f32_(f3) * ba[3];
    u32 e4 = (u32) __builtin_amdgcn_ds_bpermute((int)((ex >> 14) & 0x3cu), (int) pal_v);
    u32 e5 = (u32) __builtin_amdgcn_ds_bpermute((int)((ex >> 18) & 0x3cu), (int) pal_v);
    u32 e6 = (u32) __builtin_amdgcn_ds_bpermute((int)((ex >> 22) & 0x3cu), (int) pal_v);
    u32 e7 = (u32) __builtin_amdgcn_ds_bpermute((int)((ex >> 26) & 0x3cu), (int) pal_v);
    u32 f4 = e4 | ((s1 << 24) & 0x80000000u) | ((s1 & 0x7fu) << 16);
    u32 f5 = e5 | ((s1 << 16) & 0x80000000u) | ((s1 << 8) & 0x007f0000u);
    u32 f6 = e6 | ((s1 << 8)  & 0x80000000u) | (s1 & 0x007f0000u);
    u32 f7 = e7 | (s1         & 0x80000000u) | ((s1 >> 8) & 0x007f0000u);
    return r + u32_as_f32_(f4) * bb[0] + u32_as_f32_(f5) * bb[1]
             + u32_as_f32_(f6) * bb[2] + u32_as_f32_(f7) * bb[3];
}
static inline float zip_bf16_esc_fixup_(const u8 * zbuf, u64 esc_off_byte, u64 esc_dat_byte, u32 row, const float * bf) {
    if (!esc_off_byte) return 0.0f;
    const u32 * eoff = (const u32 *)(zbuf + esc_off_byte);
    const u32 e0 = eoff[row], e1 = eoff[row + 1u];
    if (e0 == e1) return 0.0f;
    const u32x2 * edat = (const u32x2 *)(zbuf + esc_dat_byte);
    float fix = 0.0f;
    for (u32 e = e0; e < e1; ++e) {
        u32x2 p = edat[e];
        fix += u32_as_f32_(p[1]) * bf[p[0]];
    }
    return fix;
}
static inline float zip_bf16_3_dot8_(
    u32x2 sm, u32 ex_raw, u32 pal_v,
    u32 w_lo, u32 w_hi, u32 b_sh,
    u32 n_esc, u32 esc_b, const u8 * esc_tile,
    f32x4 ba, f32x4 bb)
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
    float r = u32_as_f32_(f0) * ba[0] + u32_as_f32_(f1) * ba[1]
            + u32_as_f32_(f2) * ba[2] + u32_as_f32_(f3) * ba[3];
    u32 f4 = e4 | ((s1 << 24) & 0x80000000u) | ((s1 & 0x7fu) << 16);
    u32 f5 = e5 | ((s1 << 16) & 0x80000000u) | ((s1 << 8) & 0x007f0000u);
    u32 f6 = e6 | ((s1 << 8)  & 0x80000000u) | (s1 & 0x007f0000u);
    u32 f7 = e7 | (s1         & 0x80000000u) | ((s1 >> 8) & 0x007f0000u);
    return r + u32_as_f32_(f4) * bb[0] + u32_as_f32_(f5) * bb[1]
             + u32_as_f32_(f6) * bb[2] + u32_as_f32_(f7) * bb[3];
}


static inline bool idx_better_(const float * sr, u32 a, u32 b, u32 asc) {
    if (a == 0xffffffffu) return false;
    if (b == 0xffffffffu) return true;
    float va = sr[a];
    float vb = sr[b];
    bool na = (va != va), nb = (vb != vb);
    if (na != nb) return nb;
    if (va < vb) return asc ? true : false;
    if (va > vb) return asc ? false : true;
    return a < b;
}
static inline u32 zip_sload_u16_(const __attribute__((address_space(1))) u32 * p32, u32 idx) {
    u32 w = uni_u32_(p32[idx >> 1]);
    return (w >> ((idx & 1u) << 4)) & 0xffffu;
}
static inline u32 zip_rel_u16_(u32 rl_v, const __attribute__((address_space(1))) u32 * p32, u32 nsteps, u32 idx) {
    return __builtin_expect(nsteps <= 31u, 1) ? shfl_u32_(rl_v, idx) : zip_sload_u16_(p32, idx);
}

static inline float bicubic_w1_(float x) {
    const float a = -0.75f;
    return ((a + 2.0f) * x - (a + 3.0f)) * x * x + 1.0f;
}
static inline float bicubic_w2_(float x) {
    const float a = -0.75f;
    return ((a * x - 5.0f * a) * x + 8.0f * a) * x - 4.0f * a;
}
static inline float bicubic_interp_(float p0, float p1, float p2, float p3, float x) {
    return p0 * bicubic_w2_(x + 1.0f) + p1 * bicubic_w1_(x) +
           p2 * bicubic_w1_(1.0f - x) + p3 * bicubic_w2_(2.0f - x);
}
static inline float fetch_upscale_clamped_(const u8 * src, u64 nb0, u64 nb1, u64 nb2, u64 nb3,
                                           i32 xx, i32 yy, u32 i02, u32 i03, u32 sne0, u32 sne1) {
    if (xx < 0) xx = 0;
    if (xx >= (i32) sne0) xx = (i32) sne0 - 1;
    if (yy < 0) yy = 0;
    if (yy >= (i32) sne1) yy = (i32) sne1 - 1;
    u64 off = (u64) (u32) xx * nb0 + (u64) (u32) yy * nb1 + (u64) i02 * nb2 + (u64) i03 * nb3;
    return *(const float *) (src + off);
}

static inline u8 f32_to_f8_e4m3(float x);
static inline float f8_e4m3_to_f32(u8 x);

/* Load/store helpers used by generic kernels.
 * type: 0=F32, 1=F16, 2=BF16, 3=I32 */
static inline float load_float_type(const void * base, u64 byte_offset, u32 type) {
    const u8 * p = (const u8 *) base + byte_offset;
    if (type == 0u) return *(const float *) p;
    if (type == 1u) return fp16_to_f32(*(const u16 *) p);
    if (type == 2u) return bf16_to_f32(*(const u16 *) p);
    if (type == 3u) return (float) (*(const i32 *) p);
    if (type == 4u) return f8_e4m3_to_f32(*p);
    if (type == 5u) return (float) (*(const i16 *) p);
    if (type == 7u) return (float) (*(const i8 *) p);
    return (float) (*(const i64 *) p);
}
static inline void store_float_type(void * base, u64 byte_offset, u32 type, float v) {
    u8 * p = (u8 *) base + byte_offset;
    if (type == 0u) { *(float *) p = v; return; }
    if (type == 1u) { *(u16 *) p = f32_to_fp16(v); return; }
    if (type == 2u) { *(u16 *) p = f32_to_bf16(v); return; }
    if (type == 4u) { *p = f32_to_f8_e4m3(v); return; }
    if (type == 5u) { *(i16 *) p = (i16) v; return; }
    if (type == 6u) { *(i64 *) p = (i64) v; return; }
    if (type == 7u) { *p = (i8) v; return; }
    *(i32 *) p = (i32) v;
}

/* Math helpers matching the ggml CPU reference. */
static inline float tanhf_(float x) {
    float a = fabsf(x);
    float e = expf(-2.0f * a);
    float t = (1.0f - e) / (1.0f + e);
    return x < 0.0f ? -t : t;
}
static inline float expm1f_(float x) {
    if (fabsf(x) < 0.125f) {
        float x2 = x * x;
        return x + x2 * (0.5f + x * (1.0f / 6.0f + x * (1.0f / 24.0f + x * (1.0f / 120.0f + x * (1.0f / 720.0f)))));
    }
    return expf(x) - 1.0f;
}
static inline float log1pf_(float x) {
    if (fabsf(x) < 0.125f) {
        float term = x;
        float sum = 0.0f;
        for (int k = 1; k <= 8; ++k) {
            sum += (k & 1) ? term / (float) k : -term / (float) k;
            term *= x;
        }
        return sum;
    }
    return logf(1.0f + x);
}
static inline float erff_(float x) {
    /* Abramowitz and Stegun 7.1.26, max abs error ~1.5e-7. */
    float a = fabsf(x);
    float t = 1.0f / (1.0f + 0.3275911f * a);
    float poly = ((((1.061405429f * t - 1.453152027f) * t + 1.421413741f) * t - 0.284496736f) * t + 0.254829592f) * t;
    float e = 1.0f - poly * expf(-a * a);
    return x < 0.0f ? -e : e;
}
static inline float softplusf_(float x) {
    return x > 20.0f ? x : log1pf_(fast_expf_(x));
}

static inline float gelu_f32_(float x) {
    return 0.5f * x * (1.0f + tanhf_(0.7978845608028654f * x * (1.0f + 0.044715f * x * x)));
}
static inline float gelu_quick_f32_(float x) {
    return x * (1.0f / (1.0f + fast_expf_(-1.702f * x)));
}
static inline float gelu_erf_f32_(float x) {
    return 0.5f * x * (1.0f + erff_(x * 0.7071067811865476f));
}
static inline float silu_f32_(float x) {
    return x / (1.0f + fast_expf_(-x));
}
static inline float sigmoid_f32_(float x) {
    return 1.0f / (1.0f + fast_expf_(-x));
}

static inline u8 pow3_(u32 n) {
    return (n == 0u) ? 1u : (n == 1u) ? 3u : (n == 2u) ? 9u : (n == 3u) ? 27u : 81u;
}

/* Quantization lookup tables, packed in registers. */
static inline i8 iq4nl_val(u32 idx) {
    u32 w = (idx < 8u) ? ((idx < 4u) ? @@IQ4NL_LO@@u : @@IQ4NL_HI@@u)
                       : ((idx < 12u) ? @@IQ4NL_LO2@@u : @@IQ4NL_HI2@@u);
    return (i8) ((w >> (8u * (idx & 3u))) & 0xffu);
}
static inline i8 fp4_val(u32 idx) {
    u64 w = (idx < 8u) ? @@FP4_LO@@ull : @@FP4_HI@@ull;
    return (i8) ((w >> (8u * (idx & 7u))) & 0xffu);
}
static inline float ue4m3_to_f32(u8 x) {
    if (x == 0u || x == 0x7fu) return 0.0f;
    u32 exp = (u32) (x >> 3) & 15u;
    u32 man = (u32) x & 7u;
    if (exp == 0u) return (float) man * (1.0f / 1024.0f);
    return (1.0f + (float) man * 0.125f) * pow2i((int) exp - 8);
}
static inline int round_nearest_even_(float x) {
    int i = (int) x;
    float f = x - (float) i;
    if (f > 0.5f) return i + 1;
    if (f < 0.5f) return i;
    return (i & 1) ? i + 1 : i;
}
static inline u8 f32_to_f8_e4m3(float x) {
    union { float f; u32 u; } v;
    v.f = x;
    u8 sign = (v.u >> 24) & 0x80u;
    u32 ax = v.u & 0x7fffffffu;
    if (ax > 0x7f800000u) return 0x7fu;
    if (ax == 0u) return sign;
    if (ax >= 0x7f800000u) return (u8) (sign | 0x7eu);
    float a = fabsf(x);
    if (ax >= 0x43e00000u) return (u8) (sign | 0x7eu);
    if (a < 0.015625f) {
        return (u8) (sign | (u8) round_nearest_even_(a * 512.0f));
    }
    u32 bits = ax;
    int exp = (int) ((bits >> 23) & 0xffu) - 127;
    float sig = (float) (((bits & 0x007fffffu) | 0x00800000u)) / 8388608.0f;
    int encoded_exp = exp + 7;
    int encoded_man = round_nearest_even_((sig - 1.0f) * 8.0f);
    if (encoded_man == 8) {
        encoded_man = 0;
        encoded_exp++;
    }
    if (encoded_exp > 15 || (encoded_exp == 15 && encoded_man > 6)) {
        return (u8) (sign | 0x7eu);
    }
    return (u8) (sign | (u8) ((encoded_exp << 3) | encoded_man));
}
static inline u8 f32_to_ue4m3(float x) {
    if (!(x > 0.0f)) return 0;
    if (x > 448.0f) x = 448.0f;
    union { float f; u32 u; } v;
    v.f = x;
    u32 bits = v.u;
    int fp32_exp = (int) ((bits >> 23) & 0xffu) - 127;
    int fp32_man = (int) ((bits >> 20) & 0x7u);
    int ue4m3_exp = fp32_exp + 7;
    if (ue4m3_exp <= 0) {
        int man = (int) (x * 512.0f + 0.5f);
        if (man > 7) man = 7;
        if (man < 1) return 0;
        return (u8) man;
    }
    if (ue4m3_exp >= 15) return 0x7eu;
    int round_bit = (int) ((bits >> 19) & 1u);
    int ue4m3_man = fp32_man + round_bit;
    if (ue4m3_man > 7) {
        ue4m3_man = 0;
        ue4m3_exp++;
        if (ue4m3_exp >= 15) return 0x7eu;
    }
    return (u8) ((ue4m3_exp << 3) | ue4m3_man);
}
static inline float f8_e4m3_to_f32(u8 x) {
    u32 ax = (u32) x & 0x7fu;
    if (ax == 0x7fu) return nan_f();
    u32 exp = (ax >> 3) & 15u;
    u32 man = ax & 7u;
    float value;
    if (exp == 0u) {
        value = (float) man * (1.0f / 512.0f);
    } else {
        union { u32 u; float f; } v;
        v.u = ((exp + 120u) << 23) | (man << 20);
        value = v.f;
    }
    union { u32 u; float f; } r;
    r.f = value;
    r.u |= ((u32) (x & 0x80u)) << 24;
    return r.f;
}
static inline float e8m0_half(u8 x) {
    union { u32 u; float f; } v;
    v.u = (x < 2u) ? (0x00200000u << x) : ((u32) (x - 1u) << 23);
    return v.f;
}
static inline u32 type_elem_size_(u32 t) {
    if (t == 0u || t == 3u) return 4u;
    if (t == 6u) return 8u;
    if (t == 4u || t == 7u) return 1u;
    return 2u;
}
static inline void get_scale_min_k4(i32 j, const u8 * q, u32 * d, u32 * m) {
    if (j < 4) {
        *d = (u32) q[j] & 63u;
        *m = (u32) q[j + 4] & 63u;
    } else {
        *d = ((u32) q[j + 4] & 0xfu) | (((u32) q[j - 4] >> 6) << 4);
        *m = ((u32) q[j + 4] >> 4) | (((u32) q[j] >> 6) << 4);
    }
}

static inline float unary_eval_(u32 op, float x, float p0, float p1, float p2, float p3) {
    switch (op) {
        case 0u: return fabsf(x);
        case 1u: return (x > 0.0f ? 1.0f : (x < 0.0f ? -1.0f : 0.0f));
        case 2u: return -x;
        case 3u: return (x > 0.0f ? 1.0f : 0.0f);
        case 4u: return tanhf_(x);
        case 5u: return (x > 0.0f ? x : expm1f_(x));
        case 6u: return (x > 0.0f ? x : 0.0f);
        case 7u: return sigmoid_f32_(x);
        case 8u: return gelu_f32_(x);
        case 9u: return gelu_quick_f32_(x);
        case 10u: return silu_f32_(x);
        case 11u: return x * fclamp_((x + 3.0f) / 6.0f, 0.0f, 1.0f);
        case 12u: return fclamp_((x + 3.0f) / 6.0f, 0.0f, 1.0f);
        case 13u: return expf(x);
        case 14u: return expf(x) - 1.0f;
        case 15u: return softplusf_(x);
        case 16u: return gelu_erf_f32_(x);
        case 17u: return floorf(x);
        case 18u: return ceilf(x);
        case 19u: return roundf(x);
        case 20u: return truncf(x);
        case 21u: {
            if (x > 0.0f) return p1 * x * x + p2 * x;
            float mx = fminf_(x, p3);
            return (expm1f_(mx) - x) * p0 + p2 * x;
        }
        case 22u: return x * x;
        case 23u: return sqrtf(x);
        case 24u: return logf(x);
        case 25u: return sinf(x);
        case 26u: return cosf(x);
        case 27u: return fminf_(fmaxf_(x, p0), p1);
        case 28u: return (x > 0.0f ? x : x * p0);
        case 29u: return x * p0 + p1;
        case 30u: return p0;
        default: return x;
    }
}

/* Universal GLU activation matching GGML_GLU_OP_*:
 * 0=REGLU, 1=GEGLU, 2=SWIGLU, 3=SWIGLU_OAI, 4=GEGLU_ERF, 5=GEGLU_QUICK, 6=SWIGLU_CLAMP */
static inline float glu_eval_(float x, float g, u32 glu_op, float alpha, float limit) {
    if (glu_op == 2u) return silu_f32_(x) * g;
    if (glu_op == 1u) return gelu_f32_(x) * g;
    if (glu_op == 3u) {
        float x2 = fminf_(x, limit);
        float y2 = fclamp_(g, -limit, limit);
        return (x2 / (1.0f + expf(alpha * (-x2)))) * (y2 + 1.0f);
    }
    if (glu_op == 0u) return (x > 0.0f ? x : 0.0f) * g;
    if (glu_op == 4u) return gelu_erf_f32_(x) * g;
    if (glu_op == 5u) return gelu_quick_f32_(x) * g;
    float gate = fminf_(x, limit);
    float up   = fclamp_(g, -limit, limit);
    return silu_f32_(gate) * up;
}

static inline float warp_sum_(float v, u32 lane) {
    union { float f; u32 u; } a, b;
    a.f = v;
#define WS_STEP(OFF) do { \
        b.u = (u32) __builtin_amdgcn_ds_bpermute((int) ((lane ^ (OFF)) * 4u), (int) a.u); \
        a.f += b.f; \
    } while (0)
    WS_STEP(16u);
    WS_STEP(8u);
    WS_STEP(4u);
    WS_STEP(2u);
    WS_STEP(1u);
#undef WS_STEP
    b.u = (u32) __builtin_amdgcn_ds_bpermute(0, (int) a.u);
    return b.f;
}
static inline void warp_sum4_(float * o0, float * o1, float * o2, float * o3,
                              float v0, float v1, float v2, float v3, u32 lane) {
    union { float f; u32 u; } A0, A1, A2, A3, B0, B1, B2, B3;
    A0.f = v0; A1.f = v1; A2.f = v2; A3.f = v3;
#define WS4_STEP(OFF) do { \
        u32 addr_ = (lane ^ (OFF)) * 4u; \
        B0.u = (u32) __builtin_amdgcn_ds_bpermute((int) addr_, (int) A0.u); \
        B1.u = (u32) __builtin_amdgcn_ds_bpermute((int) addr_, (int) A1.u); \
        B2.u = (u32) __builtin_amdgcn_ds_bpermute((int) addr_, (int) A2.u); \
        B3.u = (u32) __builtin_amdgcn_ds_bpermute((int) addr_, (int) A3.u); \
        A0.f += B0.f; A1.f += B1.f; A2.f += B2.f; A3.f += B3.f; \
    } while (0)
    WS4_STEP(16u); WS4_STEP(8u); WS4_STEP(4u); WS4_STEP(2u); WS4_STEP(1u);
#undef WS4_STEP
    B0.u = (u32) __builtin_amdgcn_ds_bpermute(0, (int) A0.u);
    B1.u = (u32) __builtin_amdgcn_ds_bpermute(0, (int) A1.u);
    B2.u = (u32) __builtin_amdgcn_ds_bpermute(0, (int) A2.u);
    B3.u = (u32) __builtin_amdgcn_ds_bpermute(0, (int) A3.u);
    *o0 = B0.f; *o1 = B1.f; *o2 = B2.f; *o3 = B3.f;
}
static inline float warp_sum_dpp_(float v) {
    float t;
    __asm__("v_add_f32_dpp %0, %1, %1 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf" : "=v"(t) : "v"(v));
    __asm__("v_add_f32_dpp %0, %1, %1 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf" : "=v"(v) : "v"(t));
    __asm__("v_add_f32_dpp %0, %1, %1 row_shr:4 row_mask:0xf bank_mask:0xf bound_ctrl:1" : "=v"(t) : "v"(v));
    __asm__("v_add_f32_dpp %0, %1, %1 row_shr:8 row_mask:0xf bank_mask:0xf bound_ctrl:1" : "=v"(v) : "v"(t));
    union { float f; u32 u; } a, lo, hi;
    a.f = v;
    lo.u = (u32) __builtin_amdgcn_ds_bpermute(15 * 4, (int) a.u);
    hi.u = (u32) __builtin_amdgcn_ds_bpermute(31 * 4, (int) a.u);
    return lo.f + hi.f;
}
static inline float warp_max_dpp_(float v) {
    float t;
    __asm__("v_max_f32_dpp %0, %1, %1 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf" : "=v"(t) : "v"(v));
    __asm__("v_max_f32_dpp %0, %1, %1 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf" : "=v"(v) : "v"(t));
    __asm__("v_max_f32_dpp %0, %1, %1 row_half_mirror row_mask:0xf bank_mask:0xf" : "=v"(t) : "v"(v));
    __asm__("v_max_f32_dpp %0, %1, %1 row_mirror row_mask:0xf bank_mask:0xf" : "=v"(v) : "v"(t));
    union { float f; u32 u; } a, b;
    a.f = v;
    b.u = (u32) __builtin_amdgcn_ds_bpermute((int)((__builtin_amdgcn_mbcnt_lo(~0u, 0u) ^ 16u) * 4u), (int)a.u);
    return (a.f > b.f) ? a.f : b.f;
}
static inline void warp_sum4_dpp_(float * o0, float * o1, float * o2, float * o3,
                                  float v0, float v1, float v2, float v3) {
    *o0 = warp_sum_dpp_(v0);
    *o1 = warp_sum_dpp_(v1);
    *o2 = warp_sum_dpp_(v2);
    *o3 = warp_sum_dpp_(v3);
}
static inline void warp_sum2_(float * o0, float * o1, float v0, float v1, u32 lane) {
    union { float f; u32 u; } A0, A1, B0, B1;
    A0.f = v0; A1.f = v1;
#define WS2_STEP(OFF) do { \
        u32 addr_ = (lane ^ (OFF)) * 4u; \
        B0.u = (u32) __builtin_amdgcn_ds_bpermute((int) addr_, (int) A0.u); \
        B1.u = (u32) __builtin_amdgcn_ds_bpermute((int) addr_, (int) A1.u); \
        A0.f += B0.f; A1.f += B1.f; \
    } while (0)
    WS2_STEP(16u); WS2_STEP(8u); WS2_STEP(4u); WS2_STEP(2u); WS2_STEP(1u);
#undef WS2_STEP
    B0.u = (u32) __builtin_amdgcn_ds_bpermute(0, (int) A0.u);
    B1.u = (u32) __builtin_amdgcn_ds_bpermute(0, (int) A1.u);
    *o0 = B0.f; *o1 = B1.f;
}
static inline float warp_max_(float v, u32 lane) {
    union { float f; u32 u; } a, b;
    a.f = v;
#define WM_STEP(OFF) do { \
        b.u = (u32) __builtin_amdgcn_ds_bpermute((int) ((lane ^ (OFF)) * 4u), (int) a.u); \
        a.f = a.f > b.f ? a.f : b.f; \
    } while (0)
    WM_STEP(16u); WM_STEP(8u); WM_STEP(4u); WM_STEP(2u); WM_STEP(1u);
#undef WM_STEP
    b.u = (u32) __builtin_amdgcn_ds_bpermute(0, (int) a.u);
    return b.f;
}
static inline float warp_min_(float v, u32 lane) {
    union { float f; u32 u; } a, b;
    a.f = v;
#define WMN_STEP(OFF) do { \
        b.u = (u32) __builtin_amdgcn_ds_bpermute((int) ((lane ^ (OFF)) * 4u), (int) a.u); \
        a.f = a.f < b.f ? a.f : b.f; \
    } while (0)
    WMN_STEP(16u); WMN_STEP(8u); WMN_STEP(4u); WMN_STEP(2u); WMN_STEP(1u);
#undef WMN_STEP
    b.u = (u32) __builtin_amdgcn_ds_bpermute(0, (int) a.u);
    return b.f;
}
static inline float warp_sum16_(float v, u32 lane) {
    union { float f; u32 u; } a, b;
    a.f = v;
#define WS16_STEP(OFF) do { \
        b.u = (u32) __builtin_amdgcn_ds_bpermute((int) ((lane ^ (OFF)) * 4u), (int) a.u); \
        a.f += b.f; \
    } while (0)
    WS16_STEP(8u); WS16_STEP(4u); WS16_STEP(2u); WS16_STEP(1u);
#undef WS16_STEP
    b.u = (u32) __builtin_amdgcn_ds_bpermute((int) ((lane & 16u) * 4u), (int) a.u);
    return b.f;
}
static inline float warp_sum32_seq_(float v, u32 lane) {
    (void) lane;
    union { float f; u32 u; } src, tmp;
    src.f = v;
    float s = 0.0f;
    #pragma unroll
    for (u32 i = 0u; i < 32u; ++i) {
        tmp.u = (u32) __builtin_amdgcn_ds_bpermute((int) (i * 4u), (int) src.u);
        s += tmp.f;
    }
    return s;
}
static inline float warp_sum16_seq_(float v, u32 lane) {
    union { float f; u32 u; } src, tmp;
    src.f = v;
    const u32 base = (lane & 16u) * 4u;
    float s = 0.0f;
    #pragma unroll
    for (u32 i = 0u; i < 16u; ++i) {
        tmp.u = (u32) __builtin_amdgcn_ds_bpermute((int) (base + i * 4u), (int) src.u);
        s += tmp.f;
    }
    return s;
}
static inline float warp_max_abs_val_(float v, u32 lane) {
    union { float f; u32 u; } av, bv, aa, ba;
    av.f = v; aa.f = fabsf(v); u32 ai = lane;
#define WMA_STEP(OFF) do { \
        u32 addr_ = (lane ^ (OFF)) * 4u; \
        bv.u = (u32) __builtin_amdgcn_ds_bpermute((int) addr_, (int) av.u); \
        ba.u = (u32) __builtin_amdgcn_ds_bpermute((int) addr_, (int) aa.u); \
        u32 bi = (u32) __builtin_amdgcn_ds_bpermute((int) addr_, (int) ai); \
        if (ba.f > aa.f || (ba.f == aa.f && bi < ai)) { av.u = bv.u; aa.u = ba.u; ai = bi; } \
    } while (0)
    WMA_STEP(16u); WMA_STEP(8u); WMA_STEP(4u); WMA_STEP(2u); WMA_STEP(1u);
#undef WMA_STEP
    bv.u = (u32) __builtin_amdgcn_ds_bpermute(0, (int) av.u);
    return bv.f;
}
static inline float warp_max_abs16_val_(float v, u32 lane) {
    union { float f; u32 u; } av, bv, aa, ba;
    av.f = v; aa.f = fabsf(v); u32 ai = lane & 15u;
#define WMA16_STEP(OFF) do { \
        u32 addr_ = (lane ^ (OFF)) * 4u; \
        bv.u = (u32) __builtin_amdgcn_ds_bpermute((int) addr_, (int) av.u); \
        ba.u = (u32) __builtin_amdgcn_ds_bpermute((int) addr_, (int) aa.u); \
        u32 bi = (u32) __builtin_amdgcn_ds_bpermute((int) addr_, (int) ai); \
        if (ba.f > aa.f || (ba.f == aa.f && bi < ai)) { av.u = bv.u; aa.u = ba.u; ai = bi; } \
    } while (0)
    WMA16_STEP(8u); WMA16_STEP(4u); WMA16_STEP(2u); WMA16_STEP(1u);
#undef WMA16_STEP
    bv.u = (u32) __builtin_amdgcn_ds_bpermute((int) ((lane & 16u) * 4u), (int) av.u);
    return bv.f;
}
static inline int q_best_iq4_fast_(float x) {
    if (x < -4.5f) {
        if (x < -57.0f) {
            if (x < -93.5f) return (x < -115.5f) ? 0 : 1;
            return (x < -74.0f) ? 2 : 3;
        } else {
            if (x < -28.5f) return (x < -42.0f) ? 4 : 5;
            return (x < -16.0f) ? 6 : 7;
        }
    } else {
        if (x < 45.5f) {
            if (x < 19.0f) return (x < 7.0f) ? 8 : 9;
            return (x < 31.5f) ? 10 : 11;
        } else {
            if (x < 79.0f) return (x < 61.0f) ? 12 : 13;
            return (x < 101.0f) ? 14 : 15;
        }
    }
}
static inline float dpp_quad_xor1_(float x) {
    union { float f; int i; } a, b;
    a.f = x;
    b.i = __builtin_amdgcn_mov_dpp(a.i, 0xb1, 0xf, 0xf, 1);
    return b.f;
}
static inline float dpp_quad_xor2_(float x) {
    union { float f; int i; } a, b;
    a.f = x;
    b.i = __builtin_amdgcn_mov_dpp(a.i, 0x4e, 0xf, 0xf, 1);
    return b.f;
}
static inline u32 dpp_quad_xor1_u32_(u32 x) {
    return (u32)__builtin_amdgcn_mov_dpp((int)x, 0xb1, 0xf, 0xf, 1);
}
static inline u32 dpp_quad_xor2_u32_(u32 x) {
    return (u32)__builtin_amdgcn_mov_dpp((int)x, 0x4e, 0xf, 0xf, 1);
}
static inline float fast_rcp_nr_(float x) {
    float r = __builtin_amdgcn_rcpf(x);
    return r * (2.0f - x * r);
}
static inline float q_best_iq4_f_(float x) {
    float t0 = (x < -115.5f) ? -127.0f : -104.0f;
    float t1 = (x < -74.0f)  ? -83.0f  : -65.0f;
    float t2 = (x < -42.0f)  ? -49.0f  : -35.0f;
    float t3 = (x < -16.0f)  ? -22.0f  : -10.0f;
    float t4 = (x < 7.0f)    ?  1.0f   :  13.0f;
    float t5 = (x < 31.5f)   ?  25.0f  :  38.0f;
    float t6 = (x < 61.0f)   ?  53.0f  :  69.0f;
    float t7 = (x < 101.0f)  ?  89.0f  :  113.0f;
    float u0 = (x < -93.5f)  ? t0 : t1;
    float u1 = (x < -28.5f)  ? t2 : t3;
    float u2 = (x < 19.0f)   ? t4 : t5;
    float u3 = (x < 79.0f)   ? t6 : t7;
    float v0 = (x < -57.0f)  ? u0 : u1;
    float v1 = (x < 45.5f)   ? u2 : u3;
    return (x < -4.5f) ? v0 : v1;
}
static inline u32 f32_radix_key_(float v, u32 asc) {
    union { float f; u32 u; } cv;
    cv.f = v;
    u32 u = cv.u;
    if ((u & 0x7fffffffu) > 0x7f800000u) return 0xffffffffu;
    if (u == 0x80000000u) u = 0u;
    u32 k = (u & 0x80000000u) ? ~u : (u ^ 0x80000000u);
    return asc ? k : ~k;
}
static inline double warp_sum_f64_(double v, u32 lane) {
    union { double d; u32 u[2]; } a, b;
    a.d = v;
#define WSD_STEP(OFF) do { \
        int addr_ = (int) ((lane ^ (OFF)) * 4u); \
        b.u[0] = (u32) __builtin_amdgcn_ds_bpermute(addr_, (int) a.u[0]); \
        b.u[1] = (u32) __builtin_amdgcn_ds_bpermute(addr_, (int) a.u[1]); \
        a.d += b.d; \
    } while (0)
    WSD_STEP(16u); WSD_STEP(8u); WSD_STEP(4u); WSD_STEP(2u); WSD_STEP(1u);
#undef WSD_STEP
    b.u[0] = (u32) __builtin_amdgcn_ds_bpermute(0, (int) a.u[0]);
    b.u[1] = (u32) __builtin_amdgcn_ds_bpermute(0, (int) a.u[1]);
    return b.d;
}
static inline i64 warp_sum_i64_(i64 v, u32 lane) {
    union { i64 i; u32 u[2]; } a, b;
    a.i = v;
#define WSI_STEP(OFF) do { \
        int addr_ = (int) ((lane ^ (OFF)) * 4u); \
        b.u[0] = (u32) __builtin_amdgcn_ds_bpermute(addr_, (int) a.u[0]); \
        b.u[1] = (u32) __builtin_amdgcn_ds_bpermute(addr_, (int) a.u[1]); \
        a.i += b.i; \
    } while (0)
    WSI_STEP(16u); WSI_STEP(8u); WSI_STEP(4u); WSI_STEP(2u); WSI_STEP(1u);
#undef WSI_STEP
    b.u[0] = (u32) __builtin_amdgcn_ds_bpermute(0, (int) a.u[0]);
    b.u[1] = (u32) __builtin_amdgcn_ds_bpermute(0, (int) a.u[1]);
    return b.i;
}

/* LDS scratch shared by reduction kernels. */
extern __attribute__((address_space(3))) float lds_small[1280];
extern __attribute__((address_space(3))) float lds_mm[2048];
extern __attribute__((address_space(3))) double lds_double[64];
""".replace("@@IQ4NL_LO@@", str(IQ4NL_LO)).replace("@@IQ4NL_HI@@", str(IQ4NL_HI)) \
   .replace("@@IQ4NL_LO2@@", str(IQ4NL_LO2)).replace("@@IQ4NL_HI2@@", str(IQ4NL_HI2)) \
   .replace("@@FP4_LO@@", str(FP4_LO)).replace("@@FP4_HI@@", str(FP4_HI))

# ---------------------------------------------------------------------------
# Quantized / float dequantization functions
# ---------------------------------------------------------------------------

QTYPES = []

def add_qtype(name, ggml_type, blk, nbytes, body):
    """body is C code returning float; blk points to block start, j in [0,blk)."""
    QTYPES.append((name, ggml_type, blk, nbytes))
    return f"""
static inline float dq_{name}(const u8 * blk, i32 j) {{
{body}
}}
"""

def emit_dequant_funcs():
    out = []
    def add(name, blk, nbytes, body):
        out.append(f"""
static inline float dq_{name}(const u8 * blk, i32 j) {{
{body}
}}
""")

    add("f32", 32, 128, "    return ((const float *) blk)[j];")
    add("f16", 32, 64, "    return fp16_to_f32(((const u16 *) blk)[j]);")
    add("bf16", 32, 64, "    return bf16_to_f32(((const u16 *) blk)[j]);")

    add("q4_0", 32, 18, """
    float d = fp16_to_f32(load_u16(blk));
    u32 q = blk[2 + (j & 15)];
    i32 nib = (j < 16) ? (i32) (q & 15u) : (i32) (q >> 4);
    return ((float) (nib - 8)) * d;
""")
    add("q4_1", 32, 20, """
    float d = fp16_to_f32(load_u16(blk));
    float m = fp16_to_f32(load_u16(blk + 2));
    u32 q = blk[4 + (j & 15)];
    i32 nib = (j < 16) ? (i32) (q & 15u) : (i32) (q >> 4);
    return (float) nib * d + m;
""")
    add("q5_0", 32, 22, """
    float d = fp16_to_f32(load_u16(blk));
    u32 qh = load_u32(blk + 2);
    u32 q = blk[6 + (j & 15)];
    u32 nib = (j < 16) ? (q & 15u) : (q >> 4);
    u32 hb = (qh >> j) & 1u;
    return (float) ((i32) (nib | (hb << 4)) - 16) * d;
""")
    add("q5_1", 32, 24, """
    float d = fp16_to_f32(load_u16(blk));
    float m = fp16_to_f32(load_u16(blk + 2));
    u32 qh = load_u32(blk + 4);
    u32 q = blk[8 + (j & 15)];
    u32 nib = (j < 16) ? (q & 15u) : (q >> 4);
    u32 hb = (qh >> j) & 1u;
    return (float) (nib | (hb << 4)) * d + m;
""")
    add("q8_0", 32, 34, """
    float d = fp16_to_f32(load_u16(blk));
    i8 q = (i8) blk[2 + j];
    return (float) q * d;
""")
    add("mxfp4", 32, 17, """
    float d = e8m0_half(blk[0]);
    u32 q = blk[1 + (j & 15)];
    u32 nib = (j < 16) ? (q & 15u) : (q >> 4);
    return (float) fp4_val(nib) * d;
""")
    add("q2_k", 256, 84, """
    float d = fp16_to_f32(load_u16(blk + 80));
    float dmin = fp16_to_f32(load_u16(blk + 82));
    i32 h = j >> 7;
    i32 jl = j & 127;
    i32 j4 = jl >> 5;
    i32 pos = jl & 31;
    u32 q = (blk[16 + h * 32 + pos] >> (2 * j4)) & 3u;
    i32 g = h * 8 + j4 * 2 + (pos >= 16 ? 1 : 0);
    u32 sc = blk[g];
    float dl = d * (float) (sc & 15u);
    float ml = dmin * (float) (sc >> 4);
    return dl * (float) q - ml;
""")
    add("q3_k", 256, 110, """
    float d = fp16_to_f32(load_u16(blk + 108));
    u32 aux0 = load_u32(blk + 96);
    u32 aux1 = load_u32(blk + 100);
    u32 tmp = load_u32(blk + 104);
    u32 kmask1 = 0x03030303u;
    u32 kmask2 = 0x0f0f0f0fu;
    u32 a0 = (aux0 & kmask2) | (((tmp >> 0) & kmask1) << 4);
    u32 a1 = (aux1 & kmask2) | (((tmp >> 2) & kmask1) << 4);
    u32 a2 = ((aux0 >> 4) & kmask2) | (((tmp >> 4) & kmask1) << 4);
    u32 a3 = ((aux1 >> 4) & kmask2) | (((tmp >> 6) & kmask1) << 4);
    i32 h = j >> 7;
    i32 jl = j & 127;
    i32 j4 = jl >> 5;
    i32 pos = jl & 31;
    u32 q = (blk[32 + h * 32 + pos] >> (2 * j4)) & 3u;
    u32 mbit = 1u << (h * 4 + j4);
    i32 qv = (i32) q - ((blk[pos] & mbit) ? 0 : 4);
    i32 g = h * 8 + j4 * 2 + (pos >= 16 ? 1 : 0);
    u32 word = (g < 4) ? a0 : (g < 8) ? a1 : (g < 12) ? a2 : a3;
    i32 sc = (i32) ((word >> (8 * (g & 3))) & 0xffu);
    if (sc >= 128) sc -= 256;
    return d * ((float) sc - 32.0f) * (float) qv;
""")
    add("q4_k", 256, 144, """
    float d = fp16_to_f32(load_u16(blk));
    float dmin = fp16_to_f32(load_u16(blk + 2));
    i32 chunk = j >> 6;
    i32 within = j & 63;
    i32 which = within >> 5;
    i32 pos = within & 31;
    u32 q = blk[16 + chunk * 32 + pos];
    u32 qv = which ? (q >> 4) : (q & 15u);
    u32 sc, m;
    get_scale_min_k4(chunk * 2 + which, blk + 4, &sc, &m);
    return d * (float) sc * (float) qv - dmin * (float) m;
""")
    add("q5_k", 256, 176, """
    float d = fp16_to_f32(load_u16(blk));
    float dmin = fp16_to_f32(load_u16(blk + 2));
    i32 chunk = j >> 6;
    i32 within = j & 63;
    i32 which = within >> 5;
    i32 pos = within & 31;
    u32 q = blk[48 + chunk * 32 + pos];
    u32 qv = which ? (q >> 4) : (q & 15u);
    u32 u1 = 1u << (2 * chunk);
    u32 u2 = 2u << (2 * chunk);
    u32 mask = which ? u2 : u1;
    if (blk[16 + pos] & mask) qv += 16u;
    u32 sc, m;
    get_scale_min_k4(chunk * 2 + which, blk + 4, &sc, &m);
    return d * (float) sc * (float) qv - dmin * (float) m;
""")
    add("q6_k", 256, 210, """
    float d = fp16_to_f32(load_u16(blk + 208));
    i32 h = j >> 7;
    i32 o = j & 127;
    i32 seg = o >> 5;
    i32 l = o & 31;
    i32 ql_idx = h * 64 + l + ((seg == 1 || seg == 3) ? 32 : 0);
    i32 qh_idx = h * 32 + l;
    u32 qlb = blk[ql_idx];
    u32 qlb_n = (seg < 2) ? (qlb & 15u) : (qlb >> 4);
    u32 high = ((u32) blk[128 + qh_idx] >> (2 * seg)) & 3u;
    i32 q6 = (i32) (qlb_n | (high << 4)) - 32;
    i32 s_idx = h * 8 + seg * 2 + (l >= 16 ? 1 : 0);
    i8 sc = (i8) blk[192 + s_idx];
    return d * (float) sc * (float) q6;
""")
    add("iq4_nl", 32, 18, """
    float d = fp16_to_f32(load_u16(blk));
    u32 q = blk[2 + (j & 15)];
    u32 nib = (j < 16) ? (q & 15u) : (q >> 4);
    return (float) iq4nl_val(nib) * d;
""")
    add("iq4_xs", 256, 136, """
    float d = fp16_to_f32(load_u16(blk));
    u32 sh = load_u16(blk + 2);
    i32 ib = j >> 5;
    i32 within = j & 31;
    u32 q = blk[8 + ib * 16 + (within & 15)];
    u32 nib = (within < 16) ? (q & 15u) : (q >> 4);
    u32 ls = (((u32) blk[4 + (ib >> 1)] >> (4 * (ib & 1))) & 15u) | (((sh >> (2 * ib)) & 3u) << 4);
    float dl = d * (float) ((i32) ls - 32);
    return (float) iq4nl_val(nib) * dl;
""")
    add("nvfp4", 64, 36, """
    i32 sub = j >> 4;
    i32 within = j & 15;
    u32 q = blk[4 + sub * 8 + (within & 7)];
    u32 nib = (within < 8) ? (q & 15u) : (q >> 4);
    float d = ue4m3_to_f32(blk[sub]);
    return (float) fp4_val(nib) * d;
""")
    add("f8_e4m3", 32, 32, "    return f8_e4m3_to_f32(blk[j]);")
    add("q1_0", 128, 18, """
    float d = fp16_to_f32(load_u16(blk));
    u32 bit = (blk[2 + (j >> 3)] >> (j & 7)) & 1u;
    return bit ? d : -d;
""")
    add("q2_0", 64, 18, """
    float d = fp16_to_f32(load_u16(blk));
    u32 q = (blk[2 + (j >> 2)] >> ((j & 3) * 2)) & 3u;
    return ((float) (i32) q - 1.0f) * d;
""")
    add("tq1_0", 256, 54, """
    float d = fp16_to_f32(load_u16(blk + 52));
    u8 bq;
    if (j < 160) {
        i32 m = j & 31;
        i32 n = j >> 5;
        bq = (u8) (blk[m] * pow3_(n));
    } else if (j < 240) {
        i32 jj = j - 160;
        i32 m = jj & 15;
        i32 n = jj >> 4;
        bq = (u8) (blk[32 + m] * pow3_(n));
    } else {
        i32 jj = j - 240;
        i32 h = jj & 3;
        i32 n = jj >> 2;
        bq = (u8) (blk[48 + h] * pow3_(n));
    }
    i32 xi = (i32) (((u32) bq * 3u) >> 8);
    return ((float) xi - 1.0f) * d;
""")
    add("tq2_0", 256, 66, """
    float d = fp16_to_f32(load_u16(blk + 64));
    i32 chunk = j >> 7;
    i32 rem = j & 127;
    i32 l = rem >> 5;
    i32 m = rem & 31;
    u32 q = (blk[chunk * 32 + m] >> (2 * l)) & 3u;
    return ((float) (i32) q - 1.0f) * d;
""")
    add("ptq1_0", 128, 28, """
    float d = fp16_to_f32(load_u16(blk + 26));
    u8 bq;
    if (j < 80) {
        i32 n = j >> 4;
        i32 m = j & 15;
        bq = (u8) (blk[m] * pow3_(n));
    } else if (j < 120) {
        i32 jj = j - 80;
        i32 n = jj >> 3;
        i32 m = jj & 7;
        bq = (u8) (blk[16 + m] * pow3_(n));
    } else {
        i32 jj = j - 120;
        i32 h = jj & 1;
        i32 n = jj >> 1;
        bq = (u8) (blk[24 + h] * pow3_(n));
    }
    i32 xi = (i32) (((u32) bq * 3u) >> 8);
    return ((float) xi - 1.0f) * d;
""")
    add("iq2_xxs", 256, 66, """
    float d = fp16_to_f32(load_u16(blk));
    i32 ib = j >> 5;
    i32 jj = j & 31;
    i32 l = jj >> 3;
    i32 t = jj & 7;
    u64 base = 2 + 8 * ib;
    u32 aux1 = load_u32(blk + base + 4);
    float db = d * (0.5f + (float) (aux1 >> 28)) * 0.25f;
    u32 grid_idx = blk[base + l];
    u32 signs = ksigns_iq2xs[(aux1 >> (7 * l)) & 127u];
    u64 g = iq2xxs_grid[grid_idx];
    i32 val = (i32) ((g >> (8 * t)) & 0xffu);
    float sg = (signs & (1u << t)) ? -1.0f : 1.0f;
    return db * (float) val * sg;
""")
    add("iq2_xs", 256, 74, """
    float d = fp16_to_f32(load_u16(blk));
    i32 ib = j >> 5;
    i32 jj = j & 31;
    i32 l = jj >> 3;
    i32 t = jj & 7;
    u16 q = load_u16(blk + 2 + 2 * (4 * ib + l));
    u32 sc = blk[66 + ib];
    u32 nib = (l < 2) ? (sc & 15u) : (sc >> 4);
    float db = d * (0.5f + (float) nib) * 0.25f;
    u32 grid_idx = (u32) q & 511u;
    u32 signs = ksigns_iq2xs[((u32) q >> 9) & 127u];
    u64 g = iq2xs_grid[grid_idx];
    i32 val = (i32) ((g >> (8 * t)) & 0xffu);
    float sg = (signs & (1u << t)) ? -1.0f : 1.0f;
    return db * (float) val * sg;
""")
    add("iq2_s", 256, 82, """
    float d = fp16_to_f32(load_u16(blk));
    i32 ib = j >> 5;
    i32 jj = j & 31;
    i32 l = jj >> 3;
    i32 t = jj & 7;
    u32 qh = blk[66 + ib];
    u32 grid_idx = (u32) blk[2 + 4 * ib + l] | ((qh << (8 - 2 * l)) & 0x300u);
    u32 sc = blk[74 + ib];
    u32 nib = (l < 2) ? (sc & 15u) : (sc >> 4);
    float db = d * (0.5f + (float) nib) * 0.25f;
    u32 sign_byte = blk[34 + 4 * ib + l];
    u64 g = iq2s_grid[grid_idx];
    i32 val = (i32) ((g >> (8 * t)) & 0xffu);
    float sg = (sign_byte & (1u << t)) ? -1.0f : 1.0f;
    return db * (float) val * sg;
""")
    add("iq3_xxs", 256, 98, """
    float d = fp16_to_f32(load_u16(blk));
    i32 ib = j >> 5;
    i32 jj = j & 31;
    i32 l = jj >> 3;
    i32 t = jj & 7;
    u32 ss = load_u32(blk + 66 + 4 * ib);
    float db = d * (0.5f + (float) (ss >> 28)) * 0.5f;
    u32 signs = ksigns_iq2xs[(ss >> (7 * l)) & 127u];
    u32 half = (t >= 4) ? 1u : 0u;
    u32 grid_idx = blk[2 + 8 * ib + 2 * l + (i32) half];
    u32 g32 = iq3xxs_grid[grid_idx];
    i32 val = (i32) ((g32 >> (8 * (t & 3))) & 0xffu);
    float sg = (signs & (1u << t)) ? -1.0f : 1.0f;
    return db * (float) val * sg;
""")
    add("iq3_s", 256, 110, """
    float d = fp16_to_f32(load_u16(blk));
    i32 p = j >> 6;
    i32 jj = j & 63;
    i32 sub = jj >> 5;
    i32 l = (jj >> 3) & 3;
    i32 t = j & 7;
    u32 sc = blk[106 + p];
    u32 nib = sub ? (sc >> 4) : (sc & 15u);
    float db = d * (1.0f + 2.0f * (float) nib);
    u32 qh = blk[66 + 2 * p + sub];
    u32 half = (t >= 4) ? 1u : 0u;
    u32 low = blk[2 + 16 * p + 8 * sub + 2 * l + (i32) half];
    u32 hbit = (qh >> (2 * l + (i32) half)) & 1u;
    u32 grid_idx = low | (hbit << 8);
    u32 g32 = iq3s_grid[grid_idx];
    i32 val = (i32) ((g32 >> (8 * (t & 3))) & 0xffu);
    u32 sign_byte = blk[74 + (j >> 3)];
    float sg = (sign_byte & (1u << t)) ? -1.0f : 1.0f;
    return db * (float) val * sg;
""")
    add("iq1_s", 256, 50, """
    float d = fp16_to_f32(load_u16(blk));
    i32 ib = j >> 5;
    i32 jj = j & 31;
    i32 l = jj >> 3;
    i32 t = jj & 7;
    u16 qh = load_u16(blk + 34 + 2 * ib);
    u32 qs = blk[2 + 4 * ib + l];
    u32 grid_idx = qs | ((((u32) qh >> (3 * l)) & 7u) << 8);
    float dl = d * (float) (2 * (((u32) qh >> 12) & 7u) + 1u);
    float delta = (qh & 0x8000u) ? -0.125f : 0.125f;
    u64 g = iq1s_grid[grid_idx];
    i32 gv = (i32) (i8) ((g >> (8 * t)) & 0xffu);
    return dl * ((float) gv + delta);
""")
    add("iq1_m", 256, 56, """
    u16 sc0 = load_u16(blk + 48);
    u16 sc1 = load_u16(blk + 50);
    u16 sc2 = load_u16(blk + 52);
    u16 sc3 = load_u16(blk + 54);
    u16 sf = (u16) ((sc0 >> 12) | ((sc1 >> 8) & 0x00f0u) | ((sc2 >> 4) & 0x0f00u) | (sc3 & 0xf000u));
    float d = fp16_to_f32(sf);
    i32 ib = j >> 5;
    i32 jj = j & 31;
    i32 l = jj >> 3;
    i32 t = jj & 7;
    u16 sc = load_u16(blk + 48 + 2 * (ib >> 1));
    u32 sh = (u32) sc >> (6 * (ib & 1));
    float dl1 = d * (float) (2 * (sh & 7u) + 1u);
    float dl2 = d * (float) (2 * ((sh >> 3) & 7u) + 1u);
    float dl = (l < 2) ? dl1 : dl2;
    u32 qh0 = blk[32 + 2 * ib];
    u32 qh1 = blk[32 + 2 * ib + 1];
    u32 qs = blk[4 * ib + l];
    u32 grid_idx;
    u32 dbit;
    if (l == 0) { grid_idx = qs | ((qh0 << 8) & 0x700u); dbit = qh0 & 0x08u; }
    else if (l == 1) { grid_idx = qs | ((qh0 << 4) & 0x700u); dbit = qh0 & 0x80u; }
    else if (l == 2) { grid_idx = qs | ((qh1 << 8) & 0x700u); dbit = qh1 & 0x08u; }
    else { grid_idx = qs | ((qh1 << 4) & 0x700u); dbit = qh1 & 0x80u; }
    float delta = dbit ? -0.125f : 0.125f;
    u64 g = iq1s_grid[grid_idx];
    i32 gv = (i32) (i8) ((g >> (8 * t)) & 0xffu);
    return dl * ((float) gv + delta);
""")
    return "".join(out), out

# Populate QTYPES metadata (name, ggml enum name, blk, bytes).
QTYPE_META = [
    ("f32", "GGML_TYPE_F32", 32, 128),
    ("f16", "GGML_TYPE_F16", 32, 64),
    ("bf16", "GGML_TYPE_BF16", 32, 64),
    ("q4_0", "GGML_TYPE_Q4_0", 32, 18),
    ("q4_1", "GGML_TYPE_Q4_1", 32, 20),
    ("q5_0", "GGML_TYPE_Q5_0", 32, 22),
    ("q5_1", "GGML_TYPE_Q5_1", 32, 24),
    ("q8_0", "GGML_TYPE_Q8_0", 32, 34),
    ("q2_k", "GGML_TYPE_Q2_K", 256, 84),
    ("q3_k", "GGML_TYPE_Q3_K", 256, 110),
    ("q4_k", "GGML_TYPE_Q4_K", 256, 144),
    ("q5_k", "GGML_TYPE_Q5_K", 256, 176),
    ("q6_k", "GGML_TYPE_Q6_K", 256, 210),
    ("iq4_nl", "GGML_TYPE_IQ4_NL", 32, 18),
    ("iq4_xs", "GGML_TYPE_IQ4_XS", 256, 136),
    ("mxfp4", "GGML_TYPE_MXFP4", 32, 17),
    ("nvfp4", "GGML_TYPE_NVFP4", 64, 36),
    ("f8_e4m3", "GGML_TYPE_F8_E4M3", 32, 32),
    ("q1_0", "GGML_TYPE_Q1_0", 128, 18),
    ("q2_0", "GGML_TYPE_Q2_0", 64, 18),
    ("tq1_0", "GGML_TYPE_TQ1_0", 256, 54),
    ("tq2_0", "GGML_TYPE_TQ2_0", 256, 66),
    ("ptq1_0", "GGML_TYPE_PTQ1_0", 128, 28),
    ("iq2_xxs", "GGML_TYPE_IQ2_XXS", 256, 66),
    ("iq2_xs", "GGML_TYPE_IQ2_XS", 256, 74),
    ("iq2_s", "GGML_TYPE_IQ2_S", 256, 82),
    ("iq3_xxs", "GGML_TYPE_IQ3_XXS", 256, 98),
    ("iq3_s", "GGML_TYPE_IQ3_S", 256, 110),
    ("iq1_s", "GGML_TYPE_IQ1_S", 256, 50),
    ("iq1_m", "GGML_TYPE_IQ1_M", 256, 56),
]

def _nt_weight_loads(code):
    import re
    code = re.sub(r'\baf\[([^\]]+)\]', r'ld_nt_f32x4_(af + (\1))', code)
    av_fn = "ld_nt_f32x4_" if "const f32x4 * av" in code else "ld_nt_u32x4_"
    code = re.sub(r'\b(av|av0|av1)\[([^\]]+)\]', av_fn + r'(\1 + (\2))', code)
    def repl_unaligned(m):
        fn = {"u16_u": "ld_nt_u16_u_", "u32_u": "ld_nt_u32_u_", "u32x4_u": "ld_nt_u32x4_u_"}[m.group(1)]
        expr = m.group(2).strip()
        return f"{fn}({expr})"
    code = re.sub(r'\*\(const\s+(u16_u|u32_u|u32x4_u)\s*\*\)\s*(\([^;,)\n]*\)|[A-Za-z_][A-Za-z0-9_]*)', repl_unaligned, code)
    return code

NT_DUP_KERNELS = {
    "k_mv1_f32", "k_mv_sk_f32",
    "k_mv1_f16", "k_mv_sk_f16",
    "k_mv1_bf16", "k_mv_sk_bf16",
    "k_mv1_q8_0",
    "k_mv1_q4_0", "k_mv_sk_q4_0",
    "k_mv1_q4_1", "k_mv_sk_q4_1",
    "k_mv1_q5_1", "k_mv_sk_q5_1",
    "k_mv1_mxfp4", "k_mv_sk_mxfp4",
    "k_mv8_bf16",
    "k_mv_swiglu_bf16", "k_mv_sk_swiglu_bf16", "k_mv_sk_swiglu_f16", "k_mv_swiglu_f16",
    "k_mv_sk_swiglu_q8_0", "k_mv_swiglu_q8_0",
    "k_mv_hc_pre_bf16", "k_mv_hc_pre_q8_0", "k_mv_sk8_f32", "k_mv_sk2_bf16",
    # Legacy fmt=1 (zip_bf16) and fmt=2 (zip3_bf16) dense kernels removed (superseded by zip3c fmt=3)
    "k_mega_moe_router_sk8_f32", "k_mega_moe_router_bf16", "k_mega_moe_router_zip3_bf16",
}

_RT_SLC_REPLS = (
    ("LD_RT_F32X4_(",              "ld_nt_f32x4_(",              "LD_C_F32X4_("),
    ("LD_RT_U32X4_U_(",            "ld_nt_u32x4_u_(",            "LD_C_U32X4_U_("),
    ("LD_RT_U32X4_(",              "ld_nt_u32x4_(",              "LD_C_U32X4_("),
    ("LD_RT_U32X2_(",              "ld_nt_u32x2_(",              "LD_C_U32X2_("),
    ("LD_RT_U32_U_(",              "ld_nt_u32_u_(",              "LD_C_U32_U_("),
    ("LD_RT_U32_(",                "ld_nt_u32_(",                "LD_C_U32_("),
    ("LD_RT_U16_U_(",              "ld_nt_u16_u_(",              "LD_C_U16_U_("),
    ("w9b_ld_rt_",                 "w9b_ld_slc_",                "w9b_ld_c_"),
    ("w13b_ld_f16_8_tail_buf_rt_", "w13b_ld_f16_8_tail_buf_slc_","w13b_ld_f16_8_tail_buf_c_"),
    ("w12_mvq_ld_b128_rt_",        "w12_mvq_ld_b128_slc_",       "w12_mvq_ld_b128_c_"),
    ("w12_mvq_ld_b64_rt_",         "w12_mvq_ld_b64_slc_",        "w12_mvq_ld_b64_c_"),
    ("w12_mvq_ld_b16_rt_",         "w12_mvq_ld_b16_slc_",        "w12_mvq_ld_b16_c_"),
    ("w12_mall_ld_rt_",            "w12_mall_ld_slc_",           "w12_mall_ld_c_"),
    ("w13e_ld_rt_",                "w13e_ld_slc_",               "w13e_ld_c_"),
    ("w14d_ld_rt_",                "w14d_ld_slc_",               "w14d_ld_c_"),
)

def _split_lds_and_exec(body):
    lds, exe = [], []
    in_macro = False
    for line in body.splitlines():
        s = line.strip()
        if not in_macro and "address_space(3)" in line and "static " in line:
            code_part = line.split("//", 1)[0].rstrip()
            if code_part.endswith(";"):
                lds.append(line)
                continue
        exe.append(line)
        if s.startswith("#define") and s.endswith("\\"):
            in_macro = True
        elif in_macro and not s.endswith("\\"):
            in_macro = False
    return "\n".join(lds), "\n".join(exe)

def _emit_slc_split(slc_body, c_body, expect_slc=True):
    lds_s, exec_slc = _split_lds_and_exec(slc_body)
    _, exec_c = _split_lds_and_exec(c_body)
    exp = 1 if expect_slc else 0
    prefix = (lds_s + "\n") if lds_s else ""
    return (
        f"{prefix}"
        f"    if (__builtin_expect(kfd_slc != 0u, {exp})) {{\n"
        f"{exec_slc}\n"
        f"    }} else {{\n"
        f"{exec_c}\n"
        f"    }}\n"
    )

_INLINE_SLC_KERNELS_PREFIXES = (
    "k_fa_dec_wmma", "k_fa_dec128_g3_", "k_fa_dec256_g3_",
    "k_mm_r4_", "k_mm_r2_",
)

def emit_kernel(name, params, body, attrs=""):
    if attrs:
        attr_s = f"amdgpu_kernel, {attrs}"
    else:
        attr_s = "amdgpu_kernel"
    if name in NT_DUP_KERNELS:
        nt_body = _nt_weight_loads(body)
        if name == "k_mv_hc_pre_bf16":
            import re
            nt_body = re.sub(r'\b(p0|p1|p2|p3)\[(lane|idx)\]', r'ld_nt_u32x4_(\1 + (\2))', nt_body)
        if "zip_bf16" in name or "zip3_bf16" in name:
            import re
            nt_body = re.sub(r'\*\(const\s+u32x2\s*\*\)\s*\(', 'ld_nt_u32x2_(', nt_body)
            nt_body = re.sub(r'\*\(const\s+u32\s*\*\)\s*\(', 'ld_nt_u32_(', nt_body)
            nt_body = re.sub(r'\bsmv\[([^\]]+)\]', r'ld_nt_u32x2_(smv + (\1))', nt_body)
            nt_body = re.sub(r'\bexv\[([^\]]+)\]', r'ld_nt_u32_(exv + (\1))', nt_body)
        split_body = _emit_slc_split(nt_body, body, expect_slc=True)
        sig = ", ".join(list(params) + ["u32 kfd_slc"])
        return f"""
__attribute__(({attr_s})) void {name}({sig}) {{
{split_body}
}}
"""
    if ("u32 kfd_slc" in params and not name.startswith(_INLINE_SLC_KERNELS_PREFIXES)
            and any(rt in body for rt, _, _ in _RT_SLC_REPLS)):
        slc_body = body
        c_body = body
        for rt, slc_r, c_r in _RT_SLC_REPLS:
            if rt in slc_body:
                slc_body = slc_body.replace(rt, slc_r)
                c_body = c_body.replace(rt, c_r)
        exp_slc = not name.startswith("k_fa_dec")
        body = _emit_slc_split(slc_body, c_body, expect_slc=exp_slc)
    sig = ", ".join(params)
    return f"""
__attribute__(({attr_s})) void {name}({sig}) {{
{body}
}}
"""

# ---------------------------------------------------------------------------
# Unary / GLU / elementwise kernels
# ---------------------------------------------------------------------------

FLOAT_TYPES = [("f32", "float", "u8", ""), ("f16", "u16", "u8", ""), ("bf16", "u16", "u8", "")]

BINARY_OPS = ["add", "sub", "mul", "div"]

QCOPY_QUANT = [
    "q4_0", "q4_1", "q5_0", "q5_1", "q8_0", "q2_k", "q3_k", "q4_k", "q5_k", "q6_k",
    "iq4_nl", "iq4_xs", "mxfp4", "nvfp4", "q1_0", "q2_0", "tq1_0", "tq2_0", "ptq1_0",
]

def qmeta(name):
    for entry in QTYPE_META:
        if entry[0] == name:
            return entry
    raise KeyError(name)

__all__ = [
    "Path", "Template", "math", "re", "sys",
    "pack_bytes", "IQ4NL_LO", "IQ4NL_HI", "IQ4NL_LO2", "IQ4NL_HI2", "FP4_LO", "FP4_HI",
    "PRELUDE", "QTYPES", "add_qtype", "emit_dequant_funcs", "QTYPE_META",
    "_nt_weight_loads", "NT_DUP_KERNELS", "_RT_SLC_REPLS", "_split_lds_and_exec",
    "_emit_slc_split", "_INLINE_SLC_KERNELS_PREFIXES", "emit_kernel",
    "FLOAT_TYPES", "BINARY_OPS", "QCOPY_QUANT", "qmeta",
]
