#!/usr/bin/env python3
"""Generate standalone gfx1151 kernels for the direct /dev/kfd backend.

No external generator or HIP runtime is used. The script emits a
plain freestanding C translation unit that clang compiles directly for
amdgcn-amd-amdhsa (gfx1151) into the KFD HSACO code object.
"""

from pathlib import Path
from string import Template
import sys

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
typedef _Float16 f16x2 __attribute__((ext_vector_type(2)));
typedef u32 u32_u __attribute__((aligned(1)));
typedef u64 u64_u __attribute__((aligned(1)));
typedef u32 u32x4_u __attribute__((ext_vector_type(4), aligned(1)));
typedef u16 u16_u __attribute__((aligned(1)));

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

static inline u32 pack_f16_fma_u4_(f16 dl, f16 ml, u32 q0, u32 q1) {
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

static inline void lds_store_f16x16_bk32_s_(__attribute__((address_space(3))) f16 * base, u32 r, u32 ks, f16x16 val) {
    union { f16x16 f; u32x4 v[2]; } u;
    u.f = val;
    const u32 sw = (r >> 1) & 3u;
    const u32 c0 = (ks >> 3) ^ sw;
    const u32 c1 = ((ks >> 3) + 1u) ^ sw;
    *(__attribute__((address_space(3))) u32x4 *)(base + r * 32u + c0 * 8u) = u.v[0];
    *(__attribute__((address_space(3))) u32x4 *)(base + r * 32u + c1 * 8u) = u.v[1];
}

static inline f16x16 lds_load_f16x16_bk128_(const __attribute__((address_space(3))) f16 * base, u32 r, u32 ks) {
    const u32 sw = r & 15u;
    const u32 g0 = (ks >> 3) ^ sw;
    const u32 g1 = ((ks >> 3) + 1u) ^ sw;
    u32x4 v0 = *(const __attribute__((address_space(3))) u32x4 *)(base + r * 128u + g0 * 8u);
    u32x4 v1 = *(const __attribute__((address_space(3))) u32x4 *)(base + r * 128u + g1 * 8u);
    union { u32 u[8]; f16x16 f; } res;
    res.u[0] = v0[0]; res.u[1] = v0[1]; res.u[2] = v0[2]; res.u[3] = v0[3];
    res.u[4] = v1[0]; res.u[5] = v1[1]; res.u[6] = v1[2]; res.u[7] = v1[3];
    return res.f;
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
static inline float fast_rcpf_(float x) {
    float r;
    __asm__("v_rcp_f32 %0, %1" : "=v"(r) : "v"(x));
    return r;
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
#define GBARRIER() __asm__ volatile("s_waitcnt vmcnt(0)\n\ts_waitcnt lgkmcnt(0)\n\ts_dcache_inv\n\ts_barrier" ::: "memory")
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



static inline bool idx_better_(const float * sr, u32 a, u32 b, u32 asc) {
    if (a == 0xffffffffu) return false;
    if (b == 0xffffffffu) return true;
    float va = sr[a];
    float vb = sr[b];
    if (va < vb) return asc ? true : false;
    if (va > vb) return asc ? false : true;
    return a < b;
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
        default: return x;
    }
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
static inline void warp_sum4_dpp_(float * o0, float * o1, float * o2, float * o3,
                                  float v0, float v1, float v2, float v3) {
    *o0 = warp_sum_dpp_(v0);
    *o1 = warp_sum_dpp_(v1);
    *o2 = warp_sum_dpp_(v2);
    *o3 = warp_sum_dpp_(v3);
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
static inline bool val_idx_better_(float va, u32 a, float vb, u32 b, u32 asc) {
    if (a == 0xffffffffu) return false;
    if (b == 0xffffffffu) return true;
    if (va < vb) return asc != 0u;
    if (va > vb) return asc == 0u;
    return a < b;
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


def emit_dq(name, blk, nbytes, body):
    QTYPES.append((name, "", blk, nbytes))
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


OCC16_KERNELS_128 = {
    "k_mm_id_fast8_q8_0",
    "k_fa_decode256_g4_f16",
}

def emit_kernel(name, params, body, attrs=""):
    sig = ", ".join(params)
    if attrs:
        attr_s = f"amdgpu_kernel, {attrs}"
    elif name in OCC16_KERNELS_128:
        attr_s = "amdgpu_kernel, amdgpu_flat_work_group_size(128, 128), amdgpu_waves_per_eu(13, 16)"
    else:
        attr_s = "amdgpu_kernel"
    return f"""
__attribute__(({attr_s})) void {name}({sig}) {{
{body}
}}
"""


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
    u32 i = (WG_X() * 256u + LID_X()) * 4u;
    if (i < n) {
        f32x4 v = *((const f32x4 *) (a + i));
        *((f32x4 *) (out + i)) = v;
    }
"""))
    out.append(emit_kernel("k_scale_f32", ["const float * a", "float * out", "float s", "u32 n"], """
    u32 i = WG_X() * 256u + LID_X();
    if (i < n) out[i] = a[i] * s;
"""))
    out.append(emit_kernel("k_scale_f32_v4", ["const float * a", "float * out", "float s", "u32 n"], """
    u32 i = (WG_X() * 256u + LID_X()) * 4u;
    if (i < n) {
        f32x4 v = *((const f32x4 *) (a + i));
        v *= s;
        *((f32x4 *) (out + i)) = v;
    }
"""))
    for opname, op in (("add", "+"), ("sub", "-"), ("mul", "*")):
        out.append(emit_kernel(f"k_{opname}_f32",
                               ["const float * a", "const float * b", "float * out", "u32 n"],
                               f"""
    u32 i = WG_X() * 256u + LID_X();
    if (i < n) out[i] = a[i] {op} b[i];
"""))
        out.append(emit_kernel(f"k_{opname}_f32_v4",
                               ["const float * a", "const float * b", "float * out", "u32 n"],
                               f"""
    u32 i = (WG_X() * 256u + LID_X()) * 4u;
    if (i < n) {{
        f32x4 va = *((const f32x4 *) (a + i));
        f32x4 vb = *((const f32x4 *) (b + i));
        *((f32x4 *) (out + i)) = va {op} vb;
    }}
"""))
    out.append(emit_kernel("k_fill_f32", ["float * out", "float value", "u32 n"], """
    u32 i = WG_X() * 256u + LID_X();
    if (i < n) out[i] = value;
"""))
    out.append(emit_kernel("k_fill_f32_v4", ["float * out", "float value", "u32 n"], """
    u32 i = (WG_X() * 256u + LID_X()) * 4u;
    if (i < n) {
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


# ---------------------------------------------------------------------------
# Unary / GLU / elementwise kernels
# ---------------------------------------------------------------------------

FLOAT_TYPES = [("f32", "float", "u8", ""), ("f16", "u16", "u8", ""), ("bf16", "u16", "u8", "")]


def emit_unary_ops():
    out = []
    # op name -> C expression using x
    ops = {
        "abs": "fabsf(x)",
        "sgn": "(x > 0.0f ? 1.0f : (x < 0.0f ? -1.0f : 0.0f))",
        "neg": "-x",
        "step": "(x > 0.0f ? 1.0f : 0.0f)",
        "tanh": "tanhf_(x)",
        "elu": "(x > 0.0f ? x : expm1f_(x))",
        "relu": "(x > 0.0f ? x : 0.0f)",
        "sigmoid": "sigmoid_f32_(x)",
        "gelu": "gelu_f32_(x)",
        "gelu_quick": "gelu_quick_f32_(x)",
        "silu": "silu_f32_(x)",
        "hardswish": "x * fclamp_((x + 3.0f) / 6.0f, 0.0f, 1.0f)",
        "hardsigmoid": "fclamp_((x + 3.0f) / 6.0f, 0.0f, 1.0f)",
        "exp": "expf(x)",
        "expm1": "(expf(x) - 1.0f)",
        "softplus": "softplusf_(x)",
        "gelu_erf": "gelu_erf_f32_(x)",
        "floor": "floorf(x)",
        "ceil": "ceilf(x)",
        "round": "roundf(x)",
        "trunc": "truncf(x)",
    }
    for tname, ctype, off, _ in FLOAT_TYPES:
        esize = 4 if tname == "f32" else 2
        load = "*(const float *) (a + (u64) i * 4u)" if tname == "f32" else \
               ("fp16_to_f32(*(const u16 *) (a + (u64) i * 2u))" if tname == "f16" else
                "bf16_to_f32(*(const u16 *) (a + (u64) i * 2u))")
        store = "*(float *) (dst + (u64) i * 4u) = y;" if tname == "f32" else \
                ("*(u16 *) (dst + (u64) i * 2u) = f32_to_fp16(y);" if tname == "f16" else
                 "*(u16 *) (dst + (u64) i * 2u) = f32_to_bf16(y);")
        for opname, expr in ops.items():
            body = f"""
    u32 i = WG_X() * 256u + LID_X();
    if (i < n) {{
        float x = {load};
        float y = {expr};
        {store}
    }}
"""
            out.append(emit_kernel(f"k_unary_{opname}_{tname}",
                                   ["const u8 * a", "u8 * dst", "u32 n"], body))
        # xielu with parameters
        body = f"""
    u32 i = WG_X() * 256u + LID_X();
    if (i < n) {{
        float x = {load};
        float y;
        if (x > 0.0f) {{
            y = ap * x * x + beta * x;
        }} else {{
            float mx = fminf_(x, eps);
            y = (expm1f_(mx) - x) * an + beta * x;
        }}
        {store}
    }}
"""
        out.append(emit_kernel(f"k_xielu_{tname}",
                               ["const u8 * a", "u8 * dst", "float an", "float ap",
                                "float beta", "float eps", "u32 n"], body))
        # dedicated unary ops
        for opname, expr in (("sqr", "x * x"), ("sqrt", "sqrtf(x)"), ("log", "logf(x)"),
                             ("sin", "sinf(x)"), ("cos", "cosf(x)")):
            body = f"""
    u32 i = WG_X() * 256u + LID_X();
    if (i < n) {{
        float x = {load};
        float y = {expr};
        {store}
    }}
"""
            out.append(emit_kernel(f"k_{opname}_{tname}",
                                   ["const u8 * a", "u8 * dst", "u32 n"], body))
        # clamp
        body = f"""
    u32 i = WG_X() * 256u + LID_X();
    if (i < n) {{
        float x = {load};
        float y = fminf_(fmaxf_(x, minv), maxv);
        {store}
    }}
"""
        out.append(emit_kernel(f"k_clamp_{tname}",
                               ["const u8 * a", "u8 * dst", "float minv", "float maxv", "u32 n"], body))
        # scale_bias
        body = f"""
    u32 i = WG_X() * 256u + LID_X();
    if (i < n) {{
        float x = {load};
        float y = x * s + b;
        {store}
    }}
"""
        out.append(emit_kernel(f"k_scale_bias_{tname}",
                               ["const u8 * a", "u8 * dst", "float s", "float b", "u32 n"], body))
        # fill
        body = f"""
    u32 i = WG_X() * 256u + LID_X();
    if (i < n) {{
        float y = value;
        {store}
    }}
"""
        if tname != "f32":
            out.append(emit_kernel(f"k_fill_{tname}",
                                   ["u8 * dst", "float value", "u32 n"], body))
        # leaky relu
        body = f"""
    u32 i = WG_X() * 256u + LID_X();
    if (i < n) {{
        float x = {load};
        float y = (x > 0.0f ? x : x * slope);
        {store}
    }}
"""
        out.append(emit_kernel(f"k_leaky_relu_{tname}",
                               ["const u8 * a", "u8 * dst", "float slope", "u32 n"], body))
    v4_ops = {
        "silu": "silu_f32_(x)",
        "sigmoid": "sigmoid_f32_(x)",
        "softplus": "softplusf_(x)",
        "gelu": "gelu_f32_(x)",
        "gelu_erf": "gelu_erf_f32_(x)",
        "gelu_quick": "gelu_quick_f32_(x)",
        "relu": "(x > 0.0f ? x : 0.0f)",
        "exp": "expf(x)",
        "tanh": "tanhf_(x)",
        "neg": "-x",
        "abs": "fabsf(x)",
    }
    for opname, expr in v4_ops.items():
        e0 = expr.replace("(x)", "(v[0])").replace("x", "v[0]") if opname != "exp" else "expf(v[0])"
        e1 = expr.replace("(x)", "(v[1])").replace("x", "v[1]") if opname != "exp" else "expf(v[1])"
        e2 = expr.replace("(x)", "(v[2])").replace("x", "v[2]") if opname != "exp" else "expf(v[2])"
        e3 = expr.replace("(x)", "(v[3])").replace("x", "v[3]") if opname != "exp" else "expf(v[3])"
        body = f"""
    u32 i = (WG_X() * 256u + LID_X()) * 4u;
    if (i < n) {{
        f32x4 v = *(const f32x4 *) (a + (u64) i * 4u);
        f32x4 r;
        r[0] = {e0};
        r[1] = {e1};
        r[2] = {e2};
        r[3] = {e3};
        *(f32x4 *) (dst + (u64) i * 4u) = r;
    }}
"""
        out.append(emit_kernel(f"k_unary_{opname}_f32_v4",
                               ["const u8 * a", "u8 * dst", "u32 n"], body))
    return out


def emit_glu_kernels():
    out = []
    glu_ops = {
        "reglu": "((x > 0.0f ? x : 0.0f) * g)",
        "geglu": "(gelu_f32_(x) * g)",
        "swiglu": "(silu_f32_(x) * g)",
        "swiglu_oai": "0",  # handled specially
        "geglu_erf": "(gelu_erf_f32_(x) * g)",
        "geglu_quick": "(gelu_quick_f32_(x) * g)",
        "swiglu_clamp": "0",  # handled specially
    }
    for tname, ctype, off, _ in FLOAT_TYPES:
        load_a = "*(const float *) (ap + (u64) col * 4u)" if tname == "f32" else \
                 ("fp16_to_f32(*(const u16 *) (ap + (u64) col * 2u))" if tname == "f16" else
                  "bf16_to_f32(*(const u16 *) (ap + (u64) col * 2u))")
        load_b = "*(const float *) (bp + (u64) col * 4u)" if tname == "f32" else \
                 ("fp16_to_f32(*(const u16 *) (bp + (u64) col * 2u))" if tname == "f16" else
                  "bf16_to_f32(*(const u16 *) (bp + (u64) col * 2u))")
        store = "*(float *) (dp + (u64) col * 4u) = y;" if tname == "f32" else \
                ("*(u16 *) (dp + (u64) col * 2u) = f32_to_fp16(y);" if tname == "f16" else
                 "*(u16 *) (dp + (u64) col * 2u) = f32_to_bf16(y);")
        for opname, expr in glu_ops.items():
            if opname == "swiglu_oai":
                calc = """
        float x2 = fminf_(x, limit);
        float y2 = fclamp_(g, -limit, limit);
        float y = (x2 / (1.0f + expf(alpha * (-x2)))) * (y2 + 1.0f);"""
            elif opname == "swiglu_clamp":
                calc = """
        float gate = fminf_(x, limit);
        float up = fclamp_(g, -limit, limit);
        float y = silu_f32_(gate) * up;"""
            else:
                calc = f"        float y = {expr};"
            body = f"""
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
    const u8 * ap;
    const u8 * bp;
    u32 esize = {4 if tname == "f32" else 2}u;
    if (split) {{
        ap = a + a_off;
        bp = b + b_off;
    }} else {{
        ap = a + a_off + (u64) (swapped ? nc : 0u) * esize;
        bp = a + a_off + (u64) (swapped ? 0u : nc) * esize;
    }}
    u8 * dp = dst + d_off;
    float x = {load_a};
    float g = {load_b};
{calc}
    {store}
"""
            out.append(emit_kernel(f"k_glu_{opname}_{tname}",
                                   ["const u8 * a", "const u8 * b", "u8 * dst",
                                    "u32 nc", "u32 swapped", "u32 split",
                                    "float alpha", "float limit",
                                    "u32 ne1", "u32 ne2", "u32 ne3",
                                    "u64 a_nb1", "u64 a_nb2", "u64 a_nb3",
                                    "u64 b_nb1", "u64 b_nb2", "u64 b_nb3",
                                    "u64 d_nb1", "u64 d_nb2", "u64 d_nb3"], body))
    for opname, fn in (("swiglu", "silu_f32_(X) * G"),
                       ("geglu", "gelu_f32_(X) * G"),
                       ("reglu", "(X > 0.0f ? X : 0.0f) * G"),
                       ("geglu_erf", "gelu_erf_f32_(X) * G"),
                       ("geglu_quick", "gelu_quick_f32_(X) * G")):
        lines_v4 = []
        for k in range(4):
            e = fn.replace("X", f"vx[{k}]").replace("G", f"vg[{k}]")
            lines_v4.append(f"    vr[{k}] = {e};")
        body = f"""
    u32 col = (WG_X() * 256u + LID_X()) * 4u;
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
    const u8 * ap = split ? (a + a_off) : (a + a_off + (u64) (swapped ? nc : 0u) * 4u);
    const u8 * bp = split ? (b + b_off) : (a + a_off + (u64) (swapped ? 0u : nc) * 4u);
    u8 * dp = dst + d_off;
    f32x4 vx = *(const f32x4 *) (ap + (u64) col * 4u);
    f32x4 vg = *(const f32x4 *) (bp + (u64) col * 4u);
    f32x4 vr;
{chr(10).join(lines_v4)}
    *(f32x4 *) (dp + (u64) col * 4u) = vr;
"""
        out.append(emit_kernel(f"k_glu_{opname}_f32_v4",
                               ["const u8 * a", "const u8 * b", "u8 * dst",
                                "u32 nc", "u32 swapped", "u32 split",
                                "float alpha", "float limit",
                                "u32 ne1", "u32 ne2", "u32 ne3",
                                "u64 a_nb1", "u64 a_nb2", "u64 a_nb3",
                                "u64 b_nb1", "u64 b_nb2", "u64 b_nb3",
                                "u64 d_nb1", "u64 d_nb2", "u64 d_nb3"], body))
    return out


BINARY_OPS = ["add", "sub", "mul", "div"]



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
        else if (op == 15u) r[c] = (x > 20.0f) ? x : logf(1.0f + fast_expf_(x));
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
        # 32x32 LDS tiled transpose (stride 33 -> zero bank conflicts)
        # src has logical shape [ne0, ne1, ne2, ne3] with s_nb1 == es (dim1 contiguous),
        # s_nb0 >= ne1*es; dst has d_nb0 == es (dim0 contiguous).
        out.append(emit_kernel(f"k_transpose_{ctype}",
            ["const u8 * src", "u8 * dst",
             "u32 ne0", "u32 ne1", "u32 ne2", "u32 ne3",
             "u64 s_nb0", "u64 s_nb2", "u64 s_nb3",
             "u64 d_nb1", "u64 d_nb2", "u64 d_nb3",
             "u32 tx_tiles", "u32 ty_tiles"], f"""
    __attribute__((address_space(3), aligned(16))) static {ctype} tile[32 * 33];
    const u32 lx = LID_X() & 31u;
    const u32 ly = LID_X() >> 5;
    const u32 tx = WG_X();
    const u32 ty = WG_Y();
    const u32 z = WG_Z();
    const u32 i2 = z % ne2;
    const u32 i3 = z / ne2;
    if (tx >= tx_tiles || ty >= ty_tiles || i3 >= ne3) return;
    const u8 * sb = src + (u64) i2 * s_nb2 + (u64) i3 * s_nb3;
    u8 * db = dst + (u64) i2 * d_nb2 + (u64) i3 * d_nb3;
    // Load coalesced along src dim1 (i1 = ty*32 + lx), i0 = tx*32 + ly + 8*p
    const u32 i1_r = ty * 32u + lx;
    if (i1_r < ne1) {{
        for (u32 p = 0u; p < 4u; ++p) {{
            u32 r0 = ly + p * 8u;
            u32 i0_r = tx * 32u + r0;
            if (i0_r < ne0) {{
                tile[r0 * 33u + lx] = *(const {ctype} *) (sb + (u64) i0_r * s_nb0 + (u64) i1_r * {es}u);
            }}
        }}
    }}
    BARRIER();
    // Store coalesced along dst dim0 (i0 = tx*32 + lx), i1 = ty*32 + ly + 8*p
    const u32 i0_w = tx * 32u + lx;
    if (i0_w < ne0) {{
        for (u32 p = 0u; p < 4u; ++p) {{
            u32 r1 = ly + p * 8u;
            u32 i1_w = ty * 32u + r1;
            if (i1_w < ne1) {{
                *({ctype} *) (db + (u64) i1_w * d_nb1 + (u64) i0_w * {es}u) = tile[lx * 33u + r1];
            }}
        }}
    }}
"""))
    # Fast contiguous F32 <-> F16 / BF16 v4 conversion kernels
    out.append(emit_kernel("k_copy_f32_to_f16_v4", ["const float * src", "u16 * dst", "u32 n"], """
    u32 i = (WG_X() * 256u + LID_X()) * 4u;
    if (i < n) {
        f32x4 v = *(const f32x4 *) (src + i);
        u32 p0 = (u32) f32_to_fp16(v[0]) | ((u32) f32_to_fp16(v[1]) << 16);
        u32 p1 = (u32) f32_to_fp16(v[2]) | ((u32) f32_to_fp16(v[3]) << 16);
        u32 * dp = (u32 *) (dst + i);
        dp[0] = p0; dp[1] = p1;
    }
"""))
    out.append(emit_kernel("k_copy_f16_to_f32_v4", ["const u16 * src", "float * dst", "u32 n"], """
    u32 i = (WG_X() * 256u + LID_X()) * 4u;
    if (i < n) {
        const u32 * sp = (const u32 *) (src + i);
        u32 p0 = sp[0], p1 = sp[1];
        f32x4 v;
        v[0] = fp16_to_f32((u16) p0);
        v[1] = fp16_to_f32((u16) (p0 >> 16));
        v[2] = fp16_to_f32((u16) p1);
        v[3] = fp16_to_f32((u16) (p1 >> 16));
        *(f32x4 *) (dst + i) = v;
    }
"""))
    out.append(emit_kernel("k_copy_f32_to_bf16_v4", ["const float * src", "u16 * dst", "u32 n"], """
    u32 i = (WG_X() * 256u + LID_X()) * 4u;
    if (i < n) {
        f32x4 v = *(const f32x4 *) (src + i);
        u32 p0 = (u32) f32_to_bf16(v[0]) | ((u32) f32_to_bf16(v[1]) << 16);
        u32 p1 = (u32) f32_to_bf16(v[2]) | ((u32) f32_to_bf16(v[3]) << 16);
        u32 * dp = (u32 *) (dst + i);
        dp[0] = p0; dp[1] = p1;
    }
"""))
    out.append(emit_kernel("k_copy_bf16_to_f32_v4", ["const u16 * src", "float * dst", "u32 n"], """
    u32 i = (WG_X() * 256u + LID_X()) * 4u;
    if (i < n) {
        const u32 * sp = (const u32 *) (src + i);
        u32 p0 = sp[0], p1 = sp[1];
        f32x4 v;
        v[0] = bf16_to_f32((u16) p0);
        v[1] = bf16_to_f32((u16) (p0 >> 16));
        v[2] = bf16_to_f32((u16) p1);
        v[3] = bf16_to_f32((u16) (p1 >> 16));
        *(f32x4 *) (dst + i) = v;
    }
"""))
    out.append(emit_kernel("k_copy_convert",
        ["const u8 * src", "u8 * dst", "u32 stype", "u32 dtype",
         "u32 s_ne0", "u32 s_ne1", "u32 s_ne2", "u32 s_ne3",
         "u32 d_ne0", "u32 d_ne1", "u32 d_ne2", "u32 d_ne3",
         "u64 s_nb0", "u64 s_nb1", "u64 s_nb2", "u64 s_nb3",
         "u64 d_nb0", "u64 d_nb1", "u64 d_nb2", "u64 d_nb3"], """
    u64 i = (u64) WG_X() * 256u + LID_X();
    u64 total = (u64) s_ne0 * s_ne1 * s_ne2 * s_ne3;
    if (i >= total) return;
    u64 t = i;
    u32 s0 = (u32) (t % s_ne0); t /= s_ne0;
    u32 s1 = (u32) (t % s_ne1); t /= s_ne1;
    u32 s2 = (u32) (t % s_ne2); t /= s_ne2;
    u32 s3 = (u32) t;
    t = i;
    u32 d0 = (u32) (t % d_ne0); t /= d_ne0;
    u32 d1 = (u32) (t % d_ne1); t /= d_ne1;
    u32 d2 = (u32) (t % d_ne2); t /= d_ne2;
    u32 d3 = (u32) t;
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
    const u8 * srow = a + (u64) row * a_nb1 + (u64) i11 * a_nb2 + (u64) i12 * a_nb3;
    u8 * drow = dst + (u64) i10 * d_nb1 + (u64) i11 * d_nb2 + (u64) i12 * d_nb3;
    u32 col = col_tile * 256u + LID_X();
    if (col < nc) {
        ((i32 *) drow)[col] = ((const i32 *) srow)[col];
    }
"""))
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
# Copy / normalization / rope / softmax / flash attention
# ---------------------------------------------------------------------------

def emit_copy_generic():
    body = """
    u64 i = (u64) WG_X() * 256u + LID_X();
    u64 total = (u64) ne0 * ne1 * ne2 * ne3;
    if (i >= total) return;
    u64 t = i;
    u32 i0 = (u32) (t % ne0); t /= ne0;
    u32 i1 = (u32) (t % ne1); t /= ne1;
    u32 i2 = (u32) (t % ne2); t /= ne2;
    u32 i3 = (u32) t;
    u64 so = (u64) i0 * s_nb0 + (u64) i1 * s_nb1 + (u64) i2 * s_nb2 + (u64) i3 * s_nb3;
    u64 doff = (u64) i0 * d_nb0 + (u64) i1 * d_nb1 + (u64) i2 * d_nb2 + (u64) i3 * d_nb3;
    if (stype == 3u && dtype == 3u) {
        *(i32 *) (dst + doff) = *(const i32 *) (src + so);
        return;
    }
    float v = load_float_type(src, so, stype);
    store_float_type(dst, doff, dtype, v);
"""
    return emit_kernel("k_copy_generic",
                       ["const u8 * src", "u8 * dst",
                        "u32 stype", "u32 dtype",
                        "u32 ne0", "u32 ne1", "u32 ne2", "u32 ne3",
                        "u64 s_nb0", "u64 s_nb1", "u64 s_nb2", "u64 s_nb3",
                        "u64 d_nb0", "u64 d_nb1", "u64 d_nb2", "u64 d_nb3"], body)


def emit_norm_kernels():
    out = []
    # Generic RMS norm (f32 / bf16): warp_sum_ (zero LDS barriers!)
    for tname, ctype, off, _ in FLOAT_TYPES:
        if tname == "f16":
            continue
        load_expr = "*(const float *) (xp + (u64) idx * a_nb0)" if tname == "f32" else \
                    "bf16_to_f32(*(const u16 *) (xp + (u64) idx * a_nb0))"
        store_expr = "*(float *) (yp + (u64) idx * d_nb0) = v;" if tname == "f32" else \
                     "*(u16 *) (yp + (u64) idx * d_nb0) = f32_to_bf16(v);"
        body = f"""
    u32 lane = LID_X();
    u32 row = WG_X();
    u32 rows = ne1 * ne2 * ne3;
    if (row >= rows) return;
    u32 t = row;
    u32 i1 = t % ne1; t /= ne1;
    u32 i2 = t % ne2;
    u32 i3 = t / ne2;
    const u8 * xp = a + (u64) i1 * a_nb1 + (u64) i2 * a_nb2 + (u64) i3 * a_nb3;
    u8 * yp = dst + (u64) i1 * d_nb1 + (u64) i2 * d_nb2 + (u64) i3 * d_nb3;
    float sum = 0.0f;
    for (u32 idx = lane; idx < ne0; idx += 32u) {{
        float x = {load_expr};
        sum += x * x;
    }}
    float tot = warp_sum_(sum, lane);
    float inv = 1.0f / sqrtf(tot / (float) ne0 + eps);
    for (u32 idx = lane; idx < ne0; idx += 32u) {{
        float v = {load_expr} * inv;
        {store_expr}
    }}
"""
        out.append(emit_kernel(f"k_rms_norm_{tname}",
                               ["const u8 * a", "u8 * dst",
                                "u32 ne0", "u32 ne1", "u32 ne2", "u32 ne3",
                                "u64 a_nb0", "u64 a_nb1", "u64 a_nb2", "u64 a_nb3",
                                "u64 d_nb0", "u64 d_nb1", "u64 d_nb2", "u64 d_nb3",
                                "float eps"], body))
    # Fast F32 RMS norm: 1-wave register-cached single-pass for ne0 <= 1024 (0 barriers, 0 LDS)
    out.append(emit_kernel("k_rms_norm_f32_v4_32",
                           ["const u8 * a", "u8 * dst",
                            "u32 ne0", "u32 ne1", "u32 ne2", "u32 ne3",
                            "u64 a_nb1", "u64 a_nb2", "u64 a_nb3",
                            "u64 d_nb1", "u64 d_nb2", "u64 d_nb3",
                            "float eps"], """
    const u32 lane = LID_X() & 31u;
    const u32 row = WG_X() * 8u + (LID_X() >> 5);
    const u32 rows = ne1 * ne2 * ne3;
    if (row >= rows) return;
    u32 t = row;
    u32 i1 = t % ne1; t /= ne1;
    u32 i2 = t % ne2;
    u32 i3 = t / ne2;
    const f32x4 * xp = (const f32x4 *) (a + (u64) i1 * a_nb1 + (u64) i2 * a_nb2 + (u64) i3 * a_nb3);
    f32x4 * yp = (f32x4 *) (dst + (u64) i1 * d_nb1 + (u64) i2 * d_nb2 + (u64) i3 * d_nb3);
    const u32 n4 = ne0 >> 2;
    if (n4 <= 32u) {
        f32x4 v0 = (lane < n4) ? xp[lane] : (f32x4){0,0,0,0};
        float sum = v0[0]*v0[0] + v0[1]*v0[1] + v0[2]*v0[2] + v0[3]*v0[3];
        float inv = 1.0f / sqrtf(warp_sum_(sum, lane) / (float) ne0 + eps);
        if (lane < n4) yp[lane] = v0 * inv;
    } else if (n4 <= 64u) {
        f32x4 v0 = xp[lane];
        f32x4 v1 = (lane + 32u < n4) ? xp[lane + 32u] : (f32x4){0,0,0,0};
        float sum = v0[0]*v0[0] + v0[1]*v0[1] + v0[2]*v0[2] + v0[3]*v0[3]
                  + v1[0]*v1[0] + v1[1]*v1[1] + v1[2]*v1[2] + v1[3]*v1[3];
        float inv = 1.0f / sqrtf(warp_sum_(sum, lane) / (float) ne0 + eps);
        yp[lane] = v0 * inv;
        if (lane + 32u < n4) yp[lane + 32u] = v1 * inv;
    } else if (n4 == 256u) {
        f32x4 v0 = xp[lane + 0u],   v1 = xp[lane + 32u],  v2 = xp[lane + 64u],  v3 = xp[lane + 96u];
        f32x4 v4 = xp[lane + 128u], v5 = xp[lane + 160u], v6 = xp[lane + 192u], v7 = xp[lane + 224u];
        float sum = v0[0]*v0[0] + v0[1]*v0[1] + v0[2]*v0[2] + v0[3]*v0[3]
                  + v1[0]*v1[0] + v1[1]*v1[1] + v1[2]*v1[2] + v1[3]*v1[3]
                  + v2[0]*v2[0] + v2[1]*v2[1] + v2[2]*v2[2] + v2[3]*v2[3]
                  + v3[0]*v3[0] + v3[1]*v3[1] + v3[2]*v3[2] + v3[3]*v3[3]
                  + v4[0]*v4[0] + v4[1]*v4[1] + v4[2]*v4[2] + v4[3]*v4[3]
                  + v5[0]*v5[0] + v5[1]*v5[1] + v5[2]*v5[2] + v5[3]*v5[3]
                  + v6[0]*v6[0] + v6[1]*v6[1] + v6[2]*v6[2] + v6[3]*v6[3]
                  + v7[0]*v7[0] + v7[1]*v7[1] + v7[2]*v7[2] + v7[3]*v7[3];
        float inv = 1.0f / sqrtf(warp_sum_(sum, lane) / (float) ne0 + eps);
        yp[lane + 0u]   = v0 * inv; yp[lane + 32u]  = v1 * inv;
        yp[lane + 64u]  = v2 * inv; yp[lane + 96u]  = v3 * inv;
        yp[lane + 128u] = v4 * inv; yp[lane + 160u] = v5 * inv;
        yp[lane + 192u] = v6 * inv; yp[lane + 224u] = v7 * inv;
    } else {
        float sum = 0.0f;
        for (u32 idx = lane; idx < n4; idx += 32u) {
            f32x4 v = xp[idx];
            sum += v[0]*v[0] + v[1]*v[1] + v[2]*v[2] + v[3]*v[3];
        }
        float inv = 1.0f / sqrtf(warp_sum_(sum, lane) / (float) ne0 + eps);
        for (u32 idx = lane; idx < n4; idx += 32u) yp[idx] = xp[idx] * inv;
    }
"""))
    # Fast F32 RMS norm: 256-thread (8 warps) f32x4, single-pass up to ne0 <= 4096
    out.append(emit_kernel("k_rms_norm_f32_v4_256",
                           ["const u8 * a", "u8 * dst",
                            "u32 ne0", "u32 ne1", "u32 ne2", "u32 ne3",
                            "u64 a_nb1", "u64 a_nb2", "u64 a_nb3",
                            "u64 d_nb1", "u64 d_nb2", "u64 d_nb3",
                            "float eps"], """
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
    const f32x4 * xp = (const f32x4 *) (a + (u64) i1 * a_nb1 + (u64) i2 * a_nb2 + (u64) i3 * a_nb3);
    f32x4 * yp = (f32x4 *) (dst + (u64) i1 * d_nb1 + (u64) i2 * d_nb2 + (u64) i3 * d_nb3);
    const u32 n4 = ne0 >> 2;
    if (n4 <= 1024u) {
        f32x4 buf[4];
        float sum = 0.0f;
        u32 cnt = 0u;
        for (u32 idx = tid; idx < n4; idx += 256u) {
            f32x4 v = xp[idx];
            buf[cnt++] = v;
            sum += v[0] * v[0] + v[1] * v[1] + v[2] * v[2] + v[3] * v[3];
        }
        float ws = warp_sum_(sum, lane);
        if (lane == 0u) lds_small[wid] = ws;
        BARRIER();
        float tot = lds_small[0] + lds_small[1] + lds_small[2] + lds_small[3]
                  + lds_small[4] + lds_small[5] + lds_small[6] + lds_small[7];
        float inv = 1.0f / sqrtf(tot / (float) ne0 + eps);
        u32 j = 0u;
        for (u32 idx = tid; idx < n4; idx += 256u) {
            yp[idx] = buf[j++] * inv;
        }
    } else {
        float sum = 0.0f;
        for (u32 idx = tid; idx < n4; idx += 256u) {
            f32x4 v = xp[idx];
            sum += v[0] * v[0] + v[1] * v[1] + v[2] * v[2] + v[3] * v[3];
        }
        float ws = warp_sum_(sum, lane);
        if (lane == 0u) lds_small[wid] = ws;
        BARRIER();
        float tot = lds_small[0] + lds_small[1] + lds_small[2] + lds_small[3]
                  + lds_small[4] + lds_small[5] + lds_small[6] + lds_small[7];
        float inv = 1.0f / sqrtf(tot / (float) ne0 + eps);
        for (u32 idx = tid; idx < n4; idx += 256u) {
            yp[idx] = xp[idx] * inv;
        }
    }
"""))
    # Fast BF16 RMS norm 256-thread (8 warps)
    out.append(emit_kernel("k_rms_norm_bf16_256",
                           ["const u8 * a", "u8 * dst",
                            "u32 ne0", "u32 ne1", "u32 ne2", "u32 ne3",
                            "u64 a_nb1", "u64 a_nb2", "u64 a_nb3",
                            "u64 d_nb1", "u64 d_nb2", "u64 d_nb3",
                            "float eps"], """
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
    const u16 * xp = (const u16 *) (a + (u64) i1 * a_nb1 + (u64) i2 * a_nb2 + (u64) i3 * a_nb3);
    u16 * yp = (u16 *) (dst + (u64) i1 * d_nb1 + (u64) i2 * d_nb2 + (u64) i3 * d_nb3);
    float sum = 0.0f;
    for (u32 idx = tid; idx < ne0; idx += 256u) {
        float x = bf16_to_f32(xp[idx]);
        sum += x * x;
    }
    float ws = warp_sum_(sum, lane);
    if (lane == 0u) lds_small[wid] = ws;
    BARRIER();
    float tot = lds_small[0] + lds_small[1] + lds_small[2] + lds_small[3]
              + lds_small[4] + lds_small[5] + lds_small[6] + lds_small[7];
    float inv = 1.0f / sqrtf(tot / (float) ne0 + eps);
    for (u32 idx = tid; idx < ne0; idx += 256u) {
        yp[idx] = f32_to_bf16(bf16_to_f32(xp[idx]) * inv);
    }
"""))
    # LayerNorm F32 (warp_sum_ zero barriers) + 256-thread variant
    out.append(emit_kernel("k_norm_f32",
                           ["const u8 * a", "u8 * dst",
                            "u32 ne0", "u32 ne1", "u32 ne2", "u32 ne3",
                            "u64 a_nb0", "u64 a_nb1", "u64 a_nb2", "u64 a_nb3",
                            "u64 d_nb0", "u64 d_nb1", "u64 d_nb2", "u64 d_nb3",
                            "float eps"], """
    u32 lane = LID_X();
    u32 row = WG_X();
    u32 rows = ne1 * ne2 * ne3;
    if (row >= rows) return;
    u32 t = row;
    u32 i1 = t % ne1; t /= ne1;
    u32 i2 = t % ne2;
    u32 i3 = t / ne2;
    const u8 * xp = a + (u64) i1 * a_nb1 + (u64) i2 * a_nb2 + (u64) i3 * a_nb3;
    u8 * yp = dst + (u64) i1 * d_nb1 + (u64) i2 * d_nb2 + (u64) i3 * d_nb3;
    float sum = 0.0f;
    for (u32 idx = lane; idx < ne0; idx += 32u) sum += *(const float *) (xp + (u64) idx * a_nb0);
    float mean = warp_sum_(sum, lane) / (float) ne0;
    float var = 0.0f;
    for (u32 idx = lane; idx < ne0; idx += 32u) {
        float x = *(const float *) (xp + (u64) idx * a_nb0) - mean;
        var += x * x;
    }
    float inv = 1.0f / sqrtf(warp_sum_(var, lane) / (float) ne0 + eps);
    for (u32 idx = lane; idx < ne0; idx += 32u) {
        float x = *(const float *) (xp + (u64) idx * a_nb0) - mean;
        *(float *) (yp + (u64) idx * d_nb0) = x * inv;
    }
"""))
    out.append(emit_kernel("k_norm_f32_256",
                           ["const u8 * a", "u8 * dst",
                            "u32 ne0", "u32 ne1", "u32 ne2", "u32 ne3",
                            "u64 a_nb1", "u64 a_nb2", "u64 a_nb3",
                            "u64 d_nb1", "u64 d_nb2", "u64 d_nb3",
                            "float eps"], """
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
    const float * xp = (const float *) (a + (u64) i1 * a_nb1 + (u64) i2 * a_nb2 + (u64) i3 * a_nb3);
    float * yp = (float *) (dst + (u64) i1 * d_nb1 + (u64) i2 * d_nb2 + (u64) i3 * d_nb3);
    float sum = 0.0f;
    for (u32 idx = tid; idx < ne0; idx += 256u) sum += xp[idx];
    float ws = warp_sum_(sum, lane);
    if (lane == 0u) lds_small[wid] = ws;
    BARRIER();
    float mean = (lds_small[0] + lds_small[1] + lds_small[2] + lds_small[3]
                + lds_small[4] + lds_small[5] + lds_small[6] + lds_small[7]) / (float) ne0;
    float var = 0.0f;
    for (u32 idx = tid; idx < ne0; idx += 256u) {
        float x = xp[idx] - mean;
        var += x * x;
    }
    float wv = warp_sum_(var, lane);
    BARRIER();
    if (lane == 0u) lds_small[wid] = wv;
    BARRIER();
    float tot_v = lds_small[0] + lds_small[1] + lds_small[2] + lds_small[3]
                + lds_small[4] + lds_small[5] + lds_small[6] + lds_small[7];
    float inv = 1.0f / sqrtf(tot_v / (float) ne0 + eps);
    for (u32 idx = tid; idx < ne0; idx += 256u) {
        yp[idx] = (xp[idx] - mean) * inv;
    }
"""))
    return out



def emit_fused_decode_kernels():
    out = []
    # Fused RMS_NORM(x, eps) * w (supports row-broadcast w or full-shape w via w_nb1/w_nb2/w_nb3)
    out.append(emit_kernel("k_rms_norm_mul_f32_v4_32",
        ["const u8 * src", "const u8 * w", "u8 * dst",
         "u32 ne0", "u32 ne1", "u32 ne2", "u32 ne3",
         "u64 nb1", "u64 nb2", "u64 nb3",
         "u64 w_nb1", "u64 w_nb2", "u64 w_nb3",
         "u64 d_nb1", "u64 d_nb2", "u64 d_nb3", "float eps"], r"""
    const u32 lane = LID_X() & 31u;
    const u32 row = WG_X() * 8u + (LID_X() >> 5);
    const u64 rows = (u64) ne1 * ne2 * ne3;
    if ((u64) row >= rows) return;
    u32 i1 = row % ne1;
    u32 tmp = row / ne1;
    u32 i2 = tmp % ne2;
    u32 i3 = tmp / ne2;
    const f32x4 * sp = (const f32x4 *) (src + (u64) i1 * nb1 + (u64) i2 * nb2 + (u64) i3 * nb3);
    const f32x4 * wp = (const f32x4 *) (w   + (u64) i1 * w_nb1 + (u64) i2 * w_nb2 + (u64) i3 * w_nb3);
    f32x4 * dp = (f32x4 *) (dst + (u64) i1 * d_nb1 + (u64) i2 * d_nb2 + (u64) i3 * d_nb3);
    const u32 n4 = ne0 >> 2;
    if (n4 <= 32u) {
        f32x4 v = (lane < n4) ? sp[lane] : (f32x4){0,0,0,0};
        f32x4 wv = (lane < n4) ? wp[lane] : (f32x4){0,0,0,0};
        float sum = v[0]*v[0] + v[1]*v[1] + v[2]*v[2] + v[3]*v[3];
        float total = warp_sum_(sum, lane);
        float scale = 1.0f / sqrtf(total / (float) ne0 + eps);
        if (lane < n4) dp[lane] = (f32x4){v[0]*scale*wv[0], v[1]*scale*wv[1], v[2]*scale*wv[2], v[3]*scale*wv[3]};
        return;
    }
    if (n4 <= 64u) {
        f32x4 v0 = sp[lane], w0 = wp[lane];
        f32x4 v1 = (lane + 32u < n4) ? sp[lane + 32u] : (f32x4){0,0,0,0};
        f32x4 w1 = (lane + 32u < n4) ? wp[lane + 32u] : (f32x4){0,0,0,0};
        float sum = v0[0]*v0[0]+v0[1]*v0[1]+v0[2]*v0[2]+v0[3]*v0[3]
                  + v1[0]*v1[0]+v1[1]*v1[1]+v1[2]*v1[2]+v1[3]*v1[3];
        float total = warp_sum_(sum, lane);
        float scale = 1.0f / sqrtf(total / (float) ne0 + eps);
        dp[lane] = (f32x4){v0[0]*scale*w0[0], v0[1]*scale*w0[1], v0[2]*scale*w0[2], v0[3]*scale*w0[3]};
        if (lane + 32u < n4) dp[lane + 32u] = (f32x4){v1[0]*scale*w1[0], v1[1]*scale*w1[1], v1[2]*scale*w1[2], v1[3]*scale*w1[3]};
        return;
    }
    if (n4 <= 256u) {
        f32x4 vc[8];
        float sum = 0.0f;
        #pragma unroll
        for (u32 c = 0u; c < 8u; ++c) {
            u32 idx = lane + c * 32u;
            f32x4 v = (idx < n4) ? sp[idx] : (f32x4){0,0,0,0};
            vc[c] = v;
            sum += v[0]*v[0] + v[1]*v[1] + v[2]*v[2] + v[3]*v[3];
        }
        float total = warp_sum_(sum, lane);
        float scale = 1.0f / sqrtf(total / (float) ne0 + eps);
        #pragma unroll
        for (u32 c = 0u; c < 8u; ++c) {
            u32 idx = lane + c * 32u;
            if (idx < n4) {
                f32x4 wv = wp[idx], v = vc[c];
                dp[idx] = (f32x4){v[0]*scale*wv[0], v[1]*scale*wv[1], v[2]*scale*wv[2], v[3]*scale*wv[3]};
            }
        }
        return;
    }
    float sum = 0.0f;
    for (u32 i = lane; i < n4; i += 32u) {
        f32x4 v = sp[i];
        sum += v[0]*v[0] + v[1]*v[1] + v[2]*v[2] + v[3]*v[3];
    }
    float total = warp_sum_(sum, lane);
    float scale = 1.0f / sqrtf(total / (float) ne0 + eps);
    for (u32 i = lane; i < n4; i += 32u) {
        f32x4 v = sp[i];
        f32x4 wv = wp[i];
        dp[i] = (f32x4){v[0]*scale*wv[0], v[1]*scale*wv[1], v[2]*scale*wv[2], v[3]*scale*wv[3]};
    }
"""))
    out.append(emit_kernel("k_rms_norm_mul_f32_v4_256",
        ["const u8 * src", "const u8 * w", "u8 * dst",
         "u32 ne0", "u32 ne1", "u32 ne2", "u32 ne3",
         "u64 nb1", "u64 nb2", "u64 nb3",
         "u64 w_nb1", "u64 w_nb2", "u64 w_nb3",
         "u64 d_nb1", "u64 d_nb2", "u64 d_nb3", "float eps"], r"""
    __attribute__((address_space(3), aligned(16))) static float lds_w[8];
    const u32 tid = LID_X();
    const u32 wid = tid >> 5;
    const u32 lane = tid & 31u;
    const u32 row = WG_X();
    const u64 rows = (u64) ne1 * ne2 * ne3;
    if ((u64) row >= rows) return;
    u32 i1 = (ne1 == 1u) ? 0u : (row % ne1);
    u32 tmp = (ne1 == 1u) ? row : (row / ne1);
    u32 i2 = (ne2 == 1u) ? 0u : (tmp % ne2);
    u32 i3 = (ne2 == 1u) ? tmp : (tmp / ne2);
    const f32x4 * sp = (const f32x4 *) (src + (u64) i1 * nb1 + (u64) i2 * nb2 + (u64) i3 * nb3);
    const f32x4 * wp = (const f32x4 *) (w   + (u64) i1 * w_nb1 + (u64) i2 * w_nb2 + (u64) i3 * w_nb3);
    f32x4 * dp = (f32x4 *) (dst + (u64) i1 * d_nb1 + (u64) i2 * d_nb2 + (u64) i3 * d_nb3);
    const u32 n4 = ne0 >> 2;
    if (n4 <= 256u) {
        // Single-pass: issue BOTH x and cold host-written w loads up front before reduction!
        f32x4 v = (tid < n4) ? sp[tid] : (f32x4){0,0,0,0};
        f32x4 wv = (tid < n4) ? wp[tid] : (f32x4){0,0,0,0};
        float sum = v[0]*v[0] + v[1]*v[1] + v[2]*v[2] + v[3]*v[3];
        float ws = warp_sum_(sum, lane);
        if (lane == 0u) lds_w[wid] = ws;
        BARRIER();
        float total = lds_w[0]+lds_w[1]+lds_w[2]+lds_w[3]+lds_w[4]+lds_w[5]+lds_w[6]+lds_w[7];
        float scale = 1.0f / sqrtf(total / (float) ne0 + eps);
        if (tid < n4) {
            dp[tid] = (f32x4){v[0]*scale*wv[0], v[1]*scale*wv[1], v[2]*scale*wv[2], v[3]*scale*wv[3]};
        }
        return;
    }
    if (n4 <= 512u) {
        f32x4 v0 = sp[tid], w0 = wp[tid];
        f32x4 v1 = (tid + 256u < n4) ? sp[tid + 256u] : (f32x4){0,0,0,0};
        f32x4 w1 = (tid + 256u < n4) ? wp[tid + 256u] : (f32x4){0,0,0,0};
        float sum = v0[0]*v0[0]+v0[1]*v0[1]+v0[2]*v0[2]+v0[3]*v0[3]
                  + v1[0]*v1[0]+v1[1]*v1[1]+v1[2]*v1[2]+v1[3]*v1[3];
        float ws = warp_sum_(sum, lane);
        if (lane == 0u) lds_w[wid] = ws;
        BARRIER();
        float total = lds_w[0]+lds_w[1]+lds_w[2]+lds_w[3]+lds_w[4]+lds_w[5]+lds_w[6]+lds_w[7];
        float scale = 1.0f / sqrtf(total / (float) ne0 + eps);
        dp[tid] = (f32x4){v0[0]*scale*w0[0], v0[1]*scale*w0[1], v0[2]*scale*w0[2], v0[3]*scale*w0[3]};
        if (tid + 256u < n4) dp[tid + 256u] = (f32x4){v1[0]*scale*w1[0], v1[1]*scale*w1[1], v1[2]*scale*w1[2], v1[3]*scale*w1[3]};
        return;
    }
    if (n4 <= 1024u) {
        f32x4 v0 = sp[tid],          w0 = wp[tid];
        f32x4 v1 = sp[tid + 256u],   w1 = wp[tid + 256u];
        f32x4 v2 = (tid + 512u < n4) ? sp[tid + 512u] : (f32x4){0,0,0,0};
        f32x4 w2 = (tid + 512u < n4) ? wp[tid + 512u] : (f32x4){0,0,0,0};
        f32x4 v3 = (tid + 768u < n4) ? sp[tid + 768u] : (f32x4){0,0,0,0};
        f32x4 w3 = (tid + 768u < n4) ? wp[tid + 768u] : (f32x4){0,0,0,0};
        float sum = v0[0]*v0[0]+v0[1]*v0[1]+v0[2]*v0[2]+v0[3]*v0[3]
                  + v1[0]*v1[0]+v1[1]*v1[1]+v1[2]*v1[2]+v1[3]*v1[3]
                  + v2[0]*v2[0]+v2[1]*v2[1]+v2[2]*v2[2]+v2[3]*v2[3]
                  + v3[0]*v3[0]+v3[1]*v3[1]+v3[2]*v3[2]+v3[3]*v3[3];
        float ws = warp_sum_(sum, lane);
        if (lane == 0u) lds_w[wid] = ws;
        BARRIER();
        float total = lds_w[0]+lds_w[1]+lds_w[2]+lds_w[3]+lds_w[4]+lds_w[5]+lds_w[6]+lds_w[7];
        float scale = 1.0f / sqrtf(total / (float) ne0 + eps);
        dp[tid]        = (f32x4){v0[0]*scale*w0[0], v0[1]*scale*w0[1], v0[2]*scale*w0[2], v0[3]*scale*w0[3]};
        dp[tid + 256u] = (f32x4){v1[0]*scale*w1[0], v1[1]*scale*w1[1], v1[2]*scale*w1[2], v1[3]*scale*w1[3]};
        if (tid + 512u < n4) dp[tid + 512u] = (f32x4){v2[0]*scale*w2[0], v2[1]*scale*w2[1], v2[2]*scale*w2[2], v2[3]*scale*w2[3]};
        if (tid + 768u < n4) dp[tid + 768u] = (f32x4){v3[0]*scale*w3[0], v3[1]*scale*w3[1], v3[2]*scale*w3[2], v3[3]*scale*w3[3]};
        return;
    }
    float sum = 0.0f;
    for (u32 i = tid; i < n4; i += 256u) {
        f32x4 v = sp[i];
        sum += v[0]*v[0] + v[1]*v[1] + v[2]*v[2] + v[3]*v[3];
    }
    float ws = warp_sum_(sum, lane);
    if (lane == 0u) lds_w[wid] = ws;
    BARRIER();
    float total = lds_w[0]+lds_w[1]+lds_w[2]+lds_w[3]+lds_w[4]+lds_w[5]+lds_w[6]+lds_w[7];
    float scale = 1.0f / sqrtf(total / (float) ne0 + eps);
    for (u32 i = tid; i < n4; i += 256u) {
        f32x4 v = sp[i];
        f32x4 wv = wp[i];
        dp[i] = (f32x4){v[0]*scale*wv[0], v[1]*scale*wv[1], v[2]*scale*wv[2], v[3]*scale*wv[3]};
    }
"""))
    out.append(emit_kernel("k_silu_mul_f32_v4",
        ["const float * x", "const float * y", "float * dst", "u32 n"], r"""
    const u32 idx = WG_X() * 256u + LID_X();
    if (idx >= (n >> 2)) return;
    f32x4 vx = ((const f32x4 *) x)[idx];
    f32x4 vy = ((const f32x4 *) y)[idx];
    ((f32x4 *) dst)[idx] = (f32x4){
        silu_f32_(vx[0]) * vy[0], silu_f32_(vx[1]) * vy[1],
        silu_f32_(vx[2]) * vy[2], silu_f32_(vx[3]) * vy[3]};
"""))
    out.append(emit_kernel("k_sigmoid_mul_f32_v4",
        ["const u8 * x", "const u8 * y", "u8 * dst", "u32 n"], """
    const u32 i = WG_X() * 256u + LID_X();
    if (i * 4u >= n) return;
    f32x4 xv = ((const f32x4 *)x)[i];
    f32x4 yv = ((const f32x4 *)y)[i];
    f32x4 r = {
        (1.0f / (1.0f + fast_expf_(-xv[0]))) * yv[0],
        (1.0f / (1.0f + fast_expf_(-xv[1]))) * yv[1],
        (1.0f / (1.0f + fast_expf_(-xv[2]))) * yv[2],
        (1.0f / (1.0f + fast_expf_(-xv[3]))) * yv[3]};
    ((f32x4 *)dst)[i] = r;
"""))
    out.append(emit_kernel("k_scale_unary_f32_v4",
        ["const u8 * x", "u8 * dst", "u32 n", "float sc", "float bias", "u32 mode"], """
    const u32 i = WG_X() * 256u + LID_X();
    if (i * 4u >= n) return;
    f32x4 v = ((const f32x4 *)x)[i] * sc + bias;
    f32x4 r;
    if (mode == 0u) {
        r = (f32x4){1.0f/(1.0f+fast_expf_(-v[0])), 1.0f/(1.0f+fast_expf_(-v[1])),
                    1.0f/(1.0f+fast_expf_(-v[2])), 1.0f/(1.0f+fast_expf_(-v[3]))};
    } else if (mode == 1u) {
        r = (f32x4){v[0]/(1.0f+fast_expf_(-v[0])), v[1]/(1.0f+fast_expf_(-v[1])),
                    v[2]/(1.0f+fast_expf_(-v[2])), v[3]/(1.0f+fast_expf_(-v[3]))};
    } else if (mode == 2u) {
        r = (f32x4){tanhf_(v[0]), tanhf_(v[1]), tanhf_(v[2]), tanhf_(v[3])};
    } else {
        r = (f32x4){fast_expf_(v[0]), fast_expf_(v[1]), fast_expf_(v[2]), fast_expf_(v[3])};
    }
    ((f32x4 *)dst)[i] = r;
"""))
    out.append(emit_kernel("k_unary_scale_f32_v4",
        ["const u8 * x", "u8 * dst", "u32 n", "float sc", "float bias", "u32 mode"], """
    const u32 i = WG_X() * 256u + LID_X();
    if (i * 4u >= n) return;
    f32x4 v = ((const f32x4 *)x)[i];
    f32x4 r;
    if (mode == 0u) {
        r = (f32x4){1.0f/(1.0f+fast_expf_(-v[0])), 1.0f/(1.0f+fast_expf_(-v[1])),
                    1.0f/(1.0f+fast_expf_(-v[2])), 1.0f/(1.0f+fast_expf_(-v[3]))};
    } else if (mode == 1u) {
        r = (f32x4){v[0]/(1.0f+fast_expf_(-v[0])), v[1]/(1.0f+fast_expf_(-v[1])),
                    v[2]/(1.0f+fast_expf_(-v[2])), v[3]/(1.0f+fast_expf_(-v[3]))};
    } else if (mode == 2u) {
        r = (f32x4){tanhf_(v[0]), tanhf_(v[1]), tanhf_(v[2]), tanhf_(v[3])};
    } else {
        r = (f32x4){fast_expf_(v[0]), fast_expf_(v[1]), fast_expf_(v[2]), fast_expf_(v[3])};
    }
    ((f32x4 *)dst)[i] = r * sc + bias;
"""))
    # Fused RMS_NORM + SCALE (saves 60 launches/barriers in Qwen4 & 36 in Qwen3.5!)
    out.append(emit_kernel("k_rms_norm_scale_f32_v4_32",
        ["const u8 * src", "u8 * dst",
         "u32 ne0", "u32 ne1", "u32 ne2", "u32 ne3",
         "u64 nb1", "u64 nb2", "u64 nb3",
         "u64 d_nb1", "u64 d_nb2", "u64 d_nb3", "float eps", "float sc", "float bias"], r"""
    const u32 lane = LID_X() & 31u;
    const u32 row = WG_X() * 8u + (LID_X() >> 5);
    const u64 rows = (u64) ne1 * ne2 * ne3;
    if ((u64) row >= rows) return;
    u32 i1 = row % ne1; u32 tmp = row / ne1;
    u32 i2 = tmp % ne2; u32 i3 = tmp / ne2;
    const f32x4 * sp = (const f32x4 *)(src + (u64)i1 * nb1 + (u64)i2 * nb2 + (u64)i3 * nb3);
    f32x4 * dp = (f32x4 *)(dst + (u64)i1 * d_nb1 + (u64)i2 * d_nb2 + (u64)i3 * d_nb3);
    const u32 n4 = ne0 >> 2;
    if (n4 <= 32u) {
        f32x4 v = (lane < n4) ? sp[lane] : (f32x4){0,0,0,0};
        float total = warp_sum_(v[0]*v[0] + v[1]*v[1] + v[2]*v[2] + v[3]*v[3], lane);
        float s = sc / sqrtf(total / (float)ne0 + eps);
        if (lane < n4) dp[lane] = v * s + bias;
        return;
    }
    if (n4 <= 64u) {
        f32x4 v0 = sp[lane];
        f32x4 v1 = (lane + 32u < n4) ? sp[lane + 32u] : (f32x4){0,0,0,0};
        float sum = v0[0]*v0[0]+v0[1]*v0[1]+v0[2]*v0[2]+v0[3]*v0[3]
                  + v1[0]*v1[0]+v1[1]*v1[1]+v1[2]*v1[2]+v1[3]*v1[3];
        float s = sc / sqrtf(warp_sum_(sum, lane) / (float)ne0 + eps);
        dp[lane] = v0 * s + bias;
        if (lane + 32u < n4) dp[lane + 32u] = v1 * s + bias;
        return;
    }
    float sum = 0.0f;
    for (u32 i = lane; i < n4; i += 32u) {
        f32x4 v = sp[i];
        sum += v[0]*v[0] + v[1]*v[1] + v[2]*v[2] + v[3]*v[3];
    }
    float s = sc / sqrtf(warp_sum_(sum, lane) / (float)ne0 + eps);
    for (u32 i = lane; i < n4; i += 32u) dp[i] = sp[i] * s + bias;
"""))
    # Fused ADD + SOFTPLUS + MUL (3 ops -> 1 kernel for Qwen4/Qwen3.5 GDN decay gate!)
    # Fused MoE Router: SOFT_MAX(n<=256) + TOP-K(k<=16) + SUM + CLAMP + DIV (7 ops -> 1 WG, -280 barriers/tok on Qwen4!)
    out.append(emit_kernel("k_moe_router_topk_f32",
        ["const float * logits", "i32 * idx_dst", "float * probs_dst",
         "u32 n_exp", "u32 k_top", "u32 n_rows", "float sm_scale", "float clamp_min", "float clamp_max",
         "u64 l_nb1", "u64 i_nb1", "u64 p_nb1"], r"""
    const u32 lane = LID_X();
    const u32 row = WG_X();
    if (row >= n_rows) return;
    const float * lr = (const float *)((const u8 *)logits + (u64)row * l_nb1);
    i32 * ir = (i32 *)((u8 *)idx_dst + (u64)row * i_nb1);
    float * pr = (float *)((u8 *)probs_dst + (u64)row * p_nb1);
    float vals[8];
    float lmax = neg_inf_f();
    #pragma unroll
    for (u32 j = 0u; j < 8u; ++j) {
        u32 idx = lane + j * 32u;
        float v = (idx < n_exp) ? (lr[idx] * sm_scale) : neg_inf_f();
        vals[j] = v;
        if (v > lmax) lmax = v;
    }
    float gmax = warp_max_(lmax, lane);
    float lsum = 0.0f;
    #pragma unroll
    for (u32 j = 0u; j < 8u; ++j) {
        u32 idx = lane + j * 32u;
        float ev = (idx < n_exp) ? fast_expf_(vals[j] - gmax) : 0.0f;
        vals[j] = ev;
        lsum += ev;
    }
    float gsum = warp_sum_(lsum, lane);
    float inv_g = (gsum > 0.0f) ? (1.0f / gsum) : 0.0f;
    #pragma unroll
    for (u32 j = 0u; j < 8u; ++j) {
        u32 idx = lane + j * 32u;
        vals[j] = (idx < n_exp && gsum > 0.0f) ? (vals[j] * inv_g) : neg_inf_f();
    }
    float topv[16];
    for (u32 t = 0u; t < k_top; ++t) {
        float bv = vals[0];
        u32 bi = lane;
        #pragma unroll
        for (u32 j = 1u; j < 8u; ++j) {
            if (vals[j] > bv) { bv = vals[j]; bi = lane + j * 32u; }
        }
        #pragma unroll
        for (u32 mask = 16u; mask >= 1u; mask >>= 1) {
            union { float f; u32 u; } a, b;
            a.f = bv;
            b.u = (u32) __builtin_amdgcn_ds_bpermute((int)((lane ^ mask) * 4u), (int)a.u);
            u32 oi = (u32) __builtin_amdgcn_ds_bpermute((int)((lane ^ mask) * 4u), (int)bi);
            if (b.f > bv || (b.f == bv && oi < bi)) { bv = b.f; bi = oi; }
        }
        if (lane == 0u) {
            ir[t] = (i32) bi;
            topv[t] = bv;
        }
        if ((bi & 31u) == lane) {
            u32 jj = bi >> 5;
            #pragma unroll
            for (u32 j = 0u; j < 8u; ++j) if (j == jj) vals[j] = neg_inf_f();
        }
    }
    if (lane == 0u) {
        float psum = 0.0f;
        for (u32 t = 0u; t < k_top; ++t) psum += topv[t];
        float denom = psum;
        if (denom < clamp_min) denom = clamp_min;
        if (denom > clamp_max) denom = clamp_max;
        float inv = 1.0f / denom;
        for (u32 t = 0u; t < k_top; ++t) pr[t] = topv[t] * inv;
    }
"""))
    # Strided UNARY(SIGMOID/SILU, x) * contiguous y -> contiguous dst (Attention output gating!)
    for uname, uexpr in [("sigmoid", "1.0f / (1.0f + fast_expf_(-v))"), ("silu", "silu_f32_(v)")]:
        out.append(emit_kernel(f"k_{uname}_strided_mul_f32_v4",
            ["const u8 * x", "const u8 * y", "u8 * dst",
             "u32 ne0", "u32 ne1", "u32 ne2", "u32 ne3",
             "u64 x_nb1", "u64 x_nb2", "u64 x_nb3"], f"""
    const u32 idx = WG_X() * 256u + LID_X();
    const u32 n4_row = ne0 >> 2;
    const u32 total4 = n4_row * ne1 * ne2 * ne3;
    if (idx >= total4) return;
    u32 i0 = idx % n4_row;
    u32 t  = idx / n4_row;
    u32 i1 = t % ne1; t /= ne1;
    u32 i2 = t % ne2;
    u32 i3 = t / ne2;
    const f32x4 * xp = (const f32x4 *)(x + (u64)i1 * x_nb1 + (u64)i2 * x_nb2 + (u64)i3 * x_nb3);
    f32x4 xv = xp[i0];
    f32x4 yv = ((const f32x4 *)y)[idx];
    float g0, g1, g2, g3;
    {{ float v = xv[0]; g0 = ({uexpr}); }}
    {{ float v = xv[1]; g1 = ({uexpr}); }}
    {{ float v = xv[2]; g2 = ({uexpr}); }}
    {{ float v = xv[3]; g3 = ({uexpr}); }}
    ((f32x4 *)dst)[idx] = (f32x4){{g0 * yv[0], g1 * yv[1], g2 * yv[2], g3 * yv[3]}};
"""))

    # 4-op GDN Output Norm+Gate: RMS_NORM(x, eps) * w * UNARY(SIGMOID/SILU, z) -> dst (8 warps/WG, 1 warp/row)
    out.append(emit_kernel("k_rms_norm_mul_gate_f32_v4_32",
        ["const u8 * src", "const u8 * w", "const u8 * z", "u8 * dst",
         "u32 ne0", "u32 ne1", "u32 ne2", "u32 ne3",
         "u64 nb1", "u64 nb2", "u64 nb3",
         "u64 w_nb1", "u64 w_nb2", "u64 w_nb3",
         "u64 z_nb1", "u64 z_nb2", "u64 z_nb3",
         "u64 d_nb1", "u64 d_nb2", "u64 d_nb3",
         "float eps", "u32 umode"], r"""
    const u32 lane = LID_X() & 31u;
    const u32 row = WG_X() * 8u + (LID_X() >> 5);
    const u64 rows = (u64) ne1 * ne2 * ne3;
    if ((u64) row >= rows) return;
    u32 i1 = row % ne1;
    u32 tmp = row / ne1;
    u32 i2 = tmp % ne2;
    u32 i3 = tmp / ne2;
    const f32x4 * sp = (const f32x4 *) (src + (u64) i1 * nb1 + (u64) i2 * nb2 + (u64) i3 * nb3);
    const f32x4 * wp = (const f32x4 *) (w   + (u64) i1 * w_nb1 + (u64) i2 * w_nb2 + (u64) i3 * w_nb3);
    const f32x4 * zp = (const f32x4 *) (z   + (u64) i1 * z_nb1 + (u64) i2 * z_nb2 + (u64) i3 * z_nb3);
    f32x4 * dp = (f32x4 *) (dst + (u64) i1 * d_nb1 + (u64) i2 * d_nb2 + (u64) i3 * d_nb3);
    const u32 n4 = ne0 >> 2;
    #define APPLY_GATE_(Z_, U_) ((U_) == 0u ? (1.0f / (1.0f + fast_expf_(-(Z_)))) : silu_f32_(Z_))
    if (n4 <= 32u) {
        f32x4 v  = (lane < n4) ? sp[lane] : (f32x4){0,0,0,0};
        f32x4 wv = (lane < n4) ? wp[lane] : (f32x4){0,0,0,0};
        f32x4 zv = (lane < n4) ? zp[lane] : (f32x4){0,0,0,0};
        float sum = v[0]*v[0] + v[1]*v[1] + v[2]*v[2] + v[3]*v[3];
        float total = warp_sum_(sum, lane);
        float scale = 1.0f / sqrtf(total / (float) ne0 + eps);
        if (lane < n4) {
            dp[lane] = (f32x4){
                v[0]*scale*wv[0]*APPLY_GATE_(zv[0], umode),
                v[1]*scale*wv[1]*APPLY_GATE_(zv[1], umode),
                v[2]*scale*wv[2]*APPLY_GATE_(zv[2], umode),
                v[3]*scale*wv[3]*APPLY_GATE_(zv[3], umode)};
        }
        return;
    }
    if (n4 <= 64u) {
        f32x4 v0 = sp[lane], w0 = wp[lane], z0 = zp[lane];
        f32x4 v1 = (lane + 32u < n4) ? sp[lane + 32u] : (f32x4){0,0,0,0};
        f32x4 w1 = (lane + 32u < n4) ? wp[lane + 32u] : (f32x4){0,0,0,0};
        f32x4 z1 = (lane + 32u < n4) ? zp[lane + 32u] : (f32x4){0,0,0,0};
        float sum = v0[0]*v0[0]+v0[1]*v0[1]+v0[2]*v0[2]+v0[3]*v0[3]
                  + v1[0]*v1[0]+v1[1]*v1[1]+v1[2]*v1[2]+v1[3]*v1[3];
        float total = warp_sum_(sum, lane);
        float scale = 1.0f / sqrtf(total / (float) ne0 + eps);
        dp[lane] = (f32x4){
            v0[0]*scale*w0[0]*APPLY_GATE_(z0[0], umode),
            v0[1]*scale*w0[1]*APPLY_GATE_(z0[1], umode),
            v0[2]*scale*w0[2]*APPLY_GATE_(z0[2], umode),
            v0[3]*scale*w0[3]*APPLY_GATE_(z0[3], umode)};
        if (lane + 32u < n4) {
            dp[lane + 32u] = (f32x4){
                v1[0]*scale*w1[0]*APPLY_GATE_(z1[0], umode),
                v1[1]*scale*w1[1]*APPLY_GATE_(z1[1], umode),
                v1[2]*scale*w1[2]*APPLY_GATE_(z1[2], umode),
                v1[3]*scale*w1[3]*APPLY_GATE_(z1[3], umode)};
        }
        return;
    }
    float sum = 0.0f;
    for (u32 i = lane; i < n4; i += 32u) {
        f32x4 v = sp[i];
        sum += v[0]*v[0] + v[1]*v[1] + v[2]*v[2] + v[3]*v[3];
    }
    float total = warp_sum_(sum, lane);
    float scale = 1.0f / sqrtf(total / (float) ne0 + eps);
    for (u32 i = lane; i < n4; i += 32u) {
        f32x4 v = sp[i], wv = wp[i], zv = zp[i];
        dp[i] = (f32x4){
            v[0]*scale*wv[0]*APPLY_GATE_(zv[0], umode),
            v[1]*scale*wv[1]*APPLY_GATE_(zv[1], umode),
            v[2]*scale*wv[2]*APPLY_GATE_(zv[2], umode),
            v[3]*scale*wv[3]*APPLY_GATE_(zv[3], umode)};
    }
    #undef APPLY_GATE_
"""))

    # 3/4-op Fused RMS_NORM + MUL(w) + ROPE (+ optional F16 SET_ROWS into KV cache!)
    # 1 warp (32 lanes) per row, ne0 <= 512, 2 KB LDS per WG -> handles NORMAL/NEOX/MRoPE/IMRoPE + YaRN + partial RoPE!
    out.append(emit_kernel("k_rms_norm_mul_rope_f32",
        ["const u8 * src", "const u8 * w", "u8 * dst",
         "const i32 * pos", "const float * freq",
         "u8 * kv_dst", "const u8 * kv_idx",
         "u32 ne0", "u32 ne1", "u32 ne2", "u32 ne3",
         "u32 n_dims", "u32 mode", "u32 n_offs",
         "u32 s0", "u32 s1", "u32 s2", "u32 s3",
         "float eps", "float theta_scale", "float freq_scale",
         "float ext_factor", "float mscale", "float corr0", "float corr1", "float sin_sign",
         "u32 kv_idx_i64",
         "u64 s_nb1", "u64 s_nb2", "u64 s_nb3",
         "u64 w_nb1", "u64 w_nb2", "u64 w_nb3",
         "u64 d_nb1", "u64 d_nb2", "u64 d_nb3",
         "u64 kv_nb1", "u64 kv_idx_nb0"], r"""
    __attribute__((address_space(3), aligned(16))) static float lds_r[512];
    const u32 lane = LID_X() & 31u;
    const u32 row = WG_X();
    const u32 rows = ne1 * ne2 * ne3;
    if (row >= rows) return;
    u32 t = row;
    const u32 i1 = t % ne1; t /= ne1;
    const u32 i2 = t % ne2;
    const u32 i3 = t / ne2;
    const f32x4 * sp = (const f32x4 *)(src + (u64)i1 * s_nb1 + (u64)i2 * s_nb2 + (u64)i3 * s_nb3);
    const f32x4 * wp = (const f32x4 *)(w   + (u64)i1 * w_nb1 + (u64)i2 * w_nb2 + (u64)i3 * w_nb3);
    const u32 n4 = ne0 >> 2;
    float sum = 0.0f;
    for (u32 i = lane; i < n4; i += 32u) {
        f32x4 v = sp[i];
        sum += v[0]*v[0] + v[1]*v[1] + v[2]*v[2] + v[3]*v[3];
    }
    float total = warp_sum_(sum, lane);
    float scale = 1.0f / sqrtf(total / (float)ne0 + eps);
    for (u32 i = lane; i < n4; i += 32u) {
        f32x4 v = sp[i];
        f32x4 wv = wp[i];
        ((__attribute__((address_space(3))) f32x4 *)lds_r)[i] = (f32x4){
            v[0]*scale*wv[0], v[1]*scale*wv[1], v[2]*scale*wv[2], v[3]*scale*wv[3]};
    }
    BARRIER();

    u16 * kdp = 0;
    float * fdp = 0;
    if (kv_dst != 0) {
        u64 idx_off = (u64)i2 * kv_idx_nb0;
        i64 target = kv_idx_i64 ? *(const i64 *)(kv_idx + idx_off) : (i64)(*(const i32 *)(kv_idx + idx_off));
        kdp = (u16 *)(kv_dst + (u64)target * kv_nb1) + (u64)i1 * ne0;
    } else {
        fdp = (float *)(dst + (u64)i1 * d_nb1 + (u64)i2 * d_nb2 + (u64)i3 * d_nb3);
    }

    const bool mrope_used = (mode & 8u) != 0u;
    const bool is_imrope = (mode == 40u);
    const u32 npairs = n_dims >> 1;
    const float pos_t = (float)pos[i2];
    const float pos_h = mrope_used ? (float)pos[i2 + ne2] : 0.0f;
    const float pos_w = mrope_used ? (float)pos[i2 + 2u * ne2] : 0.0f;
    const float pos_e = mrope_used ? (float)pos[i2 + 3u * ne2] : 0.0f;
    const float log2_ts = log2f(theta_scale);
    const u32 sect_dims = s0 + s1 + s2 + s3;
    const u32 sec_w = s0 + s1;
    const float inv_corr = (ext_factor != 0.0f) ? (1.0f / fmaxf_(0.001f, corr1 - corr0)) : 0.0f;

    for (u32 p = lane; p < npairs; p += 32u) {
        float pow_p = exp2f((float)p * log2_ts);
        float ff = freq ? freq[p] : 1.0f;
        float base_pos = pos_t;
        if (mrope_used) {
            u32 sector = p % sect_dims;
            if (is_imrope) {
                if ((sector % 3u) == 1u && sector < 3u * s1) base_pos = pos_h;
                else if ((sector % 3u) == 2u && sector < 3u * s2) base_pos = pos_w;
                else if ((sector % 3u) == 0u && sector < 3u * s0) base_pos = pos_t;
                else base_pos = pos_e;
            } else {
                if (sector >= s0 && sector < sec_w) base_pos = pos_h;
                else if (sector >= sec_w && sector < sec_w + s2) base_pos = pos_w;
                else if (sector >= sec_w + s2) base_pos = pos_e;
                else base_pos = pos_t;
            }
        }
        float theta_raw = (base_pos * pow_p) / ff;
        float theta_interp = freq_scale * theta_raw;
        float theta = theta_interp;
        if (ext_factor != 0.0f) {
            float y = ((float)p - corr0) * inv_corr;
            float ramp = 1.0f - fminf_(1.0f, fmaxf_(0.0f, y));
            float mix = ramp * ext_factor;
            theta = theta_interp * (1.0f - mix) + theta_raw * mix;
        }
        float c = cosf(theta) * mscale;
        float sn = sinf(theta) * mscale * sin_sign;
        u32 idx0 = (mode == 0u) ? (n_offs + 2u * p) : (n_offs + p);
        u32 idx1 = (mode == 0u) ? (idx0 + 1u) : (idx0 + npairs);
        float x0 = lds_r[idx0], x1 = lds_r[idx1];
        float y0 = x0 * c - x1 * sn;
        float y1 = x0 * sn + x1 * c;
        if (kdp != 0) {
            kdp[idx0] = f32_to_fp16(y0);
            kdp[idx1] = f32_to_fp16(y1);
        } else {
            fdp[idx0] = y0;
            fdp[idx1] = y1;
        }
    }
    if (n_offs > 0u || n_offs + n_dims < ne0) {
        for (u32 idx = lane; idx < ne0; idx += 32u) {
            if (idx < n_offs || idx >= n_offs + n_dims) {
                float v = lds_r[idx];
                if (kdp != 0) kdp[idx] = f32_to_fp16(v);
                else fdp[idx] = v;
            }
        }
    }
"""))

    out.append(emit_kernel("k_add_softplus_mul_f32",
        ["const float * a", "const float * b", "const float * c", "float * dst", "u32 n", "u32 b_ne0", "u32 c_ne0"], r"""
    const u32 i = WG_X() * 256u + LID_X();
    if (i >= n) return;
    float x = a[i] + b[i % b_ne0];
    float sp = (x > 20.0f) ? x : logf(1.0f + fast_expf_(x));
    dst[i] = sp * c[i % c_ne0];
"""))
    out.append(emit_kernel("k_add_multi_f32_v4",
        ["const u8 * s0", "const u8 * s1", "const u8 * s2", "const u8 * s3",
         "const u8 * s4", "const u8 * s5", "const u8 * s6", "const u8 * s7",
         "u8 * dst", "u32 n", "u32 cnt"], """
    const u32 i = WG_X() * 256u + LID_X();
    if (i * 4u >= n) return;
    f32x4 sum = ((const f32x4 *)s0)[i] + ((const f32x4 *)s1)[i] + ((const f32x4 *)s2)[i];
    if (cnt > 3u) sum += ((const f32x4 *)s3)[i];
    if (cnt > 4u) sum += ((const f32x4 *)s4)[i];
    if (cnt > 5u) sum += ((const f32x4 *)s5)[i];
    if (cnt > 6u) sum += ((const f32x4 *)s6)[i];
    if (cnt > 7u) sum += ((const f32x4 *)s7)[i];
    ((f32x4 *)dst)[i] = sum;
"""))
    return out

def emit_rope_kernels():
    out = []
    rope_body = r"""
    u32 lane = LID_X();
    u32 row = WG_X();
    u32 rows = ne1 * ne2 * ne3;
    if (row >= rows) return;
    u32 t = row;
    u32 i1 = t % ne1; t /= ne1;
    u32 i2 = t % ne2;
    u32 i3 = t / ne2;
    const u8 * sp = src + (u64) i1 * s_nb1 + (u64) i2 * s_nb2 + (u64) i3 * s_nb3;
    u8 * dp = dst + (u64) i1 * d_nb1 + (u64) i2 * d_nb2 + (u64) i3 * d_nb3;

    bool is_vision = (mode == 24u);
    bool mrope_used = (mode & 8u) != 0u;
    bool is_imrope = (mode == 40u);
    u32 npairs = is_vision ? n_dims : (n_dims / 2u);

    if (!is_vision) {
        float pos_t = (float) pos[i2];
        float pos_h = mrope_used ? (float) pos[i2 + ne2] : 0.0f;
        float pos_w = mrope_used ? (float) pos[i2 + 2u * ne2] : 0.0f;
        float pos_e = mrope_used ? (float) pos[i2 + 3u * ne2] : 0.0f;
        float log2_ts = log2f(theta_scale);
        u32 sect_dims = s0 + s1 + s2 + s3;
        u32 sec_w = s0 + s1;
        float inv_corr = (ext_factor != 0.0f) ? (1.0f / fmaxf_(0.001f, corr1 - corr0)) : 0.0f;
        for (u32 p = lane; p < npairs; p += 32u) {
            float pow_p = exp2f((float) p * log2_ts);
            float ff = freq ? freq[p] : 1.0f;
            float base_pos = pos_t;
            if (mrope_used) {
                u32 sector = p % sect_dims;
                if (is_imrope) {
                    if ((sector % 3u) == 1u && sector < 3u * s1) base_pos = pos_h;
                    else if ((sector % 3u) == 2u && sector < 3u * s2) base_pos = pos_w;
                    else if ((sector % 3u) == 0u && sector < 3u * s0) base_pos = pos_t;
                    else base_pos = pos_e;
                } else {
                    if (sector >= s0 && sector < sec_w) base_pos = pos_h;
                    else if (sector >= sec_w && sector < sec_w + s2) base_pos = pos_w;
                    else if (sector >= sec_w + s2) base_pos = pos_e;
                    else base_pos = pos_t;
                }
            }
            float theta_raw = (base_pos * pow_p) / ff;
            float theta_interp = freq_scale * theta_raw;
            float theta = theta_interp;
            if (ext_factor != 0.0f) {
                float y = ((float) p - corr0) * inv_corr;
                float ramp = 1.0f - fminf_(1.0f, fmaxf_(0.0f, y));
                float mix = ramp * ext_factor;
                theta = theta_interp * (1.0f - mix) + theta_raw * mix;
            }
            float c = cosf(theta) * mscale;
            float sn = sinf(theta) * mscale * sin_sign;
            if (mode == 0u) {
                LOAD_PAIR(n_offs + 2u * p, x0, x1);
                STORE_PAIR(n_offs + 2u * p, x0 * c - x1 * sn, x0 * sn + x1 * c);
            } else {
                LOAD_PAIR_STRIDE(n_offs + p, n_dims / 2u, x0, x1);
                STORE_PAIR_STRIDE(n_offs + p, n_dims / 2u, x0 * c - x1 * sn, x0 * sn + x1 * c);
            }
        }
        for (u32 idx = lane; idx < ne0; idx += 32u) {
            if (idx < n_offs || idx >= n_offs + n_dims) {
                LOAD_ONE(idx, v);
                STORE_ONE(idx, v);
            }
        }
        return;
    }

    /* Vision RoPE (mode == 24) */
    if (lane == 0u) {
        float theta_t = (float) pos[i2];
        float theta_h = (float) pos[i2 + ne2];
        float theta_w = (float) pos[i2 + 2u * ne2];
        float theta_e = (float) pos[i2 + 3u * ne2];
        u32 sect_dims = s0 + s1 + s2 + s3;
        u32 sec_w = s0 + s1;
        u32 sec_e = sec_w + s2;
        for (u32 p = 0; p < npairs; ++p) {
            float ff = freq ? freq[p] : 1.0f;
            u32 sector = p % sect_dims;
            if (sector == 0u) theta_t = (float) pos[i2];
            else if (sector == s0) theta_h = (float) pos[i2 + ne2];
            else if (sector == sec_w) theta_w = (float) pos[i2 + 2u * ne2];
            else if (sector == sec_e) theta_e = (float) pos[i2 + 3u * ne2];
            float theta_v;
            if (sector >= s0 && sector < sec_w) theta_v = theta_h;
            else if (sector >= sec_w && sector < sec_w + s2) theta_v = theta_w;
            else if (sector >= sec_w + s2) theta_v = theta_e;
            else theta_v = theta_t;
            float theta_raw = theta_v / ff;
            float theta_interp = freq_scale * theta_raw;
            float theta = theta_interp;
            if (ext_factor != 0.0f) {
                float y = ((float) p - corr0) / fmaxf_(0.001f, corr1 - corr0);
                float ramp = 1.0f - fminf_(1.0f, fmaxf_(0.0f, y));
                float mix = ramp * ext_factor;
                theta = theta_interp * (1.0f - mix) + theta_raw * mix;
            }
            lds_small[2u * p] = cosf(theta) * mscale;
            lds_small[2u * p + 1u] = sinf(theta) * mscale * sin_sign;
            theta_t *= theta_scale;
            theta_h *= theta_scale;
            theta_w *= theta_scale;
            theta_e *= theta_scale;
        }
    }
    BARRIER();
    for (u32 p = lane; p < npairs; p += 32u) {
        float c = lds_small[2u * p];
        float sn = lds_small[2u * p + 1u];
        LOAD_PAIR_STRIDE(p, n_dims, x0, x1);
        STORE_PAIR_STRIDE(p, n_dims, x0 * c - x1 * sn, x0 * sn + x1 * c);
    }
"""
    for tname in ("f32", "f16", "bf16"):
        if tname == "f32":
            macros = r"""
#define LOAD_PAIR(i, x0, x1) float x0 = ((const float *) sp)[i]; float x1 = ((const float *) sp)[(i) + 1u]
#define STORE_PAIR(i, y0, y1) ((float *) dp)[i] = (y0); ((float *) dp)[(i) + 1u] = (y1)
#define LOAD_PAIR_STRIDE(i, st, x0, x1) float x0 = ((const float *) sp)[i]; float x1 = ((const float *) sp)[(i) + (st)]
#define STORE_PAIR_STRIDE(i, st, y0, y1) ((float *) dp)[i] = (y0); ((float *) dp)[(i) + (st)] = (y1)
#define LOAD_ONE(i, v) float v = ((const float *) sp)[i]
#define STORE_ONE(i, v) ((float *) dp)[i] = v
"""
        elif tname == "f16":
            macros = r"""
#define LOAD_PAIR(i, x0, x1) float x0 = fp16_to_f32(((const u16 *) sp)[i]); float x1 = fp16_to_f32(((const u16 *) sp)[(i) + 1u])
#define STORE_PAIR(i, y0, y1) ((u16 *) dp)[i] = f32_to_fp16(y0); ((u16 *) dp)[(i) + 1u] = f32_to_fp16(y1)
#define LOAD_PAIR_STRIDE(i, st, x0, x1) float x0 = fp16_to_f32(((const u16 *) sp)[i]); float x1 = fp16_to_f32(((const u16 *) sp)[(i) + (st)])
#define STORE_PAIR_STRIDE(i, st, y0, y1) ((u16 *) dp)[i] = f32_to_fp16(y0); ((u16 *) dp)[(i) + (st)] = f32_to_fp16(y1)
#define LOAD_ONE(i, v) float v = fp16_to_f32(((const u16 *) sp)[i])
#define STORE_ONE(i, v) ((u16 *) dp)[i] = f32_to_fp16(v)
"""
        else:
            macros = r"""
#define LOAD_PAIR(i, x0, x1) float x0 = bf16_to_f32(((const u16 *) sp)[i]); float x1 = bf16_to_f32(((const u16 *) sp)[(i) + 1u])
#define STORE_PAIR(i, y0, y1) ((u16 *) dp)[i] = f32_to_bf16(y0); ((u16 *) dp)[(i) + 1u] = f32_to_bf16(y1)
#define LOAD_PAIR_STRIDE(i, st, x0, x1) float x0 = bf16_to_f32(((const u16 *) sp)[i]); float x1 = bf16_to_f32(((const u16 *) sp)[(i) + (st)])
#define STORE_PAIR_STRIDE(i, st, y0, y1) ((u16 *) dp)[i] = f32_to_bf16(y0); ((u16 *) dp)[(i) + (st)] = f32_to_bf16(y1)
#define LOAD_ONE(i, v) float v = bf16_to_f32(((const u16 *) sp)[i])
#define STORE_ONE(i, v) ((u16 *) dp)[i] = f32_to_bf16(v)
"""
        body = macros + rope_body + "#undef LOAD_PAIR\n#undef STORE_PAIR\n#undef LOAD_PAIR_STRIDE\n#undef STORE_PAIR_STRIDE\n#undef LOAD_ONE\n#undef STORE_ONE\n"
        out.append(emit_kernel(f"k_rope_{tname}",
                               ["const u8 * src", "u8 * dst",
                                "const i32 * pos", "const float * freq",
                                "u32 ne0", "u32 ne1", "u32 ne2", "u32 ne3",
                                "u32 n_dims", "u32 mode", "u32 n_offs",
                                "u32 s0", "u32 s1", "u32 s2", "u32 s3",
                                "float theta_scale", "float freq_scale",
                                "float ext_factor", "float mscale",
                                "float corr0", "float corr1", "float sin_sign",
                                "u64 s_nb1", "u64 s_nb2", "u64 s_nb3",
                                "u64 d_nb1", "u64 d_nb2", "u64 d_nb3"], body))
    return out


def emit_softmax_kernel():
    params = ["const u8 * a", "const u8 * mask", "const float * sinks", "u8 * dst",
              "u32 ne0", "u32 ne1", "u32 ne2", "u32 ne3",
              "u32 mask_type", "u32 mask_ne2", "u32 mask_ne3", "u32 n_head_log2",
              "float scale", "float max_bias",
              "u64 a_nb1", "u64 a_nb2", "u64 a_nb3",
              "u64 m_nb1", "u64 m_nb2", "u64 m_nb3",
              "u64 d_nb1", "u64 d_nb2", "u64 d_nb3"]
    body32 = r"""
    const u32 lane = LID_X();
    const u32 row = WG_X();
    const u32 rows = ne1 * ne2 * ne3;
    if (row >= rows) return;
    u32 t = row;
    u32 i1 = t % ne1; t /= ne1;
    u32 i2 = t % ne2;
    u32 i3 = t / ne2;
    const float * ap = (const float *) (a + (u64) i1 * a_nb1 + (u64) i2 * a_nb2 + (u64) i3 * a_nb3);
    float * dp = (float *) (dst + (u64) i1 * d_nb1 + (u64) i2 * d_nb2 + (u64) i3 * d_nb3);
    const u8 * mp = mask ? (mask + (u64) i1 * m_nb1 + (u64) (i2 % mask_ne2) * m_nb2 + (u64) (i3 % mask_ne3) * m_nb3) : 0;
    float slope = 1.0f;
    if (max_bias > 0.0f) {
        float e = -max_bias / (float) n_head_log2;
        if (i2 < n_head_log2) slope = exp2f(e * (float) (i2 + 1u));
        else slope = exp2f(e * 0.5f * (float) (2u * (i2 - n_head_log2) + 1u));
    }
    if (ne0 <= 256u) {
        float vals[8];
        float lmax = neg_inf_f();
        u32 cnt = 0u;
        for (u32 idx = lane; idx < ne0; idx += 32u) {
            float v = ap[idx] * scale;
            if (mp) {
                float mv = (mask_type == 1u) ? fp16_to_f32(*(const u16 *) (mp + (u64) idx * 2u))
                                             : *(const float *) (mp + (u64) idx * 4u);
                v += slope * mv;
            }
            vals[cnt++] = v;
            if (v > lmax) lmax = v;
        }
        float mx = warp_max_(lmax, lane);
        float sink = sinks ? sinks[i2] : neg_inf_f();
        if (sinks && sink > mx) mx = sink;
        float lsum = 0.0f;
        for (u32 j = 0u; j < cnt; ++j) {
            float e = fast_expf_(vals[j] - mx);
            vals[j] = e;
            lsum += e;
        }
        float sum = warp_sum_(lsum, lane);
        if (sinks) sum += fast_expf_(sink - mx);
        float inv = sum == 0.0f ? 0.0f : 1.0f / sum;
        u32 j = 0u;
        for (u32 idx = lane; idx < ne0; idx += 32u) dp[idx] = vals[j++] * inv;
        return;
    }
    float lmax = neg_inf_f();
    for (u32 idx = lane; idx < ne0; idx += 32u) {
        float v = ap[idx] * scale;
        if (mp) {
            float mv = (mask_type == 1u) ? fp16_to_f32(*(const u16 *) (mp + (u64) idx * 2u))
                                         : *(const float *) (mp + (u64) idx * 4u);
            v += slope * mv;
        }
        if (v > lmax) lmax = v;
    }
    float mx = warp_max_(lmax, lane);
    float sink = sinks ? sinks[i2] : neg_inf_f();
    if (sinks && sink > mx) mx = sink;
    float lsum = 0.0f;
    for (u32 idx = lane; idx < ne0; idx += 32u) {
        float v = ap[idx] * scale;
        if (mp) {
            float mv = (mask_type == 1u) ? fp16_to_f32(*(const u16 *) (mp + (u64) idx * 2u))
                                         : *(const float *) (mp + (u64) idx * 4u);
            v += slope * mv;
        }
        float e = fast_expf_(v - mx);
        dp[idx] = e;
        lsum += e;
    }
    float sum = warp_sum_(lsum, lane);
    if (sinks) sum += fast_expf_(sink - mx);
    float inv = sum == 0.0f ? 0.0f : 1.0f / sum;
    for (u32 idx = lane; idx < ne0; idx += 32u) dp[idx] *= inv;
"""
    body256 = r"""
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
    const float * ap = (const float *) (a + (u64) i1 * a_nb1 + (u64) i2 * a_nb2 + (u64) i3 * a_nb3);
    float * dp = (float *) (dst + (u64) i1 * d_nb1 + (u64) i2 * d_nb2 + (u64) i3 * d_nb3);
    const u8 * mp = mask ? (mask + (u64) i1 * m_nb1 + (u64) (i2 % mask_ne2) * m_nb2 + (u64) (i3 % mask_ne3) * m_nb3) : 0;
    float slope = 1.0f;
    if (max_bias > 0.0f) {
        float e = -max_bias / (float) n_head_log2;
        if (i2 < n_head_log2) slope = exp2f(e * (float) (i2 + 1u));
        else slope = exp2f(e * 0.5f * (float) (2u * (i2 - n_head_log2) + 1u));
    }
    if (ne0 <= 4096u) {
        float vals[16];
        float lmax = neg_inf_f();
        u32 cnt = 0u;
        for (u32 idx = tid; idx < ne0; idx += 256u) {
            float v = ap[idx] * scale;
            if (mp) {
                float mv = (mask_type == 1u) ? fp16_to_f32(*(const u16 *) (mp + (u64) idx * 2u))
                                             : *(const float *) (mp + (u64) idx * 4u);
                v += slope * mv;
            }
            vals[cnt++] = v;
            if (v > lmax) lmax = v;
        }
        float wm = warp_max_(lmax, lane);
        if (lane == 0u) lds_small[wid] = wm;
        BARRIER();
        float mx = lds_small[0];
        for (u32 w = 1u; w < 8u; ++w) if (lds_small[w] > mx) mx = lds_small[w];
        float sink = sinks ? sinks[i2] : neg_inf_f();
        if (sinks && sink > mx) mx = sink;
        float lsum = 0.0f;
        for (u32 j = 0u; j < cnt; ++j) {
            float e = fast_expf_(vals[j] - mx);
            vals[j] = e;
            lsum += e;
        }
        float ws = warp_sum_(lsum, lane);
        BARRIER();
        if (lane == 0u) lds_small[wid] = ws;
        BARRIER();
        float sum = lds_small[0] + lds_small[1] + lds_small[2] + lds_small[3]
                  + lds_small[4] + lds_small[5] + lds_small[6] + lds_small[7];
        if (sinks) sum += fast_expf_(sink - mx);
        float inv = sum == 0.0f ? 0.0f : 1.0f / sum;
        u32 j = 0u;
        for (u32 idx = tid; idx < ne0; idx += 256u) dp[idx] = vals[j++] * inv;
        return;
    }
    float lmax = neg_inf_f();
    for (u32 idx = tid; idx < ne0; idx += 256u) {
        float v = ap[idx] * scale;
        if (mp) {
            float mv = (mask_type == 1u) ? fp16_to_f32(*(const u16 *) (mp + (u64) idx * 2u))
                                         : *(const float *) (mp + (u64) idx * 4u);
            v += slope * mv;
        }
        if (v > lmax) lmax = v;
    }
    float wm = warp_max_(lmax, lane);
    if (lane == 0u) lds_small[wid] = wm;
    BARRIER();
    float mx = lds_small[0];
    for (u32 w = 1u; w < 8u; ++w) if (lds_small[w] > mx) mx = lds_small[w];
    float sink = sinks ? sinks[i2] : neg_inf_f();
    if (sinks && sink > mx) mx = sink;
    float lsum = 0.0f;
    for (u32 idx = tid; idx < ne0; idx += 256u) {
        float v = ap[idx] * scale;
        if (mp) {
            float mv = (mask_type == 1u) ? fp16_to_f32(*(const u16 *) (mp + (u64) idx * 2u))
                                         : *(const float *) (mp + (u64) idx * 4u);
            v += slope * mv;
        }
        float e = fast_expf_(v - mx);
        dp[idx] = e;
        lsum += e;
    }
    float ws = warp_sum_(lsum, lane);
    BARRIER();
    if (lane == 0u) lds_small[wid] = ws;
    BARRIER();
    float sum = lds_small[0] + lds_small[1] + lds_small[2] + lds_small[3]
              + lds_small[4] + lds_small[5] + lds_small[6] + lds_small[7];
    if (sinks) sum += fast_expf_(sink - mx);
    float inv = sum == 0.0f ? 0.0f : 1.0f / sum;
    for (u32 idx = tid; idx < ne0; idx += 256u) dp[idx] *= inv;
"""
    return emit_kernel("k_softmax", params, body32) + "\n" + emit_kernel("k_softmax_256", params, body256)


def emit_flash_attn_kernels():
    out = []
    for kvname in ("f32", "f16", "bf16"):
        if kvname == "f32":
            kload = lambda addr: f"*(const float *) ({addr})"
            ksize = 4
        elif kvname == "f16":
            kload = lambda addr: f"fp16_to_f32(*(const u16 *) ({addr}))"
            ksize = 2
        else:
            kload = lambda addr: f"bf16_to_f32(*(const u16 *) ({addr}))"
            ksize = 2
        body = f"""
    u32 lane = LID_X();
    u64 wid = (u64) WG_X();
    u32 h = (u32) (wid % n_h);
    u64 rem = wid / n_h;
    u32 t = (u32) (rem % n_q);
    u32 b = (u32) (rem / n_q);
    if (h >= n_h || t >= n_q || b >= n_batch) return;
    u32 dk = dk_;
    u32 dv = dv_;
    u32 ksize = {ksize}u;
    float * lds_q = lds_small;
    float * lds_acc = lds_small + dk;
    float * lds_r = lds_small + dk + dv;

    const float * qrow = (const float *) (q + (u64) t * q_nb1 + (u64) h * q_nb2 + (u64) b * q_nb3);
    for (u32 d = lane; d < dk; d += 32u) lds_q[d] = qrow[d];
    for (u32 d = lane; d < dv; d += 32u) lds_acc[d] = 0.0f;
    BARRIER();

    u32 rk2 = n_h / k_h;
    u32 rk3 = n_batch / k_b;
    u32 kh = h / rk2;
    u32 kb_ = b / rk3;
    const u8 * kbase = k + (u64) kh * k_nb2 + (u64) kb_ * k_nb3;
    const u8 * vbase = v + (u64) kh * v_nb2 + (u64) kb_ * v_nb3;

    const u8 * mrow = 0;
    if (mask) {{
        mrow = mask + (u64) t * m_nb1 + (u64) (h % mask_ne2) * m_nb2 + (u64) (b % mask_ne3) * m_nb3;
    }}
    const float * bias_row = 0;
    const i32 * bins = 0;
    if (bias) {{
        bias_row = (const float *) ((const u8 *) bias + ((u64) b * n_q + t) * bias_nb2 + (u64) h * bias_nb1);
        bins = (const i32 *) ((const u8 *) bias_idxs + ((u64) b * n_q + t) * bins_nb1);
    }}
    const i32 * rows = kv_rows ? (const i32 *) ((const u8 *) kv_rows + (u64) b * rows_nb1) : 0;

    float slope = 1.0f;
    if (max_bias > 0.0f) {{
        float e = -max_bias / (float) n_head_log2;
        if (h < n_head_log2) slope = exp2f(e * (float) (h + 1u));
        else slope = exp2f(e * 0.5f * (float) (2u * (h - n_head_log2) + 1u));
    }}
    float sc = (logit_softcap != 0.0f) ? (scale / logit_softcap) : scale;
    float M = neg_inf_f();
    float S = 0.0f;
    for (u32 ic = 0; ic < n_cols; ++ic) {{
        float mv = 0.0f;
        if (mrow) {{
            mv = (mask_type == 1u) ? fp16_to_f32(*(const u16 *) (mrow + (u64) ic * 2u))
                                   : *(const float *) (mrow + (u64) ic * 4u);
        }}
        if (bias_row) {{
            i32 bi = bins[ic];
            mv += bias_row[bi];
        }}
        mv *= slope;
        if (mv == neg_inf_f()) continue;
        i32 ik1 = rows ? rows[ic] : (i32) ic;
        if (ik1 < 0) continue;
        u64 krow = (u64) (u32) ik1 * k_nb1;
        u64 vrow = (u64) (u32) ik1 * v_nb1;
        float partial = 0.0f;
        for (u32 d = lane; d < dk; d += 32u) {{
            float kv = {kload("kbase + krow + (u64) d * ksize")};
            partial += lds_q[d] * kv;
        }}
        lds_r[lane] = partial;
        BARRIER();
        if (lane == 0u) {{
            float tot = 0.0f;
            for (u32 k = 0; k < 32u; ++k) tot += lds_r[k];
            lds_r[0] = tot;
        }}
        BARRIER();
        float dot = lds_r[0];
        float s = dot * sc;
        if (logit_softcap != 0.0f) s = logit_softcap * tanhf_(s);
        s += mv;
        float ms = 1.0f;
        float vs = 1.0f;
        if (s > M) {{
            ms = expf(M - s);
            M = s;
        }} else {{
            vs = expf(s - M);
        }}
        for (u32 d = lane; d < dv; d += 32u) {{
            float vv = {kload("vbase + vrow + (u64) d * ksize")};
            lds_acc[d] = lds_acc[d] * ms + vs * vv;
        }}
        S = S * ms + vs;
    }}
    if (sinks) {{
        float sk = sinks[h];
        if (sk > M) {{
            float ms = expf(M - sk);
            M = sk;
            for (u32 d = lane; d < dv; d += 32u) lds_acc[d] *= ms;
            S *= ms;
            S += 1.0f;
        }} else {{
            S += expf(sk - M);
        }}
    }}
    float invS = S == 0.0f ? 0.0f : 1.0f / S;
    float * drow = (float *) (dst + (u64) b * d_nb3 + (u64) t * d_nb2 + (u64) h * d_nb1);
    for (u32 d = lane; d < dv; d += 32u) drow[d] = lds_acc[d] * invS;
"""
        out.append(emit_kernel(f"k_flash_attn_{kvname}",
                               ["const u8 * q", "const u8 * k", "const u8 * v",
                                "const u8 * mask", "const float * sinks", "const i32 * kv_rows",
                                "const float * bias", "const i32 * bias_idxs", "u8 * dst",
                                "u32 dk_", "u32 dv_", "u32 n_q", "u32 n_h", "u32 n_batch",
                                "u32 n_cols", "u32 k_h", "u32 k_b",
                                "u32 mask_ne2", "u32 mask_ne3", "u32 mask_type", "u32 n_head_log2",
                                "float scale", "float max_bias", "float logit_softcap",
                                "u64 q_nb1", "u64 q_nb2", "u64 q_nb3",
                                "u64 k_nb1", "u64 k_nb2", "u64 k_nb3",
                                "u64 v_nb1", "u64 v_nb2", "u64 v_nb3",
                                "u64 d_nb1", "u64 d_nb2", "u64 d_nb3",
                                "u64 m_nb1", "u64 m_nb2", "u64 m_nb3",
                                "u64 bias_nb1", "u64 bias_nb2", "u64 bins_nb1", "u64 rows_nb1"], body))
    return out


# ---------------------------------------------------------------------------
# GET_ROWS / SET_ROWS / matmul / matmul_id
# ---------------------------------------------------------------------------

def emit_get_rows_kernels():
    out = []
    for tname, _, blk, nbytes in QTYPE_META:
        body = f"""
    u32 col_tile = WG_X() % col_tiles;
    u32 r = WG_X() / col_tiles;
    if (r >= nr_total) return;
    u32 i12 = r / (ne10 * ne11);
    u32 rem = r - i12 * ne10 * ne11;
    u32 i11 = rem / ne10;
    u32 i10 = rem - i11 * ne10;
    u64 idx_off = (u64) i10 * idx_nb0 + (u64) i11 * idx_nb1 + (u64) i12 * idx_nb2;
    i32 row = *(const i32 *) ((const u8 *) idx + idx_off);
    const u8 * srow = a + (u64) (u32) row * a_nb1 + (u64) i11 * a_nb2 + (u64) i12 * a_nb3;
    float * drow = (float *) (dst + (u64) i10 * d_nb1 + (u64) i11 * d_nb2 + (u64) i12 * d_nb3);
    const u32 BLK = {blk}u;
    const u32 BLKB = {nbytes}u;
    u32 col = col_tile * 256u + LID_X();
    if (col < nc) {{
        u32 b = col / BLK;
        u32 j = col - b * BLK;
        drow[col] = dq_{tname}(srow + (u64) b * BLKB, (i32) j);
    }}
"""
        out.append(emit_kernel(f"k_get_rows_{tname}",
                               ["const u8 * a", "const i32 * idx", "u8 * dst",
                                "u32 nc", "u32 nr_total", "u32 ne10", "u32 ne11", "u32 col_tiles",
                                "u64 idx_nb0", "u64 idx_nb1", "u64 idx_nb2",
                                "u64 a_nb1", "u64 a_nb2", "u64 a_nb3",
                                "u64 d_nb1", "u64 d_nb2", "u64 d_nb3"], body))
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
    const float * sp = (const float *)(src + (u64) i01 * s_nb1 + (u64) i02 * s_nb2 + (u64) i03 * s_nb3);
    u16 * dp = (u16 *)(dst + (u64) target * d_nb1 + (u64) i02 * d_nb2 + (u64) i03 * d_nb3);
    if ((nc & 3u) == 0u && ((((u64)sp) & 15u) == 0u) && ((((u64)dp) & 7u) == 0u)) {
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
    return emit_kernel("k_set_rows",
                       ["const u8 * src", "u8 * dst", "const u8 * c",
                        "u32 stype", "u32 dtype", "u32 idx_is_i64",
                        "u32 nc", "u32 nr_total", "u32 b_ne1", "u32 b_ne2",
                        "u32 c_ne1", "u32 c_ne2",
                        "u64 c_nb0", "u64 c_nb1", "u64 c_nb2",
                        "u64 s_nb1", "u64 s_nb2", "u64 s_nb3",
                        "u64 d_nb1", "u64 d_nb2", "u64 d_nb3"], body) + emit_kernel("k_set_rows_f32_to_f16",
                       ["const u8 * src", "u8 * dst", "const u8 * c",
                        "u32 stype", "u32 dtype", "u32 idx_is_i64",
                        "u32 nc", "u32 nr_total", "u32 b_ne1", "u32 b_ne2",
                        "u32 c_ne1", "u32 c_ne2",
                        "u64 c_nb0", "u64 c_nb1", "u64 c_nb2",
                        "u64 s_nb1", "u64 s_nb2", "u64 s_nb3",
                        "u64 d_nb1", "u64 d_nb2", "u64 d_nb3"], body_f16)


MM_BODY_TEMPLATE = Template(r"""
    const u32 lane = LID_X() & 31u;
    const u32 wid = LID_X() >> 5;
    const u32 m_tiles = (m + 3u) >> 2;
    const u32 n_tiles = (n + 7u) >> 3;
    const u64 total_wgs = (u64) n_tiles * m_tiles * batch2 * batch3;
    const u64 wg = (u64) WG_X();
    if (wg >= total_wgs) return;
    u64 t = wg;
    u32 mt_idx = (u32) (t % m_tiles); t /= m_tiles;
    u32 nt_idx = (u32) (t % n_tiles); t /= n_tiles;
    u32 b2 = (u32) (t % batch2); t /= batch2;
    u32 b3 = (u32) t;
    u32 a2 = b2 / (batch2 / a_ne2);
    u32 a3 = b3 / (batch3 / a_ne3);
    u32 m_base = mt_idx * 4u;
    u32 mt_n = m - m_base;
    if (mt_n > 4u) mt_n = 4u;
    u32 n_idx = nt_idx * 8u + wid;
    bool row_active = n_idx < n;

    float * lds_b = lds_mm;
    float * lds_s = lds_small;
    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;

    const u8 * arow = a + (u64) n_idx * a_nb1 + (u64) a2 * a_nb2 + (u64) a3 * a_nb3;
    const u32 BLK = $blk;
    const u32 BLKB = $nbytes;
    const u32 nblocks = (k + BLK - 1u) / BLK;
    u32 chunk_blocks = 2048u / (mt_n * BLK);
    if (chunk_blocks < 1u) chunk_blocks = 1u;
    const u32 chunk_k = chunk_blocks * BLK;

    for (u32 bi0 = 0; bi0 < nblocks; bi0 += chunk_blocks) {
        u32 nb_chunk = nblocks - bi0;
        if (nb_chunk > chunk_blocks) nb_chunk = chunk_blocks;
        const u32 kbase0 = bi0 * BLK;
        const u32 total_b = mt_n * chunk_k;
        for (u32 idx = LID_X(); idx < total_b; idx += 256u) {
            u32 col = idx / chunk_k;
            u32 kk = idx - col * chunk_k;
            float bv = 0.0f;
            if (kbase0 + kk < k) {
                const u8 * bcol = b + (u64) (m_base + col) * b_nb1 + (u64) b2 * b_nb2 + (u64) b3 * b_nb3;
                bv = load_float_type(bcol, (u64) (kbase0 + kk) * be, btype);
            }
            lds_b[idx] = bv;
        }
        BARRIER();
        if (row_active) {
            for (u32 bb = 0; bb < nb_chunk; ++bb) {
                const u32 bi = bi0 + bb;
                const u32 kbase = bi * BLK;
                const u8 * blkptr = arow + (u64) bi * BLKB;
$inner
            }
        }
        BARRIER();
    }

    float s0, s1, s2, s3;
    warp_sum4_(&s0, &s1, &s2, &s3, acc0, acc1, acc2, acc3, lane);
    if (row_active && lane < mt_n) {
        float val = (lane == 0u) ? s0 : (lane == 1u) ? s1 : (lane == 2u) ? s2 : s3;
        if (scale_a) {
            u32 mout = m_base + lane;
            u64 soff = (u64) (n_idx % sa_ne0) * sa_nb0 + (u64) (mout % sa_ne1) * sa_nb1
                     + (u64) (b2 % sa_ne2) * sa_nb2 + (u64) (b3 % sa_ne3) * sa_nb3;
            val *= *(const float *) ((const u8 *) scale_a + soff);
        }
        u64 coff = (u64) n_idx * c_nb0 + (u64) (m_base + lane) * c_nb1
                 + (u64) b2 * c_nb2 + (u64) b3 * c_nb3;
        store_float_type(c, coff, dtype, val);
    }
""")


def mm_generic_inner(tname, blk, nbytes):
    return f"""                for (u32 e = 0; e < BLK; e += 32u) {{
                    u32 j = e + lane;
                    u32 kk = kbase + j;
                    if (kk < k) {{
                        float w = dq_{tname}(blkptr, (i32) j);
                        u32 boff = bb * BLK + j;
                        acc0 += w * lds_b[boff];
                        if (mt_n > 1u) acc1 += w * lds_b[chunk_k + boff];
                        if (mt_n > 2u) acc2 += w * lds_b[2u * chunk_k + boff];
                        if (mt_n > 3u) acc3 += w * lds_b[3u * chunk_k + boff];
                    }}
                }}"""


def mm_mul_terms(wvar, jexpr):
    lines = [f"                    acc0 += {wvar} * lds_b[bb * BLK + {jexpr}];"]
    for c in range(1, 4):
        lines.append(f"                    if (mt_n > {c}u) acc{c} += {wvar} * lds_b[{c}u * chunk_k + bb * BLK + {jexpr}];")
    return "\n".join(lines)


def mm_q4_k_inner():
    out = ["""            float d = fp16_to_f32(load_u16(blkptr));
            float dmin = fp16_to_f32(load_u16(blkptr + 2));
            u32 sw0 = load_u32(blkptr + 4);
            u32 sw1 = load_u32(blkptr + 8);
            u32 sw2 = load_u32(blkptr + 12);
            u32 q0 = blkptr[16 + lane];
            u32 q1 = blkptr[48 + lane];
            u32 q2 = blkptr[80 + lane];
            u32 q3 = blkptr[112 + lane];"""]
    words = ["sw0", "sw1", "sw2"]
    def sb(i):
        return f"(({words[i // 4]} >> {(i % 4) * 8}u) & 0xffu)"
    qvars = ["q0", "q1", "q2", "q3"]
    for g in range(8):
        if g < 4:
            sc = f"({sb(g)} & 63u)"
            mn = f"({sb(g + 4)} & 63u)"
        else:
            sc = f"(({sb(g + 4)} & 15u) | (({sb(g - 4)} >> 6) << 4))"
            mn = f"(({sb(g + 4)} >> 4) | (({sb(g)} >> 6) << 4))"
        chunk = g // 2
        which = g % 2
        nib = f"({qvars[chunk]} & 15u)" if which == 0 else f"({qvars[chunk]} >> 4)"
        jexpr = f"{g * 32}u + lane"
        out.append(f"""            {{
                u32 sc_ = {sc};
                u32 mn_ = {mn};
                float w_ = (d * (float) sc_) * (float) {nib} - (dmin * (float) mn_);
{mm_mul_terms('w_', jexpr)}
            }}""")
    return "\n".join(out)


def mm_q6_k_inner():
    out = ["""            float d = fp16_to_f32(load_u16(blkptr + 208));
            u32 ql00 = blkptr[lane];
            u32 ql01 = blkptr[32 + lane];
            u32 ql10 = blkptr[64 + lane];
            u32 ql11 = blkptr[96 + lane];
            u32 qh0 = blkptr[128 + lane];
            u32 qh1 = blkptr[160 + lane];
            u32 sel = (lane >= 16u) ? 1u : 0u;"""]
    for h in range(2):
        qh = f"qh{h}"
        for seg in range(4):
            if h == 0:
                qlb = "ql00" if (seg & 1) == 0 else "ql01"
            else:
                qlb = "ql10" if (seg & 1) == 0 else "ql11"
            nib = f"({qlb} & 15u)" if seg < 2 else f"({qlb} >> 4)"
            high = f"(({qh} >> {2 * seg}u) & 3u)"
            sidx = f"({h * 8}u + {seg * 2}u + sel)"
            jexpr = f"{(h * 4 + seg) * 32}u + lane"
            out.append(f"""            {{
                i32 q6_ = (i32) ({nib} | ({high} << 4)) - 32;
                i32 sc_ = (i32) (i8) blkptr[192 + {sidx}];
                float w_ = d * (float) sc_ * (float) q6_;
{mm_mul_terms('w_', jexpr)}
            }}""")
    return "\n".join(out)



def emit_fast_mm_kernels():
    out = []
    params = ["const u8 * a", "const u8 * b", "u8 * c", "const float * add_p",
              "u32 n", "u32 k", "u64 a_nb1", "u64 c_nb0"]

    # Helper to wrap a per-warp body that accumulates `acc` over [step_start, nsteps) with stride `step_inc`
    def emit_mv_pair(tname, setup_code, loop_code, loop_code_sk=None):
        if loop_code_sk is None:
            loop_code_sk = loop_code
        # 1) k_mv1_<tname>: 4 warps/WG, 1 row per wave (wave-uniform row via readfirstlane, 0 LDS, 0 barriers)
        body1 = f"""
    const u32 lane = LID_X() & 31u;
    const u32 wid = LID_X() >> 5;
    const u32 row = uni_u32_(WG_X() * 4u + wid);
    if (row >= n) return;
    const u8 * arow = a + (u64) row * a_nb1;
    const float * bf = (const float *) b;
    float acc = 0.0f;
{setup_code}
    const u32 step_start = 0u;
    const u32 step_inc = 1u;
{loop_code}
    float res = warp_sum_(acc, lane);
    if (lane == 0u) *(float *) (c + (u64) row * c_nb0) = add_p ? (res + add_p[row]) : res;
"""
        out.append(emit_kernel(f"k_mv1_{tname}", params, body1))
        # 2) k_mv_sk_<tname>: 4 warps/WG cooperating on 1 row (Split-K for DRAM row-buffer locality!)
        body_sk = f"""
    __attribute__((address_space(3), aligned(16))) static float lds_red[4];
    const u32 lane = LID_X() & 31u;
    const u32 wid = uni_u32_(LID_X() >> 5);
    const u32 row = WG_X();
    if (row >= n) return;
    const u8 * arow = a + (u64) row * a_nb1;
    const float * bf = (const float *) b;
    float acc = 0.0f;
{setup_code}
    const u32 step_start = wid;
    const u32 step_inc = 4u;
{loop_code_sk}
    float wsum = warp_sum_(acc, lane);
    if (lane == 0u) lds_red[wid] = wsum;
    BARRIER();
    if (LID_X() == 0u) {{
        float res = lds_red[0] + lds_red[1] + lds_red[2] + lds_red[3];
        *(float *) (c + (u64) row * c_nb0) = add_p ? (res + add_p[row]) : res;
    }}
"""
        out.append(emit_kernel(f"k_mv_sk_{tname}", params, body_sk))

    # --- F32: 1 lane = f32x4 (4 floats), 1 wave-step = 128 floats (512B), 4 loads in flight + anti-camping s_rot ---
    emit_mv_pair("f32", "", r"""
    const u32 nsteps = k >> 7;
    const f32x4 * af = (const f32x4 *) arow;
    const f32x4 * bv = (const f32x4 *) bf;
    const u32 s_rot = (nsteps >= 8u) ? ((row * 3u) & 7u) : 0u;
    u32 s = step_start;
    for (; s + 3u * step_inc < nsteps; s += 4u * step_inc) {
        u32 s0 = s + s_rot; if (s0 >= nsteps) s0 -= nsteps;
        u32 s1 = s0 + step_inc; if (s1 >= nsteps) s1 -= nsteps;
        u32 s2 = s1 + step_inc; if (s2 >= nsteps) s2 -= nsteps;
        u32 s3 = s2 + step_inc; if (s3 >= nsteps) s3 -= nsteps;
        u32 i0 = s0 * 32u + lane;
        u32 i1 = s1 * 32u + lane;
        u32 i2 = s2 * 32u + lane;
        u32 i3 = s3 * 32u + lane;
        f32x4 a0 = af[i0], a1 = af[i1], a2 = af[i2], a3 = af[i3];
        f32x4 b0 = bv[i0], b1 = bv[i1], b2 = bv[i2], b3 = bv[i3];
        acc += a0[0]*b0[0] + a0[1]*b0[1] + a0[2]*b0[2] + a0[3]*b0[3];
        acc += a1[0]*b1[0] + a1[1]*b1[1] + a1[2]*b1[2] + a1[3]*b1[3];
        acc += a2[0]*b2[0] + a2[1]*b2[1] + a2[2]*b2[2] + a2[3]*b2[3];
        acc += a3[0]*b3[0] + a3[1]*b3[1] + a3[2]*b3[2] + a3[3]*b3[3];
    }
    for (; s + step_inc < nsteps; s += 2u * step_inc) {
        u32 s0 = s + s_rot; if (s0 >= nsteps) s0 -= nsteps;
        u32 s1 = s0 + step_inc; if (s1 >= nsteps) s1 -= nsteps;
        u32 i0 = s0 * 32u + lane, i1 = s1 * 32u + lane;
        f32x4 a0 = af[i0], a1 = af[i1];
        f32x4 b0 = bv[i0], b1 = bv[i1];
        acc += a0[0]*b0[0] + a0[1]*b0[1] + a0[2]*b0[2] + a0[3]*b0[3];
        acc += a1[0]*b1[0] + a1[1]*b1[1] + a1[2]*b1[2] + a1[3]*b1[3];
    }
    for (; s < nsteps; s += step_inc) {
        u32 s0 = s + s_rot; if (s0 >= nsteps) s0 -= nsteps;
        u32 i0 = s0 * 32u + lane;
        f32x4 a0 = af[i0], b0 = bv[i0];
        acc += a0[0]*b0[0] + a0[1]*b0[1] + a0[2]*b0[2] + a0[3]*b0[3];
    }
    if (step_start == 0u) {
        for (u32 kk = (nsteps << 7) + lane; kk < k; kk += 32u) {
            acc += ((const float *) arow)[kk] * bf[kk];
        }
    }
""")

    # --- F16: 1 lane = u32x4 (8 fp16s = 16B), 1 wave-step = 256 elems, 4 loads in flight ---
    emit_mv_pair("f16", "", r"""
    const u32 nsteps = k >> 8;
    const u32x4 * av = (const u32x4 *) arow;
    const f32x4 * bv = (const f32x4 *) bf;
    const u32 s_rot = (nsteps >= 8u) ? ((row * 3u) & 7u) : 0u;
    u32 s = step_start;
    for (; s + 3u * step_inc < nsteps; s += 4u * step_inc) {
        u32 s0 = s + s_rot; if (s0 >= nsteps) s0 -= nsteps;
        u32 s1 = s0 + step_inc; if (s1 >= nsteps) s1 -= nsteps;
        u32 s2 = s1 + step_inc; if (s2 >= nsteps) s2 -= nsteps;
        u32 s3 = s2 + step_inc; if (s3 >= nsteps) s3 -= nsteps;
        u32 i0 = s0 * 32u + lane;
        u32 i1 = s1 * 32u + lane;
        u32 i2 = s2 * 32u + lane;
        u32 i3 = s3 * 32u + lane;
        u32x4 w0 = av[i0], w1 = av[i1], w2 = av[i2], w3 = av[i3];
        f32x4 b0a = bv[i0 * 2u], b0b = bv[i0 * 2u + 1u];
        f32x4 b1a = bv[i1 * 2u], b1b = bv[i1 * 2u + 1u];
        f32x4 b2a = bv[i2 * 2u], b2b = bv[i2 * 2u + 1u];
        f32x4 b3a = bv[i3 * 2u], b3b = bv[i3 * 2u + 1u];
        acc += fp16_to_f32((u16) w0[0]) * b0a[0] + fp16_to_f32((u16)(w0[0]>>16)) * b0a[1]
             + fp16_to_f32((u16) w0[1]) * b0a[2] + fp16_to_f32((u16)(w0[1]>>16)) * b0a[3]
             + fp16_to_f32((u16) w0[2]) * b0b[0] + fp16_to_f32((u16)(w0[2]>>16)) * b0b[1]
             + fp16_to_f32((u16) w0[3]) * b0b[2] + fp16_to_f32((u16)(w0[3]>>16)) * b0b[3];
        acc += fp16_to_f32((u16) w1[0]) * b1a[0] + fp16_to_f32((u16)(w1[0]>>16)) * b1a[1]
             + fp16_to_f32((u16) w1[1]) * b1a[2] + fp16_to_f32((u16)(w1[1]>>16)) * b1a[3]
             + fp16_to_f32((u16) w1[2]) * b1b[0] + fp16_to_f32((u16)(w1[2]>>16)) * b1b[1]
             + fp16_to_f32((u16) w1[3]) * b1b[2] + fp16_to_f32((u16)(w1[3]>>16)) * b1b[3];
        acc += fp16_to_f32((u16) w2[0]) * b2a[0] + fp16_to_f32((u16)(w2[0]>>16)) * b2a[1]
             + fp16_to_f32((u16) w2[1]) * b2a[2] + fp16_to_f32((u16)(w2[1]>>16)) * b2a[3]
             + fp16_to_f32((u16) w2[2]) * b2b[0] + fp16_to_f32((u16)(w2[2]>>16)) * b2b[1]
             + fp16_to_f32((u16) w2[3]) * b2b[2] + fp16_to_f32((u16)(w2[3]>>16)) * b2b[3];
        acc += fp16_to_f32((u16) w3[0]) * b3a[0] + fp16_to_f32((u16)(w3[0]>>16)) * b3a[1]
             + fp16_to_f32((u16) w3[1]) * b3a[2] + fp16_to_f32((u16)(w3[1]>>16)) * b3a[3]
             + fp16_to_f32((u16) w3[2]) * b3b[0] + fp16_to_f32((u16)(w3[2]>>16)) * b3b[1]
             + fp16_to_f32((u16) w3[3]) * b3b[2] + fp16_to_f32((u16)(w3[3]>>16)) * b3b[3];
    }
    for (; s + step_inc < nsteps; s += 2u * step_inc) {
        u32 s0 = s + s_rot; if (s0 >= nsteps) s0 -= nsteps;
        u32 s1 = s0 + step_inc; if (s1 >= nsteps) s1 -= nsteps;
        u32 i0 = s0 * 32u + lane, i1 = s1 * 32u + lane;
        u32x4 w0 = av[i0], w1 = av[i1];
        f32x4 b0a = bv[i0 * 2u], b0b = bv[i0 * 2u + 1u];
        f32x4 b1a = bv[i1 * 2u], b1b = bv[i1 * 2u + 1u];
        acc += fp16_to_f32((u16) w0[0]) * b0a[0] + fp16_to_f32((u16)(w0[0]>>16)) * b0a[1]
             + fp16_to_f32((u16) w0[1]) * b0a[2] + fp16_to_f32((u16)(w0[1]>>16)) * b0a[3]
             + fp16_to_f32((u16) w0[2]) * b0b[0] + fp16_to_f32((u16)(w0[2]>>16)) * b0b[1]
             + fp16_to_f32((u16) w0[3]) * b0b[2] + fp16_to_f32((u16)(w0[3]>>16)) * b0b[3];
        acc += fp16_to_f32((u16) w1[0]) * b1a[0] + fp16_to_f32((u16)(w1[0]>>16)) * b1a[1]
             + fp16_to_f32((u16) w1[1]) * b1a[2] + fp16_to_f32((u16)(w1[1]>>16)) * b1a[3]
             + fp16_to_f32((u16) w1[2]) * b1b[0] + fp16_to_f32((u16)(w1[2]>>16)) * b1b[1]
             + fp16_to_f32((u16) w1[3]) * b1b[2] + fp16_to_f32((u16)(w1[3]>>16)) * b1b[3];
    }
    for (; s < nsteps; s += step_inc) {
        u32 s0 = s + s_rot; if (s0 >= nsteps) s0 -= nsteps;
        u32 i0 = s0 * 32u + lane;
        u32x4 w0 = av[i0];
        f32x4 b0a = bv[i0 * 2u], b0b = bv[i0 * 2u + 1u];
        acc += fp16_to_f32((u16) w0[0]) * b0a[0] + fp16_to_f32((u16)(w0[0]>>16)) * b0a[1]
             + fp16_to_f32((u16) w0[1]) * b0a[2] + fp16_to_f32((u16)(w0[1]>>16)) * b0a[3]
             + fp16_to_f32((u16) w0[2]) * b0b[0] + fp16_to_f32((u16)(w0[2]>>16)) * b0b[1]
             + fp16_to_f32((u16) w0[3]) * b0b[2] + fp16_to_f32((u16)(w0[3]>>16)) * b0b[3];
    }
    if (step_start == 0u) {
        for (u32 kk = (nsteps << 8) + lane; kk < k; kk += 32u) {
            acc += fp16_to_f32(((const u16 *) arow)[kk]) * bf[kk];
        }
    }
""")

    # --- BF16: 1 lane = u32x4 (8 bf16s = 16B), 1 wave-step = 256 elems (512B), anti-camping s_rot! ---
    emit_mv_pair("bf16", "", r"""
    const u32 nsteps = k >> 8;
    const u32x4 * av = (const u32x4 *) arow;
    const f32x4 * bv = (const f32x4 *) bf;
    const u32 s_rot = (nsteps >= 8u) ? ((row * 3u) & 7u) : 0u;
    u32 s = step_start;
    for (; s + 3u * step_inc < nsteps; s += 4u * step_inc) {
        u32 s0 = s + s_rot; if (s0 >= nsteps) s0 -= nsteps;
        u32 s1 = s0 + step_inc; if (s1 >= nsteps) s1 -= nsteps;
        u32 s2 = s1 + step_inc; if (s2 >= nsteps) s2 -= nsteps;
        u32 s3 = s2 + step_inc; if (s3 >= nsteps) s3 -= nsteps;
        u32 i0 = s0 * 32u + lane;
        u32 i1 = s1 * 32u + lane;
        u32 i2 = s2 * 32u + lane;
        u32 i3 = s3 * 32u + lane;
        u32x4 w0 = av[i0], w1 = av[i1], w2 = av[i2], w3 = av[i3];
        f32x4 b0a = bv[i0 * 2u], b0b = bv[i0 * 2u + 1u];
        f32x4 b1a = bv[i1 * 2u], b1b = bv[i1 * 2u + 1u];
        f32x4 b2a = bv[i2 * 2u], b2b = bv[i2 * 2u + 1u];
        f32x4 b3a = bv[i3 * 2u], b3b = bv[i3 * 2u + 1u];
        acc += bf16_to_f32((u16) w0[0]) * b0a[0] + bf16_to_f32((u16)(w0[0]>>16)) * b0a[1]
             + bf16_to_f32((u16) w0[1]) * b0a[2] + bf16_to_f32((u16)(w0[1]>>16)) * b0a[3]
             + bf16_to_f32((u16) w0[2]) * b0b[0] + bf16_to_f32((u16)(w0[2]>>16)) * b0b[1]
             + bf16_to_f32((u16) w0[3]) * b0b[2] + bf16_to_f32((u16)(w0[3]>>16)) * b0b[3];
        acc += bf16_to_f32((u16) w1[0]) * b1a[0] + bf16_to_f32((u16)(w1[0]>>16)) * b1a[1]
             + bf16_to_f32((u16) w1[1]) * b1a[2] + bf16_to_f32((u16)(w1[1]>>16)) * b1a[3]
             + bf16_to_f32((u16) w1[2]) * b1b[0] + bf16_to_f32((u16)(w1[2]>>16)) * b1b[1]
             + bf16_to_f32((u16) w1[3]) * b1b[2] + bf16_to_f32((u16)(w1[3]>>16)) * b1b[3];
        acc += bf16_to_f32((u16) w2[0]) * b2a[0] + bf16_to_f32((u16)(w2[0]>>16)) * b2a[1]
             + bf16_to_f32((u16) w2[1]) * b2a[2] + bf16_to_f32((u16)(w2[1]>>16)) * b2a[3]
             + bf16_to_f32((u16) w2[2]) * b2b[0] + bf16_to_f32((u16)(w2[2]>>16)) * b2b[1]
             + bf16_to_f32((u16) w2[3]) * b2b[2] + bf16_to_f32((u16)(w2[3]>>16)) * b2b[3];
        acc += bf16_to_f32((u16) w3[0]) * b3a[0] + bf16_to_f32((u16)(w3[0]>>16)) * b3a[1]
             + bf16_to_f32((u16) w3[1]) * b3a[2] + bf16_to_f32((u16)(w3[1]>>16)) * b3a[3]
             + bf16_to_f32((u16) w3[2]) * b3b[0] + bf16_to_f32((u16)(w3[2]>>16)) * b3b[1]
             + bf16_to_f32((u16) w3[3]) * b3b[2] + bf16_to_f32((u16)(w3[3]>>16)) * b3b[3];
    }
    for (; s + step_inc < nsteps; s += 2u * step_inc) {
        u32 s0 = s + s_rot; if (s0 >= nsteps) s0 -= nsteps;
        u32 s1 = s0 + step_inc; if (s1 >= nsteps) s1 -= nsteps;
        u32 i0 = s0 * 32u + lane, i1 = s1 * 32u + lane;
        u32x4 w0 = av[i0], w1 = av[i1];
        f32x4 b0a = bv[i0 * 2u], b0b = bv[i0 * 2u + 1u];
        f32x4 b1a = bv[i1 * 2u], b1b = bv[i1 * 2u + 1u];
        acc += bf16_to_f32((u16) w0[0]) * b0a[0] + bf16_to_f32((u16)(w0[0]>>16)) * b0a[1]
             + bf16_to_f32((u16) w0[1]) * b0a[2] + bf16_to_f32((u16)(w0[1]>>16)) * b0a[3]
             + bf16_to_f32((u16) w0[2]) * b0b[0] + bf16_to_f32((u16)(w0[2]>>16)) * b0b[1]
             + bf16_to_f32((u16) w0[3]) * b0b[2] + bf16_to_f32((u16)(w0[3]>>16)) * b0b[3];
        acc += bf16_to_f32((u16) w1[0]) * b1a[0] + bf16_to_f32((u16)(w1[0]>>16)) * b1a[1]
             + bf16_to_f32((u16) w1[1]) * b1a[2] + bf16_to_f32((u16)(w1[1]>>16)) * b1a[3]
             + bf16_to_f32((u16) w1[2]) * b1b[0] + bf16_to_f32((u16)(w1[2]>>16)) * b1b[1]
             + bf16_to_f32((u16) w1[3]) * b1b[2] + bf16_to_f32((u16)(w1[3]>>16)) * b1b[3];
    }
    for (; s < nsteps; s += step_inc) {
        u32 s0 = s + s_rot; if (s0 >= nsteps) s0 -= nsteps;
        u32 i0 = s0 * 32u + lane;
        u32x4 w0 = av[i0];
        f32x4 b0a = bv[i0 * 2u], b0b = bv[i0 * 2u + 1u];
        acc += bf16_to_f32((u16) w0[0]) * b0a[0] + bf16_to_f32((u16)(w0[0]>>16)) * b0a[1]
             + bf16_to_f32((u16) w0[1]) * b0a[2] + bf16_to_f32((u16)(w0[1]>>16)) * b0a[3]
             + bf16_to_f32((u16) w0[2]) * b0b[0] + bf16_to_f32((u16)(w0[2]>>16)) * b0b[1]
             + bf16_to_f32((u16) w0[3]) * b0b[2] + bf16_to_f32((u16)(w0[3]>>16)) * b0b[3];
    }
    if (step_start == 0u) {
        for (u32 kk = (nsteps << 8) + lane; kk < k; kk += 32u) {
            acc += bf16_to_f32(((const u16 *) arow)[kk]) * bf[kk];
        }
    }
""")

    # --- Q8_0: 4 lanes/block (8 blocks = 256 elems/wave-step), pure-C ubyte0..3 + linear (34B is non-pow2!) ---
    emit_mv_pair("q8_0", """
    const u32 nblocks = k >> 5;
    const u32 bi_l = lane >> 2;
    const u32 g = lane & 3u;
""", r"""
    const u32 nsteps = nblocks >> 3;
    #define Q8_4L_ONE_(D_, QA_, QB_, BP_) do { \
        f32x4 va_ = *(const f32x4 *)((BP_) + 0u), vb_ = *(const f32x4 *)((BP_) + 4u); \
        float vs_ = 128.0f * (va_[0]+va_[1]+va_[2]+va_[3]+vb_[0]+vb_[1]+vb_[2]+vb_[3]); \
        acc += fp16_to_f32(D_) * dot8_i8_f32x4_((QA_), (QB_), va_, vb_, vs_); \
    } while (0)
    u32 s = step_start;
    for (; s + 3u * step_inc < nsteps; s += 4u * step_inc) {
        u32 b0 = s * 8u + bi_l, b1 = (s + step_inc) * 8u + bi_l;
        u32 b2 = (s + 2u * step_inc) * 8u + bi_l, b3 = (s + 3u * step_inc) * 8u + bi_l;
        const u8 * p0 = arow + (u64) b0 * 34u, * p1 = arow + (u64) b1 * 34u;
        const u8 * p2 = arow + (u64) b2 * 34u, * p3 = arow + (u64) b3 * 34u;
        u16 d0 = *(const u16_u *) p0, d1 = *(const u16_u *) p1, d2 = *(const u16_u *) p2, d3 = *(const u16_u *) p3;
        u32 q0a = *(const u32_u *)(p0 + 2u + g * 8u), q0b = *(const u32_u *)(p0 + 6u + g * 8u);
        u32 q1a = *(const u32_u *)(p1 + 2u + g * 8u), q1b = *(const u32_u *)(p1 + 6u + g * 8u);
        u32 q2a = *(const u32_u *)(p2 + 2u + g * 8u), q2b = *(const u32_u *)(p2 + 6u + g * 8u);
        u32 q3a = *(const u32_u *)(p3 + 2u + g * 8u), q3b = *(const u32_u *)(p3 + 6u + g * 8u);
        Q8_4L_ONE_(d0, q0a, q0b, bf + b0 * 32u + g * 8u);
        Q8_4L_ONE_(d1, q1a, q1b, bf + b1 * 32u + g * 8u);
        Q8_4L_ONE_(d2, q2a, q2b, bf + b2 * 32u + g * 8u);
        Q8_4L_ONE_(d3, q3a, q3b, bf + b3 * 32u + g * 8u);
    }
    for (; s + step_inc < nsteps; s += 2u * step_inc) {
        u32 b0 = s * 8u + bi_l, b1 = (s + step_inc) * 8u + bi_l;
        const u8 * p0 = arow + (u64) b0 * 34u, * p1 = arow + (u64) b1 * 34u;
        u16 d0 = *(const u16_u *) p0, d1 = *(const u16_u *) p1;
        u32 q0a = *(const u32_u *)(p0 + 2u + g * 8u), q0b = *(const u32_u *)(p0 + 6u + g * 8u);
        u32 q1a = *(const u32_u *)(p1 + 2u + g * 8u), q1b = *(const u32_u *)(p1 + 6u + g * 8u);
        Q8_4L_ONE_(d0, q0a, q0b, bf + b0 * 32u + g * 8u);
        Q8_4L_ONE_(d1, q1a, q1b, bf + b1 * 32u + g * 8u);
    }
    for (; s < nsteps; s += step_inc) {
        u32 b0 = s * 8u + bi_l;
        const u8 * p0 = arow + (u64) b0 * 34u;
        u16 d0 = *(const u16_u *) p0;
        u32 q0a = *(const u32_u *)(p0 + 2u + g * 8u), q0b = *(const u32_u *)(p0 + 6u + g * 8u);
        Q8_4L_ONE_(d0, q0a, q0b, bf + b0 * 32u + g * 8u);
    }
    if (step_start == 0u) {
        for (u32 b0 = (nsteps << 3) + bi_l; b0 < nblocks; b0 += 8u) {
            const u8 * p0 = arow + (u64) b0 * 34u;
            u16 d0 = *(const u16_u *) p0;
            u32 q0a = *(const u32_u *)(p0 + 2u + g * 8u), q0b = *(const u32_u *)(p0 + 6u + g * 8u);
            Q8_4L_ONE_(d0, q0a, q0b, bf + b0 * 32u + g * 8u);
        }
    }
    #undef Q8_4L_ONE_
""")

    # --- Q4_0: 4 lanes/block (8 blocks = 256 elems/wave-step), 8 weights/lane, 4 steps in flight ---
    emit_mv_pair("q4_0", """
    const u32 nblocks = k >> 5;
    const u32 bi_l = lane >> 2;
    const u32 g = lane & 3u;
""", r"""
    const u32 nsteps = nblocks >> 3;
    u32 s = step_start;
    #define Q4_0_STEP(B) do { \
        const u8 * bp_ = arow + (u64)(B) * 18u; \
        float d_ = fp16_to_f32(*(const u16 *) bp_); \
        u16 q0_ = *(const u16 *)(bp_ + 2u + g * 4u); \
        u16 q1_ = *(const u16 *)(bp_ + 4u + g * 4u); \
        f32x4 blo_ = *(const f32x4 *)(bf + (B) * 32u + g * 4u); \
        f32x4 bhi_ = *(const f32x4 *)(bf + (B) * 32u + 16u + g * 4u); \
        float s_ = (float)((i32)(q0_ & 15u) - 8) * blo_[0] \
                 + (float)((i32)((q0_ >> 8) & 15u) - 8) * blo_[1] \
                 + (float)((i32)(q1_ & 15u) - 8) * blo_[2] \
                 + (float)((i32)((q1_ >> 8) & 15u) - 8) * blo_[3] \
                 + (float)((i32)((q0_ >> 4) & 15u) - 8) * bhi_[0] \
                 + (float)((i32)((q0_ >> 12) & 15u) - 8) * bhi_[1] \
                 + (float)((i32)((q1_ >> 4) & 15u) - 8) * bhi_[2] \
                 + (float)((i32)((q1_ >> 12) & 15u) - 8) * bhi_[3]; \
        acc += d_ * s_; \
    } while (0)
    for (; s + 3u * step_inc < nsteps; s += 4u * step_inc) {
        u32 b0 = (s + 0u * step_inc) * 8u + bi_l;
        u32 b1 = (s + 1u * step_inc) * 8u + bi_l;
        u32 b2 = (s + 2u * step_inc) * 8u + bi_l;
        u32 b3 = (s + 3u * step_inc) * 8u + bi_l;
        Q4_0_STEP(b0); Q4_0_STEP(b1); Q4_0_STEP(b2); Q4_0_STEP(b3);
    }
    for (; s < nsteps; s += step_inc) {
        Q4_0_STEP(s * 8u + bi_l);
    }
    if (step_start == 0u) {
        for (u32 b0 = (nsteps << 3) + bi_l; b0 < nblocks; b0 += 8u) {
            Q4_0_STEP(b0);
        }
    }
    #undef Q4_0_STEP
""")

    # --- Q4_1: 4 lanes/block (8 blocks/wave-step) ---
    emit_mv_pair("q4_1", """
    const u32 nblocks = k >> 5;
    const u32 bi_l = lane >> 2;
    const u32 g = lane & 3u;
""", r"""
    const u32 nsteps = nblocks >> 3;
    #define Q4_1_STEP(B) do { \
        const u8 * bp_ = arow + (u64)(B) * 20u; \
        float d_ = fp16_to_f32(*(const u16 *) bp_); \
        float m_ = fp16_to_f32(*(const u16 *)(bp_ + 2u)); \
        u32 q_ = load_u32(bp_ + 4u + g * 4u); \
        f32x4 blo_ = *(const f32x4 *)(bf + (B) * 32u + g * 4u); \
        f32x4 bhi_ = *(const f32x4 *)(bf + (B) * 32u + 16u + g * 4u); \
        float s_ = dot4_u8_f32x4_(q_ & 0x0f0f0f0fu, blo_) + dot4_u8_f32x4_((q_ >> 4) & 0x0f0f0f0fu, bhi_); \
        float bs_ = blo_[0] + blo_[1] + blo_[2] + blo_[3] + bhi_[0] + bhi_[1] + bhi_[2] + bhi_[3]; \
        acc += d_ * s_ + m_ * bs_; \
    } while (0)
    u32 s = step_start;
    for (; s + 3u * step_inc < nsteps; s += 4u * step_inc) {
        Q4_1_STEP((s + 0u * step_inc) * 8u + bi_l);
        Q4_1_STEP((s + 1u * step_inc) * 8u + bi_l);
        Q4_1_STEP((s + 2u * step_inc) * 8u + bi_l);
        Q4_1_STEP((s + 3u * step_inc) * 8u + bi_l);
    }
    for (; s < nsteps; s += step_inc) Q4_1_STEP(s * 8u + bi_l);
    if (step_start == 0u) for (u32 b0 = (nsteps << 3) + bi_l; b0 < nblocks; b0 += 8u) Q4_1_STEP(b0);
    #undef Q4_1_STEP
""")

    # --- Q5_0: 4 lanes/block (8 blocks/wave-step) ---
    emit_mv_pair("q5_0", """
    const u32 nblocks = k >> 5;
    const u32 bi_l = lane >> 2;
    const u32 g = lane & 3u;
""", r"""
    const u32 nsteps = nblocks >> 3;
    #define Q5_0_STEP(B) do { \
        const u8 * bp_ = arow + (u64)(B) * 22u; \
        float d_ = fp16_to_f32(*(const u16 *) bp_); \
        u32 qh_ = load_u32(bp_ + 2u); \
        u32 q_ = load_u32(bp_ + 6u + g * 4u); \
        f32x4 blo_ = *(const f32x4 *)(bf + (B) * 32u + g * 4u); \
        f32x4 bhi_ = *(const f32x4 *)(bf + (B) * 32u + 16u + g * 4u); \
        u32 sh_ = g * 4u; \
        float s_ = (float)((i32)((q_ & 15u) | (((qh_ >> (sh_ + 0u)) & 1u) << 4)) - 16) * blo_[0] \
                 + (float)((i32)(((q_ >> 8) & 15u) | (((qh_ >> (sh_ + 1u)) & 1u) << 4)) - 16) * blo_[1] \
                 + (float)((i32)(((q_ >> 16) & 15u) | (((qh_ >> (sh_ + 2u)) & 1u) << 4)) - 16) * blo_[2] \
                 + (float)((i32)(((q_ >> 24) & 15u) | (((qh_ >> (sh_ + 3u)) & 1u) << 4)) - 16) * blo_[3] \
                 + (float)((i32)(((q_ >> 4) & 15u) | (((qh_ >> (sh_ + 16u)) & 1u) << 4)) - 16) * bhi_[0] \
                 + (float)((i32)(((q_ >> 12) & 15u) | (((qh_ >> (sh_ + 17u)) & 1u) << 4)) - 16) * bhi_[1] \
                 + (float)((i32)(((q_ >> 20) & 15u) | (((qh_ >> (sh_ + 18u)) & 1u) << 4)) - 16) * bhi_[2] \
                 + (float)((i32)(((q_ >> 28) & 15u) | (((qh_ >> (sh_ + 19u)) & 1u) << 4)) - 16) * bhi_[3]; \
        acc += d_ * s_; \
    } while (0)
    u32 s = step_start;
    for (; s + 3u * step_inc < nsteps; s += 4u * step_inc) {
        Q5_0_STEP((s + 0u * step_inc) * 8u + bi_l);
        Q5_0_STEP((s + 1u * step_inc) * 8u + bi_l);
        Q5_0_STEP((s + 2u * step_inc) * 8u + bi_l);
        Q5_0_STEP((s + 3u * step_inc) * 8u + bi_l);
    }
    for (; s < nsteps; s += step_inc) Q5_0_STEP(s * 8u + bi_l);
    if (step_start == 0u) for (u32 b0 = (nsteps << 3) + bi_l; b0 < nblocks; b0 += 8u) Q5_0_STEP(b0);
    #undef Q5_0_STEP
""")

    # --- Q5_1: 4 lanes/block (8 blocks/wave-step) ---
    emit_mv_pair("q5_1", """
    const u32 nblocks = k >> 5;
    const u32 bi_l = lane >> 2;
    const u32 g = lane & 3u;
""", r"""
    const u32 nsteps = nblocks >> 3;
    #define Q5_1_STEP(B) do { \
        const u8 * bp_ = arow + (u64)(B) * 24u; \
        float d_ = fp16_to_f32(*(const u16 *) bp_); \
        float m_ = fp16_to_f32(*(const u16 *)(bp_ + 2u)); \
        u32 qh_ = load_u32(bp_ + 4u); \
        u32 q_ = load_u32(bp_ + 8u + g * 4u); \
        f32x4 blo_ = *(const f32x4 *)(bf + (B) * 32u + g * 4u); \
        f32x4 bhi_ = *(const f32x4 *)(bf + (B) * 32u + 16u + g * 4u); \
        u32 sh_ = g * 4u; \
        float s_ = (float)((q_ & 15u) | (((qh_ >> (sh_ + 0u)) & 1u) << 4)) * blo_[0] \
                 + (float)(((q_ >> 8) & 15u) | (((qh_ >> (sh_ + 1u)) & 1u) << 4)) * blo_[1] \
                 + (float)(((q_ >> 16) & 15u) | (((qh_ >> (sh_ + 2u)) & 1u) << 4)) * blo_[2] \
                 + (float)(((q_ >> 24) & 15u) | (((qh_ >> (sh_ + 3u)) & 1u) << 4)) * blo_[3] \
                 + (float)(((q_ >> 4) & 15u) | (((qh_ >> (sh_ + 16u)) & 1u) << 4)) * bhi_[0] \
                 + (float)(((q_ >> 12) & 15u) | (((qh_ >> (sh_ + 17u)) & 1u) << 4)) * bhi_[1] \
                 + (float)(((q_ >> 20) & 15u) | (((qh_ >> (sh_ + 18u)) & 1u) << 4)) * bhi_[2] \
                 + (float)(((q_ >> 28) & 15u) | (((qh_ >> (sh_ + 19u)) & 1u) << 4)) * bhi_[3]; \
        float bs_ = blo_[0] + blo_[1] + blo_[2] + blo_[3] + bhi_[0] + bhi_[1] + bhi_[2] + bhi_[3]; \
        acc += d_ * s_ + m_ * bs_; \
    } while (0)
    u32 s = step_start;
    for (; s + 3u * step_inc < nsteps; s += 4u * step_inc) {
        Q5_1_STEP((s + 0u * step_inc) * 8u + bi_l);
        Q5_1_STEP((s + 1u * step_inc) * 8u + bi_l);
        Q5_1_STEP((s + 2u * step_inc) * 8u + bi_l);
        Q5_1_STEP((s + 3u * step_inc) * 8u + bi_l);
    }
    for (; s < nsteps; s += step_inc) Q5_1_STEP(s * 8u + bi_l);
    if (step_start == 0u) for (u32 b0 = (nsteps << 3) + bi_l; b0 < nblocks; b0 += 8u) Q5_1_STEP(b0);
    #undef Q5_1_STEP
""")

    # --- IQ4_NL: 4 lanes/block, ds_bpermute float LUT + 4x pipelined loads ---
    emit_mv_pair("iq4_nl", """
    const u32 nblocks = k >> 5;
    const u32 bi_l = lane >> 2;
    const u32 g = lane & 3u;
    union { float f; u32 u; } lut_v;
    lut_v.f = (float) iq4nl_val(lane & 15u);
    const u32 lut_u = lut_v.u;
""", r"""
    const u32 nsteps = nblocks >> 3;
    #define IQ4NL_DOT_(D_, Q_, BLO_, BHI_) (fp16_to_f32(D_) * ( \
        lut16_bpermute_(lut_u, (Q_) & 15u) * (BLO_)[0] + lut16_bpermute_(lut_u, ((Q_) >> 8) & 15u) * (BLO_)[1] + \
        lut16_bpermute_(lut_u, ((Q_) >> 16) & 15u) * (BLO_)[2] + lut16_bpermute_(lut_u, ((Q_) >> 24) & 15u) * (BLO_)[3] + \
        lut16_bpermute_(lut_u, ((Q_) >> 4) & 15u) * (BHI_)[0] + lut16_bpermute_(lut_u, ((Q_) >> 12) & 15u) * (BHI_)[1] + \
        lut16_bpermute_(lut_u, ((Q_) >> 20) & 15u) * (BHI_)[2] + lut16_bpermute_(lut_u, ((Q_) >> 28) & 15u) * (BHI_)[3]))
    u32 s = step_start;
    for (; s + 3u * step_inc < nsteps; s += 4u * step_inc) {
        u32 b0 = (s + 0u * step_inc) * 8u + bi_l;
        u32 b1 = (s + 1u * step_inc) * 8u + bi_l;
        u32 b2 = (s + 2u * step_inc) * 8u + bi_l;
        u32 b3 = (s + 3u * step_inc) * 8u + bi_l;
        const u8 * p0 = arow + (u64)b0 * 18u, * p1 = arow + (u64)b1 * 18u;
        const u8 * p2 = arow + (u64)b2 * 18u, * p3 = arow + (u64)b3 * 18u;
        u16 d0 = *(const u16_u *)p0, d1 = *(const u16_u *)p1, d2 = *(const u16_u *)p2, d3 = *(const u16_u *)p3;
        u32 q0 = *(const u32_u *)(p0 + 2u + g * 4u), q1 = *(const u32_u *)(p1 + 2u + g * 4u);
        u32 q2 = *(const u32_u *)(p2 + 2u + g * 4u), q3 = *(const u32_u *)(p3 + 2u + g * 4u);
        f32x4 l0 = *(const f32x4 *)(bf + b0 * 32u + g * 4u), h0 = *(const f32x4 *)(bf + b0 * 32u + 16u + g * 4u);
        f32x4 l1 = *(const f32x4 *)(bf + b1 * 32u + g * 4u), h1 = *(const f32x4 *)(bf + b1 * 32u + 16u + g * 4u);
        f32x4 l2 = *(const f32x4 *)(bf + b2 * 32u + g * 4u), h2 = *(const f32x4 *)(bf + b2 * 32u + 16u + g * 4u);
        f32x4 l3 = *(const f32x4 *)(bf + b3 * 32u + g * 4u), h3 = *(const f32x4 *)(bf + b3 * 32u + 16u + g * 4u);
        acc += IQ4NL_DOT_(d0, q0, l0, h0) + IQ4NL_DOT_(d1, q1, l1, h1)
             + IQ4NL_DOT_(d2, q2, l2, h2) + IQ4NL_DOT_(d3, q3, l3, h3);
    }
    for (; s < nsteps; s += step_inc) {
        u32 b0 = s * 8u + bi_l;
        const u8 * p0 = arow + (u64)b0 * 18u;
        u16 d0 = *(const u16_u *)p0;
        u32 q0 = *(const u32_u *)(p0 + 2u + g * 4u);
        f32x4 l0 = *(const f32x4 *)(bf + b0 * 32u + g * 4u), h0 = *(const f32x4 *)(bf + b0 * 32u + 16u + g * 4u);
        acc += IQ4NL_DOT_(d0, q0, l0, h0);
    }
    #undef IQ4NL_DOT_
    if (step_start == 0u) {
        for (u32 b0 = (nsteps << 3) + bi_l; b0 < nblocks; b0 += 8u) {
            const u8 * bp_ = arow + (u64)b0 * 18u;
            float d_ = fp16_to_f32(*(const u16_u *) bp_);
            u32 q_ = load_u32(bp_ + 2u + g * 4u);
            f32x4 blo_ = *(const f32x4 *)(bf + b0 * 32u + g * 4u);
            f32x4 bhi_ = *(const f32x4 *)(bf + b0 * 32u + 16u + g * 4u);
            float s_ = (float)iq4nl_val(q_ & 15u) * blo_[0] + (float)iq4nl_val((q_ >> 8) & 15u) * blo_[1]
                     + (float)iq4nl_val((q_ >> 16) & 15u) * blo_[2] + (float)iq4nl_val((q_ >> 24) & 15u) * blo_[3]
                     + (float)iq4nl_val((q_ >> 4) & 15u) * bhi_[0] + (float)iq4nl_val((q_ >> 12) & 15u) * bhi_[1]
                     + (float)iq4nl_val((q_ >> 20) & 15u) * bhi_[2] + (float)iq4nl_val((q_ >> 28) & 15u) * bhi_[3];
            acc += d_ * s_;
        }
    }
""")

    # --- MXFP4: 4 lanes/block, ds_bpermute float LUT + 4x pipelined loads ---
    emit_mv_pair("mxfp4", """
    const u32 nblocks = k >> 5;
    const u32 bi_l = lane >> 2;
    const u32 g = lane & 3u;
    union { float f; u32 u; } lut_v;
    lut_v.f = (float) fp4_val(lane & 15u);
    const u32 lut_u = lut_v.u;
""", r"""
    const u32 nsteps = nblocks >> 3;
    #define MXFP4_DOT_(E_, Q_, BLO_, BHI_) (e8m0_half(E_) * ( \
        lut16_bpermute_(lut_u, (Q_) & 15u) * (BLO_)[0] + lut16_bpermute_(lut_u, ((Q_) >> 8) & 15u) * (BLO_)[1] + \
        lut16_bpermute_(lut_u, ((Q_) >> 16) & 15u) * (BLO_)[2] + lut16_bpermute_(lut_u, ((Q_) >> 24) & 15u) * (BLO_)[3] + \
        lut16_bpermute_(lut_u, ((Q_) >> 4) & 15u) * (BHI_)[0] + lut16_bpermute_(lut_u, ((Q_) >> 12) & 15u) * (BHI_)[1] + \
        lut16_bpermute_(lut_u, ((Q_) >> 20) & 15u) * (BHI_)[2] + lut16_bpermute_(lut_u, ((Q_) >> 28) & 15u) * (BHI_)[3]))
    u32 s = step_start;
    for (; s + 3u * step_inc < nsteps; s += 4u * step_inc) {
        u32 b0 = (s + 0u * step_inc) * 8u + bi_l;
        u32 b1 = (s + 1u * step_inc) * 8u + bi_l;
        u32 b2 = (s + 2u * step_inc) * 8u + bi_l;
        u32 b3 = (s + 3u * step_inc) * 8u + bi_l;
        const u8 * p0 = arow + (u64)b0 * 17u, * p1 = arow + (u64)b1 * 17u;
        const u8 * p2 = arow + (u64)b2 * 17u, * p3 = arow + (u64)b3 * 17u;
        u8 e0 = p0[0], e1 = p1[0], e2 = p2[0], e3 = p3[0];
        u32 q0 = *(const u32_u *)(p0 + 1u + g * 4u), q1 = *(const u32_u *)(p1 + 1u + g * 4u);
        u32 q2 = *(const u32_u *)(p2 + 1u + g * 4u), q3 = *(const u32_u *)(p3 + 1u + g * 4u);
        f32x4 l0 = *(const f32x4 *)(bf + b0 * 32u + g * 4u), h0 = *(const f32x4 *)(bf + b0 * 32u + 16u + g * 4u);
        f32x4 l1 = *(const f32x4 *)(bf + b1 * 32u + g * 4u), h1 = *(const f32x4 *)(bf + b1 * 32u + 16u + g * 4u);
        f32x4 l2 = *(const f32x4 *)(bf + b2 * 32u + g * 4u), h2 = *(const f32x4 *)(bf + b2 * 32u + 16u + g * 4u);
        f32x4 l3 = *(const f32x4 *)(bf + b3 * 32u + g * 4u), h3 = *(const f32x4 *)(bf + b3 * 32u + 16u + g * 4u);
        acc += MXFP4_DOT_(e0, q0, l0, h0) + MXFP4_DOT_(e1, q1, l1, h1)
             + MXFP4_DOT_(e2, q2, l2, h2) + MXFP4_DOT_(e3, q3, l3, h3);
    }
    for (; s < nsteps; s += step_inc) {
        u32 b0 = s * 8u + bi_l;
        const u8 * p0 = arow + (u64)b0 * 17u;
        u8 e0 = p0[0];
        u32 q0 = *(const u32_u *)(p0 + 1u + g * 4u);
        f32x4 l0 = *(const f32x4 *)(bf + b0 * 32u + g * 4u), h0 = *(const f32x4 *)(bf + b0 * 32u + 16u + g * 4u);
        acc += MXFP4_DOT_(e0, q0, l0, h0);
    }
    #undef MXFP4_DOT_
    if (step_start == 0u) {
        for (u32 b0 = (nsteps << 3) + bi_l; b0 < nblocks; b0 += 8u) {
            const u8 * bp_ = arow + (u64)b0 * 17u;
            float d_ = e8m0_half(bp_[0]);
            u32 q_ = load_u32(bp_ + 1u + g * 4u);
            f32x4 blo_ = *(const f32x4 *)(bf + b0 * 32u + g * 4u);
            f32x4 bhi_ = *(const f32x4 *)(bf + b0 * 32u + 16u + g * 4u);
            float s_ = (float)fp4_val(q_ & 15u) * blo_[0] + (float)fp4_val((q_ >> 8) & 15u) * blo_[1]
                     + (float)fp4_val((q_ >> 16) & 15u) * blo_[2] + (float)fp4_val((q_ >> 24) & 15u) * blo_[3]
                     + (float)fp4_val((q_ >> 4) & 15u) * bhi_[0] + (float)fp4_val((q_ >> 12) & 15u) * bhi_[1]
                     + (float)fp4_val((q_ >> 20) & 15u) * bhi_[2] + (float)fp4_val((q_ >> 28) & 15u) * bhi_[3];
            acc += d_ * s_;
        }
    }
""")

    # --- Q4_K: 8 lanes/superblock (4 superblocks = 576B/step, global_load_b128, low VGPR ~48 in SK, linear!) ---
    q4k_8l_macro = r"""
    #define Q4K_8L_COMP_(H_, Q_, BP_) do { \
        u32 sc0_, m0_, sc1_, m1_; \
        if (chunk < 2u) { \
            sc0_ = ((H_)[1] >> sc_sh) & 63u; sc1_ = ((H_)[1] >> (sc_sh + 8u)) & 63u; \
            m0_  = ((H_)[2] >> sc_sh) & 63u; m1_  = ((H_)[2] >> (sc_sh + 8u)) & 63u; \
        } else { \
            u32 bh_ = (H_)[3] >> sc_sh, bs_ = (H_)[1] >> sc_sh, bm_ = (H_)[2] >> sc_sh; \
            sc0_ = (bh_ & 15u) | ((bs_ >> 2) & 48u); \
            m0_  = ((bh_ >> 4) & 15u) | ((bm_ >> 2) & 48u); \
            sc1_ = ((bh_ >> 8) & 15u) | ((bs_ >> 10) & 48u); \
            m1_  = ((bh_ >> 12) & 15u) | ((bm_ >> 10) & 48u); \
        } \
        float d_ = fp16_to_f32((u16)(H_)[0]); \
        float dm_ = fp16_to_f32((u16)((H_)[0] >> 16)); \
        float slo_ = 0.0f, shi_ = 0.0f, blo_s_ = 0.0f, bhi_s_ = 0.0f; \
        const float * bbase_ = (BP_); \
        _Pragma("unroll") \
        for (u32 w_ = 0u; w_ < 4u; ++w_) { \
            f32x4 bl_ = *(const f32x4 *)(bbase_ + w_ * 4u); \
            f32x4 bh_ = *(const f32x4 *)(bbase_ + 32u + w_ * 4u); \
            u32 qw_ = (Q_)[w_]; \
            slo_ += dot4_u8_f32x4_(qw_ & 0x0f0f0f0fu, bl_); \
            shi_ += dot4_u8_f32x4_((qw_ >> 4) & 0x0f0f0f0fu, bh_); \
            blo_s_ += bl_[0] + bl_[1] + bl_[2] + bl_[3]; \
            bhi_s_ += bh_[0] + bh_[1] + bh_[2] + bh_[3]; \
        } \
        acc += d_ * ((float)sc0_ * slo_ + (float)sc1_ * shi_) \
             - dm_ * ((float)m0_ * blo_s_ + (float)m1_ * bhi_s_); \
    } while (0)
"""
    emit_mv_pair("q4_k", """
    const u32 nblocks = k >> 8;
    const u32 nsteps = nblocks >> 2;
    const u32 sb = lane >> 3;
    const u32 g = lane & 7u;
    const u32 chunk = g >> 1;
    const u32 half = g & 1u;
    const u32 sc_sh = (chunk & 1u) * 16u;
    const u32 q_off = 16u + chunk * 32u + half * 16u;
    const u32 b_off = chunk * 64u + half * 16u;
""", q4k_8l_macro + r"""
    u32 s = step_start;
    for (; s + step_inc < nsteps; s += 2u * step_inc) {
        u32 i0 = s * 4u + sb, i1 = (s + step_inc) * 4u + sb;
        const u8 * p0 = arow + (u64)i0 * 144u, * p1 = arow + (u64)i1 * 144u;
        u32x4 h0 = *(const u32x4_u *)p0, h1 = *(const u32x4_u *)p1;
        u32x4 q0 = *(const u32x4_u *)(p0 + q_off), q1 = *(const u32x4_u *)(p1 + q_off);
        Q4K_8L_COMP_(h0, q0, bf + i0 * 256u + b_off);
        Q4K_8L_COMP_(h1, q1, bf + i1 * 256u + b_off);
    }
    for (; s < nsteps; s += step_inc) {
        u32 i0 = s * 4u + sb;
        const u8 * p0 = arow + (u64)i0 * 144u;
        u32x4 h0 = *(const u32x4_u *)p0;
        u32x4 q0 = *(const u32x4_u *)(p0 + q_off);
        Q4K_8L_COMP_(h0, q0, bf + i0 * 256u + b_off);
    }
    if (step_start == 0u) {
        u32 i0 = (nsteps << 2) + sb;
        if (i0 < nblocks) {
            const u8 * p0 = arow + (u64)i0 * 144u;
            u32x4 h0 = *(const u32x4_u *)p0;
            u32x4 q0 = *(const u32x4_u *)(p0 + q_off);
            Q4K_8L_COMP_(h0, q0, bf + i0 * 256u + b_off);
        }
    }
    #undef Q4K_8L_COMP_
""", q4k_8l_macro + r"""
    for (u32 s = step_start; s < nsteps; s += step_inc) {
        u32 i0 = s * 4u + sb;
        const u8 * p0 = arow + (u64)i0 * 144u;
        u32x4 h0 = *(const u32x4_u *)p0;
        u32x4 q0 = *(const u32x4_u *)(p0 + q_off);
        Q4K_8L_COMP_(h0, q0, bf + i0 * 256u + b_off);
    }
    if (step_start == 0u) {
        u32 i0 = (nsteps << 2) + sb;
        if (i0 < nblocks) {
            const u8 * p0 = arow + (u64)i0 * 144u;
            u32x4 h0 = *(const u32x4_u *)p0;
            u32x4 q0 = *(const u32x4_u *)(p0 + q_off);
            Q4K_8L_COMP_(h0, q0, bf + i0 * 256u + b_off);
        }
    }
    #undef Q4K_8L_COMP_
""")

    # --- Q5_K: 8 lanes/superblock (4 superblocks = 704B/step, global_load_b128, low VGPR ~54 in SK, linear!) ---
    q5k_8l_macro = r"""
    #define Q5K_8L_COMP_(H_, Q_, QH_, BP_) do { \
        u32 sc0_, m0_, sc1_, m1_; \
        if (chunk < 2u) { \
            sc0_ = ((H_)[1] >> sc_sh) & 63u; sc1_ = ((H_)[1] >> (sc_sh + 8u)) & 63u; \
            m0_  = ((H_)[2] >> sc_sh) & 63u; m1_  = ((H_)[2] >> (sc_sh + 8u)) & 63u; \
        } else { \
            u32 bh_ = (H_)[3] >> sc_sh, bs_ = (H_)[1] >> sc_sh, bm_ = (H_)[2] >> sc_sh; \
            sc0_ = (bh_ & 15u) | ((bs_ >> 2) & 48u); \
            m0_  = ((bh_ >> 4) & 15u) | ((bm_ >> 2) & 48u); \
            sc1_ = ((bh_ >> 8) & 15u) | ((bs_ >> 10) & 48u); \
            m1_  = ((bh_ >> 12) & 15u) | ((bm_ >> 10) & 48u); \
        } \
        float d_ = fp16_to_f32((u16)(H_)[0]); \
        float dm_ = fp16_to_f32((u16)((H_)[0] >> 16)); \
        float slo_ = 0.0f, shi_ = 0.0f, blo_s_ = 0.0f, bhi_s_ = 0.0f; \
        const float * bbase_ = (BP_); \
        _Pragma("unroll") \
        for (u32 w_ = 0u; w_ < 4u; ++w_) { \
            f32x4 bl_ = *(const f32x4 *)(bbase_ + w_ * 4u); \
            f32x4 bh_ = *(const f32x4 *)(bbase_ + 32u + w_ * 4u); \
            u32 qw_ = (Q_)[w_], hw_ = (QH_)[w_]; \
            u32 qlo_ = (qw_ & 0x0f0f0f0fu) | (((hw_ >> sh1) & 0x01010101u) << 4); \
            u32 qhi_ = ((qw_ >> 4) & 0x0f0f0f0fu) | (((hw_ >> (sh1 + 1u)) & 0x01010101u) << 4); \
            slo_ += dot4_u8_f32x4_(qlo_, bl_); \
            shi_ += dot4_u8_f32x4_(qhi_, bh_); \
            blo_s_ += bl_[0] + bl_[1] + bl_[2] + bl_[3]; \
            bhi_s_ += bh_[0] + bh_[1] + bh_[2] + bh_[3]; \
        } \
        acc += d_ * ((float)sc0_ * slo_ + (float)sc1_ * shi_) \
             - dm_ * ((float)m0_ * blo_s_ + (float)m1_ * bhi_s_); \
    } while (0)
"""
    emit_mv_pair("q5_k", """
    const u32 nblocks = k >> 8;
    const u32 nsteps = nblocks >> 2;
    const u32 sb = lane >> 3;
    const u32 g = lane & 7u;
    const u32 chunk = g >> 1;
    const u32 half = g & 1u;
    const u32 sh1 = 2u * chunk;
    const u32 sc_sh = (chunk & 1u) * 16u;
    const u32 q_off = 48u + chunk * 32u + half * 16u;
    const u32 qh_off = 16u + half * 16u;
    const u32 b_off = chunk * 64u + half * 16u;
""", q5k_8l_macro + r"""
    u32 s = step_start;
    for (; s + step_inc < nsteps; s += 2u * step_inc) {
        u32 i0 = s * 4u + sb, i1 = (s + step_inc) * 4u + sb;
        const u8 * p0 = arow + (u64)i0 * 176u, * p1 = arow + (u64)i1 * 176u;
        u32x4 h0 = *(const u32x4_u *)p0, h1 = *(const u32x4_u *)p1;
        u32x4 q0 = *(const u32x4_u *)(p0 + q_off), q1 = *(const u32x4_u *)(p1 + q_off);
        u32x4 u0 = *(const u32x4_u *)(p0 + qh_off), u1 = *(const u32x4_u *)(p1 + qh_off);
        Q5K_8L_COMP_(h0, q0, u0, bf + i0 * 256u + b_off);
        Q5K_8L_COMP_(h1, q1, u1, bf + i1 * 256u + b_off);
    }
    for (; s < nsteps; s += step_inc) {
        u32 i0 = s * 4u + sb;
        const u8 * p0 = arow + (u64)i0 * 176u;
        u32x4 h0 = *(const u32x4_u *)p0;
        u32x4 q0 = *(const u32x4_u *)(p0 + q_off);
        u32x4 u0 = *(const u32x4_u *)(p0 + qh_off);
        Q5K_8L_COMP_(h0, q0, u0, bf + i0 * 256u + b_off);
    }
    if (step_start == 0u) {
        u32 i0 = (nsteps << 2) + sb;
        if (i0 < nblocks) {
            const u8 * p0 = arow + (u64)i0 * 176u;
            u32x4 h0 = *(const u32x4_u *)p0;
            u32x4 q0 = *(const u32x4_u *)(p0 + q_off);
            u32x4 u0 = *(const u32x4_u *)(p0 + qh_off);
            Q5K_8L_COMP_(h0, q0, u0, bf + i0 * 256u + b_off);
        }
    }
    #undef Q5K_8L_COMP_
""", q5k_8l_macro + r"""
    for (u32 s = step_start; s < nsteps; s += step_inc) {
        u32 i0 = s * 4u + sb;
        const u8 * p0 = arow + (u64)i0 * 176u;
        u32x4 h0 = *(const u32x4_u *)p0;
        u32x4 q0 = *(const u32x4_u *)(p0 + q_off);
        u32x4 u0 = *(const u32x4_u *)(p0 + qh_off);
        Q5K_8L_COMP_(h0, q0, u0, bf + i0 * 256u + b_off);
    }
    if (step_start == 0u) {
        u32 i0 = (nsteps << 2) + sb;
        if (i0 < nblocks) {
            const u8 * p0 = arow + (u64)i0 * 176u;
            u32x4 h0 = *(const u32x4_u *)p0;
            u32x4 q0 = *(const u32x4_u *)(p0 + q_off);
            u32x4 u0 = *(const u32x4_u *)(p0 + qh_off);
            Q5K_8L_COMP_(h0, q0, u0, bf + i0 * 256u + b_off);
        }
    }
    #undef Q5K_8L_COMP_
""")

    # --- Q6_K: 8 lanes/superblock (4 superblocks = 840B/step, global_load_b128, low VGPR ~52 in SK, linear!) ---
    q6k_8l_macro = r"""
    #define Q6K_8L_COMP_(D_, SC0_, SC1_, QL_, QH_, BP_) do { \
        float d_ = fp16_to_f32(D_); \
        float sc0f_ = (float)(i8)((SC0_) >> sc_sh); \
        float sc1f_ = (float)(i8)((SC1_) >> sc_sh); \
        float slo_ = 0.0f, shi_ = 0.0f, blo_s_ = 0.0f, bhi_s_ = 0.0f; \
        const float * bbase_ = (BP_); \
        _Pragma("unroll") \
        for (u32 w_ = 0u; w_ < 4u; ++w_) { \
            f32x4 bl_ = *(const f32x4 *)(bbase_ + w_ * 4u); \
            f32x4 bh_ = *(const f32x4 *)(bbase_ + 64u + w_ * 4u); \
            u32 qs_ = (QH_)[w_] >> qh_sh; \
            u32 qw_ = (QL_)[w_]; \
            u32 qlo_ = (qw_ & 0x0f0f0f0fu) | ((qs_ & 0x03030303u) << 4); \
            u32 qhi_ = ((qw_ >> 4) & 0x0f0f0f0fu) | (qs_ & 0x30303030u); \
            slo_ += dot4_u8_f32x4_(qlo_, bl_); \
            shi_ += dot4_u8_f32x4_(qhi_, bh_); \
            blo_s_ += bl_[0] + bl_[1] + bl_[2] + bl_[3]; \
            bhi_s_ += bh_[0] + bh_[1] + bh_[2] + bh_[3]; \
        } \
        acc += d_ * (sc0f_ * (slo_ - 32.0f * blo_s_) + sc1f_ * (shi_ - 32.0f * bhi_s_)); \
    } while (0)
"""
    emit_mv_pair("q6_k", """
    const u32 nblocks = k >> 8;
    const u32 nsteps = nblocks >> 2;
    const u32 sb = lane >> 3;
    const u32 g = lane & 7u;
    const u32 h = g >> 2;
    const u32 grp = (g >> 1) & 1u;
    const u32 is = g & 1u;
    const u32 ql_off = h * 64u + grp * 32u + is * 16u;
    const u32 qh_off = 128u + h * 32u + is * 16u;
    const u32 sc_off = 192u + h * 8u;
    const u32 sc_sh = (is + grp * 2u) * 8u;
    const u32 qh_sh = grp * 2u;
    const u32 b_off = h * 128u + grp * 32u + is * 16u;
""", q6k_8l_macro + r"""
    u32 s = step_start;
    for (; s + step_inc < nsteps; s += 2u * step_inc) {
        u32 i0 = s * 4u + sb, i1 = (s + step_inc) * 4u + sb;
        const u8 * p0 = arow + (u64)i0 * 210u, * p1 = arow + (u64)i1 * 210u;
        u16 d0 = *(const u16_u *)(p0 + 208u), d1 = *(const u16_u *)(p1 + 208u);
        u32 sc0a = *(const u32_u *)(p0 + sc_off), sc0b = *(const u32_u *)(p0 + sc_off + 4u);
        u32 sc1a = *(const u32_u *)(p1 + sc_off), sc1b = *(const u32_u *)(p1 + sc_off + 4u);
        u32x4 ql0 = *(const u32x4_u *)(p0 + ql_off), ql1 = *(const u32x4_u *)(p1 + ql_off);
        u32x4 qh0 = *(const u32x4_u *)(p0 + qh_off), qh1 = *(const u32x4_u *)(p1 + qh_off);
        Q6K_8L_COMP_(d0, sc0a, sc0b, ql0, qh0, bf + i0 * 256u + b_off);
        Q6K_8L_COMP_(d1, sc1a, sc1b, ql1, qh1, bf + i1 * 256u + b_off);
    }
    for (; s < nsteps; s += step_inc) {
        u32 i0 = s * 4u + sb;
        const u8 * p0 = arow + (u64)i0 * 210u;
        u16 d0 = *(const u16_u *)(p0 + 208u);
        u32 sc0a = *(const u32_u *)(p0 + sc_off), sc0b = *(const u32_u *)(p0 + sc_off + 4u);
        u32x4 ql0 = *(const u32x4_u *)(p0 + ql_off);
        u32x4 qh0 = *(const u32x4_u *)(p0 + qh_off);
        Q6K_8L_COMP_(d0, sc0a, sc0b, ql0, qh0, bf + i0 * 256u + b_off);
    }
    if (step_start == 0u) {
        u32 i0 = (nsteps << 2) + sb;
        if (i0 < nblocks) {
            const u8 * p0 = arow + (u64)i0 * 210u;
            u16 d0 = *(const u16_u *)(p0 + 208u);
            u32 sc0a = *(const u32_u *)(p0 + sc_off), sc0b = *(const u32_u *)(p0 + sc_off + 4u);
            u32x4 ql0 = *(const u32x4_u *)(p0 + ql_off);
            u32x4 qh0 = *(const u32x4_u *)(p0 + qh_off);
            Q6K_8L_COMP_(d0, sc0a, sc0b, ql0, qh0, bf + i0 * 256u + b_off);
        }
    }
    #undef Q6K_8L_COMP_
""", q6k_8l_macro + r"""
    for (u32 s = step_start; s < nsteps; s += step_inc) {
        u32 i0 = s * 4u + sb;
        const u8 * p0 = arow + (u64)i0 * 210u;
        u16 d0 = *(const u16_u *)(p0 + 208u);
        u32 sc0a = *(const u32_u *)(p0 + sc_off), sc0b = *(const u32_u *)(p0 + sc_off + 4u);
        u32x4 ql0 = *(const u32x4_u *)(p0 + ql_off);
        u32x4 qh0 = *(const u32x4_u *)(p0 + qh_off);
        Q6K_8L_COMP_(d0, sc0a, sc0b, ql0, qh0, bf + i0 * 256u + b_off);
    }
    if (step_start == 0u) {
        u32 i0 = (nsteps << 2) + sb;
        if (i0 < nblocks) {
            const u8 * p0 = arow + (u64)i0 * 210u;
            u16 d0 = *(const u16_u *)(p0 + 208u);
            u32 sc0a = *(const u32_u *)(p0 + sc_off), sc0b = *(const u32_u *)(p0 + sc_off + 4u);
            u32x4 ql0 = *(const u32x4_u *)(p0 + ql_off);
            u32x4 qh0 = *(const u32x4_u *)(p0 + qh_off);
            Q6K_8L_COMP_(d0, sc0a, sc0b, ql0, qh0, bf + i0 * 256u + b_off);
        }
    }
    #undef Q6K_8L_COMP_
""")

    # --- IQ4_XS: 32 lanes/superblock, ds_bpermute float LUT + 4x pipelined loads + linear ---
    emit_mv_pair("iq4_xs", """
    const u32 nblocks = k >> 8;
    const u32 ib = lane >> 2;
    const u32 g = lane & 3u;
    const u32 q_off = 8u + ib * 16u + g * 4u;
    const u32 b_off = ib * 32u + g * 4u;
    const u32 ls_sh = 4u * ib;
    const u32 hs_sh = 2u * ib;
    union { float f; u32 u; } lut_v;
    lut_v.f = (float) iq4nl_val(lane & 15u);
    const u32 lut_u = lut_v.u;
""", r"""
    #define IQ4XS_COMP_(H0_, H1_, Q_, BLO_, BHI_) do { \
        float d_ = fp16_to_f32((u16)(H0_)); \
        u32 sh_ = (H0_) >> 16; \
        u32 ls_ = (((H1_) >> ls_sh) & 15u) | (((sh_ >> hs_sh) & 3u) << 4); \
        float dl_ = d_ * (float)((i32) ls_ - 32); \
        float s_ = lut16_bpermute_(lut_u, (Q_) & 15u) * (BLO_)[0] + lut16_bpermute_(lut_u, ((Q_) >> 8) & 15u) * (BLO_)[1] \
                 + lut16_bpermute_(lut_u, ((Q_) >> 16) & 15u) * (BLO_)[2] + lut16_bpermute_(lut_u, ((Q_) >> 24) & 15u) * (BLO_)[3] \
                 + lut16_bpermute_(lut_u, ((Q_) >> 4) & 15u) * (BHI_)[0] + lut16_bpermute_(lut_u, ((Q_) >> 12) & 15u) * (BHI_)[1] \
                 + lut16_bpermute_(lut_u, ((Q_) >> 20) & 15u) * (BHI_)[2] + lut16_bpermute_(lut_u, ((Q_) >> 28) & 15u) * (BHI_)[3]; \
        acc += dl_ * s_; \
    } while (0)
    u32 bi = step_start;
    for (; bi + 3u * step_inc < nblocks; bi += 4u * step_inc) {
        u32 i0 = bi, i1 = bi + step_inc, i2 = bi + 2u * step_inc, i3 = bi + 3u * step_inc;
        const u8 * p0 = arow + (u64)i0 * 136u, * p1 = arow + (u64)i1 * 136u;
        const u8 * p2 = arow + (u64)i2 * 136u, * p3 = arow + (u64)i3 * 136u;
        u32 h0a = *(const u32_u *)p0, h0b = *(const u32_u *)(p0 + 4u);
        u32 h1a = *(const u32_u *)p1, h1b = *(const u32_u *)(p1 + 4u);
        u32 h2a = *(const u32_u *)p2, h2b = *(const u32_u *)(p2 + 4u);
        u32 h3a = *(const u32_u *)p3, h3b = *(const u32_u *)(p3 + 4u);
        u32 q0 = *(const u32_u *)(p0 + q_off), q1 = *(const u32_u *)(p1 + q_off);
        u32 q2 = *(const u32_u *)(p2 + q_off), q3 = *(const u32_u *)(p3 + q_off);
        f32x4 l0 = *(const f32x4 *)(bf + i0 * 256u + b_off), r0 = *(const f32x4 *)(bf + i0 * 256u + b_off + 16u);
        f32x4 l1 = *(const f32x4 *)(bf + i1 * 256u + b_off), r1 = *(const f32x4 *)(bf + i1 * 256u + b_off + 16u);
        f32x4 l2 = *(const f32x4 *)(bf + i2 * 256u + b_off), r2 = *(const f32x4 *)(bf + i2 * 256u + b_off + 16u);
        f32x4 l3 = *(const f32x4 *)(bf + i3 * 256u + b_off), r3 = *(const f32x4 *)(bf + i3 * 256u + b_off + 16u);
        IQ4XS_COMP_(h0a, h0b, q0, l0, r0);
        IQ4XS_COMP_(h1a, h1b, q1, l1, r1);
        IQ4XS_COMP_(h2a, h2b, q2, l2, r2);
        IQ4XS_COMP_(h3a, h3b, q3, l3, r3);
    }
    for (; bi < nblocks; bi += step_inc) {
        u32 i0 = bi;
        const u8 * p0 = arow + (u64)i0 * 136u;
        u32 h0a = *(const u32_u *)p0, h0b = *(const u32_u *)(p0 + 4u);
        u32 q0 = *(const u32_u *)(p0 + q_off);
        f32x4 l0 = *(const f32x4 *)(bf + i0 * 256u + b_off), r0 = *(const f32x4 *)(bf + i0 * 256u + b_off + 16u);
        IQ4XS_COMP_(h0a, h0b, q0, l0, r0);
    }
    #undef IQ4XS_COMP_
""")


    mv2_params = ["const u8 * a", "const u8 * b", "u8 * c", "const float * add_p",
                  "u32 n", "u32 k", "u64 a_nb1", "u64 c_nb0"]
    out.append(emit_kernel("k_mv2_bf16", mv2_params, r"""
    const u32 lane = LID_X() & 31u;
    const u32 wid = LID_X() >> 5;
    const u32 r0 = uni_u32_((WG_X() * 4u + wid) * 2u);
    if (r0 >= n) return;
    const u32 r1 = r0 + 1u;
    const bool has1 = (r1 < n);
    const u8 * a0 = a + (u64) r0 * a_nb1;
    const u8 * a1 = has1 ? (a + (u64) r1 * a_nb1) : a0;
    const float * bf = (const float *) b;
    const u32x4 * av0 = (const u32x4 *) a0;
    const u32x4 * av1 = (const u32x4 *) a1;
    const f32x4 * bv = (const f32x4 *) bf;
    const u32 nsteps = k >> 8;
    float acc0 = 0.0f, acc1 = 0.0f;
    u32 s = 0u;
    for (; s + 1u < nsteps; s += 2u) {
        u32 i0 = s * 32u + lane, i1 = (s + 1u) * 32u + lane;
        u32x4 w00 = av0[i0], w01 = av0[i1];
        u32x4 w10 = av1[i0], w11 = av1[i1];
        f32x4 b0a = bv[i0*2u], b0b = bv[i0*2u+1u];
        f32x4 b1a = bv[i1*2u], b1b = bv[i1*2u+1u];
        acc0 += bf16_to_f32((u16)w00[0])*b0a[0] + bf16_to_f32((u16)(w00[0]>>16))*b0a[1]
              + bf16_to_f32((u16)w00[1])*b0a[2] + bf16_to_f32((u16)(w00[1]>>16))*b0a[3]
              + bf16_to_f32((u16)w00[2])*b0b[0] + bf16_to_f32((u16)(w00[2]>>16))*b0b[1]
              + bf16_to_f32((u16)w00[3])*b0b[2] + bf16_to_f32((u16)(w00[3]>>16))*b0b[3];
        acc1 += bf16_to_f32((u16)w10[0])*b0a[0] + bf16_to_f32((u16)(w10[0]>>16))*b0a[1]
              + bf16_to_f32((u16)w10[1])*b0a[2] + bf16_to_f32((u16)(w10[1]>>16))*b0a[3]
              + bf16_to_f32((u16)w10[2])*b0b[0] + bf16_to_f32((u16)(w10[2]>>16))*b0b[1]
              + bf16_to_f32((u16)w10[3])*b0b[2] + bf16_to_f32((u16)(w10[3]>>16))*b0b[3];
        acc0 += bf16_to_f32((u16)w01[0])*b1a[0] + bf16_to_f32((u16)(w01[0]>>16))*b1a[1]
              + bf16_to_f32((u16)w01[1])*b1a[2] + bf16_to_f32((u16)(w01[1]>>16))*b1a[3]
              + bf16_to_f32((u16)w01[2])*b1b[0] + bf16_to_f32((u16)(w01[2]>>16))*b1b[1]
              + bf16_to_f32((u16)w01[3])*b1b[2] + bf16_to_f32((u16)(w01[3]>>16))*b1b[3];
        acc1 += bf16_to_f32((u16)w11[0])*b1a[0] + bf16_to_f32((u16)(w11[0]>>16))*b1a[1]
              + bf16_to_f32((u16)w11[1])*b1a[2] + bf16_to_f32((u16)(w11[1]>>16))*b1a[3]
              + bf16_to_f32((u16)w11[2])*b1b[0] + bf16_to_f32((u16)(w11[2]>>16))*b1b[1]
              + bf16_to_f32((u16)w11[3])*b1b[2] + bf16_to_f32((u16)(w11[3]>>16))*b1b[3];
    }
    for (; s < nsteps; ++s) {
        u32 i0 = s * 32u + lane;
        u32x4 w00 = av0[i0], w10 = av1[i0];
        f32x4 b0a = bv[i0*2u], b0b = bv[i0*2u+1u];
        acc0 += bf16_to_f32((u16)w00[0])*b0a[0] + bf16_to_f32((u16)(w00[0]>>16))*b0a[1]
              + bf16_to_f32((u16)w00[1])*b0a[2] + bf16_to_f32((u16)(w00[1]>>16))*b0a[3]
              + bf16_to_f32((u16)w00[2])*b0b[0] + bf16_to_f32((u16)(w00[2]>>16))*b0b[1]
              + bf16_to_f32((u16)w00[3])*b0b[2] + bf16_to_f32((u16)(w00[3]>>16))*b0b[3];
        acc1 += bf16_to_f32((u16)w10[0])*b0a[0] + bf16_to_f32((u16)(w10[0]>>16))*b0a[1]
              + bf16_to_f32((u16)w10[1])*b0a[2] + bf16_to_f32((u16)(w10[1]>>16))*b0a[3]
              + bf16_to_f32((u16)w10[2])*b0b[0] + bf16_to_f32((u16)(w10[2]>>16))*b0b[1]
              + bf16_to_f32((u16)w10[3])*b0b[2] + bf16_to_f32((u16)(w10[3]>>16))*b0b[3];
    }
    for (u32 kk = (nsteps << 8) + lane; kk < k; kk += 32u) {
        float bv_ = bf[kk];
        acc0 += bf16_to_f32(((const u16 *)a0)[kk]) * bv_;
        acc1 += bf16_to_f32(((const u16 *)a1)[kk]) * bv_;
    }
    float s0, s1, d2, d3;
    warp_sum4_(&s0, &s1, &d2, &d3, acc0, acc1, 0.0f, 0.0f, lane);
    if (lane == 0u) {
        *(float *)(c + (u64)r0 * c_nb0) = add_p ? (s0 + add_p[r0]) : s0;
        if (has1) *(float *)(c + (u64)r1 * c_nb0) = add_p ? (s1 + add_p[r1]) : s1;
    }
"""))
    out.append(emit_kernel("k_mv2_q8_0", mv2_params, r"""
    const u32 lane = LID_X() & 31u;
    const u32 wid = LID_X() >> 5;
    const u32 r0 = uni_u32_((WG_X() * 4u + wid) * 2u);
    if (r0 >= n) return;
    const u32 r1 = r0 + 1u;
    const bool has1 = (r1 < n);
    const u8 * a0 = a + (u64) r0 * a_nb1;
    const u8 * a1 = has1 ? (a + (u64) r1 * a_nb1) : a0;
    const float * bf = (const float *) b;
    const u32 bi_l = lane >> 2, g = lane & 3u, nblocks = k >> 5;
    float acc0 = 0.0f, acc1 = 0.0f;
    u32 b0 = bi_l;
    for (; b0 + 8u < nblocks; b0 += 16u) {
        const u8 * p00 = a0 + (u64)b0 * 34u, * p01 = a0 + (u64)(b0 + 8u) * 34u;
        const u8 * p10 = a1 + (u64)b0 * 34u, * p11 = a1 + (u64)(b0 + 8u) * 34u;
        u16 d00 = *(const u16_u *)p00, d01 = *(const u16_u *)p01, d10 = *(const u16_u *)p10, d11 = *(const u16_u *)p11;
        u32 q00a = *(const u32_u *)(p00+2u+g*8u), q00b = *(const u32_u *)(p00+6u+g*8u);
        u32 q01a = *(const u32_u *)(p01+2u+g*8u), q01b = *(const u32_u *)(p01+6u+g*8u);
        u32 q10a = *(const u32_u *)(p10+2u+g*8u), q10b = *(const u32_u *)(p10+6u+g*8u);
        u32 q11a = *(const u32_u *)(p11+2u+g*8u), q11b = *(const u32_u *)(p11+6u+g*8u);
        f32x4 v0a = *(const f32x4 *)(bf + b0*32u + g*8u), v0b = *(const f32x4 *)(bf + b0*32u + g*8u + 4u);
        f32x4 v1a = *(const f32x4 *)(bf + (b0+8u)*32u + g*8u), v1b = *(const f32x4 *)(bf + (b0+8u)*32u + g*8u + 4u);
        float vs0 = 128.0f * (v0a[0]+v0a[1]+v0a[2]+v0a[3]+v0b[0]+v0b[1]+v0b[2]+v0b[3]);
        float vs1 = 128.0f * (v1a[0]+v1a[1]+v1a[2]+v1a[3]+v1b[0]+v1b[1]+v1b[2]+v1b[3]);
        acc0 += fp16_to_f32(d00) * dot8_i8_f32x4_(q00a, q00b, v0a, v0b, vs0);
        acc1 += fp16_to_f32(d10) * dot8_i8_f32x4_(q10a, q10b, v0a, v0b, vs0);
        acc0 += fp16_to_f32(d01) * dot8_i8_f32x4_(q01a, q01b, v1a, v1b, vs1);
        acc1 += fp16_to_f32(d11) * dot8_i8_f32x4_(q11a, q11b, v1a, v1b, vs1);
    }
    for (; b0 < nblocks; b0 += 8u) {
        const u8 * p00 = a0 + (u64)b0 * 34u, * p10 = a1 + (u64)b0 * 34u;
        u16 d00 = *(const u16_u *)p00, d10 = *(const u16_u *)p10;
        u32 q00a = *(const u32_u *)(p00+2u+g*8u), q00b = *(const u32_u *)(p00+6u+g*8u);
        u32 q10a = *(const u32_u *)(p10+2u+g*8u), q10b = *(const u32_u *)(p10+6u+g*8u);
        f32x4 v0a = *(const f32x4 *)(bf + b0*32u + g*8u), v0b = *(const f32x4 *)(bf + b0*32u + g*8u + 4u);
        float vs0 = 128.0f * (v0a[0]+v0a[1]+v0a[2]+v0a[3]+v0b[0]+v0b[1]+v0b[2]+v0b[3]);
        acc0 += fp16_to_f32(d00) * dot8_i8_f32x4_(q00a, q00b, v0a, v0b, vs0);
        acc1 += fp16_to_f32(d10) * dot8_i8_f32x4_(q10a, q10b, v0a, v0b, vs0);
    }
    float s0, s1, d2, d3;
    warp_sum4_(&s0, &s1, &d2, &d3, acc0, acc1, 0.0f, 0.0f, lane);
    if (lane == 0u) {
        *(float *)(c + (u64)r0 * c_nb0) = add_p ? (s0 + add_p[r0]) : s0;
        if (has1) *(float *)(c + (u64)r1 * c_nb0) = add_p ? (s1 + add_p[r1]) : s1;
    }
"""))
    sw_params = ["const u8 * ag", "const u8 * au", "const u8 * b", "u8 * c",
                 "u32 n", "u32 k", "u64 ag_nb1", "u64 au_nb1", "u64 c_nb0"]
    # 8-lane/row short-K BF16 matvec (4 rows/wave = 16 rows/WG, 4 u32x4 loads in flight for k==256/512!)
    out.append(emit_kernel("k_mv8_bf16", params, r"""
    const u32 lane = LID_X() & 31u;
    const u32 q_id = LID_X() >> 3;
    const u32 e8   = lane & 7u;
    const u32 row  = WG_X() * 16u + q_id;
    if (row >= n) return;
    const u32x4 * av = (const u32x4 *)(a + (u64)row * a_nb1);
    const f32x4 * bv = (const f32x4 *) b;
    float acc = 0.0f;
    const u32 n8 = k >> 6;
    #define BF16_D8_(W_, BA_, BB_) ( \
        bf16_to_f32((u16)(W_)[0])*(BA_)[0] + bf16_to_f32((u16)((W_)[0]>>16))*(BA_)[1] + \
        bf16_to_f32((u16)(W_)[1])*(BA_)[2] + bf16_to_f32((u16)((W_)[1]>>16))*(BA_)[3] + \
        bf16_to_f32((u16)(W_)[2])*(BB_)[0] + bf16_to_f32((u16)((W_)[2]>>16))*(BB_)[1] + \
        bf16_to_f32((u16)(W_)[3])*(BB_)[2] + bf16_to_f32((u16)((W_)[3]>>16))*(BB_)[3])
    for (u32 s = 0u; s + 3u < n8; s += 4u) {
        u32 i0 = (s + 0u) * 8u + e8, i1 = (s + 1u) * 8u + e8;
        u32 i2 = (s + 2u) * 8u + e8, i3 = (s + 3u) * 8u + e8;
        u32x4 w0 = av[i0], w1 = av[i1], w2 = av[i2], w3 = av[i3];
        acc += BF16_D8_(w0, bv[i0*2u], bv[i0*2u+1u]);
        acc += BF16_D8_(w1, bv[i1*2u], bv[i1*2u+1u]);
        acc += BF16_D8_(w2, bv[i2*2u], bv[i2*2u+1u]);
        acc += BF16_D8_(w3, bv[i3*2u], bv[i3*2u+1u]);
    }
    #undef BF16_D8_
    union { float f; u32 u; } a_, b_;
    a_.f = acc; b_.u = (u32) __builtin_amdgcn_ds_bpermute((int)((lane ^ 4u) * 4u), (int)a_.u); a_.f += b_.f;
    b_.u = (u32) __builtin_amdgcn_ds_bpermute((int)((lane ^ 2u) * 4u), (int)a_.u); a_.f += b_.f;
    b_.u = (u32) __builtin_amdgcn_ds_bpermute((int)((lane ^ 1u) * 4u), (int)a_.u); a_.f += b_.f;
    if (e8 == 0u) *(float *)(c + (u64)row * c_nb0) = add_p ? (a_.f + add_p[row]) : a_.f;
"""))
    # Split-K (4 warps/row) BF16 Gate+Up+SwiGLU
    out.append(emit_kernel("k_mv_sk_swiglu_bf16", sw_params, r"""
    __attribute__((address_space(3), aligned(16))) static float lds_g[4];
    __attribute__((address_space(3), aligned(16))) static float lds_u[4];
    const u32 lane = LID_X() & 31u;
    const u32 wid  = uni_u32_(LID_X() >> 5);
    const u32 row  = WG_X();
    if (row >= n) return;
    const u8 * a0 = ag + (u64)row * ag_nb1, * a1 = au + (u64)row * au_nb1;
    const float * bf = (const float *) b;
    const u32x4 * av0 = (const u32x4 *) a0, * av1 = (const u32x4 *) a1;
    const f32x4 * bv = (const f32x4 *) bf;
    const u32 nsteps = k >> 8;
    const u32 s_rot = (nsteps >= 8u) ? ((row * 3u) & 7u) : 0u;
    float g0 = 0.0f, u0 = 0.0f;
    #define BF16_SW_D8_(W_, BA_, BB_) ( \
        bf16_to_f32((u16)(W_)[0])*(BA_)[0] + bf16_to_f32((u16)((W_)[0]>>16))*(BA_)[1] + \
        bf16_to_f32((u16)(W_)[1])*(BA_)[2] + bf16_to_f32((u16)((W_)[1]>>16))*(BA_)[3] + \
        bf16_to_f32((u16)(W_)[2])*(BB_)[0] + bf16_to_f32((u16)((W_)[2]>>16))*(BB_)[1] + \
        bf16_to_f32((u16)(W_)[3])*(BB_)[2] + bf16_to_f32((u16)((W_)[3]>>16))*(BB_)[3])
    u32 s = wid;
    for (; s + 4u < nsteps; s += 8u) {
        u32 s0 = s + s_rot; if (s0 >= nsteps) s0 -= nsteps;
        u32 s1 = s0 + 4u; if (s1 >= nsteps) s1 -= nsteps;
        u32 i0 = s0 * 32u + lane, i1 = s1 * 32u + lane;
        u32x4 w00 = av0[i0], w01 = av0[i1], w10 = av1[i0], w11 = av1[i1];
        f32x4 b0a = bv[i0*2u], b0b = bv[i0*2u+1u];
        f32x4 b1a = bv[i1*2u], b1b = bv[i1*2u+1u];
        g0 += BF16_SW_D8_(w00, b0a, b0b) + BF16_SW_D8_(w01, b1a, b1b);
        u0 += BF16_SW_D8_(w10, b0a, b0b) + BF16_SW_D8_(w11, b1a, b1b);
    }
    for (; s < nsteps; s += 4u) {
        u32 s0 = s + s_rot; if (s0 >= nsteps) s0 -= nsteps;
        u32 i0 = s0 * 32u + lane;
        u32x4 w00 = av0[i0], w10 = av1[i0];
        f32x4 b0a = bv[i0*2u], b0b = bv[i0*2u+1u];
        g0 += BF16_SW_D8_(w00, b0a, b0b);
        u0 += BF16_SW_D8_(w10, b0a, b0b);
    }
    if (wid == 0u) {
        for (u32 kk = (nsteps << 8) + lane; kk < k; kk += 32u) {
            float bv_ = bf[kk];
            g0 += bf16_to_f32(((const u16 *)a0)[kk]) * bv_;
            u0 += bf16_to_f32(((const u16 *)a1)[kk]) * bv_;
        }
    }
    #undef BF16_SW_D8_
    float sg, su, d2, d3;
    warp_sum4_(&sg, &su, &d2, &d3, g0, u0, 0.0f, 0.0f, lane);
    if (lane == 0u) { lds_g[wid] = sg; lds_u[wid] = su; }
    BARRIER();
    if (LID_X() == 0u) {
        float tg = lds_g[0] + lds_g[1] + lds_g[2] + lds_g[3];
        float tu = lds_u[0] + lds_u[1] + lds_u[2] + lds_u[3];
        *(float *)(c + (u64)row * c_nb0) = (tg / (1.0f + fast_expf_(-tg))) * tu;
    }
"""))
    # Split-K (4 warps/row) F16 Gate+Up+SwiGLU
    out.append(emit_kernel("k_mv_sk_swiglu_f16", sw_params, r"""
    __attribute__((address_space(3), aligned(16))) static float lds_g[4];
    __attribute__((address_space(3), aligned(16))) static float lds_u[4];
    const u32 lane = LID_X() & 31u;
    const u32 wid  = uni_u32_(LID_X() >> 5);
    const u32 row  = WG_X();
    if (row >= n) return;
    const u8 * a0 = ag + (u64)row * ag_nb1, * a1 = au + (u64)row * au_nb1;
    const float * bf = (const float *) b;
    const u32x4 * av0 = (const u32x4 *) a0, * av1 = (const u32x4 *) a1;
    const f32x4 * bv = (const f32x4 *) bf;
    const u32 nsteps = k >> 8;
    const u32 s_rot = (nsteps >= 8u) ? ((row * 3u) & 7u) : 0u;
    float g0 = 0.0f, u0 = 0.0f;
    #define F16_SW_D8_(W_, BA_, BB_) ( \
        fp16_to_f32((u16)(W_)[0])*(BA_)[0] + fp16_to_f32((u16)((W_)[0]>>16))*(BA_)[1] + \
        fp16_to_f32((u16)(W_)[1])*(BA_)[2] + fp16_to_f32((u16)((W_)[1]>>16))*(BA_)[3] + \
        fp16_to_f32((u16)(W_)[2])*(BB_)[0] + fp16_to_f32((u16)((W_)[2]>>16))*(BB_)[1] + \
        fp16_to_f32((u16)(W_)[3])*(BB_)[2] + fp16_to_f32((u16)((W_)[3]>>16))*(BB_)[3])
    u32 s = wid;
    for (; s + 4u < nsteps; s += 8u) {
        u32 s0 = s + s_rot; if (s0 >= nsteps) s0 -= nsteps;
        u32 s1 = s0 + 4u; if (s1 >= nsteps) s1 -= nsteps;
        u32 i0 = s0 * 32u + lane, i1 = s1 * 32u + lane;
        u32x4 w00 = av0[i0], w01 = av0[i1], w10 = av1[i0], w11 = av1[i1];
        f32x4 b0a = bv[i0*2u], b0b = bv[i0*2u+1u];
        f32x4 b1a = bv[i1*2u], b1b = bv[i1*2u+1u];
        g0 += F16_SW_D8_(w00, b0a, b0b) + F16_SW_D8_(w01, b1a, b1b);
        u0 += F16_SW_D8_(w10, b0a, b0b) + F16_SW_D8_(w11, b1a, b1b);
    }
    for (; s < nsteps; s += 4u) {
        u32 s0 = s + s_rot; if (s0 >= nsteps) s0 -= nsteps;
        u32 i0 = s0 * 32u + lane;
        u32x4 w00 = av0[i0], w10 = av1[i0];
        f32x4 b0a = bv[i0*2u], b0b = bv[i0*2u+1u];
        g0 += F16_SW_D8_(w00, b0a, b0b);
        u0 += F16_SW_D8_(w10, b0a, b0b);
    }
    if (wid == 0u) {
        for (u32 kk = (nsteps << 8) + lane; kk < k; kk += 32u) {
            float bv_ = bf[kk];
            g0 += fp16_to_f32(((const u16 *)a0)[kk]) * bv_;
            u0 += fp16_to_f32(((const u16 *)a1)[kk]) * bv_;
        }
    }
    #undef F16_SW_D8_
    float sg, su, d2, d3;
    warp_sum4_(&sg, &su, &d2, &d3, g0, u0, 0.0f, 0.0f, lane);
    if (lane == 0u) { lds_g[wid] = sg; lds_u[wid] = su; }
    BARRIER();
    if (LID_X() == 0u) {
        float tg = lds_g[0] + lds_g[1] + lds_g[2] + lds_g[3];
        float tu = lds_u[0] + lds_u[1] + lds_u[2] + lds_u[3];
        *(float *)(c + (u64)row * c_nb0) = (tg / (1.0f + fast_expf_(-tg))) * tu;
    }
"""))
    out.append(emit_kernel("k_mv_swiglu_f16", sw_params, r"""
    const u32 lane = LID_X() & 31u;
    const u32 wid = LID_X() >> 5;
    const u32 row = uni_u32_(WG_X() * 4u + wid);
    if (row >= n) return;
    const u8 * a0 = ag + (u64)row * ag_nb1, * a1 = au + (u64)row * au_nb1;
    const float * bf = (const float *) b;
    const u32x4 * av0 = (const u32x4 *) a0, * av1 = (const u32x4 *) a1;
    const f32x4 * bv = (const f32x4 *) bf;
    const u32 nsteps = k >> 8;
    const u32 s_rot = (nsteps >= 8u) ? ((row * 3u) & 7u) : 0u;
    float g0 = 0.0f, u0 = 0.0f;
    #define F16_SW1_D8_(W_, BA_, BB_) ( \
        fp16_to_f32((u16)(W_)[0])*(BA_)[0] + fp16_to_f32((u16)((W_)[0]>>16))*(BA_)[1] + \
        fp16_to_f32((u16)(W_)[1])*(BA_)[2] + fp16_to_f32((u16)((W_)[1]>>16))*(BA_)[3] + \
        fp16_to_f32((u16)(W_)[2])*(BB_)[0] + fp16_to_f32((u16)((W_)[2]>>16))*(BB_)[1] + \
        fp16_to_f32((u16)(W_)[3])*(BB_)[2] + fp16_to_f32((u16)((W_)[3]>>16))*(BB_)[3])
    u32 s = 0u;
    for (; s + 1u < nsteps; s += 2u) {
        u32 s0 = s + s_rot; if (s0 >= nsteps) s0 -= nsteps;
        u32 s1 = s0 + 1u; if (s1 >= nsteps) s1 -= nsteps;
        u32 i0 = s0 * 32u + lane, i1 = s1 * 32u + lane;
        u32x4 w00 = av0[i0], w01 = av0[i1], w10 = av1[i0], w11 = av1[i1];
        f32x4 b0a = bv[i0*2u], b0b = bv[i0*2u+1u], b1a = bv[i1*2u], b1b = bv[i1*2u+1u];
        g0 += F16_SW1_D8_(w00, b0a, b0b) + F16_SW1_D8_(w01, b1a, b1b);
        u0 += F16_SW1_D8_(w10, b0a, b0b) + F16_SW1_D8_(w11, b1a, b1b);
    }
    for (; s < nsteps; ++s) {
        u32 s0 = s + s_rot; if (s0 >= nsteps) s0 -= nsteps;
        u32 i0 = s0 * 32u + lane;
        u32x4 w00 = av0[i0], w10 = av1[i0];
        f32x4 b0a = bv[i0*2u], b0b = bv[i0*2u+1u];
        g0 += F16_SW1_D8_(w00, b0a, b0b);
        u0 += F16_SW1_D8_(w10, b0a, b0b);
    }
    for (u32 kk = (nsteps << 8) + lane; kk < k; kk += 32u) {
        float bv_ = bf[kk];
        g0 += fp16_to_f32(((const u16 *)a0)[kk]) * bv_;
        u0 += fp16_to_f32(((const u16 *)a1)[kk]) * bv_;
    }
    #undef F16_SW1_D8_
    float sg, su, d2, d3;
    warp_sum4_(&sg, &su, &d2, &d3, g0, u0, 0.0f, 0.0f, lane);
    if (lane == 0u) *(float *)(c + (u64)row * c_nb0) = (sg / (1.0f + fast_expf_(-sg))) * su;
"""))
    # Fused MV(hc_up [256, n_embd*4] BF16) + DSV4_HC_PRE(gated, hc=4): 4 warps/WG (bx=128) + wave-uniform base + stream rotation!
    out.append(emit_kernel("k_mv_hc_pre_bf16",
        ["const u8 * a", "const u8 * h", "const u8 * x", "u8 * dst",
         "u32 n_embd", "u32 k", "float scale", "u64 a_nb1", "u64 x_nb1"], r"""
    const u32 lane = LID_X() & 31u;
    const u32 wid  = LID_X() >> 5;
    const u32 i0   = uni_u32_(WG_X() * 4u + wid);
    if (i0 >= n_embd) return;
    const f32x4 * bv = (const f32x4 *) h;
    const u64 st = (u64) n_embd * a_nb1;
    const u8 * base = a + (u64) i0 * a_nb1;
    const u32 o0 = i0 & 3u, o1 = (o0 + 1u) & 3u, o2 = (o0 + 2u) & 3u, o3 = (o0 + 3u) & 3u;
    const u32x4 * p0 = (const u32x4 *)(base + (u64)o0 * st);
    const u32x4 * p1 = (const u32x4 *)(base + (u64)o1 * st);
    const u32x4 * p2 = (const u32x4 *)(base + (u64)o2 * st);
    const u32x4 * p3 = (const u32x4 *)(base + (u64)o3 * st);
    #define BF16_HCP_D8_(W_, BA_, BB_) ( \
        bf16_to_f32((u16)(W_)[0])*(BA_)[0] + bf16_to_f32((u16)((W_)[0]>>16))*(BA_)[1] + \
        bf16_to_f32((u16)(W_)[1])*(BA_)[2] + bf16_to_f32((u16)((W_)[1]>>16))*(BA_)[3] + \
        bf16_to_f32((u16)(W_)[2])*(BB_)[0] + bf16_to_f32((u16)((W_)[2]>>16))*(BB_)[1] + \
        bf16_to_f32((u16)(W_)[3])*(BB_)[2] + bf16_to_f32((u16)((W_)[3]>>16))*(BB_)[3])
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    if (k == 256u) {
        u32x4 w0 = p0[lane], w1 = p1[lane], w2 = p2[lane], w3 = p3[lane];
        f32x4 ba = bv[lane * 2u], bb = bv[lane * 2u + 1u];
        a0 = BF16_HCP_D8_(w0, ba, bb);
        a1 = BF16_HCP_D8_(w1, ba, bb);
        a2 = BF16_HCP_D8_(w2, ba, bb);
        a3 = BF16_HCP_D8_(w3, ba, bb);
    } else {
        const u32 nsteps = k >> 8;
        for (u32 s = 0u; s < nsteps; ++s) {
            u32 idx = s * 32u + lane;
            u32x4 w0 = p0[idx], w1 = p1[idx], w2 = p2[idx], w3 = p3[idx];
            f32x4 ba = bv[idx * 2u], bb = bv[idx * 2u + 1u];
            a0 += BF16_HCP_D8_(w0, ba, bb);
            a1 += BF16_HCP_D8_(w1, ba, bb);
            a2 += BF16_HCP_D8_(w2, ba, bb);
            a3 += BF16_HCP_D8_(w3, ba, bb);
        }
    }
    #undef BF16_HCP_D8_
    float s0, s1, s2, s3;
    warp_sum4_(&s0, &s1, &s2, &s3, a0, a1, a2, a3, lane);
    if (lane == 0u) {
        float c0 = *(const float *)(x + (u64)o0 * x_nb1 + (u64)i0 * 4u) / (1.0f + fast_expf_(-s0));
        float c1 = *(const float *)(x + (u64)o1 * x_nb1 + (u64)i0 * 4u) / (1.0f + fast_expf_(-s1));
        float c2 = *(const float *)(x + (u64)o2 * x_nb1 + (u64)i0 * 4u) / (1.0f + fast_expf_(-s2));
        float c3 = *(const float *)(x + (u64)o3 * x_nb1 + (u64)i0 * 4u) / (1.0f + fast_expf_(-s3));
        ((float *)dst)[i0] = (c0 + c1 + c2 + c3) * scale;
    }
"""))
    # Fast 2-lanes/block u32x4_u Q8_0 MV (both 1-warp/row AND 4-warp Split-K, pure-C ubyte0..3 + low VGPR 2x unroll + linear!)
    q8_2l_loop = r"""
    const u32 bi_l = lane >> 1, g2 = lane & 1u, nblocks = k >> 5;
    const u32 nsteps = nblocks >> 4;
    u32 s = step_start;
    for (; s + step_inc < nsteps; s += 2u * step_inc) {
        u32 b0 = s * 16u + bi_l, b1 = (s + step_inc) * 16u + bi_l;
        const u8 * p0 = arow + (u64)b0*34u, * p1 = arow + (u64)b1*34u;
        u16 d0 = *(const u16_u *)p0, d1 = *(const u16_u *)p1;
        u32x4 q0 = *(const u32x4_u *)(p0+2u+g2*16u), q1 = *(const u32x4_u *)(p1+2u+g2*16u);
        acc += fp16_to_f32(d0) * dot16_i8_f32_(q0, bf + b0*32u + g2*16u)
             + fp16_to_f32(d1) * dot16_i8_f32_(q1, bf + b1*32u + g2*16u);
    }
    for (; s < nsteps; s += step_inc) {
        u32 b0 = s * 16u + bi_l;
        const u8 * p0 = arow + (u64)b0*34u;
        u16 d0 = *(const u16_u *)p0;
        u32x4 q0 = *(const u32x4_u *)(p0+2u+g2*16u);
        acc += fp16_to_f32(d0) * dot16_i8_f32_(q0, bf + b0*32u + g2*16u);
    }
    if (step_start == 0u) {
        for (u32 b0 = (nsteps << 4) + bi_l; b0 < nblocks; b0 += 16u) {
            const u8 * p0 = arow + (u64)b0*34u;
            u16 d0 = *(const u16_u *)p0;
            u32x4 q0 = *(const u32x4_u *)(p0+2u+g2*16u);
            acc += fp16_to_f32(d0) * dot16_i8_f32_(q0, bf + b0*32u + g2*16u);
        }
    }
"""
    out.append(emit_kernel("k_mv1_2l_q8_0", params, f"""
    const u32 lane = LID_X() & 31u;
    const u32 wid  = LID_X() >> 5;
    const u32 row  = uni_u32_(WG_X() * 4u + wid);
    if (row >= n) return;
    const u8 * arow = a + (u64) row * a_nb1;
    const float * bf = (const float *) b;
    float acc = 0.0f;
    const u32 step_start = 0u, step_inc = 1u;
{q8_2l_loop}
    float res = warp_sum_(acc, lane);
    if (lane == 0u) *(float *)(c + (u64)row * c_nb0) = add_p ? (res + add_p[row]) : res;
"""))
    out.append(emit_kernel("k_mv_sk_2l_q8_0", params, f"""
    __attribute__((address_space(3), aligned(16))) static float lds_red[4];
    const u32 lane = LID_X() & 31u;
    const u32 wid  = uni_u32_(LID_X() >> 5);
    const u32 row  = WG_X();
    if (row >= n) return;
    const u8 * arow = a + (u64) row * a_nb1;
    const float * bf = (const float *) b;
    float acc = 0.0f;
    const u32 step_start = wid, step_inc = 4u;
{q8_2l_loop}
    float wsum = warp_sum_(acc, lane);
    if (lane == 0u) lds_red[wid] = wsum;
    BARRIER();
    if (LID_X() == 0u) {{
        float res = lds_red[0] + lds_red[1] + lds_red[2] + lds_red[3];
        *(float *)(c + (u64)row * c_nb0) = add_p ? (res + add_p[row]) : res;
    }}
"""))
    # 4-warp Split-K 4-lanes/block Q8_0 Fused MV(hc_down [8192,260]) + SCALE + SILU (pure-C ubyte0..3 + linear!)
    out.append(emit_kernel("k_mv_sk8_hc_down_q8_0",
        ["const u8 * a", "const u8 * b", "float * scale_dst", "float * silu_dst",
         "u32 n", "u32 k", "u32 silu_n", "float sc", "float bias", "u64 a_nb1"], r"""
    __attribute__((address_space(3), aligned(16))) static float lds_r[4];
    const u32 lane = LID_X() & 31u;
    const u32 wid  = uni_u32_(LID_X() >> 5);
    const u32 row  = WG_X();
    if (row >= n) return;
    const u8 * arow = a + (u64)row * a_nb1;
    const float * bf = (const float *) b;
    const u32 nblocks = k >> 5;
    const u32 bi_l = lane >> 2;
    const u32 g = lane & 3u;
    const u32 nsteps = nblocks >> 3;
    float acc = 0.0f;
    #define Q8_HCD_ONE_(D_, QA_, QB_, BP_) do { \
        f32x4 va_ = *(const f32x4 *)((BP_) + 0u), vb_ = *(const f32x4 *)((BP_) + 4u); \
        float vs_ = 128.0f * (va_[0]+va_[1]+va_[2]+va_[3]+vb_[0]+vb_[1]+vb_[2]+vb_[3]); \
        acc += fp16_to_f32(D_) * dot8_i8_f32x4_((QA_), (QB_), va_, vb_, vs_); \
    } while (0)
    u32 s = wid;
    for (; s + 12u < nsteps; s += 16u) {
        u32 b0 = s*8u+bi_l, b1 = (s+4u)*8u+bi_l, b2 = (s+8u)*8u+bi_l, b3 = (s+12u)*8u+bi_l;
        const u8 * p0 = arow+(u64)b0*34u, * p1 = arow+(u64)b1*34u, * p2 = arow+(u64)b2*34u, * p3 = arow+(u64)b3*34u;
        u16 d0=*(const u16_u*)p0, d1=*(const u16_u*)p1, d2=*(const u16_u*)p2, d3=*(const u16_u*)p3;
        u32 q0a=*(const u32_u*)(p0+2u+g*8u), q0b=*(const u32_u*)(p0+6u+g*8u);
        u32 q1a=*(const u32_u*)(p1+2u+g*8u), q1b=*(const u32_u*)(p1+6u+g*8u);
        u32 q2a=*(const u32_u*)(p2+2u+g*8u), q2b=*(const u32_u*)(p2+6u+g*8u);
        u32 q3a=*(const u32_u*)(p3+2u+g*8u), q3b=*(const u32_u*)(p3+6u+g*8u);
        Q8_HCD_ONE_(d0, q0a, q0b, bf+b0*32u+g*8u);
        Q8_HCD_ONE_(d1, q1a, q1b, bf+b1*32u+g*8u);
        Q8_HCD_ONE_(d2, q2a, q2b, bf+b2*32u+g*8u);
        Q8_HCD_ONE_(d3, q3a, q3b, bf+b3*32u+g*8u);
    }
    for (; s < nsteps; s += 4u) {
        u32 b0 = s*8u+bi_l;
        const u8 * p0 = arow+(u64)b0*34u;
        u16 d0=*(const u16_u*)p0;
        u32 q0a=*(const u32_u*)(p0+2u+g*8u), q0b=*(const u32_u*)(p0+6u+g*8u);
        Q8_HCD_ONE_(d0, q0a, q0b, bf+b0*32u+g*8u);
    }
    #undef Q8_HCD_ONE_
    float ws = warp_sum_(acc, lane);
    if (lane == 0u) lds_r[wid] = ws;
    BARRIER();
    if (LID_X() == 0u) {
        float val = (lds_r[0] + lds_r[1] + lds_r[2] + lds_r[3]) * sc + bias;
        scale_dst[row] = val;
        if (row < silu_n) silu_dst[row] = val / (1.0f + fast_expf_(-val));
    }
"""))
    # 8-warp Split-K F32 MV + s_rot anti-camping!
    out.append(emit_kernel("k_mv_sk8_f32", params, r"""
    __attribute__((address_space(3), aligned(16))) static float lds_r[8];
    const u32 lane = LID_X() & 31u;
    const u32 wid  = uni_u32_(LID_X() >> 5);
    const u32 row  = WG_X();
    if (row >= n) return;
    const f32x4 * av = (const f32x4 *)(a + (u64)row * a_nb1);
    const f32x4 * bv = (const f32x4 *) b;
    const u32 n4 = k >> 2;
    const u32 nsteps = n4 >> 5;
    const u32 s_rot = (nsteps >= 8u) ? ((row * 3u) & 7u) : 0u;
    float acc = 0.0f;
    u32 s = wid;
    for (; s + 8u < nsteps; s += 16u) {
        u32 s0 = s + s_rot; if (s0 >= nsteps) s0 -= nsteps;
        u32 s1 = s0 + 8u; if (s1 >= nsteps) s1 -= nsteps;
        u32 i0 = s0 * 32u + lane, i1 = s1 * 32u + lane;
        f32x4 v0 = av[i0], v1 = av[i1], bb0 = bv[i0], bb1 = bv[i1];
        acc += v0[0]*bb0[0]+v0[1]*bb0[1]+v0[2]*bb0[2]+v0[3]*bb0[3]
             + v1[0]*bb1[0]+v1[1]*bb1[1]+v1[2]*bb1[2]+v1[3]*bb1[3];
    }
    for (; s < nsteps; s += 8u) {
        u32 s0 = s + s_rot; if (s0 >= nsteps) s0 -= nsteps;
        u32 i0 = s0 * 32u + lane;
        f32x4 v0 = av[i0], bb0 = bv[i0];
        acc += v0[0]*bb0[0]+v0[1]*bb0[1]+v0[2]*bb0[2]+v0[3]*bb0[3];
    }
    float ws = warp_sum_(acc, lane);
    if (lane == 0u) lds_r[wid] = ws;
    BARRIER();
    if (LID_X() == 0u) {
        float sum = lds_r[0]+lds_r[1]+lds_r[2]+lds_r[3]+lds_r[4]+lds_r[5]+lds_r[6]+lds_r[7];
        *(float *)(c + (u64)row * c_nb0) = add_p ? (sum + add_p[row]) : sum;
    }
"""))
    # 2-warp Split-K BF16 MV for k==512, n>=1024 (wave-uniform row, linear prefetch!)
    out.append(emit_kernel("k_mv_sk2_bf16", params, r"""
    __attribute__((address_space(3), aligned(16))) static float lds_r[4];
    const u32 lane = LID_X() & 31u;
    const u32 wid  = uni_u32_(LID_X() >> 5);
    const u32 r2   = wid >> 1;
    const u32 half = wid & 1u;
    const u32 row  = WG_X() * 2u + r2;
    if (row >= n) return;
    const u32x4 * av = (const u32x4 *)(a + (u64)row * a_nb1);
    const f32x4 * bv = (const f32x4 *) b;
    const u32 idx = half * 32u + lane;
    u32x4 w0 = av[idx];
    f32x4 ba = bv[idx*2u], bb = bv[idx*2u+1u];
    float acc = bf16_to_f32((u16)w0[0])*ba[0] + bf16_to_f32((u16)(w0[0]>>16))*ba[1]
              + bf16_to_f32((u16)w0[1])*ba[2] + bf16_to_f32((u16)(w0[1]>>16))*ba[3]
              + bf16_to_f32((u16)w0[2])*bb[0] + bf16_to_f32((u16)(w0[2]>>16))*bb[1]
              + bf16_to_f32((u16)w0[3])*bb[2] + bf16_to_f32((u16)(w0[3]>>16))*bb[3];
    float ws = warp_sum_(acc, lane);
    if (lane == 0u) lds_r[wid] = ws;
    BARRIER();
    if (half == 0u && lane == 0u) {
        float sum = lds_r[r2*2u] + lds_r[r2*2u+1u];
        *(float *)(c + (u64)row * c_nb0) = add_p ? (sum + add_p[row]) : sum;
    }
"""))
    # Split-K (4 warps/row) Q8_0 Gate+Up+SwiGLU (pure-C ubyte0..3 + shared vsum + linear!)
    out.append(emit_kernel("k_mv_sk_swiglu_q8_0", sw_params, r"""
    __attribute__((address_space(3), aligned(16))) static float lds_g[4];
    __attribute__((address_space(3), aligned(16))) static float lds_u[4];
    const u32 lane = LID_X() & 31u;
    const u32 wid  = uni_u32_(LID_X() >> 5);
    const u32 row  = WG_X();
    if (row >= n) return;
    const u8 * a0 = ag + (u64)row * ag_nb1, * a1 = au + (u64)row * au_nb1;
    const float * bf = (const float *) b;
    const u32 bi_l = lane >> 2, g = lane & 3u;
    const u32 nblocks = k >> 5;
    const u32 nsteps = nblocks >> 3;
    float g0 = 0.0f, u0 = 0.0f;
    u32 s = wid;
    for (; s + 4u < nsteps; s += 8u) {
        u32 b0 = s*8u+bi_l, b1 = (s+4u)*8u+bi_l;
        const u8 * p00 = a0+(u64)b0*34u, * p01 = a0+(u64)b1*34u;
        const u8 * p10 = a1+(u64)b0*34u, * p11 = a1+(u64)b1*34u;
        u16 d00=*(const u16_u*)p00, d01=*(const u16_u*)p01, d10=*(const u16_u*)p10, d11=*(const u16_u*)p11;
        u32 q00a=*(const u32_u*)(p00+2u+g*8u), q00b=*(const u32_u*)(p00+6u+g*8u);
        u32 q01a=*(const u32_u*)(p01+2u+g*8u), q01b=*(const u32_u*)(p01+6u+g*8u);
        u32 q10a=*(const u32_u*)(p10+2u+g*8u), q10b=*(const u32_u*)(p10+6u+g*8u);
        u32 q11a=*(const u32_u*)(p11+2u+g*8u), q11b=*(const u32_u*)(p11+6u+g*8u);
        f32x4 v0a=*(const f32x4*)(bf+b0*32u+g*8u), v0b=*(const f32x4*)(bf+b0*32u+g*8u+4u);
        float vs0 = 128.0f * (v0a[0]+v0a[1]+v0a[2]+v0a[3]+v0b[0]+v0b[1]+v0b[2]+v0b[3]);
        g0 += fp16_to_f32(d00)*dot8_i8_f32x4_(q00a, q00b, v0a, v0b, vs0);
        u0 += fp16_to_f32(d10)*dot8_i8_f32x4_(q10a, q10b, v0a, v0b, vs0);
        f32x4 v1a=*(const f32x4*)(bf+b1*32u+g*8u), v1b=*(const f32x4*)(bf+b1*32u+g*8u+4u);
        float vs1 = 128.0f * (v1a[0]+v1a[1]+v1a[2]+v1a[3]+v1b[0]+v1b[1]+v1b[2]+v1b[3]);
        g0 += fp16_to_f32(d01)*dot8_i8_f32x4_(q01a, q01b, v1a, v1b, vs1);
        u0 += fp16_to_f32(d11)*dot8_i8_f32x4_(q11a, q11b, v1a, v1b, vs1);
    }
    for (; s < nsteps; s += 4u) {
        u32 b0 = s*8u+bi_l;
        const u8 * p00 = a0+(u64)b0*34u, * p10 = a1+(u64)b0*34u;
        u16 d00=*(const u16_u*)p00, d10=*(const u16_u*)p10;
        u32 q00a=*(const u32_u*)(p00+2u+g*8u), q00b=*(const u32_u*)(p00+6u+g*8u);
        u32 q10a=*(const u32_u*)(p10+2u+g*8u), q10b=*(const u32_u*)(p10+6u+g*8u);
        f32x4 v0a=*(const f32x4*)(bf+b0*32u+g*8u), v0b=*(const f32x4*)(bf+b0*32u+g*8u+4u);
        float vs0 = 128.0f * (v0a[0]+v0a[1]+v0a[2]+v0a[3]+v0b[0]+v0b[1]+v0b[2]+v0b[3]);
        g0 += fp16_to_f32(d00)*dot8_i8_f32x4_(q00a, q00b, v0a, v0b, vs0);
        u0 += fp16_to_f32(d10)*dot8_i8_f32x4_(q10a, q10b, v0a, v0b, vs0);
    }
    if (wid == 0u) {
        for (u32 b0 = (nsteps << 3) + bi_l; b0 < nblocks; b0 += 8u) {
            const u8 * p00 = a0+(u64)b0*34u, * p10 = a1+(u64)b0*34u;
            u16 d00=*(const u16_u*)p00, d10=*(const u16_u*)p10;
            u32 q00a=*(const u32_u*)(p00+2u+g*8u), q00b=*(const u32_u*)(p00+6u+g*8u);
            u32 q10a=*(const u32_u*)(p10+2u+g*8u), q10b=*(const u32_u*)(p10+6u+g*8u);
            f32x4 v0a=*(const f32x4*)(bf+b0*32u+g*8u), v0b=*(const f32x4*)(bf+b0*32u+g*8u+4u);
            float vs0 = 128.0f * (v0a[0]+v0a[1]+v0a[2]+v0a[3]+v0b[0]+v0b[1]+v0b[2]+v0b[3]);
            g0 += fp16_to_f32(d00)*dot8_i8_f32x4_(q00a, q00b, v0a, v0b, vs0);
            u0 += fp16_to_f32(d10)*dot8_i8_f32x4_(q10a, q10b, v0a, v0b, vs0);
        }
    }
    float sg, su, d2, d3;
    warp_sum4_(&sg, &su, &d2, &d3, g0, u0, 0.0f, 0.0f, lane);
    if (lane == 0u) { lds_g[wid] = sg; lds_u[wid] = su; }
    BARRIER();
    if (LID_X() == 0u) {
        float tg = lds_g[0] + lds_g[1] + lds_g[2] + lds_g[3];
        float tu = lds_u[0] + lds_u[1] + lds_u[2] + lds_u[3];
        *(float *)(c + (u64)row * c_nb0) = (tg / (1.0f + fast_expf_(-tg))) * tu;
    }
"""))
    # F16 Split-K & 1-warp Gate+Up+SwiGLU (fuses F16 FFN layers in Qwen3.5-0.8B & mixed models!)
    out.append(emit_kernel("k_mv_sk_swiglu_f16", sw_params, r"""
    __attribute__((address_space(3), aligned(16))) static float lds_g[4];
    __attribute__((address_space(3), aligned(16))) static float lds_u[4];
    const u32 lane = LID_X() & 31u;
    const u32 wid  = LID_X() >> 5;
    const u32 row  = WG_X();
    if (row >= n) return;
    const u8 * a0 = ag + (u64)row * ag_nb1, * a1 = au + (u64)row * au_nb1;
    const float * bf = (const float *) b;
    const u32x4 * av0 = (const u32x4 *) a0, * av1 = (const u32x4 *) a1;
    const f32x4 * bv = (const f32x4 *) bf;
    const u32 nsteps = k >> 8;
    const u32 s_rot = (nsteps >= 8u) ? ((row * 3u) & 7u) : 0u;
    float g0 = 0.0f, u0 = 0.0f;
    #define F16_SW_D8_(W_, BA_, BB_) ( \
        fp16_to_f32((u16)(W_)[0])*(BA_)[0] + fp16_to_f32((u16)((W_)[0]>>16))*(BA_)[1] + \
        fp16_to_f32((u16)(W_)[1])*(BA_)[2] + fp16_to_f32((u16)((W_)[1]>>16))*(BA_)[3] + \
        fp16_to_f32((u16)(W_)[2])*(BB_)[0] + fp16_to_f32((u16)((W_)[2]>>16))*(BB_)[1] + \
        fp16_to_f32((u16)(W_)[3])*(BB_)[2] + fp16_to_f32((u16)((W_)[3]>>16))*(BB_)[3])
    u32 s = wid;
    for (; s + 4u < nsteps; s += 8u) {
        u32 s0 = s + s_rot; if (s0 >= nsteps) s0 -= nsteps;
        u32 s1 = s0 + 4u; if (s1 >= nsteps) s1 -= nsteps;
        u32 i0 = s0 * 32u + lane, i1 = s1 * 32u + lane;
        u32x4 w00 = av0[i0], w01 = av0[i1], w10 = av1[i0], w11 = av1[i1];
        f32x4 b0a = bv[i0*2u], b0b = bv[i0*2u+1u];
        g0 += F16_SW_D8_(w00, b0a, b0b);
        u0 += F16_SW_D8_(w10, b0a, b0b);
        f32x4 b1a = bv[i1*2u], b1b = bv[i1*2u+1u];
        g0 += F16_SW_D8_(w01, b1a, b1b);
        u0 += F16_SW_D8_(w11, b1a, b1b);
    }
    for (; s < nsteps; s += 4u) {
        u32 s0 = s + s_rot; if (s0 >= nsteps) s0 -= nsteps;
        u32 i0 = s0 * 32u + lane;
        u32x4 w00 = av0[i0], w10 = av1[i0];
        f32x4 b0a = bv[i0*2u], b0b = bv[i0*2u+1u];
        g0 += F16_SW_D8_(w00, b0a, b0b);
        u0 += F16_SW_D8_(w10, b0a, b0b);
    }
    if (wid == 0u) {
        for (u32 kk = (nsteps << 8) + lane; kk < k; kk += 32u) {
            float bv_ = bf[kk];
            g0 += fp16_to_f32(((const u16 *)a0)[kk]) * bv_;
            u0 += fp16_to_f32(((const u16 *)a1)[kk]) * bv_;
        }
    }
    #undef F16_SW_D8_
    float sg, su, d2, d3;
    warp_sum4_(&sg, &su, &d2, &d3, g0, u0, 0.0f, 0.0f, lane);
    if (lane == 0u) { lds_g[wid] = sg; lds_u[wid] = su; }
    BARRIER();
    if (LID_X() == 0u) {
        float tg = lds_g[0] + lds_g[1] + lds_g[2] + lds_g[3];
        float tu = lds_u[0] + lds_u[1] + lds_u[2] + lds_u[3];
        *(float *)(c + (u64)row * c_nb0) = (tg / (1.0f + fast_expf_(-tg))) * tu;
    }
"""))
    out.append(emit_kernel("k_mv_swiglu_f16", sw_params, r"""
    const u32 lane = LID_X() & 31u;
    const u32 wid = LID_X() >> 5;
    const u32 row = WG_X() * 4u + wid;
    if (row >= n) return;
    const u8 * a0 = ag + (u64)row * ag_nb1, * a1 = au + (u64)row * au_nb1;
    const float * bf = (const float *) b;
    const u32x4 * av0 = (const u32x4 *) a0, * av1 = (const u32x4 *) a1;
    const f32x4 * bv = (const f32x4 *) bf;
    const u32 nsteps = k >> 8;
    const u32 s_rot = (nsteps >= 8u) ? ((row * 3u) & 7u) : 0u;
    float g0 = 0.0f, u0 = 0.0f;
    #define F16_SW1_D8_(W_, BA_, BB_) ( \
        fp16_to_f32((u16)(W_)[0])*(BA_)[0] + fp16_to_f32((u16)((W_)[0]>>16))*(BA_)[1] + \
        fp16_to_f32((u16)(W_)[1])*(BA_)[2] + fp16_to_f32((u16)((W_)[1]>>16))*(BA_)[3] + \
        fp16_to_f32((u16)(W_)[2])*(BB_)[0] + fp16_to_f32((u16)((W_)[2]>>16))*(BB_)[1] + \
        fp16_to_f32((u16)(W_)[3])*(BB_)[2] + fp16_to_f32((u16)((W_)[3]>>16))*(BB_)[3])
    for (u32 s = 0u; s < nsteps; ++s) {
        u32 s0 = s + s_rot; if (s0 >= nsteps) s0 -= nsteps;
        u32 i0 = s0 * 32u + lane;
        u32x4 w00 = av0[i0], w10 = av1[i0];
        f32x4 b0a = bv[i0*2u], b0b = bv[i0*2u+1u];
        g0 += F16_SW1_D8_(w00, b0a, b0b);
        u0 += F16_SW1_D8_(w10, b0a, b0b);
    }
    #undef F16_SW1_D8_
    for (u32 kk = (nsteps << 8) + lane; kk < k; kk += 32u) {
        float bv_ = bf[kk];
        g0 += fp16_to_f32(((const u16 *)a0)[kk]) * bv_;
        u0 += fp16_to_f32(((const u16 *)a1)[kk]) * bv_;
    }
    float sg, su, d2, d3;
    warp_sum4_(&sg, &su, &d2, &d3, g0, u0, 0.0f, 0.0f, lane);
    if (lane == 0u) *(float *)(c + (u64)row * c_nb0) = (sg / (1.0f + fast_expf_(-sg))) * su;
"""))

    # Fused MV(hc_up [256, n_embd*4] Q8_0) + DSV4_HC_PRE(gated, hc=4) -> saves 80 launches + 80 barriers on Qwen4 Q4_K_XL!
    out.append(emit_kernel("k_mv_hc_pre_q8_0",
        ["const u8 * a", "const u8 * h", "const u8 * x", "u8 * dst",
         "u32 n_embd", "u32 k", "float scale", "u64 a_nb1", "u64 x_nb1"], r"""
    const u32 lane = LID_X() & 31u;
    const u32 wid  = LID_X() >> 5;
    const u32 i0   = WG_X() * 4u + wid;
    if (i0 >= n_embd) return;
    const float * bf = (const float *) h;
    const u64 st = (u64) n_embd * a_nb1;
    const u8 * base = a + (u64) i0 * a_nb1;
    const u32 bi_l = lane >> 2;
    const u32 g    = lane & 3u;
    const u32 nblocks = k >> 5;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    #define Q8_HCP_D8_(P_, VA_, VB_) (fp16_to_f32(*(const u16_u *)(P_)) * ( \
        (float)(i8)(*(const u32_u *)((P_)+2u+g*8u))*(VA_)[0] + (float)(i8)((*(const u32_u *)((P_)+2u+g*8u))>>8)*(VA_)[1] + \
        (float)(i8)((*(const u32_u *)((P_)+2u+g*8u))>>16)*(VA_)[2] + (float)(i8)((*(const u32_u *)((P_)+2u+g*8u))>>24)*(VA_)[3] + \
        (float)(i8)(*(const u32_u *)((P_)+6u+g*8u))*(VB_)[0] + (float)(i8)((*(const u32_u *)((P_)+6u+g*8u))>>8)*(VB_)[1] + \
        (float)(i8)((*(const u32_u *)((P_)+6u+g*8u))>>16)*(VB_)[2] + (float)(i8)((*(const u32_u *)((P_)+6u+g*8u))>>24)*(VB_)[3]))
    for (u32 bi = bi_l; bi < nblocks; bi += 8u) {
        f32x4 va = *(const f32x4 *)(bf + bi * 32u + g * 8u);
        f32x4 vb = *(const f32x4 *)(bf + bi * 32u + g * 8u + 4u);
        u64 boff = (u64)bi * 34u;
        a0 += Q8_HCP_D8_(base + 0u * st + boff, va, vb);
        a1 += Q8_HCP_D8_(base + 1u * st + boff, va, vb);
        a2 += Q8_HCP_D8_(base + 2u * st + boff, va, vb);
        a3 += Q8_HCP_D8_(base + 3u * st + boff, va, vb);
    }
    #undef Q8_HCP_D8_
    float s0, s1, s2, s3;
    warp_sum4_(&s0, &s1, &s2, &s3, a0, a1, a2, a3, lane);
    if (lane == 0u) {
        float c0 = *(const float *)(x + 0u * x_nb1 + (u64)i0 * 4u) / (1.0f + fast_expf_(-s0));
        float c1 = *(const float *)(x + 1u * x_nb1 + (u64)i0 * 4u) / (1.0f + fast_expf_(-s1));
        float c2 = *(const float *)(x + 2u * x_nb1 + (u64)i0 * 4u) / (1.0f + fast_expf_(-s2));
        float c3 = *(const float *)(x + 3u * x_nb1 + (u64)i0 * 4u) / (1.0f + fast_expf_(-s3));
        ((float *)dst)[i0] = (c0 + c1 + c2 + c3) * scale;
    }
"""))

    # Fused GDN F16 MV + ADD(dt_bias) + SOFTPLUS + MUL(A_log) (4-warp Split-K per row, Qwen3.5-0.8B x18!)
    out.append(emit_kernel("k_mv_gdn_gate_f16",
        ["const u8 * a", "const u8 * b", "const float * dt_bias", "const float * a_log", "float * dst",
         "u32 n", "u32 k", "u32 b_n", "u32 c_n", "u64 a_nb1"], r"""
    __attribute__((address_space(3), aligned(16))) static float lds_red[4];
    const u32 lane = LID_X() & 31u;
    const u32 wid  = LID_X() >> 5;
    const u32 row  = WG_X();
    if (row >= n) return;
    const u8 * arow = a + (u64)row * a_nb1;
    const float * bf = (const float *) b;
    const u32 nsteps = k >> 8;
    const u32x4 * av = (const u32x4 *) arow;
    const f32x4 * bv = (const f32x4 *) bf;
    float acc = 0.0f;
    for (u32 s = wid; s < nsteps; s += 4u) {
        u32 i0 = s * 32u + lane;
        u32x4 w0 = av[i0];
        f32x4 ba = bv[i0 * 2u], bb = bv[i0 * 2u + 1u];
        acc += fp16_to_f32((u16)w0[0])*ba[0] + fp16_to_f32((u16)(w0[0]>>16))*ba[1]
             + fp16_to_f32((u16)w0[1])*ba[2] + fp16_to_f32((u16)(w0[1]>>16))*ba[3]
             + fp16_to_f32((u16)w0[2])*bb[0] + fp16_to_f32((u16)(w0[2]>>16))*bb[1]
             + fp16_to_f32((u16)w0[3])*bb[2] + fp16_to_f32((u16)(w0[3]>>16))*bb[3];
    }
    if (wid == 0u) {
        for (u32 kk = (nsteps << 8) + lane; kk < k; kk += 32u) {
            acc += fp16_to_f32(((const u16 *)arow)[kk]) * bf[kk];
        }
    }
    float wsum = warp_sum_(acc, lane);
    if (lane == 0u) lds_red[wid] = wsum;
    BARRIER();
    if (LID_X() == 0u) {
        float res = lds_red[0] + lds_red[1] + lds_red[2] + lds_red[3];
        float x = res + dt_bias[row % b_n];
        float sp = (x > 20.0f) ? x : logf(1.0f + fast_expf_(x));
        dst[row] = sp * a_log[row % c_n];
    }
"""))

    # Fused GDN F16 MV + SIGMOID (4-warp Split-K per row, Qwen3.5-0.8B x18!)
    out.append(emit_kernel("k_mv_gdn_sigmoid_f16",
        ["const u8 * a", "const u8 * b", "float * dst", "u32 n", "u32 k", "u64 a_nb1"], r"""
    __attribute__((address_space(3), aligned(16))) static float lds_red[4];
    const u32 lane = LID_X() & 31u;
    const u32 wid  = LID_X() >> 5;
    const u32 row  = WG_X();
    if (row >= n) return;
    const u8 * arow = a + (u64)row * a_nb1;
    const float * bf = (const float *) b;
    const u32 nsteps = k >> 8;
    const u32x4 * av = (const u32x4 *) arow;
    const f32x4 * bv = (const f32x4 *) bf;
    float acc = 0.0f;
    for (u32 s = wid; s < nsteps; s += 4u) {
        u32 i0 = s * 32u + lane;
        u32x4 w0 = av[i0];
        f32x4 ba = bv[i0 * 2u], bb = bv[i0 * 2u + 1u];
        acc += fp16_to_f32((u16)w0[0])*ba[0] + fp16_to_f32((u16)(w0[0]>>16))*ba[1]
             + fp16_to_f32((u16)w0[1])*ba[2] + fp16_to_f32((u16)(w0[1]>>16))*ba[3]
             + fp16_to_f32((u16)w0[2])*bb[0] + fp16_to_f32((u16)(w0[2]>>16))*bb[1]
             + fp16_to_f32((u16)w0[3])*bb[2] + fp16_to_f32((u16)(w0[3]>>16))*bb[3];
    }
    if (wid == 0u) {
        for (u32 kk = (nsteps << 8) + lane; kk < k; kk += 32u) {
            acc += fp16_to_f32(((const u16 *)arow)[kk]) * bf[kk];
        }
    }
    float wsum = warp_sum_(acc, lane);
    if (lane == 0u) lds_red[wid] = wsum;
    BARRIER();
    if (LID_X() == 0u) {
        float res = lds_red[0] + lds_red[1] + lds_red[2] + lds_red[3];
        dst[row] = 1.0f / (1.0f + fast_expf_(-res));
    }
"""))

    # Fused GDN Q8_0 MV(beta_alpha [k, 2*H]) + SIGMOID(beta) + ADD/SOFTPLUS/MUL(alpha->gate) (Qwen4-35B x30!)
    out.append(emit_kernel("k_mv_gdn_beta_alpha_q8_0",
        ["const u8 * a", "const u8 * b", "const float * dt_bias", "const float * a_log",
         "float * beta_dst", "float * gate_dst",
         "u32 n_half", "u32 k", "u32 b_n", "u32 c_n", "u32 beta_first", "u64 a_nb1"], r"""
    __attribute__((address_space(3), aligned(16))) static float lds_red[4];
    const u32 lane = LID_X() & 31u;
    const u32 wid  = LID_X() >> 5;
    const u32 row  = WG_X();
    if (row >= n_half * 2u) return;
    const u8 * arow = a + (u64)row * a_nb1;
    const float * bf = (const float *) b;
    const u32 bi_l = lane >> 2;
    const u32 g    = lane & 3u;
    const u32 nblocks = k >> 5;
    const u32 nsteps  = nblocks >> 3;
    float acc = 0.0f;
    for (u32 s = wid; s < nsteps; s += 4u) {
        u32 bi = s * 8u + bi_l;
        const u8 * p0 = arow + (u64)bi * 34u;
        u16 d0 = *(const u16_u *)p0;
        u32 q0a = *(const u32_u *)(p0 + 2u + g * 8u);
        u32 q0b = *(const u32_u *)(p0 + 6u + g * 8u);
        f32x4 va = *(const f32x4 *)(bf + bi * 32u + g * 8u);
        f32x4 vb = *(const f32x4 *)(bf + bi * 32u + g * 8u + 4u);
        acc += fp16_to_f32(d0) * (
            (float)(i8)q0a*va[0] + (float)(i8)(q0a>>8)*va[1] + (float)(i8)(q0a>>16)*va[2] + (float)(i8)(q0a>>24)*va[3]
          + (float)(i8)q0b*vb[0] + (float)(i8)(q0b>>8)*vb[1] + (float)(i8)(q0b>>16)*vb[2] + (float)(i8)(q0b>>24)*vb[3]);
    }
    if (wid == 0u) {
        for (u32 bi = (nsteps << 3) + bi_l; bi < nblocks; bi += 8u) {
            const u8 * p0 = arow + (u64)bi * 34u;
            u16 d0 = *(const u16_u *)p0;
            u32 q0a = *(const u32_u *)(p0 + 2u + g * 8u);
            u32 q0b = *(const u32_u *)(p0 + 6u + g * 8u);
            f32x4 va = *(const f32x4 *)(bf + bi * 32u + g * 8u);
            f32x4 vb = *(const f32x4 *)(bf + bi * 32u + g * 8u + 4u);
            acc += fp16_to_f32(d0) * (
                (float)(i8)q0a*va[0] + (float)(i8)(q0a>>8)*va[1] + (float)(i8)(q0a>>16)*va[2] + (float)(i8)(q0a>>24)*va[3]
              + (float)(i8)q0b*vb[0] + (float)(i8)(q0b>>8)*vb[1] + (float)(i8)(q0b>>16)*vb[2] + (float)(i8)(q0b>>24)*vb[3]);
        }
    }
    float wsum = warp_sum_(acc, lane);
    if (lane == 0u) lds_red[wid] = wsum;
    BARRIER();
    if (LID_X() == 0u) {
        float res = lds_red[0] + lds_red[1] + lds_red[2] + lds_red[3];
        const bool is_beta = beta_first ? (row < n_half) : (row >= n_half);
        const u32 idx = (row < n_half) ? row : (row - n_half);
        if (is_beta) {
            beta_dst[idx] = 1.0f / (1.0f + fast_expf_(-res));
        } else {
            float x = res + dt_bias[idx % b_n];
            float sp = (x > 20.0f) ? x : logf(1.0f + fast_expf_(x));
            gate_dst[idx] = sp * a_log[idx % c_n];
        }
    }
"""))

    out.append(emit_kernel("k_mv_swiglu_bf16", sw_params, r"""
    const u32 lane = LID_X() & 31u;
    const u32 wid = LID_X() >> 5;
    const u32 row = uni_u32_(WG_X() * 4u + wid);
    if (row >= n) return;
    const u8 * a0 = ag + (u64)row * ag_nb1, * a1 = au + (u64)row * au_nb1;
    const float * bf = (const float *) b;
    const u32x4 * av0 = (const u32x4 *) a0, * av1 = (const u32x4 *) a1;
    const f32x4 * bv = (const f32x4 *) bf;
    const u32 nsteps = k >> 8;
    const u32 s_rot = (nsteps >= 8u) ? ((row * 3u) & 7u) : 0u;
    float g0 = 0.0f, u0 = 0.0f;
    u32 s = 0u;
    for (; s + 1u < nsteps; s += 2u) {
        u32 s0 = s + s_rot; if (s0 >= nsteps) s0 -= nsteps;
        u32 s1 = s0 + 1u; if (s1 >= nsteps) s1 -= nsteps;
        u32 i0 = s0 * 32u + lane, i1 = s1 * 32u + lane;
        u32x4 w00 = av0[i0], w01 = av0[i1], w10 = av1[i0], w11 = av1[i1];
        f32x4 b0a = bv[i0*2u], b0b = bv[i0*2u+1u], b1a = bv[i1*2u], b1b = bv[i1*2u+1u];
        g0 += bf16_to_f32((u16)w00[0])*b0a[0] + bf16_to_f32((u16)(w00[0]>>16))*b0a[1] + bf16_to_f32((u16)w00[1])*b0a[2] + bf16_to_f32((u16)(w00[1]>>16))*b0a[3]
            + bf16_to_f32((u16)w00[2])*b0b[0] + bf16_to_f32((u16)(w00[2]>>16))*b0b[1] + bf16_to_f32((u16)w00[3])*b0b[2] + bf16_to_f32((u16)(w00[3]>>16))*b0b[3];
        u0 += bf16_to_f32((u16)w10[0])*b0a[0] + bf16_to_f32((u16)(w10[0]>>16))*b0a[1] + bf16_to_f32((u16)w10[1])*b0a[2] + bf16_to_f32((u16)(w10[1]>>16))*b0a[3]
            + bf16_to_f32((u16)w10[2])*b0b[0] + bf16_to_f32((u16)(w10[2]>>16))*b0b[1] + bf16_to_f32((u16)w10[3])*b0b[2] + bf16_to_f32((u16)(w10[3]>>16))*b0b[3];
        g0 += bf16_to_f32((u16)w01[0])*b1a[0] + bf16_to_f32((u16)(w01[0]>>16))*b1a[1] + bf16_to_f32((u16)w01[1])*b1a[2] + bf16_to_f32((u16)(w01[1]>>16))*b1a[3]
            + bf16_to_f32((u16)w01[2])*b1b[0] + bf16_to_f32((u16)(w01[2]>>16))*b1b[1] + bf16_to_f32((u16)w01[3])*b1b[2] + bf16_to_f32((u16)(w01[3]>>16))*b1b[3];
        u0 += bf16_to_f32((u16)w11[0])*b1a[0] + bf16_to_f32((u16)(w11[0]>>16))*b1a[1] + bf16_to_f32((u16)w11[1])*b1a[2] + bf16_to_f32((u16)(w11[1]>>16))*b1a[3]
            + bf16_to_f32((u16)w11[2])*b1b[0] + bf16_to_f32((u16)(w11[2]>>16))*b1b[1] + bf16_to_f32((u16)w11[3])*b1b[2] + bf16_to_f32((u16)(w11[3]>>16))*b1b[3];
    }
    for (; s < nsteps; ++s) {
        u32 s0 = s + s_rot; if (s0 >= nsteps) s0 -= nsteps;
        u32 i0 = s0 * 32u + lane;
        u32x4 w00 = av0[i0], w10 = av1[i0];
        f32x4 b0a = bv[i0*2u], b0b = bv[i0*2u+1u];
        g0 += bf16_to_f32((u16)w00[0])*b0a[0] + bf16_to_f32((u16)(w00[0]>>16))*b0a[1] + bf16_to_f32((u16)w00[1])*b0a[2] + bf16_to_f32((u16)(w00[1]>>16))*b0a[3]
            + bf16_to_f32((u16)w00[2])*b0b[0] + bf16_to_f32((u16)(w00[2]>>16))*b0b[1] + bf16_to_f32((u16)w00[3])*b0b[2] + bf16_to_f32((u16)(w00[3]>>16))*b0b[3];
        u0 += bf16_to_f32((u16)w10[0])*b0a[0] + bf16_to_f32((u16)(w10[0]>>16))*b0a[1] + bf16_to_f32((u16)w10[1])*b0a[2] + bf16_to_f32((u16)(w10[1]>>16))*b0a[3]
            + bf16_to_f32((u16)w10[2])*b0b[0] + bf16_to_f32((u16)(w10[2]>>16))*b0b[1] + bf16_to_f32((u16)w10[3])*b0b[2] + bf16_to_f32((u16)(w10[3]>>16))*b0b[3];
    }
    for (u32 kk = (nsteps << 8) + lane; kk < k; kk += 32u) {
        float bv_ = bf[kk];
        g0 += bf16_to_f32(((const u16 *)a0)[kk]) * bv_;
        u0 += bf16_to_f32(((const u16 *)a1)[kk]) * bv_;
    }
    float sg, su, d2, d3;
    warp_sum4_(&sg, &su, &d2, &d3, g0, u0, 0.0f, 0.0f, lane);
    if (lane == 0u) *(float *)(c + (u64)row * c_nb0) = (sg / (1.0f + fast_expf_(-sg))) * su;
"""))
    out.append(emit_kernel("k_mv_swiglu_q8_0", sw_params, r"""
    const u32 lane = LID_X() & 31u;
    const u32 wid = LID_X() >> 5;
    const u32 row = uni_u32_(WG_X() * 4u + wid);
    if (row >= n) return;
    const u8 * a0 = ag + (u64)row * ag_nb1, * a1 = au + (u64)row * au_nb1;
    const float * bf = (const float *) b;
    const u32 bi_l = lane >> 1, g2 = lane & 1u, nblocks = k >> 5;
    const u32 nsteps = nblocks >> 4;
    float g0 = 0.0f, u0 = 0.0f;
    #define Q8_SW2L_ONE_(DG_, DU_, QG_, QU_, BP_) do { \
        f32x4 v0_ = *(const f32x4 *)((BP_) + 0u), v1_ = *(const f32x4 *)((BP_) + 4u); \
        f32x4 v2_ = *(const f32x4 *)((BP_) + 8u), v3_ = *(const f32x4 *)((BP_) + 12u); \
        float vs_ = 128.0f * ((v0_[0]+v0_[1]+v0_[2]+v0_[3]) + (v1_[0]+v1_[1]+v1_[2]+v1_[3]) \
                            + (v2_[0]+v2_[1]+v2_[2]+v2_[3]) + (v3_[0]+v3_[1]+v3_[2]+v3_[3])); \
        float sg_ = dot4_u8_f32x4_((QG_)[0]^0x80808080u, v0_) + dot4_u8_f32x4_((QG_)[1]^0x80808080u, v1_) \
                  + dot4_u8_f32x4_((QG_)[2]^0x80808080u, v2_) + dot4_u8_f32x4_((QG_)[3]^0x80808080u, v3_) - vs_; \
        float su_ = dot4_u8_f32x4_((QU_)[0]^0x80808080u, v0_) + dot4_u8_f32x4_((QU_)[1]^0x80808080u, v1_) \
                  + dot4_u8_f32x4_((QU_)[2]^0x80808080u, v2_) + dot4_u8_f32x4_((QU_)[3]^0x80808080u, v3_) - vs_; \
        g0 += fp16_to_f32(DG_) * sg_; \
        u0 += fp16_to_f32(DU_) * su_; \
    } while (0)
    for (u32 s = 0u; s < nsteps; ++s) {
        u32 b0 = s*16u+bi_l;
        const u8 * p00 = a0+(u64)b0*34u, * p10 = a1+(u64)b0*34u;
        u16 d00=*(const u16_u*)p00, d10=*(const u16_u*)p10;
        u32x4 q00=*(const u32x4_u*)(p00+2u+g2*16u), q10=*(const u32x4_u*)(p10+2u+g2*16u);
        Q8_SW2L_ONE_(d00, d10, q00, q10, bf + b0*32u + g2*16u);
    }
    for (u32 b0 = (nsteps << 4) + bi_l; b0 < nblocks; b0 += 16u) {
        const u8 * p00 = a0+(u64)b0*34u, * p10 = a1+(u64)b0*34u;
        u16 d00=*(const u16_u*)p00, d10=*(const u16_u*)p10;
        u32x4 q00=*(const u32x4_u*)(p00+2u+g2*16u), q10=*(const u32x4_u*)(p10+2u+g2*16u);
        Q8_SW2L_ONE_(d00, d10, q00, q10, bf + b0*32u + g2*16u);
    }
    #undef Q8_SW2L_ONE_
    float sg, su, d2, d3;
    warp_sum4_(&sg, &su, &d2, &d3, g0, u0, 0.0f, 0.0f, lane);
    if (lane == 0u) *(float *)(c + (u64)row * c_nb0) = (sg / (1.0f + fast_expf_(-sg))) * su;
"""))
    # Low-VGPR 8-lanes/superblock Q4_K Gate+Up+SwiGLU (1-step loop -> ~64 VGPRs!)
    q4k_sw_body = r"""
    const u32 nblocks = k >> 8;
    const u32 nsteps = nblocks >> 2;
    const u32 sb = lane >> 3;
    const u32 g = lane & 7u;
    const u32 chunk = g >> 1;
    const u32 half = g & 1u;
    const u32 sc_sh = (chunk & 1u) * 16u;
    const u32 q_off = 16u + chunk * 32u + half * 16u;
    const u32 b_off = chunk * 64u + half * 16u;
    float g0 = 0.0f, u0 = 0.0f;
    #define Q4K_SW8L_ONE_(HG_, QG_, HU_, QU_, BP_) do { \
        u32 scg0_, mg0_, scg1_, mg1_, scu0_, mu0_, scu1_, mu1_; \
        if (chunk < 2u) { \
            scg0_ = ((HG_)[1] >> sc_sh) & 63u; scg1_ = ((HG_)[1] >> (sc_sh + 8u)) & 63u; \
            mg0_  = ((HG_)[2] >> sc_sh) & 63u; mg1_  = ((HG_)[2] >> (sc_sh + 8u)) & 63u; \
            scu0_ = ((HU_)[1] >> sc_sh) & 63u; scu1_ = ((HU_)[1] >> (sc_sh + 8u)) & 63u; \
            mu0_  = ((HU_)[2] >> sc_sh) & 63u; mu1_  = ((HU_)[2] >> (sc_sh + 8u)) & 63u; \
        } else { \
            u32 bhg_ = (HG_)[3] >> sc_sh, bsg_ = (HG_)[1] >> sc_sh, bmg_ = (HG_)[2] >> sc_sh; \
            scg0_ = (bhg_ & 15u) | ((bsg_ >> 2) & 48u); mg0_ = ((bhg_ >> 4) & 15u) | ((bmg_ >> 2) & 48u); \
            scg1_ = ((bhg_ >> 8) & 15u) | ((bsg_ >> 10) & 48u); mg1_ = ((bhg_ >> 12) & 15u) | ((bmg_ >> 10) & 48u); \
            u32 bhu_ = (HU_)[3] >> sc_sh, bsu_ = (HU_)[1] >> sc_sh, bmu_ = (HU_)[2] >> sc_sh; \
            scu0_ = (bhu_ & 15u) | ((bsu_ >> 2) & 48u); mu0_ = ((bhu_ >> 4) & 15u) | ((bmu_ >> 2) & 48u); \
            scu1_ = ((bhu_ >> 8) & 15u) | ((bsu_ >> 10) & 48u); mu1_ = ((bhu_ >> 12) & 15u) | ((bmu_ >> 10) & 48u); \
        } \
        float sg_lo_ = 0.0f, sg_hi_ = 0.0f, su_lo_ = 0.0f, su_hi_ = 0.0f, blo_s_ = 0.0f, bhi_s_ = 0.0f; \
        const float * bbase_ = (BP_); \
        _Pragma("unroll") \
        for (u32 w_ = 0u; w_ < 4u; ++w_) { \
            f32x4 bl_ = *(const f32x4 *)(bbase_ + w_ * 4u); \
            f32x4 bh_ = *(const f32x4 *)(bbase_ + 32u + w_ * 4u); \
            u32 qgw_ = (QG_)[w_], quw_ = (QU_)[w_]; \
            sg_lo_ += dot4_u8_f32x4_(qgw_ & 0x0f0f0f0fu, bl_); \
            sg_hi_ += dot4_u8_f32x4_((qgw_ >> 4) & 0x0f0f0f0fu, bh_); \
            su_lo_ += dot4_u8_f32x4_(quw_ & 0x0f0f0f0fu, bl_); \
            su_hi_ += dot4_u8_f32x4_((quw_ >> 4) & 0x0f0f0f0fu, bh_); \
            blo_s_ += bl_[0] + bl_[1] + bl_[2] + bl_[3]; \
            bhi_s_ += bh_[0] + bh_[1] + bh_[2] + bh_[3]; \
        } \
        g0 += fp16_to_f32((u16)(HG_)[0]) * ((float)scg0_ * sg_lo_ + (float)scg1_ * sg_hi_) \
            - fp16_to_f32((u16)((HG_)[0] >> 16)) * ((float)mg0_ * blo_s_ + (float)mg1_ * bhi_s_); \
        u0 += fp16_to_f32((u16)(HU_)[0]) * ((float)scu0_ * su_lo_ + (float)scu1_ * su_hi_) \
            - fp16_to_f32((u16)((HU_)[0] >> 16)) * ((float)mu0_ * blo_s_ + (float)mu1_ * bhi_s_); \
    } while (0)
    for (u32 s = step_start; s < nsteps; s += step_inc) {
        u32 i0 = s * 4u + sb;
        const u8 * pg0 = a0 + (u64)i0 * 144u, * pu0 = a1 + (u64)i0 * 144u;
        u32x4 hg0 = *(const u32x4_u *)pg0, hu0 = *(const u32x4_u *)pu0;
        u32x4 qg0 = *(const u32x4_u *)(pg0 + q_off), qu0 = *(const u32x4_u *)(pu0 + q_off);
        Q4K_SW8L_ONE_(hg0, qg0, hu0, qu0, bf + i0 * 256u + b_off);
    }
    if (step_start == 0u) {
        u32 i0 = (nsteps << 2) + sb;
        if (i0 < nblocks) {
            const u8 * pg0 = a0 + (u64)i0 * 144u, * pu0 = a1 + (u64)i0 * 144u;
            u32x4 hg0 = *(const u32x4_u *)pg0, hu0 = *(const u32x4_u *)pu0;
            u32x4 qg0 = *(const u32x4_u *)(pg0 + q_off), qu0 = *(const u32x4_u *)(pu0 + q_off);
            Q4K_SW8L_ONE_(hg0, qg0, hu0, qu0, bf + i0 * 256u + b_off);
        }
    }
    #undef Q4K_SW8L_ONE_
"""
    out.append(emit_kernel("k_mv_swiglu_q4_k", sw_params, f"""
    const u32 lane = LID_X() & 31u;
    const u32 wid = LID_X() >> 5;
    const u32 row = uni_u32_(WG_X() * 4u + wid);
    if (row >= n) return;
    const u8 * a0 = ag + (u64)row * ag_nb1, * a1 = au + (u64)row * au_nb1;
    const float * bf = (const float *) b;
    const u32 step_start = 0u, step_inc = 1u;
{q4k_sw_body}
    float sg, su, d2, d3;
    warp_sum4_(&sg, &su, &d2, &d3, g0, u0, 0.0f, 0.0f, lane);
    if (lane == 0u) *(float *)(c + (u64)row * c_nb0) = (sg / (1.0f + fast_expf_(-sg))) * su;
"""))
    out.append(emit_kernel("k_mv_sk_swiglu_q4_k", sw_params, f"""
    __attribute__((address_space(3), aligned(16))) static float lds_g[4];
    __attribute__((address_space(3), aligned(16))) static float lds_u[4];
    const u32 lane = LID_X() & 31u;
    const u32 wid  = uni_u32_(LID_X() >> 5);
    const u32 row  = WG_X();
    if (row >= n) return;
    const u8 * a0 = ag + (u64)row * ag_nb1, * a1 = au + (u64)row * au_nb1;
    const float * bf = (const float *) b;
    const u32 step_start = wid, step_inc = 4u;
{q4k_sw_body}
    float sg, su, d2, d3;
    warp_sum4_(&sg, &su, &d2, &d3, g0, u0, 0.0f, 0.0f, lane);
    if (lane == 0u) {{ lds_g[wid] = sg; lds_u[wid] = su; }}
    BARRIER();
    if (LID_X() == 0u) {{
        float tg = lds_g[0] + lds_g[1] + lds_g[2] + lds_g[3];
        float tu = lds_u[0] + lds_u[1] + lds_u[2] + lds_u[3];
        *(float *)(c + (u64)row * c_nb0) = (tg / (1.0f + fast_expf_(-tg))) * tu;
    }}
"""))
    return out

def emit_fast_mm_tiled_kernels():
    # Scalar-register GEMM tiles using conflict-free scalar LDS loads:
    #   lanes are 32 rows (TM = BM/32 rows per lane), warps are 8-token groups
    #   (TN = 8 tokens per lane).  A weights are loaded with one conflict-free
    #   scalar load per row group; B activations with scalar broadcast loads.
    #   No ds_load_b128 in the inner loop (that costs 4+ cycles per instruction).
    out = []
    configs = [
        ("", 64, 64, 256),
        ("128x64_", 128, 64, 256),
        ("128_", 128, 128, 512),
    ]
    for name_prefix, BM, BN, THREADS in configs:
        for tname in ("f16", "q8_0"):
            WARPS = THREADS // 32
            TM = BM // 32  # 2 or 4
            TN = 8
            A_TILE = 32 * BM
            # --- A staging code ---
            if tname == "f16":
                if THREADS == 256:
                    passes = (BM * 4) // THREADS  # 1 for BM64, 2 for BM128
                    a_stage = f"""
        #pragma clang loop unroll(disable)
        for (u32 pp = 0u; pp < {passes}u; ++pp) {{
            u32 srow_l = (tid >> 2) + pp * 64u;
            u32 srow = m_tile * {BM}u + srow_l;
            u32 spart = tid & 3u;
            const u8 * ap = a + (u64) srow * a_nb1 + (u64) kbase * 2u + (u64) spart * 16u;
            u32x4 raw = *(const u32x4 *) ap;
            u32 q0 = raw[0], q1 = raw[1], q2 = raw[2], q3 = raw[3];
            u32 k0 = spart * 8u;
            lds_tile[(k0 + 0u) * {BM}u + (srow_l ^ (k0 + 0u))] = fp16_to_f32((u16) q0);
            lds_tile[(k0 + 1u) * {BM}u + (srow_l ^ (k0 + 1u))] = fp16_to_f32((u16) (q0 >> 16));
            lds_tile[(k0 + 2u) * {BM}u + (srow_l ^ (k0 + 2u))] = fp16_to_f32((u16) q1);
            lds_tile[(k0 + 3u) * {BM}u + (srow_l ^ (k0 + 3u))] = fp16_to_f32((u16) (q1 >> 16));
            lds_tile[(k0 + 4u) * {BM}u + (srow_l ^ (k0 + 4u))] = fp16_to_f32((u16) q2);
            lds_tile[(k0 + 5u) * {BM}u + (srow_l ^ (k0 + 5u))] = fp16_to_f32((u16) (q2 >> 16));
            lds_tile[(k0 + 6u) * {BM}u + (srow_l ^ (k0 + 6u))] = fp16_to_f32((u16) q3);
            lds_tile[(k0 + 7u) * {BM}u + (srow_l ^ (k0 + 7u))] = fp16_to_f32((u16) (q3 >> 16));
        }}
"""
                else:
                    a_stage = f"""
        {{
            u32 srow_l = tid >> 2;
            u32 srow = m_tile * 128u + srow_l;
            u32 spart = tid & 3u;
            const u8 * ap = a + (u64) srow * a_nb1 + (u64) kbase * 2u + (u64) spart * 16u;
            u32x4 raw = *(const u32x4 *) ap;
            u32 q0 = raw[0], q1 = raw[1], q2 = raw[2], q3 = raw[3];
            u32 k0 = spart * 8u;
            lds_tile[(k0 + 0u) * 128u + (srow_l ^ (k0 + 0u))] = fp16_to_f32((u16) q0);
            lds_tile[(k0 + 1u) * 128u + (srow_l ^ (k0 + 1u))] = fp16_to_f32((u16) (q0 >> 16));
            lds_tile[(k0 + 2u) * 128u + (srow_l ^ (k0 + 2u))] = fp16_to_f32((u16) q1);
            lds_tile[(k0 + 3u) * 128u + (srow_l ^ (k0 + 3u))] = fp16_to_f32((u16) (q1 >> 16));
            lds_tile[(k0 + 4u) * 128u + (srow_l ^ (k0 + 4u))] = fp16_to_f32((u16) q2);
            lds_tile[(k0 + 5u) * 128u + (srow_l ^ (k0 + 5u))] = fp16_to_f32((u16) (q2 >> 16));
            lds_tile[(k0 + 6u) * 128u + (srow_l ^ (k0 + 6u))] = fp16_to_f32((u16) q3);
            lds_tile[(k0 + 7u) * 128u + (srow_l ^ (k0 + 7u))] = fp16_to_f32((u16) (q3 >> 16));
        }}
"""
            else:
                rows_per_warp = BM // WARPS
                a_stage = f"""
        const u32 lane_s = tid & 31u;
        const u32 wid_s = tid >> 5;
        #pragma clang loop unroll(disable)
        for (u32 pp = 0u; pp < {rows_per_warp}u; ++pp) {{
            u32 row_l = wid_s * {rows_per_warp}u + pp;
            u32 srow8 = m_tile * {BM}u + row_l;
            const u8 * blkp = a + (u64) srow8 * a_nb1 + (u64) (kbase >> 5) * 34u;
            float dsc = fp16_to_f32(*(const u16 *) blkp);
            i8 qv = (i8) blkp[2u + lane_s];
            lds_tile[lane_s * {BM}u + (row_l ^ lane_s)] = dsc * (float) qv;
        }}
"""
            # --- accumulator declarations and FMA code ---
            acc_decl = []
            for j in range(TM):
                for t in range(TN):
                    acc_decl.append(f"    float acc_{j}_{t} = 0.0f;")
            # B values loads: scalar broadcast with swizzle (kk<<1)&(BN-1)
            a_loads = []
            for j in range(TM):
                a_loads.append(f"            float w{j} = apc[kk * {BM}u + (({j*32}u + lane) ^ kk)];")
            b_loads = []
            for t in range(TN):
                b_loads.append(f"            float b{t} = bp[kk * {BN}u + ((warp_n * 8u + {t}u) ^ ((kk << 1) & {BN-1}u))];")
            fmas = []
            for j in range(TM):
                for t in range(TN):
                    fmas.append(f"            acc_{j}_{t} += w{j} * b{t};")
            # B staging
            b_stage = f"""
        const float * bptr = (const float *) (b + (u64) stok * b_nb1 + (u64) (kbase + spart * 4u) * 4u);
        f32x4 bv0 = *(const f32x4 *) bptr;
        f32x4 bv1 = *(const f32x4 *) (bptr + 16u);
        #pragma unroll
        for (u32 jj = 0u; jj < 4u; ++jj) {{
            u32 kk0 = spart * 4u + jj;
            u32 kk1 = 16u + spart * 4u + jj;
            lds_tile[{A_TILE}u + kk0 * {BN}u + (stok_l ^ ((kk0 << 1) & {BN-1}u))] = bv0[jj];
            lds_tile[{A_TILE}u + kk1 * {BN}u + (stok_l ^ ((kk1 << 1) & {BN-1}u))] = bv1[jj];
        }}
"""
            # stores
            store_lines = []
            for j in range(TM):
                for t in range(TN):
                    store_lines.append(
                        f"        *(float *) (c + (u64)(ctok0 + {t}u) * c_nb1 + (u64)(crow{j}) * c_nb0) = acc_{j}_{t};")
            store_code = "\n".join(store_lines)
            # note store uses crow{j} defined per row group
            body = f"""
    __attribute__((address_space(3), aligned(16))) static float lds_tile[{A_TILE + 32*BN}];
    const u32 tid = LID_X();
    const u32 wid = tid >> 5;
    const u32 lane = tid & 31u;
    const u32 stok_l = tid >> 2;
    const u32 spart = tid & 3u;
    const u32 m_tiles = n >> {6 if BM == 64 else 7};
    const u64 wg = (u64) WG_X();
    const u32 m_tile = (u32) (wg % m_tiles);
    const u32 tok_tile = (u32) (wg / m_tiles);
    const u32 stok = tok_tile * {BN}u + stok_l;
    const u32 warp_n = wid;
    const u32 ctok0 = tok_tile * {BN}u + warp_n * 8u;
    const u32 crow0 = m_tile * {BM}u + lane;
    const u32 crow1 = m_tile * {BM}u + 32u + lane;
    const u32 crow2 = m_tile * {BM}u + 64u + lane;
    const u32 crow3 = m_tile * {BM}u + 96u + lane;
{chr(10).join(acc_decl)}
    for (u32 kbase = 0u; kbase < k; kbase += 32u) {{
{a_stage}{b_stage}
        BARRIER();
        const float * apc = lds_tile;
        const float * bp = lds_tile + {A_TILE}u;
        for (u32 kk = 0u; kk < 32u; ++kk) {{
{chr(10).join(a_loads)}
{chr(10).join(b_loads)}
{chr(10).join(fmas)}
        }}
        BARRIER();
    }}
{store_code}
"""
            params = ["const u8 * a", "const u8 * b", "u8 * c",
                      "u32 n", "u32 k",
                      "u64 a_nb1", "u64 b_nb1", "u64 c_nb0", "u64 c_nb1"]
            kname = f"k_gemm_{tname}" if not name_prefix else f"k_gemm{name_prefix}{tname}"
            out.append(emit_kernel(kname, params, body))
    return out


def emit_wmma_gemm_kernels():
    # Strix Halo (gfx1151 / RDNA 3.5 / Radeon 8060S) peak-throughput WMMA GEMM suite:
    #  - Pre-converts B (F32 -> padded F16) into GPU-written MALL cache (900 GB/s, zero pow2 stride aliasing!)
    #  - Single-buffered BK=64 LDS (32KB exact for 128x128 -> 2 WGs/CU = 16 waves/CU, 0 spills!)
    #  - Bank-conflict-free 16-elem contiguous fragment XOR swizzle: sf = (ks>>4) ^ (r&3)
    #  - Double-buffered fb[0]/fb[1] LDS fragment loads (eliminates all lgkmcnt stalls between WMMAs!)
    #  - Interleaved per-slice global prefetch + s_setprio(1/0) around v_wmma_f32_16x16x16_f16_w32
    #  - 2D L2/MALL block schedule (GroupSize = 8) with lockstep k_off = (grp_id * 3u) & 7u
    #  - Covers ALL 30 GGML weight formats
    out = []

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
        *dp = *(const u32x4 *)(sp + (u64)k0 * 2u);
    } else if (btype == 2u && k0 + 8u <= k) {
        u32x4 r0 = *(const u32x4 *)(sp + (u64)k0 * 2u);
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
        f32x4 v0 = *(const f32x4 *)(fp + k0);
        f32x4 v1 = *(const f32x4 *)(fp + k0 + 4u);
        *dp = (u32x4){pack_bf16x2_(v0[0],v0[1]), pack_bf16x2_(v0[2],v0[3]),
                      pack_bf16x2_(v1[0],v1[1]), pack_bf16x2_(v1[2],v1[3])};
    } else if (btype == 2u && k0 + 8u <= k) {
        *dp = *(const u32x4 *)(sp + (u64)k0 * 2u);
    } else if (btype == 1u && k0 + 8u <= k) {
        u32x4 r0 = *(const u32x4 *)(sp + (u64)k0 * 2u);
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
    out.append(emit_kernel("k_pack_b_f32_to_f16_pad",
        ["const u8 * src", "u8 * dst", "u32 m", "u32 k", "u32 k_pad", "u32 batch2", "u32 batch3",
         "u64 s_nb1", "u64 s_nb2", "u64 s_nb3", "u64 d_nb1", "u64 d_nb2", "u64 d_nb3"], r"""
    const u32 col8 = WG_X() * 32u + (LID_X() & 31u);
    const u32 row = WG_Y() * 8u + (LID_X() >> 5);
    const u32 k0 = col8 * 8u;
    if (row >= m || k0 >= k_pad) return;
    const u32 bz = WG_Z();
    const u32 b2 = (bz == 0u) ? 0u : (bz % batch2);
    const u32 b3 = (bz == 0u) ? 0u : (bz / batch2);
    const float * sp = (const float *)(src + (u64) row * s_nb1 + (u64) b2 * s_nb2 + (u64) b3 * s_nb3);
    u32x4 * dp = (u32x4 *)(dst + (u64) row * d_nb1 + (u64) b2 * d_nb2 + (u64) b3 * d_nb3 + (u64) k0 * 2u);
    if (k0 + 8u <= k) {
        f32x4 v0 = *(const f32x4 *)(sp + k0);
        f32x4 v1 = *(const f32x4 *)(sp + k0 + 4u);
        *dp = (u32x4){pack_f16x2_(v0[0], v0[1]), pack_f16x2_(v0[2], v0[3]),
                      pack_f16x2_(v1[0], v1[1]), pack_f16x2_(v1[2], v1[3])};
    } else {
        float f0=(k0+0u<k)?sp[k0+0u]:0.0f, f1=(k0+1u<k)?sp[k0+1u]:0.0f;
        float f2=(k0+2u<k)?sp[k0+2u]:0.0f, f3=(k0+3u<k)?sp[k0+3u]:0.0f;
        float f4=(k0+4u<k)?sp[k0+4u]:0.0f, f5=(k0+5u<k)?sp[k0+5u]:0.0f;
        float f6=(k0+6u<k)?sp[k0+6u]:0.0f, f7=(k0+7u<k)?sp[k0+7u]:0.0f;
        *dp = (u32x4){pack_f16x2_(f0, f1), pack_f16x2_(f2, f3),
                      pack_f16x2_(f4, f5), pack_f16x2_(f6, f7)};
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
        *dp = *(const u32x4 *)(sp + (u64)k0 * 2u);
    } else if (btype == 1u && k0 + 8u <= k) {
        u32x4 r0 = *(const u32x4 *)(sp + (u64)k0 * 2u);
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
    out.append(emit_kernel("k_pack_b_f32_to_bf16_pad",
        ["const u8 * src", "u8 * dst", "u32 m", "u32 k", "u32 k_pad", "u32 batch2", "u32 batch3",
         "u64 s_nb1", "u64 s_nb2", "u64 s_nb3", "u64 d_nb1", "u64 d_nb2", "u64 d_nb3"], r"""
    const u32 col8 = WG_X() * 32u + (LID_X() & 31u);
    const u32 row = WG_Y() * 8u + (LID_X() >> 5);
    const u32 k0 = col8 * 8u;
    if (row >= m || k0 >= k_pad) return;
    const u32 bz = WG_Z();
    const u32 b2 = (bz == 0u) ? 0u : (bz % batch2);
    const u32 b3 = (bz == 0u) ? 0u : (bz / batch2);
    const float * sp = (const float *)(src + (u64) row * s_nb1 + (u64) b2 * s_nb2 + (u64) b3 * s_nb3);
    u32x4 * dp = (u32x4 *)(dst + (u64) row * d_nb1 + (u64) b2 * d_nb2 + (u64) b3 * d_nb3 + (u64) k0 * 2u);
    if (k0 + 8u <= k) {
        f32x4 v0 = *(const f32x4 *)(sp + k0);
        f32x4 v1 = *(const f32x4 *)(sp + k0 + 4u);
        *dp = (u32x4){pack_bf16x2_(v0[0], v0[1]), pack_bf16x2_(v0[2], v0[3]),
                      pack_bf16x2_(v1[0], v1[1]), pack_bf16x2_(v1[2], v1[3])};
    } else {
        float f0=(k0+0u<k)?sp[k0+0u]:0.0f, f1=(k0+1u<k)?sp[k0+1u]:0.0f;
        float f2=(k0+2u<k)?sp[k0+2u]:0.0f, f3=(k0+3u<k)?sp[k0+3u]:0.0f;
        float f4=(k0+4u<k)?sp[k0+4u]:0.0f, f5=(k0+5u<k)?sp[k0+5u]:0.0f;
        float f6=(k0+6u<k)?sp[k0+6u]:0.0f, f7=(k0+7u<k)?sp[k0+7u]:0.0f;
        *dp = (u32x4){pack_bf16x2_(f0, f1), pack_bf16x2_(f2, f3),
                      pack_bf16x2_(f4, f5), pack_bf16x2_(f6, f7)};
    }
"""))

    # Fast 8-elem/thread pre-dequant A -> odd-256B padded FP16 kernels for large-M (M >= 1024) 128x256 WMMA GEMM
    def _emit_pack_a_f16(tname, dequant8_body):
        body = f"""
    const u32 col8 = WG_X() * 32u + (LID_X() & 31u);
    const u32 row = WG_Y() * 8u + (LID_X() >> 5);
    const u32 k0 = col8 * 8u;
    if (row >= n || k0 >= k_pad) return;
    u32x4 * dp = (u32x4 *)(dst + (u64) row * d_nb1 + (u64) k0 * 2u);
    if (k0 < k) {{
        const u8 * row_p = src + (u64) row * s_nb1;
{dequant8_body}
        *dp = val;
    }} else {{
        *dp = (u32x4){{0, 0, 0, 0}};
    }}
"""
        out.append(emit_kernel(f"k_pack_a_{tname}_to_f16_pad",
            ["const u8 * src", "u8 * dst", "u32 n", "u32 k", "u32 k_pad", "u64 s_nb1", "u64 d_nb1"], body))

    _emit_pack_a_f16("f8_e4m3", """
        u32 w0 = *(const u32_u *)(row_p + k0), w1 = *(const u32_u *)(row_p + k0 + 4u);
        u32x4 val = (u32x4){
            f8_e4m3_to_h16_fast_(w0 & 255u) | (f8_e4m3_to_h16_fast_((w0 >> 8) & 255u) << 16),
            f8_e4m3_to_h16_fast_((w0 >> 16) & 255u) | (f8_e4m3_to_h16_fast_(w0 >> 24) << 16),
            f8_e4m3_to_h16_fast_(w1 & 255u) | (f8_e4m3_to_h16_fast_((w1 >> 8) & 255u) << 16),
            f8_e4m3_to_h16_fast_((w1 >> 16) & 255u) | (f8_e4m3_to_h16_fast_(w1 >> 24) << 16)};""")

    _emit_pack_a_f16("q5_0", """
        const u8 * bp = row_p + (u64)(k0 >> 5) * 22u;
        const u32 g4 = (k0 >> 3) & 3u;
        f16 dh = *(const f16_u *)bp;
        u32 qh = (*(const u32_u *)(bp + 2u)) >> (g4 * 8u);
        const u8 * qp = bp + 6u + (g4 & 1u) * 8u;
        u32 sh = (g4 & 2u) ? 4u : 0u;
        u32 w0 = (*(const u32_u *)qp) >> sh, w1 = (*(const u32_u *)(qp + 4u)) >> sh;
        u32x4 val = (u32x4){
            pack_f16_mul_i8_(dh,(i8)((i32)((w0&15u)|((qh&1u)<<4))-16),(i8)((i32)(((w0>>8)&15u)|(((qh>>1)&1u)<<4))-16)),
            pack_f16_mul_i8_(dh,(i8)((i32)(((w0>>16)&15u)|(((qh>>2)&1u)<<4))-16),(i8)((i32)(((w0>>24)&15u)|(((qh>>3)&1u)<<4))-16)),
            pack_f16_mul_i8_(dh,(i8)((i32)((w1&15u)|(((qh>>4)&1u)<<4))-16),(i8)((i32)(((w1>>8)&15u)|(((qh>>5)&1u)<<4))-16)),
            pack_f16_mul_i8_(dh,(i8)((i32)(((w1>>16)&15u)|(((qh>>6)&1u)<<4))-16),(i8)((i32)(((w1>>24)&15u)|(((qh>>7)&1u)<<4))-16))};""")

    _emit_pack_a_f16("q5_1", """
        const u8 * bp = row_p + (u64)(k0 >> 5) * 24u;
        const u32 g4 = (k0 >> 3) & 3u;
        f16 dh = *(const f16_u *)bp, mh = *(const f16_u *)(bp + 2u);
        f16x2 dv = {dh, dh}, mv = {mh, mh};
        u32 qh = (*(const u32_u *)(bp + 4u)) >> (g4 * 8u);
        const u8 * qp = bp + 8u + (g4 & 1u) * 8u;
        u32 sh = (g4 & 2u) ? 4u : 0u;
        u32 w0 = (*(const u32_u *)qp) >> sh, w1 = (*(const u32_u *)(qp + 4u)) >> sh;
        u32x4 val = (u32x4){
            pack_f16_fma_u4_(dv, mv, (w0&15u)|((qh&1u)<<4), ((w0>>8)&15u)|(((qh>>1)&1u)<<4)),
            pack_f16_fma_u4_(dv, mv, ((w0>>16)&15u)|(((qh>>2)&1u)<<4), ((w0>>24)&15u)|(((qh>>3)&1u)<<4)),
            pack_f16_fma_u4_(dv, mv, (w1&15u)|(((qh>>4)&1u)<<4), ((w1>>8)&15u)|(((qh>>5)&1u)<<4)),
            pack_f16_fma_u4_(dv, mv, ((w1>>16)&15u)|(((qh>>6)&1u)<<4), ((w1>>24)&15u)|(((qh>>7)&1u)<<4))};""")

    _emit_pack_a_f16("q3_k", """
        const u8 * bp = row_p + (u64)(k0 >> 8) * 110u;
        const u32 off = k0 & 255u, h = off >> 7, jl = off & 127u, j4 = jl >> 5, pos = jl & 31u;
        const u32 g = h * 8u + j4 * 2u + (pos >> 4);
        u32 sc_lo = (g < 8u) ? ((u32)bp[96u + g] & 15u) : ((u32)bp[96u + (g - 8u)] >> 4);
        u32 sc_hi = ((u32)bp[104u + (g & 3u)] >> (2u * (g >> 2))) & 3u;
        i32 sc = (i32)(sc_lo | (sc_hi << 4)) - 32;
        f16 dsh = (*(const f16_u *)(bp + 108u)) * (f16)sc;
        u32 q0 = (*(const u32_u *)(bp + 32u + h*32u + pos)) >> (2u * j4);
        u32 q1 = (*(const u32_u *)(bp + 36u + h*32u + pos)) >> (2u * j4);
        u32 h0 = *(const u32_u *)(bp + pos), h1 = *(const u32_u *)(bp + pos + 4u);
        u32 mb = 1u << (h * 4u + j4);
        u32x4 val = (u32x4){
            pack_f16_mul_i8_(dsh, (i8)((i32)(q0&3u)-((h0&mb)?0:4)), (i8)((i32)((q0>>8)&3u)-(((h0>>8)&mb)?0:4))),
            pack_f16_mul_i8_(dsh, (i8)((i32)((q0>>16)&3u)-(((h0>>16)&mb)?0:4)), (i8)((i32)((q0>>24)&3u)-(((h0>>24)&mb)?0:4))),
            pack_f16_mul_i8_(dsh, (i8)((i32)(q1&3u)-((h1&mb)?0:4)), (i8)((i32)((q1>>8)&3u)-(((h1>>8)&mb)?0:4))),
            pack_f16_mul_i8_(dsh, (i8)((i32)((q1>>16)&3u)-(((h1>>16)&mb)?0:4)), (i8)((i32)((q1>>24)&3u)-(((h1>>24)&mb)?0:4)))};""")

    _emit_pack_a_f16("q4_k", """
        const u8 * bp = row_p + (u64)(k0 >> 8) * 144u;
        const u32 off = k0 & 255u, is = off >> 5, chunk = is >> 1, sub = off & 31u;
        u32 sc, mn; get_scale_min_k4((i32)is, bp + 4u, &sc, &mn);
        f16 dsc = (*(const f16_u *)bp) * (f16)(u16)sc;
        f16 dmn = -(*(const f16_u *)(bp + 2u)) * (f16)(u16)mn;
        f16x2 dscv = {dsc, dsc}, dmnv = {dmn, dmn};
        const u8 * qp = bp + 16u + chunk * 32u + sub;
        u32 sh = (is & 1u) ? 4u : 0u;
        u32 w0 = (*(const u32_u *)qp) >> sh, w1 = (*(const u32_u *)(qp + 4u)) >> sh;
        u32x4 val = (u32x4){
            pack_f16_fma_u4_(dscv, dmnv, w0&15u, (w0>>8)&15u),
            pack_f16_fma_u4_(dscv, dmnv, (w0>>16)&15u, (w0>>24)&15u),
            pack_f16_fma_u4_(dscv, dmnv, w1&15u, (w1>>8)&15u),
            pack_f16_fma_u4_(dscv, dmnv, (w1>>16)&15u, (w1>>24)&15u)};""")

    _emit_pack_a_f16("q5_k", """
        const u8 * bp = row_p + (u64)(k0 >> 8) * 176u;
        const u32 off = k0 & 255u, j = off >> 6, is_hi = (off >> 5) & 1u, sbi = j * 2u + is_hi;
        u32 sc, mm; get_scale_min_k4((i32)sbi, bp + 4u, &sc, &mm);
        f16 dsc = (*(const f16_u *)bp) * (f16)(u16)sc;
        f16 dmn = -(*(const f16_u *)(bp + 2u)) * (f16)(u16)mm;
        f16x2 dscv = {dsc, dsc}, dmnv = {dmn, dmn};
        u32 qoff = off & 31u;
        u32 sh = is_hi ? 4u : 0u;
        u32 w0 = (*(const u32_u *)(bp + 48u + j * 32u + qoff)) >> sh;
        u32 w1 = (*(const u32_u *)(bp + 52u + j * 32u + qoff)) >> sh;
        u32 h0 = *(const u32_u *)(bp + 16u + qoff), h1 = *(const u32_u *)(bp + 20u + qoff);
        u32 q0 = (w0 & 0x0f0f0f0fu) | (((h0 >> sbi) & 0x01010101u) << 4);
        u32 q1 = (w1 & 0x0f0f0f0fu) | (((h1 >> sbi) & 0x01010101u) << 4);
        u32x4 val = (u32x4){
            pack_f16_fma_u4_(dscv, dmnv, q0&255u, (q0>>8)&255u),
            pack_f16_fma_u4_(dscv, dmnv, (q0>>16)&255u, q0>>24),
            pack_f16_fma_u4_(dscv, dmnv, q1&255u, (q1>>8)&255u),
            pack_f16_fma_u4_(dscv, dmnv, (q1>>16)&255u, q1>>24)};""")

    _emit_pack_a_f16("q6_k", """
        const u8 * bp = row_p + (u64)(k0 >> 8) * 210u;
        const u32 off = k0 & 255u, h = off >> 7, rem = off & 127u, q_idx = rem >> 5, l0 = rem & 31u;
        f16 dsh = (*(const f16_u *)(bp + 208u)) * (f16)((const i8 *)(bp + 192u))[h * 8u + (rem >> 4)];
        f16 m32 = dsh * (f16)(-32.0f);
        f16x2 dshv = {dsh, dsh}, m32v = {m32, m32};
        const u8 * qlp = bp + h * 64u + ((q_idx & 1u) ? 32u : 0u) + l0;
        const u8 * qhp = bp + 128u + h * 32u + l0;
        const u32 ql_sh = (q_idx >= 2u) ? 4u : 0u, qh_sh = q_idx * 2u;
        u32 ql0 = (*(const u32_u *)qlp) >> ql_sh, ql1 = (*(const u32_u *)(qlp + 4u)) >> ql_sh;
        u32 qh0 = (*(const u32_u *)qhp) >> qh_sh, qh1 = (*(const u32_u *)(qhp + 4u)) >> qh_sh;
        u32 q0 = (ql0 & 0x0f0f0f0fu) | ((qh0 & 0x03030303u) << 4);
        u32 q1 = (ql1 & 0x0f0f0f0fu) | ((qh1 & 0x03030303u) << 4);
        u32x4 val = (u32x4){
            pack_f16_fma_u4_(dshv, m32v, q0&255u, (q0>>8)&255u),
            pack_f16_fma_u4_(dshv, m32v, (q0>>16)&255u, q0>>24),
            pack_f16_fma_u4_(dshv, m32v, q1&255u, (q1>>8)&255u),
            pack_f16_fma_u4_(dshv, m32v, (q1>>16)&255u, q1>>24)};""")

    _emit_pack_a_f16("mxfp4", """
        const u8 * bp = row_p + (u64)(k0 >> 5) * 17u;
        const u32 g4 = (k0 >> 3) & 3u;
        f16 dh = (f16) e8m0_half(bp[0]);
        f16x2 dv = {dh, dh};
        const u8 * qp = bp + 1u + (g4 & 1u) * 8u;
        u32 sh = (g4 & 2u) ? 4u : 0u;
        u32 w0 = (*(const u32_u *)qp) >> sh, w1 = (*(const u32_u *)(qp + 4u)) >> sh;
        u32x4 val = (u32x4){
            pack_fp4_pair_(dv, w0&15u, (w0>>8)&15u), pack_fp4_pair_(dv, (w0>>16)&15u, (w0>>24)&15u),
            pack_fp4_pair_(dv, w1&15u, (w1>>8)&15u), pack_fp4_pair_(dv, (w1>>16)&15u, (w1>>24)&15u)};""")

    _emit_pack_a_f16("iq4_nl", """
        const u8 * bp = row_p + (u64)(k0 >> 5) * 18u;
        const u32 g4 = (k0 >> 3) & 3u;
        f16 dh = *(const f16_u *)bp;
        f16x2 dv = {dh, dh};
        const u8 * qp = bp + 2u + (g4 & 1u) * 8u;
        u32 sh = (g4 & 2u) ? 4u : 0u;
        u32 w0 = (*(const u32_u *)qp) >> sh, w1 = (*(const u32_u *)(qp + 4u)) >> sh;
        u32x4 val = (u32x4){
            pack_iq4nl_pair_(dv, w0&15u, (w0>>8)&15u), pack_iq4nl_pair_(dv, (w0>>16)&15u, (w0>>24)&15u),
            pack_iq4nl_pair_(dv, w1&15u, (w1>>8)&15u), pack_iq4nl_pair_(dv, (w1>>16)&15u, (w1>>24)&15u)};""")

    _emit_pack_a_f16("iq4_xs", """
        const u8 * bp = row_p + (u64)(k0 >> 8) * 136u;
        const u32 ib = (k0 & 255u) >> 5, g4 = (k0 >> 3) & 3u;
        u32 sh_u = *(const u16_u *)(bp + 2u);
        u32 ls = (((u32)bp[4u + (ib >> 1)] >> (4u * (ib & 1u))) & 15u) | (((sh_u >> (2u * ib)) & 3u) << 4);
        f16 dl = (*(const f16_u *)bp) * (f16)((i32)ls - 32);
        f16x2 dv = {dl, dl};
        const u8 * qp = bp + 8u + ib * 16u + (g4 & 1u) * 8u;
        u32 sh = (g4 & 2u) ? 4u : 0u;
        u32 w0 = (*(const u32_u *)qp) >> sh, w1 = (*(const u32_u *)(qp + 4u)) >> sh;
        u32x4 val = (u32x4){
            pack_iq4nl_pair_(dv, w0&15u, (w0>>8)&15u), pack_iq4nl_pair_(dv, (w0>>16)&15u, (w0>>24)&15u),
            pack_iq4nl_pair_(dv, w1&15u, (w1>>8)&15u), pack_iq4nl_pair_(dv, (w1>>16)&15u, (w1>>24)&15u)};""")

    _emit_pack_a_f16("nvfp4", """
        const u8 * bp = row_p + (u64)(k0 >> 6) * 36u;
        const u32 off = k0 & 63u, sub = off >> 4, sh = ((off >> 3) & 1u) * 4u;
        f16 dh = ue4m3_to_f16_fast_(bp[sub]);
        f16x2 dv = {dh, dh};
        const u8 * qp = bp + 4u + sub * 8u;
        u32 w0 = (*(const u32_u *)qp) >> sh, w1 = (*(const u32_u *)(qp + 4u)) >> sh;
        u32x4 val = (u32x4){
            pack_fp4_pair_(dv, w0&15u, (w0>>8)&15u), pack_fp4_pair_(dv, (w0>>16)&15u, (w0>>24)&15u),
            pack_fp4_pair_(dv, w1&15u, (w1>>8)&15u), pack_fp4_pair_(dv, (w1>>16)&15u, (w1>>24)&15u)};""")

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
            decl = "u16 tmp_d; u32 tmp_q0, tmp_q1;"
            def load_p(p, kb):
                return f"""
            {{
                const u32 row = m_tile * {BM}u + sr0 + {p * stride_r}u;
                const u32 k0 = {kb} + g8 * 8u;
                if (a_inb || (row < n && k0 < k)) {{
                    const u32 bi = k0 >> 5;
                    const u32 off = (g8 & 3u) * 8u;
                    const u8 * blkp = a_b + (u64) row * a_nb1 + (u64) bi * 34u;
                    tmp_d  = *(const u16_u *)blkp;
                    tmp_q0 = *(const u32_u *)(blkp + 2u + off);
                    tmp_q1 = *(const u32_u *)(blkp + 6u + off);
                }} else {{
                    tmp_d = 0u; tmp_q0 = 0u; tmp_q1 = 0u;
                }}
            }}"""
            def pack_p(p, kb, dst_var):
                return f"""
            {{
                union {{ u16 u; f16 f; }} hd; hd.u = tmp_d;
                {dst_var} = (u32x4){{
                    pack_f16_mul_i8_(hd.f, (i8)tmp_q0, (i8)(tmp_q0>>8)),
                    pack_f16_mul_i8_(hd.f, (i8)(tmp_q0>>16), (i8)(tmp_q0>>24)),
                    pack_f16_mul_i8_(hd.f, (i8)tmp_q1, (i8)(tmp_q1>>8)),
                    pack_f16_mul_i8_(hd.f, (i8)(tmp_q1>>16), (i8)(tmp_q1>>24))}};
            }}"""
            return decl, load_p, pack_p

        if tname == "q4_0":
            decl = "u16 tmp_d; u32 tmp_q0, tmp_q1;"
            def load_p(p, kb):
                return f"""
            {{
                const u32 row = m_tile * {BM}u + sr0 + {p * stride_r}u;
                const u32 k0 = {kb} + g8 * 8u;
                if (a_inb || (row < n && k0 < k)) {{
                    const u32 bi = k0 >> 5;
                    const u32 boff = (g8 & 1u) * 8u;
                    const u8 * blkp = a_b + (u64) row * a_nb1 + (u64) bi * 18u;
                    tmp_d  = *(const u16_u *)blkp;
                    tmp_q0 = *(const u32_u *)(blkp + 2u + boff);
                    tmp_q1 = *(const u32_u *)(blkp + 6u + boff);
                }} else {{
                    tmp_d = 0u; tmp_q0 = 0u; tmp_q1 = 0u;
                }}
            }}"""
            def pack_p(p, kb, dst_var):
                return f"""
            {{
                union {{ u16 u; f16 f; }} hd; hd.u = tmp_d;
                const u32 sh = (g8 & 2u) ? 4u : 0u;
                const u32 a0 = tmp_q0 >> sh, a1 = tmp_q1 >> sh;
                {dst_var} = (u32x4){{
                    pack_f16_mul_i8_(hd.f, (i8)((a0&15u)-8u), (i8)(((a0>>8)&15u)-8u)),
                    pack_f16_mul_i8_(hd.f, (i8)(((a0>>16)&15u)-8u), (i8)(((a0>>24)&15u)-8u)),
                    pack_f16_mul_i8_(hd.f, (i8)((a1&15u)-8u), (i8)(((a1>>8)&15u)-8u)),
                    pack_f16_mul_i8_(hd.f, (i8)(((a1>>16)&15u)-8u), (i8)(((a1>>24)&15u)-8u))}};
            }}"""
            return decl, load_p, pack_p

        if tname == "q4_k":
            decl = "u32 tmp_dm, tmp_q0, tmp_q1, tmp_sc, tmp_mm; bool tmp_ok;"
            def load_p(p, kb):
                return f"""
            {{
                const u32 row = m_tile * {BM}u + sr0 + {p * stride_r}u;
                const u32 k0 = {kb} + g8 * 8u;
                tmp_ok = a_inb || (row < n && k0 < k);
                if (tmp_ok) {{
                    const u32 bi = k0 >> 8;
                    const u32 sub = (k0 >> 5) & 7u;
                    const u32 chunk = sub >> 1;
                    const u32 boff = (g8 & 3u) * 8u;
                    const u8 * blkp = a_b + (u64) row * a_nb1 + (u64) bi * 144u;
                    tmp_dm = *(const u32_u *)blkp;
                    get_scale_min_k4((i32) sub, blkp + 4u, &tmp_sc, &tmp_mm);
                    tmp_q0 = *(const u32_u *)(blkp + 16u + chunk * 32u + boff);
                    tmp_q1 = *(const u32_u *)(blkp + 20u + chunk * 32u + boff);
                }}
            }}"""
            def pack_p(p, kb, dst_var):
                return f"""
            if (tmp_ok) {{
                const u32 sh = (((({kb} >> 5) + (g8 >> 2)) & 1u) * 4u);
                float dl = fp16_to_f32((u16)tmp_dm) * (float)tmp_sc;
                float ml = fp16_to_f32((u16)(tmp_dm >> 16)) * (float)tmp_mm;
                u32 q0 = tmp_q0 >> sh, q1 = tmp_q1 >> sh;
                {dst_var} = (u32x4){{
                    pack_f16x2_(dl*(float)(q0&15u)-ml, dl*(float)((q0>>8)&15u)-ml),
                    pack_f16x2_(dl*(float)((q0>>16)&15u)-ml, dl*(float)((q0>>24)&15u)-ml),
                    pack_f16x2_(dl*(float)(q1&15u)-ml, dl*(float)((q1>>8)&15u)-ml),
                    pack_f16x2_(dl*(float)((q1>>16)&15u)-ml, dl*(float)((q1>>24)&15u)-ml)}};
            }} else {{ {dst_var} = (u32x4){{0,0,0,0}}; }}"""
            return decl, load_p, pack_p

        if tname == "q5_k":
            decl = "u32 tmp_dm, tmp_q0, tmp_q1, tmp_h0, tmp_h1, tmp_sc, tmp_mm; bool tmp_ok;"
            def load_p(p, kb):
                return f"""
            {{
                const u32 row = m_tile * {BM}u + sr0 + {p * stride_r}u;
                const u32 k0 = {kb} + g8 * 8u;
                tmp_ok = a_inb || (row < n && k0 < k);
                if (tmp_ok) {{
                    const u32 bi = k0 >> 8;
                    const u32 sub = (k0 >> 5) & 7u;
                    const u32 chunk = sub >> 1;
                    const u32 boff = (g8 & 3u) * 8u;
                    const u8 * blkp = a_b + (u64) row * a_nb1 + (u64) bi * 176u;
                    tmp_dm = *(const u32_u *)blkp;
                    get_scale_min_k4((i32) sub, blkp + 4u, &tmp_sc, &tmp_mm);
                    tmp_q0 = *(const u32_u *)(blkp + 48u + chunk * 32u + boff);
                    tmp_q1 = *(const u32_u *)(blkp + 52u + chunk * 32u + boff);
                    tmp_h0 = *(const u32_u *)(blkp + 16u + boff);
                    tmp_h1 = *(const u32_u *)(blkp + 20u + boff);
                }}
            }}"""
            def pack_p(p, kb, dst_var):
                return f"""
            if (tmp_ok) {{
                const u32 sub = (({kb} >> 5) + (g8 >> 2)) & 7u;
                const u32 chunk = sub >> 1;
                const u32 which = sub & 1u;
                const u32 sh = which * 4u;
                const u32 hm = (which ? 2u : 1u) << (2u * chunk);
                float dl = fp16_to_f32((u16)tmp_dm) * (float)tmp_sc;
                float ml = fp16_to_f32((u16)(tmp_dm >> 16)) * (float)tmp_mm;
                u32 q0 = tmp_q0 >> sh, q1 = tmp_q1 >> sh;
                u32 a0 = (q0&15u) + ((tmp_h0&hm)?16u:0u);
                u32 a1 = ((q0>>8)&15u) + (((tmp_h0>>8)&hm)?16u:0u);
                u32 a2 = ((q0>>16)&15u) + (((tmp_h0>>16)&hm)?16u:0u);
                u32 a3 = ((q0>>24)&15u) + (((tmp_h0>>24)&hm)?16u:0u);
                u32 a4 = (q1&15u) + ((tmp_h1&hm)?16u:0u);
                u32 a5 = ((q1>>8)&15u) + (((tmp_h1>>8)&hm)?16u:0u);
                u32 a6 = ((q1>>16)&15u) + (((tmp_h1>>16)&hm)?16u:0u);
                u32 a7 = ((q1>>24)&15u) + (((tmp_h1>>24)&hm)?16u:0u);
                {dst_var} = (u32x4){{
                    pack_f16x2_(dl*(float)a0-ml, dl*(float)a1-ml),
                    pack_f16x2_(dl*(float)a2-ml, dl*(float)a3-ml),
                    pack_f16x2_(dl*(float)a4-ml, dl*(float)a5-ml),
                    pack_f16x2_(dl*(float)a6-ml, dl*(float)a7-ml)}};
            }} else {{ {dst_var} = (u32x4){{0,0,0,0}}; }}"""
            return decl, load_p, pack_p

        if tname == "q6_k":
            decl = "u16 tmp_d; i8 tmp_s; u32 tmp_ql0, tmp_ql1, tmp_qh0, tmp_qh1; bool tmp_ok;"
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
                    tmp_d = *(const u16_u *)(blkp + 208u);
                    tmp_s = (i8) blkp[s_off];
                    tmp_ql0 = *(const u32_u *)(blkp + ql_off);
                    tmp_ql1 = *(const u32_u *)(blkp + ql_off + 4u);
                    tmp_qh0 = *(const u32_u *)(blkp + qh_off);
                    tmp_qh1 = *(const u32_u *)(blkp + qh_off + 4u);
                }}
            }}"""
            def pack_p(p, kb, dst_var):
                return f"""
            if (tmp_ok) {{
                const u32 seg = (({kb} >> 5) + (g8 >> 2)) & 3u;
                const u32 lsh = (seg < 2u) ? 0u : 4u;
                const u32 hsh = 2u * seg;
                float ds = fp16_to_f32(tmp_d) * (float)tmp_s;
                u32 ql0 = tmp_ql0 >> lsh, ql1 = tmp_ql1 >> lsh;
                u32 qh0 = tmp_qh0 >> hsh, qh1 = tmp_qh1 >> hsh;
                i32 a0 = (i32)((ql0&15u) | ((qh0&3u)<<4)) - 32;
                i32 a1 = (i32)(((ql0>>8)&15u) | (((qh0>>8)&3u)<<4)) - 32;
                i32 a2 = (i32)(((ql0>>16)&15u) | (((qh0>>16)&3u)<<4)) - 32;
                i32 a3 = (i32)(((ql0>>24)&15u) | (((qh0>>24)&3u)<<4)) - 32;
                i32 a4 = (i32)((ql1&15u) | ((qh1&3u)<<4)) - 32;
                i32 a5 = (i32)(((ql1>>8)&15u) | (((qh1>>8)&3u)<<4)) - 32;
                i32 a6 = (i32)(((ql1>>16)&15u) | (((qh1>>16)&3u)<<4)) - 32;
                i32 a7 = (i32)(((ql1>>24)&15u) | (((qh1>>24)&3u)<<4)) - 32;
                {dst_var} = (u32x4){{
                    pack_f16x2_(ds*(float)a0, ds*(float)a1),
                    pack_f16x2_(ds*(float)a2, ds*(float)a3),
                    pack_f16x2_(ds*(float)a4, ds*(float)a5),
                    pack_f16x2_(ds*(float)a6, ds*(float)a7)}};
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
    # (name, BM, BN, THREADS, WM_W, WN_W, TM_T, TN_T, b_is_f16)
    CONFIGS = [
        ("128", 128, 128, 256, 4, 2, 2, 4, True),
        ("64",   64,  64, 128, 2, 2, 2, 2, True),
        ("sm",   64,  16, 128, 4, 1, 1, 1, False),
    ]
    for cfg_name, BM, BN, THREADS, WM_W, WN_W, TM_T, TN_T, b_is_f16 in CONFIGS:
        stride_a = THREADS // 8
        n_passes_b = (BN * 64) // (THREADS * 8)
        stride_b = THREADS // 8
        if b_is_f16:
            b_decl, b_load_f16 = b_f16_pass_code(BN, stride_b, n_passes_b)
        else:
            b_decl, b_load_f32, b_pack_f32 = b_f32_pass_code(BN, stride_b, n_passes_b)
        wm_expr = f"wid & {WM_W - 1}u" if WM_W > 1 else "0u"
        wn_expr = f"wid >> {WM_W.bit_length() - 1}" if WN_W > 1 else "0u"
        acc_init = [f"    f32x8 acc_{tn}_{tm} = {{0,0,0,0,0,0,0,0}};" for tn in range(TN_T) for tm in range(TM_T)]

        # Double-buffered fb[0]/fb[1] in wmma_slice: native BF16 WMMA when tname=="bf16", FP16 WMMA otherwise!
        def wmma_slice(ks_val, is_bf16=False):
            vt = "i16x16" if is_bf16 else "f16x16"
            lf = "lds_load_i16x16_bk64_" if is_bf16 else "lds_load_f16x16_bk64_"
            wi = "__builtin_amdgcn_wmma_f32_16x16x16_bf16_w32" if is_bf16 else "__builtin_amdgcn_wmma_f32_16x16x16_f16_w32"
            lines = []
            for tm in range(TM_T):
                lines.append(f"            {vt} fa{tm} = {lf}(lds_a, wm * {TM_T*16}u + {tm*16}u + lane_rc, {ks_val}u);")
            lines.append(f"            {vt} fb_cur = {lf}(lds_b, wn * {TN_T*16}u + lane_rc, {ks_val}u);")
            for tn in range(TN_T):
                if tn + 1 < TN_T:
                    lines.append(f"            {vt} fb_nxt_{tn} = {lf}(lds_b, wn * {TN_T*16}u + {(tn+1)*16}u + lane_rc, {ks_val}u);")
                lines.append("            __builtin_amdgcn_s_setprio(1);")
                for tm in range(TM_T):
                    lines.append(f"            acc_{tn}_{tm} = {wi}(fb_cur, fa{tm}, acc_{tn}_{tm});")
                lines.append("            __builtin_amdgcn_s_setprio(0);")
                if tn + 1 < TN_T:
                    lines.append(f"            fb_cur = fb_nxt_{tn};")
            return "\n".join(lines)

        commit_a = "\n".join(
            f"            {{ u32 rl = sr0 + {p * stride_a}u; *(__attribute__((address_space(3))) u32x4 *)(lds_a + rl * 64u + (g8 ^ ((rl >> 1) & 7u)) * 8u) = pa{p}; }}"
            for p in range(4))
        commit_b = "\n".join(
            f"            {{ u32 rl = sr0 + {p * stride_b}u; *(__attribute__((address_space(3))) u32x4 *)(lds_b + rl * 64u + (g8 ^ ((rl >> 1) & 7u)) * 8u) = pb{p}; }}"
            for p in range(n_passes_b))

        stores = []
        for tn in range(TN_T):
            stores.append(f"    {{ const u32 tok_b = n_tile * {BN}u + wn * {TN_T*16}u + {tn*16}u + lane_half;")
            for tm in range(TM_T):
                stores.append(f"      {{ const u32 row = m_tile * {BM}u + wm * {TM_T*16}u + {tm*16}u + lane_rc;")
                stores.append(f"        if (row < n) {{")
                stores.append(f"            #pragma unroll")
                stores.append(f"            for (u32 ii = 0u; ii < 8u; ++ii) {{")
                stores.append(f"                u32 tok = tok_b + ii * 2u;")
                stores.append(f"                if (tok < m) *(float *)(c_b + (u64) tok * c_nb1 + (u64) row * c_nb0) = acc_{tn}_{tm}[ii];")
                stores.append(f"            }}")
                stores.append(f"        }} }}")
            stores.append("    }")

        for tname in WMMA_TYPES:
            is_bf16 = (tname == "bf16")
            koff_expr = "(nk >= 32u ? ((m_tile * 7u + n_tile * 13u) & 31u) : ((m_tile * 3u + n_tile * 5u) & 7u))"
            a_decl, a_load, a_pack = a_pass_code(tname, BM, stride_a)
            pb_decl = ", ".join(f"pb{p}" for p in range(n_passes_b))
            prologue_lines = []
            for p in range(4):
                prologue_lines.append(a_load(p, "kbase0"))
                prologue_lines.append(a_pack(p, "kbase0", f"pa{p}"))
            for p in range(n_passes_b):
                if b_is_f16:
                    prologue_lines.append(b_load_f16(p, "kbase0", f"pb{p}"))
                else:
                    prologue_lines.append(b_load_f32(p, "kbase0"))
                    prologue_lines.append(b_pack_f32(p, "kbase0", f"pb{p}", is_bf16))

            interleaved_lines = []
            for p in range(4):
                interleaved_lines.append(a_load(p, "kbase_nxt"))
                if b_is_f16:
                    interleaved_lines.append(b_load_f16(p, "kbase_nxt", f"pb{p}"))
                else:
                    interleaved_lines.append(b_load_f32(p, "kbase_nxt"))
                interleaved_lines.append(f"            {{\n{wmma_slice(p * 16, is_bf16)}\n            }}")
                interleaved_lines.append(a_pack(p, "kbase_nxt", f"pa{p}"))
                if not b_is_f16:
                    interleaved_lines.append(b_pack_f32(p, "kbase_nxt", f"pb{p}", is_bf16))

            epilogue_wmma = "\n".join(f"            {{\n{wmma_slice(p * 16, is_bf16)}\n            }}" for p in range(4))

            body = f"""
    __attribute__((address_space(3), aligned(16))) static f16 lds_a[{BM} * 64];
    __attribute__((address_space(3), aligned(16))) static f16 lds_b[{BN} * 64];
    const u32 tid = LID_X();
    const u32 wid = tid >> 5;
    const u32 lane = tid & 31u;
    const u32 sr0 = tid >> 3;
    const u32 g8 = tid & 7u;
    const u32 wg = WG_X();
    const u32 m_tiles = (n + {BM - 1}u) / {BM}u;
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
    const u32 wm = {wm_expr};
    const u32 wn = {wn_expr};
    const u32 lane_rc = lane & 15u;
    const u32 lane_half = lane >> 4;
    const bool m_full = (m_tile * {BM}u + {BM}u <= n);
    const bool n_full = (n_tile * {BN}u + {BN}u <= m);
{chr(10).join(acc_init)}
    const u32 nk = (k + 63u) >> 6;
    const u32 k_off = (nk > 8u) ? {koff_expr} : 0u;
    if (nk > 0u) {{
        u32x4 pa0, pa1, pa2, pa3;
        u32x4 {pb_decl};
        {a_decl}
        {b_decl}
        {{
            const u32 kbase0 = k_off << 6;
            const bool a_inb = m_full && (kbase0 + 64u <= k);
            const bool b_inb = n_full && (kbase0 + 64u <= k);
{chr(10).join(prologue_lines)}
{commit_a}
{commit_b}
        }}
        BARRIER();
        for (u32 ki = 0u; ki + 1u < nk; ++ki) {{
            u32 ks_blk = ki + 1u + k_off;
            if (ks_blk >= nk) ks_blk -= nk;
            const u32 kbase_nxt = ks_blk << 6;
            const bool a_inb = m_full && (kbase_nxt + 64u <= k);
            const bool b_inb = n_full && (kbase_nxt + 64u <= k);
{chr(10).join(interleaved_lines)}
            BARRIER();
{commit_a}
{commit_b}
            BARRIER();
        }}
        {{
{epilogue_wmma}
        }}
    }}
{chr(10).join(stores)}
"""
            out.append(emit_kernel(f"k_wmma_{cfg_name}_{tname}", params, body))
    # --- 47+ TFLOPS 128x256 Double-Buffered BK=32 Zero-XOR Pad40 Unrolled-2x WMMA GEMM (ALL 30 formats!) ---
    params_256 = params + ["const float * sa_ptr"]
    def a_load_bk32_expr(tname, pass_idx, kb_expr, dst_var, inb_fast):
        row_off = pass_idx * 64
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
            return f"""            u32x4 {dst_var} = {{0,0,0,0}};
            {{
                const u32 row = m_tile * 128u + sr0 + {row_off}u;
                if ({cond}) {{
                    const u8 * bp = a_b + (u64)row * a_nb1 + (u64)(({kb_expr}) >> 5) * 34u;
                    f16 dh = *(const f16_u *)bp;
                    u32 q0 = *(const u32_u *)(bp + 2u + g4*8u), q1 = *(const u32_u *)(bp + 6u + g4*8u);
                    {dst_var} = (u32x4){{
                        pack_f16_mul_i8_(dh,(i8)(q0&255),(i8)((q0>>8)&255)), pack_f16_mul_i8_(dh,(i8)((q0>>16)&255),(i8)(q0>>24)),
                        pack_f16_mul_i8_(dh,(i8)(q1&255),(i8)((q1>>8)&255)), pack_f16_mul_i8_(dh,(i8)((q1>>16)&255),(i8)(q1>>24))}};
                }}
            }}"""
        if tname == "q4_0":
            cond = "true" if inb_fast else f"(row < n && ({kb_expr}) < k)"
            return f"""            u32x4 {dst_var} = {{0,0,0,0}};
            {{
                const u32 row = m_tile * 128u + sr0 + {row_off}u;
                if ({cond}) {{
                    const u8 * bp = a_b + (u64)row * a_nb1 + (u64)(({kb_expr}) >> 5) * 18u;
                    f16 dh = *(const f16_u *)bp;
                    const u8 * qp = bp + 2u + (g4 & 1u) * 8u;
                    u32 sh = (g4 & 2u) ? 4u : 0u;
                    u32 w0 = (*(const u32_u *)qp) >> sh, w1 = (*(const u32_u *)(qp + 4u)) >> sh;
                    {dst_var} = (u32x4){{
                        pack_f16_mul_i8_(dh,(i8)((i32)(w0&15u)-8),(i8)((i32)((w0>>8)&15u)-8)),
                        pack_f16_mul_i8_(dh,(i8)((i32)((w0>>16)&15u)-8),(i8)((i32)((w0>>24)&15u)-8)),
                        pack_f16_mul_i8_(dh,(i8)((i32)(w1&15u)-8),(i8)((i32)((w1>>8)&15u)-8)),
                        pack_f16_mul_i8_(dh,(i8)((i32)((w1>>16)&15u)-8),(i8)((i32)((w1>>24)&15u)-8))}};
                }}
            }}"""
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
                    u32 w0 = (*(const u32_u *)qp) >> sh, w1 = (*(const u32_u *)(qp + 4u)) >> sh;
                    {dst_var} = (u32x4){{
                        pack_f16_fma_u4_(dv, mv, w0&15u, (w0>>8)&15u),
                        pack_f16_fma_u4_(dv, mv, (w0>>16)&15u, (w0>>24)&15u),
                        pack_f16_fma_u4_(dv, mv, w1&15u, (w1>>8)&15u),
                        pack_f16_fma_u4_(dv, mv, (w1>>16)&15u, (w1>>24)&15u)}};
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
            return f"""            u32x4 {dst_var} = {{0,0,0,0}};
            {{
                const u32 row = m_tile * 128u + sr0 + {row_off}u;
                if ({cond}) {{
                    const u8 * bp = a_b + (u64)row * a_nb1 + (u64)(({kb_expr}) >> 5) * 24u;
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
                        pack_f16_fma_u4_(dv, mv, ((w1>>16)&15u)|(((qh>>6)&1u)<<4), ((w1>>24)&15u)|(((qh>>7)&1u)<<4))}};
                }}
            }}"""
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
            return f"""            u32x4 {dst_var} = {{0,0,0,0}};
            {{
                const u32 row = m_tile * 128u + sr0 + {row_off}u;
                if ({cond}) {{
                    const u32 kb_u = ({kb_expr});
                    const u8 * bp = a_b + (u64)row * a_nb1 + (u64)(kb_u >> 8) * 144u;
                    const u32 is = (kb_u >> 5) & 7u, chunk = is >> 1;
                    u32 sc, mn; get_scale_min_k4((i32)is, bp + 4u, &sc, &mn);
                    f16 dsc = (*(const f16_u *)bp) * (f16)(u16)sc;
                    f16 dmn = -(*(const f16_u *)(bp + 2u)) * (f16)(u16)mn;
                    f16x2 dscv = {{dsc, dsc}}, dmnv = {{dmn, dmn}};
                    const u8 * qp = bp + 16u + chunk * 32u + g4 * 8u;
                    u32 sh = (is & 1u) ? 4u : 0u;
                    u32 w0 = (*(const u32_u *)qp) >> sh, w1 = (*(const u32_u *)(qp + 4u)) >> sh;
                    {dst_var} = (u32x4){{
                        pack_f16_fma_u4_(dscv, dmnv, w0&15u, (w0>>8)&15u),
                        pack_f16_fma_u4_(dscv, dmnv, (w0>>16)&15u, (w0>>24)&15u),
                        pack_f16_fma_u4_(dscv, dmnv, w1&15u, (w1>>8)&15u),
                        pack_f16_fma_u4_(dscv, dmnv, (w1>>16)&15u, (w1>>24)&15u)}};
                }}
            }}"""
        if tname == "q5_k":
            cond = "true" if inb_fast else f"(row < n && ({kb_expr}) < k)"
            return f"""            u32x4 {dst_var} = {{0,0,0,0}};
            {{
                const u32 row = m_tile * 128u + sr0 + {row_off}u;
                if ({cond}) {{
                    const u32 kb_u = ({kb_expr});
                    const u8 * bp = a_b + (u64)row * a_nb1 + (u64)(kb_u >> 8) * 176u;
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
                    {dst_var} = (u32x4){{
                        pack_f16_fma_u4_(dscv, dmnv, q0&255u, (q0>>8)&255u),
                        pack_f16_fma_u4_(dscv, dmnv, (q0>>16)&255u, q0>>24),
                        pack_f16_fma_u4_(dscv, dmnv, q1&255u, (q1>>8)&255u),
                        pack_f16_fma_u4_(dscv, dmnv, (q1>>16)&255u, q1>>24)}};
                }}
            }}"""
        if tname == "q6_k":
            cond = "true" if inb_fast else f"(row < n && ({kb_expr}) < k)"
            return f"""            u32x4 {dst_var} = {{0,0,0,0}};
            {{
                const u32 row = m_tile * 128u + sr0 + {row_off}u;
                if ({cond}) {{
                    const u32 kb_u = ({kb_expr});
                    const u8 * bp = a_b + (u64)row * a_nb1 + (u64)(kb_u >> 8) * 210u;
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
                    {dst_var} = (u32x4){{
                        pack_f16_fma_u4_(dshv, m32v, q0&255u, (q0>>8)&255u),
                        pack_f16_fma_u4_(dshv, m32v, (q0>>16)&255u, q0>>24),
                        pack_f16_fma_u4_(dshv, m32v, q1&255u, (q1>>8)&255u),
                        pack_f16_fma_u4_(dshv, m32v, (q1>>16)&255u, q1>>24)}};
                }}
            }}"""
        if tname == "mxfp4":
            cond = "true" if inb_fast else f"(row < n && ({kb_expr}) < k)"
            return f"""            u32x4 {dst_var} = {{0,0,0,0}};
            {{
                const u32 row = m_tile * 128u + sr0 + {row_off}u;
                if ({cond}) {{
                    const u8 * bp = a_b + (u64)row * a_nb1 + (u64)(({kb_expr}) >> 5) * 17u;
                    f16 dh = (f16) e8m0_half(bp[0]);
                    f16x2 dv = {{dh, dh}};
                    const u8 * qp = bp + 1u + (g4 & 1u) * 8u;
                    u32 sh = (g4 & 2u) ? 4u : 0u;
                    u32 w0 = (*(const u32_u *)qp) >> sh, w1 = (*(const u32_u *)(qp + 4u)) >> sh;
                    {dst_var} = (u32x4){{
                        pack_fp4_pair_(dv, w0&15u, (w0>>8)&15u), pack_fp4_pair_(dv, (w0>>16)&15u, (w0>>24)&15u),
                        pack_fp4_pair_(dv, w1&15u, (w1>>8)&15u), pack_fp4_pair_(dv, (w1>>16)&15u, (w1>>24)&15u)}};
                }}
            }}"""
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
                    const u32 off = k0 & 63u, sub = off >> 4, sh = ((off >> 3) & 1u) * 4u;
                    f16 dh = ue4m3_to_f16_fast_(bp[sub]);
                    f16x2 dv = {{dh, dh}};
                    const u8 * qp = bp + 4u + sub * 8u;
                    u32 w0 = (*(const u32_u *)qp) >> sh, w1 = (*(const u32_u *)(qp + 4u)) >> sh;
                    {dst_var} = (u32x4){{
                        pack_fp4_pair_(dv, w0&15u, (w0>>8)&15u), pack_fp4_pair_(dv, (w0>>16)&15u, (w0>>24)&15u),
                        pack_fp4_pair_(dv, w1&15u, (w1>>8)&15u), pack_fp4_pair_(dv, (w1>>16)&15u, (w1>>24)&15u)}};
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

    def run_slice_pad40(la_nm, lb_nm, ks_val, is_bf16=False):
        vt = "i16x16" if is_bf16 else "f16x16"
        lf = "lds_load_i16x16_pad40_" if is_bf16 else "lds_load_f16x16_pad40_"
        wi = "__builtin_amdgcn_wmma_f32_16x16x16_bf16_w32" if is_bf16 else "__builtin_amdgcn_wmma_f32_16x16x16_f16_w32"
        return f"""            {{
                {vt} fa0 = {lf}({la_nm} + a_r_off +  0u*40u, {ks_val}u);
                {vt} fa1 = {lf}({la_nm} + a_r_off + 16u*40u, {ks_val}u);
                {vt} fa2 = {lf}({la_nm} + a_r_off + 32u*40u, {ks_val}u);
                {vt} fa3 = {lf}({la_nm} + a_r_off + 48u*40u, {ks_val}u);
                {vt} fb_c = {lf}({lb_nm} + b_r_off, {ks_val}u);
                {vt} fb_n = {lf}({lb_nm} + b_r_off + 16u*40u, {ks_val}u);
                __builtin_amdgcn_s_setprio(1);
                acc_0_0 = {wi}(fb_c, fa0, acc_0_0);
                acc_0_1 = {wi}(fb_c, fa1, acc_0_1);
                acc_0_2 = {wi}(fb_c, fa2, acc_0_2);
                acc_0_3 = {wi}(fb_c, fa3, acc_0_3);
                __builtin_amdgcn_s_setprio(0);
                fb_c = {lf}({lb_nm} + b_r_off + 32u*40u, {ks_val}u);
                __builtin_amdgcn_s_setprio(1);
                acc_1_0 = {wi}(fb_n, fa0, acc_1_0);
                acc_1_1 = {wi}(fb_n, fa1, acc_1_1);
                acc_1_2 = {wi}(fb_n, fa2, acc_1_2);
                acc_1_3 = {wi}(fb_n, fa3, acc_1_3);
                __builtin_amdgcn_s_setprio(0);
                fb_n = {lf}({lb_nm} + b_r_off + 48u*40u, {ks_val}u);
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

    # --- Dedicated BK=128 (256B contiguous/row = 4 DRAM channels/row!) 128x128 Native BF16 WMMA for pow2 4096B/8192B strides ---
    def _emit_bk128_bf16():
        acc_i = "\n".join(f"    f32x8 acc_{tn}_{tm} = {{0,0,0,0,0,0,0,0}};" for tn in range(4) for tm in range(2))
        def sl128(ks_v):
            ls = [
                f"            i16x16 fa0 = lds_load_i16x16_bk128_(lds_a, wm * 32u + lane_rc, {ks_v}u);",
                f"            i16x16 fa1 = lds_load_i16x16_bk128_(lds_a, wm * 32u + 16u + lane_rc, {ks_v}u);",
                f"            i16x16 fb_cur = lds_load_i16x16_bk128_(lds_b, wn * 64u + lane_rc, {ks_v}u);",
            ]
            for tn in range(4):
                if tn + 1 < 4:
                    ls.append(f"            i16x16 fb_nxt_{tn} = lds_load_i16x16_bk128_(lds_b, wn * 64u + {(tn+1)*16}u + lane_rc, {ks_v}u);")
                ls.append("            __builtin_amdgcn_s_setprio(1);")
                ls.append(f"            acc_{tn}_0 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(fb_cur, fa0, acc_{tn}_0);")
                ls.append(f"            acc_{tn}_1 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(fb_cur, fa1, acc_{tn}_1);")
                ls.append("            __builtin_amdgcn_s_setprio(0);")
                if tn + 1 < 4:
                    ls.append(f"            fb_cur = fb_nxt_{tn};")
            return "\n".join(ls)
        ld_a = lambda p, kb: f"            u32x4 pa{p} = *(const u32x4 *)(a_b + (u64)(m_tile*128u + sr0 + {p*16}u)*a_nb1 + (u64)(({kb}) + g16*8u)*2u);"
        ld_b = lambda p, kb: f"            u32x4 pb{p} = *(const u32x4 *)(b_b + (u64)(n_tile*128u + sr0 + {p*16}u)*b_nb1 + (u64)(({kb}) + g16*8u)*2u);"
        st_a = lambda p: f"            {{ u32 rl = sr0 + {p*16}u; *(__attribute__((address_space(3))) u32x4 *)(lds_a + rl*128u + (g16 ^ (rl & 15u))*8u) = pa{p}; }}"
        st_b = lambda p: f"            {{ u32 rl = sr0 + {p*16}u; *(__attribute__((address_space(3))) u32x4 *)(lds_b + rl*128u + (g16 ^ (rl & 15u))*8u) = pb{p}; }}"
        pro = "\n".join([ld_a(p, "kb0") for p in range(8)] + [ld_b(p, "kb0") for p in range(8)] + [st_a(p) for p in range(8)] + [st_b(p) for p in range(8)])
        inter = "\n".join([
            ld_a(p, "kbn") + "\n" + ld_b(p, "kbn") + "\n            {\n" + sl128(p*16) + "\n            }"
            for p in range(8)
        ])
        commits = "\n".join([st_a(p) for p in range(8)] + [st_b(p) for p in range(8)])
        epi = "\n".join(f"            {{\n{sl128(p*16)}\n            }}" for p in range(8))
        sts = []
        for tn in range(4):
            sts.append(f"    {{ const u32 tok_b = n_tile * 128u + wn * 64u + {tn*16}u + lane_half;")
            for tm in range(2):
                sts.append(f"      {{ const u32 row = m_tile * 128u + wm * 32u + {tm*16}u + lane_rc;")
                sts.append("        #pragma unroll")
                sts.append("        for (u32 ii = 0u; ii < 8u; ++ii) *(float *)(c_b + (u64)(tok_b + ii*2u)*c_nb1 + (u64)row*c_nb0) = acc_" + f"{tn}_{tm}[ii]; }}")
            sts.append("    }")
        body = f"""
    __attribute__((address_space(3), aligned(16))) static f16 lds_a[128 * 128];
    __attribute__((address_space(3), aligned(16))) static f16 lds_b[128 * 128];
    const u32 tid = LID_X();
    const u32 wid = tid >> 5;
    const u32 lane = tid & 31u;
    const u32 sr0 = tid >> 4;
    const u32 g16 = tid & 15u;
    const u32 wg = WG_X();
    const u32 m_tiles = (n + 127u) / 128u;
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
    const u8 * a_b = a + (u64)a2*a_nb2 + (u64)a3*a_nb3;
    const u8 * b_b = b + (u64)b2*b_nb2 + (u64)b3*b_nb3;
    u8 * c_b = c + (u64)b2*c_nb2 + (u64)b3*c_nb3;
    const u32 wm = wid & 3u;
    const u32 wn = wid >> 2;
    const u32 lane_rc = lane & 15u;
    const u32 lane_half = lane >> 4;
{acc_i}
    const u32 nk = k >> 7;
    const u32 k_off = (nk >= 16u) ? ((m_tile * 7u + n_tile * 13u) & 15u)
                    : ((nk >= 8u) ? ((m_tile * 3u + n_tile * 5u) & 7u) : 0u);
    if (nk > 0u) {{
        {{
            const u32 kb0 = k_off << 7;
{pro}
        }}
        BARRIER();
        for (u32 ki = 0u; ki + 1u < nk; ++ki) {{
            u32 ks_blk = ki + 1u + k_off;
            if (ks_blk >= nk) ks_blk -= nk;
            const u32 kbn = ks_blk << 7;
{inter}
            BARRIER();
{commits}
            BARRIER();
        }}
        {{
{epi}
        }}
    }}
{chr(10).join(sts)}
"""
        return emit_kernel("k_wmma_128_bk128_bf16", params, body).replace(
            "__attribute__((amdgpu_kernel))",
            "__attribute__((amdgpu_kernel, amdgpu_flat_work_group_size(256, 256)))")
    out.append(_emit_bk128_bf16())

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
    const u32 sw_a = (lane_rc >> 1) & 7u;
    const u32 sw_b = (lane_rc >> 1) & 3u;
    const bool m_full = (m_tile * 128u + 128u <= n);
    const bool n_full = (n_tile * 256u + 256u <= m);
{acc_init_128x256}
    const u32 nk = (k + 63u) >> 6;
    if (m_full && n_full && (k & 63u) == 0u && nk >= 2u) {{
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
                if (row < n && k0 + 8u <= k) {{ va = *(const u32x4 *)(a_b + (u64)row * a_nb1 + (u64)k0 * 2u); }}
                else if (row < n) {{
                    const u16 * rp = (const u16 *)(a_b + (u64)row * a_nb1);
                    u16 t[8];
                    #pragma unroll
                    for (u32 j = 0u; j < 8u; ++j) t[j] = (k0 + j < k) ? rp[k0 + j] : (u16)0u;
                    va = (u32x4){{(u32)t[0]|((u32)t[1]<<16),(u32)t[2]|((u32)t[3]<<16),(u32)t[4]|((u32)t[5]<<16),(u32)t[6]|((u32)t[7]<<16)}};
                }}
                *(__attribute__((address_space(3))) u32x4 *)(la + s_off_a + p * 32u * 64u) = va;
            }}
            #pragma unroll
            for (u32 p = 0u; p < 4u; ++p) {{
                const u32 tok = n_tile * 256u + sr4 + p * 64u;
                *(__attribute__((address_space(3))) u32x4 *)(lb0 + s_off_b + p * 64u * 32u) =
                    (tok < m) ? *(const u32x4 *)(b_b + (u64)tok * b_nb1 + (u64)(kb + g4 * 8u) * 2u) : (u32x4){{0,0,0,0}};
                *(__attribute__((address_space(3))) u32x4 *)(lb1 + s_off_b + p * 64u * 32u) =
                    (tok < m) ? *(const u32x4 *)(b_b + (u64)tok * b_nb1 + (u64)(kb + 32u + g4 * 8u) * 2u) : (u32x4){{0,0,0,0}};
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

    DB256_PIPE_TYPES = ("f16", "bf16", "f32", "q8_0", "q4_0", "q4_1", "q5_0", "q5_1", "q3_k", "q4_k", "q5_k", "q6_k", "mxfp4", "iq4_nl", "iq4_xs", "nvfp4", "tq1_0")
    DB256_DIRECT_A_TYPES = tuple(t for t in WMMA_TYPES if t not in DB256_PIPE_TYPES)
    for tname in DB256_PIPE_TYPES + DB256_DIRECT_A_TYPES:
        direct_a = (tname in DB256_DIRECT_A_TYPES)
        def commit_a(la_nm):
            return f"""            *(__attribute__((address_space(3))) u32x4 *)({la_nm} + s_off)           = ta0;
            *(__attribute__((address_space(3))) u32x4 *)({la_nm} + s_off +  64u*40u) = ta1;"""
        def commit_b(lb_nm):
            return f"""            *(__attribute__((address_space(3))) u32x4 *)({lb_nm} + s_off)           = tb0;
            *(__attribute__((address_space(3))) u32x4 *)({lb_nm} + s_off +  64u*40u) = tb1;
            *(__attribute__((address_space(3))) u32x4 *)({lb_nm} + s_off + 128u*40u) = tb2;
            *(__attribute__((address_space(3))) u32x4 *)({lb_nm} + s_off + 192u*40u) = tb3;"""
        def step_blk(la_rd, lb_rd, la_wr, lb_wr, kb_var):
            if direct_a:
                return f"""            {{
{a_load_bk32_expr(tname, 0, kb_var, "ta0", True)}
{a_load_bk32_expr(tname, 1, kb_var, "ta1", True)}
{commit_a(la_wr)}
            }}
{b_load_bk32_expr(0, kb_var, "tb0", True)}
{b_load_bk32_expr(1, kb_var, "tb1", True)}
{b_load_bk32_expr(2, kb_var, "tb2", True)}
{b_load_bk32_expr(3, kb_var, "tb3", True)}
{run_slice_pad40(la_rd, lb_rd, 0, tname == "bf16")}
{run_slice_pad40(la_rd, lb_rd, 16, tname == "bf16")}
{commit_b(lb_wr)}"""
            else:
                return f"""{a_load_bk32_expr(tname, 0, kb_var, "ta0", True)}
{a_load_bk32_expr(tname, 1, kb_var, "ta1", True)}
{b_load_bk32_expr(0, kb_var, "tb0", True)}
{b_load_bk32_expr(1, kb_var, "tb1", True)}
{b_load_bk32_expr(2, kb_var, "tb2", True)}
{b_load_bk32_expr(3, kb_var, "tb3", True)}
{run_slice_pad40(la_rd, lb_rd, 0, tname == "bf16")}
{run_slice_pad40(la_rd, lb_rd, 16, tname == "bf16")}
{commit_a(la_wr)}
{commit_b(lb_wr)}"""

        body_256 = f"""
    __attribute__((address_space(3), aligned(16))) static f16 la0[128 * 40];
    __attribute__((address_space(3), aligned(16))) static f16 la1[128 * 40];
    __attribute__((address_space(3), aligned(16))) static f16 lb0[256 * 40];
    __attribute__((address_space(3), aligned(16))) static f16 lb1[256 * 40];
    const u32 tid = LID_X();
    const u32 wid = tid >> 5;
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
    const u32 wm = wid & 1u;
    const u32 wn = wid >> 1;
    const u32 lane_rc = lane & 15u;
    const u32 lane_half = lane >> 4;
    const u32 a_r_off = (wm * 64u + lane_rc) * 40u;
    const u32 b_r_off = (wn * 64u + lane_rc) * 40u;
    const u32 s_off = sr0 * 40u + g4 * 8u;
    const bool m_full = (m_tile * 128u + 128u <= n);
    const bool n_full = (n_tile * 256u + 256u <= m);
{acc_init_128x256}
    const u32 nk = (k + 31u) >> 5;
    if (m_full && n_full && (k & 31u) == 0u && nk >= 4u && (nk & 1u) == 0u) {{
        {{
            const u32 kb0 = 0u;
{a_load_bk32_expr(tname, 0, "kb0", "ta0", True)}
{a_load_bk32_expr(tname, 1, "kb0", "ta1", True)}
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
{step_blk("la0", "lb0", "la1", "lb1", "kb1")}
                BARRIER();
            }}
            {{
                const u32 kb2 = (ki + 2u) << 5;
{step_blk("la1", "lb1", "la0", "lb0", "kb2")}
                BARRIER();
            }}
        }}
        {{
            const u32 kbl = (nk - 1u) << 5;
{step_blk("la0", "lb0", "la1", "lb1", "kbl")}
            BARRIER();
{run_slice_pad40("la1", "lb1", 0, tname == "bf16")}
{run_slice_pad40("la1", "lb1", 16, tname == "bf16")}
        }}
    }} else if (nk > 0u) {{
        for (u32 ki = 0u; ki < nk; ++ki) {{
            const u32 kb = ki << 5;
            {{
{a_load_bk32_expr(tname, 0, "kb", "ta0", False)}
{a_load_bk32_expr(tname, 1, "kb", "ta1", False)}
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
{run_slice_pad40("la0", "lb0", 0, tname == "bf16")}
{run_slice_pad40("la0", "lb0", 16, tname == "bf16")}
            BARRIER();
        }}
    }}
{chr(10).join(stores_128x256)}
"""
        out.append(emit_kernel(f"k_wmma_128x256_{tname}", params_256, body_256).replace(
            "__attribute__((amdgpu_kernel))",
            "__attribute__((amdgpu_kernel, amdgpu_flat_work_group_size(256, 256)))"))

    # --- GPU-driven Expert-Grouped Strix Halo BK=64 WMMA MUL_MAT_ID (ALL 30 formats!) ---
    out.append(emit_kernel("k_moe_group_pairs",
        ["const u8 * ids", "u32 * meta", "u32 * sorted_pairs", "u32 * tile_desc",
         "u32 n_experts", "u32 n_slots", "u32 n_tokens", "u32 tile_bn", "u64 ids_nb0", "u64 ids_nb1"], r"""
    __attribute__((address_space(3))) static u32 lds_cnt[512];
    __attribute__((address_space(3))) static u32 lds_off[512];
    __attribute__((address_space(3))) static u32 lds_cur[512];
    __attribute__((address_space(3))) static u32 lds_toff[512];
    const u32 tid = LID_X();
    const u32 P = n_slots * n_tokens;
    for (u32 e = tid; e < n_experts; e += 256u) lds_cnt[e] = 0u;
    if (tid == 0u) { meta[0] = 0u; meta[1] = 0u; meta[2] = 0u; }
    BARRIER();
    for (u32 p = tid; p < P; p += 256u) {
        u32 slot = p % n_slots;
        u32 tok  = p / n_slots;
        i32 e = *(const i32 *)(ids + (u64)slot * ids_nb0 + (u64)tok * ids_nb1);
        if (e >= 0 && (u32)e < n_experts) {
            __atomic_fetch_add(&lds_cnt[(u32)e], 1u, __ATOMIC_RELAXED);
        } else {
            meta[1] = 1u;
        }
    }
    BARRIER();
    if (tid == 0u) {
        u32 run = 0u, trun = 0u;
        for (u32 e = 0u; e < n_experts; ++e) {
            u32 c = lds_cnt[e];
            lds_off[e] = run;
            lds_cur[e] = run;
            lds_toff[e] = trun;
            run += c;
            trun += (c + tile_bn - 1u) / tile_bn;
        }
        meta[0] = trun;
        meta[2] = run;
    }
    BARRIER();
    for (u32 p = tid; p < P; p += 256u) {
        u32 slot = p % n_slots;
        u32 tok  = p / n_slots;
        i32 e = *(const i32 *)(ids + (u64)slot * ids_nb0 + (u64)tok * ids_nb1);
        if (e >= 0 && (u32)e < n_experts) {
            u32 pos = __atomic_fetch_add(&lds_cur[(u32)e], 1u, __ATOMIC_RELAXED);
            sorted_pairs[pos] = (tok << 16) | (slot & 0xffffu);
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
"""))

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
        f32x4 v0 = *(const f32x4 *)(fp + k0);
        f32x4 v1 = *(const f32x4 *)(fp + k0 + 4u);
        *dp = (u32x4){pack_f16x2_(v0[0],v0[1]), pack_f16x2_(v0[2],v0[3]),
                      pack_f16x2_(v1[0],v1[1]), pack_f16x2_(v1[2],v1[3])};
    } else if (btype == 1u && k0 + 8u <= k) {
        *dp = *(const u32x4 *)(sp + (u64)k0 * 2u);
    } else if (btype == 2u && k0 + 8u <= k) {
        u32x4 r0 = *(const u32x4 *)(sp + (u64)k0 * 2u);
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
    MOE_CFGS = [
        ("16", 64, 16, 128, 4, 1, 1, 1, ("f16", "bf16", "f32", "q8_0", "q4_0", "q4_k", "q5_k", "q6_k", "mxfp4", "iq4_xs")),
        ("32", 64, 32, 128, 2, 2, 2, 1, ("f16", "bf16", "f32", "q5_k", "q6_k", "mxfp4", "iq4_xs")),
        ("64", 64, 64, 128, 2, 2, 2, 2, tuple(WMMA_TYPES)),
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
            lf = "lds_load_i16x16_bk64_" if is_bf16 else "lds_load_f16x16_bk64_"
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
                f"            {{ u32 rl = sr0 + {p * stride_a}u; *(__attribute__((address_space(3))) u32x4 *)({la_nm} + rl * 64u + (g8 ^ ((rl >> 1) & 7u)) * 8u) = pa{p}; }}"
                for p in range(4))
        def commit_b_m_fn(lb_nm):
            return "\n".join(
                f"            {{ u32 rl = sr0 + {p * stride_b}u; *(__attribute__((address_space(3))) u32x4 *)({lb_nm} + rl * 64u + (g8 ^ ((rl >> 1) & 7u)) * 8u) = pb{p}; }}"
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
    const u32 k_off = (nk >= 32u) ? ((m_tile * 7u + exp_id * 11u) & 31u)
                    : ((nk > 8u) ? ((m_tile * 3u + exp_id * 5u) & 7u) : 0u);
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

    # --- Ultra-Fast DOUBLE-BUFFERED 24KB-LDS WM=4,WN=1 MoE Prefill WMMA (BM=64, BN=32, BK=64, 1 barrier/K-iter, 16KB L1!) ---
    def _emit_moe_32_db(tname, fused_down=False):
        is_bf = (tname == "bf16")
        vt = "i16x16" if is_bf else "f16x16"
        lf = "lds_load_i16x16_bk64_" if is_bf else "lds_load_f16x16_bk64_"
        wi = "__builtin_amdgcn_wmma_f32_16x16x16_bf16_w32" if is_bf else "__builtin_amdgcn_wmma_f32_16x16x16_f16_w32"
        def wmma_all_slices(la_nm, lb_nm):
            hi_ls = []
            lo_ls = []
            for ks in (0, 16, 32, 48):
                hi_ls.append(f"""                {{
                    {vt} fa = {lf}({la_nm}, wid * 16u + lane_rc, {ks}u);
                    {vt} fb0 = {lf}({lb_nm}, lane_rc, {ks}u);
                    {vt} fb1 = {lf}({lb_nm}, 16u + lane_rc, {ks}u);
                    __builtin_amdgcn_s_setprio(1);
                    acc0 = {wi}(fb0, fa, acc0);
                    acc1 = {wi}(fb1, fa, acc1);
                    __builtin_amdgcn_s_setprio(0);
                }}""")
                lo_ls.append(f"""                {{
                    {vt} fa = {lf}({la_nm}, wid * 16u + lane_rc, {ks}u);
                    {vt} fb0 = {lf}({lb_nm}, lane_rc, {ks}u);
                    __builtin_amdgcn_s_setprio(1);
                    acc0 = {wi}(fb0, fa, acc0);
                    __builtin_amdgcn_s_setprio(0);
                }}""")
            return "            if (has_hi) {\n" + "\n".join(hi_ls) + "\n            } else {\n" + "\n".join(lo_ls) + "\n            }"

        if fused_down:
            epilogue_common = r"""
    {
        const u32 row = m_tile * 64u + wid * 16u + lane_rc;
        if (row < n) {
            #pragma unroll
            for (u32 ii = 0u; ii < 8u; ++ii) {
                u32 tok0 = lane_half + ii * 2u;
                if (tok0 < m) {
                    u32 pair = sorted_pairs[t_start + tok0];
                    u32 sl = pair & 0xffffu; u32 tk = pair >> 16;
                    float pr = *(const float *)(probs + (u64)sl * p_nb1 + (u64)tk * p_nb2);
                    __builtin_amdgcn_global_atomic_fadd_f32((__attribute__((address_space(1))) float *)(c + (u64)row * c_nb0 + (u64)tk * c_nb1), acc0[ii] * pr);
                }
            }
            if (has_hi) {
                #pragma unroll
                for (u32 ii = 0u; ii < 8u; ++ii) {
                    u32 tok1 = 16u + lane_half + ii * 2u;
                    if (tok1 < m) {
                        u32 pair = sorted_pairs[t_start + tok1];
                        u32 sl = pair & 0xffffu; u32 tk = pair >> 16;
                        float pr = *(const float *)(probs + (u64)sl * p_nb1 + (u64)tk * p_nb2);
                        __builtin_amdgcn_global_atomic_fadd_f32((__attribute__((address_space(1))) float *)(c + (u64)row * c_nb0 + (u64)tk * c_nb1), acc1[ii] * pr);
                    }
                }
            }
        }
    }"""
        else:
            epilogue_common = r"""
    {
        const u32 row = m_tile * 64u + wid * 16u + lane_rc;
        if (row < n) {
            float sa_val = 1.0f;
            if (scale_as) {
                if (sa_mode == 1u) sa_val = *(const float *)scale_as;
                else if (sa_mode == 2u) sa_val = *(const float *)(scale_as + (u64)exp_id * sa_nb0);
                else sa_val = *(const float *)(scale_as + (u64)exp_id * sa_nb1 + (u64)row * sa_nb0);
            }
            #pragma unroll
            for (u32 ii = 0u; ii < 8u; ++ii) {
                u32 tok0 = lane_half + ii * 2u;
                if (tok0 < m) {
                    u32 pair = sorted_pairs[t_start + tok0];
                    *(float *)(c + (u64)row * c_nb0 + (u64)(pair & 0xffffu) * c_nb1 + (u64)(pair >> 16) * c_nb2) = acc0[ii] * sa_val;
                }
            }
            if (has_hi) {
                #pragma unroll
                for (u32 ii = 0u; ii < 8u; ++ii) {
                    u32 tok1 = 16u + lane_half + ii * 2u;
                    if (tok1 < m) {
                        u32 pair = sorted_pairs[t_start + tok1];
                        *(float *)(c + (u64)row * c_nb0 + (u64)(pair & 0xffffu) * c_nb1 + (u64)(pair >> 16) * c_nb2) = acc1[ii] * sa_val;
                    }
                }
            }
        }
    }"""

        a_as = "__attribute__((address_space(1))) " if tname in ("bf16", "f16") else ""
        header_common = f"""
    __attribute__((address_space(3), aligned(16))) static f16 lds_a0[64 * 64];
    __attribute__((address_space(3), aligned(16))) static f16 lds_a1[64 * 64];
    __attribute__((address_space(3), aligned(16))) static f16 lds_b0[32 * 64];
    __attribute__((address_space(3), aligned(16))) static f16 lds_b1[32 * 64];
    const u32 wg = WG_X();
    const u32 m_tile = wg % m_tiles;
    const u32 t_idx  = wg / m_tiles;
    if (t_idx >= meta[0]) return;
    const u32 exp_id  = tile_desc[t_idx * 3u + 0u];
    const u32 t_start = tile_desc[t_idx * 3u + 1u];
    const u32 m       = tile_desc[t_idx * 3u + 2u];
    const u32 tid = LID_X();
    const u32 wid = tid >> 5;
    const u32 lane = tid & 31u;
    const u32 lane_rc = lane & 15u;
    const u32 lane_half = lane >> 4;
    const u32 sr_b = tid >> 3;
    const u32 g8_b = tid & 7u;
    const {a_as}u8 * a_b = as + (u64)exp_id * a_nb2;
    const u8 * b_b = b_pad + (u64)t_start * b_nb1;
    const bool m_full = (m_tile * 64u + 64u <= n);
    const bool has_hi = (m > 16u);
    const u32 lb_off0 = sr_b * 64u + (g8_b ^ ((sr_b >> 1) & 7u)) * 8u;
    const u32 lb_off1 = (sr_b + 16u) * 64u + (g8_b ^ (((sr_b + 16u) >> 1) & 7u)) * 8u;
    const u8 * bp_base0 = b_b + (u64)sr_b * b_nb1 + (u64)g8_b * 16u;
    const u8 * bp_base1 = b_b + (u64)(sr_b + 16u) * b_nb1 + (u64)g8_b * 16u;
    const bool b0_ok = (sr_b < m);
    const bool b1_ok = (sr_b + 16u < m);
    f32x8 acc0 = {{0,0,0,0,0,0,0,0}};
    f32x8 acc1 = {{0,0,0,0,0,0,0,0}};
"""
        if tname in ("bf16", "f16"):
            body = header_common + f"""
    const u32 nk = (k + 63u) >> 6;
    const u32 k_off = (nk >= 32u) ? ((m_tile * 7u + exp_id * 11u) & 31u)
                    : ((nk > 8u) ? ((m_tile * 3u + exp_id * 5u) & 7u) : 0u);
    if (nk > 0u) {{
        const u32 la_off0 = (sr_b + 0u)  * 64u + (g8_b ^ (((sr_b + 0u)  >> 1) & 7u)) * 8u;
        const u32 la_off1 = (sr_b + 16u) * 64u + (g8_b ^ (((sr_b + 16u) >> 1) & 7u)) * 8u;
        const u32 la_off2 = (sr_b + 32u) * 64u + (g8_b ^ (((sr_b + 32u) >> 1) & 7u)) * 8u;
        const u32 la_off3 = (sr_b + 48u) * 64u + (g8_b ^ (((sr_b + 48u) >> 1) & 7u)) * 8u;
        const u64 s16 = (u64)16u * a_nb1;
        if (m_full && ((k & 63u) == 0u)) {{
            const __attribute__((address_space(1))) u8 * ap_base = a_b + (u64)(m_tile * 64u + sr_b) * a_nb1 + (u64)g8_b * 16u;
            {{
                const u64 kbo = (u64)(k_off << 6) * 2u;
                const __attribute__((address_space(1))) u8 * ap = ap_base + kbo;
                u32x4 pa0 = __builtin_nontemporal_load((const __attribute__((address_space(1))) u32x4 *)(ap));
                u32x4 pa1 = __builtin_nontemporal_load((const __attribute__((address_space(1))) u32x4 *)(ap + s16));
                u32x4 pa2 = __builtin_nontemporal_load((const __attribute__((address_space(1))) u32x4 *)(ap + s16 * 2u));
                u32x4 pa3 = __builtin_nontemporal_load((const __attribute__((address_space(1))) u32x4 *)(ap + s16 * 3u));
                u32x4 pb0 = b0_ok ? *(const u32x4 *)(bp_base0 + kbo) : (u32x4){{0,0,0,0}};
                u32x4 pb1 = (has_hi && b1_ok) ? *(const u32x4 *)(bp_base1 + kbo) : (u32x4){{0,0,0,0}};
                *(__attribute__((address_space(3))) u32x4 *)(lds_a0 + la_off0) = pa0;
                *(__attribute__((address_space(3))) u32x4 *)(lds_a0 + la_off1) = pa1;
                *(__attribute__((address_space(3))) u32x4 *)(lds_a0 + la_off2) = pa2;
                *(__attribute__((address_space(3))) u32x4 *)(lds_a0 + la_off3) = pa3;
                *(__attribute__((address_space(3))) u32x4 *)(lds_b0 + lb_off0) = pb0;
                if (has_hi) *(__attribute__((address_space(3))) u32x4 *)(lds_b0 + lb_off1) = pb1;
            }}
            BARRIER();
            for (u32 ki = 0u; ki + 1u < nk; ++ki) {{
                __attribute__((address_space(3))) f16 * la_cur = (ki & 1u) ? lds_a1 : lds_a0;
                __attribute__((address_space(3))) f16 * lb_cur = (ki & 1u) ? lds_b1 : lds_b0;
                __attribute__((address_space(3))) f16 * la_nxt = (ki & 1u) ? lds_a0 : lds_a1;
                __attribute__((address_space(3))) f16 * lb_nxt = (ki & 1u) ? lds_b0 : lds_b1;
                u32 kn = ki + 1u + k_off; if (kn >= nk) kn -= nk;
                const u64 kbo = (u64)(kn << 6) * 2u;
                const __attribute__((address_space(1))) u8 * ap = ap_base + kbo;
                u32x4 pa0 = __builtin_nontemporal_load((const __attribute__((address_space(1))) u32x4 *)(ap));
                u32x4 pa1 = __builtin_nontemporal_load((const __attribute__((address_space(1))) u32x4 *)(ap + s16));
                u32x4 pa2 = __builtin_nontemporal_load((const __attribute__((address_space(1))) u32x4 *)(ap + s16 * 2u));
                u32x4 pa3 = __builtin_nontemporal_load((const __attribute__((address_space(1))) u32x4 *)(ap + s16 * 3u));
                u32x4 pb0 = b0_ok ? *(const u32x4 *)(bp_base0 + kbo) : (u32x4){{0,0,0,0}};
                u32x4 pb1 = (has_hi && b1_ok) ? *(const u32x4 *)(bp_base1 + kbo) : (u32x4){{0,0,0,0}};
                __asm__ __volatile__("" : "+v"(pa0), "+v"(pa1), "+v"(pa2), "+v"(pa3), "+v"(pb0), "+v"(pb1) :: "memory");
{wmma_all_slices("la_cur", "lb_cur")}
                *(__attribute__((address_space(3))) u32x4 *)(la_nxt + la_off0) = pa0;
                *(__attribute__((address_space(3))) u32x4 *)(la_nxt + la_off1) = pa1;
                *(__attribute__((address_space(3))) u32x4 *)(la_nxt + la_off2) = pa2;
                *(__attribute__((address_space(3))) u32x4 *)(la_nxt + la_off3) = pa3;
                *(__attribute__((address_space(3))) u32x4 *)(lb_nxt + lb_off0) = pb0;
                if (has_hi) *(__attribute__((address_space(3))) u32x4 *)(lb_nxt + lb_off1) = pb1;
                BARRIER();
            }}
            {{
                __attribute__((address_space(3))) f16 * la_end = ((nk - 1u) & 1u) ? lds_a1 : lds_a0;
                __attribute__((address_space(3))) f16 * lb_end = ((nk - 1u) & 1u) ? lds_b1 : lds_b0;
{wmma_all_slices("la_end", "lb_end")}
            }}
        }} else {{
            #define LD_BF_SAFE_(P_, KB_, DST_) do {{ \\
                const u32 row_ = m_tile * 64u + sr_b + (P_) * 16u; \\
                const u32 k0_ = (KB_) + g8_b * 8u; \\
                if (row_ < n && k0_ + 8u <= k) {{ \\
                    (DST_) = *(const __attribute__((address_space(1))) u32x4 *)(a_b + (u64)row_ * a_nb1 + (u64)k0_ * 2u); \\
                }} else {{ \\
                    union {{ u32x4 v; u16 u[8]; }} cv_; \\
                    const __attribute__((address_space(1))) u16 * ap_ = (const __attribute__((address_space(1))) u16 *)(a_b + (u64)row_ * a_nb1); \\
                    for (u32 j_ = 0u; j_ < 8u; ++j_) cv_.u[j_] = (row_ < n && k0_ + j_ < k) ? ap_[k0_ + j_] : 0u; \\
                    (DST_) = cv_.v; \\
                }} \\
            }} while (0)
            for (u32 ki = 0u; ki < nk; ++ki) {{
                const u32 kb = ki << 6;
                u32x4 pa0, pa1, pa2, pa3;
                LD_BF_SAFE_(0u, kb, pa0); LD_BF_SAFE_(1u, kb, pa1);
                LD_BF_SAFE_(2u, kb, pa2); LD_BF_SAFE_(3u, kb, pa3);
                u32x4 pb0 = b0_ok ? *(const u32x4 *)(bp_base0 + (u64)kb * 2u) : (u32x4){{0,0,0,0}};
                u32x4 pb1 = (has_hi && b1_ok) ? *(const u32x4 *)(bp_base1 + (u64)kb * 2u) : (u32x4){{0,0,0,0}};
                *(__attribute__((address_space(3))) u32x4 *)(lds_a0 + la_off0) = pa0;
                *(__attribute__((address_space(3))) u32x4 *)(lds_a0 + la_off1) = pa1;
                *(__attribute__((address_space(3))) u32x4 *)(lds_a0 + la_off2) = pa2;
                *(__attribute__((address_space(3))) u32x4 *)(lds_a0 + la_off3) = pa3;
                *(__attribute__((address_space(3))) u32x4 *)(lds_b0 + lb_off0) = pb0;
                if (has_hi) *(__attribute__((address_space(3))) u32x4 *)(lds_b0 + lb_off1) = pb1;
                BARRIER();
{wmma_all_slices("lds_a0", "lds_b0")}
                if (ki + 1u < nk) BARRIER();
            }}
            #undef LD_BF_SAFE_
        }}
    }}
""" + epilogue_common
        elif tname == "q8_0":
            body = header_common + f"""
    const u32 sr4 = tid >> 2;
    const u32 g4  = tid & 3u;
    const u32 g4_blk = g4 >> 1;
    const u32 g4_hi  = (g4 & 1u) * 16u;
    const u32 row0 = m_tile * 64u + sr4;
    const u32 row1 = row0 + 32u;
    const u32 g8_0 = g4 * 2u;
    const u32 p_odd = sr4 & 1u;
    const u32 la_o0a = sr4 * 64u + ((g8_0 + p_odd) ^ ((sr4 >> 1) & 7u)) * 8u;
    const u32 la_o0b = sr4 * 64u + ((g8_0 + (1u - p_odd)) ^ ((sr4 >> 1) & 7u)) * 8u;
    const u32 la_o1a = (sr4 + 32u) * 64u + ((g8_0 + p_odd) ^ (((sr4 + 32u) >> 1) & 7u)) * 8u;
    const u32 la_o1b = (sr4 + 32u) * 64u + ((g8_0 + (1u - p_odd)) ^ (((sr4 + 32u) >> 1) & 7u)) * 8u;
    const u32 nk = (k + 63u) >> 6;
    const u32 k_off = (nk >= 32u) ? ((m_tile * 7u + exp_id * 11u) & 31u)
                    : ((nk > 8u) ? ((m_tile * 3u + exp_id * 5u) & 7u) : 0u);
    #define UNPACK_Q8_16_(D_, Q_, V0_, V1_) do {{ \\
        union {{ u16 u; f16 f; }} hd_; hd_.u = (D_); \\
        (V0_) = (u32x4){{ \\
            pack_f16_mul_i8_(hd_.f, (i8)(Q_)[0], (i8)((Q_)[0]>>8)), \\
            pack_f16_mul_i8_(hd_.f, (i8)((Q_)[0]>>16), (i8)((Q_)[0]>>24)), \\
            pack_f16_mul_i8_(hd_.f, (i8)(Q_)[1], (i8)((Q_)[1]>>8)), \\
            pack_f16_mul_i8_(hd_.f, (i8)((Q_)[1]>>16), (i8)((Q_)[1]>>24))}}; \\
        (V1_) = (u32x4){{ \\
            pack_f16_mul_i8_(hd_.f, (i8)(Q_)[2], (i8)((Q_)[2]>>8)), \\
            pack_f16_mul_i8_(hd_.f, (i8)((Q_)[2]>>16), (i8)((Q_)[2]>>24)), \\
            pack_f16_mul_i8_(hd_.f, (i8)(Q_)[3], (i8)((Q_)[3]>>8)), \\
            pack_f16_mul_i8_(hd_.f, (i8)((Q_)[3]>>16), (i8)((Q_)[3]>>24))}}; \\
    }} while (0)
    if (nk > 0u) {{
        const bool fast_k = m_full && ((k & 63u) == 0u);
        const u8 * a_r0 = a_b + (u64)row0 * a_nb1 + (u64)g4_blk * 34u;
        const u8 * a_r1 = a_b + (u64)row1 * a_nb1 + (u64)g4_blk * 34u;
        u16 d0 = 0u, d1 = 0u;
        u32x4 q0 = {{0,0,0,0}}, q1 = {{0,0,0,0}};
        u32x4 pb0 = {{0,0,0,0}}, pb1 = {{0,0,0,0}};
        {{
            const u32 kb0 = fast_k ? (k_off << 6) : 0u;
            const u64 boff = (u64)(kb0 >> 5) * 34u;
            if (fast_k || (row0 < n && kb0 + g4 * 16u < k)) {{
                d0 = *(const u16_u *)(a_r0 + boff);
                q0 = *(const u32x4_u *)(a_r0 + boff + 2u + g4_hi);
            }}
            if (fast_k || (row1 < n && kb0 + g4 * 16u < k)) {{
                d1 = *(const u16_u *)(a_r1 + boff);
                q1 = *(const u32x4_u *)(a_r1 + boff + 2u + g4_hi);
            }}
            if (b0_ok) pb0 = *(const u32x4 *)(bp_base0 + (u64)kb0 * 2u);
            if (has_hi && b1_ok) pb1 = *(const u32x4 *)(bp_base1 + (u64)kb0 * 2u);
            u32x4 v0a, v0b, v1a, v1b;
            UNPACK_Q8_16_(d0, q0, v0a, v0b);
            UNPACK_Q8_16_(d1, q1, v1a, v1b);
            *(__attribute__((address_space(3))) u32x4 *)(lds_a0 + la_o0a) = p_odd ? v0b : v0a;
            *(__attribute__((address_space(3))) u32x4 *)(lds_a0 + la_o0b) = p_odd ? v0a : v0b;
            *(__attribute__((address_space(3))) u32x4 *)(lds_a0 + la_o1a) = p_odd ? v1b : v1a;
            *(__attribute__((address_space(3))) u32x4 *)(lds_a0 + la_o1b) = p_odd ? v1a : v1b;
            *(__attribute__((address_space(3))) u32x4 *)(lds_b0 + lb_off0) = pb0;
            if (has_hi) *(__attribute__((address_space(3))) u32x4 *)(lds_b0 + lb_off1) = pb1;
        }}
        BARRIER();
        for (u32 ki = 0u; ki + 1u < nk; ++ki) {{
            __attribute__((address_space(3))) f16 * la_cur = (ki & 1u) ? lds_a1 : lds_a0;
            __attribute__((address_space(3))) f16 * lb_cur = (ki & 1u) ? lds_b1 : lds_b0;
            __attribute__((address_space(3))) f16 * la_nxt = (ki & 1u) ? lds_a0 : lds_a1;
            __attribute__((address_space(3))) f16 * lb_nxt = (ki & 1u) ? lds_b0 : lds_b1;
            u32 kn = ki + 1u;
            if (fast_k) {{ kn += k_off; if (kn >= nk) kn -= nk; }}
            const u32 kbn = kn << 6;
            const u64 boff = (u64)(kbn >> 5) * 34u;
            d0 = 0u; d1 = 0u; q0 = (u32x4){{0,0,0,0}}; q1 = (u32x4){{0,0,0,0}};
            if (fast_k || (row0 < n && kbn + g4 * 16u < k)) {{
                d0 = *(const u16_u *)(a_r0 + boff);
                q0 = *(const u32x4_u *)(a_r0 + boff + 2u + g4_hi);
            }}
            if (fast_k || (row1 < n && kbn + g4 * 16u < k)) {{
                d1 = *(const u16_u *)(a_r1 + boff);
                q1 = *(const u32x4_u *)(a_r1 + boff + 2u + g4_hi);
            }}
            pb0 = b0_ok ? *(const u32x4 *)(bp_base0 + (u64)kbn * 2u) : (u32x4){{0,0,0,0}};
            pb1 = (has_hi && b1_ok) ? *(const u32x4 *)(bp_base1 + (u64)kbn * 2u) : (u32x4){{0,0,0,0}};
            __builtin_amdgcn_sched_barrier(0);
{wmma_all_slices("la_cur", "lb_cur")}
            u32x4 v0a, v0b, v1a, v1b;
            UNPACK_Q8_16_(d0, q0, v0a, v0b);
            UNPACK_Q8_16_(d1, q1, v1a, v1b);
            *(__attribute__((address_space(3))) u32x4 *)(la_nxt + la_o0a) = p_odd ? v0b : v0a;
            *(__attribute__((address_space(3))) u32x4 *)(la_nxt + la_o0b) = p_odd ? v0a : v0b;
            *(__attribute__((address_space(3))) u32x4 *)(la_nxt + la_o1a) = p_odd ? v1b : v1a;
            *(__attribute__((address_space(3))) u32x4 *)(la_nxt + la_o1b) = p_odd ? v1a : v1b;
            *(__attribute__((address_space(3))) u32x4 *)(lb_nxt + lb_off0) = pb0;
            if (has_hi) *(__attribute__((address_space(3))) u32x4 *)(lb_nxt + lb_off1) = pb1;
            BARRIER();
        }}
        {{
            __attribute__((address_space(3))) f16 * la_end = ((nk - 1u) & 1u) ? lds_a1 : lds_a0;
            __attribute__((address_space(3))) f16 * lb_end = ((nk - 1u) & 1u) ? lds_b1 : lds_b0;
{wmma_all_slices("la_end", "lb_end")}
        }}
    }}
    #undef UNPACK_Q8_16_
""" + epilogue_common
        elif tname == "q4_0":
            body = header_common + f"""
    const u32 sr2 = tid >> 1;
    const u32 g2  = tid & 1u;
    const u32 row0 = m_tile * 64u + sr2;
    const u32 sw_a = (sr2 >> 1) & 7u;
    const u32 la_o0 = sr2 * 64u + ((g2 * 4u + 0u) ^ sw_a) * 8u;
    const u32 la_o1 = sr2 * 64u + ((g2 * 4u + 1u) ^ sw_a) * 8u;
    const u32 la_o2 = sr2 * 64u + ((g2 * 4u + 2u) ^ sw_a) * 8u;
    const u32 la_o3 = sr2 * 64u + ((g2 * 4u + 3u) ^ sw_a) * 8u;
    const u32 nk = (k + 63u) >> 6;
    const u32 k_off = (nk >= 32u) ? ((m_tile * 7u + exp_id * 11u) & 31u)
                    : ((nk > 8u) ? ((m_tile * 3u + exp_id * 5u) & 7u) : 0u);
    #define UNPACK_Q40_32_(D_, Q_, LO0_, LO1_, HI0_, HI1_) do {{ \\
        union {{ u16 u; f16 f; }} hd_; hd_.u = (D_); \\
        f16 dl_ = hd_.f; f16 ml_ = (f16)(-8.0f * (float)dl_); \\
        (LO0_) = (u32x4){{ \\
            pack_f16_fma_u4_(dl_, ml_, (Q_)[0]&15u, ((Q_)[0]>>8)&15u), \\
            pack_f16_fma_u4_(dl_, ml_, ((Q_)[0]>>16)&15u, ((Q_)[0]>>24)&15u), \\
            pack_f16_fma_u4_(dl_, ml_, (Q_)[1]&15u, ((Q_)[1]>>8)&15u), \\
            pack_f16_fma_u4_(dl_, ml_, ((Q_)[1]>>16)&15u, ((Q_)[1]>>24)&15u)}}; \\
        (LO1_) = (u32x4){{ \\
            pack_f16_fma_u4_(dl_, ml_, (Q_)[2]&15u, ((Q_)[2]>>8)&15u), \\
            pack_f16_fma_u4_(dl_, ml_, ((Q_)[2]>>16)&15u, ((Q_)[2]>>24)&15u), \\
            pack_f16_fma_u4_(dl_, ml_, (Q_)[3]&15u, ((Q_)[3]>>8)&15u), \\
            pack_f16_fma_u4_(dl_, ml_, ((Q_)[3]>>16)&15u, ((Q_)[3]>>24)&15u)}}; \\
        (HI0_) = (u32x4){{ \\
            pack_f16_fma_u4_(dl_, ml_, ((Q_)[0]>>4)&15u, ((Q_)[0]>>12)&15u), \\
            pack_f16_fma_u4_(dl_, ml_, ((Q_)[0]>>20)&15u, ((Q_)[0]>>28)&15u), \\
            pack_f16_fma_u4_(dl_, ml_, ((Q_)[1]>>4)&15u, ((Q_)[1]>>12)&15u), \\
            pack_f16_fma_u4_(dl_, ml_, ((Q_)[1]>>20)&15u, ((Q_)[1]>>28)&15u)}}; \\
        (HI1_) = (u32x4){{ \\
            pack_f16_fma_u4_(dl_, ml_, ((Q_)[2]>>4)&15u, ((Q_)[2]>>12)&15u), \\
            pack_f16_fma_u4_(dl_, ml_, ((Q_)[2]>>20)&15u, ((Q_)[2]>>28)&15u), \\
            pack_f16_fma_u4_(dl_, ml_, ((Q_)[3]>>4)&15u, ((Q_)[3]>>12)&15u), \\
            pack_f16_fma_u4_(dl_, ml_, ((Q_)[3]>>20)&15u, ((Q_)[3]>>28)&15u)}}; \\
    }} while (0)
    if (nk > 0u) {{
        const bool fast_k = m_full && ((k & 63u) == 0u);
        const u8 * a_r = a_b + (u64)row0 * a_nb1 + (u64)g2 * 18u;
        u16 d0 = 0u;
        u32x4 q0 = {{0,0,0,0}};
        u32x4 pb0 = {{0,0,0,0}}, pb1 = {{0,0,0,0}};
        {{
            const u32 kb0 = fast_k ? (k_off << 6) : 0u;
            const u64 boff = (u64)(kb0 >> 5) * 18u;
            if (fast_k || (row0 < n && kb0 + g2 * 32u < k)) {{
                d0 = *(const u16_u *)(a_r + boff);
                q0 = *(const u32x4_u *)(a_r + boff + 2u);
            }}
            if (b0_ok) pb0 = *(const u32x4 *)(bp_base0 + (u64)kb0 * 2u);
            if (has_hi && b1_ok) pb1 = *(const u32x4 *)(bp_base1 + (u64)kb0 * 2u);
            u32x4 lo0, lo1, hi0, hi1;
            UNPACK_Q40_32_(d0, q0, lo0, lo1, hi0, hi1);
            *(__attribute__((address_space(3))) u32x4 *)(lds_a0 + la_o0) = lo0;
            *(__attribute__((address_space(3))) u32x4 *)(lds_a0 + la_o1) = lo1;
            *(__attribute__((address_space(3))) u32x4 *)(lds_a0 + la_o2) = hi0;
            *(__attribute__((address_space(3))) u32x4 *)(lds_a0 + la_o3) = hi1;
            *(__attribute__((address_space(3))) u32x4 *)(lds_b0 + lb_off0) = pb0;
            if (has_hi) *(__attribute__((address_space(3))) u32x4 *)(lds_b0 + lb_off1) = pb1;
        }}
        BARRIER();
        for (u32 ki = 0u; ki + 1u < nk; ++ki) {{
            __attribute__((address_space(3))) f16 * la_cur = (ki & 1u) ? lds_a1 : lds_a0;
            __attribute__((address_space(3))) f16 * lb_cur = (ki & 1u) ? lds_b1 : lds_b0;
            __attribute__((address_space(3))) f16 * la_nxt = (ki & 1u) ? lds_a0 : lds_a1;
            __attribute__((address_space(3))) f16 * lb_nxt = (ki & 1u) ? lds_b0 : lds_b1;
            u32 kn = ki + 1u;
            if (fast_k) {{ kn += k_off; if (kn >= nk) kn -= nk; }}
            const u32 kbn = kn << 6;
            const u64 boff = (u64)(kbn >> 5) * 18u;
            d0 = 0u; q0 = (u32x4){{0,0,0,0}};
            if (fast_k || (row0 < n && kbn + g2 * 32u < k)) {{
                d0 = *(const u16_u *)(a_r + boff);
                q0 = *(const u32x4_u *)(a_r + boff + 2u);
            }}
            pb0 = b0_ok ? *(const u32x4 *)(bp_base0 + (u64)kbn * 2u) : (u32x4){{0,0,0,0}};
            pb1 = (has_hi && b1_ok) ? *(const u32x4 *)(bp_base1 + (u64)kbn * 2u) : (u32x4){{0,0,0,0}};
            __builtin_amdgcn_sched_barrier(0);
{wmma_all_slices("la_cur", "lb_cur")}
            u32x4 lo0, lo1, hi0, hi1;
            UNPACK_Q40_32_(d0, q0, lo0, lo1, hi0, hi1);
            *(__attribute__((address_space(3))) u32x4 *)(la_nxt + la_o0) = lo0;
            *(__attribute__((address_space(3))) u32x4 *)(la_nxt + la_o1) = lo1;
            *(__attribute__((address_space(3))) u32x4 *)(la_nxt + la_o2) = hi0;
            *(__attribute__((address_space(3))) u32x4 *)(la_nxt + la_o3) = hi1;
            *(__attribute__((address_space(3))) u32x4 *)(lb_nxt + lb_off0) = pb0;
            if (has_hi) *(__attribute__((address_space(3))) u32x4 *)(lb_nxt + lb_off1) = pb1;
            BARRIER();
        }}
        {{
            __attribute__((address_space(3))) f16 * la_end = ((nk - 1u) & 1u) ? lds_a1 : lds_a0;
            __attribute__((address_space(3))) f16 * lb_end = ((nk - 1u) & 1u) ? lds_b1 : lds_b0;
{wmma_all_slices("la_end", "lb_end")}
        }}
    }}
    #undef UNPACK_Q40_32_
""" + epilogue_common
        elif tname == "q4_k":
            body = header_common + f"""
    const u32 sr2 = tid >> 1;
    const u32 g2  = tid & 1u;
    const u32 row0 = m_tile * 64u + sr2;
    const u32 sw_a = (sr2 >> 1) & 7u;
    const u32 la_o0 = sr2 * 64u + ((g2 * 2u + 0u) ^ sw_a) * 8u;
    const u32 la_o1 = sr2 * 64u + ((g2 * 2u + 1u) ^ sw_a) * 8u;
    const u32 la_o2 = sr2 * 64u + ((4u + g2 * 2u + 0u) ^ sw_a) * 8u;
    const u32 la_o3 = sr2 * 64u + ((4u + g2 * 2u + 1u) ^ sw_a) * 8u;
    const u32 nsb = k >> 8;
    const u32 sb_off = (nsb >= 8u) ? ((m_tile * 3u + exp_id * 5u) & 7u) : 0u;
    #define UNPACK_Q4K_64_(DL0_, ML0_, DL1_, ML1_, Q_, LO0_, LO1_, HI0_, HI1_) do {{ \\
        (LO0_) = (u32x4){{ \\
            pack_f16_fma_u4_((DL0_), (ML0_), (Q_)[0]&15u, ((Q_)[0]>>8)&15u), \\
            pack_f16_fma_u4_((DL0_), (ML0_), ((Q_)[0]>>16)&15u, ((Q_)[0]>>24)&15u), \\
            pack_f16_fma_u4_((DL0_), (ML0_), (Q_)[1]&15u, ((Q_)[1]>>8)&15u), \\
            pack_f16_fma_u4_((DL0_), (ML0_), ((Q_)[1]>>16)&15u, ((Q_)[1]>>24)&15u)}}; \\
        (LO1_) = (u32x4){{ \\
            pack_f16_fma_u4_((DL0_), (ML0_), (Q_)[2]&15u, ((Q_)[2]>>8)&15u), \\
            pack_f16_fma_u4_((DL0_), (ML0_), ((Q_)[2]>>16)&15u, ((Q_)[2]>>24)&15u), \\
            pack_f16_fma_u4_((DL0_), (ML0_), (Q_)[3]&15u, ((Q_)[3]>>8)&15u), \\
            pack_f16_fma_u4_((DL0_), (ML0_), ((Q_)[3]>>16)&15u, ((Q_)[3]>>24)&15u)}}; \\
        (HI0_) = (u32x4){{ \\
            pack_f16_fma_u4_((DL1_), (ML1_), ((Q_)[0]>>4)&15u, ((Q_)[0]>>12)&15u), \\
            pack_f16_fma_u4_((DL1_), (ML1_), ((Q_)[0]>>20)&15u, ((Q_)[0]>>28)&15u), \\
            pack_f16_fma_u4_((DL1_), (ML1_), ((Q_)[1]>>4)&15u, ((Q_)[1]>>12)&15u), \\
            pack_f16_fma_u4_((DL1_), (ML1_), ((Q_)[1]>>20)&15u, ((Q_)[1]>>28)&15u)}}; \\
        (HI1_) = (u32x4){{ \\
            pack_f16_fma_u4_((DL1_), (ML1_), ((Q_)[2]>>4)&15u, ((Q_)[2]>>12)&15u), \\
            pack_f16_fma_u4_((DL1_), (ML1_), ((Q_)[2]>>20)&15u, ((Q_)[2]>>28)&15u), \\
            pack_f16_fma_u4_((DL1_), (ML1_), ((Q_)[3]>>4)&15u, ((Q_)[3]>>12)&15u), \\
            pack_f16_fma_u4_((DL1_), (ML1_), ((Q_)[3]>>20)&15u, ((Q_)[3]>>28)&15u)}}; \\
    }} while (0)
    #define DECODE_Q4K_SC_(HDR_, CH_, DL0_, ML0_, DL1_, ML1_) do {{ \\
        float d_ = fp16_to_f32((u16)(HDR_)[0]); \\
        float dm_ = -fp16_to_f32((u16)((HDR_)[0] >> 16)); \\
        u32 sw0_ = (HDR_)[1], sw1_ = (HDR_)[2], sw2_ = (HDR_)[3]; \\
        u32 sc0_, sc1_, m0_, m1_; \\
        if ((CH_) == 0u) {{ \\
            sc0_ = sw0_ & 63u; sc1_ = (sw0_ >> 8) & 63u; \\
            m0_  = sw1_ & 63u; m1_  = (sw1_ >> 8) & 63u; \\
        }} else if ((CH_) == 1u) {{ \\
            sc0_ = (sw0_ >> 16) & 63u; sc1_ = (sw0_ >> 24) & 63u; \\
            m0_  = (sw1_ >> 16) & 63u; m1_  = (sw1_ >> 24) & 63u; \\
        }} else if ((CH_) == 2u) {{ \\
            sc0_ = (sw2_ & 15u) | ((sw0_ >> 2) & 48u); \\
            m0_  = ((sw2_ >> 4) & 15u) | ((sw1_ >> 2) & 48u); \\
            sc1_ = ((sw2_ >> 8) & 15u) | ((sw0_ >> 10) & 48u); \\
            m1_  = ((sw2_ >> 12) & 15u) | ((sw1_ >> 10) & 48u); \\
        }} else {{ \\
            u32 bh_ = sw2_ >> 16, bs_ = sw0_ >> 16, bm_ = sw1_ >> 16; \\
            sc0_ = (bh_ & 15u) | ((bs_ >> 2) & 48u); \\
            m0_  = ((bh_ >> 4) & 15u) | ((bm_ >> 2) & 48u); \\
            sc1_ = ((bh_ >> 8) & 15u) | ((bs_ >> 10) & 48u); \\
            m1_  = ((bh_ >> 12) & 15u) | ((bm_ >> 10) & 48u); \\
        }} \\
        (DL0_) = (f16)(d_ * (float)sc0_); (ML0_) = (f16)(dm_ * (float)m0_); \\
        (DL1_) = (f16)(d_ * (float)sc1_); (ML1_) = (f16)(dm_ * (float)m1_); \\
    }} while (0)
    if (nsb > 0u) {{
        const bool row_ok = m_full || (row0 < n);
        const u8 * a_r = a_b + (u64)row0 * a_nb1;
        u32x4 hdr = {{0,0,0,0}}, q0 = {{0,0,0,0}};
        u32x4 pb0 = {{0,0,0,0}}, pb1 = {{0,0,0,0}};
        {{
            const u32 sb0 = sb_off;
            const u8 * blkp = a_r + (u64)sb0 * 144u;
            if (row_ok) {{
                hdr = *(const u32x4_u *)blkp;
                q0 = *(const u32x4_u *)(blkp + 16u + g2 * 16u);
            }}
            const u64 kbo = (u64)(sb0 << 8) * 2u;
            if (b0_ok) pb0 = *(const u32x4 *)(bp_base0 + kbo);
            if (has_hi && b1_ok) pb1 = *(const u32x4 *)(bp_base1 + kbo);
            f16 dl0, ml0, dl1, ml1;
            DECODE_Q4K_SC_(hdr, 0u, dl0, ml0, dl1, ml1);
            u32x4 lo0, lo1, hi0, hi1;
            UNPACK_Q4K_64_(dl0, ml0, dl1, ml1, q0, lo0, lo1, hi0, hi1);
            *(__attribute__((address_space(3))) u32x4 *)(lds_a0 + la_o0) = lo0;
            *(__attribute__((address_space(3))) u32x4 *)(lds_a0 + la_o1) = lo1;
            *(__attribute__((address_space(3))) u32x4 *)(lds_a0 + la_o2) = hi0;
            *(__attribute__((address_space(3))) u32x4 *)(lds_a0 + la_o3) = hi1;
            *(__attribute__((address_space(3))) u32x4 *)(lds_b0 + lb_off0) = pb0;
            if (has_hi) *(__attribute__((address_space(3))) u32x4 *)(lds_b0 + lb_off1) = pb1;
        }}
        BARRIER();
        const u32 total_ch = nsb * 4u;
        for (u32 ci = 0u; ci + 1u < total_ch; ++ci) {{
            __attribute__((address_space(3))) f16 * la_cur = (ci & 1u) ? lds_a1 : lds_a0;
            __attribute__((address_space(3))) f16 * lb_cur = (ci & 1u) ? lds_b1 : lds_b0;
            __attribute__((address_space(3))) f16 * la_nxt = (ci & 1u) ? lds_a0 : lds_a1;
            __attribute__((address_space(3))) f16 * lb_nxt = (ci & 1u) ? lds_b0 : lds_b1;
            const u32 nxt = ci + 1u;
            const u32 ch_n = nxt & 3u;
            u32 sb_n = (nxt >> 2) + sb_off;
            if (sb_n >= nsb) sb_n -= nsb;
            const u8 * blkp_n = a_r + (u64)sb_n * 144u;
            if (ch_n == 0u) {{
                hdr = row_ok ? *(const u32x4_u *)blkp_n : (u32x4){{0,0,0,0}};
            }}
            q0 = row_ok ? *(const u32x4_u *)(blkp_n + 16u + ch_n * 32u + g2 * 16u) : (u32x4){{0,0,0,0}};
            const u64 kbo = (u64)((sb_n << 8) + (ch_n << 6)) * 2u;
            pb0 = b0_ok ? *(const u32x4 *)(bp_base0 + kbo) : (u32x4){{0,0,0,0}};
            pb1 = (has_hi && b1_ok) ? *(const u32x4 *)(bp_base1 + kbo) : (u32x4){{0,0,0,0}};
            __builtin_amdgcn_sched_barrier(0);
{wmma_all_slices("la_cur", "lb_cur")}
            f16 dl0, ml0, dl1, ml1;
            DECODE_Q4K_SC_(hdr, ch_n, dl0, ml0, dl1, ml1);
            u32x4 lo0, lo1, hi0, hi1;
            UNPACK_Q4K_64_(dl0, ml0, dl1, ml1, q0, lo0, lo1, hi0, hi1);
            *(__attribute__((address_space(3))) u32x4 *)(la_nxt + la_o0) = lo0;
            *(__attribute__((address_space(3))) u32x4 *)(la_nxt + la_o1) = lo1;
            *(__attribute__((address_space(3))) u32x4 *)(la_nxt + la_o2) = hi0;
            *(__attribute__((address_space(3))) u32x4 *)(la_nxt + la_o3) = hi1;
            *(__attribute__((address_space(3))) u32x4 *)(lb_nxt + lb_off0) = pb0;
            if (has_hi) *(__attribute__((address_space(3))) u32x4 *)(lb_nxt + lb_off1) = pb1;
            BARRIER();
        }}
        {{
            __attribute__((address_space(3))) f16 * la_end = ((total_ch - 1u) & 1u) ? lds_a1 : lds_a0;
            __attribute__((address_space(3))) f16 * lb_end = ((total_ch - 1u) & 1u) ? lds_b1 : lds_b0;
{wmma_all_slices("la_end", "lb_end")}
        }}
    }}
    #undef UNPACK_Q4K_64_
    #undef DECODE_Q4K_SC_
""" + epilogue_common
        if fused_down:
            params = [
                "const u8 * as", "const u8 * b_pad", "const u8 * probs",
                "__attribute__((address_space(1))) u8 * c",
                "const u32 * meta", "const u32 * sorted_pairs", "const u32 * tile_desc",
                "u32 n", "u32 k", "u32 m_tiles",
                "u64 a_nb1", "u64 a_nb2", "u64 b_nb1",
                "u64 p_nb1", "u64 p_nb2", "u64 c_nb0", "u64 c_nb1",
            ]
            kname = f"k_wmma_moe_32_down_wsum_{tname}"
        else:
            params = list(moe_params)
            if tname in ("bf16", "f16"):
                params[0] = "const __attribute__((address_space(1))) u8 * as"
            kname = f"k_wmma_moe_32_{tname}"
        return emit_kernel(kname, params, body).replace(
            "__attribute__((amdgpu_kernel))",
            "__attribute__((amdgpu_kernel, amdgpu_flat_work_group_size(128, 128)))")

    for tnf in ("q8_0", "q4_0", "q4_k"):
        out.append(_emit_moe_32_db(tnf, False))
    out.append(_emit_moe_32_db("q8_0", True))

    # --- Fused MoE Prefill Gate + Up + SwiGLU WMMA (BM=64, BN=16, BK=64, Q8_0): reads B ONCE, ZERO gate/up DRAM traffic! ---
    moe_sw_params = [
        "const u8 * ag", "const u8 * au", "const u8 * b_pad", "u8 * c",
        "const u32 * meta", "const u32 * sorted_pairs", "const u32 * tile_desc",
        "u32 n", "u32 k", "u32 m_tiles",
        "u64 ag_nb1", "u64 ag_nb2", "u64 au_nb1", "u64 au_nb2", "u64 b_nb1",
        "u64 c_nb0", "u64 c_nb1", "u64 c_nb2",
    ]
    body_moe_sw = r"""
    __attribute__((address_space(3), aligned(16))) static f16 lds_ag[64 * 64];
    __attribute__((address_space(3), aligned(16))) static f16 lds_au[64 * 64];
    __attribute__((address_space(3), aligned(16))) static f16 lds_b[16 * 64];
    const u32 wg = WG_X();
    const u32 m_tile = wg % m_tiles;
    const u32 t_idx  = wg / m_tiles;
    if (t_idx >= meta[0]) return;
    const u32 exp_id  = tile_desc[t_idx * 3u + 0u];
    const u32 t_start = tile_desc[t_idx * 3u + 1u];
    const u32 m       = tile_desc[t_idx * 3u + 2u];
    const u32 tid = LID_X();
    const u32 wid = tid >> 5;
    const u32 lane = tid & 31u;
    const u32 sr0 = tid >> 3;
    const u32 g8 = tid & 7u;
    const u8 * ag_b = ag + (u64)exp_id * ag_nb2;
    const u8 * au_b = au + (u64)exp_id * au_nb2;
    const u8 * b_b  = b_pad + (u64)t_start * b_nb1;
    const u32 lane_rc = lane & 15u;
    const u32 lane_half = lane >> 4;
    const bool m_full = (m_tile * 64u + 64u <= n);
    const bool n_full = (m >= 16u);
    f32x8 acc_g = {0,0,0,0,0,0,0,0};
    f32x8 acc_u = {0,0,0,0,0,0,0,0};
    const u32 nk = (k + 63u) >> 6;
    const u32 k_off = (nk >= 32u) ? ((m_tile * 7u + exp_id * 11u) & 31u)
                    : ((nk > 8u) ? ((m_tile * 3u + exp_id * 5u) & 7u) : 0u);
    #define LD_Q8_PASS(PTR, NB1, P, KB, DST) do { \
        const u32 row_ = m_tile * 64u + sr0 + (P) * 16u; \
        const u32 k0_ = (KB) + g8 * 8u; \
        if (m_full || row_ < n) { \
            const u8 * bp_ = (PTR) + (u64)row_ * (NB1) + (u64)(k0_ >> 5) * 34u; \
            f16 dh_ = *(const f16 *)bp_; \
            const u32 off_ = (g8 & 3u) * 8u; \
            u32 q0_ = *(const u32_u *)(bp_ + 2u + off_); \
            u32 q1_ = *(const u32_u *)(bp_ + 6u + off_); \
            (DST) = (u32x4){ \
                pack_f16_mul_i8_(dh_, (i8)q0_, (i8)(q0_>>8)), pack_f16_mul_i8_(dh_, (i8)(q0_>>16), (i8)(q0_>>24)), \
                pack_f16_mul_i8_(dh_, (i8)q1_, (i8)(q1_>>8)), pack_f16_mul_i8_(dh_, (i8)(q1_>>16), (i8)(q1_>>24))}; \
        } else { (DST) = (u32x4){0,0,0,0}; } \
    } while (0)
    #define ST_LDS64(LDS, P, VAL) do { \
        u32 rl_ = sr0 + (P) * 16u; \
        *(__attribute__((address_space(3))) u32x4 *)((LDS) + rl_ * 64u + (g8 ^ ((rl_ >> 1) & 7u)) * 8u) = (VAL); \
    } while (0)
    #define RUN_SW_SLICE(KS) do { \
        f16x16 fb_ = lds_load_f16x16_bk64_(lds_b, lane_rc, (KS)); \
        f16x16 fg_ = lds_load_f16x16_bk64_(lds_ag, wid * 16u + lane_rc, (KS)); \
        f16x16 fu_ = lds_load_f16x16_bk64_(lds_au, wid * 16u + lane_rc, (KS)); \
        __builtin_amdgcn_s_setprio(1); \
        acc_g = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fb_, fg_, acc_g); \
        acc_u = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fb_, fu_, acc_u); \
        __builtin_amdgcn_s_setprio(0); \
    } while (0)
    if (nk > 0u) {
        u32x4 pg0, pg1, pg2, pg3, pu0, pu1, pu2, pu3, pb0;
        {
            const u32 kb0 = k_off << 6;
            LD_Q8_PASS(ag_b, ag_nb1, 0u, kb0, pg0); LD_Q8_PASS(au_b, au_nb1, 0u, kb0, pu0);
            LD_Q8_PASS(ag_b, ag_nb1, 1u, kb0, pg1); LD_Q8_PASS(au_b, au_nb1, 1u, kb0, pu1);
            LD_Q8_PASS(ag_b, ag_nb1, 2u, kb0, pg2); LD_Q8_PASS(au_b, au_nb1, 2u, kb0, pu2);
            LD_Q8_PASS(ag_b, ag_nb1, 3u, kb0, pg3); LD_Q8_PASS(au_b, au_nb1, 3u, kb0, pu3);
            pb0 = (n_full || sr0 < m) ? *(const u32x4 *)(b_b + (u64)sr0 * b_nb1 + (u64)(kb0 + g8 * 8u) * 2u) : (u32x4){0,0,0,0};
            ST_LDS64(lds_ag, 0u, pg0); ST_LDS64(lds_au, 0u, pu0);
            ST_LDS64(lds_ag, 1u, pg1); ST_LDS64(lds_au, 1u, pu1);
            ST_LDS64(lds_ag, 2u, pg2); ST_LDS64(lds_au, 2u, pu2);
            ST_LDS64(lds_ag, 3u, pg3); ST_LDS64(lds_au, 3u, pu3);
            ST_LDS64(lds_b,  0u, pb0);
        }
        BARRIER();
        for (u32 ki = 0u; ki + 1u < nk; ++ki) {
            u32 kn = ki + 1u + k_off; if (kn >= nk) kn -= nk;
            const u32 kbn = kn << 6;
            LD_Q8_PASS(ag_b, ag_nb1, 0u, kbn, pg0); LD_Q8_PASS(au_b, au_nb1, 0u, kbn, pu0);
            pb0 = (n_full || sr0 < m) ? *(const u32x4 *)(b_b + (u64)sr0 * b_nb1 + (u64)(kbn + g8 * 8u) * 2u) : (u32x4){0,0,0,0};
            RUN_SW_SLICE(0u);
            LD_Q8_PASS(ag_b, ag_nb1, 1u, kbn, pg1); LD_Q8_PASS(au_b, au_nb1, 1u, kbn, pu1);
            RUN_SW_SLICE(16u);
            LD_Q8_PASS(ag_b, ag_nb1, 2u, kbn, pg2); LD_Q8_PASS(au_b, au_nb1, 2u, kbn, pu2);
            RUN_SW_SLICE(32u);
            LD_Q8_PASS(ag_b, ag_nb1, 3u, kbn, pg3); LD_Q8_PASS(au_b, au_nb1, 3u, kbn, pu3);
            RUN_SW_SLICE(48u);
            BARRIER();
            ST_LDS64(lds_ag, 0u, pg0); ST_LDS64(lds_au, 0u, pu0);
            ST_LDS64(lds_ag, 1u, pg1); ST_LDS64(lds_au, 1u, pu1);
            ST_LDS64(lds_ag, 2u, pg2); ST_LDS64(lds_au, 2u, pu2);
            ST_LDS64(lds_ag, 3u, pg3); ST_LDS64(lds_au, 3u, pu3);
            ST_LDS64(lds_b,  0u, pb0);
            BARRIER();
        }
        RUN_SW_SLICE(0u);
        RUN_SW_SLICE(16u);
        RUN_SW_SLICE(32u);
        RUN_SW_SLICE(48u);
    }
    #undef LD_Q8_PASS
    #undef ST_LDS64
    #undef RUN_SW_SLICE
    {
        const u32 row = m_tile * 64u + wid * 16u + lane_rc;
        if (row < n) {
            #pragma unroll
            for (u32 ii = 0u; ii < 8u; ++ii) {
                u32 tok = lane_half + ii * 2u;
                if (tok < m) {
                    u32 pair = sorted_pairs[t_start + tok];
                    u32 sl = pair & 0xffffu; u32 tk = pair >> 16;
                    float gv = acc_g[ii];
                    float sv = (gv / (1.0f + fast_expf_(-gv))) * acc_u[ii];
                    *(float *)(c + (u64)row * c_nb0 + (u64)sl * c_nb1 + (u64)tk * c_nb2) = sv;
                }
            }
        }
    }
"""
    out.append(emit_kernel("k_wmma_moe_swiglu_16_q8_0", moe_sw_params, body_moe_sw))
    # --- High-throughput MoE BN=128 WMMA (BM=128, BN=128, BK=64, 256 threads, 32KB LDS = 2 WGs/CU!) for pp2048+ ---
    def _emit_moe_128(tname):
        is_bf = (tname == "bf16")
        vt = "i16x16" if is_bf else "f16x16"
        lf = "lds_load_i16x16_bk64_" if is_bf else "lds_load_f16x16_bk64_"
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
        cm_a = "\n".join(f"            {{ u32 rl = sr0 + {p*32}u; *(__attribute__((address_space(3))) u32x4 *)(lds_a + rl*64u + (g8 ^ ((rl >> 1) & 7u))*8u) = pa{p}; }}" for p in range(4))
        cm_b = "\n".join(f"            {{ u32 rl = sr0 + {p*32}u; *(__attribute__((address_space(3))) u32x4 *)(lds_b + rl*64u + (g8 ^ ((rl >> 1) & 7u))*8u) = pb{p}; }}" for p in range(4))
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
    const u32 k_off = (nk >= 32u) ? ((m_tile * 7u + exp_id * 11u) & 31u)
                    : ((nk > 8u) ? ((m_tile * 3u + exp_id * 5u) & 7u) : 0u);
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
    # --- ZERO-lds_a Direct-Register-A MoE WMMA (BM=64, BN=32, BK=32, 128 threads, 5KB LDS -> 240+ GB/s!) ---
    def _emit_moe_dir32(tname):
        is_bf = (tname == "bf16")
        vt = "i16x16" if is_bf else "f16x16"
        wi = "__builtin_amdgcn_wmma_f32_16x16x16_bf16_w32" if is_bf else "__builtin_amdgcn_wmma_f32_16x16x16_f16_w32"
        lf_b = "lds_load_i16x16_" if is_bf else "lds_load_f16x16_"
        if tname == "q8_0":
            load_a_dir = r"""
            f16x16 fa0, fa1;
            if (m_full || row_a < n) {
                const u8 * bp_ = a_b + (u64)row_a * a_nb1 + (u64)(kb >> 5) * 34u;
                f16 dh_ = *(const f16 *)bp_;
                u32x4 ql_ = *(const u32x4_u *)(bp_ + 2u);
                u32x4 qh_ = *(const u32x4_u *)(bp_ + 18u);
                union { u32 u[8]; f16x16 h; } u0_, u1_;
                u0_.u[0]=pack_f16_mul_i8_(dh_,(i8)ql_[0],(i8)(ql_[0]>>8));  u0_.u[1]=pack_f16_mul_i8_(dh_,(i8)(ql_[0]>>16),(i8)(ql_[0]>>24));
                u0_.u[2]=pack_f16_mul_i8_(dh_,(i8)ql_[1],(i8)(ql_[1]>>8));  u0_.u[3]=pack_f16_mul_i8_(dh_,(i8)(ql_[1]>>16),(i8)(ql_[1]>>24));
                u0_.u[4]=pack_f16_mul_i8_(dh_,(i8)ql_[2],(i8)(ql_[2]>>8));  u0_.u[5]=pack_f16_mul_i8_(dh_,(i8)(ql_[2]>>16),(i8)(ql_[2]>>24));
                u0_.u[6]=pack_f16_mul_i8_(dh_,(i8)ql_[3],(i8)(ql_[3]>>8));  u0_.u[7]=pack_f16_mul_i8_(dh_,(i8)(ql_[3]>>16),(i8)(ql_[3]>>24));
                u1_.u[0]=pack_f16_mul_i8_(dh_,(i8)qh_[0],(i8)(qh_[0]>>8));  u1_.u[1]=pack_f16_mul_i8_(dh_,(i8)(qh_[0]>>16),(i8)(qh_[0]>>24));
                u1_.u[2]=pack_f16_mul_i8_(dh_,(i8)qh_[1],(i8)(qh_[1]>>8));  u1_.u[3]=pack_f16_mul_i8_(dh_,(i8)(qh_[1]>>16),(i8)(qh_[1]>>24));
                u1_.u[4]=pack_f16_mul_i8_(dh_,(i8)qh_[2],(i8)(qh_[2]>>8));  u1_.u[5]=pack_f16_mul_i8_(dh_,(i8)(qh_[2]>>16),(i8)(qh_[2]>>24));
                u1_.u[6]=pack_f16_mul_i8_(dh_,(i8)qh_[3],(i8)(qh_[3]>>8));  u1_.u[7]=pack_f16_mul_i8_(dh_,(i8)(qh_[3]>>16),(i8)(qh_[3]>>24));
                fa0 = u0_.h; fa1 = u1_.h;
            } else { fa0 = (f16x16){0}; fa1 = (f16x16){0}; }"""
        elif tname in ("bf16", "f16"):
            load_a_dir = f"""
            {vt} fa0, fa1;
            if (m_full || row_a < n) {{
                const u8 * ap_ = a_b + (u64)row_a * a_nb1 + (u64)kb * 2u;
                u32x4 v0_ = *(const u32x4 *)(ap_ + 0u),  v1_ = *(const u32x4 *)(ap_ + 16u);
                u32x4 v2_ = *(const u32x4 *)(ap_ + 32u), v3_ = *(const u32x4 *)(ap_ + 48u);
                union {{ u32 u[8]; {vt} h; }} u0_, u1_;
                u0_.u[0]=v0_[0]; u0_.u[1]=v0_[1]; u0_.u[2]=v0_[2]; u0_.u[3]=v0_[3];
                u0_.u[4]=v1_[0]; u0_.u[5]=v1_[1]; u0_.u[6]=v1_[2]; u0_.u[7]=v1_[3];
                u1_.u[0]=v2_[0]; u1_.u[1]=v2_[1]; u1_.u[2]=v2_[2]; u1_.u[3]=v2_[3];
                u1_.u[4]=v3_[0]; u1_.u[5]=v3_[1]; u1_.u[6]=v3_[2]; u1_.u[7]=v3_[3];
                fa0 = u0_.h; fa1 = u1_.h;
            }} else {{ fa0 = ({vt}){{0}}; fa1 = ({vt}){{0}}; }}"""
        elif tname == "q4_0":
            load_a_dir = r"""
            f16x16 fa0, fa1;
            if (m_full || row_a < n) {
                const u8 * bp_ = a_b + (u64)row_a * a_nb1 + (u64)(kb >> 5) * 18u;
                f16 dh_ = *(const f16 *)bp_;
                u32x4 q_ = *(const u32x4_u *)(bp_ + 2u);
                union { u32 u[8]; f16x16 h; } u0_, u1_;
                u0_.u[0]=pack_f16_mul_i8_(dh_,(i8)((q_[0]&15u)-8u),(i8)(((q_[0]>>8)&15u)-8u));
                u0_.u[1]=pack_f16_mul_i8_(dh_,(i8)(((q_[0]>>16)&15u)-8u),(i8)(((q_[0]>>24)&15u)-8u));
                u0_.u[2]=pack_f16_mul_i8_(dh_,(i8)((q_[1]&15u)-8u),(i8)(((q_[1]>>8)&15u)-8u));
                u0_.u[3]=pack_f16_mul_i8_(dh_,(i8)(((q_[1]>>16)&15u)-8u),(i8)(((q_[1]>>24)&15u)-8u));
                u0_.u[4]=pack_f16_mul_i8_(dh_,(i8)((q_[2]&15u)-8u),(i8)(((q_[2]>>8)&15u)-8u));
                u0_.u[5]=pack_f16_mul_i8_(dh_,(i8)(((q_[2]>>16)&15u)-8u),(i8)(((q_[2]>>24)&15u)-8u));
                u0_.u[6]=pack_f16_mul_i8_(dh_,(i8)((q_[3]&15u)-8u),(i8)(((q_[3]>>8)&15u)-8u));
                u0_.u[7]=pack_f16_mul_i8_(dh_,(i8)(((q_[3]>>16)&15u)-8u),(i8)(((q_[3]>>24)&15u)-8u));
                u1_.u[0]=pack_f16_mul_i8_(dh_,(i8)(((q_[0]>>4)&15u)-8u),(i8)(((q_[0]>>12)&15u)-8u));
                u1_.u[1]=pack_f16_mul_i8_(dh_,(i8)(((q_[0]>>20)&15u)-8u),(i8)(((q_[0]>>28)&15u)-8u));
                u1_.u[2]=pack_f16_mul_i8_(dh_,(i8)(((q_[1]>>4)&15u)-8u),(i8)(((q_[1]>>12)&15u)-8u));
                u1_.u[3]=pack_f16_mul_i8_(dh_,(i8)(((q_[1]>>20)&15u)-8u),(i8)(((q_[1]>>28)&15u)-8u));
                u1_.u[4]=pack_f16_mul_i8_(dh_,(i8)(((q_[2]>>4)&15u)-8u),(i8)(((q_[2]>>12)&15u)-8u));
                u1_.u[5]=pack_f16_mul_i8_(dh_,(i8)(((q_[2]>>20)&15u)-8u),(i8)(((q_[2]>>28)&15u)-8u));
                u1_.u[6]=pack_f16_mul_i8_(dh_,(i8)(((q_[3]>>4)&15u)-8u),(i8)(((q_[3]>>12)&15u)-8u));
                u1_.u[7]=pack_f16_mul_i8_(dh_,(i8)(((q_[3]>>20)&15u)-8u),(i8)(((q_[3]>>28)&15u)-8u));
                fa0 = u0_.h; fa1 = u1_.h;
            } else { fa0 = (f16x16){0}; fa1 = (f16x16){0}; }"""
        elif tname == "q4_k":
            load_a_dir = r"""
            f16x16 fa0, fa1;
            if (m_full || row_a < n) {
                const u8 * bp_ = a_b + (u64)row_a * a_nb1 + (u64)(kb >> 8) * 144u;
                const u32 off_ = kb & 255u, j_ = off_ >> 5, grp_ = off_ >> 6;
                float d_ = fp16_to_f32(*(const u16_u *)bp_), dm_ = fp16_to_f32(*(const u16_u *)(bp_ + 2u));
                u32 sc_, mn_; get_scale_min_k4((i32)j_, bp_ + 4u, &sc_, &mn_);
                float dsc = d_ * (float)sc_, dmn = -dm_ * (float)mn_;
                const u8 * qp_ = bp_ + 16u + grp_ * 32u;
                u32x4 q0_ = *(const u32x4_u *)(qp_ + 0u), q1_ = *(const u32x4_u *)(qp_ + 16u);
                union { u32 u[8]; f16x16 h; } u0_, u1_;
                if ((j_ & 1u) == 0u) {
                    u0_.u[0]=pack_f16x2_(dsc*(float)(q0_[0]&15u)+dmn, dsc*(float)((q0_[0]>>8)&15u)+dmn);
                    u0_.u[1]=pack_f16x2_(dsc*(float)((q0_[0]>>16)&15u)+dmn, dsc*(float)((q0_[0]>>24)&15u)+dmn);
                    u0_.u[2]=pack_f16x2_(dsc*(float)(q0_[1]&15u)+dmn, dsc*(float)((q0_[1]>>8)&15u)+dmn);
                    u0_.u[3]=pack_f16x2_(dsc*(float)((q0_[1]>>16)&15u)+dmn, dsc*(float)((q0_[1]>>24)&15u)+dmn);
                    u0_.u[4]=pack_f16x2_(dsc*(float)(q0_[2]&15u)+dmn, dsc*(float)((q0_[2]>>8)&15u)+dmn);
                    u0_.u[5]=pack_f16x2_(dsc*(float)((q0_[2]>>16)&15u)+dmn, dsc*(float)((q0_[2]>>24)&15u)+dmn);
                    u0_.u[6]=pack_f16x2_(dsc*(float)(q0_[3]&15u)+dmn, dsc*(float)((q0_[3]>>8)&15u)+dmn);
                    u0_.u[7]=pack_f16x2_(dsc*(float)((q0_[3]>>16)&15u)+dmn, dsc*(float)((q0_[3]>>24)&15u)+dmn);
                    u1_.u[0]=pack_f16x2_(dsc*(float)(q1_[0]&15u)+dmn, dsc*(float)((q1_[0]>>8)&15u)+dmn);
                    u1_.u[1]=pack_f16x2_(dsc*(float)((q1_[0]>>16)&15u)+dmn, dsc*(float)((q1_[0]>>24)&15u)+dmn);
                    u1_.u[2]=pack_f16x2_(dsc*(float)(q1_[1]&15u)+dmn, dsc*(float)((q1_[1]>>8)&15u)+dmn);
                    u1_.u[3]=pack_f16x2_(dsc*(float)((q1_[1]>>16)&15u)+dmn, dsc*(float)((q1_[1]>>24)&15u)+dmn);
                    u1_.u[4]=pack_f16x2_(dsc*(float)(q1_[2]&15u)+dmn, dsc*(float)((q1_[2]>>8)&15u)+dmn);
                    u1_.u[5]=pack_f16x2_(dsc*(float)((q1_[2]>>16)&15u)+dmn, dsc*(float)((q1_[2]>>24)&15u)+dmn);
                    u1_.u[6]=pack_f16x2_(dsc*(float)(q1_[3]&15u)+dmn, dsc*(float)((q1_[3]>>8)&15u)+dmn);
                    u1_.u[7]=pack_f16x2_(dsc*(float)((q1_[3]>>16)&15u)+dmn, dsc*(float)((q1_[3]>>24)&15u)+dmn);
                } else {
                    u0_.u[0]=pack_f16x2_(dsc*(float)((q0_[0]>>4)&15u)+dmn, dsc*(float)((q0_[0]>>12)&15u)+dmn);
                    u0_.u[1]=pack_f16x2_(dsc*(float)((q0_[0]>>20)&15u)+dmn, dsc*(float)((q0_[0]>>28)&15u)+dmn);
                    u0_.u[2]=pack_f16x2_(dsc*(float)((q0_[1]>>4)&15u)+dmn, dsc*(float)((q0_[1]>>12)&15u)+dmn);
                    u0_.u[3]=pack_f16x2_(dsc*(float)((q0_[1]>>20)&15u)+dmn, dsc*(float)((q0_[1]>>28)&15u)+dmn);
                    u0_.u[4]=pack_f16x2_(dsc*(float)((q0_[2]>>4)&15u)+dmn, dsc*(float)((q0_[2]>>12)&15u)+dmn);
                    u0_.u[5]=pack_f16x2_(dsc*(float)((q0_[2]>>20)&15u)+dmn, dsc*(float)((q0_[2]>>28)&15u)+dmn);
                    u0_.u[6]=pack_f16x2_(dsc*(float)((q0_[3]>>4)&15u)+dmn, dsc*(float)((q0_[3]>>12)&15u)+dmn);
                    u0_.u[7]=pack_f16x2_(dsc*(float)((q0_[3]>>20)&15u)+dmn, dsc*(float)((q0_[3]>>28)&15u)+dmn);
                    u1_.u[0]=pack_f16x2_(dsc*(float)((q1_[0]>>4)&15u)+dmn, dsc*(float)((q1_[0]>>12)&15u)+dmn);
                    u1_.u[1]=pack_f16x2_(dsc*(float)((q1_[0]>>20)&15u)+dmn, dsc*(float)((q1_[0]>>28)&15u)+dmn);
                    u1_.u[2]=pack_f16x2_(dsc*(float)((q1_[1]>>4)&15u)+dmn, dsc*(float)((q1_[1]>>12)&15u)+dmn);
                    u1_.u[3]=pack_f16x2_(dsc*(float)((q1_[1]>>20)&15u)+dmn, dsc*(float)((q1_[1]>>28)&15u)+dmn);
                    u1_.u[4]=pack_f16x2_(dsc*(float)((q1_[2]>>4)&15u)+dmn, dsc*(float)((q1_[2]>>12)&15u)+dmn);
                    u1_.u[5]=pack_f16x2_(dsc*(float)((q1_[2]>>20)&15u)+dmn, dsc*(float)((q1_[2]>>28)&15u)+dmn);
                    u1_.u[6]=pack_f16x2_(dsc*(float)((q1_[3]>>4)&15u)+dmn, dsc*(float)((q1_[3]>>12)&15u)+dmn);
                    u1_.u[7]=pack_f16x2_(dsc*(float)((q1_[3]>>20)&15u)+dmn, dsc*(float)((q1_[3]>>28)&15u)+dmn);
                }
                fa0 = u0_.h; fa1 = u1_.h;
            } else { fa0 = (f16x16){0}; fa1 = (f16x16){0}; }"""
        body_d = f"""
    __attribute__((address_space(3), aligned(16))) static f16 lb0[32 * 40];
    __attribute__((address_space(3), aligned(16))) static f16 lb1[32 * 40];
    const u32 wg = WG_X();
    const u32 m_tile = wg % m_tiles;
    const u32 t_idx  = wg / m_tiles;
    if (t_idx >= meta[0]) return;
    const u32 exp_id  = tile_desc[t_idx * 3u + 0u];
    const u32 t_start = tile_desc[t_idx * 3u + 1u];
    const u32 m       = tile_desc[t_idx * 3u + 2u];
    const u32 tid = LID_X();
    const u32 wid = tid >> 5;
    const u32 lane = tid & 31u;
    const u32 lane_rc = lane & 15u;
    const u32 lane_half = lane >> 4;
    const u32 sr_b = tid >> 2;
    const u32 g4_b = tid & 3u;
    const u8 * a_b = as + (u64)exp_id * a_nb2;
    const u8 * b_b = b_pad + (u64)t_start * b_nb1;
    const u32 row_a = m_tile * 64u + wid * 16u + lane_rc;
    const bool m_full = (m_tile * 64u + 64u <= n);
    f32x8 acc0 = {{0,0,0,0,0,0,0,0}}, acc1 = {{0,0,0,0,0,0,0,0}};
    const u32 nk = k >> 5;
    const u32 k_off = (nk >= 32u) ? ((m_tile * 7u + exp_id * 11u) & 31u)
                    : ((nk >= 8u) ? ((m_tile * 3u + exp_id * 5u) & 7u) : 0u);
    if (nk > 0u) {{
        {{
            const u32 kb0 = k_off << 5;
            u32x4 tb = (sr_b < m) ? *(const u32x4 *)(b_b + (u64)sr_b * b_nb1 + (u64)(kb0 + g4_b * 8u) * 2u) : (u32x4){{0,0,0,0}};
            *(__attribute__((address_space(3))) u32x4 *)(lb0 + sr_b * 40u + g4_b * 8u) = tb;
        }}
        BARRIER();
        for (u32 ki = 0u; ki < nk; ++ki) {{
            u32 kc = ki + k_off; if (kc >= nk) kc -= nk;
            const u32 kb = kc << 5;
            __attribute__((address_space(3))) f16 * lb_cur = (ki & 1u) ? lb1 : lb0;
            __attribute__((address_space(3))) f16 * lb_nxt = (ki & 1u) ? lb0 : lb1;
            u32x4 tb_n = {{0,0,0,0}};
            if (ki + 1u < nk) {{
                u32 kn = ki + 1u + k_off; if (kn >= nk) kn -= nk;
                const u32 kbn = kn << 5;
                if (sr_b < m) tb_n = *(const u32x4 *)(b_b + (u64)sr_b * b_nb1 + (u64)(kbn + g4_b * 8u) * 2u);
            }}
{load_a_dir}
            {vt} fb0_0 = {lf_b}(lb_cur + lane_rc * 40u);
            {vt} fb1_0 = {lf_b}(lb_cur + (16u + lane_rc) * 40u);
            {vt} fb0_1 = {lf_b}(lb_cur + lane_rc * 40u + 16u);
            {vt} fb1_1 = {lf_b}(lb_cur + (16u + lane_rc) * 40u + 16u);
            __builtin_amdgcn_s_setprio(1);
            acc0 = {wi}(fb0_0, fa0, acc0);
            acc1 = {wi}(fb1_0, fa0, acc1);
            acc0 = {wi}(fb0_1, fa1, acc0);
            acc1 = {wi}(fb1_1, fa1, acc1);
            __builtin_amdgcn_s_setprio(0);
            if (ki + 1u < nk) {{
                *(__attribute__((address_space(3))) u32x4 *)(lb_nxt + sr_b * 40u + g4_b * 8u) = tb_n;
                BARRIER();
            }}
        }}
    }}
    if (row_a < n) {{
        float sa_r = (sa_mode == 1u) ? *(const float *)scale_as
                   : ((sa_mode == 2u) ? *(const float *)(scale_as + (u64)exp_id * sa_nb0)
                   : ((sa_mode == 3u) ? *(const float *)(scale_as + (u64)row_a * sa_nb0 + (u64)exp_id * sa_nb1) : 1.0f));
        #pragma unroll
        for (u32 ii = 0u; ii < 8u; ++ii) {{
            u32 tok0 = lane_half + ii * 2u;
            if (tok0 < m) {{
                u32 pair = sorted_pairs[t_start + tok0];
                *(float *)(c + (u64)row_a * c_nb0 + (u64)(pair & 0xffffu) * c_nb1 + (u64)(pair >> 16) * c_nb2) = acc0[ii] * sa_r;
            }}
            u32 tok1 = 16u + lane_half + ii * 2u;
            if (tok1 < m) {{
                u32 pair = sorted_pairs[t_start + tok1];
                *(float *)(c + (u64)row_a * c_nb0 + (u64)(pair & 0xffffu) * c_nb1 + (u64)(pair >> 16) * c_nb2) = acc1[ii] * sa_r;
            }}
        }}
    }}
"""
        return emit_kernel(f"k_wmma_moe_dir32_{tname}", moe_params, body_d)
    for tnd in ("q8_0", "bf16", "f16", "q4_k", "q4_0"):
        out.append(_emit_moe_dir32(tnd))

    for tn128 in ("q8_0", "bf16", "f16", "q4_k", "q4_0"):
        out.append(_emit_moe_128(tn128))

    return out

def emit_mul_mat_kernels():
    out = []
    for tname, _, blk, nbytes in QTYPE_META:
        if tname == "q4_k":
            inner = mm_q4_k_inner()
        elif tname == "q6_k":
            inner = mm_q6_k_inner()
        else:
            inner = mm_generic_inner(tname, blk, nbytes)
        body = MM_BODY_TEMPLATE.substitute(blk=f"{blk}u", nbytes=f"{nbytes}u", inner=inner)
        out.append(emit_kernel(f"k_mm_{tname}",
                               ["const u8 * a", "const u8 * b", "u8 * c",
                                "const float * scale_a",
                                "u32 n", "u32 m", "u32 k",
                                "u32 btype", "u32 dtype",
                                "u32 batch2", "u32 batch3", "u32 a_ne2", "u32 a_ne3",
                                "u32 be",
                                "u32 sa_ne0", "u32 sa_ne1", "u32 sa_ne2", "u32 sa_ne3",
                                "u64 a_nb1", "u64 a_nb2", "u64 a_nb3",
                                "u64 b_nb1", "u64 b_nb2", "u64 b_nb3",
                                "u64 c_nb0", "u64 c_nb1", "u64 c_nb2", "u64 c_nb3",
                                "u64 sa_nb0", "u64 sa_nb1", "u64 sa_nb2", "u64 sa_nb3"], body))
    return out

def emit_mul_mat_id_kernels():
    out = []
    for tname, _, blk, nbytes in QTYPE_META:
        body = f"""
    u32 lane = LID_X() & 31u;
    u32 wid = LID_X() >> 5;
    u64 total = (u64) n * n_slots * n_tokens;
    u64 wave = (u64) WG_X() * 4u + wid;
    bool active = wave < total;
    u64 ni = 0;
    u32 slot = 0, token = 0;
    i32 expert = -1;
    float acc = 0.0f;
    if (active) {{
        u64 t = wave;
        ni = t % n; t /= n;
        slot = (u32) (t % n_slots);
        token = (u32) (t / n_slots);
        expert = *(const i32 *) ((const u8 *) ids + (u64) slot * ids_nb0 + (u64) token * ids_nb1);
        if (expert >= 0) {{
            const u8 * arow = as + (u64) ni * a_nb1 + (u64) (u32) expert * a_nb2;
            u32 bslot = slot % b_ne1;
            const u8 * bcol = b + (u64) bslot * b_nb1 + (u64) token * b_nb2;
            const u32 BLK = {blk}u;
            const u32 BLKB = {nbytes}u;
            u32 nblocks = (k + BLK - 1u) / BLK;
            for (u32 bi = 0; bi < nblocks; ++bi) {{
                const u8 * blkptr = arow + (u64) bi * BLKB;
                u32 kbase = bi * BLK;
                for (u32 e = 0; e < BLK; e += 32u) {{
                    u32 j = e + lane;
                    u32 kk = kbase + j;
                    if (kk < k) {{
                        float w = dq_{tname}(blkptr, (i32) j);
                        float bv = load_float_type(bcol, (u64) kk * be, btype);
                        acc += w * bv;
                    }}
                }}
            }}
        }}
    }}
    float tot = warp_sum_(acc, lane);
    if (active && lane == 0u) {{
        if (expert >= 0) {{
            float sa = 1.0f;
            if (scale_as) {{
                const u8 * sap = (const u8 *) scale_as;
                if (sa_mode == 1u) sa = *(const float *) sap;
                else if (sa_mode == 2u) sa = *(const float *) (sap + (u64) (u32) expert * sa_nb0);
                else sa = *(const float *) (sap + (u64) (u32) expert * sa_nb1 + (u64) ni * sa_nb0);
            }}
            tot *= sa;
            u64 coff = ni * c_nb0 + (u64) slot * c_nb1 + (u64) token * c_nb2;
            store_float_type(c, coff, dtype, tot);
        }} else {{
            u64 coff = ni * c_nb0 + (u64) slot * c_nb1 + (u64) token * c_nb2;
            store_float_type(c, coff, dtype, 0.0f);
        }}
    }}
"""
        out.append(emit_kernel(f"k_mm_id_{tname}",
                               ["const u8 * as", "const u8 * b", "u8 * c",
                                "const i32 * ids", "const float * scale_as", "const float * scale_b",
                                "u32 n", "u32 k", "u32 n_slots", "u32 n_tokens", "u32 b_ne1",
                                "u32 btype", "u32 dtype", "u32 sa_mode", "u32 sb_mode", "u32 be",
                                "u64 ids_nb0", "u64 ids_nb1",
                                "u64 a_nb1", "u64 a_nb2",
                                "u64 b_nb1", "u64 b_nb2",
                                "u64 c_nb0", "u64 c_nb1", "u64 c_nb2",
                                "u64 sa_nb0", "u64 sa_nb1"], body))
    # Fast vectorized MoE MUL_MAT_ID for common quant/float formats (F32 B, F32 C, no scale_as)
    moe_specs = {
        "q4_k": (256, 144, r"""
        const u32 chunk = lane >> 3;
        const u32 pos = (lane & 7u) * 4u;
        const u32 sc_sh = (chunk & 1u) * 16u;
        const u32 q_off = 16u + chunk * 32u + pos;
        const u32 b_off = chunk * 64u + pos;
        const u32 nblocks = k >> 8;
        #define MQ4K(BI) do {             const u8 * bp_ = arow + (u64)(BI) * 144u;             u32 dd_ = *(const u32_u *) bp_;             u32 sw0_ = *(const u32_u *)(bp_ + 4u);             u32 sw1_ = *(const u32_u *)(bp_ + 8u);             u32 sw2_ = *(const u32_u *)(bp_ + 12u);             u32 q_ = *(const u32_u *)(bp_ + q_off);             const float * bf_ = bf + (BI) * 256u + b_off;             f32x4 blo_ = *(const f32x4 *) bf_;             f32x4 bhi_ = *(const f32x4 *)(bf_ + 32u);             u32 sc0_, m0_, sc1_, m1_;             if (chunk < 2u) {                 sc0_ = (sw0_ >> sc_sh) & 63u; sc1_ = (sw0_ >> (sc_sh + 8u)) & 63u;                 m0_  = (sw1_ >> sc_sh) & 63u; m1_  = (sw1_ >> (sc_sh + 8u)) & 63u;             } else {                 u32 bh_ = sw2_ >> sc_sh, bs_ = sw0_ >> sc_sh, bm_ = sw1_ >> sc_sh;                 sc0_ = (bh_ & 15u) | ((bs_ >> 2) & 48u);                 m0_  = ((bh_ >> 4) & 15u) | ((bm_ >> 2) & 48u);                 sc1_ = ((bh_ >> 8) & 15u) | ((bs_ >> 10) & 48u);                 m1_  = ((bh_ >> 12) & 15u) | ((bm_ >> 10) & 48u);             }             float d_ = fp16_to_f32((u16) dd_);             float dmin_ = fp16_to_f32((u16)(dd_ >> 16));             float slo_ = (float)(q_ & 15u)*blo_[0] + (float)((q_>>8)&15u)*blo_[1] + (float)((q_>>16)&15u)*blo_[2] + (float)((q_>>24)&15u)*blo_[3];             float shi_ = (float)((q_>>4)&15u)*bhi_[0] + (float)((q_>>12)&15u)*bhi_[1] + (float)((q_>>20)&15u)*bhi_[2] + (float)((q_>>28)&15u)*bhi_[3];             acc += d_ * ((float)sc0_*slo_ + (float)sc1_*shi_) - dmin_ * ((float)m0_*(blo_[0]+blo_[1]+blo_[2]+blo_[3]) + (float)m1_*(bhi_[0]+bhi_[1]+bhi_[2]+bhi_[3]));         } while (0)
        u32 bi = 0u;
        for (; bi + 3u < nblocks; bi += 4u) { MQ4K(bi); MQ4K(bi+1u); MQ4K(bi+2u); MQ4K(bi+3u); }
        for (; bi < nblocks; ++bi) { MQ4K(bi); }
        #undef MQ4K"""),
        "q5_k": (256, 176, r"""
        const u32 chunk = lane >> 3;
        const u32 pos = (lane & 7u) * 4u;
        const u32 u1 = 1u << (2u * chunk);
        const u32 u2 = 2u << (2u * chunk);
        const u32 nblocks = k >> 8;
        for (u32 bi = 0u; bi < nblocks; ++bi) {
            const u8 * bp = arow + (u64) bi * 176u;
            float d = fp16_to_f32(*(const u16 *) bp);
            float dmin = fp16_to_f32(*(const u16 *)(bp + 2u));
            u32 sc0, m0, sc1, m1;
            get_scale_min_k4((i32)(chunk * 2u), bp + 4u, &sc0, &m0);
            get_scale_min_k4((i32)(chunk * 2u + 1u), bp + 4u, &sc1, &m1);
            u32 q = load_u32(bp + 48u + chunk * 32u + pos);
            u32 qh = load_u32(bp + 16u + pos);
            u32 kb = bi * 256u + chunk * 64u + pos;
            f32x4 blo = *(const f32x4 *)(bf + kb);
            f32x4 bhi = *(const f32x4 *)(bf + kb + 32u);
            float slo = (float)((q&15u)+(((qh>>0)&u1)?16u:0u))*blo[0] + (float)(((q>>8)&15u)+(((qh>>8)&u1)?16u:0u))*blo[1]
                      + (float)(((q>>16)&15u)+(((qh>>16)&u1)?16u:0u))*blo[2] + (float)(((q>>24)&15u)+(((qh>>24)&u1)?16u:0u))*blo[3];
            float shi = (float)(((q>>4)&15u)+(((qh>>0)&u2)?16u:0u))*bhi[0] + (float)(((q>>12)&15u)+(((qh>>8)&u2)?16u:0u))*bhi[1]
                      + (float)(((q>>20)&15u)+(((qh>>16)&u2)?16u:0u))*bhi[2] + (float)(((q>>28)&15u)+(((qh>>24)&u2)?16u:0u))*bhi[3];
            acc += d * ((float)sc0*slo + (float)sc1*shi) - dmin * ((float)m0*(blo[0]+blo[1]+blo[2]+blo[3]) + (float)m1*(bhi[0]+bhi[1]+bhi[2]+bhi[3]));
        }"""),
        "q6_k": (256, 210, r"""
        const u32 l = lane;
        const u32 is = (l >= 16u) ? 1u : 0u;
        const u32 nblocks = k >> 8;
        for (u32 bi = 0u; bi < nblocks; ++bi) {
            const u8 * bp = arow + (u64) bi * 210u;
            float d = fp16_to_f32(*(const u16 *)(bp + 208u));
            float bsum = 0.0f;
            #pragma unroll
            for (u32 h = 0u; h < 2u; ++h) {
                u32 ql0 = bp[h*64u + l], ql1 = bp[h*64u + 32u + l], qh = bp[128u + h*32u + l];
                const i8 * sc = (const i8 *)(bp + 192u + h*8u + is);
                u32 kb = bi*256u + h*128u + l;
                bsum += (float)sc[0]*(float)((i32)((ql0&15u)|(((qh>>0)&3u)<<4))-32)*bf[kb]
                      + (float)sc[2]*(float)((i32)((ql1&15u)|(((qh>>2)&3u)<<4))-32)*bf[kb+32u]
                      + (float)sc[4]*(float)((i32)((ql0>>4)|(((qh>>4)&3u)<<4))-32)*bf[kb+64u]
                      + (float)sc[6]*(float)((i32)((ql1>>4)|(((qh>>6)&3u)<<4))-32)*bf[kb+96u];
            }
            acc += d * bsum;
        }"""),
        "iq4_xs": (256, 136, r"""
        const u32 ib = lane >> 2;
        const u32 g = lane & 3u;
        const u32 nblocks = k >> 8;
        for (u32 bi = 0u; bi < nblocks; ++bi) {
            const u8 * bp = arow + (u64) bi * 136u;
            float d = fp16_to_f32(*(const u16 *) bp);
            u32 sh = *(const u16 *)(bp + 2u);
            u32 ls = (((u32) bp[4u + (ib >> 1)] >> (4u * (ib & 1u))) & 15u) | (((sh >> (2u * ib)) & 3u) << 4);
            float dl = d * (float)((i32) ls - 32);
            u32 q = load_u32(bp + 8u + ib * 16u + g * 4u);
            u32 kb = bi * 256u + ib * 32u + g * 4u;
            f32x4 blo = *(const f32x4 *)(bf + kb);
            f32x4 bhi = *(const f32x4 *)(bf + kb + 16u);
            acc += dl * ((float)iq4nl_val(q&15u)*blo[0] + (float)iq4nl_val((q>>8)&15u)*blo[1]
                       + (float)iq4nl_val((q>>16)&15u)*blo[2] + (float)iq4nl_val((q>>24)&15u)*blo[3]
                       + (float)iq4nl_val((q>>4)&15u)*bhi[0] + (float)iq4nl_val((q>>12)&15u)*bhi[1]
                       + (float)iq4nl_val((q>>20)&15u)*bhi[2] + (float)iq4nl_val((q>>28)&15u)*bhi[3]);
        }"""),
        "q8_0": (32, 34, r"""
        const u32 bi_l = lane >> 2;
        const u32 g = lane & 3u;
        const u32 nblocks = k >> 5;
        u32 b0 = bi_l;
        for (; b0 + 8u < nblocks; b0 += 16u) {
            const u8 * p0 = arow + (u64) b0 * 34u;
            const u8 * p1 = arow + (u64)(b0 + 8u) * 34u;
            u16 d0 = *(const u16_u *)p0, d1 = *(const u16_u *)p1;
            u32 q0a = *(const u32_u *)(p0 + 2u + g*8u), q0b = *(const u32_u *)(p0 + 6u + g*8u);
            u32 q1a = *(const u32_u *)(p1 + 2u + g*8u), q1b = *(const u32_u *)(p1 + 6u + g*8u);
            f32x4 v0a = *(const f32x4 *)(bf + b0 * 32u + g*8u), v0b = *(const f32x4 *)(bf + b0 * 32u + g*8u + 4u);
            f32x4 v1a = *(const f32x4 *)(bf + (b0+8u)*32u + g*8u), v1b = *(const f32x4 *)(bf + (b0+8u)*32u + g*8u + 4u);
            acc += fp16_to_f32(d0) * (
                (float)(i8)(q0a&0xffu)*v0a[0] + (float)(i8)((q0a>>8)&0xffu)*v0a[1]
              + (float)(i8)((q0a>>16)&0xffu)*v0a[2] + (float)(i8)(q0a>>24)*v0a[3]
              + (float)(i8)(q0b&0xffu)*v0b[0] + (float)(i8)((q0b>>8)&0xffu)*v0b[1]
              + (float)(i8)((q0b>>16)&0xffu)*v0b[2] + (float)(i8)(q0b>>24)*v0b[3]);
            acc += fp16_to_f32(d1) * (
                (float)(i8)(q1a&0xffu)*v1a[0] + (float)(i8)((q1a>>8)&0xffu)*v1a[1]
              + (float)(i8)((q1a>>16)&0xffu)*v1a[2] + (float)(i8)(q1a>>24)*v1a[3]
              + (float)(i8)(q1b&0xffu)*v1b[0] + (float)(i8)((q1b>>8)&0xffu)*v1b[1]
              + (float)(i8)((q1b>>16)&0xffu)*v1b[2] + (float)(i8)(q1b>>24)*v1b[3]);
        }
        for (; b0 < nblocks; b0 += 8u) {
            const u8 * p0 = arow + (u64) b0 * 34u;
            u16 d0 = *(const u16_u *)p0;
            u32 q0a = *(const u32_u *)(p0 + 2u + g*8u), q0b = *(const u32_u *)(p0 + 6u + g*8u);
            f32x4 v0a = *(const f32x4 *)(bf + b0 * 32u + g*8u), v0b = *(const f32x4 *)(bf + b0 * 32u + g*8u + 4u);
            acc += fp16_to_f32(d0) * (
                (float)(i8)(q0a&0xffu)*v0a[0] + (float)(i8)((q0a>>8)&0xffu)*v0a[1]
              + (float)(i8)((q0a>>16)&0xffu)*v0a[2] + (float)(i8)(q0a>>24)*v0a[3]
              + (float)(i8)(q0b&0xffu)*v0b[0] + (float)(i8)((q0b>>8)&0xffu)*v0b[1]
              + (float)(i8)((q0b>>16)&0xffu)*v0b[2] + (float)(i8)(q0b>>24)*v0b[3]);
        }"""),
        "bf16": (32, 64, r"""
        const u32x4 * av = (const u32x4 *) arow;
        const f32x4 * bv = (const f32x4 *) bf;
        const u32 nsteps = k >> 8;
        u32 s = 0u;
        for (; s + 1u < nsteps; s += 2u) {
            u32 i0 = s * 32u + lane, i1 = (s + 1u) * 32u + lane;
            u32x4 w0 = av[i0], w1 = av[i1];
            f32x4 b0a = bv[i0*2u], b0b = bv[i0*2u + 1u];
            f32x4 b1a = bv[i1*2u], b1b = bv[i1*2u + 1u];
            acc += bf16_to_f32((u16)w0[0])*b0a[0] + bf16_to_f32((u16)(w0[0]>>16))*b0a[1]
                 + bf16_to_f32((u16)w0[1])*b0a[2] + bf16_to_f32((u16)(w0[1]>>16))*b0a[3]
                 + bf16_to_f32((u16)w0[2])*b0b[0] + bf16_to_f32((u16)(w0[2]>>16))*b0b[1]
                 + bf16_to_f32((u16)w0[3])*b0b[2] + bf16_to_f32((u16)(w0[3]>>16))*b0b[3];
            acc += bf16_to_f32((u16)w1[0])*b1a[0] + bf16_to_f32((u16)(w1[0]>>16))*b1a[1]
                 + bf16_to_f32((u16)w1[1])*b1a[2] + bf16_to_f32((u16)(w1[1]>>16))*b1a[3]
                 + bf16_to_f32((u16)w1[2])*b1b[0] + bf16_to_f32((u16)(w1[2]>>16))*b1b[1]
                 + bf16_to_f32((u16)w1[3])*b1b[2] + bf16_to_f32((u16)(w1[3]>>16))*b1b[3];
        }
        for (; s < nsteps; ++s) {
            u32 i0 = s * 32u + lane;
            u32x4 w0 = av[i0];
            f32x4 ba = bv[i0*2u], bb = bv[i0*2u + 1u];
            acc += bf16_to_f32((u16)w0[0])*ba[0] + bf16_to_f32((u16)(w0[0]>>16))*ba[1]
                 + bf16_to_f32((u16)w0[1])*ba[2] + bf16_to_f32((u16)(w0[1]>>16))*ba[3]
                 + bf16_to_f32((u16)w0[2])*bb[0] + bf16_to_f32((u16)(w0[2]>>16))*bb[1]
                 + bf16_to_f32((u16)w0[3])*bb[2] + bf16_to_f32((u16)(w0[3]>>16))*bb[3];
        }"""),
        "q4_0": (32, 18, r"""
        const u32 bi_l = lane >> 2;
        const u32 g = lane & 3u;
        const u32 nblocks = k >> 5;
        for (u32 b0 = bi_l; b0 < nblocks; b0 += 8u) {
            const u8 * bp = arow + (u64) b0 * 18u;
            float d = fp16_to_f32(*(const u16 *) bp);
            u16 q0 = *(const u16 *)(bp + 2u + g*4u), q1 = *(const u16 *)(bp + 4u + g*4u);
            f32x4 blo = *(const f32x4 *)(bf + b0*32u + g*4u);
            f32x4 bhi = *(const f32x4 *)(bf + b0*32u + 16u + g*4u);
            acc += d * ((float)((i32)(q0&15u)-8)*blo[0] + (float)((i32)((q0>>8)&15u)-8)*blo[1]
                      + (float)((i32)(q1&15u)-8)*blo[2] + (float)((i32)((q1>>8)&15u)-8)*blo[3]
                      + (float)((i32)((q0>>4)&15u)-8)*bhi[0] + (float)((i32)((q0>>12)&15u)-8)*bhi[1]
                      + (float)((i32)((q1>>4)&15u)-8)*bhi[2] + (float)((i32)((q1>>12)&15u)-8)*bhi[3]);
        }"""),
        "mxfp4": (32, 17, r"""
        const u32 bi_l = lane >> 2;
        const u32 g = lane & 3u;
        const u32 nblocks = k >> 5;
        for (u32 b0 = bi_l; b0 < nblocks; b0 += 8u) {
            const u8 * bp = arow + (u64) b0 * 17u;
            float d = e8m0_half(bp[0]);
            u32 q = load_u32(bp + 1u + g*4u);
            f32x4 blo = *(const f32x4 *)(bf + b0*32u + g*4u);
            f32x4 bhi = *(const f32x4 *)(bf + b0*32u + 16u + g*4u);
            acc += d * ((float)fp4_val(q&15u)*blo[0] + (float)fp4_val((q>>8)&15u)*blo[1]
                      + (float)fp4_val((q>>16)&15u)*blo[2] + (float)fp4_val((q>>24)&15u)*blo[3]
                      + (float)fp4_val((q>>4)&15u)*bhi[0] + (float)fp4_val((q>>12)&15u)*bhi[1]
                      + (float)fp4_val((q>>20)&15u)*bhi[2] + (float)fp4_val((q>>28)&15u)*bhi[3]);
        }"""),
        "f16": (32, 64, r"""
        const u32x4 * av = (const u32x4 *) arow;
        const f32x4 * bv = (const f32x4 *) bf;
        const u32 nsteps = k >> 8;
        for (u32 s = 0u; s < nsteps; ++s) {
            u32 i0 = s * 32u + lane;
            u32x4 w0 = av[i0];
            f32x4 ba = bv[i0*2u], bb = bv[i0*2u + 1u];
            acc += fp16_to_f32((u16)w0[0])*ba[0] + fp16_to_f32((u16)(w0[0]>>16))*ba[1]
                 + fp16_to_f32((u16)w0[1])*ba[2] + fp16_to_f32((u16)(w0[1]>>16))*ba[3]
                 + fp16_to_f32((u16)w0[2])*bb[0] + fp16_to_f32((u16)(w0[2]>>16))*bb[1]
                 + fp16_to_f32((u16)w0[3])*bb[2] + fp16_to_f32((u16)(w0[3]>>16))*bb[3];
        }"""),
    }
    for tname, (blk, nbytes, loop_inner) in moe_specs.items():
        body = f"""
    const u32 lane = LID_X() & 31u;
    const u32 wid = LID_X() >> 5;
    const u64 total = (u64) n * n_slots * n_tokens;
    const u64 wave = (u64) WG_X() * 4u + wid;
    if (wave >= total) return;
    u32 ni, slot, token;
    if (total <= 0xffffffffull) {{
        u32 t = (u32) wave;
        ni = t % n; t /= n;
        slot = t % n_slots;
        token = t / n_slots;
    }} else {{
        u64 t = wave;
        ni = (u32)(t % n); t /= n;
        slot = (u32)(t % n_slots);
        token = (u32)(t / n_slots);
    }}
    i32 expert = *(const i32 *) ((const u8 *) ids + (u64) slot * ids_nb0 + (u64) token * ids_nb1);
    float acc = 0.0f;
    if (expert >= 0) {{
        const u8 * arow = as + (u64) ni * a_nb1 + (u64) (u32) expert * a_nb2;
        u32 bslot = slot % b_ne1;
        const float * bf = (const float *) (b + (u64) bslot * b_nb1 + (u64) token * b_nb2);
{loop_inner}
    }}
    float tot = warp_sum_(acc, lane);
    if (lane == 0u) {{
        u64 coff = (u64) ni * c_nb0 + (u64) slot * c_nb1 + (u64) token * c_nb2;
        *(float *) (c + coff) = (expert >= 0) ? tot : 0.0f;
    }}
"""
        out.append(emit_kernel(f"k_mm_id_fast_{tname}",
                               ["const u8 * as", "const u8 * b", "u8 * c", "const i32 * ids",
                                "u32 n", "u32 k", "u32 n_slots", "u32 n_tokens", "u32 b_ne1",
                                "u64 ids_nb0", "u64 ids_nb1",
                                "u64 a_nb1", "u64 a_nb2",
                                "u64 b_nb1", "u64 b_nb2",
                                "u64 c_nb0", "u64 c_nb1", "u64 c_nb2"], body))
    mmid2_params = ["const u8 * as", "const u8 * b", "u8 * c", "const i32 * ids",
                    "u32 n", "u32 k", "u32 n_slots", "u32 n_tokens", "u32 b_ne1",
                    "u64 ids_nb0", "u64 ids_nb1", "u64 a_nb1", "u64 a_nb2",
                    "u64 b_nb1", "u64 b_nb2", "u64 c_nb0", "u64 c_nb1", "u64 c_nb2"]
    out.append(emit_kernel("k_mm_id_fast2_q4_k", mmid2_params, r"""
    const u32 lane = LID_X() & 31u;
    const u32 wid = LID_X() >> 5;
    const u32 n2 = (n + 1u) >> 1;
    const u64 total = (u64) n2 * n_slots * n_tokens;
    const u64 wave = (u64) WG_X() * 4u + wid;
    if (wave >= total) return;
    u32 t = (u32) wave;
    const u32 ni0 = (t % n2) * 2u; t /= n2;
    const u32 slot = t % n_slots;
    const u32 token = t / n_slots;
    const u32 ni1 = ni0 + 1u;
    const bool has1 = (ni1 < n);
    i32 expert = *(const i32 *)((const u8 *)ids + (u64)slot * ids_nb0 + (u64)token * ids_nb1);
    float acc0 = 0.0f, acc1 = 0.0f;
    if (expert >= 0) {
        const u8 * a0 = as + (u64)ni0 * a_nb1 + (u64)(u32)expert * a_nb2;
        const u8 * a1 = has1 ? (a0 + a_nb1) : a0;
        const float * bf = (const float *)(b + (u64)(slot % b_ne1) * b_nb1 + (u64)token * b_nb2);
        const u32 chunk = lane >> 3;
        const u32 pos = (lane & 7u) * 4u;
        const u32 sc_sh = (chunk & 1u) * 16u;
        const u32 q_off = 16u + chunk * 32u + pos;
        const u32 b_off = chunk * 64u + pos;
        const u32 nblocks = k >> 8;
        #define Q4K_R2_ACC_(ACC_, HDR_, Q_, BLO_, BHI_, SLO_, SHI_) do { \
            u32 sw0_ = (HDR_)[1], sw1_ = (HDR_)[2], sw2_ = (HDR_)[3]; \
            u32 sc0_, m0_, sc1_, m1_; \
            if (chunk < 2u) { \
                sc0_ = (sw0_ >> sc_sh) & 63u; sc1_ = (sw0_ >> (sc_sh + 8u)) & 63u; \
                m0_  = (sw1_ >> sc_sh) & 63u; m1_  = (sw1_ >> (sc_sh + 8u)) & 63u; \
            } else { \
                u32 bh_ = sw2_ >> sc_sh, bs_ = sw0_ >> sc_sh, bm_ = sw1_ >> sc_sh; \
                sc0_ = (bh_ & 15u) | ((bs_ >> 2) & 48u); \
                m0_  = ((bh_ >> 4) & 15u) | ((bm_ >> 2) & 48u); \
                sc1_ = ((bh_ >> 8) & 15u) | ((bs_ >> 10) & 48u); \
                m1_  = ((bh_ >> 12) & 15u) | ((bm_ >> 10) & 48u); \
            } \
            float d_ = fp16_to_f32((u16)(HDR_)[0]); \
            float dm_ = fp16_to_f32((u16)((HDR_)[0] >> 16)); \
            float dlo_ = (float)((Q_)&15u)*(BLO_)[0] + (float)(((Q_)>>8)&15u)*(BLO_)[1] \
                       + (float)(((Q_)>>16)&15u)*(BLO_)[2] + (float)(((Q_)>>24)&15u)*(BLO_)[3]; \
            float dhi_ = (float)(((Q_)>>4)&15u)*(BHI_)[0] + (float)(((Q_)>>12)&15u)*(BHI_)[1] \
                       + (float)(((Q_)>>20)&15u)*(BHI_)[2] + (float)(((Q_)>>28)&15u)*(BHI_)[3]; \
            (ACC_) += d_ * ((float)sc0_ * dlo_ + (float)sc1_ * dhi_) - dm_ * ((float)m0_ * (SLO_) + (float)m1_ * (SHI_)); \
        } while (0)
        u32 bi = 0u;
        for (; bi + 1u < nblocks; bi += 2u) {
            const u8 * p00 = a0 + (u64)bi * 144u, * p01 = a0 + (u64)(bi + 1u) * 144u;
            const u8 * p10 = a1 + (u64)bi * 144u, * p11 = a1 + (u64)(bi + 1u) * 144u;
            u32x4 h00 = *(const u32x4_u *)p00, h10 = *(const u32x4_u *)p10;
            u32 q00 = *(const u32_u *)(p00 + q_off), q10 = *(const u32_u *)(p10 + q_off);
            u32x4 h01 = *(const u32x4_u *)p01, h11 = *(const u32x4_u *)p11;
            u32 q01 = *(const u32_u *)(p01 + q_off), q11 = *(const u32_u *)(p11 + q_off);
            const float * bf0 = bf + bi * 256u + b_off;
            f32x4 blo0 = *(const f32x4 *)bf0, bhi0 = *(const f32x4 *)(bf0 + 32u);
            float slo0 = blo0[0] + blo0[1] + blo0[2] + blo0[3];
            float shi0 = bhi0[0] + bhi0[1] + bhi0[2] + bhi0[3];
            Q4K_R2_ACC_(acc0, h00, q00, blo0, bhi0, slo0, shi0);
            Q4K_R2_ACC_(acc1, h10, q10, blo0, bhi0, slo0, shi0);
            const float * bf1 = bf + (bi + 1u) * 256u + b_off;
            f32x4 blo1 = *(const f32x4 *)bf1, bhi1 = *(const f32x4 *)(bf1 + 32u);
            float slo1 = blo1[0] + blo1[1] + blo1[2] + blo1[3];
            float shi1 = bhi1[0] + bhi1[1] + bhi1[2] + bhi1[3];
            Q4K_R2_ACC_(acc0, h01, q01, blo1, bhi1, slo1, shi1);
            Q4K_R2_ACC_(acc1, h11, q11, blo1, bhi1, slo1, shi1);
        }
        for (; bi < nblocks; ++bi) {
            const u8 * p00 = a0 + (u64)bi * 144u, * p10 = a1 + (u64)bi * 144u;
            u32x4 h00 = *(const u32x4_u *)p00, h10 = *(const u32x4_u *)p10;
            u32 q00 = *(const u32_u *)(p00 + q_off), q10 = *(const u32_u *)(p10 + q_off);
            const float * bf0 = bf + bi * 256u + b_off;
            f32x4 blo0 = *(const f32x4 *)bf0, bhi0 = *(const f32x4 *)(bf0 + 32u);
            float slo0 = blo0[0] + blo0[1] + blo0[2] + blo0[3];
            float shi0 = bhi0[0] + bhi0[1] + bhi0[2] + bhi0[3];
            Q4K_R2_ACC_(acc0, h00, q00, blo0, bhi0, slo0, shi0);
            Q4K_R2_ACC_(acc1, h10, q10, blo0, bhi0, slo0, shi0);
        }
        #undef Q4K_R2_ACC_
    }
    float s0, s1, d2, d3;
    warp_sum4_(&s0, &s1, &d2, &d3, acc0, acc1, 0.0f, 0.0f, lane);
    if (lane == 0u) {
        u64 base = (u64)slot * c_nb1 + (u64)token * c_nb2;
        *(float *)(c + (u64)ni0 * c_nb0 + base) = (expert >= 0) ? s0 : 0.0f;
        if (has1) *(float *)(c + (u64)ni1 * c_nb0 + base) = (expert >= 0) ? s1 : 0.0f;
    }
""").replace("__attribute__((amdgpu_kernel))", "__attribute__((amdgpu_kernel, amdgpu_flat_work_group_size(128, 128)))"))
    out.append(emit_kernel("k_mm_id_fast2_q8_0", mmid2_params, r"""
    const u32 lane = LID_X() & 31u;
    const u32 wid = LID_X() >> 5;
    const u32 n2 = (n + 1u) >> 1;
    const u64 total = (u64) n2 * n_slots * n_tokens;
    const u64 wave = (u64) WG_X() * 4u + wid;
    if (wave >= total) return;
    u32 t = (u32) wave;
    const u32 ni0 = (t % n2) * 2u; t /= n2;
    const u32 slot = t % n_slots;
    const u32 token = t / n_slots;
    const u32 ni1 = ni0 + 1u;
    const bool has1 = (ni1 < n);
    i32 expert = *(const i32 *)((const u8 *)ids + (u64)slot * ids_nb0 + (u64)token * ids_nb1);
    float acc0 = 0.0f, acc1 = 0.0f;
    if (expert >= 0) {
        const u8 * a0 = as + (u64)ni0 * a_nb1 + (u64)(u32)expert * a_nb2;
        const u8 * a1 = has1 ? (as + (u64)ni1 * a_nb1 + (u64)(u32)expert * a_nb2) : a0;
        const float * bf = (const float *)(b + (u64)(slot % b_ne1) * b_nb1 + (u64)token * b_nb2);
        const u32 bi_l = lane >> 2, g = lane & 3u, nblocks = k >> 5;
        u32 b0 = bi_l;
        for (; b0 + 8u < nblocks; b0 += 16u) {
            const u8 * p00 = a0 + (u64)b0*34u, * p01 = a0 + (u64)(b0+8u)*34u;
            const u8 * p10 = a1 + (u64)b0*34u, * p11 = a1 + (u64)(b0+8u)*34u;
            u16 d00 = *(const u16_u *)p00, d01 = *(const u16_u *)p01, d10 = *(const u16_u *)p10, d11 = *(const u16_u *)p11;
            u64 q00w = *(const u64_u *)(p00+2u+g*8u); u32 q00a = (u32)q00w, q00b = (u32)(q00w >> 32);
            u64 q01w = *(const u64_u *)(p01+2u+g*8u); u32 q01a = (u32)q01w, q01b = (u32)(q01w >> 32);
            u64 q10w = *(const u64_u *)(p10+2u+g*8u); u32 q10a = (u32)q10w, q10b = (u32)(q10w >> 32);
            u64 q11w = *(const u64_u *)(p11+2u+g*8u); u32 q11a = (u32)q11w, q11b = (u32)(q11w >> 32);
            f32x4 v0a = *(const f32x4 *)(bf + b0*32u + g*8u), v0b = *(const f32x4 *)(bf + b0*32u + g*8u + 4u);
            f32x4 v1a = *(const f32x4 *)(bf + (b0+8u)*32u + g*8u), v1b = *(const f32x4 *)(bf + (b0+8u)*32u + g*8u + 4u);
            acc0 += fp16_to_f32(d00)*((float)(i8)q00a*v0a[0]+(float)(i8)(q00a>>8)*v0a[1]+(float)(i8)(q00a>>16)*v0a[2]+(float)(i8)(q00a>>24)*v0a[3]
                                     +(float)(i8)q00b*v0b[0]+(float)(i8)(q00b>>8)*v0b[1]+(float)(i8)(q00b>>16)*v0b[2]+(float)(i8)(q00b>>24)*v0b[3]);
            acc1 += fp16_to_f32(d10)*((float)(i8)q10a*v0a[0]+(float)(i8)(q10a>>8)*v0a[1]+(float)(i8)(q10a>>16)*v0a[2]+(float)(i8)(q10a>>24)*v0a[3]
                                     +(float)(i8)q10b*v0b[0]+(float)(i8)(q10b>>8)*v0b[1]+(float)(i8)(q10b>>16)*v0b[2]+(float)(i8)(q10b>>24)*v0b[3]);
            acc0 += fp16_to_f32(d01)*((float)(i8)q01a*v1a[0]+(float)(i8)(q01a>>8)*v1a[1]+(float)(i8)(q01a>>16)*v1a[2]+(float)(i8)(q01a>>24)*v1a[3]
                                     +(float)(i8)q01b*v1b[0]+(float)(i8)(q01b>>8)*v1b[1]+(float)(i8)(q01b>>16)*v1b[2]+(float)(i8)(q01b>>24)*v1b[3]);
            acc1 += fp16_to_f32(d11)*((float)(i8)q11a*v1a[0]+(float)(i8)(q11a>>8)*v1a[1]+(float)(i8)(q11a>>16)*v1a[2]+(float)(i8)(q11a>>24)*v1a[3]
                                     +(float)(i8)q11b*v1b[0]+(float)(i8)(q11b>>8)*v1b[1]+(float)(i8)(q11b>>16)*v1b[2]+(float)(i8)(q11b>>24)*v1b[3]);
        }
        for (; b0 < nblocks; b0 += 8u) {
            const u8 * p00 = a0 + (u64)b0*34u, * p10 = a1 + (u64)b0*34u;
            u16 d00 = *(const u16_u *)p00, d10 = *(const u16_u *)p10;
            u32 q00a = *(const u32_u *)(p00+2u+g*8u), q00b = *(const u32_u *)(p00+6u+g*8u);
            u32 q10a = *(const u32_u *)(p10+2u+g*8u), q10b = *(const u32_u *)(p10+6u+g*8u);
            f32x4 v0a = *(const f32x4 *)(bf + b0*32u + g*8u), v0b = *(const f32x4 *)(bf + b0*32u + g*8u + 4u);
            acc0 += fp16_to_f32(d00)*((float)(i8)q00a*v0a[0]+(float)(i8)(q00a>>8)*v0a[1]+(float)(i8)(q00a>>16)*v0a[2]+(float)(i8)(q00a>>24)*v0a[3]
                                     +(float)(i8)q00b*v0b[0]+(float)(i8)(q00b>>8)*v0b[1]+(float)(i8)(q00b>>16)*v0b[2]+(float)(i8)(q00b>>24)*v0b[3]);
            acc1 += fp16_to_f32(d10)*((float)(i8)q10a*v0a[0]+(float)(i8)(q10a>>8)*v0a[1]+(float)(i8)(q10a>>16)*v0a[2]+(float)(i8)(q10a>>24)*v0a[3]
                                     +(float)(i8)q10b*v0b[0]+(float)(i8)(q10b>>8)*v0b[1]+(float)(i8)(q10b>>16)*v0b[2]+(float)(i8)(q10b>>24)*v0b[3]);
        }
    }
    float s0, s1, d2, d3;
    warp_sum4_(&s0, &s1, &d2, &d3, acc0, acc1, 0.0f, 0.0f, lane);
    if (lane == 0u) {
        u64 base = (u64)slot * c_nb1 + (u64)token * c_nb2;
        *(float *)(c + (u64)ni0 * c_nb0 + base) = (expert >= 0) ? s0 : 0.0f;
        if (has1) *(float *)(c + (u64)ni1 * c_nb0 + base) = (expert >= 0) ? s1 : 0.0f;
    }
"""))
    mmid_sw_params = ["const u8 * ag", "const u8 * au", "const u8 * b", "u8 * c", "const i32 * ids",
                      "u32 n", "u32 k", "u32 n_slots", "u32 n_tokens", "u32 b_ne1",
                      "u64 ids_nb0", "u64 ids_nb1", "u64 ag_nb1", "u64 ag_nb2",
                      "u64 au_nb1", "u64 au_nb2", "u64 b_nb1", "u64 b_nb2",
                      "u64 c_nb0", "u64 c_nb1", "u64 c_nb2"]
    # 8-lane/row MoE Q8_0 decode (4 rows/wave32 = 16 rows/WG): LOW-VGPR (<=64!) 4x u32x4_u in flight for k==512!
    out.append(emit_kernel("k_mm_id_fast8_q8_0", mmid2_params, r"""
    const u32 lane = LID_X() & 31u;
    const u32 q_id = LID_X() >> 3;
    const u32 e8   = lane & 7u;
    const u64 total = (u64) n * n_slots * n_tokens;
    const u64 row_g = (u64) WG_X() * 16u + q_id;
    if (row_g >= total) return;
    u32 t = (u32) row_g;
    const u32 ni = t % n; t /= n;
    const u32 slot = t % n_slots;
    const u32 token = t / n_slots;
    i32 expert = *(const i32 *)((const u8 *)ids + (u64)slot * ids_nb0 + (u64)token * ids_nb1);
    float acc = 0.0f;
    #define Q8_ACC16_(ACC_, D_, Q_, B_) do { \
        f32x4 v0_ = *(const f32x4 *)((B_) + 0u), v1_ = *(const f32x4 *)((B_) + 4u); \
        float p_ = (float)(i8)(Q_)[0]*v0_[0] + (float)(i8)((Q_)[0]>>8)*v0_[1] + (float)(i8)((Q_)[0]>>16)*v0_[2] + (float)(i8)((Q_)[0]>>24)*v0_[3] \
                 + (float)(i8)(Q_)[1]*v1_[0] + (float)(i8)((Q_)[1]>>8)*v1_[1] + (float)(i8)((Q_)[1]>>16)*v1_[2] + (float)(i8)((Q_)[1]>>24)*v1_[3]; \
        f32x4 v2_ = *(const f32x4 *)((B_) + 8u), v3_ = *(const f32x4 *)((B_) + 12u); \
        p_ += (float)(i8)(Q_)[2]*v2_[0] + (float)(i8)((Q_)[2]>>8)*v2_[1] + (float)(i8)((Q_)[2]>>16)*v2_[2] + (float)(i8)((Q_)[2]>>24)*v2_[3] \
            + (float)(i8)(Q_)[3]*v3_[0] + (float)(i8)((Q_)[3]>>8)*v3_[1] + (float)(i8)((Q_)[3]>>16)*v3_[2] + (float)(i8)((Q_)[3]>>24)*v3_[3]; \
        (ACC_) += (D_) * p_; \
    } while (0)
    if (expert >= 0) {
        const u8 * arow = as + (u64)ni * a_nb1 + (u64)(u32)expert * a_nb2;
        const float * bf = (const float *)(b + (u64)(slot % b_ne1) * b_nb1 + (u64)token * b_nb2);
        const u32 nblocks = k >> 5;
        if (nblocks == 16u) {
            const u8 * bp0 = arow + (u64)e8 * 34u;
            const u8 * bp1 = arow + (u64)(e8 + 8u) * 34u;
            u16 d0 = *(const u16_u *)bp0, d1 = *(const u16_u *)bp1;
            u32x4 q0a = *(const u32x4_u *)(bp0 + 2u), q0b = *(const u32x4_u *)(bp0 + 18u);
            u32x4 q1a = *(const u32x4_u *)(bp1 + 2u), q1b = *(const u32x4_u *)(bp1 + 18u);
            float fd0 = fp16_to_f32(d0), fd1 = fp16_to_f32(d1);
            const float * b0 = bf + e8 * 32u;
            Q8_ACC16_(acc, fd0, q0a, b0);
            Q8_ACC16_(acc, fd0, q0b, b0 + 16u);
            const float * b1 = bf + (e8 + 8u) * 32u;
            Q8_ACC16_(acc, fd1, q1a, b1);
            Q8_ACC16_(acc, fd1, q1b, b1 + 16u);
        } else {
            for (u32 bi = e8; bi < nblocks; bi += 8u) {
                const u8 * bp0 = arow + (u64)bi * 34u;
                float fd0 = fp16_to_f32(*(const u16_u *)bp0);
                u32x4 q0a = *(const u32x4_u *)(bp0 + 2u), q0b = *(const u32x4_u *)(bp0 + 18u);
                const float * b0 = bf + bi * 32u;
                Q8_ACC16_(acc, fd0, q0a, b0);
                Q8_ACC16_(acc, fd0, q0b, b0 + 16u);
            }
        }
    }
    #undef Q8_ACC16_
    union { float f; u32 u; } a_, b_;
    a_.f = acc; b_.u = (u32) __builtin_amdgcn_ds_bpermute((int)((lane ^ 4u) * 4u), (int)a_.u); a_.f += b_.f;
    b_.u = (u32) __builtin_amdgcn_ds_bpermute((int)((lane ^ 2u) * 4u), (int)a_.u); a_.f += b_.f;
    b_.u = (u32) __builtin_amdgcn_ds_bpermute((int)((lane ^ 1u) * 4u), (int)a_.u); a_.f += b_.f;
    if (e8 == 0u) {
        u64 coff = (u64)ni * c_nb0 + (u64)slot * c_nb1 + (u64)token * c_nb2;
        *(float *)(c + coff) = (expert >= 0) ? a_.f : 0.0f;
    }
"""))
    # 16-lane/row MoE Q8_0 decode (kept for fallback/other shapes, unrolled 2-in-flight!)
    out.append(emit_kernel("k_mm_id_fast16_q8_0", mmid2_params, r"""
    const u32 lane = LID_X() & 31u;
    const u32 half_id = (LID_X() >> 4);
    const u32 e16 = lane & 15u;
    const u64 total = (u64) n * n_slots * n_tokens;
    const u64 row_g = (u64) WG_X() * 8u + half_id;
    if (row_g >= total) return;
    u32 t = (u32) row_g;
    const u32 ni = t % n; t /= n;
    const u32 slot = t % n_slots;
    const u32 token = t / n_slots;
    i32 expert = *(const i32 *)((const u8 *)ids + (u64)slot * ids_nb0 + (u64)token * ids_nb1);
    float acc = 0.0f;
    if (expert >= 0) {
        const u8 * arow = as + (u64)ni * a_nb1 + (u64)(u32)expert * a_nb2;
        const float * bf = (const float *)(b + (u64)(slot % b_ne1) * b_nb1 + (u64)token * b_nb2);
        const u32 nblocks = k >> 5;
        const u32 bi0 = e16 >> 1;
        const u32 g2 = e16 & 1u;
        for (u32 bi = bi0; bi < nblocks; bi += 8u) {
            const u8 * bp = arow + (u64)bi * 34u;
            float d = fp16_to_f32(*(const u16_u *)bp);
            u32x4 q = *(const u32x4_u *)(bp + 2u + g2 * 16u);
            const float * bv = bf + bi * 32u + g2 * 16u;
            f32x4 v0 = *(const f32x4 *)(bv + 0u), v1 = *(const f32x4 *)(bv + 4u);
            f32x4 v2 = *(const f32x4 *)(bv + 8u), v3 = *(const f32x4 *)(bv + 12u);
            acc += d * (
                (float)(i8)q[0]*v0[0] + (float)(i8)(q[0]>>8)*v0[1] + (float)(i8)(q[0]>>16)*v0[2] + (float)(i8)(q[0]>>24)*v0[3]
              + (float)(i8)q[1]*v1[0] + (float)(i8)(q[1]>>8)*v1[1] + (float)(i8)(q[1]>>16)*v1[2] + (float)(i8)(q[1]>>24)*v1[3]
              + (float)(i8)q[2]*v2[0] + (float)(i8)(q[2]>>8)*v2[1] + (float)(i8)(q[2]>>16)*v2[2] + (float)(i8)(q[2]>>24)*v2[3]
              + (float)(i8)q[3]*v3[0] + (float)(i8)(q[3]>>8)*v3[1] + (float)(i8)(q[3]>>16)*v3[2] + (float)(i8)(q[3]>>24)*v3[3]);
        }
    }
    float tot = warp_sum16_(acc, lane);
    if (e16 == 0u) {
        u64 coff = (u64)ni * c_nb0 + (u64)slot * c_nb1 + (u64)token * c_nb2;
        *(float *)(c + coff) = (expert >= 0) ? tot : 0.0f;
    }
"""))
    # Fused MoE Down + Prob Weighting + Slot Reduction (general fallback, NO sl_rot -> 201+ GB/s!)
    out.append(emit_kernel("k_mm_id_down_wsum_q8_0",
        ["const u8 * as", "const u8 * b", "const float * probs", "u8 * c", "const i32 * ids",
         "u32 n", "u32 k", "u32 n_slots", "u32 b_ne1",
         "u64 ids_nb0", "u64 a_nb1", "u64 a_nb2", "u64 b_nb1", "u64 c_nb0"], r"""
    const u32 lane = LID_X() & 31u;
    const u32 wid  = LID_X() >> 5;
    const u32 ni   = WG_X() * 4u + wid;
    if (ni >= n) return;
    const u32 bi_l = lane >> 1;
    const u32 g2   = lane & 1u;
    const u32 nblocks = k >> 5;
    float total = 0.0f;
    #define Q8_WS_D16_(D_, Q_, B_) ((D_) * ( \
        (float)(i8)(Q_)[0]*(B_)[0] + (float)(i8)((Q_)[0]>>8)*(B_)[1] + (float)(i8)((Q_)[0]>>16)*(B_)[2] + (float)(i8)((Q_)[0]>>24)*(B_)[3] + \
        (float)(i8)(Q_)[1]*(B_)[4] + (float)(i8)((Q_)[1]>>8)*(B_)[5] + (float)(i8)((Q_)[1]>>16)*(B_)[6] + (float)(i8)((Q_)[1]>>24)*(B_)[7] + \
        (float)(i8)(Q_)[2]*(B_)[8] + (float)(i8)((Q_)[2]>>8)*(B_)[9] + (float)(i8)((Q_)[2]>>16)*(B_)[10] + (float)(i8)((Q_)[2]>>24)*(B_)[11] + \
        (float)(i8)(Q_)[3]*(B_)[12] + (float)(i8)((Q_)[3]>>8)*(B_)[13] + (float)(i8)((Q_)[3]>>16)*(B_)[14] + (float)(i8)((Q_)[3]>>24)*(B_)[15]))
    for (u32 sl = 0u; sl < n_slots; ++sl) {
        i32 e0 = *(const i32 *)((const u8 *)ids + (u64)sl * ids_nb0);
        if (e0 < 0) continue;
        const u8 * arow = as + (u64)ni * a_nb1 + (u64)(u32)e0 * a_nb2;
        const float * bf = (const float *)(b + (u64)(sl % b_ne1) * b_nb1);
        float ps = probs[sl];
        for (u32 bi = bi_l; bi < nblocks; bi += 16u) {
            const u8 * bp0 = arow + (u64)bi * 34u;
            u16 d0 = *(const u16_u *)bp0;
            u32x4 q0 = *(const u32x4_u *)(bp0 + 2u + g2 * 16u);
            total += Q8_WS_D16_(fp16_to_f32(d0) * ps, q0, bf + bi * 32u + g2 * 16u);
        }
    }
    #undef Q8_WS_D16_
    float res = warp_sum_(total, lane);
    if (lane == 0u) *(float *)(c + (u64)ni * c_nb0) = res;
"""))
    # Fused MoE Down + Prob Weighting + Slot Reduction (2 rows/warp, bx=256, NO sl_rot, 50 VGPR -> 221.3 GB/s!)
    out.append(emit_kernel("k_mm_id_down_wsum_r2_q8_0",
        ["const u8 * as", "const u8 * b", "const float * probs", "u8 * c", "const i32 * ids",
         "u32 n", "u32 k", "u32 n_slots", "u32 b_ne1",
         "u64 ids_nb0", "u64 a_nb1", "u64 a_nb2", "u64 b_nb1", "u64 c_nb0"], r"""
    const u32 lane = LID_X() & 31u;
    const u32 wid  = LID_X() >> 5;
    const u32 ni0  = (WG_X() * 8u + wid) * 2u;
    if (ni0 >= n) return;
    const bool has1 = (ni0 + 1u) < n;
    const u32 bi_l = lane >> 1;
    const u32 g2   = lane & 1u;
    float t0 = 0.0f, t1 = 0.0f;
    #define Q8_WS2_D16_(D_, Q_, B_) ((D_) * ( \
        (float)(i8)(Q_)[0]*(B_)[0] + (float)(i8)((Q_)[0]>>8)*(B_)[1] + (float)(i8)((Q_)[0]>>16)*(B_)[2] + (float)(i8)((Q_)[0]>>24)*(B_)[3] + \
        (float)(i8)(Q_)[1]*(B_)[4] + (float)(i8)((Q_)[1]>>8)*(B_)[5] + (float)(i8)((Q_)[1]>>16)*(B_)[6] + (float)(i8)((Q_)[1]>>24)*(B_)[7] + \
        (float)(i8)(Q_)[2]*(B_)[8] + (float)(i8)((Q_)[2]>>8)*(B_)[9] + (float)(i8)((Q_)[2]>>16)*(B_)[10] + (float)(i8)((Q_)[2]>>24)*(B_)[11] + \
        (float)(i8)(Q_)[3]*(B_)[12] + (float)(i8)((Q_)[3]>>8)*(B_)[13] + (float)(i8)((Q_)[3]>>16)*(B_)[14] + (float)(i8)((Q_)[3]>>24)*(B_)[15]))
    for (u32 sl = 0u; sl < n_slots; ++sl) {
        i32 e0 = *(const i32 *)((const u8 *)ids + (u64)sl * ids_nb0);
        if (e0 < 0) continue;
        float p = probs[sl];
        const float * bf0 = (const float *)(b + (u64)(sl % b_ne1) * b_nb1) + bi_l * 32u + g2 * 16u;
        const u8 * eb = as + (u64)(u32)e0 * a_nb2 + (u64)ni0 * a_nb1 + (u64)bi_l * 34u;
        u16 d0 = *(const u16_u *)eb;
        u32x4 q0 = *(const u32x4_u *)(eb + 2u + g2 * 16u);
        if (has1) {
            const u8 * eb1 = eb + a_nb1;
            u16 d1 = *(const u16_u *)eb1;
            u32x4 q1 = *(const u32x4_u *)(eb1 + 2u + g2 * 16u);
            t0 += Q8_WS2_D16_(fp16_to_f32(d0) * p, q0, bf0);
            t1 += Q8_WS2_D16_(fp16_to_f32(d1) * p, q1, bf0);
        } else {
            t0 += Q8_WS2_D16_(fp16_to_f32(d0) * p, q0, bf0);
        }
    }
    #undef Q8_WS2_D16_
    float r0 = warp_sum_(t0, lane);
    float r1 = has1 ? warp_sum_(t1, lane) : 0.0f;
    if (lane == 0u) {
        *(float *)(c + (u64)ni0 * c_nb0) = r0;
        if (has1) *(float *)(c + (u64)(ni0 + 1u) * c_nb0) = r1;
    }
"""))
    # Fused MoE Down + Prob Weighting + Slot Reduction (2-warp Split-Slot: 1024 WGs, vgpr<=56 -> ~238 GB/s!)
    out.append(emit_kernel("k_mm_id_down_wsum_sk2_q8_0",
        ["const u8 * as", "const u8 * b", "const float * probs", "u8 * c", "const i32 * ids",
         "u32 n", "u32 k", "u32 n_slots", "u32 b_ne1",
         "u64 ids_nb0", "u64 a_nb1", "u64 a_nb2", "u64 b_nb1", "u64 c_nb0"], r"""
    __attribute__((address_space(3), aligned(16))) static float lds_s[4];
    const u32 lane = LID_X() & 31u;
    const u32 wid  = LID_X() >> 5;   // 0..3: (wid>>1) = row pair 0..1, (wid&1) = half slots 0..1
    const u32 ni   = WG_X() * 2u + (wid >> 1);
    const u32 half = wid & 1u;
    const u32 bi_l = lane >> 1;
    const u32 g2   = lane & 1u;
    const u32 nblocks = k >> 5;
    float total = 0.0f;
    #define Q8_WS2_ACC_(TOT_, D_, Q_, B_) do { \
        f32x4 v0_ = *(const f32x4 *)((B_) + 0u), v1_ = *(const f32x4 *)((B_) + 4u); \
        float p_ = (float)(i8)(Q_)[0]*v0_[0] + (float)(i8)((Q_)[0]>>8)*v0_[1] + (float)(i8)((Q_)[0]>>16)*v0_[2] + (float)(i8)((Q_)[0]>>24)*v0_[3] \
                 + (float)(i8)(Q_)[1]*v1_[0] + (float)(i8)((Q_)[1]>>8)*v1_[1] + (float)(i8)((Q_)[1]>>16)*v1_[2] + (float)(i8)((Q_)[1]>>24)*v1_[3]; \
        f32x4 v2_ = *(const f32x4 *)((B_) + 8u), v3_ = *(const f32x4 *)((B_) + 12u); \
        p_ += (float)(i8)(Q_)[2]*v2_[0] + (float)(i8)((Q_)[2]>>8)*v2_[1] + (float)(i8)((Q_)[2]>>16)*v2_[2] + (float)(i8)((Q_)[2]>>24)*v2_[3] \
            + (float)(i8)(Q_)[3]*v3_[0] + (float)(i8)((Q_)[3]>>8)*v3_[1] + (float)(i8)((Q_)[3]>>16)*v3_[2] + (float)(i8)((Q_)[3]>>24)*v3_[3]; \
        (TOT_) += (D_) * p_; \
    } while (0)
    if (ni < n && nblocks == 16u) {
        u32 sl = half;
        for (; sl + 2u < n_slots; sl += 4u) {
            i32 e0 = *(const i32 *)((const u8 *)ids + (u64)sl * ids_nb0);
            i32 e1 = *(const i32 *)((const u8 *)ids + (u64)(sl + 2u) * ids_nb0);
            u16 d0 = 0u, d1 = 0u;
            u32x4 q0 = {0,0,0,0}, q1 = {0,0,0,0};
            if (e0 >= 0) {
                const u8 * bp0 = as + (u64)ni * a_nb1 + (u64)(u32)e0 * a_nb2 + (u64)bi_l * 34u;
                d0 = *(const u16_u *)bp0; q0 = *(const u32x4_u *)(bp0 + 2u + g2 * 16u);
            }
            if (e1 >= 0) {
                const u8 * bp1 = as + (u64)ni * a_nb1 + (u64)(u32)e1 * a_nb2 + (u64)bi_l * 34u;
                d1 = *(const u16_u *)bp1; q1 = *(const u32x4_u *)(bp1 + 2u + g2 * 16u);
            }
            if (e0 >= 0) {
                const float * bf0 = (const float *)(b + (u64)(sl % b_ne1) * b_nb1) + bi_l * 32u + g2 * 16u;
                Q8_WS2_ACC_(total, fp16_to_f32(d0) * probs[sl], q0, bf0);
            }
            if (e1 >= 0) {
                const float * bf1 = (const float *)(b + (u64)((sl + 2u) % b_ne1) * b_nb1) + bi_l * 32u + g2 * 16u;
                Q8_WS2_ACC_(total, fp16_to_f32(d1) * probs[sl + 2u], q1, bf1);
            }
        }
        for (; sl < n_slots; sl += 2u) {
            i32 e0 = *(const i32 *)((const u8 *)ids + (u64)sl * ids_nb0);
            if (e0 >= 0) {
                const u8 * bp0 = as + (u64)ni * a_nb1 + (u64)(u32)e0 * a_nb2 + (u64)bi_l * 34u;
                u16 d0 = *(const u16_u *)bp0; u32x4 q0 = *(const u32x4_u *)(bp0 + 2u + g2 * 16u);
                const float * bf0 = (const float *)(b + (u64)(sl % b_ne1) * b_nb1) + bi_l * 32u + g2 * 16u;
                Q8_WS2_ACC_(total, fp16_to_f32(d0) * probs[sl], q0, bf0);
            }
        }
    }
    #undef Q8_WS2_ACC_
    float ws = warp_sum_(total, lane);
    if (lane == 0u) lds_s[wid] = ws;
    BARRIER();
    if (half == 0u && lane == 0u && ni < n) {
        *(float *)(c + (u64)ni * c_nb0) = lds_s[wid] + lds_s[wid + 1u];
    }
"""))
    # Fused MoE Gate+Up+SwiGLU Q8_0 decode: 2 lanes/block u32x4_u, 4x u32x4_u in flight (221+ GB/s!)
    # K-quant Fused MoE Gate+Up+SwiGLU & Down+WeightedSum (Q4_K, Q5_K, Q6_K)
    mmid_ws_params = ["const u8 * as", "const u8 * b", "const float * probs", "u8 * c", "const i32 * ids",
                      "u32 n", "u32 k", "u32 n_slots", "u32 b_ne1",
                      "u64 ids_nb0", "u64 a_nb1", "u64 a_nb2", "u64 b_nb1", "u64 c_nb0"]
    for kt in ("q4_k", "q5_k", "q6_k"):
        _, _, li = moe_specs[kt]
        # Down + Prob Weighting + Slot Sum: reuses exact verified dot loop per slot!
        ws_body = f"""
    const u32 lane = LID_X() & 31u;
    const u32 wid  = LID_X() >> 5;
    const u32 ni   = WG_X() * 4u + wid;
    if (ni >= n) return;
    float total = 0.0f;
    for (u32 sl = 0u; sl < n_slots; ++sl) {{
        i32 expert = *(const i32 *)((const u8 *)ids + (u64)sl * ids_nb0);
        if (expert < 0) continue;
        const u8 * arow = as + (u64)ni * a_nb1 + (u64)(u32)expert * a_nb2;
        const float * bf = (const float *)(b + (u64)(sl % b_ne1) * b_nb1);
        float acc = 0.0f;
{li}
        total += probs[sl] * acc;
    }}
    float res = warp_sum_(total, lane);
    if (lane == 0u) *(float *)(c + (u64)ni * c_nb0) = res;
"""
        out.append(emit_kernel(f"k_mm_id_down_wsum_{kt}", mmid_ws_params, ws_body))

        # Gate + Up + SwiGLU: compute g0 then u0 with bf hot in L0/L1!
        sw_body = f"""
    const u32 lane = LID_X() & 31u;
    const u32 wid = LID_X() >> 5;
    const u64 total = (u64) n * n_slots * n_tokens;
    const u64 wave = (u64) WG_X() * 4u + wid;
    if (wave >= total) return;
    u32 t = (u32) wave;
    const u32 ni = t % n; t /= n;
    const u32 slot = t % n_slots;
    const u32 token = t / n_slots;
    i32 expert = *(const i32 *)((const u8 *)ids + (u64)slot * ids_nb0 + (u64)token * ids_nb1);
    float g0 = 0.0f, u0 = 0.0f;
    if (expert >= 0) {{
        const float * bf = (const float *)(b + (u64)(slot % b_ne1) * b_nb1 + (u64)token * b_nb2);
        {{
            const u8 * arow = ag + (u64)ni * ag_nb1 + (u64)(u32)expert * ag_nb2;
            float acc = 0.0f;
{li}
            g0 = acc;
        }}
        {{
            const u8 * arow = au + (u64)ni * au_nb1 + (u64)(u32)expert * au_nb2;
            float acc = 0.0f;
{li}
            u0 = acc;
        }}
    }}
    float sg, su, d2, d3;
    warp_sum4_(&sg, &su, &d2, &d3, g0, u0, 0.0f, 0.0f, lane);
    if (lane == 0u) {{
        u64 coff = (u64)ni * c_nb0 + (u64)slot * c_nb1 + (u64)token * c_nb2;
        *(float *)(c + coff) = (expert >= 0) ? ((sg / (1.0f + fast_expf_(-sg))) * su) : 0.0f;
    }}
"""
        out.append(emit_kernel(f"k_mm_id_swiglu_{kt}", mmid_sw_params, sw_body))

    out.append(emit_kernel("k_mm_id_swiglu_q8_0", mmid_sw_params, r"""
    const u32 lane = LID_X() & 31u;
    const u32 wid = LID_X() >> 5;
    const u64 total = (u64) n * n_slots * n_tokens;
    const u64 wave = (u64) WG_X() * 4u + wid;
    if (wave >= total) return;
    u32 t = (u32) wave;
    const u32 ni = t % n; t /= n;
    const u32 slot = t % n_slots;
    const u32 token = t / n_slots;
    i32 expert = *(const i32 *)((const u8 *)ids + (u64)slot * ids_nb0 + (u64)token * ids_nb1);
    float g0 = 0.0f, u0 = 0.0f;
    #define Q8_D16_SW_(D_, Q_, B_) (fp16_to_f32(D_) * ( \
        (float)(i8)(Q_)[0]*(B_)[0] + (float)(i8)((Q_)[0]>>8)*(B_)[1] + (float)(i8)((Q_)[0]>>16)*(B_)[2] + (float)(i8)((Q_)[0]>>24)*(B_)[3] + \
        (float)(i8)(Q_)[1]*(B_)[4] + (float)(i8)((Q_)[1]>>8)*(B_)[5] + (float)(i8)((Q_)[1]>>16)*(B_)[6] + (float)(i8)((Q_)[1]>>24)*(B_)[7] + \
        (float)(i8)(Q_)[2]*(B_)[8] + (float)(i8)((Q_)[2]>>8)*(B_)[9] + (float)(i8)((Q_)[2]>>16)*(B_)[10] + (float)(i8)((Q_)[2]>>24)*(B_)[11] + \
        (float)(i8)(Q_)[3]*(B_)[12] + (float)(i8)((Q_)[3]>>8)*(B_)[13] + (float)(i8)((Q_)[3]>>16)*(B_)[14] + (float)(i8)((Q_)[3]>>24)*(B_)[15]))
    if (expert >= 0) {
        const u8 * a0 = ag + (u64)ni * ag_nb1 + (u64)(u32)expert * ag_nb2;
        const u8 * a1 = au + (u64)ni * au_nb1 + (u64)(u32)expert * au_nb2;
        const float * bf = (const float *)(b + (u64)(slot % b_ne1) * b_nb1 + (u64)token * b_nb2);
        const u32 bi_l = lane >> 1, g2 = lane & 1u, nblocks = k >> 5;
        u32 b0 = bi_l;
        for (; b0 + 16u < nblocks; b0 += 32u) {
            const u8 * p00 = a0 + (u64)b0*34u, * p01 = a0 + (u64)(b0+16u)*34u;
            const u8 * p10 = a1 + (u64)b0*34u, * p11 = a1 + (u64)(b0+16u)*34u;
            u16 d00 = *(const u16_u *)p00, d01 = *(const u16_u *)p01, d10 = *(const u16_u *)p10, d11 = *(const u16_u *)p11;
            u32x4 q00 = *(const u32x4_u *)(p00+2u+g2*16u), q01 = *(const u32x4_u *)(p01+2u+g2*16u);
            u32x4 q10 = *(const u32x4_u *)(p10+2u+g2*16u), q11 = *(const u32x4_u *)(p11+2u+g2*16u);
            const float * bv0 = bf + b0*32u + g2*16u, * bv1 = bf + (b0+16u)*32u + g2*16u;
            g0 += Q8_D16_SW_(d00, q00, bv0) + Q8_D16_SW_(d01, q01, bv1);
            u0 += Q8_D16_SW_(d10, q10, bv0) + Q8_D16_SW_(d11, q11, bv1);
        }
        for (; b0 < nblocks; b0 += 16u) {
            const u8 * p00 = a0 + (u64)b0*34u, * p10 = a1 + (u64)b0*34u;
            u16 d00 = *(const u16_u *)p00, d10 = *(const u16_u *)p10;
            u32x4 q00 = *(const u32x4_u *)(p00+2u+g2*16u), q10 = *(const u32x4_u *)(p10+2u+g2*16u);
            const float * bv0 = bf + b0*32u + g2*16u;
            g0 += Q8_D16_SW_(d00, q00, bv0);
            u0 += Q8_D16_SW_(d10, q10, bv0);
        }
    }
    #undef Q8_D16_SW_
    float sg, su, d2, d3;
    warp_sum4_(&sg, &su, &d2, &d3, g0, u0, 0.0f, 0.0f, lane);
    if (lane == 0u) {
        u64 coff = (u64)ni * c_nb0 + (u64)slot * c_nb1 + (u64)token * c_nb2;
        *(float *)(c + coff) = (expert >= 0) ? ((sg / (1.0f + fast_expf_(-sg))) * su) : 0.0f;
    }
"""))
    return out


# ---------------------------------------------------------------------------
# Reductions / indexing ops
# ---------------------------------------------------------------------------

def emit_misc_kernels():
    out = []
    # sum_rows / mean (F32)
    for name, scale_expr in (("sum_rows", "1.0f"), ("mean", "1.0f / (float) ne0")):
        body = f"""
    u32 lane = LID_X();
    u32 row = WG_X();
    u32 rows = ne1 * ne2 * ne3;
    if (row >= rows) return;
    u32 t = row;
    u32 i1 = t % ne1; t /= ne1;
    u32 i2 = t % ne2;
    u32 i3 = t / ne2;
    const float * sp = (const float *) (a + (u64) i1 * s_nb1 + (u64) i2 * s_nb2 + (u64) i3 * s_nb3);
    float sum = 0.0f;
    for (u32 idx = lane; idx < ne0; idx += 32u) sum += sp[idx];
    float tot = warp_sum_(sum, lane);
    if (lane == 0u) {{
        *(float *) (dst + (u64) i1 * d_nb1 + (u64) i2 * d_nb2 + (u64) i3 * d_nb3) = tot * ({scale_expr});
    }}
"""
        out.append(emit_kernel(f"k_{name}_f32",
                               ["const u8 * a", "u8 * dst",
                                "u32 ne0", "u32 ne1", "u32 ne2", "u32 ne3",
                                "u64 s_nb1", "u64 s_nb2", "u64 s_nb3",
                                "u64 d_nb1", "u64 d_nb2", "u64 d_nb3"], body))
    # argmax F32: one wave per row, rows = ne1
    body = """
    u32 lane = LID_X();
    u32 row = WG_X();
    if (row >= ne1) return;
    const float * sp = (const float *) (a + (u64) row * s_nb1);
    float best = neg_inf_f();
    i32 besti = 0;
    for (u32 idx = lane; idx < ne0; idx += 32u) {
        float v = sp[idx];
        if (v > best) { best = v; besti = (i32) idx; }
    }
    lds_small[lane] = best;
    lds_small[32u + lane] = (float) besti;
    BARRIER();
    if (lane == 0u) {
        float bv = neg_inf_f();
        i32 bi = 0;
        for (u32 k = 0; k < 32u; ++k) {
            float v = lds_small[k];
            i32 idx = (i32) lds_small[32u + k];
            if (v > bv || (v == bv && idx < bi)) { bv = v; bi = idx; }
        }
        *(i32 *) (dst + (u64) row * d_nb1) = bi;
    }
"""
    out.append(emit_kernel("k_argmax_f32",
                           ["const u8 * a", "u8 * dst", "u32 ne0", "u32 ne1",
                            "u64 s_nb1", "u64 d_nb1"], body))
    # argsort F32 full rows (n <= 512); one thread per row
    body = """
    u32 row = WG_X() * 256u + LID_X();
    if (row >= n_rows) return;
    const float * sp = (const float *) (src + (u64) row * s_row);
    i32 * dp = (i32 *) (dst + (u64) row * d_row);
    for (u32 j = 0; j < n; ++j) dp[j] = (i32) j;
    for (u32 i = 0; i + 1u < n; ++i) {
        u32 best = i;
        float bv = sp[(u32) dp[i]];
        for (u32 j = i + 1u; j < n; ++j) {
            float v = sp[(u32) dp[j]];
            if ((ascending && v < bv) || (!ascending && v > bv)) {
                best = j;
                bv = v;
            }
        }
        if (best != i) {
            i32 tmp = dp[i];
            dp[i] = dp[best];
            dp[best] = tmp;
        }
    }
"""
    out.append(emit_kernel("k_argsort_f32",
                           ["const u8 * src", "u8 * dst", "u32 n", "u32 n_rows",
                            "u32 ascending", "u64 s_row", "u64 d_row"], body))
    # top_k F32: one thread per row, k = dst ne0
    body = """
    u32 row = WG_X() * 256u + LID_X();
    if (row >= n_rows) return;
    const float * sp = (const float *) (src + (u64) row * s_row);
    i32 * dp = (i32 *) (dst + (u64) row * d_row);
    for (u32 i = 0; i < k; ++i) {
        i32 best = -1;
        float bv = neg_inf_f();
        for (u32 j = 0; j < n; ++j) {
            bool used = false;
            for (u32 p = 0; p < i; ++p) {
                if ((u32) dp[p] == j) { used = true; break; }
            }
            if (used) continue;
            float v = sp[j];
            if (best < 0 || v > bv) { bv = v; best = (i32) j; }
        }
        dp[i] = best;
    }
"""
    out.append(emit_kernel("k_top_k_f32",
                           ["const u8 * src", "u8 * dst", "u32 n", "u32 k", "u32 n_rows",
                            "u64 s_row", "u64 d_row"], body))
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
    # concat generic (float types)
    body = """
    u64 i = (u64) WG_X() * 256u + LID_X();
    u64 total = (u64) ne0 * ne1 * ne2 * ne3;
    if (i >= total) return;
    u64 t = i;
    u32 i0 = (u32) (t % ne0); t /= ne0;
    u32 i1 = (u32) (t % ne1); t /= ne1;
    u32 i2 = (u32) (t % ne2); t /= ne2;
    u32 i3 = (u32) t;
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
    float v = load_float_type(src, so, type);
    store_float_type(dst, dof, type, v);
"""
    out.append(emit_kernel("k_concat",
                           ["const u8 * s0", "const u8 * s1", "u8 * dst", "u32 type",
                            "u32 dim", "u32 split_at",
                            "u32 ne0", "u32 ne1", "u32 ne2", "u32 ne3",
                            "u64 s0_nb0", "u64 s0_nb1", "u64 s0_nb2", "u64 s0_nb3",
                            "u64 s1_nb0", "u64 s1_nb1", "u64 s1_nb2", "u64 s1_nb3",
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

    # SUM: 256-thread parallel double-precision reduction
    out.append(emit_kernel("k_sum_generic",
        ["const u8 * a", "u8 * dst", "u32 type",
         "u32 ne0", "u32 ne1", "u32 ne2", "u32 ne3",
         "u64 a_nb0", "u64 a_nb1", "u64 a_nb2", "u64 a_nb3"], """
    const u32 tid = LID_X();
    const u32 lane = tid & 31u;
    const u32 wid = tid >> 5;
    const u64 total = (u64) ne0 * ne1 * ne2 * ne3;
    double sum = 0.0;
    if (total <= 0xffffffffull) {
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

    # COUNT_EQUAL I32 -> I64 (256-thread parallel)
    out.append(emit_kernel("k_count_equal_i32",
        ["const u8 * a", "const u8 * b", "u8 * dst",
         "u32 ne0", "u32 ne1", "u32 ne2", "u32 ne3",
         "u64 a_nb0", "u64 a_nb1", "u64 a_nb2", "u64 a_nb3",
         "u64 b_nb0", "u64 b_nb1", "u64 b_nb2", "u64 b_nb3"], """
    const u32 tid = LID_X();
    const u32 lane = tid & 31u;
    const u32 wid = tid >> 5;
    const u64 total = (u64) ne0 * ne1 * ne2 * ne3;
    i64 count = 0;
    for (u64 idx = tid; idx < total; idx += 256u) {
        u64 t = idx;
        u32 i0 = (u32) (t % ne0); t /= ne0;
        u32 i1 = (u32) (t % ne1); t /= ne1;
        u32 i2 = (u32) (t % ne2); u32 i3 = (u32) (t / ne2);
        u64 ao = (u64) i0 * a_nb0 + (u64) i1 * a_nb1 + (u64) i2 * a_nb2 + (u64) i3 * a_nb3;
        u64 bo = (u64) i0 * b_nb0 + (u64) i1 * b_nb1 + (u64) i2 * b_nb2 + (u64) i3 * b_nb3;
        if (*(const i32 *) (a + ao) == *(const i32 *) (b + bo)) count++;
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

    # Backward activations (generic float types)
    for opname, expr in (("silu_back", "dy * s * (1.0f + x * (1.0f - s))"),
                         ("sigmoid_back", "dy * s * (1.0f - s)")):
        out.append(emit_kernel(f"k_{opname}",
            ["const u8 * grad", "const u8 * xp", "u8 * dst", "u32 type",
             "u32 ne0", "u32 ne1", "u32 ne2", "u32 ne3",
             "u64 g_nb0", "u64 g_nb1", "u64 g_nb2", "u64 g_nb3",
             "u64 x_nb0", "u64 x_nb1", "u64 x_nb2", "u64 x_nb3",
             "u64 d_nb0", "u64 d_nb1", "u64 d_nb2", "u64 d_nb3"], f"""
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
    float gv = load_float_type(grad, go, type);
    float xv = load_float_type(xp, xo, type);
    float s = 1.0f / (1.0f + expf(-xv));
    float x = xv;
    float dy = gv;
    float y = {expr};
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
    float rrms = 1.0f / sqrtf(mean_eps);
    float scale_x = (float) (-sxdz) / sum_eps;
    for (u32 i = lane; i < ne0; i += 32u) {
        dx[i] = (dz[i] + xp[i] * scale_x) * rrms;
    }
"""))

    # GROUP_NORM F32: one workgroup per (group, i3)
    out.append(emit_kernel("k_group_norm_f32",
        ["const u8 * a", "u8 * dst",
         "u32 ne0", "u32 ne1", "u32 ne2", "u32 ne3",
         "u32 n_groups", "float eps",
         "u64 s_nb1", "u64 s_nb2", "u64 s_nb3",
         "u64 d_nb1", "u64 d_nb2", "u64 d_nb3"], """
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
    double sum = 0.0;
    for (u32 c = c0; c < c1; ++c) {
        const u8 * ac = a3 + (u64) c * s_nb2;
        for (u32 i1 = 0u; i1 < ne1; ++i1) {
            const float * rp = (const float *) (ac + (u64) i1 * s_nb1);
            for (u32 i0 = tid; i0 < ne0; i0 += 256u) sum += (double) rp[i0];
        }
    }
    double ws = warp_sum_f64_(sum, lane);
    if (lane == 0u) lds_double[wid] = ws;
    BARRIER();
    double tot_s = lds_double[0] + lds_double[1] + lds_double[2] + lds_double[3]
                 + lds_double[4] + lds_double[5] + lds_double[6] + lds_double[7];
    float mean = (float) (tot_s / (double) total_group);
    double sum2 = 0.0;
    for (u32 c = c0; c < c1; ++c) {
        const u8 * ac = a3 + (u64) c * s_nb2;
        for (u32 i1 = 0u; i1 < ne1; ++i1) {
            const float * rp = (const float *) (ac + (u64) i1 * s_nb1);
            for (u32 i0 = tid; i0 < ne0; i0 += 256u) {
                float v = rp[i0] - mean;
                sum2 += (double) v * (double) v;
            }
        }
    }
    double wv = warp_sum_f64_(sum2, lane);
    BARRIER();
    if (lane == 0u) lds_double[wid] = wv;
    BARRIER();
    double tot_v = lds_double[0] + lds_double[1] + lds_double[2] + lds_double[3]
                 + lds_double[4] + lds_double[5] + lds_double[6] + lds_double[7];
    float variance = (float) (tot_v / (double) total_group);
    float scale = 1.0f / sqrtf(variance + eps);
    for (u32 c = c0; c < c1; ++c) {
        const u8 * ac = a3 + (u64) c * s_nb2;
        u8 * dc = d3 + (u64) c * d_nb2;
        for (u32 i1 = 0u; i1 < ne1; ++i1) {
            const float * rp = (const float *) (ac + (u64) i1 * s_nb1);
            float * dp = (float *) (dc + (u64) i1 * d_nb1);
            for (u32 i0 = tid; i0 < ne0; i0 += 256u) dp[i0] = (rp[i0] - mean) * scale;
        }
    }
"""))

    # L2_NORM F32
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
    float scale = 1.0f / fmaxf_(norm, eps);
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

    # OUT_PROD per src0 type (F32 uses virtual 32-element blocks; others are quant blocks)
    for tname, _, blk, nbytes in QTYPE_META:
        body = f"""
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
    float acc = 0.0f;
    u32 BLKN = (i0 + (u32) {blk}u - 1u) / (u32) {blk}u;
    (void) BLKN;
    u32 bi = i0 / (u32) {blk}u;
    i32 jj = (i32) (i0 - bi * (u32) {blk}u);
    for (u32 i01 = 0; i01 < k; ++i01) {{
        u64 aoff = (u64) bi * (u64) {nbytes}u + (u64) i01 * a_nb1 + (u64) a2 * a_nb2 + (u64) a3 * a_nb3;
        float av = dq_{tname}(a + aoff, jj);
        u64 boff = (u64) i1 * b_nb0 + (u64) i01 * b_nb1 + (u64) i2 * b_nb2 + (u64) i3 * b_nb3;
        float bv = load_float_type(b, boff, btype);
        acc += av * bv;
    }}
    u64 coff = (u64) i0 * c_nb0 + (u64) i1 * c_nb1 + (u64) i2 * c_nb2 + (u64) i3 * c_nb3;
    *(float *) (c + coff) = acc;
"""
        out.append(emit_kernel(f"k_out_prod_{tname}",
            ["const u8 * a", "const u8 * b", "u8 * c",
             "u32 m", "u32 n", "u32 k", "u32 batch2", "u32 batch3",
             "u32 dps2", "u32 dps3", "u32 btype",
             "u64 a_nb1", "u64 a_nb2", "u64 a_nb3",
             "u64 b_nb0", "u64 b_nb1", "u64 b_nb2", "u64 b_nb3",
             "u64 c_nb0", "u64 c_nb1", "u64 c_nb2", "u64 c_nb3"], body))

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
    for (u32 row = 0; row < n; ++row) {
        float sum = 0.0f;
        for (u32 tt = 0; tt < row; ++tt) {
            sum += Ap[(u64) row * n + tt] * Xp[(u64) tt * k + col];
        }
        float diag = Ap[(u64) row * n + row];
        Xp[(u64) row * k + col] = (Bp[(u64) row * k + col] - sum) / diag;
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


def emit_conv_pool_kernels():
    out = []

    # CONV_TRANSPOSE_1D: kernel [K, Cout, Cin], input [L, Cin], output [L_out, Cout]
    out.append(emit_kernel("k_conv_transpose_1d",
        ["const u8 * kernel", "const u8 * src", "u8 * dst", "u32 ktype",
         "u32 L", "u32 K", "u32 cin", "u32 cout", "u32 lout",
         "i32 s0",
         "u64 k_nb0", "u64 k_nb1", "u64 k_nb2",
         "u64 s_nb0", "u64 s_nb1", "u64 d_nb1", "u32 esz"], """
    u64 idx = (u64) WG_X() * 256u + LID_X();
    u64 total = (u64) lout * cout;
    if (idx >= total) return;
    u32 o = (u32) (idx % lout);
    u32 oc = (u32) (idx / lout);
    i64 thi = (i64) o / (i64) s0;
    i64 tlo = 0;
    if ((i64) o >= (i64) K - 1) {
        tlo = ((i64) o - ((i64) K - 1) + (i64) s0 - 1) / (i64) s0;
    }
    if (tlo < 0) tlo = 0;
    if (thi > (i64) L - 1) thi = (i64) L - 1;
    float acc = 0.0f;
    for (i64 t = tlo; t <= thi; ++t) {
        i64 k = (i64) o - t * (i64) s0;
        if (k < 0 || k >= (i64) K) continue;
        for (u32 ic = 0; ic < cin; ++ic) {
            float kv = load_float_type(kernel, (u64) k * k_nb0 + (u64) oc * k_nb1 + (u64) ic * k_nb2, ktype);
            float sv = *(const float *) (src + (u64) (u32) t * s_nb0 + (u64) ic * s_nb1);
            acc += kv * sv;
        }
    }
    (void) esz;
    *(float *) (dst + (u64) o * 4u + (u64) oc * d_nb1) = acc;
"""))

    # CONV_TRANSPOSE_2D -> WMMA packers (50-70x faster on 256x256!)
    # A_f16[Cout, K_g=Cin*KH*KW], row=oc, col=(ic*KH+ky)*KW+kx
    out.append(emit_kernel("k_ct2d_direct_pack_a_f16",
        ["const u8 * w", "u8 * dst", "u32 w_is_f16", "u32 s", "u32 cout", "u32 cin", "u32 k_stride",
         "u64 w_nb0", "u64 w_nb1", "u64 w_nb2", "u64 w_nb3"], r"""
    const u32 ci = WG_X() * 256u + LID_X();
    const u32 row = WG_Y();
    if (ci >= k_stride || row >= cout * s * s) return;
    const u32 co = row / (s * s);
    const u32 ph = row % (s * s);
    const u32 py = ph / s;
    const u32 px = ph % s;
    f16 val = (f16)0.0f;
    if (ci < cin) {
        const u8 * wp = w + (u64)px * w_nb0 + (u64)py * w_nb1 + (u64)co * w_nb2 + (u64)ci * w_nb3;
        val = w_is_f16 ? *(const f16 *)wp : (f16)(*(const float *)wp);
    }
    ((f16 *)dst)[(u64)row * k_stride + ci] = val;
"""))
    out.append(emit_kernel("k_ct2d_direct_pack_b_f16",
        ["const u8 * x", "u8 * dst", "u32 sw", "u32 sh", "u32 cin", "u32 k_stride", "u32 nb",
         "u64 x_nb0", "u64 x_nb1", "u64 x_nb2", "u64 x_nb3"], r"""
    const u32 m = sw * sh;
    const u64 gid = (u64)WG_X() * 256u + LID_X();
    const u64 total = (u64)m * k_stride;
    if (gid >= total) return;
    const u32 ci = (u32)(gid % k_stride);
    const u32 pos = (u32)(gid / k_stride);
    f16 val = (f16)0.0f;
    if (ci < cin) {
        const u32 sy = pos / sw;
        const u32 sx = pos % sw;
        val = (f16)(*(const float *)(x + (u64)sx * x_nb0 + (u64)sy * x_nb1 + (u64)ci * x_nb2 + (u64)nb * x_nb3));
    }
    ((f16 *)dst)[(u64)pos * k_stride + ci] = val;
"""))
    out.append(emit_kernel("k_ct2d_direct_scatter_f32",
        ["const float * tmp", "float * dst", "u32 sw", "u32 sh", "u32 s", "u32 cout"], r"""
    const u32 ow = sw * s, oh = sh * s;
    const u64 total = (u64)ow * oh * cout;
    const u64 gid = (u64)WG_X() * 256u + LID_X();
    if (gid >= total) return;
    const u32 ox = (u32)(gid % ow);
    u64 t = gid / ow;
    const u32 oy = (u32)(t % oh);
    const u32 co = (u32)(t / oh);
    const u32 sx = ox / s, px = ox % s;
    const u32 sy = oy / s, py = oy % s;
    const u32 row = (co * s + py) * s + px;
    const u32 pos = sy * sw + sx;
    dst[gid] = tmp[(u64)pos * (cout * s * s) + row];
"""))
    out.append(emit_kernel("k_ct2d_pack_a_f16",
        ["const u8 * ker", "u8 * dst", "u32 ktype", "u32 kw", "u32 kh", "u32 cout", "u32 cin", "u32 k_stride",
         "u64 k_nb0", "u64 k_nb1", "u64 k_nb2", "u64 k_nb3"], r"""
    const u32 col = WG_X() * 256u + LID_X();
    const u32 oc  = WG_Y();
    const u32 K_g = cin * kh * kw;
    if (oc >= cout || col >= k_stride) return;
    f16 v = (f16) 0.0f;
    if (col < K_g) {
        u32 k_hw = kh * kw;
        u32 ic = col / k_hw;
        u32 rem = col - ic * k_hw;
        u32 ky = rem / kw;
        u32 kx = rem - ky * kw;
        const u8 * ptr = ker + (u64)kx * k_nb0 + (u64)ky * k_nb1 + (u64)oc * k_nb2 + (u64)ic * k_nb3;
        float fv = (ktype == 0u) ? *(const float *)ptr : fp16_to_f32(*(const u16 *)ptr);
        v = (f16) fv;
    }
    ((f16 *)(dst + (u64)oc * k_stride * 2u))[col] = v;
"""))
    # B_f16[mc, K_g=Cin*KH*KW] (32x32 LDS-tiled coalesced along SW/OW!)
    out.append(emit_kernel("k_ct2d_im2col_f16_pad",
        ["const u8 * src", "u8 * dst",
         "u32 sw", "u32 sh", "u32 cin", "u32 kw", "u32 kh", "u32 stride",
         "u32 ow", "u32 oh", "u32 k_pad", "u32 m0", "u32 mc", "u32 nb",
         "u64 s_nb0", "u64 s_nb1", "u64 s_nb2", "u64 s_nb3", "u64 d_nb1"], r"""
    __attribute__((address_space(3), aligned(16))) static f16 lds_t[32 * 33];
    const u32 tid = LID_X();
    const u32 lx = tid & 31u;
    const u32 ly = tid >> 5;
    const u32 k_base = WG_X() * 32u;
    const u32 ml_base = WG_Y() * 32u;
    const u32 k_hw = kh * kw;
    const u32 K_g = cin * k_hw;
    const u32 ml_r = ml_base + lx;
    const bool m_ok = ml_r < mc;
    u32 ox = 0u, oy = 0u;
    if (m_ok) {
        u32 mg = m0 + ml_r;
        oy = mg / ow;
        ox = mg - oy * ow;
    }
    #pragma unroll
    for (u32 step = 0u; step < 32u; step += 8u) {
        u32 kr = ly + step;
        u32 col = k_base + kr;
        f16 val = (f16) 0.0f;
        if (m_ok && col < K_g) {
            u32 ic = col / k_hw;
            u32 rem = col - ic * k_hw;
            u32 ky = rem / kw;
            u32 kx = rem - ky * kw;
            if (oy >= ky && ox >= kx) {
                u32 dy = oy - ky, dx = ox - kx;
                if (stride == 1u) {
                    if (dy < sh && dx < sw) {
                        val = (f16)(*(const float *)(src + (u64)dx * s_nb0 + (u64)dy * s_nb1 + (u64)ic * s_nb2 + (u64)nb * s_nb3));
                    }
                } else if ((dy % stride) == 0u && (dx % stride) == 0u) {
                    u32 iy = dy / stride, ix = dx / stride;
                    if (iy < sh && ix < sw) {
                        val = (f16)(*(const float *)(src + (u64)ix * s_nb0 + (u64)iy * s_nb1 + (u64)ic * s_nb2 + (u64)nb * s_nb3));
                    }
                }
            }
        }
        lds_t[kr * 33u + lx] = val;
    }
    BARRIER();
    const u32 kw_out = k_base + lx;
    if (kw_out < k_pad) {
        #pragma unroll
        for (u32 step = 0u; step < 32u; step += 8u) {
            u32 ml_w = ml_base + ly + step;
            if (ml_w < mc) {
                ((f16 *)(dst + (u64)ml_w * d_nb1))[kw_out] = lds_t[lx * 33u + (ly + step)];
            }
        }
    }
"""))

    # CONV_TRANSPOSE_2D: kernel [KW,KH,Cout,Cin], input [SW,SH,Cin,N], output [OW,OH,Cout,N]
    out.append(emit_kernel("k_conv_transpose_2d",
        ["const u8 * kernel", "const u8 * src", "u8 * dst", "u32 ktype",
         "u32 ow", "u32 oh", "u32 cout", "u32 nbatch",
         "u32 sw", "u32 sh", "u32 cin", "u32 kw", "u32 kh", "i32 stride",
         "u64 k_nb0", "u64 k_nb1", "u64 k_nb2", "u64 k_nb3",
         "u64 s_nb0", "u64 s_nb1", "u64 s_nb2", "u64 s_nb3",
         "u64 d_nb0", "u64 d_nb1", "u64 d_nb2", "u64 d_nb3"], """
    u64 idx = (u64) WG_X() * 256u + LID_X();
    u64 total = (u64) ow * oh * cout * nbatch;
    if (idx >= total) return;
    u64 t = idx;
    u32 i0 = (u32) (t % ow); t /= ow;
    u32 i1 = (u32) (t % oh); t /= oh;
    u32 i2 = (u32) (t % cout); t /= cout;
    u32 i3 = (u32) t;
    float acc = 0.0f;
    for (u32 ky = 0; ky < kh; ++ky) {
        i64 num = (i64) i1 - (i64) ky;
        if (num < 0 || (num % stride) != 0) continue;
        i64 iy = num / stride;
        if (iy < 0 || iy >= (i64) sh) continue;
        for (u32 kx = 0; kx < kw; ++kx) {
            i64 numx = (i64) i0 - (i64) kx;
            if (numx < 0 || (numx % stride) != 0) continue;
            i64 ix = numx / stride;
            if (ix < 0 || ix >= (i64) sw) continue;
            for (u32 ic = 0; ic < cin; ++ic) {
                float kv = load_float_type(kernel, (u64) kx * k_nb0 + (u64) ky * k_nb1 + (u64) i2 * k_nb2 + (u64) ic * k_nb3, ktype);
                float sv = *(const float *) (src + (u64) (u32) ix * s_nb0 + (u64) (u32) iy * s_nb1 + (u64) ic * s_nb2 + (u64) i3 * s_nb3);
                acc += kv * sv;
            }
        }
    }
    u64 doff = (u64) i0 * d_nb0 + (u64) i1 * d_nb1 + (u64) i2 * d_nb2 + (u64) i3 * d_nb3;
    *(float *) (dst + doff) = acc;
"""))

    # COL2IM_1D: cols [K*OC, T_in] -> signal [T_out, OC]
    out.append(emit_kernel("k_col2im_1d",
        ["const u8 * src", "u8 * dst", "u32 type",
         "u32 k_oc", "u32 tin", "u32 tout", "u32 oc", "u32 K",
         "i32 s0", "i32 p0",
         "u64 s_nb0", "u64 s_nb1"], """
    u64 idx = (u64) WG_X() * 256u + LID_X();
    u64 total = (u64) tout * oc;
    if (idx >= total) return;
    u32 t_out = (u32) (idx % tout);
    u32 o = (u32) (idx / tout);
    i64 t_abs = (i64) t_out + (i64) p0;
    i64 tmin = (t_abs - (i64) K + 1 + (i64) s0 - 1) / (i64) s0;
    if (tmin < 0) tmin = 0;
    i64 tmax = t_abs / (i64) s0;
    if (tmax >= (i64) tin) tmax = (i64) tin - 1;
    float sum = 0.0f;
    for (i64 ti = tmin; ti <= tmax; ++ti) {
        i64 kk = t_abs - ti * (i64) s0;
        if (kk < 0 || kk >= (i64) K) continue;
        u64 col = (u64) o * K + (u64) kk;
        float v = load_float_type(src, (u64) col * s_nb0 + (u64) (u32) ti * s_nb1, type);
        sum += v;
    }
    u64 esz = (type == 0u) ? 4u : ((type == 4u) ? 1u : 2u);
    store_float_type(dst, ((u64) t_out + (u64) o * (u64) tout) * esz, type, sum);
"""))

    # IM2COL (1D and 2D)
    out.append(emit_kernel("k_im2col_generic",
        ["const u8 * src", "u8 * dst", "u32 stype", "u32 dtype", "u32 is_2d",
         "u32 KW", "u32 KH", "u32 IC", "u32 IW", "u32 IH",
         "i32 s0", "i32 s1", "i32 p0", "i32 p1", "i32 d0", "i32 d1",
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
    u32 kw_i = i0 % KW;
    u32 rem = i0 / KW;
    u32 kh_i = 0;
    u32 ic_i = rem;
    if (is_2d) { kh_i = rem % KH; ic_i = rem / KH; }
    u32 in_b = is_2d ? i3 : i2;
    i64 iiw = (i64) i1 * (i64) s0 + (i64) kw_i * (i64) d0 - (i64) p0;
    i64 iih = 0;
    if (is_2d) iih = (i64) i2 * (i64) s1 + (i64) kh_i * (i64) d1 - (i64) p1;
    bool valid = (iiw >= 0 && iiw < (i64) IW) && (!is_2d || (iih >= 0 && iih < (i64) IH));
    float v = 0.0f;
    if (valid) {
        u64 soff;
        if (is_2d) {
            soff = (u64) iiw * s_nb0 + (u64) iih * s_nb1 + (u64) ic_i * s_nb2 + (u64) in_b * s_nb3;
        } else {
            soff = (u64) iiw * s_nb0 + (u64) ic_i * s_nb1 + (u64) in_b * s_nb2;
        }
        v = load_float_type(src, soff, stype);
    }
    u64 doff = (u64) i0 * d_nb0 + (u64) i1 * d_nb1 + (u64) i2 * d_nb2 + (u64) i3 * d_nb3;
    store_float_type(dst, doff, dtype, v);
"""))

    # IM2COL_3D
    out.append(emit_kernel("k_im2col_3d_generic",
        ["const u8 * src", "u8 * dst", "u32 stype", "u32 dtype",
         "u32 KW", "u32 KH", "u32 KD", "u32 IC", "u32 N",
         "u32 IW", "u32 IH", "u32 ID", "u32 OW", "u32 OH", "u32 OD",
         "i32 s0", "i32 s1", "i32 s2", "i32 p0", "i32 p1", "i32 p2",
         "i32 d0", "i32 d1", "i32 d2",
         "u64 s_nb0", "u64 s_nb1", "u64 s_nb2", "u64 s_nb3",
         "u64 d_nb0", "u64 d_nb1", "u64 d_nb2", "u64 d_nb3"], """
    u64 idx = (u64) WG_X() * 256u + LID_X();
    u64 total = (u64) (KW * KH * KD * IC) * OW * OH * OD * N;
    if (idx >= total) return;
    u64 ne0 = (u64) KW * KH * KD * IC;
    u64 t = idx;
    u32 i0 = (u32) (t % ne0); t /= ne0;
    u32 ow_i = (u32) (t % OW); t /= OW;
    u32 oh_i = (u32) (t % OH); t /= OH;
    u32 od_i = (u32) (t % OD); t /= OD;
    u32 in_b = (u32) t;
    u32 kw_i = i0 % KW;
    u32 rem = i0 / KW;
    u32 kh_i = rem % KH;
    rem /= KH;
    u32 kd_i = rem % KD;
    u32 ic_i = rem / KD;
    i64 iiw = (i64) ow_i * (i64) s0 + (i64) kw_i * (i64) d0 - (i64) p0;
    i64 iih = (i64) oh_i * (i64) s1 + (i64) kh_i * (i64) d1 - (i64) p1;
    i64 iid = (i64) od_i * (i64) s2 + (i64) kd_i * (i64) d2 - (i64) p2;
    bool valid = iiw >= 0 && iiw < (i64) IW && iih >= 0 && iih < (i64) IH && iid >= 0 && iid < (i64) ID;
    float v = 0.0f;
    if (valid) {
        u64 soff = (u64) iiw * s_nb0 + (u64) iih * s_nb1 + (u64) iid * s_nb2
                 + (u64) (in_b * IC + ic_i) * s_nb3;
        v = load_float_type(src, soff, stype);
    }
    u32 i3 = in_b * OD + od_i;
    u64 doff = (u64) i0 * d_nb0 + (u64) ow_i * d_nb1 + (u64) oh_i * d_nb2 + (u64) i3 * d_nb3;
    store_float_type(dst, doff, dtype, v);
"""))

    # CONV_2D direct
    out.append(emit_kernel("k_conv_2d_generic",
        ["const u8 * kernel", "const u8 * src", "u8 * dst", "u32 ktype",
         "u32 kw", "u32 kh", "u32 cin", "u32 cout",
         "u32 sne0", "u32 sne1",
         "i32 stride_x", "i32 stride_y", "i32 pad_x", "i32 pad_y", "i32 dil_x", "i32 dil_y",
         "u32 ne0", "u32 ne1", "u32 ne2", "u32 ne3",
         "u64 k_nb0", "u64 k_nb1", "u64 k_nb2", "u64 k_nb3",
         "u64 s_nb0", "u64 s_nb1", "u64 s_nb2", "u64 s_nb3",
         "u64 d_nb0", "u64 d_nb1", "u64 d_nb2", "u64 d_nb3"], """
    u64 idx = (u64) WG_X() * 256u + LID_X();
    u64 total = (u64) ne0 * ne1 * ne2 * ne3;
    if (idx >= total) return;
    u64 t = idx;
    u32 ow = (u32) (t % ne0); t /= ne0;
    u32 oh = (u32) (t % ne1); t /= ne1;
    u32 oc = (u32) (t % ne2); t /= ne2;
    u32 nb = (u32) t;
    float acc = 0.0f;
    for (u32 ic = 0; ic < cin; ++ic) {
        for (u32 ky = 0; ky < kh; ++ky) {
            i64 sy = (i64) oh * stride_y + (i64) ky * dil_y - pad_y;
            if (sy < 0 || sy >= (i64) sne1) continue;
            for (u32 kx = 0; kx < kw; ++kx) {
                i64 sx = (i64) ow * stride_x + (i64) kx * dil_x - pad_x;
                if (sx < 0 || sx >= (i64) sne0) continue;
                float kv = load_float_type(kernel, (u64) kx * k_nb0 + (u64) ky * k_nb1 + (u64) ic * k_nb2 + (u64) oc * k_nb3, ktype);
                float sv = *(const float *) (src + (u64) sx * s_nb0 + (u64) sy * s_nb1 + (u64) ic * s_nb2 + (u64) nb * s_nb3);
                acc += kv * sv;
            }
        }
    }
    u64 doff = (u64) ow * d_nb0 + (u64) oh * d_nb1 + (u64) oc * d_nb2 + (u64) nb * d_nb3;
    *(float *) (dst + doff) = acc;
"""))

    # CONV_2D depthwise direct
    out.append(emit_kernel("k_conv_2d_dw_generic",
        ["const u8 * kernel", "const u8 * src", "u8 * dst", "u32 ktype",
         "u32 sw", "u32 sh", "u32 kw", "u32 kh",
         "i32 stride_x", "i32 stride_y", "i32 pad_x", "i32 pad_y", "i32 dil_x", "i32 dil_y",
         "u32 ne0", "u32 ne1", "u32 ne2", "u32 ne3",
         "u64 k_nb0", "u64 k_nb1", "u64 k_nb2", "u64 k_nb3",
         "u64 s_nb0", "u64 s_nb1", "u64 s_nb2", "u64 s_nb3",
         "u64 d_nb0", "u64 d_nb1", "u64 d_nb2", "u64 d_nb3"], """
    u64 idx = (u64) WG_X() * 256u + LID_X();
    u64 total = (u64) ne0 * ne1 * ne2 * ne3;
    if (idx >= total) return;
    u64 t = idx;
    u32 ow = (u32) (t % ne0); t /= ne0;
    u32 oh = (u32) (t % ne1); t /= ne1;
    u32 ch = (u32) (t % ne2); t /= ne2;
    u32 nb = (u32) t;
    float acc = 0.0f;
    for (u32 ky = 0; ky < kh; ++ky) {
        i64 sy = (i64) oh * stride_y + (i64) ky * dil_y - pad_y;
        if (sy < 0 || sy >= (i64) sh) continue;
        for (u32 kx = 0; kx < kw; ++kx) {
            i64 sx = (i64) ow * stride_x + (i64) kx * dil_x - pad_x;
            if (sx < 0 || sx >= (i64) sw) continue;
            float kv = load_float_type(kernel, (u64) kx * k_nb0 + (u64) ky * k_nb1 + (u64) ch * k_nb3, ktype);
            float sv = *(const float *) (src + (u64) sx * s_nb0 + (u64) sy * s_nb1 + (u64) ch * s_nb2 + (u64) nb * s_nb3);
            acc += kv * sv;
        }
    }
    u64 doff = (u64) ow * d_nb0 + (u64) oh * d_nb1 + (u64) ch * d_nb2 + (u64) nb * d_nb3;
    *(float *) (dst + doff) = acc;
"""))

    # CONV_3D direct
    out.append(emit_kernel("k_conv_3d_generic",
        ["const u8 * kernel", "const u8 * src", "u8 * dst", "u32 ktype",
         "u32 IC", "u32 OC",
         "u32 kw", "u32 kh", "u32 kd",
         "u32 iw", "u32 ih", "u32 id",
         "i32 s0", "i32 s1", "i32 s2", "i32 p0", "i32 p1", "i32 p2",
         "i32 d0", "i32 d1", "i32 d2",
         "u32 ne0", "u32 ne1", "u32 ne2", "u32 ne3",
         "u64 k_nb0", "u64 k_nb1", "u64 k_nb2", "u64 k_nb3",
         "u64 s_nb0", "u64 s_nb1", "u64 s_nb2", "u64 s_nb3",
         "u64 d_nb0", "u64 d_nb1", "u64 d_nb2", "u64 d_nb3"], """
    u64 idx = (u64) WG_X() * 256u + LID_X();
    u64 total = (u64) ne0 * ne1 * ne2 * ne3;
    if (idx >= total) return;
    u64 t = idx;
    u32 ow = (u32) (t % ne0); t /= ne0;
    u32 oh = (u32) (t % ne1); t /= ne1;
    u32 od = (u32) (t % ne2); t /= ne2;
    u32 ocn = (u32) t;
    u32 nb = ocn / OC;
    u32 oc = ocn % OC;
    float acc = 0.0f;
    for (u32 ic = 0; ic < IC; ++ic) {
        for (u32 kz = 0; kz < kd; ++kz) {
            i64 sz = (i64) od * s2 + (i64) kz * d2 - p2;
            if (sz < 0 || sz >= (i64) id) continue;
            for (u32 ky = 0; ky < kh; ++ky) {
                i64 sy = (i64) oh * s1 + (i64) ky * d1 - p1;
                if (sy < 0 || sy >= (i64) ih) continue;
                for (u32 kx = 0; kx < kw; ++kx) {
                    i64 sx = (i64) ow * s0 + (i64) kx * d0 - p0;
                    if (sx < 0 || sx >= (i64) iw) continue;
                    float kv = load_float_type(kernel, (u64) kx * k_nb0 + (u64) ky * k_nb1 + (u64) kz * k_nb2 + (u64) (ic + IC * oc) * k_nb3, ktype);
                    float sv = *(const float *) (src + (u64) sx * s_nb0 + (u64) sy * s_nb1 + (u64) sz * s_nb2 + (u64) (ic + IC * nb) * s_nb3);
                    acc += kv * sv;
                }
            }
        }
    }
    u64 doff = (u64) ow * d_nb0 + (u64) oh * d_nb1 + (u64) od * d_nb2 + (u64) ocn * d_nb3;
    *(float *) (dst + doff) = acc;
"""))

    # POOL_1D
    out.append(emit_kernel("k_pool1d",
        ["const u8 * src", "u8 * dst", "u32 stype", "u32 pool_op",
         "u32 IW", "u32 OW", "u32 rows", "u32 sne1", "u32 sne2",
         "i32 k0", "i32 s0", "i32 p0",
         "u64 s_nb0", "u64 s_nb1", "u64 s_nb2", "u64 s_nb3",
         "u64 d_nb1", "u64 d_nb2", "u64 d_nb3"], """
    u64 idx = (u64) WG_X() * 256u + LID_X();
    u64 total = (u64) rows * OW;
    if (idx >= total) return;
    u32 ow = (u32) (idx % OW);
    u32 row = (u32) (idx / OW);
    u32 i1 = row % sne1;
    u32 t = row / sne1;
    u32 i2 = t % sne2;
    u32 i3 = t / sne2;
    const u8 * sp = src + (u64) i1 * s_nb1 + (u64) i2 * s_nb2 + (u64) i3 * s_nb3;
    float res = (pool_op == 0u) ? -3.402823466e+38f : 0.0f;
    int count = 0;
    int base = (int) ow * s0 - p0;
    for (int ki = 0; ki < k0; ++ki) {
        int j = base + ki;
        if (j < 0 || j >= (int) IW) continue;
        float v = load_float_type(sp, (u64) j * s_nb0, stype);
        if (pool_op == 0u) { if (v > res) res = v; }
        else res += v;
        ++count;
    }
    if (pool_op == 1u) res = (count > 0) ? (res / (float) count) : 0.0f;
    u64 doff = (u64) ow * 4u + (u64) i1 * d_nb1 + (u64) i2 * d_nb2 + (u64) i3 * d_nb3;
    *(float *) (dst + doff) = res;
"""))

    # POOL_2D
    out.append(emit_kernel("k_pool2d",
        ["const u8 * src", "u8 * dst", "u32 stype", "u32 pool_op",
         "u32 IW", "u32 IH", "u32 OW", "u32 OH", "u32 sne2", "u32 sne3",
         "i32 k0", "i32 k1", "i32 s0", "i32 s1", "i32 p0", "i32 p1",
         "u64 s_nb0", "u64 s_nb1", "u64 s_nb2", "u64 s_nb3"], """
    u64 idx = (u64) WG_X() * 256u + LID_X();
    u64 plane = (u64) OW * OH;
    u64 total = plane * sne2 * sne3;
    if (idx >= total) return;
    u32 ox = (u32) (idx % OW);
    u64 t = idx / OW;
    u32 oy = (u32) (t % OH);
    t /= OH;
    u32 i2 = (u32) (t % sne2);
    u32 i3 = (u32) (t / sne2);
    const u8 * base_ptr = src + (u64) i2 * s_nb2 + (u64) i3 * s_nb3;
    float res = (pool_op == 0u) ? -3.402823466e+38f : 0.0f;
    int ix0 = -p0 + (int) ox * s0;
    int iy0 = -p1 + (int) oy * s1;
    for (int ky = 0; ky < k1; ++ky) {
        int iy = iy0 + ky;
        if (iy < 0 || iy >= (int) IH) continue;
        const u8 * rowp = base_ptr + (u64) iy * s_nb1;
        for (int kx = 0; kx < k0; ++kx) {
            int ix = ix0 + kx;
            if (ix < 0 || ix >= (int) IW) continue;
            float v = load_float_type(rowp, (u64) ix * s_nb0, stype);
            if (pool_op == 0u) { if (v > res) res = v; }
            else res += v;
        }
    }
    if (pool_op == 1u) res /= (float) (k0 * k1);
    *(float *) (dst + idx * 4u) = res;
"""))

    # Fast IM2COL 2D (F32->F32 or F32->F16, 2D grid -> zero 64-bit divisions, coalesced writes!)
    # 32-OW x 64-K LDS-tiled IM2COL 2D: FULL 128B coalesced reads along IW + 256B f32x4 coalesced writes along K!
    # Staggers k_base across warps to avoid power-of-2 s_nb2 (4KB/64KB) L2/DRAM bank aliasing!
    out.append(emit_kernel("k_im2col_2d_tiled_f32",
        ["const u8 * src", "u8 * dst", "u32 dtype",
         "u32 KW", "u32 KH", "u32 IC", "u32 IW", "u32 IH",
         "i32 s0", "i32 s1", "i32 p0", "i32 p1", "i32 d0", "i32 d1",
         "u32 ne0", "u32 OW", "u32 OH", "u32 N",
         "u64 s_nb0", "u64 s_nb1", "u64 s_nb2", "u64 s_nb3",
         "u64 d_nb1", "u64 d_nb2", "u64 d_nb3"], r"""
    __attribute__((address_space(3), aligned(16))) static float lds_t[32 * 68];
    const u32 tid = LID_X();
    const u32 lx = tid & 31u;
    const u32 ly = tid >> 5;  // 0..7 (8 warps)
    const u32 k_base = WG_X() * 64u;
    const u32 ow_base = WG_Y() * 32u;
    const u32 bz = WG_Z();
    const u32 oh = bz % OH;
    const u32 b = bz / OH;
    const u32 k_hw = KH * KW;
    const u32 ow_r = ow_base + lx;
    const bool ow_ok = ow_r < OW;
    const u8 * src_b = src + (u64) b * s_nb3;
    // Phase 1: 32 lanes read 32 contiguous IW pixels (128B FULL cache line!) for 64 K values (8 passes)
    #pragma unroll
    for (u32 step = 0u; step < 64u; step += 8u) {
        u32 kr = ly + step;
        u32 k = k_base + kr;
        float val = 0.0f;
        if (ow_ok && k < ne0) {
            u32 ic = k / k_hw;
            u32 rem = k - ic * k_hw;
            u32 ky = rem / KW;
            u32 kx = rem - ky * KW;
            i32 ih = (i32) oh * s1 + (i32) ky * d1 - p1;
            i32 iw = (i32) ow_r * s0 + (i32) kx * d0 - p0;
            if (ih >= 0 && ih < (i32) IH && iw >= 0 && iw < (i32) IW) {
                val = *(const float *)(src_b + (u64)(u32)iw * s_nb0 + (u64)(u32)ih * s_nb1 + (u64)ic * s_nb2);
            }
        }
        lds_t[lx * 68u + kr] = val;
    }
    BARRIER();
    // Phase 2: 16 lanes x 4 floats (f32x4 = 256B coalesced along K!) x 2 rows per warp x 8 warps = 32 rows!
    const u32 grp = tid >> 4;     // 0..15
    const u32 lane16 = tid & 15u; // 0..15 -> 4 floats each = 64 floats!
    const u32 k_off = k_base + lane16 * 4u;
    #pragma unroll
    for (u32 r = 0u; r < 2u; ++r) {
        u32 ow_l = grp + r * 16u;
        u32 ow_w = ow_base + ow_l;
        if (ow_w < OW) {
            u8 * dp = dst + (u64) ow_w * d_nb1 + (u64) oh * d_nb2 + (u64) b * d_nb3;
            const __attribute__((address_space(3))) float * lp = lds_t + ow_l * 68u + lane16 * 4u;
            if (dtype == 0u) {
                if (k_off + 4u <= ne0) {
                    *(u32x4_u *)(dp + (u64)k_off * 4u) = *(const __attribute__((address_space(3))) u32x4 *)lp;
                } else {
                    for (u32 j = 0u; j < 4u && k_off + j < ne0; ++j) ((float *)dp)[k_off + j] = lp[j];
                }
            } else {
                if (k_off + 4u <= ne0) {
                    u32 p0_ = pack_f16x2_(lp[0], lp[1]), p1_ = pack_f16x2_(lp[2], lp[3]);
                    *(u32_u *)(dp + (u64)k_off * 2u) = p0_;
                    *(u32_u *)(dp + (u64)(k_off + 2u) * 2u) = p1_;
                } else {
                    for (u32 j = 0u; j < 4u && k_off + j < ne0; ++j) ((u16 *)dp)[k_off + j] = f32_to_fp16(lp[j]);
                }
            }
        }
    }
"""))

    # Direct chunked 2D IM2COL -> padded F16 MALL scratch: 32-M x 64-K (FULL 128B coalesced reads + 128B u64 writes!)
    out.append(emit_kernel("k_im2col_2d_f16_pad",
        ["const u8 * src", "u8 * dst",
         "u32 IC", "u32 KW", "u32 KH", "u32 IW", "u32 IH",
         "i32 s0", "i32 s1", "i32 p0", "i32 p1", "i32 d0", "i32 d1",
         "u32 OW", "u32 OH", "u32 K", "u32 k_pad", "u32 m0", "u32 mc", "u32 n_batch",
         "u64 s_nb0", "u64 s_nb1", "u64 s_nb2", "u64 s_nb3", "u64 d_nb1"], r"""
    __attribute__((address_space(3), aligned(16))) static f16 lds_t[32 * 72];
    const u32 tid = LID_X();
    const u32 lx = tid & 31u;
    const u32 ly = tid >> 5;
    const u32 k_base = WG_X() * 64u;
    const u32 ml_base = WG_Y() * 32u;
    const u32 k_hw = KH * KW;
    const u32 ml_r = ml_base + lx;
    const bool m_ok = ml_r < mc;
    u32 ow_r = 0u, oh_r = 0u;
    if (m_ok) {
        u32 mg = m0 + ml_r;
        oh_r = mg / OW;
        ow_r = mg - oh_r * OW;
    }
    const u8 * src_b = src + (u64) n_batch * s_nb3;
    #pragma unroll
    for (u32 step = 0u; step < 64u; step += 8u) {
        u32 kr = ly + step;
        u32 k = k_base + kr;
        f16 val = (f16) 0.0f;
        if (m_ok && k < K) {
            u32 ic = k / k_hw;
            u32 rem = k - ic * k_hw;
            u32 ky = rem / KW;
            u32 kx = rem - ky * KW;
            i32 ih = (i32) oh_r * s1 + (i32) ky * d1 - p1;
            i32 iw = (i32) ow_r * s0 + (i32) kx * d0 - p0;
            if (ih >= 0 && ih < (i32) IH && iw >= 0 && iw < (i32) IW) {
                val = (f16)(*(const float *)(src_b + (u64)(u32)iw * s_nb0 + (u64)(u32)ih * s_nb1 + (u64)ic * s_nb2));
            }
        }
        lds_t[lx * 72u + kr] = val;
    }
    BARRIER();
    const u32 grp = tid >> 4;
    const u32 lane16 = tid & 15u;
    const u32 k_off = k_base + lane16 * 4u;
    if (k_off < k_pad) {
        #pragma unroll
        for (u32 r = 0u; r < 2u; ++r) {
            u32 ml_l = grp + r * 16u;
            u32 ml_w = ml_base + ml_l;
            if (ml_w < mc) {
                const __attribute__((address_space(3))) u64 * lp = (const __attribute__((address_space(3))) u64 *)(lds_t + ml_l * 72u + lane16 * 4u);
                *(u64 *)(dst + (u64)ml_w * d_nb1 + (u64)k_off * 2u) = *lp;
            }
        }
    }
"""))

    # Chunked 3D IM2COL -> padded F16 MALL scratch: 32-M x 64-K (FULL 128B coalesced reads + 128B u64 writes!)
    out.append(emit_kernel("k_im2col_3d_f16_pad",
        ["const u8 * src", "u8 * dst",
         "u32 IC", "u32 KW", "u32 KH", "u32 KD", "u32 IW", "u32 IH", "u32 ID",
         "i32 s0", "i32 s1", "i32 s2", "i32 p0", "i32 p1", "i32 p2", "i32 d0", "i32 d1", "i32 d2",
         "u32 OW", "u32 OH", "u32 OD", "u32 K", "u32 k_pad", "u32 m0", "u32 mc", "u32 n_batch",
         "u64 s_nb0", "u64 s_nb1", "u64 s_nb2", "u64 s_nb3", "u64 d_nb1"], r"""
    __attribute__((address_space(3), aligned(16))) static f16 lds_t[32 * 72];
    const u32 tid = LID_X();
    const u32 lx = tid & 31u;
    const u32 ly = tid >> 5;
    const u32 k_base = WG_X() * 64u;
    const u32 ml_base = WG_Y() * 32u;
    const u32 k_hw = KH * KW;
    const u32 k_dhw = KD * k_hw;
    const u32 ow_oh = OW * OH;
    const u32 ml_r = ml_base + lx;
    const bool m_ok = ml_r < mc;
    u32 ow_r = 0u, oh_r = 0u, od_r = 0u;
    if (m_ok) {
        u32 mg = m0 + ml_r;
        od_r = mg / ow_oh;
        u32 rem = mg - od_r * ow_oh;
        oh_r = rem / OW;
        ow_r = rem - oh_r * OW;
    }
    #pragma unroll
    for (u32 step = 0u; step < 64u; step += 8u) {
        u32 kr = ly + step;
        u32 k = k_base + kr;
        f16 val = (f16) 0.0f;
        if (m_ok && k < K) {
            u32 ic = k / k_dhw;
            u32 rem = k - ic * k_dhw;
            u32 kd = rem / k_hw;
            u32 rem2 = rem - kd * k_hw;
            u32 kh = rem2 / KW;
            u32 kw = rem2 - kh * KW;
            i32 id = (i32) od_r * s2 + (i32) kd * d2 - p2;
            i32 ih = (i32) oh_r * s1 + (i32) kh * d1 - p1;
            i32 iw = (i32) ow_r * s0 + (i32) kw * d0 - p0;
            if (id >= 0 && id < (i32) ID && ih >= 0 && ih < (i32) IH && iw >= 0 && iw < (i32) IW) {
                u32 c3 = n_batch * IC + ic;
                val = (f16)(*(const float *)(src + (u64)(u32)iw * s_nb0 + (u64)(u32)ih * s_nb1 + (u64)(u32)id * s_nb2 + (u64)c3 * s_nb3));
            }
        }
        lds_t[lx * 72u + kr] = val;
    }
    BARRIER();
    const u32 grp = tid >> 4;
    const u32 lane16 = tid & 15u;
    const u32 k_off = k_base + lane16 * 4u;
    if (k_off < k_pad) {
        #pragma unroll
        for (u32 r = 0u; r < 2u; ++r) {
            u32 ml_l = grp + r * 16u;
            u32 ml_w = ml_base + ml_l;
            if (ml_w < mc) {
                const __attribute__((address_space(3))) u64 * lp = (const __attribute__((address_space(3))) u64 *)(lds_t + ml_l * 72u + lane16 * 4u);
                *(u64 *)(dst + (u64)ml_w * d_nb1 + (u64)k_off * 2u) = *lp;
            }
        }
    }
"""))

    # General input-side MALL-chunked CONV_TRANSPOSE_2D kernels: 32-X x 64-C coalesced pack + CONTIGUOUS-ix gather!
    out.append(emit_kernel("k_ct2d_in_pack_a_f16",
        ["const u8 * ker", "u8 * a_f16", "u32 ktype", "u32 kw", "u32 kh", "u32 cout", "u32 cin", "u32 k_stride",
         "u64 k_nb0", "u64 k_nb1", "u64 k_nb2", "u64 k_nb3"], r"""
    const u32 row = WG_Y();
    const u32 ci = WG_X() * 256u + LID_X();
    if (ci >= k_stride) return;
    f16 val = (f16) 0.0f;
    if (ci < cin) {
        u32 kx = row % kw;
        u32 t = row / kw;
        u32 ky = t % kh;
        u32 co = t / kh;
        const u8 * p = ker + (u64)kx * k_nb0 + (u64)ky * k_nb1 + (u64)co * k_nb2 + (u64)ci * k_nb3;
        val = (ktype == 1u) ? *(const f16 *)p : (f16)(*(const float *)p);
    }
    ((f16 *)(a_f16 + (u64)row * (u64)k_stride * 2u))[ci] = val;
"""))
    out.append(emit_kernel("k_ct2d_in_pack_b_f16",
        ["const u8 * src", "u8 * b_f16", "u32 sw", "u32 sh", "u32 cin", "u32 k_stride", "u32 iy0", "u32 iy_cnt", "u32 nb",
         "u64 s_nb0", "u64 s_nb1", "u64 s_nb2", "u64 s_nb3"], r"""
    // 32-X x 64-C LDS transpose: FULL 128B coalesced reads along sw, 128B coalesced u64 writes along cin!
    __attribute__((address_space(3), aligned(16))) static f16 lds_t[32 * 72];
    const u32 tid = LID_X();
    const u32 lx = tid & 31u;
    const u32 ly = tid >> 5;
    const u32 c_base = WG_X() * 64u;
    const u32 ix_base = WG_Y() * 32u;
    const u32 iy_loc = WG_Z();
    if (iy_loc >= iy_cnt) return;
    const u32 iy = iy0 + iy_loc;
    const u32 ix_r = ix_base + lx;
    const bool x_ok = (ix_r < sw && iy < sh);
    const u8 * sb = src + (u64)nb * s_nb3 + (u64)iy * s_nb1;
    #pragma unroll
    for (u32 step = 0u; step < 64u; step += 8u) {
        u32 cr = ly + step;
        u32 ci = c_base + cr;
        f16 val = (f16) 0.0f;
        if (x_ok && ci < cin) {
            val = (f16)(*(const float *)(sb + (u64)ix_r * s_nb0 + (u64)ci * s_nb2));
        }
        lds_t[lx * 72u + cr] = val;
    }
    BARRIER();
    const u32 grp = tid >> 4;
    const u32 lane16 = tid & 15u;
    const u32 c_off = c_base + lane16 * 4u;
    if (c_off < k_stride) {
        #pragma unroll
        for (u32 r = 0u; r < 2u; ++r) {
            u32 ix_l = grp + r * 16u;
            u32 ix_w = ix_base + ix_l;
            if (ix_w < sw) {
                const u64 m_idx = (u64)iy_loc * sw + ix_w;
                const __attribute__((address_space(3))) u64 * lp = (const __attribute__((address_space(3))) u64 *)(lds_t + ix_l * 72u + lane16 * 4u);
                *(u64 *)(b_f16 + m_idx * (u64)k_stride * 2u + (u64)c_off * 2u) = *lp;
            }
        }
    }
"""))
    out.append(emit_kernel("k_ct2d_in_gather_f32",
        ["const float * tmp_c", "float * dst",
         "u32 sw", "u32 sh", "u32 ow", "u32 oh", "u32 kw", "u32 kh", "u32 cout", "u32 stride",
         "u32 oy0", "u32 oy_cnt", "u32 iy0", "u32 iy_cnt"], r"""
    // tmp_c layout is [ix, iy_l, n_idx] (CONTIGUOUS along ix -> 100% coalesced 128B reads!)
    const u32 ox = WG_X() * 256u + LID_X();
    if (ox >= ow) return;
    const u32 oy_loc = WG_Y();
    if (oy_loc >= oy_cnt) return;
    const u32 oy = oy0 + oy_loc;
    const u32 co = WG_Z();
    if (co >= cout) return;
    const u64 m_dir = (u64)iy_cnt * sw;
    float acc = 0.0f;
    for (u32 ky = 0u; ky < kh; ++ky) {
        if (oy < ky) continue;
        u32 dy = oy - ky;
        if (stride > 1u && (dy % stride) != 0u) continue;
        u32 iy = (stride == 1u) ? dy : (dy / stride);
        if (iy < iy0 || iy >= iy0 + iy_cnt || iy >= sh) continue;
        u64 row_off = (u64)(iy - iy0) * sw;
        u32 base_n = (co * kh + ky) * kw;
        for (u32 kx = 0u; kx < kw; ++kx) {
            if (ox < kx) continue;
            u32 dx = ox - kx;
            if (stride > 1u && (dx % stride) != 0u) continue;
            u32 ix = (stride == 1u) ? dx : (dx / stride);
            if (ix >= sw) continue;
            acc += tmp_c[(u64)(base_n + kx) * m_dir + row_off + ix];
        }
    }
    dst[((u64)co * oh + oy) * ow + ox] = acc;
"""))

    # Tiled LDS CONV_TRANSPOSE_1D: tiles 32 Cout x 32 input positions with 32x Cin LDS reuse (15-40x faster!)
    out.append(emit_kernel("k_conv_transpose_1d_tiled",
        ["const u8 * kernel", "const u8 * src", "u8 * dst", "u32 ktype",
         "u32 L", "u32 K", "u32 cin", "u32 cout", "u32 lout", "u32 s0",
         "u64 k_nb0", "u64 k_nb1", "u64 k_nb2",
         "u64 s_nb0", "u64 s_nb1", "u64 d_nb1"], r"""
    __attribute__((address_space(3), aligned(16))) static float lds_x[32 * 33];
    __attribute__((address_space(3), aligned(16))) static float lds_k[32 * 33];
    const u32 tid = LID_X();
    const u32 tx = tid & 15u;   // 16 output time steps (or 16 cout)
    const u32 ty = tid >> 4;    // 16 cout (256 threads = 16x16, each thread computes 2x2 = 32x32 tile!)
    const u32 o_base = WG_X() * 32u;
    const u32 oc_base = WG_Y() * 32u;
    const u32 r_phase = WG_Z();  // phase r in 0..s0-1
    // Output positions handled by this WG: o = (t_base + dt) * s0 + r_phase for dt in 0..31
    // Wait: simpler & exact for arbitrary K, s0: WG handles 32 contiguous t_out blocks at fixed phase r_phase!
    const u32 t_base = WG_X() * 32u;
    float a00 = 0.0f, a01 = 0.0f, a10 = 0.0f, a11 = 0.0f;
    const u32 p_max = (K > r_phase) ? ((K - 1u - r_phase) / s0 + 1u) : 0u;
    const u32 lx = tid & 31u;
    const u32 ly = tid >> 5;
    for (u32 p = 0u; p < p_max; ++p) {
        const u32 kp = p * s0 + r_phase;
        for (u32 ic0 = 0u; ic0 < cin; ic0 += 32u) {
            // Stage X[ic, t - p] coalesced along t (lx = dt in 0..31)
            #pragma unroll
            for (u32 st = 0u; st < 32u; st += 8u) {
                u32 il = ly + st;
                u32 ic = ic0 + il;
                i32 ts = (i32)(t_base + lx) - (i32)p;
                float xv = 0.0f;
                if (ic < cin && ts >= 0 && ts < (i32) L) {
                    xv = *(const float *)(src + (u64)(u32)ts * s_nb0 + (u64)ic * s_nb1);
                }
                lds_x[il * 33u + lx] = xv;
            }
            // Stage K[kp, oc, ic] coalesced along oc (lx = doc in 0..31)
            #pragma unroll
            for (u32 st = 0u; st < 32u; st += 8u) {
                u32 il = ly + st;
                u32 ic = ic0 + il;
                u32 oc = oc_base + lx;
                float kv = 0.0f;
                if (ic < cin && oc < cout) {
                    const u8 * ptr = kernel + (u64)kp * k_nb0 + (u64)oc * k_nb1 + (u64)ic * k_nb2;
                    kv = (ktype == 0u) ? *(const float *)ptr : fp16_to_f32(*(const u16 *)ptr);
                }
                lds_k[il * 33u + lx] = kv;
            }
            BARRIER();
            #pragma unroll
            for (u32 kk = 0u; kk < 32u; ++kk) {
                float x0 = lds_x[kk * 33u + tx];
                float x1 = lds_x[kk * 33u + tx + 16u];
                float k0 = lds_k[kk * 33u + ty];
                float k1 = lds_k[kk * 33u + ty + 16u];
                a00 += k0 * x0; a01 += k0 * x1;
                a10 += k1 * x0; a11 += k1 * x1;
            }
            BARRIER();
        }
    }
    const u32 o0 = (t_base + tx) * s0 + r_phase;
    const u32 o1 = (t_base + tx + 16u) * s0 + r_phase;
    const u32 oc0 = oc_base + ty;
    const u32 oc1 = oc_base + ty + 16u;
    if (oc0 < cout) {
        if (o0 < lout) *(float *)(dst + (u64)o0 * 4u + (u64)oc0 * d_nb1) = a00;
        if (o1 < lout) *(float *)(dst + (u64)o1 * 4u + (u64)oc0 * d_nb1) = a01;
    }
    if (oc1 < cout) {
        if (o0 < lout) *(float *)(dst + (u64)o0 * 4u + (u64)oc1 * d_nb1) = a10;
        if (o1 < lout) *(float *)(dst + (u64)o1 * 4u + (u64)oc1 * d_nb1) = a11;
    }
"""))
    out.append(emit_kernel("k_im2col_2d_f32",
        ["const u8 * src", "u8 * dst", "u32 dst_f16",
         "u32 KW", "u32 KH", "u32 IC", "u32 IW", "u32 IH",
         "i32 s0", "i32 s1", "i32 p0", "i32 p1", "i32 d0", "i32 d1",
         "u32 ne0", "u32 OW", "u32 OH", "u32 N",
         "u64 s_nb0", "u64 s_nb1", "u64 s_nb2", "u64 s_nb3",
         "u64 d_nb1", "u64 d_nb2", "u64 d_nb3"], """
    const u32 i0 = WG_X() * 256u + LID_X();
    const u32 row = WG_Y();
    if (i0 >= ne0) return;
    const u32 ow = row % OW;
    const u32 rt = row / OW;
    const u32 oh = rt % OH;
    const u32 nb = rt / OH;
    if (nb >= N) return;
    const u32 kw_i = i0 % KW;
    const u32 rem = i0 / KW;
    const u32 kh_i = rem % KH;
    const u32 ic_i = rem / KH;
    const i32 iiw = (i32) ow * s0 + (i32) kw_i * d0 - p0;
    const i32 iih = (i32) oh * s1 + (i32) kh_i * d1 - p1;
    float v = 0.0f;
    if (iiw >= 0 && iiw < (i32) IW && iih >= 0 && iih < (i32) IH) {
        u64 soff = (u64) iiw * s_nb0 + (u64) iih * s_nb1 + (u64) ic_i * s_nb2 + (u64) nb * s_nb3;
        v = *(const float *) (src + soff);
    }
    u8 * drow = dst + (u64) ow * d_nb1 + (u64) oh * d_nb2 + (u64) nb * d_nb3;
    if (dst_f16) ((u16 *) drow)[i0] = f32_to_fp16(v);
    else ((float *) drow)[i0] = v;
"""))

    # Fast CONV_2D_DW F32 for cwhn=1 (channels contiguous: d_nb2 == 4, s_nb2 == 4 -> 100% coalesced!)
    out.append(emit_kernel("k_conv_2d_dw_cwhn_f32",
        ["const u8 * kernel", "const u8 * src", "u8 * dst",
         "u32 sw", "u32 sh", "u32 kw", "u32 kh",
         "i32 stride_x", "i32 stride_y", "i32 pad_x", "i32 pad_y", "i32 dil_x", "i32 dil_y",
         "u32 OW", "u32 OH", "u32 C", "u32 N",
         "u64 k_nb0", "u64 k_nb1", "u64 k_nb3",
         "u64 s_nb0", "u64 s_nb1", "u64 s_nb3",
         "u64 d_nb0", "u64 d_nb1", "u64 d_nb3"], """
    const u32 ch = WG_X() * 256u + LID_X();
    const u32 row = WG_Y();
    if (ch >= C) return;
    const u32 ow = row % OW;
    const u32 rt = row / OW;
    const u32 oh = rt % OH;
    const u32 nb = rt / OH;
    if (nb >= N) return;
    const u8 * sb = src + (u64) nb * s_nb3 + (u64) ch * 4u;
    const u8 * kb = kernel + (u64) ch * k_nb3;
    float acc = 0.0f;
    for (u32 ky = 0u; ky < kh; ++ky) {
        i32 sy = (i32) oh * stride_y + (i32) ky * dil_y - pad_y;
        if (sy < 0 || sy >= (i32) sh) continue;
        const u8 * srow = sb + (u64) sy * s_nb1;
        const u8 * krow = kb + (u64) ky * k_nb1;
        for (u32 kx = 0u; kx < kw; ++kx) {
            i32 sx = (i32) ow * stride_x + (i32) kx * dil_x - pad_x;
            if (sx < 0 || sx >= (i32) sw) continue;
            acc += (*(const float *)(krow + (u64) kx * k_nb0)) * (*(const float *)(srow + (u64) sx * s_nb0));
        }
    }
    *(float *)(dst + (u64) ow * d_nb0 + (u64) oh * d_nb1 + (u64) ch * 4u + (u64) nb * d_nb3) = acc;
"""))

    # Fast CONV_2D_DW F32 for cwhn=0 (width contiguous: d_nb0 == 4, s_nb0 == 4 -> 100% coalesced, 0 64-bit divs!)
    out.append(emit_kernel("k_conv_2d_dw_whcn_f32",
        ["const u8 * kernel", "const u8 * src", "u8 * dst",
         "u32 sw", "u32 sh", "u32 kw", "u32 kh",
         "i32 stride_x", "i32 stride_y", "i32 pad_x", "i32 pad_y", "i32 dil_x", "i32 dil_y",
         "u32 OW", "u32 OH", "u32 C", "u32 N",
         "u64 k_nb0", "u64 k_nb1", "u64 k_nb3",
         "u64 s_nb1", "u64 s_nb2", "u64 s_nb3",
         "u64 d_nb1", "u64 d_nb2", "u64 d_nb3"], """
    const u32 ow = WG_X() * 256u + LID_X();
    const u32 row = WG_Y();
    if (ow >= OW) return;
    const u32 oh = row % OH;
    const u32 rt = row / OH;
    const u32 ch = rt % C;
    const u32 nb = rt / C;
    if (nb >= N) return;
    const u8 * sb = src + (u64) ch * s_nb2 + (u64) nb * s_nb3;
    const u8 * kb = kernel + (u64) ch * k_nb3;
    float acc = 0.0f;
    for (u32 ky = 0u; ky < kh; ++ky) {
        i32 sy = (i32) oh * stride_y + (i32) ky * dil_y - pad_y;
        if (sy < 0 || sy >= (i32) sh) continue;
        const float * srow = (const float *)(sb + (u64) sy * s_nb1);
        const u8 * krow = kb + (u64) ky * k_nb1;
        for (u32 kx = 0u; kx < kw; ++kx) {
            i32 sx = (i32) ow * stride_x + (i32) kx * dil_x - pad_x;
            if (sx < 0 || sx >= (i32) sw) continue;
            acc += (*(const float *)(krow + (u64) kx * k_nb0)) * srow[sx];
        }
    }
    ((float *)(dst + (u64) oh * d_nb1 + (u64) ch * d_nb2 + (u64) nb * d_nb3))[ow] = acc;
"""))

    # Fast POOL_2D F32 warp-coalesced for large k0 (e.g., k0 >= 16: 4 warps/WG, 1 warp per output elem -> coalesced!)
    out.append(emit_kernel("k_pool2d_warp_f32",
        ["const u8 * src", "u8 * dst", "u32 pool_op",
         "u32 IW", "u32 IH", "u32 OW", "u32 OH", "u32 sne2", "u32 sne3",
         "i32 k0", "i32 k1", "i32 s0", "i32 s1", "i32 p0", "i32 p1",
         "u64 s_nb1", "u64 s_nb2", "u64 s_nb3"], """
    const u32 lane = LID_X() & 31u;
    const u32 wid = LID_X() >> 5;
    const u64 idx = (u64) WG_X() * 4u + wid;
    const u64 total = (u64) OW * OH * sne2 * sne3;
    if (idx >= total) return;
    u32 ox, oy, i2, i3;
    if (total <= 0xffffffffull) {
        u32 t = (u32) idx;
        ox = t % OW; t /= OW;
        oy = t % OH; t /= OH;
        i2 = t % sne2; i3 = t / sne2;
    } else {
        u64 t = idx;
        ox = (u32)(t % OW); t /= OW;
        oy = (u32)(t % OH); t /= OH;
        i2 = (u32)(t % sne2); i3 = (u32)(t / sne2);
    }
    const u8 * base_ptr = src + (u64) i2 * s_nb2 + (u64) i3 * s_nb3;
    float res = (pool_op == 0u) ? -3.402823466e+38f : 0.0f;
    const i32 ix0 = -p0 + (i32) ox * s0;
    const i32 iy0 = -p1 + (i32) oy * s1;
    for (i32 ky = 0; ky < k1; ++ky) {
        i32 iy = iy0 + ky;
        if (iy < 0 || iy >= (i32) IH) continue;
        const float * rowp = (const float *)(base_ptr + (u64) iy * s_nb1);
        for (i32 kx = (i32) lane; kx < k0; kx += 32) {
            i32 ix = ix0 + kx;
            if (ix < 0 || ix >= (i32) IW) continue;
            float v = rowp[ix];
            if (pool_op == 0u) { if (v > res) res = v; }
            else res += v;
        }
    }
    float outv = (pool_op == 0u) ? warp_max_(res, lane) : (warp_sum_(res, lane) / (float)(k0 * k1));
    if (lane == 0u) ((float *) dst)[idx] = outv;
"""))

    # POOL_2D_BACK (one workgroup per plane, lane 0 serializes scatter)
    out.append(emit_kernel("k_pool2d_back",
        ["const float * grad", "const u8 * fwd", "float * dst", "u32 ftype", "u32 pool_op",
         "u32 iw", "u32 ih", "u32 px", "u32 py", "u32 planes",
         "i32 k0", "i32 k1", "i32 s0", "i32 s1", "i32 p0", "i32 p1"], """
    if (LID_X() != 0u) return;
    u32 p = WG_X();
    if (p >= planes) return;
    float * outp = dst + (u64) p * iw * ih;
    for (u64 i = 0; i < (u64) iw * ih; ++i) outp[i] = 0.0f;
    const float * splane = grad + (u64) p * px * py;
    const u8 * fplane = fwd + (u64) p * iw * ih * ((ftype == 0u) ? 4u : 2u);
    int ka = k0 * k1;
    for (u32 oy = 0; oy < py; ++oy) {
        for (u32 ox = 0; ox < px; ++ox) {
            float grad0 = splane[(u64) oy * px + ox];
            int ix = -p0 + (int) ox * s0;
            int iy = -p1 + (int) oy * s1;
            if (pool_op == 0u) {
                float maxval = -3.402823466e+38f;
                int kxmax = -1, kymax = -1;
                for (int ky = 0; ky < k1; ++ky) {
                    int yy = iy + ky;
                    if (yy < 0 || yy >= (int) ih) continue;
                    for (int kx = 0; kx < k0; ++kx) {
                        int xx = ix + kx;
                        if (xx < 0 || xx >= (int) iw) continue;
                        float v = load_float_type(fplane, ((u64) yy * iw + (u32) xx) * ((ftype == 0u) ? 4u : 2u), ftype);
                        if (v <= maxval) continue;
                        maxval = v; kxmax = kx; kymax = ky;
                    }
                }
                if (kxmax >= 0 && kymax >= 0) {
                    outp[(u64) (iy + kymax) * iw + (u32) (ix + kxmax)] += grad0;
                }
            } else {
                float grad = grad0 / (float) ka;
                for (int ky = 0; ky < k1; ++ky) {
                    int yy = iy + ky;
                    if (yy < 0 || yy >= (int) ih) continue;
                    for (int kx = 0; kx < k0; ++kx) {
                        int xx = ix + kx;
                        if (xx < 0 || xx >= (int) iw) continue;
                        outp[(u64) yy * iw + (u32) xx] += grad;
                    }
                }
            }
        }
    }
"""))
    return out


def emit_recurrent_kernels():
    out = []

    # SSM_CONV
    out.append(emit_kernel("k_ssm_conv",
        ["const u8 * src", "const u8 * coef", "u8 * dst", "u32 type",
         "u32 nc", "u32 nr", "u32 nt", "u32 ns",
         "u64 s_nb0", "u64 s_nb1", "u64 s_nb2",
         "u64 c_nb0", "u64 c_nb1",
         "u64 d_nb0", "u64 d_nb1", "u64 d_nb2"], """
    u64 idx = (u64) WG_X() * 256u + LID_X();
    u64 total = (u64) nr * nt * ns;
    if (idx >= total) return;
    u64 t = idx;
    u32 i0 = (u32) (t % nr); t /= nr;
    u32 i2 = (u32) (t % nt); t /= nt;
    u32 i3 = (u32) t;
    float sum = 0.0f;
    for (u32 k = 0; k < nc; ++k) {
        float sv = load_float_type(src, (u64) (i2 + k) * s_nb0 + (u64) i0 * s_nb1 + (u64) i3 * s_nb2, type);
        float cv = *(const float *) (coef + (u64) k * c_nb0 + (u64) i0 * c_nb1);
        sum += sv * cv;
    }
    u64 doff = (u64) i0 * d_nb0 + (u64) i2 * d_nb1 + (u64) i3 * d_nb2;
    store_float_type(dst, doff, type, sum);
"""))
    # Fast F32 SSM_CONV for decode (nt == 1) and arbitrary nc
    out.append(emit_kernel("k_ssm_conv_f32_nt1",
        ["const u8 * src", "const u8 * coef", "u8 * dst",
         "u32 nc", "u32 nr", "u32 ns",
         "u64 s_nb1", "u64 s_nb2", "u64 c_nb1", "u64 d_nb2"], """
    u32 i0 = WG_X() * 256u + LID_X();
    u32 i3 = WG_Y();
    if (i0 >= nr || i3 >= ns) return;
    const float * sp = (const float *) (src + (u64) i0 * s_nb1 + (u64) i3 * s_nb2);
    const float * cp = (const float *) (coef + (u64) i0 * c_nb1);
    float sum = 0.0f;
    if (nc == 4u) {
        sum = sp[0] * cp[0] + sp[1] * cp[1] + sp[2] * cp[2] + sp[3] * cp[3];
    } else {
        for (u32 k = 0u; k < nc; ++k) sum += sp[k] * cp[k];
    }
    ((float *) (dst + (u64) i3 * d_nb2))[i0] = sum;
"""))
    # Fused F32 SSM_CONV + SILU for decode (nt == 1): saves 30 launches/barriers in Qwen4 & 18 in Qwen3.5!
    out.append(emit_kernel("k_ssm_conv_silu_f32_nt1",
        ["const u8 * src", "const u8 * coef", "u8 * dst",
         "u32 nc", "u32 nr", "u32 ns",
         "u64 s_nb1", "u64 s_nb2", "u64 c_nb1", "u64 d_nb2"], """
    u32 i0 = WG_X() * 256u + LID_X();
    u32 i3 = WG_Y();
    if (i0 >= nr || i3 >= ns) return;
    const float * sp = (const float *) (src + (u64) i0 * s_nb1 + (u64) i3 * s_nb2);
    const float * cp = (const float *) (coef + (u64) i0 * c_nb1);
    float sum = 0.0f;
    if (nc == 4u) {
        sum = sp[0] * cp[0] + sp[1] * cp[1] + sp[2] * cp[2] + sp[3] * cp[3];
    } else {
        for (u32 k = 0u; k < nc; ++k) sum += sp[k] * cp[k];
    }
    ((float *) (dst + (u64) i3 * d_nb2))[i0] = sum / (1.0f + fast_expf_(-sum));
"""))
    # 4-in-1 Fused Decode ConvState Update + SSM_CONV + SILU (eliminates CONCAT + CPY + conv_input scratch! -90 barriers on Qwen4, -54 on 0.8B!)
    out.append(emit_kernel("k_conv_state_ssm_silu_f32_nt1",
        ["const u8 * state_in", "const u8 * qkv", "const u8 * coef", "u8 * state_dst", "u8 * dst",
         "u32 nr", "u32 ns",
         "u64 si_nb0", "u64 si_nb1", "u64 si_nb2",
         "u64 q_nb1", "u64 q_nb2",
         "u64 c_nb1",
         "u64 sd_nb0", "u64 sd_nb1", "u64 sd_nb2",
         "u64 d_nb2"], """
    const u32 i0 = WG_X() * 256u + LID_X();
    const u32 i3 = WG_Y();
    if (i0 >= nr || i3 >= ns) return;
    const u8 * sip = state_in + (u64)i0 * si_nb1 + (u64)i3 * si_nb2;
    float s0 = *(const float *)(sip + 0u * si_nb0);
    float s1 = *(const float *)(sip + 1u * si_nb0);
    float s2 = *(const float *)(sip + 2u * si_nb0);
    float s3 = *(const float *)(qkv + (u64)i0 * q_nb1 + (u64)i3 * q_nb2);
    u8 * sdp = state_dst + (u64)i0 * sd_nb1 + (u64)i3 * sd_nb2;
    *(float *)(sdp + 0u * sd_nb0) = s1;
    *(float *)(sdp + 1u * sd_nb0) = s2;
    *(float *)(sdp + 2u * sd_nb0) = s3;
    const float * cp = (const float *)(coef + (u64)i0 * c_nb1);
    float sum = s0 * cp[0] + s1 * cp[1] + s2 * cp[2] + s3 * cp[3];
    ((float *)(dst + (u64)i3 * d_nb2))[i0] = sum / (1.0f + fast_expf_(-sum));
"""))
    # Fast F32 SSM_CONV tiled (32 channels x 32 time, nc <= 16):
    # 100% coalesced reads along src dim0 (time), 0-conflict LDS stride 49,
    # 100% coalesced writes along dst dim0 (channel).
    out.append(emit_kernel("k_ssm_conv_f32_tiled",
        ["const u8 * src", "const u8 * coef", "u8 * dst",
         "u32 nc", "u32 nr", "u32 nt", "u32 ns",
         "u64 s_nb1", "u64 s_nb2", "u64 c_nb1",
         "u64 d_nb1", "u64 d_nb2"], """
    __attribute__((address_space(3), aligned(16))) static float tile[32 * 49];
    const u32 tid = LID_X();
    const u32 lane = tid & 31u;
    const u32 wid = tid >> 5;
    const u32 r0 = WG_X() * 32u;
    const u32 t0 = WG_Y() * 32u;
    const u32 i3 = WG_Z();
    if (r0 >= nr || t0 >= nt || i3 >= ns) return;
    const u8 * sb = src + (u64) i3 * s_nb2;
    u8 * db = dst + (u64) i3 * d_nb2;
    const u32 t_limit = nt + nc - 1u;
    const u32 halo = nc - 1u;
    // Load 32 channels x (32 + nc - 1) time steps coalesced along time
    for (u32 p = 0u; p < 4u; ++p) {
        u32 rl = wid + p * 8u;
        u32 rr = r0 + rl;
        if (rr < nr) {
            const float * sp = (const float *) (sb + (u64) rr * s_nb1);
            if (t0 + lane < t_limit) tile[rl * 49u + lane] = sp[t0 + lane];
            if (lane < halo && t0 + 32u + lane < t_limit) {
                tile[rl * 49u + 32u + lane] = sp[t0 + 32u + lane];
            }
        }
    }
    BARRIER();
    // Each lane owns 1 channel rr = r0 + lane; writes coalesced along channel
    const u32 rr = r0 + lane;
    if (rr < nr) {
        const float * cp = (const float *) (coef + (u64) rr * c_nb1);
        if (nc == 4u) {
            float c0 = cp[0], c1 = cp[1], c2 = cp[2], c3 = cp[3];
            for (u32 p = 0u; p < 4u; ++p) {
                u32 tl = wid + p * 8u;
                u32 tt = t0 + tl;
                if (tt < nt) {
                    const u32 base = lane * 49u + tl;
                    float s = tile[base + 0u] * c0 + tile[base + 1u] * c1
                            + tile[base + 2u] * c2 + tile[base + 3u] * c3;
                    ((float *) (db + (u64) tt * d_nb1))[rr] = s;
                }
            }
        } else {
            float creg[16];
            for (u32 k = 0u; k < nc; ++k) creg[k] = cp[k];
            for (u32 p = 0u; p < 4u; ++p) {
                u32 tl = wid + p * 8u;
                u32 tt = t0 + tl;
                if (tt < nt) {
                    const u32 base = lane * 49u + tl;
                    float s = 0.0f;
                    for (u32 k = 0u; k < nc; ++k) s += tile[base + k] * creg[k];
                    ((float *) (db + (u64) tt * d_nb1))[rr] = s;
                }
            }
        }
    }
"""))

    # Register-tiled Coalesced SSM_SCAN F32 (d_state <= 128, K == 1):
    #  - 4 warps/WG, 1 warp per head_dim row, lanes coalesced along d_state (nc)!
    #  - Holds state in 4 VGPRs/lane across all nt tokens -> ZERO DRAM state traffic inside token loop!
    out.append(emit_kernel("k_ssm_scan_fast_f32",
        ["const u8 * s_in", "const u8 * x", "const u8 * dt", "const u8 * A",
         "const u8 * B", "const u8 * C", "const u8 * ids", "u8 * dst",
         "u32 nc", "u32 nr", "u32 nh", "u32 ng", "u32 nt", "u32 ns", "u32 a_ne0",
         "u64 s_off",
         "u64 s_nb2", "u64 s_nb3",
         "u64 x_nb2", "u64 x_nb3",
         "u64 dt_nb1", "u64 dt_nb2",
         "u64 b_nb2", "u64 b_nb3",
         "u64 c_nb2", "u64 c_nb3"], r"""
    const u32 lane = LID_X() & 31u;
    const u32 wid = LID_X() >> 5;
    const u32 i1 = WG_X() * 4u + wid;
    if (i1 >= nr) return;
    const u32 h = WG_Y();
    const u32 seq = WG_Z();
    if (h >= nh || seq >= ns) return;
    const i32 slot_in = ((const i32 *) ids)[seq];
    const u64 row_off = (u64) i1 * nc * 4u;
    const float * sp_in  = (const float *)(s_in + (u64)(u32)slot_in * s_nb3 + (u64)h * s_nb2 + row_off);
    float       * sp_out = (float *)      (dst  + s_off + (u64)seq * s_nb3  + (u64)h * s_nb2 + row_off);
    const u32 g = h / (nh / ng);
    const float * Ap = (const float *) A;
    if (nc == 128u && a_ne0 == 1u && ((((u64)sp_in | (u64)sp_out | (u64)B | (u64)C | b_nb2 | b_nb3 | c_nb2 | c_nb3) & 15u) == 0u)) {
        const u32 c4 = lane * 4u;
        f32x4 st = *(const f32x4 *)(sp_in + c4);
        const float ah = Ap[h];
        const u32 ii = i1 + h * nr;
        const u64 b_g = (u64)g * 128u * 4u;
        for (u32 i2 = 0u; i2 < nt; ++i2) {
            const float xv = *(const float *)(x + (u64)i2 * x_nb2 + (u64)seq * x_nb3 + (u64)ii * 4u);
            const float dt_sp = softplusf_(*(const float *)(dt + (u64)i2 * dt_nb1 + (u64)seq * dt_nb2 + (u64)h * 4u));
            const float x_dt = xv * dt_sp;
            const float dA = fast_expf_(dt_sp * ah);
            f32x4 bv = *(const f32x4 *)(B + (u64)i2 * b_nb2 + (u64)seq * b_nb3 + b_g + c4 * 4u);
            f32x4 cv = *(const f32x4 *)(C + (u64)i2 * c_nb2 + (u64)seq * c_nb3 + b_g + c4 * 4u);
            st = st * dA + bv * x_dt;
            float psum = st[0]*cv[0] + st[1]*cv[1] + st[2]*cv[2] + st[3]*cv[3];
            float yv = warp_sum_dpp_(psum);
            if (lane == 0u) {
                u64 yoff = (((u64)seq * nt + i2) * (u64)nh * nr + (u64)h * nr + i1) * 4u;
                *(float *)(dst + yoff) = yv;
            }
        }
        *(f32x4 *)(sp_out + c4) = st;
        return;
    }
    float st0 = (lane +  0u < nc) ? sp_in[lane +  0u] : 0.0f;
    float st1 = (lane + 32u < nc) ? sp_in[lane + 32u] : 0.0f;
    float st2 = (lane + 64u < nc) ? sp_in[lane + 64u] : 0.0f;
    float st3 = (lane + 96u < nc) ? sp_in[lane + 96u] : 0.0f;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    if (a_ne0 == 1u) {
        a0 = Ap[h];
    } else {
        const float * ah = Ap + (u64) h * nc;
        if (lane +  0u < nc) a0 = ah[lane +  0u];
        if (lane + 32u < nc) a1 = ah[lane + 32u];
        if (lane + 64u < nc) a2 = ah[lane + 64u];
        if (lane + 96u < nc) a3 = ah[lane + 96u];
    }
    const u32 ii = i1 + h * nr;
    for (u32 i2 = 0u; i2 < nt; ++i2) {
        const float xv = *(const float *)(x + (u64)i2 * x_nb2 + (u64)seq * x_nb3 + (u64)ii * 4u);
        const float dt_raw = *(const float *)(dt + (u64)i2 * dt_nb1 + (u64)seq * dt_nb2 + (u64)h * 4u);
        const float dt_sp = softplusf_(dt_raw);
        const float x_dt = xv * dt_sp;
        const float * Bp = (const float *)(B + (u64)i2 * b_nb2 + (u64)seq * b_nb3) + (u64)g * nc;
        const float * Cp = (const float *)(C + (u64)i2 * c_nb2 + (u64)seq * c_nb3) + (u64)g * nc;
        float psum = 0.0f;
        if (a_ne0 == 1u) {
            const float dA = fast_expf_(dt_sp * a0);
            if (lane +  0u < nc) { st0 = st0 * dA + Bp[lane +  0u] * x_dt; psum += st0 * Cp[lane +  0u]; }
            if (lane + 32u < nc) { st1 = st1 * dA + Bp[lane + 32u] * x_dt; psum += st1 * Cp[lane + 32u]; }
            if (lane + 64u < nc) { st2 = st2 * dA + Bp[lane + 64u] * x_dt; psum += st2 * Cp[lane + 64u]; }
            if (lane + 96u < nc) { st3 = st3 * dA + Bp[lane + 96u] * x_dt; psum += st3 * Cp[lane + 96u]; }
        } else {
            if (lane +  0u < nc) { st0 = st0 * fast_expf_(dt_sp * a0) + Bp[lane +  0u] * x_dt; psum += st0 * Cp[lane +  0u]; }
            if (lane + 32u < nc) { st1 = st1 * fast_expf_(dt_sp * a1) + Bp[lane + 32u] * x_dt; psum += st1 * Cp[lane + 32u]; }
            if (lane + 64u < nc) { st2 = st2 * fast_expf_(dt_sp * a2) + Bp[lane + 64u] * x_dt; psum += st2 * Cp[lane + 64u]; }
            if (lane + 96u < nc) { st3 = st3 * fast_expf_(dt_sp * a3) + Bp[lane + 96u] * x_dt; psum += st3 * Cp[lane + 96u]; }
        }
        float yv = warp_sum_(psum, lane);
        if (lane == 0u) {
            u64 yoff = (((u64)seq * nt + i2) * (u64)nh * nr + (u64)h * nr + i1) * 4u;
            *(float *)(dst + yoff) = yv;
        }
    }
    if (lane +  0u < nc) sp_out[lane +  0u] = st0;
    if (lane + 32u < nc) sp_out[lane + 32u] = st1;
    if (lane + 64u < nc) sp_out[lane + 64u] = st2;
    if (lane + 96u < nc) sp_out[lane + 96u] = st3;
"""))

    # Fast Single-FP16 WMMA Chunked SSD for SSM_SCAN F32 (K==1, a_ne0==1, nc<=128, nt>=16):
    # Chunk C=32, BR=16 rows/WG (64 WGs for H=16, nr=64 -> 100% CU saturation!), 4 warps (128 thr):
    # WM=1 (16 r-rows), WN=4 (4 warps split 128 d-cols -> ONLY 2 f32x8 accumulators/warp -> ~75 VGPRs!),
    # Total LDS = 8+8+4+2+1+0.5 = 23.5 KB (2 WGs/CU -> ALL 64 WGs run in 1 SINGLE WAVE!!).
    out.append(emit_kernel("k_ssm_scan_wmma_f32",
        ["const u8 * s_in", "const u8 * x", "const u8 * dt", "const u8 * A",
         "const u8 * B", "const u8 * C", "const u8 * ids", "u8 * dst",
         "u32 nc", "u32 nr", "u32 nh", "u32 ng", "u32 nt", "u32 ns",
         "u64 s_off",
         "u64 s_nb2", "u64 s_nb3",
         "u64 x_nb2", "u64 x_nb3",
         "u64 dt_nb1", "u64 dt_nb2",
         "u64 b_nb2", "u64 b_nb3",
         "u64 c_nb2", "u64 c_nb3"], r"""
    __attribute__((address_space(3), aligned(16))) static f16   lds_B[32 * 128];
    __attribute__((address_space(3), aligned(16))) static f16   lds_C[32 * 128];
    __attribute__((address_space(3), aligned(16))) static float lds_fa[32 * 32];
    __attribute__((address_space(3), aligned(16))) static f16   lds_L[32 * 32];
    __attribute__((address_space(3), aligned(16))) static f16   lds_X[16 * 32];
    __attribute__((address_space(3), aligned(16))) static float lds_dt[32];
    __attribute__((address_space(3), aligned(16))) static float lds_gam[32];
    __attribute__((address_space(3), aligned(16))) static float lds_eg[32];
    __attribute__((address_space(3), aligned(16))) static float lds_red[8];

    const u32 rbase = WG_X() * 16u;
    const u32 h     = WG_Y();
    const u32 seq   = WG_Z();
    if (rbase >= nr || h >= nh || seq >= ns) return;

    const i32 slot_in = ((const i32 *)ids)[seq];
    const u32 g = h / (nh / ng);
    const float ah = ((const float *)A)[h];
    const u8 * s_in_h = s_in + (u64)(u32)slot_in * s_nb3 + (u64)h * s_nb2;
    const u8 * x_seq  = x  + (u64)seq * x_nb3 + (u64)h * nr * 4u;
    const u8 * dt_seq = dt + (u64)seq * dt_nb2 + (u64)h * 4u;
    const u8 * b_seq  = B  + (u64)seq * b_nb3 + (u64)g * nc * 4u;
    const u8 * c_seq  = C  + (u64)seq * c_nb3 + (u64)g * nc * 4u;
    const bool fast_bc = (nc == 128u) && ((((u64)b_seq | (u64)c_seq | b_nb2 | c_nb2) & 15u) == 0u);

    // Load S_in[rbase..+15, 0..nc-1]: 4 warps split 128 d-cols (32 cols/warp = st0, st1!)
    f32x8 st0 = {0,0,0,0,0,0,0,0}, st1 = {0,0,0,0,0,0,0,0};
    {
        u32 tid0 = LID_X();
        u32 lane0 = tid0 & 31u, wid0 = tid0 >> 5;
        u32 lrc0 = lane0 & 15u, lh0 = lane0 >> 4;
        u32 my_r = rbase + lrc0;
        if (my_r < nr) {
            const float * sp = (const float *)(s_in_h + (u64)my_r * nc * 4u);
            #pragma unroll
            for (u32 ii = 0u; ii < 8u; ++ii) {
                u32 d0 = wid0 * 32u + lh0 + ii * 2u;
                if (d0 +  0u < nc) st0[ii] = sp[d0 +  0u];
                if (d0 + 16u < nc) st1[ii] = sp[d0 + 16u];
            }
        }
    }

    for (u32 t0 = 0u; t0 < nt; t0 += 32u) {
        u32 tid = LID_X();
        __asm__ volatile("" : "+v"(tid));
        const u32 lane = tid & 31u;
        const u32 wid  = tid >> 5;
        const u32 wm   = wid & 1u;
        const u32 wn   = wid >> 1;
        const u32 lrc  = lane & 15u;
        const u32 lh   = lane >> 4;
        const u32 clen = (t0 + 32u <= nt) ? 32u : (nt - t0);

        // 1. Warp 0 computes dt_sp, gam prefix sum, gend, gdshift, lds_eg
        if (wid == 0u) {
            float dt_sp = (lane < clen) ? softplusf_(*(const float *)(dt_seq + (u64)(t0 + lane) * dt_nb1)) : 0.0f;
            lds_dt[lane] = dt_sp;
            float gam = dt_sp * ah;
            #pragma unroll
            for (u32 off = 1u; off < 32u; off <<= 1) {
                union { float f; u32 u; } gu, pu;
                gu.f = gam;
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

        // Load B_c -> lds_B (bk128 f16) and C_c -> lds_C (bk128 f16)
        {
            u32 r0 = tid >> 4;   // 0..7
            u32 c8 = tid & 15u;  // 0..15 (8 floats each = 128)
            u32 d0 = c8 * 8u;
            #pragma clang loop unroll(disable)
            for (u32 p = 0u; p < 4u; ++p) {
                u32 r = r0 + p * 8u;
                u32x4 vb = {0,0,0,0}, vc = {0,0,0,0};
                if (r < clen) {
                    const float * bp = (const float *)(b_seq + (u64)(t0 + r) * b_nb2);
                    const float * cp = (const float *)(c_seq + (u64)(t0 + r) * c_nb2);
                    if (fast_bc) {
                        f32x4 b0 = *(const f32x4 *)(bp + d0), b1 = *(const f32x4 *)(bp + d0 + 4u);
                        f32x4 c0 = *(const f32x4 *)(cp + d0), c1 = *(const f32x4 *)(cp + d0 + 4u);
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
                u32 sw_c = (c8 ^ (r & 15u)) * 8u;
                *(__attribute__((address_space(3))) u32x4 *)(lds_B + r * 128u + sw_c) = vb;
                *(__attribute__((address_space(3))) u32x4 *)(lds_C + r * 128u + sw_c) = vc;
            }
        }
        BARRIER();

        // Load X_tilde[32 x 16] -> lds_X[16 x 32] (bk32 f16) with x_scale
        float x_scale;
        {
            u32 xr = tid >> 2;        // 0..31
            u32 xc = (tid & 3u) * 4u; // 0,4,8,12
            float dt_r = lds_dt[xr];
            const float * xp = (const float *)(x_seq + (u64)(t0 + xr) * x_nb2) + rbase + xc;
            float xm_l = 0.0f;
            #pragma unroll
            for (u32 q = 0u; q < 4u; ++q) {
                float xv = (xr < clen && (rbase + xc + q) < nr) ? (xp[q] * dt_r) : 0.0f;
                lds_fa[xr * 16u + xc + q] = xv;
                xm_l = fmaxf_(xm_l, fabsf(xv));
            }
            xm_l = warp_max_(xm_l, lane);
            if (lane == 0u) lds_red[wid] = xm_l;
            BARRIER();
            float xmax = fmaxf_(fmaxf_(lds_red[0], lds_red[1]), fmaxf_(lds_red[2], lds_red[3]));
            x_scale = (xmax > 256.0f) ? (xmax * 0.00390625f) : ((xmax > 0.0f && xmax < 1e-2f) ? (xmax * 16.0f) : 1.0f);
            float x_inv = 1.0f / x_scale;
            if (tid < 64u) {
                u32 dj = tid >> 2;  // 0..15
                u32 rb = tid & 3u;  // 0..3 (8 tokens each)
                u32 r0 = rb * 8u;
                u32x4 vx = {
                    pack_f16x2_(lds_fa[(r0+0u)*16u+dj]*x_inv, lds_fa[(r0+1u)*16u+dj]*x_inv),
                    pack_f16x2_(lds_fa[(r0+2u)*16u+dj]*x_inv, lds_fa[(r0+3u)*16u+dj]*x_inv),
                    pack_f16x2_(lds_fa[(r0+4u)*16u+dj]*x_inv, lds_fa[(r0+5u)*16u+dj]*x_inv),
                    pack_f16x2_(lds_fa[(r0+6u)*16u+dj]*x_inv, lds_fa[(r0+7u)*16u+dj]*x_inv)
                };
                u32 sw = (dj >> 2) & 3u;
                *(__attribute__((address_space(3))) u32x4 *)(lds_X + dj * 32u + (rb ^ sw) * 8u) = vx;
            }
        }
        BARRIER();

        // 2a. Compute CB = C_c * B_c^T -> L_c in lds_fa (wm >= wn)
        {
            f32x8 cb = {0,0,0,0,0,0,0,0};
            if (wm >= wn) {
                #pragma clang loop unroll(disable)
                for (u32 ks = 0u; ks < 128u; ks += 16u) {
                    f16x16 bm = lds_load_f16x16_bk128_(lds_B, wn * 16u + lrc, ks);
                    f16x16 cr = lds_load_f16x16_bk128_(lds_C, wm * 16u + lrc, ks);
                    cb = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(cr, bm, cb);
                }
            }
            const u32 m_col = wn * 16u + lrc;
            const float gam_m = lds_gam[m_col];
            #pragma unroll
            for (u32 ii = 0u; ii < 8u; ++ii) {
                u32 r = wm * 16u + lh + ii * 2u;
                lds_fa[r * 32u + m_col] = (r >= m_col) ? (fast_expf_(lds_gam[r] - gam_m) * cb[ii]) : 0.0f;
            }
        }
        BARRIER();

        // Pack L_c -> lds_L (bk32 f16) with l_scale
        float l_scale;
        {
            float lm_l = 0.0f;
            for (u32 idx = tid; idx < 1024u; idx += 128u) lm_l = fmaxf_(lm_l, fabsf(lds_fa[idx]));
            lm_l = warp_max_(lm_l, lane);
            if (lane == 0u) lds_red[wid] = lm_l;
            BARRIER();
            float lmax = fmaxf_(fmaxf_(lds_red[0], lds_red[1]), fmaxf_(lds_red[2], lds_red[3]));
            l_scale = (lmax > 256.0f) ? (lmax * 0.00390625f) : ((lmax > 0.0f && lmax < 1e-2f) ? (lmax * 16.0f) : 1.0f);
            float l_inv = 1.0f / l_scale;
            u32 lr = tid >> 2, lc = tid & 3u;
            const __attribute__((address_space(3))) float * lp = lds_fa + lr * 32u + lc * 8u;
            u32x4 vl = {pack_f16x2_(lp[0]*l_inv, lp[1]*l_inv), pack_f16x2_(lp[2]*l_inv, lp[3]*l_inv),
                        pack_f16x2_(lp[4]*l_inv, lp[5]*l_inv), pack_f16x2_(lp[6]*l_inv, lp[7]*l_inv)};
            u32 sw = (lr >> 2) & 3u;
            *(__attribute__((address_space(3))) u32x4 *)(lds_L + lr * 32u + (lc ^ sw) * 8u) = vl;
        }
        BARRIER();

        // 2b. Compute Y_state = C_c * S^T (each warp holds d = wid*32..+31, reduces 4 warps in lds_fa[4 x 32 x 16] -> 2048? Wait lds_fa is 1024 floats = 2 x 32 x 16!)
        // Reduce 2 pairs: wid 0,2 write to lds_fa[0..511] and [512..1023], wid 1,3 add, then warp 0,1 finish!
        {
            float smax = 0.0f;
            #pragma unroll
            for (u32 ii = 0u; ii < 8u; ++ii) smax = fmaxf_(smax, fmaxf_(fabsf(st0[ii]), fabsf(st1[ii])));
            smax = warp_max_(smax, lane);
            float s_scale = (smax > 256.0f) ? (smax * 0.00390625f) : ((smax > 0.0f && smax < 1e-2f) ? (smax * 16.0f) : 1.0f);
            float s_inv = 1.0f / s_scale;
            f32x8 y0 = {0,0,0,0,0,0,0,0}, y1 = {0,0,0,0,0,0,0,0};
            u32 ib = wid * 32u;
            f16x16 fs0 = wmma_acc_to_f16x16_(st0 * s_inv, lane);
            y0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(lds_load_f16x16_bk128_(lds_C,  0u + lrc, ib +  0u), fs0, y0);
            y1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(lds_load_f16x16_bk128_(lds_C, 16u + lrc, ib +  0u), fs0, y1);
            f16x16 fs1 = wmma_acc_to_f16x16_(st1 * s_inv, lane);
            y0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(lds_load_f16x16_bk128_(lds_C,  0u + lrc, ib + 16u), fs1, y0);
            y1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(lds_load_f16x16_bk128_(lds_C, 16u + lrc, ib + 16u), fs1, y1);
            y0 *= s_scale; y1 *= s_scale;
            if (wm == 0u) {
                #pragma unroll
                for (u32 ii = 0u; ii < 8u; ++ii) {
                    lds_fa[wn * 512u + (0u  + lh + ii * 2u) * 16u + lrc] = y0[ii];
                    lds_fa[wn * 512u + (16u + lh + ii * 2u) * 16u + lrc] = y1[ii];
                }
            }
            BARRIER();
            if (wm == 1u) {
                #pragma unroll
                for (u32 ii = 0u; ii < 8u; ++ii) {
                    lds_fa[wn * 512u + (0u  + lh + ii * 2u) * 16u + lrc] += y0[ii];
                    lds_fa[wn * 512u + (16u + lh + ii * 2u) * 16u + lrc] += y1[ii];
                }
            }
            BARRIER();
        }

        // 3. Output Y_c = exp(gam)*Y_state + L_c * X_tilde (warps 0 and 1 compute r=0..15 and r=16..31)
        if (wid < 2u) {
            f32x8 yi = {0,0,0,0,0,0,0,0};
            yi = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(lds_load_f16x16_bk32_(lds_L, wid * 16u + lrc,  0u), lds_load_f16x16_bk32_(lds_X, lrc,  0u), yi);
            yi = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(lds_load_f16x16_bk32_(lds_L, wid * 16u + lrc, 16u), lds_load_f16x16_bk32_(lds_X, lrc, 16u), yi);
            const float lx_sc = l_scale * x_scale;
            const u32 i1 = rbase + lrc;
            if (i1 < nr) {
                #pragma unroll
                for (u32 ii = 0u; ii < 8u; ++ii) {
                    u32 r = wid * 16u + lh + ii * 2u;
                    if (r < clen) {
                        float ys = (lds_fa[r * 16u + lrc] + lds_fa[512u + r * 16u + lrc]) * fast_expf_(lds_gam[r]);
                        u64 yoff = (((u64)seq * nt + t0 + r) * (u64)nh * nr + (u64)h * nr + i1) * 4u;
                        *(float *)(dst + yoff) = ys + yi[ii] * lx_sc;
                    }
                }
            }
        }

        // 4. Transpose + scale B_c (lds_B 32x128 bk128) * lds_eg[r] -> lds_C (128x32 bk32)
        {
            const u32 ki = tid; // 0..127
            const u32 ki_g = ki >> 3, ki_l = ki & 7u;
            const u32 sw_b = (ki >> 2) & 3u;
            #pragma clang loop unroll(disable)
            for (u32 r4 = 0u; r4 < 4u; ++r4) {
                u32 rb = r4 * 8u;
                u32x4 vb;
                f32x4 v0, v1;
                #pragma unroll
                for (u32 q = 0u; q < 4u; ++q) {
                    u32 ra = rb + q, rb_ = rb + 4u + q;
                    v0[q] = (float)lds_B[ra  * 128u + ((ki_g ^ (ra  & 15u)) << 3) + ki_l] * lds_eg[ra];
                    v1[q] = (float)lds_B[rb_ * 128u + ((ki_g ^ (rb_ & 15u)) << 3) + ki_l] * lds_eg[rb_];
                }
                vb = (u32x4){pack_f16x2_(v0[0],v0[1]), pack_f16x2_(v0[2],v0[3]), pack_f16x2_(v1[0],v1[1]), pack_f16x2_(v1[2],v1[3])};
                *(__attribute__((address_space(3))) u32x4 *)(lds_C + ki * 32u + (r4 ^ sw_b) * 8u) = vb;
            }
        }
        BARRIER();

        // 5. Update S = exp(gam_end) * S + (X_tilde^T * B'^T) * x_scale * exp(gdshift)
        {
            const float dec = fast_expf_(lds_red[4]);
            const float upd_sc = x_scale * fast_expf_(lds_red[5]);
            const u32 ib = wid * 32u;
            f32x8 d0 = {0,0,0,0,0,0,0,0}, d1 = {0,0,0,0,0,0,0,0};
            f16x16 fx0 = lds_load_f16x16_bk32_(lds_X, lrc,  0u);
            f16x16 fx1 = lds_load_f16x16_bk32_(lds_X, lrc, 16u);
            d0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(lds_load_f16x16_bk32_(lds_C, ib +  0u + lrc,  0u), fx0, d0);
            d0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(lds_load_f16x16_bk32_(lds_C, ib +  0u + lrc, 16u), fx1, d0);
            d1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(lds_load_f16x16_bk32_(lds_C, ib + 16u + lrc,  0u), fx0, d1);
            d1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(lds_load_f16x16_bk32_(lds_C, ib + 16u + lrc, 16u), fx1, d1);
            st0 = st0 * dec + d0 * upd_sc;
            st1 = st1 * dec + d1 * upd_sc;
        }
        BARRIER();
    }

    // Store final state S_out[rbase..+15, 0..nc-1]
    {
        u32 tid0 = LID_X();
        u32 lane0 = tid0 & 31u, wid0 = tid0 >> 5;
        u32 lrc0 = lane0 & 15u, lh0 = lane0 >> 4;
        u32 my_r = rbase + lrc0;
        if (my_r < nr) {
            float * sp_out = (float *)(dst + s_off + (u64)seq * s_nb3 + (u64)h * s_nb2 + (u64)my_r * nc * 4u);
            #pragma unroll
            for (u32 ii = 0u; ii < 8u; ++ii) {
                u32 d0 = wid0 * 32u + lh0 + ii * 2u;
                if (d0 +  0u < nc) sp_out[d0 +  0u] = st0[ii];
                if (d0 + 16u < nc) sp_out[d0 + 16u] = st1[ii];
            }
        }
    }
""", attrs="amdgpu_flat_work_group_size(128, 128)"))

    # SSM_SCAN F32 (Mamba-1 and Mamba-2, snapshots, strided views)
    out.append(emit_kernel("k_ssm_scan_f32",
        ["const u8 * s_in", "const u8 * x", "const u8 * dt", "const u8 * A",
         "const u8 * B", "const u8 * C", "const u8 * ids", "u8 * dst",
         "u32 nc", "u32 nr", "u32 nh", "u32 ng", "u32 nt", "u32 ns", "u32 K", "u32 a_ne0",
         "u64 s_off",
         "u64 s_nb2", "u64 s_nb3",
         "u64 x_nb2", "u64 x_nb3",
         "u64 dt_nb1", "u64 dt_nb2",
         "u64 b_nb2", "u64 b_nb3",
         "u64 c_nb2", "u64 c_nb3"], """
    u32 lane = LID_X();
    u32 wg = WG_X();
    u32 h = wg % nh;
    u32 seq = wg / nh;
    if (seq >= ns) return;
    const i32* idsp = (const i32*) ids;
    i32 slot_in = idsp[seq];
    u64 head_nb2 = s_nb2;
    u64 slot_bytes = s_nb3;
    u64 in_base = (u64) (u32) slot_in * slot_bytes + (u64) h * head_nb2;
    u64 out_final = s_off + (u64) seq * slot_bytes + (u64) h * head_nb2;
    u64 state_elems = (u64) nc * nr;
    u32 g_rep = nh / ng;
    u32 g = h / g_rep;
    // copy initial state for this head into output slot 0
    for (u32 i1 = lane; i1 < nr; i1 += 32u) {
        for (u32 i0 = 0; i0 < nc; ++i0) {
            u64 eoff = ((u64) i1 * nc + i0) * 4u;
            *(float *) (dst + out_final + eoff) = *(const float *) (s_in + in_base + eoff);
        }
    }
    const float* Ap = (const float*) A;
    for (u32 i2 = 0; i2 < nt; ++i2) {
        const u8* xp = x + (u64) i2 * x_nb2 + (u64) seq * x_nb3;
        const u8* dtp = dt + (u64) i2 * dt_nb1 + (u64) seq * dt_nb2;
        const u8* Bp = B + (u64) i2 * b_nb2 + (u64) seq * b_nb3;
        const u8* Cp = C + (u64) i2 * c_nb2 + (u64) seq * c_nb3;
        float dt_raw = *(const float*) (dtp + (u64) h * 4u);
        float dt_sp = (dt_raw > 20.0f) ? dt_raw : log1pf_(expf(dt_raw));
        u64 y_token_base = ((u64) seq * nt + i2) * (u64) nh * nr * 4u;
        for (u32 i1 = lane; i1 < nr; i1 += 32u) {
            u32 ii = i1 + h * nr;
            float xv = *(const float*) (xp + (u64) ii * 4u);
            float x_dt = xv * dt_sp;
            float sumf = 0.0f;
            u64 row_base = ((u64) i1 * nc) * 4u;
            if (a_ne0 == 1u) {
                float dA = expf(dt_sp * Ap[h]);
                for (u32 i0 = 0; i0 < nc; ++i0) {
                    u64 eoff = out_final + row_base + (u64) i0 * 4u;
                    float prev = *(const float*) (dst + eoff);
                    float bv = *(const float*) (Bp + (u64) (g * nc + i0) * 4u);
                    float cv = *(const float*) (Cp + (u64) (g * nc + i0) * 4u);
                    float state = prev * dA + bv * x_dt;
                    sumf += state * cv;
                    *(float*) (dst + eoff) = state;
                }
            } else {
                for (u32 i0 = 0; i0 < nc; ++i0) {
                    u64 eoff = out_final + row_base + (u64) i0 * 4u;
                    float prev = *(const float*) (dst + eoff);
                    float bv = *(const float*) (Bp + (u64) (g * nc + i0) * 4u);
                    float cv = *(const float*) (Cp + (u64) (g * nc + i0) * 4u);
                    float dA = expf(dt_sp * Ap[(u64) h * nc + i0]);
                    float state = prev * dA + bv * x_dt;
                    sumf += state * cv;
                    *(float*) (dst + eoff) = state;
                }
            }
            u64 yoff = y_token_base + ((u64) h * nr + i1) * 4u;
            *(float*) (dst + yoff) = sumf;
        }
        if (K > 1u) {
            u32 slot = nt - 1u - i2;
            if (slot > 0u && slot < K) {
                u64 snap_base = s_off + ((u64) slot * ns + seq) * slot_bytes + (u64) h * head_nb2;
                for (u32 i1 = lane; i1 < nr; i1 += 32u) {
                    u64 row_base = ((u64) i1 * nc) * 4u;
                    for (u32 i0 = 0; i0 < nc; ++i0) {
                        u64 eoff = row_base + (u64) i0 * 4u;
                        *(float *) (dst + snap_base + eoff) = *(const float *) (dst + out_final + eoff);
                    }
                }
            }
        }
    }
    (void) state_elems;
"""))

    # RWKV_WKV6 F32
    out.append(emit_kernel("k_rwkv_wkv6_f32",
        ["const float * k", "const float * v", "const float * r",
         "const float * tf", "const float * td", "const float * state_in", "float * dst",
         "u32 S", "u32 H", "u32 T", "u32 ns", "u32 tseq"], """
    u32 lane = LID_X();
    u32 wg = WG_X();
    u32 h = wg % H;
    u32 seq = wg / H;
    if (seq >= ns) return;
    u64 C = (u64) S * H;
    u64 state_head = (u64) seq * (u64) S * C + (u64) h * S * S;  // in floats
    float * state_cur = dst + C * T + state_head;
    u64 t0 = (u64) seq * tseq;
    for (u32 j = lane; j < S; j += 32u) {
        for (u32 tl = 0; tl < tseq; ++tl) {
            u64 t = t0 + tl;
            const float * kp = k + t * C + (u64) h * S;
            const float * vp = v + t * C + (u64) h * S;
            const float * rp = r + t * C + (u64) h * S;
            const float * tdp = td + t * C + (u64) h * S;
            float * yp = dst + t * C + (u64) h * S;
            float yacc = 0.0f;
            float vj = vp[j];
            for (u32 i = 0; i < S; ++i) {
                float ki = kp[i];
                float ri = rp[i];
                float decay = tdp[i];
                float fan = tf[(u64) h * S + i];
                u64 sidx = (u64) i * S + j;
                float prev;
                if (tl == 0u) prev = state_in[state_head + sidx];
                else prev = state_cur[sidx];
                float kv = vj * ki;
                float temp = kv * fan + prev;
                yacc += temp * ri;
                state_cur[sidx] = prev * decay + kv;
            }
            yp[j] = yacc;
        }
    }
"""))

    # GATED_LINEAR_ATTN F32
    out.append(emit_kernel("k_gla_f32",
        ["const float * k", "const float * v", "const float * q",
         "const float * g", "const float * state_in", "float * dst",
         "u32 S", "u32 H", "u32 T", "u32 ns", "u32 tseq", "float scale"], """
    u32 lane = LID_X();
    u32 wg = WG_X();
    u32 h = wg % H;
    u32 seq = wg / H;
    if (seq >= ns) return;
    u64 C = (u64) S * H;
    u64 state_head = (u64) seq * (u64) S * C + (u64) h * S * S;
    float * state_cur = dst + C * T + state_head;
    u64 t0 = (u64) seq * tseq;
    for (u32 j = lane; j < S; j += 32u) {
        for (u32 tl = 0; tl < tseq; ++tl) {
            u64 t = t0 + tl;
            const float * kp = k + t * C + (u64) h * S;
            const float * vp = v + t * C + (u64) h * S;
            const float * qp = q + t * C + (u64) h * S;
            const float * gp = g + t * C + (u64) h * S;
            float * yp = dst + t * C + (u64) h * S;
            float yacc = 0.0f;
            float vj = vp[j];
            for (u32 i = 0; i < S; ++i) {
                float kv = vj * kp[i];
                float qv = qp[i] * scale;
                float gv = gp[i];
                u64 sidx = (u64) i * S + j;
                float prev = (tl == 0u) ? state_in[state_head + sidx] : state_cur[sidx];
                float temp = prev * gv + kv;
                yacc += temp * qv;
                state_cur[sidx] = temp;
            }
            yp[j] = yacc;
        }
    }
"""))

    # Fast LDS-Cached DPP RWKV_WKV6 for S=64:
    # 2 WGs/head (64 WGs for H=32 -> 100% CU saturation!), 4 warps/WG (128 thr) x 8 j-rows/warp = 32 j-rows/WG!
    # Caches BT=32 tokens of k, r, td in 24 KB LDS + 4 KB lds_y = 28 KB (2 WGs/CU) + 7-cycle DPP warp_sum4_dpp_!
    out.append(emit_kernel("k_rwkv_wkv6_fast64_lds_f32",
        ["const float * k", "const float * v", "const float * r",
         "const float * tf", "const float * td", "const float * state_in", "float * dst",
         "u32 H", "u32 T", "u32 ns", "u32 tseq"], r"""
    __attribute__((address_space(3), aligned(16))) static float lds_k[32 * 64];
    __attribute__((address_space(3), aligned(16))) static float lds_r[32 * 64];
    __attribute__((address_space(3), aligned(16))) static float lds_td[32 * 64];
    __attribute__((address_space(3), aligned(16))) static float lds_y[32 * 32];

    const u32 tid  = LID_X();
    const u32 lane = tid & 31u;
    const u32 wid  = tid >> 5;
    const u32 wg   = WG_X();
    const u32 jwg  = wg & 1u;
    const u32 hs   = wg >> 1;
    const u32 h    = hs % H;
    const u32 seq  = hs / H;
    if (seq >= ns) return;

    const u32 jbase_wg = jwg * 32u;
    const u32 jbase = jbase_wg + wid * 8u;
    const u64 C = (u64)64u * H;
    const u64 state_head = (u64)seq * 64u * C + (u64)h * 4096u;
    const float * sin_p = state_in + state_head;
    const float * tf_h  = tf + (u64)h * 64u;
    const float tfa = tf_h[lane], tfb = tf_h[lane + 32u];
    const float * r_a = sin_p + (u64)lane * 64u + jbase;
    const float * r_b = sin_p + (u64)(lane + 32u) * 64u + jbase;
    f32x4 sa0 = *(const f32x4 *)r_a, sa1 = *(const f32x4 *)(r_a + 4u);
    f32x4 sb0 = *(const f32x4 *)r_b, sb1 = *(const f32x4 *)(r_b + 4u);

    const u64 t0_seq = (u64)seq * tseq;
    const u32 ld_t0 = tid >> 4;          // 0..7 (4 passes -> 32 tokens)
    const u32 ld_c  = (tid & 15u) * 4u;  // 0..60 (4 floats/thr)

    for (u32 tl0 = 0u; tl0 < tseq; tl0 += 32u) {
        const u32 clen = (tl0 + 32u <= tseq) ? 32u : (tseq - tl0);
        #pragma unroll
        for (u32 p = 0u; p < 4u; ++p) {
            u32 bt = ld_t0 + p * 8u;
            if (bt < clen) {
                const u64 off = (t0_seq + tl0 + bt) * C + (u64)h * 64u + ld_c;
                *(__attribute__((address_space(3))) f32x4 *)(lds_k  + bt * 64u + ld_c) = *(const f32x4 *)(k  + off);
                *(__attribute__((address_space(3))) f32x4 *)(lds_r  + bt * 64u + ld_c) = *(const f32x4 *)(r  + off);
                *(__attribute__((address_space(3))) f32x4 *)(lds_td + bt * 64u + ld_c) = *(const f32x4 *)(td + off);
            }
        }
        BARRIER();

        for (u32 bt = 0u; bt < clen; ++bt) {
            const u64 voff = (t0_seq + tl0 + bt) * C + (u64)h * 64u + jbase;
            const f32x4 v0 = *(const f32x4 *)(v + voff);
            const f32x4 v1 = *(const f32x4 *)(v + voff + 4u);
            const float ka = lds_k[bt * 64u + lane],       kb = lds_k[bt * 64u + lane + 32u];
            const float ra = lds_r[bt * 64u + lane],       rb = lds_r[bt * 64u + lane + 32u];
            const float da = lds_td[bt * 64u + lane],      db = lds_td[bt * 64u + lane + 32u];
            const f32x4 kva0 = v0 * ka, kva1 = v1 * ka;
            const f32x4 kvb0 = v0 * kb, kvb1 = v1 * kb;
            const f32x4 p0 = (kva0 * tfa + sa0) * ra + (kvb0 * tfb + sb0) * rb;
            const f32x4 p1 = (kva1 * tfa + sa1) * ra + (kvb1 * tfb + sb1) * rb;
            sa0 = sa0 * da + kva0; sa1 = sa1 * da + kva1;
            sb0 = sb0 * db + kvb0; sb1 = sb1 * db + kvb1;
            float y0, y1, y2, y3, y4, y5, y6, y7;
            warp_sum4_dpp_(&y0, &y1, &y2, &y3, p0[0], p0[1], p0[2], p0[3]);
            warp_sum4_dpp_(&y4, &y5, &y6, &y7, p1[0], p1[1], p1[2], p1[3]);
            if (lane == 0u) {
                *(__attribute__((address_space(3))) f32x4 *)(lds_y + bt * 32u + wid * 8u)      = (f32x4){y0, y1, y2, y3};
                *(__attribute__((address_space(3))) f32x4 *)(lds_y + bt * 32u + wid * 8u + 4u) = (f32x4){y4, y5, y6, y7};
            }
        }
        BARRIER();

        // Coalesced f32x4 flush: 128 thr -> 2 passes of 16 tokens x 8 f32x4 = 32 cols
        {
            u32 ft0 = tid >> 3;          // 0..15
            u32 fc  = (tid & 7u) * 4u;   // 0..28
            #pragma unroll
            for (u32 p = 0u; p < 2u; ++p) {
                u32 bt = ft0 + p * 16u;
                if (bt < clen) {
                    const u64 off = (t0_seq + tl0 + bt) * C + (u64)h * 64u + jbase_wg + fc;
                    *(f32x4 *)(dst + off) = *(const __attribute__((address_space(3))) f32x4 *)(lds_y + bt * 32u + fc);
                }
            }
        }
        BARRIER();
    }

    float * scur_p = dst + C * T + state_head;
    *(f32x4 *)(scur_p + (u64)lane * 64u + jbase)              = sa0;
    *(f32x4 *)(scur_p + (u64)lane * 64u + jbase + 4u)         = sa1;
    *(f32x4 *)(scur_p + (u64)(lane + 32u) * 64u + jbase)      = sb0;
    *(f32x4 *)(scur_p + (u64)(lane + 32u) * 64u + jbase + 4u) = sb1;
""", attrs="amdgpu_flat_work_group_size(128, 128)"))

    # Fast LDS-Cached DPP RWKV_WKV7 for S=64:
    # 2 WGs/head (64 WGs for H=32 -> 100% CU saturation!), 4 warps/WG (128 thr) x 8 rows/warp = 32 rows/WG!
    # Caches BT=16 tokens of a, w, k, b, r in 20 KB LDS + 2 KB lds_y = 22 KB (2 WGs/CU) + 7-cycle DPP warp_sum4_dpp_!
    out.append(emit_kernel("k_rwkv_wkv7_fast64_lds_f32",
        ["const float * r", "const float * w", "const float * k",
         "const float * v", "const float * a", "const float * b",
         "const float * state_in", "float * dst",
         "u32 H", "u32 T", "u32 ns", "u32 tseq"], r"""
    __attribute__((address_space(3), aligned(16))) static float lds_a[16 * 64];
    __attribute__((address_space(3), aligned(16))) static float lds_w[16 * 64];
    __attribute__((address_space(3), aligned(16))) static float lds_k[16 * 64];
    __attribute__((address_space(3), aligned(16))) static float lds_b[16 * 64];
    __attribute__((address_space(3), aligned(16))) static float lds_r[16 * 64];
    __attribute__((address_space(3), aligned(16))) static float lds_y[16 * 32];

    const u32 tid  = LID_X();
    const u32 lane = tid & 31u;
    const u32 wid  = tid >> 5;
    const u32 wg   = WG_X();
    const u32 iwg  = wg & 1u;
    const u32 hs   = wg >> 1;
    const u32 h    = hs % H;
    const u32 seq  = hs / H;
    if (seq >= ns) return;

    const u32 ibase_wg = iwg * 32u;
    const u32 ibase = ibase_wg + wid * 8u;
    const u64 C = (u64)64u * H;
    const u64 state_head = (u64)seq * 64u * C + (u64)h * 4096u;
    const float * sin_p = state_in + state_head;
    const u32 j2 = lane * 2u;
    float s0a = sin_p[(ibase+0u)*64u+j2], s0b = sin_p[(ibase+0u)*64u+j2+1u];
    float s1a = sin_p[(ibase+1u)*64u+j2], s1b = sin_p[(ibase+1u)*64u+j2+1u];
    float s2a = sin_p[(ibase+2u)*64u+j2], s2b = sin_p[(ibase+2u)*64u+j2+1u];
    float s3a = sin_p[(ibase+3u)*64u+j2], s3b = sin_p[(ibase+3u)*64u+j2+1u];
    float s4a = sin_p[(ibase+4u)*64u+j2], s4b = sin_p[(ibase+4u)*64u+j2+1u];
    float s5a = sin_p[(ibase+5u)*64u+j2], s5b = sin_p[(ibase+5u)*64u+j2+1u];
    float s6a = sin_p[(ibase+6u)*64u+j2], s6b = sin_p[(ibase+6u)*64u+j2+1u];
    float s7a = sin_p[(ibase+7u)*64u+j2], s7b = sin_p[(ibase+7u)*64u+j2+1u];

    const u64 t0_seq = (u64)seq * tseq;
    const u32 ld_t0 = tid >> 4;          // 0..7 (2 passes -> 16 tokens)
    const u32 ld_c  = (tid & 15u) * 4u;  // 0..60

    for (u32 tl0 = 0u; tl0 < tseq; tl0 += 16u) {
        const u32 clen = (tl0 + 16u <= tseq) ? 16u : (tseq - tl0);
        #pragma unroll
        for (u32 p = 0u; p < 2u; ++p) {
            u32 bt = ld_t0 + p * 8u;
            if (bt < clen) {
                const u64 off = (t0_seq + tl0 + bt) * C + (u64)h * 64u + ld_c;
                *(__attribute__((address_space(3))) f32x4 *)(lds_a + bt * 64u + ld_c) = *(const f32x4 *)(a + off);
                *(__attribute__((address_space(3))) f32x4 *)(lds_w + bt * 64u + ld_c) = *(const f32x4 *)(w + off);
                *(__attribute__((address_space(3))) f32x4 *)(lds_k + bt * 64u + ld_c) = *(const f32x4 *)(k + off);
                *(__attribute__((address_space(3))) f32x4 *)(lds_b + bt * 64u + ld_c) = *(const f32x4 *)(b + off);
                *(__attribute__((address_space(3))) f32x4 *)(lds_r + bt * 64u + ld_c) = *(const f32x4 *)(r + off);
            }
        }
        BARRIER();

        for (u32 bt = 0u; bt < clen; ++bt) {
            const u64 voff = (t0_seq + tl0 + bt) * C + (u64)h * 64u + ibase;
            const f32x4 v0 = *(const f32x4 *)(v + voff);
            const f32x4 v1 = *(const f32x4 *)(v + voff + 4u);
            const u32 lidx = bt * 64u + j2;
            const float aa = lds_a[lidx], ab = lds_a[lidx + 1u];
            float sa0, sa1, sa2, sa3, sa4, sa5, sa6, sa7;
            warp_sum4_dpp_(&sa0, &sa1, &sa2, &sa3, aa*s0a + ab*s0b, aa*s1a + ab*s1b, aa*s2a + ab*s2b, aa*s3a + ab*s3b);
            warp_sum4_dpp_(&sa4, &sa5, &sa6, &sa7, aa*s4a + ab*s4b, aa*s5a + ab*s5b, aa*s6a + ab*s6b, aa*s7a + ab*s7b);
            const float wa = lds_w[lidx], wb = lds_w[lidx + 1u];
            const float ka = lds_k[lidx], kb = lds_k[lidx + 1u];
            const float ba = lds_b[lidx], bb = lds_b[lidx + 1u];
            const float ra = lds_r[lidx], rb = lds_r[lidx + 1u];
            s0a = s0a*wa + v0[0]*ka + sa0*ba; s0b = s0b*wb + v0[0]*kb + sa0*bb;
            s1a = s1a*wa + v0[1]*ka + sa1*ba; s1b = s1b*wb + v0[1]*kb + sa1*bb;
            s2a = s2a*wa + v0[2]*ka + sa2*ba; s2b = s2b*wb + v0[2]*kb + sa2*bb;
            s3a = s3a*wa + v0[3]*ka + sa3*ba; s3b = s3b*wb + v0[3]*kb + sa3*bb;
            s4a = s4a*wa + v1[0]*ka + sa4*ba; s4b = s4b*wb + v1[0]*kb + sa4*bb;
            s5a = s5a*wa + v1[1]*ka + sa5*ba; s5b = s5b*wb + v1[1]*kb + sa5*bb;
            s6a = s6a*wa + v1[2]*ka + sa6*ba; s6b = s6b*wb + v1[2]*kb + sa6*bb;
            s7a = s7a*wa + v1[3]*ka + sa7*ba; s7b = s7b*wb + v1[3]*kb + sa7*bb;
            float y0, y1, y2, y3, y4, y5, y6, y7;
            warp_sum4_dpp_(&y0, &y1, &y2, &y3, s0a*ra + s0b*rb, s1a*ra + s1b*rb, s2a*ra + s2b*rb, s3a*ra + s3b*rb);
            warp_sum4_dpp_(&y4, &y5, &y6, &y7, s4a*ra + s4b*rb, s5a*ra + s5b*rb, s6a*ra + s6b*rb, s7a*ra + s7b*rb);
            if (lane == 0u) {
                *(__attribute__((address_space(3))) f32x4 *)(lds_y + bt * 32u + wid * 8u)      = (f32x4){y0, y1, y2, y3};
                *(__attribute__((address_space(3))) f32x4 *)(lds_y + bt * 32u + wid * 8u + 4u) = (f32x4){y4, y5, y6, y7};
            }
        }
        BARRIER();

        {
            u32 ft = tid >> 3;         // 0..15
            u32 fc = (tid & 7u) * 4u;  // 0..28
            if (ft < clen) {
                const u64 off = (t0_seq + tl0 + ft) * C + (u64)h * 64u + ibase_wg + fc;
                *(f32x4 *)(dst + off) = *(const __attribute__((address_space(3))) f32x4 *)(lds_y + ft * 32u + fc);
            }
        }
        BARRIER();
    }

    float * scur_p = dst + C * T + state_head;
    scur_p[(ibase+0u)*64u+j2] = s0a; scur_p[(ibase+0u)*64u+j2+1u] = s0b;
    scur_p[(ibase+1u)*64u+j2] = s1a; scur_p[(ibase+1u)*64u+j2+1u] = s1b;
    scur_p[(ibase+2u)*64u+j2] = s2a; scur_p[(ibase+2u)*64u+j2+1u] = s2b;
    scur_p[(ibase+3u)*64u+j2] = s3a; scur_p[(ibase+3u)*64u+j2+1u] = s3b;
    scur_p[(ibase+4u)*64u+j2] = s4a; scur_p[(ibase+4u)*64u+j2+1u] = s4b;
    scur_p[(ibase+5u)*64u+j2] = s5a; scur_p[(ibase+5u)*64u+j2+1u] = s5b;
    scur_p[(ibase+6u)*64u+j2] = s6a; scur_p[(ibase+6u)*64u+j2+1u] = s6b;
    scur_p[(ibase+7u)*64u+j2] = s7a; scur_p[(ibase+7u)*64u+j2+1u] = s7b;
""", attrs="amdgpu_flat_work_group_size(128, 128)"))

    # RWKV_WKV7 F32
    out.append(emit_kernel("k_gla_fast128_v4_f32",
        ["const float * k", "const float * v", "const float * q", "const float * g", "const float * s_in",
         "float * dst", "u32 H", "u32 T", "u32 ns", "u32 nt", "float scale"], r"""
    const u32 lane = LID_X() & 31u;
    const u32 wid = LID_X() >> 5;
    const u32 wg = WG_X();
    const u32 jwg = wg & 7u;
    const u32 hs = wg >> 3;
    const u32 h = hs % H;
    const u32 seq = hs / H;
    if (seq >= ns) return;
    const u32 jbase = (jwg * 4u + wid) * 4u;
    const u32 c4 = lane * 4u;
    const u64 out_elems = (u64)128u * H * T;
    const float * s0_in = s_in + ((u64)seq * H + h) * 16384u;
    float * s0_out = dst + out_elems + ((u64)seq * H + h) * 16384u;
    f32x4 s0 = *(const f32x4 *)(s0_in + (u64)(jbase + 0u) * 128u + c4);
    f32x4 s1 = *(const f32x4 *)(s0_in + (u64)(jbase + 1u) * 128u + c4);
    f32x4 s2 = *(const f32x4 *)(s0_in + (u64)(jbase + 2u) * 128u + c4);
    f32x4 s3 = *(const f32x4 *)(s0_in + (u64)(jbase + 3u) * 128u + c4);
    const u32 t0 = seq * nt;
    for (u32 dt = 0u; dt < nt; ++dt) {
        const u64 base = ((u64)(t0 + dt) * H + h) * 128u;
        const f32x4 kv = *(const f32x4 *)(k + base + c4);
        const f32x4 qv = *(const f32x4 *)(q + base + c4);
        const f32x4 gv = *(const f32x4 *)(g + base + c4);
        const f32x4 vv = *(const f32x4 *)(v + base + jbase);
        s0 = s0 * gv + kv * vv[0];
        s1 = s1 * gv + kv * vv[1];
        s2 = s2 * gv + kv * vv[2];
        s3 = s3 * gv + kv * vv[3];
        float p0 = s0[0]*qv[0] + s0[1]*qv[1] + s0[2]*qv[2] + s0[3]*qv[3];
        float p1 = s1[0]*qv[0] + s1[1]*qv[1] + s1[2]*qv[2] + s1[3]*qv[3];
        float p2 = s2[0]*qv[0] + s2[1]*qv[1] + s2[2]*qv[2] + s2[3]*qv[3];
        float p3 = s3[0]*qv[0] + s3[1]*qv[1] + s3[2]*qv[2] + s3[3]*qv[3];
        float y0, y1, y2, y3;
        warp_sum4_dpp_(&y0, &y1, &y2, &y3, p0, p1, p2, p3);
        if (lane == 0u) {
            *(f32x4 *)(dst + base + jbase) = (f32x4){y0 * scale, y1 * scale, y2 * scale, y3 * scale};
        }
    }
    *(f32x4 *)(s0_out + (u64)(jbase + 0u) * 128u + c4) = s0;
    *(f32x4 *)(s0_out + (u64)(jbase + 1u) * 128u + c4) = s1;
    *(f32x4 *)(s0_out + (u64)(jbase + 2u) * 128u + c4) = s2;
    *(f32x4 *)(s0_out + (u64)(jbase + 3u) * 128u + c4) = s3;
"""))
    out.append(emit_kernel("k_rwkv_wkv7_f32",
        ["const float * r", "const float * w", "const float * k",
         "const float * v", "const float * a", "const float * b",
         "const float * state_in", "float * dst",
         "u32 S", "u32 H", "u32 T", "u32 ns", "u32 tseq"], """
    u32 lane = LID_X();
    u32 wg = WG_X();
    u32 h = wg % H;
    u32 seq = wg / H;
    if (seq >= ns) return;
    u64 C = (u64) S * H;
    u64 state_head = (u64) seq * (u64) S * C + (u64) h * S * S;
    float * state_cur = dst + C * T + state_head;
    u64 t0 = (u64) seq * tseq;
    for (u32 i = lane; i < S; i += 32u) {
        for (u32 tl = 0; tl < tseq; ++tl) {
            u64 t = t0 + tl;
            u64 base = t * C + (u64) h * S;
            const float * rp = r + base;
            const float * wp = w + base;
            const float * kp = k + base;
            const float * vp = v + base;
            const float * ap = a + base;
            const float * bp = b + base;
            float * yp = dst + base;
            u64 row = (u64) i * S;
            float vi = vp[i];
            float sa = 0.0f;
            for (u32 j = 0; j < S; ++j) {
                float prev = (tl == 0u) ? state_in[state_head + row + j] : state_cur[row + j];
                sa += ap[j] * prev;
            }
            float result = 0.0f;
            for (u32 j = 0; j < S; ++j) {
                float prev = (tl == 0u) ? state_in[state_head + row + j] : state_cur[row + j];
                float kv = vi * kp[j];
                float st = prev * wp[j] + kv + sa * bp[j];
                state_cur[row + j] = st;
                result += st * rp[j];
            }
            yp[i] = result;
        }
    }
"""))
    # Register-tiled fast RWKV_WKV6, GLA, RWKV_WKV7 for S in (64, 128) -> 100x-300x faster!
    for S_val in (64, 128):
        R_val = S_val // 4
        C_val = S_val // 32
        # RWKV_WKV6: ZERO LDS, ZERO BARRIERS! 4 warps/WG x 4 j-rows/warp = 16 j-rows/WG, 32 lanes split i!
        out.append(emit_kernel(f"k_rwkv_wkv6_fast{S_val}_f32",
            ["const float * k", "const float * v", "const float * r",
             "const float * tf", "const float * td", "const float * state_in", "float * dst",
             "u32 H", "u32 T", "u32 ns", "u32 tseq"], f"""
    const u32 tid = LID_X();
    const u32 lane = tid & 31u;
    const u32 wid = tid >> 5;
    const u32 wg = WG_X();
    const u32 j_tiles = {S_val // 16}u;
    const u32 j_tile = wg % j_tiles;
    const u32 h = (wg / j_tiles) % H;
    const u32 seq = wg / (j_tiles * H);
    if (seq >= ns) return;
    const u32 jbase = j_tile * 16u + wid * 4u;
    const u64 C = (u64) {S_val}u * H;
    const u64 state_head = (u64) seq * (u64) {S_val}u * C + (u64) h * {S_val * S_val}u;
    const float * sin_p = state_in + state_head;
    float * scur_p = dst + C * T + state_head;
    const float * tf_h = tf + (u64) h * {S_val}u;
    float s0[{C_val}], s1[{C_val}], s2[{C_val}], s3[{C_val}], tf_r[{C_val}];
    #pragma unroll
    for (u32 c = 0u; c < {C_val}u; ++c) {{
        u32 i = lane + c * 32u;
        tf_r[c] = tf_h[i];
        s0[c] = sin_p[(u64)i * {S_val}u + jbase + 0u];
        s1[c] = sin_p[(u64)i * {S_val}u + jbase + 1u];
        s2[c] = sin_p[(u64)i * {S_val}u + jbase + 2u];
        s3[c] = sin_p[(u64)i * {S_val}u + jbase + 3u];
    }}
    const u64 t0 = (u64) seq * tseq;
    for (u32 tl = 0u; tl < tseq; ++tl) {{
        const u64 off = (t0 + tl) * C + (u64) h * {S_val}u;
        const float v0 = v[off + jbase + 0u], v1 = v[off + jbase + 1u];
        const float v2 = v[off + jbase + 2u], v3 = v[off + jbase + 3u];
        float p0 = 0.0f, p1 = 0.0f, p2 = 0.0f, p3 = 0.0f;
        #pragma unroll
        for (u32 c = 0u; c < {C_val}u; ++c) {{
            u32 i = lane + c * 32u;
            float ki = k[off + i], ri = r[off + i], tdi = td[off + i], tfi = tf_r[c];
            float kv0 = v0 * ki, kv1 = v1 * ki, kv2 = v2 * ki, kv3 = v3 * ki;
            p0 += (kv0 * tfi + s0[c]) * ri; s0[c] = s0[c] * tdi + kv0;
            p1 += (kv1 * tfi + s1[c]) * ri; s1[c] = s1[c] * tdi + kv1;
            p2 += (kv2 * tfi + s2[c]) * ri; s2[c] = s2[c] * tdi + kv2;
            p3 += (kv3 * tfi + s3[c]) * ri; s3[c] = s3[c] * tdi + kv3;
        }}
        float y0, y1, y2, y3;
        warp_sum4_dpp_(&y0, &y1, &y2, &y3, p0, p1, p2, p3);
        if (lane == 0u) {{
            dst[off + jbase + 0u] = y0; dst[off + jbase + 1u] = y1;
            dst[off + jbase + 2u] = y2; dst[off + jbase + 3u] = y3;
        }}
    }}
    #pragma unroll
    for (u32 c = 0u; c < {C_val}u; ++c) {{
        u32 i = lane + c * 32u;
        scur_p[(u64)i * {S_val}u + jbase + 0u] = s0[c];
        scur_p[(u64)i * {S_val}u + jbase + 1u] = s1[c];
        scur_p[(u64)i * {S_val}u + jbase + 2u] = s2[c];
        scur_p[(u64)i * {S_val}u + jbase + 3u] = s3[c];
    }}
"""))
        # GLA: 128 thr/WG (4 warps split i, 32 lanes = 32 contiguous j cols), state in R_val VGPRs!
        out.append(emit_kernel(f"k_gla_fast{S_val}_f32",
            ["const float * k", "const float * v", "const float * q",
             "const float * g", "const float * state_in", "float * dst",
             "u32 H", "u32 T", "u32 ns", "u32 tseq", "float scale"], f"""
    __attribute__((address_space(3), aligned(16))) static float lds_y[128];
    const u32 tid = LID_X();
    const u32 lane = tid & 31u;
    const u32 wid = tid >> 5;
    const u32 wg = WG_X();
    const u32 j_tiles = {S_val // 32}u;
    const u32 j_tile = wg % j_tiles;
    const u32 h = (wg / j_tiles) % H;
    const u32 seq = wg / (j_tiles * H);
    if (seq >= ns) return;
    const u32 j = j_tile * 32u + lane;
    const u32 i_base = wid * {R_val}u;
    const u64 C = (u64) {S_val}u * H;
    const u64 state_head = (u64) seq * (u64) {S_val}u * C + (u64) h * {S_val * S_val}u;
    const float * sin_p = state_in + state_head;
    float * scur_p = dst + C * T + state_head;
    float st[{R_val}];
    #pragma unroll
    for (u32 ri = 0u; ri < {R_val}u; ++ri) {{
        st[ri] = sin_p[(u64)(i_base + ri) * {S_val}u + j];
    }}
    const u64 t0 = (u64) seq * tseq;
    for (u32 tl = 0u; tl < tseq; ++tl) {{
        const u64 off = (t0 + tl) * C + (u64) h * {S_val}u;
        const float * kp = k + off + i_base;
        const float * qp = q + off + i_base;
        const float * gp = g + off + i_base;
        const float vj = v[off + j];
        float yacc = 0.0f;
        #pragma unroll 4
        for (u32 ri = 0u; ri < {R_val}u; ++ri) {{
            float ns_ = st[ri] * gp[ri] + vj * kp[ri];
            st[ri] = ns_;
            yacc += ns_ * qp[ri];
        }}
        lds_y[wid * 32u + lane] = yacc * scale;
        BARRIER();
        if (wid == 0u) {{
            dst[off + j] = lds_y[lane] + lds_y[32u + lane] + lds_y[64u + lane] + lds_y[96u + lane];
        }}
        BARRIER();
    }}
    #pragma unroll
    for (u32 ri = 0u; ri < {R_val}u; ++ri) {{
        scur_p[(u64)(i_base + ri) * {S_val}u + j] = st[ri];
    }}
"""))
        # RWKV_WKV7: ZERO LDS, ZERO BARRIERS! 4 rows i per warp + warp_sum4_ (4x fewer DRAM reads of a,w,k,b,r!)
        out.append(emit_kernel(f"k_rwkv_wkv7_fast{S_val}_f32",
            ["const float * r", "const float * w", "const float * k",
             "const float * v", "const float * a", "const float * b",
             "const float * state_in", "float * dst",
             "u32 H", "u32 T", "u32 ns", "u32 tseq"], f"""
    const u32 tid = LID_X();
    const u32 lane = tid & 31u;
    const u32 wid = tid >> 5;
    const u32 wg = WG_X();
    const u32 r_tiles = {S_val // 16}u;
    const u32 r_tile = wg % r_tiles;
    const u32 h = (wg / r_tiles) % H;
    const u32 seq = wg / (r_tiles * H);
    if (seq >= ns) return;
    const u32 ibase = r_tile * 16u + wid * 4u;
    const u64 C = (u64) {S_val}u * H;
    const u64 state_head = (u64) seq * (u64) {S_val}u * C + (u64) h * {S_val * S_val}u;
    const float * sin_p = state_in + state_head;
    float * scur_p = dst + C * T + state_head;
    float s0[{C_val}], s1[{C_val}], s2[{C_val}], s3[{C_val}];
    #pragma unroll
    for (u32 c = 0u; c < {C_val}u; ++c) {{
        u32 j = lane + c * 32u;
        s0[c] = sin_p[(u64)(ibase + 0u) * {S_val}u + j];
        s1[c] = sin_p[(u64)(ibase + 1u) * {S_val}u + j];
        s2[c] = sin_p[(u64)(ibase + 2u) * {S_val}u + j];
        s3[c] = sin_p[(u64)(ibase + 3u) * {S_val}u + j];
    }}
    const u64 t0 = (u64) seq * tseq;
    for (u32 tl = 0u; tl < tseq; ++tl) {{
        const u64 base = (t0 + tl) * C + (u64) h * {S_val}u;
        const float v0 = v[base + ibase + 0u], v1 = v[base + ibase + 1u];
        const float v2 = v[base + ibase + 2u], v3 = v[base + ibase + 3u];
        float pa0 = 0.0f, pa1 = 0.0f, pa2 = 0.0f, pa3 = 0.0f;
        #pragma unroll
        for (u32 c = 0u; c < {C_val}u; ++c) {{
            float aj = a[base + lane + c * 32u];
            pa0 += aj * s0[c]; pa1 += aj * s1[c]; pa2 += aj * s2[c]; pa3 += aj * s3[c];
        }}
        float sa0, sa1, sa2, sa3;
        warp_sum4_dpp_(&sa0, &sa1, &sa2, &sa3, pa0, pa1, pa2, pa3);
        float pr0 = 0.0f, pr1 = 0.0f, pr2 = 0.0f, pr3 = 0.0f;
        #pragma unroll
        for (u32 c = 0u; c < {C_val}u; ++c) {{
            u32 j = lane + c * 32u;
            float wj = w[base + j], kj = k[base + j], bj = b[base + j], rj = r[base + j];
            s0[c] = s0[c] * wj + v0 * kj + sa0 * bj; pr0 += s0[c] * rj;
            s1[c] = s1[c] * wj + v1 * kj + sa1 * bj; pr1 += s1[c] * rj;
            s2[c] = s2[c] * wj + v2 * kj + sa2 * bj; pr2 += s2[c] * rj;
            s3[c] = s3[c] * wj + v3 * kj + sa3 * bj; pr3 += s3[c] * rj;
        }}
        float y0, y1, y2, y3;
        warp_sum4_dpp_(&y0, &y1, &y2, &y3, pr0, pr1, pr2, pr3);
        if (lane == 0u) {{
            dst[base + ibase + 0u] = y0; dst[base + ibase + 1u] = y1;
            dst[base + ibase + 2u] = y2; dst[base + ibase + 3u] = y3;
        }}
    }}
    #pragma unroll
    for (u32 c = 0u; c < {C_val}u; ++c) {{
        u32 j = lane + c * 32u;
        scur_p[(u64)(ibase + 0u) * {S_val}u + j] = s0[c];
        scur_p[(u64)(ibase + 1u) * {S_val}u + j] = s1[c];
        scur_p[(u64)(ibase + 2u) * {S_val}u + j] = s2[c];
        scur_p[(u64)(ibase + 3u) * {S_val}u + j] = s3[c];
    }}
"""))
    return out



def emit_gdn_fast_kernel():
    out = []
    # Register-tiled fast GDN for S in (64, 128) and kda in (0, 1).
    # ZERO BARRIERS, ZERO LDS: q_t and k_t are loaded directly from L1-cached global memory!
    for S_val in (64, 128):
        C = S_val // 32
        R = 4
        wgs_per_head = S_val // (4 * R)
        for kda_val in (0, 1):
            lines = []
            lines.append(f"""
    const u32 tid = LID_X();
    const u32 lane = tid & 31u;
    const u32 wid = tid >> 5;
    const u32 wg = WG_X();
    const u32 wgs_per_head = {wgs_per_head}u;
    const u32 h = (wg / wgs_per_head) % H;
    const u32 seq = wg / (wgs_per_head * H);
    if (seq >= ns) return;
    const u32 rb = (wg % wgs_per_head) * 4u + wid;
    const u32 jbase = rb * 4u;
    const u32 iq1 = h % neq1;
    const u32 ik1 = h % nek1;
    const u32 iq3 = seq / rq3;
    const u32 ik3 = seq / rk3;
    const u32 S = {S_val}u;
    const u64 attn_elems = (u64) S * H * nt * ns;
    float * out_p = (float *) dst;
    float * s_out = state_dst ? (state_dst + (u64) seq * state_seq_stride + (u64) h * (u64) S * S) : (out_p + attn_elems + ((u64) seq * H + h) * (u64) S * S);
    const float * s_in = state_in + (u64) seq * state_seq_stride + (u64) h * S * S;
    const u8 * q_seq = q + (u64) iq3 * q_nb3 + (u64) iq1 * q_nb1;
    const u8 * k_seq = k + (u64) ik3 * k_nb3 + (u64) ik1 * k_nb1;
    const u8 * v_seq = v + (u64) seq * v_nb3 + (u64) h * v_nb1;
    const u8 * g_seq = g + (u64) seq * g_nb3 + (u64) h * g_nb1;
    const u8 * b_seq = beta + (u64) seq * b_nb3 + (u64) h * b_nb1;
    const float scale = 1.0f / sqrtf((float) {S_val}u);
""")
            if S_val == 128 and kda_val == 0:
                lines.append("""    const u32 c4 = lane * 4u;
    f32x4 s0 = *(const f32x4 *)(s_in + (u64)(jbase + 0u) * 128u + c4);
    f32x4 s1 = *(const f32x4 *)(s_in + (u64)(jbase + 1u) * 128u + c4);
    f32x4 s2 = *(const f32x4 *)(s_in + (u64)(jbase + 2u) * 128u + c4);
    f32x4 s3 = *(const f32x4 *)(s_in + (u64)(jbase + 3u) * 128u + c4);
    for (u32 t = 0u; t < nt; ++t) {
        const f32x4 qv = *(const f32x4 *)(q_seq + (u64) t * q_nb2 + c4 * 4u);
        const f32x4 kv = *(const f32x4 *)(k_seq + (u64) t * k_nb2 + c4 * 4u);
        const f32x4 vv = *(const f32x4 *)(v_seq + (u64) t * v_nb2 + jbase * 4u);
        const float gv = *(const float *)(g_seq + (u64) t * g_nb2);
        const float bv = *(const float *)(b_seq + (u64) t * b_nb2);
        const float gsc = fast_expf_(gv);
        s0 *= gsc; s1 *= gsc; s2 *= gsc; s3 *= gsc;
        float pk0 = s0[0]*kv[0] + s0[1]*kv[1] + s0[2]*kv[2] + s0[3]*kv[3];
        float pk1 = s1[0]*kv[0] + s1[1]*kv[1] + s1[2]*kv[2] + s1[3]*kv[3];
        float pk2 = s2[0]*kv[0] + s2[1]*kv[1] + s2[2]*kv[2] + s2[3]*kv[3];
        float pk3 = s3[0]*kv[0] + s3[1]*kv[1] + s3[2]*kv[2] + s3[3]*kv[3];
        float sk0, sk1, sk2, sk3;
        warp_sum4_dpp_(&sk0, &sk1, &sk2, &sk3, pk0, pk1, pk2, pk3);
        const float d0 = (vv[0] - sk0) * bv;
        const float d1 = (vv[1] - sk1) * bv;
        const float d2 = (vv[2] - sk2) * bv;
        const float d3 = (vv[3] - sk3) * bv;
        s0 += kv * d0; s1 += kv * d1; s2 += kv * d2; s3 += kv * d3;
        float pq0 = s0[0]*qv[0] + s0[1]*qv[1] + s0[2]*qv[2] + s0[3]*qv[3];
        float pq1 = s1[0]*qv[0] + s1[1]*qv[1] + s1[2]*qv[2] + s1[3]*qv[3];
        float pq2 = s2[0]*qv[0] + s2[1]*qv[1] + s2[2]*qv[2] + s2[3]*qv[3];
        float pq3 = s3[0]*qv[0] + s3[1]*qv[1] + s3[2]*qv[2] + s3[3]*qv[3];
        float sq0, sq1, sq2, sq3;
        warp_sum4_dpp_(&sq0, &sq1, &sq2, &sq3, pq0, pq1, pq2, pq3);
        if (lane == 0u) {
            float * y_t = out_p + (((u64) seq * nt + t) * H + h) * 128u + jbase;
            *(f32x4 *) y_t = (f32x4){sq0 * scale, sq1 * scale, sq2 * scale, sq3 * scale};
        }
    }
    *(f32x4 *)(s_out + (u64)(jbase + 0u) * 128u + c4) = s0;
    *(f32x4 *)(s_out + (u64)(jbase + 1u) * 128u + c4) = s1;
    *(f32x4 *)(s_out + (u64)(jbase + 2u) * 128u + c4) = s2;
    *(f32x4 *)(s_out + (u64)(jbase + 3u) * 128u + c4) = s3;""")
            else:
                for r in range(R):
                    lines.append(f"    const float * srow{r} = s_in + (u64) (jbase + {r}u) * {S_val}u;")
                for r in range(R):
                    for c in range(C):
                        lines.append(f"    float s{r}{c} = srow{r}[lane + {32*c}u];")
                lines.append("""
    for (u32 t = 0; t < nt; ++t) {
        const float * q_t = (const float *) (q_seq + (u64) t * q_nb2);
        const float * k_t = (const float *) (k_seq + (u64) t * k_nb2);
        const float * v_t = (const float *) (v_seq + (u64) t * v_nb2);
        const float * g_t = (const float *) (g_seq + (u64) t * g_nb2);
        const float * b_t = (const float *) (b_seq + (u64) t * b_nb2);
        const float bv = b_t[0];
""")
                for c in range(C):
                    lines.append(f"        const float q{c} = q_t[lane + {32*c}u];")
                    lines.append(f"        const float k{c} = k_t[lane + {32*c}u];")
                if kda_val == 0:
                    lines.append("        const float gsc = fast_expf_(g_t[0]);")
                    for r in range(R):
                        for c in range(C):
                            lines.append(f"        s{r}{c} *= gsc;")
                else:
                    for c in range(C):
                        lines.append(f"        const float g{c} = fast_expf_(g_t[lane + {32*c}u]);")
                    for r in range(R):
                        for c in range(C):
                            lines.append(f"        s{r}{c} *= g{c};")
                for r in range(R):
                    terms = " + ".join(f"s{r}{c} * k{c}" for c in range(C))
                    lines.append(f"        float pk{r} = {terms};")
                lines.append("        float sk0, sk1, sk2, sk3;")
                lines.append("        warp_sum4_(&sk0, &sk1, &sk2, &sk3, pk0, pk1, pk2, pk3, lane);")
                lines.append("        const f32x4 vv = *(const f32x4 *) (v_t + jbase);")
                for r in range(R):
                    lines.append(f"        const float d{r} = (vv[{r}] - sk{r}) * bv;")
                for r in range(R):
                    for c in range(C):
                        lines.append(f"        s{r}{c} += k{c} * d{r};")
                for r in range(R):
                    terms = " + ".join(f"s{r}{c} * q{c}" for c in range(C))
                    lines.append(f"        float pq{r} = {terms};")
                lines.append("        float sq0, sq1, sq2, sq3;")
                lines.append("        warp_sum4_(&sq0, &sq1, &sq2, &sq3, pq0, pq1, pq2, pq3, lane);")
                lines.append("        if (lane == 0u) {")
                lines.append(f"            float * y_t = out_p + (((u64) seq * nt + t) * H + h) * {S_val}u + jbase;")
                lines.append("            *(f32x4 *) y_t = (f32x4){sq0 * scale, sq1 * scale, sq2 * scale, sq3 * scale};")
                lines.append("        }")
                lines.append("    }")
                for r in range(R):
                    lines.append(f"    float * drow{r} = s_out + (u64) (jbase + {r}u) * {S_val}u;")
                for r in range(R):
                    for c in range(C):
                        lines.append(f"    drow{r}[lane + {32*c}u] = s{r}{c};")
            body = "\n".join(lines)
            params = ["const u8 * q", "const u8 * k", "const u8 * v",
                      "const u8 * g", "const u8 * beta", "const float * state_in",
                      "u8 * dst", "float * state_dst",
                      "u32 H", "u32 nt", "u32 ns", "u32 neq1", "u32 nek1", "u32 rq3", "u32 rk3",
                      "u64 state_seq_stride",
                      "u64 q_nb1", "u64 q_nb2", "u64 q_nb3",
                      "u64 k_nb1", "u64 k_nb2", "u64 k_nb3",
                      "u64 v_nb1", "u64 v_nb2", "u64 v_nb3",
                      "u64 g_nb1", "u64 g_nb2", "u64 g_nb3",
                      "u64 b_nb1", "u64 b_nb2", "u64 b_nb3"]
            kname = f"k_gated_delta_net_fast_s{S_val}" if kda_val == 0 else f"k_gated_delta_net_fast_s{S_val}_kda"
            out.append(emit_kernel(kname, params, body))

    return out

def emit_gdn_kernel():
    out = []
    out.append(emit_kernel("k_gated_delta_net",
        ["const u8 * q", "const u8 * k", "const u8 * v",
         "const u8 * g", "const u8 * beta", "const u8 * state_in",
         "const u8 * pk", "const u8 * pv", "const u8 * pgb", "const u8 * n_rep",
         "u8 * dst",
         "u32 qkv_type", "u32 S", "u32 H", "u32 nt", "u32 ns",
         "u32 K", "u32 kda", "u32 neq1", "u32 nek1", "u32 rq3", "u32 rk3",
         "i32 n_pend", "u32 keep", "u32 has_replay",
         "u64 state_seq_stride",
         "u64 q_nb1", "u64 q_nb2", "u64 q_nb3",
         "u64 k_nb1", "u64 k_nb2", "u64 k_nb3",
         "u64 v_nb1", "u64 v_nb2", "u64 v_nb3",
         "u64 g_nb1", "u64 g_nb2", "u64 g_nb3",
         "u64 b_nb1", "u64 b_nb2", "u64 b_nb3",
         "u64 pk_nb1", "u64 pk_nb2", "u64 pk_nb3",
         "u64 pv_nb1", "u64 pv_nb2", "u64 pv_nb3",
         "u64 pgb_nb1", "u64 pgb_nb2", "u64 pgb_nb3"], """
    u32 lane = LID_X();
    u32 wg = WG_X();
    u32 h = wg % H;
    u32 seq = wg / H;
    if (seq >= ns) return;
    u32 iq1 = h % neq1;
    u32 ik1 = h % nek1;
    u32 iq3 = seq / rq3;
    u32 ik3 = seq / rk3;
    u64 attn_elems = (u64) S * H * nt * ns;
    u64 snap_stride = (u64) S * S * H * ns;
    float * out = (float *) dst;
    float * s_out = out + attn_elems + ((u64) seq * H + h) * S * S;
    const float * s_in = (const float *) state_in + (u64) seq * state_seq_stride + (u64) h * S * S;
    const u32 esz = (qkv_type == 0u) ? 4u : 2u;
    float scale = 1.0f / sqrtf((float) S);

    // initial state into slot 0 (used as in-place working buffer)
    for (u32 j = lane; j < S; j += 32u) {
        for (u32 i = 0; i < S; ++i) s_out[(u64) j * S + i] = s_in[(u64) j * S + i];
    }

    const u8 * pk_seq = pk + (u64) seq * pk_nb3 + (u64) ik1 * pk_nb1;
    const u8 * pv_seq = pv + (u64) seq * pv_nb3 + (u64) h * pv_nb1;
    const u8 * pgb_seq = pgb + (u64) seq * pgb_nb3 + (u64) h * pgb_nb1;
    const i32 * nrep_p = (const i32 *) n_rep;
    i32 n_r = 0;
    if (has_replay) n_r = nrep_p[seq];

    // replay pending tokens
    if (has_replay) {
        for (i32 t = 0; t < n_r; ++t) {
            const float * kd = (const float *) (pk_seq + (u64) t * pk_nb2);
            const float * vd = (const float *) (pv_seq + (u64) t * pv_nb2);
            const float * gd = (const float *) (pgb_seq + (u64) t * pgb_nb2);
            float beta_val = *(const float *) (pgb_seq + (u64) (n_pend + t) * pgb_nb2);
            for (u32 j = lane; j < S; j += 32u) {
                float * row = s_out + (u64) j * S;
                if (kda) {
                    for (u32 i = 0; i < S; ++i) row[i] *= expf(gd[i]);
                } else {
                    float sc = expf(gd[0]);
                    for (u32 i = 0; i < S; ++i) row[i] *= sc;
                }
                float sum = 0.0f;
                for (u32 i = 0; i < S; ++i) sum += row[i] * kd[i];
                float delta = (vd[j] - sum) * beta_val;
                for (u32 i = 0; i < S; ++i) row[i] += kd[i] * delta;
            }
        }
    }

    const u8 * q_seq = q + (u64) iq3 * q_nb3 + (u64) iq1 * q_nb1;
    const u8 * k_seq = k + (u64) ik3 * k_nb3 + (u64) ik1 * k_nb1;
    const u8 * v_seq = v + (u64) seq * v_nb3 + (u64) h * v_nb1;
    const u8 * g_seq = g + (u64) seq * g_nb3 + (u64) h * g_nb1;
    const u8 * b_seq = beta + (u64) seq * b_nb3 + (u64) h * b_nb1;

    for (u32 t = 0; t < nt; ++t) {
        const u8 * q_t = q_seq + (u64) t * q_nb2;
        const u8 * k_t = k_seq + (u64) t * k_nb2;
        const u8 * v_t = v_seq + (u64) t * v_nb2;
        const u8 * g_t = g_seq + (u64) t * g_nb2;
        float beta_val = *(const float *) (b_seq + (u64) t * b_nb2);
        float * y_t = out + (((u64) seq * nt + t) * H + h) * S;
        for (u32 j = lane; j < S; j += 32u) {
            float * row = s_out + (u64) j * S;
            if (kda) {
                for (u32 i = 0; i < S; ++i) row[i] *= expf(*(const float *) (g_t + (u64) i * 4u));
            } else {
                float sc = expf(*(const float *) g_t);
                for (u32 i = 0; i < S; ++i) row[i] *= sc;
            }
            float sum = 0.0f;
            for (u32 i = 0; i < S; ++i) {
                float ki = load_float_type(k_t, (u64) i * esz, qkv_type);
                sum += row[i] * ki;
            }
            float vj = load_float_type(v_t, (u64) j * esz, qkv_type);
            float delta = (vj - sum) * beta_val;
            for (u32 i = 0; i < S; ++i) {
                float ki = load_float_type(k_t, (u64) i * esz, qkv_type);
                row[i] += ki * delta;
            }
            float qsum = 0.0f;
            for (u32 i = 0; i < S; ++i) {
                float qi = load_float_type(q_t, (u64) i * esz, qkv_type);
                qsum += row[i] * qi;
            }
            y_t[j] = qsum * scale;
            if (K > 1u) {
                u32 slot = nt - 1u - t;
                if (slot < K) {
                    float * snap = out + attn_elems + (u64) slot * snap_stride
                                 + ((u64) seq * H + h) * S * S + (u64) j * S;
                    for (u32 i = 0; i < S; ++i) snap[i] = row[i];
                }
            }
        }
    }
    if (has_replay && keep != 0u) {
        for (u32 j = lane; j < S; j += 32u) {
            for (u32 i = 0; i < S; ++i) s_out[(u64) j * S + i] = s_in[(u64) j * S + i];
        }
        for (i32 t = 0; t < n_r; ++t) {
            const float * kd = (const float *) (pk_seq + (u64) t * pk_nb2);
            const float * vd = (const float *) (pv_seq + (u64) t * pv_nb2);
            const float * gd = (const float *) (pgb_seq + (u64) t * pgb_nb2);
            float beta_val = *(const float *) (pgb_seq + (u64) (n_pend + t) * pgb_nb2);
            for (u32 j = lane; j < S; j += 32u) {
                float * row = s_out + (u64) j * S;
                if (kda) {
                    for (u32 i = 0; i < S; ++i) row[i] *= expf(gd[i]);
                } else {
                    float sc = expf(gd[0]);
                    for (u32 i = 0; i < S; ++i) row[i] *= sc;
                }
                float sum = 0.0f;
                for (u32 i = 0; i < S; ++i) sum += row[i] * kd[i];
                float delta = (vd[j] - sum) * beta_val;
                for (u32 i = 0; i < S; ++i) row[i] += kd[i] * delta;
            }
        }
    }
"""))
    return out


def emit_lightning_indexer_kernels():
    out = []
    # Fast WMMA LIGHTNING_INDEXER for hsk==128, F32 K (BM=64 KV x BN=128 tokens, 8 warps=256 thr, TM=2, TN=2):
    # Loads K[64x128] ONCE into 16 KB LDS across ALL nh<=16 heads (8x fewer K reads!),
    # 32 KB LDS -> 2 WGs/CU (16 warps/CU), low VGPRs (~140), hoisted epilogue pointers!
    out.append(emit_kernel("k_lightning_indexer_wmma_h128_f32",
        ["const u8 * q", "const u8 * k", "const u8 * w", "const u8 * m", "u8 * dst",
         "u32 hsk", "u32 nh", "u32 nb_tokens", "u32 n_streams", "u32 n_kv", "u32 m_ne3",
         "u64 q_nb1", "u64 q_nb2", "u64 q_nb3",
         "u64 k_nb2", "u64 k_nb3",
         "u64 w_nb1", "u64 w_nb3",
         "u64 m_nb1", "u64 m_nb3",
         "u64 dst_nb0", "u64 dst_nb1", "u64 dst_nb3"], r"""
    __attribute__((address_space(3), aligned(16))) static f16   lds_k[64 * 128];
    __attribute__((address_space(3), aligned(16))) static f16   lds_q[128 * 32];
    __attribute__((address_space(3), aligned(16))) static float lds_w[16 * 128];
    const u32 tid  = LID_X();
    const u32 wid  = tid >> 5;
    const u32 lane = tid & 31u;
    const u32 kv_tile  = WG_X();
    const u32 tok_tile = WG_Y();
    const u32 st       = WG_Z();
    const u32 wm = wid & 1u;   // 0..1 -> 2 x 32 = 64 KV rows (TM=2)
    const u32 wn = wid >> 1;   // 0..3 -> 4 x 32 = 128 tokens (TN=2)
    const u32 lrc = lane & 15u, lh = lane >> 4;

    // 1. Load entire K[64 x 128] ONCE into lds_k (bk128 f16, 16 KB): 256 thr x 4 passes
    {
        u32 kr0 = tid >> 4;   // 0..15 (4 passes -> 64 rows)
        u32 kc8 = tid & 15u;  // 0..15 (8 floats each = 128)
        #pragma clang loop unroll(disable)
        for (u32 p = 0u; p < 4u; ++p) {
            u32 rl = kr0 + p * 16u;
            u32 ik = kv_tile * 64u + rl;
            u32x4 vk = {0,0,0,0};
            if (ik < n_kv) {
                const float * kp = (const float *)(k + (u64)ik * k_nb2 + (u64)st * k_nb3) + kc8 * 8u;
                f32x4 a0 = *(const f32x4 *)kp, a1 = *(const f32x4 *)(kp + 4u);
                vk = (u32x4){pack_f16x2_(a0[0],a0[1]), pack_f16x2_(a0[2],a0[3]),
                             pack_f16x2_(a1[0],a1[1]), pack_f16x2_(a1[2],a1[3])};
            }
            *(__attribute__((address_space(3))) u32x4 *)(lds_k + rl * 128u + (kc8 ^ (rl & 15u)) * 8u) = vk;
        }
    }
    // 2. Cache W[nh, 128] in lds_w (nh <= 16 -> 8 KB)
    {
        const u32 wtot = nh * 128u;
        for (u32 idx = tid; idx < wtot; idx += 256u) {
            u32 h = idx >> 7;
            u32 tl = idx & 127u;
            u32 tok = tok_tile * 128u + tl;
            lds_w[idx] = (tok < nb_tokens) ? *(const float *)(w + (u64)tok * w_nb1 + (u64)st * w_nb3 + (u64)h * 4u) : 0.0f;
        }
    }
    BARRIER();

    f32x8 sum_0_0 = {0,0,0,0,0,0,0,0}, sum_0_1 = {0,0,0,0,0,0,0,0};
    f32x8 sum_1_0 = {0,0,0,0,0,0,0,0}, sum_1_1 = {0,0,0,0,0,0,0,0};
    const u32 qr0 = tid >> 2;  // 0..63 (2 passes -> 128 tokens)
    const u32 qc8 = tid & 3u;  // 0..3  (8 floats each = 32)
    for (u32 h = 0u; h < nh; ++h) {
        f32x8 dot_0_0 = {0,0,0,0,0,0,0,0}, dot_0_1 = {0,0,0,0,0,0,0,0};
        f32x8 dot_1_0 = {0,0,0,0,0,0,0,0}, dot_1_1 = {0,0,0,0,0,0,0,0};
        const u8 * q_hst = q + (u64)h * q_nb1 + (u64)st * q_nb3;
        #pragma clang loop unroll(disable)
        for (u32 kb = 0u; kb < 128u; kb += 32u) {
            const u32 d0 = kb + qc8 * 8u;
            #pragma unroll
            for (u32 p = 0u; p < 2u; ++p) {
                u32 rl = qr0 + p * 64u;
                u32 tok = tok_tile * 128u + rl;
                u32x4 vq = {0,0,0,0};
                if (tok < nb_tokens) {
                    const float * qp = (const float *)(q_hst + (u64)tok * q_nb2) + d0;
                    f32x4 a0 = *(const f32x4 *)qp, a1 = *(const f32x4 *)(qp + 4u);
                    vq = (u32x4){pack_f16x2_(a0[0],a0[1]), pack_f16x2_(a0[2],a0[3]),
                                 pack_f16x2_(a1[0],a1[1]), pack_f16x2_(a1[2],a1[3])};
                }
                u32 sw = (rl >> 2) & 3u;
                *(__attribute__((address_space(3))) u32x4 *)(lds_q + rl * 32u + (qc8 ^ sw) * 8u) = vq;
            }
            BARRIER();
            #pragma unroll
            for (u32 ks = 0u; ks < 32u; ks += 16u) {
                f16x16 fk0 = lds_load_f16x16_bk128_(lds_k, wm * 32u +  0u + lrc, kb + ks);
                f16x16 fk1 = lds_load_f16x16_bk128_(lds_k, wm * 32u + 16u + lrc, kb + ks);
                f16x16 fq0 = lds_load_f16x16_bk32_(lds_q, wn * 32u +  0u + lrc, ks);
                f16x16 fq1 = lds_load_f16x16_bk32_(lds_q, wn * 32u + 16u + lrc, ks);
                dot_0_0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fq0, fk0, dot_0_0);
                dot_0_1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fq0, fk1, dot_0_1);
                dot_1_0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fq1, fk0, dot_1_0);
                dot_1_1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fq1, fk1, dot_1_1);
            }
            BARRIER();
        }
        const __attribute__((address_space(3))) float * wh = lds_w + h * 128u + wn * 32u;
        #pragma unroll
        for (u32 ii = 0u; ii < 8u; ++ii) {
            u32 tl0 = lh + ii * 2u;
            float w0 = wh[tl0], w1 = wh[tl0 + 16u];
            if (dot_0_0[ii] > 0.0f) sum_0_0[ii] += dot_0_0[ii] * w0;
            if (dot_0_1[ii] > 0.0f) sum_0_1[ii] += dot_0_1[ii] * w0;
            if (dot_1_0[ii] > 0.0f) sum_1_0[ii] += dot_1_0[ii] * w1;
            if (dot_1_1[ii] > 0.0f) sum_1_1[ii] += dot_1_1[ii] * w1;
        }
    }
    const u32 st_m = st % m_ne3;
    const u32 ik0 = kv_tile * 64u + wm * 32u + lrc;
    const u32 ik1 = ik0 + 16u;
    const bool ok0 = (ik0 < n_kv), ok1 = (ik1 < n_kv);
    const u64 mo0 = (u64)ik0 * 2u, mo1 = (u64)ik1 * 2u;
    const u64 do0 = (u64)ik0 * dst_nb0, do1 = (u64)ik1 * dst_nb0;
    const u64 m_step = 2u * m_nb1, d_step = 2u * dst_nb1;
    #define FLUSH_TOK_(T_OFF_, S0_, S1_) do { \
        u32 tb_ = tok_tile * 128u + wn * 32u + (T_OFF_) + lh; \
        const u8 * mp_ = m   + (u64)tb_ * m_nb1   + (u64)st_m * m_nb3; \
        u8 *       dp_ = dst + (u64)tb_ * dst_nb1 + (u64)st   * dst_nb3; \
        for (u32 ii_ = 0u; ii_ < 8u; ++ii_) { \
            if (tb_ + ii_ * 2u < nb_tokens) { \
                if (ok0) *(float *)(dp_ + do0) = (S0_)[ii_] + fp16_to_f32(*(const u16 *)(mp_ + mo0)); \
                if (ok1) *(float *)(dp_ + do1) = (S1_)[ii_] + fp16_to_f32(*(const u16 *)(mp_ + mo1)); \
            } \
            mp_ += m_step; dp_ += d_step; \
        } \
    } while (0)
    FLUSH_TOK_( 0u, sum_0_0, sum_0_1);
    FLUSH_TOK_(16u, sum_1_0, sum_1_1);
    #undef FLUSH_TOK_
""", attrs="amdgpu_flat_work_group_size(256, 256)"))

    # Fast WMMA LIGHTNING_INDEXER for F32 K (BM=64 KV x BN=64 tokens, 256x less K DRAM reads -> 50x faster!)
    out.append(emit_kernel("k_lightning_indexer_wmma_f32",
        ["const u8 * q", "const u8 * k", "const u8 * w", "const u8 * m", "u8 * dst",
         "u32 hsk", "u32 nh", "u32 nb_tokens", "u32 n_streams", "u32 n_kv", "u32 m_ne3",
         "u64 q_nb1", "u64 q_nb2", "u64 q_nb3",
         "u64 k_nb2", "u64 k_nb3",
         "u64 w_nb1", "u64 w_nb3",
         "u64 m_nb1", "u64 m_nb3",
         "u64 dst_nb0", "u64 dst_nb1", "u64 dst_nb3"], r"""
    // BM=64 KV rows, BN=64 tokens, BK=32 (128 threads = 4 warps, WM=2, WN=2, TM=2, TN=2)
    // lds_k[64 * 40] (5 KB) + lds_q[64 * 40] (5 KB) = 10 KB LDS -> 6 WGs/CU!
    __attribute__((address_space(3), aligned(16))) static f16 lds_k[64 * 40];
    __attribute__((address_space(3), aligned(16))) static f16 lds_q[64 * 40];
    const u32 tid = LID_X();
    const u32 wid = tid >> 5;
    const u32 lane = tid & 31u;
    const u32 sr0 = tid >> 2;  // 0..31 (2 passes for 64 rows!)
    const u32 g4  = tid & 3u;  // 0..3 (8 elems each = 32 elems!)
    const u32 kv_tile = WG_X();
    const u32 tok_tile = WG_Y();
    const u32 st = WG_Z();
    const u32 wm = wid & 1u, wn = wid >> 1;
    const u32 lrc = lane & 15u, lh = lane >> 4;
    f32x8 sum_0_0 = {0,0,0,0,0,0,0,0}, sum_0_1 = {0,0,0,0,0,0,0,0};
    f32x8 sum_1_0 = {0,0,0,0,0,0,0,0}, sum_1_1 = {0,0,0,0,0,0,0,0};
    for (u32 h = 0u; h < nh; ++h) {
        f32x8 dot_0_0 = {0,0,0,0,0,0,0,0}, dot_0_1 = {0,0,0,0,0,0,0,0};
        f32x8 dot_1_0 = {0,0,0,0,0,0,0,0}, dot_1_1 = {0,0,0,0,0,0,0,0};
        for (u32 kb = 0u; kb < hsk; kb += 32u) {
            const u32 d0 = kb + g4 * 8u;
            #pragma unroll
            for (u32 p = 0u; p < 2u; ++p) {
                u32 rl = sr0 + p * 32u;
                u32 ik = kv_tile * 64u + rl;
                u32x4 vk = {0,0,0,0};
                if (ik < n_kv) {
                    const float * kp = (const float *)(k + (u64)ik * k_nb2 + (u64)st * k_nb3);
                    if (d0 + 8u <= hsk) {
                        f32x4 a0 = *(const f32x4 *)(kp + d0), a1 = *(const f32x4 *)(kp + d0 + 4u);
                        vk = (u32x4){pack_f16x2_(a0[0],a0[1]),pack_f16x2_(a0[2],a0[3]),pack_f16x2_(a1[0],a1[1]),pack_f16x2_(a1[2],a1[3])};
                    } else {
                        float f[8];
                        #pragma unroll
                        for (u32 j = 0u; j < 8u; ++j) f[j] = (d0 + j < hsk) ? kp[d0 + j] : 0.0f;
                        vk = (u32x4){pack_f16x2_(f[0],f[1]),pack_f16x2_(f[2],f[3]),pack_f16x2_(f[4],f[5]),pack_f16x2_(f[6],f[7])};
                    }
                }
                *(__attribute__((address_space(3))) u32x4 *)(lds_k + rl * 40u + g4 * 8u) = vk;

                u32 tok = tok_tile * 64u + rl;
                u32x4 vq = {0,0,0,0};
                if (tok < nb_tokens) {
                    const float * qp = (const float *)(q + (u64)h * q_nb1 + (u64)tok * q_nb2 + (u64)st * q_nb3);
                    if (d0 + 8u <= hsk) {
                        f32x4 a0 = *(const f32x4 *)(qp + d0), a1 = *(const f32x4 *)(qp + d0 + 4u);
                        vq = (u32x4){pack_f16x2_(a0[0],a0[1]),pack_f16x2_(a0[2],a0[3]),pack_f16x2_(a1[0],a1[1]),pack_f16x2_(a1[2],a1[3])};
                    } else {
                        float f[8];
                        #pragma unroll
                        for (u32 j = 0u; j < 8u; ++j) f[j] = (d0 + j < hsk) ? qp[d0 + j] : 0.0f;
                        vq = (u32x4){pack_f16x2_(f[0],f[1]),pack_f16x2_(f[2],f[3]),pack_f16x2_(f[4],f[5]),pack_f16x2_(f[6],f[7])};
                    }
                }
                *(__attribute__((address_space(3))) u32x4 *)(lds_q + rl * 40u + g4 * 8u) = vq;
            }
            BARRIER();
            #pragma unroll
            for (u32 ks = 0u; ks < 32u; ks += 16u) {
                f16x16 fk0 = lds_load_f16x16_pad40_(lds_k + (wm*32u + lrc)*40u, ks);
                f16x16 fk1 = lds_load_f16x16_pad40_(lds_k + (wm*32u + 16u + lrc)*40u, ks);
                f16x16 fq0 = lds_load_f16x16_pad40_(lds_q + (wn*32u + lrc)*40u, ks);
                f16x16 fq1 = lds_load_f16x16_pad40_(lds_q + (wn*32u + 16u + lrc)*40u, ks);
                dot_0_0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fq0, fk0, dot_0_0);
                dot_0_1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fq0, fk1, dot_0_1);
                dot_1_0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fq1, fk0, dot_1_0);
                dot_1_1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fq1, fk1, dot_1_1);
            }
            BARRIER();
        }
        // Accumulate ReLU(dot) * W[h, tok]
        #pragma unroll
        for (u32 ii = 0u; ii < 8u; ++ii) {
            u32 tok0 = tok_tile * 64u + wn * 32u + lh + ii * 2u;
            u32 tok1 = tok0 + 16u;
            float w0 = (tok0 < nb_tokens) ? *(const float *)(w + (u64)tok0 * w_nb1 + (u64)st * w_nb3 + (u64)h * 4u) : 0.0f;
            float w1 = (tok1 < nb_tokens) ? *(const float *)(w + (u64)tok1 * w_nb1 + (u64)st * w_nb3 + (u64)h * 4u) : 0.0f;
            if (dot_0_0[ii] > 0.0f) sum_0_0[ii] += dot_0_0[ii] * w0;
            if (dot_0_1[ii] > 0.0f) sum_0_1[ii] += dot_0_1[ii] * w0;
            if (dot_1_0[ii] > 0.0f) sum_1_0[ii] += dot_1_0[ii] * w1;
            if (dot_1_1[ii] > 0.0f) sum_1_1[ii] += dot_1_1[ii] * w1;
        }
    }
    const u32 st_m = st % m_ne3;
    const u32 ik0 = kv_tile * 64u + wm * 32u + lrc;
    const u32 ik1 = ik0 + 16u;
    #pragma unroll
    for (u32 ii = 0u; ii < 8u; ++ii) {
        u32 tok0 = tok_tile * 64u + wn * 32u + lh + ii * 2u;
        u32 tok1 = tok0 + 16u;
        if (tok0 < nb_tokens) {
            const u8 * mrow = m + (u64)tok0 * m_nb1 + (u64)st_m * m_nb3;
            u8 * dcol = dst + (u64)tok0 * dst_nb1 + (u64)st * dst_nb3;
            if (ik0 < n_kv) *(float *)(dcol + (u64)ik0 * dst_nb0) = sum_0_0[ii] + fp16_to_f32(*(const u16 *)(mrow + (u64)ik0 * 2u));
            if (ik1 < n_kv) *(float *)(dcol + (u64)ik1 * dst_nb0) = sum_0_1[ii] + fp16_to_f32(*(const u16 *)(mrow + (u64)ik1 * 2u));
        }
        if (tok1 < nb_tokens) {
            const u8 * mrow = m + (u64)tok1 * m_nb1 + (u64)st_m * m_nb3;
            u8 * dcol = dst + (u64)tok1 * dst_nb1 + (u64)st * dst_nb3;
            if (ik0 < n_kv) *(float *)(dcol + (u64)ik0 * dst_nb0) = sum_1_0[ii] + fp16_to_f32(*(const u16 *)(mrow + (u64)ik0 * 2u));
            if (ik1 < n_kv) *(float *)(dcol + (u64)ik1 * dst_nb0) = sum_1_1[ii] + fp16_to_f32(*(const u16 *)(mrow + (u64)ik1 * 2u));
        }
    }
"""))

    # Fast decode LIGHTNING_INDEXER for F32 K (256 thr/WG = 8 warps, Q cached in LDS, f32x4 coalesced K loads -> 6x faster!)
    out.append(emit_kernel("k_lightning_indexer_dec_f32",
        ["const u8 * q", "const u8 * k", "const u8 * w", "const u8 * m", "u8 * dst",
         "u32 hsk", "u32 nh", "u32 nb_tokens", "u32 n_streams", "u32 n_kv", "u32 m_ne3",
         "u64 q_nb1", "u64 q_nb2", "u64 q_nb3",
         "u64 k_nb2", "u64 k_nb3",
         "u64 w_nb1", "u64 w_nb3",
         "u64 m_nb1", "u64 m_nb3",
         "u64 dst_nb0", "u64 dst_nb1", "u64 dst_nb3"], r"""
    __attribute__((address_space(3), aligned(16))) static float lds_q[2048];
    __attribute__((address_space(3))) static float lds_w[64];
    const u32 tid = LID_X();
    const u32 wid = tid >> 5;
    const u32 lane = tid & 31u;
    const u32 tok = WG_Y();
    const u32 st  = WG_Z();
    // Cache all Q[nh, hsk] and W[nh] once in LDS for all 8 warps!
    const u32 q_tot = nh * hsk;
    for (u32 idx = tid; idx < q_tot; idx += 256u) {
        u32 h = idx / hsk, d = idx - h * hsk;
        lds_q[idx] = *(const float *)(q + (u64)h * q_nb1 + (u64)tok * q_nb2 + (u64)st * q_nb3 + (u64)d * 4u);
    }
    for (u32 h = tid; h < nh; h += 256u) {
        lds_w[h] = *(const float *)(w + (u64)tok * w_nb1 + (u64)st * w_nb3 + (u64)h * 4u);
    }
    BARRIER();
    const u32 ik = WG_X() * 8u + wid;
    if (ik >= n_kv) return;
    const float * krow = (const float *)(k + (u64)ik * k_nb2 + (u64)st * k_nb3);
    const u32 hsk4 = hsk >> 2;
    float score = 0.0f;
    if (hsk == 128u) {
        // Every lane loads 1 f32x4 of K ONCE into registers and reuses it across ALL nh heads!
        f32x4 kv = ((const f32x4 *)krow)[lane];
        for (u32 h = 0u; h < nh; ++h) {
            f32x4 qv = ((const __attribute__((address_space(3))) f32x4 *)(lds_q + h * 128u))[lane];
            float p = kv[0]*qv[0] + kv[1]*qv[1] + kv[2]*qv[2] + kv[3]*qv[3];
            float dot = warp_sum_dpp_(p);
            if (lane == 0u && dot > 0.0f) score += dot * lds_w[h];
        }
    } else {
        for (u32 h = 0u; h < nh; ++h) {
            float p = 0.0f;
            for (u32 d = lane; d < hsk4; d += 32u) {
                f32x4 kv = ((const f32x4 *)krow)[d];
                f32x4 qv = ((const __attribute__((address_space(3))) f32x4 *)(lds_q + h * hsk))[d];
                p += kv[0]*qv[0] + kv[1]*qv[1] + kv[2]*qv[2] + kv[3]*qv[3];
            }
            float dot = warp_sum_dpp_(p);
            if (lane == 0u && dot > 0.0f) score += dot * lds_w[h];
        }
    }
    if (lane == 0u) {
        const u8 * mrow = m + (u64)tok * m_nb1 + (u64)(st % m_ne3) * m_nb3;
        float maskv = fp16_to_f32(*(const u16 *)(mrow + (u64)ik * 2u));
        *(float *)(dst + (u64)ik * dst_nb0 + (u64)tok * dst_nb1 + (u64)st * dst_nb3) = score + maskv;
    }
"""))

    for tname, _, blk, nbytes in QTYPE_META:
        body = f"""
    u32 lane = LID_X();
    u64 wid = (u64) WG_X();
    u64 total = (u64) n_kv * nb_tokens * n_streams;
    if (wid >= total) return;
    u64 t = wid;
    u32 ik = (u32) (t % n_kv); t /= n_kv;
    u32 tok = (u32) (t % nb_tokens); t /= nb_tokens;
    u32 st = (u32) t;
    float * lds_k = lds_small;
    float * lds_red = lds_small + hsk;
    const u8 * krow = k + (u64) ik * k_nb2 + (u64) st * k_nb3;
    const u32 BLK = {blk}u;
    const u32 BLKB = {nbytes}u;
    for (u32 d = lane; d < hsk; d += 32u) {{
        u32 b = d / BLK;
        u32 j = d - b * BLK;
        lds_k[d] = dq_{tname}(krow + (u64) b * (u64) BLKB, (i32) j);
    }}
    BARRIER();
    float score = 0.0f;
    const u8 * wrow = w + (u64) tok * w_nb1 + (u64) st * w_nb3;
    for (u32 h = 0; h < nh; ++h) {{
        const float * qrow = (const float *) (q + (u64) h * q_nb1 + (u64) tok * q_nb2 + (u64) st * q_nb3);
        float partial = 0.0f;
        for (u32 d = lane; d < hsk; d += 32u) partial += qrow[d] * lds_k[d];
        float dot = warp_sum_(partial, lane);
        if (lane == 0u && dot > 0.0f) {{
            score += dot * (*(const float *) (wrow + (u64) h * 4u));
        }}
    }}
    if (lane == 0u) {{
        const u8 * mrow = m + (u64) tok * m_nb1 + (u64) (st % m_ne3) * m_nb3;
        float maskv = fp16_to_f32(*(const u16 *) (mrow + (u64) ik * 2u));
        float * drow = (float *) (dst + (u64) ik * dst_nb0 + (u64) tok * dst_nb1 + (u64) st * dst_nb3);
        *drow = score + maskv;
    }}
"""
        out.append(emit_kernel(f"k_lightning_indexer_{tname}",
            ["const u8 * q", "const u8 * k", "const u8 * w", "const u8 * m", "u8 * dst",
             "u32 hsk", "u32 nh", "u32 nb_tokens", "u32 n_streams", "u32 n_kv",
             "u32 m_ne3",
             "u64 q_nb1", "u64 q_nb2", "u64 q_nb3",
             "u64 k_nb2", "u64 k_nb3",
             "u64 w_nb1", "u64 w_nb3",
             "u64 m_nb1", "u64 m_nb3",
             "u64 dst_nb0", "u64 dst_nb1", "u64 dst_nb3"], body))
    return out


def emit_attn_misc_kernels():
    out = []

    # DSV4_HC_COMB
    out.append(emit_kernel("k_dsv4_hc_comb",
        ["const u8 * mixes", "const u8 * scale", "const u8 * base", "u8 * dst",
         "u32 n_tokens", "float eps", "i32 n_iter",
         "u64 m_nb0", "u64 m_nb1", "u64 s_nb0", "u64 b_nb0",
         "u64 d_nb0", "u64 d_nb1", "u64 d_nb2"], """
    u32 lane = LID_X();
    u64 it = (u64) WG_X() * 32u + lane;
    if (it >= n_tokens) return;
    float * comb = lds_small + lane * 16u;
    float scale_comb = *(const float *) (scale + 2u * s_nb0);
    for (u32 isrc = 0; isrc < 4u; ++isrc) {
        float mx = neg_inf_f();
        for (u32 idst = 0; idst < 4u; ++idst) {
            u32 idx = idst + 4u * isrc;
            float xv = *(const float *) (mixes + (u64) (8u + idx) * m_nb0 + it * m_nb1);
            float bv = *(const float *) (base + (u64) (8u + idx) * b_nb0);
            float v = xv * scale_comb + bv;
            comb[idx] = v;
            if (v > mx) mx = v;
        }
        float sum = 0.0f;
        for (u32 idst = 0; idst < 4u; ++idst) {
            u32 idx = idst + 4u * isrc;
            float v = expf(comb[idx] - mx);
            comb[idx] = v;
            sum += v;
        }
        float inv = 1.0f / sum;
        for (u32 idst = 0; idst < 4u; ++idst) {
            u32 idx = idst + 4u * isrc;
            comb[idx] = comb[idx] * inv + eps;
        }
    }
    // norm cols
    for (u32 idst = 0; idst < 4u; ++idst) {
        float sum = eps;
        for (u32 isrc = 0; isrc < 4u; ++isrc) sum += comb[idst + 4u * isrc];
        float inv = 1.0f / sum;
        for (u32 isrc = 0; isrc < 4u; ++isrc) comb[idst + 4u * isrc] *= inv;
    }
    for (i32 iter = 1; iter < n_iter; ++iter) {
        for (u32 isrc = 0; isrc < 4u; ++isrc) {
            float sum = eps;
            for (u32 idst = 0; idst < 4u; ++idst) sum += comb[idst + 4u * isrc];
            float inv = 1.0f / sum;
            for (u32 idst = 0; idst < 4u; ++idst) comb[idst + 4u * isrc] *= inv;
        }
        for (u32 idst = 0; idst < 4u; ++idst) {
            float sum = eps;
            for (u32 isrc = 0; isrc < 4u; ++isrc) sum += comb[idst + 4u * isrc];
            float inv = 1.0f / sum;
            for (u32 isrc = 0; isrc < 4u; ++isrc) comb[idst + 4u * isrc] *= inv;
        }
    }
    for (u32 isrc = 0; isrc < 4u; ++isrc) {
        for (u32 idst = 0; idst < 4u; ++idst) {
            u32 idx = idst + 4u * isrc;
            *(float *) (dst + (u64) idst * d_nb0 + (u64) isrc * d_nb1 + it * d_nb2) = comb[idx];
        }
    }
"""))

    # Vectorized f32x4 DSV4_HC_PRE & DSV4_HC_POST (2D grid, 0 64-bit div, hc==4 4x MLP unroll, fast rcp sigmoid, flexible bx!)
    out.append(emit_kernel("k_dsv4_hc_pre_f32_v4",
        ["const u8 * x", "const u8 * w", "u8 * dst",
         "u32 n_embd", "u32 hc", "u32 n_tokens", "u32 bx", "float scale", "u32 gated",
         "u64 x_nb1", "u64 x_nb2",
         "u64 w_nb0", "u64 w_nb1", "u64 w_nb2",
         "u64 d_nb1"], """
    const u32 n4 = n_embd >> 2;
    const u32 i0 = WG_X() * bx + LID_X();
    const u32 it = WG_Y();
    if (i0 >= n4 || it >= n_tokens) return;
    f32x4 sum = {0.0f, 0.0f, 0.0f, 0.0f};
    const u8 * xt = x + (u64)it * x_nb2;
    if (gated && hc == 4u) {
        const u8 * wt = w + (u64)it * w_nb2;
        f32x4 x0 = ((const f32x4 *)(xt + 0u * x_nb1))[i0];
        f32x4 x1 = ((const f32x4 *)(xt + 1u * x_nb1))[i0];
        f32x4 x2 = ((const f32x4 *)(xt + 2u * x_nb1))[i0];
        f32x4 x3 = ((const f32x4 *)(xt + 3u * x_nb1))[i0];
        f32x4 g0 = ((const f32x4 *)(wt + 0u * w_nb1))[i0];
        f32x4 g1 = ((const f32x4 *)(wt + 1u * w_nb1))[i0];
        f32x4 g2 = ((const f32x4 *)(wt + 2u * w_nb1))[i0];
        f32x4 g3 = ((const f32x4 *)(wt + 3u * w_nb1))[i0];
        #define SIG4_(G_) ((f32x4){fast_rcpf_(1.0f+fast_expf_(-(G_)[0])), fast_rcpf_(1.0f+fast_expf_(-(G_)[1])), fast_rcpf_(1.0f+fast_expf_(-(G_)[2])), fast_rcpf_(1.0f+fast_expf_(-(G_)[3]))})
        sum = x0 * SIG4_(g0) + x1 * SIG4_(g1) + x2 * SIG4_(g2) + x3 * SIG4_(g3);
        #undef SIG4_
    } else if (gated) {
        const u8 * wt = w + (u64)it * w_nb2;
        for (u32 ih = 0u; ih < hc; ++ih) {
            f32x4 xv = ((const f32x4 *)(xt + (u64)ih * x_nb1))[i0];
            f32x4 gv = ((const f32x4 *)(wt + (u64)ih * w_nb1))[i0];
            f32x4 wv = {fast_rcpf_(1.0f+fast_expf_(-gv[0])), fast_rcpf_(1.0f+fast_expf_(-gv[1])),
                        fast_rcpf_(1.0f+fast_expf_(-gv[2])), fast_rcpf_(1.0f+fast_expf_(-gv[3]))};
            sum += xv * wv;
        }
    } else if (hc == 4u) {
        const u8 * wt = w + (u64)it * w_nb1;
        f32x4 x0 = ((const f32x4 *)(xt + 0u * x_nb1))[i0];
        f32x4 x1 = ((const f32x4 *)(xt + 1u * x_nb1))[i0];
        f32x4 x2 = ((const f32x4 *)(xt + 2u * x_nb1))[i0];
        f32x4 x3 = ((const f32x4 *)(xt + 3u * x_nb1))[i0];
        float w0 = *(const float *)(wt + 0u * w_nb0);
        float w1 = *(const float *)(wt + 1u * w_nb0);
        float w2 = *(const float *)(wt + 2u * w_nb0);
        float w3 = *(const float *)(wt + 3u * w_nb0);
        sum = x0 * w0 + x1 * w1 + x2 * w2 + x3 * w3;
    } else {
        const u8 * wt = w + (u64)it * w_nb1;
        for (u32 ih = 0u; ih < hc; ++ih) {
            f32x4 xv = ((const f32x4 *)(xt + (u64)ih * x_nb1))[i0];
            float wv = *(const float *)(wt + (u64)ih * w_nb0);
            sum += xv * wv;
        }
    }
    ((f32x4 *)(dst + (u64)it * d_nb1))[i0] = sum * scale;
"""))
    out.append(emit_kernel("k_dsv4_hc_post_f32_v4",
        ["const u8 * x", "const u8 * residual", "const u8 * post", "const u8 * comb",
         "u8 * dst", "u32 n_embd", "u32 hc", "u32 n_tokens", "u32 bx", "u32 has_comb",
         "u64 x_nb1", "u64 r_nb1", "u64 r_nb2",
         "u64 p_nb0", "u64 p_nb1",
         "u64 c_nb0", "u64 c_nb1", "u64 c_nb2",
         "u64 d_nb1", "u64 d_nb2"], """
    const u32 n4 = n_embd >> 2;
    const u32 i0 = WG_X() * bx + LID_X();
    const u32 it = WG_Y();
    if (i0 >= n4 || it >= n_tokens) return;
    const f32x4 xv = ((const f32x4 *)(x + (u64)it * x_nb1))[i0];
    const u8 * rt = residual + (u64)it * r_nb2;
    u8 * dt = dst + (u64)it * d_nb2;
    const u8 * pt = post + (u64)it * p_nb1;
    if (!has_comb && hc == 4u) {
        float p0 = *(const float *)(pt + 0u * p_nb0);
        float p1 = *(const float *)(pt + 1u * p_nb0);
        float p2 = *(const float *)(pt + 2u * p_nb0);
        float p3 = *(const float *)(pt + 3u * p_nb0);
        f32x4 r0 = ((const f32x4 *)(rt + 0u * r_nb1))[i0];
        f32x4 r1 = ((const f32x4 *)(rt + 1u * r_nb1))[i0];
        f32x4 r2 = ((const f32x4 *)(rt + 2u * r_nb1))[i0];
        f32x4 r3 = ((const f32x4 *)(rt + 3u * r_nb1))[i0];
        ((f32x4 *)(dt + 0u * d_nb1))[i0] = xv * p0 + r0;
        ((f32x4 *)(dt + 1u * d_nb1))[i0] = xv * p1 + r1;
        ((f32x4 *)(dt + 2u * d_nb1))[i0] = xv * p2 + r2;
        ((f32x4 *)(dt + 3u * d_nb1))[i0] = xv * p3 + r3;
    } else if (!has_comb) {
        for (u32 idst = 0u; idst < hc; ++idst) {
            float pv = *(const float *)(pt + (u64)idst * p_nb0);
            f32x4 rv = ((const f32x4 *)(rt + (u64)idst * r_nb1))[i0];
            ((f32x4 *)(dt + (u64)idst * d_nb1))[i0] = xv * pv + rv;
        }
    } else if (hc == 4u) {
        const u8 * ct = comb + (u64)it * c_nb2;
        f32x4 r0 = ((const f32x4 *)(rt + 0u * r_nb1))[i0];
        f32x4 r1 = ((const f32x4 *)(rt + 1u * r_nb1))[i0];
        f32x4 r2 = ((const f32x4 *)(rt + 2u * r_nb1))[i0];
        f32x4 r3 = ((const f32x4 *)(rt + 3u * r_nb1))[i0];
        #pragma unroll
        for (u32 idst = 0u; idst < 4u; ++idst) {
            float pv = *(const float *)(pt + (u64)idst * p_nb0);
            const u8 * cr = ct + (u64)idst * c_nb0;
            f32x4 s = xv * pv
                    + r0 * (*(const float *)(cr + 0u * c_nb1))
                    + r1 * (*(const float *)(cr + 1u * c_nb1))
                    + r2 * (*(const float *)(cr + 2u * c_nb1))
                    + r3 * (*(const float *)(cr + 3u * c_nb1));
            ((f32x4 *)(dt + (u64)idst * d_nb1))[i0] = s;
        }
    } else {
        const u8 * ct = comb + (u64)it * c_nb2;
        for (u32 idst = 0u; idst < hc; ++idst) {
            float pv = *(const float *)(pt + (u64)idst * p_nb0);
            f32x4 s = xv * pv;
            const u8 * cr = ct + (u64)idst * c_nb0;
            for (u32 isrc = 0u; isrc < hc; ++isrc) {
                f32x4 rv = ((const f32x4 *)(rt + (u64)isrc * r_nb1))[i0];
                s += rv * (*(const float *)(cr + (u64)isrc * c_nb1));
            }
            ((f32x4 *)(dt + (u64)idst * d_nb1))[i0] = s;
        }
    }
"""))

    # DSV4_HC_PRE (F32/BF16)
    out.append(emit_kernel("k_dsv4_hc_pre",
        ["const u8 * x", "const u8 * w", "u8 * dst", "u32 type",
         "u32 n_embd", "u32 hc", "u32 n_tokens", "float scale", "u32 gated",
         "u64 x_nb0", "u64 x_nb1", "u64 x_nb2",
         "u64 w_nb0", "u64 w_nb1", "u64 w_nb2",
         "u64 d_nb0", "u64 d_nb1"], """
    u64 idx = (u64) WG_X() * 256u + LID_X();
    u64 total = (u64) n_embd * n_tokens;
    if (idx >= total) return;
    u32 i0 = (u32) (idx % n_embd);
    u32 it = (u32) (idx / n_embd);
    float sum = 0.0f;
    for (u32 ih = 0; ih < hc; ++ih) {
        float xv = load_float_type(x, (u64) i0 * x_nb0 + (u64) ih * x_nb1 + (u64) it * x_nb2, type);
        float wv;
        if (gated) {
            float gv = load_float_type(w, (u64) i0 * w_nb0 + (u64) ih * w_nb1 + (u64) it * w_nb2, type);
            wv = 1.0f / (1.0f + expf(-gv));
        } else {
            wv = load_float_type(w, (u64) ih * w_nb0 + (u64) it * w_nb1, type);
        }
        sum += xv * wv;
    }
    store_float_type(dst, (u64) i0 * d_nb0 + (u64) it * d_nb1, type, scale * sum);
"""))

    # DSV4_HC_POST (F32/BF16)
    out.append(emit_kernel("k_dsv4_hc_post",
        ["const u8 * x", "const u8 * residual", "const u8 * post", "const u8 * comb",
         "u8 * dst", "u32 type", "u32 n_embd", "u32 hc", "u32 n_tokens", "u32 has_comb",
         "u64 x_nb0", "u64 x_nb1",
         "u64 r_nb0", "u64 r_nb1", "u64 r_nb2",
         "u64 p_nb0", "u64 p_nb1",
         "u64 c_nb0", "u64 c_nb1", "u64 c_nb2",
         "u64 d_nb0", "u64 d_nb1", "u64 d_nb2"], """
    u64 idx = (u64) WG_X() * 256u + LID_X();
    u64 total = (u64) n_embd * hc * n_tokens;
    if (idx >= total) return;
    u64 t = idx;
    u32 i0 = (u32) (t % n_embd); t /= n_embd;
    u32 idst = (u32) (t % hc); t /= hc;
    u32 it = (u32) t;
    float xv = load_float_type(x, (u64) i0 * x_nb0 + (u64) it * x_nb1, type);
    float pv = load_float_type(post, (u64) idst * p_nb0 + (u64) it * p_nb1, type);
    float sum = xv * pv;
    if (has_comb) {
        for (u32 isrc = 0; isrc < hc; ++isrc) {
            float rv = load_float_type(residual, (u64) i0 * r_nb0 + (u64) isrc * r_nb1 + (u64) it * r_nb2, type);
            float cv = load_float_type(comb, (u64) idst * c_nb0 + (u64) isrc * c_nb1 + (u64) it * c_nb2, type);
            sum += rv * cv;
        }
    } else {
        sum += load_float_type(residual, (u64) i0 * r_nb0 + (u64) idst * r_nb1 + (u64) it * r_nb2, type);
    }
    store_float_type(dst, (u64) i0 * d_nb0 + (u64) idst * d_nb1 + (u64) it * d_nb2, type, sum);
"""))

    # Fused SIGMOID + SCALE + DSV4_HC_POST (eliminates 82 k_unary_scale_f32_v4 launches + 82 barriers on Qwen4!)
    out.append(emit_kernel("k_dsv4_hc_post_sig_f32_v4",
        ["const u8 * x", "const u8 * residual", "const u8 * post_in", "u8 * dst",
         "u32 n_embd", "u32 hc", "u32 n_tokens", "float p_sc", "float p_bias",
         "u64 x_nb1", "u64 r_nb1", "u64 r_nb2",
         "u64 p_nb0", "u64 p_nb1",
         "u64 d_nb1", "u64 d_nb2"], """
    const u32 n4 = n_embd >> 2;
    const u32 i0 = WG_X() * 256u + LID_X();
    const u32 it = WG_Y();
    if (i0 >= n4 || it >= n_tokens) return;
    const f32x4 xv = ((const f32x4 *)(x + (u64)it * x_nb1))[i0];
    const u8 * rt = residual + (u64)it * r_nb2;
    u8 * dt = dst + (u64)it * d_nb2;
    const u8 * pt = post_in + (u64)it * p_nb1;
    for (u32 idst = 0u; idst < hc; ++idst) {
        float raw = *(const float *)(pt + (u64)idst * p_nb0);
        float pv = (1.0f / (1.0f + fast_expf_(-raw))) * p_sc + p_bias;
        f32x4 rv = ((const f32x4 *)(rt + (u64)idst * r_nb1))[i0];
        ((f32x4 *)(dt + (u64)idst * d_nb1))[i0] = xv * pv + rv;
    }
"""))
    # 5-in-1 Fused SIGMOID + SCALE + DSV4_HC_POST + per-stream RMS_NORM + MUL (nt=1, gx=hc=4, bx=256 -> -79 launches/barriers!)
    out.append(emit_kernel("k_dsv4_hc_post_sig_rms_f32",
        ["const u8 * x", "const u8 * residual", "const u8 * post_in", "const float * rms_w",
         "u8 * h_dst", "u8 * norm_dst",
         "u32 n_embd", "float p_sc", "float p_bias", "float eps",
         "u64 r_nb1", "u64 p_nb0", "u64 d_nb1", "u64 w_nb1", "u64 n_nb1"], """
    __attribute__((address_space(3), aligned(16))) static float lds_sq[8];
    const u32 tid  = LID_X();
    const u32 lane = tid & 31u;
    const u32 wid  = tid >> 5;
    const u32 idst = WG_X();
    const u32 n4   = n_embd >> 2;
    float pv = (1.0f / (1.0f + fast_expf_(-(*(const float *)(post_in + (u64)idst * p_nb0))))) * p_sc + p_bias;
    const f32x4 * x4 = (const f32x4 *) x;
    const f32x4 * r4 = (const f32x4 *)(residual + (u64)idst * r_nb1);
    f32x4 * h4 = (f32x4 *)(h_dst + (u64)idst * d_nb1);
    f32x4 ca = {0,0,0,0}, cb = {0,0,0,0};
    float sq = 0.0f;
    if (tid < n4) {
        ca = x4[tid] * pv + r4[tid];
        h4[tid] = ca;
        sq += ca[0]*ca[0] + ca[1]*ca[1] + ca[2]*ca[2] + ca[3]*ca[3];
    }
    const u32 tid2 = tid + 256u;
    if (tid2 < n4) {
        cb = x4[tid2] * pv + r4[tid2];
        h4[tid2] = cb;
        sq += cb[0]*cb[0] + cb[1]*cb[1] + cb[2]*cb[2] + cb[3]*cb[3];
    }
    float ws = warp_sum_(sq, lane);
    if (lane == 0u) lds_sq[wid] = ws;
    BARRIER();
    float tot = lds_sq[0]+lds_sq[1]+lds_sq[2]+lds_sq[3]+lds_sq[4]+lds_sq[5]+lds_sq[6]+lds_sq[7];
    float inv = 1.0f / sqrtf(tot / (float)n_embd + eps);
    const f32x4 * w4 = (const f32x4 *)((const u8 *)rms_w + (u64)idst * w_nb1);
    f32x4 * nd4 = (f32x4 *)(norm_dst + (u64)idst * n_nb1);
    if (tid < n4)  nd4[tid]  = ca * (w4[tid]  * inv);
    if (tid2 < n4) nd4[tid2] = cb * (w4[tid2] * inv);
"""))
    # 9-op MEGA-FUSION: MUL_MAT(shexp_gate) + SIGMOID + MUL(shexp) + ADD(moe) + SIGMOID + SCALE + DSV4_HC_POST + per-stream RMS_NORM + MUL!
    out.append(emit_kernel("k_shexp_hc_post_rms_f32",
        ["const float * gw", "const float * gx_in", "const float * shexp", "const float * moe",
         "const u8 * residual", "const u8 * post_in", "const float * rms_w",
         "u8 * h_dst", "u8 * norm_dst",
         "u32 n_embd", "float p_sc", "float p_bias", "float eps",
         "u64 r_nb1", "u64 p_nb0", "u64 d_nb1", "u64 w_nb1", "u64 n_nb1"], """
    __attribute__((address_space(3), aligned(16))) static float lds_w[8];
    const u32 tid  = LID_X();
    const u32 lane = tid & 31u;
    const u32 wid  = tid >> 5;
    const u32 idst = WG_X();
    const u32 n4   = n_embd >> 2;
    const f32x4 * gw4 = (const f32x4 *) gw;
    const f32x4 * gx4 = (const f32x4 *) gx_in;
    float dacc = 0.0f;
    if (tid < n4) {
        f32x4 a = gw4[tid], b = gx4[tid];
        dacc += a[0]*b[0] + a[1]*b[1] + a[2]*b[2] + a[3]*b[3];
    }
    const u32 tid2 = tid + 256u;
    if (tid2 < n4) {
        f32x4 a = gw4[tid2], b = gx4[tid2];
        dacc += a[0]*b[0] + a[1]*b[1] + a[2]*b[2] + a[3]*b[3];
    }
    float dws = warp_sum_(dacc, lane);
    if (lane == 0u) lds_w[wid] = dws;
    BARRIER();
    float g = 1.0f / (1.0f + fast_expf_(-(lds_w[0]+lds_w[1]+lds_w[2]+lds_w[3]+lds_w[4]+lds_w[5]+lds_w[6]+lds_w[7])));
    float pv = (1.0f / (1.0f + fast_expf_(-(*(const float *)(post_in + (u64)idst * p_nb0))))) * p_sc + p_bias;
    const f32x4 * sh4 = (const f32x4 *) shexp;
    const f32x4 * mo4 = (const f32x4 *) moe;
    const f32x4 * r4  = (const f32x4 *)(residual + (u64)idst * r_nb1);
    f32x4 * h4 = (f32x4 *)(h_dst + (u64)idst * d_nb1);
    f32x4 ca = {0,0,0,0}, cb = {0,0,0,0};
    float sq = 0.0f;
    if (tid < n4) {
        f32x4 xv = mo4[tid] + sh4[tid] * g;
        ca = xv * pv + r4[tid];
        h4[tid] = ca;
        sq += ca[0]*ca[0] + ca[1]*ca[1] + ca[2]*ca[2] + ca[3]*ca[3];
    }
    if (tid2 < n4) {
        f32x4 xv = mo4[tid2] + sh4[tid2] * g;
        cb = xv * pv + r4[tid2];
        h4[tid2] = cb;
        sq += cb[0]*cb[0] + cb[1]*cb[1] + cb[2]*cb[2] + cb[3]*cb[3];
    }
    BARRIER();
    float sws = warp_sum_(sq, lane);
    if (lane == 0u) lds_w[wid] = sws;
    BARRIER();
    float tot = lds_w[0]+lds_w[1]+lds_w[2]+lds_w[3]+lds_w[4]+lds_w[5]+lds_w[6]+lds_w[7];
    float inv = 1.0f / sqrtf(tot / (float)n_embd + eps);
    const f32x4 * w4 = (const f32x4 *)((const u8 *)rms_w + (u64)idst * w_nb1);
    f32x4 * nd4 = (f32x4 *)(norm_dst + (u64)idst * n_nb1);
    if (tid < n4)  nd4[tid]  = ca * (w4[tid]  * inv);
    if (tid2 < n4) nd4[tid2] = cb * (w4[tid2] * inv);
"""))
    # Fused Shared-Expert Gate + Add: g = sigmoid(dot(w, x)), dst = moe_out + shexp_out * g (4 ops -> 1 WG! -120 barriers/tok!)
    out.append(emit_kernel("k_shexp_gate_add_f32",
        ["const float * w", "const float * x", "const float * shexp", "const float * moe", "float * dst", "u32 n"], """
    __attribute__((address_space(3), aligned(16))) static float lds_w[8];
    const u32 tid = LID_X();
    const u32 lane = tid & 31u;
    const u32 wid = tid >> 5;
    const u32 n4 = n >> 2;
    const f32x4 * w4 = (const f32x4 *) w;
    const f32x4 * x4 = (const f32x4 *) x;
    float acc = 0.0f;
    for (u32 i = tid; i < n4; i += 256u) {
        f32x4 wv = w4[i], xv = x4[i];
        acc += wv[0]*xv[0] + wv[1]*xv[1] + wv[2]*xv[2] + wv[3]*xv[3];
    }
    float ws = warp_sum_(acc, lane);
    if (lane == 0u) lds_w[wid] = ws;
    BARRIER();
    float dot = lds_w[0] + lds_w[1] + lds_w[2] + lds_w[3]
              + lds_w[4] + lds_w[5] + lds_w[6] + lds_w[7];
    float g = 1.0f / (1.0f + fast_expf_(-dot));
    const f32x4 * s4 = (const f32x4 *) shexp;
    const f32x4 * m4 = (const f32x4 *) moe;
    f32x4 * d4 = (f32x4 *) dst;
    for (u32 i = tid; i < n4; i += 256u) {
        d4[i] = m4[i] + s4[i] * g;
    }
"""))
    # Fast 4-pass 8-bit Radix Select for unordered GGML_OP_TOP_K (65.7 us -> ~5 us on n=8192, k=2048!)
    out.append(emit_kernel("k_topk_radix_f32",
        ["const u8 * src", "u8 * dst", "u32 n", "u32 out_count", "u64 s_nb1", "u64 d_nb1"], r"""
    __attribute__((address_space(3), aligned(16))) static u32 lds_hist[256];
    __attribute__((address_space(3), aligned(16))) static u32 lds_meta[4];
    const u32 tid = LID_X();
    const u32 row = WG_X();
    const float * sp = (const float *)(src + (u64)row * s_nb1);
    i32 * dp = (i32 *)(dst + (u64)row * d_nb1);
    #define F32_ORD_(F_) ({ float _f = (F_); u32 _k = 0u; if (_f == _f) { if (_f == 0.0f) _f = 0.0f; union { float fv; u32 u; } _v; _v.fv = _f; _k = (_v.u & 0x80000000u) ? (~_v.u) : (_v.u ^ 0x80000000u); } _k; })
    u32 prefix = 0u;
    u32 rem = out_count;
    for (u32 pass = 0u; pass < 4u; ++pass) {
        u32 shift = 24u - pass * 8u;
        u32 mask = (pass == 0u) ? 0u : (~0u << (shift + 8u));
        lds_hist[tid] = 0u;
        BARRIER();
        for (u32 i = tid; i < n; i += 256u) {
            u32 key = F32_ORD_(sp[i]);
            if ((key & mask) == prefix) {
                __atomic_fetch_add(&lds_hist[(key >> shift) & 255u], 1u, __ATOMIC_RELAXED);
            }
        }
        BARRIER();
        if (tid == 0u) {
            u32 acc = 0u;
            u32 chosen = 0u;
            u32 new_rem = rem;
            for (i32 b = 255; b >= 0; --b) {
                u32 c = lds_hist[(u32)b];
                if (acc + c >= rem) {
                    chosen = (u32)b;
                    new_rem = rem - acc;
                    break;
                }
                acc += c;
            }
            lds_meta[0] = chosen;
            lds_meta[1] = new_rem;
        }
        BARRIER();
        prefix |= (lds_meta[0] << shift);
        rem = lds_meta[1];
    }
    if (tid == 0u) {
        lds_meta[2] = 0u;  // output write cursor
        lds_meta[3] = rem; // remaining equal-key slots
    }
    BARRIER();
    for (u32 i = tid; i < n; i += 256u) {
        u32 key = F32_ORD_(sp[i]);
        if (key > prefix) {
            u32 p = __atomic_fetch_add(&lds_meta[2], 1u, __ATOMIC_RELAXED);
            if (p < out_count) dp[p] = (i32)i;
        } else if (key == prefix) {
            u32 prev = __atomic_fetch_sub(&lds_meta[3], 1u, __ATOMIC_RELAXED);
            if ((i32)prev > 0) {
                u32 p = __atomic_fetch_add(&lds_meta[2], 1u, __ATOMIC_RELAXED);
                if (p < out_count) dp[p] = (i32)i;
            }
        }
    }
    #undef F32_ORD_
"""))
    # Fast Bitset TOP_K_MASK: 4 KB LDS bitset (16 WGs/CU vs 2!) + 100% coalesced u32x4/f32x4 sweep + multi-WG split for small T!
    out.append(emit_kernel("k_top_k_mask_fast",
        ["const u8 * mask", "const u8 * top_k", "const u8 * score", "u8 * dst",
         "u32 is_f16", "u32 n_kv", "u32 chunk_kv", "u32 ne1", "u32 ne2", "u32 ne3",
         "u32 mask_ne1", "u32 mask_ne2", "u32 mask_ne3",
         "u32 n_top", "u32 n_pick", "u32 has_score",
         "u64 m_nb1", "u64 m_nb2", "u64 m_nb3",
         "u64 d_nb1", "u64 d_nb2", "u64 d_nb3",
         "u64 t_nb1", "u64 t_nb2", "u64 t_nb3",
         "u64 s_nb1", "u64 s_nb2", "u64 s_nb3"], r"""
    __attribute__((address_space(3), aligned(16))) static u32 lds_bits[1024]; // 4 KB -> up to 32768 kv/chunk!
    const u32 tid = LID_X();
    const u64 ir  = (u64)WG_X();
    const u64 n_rows = (u64)ne1 * ne2 * ne3;
    if (ir >= n_rows) return;
    const u32 c_start = WG_Y() * chunk_kv;
    if (c_start >= n_kv) return;
    const u32 c_end = (c_start + chunk_kv < n_kv) ? (c_start + chunk_kv) : n_kv;
    const u32 clen  = c_end - c_start;
    const u32 n_words = (clen + 31u) >> 5;
    for (u32 w = tid; w < n_words; w += 256u) lds_bits[w] = 0u;
    BARRIER();

    const u32 i1 = (u32)(ir % ne1);
    const u64 tt = ir / ne1;
    const u32 i2 = (u32)(tt % ne2);
    const u32 i3 = (u32)(tt / ne2);
    const i32 * tp = (const i32 *)(top_k + (u64)i1 * t_nb1 + (u64)i2 * t_nb2 + (u64)i3 * t_nb3);
    const u32 lim = (n_pick < c_end) ? n_pick : c_end;
    const u32 n_top4 = n_top >> 2;
    if ((((u64)tp) & 15u) == 0u) {
        const u32x4 * tp4 = (const u32x4 *)tp;
        for (u32 j = tid; j < n_top4; j += 256u) {
            u32x4 pv = tp4[j];
            #pragma unroll
            for (u32 q = 0u; q < 4u; ++q) {
                i32 p = (i32)pv[q];
                if (p >= (i32)c_start && p < (i32)lim) {
                    u32 rel = (u32)p - c_start;
                    __atomic_fetch_or(&lds_bits[rel >> 5], 1u << (rel & 31u), __ATOMIC_RELAXED);
                }
            }
        }
        for (u32 j = (n_top4 << 2) + tid; j < n_top; j += 256u) {
            i32 p = tp[j];
            if (p >= (i32)c_start && p < (i32)lim) {
                u32 rel = (u32)p - c_start;
                __atomic_fetch_or(&lds_bits[rel >> 5], 1u << (rel & 31u), __ATOMIC_RELAXED);
            }
        }
    } else {
        for (u32 j = tid; j < n_top; j += 256u) {
            i32 p = tp[j];
            if (p >= (i32)c_start && p < (i32)lim) {
                u32 rel = (u32)p - c_start;
                __atomic_fetch_or(&lds_bits[rel >> 5], 1u << (rel & 31u), __ATOMIC_RELAXED);
            }
        }
    }
    BARRIER();

    const u8 * mrow = mask + (u64)(i1 % mask_ne1) * m_nb1 + (u64)(i2 % mask_ne2) * m_nb2 + (u64)(i3 % mask_ne3) * m_nb3;
    u8 * drow = dst + (u64)i1 * d_nb1 + (u64)i2 * d_nb2 + (u64)i3 * d_nb3;
    const float * srow = has_score ? (const float *)(score + (u64)i1 * s_nb1 + (u64)i2 * s_nb2 + (u64)i3 * s_nb3) : (const float *)0;
    const float ninf_f = neg_inf_f();

    if (is_f16) {
        const u16 ninf16 = f32_to_fp16(ninf_f);
        const u32 ninf2 = (u32)ninf16 * 0x00010001u;
        const u32 clen8 = clen >> 3;
        for (u32 b = tid; b < clen8; b += 256u) {
            u32 rel = b << 3;
            u32 c = c_start + rel;
            u32 m8 = (lds_bits[rel >> 5] >> (rel & 31u)) & 0xffu;
            u32x4 out = {ninf2, ninf2, ninf2, ninf2};
            if (m8 != 0u) {
                if (has_score) {
                    if (m8 & 0x0fu) {
                        f32x4 s0 = *(const f32x4 *)(srow + c);
                        if (!(s0[0] > ninf_f)) m8 &= ~1u;
                        if (!(s0[1] > ninf_f)) m8 &= ~2u;
                        if (!(s0[2] > ninf_f)) m8 &= ~4u;
                        if (!(s0[3] > ninf_f)) m8 &= ~8u;
                    }
                    if (m8 & 0xf0u) {
                        f32x4 s1 = *(const f32x4 *)(srow + c + 4u);
                        if (!(s1[0] > ninf_f)) m8 &= ~16u;
                        if (!(s1[1] > ninf_f)) m8 &= ~32u;
                        if (!(s1[2] > ninf_f)) m8 &= ~64u;
                        if (!(s1[3] > ninf_f)) m8 &= ~128u;
                    }
                }
                if (m8 != 0u) {
                    u32x4 mv = *(const u32x4_u *)(mrow + (u64)c * 2u);
                    #pragma unroll
                    for (u32 q = 0u; q < 4u; ++q) {
                        u32 lo = (m8 & (1u << (q*2u)))      ? (mv[q] & 0xffffu)     : (u32)ninf16;
                        u32 hi = (m8 & (1u << (q*2u + 1u))) ? (mv[q] & 0xffff0000u) : ((u32)ninf16 << 16);
                        out[q] = lo | hi;
                    }
                }
            }
            *(u32x4_u *)(drow + (u64)c * 2u) = out;
        }
        for (u32 rel = (clen8 << 3) + tid; rel < clen; rel += 256u) {
            u32 c = c_start + rel;
            u32 bit = (lds_bits[rel >> 5] >> (rel & 31u)) & 1u;
            if (bit && has_score && !(srow[c] > ninf_f)) bit = 0u;
            *(u16 *)(drow + (u64)c * 2u) = bit ? *(const u16 *)(mrow + (u64)c * 2u) : ninf16;
        }
    } else {
        const u32 clen4 = clen >> 2;
        for (u32 b = tid; b < clen4; b += 256u) {
            u32 rel = b << 2;
            u32 c = c_start + rel;
            u32 m4 = (lds_bits[rel >> 5] >> (rel & 31u)) & 0xfu;
            f32x4 out = {ninf_f, ninf_f, ninf_f, ninf_f};
            if (m4 != 0u) {
                if (has_score) {
                    f32x4 s0 = *(const f32x4 *)(srow + c);
                    if (!(s0[0] > ninf_f)) m4 &= ~1u;
                    if (!(s0[1] > ninf_f)) m4 &= ~2u;
                    if (!(s0[2] > ninf_f)) m4 &= ~4u;
                    if (!(s0[3] > ninf_f)) m4 &= ~8u;
                }
                if (m4 != 0u) {
                    const float * mp = (const float *)(mrow + (u64)c * 4u);
                    if (m4 & 1u) out[0] = mp[0];
                    if (m4 & 2u) out[1] = mp[1];
                    if (m4 & 4u) out[2] = mp[2];
                    if (m4 & 8u) out[3] = mp[3];
                }
            }
            *(f32x4 *)(drow + (u64)c * 4u) = out;
        }
        for (u32 rel = (clen4 << 2) + tid; rel < clen; rel += 256u) {
            u32 c = c_start + rel;
            u32 bit = (lds_bits[rel >> 5] >> (rel & 31u)) & 1u;
            if (bit && has_score && !(srow[c] > ninf_f)) bit = 0u;
            *(float *)(drow + (u64)c * 4u) = bit ? *(const float *)(mrow + (u64)c * 4u) : ninf_f;
        }
    }
""", attrs="amdgpu_flat_work_group_size(256, 256)"))

    # TOP_K_MASK: in-LDS scatter + coalesced u32x4 flush (ZERO random 2B DRAM stores -> 4x faster at kv=8192!)
    out.append(emit_kernel("k_top_k_mask",
        ["const u8 * mask", "const u8 * top_k", "const u8 * score",
         "const u8 * blocks", "const u8 * extra", "u8 * dst",
         "u32 is_f16", "u32 n_kv", "u32 ne1", "u32 ne2", "u32 ne3",
         "u32 mask_ne1", "u32 mask_ne2", "u32 mask_ne3",
         "u32 n_top", "u32 n_blk", "u32 n_pick", "u32 n_extra",
         "u32 has_score", "u32 has_blocks", "u32 has_extra",
         "u64 m_nb1", "u64 m_nb2", "u64 m_nb3",
         "u64 d_nb1", "u64 d_nb2", "u64 d_nb3",
         "u64 t_nb0", "u64 t_nb1", "u64 t_nb2", "u64 t_nb3",
         "u64 s_nb0", "u64 s_nb1", "u64 s_nb2", "u64 s_nb3",
         "u64 b_nb0", "u64 b_nb1",
         "u64 e_nb0", "u64 e_nb1", "u64 e_nb2", "u64 e_nb3"], """
    __attribute__((address_space(3), aligned(16))) static u32 lds_buf[8192];
    const u32 tid = LID_X();
    const u64 ir = (u64) WG_X();
    const u64 n_rows = (u64) ne1 * ne2 * ne3;
    if (ir >= n_rows) return;
    const u32 i1 = (u32)(ir % ne1);
    const u64 tt = ir / ne1;
    const u32 i2 = (u32)(tt % ne2);
    const u32 i3 = (u32)(tt / ne2);
    const u8 * mrow = mask + (u64)(i1 % mask_ne1) * m_nb1 + (u64)(i2 % mask_ne2) * m_nb2 + (u64)(i3 % mask_ne3) * m_nb3;
    u8 * drow = dst + (u64)i1 * d_nb1 + (u64)i2 * d_nb2 + (u64)i3 * d_nb3;
    const u8 * trow = top_k + (u64)i1 * t_nb1 + (u64)i2 * t_nb2 + (u64)i3 * t_nb3;
    const bool use_lds = is_f16 ? (n_kv <= 16384u) : (n_kv <= 8192u);
    if (use_lds) {
        __attribute__((address_space(3))) u16 * l16 = (__attribute__((address_space(3))) u16 *)lds_buf;
        __attribute__((address_space(3))) float * l32 = (__attribute__((address_space(3))) float *)lds_buf;
        if (is_f16) {
            const u32 ninf2 = (u32)f32_to_fp16(neg_inf_f()) * 0x00010001u;
            const u32 n_u32 = (n_kv + 1u) >> 1;
            for (u32 c = tid; c < n_u32; c += 256u) lds_buf[c] = ninf2;
        } else {
            const float ninf = neg_inf_f();
            for (u32 c = tid; c < n_kv; c += 256u) l32[c] = ninf;
        }
        BARRIER();
        if (!has_blocks) {
            for (u32 j = tid; j < n_top; j += 256u) {
                i32 p = *(const i32 *)(trow + (u64)j * t_nb0);
                if (p < 0 || p >= (i32)n_pick || p >= (i32)n_kv) continue;
                if (has_score) {
                    float s = *(const float *)(score + (u64)p * s_nb0 + (u64)i1 * s_nb1 + (u64)i2 * s_nb2 + (u64)i3 * s_nb3);
                    if (!(s > -pos_inf_f())) continue;
                }
                if (is_f16) l16[p] = *(const u16 *)(mrow + (u64)p * 2u);
                else l32[p] = *(const float *)(mrow + (u64)p * 4u);
            }
        } else {
            const u32 tot = n_top * n_blk;
            for (u32 idx = tid; idx < tot; idx += 256u) {
                u32 j = idx / n_blk;
                u32 k = idx - j * n_blk;
                i32 p = *(const i32 *)(trow + (u64)j * t_nb0);
                if (p < 0 || p >= (i32)n_pick) continue;
                if (has_score) {
                    float s = *(const float *)(score + (u64)p * s_nb0 + (u64)i1 * s_nb1 + (u64)i2 * s_nb2 + (u64)i3 * s_nb3);
                    if (!(s > -pos_inf_f())) continue;
                }
                i32 c = *(const i32 *)(blocks + (u64)k * b_nb0 + (u64)p * b_nb1);
                if (c >= 0 && c < (i32)n_kv) {
                    if (is_f16) l16[c] = *(const u16 *)(mrow + (u64)c * 2u);
                    else l32[c] = *(const float *)(mrow + (u64)c * 4u);
                }
            }
        }
        if (has_extra) {
            const u8 * erow = extra + (u64)i1 * e_nb1 + (u64)i2 * e_nb2 + (u64)i3 * e_nb3;
            for (u32 j = tid; j < n_extra; j += 256u) {
                i32 c = *(const i32 *)(erow + (u64)j * e_nb0);
                if (c >= 0 && c < (i32)n_kv) {
                    if (is_f16) l16[c] = *(const u16 *)(mrow + (u64)c * 2u);
                    else l32[c] = *(const float *)(mrow + (u64)c * 4u);
                }
            }
        }
        BARRIER();
        const u32 n_bytes = is_f16 ? (n_kv * 2u) : (n_kv * 4u);
        const u32 n_v4 = n_bytes >> 4;
        for (u32 c = tid; c < n_v4; c += 256u) {
            *(u32x4_u *)(drow + (u64)c * 16u) = ((const __attribute__((address_space(3))) u32x4 *)lds_buf)[c];
        }
        const u32 rem_b = n_v4 << 4;
        for (u32 c = rem_b + tid * 2u; c < n_bytes; c += 512u) {
            *(u16 *)(drow + c) = l16[c >> 1];
        }
        return;
    }
    if (is_f16) {
        const u16 ninf = f32_to_fp16(neg_inf_f());
        u16 * d16 = (u16 *)drow;
        for (u32 c = tid; c < n_kv; c += 256u) d16[c] = ninf;
    } else {
        const float ninf = neg_inf_f();
        float * d32 = (float *)drow;
        for (u32 c = tid; c < n_kv; c += 256u) d32[c] = ninf;
    }
    BARRIER();
    if (!has_blocks) {
        for (u32 j = tid; j < n_top; j += 256u) {
            i32 p = *(const i32 *)(trow + (u64)j * t_nb0);
            if (p < 0 || p >= (i32)n_pick || p >= (i32)n_kv) continue;
            if (has_score) {
                float s = *(const float *)(score + (u64)p * s_nb0 + (u64)i1 * s_nb1 + (u64)i2 * s_nb2 + (u64)i3 * s_nb3);
                if (!(s > -pos_inf_f())) continue;
            }
            if (is_f16) *(u16 *)(drow + (u64)p * 2u) = *(const u16 *)(mrow + (u64)p * 2u);
            else *(float *)(drow + (u64)p * 4u) = *(const float *)(mrow + (u64)p * 4u);
        }
    } else {
        const u32 tot = n_top * n_blk;
        for (u32 idx = tid; idx < tot; idx += 256u) {
            u32 j = idx / n_blk;
            u32 k = idx - j * n_blk;
            i32 p = *(const i32 *)(trow + (u64)j * t_nb0);
            if (p < 0 || p >= (i32)n_pick) continue;
            if (has_score) {
                float s = *(const float *)(score + (u64)p * s_nb0 + (u64)i1 * s_nb1 + (u64)i2 * s_nb2 + (u64)i3 * s_nb3);
                if (!(s > -pos_inf_f())) continue;
            }
            i32 c = *(const i32 *)(blocks + (u64)k * b_nb0 + (u64)p * b_nb1);
            if (c >= 0 && c < (i32)n_kv) {
                if (is_f16) *(u16 *)(drow + (u64)c * 2u) = *(const u16 *)(mrow + (u64)c * 2u);
                else *(float *)(drow + (u64)c * 4u) = *(const float *)(mrow + (u64)c * 4u);
            }
        }
    }
    if (has_extra) {
        const u8 * erow = extra + (u64)i1 * e_nb1 + (u64)i2 * e_nb2 + (u64)i3 * e_nb3;
        for (u32 j = tid; j < n_extra; j += 256u) {
            i32 c = *(const i32 *)(erow + (u64)j * e_nb0);
            if (c >= 0 && c < (i32)n_kv) {
                if (is_f16) *(u16 *)(drow + (u64)c * 2u) = *(const u16 *)(mrow + (u64)c * 2u);
                else *(float *)(drow + (u64)c * 4u) = *(const float *)(mrow + (u64)c * 4u);
            }
        }
    }
"""))
    # ggml_internal_top_k_rows: single-row and grouped variants (used by Qwen4 sparse attention!)
    out.append(emit_kernel("k_top_k_rows_single",
        ["const u8 * top_k", "const u8 * score", "const u8 * blocks", "const u8 * extra", "u8 * dst",
         "u32 dtype", "u32 n_res", "u32 ne1", "u32 ne2", "u32 ne3",
         "u32 n_top", "u32 n_kv", "u32 n_blk", "u32 n_pick", "u32 n_extra",
         "u32 has_score", "u32 has_blocks", "u32 has_extra", "u32 is_list",
         "u64 sk0", "u64 sk1", "u64 sk2", "u64 sk3",
         "u64 ss0", "u64 ss1", "u64 ss2", "u64 ss3",
         "u64 sb0", "u64 sb1",
         "u64 se0", "u64 se1", "u64 se2", "u64 se3",
         "u64 sd1", "u64 sd2", "u64 sd3"], """
    __attribute__((address_space(3), aligned(16))) static i32 lds_picks[4096];
    const u32 tid = LID_X();
    const u64 ir = (u64) WG_X();
    const u64 n_rows = (u64) ne1 * ne2 * ne3;
    if (ir >= n_rows) return;
    const u32 i1 = (u32)(ir % ne1);
    const u64 tt = ir / ne1;
    const u32 i2 = (u32)(tt % ne2);
    const u32 i3 = (u32)(tt / ne2);
    const u8 * tk_row = top_k + (u64)i1 * sk1 + (u64)i2 * sk2 + (u64)i3 * sk3;
    u8 * drow = dst + (u64)i1 * sd1 + (u64)i2 * sd2 + (u64)i3 * sd3;
    const u32 n_tb = n_top * n_blk;
    if (n_top <= 4096u) {
        u32 P = 1u;
        while (P < n_top) P <<= 1;
        for (u32 j = tid; j < P; j += 256u) {
            lds_picks[j] = (j < n_top) ? *(const i32 *)(tk_row + (u64)j * sk0) : 0x7fffffff;
        }
        BARRIER();
        // O(n_top log^2 n_top) in-LDS bitonic sort ascending (50x faster than O(n_top^2) at n_top=2048!)
        for (u32 ksz = 2u; ksz <= P; ksz <<= 1) {
            for (u32 j = ksz >> 1; j > 0u; j >>= 1) {
                for (u32 idx = tid; idx < (P >> 1); idx += 256u) {
                    u32 mask = j - 1u;
                    u32 i = ((idx & ~mask) << 1) | (idx & mask);
                    u32 ip = i | j;
                    i32 va = lds_picks[i], vb = lds_picks[ip];
                    bool dir = ((i & ksz) == 0u);
                    if (dir ? (va > vb) : (va < vb)) {
                        lds_picks[i] = vb;
                        lds_picks[ip] = va;
                    }
                }
                BARRIER();
            }
        }
        const u16 h_zero = f32_to_fp16(0.0f);
        const u16 h_ninf = f32_to_fp16(neg_inf_f());
        for (u32 e = tid; e < n_res; e += 256u) {
            i32 c = -1;
            if (e < n_tb) {
                u32 k = e / n_blk;
                u32 b_off = e - k * n_blk;
                i32 p = lds_picks[k];
                bool live = (p >= 0 && p < (i32)n_pick);
                if (live && has_score) {
                    float sv = *(const float *)(score + (u64)p * ss0 + (u64)i1 * ss1 + (u64)i2 * ss2 + (u64)i3 * ss3);
                    live = (sv > -pos_inf_f());
                }
                if (live) c = has_blocks ? *(const i32 *)(blocks + (u64)b_off * sb0 + (u64)p * sb1) : p;
            } else if (has_extra && e < n_tb + n_extra) {
                u32 ex = e - n_tb;
                c = *(const i32 *)(extra + (u64)ex * se0 + (u64)i1 * se1 + (u64)i2 * se2 + (u64)i3 * se3);
            }
            if (c < 0 || c >= (i32)n_kv) c = -1;
            if (is_list) ((i32 *)drow)[e] = c;
            else if (dtype == 1u) ((u16 *)drow)[e] = (c >= 0) ? h_zero : h_ninf;
            else ((float *)drow)[e] = (c >= 0) ? 0.0f : neg_inf_f();
        }
        return;
    }
    for (u32 e = tid; e < n_res; e += 256u) {
        i32 c = -1;
        u32 d = e;
        if (e < n_tb) {
            u32 k = e / n_blk;
            u32 b_off = e - k * n_blk;
            i32 p = *(const i32 *)(tk_row + (u64)k * sk0);
            u32 r = 0u;
            for (u32 j = 0u; j < n_top; ++j) {
                i32 pj = *(const i32 *)(tk_row + (u64)j * sk0);
                if (pj < p || (pj == p && j < k)) ++r;
            }
            d = r * n_blk + b_off;
            bool live = (p >= 0 && p < (i32)n_pick);
            if (live && has_score) {
                float sv = *(const float *)(score + (u64)p * ss0 + (u64)i1 * ss1 + (u64)i2 * ss2 + (u64)i3 * ss3);
                live = (sv > -pos_inf_f());
            }
            if (live) c = has_blocks ? *(const i32 *)(blocks + (u64)b_off * sb0 + (u64)p * sb1) : p;
        } else if (has_extra && e < n_tb + n_extra) {
            u32 ex = e - n_tb;
            c = *(const i32 *)(extra + (u64)ex * se0 + (u64)i1 * se1 + (u64)i2 * se2 + (u64)i3 * se3);
        }
        if (c < 0 || c >= (i32)n_kv) c = -1;
        if (is_list) ((i32 *)drow)[d] = c;
        else if (dtype == 1u) ((u16 *)drow)[d] = f32_to_fp16(c >= 0 ? 0.0f : neg_inf_f());
        else ((float *)drow)[d] = (c >= 0) ? 0.0f : neg_inf_f();
    }
"""))
    out.append(emit_kernel("k_top_k_rows_grouped",
        ["const u8 * top_k", "const u8 * score", "const u8 * blocks", "const u8 * extra", "u8 * dst",
         "u32 dtype", "u32 n_res", "u32 ne1", "u32 ne2", "u32 ne3",
         "u32 n_top", "u32 tk_ne1", "u32 n_kv", "u32 n_group", "u32 n_blk", "u32 n_pick", "u32 n_extra",
         "u32 has_score", "u32 has_blocks", "u32 has_extra", "u32 is_list",
         "u64 sk0", "u64 sk1", "u64 sk2", "u64 sk3",
         "u64 ss0", "u64 ss1", "u64 ss2", "u64 ss3",
         "u64 sb0", "u64 sb1",
         "u64 se0", "u64 se1", "u64 se2", "u64 se3",
         "u64 sd1", "u64 sd2", "u64 sd3"], """
    __attribute__((address_space(3), aligned(16))) static u32 lds_rows[8192];
    __attribute__((address_space(3), aligned(16))) static u32 lds_wc[8];
    const u32 tid = LID_X();
    const u32 lane = tid & 31u;
    const u32 wid = tid >> 5;
    const u32 n_grp1 = (tk_ne1 + n_group - 1u) / n_group;
    const u64 ig = (u64) WG_X();
    if (ig >= (u64) n_grp1 * ne2 * ne3) return;
    const u32 g = (u32)(ig % n_grp1);
    const u64 tt = ig / n_grp1;
    const u32 i2 = (u32)(tt % ne2);
    const u32 i3 = (u32)(tt / ne2);
    const u16 h_zero = f32_to_fp16(0.0f);
    const u16 h_ninf = f32_to_fp16(neg_inf_f());
    #define EMIT_GR_(E_, C_, ROWS_) do { \
        i32 cc_ = ((C_) >= 0 && (C_) < (i32)n_kv) ? (C_) : -1; \
        if (is_list) { \
            ((i32 *)(dst + (u64)g * sd1 + (u64)i2 * sd2 + (u64)i3 * sd3))[(E_)] = cc_; \
        } else if (dtype == 1u) { \
            for (u32 jj_ = 0u; jj_ < n_group; ++jj_) { \
                u32 r_ = g * n_group + jj_; \
                if (r_ < ne1) { \
                    ((u16 *)(dst + (u64)r_ * sd1 + (u64)i2 * sd2 + (u64)i3 * sd3))[(E_)] = \
                        (cc_ >= 0 && (((ROWS_) >> jj_) & 1u)) ? h_zero : h_ninf; \
                } \
            } \
        } else { \
            for (u32 jj_ = 0u; jj_ < n_group; ++jj_) { \
                u32 r_ = g * n_group + jj_; \
                if (r_ < ne1) { \
                    ((float *)(dst + (u64)r_ * sd1 + (u64)i2 * sd2 + (u64)i3 * sd3))[(E_)] = \
                        (cc_ >= 0 && (((ROWS_) >> jj_) & 1u)) ? 0.0f : neg_inf_f(); \
                } \
            } \
        } \
    } while (0)
    u32 n_listed = 0u;
    for (u32 chunk0 = 0u; chunk0 < n_pick; chunk0 += 8192u) {
        const u32 clen = (n_pick - chunk0 > 8192u) ? 8192u : (n_pick - chunk0);
        for (u32 p = tid; p < clen; p += 256u) lds_rows[p] = 0u;
        BARRIER();
        const u32 tot_k = n_group * n_top;
        for (u32 k = tid; k < tot_k; k += 256u) {
            u32 j = k / n_top;
            u32 i1 = g * n_group + j;
            if (i1 >= tk_ne1) continue;
            u32 kt = k - j * n_top;
            i32 p = *(const i32 *)(top_k + (u64)kt * sk0 + (u64)i1 * sk1 + (u64)i2 * sk2 + (u64)i3 * sk3);
            if (p < (i32)chunk0 || p >= (i32)(chunk0 + clen)) continue;
            if (has_score) {
                float sv = *(const float *)(score + (u64)p * ss0 + (u64)i1 * ss1 + (u64)i2 * ss2 + (u64)i3 * ss3);
                if (!(sv > -pos_inf_f())) continue;
            }
            __atomic_fetch_or(&lds_rows[(u32)p - chunk0], 1u << j, __ATOMIC_RELAXED);
        }
        BARRIER();
        for (u32 p0 = 0u; p0 < clen; p0 += 256u) {
            u32 pl = p0 + tid;
            u32 rows = (pl < clen) ? lds_rows[pl] : 0u;
            u32 ballot = __builtin_amdgcn_ballot_w32(rows != 0u);
            if (lane == 0u) lds_wc[wid] = (u32) __builtin_popcount(ballot);
            BARRIER();
            u32 before = 0u, tot_w = 0u;
            #pragma unroll
            for (u32 w = 0u; w < 8u; ++w) {
                if (w < wid) before += lds_wc[w];
                tot_w += lds_wc[w];
            }
            BARRIER();
            if (rows != 0u) {
                u32 mask_lo = (lane == 0u) ? 0u : ((1u << lane) - 1u);
                u32 e0 = (n_listed + before + (u32) __builtin_popcount(ballot & mask_lo)) * n_blk;
                u32 pg = chunk0 + pl;
                for (u32 bi = 0u; bi < n_blk; ++bi) {
                    i32 c = has_blocks ? *(const i32 *)(blocks + (u64)bi * sb0 + (u64)pg * sb1) : (i32)pg;
                    if (e0 + bi < n_res) EMIT_GR_(e0 + bi, c, rows);
                }
            }
            n_listed += tot_w;
        }
        BARRIER();
    }
    const u32 e_extra = n_listed * n_blk;
    if (has_extra && n_extra > 0u) {
        const u32 tot_ex = n_group * n_extra;
        for (u32 k = tid; k < tot_ex; k += 256u) {
            u32 j = k / n_extra;
            u32 i1 = g * n_group + j;
            u32 ex = k - j * n_extra;
            i32 c = (i1 < tk_ne1) ? *(const i32 *)(extra + (u64)ex * se0 + (u64)i1 * se1 + (u64)i2 * se2 + (u64)i3 * se3) : -1;
            if (e_extra + k < n_res) EMIT_GR_(e_extra + k, c, 1u << j);
        }
    }
    const u32 e_pad = e_extra + (has_extra ? n_group * n_extra : 0u);
    for (u32 e = e_pad + tid; e < n_res; e += 256u) {
        EMIT_GR_(e, -1, 0u);
    }
    #undef EMIT_GR_
"""))
    return out


def emit_sort_kernels():
    out = []
    for use_lds in (True, False):
        name = "k_bitonic_lds_f32" if use_lds else "k_bitonic_global_f32"
        params = ["const float * src", "u8 * dst"]
        if not use_lds:
            params.append("u8 * scratch")
        params += ["u32 n", "u32 P", "u32 out_count", "u32 asc", "u32 bdim",
                   "u64 s_row", "u64 d_row"]
        scratch_init = """
    u32 * arr = (u32 *) lds_mm;
""" if use_lds else """
    u32 * arr = (u32 *) (scratch + (u64) WG_X() * P * 4u);
"""
        gbar = "BARRIER" if use_lds else "GBARRIER"
        body = f"""
    u32 row = WG_X();
    u32 tid = LID_X();
    const float * sr = (const float *) ((const u8 *) src + (u64) row * s_row);
{scratch_init}
    for (u32 i = tid; i < P; i += bdim) arr[i] = (i < n) ? i : 0xffffffffu;
    {gbar}();
    for (u32 ksz = 2u; ksz <= P; ksz <<= 1) {{
        for (u32 j = ksz >> 1; j > 0u; j >>= 1) {{
            for (u32 i = tid; i < P; i += bdim) {{
                u32 ip = i ^ j;
                if (ip > i) {{
                    u32 a = arr[i];
                    u32 b = arr[ip];
                    bool ab = idx_better_(sr, a, b, asc);
                    bool dir = ((i & ksz) == 0u);
                    if (dir ? !ab : ab) {{
                        arr[i] = b;
                        arr[ip] = a;
                    }}
                }}
            }}
            {gbar}();
        }}
    }}
    u8 * drow = dst + (u64) row * d_row;
    for (u32 i = tid; i < out_count; i += bdim) {{
        *(i32 *) (drow + (u64) i * 4u) = (i32) arr[i];
    }}
"""
        out.append(emit_kernel(name, params, body))
    # Single-launch in-LDS (val, idx) bitonic sort for P <= 4096 (32 KiB) and P <= 8192 (64 KiB) -> 25x faster!
    for max_p, sfx in ((4096, "4k"), (8192, "8k")):
        out.append(emit_kernel(f"k_bitonic_lds{sfx}_f32",
            ["const float * src", "u8 * dst",
             "u32 n", "u32 P", "u32 out_count", "u32 asc",
             "u64 s_row", "u64 d_row"], f"""
    __attribute__((address_space(3), aligned(16))) static float lds_bv[{max_p}];
    __attribute__((address_space(3), aligned(16))) static u32   lds_bi[{max_p}];
    const u32 row = WG_X();
    const u32 tid = LID_X();
    const float * sr = (const float *) ((const u8 *) src + (u64) row * s_row);
    for (u32 i = tid; i < P; i += 256u) {{
        if (i < n) {{ lds_bv[i] = sr[i]; lds_bi[i] = i; }}
        else       {{ lds_bv[i] = 0.0f;  lds_bi[i] = 0xffffffffu; }}
    }}
    BARRIER();
    for (u32 ksz = 2u; ksz <= P; ksz <<= 1) {{
        for (u32 j = ksz >> 1; j > 0u; j >>= 1) {{
            for (u32 idx = tid; idx < (P >> 1); idx += 256u) {{
                u32 mask = j - 1u;
                u32 i = ((idx & ~mask) << 1) | (idx & mask);
                u32 ip = i | j;
                float va = lds_bv[i], vb = lds_bv[ip];
                u32 a = lds_bi[i], b = lds_bi[ip];
                bool ab = val_idx_better_(va, a, vb, b, asc);
                bool dir = ((i & ksz) == 0u);
                if (dir ? !ab : ab) {{
                    lds_bv[i] = vb; lds_bi[i] = b;
                    lds_bv[ip] = va; lds_bi[ip] = a;
                }}
            }}
            BARRIER();
        }}
    }}
    u8 * drow = dst + (u64) row * d_row;
    for (u32 i = tid; i < out_count; i += 256u) {{
        *(i32 *)(drow + (u64) i * 4u) = (i32) lds_bi[i];
    }}
"""))
    return out


QCOPY_DEQUANT = [
    "q4_0", "q4_1", "q5_0", "q5_1", "q8_0", "q2_k", "q3_k", "q4_k", "q5_k", "q6_k",
    "iq4_nl", "iq4_xs", "mxfp4", "nvfp4", "q1_0", "q2_0", "tq1_0", "tq2_0", "ptq1_0",
    "iq2_xxs", "iq2_xs", "iq2_s", "iq3_xxs", "iq3_s", "iq1_s", "iq1_m",
]
QCOPY_QUANT = [
    "q4_0", "q4_1", "q5_0", "q5_1", "q8_0", "q2_k", "q3_k", "q4_k", "q5_k", "q6_k",
    "iq4_nl", "iq4_xs", "mxfp4", "nvfp4", "q1_0", "q2_0", "tq1_0", "tq2_0", "ptq1_0",
]

def qmeta(name):
    for entry in QTYPE_META:
        if entry[0] == name:
            return entry
    raise KeyError(name)

def emit_copy_quant_kernels():
    out = []
    # Dequant copy: for dst_contig==1, 1 thread per ELEMENT -> 100% coalesced writes!
    for tname in QCOPY_DEQUANT:
        _, _, blk, nbytes = qmeta(tname)
        body = f"""
    if (dst_contig) {{
        u64 e = (u64) WG_X() * 256u + LID_X();
        u64 total_elems = (u64) total_blocks * {blk}u;
        if (e >= total_elems) return;
        u64 jb = e / {blk}u;
        u32 j = (u32) (e - jb * {blk}u);
        u32 b0, i1, i2, i3;
        if (jb <= 0xffffffffull) {{
            u32 t = (u32) jb;
            b0 = t % s_ne0; t /= s_ne0;
            i1 = t % s_ne1; t /= s_ne1;
            i2 = t % s_ne2; i3 = t / s_ne2;
        }} else {{
            u64 t = jb;
            b0 = (u32) (t % s_ne0); t /= s_ne0;
            i1 = (u32) (t % s_ne1); t /= s_ne1;
            i2 = (u32) (t % s_ne2); i3 = (u32) (t / s_ne2);
        }}
        u64 soff = (u64) b0 * s_nb0 + (u64) i1 * s_nb1 + (u64) i2 * s_nb2 + (u64) i3 * s_nb3;
        ((float *) dst)[e] = dq_{tname}(src + soff, (i32) j);
        return;
    }}
    u64 jb = (u64) WG_X() * 256u + LID_X();
    if (jb >= total_blocks) return;
    u64 t = jb;
    u32 b0 = (u32) (t % s_ne0); t /= s_ne0;
    u32 i1 = (u32) (t % s_ne1); t /= s_ne1;
    u32 i2 = (u32) (t % s_ne2); t /= s_ne2;
    u32 i3 = (u32) t;
    u64 soff = (u64) b0 * s_nb0 + (u64) i1 * s_nb1 + (u64) i2 * s_nb2 + (u64) i3 * s_nb3;
    const u8 * sp = src + soff;
    u64 base = jb * {blk}u;
    for (u32 j = 0; j < {blk}u; ++j) {{
        u64 e = base + j;
        u64 tt = e;
        u32 d0 = (u32) (tt % d_ne0); tt /= d_ne0;
        u32 d1 = (u32) (tt % d_ne1); tt /= d_ne1;
        u32 d2 = (u32) (tt % d_ne2); tt /= d_ne2;
        u32 d3 = (u32) tt;
        u64 doff = (u64) d0 * d_nb0 + (u64) d1 * d_nb1 + (u64) d2 * d_nb2 + (u64) d3 * d_nb3;
        *(float *) (dst + doff) = dq_{tname}(sp, (i32) j);
    }}
"""
        out.append(emit_kernel(f"k_copy_dequant_{tname}",
            ["const u8 * src", "u8 * dst",
             "u32 s_ne0", "u32 s_ne1", "u32 s_ne2", "u32 s_ne3",
             "u32 d_ne0", "u32 d_ne1", "u32 d_ne2", "u32 d_ne3",
             "u32 total_blocks", "u32 dst_contig",
             "u64 s_nb0", "u64 s_nb1", "u64 s_nb2", "u64 s_nb3",
             "u64 d_nb0", "u64 d_nb1", "u64 d_nb2", "u64 d_nb3"], body))
    QCOPY_USES_LDS_MM = {"q2_k", "q3_k", "q4_k", "q5_k", "q6_k", "iq4_nl", "iq4_xs"}
    # Quant copy: 32 blocks per wave for scratch-free quantizers; 1/WG for lds_mm-scratch quantizers
    for tname in QCOPY_QUANT:
        _, _, blk, nbytes = qmeta(tname)
        if tname in QCOPY_USES_LDS_MM:
            head = """
    if (LID_X() != 0u) return;
    const u32 jb = WG_X();
    if (jb >= total_blocks) return;
    float * lbuf = lds_mm;"""
        else:
            lds_decl = (f"    float * lbuf = lds_mm + lane * {blk}u;" if blk <= 64
                        else f"    __attribute__((address_space(3), aligned(16))) static float lds_q[{32 * blk}];\n    float * lbuf = lds_q + lane * {blk}u;")
            head = f"""
    const u32 lane = LID_X();
    const u32 jb = WG_X() * 32u + lane;
    if (jb >= total_blocks) return;
{lds_decl}"""
        body = head + f"""
    u32 t = jb;
    u32 i0 = t % d_ne0; t /= d_ne0;
    u32 i1 = t % d_ne1; t /= d_ne1;
    u32 i2 = t % d_ne2;
    u32 i3 = t / d_ne2;
    u64 soff = (u64) (i0 * {blk}u) * s_nb0 + (u64) i1 * s_nb1 + (u64) i2 * s_nb2 + (u64) i3 * s_nb3;
    u64 doff = (u64) i0 * d_nb0 + (u64) i1 * d_nb1 + (u64) i2 * d_nb2 + (u64) i3 * d_nb3;
    if (stype == 0u && s_esize == 4u) {{
        const float * sf = (const float *) (src + soff);
        for (u32 j = 0; j < {blk}u; ++j) lbuf[j] = sf[j];
    }} else {{
        for (u32 j = 0; j < {blk}u; ++j) {{
            lbuf[j] = load_float_type(src, soff + (u64) j * s_esize, stype);
        }}
    }}
    q_{tname}_(lbuf, {("dst + doff" if tname in ("q2_k", "q3_k") else "(__attribute__((address_space(1))) u8 *)(dst + doff)")});
"""
        out.append(emit_kernel(f"k_copy_quant_{tname}",
            ["const u8 * src", "u8 * dst", "u32 s_esize", "u32 stype",
             "u32 d_ne0", "u32 d_ne1", "u32 d_ne2", "u32 d_ne3",
             "u32 total_blocks",
             "u64 s_nb0", "u64 s_nb1", "u64 s_nb2", "u64 s_nb3",
             "u64 d_nb0", "u64 d_nb1", "u64 d_nb2", "u64 d_nb3"], body))
    # 32-lane warp-parallel GPU quantizers (F32 contiguous dim0 -> q8_0, q4_0, q4_k, q5_k, q6_k, iq4_xs)
    out.append("#pragma clang fp contract(off)\n#pragma clang fp reciprocal(off)\n")
    wq_params = ["const u8 * src", "u8 * dst",
                 "u32 d_ne0", "u32 d_ne1", "u32 d_ne2", "u32 d_ne3",
                 "u32 total_blocks",
                 "u64 s_nb1", "u64 s_nb2", "u64 s_nb3",
                 "u64 d_nb0", "u64 d_nb1", "u64 d_nb2", "u64 d_nb3"]
    def wq_hdr(blk):
        return f"""
    const u32 tid = LID_X();
    const u32 lane = tid & 31u;
    const u32 wid = tid >> 5;
    const u32 jb = WG_X() * 4u + wid;
    if (jb >= total_blocks) return;
    u32 t = jb;
    u32 i0 = t % d_ne0; t /= d_ne0;
    u32 i1 = t % d_ne1; t /= d_ne1;
    u32 i2 = t % d_ne2;
    u32 i3 = t / d_ne2;
    const float * sf = (const float *)(src + (u64)(i0 * {blk}u) * 4u + (u64)i1 * s_nb1 + (u64)i2 * s_nb2 + (u64)i3 * s_nb3);
    u8 * dp = dst + (u64)i0 * d_nb0 + (u64)i1 * d_nb1 + (u64)i2 * d_nb2 + (u64)i3 * d_nb3;
"""
    # q8_0: 32 lanes = 32 elems coalesced + u32_u packed stores (4x fewer write transactions -> 220+ GB/s!)
    out.append(emit_kernel("k_quant_warp_q8_0", wq_params, wq_hdr(32) + r"""
    float v = sf[lane];
    float amax = warp_max_(fabsf(v), lane);
    float d = amax / 127.0f;
    float id = d ? (1.0f / d) : 0.0f;
    if (lane == 0u) q_st16_(dp, d);
    int q = q_round_even_(v * id);
    if (q > 127) q = 127;
    if (q < -127) q = -127;
    u32 b0 = (u32)(u8)(i8) q;
    u32 b1 = (u32) __builtin_amdgcn_ds_bpermute((int)((lane | 1u) * 4u), (int) b0);
    u32 b2 = (u32) __builtin_amdgcn_ds_bpermute((int)((lane | 2u) * 4u), (int) b0);
    u32 b3 = (u32) __builtin_amdgcn_ds_bpermute((int)((lane | 3u) * 4u), (int) b0);
    if ((lane & 3u) == 0u) {
        *(u32_u *)(dp + 2u + lane) = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
    }
"""))
    # q4_0: 32 lanes = 32 elems coalesced + u32_u packed stores (4x fewer write transactions -> 220+ GB/s!)
    out.append(emit_kernel("k_quant_warp_q4_0", wq_params, wq_hdr(32) + r"""
    float v = sf[lane];
    float maxv = warp_max_abs_val_(v, lane);
    float d = maxv / -8.0f;
    float id = d ? (1.0f / d) : 0.0f;
    int qv = (int)(i8)(v * id + 8.5f);
    if (qv > 15) qv = 15;
    qv &= 15;
    int qhi = __builtin_amdgcn_ds_bpermute((int)((lane | 16u) * 4u), qv);
    u32 b0 = (u32)(qv | (qhi << 4));
    u32 b1 = (u32) __builtin_amdgcn_ds_bpermute((int)((lane | 1u) * 4u), (int) b0);
    u32 b2 = (u32) __builtin_amdgcn_ds_bpermute((int)((lane | 2u) * 4u), (int) b0);
    u32 b3 = (u32) __builtin_amdgcn_ds_bpermute((int)((lane | 3u) * 4u), (int) b0);
    if (lane == 0u) q_st16_(dp, d);
    if (lane < 16u && (lane & 3u) == 0u) {
        *(u32_u *)(dp + 2u + lane) = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
    }
"""))
    # q4_k & q5_k: 4 superblocks/wave, 8 lanes/superblock, 1 LANE = 1 SUBBLOCK (32 floats)!
    # ZERO warp shuffles inside the is=0..nstep loop, 100% BIT-EXACT sequential 0..31 CPU order -> CPY 561/561 + 10x faster!
    for qname, nmax, rmin, nstep in (("q4_k", 15, "-1.0f", 20), ("q5_k", 31, "-0.5f", 15)):
        pack_sb = r"""
        const __attribute__((address_space(3))) float * lp_p = lds_w + sb * 256u + j * 32u;
        #pragma unroll
        for (u32 g = 0u; g < 8u; ++g) {
            u32 q0 = (d_j == 0.0f) ? 0u : (u32) q_max_i_(0, q_min_i_(15, q_nearest_((lp_p[g*4u+0u] + dm_j) / d_j)));
            u32 q1 = (d_j == 0.0f) ? 0u : (u32) q_max_i_(0, q_min_i_(15, q_nearest_((lp_p[g*4u+1u] + dm_j) / d_j)));
            u32 q2 = (d_j == 0.0f) ? 0u : (u32) q_max_i_(0, q_min_i_(15, q_nearest_((lp_p[g*4u+2u] + dm_j) / d_j)));
            u32 q3 = (d_j == 0.0f) ? 0u : (u32) q_max_i_(0, q_min_i_(15, q_nearest_((lp_p[g*4u+3u] + dm_j) / d_j)));
            u32 lo4 = q0 | (q1 << 8) | (q2 << 16) | (q3 << 24);
            u32 hi4 = (u32) __builtin_amdgcn_ds_bpermute((int)((lane | 1u) * 4u), (int) lo4);
            if ((j & 1u) == 0u) {
                *(u32_u *)(dp_my + 16u + (j >> 1) * 32u + g * 4u) = lo4 | (hi4 << 4);
            }
        }""" if qname == "q4_k" else r"""
        const __attribute__((address_space(3))) float * lp_p = lds_w + sb * 256u + j * 32u;
        u32 hb_my = 0u;
        #pragma unroll
        for (u32 g = 0u; g < 8u; ++g) {
            int l0 = (d_j == 0.0f) ? 0 : q_max_i_(0, q_min_i_(31, q_nearest_((lp_p[g*4u+0u] + dm_j) / d_j)));
            int l1 = (d_j == 0.0f) ? 0 : q_max_i_(0, q_min_i_(31, q_nearest_((lp_p[g*4u+1u] + dm_j) / d_j)));
            int l2 = (d_j == 0.0f) ? 0 : q_max_i_(0, q_min_i_(31, q_nearest_((lp_p[g*4u+2u] + dm_j) / d_j)));
            int l3 = (d_j == 0.0f) ? 0 : q_max_i_(0, q_min_i_(31, q_nearest_((lp_p[g*4u+3u] + dm_j) / d_j)));
            if (l0 > 15) { l0 -= 16; hb_my |= (1u << (g*4u+0u)); }
            if (l1 > 15) { l1 -= 16; hb_my |= (1u << (g*4u+1u)); }
            if (l2 > 15) { l2 -= 16; hb_my |= (1u << (g*4u+2u)); }
            if (l3 > 15) { l3 -= 16; hb_my |= (1u << (g*4u+3u)); }
            u32 lo4 = (u32)l0 | ((u32)l1 << 8) | ((u32)l2 << 16) | ((u32)l3 << 24);
            u32 hi4 = (u32) __builtin_amdgcn_ds_bpermute((int)((lane | 1u) * 4u), (int) lo4);
            if ((j & 1u) == 0u) {
                *(u32_u *)(dp_my + 48u + (j >> 1) * 32u + g * 4u) = lo4 | (hi4 << 4);
            }
        }
        u32 hb_all[8];
        #pragma unroll
        for (u32 k_ = 0u; k_ < 8u; ++k_) {
            hb_all[k_] = (u32) __builtin_amdgcn_ds_bpermute((int)((sb_base + k_) * 4u), (int) hb_my);
        }
        u32 qh4 = 0u;
        #pragma unroll
        for (u32 b_ = 0u; b_ < 4u; ++b_) {
            u32 idx = j * 4u + b_;
            u32 qb = 0u;
            #pragma unroll
            for (u32 k_ = 0u; k_ < 8u; ++k_) qb |= (((hb_all[k_] >> idx) & 1u) << k_);
            qh4 |= (qb << (b_ * 8u));
        }
        *(u32_u *)(dp_my + 16u + j * 4u) = qh4;"""
        out.append(emit_kernel(f"k_quant_warp_{qname}", wq_params, f"""
    __attribute__((address_space(3), aligned(16))) static float lds_x[4 * 4 * 256];
    const u32 tid = LID_X();
    const u32 lane = tid & 31u;
    const u32 wid = tid >> 5;
    const u32 jb_w0 = WG_X() * 16u + wid * 4u;
    if (jb_w0 >= total_blocks) return;
    __attribute__((address_space(3))) float * lds_w = lds_x + wid * 1024u;
    #pragma unroll
    for (u32 sbi = 0u; sbi < 4u; ++sbi) {{
        u32 jb_ = jb_w0 + sbi;
        if (jb_ < total_blocks) {{
            u32 t = jb_;
            u32 i0 = t % d_ne0; t /= d_ne0;
            u32 i1 = t % d_ne1; t /= d_ne1;
            u32 i2 = t % d_ne2;
            u32 i3 = t / d_ne2;
            const float * sf_ = (const float *)(src + (u64)(i0 * 256u) * 4u + (u64)i1 * s_nb1 + (u64)i2 * s_nb2 + (u64)i3 * s_nb3);
            #pragma unroll
            for (u32 r = 0u; r < 8u; ++r) lds_w[sbi * 256u + r * 32u + lane] = sf_[r * 32u + lane];
        }}
    }}
    __builtin_amdgcn_wave_barrier();
    __asm__ volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
    const u32 sb = lane >> 3;
    const u32 j  = lane & 7u;
    const u32 sb_base = sb * 8u;
    const u32 jb_my = jb_w0 + sb;
    const bool valid = (jb_my < total_blocks);
    float sc_my = 0.0f, mn_my = 0.0f;
    if (valid) {{
        const __attribute__((address_space(3))) float * lp = lds_w + sb * 256u + j * 32u;
        float sum_x2 = 0.0f;
        for (u32 i = 0u; i < 32u; ++i) {{ float x = lp[i]; sum_x2 += x * x; }}
        float rms = sqrtf(sum_x2 / 32.0f);
        float mn = lp[0], mx = lp[0], sum_w = 0.0f, sum_x = 0.0f;
        for (u32 i = 0u; i < 32u; ++i) {{
            float x = lp[i];
            if (x < mn) mn = x;
            if (x > mx) mx = x;
            float w = rms + fabsf(x);
            sum_w += w;
            sum_x += w * x;
        }}
        if (mn > 0.0f) mn = 0.0f;
        if (mx != mn) {{
            float iscale = (float){nmax} / (mx - mn);
            float scale = 1.0f / iscale;
            float best_err = 0.0f;
            for (u32 i = 0u; i < 32u; ++i) {{
                float x = lp[i];
                int l = q_max_i_(0, q_min_i_({nmax}, q_nearest_(iscale * (x - mn))));
                float diff = scale * (float)l + mn - x;
                best_err += (rms + fabsf(x)) * diff * diff;
            }}
            sc_my = scale;
            float best_mn = mn;
            for (int is = 0; is <= {nstep}; ++is) {{
                float isc = ({rmin} + 0.1f * (float)is + (float){nmax}) / (mx - best_mn);
                float sum_l = 0.0f, sum_l2 = 0.0f, sum_xl = 0.0f;
                for (u32 i = 0u; i < 32u; ++i) {{
                    float x = lp[i];
                    int l = q_max_i_(0, q_min_i_({nmax}, q_nearest_(isc * (x - best_mn))));
                    float fl = (float)l;
                    float wl = (rms + fabsf(x)) * fl;
                    sum_l += wl;
                    sum_l2 += wl * fl;
                    sum_xl += wl * x;
                }}
                float D = sum_w * sum_l2 - sum_l * sum_l;
                if (D > 0.0f) {{
                    float ts = (sum_w * sum_xl - sum_x * sum_l) / D;
                    float tm = (sum_l2 * sum_x - sum_l * sum_xl) / D;
                    if (tm > 0.0f) {{ tm = 0.0f; ts = sum_xl / sum_l2; }}
                    float err = 0.0f;
                    for (u32 i = 0u; i < 32u; ++i) {{
                        float x = lp[i];
                        int l = q_max_i_(0, q_min_i_({nmax}, q_nearest_(isc * (x - best_mn))));
                        float df = ts * (float)l + tm - x;
                        err += (rms + fabsf(x)) * df * df;
                    }}
                    if (err < best_err) {{ best_err = err; sc_my = ts; best_mn = tm; }}
                }}
            }}
            mn_my = -best_mn;
        }}
    }}
    float max_sc = sc_my, max_mn = mn_my;
    #pragma unroll
    for (u32 mask = 4u; mask >= 1u; mask >>= 1) {{
        union {{ float f; u32 u; }} a, b;
        a.f = max_sc; b.u = (u32) __builtin_amdgcn_ds_bpermute((int)((lane ^ mask) * 4u), (int) a.u);
        if (b.f > max_sc) max_sc = b.f;
        a.f = max_mn; b.u = (u32) __builtin_amdgcn_ds_bpermute((int)((lane ^ mask) * 4u), (int) a.u);
        if (b.f > max_mn) max_mn = b.f;
    }}
    float inv_sc = max_sc > 0.0f ? (63.0f / max_sc) : 0.0f;
    float inv_mn = max_mn > 0.0f ? (63.0f / max_mn) : 0.0f;
    int ls_i = q_nearest_(inv_sc * sc_my); if (ls_i > 63) ls_i = 63; if (ls_i < 0) ls_i = 0;
    int lm_i = q_nearest_(inv_mn * mn_my); if (lm_i > 63) lm_i = 63; if (lm_i < 0) lm_i = 0;
    u32 ls_my = (u32) ls_i, lm_my = (u32) lm_i;
    u16 h_d = f32_to_fp16(max_sc / 63.0f);
    u16 h_dm = f32_to_fp16(max_mn / 63.0f);
    float d_j = fp16_to_f32(h_d) * (float) ls_my;
    float dm_j = fp16_to_f32(h_dm) * (float) lm_my;
    if (valid) {{
        u32 t = jb_my;
        u32 i0 = t % d_ne0; t /= d_ne0;
        u32 i1 = t % d_ne1; t /= d_ne1;
        u32 i2 = t % d_ne2;
        u32 i3 = t / d_ne2;
        u8 * dp_my = dst + (u64)i0 * d_nb0 + (u64)i1 * d_nb1 + (u64)i2 * d_nb2 + (u64)i3 * d_nb3;
        u32 ls_all[8], lm_all[8];
        #pragma unroll
        for (u32 k_ = 0u; k_ < 8u; ++k_) {{
            ls_all[k_] = (u32) __builtin_amdgcn_ds_bpermute((int)((sb_base + k_) * 4u), (int) ls_my);
            lm_all[k_] = (u32) __builtin_amdgcn_ds_bpermute((int)((sb_base + k_) * 4u), (int) lm_my);
        }}
        if (j == 0u) {{
            *(u16_u *)(dp_my) = h_d;
            *(u16_u *)(dp_my + 2u) = h_dm;
            for (u32 k_ = 0u; k_ < 4u; ++k_) {{
                dp_my[4u + k_] = (u8)((ls_all[k_] & 63u) | ((ls_all[k_ + 4u] >> 4) << 6));
                dp_my[8u + k_] = (u8)((lm_all[k_] & 63u) | ((lm_all[k_ + 4u] >> 4) << 6));
                dp_my[12u + k_] = (u8)((ls_all[k_ + 4u] & 15u) | ((lm_all[k_ + 4u] & 15u) << 4));
            }}
        }}
{pack_sb}
    }}
"""))
    # q6_k: 2 superblocks/wave, 16 lanes/superblock, 1 LANE = 1 SUBBLOCK (16 floats)!
    out.append(emit_kernel("k_quant_warp_q6_k", wq_params, r"""
    __attribute__((address_space(3), aligned(16))) static float lds_x[4 * 2 * 256];
    __attribute__((address_space(3), aligned(16))) static u8 lds_L[4 * 2 * 256];
    const u32 tid = LID_X();
    const u32 lane = tid & 31u;
    const u32 wid = tid >> 5;
    const u32 jb_w0 = WG_X() * 8u + wid * 2u;
    if (jb_w0 >= total_blocks) return;
    __attribute__((address_space(3))) float * lds_w = lds_x + wid * 512u;
    __attribute__((address_space(3))) u8 * L_w = lds_L + wid * 512u;
    u8 * dp_sb0 = dst;
    u8 * dp_sb1 = dst;
    #pragma unroll
    for (u32 sbi = 0u; sbi < 2u; ++sbi) {
        u32 jb_ = jb_w0 + sbi;
        if (jb_ < total_blocks) {
            u32 t = jb_;
            u32 i0 = t % d_ne0; t /= d_ne0;
            u32 i1 = t % d_ne1; t /= d_ne1;
            u32 i2 = t % d_ne2;
            u32 i3 = t / d_ne2;
            const float * sf_ = (const float *)(src + (u64)(i0 * 256u) * 4u + (u64)i1 * s_nb1 + (u64)i2 * s_nb2 + (u64)i3 * s_nb3);
            u8 * dp_cur = dst + (u64)i0 * d_nb0 + (u64)i1 * d_nb1 + (u64)i2 * d_nb2 + (u64)i3 * d_nb3;
            if (sbi == 0u) dp_sb0 = dp_cur; else dp_sb1 = dp_cur;
            #pragma unroll
            for (u32 r = 0u; r < 8u; ++r) lds_w[sbi * 256u + r * 32u + lane] = sf_[r * 32u + lane];
        }
    }
    __builtin_amdgcn_wave_barrier();
    __asm__ volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
    const u32 sb = lane >> 4;
    const u32 ib = lane & 15u;
    const bool valid = (jb_w0 + sb < total_blocks);
    float xv[16];
    float sc_best = 0.0f;
    if (valid) {
        const __attribute__((address_space(3))) float * lp = lds_w + sb * 256u + ib * 16u;
        float maxv = 0.0f, amax = 0.0f;
        for (u32 i = 0u; i < 16u; ++i) {
            float x = lp[i];
            xv[i] = x;
            float ax = fabsf(x);
            if (ax > amax) { amax = ax; maxv = x; }
        }
        if (amax >= 1e-15f) {
            float iscale = -32.0f / maxv;
            float sumlx = 0.0f, suml2 = 0.0f;
            for (u32 i = 0u; i < 16u; ++i) {
                float x = xv[i];
                int l = q_max_i_(-32, q_min_i_(31, q_nearest_(iscale * x)));
                float fl = (float) l;
                float w = x * x;
                sumlx += w * x * fl;
                suml2 += w * fl * fl;
            }
            sc_best = suml2 ? (sumlx / suml2) : 0.0f;
            float best = sc_best * sumlx;
            for (int is = -9; is <= 9; ++is) {
                if (is == 0) continue;
                float isc = (-32.0f - 0.1f * (float) is) / maxv;
                float slx = 0.0f, sl2 = 0.0f;
                for (u32 i = 0u; i < 16u; ++i) {
                    float x = xv[i];
                    int l = q_max_i_(-32, q_min_i_(31, q_nearest_(isc * x)));
                    float fl = (float) l;
                    float w = x * x;
                    slx += w * x * fl;
                    sl2 += w * fl * fl;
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
    #pragma unroll
    for (u32 mask = 8u; mask >= 1u; mask >>= 1) {
        union { float f; u32 u; } a, b;
        a.f = gmax;
        b.u = (u32) __builtin_amdgcn_ds_bpermute((int)((lane ^ mask) * 4u), (int) a.u);
        u32 oib = (u32) __builtin_amdgcn_ds_bpermute((int)((lane ^ mask) * 4u), (int) gib);
        float a0 = fabsf(gmax), a1 = fabsf(b.f);
        if (a1 > a0 || (a1 == a0 && oib < gib)) { gmax = b.f; gib = oib; }
    }
    if (valid) {
        u8 * dp = sb ? dp_sb1 : dp_sb0;
        if (fabsf(gmax) < 1e-15f) {
            for (u32 i = 0u; i < 16u; ++i) L_w[sb * 256u + ib * 16u + i] = 0u;
            dp[192u + ib] = 0u;
            if (ib == 0u) *(u16_u *)(dp + 208u) = 0u;
        } else {
            float iscale = -128.0f / gmax;
            u16 h_d = f32_to_fp16(1.0f / iscale);
            if (ib == 0u) *(u16_u *)(dp + 208u) = h_d;
            float dv = fp16_to_f32(h_d);
            int sq = q_nearest_(iscale * sc_best);
            if (sq > 127) sq = 127;
            if (sq < -128) sq = -128;
            dp[192u + ib] = (u8)(i8) sq;
            float d = dv * (float)(i8) sq;
            for (u32 i = 0u; i < 16u; ++i) {
                int l = (d == 0.0f) ? 32 : (q_max_i_(-32, q_min_i_(31, q_nearest_(xv[i] / d))) + 32);
                L_w[sb * 256u + ib * 16u + i] = (u8) l;
            }
        }
    }
    __builtin_amdgcn_wave_barrier();
    __asm__ volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
    #pragma unroll
    for (u32 sbi = 0u; sbi < 2u; ++sbi) {
        if (jb_w0 + sbi < total_blocks) {
            u8 * dp = sbi ? dp_sb1 : dp_sb0;
            const __attribute__((address_space(3))) u8 * L = L_w + sbi * 256u;
            #pragma unroll
            for (u32 ch = 0u; ch < 2u; ++ch) {
                u32 j = ch * 128u;
                u8 l0 = L[j + lane], l1 = L[j + lane + 32u], l2 = L[j + lane + 64u], l3 = L[j + lane + 96u];
                dp[ch * 64u + lane] = (u8)((l0 & 15u) | ((l2 & 15u) << 4));
                dp[ch * 64u + 32u + lane] = (u8)((l1 & 15u) | ((l3 & 15u) << 4));
                dp[128u + ch * 32u + lane] = (u8)((l0 >> 4) | ((l1 >> 4) << 2) | ((l2 >> 4) << 4) | ((l3 >> 4) << 6));
            }
        }
    }
"""))
    # iq4_xs: 32 lanes/superblock + 4-step binary search q_best_iq4_fast_ -> >150x faster!
    out.append(emit_kernel("k_quant_warp_iq4_xs", wq_params, wq_hdr(256) + r"""
    const float v0 = (float) iq4nl_val(0u);
    float xv[8];
    float sc_a[8];
    float max_scale = 0.0f, amax_scale = 0.0f;
    #pragma unroll
    for (u32 ib = 0u; ib < 8u; ++ib) {
        float v = sf[32u * ib + lane];
        xv[ib] = v;
        float maxv = warp_max_abs_val_(v, lane);
        float dd = 0.0f;
        if (fabsf(maxv) >= 1e-15f) {
            float w = v * v;
            float inv_maxv = 1.0f / maxv;
            float best = -1.0f;
            #pragma unroll 4
            for (int t = 0; t < 16; ++t) {
                float idt = (t == 0) ? (-v0 * inv_maxv) : (((float)t - 8.0f + v0) * inv_maxv);
                float q = (float) iq4nl_val((u32) q_best_iq4_fast_(idt * v));
                float sqx, sq2, sq_u0, sq_u1;
                warp_sum4_(&sqx, &sq2, &sq_u0, &sq_u1, w * q * v, w * q * q, 0.0f, 0.0f, lane);
                if (t == 0) {
                    dd = (sq2 > 0.0f) ? (sqx / sq2) : 0.0f;
                    best = dd * sqx;
                } else if (sq2 > 0.0f && sqx * sqx > best * sq2) {
                    dd = sqx / sq2;
                    best = dd * sqx;
                }
            }
        }
        sc_a[ib] = dd;
        float ad = fabsf(dd);
        if (ad > amax_scale) { amax_scale = ad; max_scale = dd; }
    }
    float dscale = -max_scale / 32.0f;
    if (lane == 0u) q_st16_(dp, dscale);
    float id = dscale ? (1.0f / dscale) : 0.0f;
    u32 sh = 0u;
    u32 sl_bytes = 0u;
    #pragma unroll
    for (u32 ib = 0u; ib < 8u; ++ib) {
        int l = q_max_i_(-32, q_min_i_(31, q_nearest_(id * sc_a[ib])));
        float dl = dscale * (float) l;
        float idl = dl ? (1.0f / dl) : 0.0f;
        int qv = q_best_iq4_fast_(idl * xv[ib]);
        int qhi = __builtin_amdgcn_ds_bpermute((int)((lane | 16u) * 4u), qv);
        if (lane < 16u) dp[8u + ib * 16u + lane] = (u8)(qv | (qhi << 4));
        u32 lu = (u32)(l + 32);
        sh |= (lu >> 4) << (2u * ib);
        sl_bytes |= (lu & 15u) << (4u * ib);
    }
    if (lane == 0u) {
        dp[2u] = (u8) sh;
        dp[3u] = (u8)(sh >> 8);
        *(u32_u *)(dp + 4u) = sl_bytes;
    }
"""))
    out.append("#pragma clang fp contract(fast)\n#pragma clang fp reciprocal(on)\n")
    # Set rows quantized: 32-lane parallel for scratch-free quantizers; lane0 for lds_mm-scratch
    for tname in QCOPY_QUANT:
        _, _, blk, nbytes = qmeta(tname)
        if tname in QCOPY_USES_LDS_MM:
            head = """
    if (LID_X() != 0u) return;
    const u32 r = WG_X();
    if (r >= nr_total) return;
    float * lbuf = lds_mm;"""
            loop_hdr = "    for (u32 b = 0u; b < nblocks; ++b) {"
        else:
            lds_decl = (f"    float * lbuf = lds_mm + lane * {blk}u;" if blk <= 64
                        else f"    __attribute__((address_space(3), aligned(16))) static float lds_q[{32 * blk}];\n    float * lbuf = lds_q + lane * {blk}u;")
            head = f"""
    const u32 lane = LID_X();
    const u32 r = WG_X();
    if (r >= nr_total) return;
{lds_decl}"""
            loop_hdr = "    for (u32 b = lane; b < nblocks; b += 32u) {"
        body = head + f"""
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
    const u8 * srow = src + (u64) i01 * s_nb1 + (u64) i02 * s_nb2 + (u64) i03 * s_nb3;
    u8 * drow = dst + (u64) target * d_nb1 + (u64) i02 * d_nb2 + (u64) i03 * d_nb3;
    u32 se = type_elem_size_(stype);
    u32 nblocks = nc / {blk}u;
{loop_hdr}
        if (stype == 0u) {{
            const float * sf = (const float *) srow + b * {blk}u;
            for (u32 j = 0; j < {blk}u; ++j) lbuf[j] = sf[j];
        }} else {{
            for (u32 j = 0; j < {blk}u; ++j) {{
                lbuf[j] = load_float_type(srow, (u64) (b * {blk}u + j) * se, stype);
            }}
        }}
        q_{tname}_(lbuf, {("drow + (u64) b * " + str(nbytes) + "u" if tname in ("q2_k", "q3_k") else "(__attribute__((address_space(1))) u8 *)(drow + (u64) b * " + str(nbytes) + "u)")});
    }}
"""
        out.append(emit_kernel(f"k_set_rows_{tname}",
            ["const u8 * src", "u8 * dst", "const u8 * c",
             "u32 stype", "u32 dtype", "u32 idx_is_i64",
             "u32 nc", "u32 nr_total", "u32 b_ne1", "u32 b_ne2",
             "u32 c_ne1", "u32 c_ne2",
             "u64 c_nb0", "u64 c_nb1", "u64 c_nb2",
             "u64 s_nb1", "u64 s_nb2", "u64 s_nb3",
             "u64 d_nb1", "u64 d_nb2", "u64 d_nb3"], body))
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
    u32 tid = LID_X();
    u32 nr = ne1 * ne2 * ne3;
    float acc = 0.0f;
    for (u32 row = 0; row < nr; ++row) {
        u32 i1 = row % ne1;
        u32 t = row / ne1;
        u32 i2 = t % ne2;
        u32 i3 = t / ne2;
        const float * p0 = (const float *) (s0 + (u64) i1 * s0_nb1 + (u64) i2 * s0_nb2 + (u64) i3 * s0_nb3);
        const float * p1 = (const float *) (s1 + (u64) i1 * s1_nb1 + (u64) i2 * s1_nb2 + (u64) i3 * s1_nb3);
        float lmax = neg_inf_f();
        for (u32 i = tid; i < ne0; i += 256u) {
            float v = p0[i];
            if (v > lmax) lmax = v;
        }
        lds_mm[tid] = lmax;
        BARRIER();
        if (tid == 0u) {
            float mx = lds_mm[0];
            for (u32 k = 1; k < 256u; ++k) if (lds_mm[k] > mx) mx = lds_mm[k];
            lds_mm[256] = mx;
        }
        BARRIER();
        float mx = lds_mm[256];
        float lsum = 0.0f;
        for (u32 i = tid; i < ne0; i += 256u) lsum += expf(p0[i] - mx);
        lds_mm[tid] = lsum;
        BARRIER();
        if (tid == 0u) {
            float sm = 0.0f;
            for (u32 k = 0; k < 256u; ++k) sm += lds_mm[k];
            lds_mm[256] = logf(sm);
        }
        BARRIER();
        float lse = lds_mm[256];
        for (u32 i = tid; i < ne0; i += 256u) {
            acc += (p0[i] - mx - lse) * p1[i];
        }
        BARRIER();
    }
    lds_mm[tid] = acc;
    BARRIER();
    if (tid == 0u) {
        float tot = 0.0f;
        for (u32 k = 0; k < 256u; ++k) tot += lds_mm[k];
        *(float *) dst = -tot / (float) nr;
    }
"""))

    out.append(emit_kernel("k_cross_entropy_loss_back_f32",
        ["const u8 * grad", "const u8 * logits", "const u8 * labels", "u8 * dst",
         "u32 ne0", "u32 ne1", "u32 ne2", "u32 ne3",
         "u64 l_nb1", "u64 l_nb2", "u64 l_nb3",
         "u64 y_nb1", "u64 y_nb2", "u64 y_nb3",
         "u64 d_nb1", "u64 d_nb2", "u64 d_nb3"], """
    u32 tid = LID_X();
    u32 row = WG_X();
    u32 rows = ne1 * ne2 * ne3;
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
    lds_mm[tid] = lmax;
    BARRIER();
    if (tid == 0u) {
        float mx = lds_mm[0];
        for (u32 k = 1; k < 256u; ++k) if (lds_mm[k] > mx) mx = lds_mm[k];
        lds_mm[256] = mx;
    }
    BARRIER();
    float mx = lds_mm[256];
    float lsum = 0.0f;
    for (u32 i = tid; i < ne0; i += 256u) lsum += expf(sp[i] - mx);
    lds_mm[tid] = lsum;
    BARRIER();
    if (tid == 0u) {
        float sm = 0.0f;
        for (u32 k = 0; k < 256u; ++k) sm += lds_mm[k];
        lds_mm[256] = 1.0f / sm;
    }
    BARRIER();
    float inv = lds_mm[256];
    for (u32 i = tid; i < ne0; i += 256u) {
        float sm = expf(sp[i] - mx) * inv;
        dp[i] = (sm - lp[i]) * d_by_nr;
    }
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


def emit_flash_attn_generic_kernel():
    info_cases = []
    dq_cases = []
    for idx, (tname, _, blk, nbytes) in enumerate(QTYPE_META):
        shift = blk.bit_length() - 1
        info_cases.append(f"        case {idx}u: *blk = {blk}u; *nbytes = {nbytes}u; *shift = {shift}u; return;")
        dq_cases.append(f"        case {idx}u: return dq_{tname}(blk, (i32) j);")
    info = "\n".join(info_cases)
    dqc = "\n".join(dq_cases)
    helpers = f"""
static inline void flash_type_info_(u32 t, u32 * blk, u32 * nbytes, u32 * shift) {{
    switch (t) {{
{info}
        default: *blk = 32u; *nbytes = 128u; *shift = 5u; return;
    }}
}}
static inline float flash_dq_type_(u32 t, const u8 * blk, u32 j) {{
    switch (t) {{
{dqc}
        default: return 0.0f;
    }}
}}
"""
    body = f"""
    u32 lane = LID_X();
    u64 wid = (u64) WG_X();
    u32 h = (u32) (wid % n_h);
    u64 rem = wid / n_h;
    u32 t = (u32) (rem % n_q);
    u32 b = (u32) (rem / n_q);
    if (h >= n_h || t >= n_q || b >= n_batch) return;
    u32 dk = dk_;
    u32 dv = dv_;
    u32 kblk, knbytes, kshift, vblk, vnbytes, vshift;
    flash_type_info_(ktype, &kblk, &knbytes, &kshift);
    flash_type_info_(vtype, &vblk, &vnbytes, &vshift);
    u32 kmask = kblk - 1u;
    u32 vmask = vblk - 1u;
    float * lds_q = lds_small;
    float * lds_acc = lds_small + dk;
    float * lds_r = lds_small + dk + dv;

    const float * qrow = (const float *) (q + (u64) t * q_nb1 + (u64) h * q_nb2 + (u64) b * q_nb3);
    for (u32 d = lane; d < dk; d += 32u) lds_q[d] = qrow[d];
    for (u32 d = lane; d < dv; d += 32u) lds_acc[d] = 0.0f;
    BARRIER();

    u32 rk2 = n_h / k_h;
    u32 rk3 = n_batch / k_b;
    u32 kh = h / rk2;
    u32 kb_ = b / rk3;
    const u8 * kbase = k + (u64) kh * k_nb2 + (u64) kb_ * k_nb3;
    const u8 * vbase = v + (u64) kh * v_nb2 + (u64) kb_ * v_nb3;

    const u8 * mrow = 0;
    if (mask) {{
        mrow = mask + (u64) t * m_nb1 + (u64) (h % mask_ne2) * m_nb2 + (u64) (b % mask_ne3) * m_nb3;
    }}
    const float * bias_row = 0;
    const i32 * bins = 0;
    if (bias) {{
        bias_row = (const float *) ((const u8 *) bias + ((u64) b * n_q + t) * bias_nb2 + (u64) h * bias_nb1);
        bins = (const i32 *) ((const u8 *) bias_idxs + ((u64) b * n_q + t) * bins_nb1);
    }}
    const i32 * rows = kv_rows ? (const i32 *) ((const u8 *) kv_rows + (u64) b * rows_nb1) : 0;

    float slope = 1.0f;
    if (max_bias > 0.0f) {{
        float e = -max_bias / (float) n_head_log2;
        if (h < n_head_log2) slope = exp2f(e * (float) (h + 1u));
        else slope = exp2f(e * 0.5f * (float) (2u * (h - n_head_log2) + 1u));
    }}
    float sc = (logit_softcap != 0.0f) ? (scale / logit_softcap) : scale;
    float M = neg_inf_f();
    float S = 0.0f;
    for (u32 ic = 0; ic < n_cols; ++ic) {{
        float mv = 0.0f;
        if (mrow) {{
            mv = (mask_type == 1u) ? fp16_to_f32(*(const u16 *) (mrow + (u64) ic * 2u))
                                   : *(const float *) (mrow + (u64) ic * 4u);
        }}
        if (bias_row) {{
            i32 bi = bins[ic];
            mv += bias_row[bi];
        }}
        mv *= slope;
        if (mv == neg_inf_f()) continue;
        i32 ik1 = rows ? rows[ic] : (i32) ic;
        if (ik1 < 0) continue;
        u64 krow = (u64) (u32) ik1 * k_nb1;
        u64 vrow = (u64) (u32) ik1 * v_nb1;
        float partial = 0.0f;
        for (u32 d = lane; d < dk; d += 32u) {{
            const u8 * kp = kbase + krow + (u64) (d >> kshift) * knbytes;
            float kv = flash_dq_type_(ktype, kp, d & kmask);
            partial += lds_q[d] * kv;
        }}
        lds_r[lane] = partial;
        BARRIER();
        if (lane == 0u) {{
            float tot = 0.0f;
            for (u32 k = 0; k < 32u; ++k) tot += lds_r[k];
            lds_r[0] = tot;
        }}
        BARRIER();
        float dot = lds_r[0];
        float s = dot * sc;
        if (logit_softcap != 0.0f) s = logit_softcap * tanhf_(s);
        s += mv;
        float ms = 1.0f;
        float vs = 1.0f;
        if (s > M) {{
            ms = expf(M - s);
            M = s;
        }} else {{
            vs = expf(s - M);
        }}
        for (u32 d = lane; d < dv; d += 32u) {{
            const u8 * vp = vbase + vrow + (u64) (d >> vshift) * vnbytes;
            float vv = flash_dq_type_(vtype, vp, d & vmask);
            lds_acc[d] = lds_acc[d] * ms + vs * vv;
        }}
        S = S * ms + vs;
    }}
    if (sinks) {{
        float sk = sinks[h];
        if (sk > M) {{
            float ms = expf(M - sk);
            M = sk;
            for (u32 d = lane; d < dv; d += 32u) lds_acc[d] *= ms;
            S *= ms;
            S += 1.0f;
        }} else {{
            S += expf(sk - M);
        }}
    }}
    float invS = S == 0.0f ? 0.0f : 1.0f / S;
    float * drow = (float *) (dst + (u64) b * d_nb3 + (u64) t * d_nb2 + (u64) h * d_nb1);
    for (u32 d = lane; d < dv; d += 32u) drow[d] = lds_acc[d] * invS;
"""
    return [helpers, emit_kernel("k_flash_attn_generic",
        ["const u8 * q", "const u8 * k", "const u8 * v",
         "const u8 * mask", "const float * sinks", "const i32 * kv_rows",
         "const float * bias", "const i32 * bias_idxs", "u8 * dst",
         "u32 dk_", "u32 dv_", "u32 n_q", "u32 n_h", "u32 n_batch",
         "u32 n_cols", "u32 k_h", "u32 k_b",
         "u32 mask_ne2", "u32 mask_ne3", "u32 mask_type", "u32 n_head_log2",
         "float scale", "float max_bias", "float logit_softcap",
         "u64 q_nb1", "u64 q_nb2", "u64 q_nb3",
         "u64 k_nb1", "u64 k_nb2", "u64 k_nb3",
         "u64 v_nb1", "u64 v_nb2", "u64 v_nb3",
         "u64 d_nb1", "u64 d_nb2", "u64 d_nb3",
         "u64 m_nb1", "u64 m_nb2", "u64 m_nb3",
         "u64 bias_nb1", "u64 bias_nb2", "u64 bins_nb1", "u64 rows_nb1",
         "u32 ktype", "u32 vtype"], body)]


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


def emit_im2col_back_kernel():
    return emit_kernel("k_im2col_back_f32",
        ["const u8 * grad", "u8 * dst",
         "u32 ne0", "u32 ne1", "u32 ne2", "u32 ne3",
         "u32 IC", "u32 KH", "u32 KW", "u32 OW", "u32 OH", "u32 is_2d",
         "i32 s0", "i32 s1", "i32 p0", "i32 p1", "i32 d0", "i32 d1",
         "u64 d_nb1", "u64 d_nb2", "u64 d_nb3"], """
    u64 i = (u64) WG_X() * 256u + LID_X();
    u64 total = (u64) ne0 * ne1 * ne2 * ne3;
    if (i >= total) return;
    u64 t = i;
    u32 iiw = (u32) (t % ne0); t /= ne0;
    u32 iih = 0u, iic = 0u, in = 0u;
    if (is_2d != 0u) {
        iih = (u32) (t % ne1); t /= ne1;
        iic = (u32) (t % ne2); t /= ne2;
        in = (u32) t;
    } else {
        iic = (u32) (t % ne1); t /= ne1;
        in = (u32) t;
    }
    float acc = 0.0f;
    for (u32 ikh = 0; ikh < KH; ++ikh) {
        for (u32 ikw = 0; ikw < KW; ++ikw) {
            i64 tmpw = (i64) iiw + (i64) p0 - (i64) ikw * (i64) d0;
            if (s0 != 0 && tmpw % (i64) s0 != 0) continue;
            i64 iow = s0 != 0 ? tmpw / (i64) s0 : tmpw;
            i64 ioh = 0;
            if (is_2d != 0u) {
                i64 tmph = (i64) iih + (i64) p1 - (i64) ikh * (i64) d1;
                if (s1 != 0 && tmph % (i64) s1 != 0) continue;
                ioh = s1 != 0 ? tmph / (i64) s1 : tmph;
            }
            if (iow < 0 || iow >= (i64) OW || ioh < 0 || ioh >= (i64) OH) continue;
            u64 kk = (u64) IC * KH * KW;
            u64 idx = ((u64) in * OH * OW + (u64) ioh * OW + (u64) iow) * kk
                    + (u64) iic * KH * KW + (u64) ikh * KW + ikw;
            acc += ((const float *) grad)[idx];
        }
    }
    u64 off;
    if (is_2d != 0u) {
        off = (u64) in * d_nb3 + (u64) iic * d_nb2 + (u64) iih * d_nb1 + (u64) iiw * 4u;
    } else {
        off = (u64) in * d_nb2 + (u64) iic * d_nb1 + (u64) iiw * 4u;
    }
    *(float *) (dst + off) = acc;
""")

def emit_flash_attn_back_kernel():
    return emit_kernel("k_flash_attn_back_f32",
        ["const u8 * q", "const u8 * k", "const u8 * v", "const u8 * dgrad",
         "u8 * dst", "u8 * scratch",
         "u32 D", "u32 N", "u32 P", "u32 M",
         "u32 n_qh", "u32 n_kh", "u32 n_batch", "u32 masked",
         "float scale",
         "u64 q_nb1", "u64 q_nb2", "u64 q_nb3",
         "u64 k_nb1", "u64 k_nb2", "u64 k_nb3",
         "u64 v_nb1", "u64 v_nb2", "u64 v_nb3",
         "u64 d_nb1", "u64 d_nb2", "u64 d_nb3",
         "u64 off_k_bytes", "u64 off_v_bytes"], """
    u32 lane = LID_X();
    u32 ir = WG_X();
    u32 n_ir = n_kh * n_batch;
    if (ir >= n_ir) return;
    u32 ik2 = ir % n_kh;
    u32 ik3 = ir / n_kh;
    u32 nrep = n_qh / n_kh;
    float * S = (float *) (scratch + (u64) ir * 2u * M * 4u);
    float * SM = S + M;
    for (u32 irep = 0; irep < nrep; ++irep) {
        u32 iq2 = ik2 + irep * n_kh;
        for (u32 iq1 = 0; iq1 < N; ++iq1) {
            u32 masked_begin = masked ? (P + iq1 + 1u) : M;
            if (masked_begin > M) masked_begin = M;
            const float * qrow = (const float *) (q + (u64) iq1 * q_nb1 + (u64) iq2 * q_nb2 + (u64) ik3 * q_nb3);
            const float * drow = (const float *) (dgrad + (u64) iq1 * d_nb1 + (u64) iq2 * d_nb2 + (u64) ik3 * d_nb3);
            for (u32 ic = lane; ic < M; ic += 32u) {
                if (ic < masked_begin) {
                    const float * krow = (const float *) (k + (u64) ic * k_nb1 + (u64) ik2 * k_nb2 + (u64) ik3 * k_nb3);
                    float dot = 0.0f;
                    for (u32 dim = 0; dim < D; ++dim) dot += qrow[dim] * krow[dim];
                    S[ic] = dot * scale;
                } else {
                    S[ic] = neg_inf_f();
                }
            }
            GBARRIER();
            float lm = neg_inf_f();
            for (u32 ic = lane; ic < masked_begin; ic += 32u) {
                if (S[ic] > lm) lm = S[ic];
            }
            lds_small[lane] = lm;
            GBARRIER();
            if (lane == 0u) {
                float mx = lds_small[0];
                for (u32 i = 1u; i < 32u; ++i) if (lds_small[i] > mx) mx = lds_small[i];
                lds_small[32] = mx;
            }
            GBARRIER();
            float mx = lds_small[32];
            float lsum = 0.0f;
            for (u32 ic = lane; ic < M; ic += 32u) {
                if (ic < masked_begin) {
                    float e = expf(S[ic] - mx);
                    SM[ic] = e;
                    lsum += e;
                } else {
                    SM[ic] = 0.0f;
                }
            }
            lds_small[lane] = lsum;
            GBARRIER();
            if (lane == 0u) {
                float sum = 0.0f;
                for (u32 i = 0u; i < 32u; ++i) sum += lds_small[i];
                lds_small[32] = sum;
            }
            GBARRIER();
            float invsum = 1.0f / lds_small[32];
            for (u32 ic = lane; ic < masked_begin; ic += 32u) SM[ic] *= invsum;
            GBARRIER();
            for (u32 ic = lane; ic < masked_begin; ic += 32u) {
                float acc = 0.0f;
                for (u32 dim = 0; dim < D; ++dim) {
                    float vv = *(const float *) (v + (u64) ic * 4u + (u64) dim * v_nb1 +
                                                 (u64) ik2 * v_nb2 + (u64) ik3 * v_nb3);
                    acc += drow[dim] * vv;
                }
                S[ic] = acc;
            }
            GBARRIER();
            float ldot = 0.0f;
            for (u32 ic = lane; ic < masked_begin; ic += 32u) ldot += SM[ic] * S[ic];
            lds_small[lane] = ldot;
            GBARRIER();
            if (lane == 0u) {
                float tot = 0.0f;
                for (u32 i = 0u; i < 32u; ++i) tot += lds_small[i];
                lds_small[32] = tot;
            }
            GBARRIER();
            float dotv = lds_small[32];
            for (u32 ic = lane; ic < masked_begin; ic += 32u) {
                S[ic] = (S[ic] - dotv) * SM[ic] * scale;
            }
            GBARRIER();
            for (u32 dim = lane; dim < D; dim += 32u) {
                float acc = 0.0f;
                for (u32 ic = 0u; ic < masked_begin; ++ic) {
                    float kval = *(const float *) (k + (u64) ic * k_nb1 + (u64) ik2 * k_nb2 +
                                                   (u64) ik3 * k_nb3 + (u64) dim * 4u);
                    acc += S[ic] * kval;
                }
                u64 gq_idx = (u64) dim + (u64) D * ((u64) iq1 + (u64) N * ((u64) iq2 + (u64) n_qh * (u64) ik3));
                *(float *) (dst + gq_idx * 4u) = acc;
            }
            for (u32 ic = 0u; ic < masked_begin; ++ic) {
                float sval = S[ic];
                for (u32 dim = lane; dim < D; dim += 32u) {
                    u64 gk_idx = (u64) dim + (u64) D * ((u64) ic + (u64) M * ((u64) ik2 + (u64) n_kh * (u64) ik3));
                    float * gk = (float *) (dst + off_k_bytes + gk_idx * 4u);
                    *gk += sval * qrow[dim];
                }
            }
            for (u32 key = lane; key < masked_begin; key += 32u) {
                float smv = SM[key];
                for (u32 dim = 0u; dim < D; ++dim) {
                    u64 gv_idx = (u64) key + (u64) M * ((u64) dim + (u64) D * ((u64) ik2 + (u64) n_kh * (u64) ik3));
                    float * gv = (float *) (dst + off_v_bytes + gv_idx * 4u);
                    *gv += smv * drow[dim];
                }
            }
            GBARRIER();
        }
    }
""")

FA_FAST_PAIRS = [
    (1, 1), (2, 2), (2, 3), (2, 4), (3, 2), (3, 3), (4, 2), (4, 3), (4, 4),
    (6, 4), (6, 6), (8, 4), (8, 8), (10, 8), (16, 16), (18, 2), (18, 16),
]

def emit_flash_attn_fast_kernels():
    out = []
    params = [
        "const u8 * q", "const u8 * k", "const u8 * v",
        "const u8 * mask", "const float * sinks", "const i32 * kv_rows",
        "const float * bias", "const i32 * bias_idxs", "u8 * dst", "u8 * scratch",
        "u32 dk_", "u32 dv_", "u32 n_q", "u32 n_h", "u32 n_batch", "u32 n_cols",
        "u32 k_h", "u32 k_b", "u32 mask_ne2", "u32 mask_ne3", "u32 mask_type", "u32 n_head_log2",
        "u32 warps", "u32 tk", "u32 split", "u32 write_partials", "u32 row_tiles", "u32 chunk_cols",
        "float scale", "float max_bias", "float logit_softcap",
        "u64 q_nb1", "u64 q_nb2", "u64 q_nb3",
        "u64 k_nb1", "u64 k_nb2", "u64 k_nb3",
        "u64 v_nb1", "u64 v_nb2", "u64 v_nb3",
        "u64 d_nb1", "u64 d_nb2", "u64 d_nb3",
        "u64 m_nb1", "u64 m_nb2", "u64 m_nb3",
        "u64 bias_nb1", "u64 bias_nb2", "u64 bins_nb1", "u64 rows_nb1",
        "u32 ktype", "u32 vtype",
    ]
    for NQ, NA in FA_FAST_PAIRS:
        kpad = NQ * 32
        vpad = NA * 32
        qload = "\n".join(
            f"    {{ u32 d = lane + {32 * i}u; qreg[{i}] = (row_active && d < dk_) ? qrow[d] : 0.0f; }}"
            for i in range(NQ))
        qinit = f"    float qreg[{NQ}];\n" + qload
        qzero = f"    float acc[{NA}];\n    " + " ".join(f"acc[{i}] = 0.0f;" for i in range(NA))
        dot_body = "float partial = 0.0f;\n" + "\n".join(
            f"            partial += qreg[{i}] * ktileptr[lane + {32 * i}u];" for i in range(NQ))
        vacc = "\n".join(
            f"            acc[{i}] = acc[{i}] * ms + vs * vtileptr[lane + {32 * i}u];" for i in range(NA))
        acc_scale_ms = "\n".join(f"            acc[{i}] *= ms;" for i in range(NA))
        acc_store = "\n".join(
            f"        {{ u32 d = lane + {32 * i}u; if (d < dv_) pp[2u + d] = acc[{i}]; }}"
            for i in range(NA))
        out_store = "\n".join(
            f"        {{ u32 d = lane + {32 * i}u; if (d < dv_) drow[d] = acc[{i}] * invS; }}"
            for i in range(NA))
        def key_snip(k):
            dots = "\n".join(
                f"                                {{ float _q = qreg[{i}]; pp += _q * ktp[lane + {32 * i}u]; }}"
                for i in range(NQ))
            return f"""                {{
                    u32 ck = c0 + {k}u;
                    if (ck < nt) {{
                        u32 ic = ktile + ck;
                        float mv = 0.0f;
                        if (mrow) {{
                            mv = (mask_type == 1u) ? fp16_to_f32(*(const u16 *) (mrow + (u64) ic * 2u))
                                                   : *(const float *) (mrow + (u64) ic * 4u);
                        }}
                        if (bias_row) {{
                            i32 bi = bins[ic];
                            mv += bias_row[bi];
                        }}
                        mv *= slope;
                        if (mv != neg_inf_f()) {{
                            i32 ik1 = rows ? rows[ic] : (i32) ic;
                            if (ik1 >= 0) {{
                                const float * ktp = lds_mm + ck * {kpad}u;
                                float pp = 0.0f;
{dots}
                                p{k} = pp; mv{k} = mv; v{k} = true;
                            }}
                        }}
                    }}
                }}"""
        batch_inner = "\n".join(key_snip(k) for k in range(4))
        acc_lines = []
        for i in range(NA):
            off = 32 * i
            acc_lines.append(
                f"                acc[{i}] = acc[{i}] * ms_old + "
                f"(w0 * vt0[lane + {off}u] + w1 * vt1[lane + {off}u] + "
                f"w2 * vt2[lane + {off}u] + w3 * vt3[lane + {off}u]);")
        batch_acc = "\n".join(acc_lines)
        body = f"""
    const u32 tid = LID_X();
    const u32 wid = tid >> 5;
    const u32 lane = tid & 31u;
    const u32 block = warps << 5;
    const u32 wg = WG_X();
    const u32 r_tile = wg % row_tiles;
    u32 tmp = wg / row_tiles;
    const u32 kh = tmp % k_h;
    tmp /= k_h;
    const u32 split_id = tmp % split;
    const u32 b = tmp / split;
    const u32 rk2 = n_h / k_h;
    const u32 rk3 = n_batch / k_b;
    const u32 kb_ = b / rk3;
    const u32 rows_group = rk2 * n_q;
    const u32 row_id = r_tile * warps + wid;
    const bool row_active = row_id < rows_group;
    u32 h = 0u, t = 0u;
    if (row_active) {{
        h = kh * rk2 + (row_id % rk2);
        t = row_id / rk2;
    }}
    const u8 * kbase = k + (u64) kh * k_nb2 + (u64) kb_ * k_nb3;
    const u8 * vbase = v + (u64) kh * v_nb2 + (u64) kb_ * v_nb3;
    const i32 * rows = kv_rows ? (const i32 *) ((const u8 *) kv_rows + (u64) b * rows_nb1) : 0;
    const float * qrow = row_active
        ? (const float *) (q + (u64) t * q_nb1 + (u64) h * q_nb2 + (u64) b * q_nb3)
        : (const float *) q;
    const u8 * mrow = 0;
    if (row_active && mask) {{
        mrow = mask + (u64) t * m_nb1 + (u64) (h % mask_ne2) * m_nb2 + (u64) (b % mask_ne3) * m_nb3;
    }}
    const float * bias_row = 0;
    const i32 * bins = 0;
    if (row_active && bias) {{
        bias_row = (const float *) ((const u8 *) bias + ((u64) b * n_q + t) * bias_nb2 + (u64) h * bias_nb1);
        bins = (const i32 *) ((const u8 *) bias_idxs + ((u64) b * n_q + t) * bins_nb1);
    }}
    float slope = 1.0f;
    if (max_bias > 0.0f) {{
        float e = -max_bias / (float) n_head_log2;
        if (h < n_head_log2) slope = exp2f(e * (float) (h + 1u));
        else slope = exp2f(e * 0.5f * (float) (2u * (h - n_head_log2) + 1u));
    }}
    float sc = (logit_softcap != 0.0f) ? (scale / logit_softcap) : scale;
    u32 kblk, knbytes, kshift, vblk, vnbytes, vshift;
    flash_type_info_(ktype, &kblk, &knbytes, &kshift);
    flash_type_info_(vtype, &vblk, &vnbytes, &vshift);
    const u32 kmask = kblk - 1u;
    const u32 vmask = vblk - 1u;
{qinit}
{qzero}
    float M = neg_inf_f();
    float S = 0.0f;
    const u32 col_start = split_id * chunk_cols;
    u32 col_end = col_start + chunk_cols;
    if (col_end > n_cols) col_end = n_cols;
    for (u32 ktile = col_start; ktile < col_end; ktile += tk) {{
        u32 nt = col_end - ktile;
        if (nt > tk) nt = tk;
        const u32 ktotal = nt * {kpad}u;
        for (u32 idx = tid; idx < ktotal; idx += block) {{
            u32 col = idx / {kpad}u;
            u32 d = idx - col * {kpad}u;
            u32 ic = ktile + col;
            float kval = 0.0f;
            if (d < dk_) {{
                i32 ik1 = rows ? rows[ic] : (i32) ic;
                if (ik1 >= 0) {{
                    const u8 * kp = kbase + (u64) (u32) ik1 * k_nb1 + (u64) (d >> kshift) * knbytes;
                    kval = flash_dq_type_(ktype, kp, d & kmask);
                }}
            }}
            lds_mm[idx] = kval;
        }}
        const u32 vtotal = nt * {vpad}u;
        for (u32 idx = tid; idx < vtotal; idx += block) {{
            u32 col = idx / {vpad}u;
            u32 d = idx - col * {vpad}u;
            u32 ic = ktile + col;
            float vv = 0.0f;
            if (d < dv_) {{
                i32 ik1 = rows ? rows[ic] : (i32) ic;
                if (ik1 >= 0) {{
                    const u8 * vp = vbase + (u64) (u32) ik1 * v_nb1 + (u64) (d >> vshift) * vnbytes;
                    vv = flash_dq_type_(vtype, vp, d & vmask);
                }}
            }}
            lds_small[idx] = vv;
        }}
        BARRIER();
        if (row_active) {{
            for (u32 c0 = 0u; c0 < nt; c0 += 4u) {{
                float p0 = 0.0f, p1 = 0.0f, p2 = 0.0f, p3 = 0.0f;
                float mv0 = 0.0f, mv1 = 0.0f, mv2 = 0.0f, mv3 = 0.0f;
                bool v0 = false, v1 = false, v2 = false, v3 = false;
{batch_inner}
                if (!v0 && !v1 && !v2 && !v3) continue;
                float d0, d1, d2, d3;
                warp_sum4_(&d0, &d1, &d2, &d3, p0, p1, p2, p3, lane);
                float s0 = neg_inf_f(), s1 = neg_inf_f(), s2 = neg_inf_f(), s3 = neg_inf_f();
                if (v0) {{ s0 = d0 * sc; if (logit_softcap != 0.0f) s0 = logit_softcap * tanhf_(s0); s0 += mv0; }}
                if (v1) {{ s1 = d1 * sc; if (logit_softcap != 0.0f) s1 = logit_softcap * tanhf_(s1); s1 += mv1; }}
                if (v2) {{ s2 = d2 * sc; if (logit_softcap != 0.0f) s2 = logit_softcap * tanhf_(s2); s2 += mv2; }}
                if (v3) {{ s3 = d3 * sc; if (logit_softcap != 0.0f) s3 = logit_softcap * tanhf_(s3); s3 += mv3; }}
                float mn = M;
                if (s0 > mn) mn = s0;
                if (s1 > mn) mn = s1;
                if (s2 > mn) mn = s2;
                if (s3 > mn) mn = s3;
                float ms_old = (M == neg_inf_f()) ? 0.0f : expf(M - mn);
                float w0 = v0 ? expf(s0 - mn) : 0.0f;
                float w1 = v1 ? expf(s1 - mn) : 0.0f;
                float w2 = v2 ? expf(s2 - mn) : 0.0f;
                float w3 = v3 ? expf(s3 - mn) : 0.0f;
                float wsum = w0 + w1 + w2 + w3;
                S = S * ms_old + wsum;
                M = mn;
                const float * vt0 = (c0 + 0u < nt) ? (lds_small + (c0 + 0u) * {vpad}u) : lds_small;
                const float * vt1 = (c0 + 1u < nt) ? (lds_small + (c0 + 1u) * {vpad}u) : lds_small;
                const float * vt2 = (c0 + 2u < nt) ? (lds_small + (c0 + 2u) * {vpad}u) : lds_small;
                const float * vt3 = (c0 + 3u < nt) ? (lds_small + (c0 + 3u) * {vpad}u) : lds_small;
{batch_acc}
            }}
        }}
        BARRIER();
    }}
    if (row_active) {{
        if (write_partials) {{
            u64 row_global = ((u64) b * n_h + h) * n_q + t;
            u64 poff = (row_global * split + split_id) * (2u + dv_);
            float * pp = (float *) (scratch + poff * 4u);
            if (lane == 0u) {{ pp[0] = M; pp[1] = S; }}
{acc_store}
        }} else {{
            if (sinks) {{
                float sk = sinks[h];
                if (sk > M) {{
                    float ms = expf(M - sk);
                    M = sk;
{acc_scale_ms}
                    S *= ms;
                    S += 1.0f;
                }} else {{
                    S += expf(sk - M);
                }}
            }}
            float invS = S == 0.0f ? 0.0f : 1.0f / S;
            float * drow = (float *) (dst + (u64) b * d_nb3 + (u64) t * d_nb2 + (u64) h * d_nb1);
{out_store}
        }}
    }}
"""
        out.append(emit_kernel(f"k_fa_fast_{NQ}_{NA}", params, body))
    # reduction kernel for split-KV (parallel warp_max + parallel expf weights -> 0 expf in acc loop!)
    racc_ld = "\n".join(
        f"            {{ u32 d = lane + {32 * i}u; if (d < dv_) acc[{i}] += pp[2u + d] * ws; }}"
        for i in range(16))
    racc_store = "\n".join(
        f"    {{ u32 d = lane + {32 * i}u; if (d < dv_) drow[d] = acc[{i}] * invS; }}"
        for i in range(16))
    red_body = r"""
    __attribute__((address_space(3), aligned(16))) static float lds_w[129];
    __attribute__((address_space(3), aligned(16))) static float lds_acc[8 * 32];
    const u32 tid  = LID_X();
    const u32 lane = tid & 31u;
    const u32 wid  = tid >> 5;
    const u32 row  = WG_X();
    const u32 d    = WG_Y() * 32u + lane;
    const u32 total_rows = n_batch * n_h * n_q;
    if (row >= total_rows) return;
    u32 tmp = row;
    u32 t = tmp % n_q; tmp /= n_q;
    u32 h = tmp % n_h;
    u32 b = tmp / n_h;
    const u64 stride = (u64) (2u + dv_) * 4u;
    const u8 * pbase = partials + (u64) row * split * stride;
    if (wid == 0u) {
        float lmax = neg_inf_f();
        for (u32 s = lane; s < split; s += 32u) {
            const float * pp = (const float *)(pbase + (u64) s * stride);
            if (pp[1] != 0.0f && pp[0] > lmax) lmax = pp[0];
        }
        float M = warp_max_(lmax, lane);
        if (sinks) {
            float sk = sinks[h];
            if (sk > M) M = sk;
        }
        float lsum = 0.0f;
        for (u32 s = lane; s < split; s += 32u) {
            const float * pp = (const float *)(pbase + (u64) s * stride);
            float Ss = pp[1];
            float w = (Ss == 0.0f) ? 0.0f : fast_expf_(pp[0] - M);
            lds_w[s] = w;
            lsum += Ss * w;
        }
        float S = warp_sum_(lsum, lane);
        if (sinks) S += fast_expf_(sinks[h] - M);
        if (lane == 0u) lds_w[128u] = (S == 0.0f) ? 0.0f : (1.0f / S);
    }
    BARRIER();
    const float invS = lds_w[128u];
    float acc = 0.0f;
    if (d < dv_) {
        for (u32 s = wid; s < split; s += 8u) {
            float ws = lds_w[s];
            if (ws != 0.0f) {
                const float * pp = (const float *)(pbase + (u64) s * stride);
                acc += ws * pp[2u + d];
            }
        }
    }
    lds_acc[wid * 32u + lane] = acc;
    BARRIER();
    if (wid == 0u && d < dv_) {
        float sum = lds_acc[0u*32u + lane] + lds_acc[1u*32u + lane]
                  + lds_acc[2u*32u + lane] + lds_acc[3u*32u + lane]
                  + lds_acc[4u*32u + lane] + lds_acc[5u*32u + lane]
                  + lds_acc[6u*32u + lane] + lds_acc[7u*32u + lane];
        float * drow = (float *) (dst + (u64) b * d_nb3 + (u64) t * d_nb2 + (u64) h * d_nb1);
        drow[d] = sum * invS;
    }
"""
    out.append(emit_kernel("k_fa_reduce",
        ["const u8 * partials", "const float * sinks", "u8 * dst",
         "u32 dv_", "u32 n_q", "u32 n_h", "u32 n_batch", "u32 split",
         "u64 d_nb1", "u64 d_nb2", "u64 d_nb3"], red_body))
    return out


def emit_flash_attn_tile_kernels():
    out = []
    params = [
        "const u8 * q", "const u8 * k", "const u8 * v",
        "const u8 * mask", "const float * sinks", "const i32 * kv_rows",
        "const float * bias", "const i32 * bias_idxs", "u8 * dst", "u8 * scratch",
        "u32 dk_", "u32 dv_", "u32 n_q", "u32 n_h", "u32 n_batch", "u32 n_cols",
        "u32 k_h", "u32 k_b", "u32 mask_ne2", "u32 mask_ne3", "u32 mask_type", "u32 n_head_log2",
        "u32 split", "u32 write_partials", "u32 row_tiles", "u32 chunk_cols",
        "float scale", "float max_bias", "float logit_softcap",
        "u64 q_nb1", "u64 q_nb2", "u64 q_nb3",
        "u64 k_nb1", "u64 k_nb2", "u64 k_nb3",
        "u64 v_nb1", "u64 v_nb2", "u64 v_nb3",
        "u64 d_nb1", "u64 d_nb2", "u64 d_nb3",
        "u64 m_nb1", "u64 m_nb2", "u64 m_nb3",
        "u64 bias_nb1", "u64 bias_nb2", "u64 bins_nb1", "u64 rows_nb1",
        "u32 ktype", "u32 vtype",
    ]
    for NA in range(1, 17):
        acc_zero = " ".join(f"acc[{i}] = 0.0f;" for i in range(NA))
        acc_scaled = "\n".join(f"            acc[{i}] *= ms_old;" for i in range(NA))
        acc_scale_final = "\n".join(f"                    acc[{i}] *= ms;" for i in range(NA))
        acc_store = "\n".join(
            f"        {{ u32 d = lane + {32 * i}u; if (d < dv_) pp[2u + d] = acc[{i}]; }}"
            for i in range(NA))
        out_store = "\n".join(
            f"        {{ u32 d = lane + {32 * i}u; if (d < dv_) drow[d] = acc[{i}] * invS; }}"
            for i in range(NA))
        switch_cases = []
        nchunks = (NA + 1) // 2
        for g in range(nchunks):
            i0 = 2 * g
            i1 = i0 + 1
            if i1 < NA:
                acc_code = f"""                        float s0 = 0.0f, s1 = 0.0f;
#pragma clang loop unroll(disable)
                        for (u32 kk = 0u; kk < 32u; ++kk) {{
                            float wk = lds_small[512u + wid * 32u + kk];
                            s0 += wk * lds_mm[kk * 64u + lane];
                            s1 += wk * lds_mm[kk * 64u + 32u + lane];
                        }}
                        acc[{i0}] += s0;
                        acc[{i1}] += s1;"""
            else:
                acc_code = f"""                        float s0 = 0.0f;
#pragma clang loop unroll(disable)
                        for (u32 kk = 0u; kk < 32u; ++kk) {{
                            float wk = lds_small[512u + wid * 32u + kk];
                            s0 += wk * lds_mm[kk * 64u + lane];
                        }}
                        acc[{i0}] += s0;"""
            switch_cases.append(f"                    case {g}u: {{\n{acc_code}\n                    }} break;")
        switch_code = "\n".join(switch_cases)
        body = f"""
    const u32 tid = LID_X();
    const u32 wid = tid >> 5;
    const u32 lane = tid & 31u;
    const u32 wg = WG_X();
    const u32 r_tile = wg % row_tiles;
    u32 tmp = wg / row_tiles;
    const u32 kh = tmp % k_h;
    tmp /= k_h;
    const u32 split_id = tmp % split;
    const u32 b = tmp / split;
    const u32 rk2 = n_h / k_h;
    const u32 rk3 = n_batch / k_b;
    const u32 kb_ = b / rk3;
    const u32 rows_group = rk2 * n_q;
    const u32 row_id = r_tile * 16u + wid;
    const bool row_active = row_id < rows_group;
    u32 h = 0u, t = 0u;
    if (row_active) {{
        h = kh * rk2 + (row_id % rk2);
        t = row_id / rk2;
    }}
    const u8 * kbase = k + (u64) kh * k_nb2 + (u64) kb_ * k_nb3;
    const u8 * vbase = v + (u64) kh * v_nb2 + (u64) kb_ * v_nb3;
    const i32 * rows = kv_rows ? (const i32 *) ((const u8 *) kv_rows + (u64) b * rows_nb1) : 0;
    const u8 * mrow = 0;
    if (row_active && mask) {{
        mrow = mask + (u64) t * m_nb1 + (u64) (h % mask_ne2) * m_nb2 + (u64) (b % mask_ne3) * m_nb3;
    }}
    const float * bias_row = 0;
    const i32 * bins = 0;
    if (row_active && bias) {{
        bias_row = (const float *) ((const u8 *) bias + ((u64) b * n_q + t) * bias_nb2 + (u64) h * bias_nb1);
        bins = (const i32 *) ((const u8 *) bias_idxs + ((u64) b * n_q + t) * bins_nb1);
    }}
    float slope = 1.0f;
    if (max_bias > 0.0f) {{
        float e = -max_bias / (float) n_head_log2;
        if (h < n_head_log2) slope = exp2f(e * (float) (h + 1u));
        else slope = exp2f(e * 0.5f * (float) (2u * (h - n_head_log2) + 1u));
    }}
    float sc = (logit_softcap != 0.0f) ? (scale / logit_softcap) : scale;
    u32 kblk, knbytes, kshift, vblk, vnbytes, vshift;
    flash_type_info_(ktype, &kblk, &knbytes, &kshift);
    flash_type_info_(vtype, &vblk, &vnbytes, &vshift);
    const u32 kmask = kblk - 1u;
    const u32 vmask = vblk - 1u;
    float acc[{NA}];
    {acc_zero}
    float M = neg_inf_f();
    float S = 0.0f;
    const u32 col_start = split_id * chunk_cols;
    u32 col_end = col_start + chunk_cols;
    if (col_end > n_cols) col_end = n_cols;
    __attribute__((address_space(3))) static u32 lds_tile_any;
    for (u32 ktile = col_start; ktile < col_end; ktile += 32u) {{
        u32 nt = col_end - ktile;
        if (nt > 32u) nt = 32u;
        if (mask && !bias) {{
            if (tid == 0u) lds_tile_any = 0u;
            BARRIER();
            bool live = false;
            if (row_active && lane < nt) {{
                u32 ic = ktile + lane;
                float mv = (mask_type == 1u) ? fp16_to_f32(*(const u16 *) (mrow + (u64) ic * 2u))
                                             : *(const float *) (mrow + (u64) ic * 4u);
                live = (mv * slope != neg_inf_f());
            }}
            if (__builtin_amdgcn_ballot_w32(live) != 0u) {{
                if (lane == 0u) lds_tile_any = 1u;
            }}
            BARRIER();
            if (lds_tile_any == 0u) continue;
        }}
        float dot = 0.0f;
        for (u32 dbase = 0u; dbase < dk_; dbase += 32u) {{
#pragma clang loop unroll(disable)
            for (u32 idx = tid; idx < 1024u; idx += 512u) {{
                u32 dd = idx >> 5;
                u32 key = idx & 31u;
                u32 d = dbase + dd;
                float kv = 0.0f;
                if (key < nt && d < dk_) {{
                    u32 ic = ktile + key;
                    i32 ik1 = rows ? rows[ic] : (i32) ic;
                    if (ik1 >= 0) {{
                        const u8 * kp = kbase + (u64) (u32) ik1 * k_nb1 + (u64) (d >> kshift) * knbytes;
                        kv = flash_dq_type_(ktype, kp, d & kmask);
                    }}
                }}
                lds_mm[idx] = kv;
            }}
#pragma clang loop unroll(disable)
            for (u32 idx = tid; idx < 512u; idx += 512u) {{
                u32 wq = idx >> 5;
                u32 dd = idx & 31u;
                u32 d = dbase + dd;
                float qv = 0.0f;
                if (d < dk_) {{
                    u32 r_id = r_tile * 16u + wq;
                    if (r_id < rows_group) {{
                        u32 hw = kh * rk2 + (r_id % rk2);
                        u32 tw = r_id / rk2;
                        const u8 * qp = q + (u64) tw * q_nb1 + (u64) hw * q_nb2 + (u64) b * q_nb3;
                        qv = *(const float *) (qp + (u64) d * 4u);
                    }}
                }}
                lds_small[idx] = qv;
            }}
            BARRIER();
            if (row_active) {{
#pragma clang loop unroll(disable)
                for (u32 dd = 0u; dd < 32u; ++dd) {{
                    dot += lds_small[wid * 32u + dd] * lds_mm[dd * 32u + lane];
                }}
            }}
            BARRIER();
        }}
        float score = neg_inf_f();
        if (row_active && lane < nt) {{
            u32 ic = ktile + lane;
            float mv = 0.0f;
            if (mrow) {{
                mv = (mask_type == 1u) ? fp16_to_f32(*(const u16 *) (mrow + (u64) ic * 2u))
                                       : *(const float *) (mrow + (u64) ic * 4u);
            }}
            if (bias_row) {{
                i32 bi = bins[ic];
                mv += bias_row[bi];
            }}
            mv *= slope;
            if (mv != neg_inf_f()) {{
                i32 ik1 = rows ? rows[ic] : (i32) ic;
                if (ik1 >= 0) {{
                    score = dot * sc;
                    if (logit_softcap != 0.0f) score = logit_softcap * tanhf_(score);
                    score += mv;
                }}
            }}
        }}
        float tile_max = warp_max_(score, lane);
        float ms_old = 1.0f;
        bool tile_ok = false;
        if (row_active && tile_max != neg_inf_f()) {{
            tile_ok = true;
            float Mnew = tile_max > M ? tile_max : M;
            ms_old = (M == neg_inf_f()) ? 0.0f : expf(M - Mnew);
            float w = (score == neg_inf_f()) ? 0.0f : expf(score - Mnew);
            float tsum = warp_sum_(w, lane);
            S = S * ms_old + tsum;
            M = Mnew;
{acc_scaled}
            lds_small[512u + wid * 32u + lane] = w;
        }} else if (row_active) {{
            lds_small[512u + wid * 32u + lane] = 0.0f;
        }}
        if (tid == 0u) lds_tile_any = 0u;
        BARRIER();
        if (tile_ok && lane == 0u) lds_tile_any = 1u;
        BARRIER();
        if (lds_tile_any == 0u) continue;
#pragma clang loop unroll(disable)
        for (u32 g = 0u; g < {nchunks}u; ++g) {{
            u32 dbase_v = 64u * g;
            if (dbase_v < dv_) {{
#pragma clang loop unroll(disable)
                for (u32 idx = tid; idx < 2048u; idx += 512u) {{
                    u32 key = idx >> 6;
                    u32 dd = idx & 63u;
                    u32 d = dbase_v + dd;
                    float vv = 0.0f;
                    if (key < nt && d < dv_) {{
                        u32 ic = ktile + key;
                        i32 ik1 = rows ? rows[ic] : (i32) ic;
                        if (ik1 >= 0) {{
                            const u8 * vp = vbase + (u64) (u32) ik1 * v_nb1 + (u64) (d >> vshift) * vnbytes;
                            vv = flash_dq_type_(vtype, vp, d & vmask);
                        }}
                    }}
                    lds_mm[idx] = vv;
                }}
                BARRIER();
                if (row_active && tile_ok) {{
                    switch (g) {{
{switch_code}
                    default: break;
                    }}
                }}
                BARRIER();
            }}
        }}
    }}
    if (row_active) {{
        if (write_partials) {{
            u64 row_global = ((u64) b * n_h + h) * n_q + t;
            u64 poff = (row_global * split + split_id) * (2u + dv_);
            float * pp = (float *) (scratch + poff * 4u);
            if (lane == 0u) {{ pp[0] = M; pp[1] = S; }}
{acc_store}
        }} else {{
            if (sinks) {{
                float sk = sinks[h];
                if (sk > M) {{
                    float ms = expf(M - sk);
                    M = sk;
{acc_scale_final}
                    S *= ms;
                    S += 1.0f;
                }} else {{
                    S += expf(sk - M);
                }}
            }}
            float invS = S == 0.0f ? 0.0f : 1.0f / S;
            float * drow = (float *) (dst + (u64) b * d_nb3 + (u64) t * d_nb2 + (u64) h * d_nb1);
{out_store}
        }}
    }}
"""
        out.append(emit_kernel(f"k_fa_tile_{NA}", params, body))
    return out


def emit_flash_attn_wmma_and_decode_kernels():
    out = []
    params = [
        "const u8 * q", "const u8 * k", "const u8 * v",
        "const u8 * mask", "const float * sinks", "const i32 * kv_rows",
        "const float * bias", "const i32 * bias_idxs", "u8 * dst", "u8 * scratch",
        "u32 dk_", "u32 dv_", "u32 n_q", "u32 n_h", "u32 n_batch", "u32 n_cols",
        "u32 k_h", "u32 k_b", "u32 mask_ne2", "u32 mask_ne3", "u32 mask_type", "u32 n_head_log2",
        "u32 split", "u32 write_partials", "u32 row_tiles", "u32 chunk_cols",
        "float scale", "float max_bias", "float logit_softcap",
        "u64 q_nb1", "u64 q_nb2", "u64 q_nb3",
        "u64 k_nb1", "u64 k_nb2", "u64 k_nb3",
        "u64 v_nb1", "u64 v_nb2", "u64 v_nb3",
        "u64 d_nb1", "u64 d_nb2", "u64 d_nb3",
        "u64 m_nb1", "u64 m_nb2", "u64 m_nb3",
        "u64 bias_nb1", "u64 bias_nb2", "u64 bins_nb1", "u64 rows_nb1",
    ]

    # --- A0. Fast F32->F16 Q-Packer for WMMA Prefill FA (stays 100% in 32MB MALL, ~10 us!) ---
    # Packs Q[t, h, b] (F32) -> Q_f16[b, kh, row_id = t*rk2 + (h%rk2), d_pad] (contiguous 16B-aligned F16!)
    out.append(emit_kernel("k_fa_pack_q_f16",
        ["const u8 * q", "u8 * q_f16",
         "u32 dk_", "u32 d_pad", "u32 n_q", "u32 n_h", "u32 k_h", "u32 n_batch",
         "u64 q_nb1", "u64 q_nb2", "u64 q_nb3"], r"""
    const u32 tid = LID_X();
    const u32 g8_per_row = d_pad >> 3;
    const u32 rows_group = (n_h / k_h) * n_q;
    const u64 total_g8 = (u64)n_batch * k_h * rows_group * g8_per_row;
    const u64 idx = (u64)WG_X() * 256u + tid;
    if (idx >= total_g8) return;
    const u32 g8 = (u32)(idx % g8_per_row);
    u64 tmp = idx / g8_per_row;
    const u32 rid = (u32)(tmp % rows_group);
    tmp /= rows_group;
    const u32 kh = (u32)(tmp % k_h);
    const u32 b  = (u32)(tmp / k_h);
    const u32 rk2 = n_h / k_h;
    const u32 h = kh * rk2 + (rid % rk2);
    const u32 t = rid / rk2;
    const u32 d8 = g8 * 8u;
    const float * qp = (const float *)(q + (u64)t * q_nb1 + (u64)h * q_nb2 + (u64)b * q_nb3);
    u32x4 packed = {0, 0, 0, 0};
    if (d8 + 8u <= dk_ && ((((u64)(qp + d8)) & 15u) == 0u)) {
        f32x4 a_ = *(const f32x4 *)(qp + d8);
        f32x4 b_ = *(const f32x4 *)(qp + d8 + 4u);
        packed = (u32x4){pack_f16x2_(a_[0],a_[1]), pack_f16x2_(a_[2],a_[3]),
                         pack_f16x2_(b_[0],b_[1]), pack_f16x2_(b_[2],b_[3])};
    } else if (d8 < dk_) {
        float f[8];
        #pragma unroll
        for (u32 j = 0u; j < 8u; ++j) f[j] = (d8 + j < dk_) ? qp[d8 + j] : 0.0f;
        packed = (u32x4){pack_f16x2_(f[0],f[1]), pack_f16x2_(f[2],f[3]),
                         pack_f16x2_(f[4],f[5]), pack_f16x2_(f[6],f[7])};
    }
    ((u32x4 *)q_f16)[idx] = packed;
"""))

    # --- A1. Strix Halo gfx1151 Peak-WMMA Prefill FA for D <= 128 ---
    #  - Br=128 (8 warps = 256 threads), Bc=64 (64 WMMAs/wave/ktile!)
    #  - Pre-packed contiguous F16 Q in L0/L1/MALL -> ZERO lds_q, ZERO Q f32->f16, ZERO Q LDS bandwidth!
    #  - lds_k[64x128] (16KB, bk128 XOR) + lds_v[128x64] (16KB, bk64_s XOR) = 32,768B EXACT -> 2 WGs/CU = 16 WAVES/CU!
    #  - ZERO lds_p! Streamed s_i -> fp -> P@V via wmma_acc_to_f16x16_!
    #  - Tree-reduced v_max3_f32 softmax, ONLY 2 barriers per 64 keys, <= 176 VGPRs, 0 SPILLS!
    for kvname in ("f16", "f32"):
        if kvname == "f16":
            kv_stage128_fast = """
            if (nt == 64u && dk_ == 128u && dv_ == 128u &&
                (k_nb1 & 15u) == 0u && (v_nb1 & 15u) == 0u &&
                (((u64)kbase & 15u) == 0u) && (((u64)vbase & 15u) == 0u)) {
                u32 g8_k = tid & 15u;
                u32 key_b = tid >> 4;
                #pragma unroll
                for (u32 st = 0u; st < 4u; ++st) {
                    u32 key = key_b + st * 16u;
                    *(__attribute__((address_space(3))) u32x4 *)(lds_k + key * 128u + (g8_k ^ (key & 15u)) * 8u) =
                        *(const u32x4 *)(kbase + (u64)(ktile + key) * k_nb1 + (u64)g8_k * 16u);
                }
                u32 kg = tid >> 4;
                u32 k0_v = kg * 4u;
                u32 dg = tid & 15u;
                u32 d8_v = dg * 8u;
                u32x4 vr0 = *(const u32x4 *)(vbase + (u64)(ktile + k0_v + 0u) * v_nb1 + (u64)d8_v * 2u);
                u32x4 vr1 = *(const u32x4 *)(vbase + (u64)(ktile + k0_v + 1u) * v_nb1 + (u64)d8_v * 2u);
                u32x4 vr2 = *(const u32x4 *)(vbase + (u64)(ktile + k0_v + 2u) * v_nb1 + (u64)d8_v * 2u);
                u32x4 vr3 = *(const u32x4 *)(vbase + (u64)(ktile + k0_v + 3u) * v_nb1 + (u64)d8_v * 2u);
                u32 kc_v = k0_v >> 3;
                u32 ko_v = k0_v & 4u;
                #pragma unroll
                for (u32 j = 0u; j < 4u; ++j) {
                    u32 de = d8_v + j * 2u;
                    u32 do_ = de + 1u;
                    u32x2 ve = { (vr0[j] & 0xffffu) | (vr1[j] << 16), (vr2[j] & 0xffffu) | (vr3[j] << 16) };
                    u32x2 vo = { (vr0[j] >> 16) | (vr1[j] & 0xffff0000u), (vr2[j] >> 16) | (vr3[j] & 0xffff0000u) };
                    *(__attribute__((address_space(3))) u32x2 *)(lds_v + de * 64u + ((kc_v ^ (de & 7u)) * 8u) + ko_v) = ve;
                    *(__attribute__((address_space(3))) u32x2 *)(lds_v + do_ * 64u + ((kc_v ^ (do_ & 7u)) * 8u) + ko_v) = vo;
                }
            } else {
                for (u32 idx = tid; idx < 1024u; idx += 256u) {
                    u32 key = idx >> 4;
                    u32 g8 = idx & 15u;
                    u32 d8 = g8 * 8u;
                    __attribute__((address_space(3))) f16 * dk_p = lds_k + key * 128u + (g8 ^ (key & 15u)) * 8u;
                    if (key < nt && d8 < dk_) {
                        const u8 * kp = kbase + (u64)(ktile + key) * k_nb1;
                        if (d8 + 8u <= dk_ && ((((u64)(kp + (u64)d8 * 2u)) & 15u) == 0u)) {
                            *(__attribute__((address_space(3))) u32x4 *) dk_p = *(const u32x4 *)(kp + (u64)d8 * 2u);
                        } else {
                            #pragma unroll
                            for (u32 j = 0u; j < 8u; ++j) {
                                f16 kv_v = (f16)0.0f;
                                if (d8 + j < dk_) { union { u16 u; f16 f; } cv_; cv_.u = *(const u16 *)(kp + (u64)(d8 + j) * 2u); kv_v = cv_.f; }
                                dk_p[j] = kv_v;
                            }
                        }
                    } else { *(__attribute__((address_space(3))) u32x4 *) dk_p = (u32x4){0,0,0,0}; }
                }
                {
                    u32 kg = tid >> 4;
                    u32 k0_v = kg * 4u;
                    u32 dg = tid & 15u;
                    u32 d8_v = dg * 8u;
                    u32x4 vr[4] = {{0,0,0,0},{0,0,0,0},{0,0,0,0},{0,0,0,0}};
                    #pragma unroll
                    for (u32 r_ = 0u; r_ < 4u; ++r_) {
                        u32 key = k0_v + r_;
                        if (key < nt && d8_v < dv_) {
                            const u8 * vp = vbase + (u64)(ktile + key) * v_nb1;
                            if (d8_v + 8u <= dv_ && ((((u64)(vp + (u64)d8_v * 2u)) & 15u) == 0u)) {
                                vr[r_] = *(const u32x4 *)(vp + (u64)d8_v * 2u);
                            } else {
                                u16 tmp16[8] = {0,0,0,0,0,0,0,0};
                                #pragma unroll
                                for (u32 j = 0u; j < 8u; ++j) if (d8_v + j < dv_) tmp16[j] = *(const u16 *)(vp + (u64)(d8_v + j) * 2u);
                                vr[r_] = (u32x4){
                                    (u32)tmp16[0] | ((u32)tmp16[1] << 16), (u32)tmp16[2] | ((u32)tmp16[3] << 16),
                                    (u32)tmp16[4] | ((u32)tmp16[5] << 16), (u32)tmp16[6] | ((u32)tmp16[7] << 16)
                                };
                            }
                        }
                    }
                    u32 kc_v = k0_v >> 3;
                    u32 ko_v = k0_v & 4u;
                    #pragma unroll
                    for (u32 j = 0u; j < 4u; ++j) {
                        u32 de = d8_v + j * 2u;
                        u32 do_ = de + 1u;
                        u32x2 ve = { (vr[0][j] & 0xffffu) | (vr[1][j] << 16), (vr[2][j] & 0xffffu) | (vr[3][j] << 16) };
                        u32x2 vo = { (vr[0][j] >> 16) | (vr[1][j] & 0xffff0000u), (vr[2][j] >> 16) | (vr[3][j] & 0xffff0000u) };
                        *(__attribute__((address_space(3))) u32x2 *)(lds_v + de * 64u + ((kc_v ^ (de & 7u)) * 8u) + ko_v) = ve;
                        *(__attribute__((address_space(3))) u32x2 *)(lds_v + do_ * 64u + ((kc_v ^ (do_ & 7u)) * 8u) + ko_v) = vo;
                    }
                }
            }"""
            kv_stage128_gen = """
            for (u32 idx = tid; idx < 1024u; idx += 256u) {
                u32 key = idx >> 4;
                u32 g8 = idx & 15u;
                u32 d8 = g8 * 8u;
                __attribute__((address_space(3))) f16 * dk_p = lds_k + key * 128u + (g8 ^ (key & 15u)) * 8u;
                if (key < nt && d8 < dk_) {
                    u32 ic = ktile + key;
                    i32 ik1 = rows ? rows[ic] : (i32) ic;
                    if (ik1 >= 0) {
                        const u8 * kp = kbase + (u64)(u32)ik1 * k_nb1;
                        if (d8 + 8u <= dk_ && ((((u64)(kp + (u64)d8 * 2u)) & 15u) == 0u)) {
                            *(__attribute__((address_space(3))) u32x4 *) dk_p = *(const u32x4 *)(kp + (u64)d8 * 2u);
                        } else {
                            #pragma unroll
                            for (u32 j = 0u; j < 8u; ++j) {
                                f16 kv_v = (f16)0.0f;
                                if (d8 + j < dk_) { union { u16 u; f16 f; } cv_; cv_.u = *(const u16 *)(kp + (u64)(d8 + j) * 2u); kv_v = cv_.f; }
                                dk_p[j] = kv_v;
                            }
                        }
                    } else { *(__attribute__((address_space(3))) u32x4 *) dk_p = (u32x4){0,0,0,0}; }
                } else { *(__attribute__((address_space(3))) u32x4 *) dk_p = (u32x4){0,0,0,0}; }
            }
            {
                u32 kg = tid >> 4;
                u32 k0_v = kg * 4u;
                u32 dg = tid & 15u;
                u32 d8_v = dg * 8u;
                u32x4 vr[4] = {{0,0,0,0},{0,0,0,0},{0,0,0,0},{0,0,0,0}};
                #pragma unroll
                for (u32 r_ = 0u; r_ < 4u; ++r_) {
                    u32 key = k0_v + r_;
                    if (key < nt && d8_v < dv_) {
                        i32 ik_ = rows ? rows[ktile + key] : (i32)(ktile + key);
                        if (ik_ >= 0) {
                            const u8 * vp = vbase + (u64)(u32)ik_ * v_nb1;
                            if (d8_v + 8u <= dv_ && ((((u64)(vp + (u64)d8_v * 2u)) & 15u) == 0u)) {
                                vr[r_] = *(const u32x4 *)(vp + (u64)d8_v * 2u);
                            } else {
                                u16 tmp16[8] = {0,0,0,0,0,0,0,0};
                                #pragma unroll
                                for (u32 j = 0u; j < 8u; ++j) if (d8_v + j < dv_) tmp16[j] = *(const u16 *)(vp + (u64)(d8_v + j) * 2u);
                                vr[r_] = (u32x4){
                                    (u32)tmp16[0] | ((u32)tmp16[1] << 16), (u32)tmp16[2] | ((u32)tmp16[3] << 16),
                                    (u32)tmp16[4] | ((u32)tmp16[5] << 16), (u32)tmp16[6] | ((u32)tmp16[7] << 16)
                                };
                            }
                        }
                    }
                }
                u32 kc_v = k0_v >> 3;
                u32 ko_v = k0_v & 4u;
                #pragma unroll
                for (u32 j = 0u; j < 4u; ++j) {
                    u32 de = d8_v + j * 2u;
                    u32 do_ = de + 1u;
                    u32x2 ve = { (vr[0][j] & 0xffffu) | (vr[1][j] << 16), (vr[2][j] & 0xffffu) | (vr[3][j] << 16) };
                    u32x2 vo = { (vr[0][j] >> 16) | (vr[1][j] & 0xffff0000u), (vr[2][j] >> 16) | (vr[3][j] & 0xffff0000u) };
                    *(__attribute__((address_space(3))) u32x2 *)(lds_v + de * 64u + ((kc_v ^ (de & 7u)) * 8u) + ko_v) = ve;
                    *(__attribute__((address_space(3))) u32x2 *)(lds_v + do_ * 64u + ((kc_v ^ (do_ & 7u)) * 8u) + ko_v) = vo;
                }
            }"""
        else:
            kv_stage128_fast = """
            for (u32 idx = tid; idx < 1024u; idx += 256u) {
                u32 key = idx >> 4;
                u32 g8 = idx & 15u;
                u32 d8 = g8 * 8u;
                __attribute__((address_space(3))) u32x4 * dk_p = (__attribute__((address_space(3))) u32x4 *)(lds_k + key * 128u + (g8 ^ (key & 15u)) * 8u);
                if (key < nt && d8 < dk_) {
                    const float * kp = (const float *)(kbase + (u64)(ktile + key) * k_nb1);
                    if (d8 + 8u <= dk_ && ((((u64)(kp + d8)) & 15u) == 0u)) {
                        f32x4 a_ = *(const f32x4 *)(kp + d8), b_ = *(const f32x4 *)(kp + d8 + 4u);
                        *dk_p = (u32x4){pack_f16x2_(a_[0],a_[1]), pack_f16x2_(a_[2],a_[3]), pack_f16x2_(b_[0],b_[1]), pack_f16x2_(b_[2],b_[3])};
                    } else {
                        float f[8];
                        #pragma unroll
                        for (u32 j = 0u; j < 8u; ++j) f[j] = (d8 + j < dk_) ? kp[d8 + j] : 0.0f;
                        *dk_p = (u32x4){pack_f16x2_(f[0],f[1]), pack_f16x2_(f[2],f[3]), pack_f16x2_(f[4],f[5]), pack_f16x2_(f[6],f[7])};
                    }
                } else { *dk_p = (u32x4){0,0,0,0}; }
            }
            {
                u32 kg = tid >> 4;
                u32 k0_v = kg * 4u;
                u32 dg = tid & 15u;
                u32 d8_v = dg * 8u;
                u32x4 vr[4] = {{0,0,0,0},{0,0,0,0},{0,0,0,0},{0,0,0,0}};
                #pragma unroll
                for (u32 r_ = 0u; r_ < 4u; ++r_) {
                    u32 key = k0_v + r_;
                    if (key < nt && d8_v < dv_) {
                        const float * vp = (const float *)(vbase + (u64)(ktile + key) * v_nb1);
                        if (d8_v + 8u <= dv_ && ((((u64)(vp + d8_v)) & 15u) == 0u)) {
                            f32x4 a_ = *(const f32x4 *)(vp + d8_v), b_ = *(const f32x4 *)(vp + d8_v + 4u);
                            vr[r_] = (u32x4){pack_f16x2_(a_[0],a_[1]), pack_f16x2_(a_[2],a_[3]), pack_f16x2_(b_[0],b_[1]), pack_f16x2_(b_[2],b_[3])};
                        } else {
                            float f[8];
                            #pragma unroll
                            for (u32 j = 0u; j < 8u; ++j) f[j] = (d8_v + j < dv_) ? vp[d8_v + j] : 0.0f;
                            vr[r_] = (u32x4){pack_f16x2_(f[0],f[1]), pack_f16x2_(f[2],f[3]), pack_f16x2_(f[4],f[5]), pack_f16x2_(f[6],f[7])};
                        }
                    }
                }
                u32 kc_v = k0_v >> 3;
                u32 ko_v = k0_v & 4u;
                #pragma unroll
                for (u32 j = 0u; j < 4u; ++j) {
                    u32 de = d8_v + j * 2u;
                    u32 do_ = de + 1u;
                    u32x2 ve = { (vr[0][j] & 0xffffu) | (vr[1][j] << 16), (vr[2][j] & 0xffffu) | (vr[3][j] << 16) };
                    u32x2 vo = { (vr[0][j] >> 16) | (vr[1][j] & 0xffff0000u), (vr[2][j] >> 16) | (vr[3][j] & 0xffff0000u) };
                    *(__attribute__((address_space(3))) u32x2 *)(lds_v + de * 64u + ((kc_v ^ (de & 7u)) * 8u) + ko_v) = ve;
                    *(__attribute__((address_space(3))) u32x2 *)(lds_v + do_ * 64u + ((kc_v ^ (do_ & 7u)) * 8u) + ko_v) = vo;
                }
            }"""
            kv_stage128_gen = """
            for (u32 idx = tid; idx < 1024u; idx += 256u) {
                u32 key = idx >> 4;
                u32 g8 = idx & 15u;
                u32 d8 = g8 * 8u;
                __attribute__((address_space(3))) u32x4 * dk_p = (__attribute__((address_space(3))) u32x4 *)(lds_k + key * 128u + (g8 ^ (key & 15u)) * 8u);
                if (key < nt && d8 < dk_) {
                    u32 ic = ktile + key;
                    i32 ik1 = rows ? rows[ic] : (i32) ic;
                    if (ik1 >= 0) {
                        const float * kp = (const float *)(kbase + (u64)(u32)ik1 * k_nb1);
                        if (d8 + 8u <= dk_ && ((((u64)(kp + d8)) & 15u) == 0u)) {
                            f32x4 a_ = *(const f32x4 *)(kp + d8), b_ = *(const f32x4 *)(kp + d8 + 4u);
                            *dk_p = (u32x4){pack_f16x2_(a_[0],a_[1]), pack_f16x2_(a_[2],a_[3]), pack_f16x2_(b_[0],b_[1]), pack_f16x2_(b_[2],b_[3])};
                        } else {
                            float f[8];
                            #pragma unroll
                            for (u32 j = 0u; j < 8u; ++j) f[j] = (d8 + j < dk_) ? kp[d8 + j] : 0.0f;
                            *dk_p = (u32x4){pack_f16x2_(f[0],f[1]), pack_f16x2_(f[2],f[3]), pack_f16x2_(f[4],f[5]), pack_f16x2_(f[6],f[7])};
                        }
                    } else { *dk_p = (u32x4){0,0,0,0}; }
                } else { *dk_p = (u32x4){0,0,0,0}; }
            }
            {
                u32 kg = tid >> 4;
                u32 k0_v = kg * 4u;
                u32 dg = tid & 15u;
                u32 d8_v = dg * 8u;
                u32x4 vr[4] = {{0,0,0,0},{0,0,0,0},{0,0,0,0},{0,0,0,0}};
                #pragma unroll
                for (u32 r_ = 0u; r_ < 4u; ++r_) {
                    u32 key = k0_v + r_;
                    if (key < nt && d8_v < dv_) {
                        i32 ik_ = rows ? rows[ktile + key] : (i32)(ktile + key);
                        if (ik_ >= 0) {
                            const float * vp = (const float *)(vbase + (u64)(u32)ik_ * v_nb1);
                            if (d8_v + 8u <= dv_ && ((((u64)(vp + d8_v)) & 15u) == 0u)) {
                                f32x4 a_ = *(const f32x4 *)(vp + d8_v), b_ = *(const f32x4 *)(vp + d8_v + 4u);
                                vr[r_] = (u32x4){pack_f16x2_(a_[0],a_[1]), pack_f16x2_(a_[2],a_[3]), pack_f16x2_(b_[0],b_[1]), pack_f16x2_(b_[2],b_[3])};
                            } else {
                                float f[8];
                                #pragma unroll
                                for (u32 j = 0u; j < 8u; ++j) f[j] = (d8_v + j < dv_) ? vp[d8_v + j] : 0.0f;
                                vr[r_] = (u32x4){pack_f16x2_(f[0],f[1]), pack_f16x2_(f[2],f[3]), pack_f16x2_(f[4],f[5]), pack_f16x2_(f[6],f[7])};
                            }
                        }
                    }
                }
                u32 kc_v = k0_v >> 3;
                u32 ko_v = k0_v & 4u;
                #pragma unroll
                for (u32 j = 0u; j < 4u; ++j) {
                    u32 de = d8_v + j * 2u;
                    u32 do_ = de + 1u;
                    u32x2 ve = { (vr[0][j] & 0xffffu) | (vr[1][j] << 16), (vr[2][j] & 0xffffu) | (vr[3][j] << 16) };
                    u32x2 vo = { (vr[0][j] >> 16) | (vr[1][j] & 0xffff0000u), (vr[2][j] >> 16) | (vr[3][j] & 0xffff0000u) };
                    *(__attribute__((address_space(3))) u32x2 *)(lds_v + de * 64u + ((kc_v ^ (de & 7u)) * 8u) + ko_v) = ve;
                    *(__attribute__((address_space(3))) u32x2 *)(lds_v + do_ * 64u + ((kc_v ^ (do_ & 7u)) * 8u) + ko_v) = vo;
                }
            }"""

        # Pre-packed Q_f16 in L0/L1/MALL: 2 x global_load_b128 (ZERO LDS traffic for Q!), lean <=192 VGPRs -> 2 WGs/CU!
        qk128_code = """
                for (u32 dd = 0u; dd < dk_; dd += 16u) {
                    f16x16 fq_ = row_active ? global_load_f16x16_(qrow_h + dd) : (f16x16){0};
                    f16x16 fk_a = lds_load_f16x16_bk128_(lds_k, q_l, dd);
                    f16x16 fk_b = lds_load_f16x16_bk128_(lds_k, 16u + q_l, dd);
                    __builtin_amdgcn_s_setprio(1);
                    s0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fk_a, fq_, s0);
                    fk_a = lds_load_f16x16_bk128_(lds_k, 32u + q_l, dd);
                    s1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fk_b, fq_, s1);
                    fk_b = lds_load_f16x16_bk128_(lds_k, 48u + q_l, dd);
                    s2 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fk_a, fq_, s2);
                    s3 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fk_b, fq_, s3);
                    __builtin_amdgcn_s_setprio(0);
                }"""

        def make_pv128_streamed():
            lines = []
            for ki, ks in enumerate((0, 16, 32, 48)):
                lines.append("                {")
                lines.append(f"                    f16x16 fp_ = wmma_acc_to_f16x16_(s{ki}, lane);")
                lines.append("                    __builtin_amdgcn_s_setprio(1);")
                for dt in range(8):
                    if dt == 4:
                        lines.append("                    if (64u < dv_) {")
                    ind = "                        " if dt >= 4 else "                    "
                    lines.append(f"{ind}{{ f16x16 fv_ = lds_load_f16x16_bk64_s_(lds_v, {dt * 16}u + q_l, {ks}u); acc{dt} = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fv_, fp_, acc{dt}); }}")
                lines.append("                    }")
                lines.append("                    __builtin_amdgcn_s_setprio(0);")
                lines.append("                }")
            return "\n".join(lines)

        pv128_code = make_pv128_streamed()
        acc_decl = "\n".join(f"    f32x8 acc{i} = {{0,0,0,0,0,0,0,0}};" for i in range(8))
        acc_scale = "\n".join(f"                acc{i} *= ms_old;" for i in range(8))
        acc_scale_sk = "\n".join(f"                acc{i} *= ms;" for i in range(8))
        store_part = "\n".join(f"            #pragma unroll\n            for (u32 ii = 0u; ii < 8u; ++ii) {{ u32 d = {i * 16}u + half + ii * 2u; if (d < dv_) pp[2u + d] = acc{i}[ii]; }}" for i in range(8))
        store_final = "\n".join(f"            #pragma unroll\n            for (u32 ii = 0u; ii < 8u; ++ii) {{ u32 d = {i * 16}u + half + ii * 2u; if (d < dv_) drow[d] = acc{i}[ii] * invS; }}" for i in range(8))

        body128 = f"""
    __attribute__((address_space(3), aligned(16))) static f16 lds_k[64 * 128];
    __attribute__((address_space(3), aligned(16))) static f16 lds_v[128 * 64];
    const u32 tid = LID_X();
    const u32 wid = tid >> 5;
    const u32 lane = tid & 31u;
    const u32 q_l = lane & 15u;
    const u32 half = lane >> 4;
    const u32 wg = WG_X();
    const u32 r_tile = wg % row_tiles;
    u32 tmp = wg / row_tiles;
    const u32 kh = tmp % k_h;
    tmp /= k_h;
    const u32 split_id = tmp % split;
    const u32 b = tmp / split;
    const u32 rk2 = n_h / k_h;
    const u32 kb_ = b / (n_batch / k_b);
    const u32 rows_group = rk2 * n_q;
    const u32 row_base = r_tile * 128u;
    const u32 my_row_id = row_base + wid * 16u + q_l;
    const bool row_active = my_row_id < rows_group;
    const bool any_q_active = (row_base + wid * 16u) < rows_group;
    // q points to pre-packed contiguous F16 Q[b, kh, rid, 128] (q_nb1=256B, q_nb2=rows_group*256B, q_nb3=k_h*q_nb2)
    const f16 * qrow_h = row_active ? (const f16 *)(q + (u64)b * q_nb3 + (u64)kh * q_nb2 + (u64)my_row_id * q_nb1) : 0;
    const u8 * kbase = k + (u64) kh * k_nb2 + (u64) kb_ * k_nb3;
    const u8 * vbase = v + (u64) kh * v_nb2 + (u64) kb_ * v_nb3;
{acc_decl}
    float M = neg_inf_f();
    float S = 0.0f;
    const u32 col_start = split_id * chunk_cols;
    u32 col_end = col_start + chunk_cols;
    if (col_end > n_cols) col_end = n_cols;

    if (!mask && !bias && !kv_rows && logit_softcap == 0.0f) {{
        const float sc_l2 = scale * 1.4426950408889634f;
        for (u32 ktile = col_start; ktile < col_end; ktile += 64u) {{
            const u32 nt = (col_end - ktile > 64u) ? 64u : (col_end - ktile);
{kv_stage128_fast}
            BARRIER();
            f32x8 s0 = {{0,0,0,0,0,0,0,0}}, s1 = {{0,0,0,0,0,0,0,0}};
            f32x8 s2 = {{0,0,0,0,0,0,0,0}}, s3 = {{0,0,0,0,0,0,0,0}};
            if (any_q_active) {{
{qk128_code}
            }}
            if (nt == 64u) {{
                s0 *= sc_l2; s1 *= sc_l2; s2 *= sc_l2; s3 *= sc_l2;
            }} else {{
                #pragma unroll
                for (u32 ii = 0u; ii < 8u; ++ii) {{
                    u32 k0_ = half + ii * 2u;
                    s0[ii] = (k0_ + 0u  < nt) ? (s0[ii] * sc_l2) : neg_inf_f();
                    s1[ii] = (k0_ + 16u < nt) ? (s1[ii] * sc_l2) : neg_inf_f();
                    s2[ii] = (k0_ + 32u < nt) ? (s2[ii] * sc_l2) : neg_inf_f();
                    s3[ii] = (k0_ + 48u < nt) ? (s3[ii] * sc_l2) : neg_inf_f();
                }}
            }}
            float m_loc = fmax_hw_(fmax_hw_(max_f32x8_(s0), max_f32x8_(s1)), fmax_hw_(max_f32x8_(s2), max_f32x8_(s3)));
            union {{ float f; u32 u; }} mu_, mo_; mu_.f = m_loc;
            mo_.u = (u32) __builtin_amdgcn_ds_bpermute((int)((lane ^ 16u) * 4u), (int) mu_.u);
            float tile_max = fmax_hw_(m_loc, mo_.f);
            float Mnew = fmax_hw_(M, tile_max);
            float ms_old = exp2f_hw_(M - Mnew);
            float sum_loc = 0.0f;
            #pragma unroll
            for (u32 ii = 0u; ii < 8u; ++ii) {{
                s0[ii] = exp2f_hw_(s0[ii] - Mnew); sum_loc += s0[ii];
                s1[ii] = exp2f_hw_(s1[ii] - Mnew); sum_loc += s1[ii];
                s2[ii] = exp2f_hw_(s2[ii] - Mnew); sum_loc += s2[ii];
                s3[ii] = exp2f_hw_(s3[ii] - Mnew); sum_loc += s3[ii];
            }}
            union {{ float f; u32 u; }} su_, so_; su_.f = sum_loc;
            so_.u = (u32) __builtin_amdgcn_ds_bpermute((int)((lane ^ 16u) * 4u), (int) su_.u);
            S = S * ms_old + sum_loc + so_.f;
            M = Mnew;
{acc_scale}
            if (any_q_active) {{
{pv128_code}
            }}
            BARRIER();
        }}
    }} else {{
        u32 h = 0u, t = 0u;
        if (row_active) {{ h = kh * rk2 + (my_row_id % rk2); t = my_row_id / rk2; }}
        const i32 * rows = kv_rows ? (const i32 *) ((const u8 *) kv_rows + (u64) b * rows_nb1) : 0;
        const u8 * mrow = (row_active && mask)
            ? (mask + (u64) t * m_nb1 + (u64) (h % mask_ne2) * m_nb2 + (u64) (b % mask_ne3) * m_nb3) : 0;
        float slope = 1.0f;
        if (max_bias > 0.0f) {{
            float e = -max_bias / (float) n_head_log2;
            slope = (h < n_head_log2) ? exp2f(e * (float)(h + 1u)) : exp2f(e * 0.5f * (float)(2u * (h - n_head_log2) + 1u));
        }}
        const float sc = (logit_softcap != 0.0f) ? (scale / logit_softcap) : scale;
        for (u32 ktile = col_start; ktile < col_end; ktile += 64u) {{
            const u32 nt = (col_end - ktile > 64u) ? 64u : (col_end - ktile);
            if (mask && !bias) {{
                if (tid == 0u) ((__attribute__((address_space(3))) u32 *)lds_k)[0] = 0u;
                BARRIER();
                bool live = false;
                if (row_active) {{
                    for (u32 ii = 0u; ii < 32u; ++ii) {{
                        u32 key = half + ii * 2u;
                        if (key < nt) {{
                            u32 ic = ktile + key;
                            float mv = (mask_type == 1u) ? fp16_to_f32(*(const u16 *)(mrow + (u64)ic * 2u))
                                                         : *(const float *)(mrow + (u64)ic * 4u);
                            if (mv * slope != neg_inf_f()) {{ live = true; break; }}
                        }}
                    }}
                }}
                if (__builtin_amdgcn_ballot_w32(live) != 0u && lane == 0u) ((__attribute__((address_space(3))) u32 *)lds_k)[0] = 1u;
                BARRIER();
                u32 any_v = ((__attribute__((address_space(3))) u32 *)lds_k)[0];
                BARRIER();
                if (any_v == 0u) continue;
            }}
{kv_stage128_gen}
            BARRIER();
            f32x8 s0 = {{0,0,0,0,0,0,0,0}}, s1 = {{0,0,0,0,0,0,0,0}};
            f32x8 s2 = {{0,0,0,0,0,0,0,0}}, s3 = {{0,0,0,0,0,0,0,0}};
            if (any_q_active) {{
{qk128_code}
            }}
            float m_loc = neg_inf_f();
            if (row_active) {{
                #define APPLY_SCORE128_(SV, KOFF) do {{ \
                    u32 kk_ = (KOFF) + half + ii * 2u; float vv_ = neg_inf_f(); \
                    if (kk_ < nt) {{ \
                        u32 ic_ = ktile + kk_; float mv_ = 0.0f; \
                        if (mrow) mv_ = (mask_type == 1u) ? fp16_to_f32(*(const u16 *)(mrow + (u64)ic_ * 2u)) : *(const float *)(mrow + (u64)ic_ * 4u); \
                        if (bias) {{ const float * br_ = (const float *)((const u8 *)bias + ((u64)b*n_q+t)*bias_nb2 + (u64)h*bias_nb1); const i32 * bn_ = (const i32 *)((const u8 *)bias_idxs + ((u64)b*n_q+t)*bins_nb1); mv_ += br_[bn_[ic_]]; }} \
                        mv_ *= slope; \
                        if (mv_ != neg_inf_f()) {{ i32 ik1_ = rows ? rows[ic_] : (i32) ic_; if (ik1_ >= 0) {{ vv_ = (SV) * sc; if (logit_softcap != 0.0f) vv_ = logit_softcap * tanhf_(vv_); vv_ = (vv_ + mv_) * 1.4426950408889634f; }} }} \
                    }} \
                    (SV) = vv_; m_loc = fmax_hw_(m_loc, vv_); \
                }} while (0)
                #pragma unroll
                for (u32 ii = 0u; ii < 8u; ++ii) {{
                    APPLY_SCORE128_(s0[ii], 0u);
                    APPLY_SCORE128_(s1[ii], 16u);
                    APPLY_SCORE128_(s2[ii], 32u);
                    APPLY_SCORE128_(s3[ii], 48u);
                }}
                #undef APPLY_SCORE128_
            }}
            union {{ float f; u32 u; }} mu_, mo_; mu_.f = m_loc;
            mo_.u = (u32) __builtin_amdgcn_ds_bpermute((int)((lane ^ 16u) * 4u), (int) mu_.u);
            float tile_max = fmax_hw_(m_loc, mo_.f);
            if (row_active && tile_max != neg_inf_f()) {{
                float Mnew = fmax_hw_(M, tile_max);
                float ms_old = (M == neg_inf_f()) ? 0.0f : exp2f_hw_(M - Mnew);
                float sum_loc = 0.0f;
                #pragma unroll
                for (u32 ii = 0u; ii < 8u; ++ii) {{
                    s0[ii] = (s0[ii] == neg_inf_f()) ? 0.0f : exp2f_hw_(s0[ii] - Mnew); sum_loc += s0[ii];
                    s1[ii] = (s1[ii] == neg_inf_f()) ? 0.0f : exp2f_hw_(s1[ii] - Mnew); sum_loc += s1[ii];
                    s2[ii] = (s2[ii] == neg_inf_f()) ? 0.0f : exp2f_hw_(s2[ii] - Mnew); sum_loc += s2[ii];
                    s3[ii] = (s3[ii] == neg_inf_f()) ? 0.0f : exp2f_hw_(s3[ii] - Mnew); sum_loc += s3[ii];
                }}
                union {{ float f; u32 u; }} su_, so_; su_.f = sum_loc;
                so_.u = (u32) __builtin_amdgcn_ds_bpermute((int)((lane ^ 16u) * 4u), (int) su_.u);
                S = S * ms_old + sum_loc + so_.f;
                M = Mnew;
{acc_scale}
            }} else {{
                s0 = (f32x8){{0,0,0,0,0,0,0,0}}; s1 = (f32x8){{0,0,0,0,0,0,0,0}};
                s2 = (f32x8){{0,0,0,0,0,0,0,0}}; s3 = (f32x8){{0,0,0,0,0,0,0,0}};
            }}
            if (any_q_active) {{
{pv128_code}
            }}
            BARRIER();
        }}
    }}
    if (M != neg_inf_f()) M *= 0.6931471805599453f;
    if (row_active) {{
        u32 h = kh * rk2 + (my_row_id % rk2);
        u32 t = my_row_id / rk2;
        if (write_partials) {{
            u64 row_global = ((u64) b * n_h + h) * n_q + t;
            float * pp = (float *) (scratch + ((row_global * split + split_id) * (2u + dv_)) * 4u);
            if (half == 0u) {{ pp[0] = M; pp[1] = S; }}
{store_part}
        }} else {{
            if (sinks) {{
                float sk = sinks[h];
                if (sk > M) {{ float ms = fast_expf_(M - sk); M = sk;
{acc_scale_sk}
                    S = S * ms + 1.0f; }}
                else {{ S += fast_expf_(sk - M); }}
            }}
            float invS = (S == 0.0f) ? 0.0f : (1.0f / S);
            float * drow = (float *) (dst + (u64) b * d_nb3 + (u64) t * d_nb2 + (u64) h * d_nb1);
{store_final}
        }}
    }}
"""
        out.append(emit_kernel(f"k_fa_wmma128_{kvname}", params, body128, "amdgpu_flat_work_group_size(256, 256), amdgpu_waves_per_eu(4, 8)"))

    # --- A2. Strix Halo gfx1151 Cooperative Split-D Peak-WMMA Prefill FA for D <= 256 ---
    #  - Br=64 (4 Q-groups x 2 d-halves = 8 warps = 256 threads), Bc=32
    #  - Pre-packed contiguous F16 Q in L0/L1/MALL -> ZERO lds_q, ZERO Q f32->f16!
    #  - lds_kv[32x256] (16KB) + lds_sh[64x32] (8KB) + lds_p[64x32] (4KB) + lds_ms[64] (256B) = 28.9 KB <= 32 KB!
    #  - FULL 2 WGs/CU = 16 WAVES/CU = 8 WAVES/SIMD! Overlapped softmax (d_half=0) + V-stage (d_half=1)!
    for kvname in ("f16", "f32"):
        if kvname == "f16":
            k256_fast = """
            if (nt == 32u && dk_ == 256u && (k_nb1 & 15u) == 0u && (((u64)kbase & 15u) == 0u)) {
                u32 g8 = tid & 31u;
                u32 kb0 = tid >> 5;
                #pragma unroll
                for (u32 st = 0u; st < 4u; ++st) {
                    u32 key = kb0 + st * 8u;
                    *(__attribute__((address_space(3))) u32x4 *)(lds_kv + key * 256u + ((g8 ^ (key & 7u)) * 8u)) =
                        *(const u32x4 *)(kbase + (u64)(ktile + key) * k_nb1 + (u64)g8 * 16u);
                }
            } else {
                for (u32 idx = tid; idx < 1024u; idx += 256u) {
                    u32 key = idx >> 5;
                    u32 g8 = idx & 31u;
                    u32 d8 = g8 * 8u;
                    __attribute__((address_space(3))) f16 * dk_p = lds_kv + key * 256u + ((g8 ^ (key & 7u)) * 8u);
                    if (key < nt && d8 < dk_) {
                        const u8 * kp = kbase + (u64)(ktile + key) * k_nb1;
                        if (d8 + 8u <= dk_ && ((((u64)(kp + (u64)d8 * 2u)) & 15u) == 0u)) {
                            *(__attribute__((address_space(3))) u32x4 *) dk_p = *(const u32x4 *)(kp + (u64)d8 * 2u);
                        } else {
                            #pragma unroll
                            for (u32 j = 0u; j < 8u; ++j) {
                                f16 kv_v = (f16)0.0f;
                                if (d8 + j < dk_) { union { u16 u; f16 f; } cv_; cv_.u = *(const u16 *)(kp + (u64)(d8 + j) * 2u); kv_v = cv_.f; }
                                dk_p[j] = kv_v;
                            }
                        }
                    } else { *(__attribute__((address_space(3))) u32x4 *) dk_p = (u32x4){0,0,0,0}; }
                }
            }"""
            k256_gen = """
            for (u32 idx = tid; idx < 1024u; idx += 256u) {
                u32 key = idx >> 5;
                u32 g8 = idx & 31u;
                u32 d8 = g8 * 8u;
                __attribute__((address_space(3))) f16 * dk_p = lds_kv + key * 256u + ((g8 ^ (key & 7u)) * 8u);
                if (key < nt && d8 < dk_) {
                    u32 ic = ktile + key;
                    i32 ik1 = rows ? rows[ic] : (i32) ic;
                    if (ik1 >= 0) {
                        const u8 * kp = kbase + (u64)(u32)ik1 * k_nb1;
                        if (d8 + 8u <= dk_ && ((((u64)(kp + (u64)d8 * 2u)) & 15u) == 0u)) {
                            *(__attribute__((address_space(3))) u32x4 *) dk_p = *(const u32x4 *)(kp + (u64)d8 * 2u);
                        } else {
                            #pragma unroll
                            for (u32 j = 0u; j < 8u; ++j) {
                                f16 kv_v = (f16)0.0f;
                                if (d8 + j < dk_) { union { u16 u; f16 f; } cv_; cv_.u = *(const u16 *)(kp + (u64)(d8 + j) * 2u); kv_v = cv_.f; }
                                dk_p[j] = kv_v;
                            }
                        }
                    } else { *(__attribute__((address_space(3))) u32x4 *) dk_p = (u32x4){0,0,0,0}; }
                } else { *(__attribute__((address_space(3))) u32x4 *) dk_p = (u32x4){0,0,0,0}; }
            }"""
            v256_fast = """
                u32 tid_h1 = q_grp * 32u + lane;
                if (nt == 32u && dv_ == 256u && (v_nb1 & 15u) == 0u && (((u64)vbase & 15u) == 0u)) {
                    #pragma unroll
                    for (u32 st = 0u; st < 2u; ++st) {
                        u32 idx = st * 128u + tid_h1;
                        u32 kg = idx >> 5;
                        u32 k0_v = kg * 4u;
                        u32 dg = idx & 31u;
                        u32 d8_v = dg * 8u;
                        u32x4 vr0 = *(const u32x4 *)(vbase + (u64)(ktile + k0_v + 0u) * v_nb1 + (u64)d8_v * 2u);
                        u32x4 vr1 = *(const u32x4 *)(vbase + (u64)(ktile + k0_v + 1u) * v_nb1 + (u64)d8_v * 2u);
                        u32x4 vr2 = *(const u32x4 *)(vbase + (u64)(ktile + k0_v + 2u) * v_nb1 + (u64)d8_v * 2u);
                        u32x4 vr3 = *(const u32x4 *)(vbase + (u64)(ktile + k0_v + 3u) * v_nb1 + (u64)d8_v * 2u);
                        u32 kc_v = k0_v >> 3;
                        u32 ko_v = k0_v & 4u;
                        #pragma unroll
                        for (u32 j = 0u; j < 4u; ++j) {
                            u32 de = d8_v + j * 2u;
                            u32 do_ = de + 1u;
                            u32x2 ve = { (vr0[j] & 0xffffu) | (vr1[j] << 16), (vr2[j] & 0xffffu) | (vr3[j] << 16) };
                            u32x2 vo = { (vr0[j] >> 16) | (vr1[j] & 0xffff0000u), (vr2[j] >> 16) | (vr3[j] & 0xffff0000u) };
                            *(__attribute__((address_space(3))) u32x2 *)(lds_kv + de * 32u + ((kc_v ^ ((de >> 1) & 3u)) * 8u) + ko_v) = ve;
                            *(__attribute__((address_space(3))) u32x2 *)(lds_kv + do_ * 32u + ((kc_v ^ ((do_ >> 1) & 3u)) * 8u) + ko_v) = vo;
                        }
                    }
                } else {
                    for (u32 st = 0u; st < 2u; ++st) {
                        u32 idx = st * 128u + tid_h1;
                        u32 kg = idx >> 5;
                        u32 k0_v = kg * 4u;
                        u32 dg = idx & 31u;
                        u32 d8_v = dg * 8u;
                        u32x4 vr[4] = {{0,0,0,0},{0,0,0,0},{0,0,0,0},{0,0,0,0}};
                        #pragma unroll
                        for (u32 r_ = 0u; r_ < 4u; ++r_) {
                            u32 key = k0_v + r_;
                            if (key < nt && d8_v < dv_) {
                                const u8 * vp = vbase + (u64)(ktile + key) * v_nb1;
                                if (d8_v + 8u <= dv_ && ((((u64)(vp + (u64)d8_v * 2u)) & 15u) == 0u)) {
                                    vr[r_] = *(const u32x4 *)(vp + (u64)d8_v * 2u);
                                } else {
                                    u16 tmp16[8] = {0,0,0,0,0,0,0,0};
                                    #pragma unroll
                                    for (u32 j = 0u; j < 8u; ++j) if (d8_v + j < dv_) tmp16[j] = *(const u16 *)(vp + (u64)(d8_v + j) * 2u);
                                    vr[r_] = (u32x4){
                                        (u32)tmp16[0] | ((u32)tmp16[1] << 16), (u32)tmp16[2] | ((u32)tmp16[3] << 16),
                                        (u32)tmp16[4] | ((u32)tmp16[5] << 16), (u32)tmp16[6] | ((u32)tmp16[7] << 16)
                                    };
                                }
                            }
                        }
                        u32 kc_v = k0_v >> 3;
                        u32 ko_v = k0_v & 4u;
                        #pragma unroll
                        for (u32 j = 0u; j < 4u; ++j) {
                            u32 de = d8_v + j * 2u;
                            u32 do_ = de + 1u;
                            u32x2 ve = { (vr[0][j] & 0xffffu) | (vr[1][j] << 16), (vr[2][j] & 0xffffu) | (vr[3][j] << 16) };
                            u32x2 vo = { (vr[0][j] >> 16) | (vr[1][j] & 0xffff0000u), (vr[2][j] >> 16) | (vr[3][j] & 0xffff0000u) };
                            *(__attribute__((address_space(3))) u32x2 *)(lds_kv + de * 32u + ((kc_v ^ ((de >> 1) & 3u)) * 8u) + ko_v) = ve;
                            *(__attribute__((address_space(3))) u32x2 *)(lds_kv + do_ * 32u + ((kc_v ^ ((do_ >> 1) & 3u)) * 8u) + ko_v) = vo;
                        }
                    }
                }"""
            v256_gen = """
                u32 tid_h1 = q_grp * 32u + lane;
                for (u32 st = 0u; st < 2u; ++st) {
                    u32 idx = st * 128u + tid_h1;
                    u32 kg = idx >> 5;
                    u32 k0_v = kg * 4u;
                    u32 dg = idx & 31u;
                    u32 d8_v = dg * 8u;
                    u32x4 vr[4] = {{0,0,0,0},{0,0,0,0},{0,0,0,0},{0,0,0,0}};
                    #pragma unroll
                    for (u32 r_ = 0u; r_ < 4u; ++r_) {
                        u32 key = k0_v + r_;
                        if (key < nt && d8_v < dv_) {
                            i32 ik_ = rows ? rows[ktile + key] : (i32)(ktile + key);
                            if (ik_ >= 0) {
                                const u8 * vp = vbase + (u64)(u32)ik_ * v_nb1;
                                if (d8_v + 8u <= dv_ && ((((u64)(vp + (u64)d8_v * 2u)) & 15u) == 0u)) {
                                    vr[r_] = *(const u32x4 *)(vp + (u64)d8_v * 2u);
                                } else {
                                    u16 tmp16[8] = {0,0,0,0,0,0,0,0};
                                    #pragma unroll
                                    for (u32 j = 0u; j < 8u; ++j) if (d8_v + j < dv_) tmp16[j] = *(const u16 *)(vp + (u64)(d8_v + j) * 2u);
                                    vr[r_] = (u32x4){
                                        (u32)tmp16[0] | ((u32)tmp16[1] << 16), (u32)tmp16[2] | ((u32)tmp16[3] << 16),
                                        (u32)tmp16[4] | ((u32)tmp16[5] << 16), (u32)tmp16[6] | ((u32)tmp16[7] << 16)
                                    };
                                }
                            }
                        }
                    }
                    u32 kc_v = k0_v >> 3;
                    u32 ko_v = k0_v & 4u;
                    #pragma unroll
                    for (u32 j = 0u; j < 4u; ++j) {
                        u32 de = d8_v + j * 2u;
                        u32 do_ = de + 1u;
                        u32x2 ve = { (vr[0][j] & 0xffffu) | (vr[1][j] << 16), (vr[2][j] & 0xffffu) | (vr[3][j] << 16) };
                        u32x2 vo = { (vr[0][j] >> 16) | (vr[1][j] & 0xffff0000u), (vr[2][j] >> 16) | (vr[3][j] & 0xffff0000u) };
                        *(__attribute__((address_space(3))) u32x2 *)(lds_kv + de * 32u + ((kc_v ^ ((de >> 1) & 3u)) * 8u) + ko_v) = ve;
                        *(__attribute__((address_space(3))) u32x2 *)(lds_kv + do_ * 32u + ((kc_v ^ ((do_ >> 1) & 3u)) * 8u) + ko_v) = vo;
                    }
                }"""
        else:
            k256_fast = """
            for (u32 idx = tid; idx < 1024u; idx += 256u) {
                u32 key = idx >> 5;
                u32 g8 = idx & 31u;
                u32 d8 = g8 * 8u;
                __attribute__((address_space(3))) u32x4 * dk_p = (__attribute__((address_space(3))) u32x4 *)(lds_kv + key * 256u + ((g8 ^ (key & 7u)) * 8u));
                if (key < nt && d8 < dk_) {
                    const float * kp = (const float *)(kbase + (u64)(ktile + key) * k_nb1);
                    if (d8 + 8u <= dk_ && ((((u64)(kp + d8)) & 15u) == 0u)) {
                        f32x4 a_ = *(const f32x4 *)(kp + d8), b_ = *(const f32x4 *)(kp + d8 + 4u);
                        *dk_p = (u32x4){pack_f16x2_(a_[0],a_[1]), pack_f16x2_(a_[2],a_[3]), pack_f16x2_(b_[0],b_[1]), pack_f16x2_(b_[2],b_[3])};
                    } else {
                        float f[8];
                        #pragma unroll
                        for (u32 j = 0u; j < 8u; ++j) f[j] = (d8 + j < dk_) ? kp[d8 + j] : 0.0f;
                        *dk_p = (u32x4){pack_f16x2_(f[0],f[1]), pack_f16x2_(f[2],f[3]), pack_f16x2_(f[4],f[5]), pack_f16x2_(f[6],f[7])};
                    }
                } else { *dk_p = (u32x4){0,0,0,0}; }
            }"""
            k256_gen = """
            for (u32 idx = tid; idx < 1024u; idx += 256u) {
                u32 key = idx >> 5;
                u32 g8 = idx & 31u;
                u32 d8 = g8 * 8u;
                __attribute__((address_space(3))) u32x4 * dk_p = (__attribute__((address_space(3))) u32x4 *)(lds_kv + key * 256u + ((g8 ^ (key & 7u)) * 8u));
                if (key < nt && d8 < dk_) {
                    u32 ic = ktile + key;
                    i32 ik1 = rows ? rows[ic] : (i32) ic;
                    if (ik1 >= 0) {
                        const float * kp = (const float *)(kbase + (u64)(u32)ik1 * k_nb1);
                        if (d8 + 8u <= dk_ && ((((u64)(kp + d8)) & 15u) == 0u)) {
                            f32x4 a_ = *(const f32x4 *)(kp + d8), b_ = *(const f32x4 *)(kp + d8 + 4u);
                            *dk_p = (u32x4){pack_f16x2_(a_[0],a_[1]), pack_f16x2_(a_[2],a_[3]), pack_f16x2_(b_[0],b_[1]), pack_f16x2_(b_[2],b_[3])};
                        } else {
                            float f[8];
                            #pragma unroll
                            for (u32 j = 0u; j < 8u; ++j) f[j] = (d8 + j < dk_) ? kp[d8 + j] : 0.0f;
                            *dk_p = (u32x4){pack_f16x2_(f[0],f[1]), pack_f16x2_(f[2],f[3]), pack_f16x2_(f[4],f[5]), pack_f16x2_(f[6],f[7])};
                        }
                    } else { *dk_p = (u32x4){0,0,0,0}; }
                } else { *dk_p = (u32x4){0,0,0,0}; }
            }"""
            v256_fast = """
                u32 tid_h1 = q_grp * 32u + lane;
                for (u32 st = 0u; st < 2u; ++st) {
                    u32 idx = st * 128u + tid_h1;
                    u32 kg = idx >> 5;
                    u32 k0_v = kg * 4u;
                    u32 dg = idx & 31u;
                    u32 d8_v = dg * 8u;
                    u32x4 vr[4] = {{0,0,0,0},{0,0,0,0},{0,0,0,0},{0,0,0,0}};
                    #pragma unroll
                    for (u32 r_ = 0u; r_ < 4u; ++r_) {
                        u32 key = k0_v + r_;
                        if (key < nt && d8_v < dv_) {
                            const float * vp = (const float *)(vbase + (u64)(ktile + key) * v_nb1);
                            if (d8_v + 8u <= dv_ && ((((u64)(vp + d8_v)) & 15u) == 0u)) {
                                f32x4 a_ = *(const f32x4 *)(vp + d8_v), b_ = *(const f32x4 *)(vp + d8_v + 4u);
                                vr[r_] = (u32x4){pack_f16x2_(a_[0],a_[1]), pack_f16x2_(a_[2],a_[3]), pack_f16x2_(b_[0],b_[1]), pack_f16x2_(b_[2],b_[3])};
                            } else {
                                float f[8];
                                #pragma unroll
                                for (u32 j = 0u; j < 8u; ++j) f[j] = (d8_v + j < dv_) ? vp[d8_v + j] : 0.0f;
                                vr[r_] = (u32x4){pack_f16x2_(f[0],f[1]), pack_f16x2_(f[2],f[3]), pack_f16x2_(f[4],f[5]), pack_f16x2_(f[6],f[7])};
                            }
                        }
                    }
                    u32 kc_v = k0_v >> 3;
                    u32 ko_v = k0_v & 4u;
                    #pragma unroll
                    for (u32 j = 0u; j < 4u; ++j) {
                        u32 de = d8_v + j * 2u;
                        u32 do_ = de + 1u;
                        u32x2 ve = { (vr[0][j] & 0xffffu) | (vr[1][j] << 16), (vr[2][j] & 0xffffu) | (vr[3][j] << 16) };
                        u32x2 vo = { (vr[0][j] >> 16) | (vr[1][j] & 0xffff0000u), (vr[2][j] >> 16) | (vr[3][j] & 0xffff0000u) };
                        *(__attribute__((address_space(3))) u32x2 *)(lds_kv + de * 32u + ((kc_v ^ ((de >> 1) & 3u)) * 8u) + ko_v) = ve;
                        *(__attribute__((address_space(3))) u32x2 *)(lds_kv + do_ * 32u + ((kc_v ^ ((do_ >> 1) & 3u)) * 8u) + ko_v) = vo;
                    }
                }"""
            v256_gen = """
                u32 tid_h1 = q_grp * 32u + lane;
                for (u32 st = 0u; st < 2u; ++st) {
                    u32 idx = st * 128u + tid_h1;
                    u32 kg = idx >> 5;
                    u32 k0_v = kg * 4u;
                    u32 dg = idx & 31u;
                    u32 d8_v = dg * 8u;
                    u32x4 vr[4] = {{0,0,0,0},{0,0,0,0},{0,0,0,0},{0,0,0,0}};
                    #pragma unroll
                    for (u32 r_ = 0u; r_ < 4u; ++r_) {
                        u32 key = k0_v + r_;
                        if (key < nt && d8_v < dv_) {
                            i32 ik_ = rows ? rows[ktile + key] : (i32)(ktile + key);
                            if (ik_ >= 0) {
                                const float * vp = (const float *)(vbase + (u64)(u32)ik_ * v_nb1);
                                if (d8_v + 8u <= dv_ && ((((u64)(vp + d8_v)) & 15u) == 0u)) {
                                    f32x4 a_ = *(const f32x4 *)(vp + d8_v), b_ = *(const f32x4 *)(vp + d8_v + 4u);
                                    vr[r_] = (u32x4){pack_f16x2_(a_[0],a_[1]), pack_f16x2_(a_[2],a_[3]), pack_f16x2_(b_[0],b_[1]), pack_f16x2_(b_[2],b_[3])};
                                } else {
                                    float f[8];
                                    #pragma unroll
                                    for (u32 j = 0u; j < 8u; ++j) f[j] = (d8_v + j < dv_) ? vp[d8_v + j] : 0.0f;
                                    vr[r_] = (u32x4){pack_f16x2_(f[0],f[1]), pack_f16x2_(f[2],f[3]), pack_f16x2_(f[4],f[5]), pack_f16x2_(f[6],f[7])};
                                }
                            }
                        }
                    }
                    u32 kc_v = k0_v >> 3;
                    u32 ko_v = k0_v & 4u;
                    #pragma unroll
                    for (u32 j = 0u; j < 4u; ++j) {
                        u32 de = d8_v + j * 2u;
                        u32 do_ = de + 1u;
                        u32x2 ve = { (vr[0][j] & 0xffffu) | (vr[1][j] << 16), (vr[2][j] & 0xffffu) | (vr[3][j] << 16) };
                        u32x2 vo = { (vr[0][j] >> 16) | (vr[1][j] & 0xffff0000u), (vr[2][j] >> 16) | (vr[3][j] & 0xffff0000u) };
                        *(__attribute__((address_space(3))) u32x2 *)(lds_kv + de * 32u + ((kc_v ^ ((de >> 1) & 3u)) * 8u) + ko_v) = ve;
                        *(__attribute__((address_space(3))) u32x2 *)(lds_kv + do_ * 32u + ((kc_v ^ ((do_ >> 1) & 3u)) * 8u) + ko_v) = vo;
                    }
                }"""

        qk256_code = """
                for (u32 dd = 0u; dd < 128u && d_off + dd < dk_; dd += 16u) {
                    u32 d0 = d_off + dd;
                    f16x16 fq_ = row_active ? global_load_f16x16_(qrow_h + d0) : (f16x16){0};
                    f16x16 fk0 = lds_load_f16x16_bk256_(lds_kv, q_l, d0);
                    f16x16 fk1 = lds_load_f16x16_bk256_(lds_kv, 16u + q_l, d0);
                    __builtin_amdgcn_s_setprio(1);
                    s0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fk0, fq_, s0);
                    s1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fk1, fq_, s1);
                    __builtin_amdgcn_s_setprio(0);
                }"""

        pv256_lines = ["                __builtin_amdgcn_s_setprio(1);"]
        for ks in (0, 16):
            pv256_lines.append("                {")
            pv256_lines.append(f"                    f16x16 fp_ = lds_load_f16x16_bk32_s_(lds_p, q_grp * 16u + q_l, {ks}u);")
            for dt in range(8):
                pv256_lines.append(f"                    {{ f16x16 fv_ = lds_load_f16x16_bk32_s_(lds_kv, d_off + {dt * 16}u + q_l, {ks}u); acc{dt} = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fv_, fp_, acc{dt}); }}")
            pv256_lines.append("                }")
        pv256_lines.append("                __builtin_amdgcn_s_setprio(0);")
        pv256_code = "\n".join(pv256_lines)

        acc_decl = "\n".join(f"    f32x8 acc{i} = {{0,0,0,0,0,0,0,0}};" for i in range(8))
        acc_scale_both = "\n".join(f"                acc{i} *= ms_old;" for i in range(8))
        store_part256 = "\n".join(f"            #pragma unroll\n            for (u32 ii = 0u; ii < 8u; ++ii) {{ u32 d = d_off + {i * 16}u + half + ii * 2u; if (d < dv_) pp[2u + d] = acc{i}[ii]; }}" for i in range(8))
        store_final256 = "\n".join(f"            #pragma unroll\n            for (u32 ii = 0u; ii < 8u; ++ii) {{ u32 d = d_off + {i * 16}u + half + ii * 2u; if (d < dv_) drow[d] = acc{i}[ii] * invS; }}" for i in range(8))

        body256 = f"""
    __attribute__((address_space(3), aligned(16))) static f16 lds_kv[32 * 256];
    __attribute__((address_space(3), aligned(16))) static float lds_sh[64 * 32];
    __attribute__((address_space(3), aligned(16))) static f16 lds_p[64 * 32];
    __attribute__((address_space(3), aligned(16))) static float lds_ms[64];
    const u32 tid = LID_X();
    const u32 wid = tid >> 5;
    const u32 lane = tid & 31u;
    const u32 q_l = lane & 15u;
    const u32 half = lane >> 4;
    const u32 q_grp = wid >> 1;
    const u32 d_half = wid & 1u;
    const u32 d_off = d_half * 128u;
    const u32 wg = WG_X();
    const u32 split_id = wg % split;
    u32 tmp = wg / split;
    const u32 r_tile = tmp % row_tiles;
    tmp /= row_tiles;
    const u32 kh = tmp % k_h;
    const u32 b = tmp / k_h;
    const u32 rk2 = n_h / k_h;
    const u32 kb_ = b / (n_batch / k_b);
    const u32 rows_group = rk2 * n_q;
    const u32 row_base = r_tile * 64u;
    const u32 my_row_id = row_base + q_grp * 16u + q_l;
    const bool row_active = my_row_id < rows_group;
    const bool any_q_active = (row_base + q_grp * 16u) < rows_group;
    // q points to pre-packed contiguous F16 Q[b, kh, rid, 256] (q_nb1=512B, q_nb2=rows_group*512B, q_nb3=k_h*q_nb2)
    const f16 * qrow_h = row_active ? (const f16 *)(q + (u64)b * q_nb3 + (u64)kh * q_nb2 + (u64)my_row_id * q_nb1) : 0;
    const u8 * kbase = k + (u64) kh * k_nb2 + (u64) kb_ * k_nb3;
    const u8 * vbase = v + (u64) kh * v_nb2 + (u64) kb_ * v_nb3;
{acc_decl}
    float M = neg_inf_f();
    float S = 0.0f;
    const u32 col_start = split_id * chunk_cols;
    u32 col_end = col_start + chunk_cols;
    if (col_end > n_cols) col_end = n_cols;

    if (!mask && !bias && !kv_rows && logit_softcap == 0.0f) {{
        const float sc_l2 = scale * 1.4426950408889634f;
        for (u32 ktile = col_start; ktile < col_end; ktile += 32u) {{
            const u32 nt = (col_end - ktile > 32u) ? 32u : (col_end - ktile);
{k256_fast}
            BARRIER();
            f32x8 s0 = {{0,0,0,0,0,0,0,0}}, s1 = {{0,0,0,0,0,0,0,0}};
            if (any_q_active && d_off < dk_) {{
{qk256_code}
            }}
            if (d_half == 1u && row_active) {{
                __attribute__((address_space(3))) f32x4 * sr4 = (__attribute__((address_space(3))) f32x4 *)(lds_sh + (q_grp * 32u + lane) * 16u);
                sr4[0] = (f32x4){{s0[0], s0[1], s0[2], s0[3]}}; sr4[1] = (f32x4){{s0[4], s0[5], s0[6], s0[7]}};
                sr4[2] = (f32x4){{s1[0], s1[1], s1[2], s1[3]}}; sr4[3] = (f32x4){{s1[4], s1[5], s1[6], s1[7]}};
            }}
            BARRIER();
            if (d_half == 0u) {{
                if (row_active && 128u < dk_) {{
                    const __attribute__((address_space(3))) f32x4 * sr4 = (const __attribute__((address_space(3))) f32x4 *)(lds_sh + (q_grp * 32u + lane) * 16u);
                    f32x4 h0 = sr4[0], h1 = sr4[1], h2 = sr4[2], h3 = sr4[3];
                    s0[0]+=h0[0]; s0[1]+=h0[1]; s0[2]+=h0[2]; s0[3]+=h0[3]; s0[4]+=h1[0]; s0[5]+=h1[1]; s0[6]+=h1[2]; s0[7]+=h1[3];
                    s1[0]+=h2[0]; s1[1]+=h2[1]; s1[2]+=h2[2]; s1[3]+=h2[3]; s1[4]+=h3[0]; s1[5]+=h3[1]; s1[6]+=h3[2]; s1[7]+=h3[3];
                }}
                if (nt == 32u) {{
                    s0 *= sc_l2; s1 *= sc_l2;
                }} else {{
                    #pragma unroll
                    for (u32 ii = 0u; ii < 8u; ++ii) {{
                        u32 k0_ = half + ii * 2u;
                        s0[ii] = (k0_ + 0u  < nt) ? (s0[ii] * sc_l2) : neg_inf_f();
                        s1[ii] = (k0_ + 16u < nt) ? (s1[ii] * sc_l2) : neg_inf_f();
                    }}
                }}
                float m_loc = fmax_hw_(max_f32x8_(s0), max_f32x8_(s1));
                union {{ float f; u32 u; }} mu_, mo_; mu_.f = m_loc;
                mo_.u = (u32) __builtin_amdgcn_ds_bpermute((int)((lane ^ 16u) * 4u), (int) mu_.u);
                float tile_max = fmax_hw_(m_loc, mo_.f);
                float Mnew = fmax_hw_(M, tile_max);
                float ms_old = exp2f_hw_(M - Mnew);
                float sum_loc = 0.0f;
                #pragma unroll
                for (u32 ii = 0u; ii < 8u; ++ii) {{
                    s0[ii] = exp2f_hw_(s0[ii] - Mnew); sum_loc += s0[ii];
                    s1[ii] = exp2f_hw_(s1[ii] - Mnew); sum_loc += s1[ii];
                }}
                union {{ float f; u32 u; }} su_, so_; su_.f = sum_loc;
                so_.u = (u32) __builtin_amdgcn_ds_bpermute((int)((lane ^ 16u) * 4u), (int) su_.u);
                S = S * ms_old + sum_loc + so_.f;
                M = Mnew;
                u32 prow_i = q_grp * 16u + q_l;
                {{ f16x16 wp_ = wmma_acc_to_f16x16_(s0, lane); if (half == 0u) lds_store_f16x16_bk32_s_(lds_p, prow_i, 0u, wp_); }}
                {{ f16x16 wp_ = wmma_acc_to_f16x16_(s1, lane); if (half == 0u) lds_store_f16x16_bk32_s_(lds_p, prow_i, 16u, wp_); }}
                if (half == 0u) lds_ms[prow_i] = ms_old;
            }} else {{
{v256_fast}
            }}
            BARRIER();
            if (any_q_active && d_off < dv_) {{
                float ms_old = lds_ms[q_grp * 16u + q_l];
{acc_scale_both}
{pv256_code}
            }}
            BARRIER();
        }}
    }} else {{
        u32 h = 0u, t = 0u;
        if (row_active) {{ h = kh * rk2 + (my_row_id % rk2); t = my_row_id / rk2; }}
        const i32 * rows = kv_rows ? (const i32 *) ((const u8 *) kv_rows + (u64) b * rows_nb1) : 0;
        const u8 * mrow = (row_active && mask)
            ? (mask + (u64) t * m_nb1 + (u64) (h % mask_ne2) * m_nb2 + (u64) (b % mask_ne3) * m_nb3) : 0;
        float slope = 1.0f;
        if (max_bias > 0.0f) {{
            float e = -max_bias / (float) n_head_log2;
            slope = (h < n_head_log2) ? exp2f(e * (float)(h + 1u)) : exp2f(e * 0.5f * (float)(2u * (h - n_head_log2) + 1u));
        }}
        const float sc = (logit_softcap != 0.0f) ? (scale / logit_softcap) : scale;
        for (u32 ktile = col_start; ktile < col_end; ktile += 32u) {{
            const u32 nt = (col_end - ktile > 32u) ? 32u : (col_end - ktile);
            if (mask && !bias) {{
                if (tid == 0u) ((__attribute__((address_space(3))) u32 *)lds_kv)[0] = 0u;
                BARRIER();
                bool live = false;
                if (row_active && d_half == 0u) {{
                    for (u32 ii = 0u; ii < 16u; ++ii) {{
                        u32 key = half + ii * 2u;
                        if (key < nt) {{
                            u32 ic = ktile + key;
                            float mv = (mask_type == 1u) ? fp16_to_f32(*(const u16 *)(mrow + (u64)ic * 2u))
                                                         : *(const float *)(mrow + (u64)ic * 4u);
                            if (mv * slope != neg_inf_f()) {{ live = true; break; }}
                        }}
                    }}
                }}
                if (__builtin_amdgcn_ballot_w32(live) != 0u && lane == 0u) ((__attribute__((address_space(3))) u32 *)lds_kv)[0] = 1u;
                BARRIER();
                u32 any_v = ((__attribute__((address_space(3))) u32 *)lds_kv)[0];
                BARRIER();
                if (any_v == 0u) continue;
            }}
{k256_gen}
            BARRIER();
            f32x8 s0 = {{0,0,0,0,0,0,0,0}}, s1 = {{0,0,0,0,0,0,0,0}};
            if (any_q_active && d_off < dk_) {{
{qk256_code}
            }}
            if (d_half == 1u && row_active) {{
                __attribute__((address_space(3))) f32x4 * sr4 = (__attribute__((address_space(3))) f32x4 *)(lds_sh + (q_grp * 32u + lane) * 16u);
                sr4[0] = (f32x4){{s0[0], s0[1], s0[2], s0[3]}}; sr4[1] = (f32x4){{s0[4], s0[5], s0[6], s0[7]}};
                sr4[2] = (f32x4){{s1[0], s1[1], s1[2], s1[3]}}; sr4[3] = (f32x4){{s1[4], s1[5], s1[6], s1[7]}};
            }}
            BARRIER();
            if (d_half == 0u) {{
                if (row_active && 128u < dk_) {{
                    const __attribute__((address_space(3))) f32x4 * sr4 = (const __attribute__((address_space(3))) f32x4 *)(lds_sh + (q_grp * 32u + lane) * 16u);
                    f32x4 h0 = sr4[0], h1 = sr4[1], h2 = sr4[2], h3 = sr4[3];
                    s0[0]+=h0[0]; s0[1]+=h0[1]; s0[2]+=h0[2]; s0[3]+=h0[3]; s0[4]+=h1[0]; s0[5]+=h1[1]; s0[6]+=h1[2]; s0[7]+=h1[3];
                    s1[0]+=h2[0]; s1[1]+=h2[1]; s1[2]+=h2[2]; s1[3]+=h2[3]; s1[4]+=h3[0]; s1[5]+=h3[1]; s1[6]+=h3[2]; s1[7]+=h3[3];
                }}
                float m_loc = neg_inf_f();
                if (row_active) {{
                    #define APPLY_SCORE256_(SV, KOFF) do {{ \
                        u32 kk_ = (KOFF) + half + ii * 2u; float vv_ = neg_inf_f(); \
                        if (kk_ < nt) {{ \
                            u32 ic_ = ktile + kk_; float mv_ = 0.0f; \
                            if (mrow) mv_ = (mask_type == 1u) ? fp16_to_f32(*(const u16 *)(mrow + (u64)ic_ * 2u)) : *(const float *)(mrow + (u64)ic_ * 4u); \
                            if (bias) {{ const float * br_ = (const float *)((const u8 *)bias + ((u64)b*n_q+t)*bias_nb2 + (u64)h*bias_nb1); const i32 * bn_ = (const i32 *)((const u8 *)bias_idxs + ((u64)b*n_q+t)*bins_nb1); mv_ += br_[bn_[ic_]]; }} \
                            mv_ *= slope; \
                            if (mv_ != neg_inf_f()) {{ i32 ik1_ = rows ? rows[ic_] : (i32) ic_; if (ik1_ >= 0) {{ vv_ = (SV) * sc; if (logit_softcap != 0.0f) vv_ = logit_softcap * tanhf_(vv_); vv_ = (vv_ + mv_) * 1.4426950408889634f; }} }} \
                        }} \
                        (SV) = vv_; m_loc = fmax_hw_(m_loc, vv_); \
                    }} while (0)
                    #pragma unroll
                    for (u32 ii = 0u; ii < 8u; ++ii) {{
                        APPLY_SCORE256_(s0[ii], 0u);
                        APPLY_SCORE256_(s1[ii], 16u);
                    }}
                    #undef APPLY_SCORE256_
                }}
                union {{ float f; u32 u; }} mu_, mo_; mu_.f = m_loc;
                mo_.u = (u32) __builtin_amdgcn_ds_bpermute((int)((lane ^ 16u) * 4u), (int) mu_.u);
                float tile_max = fmax_hw_(m_loc, mo_.f);
                float ms_old = 1.0f;
                if (row_active && tile_max != neg_inf_f()) {{
                    float Mnew = fmax_hw_(M, tile_max);
                    ms_old = (M == neg_inf_f()) ? 0.0f : exp2f_hw_(M - Mnew);
                    float sum_loc = 0.0f;
                    #pragma unroll
                    for (u32 ii = 0u; ii < 8u; ++ii) {{
                        s0[ii] = (s0[ii] == neg_inf_f()) ? 0.0f : exp2f_hw_(s0[ii] - Mnew); sum_loc += s0[ii];
                        s1[ii] = (s1[ii] == neg_inf_f()) ? 0.0f : exp2f_hw_(s1[ii] - Mnew); sum_loc += s1[ii];
                    }}
                    union {{ float f; u32 u; }} su_, so_; su_.f = sum_loc;
                    so_.u = (u32) __builtin_amdgcn_ds_bpermute((int)((lane ^ 16u) * 4u), (int) su_.u);
                    S = S * ms_old + sum_loc + so_.f;
                    M = Mnew;
                }} else {{
                    s0 = (f32x8){{0,0,0,0,0,0,0,0}}; s1 = (f32x8){{0,0,0,0,0,0,0,0}};
                }}
                u32 prow_i = q_grp * 16u + q_l;
                {{ f16x16 wp_ = wmma_acc_to_f16x16_(s0, lane); if (half == 0u) lds_store_f16x16_bk32_s_(lds_p, prow_i, 0u, wp_); }}
                {{ f16x16 wp_ = wmma_acc_to_f16x16_(s1, lane); if (half == 0u) lds_store_f16x16_bk32_s_(lds_p, prow_i, 16u, wp_); }}
                if (half == 0u) lds_ms[prow_i] = ms_old;
            }} else {{
{v256_gen}
            }}
            BARRIER();
            if (any_q_active && d_off < dv_) {{
                float ms_old = lds_ms[q_grp * 16u + q_l];
{acc_scale_both}
{pv256_code}
            }}
            BARRIER();
        }}
    }}
    if (M != neg_inf_f()) M *= 0.6931471805599453f;
    if (write_partials) {{
        if (row_active) {{
            u32 h = kh * rk2 + (my_row_id % rk2);
            u32 t = my_row_id / rk2;
            u64 row_global = ((u64) b * n_h + h) * n_q + t;
            float * pp = (float *) (scratch + ((row_global * split + split_id) * (2u + dv_)) * 4u);
            if (half == 0u && d_half == 0u) {{ pp[0] = M; pp[1] = S; }}
{store_part256}
        }}
    }} else {{
        if (d_half == 0u && half == 0u) {{
            float ms_sk = 1.0f;
            float invS = 0.0f;
            if (row_active) {{
                u32 h = kh * rk2 + (my_row_id % rk2);
                if (sinks) {{
                    float sk = sinks[h];
                    if (sk > M) {{ ms_sk = fast_expf_(M - sk); M = sk; S = S * ms_sk + 1.0f; }}
                    else {{ S += fast_expf_(sk - M); }}
                }}
                invS = (S == 0.0f) ? 0.0f : (ms_sk / S);
            }}
            lds_ms[q_grp * 16u + q_l] = invS;
        }}
        BARRIER();
        if (row_active) {{
            u32 h = kh * rk2 + (my_row_id % rk2);
            u32 t = my_row_id / rk2;
            float invS = lds_ms[q_grp * 16u + q_l];
            float * drow = (float *) (dst + (u64) b * d_nb3 + (u64) t * d_nb2 + (u64) h * d_nb1);
{store_final256}
        }}
    }}
"""
        out.append(emit_kernel(f"k_fa_wmma256_{kvname}", params, body256, "amdgpu_flat_work_group_size(256, 256), amdgpu_waves_per_eu(8, 8)"))

    # --- B. Coalesced GQA Decode Split-K FA (f16, f32, q8_0, q4_0 KV!) ---
    # Uses fast_expf_ + hoisted simple_mask + compact SGPR live set (0 spills!)
    for kvname in ("f16", "f32", "q8_0", "q4_0"):
        if kvname == "f16":
            load_kv8 = """
            float k0=0,k1=0,k2=0,k3=0,k4=0,k5=0,k6=0,k7=0;
            if (d8 + 8u <= dk_ && ((((u64)(kp + (u64)d8 * 2u)) & 15u) == 0u)) {
                u32x4 raw = *(const u32x4 *)(kp + (u64)d8 * 2u);
                k0 = fp16_to_f32((u16)raw[0]); k1 = fp16_to_f32((u16)(raw[0]>>16));
                k2 = fp16_to_f32((u16)raw[1]); k3 = fp16_to_f32((u16)(raw[1]>>16));
                k4 = fp16_to_f32((u16)raw[2]); k5 = fp16_to_f32((u16)(raw[2]>>16));
                k6 = fp16_to_f32((u16)raw[3]); k7 = fp16_to_f32((u16)(raw[3]>>16));
            } else {
                const u16 * k16 = (const u16 *) kp;
                if (d8+0u < dk_) k0 = fp16_to_f32(k16[d8+0u]); if (d8+1u < dk_) k1 = fp16_to_f32(k16[d8+1u]);
                if (d8+2u < dk_) k2 = fp16_to_f32(k16[d8+2u]); if (d8+3u < dk_) k3 = fp16_to_f32(k16[d8+3u]);
                if (d8+4u < dk_) k4 = fp16_to_f32(k16[d8+4u]); if (d8+5u < dk_) k5 = fp16_to_f32(k16[d8+5u]);
                if (d8+6u < dk_) k6 = fp16_to_f32(k16[d8+6u]); if (d8+7u < dk_) k7 = fp16_to_f32(k16[d8+7u]);
            }"""
            load_vv8 = """
            float v0=0,v1=0,v2=0,v3=0,v4=0,v5=0,v6=0,v7=0;
            if (d8 + 8u <= dv_ && ((((u64)(vp + (u64)d8 * 2u)) & 15u) == 0u)) {
                u32x4 raw = *(const u32x4 *)(vp + (u64)d8 * 2u);
                v0 = fp16_to_f32((u16)raw[0]); v1 = fp16_to_f32((u16)(raw[0]>>16));
                v2 = fp16_to_f32((u16)raw[1]); v3 = fp16_to_f32((u16)(raw[1]>>16));
                v4 = fp16_to_f32((u16)raw[2]); v5 = fp16_to_f32((u16)(raw[2]>>16));
                v6 = fp16_to_f32((u16)raw[3]); v7 = fp16_to_f32((u16)(raw[3]>>16));
            } else {
                const u16 * v16 = (const u16 *) vp;
                if (d8+0u < dv_) v0 = fp16_to_f32(v16[d8+0u]); if (d8+1u < dv_) v1 = fp16_to_f32(v16[d8+1u]);
                if (d8+2u < dv_) v2 = fp16_to_f32(v16[d8+2u]); if (d8+3u < dv_) v3 = fp16_to_f32(v16[d8+3u]);
                if (d8+4u < dv_) v4 = fp16_to_f32(v16[d8+4u]); if (d8+5u < dv_) v5 = fp16_to_f32(v16[d8+5u]);
                if (d8+6u < dv_) v6 = fp16_to_f32(v16[d8+6u]); if (d8+7u < dv_) v7 = fp16_to_f32(v16[d8+7u]);
            }"""
        elif kvname == "f32":
            load_kv8 = """
            float k0=0,k1=0,k2=0,k3=0,k4=0,k5=0,k6=0,k7=0;
            const float * kf = (const float *) kp;
            if (d8 + 8u <= dk_ && ((((u64)(kf + d8)) & 15u) == 0u)) {
                f32x4 a_ = *(const f32x4 *)(kf + d8), b_ = *(const f32x4 *)(kf + d8 + 4u);
                k0=a_[0]; k1=a_[1]; k2=a_[2]; k3=a_[3]; k4=b_[0]; k5=b_[1]; k6=b_[2]; k7=b_[3];
            } else {
                if (d8+0u < dk_) k0=kf[d8+0u]; if (d8+1u < dk_) k1=kf[d8+1u];
                if (d8+2u < dk_) k2=kf[d8+2u]; if (d8+3u < dk_) k3=kf[d8+3u];
                if (d8+4u < dk_) k4=kf[d8+4u]; if (d8+5u < dk_) k5=kf[d8+5u];
                if (d8+6u < dk_) k6=kf[d8+6u]; if (d8+7u < dk_) k7=kf[d8+7u];
            }"""
            load_vv8 = """
            float v0=0,v1=0,v2=0,v3=0,v4=0,v5=0,v6=0,v7=0;
            const float * vf = (const float *) vp;
            if (d8 + 8u <= dv_ && ((((u64)(vf + d8)) & 15u) == 0u)) {
                f32x4 a_ = *(const f32x4 *)(vf + d8), b_ = *(const f32x4 *)(vf + d8 + 4u);
                v0=a_[0]; v1=a_[1]; v2=a_[2]; v3=a_[3]; v4=b_[0]; v5=b_[1]; v6=b_[2]; v7=b_[3];
            } else {
                if (d8+0u < dv_) v0=vf[d8+0u]; if (d8+1u < dv_) v1=vf[d8+1u];
                if (d8+2u < dv_) v2=vf[d8+2u]; if (d8+3u < dv_) v3=vf[d8+3u];
                if (d8+4u < dv_) v4=vf[d8+4u]; if (d8+5u < dv_) v5=vf[d8+5u];
                if (d8+6u < dv_) v6=vf[d8+6u]; if (d8+7u < dv_) v7=vf[d8+7u];
            }"""
        elif kvname == "q8_0":
            load_kv8 = """
            float k0=0,k1=0,k2=0,k3=0,k4=0,k5=0,k6=0,k7=0;
            if (d8 < dk_) {
                const u8 * bp = kp + (u64)(d8 >> 5) * 34u;
                float ds = fp16_to_f32(*(const u16_u *)bp);
                u32 off = (d8 & 31u);
                u32 q0 = *(const u32_u *)(bp + 2u + off), q1 = *(const u32_u *)(bp + 6u + off);
                k0=ds*(float)(i8)q0; k1=ds*(float)(i8)(q0>>8); k2=ds*(float)(i8)(q0>>16); k3=ds*(float)(i8)(q0>>24);
                k4=ds*(float)(i8)q1; k5=ds*(float)(i8)(q1>>8); k6=ds*(float)(i8)(q1>>16); k7=ds*(float)(i8)(q1>>24);
            }"""
            load_vv8 = """
            float v0=0,v1=0,v2=0,v3=0,v4=0,v5=0,v6=0,v7=0;
            if (d8 < dv_) {
                const u8 * bp = vp + (u64)(d8 >> 5) * 34u;
                float ds = fp16_to_f32(*(const u16_u *)bp);
                u32 off = (d8 & 31u);
                u32 q0 = *(const u32_u *)(bp + 2u + off), q1 = *(const u32_u *)(bp + 6u + off);
                v0=ds*(float)(i8)q0; v1=ds*(float)(i8)(q0>>8); v2=ds*(float)(i8)(q0>>16); v3=ds*(float)(i8)(q0>>24);
                v4=ds*(float)(i8)q1; v5=ds*(float)(i8)(q1>>8); v6=ds*(float)(i8)(q1>>16); v7=ds*(float)(i8)(q1>>24);
            }"""
        else:  # q4_0
            load_kv8 = """
            float k0=0,k1=0,k2=0,k3=0,k4=0,k5=0,k6=0,k7=0;
            if (d8 < dk_) {
                const u8 * bp = kp + (u64)(d8 >> 5) * 18u;
                float ds = fp16_to_f32(*(const u16_u *)bp);
                u32 sh = (d8 & 16u) ? 4u : 0u;
                u32 off = (d8 & 15u);
                u32 q0 = (*(const u32_u *)(bp + 2u + off)) >> sh;
                u32 q1 = (*(const u32_u *)(bp + 6u + off)) >> sh;
                k0=ds*(float)((i32)(q0&15u)-8); k1=ds*(float)((i32)((q0>>8)&15u)-8);
                k2=ds*(float)((i32)((q0>>16)&15u)-8); k3=ds*(float)((i32)((q0>>24)&15u)-8);
                k4=ds*(float)((i32)(q1&15u)-8); k5=ds*(float)((i32)((q1>>8)&15u)-8);
                k6=ds*(float)((i32)((q1>>16)&15u)-8); k7=ds*(float)((i32)((q1>>24)&15u)-8);
            }"""
            load_vv8 = """
            float v0=0,v1=0,v2=0,v3=0,v4=0,v5=0,v6=0,v7=0;
            if (d8 < dv_) {
                const u8 * bp = vp + (u64)(d8 >> 5) * 18u;
                float ds = fp16_to_f32(*(const u16_u *)bp);
                u32 sh = (d8 & 16u) ? 4u : 0u;
                u32 off = (d8 & 15u);
                u32 q0 = (*(const u32_u *)(bp + 2u + off)) >> sh;
                u32 q1 = (*(const u32_u *)(bp + 6u + off)) >> sh;
                v0=ds*(float)((i32)(q0&15u)-8); v1=ds*(float)((i32)((q0>>8)&15u)-8);
                v2=ds*(float)((i32)((q0>>16)&15u)-8); v3=ds*(float)((i32)((q0>>24)&15u)-8);
                v4=ds*(float)((i32)(q1&15u)-8); v5=ds*(float)((i32)((q1>>8)&15u)-8);
                v6=ds*(float)((i32)((q1>>16)&15u)-8); v7=ds*(float)((i32)((q1>>24)&15u)-8);
            }"""

        body_dec = f"""
    __attribute__((address_space(3), aligned(16))) static float lds_q4[4 * 256];
    __attribute__((address_space(3), aligned(16))) static float lds_merge[4 * 260];
    const u32 tid = LID_X();
    const u32 wid = tid >> 5;
    const u32 lane = tid & 31u;
    const u32 d8 = lane * 8u;
    const u32 wg = WG_X();
    const u32 split_id = wg % split;
    u32 tmp = wg / split;
    const u32 r_tile = tmp % row_tiles;
    tmp /= row_tiles;
    const u32 kh = tmp % k_h;
    const u32 b = tmp / k_h;
    const u32 rk2 = n_h / k_h;
    const u32 kb_ = b / (n_batch / k_b);
    const u32 rows_group = rk2 * n_q;
    const u32 rbase = r_tile * 4u;
    u32 ng = rows_group > rbase ? (rows_group - rbase) : 0u;
    if (ng > 4u) ng = 4u;
    if (ng == 0u) return;

    for (u32 idx = tid; idx < ng * 256u; idx += 128u) {{
        u32 g = idx >> 8;
        u32 d = idx & 255u;
        float qv = 0.0f;
        if (d < dk_) {{
            u32 rid = rbase + g;
            u32 h = kh * rk2 + (rid % rk2);
            u32 t = rid / rk2;
            qv = *(const float *)(q + (u64) t * q_nb1 + (u64) h * q_nb2 + (u64) b * q_nb3 + (u64) d * 4u);
        }}
        lds_q4[idx] = qv;
    }}
    BARRIER();

    const u8 * kbase = k + (u64) kh * k_nb2 + (u64) kb_ * k_nb3;
    const u8 * vbase = v + (u64) kh * v_nb2 + (u64) kb_ * v_nb3;
    const i32 * rows = kv_rows ? (const i32 *) ((const u8 *) kv_rows + (u64) b * rows_nb1) : 0;
    const float sc = (logit_softcap != 0.0f) ? (scale / logit_softcap) : scale;
    const bool simple_mask = (mask != 0) && (bias == 0) && (max_bias == 0.0f) && (mask_ne2 == 1u) && (n_q == 1u);

    float o0[4], o1[4], o2[4], o3[4], o4[4], o5[4], o6[4], o7[4];
    float M[4], S[4];
    #pragma unroll
    for (u32 g = 0u; g < 4u; ++g) {{
        o0[g]=o1[g]=o2[g]=o3[g]=o4[g]=o5[g]=o6[g]=o7[g]=0.0f;
        M[g] = neg_inf_f(); S[g] = 0.0f;
    }}

    const u32 col_start = split_id * chunk_cols;
    u32 col_end = col_start + chunk_cols;
    if (col_end > n_cols) col_end = n_cols;

    for (u32 ic = col_start + wid; ic < col_end; ic += 4u) {{
        float mvs[4];
        bool any_live = false;
        if (simple_mask) {{
            const u8 * sm_row = mask + (u64)(b % mask_ne3) * m_nb3;
            float mv = (mask_type == 1u) ? fp16_to_f32(*(const u16 *)(sm_row + (u64)ic * 2u))
                                         : *(const float *)(sm_row + (u64)ic * 4u);
            if (mv == neg_inf_f()) continue;
            mvs[0] = mvs[1] = mvs[2] = mvs[3] = mv;
            any_live = true;
        }} else if (!mask && !bias) {{
            mvs[0] = mvs[1] = mvs[2] = mvs[3] = 0.0f;
            any_live = true;
        }} else {{
            #pragma unroll
            for (u32 g = 0u; g < 4u; ++g) {{
                mvs[g] = neg_inf_f();
                if (g < ng) {{
                    u32 rid = rbase + g;
                    u32 h = kh * rk2 + (rid % rk2);
                    u32 t = rid / rk2;
                    float mv = 0.0f;
                    if (mask) {{
                        const u8 * mr = mask + (u64) t * m_nb1 + (u64)(h % mask_ne2) * m_nb2 + (u64)(b % mask_ne3) * m_nb3;
                        mv = (mask_type == 1u) ? fp16_to_f32(*(const u16 *)(mr + (u64)ic * 2u))
                                               : *(const float *)(mr + (u64)ic * 4u);
                    }}
                    if (bias) {{
                        const float * br = (const float *)((const u8 *)bias + ((u64)b * n_q + t) * bias_nb2 + (u64)h * bias_nb1);
                        const i32 * bn = (const i32 *)((const u8 *)bias_idxs + ((u64)b * n_q + t) * bins_nb1);
                        mv += br[bn[ic]];
                    }}
                    if (max_bias > 0.0f) {{
                        float e = -max_bias / (float) n_head_log2;
                        float sl = (h < n_head_log2) ? exp2f(e * (float)(h + 1u)) : exp2f(e * 0.5f * (float)(2u*(h - n_head_log2) + 1u));
                        mv *= sl;
                    }}
                    mvs[g] = mv;
                    if (mv != neg_inf_f()) any_live = true;
                }}
            }}
        }}
        if (!any_live) continue;
        i32 ik1 = rows ? rows[ic] : (i32) ic;
        if (ik1 < 0) continue;
        const u8 * kp = kbase + (u64)(u32)ik1 * k_nb1;
        const u8 * vp = vbase + (u64)(u32)ik1 * v_nb1;
{load_kv8}
{load_vv8}
        float p0 = lds_q4[d8+0u]*k0 + lds_q4[d8+1u]*k1 + lds_q4[d8+2u]*k2 + lds_q4[d8+3u]*k3 + lds_q4[d8+4u]*k4 + lds_q4[d8+5u]*k5 + lds_q4[d8+6u]*k6 + lds_q4[d8+7u]*k7;
        float p1 = (ng > 1u) ? (lds_q4[256u+d8+0u]*k0 + lds_q4[256u+d8+1u]*k1 + lds_q4[256u+d8+2u]*k2 + lds_q4[256u+d8+3u]*k3 + lds_q4[256u+d8+4u]*k4 + lds_q4[256u+d8+5u]*k5 + lds_q4[256u+d8+6u]*k6 + lds_q4[256u+d8+7u]*k7) : 0.0f;
        float p2 = (ng > 2u) ? (lds_q4[512u+d8+0u]*k0 + lds_q4[512u+d8+1u]*k1 + lds_q4[512u+d8+2u]*k2 + lds_q4[512u+d8+3u]*k3 + lds_q4[512u+d8+4u]*k4 + lds_q4[512u+d8+5u]*k5 + lds_q4[512u+d8+6u]*k6 + lds_q4[512u+d8+7u]*k7) : 0.0f;
        float p3 = (ng > 3u) ? (lds_q4[768u+d8+0u]*k0 + lds_q4[768u+d8+1u]*k1 + lds_q4[768u+d8+2u]*k2 + lds_q4[768u+d8+3u]*k3 + lds_q4[768u+d8+4u]*k4 + lds_q4[768u+d8+5u]*k5 + lds_q4[768u+d8+6u]*k6 + lds_q4[768u+d8+7u]*k7) : 0.0f;
        float d0, d1, d2, d3;
        warp_sum4_(&d0, &d1, &d2, &d3, p0, p1, p2, p3, lane);
        float ds[4] = {{d0, d1, d2, d3}};
        #pragma unroll
        for (u32 g = 0u; g < 4u; ++g) {{
            if (g < ng && mvs[g] != neg_inf_f()) {{
                float s = ds[g] * sc;
                if (logit_softcap != 0.0f) s = logit_softcap * tanhf_(s);
                s += mvs[g];
                float ms = 1.0f, vs = 1.0f;
                if (s > M[g]) {{ ms = (M[g] == neg_inf_f()) ? 0.0f : fast_expf_(M[g] - s); M[g] = s; }}
                else {{ vs = fast_expf_(s - M[g]); }}
                S[g] = S[g] * ms + vs;
                o0[g] = o0[g] * ms + vs * v0; o1[g] = o1[g] * ms + vs * v1;
                o2[g] = o2[g] * ms + vs * v2; o3[g] = o3[g] * ms + vs * v3;
                o4[g] = o4[g] * ms + vs * v4; o5[g] = o5[g] * ms + vs * v5;
                o6[g] = o6[g] * ms + vs * v6; o7[g] = o7[g] * ms + vs * v7;
            }}
        }}
    }}

    for (u32 g = 0u; g < ng; ++g) {{
        __attribute__((address_space(3))) float * mw = lds_merge + wid * 260u;
        if (lane == 0u) {{ mw[0] = M[g]; mw[1] = S[g]; }}
        if (d8+0u < dv_) mw[2u+d8+0u] = o0[g]; if (d8+1u < dv_) mw[2u+d8+1u] = o1[g];
        if (d8+2u < dv_) mw[2u+d8+2u] = o2[g]; if (d8+3u < dv_) mw[2u+d8+3u] = o3[g];
        if (d8+4u < dv_) mw[2u+d8+4u] = o4[g]; if (d8+5u < dv_) mw[2u+d8+5u] = o5[g];
        if (d8+6u < dv_) mw[2u+d8+6u] = o6[g]; if (d8+7u < dv_) mw[2u+d8+7u] = o7[g];
        BARRIER();
        if (wid == 0u) {{
            float m0 = lds_merge[0],    s0 = lds_merge[1];
            float m1 = lds_merge[260],  s1 = lds_merge[261];
            float m2 = lds_merge[520],  s2 = lds_merge[521];
            float m3 = lds_merge[780],  s3 = lds_merge[781];
            float Mf = neg_inf_f();
            if (s0 != 0.0f && m0 > Mf) Mf = m0;
            if (s1 != 0.0f && m1 > Mf) Mf = m1;
            if (s2 != 0.0f && m2 > Mf) Mf = m2;
            if (s3 != 0.0f && m3 > Mf) Mf = m3;
            float w0 = (s0 == 0.0f) ? 0.0f : fast_expf_(m0 - Mf);
            float w1 = (s1 == 0.0f) ? 0.0f : fast_expf_(m1 - Mf);
            float w2 = (s2 == 0.0f) ? 0.0f : fast_expf_(m2 - Mf);
            float w3 = (s3 == 0.0f) ? 0.0f : fast_expf_(m3 - Mf);
            float Sf = s0 * w0 + s1 * w1 + s2 * w2 + s3 * w3;
            u32 rid = rbase + g;
            u32 h = kh * rk2 + (rid % rk2);
            u32 t = rid / rk2;
            if (write_partials) {{
                u64 row_global = ((u64) b * n_h + h) * n_q + t;
                u64 poff = (row_global * split + split_id) * (2u + dv_);
                float * pp = (float *) (scratch + poff * 4u);
                if (lane == 0u) {{ pp[0] = Mf; pp[1] = Sf; }}
                for (u32 j = 0u; j < 8u; ++j) {{
                    u32 d = d8 + j;
                    if (d < dv_) pp[2u + d] = lds_merge[2u+d]*w0 + lds_merge[262u+d]*w1 + lds_merge[522u+d]*w2 + lds_merge[782u+d]*w3;
                }}
            }} else {{
                float s_scale = 1.0f;
                if (sinks) {{
                    float sk = sinks[h];
                    if (sk > Mf) {{ s_scale = fast_expf_(Mf - sk); Sf = Sf * s_scale + 1.0f; }}
                    else {{ Sf += fast_expf_(sk - Mf); }}
                }}
                float invS = (Sf == 0.0f) ? 0.0f : (s_scale / Sf);
                float * drow = (float *) (dst + (u64) b * d_nb3 + (u64) t * d_nb2 + (u64) h * d_nb1);
                for (u32 j = 0u; j < 8u; ++j) {{
                    u32 d = d8 + j;
                    if (d < dv_) drow[d] = (lds_merge[2u+d]*w0 + lds_merge[262u+d]*w1 + lds_merge[522u+d]*w2 + lds_merge[782u+d]*w3) * invS;
                }}
            }}
        }}
        BARRIER();
    }}
"""
        out.append(emit_kernel(f"k_fa_decode_{kvname}", params, body_dec))

        # --- Fast 8-head GQA FA decode for D <= 128 (d4=lane*4, zero-conflict LDS Q, 0 spills, 0 priv!) ---
        if kvname == "f16":
            lk4 = """
            float k0=0,k1=0,k2=0,k3=0;
            if (d4 + 4u <= dk_ && ((((u64)(kp + (u64)d4 * 2u)) & 7u) == 0u)) {
                u32x2 r_ = *(const u32x2 *)(kp + (u64)d4 * 2u);
                k0 = fp16_to_f32((u16)r_[0]); k1 = fp16_to_f32((u16)(r_[0]>>16));
                k2 = fp16_to_f32((u16)r_[1]); k3 = fp16_to_f32((u16)(r_[1]>>16));
            } else {
                const u16 * k16 = (const u16 *) kp;
                if (d4+0u < dk_) k0 = fp16_to_f32(k16[d4+0u]); if (d4+1u < dk_) k1 = fp16_to_f32(k16[d4+1u]);
                if (d4+2u < dk_) k2 = fp16_to_f32(k16[d4+2u]); if (d4+3u < dk_) k3 = fp16_to_f32(k16[d4+3u]);
            }"""
            lv4 = """
            float v0=0,v1=0,v2=0,v3=0;
            if (d4 + 4u <= dv_ && ((((u64)(vp + (u64)d4 * 2u)) & 7u) == 0u)) {
                u32x2 r_ = *(const u32x2 *)(vp + (u64)d4 * 2u);
                v0 = fp16_to_f32((u16)r_[0]); v1 = fp16_to_f32((u16)(r_[0]>>16));
                v2 = fp16_to_f32((u16)r_[1]); v3 = fp16_to_f32((u16)(r_[1]>>16));
            } else {
                const u16 * v16 = (const u16 *) vp;
                if (d4+0u < dv_) v0 = fp16_to_f32(v16[d4+0u]); if (d4+1u < dv_) v1 = fp16_to_f32(v16[d4+1u]);
                if (d4+2u < dv_) v2 = fp16_to_f32(v16[d4+2u]); if (d4+3u < dv_) v3 = fp16_to_f32(v16[d4+3u]);
            }"""
        elif kvname == "f32":
            lk4 = """
            float k0=0,k1=0,k2=0,k3=0;
            const float * kf = (const float *) kp;
            if (d4 + 4u <= dk_ && ((((u64)(kf + d4)) & 15u) == 0u)) {
                f32x4 r_ = *(const f32x4 *)(kf + d4);
                k0=r_[0]; k1=r_[1]; k2=r_[2]; k3=r_[3];
            } else {
                if (d4+0u < dk_) k0=kf[d4+0u]; if (d4+1u < dk_) k1=kf[d4+1u];
                if (d4+2u < dk_) k2=kf[d4+2u]; if (d4+3u < dk_) k3=kf[d4+3u];
            }"""
            lv4 = """
            float v0=0,v1=0,v2=0,v3=0;
            const float * vf = (const float *) vp;
            if (d4 + 4u <= dv_ && ((((u64)(vf + d4)) & 15u) == 0u)) {
                f32x4 r_ = *(const f32x4 *)(vf + d4);
                v0=r_[0]; v1=r_[1]; v2=r_[2]; v3=r_[3];
            } else {
                if (d4+0u < dv_) v0=vf[d4+0u]; if (d4+1u < dv_) v1=vf[d4+1u];
                if (d4+2u < dv_) v2=vf[d4+2u]; if (d4+3u < dv_) v3=vf[d4+3u];
            }"""
        elif kvname == "q8_0":
            lk4 = """
            float k0=0,k1=0,k2=0,k3=0;
            if (d4 < dk_) {
                const u8 * bp = kp + (u64)(d4 >> 5) * 34u;
                float ds = fp16_to_f32(*(const u16_u *)bp);
                u32 q0 = *(const u32_u *)(bp + 2u + (d4 & 31u));
                k0=ds*(float)(i8)q0; k1=ds*(float)(i8)(q0>>8); k2=ds*(float)(i8)(q0>>16); k3=ds*(float)(i8)(q0>>24);
            }"""
            lv4 = """
            float v0=0,v1=0,v2=0,v3=0;
            if (d4 < dv_) {
                const u8 * bp = vp + (u64)(d4 >> 5) * 34u;
                float ds = fp16_to_f32(*(const u16_u *)bp);
                u32 q0 = *(const u32_u *)(bp + 2u + (d4 & 31u));
                v0=ds*(float)(i8)q0; v1=ds*(float)(i8)(q0>>8); v2=ds*(float)(i8)(q0>>16); v3=ds*(float)(i8)(q0>>24);
            }"""
        else:  # q4_0
            lk4 = """
            float k0=0,k1=0,k2=0,k3=0;
            if (d4 < dk_) {
                const u8 * bp = kp + (u64)(d4 >> 5) * 18u;
                float ds = fp16_to_f32(*(const u16_u *)bp);
                u32 sh = (d4 & 16u) ? 4u : 0u;
                u32 q0 = (*(const u32_u *)(bp + 2u + (d4 & 15u))) >> sh;
                k0=ds*(float)((i32)(q0&15u)-8); k1=ds*(float)((i32)((q0>>8)&15u)-8);
                k2=ds*(float)((i32)((q0>>16)&15u)-8); k3=ds*(float)((i32)((q0>>24)&15u)-8);
            }"""
            lv4 = """
            float v0=0,v1=0,v2=0,v3=0;
            if (d4 < dv_) {
                const u8 * bp = vp + (u64)(d4 >> 5) * 18u;
                float ds = fp16_to_f32(*(const u16_u *)bp);
                u32 sh = (d4 & 16u) ? 4u : 0u;
                u32 q0 = (*(const u32_u *)(bp + 2u + (d4 & 15u))) >> sh;
                v0=ds*(float)((i32)(q0&15u)-8); v1=ds*(float)((i32)((q0>>8)&15u)-8);
                v2=ds*(float)((i32)((q0>>16)&15u)-8); v3=ds*(float)((i32)((q0>>24)&15u)-8);
            }"""

        body_dec128 = f"""
    __attribute__((address_space(3), aligned(16))) static float lds_q8[8 * 128];
    __attribute__((address_space(3), aligned(16))) static float lds_merge[4 * 132];
    const u32 tid = LID_X();
    const u32 wid = tid >> 5;
    const u32 lane = tid & 31u;
    const u32 d4 = lane * 4u;
    const u32 wg = WG_X();
    const u32 split_id = wg % split;
    u32 tmp = wg / split;
    const u32 r_tile = tmp % row_tiles;
    tmp /= row_tiles;
    const u32 kh = tmp % k_h;
    const u32 b = tmp / k_h;
    const u32 rk2 = n_h / k_h;
    const u32 kb_ = b / (n_batch / k_b);
    const u32 rows_group = rk2 * n_q;
    const u32 rbase = r_tile * 8u;
    u32 ng = rows_group > rbase ? (rows_group - rbase) : 0u;
    if (ng > 8u) ng = 8u;
    if (ng == 0u) return;

    // Store Q transposed by (j*32 + lane) -> ZERO bank conflicts, 0 VGPRs for Q!
    for (u32 idx = tid; idx < ng * 128u; idx += 128u) {{
        u32 g = idx >> 7;
        u32 d = idx & 127u;
        float qv = 0.0f;
        if (d < dk_) {{
            u32 rid = rbase + g;
            u32 h = kh * rk2 + (rid % rk2);
            u32 t = rid / rk2;
            qv = *(const float *)(q + (u64)t * q_nb1 + (u64)h * q_nb2 + (u64)b * q_nb3 + (u64)d * 4u);
        }}
        u32 ll = d >> 2;
        u32 jj = d & 3u;
        lds_q8[g * 128u + jj * 32u + ll] = qv;
    }}
    BARRIER();

    const u8 * kbase = k + (u64) kh * k_nb2 + (u64) kb_ * k_nb3;
    const u8 * vbase = v + (u64) kh * v_nb2 + (u64) kb_ * v_nb3;
    const i32 * rows = kv_rows ? (const i32 *) ((const u8 *) kv_rows + (u64) b * rows_nb1) : 0;
    const float sc = (logit_softcap != 0.0f) ? (scale / logit_softcap) : scale;
    const bool no_mb = (mask == 0) && (bias == 0);
    const bool simple_mask = (mask != 0) && (bias == 0) && (max_bias == 0.0f) && (mask_ne2 == 1u) && (n_q == 1u);

    float o0[8], o1[8], o2[8], o3[8];
    float M[8], S[8];
    #pragma unroll
    for (u32 g = 0u; g < 8u; ++g) {{
        o0[g]=o1[g]=o2[g]=o3[g]=0.0f;
        M[g] = neg_inf_f(); S[g] = 0.0f;
    }}

    const u32 col_start = split_id * chunk_cols;
    u32 col_end = col_start + chunk_cols;
    if (col_end > n_cols) col_end = n_cols;

    if ((no_mb || simple_mask) && logit_softcap == 0.0f && !rows) {{
        const u8 * sm_row = simple_mask ? (mask + (u64)(b % mask_ne3) * m_nb3) : 0;
        for (u32 ic = col_start + wid; ic < col_end; ic += 4u) {{
            float cmv = 0.0f;
            if (sm_row) {{
                cmv = (mask_type == 1u) ? fp16_to_f32(*(const u16 *)(sm_row + (u64)ic * 2u))
                                        : *(const float *)(sm_row + (u64)ic * 4u);
                if (cmv == neg_inf_f()) continue;
            }}
            const u8 * kp = kbase + (u64)ic * k_nb1;
            const u8 * vp = vbase + (u64)ic * v_nb1;
{lk4}
{lv4}
            #define QDOT128F(G) (lds_q8[(G)*128u+0u+lane]*k0 + lds_q8[(G)*128u+32u+lane]*k1 + lds_q8[(G)*128u+64u+lane]*k2 + lds_q8[(G)*128u+96u+lane]*k3)
            float d0, d1, d2, d3, d4_s=0.0f, d5=0.0f, d6=0.0f, d7=0.0f;
            warp_sum4_(&d0, &d1, &d2, &d3,
                       QDOT128F(0u), (ng > 1u) ? QDOT128F(1u) : 0.0f,
                       (ng > 2u) ? QDOT128F(2u) : 0.0f, (ng > 3u) ? QDOT128F(3u) : 0.0f, lane);
            if (ng > 4u) {{
                warp_sum4_(&d4_s, &d5, &d6, &d7,
                           QDOT128F(4u), (ng > 5u) ? QDOT128F(5u) : 0.0f,
                           (ng > 6u) ? QDOT128F(6u) : 0.0f, (ng > 7u) ? QDOT128F(7u) : 0.0f, lane);
            }}
            #undef QDOT128F
            #define UPD128F(G, DVAL) do {{ \
                if ((G) < ng) {{ \
                    float s_ = (DVAL) * sc + cmv; \
                    float ms_ = 1.0f, vs_ = 1.0f; \
                    if (s_ > M[G]) {{ ms_ = (M[G] == neg_inf_f()) ? 0.0f : fast_expf_(M[G] - s_); M[G] = s_; }} \
                    else {{ vs_ = fast_expf_(s_ - M[G]); }} \
                    S[G] = S[G] * ms_ + vs_; \
                    o0[G] = o0[G] * ms_ + vs_ * v0; o1[G] = o1[G] * ms_ + vs_ * v1; \
                    o2[G] = o2[G] * ms_ + vs_ * v2; o3[G] = o3[G] * ms_ + vs_ * v3; \
                }} \
            }} while (0)
            UPD128F(0u, d0); UPD128F(1u, d1); UPD128F(2u, d2); UPD128F(3u, d3);
            if (ng > 4u) {{ UPD128F(4u, d4_s); UPD128F(5u, d5); UPD128F(6u, d6); UPD128F(7u, d7); }}
            #undef UPD128F
        }}
    }} else {{
    for (u32 ic = col_start + wid; ic < col_end; ic += 4u) {{
        i32 ik1 = rows ? rows[ic] : (i32) ic;
        if (ik1 < 0) continue;
        const u8 * kp = kbase + (u64)(u32)ik1 * k_nb1;
        const u8 * vp = vbase + (u64)(u32)ik1 * v_nb1;
{lk4}
{lv4}
        #define QDOT128(G) (lds_q8[(G)*128u+0u+lane]*k0 + lds_q8[(G)*128u+32u+lane]*k1 + lds_q8[(G)*128u+64u+lane]*k2 + lds_q8[(G)*128u+96u+lane]*k3)
        float darr[8];
        warp_sum4_(&darr[0], &darr[1], &darr[2], &darr[3],
                   QDOT128(0u), (ng > 1u) ? QDOT128(1u) : 0.0f,
                   (ng > 2u) ? QDOT128(2u) : 0.0f, (ng > 3u) ? QDOT128(3u) : 0.0f, lane);
        if (ng > 4u) {{
            warp_sum4_(&darr[4], &darr[5], &darr[6], &darr[7],
                       QDOT128(4u), (ng > 5u) ? QDOT128(5u) : 0.0f,
                       (ng > 6u) ? QDOT128(6u) : 0.0f, (ng > 7u) ? QDOT128(7u) : 0.0f, lane);
        }}
        #undef QDOT128
        for (u32 g = 0u; g < ng; ++g) {{
            u32 rid_ = rbase + g;
            u32 h_ = kh * rk2 + (rid_ % rk2);
            u32 t_ = rid_ / rk2;
            float mv_ = 0.0f;
            if (mask) {{
                const u8 * mr_ = mask + (u64)t_ * m_nb1 + (u64)(h_ % mask_ne2) * m_nb2 + (u64)(b % mask_ne3) * m_nb3;
                mv_ = (mask_type == 1u) ? fp16_to_f32(*(const u16 *)(mr_ + (u64)ic * 2u)) : *(const float *)(mr_ + (u64)ic * 4u);
            }}
            if (bias) {{
                const float * br_ = (const float *)((const u8 *)bias + ((u64)b * n_q + t_) * bias_nb2 + (u64)h_ * bias_nb1);
                const i32 * bn_ = (const i32 *)((const u8 *)bias_idxs + ((u64)b * n_q + t_) * bins_nb1);
                mv_ += br_[bn_[ic]];
            }}
            if (max_bias > 0.0f) {{
                float e_ = -max_bias / (float)n_head_log2;
                float sl_ = (h_ < n_head_log2) ? exp2f(e_ * (float)(h_ + 1u)) : exp2f(e_ * 0.5f * (float)(2u*(h_ - n_head_log2) + 1u));
                mv_ *= sl_;
            }}
            if (mv_ != neg_inf_f()) {{
                float s_ = darr[g] * sc;
                if (logit_softcap != 0.0f) s_ = logit_softcap * tanhf_(s_);
                s_ += mv_;
                float ms_ = 1.0f, vs_ = 1.0f;
                if (s_ > M[g]) {{ ms_ = (M[g] == neg_inf_f()) ? 0.0f : fast_expf_(M[g] - s_); M[g] = s_; }}
                else {{ vs_ = fast_expf_(s_ - M[g]); }}
                S[g] = S[g] * ms_ + vs_;
                o0[g] = o0[g] * ms_ + vs_ * v0; o1[g] = o1[g] * ms_ + vs_ * v1;
                o2[g] = o2[g] * ms_ + vs_ * v2; o3[g] = o3[g] * ms_ + vs_ * v3;
            }}
        }}
    }}
    }}

    #pragma unroll
    for (u32 g = 0u; g < 8u; ++g) {{
        if (g >= ng) break;
        __attribute__((address_space(3))) float * mw = lds_merge + wid * 132u;
        if (lane == 0u) {{ mw[0] = M[g]; mw[1] = S[g]; }}
        if (d4+0u < dv_) mw[2u+d4+0u] = o0[g]; if (d4+1u < dv_) mw[2u+d4+1u] = o1[g];
        if (d4+2u < dv_) mw[2u+d4+2u] = o2[g]; if (d4+3u < dv_) mw[2u+d4+3u] = o3[g];
        BARRIER();
        if (wid == 0u) {{
            float m0 = lds_merge[0],    s0 = lds_merge[1];
            float m1 = lds_merge[132],  s1 = lds_merge[133];
            float m2 = lds_merge[264],  s2 = lds_merge[265];
            float m3 = lds_merge[396],  s3 = lds_merge[397];
            float Mf = neg_inf_f();
            if (s0 != 0.0f && m0 > Mf) Mf = m0;
            if (s1 != 0.0f && m1 > Mf) Mf = m1;
            if (s2 != 0.0f && m2 > Mf) Mf = m2;
            if (s3 != 0.0f && m3 > Mf) Mf = m3;
            float w0 = (s0 == 0.0f) ? 0.0f : fast_expf_(m0 - Mf);
            float w1 = (s1 == 0.0f) ? 0.0f : fast_expf_(m1 - Mf);
            float w2 = (s2 == 0.0f) ? 0.0f : fast_expf_(m2 - Mf);
            float w3 = (s3 == 0.0f) ? 0.0f : fast_expf_(m3 - Mf);
            float Sf = s0 * w0 + s1 * w1 + s2 * w2 + s3 * w3;
            u32 rid = rbase + g;
            u32 h = kh * rk2 + (rid % rk2);
            u32 t = rid / rk2;
            if (write_partials) {{
                u64 row_global = ((u64) b * n_h + h) * n_q + t;
                u64 poff = (row_global * split + split_id) * (2u + dv_);
                float * pp = (float *) (scratch + poff * 4u);
                if (lane == 0u) {{ pp[0] = Mf; pp[1] = Sf; }}
                for (u32 j = 0u; j < 4u; ++j) {{
                    u32 d = d4 + j;
                    if (d < dv_) pp[2u + d] = lds_merge[2u+d]*w0 + lds_merge[134u+d]*w1 + lds_merge[266u+d]*w2 + lds_merge[398u+d]*w3;
                }}
            }} else {{
                float s_scale = 1.0f;
                if (sinks) {{
                    float sk = sinks[h];
                    if (sk > Mf) {{ s_scale = fast_expf_(Mf - sk); Sf = Sf * s_scale + 1.0f; }}
                    else {{ Sf += fast_expf_(sk - Mf); }}
                }}
                float invS = (Sf == 0.0f) ? 0.0f : (s_scale / Sf);
                float * drow = (float *) (dst + (u64) b * d_nb3 + (u64) t * d_nb2 + (u64) h * d_nb1);
                for (u32 j = 0u; j < 4u; ++j) {{
                    u32 d = d4 + j;
                    if (d < dv_) drow[d] = (lds_merge[2u+d]*w0 + lds_merge[134u+d]*w1 + lds_merge[266u+d]*w2 + lds_merge[398u+d]*w3) * invS;
                }}
            }}
        }}
        BARRIER();
    }}
"""
        out.append(emit_kernel(f"k_fa_decode128_{kvname}", params, body_dec128))

        # --- Fast 8-head GQA FA decode for D=129..256 (zero-conflict LDS Q, 0 spills, 0 priv!) ---
        body_dec256 = f"""
    __attribute__((address_space(3), aligned(16))) static float lds_q8[8 * 256];
    __attribute__((address_space(3), aligned(16))) static float lds_merge[4 * 260];
    const u32 tid = LID_X();
    const u32 wid = tid >> 5;
    const u32 lane = tid & 31u;
    const u32 d8 = lane * 8u;
    const u32 wg = WG_X();
    const u32 split_id = wg % split;
    u32 tmp = wg / split;
    const u32 r_tile = tmp % row_tiles;
    tmp /= row_tiles;
    const u32 kh = tmp % k_h;
    const u32 b = tmp / k_h;
    const u32 rk2 = n_h / k_h;
    const u32 kb_ = b / (n_batch / k_b);
    const u32 rows_group = rk2 * n_q;
    const u32 rbase = r_tile * 8u;
    u32 ng = rows_group > rbase ? (rows_group - rbase) : 0u;
    if (ng > 8u) ng = 8u;
    if (ng == 0u) return;

    for (u32 idx = tid; idx < ng * 256u; idx += 128u) {{
        u32 g = idx >> 8;
        u32 d = idx & 255u;
        float qv = 0.0f;
        if (d < dk_) {{
            u32 rid = rbase + g;
            u32 h = kh * rk2 + (rid % rk2);
            u32 t = rid / rk2;
            qv = *(const float *)(q + (u64)t * q_nb1 + (u64)h * q_nb2 + (u64)b * q_nb3 + (u64)d * 4u);
        }}
        u32 ll = d >> 3;
        u32 jj = d & 7u;
        lds_q8[g * 256u + jj * 32u + ll] = qv;
    }}
    BARRIER();

    const u8 * kbase = k + (u64) kh * k_nb2 + (u64) kb_ * k_nb3;
    const u8 * vbase = v + (u64) kh * v_nb2 + (u64) kb_ * v_nb3;
    const i32 * rows = kv_rows ? (const i32 *) ((const u8 *) kv_rows + (u64) b * rows_nb1) : 0;
    const float sc = (logit_softcap != 0.0f) ? (scale / logit_softcap) : scale;
    const bool no_mb = (mask == 0) && (bias == 0);
    const bool simple_mask = (mask != 0) && (bias == 0) && (max_bias == 0.0f) && (mask_ne2 == 1u) && (n_q == 1u);

    float o0[8], o1[8], o2[8], o3[8], o4[8], o5[8], o6[8], o7[8];
    float M[8], S[8];
    #pragma unroll
    for (u32 g = 0u; g < 8u; ++g) {{
        o0[g]=o1[g]=o2[g]=o3[g]=o4[g]=o5[g]=o6[g]=o7[g]=0.0f;
        M[g] = neg_inf_f(); S[g] = 0.0f;
    }}

    const u32 col_start = split_id * chunk_cols;
    u32 col_end = col_start + chunk_cols;
    if (col_end > n_cols) col_end = n_cols;

    if ((no_mb || simple_mask) && logit_softcap == 0.0f && !rows) {{
        const u8 * sm_row = simple_mask ? (mask + (u64)(b % mask_ne3) * m_nb3) : 0;
        for (u32 ic = col_start + wid; ic < col_end; ic += 4u) {{
            float cmv = 0.0f;
            if (sm_row) {{
                cmv = (mask_type == 1u) ? fp16_to_f32(*(const u16 *)(sm_row + (u64)ic * 2u))
                                        : *(const float *)(sm_row + (u64)ic * 4u);
                if (cmv == neg_inf_f()) continue;
            }}
            const u8 * kp = kbase + (u64)ic * k_nb1;
            const u8 * vp = vbase + (u64)ic * v_nb1;
{load_kv8}
{load_vv8}
            #define QDOT256F(G) (lds_q8[(G)*256u+0u+lane]*k0 + lds_q8[(G)*256u+32u+lane]*k1 + lds_q8[(G)*256u+64u+lane]*k2 + lds_q8[(G)*256u+96u+lane]*k3 + lds_q8[(G)*256u+128u+lane]*k4 + lds_q8[(G)*256u+160u+lane]*k5 + lds_q8[(G)*256u+192u+lane]*k6 + lds_q8[(G)*256u+224u+lane]*k7)
            float d0, d1, d2, d3, d4_s=0.0f, d5=0.0f, d6=0.0f, d7=0.0f;
            warp_sum4_(&d0, &d1, &d2, &d3,
                       QDOT256F(0u), (ng > 1u) ? QDOT256F(1u) : 0.0f,
                       (ng > 2u) ? QDOT256F(2u) : 0.0f, (ng > 3u) ? QDOT256F(3u) : 0.0f, lane);
            if (ng > 4u) {{
                warp_sum4_(&d4_s, &d5, &d6, &d7,
                           QDOT256F(4u), (ng > 5u) ? QDOT256F(5u) : 0.0f,
                           (ng > 6u) ? QDOT256F(6u) : 0.0f, (ng > 7u) ? QDOT256F(7u) : 0.0f, lane);
            }}
            #undef QDOT256F
            #define UPD256F(G, DVAL) do {{ \
                if ((G) < ng) {{ \
                    float s_ = (DVAL) * sc + cmv; \
                    float ms_ = 1.0f, vs_ = 1.0f; \
                    if (s_ > M[G]) {{ ms_ = (M[G] == neg_inf_f()) ? 0.0f : fast_expf_(M[G] - s_); M[G] = s_; }} \
                    else {{ vs_ = fast_expf_(s_ - M[G]); }} \
                    S[G] = S[G] * ms_ + vs_; \
                    o0[G] = o0[G] * ms_ + vs_ * v0; o1[G] = o1[G] * ms_ + vs_ * v1; \
                    o2[G] = o2[G] * ms_ + vs_ * v2; o3[G] = o3[G] * ms_ + vs_ * v3; \
                    o4[G] = o4[G] * ms_ + vs_ * v4; o5[G] = o5[G] * ms_ + vs_ * v5; \
                    o6[G] = o6[G] * ms_ + vs_ * v6; o7[G] = o7[G] * ms_ + vs_ * v7; \
                }} \
            }} while (0)
            UPD256F(0u, d0); UPD256F(1u, d1); UPD256F(2u, d2); UPD256F(3u, d3);
            if (ng > 4u) {{ UPD256F(4u, d4_s); UPD256F(5u, d5); UPD256F(6u, d6); UPD256F(7u, d7); }}
            #undef UPD256F
        }}
    }} else {{
    for (u32 ic = col_start + wid; ic < col_end; ic += 4u) {{
        i32 ik1 = rows ? rows[ic] : (i32) ic;
        if (ik1 < 0) continue;
        const u8 * kp = kbase + (u64)(u32)ik1 * k_nb1;
        const u8 * vp = vbase + (u64)(u32)ik1 * v_nb1;
{load_kv8}
{load_vv8}
        #define QDOT256(G) (lds_q8[(G)*256u+0u+lane]*k0 + lds_q8[(G)*256u+32u+lane]*k1 + lds_q8[(G)*256u+64u+lane]*k2 + lds_q8[(G)*256u+96u+lane]*k3 + lds_q8[(G)*256u+128u+lane]*k4 + lds_q8[(G)*256u+160u+lane]*k5 + lds_q8[(G)*256u+192u+lane]*k6 + lds_q8[(G)*256u+224u+lane]*k7)
        float darr[8];
        warp_sum4_(&darr[0], &darr[1], &darr[2], &darr[3],
                   QDOT256(0u), (ng > 1u) ? QDOT256(1u) : 0.0f,
                   (ng > 2u) ? QDOT256(2u) : 0.0f, (ng > 3u) ? QDOT256(3u) : 0.0f, lane);
        if (ng > 4u) {{
            warp_sum4_(&darr[4], &darr[5], &darr[6], &darr[7],
                       QDOT256(4u), (ng > 5u) ? QDOT256(5u) : 0.0f,
                       (ng > 6u) ? QDOT256(6u) : 0.0f, (ng > 7u) ? QDOT256(7u) : 0.0f, lane);
        }}
        #undef QDOT256
        for (u32 g = 0u; g < ng; ++g) {{
            u32 rid_ = rbase + g;
            u32 h_ = kh * rk2 + (rid_ % rk2);
            u32 t_ = rid_ / rk2;
            float mv_ = 0.0f;
            if (mask) {{
                const u8 * mr_ = mask + (u64)t_ * m_nb1 + (u64)(h_ % mask_ne2) * m_nb2 + (u64)(b % mask_ne3) * m_nb3;
                mv_ = (mask_type == 1u) ? fp16_to_f32(*(const u16 *)(mr_ + (u64)ic * 2u)) : *(const float *)(mr_ + (u64)ic * 4u);
            }}
            if (bias) {{
                const float * br_ = (const float *)((const u8 *)bias + ((u64)b * n_q + t_) * bias_nb2 + (u64)h_ * bias_nb1);
                const i32 * bn_ = (const i32 *)((const u8 *)bias_idxs + ((u64)b * n_q + t_) * bins_nb1);
                mv_ += br_[bn_[ic]];
            }}
            if (max_bias > 0.0f) {{
                float e_ = -max_bias / (float)n_head_log2;
                float sl_ = (h_ < n_head_log2) ? exp2f(e_ * (float)(h_ + 1u)) : exp2f(e_ * 0.5f * (float)(2u*(h_ - n_head_log2) + 1u));
                mv_ *= sl_;
            }}
            if (mv_ != neg_inf_f()) {{
                float s_ = darr[g] * sc;
                if (logit_softcap != 0.0f) s_ = logit_softcap * tanhf_(s_);
                s_ += mv_;
                float ms_ = 1.0f, vs_ = 1.0f;
                if (s_ > M[g]) {{ ms_ = (M[g] == neg_inf_f()) ? 0.0f : fast_expf_(M[g] - s_); M[g] = s_; }}
                else {{ vs_ = fast_expf_(s_ - M[g]); }}
                S[g] = S[g] * ms_ + vs_;
                o0[g] = o0[g] * ms_ + vs_ * v0; o1[g] = o1[g] * ms_ + vs_ * v1;
                o2[g] = o2[g] * ms_ + vs_ * v2; o3[g] = o3[g] * ms_ + vs_ * v3;
                o4[g] = o4[g] * ms_ + vs_ * v4; o5[g] = o5[g] * ms_ + vs_ * v5;
                o6[g] = o6[g] * ms_ + vs_ * v6; o7[g] = o7[g] * ms_ + vs_ * v7;
            }}
        }}
    }}
    }}

    #pragma unroll
    for (u32 g = 0u; g < 8u; ++g) {{
        if (g >= ng) break;
        __attribute__((address_space(3))) float * mw = lds_merge + wid * 260u;
        if (lane == 0u) {{ mw[0] = M[g]; mw[1] = S[g]; }}
        if (d8+0u < dv_) mw[2u+d8+0u] = o0[g]; if (d8+1u < dv_) mw[2u+d8+1u] = o1[g];
        if (d8+2u < dv_) mw[2u+d8+2u] = o2[g]; if (d8+3u < dv_) mw[2u+d8+3u] = o3[g];
        if (d8+4u < dv_) mw[2u+d8+4u] = o4[g]; if (d8+5u < dv_) mw[2u+d8+5u] = o5[g];
        if (d8+6u < dv_) mw[2u+d8+6u] = o6[g]; if (d8+7u < dv_) mw[2u+d8+7u] = o7[g];
        BARRIER();
        if (wid == 0u) {{
            float m0 = lds_merge[0],    s0 = lds_merge[1];
            float m1 = lds_merge[260],  s1 = lds_merge[261];
            float m2 = lds_merge[520],  s2 = lds_merge[521];
            float m3 = lds_merge[780],  s3 = lds_merge[781];
            float Mf = neg_inf_f();
            if (s0 != 0.0f && m0 > Mf) Mf = m0;
            if (s1 != 0.0f && m1 > Mf) Mf = m1;
            if (s2 != 0.0f && m2 > Mf) Mf = m2;
            if (s3 != 0.0f && m3 > Mf) Mf = m3;
            float w0 = (s0 == 0.0f) ? 0.0f : fast_expf_(m0 - Mf);
            float w1 = (s1 == 0.0f) ? 0.0f : fast_expf_(m1 - Mf);
            float w2 = (s2 == 0.0f) ? 0.0f : fast_expf_(m2 - Mf);
            float w3 = (s3 == 0.0f) ? 0.0f : fast_expf_(m3 - Mf);
            float Sf = s0 * w0 + s1 * w1 + s2 * w2 + s3 * w3;
            u32 rid = rbase + g;
            u32 h = kh * rk2 + (rid % rk2);
            u32 t = rid / rk2;
            if (write_partials) {{
                u64 row_global = ((u64) b * n_h + h) * n_q + t;
                u64 poff = (row_global * split + split_id) * (2u + dv_);
                float * pp = (float *) (scratch + poff * 4u);
                if (lane == 0u) {{ pp[0] = Mf; pp[1] = Sf; }}
                for (u32 j = 0u; j < 8u; ++j) {{
                    u32 d = d8 + j;
                    if (d < dv_) pp[2u + d] = lds_merge[2u+d]*w0 + lds_merge[262u+d]*w1 + lds_merge[522u+d]*w2 + lds_merge[782u+d]*w3;
                }}
            }} else {{
                float s_scale = 1.0f;
                if (sinks) {{
                    float sk = sinks[h];
                    if (sk > Mf) {{ s_scale = fast_expf_(Mf - sk); Sf = Sf * s_scale + 1.0f; }}
                    else {{ Sf += fast_expf_(sk - Mf); }}
                }}
                float invS = (Sf == 0.0f) ? 0.0f : (s_scale / Sf);
                float * drow = (float *) (dst + (u64) b * d_nb3 + (u64) t * d_nb2 + (u64) h * d_nb1);
                for (u32 j = 0u; j < 8u; ++j) {{
                    u32 d = d8 + j;
                    if (d < dv_) drow[d] = (lds_merge[2u+d]*w0 + lds_merge[262u+d]*w1 + lds_merge[522u+d]*w2 + lds_merge[782u+d]*w3) * invS;
                }}
            }}
        }}
        BARRIER();
    }}
"""
        out.append(emit_kernel(f"k_fa_decode256_{kvname}", params, body_dec256))
    # Ultra-lean low-VGPR (<=68 VGPRs, 0 SGPR spills, 3 waves/SIMD!) br=4 F16 Decode FA for dk/dv <= 256!
    out.append(emit_kernel("k_fa_decode256_g4_f16", params, r"""
    __attribute__((address_space(3), aligned(16))) static float lds_merge[4 * 260];
    __attribute__((address_space(3))) float * lds_q4 = lds_merge;
    const u32 tid  = LID_X();
    const u32 wid  = tid >> 5;
    const u32 lane = tid & 31u;
    const u32 wg   = WG_X();
    const u32 split_id = wg % split;
    u32 tmp = wg / split;
    const u32 r_tile = tmp % row_tiles;
    tmp /= row_tiles;
    const u32 kh = tmp % k_h;
    const u32 b  = tmp / k_h;
    const u32 rk2 = n_h / k_h;
    const u32 kb_ = b / (n_batch / k_b);
    const u32 rbase = r_tile * 4u;
    const u32 ng = (rbase + 4u <= rk2) ? 4u : (rk2 - rbase);

    const u32 d8 = lane * 8u;
    if (wid < ng) {
        u32 h = kh * rk2 + rbase + wid;
        const float * qp = (const float *)(q + (u64) h * q_nb2 + (u64) b * q_nb3);
        #pragma unroll
        for (u32 j = 0u; j < 8u; ++j) {
            u32 d = d8 + j;
            lds_q4[wid * 256u + j * 32u + lane] = (d < dk_) ? qp[d] : 0.0f;
        }
    }
    BARRIER();

    const u8 * kbase = k + (u64) kh * k_nb2 + (u64) kb_ * k_nb3;
    const u8 * vbase = v + (u64) kh * v_nb2 + (u64) kb_ * v_nb3;
    const u8 * sm_row = mask ? (mask + (u64)(b % mask_ne3) * m_nb3) : 0;
    const i32 * rows = kv_rows ? (const i32 *)((const u8 *)kv_rows + (u64)b * rows_nb1) : 0;

    float o0[4] = {0,0,0,0}, o1[4] = {0,0,0,0}, o2[4] = {0,0,0,0}, o3[4] = {0,0,0,0};
    float o4[4] = {0,0,0,0}, o5[4] = {0,0,0,0}, o6[4] = {0,0,0,0}, o7[4] = {0,0,0,0};
    float M[4]  = {neg_inf_f(), neg_inf_f(), neg_inf_f(), neg_inf_f()};
    float S[4]  = {0,0,0,0};

    const u32 col_start = split_id * chunk_cols;
    u32 col_end = col_start + chunk_cols;
    if (col_end > n_cols) col_end = n_cols;

    for (u32 ic = col_start + wid; ic < col_end; ic += 4u) {
        i32 ik1 = rows ? rows[ic] : (i32) ic;
        if (ik1 < 0) continue;
        float cmv = 0.0f;
        if (sm_row) {
            cmv = (mask_type == 1u) ? fp16_to_f32(*(const u16 *)(sm_row + (u64)ic * 2u))
                                    : *(const float *)(sm_row + (u64)ic * 4u);
            if (cmv == neg_inf_f()) continue;
        }
        const u8 * kp = kbase + (u64)(u32)ik1 * k_nb1;
        const u8 * vp = vbase + (u64)(u32)ik1 * v_nb1;
        float k0=0,k1=0,k2=0,k3=0,k4=0,k5=0,k6=0,k7=0;
        if (d8 + 8u <= dk_ && ((((u64)(kp + (u64)d8 * 2u)) & 15u) == 0u)) {
            u32x4 raw = *(const u32x4 *)(kp + (u64)d8 * 2u);
            k0 = fp16_to_f32((u16)raw[0]); k1 = fp16_to_f32((u16)(raw[0]>>16));
            k2 = fp16_to_f32((u16)raw[1]); k3 = fp16_to_f32((u16)(raw[1]>>16));
            k4 = fp16_to_f32((u16)raw[2]); k5 = fp16_to_f32((u16)(raw[2]>>16));
            k6 = fp16_to_f32((u16)raw[3]); k7 = fp16_to_f32((u16)(raw[3]>>16));
        } else {
            const u16 * k16 = (const u16 *) kp;
            if (d8+0u < dk_) k0 = fp16_to_f32(k16[d8+0u]); if (d8+1u < dk_) k1 = fp16_to_f32(k16[d8+1u]);
            if (d8+2u < dk_) k2 = fp16_to_f32(k16[d8+2u]); if (d8+3u < dk_) k3 = fp16_to_f32(k16[d8+3u]);
            if (d8+4u < dk_) k4 = fp16_to_f32(k16[d8+4u]); if (d8+5u < dk_) k5 = fp16_to_f32(k16[d8+5u]);
            if (d8+6u < dk_) k6 = fp16_to_f32(k16[d8+6u]); if (d8+7u < dk_) k7 = fp16_to_f32(k16[d8+7u]);
        }
        float v0=0,v1=0,v2=0,v3=0,v4=0,v5=0,v6=0,v7=0;
        if (d8 + 8u <= dv_ && ((((u64)(vp + (u64)d8 * 2u)) & 15u) == 0u)) {
            u32x4 raw = *(const u32x4 *)(vp + (u64)d8 * 2u);
            v0 = fp16_to_f32((u16)raw[0]); v1 = fp16_to_f32((u16)(raw[0]>>16));
            v2 = fp16_to_f32((u16)raw[1]); v3 = fp16_to_f32((u16)(raw[1]>>16));
            v4 = fp16_to_f32((u16)raw[2]); v5 = fp16_to_f32((u16)(raw[2]>>16));
            v6 = fp16_to_f32((u16)raw[3]); v7 = fp16_to_f32((u16)(raw[3]>>16));
        } else {
            const u16 * v16 = (const u16 *) vp;
            if (d8+0u < dv_) v0 = fp16_to_f32(v16[d8+0u]); if (d8+1u < dv_) v1 = fp16_to_f32(v16[d8+1u]);
            if (d8+2u < dv_) v2 = fp16_to_f32(v16[d8+2u]); if (d8+3u < dv_) v3 = fp16_to_f32(v16[d8+3u]);
            if (d8+4u < dv_) v4 = fp16_to_f32(v16[d8+4u]); if (d8+5u < dv_) v5 = fp16_to_f32(v16[d8+5u]);
            if (d8+6u < dv_) v6 = fp16_to_f32(v16[d8+6u]); if (d8+7u < dv_) v7 = fp16_to_f32(v16[d8+7u]);
        }
        #define QDOTG4_(G) (lds_q4[(G)*256u+0u+lane]*k0 + lds_q4[(G)*256u+32u+lane]*k1 + lds_q4[(G)*256u+64u+lane]*k2 + lds_q4[(G)*256u+96u+lane]*k3 + lds_q4[(G)*256u+128u+lane]*k4 + lds_q4[(G)*256u+160u+lane]*k5 + lds_q4[(G)*256u+192u+lane]*k6 + lds_q4[(G)*256u+224u+lane]*k7)
        float d0, d1, d2, d3;
        warp_sum4_(&d0, &d1, &d2, &d3,
                   QDOTG4_(0u), (ng > 1u) ? QDOTG4_(1u) : 0.0f,
                   (ng > 2u) ? QDOTG4_(2u) : 0.0f, (ng > 3u) ? QDOTG4_(3u) : 0.0f, lane);
        #undef QDOTG4_
        #define UPDG4_(G, DVAL) do { \
            if ((G) < ng) { \
                float s_ = (DVAL) * scale + cmv; \
                float ms_ = 1.0f, vs_ = 1.0f; \
                if (s_ > M[G]) { ms_ = (M[G] == neg_inf_f()) ? 0.0f : fast_expf_(M[G] - s_); M[G] = s_; } \
                else { vs_ = fast_expf_(s_ - M[G]); } \
                S[G] = S[G] * ms_ + vs_; \
                o0[G] = o0[G] * ms_ + vs_ * v0; o1[G] = o1[G] * ms_ + vs_ * v1; \
                o2[G] = o2[G] * ms_ + vs_ * v2; o3[G] = o3[G] * ms_ + vs_ * v3; \
                o4[G] = o4[G] * ms_ + vs_ * v4; o5[G] = o5[G] * ms_ + vs_ * v5; \
                o6[G] = o6[G] * ms_ + vs_ * v6; o7[G] = o7[G] * ms_ + vs_ * v7; \
            } \
        } while (0)
        UPDG4_(0u, d0); UPDG4_(1u, d1); UPDG4_(2u, d2); UPDG4_(3u, d3);
        #undef UPDG4_
    }
    BARRIER();

    #pragma unroll
    for (u32 g = 0u; g < 4u; ++g) {
        if (g >= ng) break;
        __attribute__((address_space(3))) float * mw = lds_merge + wid * 260u;
        if (lane == 0u) { mw[0] = M[g]; mw[1] = S[g]; }
        if (d8+0u < dv_) mw[2u+d8+0u] = o0[g]; if (d8+1u < dv_) mw[2u+d8+1u] = o1[g];
        if (d8+2u < dv_) mw[2u+d8+2u] = o2[g]; if (d8+3u < dv_) mw[2u+d8+3u] = o3[g];
        if (d8+4u < dv_) mw[2u+d8+4u] = o4[g]; if (d8+5u < dv_) mw[2u+d8+5u] = o5[g];
        if (d8+6u < dv_) mw[2u+d8+6u] = o6[g]; if (d8+7u < dv_) mw[2u+d8+7u] = o7[g];
        BARRIER();
        if (wid == 0u) {
            float m0 = lds_merge[0],   s0 = lds_merge[1];
            float m1 = lds_merge[260], s1 = lds_merge[261];
            float m2 = lds_merge[520], s2 = lds_merge[521];
            float m3 = lds_merge[780], s3 = lds_merge[781];
            float Mf = neg_inf_f();
            if (s0 != 0.0f && m0 > Mf) Mf = m0;
            if (s1 != 0.0f && m1 > Mf) Mf = m1;
            if (s2 != 0.0f && m2 > Mf) Mf = m2;
            if (s3 != 0.0f && m3 > Mf) Mf = m3;
            float w0 = (s0 == 0.0f) ? 0.0f : fast_expf_(m0 - Mf);
            float w1 = (s1 == 0.0f) ? 0.0f : fast_expf_(m1 - Mf);
            float w2 = (s2 == 0.0f) ? 0.0f : fast_expf_(m2 - Mf);
            float w3 = (s3 == 0.0f) ? 0.0f : fast_expf_(m3 - Mf);
            float Sf = s0 * w0 + s1 * w1 + s2 * w2 + s3 * w3;
            u32 h = kh * rk2 + rbase + g;
            if (write_partials) {
                u64 row_global = (u64) b * n_h + h;
                u64 poff = (row_global * split + split_id) * (2u + dv_);
                float * pp = (float *) (scratch + poff * 4u);
                if (lane == 0u) { pp[0] = Mf; pp[1] = Sf; }
                for (u32 j = 0u; j < 8u; ++j) {
                    u32 d = d8 + j;
                    if (d < dv_) pp[2u + d] = lds_merge[2u+d]*w0 + lds_merge[262u+d]*w1 + lds_merge[522u+d]*w2 + lds_merge[782u+d]*w3;
                }
            } else {
                float s_scale = 1.0f;
                if (sinks) {
                    float sk = sinks[h];
                    if (sk > Mf) { s_scale = fast_expf_(Mf - sk); Sf = Sf * s_scale + 1.0f; }
                    else { Sf += fast_expf_(sk - Mf); }
                }
                float invS = (Sf == 0.0f) ? 0.0f : (s_scale / Sf);
                float * drow = (float *) (dst + (u64) b * d_nb3 + (u64) h * d_nb1);
                for (u32 j = 0u; j < 8u; ++j) {
                    u32 d = d8 + j;
                    if (d < dv_) drow[d] = (lds_merge[2u+d]*w0 + lds_merge[262u+d]*w1 + lds_merge[522u+d]*w2 + lds_merge[782u+d]*w3) * invS;
                }
            }
        }
        BARRIER();
    }
"""))

    # --- C. Strix Halo gfx1151 Lean Warp-Private WMMA GQA Decode FA (f16, q8_0, q4_0 KV!) ---
    #  - Fast decode scope: !bias && max_bias==0 && logit_softcap==0 && (!mask || mask_ne2==1)
    #  - Batched coalesced block loads + zero ternary overhead + tree v_max3_f32!
    #  - 20 KB LDS -> 3 WGs/CU = 12 waves/CU! ZERO VGPR spills! ZERO SGPR spills!
    def emit_dec_k_stage(kvname, d_off_expr, low_reg=False):
        if kvname == "q4_0":
            if low_reg:
                return f"""
        {{
            u32 t_in_8 = lane >> 2;
            u32 blk = lane & 3u;
            u32 blk_abs = ({d_off_expr} >> 5) + blk;
            u32 d_abs = {d_off_expr} + blk * 32u;
            for (u32 rep = 0u; rep < 2u; ++rep) {{
                u32 tk = rep * 8u + t_in_8;
                i32 ik = (tk < nt && d_abs < dk_) ? (rows ? rows[ktile + tk] : (i32)(ktile + tk)) : -1;
                if (ik >= 0) {{
                    const u8 * bp = kbase + (u64)(u32)ik * k_nb1 + (u64)blk_abs * 18u;
                    union {{ u16 u; f16 f; }} cu; cu.u = *(const u16_u *)bp; f16x2 d2 = {{cu.f, cu.f}};
                    u32 a0 = *(const u32_u *)(bp + 2u), a1 = *(const u32_u *)(bp + 6u);
                    u32x2 lo0 = pack_q4_lo_(a0, d2), lo1 = pack_q4_lo_(a1, d2);
                    *(__attribute__((address_space(3))) u32x4 *)(lds_w + tk * 128u + ((blk * 4u + 0u) ^ tk) * 8u) = (u32x4){{lo0[0], lo0[1], lo1[0], lo1[1]}};
                    u32x2 hi0 = pack_q4_hi_(a0, d2), hi1 = pack_q4_hi_(a1, d2);
                    *(__attribute__((address_space(3))) u32x4 *)(lds_w + tk * 128u + ((blk * 4u + 2u) ^ tk) * 8u) = (u32x4){{hi0[0], hi0[1], hi1[0], hi1[1]}};
                    u32 a2 = *(const u32_u *)(bp + 10u), a3 = *(const u32_u *)(bp + 14u);
                    u32x2 lo2 = pack_q4_lo_(a2, d2), lo3 = pack_q4_lo_(a3, d2);
                    *(__attribute__((address_space(3))) u32x4 *)(lds_w + tk * 128u + ((blk * 4u + 1u) ^ tk) * 8u) = (u32x4){{lo2[0], lo2[1], lo3[0], lo3[1]}};
                    u32x2 hi2 = pack_q4_hi_(a2, d2), hi3 = pack_q4_hi_(a3, d2);
                    *(__attribute__((address_space(3))) u32x4 *)(lds_w + tk * 128u + ((blk * 4u + 3u) ^ tk) * 8u) = (u32x4){{hi2[0], hi2[1], hi3[0], hi3[1]}};
                }} else {{
                    for (u32 c = 0u; c < 4u; ++c)
                        *(__attribute__((address_space(3))) u32x4 *)(lds_w + tk * 128u + ((blk * 4u + c) ^ tk) * 8u) = (u32x4){{0,0,0,0}};
                }}
            }}
        }}"""
            return f"""
        {{
            u32 t_in_8 = lane >> 2;
            u32 blk = lane & 3u;
            u32 blk_abs = ({d_off_expr} >> 5) + blk;
            u32 d_abs = {d_off_expr} + blk * 32u;
            if (nt == 16u && !rows && d_abs < dk_) {{
                const u8 * bp0 = kbase + (u64)(ktile + t_in_8) * k_nb1 + (u64)blk_abs * 18u;
                const u8 * bp1 = kbase + (u64)(ktile + 8u + t_in_8) * k_nb1 + (u64)blk_abs * 18u;
                u16 du0 = *(const u16_u *)bp0;
                u32 a0 = *(const u32_u *)(bp0 + 2u), a1 = *(const u32_u *)(bp0 + 6u);
                u32 a2 = *(const u32_u *)(bp0 + 10u), a3 = *(const u32_u *)(bp0 + 14u);
                u16 du1 = *(const u16_u *)bp1;
                u32 b0 = *(const u32_u *)(bp1 + 2u), b1 = *(const u32_u *)(bp1 + 6u);
                u32 b2 = *(const u32_u *)(bp1 + 10u), b3 = *(const u32_u *)(bp1 + 14u);
                union {{ u16 u; f16 f; }} c0; c0.u = du0; f16x2 d2_0 = {{c0.f, c0.f}};
                u32x2 lo0 = pack_q4_lo_(a0, d2_0), lo1 = pack_q4_lo_(a1, d2_0);
                u32x2 lo2 = pack_q4_lo_(a2, d2_0), lo3 = pack_q4_lo_(a3, d2_0);
                u32x2 hi0 = pack_q4_hi_(a0, d2_0), hi1 = pack_q4_hi_(a1, d2_0);
                u32x2 hi2 = pack_q4_hi_(a2, d2_0), hi3 = pack_q4_hi_(a3, d2_0);
                *(__attribute__((address_space(3))) u32x4 *)(lds_w + t_in_8 * 128u + ((blk * 4u + 0u) ^ t_in_8) * 8u) = (u32x4){{lo0[0], lo0[1], lo1[0], lo1[1]}};
                *(__attribute__((address_space(3))) u32x4 *)(lds_w + t_in_8 * 128u + ((blk * 4u + 1u) ^ t_in_8) * 8u) = (u32x4){{lo2[0], lo2[1], lo3[0], lo3[1]}};
                *(__attribute__((address_space(3))) u32x4 *)(lds_w + t_in_8 * 128u + ((blk * 4u + 2u) ^ t_in_8) * 8u) = (u32x4){{hi0[0], hi0[1], hi1[0], hi1[1]}};
                *(__attribute__((address_space(3))) u32x4 *)(lds_w + t_in_8 * 128u + ((blk * 4u + 3u) ^ t_in_8) * 8u) = (u32x4){{hi2[0], hi2[1], hi3[0], hi3[1]}};
                union {{ u16 u; f16 f; }} c1; c1.u = du1; f16x2 d2_1 = {{c1.f, c1.f}};
                u32 t1 = 8u + t_in_8;
                lo0 = pack_q4_lo_(b0, d2_1); lo1 = pack_q4_lo_(b1, d2_1);
                lo2 = pack_q4_lo_(b2, d2_1); lo3 = pack_q4_lo_(b3, d2_1);
                hi0 = pack_q4_hi_(b0, d2_1); hi1 = pack_q4_hi_(b1, d2_1);
                hi2 = pack_q4_hi_(b2, d2_1); hi3 = pack_q4_hi_(b3, d2_1);
                *(__attribute__((address_space(3))) u32x4 *)(lds_w + t1 * 128u + ((blk * 4u + 0u) ^ t1) * 8u) = (u32x4){{lo0[0], lo0[1], lo1[0], lo1[1]}};
                *(__attribute__((address_space(3))) u32x4 *)(lds_w + t1 * 128u + ((blk * 4u + 1u) ^ t1) * 8u) = (u32x4){{lo2[0], lo2[1], lo3[0], lo3[1]}};
                *(__attribute__((address_space(3))) u32x4 *)(lds_w + t1 * 128u + ((blk * 4u + 2u) ^ t1) * 8u) = (u32x4){{hi0[0], hi0[1], hi1[0], hi1[1]}};
                *(__attribute__((address_space(3))) u32x4 *)(lds_w + t1 * 128u + ((blk * 4u + 3u) ^ t1) * 8u) = (u32x4){{hi2[0], hi2[1], hi3[0], hi3[1]}};
            }} else {{
                for (u32 rep = 0u; rep < 2u; ++rep) {{
                    u32 tk = rep * 8u + t_in_8;
                    u32x4 v0 = {{0,0,0,0}}, v1 = {{0,0,0,0}}, v2 = {{0,0,0,0}}, v3 = {{0,0,0,0}};
                    if (tk < nt && d_abs < dk_) {{
                        i32 ik = rows ? rows[ktile + tk] : (i32)(ktile + tk);
                        if (ik >= 0) {{
                            const u8 * bp = kbase + (u64)(u32)ik * k_nb1 + (u64)blk_abs * 18u;
                            union {{ u16 u; f16 f; }} cu; cu.u = *(const u16_u *)bp; f16x2 d2 = {{cu.f, cu.f}};
                            u32 a0 = *(const u32_u *)(bp + 2u), a1 = *(const u32_u *)(bp + 6u);
                            u32 a2 = *(const u32_u *)(bp + 10u), a3 = *(const u32_u *)(bp + 14u);
                            u32x2 lo0 = pack_q4_lo_(a0, d2), lo1 = pack_q4_lo_(a1, d2);
                            u32x2 lo2 = pack_q4_lo_(a2, d2), lo3 = pack_q4_lo_(a3, d2);
                            u32x2 hi0 = pack_q4_hi_(a0, d2), hi1 = pack_q4_hi_(a1, d2);
                            u32x2 hi2 = pack_q4_hi_(a2, d2), hi3 = pack_q4_hi_(a3, d2);
                            v0 = (u32x4){{lo0[0], lo0[1], lo1[0], lo1[1]}};
                            v1 = (u32x4){{lo2[0], lo2[1], lo3[0], lo3[1]}};
                            v2 = (u32x4){{hi0[0], hi0[1], hi1[0], hi1[1]}};
                            v3 = (u32x4){{hi2[0], hi2[1], hi3[0], hi3[1]}};
                        }}
                    }}
                    *(__attribute__((address_space(3))) u32x4 *)(lds_w + tk * 128u + ((blk * 4u + 0u) ^ tk) * 8u) = v0;
                    *(__attribute__((address_space(3))) u32x4 *)(lds_w + tk * 128u + ((blk * 4u + 1u) ^ tk) * 8u) = v1;
                    *(__attribute__((address_space(3))) u32x4 *)(lds_w + tk * 128u + ((blk * 4u + 2u) ^ tk) * 8u) = v2;
                    *(__attribute__((address_space(3))) u32x4 *)(lds_w + tk * 128u + ((blk * 4u + 3u) ^ tk) * 8u) = v3;
                }}
            }}
        }}"""
        elif kvname == "q8_0":
            if low_reg:
                return f"""
        {{
            u32 t_in_8 = lane >> 2;
            u32 blk = lane & 3u;
            u32 blk_abs = ({d_off_expr} >> 5) + blk;
            u32 d_abs = {d_off_expr} + blk * 32u;
            for (u32 rep = 0u; rep < 2u; ++rep) {{
                u32 tk = rep * 8u + t_in_8;
                i32 ik = (tk < nt && d_abs < dk_) ? (rows ? rows[ktile + tk] : (i32)(ktile + tk)) : -1;
                if (ik >= 0) {{
                    const u8 * bp = kbase + (u64)(u32)ik * k_nb1 + (u64)blk_abs * 34u;
                    union {{ u16 u; f16 f; }} cu; cu.u = *(const u16_u *)bp; f16x2 d2 = {{cu.f, cu.f}};
                    for (u32 c = 0u; c < 4u; ++c) {{
                        u32 a0 = *(const u32_u *)(bp + 2u + c * 8u);
                        u32 a1 = *(const u32_u *)(bp + 6u + c * 8u);
                        u32x2 p0 = pack_q8_(a0, d2), p1 = pack_q8_(a1, d2);
                        *(__attribute__((address_space(3))) u32x4 *)(lds_w + tk * 128u + ((blk * 4u + c) ^ tk) * 8u) = (u32x4){{p0[0], p0[1], p1[0], p1[1]}};
                    }}
                }} else {{
                    for (u32 c = 0u; c < 4u; ++c)
                        *(__attribute__((address_space(3))) u32x4 *)(lds_w + tk * 128u + ((blk * 4u + c) ^ tk) * 8u) = (u32x4){{0,0,0,0}};
                }}
            }}
        }}"""
            return f"""
        {{
            u32 t_in_8 = lane >> 2;
            u32 blk = lane & 3u;
            u32 blk_abs = ({d_off_expr} >> 5) + blk;
            u32 d_abs = {d_off_expr} + blk * 32u;
            if (nt == 16u && !rows && d_abs < dk_) {{
                #pragma unroll
                for (u32 rep = 0u; rep < 2u; ++rep) {{
                    u32 tk = rep * 8u + t_in_8;
                    const u8 * bp = kbase + (u64)(ktile + tk) * k_nb1 + (u64)blk_abs * 34u;
                    u16 du = *(const u16_u *)bp;
                    u32 a0 = *(const u32_u *)(bp + 2u),  a1 = *(const u32_u *)(bp + 6u);
                    u32 a2 = *(const u32_u *)(bp + 10u), a3 = *(const u32_u *)(bp + 14u);
                    u32 a4 = *(const u32_u *)(bp + 18u), a5 = *(const u32_u *)(bp + 22u);
                    u32 a6 = *(const u32_u *)(bp + 26u), a7 = *(const u32_u *)(bp + 30u);
                    union {{ u16 u; f16 f; }} cu; cu.u = du; f16x2 d2 = {{cu.f, cu.f}};
                    u32x2 p0 = pack_q8_(a0, d2), p1 = pack_q8_(a1, d2);
                    *(__attribute__((address_space(3))) u32x4 *)(lds_w + tk * 128u + ((blk * 4u + 0u) ^ tk) * 8u) = (u32x4){{p0[0], p0[1], p1[0], p1[1]}};
                    p0 = pack_q8_(a2, d2); p1 = pack_q8_(a3, d2);
                    *(__attribute__((address_space(3))) u32x4 *)(lds_w + tk * 128u + ((blk * 4u + 1u) ^ tk) * 8u) = (u32x4){{p0[0], p0[1], p1[0], p1[1]}};
                    p0 = pack_q8_(a4, d2); p1 = pack_q8_(a5, d2);
                    *(__attribute__((address_space(3))) u32x4 *)(lds_w + tk * 128u + ((blk * 4u + 2u) ^ tk) * 8u) = (u32x4){{p0[0], p0[1], p1[0], p1[1]}};
                    p0 = pack_q8_(a6, d2); p1 = pack_q8_(a7, d2);
                    *(__attribute__((address_space(3))) u32x4 *)(lds_w + tk * 128u + ((blk * 4u + 3u) ^ tk) * 8u) = (u32x4){{p0[0], p0[1], p1[0], p1[1]}};
                }}
            }} else {{
                for (u32 rep = 0u; rep < 2u; ++rep) {{
                    u32 tk = rep * 8u + t_in_8;
                    i32 ik = (tk < nt && d_abs < dk_) ? (rows ? rows[ktile + tk] : (i32)(ktile + tk)) : -1;
                    if (ik >= 0) {{
                        const u8 * bp = kbase + (u64)(u32)ik * k_nb1 + (u64)blk_abs * 34u;
                        union {{ u16 u; f16 f; }} cu; cu.u = *(const u16_u *)bp; f16x2 d2 = {{cu.f, cu.f}};
                        for (u32 c = 0u; c < 4u; ++c) {{
                            u32 a0 = *(const u32_u *)(bp + 2u + c * 8u);
                            u32 a1 = *(const u32_u *)(bp + 6u + c * 8u);
                            u32x2 p0 = pack_q8_(a0, d2), p1 = pack_q8_(a1, d2);
                            *(__attribute__((address_space(3))) u32x4 *)(lds_w + tk * 128u + ((blk * 4u + c) ^ tk) * 8u) = (u32x4){{p0[0], p0[1], p1[0], p1[1]}};
                        }}
                    }} else {{
                        for (u32 c = 0u; c < 4u; ++c)
                            *(__attribute__((address_space(3))) u32x4 *)(lds_w + tk * 128u + ((blk * 4u + c) ^ tk) * 8u) = (u32x4){{0,0,0,0}};
                    }}
                }}
            }}
        }}"""
        else:  # f16
            return f"""
        {{
            u32 t_in_2 = lane >> 4;
            u32 g8 = lane & 15u;
            u32 d_abs = {d_off_expr} + g8 * 8u;
            if (nt == 16u && !rows && ({d_off_expr} + 128u <= dk_) && (k_nb1 & 15u) == 0u && (((u64)kbase & 15u) == 0u)) {{
                #pragma unroll
                for (u32 rep = 0u; rep < 8u; ++rep) {{
                    u32 tk = rep * 2u + t_in_2;
                    *(__attribute__((address_space(3))) u32x4 *)(lds_w + tk * 128u + (g8 ^ tk) * 8u) =
                        *(const u32x4 *)(kbase + (u64)(ktile + tk) * k_nb1 + (u64)d_abs * 2u);
                }}
            }} else {{
                for (u32 rep = 0u; rep < 8u; ++rep) {{
                    u32 tk = rep * 2u + t_in_2;
                    __attribute__((address_space(3))) f16 * dk_p = lds_w + tk * 128u + (g8 ^ tk) * 8u;
                    if (tk < nt && d_abs < dk_) {{
                        i32 ik = rows ? rows[ktile + tk] : (i32)(ktile + tk);
                        if (ik >= 0) {{
                            const u8 * kp = kbase + (u64)(u32)ik * k_nb1;
                            if (d_abs + 8u <= dk_ && ((((u64)(kp + (u64)d_abs * 2u)) & 15u) == 0u)) {{
                                *(__attribute__((address_space(3))) u32x4 *)dk_p = *(const u32x4 *)(kp + (u64)d_abs * 2u);
                            }} else {{
                                #pragma unroll
                                for (u32 j = 0u; j < 8u; ++j) {{
                                    f16 kv_v = (f16)0.0f;
                                    if (d_abs + j < dk_) {{ union {{ u16 u; f16 f; }} cv_; cv_.u = *(const u16 *)(kp + (u64)(d_abs + j) * 2u); kv_v = cv_.f; }}
                                    dk_p[j] = kv_v;
                                }}
                            }}
                        }} else {{ *(__attribute__((address_space(3))) u32x4 *)dk_p = (u32x4){{0,0,0,0}}; }}
                    }} else {{ *(__attribute__((address_space(3))) u32x4 *)dk_p = (u32x4){{0,0,0,0}}; }}
                }}
            }}
        }}"""

    def emit_dec_v_stage(kvname, d_off_expr, low_reg=False):
        if kvname == "q4_0":
            if low_reg:
                return f"""
        {{
            u32 t_pair = lane >> 2;
            u32 blk = lane & 3u;
            u32 blk_abs = ({d_off_expr} >> 5) + blk;
            u32 d_loc = blk * 32u;
            u32 d_abs = {d_off_expr} + d_loc;
            u32 t0 = t_pair * 2u;
            u32 t1 = t0 + 1u;
            u32 half8 = t_pair >> 2;
            u32 t_lo = (t_pair & 3u) * 2u;
            f16x2 d2_0 = {{(f16)0.0f, (f16)0.0f}}, d2_1 = {{(f16)0.0f, (f16)0.0f}};
            const u8 * bp0 = 0; const u8 * bp1 = 0;
            if (d_abs < dv_) {{
                if (t0 < nt) {{ i32 ik0 = rows ? rows[ktile + t0] : (i32)(ktile + t0); if (ik0 >= 0) {{ bp0 = vbase + (u64)(u32)ik0 * v_nb1 + (u64)blk_abs * 18u; union {{ u16 u; f16 f; }} c0; c0.u = *(const u16_u *)bp0; d2_0 = (f16x2){{c0.f, c0.f}}; }} }}
                if (t1 < nt) {{ i32 ik1 = rows ? rows[ktile + t1] : (i32)(ktile + t1); if (ik1 >= 0) {{ bp1 = vbase + (u64)(u32)ik1 * v_nb1 + (u64)blk_abs * 18u; union {{ u16 u; f16 f; }} c1; c1.u = *(const u16_u *)bp1; d2_1 = (f16x2){{c1.f, c1.f}}; }} }}
            }}
            for (u32 w = 0u; w < 4u; ++w) {{
                u32 aw = bp0 ? *(const u32_u *)(bp0 + 2u + w * 4u) : 0u;
                u32 bw = bp1 ? *(const u32_u *)(bp1 + 2u + w * 4u) : 0u;
                u32 off_ = ((half8 ^ (w & 1u)) * 8u) + t_lo;
                u32x2 pa_ = pack_q4_lo_(aw, d2_0), pb_ = pack_q4_lo_(bw, d2_1);
                u32 db = d_loc + w * 4u;
                *(__attribute__((address_space(3))) u32 *)(lds_w + (db + 0u) * 16u + off_) = (pa_[0] & 0xffffu) | (pb_[0] << 16);
                *(__attribute__((address_space(3))) u32 *)(lds_w + (db + 1u) * 16u + off_) = (pa_[0] >> 16) | (pb_[0] & 0xffff0000u);
                *(__attribute__((address_space(3))) u32 *)(lds_w + (db + 2u) * 16u + off_) = (pa_[1] & 0xffffu) | (pb_[1] << 16);
                *(__attribute__((address_space(3))) u32 *)(lds_w + (db + 3u) * 16u + off_) = (pa_[1] >> 16) | (pb_[1] & 0xffff0000u);
                pa_ = pack_q4_hi_(aw, d2_0); pb_ = pack_q4_hi_(bw, d2_1);
                db += 16u;
                *(__attribute__((address_space(3))) u32 *)(lds_w + (db + 0u) * 16u + off_) = (pa_[0] & 0xffffu) | (pb_[0] << 16);
                *(__attribute__((address_space(3))) u32 *)(lds_w + (db + 1u) * 16u + off_) = (pa_[0] >> 16) | (pb_[0] & 0xffff0000u);
                *(__attribute__((address_space(3))) u32 *)(lds_w + (db + 2u) * 16u + off_) = (pa_[1] & 0xffffu) | (pb_[1] << 16);
                *(__attribute__((address_space(3))) u32 *)(lds_w + (db + 3u) * 16u + off_) = (pa_[1] >> 16) | (pb_[1] & 0xffff0000u);
            }}
        }}"""
            return f"""
        {{
            u32 t_pair = lane >> 2;
            u32 blk = lane & 3u;
            u32 blk_abs = ({d_off_expr} >> 5) + blk;
            u32 d_loc = blk * 32u;
            u32 d_abs = {d_off_expr} + d_loc;
            u32 t0 = t_pair * 2u;
            u32 t1 = t0 + 1u;
            u32 half8 = t_pair >> 2;
            u32 t_lo = (t_pair & 3u) * 2u;
            f16x2 d2_0 = {{(f16)0.0f, (f16)0.0f}}, d2_1 = {{(f16)0.0f, (f16)0.0f}};
            u32 a0=0,a1=0,a2=0,a3=0, b0=0,b1=0,b2=0,b3=0;
            if (nt == 16u && !rows && d_abs < dv_) {{
                const u8 * bp0 = vbase + (u64)(ktile + t0) * v_nb1 + (u64)blk_abs * 18u;
                const u8 * bp1 = vbase + (u64)(ktile + t1) * v_nb1 + (u64)blk_abs * 18u;
                u16 du0 = *(const u16_u *)bp0;
                a0 = *(const u32_u *)(bp0 + 2u); a1 = *(const u32_u *)(bp0 + 6u);
                a2 = *(const u32_u *)(bp0 + 10u); a3 = *(const u32_u *)(bp0 + 14u);
                u16 du1 = *(const u16_u *)bp1;
                b0 = *(const u32_u *)(bp1 + 2u); b1 = *(const u32_u *)(bp1 + 6u);
                b2 = *(const u32_u *)(bp1 + 10u); b3 = *(const u32_u *)(bp1 + 14u);
                union {{ u16 u; f16 f; }} c0; c0.u = du0; d2_0 = (f16x2){{c0.f, c0.f}};
                union {{ u16 u; f16 f; }} c1; c1.u = du1; d2_1 = (f16x2){{c1.f, c1.f}};
            }} else if (d_abs < dv_) {{
                if (t0 < nt) {{
                    i32 ik0 = rows ? rows[ktile + t0] : (i32)(ktile + t0);
                    if (ik0 >= 0) {{
                        const u8 * bp0 = vbase + (u64)(u32)ik0 * v_nb1 + (u64)blk_abs * 18u;
                        union {{ u16 u; f16 f; }} c0; c0.u = *(const u16_u *)bp0; d2_0 = (f16x2){{c0.f, c0.f}};
                        a0 = *(const u32_u *)(bp0 + 2u); a1 = *(const u32_u *)(bp0 + 6u);
                        a2 = *(const u32_u *)(bp0 + 10u); a3 = *(const u32_u *)(bp0 + 14u);
                    }}
                }}
                if (t1 < nt) {{
                    i32 ik1 = rows ? rows[ktile + t1] : (i32)(ktile + t1);
                    if (ik1 >= 0) {{
                        const u8 * bp1 = vbase + (u64)(u32)ik1 * v_nb1 + (u64)blk_abs * 18u;
                        union {{ u16 u; f16 f; }} c1; c1.u = *(const u16_u *)bp1; d2_1 = (f16x2){{c1.f, c1.f}};
                        b0 = *(const u32_u *)(bp1 + 2u); b1 = *(const u32_u *)(bp1 + 6u);
                        b2 = *(const u32_u *)(bp1 + 10u); b3 = *(const u32_u *)(bp1 + 14u);
                    }}
                }}
            }}
            #define ST_VP4_(PA, PB, DBASE, SWB) do {{ \
                u32 off_ = ((half8 ^ (SWB)) * 8u) + t_lo; \
                *(__attribute__((address_space(3))) u32 *)(lds_w + ((DBASE) + 0u) * 16u + off_) = ((PA)[0] & 0xffffu) | ((PB)[0] << 16); \
                *(__attribute__((address_space(3))) u32 *)(lds_w + ((DBASE) + 1u) * 16u + off_) = ((PA)[0] >> 16) | ((PB)[0] & 0xffff0000u); \
                *(__attribute__((address_space(3))) u32 *)(lds_w + ((DBASE) + 2u) * 16u + off_) = ((PA)[1] & 0xffffu) | ((PB)[1] << 16); \
                *(__attribute__((address_space(3))) u32 *)(lds_w + ((DBASE) + 3u) * 16u + off_) = ((PA)[1] >> 16) | ((PB)[1] & 0xffff0000u); \
            }} while (0)
            u32x2 pa_, pb_;
            pa_ = pack_q4_lo_(a0, d2_0); pb_ = pack_q4_lo_(b0, d2_1); ST_VP4_(pa_, pb_, d_loc + 0u,  0u);
            pa_ = pack_q4_lo_(a1, d2_0); pb_ = pack_q4_lo_(b1, d2_1); ST_VP4_(pa_, pb_, d_loc + 4u,  1u);
            pa_ = pack_q4_lo_(a2, d2_0); pb_ = pack_q4_lo_(b2, d2_1); ST_VP4_(pa_, pb_, d_loc + 8u,  0u);
            pa_ = pack_q4_lo_(a3, d2_0); pb_ = pack_q4_lo_(b3, d2_1); ST_VP4_(pa_, pb_, d_loc + 12u, 1u);
            pa_ = pack_q4_hi_(a0, d2_0); pb_ = pack_q4_hi_(b0, d2_1); ST_VP4_(pa_, pb_, d_loc + 16u, 0u);
            pa_ = pack_q4_hi_(a1, d2_0); pb_ = pack_q4_hi_(b1, d2_1); ST_VP4_(pa_, pb_, d_loc + 20u, 1u);
            pa_ = pack_q4_hi_(a2, d2_0); pb_ = pack_q4_hi_(b2, d2_1); ST_VP4_(pa_, pb_, d_loc + 24u, 0u);
            pa_ = pack_q4_hi_(a3, d2_0); pb_ = pack_q4_hi_(b3, d2_1); ST_VP4_(pa_, pb_, d_loc + 28u, 1u);
            #undef ST_VP4_
        }}"""
        elif kvname == "q8_0":
            if low_reg:
                return f"""
        {{
            u32 t_pair = lane >> 2;
            u32 blk = lane & 3u;
            u32 blk_abs = ({d_off_expr} >> 5) + blk;
            u32 d_loc = blk * 32u;
            u32 d_abs = {d_off_expr} + d_loc;
            u32 t0 = t_pair * 2u;
            u32 t1 = t0 + 1u;
            u32 half8 = t_pair >> 2;
            u32 t_lo = (t_pair & 3u) * 2u;
            f16x2 d2_0 = {{(f16)0.0f, (f16)0.0f}}, d2_1 = {{(f16)0.0f, (f16)0.0f}};
            const u8 * bp0 = 0; const u8 * bp1 = 0;
            if (d_abs < dv_) {{
                if (t0 < nt) {{ i32 ik0 = rows ? rows[ktile + t0] : (i32)(ktile + t0); if (ik0 >= 0) {{ bp0 = vbase + (u64)(u32)ik0 * v_nb1 + (u64)blk_abs * 34u; union {{ u16 u; f16 f; }} c0; c0.u = *(const u16_u *)bp0; d2_0 = (f16x2){{c0.f, c0.f}}; }} }}
                if (t1 < nt) {{ i32 ik1 = rows ? rows[ktile + t1] : (i32)(ktile + t1); if (ik1 >= 0) {{ bp1 = vbase + (u64)(u32)ik1 * v_nb1 + (u64)blk_abs * 34u; union {{ u16 u; f16 f; }} c1; c1.u = *(const u16_u *)bp1; d2_1 = (f16x2){{c1.f, c1.f}}; }} }}
            }}
            for (u32 w = 0u; w < 8u; ++w) {{
                u32 aw = bp0 ? *(const u32_u *)(bp0 + 2u + w * 4u) : 0u;
                u32 bw = bp1 ? *(const u32_u *)(bp1 + 2u + w * 4u) : 0u;
                u32x2 pa_ = pack_q8_(aw, d2_0), pb_ = pack_q8_(bw, d2_1);
                u32 off_ = ((half8 ^ (w & 1u)) * 8u) + t_lo;
                u32 db = d_loc + w * 4u;
                *(__attribute__((address_space(3))) u32 *)(lds_w + (db + 0u) * 16u + off_) = (pa_[0] & 0xffffu) | (pb_[0] << 16);
                *(__attribute__((address_space(3))) u32 *)(lds_w + (db + 1u) * 16u + off_) = (pa_[0] >> 16) | (pb_[0] & 0xffff0000u);
                *(__attribute__((address_space(3))) u32 *)(lds_w + (db + 2u) * 16u + off_) = (pa_[1] & 0xffffu) | (pb_[1] << 16);
                *(__attribute__((address_space(3))) u32 *)(lds_w + (db + 3u) * 16u + off_) = (pa_[1] >> 16) | (pb_[1] & 0xffff0000u);
            }}
        }}"""
            return f"""
        {{
            u32 t_pair = lane >> 2;
            u32 blk = lane & 3u;
            u32 blk_abs = ({d_off_expr} >> 5) + blk;
            u32 d_loc = blk * 32u;
            u32 d_abs = {d_off_expr} + d_loc;
            u32 t0 = t_pair * 2u;
            u32 t1 = t0 + 1u;
            u32 half8 = t_pair >> 2;
            u32 t_lo = (t_pair & 3u) * 2u;
            if (nt == 16u && !rows && d_abs < dv_) {{
                const u8 * bp0 = vbase + (u64)(ktile + t0) * v_nb1 + (u64)blk_abs * 34u;
                const u8 * bp1 = vbase + (u64)(ktile + t1) * v_nb1 + (u64)blk_abs * 34u;
                u16 du0 = *(const u16_u *)bp0;
                u16 du1 = *(const u16_u *)bp1;
                union {{ u16 u; f16 f; }} c0; c0.u = du0; f16x2 d2_0 = {{c0.f, c0.f}};
                union {{ u16 u; f16 f; }} c1; c1.u = du1; f16x2 d2_1 = {{c1.f, c1.f}};
                // Batch 4 words at a time (2 bursts of 8 loads -> hides latency, low VGPRs!)
                #pragma unroll
                for (u32 h = 0u; h < 2u; ++h) {{
                    u32 base_w = h * 4u;
                    u32 a0 = *(const u32_u *)(bp0 + 2u + (base_w + 0u) * 4u);
                    u32 a1 = *(const u32_u *)(bp0 + 2u + (base_w + 1u) * 4u);
                    u32 a2 = *(const u32_u *)(bp0 + 2u + (base_w + 2u) * 4u);
                    u32 a3 = *(const u32_u *)(bp0 + 2u + (base_w + 3u) * 4u);
                    u32 b0 = *(const u32_u *)(bp1 + 2u + (base_w + 0u) * 4u);
                    u32 b1 = *(const u32_u *)(bp1 + 2u + (base_w + 1u) * 4u);
                    u32 b2 = *(const u32_u *)(bp1 + 2u + (base_w + 2u) * 4u);
                    u32 b3 = *(const u32_u *)(bp1 + 2u + (base_w + 3u) * 4u);
                    #define ST_VP8_(AW, BW, WI) do {{ \
                        u32x2 pa_ = pack_q8_((AW), d2_0), pb_ = pack_q8_((BW), d2_1); \
                        u32 off_ = ((half8 ^ ((WI) & 1u)) * 8u) + t_lo; \
                        u32 db_ = d_loc + (WI) * 4u; \
                        *(__attribute__((address_space(3))) u32 *)(lds_w + (db_ + 0u) * 16u + off_) = (pa_[0] & 0xffffu) | (pb_[0] << 16); \
                        *(__attribute__((address_space(3))) u32 *)(lds_w + (db_ + 1u) * 16u + off_) = (pa_[0] >> 16) | (pb_[0] & 0xffff0000u); \
                        *(__attribute__((address_space(3))) u32 *)(lds_w + (db_ + 2u) * 16u + off_) = (pa_[1] & 0xffffu) | (pb_[1] << 16); \
                        *(__attribute__((address_space(3))) u32 *)(lds_w + (db_ + 3u) * 16u + off_) = (pa_[1] >> 16) | (pb_[1] & 0xffff0000u); \
                    }} while (0)
                    ST_VP8_(a0, b0, base_w + 0u);
                    ST_VP8_(a1, b1, base_w + 1u);
                    ST_VP8_(a2, b2, base_w + 2u);
                    ST_VP8_(a3, b3, base_w + 3u);
                    #undef ST_VP8_
                }}
            }} else {{
                f16x2 d2_0 = {{(f16)0.0f, (f16)0.0f}}, d2_1 = {{(f16)0.0f, (f16)0.0f}};
                const u8 * bp0 = 0; const u8 * bp1 = 0;
                if (d_abs < dv_) {{
                    if (t0 < nt) {{
                        i32 ik0 = rows ? rows[ktile + t0] : (i32)(ktile + t0);
                        if (ik0 >= 0) {{ bp0 = vbase + (u64)(u32)ik0 * v_nb1 + (u64)blk_abs * 34u; union {{ u16 u; f16 f; }} c0; c0.u = *(const u16_u *)bp0; d2_0 = (f16x2){{c0.f, c0.f}}; }}
                    }}
                    if (t1 < nt) {{
                        i32 ik1 = rows ? rows[ktile + t1] : (i32)(ktile + t1);
                        if (ik1 >= 0) {{ bp1 = vbase + (u64)(u32)ik1 * v_nb1 + (u64)blk_abs * 34u; union {{ u16 u; f16 f; }} c1; c1.u = *(const u16_u *)bp1; d2_1 = (f16x2){{c1.f, c1.f}}; }}
                    }}
                }}
                for (u32 w = 0u; w < 8u; ++w) {{
                    u32 aw = bp0 ? *(const u32_u *)(bp0 + 2u + w * 4u) : 0u;
                    u32 bw = bp1 ? *(const u32_u *)(bp1 + 2u + w * 4u) : 0u;
                    u32x2 pa_ = pack_q8_(aw, d2_0), pb_ = pack_q8_(bw, d2_1);
                    u32 off_ = ((half8 ^ (w & 1u)) * 8u) + t_lo;
                    u32 db = d_loc + w * 4u;
                    *(__attribute__((address_space(3))) u32 *)(lds_w + (db + 0u) * 16u + off_) = (pa_[0] & 0xffffu) | (pb_[0] << 16);
                    *(__attribute__((address_space(3))) u32 *)(lds_w + (db + 1u) * 16u + off_) = (pa_[0] >> 16) | (pb_[0] & 0xffff0000u);
                    *(__attribute__((address_space(3))) u32 *)(lds_w + (db + 2u) * 16u + off_) = (pa_[1] & 0xffffu) | (pb_[1] << 16);
                    *(__attribute__((address_space(3))) u32 *)(lds_w + (db + 3u) * 16u + off_) = (pa_[1] >> 16) | (pb_[1] & 0xffff0000u);
                }}
            }}
        }}"""
        else:  # f16
            return f"""
        {{
            u32 g8 = lane & 15u;
            u32 p_hi = lane >> 4;
            u32 d_loc = g8 * 8u;
            u32 d_abs = {d_off_expr} + d_loc;
            if (nt == 16u && !rows && ({d_off_expr} + 128u <= dv_) && (v_nb1 & 15u) == 0u && (((u64)vbase & 15u) == 0u)) {{
                #pragma unroll
                for (u32 rep = 0u; rep < 4u; ++rep) {{
                    u32 t_pair = rep * 2u + p_hi;
                    u32 t0 = t_pair * 2u;
                    u32 half8 = t_pair >> 2;
                    u32 t_lo = (t_pair & 3u) * 2u;
                    u32x4 r0 = *(const u32x4 *)(vbase + (u64)(ktile + t0) * v_nb1 + (u64)d_abs * 2u);
                    u32x4 r1 = *(const u32x4 *)(vbase + (u64)(ktile + t0 + 1u) * v_nb1 + (u64)d_abs * 2u);
                    #pragma unroll
                    for (u32 j = 0u; j < 4u; ++j) {{
                        u32 off_ = ((half8 ^ (j >> 1)) * 8u) + t_lo;
                        *(__attribute__((address_space(3))) u32 *)(lds_w + (d_loc + j * 2u + 0u) * 16u + off_) = (r0[j] & 0xffffu) | (r1[j] << 16);
                        *(__attribute__((address_space(3))) u32 *)(lds_w + (d_loc + j * 2u + 1u) * 16u + off_) = (r0[j] >> 16) | (r1[j] & 0xffff0000u);
                    }}
                }}
            }} else {{
                for (u32 rep = 0u; rep < 4u; ++rep) {{
                    u32 t_pair = rep * 2u + p_hi;
                    u32 t0 = t_pair * 2u;
                    u32 t1 = t0 + 1u;
                    u32 half8 = t_pair >> 2;
                    u32 t_lo = (t_pair & 3u) * 2u;
                    u32x4 r0 = {{0,0,0,0}}, r1 = {{0,0,0,0}};
                    if (d_abs < dv_) {{
                        if (t0 < nt) {{
                            i32 ik0 = rows ? rows[ktile + t0] : (i32)(ktile + t0);
                            if (ik0 >= 0) {{
                                const u8 * vp0 = vbase + (u64)(u32)ik0 * v_nb1;
                                if (d_abs + 8u <= dv_ && ((((u64)(vp0 + (u64)d_abs * 2u)) & 15u) == 0u)) r0 = *(const u32x4 *)(vp0 + (u64)d_abs * 2u);
                                else {{ u16 t16[8]={{0,0,0,0,0,0,0,0}}; for (u32 jj=0u;jj<8u;++jj) if (d_abs+jj<dv_) t16[jj]=*(const u16 *)(vp0+(u64)(d_abs+jj)*2u); r0=(u32x4){{(u32)t16[0]|((u32)t16[1]<<16),(u32)t16[2]|((u32)t16[3]<<16),(u32)t16[4]|((u32)t16[5]<<16),(u32)t16[6]|((u32)t16[7]<<16)}}; }}
                            }}
                        }}
                        if (t1 < nt) {{
                            i32 ik1 = rows ? rows[ktile + t1] : (i32)(ktile + t1);
                            if (ik1 >= 0) {{
                                const u8 * vp1 = vbase + (u64)(u32)ik1 * v_nb1;
                                if (d_abs + 8u <= dv_ && ((((u64)(vp1 + (u64)d_abs * 2u)) & 15u) == 0u)) r1 = *(const u32x4 *)(vp1 + (u64)d_abs * 2u);
                                else {{ u16 t16[8]={{0,0,0,0,0,0,0,0}}; for (u32 jj=0u;jj<8u;++jj) if (d_abs+jj<dv_) t16[jj]=*(const u16 *)(vp1+(u64)(d_abs+jj)*2u); r1=(u32x4){{(u32)t16[0]|((u32)t16[1]<<16),(u32)t16[2]|((u32)t16[3]<<16),(u32)t16[4]|((u32)t16[5]<<16),(u32)t16[6]|((u32)t16[7]<<16)}}; }}
                            }}
                        }}
                    }}
                    #pragma unroll
                    for (u32 j = 0u; j < 4u; ++j) {{
                        u32 off_ = ((half8 ^ (j >> 1)) * 8u) + t_lo;
                        *(__attribute__((address_space(3))) u32 *)(lds_w + (d_loc + j * 2u + 0u) * 16u + off_) = (r0[j] & 0xffffu) | (r1[j] << 16);
                        *(__attribute__((address_space(3))) u32 *)(lds_w + (d_loc + j * 2u + 1u) * 16u + off_) = (r0[j] >> 16) | (r1[j] & 0xffff0000u);
                    }}
                }}
            }}
        }}"""

    for kvname in ("f16", "q8_0", "q4_0"):
        # --- C1: D <= 128 Lean WMMA GQA Decode (20 KB LDS, 4 warps, br=16, 0 spills!) ---
        qk_dec128 = """
        __builtin_amdgcn_s_setprio(1);
        for (u32 dd = 0u; dd < dk_; dd += 16u) {
            f16x16 fk_ = lds_load_f16x16_bk128_(lds_w, q_l, dd);
            f16x16 fq_ = lds_load_f16x16_bk128_(lds_q, q_l, dd);
            s0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fk_, fq_, s0);
        }
        __builtin_amdgcn_s_setprio(0);"""
        pv_dec128 = "\n".join([
            "        f16x16 fv_a = lds_load_f16x16_bk16_(lds_w, q_l);",
            "        f16x16 fv_b = lds_load_f16x16_bk16_(lds_w, 16u + q_l);",
            "        __builtin_amdgcn_s_setprio(1);",
            "        acc0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fv_a, fp0, acc0);",
            "        fv_a = lds_load_f16x16_bk16_(lds_w, 32u + q_l);",
            "        acc1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fv_b, fp0, acc1);",
            "        fv_b = lds_load_f16x16_bk16_(lds_w, 48u + q_l);",
            "        acc2 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fv_a, fp0, acc2);",
            "        if (64u < dv_) fv_a = lds_load_f16x16_bk16_(lds_w, 64u + q_l);",
            "        acc3 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fv_b, fp0, acc3);",
            "        if (64u < dv_) {",
            "            fv_b = lds_load_f16x16_bk16_(lds_w, 80u + q_l);",
            "            acc4 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fv_a, fp0, acc4);",
            "            fv_a = lds_load_f16x16_bk16_(lds_w, 96u + q_l);",
            "            acc5 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fv_b, fp0, acc5);",
            "            fv_b = lds_load_f16x16_bk16_(lds_w, 112u + q_l);",
            "            acc6 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fv_a, fp0, acc6);",
            "            acc7 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fv_b, fp0, acc7);",
            "        }",
            "        __builtin_amdgcn_s_setprio(0);",
        ])
        acc_decl = "\n".join(f"    f32x8 acc{i} = {{0,0,0,0,0,0,0,0}};" for i in range(8))
        acc_scale = "\n".join(f"            acc{i} *= ms_old;" for i in range(8))
        store_merge128 = "\n".join(
            f"            #pragma unroll\n            for (u32 ii = 0u; ii < 8u; ++ii) mw[2u + {i * 16}u + half + ii * 2u] = acc{i}[ii];"
            for i in range(8)
        )

        body_dec_wmma128 = f"""
    __attribute__((address_space(3), aligned(16))) static f16 lds_q[16 * 128];
    __attribute__((address_space(3), aligned(16))) static f16 lds_kv[4 * 2048];
    const u32 tid = LID_X();
    const u32 wid = tid >> 5;
    const u32 lane = tid & 31u;
    const u32 q_l = lane & 15u;
    const u32 half = lane >> 4;
    const u32 wg = WG_X();
    const u32 split_id = wg % split;
    u32 tmp = wg / split;
    const u32 r_tile = tmp % row_tiles;
    tmp /= row_tiles;
    const u32 kh = tmp % k_h;
    const u32 b = tmp / k_h;
    const u32 rk2 = n_h / k_h;
    const u32 kb_ = b / (n_batch / k_b);
    const u32 rows_group = rk2 * n_q;
    const u32 rbase = r_tile * 16u;
    u32 ng = rows_group > rbase ? (rows_group - rbase) : 0u;
    if (ng > 16u) ng = 16u;
    if (ng == 0u) return;

    for (u32 idx = tid; idx < 256u; idx += 128u) {{
        u32 g = idx >> 4;
        u32 g8 = idx & 15u;
        u32 d8 = g8 * 8u;
        u32x4 packed = {{0,0,0,0}};
        if (g < ng && d8 < dk_) {{
            u32 rid = rbase + g;
            u32 hg = kh * rk2 + (rid % rk2);
            u32 tg = rid / rk2;
            const float * qp = (const float *)(q + (u64)tg * q_nb1 + (u64)hg * q_nb2 + (u64)b * q_nb3);
            if (d8 + 8u <= dk_ && ((((u64)(qp + d8)) & 15u) == 0u)) {{
                f32x4 a_ = *(const f32x4 *)(qp + d8), b_ = *(const f32x4 *)(qp + d8 + 4u);
                packed = (u32x4){{pack_f16x2_(a_[0],a_[1]), pack_f16x2_(a_[2],a_[3]), pack_f16x2_(b_[0],b_[1]), pack_f16x2_(b_[2],b_[3])}};
            }} else {{
                float f[8];
                #pragma unroll
                for (u32 j = 0u; j < 8u; ++j) f[j] = (d8 + j < dk_) ? qp[d8 + j] : 0.0f;
                packed = (u32x4){{pack_f16x2_(f[0],f[1]), pack_f16x2_(f[2],f[3]), pack_f16x2_(f[4],f[5]), pack_f16x2_(f[6],f[7])}};
            }}
        }}
        *(__attribute__((address_space(3))) u32x4 *)(lds_q + g * 128u + (g8 ^ g) * 8u) = packed;
    }}
    BARRIER();

    const bool row_active = q_l < ng;
    const u8 * kbase = k + (u64)kh * k_nb2 + (u64)kb_ * k_nb3;
    const u8 * vbase = v + (u64)kh * v_nb2 + (u64)kb_ * v_nb3;
    const i32 * rows = kv_rows ? (const i32 *)((const u8 *)kv_rows + (u64)b * rows_nb1) : 0;
    const u8 * mrow = (row_active && mask)
        ? (mask + (u64)((rbase + q_l) / rk2) * m_nb1 + (u64)(b % mask_ne3) * m_nb3) : 0;
    const float sc_l2 = scale * 1.4426950408889634f;
{acc_decl}
    float M = neg_inf_f();
    float S = 0.0f;
    __attribute__((address_space(3))) f16 * lds_w = lds_kv + wid * 2048u;
    const u32 col_start = split_id * chunk_cols;
    u32 col_end = col_start + chunk_cols;
    if (col_end > n_cols) col_end = n_cols;

    for (u32 ktile = col_start + wid * 16u; ktile < col_end; ktile += 64u) {{
        const u32 nt = (col_end - ktile > 16u) ? 16u : (col_end - ktile);
{emit_dec_k_stage(kvname, "0u")}
        WAVE_LDS_SYNC();
        f32x8 s0 = {{0,0,0,0,0,0,0,0}};
{qk_dec128}
        float m_loc = neg_inf_f();
        if (!mask && !rows && nt == 16u) {{
            s0 *= sc_l2;
            m_loc = max_f32x8_(s0);
        }} else if (row_active) {{
            #pragma unroll
            for (u32 ii = 0u; ii < 8u; ++ii) {{
                u32 k0 = half + ii * 2u; float v0 = neg_inf_f();
                if (k0 < nt) {{
                    u32 ic = ktile + k0;
                    i32 ik1 = rows ? rows[ic] : (i32)ic;
                    if (ik1 >= 0) {{
                        float mv = 0.0f;
                        if (mrow) mv = (mask_type == 1u) ? fp16_to_f32(*(const u16 *)(mrow + (u64)ic * 2u)) : *(const float *)(mrow + (u64)ic * 4u);
                        if (mv != neg_inf_f()) v0 = (s0[ii] * scale + mv) * 1.4426950408889634f;
                    }}
                }}
                s0[ii] = v0; m_loc = fmax_hw_(m_loc, v0);
            }}
        }}
        union {{ float f; u32 u; }} mu_, mo_; mu_.f = m_loc;
        mo_.u = (u32) __builtin_amdgcn_ds_bpermute((int)((lane ^ 16u) * 4u), (int) mu_.u);
        float tile_max = fmax_hw_(m_loc, mo_.f);
        if (row_active && tile_max != neg_inf_f()) {{
            float Mnew = fmax_hw_(M, tile_max);
            float ms_old = (M == neg_inf_f()) ? 0.0f : exp2f_hw_(M - Mnew);
            float sum_loc = 0.0f;
            #pragma unroll
            for (u32 ii = 0u; ii < 8u; ++ii) {{ s0[ii] = exp2f_hw_(s0[ii] - Mnew); sum_loc += s0[ii]; }}
            union {{ float f; u32 u; }} su_, so_; su_.f = sum_loc;
            so_.u = (u32) __builtin_amdgcn_ds_bpermute((int)((lane ^ 16u) * 4u), (int) su_.u);
            S = S * ms_old + sum_loc + so_.f;
            M = Mnew;
{acc_scale}
        }} else {{
            s0 = (f32x8){{0,0,0,0,0,0,0,0}};
        }}
        f16x16 fp0 = wmma_acc_to_f16x16_(s0, lane);
        WAVE_LDS_SYNC();
{emit_dec_v_stage(kvname, "0u")}
        WAVE_LDS_SYNC();
{pv_dec128}
        WAVE_LDS_SYNC();
    }}
    if (M != neg_inf_f()) M *= 0.6931471805599453f;
    BARRIER();
    __attribute__((address_space(3))) float * lds_m = (__attribute__((address_space(3))) float *)lds_kv;
    for (u32 g_base = 0u; g_base < ng; g_base += 4u) {{
        if (q_l >= g_base && q_l < g_base + 4u && q_l < ng) {{
            u32 gg = q_l - g_base;
            __attribute__((address_space(3))) float * mw = lds_m + (wid * 4u + gg) * 132u;
            if (half == 0u) {{ mw[0] = M; mw[1] = S; }}
{store_merge128}
        }}
        BARRIER();
        u32 g = g_base + wid;
        if (g < ng) {{
            float m0 = lds_m[(0u * 4u + wid) * 132u + 0u], s0_ = lds_m[(0u * 4u + wid) * 132u + 1u];
            float m1 = lds_m[(1u * 4u + wid) * 132u + 0u], s1_ = lds_m[(1u * 4u + wid) * 132u + 1u];
            float m2 = lds_m[(2u * 4u + wid) * 132u + 0u], s2_ = lds_m[(2u * 4u + wid) * 132u + 1u];
            float m3 = lds_m[(3u * 4u + wid) * 132u + 0u], s3_ = lds_m[(3u * 4u + wid) * 132u + 1u];
            float Mf = neg_inf_f();
            if (s0_ != 0.0f && m0 > Mf) Mf = m0;
            if (s1_ != 0.0f && m1 > Mf) Mf = m1;
            if (s2_ != 0.0f && m2 > Mf) Mf = m2;
            if (s3_ != 0.0f && m3 > Mf) Mf = m3;
            float w0 = (s0_ == 0.0f) ? 0.0f : fast_expf_(m0 - Mf);
            float w1 = (s1_ == 0.0f) ? 0.0f : fast_expf_(m1 - Mf);
            float w2 = (s2_ == 0.0f) ? 0.0f : fast_expf_(m2 - Mf);
            float w3 = (s3_ == 0.0f) ? 0.0f : fast_expf_(m3 - Mf);
            float Sf = s0_ * w0 + s1_ * w1 + s2_ * w2 + s3_ * w3;
            u32 rid = rbase + g;
            u32 hg = kh * rk2 + (rid % rk2);
            u32 tg = rid / rk2;
            u32 d4 = lane * 4u;
            const __attribute__((address_space(3))) float * p0 = lds_m + (0u * 4u + wid) * 132u + 2u;
            const __attribute__((address_space(3))) float * p1 = lds_m + (1u * 4u + wid) * 132u + 2u;
            const __attribute__((address_space(3))) float * p2 = lds_m + (2u * 4u + wid) * 132u + 2u;
            const __attribute__((address_space(3))) float * p3 = lds_m + (3u * 4u + wid) * 132u + 2u;
            if (write_partials) {{
                u64 row_global = ((u64)b * n_h + hg) * n_q + tg;
                u64 poff = (row_global * split + split_id) * (2u + dv_);
                float * pp = (float *)(scratch + poff * 4u);
                if (lane == 0u) {{ pp[0] = Mf; pp[1] = Sf; }}
                #pragma unroll
                for (u32 j = 0u; j < 4u; ++j) {{
                    u32 d = d4 + j;
                    if (d < dv_) pp[2u + d] = p0[d]*w0 + p1[d]*w1 + p2[d]*w2 + p3[d]*w3;
                }}
            }} else {{
                float s_scale = 1.0f;
                if (sinks) {{
                    float sk = sinks[hg];
                    if (sk > Mf) {{ s_scale = fast_expf_(Mf - sk); Sf = Sf * s_scale + 1.0f; }}
                    else {{ Sf += fast_expf_(sk - Mf); }}
                }}
                float invS = (Sf == 0.0f) ? 0.0f : (s_scale / Sf);
                float * drow = (float *)(dst + (u64)b * d_nb3 + (u64)tg * d_nb2 + (u64)hg * d_nb1);
                #pragma unroll
                for (u32 j = 0u; j < 4u; ++j) {{
                    u32 d = d4 + j;
                    if (d < dv_) drow[d] = (p0[d]*w0 + p1[d]*w1 + p2[d]*w2 + p3[d]*w3) * invS;
                }}
            }}
        }}
        BARRIER();
    }}
"""
        out.append(emit_kernel(f"k_fa_dec_wmma128_{kvname}", params, body_dec_wmma128, "amdgpu_flat_work_group_size(128, 128), amdgpu_waves_per_eu(4, 8)"))

        # --- C2: D <= 256 Lean WMMA GQA Decode (20 KB LDS, 4 warps, br=8, 0 spills!) ---
        acc_decl256 = "\n".join(f"    f32x8 acc{i} = {{0,0,0,0,0,0,0,0}};" for i in range(16))
        acc_scale256 = "\n".join(f"            acc{i} *= ms_old;" for i in range(16))
        qk_h0 = """
        __builtin_amdgcn_s_setprio(1);
        for (u32 dd = 0u; dd < 128u && dd < dk_; dd += 16u) {
            f16x16 fk_ = lds_load_f16x16_bk128_(lds_w, q_l, dd);
            f16x16 fq_ = lds_load_f16x16_bk256_(lds_q, q_l & 7u, dd);
            s0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fk_, fq_, s0);
        }
        __builtin_amdgcn_s_setprio(0);"""
        qk_h1 = """
            __builtin_amdgcn_s_setprio(1);
            for (u32 dd = 0u; dd < 128u && 128u + dd < dk_; dd += 16u) {
                f16x16 fk_ = lds_load_f16x16_bk128_(lds_w, q_l, dd);
                f16x16 fq_ = lds_load_f16x16_bk256_(lds_q, q_l & 7u, 128u + dd);
                s0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fk_, fq_, s0);
            }
            __builtin_amdgcn_s_setprio(0);"""
        pv_h0 = "\n".join(
            ["        __builtin_amdgcn_s_setprio(1);"] +
            [f"        {{ f16x16 fv_ = lds_load_f16x16_bk16_(lds_w, {dt*16}u + q_l); acc{dt} = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fv_, fp0, acc{dt}); }}" for dt in range(8)] +
            ["        __builtin_amdgcn_s_setprio(0);"]
        )
        pv_h1 = "\n".join(
            ["            __builtin_amdgcn_s_setprio(1);"] +
            [f"            {{ f16x16 fv_ = lds_load_f16x16_bk16_(lds_w, {dt*16}u + q_l); acc{8+dt} = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fv_, fp0, acc{8+dt}); }}" for dt in range(8)] +
            ["            __builtin_amdgcn_s_setprio(0);"]
        )
        store_merge256 = "\n".join(
            f"            #pragma unroll\n            for (u32 ii = 0u; ii < 8u; ++ii) mw[2u + {i * 16}u + half + ii * 2u] = acc{i}[ii];"
            for i in range(16)
        )

        body_dec_wmma256 = f"""
    __attribute__((address_space(3), aligned(16))) static f16 lds_q[8 * 256];
    __attribute__((address_space(3), aligned(16))) static f16 lds_kv[4 * 2048];
    const u32 tid = LID_X();
    const u32 wid = tid >> 5;
    const u32 lane = tid & 31u;
    const u32 q_l = lane & 15u;
    const u32 half = lane >> 4;
    const u32 wg = WG_X();
    const u32 split_id = wg % split;
    u32 tmp = wg / split;
    const u32 r_tile = tmp % row_tiles;
    tmp /= row_tiles;
    const u32 kh = tmp % k_h;
    const u32 b = tmp / k_h;
    const u32 rk2 = n_h / k_h;
    const u32 kb_ = b / (n_batch / k_b);
    const u32 rows_group = rk2 * n_q;
    const u32 rbase = r_tile * 8u;
    u32 ng = rows_group > rbase ? (rows_group - rbase) : 0u;
    if (ng > 8u) ng = 8u;
    if (ng == 0u) return;

    for (u32 idx = tid; idx < 256u; idx += 128u) {{
        u32 g = idx >> 5;
        u32 g8 = idx & 31u;
        u32 d8 = g8 * 8u;
        u32x4 packed = {{0,0,0,0}};
        if (g < ng && d8 < dk_) {{
            u32 rid = rbase + g;
            u32 hg = kh * rk2 + (rid % rk2);
            u32 tg = rid / rk2;
            const float * qp = (const float *)(q + (u64)tg * q_nb1 + (u64)hg * q_nb2 + (u64)b * q_nb3);
            if (d8 + 8u <= dk_ && ((((u64)(qp + d8)) & 15u) == 0u)) {{
                f32x4 a_ = *(const f32x4 *)(qp + d8), b_ = *(const f32x4 *)(qp + d8 + 4u);
                packed = (u32x4){{pack_f16x2_(a_[0],a_[1]), pack_f16x2_(a_[2],a_[3]), pack_f16x2_(b_[0],b_[1]), pack_f16x2_(b_[2],b_[3])}};
            }} else {{
                float f[8];
                #pragma unroll
                for (u32 j = 0u; j < 8u; ++j) f[j] = (d8 + j < dk_) ? qp[d8 + j] : 0.0f;
                packed = (u32x4){{pack_f16x2_(f[0],f[1]), pack_f16x2_(f[2],f[3]), pack_f16x2_(f[4],f[5]), pack_f16x2_(f[6],f[7])}};
            }}
        }}
        *(__attribute__((address_space(3))) u32x4 *)(lds_q + g * 256u + ((g8 ^ (g & 7u)) * 8u)) = packed;
    }}
    BARRIER();

    const bool row_active = q_l < ng;
    const u8 * kbase = k + (u64)kh * k_nb2 + (u64)kb_ * k_nb3;
    const u8 * vbase = v + (u64)kh * v_nb2 + (u64)kb_ * v_nb3;
    const i32 * rows = kv_rows ? (const i32 *)((const u8 *)kv_rows + (u64)b * rows_nb1) : 0;
    const u8 * mrow = (row_active && mask)
        ? (mask + (u64)((rbase + q_l) / rk2) * m_nb1 + (u64)(b % mask_ne3) * m_nb3) : 0;
    const float sc_l2 = scale * 1.4426950408889634f;
{acc_decl256}
    float M = neg_inf_f();
    float S = 0.0f;
    __attribute__((address_space(3))) f16 * lds_w = lds_kv + wid * 2048u;
    const u32 col_start = split_id * chunk_cols;
    u32 col_end = col_start + chunk_cols;
    if (col_end > n_cols) col_end = n_cols;

    for (u32 ktile = col_start + wid * 16u; ktile < col_end; ktile += 64u) {{
        const u32 nt = (col_end - ktile > 16u) ? 16u : (col_end - ktile);
{emit_dec_k_stage(kvname, "0u", True)}
        WAVE_LDS_SYNC();
        f32x8 s0 = {{0,0,0,0,0,0,0,0}};
{qk_h0}
        if (dk_ > 128u) {{
            WAVE_LDS_SYNC();
{emit_dec_k_stage(kvname, "128u", True)}
            WAVE_LDS_SYNC();
{qk_h1}
        }}
        float m_loc = neg_inf_f();
        if (!mask && !rows && nt == 16u) {{
            s0 *= sc_l2;
            m_loc = max_f32x8_(s0);
        }} else if (row_active) {{
            #pragma unroll
            for (u32 ii = 0u; ii < 8u; ++ii) {{
                u32 k0 = half + ii * 2u; float v0 = neg_inf_f();
                if (k0 < nt) {{
                    u32 ic = ktile + k0;
                    i32 ik1 = rows ? rows[ic] : (i32)ic;
                    if (ik1 >= 0) {{
                        float mv = 0.0f;
                        if (mrow) mv = (mask_type == 1u) ? fp16_to_f32(*(const u16 *)(mrow + (u64)ic * 2u)) : *(const float *)(mrow + (u64)ic * 4u);
                        if (mv != neg_inf_f()) v0 = (s0[ii] * scale + mv) * 1.4426950408889634f;
                    }}
                }}
                s0[ii] = v0; m_loc = fmax_hw_(m_loc, v0);
            }}
        }}
        union {{ float f; u32 u; }} mu_, mo_; mu_.f = m_loc;
        mo_.u = (u32) __builtin_amdgcn_ds_bpermute((int)((lane ^ 16u) * 4u), (int) mu_.u);
        float tile_max = fmax_hw_(m_loc, mo_.f);
        if (row_active && tile_max != neg_inf_f()) {{
            float Mnew = fmax_hw_(M, tile_max);
            float ms_old = (M == neg_inf_f()) ? 0.0f : exp2f_hw_(M - Mnew);
            float sum_loc = 0.0f;
            #pragma unroll
            for (u32 ii = 0u; ii < 8u; ++ii) {{ s0[ii] = exp2f_hw_(s0[ii] - Mnew); sum_loc += s0[ii]; }}
            union {{ float f; u32 u; }} su_, so_; su_.f = sum_loc;
            so_.u = (u32) __builtin_amdgcn_ds_bpermute((int)((lane ^ 16u) * 4u), (int) su_.u);
            S = S * ms_old + sum_loc + so_.f;
            M = Mnew;
{acc_scale256}
        }} else {{
            s0 = (f32x8){{0,0,0,0,0,0,0,0}};
        }}
        f16x16 fp0 = wmma_acc_to_f16x16_(s0, lane);
        WAVE_LDS_SYNC();
{emit_dec_v_stage(kvname, "0u", True)}
        WAVE_LDS_SYNC();
{pv_h0}
        if (dv_ > 128u) {{
            WAVE_LDS_SYNC();
{emit_dec_v_stage(kvname, "128u", True)}
            WAVE_LDS_SYNC();
{pv_h1}
        }}
        WAVE_LDS_SYNC();
    }}
    if (M != neg_inf_f()) M *= 0.6931471805599453f;
    BARRIER();
    __attribute__((address_space(3))) float * lds_m = (__attribute__((address_space(3))) float *)lds_kv;
    for (u32 g_base = 0u; g_base < ng; g_base += 2u) {{
        if (q_l >= g_base && q_l < g_base + 2u && q_l < ng) {{
            u32 gg = q_l - g_base;
            __attribute__((address_space(3))) float * mw = lds_m + (wid * 2u + gg) * 260u;
            if (half == 0u) {{ mw[0] = M; mw[1] = S; }}
{store_merge256}
        }}
        BARRIER();
        if (wid < 2u) {{
            u32 g = g_base + wid;
            if (g < ng) {{
                float m0 = lds_m[(0u * 2u + wid) * 260u + 0u], s0_ = lds_m[(0u * 2u + wid) * 260u + 1u];
                float m1 = lds_m[(1u * 2u + wid) * 260u + 0u], s1_ = lds_m[(1u * 2u + wid) * 260u + 1u];
                float m2 = lds_m[(2u * 2u + wid) * 260u + 0u], s2_ = lds_m[(2u * 2u + wid) * 260u + 1u];
                float m3 = lds_m[(3u * 2u + wid) * 260u + 0u], s3_ = lds_m[(3u * 2u + wid) * 260u + 1u];
                float Mf = neg_inf_f();
                if (s0_ != 0.0f && m0 > Mf) Mf = m0;
                if (s1_ != 0.0f && m1 > Mf) Mf = m1;
                if (s2_ != 0.0f && m2 > Mf) Mf = m2;
                if (s3_ != 0.0f && m3 > Mf) Mf = m3;
                float w0 = (s0_ == 0.0f) ? 0.0f : fast_expf_(m0 - Mf);
                float w1 = (s1_ == 0.0f) ? 0.0f : fast_expf_(m1 - Mf);
                float w2 = (s2_ == 0.0f) ? 0.0f : fast_expf_(m2 - Mf);
                float w3 = (s3_ == 0.0f) ? 0.0f : fast_expf_(m3 - Mf);
                float Sf = s0_ * w0 + s1_ * w1 + s2_ * w2 + s3_ * w3;
                u32 rid = rbase + g;
                u32 hg = kh * rk2 + (rid % rk2);
                u32 tg = rid / rk2;
                u32 d8 = lane * 8u;
                const __attribute__((address_space(3))) float * p0 = lds_m + (0u * 2u + wid) * 260u + 2u;
                const __attribute__((address_space(3))) float * p1 = lds_m + (1u * 2u + wid) * 260u + 2u;
                const __attribute__((address_space(3))) float * p2 = lds_m + (2u * 2u + wid) * 260u + 2u;
                const __attribute__((address_space(3))) float * p3 = lds_m + (3u * 2u + wid) * 260u + 2u;
                if (write_partials) {{
                    u64 row_global = ((u64)b * n_h + hg) * n_q + tg;
                    u64 poff = (row_global * split + split_id) * (2u + dv_);
                    float * pp = (float *)(scratch + poff * 4u);
                    if (lane == 0u) {{ pp[0] = Mf; pp[1] = Sf; }}
                    #pragma unroll
                    for (u32 j = 0u; j < 8u; ++j) {{
                        u32 d = d8 + j;
                        if (d < dv_) pp[2u + d] = p0[d]*w0 + p1[d]*w1 + p2[d]*w2 + p3[d]*w3;
                    }}
                }} else {{
                    float s_scale = 1.0f;
                    if (sinks) {{
                        float sk = sinks[hg];
                        if (sk > Mf) {{ s_scale = fast_expf_(Mf - sk); Sf = Sf * s_scale + 1.0f; }}
                        else {{ Sf += fast_expf_(sk - Mf); }}
                    }}
                    float invS = (Sf == 0.0f) ? 0.0f : (s_scale / Sf);
                    float * drow = (float *)(dst + (u64)b * d_nb3 + (u64)tg * d_nb2 + (u64)hg * d_nb1);
                    #pragma unroll
                    for (u32 j = 0u; j < 8u; ++j) {{
                        u32 d = d8 + j;
                        if (d < dv_) drow[d] = (p0[d]*w0 + p1[d]*w1 + p2[d]*w2 + p3[d]*w3) * invS;
                    }}
                }}
            }}
        }}
        BARRIER();
    }}
"""
        out.append(emit_kernel(f"k_fa_dec_wmma256_{kvname}", params, body_dec_wmma256, "amdgpu_flat_work_group_size(128, 128), amdgpu_waves_per_eu(4, 6)"))

    return out

def generate(path):
    parts = [PRELUDE]
    tables_path = Path(__file__).with_name("iq_tables.inc")
    if tables_path.exists():
        parts.append(tables_path.read_text())
    dq_text, _ = emit_dequant_funcs()
    parts.append(dq_text)
    qpath = Path(__file__).with_name("quant_funcs.inc")
    if qpath.exists():
        parts.append(qpath.read_text())
    parts.append("#pragma clang fp contract(fast)\n#pragma clang fp reciprocal(on)\n")
    parts.extend(emit_basic_kernels())
    parts.extend(emit_unary_ops())
    parts.extend(emit_strided_generic_kernels())
    parts.extend(emit_glu_kernels())
    parts.append(emit_binary_generic())
    parts.append(emit_copy_generic())
    parts.extend(emit_norm_kernels())
    parts.extend(emit_fused_decode_kernels())
    parts.extend(emit_rope_kernels())
    parts.append(emit_softmax_kernel())
    parts.extend(emit_flash_attn_kernels())
    parts.extend(emit_flash_attn_generic_kernel())
    parts.extend(emit_flash_attn_fast_kernels())
    parts.extend(emit_flash_attn_tile_kernels())
    parts.extend(emit_flash_attn_wmma_and_decode_kernels())
    parts.extend(emit_get_rows_kernels())
    parts.append(emit_set_rows_kernel())
    parts.extend(emit_fast_mm_kernels())
    parts.extend(emit_fast_mm_tiled_kernels())
    parts.extend(emit_wmma_gemm_kernels())
    parts.extend(emit_mul_mat_kernels())
    parts.extend(emit_mul_mat_id_kernels())
    parts.extend(emit_misc_kernels())
    parts.extend(emit_extra_ops_kernels())
    parts.extend(emit_layout_kernels())
    parts.extend(emit_conv_pool_kernels())
    parts.extend(emit_recurrent_kernels())
    parts.extend(emit_gdn_fast_kernel())
    parts.extend(emit_gdn_kernel())
    parts.extend(emit_lightning_indexer_kernels())
    parts.extend(emit_attn_misc_kernels())
    parts.extend(emit_sort_kernels())
    parts.extend(emit_bitonic_stage_kernels())
    parts.extend(emit_copy_quant_kernels())
    parts.extend(emit_training_math_kernels())
    parts.append(emit_im2col_back_kernel())
    parts.append(emit_flash_attn_back_kernel())
    Path(path).write_text("".join(parts))


if __name__ == "__main__":
    out = sys.argv[1] if len(sys.argv) > 1 else "kfd_kernels.c"
    generate(out)
