"""Single-source composable quant decoders for kfd-v2 kernel templates.

Every decoder provides block geometry and a C helper instantiated at compile time
with literal `aux` suffix (`aux0` normal, `aux2` MALL_PIN slc, `aux6` STREAM_COLD slc|dlc).
Matches verified ggml reference formulas from kernels/gen/common.py.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class QuantDecoder:
    fmt: str
    block_elems: int
    block_bytes: int
    dot_group_helper: str  # float <name>_<aux0|aux2|aux6>(rsrc, byte_off, x_base)


def emit_common_quant_helpers() -> str:
    """Shared f16/bf16/e8m0/iq4nl conversion + literal-aux raw_buffer loaders + 14 decoders."""
    return r"""
#ifndef KFD_V2_QUANT_HELPERS_
#define KFD_V2_QUANT_HELPERS_
typedef unsigned char  kfd_u8;
typedef unsigned short kfd_u16;
typedef signed char    kfd_i8;
typedef _Float16       kfd_f16;
typedef int            kfd_i32;
typedef kfd_u32        kfd_u32x2 __attribute__((ext_vector_type(2)));
typedef float          kfd_f32x4 __attribute__((ext_vector_type(4)));

static inline float kfd_f16_to_f32(kfd_u16 bits) {
    union { kfd_u16 u; kfd_f16 h; } x;
    x.u = bits;
    return (float)x.h;
}

static inline float kfd_bf16_to_f32(kfd_u16 bits) {
    union { kfd_u32 u; float f; } x;
    x.u = ((kfd_u32)bits) << 16;
    return x.f;
}

static inline float kfd_ue4m3_to_f32(kfd_u8 x) {
    if (x == 0u || x == 0x7fu) return 0.0f;
    kfd_u32 exp = ((kfd_u32)x >> 3) & 15u;
    kfd_u32 man = (kfd_u32)x & 7u;
    if (exp == 0u) return (float)man * (1.0f / 1024.0f);
    union { kfd_u32 u; float f; } v;
    v.u = ((exp + 119u) << 23) | (man << 20);
    return v.f;
}

static inline float kfd_f8_e4m3_to_f32(kfd_u8 x) {
    kfd_u32 ax = (kfd_u32)x & 0x7fu;
    if (ax == 0x7fu) return __builtin_nanf("");
    kfd_u32 exp = (ax >> 3) & 15u;
    kfd_u32 man = ax & 7u;
    float value;
    if (exp == 0u) {
        value = (float)man * (1.0f / 512.0f);
    } else {
        union { kfd_u32 u; float f; } v;
        v.u = ((exp + 120u) << 23) | (man << 20);
        value = v.f;
    }
    union { kfd_u32 u; float f; } r;
    r.f = value;
    r.u |= ((kfd_u32)(x & 0x80u)) << 24;
    return r.f;
}

static inline float kfd_e8m0_half(kfd_u8 b) {
    if (b == 0u) return 0.5f * 5.8774717541114375e-39f;
    union { kfd_u32 u; float f; } x;
    x.u = ((kfd_u32)(b - 1u)) << 23;
    return x.f;
}

static inline kfd_i32 kfd_fp4_val(kfd_u32 q) {
    kfd_u32 mag = q & 7u;
    kfd_i32 v = (mag < 4u) ? (kfd_i32)mag : ((mag == 4u) ? 4 : ((mag == 5u) ? 6 : ((mag == 6u) ? 8 : 12)));
    return (q & 8u) ? -v : v;
}

static inline __attribute__((always_inline)) kfd_u32 kfd_iq4nl_u8x4(kfd_u32 q4) {
    /* Exact 4-lane iq4_nl+128 lookup in 4 instructions via hardware v_perm_b32! */
    kfd_u32 sel  = q4 & 0x07070707u;
    kfd_u32 sb   = (q4 >> 3) & 0x01010101u;
    kfd_u32 lo   = __builtin_amdgcn_perm(0x766a5d4fu, 0x3f2d1801u, sel);
    kfd_u32 hi7  = __builtin_amdgcn_perm(0x71594535u, 0x26190d01u, sel);
    kfd_u32 mask = 0x80808080u - sb;
    return (lo ^ ((lo ^ hi7) & mask)) | (sb << 7);
}

static inline kfd_i32 kfd_iq4nl_val(kfd_u32 q) {
    /* Exact iq4_nl signed-int8 lookup using gfx1151 hardware v_perm_b32 (1-cycle byte mux!) */
    const kfd_u32 idx = q & 15u;
    const kfd_u32 lo = (idx & 8u) ? 0x26190d01u : 0xbfad9881u;
    const kfd_u32 hi = (idx & 8u) ? 0x71594535u : 0xf6eaddcfu;
    const kfd_u32 p  = __builtin_amdgcn_perm(hi, lo, idx & 7u);
    return (kfd_i32)(kfd_i8)(p & 0xffu);
}

static inline void kfd_get_sc_min_k4_u32(kfd_u32 j, kfd_u32 s0, kfd_u32 s1, kfd_u32 s2, kfd_u32 * sc, kfd_u32 * m) {
    const kfd_u32 sh = (j & 3u) * 8u;
    if (j < 4u) {
        *sc = (s0 >> sh) & 63u;
        *m  = (s1 >> sh) & 63u;
    } else {
        kfd_u32 b_j4 = (s2 >> sh) & 0xffu;
        kfd_u32 b_m4 = (s0 >> sh) & 0xffu;
        kfd_u32 b_j  = (s1 >> sh) & 0xffu;
        *sc = (b_j4 & 0x0fu) | ((b_m4 >> 6) << 4);
        *m  = (b_j4 >> 4)    | ((b_j  >> 6) << 4);
    }
}

static inline kfd_u8  kfd_ld_b8_aux0 (__amdgpu_buffer_rsrc_t r, kfd_u32 o) { return (kfd_u8) __builtin_amdgcn_raw_buffer_load_b8  (r, (int)o, 0, KFD_AUX_NORMAL); }
static inline kfd_u8  kfd_ld_b8_aux2 (__amdgpu_buffer_rsrc_t r, kfd_u32 o) { return (kfd_u8) __builtin_amdgcn_raw_buffer_load_b8  (r, (int)o, 0, KFD_AUX_MALL);   }
static inline kfd_u8  kfd_ld_b8_aux4 (__amdgpu_buffer_rsrc_t r, kfd_u32 o) { return (kfd_u8) __builtin_amdgcn_raw_buffer_load_b8  (r, (int)o, 0, KFD_AUX_DLC);    }
static inline kfd_u8  kfd_ld_b8_aux6 (__amdgpu_buffer_rsrc_t r, kfd_u32 o) { return (kfd_u8) __builtin_amdgcn_raw_buffer_load_b8  (r, (int)o, 0, KFD_AUX_STREAM); }

static inline kfd_u16 kfd_ld_b16_aux0(__amdgpu_buffer_rsrc_t r, kfd_u32 o) { return (kfd_u16)__builtin_amdgcn_raw_buffer_load_b16 (r, (int)o, 0, KFD_AUX_NORMAL); }
static inline kfd_u16 kfd_ld_b16_aux2(__amdgpu_buffer_rsrc_t r, kfd_u32 o) { return (kfd_u16)__builtin_amdgcn_raw_buffer_load_b16 (r, (int)o, 0, KFD_AUX_MALL);   }
static inline kfd_u16 kfd_ld_b16_aux4(__amdgpu_buffer_rsrc_t r, kfd_u32 o) { return (kfd_u16)__builtin_amdgcn_raw_buffer_load_b16 (r, (int)o, 0, KFD_AUX_DLC);    }
static inline kfd_u16 kfd_ld_b16_aux6(__amdgpu_buffer_rsrc_t r, kfd_u32 o) { return (kfd_u16)__builtin_amdgcn_raw_buffer_load_b16 (r, (int)o, 0, KFD_AUX_STREAM); }

static inline kfd_u32 kfd_ld_b32_aux0(__amdgpu_buffer_rsrc_t r, kfd_u32 o) { return (kfd_u32)__builtin_amdgcn_raw_buffer_load_b32 (r, (int)o, 0, KFD_AUX_NORMAL); }
static inline kfd_u32 kfd_ld_b32_aux2(__amdgpu_buffer_rsrc_t r, kfd_u32 o) { return (kfd_u32)__builtin_amdgcn_raw_buffer_load_b32 (r, (int)o, 0, KFD_AUX_MALL);   }
static inline kfd_u32 kfd_ld_b32_aux4(__amdgpu_buffer_rsrc_t r, kfd_u32 o) { return (kfd_u32)__builtin_amdgcn_raw_buffer_load_b32 (r, (int)o, 0, KFD_AUX_DLC);    }
static inline kfd_u32 kfd_ld_b32_aux6(__amdgpu_buffer_rsrc_t r, kfd_u32 o) { return (kfd_u32)__builtin_amdgcn_raw_buffer_load_b32 (r, (int)o, 0, KFD_AUX_STREAM); }

static inline kfd_u32x2 kfd_ld_b64_aux0(__amdgpu_buffer_rsrc_t r, kfd_u32 o) { return (kfd_u32x2)__builtin_amdgcn_raw_buffer_load_b64(r, (int)o, 0, KFD_AUX_NORMAL); }
static inline kfd_u32x2 kfd_ld_b64_aux2(__amdgpu_buffer_rsrc_t r, kfd_u32 o) { return (kfd_u32x2)__builtin_amdgcn_raw_buffer_load_b64(r, (int)o, 0, KFD_AUX_MALL);   }
static inline kfd_u32x2 kfd_ld_b64_aux4(__amdgpu_buffer_rsrc_t r, kfd_u32 o) { return (kfd_u32x2)__builtin_amdgcn_raw_buffer_load_b64(r, (int)o, 0, KFD_AUX_DLC);    }
static inline kfd_u32x2 kfd_ld_b64_aux6(__amdgpu_buffer_rsrc_t r, kfd_u32 o) { return (kfd_u32x2)__builtin_amdgcn_raw_buffer_load_b64(r, (int)o, 0, KFD_AUX_STREAM); }

static inline kfd_u32x4 kfd_ld_b128_aux0(__amdgpu_buffer_rsrc_t r, kfd_u32 o) { return (kfd_u32x4)__builtin_amdgcn_raw_buffer_load_b128(r, (int)o, 0, KFD_AUX_NORMAL); }
static inline kfd_u32x4 kfd_ld_b128_aux2(__amdgpu_buffer_rsrc_t r, kfd_u32 o) { return (kfd_u32x4)__builtin_amdgcn_raw_buffer_load_b128(r, (int)o, 0, KFD_AUX_MALL);   }
static inline kfd_u32x4 kfd_ld_b128_aux4(__amdgpu_buffer_rsrc_t r, kfd_u32 o) { return (kfd_u32x4)__builtin_amdgcn_raw_buffer_load_b128(r, (int)o, 0, KFD_AUX_DLC);    }
static inline kfd_u32x4 kfd_ld_b128_aux6(__amdgpu_buffer_rsrc_t r, kfd_u32 o) { return (kfd_u32x4)__builtin_amdgcn_raw_buffer_load_b128(r, (int)o, 0, KFD_AUX_STREAM); }

static inline __attribute__((always_inline)) float kfd_dot4_u8(kfd_u32 u, kfd_f32x4 v) {
    float f0, f1, f2, f3;
    __asm__("v_cvt_f32_ubyte0 %0, %1" : "=v"(f0) : "v"(u));
    __asm__("v_cvt_f32_ubyte1 %0, %1" : "=v"(f1) : "v"(u));
    __asm__("v_cvt_f32_ubyte2 %0, %1" : "=v"(f2) : "v"(u));
    __asm__("v_cvt_f32_ubyte3 %0, %1" : "=v"(f3) : "v"(u));
    return (f0 * v[0] + f1 * v[1]) + (f2 * v[2] + f3 * v[3]);
}

#define KFD_DEFINE_DOT_HELPERS(SFX) \
static inline float kfd_dot_f32_4_##SFX(__amdgpu_buffer_rsrc_t r, kfd_u32 o, const float * x) { \
    kfd_u32x4 w = kfd_ld_b128_##SFX(r, o); \
    kfd_f32x4 xv = *(const kfd_f32x4 *)x; \
    union { kfd_u32 u; float f; } u0={w[0]}, u1={w[1]}, u2={w[2]}, u3={w[3]}; \
    return u0.f * xv[0] + u1.f * xv[1] + u2.f * xv[2] + u3.f * xv[3]; \
} \
static inline float kfd_dot_f16_8_##SFX(__amdgpu_buffer_rsrc_t r, kfd_u32 o, const float * x) { \
    kfd_u32x4 w = kfd_ld_b128_##SFX(r, o); \
    kfd_f32x4 x0 = ((const kfd_f32x4 *)x)[0]; \
    kfd_f32x4 x1 = ((const kfd_f32x4 *)x)[1]; \
    float a = 0.0f; \
    a += kfd_f16_to_f32((kfd_u16)(w[0] & 0xffffu)) * x0[0] + kfd_f16_to_f32((kfd_u16)(w[0] >> 16)) * x0[1]; \
    a += kfd_f16_to_f32((kfd_u16)(w[1] & 0xffffu)) * x0[2] + kfd_f16_to_f32((kfd_u16)(w[1] >> 16)) * x0[3]; \
    a += kfd_f16_to_f32((kfd_u16)(w[2] & 0xffffu)) * x1[0] + kfd_f16_to_f32((kfd_u16)(w[2] >> 16)) * x1[1]; \
    a += kfd_f16_to_f32((kfd_u16)(w[3] & 0xffffu)) * x1[2] + kfd_f16_to_f32((kfd_u16)(w[3] >> 16)) * x1[3]; \
    return a; \
} \
static inline float kfd_dot_bf16_8_##SFX(__amdgpu_buffer_rsrc_t r, kfd_u32 o, const float * x) { \
    kfd_u32x4 w = kfd_ld_b128_##SFX(r, o); \
    kfd_f32x4 x0 = ((const kfd_f32x4 *)x)[0]; \
    kfd_f32x4 x1 = ((const kfd_f32x4 *)x)[1]; \
    float a = 0.0f; \
    a += kfd_bf16_to_f32((kfd_u16)(w[0] & 0xffffu)) * x0[0] + kfd_bf16_to_f32((kfd_u16)(w[0] >> 16)) * x0[1]; \
    a += kfd_bf16_to_f32((kfd_u16)(w[1] & 0xffffu)) * x0[2] + kfd_bf16_to_f32((kfd_u16)(w[1] >> 16)) * x0[3]; \
    a += kfd_bf16_to_f32((kfd_u16)(w[2] & 0xffffu)) * x1[0] + kfd_bf16_to_f32((kfd_u16)(w[2] >> 16)) * x1[1]; \
    a += kfd_bf16_to_f32((kfd_u16)(w[3] & 0xffffu)) * x1[2] + kfd_bf16_to_f32((kfd_u16)(w[3] >> 16)) * x1[3]; \
    return a; \
} \
static inline float kfd_dot_q8_0_blk_##SFX(__amdgpu_buffer_rsrc_t r, kfd_u32 o, const float * x) { \
    float d = kfd_f16_to_f32(kfd_ld_b16_##SFX(r, o)); \
    float a = 0.0f; \
    _Pragma("unroll") \
    for (int g = 0; g < 2; ++g) { \
        kfd_u32x4 qv = kfd_ld_b128_##SFX(r, o + 2u + (kfd_u32)(g * 16)); \
        _Pragma("unroll") \
        for (int i = 0; i < 4; ++i) { \
            kfd_u32 q = qv[i]; \
            kfd_f32x4 xv = ((const kfd_f32x4 *)x)[g * 4 + i]; \
            a += (float)(kfd_i8)(q & 0xffu) * xv[0] + (float)(kfd_i8)((q >> 8) & 0xffu) * xv[1] \
               + (float)(kfd_i8)((q >> 16) & 0xffu) * xv[2] + (float)(kfd_i8)((q >> 24) & 0xffu) * xv[3]; \
        } \
    } \
    return d * a; \
} \
static inline float kfd_dot_q4_0_blk_##SFX(__amdgpu_buffer_rsrc_t r, kfd_u32 o, const float * x) { \
    /* Zero-b8: 1x b16 + 1x b128 + v_cvt_f32_ubyte* */ \
    float d = kfd_f16_to_f32(kfd_ld_b16_##SFX(r, o)); \
    kfd_u32x4 qv = kfd_ld_b128_##SFX(r, o + 2u); \
    float slo = 0.0f, shi = 0.0f, xs = 0.0f; \
    _Pragma("unroll") \
    for (int i = 0; i < 4; ++i) { \
        kfd_f32x4 bl = ((const kfd_f32x4 *)x)[i]; \
        kfd_f32x4 bh = ((const kfd_f32x4 *)x)[i + 4]; \
        kfd_u32 qw = qv[i]; \
        slo += kfd_dot4_u8(qw & 0x0f0f0f0fu, bl); \
        shi += kfd_dot4_u8((qw >> 4) & 0x0f0f0f0fu, bh); \
        xs += ((bl[0] + bl[1]) + (bl[2] + bl[3])) + ((bh[0] + bh[1]) + (bh[2] + bh[3])); \
    } \
    return d * (slo + shi - 8.0f * xs); \
} \
static inline float kfd_dot_q4_1_blk_##SFX(__amdgpu_buffer_rsrc_t r, kfd_u32 o, const float * x) { \
    /* Zero-b8: 1x b32 (d,m) + 1x b128 + v_cvt_f32_ubyte* */ \
    kfd_u32 dm = kfd_ld_b32_##SFX(r, o); \
    float d = kfd_f16_to_f32((kfd_u16)(dm & 0xffffu)); \
    float m = kfd_f16_to_f32((kfd_u16)(dm >> 16)); \
    kfd_u32x4 qv = kfd_ld_b128_##SFX(r, o + 4u); \
    float slo = 0.0f, shi = 0.0f, xs = 0.0f; \
    _Pragma("unroll") \
    for (int i = 0; i < 4; ++i) { \
        kfd_f32x4 bl = ((const kfd_f32x4 *)x)[i]; \
        kfd_f32x4 bh = ((const kfd_f32x4 *)x)[i + 4]; \
        kfd_u32 qw = qv[i]; \
        slo += kfd_dot4_u8(qw & 0x0f0f0f0fu, bl); \
        shi += kfd_dot4_u8((qw >> 4) & 0x0f0f0f0fu, bh); \
        xs += ((bl[0] + bl[1]) + (bl[2] + bl[3])) + ((bh[0] + bh[1]) + (bh[2] + bh[3])); \
    } \
    return d * (slo + shi) + m * xs; \
} \
static inline float kfd_dot_q5_0_blk_##SFX(__amdgpu_buffer_rsrc_t r, kfd_u32 o, const float * x) { \
    /* Zero-b8: 1x b16 + 1x b32 qh + 1x b128 qs + v_cvt_f32_ubyte* */ \
    float d = kfd_f16_to_f32(kfd_ld_b16_##SFX(r, o)); \
    kfd_u32 qh = kfd_ld_b32_##SFX(r, o + 2u); \
    kfd_u32x4 qv = kfd_ld_b128_##SFX(r, o + 6u); \
    float a = 0.0f, xs = 0.0f; \
    _Pragma("unroll") \
    for (int i = 0; i < 4; ++i) { \
        kfd_f32x4 bl = ((const kfd_f32x4 *)x)[i]; \
        kfd_f32x4 bh = ((const kfd_f32x4 *)x)[i + 4]; \
        kfd_u32 qw = qv[i]; \
        kfd_u32 hb_lo = (qh >> (i * 4)) & 0x0fu; \
        kfd_u32 hb_hi = (qh >> (i * 4 + 16)) & 0x0fu; \
        kfd_u32 mlo = ((hb_lo & 1u) << 4) | ((hb_lo & 2u) << 11) | ((hb_lo & 4u) << 18) | ((hb_lo & 8u) << 25); \
        kfd_u32 mhi = ((hb_hi & 1u) << 4) | ((hb_hi & 2u) << 11) | ((hb_hi & 4u) << 18) | ((hb_hi & 8u) << 25); \
        a += kfd_dot4_u8((qw & 0x0f0f0f0fu) | mlo, bl); \
        a += kfd_dot4_u8(((qw >> 4) & 0x0f0f0f0fu) | mhi, bh); \
        xs += ((bl[0] + bl[1]) + (bl[2] + bl[3])) + ((bh[0] + bh[1]) + (bh[2] + bh[3])); \
    } \
    return d * (a - 16.0f * xs); \
} \
static inline float kfd_dot_q5_1_blk_##SFX(__amdgpu_buffer_rsrc_t r, kfd_u32 o, const float * x) { \
    /* Zero-b8: 1x b32 (d,m) + 1x b32 qh + 1x b128 qs + v_cvt_f32_ubyte* */ \
    kfd_u32 dm = kfd_ld_b32_##SFX(r, o); \
    float d = kfd_f16_to_f32((kfd_u16)(dm & 0xffffu)); \
    float m = kfd_f16_to_f32((kfd_u16)(dm >> 16)); \
    kfd_u32 qh = kfd_ld_b32_##SFX(r, o + 4u); \
    kfd_u32x4 qv = kfd_ld_b128_##SFX(r, o + 8u); \
    float a = 0.0f, xs = 0.0f; \
    _Pragma("unroll") \
    for (int i = 0; i < 4; ++i) { \
        kfd_f32x4 bl = ((const kfd_f32x4 *)x)[i]; \
        kfd_f32x4 bh = ((const kfd_f32x4 *)x)[i + 4]; \
        kfd_u32 qw = qv[i]; \
        kfd_u32 hb_lo = (qh >> (i * 4)) & 0x0fu; \
        kfd_u32 hb_hi = (qh >> (i * 4 + 16)) & 0x0fu; \
        kfd_u32 mlo = ((hb_lo & 1u) << 4) | ((hb_lo & 2u) << 11) | ((hb_lo & 4u) << 18) | ((hb_lo & 8u) << 25); \
        kfd_u32 mhi = ((hb_hi & 1u) << 4) | ((hb_hi & 2u) << 11) | ((hb_hi & 4u) << 18) | ((hb_hi & 8u) << 25); \
        a += kfd_dot4_u8((qw & 0x0f0f0f0fu) | mlo, bl); \
        a += kfd_dot4_u8(((qw >> 4) & 0x0f0f0f0fu) | mhi, bh); \
        xs += ((bl[0] + bl[1]) + (bl[2] + bl[3])) + ((bh[0] + bh[1]) + (bh[2] + bh[3])); \
    } \
    return d * a + m * xs; \
} \
static inline float kfd_dot_iq4_nl_blk_##SFX(__amdgpu_buffer_rsrc_t r, kfd_u32 o, const float * x) { \
    /* Zero-b8 + 4-lane packed v_perm_b32 LUT + v_cvt_f32_ubyte* */ \
    float d = kfd_f16_to_f32(kfd_ld_b16_##SFX(r, o)); \
    kfd_u32x4 qv = kfd_ld_b128_##SFX(r, o + 2u); \
    float a = 0.0f, xs = 0.0f; \
    _Pragma("unroll") \
    for (int i = 0; i < 4; ++i) { \
        kfd_u32 qw = qv[i]; \
        kfd_f32x4 bl = ((const kfd_f32x4 *)x)[i]; \
        kfd_f32x4 bh = ((const kfd_f32x4 *)x)[i + 4]; \
        a += kfd_dot4_u8(kfd_iq4nl_u8x4(qw & 0x0f0f0f0fu), bl); \
        a += kfd_dot4_u8(kfd_iq4nl_u8x4((qw >> 4) & 0x0f0f0f0fu), bh); \
        xs += ((bl[0] + bl[1]) + (bl[2] + bl[3])) + ((bh[0] + bh[1]) + (bh[2] + bh[3])); \
    } \
    return d * (a - 128.0f * xs); \
} \
static inline float kfd_dot_mxfp4_blk_##SFX(__amdgpu_buffer_rsrc_t r, kfd_u32 o, const float * x) { \
    /* Vectorized: 1x b8 e8m0 + 1x b128 qs (eliminates 16x b8 loop!) */ \
    float d = kfd_e8m0_half(kfd_ld_b8_##SFX(r, o)); \
    kfd_u32x4 qv = kfd_ld_b128_##SFX(r, o + 1u); \
    float a = 0.0f; \
    _Pragma("unroll") \
    for (int i = 0; i < 4; ++i) { \
        kfd_u32 qw = qv[i]; \
        kfd_f32x4 bl = ((const kfd_f32x4 *)x)[i]; \
        kfd_f32x4 bh = ((const kfd_f32x4 *)x)[i + 4]; \
        a += (float)kfd_fp4_val(qw)       * bl[0] + (float)kfd_fp4_val(qw >> 4)  * bh[0] \
           + (float)kfd_fp4_val(qw >> 8)  * bl[1] + (float)kfd_fp4_val(qw >> 12) * bh[1] \
           + (float)kfd_fp4_val(qw >> 16) * bl[2] + (float)kfd_fp4_val(qw >> 20) * bh[2] \
           + (float)kfd_fp4_val(qw >> 24) * bl[3] + (float)kfd_fp4_val(qw >> 28) * bh[3]; \
    } \
    return d * a; \
} \
static inline float kfd_dot_q4_k_blk_##SFX(__amdgpu_buffer_rsrc_t r, kfd_u32 o, const float * x) { \
    float d    = kfd_f16_to_f32(kfd_ld_b16_##SFX(r, o)); \
    float dmin = kfd_f16_to_f32(kfd_ld_b16_##SFX(r, o + 2u)); \
    kfd_u32 scw0 = kfd_ld_b32_##SFX(r, o + 4u); \
    kfd_u32 scw1 = kfd_ld_b32_##SFX(r, o + 8u); \
    kfd_u32 scw2 = kfd_ld_b32_##SFX(r, o + 12u); \
    float acc = 0.0f; \
    for (int chunk = 0; chunk < 4; ++chunk) { \
        kfd_u32 s0, m0, s1, m1; \
        kfd_get_sc_min_k4_u32((kfd_u32)(chunk * 2),     scw0, scw1, scw2, &s0, &m0); \
        kfd_get_sc_min_k4_u32((kfd_u32)(chunk * 2 + 1), scw0, scw1, scw2, &s1, &m1); \
        float dl0 = d * (float)s0, ml0 = dmin * (float)m0; \
        float dl1 = d * (float)s1, ml1 = dmin * (float)m1; \
        const float * xc = x + chunk * 64; \
        float qs0 = 0.0f, xs0 = 0.0f, qs1 = 0.0f, xs1 = 0.0f; \
        for (int l = 0; l < 32; ++l) { \
            kfd_u32 qb = kfd_ld_b8_##SFX(r, o + 16u + (kfd_u32)(chunk * 32 + l)); \
            qs0 += (float)(qb & 15u) * xc[l];      xs0 += xc[l]; \
            qs1 += (float)(qb >> 4)  * xc[l + 32]; xs1 += xc[l + 32]; \
        } \
        acc += (dl0 * qs0 - ml0 * xs0) + (dl1 * qs1 - ml1 * xs1); \
    } \
    return acc; \
} \
static inline float kfd_dot_q5_k_blk_##SFX(__amdgpu_buffer_rsrc_t r, kfd_u32 o, const float * x) { \
    float d    = kfd_f16_to_f32(kfd_ld_b16_##SFX(r, o)); \
    float dmin = kfd_f16_to_f32(kfd_ld_b16_##SFX(r, o + 2u)); \
    kfd_u32 scw0 = kfd_ld_b32_##SFX(r, o + 4u); \
    kfd_u32 scw1 = kfd_ld_b32_##SFX(r, o + 8u); \
    kfd_u32 scw2 = kfd_ld_b32_##SFX(r, o + 12u); \
    float acc = 0.0f; \
    for (int chunk = 0; chunk < 4; ++chunk) { \
        kfd_u32 s0, m0, s1, m1; \
        kfd_get_sc_min_k4_u32((kfd_u32)(chunk * 2),     scw0, scw1, scw2, &s0, &m0); \
        kfd_get_sc_min_k4_u32((kfd_u32)(chunk * 2 + 1), scw0, scw1, scw2, &s1, &m1); \
        kfd_u32 u1 = 1u << (2 * chunk), u2 = 2u << (2 * chunk); \
        const float * xc = x + chunk * 64; \
        float qs0 = 0.0f, xs0 = 0.0f, qs1 = 0.0f, xs1 = 0.0f; \
        for (int l = 0; l < 32; ++l) { \
            kfd_u32 hb = kfd_ld_b8_##SFX(r, o + 16u + (kfd_u32)l); \
            kfd_u32 qb = kfd_ld_b8_##SFX(r, o + 48u + (kfd_u32)(chunk * 32 + l)); \
            qs0 += (float)((qb & 15u) + ((hb & u1) ? 16u : 0u)) * xc[l];      xs0 += xc[l]; \
            qs1 += (float)((qb >> 4)  + ((hb & u2) ? 16u : 0u)) * xc[l + 32]; xs1 += xc[l + 32]; \
        } \
        acc += (d * (float)s0 * qs0 - dmin * (float)m0 * xs0) + (d * (float)s1 * qs1 - dmin * (float)m1 * xs1); \
    } \
    return acc; \
} \
static inline float kfd_dot_q6_k_blk_##SFX(__amdgpu_buffer_rsrc_t r, kfd_u32 o, const float * x) { \
    float d = kfd_f16_to_f32(kfd_ld_b16_##SFX(r, o + 208u)); \
    float acc = 0.0f; \
    _Pragma("unroll") \
    for (int h = 0; h < 2; ++h) { \
        for (int l = 0; l < 32; ++l) { \
            kfd_u32 ql0 = kfd_ld_b8_##SFX(r, o + (kfd_u32)(h * 64 + l)); \
            kfd_u32 ql1 = kfd_ld_b8_##SFX(r, o + (kfd_u32)(h * 64 + l + 32)); \
            kfd_u32 qh  = kfd_ld_b8_##SFX(r, o + 128u + (kfd_u32)(h * 32 + l)); \
            int q0 = (int)((ql0 & 15u) | (((qh >> 0) & 3u) << 4)) - 32; \
            int q1 = (int)((ql1 & 15u) | (((qh >> 2) & 3u) << 4)) - 32; \
            int q2 = (int)((ql0 >> 4)  | (((qh >> 4) & 3u) << 4)) - 32; \
            int q3 = (int)((ql1 >> 4)  | (((qh >> 6) & 3u) << 4)) - 32; \
            int is = l >> 4; \
            const float * xh = x + h * 128 + l; \
            float sc0 = (float)(kfd_i8)kfd_ld_b8_##SFX(r, o + 192u + (kfd_u32)(h * 8 + is)); \
            float sc1 = (float)(kfd_i8)kfd_ld_b8_##SFX(r, o + 192u + (kfd_u32)(h * 8 + is + 2)); \
            float sc2 = (float)(kfd_i8)kfd_ld_b8_##SFX(r, o + 192u + (kfd_u32)(h * 8 + is + 4)); \
            float sc3 = (float)(kfd_i8)kfd_ld_b8_##SFX(r, o + 192u + (kfd_u32)(h * 8 + is + 6)); \
            acc += d * (sc0 * (float)q0 * xh[0] + sc1 * (float)q1 * xh[32] + sc2 * (float)q2 * xh[64] + sc3 * (float)q3 * xh[96]); \
        } \
    } \
    return acc; \
} \
static inline float kfd_dot_iq4_xs_blk_##SFX(__amdgpu_buffer_rsrc_t r, kfd_u32 o, const float * x) { \
    float d = kfd_f16_to_f32(kfd_ld_b16_##SFX(r, o)); \
    kfd_u32 sh = kfd_ld_b16_##SFX(r, o + 2u); \
    float acc = 0.0f; \
    for (int ib = 0; ib < 8; ++ib) { \
        kfd_u32 sl = kfd_ld_b8_##SFX(r, o + 4u + (kfd_u32)(ib >> 1)); \
        kfd_u32 ls = ((sl >> (4 * (ib & 1))) & 15u) | (((sh >> (2 * ib)) & 3u) << 4); \
        float dl = d * (float)((int)ls - 32); \
        const float * xi = x + ib * 32; \
        float s = 0.0f; \
        for (int l = 0; l < 16; ++l) { \
            kfd_u32 q = kfd_ld_b8_##SFX(r, o + 8u + (kfd_u32)(ib * 16 + l)); \
            s += (float)kfd_iq4nl_val(q & 15u) * xi[l] + (float)kfd_iq4nl_val(q >> 4) * xi[l + 16]; \
        } \
        acc += dl * s; \
    } \
    return acc; \
}

/* Lane-parallel 256-elem superblock decoders (8 lanes/block -> 100% wave32 active at K>=1024!)
 * Each lane processes `sb = lane & 7` (32 elems/lane) with coalesced b128/b32 loads! */
#define KFD_DEFINE_SB8_HELPERS(SFX) \
static inline float kfd_dot_q4_k_sb8_##SFX(__amdgpu_buffer_rsrc_t r, kfd_u32 o, kfd_u32 sb, const float * x_blk) { \
    /* Zero-overfetch: 1x header b128 + 1x qs b128 per lane (down from 6 loads!) + v_cvt_f32_ubyte* */ \
    kfd_u32 chunk = sb >> 1; \
    kfd_u32 half  = sb & 1u; \
    kfd_u32x4 hv  = kfd_ld_b128_##SFX(r, o); \
    kfd_u32x4 qv  = kfd_ld_b128_##SFX(r, o + 16u + chunk * 32u + half * 16u); \
    const float * xc = x_blk + chunk * 64u + half * 16u; \
    float slo = 0.0f, shi = 0.0f, blo = 0.0f, bhi = 0.0f; \
    _Pragma("unroll") \
    for (int i = 0; i < 4; ++i) { \
        kfd_f32x4 bl = *(const kfd_f32x4 *)(xc + i * 4); \
        kfd_f32x4 bh = *(const kfd_f32x4 *)(xc + 32 + i * 4); \
        kfd_u32 qw = qv[i]; \
        slo += kfd_dot4_u8(qw & 0x0f0f0f0fu, bl); \
        shi += kfd_dot4_u8((qw >> 4) & 0x0f0f0f0fu, bh); \
        blo += (bl[0] + bl[1]) + (bl[2] + bl[3]); \
        bhi += (bh[0] + bh[1]) + (bh[2] + bh[3]); \
    } \
    kfd_u32 s0, m0, s1, m1; \
    kfd_get_sc_min_k4_u32(chunk * 2u,      hv[1], hv[2], hv[3], &s0, &m0); \
    kfd_get_sc_min_k4_u32(chunk * 2u + 1u, hv[1], hv[2], hv[3], &s1, &m1); \
    float d    = kfd_f16_to_f32((kfd_u16)(hv[0] & 0xffffu)); \
    float dmin = kfd_f16_to_f32((kfd_u16)(hv[0] >> 16)); \
    return d * ((float)s0 * slo + (float)s1 * shi) - dmin * ((float)m0 * blo + (float)m1 * bhi); \
} \
static inline float kfd_dot_q5_k_sb8_##SFX(__amdgpu_buffer_rsrc_t r, kfd_u32 o, kfd_u32 sb, const float * x_blk) { \
    /* Zero-overfetch: 1x header b128 + 1x qh b128 + 1x qs b128 per lane (down from 8 loads!) */ \
    kfd_u32 chunk = sb >> 1; \
    kfd_u32 half  = sb & 1u; \
    kfd_u32 sh1   = chunk * 2u; \
    kfd_u32x4 hv  = kfd_ld_b128_##SFX(r, o); \
    kfd_u32x4 qhv = kfd_ld_b128_##SFX(r, o + 16u + half * 16u); \
    kfd_u32x4 qsv = kfd_ld_b128_##SFX(r, o + 48u + chunk * 32u + half * 16u); \
    const float * xc = x_blk + chunk * 64u + half * 16u; \
    float slo = 0.0f, shi = 0.0f, blo = 0.0f, bhi = 0.0f; \
    _Pragma("unroll") \
    for (int i = 0; i < 4; ++i) { \
        kfd_f32x4 bl = *(const kfd_f32x4 *)(xc + i * 4); \
        kfd_f32x4 bh = *(const kfd_f32x4 *)(xc + 32 + i * 4); \
        kfd_u32 qw = qsv[i]; \
        kfd_u32 hs = qhv[i] >> sh1; \
        slo += kfd_dot4_u8((qw & 0x0f0f0f0fu) | ((hs & 0x01010101u) << 4), bl); \
        shi += kfd_dot4_u8(((qw >> 4) & 0x0f0f0f0fu) | ((hs & 0x02020202u) << 3), bh); \
        blo += (bl[0] + bl[1]) + (bl[2] + bl[3]); \
        bhi += (bh[0] + bh[1]) + (bh[2] + bh[3]); \
    } \
    kfd_u32 s0, m0, s1, m1; \
    kfd_get_sc_min_k4_u32(chunk * 2u,      hv[1], hv[2], hv[3], &s0, &m0); \
    kfd_get_sc_min_k4_u32(chunk * 2u + 1u, hv[1], hv[2], hv[3], &s1, &m1); \
    float d    = kfd_f16_to_f32((kfd_u16)(hv[0] & 0xffffu)); \
    float dmin = kfd_f16_to_f32((kfd_u16)(hv[0] >> 16)); \
    return d * ((float)s0 * slo + (float)s1 * shi) - dmin * ((float)m0 * blo + (float)m1 * bhi); \
} \
static inline float kfd_dot_q6_k_sb8_##SFX(__amdgpu_buffer_rsrc_t r, kfd_u32 o, kfd_u32 sb, const float * x_blk) { \
    /* Zero-overfetch: 1x ql b128 + 1x qh b128 + 1x sc b64 + 1x d b16 (down from 7 loads, 0% overlap!) */ \
    kfd_u32 h     = sb >> 2; \
    kfd_u32 grp   = (sb >> 1) & 1u; \
    kfd_u32 is    = sb & 1u; \
    kfd_u32x4 qlv = kfd_ld_b128_##SFX(r, o + h * 64u + grp * 32u + is * 16u); \
    kfd_u32x4 qhv = kfd_ld_b128_##SFX(r, o + 128u + h * 32u + is * 16u); \
    kfd_u32x2 scv = kfd_ld_b64_##SFX(r, o + 192u + h * 8u); \
    kfd_u16   d16 = kfd_ld_b16_##SFX(r, o + 208u); \
    kfd_u32 qh_sh = grp * 2u; \
    kfd_u32 sc_sh = (is + grp * 2u) * 8u; \
    const float * xc = x_blk + h * 128u + grp * 32u + is * 16u; \
    float slo = 0.0f, shi = 0.0f, blo = 0.0f, bhi = 0.0f; \
    _Pragma("unroll") \
    for (int i = 0; i < 4; ++i) { \
        kfd_f32x4 bl = *(const kfd_f32x4 *)(xc + i * 4); \
        kfd_f32x4 bh = *(const kfd_f32x4 *)(xc + 64 + i * 4); \
        kfd_u32 qs = qhv[i] >> qh_sh; \
        kfd_u32 qw = qlv[i]; \
        slo += kfd_dot4_u8((qw & 0x0f0f0f0fu) | ((qs << 4) & 0x30303030u), bl); \
        shi += kfd_dot4_u8(((qw >> 4) & 0x0f0f0f0fu) | (qs & 0x30303030u), bh); \
        blo += (bl[0] + bl[1]) + (bl[2] + bl[3]); \
        bhi += (bh[0] + bh[1]) + (bh[2] + bh[3]); \
    } \
    float d   = kfd_f16_to_f32(d16); \
    float sc0 = (float)(kfd_i8)(scv[0] >> sc_sh); \
    float sc1 = (float)(kfd_i8)(scv[1] >> sc_sh); \
    return d * (sc0 * (slo - 32.0f * blo) + sc1 * (shi - 32.0f * bhi)); \
} \
static inline float kfd_dot_iq4_xs_sb8_##SFX(__amdgpu_buffer_rsrc_t r, kfd_u32 o, kfd_u32 ib, const float * x_blk) { \
    /* 1x b64 header + 1x b128 qs + 4-lane packed v_perm_b32 LUT + v_cvt_f32_ubyte* */ \
    kfd_u32x2 hv  = kfd_ld_b64_##SFX(r, o); \
    kfd_u32x4 qv  = kfd_ld_b128_##SFX(r, o + 8u + ib * 16u); \
    kfd_u32 ls    = ((hv[1] >> (4u * ib)) & 15u) | (((hv[0] >> (16u + 2u * ib)) & 3u) << 4); \
    float dl      = kfd_f16_to_f32((kfd_u16)(hv[0] & 0xffffu)) * (float)((int)ls - 32); \
    const kfd_f32x4 * xf = (const kfd_f32x4 *)(x_blk + ib * 32u); \
    float s = 0.0f, xs = 0.0f; \
    _Pragma("unroll") \
    for (int i = 0; i < 4; ++i) { \
        kfd_u32 w = qv[i]; \
        kfd_f32x4 xlo = xf[i]; \
        kfd_f32x4 xhi = xf[i + 4]; \
        s += kfd_dot4_u8(kfd_iq4nl_u8x4(w & 0x0f0f0f0fu), xlo); \
        s += kfd_dot4_u8(kfd_iq4nl_u8x4((w >> 4) & 0x0f0f0f0fu), xhi); \
        xs += ((xlo[0] + xlo[1]) + (xlo[2] + xlo[3])) + ((xhi[0] + xhi[1]) + (xhi[2] + xhi[3])); \
    } \
    return dl * (s - 128.0f * xs); \
} \
static inline void kfd_dot_iq4_xs_sb8_pair_##SFX(__amdgpu_buffer_rsrc_t rg, __amdgpu_buffer_rsrc_t ru, kfd_u32 o, kfd_u32 ib, const float * x_blk, float * ag, float * au) { \
    /* Issue gate+up b64+b128 TOGETHER, share x & bsum_ across BOTH matrices! */ \
    kfd_u32x2 hg = kfd_ld_b64_##SFX(rg, o); \
    kfd_u32x4 qg = kfd_ld_b128_##SFX(rg, o + 8u + ib * 16u); \
    kfd_u32x2 hu = kfd_ld_b64_##SFX(ru, o); \
    kfd_u32x4 qu = kfd_ld_b128_##SFX(ru, o + 8u + ib * 16u); \
    __builtin_amdgcn_sched_barrier(0); \
    kfd_u32 lsg = ((hg[1] >> (4u * ib)) & 15u) | (((hg[0] >> (16u + 2u * ib)) & 3u) << 4); \
    kfd_u32 lsu = ((hu[1] >> (4u * ib)) & 15u) | (((hu[0] >> (16u + 2u * ib)) & 3u) << 4); \
    float dlg = kfd_f16_to_f32((kfd_u16)(hg[0] & 0xffffu)) * (float)((int)lsg - 32); \
    float dlu = kfd_f16_to_f32((kfd_u16)(hu[0] & 0xffffu)) * (float)((int)lsu - 32); \
    const kfd_f32x4 * xf = (const kfd_f32x4 *)(x_blk + ib * 32u); \
    float sg = 0.0f, su = 0.0f, xs = 0.0f; \
    _Pragma("unroll") \
    for (int i = 0; i < 4; ++i) { \
        kfd_f32x4 xlo = xf[i]; \
        kfd_f32x4 xhi = xf[i + 4]; \
        kfd_u32 wg = qg[i], wu = qu[i]; \
        sg += kfd_dot4_u8(kfd_iq4nl_u8x4(wg & 0x0f0f0f0fu), xlo) + kfd_dot4_u8(kfd_iq4nl_u8x4((wg >> 4) & 0x0f0f0f0fu), xhi); \
        su += kfd_dot4_u8(kfd_iq4nl_u8x4(wu & 0x0f0f0f0fu), xlo) + kfd_dot4_u8(kfd_iq4nl_u8x4((wu >> 4) & 0x0f0f0f0fu), xhi); \
        xs += ((xlo[0] + xlo[1]) + (xlo[2] + xlo[3])) + ((xhi[0] + xhi[1]) + (xhi[2] + xhi[3])); \
    } \
    float b128 = 128.0f * xs; \
    *ag += dlg * (sg - b128); \
    *au += dlu * (su - b128); \
} \
static inline float kfd_dot_q2_k_sb8_##SFX(__amdgpu_buffer_rsrc_t r, kfd_u32 o, kfd_u32 sb, const float * x_blk) { \
    kfd_u32 dd   = kfd_ld_b32_##SFX(r, o + 80u); \
    float d      = kfd_f16_to_f32((kfd_u16)(dd & 0xffffu)); \
    float dmin   = kfd_f16_to_f32((kfd_u16)(dd >> 16)); \
    kfd_u32 h    = sb >> 2; \
    kfd_u32 j4   = sb & 3u; \
    kfd_u32 sc16 = kfd_ld_b16_##SFX(r, o + h * 8u + j4 * 2u); \
    kfd_u32 sc0  = sc16 & 0xffu, sc1 = sc16 >> 8; \
    float dl0 = d * (float)(sc0 & 15u), ml0 = dmin * (float)(sc0 >> 4); \
    float dl1 = d * (float)(sc1 & 15u), ml1 = dmin * (float)(sc1 >> 4); \
    kfd_u32 qsh = 2u * j4; \
    kfd_u32 qoff = o + 16u + h * 32u; \
    const kfd_f32x4 * xf = (const kfd_f32x4 *)(x_blk + sb * 32u); \
    float qs0 = 0.0f, xs0 = 0.0f, qs1 = 0.0f, xs1 = 0.0f; \
    { \
        kfd_u32x4 qv = kfd_ld_b128_##SFX(r, qoff); \
        _Pragma("unroll") \
        for (int i = 0; i < 4; ++i) { \
            kfd_u32 w = qv[i]; \
            kfd_f32x4 xv = xf[i]; \
            qs0 += (float)((w >> qsh) & 3u) * xv[0] + (float)((w >> (qsh + 8u)) & 3u) * xv[1] \
                 + (float)((w >> (qsh + 16u)) & 3u) * xv[2] + (float)((w >> (qsh + 24u)) & 3u) * xv[3]; \
            xs0 += (xv[0] + xv[1]) + (xv[2] + xv[3]); \
        } \
    } \
    { \
        kfd_u32x4 qv = kfd_ld_b128_##SFX(r, qoff + 16u); \
        _Pragma("unroll") \
        for (int i = 0; i < 4; ++i) { \
            kfd_u32 w = qv[i]; \
            kfd_f32x4 xv = xf[i + 4]; \
            qs1 += (float)((w >> qsh) & 3u) * xv[0] + (float)((w >> (qsh + 8u)) & 3u) * xv[1] \
                 + (float)((w >> (qsh + 16u)) & 3u) * xv[2] + (float)((w >> (qsh + 24u)) & 3u) * xv[3]; \
            xs1 += (xv[0] + xv[1]) + (xv[2] + xv[3]); \
        } \
    } \
    return (dl0 * qs0 - ml0 * xs0) + (dl1 * qs1 - ml1 * xs1); \
} \
static inline float kfd_dot_q3_k_sb8_##SFX(__amdgpu_buffer_rsrc_t r, kfd_u32 o, kfd_u32 sb, const float * x_blk) { \
    float d      = kfd_f16_to_f32(kfd_ld_b16_##SFX(r, o + 108u)); \
    kfd_u32 aux0 = kfd_ld_b32_##SFX(r, o + 96u); \
    kfd_u32 aux1 = kfd_ld_b32_##SFX(r, o + 100u); \
    kfd_u32 tmp  = kfd_ld_b32_##SFX(r, o + 104u); \
    kfd_u32 km1 = 0x03030303u, km2 = 0x0f0f0f0fu; \
    kfd_u32 a0 = (aux0 & km2) | (((tmp >> 0) & km1) << 4); \
    kfd_u32 a1 = (aux1 & km2) | (((tmp >> 2) & km1) << 4); \
    kfd_u32 a2 = ((aux0 >> 4) & km2) | (((tmp >> 4) & km1) << 4); \
    kfd_u32 a3 = ((aux1 >> 4) & km2) | (((tmp >> 6) & km1) << 4); \
    kfd_u32 h = sb >> 2, j4 = sb & 3u; \
    kfd_u32 g0 = h * 8u + j4 * 2u; \
    kfd_u32 w0 = (g0 < 4u) ? a0 : (g0 < 8u) ? a1 : (g0 < 12u) ? a2 : a3; \
    kfd_u32 g1 = g0 + 1u; \
    kfd_u32 w1 = (g1 < 4u) ? a0 : (g1 < 8u) ? a1 : (g1 < 12u) ? a2 : a3; \
    float sc0 = (float)((kfd_i32)(kfd_i8)((w0 >> (8u * (g0 & 3u))) & 0xffu) - 32); \
    float sc1 = (float)((kfd_i32)(kfd_i8)((w1 >> (8u * (g1 & 3u))) & 0xffu) - 32); \
    kfd_u32 qsh = 2u * j4; \
    kfd_u32 qoff = o + 32u + h * 32u; \
    const kfd_f32x4 * xf = (const kfd_f32x4 *)(x_blk + sb * 32u); \
    float s0 = 0.0f, s1 = 0.0f; \
    { \
        kfd_u32x4 hm = kfd_ld_b128_##SFX(r, o); \
        kfd_u32x4 qv = kfd_ld_b128_##SFX(r, qoff); \
        _Pragma("unroll") \
        for (int i = 0; i < 4; ++i) { \
            kfd_u32 qw = qv[i], hw = hm[i]; \
            kfd_f32x4 xv = xf[i]; \
            _Pragma("unroll") \
            for (int b = 0; b < 4; ++b) { \
                kfd_u32 sh = (kfd_u32)(b * 8); \
                kfd_i32 qv2 = (kfd_i32)((qw >> (sh + qsh)) & 3u) - (((hw >> (sh + sb)) & 1u) ? 0 : 4); \
                s0 += (float)qv2 * xv[b]; \
            } \
        } \
    } \
    { \
        kfd_u32x4 hm = kfd_ld_b128_##SFX(r, o + 16u); \
        kfd_u32x4 qv = kfd_ld_b128_##SFX(r, qoff + 16u); \
        _Pragma("unroll") \
        for (int i = 0; i < 4; ++i) { \
            kfd_u32 qw = qv[i], hw = hm[i]; \
            kfd_f32x4 xv = xf[i + 4]; \
            _Pragma("unroll") \
            for (int b = 0; b < 4; ++b) { \
                kfd_u32 sh = (kfd_u32)(b * 8); \
                kfd_i32 qv2 = (kfd_i32)((qw >> (sh + qsh)) & 3u) - (((hw >> (sh + sb)) & 1u) ? 0 : 4); \
                s1 += (float)qv2 * xv[b]; \
            } \
        } \
    } \
    return d * (sc0 * s0 + sc1 * s1); \
} \
static inline float kfd_dot_tq2_0_sb8_##SFX(__amdgpu_buffer_rsrc_t r, kfd_u32 o, kfd_u32 sb, const float * x_blk) { \
    /* Zero-overfetch: 1x qs b64 + 1x d b16 per lane (down from 4x overfetch!) + v_cvt_f32_ubyte* */ \
    kfd_u32 ch  = sb >> 2; \
    kfd_u32 pos = (sb & 3u) * 8u; \
    kfd_u32x2 q = kfd_ld_b64_##SFX(r, o + ch * 32u + pos); \
    kfd_u16 d16 = kfd_ld_b16_##SFX(r, o + 64u); \
    const float * xc = x_blk + ch * 128u + pos; \
    float qs = 0.0f, xs = 0.0f; \
    _Pragma("unroll") \
    for (int sl = 0; sl < 4; ++sl) { \
        kfd_u32 sh = (kfd_u32)(sl * 2); \
        _Pragma("unroll") \
        for (int w = 0; w < 2; ++w) { \
            kfd_f32x4 xv = *(const kfd_f32x4 *)(xc + sl * 32 + w * 4); \
            qs += kfd_dot4_u8((q[w] >> sh) & 0x03030303u, xv); \
            xs += (xv[0] + xv[1]) + (xv[2] + xv[3]); \
        } \
    } \
    return kfd_f16_to_f32(d16) * (qs - xs); \
} \
static inline float kfd_dot_tq1_0_sb8_##SFX(__amdgpu_buffer_rsrc_t r, kfd_u32 o, kfd_u32 sb, const float * x_blk) { \
    float d = kfd_f16_to_f32(kfd_ld_b16_##SFX(r, o + 52u)); \
    const float * xc = x_blk + sb * 32u; \
    float acc = 0.0f; \
    kfd_u32 j0 = sb * 32u; \
    for (kfd_u32 m = 0u; m < 32u; ++m) { \
        kfd_u32 j = j0 + m; \
        kfd_u8 bq; \
        if (j < 160u) { \
            kfd_u32 n = j >> 5; \
            kfd_u32 p3 = (n == 0u) ? 1u : (n == 1u) ? 3u : (n == 2u) ? 9u : (n == 3u) ? 27u : 81u; \
            bq = (kfd_u8)(kfd_ld_b8_##SFX(r, o + (j & 31u)) * p3); \
        } else if (j < 240u) { \
            kfd_u32 jj = j - 160u; \
            kfd_u32 n = jj >> 4; \
            kfd_u32 p3 = (n == 0u) ? 1u : (n == 1u) ? 3u : (n == 2u) ? 9u : (n == 3u) ? 27u : 81u; \
            bq = (kfd_u8)(kfd_ld_b8_##SFX(r, o + 32u + (jj & 15u)) * p3); \
        } else { \
            kfd_u32 jj = j - 240u; \
            kfd_u32 n = jj >> 2; \
            kfd_u32 p3 = (n == 0u) ? 1u : (n == 1u) ? 3u : (n == 2u) ? 9u : (n == 3u) ? 27u : 81u; \
            bq = (kfd_u8)(kfd_ld_b8_##SFX(r, o + 48u + (jj & 3u)) * p3); \
        } \
        kfd_i32 xi = (kfd_i32)(((kfd_u32)bq * 3u) >> 8); \
        acc += ((float)xi - 1.0f) * xc[m]; \
    } \
    return d * acc; \
} \
static inline float kfd_dot_f8_e4m3_blk_##SFX(__amdgpu_buffer_rsrc_t r, kfd_u32 o, const float * x) { \
    float a = 0.0f; \
    _Pragma("unroll") \
    for (int g = 0; g < 2; ++g) { \
        kfd_u32x4 qv = kfd_ld_b128_##SFX(r, o + (kfd_u32)(g * 16)); \
        _Pragma("unroll") \
        for (int i = 0; i < 4; ++i) { \
            kfd_u32 w = qv[i]; \
            kfd_f32x4 xv = ((const kfd_f32x4 *)x)[g * 4 + i]; \
            a += kfd_f8_e4m3_to_f32((kfd_u8)(w & 0xffu)) * xv[0] \
               + kfd_f8_e4m3_to_f32((kfd_u8)((w >> 8) & 0xffu)) * xv[1] \
               + kfd_f8_e4m3_to_f32((kfd_u8)((w >> 16) & 0xffu)) * xv[2] \
               + kfd_f8_e4m3_to_f32((kfd_u8)(w >> 24)) * xv[3]; \
        } \
    } \
    return a; \
} \
static inline float kfd_dot_nvfp4_sb4_##SFX(__amdgpu_buffer_rsrc_t r, kfd_u32 o, kfd_u32 sub, const float * x_blk) { \
    /* Vectorized: 1x b8 ue4m3 + 1x b64 qs (eliminates 8x b8 loop!) */ \
    float d = kfd_ue4m3_to_f32(kfd_ld_b8_##SFX(r, o + sub)); \
    kfd_u32x2 q = kfd_ld_b64_##SFX(r, o + 4u + sub * 8u); \
    const float * xs = x_blk + sub * 16u; \
    float a = 0.0f; \
    _Pragma("unroll") \
    for (int w = 0; w < 2; ++w) { \
        kfd_u32 qw = q[w]; \
        kfd_f32x4 bl = ((const kfd_f32x4 *)xs)[w]; \
        kfd_f32x4 bh = ((const kfd_f32x4 *)xs)[w + 2]; \
        a += (float)kfd_fp4_val(qw)       * bl[0] + (float)kfd_fp4_val(qw >> 4)  * bh[0] \
           + (float)kfd_fp4_val(qw >> 8)  * bl[1] + (float)kfd_fp4_val(qw >> 12) * bh[1] \
           + (float)kfd_fp4_val(qw >> 16) * bl[2] + (float)kfd_fp4_val(qw >> 20) * bh[2] \
           + (float)kfd_fp4_val(qw >> 24) * bl[3] + (float)kfd_fp4_val(qw >> 28) * bh[3]; \
    } \
    return d * a; \
} \
static inline float kfd_dot_q1_0_sb4_##SFX(__amdgpu_buffer_rsrc_t r, kfd_u32 o, kfd_u32 sb, const float * x_blk) { \
    float d = kfd_f16_to_f32(kfd_ld_b16_##SFX(r, o)); \
    kfd_u32 qw = kfd_ld_b32_##SFX(r, o + 2u + sb * 4u); \
    const float * xs = x_blk + sb * 32u; \
    float s = 0.0f; \
    _Pragma("unroll") \
    for (int b = 0; b < 32; ++b) { \
        s += ((qw >> b) & 1u) ? xs[b] : -xs[b]; \
    } \
    return d * s; \
} \
static inline float kfd_dot_q2_0_sb2_##SFX(__amdgpu_buffer_rsrc_t r, kfd_u32 o, kfd_u32 sb, const float * x_blk) { \
    /* Zero-b8: 1x b16 + 1x b64 qs + v_cvt_f32_ubyte* */ \
    float d = kfd_f16_to_f32(kfd_ld_b16_##SFX(r, o)); \
    kfd_u32x2 q = kfd_ld_b64_##SFX(r, o + 2u + sb * 8u); \
    const kfd_f32x4 * xf = (const kfd_f32x4 *)(x_blk + sb * 32u); \
    float qs = 0.0f, xs = 0.0f; \
    _Pragma("unroll") \
    for (int w = 0; w < 2; ++w) { \
        kfd_u32 qw = q[w]; \
        _Pragma("unroll") \
        for (int b = 0; b < 4; ++b) { \
            kfd_u32 byte = (qw >> (b * 8)) & 0xffu; \
            kfd_u32 packed = (byte & 3u) | (((byte >> 2) & 3u) << 8) | (((byte >> 4) & 3u) << 16) | ((byte >> 6) << 24); \
            kfd_f32x4 xv = xf[w * 4 + b]; \
            qs += kfd_dot4_u8(packed, xv); \
            xs += (xv[0] + xv[1]) + (xv[2] + xv[3]); \
        } \
    } \
    return d * (qs - xs); \
} \
static inline float kfd_dot_ptq1_0_sb4_##SFX(__amdgpu_buffer_rsrc_t r, kfd_u32 o, kfd_u32 sb, const float * x_blk) { \
    float d = kfd_f16_to_f32(kfd_ld_b16_##SFX(r, o + 26u)); \
    const float * xc = x_blk + sb * 32u; \
    float acc = 0.0f; \
    kfd_u32 j0 = sb * 32u; \
    for (kfd_u32 m = 0u; m < 32u; ++m) { \
        kfd_u32 j = j0 + m; \
        kfd_u8 bq; \
        if (j < 80u) { \
            kfd_u32 n = j >> 4; \
            kfd_u32 p3 = (n == 0u) ? 1u : (n == 1u) ? 3u : (n == 2u) ? 9u : (n == 3u) ? 27u : 81u; \
            bq = (kfd_u8)(kfd_ld_b8_##SFX(r, o + (j & 15u)) * p3); \
        } else if (j < 120u) { \
            kfd_u32 jj = j - 80u; \
            kfd_u32 n = jj >> 3; \
            kfd_u32 p3 = (n == 0u) ? 1u : (n == 1u) ? 3u : (n == 2u) ? 9u : (n == 3u) ? 27u : 81u; \
            bq = (kfd_u8)(kfd_ld_b8_##SFX(r, o + 16u + (jj & 7u)) * p3); \
        } else { \
            kfd_u32 jj = j - 120u; \
            kfd_u32 n = jj >> 1; \
            kfd_u32 p3 = (n == 0u) ? 1u : (n == 1u) ? 3u : (n == 2u) ? 9u : (n == 3u) ? 27u : 81u; \
            bq = (kfd_u8)(kfd_ld_b8_##SFX(r, o + 24u + (jj & 1u)) * p3); \
        } \
        kfd_i32 xi = (kfd_i32)(((kfd_u32)bq * 3u) >> 8); \
        acc += ((float)xi - 1.0f) * xc[m]; \
    } \
    return d * acc; \
}

/* Pre-loaded x-reuse helper for multi-row BF16/F16 GEMV (loads x ONCE, dots R rows!) */
#define KFD_DEFINE_R2_HELPERS(SFX) \
static inline void kfd_dot_bf16_8_r2_##SFX(__amdgpu_buffer_rsrc_t r, kfd_u32 o0, kfd_u32 o1, const float * x, float * a0, float * a1) { \
    kfd_u32x4 w0 = kfd_ld_b128_##SFX(r, o0); \
    kfd_u32x4 w1 = kfd_ld_b128_##SFX(r, o1); \
    kfd_f32x4 x0 = ((const kfd_f32x4 *)x)[0]; \
    kfd_f32x4 x1 = ((const kfd_f32x4 *)x)[1]; \
    float s0 = *a0, s1 = *a1; \
    s0 += kfd_bf16_to_f32((kfd_u16)(w0[0] & 0xffffu)) * x0[0] + kfd_bf16_to_f32((kfd_u16)(w0[0] >> 16)) * x0[1]; \
    s0 += kfd_bf16_to_f32((kfd_u16)(w0[1] & 0xffffu)) * x0[2] + kfd_bf16_to_f32((kfd_u16)(w0[1] >> 16)) * x0[3]; \
    s0 += kfd_bf16_to_f32((kfd_u16)(w0[2] & 0xffffu)) * x1[0] + kfd_bf16_to_f32((kfd_u16)(w0[2] >> 16)) * x1[1]; \
    s0 += kfd_bf16_to_f32((kfd_u16)(w0[3] & 0xffffu)) * x1[2] + kfd_bf16_to_f32((kfd_u16)(w0[3] >> 16)) * x1[3]; \
    s1 += kfd_bf16_to_f32((kfd_u16)(w1[0] & 0xffffu)) * x0[0] + kfd_bf16_to_f32((kfd_u16)(w1[0] >> 16)) * x0[1]; \
    s1 += kfd_bf16_to_f32((kfd_u16)(w1[1] & 0xffffu)) * x0[2] + kfd_bf16_to_f32((kfd_u16)(w1[1] >> 16)) * x0[3]; \
    s1 += kfd_bf16_to_f32((kfd_u16)(w1[2] & 0xffffu)) * x1[0] + kfd_bf16_to_f32((kfd_u16)(w1[2] >> 16)) * x1[1]; \
    s1 += kfd_bf16_to_f32((kfd_u16)(w1[3] & 0xffffu)) * x1[2] + kfd_bf16_to_f32((kfd_u16)(w1[3] >> 16)) * x1[3]; \
    *a0 = s0; *a1 = s1; \
} \
static inline void kfd_dot_f16_8_r2_##SFX(__amdgpu_buffer_rsrc_t r, kfd_u32 o0, kfd_u32 o1, const float * x, float * a0, float * a1) { \
    kfd_u32x4 w0 = kfd_ld_b128_##SFX(r, o0); \
    kfd_u32x4 w1 = kfd_ld_b128_##SFX(r, o1); \
    kfd_f32x4 x0 = ((const kfd_f32x4 *)x)[0]; \
    kfd_f32x4 x1 = ((const kfd_f32x4 *)x)[1]; \
    float s0 = *a0, s1 = *a1; \
    s0 += kfd_f16_to_f32((kfd_u16)(w0[0] & 0xffffu)) * x0[0] + kfd_f16_to_f32((kfd_u16)(w0[0] >> 16)) * x0[1]; \
    s0 += kfd_f16_to_f32((kfd_u16)(w0[1] & 0xffffu)) * x0[2] + kfd_f16_to_f32((kfd_u16)(w0[1] >> 16)) * x0[3]; \
    s0 += kfd_f16_to_f32((kfd_u16)(w0[2] & 0xffffu)) * x1[0] + kfd_f16_to_f32((kfd_u16)(w0[2] >> 16)) * x1[1]; \
    s0 += kfd_f16_to_f32((kfd_u16)(w0[3] & 0xffffu)) * x1[2] + kfd_f16_to_f32((kfd_u16)(w0[3] >> 16)) * x1[3]; \
    s1 += kfd_f16_to_f32((kfd_u16)(w1[0] & 0xffffu)) * x0[0] + kfd_f16_to_f32((kfd_u16)(w1[0] >> 16)) * x0[1]; \
    s1 += kfd_f16_to_f32((kfd_u16)(w1[1] & 0xffffu)) * x0[2] + kfd_f16_to_f32((kfd_u16)(w1[1] >> 16)) * x0[3]; \
    s1 += kfd_f16_to_f32((kfd_u16)(w1[2] & 0xffffu)) * x1[0] + kfd_f16_to_f32((kfd_u16)(w1[2] >> 16)) * x1[1]; \
    s1 += kfd_f16_to_f32((kfd_u16)(w1[3] & 0xffffu)) * x1[2] + kfd_f16_to_f32((kfd_u16)(w1[3] >> 16)) * x1[3]; \
    *a0 = s0; *a1 = s1; \
} \
static inline void kfd_dot_iq4_xs_sb8_r2_##SFX(__amdgpu_buffer_rsrc_t r, kfd_u32 o0, kfd_u32 o1, kfd_u32 ib, const float * x_blk, float * a0, float * a1) { \
    const kfd_f32x4 * xf = (const kfd_f32x4 *)(x_blk + ib * 32u); \
    kfd_u32 dsh0 = kfd_ld_b32_##SFX(r, o0), slw0 = kfd_ld_b32_##SFX(r, o0 + 4u); \
    kfd_u32 dsh1 = kfd_ld_b32_##SFX(r, o1), slw1 = kfd_ld_b32_##SFX(r, o1 + 4u); \
    kfd_u32x4 qv0 = kfd_ld_b128_##SFX(r, o0 + 8u + ib * 16u); \
    kfd_u32x4 qv1 = kfd_ld_b128_##SFX(r, o1 + 8u + ib * 16u); \
    kfd_u32 sh0 = dsh0 >> 16, sl0 = (slw0 >> ((ib >> 1) * 8u)) & 0xffu; \
    kfd_u32 sh1 = dsh1 >> 16, sl1 = (slw1 >> ((ib >> 1) * 8u)) & 0xffu; \
    float dl0 = kfd_f16_to_f32((kfd_u16)(dsh0 & 0xffffu)) * (float)((int)(((sl0 >> (4u * (ib & 1u))) & 15u) | (((sh0 >> (2u * ib)) & 3u) << 4)) - 32); \
    float dl1 = kfd_f16_to_f32((kfd_u16)(dsh1 & 0xffffu)) * (float)((int)(((sl1 >> (4u * (ib & 1u))) & 15u) | (((sh1 >> (2u * ib)) & 3u) << 4)) - 32); \
    float s0 = 0.0f, s1 = 0.0f; \
    _Pragma("unroll") \
    for (int i = 0; i < 4; ++i) { \
        kfd_u32 w0 = qv0[i], w1 = qv1[i]; \
        kfd_f32x4 xlo = xf[i], xhi = xf[i + 4]; \
        s0 += (float)kfd_iq4nl_val(w0) * xlo[0] + (float)kfd_iq4nl_val(w0 >> 4) * xhi[0] \
            + (float)kfd_iq4nl_val(w0 >> 8) * xlo[1] + (float)kfd_iq4nl_val(w0 >> 12) * xhi[1] \
            + (float)kfd_iq4nl_val(w0 >> 16) * xlo[2] + (float)kfd_iq4nl_val(w0 >> 20) * xhi[2] \
            + (float)kfd_iq4nl_val(w0 >> 24) * xlo[3] + (float)kfd_iq4nl_val(w0 >> 28) * xhi[3]; \
        s1 += (float)kfd_iq4nl_val(w1) * xlo[0] + (float)kfd_iq4nl_val(w1 >> 4) * xhi[0] \
            + (float)kfd_iq4nl_val(w1 >> 8) * xlo[1] + (float)kfd_iq4nl_val(w1 >> 12) * xhi[1] \
            + (float)kfd_iq4nl_val(w1 >> 16) * xlo[2] + (float)kfd_iq4nl_val(w1 >> 20) * xhi[2] \
            + (float)kfd_iq4nl_val(w1 >> 24) * xlo[3] + (float)kfd_iq4nl_val(w1 >> 28) * xhi[3]; \
    } \
    *a0 += dl0 * s0; *a1 += dl1 * s1; \
} \
static inline void kfd_dot_q4_k_sb8_r2_##SFX(__amdgpu_buffer_rsrc_t r, kfd_u32 o0, kfd_u32 o1, kfd_u32 sb, const float * x_blk, float * a0, float * a1) { \
    kfd_u32 chunk = sb >> 1, sh = (sb & 1u) * 4u; \
    const kfd_f32x4 * xf = (const kfd_f32x4 *)(x_blk + sb * 32u); \
    kfd_u32 dd0 = kfd_ld_b32_##SFX(r, o0), s00 = kfd_ld_b32_##SFX(r, o0+4u), s01 = kfd_ld_b32_##SFX(r, o0+8u), s02 = kfd_ld_b32_##SFX(r, o0+12u); \
    kfd_u32 dd1 = kfd_ld_b32_##SFX(r, o1), s10 = kfd_ld_b32_##SFX(r, o1+4u), s11 = kfd_ld_b32_##SFX(r, o1+8u), s12 = kfd_ld_b32_##SFX(r, o1+12u); \
    kfd_u32 sc0, m0, sc1, m1; \
    kfd_get_sc_min_k4_u32(sb, s00, s01, s02, &sc0, &m0); \
    kfd_get_sc_min_k4_u32(sb, s10, s11, s12, &sc1, &m1); \
    float dl0 = kfd_f16_to_f32((kfd_u16)dd0) * (float)sc0, ml0 = kfd_f16_to_f32((kfd_u16)(dd0 >> 16)) * (float)m0; \
    float dl1 = kfd_f16_to_f32((kfd_u16)dd1) * (float)sc1, ml1 = kfd_f16_to_f32((kfd_u16)(dd1 >> 16)) * (float)m1; \
    kfd_u32 qoff0 = o0 + 16u + chunk * 32u, qoff1 = o1 + 16u + chunk * 32u; \
    float qs0 = 0.0f, qs1 = 0.0f, xs = 0.0f; \
    _Pragma("unroll") \
    for (int w = 0; w < 2; ++w) { \
        kfd_u32x4 q0 = kfd_ld_b128_##SFX(r, qoff0 + (kfd_u32)(w * 16)); \
        kfd_u32x4 q1 = kfd_ld_b128_##SFX(r, qoff1 + (kfd_u32)(w * 16)); \
        _Pragma("unroll") \
        for (int i = 0; i < 4; ++i) { \
            kfd_u32 w0 = q0[i], w1 = q1[i]; \
            kfd_f32x4 xv = xf[w * 4 + i]; \
            qs0 += (float)((w0 >> sh) & 15u) * xv[0] + (float)((w0 >> (sh+8u)) & 15u) * xv[1] \
                 + (float)((w0 >> (sh+16u)) & 15u) * xv[2] + (float)((w0 >> (sh+24u)) & 15u) * xv[3]; \
            qs1 += (float)((w1 >> sh) & 15u) * xv[0] + (float)((w1 >> (sh+8u)) & 15u) * xv[1] \
                 + (float)((w1 >> (sh+16u)) & 15u) * xv[2] + (float)((w1 >> (sh+24u)) & 15u) * xv[3]; \
            xs  += (xv[0] + xv[1]) + (xv[2] + xv[3]); \
        } \
    } \
    *a0 += dl0 * qs0 - ml0 * xs; *a1 += dl1 * qs1 - ml1 * xs; \
}

KFD_DEFINE_DOT_HELPERS(aux0)
KFD_DEFINE_DOT_HELPERS(aux2)
KFD_DEFINE_DOT_HELPERS(aux4)
KFD_DEFINE_DOT_HELPERS(aux6)
KFD_DEFINE_SB8_HELPERS(aux0)
KFD_DEFINE_SB8_HELPERS(aux2)
KFD_DEFINE_SB8_HELPERS(aux4)
KFD_DEFINE_SB8_HELPERS(aux6)
KFD_DEFINE_R2_HELPERS(aux0)
KFD_DEFINE_R2_HELPERS(aux2)
KFD_DEFINE_R2_HELPERS(aux4)
KFD_DEFINE_R2_HELPERS(aux6)
#endif
"""


def emit_iq_quant_helpers() -> str:
    """Optional exact IQ1/IQ2/IQ3 lookup-table decoders (includes iq_tables.inc only when needed)."""
    return r"""
#ifndef KFD_V2_IQ_HELPERS_
#define KFD_V2_IQ_HELPERS_
typedef kfd_u8 u8;
typedef kfd_u32 u32;
typedef unsigned long u64;
#include "iq_tables.inc"

#define KFD_DEFINE_IQ_SB8_HELPERS(SFX) \
static inline float kfd_dot_iq2_xxs_sb8_##SFX(__amdgpu_buffer_rsrc_t r, kfd_u32 o, kfd_u32 ib, const float * x_blk) { \
    float d = kfd_f16_to_f32(kfd_ld_b16_##SFX(r, o)); \
    kfd_u32 base = o + 2u + 8u * ib; \
    kfd_u32 aux0 = kfd_ld_b32_##SFX(r, base); \
    kfd_u32 aux1 = kfd_ld_b32_##SFX(r, base + 4u); \
    float db = d * (0.5f + (float)(aux1 >> 28)) * 0.25f; \
    const float * xi = x_blk + ib * 32u; \
    float s = 0.0f; \
    _Pragma("unroll") \
    for (int l = 0; l < 4; ++l) { \
        kfd_u32 gidx = (aux0 >> (8u * (kfd_u32)l)) & 0xffu; \
        kfd_u32 signs = ksigns_iq2xs[(aux1 >> (7u * (kfd_u32)l)) & 127u]; \
        u64 g = iq2xxs_grid[gidx]; \
        _Pragma("unroll") \
        for (int t = 0; t < 8; ++t) { \
            float v = (float)((g >> (8 * t)) & 0xffu); \
            s += ((signs & (1u << t)) ? -v : v) * xi[l * 8 + t]; \
        } \
    } \
    return db * s; \
} \
static inline float kfd_dot_iq2_xs_sb8_##SFX(__amdgpu_buffer_rsrc_t r, kfd_u32 o, kfd_u32 ib, const float * x_blk) { \
    float d = kfd_f16_to_f32(kfd_ld_b16_##SFX(r, o)); \
    kfd_u32 sc = kfd_ld_b8_##SFX(r, o + 66u + ib); \
    float db0 = d * (0.5f + (float)(sc & 15u)) * 0.25f; \
    float db1 = d * (0.5f + (float)(sc >> 4)) * 0.25f; \
    const float * xi = x_blk + ib * 32u; \
    float s0 = 0.0f, s1 = 0.0f; \
    _Pragma("unroll") \
    for (int l = 0; l < 4; ++l) { \
        kfd_u32 q = kfd_ld_b16_##SFX(r, o + 2u + 2u * (4u * ib + (kfd_u32)l)); \
        kfd_u32 gidx = q & 511u; \
        kfd_u32 signs = ksigns_iq2xs[(q >> 9) & 127u]; \
        u64 g = iq2xs_grid[gidx]; \
        float st = 0.0f; \
        _Pragma("unroll") \
        for (int t = 0; t < 8; ++t) { \
            float v = (float)((g >> (8 * t)) & 0xffu); \
            st += ((signs & (1u << t)) ? -v : v) * xi[l * 8 + t]; \
        } \
        if (l < 2) s0 += st; else s1 += st; \
    } \
    return db0 * s0 + db1 * s1; \
} \
static inline float kfd_dot_iq2_s_sb8_##SFX(__amdgpu_buffer_rsrc_t r, kfd_u32 o, kfd_u32 ib, const float * x_blk) { \
    float d = kfd_f16_to_f32(kfd_ld_b16_##SFX(r, o)); \
    kfd_u32 qh = kfd_ld_b8_##SFX(r, o + 66u + ib); \
    kfd_u32 sc = kfd_ld_b8_##SFX(r, o + 74u + ib); \
    float db0 = d * (0.5f + (float)(sc & 15u)) * 0.25f; \
    float db1 = d * (0.5f + (float)(sc >> 4)) * 0.25f; \
    kfd_u32 qw = kfd_ld_b32_##SFX(r, o + 2u + 4u * ib); \
    kfd_u32 sw = kfd_ld_b32_##SFX(r, o + 34u + 4u * ib); \
    const float * xi = x_blk + ib * 32u; \
    float s0 = 0.0f, s1 = 0.0f; \
    _Pragma("unroll") \
    for (int l = 0; l < 4; ++l) { \
        kfd_u32 ql = (qw >> (8u * (kfd_u32)l)) & 0xffu; \
        kfd_u32 gidx = ql | ((qh << (8u - 2u * (kfd_u32)l)) & 0x300u); \
        kfd_u32 sb = (sw >> (8u * (kfd_u32)l)) & 0xffu; \
        u64 g = iq2s_grid[gidx]; \
        float st = 0.0f; \
        _Pragma("unroll") \
        for (int t = 0; t < 8; ++t) { \
            float v = (float)((g >> (8 * t)) & 0xffu); \
            st += ((sb & (1u << t)) ? -v : v) * xi[l * 8 + t]; \
        } \
        if (l < 2) s0 += st; else s1 += st; \
    } \
    return db0 * s0 + db1 * s1; \
} \
static inline float kfd_dot_iq3_xxs_sb8_##SFX(__amdgpu_buffer_rsrc_t r, kfd_u32 o, kfd_u32 ib, const float * x_blk) { \
    float d = kfd_f16_to_f32(kfd_ld_b16_##SFX(r, o)); \
    kfd_u32 ss = kfd_ld_b32_##SFX(r, o + 66u + 4u * ib); \
    float db = d * (0.5f + (float)(ss >> 28)) * 0.5f; \
    const float * xi = x_blk + ib * 32u; \
    float s = 0.0f; \
    _Pragma("unroll") \
    for (int l = 0; l < 4; ++l) { \
        kfd_u32 signs = ksigns_iq2xs[(ss >> (7u * (kfd_u32)l)) & 127u]; \
        kfd_u32 g16 = kfd_ld_b16_##SFX(r, o + 2u + 8u * ib + 2u * (kfd_u32)l); \
        kfd_u32 g_lo = iq3xxs_grid[g16 & 0xffu]; \
        kfd_u32 g_hi = iq3xxs_grid[g16 >> 8]; \
        _Pragma("unroll") \
        for (int t = 0; t < 4; ++t) { \
            float v0 = (float)((g_lo >> (8 * t)) & 0xffu); \
            float v1 = (float)((g_hi >> (8 * t)) & 0xffu); \
            s += ((signs & (1u << t)) ? -v0 : v0) * xi[l * 8 + t]; \
            s += ((signs & (1u << (t + 4))) ? -v1 : v1) * xi[l * 8 + t + 4]; \
        } \
    } \
    return db * s; \
} \
static inline float kfd_dot_iq3_s_sb8_##SFX(__amdgpu_buffer_rsrc_t r, kfd_u32 o, kfd_u32 ib, const float * x_blk) { \
    float d = kfd_f16_to_f32(kfd_ld_b16_##SFX(r, o)); \
    kfd_u32 p = ib >> 1, sub = ib & 1u; \
    kfd_u32 sc = kfd_ld_b8_##SFX(r, o + 106u + p); \
    kfd_u32 nib = sub ? (sc >> 4) : (sc & 15u); \
    float db = d * (1.0f + 2.0f * (float)nib); \
    kfd_u32 qh = kfd_ld_b8_##SFX(r, o + 66u + 2u * p + sub); \
    kfd_u32 sw = kfd_ld_b32_##SFX(r, o + 74u + 4u * ib); \
    const float * xi = x_blk + ib * 32u; \
    float s = 0.0f; \
    _Pragma("unroll") \
    for (int l = 0; l < 4; ++l) { \
        kfd_u32 g16 = kfd_ld_b16_##SFX(r, o + 2u + 8u * ib + 2u * (kfd_u32)l); \
        kfd_u32 lo0 = g16 & 0xffu, lo1 = g16 >> 8; \
        kfd_u32 g_lo = iq3s_grid[lo0 | (((qh >> (2u * (kfd_u32)l)) & 1u) << 8)]; \
        kfd_u32 g_hi = iq3s_grid[lo1 | (((qh >> (2u * (kfd_u32)l + 1u)) & 1u) << 8)]; \
        kfd_u32 sb = (sw >> (8u * (kfd_u32)l)) & 0xffu; \
        _Pragma("unroll") \
        for (int t = 0; t < 4; ++t) { \
            float v0 = (float)((g_lo >> (8 * t)) & 0xffu); \
            float v1 = (float)((g_hi >> (8 * t)) & 0xffu); \
            s += ((sb & (1u << t)) ? -v0 : v0) * xi[l * 8 + t]; \
            s += ((sb & (1u << (t + 4))) ? -v1 : v1) * xi[l * 8 + t + 4]; \
        } \
    } \
    return db * s; \
} \
static inline float kfd_dot_iq1_s_sb8_##SFX(__amdgpu_buffer_rsrc_t r, kfd_u32 o, kfd_u32 ib, const float * x_blk) { \
    float d = kfd_f16_to_f32(kfd_ld_b16_##SFX(r, o)); \
    kfd_u32 qh = kfd_ld_b16_##SFX(r, o + 34u + 2u * ib); \
    kfd_u32 qw = kfd_ld_b32_##SFX(r, o + 2u + 4u * ib); \
    float dl = d * (float)(2u * ((qh >> 12) & 7u) + 1u); \
    float delta = (qh & 0x8000u) ? -0.125f : 0.125f; \
    const float * xi = x_blk + ib * 32u; \
    float s = 0.0f; \
    _Pragma("unroll") \
    for (int l = 0; l < 4; ++l) { \
        kfd_u32 qs = (qw >> (8u * (kfd_u32)l)) & 0xffu; \
        kfd_u32 gidx = qs | (((qh >> (3u * (kfd_u32)l)) & 7u) << 8); \
        u64 g = iq1s_grid[gidx]; \
        _Pragma("unroll") \
        for (int t = 0; t < 8; ++t) { \
            float gv = (float)(kfd_i8)((g >> (8 * t)) & 0xffu); \
            s += (gv + delta) * xi[l * 8 + t]; \
        } \
    } \
    return dl * s; \
} \
static inline float kfd_dot_iq1_m_sb8_##SFX(__amdgpu_buffer_rsrc_t r, kfd_u32 o, kfd_u32 ib, const float * x_blk) { \
    kfd_u32 sc0 = kfd_ld_b16_##SFX(r, o + 48u); \
    kfd_u32 sc1 = kfd_ld_b16_##SFX(r, o + 50u); \
    kfd_u32 sc2 = kfd_ld_b16_##SFX(r, o + 52u); \
    kfd_u32 sc3 = kfd_ld_b16_##SFX(r, o + 54u); \
    kfd_u16 sf = (kfd_u16)((sc0 >> 12) | ((sc1 >> 8) & 0x00f0u) | ((sc2 >> 4) & 0x0f00u) | (sc3 & 0xf000u)); \
    float d = kfd_f16_to_f32(sf); \
    kfd_u32 sc = (ib < 2u) ? sc0 : (ib < 4u) ? sc1 : (ib < 6u) ? sc2 : sc3; \
    kfd_u32 sh = sc >> (6u * (ib & 1u)); \
    float dl0 = d * (float)(2u * (sh & 7u) + 1u); \
    float dl1 = d * (float)(2u * ((sh >> 3) & 7u) + 1u); \
    kfd_u32 qh0 = kfd_ld_b8_##SFX(r, o + 32u + 2u * ib); \
    kfd_u32 qh1 = kfd_ld_b8_##SFX(r, o + 32u + 2u * ib + 1u); \
    kfd_u32 qw  = kfd_ld_b32_##SFX(r, o + 4u * ib); \
    const float * xi = x_blk + ib * 32u; \
    float s0 = 0.0f, s1 = 0.0f; \
    _Pragma("unroll") \
    for (int l = 0; l < 4; ++l) { \
        kfd_u32 qs = (qw >> (8u * (kfd_u32)l)) & 0xffu; \
        kfd_u32 gidx, dbit; \
        if (l == 0)      { gidx = qs | ((qh0 << 8) & 0x700u); dbit = qh0 & 0x08u; } \
        else if (l == 1) { gidx = qs | ((qh0 << 4) & 0x700u); dbit = qh0 & 0x80u; } \
        else if (l == 2) { gidx = qs | ((qh1 << 8) & 0x700u); dbit = qh1 & 0x08u; } \
        else             { gidx = qs | ((qh1 << 4) & 0x700u); dbit = qh1 & 0x80u; } \
        float delta = dbit ? -0.125f : 0.125f; \
        u64 g = iq1s_grid[gidx]; \
        float st = 0.0f; \
        _Pragma("unroll") \
        for (int t = 0; t < 8; ++t) { \
            float gv = (float)(kfd_i8)((g >> (8 * t)) & 0xffu); \
            st += (gv + delta) * xi[l * 8 + t]; \
        } \
        if (l < 2) s0 += st; else s1 += st; \
    } \
    return dl0 * s0 + dl1 * s1; \
}

KFD_DEFINE_IQ_SB8_HELPERS(aux0)
KFD_DEFINE_IQ_SB8_HELPERS(aux2)
KFD_DEFINE_IQ_SB8_HELPERS(aux4)
KFD_DEFINE_IQ_SB8_HELPERS(aux6)
#endif
"""


IQ_TABLE_FMTS = frozenset({"iq2_xxs", "iq2_xs", "iq2_s", "iq3_xxs", "iq3_s", "iq1_s", "iq1_m"})


def role_aux_suffix(role: str) -> str:
    if role == "MALL_PIN":
        return "aux2"
    if role == "STREAM_DLC":
        return "aux4"
    if role == "STREAM_COLD":
        return "aux6"
    return "aux0"


DECODERS: dict[str, QuantDecoder] = {
    "f32":    QuantDecoder("f32",      4,  16, "kfd_dot_f32_4"),
    "f16":    QuantDecoder("f16",      8,  16, "kfd_dot_f16_8"),
    "bf16":   QuantDecoder("bf16",     8,  16, "kfd_dot_bf16_8"),
    "q8_0":   QuantDecoder("q8_0",    32,  34, "kfd_dot_q8_0_blk"),
    "q4_0":   QuantDecoder("q4_0",    32,  18, "kfd_dot_q4_0_blk"),
    "q4_1":   QuantDecoder("q4_1",    32,  20, "kfd_dot_q4_1_blk"),
    "q5_0":   QuantDecoder("q5_0",    32,  22, "kfd_dot_q5_0_blk"),
    "q5_1":   QuantDecoder("q5_1",    32,  24, "kfd_dot_q5_1_blk"),
    "iq4_nl": QuantDecoder("iq4_nl",  32,  18, "kfd_dot_iq4_nl_blk"),
    "mxfp4":  QuantDecoder("mxfp4",   32,  17, "kfd_dot_mxfp4_blk"),
    "q4_k":    QuantDecoder("q4_k",    256, 144, "kfd_dot_q4_k_blk"),
    "q5_k":    QuantDecoder("q5_k",    256, 176, "kfd_dot_q5_k_blk"),
    "q6_k":    QuantDecoder("q6_k",    256, 210, "kfd_dot_q6_k_blk"),
    "iq4_xs":  QuantDecoder("iq4_xs",  256, 136, "kfd_dot_iq4_xs_blk"),
    "q2_k":    QuantDecoder("q2_k",    256,  84, "kfd_dot_q2_k_sb8"),
    "q3_k":    QuantDecoder("q3_k",    256, 110, "kfd_dot_q3_k_sb8"),
    "tq2_0":   QuantDecoder("tq2_0",   256,  66, "kfd_dot_tq2_0_sb8"),
    "tq1_0":   QuantDecoder("tq1_0",   256,  54, "kfd_dot_tq1_0_sb8"),
    "iq2_xxs": QuantDecoder("iq2_xxs", 256,  66, "kfd_dot_iq2_xxs_sb8"),
    "iq2_xs":  QuantDecoder("iq2_xs",  256,  74, "kfd_dot_iq2_xs_sb8"),
    "iq2_s":   QuantDecoder("iq2_s",   256,  82, "kfd_dot_iq2_s_sb8"),
    "iq3_xxs": QuantDecoder("iq3_xxs", 256,  98, "kfd_dot_iq3_xxs_sb8"),
    "iq3_s":   QuantDecoder("iq3_s",   256, 110, "kfd_dot_iq3_s_sb8"),
    "iq1_s":   QuantDecoder("iq1_s",   256,  50, "kfd_dot_iq1_s_sb8"),
    "iq1_m":   QuantDecoder("iq1_m",   256,  56, "kfd_dot_iq1_m_sb8"),
    "f8_e4m3": QuantDecoder("f8_e4m3",  32,  32, "kfd_dot_f8_e4m3_blk"),
    "nvfp4":   QuantDecoder("nvfp4",    64,  36, "kfd_dot_nvfp4_sb4"),
    "q1_0":    QuantDecoder("q1_0",    128,  18, "kfd_dot_q1_0_sb4"),
    "q2_0":    QuantDecoder("q2_0",     64,  18, "kfd_dot_q2_0_sb2"),
    "ptq1_0":  QuantDecoder("ptq1_0",  128,  28, "kfd_dot_ptq1_0_sb4"),
}


def get_decoder(fmt: str) -> QuantDecoder:
    key = fmt.lower()
    if key not in DECODERS:
        raise ValueError(
            f"Unsupported kfd-v2 quant_fmt '{fmt}'. Available decoders: {sorted(DECODERS)}"
        )
    return DECODERS[key]
