"""Dynamic kfd-v2 prefill templates for Hyper-Connection (HC) pre/post ops.

Parameterizes:
  - emit_wmma_hc_pre_pack:
      quant_fmt   in ("q8_0", "bf16")
      tt          in (1, 2)      (32 or 64 tokens/WG, same 32 KiB LDS)
      k_off_mode  in ("none", "m7")
      slc_mode    in ("auto", "cached", "slc")
  - emit_hc_post_sig_rms_pack:
      mode        in (3, 6)
      slc_mode    in ("auto", "cached", "slc")
      nt_pad_mode in ("auto", "cached", "slc")
      unroll_s    in (0, 1)

All templates enforce KFD_LDS_BARRIER(), KFD_ASSERT_LDS_BUDGET(), and
compile through compiler.py's vsp=0 / priv=0 / ssp=0 gate.
"""

from __future__ import annotations

from typing import Any

_HC_COMMON_HELPERS = r"""
#ifndef KFD_V2_HC_HELPERS_DEFINED
#define KFD_V2_HC_HELPERS_DEFINED
#ifndef KFD_V2_BASE_TYPES_DEFINED
#define KFD_V2_BASE_TYPES_DEFINED
typedef unsigned char  kfd_u8;
typedef unsigned short kfd_u16;
typedef signed char    kfd_i8;
#ifndef __bool_true_false_are_defined
#define bool _Bool
#define true 1
#define false 0
#define __bool_true_false_are_defined 1
#endif
#endif
typedef _Float16 kfd_hc_f16;
typedef __attribute__((ext_vector_type(2))) _Float16 kfd_hc_f16x2;
typedef __attribute__((ext_vector_type(16))) _Float16 kfd_hc_f16x16;
typedef __attribute__((ext_vector_type(16))) short kfd_hc_i16x16;
typedef __attribute__((ext_vector_type(2))) float kfd_hc_f32x2;
typedef __attribute__((ext_vector_type(4))) float kfd_hc_f32x4;
typedef __attribute__((ext_vector_type(8))) float kfd_hc_f32x8;
typedef __attribute__((ext_vector_type(2))) kfd_u32 kfd_hc_u32x2;
typedef __attribute__((ext_vector_type(4))) kfd_u32 kfd_hc_u32x4;
typedef __attribute__((aligned(2))) _Float16 kfd_hc_f16_u;
typedef __attribute__((aligned(2))) kfd_u16 kfd_hc_u16_u;
typedef __attribute__((aligned(4))) kfd_u32 kfd_hc_u32_u;

static inline __amdgpu_buffer_rsrc_t kfd_hc_rsrc(const __attribute__((address_space(1))) void * p, kfd_u32 nb) {
    return kfd_mk_rsrc((const void *)p, nb);
}
static inline float kfd_hc_ld_slc_f32(__amdgpu_buffer_rsrc_t r, kfd_u32 off) {
    float v;
    __asm__ volatile("buffer_load_b32 %0, %1, %2, 0 offen slc" : "=v"(v) : "v"(off), "s"(r));
    return v;
}
static inline kfd_hc_f32x4 kfd_hc_ld_slc_f32x4(__amdgpu_buffer_rsrc_t r, kfd_u32 off) {
    kfd_hc_f32x4 v;
    __asm__ volatile("buffer_load_b128 %0, %1, %2, 0 offen slc" : "=v"(v) : "v"(off), "s"(r));
    return v;
}
static inline void kfd_hc_st_nt_f32x4(kfd_hc_f32x4 v, __attribute__((address_space(1))) kfd_hc_f32x4 * p) {
    __asm__ volatile("global_store_b128 %0, %1, off slc" :: "v"(p), "v"(v) : "memory");
}
static inline void kfd_hc_st_nt_u32x2(kfd_hc_u32x2 v, __attribute__((address_space(1))) kfd_hc_u32x2 * p) {
    __asm__ volatile("global_store_b64 %0, %1, off slc" :: "v"(p), "v"(v) : "memory");
}
static inline float kfd_hc_rcp(float x) {
    float y;
    __asm__("v_rcp_f32_e32 %0, %1" : "=v"(y) : "v"(x));
    return y;
}
static inline float kfd_hc_rsqrt(float x) {
    float y;
    __asm__("v_rsq_f32_e32 %0, %1" : "=v"(y) : "v"(x));
    return y;
}
static inline float kfd_hc_exp(float x) {
    return __builtin_amdgcn_exp2f(x * 1.4426950408889634f);
}
static inline kfd_u16 kfd_hc_f2h(float x) {
    kfd_hc_f16 h = (kfd_hc_f16)x;
    return __builtin_bit_cast(kfd_u16, h);
}
static inline kfd_u32 kfd_hc_pk_f16(float a, float b) {
    kfd_hc_f16x2 v = {(kfd_hc_f16)a, (kfd_hc_f16)b};
    return __builtin_bit_cast(kfd_u32, v);
}
static inline kfd_u16 kfd_hc_f2bf(float x) {
    kfd_u32 u = __builtin_bit_cast(kfd_u32, x);
    kfd_u32 lsb = (u >> 16) & 1u;
    u += 0x7fffu + lsb;
    return (kfd_u16)(u >> 16);
}
static inline kfd_u32 kfd_hc_pk_bf16(float a, float b) {
    return (kfd_u32)kfd_hc_f2bf(a) | ((kfd_u32)kfd_hc_f2bf(b) << 16);
}
static inline kfd_hc_u32x2 kfd_hc_pk_q8(kfd_u32 w, kfd_hc_f16x2 d2) {
    kfd_u32 u = w ^ 0x80808080u;
    kfd_hc_f16x2 off = {(kfd_hc_f16)-1152.0f, (kfd_hc_f16)-1152.0f};
    union { kfd_u32 u; kfd_hc_f16x2 f; } ua, ub;
    ua.u = __builtin_amdgcn_perm(0x64006400u, u, 0x05010500u);
    ub.u = __builtin_amdgcn_perm(0x64006400u, u, 0x05030502u);
    ua.f = (ua.f + off) * d2;
    ub.f = (ub.f + off) * d2;
    return (kfd_hc_u32x2){ua.u, ub.u};
}
static inline kfd_hc_f16x16 kfd_hc_lds_ld_f16(const __attribute__((address_space(3))) kfd_hc_f16 * p, kfd_u32 r, kfd_u32 ks) {
    kfd_u32 c0 = ((ks >> 3) ^ (r & 7u)) * 8u;
    kfd_u32 c1 = (((ks >> 3) + 1u) ^ (r & 7u)) * 8u;
    kfd_hc_u32x4 a = *(const __attribute__((address_space(3))) kfd_hc_u32x4 *)(p + r * 64u + c0);
    kfd_hc_u32x4 b = *(const __attribute__((address_space(3))) kfd_hc_u32x4 *)(p + r * 64u + c1);
    union { kfd_u32 u[8]; kfd_hc_f16x16 v; } cv;
    cv.u[0]=a[0]; cv.u[1]=a[1]; cv.u[2]=a[2]; cv.u[3]=a[3];
    cv.u[4]=b[0]; cv.u[5]=b[1]; cv.u[6]=b[2]; cv.u[7]=b[3];
    return cv.v;
}
static inline kfd_hc_i16x16 kfd_hc_lds_ld_i16(const __attribute__((address_space(3))) kfd_hc_f16 * p, kfd_u32 r, kfd_u32 ks) {
    kfd_u32 c0 = ((ks >> 3) ^ (r & 7u)) * 8u;
    kfd_u32 c1 = (((ks >> 3) + 1u) ^ (r & 7u)) * 8u;
    kfd_hc_u32x4 a = *(const __attribute__((address_space(3))) kfd_hc_u32x4 *)(p + r * 64u + c0);
    kfd_hc_u32x4 b = *(const __attribute__((address_space(3))) kfd_hc_u32x4 *)(p + r * 64u + c1);
    union { kfd_u32 u[8]; kfd_hc_i16x16 v; } cv;
    cv.u[0]=a[0]; cv.u[1]=a[1]; cv.u[2]=a[2]; cv.u[3]=a[3];
    cv.u[4]=b[0]; cv.u[5]=b[1]; cv.u[6]=b[2]; cv.u[7]=b[3];
    return cv.v;
}
static inline float kfd_hc_warp_sum(float v) {
    v += __builtin_bit_cast(float, __builtin_amdgcn_mov_dpp(__builtin_bit_cast(int, v), 0x111, 0xf, 0xf, 0));
    v += __builtin_bit_cast(float, __builtin_amdgcn_mov_dpp(__builtin_bit_cast(int, v), 0x112, 0xf, 0xf, 0));
    v += __builtin_bit_cast(float, __builtin_amdgcn_mov_dpp(__builtin_bit_cast(int, v), 0x114, 0xf, 0xf, 0));
    v += __builtin_bit_cast(float, __builtin_amdgcn_mov_dpp(__builtin_bit_cast(int, v), 0x118, 0xf, 0xf, 0));
    v += __builtin_bit_cast(float, __builtin_amdgcn_permlanex16(__builtin_bit_cast(int, v), __builtin_bit_cast(int, v), 0xffffffff, 0xffffffff, 0, 0));
    return __builtin_bit_cast(float, __builtin_amdgcn_readlane(__builtin_bit_cast(int, v), 31));
}
static inline float kfd_hc_lds8_sum(const __attribute__((address_space(3))) float * p) {
    return (p[0] + p[1]) + (p[2] + p[3]) + (p[4] + p[5]) + (p[6] + p[7]);
}
static inline kfd_u32 kfd_hc_uni_u32(kfd_u32 x) {
    return __builtin_amdgcn_readfirstlane(x);
}
#endif
"""


def emit_wmma_hc_pre_pack(symbol: str, spec: dict[str, Any]) -> str:
    """Emit a parameterized gfx1151 WMMA HC_PRE kernel (q8_0 or bf16, tt=1 or tt=2)."""
    fmt = spec.get("quant_fmt", "q8_0")
    if fmt not in ("q8_0", "bf16"):
        raise ValueError(f"hc_pre_pack {symbol}: unsupported quant_fmt={fmt}")
    tt = int(spec.get("tt", 2 if fmt == "q8_0" else 1))
    if tt not in (1, 2):
        raise ValueError(f"hc_pre_pack {symbol}: tt must be 1 or 2")
    slc_mode = spec.get("slc_mode", "auto")
    if slc_mode not in ("auto", "cached", "slc"):
        raise ValueError(f"hc_pre_pack {symbol}: invalid slc_mode={slc_mode}")
    tok_per_wg = 32 * tt
    is_bf16 = (fmt == "bf16")
    pk_fn = "kfd_hc_pk_bf16" if is_bf16 else "kfd_hc_pk_f16"
    frag_t = "kfd_hc_i16x16" if is_bf16 else "kfd_hc_f16x16"
    lds_fn = "kfd_hc_lds_ld_i16" if is_bf16 else "kfd_hc_lds_ld_f16"
    wmma_fn = (
        "__builtin_amdgcn_wmma_f32_16x16x16_bf16_w32"
        if is_bf16
        else "__builtin_amdgcn_wmma_f32_16x16x16_f16_w32"
    )
    use_slc_x_expr = {
        "auto": "(nt >= 1024u) && (rem_tok > 0u) && ((kfd_u64)n_embd * 4u <= x_nb2) && ((kfd_u64)rem_tok * x_nb2 <= 0x70000000ULL)",
        "cached": "false",
        "slc": "(rem_tok > 0u) && ((kfd_u64)n_embd * 4u <= x_nb2) && ((kfd_u64)rem_tok * x_nb2 <= 0x70000000ULL)",
    }[slc_mode]
    use_nt_d_expr = {"auto": "(nt >= 1024u)", "cached": "false", "slc": "true"}[slc_mode]
    use_nt_p_expr = {
        "auto": "((kfd_u64)n_embd * (kfd_u64)nt * 8ull > 31457280ull)",
        "cached": "false",
        "slc": "true",
    }[slc_mode]

    if is_bf16:
        lda_macro = """    #define K2HC_LDA_(DST_, ROW_ABS_, KB_I_) do { \\
        const kfd_u64 _ra = (ROW_ABS_); \\
        if (_ra >= (kfd_u64)n_embd * 4ULL) { (DST_) = (kfd_hc_u32x4){0,0,0,0}; } \\
        else { (DST_) = *(const __attribute__((address_space(1))) kfd_hc_u32x4 *)(w_up + _ra * w_nb1_eff + (kfd_u64)((KB_I_) * 64u + g8 * 8u) * 2ULL); } \\
    } while (0)"""
    else:
        lda_macro = """    #define K2HC_LDA_(DST_, ROW_ABS_, KB_I_) do { \\
        const kfd_u64 _ra = (ROW_ABS_); \\
        if (_ra >= (kfd_u64)n_embd * 4ULL) { (DST_) = (kfd_hc_u32x4){0,0,0,0}; } \\
        else { \\
            kfd_hc_f16 _dh; kfd_u32 _q0, _q1; \\
            if (is_soa) { \\
                const kfd_u32 _rl = (kfd_u32)(_ra & 15ULL); \\
                const __attribute__((address_space(1))) kfd_u8 * _tb = w_up + (_ra >> 4) * w_rt_stride + (kfd_u64)(KB_I_) * 1088ULL; \\
                _dh = *(const __attribute__((address_space(1))) kfd_hc_f16 *)(_tb + 1024u + _rl * 4u + sub_q * 2u); \\
                kfd_hc_u32x2 _qv = *(const __attribute__((address_space(1))) kfd_hc_u32x2 *)(_tb + _rl * 64u + sub_q * 32u + q_off); \\
                _q0 = _qv[0]; _q1 = _qv[1]; \\
            } else { \\
                const __attribute__((address_space(1))) kfd_u8 * _bp = w_up + _ra * w_nb1_eff + (kfd_u64)((KB_I_) * 2u + sub_q) * 34ULL; \\
                _dh = *(const __attribute__((address_space(1))) kfd_hc_f16_u *)_bp; \\
                _q0 = *(const __attribute__((address_space(1))) kfd_hc_u32_u *)(_bp + 2u + q_off); \\
                _q1 = *(const __attribute__((address_space(1))) kfd_hc_u32_u *)(_bp + 6u + q_off); \\
            } \\
            kfd_hc_f16x2 _d2 = {_dh, _dh}; \\
            kfd_hc_u32x2 _p0 = kfd_hc_pk_q8(_q0, _d2), _p1 = kfd_hc_pk_q8(_q1, _d2); \\
            (DST_) = (kfd_hc_u32x4){_p0[0], _p0[1], _p1[0], _p1[1]}; \\
        } \\
    } while (0)"""

    if tt == 2:
        lds_bytes = 2 * 64 * 64 * 2 * 2  # la[2*64*64] + lb[2*64*64] = 32 KiB
        lds_decl = """    __attribute__((address_space(3), aligned(16))) static kfd_hc_f16 lb[2 * 64 * 64];
    __attribute__((address_space(3), aligned(16))) static kfd_hc_f16 la[2 * 64 * 64];"""
        body_loop = f"""    #define K2HC_LDB_(D0_, D1_, KB_I_) do {{ \\
        (D0_) = (kfd_hc_u32x4){{0,0,0,0}}; (D1_) = (kfd_hc_u32x4){{0,0,0,0}}; \\
        const kfd_u64 _kc = (kfd_u64)((KB_I_) * 64u + g8 * 8u) * 4u; \\
        if (tok_l0 < nt) {{ \\
            const __attribute__((address_space(1))) kfd_u8 * _bp = lo + (kfd_u64)tok_l0 * lo_nb1 + _kc; \\
            kfd_hc_f32x4 _f0 = *(const __attribute__((address_space(1))) kfd_hc_f32x4 *)_bp; \\
            kfd_hc_f32x4 _f1 = *(const __attribute__((address_space(1))) kfd_hc_f32x4 *)(_bp + 16u); \\
            (D0_) = (kfd_hc_u32x4){{{pk_fn}(_f0[0], _f0[1]), {pk_fn}(_f0[2], _f0[3]), {pk_fn}(_f1[0], _f1[1]), {pk_fn}(_f1[2], _f1[3])}}; \\
        }} \\
        if (tok_l1 < nt) {{ \\
            const __attribute__((address_space(1))) kfd_u8 * _bp = lo + (kfd_u64)tok_l1 * lo_nb1 + _kc; \\
            kfd_hc_f32x4 _f0 = *(const __attribute__((address_space(1))) kfd_hc_f32x4 *)_bp; \\
            kfd_hc_f32x4 _f1 = *(const __attribute__((address_space(1))) kfd_hc_f32x4 *)(_bp + 16u); \\
            (D1_) = (kfd_hc_u32x4){{{pk_fn}(_f0[0], _f0[1]), {pk_fn}(_f0[2], _f0[3]), {pk_fn}(_f1[0], _f1[1]), {pk_fn}(_f1[2], _f1[3])}}; \\
        }} \\
    }} while (0)
    kfd_hc_f32x8 sum0 = {{0,0,0,0,0,0,0,0}};
    kfd_hc_f32x8 sum1 = {{0,0,0,0,0,0,0,0}};
    #pragma clang loop unroll(disable)
    for (kfd_u32 s = 0u; s < 4u; ++s) {{
        const kfd_u64 w_s_base = (kfd_u64)(s * n_embd);
        {{
            kfd_hc_u32x4 wa0 = {{0,0,0,0}}, wa1 = {{0,0,0,0}}, wb0, wb1;
            if (row0 < n_embd) K2HC_LDA_(wa0, w_s_base + row0, 0u);
            if (row1 < n_embd) K2HC_LDA_(wa1, w_s_base + row1, 0u);
            K2HC_LDB_(wb0, wb1, 0u);
            *(__attribute__((address_space(3))) kfd_hc_u32x4 *)(la + s_off0) = wa0;
            *(__attribute__((address_space(3))) kfd_hc_u32x4 *)(la + s_off1) = wa1;
            *(__attribute__((address_space(3))) kfd_hc_u32x4 *)(lb + s_off0) = wb0;
            *(__attribute__((address_space(3))) kfd_hc_u32x4 *)(lb + s_off1) = wb1;
        }}
        KFD_LDS_BARRIER();
        kfd_hc_f32x8 g0 = {{0,0,0,0,0,0,0,0}}, g1 = {{0,0,0,0,0,0,0,0}};
        kfd_u32 cur = 0u;
        #pragma clang loop unroll(disable)
        for (kfd_u32 kb = 0u; kb < 4u; ++kb) {{
            kfd_hc_u32x4 na0 = {{0,0,0,0}}, na1 = {{0,0,0,0}}, nb0 = {{0,0,0,0}}, nb1 = {{0,0,0,0}};
            if (kb + 1u < 4u) {{
                if (row0 < n_embd) K2HC_LDA_(na0, w_s_base + row0, kb + 1u);
                if (row1 < n_embd) K2HC_LDA_(na1, w_s_base + row1, kb + 1u);
                K2HC_LDB_(nb0, nb1, kb + 1u);
            }}
            const __attribute__((address_space(3))) kfd_hc_f16 * la_rd = la + cur * 4096u;
            const __attribute__((address_space(3))) kfd_hc_f16 * lb_rd = lb + cur * 4096u;
            __builtin_amdgcn_s_setprio(1);
            #pragma unroll
            for (kfd_u32 ks = 0u; ks < 64u; ks += 16u) {{
                {frag_t} fa  = {lds_fn}(la_rd, wm * 16u + lrc, ks);
                {frag_t} fb0 = {lds_fn}(lb_rd, wn * 16u + lrc, ks);
                {frag_t} fb1 = {lds_fn}(lb_rd, wn * 16u + 32u + lrc, ks);
                g0 = {wmma_fn}(fb0, fa, g0);
                g1 = {wmma_fn}(fb1, fa, g1);
            }}
            __builtin_amdgcn_s_setprio(0);
            if (kb + 1u < 4u) {{
                cur ^= 1u;
                *(__attribute__((address_space(3))) kfd_hc_u32x4 *)(la + cur * 4096u + s_off0) = na0;
                *(__attribute__((address_space(3))) kfd_hc_u32x4 *)(la + cur * 4096u + s_off1) = na1;
                *(__attribute__((address_space(3))) kfd_hc_u32x4 *)(lb + cur * 4096u + s_off0) = nb0;
                *(__attribute__((address_space(3))) kfd_hc_u32x4 *)(lb + cur * 4096u + s_off1) = nb1;
                KFD_LDS_BARRIER();
            }}
        }}
        if (em < n_embd) {{
            const __attribute__((address_space(1))) kfd_u8 * x_sb = x_hc + (kfd_u64)t_base * x_nb2 + (kfd_u64)s * x_nb1;
            __amdgpu_buffer_rsrc_t rx = kfd_hc_rsrc(x_sb, use_slc_x ? (kfd_u32)((kfd_u64)rem_tok * x_nb2) : 0u);
            #pragma unroll
            for (kfd_u32 ii = 0u; ii < 8u; ++ii) {{
                const kfd_u32 lt0 = lt_b + ii * 2u;
                const kfd_u32 lt1 = lt0 + 32u;
                if (lt0 < rem_tok) {{
                    const kfd_u64 xoff = (kfd_u64)lt0 * x_nb2 + (kfd_u64)em * 4u;
                    float xv = use_slc_x ? kfd_hc_ld_slc_f32(rx, (kfd_u32)xoff)
                                         : *(const __attribute__((address_space(1))) float *)(x_sb + xoff);
                    sum0[ii] += xv * kfd_hc_rcp(1.0f + kfd_hc_exp(-g0[ii]));
                }}
                if (lt1 < rem_tok) {{
                    const kfd_u64 xoff = (kfd_u64)lt1 * x_nb2 + (kfd_u64)em * 4u;
                    float xv = use_slc_x ? kfd_hc_ld_slc_f32(rx, (kfd_u32)xoff)
                                         : *(const __attribute__((address_space(1))) float *)(x_sb + xoff);
                    sum1[ii] += xv * kfd_hc_rcp(1.0f + kfd_hc_exp(-g1[ii]));
                }}
            }}
        }}
        if (s + 1u < 4u) KFD_LDS_BARRIER();
    }}
    #undef K2HC_LDB_
    if (em < n_embd) {{
        __attribute__((address_space(1))) kfd_u8 * d_em  = dst      ? (dst      + (kfd_u64)t_base * d_nb1        + (kfd_u64)em * 4u) : (__attribute__((address_space(1))) kfd_u8 *)0;
        __attribute__((address_space(1))) kfd_u8 * pb_em = pad_bf16 ? (pad_bf16 + (kfd_u64)t_base * pad_bf16_nb1 + (kfd_u64)em * 2u) : (__attribute__((address_space(1))) kfd_u8 *)0;
        __attribute__((address_space(1))) kfd_u8 * pf_em = pad_f16  ? (pad_f16  + (kfd_u64)t_base * pad_f16_nb1  + (kfd_u64)em * 2u) : (__attribute__((address_space(1))) kfd_u8 *)0;
        #define K2HC_ST_(LT_, V_) do {{ \\
            if ((LT_) < rem_tok) {{ \\
                float _v = (V_) * scale; \\
                if (d_em) {{ \\
                    __attribute__((address_space(1))) float * _dp = (__attribute__((address_space(1))) float *)(d_em + (kfd_u64)(LT_) * d_nb1); \\
                    if (use_nt_d) __asm__ volatile("global_store_b32 %0, %1, off slc" :: "v"(_dp), "v"(_v) : "memory"); \\
                    else *_dp = _v; \\
                }} \\
                if (pb_em) {{ \\
                    kfd_u16 _bv = kfd_hc_f2bf(_v); \\
                    __attribute__((address_space(1))) kfd_u16 * _bp = (__attribute__((address_space(1))) kfd_u16 *)(pb_em + (kfd_u64)(LT_) * pad_bf16_nb1); \\
                    if (use_nt_p) __asm__ volatile("global_store_b16 %0, %1, off slc" :: "v"(_bp), "v"((kfd_u32)_bv) : "memory"); \\
                    else *_bp = _bv; \\
                }} \\
                if (pf_em) {{ \\
                    kfd_u16 _fv = kfd_hc_f2h(_v); \\
                    __attribute__((address_space(1))) kfd_u16 * _fp = (__attribute__((address_space(1))) kfd_u16 *)(pf_em + (kfd_u64)(LT_) * pad_f16_nb1); \\
                    if (use_nt_p) __asm__ volatile("global_store_b16 %0, %1, off slc" :: "v"(_fp), "v"((kfd_u32)_fv) : "memory"); \\
                    else *_fp = _fv; \\
                }} \\
            }} \\
        }} while (0)
        #pragma unroll
        for (kfd_u32 ii = 0u; ii < 8u; ++ii) {{
            K2HC_ST_(lt_b + ii * 2u, sum0[ii]);
            K2HC_ST_(lt_b + 32u + ii * 2u, sum1[ii]);
        }}
        #undef K2HC_ST_
    }}"""
    else:
        lds_bytes = (32 * 256 + 2 * 64 * 64) * 2  # 32 KiB
        lds_decl = """    __attribute__((address_space(3), aligned(16))) static kfd_hc_f16 lb[32 * 256];
    __attribute__((address_space(3), aligned(16))) static kfd_hc_f16 la[2 * 64 * 64];"""
        body_loop = f"""    #pragma clang loop unroll(disable)
    for (kfd_u32 kb = 0u; kb < 4u; ++kb) {{
        kfd_hc_u32x4 vb = {{0,0,0,0}};
        if (tok_l0 < nt) {{
            const __attribute__((address_space(1))) kfd_u8 * _bp = lo + (kfd_u64)tok_l0 * lo_nb1 + (kfd_u64)(kb * 64u + g8 * 8u) * 4u;
            kfd_hc_f32x4 _f0 = *(const __attribute__((address_space(1))) kfd_hc_f32x4 *)_bp;
            kfd_hc_f32x4 _f1 = *(const __attribute__((address_space(1))) kfd_hc_f32x4 *)(_bp + 16u);
            vb = (kfd_hc_u32x4){{{pk_fn}(_f0[0], _f0[1]), {pk_fn}(_f0[2], _f0[3]), {pk_fn}(_f1[0], _f1[1]), {pk_fn}(_f1[2], _f1[3])}};
        }}
        *(__attribute__((address_space(3))) kfd_hc_u32x4 *)(lb + (kb * 32u + r0) * 64u + (g8 ^ (r0 & 7u)) * 8u) = vb;
    }}
    kfd_hc_f32x8 sum_acc = {{0,0,0,0,0,0,0,0}};
    #pragma clang loop unroll(disable)
    for (kfd_u32 s = 0u; s < 4u; ++s) {{
        const kfd_u64 w_s_base = (kfd_u64)(s * n_embd);
        {{
            kfd_hc_u32x4 wa0 = {{0,0,0,0}}, wa1 = {{0,0,0,0}};
            if (row0 < n_embd) K2HC_LDA_(wa0, w_s_base + row0, 0u);
            if (row1 < n_embd) K2HC_LDA_(wa1, w_s_base + row1, 0u);
            *(__attribute__((address_space(3))) kfd_hc_u32x4 *)(la + s_off0) = wa0;
            *(__attribute__((address_space(3))) kfd_hc_u32x4 *)(la + s_off1) = wa1;
        }}
        KFD_LDS_BARRIER();
        kfd_hc_f32x8 g_acc = {{0,0,0,0,0,0,0,0}};
        kfd_u32 cur = 0u;
        #pragma clang loop unroll(disable)
        for (kfd_u32 kb = 0u; kb < 4u; ++kb) {{
            kfd_hc_u32x4 na0 = {{0,0,0,0}}, na1 = {{0,0,0,0}};
            if (kb + 1u < 4u) {{
                if (row0 < n_embd) K2HC_LDA_(na0, w_s_base + row0, kb + 1u);
                if (row1 < n_embd) K2HC_LDA_(na1, w_s_base + row1, kb + 1u);
            }}
            const __attribute__((address_space(3))) kfd_hc_f16 * la_rd = la + cur * 4096u;
            const __attribute__((address_space(3))) kfd_hc_f16 * lb_rd = lb + kb * 2048u;
            __builtin_amdgcn_s_setprio(1);
            #pragma unroll
            for (kfd_u32 ks = 0u; ks < 64u; ks += 16u) {{
                {frag_t} fb = {lds_fn}(lb_rd, wn * 16u + lrc, ks);
                {frag_t} fa = {lds_fn}(la_rd, wm * 16u + lrc, ks);
                g_acc = {wmma_fn}(fb, fa, g_acc);
            }}
            __builtin_amdgcn_s_setprio(0);
            if (kb + 1u < 4u) {{
                cur ^= 1u;
                *(__attribute__((address_space(3))) kfd_hc_u32x4 *)(la + cur * 4096u + s_off0) = na0;
                *(__attribute__((address_space(3))) kfd_hc_u32x4 *)(la + cur * 4096u + s_off1) = na1;
                KFD_LDS_BARRIER();
            }}
        }}
        if (em < n_embd) {{
            const __attribute__((address_space(1))) kfd_u8 * x_sb = x_hc + (kfd_u64)t_base * x_nb2 + (kfd_u64)s * x_nb1;
            __amdgpu_buffer_rsrc_t rx = kfd_hc_rsrc(x_sb, use_slc_x ? (kfd_u32)((kfd_u64)rem_tok * x_nb2) : 0u);
            #pragma unroll
            for (kfd_u32 ii = 0u; ii < 8u; ++ii) {{
                const kfd_u32 lt = lt_b + ii * 2u;
                if (lt < rem_tok) {{
                    const kfd_u64 xoff = (kfd_u64)lt * x_nb2 + (kfd_u64)em * 4u;
                    float xv = use_slc_x ? kfd_hc_ld_slc_f32(rx, (kfd_u32)xoff)
                                         : *(const __attribute__((address_space(1))) float *)(x_sb + xoff);
                    sum_acc[ii] += xv * kfd_hc_rcp(1.0f + kfd_hc_exp(-g_acc[ii]));
                }}
            }}
        }}
        if (s + 1u < 4u) KFD_LDS_BARRIER();
    }}
    if (em < n_embd) {{
        __attribute__((address_space(1))) kfd_u8 * d_em  = dst      ? (dst      + (kfd_u64)t_base * d_nb1        + (kfd_u64)em * 4u) : (__attribute__((address_space(1))) kfd_u8 *)0;
        __attribute__((address_space(1))) kfd_u8 * pb_em = pad_bf16 ? (pad_bf16 + (kfd_u64)t_base * pad_bf16_nb1 + (kfd_u64)em * 2u) : (__attribute__((address_space(1))) kfd_u8 *)0;
        __attribute__((address_space(1))) kfd_u8 * pf_em = pad_f16  ? (pad_f16  + (kfd_u64)t_base * pad_f16_nb1  + (kfd_u64)em * 2u) : (__attribute__((address_space(1))) kfd_u8 *)0;
        #pragma unroll
        for (kfd_u32 ii = 0u; ii < 8u; ++ii) {{
            const kfd_u32 lt = lt_b + ii * 2u;
            if (lt < rem_tok) {{
                float v = sum_acc[ii] * scale;
                if (d_em) {{
                    __attribute__((address_space(1))) float * dp = (__attribute__((address_space(1))) float *)(d_em + (kfd_u64)lt * d_nb1);
                    if (use_nt_d) __asm__ volatile("global_store_b32 %0, %1, off slc" :: "v"(dp), "v"(v) : "memory");
                    else *dp = v;
                }}
                if (pb_em) {{
                    kfd_u16 bv = kfd_hc_f2bf(v);
                    __attribute__((address_space(1))) kfd_u16 * bp = (__attribute__((address_space(1))) kfd_u16 *)(pb_em + (kfd_u64)lt * pad_bf16_nb1);
                    if (use_nt_p) __asm__ volatile("global_store_b16 %0, %1, off slc" :: "v"(bp), "v"((kfd_u32)bv) : "memory");
                    else *bp = bv;
                }}
                if (pf_em) {{
                    kfd_u16 fv = kfd_hc_f2h(v);
                    __attribute__((address_space(1))) kfd_u16 * fp = (__attribute__((address_space(1))) kfd_u16 *)(pf_em + (kfd_u64)lt * pad_f16_nb1);
                    if (use_nt_p) __asm__ volatile("global_store_b16 %0, %1, off slc" :: "v"(fp), "v"((kfd_u32)fv) : "memory");
                    else *fp = fv;
                }}
            }}
        }}
    }}"""

    return f"""
/* kfd-v2 dynamic HC_PRE WMMA: fmt={fmt} tt={tt} tok_per_wg={tok_per_wg} slc={slc_mode} lds={lds_bytes}B */
{_HC_COMMON_HELPERS}
__attribute__((amdgpu_kernel, amdgpu_flat_work_group_size(256, 256)))
void {symbol}(
    const __attribute__((address_space(1))) kfd_u8 * w_up,
    const __attribute__((address_space(1))) kfd_u8 * lo,
    const __attribute__((address_space(1))) kfd_u8 * x_hc,
    __attribute__((address_space(1))) kfd_u8 * dst,
    __attribute__((address_space(1))) kfd_u8 * pad_bf16,
    __attribute__((address_space(1))) kfd_u8 * pad_f16,
    kfd_u32 n_embd, kfd_u32 nt, float scale,
    kfd_u64 w_nb1, kfd_u64 lo_nb1, kfd_u64 x_nb1, kfd_u64 x_nb2,
    kfd_u64 d_nb1, kfd_u64 pad_bf16_nb1, kfd_u64 pad_f16_nb1) {{
    KFD_ASSERT_LDS_BUDGET({lds_bytes});
{lds_decl}
    const bool is_soa = (kfd_hc_uni_u32((kfd_u32)(w_nb1 >> 63)) != 0u);
    const kfd_u64 w_nb1_eff = w_nb1 & ~(1ULL << 63);
    const kfd_u64 w_rt_stride = 4ULL * 1088ULL;
    (void)is_soa; (void)w_rt_stride;
    const kfd_u32 tid  = __builtin_amdgcn_workitem_id_x();
    const kfd_u32 wid  = tid >> 5;
    const kfd_u32 lane = tid & 31u;
    const kfd_u32 lrc  = lane & 15u;
    const kfd_u32 lh   = lane >> 4;
    const kfd_u32 wm   = wid & 3u;
    const kfd_u32 wn   = wid >> 2;
    const kfd_u32 m_tiles = (n_embd == 0u) ? 0u : ((n_embd + 63u) >> 6);
    if (m_tiles == 0u) return;
    const kfd_u32 wg      = __builtin_amdgcn_workgroup_id_x();
    const kfd_u32 n_tile  = wg / m_tiles;
    const kfd_u32 m_tile  = wg - n_tile * m_tiles;
    const kfd_u32 m_base  = m_tile * 64u;
    const kfd_u32 t_base  = n_tile * {tok_per_wg}u;
    const kfd_u32 rem_tok = (nt > t_base) ? ((nt - t_base > {tok_per_wg}u) ? {tok_per_wg}u : (nt - t_base)) : 0u;
    const kfd_u32 r0     = tid >> 3;
    const kfd_u32 r1     = r0 + 32u;
    const kfd_u32 g8     = tid & 7u;
    const kfd_u32 row0   = m_base + r0;
    const kfd_u32 row1   = m_base + r1;
    const kfd_u32 s_off0 = r0 * 64u + (g8 ^ (r0 & 7u)) * 8u;
    const kfd_u32 s_off1 = r1 * 64u + (g8 ^ (r1 & 7u)) * 8u;
    const kfd_u32 em     = m_base + wm * 16u + lrc;
    const kfd_u32 lt_b   = wn * 16u + lh;
    const kfd_u32 sub_q  = g8 >> 2;
    const kfd_u32 q_off  = (g8 & 3u) * 8u;
    const kfd_u32 tok_l0 = t_base + r0;
    const kfd_u32 tok_l1 = t_base + r1;
    (void)sub_q; (void)q_off; (void)tok_l1;
    const bool use_slc_x = {use_slc_x_expr};
    const bool use_nt_d  = {use_nt_d_expr};
    const bool use_nt_p  = {use_nt_p_expr};
{lda_macro}
{body_loop}
    #undef K2HC_LDA_
}}
"""


def emit_hc_post_sig_rms_pack(symbol: str, spec: dict[str, Any]) -> str:
    """Emit a parameterized low-VGPR HC_POST mode 3/6 kernel."""
    slc_mode = spec.get("slc_mode", "auto")
    nt_pad_mode = spec.get("nt_pad_mode", "auto")
    unroll_s = int(spec.get("unroll_s", 0))
    ld_aux = int(spec.get("ld_aux", 2))
    st_mode = spec.get("st_mode", "slc")
    if slc_mode not in ("auto", "cached", "slc") or nt_pad_mode not in ("auto", "cached", "slc"):
        raise ValueError(f"hc_post_pack {symbol}: invalid slc/nt_pad mode")
    if ld_aux not in (0, 2, 4, 6) or st_mode not in ("slc", "norm"):
        raise ValueError(f"hc_post_pack {symbol}: invalid ld_aux={ld_aux} st_mode={st_mode}")
    use_nt_expr = {
        "auto": "(kfd_slc & 1u) ? true : ((kfd_slc & 2u) ? false : ((kfd_u64)n_embd * (kfd_u64)nt >= 1572864ull))",
        "cached": "false",
        "slc": "true",
    }[slc_mode]
    use_ntp_expr = {
        "auto": "(kfd_slc & 1u) ? true : ((kfd_slc & 2u) ? false : ((kfd_u64)n_embd * (kfd_u64)nt * 8ull > 31457280ull))",
        "cached": "false",
        "slc": "true",
    }[nt_pad_mode]
    _aux_tok = {0: "KFD_AUX_NORMAL", 2: "KFD_AUX_MALL", 4: "KFD_AUX_DLC", 6: "KFD_AUX_STREAM"}[ld_aux]
    ld_macro = (
        f"((kfd_hc_f32x4)__builtin_amdgcn_raw_buffer_load_b128((R_), (int)((IDX_) * 16u), 0, {_aux_tok}))"
        if ld_aux != 0 else "(P_)[(IDX_)]"
    )
    st_body = "if (use_nt) kfd_hc_st_nt_f32x4((V_), (P_)); else *(P_) = (V_);" if st_mode == "slc" else "*(P_) = (V_);"
    stp_body = "if (use_nt_pad) kfd_hc_st_nt_u32x2((V_), (P_)); else *(P_) = (V_);" if st_mode == "slc" else "*(P_) = (V_);"
    loop_pragma = "#pragma unroll" if unroll_s else "#pragma clang loop unroll(disable)"
    return f"""
/* kfd-v2 dynamic HC_POST sig+rms+pack: slc={slc_mode} nt_pad={nt_pad_mode} ld_aux={ld_aux} st={st_mode} unroll_s={unroll_s} lds=256B */
{_HC_COMMON_HELPERS}
__attribute__((amdgpu_kernel, amdgpu_flat_work_group_size(256, 256)))
void {symbol}(
    const __attribute__((address_space(1))) kfd_u8 * x,
    const __attribute__((address_space(1))) kfd_u8 * gx,
    const __attribute__((address_space(1))) kfd_u8 * shexp,
    const __attribute__((address_space(1))) kfd_u8 * moe,
    const __attribute__((address_space(1))) kfd_u8 * residual,
    const __attribute__((address_space(1))) kfd_u8 * post_in,
    const __attribute__((address_space(1))) kfd_u8 * rms_w,
    const __attribute__((address_space(1))) kfd_u8 * w_down,
    __attribute__((address_space(1))) kfd_u8 * h_dst,
    __attribute__((address_space(1))) kfd_u8 * norm_dst,
    __attribute__((address_space(1))) kfd_u8 * aux_dst,
    __attribute__((address_space(1))) kfd_u8 * silu_dst,
    kfd_u32 mode, kfd_u32 n_embd, kfd_u32 nt, kfd_u32 n_out, kfd_u32 silu_n, kfd_u32 kfd_slc,
    float p_sc, float p_bias, float eps, float d_sc, float d_bias,
    kfd_u64 x_nb1, kfd_u64 sh_nb1, kfd_u64 mo_nb1,
    kfd_u64 r_nb1, kfd_u64 r_nb2, kfd_u64 p_nb0, kfd_u64 p_nb1,
    kfd_u64 d_nb1, kfd_u64 d_nb2, kfd_u64 w_nb1, kfd_u64 n_nb1, kfd_u64 n_nb2,
    kfd_u64 wd_nb1, kfd_u64 aux_nb1, kfd_u64 silu_nb1) {{
    KFD_ASSERT_LDS_BUDGET(256);
    (void)w_down; (void)silu_dst; (void)silu_n; (void)d_sc; (void)d_bias; (void)wd_nb1; (void)silu_nb1;
    __attribute__((address_space(3), aligned(16))) static kfd_u8 lds_raw[256];
    const kfd_u32 tid  = __builtin_amdgcn_workitem_id_x();
    const kfd_u32 lane = tid & 31u;
    const kfd_u32 wid  = tid >> 5;
    const kfd_u32 it   = __builtin_amdgcn_workgroup_id_x();
    if (it >= nt || n_embd == 0u) return;
    const kfd_u32 n4   = n_embd >> 2;
    const kfd_u32 tid2 = tid + 256u;
    const bool ok1 = tid < n4, ok2 = tid2 < n4;
    const bool use_nt     = {use_nt_expr};
    const bool use_nt_pad = {use_ntp_expr};
    const float inv_n     = kfd_hc_rcp((float)n_embd);
    const kfd_u32 nb_row  = use_nt ? (n4 * 16u) : 0u;
    #define K2P_LD_(R_, P_, IDX_) (use_nt ? {ld_macro} : (P_)[(IDX_)])
    #define K2P_ST_(V_, P_) do {{ {st_body} }} while (0)
    #define K2P_STP_(V_, P_) do {{ {stp_body} }} while (0)
    __attribute__((address_space(3))) float * lds_sq = (__attribute__((address_space(3))) float *)(lds_raw + 32u);
    if (n4 > 512u) {{
        if (mode != 3u && mode != 6u) return;
        float g = 0.0f;
        if (mode == 6u) {{
            __attribute__((address_space(3))) float * lds_dot = (__attribute__((address_space(3))) float *)(lds_raw + 0u);
            const __attribute__((address_space(1))) kfd_hc_f32x4 * gw4 = (const __attribute__((address_space(1))) kfd_hc_f32x4 *)x;
            const __attribute__((address_space(1))) kfd_hc_f32x4 * gx4 = (const __attribute__((address_space(1))) kfd_hc_f32x4 *)(gx + (kfd_u64)it * x_nb1);
            __amdgpu_buffer_rsrc_t rgx = kfd_hc_rsrc(gx4, nb_row);
            float dacc = 0.0f;
            for (kfd_u32 i4 = tid; i4 < n4; i4 += 256u) {{
                kfd_hc_f32x4 gwa = gw4[i4];
                kfd_hc_f32x4 gxa = K2P_LD_(rgx, gx4, i4);
                dacc += gwa[0]*gxa[0] + gwa[1]*gxa[1] + gwa[2]*gxa[2] + gwa[3]*gxa[3];
            }}
            float dws = kfd_hc_warp_sum(dacc);
            if (lane == 0u) lds_dot[wid] = dws;
            KFD_LDS_BARRIER();
            g = kfd_hc_rcp(1.0f + kfd_hc_exp(-kfd_hc_lds8_sum(lds_dot)));
        }}
        const __attribute__((address_space(1))) kfd_hc_f32x4 * x4_s  = (const __attribute__((address_space(1))) kfd_hc_f32x4 *)(x + (kfd_u64)it * x_nb1);
        const __attribute__((address_space(1))) kfd_hc_f32x4 * sh4_s = (const __attribute__((address_space(1))) kfd_hc_f32x4 *)(shexp + (kfd_u64)it * sh_nb1);
        const __attribute__((address_space(1))) kfd_hc_f32x4 * mo4_s = (const __attribute__((address_space(1))) kfd_hc_f32x4 *)(moe + (kfd_u64)it * mo_nb1);
        __amdgpu_buffer_rsrc_t rx_s  = kfd_hc_rsrc(x4_s, nb_row);
        __amdgpu_buffer_rsrc_t rsh_s = kfd_hc_rsrc(sh4_s, nb_row);
        __amdgpu_buffer_rsrc_t rmo_s = kfd_hc_rsrc(mo4_s, nb_row);
        const __attribute__((address_space(1))) kfd_u8 * p_row_s = post_in + (kfd_u64)it * p_nb1;
        __attribute__((address_space(1))) kfd_u8 * pad_row_s = aux_dst ? (aux_dst + (kfd_u64)it * aux_nb1) : (__attribute__((address_space(1))) kfd_u8 *)0;
        {loop_pragma}
        for (kfd_u32 s = 0u; s < 4u; ++s) {{
            float raw_s = *(const __attribute__((address_space(1))) float *)(p_row_s + (kfd_u64)s * p_nb0);
            float pv_s = kfd_hc_rcp(1.0f + kfd_hc_exp(-raw_s)) * p_sc + p_bias;
            const __attribute__((address_space(1))) kfd_hc_f32x4 * r4_s = (const __attribute__((address_space(1))) kfd_hc_f32x4 *)(residual + (kfd_u64)it * r_nb2 + (kfd_u64)s * r_nb1);
            __amdgpu_buffer_rsrc_t rr_s = kfd_hc_rsrc(r4_s, nb_row);
            __attribute__((address_space(1))) kfd_hc_f32x4 * h4_s = (__attribute__((address_space(1))) kfd_hc_f32x4 *)(h_dst + (kfd_u64)it * d_nb2 + (kfd_u64)s * d_nb1);
            float sq_s = 0.0f;
            for (kfd_u32 i4 = tid; i4 < n4; i4 += 256u) {{
                kfd_hc_f32x4 xv_ = (mode == 3u) ? K2P_LD_(rx_s, x4_s, i4) : (K2P_LD_(rmo_s, mo4_s, i4) + K2P_LD_(rsh_s, sh4_s, i4) * g);
                kfd_hc_f32x4 cv_ = xv_ * pv_s + K2P_LD_(rr_s, r4_s, i4);
                K2P_ST_(cv_, h4_s + i4);
                sq_s += cv_[0]*cv_[0] + cv_[1]*cv_[1] + cv_[2]*cv_[2] + cv_[3]*cv_[3];
            }}
            float ws_s = kfd_hc_warp_sum(sq_s);
            if (lane == 0u) lds_sq[s * 8u + wid] = ws_s;
            KFD_LDS_BARRIER();
            float inv_s = kfd_hc_rsqrt(kfd_hc_lds8_sum(lds_sq + s * 8u) * inv_n + eps);
            if (norm_dst || pad_row_s) {{
                const __attribute__((address_space(1))) kfd_hc_f32x4 * w4_s = (const __attribute__((address_space(1))) kfd_hc_f32x4 *)(rms_w + (kfd_u64)s * w_nb1);
                __attribute__((address_space(1))) kfd_hc_f32x4 * nd4_s = norm_dst ? (__attribute__((address_space(1))) kfd_hc_f32x4 *)(norm_dst + (kfd_u64)it * n_nb2 + (kfd_u64)s * n_nb1) : (__attribute__((address_space(1))) kfd_hc_f32x4 *)0;
                __attribute__((address_space(1))) kfd_hc_u32x2 * bp_s = pad_row_s ? (__attribute__((address_space(1))) kfd_hc_u32x2 *)(pad_row_s + (kfd_u64)(s * n_embd) * 2u) : (__attribute__((address_space(1))) kfd_hc_u32x2 *)0;
                for (kfd_u32 i4 = tid; i4 < n4; i4 += 256u) {{
                    kfd_hc_f32x4 nv_ = h4_s[i4] * (w4_s[i4] * inv_s);
                    if (nd4_s) K2P_ST_(nv_, nd4_s + i4);
                    if (bp_s) K2P_STP_(((kfd_hc_u32x2){{kfd_hc_pk_f16(nv_[0], nv_[1]), kfd_hc_pk_f16(nv_[2], nv_[3])}}), bp_s + i4);
                }}
            }}
        }}
        if (pad_row_s && n_out > 4u * n_embd) {{
            for (kfd_u32 k0 = 4u * n_embd + tid * 4u; k0 < n_out; k0 += 1024u) {{
                if (k0 + 4u <= n_out) {{
                    K2P_STP_(((kfd_hc_u32x2){{0u, 0u}}), (__attribute__((address_space(1))) kfd_hc_u32x2 *)(pad_row_s + (kfd_u64)k0 * 2u));
                }} else {{
                    for (kfd_u32 kk = k0; kk < n_out; ++kk) {{
                        *(__attribute__((address_space(1))) kfd_u16 *)(pad_row_s + (kfd_u64)kk * 2u) = 0u;
                    }}
                }}
            }}
        }}
        return;
    }}
    kfd_hc_f32x4 xa = {{0,0,0,0}}, xb = {{0,0,0,0}};
    if (mode == 3u) {{
        const __attribute__((address_space(1))) kfd_hc_f32x4 * x4 = (const __attribute__((address_space(1))) kfd_hc_f32x4 *)(x + (kfd_u64)it * x_nb1);
        __amdgpu_buffer_rsrc_t rx = kfd_hc_rsrc(x4, nb_row);
        if (ok1) xa = K2P_LD_(rx, x4, tid);
        if (ok2) xb = K2P_LD_(rx, x4, tid2);
    }} else if (mode == 6u) {{
        __attribute__((address_space(3))) float * lds_dot = (__attribute__((address_space(3))) float *)(lds_raw + 0u);
        const __attribute__((address_space(1))) kfd_hc_f32x4 * gw4 = (const __attribute__((address_space(1))) kfd_hc_f32x4 *)x;
        const __attribute__((address_space(1))) kfd_hc_f32x4 * gx4 = (const __attribute__((address_space(1))) kfd_hc_f32x4 *)(gx + (kfd_u64)it * x_nb1);
        const __attribute__((address_space(1))) kfd_hc_f32x4 * sh4 = (const __attribute__((address_space(1))) kfd_hc_f32x4 *)(shexp + (kfd_u64)it * sh_nb1);
        const __attribute__((address_space(1))) kfd_hc_f32x4 * mo4 = (const __attribute__((address_space(1))) kfd_hc_f32x4 *)(moe + (kfd_u64)it * mo_nb1);
        __amdgpu_buffer_rsrc_t rgx = kfd_hc_rsrc(gx4, nb_row);
        __amdgpu_buffer_rsrc_t rsh = kfd_hc_rsrc(sh4, nb_row);
        __amdgpu_buffer_rsrc_t rmo = kfd_hc_rsrc(mo4, nb_row);
        kfd_hc_f32x4 gwa = ok1 ? gw4[tid] : (kfd_hc_f32x4){{0,0,0,0}};
        kfd_hc_f32x4 gxa = ok1 ? K2P_LD_(rgx, gx4, tid) : (kfd_hc_f32x4){{0,0,0,0}};
        kfd_hc_f32x4 gwb = ok2 ? gw4[tid2] : (kfd_hc_f32x4){{0,0,0,0}};
        kfd_hc_f32x4 gxb = ok2 ? K2P_LD_(rgx, gx4, tid2) : (kfd_hc_f32x4){{0,0,0,0}};
        float dacc = gwa[0]*gxa[0] + gwa[1]*gxa[1] + gwa[2]*gxa[2] + gwa[3]*gxa[3]
                   + gwb[0]*gxb[0] + gwb[1]*gxb[1] + gwb[2]*gxb[2] + gwb[3]*gxb[3];
        float dws = kfd_hc_warp_sum(dacc);
        if (lane == 0u) lds_dot[wid] = dws;
        kfd_hc_f32x4 sha = ok1 ? K2P_LD_(rsh, sh4, tid)  : (kfd_hc_f32x4){{0,0,0,0}};
        kfd_hc_f32x4 moa = ok1 ? K2P_LD_(rmo, mo4, tid)  : (kfd_hc_f32x4){{0,0,0,0}};
        kfd_hc_f32x4 shb = ok2 ? K2P_LD_(rsh, sh4, tid2) : (kfd_hc_f32x4){{0,0,0,0}};
        kfd_hc_f32x4 mob = ok2 ? K2P_LD_(rmo, mo4, tid2) : (kfd_hc_f32x4){{0,0,0,0}};
        KFD_LDS_BARRIER();
        float g = kfd_hc_rcp(1.0f + kfd_hc_exp(-kfd_hc_lds8_sum(lds_dot)));
        xa = moa + sha * g;
        xb = mob + shb * g;
    }} else {{
        return;
    }}
    const __attribute__((address_space(1))) kfd_u8 * p_row = post_in + (kfd_u64)it * p_nb1;
    __attribute__((address_space(1))) kfd_u8 * pad_row = aux_dst ? (aux_dst + (kfd_u64)it * aux_nb1) : (__attribute__((address_space(1))) kfd_u8 *)0;
    const __attribute__((address_space(1))) kfd_hc_f32x4 * r4_0 = (const __attribute__((address_space(1))) kfd_hc_f32x4 *)(residual + (kfd_u64)it * r_nb2);
    __amdgpu_buffer_rsrc_t rr0 = kfd_hc_rsrc(r4_0, nb_row);
    kfd_hc_f32x4 ra = ok1 ? K2P_LD_(rr0, r4_0, tid)  : (kfd_hc_f32x4){{0,0,0,0}};
    kfd_hc_f32x4 rb = ok2 ? K2P_LD_(rr0, r4_0, tid2) : (kfd_hc_f32x4){{0,0,0,0}};
    float raw = *(const __attribute__((address_space(1))) float *)p_row;
    {loop_pragma}
    for (kfd_u32 s = 0u; s < 4u; ++s) {{
        const __attribute__((address_space(1))) kfd_hc_f32x4 * w4 = (const __attribute__((address_space(1))) kfd_hc_f32x4 *)(rms_w + (kfd_u64)s * w_nb1);
        kfd_hc_f32x4 wa = ok1 ? w4[tid]  : (kfd_hc_f32x4){{0,0,0,0}};
        kfd_hc_f32x4 wb = ok2 ? w4[tid2] : (kfd_hc_f32x4){{0,0,0,0}};
        float pv = kfd_hc_rcp(1.0f + kfd_hc_exp(-raw)) * p_sc + p_bias;
        __attribute__((address_space(1))) kfd_hc_f32x4 * h4 = (__attribute__((address_space(1))) kfd_hc_f32x4 *)(h_dst + (kfd_u64)it * d_nb2 + (kfd_u64)s * d_nb1);
        kfd_hc_f32x4 ca = xa * pv + ra;
        kfd_hc_f32x4 cb = xb * pv + rb;
        float sq = 0.0f;
        if (ok1) {{ K2P_ST_(ca, h4 + tid);  sq += ca[0]*ca[0] + ca[1]*ca[1] + ca[2]*ca[2] + ca[3]*ca[3]; }}
        if (ok2) {{ K2P_ST_(cb, h4 + tid2); sq += cb[0]*cb[0] + cb[1]*cb[1] + cb[2]*cb[2] + cb[3]*cb[3]; }}
        float ws = kfd_hc_warp_sum(sq);
        if (lane == 0u) lds_sq[s * 8u + wid] = ws;
        kfd_hc_f32x4 ra_n = {{0,0,0,0}}, rb_n = {{0,0,0,0}};
        float raw_n = 0.0f;
        if (s + 1u < 4u) {{
            const __attribute__((address_space(1))) kfd_hc_f32x4 * r4_n = (const __attribute__((address_space(1))) kfd_hc_f32x4 *)(residual + (kfd_u64)it * r_nb2 + (kfd_u64)(s + 1u) * r_nb1);
            __amdgpu_buffer_rsrc_t rrn = kfd_hc_rsrc(r4_n, nb_row);
            if (ok1) ra_n = K2P_LD_(rrn, r4_n, tid);
            if (ok2) rb_n = K2P_LD_(rrn, r4_n, tid2);
            raw_n = *(const __attribute__((address_space(1))) float *)(p_row + (kfd_u64)(s + 1u) * p_nb0);
        }}
        KFD_LDS_BARRIER();
        float inv = kfd_hc_rsqrt(kfd_hc_lds8_sum(lds_sq + s * 8u) * inv_n + eps);
        kfd_hc_f32x4 na = ca * (wa * inv);
        kfd_hc_f32x4 nb = cb * (wb * inv);
        if (norm_dst) {{
            __attribute__((address_space(1))) kfd_hc_f32x4 * nd4 = (__attribute__((address_space(1))) kfd_hc_f32x4 *)(norm_dst + (kfd_u64)it * n_nb2 + (kfd_u64)s * n_nb1);
            if (ok1) K2P_ST_(na, nd4 + tid);
            if (ok2) K2P_ST_(nb, nd4 + tid2);
        }}
        if (pad_row) {{
            __attribute__((address_space(1))) kfd_hc_u32x2 * bp = (__attribute__((address_space(1))) kfd_hc_u32x2 *)(pad_row + (kfd_u64)(s * n_embd) * 2u);
            if (ok1) K2P_STP_(((kfd_hc_u32x2){{kfd_hc_pk_f16(na[0], na[1]), kfd_hc_pk_f16(na[2], na[3])}}), bp + tid);
            if (ok2) K2P_STP_(((kfd_hc_u32x2){{kfd_hc_pk_f16(nb[0], nb[1]), kfd_hc_pk_f16(nb[2], nb[3])}}), bp + tid2);
        }}
        ra = ra_n; rb = rb_n; raw = raw_n;
    }}
    if (pad_row && n_out > 4u * n_embd) {{
        for (kfd_u32 k0 = 4u * n_embd + tid * 4u; k0 < n_out; k0 += 1024u) {{
            if (k0 + 4u <= n_out) {{
                K2P_STP_(((kfd_hc_u32x2){{0u, 0u}}), (__attribute__((address_space(1))) kfd_hc_u32x2 *)(pad_row + (kfd_u64)k0 * 2u));
            }} else {{
                for (kfd_u32 kk = k0; kk < n_out; ++kk) {{
                    *(__attribute__((address_space(1))) kfd_u16 *)(pad_row + (kfd_u64)kk * 2u) = 0u;
                }}
            }}
        }}
    }}
    #undef K2P_STP_
    #undef K2P_ST_
    #undef K2P_LD_
}}
"""


def emit_hc_post_persistent_1bar(symbol: str, spec: dict[str, Any]) -> str:
    """Emit a 100%-FP32 persistent single-barrier-per-token HC_POST (mode 3/6) kernel.

    Theory (AMD RDNA3 / persistent RMSNorm):
      - Keeps all 4 streams' rms_w resident in registers across tokens (0 reloads!).
      - Computes all 4 sums-of-squares in parallel and reduces them in ONE barrier/token (4x -> 1x).
      - Normalizes + writes h_dst / norm_dst / aux_dst in a single pass with tunable ld_aux & st_mode.
    """
    ld_aux = int(spec.get("ld_aux", 6))
    st_mode = spec.get("st_mode", "norm")
    nt_pad_mode = spec.get("nt_pad_mode", "cached")
    if ld_aux not in (0, 2, 4, 6) or st_mode not in ("slc", "norm") or nt_pad_mode not in ("cached", "slc"):
        raise ValueError(f"hc_post_p1bar {symbol}: invalid ld_aux={ld_aux} st={st_mode} nt_pad={nt_pad_mode}")
    _aux_tok_p = {0: "KFD_AUX_NORMAL", 2: "KFD_AUX_MALL", 4: "KFD_AUX_DLC", 6: "KFD_AUX_STREAM"}[ld_aux]
    ld_expr = (
        f"((kfd_hc_f32x4)__builtin_amdgcn_raw_buffer_load_b128((R_), (int)((IDX_) * 16u), 0, {_aux_tok_p}))"
        if ld_aux != 0 else "(P_)[(IDX_)]"
    )
    st_expr = "kfd_hc_st_nt_f32x4((V_), (P_));" if st_mode == "slc" else "*(P_) = (V_);"
    stp_expr = "kfd_hc_st_nt_u32x2((V_), (P_));" if nt_pad_mode == "slc" else "*(P_) = (V_);"
    return f"""
/* kfd-v2 persistent 1-barrier FP32 HC_POST: ld_aux={ld_aux} st={st_mode} nt_pad={nt_pad_mode} lds=160B */
{_HC_COMMON_HELPERS}
__attribute__((amdgpu_kernel, amdgpu_flat_work_group_size(256, 256)))
void {symbol}(
    const __attribute__((address_space(1))) kfd_u8 * x,
    const __attribute__((address_space(1))) kfd_u8 * gx,
    const __attribute__((address_space(1))) kfd_u8 * shexp,
    const __attribute__((address_space(1))) kfd_u8 * moe,
    const __attribute__((address_space(1))) kfd_u8 * residual,
    const __attribute__((address_space(1))) kfd_u8 * post_in,
    const __attribute__((address_space(1))) kfd_u8 * rms_w,
    const __attribute__((address_space(1))) kfd_u8 * w_down,
    __attribute__((address_space(1))) kfd_u8 * h_dst,
    __attribute__((address_space(1))) kfd_u8 * norm_dst,
    __attribute__((address_space(1))) kfd_u8 * aux_dst,
    __attribute__((address_space(1))) kfd_u8 * silu_dst,
    kfd_u32 mode, kfd_u32 n_embd, kfd_u32 nt, kfd_u32 n_out, kfd_u32 silu_n, kfd_u32 kfd_slc,
    float p_sc, float p_bias, float eps, float d_sc, float d_bias,
    kfd_u64 x_nb1, kfd_u64 sh_nb1, kfd_u64 mo_nb1,
    kfd_u64 r_nb1, kfd_u64 r_nb2, kfd_u64 p_nb0, kfd_u64 p_nb1,
    kfd_u64 d_nb1, kfd_u64 d_nb2, kfd_u64 w_nb1, kfd_u64 n_nb1, kfd_u64 n_nb2,
    kfd_u64 wd_nb1, kfd_u64 aux_nb1, kfd_u64 silu_nb1) {{
    KFD_ASSERT_LDS_BUDGET(320);
    (void)w_down; (void)silu_dst; (void)silu_n; (void)d_sc; (void)d_bias; (void)wd_nb1; (void)silu_nb1; (void)kfd_slc;
    __attribute__((address_space(3), aligned(16))) static float lds_sq_db[2][5 * 8];
    kfd_u32 sq_buf = 0u;
    const kfd_u32 tid  = __builtin_amdgcn_workitem_id_x();
    const kfd_u32 lane = tid & 31u;
    const kfd_u32 wid  = tid >> 5;
    const kfd_u32 n4   = n_embd >> 2;
    const kfd_u32 tid2 = tid + 256u;
    const bool ok1 = tid < n4, ok2 = tid2 < n4;
    if ((mode != 3u && mode != 6u) || n_embd == 0u) return;
    const float inv_n  = kfd_hc_rcp((float)n_embd);
    const kfd_u32 nb_row = n4 * 16u;
    #define K2PB_LD_(R_, P_, IDX_) {ld_expr}
    #define K2PB_ST_(V_, P_) do {{ {st_expr} }} while (0)
    #define K2PB_STP_(V_, P_) do {{ {stp_expr} }} while (0)
    if (n4 > 512u) {{
        const kfd_u32 grid_s = __builtin_amdgcn_grid_size_x() >> 8;
        for (kfd_u32 it = __builtin_amdgcn_workgroup_id_x(); it < nt; it += grid_s) {{
            __attribute__((address_space(3))) float * lds_sq = lds_sq_db[sq_buf];
            sq_buf ^= 1u;
            float g = 0.0f;
            if (mode == 6u) {{
                const __attribute__((address_space(1))) kfd_hc_f32x4 * gw4_s = (const __attribute__((address_space(1))) kfd_hc_f32x4 *)x;
                const __attribute__((address_space(1))) kfd_hc_f32x4 * gx4_s = (const __attribute__((address_space(1))) kfd_hc_f32x4 *)(gx + (kfd_u64)it * x_nb1);
                __amdgpu_buffer_rsrc_t rgx_s = kfd_hc_rsrc(gx4_s, nb_row);
                float dacc = 0.0f;
                for (kfd_u32 i4 = tid; i4 < n4; i4 += 256u) {{
                    kfd_hc_f32x4 gwa_s = gw4_s[i4], gxa_s = K2PB_LD_(rgx_s, gx4_s, i4);
                    dacc += gwa_s[0]*gxa_s[0]+gwa_s[1]*gxa_s[1]+gwa_s[2]*gxa_s[2]+gwa_s[3]*gxa_s[3];
                }}
                float dws = kfd_hc_warp_sum(dacc);
                if (lane == 0u) lds_sq[32u + wid] = dws;
                KFD_LDS_BARRIER();
                g = kfd_hc_rcp(1.0f + kfd_hc_exp(-kfd_hc_lds8_sum(lds_sq + 32u)));
            }}
            const __attribute__((address_space(1))) kfd_hc_f32x4 * x4_s  = (const __attribute__((address_space(1))) kfd_hc_f32x4 *)(x + (kfd_u64)it * x_nb1);
            const __attribute__((address_space(1))) kfd_hc_f32x4 * sh4_s = (const __attribute__((address_space(1))) kfd_hc_f32x4 *)(shexp + (kfd_u64)it * sh_nb1);
            const __attribute__((address_space(1))) kfd_hc_f32x4 * mo4_s = (const __attribute__((address_space(1))) kfd_hc_f32x4 *)(moe + (kfd_u64)it * mo_nb1);
            __amdgpu_buffer_rsrc_t rx_s  = kfd_hc_rsrc(x4_s, nb_row);
            __amdgpu_buffer_rsrc_t rsh_s = kfd_hc_rsrc(sh4_s, nb_row);
            __amdgpu_buffer_rsrc_t rmo_s = kfd_hc_rsrc(mo4_s, nb_row);
            const __attribute__((address_space(1))) kfd_u8 * p_row_s = post_in + (kfd_u64)it * p_nb1;
            __attribute__((address_space(1))) kfd_u8 * pad_row_s = aux_dst ? (aux_dst + (kfd_u64)it * aux_nb1) : (__attribute__((address_space(1))) kfd_u8 *)0;
            for (kfd_u32 s = 0u; s < 4u; ++s) {{
                float pv_s = kfd_hc_rcp(1.0f + kfd_hc_exp(-*(const __attribute__((address_space(1))) float *)(p_row_s + (kfd_u64)s * p_nb0))) * p_sc + p_bias;
                const __attribute__((address_space(1))) kfd_hc_f32x4 * r4_s = (const __attribute__((address_space(1))) kfd_hc_f32x4 *)(residual + (kfd_u64)it * r_nb2 + (kfd_u64)s * r_nb1);
                __amdgpu_buffer_rsrc_t rr_s = kfd_hc_rsrc(r4_s, nb_row);
                __attribute__((address_space(1))) kfd_hc_f32x4 * h4_s = (__attribute__((address_space(1))) kfd_hc_f32x4 *)(h_dst + (kfd_u64)it * d_nb2 + (kfd_u64)s * d_nb1);
                float sq_s = 0.0f;
                for (kfd_u32 i4 = tid; i4 < n4; i4 += 256u) {{
                    kfd_hc_f32x4 xv_ = (mode == 3u) ? K2PB_LD_(rx_s, x4_s, i4) : (K2PB_LD_(rmo_s, mo4_s, i4) + K2PB_LD_(rsh_s, sh4_s, i4) * g);
                    kfd_hc_f32x4 cv_ = xv_ * pv_s + K2PB_LD_(rr_s, r4_s, i4);
                    K2PB_ST_(cv_, h4_s + i4);
                    sq_s += cv_[0]*cv_[0]+cv_[1]*cv_[1]+cv_[2]*cv_[2]+cv_[3]*cv_[3];
                }}
                float ws_s = kfd_hc_warp_sum(sq_s);
                if (lane == 0u) lds_sq[s * 8u + wid] = ws_s;
            }}
            KFD_LDS_BARRIER();
            for (kfd_u32 s = 0u; s < 4u; ++s) {{
                if (norm_dst || pad_row_s) {{
                    float inv_s = kfd_hc_rsqrt(kfd_hc_lds8_sum(lds_sq + s * 8u) * inv_n + eps);
                    const __attribute__((address_space(1))) kfd_hc_f32x4 * w4_s = (const __attribute__((address_space(1))) kfd_hc_f32x4 *)(rms_w + (kfd_u64)s * w_nb1);
                    __attribute__((address_space(1))) kfd_hc_f32x4 * h4_s = (__attribute__((address_space(1))) kfd_hc_f32x4 *)(h_dst + (kfd_u64)it * d_nb2 + (kfd_u64)s * d_nb1);
                    __attribute__((address_space(1))) kfd_hc_f32x4 * nd4_s = norm_dst ? (__attribute__((address_space(1))) kfd_hc_f32x4 *)(norm_dst + (kfd_u64)it * n_nb2 + (kfd_u64)s * n_nb1) : (__attribute__((address_space(1))) kfd_hc_f32x4 *)0;
                    __attribute__((address_space(1))) kfd_hc_u32x2 * bp_s = pad_row_s ? (__attribute__((address_space(1))) kfd_hc_u32x2 *)(pad_row_s + (kfd_u64)(s * n_embd) * 2u) : (__attribute__((address_space(1))) kfd_hc_u32x2 *)0;
                    for (kfd_u32 i4 = tid; i4 < n4; i4 += 256u) {{
                        kfd_hc_f32x4 nv_ = h4_s[i4] * (w4_s[i4] * inv_s);
                        if (nd4_s) K2PB_ST_(nv_, nd4_s + i4);
                        if (bp_s) K2PB_STP_(((kfd_hc_u32x2){{kfd_hc_pk_f16(nv_[0], nv_[1]), kfd_hc_pk_f16(nv_[2], nv_[3])}}), bp_s + i4);
                    }}
                }}
            }}
            if (pad_row_s && n_out > 4u * n_embd) {{
                for (kfd_u32 k0 = 4u * n_embd + tid * 4u; k0 < n_out; k0 += 1024u) {{
                    if (k0 + 4u <= n_out) {{
                        K2PB_STP_(((kfd_hc_u32x2){{0u, 0u}}), (__attribute__((address_space(1))) kfd_hc_u32x2 *)(pad_row_s + (kfd_u64)k0 * 2u));
                    }} else {{
                        for (kfd_u32 kk = k0; kk < n_out; ++kk) {{
                            *(__attribute__((address_space(1))) kfd_u16 *)(pad_row_s + (kfd_u64)kk * 2u) = 0u;
                        }}
                    }}
                }}
            }}
        }}
        return;
    }}
    // Hoist all 4 streams' rms_w into registers ONCE per persistent WG (zero reloads across tokens!)
    kfd_hc_f32x4 wa0={{0,0,0,0}}, wb0={{0,0,0,0}}, wa1={{0,0,0,0}}, wb1={{0,0,0,0}};
    kfd_hc_f32x4 wa2={{0,0,0,0}}, wb2={{0,0,0,0}}, wa3={{0,0,0,0}}, wb3={{0,0,0,0}};
    {{
        const __attribute__((address_space(1))) kfd_hc_f32x4 * wp;
        wp = (const __attribute__((address_space(1))) kfd_hc_f32x4 *)(rms_w + 0ULL * w_nb1);
        if (ok1) wa0 = wp[tid]; if (ok2) wb0 = wp[tid2];
        wp = (const __attribute__((address_space(1))) kfd_hc_f32x4 *)(rms_w + 1ULL * w_nb1);
        if (ok1) wa1 = wp[tid]; if (ok2) wb1 = wp[tid2];
        wp = (const __attribute__((address_space(1))) kfd_hc_f32x4 *)(rms_w + 2ULL * w_nb1);
        if (ok1) wa2 = wp[tid]; if (ok2) wb2 = wp[tid2];
        wp = (const __attribute__((address_space(1))) kfd_hc_f32x4 *)(rms_w + 3ULL * w_nb1);
        if (ok1) wa3 = wp[tid]; if (ok2) wb3 = wp[tid2];
    }}
    kfd_hc_f32x4 gwa = {{0,0,0,0}}, gwb = {{0,0,0,0}};
    if (mode == 6u) {{
        const __attribute__((address_space(1))) kfd_hc_f32x4 * gw4 = (const __attribute__((address_space(1))) kfd_hc_f32x4 *)x;
        if (ok1) gwa = gw4[tid];
        if (ok2) gwb = gw4[tid2];
    }}
    // NOTE: __builtin_amdgcn_grid_size_x() returns THREADS (bx=256 * n_wgs) on gfx1151 KFD dispatch!
    const kfd_u32 grid = __builtin_amdgcn_grid_size_x() >> 8;
    for (kfd_u32 it = __builtin_amdgcn_workgroup_id_x(); it < nt; it += grid) {{
        __attribute__((address_space(3))) float * lds_sq = lds_sq_db[sq_buf];
        sq_buf ^= 1u;
        kfd_hc_f32x4 xa = {{0,0,0,0}}, xb = {{0,0,0,0}};
        if (mode == 3u) {{
            const __attribute__((address_space(1))) kfd_hc_f32x4 * x4 = (const __attribute__((address_space(1))) kfd_hc_f32x4 *)(x + (kfd_u64)it * x_nb1);
            __amdgpu_buffer_rsrc_t rx = kfd_hc_rsrc(x4, nb_row);
            if (ok1) xa = K2PB_LD_(rx, x4, tid);
            if (ok2) xb = K2PB_LD_(rx, x4, tid2);
        }} else {{
            const __attribute__((address_space(1))) kfd_hc_f32x4 * gx4 = (const __attribute__((address_space(1))) kfd_hc_f32x4 *)(gx + (kfd_u64)it * x_nb1);
            const __attribute__((address_space(1))) kfd_hc_f32x4 * sh4 = (const __attribute__((address_space(1))) kfd_hc_f32x4 *)(shexp + (kfd_u64)it * sh_nb1);
            const __attribute__((address_space(1))) kfd_hc_f32x4 * mo4 = (const __attribute__((address_space(1))) kfd_hc_f32x4 *)(moe + (kfd_u64)it * mo_nb1);
            __amdgpu_buffer_rsrc_t rgx = kfd_hc_rsrc(gx4, nb_row);
            __amdgpu_buffer_rsrc_t rsh = kfd_hc_rsrc(sh4, nb_row);
            __amdgpu_buffer_rsrc_t rmo = kfd_hc_rsrc(mo4, nb_row);
            kfd_hc_f32x4 gxa = ok1 ? K2PB_LD_(rgx, gx4, tid)  : (kfd_hc_f32x4){{0,0,0,0}};
            kfd_hc_f32x4 gxb = ok2 ? K2PB_LD_(rgx, gx4, tid2) : (kfd_hc_f32x4){{0,0,0,0}};
            float dws = kfd_hc_warp_sum(gwa[0]*gxa[0]+gwa[1]*gxa[1]+gwa[2]*gxa[2]+gwa[3]*gxa[3]
                                      + gwb[0]*gxb[0]+gwb[1]*gxb[1]+gwb[2]*gxb[2]+gwb[3]*gxb[3]);
            if (lane == 0u) lds_sq[32u + wid] = dws;
            kfd_hc_f32x4 sha = ok1 ? K2PB_LD_(rsh, sh4, tid)  : (kfd_hc_f32x4){{0,0,0,0}};
            kfd_hc_f32x4 moa = ok1 ? K2PB_LD_(rmo, mo4, tid)  : (kfd_hc_f32x4){{0,0,0,0}};
            kfd_hc_f32x4 shb = ok2 ? K2PB_LD_(rsh, sh4, tid2) : (kfd_hc_f32x4){{0,0,0,0}};
            kfd_hc_f32x4 mob = ok2 ? K2PB_LD_(rmo, mo4, tid2) : (kfd_hc_f32x4){{0,0,0,0}};
            KFD_LDS_BARRIER();
            float g = kfd_hc_rcp(1.0f + kfd_hc_exp(-kfd_hc_lds8_sum(lds_sq + 32u)));
            xa = moa + sha * g;
            xb = mob + shb * g;
        }}
        const __attribute__((address_space(1))) kfd_u8 * p_row = post_in + (kfd_u64)it * p_nb1;
        __attribute__((address_space(1))) kfd_u8 * pad_row = aux_dst ? (aux_dst + (kfd_u64)it * aux_nb1) : (__attribute__((address_space(1))) kfd_u8 *)0;
        const float pv0 = kfd_hc_rcp(1.0f + kfd_hc_exp(-*(const __attribute__((address_space(1))) float *)(p_row + 0ULL * p_nb0))) * p_sc + p_bias;
        const float pv1 = kfd_hc_rcp(1.0f + kfd_hc_exp(-*(const __attribute__((address_space(1))) float *)(p_row + 1ULL * p_nb0))) * p_sc + p_bias;
        const float pv2 = kfd_hc_rcp(1.0f + kfd_hc_exp(-*(const __attribute__((address_space(1))) float *)(p_row + 2ULL * p_nb0))) * p_sc + p_bias;
        const float pv3 = kfd_hc_rcp(1.0f + kfd_hc_exp(-*(const __attribute__((address_space(1))) float *)(p_row + 3ULL * p_nb0))) * p_sc + p_bias;
        const __attribute__((address_space(1))) kfd_hc_f32x4 * r4;
        __attribute__((address_space(1))) kfd_hc_f32x4 * h4;
        kfd_hc_f32x4 ca0={{0,0,0,0}}, cb0={{0,0,0,0}}, ca1={{0,0,0,0}}, cb1={{0,0,0,0}};
        kfd_hc_f32x4 ca2={{0,0,0,0}}, cb2={{0,0,0,0}}, ca3={{0,0,0,0}}, cb3={{0,0,0,0}};
        float sq;
        r4 = (const __attribute__((address_space(1))) kfd_hc_f32x4 *)(residual + (kfd_u64)it * r_nb2 + 0ULL * r_nb1);
        h4 = (__attribute__((address_space(1))) kfd_hc_f32x4 *)(h_dst + (kfd_u64)it * d_nb2 + 0ULL * d_nb1);
        sq = 0.0f;
        {{ __amdgpu_buffer_rsrc_t rr = kfd_hc_rsrc(r4, nb_row);
           if (ok1) {{ ca0 = xa * pv0 + K2PB_LD_(rr, r4, tid);  K2PB_ST_(ca0, h4 + tid);  sq += ca0[0]*ca0[0]+ca0[1]*ca0[1]+ca0[2]*ca0[2]+ca0[3]*ca0[3]; }}
           if (ok2) {{ cb0 = xb * pv0 + K2PB_LD_(rr, r4, tid2); K2PB_ST_(cb0, h4 + tid2); sq += cb0[0]*cb0[0]+cb0[1]*cb0[1]+cb0[2]*cb0[2]+cb0[3]*cb0[3]; }} }}
        {{ float ws = kfd_hc_warp_sum(sq); if (lane == 0u) lds_sq[0u + wid] = ws; }}
        r4 = (const __attribute__((address_space(1))) kfd_hc_f32x4 *)(residual + (kfd_u64)it * r_nb2 + 1ULL * r_nb1);
        h4 = (__attribute__((address_space(1))) kfd_hc_f32x4 *)(h_dst + (kfd_u64)it * d_nb2 + 1ULL * d_nb1);
        sq = 0.0f;
        {{ __amdgpu_buffer_rsrc_t rr = kfd_hc_rsrc(r4, nb_row);
           if (ok1) {{ ca1 = xa * pv1 + K2PB_LD_(rr, r4, tid);  K2PB_ST_(ca1, h4 + tid);  sq += ca1[0]*ca1[0]+ca1[1]*ca1[1]+ca1[2]*ca1[2]+ca1[3]*ca1[3]; }}
           if (ok2) {{ cb1 = xb * pv1 + K2PB_LD_(rr, r4, tid2); K2PB_ST_(cb1, h4 + tid2); sq += cb1[0]*cb1[0]+cb1[1]*cb1[1]+cb1[2]*cb1[2]+cb1[3]*cb1[3]; }} }}
        {{ float ws = kfd_hc_warp_sum(sq); if (lane == 0u) lds_sq[8u + wid] = ws; }}
        r4 = (const __attribute__((address_space(1))) kfd_hc_f32x4 *)(residual + (kfd_u64)it * r_nb2 + 2ULL * r_nb1);
        h4 = (__attribute__((address_space(1))) kfd_hc_f32x4 *)(h_dst + (kfd_u64)it * d_nb2 + 2ULL * d_nb1);
        sq = 0.0f;
        {{ __amdgpu_buffer_rsrc_t rr = kfd_hc_rsrc(r4, nb_row);
           if (ok1) {{ ca2 = xa * pv2 + K2PB_LD_(rr, r4, tid);  K2PB_ST_(ca2, h4 + tid);  sq += ca2[0]*ca2[0]+ca2[1]*ca2[1]+ca2[2]*ca2[2]+ca2[3]*ca2[3]; }}
           if (ok2) {{ cb2 = xb * pv2 + K2PB_LD_(rr, r4, tid2); K2PB_ST_(cb2, h4 + tid2); sq += cb2[0]*cb2[0]+cb2[1]*cb2[1]+cb2[2]*cb2[2]+cb2[3]*cb2[3]; }} }}
        {{ float ws = kfd_hc_warp_sum(sq); if (lane == 0u) lds_sq[16u + wid] = ws; }}
        r4 = (const __attribute__((address_space(1))) kfd_hc_f32x4 *)(residual + (kfd_u64)it * r_nb2 + 3ULL * r_nb1);
        h4 = (__attribute__((address_space(1))) kfd_hc_f32x4 *)(h_dst + (kfd_u64)it * d_nb2 + 3ULL * d_nb1);
        sq = 0.0f;
        {{ __amdgpu_buffer_rsrc_t rr = kfd_hc_rsrc(r4, nb_row);
           if (ok1) {{ ca3 = xa * pv3 + K2PB_LD_(rr, r4, tid);  K2PB_ST_(ca3, h4 + tid);  sq += ca3[0]*ca3[0]+ca3[1]*ca3[1]+ca3[2]*ca3[2]+ca3[3]*ca3[3]; }}
           if (ok2) {{ cb3 = xb * pv3 + K2PB_LD_(rr, r4, tid2); K2PB_ST_(cb3, h4 + tid2); sq += cb3[0]*cb3[0]+cb3[1]*cb3[1]+cb3[2]*cb3[2]+cb3[3]*cb3[3]; }} }}
        {{ float ws = kfd_hc_warp_sum(sq); if (lane == 0u) lds_sq[24u + wid] = ws; }}
        // ONE SINGLE BARRIER FOR ALL 4 FP32 STREAMS!
        KFD_LDS_BARRIER();
        float inv0 = kfd_hc_rsqrt(kfd_hc_lds8_sum(lds_sq +  0u) * inv_n + eps);
        float inv1 = kfd_hc_rsqrt(kfd_hc_lds8_sum(lds_sq +  8u) * inv_n + eps);
        float inv2 = kfd_hc_rsqrt(kfd_hc_lds8_sum(lds_sq + 16u) * inv_n + eps);
        float inv3 = kfd_hc_rsqrt(kfd_hc_lds8_sum(lds_sq + 24u) * inv_n + eps);
        #define K2PB_EMIT_(S_, CA_, CB_, WA_, WB_, INV_) do {{ \\
            kfd_hc_f32x4 na_ = (CA_) * ((WA_) * (INV_)); \\
            kfd_hc_f32x4 nb_ = (CB_) * ((WB_) * (INV_)); \\
            if (norm_dst) {{ \\
                __attribute__((address_space(1))) kfd_hc_f32x4 * nd4_ = (__attribute__((address_space(1))) kfd_hc_f32x4 *)(norm_dst + (kfd_u64)it * n_nb2 + (kfd_u64)(S_) * n_nb1); \\
                if (ok1) K2PB_ST_(na_, nd4_ + tid); \\
                if (ok2) K2PB_ST_(nb_, nd4_ + tid2); \\
            }} \\
            if (pad_row) {{ \\
                __attribute__((address_space(1))) kfd_hc_u32x2 * bp_ = (__attribute__((address_space(1))) kfd_hc_u32x2 *)(pad_row + (kfd_u64)((S_) * n_embd) * 2u); \\
                if (ok1) K2PB_STP_(((kfd_hc_u32x2){{kfd_hc_pk_f16(na_[0], na_[1]), kfd_hc_pk_f16(na_[2], na_[3])}}), bp_ + tid); \\
                if (ok2) K2PB_STP_(((kfd_hc_u32x2){{kfd_hc_pk_f16(nb_[0], nb_[1]), kfd_hc_pk_f16(nb_[2], nb_[3])}}), bp_ + tid2); \\
            }} \\
        }} while (0)
        K2PB_EMIT_(0u, ca0, cb0, wa0, wb0, inv0);
        K2PB_EMIT_(1u, ca1, cb1, wa1, wb1, inv1);
        K2PB_EMIT_(2u, ca2, cb2, wa2, wb2, inv2);
        K2PB_EMIT_(3u, ca3, cb3, wa3, wb3, inv3);
        #undef K2PB_EMIT_
        if (pad_row && n_out > 4u * n_embd) {{
            for (kfd_u32 k0 = 4u * n_embd + tid * 4u; k0 < n_out; k0 += 1024u) {{
                if (k0 + 4u <= n_out) {{
                    K2PB_STP_(((kfd_hc_u32x2){{0u, 0u}}), (__attribute__((address_space(1))) kfd_hc_u32x2 *)(pad_row + (kfd_u64)k0 * 2u));
                }} else {{
                    for (kfd_u32 kk = k0; kk < n_out; ++kk) {{
                        *(__attribute__((address_space(1))) kfd_u16 *)(pad_row + (kfd_u64)kk * 2u) = 0u;
                    }}
                }}
            }}
        }}
    }}
    #undef K2PB_STP_
    #undef K2PB_ST_
    #undef K2PB_LD_
}}
"""
