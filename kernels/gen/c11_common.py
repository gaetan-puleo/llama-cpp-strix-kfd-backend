"""Shared lossless C11 entropy-coded BF16 decode helpers (single source of truth).

Supports runtime cache-policy control on the BF16 weight stream via `slc`:
  0 = plain cached (L0/GL1/L2/MALL, aux=0)
  1 = DLC (MALL no-allocate, aux=4; matches zip3c/mv.py streaming default)
  2 = SLC (L2 streaming, aux=2)
  3 = SLC|DLC (L2+MALL streaming, aux=6)
Table and input-x loads stay plain cached (aux=0). Uses raw_buffer_load
with explicit constant aux immediates so LLVM cannot fold away the hint.
"""

from __future__ import annotations

C11_HELPERS_SRC = r"""
typedef u32x4 c11_u32x4_a4 __attribute__((aligned(4)));
typedef u32x2 c11_u32x2_a4 __attribute__((aligned(4)));
typedef int c11_i32x2 __attribute__((ext_vector_type(2)));
typedef int c11_i32x4 __attribute__((ext_vector_type(4)));
typedef u32 c11_u32x16 __attribute__((ext_vector_type(16)));
typedef f16 f16x2_c11 __attribute__((ext_vector_type(2)));

static inline __amdgpu_buffer_rsrc_t c11_buf_rsrc_(
    const __attribute__((address_space(1))) u32 * p, u32 nbytes) {
    return __builtin_amdgcn_make_buffer_rsrc(
        (__attribute__((address_space(1))) void *)(u64)p, (short)0, (int)nbytes, 0x31004000u);
}
#define C11_DEF_RBLD_(SFX_, AUX_) \
static inline u32 c11_ld_b32_##SFX_##_(__amdgpu_buffer_rsrc_t r, u32 off) { \
    return (u32)__builtin_amdgcn_raw_buffer_load_b32(r, (int)off, 0, (AUX_)); \
} \
static inline u32x2 c11_ld_b64_##SFX_##_(__amdgpu_buffer_rsrc_t r, u32 off) { \
    union { c11_i32x2 iv; u32x2 uv; } u; \
    u.iv = __builtin_amdgcn_raw_buffer_load_b64(r, (int)off, 0, (AUX_)); \
    return u.uv; \
} \
static inline u32x4 c11_ld_b128_##SFX_##_(__amdgpu_buffer_rsrc_t r, u32 off) { \
    union { c11_i32x4 iv; u32x4 uv; } u; \
    u.iv = __builtin_amdgcn_raw_buffer_load_b128(r, (int)off, 0, (AUX_)); \
    return u.uv; \
}
C11_DEF_RBLD_(ca,  0)
C11_DEF_RBLD_(slc, 2)
C11_DEF_RBLD_(dlc, 4)
C11_DEF_RBLD_(sd,  6)
#undef C11_DEF_RBLD_

static inline u32 c11_entry_(__attribute__((address_space(3))) const u32 * table, u32 window) {
    return *(__attribute__((address_space(3))) const u32 *)(
        (__attribute__((address_space(3))) const u8 *)table + (window & 0xffcu));
}
static inline void c11_adv_(u32 w[10], u32 * at, u32 bits) {
    u32 na = *at + bits;
    u32 nx = (na > 31u) ? 1u : 0u;
    /* Prevent LLVM SROA from folding (nx ? w[i+1] : w[i]) into a 10-way v_cmp_eq switch! */
    __asm__("" : "+v"(nx));
    w[0] = nx ? w[1] : w[0];
    w[1] = nx ? w[2] : w[1];
    w[2] = nx ? w[3] : w[2];
    w[3] = nx ? w[4] : w[3];
    w[4] = nx ? w[5] : w[4];
    w[5] = nx ? w[6] : w[5];
    w[6] = nx ? w[7] : w[6];
    w[7] = nx ? w[8] : w[7];
    w[8] = nx ? w[9] : w[8];
    *at = na & 31u;
}
static inline u32 c11_any_pair_(u32 w[10], u32 * at, __attribute__((address_space(3))) const u32 * table) {
    u32 e = c11_entry_(table, __builtin_amdgcn_alignbit(w[1], w[0], *at));
    c11_adv_(w, at, e & 31u);
    if (e >> 31) {
        u32 raw = __builtin_amdgcn_alignbit(w[1], w[0], *at) >> 2;
        c11_adv_(w, at, 10u);
        e = ((raw & 31u) << 16) | (((raw >> 5) & 31u) << 24);
    }
    return e & 0x1f1f0000u;
}
static inline void c11_join_(u32 e0, u32 e1, u32 codes, u32 * o_lo, u32 * o_hi) {
    u32 lo = __builtin_amdgcn_perm(e0, codes, 0x07010600u);
    u32 hi = __builtin_amdgcn_perm(e1, codes, 0x07030602u);
    *o_lo = (lo << 2) + ((lo & 0x10001u) * 0x7ffcu);
    *o_hi = (hi << 2) + ((hi & 0x10001u) * 0x7ffcu);
}
static inline float c11_fma4_(float a, u32 wlo, u32 whi, f32x4 x) {
    f16x2_c11 hlo = __builtin_bit_cast(f16x2_c11, wlo);
    f16x2_c11 hhi = __builtin_bit_cast(f16x2_c11, whi);
    a = __builtin_fmaf((float)hlo[0], x[0], a);
    a = __builtin_fmaf((float)hlo[1], x[1], a);
    a = __builtin_fmaf((float)hhi[0], x[2], a);
    a = __builtin_fmaf((float)hhi[1], x[3], a);
    __asm__ volatile("" : "+v"(a));
    return a;
}
static inline float c11_fma4f_(float a, float w0, float w1, float w2, float w3, f32x4 x) {
    a = __builtin_fmaf(w0, x[0], a);
    a = __builtin_fmaf(w1, x[1], a);
    a = __builtin_fmaf(w2, x[2], a);
    a = __builtin_fmaf(w3, x[3], a);
    __asm__ volatile("" : "+v"(a));
    return a;
}
static inline u32 c11_sum_below_(u32 v, u32 lane) {
    u32 s = v;
    s += (u32)__builtin_amdgcn_update_dpp(0, (int)s, 0x111, 0xF, 0xF, true);
    s += (u32)__builtin_amdgcn_update_dpp(0, (int)s, 0x112, 0xF, 0xF, true);
    s += (u32)__builtin_amdgcn_update_dpp(0, (int)s, 0x114, 0xF, 0xF, true);
    s += (u32)__builtin_amdgcn_update_dpp(0, (int)s, 0x118, 0xF, 0xF, true);
    u32 half = (u32)__builtin_amdgcn_permlanex16(0, (int)s, 0xffffffffu, 0xffffffffu, true, false);
    if (lane >= 16u) s += half;
    return s - v;
}
static inline void c11_load_streams_r_(__amdgpu_buffer_rsrc_t r_data,
                                       u32 ha, u32 hb, u32 lens, u32 min_len, u32 lane,
                                       u32 wa[10], u32 wb[10], u32 * ata, u32 * atb,
                                       float * sca, float * scb, u32 slc) {
    u32 begin = c11_sum_below_((lens & 255u) | ((lens >> 8) << 16), lane) + min_len * 0x10001u * lane;
    *ata = begin & 31u;
    *atb = (begin >> 16) & 31u;
    u32 qa_off = ((ha & 0x3ffffffu) + ((begin & 0xffffu) >> 5)) << 2;
    u32 qb_off = ((hb & 0x3ffffffu) + (begin >> 21)) << 2;
    u32x4 a0, a1, b0, b1;
    u32x2 a2, b2;
    u32 mode = uni_u32_(slc);
    if (__builtin_expect(mode == 1u, 1)) {
        a0 = c11_ld_b128_dlc_(r_data, qa_off + 0u);
        a1 = c11_ld_b128_dlc_(r_data, qa_off + 16u);
        a2 = c11_ld_b64_dlc_(r_data, qa_off + 32u);
        b0 = c11_ld_b128_dlc_(r_data, qb_off + 0u);
        b1 = c11_ld_b128_dlc_(r_data, qb_off + 16u);
        b2 = c11_ld_b64_dlc_(r_data, qb_off + 32u);
    } else if (mode == 0u) {
        a0 = c11_ld_b128_ca_(r_data, qa_off + 0u);
        a1 = c11_ld_b128_ca_(r_data, qa_off + 16u);
        a2 = c11_ld_b64_ca_(r_data, qa_off + 32u);
        b0 = c11_ld_b128_ca_(r_data, qb_off + 0u);
        b1 = c11_ld_b128_ca_(r_data, qb_off + 16u);
        b2 = c11_ld_b64_ca_(r_data, qb_off + 32u);
    } else if (mode == 2u) {
        a0 = c11_ld_b128_slc_(r_data, qa_off + 0u);
        a1 = c11_ld_b128_slc_(r_data, qa_off + 16u);
        a2 = c11_ld_b64_slc_(r_data, qa_off + 32u);
        b0 = c11_ld_b128_slc_(r_data, qb_off + 0u);
        b1 = c11_ld_b128_slc_(r_data, qb_off + 16u);
        b2 = c11_ld_b64_slc_(r_data, qb_off + 32u);
    } else {
        a0 = c11_ld_b128_sd_(r_data, qa_off + 0u);
        a1 = c11_ld_b128_sd_(r_data, qa_off + 16u);
        a2 = c11_ld_b64_sd_(r_data, qa_off + 32u);
        b0 = c11_ld_b128_sd_(r_data, qb_off + 0u);
        b1 = c11_ld_b128_sd_(r_data, qb_off + 16u);
        b2 = c11_ld_b64_sd_(r_data, qb_off + 32u);
    }
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        wa[i] = a0[i]; wa[i + 4] = a1[i];
        wb[i] = b0[i]; wb[i + 4] = b1[i];
    }
    wa[8] = a2[0]; wa[9] = a2[1];
    wb[8] = b2[0]; wb[9] = b2[1];
    *sca = __builtin_bit_cast(float, (127u - 10u + 16u - (ha >> 26)) << 23);
    *scb = __builtin_bit_cast(float, (127u - 10u + 16u - (hb >> 26)) << 23);
}
static inline void c11_load_streams_(const __attribute__((address_space(1))) u32 * data,
                                     u32 ha, u32 hb, u32 lens, u32 min_len, u32 lane,
                                     u32 wa[10], u32 wb[10], u32 * ata, u32 * atb,
                                     float * sca, float * scb, u32 slc) {
    (void)slc;
    u32 begin = c11_sum_below_((lens & 255u) | ((lens >> 8) << 16), lane) + min_len * 0x10001u * lane;
    *ata = begin & 31u;
    *atb = (begin >> 16) & 31u;
    const __attribute__((address_space(1))) u32 * qa = data + ((ha & 0x3ffffffu) + ((begin & 0xffffu) >> 5));
    const __attribute__((address_space(1))) u32 * qb = data + ((hb & 0x3ffffffu) + (begin >> 21));
    u32x4 a0 = *(const __attribute__((address_space(1))) c11_u32x4_a4 *)(qa + 0);
    u32x4 a1 = *(const __attribute__((address_space(1))) c11_u32x4_a4 *)(qa + 4);
    u32x2 a2 = *(const __attribute__((address_space(1))) c11_u32x2_a4 *)(qa + 8);
    u32x4 b0 = *(const __attribute__((address_space(1))) c11_u32x4_a4 *)(qb + 0);
    u32x4 b1 = *(const __attribute__((address_space(1))) c11_u32x4_a4 *)(qb + 4);
    u32x2 b2 = *(const __attribute__((address_space(1))) c11_u32x2_a4 *)(qb + 8);
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        wa[i] = a0[i]; wa[i + 4] = a1[i];
        wb[i] = b0[i]; wb[i + 4] = b1[i];
    }
    wa[8] = a2[0]; wa[9] = a2[1];
    wb[8] = b2[0]; wb[9] = b2[1];
    *sca = __builtin_bit_cast(float, (127u - 10u + 16u - (ha >> 26)) << 23);
    *scb = __builtin_bit_cast(float, (127u - 10u + 16u - (hb >> 26)) << 23);
}
"""


def _emit_c11_code_arm(indent: str, fn: str, load_ca: bool, load_cb: bool) -> list[str]:
    lines = []
    if load_ca:
        lines.append(f"{indent}#pragma unroll")
        lines.append(f"{indent}for (int s = 0; s < 16; ++s) ca[s] = {fn}(r_data, c11_qoff_ + (u32)(s * 128));")
    if load_cb:
        lines.append(f"{indent}#pragma unroll")
        lines.append(f"{indent}for (int s = 0; s < 16; ++s) cb[s] = {fn}(r_data, c11_qoff_ + (u32)(s * 128 + 2048));")
    return lines


def emit_c11_load_codes(
    indent: str,
    load_ca: bool = True,
    load_cb: bool = True,
    slc_expr: str | None = None,
    use_buf: bool = False,
) -> str:
    """Emit BF16 code-word loads for row A (ca) and/or row B (cb).

    When use_buf=True, dispatches raw_buffer_load_b32 on `r_data` with runtime
    cache hint `slc_expr` (0=cached, 1=dlc/aux=4, 2=slc/aux=2, 3=slc|dlc/aux=6).
    """
    if not use_buf:
        lines = []
        if load_ca:
            lines.append(f"{indent}#pragma unroll")
            lines.append(f"{indent}for (int s = 0; s < 16; ++s) ca[s] = q[s * 32];")
        if load_cb:
            lines.append(f"{indent}#pragma unroll")
            lines.append(f"{indent}for (int s = 0; s < 16; ++s) cb[s] = q[s * 32 + 512];")
        return "\n".join(lines)
    mode_expr = f"uni_u32_({slc_expr})" if slc_expr else "0u"
    lines = [
        f"{indent}{{",
        f"{indent}    const u32 c11_qoff_ = ((ha & 0x3ffffffu) - 1024u + lane) << 2;",
        f"{indent}    const u32 c11_mode_ = {mode_expr};",
        f"{indent}    if (__builtin_expect(c11_mode_ == 1u, 1)) {{",
        *_emit_c11_code_arm(f"{indent}        ", "c11_ld_b32_dlc_", load_ca, load_cb),
        f"{indent}    }} else if (c11_mode_ == 0u) {{",
        *_emit_c11_code_arm(f"{indent}        ", "c11_ld_b32_ca_", load_ca, load_cb),
        f"{indent}    }} else if (c11_mode_ == 2u) {{",
        *_emit_c11_code_arm(f"{indent}        ", "c11_ld_b32_slc_", load_ca, load_cb),
        f"{indent}    }} else {{",
        *_emit_c11_code_arm(f"{indent}        ", "c11_ld_b32_sd_", load_ca, load_cb),
        f"{indent}    }}",
        f"{indent}}}",
    ]
    return "\n".join(lines)
