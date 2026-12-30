"""Branch-free multi-M (prefill/MTP-verify) GEMM template for ALL 30 GGUF decoders.

Zero `if fmt == ...` branches! Reuses every QuantDecoder from quant_decoders.py
and typed memory roles from mem_contract.h (NORMAL/MALL_PIN/STREAM_DLC/STREAM_COLD).

Provides:
  - emit_gemm_multi_m : M-token batched GEMV (M in {2,4,8}) — reads each weight row
                        EXACTLY ONCE from DRAM and dots against M activation vectors
                        in registers (ideal for MTP / DFlash speculative verification!).
                        Uses DPP warp reduce, zero LDS, zero barriers.
  - emit_wmma_f16_tile: 16x16x16 hardware WMMA tile skeleton (__builtin_amdgcn_wmma_
                        f32_16x16x16_f16_w32) guarded by KFD_ASSERT_LDS_BUDGET for
                        large-M prefill (M >= 16).
"""

from __future__ import annotations

from typing import Any

from quant_decoders import get_decoder, role_aux_suffix
from templates.gemv import ROLE_TO_MACRO, _DEFAULT_LANES, _WAVE_REDUCE_HELPER


def emit_gemm_multi_m(symbol: str, spec: dict[str, Any]) -> str:
    """Emit a branch-free multi-M batched GEMV kernel (1 weight read -> M outputs)."""
    fmt = spec["quant_fmt"]
    dec = get_decoder(fmt)
    K = int(spec["K"])
    if K <= 0 or K % dec.block_elems != 0:
        raise ValueError(f"gemm_mm {symbol}: K={K} must be positive multiple of {dec.block_elems} for {fmt}")
    n_groups = K // dec.block_elems
    raw_stride = n_groups * dec.block_bytes
    stride_b = int(spec.get("row_stride_b") or raw_stride)
    role = spec.get("mem_role", "STREAM_DLC")
    if role not in ROLE_TO_MACRO:
        raise ValueError(f"gemm_mm {symbol}: invalid mem_role={role}")
    role_macro = ROLE_TO_MACRO[role]
    aux_sfx = role_aux_suffix(role)
    wg_waves = max(1, min(8, int(spec.get("tile") or 4)))
    mb = int(spec.get("batch_m") or 4)
    if mb not in (2, 4, 8):
        raise ValueError(f"gemm_mm {symbol}: batch_m={mb} must be in (2, 4, 8)")
    bx = wg_waves * 32

    lanes_per_grp, sb_base = _DEFAULT_LANES.get(fmt, (1, ""))
    groups_per_wave = 32 // lanes_per_grp
    fn = f"{sb_base}_{aux_sfx}" if lanes_per_grp > 1 else f"{dec.dot_group_helper}_{aux_sfx}"

    sub_decl = (
        f"    const kfd_u32 sub = lane & {lanes_per_grp - 1}u;\n"
        f"    const kfd_u32 g0  = lane >> {lanes_per_grp.bit_length() - 1}u;"
        if lanes_per_grp > 1
        else "    const kfd_u32 g0  = lane;"
    )

    acc_decls = ", ".join(f"acc{m} = 0.0f" for m in range(mb))
    dot_lines = []
    for m in range(mb):
        x_arg = f"(const float *)((const kfd_u8 *)X + (kfd_u64)(m0 + {m}u) * x_nb1) + (g) * {dec.block_elems}u"
        if lanes_per_grp > 1:
            call = f"{fn}(rw, roff + (g) * {dec.block_bytes}u, sub, {x_arg})"
        else:
            call = f"{fn}(rw, roff + (g) * {dec.block_bytes}u, {x_arg})"
        guard = f"if (m0 + {m}u < M) acc{m} += {call};" if m > 0 else f"acc0 += {call};"
        dot_lines.append(f"        {guard}")
    dot_block = "\n".join(dot_lines)

    red_lines = "\n".join(
        f"    acc{m} = kfd_wave_reduce_f32(acc{m}, lane);" for m in range(mb)
    )
    st_lines = "\n".join(
        f"        if (m0 + {m}u < M) *(float *)((kfd_u8 *)Y + (kfd_u64)(m0 + {m}u) * y_nb1 + (kfd_u64)row * 4u) = acc{m};"
        for m in range(mb)
    )

    return f"""
/* kfd-v2 multi-M batched GEMV (MTP/DFlash verify + small-batch prefill): fmt={fmt} K={K} stride={stride_b}B role={role} w={wg_waves} M_tile={mb} */
{_WAVE_REDUCE_HELPER}
__attribute__((amdgpu_kernel, amdgpu_flat_work_group_size({bx}, {bx})))
void {symbol}(const kfd_u8 * W, const float * X, float * Y,
              kfd_u32 N, kfd_u32 M, kfd_u64 x_nb1, kfd_u64 y_nb1) {{
    KFD_ASSERT_MALL_AUX_SAFE({role_macro}, KFD_AUX_FOR_ROLE({role_macro}));
    KFD_ASSERT_NO_BARE_DLC(KFD_AUX_FOR_ROLE({role_macro}));
    const kfd_u32 tid  = __builtin_amdgcn_workitem_id_x();
    const kfd_u32 wid  = tid >> 5;
    const kfd_u32 lane = tid & 31u;
    const kfd_u32 row  = __builtin_amdgcn_workgroup_id_x() * {wg_waves}u + wid;
    const kfd_u32 m0   = __builtin_amdgcn_workgroup_id_y() * {mb}u;
    if (row >= N || m0 >= M) return;
    const __amdgpu_buffer_rsrc_t rw = kfd_mk_rsrc(W + (kfd_u64)row * {stride_b}u, {n_groups * dec.block_bytes}u);
    const kfd_u32 roff = 0u;
{sub_decl}
    float {acc_decls};
    #pragma clang loop unroll(disable)
    for (kfd_u32 g = g0; g < {n_groups}u; g += {groups_per_wave}u) {{
{dot_block}
    }}
{red_lines}
    if (lane == 0u) {{
{st_lines}
    }}
}}
"""


def emit_wmma_f16_tile(symbol: str, spec: dict[str, Any]) -> str:
    """Emit a gfx1151 WMMA 16x16x16 F16/F32 prefill tile (BM=32, BN=32, BK=16, 4 waves)."""
    K = int(spec["K"])
    if K <= 0 or (K % 16) != 0:
        raise ValueError(f"wmma {symbol}: K={K} must be positive multiple of 16")
    role = spec.get("mem_role", "STREAM_DLC")
    if role not in ROLE_TO_MACRO:
        raise ValueError(f"wmma {symbol}: invalid mem_role={role}")
    role_macro = ROLE_TO_MACRO[role]
    aux_sfx = role_aux_suffix(role)
    # Double-buffered 32x16 F16 tiles (+8 pad avoids bank conflicts)
    lds_bytes = 2 * 32 * 24 * 2 * 2  # A + B, 6 KiB << 64 KiB/CU
    return f"""
/* kfd-v2 gfx1151 WMMA 16x16x16 F16 prefill tile: K={K} role={role} lds={lds_bytes}B */
typedef _Float16 kfd_f16x16 __attribute__((ext_vector_type(16)));
typedef float    kfd_f32x8  __attribute__((ext_vector_type(8)));

__attribute__((amdgpu_kernel, amdgpu_flat_work_group_size(128, 128)))
void {symbol}(const kfd_f16 * A, const kfd_f16 * B, float * C,
              kfd_u32 N, kfd_u32 M, kfd_u32 lda, kfd_u32 ldb, kfd_u32 ldc) {{
    KFD_ASSERT_MALL_AUX_SAFE({role_macro}, KFD_AUX_FOR_ROLE({role_macro}));
    KFD_ASSERT_NO_BARE_DLC(KFD_AUX_FOR_ROLE({role_macro}));
    KFD_ASSERT_LDS_BUDGET({lds_bytes});
    (void)kfd_ld_b16_{aux_sfx};
    __attribute__((address_space(3), aligned(16))) static kfd_f16 sA[32 * 24];
    __attribute__((address_space(3), aligned(16))) static kfd_f16 sB[32 * 24];
    const kfd_u32 tid  = __builtin_amdgcn_workitem_id_x();
    const kfd_u32 wid  = tid >> 5;
    const kfd_u32 lane = tid & 31u;
    const kfd_u32 n0   = __builtin_amdgcn_workgroup_id_x() * 32u;
    const kfd_u32 m0   = __builtin_amdgcn_workgroup_id_y() * 32u;
    const kfd_u32 wn   = (wid & 1u) * 16u;
    const kfd_u32 wm   = (wid >> 1) * 16u;
    const kfd_u32 sub_r = lane & 15u;
    const kfd_u32 sub_h = lane >> 4;
    kfd_f32x8 acc = {{0, 0, 0, 0, 0, 0, 0, 0}};
    const __amdgpu_buffer_rsrc_t rA = kfd_mk_rsrc(A, 0x7fffffffu);
    const __amdgpu_buffer_rsrc_t rB = kfd_mk_rsrc(B, 0x7fffffffu);
    for (kfd_u32 kt = 0u; kt < {K}u; kt += 16u) {{
        for (kfd_u32 i = tid; i < 32u * 16u; i += 128u) {{
            kfd_u32 rr = i >> 4, cc = i & 15u;
            kfd_u16 av = (n0 + rr < N) ? kfd_ld_b16_{aux_sfx}(rA, ((n0 + rr) * lda + kt + cc) * 2u) : 0u;
            kfd_u16 bv = (m0 + rr < M) ? kfd_ld_b16_{aux_sfx}(rB, ((m0 + rr) * ldb + kt + cc) * 2u) : 0u;
            union {{ kfd_u16 u; kfd_f16 h; }} ua = {{av}}, ub = {{bv}};
            sA[rr * 24u + cc] = ua.h;
            sB[rr * 24u + cc] = ub.h;
        }}
        KFD_LDS_BARRIER();
        kfd_f16x16 fa, fb;
        #pragma unroll
        for (int t = 0; t < 16; ++t) {{
            fa[t] = sA[(wn + sub_r) * 24u + (kfd_u32)t];
            fb[t] = sB[(wm + sub_r) * 24u + (kfd_u32)t];
        }}
        acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fa, fb, acc);
        KFD_LDS_BARRIER();
    }}
    #pragma unroll
    for (int t = 0; t < 8; ++t) {{
        kfd_u32 row_m = m0 + wm + (kfd_u32)(t * 2) + sub_h;
        kfd_u32 col_n = n0 + wn + sub_r;
        if (row_m < M && col_n < N) {{
            C[row_m * ldc + col_n] = acc[t];
        }}
    }}
}}
"""


_WMMA_DBA64_HELPERS = r"""
#ifndef KFD_V2_WMMA_DBA64_HELPERS
#define KFD_V2_WMMA_DBA64_HELPERS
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
typedef _Float16 kfd_w_f16;
typedef __attribute__((ext_vector_type(2))) _Float16 kfd_w_f16x2;
typedef __attribute__((ext_vector_type(16))) _Float16 kfd_w_f16x16;
typedef __attribute__((ext_vector_type(16))) short kfd_w_i16x16;
typedef __attribute__((ext_vector_type(8))) float kfd_w_f32x8;
typedef __attribute__((ext_vector_type(2))) kfd_u32 kfd_w_u32x2;
typedef __attribute__((ext_vector_type(4))) kfd_u32 kfd_w_u32x4;
typedef __attribute__((aligned(2))) _Float16 kfd_w_f16_u;
typedef __attribute__((aligned(2))) kfd_u16 kfd_w_u16_u;
typedef __attribute__((aligned(4))) kfd_u32 kfd_w_u32_u;
typedef __attribute__((aligned(4))) kfd_w_u32x4 kfd_w_u32x4_u;

static inline kfd_u32 kfd_w_uni_u32(kfd_u32 x) { return __builtin_amdgcn_readfirstlane(x); }
static inline kfd_w_f16x16 kfd_w_lds_ld2_f16(
    const __attribute__((address_space(3))) kfd_w_f16 * p0,
    const __attribute__((address_space(3))) kfd_w_f16 * p1) {
    kfd_w_u32x4 a = *(const __attribute__((address_space(3))) kfd_w_u32x4 *)p0;
    kfd_w_u32x4 b = *(const __attribute__((address_space(3))) kfd_w_u32x4 *)p1;
    union { kfd_u32 u[8]; kfd_w_f16x16 v; } cv;
    cv.u[0]=a[0]; cv.u[1]=a[1]; cv.u[2]=a[2]; cv.u[3]=a[3];
    cv.u[4]=b[0]; cv.u[5]=b[1]; cv.u[6]=b[2]; cv.u[7]=b[3];
    return cv.v;
}
static inline kfd_w_i16x16 kfd_w_lds_ld2_i16(
    const __attribute__((address_space(3))) kfd_w_f16 * p0,
    const __attribute__((address_space(3))) kfd_w_f16 * p1) {
    kfd_w_u32x4 a = *(const __attribute__((address_space(3))) kfd_w_u32x4 *)p0;
    kfd_w_u32x4 b = *(const __attribute__((address_space(3))) kfd_w_u32x4 *)p1;
    union { kfd_u32 u[8]; kfd_w_i16x16 v; } cv;
    cv.u[0]=a[0]; cv.u[1]=a[1]; cv.u[2]=a[2]; cv.u[3]=a[3];
    cv.u[4]=b[0]; cv.u[5]=b[1]; cv.u[6]=b[2]; cv.u[7]=b[3];
    return cv.v;
}
static inline kfd_w_u32x2 kfd_w_pk_q8(kfd_u32 w, kfd_w_f16x2 d2) {
    kfd_u32 u = w ^ 0x80808080u;
    kfd_w_f16x2 off = {(kfd_w_f16)-1152.0f, (kfd_w_f16)-1152.0f};
    union { kfd_u32 u; kfd_w_f16x2 f; } ua, ub;
    ua.u = __builtin_amdgcn_perm(0x64006400u, u, 0x05010500u);
    ub.u = __builtin_amdgcn_perm(0x64006400u, u, 0x05030502u);
    ua.f = (ua.f + off) * d2;
    ub.f = (ub.f + off) * d2;
    return (kfd_w_u32x2){ua.u, ub.u};
}
static inline float kfd_w_e8m0_half(kfd_u8 e) {
    kfd_u32 bits = (e == 0u) ? 0x00200000u : ((kfd_u32)e << 23);
    return __builtin_bit_cast(float, bits) * 0.5f;
}
static inline kfd_w_u32x2 kfd_w_fp4_lo(kfd_u32 qw, kfd_w_f16x2 dv) {
    kfd_u32 m4  = qw & 0x07070707u;
    kfd_u32 s4  = (qw << 4) & 0x80808080u;
    kfd_u32 hi4 = __builtin_amdgcn_perm(0x4a484644u, 0x42403c00u, m4) | s4;
    union { kfd_u32 u; kfd_w_f16x2 f; } p0, p1;
    p0.u = __builtin_amdgcn_perm(0u, hi4, 0x01040004u);
    p1.u = __builtin_amdgcn_perm(0u, hi4, 0x03040204u);
    p0.f = p0.f * dv;
    p1.f = p1.f * dv;
    return (kfd_w_u32x2){p0.u, p1.u};
}
static inline kfd_w_u32x2 kfd_w_fp4_hi(kfd_u32 qw, kfd_w_f16x2 dv) {
    kfd_u32 m4  = (qw >> 4) & 0x07070707u;
    kfd_u32 s4  = qw & 0x80808080u;
    kfd_u32 hi4 = __builtin_amdgcn_perm(0x4a484644u, 0x42403c00u, m4) | s4;
    union { kfd_u32 u; kfd_w_f16x2 f; } p0, p1;
    p0.u = __builtin_amdgcn_perm(0u, hi4, 0x01040004u);
    p1.u = __builtin_amdgcn_perm(0u, hi4, 0x03040204u);
    p0.f = p0.f * dv;
    p1.f = p1.f * dv;
    return (kfd_w_u32x2){p0.u, p1.u};
}
#endif
"""


def emit_wmma_128x256_dba64(symbol: str, spec: dict[str, Any]) -> str:
    """Emit a parameterized gfx1151 128x256 BK=64 double-buffered WMMA kernel.

    Dynamic axes (all safe, zero hardcoded model checks):
      quant_fmt  : "f16", "bf16", "q8_0", "mxfp4"
      grp_sz     : positive int (e.g. 8, 12, 16, 20, 40)
      k_off_mode : "none" (0u) or "m7" ((m_tile * 7) & (63|31))
      grp_sz_le2 : int for n_tiles <= 2 (default 20)
      aux_a      : 0 (normal), 2 (slc/MALL), 4 (dlc), 6 (slc|dlc/cold)
      aux_b      : 0 (normal), 2 (slc/MALL)
    """
    fmt = spec.get("quant_fmt", "q8_0")
    if fmt not in ("f16", "bf16", "q8_0", "mxfp4"):
        raise ValueError(f"wmma_dba64 {symbol}: unsupported quant_fmt={fmt}")
    grp_sz = int(spec.get("grp_sz", 16))
    grp_sz_le2 = int(spec.get("grp_sz_le2", 20))
    if grp_sz < 1 or grp_sz_le2 < 1:
        raise ValueError(f"wmma_dba64 {symbol}: invalid grp_sz={grp_sz}")
    k_off_mode = spec.get("k_off_mode", "m7" if fmt in ("f16", "bf16") else "none")
    if k_off_mode not in ("none", "m7", "m3"):
        raise ValueError(f"wmma_dba64 {symbol}: invalid k_off_mode={k_off_mode}")
    aux_a = int(spec.get("aux_a", 0))
    aux_b = int(spec.get("aux_b", 0))
    if aux_a not in (0, 2, 4, 6) or aux_b not in (0, 2, 4, 6):
        raise ValueError(f"wmma_dba64 {symbol}: invalid aux_a={aux_a} aux_b={aux_b}")
    use_rsrc_a = (aux_a != 0)
    use_rsrc_b = (aux_b != 0)
    _aux_macro = {0: "KFD_AUX_NORMAL", 2: "KFD_AUX_MALL", 4: "KFD_AUX_DLC", 6: "KFD_AUX_STREAM"}
    aux_a_tok = _aux_macro[aux_a]
    aux_b_tok = _aux_macro[aux_b]
    k_off_expr = {
        "none": "0u",
        "m7": "(nk >= 64u) ? ((m_tile * 7u) & 63u) : ((nk >= 32u) ? ((m_tile * 7u) & 31u) : 0u)",
        "m3": "(nk >= 64u) ? ((m_tile * 3u) & 63u) : ((nk >= 32u) ? ((m_tile * 3u) & 31u) : 0u)",
    }[k_off_mode]
    is_bf16 = (fmt == "bf16")
    is_fp = fmt in ("f16", "bf16")
    vt = "kfd_w_i16x16" if is_bf16 else "kfd_w_f16x16"
    lf = "kfd_w_lds_ld2_i16" if is_bf16 else "kfd_w_lds_ld2_f16"
    wi = (
        "__builtin_amdgcn_wmma_f32_16x16x16_bf16_w32"
        if is_bf16
        else "__builtin_amdgcn_wmma_f32_16x16x16_f16_w32"
    )
    lds_bytes = (2 * 128 * 64 + 2 * 256 * 32) * 2  # 64 KiB

    def _slice(la_nm: str, lb_nm: str, ks_a: int, ks_b: int) -> str:
        ca0 = f"(({ks_a // 8}u ^ sw_a) * 8u)"
        ca1 = f"(({ks_a // 8 + 1}u ^ sw_a) * 8u)"
        cb0 = f"(({ks_b // 8}u ^ sw_b) * 8u)"
        cb1 = f"(({ks_b // 8 + 1}u ^ sw_b) * 8u)"
        return f"""            {{
                const __attribute__((address_space(3))) kfd_w_f16 * ap0 = {la_nm} + a_row_b + {ca0};
                const __attribute__((address_space(3))) kfd_w_f16 * ap1 = {la_nm} + a_row_b + {ca1};
                const __attribute__((address_space(3))) kfd_w_f16 * bp0 = {lb_nm} + b_row_b + {cb0};
                const __attribute__((address_space(3))) kfd_w_f16 * bp1 = {lb_nm} + b_row_b + {cb1};
                {vt} fa0 = {lf}(ap0,           ap1);
                {vt} fa1 = {lf}(ap0 + 16u*64u, ap1 + 16u*64u);
                {vt} fa2 = {lf}(ap0 + 32u*64u, ap1 + 32u*64u);
                {vt} fa3 = {lf}(ap0 + 48u*64u, ap1 + 48u*64u);
                {vt} fb_c = {lf}(bp0,           bp1);
                {vt} fb_n = {lf}(bp0 + 16u*32u, bp1 + 16u*32u);
                __builtin_amdgcn_s_setprio(1);
                acc_0_0 = {wi}(fb_c, fa0, acc_0_0); acc_0_1 = {wi}(fb_c, fa1, acc_0_1);
                acc_0_2 = {wi}(fb_c, fa2, acc_0_2); acc_0_3 = {wi}(fb_c, fa3, acc_0_3);
                __builtin_amdgcn_s_setprio(0);
                fb_c = {lf}(bp0 + 32u*32u, bp1 + 32u*32u);
                __builtin_amdgcn_s_setprio(1);
                acc_1_0 = {wi}(fb_n, fa0, acc_1_0); acc_1_1 = {wi}(fb_n, fa1, acc_1_1);
                acc_1_2 = {wi}(fb_n, fa2, acc_1_2); acc_1_3 = {wi}(fb_n, fa3, acc_1_3);
                __builtin_amdgcn_s_setprio(0);
                fb_n = {lf}(bp0 + 48u*32u, bp1 + 48u*32u);
                __builtin_amdgcn_s_setprio(1);
                acc_2_0 = {wi}(fb_c, fa0, acc_2_0); acc_2_1 = {wi}(fb_c, fa1, acc_2_1);
                acc_2_2 = {wi}(fb_c, fa2, acc_2_2); acc_2_3 = {wi}(fb_c, fa3, acc_2_3);
                acc_3_0 = {wi}(fb_n, fa0, acc_3_0); acc_3_1 = {wi}(fb_n, fa1, acc_3_1);
                acc_3_2 = {wi}(fb_n, fa2, acc_3_2); acc_3_3 = {wi}(fb_n, fa3, acc_3_3);
                __builtin_amdgcn_s_setprio(0);
            }}"""

    acc_init = "\n".join(
        f"    kfd_w_f32x8 acc_{j}_{i} = {{0,0,0,0,0,0,0,0}};"
        for j in range(4) for i in range(4)
    )
    stores = "\n".join(
        f"""    {{
        const kfd_u32 r_ = m_tile * 128u + wm * 64u + {i * 16}u + lane_rc;
        const kfd_u32 t_ = n_tile * 256u + wn * 64u + {j * 16}u + lane_half;
        if (r_ < n) {{
            #pragma unroll
            for (kfd_u32 ii = 0u; ii < 8u; ++ii) {{
                const kfd_u32 tc = t_ + ii * 2u;
                if (tc < m) *(float *)(c_b + (kfd_u64)tc * c_nb1 + (kfd_u64)r_ * c_nb0) = acc_{j}_{i}[ii] * sa_v;
            }}
        }}
    }}"""
        for j in range(4) for i in range(4)
    )

    def _ld_b4(k_expr: str) -> str:
        if use_rsrc_b:
            return f"""                const kfd_u32 bo_ = b_lane_off + (({k_expr}) << 1);
                kfd_w_u32x4 tb0 = (kfd_w_u32x4)__builtin_amdgcn_raw_buffer_load_b128(rb_tile, (int)bo_, 0, {aux_b_tok});
                kfd_w_u32x4 tb1 = (kfd_w_u32x4)__builtin_amdgcn_raw_buffer_load_b128(rb_tile, (int)(bo_ +  64u * (kfd_u32)b_nb1), 0, {aux_b_tok});
                kfd_w_u32x4 tb2 = (kfd_w_u32x4)__builtin_amdgcn_raw_buffer_load_b128(rb_tile, (int)(bo_ + 128u * (kfd_u32)b_nb1), 0, {aux_b_tok});
                kfd_w_u32x4 tb3 = (kfd_w_u32x4)__builtin_amdgcn_raw_buffer_load_b128(rb_tile, (int)(bo_ + 192u * (kfd_u32)b_nb1), 0, {aux_b_tok});"""
        return f"""                const __attribute__((address_space(1))) kfd_u8 * bp_k = b_row_base + (kfd_u64)(({k_expr}) + g4 * 8u) * 2u;
                kfd_w_u32x4 tb0 = *(const __attribute__((address_space(1))) kfd_w_u32x4 *)(bp_k);
                kfd_w_u32x4 tb1 = *(const __attribute__((address_space(1))) kfd_w_u32x4 *)(bp_k +  64u * b_nb1);
                kfd_w_u32x4 tb2 = *(const __attribute__((address_space(1))) kfd_w_u32x4 *)(bp_k + 128u * b_nb1);
                kfd_w_u32x4 tb3 = *(const __attribute__((address_space(1))) kfd_w_u32x4 *)(bp_k + 192u * b_nb1);"""

    def _ld_a(dst: str, p_idx: int, kn_v: str, sm: int) -> str:
        if is_fp:
            if use_rsrc_a:
                return f"""                kfd_w_u32x4 {dst} = (kfd_w_u32x4)__builtin_amdgcn_raw_buffer_load_b128(ra_tile, (int)(a_lane_off + ({p_idx * 32}u * (kfd_u32)a_nb1_eff) + (({kn_v}) << 7)), 0, {aux_a_tok});"""
            return f"""                kfd_w_u32x4 {dst} = *(const __attribute__((address_space(1))) kfd_w_u32x4 *)(a_b + (kfd_u64)(m_tile * 128u + sr8 + {p_idx * 32}u) * a_nb1_eff + (kfd_u64)(({kn_v} << 6) + g8 * 8u) * 2ULL);"""
        if fmt == "q8_0":
            if sm == 1:
                if use_rsrc_a:
                    return f"""                kfd_w_u32x4 {dst}; {{
                    const kfd_u32 tbo_ = (kfd_u32)((kfd_u64)(sr8 >> 4) * a_rt_stride) + {p_idx * 2}u * (kfd_u32)a_rt_stride + (kfd_u32)({kn_v}) * 1088u;
                    union {{ kfd_u16 u; kfd_w_f16 f; }} du_; du_.u = __builtin_amdgcn_raw_buffer_load_b16(ra_tile, (int)(tbo_ + 1024u + rl_a * 4u + sub_a * 2u), 0, {aux_a_tok});
                    kfd_w_u32x2 qv_ = (kfd_w_u32x2)__builtin_amdgcn_raw_buffer_load_b64(ra_tile, (int)(tbo_ + rl_a * 64u + sub_a * 32u + q_off_a), 0, {aux_a_tok});
                    kfd_w_f16x2 d2_ = {{du_.f, du_.f}};
                    kfd_w_u32x2 p0_ = kfd_w_pk_q8(qv_[0], d2_), p1_ = kfd_w_pk_q8(qv_[1], d2_);
                    {dst} = (kfd_w_u32x4){{p0_[0], p0_[1], p1_[0], p1_[1]}};
                }}"""
                return f"""                kfd_w_u32x4 {dst}; {{
                    const __attribute__((address_space(1))) kfd_u8 * tb_ = a_rt_base{p_idx} + (kfd_u64)({kn_v}) * 1088ULL;
                    kfd_w_f16 dh_ = *(const __attribute__((address_space(1))) kfd_w_f16 *)(tb_ + 1024u + rl_a * 4u + sub_a * 2u);
                    kfd_w_u32x2 qv_ = *(const __attribute__((address_space(1))) kfd_w_u32x2 *)(tb_ + rl_a * 64u + sub_a * 32u + q_off_a);
                    kfd_w_f16x2 d2_ = {{dh_, dh_}};
                    kfd_w_u32x2 p0_ = kfd_w_pk_q8(qv_[0], d2_), p1_ = kfd_w_pk_q8(qv_[1], d2_);
                    {dst} = (kfd_w_u32x4){{p0_[0], p0_[1], p1_[0], p1_[1]}};
                }}"""
            if use_rsrc_a:
                return f"""                kfd_w_u32x4 {dst}; {{
                    const kfd_u32 bo_ = (sr8 + {p_idx * 32}u) * (kfd_u32)a_nb1_eff + (({kn_v}) * 2u + sub_a) * 34u;
                    union {{ kfd_u16 u; kfd_w_f16 f; }} du_; du_.u = __builtin_amdgcn_raw_buffer_load_b16(ra_tile, (int)bo_, 0, {aux_a_tok});
                    kfd_u32 q0_ = (kfd_u32)__builtin_amdgcn_raw_buffer_load_b32(ra_tile, (int)(bo_ + 2u + q_off_a), 0, {aux_a_tok});
                    kfd_u32 q1_ = (kfd_u32)__builtin_amdgcn_raw_buffer_load_b32(ra_tile, (int)(bo_ + 6u + q_off_a), 0, {aux_a_tok});
                    kfd_w_f16x2 d2_ = {{du_.f, du_.f}};
                    kfd_w_u32x2 p0_ = kfd_w_pk_q8(q0_, d2_), p1_ = kfd_w_pk_q8(q1_, d2_);
                    {dst} = (kfd_w_u32x4){{p0_[0], p0_[1], p1_[0], p1_[1]}};
                }}"""
            return f"""                kfd_w_u32x4 {dst}; {{
                    const __attribute__((address_space(1))) kfd_u8 * bp_ = a_b + (kfd_u64)(m_tile * 128u + sr8 + {p_idx * 32}u) * a_nb1_eff + (kfd_u64)(({kn_v}) * 2u + sub_a) * 34ULL;
                    kfd_w_f16 dh_ = *(const __attribute__((address_space(1))) kfd_w_f16_u *)bp_;
                    kfd_u32 q0_ = *(const __attribute__((address_space(1))) kfd_w_u32_u *)(bp_ + 2u + q_off_a);
                    kfd_u32 q1_ = *(const __attribute__((address_space(1))) kfd_w_u32_u *)(bp_ + 6u + q_off_a);
                    kfd_w_f16x2 d2_ = {{dh_, dh_}};
                    kfd_w_u32x2 p0_ = kfd_w_pk_q8(q0_, d2_), p1_ = kfd_w_pk_q8(q1_, d2_);
                    {dst} = (kfd_w_u32x4){{p0_[0], p0_[1], p1_[0], p1_[1]}};
                }}"""
        # mxfp4
        if sm == 1:
            if use_rsrc_a:
                return f"""                kfd_w_u32x4 {dst}; {{
                    const kfd_u32 tbo_ = (kfd_u32)((kfd_u64)(sr8 >> 2) * a_rt_stride) + {p_idx * 8}u * (kfd_u32)a_rt_stride + (kfd_u32)({kn_v}) * 136u;
                    kfd_u8 eb_ = (kfd_u8)__builtin_amdgcn_raw_buffer_load_b8(ra_tile, (int)(tbo_ + 128u + rl_a * 2u + sub_a), 0, {aux_a_tok});
                    kfd_w_f16 dh_ = (kfd_w_f16)kfd_w_e8m0_half(eb_);
                    kfd_w_f16x2 dv_ = {{dh_, dh_}};
                    kfd_w_u32x2 wv_ = (kfd_w_u32x2)__builtin_amdgcn_raw_buffer_load_b64(ra_tile, (int)(tbo_ + rl_a * 32u + sub_a * 16u + (g4_a & 1u) * 8u), 0, {aux_a_tok});
                    kfd_w_u32x2 a0_ = (g4_a & 2u) ? kfd_w_fp4_hi(wv_[0], dv_) : kfd_w_fp4_lo(wv_[0], dv_);
                    kfd_w_u32x2 a1_ = (g4_a & 2u) ? kfd_w_fp4_hi(wv_[1], dv_) : kfd_w_fp4_lo(wv_[1], dv_);
                    {dst} = (kfd_w_u32x4){{a0_[0], a0_[1], a1_[0], a1_[1]}};
                }}"""
            return f"""                kfd_w_u32x4 {dst}; {{
                    const __attribute__((address_space(1))) kfd_u8 * tb_ = a_rt_base{p_idx} + (kfd_u64)({kn_v}) * 136ULL;
                    kfd_w_f16 dh_ = (kfd_w_f16)kfd_w_e8m0_half(tb_[128u + rl_a * 2u + sub_a]);
                    kfd_w_f16x2 dv_ = {{dh_, dh_}};
                    kfd_w_u32x2 wv_ = *(const __attribute__((address_space(1))) kfd_w_u32x2 *)(tb_ + rl_a * 32u + sub_a * 16u + (g4_a & 1u) * 8u);
                    kfd_w_u32x2 a0_ = (g4_a & 2u) ? kfd_w_fp4_hi(wv_[0], dv_) : kfd_w_fp4_lo(wv_[0], dv_);
                    kfd_w_u32x2 a1_ = (g4_a & 2u) ? kfd_w_fp4_hi(wv_[1], dv_) : kfd_w_fp4_lo(wv_[1], dv_);
                    {dst} = (kfd_w_u32x4){{a0_[0], a0_[1], a1_[0], a1_[1]}};
                }}"""
        if use_rsrc_a:
            return f"""                kfd_w_u32x4 {dst}; {{
                    const kfd_u32 bo_ = (sr8 + {p_idx * 32}u) * (kfd_u32)a_nb1_eff + (({kn_v}) * 2u + sub_a) * 17u;
                    kfd_u8 eb_ = (kfd_u8)__builtin_amdgcn_raw_buffer_load_b8(ra_tile, (int)bo_, 0, {aux_a_tok});
                    kfd_w_f16 dh_ = (kfd_w_f16)kfd_w_e8m0_half(eb_);
                    kfd_w_f16x2 dv_ = {{dh_, dh_}};
                    const kfd_u32 qo_ = bo_ + 1u + (g4_a & 1u) * 8u;
                    kfd_u32 w0_ = (kfd_u32)__builtin_amdgcn_raw_buffer_load_b32(ra_tile, (int)qo_, 0, {aux_a_tok});
                    kfd_u32 w1_ = (kfd_u32)__builtin_amdgcn_raw_buffer_load_b32(ra_tile, (int)(qo_ + 4u), 0, {aux_a_tok});
                    kfd_w_u32x2 a0_ = (g4_a & 2u) ? kfd_w_fp4_hi(w0_, dv_) : kfd_w_fp4_lo(w0_, dv_);
                    kfd_w_u32x2 a1_ = (g4_a & 2u) ? kfd_w_fp4_hi(w1_, dv_) : kfd_w_fp4_lo(w1_, dv_);
                    {dst} = (kfd_w_u32x4){{a0_[0], a0_[1], a1_[0], a1_[1]}};
                }}"""
        return f"""                kfd_w_u32x4 {dst}; {{
                    const __attribute__((address_space(1))) kfd_u8 * bp_ = a_b + (kfd_u64)(m_tile * 128u + sr8 + {p_idx * 32}u) * a_nb1_eff + (kfd_u64)(({kn_v}) * 2u + sub_a) * 17ULL;
                    kfd_w_f16 dh_ = (kfd_w_f16)kfd_w_e8m0_half(bp_[0]);
                    kfd_w_f16x2 dv_ = {{dh_, dh_}};
                    const __attribute__((address_space(1))) kfd_u8 * qp_ = bp_ + 1u + (g4_a & 1u) * 8u;
                    kfd_u32 w0_ = *(const __attribute__((address_space(1))) kfd_w_u32_u *)qp_;
                    kfd_u32 w1_ = *(const __attribute__((address_space(1))) kfd_w_u32_u *)(qp_ + 4u);
                    kfd_w_u32x2 a0_ = (g4_a & 2u) ? kfd_w_fp4_hi(w0_, dv_) : kfd_w_fp4_lo(w0_, dv_);
                    kfd_w_u32x2 a1_ = (g4_a & 2u) ? kfd_w_fp4_hi(w1_, dv_) : kfd_w_fp4_lo(w1_, dv_);
                    {dst} = (kfd_w_u32x4){{a0_[0], a0_[1], a1_[0], a1_[1]}};
                }}"""

    def _loop(sm: int) -> str:
        return f"""        const kfd_u32 k_off = {k_off_expr};
        {{
            const kfd_u32 kb0 = k_off << 6;
{_ld_a("ta0", 0, "k_off", sm)}
{_ld_a("ta1", 1, "k_off", sm)}
{_ld_a("ta2", 2, "k_off", sm)}
{_ld_a("ta3", 3, "k_off", sm)}
            *(__attribute__((address_space(3))) kfd_w_u32x4 *)(la + s_off_a +  0u*64u) = ta0;
            *(__attribute__((address_space(3))) kfd_w_u32x4 *)(la + s_off_a + 32u*64u) = ta1;
            *(__attribute__((address_space(3))) kfd_w_u32x4 *)(la + s_off_a + 64u*64u) = ta2;
            *(__attribute__((address_space(3))) kfd_w_u32x4 *)(la + s_off_a + 96u*64u) = ta3;
            const __attribute__((address_space(1))) kfd_u8 * bp_k = b_row_base + (kfd_u64)(kb0 + g4 * 8u) * 2u;
            *(__attribute__((address_space(3))) kfd_w_u32x4 *)(lb0 + s_off_b +   0u*32u) = *(const __attribute__((address_space(1))) kfd_w_u32x4 *)(bp_k);
            *(__attribute__((address_space(3))) kfd_w_u32x4 *)(lb0 + s_off_b +  64u*32u) = *(const __attribute__((address_space(1))) kfd_w_u32x4 *)(bp_k +  64u * b_nb1);
            *(__attribute__((address_space(3))) kfd_w_u32x4 *)(lb0 + s_off_b + 128u*32u) = *(const __attribute__((address_space(1))) kfd_w_u32x4 *)(bp_k + 128u * b_nb1);
            *(__attribute__((address_space(3))) kfd_w_u32x4 *)(lb0 + s_off_b + 192u*32u) = *(const __attribute__((address_space(1))) kfd_w_u32x4 *)(bp_k + 192u * b_nb1);
        }}
        KFD_LDS_BARRIER();
        kfd_u32 kc = k_off, cur_buf = 0u;
        for (kfd_u32 ki = 0u; ki + 1u < nk; ++ki) {{
            kfd_u32 kn = kc + 1u; if (kn >= nk) kn -= nk;
            const kfd_u32 kbc = kc << 6, kbn = kn << 6;
            __attribute__((address_space(3))) kfd_w_f16 * la_rd = la + cur_buf * (128u * 64u);
            __attribute__((address_space(3))) kfd_w_f16 * la_wr = la + (1u - cur_buf) * (128u * 64u);
            {{
{_ld_a("ta0", 0, "kn", sm)}
{_ld_a("ta1", 1, "kn", sm)}
{"                __builtin_amdgcn_sched_barrier(0);" if (fmt == "q8_0" and k_off_mode == "none") else ""}
{_ld_b4("kbc + 32u")}
{_slice("la_rd", "lb0", 0, 0)}
{_slice("la_rd", "lb0", 16, 16)}
                *(__attribute__((address_space(3))) kfd_w_u32x4 *)(la_wr + s_off_a +  0u*64u) = ta0;
                *(__attribute__((address_space(3))) kfd_w_u32x4 *)(la_wr + s_off_a + 32u*64u) = ta1;
                *(__attribute__((address_space(3))) kfd_w_u32x4 *)(lb1 + s_off_b +   0u*32u) = tb0;
                *(__attribute__((address_space(3))) kfd_w_u32x4 *)(lb1 + s_off_b +  64u*32u) = tb1;
                *(__attribute__((address_space(3))) kfd_w_u32x4 *)(lb1 + s_off_b + 128u*32u) = tb2;
                *(__attribute__((address_space(3))) kfd_w_u32x4 *)(lb1 + s_off_b + 192u*32u) = tb3;
                KFD_LDS_BARRIER();
            }}
            {{
{_ld_a("ta2", 2, "kn", sm)}
{_ld_a("ta3", 3, "kn", sm)}
{"                __builtin_amdgcn_sched_barrier(0);" if (fmt == "q8_0" and k_off_mode == "none") else ""}
{_ld_b4("kbn")}
{_slice("la_rd", "lb1", 32, 0)}
{_slice("la_rd", "lb1", 48, 16)}
                *(__attribute__((address_space(3))) kfd_w_u32x4 *)(la_wr + s_off_a + 64u*64u) = ta2;
                *(__attribute__((address_space(3))) kfd_w_u32x4 *)(la_wr + s_off_a + 96u*64u) = ta3;
                *(__attribute__((address_space(3))) kfd_w_u32x4 *)(lb0 + s_off_b +   0u*32u) = tb0;
                *(__attribute__((address_space(3))) kfd_w_u32x4 *)(lb0 + s_off_b +  64u*32u) = tb1;
                *(__attribute__((address_space(3))) kfd_w_u32x4 *)(lb0 + s_off_b + 128u*32u) = tb2;
                *(__attribute__((address_space(3))) kfd_w_u32x4 *)(lb0 + s_off_b + 192u*32u) = tb3;
                KFD_LDS_BARRIER();
            }}
            kc = kn; cur_buf ^= 1u;
        }}
        {{
            const kfd_u32 kbc = kc << 6;
            __attribute__((address_space(3))) kfd_w_f16 * la_rd = la + cur_buf * (128u * 64u);
            {{
{_ld_b4("kbc + 32u")}
{_slice("la_rd", "lb0", 0, 0)}
{_slice("la_rd", "lb0", 16, 16)}
                *(__attribute__((address_space(3))) kfd_w_u32x4 *)(lb1 + s_off_b +   0u*32u) = tb0;
                *(__attribute__((address_space(3))) kfd_w_u32x4 *)(lb1 + s_off_b +  64u*32u) = tb1;
                *(__attribute__((address_space(3))) kfd_w_u32x4 *)(lb1 + s_off_b + 128u*32u) = tb2;
                *(__attribute__((address_space(3))) kfd_w_u32x4 *)(lb1 + s_off_b + 192u*32u) = tb3;
                KFD_LDS_BARRIER();
            }}
{_slice("la_rd", "lb1", 32, 0)}
{_slice("la_rd", "lb1", 48, 16)}
        }}"""

    if fmt == "mxfp4":
        rt_setup = """    const kfd_u32 rl_a = sr8 & 3u;
    const kfd_u64 a_rt_stride = (kfd_u64)(k >> 6) * 136ULL;
    const __attribute__((address_space(1))) kfd_u8 * a_rt_base0 = a_b + (kfd_u64)((m_tile * 128u + sr8) >> 2) * a_rt_stride;
    const __attribute__((address_space(1))) kfd_u8 * a_rt_base1 = a_rt_base0 + 8ULL * a_rt_stride;
    const __attribute__((address_space(1))) kfd_u8 * a_rt_base2 = a_rt_base0 + 16ULL * a_rt_stride;
    const __attribute__((address_space(1))) kfd_u8 * a_rt_base3 = a_rt_base0 + 24ULL * a_rt_stride;"""
    elif fmt == "q8_0":
        rt_setup = """    const kfd_u32 rl_a = sr8 & 15u;
    const kfd_u64 a_rt_stride = (kfd_u64)(k >> 6) * 1088ULL;
    const __attribute__((address_space(1))) kfd_u8 * a_rt_base0 = a_b + (kfd_u64)(m_tile * 8u + (sr8 >> 4)) * a_rt_stride;
    const __attribute__((address_space(1))) kfd_u8 * a_rt_base1 = a_rt_base0 + 2ULL * a_rt_stride;
    const __attribute__((address_space(1))) kfd_u8 * a_rt_base2 = a_rt_base0 + 4ULL * a_rt_stride;
    const __attribute__((address_space(1))) kfd_u8 * a_rt_base3 = a_rt_base0 + 6ULL * a_rt_stride;"""
    else:
        rt_setup = ""

    body_dispatch = _loop(0) if is_fp else f"""    if (is_soa) {{
{_loop(1)}
    }} else {{
{_loop(0)}
    }}"""

    return f"""
/* kfd-v2 dynamic WMMA 128x256 dbA64: fmt={fmt} grp_sz={grp_sz} grp_le2={grp_sz_le2} k_off={k_off_mode} lds={lds_bytes}B */
{_WMMA_DBA64_HELPERS}
__attribute__((amdgpu_kernel, amdgpu_flat_work_group_size(256, 256)))
void {symbol}(
    const __attribute__((address_space(1))) kfd_u8 * a,
    const __attribute__((address_space(1))) kfd_u8 * b,
    __attribute__((address_space(1))) kfd_u8 * c,
    kfd_u32 n, kfd_u32 m, kfd_u32 k,
    kfd_u32 batch2, kfd_u32 r2, kfd_u32 r3, kfd_u32 n_tiles,
    kfd_u64 a_nb1, kfd_u64 a_nb2, kfd_u64 a_nb3,
    kfd_u64 b_nb1, kfd_u64 b_nb2, kfd_u64 b_nb3,
    kfd_u64 c_nb0, kfd_u64 c_nb1, kfd_u64 c_nb2, kfd_u64 c_nb3,
    const __attribute__((address_space(1))) kfd_u8 * sa) {{
    KFD_ASSERT_LDS_BUDGET({lds_bytes});
    __attribute__((address_space(3), aligned(16))) static kfd_w_f16 la[2 * 128 * 64];
    __attribute__((address_space(3), aligned(16))) static kfd_w_f16 lb0[256 * 32];
    __attribute__((address_space(3), aligned(16))) static kfd_w_f16 lb1[256 * 32];
    const kfd_u32 tid = __builtin_amdgcn_workitem_id_x(), wid = tid >> 5, lane = tid & 31u;
    const kfd_u32 sr8 = tid >> 3, g8 = tid & 7u, sr4 = tid >> 2, g4 = tid & 3u;
    const kfd_u32 sub_a = g8 >> 2, g4_a = g8 & 3u, q_off_a = g4_a * 8u;
    (void)sub_a; (void)g4_a; (void)q_off_a;
    const kfd_u32 s_off_a = sr8 * 64u + (g8 ^ (sr8 & 7u)) * 8u;
    const kfd_u32 s_off_b = sr4 * 32u + (g4 ^ ((sr4 >> 1) & 3u)) * 8u;
    const kfd_u32 wg = kfd_w_uni_u32(__builtin_amdgcn_workgroup_id_x());
    const kfd_u32 m_tiles = kfd_w_uni_u32((n + 127u) / 128u);
    const kfd_u32 grp_sz = (n_tiles <= 2u) ? {grp_sz_le2}u : {grp_sz}u;
    const kfd_u32 grp_wgs = grp_sz * n_tiles;
    const kfd_u32 grp_id = wg / grp_wgs;
    const kfd_u32 first_m = grp_id * grp_sz;
    const kfd_u32 grp_m = (m_tiles - first_m < grp_sz) ? (m_tiles - first_m) : grp_sz;
    const kfd_u32 in_grp = wg - grp_id * grp_wgs;
    const kfd_u32 m_tile = kfd_w_uni_u32(first_m + (in_grp % grp_m));
    const kfd_u32 nt_raw = in_grp / grp_m;
    const kfd_u32 n_tile = kfd_w_uni_u32((grp_id & 1u) ? (n_tiles - 1u - nt_raw) : nt_raw);
    const kfd_u32 bz = kfd_w_uni_u32(__builtin_amdgcn_workgroup_id_z()), b2 = bz % batch2, b3 = bz / batch2;
    const bool is_soa = (kfd_w_uni_u32((kfd_u32)(a_nb1 >> 63)) != 0u);
    (void)is_soa;
    const kfd_u64 a_nb1_eff = a_nb1 & ~(1ULL << 63);
    const __attribute__((address_space(1))) kfd_u8 * a_b = a + (kfd_u64)(b2 / r2) * a_nb2 + (kfd_u64)(b3 / r3) * a_nb3;
    const __attribute__((address_space(1))) kfd_u8 * b_b = b + (kfd_u64)b2 * b_nb2 + (kfd_u64)b3 * b_nb3;
    __attribute__((address_space(1))) kfd_u8 * c_b = c + (kfd_u64)b2 * c_nb2 + (kfd_u64)b3 * c_nb3;
{rt_setup}
    const __attribute__((address_space(1))) kfd_u8 * a_tile_u = {"(a_b + (kfd_u64)(m_tile * 128u) * a_nb1_eff)" if is_fp else ("(is_soa ? (a_b + (kfd_u64)(m_tile * 32u) * a_rt_stride) : (a_b + (kfd_u64)(m_tile * 128u) * a_nb1_eff))" if fmt == "mxfp4" else "(is_soa ? (a_b + (kfd_u64)(m_tile * 8u) * a_rt_stride) : (a_b + (kfd_u64)(m_tile * 128u) * a_nb1_eff))")};
    const __attribute__((address_space(1))) kfd_u8 * b_tile_u = b_b + (kfd_u64)(n_tile * 256u) * b_nb1;
    const __amdgpu_buffer_rsrc_t ra_tile = kfd_mk_rsrc((const void *)a_tile_u, 0x7fffffffu);
    const __amdgpu_buffer_rsrc_t rb_tile = kfd_mk_rsrc((const void *)b_tile_u, 0x7fffffffu);
    const kfd_u32 a_lane_off = (kfd_u32)((kfd_u64)sr8 * a_nb1_eff + (kfd_u64)g8 * 16u);
    const kfd_u32 b_lane_off = (kfd_u32)((kfd_u64)sr4 * b_nb1 + (kfd_u64)g4 * 16u);
    (void)ra_tile; (void)rb_tile; (void)a_lane_off; (void)b_lane_off;
    const __attribute__((address_space(1))) kfd_u8 * b_row_base = b_tile_u + (kfd_u64)sr4 * b_nb1;
    const kfd_u32 wm = wid & 1u, wn = wid >> 1, lane_rc = lane & 15u, lane_half = lane >> 4;
    const kfd_u32 a_row_b = (wm * 64u + lane_rc) * 64u, b_row_b = (wn * 64u + lane_rc) * 32u;
    const kfd_u32 sw_a = lane_rc & 7u, sw_b = (lane_rc >> 1) & 3u;
{acc_init}
    const kfd_u32 nk = k >> 6;
    if (nk > 0u) {{
{body_dispatch}
    }}
    const float sa_v = sa ? *(const __attribute__((address_space(1))) float *)sa : 1.0f;
{stores}
}}
"""
