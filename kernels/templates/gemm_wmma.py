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
        __builtin_amdgcn_s_barrier();
        kfd_f16x16 fa, fb;
        #pragma unroll
        for (int t = 0; t < 16; ++t) {{
            fa[t] = sA[(wn + sub_r) * 24u + (kfd_u32)t];
            fb[t] = sB[(wm + sub_r) * 24u + (kfd_u32)t];
        }}
        acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fa, fb, acc);
        __builtin_amdgcn_s_barrier();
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
