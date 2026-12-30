"""Ultra-specialized BF16 strided matrix reader/GEMV template (MoE BF16 pattern).

Demonstrates the measured 4 KB LPDDR5X stride aliasing rule:
  - MULTI_ROW with row_stride_b = 4096 B -> ~100 GB/s (-57%!)
  - MULTI_ROW with KFD_REPACK padded row_stride_b = 4352 B -> ~232 GB/s!
  - SINGLE_ROW fallback when unpadded -> ~192 GB/s (+90% vs MULTI_ROW 4096 B!)
"""

from __future__ import annotations

from typing import Any

ROLE_TO_MACRO = {
    "NORMAL": "KFD_ROLE_NORMAL",
    "MALL_PIN": "KFD_ROLE_MALL_PIN",
    "STREAM_COLD": "KFD_ROLE_STREAM_COLD",
}


def emit_moe_bf16(symbol: str, spec: dict[str, Any]) -> str:
    K = int(spec["K"])
    raw_stride = K * 2
    stride_b = int(spec.get("row_stride_b") or raw_stride)
    role = spec.get("mem_role", "STREAM_COLD")
    stride_mode = spec.get("stride_mode", "MULTI_ROW")
    if role not in ROLE_TO_MACRO:
        raise ValueError(f"moe_bf16 {symbol}: invalid mem_role={role}")
    role_macro = ROLE_TO_MACRO[role]
    cols_128 = raw_stride >> 7

    if stride_mode == "MULTI_ROW":
        return f"""
/* Specialized MoE BF16 MULTI_ROW read: K={K} stride={stride_b}B role={role} */
__attribute__((amdgpu_kernel, amdgpu_flat_work_group_size(256, 256)))
void {symbol}(const kfd_u32 * src, kfd_u32 * sink, kfd_u32 n_rows) {{
    KFD_ASSERT_MALL_AUX_SAFE({role_macro}, KFD_AUX_FOR_ROLE({role_macro}));
    KFD_ASSERT_NO_BARE_DLC(KFD_AUX_FOR_ROLE({role_macro}));
    const kfd_u32 tid = __builtin_amdgcn_workitem_id_x();
    const kfd_u32 wid = tid >> 5;
    const kfd_u32 lane = tid & 31u;
    const kfd_u32 r_sub = lane >> 3;
    const kfd_u32 g8 = lane & 7u;
    const kfd_u32 r_base = __builtin_amdgcn_workgroup_id_x() * 128u + wid * 16u + r_sub * 4u;
    const __amdgpu_buffer_rsrc_t r = kfd_mk_rsrc(src, n_rows * {stride_b}u);
    kfd_u32 acc = 0u;
    if (r_base + 3u < n_rows) {{
        const kfd_u32 o0 = r_base * {stride_b}u + g8 * 16u;
        for (kfd_u32 c = 0u; c < {cols_128}u; ++c) {{
            kfd_u32 co = o0 + (c << 7);
            kfd_u32x4 v0 = kfd_load_role_b128({role_macro}, r, co, 0u);
            kfd_u32x4 v1 = kfd_load_role_b128({role_macro}, r, co, {stride_b}u);
            kfd_u32x4 v2 = kfd_load_role_b128({role_macro}, r, co, {2 * stride_b}u);
            kfd_u32x4 v3 = kfd_load_role_b128({role_macro}, r, co, {3 * stride_b}u);
            acc ^= (v0[0] ^ v1[0] ^ v2[0] ^ v3[0]);
        }}
    }}
    if (acc == 0xdeadbeefu) sink[tid] = acc;
}}
"""
    # SINGLE_ROW fallback: wave sweeps contiguously along one row (avoids 4x 4KB column collision)
    n_v4_row = raw_stride >> 4
    return f"""
/* Specialized MoE BF16 SINGLE_ROW read: K={K} stride={stride_b}B role={role} */
__attribute__((amdgpu_kernel, amdgpu_flat_work_group_size(256, 256)))
void {symbol}(const kfd_u32 * src, kfd_u32 * sink, kfd_u32 n_rows) {{
    KFD_ASSERT_MALL_AUX_SAFE({role_macro}, KFD_AUX_FOR_ROLE({role_macro}));
    KFD_ASSERT_NO_BARE_DLC(KFD_AUX_FOR_ROLE({role_macro}));
    const kfd_u32 tid = __builtin_amdgcn_workitem_id_x();
    const kfd_u32 wid = tid >> 5;
    const kfd_u32 lane = tid & 31u;
    const kfd_u32 row0 = __builtin_amdgcn_workgroup_id_x() * 128u;
    const __amdgpu_buffer_rsrc_t r = kfd_mk_rsrc(src, n_rows * {stride_b}u);
    kfd_u32 acc = 0u;
    for (kfd_u32 rm = wid; rm < 128u; rm += 8u) {{
        kfd_u32 row = row0 + rm;
        if (row >= n_rows) break;
        kfd_u32 rbase = row * {stride_b}u;
        for (kfd_u32 c = lane; c < {n_v4_row}u; c += 32u) {{
            kfd_u32x4 v = kfd_load_role_b128({role_macro}, r, rbase + (c << 4), 0u);
            acc ^= (v[0] ^ v[1] ^ v[2] ^ v[3]);
        }}
    }}
    if (acc == 0xdeadbeefu) sink[tid] = acc;
}}
"""
