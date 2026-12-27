"""Ultra-specialized elementwise / streaming copy & RMSNorm templates."""

from __future__ import annotations

from typing import Any

ROLE_TO_MACRO = {
    "NORMAL": "KFD_ROLE_NORMAL",
    "MALL_PIN": "KFD_ROLE_MALL_PIN",
    "STREAM_COLD": "KFD_ROLE_STREAM_COLD",
}


def emit_elem_copy(symbol: str, spec: dict[str, Any]) -> str:
    role = spec.get("mem_role", "MALL_PIN")
    if role not in ROLE_TO_MACRO:
        raise ValueError(f"elem_copy {symbol}: invalid mem_role={role}")
    role_macro = ROLE_TO_MACRO[role]
    bx = int(spec.get("tile") or 256)
    return f"""
/* Specialized streaming/MALL b128 copy: role={role} write_norm wg={bx} */
__attribute__((amdgpu_kernel, amdgpu_flat_work_group_size({bx}, {bx})))
void {symbol}(const kfd_u32 * src, kfd_u32 * dst, kfd_u32 n_v4) {{
    KFD_ASSERT_MALL_AUX_SAFE({role_macro}, KFD_AUX_FOR_ROLE({role_macro}));
    KFD_ASSERT_NO_BARE_DLC(KFD_AUX_FOR_ROLE({role_macro}));
    const kfd_u32 gidx = __builtin_amdgcn_workgroup_id_x() * {bx}u + __builtin_amdgcn_workitem_id_x();
    if (gidx < n_v4) {{
        __amdgpu_buffer_rsrc_t r = kfd_mk_rsrc(src, n_v4 * 16u);
        kfd_u32x4 v = kfd_load_role_b128({role_macro}, r, gidx * 16u, 0u);
        kfd_store_stream_b128(((kfd_u32x4 *)dst) + gidx, v);
    }}
}}
"""


def emit_elem_read_bw(symbol: str, spec: dict[str, Any]) -> str:
    """Pure read-bandwidth probe/kernel parameterized by compile-time mem_role (aux=2 vs aux=6)."""
    role = spec.get("mem_role", "MALL_PIN")
    if role not in ROLE_TO_MACRO:
        raise ValueError(f"elem_read_bw {symbol}: invalid mem_role={role}")
    role_macro = ROLE_TO_MACRO[role]
    return f"""
/* Specialized b128 read sweep: role={role} */
__attribute__((amdgpu_kernel, amdgpu_flat_work_group_size(256, 256)))
void {symbol}(const kfd_u32 * src, kfd_u32 * sink, kfd_u32 n_bytes, kfd_u32 grid_x, kfd_u32 iters) {{
    KFD_ASSERT_MALL_AUX_SAFE({role_macro}, KFD_AUX_FOR_ROLE({role_macro}));
    KFD_ASSERT_NO_BARE_DLC(KFD_AUX_FOR_ROLE({role_macro}));
    const kfd_u32 gidx = __builtin_amdgcn_workgroup_id_x() * 256u + __builtin_amdgcn_workitem_id_x();
    const kfd_u32 stride = grid_x * 256u * 16u;
    const __amdgpu_buffer_rsrc_t r = kfd_mk_rsrc(src, n_bytes);
    kfd_u32 acc0 = 0u, acc1 = 0u, acc2 = 0u, acc3 = 0u;
    for (kfd_u32 it = 0u; it < iters; ++it) {{
        for (kfd_u32 off = gidx * 16u; off + 3u * stride < n_bytes; off += 4u * stride) {{
            kfd_u32x4 v0 = kfd_load_role_b128({role_macro}, r, off, 0u);
            kfd_u32x4 v1 = kfd_load_role_b128({role_macro}, r, off + stride, 0u);
            kfd_u32x4 v2 = kfd_load_role_b128({role_macro}, r, off + 2u * stride, 0u);
            kfd_u32x4 v3 = kfd_load_role_b128({role_macro}, r, off + 3u * stride, 0u);
            acc0 ^= v0[0] ^ v0[1] ^ v0[2] ^ v0[3];
            acc1 ^= v1[0] ^ v1[1] ^ v1[2] ^ v1[3];
            acc2 ^= v2[0] ^ v2[1] ^ v2[2] ^ v2[3];
            acc3 ^= v3[0] ^ v3[1] ^ v3[2] ^ v3[3];
        }}
        asm volatile("" : "+v"(acc0), "+v"(acc1), "+v"(acc2), "+v"(acc3));
    }}
    kfd_u32 a = acc0 ^ acc1 ^ acc2 ^ acc3;
    if (a == 0xdeadbeefu) sink[gidx & 255u] = a;
}}
"""
