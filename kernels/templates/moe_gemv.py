"""Branch-free generic MoE (MUL_MAT_ID) GEMV template for ALL 30 GGUF decoders.

Single unified loop indexed by `ids[slot]` (grid y = n_used, zero `if fmt ==`!).
Uses `quant_decoders.py` + `kfd_wave_reduce_f32` directly and enforces `mem_contract.h`.
"""

from __future__ import annotations

from typing import Any

from quant_decoders import get_decoder, role_aux_suffix
from templates.gemv import ROLE_TO_MACRO, _DEFAULT_LANES, _WAVE_REDUCE_HELPER


def emit_moe_gemv(symbol: str, spec: dict[str, Any]) -> str:
    fmt = spec["quant_fmt"]
    dec = get_decoder(fmt)
    K = int(spec["K"])
    if K <= 0 or K % dec.block_elems != 0:
        raise ValueError(f"moe_gemv {symbol}: K={K} must be positive multiple of {dec.block_elems} for {fmt}")
    n_groups = K // dec.block_elems
    raw_stride = n_groups * dec.block_bytes
    stride_b = int(spec.get("row_stride_b") or raw_stride)
    if stride_b < raw_stride:
        raise ValueError(f"moe_gemv {symbol}: row_stride_b={stride_b} < raw_stride={raw_stride}")
    role = spec.get("mem_role", "STREAM_COLD")
    if role not in ROLE_TO_MACRO:
        raise ValueError(f"moe_gemv {symbol}: invalid mem_role={role}")
    role_macro = ROLE_TO_MACRO[role]
    aux_sfx = role_aux_suffix(role)

    wg_waves = max(1, min(8, int(spec.get("tile") or 4)))
    bx = wg_waves * 32
    lanes_per_grp, sb_base = _DEFAULT_LANES.get(fmt, (1, ""))
    groups_per_wave = 32 // lanes_per_grp
    fn = f"{sb_base}_{aux_sfx}" if lanes_per_grp > 1 else f"{dec.dot_group_helper}_{aux_sfx}"

    def call_expr(ge: str) -> str:
        if lanes_per_grp > 1:
            return f"{fn}(r_w, row_off + ({ge}) * {dec.block_bytes}u, sub, xp + ({ge}) * {dec.block_elems}u)"
        return f"{fn}(r_w, row_off + ({ge}) * {dec.block_bytes}u, xp + ({ge}) * {dec.block_elems}u)"

    sub_decl = (
        f"    const kfd_u32 sub = lane & {lanes_per_grp - 1}u;\n"
        f"    const kfd_u32 g0  = lane >> {lanes_per_grp.bit_length() - 1}u;"
        if lanes_per_grp > 1
        else "    const kfd_u32 g0  = lane;"
    )

    return f"""
/* kfd-v2 generic MoE MUL_MAT_ID GEMV: fmt={fmt} K={K} stride={stride_b}B role={role} w={wg_waves} */
{_WAVE_REDUCE_HELPER}
__attribute__((amdgpu_kernel, amdgpu_flat_work_group_size({bx}, {bx})))
void {symbol}(const kfd_u8 * W, const float * x, const int * ids, float * y,
              kfd_u32 N, kfd_u32 expert_stride_b, kfd_u32 x_slot_stride_elems, kfd_u32 n_used) {{
    KFD_ASSERT_MALL_AUX_SAFE({role_macro}, KFD_AUX_FOR_ROLE({role_macro}));
    KFD_ASSERT_NO_BARE_DLC(KFD_AUX_FOR_ROLE({role_macro}));
    const kfd_u32 tid = __builtin_amdgcn_workitem_id_x();
    const kfd_u32 wid = tid >> 5;
    const kfd_u32 lane = tid & 31u;
    const kfd_u32 slot = __builtin_amdgcn_workgroup_id_y();
    const kfd_u32 row = __builtin_amdgcn_workgroup_id_x() * {wg_waves}u + wid;
    if (slot >= n_used || row >= N) return;

    const kfd_u32 eid = (kfd_u32)ids[slot];
    const kfd_u32 row_off = row * {stride_b}u;
    const __amdgpu_buffer_rsrc_t r_w = kfd_mk_rsrc(W + (kfd_u64)eid * (kfd_u64)expert_stride_b, expert_stride_b);
    const float * xp = x + slot * x_slot_stride_elems;
{sub_decl}
    float acc = 0.0f;
    for (kfd_u32 g = g0; g < {n_groups}u; g += {groups_per_wave}u) {{
        acc += {call_expr('g')};
    }}
    acc = kfd_wave_reduce_f32(acc, lane);
    if (lane == 0u) y[slot * N + row] = acc;
}}
"""
