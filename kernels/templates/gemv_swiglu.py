"""Branch-free fused gate+up+SiLU (SwiGLU) GEMV template for kfd-v2.

Single unified loop for ALL GGUF formats in quant_decoders.py (zero `if fmt ==`!).
Reads activation vector `x` once (L0V), dots `Wg` and `Wu` in parallel across
`wg_waves` cooperating waves/row, reduces in 8-32B LDS (zero global atomics),
and applies `silu(gate) * up` using hardware `v_exp_f32` (`__builtin_amdgcn_exp2f`).
"""

from __future__ import annotations

from typing import Any

from quant_decoders import get_decoder, role_aux_suffix
from templates.gemv import ROLE_TO_MACRO, _DEFAULT_LANES, _WAVE_REDUCE_HELPER


def emit_gemv_swiglu(symbol: str, spec: dict[str, Any]) -> str:
    fmt = spec["quant_fmt"]
    dec = get_decoder(fmt)
    K = int(spec["K"])
    if K <= 0 or K % dec.block_elems != 0:
        raise ValueError(f"gemv_swiglu {symbol}: K={K} must be positive multiple of {dec.block_elems} for {fmt}")
    n_groups = K // dec.block_elems
    raw_stride = n_groups * dec.block_bytes
    stride_b = int(spec.get("row_stride_b") or raw_stride)
    if stride_b < raw_stride:
        raise ValueError(f"gemv_swiglu {symbol}: row_stride_b={stride_b} < raw_stride={raw_stride}")
    role = spec.get("mem_role", "STREAM_COLD")
    if role not in ROLE_TO_MACRO:
        raise ValueError(f"gemv_swiglu {symbol}: invalid mem_role={role}")
    role_macro = ROLE_TO_MACRO[role]
    aux_sfx = role_aux_suffix(role)

    wg_waves = max(1, min(8, int(spec.get("tile") or 4)))
    lanes_per_grp, sb_base = _DEFAULT_LANES.get(fmt, (1, ""))
    groups_per_wave = 32 // lanes_per_grp
    while wg_waves > 1 and n_groups <= (wg_waves // 2) * groups_per_wave:
        wg_waves //= 2
    bx = wg_waves * 32
    total_groups = wg_waves * groups_per_wave
    fn = f"{sb_base}_{aux_sfx}" if lanes_per_grp > 1 else f"{dec.dot_group_helper}_{aux_sfx}"

    if wg_waves == 1:
        # Fast path: 4 independent rows/WG (bx=128), 1 wave/row, ZERO LDS, ZERO s_barrier!
        def call_1w(rsrc: str, ge: str) -> str:
            if lanes_per_grp > 1:
                return f"{fn}({rsrc}, row_off + ({ge}) * {dec.block_bytes}u, sub, x + ({ge}) * {dec.block_elems}u)"
            return f"{fn}({rsrc}, row_off + ({ge}) * {dec.block_bytes}u, x + ({ge}) * {dec.block_elems}u)"
        sub_1w = (
            f"    const kfd_u32 sub = lane & {lanes_per_grp - 1}u;\n"
            f"    const kfd_u32 g0  = lane >> {lanes_per_grp.bit_length() - 1}u;"
            if lanes_per_grp > 1
            else "    const kfd_u32 g0  = lane;"
        )
        return f"""
/* kfd-v2 fused SwiGLU GEMV (4 rows/WG, 0 LDS, 0 barrier, DPP): fmt={fmt} K={K} stride={stride_b}B role={role} */
{_WAVE_REDUCE_HELPER}
__attribute__((amdgpu_kernel, amdgpu_flat_work_group_size(128, 128)))
void {symbol}(const kfd_u8 * Wg, const kfd_u8 * Wu, const float * x, float * y, kfd_u32 N) {{
    KFD_ASSERT_MALL_AUX_SAFE({role_macro}, KFD_AUX_FOR_ROLE({role_macro}));
    KFD_ASSERT_NO_BARE_DLC(KFD_AUX_FOR_ROLE({role_macro}));
    const kfd_u32 tid = __builtin_amdgcn_workitem_id_x();
    const kfd_u32 wid = tid >> 5;
    const kfd_u32 lane = tid & 31u;
    const kfd_u32 row = __builtin_amdgcn_workgroup_id_x() * 4u + wid;
    if (row >= N) return;

    const kfd_u32 row_off = row * {stride_b}u;
    const kfd_u64 _wb = (kfd_u64)N * {stride_b}ULL;
    const kfd_u32 _wbs = (_wb > 0xffffffffULL) ? 0xffffffffu : (kfd_u32)_wb;
    const __amdgpu_buffer_rsrc_t r_g = kfd_mk_rsrc(Wg, _wbs);
    const __amdgpu_buffer_rsrc_t r_u = kfd_mk_rsrc(Wu, _wbs);
{sub_1w}
    float ag = 0.0f, au = 0.0f;
    for (kfd_u32 g = g0; g < {n_groups}u; g += {groups_per_wave}u) {{
        ag += {call_1w('r_g', 'g')};
        au += {call_1w('r_u', 'g')};
    }}
    ag = kfd_wave_reduce_f32(ag, lane);
    au = kfd_wave_reduce_f32(au, lane);
    if (lane == 0u) {{
        float sig = 1.0f / (1.0f + __builtin_amdgcn_exp2f(-ag * 1.4426950408889634f));
        y[row] = (ag * sig) * au;
    }}
}}
"""

    def call_expr(rsrc: str, ge: str) -> str:
        if lanes_per_grp > 1:
            return f"{fn}({rsrc}, row_off + ({ge}) * {dec.block_bytes}u, sub, x + ({ge}) * {dec.block_elems}u)"
        return f"{fn}({rsrc}, row_off + ({ge}) * {dec.block_bytes}u, x + ({ge}) * {dec.block_elems}u)"

    sub_decl = (
        f"    const kfd_u32 sub = lane & {lanes_per_grp - 1}u;\n"
        f"    const kfd_u32 g0  = wid * {groups_per_wave}u + (lane >> {lanes_per_grp.bit_length() - 1}u);"
        if lanes_per_grp > 1
        else f"    const kfd_u32 g0  = wid * {groups_per_wave}u + lane;"
    )

    return f"""
/* kfd-v2 fused SwiGLU GEMV ({wg_waves}w/row): fmt={fmt} K={K} stride={stride_b}B role={role} */
{_WAVE_REDUCE_HELPER}
__attribute__((amdgpu_kernel, amdgpu_flat_work_group_size({bx}, {bx})))
void {symbol}(const kfd_u8 * Wg, const kfd_u8 * Wu, const float * x, float * y, kfd_u32 N) {{
    KFD_ASSERT_MALL_AUX_SAFE({role_macro}, KFD_AUX_FOR_ROLE({role_macro}));
    KFD_ASSERT_NO_BARE_DLC(KFD_AUX_FOR_ROLE({role_macro}));
    KFD_ASSERT_LDS_BUDGET({wg_waves * 8});
    __attribute__((address_space(3))) static float s_pg[{wg_waves}];
    __attribute__((address_space(3))) static float s_pu[{wg_waves}];
    const kfd_u32 tid = __builtin_amdgcn_workitem_id_x();
    const kfd_u32 wid = tid >> 5;
    const kfd_u32 lane = tid & 31u;
    const kfd_u32 row = __builtin_amdgcn_workgroup_id_x();
    if (row >= N) return;

    const kfd_u32 row_off = row * {stride_b}u;
    const kfd_u64 _wb = (kfd_u64)N * {stride_b}ULL;
    const kfd_u32 _wbs = (_wb > 0xffffffffULL) ? 0xffffffffu : (kfd_u32)_wb;
    const __amdgpu_buffer_rsrc_t r_g = kfd_mk_rsrc(Wg, _wbs);
    const __amdgpu_buffer_rsrc_t r_u = kfd_mk_rsrc(Wu, _wbs);
{sub_decl}
    float ag = 0.0f, au = 0.0f;
    for (kfd_u32 g = g0; g < {n_groups}u; g += {total_groups}u) {{
        ag += {call_expr('r_g', 'g')};
        au += {call_expr('r_u', 'g')};
    }}
    ag = kfd_wave_reduce_f32(ag, lane);
    au = kfd_wave_reduce_f32(au, lane);
    if (lane == 0u) {{ s_pg[wid] = ag; s_pu[wid] = au; }}
    KFD_LDS_BARRIER();
    if (tid == 0u) {{
        float tg = 0.0f, tu = 0.0f;
        #pragma unroll
        for (kfd_u32 i = 0; i < {wg_waves}u; ++i) {{ tg += s_pg[i]; tu += s_pu[i]; }}
        float sig = 1.0f / (1.0f + __builtin_amdgcn_exp2f(-tg * 1.4426950408889634f));
        y[row] = (tg * sig) * tu;
    }}
}}
"""
