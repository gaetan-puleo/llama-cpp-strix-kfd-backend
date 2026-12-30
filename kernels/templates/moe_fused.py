"""Branch-free fused MoE M=1 templates for ALL 30 GGUF decoders (zero `if fmt ==`!).

Provides:
  - emit_moe_glu_m1       : gate + up + optional bias + GLU(0..6) across n_slots active experts
  - emit_moe_down_wsum_m1 : down_proj + probs[slot] weighted sum + optional bias + optional residual/shared add
Uses `quant_decoders.py`, DPP `kfd_wave_reduce_f32`, and `mem_contract.h`.
"""

from __future__ import annotations

from typing import Any

from quant_decoders import get_decoder, role_aux_suffix
from templates.gemv import ROLE_TO_MACRO, _DEFAULT_LANES, _WAVE_REDUCE_HELPER

_GLU_HELPER = """
#ifndef _KFD_V2_MOE_GLU_ACT_
#define _KFD_V2_MOE_GLU_ACT_
static inline float kfd_v2_silu(float x) {
    return x / (1.0f + __builtin_amdgcn_exp2f(-x * 1.4426950408889634f));
}
static inline float kfd_v2_tanh_fast(float x) {
    float a = __builtin_fabsf(x);
    float e = __builtin_amdgcn_exp2f(-2.0f * a * 1.4426950408889634f);
    float r = (1.0f - e) / (1.0f + e);
    return x < 0.0f ? -r : r;
}
static inline float kfd_v2_erff(float x) {
    float a = __builtin_fabsf(x);
    float t = 1.0f / (1.0f + 0.3275911f * a);
    float poly = ((((1.061405429f * t - 1.453152027f) * t + 1.421413741f) * t - 0.284496736f) * t + 0.254829592f) * t;
    float e = 1.0f - poly * __builtin_amdgcn_exp2f(-a * a * 1.4426950408889634f);
    return x < 0.0f ? -e : e;
}
static inline float kfd_v2_moe_glu_eval(float x, float g, kfd_u32 glu_op, float alpha, float limit) {
    if (glu_op == 2u) return kfd_v2_silu(x) * g;
    if (glu_op == 1u) return (0.5f * x * (1.0f + kfd_v2_tanh_fast(0.7978845608f * (x + 0.044715f * x * x * x)))) * g;
    if (glu_op == 3u) {
        float x2 = x < limit ? x : limit;
        float y2 = g < -limit ? -limit : (g > limit ? limit : g);
        return (x2 / (1.0f + __builtin_amdgcn_exp2f(alpha * (-x2) * 1.4426950408889634f))) * (y2 + 1.0f);
    }
    if (glu_op == 0u) return (x > 0.0f ? x : 0.0f) * g;
    if (glu_op == 4u) return (0.5f * x * (1.0f + kfd_v2_erff(x * 0.7071067811865476f))) * g;
    if (glu_op == 5u) return (x / (1.0f + __builtin_amdgcn_exp2f(-1.702f * x * 1.4426950408889634f))) * g;
    float gate = x < limit ? x : limit;
    float up   = g < -limit ? -limit : (g > limit ? limit : g);
    return kfd_v2_silu(gate) * up;
}
#endif
"""


def emit_moe_glu_m1(symbol: str, spec: dict[str, Any]) -> str:
    fmt = spec["quant_fmt"]
    dec = get_decoder(fmt)
    K = int(spec["K"])
    if K <= 0 or K % dec.block_elems != 0:
        raise ValueError(f"moe_glu {symbol}: K={K} must be positive multiple of {dec.block_elems} for {fmt}")
    n_groups = K // dec.block_elems
    raw_stride = n_groups * dec.block_bytes
    stride_b = int(spec.get("row_stride_b") or raw_stride)
    role = spec.get("mem_role", "STREAM_COLD")
    if role not in ROLE_TO_MACRO:
        raise ValueError(f"moe_glu {symbol}: invalid mem_role={role}")
    role_macro = ROLE_TO_MACRO[role]
    aux_sfx = role_aux_suffix(role)
    wg_waves = max(1, min(8, int(spec.get("tile") or 4)))
    rpw = int(spec.get("rpw") or 1)
    if rpw not in (1, 2):
        rpw = 1
    bx = wg_waves * 32

    lanes_per_grp, sb_base = _DEFAULT_LANES.get(fmt, (1, ""))
    groups_per_wave = 32 // lanes_per_grp
    fn = f"{sb_base}_{aux_sfx}" if lanes_per_grp > 1 else f"{dec.dot_group_helper}_{aux_sfx}"
    # Optional dual-matrix pair helper (issues gate+up loads together, shares x & bsum_)
    pair_fn = {"iq4_xs": f"kfd_dot_iq4_xs_sb8_pair_{aux_sfx}"}.get(fmt, "")

    if rpw == 2:
        # 2 rows/wave (4 matrices: g0, u0, g1, u1 sharing the same xp!), cuts WGs & x loads 2x!
        def call_r(r_name: str, off_name: str, ge: str) -> str:
            if lanes_per_grp > 1:
                return f"{fn}({r_name}, {off_name} + ({ge}) * {dec.block_bytes}u, sub, xp + ({ge}) * {dec.block_elems}u)"
            return f"{fn}({r_name}, {off_name} + ({ge}) * {dec.block_bytes}u, xp + ({ge}) * {dec.block_elems}u)"
        body_r2 = (
            f"        {pair_fn}(rg0, ru0, roff0 + (g) * {dec.block_bytes}u, sub, xp + (g) * {dec.block_elems}u, &ag0, &au0);\n"
            f"        __builtin_amdgcn_sched_barrier(0);\n"
            f"        if (has1) {{ {pair_fn}(rg0, ru0, roff1 + (g) * {dec.block_bytes}u, sub, xp + (g) * {dec.block_elems}u, &ag1, &au1); }}"
            if pair_fn
            else (
                f"        ag0 += {call_r('rg0', 'roff0', 'g')}; au0 += {call_r('ru0', 'roff0', 'g')};\n"
                f"        __builtin_amdgcn_sched_barrier(0);\n"
                f"        if (has1) {{ ag1 += {call_r('rg0', 'roff1', 'g')}; au1 += {call_r('ru0', 'roff1', 'g')}; }}"
            )
        )
        sub_d = (
            f"    const kfd_u32 sub = lane & {lanes_per_grp - 1}u;\n"
            f"    const kfd_u32 g0  = lane >> {lanes_per_grp.bit_length() - 1}u;"
            if lanes_per_grp > 1
            else "    const kfd_u32 g0  = lane;"
        )
        return f"""
/* kfd-v2 fused MoE GLU M=1 (rpw=2, 4 matrices/wave): fmt={fmt} K={K} stride={stride_b}B role={role} w={wg_waves} */
{_WAVE_REDUCE_HELPER}
{_GLU_HELPER}
__attribute__((amdgpu_kernel, amdgpu_flat_work_group_size({bx}, {bx})))
void {symbol}(const kfd_u8 * ag, const kfd_u8 * au, const float * x, float * y,
              const kfd_u8 * ids, const float * bg, const float * bu,
              kfd_u32 N, kfd_u32 n_slots, kfd_u32 x_ne1,
              kfd_u32 glu_op, float alpha, float limit,
              kfd_u64 ids_nb0, kfd_u64 ag_nb2, kfd_u64 au_nb2,
              kfd_u64 x_nb1, kfd_u64 y_nb0, kfd_u64 y_nb1,
              kfd_u64 bg_nb1, kfd_u64 bu_nb1) {{
    KFD_ASSERT_MALL_AUX_SAFE({role_macro}, KFD_AUX_FOR_ROLE({role_macro}));
    KFD_ASSERT_NO_BARE_DLC(KFD_AUX_FOR_ROLE({role_macro}));
    const kfd_u32 tid = __builtin_amdgcn_workitem_id_x();
    const kfd_u32 wid = tid >> 5;
    const kfd_u32 lane = tid & 31u;
    const kfd_u32 slot = __builtin_amdgcn_workgroup_id_y();
    const kfd_u32 row0 = (__builtin_amdgcn_workgroup_id_x() * {wg_waves}u + wid) * 2u;
    if (slot >= n_slots || row0 >= N) return;
    const int has1 = (row0 + 1u) < N;
    const kfd_u32 row1 = has1 ? (row0 + 1u) : row0;

    const kfd_u32 eid = (kfd_u32)*(const int *)(ids + (kfd_u64)slot * ids_nb0);
    const kfd_u8 * pgb = ag + (kfd_u64)eid * ag_nb2;
    const kfd_u8 * pub = au + (kfd_u64)eid * au_nb2;
    const kfd_u64 _row_off64 = (kfd_u64)row0 * {stride_b}ULL;
    const kfd_u64 _rb = (has1 ? {stride_b}ULL : 0ULL) + {raw_stride}ULL;
    const kfd_u32 _rbs = (_rb > 0xffffffffULL) ? 0xffffffffu : (kfd_u32)_rb;
    const __amdgpu_buffer_rsrc_t rg0 = kfd_mk_rsrc(pgb + _row_off64, _rbs);
    const __amdgpu_buffer_rsrc_t ru0 = kfd_mk_rsrc(pub + _row_off64, _rbs);
    const kfd_u32 roff0 = 0u;
    const kfd_u32 roff1 = has1 ? {stride_b}u : 0u;
    const kfd_u32 xs = (slot < x_ne1) ? slot : 0u;
    const float * xp = (const float *)((const kfd_u8 *)x + (kfd_u64)xs * x_nb1);
{sub_d}
    float ag0 = 0.0f, au0 = 0.0f, ag1 = 0.0f, au1 = 0.0f;
    #pragma clang loop unroll(disable)
    for (kfd_u32 g = g0; g < {n_groups}u; g += {groups_per_wave}u) {{
{body_r2}
    }}
    ag0 = kfd_wave_reduce_f32(ag0, lane); au0 = kfd_wave_reduce_f32(au0, lane);
    if (has1) {{ ag1 = kfd_wave_reduce_f32(ag1, lane); au1 = kfd_wave_reduce_f32(au1, lane); }}
    if (lane == 0u) {{
        if (bg) ag0 += *(const float *)((const kfd_u8 *)bg + (kfd_u64)eid * bg_nb1 + (kfd_u64)row0 * 4u);
        if (bu) au0 += *(const float *)((const kfd_u8 *)bu + (kfd_u64)eid * bu_nb1 + (kfd_u64)row0 * 4u);
        *(float *)((kfd_u8 *)y + (kfd_u64)slot * y_nb1 + (kfd_u64)row0 * y_nb0) = kfd_v2_moe_glu_eval(ag0, au0, glu_op, alpha, limit);
        if (has1) {{
            if (bg) ag1 += *(const float *)((const kfd_u8 *)bg + (kfd_u64)eid * bg_nb1 + (kfd_u64)row1 * 4u);
            if (bu) au1 += *(const float *)((const kfd_u8 *)bu + (kfd_u64)eid * bu_nb1 + (kfd_u64)row1 * 4u);
            *(float *)((kfd_u8 *)y + (kfd_u64)slot * y_nb1 + (kfd_u64)row1 * y_nb0) = kfd_v2_moe_glu_eval(ag1, au1, glu_op, alpha, limit);
        }}
    }}
}}
"""

    def call_expr(r_name: str, off_name: str, ge: str) -> str:
        if lanes_per_grp > 1:
            return f"{fn}({r_name}, {off_name} + ({ge}) * {dec.block_bytes}u, sub, xp + ({ge}) * {dec.block_elems}u)"
        return f"{fn}({r_name}, {off_name} + ({ge}) * {dec.block_bytes}u, xp + ({ge}) * {dec.block_elems}u)"

    loop_body = (
        f"        {pair_fn}(rg, ru, roff + (g) * {dec.block_bytes}u, sub, xp + (g) * {dec.block_elems}u, &accg, &accu);"
        if pair_fn
        else (
            f"        accg += {call_expr('rg', 'roff', 'g')};\n"
            f"        __builtin_amdgcn_sched_barrier(0);\n"
            f"        accu += {call_expr('ru', 'roff', 'g')};\n"
            f"        __builtin_amdgcn_sched_barrier(0);"
        )
    )

    sub_decl = (
        f"    const kfd_u32 sub = lane & {lanes_per_grp - 1}u;\n"
        f"    const kfd_u32 g0  = lane >> {lanes_per_grp.bit_length() - 1}u;"
        if lanes_per_grp > 1
        else "    const kfd_u32 g0  = lane;"
    )

    return f"""
/* kfd-v2 fused MoE GLU M=1: fmt={fmt} K={K} stride={stride_b}B role={role} w={wg_waves} */
{_WAVE_REDUCE_HELPER}
{_GLU_HELPER}
__attribute__((amdgpu_kernel, amdgpu_flat_work_group_size({bx}, {bx})))
void {symbol}(const kfd_u8 * ag, const kfd_u8 * au, const float * x, float * y,
              const kfd_u8 * ids, const float * bg, const float * bu,
              kfd_u32 N, kfd_u32 n_slots, kfd_u32 x_ne1,
              kfd_u32 glu_op, float alpha, float limit,
              kfd_u64 ids_nb0, kfd_u64 ag_nb2, kfd_u64 au_nb2,
              kfd_u64 x_nb1, kfd_u64 y_nb0, kfd_u64 y_nb1,
              kfd_u64 bg_nb1, kfd_u64 bu_nb1) {{
    KFD_ASSERT_MALL_AUX_SAFE({role_macro}, KFD_AUX_FOR_ROLE({role_macro}));
    KFD_ASSERT_NO_BARE_DLC(KFD_AUX_FOR_ROLE({role_macro}));
    const kfd_u32 tid = __builtin_amdgcn_workitem_id_x();
    const kfd_u32 wid = tid >> 5;
    const kfd_u32 lane = tid & 31u;
    const kfd_u32 slot = __builtin_amdgcn_workgroup_id_y();
    const kfd_u32 row = __builtin_amdgcn_workgroup_id_x() * {wg_waves}u + wid;
    if (slot >= n_slots || row >= N) return;

    const kfd_u32 eid = (kfd_u32)*(const int *)(ids + (kfd_u64)slot * ids_nb0);
    const kfd_u8 * pg = ag + (kfd_u64)eid * ag_nb2 + (kfd_u64)row * {stride_b}u;
    const kfd_u8 * pu = au + (kfd_u64)eid * au_nb2 + (kfd_u64)row * {stride_b}u;
    const __amdgpu_buffer_rsrc_t rg = kfd_mk_rsrc(pg, {n_groups * dec.block_bytes}u);
    const __amdgpu_buffer_rsrc_t ru = kfd_mk_rsrc(pu, {n_groups * dec.block_bytes}u);
    const kfd_u32 xs = (slot < x_ne1) ? slot : 0u;
    const float * xp = (const float *)((const kfd_u8 *)x + (kfd_u64)xs * x_nb1);
{sub_decl}
    const kfd_u32 roff = 0u;
    float accg = 0.0f, accu = 0.0f;
    for (kfd_u32 g = g0; g < {n_groups}u; g += {groups_per_wave}u) {{
{loop_body}
    }}
    accg = kfd_wave_reduce_f32(accg, lane);
    accu = kfd_wave_reduce_f32(accu, lane);
    if (lane == 0u) {{
        if (bg) accg += *(const float *)((const kfd_u8 *)bg + (kfd_u64)eid * bg_nb1 + (kfd_u64)row * 4u);
        if (bu) accu += *(const float *)((const kfd_u8 *)bu + (kfd_u64)eid * bu_nb1 + (kfd_u64)row * 4u);
        float v = kfd_v2_moe_glu_eval(accg, accu, glu_op, alpha, limit);
        *(float *)((kfd_u8 *)y + (kfd_u64)slot * y_nb1 + (kfd_u64)row * y_nb0) = v;
    }}
}}
"""


def emit_moe_down_wsum_m1(symbol: str, spec: dict[str, Any]) -> str:
    fmt = spec["quant_fmt"]
    dec = get_decoder(fmt)
    K = int(spec["K"])
    if K <= 0 or K % dec.block_elems != 0:
        raise ValueError(f"moe_down {symbol}: K={K} must be positive multiple of {dec.block_elems} for {fmt}")
    n_groups = K // dec.block_elems
    raw_stride = n_groups * dec.block_bytes
    stride_b = int(spec.get("row_stride_b") or raw_stride)
    role = spec.get("mem_role", "STREAM_COLD")
    if role not in ROLE_TO_MACRO:
        raise ValueError(f"moe_down {symbol}: invalid mem_role={role}")
    role_macro = ROLE_TO_MACRO[role]
    aux_sfx = role_aux_suffix(role)
    wg_waves = max(1, min(8, int(spec.get("tile") or 4)))
    rpw = int(spec.get("rpw") or 1)
    if rpw not in (1, 2, 4):
        rpw = 1
    bx = wg_waves * 32

    lanes_per_grp, sb_base = _DEFAULT_LANES.get(fmt, (1, ""))
    groups_per_wave = 32 // lanes_per_grp
    fn = f"{sb_base}_{aux_sfx}" if lanes_per_grp > 1 else f"{dec.dot_group_helper}_{aux_sfx}"

    # Pure-geometry sub-wave packing for moe_down (100% lane util when row < 32 lanes,
    # e.g. q4_k K=512 -> 16 lanes/row => 2 rows/wave, 0 LDS, 0 barrier, zero format branches!).
    lanes_per_row = n_groups * lanes_per_grp
    if rpw in (2, 4) and lanes_per_row * rpw == 32 and lanes_per_row in (8, 16):
        red_fn = "kfd_subwave_reduce_16_f32" if lanes_per_row == 16 else "kfd_subwave_reduce_8_f32"
        row_shift = lanes_per_row.bit_length() - 1
        row_mask = lanes_per_row - 1
        if lanes_per_grp > 1:
            g_expr = f"((lane & {row_mask}u) >> {lanes_per_grp.bit_length() - 1}u)"
            sub_decl = f"    const kfd_u32 sub = lane & {lanes_per_grp - 1}u;\n    const kfd_u32 g0  = {g_expr};"
            call_sub = f"{fn}(ra, g0 * {dec.block_bytes}u, sub, xp + g0 * {dec.block_elems}u)"
        else:
            sub_decl = f"    const kfd_u32 g0  = lane & {row_mask}u;"
            call_sub = f"{fn}(ra, g0 * {dec.block_bytes}u, xp + g0 * {dec.block_elems}u)"
        return f"""
/* kfd-v2 fused MoE DOWN+WSUM M=1 (subwave {rpw}r/wave, {lanes_per_row}L/row, 100% util): fmt={fmt} K={K} stride={stride_b}B role={role} w={wg_waves} */
{_WAVE_REDUCE_HELPER}
__attribute__((amdgpu_kernel, amdgpu_flat_work_group_size({bx}, {bx})))
void {symbol}(const kfd_u8 * as, const float * x, const float * probs, float * y,
              const kfd_u8 * ids, const float * bd, const float * sa,
              kfd_u32 N, kfd_u32 n_slots, kfd_u32 x_ne1, kfd_u32 sa_m,
              kfd_u64 ids_nb0, kfd_u64 as_nb2, kfd_u64 x_nb1,
              kfd_u64 y_nb0, kfd_u64 bd_nb1, kfd_u64 sa_nb0, kfd_u64 sa_nb1) {{
    KFD_ASSERT_MALL_AUX_SAFE({role_macro}, KFD_AUX_FOR_ROLE({role_macro}));
    KFD_ASSERT_NO_BARE_DLC(KFD_AUX_FOR_ROLE({role_macro}));
    const kfd_u32 tid = __builtin_amdgcn_workitem_id_x();
    const kfd_u32 wid = tid >> 5;
    const kfd_u32 lane = tid & 31u;
    const kfd_u32 row = (__builtin_amdgcn_workgroup_id_x() * {wg_waves}u + wid) * {rpw}u + (lane >> {row_shift}u);
    const int valid_row = (row < N);
    const kfd_u32 safe_row = valid_row ? row : 0u;
{sub_decl}
    float total_acc = 0.0f;
    float bias_acc  = 0.0f;
    if (valid_row) {{
        for (kfd_u32 s = 0u; s < n_slots; ++s) {{
            const kfd_u32 eid = (kfd_u32)*(const int *)(ids + (kfd_u64)s * ids_nb0);
            const float p_s = probs[s];
            float sv = 1.0f;
            if (sa && sa_m != 0u) {{
                if (sa_m == 1u) sv = *(const float *)sa;
                else if (sa_m == 2u) sv = *(const float *)((const kfd_u8 *)sa + (kfd_u64)eid * sa_nb0);
                else sv = *(const float *)((const kfd_u8 *)sa + (kfd_u64)eid * sa_nb1 + (kfd_u64)safe_row * sa_nb0);
            }}
            const kfd_u8 * pa = as + (kfd_u64)eid * as_nb2 + (kfd_u64)safe_row * {stride_b}u;
            const __amdgpu_buffer_rsrc_t ra = kfd_mk_rsrc(pa, {n_groups * dec.block_bytes}u);
            const kfd_u32 xs = (s < x_ne1) ? s : 0u;
            const float * xp = (const float *)((const kfd_u8 *)x + (kfd_u64)xs * x_nb1);
            total_acc += (p_s * sv) * {call_sub};
            if ((lane & {row_mask}u) == 0u && bd) {{
                bias_acc += p_s * *(const float *)((const kfd_u8 *)bd + (kfd_u64)eid * bd_nb1 + (kfd_u64)safe_row * 4u);
            }}
        }}
    }}
    float total = {red_fn}(total_acc);
    if ((lane & {row_mask}u) == 0u && valid_row) {{
        total += bias_acc;
        *(float *)((kfd_u8 *)y + (kfd_u64)safe_row * y_nb0) = total;
    }}
}}
"""

    def call_expr(ge: str) -> str:
        if lanes_per_grp > 1:
            return f"{fn}(ra, ({ge}) * {dec.block_bytes}u, sub, xp + ({ge}) * {dec.block_elems}u)"
        return f"{fn}(ra, ({ge}) * {dec.block_bytes}u, xp + ({ge}) * {dec.block_elems}u)"

    sub_decl = (
        f"    const kfd_u32 sub = lane & {lanes_per_grp - 1}u;\n"
        f"    const kfd_u32 g0  = lane >> {lanes_per_grp.bit_length() - 1}u;"
        if lanes_per_grp > 1
        else "    const kfd_u32 g0  = lane;"
    )

    return f"""
/* kfd-v2 fused MoE DOWN+WSUM M=1 (single end DPP reduce, zero per-slot stall!): fmt={fmt} K={K} stride={stride_b}B role={role} w={wg_waves} */
{_WAVE_REDUCE_HELPER}
__attribute__((amdgpu_kernel, amdgpu_flat_work_group_size({bx}, {bx})))
void {symbol}(const kfd_u8 * as, const float * x, const float * probs, float * y,
              const kfd_u8 * ids, const float * bd, const float * sa,
              kfd_u32 N, kfd_u32 n_slots, kfd_u32 x_ne1, kfd_u32 sa_m,
              kfd_u64 ids_nb0, kfd_u64 as_nb2, kfd_u64 x_nb1,
              kfd_u64 y_nb0, kfd_u64 bd_nb1, kfd_u64 sa_nb0, kfd_u64 sa_nb1) {{
    KFD_ASSERT_MALL_AUX_SAFE({role_macro}, KFD_AUX_FOR_ROLE({role_macro}));
    KFD_ASSERT_NO_BARE_DLC(KFD_AUX_FOR_ROLE({role_macro}));
    const kfd_u32 tid = __builtin_amdgcn_workitem_id_x();
    const kfd_u32 wid = tid >> 5;
    const kfd_u32 lane = tid & 31u;
    const kfd_u32 row = __builtin_amdgcn_workgroup_id_x() * {wg_waves}u + wid;
    if (row >= N) return;
{sub_decl}
    // Linearity: sum_s p_s * (sum_lane dot_s) == sum_lane (sum_s p_s * dot_s)
    // -> ONE single DPP wave reduce after ALL slots instead of n_slots serial reduces!
    float total_acc = 0.0f;
    float bias_acc  = 0.0f;
    for (kfd_u32 s = 0u; s < n_slots; ++s) {{
        const kfd_u32 eid = (kfd_u32)*(const int *)(ids + (kfd_u64)s * ids_nb0);
        const float p_s = probs[s];
        float sv = 1.0f;
        if (sa && sa_m != 0u) {{
            if (sa_m == 1u) sv = *(const float *)sa;
            else if (sa_m == 2u) sv = *(const float *)((const kfd_u8 *)sa + (kfd_u64)eid * sa_nb0);
            else sv = *(const float *)((const kfd_u8 *)sa + (kfd_u64)eid * sa_nb1 + (kfd_u64)row * sa_nb0);
        }}
        const kfd_u8 * pa = as + (kfd_u64)eid * as_nb2 + (kfd_u64)row * {stride_b}u;
        const __amdgpu_buffer_rsrc_t ra = kfd_mk_rsrc(pa, {n_groups * dec.block_bytes}u);
        const kfd_u32 xs = (s < x_ne1) ? s : 0u;
        const float * xp = (const float *)((const kfd_u8 *)x + (kfd_u64)xs * x_nb1);
        float acc = 0.0f;
        for (kfd_u32 g = g0; g < {n_groups}u; g += {groups_per_wave}u) {{
            acc += {call_expr('g')};
        }}
        total_acc += (p_s * sv) * acc;
        if (lane == 0u && bd) {{
            bias_acc += p_s * *(const float *)((const kfd_u8 *)bd + (kfd_u64)eid * bd_nb1 + (kfd_u64)row * 4u);
        }}
    }}
    float total = kfd_wave_reduce_f32(total_acc, lane);
    if (lane == 0u) {{
        total += bias_acc;
        *(float *)((kfd_u8 *)y + (kfd_u64)row * y_nb0) = total;
    }}
}}
"""
