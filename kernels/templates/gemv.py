"""Clean, zero-format-branch GEMV template driven purely by physical scan parameters.

Single unified loop for ALL GGUF formats (zero `if fmt == ...`!).
Per-shape specialization comes strictly from external scan parameters:
  - quant_fmt    (selects uniform QuantDecoder interface from quant_decoders.py)
  - mem_role     (MALL_PIN=aux 2, STREAM_COLD=aux 6, NORMAL=aux 0)
  - row_stride_b (raw or KFD_REPACK padded stride)
  - tile         (waves_per_wg in {1, 2, 4, 8})
  - unroll       (ILP unroll factor along K in {1, 2, 4})
"""

from __future__ import annotations

from typing import Any

from quant_decoders import get_decoder, role_aux_suffix

ROLE_TO_MACRO = {
    "NORMAL": "KFD_ROLE_NORMAL",
    "MALL_PIN": "KFD_ROLE_MALL_PIN",
    "STREAM_DLC": "KFD_ROLE_STREAM_DLC",
    "STREAM_COLD": "KFD_ROLE_STREAM_COLD",
}

# Pure geometry descriptor: how many lanes cooperate on one quant group.
# Adding a format means adding 1 entry in quant_decoders.py — zero edits here.
_DEFAULT_LANES = {
    "q4_k":    (8, "kfd_dot_q4_k_sb8"),
    "q5_k":    (8, "kfd_dot_q5_k_sb8"),
    "q6_k":    (8, "kfd_dot_q6_k_sb8"),
    "iq4_xs":  (8, "kfd_dot_iq4_xs_sb8"),
    "q2_k":    (8, "kfd_dot_q2_k_sb8"),
    "q3_k":    (8, "kfd_dot_q3_k_sb8"),
    "tq2_0":   (8, "kfd_dot_tq2_0_sb8"),
    "tq1_0":   (8, "kfd_dot_tq1_0_sb8"),
    "iq2_xxs": (8, "kfd_dot_iq2_xxs_sb8"),
    "iq2_xs":  (8, "kfd_dot_iq2_xs_sb8"),
    "iq2_s":   (8, "kfd_dot_iq2_s_sb8"),
    "iq3_xxs": (8, "kfd_dot_iq3_xxs_sb8"),
    "iq3_s":   (8, "kfd_dot_iq3_s_sb8"),
    "iq1_s":   (8, "kfd_dot_iq1_s_sb8"),
    "iq1_m":   (8, "kfd_dot_iq1_m_sb8"),
    "nvfp4":   (4, "kfd_dot_nvfp4_sb4"),
    "q1_0":    (4, "kfd_dot_q1_0_sb4"),
    "q2_0":    (2, "kfd_dot_q2_0_sb2"),
    "ptq1_0":  (4, "kfd_dot_ptq1_0_sb4"),
}

_WAVE_REDUCE_HELPER = """
#ifndef _KFD_WAVE_REDUCE_F32_
#define _KFD_WAVE_REDUCE_F32_
static inline __attribute__((always_inline)) float kfd_wave_reduce_f32(float v, kfd_u32 lane) {
    (void)lane;
    float t;
    __asm__("v_add_f32_dpp %0, %1, %1 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf" : "=v"(t) : "v"(v));
    __asm__("v_add_f32_dpp %0, %1, %1 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf" : "=v"(v) : "v"(t));
    __asm__("v_add_f32_dpp %0, %1, %1 row_half_mirror row_mask:0xf bank_mask:0xf" : "=v"(t) : "v"(v));
    __asm__("v_add_f32_dpp %0, %1, %1 row_mirror row_mask:0xf bank_mask:0xf" : "=v"(v) : "v"(t));
    __asm__("v_permlanex16_b32 %0, %1, 0, 0" : "=v"(t) : "v"(v));
    return v + t;
}
static inline __attribute__((always_inline)) float kfd_subwave_reduce_16_f32(float v) {
    float t;
    __asm__("v_add_f32_dpp %0, %1, %1 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf" : "=v"(t) : "v"(v));
    __asm__("v_add_f32_dpp %0, %1, %1 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf" : "=v"(v) : "v"(t));
    __asm__("v_add_f32_dpp %0, %1, %1 row_half_mirror row_mask:0xf bank_mask:0xf" : "=v"(t) : "v"(v));
    __asm__("v_add_f32_dpp %0, %1, %1 row_mirror row_mask:0xf bank_mask:0xf" : "=v"(v) : "v"(t));
    return v;
}
static inline __attribute__((always_inline)) float kfd_subwave_reduce_8_f32(float v) {
    float t;
    __asm__("v_add_f32_dpp %0, %1, %1 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf" : "=v"(t) : "v"(v));
    __asm__("v_add_f32_dpp %0, %1, %1 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf" : "=v"(v) : "v"(t));
    __asm__("v_add_f32_dpp %0, %1, %1 row_half_mirror row_mask:0xf bank_mask:0xf" : "=v"(t) : "v"(v));
    return t;
}
static inline __attribute__((always_inline)) float kfd_subwave_reduce_4_f32(float v) {
    float t;
    __asm__("v_add_f32_dpp %0, %1, %1 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf" : "=v"(t) : "v"(v));
    __asm__("v_add_f32_dpp %0, %1, %1 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf" : "=v"(v) : "v"(t));
    return v;
}
#endif
"""

# Pure two-phase b128 load/dot helpers (allows issuing P=4/8 weight loads BEFORE s_waitcnt!).
_B128_PIPE_DOT = {
    "bf16": """static inline float _kfd_pdot_bf16(kfd_u32x4 w, const float * x) {
    const kfd_f32x4 * xp = (const kfd_f32x4 *)x;
    kfd_f32x4 x0 = xp[0], x1 = xp[1];
    float a = 0.0f;
    a += kfd_bf16_to_f32((kfd_u16)w[0]) * x0[0] + kfd_bf16_to_f32((kfd_u16)(w[0]>>16)) * x0[1];
    a += kfd_bf16_to_f32((kfd_u16)w[1]) * x0[2] + kfd_bf16_to_f32((kfd_u16)(w[1]>>16)) * x0[3];
    a += kfd_bf16_to_f32((kfd_u16)w[2]) * x1[0] + kfd_bf16_to_f32((kfd_u16)(w[2]>>16)) * x1[1];
    a += kfd_bf16_to_f32((kfd_u16)w[3]) * x1[2] + kfd_bf16_to_f32((kfd_u16)(w[3]>>16)) * x1[3];
    return a;
}""",
    "f16": """static inline float _kfd_pdot_f16(kfd_u32x4 w, const float * x) {
    const kfd_f32x4 * xp = (const kfd_f32x4 *)x;
    kfd_f32x4 x0 = xp[0], x1 = xp[1];
    float a = 0.0f;
    a += kfd_f16_to_f32((kfd_u16)w[0]) * x0[0] + kfd_f16_to_f32((kfd_u16)(w[0]>>16)) * x0[1];
    a += kfd_f16_to_f32((kfd_u16)w[1]) * x0[2] + kfd_f16_to_f32((kfd_u16)(w[1]>>16)) * x0[3];
    a += kfd_f16_to_f32((kfd_u16)w[2]) * x1[0] + kfd_f16_to_f32((kfd_u16)(w[2]>>16)) * x1[1];
    a += kfd_f16_to_f32((kfd_u16)w[3]) * x1[2] + kfd_f16_to_f32((kfd_u16)(w[3]>>16)) * x1[3];
    return a;
}""",
    "f32": """static inline float _kfd_pdot_f32(kfd_u32x4 w, const float * x) {
    kfd_f32x4 xv = *(const kfd_f32x4 *)x;
    union { kfd_u32 u; float f; } u0={w[0]}, u1={w[1]}, u2={w[2]}, u3={w[3]};
    return u0.f * xv[0] + u1.f * xv[1] + u2.f * xv[2] + u3.f * xv[3];
}""",
}


def emit_gemv(symbol: str, spec: dict[str, Any]) -> str:
    fmt = spec["quant_fmt"]
    dec = get_decoder(fmt)
    K = int(spec["K"])
    if K <= 0 or K % dec.block_elems != 0:
        raise ValueError(f"gemv {symbol}: K={K} must be positive multiple of {dec.block_elems} for {fmt}")
    n_groups = K // dec.block_elems
    raw_stride = n_groups * dec.block_bytes
    stride_b = int(spec.get("row_stride_b") or raw_stride)
    if stride_b < raw_stride:
        raise ValueError(f"gemv {symbol}: row_stride_b={stride_b} < raw_stride={raw_stride}")
    role = spec.get("mem_role", "STREAM_COLD")
    if role not in ROLE_TO_MACRO:
        raise ValueError(f"gemv {symbol}: invalid mem_role={role}")
    role_macro = ROLE_TO_MACRO[role]
    aux_sfx = role_aux_suffix(role)

    wg_waves = max(1, min(8, int(spec.get("tile") or 4)))
    unroll = int(spec.get("unroll") or 1)
    if unroll not in (1, 2, 4, 8):
        unroll = 1
    rpw = int(spec.get("rpw") or 1)
    if rpw not in (1, 2, 4):
        rpw = 1
    coop = int(spec.get("coop") or 0)
    if coop:
        rpw = 1
    bx = wg_waves * 32

    lanes_per_grp, sb_base = _DEFAULT_LANES.get(fmt, (1, ""))
    groups_per_wave = 32 // lanes_per_grp
    fn = f"{sb_base}_{aux_sfx}" if lanes_per_grp > 1 else f"{dec.dot_group_helper}_{aux_sfx}"

    # Pure-geometry sub-wave packing: when a full row needs strictly fewer than 32 lanes
    # (e.g. q6_k K=256 -> 8 lanes/row => 4 rows/wave, q8_0 K=512 -> 16 lanes/row => 2 rows/wave),
    # pack `sub_rpw` independent rows per wave32 with 100% lane utilization, 0 LDS, 0 barrier!
    # Triggered via rpw == sub_rpw and coop == 0 (zero format branches!).
    lanes_per_row = n_groups * lanes_per_grp
    if (not coop and rpw in (2, 4) and lanes_per_row * rpw == 32 and
            (lanes_per_row in (8, 16))):
        red_fn = "kfd_subwave_reduce_16_f32" if lanes_per_row == 16 else "kfd_subwave_reduce_8_f32"
        row_shift = lanes_per_row.bit_length() - 1
        row_mask = lanes_per_row - 1
        if lanes_per_grp > 1:
            g_expr = f"((lane & {row_mask}u) >> {lanes_per_grp.bit_length() - 1}u)"
            sub_decl = f"    const kfd_u32 sub = lane & {lanes_per_grp - 1}u;\n    const kfd_u32 g0  = {g_expr};"
            call_sub = f"{fn}(r_w, row_off + g0 * {dec.block_bytes}u, sub, x + g0 * {dec.block_elems}u)"
        else:
            sub_decl = f"    const kfd_u32 g0  = lane & {row_mask}u;"
            call_sub = f"{fn}(r_w, row_off + g0 * {dec.block_bytes}u, x + g0 * {dec.block_elems}u)"
        return f"""
/* kfd-v2 scanned GEMV (subwave {rpw}r/wave, {lanes_per_row}L/row, 100% util): fmt={fmt} K={K} stride={stride_b}B role={role} w={wg_waves} */
{_WAVE_REDUCE_HELPER}
__attribute__((amdgpu_kernel, amdgpu_flat_work_group_size({bx}, {bx})))
void {symbol}(const kfd_u8 * W, const float * x, float * y, const float * add_p, kfd_u32 N) {{
    KFD_ASSERT_MALL_AUX_SAFE({role_macro}, KFD_AUX_FOR_ROLE({role_macro}));
    KFD_ASSERT_NO_BARE_DLC(KFD_AUX_FOR_ROLE({role_macro}));
    const kfd_u32 tid = __builtin_amdgcn_workitem_id_x();
    const kfd_u32 wid = tid >> 5;
    const kfd_u32 lane = tid & 31u;
    const kfd_u32 row = (__builtin_amdgcn_workgroup_id_x() * {wg_waves}u + wid) * {rpw}u + (lane >> {row_shift}u);
    const kfd_u32 row_off = row * {stride_b}u;
    const kfd_u64 _wb = (kfd_u64)N * {stride_b}ULL;
    const __amdgpu_buffer_rsrc_t r_w = kfd_mk_rsrc(W, (_wb > 0xffffffffULL) ? 0xffffffffu : (kfd_u32)_wb);
{sub_decl}
    float acc = 0.0f;
    if (row < N) {{
        acc = {call_sub};
    }}
    acc = {red_fn}(acc);
    if ((lane & {row_mask}u) == 0u && row < N) y[row] = add_p ? (acc + add_p[row]) : acc;
}}
"""

    # Multi-wave cooperative row path (coop=1: entire WG of `wg_waves` waves cooperates on 1 row,
    # reduces in 8-32B LDS, zero global atomics, zero format branches!).
    if coop:
        eff_unroll = 4 if unroll >= 4 else 1
        total_groups = wg_waves * groups_per_wave
        step = eff_unroll * total_groups
        tail_guard = f"(g + {(eff_unroll - 1) * total_groups}u) < {n_groups}u"
        def c_expr(ge: str) -> str:
            if lanes_per_grp > 1:
                return f"{fn}(r_w, row_off + ({ge}) * {dec.block_bytes}u, sub, x + ({ge}) * {dec.block_elems}u)"
            return f"{fn}(r_w, row_off + ({ge}) * {dec.block_bytes}u, x + ({ge}) * {dec.block_elems}u)"
        acc_decls = ", ".join(f"acc{u} = 0.0f" for u in range(eff_unroll))
        unroll_body = "\n".join(
            f"        acc{u} += {c_expr(f'g + {u * total_groups}u')};" for u in range(eff_unroll)
        )
        acc_sum = " + ".join(f"acc{u}" for u in range(eff_unroll))
        sub_decl = (
            f"    const kfd_u32 sub = lane & {lanes_per_grp - 1}u;\n"
            f"    const kfd_u32 g0  = wid * {groups_per_wave}u + (lane >> {lanes_per_grp.bit_length() - 1}u);"
            if lanes_per_grp > 1
            else f"    const kfd_u32 g0  = wid * {groups_per_wave}u + lane;"
        )
        return f"""
/* kfd-v2 scanned GEMV (coop=1, {wg_waves}w/row): fmt={fmt} K={K} stride={stride_b}B role={role} u={eff_unroll} */
{_WAVE_REDUCE_HELPER}
__attribute__((amdgpu_kernel, amdgpu_flat_work_group_size({bx}, {bx})))
void {symbol}(const kfd_u8 * W, const float * x, float * y, const float * add_p, kfd_u32 N) {{
    KFD_ASSERT_MALL_AUX_SAFE({role_macro}, KFD_AUX_FOR_ROLE({role_macro}));
    KFD_ASSERT_NO_BARE_DLC(KFD_AUX_FOR_ROLE({role_macro}));
    KFD_ASSERT_LDS_BUDGET({wg_waves * 4});
    __attribute__((address_space(3))) static float s_part[{wg_waves}];
    const kfd_u32 tid = __builtin_amdgcn_workitem_id_x();
    const kfd_u32 wid = tid >> 5;
    const kfd_u32 lane = tid & 31u;
    const kfd_u32 row = __builtin_amdgcn_workgroup_id_x();
    if (row >= N) return;

    const kfd_u32 row_off = row * {stride_b}u;
    const kfd_u64 _wb = (kfd_u64)N * {stride_b}ULL;
    const __amdgpu_buffer_rsrc_t r_w = kfd_mk_rsrc(W, (_wb > 0xffffffffULL) ? 0xffffffffu : (kfd_u32)_wb);
{sub_decl}
    float {acc_decls};
    kfd_u32 g = g0;
    for (; {tail_guard}; g += {step}u) {{
{unroll_body}
    }}
    for (; g < {n_groups}u; g += {total_groups}u) {{
        acc0 += {c_expr('g')};
    }}
    float acc = kfd_wave_reduce_f32({acc_sum}, lane);
    if (lane == 0u) s_part[wid] = acc;
    KFD_LDS_BARRIER();
    if (tid == 0u) {{
        float tot = 0.0f;
        #pragma unroll
        for (kfd_u32 i = 0; i < {wg_waves}u; ++i) tot += s_part[i];
        y[row] = add_p ? (tot + add_p[row]) : tot;
    }}
}}
"""

    # Two-phase pipelined b128 path (issues ALL `unroll` loads in flight before waitcnt!)
    if fmt in _B128_PIPE_DOT and dec.block_bytes == 16 and unroll in (4, 8) and rpw == 1:
        pdot_fn = f"_kfd_pdot_{fmt}"
        step = unroll * 32
        tail_guard = f"(g + {(unroll - 1) * 32}u) < {n_groups}u"
        return f"""
/* kfd-v2 scanned GEMV (pipe={unroll}, rpw=1): fmt={fmt} K={K} stride={stride_b}B role={role} w={wg_waves} */
{_WAVE_REDUCE_HELPER}
#ifndef _KFD_PDOT_{fmt.upper()}_
#define _KFD_PDOT_{fmt.upper()}_
{_B128_PIPE_DOT[fmt]}
#endif
__attribute__((amdgpu_kernel, amdgpu_flat_work_group_size({bx}, {bx})))
void {symbol}(const kfd_u8 * W, const float * x, float * y, const float * add_p, kfd_u32 N) {{
    KFD_ASSERT_MALL_AUX_SAFE({role_macro}, KFD_AUX_FOR_ROLE({role_macro}));
    KFD_ASSERT_NO_BARE_DLC(KFD_AUX_FOR_ROLE({role_macro}));
    const kfd_u32 tid = __builtin_amdgcn_workitem_id_x();
    const kfd_u32 wid = tid >> 5;
    const kfd_u32 lane = tid & 31u;
    const kfd_u32 row = __builtin_amdgcn_workgroup_id_x() * {wg_waves}u + wid;
    if (row >= N) return;

    const kfd_u32 row_off = row * {stride_b}u;
    const kfd_u64 _wb = (kfd_u64)N * {stride_b}ULL;
    const __amdgpu_buffer_rsrc_t r_w = kfd_mk_rsrc(W, (_wb > 0xffffffffULL) ? 0xffffffffu : (kfd_u32)_wb);
    float acc = 0.0f;
    kfd_u32 g = lane;
    for (; {tail_guard}; g += {step}u) {{
        kfd_u32x4 wv[{unroll}];
        _Pragma("unroll")
        for (int p = 0; p < {unroll}; ++p) {{
            wv[p] = kfd_ld_b128_{aux_sfx}(r_w, row_off + (g + (kfd_u32)(p * 32)) * 16u);
        }}
        _Pragma("unroll")
        for (int p = 0; p < {unroll}; ++p) {{
            acc += {pdot_fn}(wv[p], x + (g + (kfd_u32)(p * 32)) * {dec.block_elems}u);
        }}
    }}
    for (; g < {n_groups}u; g += 32u) {{
        kfd_u32x4 w = kfd_ld_b128_{aux_sfx}(r_w, row_off + g * 16u);
        acc += {pdot_fn}(w, x + g * {dec.block_elems}u);
    }}
    acc = kfd_wave_reduce_f32(acc, lane);
    if (lane == 0u) y[row] = add_p ? (acc + add_p[row]) : acc;
}}
"""

    # Multi-row hoisted load path (rpw in {2, 4}, all R weight loads in flight before waitcnt!)
    if fmt in _B128_PIPE_DOT and dec.block_bytes == 16 and rpw in (2, 4):
        pdot_fn = f"_kfd_pdot_{fmt}"
        acc_decls = ", ".join(f"a{r} = 0.0f" for r in range(rpw))
        loads_r = "\n".join(
            f"        kfd_u32x4 w{r} = (kfd_u32x4)__builtin_amdgcn_raw_buffer_load_b128(r_w, (int)co, {r * stride_b}, KFD_AUX_FOR_ROLE({role_macro}));"
            for r in range(rpw)
        )
        dots_r = "\n".join(f"        a{r} += {pdot_fn}(w{r}, xp);" for r in range(rpw))
        red_r = "\n".join(f"        a{r} = kfd_wave_reduce_f32(a{r}, lane);" for r in range(rpw))
        st_r = " ".join(f"y[r0 + {r}u] = add_p ? (a{r} + add_p[r0 + {r}u]) : a{r};" for r in range(rpw))
        return f"""
/* kfd-v2 scanned GEMV (rpw={rpw}): fmt={fmt} K={K} stride={stride_b}B role={role} w={wg_waves} */
{_WAVE_REDUCE_HELPER}
#ifndef _KFD_PDOT_{fmt.upper()}_
#define _KFD_PDOT_{fmt.upper()}_
{_B128_PIPE_DOT[fmt]}
#endif
__attribute__((amdgpu_kernel, amdgpu_flat_work_group_size({bx}, {bx})))
void {symbol}(const kfd_u8 * W, const float * x, float * y, const float * add_p, kfd_u32 N) {{
    KFD_ASSERT_MALL_AUX_SAFE({role_macro}, KFD_AUX_FOR_ROLE({role_macro}));
    KFD_ASSERT_NO_BARE_DLC(KFD_AUX_FOR_ROLE({role_macro}));
    const kfd_u32 tid = __builtin_amdgcn_workitem_id_x();
    const kfd_u32 wid = tid >> 5;
    const kfd_u32 lane = tid & 31u;
    const kfd_u32 r0 = (__builtin_amdgcn_workgroup_id_x() * {wg_waves}u + wid) * {rpw}u;
    if (r0 >= N) return;
    const kfd_u64 _wb = (kfd_u64)N * {stride_b}ULL;
    const __amdgpu_buffer_rsrc_t r_w = kfd_mk_rsrc(W, (_wb > 0xffffffffULL) ? 0xffffffffu : (kfd_u32)_wb);
    if (r0 + {rpw - 1}u < N) {{
        const kfd_u32 ro = r0 * {stride_b}u;
        float {acc_decls};
        for (kfd_u32 g = lane; g < {n_groups}u; g += 32u) {{
            kfd_u32 co = ro + g * 16u;
{loads_r}
            const float * xp = x + g * {dec.block_elems}u;
{dots_r}
        }}
{red_r}
        if (lane == 0u) {{ {st_r} }}
    }} else {{
        for (kfd_u32 rr = r0; rr < N; ++rr) {{
            float acc = 0.0f;
            for (kfd_u32 g = lane; g < {n_groups}u; g += 32u) {{
                acc += {dec.dot_group_helper}_{aux_sfx}(r_w, rr * {stride_b}u + g * 16u, x + g * {dec.block_elems}u);
            }}
            acc = kfd_wave_reduce_f32(acc, lane);
            if (lane == 0u) y[rr] = add_p ? (acc + add_p[rr]) : acc;
        }}
    }}
}}
"""
    if unroll == 8:
        unroll = 4

    def call_expr(g_expr: str) -> str:
        if lanes_per_grp > 1:
            return f"{fn}(r_w, row_off + ({g_expr}) * {dec.block_bytes}u, sub, x + ({g_expr}) * {dec.block_elems}u)"
        return f"{fn}(r_w, row_off + ({g_expr}) * {dec.block_bytes}u, x + ({g_expr}) * {dec.block_elems}u)"

    # Emit pure ILP unrolled loop (no format branches!)
    acc_decls = ", ".join(f"acc{u} = 0.0f" for u in range(unroll))
    unroll_body = "\n".join(
        f"        acc{u} += {call_expr(f'g + {u * groups_per_wave}u')};" for u in range(unroll)
    )
    acc_sum = " + ".join(f"acc{u}" for u in range(unroll))
    step = unroll * groups_per_wave
    tail_guard = f"(g + {(unroll - 1) * groups_per_wave}u) < {n_groups}u"

    sub_decl = (
        f"    const kfd_u32 sub = lane & {lanes_per_grp - 1}u;\n"
        f"    const kfd_u32 g0  = lane >> {lanes_per_grp.bit_length() - 1}u;"
        if lanes_per_grp > 1
        else "    const kfd_u32 g0  = lane;"
    )

    return f"""
/* kfd-v2 scanned GEMV: fmt={fmt} K={K} stride={stride_b}B role={role} w={wg_waves} u={unroll} */
{_WAVE_REDUCE_HELPER}
__attribute__((amdgpu_kernel, amdgpu_flat_work_group_size({bx}, {bx})))
void {symbol}(const kfd_u8 * W, const float * x, float * y, const float * add_p, kfd_u32 N) {{
    KFD_ASSERT_MALL_AUX_SAFE({role_macro}, KFD_AUX_FOR_ROLE({role_macro}));
    KFD_ASSERT_NO_BARE_DLC(KFD_AUX_FOR_ROLE({role_macro}));
    const kfd_u32 tid = __builtin_amdgcn_workitem_id_x();
    const kfd_u32 wid = tid >> 5;
    const kfd_u32 lane = tid & 31u;
    const kfd_u32 row = __builtin_amdgcn_workgroup_id_x() * {wg_waves}u + wid;
    if (row >= N) return;

    const kfd_u32 row_off = row * {stride_b}u;
    const kfd_u64 _wb = (kfd_u64)N * {stride_b}ULL;
    const __amdgpu_buffer_rsrc_t r_w = kfd_mk_rsrc(W, (_wb > 0xffffffffULL) ? 0xffffffffu : (kfd_u32)_wb);
{sub_decl}
    float {acc_decls};
    kfd_u32 g = g0;
    for (; {tail_guard}; g += {step}u) {{
{unroll_body}
    }}
    for (; g < {n_groups}u; g += {groups_per_wave}u) {{
        acc0 += {call_expr('g')};
    }}
    float acc = kfd_wave_reduce_f32({acc_sum}, lane);
    if (lane == 0u) y[row] = add_p ? (acc + add_p[row]) : acc;
}}
"""
