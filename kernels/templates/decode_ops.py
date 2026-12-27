"""Clean, branch-free kfd-v2 decode utility templates (mem_contract.h safe, DPP reduce).

Covers the non-GEMV hot decode ops:
  - emit_rms_norm_mul_f32 : fused RMSNorm + weight multiply (MALL_PIN / STREAM_COLD, b128 + DPP)
  - emit_copy_f32_v4      : vectorized b128 copy
  - emit_get_rows_f32_v4  : vectorized b128 embedding lookup
"""

from __future__ import annotations

from typing import Any

from templates.gemv import ROLE_TO_MACRO, _WAVE_REDUCE_HELPER


def emit_rms_norm_mul_f32(symbol: str, spec: dict[str, Any]) -> str:
    role = spec.get("mem_role", "MALL_PIN")
    if role not in ROLE_TO_MACRO:
        raise ValueError(f"rms_norm_mul {symbol}: invalid mem_role={role}")
    role_macro = ROLE_TO_MACRO[role]
    wg_waves = max(1, min(8, int(spec.get("tile") or 8)))
    bx = wg_waves * 32
    exact_1x = bool(spec.get("exact_1x", False))
    if exact_1x:
        # Ultra-fast 1-pass exact 1x f32x4/thread (e.g. cols == 1024, bx=256):
        # 1 load(x), 1 load(w) in parallel, DPP + LDS(32B), 1 store(y). ZERO second read of x!
        return f"""
/* kfd-v2 RMSNorm + Mul (1-pass reg-cached exact 1x f32x4, DPP): role={role} w={wg_waves} */
{_WAVE_REDUCE_HELPER}
__attribute__((amdgpu_kernel, amdgpu_flat_work_group_size({bx}, {bx})))
void {symbol}(const float * x, const float * w, float * y,
              kfd_u32 cols, kfd_u32 rows, float eps, float inv_cols,
              kfd_u64 x_nb1, kfd_u64 y_nb1) {{
    KFD_ASSERT_MALL_AUX_SAFE({role_macro}, KFD_AUX_FOR_ROLE({role_macro}));
    KFD_ASSERT_NO_BARE_DLC(KFD_AUX_FOR_ROLE({role_macro}));
    KFD_ASSERT_LDS_BUDGET({wg_waves * 4});
    (void)cols;
    __attribute__((address_space(3))) static float s_sum[{wg_waves}];
    const kfd_u32 tid = __builtin_amdgcn_workitem_id_x();
    const kfd_u32 wid = tid >> 5;
    const kfd_u32 lane = tid & 31u;
    const kfd_u32 row = __builtin_amdgcn_workgroup_id_x();
    if (row >= rows) return;
    const kfd_f32x4 * xv = (const kfd_f32x4 *)((const kfd_u8 *)x + (kfd_u64)row * x_nb1);
    kfd_f32x4 * yv = (kfd_f32x4 *)((kfd_u8 *)y + (kfd_u64)row * y_nb1);
    kfd_f32x4 v = xv[tid];
    kfd_f32x4 ww = ((const kfd_f32x4 *)w)[tid];
    float ss = (v[0] * v[0] + v[1] * v[1]) + (v[2] * v[2] + v[3] * v[3]);
    ss = kfd_wave_reduce_f32(ss, lane);
    if (lane == 0u) s_sum[wid] = ss;
    __builtin_amdgcn_s_barrier();
    float tot = 0.0f;
    #pragma unroll
    for (kfd_u32 i = 0u; i < {wg_waves}u; ++i) tot += s_sum[i];
    float inv = __builtin_amdgcn_rsqf(tot * inv_cols + eps);
    kfd_f32x4 o = {{v[0] * inv * ww[0], v[1] * inv * ww[1], v[2] * inv * ww[2], v[3] * inv * ww[3]}};
    yv[tid] = o;
}}
"""
    return f"""
/* kfd-v2 RMSNorm + Mul (DPP + f32x4): role={role} w={wg_waves} */
{_WAVE_REDUCE_HELPER}
__attribute__((amdgpu_kernel, amdgpu_flat_work_group_size({bx}, {bx})))
void {symbol}(const float * x, const float * w, float * y,
              kfd_u32 cols, kfd_u32 rows, float eps, float inv_cols,
              kfd_u64 x_nb1, kfd_u64 y_nb1) {{
    KFD_ASSERT_MALL_AUX_SAFE({role_macro}, KFD_AUX_FOR_ROLE({role_macro}));
    KFD_ASSERT_NO_BARE_DLC(KFD_AUX_FOR_ROLE({role_macro}));
    KFD_ASSERT_LDS_BUDGET({wg_waves * 4});
    __attribute__((address_space(3))) static float s_sum[{wg_waves}];
    const kfd_u32 tid = __builtin_amdgcn_workitem_id_x();
    const kfd_u32 wid = tid >> 5;
    const kfd_u32 lane = tid & 31u;
    const kfd_u32 row = __builtin_amdgcn_workgroup_id_x();
    if (row >= rows) return;
    const float * xr = (const float *)((const kfd_u8 *)x + (kfd_u64)row * x_nb1);
    float * yr = (float *)((kfd_u8 *)y + (kfd_u64)row * y_nb1);
    const kfd_u32 cols4 = cols >> 2;
    const kfd_f32x4 * xv = (const kfd_f32x4 *)xr;
    const kfd_f32x4 * wv = (const kfd_f32x4 *)w;
    kfd_f32x4 * yv = (kfd_f32x4 *)yr;
    float ss = 0.0f;
    for (kfd_u32 i = tid; i < cols4; i += {bx}u) {{
        kfd_f32x4 v = xv[i];
        ss += (v[0] * v[0] + v[1] * v[1]) + (v[2] * v[2] + v[3] * v[3]);
    }}
    ss = kfd_wave_reduce_f32(ss, lane);
    if (lane == 0u) s_sum[wid] = ss;
    __builtin_amdgcn_s_barrier();
    float tot = 0.0f;
    #pragma unroll
    for (kfd_u32 i = 0u; i < {wg_waves}u; ++i) tot += s_sum[i];
    float inv = __builtin_amdgcn_rsqf(tot * inv_cols + eps);
    for (kfd_u32 i = tid; i < cols4; i += {bx}u) {{
        kfd_f32x4 v = xv[i];
        kfd_f32x4 ww = wv[i];
        kfd_f32x4 o = {{v[0] * inv * ww[0], v[1] * inv * ww[1], v[2] * inv * ww[2], v[3] * inv * ww[3]}};
        yv[i] = o;
    }}
}}
"""


def emit_copy_f32_v4(symbol: str, spec: dict[str, Any]) -> str:
    role = spec.get("mem_role", "MALL_PIN")
    role_macro = ROLE_TO_MACRO[role]
    bx = max(32, min(256, int(spec.get("tile") or 256)))
    return f"""
/* kfd-v2 vectorized b128 copy: role={role} bx={bx} */
__attribute__((amdgpu_kernel, amdgpu_flat_work_group_size({bx}, {bx})))
void {symbol}(const kfd_u32 * src, kfd_u32 * dst, kfd_u32 n_v4) {{
    KFD_ASSERT_MALL_AUX_SAFE({role_macro}, KFD_AUX_FOR_ROLE({role_macro}));
    KFD_ASSERT_NO_BARE_DLC(KFD_AUX_FOR_ROLE({role_macro}));
    const kfd_u32 idx = __builtin_amdgcn_workgroup_id_x() * {bx}u + __builtin_amdgcn_workitem_id_x();
    if (idx < n_v4) {{
        const __amdgpu_buffer_rsrc_t r = kfd_mk_rsrc(src, n_v4 * 16u);
        ((kfd_u32x4 *)dst)[idx] = kfd_load_role_b128({role_macro}, r, idx * 16u, 0u);
    }}
}}
"""


def emit_get_rows_f32_v4(symbol: str, spec: dict[str, Any]) -> str:
    role = spec.get("mem_role", "MALL_PIN")
    role_macro = ROLE_TO_MACRO[role]
    bx = max(32, min(256, int(spec.get("tile") or 128)))
    return f"""
/* kfd-v2 vectorized get_rows f32: role={role} bx={bx} */
__attribute__((amdgpu_kernel, amdgpu_flat_work_group_size({bx}, {bx})))
void {symbol}(const float * src, const int * idx_p, float * dst,
              kfd_u32 cols_v4, kfd_u32 n_tok, kfd_u64 src_nb1, kfd_u64 dst_nb1) {{
    KFD_ASSERT_MALL_AUX_SAFE({role_macro}, KFD_AUX_FOR_ROLE({role_macro}));
    KFD_ASSERT_NO_BARE_DLC(KFD_AUX_FOR_ROLE({role_macro}));
    const kfd_u32 tok = __builtin_amdgcn_workgroup_id_y();
    const kfd_u32 c = __builtin_amdgcn_workgroup_id_x() * {bx}u + __builtin_amdgcn_workitem_id_x();
    if (tok >= n_tok || c >= cols_v4) return;
    const kfd_u64 row = (kfd_u64)(kfd_u32)idx_p[tok];
    const kfd_u32x4 * s = (const kfd_u32x4 *)((const kfd_u8 *)src + row * src_nb1);
    kfd_u32x4 * d = (kfd_u32x4 *)((kfd_u8 *)dst + (kfd_u64)tok * dst_nb1);
    d[c] = s[c];
}}
"""
