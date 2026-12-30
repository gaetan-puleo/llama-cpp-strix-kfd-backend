"""Ultra-specialized FlashAttention decode template (online softmax, dual KV residency).

Compile-time baked constants:
  - kv_fmt (from quant_decoders.py)
  - head_dim (exact multiple — zero runtime loop bound!)
  - masked (0 = unmasked fast path, 1 = causal/mask)
  - kv_role (MALL_PIN -> aux=2 at 1.14 TB/s when KV <= 24 MiB, STREAM_COLD -> aux=6 beyond!)
  - Q vector read directly from L0V (<= 32 KiB/CU), zero LDS staging!
"""

from __future__ import annotations

from typing import Any

from quant_decoders import get_decoder, role_aux_suffix

ROLE_TO_MACRO = {
    "NORMAL": "KFD_ROLE_NORMAL",
    "MALL_PIN": "KFD_ROLE_MALL_PIN",
    "STREAM_COLD": "KFD_ROLE_STREAM_COLD",
}


def emit_fa_decode(symbol: str, spec: dict[str, Any]) -> str:
    fmt = spec["quant_fmt"]
    dec = get_decoder(fmt)
    D = int(spec["K"])
    if D <= 0 or D % dec.block_elems != 0:
        raise ValueError(f"fa {symbol}: head_dim={D} must be multiple of {dec.block_elems} for {fmt}")
    n_groups = D // dec.block_elems
    row_b = int(spec.get("row_stride_b") or (n_groups * dec.block_bytes))
    masked = int(spec.get("masked", 0))
    role = spec.get("mem_role", "MALL_PIN")
    if role not in ROLE_TO_MACRO:
        raise ValueError(f"fa {symbol}: invalid mem_role={role}")
    role_macro = ROLE_TO_MACRO[role]
    aux_sfx = role_aux_suffix(role)
    mask_check = "if (mask[t] == 0.0f) continue;" if masked else ""
    raise NotImplementedError("emit_fa_decode stub is incomplete: V accumulation missing")

    return f"""
/* Specialized FA decode: kv_fmt={fmt} D={D} masked={masked} kv_role={role} */
__attribute__((amdgpu_kernel, amdgpu_flat_work_group_size(32, 32)))
void {symbol}(const float * Q, const kfd_u8 * K_cache, const kfd_u8 * V_cache,
              const float * mask, float * O, kfd_u32 n_kv, float scale) {{
    KFD_ASSERT_MALL_AUX_SAFE({role_macro}, KFD_AUX_FOR_ROLE({role_macro}));
    KFD_ASSERT_NO_BARE_DLC(KFD_AUX_FOR_ROLE({role_macro}));
    const kfd_u32 lane = __builtin_amdgcn_workitem_id_x();
    const kfd_u32 head = __builtin_amdgcn_workgroup_id_x();
    const float * q_ptr = Q + head * {D}u;
    const kfd_u64 head_stride = (kfd_u64)n_kv * (kfd_u64){row_b}u;
    const kfd_u32 head_stride_u32 = (head_stride > 0xffffffffULL) ? 0xffffffffu : (kfd_u32)head_stride;
    const __amdgpu_buffer_rsrc_t r_k = kfd_mk_rsrc(K_cache + (kfd_u64)head * head_stride, head_stride_u32);
    const __amdgpu_buffer_rsrc_t r_v = kfd_mk_rsrc(V_cache + (kfd_u64)head * head_stride, head_stride_u32);
    (void)r_v; (void)mask;

    float m_run = -3.4e38f;
    float l_run = 0.0f;
    for (kfd_u32 t = 0u; t < n_kv; ++t) {{
        {mask_check}
        const kfd_u32 roff = t * {row_b}u;
        float dot = 0.0f;
        for (kfd_u32 g = lane; g < {n_groups}u; g += 32u) {{
            dot += {dec.dot_group_helper}_{aux_sfx}(r_k, roff + g * {dec.block_bytes}u, q_ptr + g * {dec.block_elems}u);
        }}
        union {{ float f; int i; }} u;
        #pragma unroll
        for (kfd_u32 m = 16u; m >= 1u; m >>= 1) {{
            u.f = dot;
            union {{ int i; float f; }} p;
            p.i = __builtin_amdgcn_ds_bpermute((int)((lane ^ m) << 2), u.i);
            dot += p.f;
        }}
        float sc = dot * scale;
        float m_new = (sc > m_run) ? sc : m_run;
        float alpha = __builtin_exp2f((m_run - m_new) * 1.44269504f);
        float p_val = __builtin_exp2f((sc - m_new) * 1.44269504f);
        l_run = l_run * alpha + p_val;
        m_run = m_new;
    }}
    if (lane == 0u) O[head] = l_run;
}}
"""
