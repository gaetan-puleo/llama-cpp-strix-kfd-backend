"""Dynamic kfd-v2 MoE WMMA templates (BK=64 split half-step double-buffer).

Targets the two biggest MoE prefill kernels (23-25% of Qwen4-35B-A3B prefill):
  - emit_moe_wmma_128_glu_db64:  BM=64,  BN=128, BK=64 (48 KiB LDS, 2x fewer barriers)
  - emit_moe_wmma_128_down_db64: BM=128, BN=128, BK=64 (48 KiB LDS, 2x fewer barriers)

Dynamic axes:
  - quant_fmt  : "q8_0" (AoS + SoA, exact ABI match to k_moe_wmma_128_*)
  - k_off_mode : "none" (0u) or "exp11" ((exp_id * 11) & (nk-1))
  - sched_b    : 0 (let LLVM overlap global loads + WMMA) or 1 (__builtin_amdgcn_sched_barrier(0))

All kernels enforce KFD_LDS_BARRIER(), KFD_ASSERT_LDS_BUDGET(), and pass compiler.py's
vsp=0 / priv=0 / ssp=0 gate.
"""

from __future__ import annotations

from typing import Any

_MOE_WMMA_HELPERS = r"""
#ifndef KFD_V2_MOE_WMMA_HELPERS
#define KFD_V2_MOE_WMMA_HELPERS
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
typedef _Float16 kfd_m_f16;
typedef __attribute__((ext_vector_type(2))) _Float16 kfd_m_f16x2;
typedef __attribute__((ext_vector_type(16))) _Float16 kfd_m_f16x16;
typedef __attribute__((ext_vector_type(4))) float kfd_m_f32x4;
typedef __attribute__((ext_vector_type(8))) float kfd_m_f32x8;
typedef __attribute__((ext_vector_type(2))) kfd_u32 kfd_m_u32x2;
typedef __attribute__((ext_vector_type(4))) kfd_u32 kfd_m_u32x4;
typedef __attribute__((aligned(2))) _Float16 kfd_m_f16_u;
typedef __attribute__((aligned(4))) kfd_u32 kfd_m_u32_u;
typedef __attribute__((aligned(4))) kfd_m_f32x4 kfd_m_f32x4_u;

static inline kfd_u32 kfd_m_uni_u32(kfd_u32 x) { return __builtin_amdgcn_readfirstlane(x); }
static inline float kfd_m_exp(float x) { return __builtin_amdgcn_exp2f(x * 1.4426950408889634f); }
static inline float kfd_m_rcp(float x) { float y; __asm__("v_rcp_f32_e32 %0, %1" : "=v"(y) : "v"(x)); return y; }
static inline float kfd_m_silu(float x) { return x * kfd_m_rcp(1.0f + kfd_m_exp(-x)); }
static inline float kfd_m_clamp(float x, float lo, float hi) { return x < lo ? lo : (x > hi ? hi : x); }
static inline kfd_u32 kfd_m_pk_f16(float a, float b) {
    kfd_m_f16x2 v = {(kfd_m_f16)a, (kfd_m_f16)b};
    return __builtin_bit_cast(kfd_u32, v);
}
static inline void kfd_m_st_slc_f32(float v, __attribute__((address_space(1))) float * p) {
    __asm__ volatile("global_store_b32 %0, %1, off slc" :: "v"(p), "v"(v) : "memory");
}
static inline float kfd_m_tanh_fast(float x) {
    float a = __builtin_fabsf(x);
    float e = kfd_m_exp(-2.0f * a);
    float r = (1.0f - e) * kfd_m_rcp(1.0f + e);
    return x < 0.0f ? -r : r;
}
static inline float kfd_m_erff(float x) {
    float a = __builtin_fabsf(x);
    float t = kfd_m_rcp(1.0f + 0.3275911f * a);
    float poly = ((((1.061405429f * t - 1.453152027f) * t + 1.421413741f) * t - 0.284496736f) * t + 0.254829592f) * t;
    float e = 1.0f - poly * kfd_m_exp(-a * a);
    return x < 0.0f ? -e : e;
}
static inline float kfd_m_load_sa(const __attribute__((address_space(1))) kfd_u8 * scale_as,
                                  kfd_u32 sa_mode, kfd_u32 exp_id, kfd_u32 row,
                                  kfd_u64 sa_nb0, kfd_u64 sa_nb1) {
    if (!scale_as || sa_mode == 0u) return 1.0f;
    if (sa_mode == 1u) return *(const __attribute__((address_space(1))) float *)scale_as;
    if (sa_mode == 2u) return *(const __attribute__((address_space(1))) float *)(scale_as + (kfd_u64)exp_id * sa_nb0);
    return *(const __attribute__((address_space(1))) float *)(scale_as + (kfd_u64)exp_id * sa_nb1 + (kfd_u64)row * sa_nb0);
}
static inline float kfd_m_glu_eval(float x, float g, kfd_u32 glu_op, float alpha, float limit) {
    if (glu_op == 2u) return kfd_m_silu(x) * g;
    if (glu_op == 1u) return (0.5f * x * (1.0f + kfd_m_tanh_fast(0.7978845608f * (x + 0.044715f * x * x * x)))) * g;
    if (glu_op == 0u) return (x > 0.0f ? x : 0.0f) * g;
    if (glu_op == 3u) {
        float x2 = x < limit ? x : limit;
        float y2 = kfd_m_clamp(g, -limit, limit);
        return (x2 * kfd_m_rcp(1.0f + kfd_m_exp(alpha * (-x2)))) * (y2 + 1.0f);
    }
    if (glu_op == 4u) return (0.5f * x * (1.0f + kfd_m_erff(x * 0.7071067811865476f))) * g;
    if (glu_op == 5u) {
        return (x * kfd_m_rcp(1.0f + kfd_m_exp(-1.702f * x))) * g;
    }
    float gate = x < limit ? x : limit;
    float up   = kfd_m_clamp(g, -limit, limit);
    return kfd_m_silu(gate) * up;
}
static inline kfd_m_u32x2 kfd_m_pk_q8(kfd_u32 w, kfd_m_f16x2 d2) {
    kfd_u32 u = w ^ 0x80808080u;
    kfd_m_f16x2 off = {(kfd_m_f16)-1152.0f, (kfd_m_f16)-1152.0f};
    union { kfd_u32 u; kfd_m_f16x2 f; } ua, ub;
    ua.u = __builtin_amdgcn_perm(0x64006400u, u, 0x05010500u);
    ub.u = __builtin_amdgcn_perm(0x64006400u, u, 0x05030502u);
    ua.f = (ua.f + off) * d2;
    ub.f = (ub.f + off) * d2;
    return (kfd_m_u32x2){ua.u, ub.u};
}
static inline kfd_m_f16x16 kfd_m_lds_ld_bk64(const __attribute__((address_space(3))) kfd_m_f16 * p, kfd_u32 r, kfd_u32 ks) {
    kfd_u32 sw = r & 7u;
    kfd_u32 c0 = ((ks >> 3) ^ sw) * 8u;
    kfd_u32 c1 = (((ks >> 3) + 1u) ^ sw) * 8u;
    kfd_m_u32x4 a = *(const __attribute__((address_space(3))) kfd_m_u32x4 *)(p + r * 64u + c0);
    kfd_m_u32x4 b = *(const __attribute__((address_space(3))) kfd_m_u32x4 *)(p + r * 64u + c1);
    union { kfd_u32 u[8]; kfd_m_f16x16 v; } cv;
    cv.u[0]=a[0]; cv.u[1]=a[1]; cv.u[2]=a[2]; cv.u[3]=a[3];
    cv.u[4]=b[0]; cv.u[5]=b[1]; cv.u[6]=b[2]; cv.u[7]=b[3];
    return cv.v;
}
static inline kfd_m_f16x16 kfd_m_lds_ld_bk32(const __attribute__((address_space(3))) kfd_m_f16 * p, kfd_u32 r, kfd_u32 ks) {
    kfd_u32 sw = (r >> 1) & 3u;
    kfd_u32 c0 = ((ks >> 3) ^ sw) * 8u;
    kfd_u32 c1 = (((ks >> 3) + 1u) ^ sw) * 8u;
    kfd_m_u32x4 a = *(const __attribute__((address_space(3))) kfd_m_u32x4 *)(p + r * 32u + c0);
    kfd_m_u32x4 b = *(const __attribute__((address_space(3))) kfd_m_u32x4 *)(p + r * 32u + c1);
    union { kfd_u32 u[8]; kfd_m_f16x16 v; } cv;
    cv.u[0]=a[0]; cv.u[1]=a[1]; cv.u[2]=a[2]; cv.u[3]=a[3];
    cv.u[4]=b[0]; cv.u[5]=b[1]; cv.u[6]=b[2]; cv.u[7]=b[3];
    return cv.v;
}
#endif
"""


def emit_moe_wmma_128_glu_db64(symbol: str, spec: dict[str, Any]) -> str:
    """MoE fused Gate+Up+GLU: BM=64, BN=128, BK=64 (48 KiB LDS)."""
    fmt = spec.get("quant_fmt", "q8_0")
    if fmt != "q8_0":
        raise ValueError(f"moe_glu_db64 {symbol}: unsupported quant_fmt={fmt}")
    k_off_mode = spec.get("k_off_mode", "exp11")
    sched_b = int(spec.get("sched_b", 0))
    k_off_expr = (
        "kfd_m_uni_u32((nk >= 16u) ? ((exp_id * 11u) & 15u) : ((nk >= 8u) ? ((exp_id * 5u) & 7u) : 0u))"
        if k_off_mode == "exp11"
        else "0u"
    )
    sb_line = "            __builtin_amdgcn_sched_barrier(0);\n" if sched_b else ""
    # 2x(gate+up) double-buffered [64][64] f16 = 32 KiB + lb0/lb1 [128][32] f16 = 16 KiB -> 48 KiB!
    lds_bytes = (2 * 2 * 64 * 64 + 2 * 128 * 32) * 2
    assert lds_bytes == 49152

    def _slice(la_nm: str, lb_nm: str, ks_a: int, ks_b: int) -> str:
        return f"""            if (wave_active) {{
                kfd_m_f16x16 fg  = kfd_m_lds_ld_bk64({la_nm}, wm * 16u + lane_rc, {ks_a}u);
                kfd_m_f16x16 fu  = kfd_m_lds_ld_bk64({la_nm} + 4096u, wm * 16u + lane_rc, {ks_a}u);
                kfd_m_f16x16 fb0 = kfd_m_lds_ld_bk32({lb_nm}, n_base + lane_rc, {ks_b}u);
                __builtin_amdgcn_s_setprio(1);
                ag_0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fb0, fg, ag_0);
                au_0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fb0, fu, au_0);
                if (has_tn1) {{
                    kfd_m_f16x16 fb1 = kfd_m_lds_ld_bk32({lb_nm}, n_base + 16u + lane_rc, {ks_b}u);
                    ag_1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fb1, fg, ag_1);
                    au_1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fb1, fu, au_1);
                    if (has_tn2) {{
                        kfd_m_f16x16 fb2 = kfd_m_lds_ld_bk32({lb_nm}, n_base + 32u + lane_rc, {ks_b}u);
                        ag_2 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fb2, fg, ag_2);
                        au_2 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fb2, fu, au_2);
                        if (has_tn3) {{
                            kfd_m_f16x16 fb3 = kfd_m_lds_ld_bk32({lb_nm}, n_base + 48u + lane_rc, {ks_b}u);
                            ag_3 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fb3, fg, ag_3);
                            au_3 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fb3, fu, au_3);
                        }}
                    }}
                }}
                __builtin_amdgcn_s_setprio(0);
            }}"""

    ld_a_q8 = """#define K2MG_LD_A_(DST_, ROW_OFF_BASE_, KB64_I_) do { \\
        if (!a_row_ok) { (DST_) = (kfd_m_u32x4){0,0,0,0}; } \\
        else { \\
            kfd_m_f16 _dh; kfd_u32 _q0, _q1; \\
            if (is_soa_a) { \\
                const __attribute__((address_space(1))) kfd_u8 * _tb = a_tile + (ROW_OFF_BASE_) + (kfd_u64)(KB64_I_) * 1088ULL; \\
                _dh = *(const __attribute__((address_space(1))) kfd_m_f16 *)(_tb + 1024u + rl_a * 4u + sub_a * 2u); \\
                kfd_m_u32x2 _qv = *(const __attribute__((address_space(1))) kfd_m_u32x2 *)(_tb + rl_a * 64u + sub_a * 32u + q_off_a); \\
                _q0 = _qv[0]; _q1 = _qv[1]; \\
            } else { \\
                const __attribute__((address_space(1))) kfd_u8 * _bp = a_tile + (ROW_OFF_BASE_) + (kfd_u64)((KB64_I_) * 2u + sub_a) * 34ULL; \\
                _dh = *(const __attribute__((address_space(1))) kfd_m_f16_u *)_bp; \\
                _q0 = *(const __attribute__((address_space(1))) kfd_m_u32_u *)(_bp + 2u + q_off_a); \\
                _q1 = *(const __attribute__((address_space(1))) kfd_m_u32_u *)(_bp + 6u + q_off_a); \\
            } \\
            kfd_m_f16x2 _d2 = {_dh, _dh}; \\
            kfd_m_u32x2 _p0 = kfd_m_pk_q8(_q0, _d2), _p1 = kfd_m_pk_q8(_q1, _d2); \\
            (DST_) = (kfd_m_u32x4){_p0[0], _p0[1], _p1[0], _p1[1]}; \\
        } \\
    } while (0)"""

    return f"""
/* kfd-v2 MoE GLU db64: fmt={fmt} k_off={k_off_mode} sched_b={sched_b} lds={lds_bytes}B */
{_MOE_WMMA_HELPERS}
__attribute__((amdgpu_kernel, amdgpu_flat_work_group_size(256, 256)))
void {symbol}(
    const __attribute__((address_space(1))) kfd_u8 * ag,
    const __attribute__((address_space(1))) kfd_u8 * au,
    const __attribute__((address_space(1))) kfd_u8 * b_f16,
    __attribute__((address_space(1))) kfd_u8 * c,
    const __attribute__((address_space(1))) kfd_u32 * meta,
    const __attribute__((address_space(1))) kfd_u32 * sorted_pairs,
    const __attribute__((address_space(1))) kfd_u32 * tile_desc,
    const __attribute__((address_space(1))) kfd_u8 * bg,
    const __attribute__((address_space(1))) kfd_u8 * bu,
    kfd_u32 n, kfd_u32 k, kfd_u32 m_tiles, kfd_u32 flags, kfd_u32 glu_op,
    float alpha, float limit,
    kfd_u64 ag_nb1, kfd_u64 ag_nb2, kfd_u64 au_nb1, kfd_u64 au_nb2, kfd_u64 b_nb1,
    kfd_u64 c_nb0, kfd_u64 c_nb1, kfd_u64 c_nb2, kfd_u64 bg_nb1, kfd_u64 bu_nb1) {{
    KFD_ASSERT_LDS_BUDGET({lds_bytes});
    __attribute__((address_space(3), aligned(16))) static kfd_m_f16 la[2][2 * 64 * 64];
    __attribute__((address_space(3), aligned(16))) static kfd_m_f16 lb0[128 * 32];
    __attribute__((address_space(3), aligned(16))) static kfd_m_f16 lb1[128 * 32];
    const kfd_u32 wg     = kfd_m_uni_u32(__builtin_amdgcn_workgroup_id_x());
    const kfd_u32 m_tile = kfd_m_uni_u32(wg % m_tiles);
    const kfd_u32 t_idx  = kfd_m_uni_u32(wg / m_tiles);
    if (t_idx >= kfd_m_uni_u32(meta[3])) return;
    const kfd_u32 exp_id  = kfd_m_uni_u32(tile_desc[t_idx * 3u + 0u]);
    const kfd_u32 t_start = kfd_m_uni_u32(tile_desc[t_idx * 3u + 1u]);
    const kfd_u32 m       = kfd_m_uni_u32(tile_desc[t_idx * 3u + 2u]);
    const kfd_u32 tid     = __builtin_amdgcn_workitem_id_x();
    const kfd_u32 m0      = kfd_m_uni_u32(m_tile * 64u);
    if (exp_id == 0xffffffffu) {{
        const float zv = kfd_m_glu_eval(0.0f, 0.0f, glu_op, alpha, limit);
        const bool sf16_z = ((flags & 32u) != 0u);
        __attribute__((address_space(1))) kfd_m_f16 * cf16 = (__attribute__((address_space(1))) kfd_m_f16 *)c;
        for (kfd_u32 tok = tid >> 4; tok < m; tok += 16u) {{
            if (sf16_z) {{
                for (kfd_u32 r = (tid & 15u); r < 64u; r += 16u) {{
                    kfd_u32 row = m0 + r;
                    if (row < n) cf16[(kfd_u64)(t_start + tok) * n + row] = (kfd_m_f16)zv;
                }}
            }} else {{
                kfd_u32 pair = sorted_pairs[t_start + tok];
                kfd_u64 poff = (kfd_u64)(pair & 0xffffu) * c_nb1 + (kfd_u64)(pair >> 16) * c_nb2;
                for (kfd_u32 r = (tid & 15u); r < 64u; r += 16u) {{
                    kfd_u32 row = m0 + r;
                    if (row < n) *(__attribute__((address_space(1))) float *)(c + (kfd_u64)row * c_nb0 + poff) = zv;
                }}
            }}
        }}
        return;
    }}
    const kfd_u32 wid = kfd_m_uni_u32(tid >> 5), lane = tid & 31u;
    const kfd_u32 lane_rc = lane & 15u, lane_half = lane >> 4;
    const kfd_u32 wm = kfd_m_uni_u32(wid & 3u), wn = kfd_m_uni_u32(wid >> 2);
    const kfd_u32 n_base = kfd_m_uni_u32(wn * 64u);
    const bool wave_active = (kfd_m_uni_u32(n_base < m) != 0u);
    const bool has_tn1 = (kfd_m_uni_u32(n_base + 16u < m) != 0u);
    const bool has_tn2 = (kfd_m_uni_u32(n_base + 32u < m) != 0u);
    const bool has_tn3 = (kfd_m_uni_u32(n_base + 48u < m) != 0u);
    const bool is_soa_a = (kfd_m_uni_u32(flags & 16u) != 0u);
    const bool use_nt_c = ((flags & 2u) != 0u);
    const bool b_is_uniq = ((flags & 4u) != 0u);
    // 256 threads split: tid<128 loads gate A[64][64], tid>=128 loads up A[64][64] (each row = 8 threads -> 16 rows/pass, 4 passes!)
    const kfd_u32 tid_h = tid & 127u;
    const kfd_u32 a_r0 = tid_h >> 3, g8 = tid_h & 7u;
    const kfd_u32 sub_a = g8 >> 2, q_off_a = (g8 & 3u) * 8u;
    const kfd_u32 la_half = wn * 4096u;
    const kfd_u32 valid_rows = kfd_m_uni_u32((m0 < n) ? ((n - m0 < 64u) ? (n - m0) : 64u) : 0u);
    const __attribute__((address_space(1))) kfd_u8 * a_tile =
        (wn == 0u) ? (ag + (kfd_u64)exp_id * ag_nb2 + (kfd_u64)m0 * ag_nb1)
                   : (au + (kfd_u64)exp_id * au_nb2 + (kfd_u64)m0 * au_nb1);
    const kfd_u64 a_nb1_my = (wn == 0u) ? ag_nb1 : au_nb1;
    const kfd_u32 sr4 = tid >> 2, g4 = tid & 3u;
    const bool b_wr0 = (wid * 8u < ((m + 15u) & ~15u));
    const bool b_wr1 = (64u + wid * 8u < ((m + 15u) & ~15u));
    const kfd_u32 br0 = (sr4 < m) ? (b_is_uniq ? (sorted_pairs[t_start + sr4] >> 16) : (t_start + sr4)) : 0u;
    const kfd_u32 br1 = (sr4 + 64u < m) ? (b_is_uniq ? (sorted_pairs[t_start + sr4 + 64u] >> 16) : (t_start + sr4 + 64u)) : 0u;
    const __attribute__((address_space(1))) kfd_u8 * bp0 = (sr4 < m) ? (b_f16 + (kfd_u64)br0 * b_nb1 + (kfd_u64)g4 * 16u) : (const __attribute__((address_space(1))) kfd_u8 *)0;
    const __attribute__((address_space(1))) kfd_u8 * bp1 = (sr4 + 64u < m) ? (b_f16 + (kfd_u64)br1 * b_nb1 + (kfd_u64)g4 * 16u) : (const __attribute__((address_space(1))) kfd_u8 *)0;
    const kfd_u32 lb_o0 = sr4 * 32u + (g4 ^ ((sr4 >> 1) & 3u)) * 8u;
    const kfd_u32 lb_o1 = lb_o0 + 64u * 32u;
    kfd_m_f32x8 ag_0={{0,0,0,0,0,0,0,0}}, au_0={{0,0,0,0,0,0,0,0}}, ag_1={{0,0,0,0,0,0,0,0}}, au_1={{0,0,0,0,0,0,0,0}};
    kfd_m_f32x8 ag_2={{0,0,0,0,0,0,0,0}}, au_2={{0,0,0,0,0,0,0,0}}, ag_3={{0,0,0,0,0,0,0,0}}, au_3={{0,0,0,0,0,0,0,0}};
    {ld_a_q8}
    const kfd_u32 nk = k >> 6;
    if (nk > 0u) {{
        const kfd_u32 k_off = {k_off_expr};
        {{
            const kfd_u32 kb0 = k_off << 6;
            #pragma unroll
            for (kfd_u32 p = 0u; p < 4u; ++p) {{
                const kfd_u32 rr = a_r0 + p * 16u;
                const bool a_row_ok = (valid_rows == 64u) || (rr < valid_rows);
                const kfd_u32 rl_a = rr & 15u;
                const kfd_u64 roff = is_soa_a ? ((kfd_u64)(rr >> 4) * (a_nb1_my * 16u)) : ((kfd_u64)rr * a_nb1_my);
                kfd_m_u32x4 ta;
                K2MG_LD_A_(ta, roff, k_off);
                *(__attribute__((address_space(3))) kfd_m_u32x4 *)(la[0] + la_half + rr * 64u + (g8 ^ (rr & 7u)) * 8u) = ta;
            }}
            kfd_m_u32x4 pb0 = bp0 ? *(const __attribute__((address_space(1))) kfd_m_u32x4 *)(bp0 + (kfd_u64)kb0 * 2u) : (kfd_m_u32x4){{0,0,0,0}};
            kfd_m_u32x4 pb1 = bp1 ? *(const __attribute__((address_space(1))) kfd_m_u32x4 *)(bp1 + (kfd_u64)kb0 * 2u) : (kfd_m_u32x4){{0,0,0,0}};
            if (b_wr0) *(__attribute__((address_space(3))) kfd_m_u32x4 *)(lb0 + lb_o0) = pb0;
            if (b_wr1) *(__attribute__((address_space(3))) kfd_m_u32x4 *)(lb0 + lb_o1) = pb1;
        }}
        KFD_LDS_BARRIER();
        kfd_u32 kc = k_off, cur = 0u;
        for (kfd_u32 ki = 0u; ki + 1u < nk; ++ki) {{
            kfd_u32 kn = kc + 1u; if (kn >= nk) kn -= nk;
            const kfd_u32 kbc = kc << 6, kbn = kn << 6, nxt = 1u - cur;
            {{
                kfd_m_u32x4 ta0, ta1;
                {{
                    const kfd_u32 rr = a_r0;
                    const bool a_row_ok = (valid_rows == 64u) || (rr < valid_rows);
                    const kfd_u32 rl_a = rr & 15u;
                    const kfd_u64 roff = is_soa_a ? ((kfd_u64)(rr >> 4) * (a_nb1_my * 16u)) : ((kfd_u64)rr * a_nb1_my);
                    K2MG_LD_A_(ta0, roff, kn);
                }}
                {{
                    const kfd_u32 rr = a_r0 + 16u;
                    const bool a_row_ok = (valid_rows == 64u) || (rr < valid_rows);
                    const kfd_u32 rl_a = rr & 15u;
                    const kfd_u64 roff = is_soa_a ? ((kfd_u64)(rr >> 4) * (a_nb1_my * 16u)) : ((kfd_u64)rr * a_nb1_my);
                    K2MG_LD_A_(ta1, roff, kn);
                }}
                kfd_m_u32x4 pb0 = bp0 ? *(const __attribute__((address_space(1))) kfd_m_u32x4 *)(bp0 + (kfd_u64)(kbc + 32u) * 2u) : (kfd_m_u32x4){{0,0,0,0}};
                kfd_m_u32x4 pb1 = bp1 ? *(const __attribute__((address_space(1))) kfd_m_u32x4 *)(bp1 + (kfd_u64)(kbc + 32u) * 2u) : (kfd_m_u32x4){{0,0,0,0}};
{sb_line}{_slice("la[cur]", "lb0", 0, 0)}
{_slice("la[cur]", "lb0", 16, 16)}
                *(__attribute__((address_space(3))) kfd_m_u32x4 *)(la[nxt] + la_half + a_r0 * 64u + (g8 ^ (a_r0 & 7u)) * 8u) = ta0;
                *(__attribute__((address_space(3))) kfd_m_u32x4 *)(la[nxt] + la_half + (a_r0 + 16u) * 64u + (g8 ^ ((a_r0 + 16u) & 7u)) * 8u) = ta1;
                if (b_wr0) *(__attribute__((address_space(3))) kfd_m_u32x4 *)(lb1 + lb_o0) = pb0;
                if (b_wr1) *(__attribute__((address_space(3))) kfd_m_u32x4 *)(lb1 + lb_o1) = pb1;
                KFD_LDS_BARRIER();
            }}
            {{
                kfd_m_u32x4 ta2, ta3;
                {{
                    const kfd_u32 rr = a_r0 + 32u;
                    const bool a_row_ok = (valid_rows == 64u) || (rr < valid_rows);
                    const kfd_u32 rl_a = rr & 15u;
                    const kfd_u64 roff = is_soa_a ? ((kfd_u64)(rr >> 4) * (a_nb1_my * 16u)) : ((kfd_u64)rr * a_nb1_my);
                    K2MG_LD_A_(ta2, roff, kn);
                }}
                {{
                    const kfd_u32 rr = a_r0 + 48u;
                    const bool a_row_ok = (valid_rows == 64u) || (rr < valid_rows);
                    const kfd_u32 rl_a = rr & 15u;
                    const kfd_u64 roff = is_soa_a ? ((kfd_u64)(rr >> 4) * (a_nb1_my * 16u)) : ((kfd_u64)rr * a_nb1_my);
                    K2MG_LD_A_(ta3, roff, kn);
                }}
                kfd_m_u32x4 pb0 = bp0 ? *(const __attribute__((address_space(1))) kfd_m_u32x4 *)(bp0 + (kfd_u64)kbn * 2u) : (kfd_m_u32x4){{0,0,0,0}};
                kfd_m_u32x4 pb1 = bp1 ? *(const __attribute__((address_space(1))) kfd_m_u32x4 *)(bp1 + (kfd_u64)kbn * 2u) : (kfd_m_u32x4){{0,0,0,0}};
{sb_line}{_slice("la[cur]", "lb1", 32, 0)}
{_slice("la[cur]", "lb1", 48, 16)}
                *(__attribute__((address_space(3))) kfd_m_u32x4 *)(la[nxt] + la_half + (a_r0 + 32u) * 64u + (g8 ^ ((a_r0 + 32u) & 7u)) * 8u) = ta2;
                *(__attribute__((address_space(3))) kfd_m_u32x4 *)(la[nxt] + la_half + (a_r0 + 48u) * 64u + (g8 ^ ((a_r0 + 48u) & 7u)) * 8u) = ta3;
                if (b_wr0) *(__attribute__((address_space(3))) kfd_m_u32x4 *)(lb0 + lb_o0) = pb0;
                if (b_wr1) *(__attribute__((address_space(3))) kfd_m_u32x4 *)(lb0 + lb_o1) = pb1;
                KFD_LDS_BARRIER();
            }}
            kc = kn; cur = nxt;
        }}
        {{
            const kfd_u32 kbc = kc << 6;
            kfd_m_u32x4 pb0 = bp0 ? *(const __attribute__((address_space(1))) kfd_m_u32x4 *)(bp0 + (kfd_u64)(kbc + 32u) * 2u) : (kfd_m_u32x4){{0,0,0,0}};
            kfd_m_u32x4 pb1 = bp1 ? *(const __attribute__((address_space(1))) kfd_m_u32x4 *)(bp1 + (kfd_u64)(kbc + 32u) * 2u) : (kfd_m_u32x4){{0,0,0,0}};
{_slice("la[cur]", "lb0", 0, 0)}
{_slice("la[cur]", "lb0", 16, 16)}
            if (b_wr0) *(__attribute__((address_space(3))) kfd_m_u32x4 *)(lb1 + lb_o0) = pb0;
            if (b_wr1) *(__attribute__((address_space(3))) kfd_m_u32x4 *)(lb1 + lb_o1) = pb1;
            KFD_LDS_BARRIER();
{_slice("la[cur]", "lb1", 32, 0)}
{_slice("la[cur]", "lb1", 48, 16)}
        }}
    }}
    #undef K2MG_LD_A_
    {{
        const bool out_sorted_f16 = (kfd_m_uni_u32(flags & 32u) != 0u);
        __attribute__((address_space(3))) kfd_u32 * lds_pr = (__attribute__((address_space(3))) kfd_u32 *)lb0;
        if (!out_sorted_f16) {{
            KFD_LDS_BARRIER();
            if (tid < m) lds_pr[tid] = sorted_pairs[t_start + tid];
            KFD_LDS_BARRIER();
        }}
        const kfd_u32 row = m0 + wm * 16u + lane_rc;
        if (wave_active && row < n) {{
            const kfd_u64 roff = (kfd_u64)row * c_nb0;
            const float bg_v = bg ? *(const __attribute__((address_space(1))) float *)(bg + (kfd_u64)exp_id * bg_nb1 + (kfd_u64)row * 4u) : 0.0f;
            const float bu_v = bu ? *(const __attribute__((address_space(1))) float *)(bu + (kfd_u64)exp_id * bu_nb1 + (kfd_u64)row * 4u) : 0.0f;
            __attribute__((address_space(1))) kfd_m_f16 * cf16 = (__attribute__((address_space(1))) kfd_m_f16 *)c;
{chr(10).join(
    (f"            if (has_tn{ti}) {{" if ti > 0 else "            {") + f"""
                #pragma unroll
                for (kfd_u32 ii = 0u; ii < 8u; ++ii) {{
                    kfd_u32 tok = n_base + {ti * 16}u + lane_half + ii * 2u;
                    if (tok < m) {{
                        float val = kfd_m_glu_eval(ag_{ti}[ii] + bg_v, au_{ti}[ii] + bu_v, glu_op, alpha, limit);
                        if (out_sorted_f16) cf16[(kfd_u64)(t_start + tok) * n + row] = (kfd_m_f16)val;
                        else {{
                            kfd_u32 pair = lds_pr[tok];
                            __attribute__((address_space(1))) float * cp = (__attribute__((address_space(1))) float *)(c + roff + (kfd_u64)(pair & 0xffffu) * c_nb1 + (kfd_u64)(pair >> 16) * c_nb2);
                            if (use_nt_c) kfd_m_st_slc_f32(val, cp); else *cp = val;
                        }}
                    }}
                }}
            }}"""
    for ti in range(4)
)}
        }}
    }}
}}
"""


def emit_moe_wmma_128_down_db64(symbol: str, spec: dict[str, Any]) -> str:
    """MoE DOWN+WSUM: BM=128, BN=128, BK=64 (48 KiB LDS)."""
    fmt = spec.get("quant_fmt", "q8_0")
    if fmt != "q8_0":
        raise ValueError(f"moe_down_db64 {symbol}: unsupported quant_fmt={fmt}")
    k_off_mode = spec.get("k_off_mode", "exp11")
    sched_b = int(spec.get("sched_b", 0))
    k_off_expr = (
        "kfd_m_uni_u32((nk >= 16u) ? ((exp_id * 11u) & 15u) : ((nk >= 8u) ? ((exp_id * 5u) & 7u) : 0u))"
        if k_off_mode == "exp11"
        else "0u"
    )
    sb_line = "            __builtin_amdgcn_sched_barrier(0);\n" if sched_b else ""
    # la[2][128*64] f16 = 32 KiB + lb0/lb1 [128*32] f16 = 16 KiB -> 48 KiB!
    lds_bytes = (2 * 128 * 64 + 2 * 128 * 32) * 2
    assert lds_bytes == 49152

    def _slice(la_nm: str, lb_nm: str, ks_a: int, ks_b: int) -> str:
        return f"""            if (wave_active) {{
                kfd_m_f16x16 fa0 = kfd_m_lds_ld_bk64({la_nm}, wm * 32u + lane_rc, {ks_a}u);
                kfd_m_f16x16 fa1 = kfd_m_lds_ld_bk64({la_nm}, wm * 32u + 16u + lane_rc, {ks_a}u);
                kfd_m_f16x16 fb0 = kfd_m_lds_ld_bk32({lb_nm}, n_base + lane_rc, {ks_b}u);
                __builtin_amdgcn_s_setprio(1);
                a0_0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fb0, fa0, a0_0);
                a1_0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fb0, fa1, a1_0);
                if (has_tn1) {{
                    kfd_m_f16x16 fb1 = kfd_m_lds_ld_bk32({lb_nm}, n_base + 16u + lane_rc, {ks_b}u);
                    a0_1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fb1, fa0, a0_1);
                    a1_1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fb1, fa1, a1_1);
                    if (has_tn2) {{
                        kfd_m_f16x16 fb2 = kfd_m_lds_ld_bk32({lb_nm}, n_base + 32u + lane_rc, {ks_b}u);
                        a0_2 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fb2, fa0, a0_2);
                        a1_2 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fb2, fa1, a1_2);
                        if (has_tn3) {{
                            kfd_m_f16x16 fb3 = kfd_m_lds_ld_bk32({lb_nm}, n_base + 48u + lane_rc, {ks_b}u);
                            a0_3 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fb3, fa0, a0_3);
                            a1_3 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fb3, fa1, a1_3);
                        }}
                    }}
                }}
                __builtin_amdgcn_s_setprio(0);
            }}"""

    return f"""
/* kfd-v2 MoE DOWN+WSUM db64: fmt={fmt} k_off={k_off_mode} sched_b={sched_b} lds={lds_bytes}B */
{_MOE_WMMA_HELPERS}
__attribute__((amdgpu_kernel, amdgpu_flat_work_group_size(256, 256)))
void {symbol}(
    const __attribute__((address_space(1))) kfd_u8 * as,
    const __attribute__((address_space(1))) kfd_u8 * b,
    const __attribute__((address_space(1))) kfd_u8 * probs,
    __attribute__((address_space(1))) kfd_u8 * c,
    const __attribute__((address_space(1))) kfd_u32 * meta,
    const __attribute__((address_space(1))) kfd_u32 * sorted_pairs,
    const __attribute__((address_space(1))) kfd_u32 * tile_desc,
    const __attribute__((address_space(1))) kfd_u8 * bd,
    const __attribute__((address_space(1))) kfd_u8 * scale_as,
    kfd_u32 n, kfd_u32 k, kfd_u32 m_tiles, kfd_u32 b_ne1, kfd_u32 flags, kfd_u32 sa_mode,
    kfd_u64 a_nb1, kfd_u64 a_nb2, kfd_u64 b_nb1, kfd_u64 b_nb2,
    kfd_u64 p_nb1, kfd_u64 p_nb2, kfd_u64 c_nb0, kfd_u64 c_nb1,
    kfd_u64 bd_nb1, kfd_u64 sa_nb0, kfd_u64 sa_nb1) {{
    KFD_ASSERT_LDS_BUDGET({lds_bytes});
    if (kfd_m_uni_u32(flags & 128u) != 0u) return;
    __attribute__((address_space(3), aligned(16))) static kfd_m_f16 la[2][128 * 64];
    __attribute__((address_space(3), aligned(16))) static kfd_m_f16 lb0[128 * 32];
    __attribute__((address_space(3), aligned(16))) static kfd_m_f16 lb1[128 * 32];
    const kfd_u32 wg     = kfd_m_uni_u32(__builtin_amdgcn_workgroup_id_x());
    const kfd_u32 m_tile = kfd_m_uni_u32(wg % m_tiles);
    const kfd_u32 t_idx  = kfd_m_uni_u32(wg / m_tiles);
    const kfd_u32 n_tiles = kfd_m_uni_u32(probs ? meta[0] : meta[3]);
    if (t_idx >= n_tiles) return;
    const kfd_u32 exp_id  = kfd_m_uni_u32(tile_desc[t_idx * 3u + 0u]);
    const kfd_u32 t_start = kfd_m_uni_u32(tile_desc[t_idx * 3u + 1u]);
    const kfd_u32 m       = kfd_m_uni_u32(tile_desc[t_idx * 3u + 2u]);
    const kfd_u32 tid     = __builtin_amdgcn_workitem_id_x();
    const kfd_u32 m0      = kfd_m_uni_u32(m_tile * 128u);
    if (!probs && exp_id == 0xffffffffu) {{
        const bool out_sorted_f16 = (kfd_m_uni_u32(flags & 64u) != 0u);
        __attribute__((address_space(1))) kfd_m_f16 * cf16 = (__attribute__((address_space(1))) kfd_m_f16 *)c;
        for (kfd_u32 tok = tid >> 4; tok < m; tok += 16u) {{
            if (out_sorted_f16) {{
                for (kfd_u32 r = (tid & 15u); r < 128u; r += 16u) {{
                    kfd_u32 row = m0 + r;
                    if (row < n) cf16[(kfd_u64)(t_start + tok) * n + row] = (kfd_m_f16)0.0f;
                }}
            }} else {{
                kfd_u32 pair = sorted_pairs[t_start + tok];
                kfd_u64 poff = (kfd_u64)(pair & 0xffffu) * p_nb1 + (kfd_u64)(pair >> 16) * p_nb2;
                for (kfd_u32 r = (tid & 15u); r < 128u; r += 16u) {{
                    kfd_u32 row = m0 + r;
                    if (row < n) *(__attribute__((address_space(1))) float *)(c + (kfd_u64)row * c_nb0 + poff) = 0.0f;
                }}
            }}
        }}
        return;
    }}
    const kfd_u32 wid = kfd_m_uni_u32(tid >> 5), lane = tid & 31u;
    const kfd_u32 lane_rc = lane & 15u, lane_half = lane >> 4;
    const kfd_u32 wm = kfd_m_uni_u32(wid & 3u), wn = kfd_m_uni_u32(wid >> 2);
    const kfd_u32 n_base = kfd_m_uni_u32(wn * 64u);
    const bool wave_active = (kfd_m_uni_u32(n_base < m) != 0u);
    const bool has_tn1 = (kfd_m_uni_u32(n_base + 16u < m) != 0u);
    const bool has_tn2 = (kfd_m_uni_u32(n_base + 32u < m) != 0u);
    const bool has_tn3 = (kfd_m_uni_u32(n_base + 48u < m) != 0u);
    const bool is_soa_a = (kfd_m_uni_u32(flags & 16u) != 0u);
    const bool b_sorted_f16 = (kfd_m_uni_u32(flags & 32u) != 0u);
    const kfd_u32 a_r0 = tid >> 3, g8 = tid & 7u;
    const kfd_u32 sub_a = g8 >> 2, q_off_a = (g8 & 3u) * 8u;
    const kfd_u32 valid_rows = kfd_m_uni_u32((m0 < n) ? ((n - m0 < 128u) ? (n - m0) : 128u) : 0u);
    const __attribute__((address_space(1))) kfd_u8 * a_tile = as + (kfd_u64)exp_id * a_nb2 + (kfd_u64)m0 * a_nb1;
    const kfd_u32 sr4 = tid >> 2, g4 = tid & 3u;
    const bool b_wr0 = (wid * 8u < ((m + 15u) & ~15u));
    const bool b_wr1 = (64u + wid * 8u < ((m + 15u) & ~15u));
    const __attribute__((address_space(1))) kfd_u8 * bp0 = (const __attribute__((address_space(1))) kfd_u8 *)0;
    const __attribute__((address_space(1))) kfd_u8 * bp1 = (const __attribute__((address_space(1))) kfd_u8 *)0;
    if (sr4 < m) {{
        if (b_sorted_f16) bp0 = b + (kfd_u64)(t_start + sr4) * ((kfd_u64)k * 2u) + (kfd_u64)g4 * 16u;
        else {{
            kfd_u32 pair = sorted_pairs[t_start + sr4], sl = pair & 0xffffu, tk = pair >> 16;
            kfd_u32 b_sl = (b_ne1 == 1u) ? 0u : ((sl < b_ne1) ? sl : (sl % b_ne1));
            bp0 = b + (kfd_u64)b_sl * b_nb1 + (kfd_u64)tk * b_nb2 + (kfd_u64)g4 * 32u;
        }}
    }}
    if (sr4 + 64u < m) {{
        if (b_sorted_f16) bp1 = b + (kfd_u64)(t_start + sr4 + 64u) * ((kfd_u64)k * 2u) + (kfd_u64)g4 * 16u;
        else {{
            kfd_u32 pair = sorted_pairs[t_start + sr4 + 64u], sl = pair & 0xffffu, tk = pair >> 16;
            kfd_u32 b_sl = (b_ne1 == 1u) ? 0u : ((sl < b_ne1) ? sl : (sl % b_ne1));
            bp1 = b + (kfd_u64)b_sl * b_nb1 + (kfd_u64)tk * b_nb2 + (kfd_u64)g4 * 32u;
        }}
    }}
    const kfd_u32 lb_o0 = sr4 * 32u + (g4 ^ ((sr4 >> 1) & 3u)) * 8u;
    const kfd_u32 lb_o1 = lb_o0 + 64u * 32u;
    kfd_m_f32x8 a0_0={{0,0,0,0,0,0,0,0}}, a1_0={{0,0,0,0,0,0,0,0}}, a0_1={{0,0,0,0,0,0,0,0}}, a1_1={{0,0,0,0,0,0,0,0}};
    kfd_m_f32x8 a0_2={{0,0,0,0,0,0,0,0}}, a1_2={{0,0,0,0,0,0,0,0}}, a0_3={{0,0,0,0,0,0,0,0}}, a1_3={{0,0,0,0,0,0,0,0}};
    #define K2MD_LD_A_(DST_, RR_, KB64_I_) do {{ \\
        if (!((valid_rows == 128u) || ((RR_) < valid_rows))) {{ (DST_) = (kfd_m_u32x4){{0,0,0,0}}; }} \\
        else {{ \\
            kfd_m_f16 _dh; kfd_u32 _q0, _q1; \\
            const kfd_u64 _roff = is_soa_a ? ((kfd_u64)((RR_) >> 4) * (a_nb1 * 16u)) : ((kfd_u64)(RR_) * a_nb1); \\
            if (is_soa_a) {{ \\
                const kfd_u32 _rl = (RR_) & 15u; \\
                const __attribute__((address_space(1))) kfd_u8 * _tb = a_tile + _roff + (kfd_u64)(KB64_I_) * 1088ULL; \\
                _dh = *(const __attribute__((address_space(1))) kfd_m_f16 *)(_tb + 1024u + _rl * 4u + sub_a * 2u); \\
                kfd_m_u32x2 _qv = *(const __attribute__((address_space(1))) kfd_m_u32x2 *)(_tb + _rl * 64u + sub_a * 32u + q_off_a); \\
                _q0 = _qv[0]; _q1 = _qv[1]; \\
            }} else {{ \\
                const __attribute__((address_space(1))) kfd_u8 * _bp = a_tile + _roff + (kfd_u64)((KB64_I_) * 2u + sub_a) * 34ULL; \\
                _dh = *(const __attribute__((address_space(1))) kfd_m_f16_u *)_bp; \\
                _q0 = *(const __attribute__((address_space(1))) kfd_m_u32_u *)(_bp + 2u + q_off_a); \\
                _q1 = *(const __attribute__((address_space(1))) kfd_m_u32_u *)(_bp + 6u + q_off_a); \\
            }} \\
            kfd_m_f16x2 _d2 = {{_dh, _dh}}; \\
            kfd_m_u32x2 _p0 = kfd_m_pk_q8(_q0, _d2), _p1 = kfd_m_pk_q8(_q1, _d2); \\
            (DST_) = (kfd_m_u32x4){{_p0[0], _p0[1], _p1[0], _p1[1]}}; \\
        }} \\
    }} while (0)
    #define K2MD_LD_B_(DST_, BP_, KB_E_) do {{ \\
        if (!(BP_)) {{ (DST_) = (kfd_m_u32x4){{0,0,0,0}}; }} \\
        else if (b_sorted_f16) {{ (DST_) = *(const __attribute__((address_space(1))) kfd_m_u32x4 *)((BP_) + (kfd_u64)(KB_E_) * 2u); }} \\
        else {{ \\
            const __attribute__((address_space(1))) kfd_u8 * _p = (BP_) + (kfd_u64)(KB_E_) * 4u; \\
            kfd_m_f32x4 _f0 = *(const __attribute__((address_space(1))) kfd_m_f32x4_u *)_p; \\
            kfd_m_f32x4 _f1 = *(const __attribute__((address_space(1))) kfd_m_f32x4_u *)(_p + 16u); \\
            (DST_) = (kfd_m_u32x4){{kfd_m_pk_f16(_f0[0], _f0[1]), kfd_m_pk_f16(_f0[2], _f0[3]), kfd_m_pk_f16(_f1[0], _f1[1]), kfd_m_pk_f16(_f1[2], _f1[3])}}; \\
        }} \\
    }} while (0)
    const kfd_u32 nk = k >> 6;
    if (nk > 0u) {{
        const kfd_u32 k_off = {k_off_expr};
        {{
            const kfd_u32 kb0 = k_off << 6;
            #pragma unroll
            for (kfd_u32 p = 0u; p < 4u; ++p) {{
                const kfd_u32 rr = a_r0 + p * 32u;
                kfd_m_u32x4 ta; K2MD_LD_A_(ta, rr, k_off);
                *(__attribute__((address_space(3))) kfd_m_u32x4 *)(la[0] + rr * 64u + (g8 ^ (rr & 7u)) * 8u) = ta;
            }}
            kfd_m_u32x4 pb0, pb1;
            K2MD_LD_B_(pb0, bp0, kb0); K2MD_LD_B_(pb1, bp1, kb0);
            if (b_wr0) *(__attribute__((address_space(3))) kfd_m_u32x4 *)(lb0 + lb_o0) = pb0;
            if (b_wr1) *(__attribute__((address_space(3))) kfd_m_u32x4 *)(lb0 + lb_o1) = pb1;
        }}
        KFD_LDS_BARRIER();
        kfd_u32 kc = k_off, cur = 0u;
        for (kfd_u32 ki = 0u; ki + 1u < nk; ++ki) {{
            kfd_u32 kn = kc + 1u; if (kn >= nk) kn -= nk;
            const kfd_u32 kbc = kc << 6, kbn = kn << 6, nxt = 1u - cur;
            {{
                kfd_m_u32x4 ta0, ta1;
                K2MD_LD_A_(ta0, a_r0, kn); K2MD_LD_A_(ta1, a_r0 + 32u, kn);
                kfd_m_u32x4 pb0, pb1;
                K2MD_LD_B_(pb0, bp0, kbc + 32u); K2MD_LD_B_(pb1, bp1, kbc + 32u);
{sb_line}{_slice("la[cur]", "lb0", 0, 0)}
{_slice("la[cur]", "lb0", 16, 16)}
                *(__attribute__((address_space(3))) kfd_m_u32x4 *)(la[nxt] + a_r0 * 64u + (g8 ^ (a_r0 & 7u)) * 8u) = ta0;
                *(__attribute__((address_space(3))) kfd_m_u32x4 *)(la[nxt] + (a_r0 + 32u) * 64u + (g8 ^ ((a_r0 + 32u) & 7u)) * 8u) = ta1;
                if (b_wr0) *(__attribute__((address_space(3))) kfd_m_u32x4 *)(lb1 + lb_o0) = pb0;
                if (b_wr1) *(__attribute__((address_space(3))) kfd_m_u32x4 *)(lb1 + lb_o1) = pb1;
                KFD_LDS_BARRIER();
            }}
            {{
                kfd_m_u32x4 ta2, ta3;
                K2MD_LD_A_(ta2, a_r0 + 64u, kn); K2MD_LD_A_(ta3, a_r0 + 96u, kn);
                kfd_m_u32x4 pb0, pb1;
                K2MD_LD_B_(pb0, bp0, kbn); K2MD_LD_B_(pb1, bp1, kbn);
{sb_line}{_slice("la[cur]", "lb1", 32, 0)}
{_slice("la[cur]", "lb1", 48, 16)}
                *(__attribute__((address_space(3))) kfd_m_u32x4 *)(la[nxt] + (a_r0 + 64u) * 64u + (g8 ^ ((a_r0 + 64u) & 7u)) * 8u) = ta2;
                *(__attribute__((address_space(3))) kfd_m_u32x4 *)(la[nxt] + (a_r0 + 96u) * 64u + (g8 ^ ((a_r0 + 96u) & 7u)) * 8u) = ta3;
                if (b_wr0) *(__attribute__((address_space(3))) kfd_m_u32x4 *)(lb0 + lb_o0) = pb0;
                if (b_wr1) *(__attribute__((address_space(3))) kfd_m_u32x4 *)(lb0 + lb_o1) = pb1;
                KFD_LDS_BARRIER();
            }}
            kc = kn; cur = nxt;
        }}
        {{
            const kfd_u32 kbc = kc << 6;
            kfd_m_u32x4 pb0, pb1;
            K2MD_LD_B_(pb0, bp0, kbc + 32u); K2MD_LD_B_(pb1, bp1, kbc + 32u);
{_slice("la[cur]", "lb0", 0, 0)}
{_slice("la[cur]", "lb0", 16, 16)}
            if (b_wr0) *(__attribute__((address_space(3))) kfd_m_u32x4 *)(lb1 + lb_o0) = pb0;
            if (b_wr1) *(__attribute__((address_space(3))) kfd_m_u32x4 *)(lb1 + lb_o1) = pb1;
            KFD_LDS_BARRIER();
{_slice("la[cur]", "lb1", 32, 0)}
{_slice("la[cur]", "lb1", 48, 16)}
        }}
    }}
    #undef K2MD_LD_A_
    #undef K2MD_LD_B_
    {{
        __attribute__((address_space(3))) kfd_u32 * lds_tk = (__attribute__((address_space(3))) kfd_u32 *)lb0;
        __attribute__((address_space(3))) float   * lds_pr = (__attribute__((address_space(3))) float *)(lds_tk + 128u);
        KFD_LDS_BARRIER();
        if (tid < m) {{
            kfd_u32 pair = sorted_pairs[t_start + tid];
            kfd_u32 sl = pair & 0xffffu, tk = pair >> 16;
            lds_tk[tid] = tk;
            lds_pr[tid] = probs ? *(const __attribute__((address_space(1))) float *)(probs + (kfd_u64)sl * p_nb1 + (kfd_u64)tk * p_nb2) : 1.0f;
        }}
        KFD_LDS_BARRIER();
        if (wave_active) {{
{chr(10).join(
    (f"            if (has_tn{ti}) {{" if ti > 0 else "            {") + f"""
                const kfd_u32 _r0 = m0 + wm * 32u + lane_rc;
                const kfd_u32 _r1 = _r0 + 16u;
                if (_r0 < n) {{
                    const kfd_u64 _roff = (kfd_u64)_r0 * c_nb0;
                    const float _sv = kfd_m_load_sa(scale_as, sa_mode, exp_id, _r0, sa_nb0, sa_nb1);
                    const float _bd = bd ? *(const __attribute__((address_space(1))) float *)(bd + (kfd_u64)exp_id * bd_nb1 + (kfd_u64)_r0 * 4u) : 0.0f;
                    #pragma unroll
                    for (kfd_u32 ii = 0u; ii < 8u; ++ii) {{
                        kfd_u32 _tok = n_base + {ti * 16}u + lane_half + ii * 2u;
                        if (_tok < m) {{
                            __builtin_amdgcn_global_atomic_fadd_f32(
                                (__attribute__((address_space(1))) float *)(c + _roff + (kfd_u64)lds_tk[_tok] * c_nb1),
                                (a0_{ti}[ii] * _sv + _bd) * lds_pr[_tok]);
                        }}
                    }}
                }}
                if (_r1 < n) {{
                    const kfd_u64 _roff = (kfd_u64)_r1 * c_nb0;
                    const float _sv = kfd_m_load_sa(scale_as, sa_mode, exp_id, _r1, sa_nb0, sa_nb1);
                    const float _bd = bd ? *(const __attribute__((address_space(1))) float *)(bd + (kfd_u64)exp_id * bd_nb1 + (kfd_u64)_r1 * 4u) : 0.0f;
                    #pragma unroll
                    for (kfd_u32 ii = 0u; ii < 8u; ++ii) {{
                        kfd_u32 _tok = n_base + {ti * 16}u + lane_half + ii * 2u;
                        if (_tok < m) {{
                            __builtin_amdgcn_global_atomic_fadd_f32(
                                (__attribute__((address_space(1))) float *)(c + _roff + (kfd_u64)lds_tk[_tok] * c_nb1),
                                (a1_{ti}[ii] * _sv + _bd) * lds_pr[_tok]);
                        }}
                    }}
                }}
            }}"""
    for ti in range(4)
)}
        }}
    }}
}}
"""
