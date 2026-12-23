"""gfx1151 KFD kernel family module: mv."""

from __future__ import annotations

import math
import re
from pathlib import Path

from .common import *  # noqa: F401,F403

MM_BODY_TEMPLATE = Template(r"""
    const u32 lane = LID_X() & 31u;
    const u32 wid = LID_X() >> 5;
    const u32 m_tiles = (m + 3u) >> 2;
    const u32 n_tiles = (n + 7u) >> 3;
    const u64 total_wgs = (u64) n_tiles * m_tiles * batch2 * batch3;
    const u64 wg = (u64) WG_X();
    if (wg >= total_wgs) return;
    u64 t = wg;
    u32 mt_idx = (u32) (t % m_tiles); t /= m_tiles;
    u32 nt_idx = (u32) (t % n_tiles); t /= n_tiles;
    u32 b2 = (u32) (t % batch2); t /= batch2;
    u32 b3 = (u32) t;
    u32 a2 = b2 / (batch2 / a_ne2);
    u32 a3 = b3 / (batch3 / a_ne3);
    u32 m_base = mt_idx * 4u;
    u32 mt_n = m - m_base;
    if (mt_n > 4u) mt_n = 4u;
    u32 n_idx = nt_idx * 8u + wid;
    bool row_active = n_idx < n;

    float * lds_b = lds_mm;
    float * lds_s = lds_small;
    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;

    const u8 * arow = a + (u64) n_idx * a_nb1 + (u64) a2 * a_nb2 + (u64) a3 * a_nb3;
    const u32 BLK = $blk;
    const u32 BLKB = $nbytes;
    const u32 nblocks = (k + BLK - 1u) / BLK;
    u32 chunk_blocks = 2048u / (mt_n * BLK);
    if (chunk_blocks < 1u) chunk_blocks = 1u;
    const u32 chunk_k = chunk_blocks * BLK;

    for (u32 bi0 = 0; bi0 < nblocks; bi0 += chunk_blocks) {
        u32 nb_chunk = nblocks - bi0;
        if (nb_chunk > chunk_blocks) nb_chunk = chunk_blocks;
        const u32 kbase0 = bi0 * BLK;
        const u32 total_b = mt_n * chunk_k;
        for (u32 idx = LID_X(); idx < total_b; idx += 256u) {
            u32 col = idx / chunk_k;
            u32 kk = idx - col * chunk_k;
            float bv = 0.0f;
            if (kbase0 + kk < k) {
                const u8 * bcol = b + (u64) (m_base + col) * b_nb1 + (u64) b2 * b_nb2 + (u64) b3 * b_nb3;
                bv = load_float_type(bcol, (u64) (kbase0 + kk) * be, btype);
            }
            lds_b[idx] = bv;
        }
        BARRIER();
        if (row_active) {
            for (u32 bb = 0; bb < nb_chunk; ++bb) {
                const u32 bi = bi0 + bb;
                const u32 kbase = bi * BLK;
                const u8 * blkptr = arow + (u64) bi * BLKB;
$inner
            }
        }
        BARRIER();
    }

    float s0, s1, s2, s3;
    mv_warp_sum4_dpp_(&s0, &s1, &s2, &s3, acc0, acc1, acc2, acc3);
    if (row_active && lane < mt_n) {
        float val = (lane == 0u) ? s0 : (lane == 1u) ? s1 : (lane == 2u) ? s2 : s3;
        if (scale_a) {
            u32 mout = m_base + lane;
            u64 soff = (u64) (n_idx % sa_ne0) * sa_nb0 + (u64) (mout % sa_ne1) * sa_nb1
                     + (u64) (b2 % sa_ne2) * sa_nb2 + (u64) (b3 % sa_ne3) * sa_nb3;
            val *= *(const float *) ((const u8 *) scale_a + soff);
        }
        u64 coff = (u64) n_idx * c_nb0 + (u64) (m_base + lane) * c_nb1
                 + (u64) b2 * c_nb2 + (u64) b3 * c_nb3;
        store_float_type(c, coff, dtype, val);
    }
""")

def mm_generic_inner(tname, blk, nbytes):
    return f"""                for (u32 e = 0; e < BLK; e += 32u) {{
                    u32 j = e + lane;
                    u32 kk = kbase + j;
                    if (kk < k) {{
                        float w = dq_{tname}(blkptr, (i32) j);
                        u32 boff = bb * BLK + j;
                        acc0 += w * lds_b[boff];
                        if (mt_n > 1u) acc1 += w * lds_b[chunk_k + boff];
                        if (mt_n > 2u) acc2 += w * lds_b[2u * chunk_k + boff];
                        if (mt_n > 3u) acc3 += w * lds_b[3u * chunk_k + boff];
                    }}
                }}"""

def mm_mul_terms(wvar, jexpr):
    lines = [f"                    acc0 += {wvar} * lds_b[bb * BLK + {jexpr}];"]
    for c in range(1, 4):
        lines.append(f"                    if (mt_n > {c}u) acc{c} += {wvar} * lds_b[{c}u * chunk_k + bb * BLK + {jexpr}];")
    return "\n".join(lines)

def mm_q4_k_inner():
    out = ["""            float d = fp16_to_f32(load_u16(blkptr));
            float dmin = fp16_to_f32(load_u16(blkptr + 2));
            u32 sw0 = load_u32(blkptr + 4);
            u32 sw1 = load_u32(blkptr + 8);
            u32 sw2 = load_u32(blkptr + 12);
            u32 q0 = blkptr[16 + lane];
            u32 q1 = blkptr[48 + lane];
            u32 q2 = blkptr[80 + lane];
            u32 q3 = blkptr[112 + lane];"""]
    words = ["sw0", "sw1", "sw2"]
    def sb(i):
        return f"(({words[i // 4]} >> {(i % 4) * 8}u) & 0xffu)"
    qvars = ["q0", "q1", "q2", "q3"]
    for g in range(8):
        if g < 4:
            sc = f"({sb(g)} & 63u)"
            mn = f"({sb(g + 4)} & 63u)"
        else:
            sc = f"(({sb(g + 4)} & 15u) | (({sb(g - 4)} >> 6) << 4))"
            mn = f"(({sb(g + 4)} >> 4) | (({sb(g)} >> 6) << 4))"
        chunk = g // 2
        which = g % 2
        nib = f"({qvars[chunk]} & 15u)" if which == 0 else f"({qvars[chunk]} >> 4)"
        jexpr = f"{g * 32}u + lane"
        out.append(f"""            {{
                u32 sc_ = {sc};
                u32 mn_ = {mn};
                float w_ = (d * (float) sc_) * (float) {nib} - (dmin * (float) mn_);
{mm_mul_terms('w_', jexpr)}
            }}""")
    return "\n".join(out)

def mm_q6_k_inner():
    out = ["""            float d = fp16_to_f32(load_u16(blkptr + 208));
            u32 ql00 = blkptr[lane];
            u32 ql01 = blkptr[32 + lane];
            u32 ql10 = blkptr[64 + lane];
            u32 ql11 = blkptr[96 + lane];
            u32 qh0 = blkptr[128 + lane];
            u32 qh1 = blkptr[160 + lane];
            u32 sel = (lane >= 16u) ? 1u : 0u;"""]
    for h in range(2):
        qh = f"qh{h}"
        for seg in range(4):
            if h == 0:
                qlb = "ql00" if (seg & 1) == 0 else "ql01"
            else:
                qlb = "ql10" if (seg & 1) == 0 else "ql11"
            nib = f"({qlb} & 15u)" if seg < 2 else f"({qlb} >> 4)"
            high = f"(({qh} >> {2 * seg}u) & 3u)"
            sidx = f"({h * 8}u + {seg * 2}u + sel)"
            jexpr = f"{(h * 4 + seg) * 32}u + lane"
            out.append(f"""            {{
                i32 q6_ = (i32) ({nib} | ({high} << 4)) - 32;
                i32 sc_ = (i32) (i8) blkptr[192 + {sidx}];
                float w_ = d * (float) sc_ * (float) q6_;
{mm_mul_terms('w_', jexpr)}
            }}""")
    return "\n".join(out)

def emit_fast_mm_kernels():
    out = []
    # Non-kernel helpers placed in h_fam_mv.h: true gfx1151 aux=4 (dlc) buffer loads + SWAR dequant
    out.append(r"""
/* === FAST MV HELPERS (aux=4 dlc buffer loads + v_cvt_f32_ubyte SWAR + zero-bpermute FP4) === */
typedef int mv_i32x2 __attribute__((ext_vector_type(2)));
typedef int mv_i32x4 __attribute__((ext_vector_type(4)));
typedef u32x2 u32x2_u __attribute__((aligned(1)));

static inline __attribute__((always_inline)) __amdgpu_buffer_rsrc_t mv_buf_rsrc_(const void * p, u32 nbytes) {
    return __builtin_amdgcn_make_buffer_rsrc(
        (__attribute__((address_space(1))) void *)(u64)p,
        0, nbytes, 0x31004000u);
}
static inline __attribute__((always_inline)) u32x4 mv_ld_dlc_b128_(__amdgpu_buffer_rsrc_t r, u32 voff) {
    union { mv_i32x4 iv; u32x4 uv; } u;
    u.iv = __builtin_amdgcn_raw_buffer_load_b128(r, (int)voff, 0, 4);
    return u.uv;
}
static inline __attribute__((always_inline)) f32x4 mv_ld_dlc_f32x4_(__amdgpu_buffer_rsrc_t r, u32 voff) {
    union { mv_i32x4 iv; f32x4 fv; } u;
    u.iv = __builtin_amdgcn_raw_buffer_load_b128(r, (int)voff, 0, 4);
    return u.fv;
}
static inline __attribute__((always_inline)) u32x2 mv_ld_dlc_b64_(__amdgpu_buffer_rsrc_t r, u32 voff) {
    union { mv_i32x2 iv; u32x2 uv; } u;
    u.iv = __builtin_amdgcn_raw_buffer_load_b64(r, (int)voff, 0, 4);
    return u.uv;
}
static inline __attribute__((always_inline)) u32 mv_ld_dlc_b32_(__amdgpu_buffer_rsrc_t r, u32 voff) {
    return (u32)__builtin_amdgcn_raw_buffer_load_b32(r, (int)voff, 0, 4);
}
static inline __attribute__((always_inline)) u16 mv_ld_dlc_b16_(__amdgpu_buffer_rsrc_t r, u32 voff) {
    return (u16)__builtin_amdgcn_raw_buffer_load_b16(r, (int)voff, 0, 4);
}
static inline __attribute__((always_inline)) u8 mv_ld_dlc_b8_(__amdgpu_buffer_rsrc_t r, u32 voff) {
    return (u8)__builtin_amdgcn_raw_buffer_load_b8(r, (int)voff, 0, 4);
}
static inline __attribute__((always_inline)) float mv_dot4_u8_(u32 u, f32x4 v) {
    float f0, f1, f2, f3;
    __asm__("v_cvt_f32_ubyte0 %0, %1" : "=v"(f0) : "v"(u));
    __asm__("v_cvt_f32_ubyte1 %0, %1" : "=v"(f1) : "v"(u));
    __asm__("v_cvt_f32_ubyte2 %0, %1" : "=v"(f2) : "v"(u));
    __asm__("v_cvt_f32_ubyte3 %0, %1" : "=v"(f3) : "v"(u));
    return (f0 * v[0] + f1 * v[1]) + (f2 * v[2] + f3 * v[3]);
}
static inline __attribute__((always_inline)) float mv_dot8_i8_f32x4_(u32 qa, u32 qb, f32x4 va, f32x4 vb, float vsum128) {
    return mv_dot4_u8_(qa ^ 0x80808080u, va) + mv_dot4_u8_(qb ^ 0x80808080u, vb) - vsum128;
}
static inline __attribute__((always_inline)) u32 mv_q5_hb_(u32 h4) {
    u32 r;
    __asm__("v_mul_u32_u24 %0, %1, 0x00204081" : "=v"(r) : "v"(h4));
    return (r & 0x01010101u) << 4;
}
/* Zero-ds_bpermute 4-way SWAR FP4 E2M1 LUT returning u8x4 = fp4_val(q) + 12 in [0..24] */
static inline __attribute__((always_inline)) u32 mv_fp4_u8x4_(u32 q4) {
    u32 sel  = q4 & 0x07070707u;
    u32 sb   = (q4 >> 3) & 0x01010101u;
    u32 pos  = __builtin_amdgcn_perm(0x18141210u, 0x0f0e0d0cu, sel);
    u32 neg  = __builtin_amdgcn_perm(0x00040608u, 0x090a0b0cu, sel);
    u32 mask = 0x80808080u - sb;
    return pos ^ ((pos ^ neg) & mask);
}
/* Direct FP16 E2M1 LUT (high bytes of 2*E2M1 = {0,1,2,3,4,6,8,12}, all low bytes 0x00) + v_fma_mix_f32 */
static inline __attribute__((always_inline)) float mv_fma_mix_lo_(u32 w_f16x2, float b, float acc) {
    __asm__("v_fma_mix_f32 %0, %1, %2, %0 op_sel:[0,0,0] op_sel_hi:[1,0,0]" : "+v"(acc) : "v"(w_f16x2), "v"(b));
    return acc;
}
static inline __attribute__((always_inline)) float mv_fma_mix_hi_(u32 w_f16x2, float b, float acc) {
    __asm__("v_fma_mix_f32 %0, %1, %2, %0 op_sel:[1,0,0] op_sel_hi:[1,0,0]" : "+v"(acc) : "v"(w_f16x2), "v"(b));
    return acc;
}
static inline __attribute__((always_inline)) void mv_fp4_dot4_lo_(u32 q, f32x4 v, float * s0, float * s1) {
    u32 hi4 = __builtin_amdgcn_perm(0x4a484644u, 0x42403c00u, q & 0x07070707u) | ((q & 0x08080808u) << 4);
    u32 h01 = __builtin_amdgcn_perm(0u, hi4, 0x010c000cu);
    u32 h23 = __builtin_amdgcn_perm(0u, hi4, 0x030c020cu);
    *s0 = mv_fma_mix_lo_(h01, v[0], *s0);
    *s1 = mv_fma_mix_hi_(h01, v[1], *s1);
    *s0 = mv_fma_mix_lo_(h23, v[2], *s0);
    *s1 = mv_fma_mix_hi_(h23, v[3], *s1);
}
static inline __attribute__((always_inline)) void mv_fp4_dot4_hi_(u32 q, f32x4 v, float * s0, float * s1) {
    u32 hi4 = __builtin_amdgcn_perm(0x4a484644u, 0x42403c00u, (q >> 4) & 0x07070707u) | (q & 0x80808080u);
    u32 h01 = __builtin_amdgcn_perm(0u, hi4, 0x010c000cu);
    u32 h23 = __builtin_amdgcn_perm(0u, hi4, 0x030c020cu);
    *s0 = mv_fma_mix_lo_(h01, v[0], *s0);
    *s1 = mv_fma_mix_hi_(h01, v[1], *s1);
    *s0 = mv_fma_mix_lo_(h23, v[2], *s0);
    *s1 = mv_fma_mix_hi_(h23, v[3], *s1);
}
/* Zero-ds_bpermute 32-lane warp sum via DPP (quad_perm + row_half_mirror + row_mirror) + v_permlanex16_b32 */
static inline __attribute__((always_inline)) float mv_warp_sum_dpp_(float v) {
    float t;
    __asm__("v_add_f32_dpp %0, %1, %1 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf" : "=v"(t) : "v"(v));
    __asm__("v_add_f32_dpp %0, %1, %1 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf" : "=v"(v) : "v"(t));
    __asm__("v_add_f32_dpp %0, %1, %1 row_half_mirror row_mask:0xf bank_mask:0xf" : "=v"(t) : "v"(v));
    __asm__("v_add_f32_dpp %0, %1, %1 row_mirror row_mask:0xf bank_mask:0xf" : "=v"(v) : "v"(t));
    __asm__("v_permlanex16_b32 %0, %1, 0, 0" : "=v"(t) : "v"(v));
    return v + t;
}
static inline __attribute__((always_inline)) void mv_warp_sum4_dpp_(float * o0, float * o1, float * o2, float * o3,
                                                                    float v0, float v1, float v2, float v3) {
    *o0 = mv_warp_sum_dpp_(v0);
    *o1 = mv_warp_sum_dpp_(v1);
    *o2 = mv_warp_sum_dpp_(v2);
    *o3 = mv_warp_sum_dpp_(v3);
}
""")

    params = ["const u8 * a", "const u8 * b", "u8 * c", "const float * add_p",
              "u32 n", "u32 k", "u64 a_nb1", "u64 c_nb0"]

    # Direct runtime-kfd_slc emitter for the 26 NT_DUP_KERNELS in mv.py:
    # - kfd_slc != 0 && (cond_dlc): raw_buffer_load aux=4 (dlc = GL1 cached, MALL no-allocate)
    # - else (MALL-pinned or >2GiB single-row safety fallback): 64-bit global_load aux=0
    # Preserves 100% identical kernel names & parameter signatures without touching common.py!
    def emit_mv_dlc_kernel(name, kparams, body_dlc, body_ca, cond_dlc, attrs=""):
        attr_s = f"amdgpu_kernel, {attrs}" if attrs else "amdgpu_kernel"
        lds_s, exec_dlc = _split_lds_and_exec(body_dlc)
        _, exec_ca = _split_lds_and_exec(body_ca)
        prefix = (lds_s + "\n") if lds_s else ""
        sig = ", ".join(list(kparams) + ["u32 kfd_slc"])
        return f"""
__attribute__(({attr_s})) void {name}({sig}) {{
{prefix}    if (__builtin_expect((kfd_slc & 1u) != 0u && ({cond_dlc}), 1)) {{
{exec_dlc}
    }} else {{
{exec_ca}
    }}
}}
"""

    def emit_mv_dlc_soa_kernel(name, kparams, body_aos_dlc, body_aos_ca, cond_aos_dlc,
                               body_soa_dlc, body_soa_ca, cond_soa_dlc, attrs=""):
        attr_s = f"amdgpu_kernel, {attrs}" if attrs else "amdgpu_kernel"
        lds_s, exec_aos_dlc = _split_lds_and_exec(body_aos_dlc)
        _, exec_aos_ca = _split_lds_and_exec(body_aos_ca)
        _, exec_soa_dlc = _split_lds_and_exec(body_soa_dlc)
        _, exec_soa_ca = _split_lds_and_exec(body_soa_ca)
        prefix = (lds_s + "\n") if lds_s else ""
        sig = ", ".join(list(kparams) + ["u32 kfd_slc"])
        return f"""
__attribute__(({attr_s})) void {name}({sig}) {{
{prefix}    if ((kfd_slc & 2u) != 0u) {{
        if (__builtin_expect((kfd_slc & 1u) != 0u && ({cond_soa_dlc}), 1)) {{
{exec_soa_dlc}
        }} else {{
{exec_soa_ca}
        }}
    }} else {{
        if (__builtin_expect((kfd_slc & 1u) != 0u && ({cond_aos_dlc}), 1)) {{
{exec_aos_dlc}
        }} else {{
{exec_aos_ca}
        }}
    }}
}}
"""

    def emit_mv_pair_dlc(tname, cond_dlc, setup_fn, loop_fn, emit_sk=True,
                         soa_setup_fn=None, soa_loop_fn=None, cond_soa_dlc=None, emit_mv1=True):
        def mk_mv1(is_dlc, is_soa=False):
            arow_s = "" if is_soa else "    const u8 * arow = a + (u64) row * a_nb1;\n"
            sfn = soa_setup_fn if is_soa else setup_fn
            lfn = soa_loop_fn if is_soa else loop_fn
            return f"""
    const u32 lane = LID_X() & 31u;
    const u32 wid = uni_u32_(LID_X() >> 5);
    const u32 row = uni_u32_(WG_X() * 4u + wid);
    if (row >= n) return;
{arow_s}    const float * bf = (const float *) b;
    float acc = 0.0f;
{sfn(is_dlc)}
    const u32 step_start = 0u;
    const u32 step_inc = 1u;
{lfn(is_dlc, False)}
    float res = mv_warp_sum_dpp_(acc);
    if (lane == 0u) *(float *) (c + (u64) row * c_nb0) = add_p ? (res + add_p[row]) : res;
"""
        occ128 = None if tname == "mxfp4" else "amdgpu_flat_work_group_size(128, 128), amdgpu_waves_per_eu(8, 16)"
        if emit_mv1:
            if soa_loop_fn is not None:
                out.append(emit_mv_dlc_soa_kernel(
                    f"k_mv1_{tname}", params,
                    mk_mv1(True, False), mk_mv1(False, False), cond_dlc,
                    mk_mv1(True, True),  mk_mv1(False, True),  cond_soa_dlc, attrs=occ128))
            else:
                out.append(emit_mv_dlc_kernel(f"k_mv1_{tname}", params, mk_mv1(True), mk_mv1(False), cond_dlc, attrs=occ128))
        if not emit_sk:
            return
        def mk_sk(is_dlc, is_soa=False):
            arow_s = "" if is_soa else "    const u8 * arow = a + (u64) row * a_nb1;\n"
            sfn = soa_setup_fn if is_soa else setup_fn
            lfn = soa_loop_fn if is_soa else loop_fn
            return f"""
    __attribute__((address_space(3), aligned(16))) static float lds_red[4];
    const u32 lane = LID_X() & 31u;
    const u32 wid = uni_u32_(LID_X() >> 5);
    const u32 row = uni_u32_(WG_X());
    if (row >= n) return;
{arow_s}    const float * bf = (const float *) b;
    float acc = 0.0f;
{sfn(is_dlc)}
    const u32 step_start = wid;
    const u32 step_inc = 4u;
{lfn(is_dlc, True)}
    float wsum = mv_warp_sum_dpp_(acc);
    if (lane == 0u) lds_red[wid] = wsum;
    BARRIER();
    if (LID_X() == 0u) {{
        float res = (lds_red[0] + lds_red[1]) + (lds_red[2] + lds_red[3]);
        *(float *) (c + (u64) row * c_nb0) = add_p ? (res + add_p[row]) : res;
    }}
"""
        if soa_loop_fn is not None:
            out.append(emit_mv_dlc_soa_kernel(
                f"k_mv_sk_{tname}", params,
                mk_sk(True, False), mk_sk(False, False), cond_dlc,
                mk_sk(True, True),  mk_sk(False, True),  cond_soa_dlc, attrs=occ128))
        else:
            out.append(emit_mv_dlc_kernel(f"k_mv_sk_{tname}", params, mk_sk(True), mk_sk(False), cond_dlc, attrs=occ128))

    # --- F32: 1 lane = f32x4 (4 floats), 1 wave-step = 128 floats (512B), aux=4 dlc / aux=0 ca ---
    def f32_loop(is_dlc, is_sk):
        ld_init = "__amdgpu_buffer_rsrc_t ra = mv_buf_rsrc_(arow, k * 4u);" if is_dlc else "const f32x4 * af = (const f32x4 *) arow;"
        ld_v = (lambda idx: f"mv_ld_dlc_f32x4_(ra, ({idx}) * 16u)") if is_dlc else (lambda idx: f"af[{idx}]")
        ld_tail = "u32_as_f32_(mv_ld_dlc_b32_(ra, kk * 4u))" if is_dlc else "((const float *) arow)[kk]"
        return f"""
    const u32 nsteps = k >> 7;
    {ld_init}
    const f32x4 * bv = (const f32x4 *) bf;
    const u32 s_rot = (nsteps >= 8u) ? ((row * 3u) & 7u) : 0u;
    u32 s = step_start;
    for (; s + 3u * step_inc < nsteps; s += 4u * step_inc) {{
        u32 s0 = s + s_rot; if (s0 >= nsteps) s0 -= nsteps;
        u32 s1 = s0 + step_inc; if (s1 >= nsteps) s1 -= nsteps;
        u32 s2 = s1 + step_inc; if (s2 >= nsteps) s2 -= nsteps;
        u32 s3 = s2 + step_inc; if (s3 >= nsteps) s3 -= nsteps;
        u32 i0 = s0 * 32u + lane;
        u32 i1 = s1 * 32u + lane;
        u32 i2 = s2 * 32u + lane;
        u32 i3 = s3 * 32u + lane;
        f32x4 a0 = {ld_v('i0')}, a1 = {ld_v('i1')}, a2 = {ld_v('i2')}, a3 = {ld_v('i3')};
        f32x4 b0 = bv[i0], b1 = bv[i1], b2 = bv[i2], b3 = bv[i3];
        acc += a0[0]*b0[0] + a0[1]*b0[1] + a0[2]*b0[2] + a0[3]*b0[3];
        acc += a1[0]*b1[0] + a1[1]*b1[1] + a1[2]*b1[2] + a1[3]*b1[3];
        acc += a2[0]*b2[0] + a2[1]*b2[1] + a2[2]*b2[2] + a2[3]*b2[3];
        acc += a3[0]*b3[0] + a3[1]*b3[1] + a3[2]*b3[2] + a3[3]*b3[3];
    }}
    for (; s + step_inc < nsteps; s += 2u * step_inc) {{
        u32 s0 = s + s_rot; if (s0 >= nsteps) s0 -= nsteps;
        u32 s1 = s0 + step_inc; if (s1 >= nsteps) s1 -= nsteps;
        u32 i0 = s0 * 32u + lane, i1 = s1 * 32u + lane;
        f32x4 a0 = {ld_v('i0')}, a1 = {ld_v('i1')};
        f32x4 b0 = bv[i0], b1 = bv[i1];
        acc += a0[0]*b0[0] + a0[1]*b0[1] + a0[2]*b0[2] + a0[3]*b0[3];
        acc += a1[0]*b1[0] + a1[1]*b1[1] + a1[2]*b1[2] + a1[3]*b1[3];
    }}
    for (; s < nsteps; s += step_inc) {{
        u32 s0 = s + s_rot; if (s0 >= nsteps) s0 -= nsteps;
        u32 i0 = s0 * 32u + lane;
        f32x4 a0 = {ld_v('i0')}, b0 = bv[i0];
        acc += a0[0]*b0[0] + a0[1]*b0[1] + a0[2]*b0[2] + a0[3]*b0[3];
    }}
    if (step_start == 0u) {{
        for (u32 kk = (nsteps << 7) + lane; kk < k; kk += 32u) {{
            acc += {ld_tail} * bf[kk];
        }}
    }}
"""
    emit_mv_pair_dlc("f32", "(u64)k * 4ULL <= 0x7fffffffULL", lambda _: "", f32_loop, emit_mv1=False)

    # --- F16 / BF16: 1 lane = u32x4 (8 elems = 16B), 1 wave-step = 256 elems, aux=4 dlc / aux=0 ca ---
    def fp16_bf16_loop(cvt):
        def _loop(is_dlc, is_sk):
            ld_init = "__amdgpu_buffer_rsrc_t ra = mv_buf_rsrc_(arow, k * 2u);" if is_dlc else "const u32x4 * av = (const u32x4 *) arow;"
            ld_v = (lambda idx: f"mv_ld_dlc_b128_(ra, ({idx}) * 16u)") if is_dlc else (lambda idx: f"av[{idx}]")
            ld_tail = f"{cvt}(mv_ld_dlc_b16_(ra, kk * 2u))" if is_dlc else f"{cvt}(((const u16 *) arow)[kk])"
            return f"""
    const u32 nsteps = k >> 8;
    {ld_init}
    const f32x4 * bv = (const f32x4 *) bf;
    const u32 s_rot = (nsteps >= 8u) ? ((row * 3u) & 7u) : 0u;
    u32 s = step_start;
    for (; s + 3u * step_inc < nsteps; s += 4u * step_inc) {{
        u32 s0 = s + s_rot; if (s0 >= nsteps) s0 -= nsteps;
        u32 s1 = s0 + step_inc; if (s1 >= nsteps) s1 -= nsteps;
        u32 s2 = s1 + step_inc; if (s2 >= nsteps) s2 -= nsteps;
        u32 s3 = s2 + step_inc; if (s3 >= nsteps) s3 -= nsteps;
        u32 i0 = s0 * 32u + lane;
        u32 i1 = s1 * 32u + lane;
        u32 i2 = s2 * 32u + lane;
        u32 i3 = s3 * 32u + lane;
        u32x4 w0 = {ld_v('i0')}, w1 = {ld_v('i1')}, w2 = {ld_v('i2')}, w3 = {ld_v('i3')};
        f32x4 b0a = bv[i0 * 2u], b0b = bv[i0 * 2u + 1u];
        f32x4 b1a = bv[i1 * 2u], b1b = bv[i1 * 2u + 1u];
        f32x4 b2a = bv[i2 * 2u], b2b = bv[i2 * 2u + 1u];
        f32x4 b3a = bv[i3 * 2u], b3b = bv[i3 * 2u + 1u];
        acc += {cvt}((u16) w0[0]) * b0a[0] + {cvt}((u16)(w0[0]>>16)) * b0a[1]
             + {cvt}((u16) w0[1]) * b0a[2] + {cvt}((u16)(w0[1]>>16)) * b0a[3]
             + {cvt}((u16) w0[2]) * b0b[0] + {cvt}((u16)(w0[2]>>16)) * b0b[1]
             + {cvt}((u16) w0[3]) * b0b[2] + {cvt}((u16)(w0[3]>>16)) * b0b[3];
        acc += {cvt}((u16) w1[0]) * b1a[0] + {cvt}((u16)(w1[0]>>16)) * b1a[1]
             + {cvt}((u16) w1[1]) * b1a[2] + {cvt}((u16)(w1[1]>>16)) * b1a[3]
             + {cvt}((u16) w1[2]) * b1b[0] + {cvt}((u16)(w1[2]>>16)) * b1b[1]
             + {cvt}((u16) w1[3]) * b1b[2] + {cvt}((u16)(w1[3]>>16)) * b1b[3];
        acc += {cvt}((u16) w2[0]) * b2a[0] + {cvt}((u16)(w2[0]>>16)) * b2a[1]
             + {cvt}((u16) w2[1]) * b2a[2] + {cvt}((u16)(w2[1]>>16)) * b2a[3]
             + {cvt}((u16) w2[2]) * b2b[0] + {cvt}((u16)(w2[2]>>16)) * b2b[1]
             + {cvt}((u16) w2[3]) * b2b[2] + {cvt}((u16)(w2[3]>>16)) * b2b[3];
        acc += {cvt}((u16) w3[0]) * b3a[0] + {cvt}((u16)(w3[0]>>16)) * b3a[1]
             + {cvt}((u16) w3[1]) * b3a[2] + {cvt}((u16)(w3[1]>>16)) * b3a[3]
             + {cvt}((u16) w3[2]) * b3b[0] + {cvt}((u16)(w3[2]>>16)) * b3b[1]
             + {cvt}((u16) w3[3]) * b3b[2] + {cvt}((u16)(w3[3]>>16)) * b3b[3];
    }}
    for (; s + step_inc < nsteps; s += 2u * step_inc) {{
        u32 s0 = s + s_rot; if (s0 >= nsteps) s0 -= nsteps;
        u32 s1 = s0 + step_inc; if (s1 >= nsteps) s1 -= nsteps;
        u32 i0 = s0 * 32u + lane, i1 = s1 * 32u + lane;
        u32x4 w0 = {ld_v('i0')}, w1 = {ld_v('i1')};
        f32x4 b0a = bv[i0 * 2u], b0b = bv[i0 * 2u + 1u];
        f32x4 b1a = bv[i1 * 2u], b1b = bv[i1 * 2u + 1u];
        acc += {cvt}((u16) w0[0]) * b0a[0] + {cvt}((u16)(w0[0]>>16)) * b0a[1]
             + {cvt}((u16) w0[1]) * b0a[2] + {cvt}((u16)(w0[1]>>16)) * b0a[3]
             + {cvt}((u16) w0[2]) * b0b[0] + {cvt}((u16)(w0[2]>>16)) * b0b[1]
             + {cvt}((u16) w0[3]) * b0b[2] + {cvt}((u16)(w0[3]>>16)) * b0b[3];
        acc += {cvt}((u16) w1[0]) * b1a[0] + {cvt}((u16)(w1[0]>>16)) * b1a[1]
             + {cvt}((u16) w1[1]) * b1a[2] + {cvt}((u16)(w1[1]>>16)) * b1a[3]
             + {cvt}((u16) w1[2]) * b1b[0] + {cvt}((u16)(w1[2]>>16)) * b1b[1]
             + {cvt}((u16) w1[3]) * b1b[2] + {cvt}((u16)(w1[3]>>16)) * b1b[3];
    }}
    for (; s < nsteps; s += step_inc) {{
        u32 s0 = s + s_rot; if (s0 >= nsteps) s0 -= nsteps;
        u32 i0 = s0 * 32u + lane;
        u32x4 w0 = {ld_v('i0')};
        f32x4 b0a = bv[i0 * 2u], b0b = bv[i0 * 2u + 1u];
        acc += {cvt}((u16) w0[0]) * b0a[0] + {cvt}((u16)(w0[0]>>16)) * b0a[1]
             + {cvt}((u16) w0[1]) * b0a[2] + {cvt}((u16)(w0[1]>>16)) * b0a[3]
             + {cvt}((u16) w0[2]) * b0b[0] + {cvt}((u16)(w0[2]>>16)) * b0b[1]
             + {cvt}((u16) w0[3]) * b0b[2] + {cvt}((u16)(w0[3]>>16)) * b0b[3];
    }}
    if (step_start == 0u) {{
        for (u32 kk = (nsteps << 8) + lane; kk < k; kk += 32u) {{
            acc += {ld_tail} * bf[kk];
        }}
    }}
"""
        return _loop
    # Unified F16/BF16 MV1 & Split-K (runtime is_bf16 flag; zero inner-loop overhead)
    def _emit_fp16_pair():
        cond_dlc = "(u64)k * 2ULL <= 0x7fffffffULL"
        occ128 = "amdgpu_flat_work_group_size(128, 128), amdgpu_waves_per_eu(8, 16)"
        def _mk_mv1_body(cvt, is_dlc):
            return f"""
    const u32 lane = LID_X() & 31u;
    const u32 wid = uni_u32_(LID_X() >> 5);
    const u32 row = uni_u32_(WG_X() * 4u + wid);
    if (row >= n) return;
    const u8 * arow = a + (u64) row * a_nb1;
    const float * bf = (const float *) b;
    float acc = 0.0f;
    const u32 step_start = 0u;
    const u32 step_inc = 1u;
{fp16_bf16_loop(cvt)(is_dlc, False)}
    float res = mv_warp_sum_dpp_(acc);
    if (lane == 0u) *(float *) (c + (u64) row * c_nb0) = add_p ? (res + add_p[row]) : res;
"""
        def _mk_sk_body(cvt, is_dlc):
            return f"""
    const u32 lane = LID_X() & 31u;
    const u32 wid = uni_u32_(LID_X() >> 5);
    const u32 row = uni_u32_(WG_X());
    if (row >= n) return;
    const u8 * arow = a + (u64) row * a_nb1;
    const float * bf = (const float *) b;
    float acc = 0.0f;
    const u32 step_start = wid;
    const u32 step_inc = 4u;
{fp16_bf16_loop(cvt)(is_dlc, True)}
    float wsum = mv_warp_sum_dpp_(acc);
    if (lane == 0u) lds_red[wid] = wsum;
    BARRIER();
    if (LID_X() == 0u) {{
        float res = (lds_red[0] + lds_red[1]) + (lds_red[2] + lds_red[3]);
        *(float *) (c + (u64) row * c_nb0) = add_p ? (res + add_p[row]) : res;
    }}
"""
        def _wrap_dlc(b_dlc, b_ca):
            return f"""    if (__builtin_expect((kfd_slc & 1u) != 0u && ({cond_dlc}), 1)) {{
{b_dlc}
    }} else {{
{b_ca}
    }}"""
        def _mk_m8_body(cvt):
            return f"""
    const u32 lane = LID_X() & 31u;
    const u32 wid  = uni_u32_(LID_X() >> 5);
    const u32 row  = uni_u32_(WG_X() * 4u + wid);
    if (row >= n) return;
    const u32 m_off = uni_u32_(WG_Y() * 8u);
    if (m_off >= m_u) return;
    const u32 m_rem = uni_u32_(m_u - m_off);
    const u8 * arow = a + (u64)row * a_nb1;
    const u8 * b_m  = b + (u64)m_off * b_nb1;
    const float * bp0 = (const float *)(b_m);
    const float * bp1 = (const float *)(b_m + (u64)(m_rem > 1u ? 1u : 0u) * b_nb1);
    const float * bp2 = (const float *)(b_m + (u64)(m_rem > 2u ? 2u : 0u) * b_nb1);
    const float * bp3 = (const float *)(b_m + (u64)(m_rem > 3u ? 3u : 0u) * b_nb1);
    const float * bp4 = (const float *)(b_m + (u64)(m_rem > 4u ? 4u : 0u) * b_nb1);
    const float * bp5 = (const float *)(b_m + (u64)(m_rem > 5u ? 5u : 0u) * b_nb1);
    const float * bp6 = (const float *)(b_m + (u64)(m_rem > 6u ? 6u : 0u) * b_nb1);
    const float * bp7 = (const float *)(b_m + (u64)(m_rem > 7u ? 7u : 0u) * b_nb1);
    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    float acc4 = 0.0f, acc5 = 0.0f, acc6 = 0.0f, acc7 = 0.0f;
    const u32 nsteps = k >> 8;
    const bool use_dlc = (uni_u32_(kfd_slc & 1u) != 0u) && ({cond_dlc});
    __amdgpu_buffer_rsrc_t ra = mv_buf_rsrc_(arow, use_dlc ? (k * 2u) : 0u);
    const u32x4 * av = (const u32x4 *)arow;
    const u32 s_rot = (nsteps >= 8u) ? ((row * 3u) & 7u) : 0u;
    #define FP16_M8_DOT_(BP_, ACC_) do {{ \\
        f32x4 ba_ = *(const f32x4 *)((BP_) + kb), bb_ = *(const f32x4 *)((BP_) + kb + 4u); \\
        (ACC_) += f0*ba_[0] + f1*ba_[1] + f2*ba_[2] + f3*ba_[3] \\
                + f4*bb_[0] + f5*bb_[1] + f6*bb_[2] + f7*bb_[3]; \\
        __builtin_amdgcn_sched_barrier(0); \\
    }} while (0)
    #pragma clang loop unroll(disable)
    for (u32 s = 0u; s < nsteps; ++s) {{
        u32 s0 = s + s_rot; if (s0 >= nsteps) s0 -= nsteps;
        u32 i0 = s0 * 32u + lane;
        u32x4 w0 = use_dlc ? mv_ld_dlc_b128_(ra, i0 * 16u) : av[i0];
        const float f0 = {cvt}((u16)w0[0]), f1 = {cvt}((u16)(w0[0] >> 16));
        const float f2 = {cvt}((u16)w0[1]), f3 = {cvt}((u16)(w0[1] >> 16));
        const float f4 = {cvt}((u16)w0[2]), f5 = {cvt}((u16)(w0[2] >> 16));
        const float f6 = {cvt}((u16)w0[3]), f7 = {cvt}((u16)(w0[3] >> 16));
        const u32 kb = i0 * 8u;
        FP16_M8_DOT_(bp0, acc0);
        FP16_M8_DOT_(bp1, acc1);
        FP16_M8_DOT_(bp2, acc2);
        FP16_M8_DOT_(bp3, acc3);
        if (m_rem > 4u) {{
            FP16_M8_DOT_(bp4, acc4);
            FP16_M8_DOT_(bp5, acc5);
            FP16_M8_DOT_(bp6, acc6);
            FP16_M8_DOT_(bp7, acc7);
        }}
    }}
    #undef FP16_M8_DOT_
    for (u32 kk = (nsteps << 8) + lane; kk < k; kk += 32u) {{
        const float fv = use_dlc ? {cvt}(mv_ld_dlc_b16_(ra, kk * 2u)) : {cvt}(((const u16 *)arow)[kk]);
        acc0 += fv * bp0[kk]; acc1 += fv * bp1[kk]; acc2 += fv * bp2[kk]; acc3 += fv * bp3[kk];
        if (m_rem > 4u) {{
            acc4 += fv * bp4[kk]; acc5 += fv * bp5[kk]; acc6 += fv * bp6[kk]; acc7 += fv * bp7[kk];
        }}
    }}
    float s0, s1, s2, s3, s4 = 0.0f, s5 = 0.0f, s6 = 0.0f, s7 = 0.0f;
    mv_warp_sum4_dpp_(&s0, &s1, &s2, &s3, acc0, acc1, acc2, acc3);
    if (m_rem > 4u) mv_warp_sum4_dpp_(&s4, &s5, &s6, &s7, acc4, acc5, acc6, acc7);
    if (lane == 0u) {{
        u8 * cr = c + (u64)row * c_nb0 + (u64)m_off * c_nb1;
        const float * add_b = add_p ? (add_p + (u64)row + (u64)m_off * (u64)add_stride_m) : (const float *)0;
        *(float *)(cr) = add_b ? (s0 + add_b[0u]) : s0;
        if (1u < m_rem) *(float *)(cr + c_nb1 * 1u) = add_b ? (s1 + add_b[(u64)add_stride_m * 1u]) : s1;
        if (2u < m_rem) *(float *)(cr + c_nb1 * 2u) = add_b ? (s2 + add_b[(u64)add_stride_m * 2u]) : s2;
        if (3u < m_rem) *(float *)(cr + c_nb1 * 3u) = add_b ? (s3 + add_b[(u64)add_stride_m * 3u]) : s3;
        if (4u < m_rem) *(float *)(cr + c_nb1 * 4u) = add_b ? (s4 + add_b[(u64)add_stride_m * 4u]) : s4;
        if (5u < m_rem) *(float *)(cr + c_nb1 * 5u) = add_b ? (s5 + add_b[(u64)add_stride_m * 5u]) : s5;
        if (6u < m_rem) *(float *)(cr + c_nb1 * 6u) = add_b ? (s6 + add_b[(u64)add_stride_m * 6u]) : s6;
        if (7u < m_rem) *(float *)(cr + c_nb1 * 7u) = add_b ? (s7 + add_b[(u64)add_stride_m * 7u]) : s7;
    }}
"""
        fp_params = list(params) + ["u32 kfd_slc", "u32 is_bf16", "u32 m", "u64 b_nb1", "u64 c_nb1", "u32 add_stride_m"]
        body_sk = f"""    __attribute__((address_space(3), aligned(16))) static float lds_red[4];
    const u32 m_u = uni_u32_(m);
    if (__builtin_expect(m_u <= 1u, 1)) {{
        if (uni_u32_(is_bf16) != 0u) {{
{_wrap_dlc(_mk_sk_body("bf16_to_f32", True), _mk_sk_body("bf16_to_f32", False))}
        }} else {{
{_wrap_dlc(_mk_sk_body("fp16_to_f32", True), _mk_sk_body("fp16_to_f32", False))}
        }}
    }} else {{
        if (uni_u32_(is_bf16) != 0u) {{
{_mk_m8_body("bf16_to_f32")}
        }} else {{
{_mk_m8_body("fp16_to_f32")}
        }}
    }}"""
        # k_mv1_fp16 removed (routed to k_mv_sk_fp16)
        out.append(emit_kernel("k_mv_sk_fp16", fp_params, body_sk, occ128))
    _emit_fp16_pair()

    # --- Q8_0: 2 lanes/block (b16 d + b128 qs), B-before-A_next pipelined, mv_dot4_u8_, aux=4 dlc / aux=0 ca (AoS + R=4 AoSoA) ---
    def _q8_0_loop_impl(is_dlc, is_sk, is_soa):
        if is_soa:
            q_add_s = (
                "const u32 rt = uni_u32_(row >> 4);\n"
                "    const u32 rl = uni_u32_(row & 15u);\n"
                "    const u32 rl_q = rl * 64u + g2 * 16u;\n"
                "    const u32 rl_d = 1024u + rl * 4u;"
            )
            ptr_init = (
                "const u64 rt_bytes = (u64)(k >> 6) * 1088u;\n"
                "    const u8 * rt_base = a + (u64)rt * rt_bytes;"
            )
            ld_init = (
                f"{ptr_init}\n"
                "    __amdgpu_buffer_rsrc_t ra = mv_buf_rsrc_(rt_base, (u32)rt_bytes);"
            ) if is_dlc else ptr_init
            def ld_blk(pfx, b_var):
                if is_dlc:
                    return (f"u32 _t_{pfx} = (({b_var}) >> 1) * 1088u, _s_{pfx} = ({b_var}) & 1u; "
                            f"q_{pfx} = mv_ld_dlc_b128_(ra, _t_{pfx} + rl_q + _s_{pfx} * 32u); "
                            f"d_{pfx} = mv_ld_dlc_b16_(ra, _t_{pfx} + rl_d + _s_{pfx} * 2u);")
                return (f"u64 _t_{pfx} = (u64)(({b_var}) >> 1) * 1088u; u32 _s_{pfx} = ({b_var}) & 1u; "
                        f"q_{pfx} = *(const u32x4 *)(rt_base + _t_{pfx} + rl_q + _s_{pfx} * 32u); "
                        f"d_{pfx} = *(const u16 *)(rt_base + _t_{pfx} + rl_d + _s_{pfx} * 2u);")
        else:
            q_add_s = "const u32 q_add = 2u + g2 * 16u;"
            ld_init = "__amdgpu_buffer_rsrc_t ra = mv_buf_rsrc_(arow, nblocks * 34u);" if is_dlc else ""
            def ld_blk(pfx, b_var):
                if is_dlc:
                    return f"u32 _o_{pfx} = ({b_var}) * 34u; q_{pfx} = mv_ld_dlc_b128_(ra, _o_{pfx} + q_add); d_{pfx} = mv_ld_dlc_b16_(ra, _o_{pfx});"
                return f"const u8 * _p_{pfx} = arow + (u64)({b_var}) * 34u; q_{pfx} = *(const u32x4_u *)(_p_{pfx} + q_add); d_{pfx} = *(const u16_u *)_p_{pfx};"
        return f"""
    const u32 nblocks = k >> 5;
    const u32 bi_l = lane >> 1;
    const u32 g2 = lane & 1u;
    {q_add_s}
    {ld_init}
    const u32 nsteps = nblocks >> 4;
    const u32 b_t = (nsteps << 4) + bi_l;
    const bool has_t = (b_t < nblocks);
    #define Q8_2L_COMP_(D_, Q_, B0_, B1_, B2_, B3_) do {{ \\
        float vs_ = 128.0f * (((B0_)[0]+(B0_)[1]+(B0_)[2]+(B0_)[3]) + ((B1_)[0]+(B1_)[1]+(B1_)[2]+(B1_)[3]) \\
                            + ((B2_)[0]+(B2_)[1]+(B2_)[2]+(B2_)[3]) + ((B3_)[0]+(B3_)[1]+(B3_)[2]+(B3_)[3])); \\
        float s_ = mv_dot4_u8_((Q_)[0]^0x80808080u, (B0_)) + mv_dot4_u8_((Q_)[1]^0x80808080u, (B1_)) \\
                 + mv_dot4_u8_((Q_)[2]^0x80808080u, (B2_)) + mv_dot4_u8_((Q_)[3]^0x80808080u, (B3_)); \\
        acc += fp16_to_f32(D_) * (s_ - vs_); \\
    }} while (0)
    if (nsteps > 0u) {{
        u32 b_c = bi_l;
        u16 d_c = 0u, d_n = 0u;
        u32x4 q_c = {{0u,0u,0u,0u}}, q_n = {{0u,0u,0u,0u}};
        {ld_blk('c', 'b_c')}
        #pragma clang loop unroll(disable)
        for (u32 s = 1u; s < nsteps; ++s) {{
            const float * bp_ = bf + (u64)b_c * 32u + g2 * 16u;
            f32x4 v0_ = *(const f32x4 *)(bp_ + 0u), v1_ = *(const f32x4 *)(bp_ + 4u);
            f32x4 v2_ = *(const f32x4 *)(bp_ + 8u), v3_ = *(const f32x4 *)(bp_ + 12u);
            __builtin_amdgcn_sched_barrier(0);
            u32 b_n = (s << 4) + bi_l;
            {ld_blk('n', 'b_n')}
            __builtin_amdgcn_sched_barrier(0);
            Q8_2L_COMP_(d_c, q_c, v0_, v1_, v2_, v3_);
            b_c = b_n; d_c = d_n; q_c = q_n;
        }}
        {{
            const float * bp_ = bf + (u64)b_c * 32u + g2 * 16u;
            f32x4 v0_ = *(const f32x4 *)(bp_ + 0u), v1_ = *(const f32x4 *)(bp_ + 4u);
            f32x4 v2_ = *(const f32x4 *)(bp_ + 8u), v3_ = *(const f32x4 *)(bp_ + 12u);
            __builtin_amdgcn_sched_barrier(0);
            if (has_t) {{ {ld_blk('n', 'b_t')} }}
            __builtin_amdgcn_sched_barrier(0);
            Q8_2L_COMP_(d_c, q_c, v0_, v1_, v2_, v3_);
            if (has_t) {{
                const float * bpt_ = bf + (u64)b_t * 32u + g2 * 16u;
                f32x4 t0_ = *(const f32x4 *)(bpt_ + 0u), t1_ = *(const f32x4 *)(bpt_ + 4u);
                f32x4 t2_ = *(const f32x4 *)(bpt_ + 8u), t3_ = *(const f32x4 *)(bpt_ + 12u);
                Q8_2L_COMP_(d_n, q_n, t0_, t1_, t2_, t3_);
            }}
        }}
    }} else if (has_t) {{
        const float * bpt_ = bf + (u64)b_t * 32u + g2 * 16u;
        f32x4 t0_ = *(const f32x4 *)(bpt_ + 0u), t1_ = *(const f32x4 *)(bpt_ + 4u);
        f32x4 t2_ = *(const f32x4 *)(bpt_ + 8u), t3_ = *(const f32x4 *)(bpt_ + 12u);
        __builtin_amdgcn_sched_barrier(0);
        u16 d_c = 0u; u32x4 q_c = {{0u,0u,0u,0u}};
        {ld_blk('c', 'b_t')}
        __builtin_amdgcn_sched_barrier(0);
        Q8_2L_COMP_(d_c, q_c, t0_, t1_, t2_, t3_);
    }}
    #undef Q8_2L_COMP_
"""
    emit_mv_pair_dlc("q8_0", "(u64)(k >> 5) * 34ULL <= 0x7fffffffULL",
                     lambda _: "", lambda is_dlc, is_sk: _q8_0_loop_impl(is_dlc, is_sk, False), emit_sk=False,
                     soa_setup_fn=lambda _: "", soa_loop_fn=lambda is_dlc, is_sk: _q8_0_loop_impl(is_dlc, is_sk, True),
                     cond_soa_dlc="(u64)(k >> 6) * 1088ULL <= 0x7fffffffULL")

    # --- Shared 2-lane/block B-before-A_next software-pipelined builder for Q4_0, Q4_1, Q5_1, MXFP4 ---
    # 16 blocks (512 elems) per wave step, contiguous warp split for _sk_, aux=4 dlc / aux=0 ca, 0 ds_bpermute!
    def emit_q32_2l_pair(tname, blk_bytes, decl_fn, load_dlc_fn, load_ca_fn, comp_fn, asgn_fn, extra_setup="",
                         soa_init_fn=None, soa_load_dlc_fn=None, soa_load_ca_fn=None, soa_extra_setup=None, cond_soa_dlc=None):
        cond_dlc = f"(u64)(k >> 5) * {blk_bytes}ULL <= 0x7fffffffULL"
        def _mk_loop(is_soa):
            def _loop(is_dlc, is_sk):
                if is_soa:
                    ld_init = soa_init_fn(is_dlc)
                    ld_fn = soa_load_dlc_fn if is_dlc else soa_load_ca_fn
                    ex_s = soa_extra_setup
                else:
                    ld_init = f"__amdgpu_buffer_rsrc_t ra = mv_buf_rsrc_(arow, nblocks * {blk_bytes}u);" if is_dlc else ""
                    ld_fn = load_dlc_fn if is_dlc else load_ca_fn
                    ex_s = extra_setup
                if is_sk:
                    range_code = """
    const u32 b_beg = (wid * nblocks) >> 2;
    const u32 b_end = ((wid + 1u) * nblocks) >> 2;"""
                else:
                    range_code = """
    const u32 b_beg = 0u;
    const u32 b_end = nblocks;"""
                return f"""
    const u32 nblocks = k >> 5;
    const u32 bi_l = lane >> 1;
    const u32 half = lane & 1u;
{ex_s}
    {ld_init}
{range_code}
    const u32 n_loc = b_end - b_beg;
    const u32 nsteps_l = n_loc >> 4;
    const u32 b_t = b_beg + (nsteps_l << 4) + bi_l;
    const bool has_t = (b_t < b_end);
    if (nsteps_l > 0u) {{
        u32 b_c = b_beg + bi_l;
        {decl_fn('c')}
        {decl_fn('n')}
        {ld_fn('c', 'b_c')}
        #pragma clang loop unroll(disable)
        for (u32 s = 1u; s < nsteps_l; ++s) {{
            const float * bp_ = bf + (u64)b_c * 32u + half * 8u;
            f32x4 bl0_ = *(const f32x4 *)(bp_ + 0u),  bl1_ = *(const f32x4 *)(bp_ + 4u);
            f32x4 bh0_ = *(const f32x4 *)(bp_ + 16u), bh1_ = *(const f32x4 *)(bp_ + 20u);
            __builtin_amdgcn_sched_barrier(0);
            u32 b_n = b_beg + (s << 4) + bi_l;
            {ld_fn('n', 'b_n')}
            __builtin_amdgcn_sched_barrier(0);
            {comp_fn('c', 'bl0_', 'bl1_', 'bh0_', 'bh1_')}
            b_c = b_n; {asgn_fn('c', 'n')}
        }}
        {{
            const float * bp_ = bf + (u64)b_c * 32u + half * 8u;
            f32x4 bl0_ = *(const f32x4 *)(bp_ + 0u),  bl1_ = *(const f32x4 *)(bp_ + 4u);
            f32x4 bh0_ = *(const f32x4 *)(bp_ + 16u), bh1_ = *(const f32x4 *)(bp_ + 20u);
            __builtin_amdgcn_sched_barrier(0);
            if (has_t) {{ {ld_fn('n', 'b_t')} }}
            __builtin_amdgcn_sched_barrier(0);
            {comp_fn('c', 'bl0_', 'bl1_', 'bh0_', 'bh1_')}
            if (has_t) {{
                const float * bpt_ = bf + (u64)b_t * 32u + half * 8u;
                f32x4 tl0_ = *(const f32x4 *)(bpt_ + 0u),  tl1_ = *(const f32x4 *)(bpt_ + 4u);
                f32x4 th0_ = *(const f32x4 *)(bpt_ + 16u), th1_ = *(const f32x4 *)(bpt_ + 20u);
                {comp_fn('n', 'tl0_', 'tl1_', 'th0_', 'th1_')}
            }}
        }}
    }} else if (has_t) {{
        {decl_fn('c') if tname == 'mxfp4' else ''}
        {ld_fn('c', 'b_t') if tname == 'mxfp4' else ''}
        const float * bpt_ = bf + (u64)b_t * 32u + half * 8u;
        f32x4 tl0_ = *(const f32x4 *)(bpt_ + 0u),  tl1_ = *(const f32x4 *)(bpt_ + 4u);
        f32x4 th0_ = *(const f32x4 *)(bpt_ + 16u), th1_ = *(const f32x4 *)(bpt_ + 20u);
        {'' if tname == 'mxfp4' else '__builtin_amdgcn_sched_barrier(0);'}
        {'' if tname == 'mxfp4' else decl_fn('c')}
        {'' if tname == 'mxfp4' else ld_fn('c', 'b_t')}
        {'' if tname == 'mxfp4' else '__builtin_amdgcn_sched_barrier(0);'}
        {comp_fn('c', 'tl0_', 'tl1_', 'th0_', 'th1_')}
    }}
"""
            return _loop
        if soa_init_fn is not None:
            emit_mv_pair_dlc(tname, cond_dlc, lambda _: "", _mk_loop(False), emit_sk=True,
                             soa_setup_fn=lambda _: "", soa_loop_fn=_mk_loop(True), cond_soa_dlc=cond_soa_dlc,
                             emit_mv1=(tname == "mxfp4"))
        else:
            emit_mv_pair_dlc(tname, cond_dlc, lambda _: "", _mk_loop(False), emit_sk=True,
                             emit_mv1=(tname == "mxfp4"))

    # --- Q4_0 (18B): 2 lanes/block, b64 qs before b16 d, mv_dot4_u8_, B-before-A_next (AoS + SoA) ---
    emit_q32_2l_pair(
        "q4_0", 18,
        decl_fn=lambda p: f"u16 d_{p} = 0u; u32x2 q_{p} = {{0u, 0u}};",
        load_dlc_fn=lambda p, b: f"u32 _o_{p} = ({b}) * 18u; q_{p} = mv_ld_dlc_b64_(ra, _o_{p} + q_add); d_{p} = mv_ld_dlc_b16_(ra, _o_{p});",
        load_ca_fn=lambda p, b: f"const u8 * _p_{p} = arow + (u64)({b}) * 18u; q_{p} = *(const u32x2_u *)(_p_{p} + q_add); d_{p} = *(const u16_u *)_p_{p};",
        comp_fn=lambda p, l0, l1, h0, h1: (
            f"float _bs = (({l0}[0]+{l0}[1])+({l0}[2]+{l0}[3])) + (({l1}[0]+{l1}[1])+({l1}[2]+{l1}[3])) "
            f"+ (({h0}[0]+{h0}[1])+({h0}[2]+{h0}[3])) + (({h1}[0]+{h1}[1])+({h1}[2]+{h1}[3])); "
            f"float _s = mv_dot4_u8_(q_{p}[0] & 0x0f0f0f0fu, {l0}) + mv_dot4_u8_((q_{p}[0] >> 4) & 0x0f0f0f0fu, {h0}) "
            f"+ mv_dot4_u8_(q_{p}[1] & 0x0f0f0f0fu, {l1}) + mv_dot4_u8_((q_{p}[1] >> 4) & 0x0f0f0f0fu, {h1}); "
            f"acc += fp16_to_f32(d_{p}) * (_s - 8.0f * _bs);"
        ),
        asgn_fn=lambda d, s: f"d_{d} = d_{s}; q_{d} = q_{s};",
        extra_setup="    const u32 q_add = 2u + half * 8u;",
        soa_init_fn=lambda is_dlc: (
            "const u64 rt_bytes = (u64)(k >> 6) * 576u;\n"
            "    const u8 * rt_base = a + (u64)rt * rt_bytes;"
            + ("\n    __amdgpu_buffer_rsrc_t ra = mv_buf_rsrc_(rt_base, (u32)rt_bytes);" if is_dlc else "")
        ),
        soa_load_dlc_fn=lambda p, b: f"u32 _t_{p} = (({b}) >> 1) * 576u, _s_{p} = ({b}) & 1u; q_{p} = mv_ld_dlc_b64_(ra, _t_{p} + rl_q + _s_{p} * 16u); d_{p} = mv_ld_dlc_b16_(ra, _t_{p} + rl_d + _s_{p} * 2u);",
        soa_load_ca_fn=lambda p, b: f"u64 _t_{p} = (u64)(({b}) >> 1) * 576u; u32 _s_{p} = ({b}) & 1u; q_{p} = *(const u32x2 *)(rt_base + _t_{p} + rl_q + _s_{p} * 16u); d_{p} = *(const u16 *)(rt_base + _t_{p} + rl_d + _s_{p} * 2u);",
        soa_extra_setup="    const u32 rt = uni_u32_(row >> 4);\n    const u32 rl = uni_u32_(row & 15u);\n    const u32 rl_q = rl * 32u + half * 8u;\n    const u32 rl_d = 512u + rl * 4u;",
        cond_soa_dlc="(u64)(k >> 6) * 576ULL <= 0x7fffffffULL"
    )

    # Q4_1 routed to universal k_mv1_allquant (w14d)

    # --- Q5_1 (24B): 2 lanes/block, b64 [dm, qh] + b64 qs, SWAR mv_q5_hb_ + mv_dot4_u8_, B-before-A_next (AoS + SoA) ---
    emit_q32_2l_pair(
        "q5_1", 24,
        decl_fn=lambda p: f"u32x2 h_{p} = {{0u, 0u}}, q_{p} = {{0u, 0u}};",
        load_dlc_fn=lambda p, b: f"u32 _o_{p} = ({b}) * 24u; h_{p} = mv_ld_dlc_b64_(ra, _o_{p}); q_{p} = mv_ld_dlc_b64_(ra, _o_{p} + q_add);",
        load_ca_fn=lambda p, b: f"const u8 * _p_{p} = arow + (u64)({b}) * 24u; h_{p} = *(const u32x2_u *)_p_{p}; q_{p} = *(const u32x2_u *)(_p_{p} + q_add);",
        comp_fn=lambda p, l0, l1, h0, h1: (
            f"float _bs = (({l0}[0]+{l0}[1])+({l0}[2]+{l0}[3])) + (({l1}[0]+{l1}[1])+({l1}[2]+{l1}[3])) "
            f"+ (({h0}[0]+{h0}[1])+({h0}[2]+{h0}[3])) + (({h1}[0]+{h1}[1])+({h1}[2]+{h1}[3])); "
            f"float _s = mv_dot4_u8_((q_{p}[0] & 0x0f0f0f0fu) | mv_q5_hb_((h_{p}[1] >> sh_lo) & 15u), {l0}) "
            f"+ mv_dot4_u8_(((q_{p}[0] >> 4) & 0x0f0f0f0fu) | mv_q5_hb_((h_{p}[1] >> sh_hi) & 15u), {h0}) "
            f"+ mv_dot4_u8_((q_{p}[1] & 0x0f0f0f0fu) | mv_q5_hb_((h_{p}[1] >> (sh_lo + 4u)) & 15u), {l1}) "
            f"+ mv_dot4_u8_(((q_{p}[1] >> 4) & 0x0f0f0f0fu) | mv_q5_hb_((h_{p}[1] >> (sh_hi + 4u)) & 15u), {h1}); "
            f"acc += fp16_to_f32((u16)h_{p}[0]) * _s + fp16_to_f32((u16)(h_{p}[0] >> 16)) * _bs;"
        ),
        asgn_fn=lambda d, s: f"h_{d} = h_{s}; q_{d} = q_{s};",
        extra_setup="    const u32 q_add = 8u + half * 8u;\n    const u32 sh_lo = half * 8u;\n    const u32 sh_hi = 16u + half * 8u;",
        soa_init_fn=lambda is_dlc: (
            "const u64 rt_bytes = (u64)(k >> 6) * 768u;\n"
            "    const u8 * rt_base = a + (u64)rt * rt_bytes;"
            + ("\n    __amdgpu_buffer_rsrc_t ra = mv_buf_rsrc_(rt_base, (u32)rt_bytes);" if is_dlc else "")
        ),
        soa_load_dlc_fn=lambda p, b: f"u32 _t_{p} = (({b}) >> 1) * 768u, _s_{p} = ({b}) & 1u; h_{p} = mv_ld_dlc_b64_(ra, _t_{p} + rl_h + _s_{p} * 8u); q_{p} = mv_ld_dlc_b64_(ra, _t_{p} + rl_q + _s_{p} * 16u);",
        soa_load_ca_fn=lambda p, b: f"u64 _t_{p} = (u64)(({b}) >> 1) * 768u; u32 _s_{p} = ({b}) & 1u; h_{p} = *(const u32x2 *)(rt_base + _t_{p} + rl_h + _s_{p} * 8u); q_{p} = *(const u32x2 *)(rt_base + _t_{p} + rl_q + _s_{p} * 16u);",
        soa_extra_setup="    const u32 rt = uni_u32_(row >> 4);\n    const u32 rl = uni_u32_(row & 15u);\n    const u32 rl_q = rl * 32u + half * 8u;\n    const u32 rl_h = 512u + rl * 16u;\n    const u32 sh_lo = half * 8u;\n    const u32 sh_hi = 16u + half * 8u;",
        cond_soa_dlc="(u64)(k >> 6) * 768ULL <= 0x7fffffffULL"
    )

    # --- MXFP4 (17B): 2 lanes/block, b8 e + b64 qs, direct FP16 perm LUT + v_fma_mix_f32 (0 _bs, 0 ds_bpermute), B-before-A_next (AoS + SoA) ---
    emit_q32_2l_pair(
        "mxfp4", 17,
        decl_fn=lambda p: f"u8 e_{p} = 0u; u32x2 q_{p} = {{0u, 0u}};",
        load_dlc_fn=lambda p, b: f"u32 _o_{p} = ({b}) * 17u; e_{p} = mv_ld_dlc_b8_(ra, _o_{p}); q_{p} = mv_ld_dlc_b64_(ra, _o_{p} + q_add);",
        load_ca_fn=lambda p, b: f"const u8 * _p_{p} = arow + (u64)({b}) * 17u; e_{p} = _p_{p}[0]; q_{p} = *(const u32x2_u *)(_p_{p} + q_add);",
        comp_fn=lambda p, l0, l1, h0, h1: (
            f"float _s0 = 0.0f, _s1 = 0.0f; "
            f"mv_fp4_dot4_lo_(q_{p}[0], {l0}, &_s0, &_s1); "
            f"mv_fp4_dot4_hi_(q_{p}[0], {h0}, &_s0, &_s1); "
            f"mv_fp4_dot4_lo_(q_{p}[1], {l1}, &_s0, &_s1); "
            f"mv_fp4_dot4_hi_(q_{p}[1], {h1}, &_s0, &_s1); "
            f"acc += e8m0_half(e_{p}) * (_s0 + _s1);"
        ),
        asgn_fn=lambda d, s: f"e_{d} = e_{s}; q_{d} = q_{s};",
        extra_setup="    const u32 q_add = 1u + half * 8u;",
        soa_init_fn=lambda is_dlc: (
            "const u64 rt_bytes = (u64)(k >> 6) * 136u;\n"
            "    const u8 * rt_base = a + (u64)rt * rt_bytes;"
            + ("\n    __amdgpu_buffer_rsrc_t ra = mv_buf_rsrc_(rt_base, (u32)rt_bytes);" if is_dlc else "")
        ),
        soa_load_dlc_fn=lambda p, b: f"u32 _t_{p} = (({b}) >> 1) * 136u, _s_{p} = ({b}) & 1u; e_{p} = mv_ld_dlc_b8_(ra, _t_{p} + rl_e + _s_{p}); q_{p} = mv_ld_dlc_b64_(ra, _t_{p} + rl_q + _s_{p} * 16u);",
        soa_load_ca_fn=lambda p, b: f"u64 _t_{p} = (u64)(({b}) >> 1) * 136u; u32 _s_{p} = ({b}) & 1u; e_{p} = rt_base[_t_{p} + rl_e + _s_{p}]; q_{p} = *(const u32x2 *)(rt_base + _t_{p} + rl_q + _s_{p} * 16u);",
        soa_extra_setup="    const u32 rt = uni_u32_(row >> 2);\n    const u32 rl = uni_u32_(row & 3u);\n    const u32 rl_q = rl * 32u + half * 8u;\n    const u32 rl_e = 128u + rl * 2u;",
        cond_soa_dlc="(u64)(k >> 6) * 136ULL <= 0x7fffffffULL"
    )

    sw_params = ["const u8 * ag", "const u8 * au", "const u8 * b", "u8 * c",
                 "u32 n", "u32 k", "u64 ag_nb1", "u64 au_nb1", "u64 c_nb0"]
    # 8-lane/row short-K BF16 matvec (4 rows/wave = 16 rows/WG, wave-uniform base for aux=4 dlc!)
    def mk_mv8_bf16(is_dlc):
        ld_setup = """
    const u32 wid   = uni_u32_(LID_X() >> 5);
    const u32 row0  = uni_u32_(WG_X() * 16u + wid * 4u);
    const u32 rem_r = (n - row0 > 4u) ? 3u : (n - row0 - 1u);
    const u32 wbytes = rem_r * (u32)a_nb1 + k * 2u;
    __amdgpu_buffer_rsrc_t ra = mv_buf_rsrc_(a + (u64)row0 * a_nb1, wbytes);
    const u32 q_off = (lane >> 3) * (u32)a_nb1;""" if is_dlc else """
    const u32x4 * av = (const u32x4 *)(a + (u64)row * a_nb1);"""
        ld_v = (lambda idx: f"mv_ld_dlc_b128_(ra, q_off + ({idx}) * 16u)") if is_dlc else (lambda idx: f"av[{idx}]")
        return f"""
    const u32 lane = LID_X() & 31u;
    const u32 q_id = LID_X() >> 3;
    const u32 e8   = lane & 7u;
    const u32 row  = WG_X() * 16u + q_id;
    if (row >= n) return;
{ld_setup}
    const f32x4 * bv = (const f32x4 *) b;
    float acc = 0.0f;
    const u32 n8 = k >> 6;
    #define BF16_D8_(W_, BA_, BB_) ( \\
        bf16_to_f32((u16)(W_)[0])*(BA_)[0] + bf16_to_f32((u16)((W_)[0]>>16))*(BA_)[1] + \\
        bf16_to_f32((u16)(W_)[1])*(BA_)[2] + bf16_to_f32((u16)((W_)[1]>>16))*(BA_)[3] + \\
        bf16_to_f32((u16)(W_)[2])*(BB_)[0] + bf16_to_f32((u16)((W_)[2]>>16))*(BB_)[1] + \\
        bf16_to_f32((u16)(W_)[3])*(BB_)[2] + bf16_to_f32((u16)((W_)[3]>>16))*(BB_)[3])
    for (u32 s = 0u; s + 3u < n8; s += 4u) {{
        u32 i0 = (s + 0u) * 8u + e8, i1 = (s + 1u) * 8u + e8;
        u32 i2 = (s + 2u) * 8u + e8, i3 = (s + 3u) * 8u + e8;
        u32x4 w0 = {ld_v('i0')}, w1 = {ld_v('i1')}, w2 = {ld_v('i2')}, w3 = {ld_v('i3')};
        acc += BF16_D8_(w0, bv[i0*2u], bv[i0*2u+1u]);
        acc += BF16_D8_(w1, bv[i1*2u], bv[i1*2u+1u]);
        acc += BF16_D8_(w2, bv[i2*2u], bv[i2*2u+1u]);
        acc += BF16_D8_(w3, bv[i3*2u], bv[i3*2u+1u]);
    }}
    #undef BF16_D8_
    union {{ float f; u32 u; }} a_, b_;
    a_.f = acc; b_.u = (u32) __builtin_amdgcn_ds_bpermute((int)((lane ^ 4u) * 4u), (int)a_.u); a_.f += b_.f;
    b_.u = (u32) __builtin_amdgcn_ds_bpermute((int)((lane ^ 2u) * 4u), (int)a_.u); a_.f += b_.f;
    b_.u = (u32) __builtin_amdgcn_ds_bpermute((int)((lane ^ 1u) * 4u), (int)a_.u); a_.f += b_.f;
    if (e8 == 0u) *(float *)(c + (u64)row * c_nb0) = add_p ? (a_.f + add_p[row]) : a_.f;
"""
    # k_mv8_bf16 removed (routed to k_mv_sk_fp16)

    occ128_sw = "amdgpu_flat_work_group_size(128, 128), amdgpu_waves_per_eu(8, 16)"
    occ256_mv = "amdgpu_flat_work_group_size(256, 256), amdgpu_waves_per_eu(8, 16)"
    hc_pre_params = ["const u8 * a", "const u8 * h", "const u8 * x", "u8 * dst",
                     "u32 n_embd", "u32 k", "float scale", "u64 a_nb1", "u64 x_nb1"]
    # k_mv_sk_swiglu_{bf16,f16}, k_mv_swiglu_{bf16,f16}, k_mv_hc_pre_bf16 removed (unfused / Zip3c-superseded)

    # k_mv_sk8_hc_down_q8_0 removed (superseded by k_mv_sk4_p_hc_down_q8_0_slc / unfused k_mv_sk8_2l_q8_0)
    if False:
        out.append(emit_kernel("k_mv_sk8_hc_down_q8_0",
        ["const u8 * a", "const u8 * b", "float * scale_dst", "float * silu_dst",
         "u32 n", "u32 k", "u32 silu_n", "float sc", "float bias", "u64 a_nb1"], r"""
    __attribute__((address_space(3), aligned(16))) static float lds_r[8];
    const u32 lane = LID_X() & 31u;
    const u32 wid  = uni_u32_(LID_X() >> 5);
    const u32 row  = uni_u32_(WG_X());
    if (row >= n) return;
    const u8 * arow = a + (u64)row * a_nb1;
    const float * bf = (const float *) b;
    const u32 bi_l = lane >> 1;
    const u32 g2   = lane & 1u;
    const u32 q_add = 2u + g2 * 16u;
    const u32 b_off = g2 * 16u;
    const u32 nblocks = k >> 5;
    const u32 b_per_w = (nblocks + 7u) >> 3;
    const u32 b_start = wid * b_per_w;
    const u32 b_end   = (b_start + b_per_w < nblocks) ? (b_start + b_per_w) : nblocks;
    const u32 w_blocks = (b_end > b_start) ? (b_end - b_start) : 0u;
    const u32 w_full  = w_blocks >> 4;
    const u32 b_tail  = b_start + (w_full << 4) + bi_l;
    const bool has_t  = (b_tail < b_end);
    float acc = 0.0f;
    #define HCD_Q8_COMP_(D_, Q_, V0_, V1_, V2_, V3_) do { \
        float bs_ = 128.0f * ((((V0_)[0]+(V0_)[1])+((V0_)[2]+(V0_)[3])) + (((V1_)[0]+(V1_)[1])+((V1_)[2]+(V1_)[3])) \
                            + (((V2_)[0]+(V2_)[1])+((V2_)[2]+(V2_)[3])) + (((V3_)[0]+(V3_)[1])+((V3_)[2]+(V3_)[3]))); \
        float s_ = (mv_dot4_u8_((Q_)[0]^0x80808080u, (V0_)) + mv_dot4_u8_((Q_)[1]^0x80808080u, (V1_))) \
                 + (mv_dot4_u8_((Q_)[2]^0x80808080u, (V2_)) + mv_dot4_u8_((Q_)[3]^0x80808080u, (V3_))); \
        acc += fp16_to_f32(D_) * (s_ - bs_); \
    } while (0)
    if (w_full > 0u) {
        u32 i_c = b_start + bi_l;
        const u8 * p_c = arow + (u64)i_c * 34u;
        u32x4 q_c = *(const u32x4_u *)(p_c + q_add);
        u16 d_c = *(const u16_u *)p_c;
        #pragma clang loop unroll(disable)
        for (u32 s = 1u; s < w_full; ++s) {
            const float * bp_ = bf + (u64)i_c * 32u + b_off;
            f32x4 v0_ = *(const f32x4 *)(bp_ + 0u), v1_ = *(const f32x4 *)(bp_ + 4u);
            f32x4 v2_ = *(const f32x4 *)(bp_ + 8u), v3_ = *(const f32x4 *)(bp_ + 12u);
            __builtin_amdgcn_sched_barrier(0);
            u32 i_n = b_start + (s << 4) + bi_l;
            const u8 * p_n = arow + (u64)i_n * 34u;
            u32x4 q_n = *(const u32x4_u *)(p_n + q_add);
            u16 d_n = *(const u16_u *)p_n;
            __builtin_amdgcn_sched_barrier(0);
            HCD_Q8_COMP_(d_c, q_c, v0_, v1_, v2_, v3_);
            i_c = i_n; q_c = q_n; d_c = d_n;
        }
        {
            const float * bp_ = bf + (u64)i_c * 32u + b_off;
            f32x4 v0_ = *(const f32x4 *)(bp_ + 0u), v1_ = *(const f32x4 *)(bp_ + 4u);
            f32x4 v2_ = *(const f32x4 *)(bp_ + 8u), v3_ = *(const f32x4 *)(bp_ + 12u);
            __builtin_amdgcn_sched_barrier(0);
            u32x4 q_t = {0u,0u,0u,0u}; u16 d_t = 0u;
            if (has_t) {
                const u8 * p_t = arow + (u64)b_tail * 34u;
                q_t = *(const u32x4_u *)(p_t + q_add);
                d_t = *(const u16_u *)p_t;
            }
            __builtin_amdgcn_sched_barrier(0);
            HCD_Q8_COMP_(d_c, q_c, v0_, v1_, v2_, v3_);
            if (has_t) {
                const float * bpt_ = bf + (u64)b_tail * 32u + b_off;
                f32x4 t0_ = *(const f32x4 *)(bpt_ + 0u), t1_ = *(const f32x4 *)(bpt_ + 4u);
                f32x4 t2_ = *(const f32x4 *)(bpt_ + 8u), t3_ = *(const f32x4 *)(bpt_ + 12u);
                HCD_Q8_COMP_(d_t, q_t, t0_, t1_, t2_, t3_);
            }
        }
    } else if (has_t) {
        const float * bpt_ = bf + (u64)b_tail * 32u + b_off;
        f32x4 t0_ = *(const f32x4 *)(bpt_ + 0u), t1_ = *(const f32x4 *)(bpt_ + 4u);
        f32x4 t2_ = *(const f32x4 *)(bpt_ + 8u), t3_ = *(const f32x4 *)(bpt_ + 12u);
        __builtin_amdgcn_sched_barrier(0);
        const u8 * p_t = arow + (u64)b_tail * 34u;
        u32x4 q_t = *(const u32x4_u *)(p_t + q_add);
        u16 d_t = *(const u16_u *)p_t;
        __builtin_amdgcn_sched_barrier(0);
        HCD_Q8_COMP_(d_t, q_t, t0_, t1_, t2_, t3_);
    }
    #undef HCD_Q8_COMP_
    float ws = mv_warp_sum_dpp_(acc);
    if (lane == 0u) lds_r[wid] = ws;
    BARRIER();
    if (LID_X() == 0u) {
        float val = (((lds_r[0] + lds_r[1]) + (lds_r[2] + lds_r[3])) + ((lds_r[4] + lds_r[5]) + (lds_r[6] + lds_r[7]))) * sc + bias;
        scale_dst[row] = val;
        if (row < silu_n) silu_dst[row] = val * fast_rcpf_(1.0f + fast_expf_(-val));
    }
""", occ256_mv))
    # 8-warp Split-K F32 MV + s_rot anti-camping (aux=4 dlc / aux=0 ca)
    def mk_sk8_f32(is_dlc):
        ld_init = "__amdgpu_buffer_rsrc_t ra = mv_buf_rsrc_(a + (u64)row * a_nb1, k * 4u);" if is_dlc else "const f32x4 * av = (const f32x4 *)(a + (u64)row * a_nb1);"
        ld_v = (lambda idx: f"mv_ld_dlc_f32x4_(ra, ({idx}) * 16u)") if is_dlc else (lambda idx: f"av[{idx}]")
        return f"""
    __attribute__((address_space(3), aligned(16))) static float lds_r[8];
    const u32 lane = LID_X() & 31u;
    const u32 wid  = uni_u32_(LID_X() >> 5);
    const u32 row  = uni_u32_(WG_X());
    if (row >= n) return;
    {ld_init}
    const f32x4 * bv = (const f32x4 *) b;
    const u32 n4 = k >> 2;
    const u32 nsteps = n4 >> 5;
    const u32 s_rot = (nsteps >= 8u) ? ((row * 3u) & 7u) : 0u;
    float acc = 0.0f;
    u32 s = wid;
    for (; s + 8u < nsteps; s += 16u) {{
        u32 s0 = s + s_rot; if (s0 >= nsteps) s0 -= nsteps;
        u32 s1 = s0 + 8u; if (s1 >= nsteps) s1 -= nsteps;
        u32 i0 = s0 * 32u + lane, i1 = s1 * 32u + lane;
        f32x4 v0 = {ld_v('i0')}, v1 = {ld_v('i1')}, bb0 = bv[i0], bb1 = bv[i1];
        acc += v0[0]*bb0[0]+v0[1]*bb0[1]+v0[2]*bb0[2]+v0[3]*bb0[3]
             + v1[0]*bb1[0]+v1[1]*bb1[1]+v1[2]*bb1[2]+v1[3]*bb1[3];
    }}
    for (; s < nsteps; s += 8u) {{
        u32 s0 = s + s_rot; if (s0 >= nsteps) s0 -= nsteps;
        u32 i0 = s0 * 32u + lane;
        f32x4 v0 = {ld_v('i0')}, bb0 = bv[i0];
        acc += v0[0]*bb0[0]+v0[1]*bb0[1]+v0[2]*bb0[2]+v0[3]*bb0[3];
    }}
    float ws = mv_warp_sum_dpp_(acc);
    if (lane == 0u) lds_r[wid] = ws;
    BARRIER();
    if (LID_X() == 0u) {{
        float sum = (lds_r[0]+lds_r[1])+(lds_r[2]+lds_r[3])+(lds_r[4]+lds_r[5])+(lds_r[6]+lds_r[7]);
        *(float *)(c + (u64)row * c_nb0) = add_p ? (sum + add_p[row]) : sum;
    }}
"""
    # k_mv_sk8_f32 removed (routed to k_mv_sk_f32)

    # 2-warp Split-K BF16 MV for k==512, n>=1024 (aux=4 dlc / aux=0 ca)
    def mk_sk2_bf16(is_dlc):
        ld_body = """
        __amdgpu_buffer_rsrc_t ra = mv_buf_rsrc_(a + (u64)row * a_nb1, k * 2u);
        const f32x4 * bv = (const f32x4 *) b;
        const u32 idx = half * 32u + lane;
        u32x4 w0 = mv_ld_dlc_b128_(ra, idx * 16u);""" if is_dlc else """
        const u32x4 * av = (const u32x4 *)(a + (u64)row * a_nb1);
        const f32x4 * bv = (const f32x4 *) b;
        const u32 idx = half * 32u + lane;
        u32x4 w0 = av[idx];"""
        return f"""
    __attribute__((address_space(3), aligned(16))) static float lds_r[4];
    const u32 lane = LID_X() & 31u;
    const u32 wid  = uni_u32_(LID_X() >> 5);
    const u32 r2   = wid >> 1;
    const u32 half = wid & 1u;
    const u32 row  = uni_u32_(WG_X() * 2u + r2);
    if (row < n) {{
{ld_body}
        f32x4 ba = bv[idx*2u], bb = bv[idx*2u+1u];
        float acc = bf16_to_f32((u16)w0[0])*ba[0] + bf16_to_f32((u16)(w0[0]>>16))*ba[1]
                  + bf16_to_f32((u16)w0[1])*ba[2] + bf16_to_f32((u16)(w0[1]>>16))*ba[3]
                  + bf16_to_f32((u16)w0[2])*bb[0] + bf16_to_f32((u16)(w0[2]>>16))*bb[1]
                  + bf16_to_f32((u16)w0[3])*bb[2] + bf16_to_f32((u16)(w0[3]>>16))*bb[3];
        float ws = mv_warp_sum_dpp_(acc);
        if (lane == 0u) lds_r[wid] = ws;
    }}
    BARRIER();
    if (row < n && half == 0u && lane == 0u) {{
        float sum = lds_r[r2*2u] + lds_r[r2*2u+1u];
        *(float *)(c + (u64)row * c_nb0) = add_p ? (sum + add_p[row]) : sum;
    }}
"""
    # k_mv_sk2_bf16 removed (routed to k_mv_sk_fp16)

    # Split-K (4 warps/row) Q8_0 Gate+Up+SwiGLU: 2 lanes/block b128, contiguous warp split, B-before-A_next (AoS + R=4 AoSoA)
    def mk_sk_swiglu_q8(is_dlc, is_soa=False):
        if is_soa:
            ptr_init = (
                "const u32 rt = uni_u32_(row >> 4), rl = uni_u32_(row & 15u);\n"
                "    const u64 rt_bytes = (u64)(k >> 6) * 1088u;\n"
                "    const u8 * rg_base = ag + (u64)rt * rt_bytes, * ru_base = au + (u64)rt * rt_bytes;\n"
                "    const u32 rl_q = rl * 64u + g2 * 16u, rl_d = 1024u + rl * 4u;"
            )
            ld_init = (
                f"{ptr_init}\n"
                "    __amdgpu_buffer_rsrc_t rg = mv_buf_rsrc_(rg_base, (u32)rt_bytes), ru = mv_buf_rsrc_(ru_base, (u32)rt_bytes);"
            ) if is_dlc else ptr_init
            def ld_pair(pfx, bvar):
                if is_dlc:
                    return (f"u32 _t_{pfx} = (({bvar}) >> 1) * 1088u, _s_{pfx} = ({bvar}) & 1u; "
                            f"u32 _oq_{pfx} = _t_{pfx} + rl_q + _s_{pfx} * 32u, _od_{pfx} = _t_{pfx} + rl_d + _s_{pfx} * 2u; "
                            f"qg_{pfx} = mv_ld_dlc_b128_(rg, _oq_{pfx}); qu_{pfx} = mv_ld_dlc_b128_(ru, _oq_{pfx}); "
                            f"dg_{pfx} = mv_ld_dlc_b16_(rg, _od_{pfx}); du_{pfx} = mv_ld_dlc_b16_(ru, _od_{pfx});")
                return (f"u64 _t_{pfx} = (u64)(({bvar}) >> 1) * 1088u; u32 _s_{pfx} = ({bvar}) & 1u; "
                        f"u64 _oq_{pfx} = _t_{pfx} + rl_q + _s_{pfx} * 32u, _od_{pfx} = _t_{pfx} + rl_d + _s_{pfx} * 2u; "
                        f"qg_{pfx} = *(const u32x4 *)(rg_base + _oq_{pfx}); qu_{pfx} = *(const u32x4 *)(ru_base + _oq_{pfx}); "
                        f"dg_{pfx} = *(const u16 *)(rg_base + _od_{pfx}); du_{pfx} = *(const u16 *)(ru_base + _od_{pfx});")
        else:
            ld_init = (
                "const u8 * a0 = ag + (u64)row * ag_nb1, * a1 = au + (u64)row * au_nb1;\n"
                "    const u32 q_add = 2u + g2 * 16u;"
                + ("\n    __amdgpu_buffer_rsrc_t rg = mv_buf_rsrc_(a0, nblocks * 34u), ru = mv_buf_rsrc_(a1, nblocks * 34u);" if is_dlc else "")
            )
            def ld_pair(pfx, bvar):
                if is_dlc:
                    return (f"u32 _o_{pfx} = ({bvar}) * 34u; "
                            f"qg_{pfx} = mv_ld_dlc_b128_(rg, _o_{pfx} + q_add); qu_{pfx} = mv_ld_dlc_b128_(ru, _o_{pfx} + q_add); "
                            f"dg_{pfx} = mv_ld_dlc_b16_(rg, _o_{pfx}); du_{pfx} = mv_ld_dlc_b16_(ru, _o_{pfx});")
                return (f"const u8 * p0_{pfx} = a0 + (u64)({bvar}) * 34u, * p1_{pfx} = a1 + (u64)({bvar}) * 34u; "
                        f"qg_{pfx} = *(const u32x4_u *)(p0_{pfx} + q_add); qu_{pfx} = *(const u32x4_u *)(p1_{pfx} + q_add); "
                        f"dg_{pfx} = *(const u16_u *)p0_{pfx}; du_{pfx} = *(const u16_u *)p1_{pfx};")
        return f"""
    __attribute__((address_space(3), aligned(16))) static float lds_g[4];
    __attribute__((address_space(3), aligned(16))) static float lds_u[4];
    const u32 lane = LID_X() & 31u;
    const u32 wid  = uni_u32_(LID_X() >> 5);
    const u32 row  = uni_u32_(WG_X());
    if (row >= n) return;
    const float * bf = (const float *) b;
    const u32 bi_l = lane >> 1, g2 = lane & 1u, b_off = g2 * 16u;
    const u32 nblocks = k >> 5;
    const u32 b_beg = (wid * nblocks) >> 2;
    const u32 b_end = ((wid + 1u) * nblocks) >> 2;
    const u32 n_loc = b_end - b_beg;
    const u32 w_full = n_loc >> 4;
    const u32 b_t = b_beg + (w_full << 4) + bi_l;
    const bool has_t = (b_t < b_end);
    {ld_init}
    float g0 = 0.0f, u0 = 0.0f;
    #define Q8_SKSW_COMP_(DG_, DU_, QG_, QU_, V0_, V1_, V2_, V3_) do {{ \\
        float vs_ = 128.0f * ((((V0_)[0]+(V0_)[1])+((V0_)[2]+(V0_)[3])) + (((V1_)[0]+(V1_)[1])+((V1_)[2]+(V1_)[3])) \\
                            + (((V2_)[0]+(V2_)[1])+((V2_)[2]+(V2_)[3])) + (((V3_)[0]+(V3_)[1])+((V3_)[2]+(V3_)[3]))); \\
        float sg_ = (mv_dot4_u8_((QG_)[0]^0x80808080u, (V0_)) + mv_dot4_u8_((QG_)[1]^0x80808080u, (V1_))) \\
                  + (mv_dot4_u8_((QG_)[2]^0x80808080u, (V2_)) + mv_dot4_u8_((QG_)[3]^0x80808080u, (V3_))) - vs_; \\
        float su_ = (mv_dot4_u8_((QU_)[0]^0x80808080u, (V0_)) + mv_dot4_u8_((QU_)[1]^0x80808080u, (V1_))) \\
                  + (mv_dot4_u8_((QU_)[2]^0x80808080u, (V2_)) + mv_dot4_u8_((QU_)[3]^0x80808080u, (V3_))) - vs_; \\
        g0 += fp16_to_f32(DG_) * sg_; \\
        u0 += fp16_to_f32(DU_) * su_; \\
    }} while (0)
    if (w_full > 0u) {{
        u32 b_c = b_beg + bi_l;
        u32x4 qg_c = {{0u,0u,0u,0u}}, qu_c = {{0u,0u,0u,0u}}, qg_n = {{0u,0u,0u,0u}}, qu_n = {{0u,0u,0u,0u}};
        u16 dg_c = 0u, du_c = 0u, dg_n = 0u, du_n = 0u;
        {ld_pair('c', 'b_c')}
        #pragma clang loop unroll(disable)
        for (u32 s = 1u; s < w_full; ++s) {{
            const float * bp_ = bf + (u64)b_c * 32u + b_off;
            f32x4 v0_ = *(const f32x4 *)(bp_ + 0u), v1_ = *(const f32x4 *)(bp_ + 4u);
            f32x4 v2_ = *(const f32x4 *)(bp_ + 8u), v3_ = *(const f32x4 *)(bp_ + 12u);
            __builtin_amdgcn_sched_barrier(0);
            u32 b_n = b_beg + (s << 4) + bi_l;
            {ld_pair('n', 'b_n')}
            __builtin_amdgcn_sched_barrier(0);
            Q8_SKSW_COMP_(dg_c, du_c, qg_c, qu_c, v0_, v1_, v2_, v3_);
            b_c = b_n; qg_c = qg_n; qu_c = qu_n; dg_c = dg_n; du_c = du_n;
        }}
        {{
            const float * bp_ = bf + (u64)b_c * 32u + b_off;
            f32x4 v0_ = *(const f32x4 *)(bp_ + 0u), v1_ = *(const f32x4 *)(bp_ + 4u);
            f32x4 v2_ = *(const f32x4 *)(bp_ + 8u), v3_ = *(const f32x4 *)(bp_ + 12u);
            __builtin_amdgcn_sched_barrier(0);
            if (has_t) {{ {ld_pair('n', 'b_t')} }}
            __builtin_amdgcn_sched_barrier(0);
            Q8_SKSW_COMP_(dg_c, du_c, qg_c, qu_c, v0_, v1_, v2_, v3_);
            if (has_t) {{
                const float * bpt_ = bf + (u64)b_t * 32u + b_off;
                f32x4 t0_ = *(const f32x4 *)(bpt_ + 0u), t1_ = *(const f32x4 *)(bpt_ + 4u);
                f32x4 t2_ = *(const f32x4 *)(bpt_ + 8u), t3_ = *(const f32x4 *)(bpt_ + 12u);
                Q8_SKSW_COMP_(dg_n, du_n, qg_n, qu_n, t0_, t1_, t2_, t3_);
            }}
        }}
    }} else if (has_t) {{
        const float * bpt_ = bf + (u64)b_t * 32u + b_off;
        f32x4 t0_ = *(const f32x4 *)(bpt_ + 0u), t1_ = *(const f32x4 *)(bpt_ + 4u);
        f32x4 t2_ = *(const f32x4 *)(bpt_ + 8u), t3_ = *(const f32x4 *)(bpt_ + 12u);
        __builtin_amdgcn_sched_barrier(0);
        u32x4 qg_c = {{0u,0u,0u,0u}}, qu_c = {{0u,0u,0u,0u}}; u16 dg_c = 0u, du_c = 0u;
        {ld_pair('c', 'b_t')}
        __builtin_amdgcn_sched_barrier(0);
        Q8_SKSW_COMP_(dg_c, du_c, qg_c, qu_c, t0_, t1_, t2_, t3_);
    }}
    #undef Q8_SKSW_COMP_
    float sg = mv_warp_sum_dpp_(g0), su = mv_warp_sum_dpp_(u0);
    if (lane == 0u) {{ lds_g[wid] = sg; lds_u[wid] = su; }}
    BARRIER();
    if (LID_X() == 0u) {{
        float tg = (lds_g[0] + lds_g[1]) + (lds_g[2] + lds_g[3]);
        float tu = (lds_u[0] + lds_u[1]) + (lds_u[2] + lds_u[3]);
        *(float *)(c + (u64)row * c_nb0) = (tg * fast_rcpf_(1.0f + fast_expf_(-tg))) * tu;
    }}
"""
    out.append(emit_mv_dlc_soa_kernel(
        "k_mv_sk_swiglu_q8_0", sw_params,
        mk_sk_swiglu_q8(True, False), mk_sk_swiglu_q8(False, False), "(u64)(k >> 5) * 34ULL <= 0x7fffffffULL",
        mk_sk_swiglu_q8(True, True),  mk_sk_swiglu_q8(False, True),  "(u64)(k >> 6) * 1088ULL <= 0x7fffffffULL",
        attrs=occ128_sw))

    # Fused MV(hc_up [256, n_embd*4] Q8_0) + DSV4_HC_PRE(gated, hc=4): aux=4 dlc / aux=0 ca + mv_dot8_i8_f32x4_!
    def mk_hc_pre_q8(is_dlc):
        ld_init = """
    const u32 rbytes = nblocks * 34u;
    __amdgpu_buffer_rsrc_t r0 = mv_buf_rsrc_(p0, rbytes);
    __amdgpu_buffer_rsrc_t r1 = mv_buf_rsrc_(p1, rbytes);
    __amdgpu_buffer_rsrc_t r2 = mv_buf_rsrc_(p2, rbytes);
    __amdgpu_buffer_rsrc_t r3 = mv_buf_rsrc_(p3, rbytes);""" if is_dlc else ""
        ld_body = """
        u32 boff = bi * 34u;
        u16 d0 = mv_ld_dlc_b16_(r0, boff), d1 = mv_ld_dlc_b16_(r1, boff);
        u16 d2 = mv_ld_dlc_b16_(r2, boff), d3 = mv_ld_dlc_b16_(r3, boff);
        u32x2 q0 = mv_ld_dlc_b64_(r0, boff + 2u + g * 8u), q1 = mv_ld_dlc_b64_(r1, boff + 2u + g * 8u);
        u32x2 q2 = mv_ld_dlc_b64_(r2, boff + 2u + g * 8u), q3 = mv_ld_dlc_b64_(r3, boff + 2u + g * 8u);""" if is_dlc else """
        u64 boff = (u64)bi * 34u;
        u16 d0 = *(const u16_u *)(p0 + boff), d1 = *(const u16_u *)(p1 + boff);
        u16 d2 = *(const u16_u *)(p2 + boff), d3 = *(const u16_u *)(p3 + boff);
        u32x2 q0 = *(const u32x2_u *)(p0 + boff + 2u + g * 8u), q1 = *(const u32x2_u *)(p1 + boff + 2u + g * 8u);
        u32x2 q2 = *(const u32x2_u *)(p2 + boff + 2u + g * 8u), q3 = *(const u32x2_u *)(p3 + boff + 2u + g * 8u);"""
        return f"""
    const u32 lane = LID_X() & 31u;
    const u32 wid  = uni_u32_(LID_X() >> 5);
    const u32 i0   = uni_u32_(WG_X() * 4u + wid);
    if (i0 >= n_embd) return;
    const float * bf = (const float *) h;
    const u64 st = (u64) n_embd * a_nb1;
    const u8 * p0 = a + (u64) i0 * a_nb1;
    const u8 * p1 = p0 + st;
    const u8 * p2 = p1 + st;
    const u8 * p3 = p2 + st;
    const u32 bi_l = lane >> 2;
    const u32 g    = lane & 3u;
    const u32 nblocks = k >> 5;
{ld_init}
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    for (u32 bi = bi_l; bi < nblocks; bi += 8u) {{
{ld_body}
        f32x4 va = *(const f32x4 *)(bf + bi * 32u + g * 8u);
        f32x4 vb = *(const f32x4 *)(bf + bi * 32u + g * 8u + 4u);
        float vs = 128.0f * (va[0]+va[1]+va[2]+va[3]+vb[0]+vb[1]+vb[2]+vb[3]);
        a0 += fp16_to_f32(d0) * mv_dot8_i8_f32x4_(q0[0], q0[1], va, vb, vs);
        a1 += fp16_to_f32(d1) * mv_dot8_i8_f32x4_(q1[0], q1[1], va, vb, vs);
        a2 += fp16_to_f32(d2) * mv_dot8_i8_f32x4_(q2[0], q2[1], va, vb, vs);
        a3 += fp16_to_f32(d3) * mv_dot8_i8_f32x4_(q3[0], q3[1], va, vb, vs);
    }}
    float s0, s1, s2, s3;
    mv_warp_sum4_dpp_(&s0, &s1, &s2, &s3, a0, a1, a2, a3);
    if (lane == 0u) {{
        float c0 = *(const float *)(x + 0u * x_nb1 + (u64)i0 * 4u) * fast_rcpf_(1.0f + fast_expf_(-s0));
        float c1 = *(const float *)(x + 1u * x_nb1 + (u64)i0 * 4u) * fast_rcpf_(1.0f + fast_expf_(-s1));
        float c2 = *(const float *)(x + 2u * x_nb1 + (u64)i0 * 4u) * fast_rcpf_(1.0f + fast_expf_(-s2));
        float c3 = *(const float *)(x + 3u * x_nb1 + (u64)i0 * 4u) * fast_rcpf_(1.0f + fast_expf_(-s3));
        ((float *)dst)[i0] = (c0 + c1 + c2 + c3) * scale;
    }}
"""
    # k_mv_hc_pre_q8_0 removed (routed to k_hc_pre_q8_0_m2_8_slc with m=1)

    # k_mv_gdn_f16 removed (non-flagship F16 GDN; unfused k_mv_sk_fp16 + k_decode_fused_op handles it)
    if False:
        out.append(emit_kernel("k_mv_gdn_f16",
        ["const u8 * a_a", "const u8 * a_b", "const u8 * b",
         "const float * dt_bias", "const float * a_log",
         "float * gate_dst", "float * beta_dst",
         "u32 na", "u32 nb", "u32 k", "u32 b_n", "u32 c_n", "u64 aa_nb1", "u64 ab_nb1", "u32 mode"], r"""
    __attribute__((address_space(3), aligned(16))) static float lds_red[4];
    const u32 lane = LID_X() & 31u;
    const u32 wid  = LID_X() >> 5;
    const u32 wg   = WG_X();
    const u32 lim  = (mode == 0u) ? na : ((mode == 1u) ? nb : (na + nb));
    if (wg >= lim) return;
    const bool is_b = (mode == 1u) || (mode == 2u && wg >= na);
    const u32 row = (mode == 2u && is_b) ? (wg - na) : wg;
    const u8 * arow = is_b ? (a_b + (u64)row * ab_nb1) : (a_a + (u64)row * aa_nb1);
    const float * bf = (const float *) b;
    const u32 nsteps = k >> 8;
    const u32x4 * av = (const u32x4 *) arow;
    const f32x4 * bv = (const f32x4 *) bf;
    float acc = 0.0f;
    for (u32 s = wid; s < nsteps; s += 4u) {
        u32 i0 = s * 32u + lane;
        u32x4 w0 = av[i0];
        f32x4 ba = bv[i0 * 2u], bb = bv[i0 * 2u + 1u];
        acc += fp16_to_f32((u16)w0[0])*ba[0] + fp16_to_f32((u16)(w0[0]>>16))*ba[1]
             + fp16_to_f32((u16)w0[1])*ba[2] + fp16_to_f32((u16)(w0[1]>>16))*ba[3]
             + fp16_to_f32((u16)w0[2])*bb[0] + fp16_to_f32((u16)(w0[2]>>16))*bb[1]
             + fp16_to_f32((u16)w0[3])*bb[2] + fp16_to_f32((u16)(w0[3]>>16))*bb[3];
    }
    if (wid == 0u) {
        for (u32 kk = (nsteps << 8) + lane; kk < k; kk += 32u) {
            acc += fp16_to_f32(((const u16 *)arow)[kk]) * bf[kk];
        }
    }
    float wsum = mv_warp_sum_dpp_(acc);
    if (lane == 0u) lds_red[wid] = wsum;
    BARRIER();
    if (LID_X() == 0u) {
        float res = (lds_red[0] + lds_red[1]) + (lds_red[2] + lds_red[3]);
        if (is_b) {
            beta_dst[row] = fast_rcpf_(1.0f + fast_expf_(-res));
        } else {
            float x = res + dt_bias[row % b_n];
            float sp = (x > 20.0f) ? x : logf(1.0f + fast_expf_(x));
            gate_dst[row] = sp * a_log[row % c_n];
        }
    }
""", occ128_sw))

    # Fused GDN Q8_0 MV(beta_alpha [k, 2*H]) + SIGMOID(beta) + ADD/SOFTPLUS/MUL(alpha->gate) (2L b128 B-before-A_next, Qwen4-35B x30!)
    out.append(emit_kernel("k_mv_gdn_beta_alpha_q8_0",
        ["const u8 * a", "const u8 * b", "const float * dt_bias", "const float * a_log",
         "float * beta_dst", "float * gate_dst",
         "u32 n_half", "u32 k", "u32 b_n", "u32 c_n", "u32 beta_first", "u64 a_nb1"], r"""
    __attribute__((address_space(3), aligned(16))) static float lds_red[4];
    const u32 lane = LID_X() & 31u;
    const u32 wid  = uni_u32_(LID_X() >> 5);
    const u32 row  = uni_u32_(WG_X());
    if (row >= n_half * 2u) return;
    const u8 * arow = a + (u64)row * a_nb1;
    const float * bf = (const float *) b;
    const u32 bi_l = lane >> 1;
    const u32 g2   = lane & 1u;
    const u32 q_add = 2u + g2 * 16u;
    const u32 b_off = g2 * 16u;
    const u32 nblocks = k >> 5;
    const u32 b_beg = (wid * nblocks) >> 2;
    const u32 b_end = ((wid + 1u) * nblocks) >> 2;
    const u32 n_loc = b_end - b_beg;
    const u32 w_full = n_loc >> 4;
    const u32 b_t = b_beg + (w_full << 4) + bi_l;
    const bool has_t = (b_t < b_end);
    float acc = 0.0f;
    #define GDN_BA_COMP_(D_, Q_, V0_, V1_, V2_, V3_) do { \
        float bs_ = 128.0f * ((((V0_)[0]+(V0_)[1])+((V0_)[2]+(V0_)[3])) + (((V1_)[0]+(V1_)[1])+((V1_)[2]+(V1_)[3])) \
                            + (((V2_)[0]+(V2_)[1])+((V2_)[2]+(V2_)[3])) + (((V3_)[0]+(V3_)[1])+((V3_)[2]+(V3_)[3]))); \
        float s_ = (mv_dot4_u8_((Q_)[0]^0x80808080u, (V0_)) + mv_dot4_u8_((Q_)[1]^0x80808080u, (V1_))) \
                 + (mv_dot4_u8_((Q_)[2]^0x80808080u, (V2_)) + mv_dot4_u8_((Q_)[3]^0x80808080u, (V3_))); \
        acc += fp16_to_f32(D_) * (s_ - bs_); \
    } while (0)
    if (w_full > 0u) {
        u32 i_c = b_beg + bi_l;
        const u8 * p_c = arow + (u64)i_c * 34u;
        u32x4 q_c = *(const u32x4_u *)(p_c + q_add);
        u16 d_c = *(const u16_u *)p_c;
        #pragma clang loop unroll(disable)
        for (u32 s = 1u; s < w_full; ++s) {
            const float * bp_ = bf + (u64)i_c * 32u + b_off;
            f32x4 v0_ = *(const f32x4 *)(bp_ + 0u), v1_ = *(const f32x4 *)(bp_ + 4u);
            f32x4 v2_ = *(const f32x4 *)(bp_ + 8u), v3_ = *(const f32x4 *)(bp_ + 12u);
            __builtin_amdgcn_sched_barrier(0);
            u32 i_n = b_beg + (s << 4) + bi_l;
            const u8 * p_n = arow + (u64)i_n * 34u;
            u32x4 q_n = *(const u32x4_u *)(p_n + q_add);
            u16 d_n = *(const u16_u *)p_n;
            __builtin_amdgcn_sched_barrier(0);
            GDN_BA_COMP_(d_c, q_c, v0_, v1_, v2_, v3_);
            i_c = i_n; q_c = q_n; d_c = d_n;
        }
        {
            const float * bp_ = bf + (u64)i_c * 32u + b_off;
            f32x4 v0_ = *(const f32x4 *)(bp_ + 0u), v1_ = *(const f32x4 *)(bp_ + 4u);
            f32x4 v2_ = *(const f32x4 *)(bp_ + 8u), v3_ = *(const f32x4 *)(bp_ + 12u);
            __builtin_amdgcn_sched_barrier(0);
            u32x4 q_t = {0u,0u,0u,0u}; u16 d_t = 0u;
            if (has_t) {
                const u8 * p_t = arow + (u64)b_t * 34u;
                q_t = *(const u32x4_u *)(p_t + q_add);
                d_t = *(const u16_u *)p_t;
            }
            __builtin_amdgcn_sched_barrier(0);
            GDN_BA_COMP_(d_c, q_c, v0_, v1_, v2_, v3_);
            if (has_t) {
                const float * bpt_ = bf + (u64)b_t * 32u + b_off;
                f32x4 t0_ = *(const f32x4 *)(bpt_ + 0u), t1_ = *(const f32x4 *)(bpt_ + 4u);
                f32x4 t2_ = *(const f32x4 *)(bpt_ + 8u), t3_ = *(const f32x4 *)(bpt_ + 12u);
                GDN_BA_COMP_(d_t, q_t, t0_, t1_, t2_, t3_);
            }
        }
    } else if (has_t) {
        const float * bpt_ = bf + (u64)b_t * 32u + b_off;
        f32x4 t0_ = *(const f32x4 *)(bpt_ + 0u), t1_ = *(const f32x4 *)(bpt_ + 4u);
        f32x4 t2_ = *(const f32x4 *)(bpt_ + 8u), t3_ = *(const f32x4 *)(bpt_ + 12u);
        __builtin_amdgcn_sched_barrier(0);
        const u8 * p_t = arow + (u64)b_t * 34u;
        u32x4 q_t = *(const u32x4_u *)(p_t + q_add);
        u16 d_t = *(const u16_u *)p_t;
        __builtin_amdgcn_sched_barrier(0);
        GDN_BA_COMP_(d_t, q_t, t0_, t1_, t2_, t3_);
    }
    #undef GDN_BA_COMP_
    float wsum = mv_warp_sum_dpp_(acc);
    if (lane == 0u) lds_red[wid] = wsum;
    BARRIER();
    if (LID_X() == 0u) {
        float res = (lds_red[0] + lds_red[1]) + (lds_red[2] + lds_red[3]);
        const bool is_beta = beta_first ? (row < n_half) : (row >= n_half);
        const u32 idx = (row < n_half) ? row : (row - n_half);
        if (is_beta) {
            beta_dst[idx] = fast_rcpf_(1.0f + fast_expf_(-res));
        } else {
            float x = res + dt_bias[idx % b_n];
            float sp = (x > 20.0f) ? x : logf(1.0f + fast_expf_(x));
            gate_dst[idx] = sp * a_log[idx % c_n];
        }
    }
""", occ128_sw))

    # k_mv_swiglu_bf16 removed (unfused); k_mv_swiglu_q8_0 removed (duplicate of k_mvq_swiglu_q8_0)
    # Legacy fmt=1 (zip_bf16, 7 kernels) and fmt=2 (zip3_bf16, 6 kernels) removed; superseded by zip3c (fmt=3)
    return out

def emit_mul_mat_kernels():
    inner = """
                for (u32 e = 0; e < BLK; e += 32u) {
                    u32 j = e + lane;
                    u32 kk = kbase + j;
                    if (kk < k) {
                        float w = flash_dq_type_(atype, blkptr, j);
                        u32 koff = bb * BLK + j;
                        acc0 += w * lds_b[koff];
                        if (mt_n > 1u) acc1 += w * lds_b[chunk_k + koff];
                        if (mt_n > 2u) acc2 += w * lds_b[2u * chunk_k + koff];
                        if (mt_n > 3u) acc3 += w * lds_b[3u * chunk_k + koff];
                    }
                }"""
    body = MM_BODY_TEMPLATE.substitute(blk="blk_rt", nbytes="nbytes_rt", inner=inner)
    body = body.replace(
        "    const u32 BLK = blk_rt;\n    const u32 BLKB = nbytes_rt;",
        "    u32 BLK, BLKB, BSH;\n    flash_type_info_(atype, &BLK, &BLKB, &BSH);",
        1,
    )
    return [emit_kernel("k_mm_generic",
                        ["const u8 * a", "const u8 * b", "u8 * c",
                         "const float * scale_a",
                         "u32 n", "u32 m", "u32 k",
                         "u32 btype", "u32 dtype",
                         "u32 batch2", "u32 batch3", "u32 a_ne2", "u32 a_ne3",
                         "u32 be",
                         "u32 sa_ne0", "u32 sa_ne1", "u32 sa_ne2", "u32 sa_ne3",
                         "u64 a_nb1", "u64 a_nb2", "u64 a_nb3",
                         "u64 b_nb1", "u64 b_nb2", "u64 b_nb3",
                         "u64 c_nb0", "u64 c_nb1", "u64 c_nb2", "u64 c_nb3",
                         "u64 sa_nb0", "u64 sa_nb1", "u64 sa_nb2", "u64 sa_nb3",
                         "u32 atype"], body)]

# === WAVE-12 DECODE MOE Q8_0, K-QUANT DOWN/MV & ROUTER KERNELS END ===

# === WAVE-12 13_mvq ===
# === WAVE-12 DECODE M=1 QUANT GEMV & FUSED FFN SWIGLU KERNELS START ===
def emit_w12_mvq_kernels():
    out = []
    occ_128 = "amdgpu_flat_work_group_size(128, 128), amdgpu_waves_per_eu(8, 16)"

    out.append(r"""
/* === WAVE-12 DECODE M=1 QUANT GEMV & FUSED FFN SWIGLU KERNELS === */
typedef int w12_mvq_i32x2 __attribute__((ext_vector_type(2)));
typedef int w12_mvq_i32x4 __attribute__((ext_vector_type(4)));

static inline __amdgpu_buffer_rsrc_t w12_mvq_buf_rsrc_(const void * p, u32 nbytes) {
    return __builtin_amdgcn_make_buffer_rsrc(
        (__attribute__((address_space(1))) void *)(u64)p,
        0, nbytes, 0x31004000u);
}
static inline u32x4 w12_mvq_ld_b128_slc_(__amdgpu_buffer_rsrc_t r, u32 voff) {
    union { w12_mvq_i32x4 iv; u32x4 uv; } u;
    u.iv = __builtin_amdgcn_raw_buffer_load_b128(r, voff, 0, 4);
    return u.uv;
}
static inline u32x2 w12_mvq_ld_b64_slc_(__amdgpu_buffer_rsrc_t r, u32 voff) {
    union { w12_mvq_i32x2 iv; u32x2 uv; } u;
    u.iv = __builtin_amdgcn_raw_buffer_load_b64(r, voff, 0, 4);
    return u.uv;
}
static inline u16 w12_mvq_ld_b16_slc_(__amdgpu_buffer_rsrc_t r, u32 voff) {
    return (u16)__builtin_amdgcn_raw_buffer_load_b16(r, voff, 0, 4);
}
static inline u32x4 w12_mvq_ld_b128_c_(__amdgpu_buffer_rsrc_t r, u32 voff) {
    union { w12_mvq_i32x4 iv; u32x4 uv; } u;
    u.iv = __builtin_amdgcn_raw_buffer_load_b128(r, voff, 0, 0);
    return u.uv;
}
static inline u32x2 w12_mvq_ld_b64_c_(__amdgpu_buffer_rsrc_t r, u32 voff) {
    union { w12_mvq_i32x2 iv; u32x2 uv; } u;
    u.iv = __builtin_amdgcn_raw_buffer_load_b64(r, voff, 0, 0);
    return u.uv;
}
static inline u16 w12_mvq_ld_b16_c_(__amdgpu_buffer_rsrc_t r, u32 voff) {
    return (u16)__builtin_amdgcn_raw_buffer_load_b16(r, voff, 0, 0);
}
#define w12_mvq_ld_b128_rt_(r, o) w12_mvq_ld_b128_slc_((r), (o))
#define w12_mvq_ld_b64_rt_(r, o)  w12_mvq_ld_b64_slc_((r), (o))
#define w12_mvq_ld_b16_rt_(r, o)  w12_mvq_ld_b16_slc_((r), (o))

static inline void w12_mvq_unpack_q45_scales_(u32 h1, u32 h2, u32 h3, u32 chunk, u32 sc_sh,
                                              u32 * sc0, u32 * sc1, u32 * m0, u32 * m1) {
    u32 bs = h1 >> sc_sh;
    u32 bm = h2 >> sc_sh;
    u32 bh = h3 >> sc_sh;
    u32 lo_sc0 = bs & 63u,            lo_sc1 = (bs >> 8) & 63u;
    u32 lo_m0  = bm & 63u,            lo_m1  = (bm >> 8) & 63u;
    u32 hi_sc0 = (bh & 15u) | ((bs >> 2) & 48u);
    u32 hi_sc1 = ((bh >> 8) & 15u) | ((bs >> 10) & 48u);
    u32 hi_m0  = ((bh >> 4) & 15u) | ((bm >> 2) & 48u);
    u32 hi_m1  = ((bh >> 12) & 15u) | ((bm >> 10) & 48u);
    u32 hi = (chunk >= 2u);
    *sc0 = hi ? hi_sc0 : lo_sc0;
    *sc1 = hi ? hi_sc1 : lo_sc1;
    *m0  = hi ? hi_m0  : lo_m0;
    *m1  = hi ? hi_m1  : lo_m1;
}

static inline __attribute__((always_inline)) void w12_mvq_unpack_q45_soa_(
    u32 w1, u32 w2, u32 w3, u32 chunk, u32 soa_sh,
    u32 * sc0, u32 * sc1, u32 * m0, u32 * m1) {
    u32 hi = (chunk >= 2u) ? w3 : w2;
    u32 lo = (chunk < 2u) ? w1 : ((chunk == 2u) ? w2 : w3);
    u32 p  = __builtin_amdgcn_alignbit(hi, lo, soa_sh);
    *sc0 = p & 63u;
    *m0  = (p >> 6u) & 63u;
    *sc1 = (p >> 12u) & 63u;
    *m1  = (p >> 18u) & 63u;
}

static inline __attribute__((always_inline)) float w12_mvq_dot4_u8_(u32 u, f32x4 v) {
    float f0, f1, f2, f3;
    __asm__("v_cvt_f32_ubyte0 %0, %1" : "=v"(f0) : "v"(u));
    __asm__("v_cvt_f32_ubyte1 %0, %1" : "=v"(f1) : "v"(u));
    __asm__("v_cvt_f32_ubyte2 %0, %1" : "=v"(f2) : "v"(u));
    __asm__("v_cvt_f32_ubyte3 %0, %1" : "=v"(f3) : "v"(u));
    return (f0 * v[0] + f1 * v[1]) + (f2 * v[2] + f3 * v[3]);
}

static inline void w12_mvq_dot16_i8_pair_(u32x4 qg, u32x4 qu, const float * bp,
                                          float * og, float * ou) {
    f32x4 v0 = *(const f32x4 *)(bp + 0u);
    f32x4 v1 = *(const f32x4 *)(bp + 4u);
    f32x4 v2 = *(const f32x4 *)(bp + 8u);
    f32x4 v3 = *(const f32x4 *)(bp + 12u);
    float bsum128 = 128.0f * (((v0[0] + v0[1]) + (v0[2] + v0[3]))
                            + ((v1[0] + v1[1]) + (v1[2] + v1[3]))
                            + ((v2[0] + v2[1]) + (v2[2] + v2[3]))
                            + ((v3[0] + v3[1]) + (v3[2] + v3[3])));
    float sg = w12_mvq_dot4_u8_(qg[0] ^ 0x80808080u, v0)
             + w12_mvq_dot4_u8_(qg[1] ^ 0x80808080u, v1)
             + w12_mvq_dot4_u8_(qg[2] ^ 0x80808080u, v2)
             + w12_mvq_dot4_u8_(qg[3] ^ 0x80808080u, v3) - bsum128;
    float su = w12_mvq_dot4_u8_(qu[0] ^ 0x80808080u, v0)
             + w12_mvq_dot4_u8_(qu[1] ^ 0x80808080u, v1)
             + w12_mvq_dot4_u8_(qu[2] ^ 0x80808080u, v2)
             + w12_mvq_dot4_u8_(qu[3] ^ 0x80808080u, v3) - bsum128;
    *og = sg;
    *ou = su;
}
""")

    mv_params = [
        "const u8 * a", "const u8 * b", "u8 * c", "const float * add_p",
        "u32 n", "u32 k", "u64 a_nb1", "u64 c_nb0"
    ]
    sw_params = [
        "const u8 * ag", "const u8 * au", "const u8 * b", "u8 * c",
        "u32 n", "u32 k", "u64 ag_nb1", "u64 au_nb1", "u64 c_nb0"
    ]

    def make_fmt_specs():
        specs = []

        # --- Q4_K (256 elems, 144B, 8 lanes/superblock -> 4 superblocks/step) ---
        q4k_setup = """
    const u32 sb    = lane >> 3;
    const u32 g     = lane & 7u;
    const u32 chunk = g >> 1;
    const u32 half  = g & 1u;
    const u32 sc_sh = (chunk & 1u) * 16u;
    const u32 q_off = 16u + chunk * 32u + half * 16u;
    const u32 b_off = chunk * 64u + half * 16u;"""
        q4k_soa_setup = """
    const u32 sb     = lane >> 3;
    const u32 g      = lane & 7u;
    const u32 chunk  = g >> 1;
    const u32 half   = g & 1u;
    const u32 soa_sh = (0u - chunk * 8u) & 31u;
    const u32 q_off  = chunk * 32u + half * 16u;
    const u32 b_off  = chunk * 64u + half * 16u;"""
        def q4k_s_decl(pfx):
            return f"u32x4 q_{pfx} = {{0u,0u,0u,0u}}, h_{pfx} = {{0u,0u,0u,0u}};"
        def q4k_s_load(pfx, off, r, csfx):
            return (f"q_{pfx} = w12_mvq_ld_b128_{csfx}_({r}, ({off}) + q_off); "
                    f"h_{pfx} = w12_mvq_ld_b128_{csfx}_({r}, {off});")
        def q4k_s_soa_init():
            return (
                "    const u32 rt = uni_u32_(row >> 4);\n"
                "    const u32 rl = uni_u32_(row & 15u);\n"
                "    const u32 rt_bytes = nblocks * 2304u;\n"
                "    const u32 rl_q = rl * 128u + q_off;\n"
                "    const u32 rl_h = 2048u + rl * 16u;\n"
                "    __amdgpu_buffer_rsrc_t ra = w12_mvq_buf_rsrc_(a + (u64)rt * (u64)rt_bytes, rt_bytes);"
            )
        def q4k_s_soa_load(pfx, ivar, csfx):
            return (
                f"{{ u32 _t = ({ivar}) * 2304u; "
                f"q_{pfx} = w12_mvq_ld_b128_{csfx}_(ra, _t + rl_q); "
                f"h_{pfx} = w12_mvq_ld_b128_{csfx}_(ra, _t + rl_h); }}"
            )
        def q4k_s_asgn(dst, src):
            return f"q_{dst} = q_{src}; h_{dst} = h_{src};"
        def q4k_s_comp(pfx, bp, is_soa=False, next_load=None):
            unpack = (f"w12_mvq_unpack_q45_soa_(h_{pfx}[1], h_{pfx}[2], h_{pfx}[3], chunk, soa_sh, &sc0_, &sc1_, &m0_, &m1_);"
                      if is_soa else
                      f"w12_mvq_unpack_q45_scales_(h_{pfx}[1], h_{pfx}[2], h_{pfx}[3], chunk, sc_sh, &sc0_, &sc1_, &m0_, &m1_);")
            if next_load is not None:
                return f"""{{
            float slo_ = 0.0f, shi_ = 0.0f, blo_s_ = 0.0f, bhi_s_ = 0.0f;
            const float * bb_ = ({bp});
            #pragma unroll
            for (u32 w_ = 0u; w_ < 2u; ++w_) {{
                f32x4 bl_ = *(const f32x4 *)(bb_ + w_ * 4u);
                f32x4 bh_ = *(const f32x4 *)(bb_ + 32u + w_ * 4u);
                u32 qw_ = q_{pfx}[w_];
                slo_ += w12_mvq_dot4_u8_(qw_ & 0x0f0f0f0fu, bl_);
                shi_ += w12_mvq_dot4_u8_((qw_ >> 4) & 0x0f0f0f0fu, bh_);
                blo_s_ += (bl_[0] + bl_[1]) + (bl_[2] + bl_[3]);
                bhi_s_ += (bh_[0] + bh_[1]) + (bh_[2] + bh_[3]);
            }}
            f32x4 bl2_ = *(const f32x4 *)(bb_ + 8u);
            f32x4 bh2_ = *(const f32x4 *)(bb_ + 40u);
            f32x4 bl3_ = *(const f32x4 *)(bb_ + 12u);
            f32x4 bh3_ = *(const f32x4 *)(bb_ + 44u);
            __builtin_amdgcn_sched_barrier(0);
            {next_load}
            __builtin_amdgcn_sched_barrier(0);
            {{
                u32 qw2_ = q_{pfx}[2];
                slo_ += w12_mvq_dot4_u8_(qw2_ & 0x0f0f0f0fu, bl2_);
                shi_ += w12_mvq_dot4_u8_((qw2_ >> 4) & 0x0f0f0f0fu, bh2_);
                blo_s_ += (bl2_[0] + bl2_[1]) + (bl2_[2] + bl2_[3]);
                bhi_s_ += (bh2_[0] + bh2_[1]) + (bh2_[2] + bh2_[3]);
                u32 qw3_ = q_{pfx}[3];
                slo_ += w12_mvq_dot4_u8_(qw3_ & 0x0f0f0f0fu, bl3_);
                shi_ += w12_mvq_dot4_u8_((qw3_ >> 4) & 0x0f0f0f0fu, bh3_);
                blo_s_ += (bl3_[0] + bl3_[1]) + (bl3_[2] + bl3_[3]);
                bhi_s_ += (bh3_[0] + bh3_[1]) + (bh3_[2] + bh3_[3]);
            }}
            u32 sc0_, sc1_, m0_, m1_;
            {unpack}
            acc += fp16_to_f32((u16)h_{pfx}[0]) * ((float)sc0_ * slo_ + (float)sc1_ * shi_)
                 - fp16_to_f32((u16)(h_{pfx}[0] >> 16)) * ((float)m0_ * blo_s_ + (float)m1_ * bhi_s_);
        }}"""
            return f"""{{
            float slo_ = 0.0f, shi_ = 0.0f, blo_s_ = 0.0f, bhi_s_ = 0.0f;
            const float * bb_ = ({bp});
            #pragma unroll
            for (u32 w_ = 0u; w_ < 4u; ++w_) {{
                f32x4 bl_ = *(const f32x4 *)(bb_ + w_ * 4u);
                f32x4 bh_ = *(const f32x4 *)(bb_ + 32u + w_ * 4u);
                u32 qw_ = q_{pfx}[w_];
                slo_ += w12_mvq_dot4_u8_(qw_ & 0x0f0f0f0fu, bl_);
                shi_ += w12_mvq_dot4_u8_((qw_ >> 4) & 0x0f0f0f0fu, bh_);
                blo_s_ += (bl_[0] + bl_[1]) + (bl_[2] + bl_[3]);
                bhi_s_ += (bh_[0] + bh_[1]) + (bh_[2] + bh_[3]);
                __builtin_amdgcn_sched_barrier(0);
            }}
            u32 sc0_, sc1_, m0_, m1_;
            {unpack}
            acc += fp16_to_f32((u16)h_{pfx}[0]) * ((float)sc0_ * slo_ + (float)sc1_ * shi_)
                 - fp16_to_f32((u16)(h_{pfx}[0] >> 16)) * ((float)m0_ * blo_s_ + (float)m1_ * bhi_s_);
        }}"""
        def q4k_sw_decl(pfx):
            return (f"u32x4 qg_{pfx} = {{0u,0u,0u,0u}}, hg_{pfx} = {{0u,0u,0u,0u}}, "
                    f"qu_{pfx} = {{0u,0u,0u,0u}}, hu_{pfx} = {{0u,0u,0u,0u}};")
        def q4k_sw_load(pfx, off, rg, ru, csfx):
            return (f"qg_{pfx} = w12_mvq_ld_b128_{csfx}_({rg}, ({off}) + q_off); "
                    f"hg_{pfx} = w12_mvq_ld_b128_{csfx}_({rg}, {off}); "
                    f"qu_{pfx} = w12_mvq_ld_b128_{csfx}_({ru}, ({off}) + q_off); "
                    f"hu_{pfx} = w12_mvq_ld_b128_{csfx}_({ru}, {off});")
        def q4k_sw_soa_init():
            return (
                "    const u32 rt = uni_u32_(row >> 4);\n"
                "    const u32 rl = uni_u32_(row & 15u);\n"
                "    const u32 rt_bytes = nblocks * 2304u;\n"
                "    const u32 rl_q = rl * 128u + q_off;\n"
                "    const u32 rl_h = 2048u + rl * 16u;\n"
                "    __amdgpu_buffer_rsrc_t rg = w12_mvq_buf_rsrc_(ag + (u64)rt * (u64)rt_bytes, rt_bytes);\n"
                "    __amdgpu_buffer_rsrc_t ru = w12_mvq_buf_rsrc_(au + (u64)rt * (u64)rt_bytes, rt_bytes);"
            )
        def q4k_sw_soa_load(pfx, ivar, csfx):
            return (
                f"{{ u32 _t = ({ivar}) * 2304u; "
                f"qg_{pfx} = w12_mvq_ld_b128_{csfx}_(rg, _t + rl_q); hg_{pfx} = w12_mvq_ld_b128_{csfx}_(rg, _t + rl_h); "
                f"qu_{pfx} = w12_mvq_ld_b128_{csfx}_(ru, _t + rl_q); hu_{pfx} = w12_mvq_ld_b128_{csfx}_(ru, _t + rl_h); }}"
            )
        def q4k_sw_asgn(dst, src):
            return f"qg_{dst} = qg_{src}; hg_{dst} = hg_{src}; qu_{dst} = qu_{src}; hu_{dst} = hu_{src};"
        def q4k_sw_comp(pfx, bp, is_soa=False, next_load=None):
            unpack_g = (f"w12_mvq_unpack_q45_soa_(hg_{pfx}[1], hg_{pfx}[2], hg_{pfx}[3], chunk, soa_sh, &sc0_, &sc1_, &m0_, &m1_);"
                        if is_soa else
                        f"w12_mvq_unpack_q45_scales_(hg_{pfx}[1], hg_{pfx}[2], hg_{pfx}[3], chunk, sc_sh, &sc0_, &sc1_, &m0_, &m1_);")
            unpack_u = (f"w12_mvq_unpack_q45_soa_(hu_{pfx}[1], hu_{pfx}[2], hu_{pfx}[3], chunk, soa_sh, &sc0_, &sc1_, &m0_, &m1_);"
                        if is_soa else
                        f"w12_mvq_unpack_q45_scales_(hu_{pfx}[1], hu_{pfx}[2], hu_{pfx}[3], chunk, sc_sh, &sc0_, &sc1_, &m0_, &m1_);")
            return f"""{{
            float slog_ = 0.0f, shig_ = 0.0f, slou_ = 0.0f, shiu_ = 0.0f, blos_ = 0.0f, bhis_ = 0.0f;
            const float * bb_ = ({bp});
            #pragma unroll
            for (u32 w_ = 0u; w_ < 4u; ++w_) {{
                f32x4 bl_ = *(const f32x4 *)(bb_ + w_ * 4u);
                f32x4 bh_ = *(const f32x4 *)(bb_ + 32u + w_ * 4u);
                u32 qgw_ = qg_{pfx}[w_], quw_ = qu_{pfx}[w_];
                slog_ += w12_mvq_dot4_u8_(qgw_ & 0x0f0f0f0fu, bl_);
                shig_ += w12_mvq_dot4_u8_((qgw_ >> 4) & 0x0f0f0f0fu, bh_);
                slou_ += w12_mvq_dot4_u8_(quw_ & 0x0f0f0f0fu, bl_);
                shiu_ += w12_mvq_dot4_u8_((quw_ >> 4) & 0x0f0f0f0fu, bh_);
                blos_ += (bl_[0] + bl_[1]) + (bl_[2] + bl_[3]);
                bhis_ += (bh_[0] + bh_[1]) + (bh_[2] + bh_[3]);
                __builtin_amdgcn_sched_barrier(0);
            }}
            u32 sc0_, sc1_, m0_, m1_;
            {unpack_g}
            g0 += fp16_to_f32((u16)hg_{pfx}[0]) * ((float)sc0_ * slog_ + (float)sc1_ * shig_)
                - fp16_to_f32((u16)(hg_{pfx}[0] >> 16)) * ((float)m0_ * blos_ + (float)m1_ * bhis_);
            {unpack_u}
            u0 += fp16_to_f32((u16)hu_{pfx}[0]) * ((float)sc0_ * slou_ + (float)sc1_ * shiu_)
                - fp16_to_f32((u16)(hu_{pfx}[0] >> 16)) * ((float)m0_ * blos_ + (float)m1_ * bhis_);
        }}"""
        specs.append(("q4_k", 256, 144, 8, 2, "sb", "(u64)(k >> 8) * 128ULL <= 0x7fffffffULL",
                      q4k_setup, q4k_soa_setup,
                      q4k_s_decl, q4k_s_load, q4k_s_soa_init, q4k_s_soa_load, q4k_s_asgn, q4k_s_comp,
                      q4k_sw_decl, q4k_sw_load, q4k_sw_soa_init, q4k_sw_soa_load, q4k_sw_asgn, q4k_sw_comp))

        # --- Q5_K (256 elems, 176B, 8 lanes/superblock -> 4 superblocks/step) ---
        q5k_setup = """
    const u32 sb     = lane >> 3;
    const u32 g      = lane & 7u;
    const u32 chunk  = g >> 1;
    const u32 half   = g & 1u;
    const u32 sh1    = 2u * chunk;
    const u32 sc_sh  = (chunk & 1u) * 16u;
    const u32 q_off  = 48u + chunk * 32u + half * 16u;
    const u32 qh_off = 16u + half * 16u;
    const u32 b_off  = chunk * 64u + half * 16u;"""
        q5k_soa_setup = """
    const u32 sb     = lane >> 3;
    const u32 g      = lane & 7u;
    const u32 chunk  = g >> 1;
    const u32 half   = g & 1u;
    const u32 sh1    = 2u * chunk;
    const u32 soa_sh = (0u - chunk * 8u) & 31u;
    const u32 q_off  = chunk * 32u + half * 16u;
    const u32 qh_off = half * 16u;
    const u32 b_off  = chunk * 64u + half * 16u;"""
        def q5k_s_decl(pfx):
            return f"u32x4 q_{pfx} = {{0u,0u,0u,0u}}, u_{pfx} = {{0u,0u,0u,0u}}, h_{pfx} = {{0u,0u,0u,0u}};"
        def q5k_s_load(pfx, off, r, csfx):
            return (f"q_{pfx} = w12_mvq_ld_b128_{csfx}_({r}, ({off}) + q_off); "
                    f"u_{pfx} = w12_mvq_ld_b128_{csfx}_({r}, ({off}) + qh_off); "
                    f"h_{pfx} = w12_mvq_ld_b128_{csfx}_({r}, {off});")
        def q5k_s_soa_init():
            return (
                "    const u32 rt = uni_u32_(row >> 4);\n"
                "    const u32 rl = uni_u32_(row & 15u);\n"
                "    const u32 rt_bytes = nblocks * 2816u;\n"
                "    const u32 rl_q  = rl * 128u + q_off;\n"
                "    const u32 rl_qh = 2048u + rl * 32u + qh_off;\n"
                "    const u32 rl_h  = 2560u + rl * 16u;\n"
                "    __amdgpu_buffer_rsrc_t ra = w12_mvq_buf_rsrc_(a + (u64)rt * (u64)rt_bytes, rt_bytes);"
            )
        def q5k_s_soa_load(pfx, ivar, csfx):
            return (
                f"{{ u32 _t = ({ivar}) * 2816u; "
                f"q_{pfx} = w12_mvq_ld_b128_{csfx}_(ra, _t + rl_q); "
                f"u_{pfx} = w12_mvq_ld_b128_{csfx}_(ra, _t + rl_qh); "
                f"h_{pfx} = w12_mvq_ld_b128_{csfx}_(ra, _t + rl_h); }}"
            )
        def q5k_s_asgn(dst, src):
            return f"q_{dst} = q_{src}; u_{dst} = u_{src}; h_{dst} = h_{src};"
        def q5k_s_comp(pfx, bp, is_soa=False, next_load=None):
            unpack = (f"w12_mvq_unpack_q45_soa_(h_{pfx}[1], h_{pfx}[2], h_{pfx}[3], chunk, soa_sh, &sc0_, &sc1_, &m0_, &m1_);"
                      if is_soa else
                      f"w12_mvq_unpack_q45_scales_(h_{pfx}[1], h_{pfx}[2], h_{pfx}[3], chunk, sc_sh, &sc0_, &sc1_, &m0_, &m1_);")
            if next_load is not None:
                return f"""{{
            float slo_ = 0.0f, shi_ = 0.0f, blo_s_ = 0.0f, bhi_s_ = 0.0f;
            const float * bb_ = ({bp});
            #pragma unroll
            for (u32 w_ = 0u; w_ < 2u; ++w_) {{
                f32x4 bl_ = *(const f32x4 *)(bb_ + w_ * 4u);
                f32x4 bh_ = *(const f32x4 *)(bb_ + 32u + w_ * 4u);
                u32 qw_ = q_{pfx}[w_];
                u32 hs_ = u_{pfx}[w_] >> sh1;
                slo_ += w12_mvq_dot4_u8_((qw_ & 0x0f0f0f0fu) | ((hs_ & 0x01010101u) << 4), bl_);
                shi_ += w12_mvq_dot4_u8_(((qw_ >> 4) & 0x0f0f0f0fu) | ((hs_ & 0x02020202u) << 3), bh_);
                blo_s_ += (bl_[0] + bl_[1]) + (bl_[2] + bl_[3]);
                bhi_s_ += (bh_[0] + bh_[1]) + (bh_[2] + bh_[3]);
            }}
            f32x4 bl2_ = *(const f32x4 *)(bb_ + 8u);
            f32x4 bh2_ = *(const f32x4 *)(bb_ + 40u);
            f32x4 bl3_ = *(const f32x4 *)(bb_ + 12u);
            f32x4 bh3_ = *(const f32x4 *)(bb_ + 44u);
            __builtin_amdgcn_sched_barrier(0);
            {next_load}
            __builtin_amdgcn_sched_barrier(0);
            {{
                u32 qw2_ = q_{pfx}[2], hs2_ = u_{pfx}[2] >> sh1;
                slo_ += w12_mvq_dot4_u8_((qw2_ & 0x0f0f0f0fu) | ((hs2_ & 0x01010101u) << 4), bl2_);
                shi_ += w12_mvq_dot4_u8_(((qw2_ >> 4) & 0x0f0f0f0fu) | ((hs2_ & 0x02020202u) << 3), bh2_);
                blo_s_ += (bl2_[0] + bl2_[1]) + (bl2_[2] + bl2_[3]);
                bhi_s_ += (bh2_[0] + bh2_[1]) + (bh2_[2] + bh2_[3]);
                u32 qw3_ = q_{pfx}[3], hs3_ = u_{pfx}[3] >> sh1;
                slo_ += w12_mvq_dot4_u8_((qw3_ & 0x0f0f0f0fu) | ((hs3_ & 0x01010101u) << 4), bl3_);
                shi_ += w12_mvq_dot4_u8_(((qw3_ >> 4) & 0x0f0f0f0fu) | ((hs3_ & 0x02020202u) << 3), bh3_);
                blo_s_ += (bl3_[0] + bl3_[1]) + (bl3_[2] + bl3_[3]);
                bhi_s_ += (bh3_[0] + bh3_[1]) + (bh3_[2] + bh3_[3]);
            }}
            u32 sc0_, sc1_, m0_, m1_;
            {unpack}
            acc += fp16_to_f32((u16)h_{pfx}[0]) * ((float)sc0_ * slo_ + (float)sc1_ * shi_)
                 - fp16_to_f32((u16)(h_{pfx}[0] >> 16)) * ((float)m0_ * blo_s_ + (float)m1_ * bhi_s_);
        }}"""
            return f"""{{
            float slo_ = 0.0f, shi_ = 0.0f, blo_s_ = 0.0f, bhi_s_ = 0.0f;
            const float * bb_ = ({bp});
            #pragma unroll
            for (u32 w_ = 0u; w_ < 4u; ++w_) {{
                f32x4 bl_ = *(const f32x4 *)(bb_ + w_ * 4u);
                f32x4 bh_ = *(const f32x4 *)(bb_ + 32u + w_ * 4u);
                u32 qw_ = q_{pfx}[w_];
                u32 hs_ = u_{pfx}[w_] >> sh1;
                u32 qlo_ = (qw_ & 0x0f0f0f0fu) | ((hs_ & 0x01010101u) << 4);
                u32 qhi_ = ((qw_ >> 4) & 0x0f0f0f0fu) | ((hs_ & 0x02020202u) << 3);
                slo_ += w12_mvq_dot4_u8_(qlo_, bl_);
                shi_ += w12_mvq_dot4_u8_(qhi_, bh_);
                blo_s_ += (bl_[0] + bl_[1]) + (bl_[2] + bl_[3]);
                bhi_s_ += (bh_[0] + bh_[1]) + (bh_[2] + bh_[3]);
                __builtin_amdgcn_sched_barrier(0);
            }}
            u32 sc0_, sc1_, m0_, m1_;
            {unpack}
            acc += fp16_to_f32((u16)h_{pfx}[0]) * ((float)sc0_ * slo_ + (float)sc1_ * shi_)
                 - fp16_to_f32((u16)(h_{pfx}[0] >> 16)) * ((float)m0_ * blo_s_ + (float)m1_ * bhi_s_);
        }}"""
        def q5k_sw_decl(pfx):
            return (f"u32x4 qg_{pfx} = {{0u,0u,0u,0u}}, ug_{pfx} = {{0u,0u,0u,0u}}, hg_{pfx} = {{0u,0u,0u,0u}}, "
                    f"qu_{pfx} = {{0u,0u,0u,0u}}, uu_{pfx} = {{0u,0u,0u,0u}}, hu_{pfx} = {{0u,0u,0u,0u}};")
        def q5k_sw_load(pfx, off, rg, ru, csfx):
            return (f"qg_{pfx} = w12_mvq_ld_b128_{csfx}_({rg}, ({off}) + q_off); "
                    f"ug_{pfx} = w12_mvq_ld_b128_{csfx}_({rg}, ({off}) + qh_off); "
                    f"hg_{pfx} = w12_mvq_ld_b128_{csfx}_({rg}, {off}); "
                    f"qu_{pfx} = w12_mvq_ld_b128_{csfx}_({ru}, ({off}) + q_off); "
                    f"uu_{pfx} = w12_mvq_ld_b128_{csfx}_({ru}, ({off}) + qh_off); "
                    f"hu_{pfx} = w12_mvq_ld_b128_{csfx}_({ru}, {off});")
        def q5k_sw_soa_init():
            return (
                "    const u32 rt = uni_u32_(row >> 4);\n"
                "    const u32 rl = uni_u32_(row & 15u);\n"
                "    const u32 rt_bytes = nblocks * 2816u;\n"
                "    const u32 rl_q  = rl * 128u + q_off;\n"
                "    const u32 rl_qh = 2048u + rl * 32u + qh_off;\n"
                "    const u32 rl_h  = 2560u + rl * 16u;\n"
                "    __amdgpu_buffer_rsrc_t rg = w12_mvq_buf_rsrc_(ag + (u64)rt * (u64)rt_bytes, rt_bytes);\n"
                "    __amdgpu_buffer_rsrc_t ru = w12_mvq_buf_rsrc_(au + (u64)rt * (u64)rt_bytes, rt_bytes);"
            )
        def q5k_sw_soa_load(pfx, ivar, csfx):
            return (
                f"{{ u32 _t = ({ivar}) * 2816u; "
                f"qg_{pfx} = w12_mvq_ld_b128_{csfx}_(rg, _t + rl_q); ug_{pfx} = w12_mvq_ld_b128_{csfx}_(rg, _t + rl_qh); hg_{pfx} = w12_mvq_ld_b128_{csfx}_(rg, _t + rl_h); "
                f"qu_{pfx} = w12_mvq_ld_b128_{csfx}_(ru, _t + rl_q); uu_{pfx} = w12_mvq_ld_b128_{csfx}_(ru, _t + rl_qh); hu_{pfx} = w12_mvq_ld_b128_{csfx}_(ru, _t + rl_h); }}"
            )
        def q5k_sw_asgn(dst, src):
            return (f"qg_{dst} = qg_{src}; ug_{dst} = ug_{src}; hg_{dst} = hg_{src}; "
                    f"qu_{dst} = qu_{src}; uu_{dst} = uu_{src}; hu_{dst} = hu_{src};")
        def q5k_sw_comp(pfx, bp, is_soa=False, next_load=None):
            unpack_g = (f"w12_mvq_unpack_q45_soa_(hg_{pfx}[1], hg_{pfx}[2], hg_{pfx}[3], chunk, soa_sh, &sc0_, &sc1_, &m0_, &m1_);"
                        if is_soa else
                        f"w12_mvq_unpack_q45_scales_(hg_{pfx}[1], hg_{pfx}[2], hg_{pfx}[3], chunk, sc_sh, &sc0_, &sc1_, &m0_, &m1_);")
            unpack_u = (f"w12_mvq_unpack_q45_soa_(hu_{pfx}[1], hu_{pfx}[2], hu_{pfx}[3], chunk, soa_sh, &sc0_, &sc1_, &m0_, &m1_);"
                        if is_soa else
                        f"w12_mvq_unpack_q45_scales_(hu_{pfx}[1], hu_{pfx}[2], hu_{pfx}[3], chunk, sc_sh, &sc0_, &sc1_, &m0_, &m1_);")
            return f"""{{
            float slog_ = 0.0f, shig_ = 0.0f, slou_ = 0.0f, shiu_ = 0.0f, blos_ = 0.0f, bhis_ = 0.0f;
            const float * bb_ = ({bp});
            #pragma unroll
            for (u32 w_ = 0u; w_ < 4u; ++w_) {{
                f32x4 bl_ = *(const f32x4 *)(bb_ + w_ * 4u);
                f32x4 bh_ = *(const f32x4 *)(bb_ + 32u + w_ * 4u);
                u32 qgw_ = qg_{pfx}[w_], hsg_ = ug_{pfx}[w_] >> sh1;
                u32 quw_ = qu_{pfx}[w_], hsu_ = uu_{pfx}[w_] >> sh1;
                slog_ += w12_mvq_dot4_u8_((qgw_ & 0x0f0f0f0fu) | ((hsg_ & 0x01010101u) << 4), bl_);
                shig_ += w12_mvq_dot4_u8_(((qgw_ >> 4) & 0x0f0f0f0fu) | ((hsg_ & 0x02020202u) << 3), bh_);
                slou_ += w12_mvq_dot4_u8_((quw_ & 0x0f0f0f0fu) | ((hsu_ & 0x01010101u) << 4), bl_);
                shiu_ += w12_mvq_dot4_u8_(((quw_ >> 4) & 0x0f0f0f0fu) | ((hsu_ & 0x02020202u) << 3), bh_);
                blos_ += (bl_[0] + bl_[1]) + (bl_[2] + bl_[3]);
                bhis_ += (bh_[0] + bh_[1]) + (bh_[2] + bh_[3]);
                __builtin_amdgcn_sched_barrier(0);
            }}
            u32 sc0_, sc1_, m0_, m1_;
            {unpack_g}
            g0 += fp16_to_f32((u16)hg_{pfx}[0]) * ((float)sc0_ * slog_ + (float)sc1_ * shig_)
                - fp16_to_f32((u16)(hg_{pfx}[0] >> 16)) * ((float)m0_ * blos_ + (float)m1_ * bhis_);
            {unpack_u}
            u0 += fp16_to_f32((u16)hu_{pfx}[0]) * ((float)sc0_ * slou_ + (float)sc1_ * shiu_)
                - fp16_to_f32((u16)(hu_{pfx}[0] >> 16)) * ((float)m0_ * blos_ + (float)m1_ * bhis_);
        }}"""
        specs.append(("q5_k", 256, 176, 8, 2, "sb", "(u64)(k >> 8) * 128ULL <= 0x7fffffffULL",
                      q5k_setup, q5k_soa_setup,
                      q5k_s_decl, q5k_s_load, q5k_s_soa_init, q5k_s_soa_load, q5k_s_asgn, q5k_s_comp,
                      q5k_sw_decl, q5k_sw_load, q5k_sw_soa_init, q5k_sw_soa_load, q5k_sw_asgn, q5k_sw_comp))

        # --- Q6_K (256 elems, 210B, 8 lanes/superblock -> 4 superblocks/step) ---
        q6k_setup = """
    const u32 sb     = lane >> 3;
    const u32 g      = lane & 7u;
    const u32 h      = g >> 2;
    const u32 grp    = (g >> 1) & 1u;
    const u32 is     = g & 1u;
    const u32 ql_off = h * 64u + grp * 32u + is * 16u;
    const u32 qh_off = 128u + h * 32u + is * 16u;
    const u32 sc_off = 192u + h * 8u;
    const u32 sc_sh  = (is + grp * 2u) * 8u;
    const u32 qh_sh  = grp * 2u;
    const u32 b_off  = h * 128u + grp * 32u + is * 16u;"""
        q6k_soa_setup = """
    const u32 sb     = lane >> 3;
    const u32 g      = lane & 7u;
    const u32 h      = g >> 2;
    const u32 grp    = (g >> 1) & 1u;
    const u32 is     = g & 1u;
    const u32 ql_off = h * 64u + grp * 32u + is * 16u;
    const u32 qh_off = h * 32u + is * 16u;
    const u32 sc_off = h * 8u;
    const u32 sc_sh  = (is + grp * 2u) * 8u;
    const u32 qh_sh  = grp * 2u;
    const u32 b_off  = h * 128u + grp * 32u + is * 16u;"""
        def q6k_s_decl(pfx):
            return (f"u32x4 ql_{pfx} = {{0u,0u,0u,0u}}, qh_{pfx} = {{0u,0u,0u,0u}}; "
                    f"u32x2 sc_{pfx} = {{0u,0u}}; u16 d_{pfx} = 0u;")
        def q6k_s_load(pfx, off, r, csfx):
            return (f"ql_{pfx} = w12_mvq_ld_b128_{csfx}_({r}, ({off}) + ql_off); "
                    f"qh_{pfx} = w12_mvq_ld_b128_{csfx}_({r}, ({off}) + qh_off); "
                    f"sc_{pfx} = w12_mvq_ld_b64_{csfx}_({r}, ({off}) + sc_off); "
                    f"d_{pfx} = w12_mvq_ld_b16_{csfx}_({r}, ({off}) + 208u);")
        def q6k_s_soa_init():
            return (
                "    const u32 rt = uni_u32_(row >> 4);\n"
                "    const u32 rl = uni_u32_(row & 15u);\n"
                "    const u32 rt_bytes = nblocks * 3360u;\n"
                "    const u32 rl_ql = rl * 128u + ql_off;\n"
                "    const u32 rl_qh = 2048u + rl * 64u + qh_off;\n"
                "    const u32 rl_sc = 3072u + rl * 16u + sc_off;\n"
                "    const u32 rl_d  = 3328u + rl * 2u;\n"
                "    __amdgpu_buffer_rsrc_t ra = w12_mvq_buf_rsrc_(a + (u64)rt * (u64)rt_bytes, rt_bytes);"
            )
        def q6k_s_soa_load(pfx, ivar, csfx):
            return (
                f"{{ u32 _t = ({ivar}) * 3360u; "
                f"ql_{pfx} = w12_mvq_ld_b128_{csfx}_(ra, _t + rl_ql); qh_{pfx} = w12_mvq_ld_b128_{csfx}_(ra, _t + rl_qh); "
                f"sc_{pfx} = w12_mvq_ld_b64_{csfx}_(ra, _t + rl_sc); d_{pfx} = w12_mvq_ld_b16_{csfx}_(ra, _t + rl_d); }}"
            )
        def q6k_s_asgn(dst, src):
            return f"ql_{dst} = ql_{src}; qh_{dst} = qh_{src}; sc_{dst} = sc_{src}; d_{dst} = d_{src};"
        def q6k_s_comp(pfx, bp, is_soa=False, next_load=None):
            if next_load is not None:
                return f"""{{
            float slo_ = 0.0f, shi_ = 0.0f, blo_s_ = 0.0f, bhi_s_ = 0.0f;
            const float * bb_ = ({bp});
            #pragma unroll
            for (u32 w_ = 0u; w_ < 2u; ++w_) {{
                f32x4 bl_ = *(const f32x4 *)(bb_ + w_ * 4u);
                f32x4 bh_ = *(const f32x4 *)(bb_ + 64u + w_ * 4u);
                u32 qs_ = qh_{pfx}[w_] >> qh_sh;
                u32 qw_ = ql_{pfx}[w_];
                slo_ += w12_mvq_dot4_u8_((qw_ & 0x0f0f0f0fu) | ((qs_ & 0x03030303u) << 4), bl_);
                shi_ += w12_mvq_dot4_u8_(((qw_ >> 4) & 0x0f0f0f0fu) | (qs_ & 0x30303030u), bh_);
                blo_s_ += (bl_[0] + bl_[1]) + (bl_[2] + bl_[3]);
                bhi_s_ += (bh_[0] + bh_[1]) + (bh_[2] + bh_[3]);
            }}
            f32x4 bl2_ = *(const f32x4 *)(bb_ + 8u);
            f32x4 bh2_ = *(const f32x4 *)(bb_ + 72u);
            f32x4 bl3_ = *(const f32x4 *)(bb_ + 12u);
            f32x4 bh3_ = *(const f32x4 *)(bb_ + 76u);
            __builtin_amdgcn_sched_barrier(0);
            {next_load}
            __builtin_amdgcn_sched_barrier(0);
            {{
                u32 qs2_ = qh_{pfx}[2] >> qh_sh, qw2_ = ql_{pfx}[2];
                slo_ += w12_mvq_dot4_u8_((qw2_ & 0x0f0f0f0fu) | ((qs2_ & 0x03030303u) << 4), bl2_);
                shi_ += w12_mvq_dot4_u8_(((qw2_ >> 4) & 0x0f0f0f0fu) | (qs2_ & 0x30303030u), bh2_);
                blo_s_ += (bl2_[0] + bl2_[1]) + (bl2_[2] + bl2_[3]);
                bhi_s_ += (bh2_[0] + bh2_[1]) + (bh2_[2] + bh2_[3]);
                u32 qs3_ = qh_{pfx}[3] >> qh_sh, qw3_ = ql_{pfx}[3];
                slo_ += w12_mvq_dot4_u8_((qw3_ & 0x0f0f0f0fu) | ((qs3_ & 0x03030303u) << 4), bl3_);
                shi_ += w12_mvq_dot4_u8_(((qw3_ >> 4) & 0x0f0f0f0fu) | (qs3_ & 0x30303030u), bh3_);
                blo_s_ += (bl3_[0] + bl3_[1]) + (bl3_[2] + bl3_[3]);
                bhi_s_ += (bh3_[0] + bh3_[1]) + (bh3_[2] + bh3_[3]);
            }}
            float d_ = fp16_to_f32(d_{pfx});
            float sc0f_ = (float)(i8)(sc_{pfx}[0] >> sc_sh);
            float sc1f_ = (float)(i8)(sc_{pfx}[1] >> sc_sh);
            acc += d_ * (sc0f_ * (slo_ - 32.0f * blo_s_) + sc1f_ * (shi_ - 32.0f * bhi_s_));
        }}"""
            return f"""{{
            float slo_ = 0.0f, shi_ = 0.0f, blo_s_ = 0.0f, bhi_s_ = 0.0f;
            const float * bb_ = ({bp});
            #pragma unroll
            for (u32 w_ = 0u; w_ < 4u; ++w_) {{
                f32x4 bl_ = *(const f32x4 *)(bb_ + w_ * 4u);
                f32x4 bh_ = *(const f32x4 *)(bb_ + 64u + w_ * 4u);
                u32 qs_ = qh_{pfx}[w_] >> qh_sh;
                u32 qw_ = ql_{pfx}[w_];
                slo_ += w12_mvq_dot4_u8_((qw_ & 0x0f0f0f0fu) | ((qs_ & 0x03030303u) << 4), bl_);
                shi_ += w12_mvq_dot4_u8_(((qw_ >> 4) & 0x0f0f0f0fu) | (qs_ & 0x30303030u), bh_);
                blo_s_ += (bl_[0] + bl_[1]) + (bl_[2] + bl_[3]);
                bhi_s_ += (bh_[0] + bh_[1]) + (bh_[2] + bh_[3]);
                __builtin_amdgcn_sched_barrier(0);
            }}
            float d_ = fp16_to_f32(d_{pfx});
            float sc0f_ = (float)(i8)(sc_{pfx}[0] >> sc_sh);
            float sc1f_ = (float)(i8)(sc_{pfx}[1] >> sc_sh);
            acc += d_ * (sc0f_ * (slo_ - 32.0f * blo_s_) + sc1f_ * (shi_ - 32.0f * bhi_s_));
        }}"""
        def q6k_sw_decl(pfx):
            return (f"u32x4 qlg_{pfx} = {{0u,0u,0u,0u}}, qhg_{pfx} = {{0u,0u,0u,0u}}, "
                    f"qlu_{pfx} = {{0u,0u,0u,0u}}, qhu_{pfx} = {{0u,0u,0u,0u}}; "
                    f"u32x2 scg_{pfx} = {{0u,0u}}, scu_{pfx} = {{0u,0u}}; "
                    f"u16 dg_{pfx} = 0u, du_{pfx} = 0u;")
        def q6k_sw_load(pfx, off, rg, ru, csfx):
            return (f"qlg_{pfx} = w12_mvq_ld_b128_{csfx}_({rg}, ({off}) + ql_off); "
                    f"qhg_{pfx} = w12_mvq_ld_b128_{csfx}_({rg}, ({off}) + qh_off); "
                    f"scg_{pfx} = w12_mvq_ld_b64_{csfx}_({rg}, ({off}) + sc_off); "
                    f"dg_{pfx} = w12_mvq_ld_b16_{csfx}_({rg}, ({off}) + 208u); "
                    f"qlu_{pfx} = w12_mvq_ld_b128_{csfx}_({ru}, ({off}) + ql_off); "
                    f"qhu_{pfx} = w12_mvq_ld_b128_{csfx}_({ru}, ({off}) + qh_off); "
                    f"scu_{pfx} = w12_mvq_ld_b64_{csfx}_({ru}, ({off}) + sc_off); "
                    f"du_{pfx} = w12_mvq_ld_b16_{csfx}_({ru}, ({off}) + 208u);")
        def q6k_sw_soa_init():
            return (
                "    const u32 rt = uni_u32_(row >> 4);\n"
                "    const u32 rl = uni_u32_(row & 15u);\n"
                "    const u32 rt_bytes = nblocks * 3360u;\n"
                "    const u32 rl_ql = rl * 128u + ql_off;\n"
                "    const u32 rl_qh = 2048u + rl * 64u + qh_off;\n"
                "    const u32 rl_sc = 3072u + rl * 16u + sc_off;\n"
                "    const u32 rl_d  = 3328u + rl * 2u;\n"
                "    __amdgpu_buffer_rsrc_t rg = w12_mvq_buf_rsrc_(ag + (u64)rt * (u64)rt_bytes, rt_bytes);\n"
                "    __amdgpu_buffer_rsrc_t ru = w12_mvq_buf_rsrc_(au + (u64)rt * (u64)rt_bytes, rt_bytes);"
            )
        def q6k_sw_soa_load(pfx, ivar, csfx):
            return (
                f"{{ u32 _t = ({ivar}) * 3360u; "
                f"qlg_{pfx} = w12_mvq_ld_b128_{csfx}_(rg, _t + rl_ql); qhg_{pfx} = w12_mvq_ld_b128_{csfx}_(rg, _t + rl_qh); "
                f"scg_{pfx} = w12_mvq_ld_b64_{csfx}_(rg, _t + rl_sc); dg_{pfx} = w12_mvq_ld_b16_{csfx}_(rg, _t + rl_d); "
                f"qlu_{pfx} = w12_mvq_ld_b128_{csfx}_(ru, _t + rl_ql); qhu_{pfx} = w12_mvq_ld_b128_{csfx}_(ru, _t + rl_qh); "
                f"scu_{pfx} = w12_mvq_ld_b64_{csfx}_(ru, _t + rl_sc); du_{pfx} = w12_mvq_ld_b16_{csfx}_(ru, _t + rl_d); }}"
            )
        def q6k_sw_asgn(dst, src):
            return (f"qlg_{dst} = qlg_{src}; qhg_{dst} = qhg_{src}; scg_{dst} = scg_{src}; dg_{dst} = dg_{src}; "
                    f"qlu_{dst} = qlu_{src}; qhu_{dst} = qhu_{src}; scu_{dst} = scu_{src}; du_{dst} = du_{src};")
        def q6k_sw_comp(pfx, bp, is_soa=False, next_load=None):
            return f"""{{
            float slog_ = 0.0f, shig_ = 0.0f, slou_ = 0.0f, shiu_ = 0.0f, blos_ = 0.0f, bhis_ = 0.0f;
            const float * bb_ = ({bp});
            #pragma unroll
            for (u32 w_ = 0u; w_ < 4u; ++w_) {{
                f32x4 bl_ = *(const f32x4 *)(bb_ + w_ * 4u);
                f32x4 bh_ = *(const f32x4 *)(bb_ + 64u + w_ * 4u);
                u32 qsg_ = qhg_{pfx}[w_] >> qh_sh, qwg_ = qlg_{pfx}[w_];
                u32 qsu_ = qhu_{pfx}[w_] >> qh_sh, qwu_ = qlu_{pfx}[w_];
                slog_ += w12_mvq_dot4_u8_((qwg_ & 0x0f0f0f0fu) | ((qsg_ & 0x03030303u) << 4), bl_);
                shig_ += w12_mvq_dot4_u8_(((qwg_ >> 4) & 0x0f0f0f0fu) | (qsg_ & 0x30303030u), bh_);
                slou_ += w12_mvq_dot4_u8_((qwu_ & 0x0f0f0f0fu) | ((qsu_ & 0x03030303u) << 4), bl_);
                shiu_ += w12_mvq_dot4_u8_(((qwu_ >> 4) & 0x0f0f0f0fu) | (qsu_ & 0x30303030u), bh_);
                blos_ += (bl_[0] + bl_[1]) + (bl_[2] + bl_[3]);
                bhis_ += (bh_[0] + bh_[1]) + (bh_[2] + bh_[3]);
                __builtin_amdgcn_sched_barrier(0);
            }}
            float b32l_ = 32.0f * blos_, b32h_ = 32.0f * bhis_;
            g0 += fp16_to_f32(dg_{pfx}) * ((float)(i8)(scg_{pfx}[0] >> sc_sh) * (slog_ - b32l_)
                                          + (float)(i8)(scg_{pfx}[1] >> sc_sh) * (shig_ - b32h_));
            u0 += fp16_to_f32(du_{pfx}) * ((float)(i8)(scu_{pfx}[0] >> sc_sh) * (slou_ - b32l_)
                                          + (float)(i8)(scu_{pfx}[1] >> sc_sh) * (shiu_ - b32h_));
        }}"""
        specs.append(("q6_k", 256, 210, 8, 2, "sb", "(u64)(k >> 8) * 128ULL <= 0x7fffffffULL",
                      q6k_setup, q6k_soa_setup,
                      q6k_s_decl, q6k_s_load, q6k_s_soa_init, q6k_s_soa_load, q6k_s_asgn, q6k_s_comp,
                      q6k_sw_decl, q6k_sw_load, q6k_sw_soa_init, q6k_sw_soa_load, q6k_sw_asgn, q6k_sw_comp))

        # --- Q8_0 (32 elems, 34B, 2 lanes/block -> 16 blocks/step) ---
        q8_setup = """
    const u32 bi_l  = lane >> 1;
    const u32 g2    = lane & 1u;
    const u32 q_add = 2u + g2 * 16u;
    const u32 b_off = g2 * 16u;"""
        q8_soa_setup = """
    const u32 bi_l  = lane >> 1;
    const u32 g2    = lane & 1u;
    const u32 q_add = g2 * 16u;
    const u32 b_off = g2 * 16u;"""
        def q8_s_decl(pfx):
            return f"u32x4 q_{pfx} = {{0u,0u,0u,0u}}; u16 d_{pfx} = 0u;"
        def q8_s_load(pfx, off, r, csfx):
            return (f"q_{pfx} = w12_mvq_ld_b128_{csfx}_({r}, ({off}) + q_add); "
                    f"d_{pfx} = w12_mvq_ld_b16_{csfx}_({r}, {off});")
        def q8_s_soa_init():
            return (
                "    const u32 rt = uni_u32_(row >> 4);\n"
                "    const u32 rl = uni_u32_(row & 15u);\n"
                "    const u32 rt_bytes = (k >> 6) * 1088u;\n"
                "    const u32 rl_q = rl * 64u + q_add;\n"
                "    const u32 rl_d = 1024u + rl * 4u;\n"
                "    __amdgpu_buffer_rsrc_t ra = w12_mvq_buf_rsrc_(a + (u64)rt * (u64)rt_bytes, rt_bytes);"
            )
        def q8_s_soa_load(pfx, ivar, csfx):
            return (
                f"{{ u32 _t = (({ivar}) >> 1) * 1088u, _s = ({ivar}) & 1u; "
                f"q_{pfx} = w12_mvq_ld_b128_{csfx}_(ra, _t + rl_q + _s * 32u); "
                f"d_{pfx} = w12_mvq_ld_b16_{csfx}_(ra, _t + rl_d + _s * 2u); }}"
            )
        def q8_s_asgn(dst, src):
            return f"q_{dst} = q_{src}; d_{dst} = d_{src};"
        def q8_s_comp(pfx, bp, is_soa=False, next_load=None):
            return f"acc += fp16_to_f32(d_{pfx}) * dot16_i8_f32_(q_{pfx}, ({bp}));"
        def q8_sw_decl(pfx):
            return f"u32x4 qg_{pfx} = {{0u,0u,0u,0u}}, qu_{pfx} = {{0u,0u,0u,0u}}; u16 dg_{pfx} = 0u, du_{pfx} = 0u;"
        def q8_sw_load(pfx, off, rg, ru, csfx):
            return (f"qg_{pfx} = w12_mvq_ld_b128_{csfx}_({rg}, ({off}) + q_add); "
                    f"dg_{pfx} = w12_mvq_ld_b16_{csfx}_({rg}, {off}); "
                    f"qu_{pfx} = w12_mvq_ld_b128_{csfx}_({ru}, ({off}) + q_add); "
                    f"du_{pfx} = w12_mvq_ld_b16_{csfx}_({ru}, {off});")
        def q8_sw_soa_init():
            return (
                "    const u32 rt = uni_u32_(row >> 4);\n"
                "    const u32 rl = uni_u32_(row & 15u);\n"
                "    const u32 rt_bytes = (k >> 6) * 1088u;\n"
                "    const u32 rl_q = rl * 64u + q_add;\n"
                "    const u32 rl_d = 1024u + rl * 4u;\n"
                "    __amdgpu_buffer_rsrc_t rg = w12_mvq_buf_rsrc_(ag + (u64)rt * (u64)rt_bytes, rt_bytes);\n"
                "    __amdgpu_buffer_rsrc_t ru = w12_mvq_buf_rsrc_(au + (u64)rt * (u64)rt_bytes, rt_bytes);"
            )
        def q8_sw_soa_load(pfx, ivar, csfx):
            return (
                f"{{ u32 _t = (({ivar}) >> 1) * 1088u, _s = ({ivar}) & 1u; "
                f"qg_{pfx} = w12_mvq_ld_b128_{csfx}_(rg, _t + rl_q + _s * 32u); "
                f"dg_{pfx} = w12_mvq_ld_b16_{csfx}_(rg, _t + rl_d + _s * 2u); "
                f"qu_{pfx} = w12_mvq_ld_b128_{csfx}_(ru, _t + rl_q + _s * 32u); "
                f"du_{pfx} = w12_mvq_ld_b16_{csfx}_(ru, _t + rl_d + _s * 2u); }}"
            )
        def q8_sw_asgn(dst, src):
            return f"qg_{dst} = qg_{src}; dg_{dst} = dg_{src}; qu_{dst} = qu_{src}; du_{dst} = du_{src};"
        def q8_sw_comp(pfx, bp, is_soa=False, next_load=None):
            if next_load is not None:
                return f"""{{
            const float * bp_ = ({bp});
            f32x4 v0_ = *(const f32x4 *)(bp_ + 0u);
            f32x4 v1_ = *(const f32x4 *)(bp_ + 4u);
            f32x4 v2_ = *(const f32x4 *)(bp_ + 8u);
            f32x4 v3_ = *(const f32x4 *)(bp_ + 12u);
            __builtin_amdgcn_sched_barrier(0);
            {next_load}
            __builtin_amdgcn_sched_barrier(0);
            float bsum128_ = 128.0f * ((((v0_[0] + v0_[1]) + (v0_[2] + v0_[3]))
                                      + ((v1_[0] + v1_[1]) + (v1_[2] + v1_[3])))
                                     + (((v2_[0] + v2_[1]) + (v2_[2] + v2_[3]))
                                      + ((v3_[0] + v3_[1]) + (v3_[2] + v3_[3]))));
            float sg_ = (w12_mvq_dot4_u8_(qg_{pfx}[0] ^ 0x80808080u, v0_)
                       + w12_mvq_dot4_u8_(qg_{pfx}[1] ^ 0x80808080u, v1_))
                      + (w12_mvq_dot4_u8_(qg_{pfx}[2] ^ 0x80808080u, v2_)
                       + w12_mvq_dot4_u8_(qg_{pfx}[3] ^ 0x80808080u, v3_)) - bsum128_;
            float su_ = (w12_mvq_dot4_u8_(qu_{pfx}[0] ^ 0x80808080u, v0_)
                       + w12_mvq_dot4_u8_(qu_{pfx}[1] ^ 0x80808080u, v1_))
                      + (w12_mvq_dot4_u8_(qu_{pfx}[2] ^ 0x80808080u, v2_)
                       + w12_mvq_dot4_u8_(qu_{pfx}[3] ^ 0x80808080u, v3_)) - bsum128_;
            g0 += fp16_to_f32(dg_{pfx}) * sg_;
            u0 += fp16_to_f32(du_{pfx}) * su_;
        }}"""
            return f"""{{
            float sg_, su_;
            w12_mvq_dot16_i8_pair_(qg_{pfx}, qu_{pfx}, ({bp}), &sg_, &su_);
            g0 += fp16_to_f32(dg_{pfx}) * sg_;
            u0 += fp16_to_f32(du_{pfx}) * su_;
        }}"""
        specs.append(("q8_0", 32, 34, 5, 4, "bi_l", "(u64)k <= 0x7fffffffULL",
                      q8_setup, q8_soa_setup,
                      q8_s_decl, q8_s_load, q8_s_soa_init, q8_s_soa_load, q8_s_asgn, q8_s_comp,
                      q8_sw_decl, q8_sw_load, q8_sw_soa_init, q8_sw_soa_load, q8_sw_asgn, q8_sw_comp))

        return specs

    def emit_mvq_2way(name, kparams, body_aos, body_soa):
        lds_s, exec_aos = _split_lds_and_exec(body_aos)
        _, exec_soa = _split_lds_and_exec(body_soa)
        prefix = (lds_s + "\n") if lds_s else ""
        full_body = f"""{prefix}    if ((kfd_slc & 2u) != 0u) {{
{exec_soa}
    }} else {{
{exec_aos}
    }}"""
        return emit_kernel(name, kparams + ["u32 kfd_slc"], full_body, occ_128)

    for (tname, blk_elems, blk_bytes, k_shift, step_shift, lbn, _cond_soa_dlc,
         setup_code, soa_setup_code,
         s_decl, s_load, s_soa_init, s_soa_load, s_asgn, s_comp,
         sw_decl, sw_load, sw_soa_init, sw_soa_load, sw_asgn, sw_comp) in make_fmt_specs():
        step4_shift = step_shift + 2

        def _s_aos_load(pfx, ivar, csfx):
            return f"{{ u32 _off = ({ivar}) * {blk_bytes}u; {s_load(pfx, '_off', 'ra', csfx)} }}"

        def _sw_aos_load(pfx, ivar, csfx):
            return f"{{ u32 _off = ({ivar}) * {blk_bytes}u; {sw_load(pfx, '_off', 'rg', 'ru', csfx)} }}"

        def _mvq_pipe_loop(decl_fn, ld_fn, asgn_fn, comp_fn, is_soa, csfx, is_sk, inline_next=True):
            step_sz = 1 << step_shift
            if is_sk:
                steps_v = "w_steps"
                ic_init = f"b_start + {lbn}"
                end_v   = "b_end"
            else:
                steps_v = "nsteps"
                ic_init = lbn
                end_v   = "nblocks"
            bp_c = f"bf + (u64)i_c * {blk_elems}u + b_off"
            bp_t = f"bf + (u64)i_t * {blk_elems}u + b_off"
            if inline_next:
                body_iter = f"""                u32 i_n = i_c + {step_sz}u;
                {comp_fn("c", bp_c, is_soa, next_load=ld_fn("n", "i_n", csfx))}
                i_c = i_n;
                {asgn_fn("c", "n")}"""
                body_epi = f"""            const u32 i_t = i_c + {step_sz}u;
            const bool has_t = (i_t < {end_v});
            {comp_fn("c", bp_c, is_soa, next_load=f"if (has_t) {{ {ld_fn('n', 'i_t', csfx)} }}")}
            if (has_t) {{
                {comp_fn("n", bp_t, is_soa)}
            }}"""
            else:
                body_iter = f"""                u32 i_n = i_c + {step_sz}u;
                {ld_fn("n", "i_n", csfx)}
                __builtin_amdgcn_sched_barrier(0);
                {comp_fn("c", bp_c, is_soa)}
                i_c = i_n;
                {asgn_fn("c", "n")}"""
                body_epi = f"""            const u32 i_t = i_c + {step_sz}u;
            const bool has_t = (i_t < {end_v});
            if (has_t) {{
                {ld_fn("n", "i_t", csfx)}
            }}
            __builtin_amdgcn_sched_barrier(0);
            {comp_fn("c", bp_c, is_soa)}
            if (has_t) {{
                {comp_fn("n", bp_t, is_soa)}
            }}"""
            return f"""        if ({steps_v} > 0u) {{
            u32 i_c = {ic_init};
            {decl_fn("c")}
            {decl_fn("n")}
            {ld_fn("c", "i_c", csfx)}
            #pragma clang loop unroll(disable)
            for (u32 s = 1u; s < {steps_v}; ++s) {{
{body_iter}
            }}
{body_epi}
        }} else {{
            const u32 i_t = {ic_init};
            if (i_t < {end_v}) {{
                {decl_fn("c")}
                {ld_fn("c", "i_t", csfx)}
                {comp_fn("c", bp_t, is_soa)}
            }}
        }}"""

        def _mk_mv1(is_soa):
            sc = soa_setup_code if is_soa else setup_code
            r_init = s_soa_init() if is_soa else f"    __amdgpu_buffer_rsrc_t ra = w12_mvq_buf_rsrc_(a + (u64)row * a_nb1, nblocks * {blk_bytes}u);"
            ld = s_soa_load if is_soa else _s_aos_load
            return f"""    const u32 lane = LID_X() & 31u;
    const u32 wid  = uni_u32_(LID_X() >> 5);
    const u32 row  = uni_u32_(WG_X() * 4u + wid);
    if (row >= n) return;
    const u32 nblocks = k >> {k_shift};
    const u32 nsteps  = nblocks >> {step_shift};
{sc}
{r_init}
    const float * bf = (const float *) b;
    float acc = 0.0f;
    if (__builtin_expect(uni_u32_(kfd_slc & 1u) != 0u, 1)) {{
{_mvq_pipe_loop(s_decl, ld, s_asgn, s_comp, is_soa, "slc", False)}
    }} else {{
{_mvq_pipe_loop(s_decl, ld, s_asgn, s_comp, is_soa, "c", False)}
    }}
    float res = mv_warp_sum_dpp_(acc);
    if (lane == 0u) *(float *)(c + (u64)row * c_nb0) = add_p ? (res + add_p[row]) : res;"""

        # 1) Single-matrix MV1 (4 rows/WG, 1 row/wave, 0 LDS, 0 barriers, B-before-A_next SW pipeline)
        if tname != "q8_0":
            out.append(emit_mvq_2way(
                f"k_mvq_mv1_{tname}", mv_params,
                _mk_mv1(False), _mk_mv1(True)))

        def _mk_sk(is_soa):
            sc = soa_setup_code if is_soa else setup_code
            r_init = s_soa_init() if is_soa else f"    __amdgpu_buffer_rsrc_t ra = w12_mvq_buf_rsrc_(a + (u64)row * a_nb1, nblocks * {blk_bytes}u);"
            ld = s_soa_load if is_soa else _s_aos_load
            return f"""    __attribute__((address_space(3), aligned(16))) static float lds_red[4];
    const u32 lane = LID_X() & 31u;
    const u32 wid  = uni_u32_(LID_X() >> 5);
    const u32 row  = uni_u32_(WG_X());
    if (row >= n) return;
    const u32 nblocks  = k >> {k_shift};
    const u32 b_per_w  = uni_u32_((nblocks + 3u) >> 2);
    const u32 b_start  = uni_u32_(wid * b_per_w);
    const u32 b_end    = uni_u32_((b_start + b_per_w < nblocks) ? (b_start + b_per_w) : nblocks);
    const u32 w_blocks = uni_u32_((b_end > b_start) ? (b_end - b_start) : 0u);
    const u32 w_steps  = uni_u32_(w_blocks >> {step_shift});
{sc}
{r_init}
    const float * bf = (const float *) b;
    float acc = 0.0f;
    if (__builtin_expect(uni_u32_(kfd_slc & 1u) != 0u, 1)) {{
{_mvq_pipe_loop(s_decl, ld, s_asgn, s_comp, is_soa, "slc", True)}
    }} else {{
{_mvq_pipe_loop(s_decl, ld, s_asgn, s_comp, is_soa, "c", True)}
    }}
    float wsum = mv_warp_sum_dpp_(acc);
    if (lane == 0u) lds_red[wid] = wsum;
    BARRIER();
    if (LID_X() == 0u) {{
        float res = (lds_red[0] + lds_red[1]) + (lds_red[2] + lds_red[3]);
        *(float *)(c + (u64)row * c_nb0) = add_p ? (res + add_p[row]) : res;
    }}"""

        # 2) Single-matrix Split-K (4 warps/row, 1 row/WG, contiguous warp range, B-before-A_next SW pipeline)
        if tname != "q8_0":
            out.append(emit_mvq_2way(
                f"k_mvq_sk_{tname}", mv_params,
                _mk_sk(False), _mk_sk(True)))

        def _mk_sw(is_soa):
            sc = soa_setup_code if is_soa else setup_code
            r_init = (sw_soa_init() if is_soa else
                      f"    const u32 rbytes = nblocks * {blk_bytes}u;\n"
                      f"    __amdgpu_buffer_rsrc_t rg = w12_mvq_buf_rsrc_(ag + (u64)row * ag_nb1, rbytes);\n"
                      f"    __amdgpu_buffer_rsrc_t ru = w12_mvq_buf_rsrc_(au + (u64)row * au_nb1, rbytes);")
            ld = sw_soa_load if is_soa else _sw_aos_load
            use_in = (tname == "q8_0")
            return f"""    const u32 lane = LID_X() & 31u;
    const u32 wid  = uni_u32_(LID_X() >> 5);
    const u32 row  = uni_u32_(WG_X() * 4u + wid);
    if (row >= n) return;
    const u32 nblocks = k >> {k_shift};
    const u32 nsteps  = nblocks >> {step_shift};
{sc}
{r_init}
    const float * bf = (const float *) b;
    float g0 = 0.0f, u0 = 0.0f;
    if (__builtin_expect(uni_u32_(kfd_slc & 1u) != 0u, 1)) {{
{_mvq_pipe_loop(sw_decl, ld, sw_asgn, sw_comp, is_soa, "slc", False, inline_next=use_in)}
    }} else {{
{_mvq_pipe_loop(sw_decl, ld, sw_asgn, sw_comp, is_soa, "c", False, inline_next=use_in)}
    }}
    float sg = mv_warp_sum_dpp_(g0);
    float su = mv_warp_sum_dpp_(u0);
    if (lane == 0u) *(float *)(c + (u64)row * c_nb0) = (sg * fast_rcpf_(1.0f + fast_expf_(-sg))) * su;"""

        def _mk_sw_q45(csfx, is_sk):
            is_q5 = (tname == "q5_k")
            tile_b = 2816 if is_q5 else 2304
            hdr_off = 2560 if is_q5 else 2048
            q_aos_off = 48 if is_q5 else 16
            qh_setup = (
                "    const u32 qh_add = is_soa ? (2048u + rl * 32u + half * 16u) : (16u + half * 16u);\n"
            ) if is_q5 else ""
            def _decl(p):
                s = f"u32x4 qg_{p} = {{0u,0u,0u,0u}}, hg_{p} = {{0u,0u,0u,0u}}, qu_{p} = {{0u,0u,0u,0u}}, hu_{p} = {{0u,0u,0u,0u}}"
                if is_q5: s += f", ug_{p} = {{0u,0u,0u,0u}}, uu_{p} = {{0u,0u,0u,0u}}"
                return s + ";"
            def _ld(p, iv):
                s = (f"{{ u32 _t = ({iv}) * sb_stride; "
                     f"qg_{p} = w12_mvq_ld_b128_{csfx}_(rg, _t + q_add); "
                     f"qu_{p} = w12_mvq_ld_b128_{csfx}_(ru, _t + q_add); ")
                if is_q5:
                    s += f"ug_{p} = w12_mvq_ld_b128_{csfx}_(rg, _t + qh_add); uu_{p} = w12_mvq_ld_b128_{csfx}_(ru, _t + qh_add); "
                s += (f"hg_{p} = w12_mvq_ld_b128_{csfx}_(rg, _t + h_add); "
                      f"hu_{p} = w12_mvq_ld_b128_{csfx}_(ru, _t + h_add); }}")
                return s
            def _asgn(d, s):
                r = f"qg_{d} = qg_{s}; hg_{d} = hg_{s}; qu_{d} = qu_{s}; hu_{d} = hu_{s};"
                if is_q5: r += f" ug_{d} = ug_{s}; uu_{d} = uu_{s};"
                return r
            def _comp(p, bp):
                sh1_decl = "            const u32 sh1_ = ((lane & 7u) >> 1) * 2u;\n" if is_q5 else ""
                inner_lo = (
                    f"u32 qgw_ = qg_{p}[w_], hsg_ = ug_{p}[w_] >> sh1_; u32 quw_ = qu_{p}[w_], hsu_ = uu_{p}[w_] >> sh1_;\n"
                    f"                slog_ += dot4_u8_f32x4_((qgw_ & 0x0f0f0f0fu) | ((hsg_ & 0x01010101u) << 4), bl_);\n"
                    f"                slou_ += dot4_u8_f32x4_((quw_ & 0x0f0f0f0fu) | ((hsu_ & 0x01010101u) << 4), bl_);"
                ) if is_q5 else (
                    f"u32 qgw_ = qg_{p}[w_], quw_ = qu_{p}[w_];\n"
                    f"                slog_ += dot4_u8_f32x4_(qgw_ & 0x0f0f0f0fu, bl_);\n"
                    f"                slou_ += dot4_u8_f32x4_(quw_ & 0x0f0f0f0fu, bl_);"
                )
                inner_hi = (
                    f"shig_ += dot4_u8_f32x4_(((qgw_ >> 4) & 0x0f0f0f0fu) | ((hsg_ & 0x02020202u) << 3), bh_);\n"
                    f"                shiu_ += dot4_u8_f32x4_(((quw_ >> 4) & 0x0f0f0f0fu) | ((hsu_ & 0x02020202u) << 3), bh_);"
                ) if is_q5 else (
                    f"shig_ += dot4_u8_f32x4_((qgw_ >> 4) & 0x0f0f0f0fu, bh_);\n"
                    f"                shiu_ += dot4_u8_f32x4_((quw_ >> 4) & 0x0f0f0f0fu, bh_);"
                )
                return f"""{{
            float slog_ = 0.0f, shig_ = 0.0f, slou_ = 0.0f, shiu_ = 0.0f, blos_ = 0.0f, bhis_ = 0.0f;
            const float * bb_ = ({bp});
{sh1_decl}            #pragma unroll
            for (u32 w_ = 0u; w_ < 4u; ++w_) {{
                f32x4 bl_ = *(const f32x4 *)(bb_ + w_ * 4u);
                {inner_lo}
                blos_ += (bl_[0] + bl_[1]) + (bl_[2] + bl_[3]);
                __builtin_amdgcn_sched_barrier(0);
                f32x4 bh_ = *(const f32x4 *)(bb_ + 32u + w_ * 4u);
                {inner_hi}
                bhis_ += (bh_[0] + bh_[1]) + (bh_[2] + bh_[3]);
                __builtin_amdgcn_sched_barrier(0);
            }}
            const u32 ch_ = (lane & 7u) >> 1;
            u32 sc0_, sc1_, m0_, m1_;
            if (is_soa) {{
                w12_mvq_unpack_q45_soa_(hg_{p}[1], hg_{p}[2], hg_{p}[3], ch_, (0u - ch_ * 8u) & 31u, &sc0_, &sc1_, &m0_, &m1_);
            }} else {{
                w12_mvq_unpack_q45_scales_(hg_{p}[1], hg_{p}[2], hg_{p}[3], ch_, (ch_ & 1u) * 16u, &sc0_, &sc1_, &m0_, &m1_);
            }}
            g0 += fp16_to_f32((u16)hg_{p}[0]) * ((float)sc0_ * slog_ + (float)sc1_ * shig_)
                - fp16_to_f32((u16)(hg_{p}[0] >> 16)) * ((float)m0_ * blos_ + (float)m1_ * bhis_);
            if (is_soa) {{
                w12_mvq_unpack_q45_soa_(hu_{p}[1], hu_{p}[2], hu_{p}[3], ch_, (0u - ch_ * 8u) & 31u, &sc0_, &sc1_, &m0_, &m1_);
            }} else {{
                w12_mvq_unpack_q45_scales_(hu_{p}[1], hu_{p}[2], hu_{p}[3], ch_, (ch_ & 1u) * 16u, &sc0_, &sc1_, &m0_, &m1_);
            }}
            u0 += fp16_to_f32((u16)hu_{p}[0]) * ((float)sc0_ * slou_ + (float)sc1_ * shiu_)
                - fp16_to_f32((u16)(hu_{p}[0] >> 16)) * ((float)m0_ * blos_ + (float)m1_ * bhis_);
        }}"""
            lds_h = ("    __attribute__((address_space(3), aligned(16))) static float lds_g[4];\n"
                     "    __attribute__((address_space(3), aligned(16))) static float lds_u[4];\n") if is_sk else ""
            row_e = "WG_X()" if is_sk else "WG_X() * 4u + wid"
            if is_q5:
                if is_sk:
                    st_decl = (
                        "    const u32 b_per_w = uni_u32_((nblocks + 3u) >> 2);\n"
                        "    const u32 b_start = uni_u32_(wid * b_per_w);\n"
                        "    const u32 b_end   = uni_u32_((b_start + b_per_w < nblocks) ? (b_start + b_per_w) : nblocks);\n"
                    )
                    loop_code = f"""    #pragma clang loop unroll(disable)
    for (u32 i_c = b_start + sb; i_c < b_end; i_c += 4u) {{
        {_decl("c")}
        {_ld("c", "i_c")}
        __builtin_amdgcn_sched_barrier(0);
        {_comp("c", f"bf + (u64)i_c * {blk_elems}u + b_off")}
    }}"""
                else:
                    st_decl = ""
                    loop_code = f"""    #pragma clang loop unroll(disable)
    for (u32 i_c = sb; i_c < nblocks; i_c += 4u) {{
        {_decl("c")}
        {_ld("c", "i_c")}
        __builtin_amdgcn_sched_barrier(0);
        {_comp("c", f"bf + (u64)i_c * {blk_elems}u + b_off")}
    }}"""
            else:
                step_sz = 1 << step_shift
                if is_sk:
                    st_decl = (
                        "    const u32 b_per_w  = uni_u32_((nblocks + 3u) >> 2);\n"
                        "    const u32 b_start  = uni_u32_(wid * b_per_w);\n"
                        "    const u32 b_end    = uni_u32_((b_start + b_per_w < nblocks) ? (b_start + b_per_w) : nblocks);\n"
                        "    const u32 w_blocks = uni_u32_((b_end > b_start) ? (b_end - b_start) : 0u);\n"
                        f"    const u32 w_steps  = uni_u32_(w_blocks >> {step_shift});\n"
                    )
                    ic_e = f"b_start + {lbn}"
                    ns_v = "w_steps"
                    end_v = "b_end"
                else:
                    st_decl = f"    const u32 nsteps  = nblocks >> {step_shift};\n"
                    ic_e = f"{lbn}"
                    ns_v = "nsteps"
                    end_v = "nblocks"
                loop_code = f"""    if ({ns_v} > 0u) {{
        u32 i_c = {ic_e};
        {_decl("c")}
        {_decl("n")}
        {_ld("c", "i_c")}
        #pragma clang loop unroll(disable)
        for (u32 s = 1u; s < {ns_v}; ++s) {{
            u32 i_n = i_c + {step_sz}u;
            {_ld("n", "i_n")}
            __builtin_amdgcn_sched_barrier(0);
            {_comp("c", f"bf + (u64)i_c * {blk_elems}u + b_off")}
            i_c = i_n;
            {_asgn("c", "n")}
        }}
        const u32 i_t = i_c + {step_sz}u;
        const bool has_t = (i_t < {end_v});
        if (has_t) {{
            {_ld("n", "i_t")}
        }}
        __builtin_amdgcn_sched_barrier(0);
        {_comp("c", f"bf + (u64)i_c * {blk_elems}u + b_off")}
        if (has_t) {{
            {_comp("n", f"bf + (u64)i_t * {blk_elems}u + b_off")}
        }}
    }} else {{
        const u32 i_t = {ic_e};
        if (i_t < {end_v}) {{
            {_decl("c")}
            {_ld("c", "i_t")}
            {_comp("c", f"bf + (u64)i_t * {blk_elems}u + b_off")}
        }}
    }}"""
            epi = ("""    if (lane == 0u) { lds_g[wid] = sg; lds_u[wid] = su; }
    BARRIER();
    if (LID_X() == 0u) {
        float tg = (lds_g[0] + lds_g[1]) + (lds_g[2] + lds_g[3]);
        float tu = (lds_u[0] + lds_u[1]) + (lds_u[2] + lds_u[3]);
        *(float *)(c + (u64)row * c_nb0) = (tg * fast_rcpf_(1.0f + fast_expf_(-tg))) * tu;
    }""") if is_sk else "    if (lane == 0u) *(float *)(c + (u64)row * c_nb0) = (sg * fast_rcpf_(1.0f + fast_expf_(-sg))) * su;"
            return f"""{lds_h}    const u32 lane = LID_X() & 31u;
    const u32 wid  = uni_u32_(LID_X() >> 5);
    const u32 row  = uni_u32_({row_e});
    if (row >= n) return;
    const bool is_soa = (uni_u32_(kfd_slc & 2u) != 0u);
    const u32 nblocks = k >> {k_shift};
{st_decl}    const u32 sb     = lane >> 3;
    const u32 g      = lane & 7u;
    const u32 chunk  = g >> 1;
    const u32 half   = g & 1u;
    const u32 b_off  = chunk * 64u + half * 16u;
    const u32 rt = uni_u32_(row >> 4);
    const u32 rl = uni_u32_(row & 15u);
    const u32 sb_stride = uni_u32_(is_soa ? {tile_b}u : {blk_bytes}u);
    const u32 rbytes    = nblocks * sb_stride;
    const u32 h_add     = uni_u32_(is_soa ? ({hdr_off}u + rl * 16u) : 0u);
    const u32 q_add     = (is_soa ? (rl * 128u) : {q_aos_off}u) + chunk * 32u + half * 16u;
{qh_setup}    const u8 * bg_p = is_soa ? (ag + (u64)rt * (u64)rbytes) : (ag + (u64)row * ag_nb1);
    const u8 * bu_p = is_soa ? (au + (u64)rt * (u64)rbytes) : (au + (u64)row * au_nb1);
    __amdgpu_buffer_rsrc_t rg = w12_mvq_buf_rsrc_(bg_p, rbytes);
    __amdgpu_buffer_rsrc_t ru = w12_mvq_buf_rsrc_(bu_p, rbytes);
    const float * bf = (const float *) b;
    float g0 = 0.0f, u0 = 0.0f;
{loop_code}
    float sg = mv_warp_sum_dpp_(g0);
    float su = mv_warp_sum_dpp_(u0);
{epi}"""

        def emit_mvq_dlc_split(name, kparams, body_slc, body_c):
            lds_s, exec_s = _split_lds_and_exec(body_slc)
            _, exec_c = _split_lds_and_exec(body_c)
            prefix = (lds_s + "\n") if lds_s else ""
            full_body = f"""{prefix}    if ((kfd_slc & 1u) != 0u) {{
{exec_s}
    }} else {{
{exec_c}
    }}"""
            return emit_kernel(name, kparams + ["u32 kfd_slc"], full_body, occ_128)

        # 3) k_mvq_swiglu_* removed (q8_0 -> k_mv_sk_swiglu_q8_0; q4_k -> k_mvq_sk_swiglu_q4_k; q5_k/q6_k -> unfused)

        def _mk_sk_sw(is_soa):
            sc = soa_setup_code if is_soa else setup_code
            r_init = (sw_soa_init() if is_soa else
                      f"    const u32 rbytes = nblocks * {blk_bytes}u;\n"
                      f"    __amdgpu_buffer_rsrc_t rg = w12_mvq_buf_rsrc_(ag + (u64)row * ag_nb1, rbytes);\n"
                      f"    __amdgpu_buffer_rsrc_t ru = w12_mvq_buf_rsrc_(au + (u64)row * au_nb1, rbytes);")
            ld = sw_soa_load if is_soa else _sw_aos_load
            return f"""    __attribute__((address_space(3), aligned(16))) static float lds_g[4];
    __attribute__((address_space(3), aligned(16))) static float lds_u[4];
    const u32 lane = LID_X() & 31u;
    const u32 wid  = uni_u32_(LID_X() >> 5);
    const u32 row  = uni_u32_(WG_X());
    if (row >= n) return;
    const u32 nblocks  = k >> {k_shift};
    const u32 b_per_w  = uni_u32_((nblocks + 3u) >> 2);
    const u32 b_start  = uni_u32_(wid * b_per_w);
    const u32 b_end    = uni_u32_((b_start + b_per_w < nblocks) ? (b_start + b_per_w) : nblocks);
    const u32 w_blocks = uni_u32_((b_end > b_start) ? (b_end - b_start) : 0u);
    const u32 w_steps  = uni_u32_(w_blocks >> {step_shift});
{sc}
{r_init}
    const float * bf = (const float *) b;
    float g0 = 0.0f, u0 = 0.0f;
    if (__builtin_expect(uni_u32_(kfd_slc & 1u) != 0u, 1)) {{
{_mvq_pipe_loop(sw_decl, ld, sw_asgn, sw_comp, is_soa, "slc", True, inline_next=False)}
    }} else {{
{_mvq_pipe_loop(sw_decl, ld, sw_asgn, sw_comp, is_soa, "c", True, inline_next=False)}
    }}
    float sg = mv_warp_sum_dpp_(g0);
    float su = mv_warp_sum_dpp_(u0);
    if (lane == 0u) {{ lds_g[wid] = sg; lds_u[wid] = su; }}
    BARRIER();
    if (LID_X() == 0u) {{
        float tg = (lds_g[0] + lds_g[1]) + (lds_g[2] + lds_g[3]);
        float tu = (lds_u[0] + lds_u[1]) + (lds_u[2] + lds_u[3]);
        *(float *)(c + (u64)row * c_nb0) = (tg * fast_rcpf_(1.0f + fast_expf_(-tg))) * tu;
    }}"""

        # 4) Fused FFN Gate+Up+SwiGLU Split-K: keep q4_k only (q5_k/q6_k -> unfused k_mvq_sk_* + k_glu_f32_v4_flat)
        if tname == "q4_k":
            out.append(emit_mvq_dlc_split(
                f"k_mvq_sk_swiglu_{tname}", sw_params,
                _mk_sw_q45("slc", True), _mk_sw_q45("c", True)))

    return out

def emit_w12_14_spec_m2_m8_dense_and_moe_kernels():
    out = []
    occ16_128 = "amdgpu_flat_work_group_size(128, 128), amdgpu_waves_per_eu(1, 16)"
    occ16_64  = "amdgpu_flat_work_group_size(64, 64), amdgpu_waves_per_eu(1, 16)"
    occ8_256  = "amdgpu_flat_work_group_size(256, 256), amdgpu_waves_per_eu(1, 16)"

    # Wave-12 Target-14 local helpers (strictly w12sp_-prefixed; safe Clang 24 SLC=1, DLC=0 buffer loads)
    out.append(r"""
static inline __amdgpu_buffer_rsrc_t w12sp_buf_rsrc_(const void * p, u32 nbytes) {
    return __builtin_amdgcn_make_buffer_rsrc((void *)p, (short)0, (int)nbytes, 0x31004000);
}
static inline u32x4 w12sp_ld_slc_b128_(__amdgpu_buffer_rsrc_t r, u32 off) {
    return (u32x4)__builtin_amdgcn_raw_buffer_load_b128(r, (int)off, 0, 4);
}
static inline u32x2 w12sp_ld_slc_b64_(__amdgpu_buffer_rsrc_t r, u32 off) {
    return (u32x2)__builtin_amdgcn_raw_buffer_load_b64(r, (int)off, 0, 4);
}
static inline u32 w12sp_ld_slc_b32_(__amdgpu_buffer_rsrc_t r, u32 off) {
    return (u32)__builtin_amdgcn_raw_buffer_load_b32(r, (int)off, 0, 4);
}
static inline u16 w12sp_ld_slc_b16_(__amdgpu_buffer_rsrc_t r, u32 off) {
    return (u16)__builtin_amdgcn_raw_buffer_load_b16(r, (int)off, 0, 4);
}
static inline u8 w12sp_ld_slc_b8_(__amdgpu_buffer_rsrc_t r, u32 off) {
    return (u8)__builtin_amdgcn_raw_buffer_load_b8(r, (int)off, 0, 4);
}
static inline u32x4 w12sp_ld_c_b128_(__amdgpu_buffer_rsrc_t r, u32 off) {
    return (u32x4)__builtin_amdgcn_raw_buffer_load_b128(r, (int)off, 0, 0);
}
static inline u32x2 w12sp_ld_c_b64_(__amdgpu_buffer_rsrc_t r, u32 off) {
    return (u32x2)__builtin_amdgcn_raw_buffer_load_b64(r, (int)off, 0, 0);
}
static inline u32 w12sp_ld_c_b32_(__amdgpu_buffer_rsrc_t r, u32 off) {
    return (u32)__builtin_amdgcn_raw_buffer_load_b32(r, (int)off, 0, 0);
}
static inline u16 w12sp_ld_c_b16_(__amdgpu_buffer_rsrc_t r, u32 off) {
    return (u16)__builtin_amdgcn_raw_buffer_load_b16(r, (int)off, 0, 0);
}
static inline u32 w12sp_dpp_even_u32_(u32 v) {
    return (u32)__builtin_amdgcn_mov_dpp((int)v, 0xa0, 0xf, 0xf, 1);
}
static inline u32 w12sp_f32_as_u32_(float f) {
    union { float f; u32 u; } v;
    v.f = f;
    return v.u;
}
static inline void w12sp_ld_glc_f32x8_(const float * p, f32x4 * o0, f32x4 * o1) {
    f32x4 a, b;
    __asm__ volatile(
        "global_load_b128 %0, %2, off glc\n\t"
        "global_load_b128 %1, %3, off glc\n\t"
        "s_waitcnt vmcnt(0)"
        : "=&v"(a), "=&v"(b)
        : "v"((const __attribute__((address_space(1))) f32x4 *)(p)),
          "v"((const __attribute__((address_space(1))) f32x4 *)(p + 4u))
        : "memory");
    *o0 = a;
    *o1 = b;
}
static inline void w12sp_load_pal3_(const u8 * zbuf, u32 * pal_lo, u32 * pal_hi) {
    const u32 * zp = (const u32 *)zbuf;
    *pal_lo = ((zp[0] >> 23) & 0xffu)
            | (((zp[1] >> 23) & 0xffu) << 8)
            | (((zp[2] >> 23) & 0xffu) << 16)
            | (((zp[3] >> 23) & 0xffu) << 24);
    *pal_hi = ((zp[4] >> 23) & 0xffu)
            | (((zp[5] >> 23) & 0xffu) << 8)
            | (((zp[6] >> 23) & 0xffu) << 16);
}
static inline void w12sp_load_pal4_(const u8 * zbuf, u32 * p0, u32 * p1, u32 * p2, u32 * p3) {
    const u32 * zp = (const u32 *)zbuf;
    *p0 = ((zp[0]  >> 23) & 0xffu) | (((zp[1]  >> 23) & 0xffu) << 8)
        | (((zp[2]  >> 23) & 0xffu) << 16) | (((zp[3]  >> 23) & 0xffu) << 24);
    *p1 = ((zp[4]  >> 23) & 0xffu) | (((zp[5]  >> 23) & 0xffu) << 8)
        | (((zp[6]  >> 23) & 0xffu) << 16) | (((zp[7]  >> 23) & 0xffu) << 24);
    *p2 = ((zp[8]  >> 23) & 0xffu) | (((zp[9]  >> 23) & 0xffu) << 8)
        | (((zp[10] >> 23) & 0xffu) << 16) | (((zp[11] >> 23) & 0xffu) << 24);
    *p3 = ((zp[12] >> 23) & 0xffu) | (((zp[13] >> 23) & 0xffu) << 8)
        | (((zp[14] >> 23) & 0xffu) << 16);
}
static inline __attribute__((always_inline)) u32 w12sp_bfi_exp_(u32 exp_sh, u32 sm_perm) {
    u32 r, m = 0x7f800000u;
    __asm__("v_bfi_b32 %0, %1, %2, %3" : "=v"(r) : "s"(m), "v"(exp_sh), "v"(sm_perm));
    return r;
}
static inline __attribute__((always_inline)) void w12sp_reconstruct8_(u32x2 sm, u32 ep03, u32 ep47, f32x4 * wa, f32x4 * wb) {
    u32 s0 = sm[0], s1 = sm[1];
    u32 f0 = w12sp_bfi_exp_(ep03 << 23, __builtin_amdgcn_perm(0u, s0, 0x00000c0cu));
    u32 f1 = w12sp_bfi_exp_(ep03 << 15, __builtin_amdgcn_perm(0u, s0, 0x01010c0cu));
    u32 f2 = w12sp_bfi_exp_(ep03 <<  7, __builtin_amdgcn_perm(0u, s0, 0x02020c0cu));
    u32 f3 = w12sp_bfi_exp_(ep03 >>  1, __builtin_amdgcn_perm(0u, s0, 0x03030c0cu));
    u32 f4 = w12sp_bfi_exp_(ep47 << 23, __builtin_amdgcn_perm(0u, s1, 0x00000c0cu));
    u32 f5 = w12sp_bfi_exp_(ep47 << 15, __builtin_amdgcn_perm(0u, s1, 0x01010c0cu));
    u32 f6 = w12sp_bfi_exp_(ep47 <<  7, __builtin_amdgcn_perm(0u, s1, 0x02020c0cu));
    u32 f7 = w12sp_bfi_exp_(ep47 >>  1, __builtin_amdgcn_perm(0u, s1, 0x03030c0cu));
    *wa = (f32x4){ u32_as_f32_(f0), u32_as_f32_(f1), u32_as_f32_(f2), u32_as_f32_(f3) };
    *wb = (f32x4){ u32_as_f32_(f4), u32_as_f32_(f5), u32_as_f32_(f6), u32_as_f32_(f7) };
}
static inline __attribute__((always_inline)) void w12sp_u8x4_f32_(u32 u, float df, float n128,
                                                                   float * f0, float * f1, float * f2, float * f3) {
    float c0, c1, c2, c3;
    __asm__("v_cvt_f32_ubyte0 %0, %1" : "=v"(c0) : "v"(u));
    __asm__("v_cvt_f32_ubyte1 %0, %1" : "=v"(c1) : "v"(u));
    __asm__("v_cvt_f32_ubyte2 %0, %1" : "=v"(c2) : "v"(u));
    __asm__("v_cvt_f32_ubyte3 %0, %1" : "=v"(c3) : "v"(u));
    *f0 = c0 * df + n128;
    *f1 = c1 * df + n128;
    *f2 = c2 * df + n128;
    *f3 = c3 * df + n128;
}
static inline void w12sp_zip3_unpack8_(
    u32x2 sm, u32 ex_raw, u32 pal_lo, u32 pal_hi,
    u32 w_lo, u32 w_hi, u32 b_sh,
    u32 n_esc, u32 esc_b, const u8 * esc_tile,
    f32x4 * wa, f32x4 * wb)
{
    u32 lo = (u32)__builtin_amdgcn_ds_bpermute((int)w_lo, (int)ex_raw);
    u32 hi = (u32)__builtin_amdgcn_ds_bpermute((int)w_hi, (int)ex_raw);
    u32 ex24 = __builtin_amdgcn_alignbit(hi, lo, b_sh);
    u32 t0_ = (ex24 & 0x0000003fu) | ((ex24 & 0x00000fc0u) << 10);
    u32 sel0 = (t0_ & 0x00070007u) | ((t0_ & 0x00380038u) << 5);
    u32 ex_h = ex24 >> 12;
    u32 t1_ = (ex_h & 0x0000003fu) | ((ex_h & 0x00000fc0u) << 10);
    u32 sel1 = (t1_ & 0x00070007u) | ((t1_ & 0x00380038u) << 5);
    u32 ep03 = __builtin_amdgcn_perm(pal_hi, pal_lo, sel0);
    u32 ep47 = __builtin_amdgcn_perm(pal_hi, pal_lo, sel1);
    if (__builtin_expect(n_esc != 0u, 0)) {
        u32 is7 = ex24 & (ex24 >> 1) & (ex24 >> 2) & 0x00249249u;
        if (__builtin_expect(n_esc <= 32u, 1)) {
            u32 cur = 0u, m;
            #define W12SP_ESC32_(BIT_, EP_, MSK_, SH_) do { \
                m = (u32)__builtin_amdgcn_ballot_w32((is7 & (BIT_)) != 0u); \
                if (m) { \
                    u32 r_ = (u32)__builtin_amdgcn_ds_bpermute((int)((__builtin_amdgcn_mbcnt_lo(m, cur) & 31u) * 4u), (int)esc_b); \
                    if (is7 & (BIT_)) (EP_) = ((EP_) & (MSK_)) | ((r_ & 0xffu) << (SH_)); \
                    cur += (u32)__builtin_popcount(m); \
                } \
            } while (0)
            W12SP_ESC32_(0x000001u, ep03, 0xffffff00u, 0u);
            W12SP_ESC32_(0x000008u, ep03, 0xffff00ffu, 8u);
            W12SP_ESC32_(0x000040u, ep03, 0xff00ffffu, 16u);
            W12SP_ESC32_(0x000200u, ep03, 0x00ffffffu, 24u);
            W12SP_ESC32_(0x001000u, ep47, 0xffffff00u, 0u);
            W12SP_ESC32_(0x008000u, ep47, 0xffff00ffu, 8u);
            W12SP_ESC32_(0x040000u, ep47, 0xff00ffffu, 16u);
            W12SP_ESC32_(0x200000u, ep47, 0x00ffffffu, 24u);
            #undef W12SP_ESC32_
        } else {
            u32 cur = 0u, m;
            #define W12SP_ESCG_(BIT_, EP_, MSK_, SH_) do { \
                m = (u32)__builtin_amdgcn_ballot_w32((is7 & (BIT_)) != 0u); \
                if (m) { \
                    if (is7 & (BIT_)) { \
                        u32 r_ = (u32)esc_tile[__builtin_amdgcn_mbcnt_lo(m, cur)]; \
                        (EP_) = ((EP_) & (MSK_)) | (r_ << (SH_)); \
                    } \
                    cur += (u32)__builtin_popcount(m); \
                } \
            } while (0)
            W12SP_ESCG_(0x000001u, ep03, 0xffffff00u, 0u);
            W12SP_ESCG_(0x000008u, ep03, 0xffff00ffu, 8u);
            W12SP_ESCG_(0x000040u, ep03, 0xff00ffffu, 16u);
            W12SP_ESCG_(0x000200u, ep03, 0x00ffffffu, 24u);
            W12SP_ESCG_(0x001000u, ep47, 0xffffff00u, 0u);
            W12SP_ESCG_(0x008000u, ep47, 0xffff00ffu, 8u);
            W12SP_ESCG_(0x040000u, ep47, 0xff00ffffu, 16u);
            W12SP_ESCG_(0x200000u, ep47, 0x00ffffffu, 24u);
            #undef W12SP_ESCG_
        }
    }
    w12sp_reconstruct8_(sm, ep03, ep47, wa, wb);
}
static inline void w12sp_zip4_unpack8_(
    u32x2 sm, u32 ex, u32 p0, u32 p1, u32 p2, u32 p3,
    f32x4 * wa, f32x4 * wb)
{
    u32 s0 = (ex & 0x000fu) | ((ex & 0x00f0u) << 4) | ((ex & 0x0f00u) << 8) | ((ex & 0xf000u) << 12);
    u32 idx0 = s0 & 0x07070707u;
    u32 lo0  = __builtin_amdgcn_perm(p1, p0, idx0);
    u32 hi0  = __builtin_amdgcn_perm(p3, p2, idx0);
    u32 m0   = ((s0 >> 3) & 0x01010101u) * 0xffu;
    u32 ep03 = (lo0 & ~m0) | (hi0 & m0);
    u32 exh  = ex >> 16;
    u32 s1 = (exh & 0x000fu) | ((exh & 0x00f0u) << 4) | ((exh & 0x0f00u) << 8) | ((exh & 0xf000u) << 12);
    u32 idx1 = s1 & 0x07070707u;
    u32 lo1  = __builtin_amdgcn_perm(p1, p0, idx1);
    u32 hi1  = __builtin_amdgcn_perm(p3, p2, idx1);
    u32 m1   = ((s1 >> 3) & 0x01010101u) * 0xffu;
    u32 ep47 = (lo1 & ~m1) | (hi1 & m1);
    w12sp_reconstruct8_(sm, ep03, ep47, wa, wb);
}
""")

    # -------------------------------------------------------------------------
    # Shared codegen builders
    # -------------------------------------------------------------------------
    def bp_decls(mmax, base_expr="b_b", nb1_expr="b_nb1"):
        lines = [
            f"    const u32 m_off_p = uni_u32_(WG_Y() * 4u);",
            f"    const u32 m_rem_p = uni_u32_((m > m_off_p) ? (m - m_off_p) : 0u);",
            f"    const u8 * b_m = ({base_expr}) + (u64)uni_u32_(m_off_p < m ? m_off_p : 0u) * {nb1_expr};",
            f"    const float * bp0 = (const float *)b_m;",
        ]
        for t in range(1, mmax):
            lines.append(f"    const float * bp{t} = (const float *)(b_m + (u64)(m_rem_p > {t}u ? {t}u : 0u) * {nb1_expr});")
        lines.append("    " + " ".join(f"float acc{t} = 0.0f;" for t in range(mmax)))
        return "\n".join(lines)

    def lds_dot8_all(mmax, lds_expr):
        return "\n".join(
            f"        {{ f32x4 ba_ = {lds_expr}[{t}][lane], bb_ = {lds_expr}[{t}][32u + lane]; "
            f"acc{t} += wa_[0]*ba_[0] + wa_[1]*ba_[1] + wa_[2]*ba_[2] + wa_[3]*ba_[3] "
            f"+ wb_[0]*bb_[0] + wb_[1]*bb_[1] + wb_[2]*bb_[2] + wb_[3]*bb_[3]; }}"
            for t in range(mmax)
        )

    def glb_dot8_all(mmax, koff_expr):
        return "\n".join(
            f"        {{ f32x4 ba_ = *(const f32x4 *)(bp{t} + ({koff_expr})), bb_ = *(const f32x4 *)(bp{t} + ({koff_expr}) + 4u); "
            f"acc{t} += wa_[0]*ba_[0] + wa_[1]*ba_[1] + wa_[2]*ba_[2] + wa_[3]*ba_[3] "
            f"+ wb_[0]*bb_[0] + wb_[1]*bb_[1] + wb_[2]*bb_[2] + wb_[3]*bb_[3]; }}"
            for t in range(mmax)
        )

    def coop_ld_b256_r4_decls(mmax):
        if mmax == 4:
            return "    const f32x4 * my_bv0 = (const f32x4 *)(b_m + (u64)(wid < m_rem_p ? wid : 0u) * b_nb1);"
        return (
            "    const f32x4 * my_bv0 = (const f32x4 *)(b_b + (u64)(wid < m ? wid : 0u) * b_nb1);\n"
            "    const f32x4 * my_bv1 = (const f32x4 *)(b_b + (u64)((wid + 4u) < m ? (wid + 4u) : 0u) * b_nb1);"
        )

    def coop_ld_b256_r4_issue(mmax, step_expr, pfx):
        if mmax == 4:
            return (
                f"        f32x4 {pfx}a0 = my_bv0[({step_expr}) * 64u + lane];\n"
                f"        f32x4 {pfx}a1 = my_bv0[({step_expr}) * 64u + 32u + lane];"
            )
        return (
            f"        f32x4 {pfx}a0 = my_bv0[({step_expr}) * 64u + lane];\n"
            f"        f32x4 {pfx}a1 = my_bv0[({step_expr}) * 64u + 32u + lane];\n"
            f"        f32x4 {pfx}b0 = my_bv1[({step_expr}) * 64u + lane];\n"
            f"        f32x4 {pfx}b1 = my_bv1[({step_expr}) * 64u + 32u + lane];"
        )

    def coop_ld_b256_r4_store(mmax, buf_expr, pfx):
        if mmax == 4:
            return (
                f"        lds_b[{buf_expr}][wid][widx]       = {pfx}a0;\n"
                f"        lds_b[{buf_expr}][wid][widx + 16u] = {pfx}a1;"
            )
        return (
            f"        lds_b[{buf_expr}][wid][widx]           = {pfx}a0;\n"
            f"        lds_b[{buf_expr}][wid][widx + 16u]     = {pfx}a1;\n"
            f"        lds_b[{buf_expr}][wid + 4u][widx]      = {pfx}b0;\n"
            f"        lds_b[{buf_expr}][wid + 4u][widx + 16u] = {pfx}b1;"
        )

    def coop_ld_b256_sk2r2_store(mmax, step_expr, buf_expr):
        # r_loc (0 or 1) splits tokens in half; sub_w (0 or 1) selects buf_expr (0=even, 1=odd)
        lines = []
        half_m = mmax // 2
        for j in range(half_m):
            lines.append(
                f"        {{ u32 tk_ = r_loc * {half_m}u + {j}u; u32 gtk_ = m_off + tk_; "
                f"const f32x4 * bv_ = (const f32x4 *)(b_b + (u64)(gtk_ < m ? gtk_ : 0u) * b_nb1); "
                f"f32x4 v0_ = bv_[({step_expr}) * 64u + lane]; f32x4 v1_ = bv_[({step_expr}) * 64u + 32u + lane]; "
                f"lds.b[{buf_expr}][tk_][widx] = v0_; lds.b[{buf_expr}][tk_][widx + 16u] = v1_; }}"
            )
        return "\n".join(lines)

    def epi_r4_guarded(mmax):
        lines = ["    if (row_ok) {"]
        for t in range(mmax):
            lines.append(f"        acc{t} = mv_warp_sum_dpp_(acc{t});")
        lines.append("        if (lane == 0u) {")
        lines.append("            const u32 m_off = uni_u32_(WG_Y() * 4u);")
        lines.append("            u8 * crow = c_b + (u64)row * c_nb0;")
        for t in range(mmax):
            lines.append(
                f"            if (m_off + {t}u < m) *(float *)(crow + (u64)(m_off + {t}u) * c_nb1) = "
                f"add_p ? (acc{t} + add_p[(u64)row + (u64)(m_off + {t}u) * add_stride_m]) : acc{t};"
            )
        lines.append("        }")
        lines.append("    }")
        return "\n".join(lines)

    def epi_sk2r2(mmax):
        lines = ["    if (row_ok) {"]
        for t in range(mmax):
            lines.append(f"        acc{t} = mv_warp_sum_dpp_(acc{t});")
        lines.append("    }")
        lines.append("    BARRIER();")
        lines.append("    if (row_ok && lane == 0u) {")
        for t in range(mmax):
            lines.append(f"        lds.red[wid * {mmax}u + {t}u] = acc{t};")
        lines.append("    }")
        lines.append("    BARRIER();")
        lines.append("    const u32 m_off_e = uni_u32_(WG_Y() * 4u);")
        lines.append(f"    if (row_ok && sub_w == 0u && lane < {mmax}u && (m_off_e + lane) < m) {{")
        lines.append("        u32 t_ = m_off_e + lane;")
        lines.append(f"        float res = lds.red[(r_loc * 2u) * {mmax}u + lane] + lds.red[(r_loc * 2u + 1u) * {mmax}u + lane];")
        lines.append("        *(float *)(c_b + (u64)row * c_nb0 + (u64)t_ * c_nb1) = "
                     "add_p ? (res + add_p[(u64)row + (u64)t_ * add_stride_m]) : res;")
        lines.append("    }")
        return "\n".join(lines)

    def epi_sk4(mmax, lds_nm="lds_r"):
        lines = [f"    acc{t} = mv_warp_sum_dpp_(acc{t});" for t in range(mmax)]
        lines.append("    if (lane == 0u) {")
        for t in range(mmax):
            lines.append(f"        {lds_nm}[wid * {mmax}u + {t}u] = acc{t};")
        lines.append("    }")
        lines.append("    BARRIER();")
        lines.append("    const u32 m_off = uni_u32_(WG_Y() * 4u);")
        lines.append(f"    if (LID_X() < {mmax}u && (m_off + LID_X()) < m) {{")
        lines.append("        u32 lt = LID_X();")
        lines.append("        u32 t  = m_off + lt;")
        lines.append(f"        float res = ({lds_nm}[lt] + {lds_nm}[{mmax}u + lt]) + ({lds_nm}[{2*mmax}u + lt] + {lds_nm}[{3*mmax}u + lt]);")
        lines.append("        *(float *)(c_b + (u64)row * c_nb0 + (u64)t * c_nb1) = "
                     "add_p ? (res + add_p[(u64)row + (u64)t * add_stride_m]) : res;")
        lines.append("    }")
        return "\n".join(lines)

    # =========================================================================
    # FAMILY 1: Dense M=2..8 ZipBF16-3 Contiguous-Row (fmt=3) — 24.0% of pp4!
    # =========================================================================
    z3c_mm_params = [
        "const u8 * zbuf", "const u8 * b", "u8 * c", "const float * add_p",
        "u32 n", "u32 m", "u32 k",
        "u64 row_off_byte", "u32 rel_pad",
        "u64 b_nb1", "u64 c_nb0", "u64 c_nb1", "u32 add_stride_m"
    ]
    for mmax in (4,):
        # 1A) r4: Double-buffered bank-free lds_b[2][mmax][64] (8 KiB), s_rot_wg, v_perm_b32, overlapped rl_v
        body_z3c_r4 = f"""    __attribute__((address_space(3), aligned(16))) static f32x4 lds_b[2][{mmax}][64];
    const u32 lane = LID_X() & 31u;
    const u32 wid  = uni_u32_(LID_X() >> 5);
    const u32 row  = uni_u32_(WG_X() * 4u + wid);
    const bool row_ok = (row < n);
    const u32 m_off_p = uni_u32_(WG_Y() * 4u);
    const u32 m_rem_p = uni_u32_((m > m_off_p) ? (m - m_off_p) : 0u);
    const u8 * b_b = b;
    const u8 * b_m = b_b + (u64)uni_u32_(m_off_p < m ? m_off_p : 0u) * b_nb1;
    u8 * c_b = c;
    const u32 nsteps = k >> 8;
    if (nsteps == 0u) return;
    const u32 s_rot = (nsteps >= 8u) ? ((WG_X() * 3u) & 7u) : 0u;
    const u32 widx  = ((lane & 1u) * 32u) + (lane >> 1);
    u32 pal_lo, pal_hi;
    w12sp_load_pal3_(zbuf, &pal_lo, &pal_hi);
    const u32 w_lo  = ((lane * 3u) >> 2) * 4u;
    const u32 w_hi  = (w_lo < 92u) ? (w_lo + 4u) : 92u;
    const u32 b_sh  = ((lane * 3u) & 3u) * 8u;
    const u32 sm_off = lane * 8u;
    const u32 ex_off = (lane < 24u) ? (256u + lane * 4u) : 256u;
    const u32 rel_base = nsteps * 352u;
    const u32 esc_base = rel_base + rel_pad;
{coop_ld_b256_r4_decls(mmax)}
    {" ".join(f"float acc{t} = 0.0f;" for t in range(mmax))}
    const u8 * row_ptr = zbuf;
    if (row_ok) {{
        __amdgpu_buffer_rsrc_t r_ro = w12sp_buf_rsrc_(zbuf + row_off_byte + (u64)row * 4u, 4u);
        const u32 roff32 = uni_u32_(w12sp_ld_slc_b32_(r_ro, 0u));
        row_ptr = zbuf + ((u64)roff32 << 5);
    }}
    __amdgpu_buffer_rsrc_t r_row = w12sp_buf_rsrc_(row_ptr, row_ok ? 0x7fffffffu : 0u);
    const u8 * esc_row = row_ptr + esc_base;
    u32 s_c = s_rot; if (s_c >= nsteps) s_c -= nsteps;
    const __attribute__((address_space(1))) u32 * rel_p32 = (const __attribute__((address_space(1))) u32 *)(row_ptr + rel_base);
    u32 rl_v = (row_ok && nsteps <= 31u && lane <= nsteps) ? (u32)w12sp_ld_slc_b16_(r_row, rel_base + lane * 2u) : 0u;
    u32 ex_c = 0u;
    u32x2 sm_c = {{0u, 0u}};
    if (row_ok) {{
        u32 toff_c = s_c * 352u;
        sm_c = w12sp_ld_slc_b64_(r_row, toff_c + sm_off);
        ex_c = w12sp_ld_slc_b32_(r_row, toff_c + ex_off);
    }}
    {{
{coop_ld_b256_r4_issue(mmax, "s_c", "p0_")}
{coop_ld_b256_r4_store(mmax, "0u", "p0_")}
    }}
    u32 e0_c = 0u, ne_c = 0u, eb_c = 0u;
    if (row_ok) {{
        e0_c = zip_rel_u16_(rl_v, rel_p32, nsteps, s_c);
        ne_c = zip_rel_u16_(rl_v, rel_p32, nsteps, s_c + 1u) - e0_c;
        eb_c = ne_c ? (u32)w12sp_ld_slc_b8_(r_row, esc_base + ((lane < ne_c) ? (e0_c + lane) : e0_c)) : 0u;
    }}
    BARRIER();
    #pragma clang loop unroll(disable)
    for (u32 s = 0u; s < nsteps; ++s) {{
        const u32 cur = s & 1u, nxt = cur ^ 1u;
        const bool has_n = (s + 1u < nsteps);
        u32 s_n = 0u, e0_n = 0u, ne_n = 0u, eb_n = 0u, ex_n = 0u;
        u32x2 sm_n = {{0u, 0u}};
        f32x4 na0 = {{0,0,0,0}}, na1 = {{0,0,0,0}};
        {"f32x4 nb0 = {0,0,0,0}, nb1 = {0,0,0,0};" if mmax == 8 else ""}
        if (has_n) {{
            s_n = s + 1u + s_rot; if (s_n >= nsteps) s_n -= nsteps;
            if (row_ok) {{
                u32 toff_n = s_n * 352u;
                e0_n = zip_rel_u16_(rl_v, rel_p32, nsteps, s_n);
                ne_n = zip_rel_u16_(rl_v, rel_p32, nsteps, s_n + 1u) - e0_n;
                sm_n = w12sp_ld_slc_b64_(r_row, toff_n + sm_off);
                ex_n = w12sp_ld_slc_b32_(r_row, toff_n + ex_off);
                eb_n = ne_n ? (u32)w12sp_ld_slc_b8_(r_row, esc_base + ((lane < ne_n) ? (e0_n + lane) : e0_n)) : 0u;
            }}
            na0 = my_bv0[s_n * 64u + lane];
            na1 = my_bv0[s_n * 64u + 32u + lane];
            {"nb0 = my_bv1[s_n * 64u + lane]; nb1 = my_bv1[s_n * 64u + 32u + lane];" if mmax == 8 else ""}
        }}
        if (row_ok) {{
            f32x4 wa_, wb_;
            w12sp_zip3_unpack8_(sm_c, ex_c, pal_lo, pal_hi, w_lo, w_hi, b_sh, ne_c, eb_c, esc_row + e0_c, &wa_, &wb_);
{lds_dot8_all(mmax, "lds_b[cur]")}
        }}
        if (has_n) {{
            lds_b[nxt][wid][widx]       = na0;
            lds_b[nxt][wid][widx + 16u] = na1;
            {"lds_b[nxt][wid + 4u][widx] = nb0; lds_b[nxt][wid + 4u][widx + 16u] = nb1;" if mmax == 8 else ""}
            BARRIER();
            sm_c = sm_n; ex_c = ex_n; e0_c = e0_n; ne_c = ne_n; eb_c = eb_n; s_c = s_n;
        }}
    }}
{epi_r4_guarded(mmax)}
"""
        # k_sp_mm_r4_zip3c_bf16_m4_slc removed (routed to k_mall_mm_r2_zip3c_bf16_m4)

        # 1B) sk2r2 removed (routed to r4 / sk4)

        # 1C) sk4: 1 row x 4 split-K warps/WG (for n < 1024, v_perm_b32 + overlapped rl_v)
        body_z3c_sk = f"""    __attribute__((address_space(3), aligned(16))) static float lds_r[{4 * mmax}];
    const u32 lane = LID_X() & 31u;
    const u32 wid  = uni_u32_(LID_X() >> 5);
    const u32 row  = uni_u32_(WG_X());
    if (row >= n) return;
    const u8 * b_b = b;
    u8 * c_b = c;
{bp_decls(mmax)}
    u32 pal_lo, pal_hi;
    w12sp_load_pal3_(zbuf, &pal_lo, &pal_hi);
    const u32 w_lo  = ((lane * 3u) >> 2) * 4u;
    const u32 w_hi  = (w_lo < 92u) ? (w_lo + 4u) : 92u;
    const u32 b_sh  = ((lane * 3u) & 3u) * 8u;
    const u32 nsteps = k >> 8;
    const u32 s_rot = (nsteps >= 8u) ? ((row * 3u) & 7u) : 0u;
    const u32 sm_off = lane * 8u;
    const u32 ex_off = (lane < 24u) ? (256u + lane * 4u) : 256u;
    __amdgpu_buffer_rsrc_t r_ro = w12sp_buf_rsrc_(zbuf + row_off_byte + (u64)row * 4u, 4u);
    const u32 roff32 = uni_u32_(w12sp_ld_slc_b32_(r_ro, 0u));
    const u8 * row_ptr = zbuf + ((u64)roff32 << 5);
    __amdgpu_buffer_rsrc_t r_row = w12sp_buf_rsrc_(row_ptr, 0x7fffffffu);
    const u32 rel_base = nsteps * 352u;
    const u32 esc_base = rel_base + rel_pad;
    const u8 * esc_row = row_ptr + esc_base;
    if (wid < nsteps) {{
        const __attribute__((address_space(1))) u32 * rel_p32 = (const __attribute__((address_space(1))) u32 *)(row_ptr + rel_base);
        u32 rl_v = (nsteps <= 31u && lane <= nsteps) ? (u32)w12sp_ld_slc_b16_(r_row, rel_base + lane * 2u) : 0u;
        u32 s_c = wid + s_rot; if (s_c >= nsteps) s_c -= nsteps;
        u32 toff_c = s_c * 352u;
        u32x2 sm_c = w12sp_ld_slc_b64_(r_row, toff_c + sm_off);
        u32   ex_c = w12sp_ld_slc_b32_(r_row, toff_c + ex_off);
        u32   e0_c = zip_rel_u16_(rl_v, rel_p32, nsteps, s_c);
        u32   ne_c = zip_rel_u16_(rl_v, rel_p32, nsteps, s_c + 1u) - e0_c;
        u32   eb_c = ne_c ? (u32)w12sp_ld_slc_b8_(r_row, esc_base + ((lane < ne_c) ? (e0_c + lane) : e0_c)) : 0u;
        #pragma clang loop unroll(disable)
        for (u32 s_next = wid + 4u; ; s_next += 4u) {{
            bool has_n = (s_next < nsteps);
            u32 s_n = 0u, e0_n = 0u, ne_n = 0u, eb_n = 0u, ex_n = 0u;
            u32x2 sm_n = {{0u, 0u}};
            if (has_n) {{
                s_n = s_next + s_rot; if (s_n >= nsteps) s_n -= nsteps;
                u32 toff_n = s_n * 352u;
                e0_n = zip_rel_u16_(rl_v, rel_p32, nsteps, s_n);
                ne_n = zip_rel_u16_(rl_v, rel_p32, nsteps, s_n + 1u) - e0_n;
                sm_n = w12sp_ld_slc_b64_(r_row, toff_n + sm_off);
                ex_n = w12sp_ld_slc_b32_(r_row, toff_n + ex_off);
                eb_n = ne_n ? (u32)w12sp_ld_slc_b8_(r_row, esc_base + ((lane < ne_n) ? (e0_n + lane) : e0_n)) : 0u;
            }}
            f32x4 wa_, wb_;
            w12sp_zip3_unpack8_(sm_c, ex_c, pal_lo, pal_hi, w_lo, w_hi, b_sh, ne_c, eb_c, esc_row + e0_c, &wa_, &wb_);
            u32 kb_ = (s_c * 32u + lane) * 8u;
{glb_dot8_all(mmax, "kb_")}
            if (!has_n) break;
            sm_c = sm_n; ex_c = ex_n; e0_c = e0_n; ne_c = ne_n; eb_c = eb_n; s_c = s_n;
        }}
    }}
{epi_sk4(mmax)}
"""
        # k_sp_mm_sk_zip3c_bf16_m4_slc removed (routed to k_mall_mm_r2_zip3c_bf16_m4)

    # =========================================================================
    # Legacy fmt=1/fmt=2 speculative MM kernels (10 kernels) removed; superseded by zip3c (fmt=3)

    # FAMILY 3: Dense M=2..8 Raw BF16/F16/Q8_0 (LDS b-cached r4) + Small-N sk8
    # =========================================================================
    mm_params = [
        "const u8 * a", "const u8 * b", "u8 * c", "const float * add_p",
        "u32 n", "u32 m", "u32 k", "u32 batch2", "u32 r2", "u32 r3",
        "u64 a_nb1", "u64 a_nb2", "u64 a_nb3",
        "u64 b_nb1", "u64 b_nb2", "u64 b_nb3",
        "u64 c_nb0", "u64 c_nb1", "u64 c_nb2", "u64 c_nb3",
        "u32 add_stride_m"
    ]
    batch_setup = r"""    const u32 bz = uni_u32_(WG_Z());
    u32 ib2 = 0u, ib3 = 0u, ia2 = 0u, ia3 = 0u;
    if (bz != 0u) {
        ib2 = uni_u32_(bz % batch2);
        ib3 = uni_u32_(bz / batch2);
        ia2 = uni_u32_(ib2 / r2);
        ia3 = uni_u32_(ib3 / r3);
    }
    const u8 * b_b = b + (u64)ib2 * b_nb2 + (u64)ib3 * b_nb3;
    u8 * c_b       = c + (u64)ib2 * c_nb2 + (u64)ib3 * c_nb3;"""

    for mmax in (4,):
        tail_fma1 = "\n".join(f"            acc{t} += fv_ * bp{t}[kk];" for t in range(mmax))
        # 3A) Unified Raw BF16 / F16 r4 (runtime is_bf16 flag) with double-buffered bank-free lds_b + s_rot_wg
        def _mk_fp_r4_inner(cvt):
            return f"""    const u32 lane = LID_X() & 31u;
    const u32 wid  = uni_u32_(LID_X() >> 5);
    const u32 row  = uni_u32_(WG_X() * 4u + wid);
    const bool row_ok = (row < n);
{batch_setup}
    const u8 * arow = a + (u64)ia2 * a_nb2 + (u64)ia3 * a_nb3 + (u64)(row_ok ? row : 0u) * a_nb1;
{bp_decls(mmax)}
{coop_ld_b256_r4_decls(mmax)}
    const u32 nsteps = k >> 8;
    const u32 s_rot  = (nsteps >= 8u) ? ((WG_X() * 3u) & 7u) : 0u;
    const u32 widx   = ((lane & 1u) * 32u) + (lane >> 1);
    __amdgpu_buffer_rsrc_t r_a = w12sp_buf_rsrc_(arow, row_ok ? (k * 2u) : 0u);
    if (nsteps > 0u) {{
        u32 s_c = s_rot; if (s_c >= nsteps) s_c -= nsteps;
        u32x4 w_c = row_ok ? w12sp_ld_slc_b128_(r_a, (s_c * 32u + lane) * 16u) : (u32x4){{0,0,0,0}};
        {{
{coop_ld_b256_r4_issue(mmax, "s_c", "p0_")}
{coop_ld_b256_r4_store(mmax, "0u", "p0_")}
        }}
        BARRIER();
        #pragma clang loop unroll(disable)
        for (u32 s = 0u; s < nsteps; ++s) {{
            const u32 cur = s & 1u, nxt = cur ^ 1u;
            const bool has_n = (s + 1u < nsteps);
            u32 s_n = 0u;
            u32x4 w_n = {{0,0,0,0}};
            f32x4 na0 = {{0,0,0,0}}, na1 = {{0,0,0,0}};
            if (has_n) {{
                s_n = s + 1u + s_rot; if (s_n >= nsteps) s_n -= nsteps;
                if (row_ok) w_n = w12sp_ld_slc_b128_(r_a, (s_n * 32u + lane) * 16u);
                na0 = my_bv0[s_n * 64u + lane];
                na1 = my_bv0[s_n * 64u + 32u + lane];
            }}
            if (row_ok) {{
                f32x4 wa_ = {{ {cvt}((u16)w_c[0]), {cvt}((u16)(w_c[0] >> 16)), {cvt}((u16)w_c[1]), {cvt}((u16)(w_c[1] >> 16)) }};
                f32x4 wb_ = {{ {cvt}((u16)w_c[2]), {cvt}((u16)(w_c[2] >> 16)), {cvt}((u16)w_c[3]), {cvt}((u16)(w_c[3] >> 16)) }};
{lds_dot8_all(mmax, "lds_b[cur]")}
            }}
            if (has_n) {{
                lds_b[nxt][wid][widx]       = na0;
                lds_b[nxt][wid][widx + 16u] = na1;
                BARRIER();
                w_c = w_n;
            }}
        }}
    }}
    if (row_ok) {{
        for (u32 kk = (nsteps << 8) + lane; kk < k; kk += 32u) {{
            float fv_ = {cvt}(w12sp_ld_slc_b16_(r_a, kk * 2u));
{tail_fma1}
        }}
    }}
{epi_r4_guarded(mmax)}"""
        body_fp_r4 = f"""    __attribute__((address_space(3), aligned(16))) static f32x4 lds_b[2][{mmax}][64];
    if (uni_u32_(is_bf16) != 0u) {{
{_mk_fp_r4_inner("bf16_to_f32")}
    }} else {{
{_mk_fp_r4_inner("fp16_to_f32")}
    }}
"""
        # k_sp_mm_r4_fp16_m4_slc removed (routed to wmma_64 / mm_generic)

        # 3B) Raw Q8_0 r4 with XOR-swizzled bank-free lds_b (16 KiB) + b128-before-half-lane-b16!
        #     m <= 4: double-buffered lds_b[2][4][128] (16 KiB, 100% untouched);
        #     m >  4: 1-pass 8-token lds_b[8][128] (same 16 KiB LDS, gy=(m+7)/8, reads A once per 8 tokens!).
        q8_lds_fma4 = "\n".join(
            f"                    {{ f32x4 bt_ = lds_b[cur * 4u + {t}u][w_ * 32u + (lane ^ (w_ * 2u))]; "
            f"acc{t} += f0_*bt_[0] + f1_*bt_[1] + f2_*bt_[2] + f3_*bt_[3]; }}"
            for t in range(4)
        )
        q8_lds_fma8 = "\n".join(
            f"                    {{ f32x4 bt_ = lds_b[{t}u][w_ * 32u + (lane ^ (w_ * 2u))]; "
            f"acc{t} += f0_*bt_[0] + f1_*bt_[1] + f2_*bt_[2] + f3_*bt_[3]; }}"
            + ("\n                    __builtin_amdgcn_sched_barrier(0);" if t == 3 else "")
            for t in range(8)
        )
        q8_tail_fma4 = "\n".join(
            f"                {{ f32x4 bt_ = *(const f32x4 *)(bp{t} + kb_ + w_ * 4u); "
            f"acc{t} += f0_*bt_[0] + f1_*bt_[1] + f2_*bt_[2] + f3_*bt_[3]; }}"
            for t in range(4)
        )
        q8_tail_fma = q8_tail_fma4
        q8_tail_fma8 = "\n".join(
            f"                {{ f32x4 bt_ = *(const f32x4 *)(bp{t} + kb_ + w_ * 4u); "
            f"acc{t} += f0_*bt_[0] + f1_*bt_[1] + f2_*bt_[2] + f3_*bt_[3]; }}"
            + ("\n                __builtin_amdgcn_sched_barrier(0);" if t in (3, 7) else "")
            for t in range(8)
        )
        body_q8_r4 = f"""    __attribute__((address_space(3), aligned(16))) static f32x4 lds_b[8][128];
    const u32 lane = LID_X() & 31u;
    const u32 wid  = uni_u32_(LID_X() >> 5);
    const u32 row  = uni_u32_(WG_X() * 4u + wid);
    const bool row_ok = (row < n);
{batch_setup}
    const u8 * arow = a + (u64)ia2 * a_nb2 + (u64)ia3 * a_nb3 + (u64)(row_ok ? row : 0u) * a_nb1;
    const u32 bi_l = lane >> 1;
    const u32 g2   = lane & 1u;
    const u32 q_add = 2u + g2 * 16u;
    const u32 nblocks = k >> 5;
    const u32 nsteps  = nblocks >> 4;
    const u32 w_sw = (lane & 3u) * 32u;
    const u32 b_sw = (lane >> 2) ^ ((lane & 3u) * 2u);
    __amdgpu_buffer_rsrc_t r_a = w12sp_buf_rsrc_(arow, row_ok ? (nblocks * 34u) : 0u);
    const u32 m_u = uni_u32_(m);
    if (__builtin_expect(m_u <= 4u, 1)) {{
        float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
        const f32x4 * my_bv0 = (const f32x4 *)(b_b + (u64)uni_u32_((WG_Y() * 4u + wid) < m_u ? (WG_Y() * 4u + wid) : 0u) * b_nb1);
        if (nsteps > 0u) {{
            u32x4 q_c = {{0,0,0,0}};
            u32 d_c = 0u;
            if (row_ok) {{
                u32 off_c = bi_l * 34u;
                q_c = w12sp_ld_slc_b128_(r_a, off_c + q_add);
                if (g2 == 0u) d_c = (u32)w12sp_ld_slc_b16_(r_a, off_c);
            }}
            lds_b[wid][w_sw + 0u  + b_sw] = my_bv0[lane];       lds_b[wid][w_sw + 8u  + b_sw] = my_bv0[32u + lane];
            lds_b[wid][w_sw + 16u + b_sw] = my_bv0[64u + lane]; lds_b[wid][w_sw + 24u + b_sw] = my_bv0[96u + lane];
            BARRIER();
            #pragma clang loop unroll(disable)
            for (u32 s = 0u; s < nsteps; ++s) {{
                const u32 cur = s & 1u, nxt = cur ^ 1u;
                const bool has_n = (s + 1u < nsteps);
                u32x4 q_n = {{0,0,0,0}};
                u32 d_n = 0u;
                f32x4 n0 = {{0,0,0,0}}, n1 = {{0,0,0,0}}, n2 = {{0,0,0,0}}, n3 = {{0,0,0,0}};
                if (has_n) {{
                    if (row_ok) {{
                        u32 off_n = ((s + 1u) * 16u + bi_l) * 34u;
                        q_n = w12sp_ld_slc_b128_(r_a, off_n + q_add);
                        if (g2 == 0u) d_n = (u32)w12sp_ld_slc_b16_(r_a, off_n);
                    }}
                    u32 sbn = (s + 1u) * 128u;
                    n0 = my_bv0[sbn + lane];       n1 = my_bv0[sbn + 32u + lane];
                    n2 = my_bv0[sbn + 64u + lane]; n3 = my_bv0[sbn + 96u + lane];
                }}
                if (row_ok) {{
                    float df_ = fp16_to_f32((u16)w12sp_dpp_even_u32_(d_c));
                    float n128_ = -128.0f * df_;
                    _Pragma("unroll")
                    for (u32 w_ = 0u; w_ < 4u; ++w_) {{
                        u32 u_ = q_c[w_] ^ 0x80808080u;
                        float f0_, f1_, f2_, f3_;
                        w12sp_u8x4_f32_(u_, df_, n128_, &f0_, &f1_, &f2_, &f3_);
{q8_lds_fma4}
                    }}
                }}
                if (has_n) {{
                    lds_b[nxt * 4u + wid][w_sw + 0u  + b_sw] = n0; lds_b[nxt * 4u + wid][w_sw + 8u  + b_sw] = n1;
                    lds_b[nxt * 4u + wid][w_sw + 16u + b_sw] = n2; lds_b[nxt * 4u + wid][w_sw + 24u + b_sw] = n3;
                    BARRIER();
                    q_c = q_n; d_c = d_n;
                }}
            }}
        }}
        if (row_ok && (nsteps << 4) < nblocks) {{
            const u32 m_off_t = uni_u32_(WG_Y() * 4u);
            const float * bp0 = (const float *)(b_b + (u64)uni_u32_((m_off_t + 0u) < m_u ? (m_off_t + 0u) : 0u) * b_nb1);
            const float * bp1 = (const float *)(b_b + (u64)uni_u32_((m_off_t + 1u) < m_u ? (m_off_t + 1u) : 0u) * b_nb1);
            const float * bp2 = (const float *)(b_b + (u64)uni_u32_((m_off_t + 2u) < m_u ? (m_off_t + 2u) : 0u) * b_nb1);
            const float * bp3 = (const float *)(b_b + (u64)uni_u32_((m_off_t + 3u) < m_u ? (m_off_t + 3u) : 0u) * b_nb1);
            for (u32 b_c = (nsteps << 4) + bi_l; b_c < nblocks; b_c += 16u) {{
                u32 off_c = b_c * 34u;
                u32x4 q_c = w12sp_ld_slc_b128_(r_a, off_c + q_add);
                u32 d_c = 0u;
                if (g2 == 0u) d_c = (u32)w12sp_ld_slc_b16_(r_a, off_c);
                float df_ = fp16_to_f32((u16)w12sp_dpp_even_u32_(d_c));
                float n128_ = -128.0f * df_;
                u32 kb_ = b_c * 32u + g2 * 16u;
                _Pragma("unroll")
                for (u32 w_ = 0u; w_ < 4u; ++w_) {{
                    u32 u_ = q_c[w_] ^ 0x80808080u;
                    float f0_, f1_, f2_, f3_;
                    w12sp_u8x4_f32_(u_, df_, n128_, &f0_, &f1_, &f2_, &f3_);
{q8_tail_fma4}
                }}
            }}
        }}
{epi_r4_guarded(4)}
    }} else {{
        const u32 m_off = uni_u32_(WG_Y() * 8u);
        if (m_off >= m_u) return;
        const u32 m_rem = uni_u32_(m_u - m_off);
        const u8 * b_m = b_b + (u64)m_off * b_nb1;
        const f32x4 * my_bv0 = (const f32x4 *)(b_m + (u64)uni_u32_(wid < m_rem ? wid : 0u) * b_nb1);
        const f32x4 * my_bv1 = (const f32x4 *)(b_m + (u64)uni_u32_((wid + 4u) < m_rem ? (wid + 4u) : 0u) * b_nb1);
        float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
        float acc4 = 0.0f, acc5 = 0.0f, acc6 = 0.0f, acc7 = 0.0f;
        if (nsteps > 0u) {{
            u32x4 q_c = {{0,0,0,0}};
            u32 d_c = 0u;
            if (row_ok) {{
                u32 off_c = bi_l * 34u;
                q_c = w12sp_ld_slc_b128_(r_a, off_c + q_add);
                if (g2 == 0u) d_c = (u32)w12sp_ld_slc_b16_(r_a, off_c);
            }}
            lds_b[wid][w_sw + 0u  + b_sw] = my_bv0[lane];       lds_b[wid][w_sw + 8u  + b_sw] = my_bv0[32u + lane];
            lds_b[wid][w_sw + 16u + b_sw] = my_bv0[64u + lane]; lds_b[wid][w_sw + 24u + b_sw] = my_bv0[96u + lane];
            lds_b[wid + 4u][w_sw + 0u  + b_sw] = my_bv1[lane];       lds_b[wid + 4u][w_sw + 8u  + b_sw] = my_bv1[32u + lane];
            lds_b[wid + 4u][w_sw + 16u + b_sw] = my_bv1[64u + lane]; lds_b[wid + 4u][w_sw + 24u + b_sw] = my_bv1[96u + lane];
            BARRIER();
            #pragma clang loop unroll(disable)
            for (u32 s = 0u; s < nsteps; ++s) {{
                const bool has_n = (s + 1u < nsteps);
                u32x4 q_n = {{0,0,0,0}};
                u32 d_n = 0u;
                if (has_n && row_ok) {{
                    u32 off_n = ((s + 1u) * 16u + bi_l) * 34u;
                    q_n = w12sp_ld_slc_b128_(r_a, off_n + q_add);
                    if (g2 == 0u) d_n = (u32)w12sp_ld_slc_b16_(r_a, off_n);
                }}
                if (row_ok) {{
                    float df_ = fp16_to_f32((u16)w12sp_dpp_even_u32_(d_c));
                    float n128_ = -128.0f * df_;
                    _Pragma("unroll")
                    for (u32 w_ = 0u; w_ < 4u; ++w_) {{
                        u32 u_ = q_c[w_] ^ 0x80808080u;
                        float f0_, f1_, f2_, f3_;
                        w12sp_u8x4_f32_(u_, df_, n128_, &f0_, &f1_, &f2_, &f3_);
{q8_lds_fma8}
                        __builtin_amdgcn_sched_barrier(0);
                    }}
                }}
                if (has_n) {{
                    BARRIER();
                    u32 sbn = (s + 1u) * 128u;
                    lds_b[wid][w_sw + 0u  + b_sw] = my_bv0[sbn + lane];       lds_b[wid][w_sw + 8u  + b_sw] = my_bv0[sbn + 32u + lane];
                    lds_b[wid][w_sw + 16u + b_sw] = my_bv0[sbn + 64u + lane]; lds_b[wid][w_sw + 24u + b_sw] = my_bv0[sbn + 96u + lane];
                    lds_b[wid + 4u][w_sw + 0u  + b_sw] = my_bv1[sbn + lane];       lds_b[wid + 4u][w_sw + 8u  + b_sw] = my_bv1[sbn + 32u + lane];
                    lds_b[wid + 4u][w_sw + 16u + b_sw] = my_bv1[sbn + 64u + lane]; lds_b[wid + 4u][w_sw + 24u + b_sw] = my_bv1[sbn + 96u + lane];
                    BARRIER();
                    q_c = q_n; d_c = d_n;
                }}
            }}
        }}
        if (row_ok && (nsteps << 4) < nblocks) {{
            const float * bp0 = (const float *)(b_m);
            const float * bp1 = (const float *)(b_m + (u64)(m_rem > 1u ? 1u : 0u) * b_nb1);
            const float * bp2 = (const float *)(b_m + (u64)(m_rem > 2u ? 2u : 0u) * b_nb1);
            const float * bp3 = (const float *)(b_m + (u64)(m_rem > 3u ? 3u : 0u) * b_nb1);
            const float * bp4 = (const float *)(b_m + (u64)(m_rem > 4u ? 4u : 0u) * b_nb1);
            const float * bp5 = (const float *)(b_m + (u64)(m_rem > 5u ? 5u : 0u) * b_nb1);
            const float * bp6 = (const float *)(b_m + (u64)(m_rem > 6u ? 6u : 0u) * b_nb1);
            const float * bp7 = (const float *)(b_m + (u64)(m_rem > 7u ? 7u : 0u) * b_nb1);
            for (u32 b_c = (nsteps << 4) + bi_l; b_c < nblocks; b_c += 16u) {{
                u32 off_c = b_c * 34u;
                u32x4 q_c = w12sp_ld_slc_b128_(r_a, off_c + q_add);
                u32 d_c = 0u;
                if (g2 == 0u) d_c = (u32)w12sp_ld_slc_b16_(r_a, off_c);
                float df_ = fp16_to_f32((u16)w12sp_dpp_even_u32_(d_c));
                float n128_ = -128.0f * df_;
                u32 kb_ = b_c * 32u + g2 * 16u;
                _Pragma("unroll")
                for (u32 w_ = 0u; w_ < 4u; ++w_) {{
                    u32 u_ = q_c[w_] ^ 0x80808080u;
                    float f0_, f1_, f2_, f3_;
                    w12sp_u8x4_f32_(u_, df_, n128_, &f0_, &f1_, &f2_, &f3_);
{q8_tail_fma8}
                }}
            }}
        }}
        if (row_ok) {{
            float s0, s1, s2, s3, s4, s5, s6, s7;
            mv_warp_sum4_dpp_(&s0, &s1, &s2, &s3, acc0, acc1, acc2, acc3);
            mv_warp_sum4_dpp_(&s4, &s5, &s6, &s7, acc4, acc5, acc6, acc7);
            if (lane == 0u) {{
                u8 * cr_ = c_b + (u64)row * c_nb0 + (u64)m_off * c_nb1;
                const float * add_b = add_p ? (add_p + (u64)row + (u64)m_off * (u64)add_stride_m) : (const float *)0;
                *(float *)(cr_) = add_b ? (s0 + add_b[0u]) : s0;
                if (1u < m_rem) *(float *)(cr_ + c_nb1 * 1u) = add_b ? (s1 + add_b[(u64)add_stride_m * 1u]) : s1;
                if (2u < m_rem) *(float *)(cr_ + c_nb1 * 2u) = add_b ? (s2 + add_b[(u64)add_stride_m * 2u]) : s2;
                if (3u < m_rem) *(float *)(cr_ + c_nb1 * 3u) = add_b ? (s3 + add_b[(u64)add_stride_m * 3u]) : s3;
                if (4u < m_rem) *(float *)(cr_ + c_nb1 * 4u) = add_b ? (s4 + add_b[(u64)add_stride_m * 4u]) : s4;
                if (5u < m_rem) *(float *)(cr_ + c_nb1 * 5u) = add_b ? (s5 + add_b[(u64)add_stride_m * 5u]) : s5;
                if (6u < m_rem) *(float *)(cr_ + c_nb1 * 6u) = add_b ? (s6 + add_b[(u64)add_stride_m * 6u]) : s6;
                if (7u < m_rem) *(float *)(cr_ + c_nb1 * 7u) = add_b ? (s7 + add_b[(u64)add_stride_m * 7u]) : s7;
            }}
        }}
    }}
"""
        out.append(emit_kernel(f"k_sp_mm_r4_q8_0_m{mmax}_slc", mm_params, body_q8_r4, occ16_128))

        # 3C) Q8_0 sk8 (bx=256) with b128-before-half-lane-b16 + DPP 0xa0! (sk4 removed)
        for nwarps, sfx, occ_attr in ((8, "sk8", occ8_256),):
            red_expr = (
                f"(lds_r[lt] + lds_r[{mmax}u + lt]) + (lds_r[{2*mmax}u + lt] + lds_r[{3*mmax}u + lt])"
                if nwarps == 4 else
                f"((lds_r[lt] + lds_r[{mmax}u + lt]) + (lds_r[{2*mmax}u + lt] + lds_r[{3*mmax}u + lt]))"
                f" + ((lds_r[{4*mmax}u + lt] + lds_r[{5*mmax}u + lt]) + (lds_r[{6*mmax}u + lt] + lds_r[{7*mmax}u + lt]))"
            )
            body_q8_sk = f"""    __attribute__((address_space(3), aligned(16))) static float lds_r[{nwarps * mmax}];
    const u32 lane = LID_X() & 31u;
    const u32 wid  = uni_u32_(LID_X() >> 5);
    const u32 row  = uni_u32_(WG_X());
    if (row >= n) return;
{batch_setup}
    const u8 * arow = a + (u64)ia2 * a_nb2 + (u64)ia3 * a_nb3 + (u64)row * a_nb1;
{bp_decls(mmax)}
    const u32 bi_l = lane >> 1;
    const u32 g2   = lane & 1u;
    const u32 q_add = 2u + g2 * 16u;
    const u32 nblocks = k >> 5;
    const u32 nsteps  = nblocks >> 4;
    __amdgpu_buffer_rsrc_t r_a = w12sp_buf_rsrc_(arow, nblocks * 34u);
    u32 s = wid;
    if (s < nsteps) {{
        u32 b_c = s * 16u + bi_l;
        u32 off_c = b_c * 34u;
        u32x4 q_c = w12sp_ld_slc_b128_(r_a, off_c + q_add);
        u32 d_c = 0u;
        if (g2 == 0u) d_c = (u32)w12sp_ld_slc_b16_(r_a, off_c);
        #pragma clang loop unroll(disable)
        for (s += {nwarps}u; s < nsteps; s += {nwarps}u) {{
            u32 b_n = s * 16u + bi_l;
            u32 off_n = b_n * 34u;
            u32x4 q_n = w12sp_ld_slc_b128_(r_a, off_n + q_add);
            u32 d_n = 0u;
            if (g2 == 0u) d_n = (u32)w12sp_ld_slc_b16_(r_a, off_n);
            float df_ = fp16_to_f32((u16)w12sp_dpp_even_u32_(d_c));
            float n128_ = -128.0f * df_;
            u32 kb_ = b_c * 32u + g2 * 16u;
            _Pragma("unroll")
            for (u32 w_ = 0u; w_ < 4u; ++w_) {{
                u32 u_ = q_c[w_] ^ 0x80808080u;
                float f0_, f1_, f2_, f3_;
                w12sp_u8x4_f32_(u_, df_, n128_, &f0_, &f1_, &f2_, &f3_);
{q8_tail_fma}
            }}
            b_c = b_n; q_c = q_n; d_c = d_n;
        }}
        float df_ = fp16_to_f32((u16)w12sp_dpp_even_u32_(d_c));
        float n128_ = -128.0f * df_;
        u32 kb_ = b_c * 32u + g2 * 16u;
        _Pragma("unroll")
        for (u32 w_ = 0u; w_ < 4u; ++w_) {{
            u32 u_ = q_c[w_] ^ 0x80808080u;
            float f0_, f1_, f2_, f3_;
            w12sp_u8x4_f32_(u_, df_, n128_, &f0_, &f1_, &f2_, &f3_);
{q8_tail_fma}
        }}
    }}
    if (wid == 0u) {{
        for (u32 b_c = (nsteps << 4) + bi_l; b_c < nblocks; b_c += 16u) {{
            u32 off_c = b_c * 34u;
            u32x4 q_c = w12sp_ld_slc_b128_(r_a, off_c + q_add);
            u32 d_c = 0u;
            if (g2 == 0u) d_c = (u32)w12sp_ld_slc_b16_(r_a, off_c);
            float df_ = fp16_to_f32((u16)w12sp_dpp_even_u32_(d_c));
            float n128_ = -128.0f * df_;
            u32 kb_ = b_c * 32u + g2 * 16u;
            _Pragma("unroll")
            for (u32 w_ = 0u; w_ < 4u; ++w_) {{
                u32 u_ = q_c[w_] ^ 0x80808080u;
                float f0_, f1_, f2_, f3_;
                w12sp_u8x4_f32_(u_, df_, n128_, &f0_, &f1_, &f2_, &f3_);
{q8_tail_fma}
            }}
        }}
    }}
    {" ".join(f"acc{t} = mv_warp_sum_dpp_(acc{t});" for t in range(mmax))}
    if (lane == 0u) {{
""" + "\n".join(f"        lds_r[wid * {mmax}u + {t}u] = acc{t};" for t in range(mmax)) + f"""
    }}
    BARRIER();
    const u32 m_off = uni_u32_(WG_Y() * 4u);
    if (LID_X() < {mmax}u && (m_off + LID_X()) < m) {{
        u32 lt = LID_X();
        u32 t  = m_off + lt;
        float res = {red_expr};
        *(float *)(c_b + (u64)row * c_nb0 + (u64)t * c_nb1) = add_p ? (res + add_p[(u64)row + (u64)t * add_stride_m]) : res;
    }}
"""
            # k_sp_mm_sk8_q8_0_m4_slc removed (routed to wmma_64_q8_0 / mm_generic)

        # 3D) F32 sk8 (bx=256, 8 split-K warps/row for small n <= 128 && k >= 1024 — e.g. ffn_gate_inp_shexp!)
        f32_fma4 = "\n".join(
            f"        {{ f32x4 bt_ = *(const f32x4 *)(bp{t} + kb_); "
            f"acc{t} += f0_*bt_[0] + f1_*bt_[1] + f2_*bt_[2] + f3_*bt_[3]; }}"
            for t in range(mmax)
        )
        body_f32_sk8 = f"""    __attribute__((address_space(3), aligned(16))) static float lds_r[{8 * mmax}];
    const u32 lane = LID_X() & 31u;
    const u32 wid  = uni_u32_(LID_X() >> 5);
    const u32 row  = uni_u32_(WG_X());
    if (row >= n) return;
{batch_setup}
    const u8 * arow = a + (u64)ia2 * a_nb2 + (u64)ia3 * a_nb3 + (u64)row * a_nb1;
{bp_decls(mmax)}
    const u32 nsteps = k >> 7;
    const u32 s_rot  = (nsteps >= 8u) ? ((row * 3u) & 7u) : 0u;
    __amdgpu_buffer_rsrc_t r_a = w12sp_buf_rsrc_(arow, k * 4u);
    u32 s = wid;
    if (s < nsteps) {{
        u32 sc_ = s + s_rot; if (sc_ >= nsteps) sc_ -= nsteps;
        u32 i_c = sc_ * 32u + lane;
        u32x4 w_c = w12sp_ld_slc_b128_(r_a, i_c * 16u);
        #pragma clang loop unroll(disable)
        for (s += 8u; s < nsteps; s += 8u) {{
            u32 sn_ = s + s_rot; if (sn_ >= nsteps) sn_ -= nsteps;
            u32 i_n = sn_ * 32u + lane;
            u32x4 w_n = w12sp_ld_slc_b128_(r_a, i_n * 16u);
            u32 kb_ = i_c * 4u;
            float f0_ = u32_as_f32_(w_c[0]), f1_ = u32_as_f32_(w_c[1]), f2_ = u32_as_f32_(w_c[2]), f3_ = u32_as_f32_(w_c[3]);
{f32_fma4}
            i_c = i_n; w_c = w_n;
        }}
        u32 kb_ = i_c * 4u;
        float f0_ = u32_as_f32_(w_c[0]), f1_ = u32_as_f32_(w_c[1]), f2_ = u32_as_f32_(w_c[2]), f3_ = u32_as_f32_(w_c[3]);
{f32_fma4}
    }}
    if (wid == 0u) {{
        for (u32 kk = (nsteps << 7) + lane; kk < k; kk += 32u) {{
            float fv_ = u32_as_f32_(w12sp_ld_slc_b32_(r_a, kk * 4u));
{tail_fma1}
        }}
    }}
    {" ".join(f"acc{t} = mv_warp_sum_dpp_(acc{t});" for t in range(mmax))}
    if (lane == 0u) {{
""" + "\n".join(f"        lds_r[wid * {mmax}u + {t}u] = acc{t};" for t in range(mmax)) + f"""
    }}
    BARRIER();
    const u32 m_off = uni_u32_(WG_Y() * 4u);
    if (LID_X() < {mmax}u && (m_off + LID_X()) < m) {{
        u32 lt = LID_X();
        u32 t  = m_off + lt;
        float res = ((lds_r[lt] + lds_r[{mmax}u + lt]) + (lds_r[{2*mmax}u + lt] + lds_r[{3*mmax}u + lt]))
                  + ((lds_r[{4*mmax}u + lt] + lds_r[{5*mmax}u + lt]) + (lds_r[{6*mmax}u + lt] + lds_r[{7*mmax}u + lt]));
        *(float *)(c_b + (u64)row * c_nb0 + (u64)t * c_nb1) = add_p ? (res + add_p[(u64)row + (u64)t * add_stride_m]) : res;
    }}
"""
        # k_sp_mm_sk8_f32_m4_slc removed (routed to wmma_64_f32 / mm_generic)

    # =========================================================================
    # FAMILY 4: Dense M=2..8 Fused Gate+Up+SwiGLU (Fusion 8) — 2.35x speedup!
    #           Fixes BOTH missing ZipBF16 (fmt=1/2/3) AND missing Split-K!
    # =========================================================================
    dsw_z_params = [
        "const u8 * zg", "const u8 * zu", "const u8 * b", "u8 * c",
        "u32 n", "u32 m", "u32 k", "u64 row_stride",
        "u64 esc_off_g", "u64 esc_dat_g", "u64 esc_off_u", "u64 esc_dat_u",
        "u64 b_nb1", "u64 c_nb0", "u64 c_nb1"
    ]
    dsw_z3c_params = [
        "const u8 * zg", "const u8 * zu", "const u8 * b", "u8 * c",
        "u32 n", "u32 m", "u32 k",
        "u64 row_off_g", "u32 rel_pad_g", "u64 row_off_u", "u32 rel_pad_u",
        "u64 b_nb1", "u64 c_nb0", "u64 c_nb1"
    ]
    dsw_raw_params = [
        "const u8 * ag", "const u8 * au", "const u8 * b", "u8 * c",
        "u32 n", "u32 m", "u32 k",
        "u64 ag_nb1", "u64 au_nb1", "u64 b_nb1", "u64 c_nb0", "u64 c_nb1"
    ]
    for mmax in (4,):
        sw_bp = (
            "    const u32 m_off_p = uni_u32_(WG_Y() * 4u);\n"
            "    const u32 m_rem_p = uni_u32_((m > m_off_p) ? (m - m_off_p) : 0u);\n"
            "    const u8 * b_m = b + (u64)uni_u32_(m_off_p < m ? m_off_p : 0u) * b_nb1;\n"
            "    const float * bp0 = (const float *)b_m;\n" +
            "\n".join(f"    const float * bp{t} = (const float *)(b_m + (u64)(m_rem_p > {t}u ? {t}u : 0u) * b_nb1);" for t in range(1, mmax))
        )
        sw_acc = "    " + " ".join(f"float g{t} = 0.0f, u{t} = 0.0f;" for t in range(mmax))
        sw_dual_dot8 = "\n".join(
            f"            {{ f32x4 ba_ = *(const f32x4 *)(bp{t} + kb_), bb_ = *(const f32x4 *)(bp{t} + kb_ + 4u); "
            f"g{t} += wag_[0]*ba_[0] + wag_[1]*ba_[1] + wag_[2]*ba_[2] + wag_[3]*ba_[3] "
            f"+ wbg_[0]*bb_[0] + wbg_[1]*bb_[1] + wbg_[2]*bb_[2] + wbg_[3]*bb_[3]; "
            f"u{t} += wau_[0]*ba_[0] + wau_[1]*ba_[1] + wau_[2]*ba_[2] + wau_[3]*ba_[3] "
            f"+ wbu_[0]*bb_[0] + wbu_[1]*bb_[1] + wbu_[2]*bb_[2] + wbu_[3]*bb_[3]; }}"
            for t in range(mmax)
        )
        sw_g_dot8 = "\n".join(
            f"                {{ f32x4 ba_ = *(const f32x4 *)(bp{t} + kb_), bb_ = *(const f32x4 *)(bp{t} + kb_ + 4u); "
            f"g{t} += wag_[0]*ba_[0] + wag_[1]*ba_[1] + wag_[2]*ba_[2] + wag_[3]*ba_[3] "
            f"+ wbg_[0]*bb_[0] + wbg_[1]*bb_[1] + wbg_[2]*bb_[2] + wbg_[3]*bb_[3]; }}"
            for t in range(mmax)
        )
        sw_u_dot8 = "\n".join(
            f"                {{ f32x4 ba_ = *(const f32x4 *)(bp{t} + kb_), bb_ = *(const f32x4 *)(bp{t} + kb_ + 4u); "
            f"u{t} += wau_[0]*ba_[0] + wau_[1]*ba_[1] + wau_[2]*ba_[2] + wau_[3]*ba_[3] "
            f"+ wbu_[0]*bb_[0] + wbu_[1]*bb_[1] + wbu_[2]*bb_[2] + wbu_[3]*bb_[3]; }}"
            for t in range(mmax)
        )
        sw_sk_epi = "\n".join(
            f"    g{t} = mv_warp_sum_dpp_(g{t}); u{t} = mv_warp_sum_dpp_(u{t});" for t in range(mmax)
        ) + "\n    if (lane == 0u) {\n" + "\n".join(
            f"        lds_g[wid * {mmax}u + {t}u] = g{t}; lds_u[wid * {mmax}u + {t}u] = u{t};" for t in range(mmax)
        ) + f"""
    }}
    BARRIER();
    const u32 m_off = uni_u32_(WG_Y() * 4u);
    if (LID_X() < {mmax}u && (m_off + LID_X()) < m) {{
        u32 lt = LID_X();
        u32 t  = m_off + lt;
        float tg = (lds_g[lt] + lds_g[{mmax}u + lt]) + (lds_g[{2*mmax}u + lt] + lds_g[{3*mmax}u + lt]);
        float tu = (lds_u[lt] + lds_u[{mmax}u + lt]) + (lds_u[{2*mmax}u + lt] + lds_u[{3*mmax}u + lt]);
        *(float *)(c + (u64)row * c_nb0 + (u64)t * c_nb1) = (tg * fast_rcpf_(1.0f + fast_expf_(-tg))) * tu;
    }}"""
        sw_esc_g = "\n".join(f"                if (m_off + {t}u < m) g{t} += ev_ * bp{t}[col_];" for t in range(mmax))
        sw_esc_u = "\n".join(f"                if (m_off + {t}u < m) u{t} += ev_ * bp{t}[col_];" for t in range(mmax))

        # 4A) SwiGLU Split-K ZipBF16-4 (fmt=1) — hits 39/39 Qwen4 Shared Experts!
        # Legacy fmt=1/fmt=2 speculative SwiGLU (4 kernels) removed; superseded by zip3c (fmt=3)
        body_sw_z3c = f"""    __attribute__((address_space(3), aligned(16))) static float lds_g[{4 * mmax}];
    __attribute__((address_space(3), aligned(16))) static float lds_u[{4 * mmax}];
    const u32 lane = LID_X() & 31u;
    const u32 wid  = uni_u32_(LID_X() >> 5);
    const u32 row  = uni_u32_(WG_X());
    if (row >= n) return;
{sw_bp}
{sw_acc}
    u32 pg_lo, pg_hi, pu_lo, pu_hi;
    w12sp_load_pal3_(zg, &pg_lo, &pg_hi);
    w12sp_load_pal3_(zu, &pu_lo, &pu_hi);
    const u32 w_lo  = ((lane * 3u) >> 2) * 4u;
    const u32 w_hi  = (w_lo < 92u) ? (w_lo + 4u) : 92u;
    const u32 b_sh  = ((lane * 3u) & 3u) * 8u;
    const u32 nsteps = k >> 8;
    const u32 s_rot  = (nsteps >= 8u) ? ((row * 3u) & 7u) : 0u;
    const u32 sm_off = lane * 8u;
    const u32 ex_off = (lane < 24u) ? (256u + lane * 4u) : 256u;
    __amdgpu_buffer_rsrc_t r_rog = w12sp_buf_rsrc_(zg + row_off_g + (u64)row * 4u, 4u);
    __amdgpu_buffer_rsrc_t r_rou = w12sp_buf_rsrc_(zu + row_off_u + (u64)row * 4u, 4u);
    const u8 * ptr_g = zg + ((u64)uni_u32_(w12sp_ld_slc_b32_(r_rog, 0u)) << 5);
    const u8 * ptr_u = zu + ((u64)uni_u32_(w12sp_ld_slc_b32_(r_rou, 0u)) << 5);
    __amdgpu_buffer_rsrc_t rg = w12sp_buf_rsrc_(ptr_g, 0x7fffffffu);
    __amdgpu_buffer_rsrc_t ru = w12sp_buf_rsrc_(ptr_u, 0x7fffffffu);
    const u32 rel_base = nsteps * 352u;
    const u32 esc_bg = rel_base + rel_pad_g, esc_bu = rel_base + rel_pad_u;
    const u8 * esc_g = ptr_g + esc_bg, * esc_u = ptr_u + esc_bu;
    if (wid < nsteps) {{
        const __attribute__((address_space(1))) u32 * rel_pg = (const __attribute__((address_space(1))) u32 *)(ptr_g + rel_base);
        const __attribute__((address_space(1))) u32 * rel_pu = (const __attribute__((address_space(1))) u32 *)(ptr_u + rel_base);
        u32 rlg = (nsteps <= 31u && lane <= nsteps) ? (u32)w12sp_ld_slc_b16_(rg, rel_base + lane * 2u) : 0u;
        u32 rlu = (nsteps <= 31u && lane <= nsteps) ? (u32)w12sp_ld_slc_b16_(ru, rel_base + lane * 2u) : 0u;
        u32 s_c = wid + s_rot; if (s_c >= nsteps) s_c -= nsteps;
        u32 toff_c = s_c * 352u;
        u32x2 smg_c = w12sp_ld_slc_b64_(rg, toff_c + sm_off), smu_c = w12sp_ld_slc_b64_(ru, toff_c + sm_off);
        u32   exg_c = w12sp_ld_slc_b32_(rg, toff_c + ex_off), exu_c = w12sp_ld_slc_b32_(ru, toff_c + ex_off);
        u32   e0g_c = zip_rel_u16_(rlg, rel_pg, nsteps, s_c), neg_c = zip_rel_u16_(rlg, rel_pg, nsteps, s_c + 1u) - e0g_c;
        u32   e0u_c = zip_rel_u16_(rlu, rel_pu, nsteps, s_c), neu_c = zip_rel_u16_(rlu, rel_pu, nsteps, s_c + 1u) - e0u_c;
        u32   ebg_c = neg_c ? (u32)w12sp_ld_slc_b8_(rg, esc_bg + ((lane < neg_c) ? (e0g_c + lane) : e0g_c)) : 0u;
        u32   ebu_c = neu_c ? (u32)w12sp_ld_slc_b8_(ru, esc_bu + ((lane < neu_c) ? (e0u_c + lane) : e0u_c)) : 0u;
        #pragma clang loop unroll(disable)
        for (u32 s_next = wid + 4u; ; s_next += 4u) {{
            bool has_n = (s_next < nsteps);
            u32 s_n = 0u, exg_n = 0u, exu_n = 0u, e0g_n = 0u, neg_n = 0u, ebg_n = 0u, e0u_n = 0u, neu_n = 0u, ebu_n = 0u;
            u32x2 smg_n = {{0u, 0u}}, smu_n = {{0u, 0u}};
            if (has_n) {{
                s_n = s_next + s_rot; if (s_n >= nsteps) s_n -= nsteps;
                u32 toff_n = s_n * 352u;
                e0g_n = zip_rel_u16_(rlg, rel_pg, nsteps, s_n); neg_n = zip_rel_u16_(rlg, rel_pg, nsteps, s_n + 1u) - e0g_n;
                e0u_n = zip_rel_u16_(rlu, rel_pu, nsteps, s_n); neu_n = zip_rel_u16_(rlu, rel_pu, nsteps, s_n + 1u) - e0u_n;
                smg_n = w12sp_ld_slc_b64_(rg, toff_n + sm_off); smu_n = w12sp_ld_slc_b64_(ru, toff_n + sm_off);
                exg_n = w12sp_ld_slc_b32_(rg, toff_n + ex_off); exu_n = w12sp_ld_slc_b32_(ru, toff_n + ex_off);
                ebg_n = neg_n ? (u32)w12sp_ld_slc_b8_(rg, esc_bg + ((lane < neg_n) ? (e0g_n + lane) : e0g_n)) : 0u;
                ebu_n = neu_n ? (u32)w12sp_ld_slc_b8_(ru, esc_bu + ((lane < neu_n) ? (e0u_n + lane) : e0u_n)) : 0u;
            }}
            u32 kb_ = (s_c * 32u + lane) * 8u;
            {{
                f32x4 wag_, wbg_;
                w12sp_zip3_unpack8_(smg_c, exg_c, pg_lo, pg_hi, w_lo, w_hi, b_sh, neg_c, ebg_c, esc_g + e0g_c, &wag_, &wbg_);
{sw_g_dot8}
            }}
            __builtin_amdgcn_sched_barrier(0);
            {{
                f32x4 wau_, wbu_;
                w12sp_zip3_unpack8_(smu_c, exu_c, pu_lo, pu_hi, w_lo, w_hi, b_sh, neu_c, ebu_c, esc_u + e0u_c, &wau_, &wbu_);
{sw_u_dot8}
            }}
            if (!has_n) break;
            smg_c = smg_n; exg_c = exg_n; e0g_c = e0g_n; neg_c = neg_n; ebg_c = ebg_n;
            smu_c = smu_n; exu_c = exu_n; e0u_c = e0u_n; neu_c = neu_n; ebu_c = ebu_n; s_c = s_n;
        }}
    }}
{sw_sk_epi}
"""
        out.append(emit_kernel(f"k_sp_swiglu_sk_zip3c_bf16_m{mmax}_slc", dsw_z3c_params, body_sw_z3c, occ16_128))

        # 4D) k_sp_swiglu_sk_{bf16,f16}_m4_slc removed (unfused / Zip3c-superseded)

        # 4E) SwiGLU Split-K Raw Q8_0 (software-pipelined + b128-before-half-lane-b16!)
        sw_q8_fma4 = "\n".join(
            f"                {{ f32x4 bt_ = *(const f32x4 *)(bp{t} + kb_ + w_ * 4u); "
            f"g{t} += fg0*bt_[0] + fg1*bt_[1] + fg2*bt_[2] + fg3*bt_[3]; "
            f"u{t} += fu0*bt_[0] + fu1*bt_[1] + fu2*bt_[2] + fu3*bt_[3]; }}"
            for t in range(mmax)
        )
        body_sw_q8 = f"""    __attribute__((address_space(3), aligned(16))) static float lds_g[{4 * mmax}];
    __attribute__((address_space(3), aligned(16))) static float lds_u[{4 * mmax}];
    const u32 lane = LID_X() & 31u;
    const u32 wid  = uni_u32_(LID_X() >> 5);
    const u32 row  = uni_u32_(WG_X());
    if (row >= n) return;
{sw_bp}
{sw_acc}
    const u32 bi_l = lane >> 1, gh2 = lane & 1u, q_add = 2u + gh2 * 16u;
    const u32 nblocks = k >> 5;
    const u32 nsteps  = nblocks >> 4;
    __amdgpu_buffer_rsrc_t rg = w12sp_buf_rsrc_(ag + (u64)row * ag_nb1, nblocks * 34u);
    __amdgpu_buffer_rsrc_t ru = w12sp_buf_rsrc_(au + (u64)row * au_nb1, nblocks * 34u);
    u32 s = wid;
    if (s < nsteps) {{
        u32 b_c = s * 16u + bi_l;
        u32 off_c = b_c * 34u;
        u32x4 qg_c = w12sp_ld_slc_b128_(rg, off_c + q_add), qu_c = w12sp_ld_slc_b128_(ru, off_c + q_add);
        u32 dg_c = 0u, du_c = 0u;
        if (gh2 == 0u) {{ dg_c = (u32)w12sp_ld_slc_b16_(rg, off_c); du_c = (u32)w12sp_ld_slc_b16_(ru, off_c); }}
        #pragma clang loop unroll(disable)
        for (s += 4u; ; s += 4u) {{
            bool has_n = (s < nsteps);
            u32 b_n = 0u, dg_n = 0u, du_n = 0u;
            u32x4 qg_n = {{0,0,0,0}}, qu_n = {{0,0,0,0}};
            if (has_n) {{
                b_n = s * 16u + bi_l;
                u32 off_n = b_n * 34u;
                qg_n = w12sp_ld_slc_b128_(rg, off_n + q_add); qu_n = w12sp_ld_slc_b128_(ru, off_n + q_add);
                if (gh2 == 0u) {{ dg_n = (u32)w12sp_ld_slc_b16_(rg, off_n); du_n = (u32)w12sp_ld_slc_b16_(ru, off_n); }}
            }}
            float gd = fp16_to_f32((u16)w12sp_dpp_even_u32_(dg_c)), gn = -128.0f * gd;
            float ud = fp16_to_f32((u16)w12sp_dpp_even_u32_(du_c)), un = -128.0f * ud;
            u32 kb_ = b_c * 32u + gh2 * 16u;
            _Pragma("unroll")
            for (u32 w_ = 0u; w_ < 4u; ++w_) {{
                u32 gl = qg_c[w_] ^ 0x80808080u, ul = qu_c[w_] ^ 0x80808080u;
                float fg0, fg1, fg2, fg3, fu0, fu1, fu2, fu3;
                w12sp_u8x4_f32_(gl, gd, gn, &fg0, &fg1, &fg2, &fg3);
                w12sp_u8x4_f32_(ul, ud, un, &fu0, &fu1, &fu2, &fu3);
{sw_q8_fma4}
            }}
            if (!has_n) break;
            b_c = b_n; qg_c = qg_n; qu_c = qu_n; dg_c = dg_n; du_c = du_n;
        }}
    }}
    if (wid == 0u) {{
        for (u32 b_c = (nsteps << 4) + bi_l; b_c < nblocks; b_c += 16u) {{
            u32 off_c = b_c * 34u;
            u32x4 qg_c = w12sp_ld_slc_b128_(rg, off_c + q_add), qu_c = w12sp_ld_slc_b128_(ru, off_c + q_add);
            u32 dg_c = 0u, du_c = 0u;
            if (gh2 == 0u) {{ dg_c = (u32)w12sp_ld_slc_b16_(rg, off_c); du_c = (u32)w12sp_ld_slc_b16_(ru, off_c); }}
            float gd = fp16_to_f32((u16)w12sp_dpp_even_u32_(dg_c)), gn = -128.0f * gd;
            float ud = fp16_to_f32((u16)w12sp_dpp_even_u32_(du_c)), un = -128.0f * ud;
            u32 kb_ = b_c * 32u + gh2 * 16u;
            _Pragma("unroll")
            for (u32 w_ = 0u; w_ < 4u; ++w_) {{
                u32 gl = qg_c[w_] ^ 0x80808080u, ul = qu_c[w_] ^ 0x80808080u;
                float fg0, fg1, fg2, fg3, fu0, fu1, fu2, fu3;
                w12sp_u8x4_f32_(gl, gd, gn, &fg0, &fg1, &fg2, &fg3);
                w12sp_u8x4_f32_(ul, ud, un, &fu0, &fu1, &fu2, &fu3);
{sw_q8_fma4}
            }}
        }}
    }}
{sw_sk_epi}
"""
        out.append(emit_kernel(f"k_sp_swiglu_sk_q8_0_m{mmax}_slc", dsw_raw_params, body_sw_q8, occ16_128))

    # =========================================================================
    # FAMILY 7: Hyper-Connections M=2..8 HC_PRE Packed ZipBF16 + HC_DOWN Q8_0
    # =========================================================================
    hc_zip_params = [
        "const u8 * zbuf", "const u8 * h", "const u8 * x", "u8 * dst",
        "u32 n_embd", "u32 m", "float scale",
        "u64 esc_off_byte", "u64 esc_dat_byte",
        "u64 h_nb1", "u64 x_nb1", "u64 x_nb2", "u64 dst_nb1"
    ]
    for mmax in (8,):
        if mmax == 4:
            hc_coop = """    {
        const f32x4 * hv = (const f32x4 *)(h + (u64)(wid < m ? wid : 0u) * h_nb1);
        lds_h[wid][widx]       = hv[lane];
        lds_h[wid][widx + 16u] = hv[32u + lane];
    }"""
            hc_preload = """    f32x4 ba0 = lds_h[0][lane], bb0 = lds_h[0][32u + lane];
    f32x4 ba1 = lds_h[1][lane], bb1 = lds_h[1][32u + lane];
    f32x4 ba2 = lds_h[2][lane], bb2 = lds_h[2][32u + lane];
    f32x4 ba3 = lds_h[3][lane], bb3 = lds_h[3][32u + lane];"""
            def hc_row_dots(r):
                return "\n".join(
                    f"        a{r}_{t} = wa_[0]*ba{t}[0] + wa_[1]*ba{t}[1] + wa_[2]*ba{t}[2] + wa_[3]*ba{t}[3] "
                    f"+ wb_[0]*bb{t}[0] + wb_[1]*bb{t}[1] + wb_[2]*bb{t}[2] + wb_[3]*bb{t}[3];"
                    for t in range(4)
                )
        else:
            hc_coop = """    {
        const f32x4 * hv0 = (const f32x4 *)(h + (u64)(wid < m ? wid : 0u) * h_nb1);
        const f32x4 * hv1 = (const f32x4 *)(h + (u64)((wid + 4u) < m ? (wid + 4u) : 0u) * h_nb1);
        lds_h[wid][widx]           = hv0[lane];
        lds_h[wid][widx + 16u]     = hv0[32u + lane];
        lds_h[wid + 4u][widx]      = hv1[lane];
        lds_h[wid + 4u][widx + 16u] = hv1[32u + lane];
    }"""
            hc_preload = ""
            def hc_row_dots(r):
                return "\n".join(
                    f"        {{ f32x4 ba_ = lds_h[{t}][lane], bb_ = lds_h[{t}][32u + lane]; "
                    f"a{r}_{t} = wa_[0]*ba_[0] + wa_[1]*ba_[1] + wa_[2]*ba_[2] + wa_[3]*ba_[3] "
                    f"+ wb_[0]*bb_[0] + wb_[1]*bb_[1] + wb_[2]*bb_[2] + wb_[3]*bb_[3]; }}"
                    for t in range(8)
                )
        decl_a = "\n".join(
            f"    float a0_{t} = 0.0f, a1_{t} = 0.0f, a2_{t} = 0.0f, a3_{t} = 0.0f;"
            for t in range(mmax)
        )
        esc_fx_decls = " ".join(f"float fx{t} = 0.0f;" for t in range(mmax))
        esc_fx_acc = " ".join(
            f"if ({t}u < m) fx{t} += ev_ * (*(const float *)(h + (u64){t}u * h_nb1 + (u64)col_ * 4u));"
            for t in range(mmax)
        )
        tok_finish = []
        for t in range(mmax):
            tok_finish.append(f"""    if ({t}u < m) {{
        float s0, s1, s2, s3;
        mv_warp_sum4_dpp_(&s0, &s1, &s2, &s3, a0_{t}, a1_{t}, a2_{t}, a3_{t});
        if (has_esc) {{
            u32 fxu = w12sp_f32_as_u32_(fx{t});
            s0 += u32_as_f32_(shfl_u32_(fxu, 0u));
            s1 += u32_as_f32_(shfl_u32_(fxu, 1u));
            s2 += u32_as_f32_(shfl_u32_(fxu, 2u));
            s3 += u32_as_f32_(shfl_u32_(fxu, 3u));
        }}
        if (lane == 0u) {{
            const u8 * xt = x + (u64){t}u * x_nb2 + (u64)i0 * 4u;
            float c0 = *(const float *)(xt + 0u * x_nb1) * fast_rcpf_(1.0f + fast_expf_(-s0));
            float c1 = *(const float *)(xt + 1u * x_nb1) * fast_rcpf_(1.0f + fast_expf_(-s1));
            float c2 = *(const float *)(xt + 2u * x_nb1) * fast_rcpf_(1.0f + fast_expf_(-s2));
            float c3 = *(const float *)(xt + 3u * x_nb1) * fast_rcpf_(1.0f + fast_expf_(-s3));
            float r0 = (o0 == 0u) ? c0 : ((o0 == 1u) ? c1 : ((o0 == 2u) ? c2 : c3));
            float r1 = (o0 == 0u) ? c1 : ((o0 == 1u) ? c2 : ((o0 == 2u) ? c3 : c0));
            float r2 = (o0 == 0u) ? c2 : ((o0 == 1u) ? c3 : ((o0 == 2u) ? c0 : c1));
            float r3 = (o0 == 0u) ? c3 : ((o0 == 1u) ? c0 : ((o0 == 2u) ? c1 : c2));
            *(float *)(dst + (u64){t}u * dst_nb1 + (u64)i0 * 4u) = (r0 + r1 + r2 + r3) * scale;
        }}
    }}""")
        body_hc = f"""    __attribute__((address_space(3), aligned(16))) static f32x4 lds_h[{mmax}][64];
    const u32 lane = LID_X() & 31u;
    const u32 wid  = uni_u32_(LID_X() >> 5);
    const u32 i0   = uni_u32_(WG_X() * 4u + wid);
    const bool row_ok = (i0 < n_embd);
    const u32 widx = ((lane & 1u) * 32u) + (lane >> 1);
    u32 p0, p1, p2, p3;
    w12sp_load_pal4_(zbuf, &p0, &p1, &p2, &p3);
    // Issue ALL weight + escape-offset DRAM loads FIRST, overlapped with 4/8 KiB lds_h load!
    const u8 * p = zbuf + 256u + (u64)(row_ok ? i0 : 0u) * 1536u;
    __amdgpu_buffer_rsrc_t rp = w12sp_buf_rsrc_(p, row_ok ? 1536u : 0u);
    u32x4 sm01 = {{0,0,0,0}}, sm23 = {{0,0,0,0}};
    u32x2 ex01 = {{0,0}}, ex23 = {{0,0}};
    u32 e0 = 0u, e1 = 0u;
    if (row_ok) {{
        sm01 = w12sp_ld_slc_b128_(rp, lane * 16u);
        ex01 = w12sp_ld_slc_b64_(rp, 512u + lane * 8u);
        sm23 = w12sp_ld_slc_b128_(rp, 768u + lane * 16u);
        ex23 = w12sp_ld_slc_b64_(rp, 1280u + lane * 8u);
        if (esc_off_byte && lane < 4u) {{
            const u32 * eoff = (const u32 *)(zbuf + esc_off_byte);
            e0 = eoff[i0 * 4u + lane];
            e1 = eoff[i0 * 4u + lane + 1u];
        }}
    }}
{hc_coop}
    BARRIER();
    if (!row_ok) return;
{hc_preload}
{decl_a}
    {{ f32x4 wa_, wb_; w12sp_zip4_unpack8_((u32x2){{sm01[0], sm01[1]}}, ex01[0], p0, p1, p2, p3, &wa_, &wb_);
{hc_row_dots(0)} }}
    {{ f32x4 wa_, wb_; w12sp_zip4_unpack8_((u32x2){{sm01[2], sm01[3]}}, ex01[1], p0, p1, p2, p3, &wa_, &wb_);
{hc_row_dots(1)} }}
    {{ f32x4 wa_, wb_; w12sp_zip4_unpack8_((u32x2){{sm23[0], sm23[1]}}, ex23[0], p0, p1, p2, p3, &wa_, &wb_);
{hc_row_dots(2)} }}
    {{ f32x4 wa_, wb_; w12sp_zip4_unpack8_((u32x2){{sm23[2], sm23[3]}}, ex23[1], p0, p1, p2, p3, &wa_, &wb_);
{hc_row_dots(3)} }}
    {esc_fx_decls}
    bool has_esc = false;
    if (esc_off_byte) {{
        has_esc = (__builtin_amdgcn_ballot_w32(lane < 4u && e0 < e1) != 0u);
        if (has_esc && lane < 4u && e0 < e1) {{
            const u32x2 * edat = (const u32x2 *)(zbuf + esc_dat_byte);
            for (u32 e = e0; e < e1; ++e) {{
                u32x2 ep = edat[e];
                u32 col_ = ep[0];
                float ev_ = u32_as_f32_(ep[1]);
                {esc_fx_acc}
            }}
        }}
    }}
    const u32 o0 = i0 & 3u;
""" + "\n".join(tok_finish) + "\n"
        out.append(emit_kernel(f"k_sp_hc_pre_packed_zip_bf16_m{mmax}_slc", hc_zip_params, body_hc, occ16_128))

    # 7B) HC_DOWN Q8_0: bx=64 (8 WGs/CU -> all 256 WGs fit in 1 single wave!) + half-lane b16 after b128!
    hcd_params = [
        "const u8 * a", "const u8 * b", "u8 * scale_dst", "u8 * silu_dst",
        "u32 n", "u32 m", "u32 k", "u32 silu_n", "float sc", "float bias",
        "u64 a_nb1", "u64 b_nb1", "u64 scale_nb1", "u64 silu_nb1"
    ]
    for mmax in (4,):
        hcd_fma = "\n".join(
            f"                {{ f32x4 bt_ = *(const f32x4 *)(bp{t} + kb_ + w_ * 4u); "
            f"acc{t} += f0_*bt_[0] + f1_*bt_[1] + f2_*bt_[2] + f3_*bt_[3]; }}"
            for t in range(mmax)
        )
        body_hcd = f"""    __attribute__((address_space(3), aligned(16))) static float lds_r[{2 * mmax}];
    const u32 lane = LID_X() & 31u;
    const u32 wid  = uni_u32_(LID_X() >> 5);
    const u32 row  = uni_u32_(WG_X());
    if (row >= n) return;
    const u8 * arow = a + (u64)row * a_nb1;
    const u8 * b_b  = b;
{bp_decls(mmax)}
    const u32 bi_l = lane >> 1, g2 = lane & 1u, q_add = 2u + g2 * 16u;
    const u32 nblocks = k >> 5;
    const u32 nsteps  = nblocks >> 4;
    __amdgpu_buffer_rsrc_t r_a = w12sp_buf_rsrc_(arow, nblocks * 34u);
    u32 s = wid;
    if (s < nsteps) {{
        u32 b_c = s * 16u + bi_l;
        u32 off_c = b_c * 34u;
        u32x4 q_c = w12sp_ld_slc_b128_(r_a, off_c + q_add);
        u32 d_c = 0u;
        if (g2 == 0u) d_c = (u32)w12sp_ld_slc_b16_(r_a, off_c);
        #pragma clang loop unroll(disable)
        for (s += 2u; s < nsteps; s += 2u) {{
            u32 b_n = s * 16u + bi_l;
            u32 off_n = b_n * 34u;
            u32x4 q_n = w12sp_ld_slc_b128_(r_a, off_n + q_add);
            u32 d_n = 0u;
            if (g2 == 0u) d_n = (u32)w12sp_ld_slc_b16_(r_a, off_n);
            float df_ = fp16_to_f32((u16)w12sp_dpp_even_u32_(d_c));
            float n128_ = -128.0f * df_;
            u32 kb_ = b_c * 32u + g2 * 16u;
            _Pragma("unroll")
            for (u32 w_ = 0u; w_ < 4u; ++w_) {{
                u32 u_ = q_c[w_] ^ 0x80808080u;
                float f0_, f1_, f2_, f3_;
                w12sp_u8x4_f32_(u_, df_, n128_, &f0_, &f1_, &f2_, &f3_);
{hcd_fma}
            }}
            b_c = b_n; q_c = q_n; d_c = d_n;
        }}
        float df_ = fp16_to_f32((u16)w12sp_dpp_even_u32_(d_c));
        float n128_ = -128.0f * df_;
        u32 kb_ = b_c * 32u + g2 * 16u;
        _Pragma("unroll")
        for (u32 w_ = 0u; w_ < 4u; ++w_) {{
            u32 u_ = q_c[w_] ^ 0x80808080u;
            float f0_, f1_, f2_, f3_;
            w12sp_u8x4_f32_(u_, df_, n128_, &f0_, &f1_, &f2_, &f3_);
{hcd_fma}
        }}
    }}
    if (wid == 0u) {{
        for (u32 b_c = (nsteps << 4) + bi_l; b_c < nblocks; b_c += 16u) {{
            u32 off_c = b_c * 34u;
            u32x4 q_c = w12sp_ld_slc_b128_(r_a, off_c + q_add);
            u32 d_c = 0u;
            if (g2 == 0u) d_c = (u32)w12sp_ld_slc_b16_(r_a, off_c);
            float df_ = fp16_to_f32((u16)w12sp_dpp_even_u32_(d_c));
            float n128_ = -128.0f * df_;
            u32 kb_ = b_c * 32u + g2 * 16u;
            _Pragma("unroll")
            for (u32 w_ = 0u; w_ < 4u; ++w_) {{
                u32 u_ = q_c[w_] ^ 0x80808080u;
                float f0_, f1_, f2_, f3_;
                w12sp_u8x4_f32_(u_, df_, n128_, &f0_, &f1_, &f2_, &f3_);
{hcd_fma}
            }}
        }}
    }}
    {" ".join(f"acc{t} = mv_warp_sum_dpp_(acc{t});" for t in range(mmax))}
    if (lane == 0u) {{
""" + "\n".join(f"        lds_r[wid * {mmax}u + {t}u] = acc{t};" for t in range(mmax)) + f"""
    }}
    BARRIER();
    const u32 m_off = uni_u32_(WG_Y() * 4u);
    if (LID_X() < {mmax}u && (m_off + LID_X()) < m) {{
        u32 lt = LID_X();
        u32 t  = m_off + lt;
        float val = (lds_r[lt] + lds_r[{mmax}u + lt]) * sc + bias;
        *(float *)(scale_dst + (u64)t * scale_nb1 + (u64)row * 4u) = val;
        if (row < silu_n) {{
            *(float *)(silu_dst + (u64)t * silu_nb1 + (u64)row * 4u) = val * fast_rcpf_(1.0f + fast_expf_(-val));
        }}
    }}
"""
        out.append(emit_kernel(f"k_sp_hc_down_q8_0_m{mmax}_slc", hcd_params, body_hcd, occ16_64))

    # =========================================================================
    # FAMILY 8: Fused MoE Router + Top-K + Expert-Dedup Grouping (Fusion 34)
    #           Eliminates 100% of k_moe_group_p32 + barriers (-4.0 ms)!
    # =========================================================================
    rt_z3_params = [
        "const u8 * zbuf", "const u8 * b", "float * logits",
        "i32 * idx_dst", "float * probs_dst", "u32 * sync",
        "u32 n_exp", "u32 m", "u32 k", "u32 k_top", "u32 num_wgs",
        "float sm_scale", "float clamp_min", "float clamp_max",
        "u64 row_stride", "u64 esc_off_byte", "u64 esc_dat_byte",
        "u64 b_nb1", "u64 l_nb1", "u64 i_nb1", "u64 p_nb1",
        "u32 * tasks_buf"
    ]
    rt_raw_params = [
        "const u8 * a", "const u8 * b", "float * logits",
        "i32 * idx_dst", "float * probs_dst", "u32 * sync",
        "u32 n_exp", "u32 m", "u32 k", "u32 k_top", "u32 num_wgs",
        "float sm_scale", "float clamp_min", "float clamp_max",
        "u64 a_nb1", "u64 b_nb1", "u64 l_nb1", "u64 i_nb1", "u64 p_nb1",
        "u32 * tasks_buf"
    ]

    w12sp_router_tail = r"""
    BARRIER();
    if (!lds_last) return;

    const u32 P = k_top * m;
    const bool do_grp = (tasks_buf != (u32 *)0) && (P <= 128u);
    if (do_grp) {
        lds_gk[tid] = 0x7fffffffu;
        lds_gp[tid] = 0xffffffffu;
        BARRIER();
    }
    #pragma clang loop unroll(disable)
    for (u32 tok = wid; tok < m; tok += 4u) {
        const float * lr = (const float *)((const u8 *)logits + (u64)tok * l_nb1);
        i32 * ir = (i32 *)((u8 *)idx_dst + (u64)tok * i_nb1);
        float * pr = (float *)((u8 *)probs_dst + (u64)tok * p_nb1);
        const u32 base = lane * 8u;
        float v0, v1, v2, v3, v4, v5, v6, v7;
        if (base + 7u < n_exp && (((u64)lr) & 15u) == 0u) {
            f32x4 la_, lb_;
            w12sp_ld_glc_f32x8_(lr + base, &la_, &lb_);
            v0 = la_[0] * sm_scale; v1 = la_[1] * sm_scale; v2 = la_[2] * sm_scale; v3 = la_[3] * sm_scale;
            v4 = lb_[0] * sm_scale; v5 = lb_[1] * sm_scale; v6 = lb_[2] * sm_scale; v7 = lb_[3] * sm_scale;
        } else {
            v0 = (base + 0u < n_exp) ? (ld_glc_f32_(lr + base + 0u) * sm_scale) : neg_inf_f();
            v1 = (base + 1u < n_exp) ? (ld_glc_f32_(lr + base + 1u) * sm_scale) : neg_inf_f();
            v2 = (base + 2u < n_exp) ? (ld_glc_f32_(lr + base + 2u) * sm_scale) : neg_inf_f();
            v3 = (base + 3u < n_exp) ? (ld_glc_f32_(lr + base + 3u) * sm_scale) : neg_inf_f();
            v4 = (base + 4u < n_exp) ? (ld_glc_f32_(lr + base + 4u) * sm_scale) : neg_inf_f();
            v5 = (base + 5u < n_exp) ? (ld_glc_f32_(lr + base + 5u) * sm_scale) : neg_inf_f();
            v6 = (base + 6u < n_exp) ? (ld_glc_f32_(lr + base + 6u) * sm_scale) : neg_inf_f();
            v7 = (base + 7u < n_exp) ? (ld_glc_f32_(lr + base + 7u) * sm_scale) : neg_inf_f();
        }
        float lm = fmax_hw_(fmax_hw_(fmax_hw_(v0, v1), fmax_hw_(v2, v3)),
                            fmax_hw_(fmax_hw_(v4, v5), fmax_hw_(v6, v7)));
        float gmax = warp_max_dpp_(lm);
        float e0 = (base + 0u < n_exp) ? fast_expf_(v0 - gmax) : 0.0f;
        float e1 = (base + 1u < n_exp) ? fast_expf_(v1 - gmax) : 0.0f;
        float e2 = (base + 2u < n_exp) ? fast_expf_(v2 - gmax) : 0.0f;
        float e3 = (base + 3u < n_exp) ? fast_expf_(v3 - gmax) : 0.0f;
        float e4 = (base + 4u < n_exp) ? fast_expf_(v4 - gmax) : 0.0f;
        float e5 = (base + 5u < n_exp) ? fast_expf_(v5 - gmax) : 0.0f;
        float e6 = (base + 6u < n_exp) ? fast_expf_(v6 - gmax) : 0.0f;
        float e7 = (base + 7u < n_exp) ? fast_expf_(v7 - gmax) : 0.0f;
        float gsum = mv_warp_sum_dpp_(((e0 + e1) + (e2 + e3)) + ((e4 + e5) + (e6 + e7)));
        float inv_g = (gsum > 0.0f) ? (1.0f / gsum) : 0.0f;
        v0 = (base + 0u < n_exp && gsum > 0.0f) ? (e0 * inv_g) : neg_inf_f();
        v1 = (base + 1u < n_exp && gsum > 0.0f) ? (e1 * inv_g) : neg_inf_f();
        v2 = (base + 2u < n_exp && gsum > 0.0f) ? (e2 * inv_g) : neg_inf_f();
        v3 = (base + 3u < n_exp && gsum > 0.0f) ? (e3 * inv_g) : neg_inf_f();
        v4 = (base + 4u < n_exp && gsum > 0.0f) ? (e4 * inv_g) : neg_inf_f();
        v5 = (base + 5u < n_exp && gsum > 0.0f) ? (e5 * inv_g) : neg_inf_f();
        v6 = (base + 6u < n_exp && gsum > 0.0f) ? (e6 * inv_g) : neg_inf_f();
        v7 = (base + 7u < n_exp && gsum > 0.0f) ? (e7 * inv_g) : neg_inf_f();
        lm = v0; u32 li = base;
        if (v1 > lm) { lm = v1; li = base + 1u; }
        if (v2 > lm) { lm = v2; li = base + 2u; }
        if (v3 > lm) { lm = v3; li = base + 3u; }
        if (v4 > lm) { lm = v4; li = base + 4u; }
        if (v5 > lm) { lm = v5; li = base + 5u; }
        if (v6 > lm) { lm = v6; li = base + 6u; }
        if (v7 > lm) { lm = v7; li = base + 7u; }
        float out_v = 0.0f;
        u32   out_i = 0u;
        float psum  = 0.0f;
        for (u32 kt = 0u; kt < k_top; ++kt) {
            float gbv = warp_max_dpp_(lm);
            u32 mask = (u32)__builtin_amdgcn_ballot_w32(lm == gbv);
            u32 win_lane = mask ? (u32)__builtin_ctz(mask) : 0u;
            u32 bi = (u32)__builtin_amdgcn_readlane((int)li, (int)win_lane);
            if (lane == kt) { out_v = gbv; out_i = bi; }
            psum += gbv;
            if (lane == win_lane) {
                u32 loc = bi - base;
                if      (loc == 0u) v0 = neg_inf_f();
                else if (loc == 1u) v1 = neg_inf_f();
                else if (loc == 2u) v2 = neg_inf_f();
                else if (loc == 3u) v3 = neg_inf_f();
                else if (loc == 4u) v4 = neg_inf_f();
                else if (loc == 5u) v5 = neg_inf_f();
                else if (loc == 6u) v6 = neg_inf_f();
                else                v7 = neg_inf_f();
                lm = v0; li = base;
                if (v1 > lm) { lm = v1; li = base + 1u; }
                if (v2 > lm) { lm = v2; li = base + 2u; }
                if (v3 > lm) { lm = v3; li = base + 3u; }
                if (v4 > lm) { lm = v4; li = base + 4u; }
                if (v5 > lm) { lm = v5; li = base + 5u; }
                if (v6 > lm) { lm = v6; li = base + 6u; }
                if (v7 > lm) { lm = v7; li = base + 7u; }
            }
        }
        float denom = psum;
        if (denom < clamp_min) denom = clamp_min;
        if (denom > clamp_max) denom = clamp_max;
        float inv = 1.0f / denom;
        if (lane < k_top) {
            ir[lane] = (i32)out_i;
            pr[lane] = out_v * inv;
            if (do_grp) {
                u32 pi = tok * k_top + lane;
                lds_gk[pi] = out_i;
                lds_gp[pi] = (tok << 16) | lane;
            }
        }
    }
    BARRIER();
    if (do_grp) {
        if (P <= 32u) {
            if (wid == 0u) {
                u32 key = lds_gk[lane], pair = lds_gp[lane];
                #define W12SP_BSWAP_(K_, J_) do { \
                    u32 ok_ = (u32)__builtin_amdgcn_ds_bpermute((int)((lane ^ (J_)) * 4u), (int)key); \
                    u32 op_ = (u32)__builtin_amdgcn_ds_bpermute((int)((lane ^ (J_)) * 4u), (int)pair); \
                    bool hi_  = (lane & (J_)) != 0u; \
                    bool asc_ = (lane & (K_)) == 0u; \
                    bool wmax_ = (hi_ == asc_); \
                    bool gt_  = (key > ok_) || (key == ok_ && pair > op_); \
                    if (wmax_ ? !gt_ : gt_) { key = ok_; pair = op_; } \
                } while (0)
                W12SP_BSWAP_(2u, 1u);
                W12SP_BSWAP_(4u, 2u); W12SP_BSWAP_(4u, 1u);
                W12SP_BSWAP_(8u, 4u); W12SP_BSWAP_(8u, 2u); W12SP_BSWAP_(8u, 1u);
                W12SP_BSWAP_(16u, 8u); W12SP_BSWAP_(16u, 4u); W12SP_BSWAP_(16u, 2u); W12SP_BSWAP_(16u, 1u);
                W12SP_BSWAP_(32u, 16u); W12SP_BSWAP_(32u, 8u); W12SP_BSWAP_(32u, 4u); W12SP_BSWAP_(32u, 2u); W12SP_BSWAP_(32u, 1u);
                #undef W12SP_BSWAP_
                lds_gk[lane] = key;
                lds_gp[lane] = pair;
                WAVE_LDS_SYNC();
            }
        } else {
            #pragma clang loop unroll(disable)
            for (u32 ks = 2u; ks <= 128u; ks <<= 1) {
                #pragma clang loop unroll(disable)
                for (u32 js = ks >> 1; js > 0u; js >>= 1) {
                    u32 ixj = tid ^ js;
                    if (ixj > tid) {
                        u32 ka = lds_gk[tid], kb = lds_gk[ixj];
                        u32 pa = lds_gp[tid], pb = lds_gp[ixj];
                        bool asc = ((tid & ks) == 0u);
                        bool swp = asc ? (ka > kb || (ka == kb && pa > pb))
                                       : (ka < kb || (ka == kb && pa < pb));
                        if (swp) {
                            lds_gk[tid] = kb; lds_gk[ixj] = ka;
                            lds_gp[tid] = pb; lds_gp[ixj] = pa;
                        }
                    }
                    BARRIER();
                }
            }
        }
        if (tid == 0u) {
            u32 nt = 0u, nvalid = 0u, ii = 0u;
            #pragma clang loop unroll(disable)
            while (ii < P) {
                u32 k0 = lds_gk[ii];
                i32 exp_id = (k0 == 0x7ffffffeu) ? -1 : (i32)k0;
                u32 cnt = 1u;
                u32 q0 = lds_gp[ii];
                u32 q1 = q0, q2 = q0, q3 = q0;
                if (ii + 1u < P && lds_gk[ii + 1u] == k0) { q1 = lds_gp[ii + 1u]; cnt = 2u; }
                if (cnt == 2u && ii + 2u < P && lds_gk[ii + 2u] == k0) { q2 = lds_gp[ii + 2u]; cnt = 3u; }
                if (cnt == 3u && ii + 3u < P && lds_gk[ii + 3u] == k0) { q3 = lds_gp[ii + 3u]; cnt = 4u; }
                u32 tb = 4u + nt * 6u;
                tasks_buf[tb + 0u] = (u32)exp_id;
                tasks_buf[tb + 1u] = cnt;
                tasks_buf[tb + 2u] = q0;
                tasks_buf[tb + 3u] = q1;
                tasks_buf[tb + 4u] = q2;
                tasks_buf[tb + 5u] = q3;
                ++nt;
                if (exp_id >= 0) ++nvalid;
                ii += cnt;
            }
            tasks_buf[0] = nt;
            tasks_buf[1] = nvalid;
        }
    }
    if (tid == 0u) {
        __atomic_store_n((__attribute__((address_space(1))) u32 *)sync, 0u, __ATOMIC_RELAXED);
        __atomic_thread_fence(__ATOMIC_RELEASE);
    }
"""

    for mmax in (8,):
        rt_lds_decls = (
            f"    __attribute__((address_space(3), aligned(16))) static float lds_r[{4 * mmax}];\n"
            f"    __attribute__((address_space(3), aligned(16))) static u32 lds_gk[128];\n"
            f"    __attribute__((address_space(3), aligned(16))) static u32 lds_gp[128];\n"
            f"    __attribute__((address_space(3))) static u32 lds_last;"
        )
        rt_bp = "\n".join(
            f"    const float * bp{t} = (const float *)(b + (u64)({t}u < m ? {t}u : 0u) * b_nb1); float acc{t} = 0.0f;"
            for t in range(mmax)
        )
        # Single-barrier Warp-0 logits store + release fence + sync atomic!
        rt_red_sync = "\n".join(f"    acc{t} = mv_warp_sum_dpp_(acc{t});" for t in range(mmax)) + "\n    if (lane == 0u) {\n" + "\n".join(
            f"        lds_r[wid * {mmax}u + {t}u] = acc{t};" for t in range(mmax)
        ) + f"""
    }}
    BARRIER();
    if (wid == 0u) {{
        if (lane < m) {{
            float val = (lds_r[lane] + lds_r[{mmax}u + lane]) + (lds_r[{2*mmax}u + lane] + lds_r[{3*mmax}u + lane]);
            *(float *)((u8 *)logits + (u64)lane * l_nb1 + (u64)row * 4u) = val;
        }}
        __atomic_thread_fence(__ATOMIC_RELEASE);
        if (lane == 0u) {{
            u32 old = __atomic_fetch_add((__attribute__((address_space(1))) u32 *)sync, 1u, __ATOMIC_RELEASE);
            lds_last = (old == num_wgs - 1u) ? 1u : 0u;
        }}
    }}"""
        # 8A) k_sp_mega_router_zip3_k2048_m*_slc removed (handled by generic k_sp_mega_router_zip3_m8_slc)
        # 8B) Generic-K ZipBF16-3 Router + TopK + Grouping
        body_rt_z3 = f"""{rt_lds_decls}
    const u32 tid  = LID_X();
    const u32 lane = tid & 31u;
    const u32 wid  = uni_u32_(tid >> 5);
    const u32 row  = uni_u32_(WG_X());
    if (row >= n_exp) return;
{rt_bp}
    const u32 nsteps = k >> 8;
    const u32 s_rot  = (nsteps >= 8u) ? ((row * 3u) & 7u) : 0u;
    u32 pal_lo, pal_hi;
    w12sp_load_pal3_(zbuf, &pal_lo, &pal_hi);
    const u32 w_lo   = ((lane * 3u) >> 2) * 4u;
    const u32 w_hi   = (w_lo < 92u) ? (w_lo + 4u) : 92u;
    const u32 b_sh   = ((lane * 3u) & 3u) * 8u;
    const u32 sm_off = lane * 8u;
    const u32 ex_off = (lane < 24u) ? (256u + lane * 4u) : 256u;
    const u8 * arow  = zbuf + 256u + (u64)row * row_stride;
    __amdgpu_buffer_rsrc_t rr = w12sp_buf_rsrc_(arow, (u32)(nsteps * 352u));
    const u32 row_ebase = ((const u32 *)(zbuf + esc_off_byte))[row];
    const u16 * rel_off = (const u16 *)(zbuf + esc_off_byte + (u64)n_exp * 4u) + (u64)row * (u64)(nsteps + 1u);
    const u8 * esc_row  = zbuf + esc_dat_byte + (u64)row_ebase;
    #pragma clang loop unroll(disable)
    for (u32 s = wid; s < nsteps; s += 4u) {{
        u32 sc_ = s + s_rot; if (sc_ >= nsteps) sc_ -= nsteps;
        u32 toff = sc_ * 352u;
        u32x2 sm_c = w12sp_ld_c_b64_(rr, toff + sm_off);
        u32   ex_c = w12sp_ld_c_b32_(rr, toff + ex_off);
        u32   e0_c = (u32)rel_off[sc_];
        u32   ne_c = (u32)rel_off[sc_ + 1u] - e0_c;
        u32   eb_c = ne_c ? (u32)esc_row[(lane < ne_c) ? (e0_c + lane) : e0_c] : 0u;
        f32x4 wa_, wb_;
        w12sp_zip3_unpack8_(sm_c, ex_c, pal_lo, pal_hi, w_lo, w_hi, b_sh, ne_c, eb_c, esc_row + e0_c, &wa_, &wb_);
        u32 kb_ = (sc_ * 32u + lane) * 8u;
{glb_dot8_all(mmax, "kb_")}
    }}
{rt_red_sync}
{w12sp_router_tail}
"""
        out.append(emit_kernel(f"k_sp_mega_router_zip3_m{mmax}_slc", rt_z3_params, body_rt_z3, occ16_128))

        # 8C) Plain BF16 & Raw F32 Router + TopK + Grouping
        rt_tail1 = "\n".join(f"            acc{t} += fv_ * bp{t}[kk];" for t in range(mmax))
        body_rt_bf16 = f"""{rt_lds_decls}
    const u32 tid  = LID_X();
    const u32 lane = tid & 31u;
    const u32 wid  = uni_u32_(tid >> 5);
    const u32 row  = uni_u32_(WG_X());
    if (row >= n_exp) return;
    const u8 * arow = a + (u64)row * a_nb1;
{rt_bp}
    const u32 nsteps = k >> 8;
    const u32 s_rot  = (nsteps >= 8u) ? ((row * 3u) & 7u) : 0u;
    __amdgpu_buffer_rsrc_t r_a = w12sp_buf_rsrc_(arow, k * 2u);
    u32 s = wid;
    if (s < nsteps) {{
        u32 sc_ = s + s_rot; if (sc_ >= nsteps) sc_ -= nsteps;
        u32 i_c = sc_ * 32u + lane;
        u32x4 w_c = w12sp_ld_c_b128_(r_a, i_c * 16u);
        #pragma clang loop unroll(disable)
        for (s += 4u; s < nsteps; s += 4u) {{
            u32 sn_ = s + s_rot; if (sn_ >= nsteps) sn_ -= nsteps;
            u32 i_n = sn_ * 32u + lane;
            u32x4 w_n = w12sp_ld_c_b128_(r_a, i_n * 16u);
            f32x4 wa_ = {{ bf16_to_f32((u16)w_c[0]), bf16_to_f32((u16)(w_c[0] >> 16)), bf16_to_f32((u16)w_c[1]), bf16_to_f32((u16)(w_c[1] >> 16)) }};
            f32x4 wb_ = {{ bf16_to_f32((u16)w_c[2]), bf16_to_f32((u16)(w_c[2] >> 16)), bf16_to_f32((u16)w_c[3]), bf16_to_f32((u16)(w_c[3] >> 16)) }};
            u32 kb_ = i_c * 8u;
{glb_dot8_all(mmax, "kb_")}
            i_c = i_n; w_c = w_n;
        }}
        f32x4 wa_ = {{ bf16_to_f32((u16)w_c[0]), bf16_to_f32((u16)(w_c[0] >> 16)), bf16_to_f32((u16)w_c[1]), bf16_to_f32((u16)(w_c[1] >> 16)) }};
        f32x4 wb_ = {{ bf16_to_f32((u16)w_c[2]), bf16_to_f32((u16)(w_c[2] >> 16)), bf16_to_f32((u16)w_c[3]), bf16_to_f32((u16)(w_c[3] >> 16)) }};
        u32 kb_ = i_c * 8u;
{glb_dot8_all(mmax, "kb_")}
    }}
    if (wid == 0u) {{
        for (u32 kk = (nsteps << 8) + lane; kk < k; kk += 32u) {{
            float fv_ = bf16_to_f32(w12sp_ld_c_b16_(r_a, kk * 2u));
{rt_tail1}
        }}
    }}
{rt_red_sync}
{w12sp_router_tail}
"""
        # k_sp_mega_router_bf16_m8_slc removed (unfused)

        rt_f32_fma4 = "\n".join(
            f"        {{ f32x4 bt_ = *(const f32x4 *)(bp{t} + kb_); "
            f"acc{t} += f0_*bt_[0] + f1_*bt_[1] + f2_*bt_[2] + f3_*bt_[3]; }}"
            for t in range(mmax)
        )
        body_rt_f32 = f"""{rt_lds_decls}
    const u32 tid  = LID_X();
    const u32 lane = tid & 31u;
    const u32 wid  = uni_u32_(tid >> 5);
    const u32 row  = uni_u32_(WG_X());
    if (row >= n_exp) return;
    const u8 * arow = a + (u64)row * a_nb1;
{rt_bp}
    const u32 nsteps = k >> 7;
    const u32 s_rot  = (nsteps >= 8u) ? ((row * 3u) & 7u) : 0u;
    __amdgpu_buffer_rsrc_t r_a = w12sp_buf_rsrc_(arow, k * 4u);
    u32 s = wid;
    if (s < nsteps) {{
        u32 sc_ = s + s_rot; if (sc_ >= nsteps) sc_ -= nsteps;
        u32 i_c = sc_ * 32u + lane;
        u32x4 w_c = w12sp_ld_c_b128_(r_a, i_c * 16u);
        #pragma clang loop unroll(disable)
        for (s += 4u; s < nsteps; s += 4u) {{
            u32 sn_ = s + s_rot; if (sn_ >= nsteps) sn_ -= nsteps;
            u32 i_n = sn_ * 32u + lane;
            u32x4 w_n = w12sp_ld_c_b128_(r_a, i_n * 16u);
            u32 kb_ = i_c * 4u;
            float f0_ = u32_as_f32_(w_c[0]), f1_ = u32_as_f32_(w_c[1]), f2_ = u32_as_f32_(w_c[2]), f3_ = u32_as_f32_(w_c[3]);
{rt_f32_fma4}
            i_c = i_n; w_c = w_n;
        }}
        u32 kb_ = i_c * 4u;
        float f0_ = u32_as_f32_(w_c[0]), f1_ = u32_as_f32_(w_c[1]), f2_ = u32_as_f32_(w_c[2]), f3_ = u32_as_f32_(w_c[3]);
{rt_f32_fma4}
    }}
    if (wid == 0u) {{
        for (u32 kk = (nsteps << 7) + lane; kk < k; kk += 32u) {{
            float fv_ = u32_as_f32_(w12sp_ld_c_b32_(r_a, kk * 4u));
{rt_tail1}
        }}
    }}
{rt_red_sync}
{w12sp_router_tail}
"""
        # k_sp_mega_router_f32_m8_slc removed (unfused)

    return out

# === WAVE-13C UNIVERSAL MXFP4 ENGINE END ===

# === WAVE-13E: UNIVERSAL Q8_0 MV1 / M=2..8 / LARGE-N LM_HEAD KERNELS START ===
def emit_w13e_q8_mv_lmhead_kernels():
    out = []
    occ_128 = "amdgpu_flat_work_group_size(128, 128), amdgpu_waves_per_eu(8, 16)"
    occ_128_u2 = "amdgpu_flat_work_group_size(128, 128), amdgpu_waves_per_eu(4, 16)"
    occ_192 = "amdgpu_flat_work_group_size(192, 192), amdgpu_waves_per_eu(6, 12)"
    occ_256 = "amdgpu_flat_work_group_size(256, 256), amdgpu_waves_per_eu(8, 16)"

    out.append(r"""
/* === WAVE-13E: UNIVERSAL Q8_0 MV1 / M=2..8 / LARGE-N LM_HEAD HELPERS === */
typedef int w13e_i32x2 __attribute__((ext_vector_type(2)));
typedef int w13e_i32x4 __attribute__((ext_vector_type(4)));

static inline __amdgpu_buffer_rsrc_t w13e_buf_rsrc_(const void * p, u32 nbytes) {
    return __builtin_amdgcn_make_buffer_rsrc(
        (__attribute__((address_space(1))) void *)(u64)p,
        0, nbytes, 0x31004000u);
}
static inline u32x4 w13e_ld_slc_b128_(__amdgpu_buffer_rsrc_t r, u32 voff) {
    union { w13e_i32x4 iv; u32x4 uv; } u;
    u.iv = __builtin_amdgcn_raw_buffer_load_b128(r, (int)voff, 0, 4);
    return u.uv;
}
static inline u32x2 w13e_ld_slc_b64_(__amdgpu_buffer_rsrc_t r, u32 voff) {
    union { w13e_i32x2 iv; u32x2 uv; } u;
    u.iv = __builtin_amdgcn_raw_buffer_load_b64(r, (int)voff, 0, 4);
    return u.uv;
}
static inline u16 w13e_ld_slc_b16_(__amdgpu_buffer_rsrc_t r, u32 voff) {
    return (u16)__builtin_amdgcn_raw_buffer_load_b16(r, (int)voff, 0, 4);
}
static inline u32x4 w13e_ld_c_b128_(__amdgpu_buffer_rsrc_t r, u32 voff) {
    union { w13e_i32x4 iv; u32x4 uv; } u;
    u.iv = __builtin_amdgcn_raw_buffer_load_b128(r, (int)voff, 0, 0);
    return u.uv;
}
static inline u32x2 w13e_ld_c_b64_(__amdgpu_buffer_rsrc_t r, u32 voff) {
    union { w13e_i32x2 iv; u32x2 uv; } u;
    u.iv = __builtin_amdgcn_raw_buffer_load_b64(r, (int)voff, 0, 0);
    return u.uv;
}
static inline u16 w13e_ld_c_b16_(__amdgpu_buffer_rsrc_t r, u32 voff) {
    return (u16)__builtin_amdgcn_raw_buffer_load_b16(r, (int)voff, 0, 0);
}
#define w13e_ld_rt_b128_(r, o) w13e_ld_slc_b128_((r), (o))
#define w13e_ld_rt_b64_(r, o)  w13e_ld_slc_b64_((r), (o))
#define w13e_ld_rt_b16_(r, o)  w13e_ld_slc_b16_((r), (o))
static inline u32 w13e_dpp_q0_u32_(u32 v) {
    return (u32)__builtin_amdgcn_mov_dpp((int)v, 0x00, 0xf, 0xf, 1);
}

static inline void w13e_warp_sum4_dpp_(float * o0, float * o1, float * o2, float * o3,
                                       float v0, float v1, float v2, float v3) {
    float t0, t1, t2, t3;
    __asm__("v_add_f32_dpp %0, %1, %1 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf" : "=v"(t0) : "v"(v0));
    __asm__("v_add_f32_dpp %0, %1, %1 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf" : "=v"(t1) : "v"(v1));
    __asm__("v_add_f32_dpp %0, %1, %1 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf" : "=v"(t2) : "v"(v2));
    __asm__("v_add_f32_dpp %0, %1, %1 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf" : "=v"(t3) : "v"(v3));
    __asm__("v_add_f32_dpp %0, %1, %1 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf" : "=v"(v0) : "v"(t0));
    __asm__("v_add_f32_dpp %0, %1, %1 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf" : "=v"(v1) : "v"(t1));
    __asm__("v_add_f32_dpp %0, %1, %1 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf" : "=v"(v2) : "v"(t2));
    __asm__("v_add_f32_dpp %0, %1, %1 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf" : "=v"(v3) : "v"(t3));
    __asm__("v_add_f32_dpp %0, %1, %1 row_half_mirror row_mask:0xf bank_mask:0xf" : "=v"(t0) : "v"(v0));
    __asm__("v_add_f32_dpp %0, %1, %1 row_half_mirror row_mask:0xf bank_mask:0xf" : "=v"(t1) : "v"(v1));
    __asm__("v_add_f32_dpp %0, %1, %1 row_half_mirror row_mask:0xf bank_mask:0xf" : "=v"(t2) : "v"(v2));
    __asm__("v_add_f32_dpp %0, %1, %1 row_half_mirror row_mask:0xf bank_mask:0xf" : "=v"(t3) : "v"(v3));
    __asm__("v_add_f32_dpp %0, %1, %1 row_mirror row_mask:0xf bank_mask:0xf" : "=v"(v0) : "v"(t0));
    __asm__("v_add_f32_dpp %0, %1, %1 row_mirror row_mask:0xf bank_mask:0xf" : "=v"(v1) : "v"(t1));
    __asm__("v_add_f32_dpp %0, %1, %1 row_mirror row_mask:0xf bank_mask:0xf" : "=v"(v2) : "v"(t2));
    __asm__("v_add_f32_dpp %0, %1, %1 row_mirror row_mask:0xf bank_mask:0xf" : "=v"(v3) : "v"(t3));
    __asm__("v_permlanex16_b32 %0, %1, 0, 0" : "=v"(t0) : "v"(v0));
    __asm__("v_permlanex16_b32 %0, %1, 0, 0" : "=v"(t1) : "v"(v1));
    __asm__("v_permlanex16_b32 %0, %1, 0, 0" : "=v"(t2) : "v"(v2));
    __asm__("v_permlanex16_b32 %0, %1, 0, 0" : "=v"(t3) : "v"(v3));
    *o0 = v0 + t0;
    *o1 = v1 + t1;
    *o2 = v2 + t2;
    *o3 = v3 + t3;
}

/* Fast 4x u8->f32 dot product via direct hardware v_cvt_f32_ubyte0..3. */
static inline __attribute__((always_inline)) float w13e_dot4_u8_(u32 u, f32x4 v) {
    float f0, f1, f2, f3;
    __asm__("v_cvt_f32_ubyte0 %0, %1" : "=v"(f0) : "v"(u));
    __asm__("v_cvt_f32_ubyte1 %0, %1" : "=v"(f1) : "v"(u));
    __asm__("v_cvt_f32_ubyte2 %0, %1" : "=v"(f2) : "v"(u));
    __asm__("v_cvt_f32_ubyte3 %0, %1" : "=v"(f3) : "v"(u));
    return (f0 * v[0] + f1 * v[1]) + (f2 * v[2] + f3 * v[3]);
}

/* Streamed 4-VGPR-at-a-time 16-elem Q8_0 dot product (55 VGPRs -> max occupancy). */
static inline float w13e_dot16_r1_(u32x4 q, const float * bp) {
    float s = 0.0f, bsum = 0.0f;
    #pragma unroll
    for (u32 w = 0u; w < 4u; ++w) {
        f32x4 v = *(const f32x4 *)(bp + w * 4u);
        s += dot4_u8_f32x4_(q[w] ^ 0x80808080u, v);
        bsum += (v[0] + v[1]) + (v[2] + v[3]);
    }
    return s - 128.0f * bsum;
}
""")

    mv_params = ["const u8 * a", "const u8 * b", "u8 * c", "const float * add_p",
                 "u32 n", "u32 k", "u64 a_nb1", "u64 c_nb0"]
    mm_params = [
        "const u8 * a", "const u8 * b", "u8 * c", "const float * add_p",
        "u32 n", "u32 m", "u32 k", "u32 batch2", "u32 r2", "u32 r3",
        "u64 a_nb1", "u64 a_nb2", "u64 a_nb3",
        "u64 b_nb1", "u64 b_nb2", "u64 b_nb3",
        "u64 c_nb0", "u64 c_nb1", "u64 c_nb2", "u64 c_nb3",
        "u32 add_stride_m"
    ]
    batch_setup = r"""    const u32 bz = uni_u32_(WG_Z());
    u32 ib2 = 0u, ib3 = 0u, ia2 = 0u, ia3 = 0u;
    if (bz != 0u) {
        ib2 = uni_u32_(bz % batch2);
        ib3 = uni_u32_(bz / batch2);
        ia2 = uni_u32_(ib2 / r2);
        ia3 = uni_u32_(ib3 / r3);
    }
    const u8 * b_b = b + (u64)ib2 * b_nb2 + (u64)ib3 * b_nb3;
    u8 * c_b       = c + (u64)ib2 * c_nb2 + (u64)ib3 * c_nb3;"""

    def emit_w13e_2way(name, kparams, body_aos, body_soa, attrs):
        lds_s, exec_aos = _split_lds_and_exec(body_aos)
        _, exec_soa = _split_lds_and_exec(body_soa)
        prefix = (lds_s + "\n") if lds_s else ""
        full_body = f"""{prefix}    if ((kfd_slc & 2u) != 0u) {{
{exec_soa}
    }} else {{
{exec_aos}
    }}"""
        return emit_kernel(name, kparams + ["u32 kfd_slc"], full_body, attrs)

    def _w13e_q8_setup(is_soa, row_expr="row", size_guard=None):
        if is_soa:
            q_add_s = (
                f"    const u32 _rg = {row_expr};\n"
                f"    const u32 rt = uni_u32_(_rg >> 4);\n"
                f"    const u32 rl = uni_u32_(_rg & 15u);\n"
                f"    const u32 rl_q = rl * 64u + g2 * 16u;\n"
                f"    const u32 rl_d = 1024u + rl * 4u;"
            )
            sz = f"({size_guard}) ? rt_bytes : 0u" if size_guard else "rt_bytes"
            init_s = (
                f"    const u32 rt_bytes = (k >> 6) * 1088u;\n"
                f"    __amdgpu_buffer_rsrc_t ra = w13e_buf_rsrc_(a + (u64)rt * (u64)rt_bytes, {sz});"
            )
            def ld_dq(d_var, q_var, idx_var, csfx, decl=True):
                pre = f"u32x4 {q_var} = {{0u, 0u, 0u, 0u}}; u16 {d_var} = 0u;\n                " if decl else ""
                return (
                    f"{pre}{{ u32 _t = (({idx_var}) >> 1) * 1088u, _s = ({idx_var}) & 1u; "
                    f"{q_var} = w13e_ld_{csfx}_b128_(ra, _t + rl_q + _s * 32u); "
                    f"{d_var} = w13e_ld_{csfx}_b16_(ra, _t + rl_d + _s * 2u); }}"
                )
            return q_add_s, init_s, ld_dq
        else:
            q_add_s = "    const u32 q_add   = 2u + g2 * 16u;"
            sz = f"({size_guard}) ? (nblocks * 34u) : 0u" if size_guard else "nblocks * 34u"
            init_s = f"    __amdgpu_buffer_rsrc_t ra = w13e_buf_rsrc_(a + (u64)({row_expr}) * a_nb1, {sz});"
            def ld_dq(d_var, q_var, idx_var, csfx, decl=True):
                pre = f"u32x4 {q_var} = {{0u, 0u, 0u, 0u}}; u16 {d_var} = 0u;\n                " if decl else ""
                return (
                    f"{pre}{{ u32 _o = ({idx_var}) * 34u; "
                    f"{q_var} = w13e_ld_{csfx}_b128_(ra, _o + q_add); "
                    f"{d_var} = w13e_ld_{csfx}_b16_(ra, _o); }}"
                )
            return q_add_s, init_s, ld_dq

    def _w13e_kloop(ld_dq, csfx, ind="        "):
        return f"""{ind}if (w_blocks <= 16u) {{
{ind}    const u32 i_t = b_start + bi_l;
{ind}    if (i_t < b_end) {{
{ind}        const float * bp_t = bf + (u64)i_t * 32u + b_off;
{ind}        f32x4 v0 = *(const f32x4 *)(bp_t + 0u);
{ind}        f32x4 v1 = *(const f32x4 *)(bp_t + 4u);
{ind}        f32x4 v2 = *(const f32x4 *)(bp_t + 8u);
{ind}        f32x4 v3 = *(const f32x4 *)(bp_t + 12u);
{ind}        __builtin_amdgcn_sched_barrier(0);
{ind}        {ld_dq('d_t', 'q_t', 'i_t', csfx)}
{ind}        __builtin_amdgcn_sched_barrier(0);
{ind}        float bsum = (((v0[0] + v0[1]) + (v0[2] + v0[3]))
{ind}                    + ((v1[0] + v1[1]) + (v1[2] + v1[3])))
{ind}                   + (((v2[0] + v2[1]) + (v2[2] + v2[3]))
{ind}                    + ((v3[0] + v3[1]) + (v3[2] + v3[3])));
{ind}        __builtin_amdgcn_sched_barrier(0);
{ind}        float dot_ = (w13e_dot4_u8_(q_t[0] ^ 0x80808080u, v0)
{ind}                    + w13e_dot4_u8_(q_t[1] ^ 0x80808080u, v1))
{ind}                   + (w13e_dot4_u8_(q_t[2] ^ 0x80808080u, v2)
{ind}                    + w13e_dot4_u8_(q_t[3] ^ 0x80808080u, v3));
{ind}        acc += fp16_to_f32(d_t) * (dot_ - 128.0f * bsum);
{ind}    }}
{ind}}} else {{
{ind}    const u32 b_tail = b_start + (w_full << 4) + bi_l;
{ind}    const bool has_t = (b_tail < b_end);
{ind}    u32 i_c = b_start + bi_l;
{ind}    {ld_dq('d_c', 'q_c', 'i_c', csfx)}
{ind}    #pragma clang loop unroll(disable)
{ind}    for (u32 s = 1u; s < w_full; ++s) {{
{ind}        const float * bp_c = bf + (u64)i_c * 32u + b_off;
{ind}        f32x4 v0 = *(const f32x4 *)(bp_c + 0u);
{ind}        f32x4 v1 = *(const f32x4 *)(bp_c + 4u);
{ind}        f32x4 v2 = *(const f32x4 *)(bp_c + 8u);
{ind}        f32x4 v3 = *(const f32x4 *)(bp_c + 12u);
{ind}        __builtin_amdgcn_sched_barrier(0);
{ind}        u32 i_n = b_start + (s << 4) + bi_l;
{ind}        {ld_dq('d_n', 'q_n', 'i_n', csfx)}
{ind}        __builtin_amdgcn_sched_barrier(0);
{ind}        float bsum = (((v0[0] + v0[1]) + (v0[2] + v0[3]))
{ind}                    + ((v1[0] + v1[1]) + (v1[2] + v1[3])))
{ind}                   + (((v2[0] + v2[1]) + (v2[2] + v2[3]))
{ind}                    + ((v3[0] + v3[1]) + (v3[2] + v3[3])));
{ind}        float dot_ = (w13e_dot4_u8_(q_c[0] ^ 0x80808080u, v0)
{ind}                    + w13e_dot4_u8_(q_c[1] ^ 0x80808080u, v1))
{ind}                   + (w13e_dot4_u8_(q_c[2] ^ 0x80808080u, v2)
{ind}                    + w13e_dot4_u8_(q_c[3] ^ 0x80808080u, v3));
{ind}        acc += fp16_to_f32(d_c) * (dot_ - 128.0f * bsum);
{ind}        i_c = i_n; d_c = d_n; q_c = q_n;
{ind}    }}
{ind}    const float * bp_c = bf + (u64)i_c * 32u + b_off;
{ind}    f32x4 v0 = *(const f32x4 *)(bp_c + 0u);
{ind}    f32x4 v1 = *(const f32x4 *)(bp_c + 4u);
{ind}    f32x4 v2 = *(const f32x4 *)(bp_c + 8u);
{ind}    f32x4 v3 = *(const f32x4 *)(bp_c + 12u);
{ind}    __builtin_amdgcn_sched_barrier(0);
{ind}    u32x4 q_t = {{0u, 0u, 0u, 0u}}; u16 d_t = 0u;
{ind}    if (has_t) {{
{ind}        {ld_dq('d_t', 'q_t', 'b_tail', csfx, decl=False)}
{ind}    }}
{ind}    __builtin_amdgcn_sched_barrier(0);
{ind}    float bsum = (((v0[0] + v0[1]) + (v0[2] + v0[3]))
{ind}                + ((v1[0] + v1[1]) + (v1[2] + v1[3])))
{ind}               + (((v2[0] + v2[1]) + (v2[2] + v2[3]))
{ind}                + ((v3[0] + v3[1]) + (v3[2] + v3[3])));
{ind}    float dot_ = (w13e_dot4_u8_(q_c[0] ^ 0x80808080u, v0)
{ind}                + w13e_dot4_u8_(q_c[1] ^ 0x80808080u, v1))
{ind}               + (w13e_dot4_u8_(q_c[2] ^ 0x80808080u, v2)
{ind}                + w13e_dot4_u8_(q_c[3] ^ 0x80808080u, v3));
{ind}    acc += fp16_to_f32(d_c) * (dot_ - 128.0f * bsum);
{ind}    if (has_t) {{
{ind}        const float * bp_t = bf + (u64)b_tail * 32u + b_off;
{ind}        f32x4 t0 = *(const f32x4 *)(bp_t + 0u);
{ind}        f32x4 t1 = *(const f32x4 *)(bp_t + 4u);
{ind}        f32x4 t2 = *(const f32x4 *)(bp_t + 8u);
{ind}        f32x4 t3 = *(const f32x4 *)(bp_t + 12u);
{ind}        float bsum_t = (((t0[0] + t0[1]) + (t0[2] + t0[3]))
{ind}                      + ((t1[0] + t1[1]) + (t1[2] + t1[3])))
{ind}                     + (((t2[0] + t2[1]) + (t2[2] + t2[3]))
{ind}                      + ((t3[0] + t3[1]) + (t3[2] + t3[3])));
{ind}        float dot_t = (w13e_dot4_u8_(q_t[0] ^ 0x80808080u, t0)
{ind}                     + w13e_dot4_u8_(q_t[1] ^ 0x80808080u, t1))
{ind}                    + (w13e_dot4_u8_(q_t[2] ^ 0x80808080u, t2)
{ind}                     + w13e_dot4_u8_(q_t[3] ^ 0x80808080u, t3));
{ind}        acc += fp16_to_f32(d_t) * (dot_t - 128.0f * bsum_t);
{ind}    }}
{ind}}}"""

    # 1) Balanced Split-K 2-warp/row, 2 rows/WG (bx=128, gx=ceil(n/2)): single-burst for k <= 1024 (AoS + R=4 AoSoA)
    def _mk_w13e_sk2(is_soa):
        q_add_s, init_s, ld_dq = _w13e_q8_setup(is_soa, row_expr="row_ok ? row : 0u", size_guard="row_ok")
        return f"""    __attribute__((address_space(3), aligned(16))) static float lds_red[4];
    const u32 lane = LID_X() & 31u;
    const u32 wid  = uni_u32_(LID_X() >> 5);
    const u32 r_loc = wid >> 1;
    const u32 sub   = wid & 1u;
    const u32 row   = uni_u32_(WG_X() * 2u + r_loc);
    const bool row_ok = (row < n);
    const u32 nblocks = k >> 5;
    const u32 b_per_w = (nblocks + 1u) >> 1;
    const u32 b_start = sub * b_per_w;
    const u32 b_end   = (b_start + b_per_w < nblocks) ? (b_start + b_per_w) : nblocks;
    const u32 w_blocks = (b_end > b_start) ? (b_end - b_start) : 0u;
    const u32 w_full  = w_blocks >> 4;
    const u32 bi_l    = lane >> 1;
    const u32 g2      = lane & 1u;
{q_add_s}
    const u32 b_off   = g2 * 16u;
{init_s}
    const float * bf = (const float *)b;
    float acc = 0.0f;
    if (row_ok) {{
        if (__builtin_expect(uni_u32_(kfd_slc & 1u) != 0u, 1)) {{
{_w13e_kloop(ld_dq, 'slc', '            ')}
        }} else {{
{_w13e_kloop(ld_dq, 'c', '            ')}
        }}
    }}
    float wsum = mv_warp_sum_dpp_(acc);
    if (lane == 0u) lds_red[wid] = wsum;
    BARRIER();
    if (sub == 0u && lane == 0u && row_ok) {{
        float res = lds_red[r_loc * 2u] + lds_red[r_loc * 2u + 1u];
        *(float *)(c + (u64)row * c_nb0) = add_p ? (res + add_p[row]) : res;
    }}"""
    out.append(emit_w13e_2way(
        "k_mv_sk2_2l_q8_0", mv_params,
        _mk_w13e_sk2(False), _mk_w13e_sk2(True),
        occ_128))

    def _w13e_q8_setup_legacy(is_soa):
        if is_soa:
            q_add_s = (
                "    const bool use_dlc = ((kfd_slc & 1u) != 0u);\n"
                "    const u32 _rg = row;\n"
                "    const u32 rt = uni_u32_(_rg >> 4);\n"
                "    const u32 rl = uni_u32_(_rg & 15u);\n"
                "    const u32 rl_q = rl * 64u + g2 * 16u;\n"
                "    const u32 rl_d = 1024u + rl * 4u;"
            )
            init_s = (
                "    const u32 rt_bytes = (k >> 6) * 1088u;\n"
                "    __amdgpu_buffer_rsrc_t ra = w13e_buf_rsrc_(a + (u64)rt * (u64)rt_bytes, rt_bytes);"
            )
            def ld_dq(d_var, q_var, idx_var, decl=True):
                pre = f"u16 {d_var} = 0u; u32x4 {q_var} = {{0u, 0u, 0u, 0u}};\n                " if decl else ""
                return (
                    f"{pre}{{ u32 _t = (({idx_var}) >> 1) * 1088u, _s = ({idx_var}) & 1u; "
                    f"u32 _od = _t + rl_d + _s * 2u, _oq = _t + rl_q + _s * 32u; "
                    f"if (__builtin_expect(use_dlc, 1)) {{ "
                    f"{d_var} = w13e_ld_slc_b16_(ra, _od); {q_var} = w13e_ld_slc_b128_(ra, _oq); "
                    f"}} else {{ "
                    f"{d_var} = w13e_ld_c_b16_(ra, _od); {q_var} = w13e_ld_c_b128_(ra, _oq); "
                    f"}} }}"
                )
            def ld_dq2(i0_var, i1_var):
                return (
                    f"u16 d0 = 0u, d1 = 0u; u32x4 q0 = {{0u, 0u, 0u, 0u}}, q1 = {{0u, 0u, 0u, 0u}};\n"
                    f"        {{ u32 _t0 = (({i0_var}) >> 1) * 1088u, _s0 = ({i0_var}) & 1u;\n"
                    f"          u32 _t1 = (({i1_var}) >> 1) * 1088u, _s1 = ({i1_var}) & 1u;\n"
                    f"          u32 _od0 = _t0 + rl_d + _s0 * 2u, _oq0 = _t0 + rl_q + _s0 * 32u;\n"
                    f"          u32 _od1 = _t1 + rl_d + _s1 * 2u, _oq1 = _t1 + rl_q + _s1 * 32u;\n"
                    f"          if (__builtin_expect(use_dlc, 1)) {{\n"
                    f"              d0 = w13e_ld_slc_b16_(ra, _od0); q0 = w13e_ld_slc_b128_(ra, _oq0);\n"
                    f"              d1 = w13e_ld_slc_b16_(ra, _od1); q1 = w13e_ld_slc_b128_(ra, _oq1);\n"
                    f"          }} else {{\n"
                    f"              d0 = w13e_ld_c_b16_(ra, _od0); q0 = w13e_ld_c_b128_(ra, _oq0);\n"
                    f"              d1 = w13e_ld_c_b16_(ra, _od1); q1 = w13e_ld_c_b128_(ra, _oq1);\n"
                    f"          }} }}"
                )
            return q_add_s, init_s, ld_dq, ld_dq2
        else:
            q_add_s = (
                "    const bool use_dlc = ((kfd_slc & 1u) != 0u);\n"
                "    const u32 q_add   = 2u + g2 * 16u;"
            )
            init_s = "    __amdgpu_buffer_rsrc_t ra = w13e_buf_rsrc_(a + (u64)(row) * a_nb1, nblocks * 34u);"
            def ld_dq(d_var, q_var, idx_var, decl=True):
                pre = f"u16 {d_var} = 0u; u32x4 {q_var} = {{0u, 0u, 0u, 0u}};\n                " if decl else ""
                return (
                    f"{pre}{{ u32 _o = ({idx_var}) * 34u; "
                    f"if (__builtin_expect(use_dlc, 1)) {{ "
                    f"{d_var} = w13e_ld_slc_b16_(ra, _o); {q_var} = w13e_ld_slc_b128_(ra, _o + q_add); "
                    f"}} else {{ "
                    f"{d_var} = w13e_ld_c_b16_(ra, _o); {q_var} = w13e_ld_c_b128_(ra, _o + q_add); "
                    f"}} }}"
                )
            def ld_dq2(i0_var, i1_var):
                return (
                    f"u16 d0 = 0u, d1 = 0u; u32x4 q0 = {{0u, 0u, 0u, 0u}}, q1 = {{0u, 0u, 0u, 0u}};\n"
                    f"        {{ u32 _o0 = ({i0_var}) * 34u, _o1 = ({i1_var}) * 34u;\n"
                    f"          if (__builtin_expect(use_dlc, 1)) {{\n"
                    f"              d0 = w13e_ld_slc_b16_(ra, _o0); q0 = w13e_ld_slc_b128_(ra, _o0 + q_add);\n"
                    f"              d1 = w13e_ld_slc_b16_(ra, _o1); q1 = w13e_ld_slc_b128_(ra, _o1 + q_add);\n"
                    f"          }} else {{\n"
                    f"              d0 = w13e_ld_c_b16_(ra, _o0); q0 = w13e_ld_c_b128_(ra, _o0 + q_add);\n"
                    f"              d1 = w13e_ld_c_b16_(ra, _o1); q1 = w13e_ld_c_b128_(ra, _o1 + q_add);\n"
                    f"          }} }}"
                )
            return q_add_s, init_s, ld_dq, ld_dq2

    # 2) Balanced 4-warp Split-K (bx=128, gx=n): 2x-unrolled concurrent A+B (baseline 8573481)
    def _mk_w13e_sk4(is_soa):
        q_add_s, init_s, ld_dq, ld_dq2 = _w13e_q8_setup_legacy(is_soa)
        return f"""    __attribute__((address_space(3), aligned(16))) static float lds_red[4];
    const u32 lane = LID_X() & 31u;
    const u32 wid  = uni_u32_(LID_X() >> 5);
    const u32 row  = uni_u32_(WG_X());
    if (row >= n) return;
    const u32 nblocks = k >> 5;
    const u32 b_per_w = (nblocks + 3u) >> 2;
    const u32 b_start = wid * b_per_w;
    const u32 b_end   = (b_start + b_per_w < nblocks) ? (b_start + b_per_w) : nblocks;
    const u32 w_blocks = (b_end > b_start) ? (b_end - b_start) : 0u;
    const u32 w_full  = w_blocks >> 4;
    const u32 bi_l    = lane >> 1;
    const u32 g2      = lane & 1u;
{q_add_s}
    const u32 b_off   = g2 * 16u;
{init_s}
    const float * bf = (const float *)b;
    float acc = 0.0f;
    u32 s = 0u;
    for (; s + 1u < w_full; s += 2u) {{
        u32 i0 = b_start + (s << 4) + bi_l;
        u32 i1 = b_start + ((s + 1u) << 4) + bi_l;
        {ld_dq2('i0', 'i1')}
        acc += fp16_to_f32(d0) * dot16_i8_f32_(q0, bf + (u64)i0 * 32u + b_off)
             + fp16_to_f32(d1) * dot16_i8_f32_(q1, bf + (u64)i1 * 32u + b_off);
    }}
    const u32 b_tail = b_start + (w_full << 4) + bi_l;
    const bool has_t = (b_tail < b_end);
    if (s < w_full) {{
        u32 i0 = b_start + (s << 4) + bi_l;
        {ld_dq('d0', 'q0', 'i0')}
        u16 dt = 0u; u32x4 qt = {{0u, 0u, 0u, 0u}};
        if (has_t) {{
            {ld_dq('dt', 'qt', 'b_tail', decl=False)}
        }}
        acc += fp16_to_f32(d0) * dot16_i8_f32_(q0, bf + (u64)i0 * 32u + b_off);
        if (has_t) {{
            acc += fp16_to_f32(dt) * dot16_i8_f32_(qt, bf + (u64)b_tail * 32u + b_off);
        }}
    }} else if (has_t) {{
        {ld_dq('dt', 'qt', 'b_tail')}
        acc += fp16_to_f32(dt) * dot16_i8_f32_(qt, bf + (u64)b_tail * 32u + b_off);
    }}
    float wsum = mv_warp_sum_dpp_(acc);
    if (lane == 0u) lds_red[wid] = wsum;
    BARRIER();
    if (LID_X() == 0u) {{
        float res = (lds_red[0] + lds_red[1]) + (lds_red[2] + lds_red[3]);
        *(float *)(c + (u64)row * c_nb0) = add_p ? (res + add_p[row]) : res;
    }}"""
    out.append(emit_w13e_2way(
        "k_mv_sk_2l_q8_0", mv_params,
        _mk_w13e_sk4(False), _mk_w13e_sk4(True),
        occ_128_u2))

    # 3) Balanced Split-K 6-warp/row (bx=192, gx=n): baseline 8573481
    def _mk_w13e_sk6(is_soa):
        q_add_s, init_s, ld_dq, _ = _w13e_q8_setup_legacy(is_soa)
        return f"""    __attribute__((address_space(3), aligned(16))) static float lds_red[6];
    const u32 lane = LID_X() & 31u;
    const u32 wid  = uni_u32_(LID_X() >> 5);
    const u32 row  = uni_u32_(WG_X());
    if (row >= n) return;
    const u32 nblocks = k >> 5;
    const u32 b_per_w = (nblocks + 5u) / 6u;
    const u32 b_start = wid * b_per_w;
    const u32 b_end   = (b_start + b_per_w < nblocks) ? (b_start + b_per_w) : nblocks;
    const u32 w_blocks = (b_end > b_start) ? (b_end - b_start) : 0u;
    const u32 w_full  = w_blocks >> 4;
    const u32 bi_l    = lane >> 1;
    const u32 g2      = lane & 1u;
{q_add_s}
    const u32 b_off   = g2 * 16u;
{init_s}
    const float * bf = (const float *)b;
    float acc = 0.0f;
    const u32 b_tail = b_start + (w_full << 4) + bi_l;
    const bool has_t = (b_tail < b_end);
    if (w_full > 0u) {{
        u32 i_c = b_start + bi_l;
        {ld_dq('d_c', 'q_c', 'i_c')}
        #pragma clang loop unroll(disable)
        for (u32 s = 1u; s < w_full; ++s) {{
            u32 i_n = b_start + (s << 4) + bi_l;
            {ld_dq('d_n', 'q_n', 'i_n')}
            __builtin_amdgcn_sched_barrier(0);
            acc += fp16_to_f32(d_c) * w13e_dot16_r1_(q_c, bf + (u64)i_c * 32u + b_off);
            i_c = i_n; d_c = d_n; q_c = q_n;
        }}
        u16 d_t = 0u; u32x4 q_t = {{0u, 0u, 0u, 0u}};
        if (has_t) {{
            {ld_dq('d_t', 'q_t', 'b_tail', decl=False)}
        }}
        __builtin_amdgcn_sched_barrier(0);
        acc += fp16_to_f32(d_c) * w13e_dot16_r1_(q_c, bf + (u64)i_c * 32u + b_off);
        if (has_t) {{
            acc += fp16_to_f32(d_t) * w13e_dot16_r1_(q_t, bf + (u64)b_tail * 32u + b_off);
        }}
    }} else if (has_t) {{
        {ld_dq('d_t', 'q_t', 'b_tail')}
        acc += fp16_to_f32(d_t) * w13e_dot16_r1_(q_t, bf + (u64)b_tail * 32u + b_off);
    }}
    float wsum = mv_warp_sum_dpp_(acc);
    if (lane == 0u) lds_red[wid] = wsum;
    BARRIER();
    if (LID_X() == 0u) {{
        float res = ((lds_red[0] + lds_red[1]) + (lds_red[2] + lds_red[3])) + (lds_red[4] + lds_red[5]);
        *(float *)(c + (u64)row * c_nb0) = add_p ? (res + add_p[row]) : res;
    }}"""
    out.append(emit_w13e_2way(
        "k_mv_sk6_2l_q8_0", mv_params,
        _mk_w13e_sk6(False), _mk_w13e_sk6(True),
        occ_192))

    # 4) Balanced Split-K 8-warp/row (bx=256, gx=n): B-before-A_next FIFO pipeline + single-burst B-first!
    def _mk_w13e_sk8(is_soa):
        q_add_s, init_s, ld_dq = _w13e_q8_setup(is_soa)
        return f"""    __attribute__((address_space(3), aligned(16))) static float lds_red[8];
    const u32 lane = LID_X() & 31u;
    const u32 wid  = uni_u32_(LID_X() >> 5);
    const u32 row  = uni_u32_(WG_X());
    if (row >= n) return;
    const u32 nblocks = k >> 5;
    const u32 b_per_w = (nblocks + 7u) >> 3;
    const u32 b_start = wid * b_per_w;
    const u32 b_end   = (b_start + b_per_w < nblocks) ? (b_start + b_per_w) : nblocks;
    const u32 w_blocks = (b_end > b_start) ? (b_end - b_start) : 0u;
    const u32 w_full  = w_blocks >> 4;
    const u32 bi_l    = lane >> 1;
    const u32 g2      = lane & 1u;
{q_add_s}
    const u32 b_off   = g2 * 16u;
{init_s}
    const float * bf = (const float *)b;
    float acc = 0.0f;
    if (__builtin_expect(uni_u32_(kfd_slc & 1u) != 0u, 1)) {{
{_w13e_kloop(ld_dq, 'slc', '        ')}
    }} else {{
{_w13e_kloop(ld_dq, 'c', '        ')}
    }}
    float wsum = mv_warp_sum_dpp_(acc);
    if (lane == 0u) lds_red[wid] = wsum;
    BARRIER();
    if (LID_X() == 0u) {{
        float res = ((lds_red[0] + lds_red[1]) + (lds_red[2] + lds_red[3])) + ((lds_red[4] + lds_red[5]) + (lds_red[6] + lds_red[7]));
        *(float *)(c + (u64)row * c_nb0) = add_p ? (res + add_p[row]) : res;
    }}"""
    out.append(emit_w13e_2way(
        "k_mv_sk8_2l_q8_0", mv_params,
        _mk_w13e_sk8(False), _mk_w13e_sk8(True),
        occ_256))

    return out

# === UNIFIED UNIVERSAL MoE ENGINE END ===



# === WAVE-14D: UNIVERSAL QUANTIZED M=1 DECODE & M=2..8 SMALL-M ENGINE START ===
def emit_w14d_mm_mv_allquants_kernels():
    out = []
    occ_128    = "amdgpu_flat_work_group_size(128, 128), amdgpu_waves_per_eu(8, 16)"
    occ_128_hi = "amdgpu_flat_work_group_size(128, 128), amdgpu_waves_per_eu(4, 16)"

    out.append(r"""
/* === WAVE-14D: UNIVERSAL M=1 TRUE-FP32 DUAL-ISSUE & M=2..8 PACKED-FP16 DOT2 ENGINE === */
typedef int w14d_i32x2 __attribute__((ext_vector_type(2)));
typedef int w14d_i32x4 __attribute__((ext_vector_type(4)));

static inline __amdgpu_buffer_rsrc_t w14d_buf_rsrc_(const void * p, u32 nbytes) {
    return __builtin_amdgcn_make_buffer_rsrc(
        (__attribute__((address_space(1))) void *)(u64)p,
        0, nbytes, 0x31004000u);
}
static inline u32x4 w14d_ld_slc_b128_(__amdgpu_buffer_rsrc_t r, u32 voff) {
    union { w14d_i32x4 iv; u32x4 uv; } u;
    u.iv = __builtin_amdgcn_raw_buffer_load_b128(r, (int)voff, 0, 4);
    return u.uv;
}
static inline u32x2 w14d_ld_slc_b64_(__amdgpu_buffer_rsrc_t r, u32 voff) {
    union { w14d_i32x2 iv; u32x2 uv; } u;
    u.iv = __builtin_amdgcn_raw_buffer_load_b64(r, (int)voff, 0, 4);
    return u.uv;
}
static inline u32 w14d_ld_slc_b32_(__amdgpu_buffer_rsrc_t r, u32 voff) {
    return (u32)__builtin_amdgcn_raw_buffer_load_b32(r, (int)voff, 0, 4);
}
static inline u16 w14d_ld_slc_b16_(__amdgpu_buffer_rsrc_t r, u32 voff) {
    return (u16)__builtin_amdgcn_raw_buffer_load_b16(r, (int)voff, 0, 4);
}
static inline u8 w14d_ld_slc_b8_(__amdgpu_buffer_rsrc_t r, u32 voff) {
    return (u8)__builtin_amdgcn_raw_buffer_load_b8(r, (int)voff, 0, 4);
}
static inline u32x4 w14d_ld_c_b128_(__amdgpu_buffer_rsrc_t r, u32 voff) {
    union { w14d_i32x4 iv; u32x4 uv; } u;
    u.iv = __builtin_amdgcn_raw_buffer_load_b128(r, (int)voff, 0, 0);
    return u.uv;
}
static inline u32x2 w14d_ld_c_b64_(__amdgpu_buffer_rsrc_t r, u32 voff) {
    union { w14d_i32x2 iv; u32x2 uv; } u;
    u.iv = __builtin_amdgcn_raw_buffer_load_b64(r, (int)voff, 0, 0);
    return u.uv;
}
static inline u32 w14d_ld_c_b32_(__amdgpu_buffer_rsrc_t r, u32 voff) {
    return (u32)__builtin_amdgcn_raw_buffer_load_b32(r, (int)voff, 0, 0);
}
static inline u16 w14d_ld_c_b16_(__amdgpu_buffer_rsrc_t r, u32 voff) {
    return (u16)__builtin_amdgcn_raw_buffer_load_b16(r, (int)voff, 0, 0);
}
static inline u8 w14d_ld_c_b8_(__amdgpu_buffer_rsrc_t r, u32 voff) {
    return (u8)__builtin_amdgcn_raw_buffer_load_b8(r, (int)voff, 0, 0);
}
#define w14d_ld_rt_b128_(r, o) w14d_ld_slc_b128_((r), (o))
#define w14d_ld_rt_b64_(r, o)  w14d_ld_slc_b64_((r), (o))
#define w14d_ld_rt_b32_(r, o)  w14d_ld_slc_b32_((r), (o))
#define w14d_ld_rt_b16_(r, o)  w14d_ld_slc_b16_((r), (o))
#define w14d_ld_rt_b8_(r, o)   w14d_ld_slc_b8_((r), (o))

static inline u32 w14d_pk_f16_(float a, float b) {
    u32 r;
    __asm__("v_cvt_pkrtz_f16_f32 %0, %1, %2" : "=v"(r) : "v"(a), "v"(b));
    return r;
}
static inline float w14d_dot2_(u32 a, u32 b, float c) {
    __asm__("v_dot2_f32_f16 %0, %1, %2, %0" : "+v"(c) : "v"(a), "v"(b));
    return c;
}
static inline __attribute__((always_inline)) float w14d_dot4_u8_(u32 u, f32x4 v) {
    float f0, f1, f2, f3;
    __asm__("v_cvt_f32_ubyte0 %0, %1" : "=v"(f0) : "v"(u));
    __asm__("v_cvt_f32_ubyte1 %0, %1" : "=v"(f1) : "v"(u));
    __asm__("v_cvt_f32_ubyte2 %0, %1" : "=v"(f2) : "v"(u));
    __asm__("v_cvt_f32_ubyte3 %0, %1" : "=v"(f3) : "v"(u));
    return (f0 * v[0] + f1 * v[1]) + (f2 * v[2] + f3 * v[3]);
}
static inline void w14d_u8x4_f16x2_(u32 u, f16x2 nb, u32 * o01, u32 * o23) {
    union { u32 u; f16x2 h; } a, b;
    a.u = __builtin_amdgcn_perm(0x64646464u, u, 0x04010400u);
    a.h += nb;
    b.u = __builtin_amdgcn_perm(0x64646464u, u, 0x04030402u);
    b.h += nb;
    *o01 = a.u;
    *o23 = b.u;
}
static inline void w14d_u8x4_sgn_f16x2_(u32 g4, u32 s4, u32 * o01, u32 * o23) {
    const f16x2 nb = {(f16)(-1024.0f), (f16)(-1024.0f)};
    union { u32 u; f16x2 h; } a, b;
    a.u = __builtin_amdgcn_perm(0x64646464u, g4, 0x04010400u);
    a.h += nb;
    b.u = __builtin_amdgcn_perm(0x64646464u, g4, 0x04030402u);
    b.h += nb;
    u32 r;
    __asm__("v_mul_u32_u24 %0, %1, 0x00204081" : "=v"(r) : "v"(s4 & 15u));
    u32 s8 = (r & 0x01010101u) << 7;
    *o01 = a.u ^ __builtin_amdgcn_perm(0u, s8, 0x010c000cu);
    *o23 = b.u ^ __builtin_amdgcn_perm(0u, s8, 0x030c020cu);
}
static inline void w14d_pack_f16_mul_u8_sgn_(f16x2 dbv, u32 g4, u32 s4, u32 * o01, u32 * o23) {
    u32 a, b;
    w14d_u8x4_sgn_f16x2_(g4, s4, &a, &b);
    union { u32 u; f16x2 h; } ua, ub;
    ua.u = a; ub.u = b;
    ua.h *= dbv; ub.h *= dbv;
    *o01 = ua.u; *o23 = ub.u;
}
static inline void w14d_pack_f16_fma_i8_(f16x2 dlv, f16x2 ov, u32 g4, u32 * o01, u32 * o23) {
    const f16x2 nb = {(f16)(-1152.0f), (f16)(-1152.0f)};
    u32 a, b;
    w14d_u8x4_f16x2_(g4 ^ 0x80808080u, nb, &a, &b);
    union { u32 u; f16x2 h; } ua, ub;
    ua.u = a; ub.u = b;
    ua.h = dlv * ua.h + ov;
    ub.h = dlv * ub.h + ov;
    *o01 = ua.u; *o23 = ub.u;
}
static inline __attribute__((always_inline)) float w14d_dot4_u8_sgn_(u32 g32, u32 s4, f32x4 b) {
    u32 a01, a23;
    w14d_u8x4_sgn_f16x2_(g32, s4, &a01, &a23);
    float s0 = 0.0f, s1 = 0.0f;
    __asm__("v_fma_mix_f32 %0, %1, %2, %0 op_sel:[0,0,0] op_sel_hi:[1,0,0]" : "+v"(s0) : "v"(a01), "v"(b[0]));
    __asm__("v_fma_mix_f32 %0, %1, %2, %0 op_sel:[1,0,0] op_sel_hi:[1,0,0]" : "+v"(s1) : "v"(a01), "v"(b[1]));
    __asm__("v_fma_mix_f32 %0, %1, %2, %0 op_sel:[0,0,0] op_sel_hi:[1,0,0]" : "+v"(s0) : "v"(a23), "v"(b[2]));
    __asm__("v_fma_mix_f32 %0, %1, %2, %0 op_sel:[1,0,0] op_sel_hi:[1,0,0]" : "+v"(s1) : "v"(a23), "v"(b[3]));
    return s0 + s1;
}
static inline u32 w14d_q5_hb_(u32 h4) {
    u32 r;
    __asm__("v_mul_u32_u24 %0, %1, 0x00204081" : "=v"(r) : "v"(h4));
    return (r & 0x01010101u) << 4;
}
static inline u32 w14d_iq4nl_u8x4_(u32 q4) {
    u32 sel  = q4 & 0x07070707u;
    u32 sb   = (q4 >> 3) & 0x01010101u;
    u32 lo   = __builtin_amdgcn_perm(0x766a5d4fu, 0x3f2d1801u, sel);
    u32 hi7  = __builtin_amdgcn_perm(0x71594535u, 0x26190d01u, sel);
    u32 mask = 0x80808080u - sb;
    return (lo ^ ((lo ^ hi7) & mask)) | (sb << 7);
}
static inline u32 w14d_ksigns7_(u32 s7) {
    return s7 | (((u32)__builtin_popcount(s7) & 1u) << 7);
}
static inline void w14d_unpack_q45_scales_(u32 h1, u32 h2, u32 h3, u32 chunk, u32 sc_sh,
                                           u32 * sc0, u32 * sc1, u32 * m0, u32 * m1) {
    u32 bs = h1 >> sc_sh;
    u32 bm = h2 >> sc_sh;
    u32 bh = h3 >> sc_sh;
    u32 lo_sc0 = bs & 63u,            lo_sc1 = (bs >> 8) & 63u;
    u32 lo_m0  = bm & 63u,            lo_m1  = (bm >> 8) & 63u;
    u32 hi_sc0 = (bh & 15u) | ((bs >> 2) & 48u);
    u32 hi_sc1 = ((bh >> 8) & 15u) | ((bs >> 10) & 48u);
    u32 hi_m0  = ((bh >> 4) & 15u) | ((bm >> 2) & 48u);
    u32 hi_m1  = ((bh >> 12) & 15u) | ((bm >> 10) & 48u);
    u32 hi = (chunk >= 2u);
    *sc0 = hi ? hi_sc0 : lo_sc0;
    *sc1 = hi ? hi_sc1 : lo_sc1;
    *m0  = hi ? hi_m0  : lo_m0;
    *m1  = hi ? hi_m1  : lo_m1;
}
static inline __attribute__((always_inline)) void w14d_unpack_q45_soa_(
    u32 w1, u32 w2, u32 w3, u32 chunk, u32 soa_sh,
    u32 * sc0, u32 * sc1, u32 * m0, u32 * m1) {
    u32 hi = (chunk >= 2u) ? w3 : w2;
    u32 lo = (chunk < 2u) ? w1 : ((chunk == 2u) ? w2 : w3);
    u32 p  = __builtin_amdgcn_alignbit(hi, lo, soa_sh);
    *sc0 = p & 63u;
    *m0  = (p >> 6u) & 63u;
    *sc1 = (p >> 12u) & 63u;
    *m1  = (p >> 18u) & 63u;
}
static inline void w14d_tq1_f32x4_(u32 q, u32 p, float * w0, float * w1, float * w2, float * w3) {
    *w0 = (float)(((u32)(u8)((q & 0xffu) * p) * 3u) >> 8);
    *w1 = (float)(((u32)(u8)(((q >> 8) & 0xffu) * p) * 3u) >> 8);
    *w2 = (float)(((u32)(u8)(((q >> 16) & 0xffu) * p) * 3u) >> 8);
    *w3 = (float)(((u32)(u8)((q >> 24) * p) * 3u) >> 8);
}
static inline void w14d_tq1_f16x2_(u32 q, u32 p, u32 * o01, u32 * o23) {
    u32 t0 = (((u32)(u8)((q & 0xffu) * p) * 3u) >> 8);
    u32 t1 = (((u32)(u8)(((q >> 8) & 0xffu) * p) * 3u) >> 8);
    u32 t2 = (((u32)(u8)(((q >> 16) & 0xffu) * p) * 3u) >> 8);
    u32 t3 = (((u32)(u8)((q >> 24) * p) * 3u) >> 8);
    const f16x2 nb = {(f16)(-1025.0f), (f16)(-1025.0f)};
    union { u32 u; f16x2 h; } a, b;
    a.u = 0x64006400u | t0 | (t1 << 16); a.h += nb;
    b.u = 0x64006400u | t2 | (t3 << 16); b.h += nb;
    *o01 = a.u; *o23 = b.u;
}
static inline void w14d_warp_sum2_dpp_(float * o0, float * o1, float v0, float v1) {
    float t0, t1;
    __asm__("v_add_f32_dpp %0, %1, %1 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf" : "=v"(t0) : "v"(v0));
    __asm__("v_add_f32_dpp %0, %1, %1 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf" : "=v"(t1) : "v"(v1));
    __asm__("v_add_f32_dpp %0, %1, %1 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf" : "=v"(v0) : "v"(t0));
    __asm__("v_add_f32_dpp %0, %1, %1 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf" : "=v"(v1) : "v"(t1));
    __asm__("v_add_f32_dpp %0, %1, %1 row_half_mirror row_mask:0xf bank_mask:0xf" : "=v"(t0) : "v"(v0));
    __asm__("v_add_f32_dpp %0, %1, %1 row_half_mirror row_mask:0xf bank_mask:0xf" : "=v"(t1) : "v"(v1));
    __asm__("v_add_f32_dpp %0, %1, %1 row_mirror row_mask:0xf bank_mask:0xf" : "=v"(v0) : "v"(t0));
    __asm__("v_add_f32_dpp %0, %1, %1 row_mirror row_mask:0xf bank_mask:0xf" : "=v"(v1) : "v"(t1));
    __asm__("v_permlanex16_b32 %0, %1, 0, 0" : "=v"(t0) : "v"(v0));
    __asm__("v_permlanex16_b32 %0, %1, 0, 0" : "=v"(t1) : "v"(v1));
    *o0 = v0 + t0;
    *o1 = v1 + t1;
}
static inline void w14d_warp_sum4_dpp_(float * o0, float * o1, float * o2, float * o3,
                                       float v0, float v1, float v2, float v3) {
    float t0, t1, t2, t3;
    __asm__("v_add_f32_dpp %0, %1, %1 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf" : "=v"(t0) : "v"(v0));
    __asm__("v_add_f32_dpp %0, %1, %1 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf" : "=v"(t1) : "v"(v1));
    __asm__("v_add_f32_dpp %0, %1, %1 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf" : "=v"(t2) : "v"(v2));
    __asm__("v_add_f32_dpp %0, %1, %1 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf" : "=v"(t3) : "v"(v3));
    __asm__("v_add_f32_dpp %0, %1, %1 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf" : "=v"(v0) : "v"(t0));
    __asm__("v_add_f32_dpp %0, %1, %1 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf" : "=v"(v1) : "v"(t1));
    __asm__("v_add_f32_dpp %0, %1, %1 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf" : "=v"(v2) : "v"(t2));
    __asm__("v_add_f32_dpp %0, %1, %1 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf" : "=v"(v3) : "v"(t3));
    __asm__("v_add_f32_dpp %0, %1, %1 row_half_mirror row_mask:0xf bank_mask:0xf" : "=v"(t0) : "v"(v0));
    __asm__("v_add_f32_dpp %0, %1, %1 row_half_mirror row_mask:0xf bank_mask:0xf" : "=v"(t1) : "v"(v1));
    __asm__("v_add_f32_dpp %0, %1, %1 row_half_mirror row_mask:0xf bank_mask:0xf" : "=v"(t2) : "v"(v2));
    __asm__("v_add_f32_dpp %0, %1, %1 row_half_mirror row_mask:0xf bank_mask:0xf" : "=v"(t3) : "v"(v3));
    __asm__("v_add_f32_dpp %0, %1, %1 row_mirror row_mask:0xf bank_mask:0xf" : "=v"(v0) : "v"(t0));
    __asm__("v_add_f32_dpp %0, %1, %1 row_mirror row_mask:0xf bank_mask:0xf" : "=v"(v1) : "v"(t1));
    __asm__("v_add_f32_dpp %0, %1, %1 row_mirror row_mask:0xf bank_mask:0xf" : "=v"(v2) : "v"(t2));
    __asm__("v_add_f32_dpp %0, %1, %1 row_mirror row_mask:0xf bank_mask:0xf" : "=v"(v3) : "v"(t3));
    __asm__("v_permlanex16_b32 %0, %1, 0, 0" : "=v"(t0) : "v"(v0));
    __asm__("v_permlanex16_b32 %0, %1, 0, 0" : "=v"(t1) : "v"(v1));
    __asm__("v_permlanex16_b32 %0, %1, 0, 0" : "=v"(t2) : "v"(v2));
    __asm__("v_permlanex16_b32 %0, %1, 0, 0" : "=v"(t3) : "v"(v3));
    *o0 = v0 + t0;
    *o1 = v1 + t1;
    *o2 = v2 + t2;
    *o3 = v3 + t3;
}
""")

    mv_params = [
        "const u8 * a", "const u8 * b", "u8 * c", "const float * add_p",
        "u32 n", "u32 k", "u64 a_nb1", "u64 c_nb0"
    ]
    sw_params = [
        "const u8 * ag", "const u8 * au", "const u8 * b", "u8 * c",
        "u32 n", "u32 k", "u64 ag_nb1", "u64 au_nb1", "u64 c_nb0"
    ]
    mm_params = [
        "const u8 * a", "const u8 * b", "u8 * c", "const float * add_p",
        "u32 n", "u32 m", "u32 k", "u32 batch2", "u32 r2", "u32 r3",
        "u64 a_nb1", "u64 a_nb2", "u64 a_nb3",
        "u64 b_nb1", "u64 b_nb2", "u64 b_nb3",
        "u64 c_nb0", "u64 c_nb1", "u64 c_nb2", "u64 c_nb3",
        "u32 add_stride_m"
    ]

    def make_specs():
        specs = []

        # V4 HYBRID COMPUTE PRIMITIVES:
        # - M=1 (m_cnt == 1): 100% True-FP32 (v_cvt_f32_ubyte0..3 + v_dual_fmac_f32) +
        #   vmcnt-FIFO-ordered B-before-loads_n -> ZERO vmcnt(0) stalls & 16 waves/SIMD!
        # - M>=2 (m_cnt in {4, 8}): Compact f16x2 (1-instr v_cvt_pkrtz_f16_f32 + v_dot2_f32_f16) ->
        #   HALVES B VGPRs (8 VGPRs at M=4, 16 VGPRs at M=8), ZERO mid-chunk sched_barrier,
        #   1 end-of-chunk sched_barrier -> 60..115 VGPRs & ZERO SPILLS across ALL 19 formats!
        def chunk4_u8(nrows, m_cnt, koff_expr, b_idx, bpre, u32_row_fn, acc_pfx, bsum_pfx=None, nb_val=-1024.0, end_bar=False, use_asm=True):
            dot_fn = "w14d_dot4_u8_" if use_asm else "dot4_u8_f32x4_"
            lines = ["{"]
            if m_cnt == 1 and bpre:
                bv0 = f"_pb{b_idx}"
                if bsum_pfx is not None:
                    lines.append(f"            {bsum_pfx}0 += ({bv0}[0] + {bv0}[1]) + ({bv0}[2] + {bv0}[3]);")
                for r in range(nrows):
                    lines.append(f"            {acc_pfx}{r}_0 += {dot_fn}({u32_row_fn(r)}, {bv0});")
                if end_bar:
                    lines.append("            __builtin_amdgcn_sched_barrier(0);")
            elif m_cnt == 1:
                lines.append(f"            f32x4 _bv0 = *(const f32x4 *)(bf + ({koff_expr}));")
                if bsum_pfx is not None:
                    lines.append(f"            {bsum_pfx}0 += (_bv0[0] + _bv0[1]) + (_bv0[2] + _bv0[3]);")
                for r in range(nrows):
                    lines.append(f"            {acc_pfx}{r}_0 += {dot_fn}({u32_row_fn(r)}, _bv0);")
                if end_bar:
                    lines.append("            __builtin_amdgcn_sched_barrier(0);")
            elif bpre:
                lines.append(f"            const f16x2 _nb = {{(f16)({nb_val}f), (f16)({nb_val}f)}};")
                if bsum_pfx is not None:
                    for t in range(m_cnt):
                        lines.append(f"            {bsum_pfx}{t} = w14d_dot2_(_pb{b_idx}_01_{t}, 0x3c003c00u, {bsum_pfx}{t});")
                        lines.append(f"            {bsum_pfx}{t} = w14d_dot2_(_pb{b_idx}_23_{t}, 0x3c003c00u, {bsum_pfx}{t});")
                for r in range(nrows):
                    lines.append(f"            {{ u32 _wa, _wb; w14d_u8x4_f16x2_({u32_row_fn(r)}, _nb, &_wa, &_wb);")
                    for t in range(m_cnt):
                        lines.append(f"            {acc_pfx}{r}_{t} = w14d_dot2_(_wa, _pb{b_idx}_01_{t}, {acc_pfx}{r}_{t}); "
                                     f"{acc_pfx}{r}_{t} = w14d_dot2_(_wb, _pb{b_idx}_23_{t}, {acc_pfx}{r}_{t});")
                    lines.append("            }")
            else:
                lines.append(f"            const f16x2 _nb = {{(f16)({nb_val}f), (f16)({nb_val}f)}};")
                for t in range(m_cnt):
                    lines.append(f"            f32x4 _bv{t} = *(const f32x4 *)(bp{t} + ({koff_expr}));")
                for t in range(m_cnt):
                    lines.append(f"            u32 _b01_{t} = w14d_pk_f16_(_bv{t}[0], _bv{t}[1]), _b23_{t} = w14d_pk_f16_(_bv{t}[2], _bv{t}[3]);")
                    if bsum_pfx is not None:
                        lines.append(f"            {bsum_pfx}{t} = w14d_dot2_(_b01_{t}, 0x3c003c00u, {bsum_pfx}{t});")
                        lines.append(f"            {bsum_pfx}{t} = w14d_dot2_(_b23_{t}, 0x3c003c00u, {bsum_pfx}{t});")
                for r in range(nrows):
                    lines.append(f"            {{ u32 _wa, _wb; w14d_u8x4_f16x2_({u32_row_fn(r)}, _nb, &_wa, &_wb);")
                    for t in range(m_cnt):
                        lines.append(f"            {acc_pfx}{r}_{t} = w14d_dot2_(_wa, _b01_{t}, {acc_pfx}{r}_{t}); "
                                     f"{acc_pfx}{r}_{t} = w14d_dot2_(_wb, _b23_{t}, {acc_pfx}{r}_{t});")
                    lines.append("            }")
                if m_cnt == 8 or end_bar:
                    lines.append("            __builtin_amdgcn_sched_barrier(0);")
            lines.append("            }")
            return "\n".join(lines)

        def chunk4_sgn(nrows, m_cnt, koff_expr, b_idx, bpre, pair_row_fn, acc_pfx, end_bar=False):
            lines = ["{"]
            if m_cnt == 1 and bpre:
                bv0 = f"_pb{b_idx}"
                for r in range(nrows):
                    g_e, s_e = pair_row_fn(r)
                    lines.append(f"            {acc_pfx}{r}_0 += w14d_dot4_u8_sgn_({g_e}, {s_e}, {bv0});")
                if end_bar:
                    lines.append("            __builtin_amdgcn_sched_barrier(0);")
            elif m_cnt == 1:
                lines.append(f"            f32x4 _bv0 = *(const f32x4 *)(bf + ({koff_expr}));")
                for r in range(nrows):
                    g_e, s_e = pair_row_fn(r)
                    lines.append(f"            {acc_pfx}{r}_0 += w14d_dot4_u8_sgn_({g_e}, {s_e}, _bv0);")
                if end_bar:
                    lines.append("            __builtin_amdgcn_sched_barrier(0);")
            else:
                for t in range(m_cnt):
                    lines.append(f"            f32x4 _bv{t} = *(const f32x4 *)(bp{t} + ({koff_expr}));")
                for t in range(m_cnt):
                    lines.append(f"            u32 _b01_{t} = w14d_pk_f16_(_bv{t}[0], _bv{t}[1]), _b23_{t} = w14d_pk_f16_(_bv{t}[2], _bv{t}[3]);")
                for r in range(nrows):
                    g_e, s_e = pair_row_fn(r)
                    lines.append(f"            {{ u32 _wa, _wb; w14d_u8x4_sgn_f16x2_({g_e}, {s_e}, &_wa, &_wb);")
                    for t in range(m_cnt):
                        lines.append(f"            {acc_pfx}{r}_{t} = w14d_dot2_(_wa, _b01_{t}, {acc_pfx}{r}_{t}); "
                                     f"{acc_pfx}{r}_{t} = w14d_dot2_(_wb, _b23_{t}, {acc_pfx}{r}_{t});")
                    lines.append("            }")
                if m_cnt == 8 or end_bar:
                    lines.append("            __builtin_amdgcn_sched_barrier(0);")
            lines.append("            }")
            return "\n".join(lines)

        def chunk4_tq1(nrows, m_cnt, koff_expr, b_idx, bpre, qp_row_fn, acc_pfx, bsum_pfx, end_bar=False):
            lines = ["{"]
            if m_cnt == 1 and bpre:
                bv0 = f"_pb{b_idx}"
                lines.append(f"            {bsum_pfx}0 += ({bv0}[0] + {bv0}[1]) + ({bv0}[2] + {bv0}[3]);")
                for r in range(nrows):
                    q_e, p_e = qp_row_fn(r)
                    lines.append(f"            {{ float _w0, _w1, _w2, _w3; w14d_tq1_f32x4_({q_e}, {p_e}, &_w0, &_w1, &_w2, &_w3); "
                                 f"{acc_pfx}{r}_0 += _w0 * {bv0}[0] + _w1 * {bv0}[1] + _w2 * {bv0}[2] + _w3 * {bv0}[3]; }}")
            elif m_cnt == 1:
                lines.append(f"            f32x4 _bv0 = *(const f32x4 *)(bf + ({koff_expr}));")
                lines.append(f"            {bsum_pfx}0 += (_bv0[0] + _bv0[1]) + (_bv0[2] + _bv0[3]);")
                for r in range(nrows):
                    q_e, p_e = qp_row_fn(r)
                    lines.append(f"            {{ float _w0, _w1, _w2, _w3; w14d_tq1_f32x4_({q_e}, {p_e}, &_w0, &_w1, &_w2, &_w3); "
                                 f"{acc_pfx}{r}_0 += _w0 * _bv0[0] + _w1 * _bv0[1] + _w2 * _bv0[2] + _w3 * _bv0[3]; }}")
                if end_bar:
                    lines.append("            __builtin_amdgcn_sched_barrier(0);")
            else:
                for t in range(m_cnt):
                    lines.append(f"            f32x4 _bv{t} = *(const f32x4 *)(bp{t} + ({koff_expr}));")
                for t in range(m_cnt):
                    lines.append(f"            u32 _b01_{t} = w14d_pk_f16_(_bv{t}[0], _bv{t}[1]), _b23_{t} = w14d_pk_f16_(_bv{t}[2], _bv{t}[3]);")
                for r in range(nrows):
                    q_e, p_e = qp_row_fn(r)
                    lines.append(f"            {{ u32 _wa, _wb; w14d_tq1_f16x2_({q_e}, {p_e}, &_wa, &_wb);")
                    for t in range(m_cnt):
                        lines.append(f"            {acc_pfx}{r}_{t} = w14d_dot2_(_wa, _b01_{t}, {acc_pfx}{r}_{t}); "
                                     f"{acc_pfx}{r}_{t} = w14d_dot2_(_wb, _b23_{t}, {acc_pfx}{r}_{t});")
                    lines.append("            }")
                if m_cnt == 8 or end_bar:
                    lines.append("            __builtin_amdgcn_sched_barrier(0);")
            lines.append("            }")
            return "\n".join(lines)

        def lds_grid_init(ctype, gname, cnt):
            iters = cnt // 128
            return f"""    __attribute__((address_space(3), aligned(16))) static {ctype} lds_g[{cnt}];
    {{
        const u32 _tid = LID_X();
        #pragma unroll
        for (u32 _gi = 0u; _gi < {iters}u; ++_gi) lds_g[_tid + _gi * 128u] = {gname}[_tid + _gi * 128u];
    }}
    BARRIER();"""

        # ---- 1. Q4_1 (32 elems, 20B — M=2..8 r4 upgrade; M=1 stays on 4x-unrolled k_mv1_q4_1!) ----
        q41_setup = """    const u32 bi_l = lane >> 1;
    const u32 half = lane & 1u;
    const u32 q_add = 4u + half * 8u;
    const u32 b_off = half * 8u;"""
        def q41_decl(r, s): return f"u32 dm{r}_{s} = 0u; u32x2 q{r}_{s} = {{0u, 0u}};"
        def q41_load(r, s, ra, o, ld): return f"dm{r}_{s} = {ld}_b32_({ra}, {o}); q{r}_{s} = {ld}_b64_({ra}, ({o}) + q_add);"
        def q41_asgn(r, d, s): return f"dm{r}_{d} = dm{r}_{s}; q{r}_{d} = q{r}_{s};"
        def q41_comp(nrows, m_cnt, s, kb, bpre=False):
            out_c = ["{"]
            out_c.append(" ".join(f"float _s{r}_{t} = 0.0f;" for r in range(nrows) for t in range(m_cnt)))
            out_c.append(" ".join(f"float _bs{t} = 0.0f;" for t in range(m_cnt)))
            for w in range(2):
                out_c.append(chunk4_u8(nrows, m_cnt, f"({kb}) + {w*4}u", w*2, bpre,
                    lambda r, w=w: f"(q{r}_{s}[{w}] & 0x0f0f0f0fu)", "_s", "_bs", -1024.0))
                out_c.append(chunk4_u8(nrows, m_cnt, f"({kb}) + {16+w*4}u", w*2+1, bpre,
                    lambda r, w=w: f"((q{r}_{s}[{w}] >> 4) & 0x0f0f0f0fu)", "_s", "_bs", -1024.0))
            for r in range(nrows):
                out_c.append(f"float _d{r} = fp16_to_f32((u16)dm{r}_{s}), _m{r} = fp16_to_f32((u16)(dm{r}_{s} >> 16));")
                for t in range(m_cnt):
                    out_c.append(f"acc{r}_{t} += _d{r} * _s{r}_{t} + _m{r} * _bs{t};")
            out_c.append("}")
            return "\n".join(out_c)
        specs.append(dict(tname="q4_1", blk=32, nbytes=20, k_shift=5, step_shift=4, lbn="bi_l",
                          b_offs=(0, 16, 4, 20), lds="", occ=occ_128,
                          setup=q41_setup, decl=q41_decl, load=q41_load, asgn=q41_asgn, comp=q41_comp,
                          m1_rows=2, m4_rows=4, pipe_m1=True, pipe_sw=True, pipe_m4=True, has_m1=False, has_swiglu=False))

        # ---- 2. Q5_0 (32 elems, 22B — M=1 + M=2..8 r4!) ----
        q50_setup = """    const u32 bi_l = lane >> 1;
    const u32 half = lane & 1u;
    const u32 q_add = 6u + half * 8u;
    const u32 b_off = half * 8u;
    const u32 sh_lo = half * 8u;
    const u32 sh_hi = 16u + half * 8u;"""
        def q50_decl(r, s): return f"u32x2 h{r}_{s} = {{0u, 0u}}, q{r}_{s} = {{0u, 0u}};"
        def q50_load(r, s, ra, o, ld): return f"h{r}_{s} = {ld}_b64_({ra}, {o}); q{r}_{s} = {ld}_b64_({ra}, ({o}) + q_add);"
        def q50_asgn(r, d, s): return f"h{r}_{d} = h{r}_{s}; q{r}_{d} = q{r}_{s};"
        def q50_comp(nrows, m_cnt, s, kb, bpre=False):
            out_c = ["{"]
            for r in range(nrows):
                out_c.append(f"u32 _qh{r} = (h{r}_{s}[0] >> 16) | (h{r}_{s}[1] << 16);")
            out_c.append(" ".join(f"float _s{r}_{t} = 0.0f;" for r in range(nrows) for t in range(m_cnt)))
            if m_cnt == 1:
                out_c.append("float _bs0 = 0.0f;")
            bs_p = "_bs" if m_cnt == 1 else None
            for w in range(2):
                out_c.append(chunk4_u8(nrows, m_cnt, f"({kb}) + {w*4}u", w*2, bpre,
                    lambda r, w=w: f"((q{r}_{s}[{w}] & 0x0f0f0f0fu) | w14d_q5_hb_((_qh{r} >> (sh_lo + {w*4}u)) & 15u))",
                    "_s", bs_p, -1040.0))
                out_c.append(chunk4_u8(nrows, m_cnt, f"({kb}) + {16+w*4}u", w*2+1, bpre,
                    lambda r, w=w: f"(((q{r}_{s}[{w}] >> 4) & 0x0f0f0f0fu) | w14d_q5_hb_((_qh{r} >> (sh_hi + {w*4}u)) & 15u))",
                    "_s", bs_p, -1040.0))
            if m_cnt == 1:
                out_c.append("float _b16_0 = 16.0f * _bs0;")
            for r in range(nrows):
                out_c.append(f"float _d{r} = fp16_to_f32((u16)h{r}_{s}[0]);")
                for t in range(m_cnt):
                    if m_cnt == 1:
                        out_c.append(f"acc{r}_0 += _d{r} * (_s{r}_0 - _b16_0);")
                    else:
                        out_c.append(f"acc{r}_{t} += _d{r} * _s{r}_{t};")
            out_c.append("}")
            return "\n".join(out_c)
        specs.append(dict(tname="q5_0", blk=32, nbytes=22, k_shift=5, step_shift=4, lbn="bi_l",
                          b_offs=(0, 16, 4, 20), lds="", occ=occ_128,
                          setup=q50_setup, decl=q50_decl, load=q50_load, asgn=q50_asgn, comp=q50_comp,
                          m1_rows=2, m4_rows=4, pipe_m1=True, pipe_sw=True, pipe_m4=True, has_m1=True, has_swiglu=False))

        # ---- 3. Q5_1 (32 elems, 24B — M=2..8 r4 upgrade; M=1 stays on 4x-unrolled k_mv1_q5_1!) ----
        q51_setup = """    const u32 bi_l = lane >> 1;
    const u32 half = lane & 1u;
    const u32 q_add = 8u + half * 8u;
    const u32 b_off = half * 8u;
    const u32 sh_lo = half * 8u;
    const u32 sh_hi = 16u + half * 8u;"""
        def q51_decl(r, s): return f"u32x2 h{r}_{s} = {{0u, 0u}}, q{r}_{s} = {{0u, 0u}};"
        def q51_load(r, s, ra, o, ld): return f"h{r}_{s} = {ld}_b64_({ra}, {o}); q{r}_{s} = {ld}_b64_({ra}, ({o}) + q_add);"
        def q51_asgn(r, d, s): return f"h{r}_{d} = h{r}_{s}; q{r}_{d} = q{r}_{s};"
        def q51_comp(nrows, m_cnt, s, kb, bpre=False, is_soa=False):
            out_c = ["{"]
            out_c.append(" ".join(f"float _s{r}_{t} = 0.0f;" for r in range(nrows) for t in range(m_cnt)))
            out_c.append(" ".join(f"float _bs{t} = 0.0f;" for t in range(m_cnt)))
            for w in range(2):
                out_c.append(chunk4_u8(nrows, m_cnt, f"({kb}) + {w*4}u", w*2, bpre,
                    lambda r, w=w: f"((q{r}_{s}[{w}] & 0x0f0f0f0fu) | w14d_q5_hb_((h{r}_{s}[1] >> (sh_lo + {w*4}u)) & 15u))",
                    "_s", "_bs", -1024.0))
                out_c.append(chunk4_u8(nrows, m_cnt, f"({kb}) + {16+w*4}u", w*2+1, bpre,
                    lambda r, w=w: f"(((q{r}_{s}[{w}] >> 4) & 0x0f0f0f0fu) | w14d_q5_hb_((h{r}_{s}[1] >> (sh_hi + {w*4}u)) & 15u))",
                    "_s", "_bs", -1024.0))
            for r in range(nrows):
                out_c.append(f"float _d{r} = fp16_to_f32((u16)h{r}_{s}[0]), _m{r} = fp16_to_f32((u16)(h{r}_{s}[0] >> 16));")
                for t in range(m_cnt):
                    out_c.append(f"acc{r}_{t} += _d{r} * _s{r}_{t} + _m{r} * _bs{t};")
            out_c.append("}")
            return "\n".join(out_c)
        q51_soa_setup = """    const u32 bi_l = lane >> 1;
    const u32 half = lane & 1u;
    const u32 b_off = half * 8u;
    const u32 sh_lo = half * 8u;
    const u32 sh_hi = 16u + half * 8u;
    const u32 rt = uni_u32_(r0 >> 4);
    const u32 rl0 = uni_u32_(r0 & 15u);
    const u32 rt_bytes = (k >> 6) * 768u;
    const u32 rl_q = rl0 * 32u + half * 8u;
    const u32 rl_h = 512u + rl0 * 16u;
    __amdgpu_buffer_rsrc_t ra = w14d_buf_rsrc_(a + (u64)ia2 * a_nb2 + (u64)ia3 * a_nb3 + (u64)rt * (u64)rt_bytes, rt_bytes);"""
        def q51_soa_load(r, s, t, ld):
            return (f"h{r}_{s} = {ld}_b64_(ra, ({t}) + rl_h + {r * 16}u + _s * 8u); "
                    f"q{r}_{s} = {ld}_b64_(ra, ({t}) + rl_q + {r * 32}u + _s * 16u);")
        specs.append(dict(tname="q5_1", blk=32, nbytes=24, k_shift=5, step_shift=4, lbn="bi_l",
                          b_offs=(0, 16, 4, 20), lds="", occ=occ_128,
                          setup=q51_setup, decl=q51_decl, load=q51_load, asgn=q51_asgn, comp=q51_comp,
                          soa_tile=768, soa_setup=q51_soa_setup, soa_load=q51_soa_load,
                          m1_rows=2, m4_rows=4, pipe_m1=True, pipe_sw=True, pipe_m4=True, has_m1=False, has_swiglu=False))

        # ---- 4. IQ4_NL (32 elems, 18B — M=1 + M=2..8 r4!) ----
        iq4nl_setup = """    const u32 bi_l = lane >> 1;
    const u32 half = lane & 1u;
    const u32 q_add = 2u + half * 8u;
    const u32 b_off = half * 8u;"""
        def iq4nl_decl(r, s): return f"u16 d{r}_{s} = 0u; u32x2 q{r}_{s} = {{0u, 0u}};"
        def iq4nl_load(r, s, ra, o, ld): return f"d{r}_{s} = {ld}_b16_({ra}, {o}); q{r}_{s} = {ld}_b64_({ra}, ({o}) + q_add);"
        def iq4nl_asgn(r, d, s): return f"d{r}_{d} = d{r}_{s}; q{r}_{d} = q{r}_{s};"
        def iq4nl_comp(nrows, m_cnt, s, kb, bpre=False):
            out_c = ["{"]
            out_c.append(" ".join(f"float _s{r}_{t} = 0.0f;" for r in range(nrows) for t in range(m_cnt)))
            if m_cnt == 1:
                out_c.append("float _bs0 = 0.0f;")
            bs_p = "_bs" if m_cnt == 1 else None
            for w in range(2):
                out_c.append(chunk4_u8(nrows, m_cnt, f"({kb}) + {w*4}u", w*2, bpre,
                    lambda r, w=w: f"w14d_iq4nl_u8x4_(q{r}_{s}[{w}] & 0x0f0f0f0fu)", "_s", bs_p, -1152.0))
                out_c.append(chunk4_u8(nrows, m_cnt, f"({kb}) + {16+w*4}u", w*2+1, bpre,
                    lambda r, w=w: f"w14d_iq4nl_u8x4_((q{r}_{s}[{w}] >> 4) & 0x0f0f0f0fu)", "_s", bs_p, -1152.0))
            if m_cnt == 1:
                out_c.append("float _b128_0 = 128.0f * _bs0;")
            for r in range(nrows):
                out_c.append(f"float _d{r} = fp16_to_f32(d{r}_{s});")
                for t in range(m_cnt):
                    if m_cnt == 1:
                        out_c.append(f"acc{r}_0 += _d{r} * (_s{r}_0 - _b128_0);")
                    else:
                        out_c.append(f"acc{r}_{t} += _d{r} * _s{r}_{t};")
            out_c.append("}")
            return "\n".join(out_c)
        specs.append(dict(tname="iq4_nl", blk=32, nbytes=18, k_shift=5, step_shift=4, lbn="bi_l",
                          b_offs=(0, 16, 4, 20), lds="", occ=occ_128,
                          setup=iq4nl_setup, decl=iq4nl_decl, load=iq4nl_load, asgn=iq4nl_asgn, comp=iq4nl_comp,
                          m1_rows=2, m4_rows=4, pipe_m1=True, pipe_sw=True, pipe_m4=True, has_m1=True, has_swiglu=True))

        # ---- 5. TQ2_0 (256 elems, 66B — M=1 + M=2..8 r4!) ----
        tq2_setup = """    const u32 sb = lane >> 3;
    const u32 g = lane & 7u;
    const u32 ch = g >> 2;
    const u32 pos = (g & 3u) * 8u;
    const u32 q_off = ch * 32u + pos;
    const u32 b_off = ch * 128u + pos;"""
        def tq2_decl(r, s): return f"u16 d{r}_{s} = 0u; u32x2 q{r}_{s} = {{0u, 0u}};"
        def tq2_load(r, s, ra, o, ld): return f"d{r}_{s} = {ld}_b16_({ra}, ({o}) + 64u); q{r}_{s} = {ld}_b64_({ra}, ({o}) + q_off);"
        def tq2_asgn(r, d, s): return f"d{r}_{d} = d{r}_{s}; q{r}_{d} = q{r}_{s};"
        def tq2_comp(nrows, m_cnt, s, kb, bpre=False):
            out_c = ["{"]
            out_c.append(" ".join(f"float _s{r}_{t} = 0.0f;" for r in range(nrows) for t in range(m_cnt)))
            if m_cnt == 1:
                out_c.append("float _bs0 = 0.0f;")
            bs_p = "_bs" if m_cnt == 1 else None
            for sl in range(4):
                sh = 2 * sl
                for w in range(2):
                    out_c.append(chunk4_u8(nrows, m_cnt, f"({kb}) + {sl*32 + w*4}u", sl*2 + w, bpre,
                        lambda r, w=w, sh=sh: f"((q{r}_{s}[{w}] >> {sh}u) & 0x03030303u)", "_s", bs_p, -1025.0,
                        end_bar=(w == 1)))
            for r in range(nrows):
                out_c.append(f"float _d{r} = fp16_to_f32(d{r}_{s});")
                for t in range(m_cnt):
                    if m_cnt == 1:
                        out_c.append(f"acc{r}_0 += _d{r} * (_s{r}_0 - _bs0);")
                    else:
                        out_c.append(f"acc{r}_{t} += _d{r} * _s{r}_{t};")
            out_c.append("}")
            return "\n".join(out_c)
        specs.append(dict(tname="tq2_0", blk=256, nbytes=66, k_shift=8, step_shift=2, lbn="sb",
                          b_offs=(0, 4, 32, 36, 64, 68, 96, 100), lds="", occ=occ_128,
                          setup=tq2_setup, decl=tq2_decl, load=tq2_load, asgn=tq2_asgn, comp=tq2_comp,
                          m1_rows=2, m4_rows=4, pipe_m1=True, pipe_sw=True, has_m1=True, has_swiglu=True))

        # ---- 6. TQ1_0 (256 elems, 54B) ----
        tq1_setup = """    const u32 sb = lane >> 3;
    const u32 g = lane & 7u;
    const u32 b_off = g * 32u;
    const u32 qa_off = (g < 5u) ? 0u : 32u;
    const u32 qb_off = (g < 5u) ? 16u : ((g < 7u) ? 32u : 48u);
    const u32 pa = (g == 0u || g == 5u) ? 1u : (g == 1u) ? 3u : (g == 2u || g == 6u) ? 9u : (g == 3u) ? 27u : 81u;
    const u32 pb0 = (g < 5u) ? pa : (g == 5u) ? 3u : (g == 6u) ? 27u : 1u;
    const u32 pb1 = (g < 5u) ? pa : (g == 5u) ? 3u : (g == 6u) ? 27u : 3u;
    const u32 pb2 = (g < 5u) ? pa : (g == 5u) ? 3u : (g == 6u) ? 27u : 9u;
    const u32 pb3 = (g < 5u) ? pa : (g == 5u) ? 3u : (g == 6u) ? 27u : 27u;"""
        def tq1_decl(r, s): return f"u16 d{r}_{s} = 0u; u32x4 qa{r}_{s} = {{0u,0u,0u,0u}}, qb{r}_{s} = {{0u,0u,0u,0u}};"
        def tq1_load(r, s, ra, o, ld):
            return (f"d{r}_{s} = {ld}_b16_({ra}, ({o}) + 52u); "
                    f"qa{r}_{s} = {ld}_b128_({ra}, ({o}) + qa_off); "
                    f"if (g < 7u) {{ qb{r}_{s} = {ld}_b128_({ra}, ({o}) + qb_off); }} "
                    f"else {{ u32 _qh = {ld}_b32_({ra}, ({o}) + 48u); qb{r}_{s} = (u32x4){{_qh,_qh,_qh,_qh}}; }}")
        def tq1_asgn(r, d, s): return f"d{r}_{d} = d{r}_{s}; qa{r}_{d} = qa{r}_{s}; qb{r}_{d} = qb{r}_{s};"
        def tq1_comp(nrows, m_cnt, s, kb, bpre=False):
            out_c = ["{"]
            out_c.append(" ".join(f"float _s{r}_{t} = 0.0f;" for r in range(nrows) for t in range(m_cnt)))
            if m_cnt == 1:
                out_c.append("float _bs0 = 0.0f;")
            for w in range(4):
                out_c.append(chunk4_tq1(nrows, m_cnt, f"({kb}) + {w*4}u", w, bpre,
                    lambda r, w=w: (f"qa{r}_{s}[{w}]", "pa"), "_s", "_bs", end_bar=(not bpre and (w & 1) == 1)))
            pbs = ["pb0", "pb1", "pb2", "pb3"]
            for w in range(4):
                out_c.append(chunk4_tq1(nrows, m_cnt, f"({kb}) + {16+w*4}u", 4+w, bpre,
                    lambda r, w=w, pb=pbs[w]: (f"qb{r}_{s}[{w}]", pb), "_s", "_bs", end_bar=(not bpre and (w & 1) == 1)))
            for r in range(nrows):
                out_c.append(f"float _d{r} = fp16_to_f32(d{r}_{s});")
                for t in range(m_cnt):
                    if m_cnt == 1:
                        out_c.append(f"acc{r}_0 += _d{r} * (_s{r}_0 - _bs0);")
                    else:
                        out_c.append(f"acc{r}_{t} += _d{r} * _s{r}_{t};")
            out_c.append("}")
            return "\n".join(out_c)
        specs.append(dict(tname="tq1_0", blk=256, nbytes=54, k_shift=8, step_shift=2, lbn="sb",
                          b_offs=(0, 4, 8, 12, 16, 20, 24, 28), lds="", occ=occ_128,
                          setup=tq1_setup, decl=tq1_decl, load=tq1_load, asgn=tq1_asgn, comp=tq1_comp,
                          m1_rows=2, m4_rows=2, pipe_m1=False, pipe_sw=False, has_m1=True, has_swiglu=False))

        # ---- 7. Q2_K (256 elems, 84B) ----
        q2k_setup = """    const u32 sb = lane >> 3;
    const u32 g = lane & 7u;
    const u32 h = g >> 2;
    const u32 p4 = g & 3u;
    const u32 pos = p4 * 8u;
    const u32 sc_off = h * 8u;
    const u32 sh_odd = (p4 >= 2u) ? 8u : 0u;
    const u32 q_off = 16u + h * 32u + pos;
    const u32 b_off = h * 128u + pos;"""
        def q2k_decl(r, s): return f"u32 dm{r}_{s} = 0u; u32x2 sc{r}_{s} = {{0u, 0u}}, q{r}_{s} = {{0u, 0u}};"
        def q2k_load(r, s, ra, o, ld):
            return (f"dm{r}_{s} = {ld}_b32_({ra}, ({o}) + 80u); "
                    f"sc{r}_{s} = {ld}_b64_({ra}, ({o}) + sc_off); "
                    f"q{r}_{s} = {ld}_b64_({ra}, ({o}) + q_off);")
        def q2k_asgn(r, d, s): return f"dm{r}_{d} = dm{r}_{s}; sc{r}_{d} = sc{r}_{s}; q{r}_{d} = q{r}_{s};"
        def q2k_comp(nrows, m_cnt, s, kb, bpre=False):
            out_c = ["{"]
            out_c.append(" ".join(f"float _sd{r}_{t} = 0.0f, _sm{r}_{t} = 0.0f;" for r in range(nrows) for t in range(m_cnt)))
            for j4 in range(4):
                sc_w = j4 >> 1
                sc_bsh = (j4 & 1) * 16
                out_c.append("{ " + " ".join(f"float _sl{r}_{t} = 0.0f;" for r in range(nrows) for t in range(m_cnt))
                             + " " + " ".join(f"float _bs{t} = 0.0f;" for t in range(m_cnt)))
                for w in range(2):
                    out_c.append(chunk4_u8(nrows, m_cnt, f"({kb}) + {j4*32 + w*4}u", j4*2 + w, bpre,
                        lambda r, w=w, sh=2*j4: f"((q{r}_{s}[{w}] >> {sh}u) & 0x03030303u)", "_sl", "_bs", -1024.0,
                        end_bar=(w == 1)))
                for r in range(nrows):
                    out_c.append(f"u32 _sb{r} = (sc{r}_{s}[{sc_w}] >> ({sc_bsh}u + sh_odd)) & 0xffu;")
                    out_c.append(f"float _fsc{r} = (float)(_sb{r} & 15u), _fmn{r} = (float)(_sb{r} >> 4);")
                    for t in range(m_cnt):
                        out_c.append(f"_sd{r}_{t} += _fsc{r} * _sl{r}_{t}; _sm{r}_{t} += _fmn{r} * _bs{t};")
                out_c.append("}")
            for r in range(nrows):
                out_c.append(f"float _d{r} = fp16_to_f32((u16)dm{r}_{s}), _dm{r} = fp16_to_f32((u16)(dm{r}_{s} >> 16));")
                for t in range(m_cnt):
                    out_c.append(f"acc{r}_{t} += _d{r} * _sd{r}_{t} - _dm{r} * _sm{r}_{t};")
            out_c.append("}")
            return "\n".join(out_c)
        specs.append(dict(tname="q2_k", blk=256, nbytes=84, k_shift=8, step_shift=2, lbn="sb",
                          b_offs=(0, 4, 32, 36, 64, 68, 96, 100), lds="", occ=occ_128,
                          setup=q2k_setup, decl=q2k_decl, load=q2k_load, asgn=q2k_asgn, comp=q2k_comp,
                          m1_rows=2, m4_rows=4, pipe_m1=True, pipe_sw=True, has_m1=True, has_swiglu=True))

        # ---- 8. Q3_K (256 elems, 110B) ----
        q3k_setup = """    const u32 sb = lane >> 3;
    const u32 g = lane & 7u;
    const u32 h = g >> 2;
    const u32 p4 = g & 3u;
    const u32 pos = p4 * 8u;
    const u32 sh_odd = (p4 >= 2u) ? 8u : 0u;
    const u32 q_off = 32u + h * 32u + pos;
    const u32 b_off = h * 128u + pos;"""
        def q3k_decl(r, s): return f"u32x2 hm{r}_{s} = {{0u,0u}}, q{r}_{s} = {{0u,0u}}, s01_{r}_{s} = {{0u,0u}}, td{r}_{s} = {{0u,0u}};"
        def q3k_load(r, s, ra, o, ld):
            return (f"hm{r}_{s} = {ld}_b64_({ra}, ({o}) + pos); "
                    f"q{r}_{s} = {ld}_b64_({ra}, ({o}) + q_off); "
                    f"s01_{r}_{s} = {ld}_b64_({ra}, ({o}) + 96u); "
                    f"td{r}_{s} = {ld}_b64_({ra}, ({o}) + 102u);")
        def q3k_asgn(r, d, s): return f"hm{r}_{d}=hm{r}_{s}; q{r}_{d}=q{r}_{s}; s01_{r}_{d}=s01_{r}_{s}; td{r}_{d}=td{r}_{s};"
        def q3k_comp(nrows, m_cnt, s, kb, bpre=False):
            out_c = ["{"]
            for r in range(nrows):
                out_c.append(f"u32 _tmp{r} = (td{r}_{s}[0] >> 16) | (td{r}_{s}[1] << 16);")
                out_c.append(f"u32 _alo{r} = h ? (((s01_{r}_{s}[0] >> 4) & 0x0f0f0f0fu) | (((_tmp{r} >> 4) & 0x03030303u) << 4)) : ((s01_{r}_{s}[0] & 0x0f0f0f0fu) | ((_tmp{r} & 0x03030303u) << 4));")
                out_c.append(f"u32 _ahi{r} = h ? (((s01_{r}_{s}[1] >> 4) & 0x0f0f0f0fu) | (((_tmp{r} >> 6) & 0x03030303u) << 4)) : ((s01_{r}_{s}[1] & 0x0f0f0f0fu) | (((_tmp{r} >> 2) & 0x03030303u) << 4));")
                out_c.append(f"float _d{r} = fp16_to_f32((u16)(td{r}_{s}[1] >> 16));")
            out_c.append(" ".join(f"float _sd{r}_{t} = 0.0f;" for r in range(nrows) for t in range(m_cnt)))
            bs_p = "_bs" if m_cnt == 1 else None
            for j4 in range(4):
                aw = "_alo" if j4 < 2 else "_ahi"
                ash = "sh_odd" if (j4 & 1) == 0 else "(sh_odd + 16u)"
                out_c.append("{ " + " ".join(f"float _sl{r}_{t} = 0.0f;" for r in range(nrows) for t in range(m_cnt))
                             + (" float _bs0 = 0.0f;" if m_cnt == 1 else ""))
                for w in range(2):
                    out_c.append(chunk4_u8(nrows, m_cnt, f"({kb}) + {j4*32 + w*4}u", j4*2 + w, bpre,
                        lambda r, w=w, j4=j4: f"(((q{r}_{s}[{w}] >> {2*j4}u) & 0x03030303u) | (((hm{r}_{s}[{w}] >> (h * 4u + {j4}u)) & 0x01010101u) << 2))",
                        "_sl", bs_p, -1028.0, end_bar=(not bpre and w == 1), use_asm=False))
                if m_cnt == 1:
                    out_c.append("float _b4_0 = 4.0f * _bs0;")
                for r in range(nrows):
                    out_c.append(f"float _sc{r} = (float)((i32)(({aw}{r} >> {ash}) & 0xffu) - 32);")
                    for t in range(m_cnt):
                        if m_cnt == 1:
                            out_c.append(f"_sd{r}_0 += _sc{r} * (_sl{r}_0 - _b4_0);")
                        else:
                            out_c.append(f"_sd{r}_{t} += _sc{r} * _sl{r}_{t};")
                out_c.append("}")
            for r in range(nrows):
                for t in range(m_cnt):
                    out_c.append(f"acc{r}_{t} += _d{r} * _sd{r}_{t};")
            out_c.append("}")
            return "\n".join(out_c)
        specs.append(dict(tname="q3_k", blk=256, nbytes=110, k_shift=8, step_shift=2, lbn="sb",
                          b_offs=(0, 4, 32, 36, 64, 68, 96, 100), lds="", occ=occ_128,
                          setup=q3k_setup, decl=q3k_decl, load=q3k_load, asgn=q3k_asgn, comp=q3k_comp,
                          m1_rows=2, m4_rows=4, pipe_m1=False, pipe_sw=False, has_m1=True, has_swiglu=True))

        # ---- 9. IQ4_XS (256 elems, 136B — M=1 r4 + swiglu, M=2..4 r4 packed FP16!) ----
        iq4xs_setup = """    const u32 sb = lane >> 3;
    const u32 ib = lane & 7u;
    const u32 q_off = 8u + ib * 16u;
    const u32 b_off = ib * 32u;
    const u32 ls_sh = 4u * ib;
    const u32 hs_sh = 2u * ib;"""
        def iq4xs_decl(r, s): return f"u32x2 h{r}_{s} = {{0u,0u}}; u32x4 q{r}_{s} = {{0u,0u,0u,0u}};"
        def iq4xs_load(r, s, ra, o, ld): return f"h{r}_{s} = {ld}_b64_({ra}, {o}); q{r}_{s} = {ld}_b128_({ra}, ({o}) + q_off);"
        def iq4xs_asgn(r, d, s): return f"h{r}_{d} = h{r}_{s}; q{r}_{d} = q{r}_{s};"
        def iq4xs_comp(nrows, m_cnt, s, kb, bpre=False):
            out_c = ["{"]
            out_c.append(" ".join(f"float _s{r}_{t} = 0.0f;" for r in range(nrows) for t in range(m_cnt)))
            if m_cnt == 1:
                out_c.append("float _bs0 = 0.0f;")
            bs_p = "_bs" if m_cnt == 1 else None
            for w in range(4):
                out_c.append(chunk4_u8(nrows, m_cnt, f"({kb}) + {w*4}u", w*2, bpre,
                    lambda r, w=w: f"w14d_iq4nl_u8x4_(q{r}_{s}[{w}] & 0x0f0f0f0fu)", "_s", bs_p, -1152.0))
                out_c.append(chunk4_u8(nrows, m_cnt, f"({kb}) + {16+w*4}u", w*2+1, bpre,
                    lambda r, w=w: f"w14d_iq4nl_u8x4_((q{r}_{s}[{w}] >> 4) & 0x0f0f0f0fu)", "_s", bs_p, -1152.0,
                    end_bar=(not bpre and m_cnt > 1)))
            if m_cnt == 1:
                out_c.append("float _b128_0 = 128.0f * _bs0;")
            for r in range(nrows):
                out_c.append(f"float _dl{r} = fp16_to_f32((u16)h{r}_{s}[0]) * (float)((i32)((((h{r}_{s}[1] >> ls_sh) & 15u) | ((((h{r}_{s}[0] >> 16) >> hs_sh) & 3u) << 4))) - 32);")
                for t in range(m_cnt):
                    if m_cnt == 1:
                        out_c.append(f"acc{r}_0 += _dl{r} * (_s{r}_0 - _b128_0);")
                    else:
                        out_c.append(f"acc{r}_{t} += _dl{r} * _s{r}_{t};")
            out_c.append("}")
            return "\n".join(out_c)
        specs.append(dict(tname="iq4_xs", blk=256, nbytes=136, k_shift=8, step_shift=2, lbn="sb",
                          b_offs=(0, 16, 4, 20, 8, 24, 12, 28), lds="", occ=occ_128,
                          setup=iq4xs_setup, decl=iq4xs_decl, load=iq4xs_load, asgn=iq4xs_asgn, comp=iq4xs_comp,
                          m1_rows=4, m4_rows=4, pipe_m1=False, pipe_sw=False, has_m1=True, has_swiglu=True))

        # ---- 10. Q4_K (256 elems, 144B — M=2..8 upgrade; M=1 stays on W12 MALL peak) ----
        q4k_setup = """    const u32 sb = lane >> 3;
    const u32 g = lane & 7u;
    const u32 chunk = g >> 1;
    const u32 half = g & 1u;
    const u32 sc_sh = (chunk & 1u) * 16u;
    const u32 q_off = 16u + chunk * 32u + half * 16u;
    const u32 b_off = chunk * 64u + half * 16u;"""
        q4k_soa_setup = """    const u32 sb = lane >> 3;
    const u32 g = lane & 7u;
    const u32 chunk = g >> 1;
    const u32 half = g & 1u;
    const u32 soa_sh = (0u - chunk * 8u) & 31u;
    const u32 q_off = chunk * 32u + half * 16u;
    const u32 b_off = chunk * 64u + half * 16u;
    const u32 rt = uni_u32_(r0 >> 4);
    const u32 rl0 = uni_u32_(r0 & 15u);
    const u32 rt_bytes = nblocks * 2304u;
    const u32 rl_q = rl0 * 128u + q_off;
    const u32 rl_h = 2048u + rl0 * 16u;
    __amdgpu_buffer_rsrc_t ra = w14d_buf_rsrc_(a + (u64)ia2 * a_nb2 + (u64)ia3 * a_nb3 + (u64)rt * (u64)rt_bytes, rt_bytes);"""
        def q4k_decl(r, s): return f"u32x4 h{r}_{s} = {{0u,0u,0u,0u}}, q{r}_{s} = {{0u,0u,0u,0u}};"
        def q4k_load(r, s, ra, o, ld): return f"h{r}_{s} = {ld}_b128_({ra}, {o}); q{r}_{s} = {ld}_b128_({ra}, ({o}) + q_off);"
        def q4k_soa_load(r, s, t, ld):
            return (f"h{r}_{s} = {ld}_b128_(ra, ({t}) + rl_h + {r * 16}u); "
                    f"q{r}_{s} = {ld}_b128_(ra, ({t}) + rl_q + {r * 128}u);")
        def q4k_asgn(r, d, s): return f"h{r}_{d} = h{r}_{s}; q{r}_{d} = q{r}_{s};"
        def q4k_comp(nrows, m_cnt, s, kb, bpre=False, is_soa=False):
            out_c = ["{"]
            out_c.append(" ".join(f"float _sl{r}_{t} = 0.0f, _sh{r}_{t} = 0.0f;" for r in range(nrows) for t in range(m_cnt)))
            out_c.append(" ".join(f"float _bl{t} = 0.0f, _bh{t} = 0.0f;" for t in range(m_cnt)))
            for w in range(4):
                out_c.append(chunk4_u8(nrows, m_cnt, f"({kb}) + {w*4}u", w*2, bpre,
                    lambda r, w=w: f"(q{r}_{s}[{w}] & 0x0f0f0f0fu)", "_sl", "_bl", -1024.0))
                out_c.append(chunk4_u8(nrows, m_cnt, f"({kb}) + {32+w*4}u", w*2+1, bpre,
                    lambda r, w=w: f"((q{r}_{s}[{w}] >> 4) & 0x0f0f0f0fu)", "_sh", "_bh", -1024.0,
                    end_bar=(not bpre and m_cnt > 1)))
            for r in range(nrows):
                unpack = (f"w14d_unpack_q45_soa_(h{r}_{s}[1], h{r}_{s}[2], h{r}_{s}[3], chunk, soa_sh, &_sc0_{r}, &_sc1_{r}, &_m0_{r}, &_m1_{r});"
                          if is_soa else
                          f"w14d_unpack_q45_scales_(h{r}_{s}[1], h{r}_{s}[2], h{r}_{s}[3], chunk, sc_sh, &_sc0_{r}, &_sc1_{r}, &_m0_{r}, &_m1_{r});")
                out_c.append(f"u32 _sc0_{r}, _sc1_{r}, _m0_{r}, _m1_{r}; {unpack}")
                out_c.append(f"float _d{r} = fp16_to_f32((u16)h{r}_{s}[0]), _dm{r} = fp16_to_f32((u16)(h{r}_{s}[0] >> 16));")
                for t in range(m_cnt):
                    out_c.append(f"acc{r}_{t} += _d{r} * ((float)_sc0_{r} * _sl{r}_{t} + (float)_sc1_{r} * _sh{r}_{t}) - _dm{r} * ((float)_m0_{r} * _bl{t} + (float)_m1_{r} * _bh{t});")
            out_c.append("}")
            return "\n".join(out_c)
        specs.append(dict(tname="q4_k", blk=256, nbytes=144, k_shift=8, step_shift=2, lbn="sb",
                          b_offs=(0, 32, 4, 36, 8, 40, 12, 44), lds="", occ=occ_128,
                          setup=q4k_setup, decl=q4k_decl, load=q4k_load, asgn=q4k_asgn, comp=q4k_comp,
                          soa_tile=2304, soa_setup=q4k_soa_setup, soa_load=q4k_soa_load,
                          m1_rows=2, m4_rows=2, pipe_m1=False, pipe_sw=False, has_m1=False, has_swiglu=False))

        # ---- 11. Q5_K (256 elems, 176B — M=2..8 upgrade; M=1 stays on W12 MVQ!) ----
        q5k_setup = """    const u32 sb = lane >> 3;
    const u32 g = lane & 7u;
    const u32 chunk = g >> 1;
    const u32 half = g & 1u;
    const u32 sh1 = 2u * chunk;
    const u32 sc_sh = (chunk & 1u) * 16u;
    const u32 q_off = 48u + chunk * 32u + half * 16u;
    const u32 qh_off = 16u + half * 16u;
    const u32 b_off = chunk * 64u + half * 16u;"""
        q5k_soa_setup = """    const u32 sb = lane >> 3;
    const u32 g = lane & 7u;
    const u32 chunk = g >> 1;
    const u32 half = g & 1u;
    const u32 sh1 = 2u * chunk;
    const u32 soa_sh = (0u - chunk * 8u) & 31u;
    const u32 q_off = chunk * 32u + half * 16u;
    const u32 qh_off = half * 16u;
    const u32 b_off = chunk * 64u + half * 16u;
    const u32 rt = uni_u32_(r0 >> 4);
    const u32 rl0 = uni_u32_(r0 & 15u);
    const u32 rt_bytes = nblocks * 2816u;
    const u32 rl_q = rl0 * 128u + q_off;
    const u32 rl_qh = 2048u + rl0 * 32u + qh_off;
    const u32 rl_h = 2560u + rl0 * 16u;
    __amdgpu_buffer_rsrc_t ra = w14d_buf_rsrc_(a + (u64)ia2 * a_nb2 + (u64)ia3 * a_nb3 + (u64)rt * (u64)rt_bytes, rt_bytes);"""
        def q5k_decl(r, s): return f"u32x4 h{r}_{s} = {{0u,0u,0u,0u}}, u{r}_{s} = {{0u,0u,0u,0u}}, q{r}_{s} = {{0u,0u,0u,0u}};"
        def q5k_load(r, s, ra, o, ld):
            return (f"h{r}_{s} = {ld}_b128_({ra}, {o}); "
                    f"u{r}_{s} = {ld}_b128_({ra}, ({o}) + qh_off); "
                    f"q{r}_{s} = {ld}_b128_({ra}, ({o}) + q_off);")
        def q5k_soa_load(r, s, t, ld):
            return (f"h{r}_{s} = {ld}_b128_(ra, ({t}) + rl_h + {r * 16}u); "
                    f"u{r}_{s} = {ld}_b128_(ra, ({t}) + rl_qh + {r * 32}u); "
                    f"q{r}_{s} = {ld}_b128_(ra, ({t}) + rl_q + {r * 128}u);")
        def q5k_asgn(r, d, s): return f"h{r}_{d}=h{r}_{s}; u{r}_{d}=u{r}_{s}; q{r}_{d}=q{r}_{s};"
        def q5k_comp(nrows, m_cnt, s, kb, bpre=False, is_soa=False):
            out_c = ["{"]
            out_c.append(" ".join(f"float _sl{r}_{t} = 0.0f, _sh{r}_{t} = 0.0f;" for r in range(nrows) for t in range(m_cnt)))
            out_c.append(" ".join(f"float _bl{t} = 0.0f, _bh{t} = 0.0f;" for t in range(m_cnt)))
            for w in range(4):
                out_c.append(chunk4_u8(nrows, m_cnt, f"({kb}) + {w*4}u", w*2, bpre,
                    lambda r, w=w: f"((q{r}_{s}[{w}] & 0x0f0f0f0fu) | (((u{r}_{s}[{w}] >> sh1) & 0x01010101u) << 4))",
                    "_sl", "_bl", -1024.0))
                out_c.append(chunk4_u8(nrows, m_cnt, f"({kb}) + {32+w*4}u", w*2+1, bpre,
                    lambda r, w=w: f"(((q{r}_{s}[{w}] >> 4) & 0x0f0f0f0fu) | (((u{r}_{s}[{w}] >> sh1) & 0x02020202u) << 3))",
                    "_sh", "_bh", -1024.0, end_bar=(not bpre and m_cnt > 1)))
            for r in range(nrows):
                unpack = (f"w14d_unpack_q45_soa_(h{r}_{s}[1], h{r}_{s}[2], h{r}_{s}[3], chunk, soa_sh, &_sc0_{r}, &_sc1_{r}, &_m0_{r}, &_m1_{r});"
                          if is_soa else
                          f"w14d_unpack_q45_scales_(h{r}_{s}[1], h{r}_{s}[2], h{r}_{s}[3], chunk, sc_sh, &_sc0_{r}, &_sc1_{r}, &_m0_{r}, &_m1_{r});")
                out_c.append(f"u32 _sc0_{r}, _sc1_{r}, _m0_{r}, _m1_{r}; {unpack}")
                out_c.append(f"float _d{r} = fp16_to_f32((u16)h{r}_{s}[0]), _dm{r} = fp16_to_f32((u16)(h{r}_{s}[0] >> 16));")
                for t in range(m_cnt):
                    out_c.append(f"acc{r}_{t} += _d{r} * ((float)_sc0_{r} * _sl{r}_{t} + (float)_sc1_{r} * _sh{r}_{t}) - _dm{r} * ((float)_m0_{r} * _bl{t} + (float)_m1_{r} * _bh{t});")
            out_c.append("}")
            return "\n".join(out_c)
        specs.append(dict(tname="q5_k", blk=256, nbytes=176, k_shift=8, step_shift=2, lbn="sb",
                          b_offs=(0, 32, 4, 36, 8, 40, 12, 44), lds="", occ=occ_128,
                          setup=q5k_setup, decl=q5k_decl, load=q5k_load, asgn=q5k_asgn, comp=q5k_comp,
                          soa_tile=2816, soa_setup=q5k_soa_setup, soa_load=q5k_soa_load,
                          m1_rows=2, m4_rows=2, pipe_m1=False, pipe_sw=False, has_m1=False, has_swiglu=False))

        # ---- 12. Q6_K (256 elems, 210B — M=2..8 upgrade; M=1 stays on W12 MVQ!) ----
        q6k_setup = """    const u32 sb = lane >> 3;
    const u32 g = lane & 7u;
    const u32 h = g >> 2;
    const u32 grp = (g >> 1) & 1u;
    const u32 is = g & 1u;
    const u32 ql_off = h * 64u + grp * 32u + is * 16u;
    const u32 qh_off = 128u + h * 32u + is * 16u;
    const u32 sc_off = 192u + h * 8u;
    const u32 sc_sh = (is + grp * 2u) * 8u;
    const u32 qh_sh = grp * 2u;
    const u32 b_off = h * 128u + grp * 32u + is * 16u;"""
        q6k_soa_setup = """    const u32 sb = lane >> 3;
    const u32 g = lane & 7u;
    const u32 h = g >> 2;
    const u32 grp = (g >> 1) & 1u;
    const u32 is = g & 1u;
    const u32 ql_off = h * 64u + grp * 32u + is * 16u;
    const u32 qh_off = h * 32u + is * 16u;
    const u32 sc_off = h * 8u;
    const u32 sc_sh = (is + grp * 2u) * 8u;
    const u32 qh_sh = grp * 2u;
    const u32 b_off = h * 128u + grp * 32u + is * 16u;
    const u32 rt = uni_u32_(r0 >> 4);
    const u32 rl0 = uni_u32_(r0 & 15u);
    const u32 rt_bytes = nblocks * 3360u;
    const u32 rl_ql = rl0 * 128u + ql_off;
    const u32 rl_qh = 2048u + rl0 * 64u + qh_off;
    const u32 rl_sc = 3072u + rl0 * 16u + sc_off;
    const u32 rl_d = 3328u + rl0 * 2u;
    __amdgpu_buffer_rsrc_t ra = w14d_buf_rsrc_(a + (u64)ia2 * a_nb2 + (u64)ia3 * a_nb3 + (u64)rt * (u64)rt_bytes, rt_bytes);"""
        def q6k_decl(r, s): return f"u16 d{r}_{s} = 0u; u32x2 sc{r}_{s} = {{0u,0u}}; u32x4 ql{r}_{s} = {{0u,0u,0u,0u}}, qh{r}_{s} = {{0u,0u,0u,0u}};"
        def q6k_load(r, s, ra, o, ld):
            return (f"d{r}_{s} = {ld}_b16_({ra}, ({o}) + 208u); "
                    f"sc{r}_{s} = {ld}_b64_({ra}, ({o}) + sc_off); "
                    f"ql{r}_{s} = {ld}_b128_({ra}, ({o}) + ql_off); "
                    f"qh{r}_{s} = {ld}_b128_({ra}, ({o}) + qh_off);")
        def q6k_soa_load(r, s, t, ld):
            return (f"d{r}_{s} = {ld}_b16_(ra, ({t}) + rl_d + {r * 2}u); "
                    f"sc{r}_{s} = {ld}_b64_(ra, ({t}) + rl_sc + {r * 16}u); "
                    f"ql{r}_{s} = {ld}_b128_(ra, ({t}) + rl_ql + {r * 128}u); "
                    f"qh{r}_{s} = {ld}_b128_(ra, ({t}) + rl_qh + {r * 64}u);")
        def q6k_asgn(r, d, s): return f"d{r}_{d}=d{r}_{s}; sc{r}_{d}=sc{r}_{s}; ql{r}_{d}=ql{r}_{s}; qh{r}_{d}=qh{r}_{s};"
        def q6k_comp(nrows, m_cnt, s, kb, bpre=False, is_soa=False):
            out_c = ["{"]
            out_c.append(" ".join(f"float _sl{r}_{t} = 0.0f, _sh{r}_{t} = 0.0f;" for r in range(nrows) for t in range(m_cnt)))
            for w in range(4):
                out_c.append(chunk4_u8(nrows, m_cnt, f"({kb}) + {w*4}u", w*2, bpre,
                    lambda r, w=w: f"((ql{r}_{s}[{w}] & 0x0f0f0f0fu) | (((qh{r}_{s}[{w}] >> qh_sh) & 0x03030303u) << 4))",
                    "_sl", None, -1056.0))
                out_c.append(chunk4_u8(nrows, m_cnt, f"({kb}) + {64+w*4}u", w*2+1, bpre,
                    lambda r, w=w: f"(((ql{r}_{s}[{w}] >> 4) & 0x0f0f0f0fu) | ((qh{r}_{s}[{w}] >> qh_sh) & 0x30303030u))",
                    "_sh", None, -1056.0, end_bar=(not bpre and m_cnt > 1)))
            for r in range(nrows):
                out_c.append(f"float _d{r} = fp16_to_f32(d{r}_{s}); float _s0_{r} = (float)(i8)(sc{r}_{s}[0] >> sc_sh), _s1_{r} = (float)(i8)(sc{r}_{s}[1] >> sc_sh);")
                for t in range(m_cnt):
                    out_c.append(f"acc{r}_{t} += _d{r} * (_s0_{r} * _sl{r}_{t} + _s1_{r} * _sh{r}_{t});")
            out_c.append("}")
            return "\n".join(out_c)
        specs.append(dict(tname="q6_k", blk=256, nbytes=210, k_shift=8, step_shift=2, lbn="sb",
                          b_offs=(0, 64, 4, 68, 8, 72, 12, 76), lds="", occ=occ_128,
                          setup=q6k_setup, decl=q6k_decl, load=q6k_load, asgn=q6k_asgn, comp=q6k_comp,
                          soa_tile=3360, soa_setup=q6k_soa_setup, soa_load=q6k_soa_load,
                          m1_rows=2, m4_rows=2, pipe_m1=False, pipe_sw=False, has_m1=False, has_swiglu=False))

        # ---- 13. IQ2_XXS (256 elems, 66B, 2 KB LDS grid!) ----
        iq2xxs_setup = """    const u32 sb = lane >> 3;
    const u32 g = lane & 7u;
    const u32 base_off = 2u + 8u * g;
    const u32 b_off = g * 32u;"""
        def iq2xxs_decl(r, s): return f"u16 d{r}_{s} = 0u; u32x2 qa{r}_{s} = {{0u, 0u}};"
        def iq2xxs_load(r, s, ra, o, ld): return f"d{r}_{s} = {ld}_b16_({ra}, {o}); qa{r}_{s} = {ld}_b64_({ra}, ({o}) + base_off);"
        def iq2xxs_asgn(r, d, s): return f"d{r}_{d} = d{r}_{s}; qa{r}_{d} = qa{r}_{s};"
        def iq2xxs_comp(nrows, m_cnt, s, kb, bpre=False):
            out_c = ["{"]
            out_c.append(" ".join(f"float _s{r}_{t} = 0.0f;" for r in range(nrows) for t in range(m_cnt)))
            for l in range(4):
                out_c.append("{")
                for r in range(nrows):
                    out_c.append(f"u64 _g{r} = lds_g[(qa{r}_{s}[0] >> {l*8}u) & 0xffu]; u32 _sg{r} = w14d_ksigns7_((qa{r}_{s}[1] >> {l*7}u) & 127u);")
                out_c.append(chunk4_sgn(nrows, m_cnt, f"({kb}) + {l*8}u", l*2, bpre,
                    lambda r: (f"(u32)_g{r}", f"_sg{r}"), "_s"))
                out_c.append(chunk4_sgn(nrows, m_cnt, f"({kb}) + {l*8+4}u", l*2+1, bpre,
                    lambda r: (f"(u32)(_g{r} >> 32)", f"_sg{r} >> 4"), "_s", end_bar=(not bpre)))
                out_c.append("}")
            for r in range(nrows):
                out_c.append(f"float _db{r} = fp16_to_f32(d{r}_{s}) * (0.5f + (float)(qa{r}_{s}[1] >> 28)) * 0.25f;")
                for t in range(m_cnt):
                    out_c.append(f"acc{r}_{t} += _db{r} * _s{r}_{t};")
            out_c.append("}")
            return "\n".join(out_c)
        specs.append(dict(tname="iq2_xxs", blk=256, nbytes=66, k_shift=8, step_shift=2, lbn="sb",
                          b_offs=(0, 4, 8, 12, 16, 20, 24, 28), lds=lds_grid_init("u64", "iq2xxs_grid", 256), occ=occ_128,
                          setup=iq2xxs_setup, decl=iq2xxs_decl, load=iq2xxs_load, asgn=iq2xxs_asgn, comp=iq2xxs_comp,
                          m1_rows=1, m4_rows=4, pipe_m1=True, pipe_sw=True, has_m1=True, has_swiglu=False))

        # ---- 14. IQ2_XS (256 elems, 74B, 4 KB LDS grid!) ----
        iq2xs_setup = """    const u32 sb = lane >> 3;
    const u32 g = lane & 7u;
    const u32 q_off = 2u + 8u * g;
    const u32 sc_off = 66u + g;
    const u32 b_off = g * 32u;"""
        def iq2xs_decl(r, s): return f"u16 d{r}_{s} = 0u; u8 sc{r}_{s} = 0u; u32x2 qs{r}_{s} = {{0u, 0u}};"
        def iq2xs_load(r, s, ra, o, ld):
            return (f"d{r}_{s} = {ld}_b16_({ra}, {o}); "
                    f"qs{r}_{s} = {ld}_b64_({ra}, ({o}) + q_off); "
                    f"sc{r}_{s} = {ld}_b8_({ra}, ({o}) + sc_off);")
        def iq2xs_asgn(r, d, s): return f"d{r}_{d}=d{r}_{s}; sc{r}_{d}=sc{r}_{s}; qs{r}_{d}=qs{r}_{s};"
        def iq2xs_comp(nrows, m_cnt, s, kb, bpre=False):
            out_c = ["{"]
            out_c.append(" ".join(f"float _sa{r}_{t} = 0.0f, _sb{r}_{t} = 0.0f;" for r in range(nrows) for t in range(m_cnt)))
            for l in range(4):
                qw = l >> 1
                qsh = (l & 1) * 16
                ap = "_sa" if l < 2 else "_sb"
                out_c.append("{")
                for r in range(nrows):
                    out_c.append(f"u32 _q{r} = (qs{r}_{s}[{qw}] >> {qsh}u) & 0xffffu; u64 _g{r} = lds_g[_q{r} & 511u]; u32 _sg{r} = w14d_ksigns7_((_q{r} >> 9) & 127u);")
                out_c.append(chunk4_sgn(nrows, m_cnt, f"({kb}) + {l*8}u", l*2, bpre,
                    lambda r: (f"(u32)_g{r}", f"_sg{r}"), ap))
                out_c.append(chunk4_sgn(nrows, m_cnt, f"({kb}) + {l*8+4}u", l*2+1, bpre,
                    lambda r: (f"(u32)(_g{r} >> 32)", f"_sg{r} >> 4"), ap, end_bar=(not bpre)))
                out_c.append("}")
            for r in range(nrows):
                out_c.append(f"float _d{r} = fp16_to_f32(d{r}_{s}) * 0.25f; float _db0_{r} = _d{r} * (0.5f + (float)(sc{r}_{s} & 15u)), _db1_{r} = _d{r} * (0.5f + (float)(sc{r}_{s} >> 4));")
                for t in range(m_cnt):
                    out_c.append(f"acc{r}_{t} += _db0_{r} * _sa{r}_{t} + _db1_{r} * _sb{r}_{t};")
            out_c.append("}")
            return "\n".join(out_c)
        specs.append(dict(tname="iq2_xs", blk=256, nbytes=74, k_shift=8, step_shift=2, lbn="sb",
                          b_offs=(0, 4, 8, 12, 16, 20, 24, 28), lds=lds_grid_init("u64", "iq2xs_grid", 512), occ=occ_128,
                          setup=iq2xs_setup, decl=iq2xs_decl, load=iq2xs_load, asgn=iq2xs_asgn, comp=iq2xs_comp,
                          m1_rows=2, m4_rows=4, pipe_m1=True, pipe_sw=True, has_m1=True, has_swiglu=True))

        # ---- 15. IQ2_S (256 elems, 82B, 8 KB LDS grid!) ----
        iq2s_setup = """    const u32 sb = lane >> 3;
    const u32 g = lane & 7u;
    const u32 q_off = 2u + 4u * g;
    const u32 sg_off = 34u + 4u * g;
    const u32 qh_off = 66u + g;
    const u32 sc_off = 74u + g;
    const u32 b_off = g * 32u;"""
        def iq2s_decl(r, s): return f"u16 d{r}_{s} = 0u; u8 qh{r}_{s} = 0u, sc{r}_{s} = 0u; u32 ql{r}_{s} = 0u, sg{r}_{s} = 0u;"
        def iq2s_load(r, s, ra, o, ld):
            return (f"d{r}_{s} = {ld}_b16_({ra}, {o}); "
                    f"ql{r}_{s} = {ld}_b32_({ra}, ({o}) + q_off); "
                    f"sg{r}_{s} = {ld}_b32_({ra}, ({o}) + sg_off); "
                    f"qh{r}_{s} = {ld}_b8_({ra}, ({o}) + qh_off); "
                    f"sc{r}_{s} = {ld}_b8_({ra}, ({o}) + sc_off);")
        def iq2s_asgn(r, d, s): return f"d{r}_{d}=d{r}_{s}; qh{r}_{d}=qh{r}_{s}; sc{r}_{d}=sc{r}_{s}; ql{r}_{d}=ql{r}_{s}; sg{r}_{d}=sg{r}_{s};"
        def iq2s_comp(nrows, m_cnt, s, kb, bpre=False):
            out_c = ["{"]
            out_c.append(" ".join(f"float _sa{r}_{t} = 0.0f, _sb{r}_{t} = 0.0f;" for r in range(nrows) for t in range(m_cnt)))
            for l in range(4):
                ap = "_sa" if l < 2 else "_sb"
                out_c.append("{")
                for r in range(nrows):
                    out_c.append(f"u64 _g{r} = lds_g[((ql{r}_{s} >> {l*8}u) & 0xffu) | (((u32)qh{r}_{s} << {8-2*l}u) & 0x300u)]; u32 _sg{r} = (sg{r}_{s} >> {l*8}u) & 0xffu;")
                out_c.append(chunk4_sgn(nrows, m_cnt, f"({kb}) + {l*8}u", l*2, bpre,
                    lambda r: (f"(u32)_g{r}", f"_sg{r}"), ap))
                out_c.append(chunk4_sgn(nrows, m_cnt, f"({kb}) + {l*8+4}u", l*2+1, bpre,
                    lambda r: (f"(u32)(_g{r} >> 32)", f"_sg{r} >> 4"), ap, end_bar=(not bpre)))
                out_c.append("}")
            for r in range(nrows):
                out_c.append(f"float _d{r} = fp16_to_f32(d{r}_{s}) * 0.25f; float _db0_{r} = _d{r} * (0.5f + (float)(sc{r}_{s} & 15u)), _db1_{r} = _d{r} * (0.5f + (float)(sc{r}_{s} >> 4));")
                for t in range(m_cnt):
                    out_c.append(f"acc{r}_{t} += _db0_{r} * _sa{r}_{t} + _db1_{r} * _sb{r}_{t};")
            out_c.append("}")
            return "\n".join(out_c)
        specs.append(dict(tname="iq2_s", blk=256, nbytes=82, k_shift=8, step_shift=2, lbn="sb",
                          b_offs=(0, 4, 8, 12, 16, 20, 24, 28), lds=lds_grid_init("u64", "iq2s_grid", 1024), occ=occ_128,
                          setup=iq2s_setup, decl=iq2s_decl, load=iq2s_load, asgn=iq2s_asgn, comp=iq2s_comp,
                          m1_rows=2, m4_rows=2, pipe_m1=False, pipe_sw=False, has_m1=True, has_swiglu=False))

        # ---- 16. IQ3_XXS (256 elems, 98B, 1 KB LDS grid!) ----
        iq3xxs_setup = """    const u32 sb = lane >> 3;
    const u32 g = lane & 7u;
    const u32 q_off = 2u + 8u * g;
    const u32 ss_off = 66u + 4u * g;
    const u32 b_off = g * 32u;"""
        def iq3xxs_decl(r, s): return f"u16 d{r}_{s} = 0u; u32 ss{r}_{s} = 0u; u32x2 qs{r}_{s} = {{0u, 0u}};"
        def iq3xxs_load(r, s, ra, o, ld):
            return (f"d{r}_{s} = {ld}_b16_({ra}, {o}); "
                    f"qs{r}_{s} = {ld}_b64_({ra}, ({o}) + q_off); "
                    f"ss{r}_{s} = {ld}_b32_({ra}, ({o}) + ss_off);")
        def iq3xxs_asgn(r, d, s): return f"d{r}_{d}=d{r}_{s}; ss{r}_{d}=ss{r}_{s}; qs{r}_{d}=qs{r}_{s};"
        def iq3xxs_comp(nrows, m_cnt, s, kb, bpre=False):
            out_c = ["{"]
            out_c.append(" ".join(f"float _s{r}_{t} = 0.0f;" for r in range(nrows) for t in range(m_cnt)))
            for l in range(4):
                qw = l >> 1
                sh0 = (l & 1) * 16
                out_c.append("{")
                for r in range(nrows):
                    out_c.append(f"u32 _sg{r} = w14d_ksigns7_((ss{r}_{s} >> {l*7}u) & 127u);")
                out_c.append(chunk4_sgn(nrows, m_cnt, f"({kb}) + {l*8}u", l*2, bpre,
                    lambda r, qw=qw, sh0=sh0: (f"lds_g[(qs{r}_{s}[{qw}] >> {sh0}u) & 0xffu]", f"_sg{r}"), "_s"))
                out_c.append(chunk4_sgn(nrows, m_cnt, f"({kb}) + {l*8+4}u", l*2+1, bpre,
                    lambda r, qw=qw, sh0=sh0: (f"lds_g[(qs{r}_{s}[{qw}] >> {sh0+8}u) & 0xffu]", f"_sg{r} >> 4"), "_s",
                    end_bar=(not bpre)))
                out_c.append("}")
            for r in range(nrows):
                out_c.append(f"float _db{r} = fp16_to_f32(d{r}_{s}) * (0.5f + (float)(ss{r}_{s} >> 28)) * 0.5f;")
                for t in range(m_cnt):
                    out_c.append(f"acc{r}_{t} += _db{r} * _s{r}_{t};")
            out_c.append("}")
            return "\n".join(out_c)
        specs.append(dict(tname="iq3_xxs", blk=256, nbytes=98, k_shift=8, step_shift=2, lbn="sb",
                          b_offs=(0, 4, 8, 12, 16, 20, 24, 28), lds=lds_grid_init("u32", "iq3xxs_grid", 256), occ=occ_128,
                          setup=iq3xxs_setup, decl=iq3xxs_decl, load=iq3xxs_load, asgn=iq3xxs_asgn, comp=iq3xxs_comp,
                          m1_rows=1, m4_rows=4, pipe_m1=True, pipe_sw=False, has_m1=True, has_swiglu=True))

        # ---- 17. IQ3_S (256 elems, 110B, 2 KB LDS grid!) ----
        iq3s_setup = """    const u32 sb = lane >> 3;
    const u32 g = lane & 7u;
    const u32 q_off = 2u + 8u * g;
    const u32 qh_off = 66u + g;
    const u32 sg_off = 74u + 4u * g;
    const u32 sc_off = 106u + (g >> 1);
    const u32 sc_hi = g & 1u;
    const u32 b_off = g * 32u;"""
        def iq3s_decl(r, s): return f"u16 d{r}_{s} = 0u; u8 qh{r}_{s} = 0u, sc{r}_{s} = 0u; u32 sg{r}_{s} = 0u; u32x2 qs{r}_{s} = {{0u, 0u}};"
        def iq3s_load(r, s, ra, o, ld):
            return (f"d{r}_{s} = {ld}_b16_({ra}, {o}); "
                    f"qs{r}_{s} = {ld}_b64_({ra}, ({o}) + q_off); "
                    f"qh{r}_{s} = {ld}_b8_({ra}, ({o}) + qh_off); "
                    f"sg{r}_{s} = {ld}_b32_({ra}, ({o}) + sg_off); "
                    f"sc{r}_{s} = {ld}_b8_({ra}, ({o}) + sc_off);")
        def iq3s_asgn(r, d, s): return f"d{r}_{d}=d{r}_{s}; qh{r}_{d}=qh{r}_{s}; sc{r}_{d}=sc{r}_{s}; sg{r}_{d}=sg{r}_{s}; qs{r}_{d}=qs{r}_{s};"
        def iq3s_comp(nrows, m_cnt, s, kb, bpre=False):
            out_c = ["{"]
            out_c.append(" ".join(f"float _s{r}_{t} = 0.0f;" for r in range(nrows) for t in range(m_cnt)))
            for j in range(8):
                qw = j >> 2
                qsh = (j & 3) * 8
                out_c.append(chunk4_sgn(nrows, m_cnt, f"({kb}) + {j*4}u", j, bpre,
                    lambda r, qw=qw, qsh=qsh, j=j: (f"lds_g[__builtin_amdgcn_ubfe(qs{r}_{s}[{qw}], {qsh}u, 8u) | (((u32)qh{r}_{s} << {8-j}u) & 0x100u)]", f"sg{r}_{s} >> {j*4}u"),
                    "_s", end_bar=(not bpre and (m_cnt == 1 or (j & 1) == 1))))
            for r in range(nrows):
                out_c.append(f"float _db{r} = fp16_to_f32(d{r}_{s}) * (float)(1u + 2u * (sc_hi ? (sc{r}_{s} >> 4) : (sc{r}_{s} & 15u)));")
                for t in range(m_cnt):
                    out_c.append(f"acc{r}_{t} += _db{r} * _s{r}_{t};")
            out_c.append("}")
            return "\n".join(out_c)
        specs.append(dict(tname="iq3_s", blk=256, nbytes=110, k_shift=8, step_shift=2, lbn="sb",
                          b_offs=(0, 4, 8, 12, 16, 20, 24, 28), lds=lds_grid_init("u32", "iq3s_grid", 512), occ=occ_128,
                          setup=iq3s_setup, decl=iq3s_decl, load=iq3s_load, asgn=iq3s_asgn, comp=iq3s_comp,
                          m1_rows=1, m4_rows=4, pipe_m1=True, pipe_sw=False, has_m1=True, has_swiglu=True))

        # ---- 18. IQ1_S (256 elems, 50B, 16 KB LDS grid!) ----
        iq1s_setup = """    const u32 sb = lane >> 3;
    const u32 g = lane & 7u;
    const u32 q_off = 2u + 4u * g;
    const u32 qh_off = 34u + 2u * g;
    const u32 b_off = g * 32u;"""
        def iq1s_decl(r, s): return f"u16 d{r}_{s} = 0u, qh{r}_{s} = 0u; u32 qs{r}_{s} = 0u;"
        def iq1s_load(r, s, ra, o, ld):
            return (f"d{r}_{s} = {ld}_b16_({ra}, {o}); "
                    f"qs{r}_{s} = {ld}_b32_({ra}, ({o}) + q_off); "
                    f"qh{r}_{s} = {ld}_b16_({ra}, ({o}) + qh_off);")
        def iq1s_asgn(r, d, s): return f"d{r}_{d}=d{r}_{s}; qh{r}_{d}=qh{r}_{s}; qs{r}_{d}=qs{r}_{s};"
        def iq1s_comp(nrows, m_cnt, s, kb, bpre=False):
            out_c = ["{"]
            out_c.append(" ".join(f"float _s{r}_{t} = 0.0f;" for r in range(nrows) for t in range(m_cnt)))
            out_c.append(" ".join(f"float _bs{t} = 0.0f;" for t in range(m_cnt)))
            for l in range(4):
                out_c.append("{")
                for r in range(nrows):
                    out_c.append(f"u64 _g{r} = lds_g[((qs{r}_{s} >> {l*8}u) & 0xffu) | ((((u32)qh{r}_{s} >> {3*l}u) & 7u) << 8)];")
                out_c.append(chunk4_u8(nrows, m_cnt, f"({kb}) + {l*8}u", l*2, bpre,
                    lambda r: f"(((u32)_g{r}) ^ 0x80808080u)", "_s", "_bs", -1152.0))
                out_c.append(chunk4_u8(nrows, m_cnt, f"({kb}) + {l*8+4}u", l*2+1, bpre,
                    lambda r: f"(((u32)(_g{r} >> 32)) ^ 0x80808080u)", "_s", "_bs", -1152.0, end_bar=(not bpre)))
                out_c.append("}")
            dt_neg = "-128.125f" if m_cnt == 1 else "-0.125f"
            dt_pos = "-127.875f" if m_cnt == 1 else "0.125f"
            for r in range(nrows):
                out_c.append(f"float _dl{r} = fp16_to_f32(d{r}_{s}) * (float)(2u * (((u32)qh{r}_{s} >> 12) & 7u) + 1u);")
                out_c.append(f"float _dt{r} = (qh{r}_{s} & 0x8000u) ? {dt_neg} : {dt_pos};")
                for t in range(m_cnt):
                    out_c.append(f"acc{r}_{t} += _dl{r} * (_s{r}_{t} + _dt{r} * _bs{t});")
            out_c.append("}")
            return "\n".join(out_c)
        specs.append(dict(tname="iq1_s", blk=256, nbytes=50, k_shift=8, step_shift=2, lbn="sb",
                          b_offs=(0, 4, 8, 12, 16, 20, 24, 28), lds=lds_grid_init("u64", "iq1s_grid", 2048), occ=occ_128_hi,
                          setup=iq1s_setup, decl=iq1s_decl, load=iq1s_load, asgn=iq1s_asgn, comp=iq1s_comp,
                          m1_rows=2, m4_rows=2, pipe_m1=True, pipe_sw=False, has_m1=True, has_swiglu=False))

        # ---- 19. IQ1_M (256 elems, 56B, 16 KB LDS grid!) ----
        iq1m_setup = """    const u32 sb = lane >> 3;
    const u32 g = lane & 7u;
    const u32 q_off = 4u * g;
    const u32 qh_off = 32u + 2u * g;
    const u32 sc_sh = 6u * (g & 1u);
    const u32 b_off = g * 32u;"""
        def iq1m_decl(r, s): return f"u16 qh{r}_{s} = 0u; u32 qs{r}_{s} = 0u; u32x2 scw{r}_{s} = {{0u, 0u}};"
        def iq1m_load(r, s, ra, o, ld):
            return (f"qs{r}_{s} = {ld}_b32_({ra}, ({o}) + q_off); "
                    f"qh{r}_{s} = {ld}_b16_({ra}, ({o}) + qh_off); "
                    f"scw{r}_{s} = {ld}_b64_({ra}, ({o}) + 48u);")
        def iq1m_asgn(r, d, s): return f"qh{r}_{d}=qh{r}_{s}; qs{r}_{d}=qs{r}_{s}; scw{r}_{d}=scw{r}_{s};"
        def iq1m_comp(nrows, m_cnt, s, kb, bpre=False):
            out_c = ["{"]
            out_c.append(" ".join(f"float _sa{r}_{t} = 0.0f, _sb{r}_{t} = 0.0f;" for r in range(nrows) for t in range(m_cnt)))
            dt_neg = "-128.125f" if m_cnt == 1 else "-0.125f"
            dt_pos = "-127.875f" if m_cnt == 1 else "0.125f"
            l_cfg = [
                (0, "(qh{r}_{s} & 0xffu)", "<< 8", "0x08u", "_sa"),
                (1, "(qh{r}_{s} & 0xffu)", "<< 4", "0x80u", "_sa"),
                (2, "((u32)qh{r}_{s} >> 8)", "<< 8", "0x08u", "_sb"),
                (3, "((u32)qh{r}_{s} >> 8)", "<< 4", "0x80u", "_sb"),
            ]
            for l, qhexpr, qhsh, dmask, ap in l_cfg:
                out_c.append("{ " + " ".join(f"float _sl{r}_{t} = 0.0f;" for r in range(nrows) for t in range(m_cnt))
                             + " " + " ".join(f"float _bs{t} = 0.0f;" for t in range(m_cnt)))
                for r in range(nrows):
                    qh_v = qhexpr.format(r=r, s=s)
                    out_c.append(f"u32 _qhb{r} = {qh_v}; u64 _g{r} = lds_g[((qs{r}_{s} >> {l*8}u) & 0xffu) | ((_qhb{r} {qhsh}) & 0x700u)];")
                out_c.append(chunk4_u8(nrows, m_cnt, f"({kb}) + {l*8}u", l*2, bpre,
                    lambda r: f"(((u32)_g{r}) ^ 0x80808080u)", "_sl", "_bs", -1152.0))
                out_c.append(chunk4_u8(nrows, m_cnt, f"({kb}) + {l*8+4}u", l*2+1, bpre,
                    lambda r: f"(((u32)(_g{r} >> 32)) ^ 0x80808080u)", "_sl", "_bs", -1152.0, end_bar=(not bpre)))
                for r in range(nrows):
                    out_c.append(f"float _dt{r} = (_qhb{r} & {dmask}) ? {dt_neg} : {dt_pos};")
                    for t in range(m_cnt):
                        out_c.append(f"{ap}{r}_{t} += _sl{r}_{t} + _dt{r} * _bs{t};")
                out_c.append("}")
            for r in range(nrows):
                out_c.append(
                    f"u16 _sf{r} = (u16)(((scw{r}_{s}[0] >> 12) & 0x000fu) | ((scw{r}_{s}[0] >> 24) & 0x00f0u) | "
                    f"((scw{r}_{s}[1] >> 4) & 0x0f00u) | ((scw{r}_{s}[1] >> 16) & 0xf000u)); "
                    f"float _d{r} = fp16_to_f32(_sf{r}); "
                    f"u32 _scu{r} = (((g & 4u) ? scw{r}_{s}[1] : scw{r}_{s}[0]) >> ((g & 2u) * 8u)) >> sc_sh; "
                    f"float _dl1_{r} = _d{r} * (float)(2u * (_scu{r} & 7u) + 1u), _dl2_{r} = _d{r} * (float)(2u * ((_scu{r} >> 3) & 7u) + 1u);")
                for t in range(m_cnt):
                    out_c.append(f"acc{r}_{t} += _dl1_{r} * _sa{r}_{t} + _dl2_{r} * _sb{r}_{t};")
            out_c.append("}")
            return "\n".join(out_c)
        specs.append(dict(tname="iq1_m", blk=256, nbytes=56, k_shift=8, step_shift=2, lbn="sb",
                          b_offs=(0, 4, 8, 12, 16, 20, 24, 28), lds=lds_grid_init("u64", "iq1s_grid", 2048), occ=occ_128_hi,
                          setup=iq1m_setup, decl=iq1m_decl, load=iq1m_load, asgn=iq1m_asgn, comp=iq1m_comp,
                          m1_rows=2, m4_rows=2, pipe_m1=False, pipe_sw=False, has_m1=True, has_swiglu=False))

        return specs

    def emit_loop_body(sp, nrows, m_cnt, ld, pipe, is_sk):
        blk, nbytes, step_shift, lbn = sp["blk"], sp["nbytes"], sp["step_shift"], sp["lbn"]
        step4_shift = step_shift + 2
        decls_c = "\n        ".join(sp["decl"](r, "c") for r in range(nrows))
        decls_n = "\n        ".join(sp["decl"](r, "n") for r in range(nrows))
        ra_names = [f"ra{r}" for r in range(nrows)]
        loads_c = "\n        ".join(sp["load"](r, "c", ra_names[r], f"i_c * {nbytes}u", ld) for r in range(nrows))
        loads_n = "\n            ".join(sp["load"](r, "n", ra_names[r], f"i_n * {nbytes}u", ld) for r in range(nrows))
        loads_t = "\n            ".join(sp["load"](r, "n", ra_names[r], f"i_t * {nbytes}u", ld) for r in range(nrows))
        asgns   = "\n            ".join(sp["asgn"](r, "c", "n") for r in range(nrows))

        use_bpre = (pipe and (m_cnt == 1 or (m_cnt == 4 and len(sp["b_offs"]) == 4)))
        def bpre_loads(i_var):
            b_offs = sp["b_offs"]
            if m_cnt == 1:
                lines = [f"const float * _bpc = bf + (u64){i_var} * {blk}u + b_off;"]
                for idx, bo in enumerate(b_offs):
                    lines.append(f"f32x4 _pb{idx} = *(const f32x4 *)(_bpc + {bo}u);")
                return "\n            ".join(lines)
            lines = [f"const u64 _kb_p = (u64){i_var} * {blk}u + b_off;"]
            for idx, bo in enumerate(b_offs):
                for t in range(m_cnt):
                    lines.append(f"f32x4 _f{idx}_{t} = *(const f32x4 *)(bp{t} + _kb_p + {bo}u);")
            for idx, bo in enumerate(b_offs):
                for t in range(m_cnt):
                    lines.append(f"u32 _pb{idx}_01_{t} = w14d_pk_f16_(_f{idx}_{t}[0], _f{idx}_{t}[1]), _pb{idx}_23_{t} = w14d_pk_f16_(_f{idx}_{t}[2], _f{idx}_{t}[3]);")
            return "\n            ".join(lines)

        comp_c_pre = sp["comp"](nrows, m_cnt, "c", f"(u64)i_c * {blk}u + b_off", bpre=use_bpre)
        comp_c_raw = sp["comp"](nrows, m_cnt, "c", f"(u64)i_c * {blk}u + b_off", bpre=False)
        comp_n_raw = sp["comp"](nrows, m_cnt, "n", f"(u64)i_t * {blk}u + b_off", bpre=False)

        if is_sk:
            step_sz = 1 << step_shift
            if pipe and sp["tname"] == "iq3_xxs":
                pre_bar = "__builtin_amdgcn_sched_barrier(0);\n            " if (use_bpre and m_cnt == 1) else ""
                pre_bar_e = "__builtin_amdgcn_sched_barrier(0);\n        " if (use_bpre and m_cnt == 1) else ""
                pre_loop = (bpre_loads("i_c") + "\n            " + pre_bar) if use_bpre else ""
                pre_epi  = (bpre_loads("i_c") + "\n        " + pre_bar_e) if use_bpre else ""
                return f"""    const u32 nsteps4 = nblocks >> {step4_shift};
    const u32 i_t = (nsteps4 << {step4_shift}) + {lbn} * 4u + wid;
    const bool has_t = (i_t < nblocks);
    if (nsteps4 > 0u) {{
        u32 i_c = (wid << {step_shift}) + {lbn};
        {decls_c}
        {decls_n}
        {loads_c}
        #pragma clang loop unroll(disable)
        for (u32 s = 1u; s < nsteps4; ++s) {{
            u32 i_n = (((s << 2) + wid) << {step_shift}) + {lbn};
            {pre_loop}{loads_n}
            __builtin_amdgcn_sched_barrier(0);
            {comp_c_pre}
            i_c = i_n;
            {asgns}
        }}
        {pre_epi}if (has_t) {{
            {loads_t}
        }}
        __builtin_amdgcn_sched_barrier(0);
        {comp_c_pre}
        if (has_t) {{
            {comp_n_raw}
        }}
    }} else if (has_t) {{
        u32 i_c = i_t;
        {decls_c}
        {loads_c}
        {comp_c_raw}
    }}"""
            if pipe:
                pre_bar = "__builtin_amdgcn_sched_barrier(0);\n            " if (use_bpre and m_cnt == 1) else ""
                pre_bar_e = "__builtin_amdgcn_sched_barrier(0);\n        " if (use_bpre and m_cnt == 1) else ""
                pre_loop = (bpre_loads("i_c") + "\n            " + pre_bar) if use_bpre else ""
                pre_epi  = (bpre_loads("i_c") + "\n        " + pre_bar_e) if use_bpre else ""
                return f"""    const u32 b_per_w  = uni_u32_((nblocks + 3u) >> 2);
    const u32 b_start  = uni_u32_(wid * b_per_w);
    const u32 b_end    = uni_u32_((b_start + b_per_w < nblocks) ? (b_start + b_per_w) : nblocks);
    const u32 w_blocks = uni_u32_((b_end > b_start) ? (b_end - b_start) : 0u);
    const u32 w_steps  = uni_u32_(w_blocks >> {step_shift});
    if (w_steps > 0u) {{
        u32 i_c = b_start + {lbn};
        {decls_c}
        {decls_n}
        {loads_c}
        #pragma clang loop unroll(disable)
        for (u32 s = 1u; s < w_steps; ++s) {{
            u32 i_n = i_c + {step_sz}u;
            {pre_loop}{loads_n}
            __builtin_amdgcn_sched_barrier(0);
            {comp_c_pre}
            i_c = i_n;
            {asgns}
        }}
        const u32 i_t = i_c + {step_sz}u;
        const bool has_t = (i_t < b_end);
        {pre_epi}if (has_t) {{
            {loads_t}
        }}
        __builtin_amdgcn_sched_barrier(0);
        {comp_c_pre}
        if (has_t) {{
            {comp_n_raw}
        }}
    }} else {{
        u32 i_c = b_start + {lbn};
        if (i_c < b_end) {{
            {decls_c}
            {loads_c}
            {comp_c_raw}
        }}
    }}"""
            else:
                return f"""    const u32 b_per_w  = uni_u32_((nblocks + 3u) >> 2);
    const u32 b_start  = uni_u32_(wid * b_per_w);
    const u32 b_end    = uni_u32_((b_start + b_per_w < nblocks) ? (b_start + b_per_w) : nblocks);
    const u32 w_blocks = uni_u32_((b_end > b_start) ? (b_end - b_start) : 0u);
    const u32 w_steps  = uni_u32_(w_blocks >> {step_shift});
    #pragma clang loop unroll(disable)
    for (u32 s = 0u; s < w_steps; ++s) {{
        u32 i_c = b_start + (s << {step_shift}) + {lbn};
        {decls_c}
        {loads_c}
        __builtin_amdgcn_sched_barrier(0);
        {comp_c_raw}
    }}
    {{
        u32 i_c = b_start + (w_steps << {step_shift}) + {lbn};
        if (i_c < b_end) {{
            {decls_c}
            {loads_c}
            {comp_c_raw}
        }}
    }}"""

        if pipe:
            pre_bar = "__builtin_amdgcn_sched_barrier(0);\n            " if (use_bpre and m_cnt == 1) else ""
            pre_bar_e = "__builtin_amdgcn_sched_barrier(0);\n        " if (use_bpre and m_cnt == 1) else ""
            pre_loop = (bpre_loads("i_c") + "\n            " + pre_bar) if use_bpre else ""
            pre_epi  = (bpre_loads("i_c") + "\n        " + pre_bar_e) if use_bpre else ""
            return f"""    const u32 i_t = (nsteps << {step_shift}) + {lbn};
    const bool has_t = (i_t < nblocks);
    if (nsteps > 0u) {{
        u32 i_c = {lbn};
        {decls_c}
        {decls_n}
        {loads_c}
        #pragma clang loop unroll(disable)
        for (u32 s = 1u; s < nsteps; ++s) {{
            u32 i_n = (s << {step_shift}) + {lbn};
            {pre_loop}{loads_n}
            __builtin_amdgcn_sched_barrier(0);
            {comp_c_pre}
            i_c = i_n;
            {asgns}
        }}
        {pre_epi}if (has_t) {{
            {loads_t}
        }}
        __builtin_amdgcn_sched_barrier(0);
        {comp_c_pre}
        if (has_t) {{
            {comp_n_raw}
        }}
    }} else if (has_t) {{
        u32 i_c = i_t;
        {decls_c}
        {loads_c}
        {comp_c_raw}
    }}"""
        else:
            return f"""    #pragma clang loop unroll(disable)
    for (u32 s = 0u; s < nsteps; ++s) {{
        u32 i_c = (s << {step_shift}) + {lbn};
        {decls_c}
        {loads_c}
        __builtin_amdgcn_sched_barrier(0);
        {comp_c_raw}
    }}
    {{
        u32 i_c = (nsteps << {step_shift}) + {lbn};
        if (i_c < nblocks) {{
            {decls_c}
            {loads_c}
            {comp_c_raw}
        }}
    }}"""

    batch_setup = r"""    const u32 bz = uni_u32_(WG_Z());
    u32 ib2 = 0u, ib3 = 0u, ia2 = 0u, ia3 = 0u;
    if (bz != 0u) {
        ib2 = uni_u32_(bz % batch2);
        ib3 = uni_u32_(bz / batch2);
        ia2 = uni_u32_(ib2 / r2);
        ia3 = uni_u32_(ib3 / r3);
    }
    const u8 * b_b = b + (u64)ib2 * b_nb2 + (u64)ib3 * b_nb3;
    u8 * c_b       = c + (u64)ib2 * c_nb2 + (u64)ib3 * c_nb3;"""

    # Keep flagship m4 (q4_k, q5_k, q6_k, q5_1) + full BitNet tq2_0 + LFM2.5 iq3_s; all other rare quants route to k_mv1_allquant / k_mm_generic
    for sp in make_specs():
        tname = sp["tname"]
        if tname not in ("q4_k", "q5_k", "q6_k", "q5_1", "tq2_0", "iq3_s"):
            continue
        k_shift, nbytes, step_shift = sp["k_shift"], sp["nbytes"], sp["step_shift"]
        m1_rows = sp["m1_rows"]
        m4_rows = sp["m4_rows"]
        occ_m1  = sp["occ"]

        # -----------------------------------------------------------------
        # 1) M=1 Decode (100% True-FP32 Dual-Issue, vmcnt-ordered B-first!)
        # -----------------------------------------------------------------
        if sp["has_m1"]:
            for csfx, ld in (("", "w14d_ld_rt"),):
                if m1_rows > 1:
                    has_decls = "\n".join(f"    const bool has{r} = (r0 + {r}u < n);" for r in range(1, m1_rows))
                    ra_decls = "\n".join(
                        f"    __amdgpu_buffer_rsrc_t ra{r} = w14d_buf_rsrc_("
                        + ("a0" if r == 0 else f"has{r} ? (a0 + a_nb1 * {r}u) : a0")
                        + ", rbytes);"
                        for r in range(m1_rows)
                    )
                    acc_decls = "    " + " ".join(f"float acc{r}_0 = 0.0f;" for r in range(m1_rows))
                    if m1_rows == 4:
                        red_epi = """    float s0, s1, s2, s3;
    w14d_mv_warp_sum4_dpp_(&s0, &s1, &s2, &s3, acc0_0, acc1_0, acc2_0, acc3_0);
    if (lane == 0u) {
        *(float *)(c + (u64)(r0 + 0u) * c_nb0) = add_p ? (s0 + add_p[r0 + 0u]) : s0;
        if (has1) *(float *)(c + (u64)(r0 + 1u) * c_nb0) = add_p ? (s1 + add_p[r0 + 1u]) : s1;
        if (has2) *(float *)(c + (u64)(r0 + 2u) * c_nb0) = add_p ? (s2 + add_p[r0 + 2u]) : s2;
        if (has3) *(float *)(c + (u64)(r0 + 3u) * c_nb0) = add_p ? (s3 + add_p[r0 + 3u]) : s3;
    }"""
                    else:
                        red_epi = """    float s0, s1;
    w14d_warp_sum2_dpp_(&s0, &s1, acc0_0, acc1_0);
    if (lane == 0u) {
        *(float *)(c + (u64)(r0 + 0u) * c_nb0) = add_p ? (s0 + add_p[r0 + 0u]) : s0;
        if (has1) *(float *)(c + (u64)(r0 + 1u) * c_nb0) = add_p ? (s1 + add_p[r0 + 1u]) : s1;
    }"""
                    body_mv1 = f"""{sp["lds"]}
    const u32 lane = LID_X() & 31u;
    const u32 wid  = uni_u32_(LID_X() >> 5);
    const u32 r0   = uni_u32_((WG_X() * 4u + wid) * {m1_rows}u);
    if (r0 >= n) return;
{has_decls}
    const u32 nblocks = k >> {k_shift};
    const u32 nsteps  = nblocks >> {step_shift};
{sp["setup"]}
    const u32 rbytes = nblocks * {nbytes}u;
    const u8 * a0 = a + (u64)r0 * a_nb1;
{ra_decls}
    const float * bf = (const float *)b;
{acc_decls}
{emit_loop_body(sp, m1_rows, 1, ld, sp["pipe_m1"], False)}
{red_epi}"""
                    out.append(emit_kernel(f"k_mv1_r{m1_rows}_{tname}", mv_params + ["u32 kfd_slc"], body_mv1, occ_m1))

                body_r1 = f"""{sp["lds"]}
    const u32 lane = LID_X() & 31u;
    const u32 wid  = uni_u32_(LID_X() >> 5);
    const u32 row  = uni_u32_(WG_X() * 4u + wid);
    if (row >= n) return;
    const u32 nblocks = k >> {k_shift};
    const u32 nsteps  = nblocks >> {step_shift};
{sp["setup"]}
    const u32 rbytes = nblocks * {nbytes}u;
    __amdgpu_buffer_rsrc_t ra0 = w14d_buf_rsrc_(a + (u64)row * a_nb1, rbytes);
    const float * bf = (const float *)b;
    float acc0_0 = 0.0f;
{emit_loop_body(sp, 1, 1, ld, True, False)}
    float res = mv_warp_sum_dpp_(acc0_0);
    if (lane == 0u) *(float *)(c + (u64)row * c_nb0) = add_p ? (res + add_p[row]) : res;"""
                if m1_rows == 1:
                    out.append(emit_kernel(f"k_mv1_r1_{tname}", mv_params + ["u32 kfd_slc"], body_r1, occ_m1))

                sk_lds_red = "" if tname in ("iq1_m", "iq1_s") else "    __attribute__((address_space(3), aligned(16))) static float lds_red[4];\n"
                sk_red_ptr = "(__attribute__((address_space(3))) float *)lds_g" if tname in ("iq1_m", "iq1_s") else "lds_red"
                sk_pre_bar = "    BARRIER();\n" if tname in ("iq1_m", "iq1_s") else ""
                body_sk = f"""{sp["lds"]}
{sk_lds_red}    const u32 lane = LID_X() & 31u;
    const u32 wid  = uni_u32_(LID_X() >> 5);
    const u32 row  = uni_u32_(WG_X());
    if (row >= n) return;
    const u32 nblocks = k >> {k_shift};
{sp["setup"]}
    const u32 rbytes = nblocks * {nbytes}u;
    __amdgpu_buffer_rsrc_t ra0 = w14d_buf_rsrc_(a + (u64)row * a_nb1, rbytes);
    const float * bf = (const float *)b;
    float acc0_0 = 0.0f;
{emit_loop_body(sp, 1, 1, ld, True, True)}
    float wsum = mv_warp_sum_dpp_(acc0_0);
{sk_pre_bar}    if (lane == 0u) ({sk_red_ptr})[wid] = wsum;
    BARRIER();
    if (LID_X() == 0u) {{
        __attribute__((address_space(3))) float * lr_ = {sk_red_ptr};
        float res = (lr_[0] + lr_[1]) + (lr_[2] + lr_[3]);
        *(float *)(c + (u64)row * c_nb0) = add_p ? (res + add_p[row]) : res;
    }}"""
                out.append(emit_kernel(f"k_mv_sk_{tname}", mv_params + ["u32 kfd_slc"], body_sk, occ_m1))

                if sp["has_swiglu"] and tname == "tq2_0":
                    body_sw = f"""{sp["lds"]}
    const u32 lane = LID_X() & 31u;
    const u32 wid  = uni_u32_(LID_X() >> 5);
    const u32 row  = uni_u32_(WG_X() * 4u + wid);
    if (row >= n) return;
    const u32 nblocks = k >> {k_shift};
    const u32 nsteps  = nblocks >> {step_shift};
{sp["setup"]}
    const u32 rbytes = nblocks * {nbytes}u;
    __amdgpu_buffer_rsrc_t ra0 = w14d_buf_rsrc_(ag + (u64)row * ag_nb1, rbytes);
    __amdgpu_buffer_rsrc_t ra1 = w14d_buf_rsrc_(au + (u64)row * au_nb1, rbytes);
    const float * bf = (const float *)b;
    float acc0_0 = 0.0f, acc1_0 = 0.0f;
{emit_loop_body(sp, 2, 1, ld, sp["pipe_sw"], False)}
    float sg, su;
    w14d_warp_sum2_dpp_(&sg, &su, acc0_0, acc1_0);
    if (lane == 0u) *(float *)(c + (u64)row * c_nb0) = (sg * fast_rcpf_(1.0f + fast_expf_(-sg))) * su;"""
                    out.append(emit_kernel(f"k_mv_swiglu_{tname}", sw_params + ["u32 kfd_slc"], body_sw, occ_m1))

        # -----------------------------------------------------------------
        # 2) M=2..4 Small-M: mm_r{2,4}_m4 (packed f16x2 pkrtz + dot2, 0 spills!) + mm_sk_m4
        # -----------------------------------------------------------------
        def emit_soa_m4_loop(sp, nrows):
            blk, tile_b, step_shift, lbn = sp["blk"], sp["soa_tile"], sp["step_shift"], sp["lbn"]
            decls_c = "\n            ".join(sp["decl"](r, "c") for r in range(nrows))
            loads_slc = "\n                ".join(sp["soa_load"](r, "c", "_t", "w14d_ld_slc") for r in range(nrows))
            loads_c   = "\n                ".join(sp["soa_load"](r, "c", "_t", "w14d_ld_c") for r in range(nrows))
            comp_soa  = sp["comp"](nrows, 4, "c", f"(u64)i_c * {blk}u + b_off", bpre=False, is_soa=True)
            t_decl = f"u32 _t = (i_c >> 1) * {tile_b}u, _s = i_c & 1u;" if blk == 32 else f"u32 _t = i_c * {tile_b}u;"
            def _soa_branch(loads_s):
                return f"""            #pragma clang loop unroll(disable)
            for (u32 s = 0u; s < nsteps; ++s) {{
                u32 i_c = (s << {step_shift}) + {lbn};
                {decls_c}
                {{
                    {t_decl}
                    {loads_s}
                }}
                __builtin_amdgcn_sched_barrier(0);
                {comp_soa}
            }}
            {{
                u32 i_c = (nsteps << {step_shift}) + {lbn};
                if (i_c < nblocks) {{
                    {decls_c}
                    {{
                        {t_decl}
                        {loads_s}
                    }}
                    {comp_soa}
                }}
            }}"""
            return f"""        if (__builtin_expect(uni_u32_(kfd_slc & 1u) != 0u, 1)) {{
{_soa_branch(loads_slc)}
        }} else {{
{_soa_branch(loads_c)}
        }}"""

        for csfx, ld in (("", "w14d_ld_rt"),):
            has_m4 = "\n".join(f"    const bool has{r} = (r0 + {r}u < n);" for r in range(1, m4_rows))
            ra_m4 = "\n".join(
                f"    __amdgpu_buffer_rsrc_t ra{r} = w14d_buf_rsrc_("
                + ("a0" if r == 0 else f"has{r} ? (a0 + a_nb1 * {r}u) : a0")
                + ", rbytes);"
                for r in range(m4_rows)
            )
            bp4 = ("    const u32 m_off_p = uni_u32_(WG_Y() * 4u);\n    const u32 m_rem_p = uni_u32_((m > m_off_p) ? (m - m_off_p) : 0u);\n    const u8 * b_m = b_b + (u64)uni_u32_(m_off_p < m ? m_off_p : 0u) * b_nb1;\n    const float * bp0 = (const float *)b_m;\n" + "\n".join(f"    const float * bp{t} = (const float *)(b_m + (u64)(m_rem_p > {t}u ? {t}u : 0u) * b_nb1);" for t in range(1, 4)))
            acc4 = "    " + " ".join(f"float acc{r}_{t} = 0.0f;" for r in range(m4_rows) for t in range(4))
            red_m4 = "\n".join(
                f"    float s{r}0, s{r}1, s{r}2, s{r}3; w14d_warp_sum4_dpp_(&s{r}0, &s{r}1, &s{r}2, &s{r}3, acc{r}_0, acc{r}_1, acc{r}_2, acc{r}_3);"
                for r in range(m4_rows)
            )
            st_m4_lines = []
            for r in range(m4_rows):
                cond = "true" if r == 0 else f"has{r}"
                st_m4_lines.append(f"""        if ({cond}) {{
            u32 rr = r0 + {r}u;
            u8 * cr = c_b + (u64)rr * c_nb0;
            if (m_off + 0u < m) *(float *)(cr + (u64)(m_off + 0u) * c_nb1) = add_p ? (s{r}0 + add_p[(u64)rr + (u64)add_stride_m * (m_off + 0u)]) : s{r}0;
            if (m_off + 1u < m) *(float *)(cr + (u64)(m_off + 1u) * c_nb1) = add_p ? (s{r}1 + add_p[(u64)rr + (u64)add_stride_m * (m_off + 1u)]) : s{r}1;
            if (m_off + 2u < m) *(float *)(cr + (u64)(m_off + 2u) * c_nb1) = add_p ? (s{r}2 + add_p[(u64)rr + (u64)add_stride_m * (m_off + 2u)]) : s{r}2;
            if (m_off + 3u < m) *(float *)(cr + (u64)(m_off + 3u) * c_nb1) = add_p ? (s{r}3 + add_p[(u64)rr + (u64)add_stride_m * (m_off + 3u)]) : s{r}3;
        }}""")
            st_m4 = "\n".join(st_m4_lines)
            if "soa_tile" in sp:
                body_m4 = f"""{sp["lds"]}
    const u32 lane = LID_X() & 31u;
    const u32 wid  = uni_u32_(LID_X() >> 5);
    const u32 r0   = uni_u32_((WG_X() * 4u + wid) * {m4_rows}u);
    if (r0 >= n) return;
{has_m4}
{batch_setup}
    const u32 nblocks = k >> {k_shift};
    const u32 nsteps  = nblocks >> {step_shift};
{bp4}
{acc4}
    const bool is_soa = (uni_u32_(kfd_slc & 2u) != 0u);
    if (is_soa) {{
{sp["soa_setup"]}
{emit_soa_m4_loop(sp, m4_rows)}
    }} else {{
{sp["setup"]}
        const u32 rbytes = nblocks * {nbytes}u;
        const u8 * a0 = a + (u64)ia2 * a_nb2 + (u64)ia3 * a_nb3 + (u64)r0 * a_nb1;
{ra_m4}
        if (__builtin_expect((kfd_slc & 1u) != 0u, 1)) {{
{emit_loop_body(sp, m4_rows, 4, "w14d_ld_slc", sp.get("pipe_m4", False), False)}
        }} else {{
{emit_loop_body(sp, m4_rows, 4, "w14d_ld_c", sp.get("pipe_m4", False), False)}
        }}
    }}
{red_m4}
    if (lane == 0u) {{
        const u32 m_off = uni_u32_(WG_Y() * 4u);
{st_m4}
    }}"""
            else:
                body_m4 = f"""{sp["lds"]}
    const u32 lane = LID_X() & 31u;
    const u32 wid  = uni_u32_(LID_X() >> 5);
    const u32 r0   = uni_u32_((WG_X() * 4u + wid) * {m4_rows}u);
    if (r0 >= n) return;
{has_m4}
{batch_setup}
    const u32 nblocks = k >> {k_shift};
    const u32 nsteps  = nblocks >> {step_shift};
{sp["setup"]}
    const u32 rbytes = nblocks * {nbytes}u;
    const u8 * a0 = a + (u64)ia2 * a_nb2 + (u64)ia3 * a_nb3 + (u64)r0 * a_nb1;
{ra_m4}
{bp4}
{acc4}
    if (__builtin_expect((kfd_slc & 1u) != 0u, 1)) {{
{emit_loop_body(sp, m4_rows, 4, "w14d_ld_slc", sp.get("pipe_m4", False), False)}
    }} else {{
{emit_loop_body(sp, m4_rows, 4, "w14d_ld_c", sp.get("pipe_m4", False), False)}
    }}
{red_m4}
    if (lane == 0u) {{
        const u32 m_off = uni_u32_(WG_Y() * 4u);
{st_m4}
    }}"""
            occ_m4 = occ_128_hi if (tname in ("tq2_0", "iq4_xs", "q4_k", "q5_k", "q6_k")) else occ_128
            out.append(emit_kernel(f"k_mm_r{m4_rows}_{tname}_m4", mm_params + ["u32 kfd_slc"], body_m4, occ_m4))

        # k_mm_sk_*_m4_slc (19 kernels) removed (0 calls across all 7 models; routed to k_mm_r{2,4}_*_m4)
                # k_mm_r1_*_m8_slc (19 kernels) unified into k_mm_r{2,4}_*_m4 & k_mm_sk_*_m4_slc via gy=(m+3)/4!

    # -----------------------------------------------------------------
    # 4) Prefill WMMA (pp512): Vectorized Software-Pipelined 128x256 & 64x64
    #    for the 9 scalar-fallback quantized formats (q2_k, tq2_0, iq2_*, iq3_*, iq1_*)!
    # -----------------------------------------------------------------
    wmma_params = [
        "const u8 * a", "const u8 * b", "u8 * c",
        "u32 n", "u32 m", "u32 k",
        "u32 batch2", "u32 r2", "u32 r3", "u32 n_tiles",
        "u64 a_nb1", "u64 a_nb2", "u64 a_nb3",
        "u64 b_nb1", "u64 b_nb2", "u64 b_nb3",
        "u64 c_nb0", "u64 c_nb1", "u64 c_nb2", "u64 c_nb3",
    ]
    wmma_params_256 = wmma_params + ["const float * sa_ptr"]

    WMMA_W14D_GRIDS = {
        "iq3_xxs": ("u32", "iq3xxs_grid", 256,  True, True),
        "iq3_s":   ("u32", "iq3s_grid",   512,  True, True),
        "iq2_xxs": ("u64", "iq2xxs_grid", 256,  True, True),
        "iq2_xs":  ("u64", "iq2xs_grid",  512,  True, True),
        "iq2_s":   ("u64", "iq2s_grid",   1024, True, True),
        "iq1_s":   ("u64", "iq1s_grid",   2048, True, True),
        "iq1_m":   ("u64", "iq1s_grid",   2048, True, True),
    }

    def w14d_wmma_grid_init(tname, nthreads, for_256):
        if tname not in WMMA_W14D_GRIDS:
            return "", False
        ctype, gname, cnt, ok256, ok64 = WMMA_W14D_GRIDS[tname]
        use_lds = ok256 if for_256 else ok64
        if not use_lds:
            return "", False
        iters = cnt // nthreads
        code = f"""    __attribute__((address_space(3), aligned(16))) static {ctype} lds_g[{cnt}];
    {{
        const u32 _gt = LID_X();
        #pragma unroll
        for (u32 _gi = 0u; _gi < {iters}u; ++_gi) lds_g[_gt + _gi * {nthreads}u] = {gname}[_gt + _gi * {nthreads}u];
    }}
    BARRIER();"""
        return code, True

    def w14d_wmma_load8(tname, row_expr, k0_expr, dst_var, cond_expr, use_lds_g):
        if tname == "tq2_0":
            body = f"""                    const u8 * bp = a_b + (u64)row * a_nb1 + (u64)(k0 >> 8) * 66u;
                    f16 dh = *(const f16_u *)(bp + 64u);
                    const u32 j0 = k0 & 255u, ch = j0 >> 7, rem = j0 & 127u, l = rem >> 5, m0 = rem & 31u;
                    u32 w0 = (*(const u32_u *)(bp + ch * 32u + m0)) >> (2u * l);
                    u32 w1 = (*(const u32_u *)(bp + ch * 32u + m0 + 4u)) >> (2u * l);
                    {dst_var} = (u32x4){{
                        pack_f16_mul_i8_(dh, (i8)((i32)(w0 & 3u) - 1), (i8)((i32)((w0 >> 8) & 3u) - 1)),
                        pack_f16_mul_i8_(dh, (i8)((i32)((w0 >> 16) & 3u) - 1), (i8)((i32)((w0 >> 24) & 3u) - 1)),
                        pack_f16_mul_i8_(dh, (i8)((i32)(w1 & 3u) - 1), (i8)((i32)((w1 >> 8) & 3u) - 1)),
                        pack_f16_mul_i8_(dh, (i8)((i32)((w1 >> 16) & 3u) - 1), (i8)((i32)((w1 >> 24) & 3u) - 1))}};"""
        elif tname == "q2_k":
            body = f"""                    const u8 * bp = a_b + (u64)row * a_nb1 + (u64)(k0 >> 8) * 84u;
                    const u32 j0 = k0 & 255u, h = j0 >> 7, jl = j0 & 127u, j4 = jl >> 5, pos = jl & 31u;
                    u32 sc = bp[h * 8u + j4 * 2u + (pos >> 4)];
                    f16 dl = (*(const f16_u *)(bp + 80u)) * (f16)(u16)(sc & 15u);
                    f16 ml = -(*(const f16_u *)(bp + 82u)) * (f16)(u16)(sc >> 4);
                    f16x2 dlv = {{dl, dl}}, mlv = {{ml, ml}};
                    u32 w0 = (*(const u32_u *)(bp + 16u + h * 32u + pos)) >> (2u * j4);
                    u32 w1 = (*(const u32_u *)(bp + 20u + h * 32u + pos)) >> (2u * j4);
                    {dst_var} = (u32x4){{
                        pack_f16_fma_u4_(dlv, mlv, w0 & 3u, (w0 >> 8) & 3u),
                        pack_f16_fma_u4_(dlv, mlv, (w0 >> 16) & 3u, (w0 >> 24) & 3u),
                        pack_f16_fma_u4_(dlv, mlv, w1 & 3u, (w1 >> 8) & 3u),
                        pack_f16_fma_u4_(dlv, mlv, (w1 >> 16) & 3u, (w1 >> 24) & 3u)}};"""
        elif tname == "iq2_xxs":
            garr = "lds_g" if use_lds_g else "iq2xxs_grid"
            body = f"""                    const u8 * bp = a_b + (u64)row * a_nb1 + (u64)(k0 >> 8) * 66u;
                    const u32 j0 = k0 & 255u, ib = j0 >> 5, l = (j0 >> 3) & 3u;
                    const u8 * base = bp + 2u + 8u * ib;
                    u32 aux1 = *(const u32_u *)(base + 4u);
                    f16 db = (f16)(fp16_to_f32(*(const u16_u *)bp) * (0.5f + (float)(aux1 >> 28)) * 0.25f);
                    f16x2 dbv = {{db, db}};
                    u32 sg = w14d_ksigns7_((aux1 >> (7u * l)) & 127u);
                    u64 g = {garr}[base[l]];
                    u32 p0, p1, p2, p3;
                    w14d_pack_f16_mul_u8_sgn_(dbv, (u32)g, sg, &p0, &p1);
                    w14d_pack_f16_mul_u8_sgn_(dbv, (u32)(g >> 32), sg >> 4, &p2, &p3);
                    {dst_var} = (u32x4){{p0, p1, p2, p3}};"""
        elif tname == "iq2_xs":
            garr = "lds_g" if use_lds_g else "iq2xs_grid"
            body = f"""                    const u8 * bp = a_b + (u64)row * a_nb1 + (u64)(k0 >> 8) * 74u;
                    const u32 j0 = k0 & 255u, ib = j0 >> 5, l = (j0 >> 3) & 3u;
                    u32 q = *(const u16_u *)(bp + 2u + 2u * (4u * ib + l));
                    u32 sc = bp[66u + ib];
                    u32 nib = (l < 2u) ? (sc & 15u) : (sc >> 4);
                    f16 db = (f16)(fp16_to_f32(*(const u16_u *)bp) * (0.5f + (float)nib) * 0.25f);
                    f16x2 dbv = {{db, db}};
                    u32 sg = w14d_ksigns7_((q >> 9) & 127u);
                    u64 g = {garr}[q & 511u];
                    u32 p0, p1, p2, p3;
                    w14d_pack_f16_mul_u8_sgn_(dbv, (u32)g, sg, &p0, &p1);
                    w14d_pack_f16_mul_u8_sgn_(dbv, (u32)(g >> 32), sg >> 4, &p2, &p3);
                    {dst_var} = (u32x4){{p0, p1, p2, p3}};"""
        elif tname == "iq2_s":
            garr = "lds_g" if use_lds_g else "iq2s_grid"
            body = f"""                    const u8 * bp = a_b + (u64)row * a_nb1 + (u64)(k0 >> 8) * 82u;
                    const u32 j0 = k0 & 255u, ib = j0 >> 5, l = (j0 >> 3) & 3u;
                    u32 qh = bp[66u + ib];
                    u32 gidx = (u32)bp[2u + 4u * ib + l] | ((qh << (8u - 2u * l)) & 0x300u);
                    u32 sc = bp[74u + ib];
                    u32 nib = (l < 2u) ? (sc & 15u) : (sc >> 4);
                    f16 db = (f16)(fp16_to_f32(*(const u16_u *)bp) * (0.5f + (float)nib) * 0.25f);
                    f16x2 dbv = {{db, db}};
                    u32 sg = bp[34u + 4u * ib + l];
                    u64 g = {garr}[gidx];
                    u32 p0, p1, p2, p3;
                    w14d_pack_f16_mul_u8_sgn_(dbv, (u32)g, sg, &p0, &p1);
                    w14d_pack_f16_mul_u8_sgn_(dbv, (u32)(g >> 32), sg >> 4, &p2, &p3);
                    {dst_var} = (u32x4){{p0, p1, p2, p3}};"""
        elif tname == "iq3_xxs":
            garr = "lds_g" if use_lds_g else "iq3xxs_grid"
            body = f"""                    const u8 * bp = a_b + (u64)row * a_nb1 + (u64)(k0 >> 8) * 98u;
                    const u32 j0 = k0 & 255u, ib = j0 >> 5, l = (j0 >> 3) & 3u;
                    u32 ss = *(const u32_u *)(bp + 66u + 4u * ib);
                    f16 db = (f16)(fp16_to_f32(*(const u16_u *)bp) * (0.5f + (float)(ss >> 28)) * 0.5f);
                    f16x2 dbv = {{db, db}};
                    u32 sg = w14d_ksigns7_((ss >> (7u * l)) & 127u);
                    const u8 * lp = bp + 2u + 8u * ib + 2u * l;
                    u32 g0 = {garr}[lp[0]], g1 = {garr}[lp[1]];
                    u32 p0, p1, p2, p3;
                    w14d_pack_f16_mul_u8_sgn_(dbv, g0, sg, &p0, &p1);
                    w14d_pack_f16_mul_u8_sgn_(dbv, g1, sg >> 4, &p2, &p3);
                    {dst_var} = (u32x4){{p0, p1, p2, p3}};"""
        elif tname == "iq3_s":
            garr = "lds_g" if use_lds_g else "iq3s_grid"
            body = f"""                    const u8 * bp = a_b + (u64)row * a_nb1 + (u64)(k0 >> 8) * 110u;
                    const u32 j0 = k0 & 255u, p = j0 >> 6, sub = (j0 >> 5) & 1u, l = (j0 >> 3) & 3u;
                    u32 sc = bp[106u + p];
                    u32 nib = sub ? (sc >> 4) : (sc & 15u);
                    f16 db = (*(const f16_u *)bp) * (f16)(1u + 2u * nib);
                    f16x2 dbv = {{db, db}};
                    u32 qh = bp[66u + 2u * p + sub];
                    u32 sg = bp[74u + (j0 >> 3)];
                    const u8 * lp = bp + 2u + 16u * p + 8u * sub + 2u * l;
                    u32 g0 = {garr}[(u32)lp[0] | (((qh >> (2u * l)) & 1u) << 8)];
                    u32 g1 = {garr}[(u32)lp[1] | (((qh >> (2u * l + 1u)) & 1u) << 8)];
                    u32 p0, p1, p2, p3;
                    w14d_pack_f16_mul_u8_sgn_(dbv, g0, sg, &p0, &p1);
                    w14d_pack_f16_mul_u8_sgn_(dbv, g1, sg >> 4, &p2, &p3);
                    {dst_var} = (u32x4){{p0, p1, p2, p3}};"""
        elif tname == "iq1_s":
            garr = "lds_g" if use_lds_g else "iq1s_grid"
            body = f"""                    const u8 * bp = a_b + (u64)row * a_nb1 + (u64)(k0 >> 8) * 50u;
                    const u32 j0 = k0 & 255u, ib = j0 >> 5, l = (j0 >> 3) & 3u;
                    u32 qh = *(const u16_u *)(bp + 34u + 2u * ib);
                    u32 gidx = (u32)bp[2u + 4u * ib + l] | (((qh >> (3u * l)) & 7u) << 8);
                    f16 dl = (*(const f16_u *)bp) * (f16)(2u * ((qh >> 12) & 7u) + 1u);
                    f16 delta = (qh & 0x8000u) ? (f16)(-0.125f) : (f16)(0.125f);
                    f16 off_v = dl * delta;
                    f16x2 dlv = {{dl, dl}}, ov = {{off_v, off_v}};
                    u64 g = {garr}[gidx];
                    u32 p0, p1, p2, p3;
                    w14d_pack_f16_fma_i8_(dlv, ov, (u32)g, &p0, &p1);
                    w14d_pack_f16_fma_i8_(dlv, ov, (u32)(g >> 32), &p2, &p3);
                    {dst_var} = (u32x4){{p0, p1, p2, p3}};"""
        elif tname == "iq1_m":
            garr = "lds_g" if use_lds_g else "iq1s_grid"
            body = f"""                    const u8 * bp = a_b + (u64)row * a_nb1 + (u64)(k0 >> 8) * 56u;
                    const u32 j0 = k0 & 255u, ib = j0 >> 5, l = (j0 >> 3) & 3u;
                    u16 sc0 = *(const u16_u *)(bp + 48u), sc1 = *(const u16_u *)(bp + 50u);
                    u16 sc2 = *(const u16_u *)(bp + 52u), sc3 = *(const u16_u *)(bp + 54u);
                    union {{ u16 u; f16 f; }} df_;
                    df_.u = (u16)((sc0 >> 12) | ((sc1 >> 8) & 0x00f0u) | ((sc2 >> 4) & 0x0f00u) | (sc3 & 0xf000u));
                    u16 sc = *(const u16_u *)(bp + 48u + 2u * (ib >> 1));
                    u32 sh = ((u32)sc >> (6u * (ib & 1u))) >> (l < 2u ? 0u : 3u);
                    f16 dl = df_.f * (f16)(2u * (sh & 7u) + 1u);
                    u32 qhb = bp[32u + 2u * ib + (l >> 1)];
                    u32 gidx = (u32)bp[4u * ib + l] | ((qhb << ((l & 1u) ? 4u : 8u)) & 0x700u);
                    u32 dbit = qhb & ((l & 1u) ? 0x80u : 0x08u);
                    f16 delta = dbit ? (f16)(-0.125f) : (f16)(0.125f);
                    f16 off_v = dl * delta;
                    f16x2 dlv = {{dl, dl}}, ov = {{off_v, off_v}};
                    u64 g = {garr}[gidx];
                    u32 p0, p1, p2, p3;
                    w14d_pack_f16_fma_i8_(dlv, ov, (u32)g, &p0, &p1);
                    w14d_pack_f16_fma_i8_(dlv, ov, (u32)(g >> 32), &p2, &p3);
                    {dst_var} = (u32x4){{p0, p1, p2, p3}};"""
        else:
            raise ValueError(tname)
        return f"""            {{
                const u32 row = {row_expr};
                const u32 k0 = {k0_expr};
                if ({cond_expr}) {{
{body}
                }} else {{
                    {dst_var} = (u32x4){{0, 0, 0, 0}};
                }}
            }}"""

    def w14d_run_slice_bk32(la_nm, lb_nm, ks_val):
        c0 = f"(({ks_val // 8}u ^ sw_r) * 8u)"
        c1 = f"(({ks_val // 8 + 1}u ^ sw_r) * 8u)"
        return f"""            {{
                const __attribute__((address_space(3))) f16 * ap0 = {la_nm} + a_r_off + {c0};
                const __attribute__((address_space(3))) f16 * ap1 = {la_nm} + a_r_off + {c1};
                const __attribute__((address_space(3))) f16 * bp0 = {lb_nm} + b_r_off + {c0};
                const __attribute__((address_space(3))) f16 * bp1 = {lb_nm} + b_r_off + {c1};
                f16x16 fa0 = lds_ld2_f16_(ap0,           ap1);
                f16x16 fa1 = lds_ld2_f16_(ap0 + 16u*32u, ap1 + 16u*32u);
                f16x16 fa2 = lds_ld2_f16_(ap0 + 32u*32u, ap1 + 32u*32u);
                f16x16 fa3 = lds_ld2_f16_(ap0 + 48u*32u, ap1 + 48u*32u);
                f16x16 fb_c = lds_ld2_f16_(bp0,           bp1);
                f16x16 fb_n = lds_ld2_f16_(bp0 + 16u*32u, bp1 + 16u*32u);
                __builtin_amdgcn_s_setprio(1);
                acc_0_0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fb_c, fa0, acc_0_0);
                acc_0_1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fb_c, fa1, acc_0_1);
                acc_0_2 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fb_c, fa2, acc_0_2);
                acc_0_3 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fb_c, fa3, acc_0_3);
                __builtin_amdgcn_s_setprio(0);
                fb_c = lds_ld2_f16_(bp0 + 32u*32u, bp1 + 32u*32u);
                __builtin_amdgcn_s_setprio(1);
                acc_1_0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fb_n, fa0, acc_1_0);
                acc_1_1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fb_n, fa1, acc_1_1);
                acc_1_2 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fb_n, fa2, acc_1_2);
                acc_1_3 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fb_n, fa3, acc_1_3);
                __builtin_amdgcn_s_setprio(0);
                fb_n = lds_ld2_f16_(bp0 + 48u*32u, bp1 + 48u*32u);
                __builtin_amdgcn_s_setprio(1);
                acc_2_0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fb_c, fa0, acc_2_0);
                acc_2_1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fb_c, fa1, acc_2_1);
                acc_2_2 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fb_c, fa2, acc_2_2);
                acc_2_3 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fb_c, fa3, acc_2_3);
                acc_3_0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fb_n, fa0, acc_3_0);
                acc_3_1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fb_n, fa1, acc_3_1);
                acc_3_2 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fb_n, fa2, acc_3_2);
                acc_3_3 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fb_n, fa3, acc_3_3);
                __builtin_amdgcn_s_setprio(0);
            }}"""

    acc_init_256 = "\n".join(f"    f32x8 acc_{tn}_{tm} = {{0,0,0,0,0,0,0,0}};" for tn in range(4) for tm in range(4))
    stores_256 = ["    if (sa_ptr) {", "        const float sa_scale = *sa_ptr;", "        #pragma unroll", "        for (u32 ii = 0u; ii < 8u; ++ii) {"]
    for tn in range(4):
        for tm in range(4):
            stores_256.append(f"            acc_{tn}_{tm}[ii] *= sa_scale;")
    stores_256.extend(["        }", "    }", "    if (m_full && n_full) {"])
    for tn in range(4):
        stores_256.append(f"        {{ const u32 tok_b = n_tile * 256u + wn * 64u + {tn*16}u + lane_half;")
        for tm in range(4):
            stores_256.append(f"          {{ const u32 row = m_tile * 128u + wm * 64u + {tm*16}u + lane_rc;")
            stores_256.append("            #pragma unroll")
            stores_256.append("            for (u32 ii = 0u; ii < 8u; ++ii) {")
            stores_256.append(f"                *(float *)(c_b + (u64)(tok_b + ii * 2u) * c_nb1 + (u64)row * c_nb0) = acc_{tn}_{tm}[ii];")
            stores_256.append("            } }")
        stores_256.append("        }")
    stores_256.append("    } else {")
    for tn in range(4):
        stores_256.append(f"        {{ const u32 tok_b = n_tile * 256u + wn * 64u + {tn*16}u + lane_half;")
        for tm in range(4):
            stores_256.append(f"          {{ const u32 row = m_tile * 128u + wm * 64u + {tm*16}u + lane_rc;")
            stores_256.append("            if (row < n) {")
            stores_256.append("                #pragma unroll")
            stores_256.append("                for (u32 ii = 0u; ii < 8u; ++ii) {")
            stores_256.append("                    u32 tok = tok_b + ii * 2u;")
            stores_256.append(f"                    if (tok < m) *(float *)(c_b + (u64)tok * c_nb1 + (u64)row * c_nb0) = acc_{tn}_{tm}[ii];")
            stores_256.append("                }")
            stores_256.append("            } }")
        stores_256.append("        }")
    stores_256.append("    }")

    def w14d_slice_64(ks_val):
        return f"""            {{
                f16x16 fa0 = lds_load_f16x16_bk64_(lds_a, wm * 32u + lane_rc, {ks_val}u);
                f16x16 fa1 = lds_load_f16x16_bk64_(lds_a, wm * 32u + 16u + lane_rc, {ks_val}u);
                f16x16 fb0 = lds_load_f16x16_bk64_(lds_b, wn * 32u + lane_rc, {ks_val}u);
                f16x16 fb1 = lds_load_f16x16_bk64_(lds_b, wn * 32u + 16u + lane_rc, {ks_val}u);
                __builtin_amdgcn_s_setprio(1);
                acc_0_0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fb0, fa0, acc_0_0);
                acc_0_1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fb0, fa1, acc_0_1);
                acc_1_0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fb1, fa0, acc_1_0);
                acc_1_1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fb1, fa1, acc_1_1);
                __builtin_amdgcn_s_setprio(0);
            }}"""

    stores_64 = []
    for tn in range(2):
        stores_64.append(f"    {{ const u32 tok_b = n_tile * 64u + wn * 32u + {tn*16}u + lane_half;")
        for tm in range(2):
            stores_64.append(f"      {{ const u32 row = m_tile * 64u + wm * 32u + {tm*16}u + lane_rc;")
            stores_64.append("        if (row < n) {")
            stores_64.append("            #pragma unroll")
            stores_64.append("            for (u32 ii = 0u; ii < 8u; ++ii) {")
            stores_64.append("                u32 tok = tok_b + ii * 2u;")
            stores_64.append(f"                if (tok < m) *(float *)(c_b + (u64)tok * c_nb1 + (u64)row * c_nb0) = acc_{tn}_{tm}[ii];")
            stores_64.append("            }")
            stores_64.append("        } }")
        stores_64.append("    }")

    # Keep BitNet tq2_0 (128x256 + 64) and LFM2.5 iq3_s (128x256); other rare quants route to universal k_mm_generic / WMMA generic
    for wt in ("tq2_0", "iq3_s"):
        # --- 4A. k_wmma_128x256_<wt> (vectorized + software-pipelined + LDS grid where <= 65536B!) ---
        g_init_256, use_lds_256 = w14d_wmma_grid_init(wt, 256, True)
        def a256(p, kb, dv, fast):
            c_e = "true" if fast else "(row < n && k0 < k)"
            return f"            u32x4 {dv} = {{0,0,0,0}};\n" + w14d_wmma_load8(wt, f"m_tile * 128u + sr0 + {p*64}u", f"({kb}) + g4 * 8u", dv, c_e, use_lds_256)
        def b256(p, kb, dv, fast):
            if fast:
                return f"            u32x4 {dv} = *(const u32x4 *)(b_b + (u64)(n_tile*256u + sr0 + {p*64}u) * b_nb1 + (u64)(({kb}) + g4*8u) * 2u);"
            return f"            u32x4 {dv} = (n_tile*256u + sr0 + {p*64}u < m) ? *(const u32x4 *)(b_b + (u64)(n_tile*256u + sr0 + {p*64}u) * b_nb1 + (u64)(({kb}) + g4*8u) * 2u) : (u32x4){{0,0,0,0}};"
        def step256(la_rd, lb_rd, la_wr, lb_wr, kb_v):
            return f"""            {{
{a256(0, kb_v, "ta0", True)}
{a256(1, kb_v, "ta1", True)}
{b256(0, kb_v, "tb0", True)}
{b256(1, kb_v, "tb1", True)}
{w14d_run_slice_bk32(la_rd, lb_rd, 0)}
                *(__attribute__((address_space(3))) u32x4 *)({la_wr} + s_off)           = ta0;
                *(__attribute__((address_space(3))) u32x4 *)({la_wr} + s_off +  64u*32u) = ta1;
                *(__attribute__((address_space(3))) u32x4 *)({lb_wr} + s_off)           = tb0;
                *(__attribute__((address_space(3))) u32x4 *)({lb_wr} + s_off +  64u*32u) = tb1;
            }}
            {{
{b256(2, kb_v, "tb2", True)}
{b256(3, kb_v, "tb3", True)}
{w14d_run_slice_bk32(la_rd, lb_rd, 16)}
                *(__attribute__((address_space(3))) u32x4 *)({lb_wr} + s_off + 128u*32u) = tb2;
                *(__attribute__((address_space(3))) u32x4 *)({lb_wr} + s_off + 192u*32u) = tb3;
            }}"""

        body_w256 = f"""
    __attribute__((address_space(3), aligned(16))) static f16 la0[128 * 32];
    __attribute__((address_space(3), aligned(16))) static f16 la1[128 * 32];
    __attribute__((address_space(3), aligned(16))) static f16 lb0[256 * 32];
    __attribute__((address_space(3), aligned(16))) static f16 lb1[256 * 32];
{g_init_256}
    const u32 tid = LID_X(), wid = tid >> 5, lane = tid & 31u;
    const u32 sr0 = tid >> 2, g4 = tid & 3u;
    const u32 wg = WG_X();
    const u32 m_tiles = (n + 127u) / 128u;
    const u32 grp_sz = (n_tiles <= 2u) ? 20u : ((n_tiles >= 4u) ? 8u : 16u);
    const u32 grp_wgs = grp_sz * n_tiles;
    const u32 grp_id = wg / grp_wgs;
    const u32 first_m = grp_id * grp_sz;
    const u32 grp_m = (m_tiles - first_m < grp_sz) ? (m_tiles - first_m) : grp_sz;
    const u32 in_grp = wg - grp_id * grp_wgs;
    const u32 m_tile = first_m + (in_grp % grp_m);
    const u32 nt_raw = in_grp / grp_m;
    const u32 n_tile = (grp_id & 1u) ? (n_tiles - 1u - nt_raw) : nt_raw;
    const u32 bz = WG_Z(), b2 = bz % batch2, b3 = bz / batch2;
    const u8 * a_b = a + (u64)(b2 / r2) * a_nb2 + (u64)(b3 / r3) * a_nb3;
    const u8 * b_b = b + (u64)b2 * b_nb2 + (u64)b3 * b_nb3;
    u8 * c_b = c + (u64)b2 * c_nb2 + (u64)b3 * c_nb3;
    const u32 wm = wid & 1u, wn = wid >> 1;
    const u32 lane_rc = lane & 15u, lane_half = lane >> 4;
    const u32 sw_r = (lane_rc >> 1) & 3u;
    const u32 a_r_off = (wm * 64u + lane_rc) * 32u;
    const u32 b_r_off = (wn * 64u + lane_rc) * 32u;
    const u32 s_off = sr0 * 32u + (g4 ^ ((sr0 >> 1) & 3u)) * 8u;
    const bool m_full = (m_tile * 128u + 128u <= n);
    const bool n_full = (n_tile * 256u + 256u <= m);
{acc_init_256}
    const u32 nk = (k + 31u) >> 5;
    if (m_full && n_full && (k & 31u) == 0u && nk >= 4u && (nk & 1u) == 0u) {{
        {{
            const u32 kb0 = 0u;
{a256(0, "kb0", "ta0", True)}
{a256(1, "kb0", "ta1", True)}
            *(__attribute__((address_space(3))) u32x4 *)(la0 + s_off)           = ta0;
            *(__attribute__((address_space(3))) u32x4 *)(la0 + s_off +  64u*32u) = ta1;
{b256(0, "kb0", "tb0", True)}
{b256(1, "kb0", "tb1", True)}
{b256(2, "kb0", "tb2", True)}
{b256(3, "kb0", "tb3", True)}
            *(__attribute__((address_space(3))) u32x4 *)(lb0 + s_off)           = tb0;
            *(__attribute__((address_space(3))) u32x4 *)(lb0 + s_off +  64u*32u) = tb1;
            *(__attribute__((address_space(3))) u32x4 *)(lb0 + s_off + 128u*32u) = tb2;
            *(__attribute__((address_space(3))) u32x4 *)(lb0 + s_off + 192u*32u) = tb3;
        }}
        BARRIER();
        for (u32 ki = 0u; ki + 2u < nk; ki += 2u) {{
            {{
                const u32 kb1 = (ki + 1u) << 5;
{step256("la0", "lb0", "la1", "lb1", "kb1")}
                BARRIER();
            }}
            {{
                const u32 kb2 = (ki + 2u) << 5;
{step256("la1", "lb1", "la0", "lb0", "kb2")}
                BARRIER();
            }}
        }}
        {{
            const u32 kbl = (nk - 1u) << 5;
{step256("la0", "lb0", "la1", "lb1", "kbl")}
            BARRIER();
{w14d_run_slice_bk32("la1", "lb1", 0)}
{w14d_run_slice_bk32("la1", "lb1", 16)}
        }}
    }} else if (nk > 0u) {{
        for (u32 ki = 0u; ki < nk; ++ki) {{
            const u32 kb = ki << 5;
            {{
{a256(0, "kb", "ta0", False)}
{a256(1, "kb", "ta1", False)}
                *(__attribute__((address_space(3))) u32x4 *)(la0 + s_off)           = ta0;
                *(__attribute__((address_space(3))) u32x4 *)(la0 + s_off +  64u*32u) = ta1;
            }}
            {{
{b256(0, "kb", "tb0", False)}
{b256(1, "kb", "tb1", False)}
{b256(2, "kb", "tb2", False)}
{b256(3, "kb", "tb3", False)}
                *(__attribute__((address_space(3))) u32x4 *)(lb0 + s_off)           = tb0;
                *(__attribute__((address_space(3))) u32x4 *)(lb0 + s_off +  64u*32u) = tb1;
                *(__attribute__((address_space(3))) u32x4 *)(lb0 + s_off + 128u*32u) = tb2;
                *(__attribute__((address_space(3))) u32x4 *)(lb0 + s_off + 192u*32u) = tb3;
            }}
            BARRIER();
{w14d_run_slice_bk32("la0", "lb0", 0)}
{w14d_run_slice_bk32("la0", "lb0", 16)}
            BARRIER();
        }}
    }}
{chr(10).join(stores_256)}"""
        out.append(emit_kernel(f"k_wmma_128x256_{wt}", wmma_params_256, body_w256,
                               "amdgpu_flat_work_group_size(256, 256)"))

        # --- 4B. k_wmma_64_<wt> (vectorized + LDS grid for ALL 9 formats!) ---
        g_init_64, use_lds_64 = w14d_wmma_grid_init(wt, 128, False)
        pro64 = []
        for p in range(4):
            pro64.append(w14d_wmma_load8(wt, f"m_tile * 64u + sr0 + {p*16}u", "kbase0 + g8 * 8u", f"pa{p}", "(a_inb || (row < n && k0 < k))", use_lds_64))
        for p in range(4):
            pro64.append(f"            {{ const u32 tok = n_tile * 64u + sr0 + {p*16}u; pb{p} = (n_full || tok < m) ? *(const u32x4 *)(b_b + (u64)tok * b_nb1 + (u64)(kbase0 + g8 * 8u) * 2u) : (u32x4){{0,0,0,0}}; }}")
        inter64 = []
        for p in range(4):
            inter64.append(f"            {{ const u32 tok = n_tile * 64u + sr0 + {p*16}u; pb{p} = (n_full || tok < m) ? *(const u32x4 *)(b_b + (u64)tok * b_nb1 + (u64)(kbase_nxt + g8 * 8u) * 2u) : (u32x4){{0,0,0,0}}; }}")
            inter64.append(w14d_slice_64(p * 16))
            inter64.append(w14d_wmma_load8(wt, f"m_tile * 64u + sr0 + {p*16}u", "kbase_nxt + g8 * 8u", f"pa{p}", "(a_inb || (row < n && k0 < k))", use_lds_64))
        commit_a64 = "\n".join(f"            {{ u32 rl = sr0 + {p*16}u; *(__attribute__((address_space(3))) u32x4 *)(lds_a + rl * 64u + (g8 ^ ((rl >> 1) & 7u)) * 8u) = pa{p}; }}" for p in range(4))
        commit_b64 = "\n".join(f"            {{ u32 rl = sr0 + {p*16}u; *(__attribute__((address_space(3))) u32x4 *)(lds_b + rl * 64u + (g8 ^ ((rl >> 1) & 7u)) * 8u) = pb{p}; }}" for p in range(4))
        epi64 = "\n".join(w14d_slice_64(p * 16) for p in range(4))

        body_w64 = f"""
    __attribute__((address_space(3), aligned(16))) static f16 lds_a[64 * 64];
    __attribute__((address_space(3), aligned(16))) static f16 lds_b[64 * 64];
{g_init_64}
    const u32 tid = LID_X(), wid = tid >> 5, lane = tid & 31u;
    const u32 sr0 = tid >> 3, g8 = tid & 7u;
    const u32 wg = WG_X();
    const u32 m_tiles = (n + 63u) / 64u;
    const u32 grp_wgs = 8u * n_tiles;
    const u32 grp_id = wg / grp_wgs;
    const u32 first_m = grp_id * 8u;
    const u32 grp_m = (m_tiles - first_m < 8u) ? (m_tiles - first_m) : 8u;
    const u32 in_grp = wg - grp_id * grp_wgs;
    const u32 m_tile = first_m + (in_grp % grp_m);
    const u32 n_tile = in_grp / grp_m;
    const u32 bz = WG_Z();
    const u32 b2 = (bz == 0u) ? 0u : (bz % batch2);
    const u32 b3 = (bz == 0u) ? 0u : (bz / batch2);
    const u8 * a_b = a + (u64)(b2 / r2) * a_nb2 + (u64)(b3 / r3) * a_nb3;
    const u8 * b_b = b + (u64)b2 * b_nb2 + (u64)b3 * b_nb3;
    u8 * c_b = c + (u64)b2 * c_nb2 + (u64)b3 * c_nb3;
    const u32 wm = wid & 1u, wn = wid >> 1;
    const u32 lane_rc = lane & 15u, lane_half = lane >> 4;
    const bool m_full = (m_tile * 64u + 64u <= n);
    const bool n_full = (n_tile * 64u + 64u <= m);
    f32x8 acc_0_0 = {{0,0,0,0,0,0,0,0}}, acc_0_1 = {{0,0,0,0,0,0,0,0}};
    f32x8 acc_1_0 = {{0,0,0,0,0,0,0,0}}, acc_1_1 = {{0,0,0,0,0,0,0,0}};
    const u32 nk = (k + 63u) >> 6;
    const u32 k_off = (nk > 8u) ? (nk >= 32u ? ((m_tile * 7u + n_tile * 13u) & 31u) : ((m_tile * 3u + n_tile * 5u) & 7u)) : 0u;
    if (nk > 0u) {{
        u32x4 pa0, pa1, pa2, pa3;
        u32x4 pb0, pb1, pb2, pb3;
        {{
            const u32 kbase0 = k_off << 6;
            const bool a_inb = m_full && (kbase0 + 64u <= k);
{chr(10).join(pro64)}
{commit_a64}
{commit_b64}
        }}
        BARRIER();
        for (u32 ki = 0u; ki + 1u < nk; ++ki) {{
            u32 ks_blk = ki + 1u + k_off;
            if (ks_blk >= nk) ks_blk -= nk;
            const u32 kbase_nxt = ks_blk << 6;
            const bool a_inb = m_full && (kbase_nxt + 64u <= k);
{chr(10).join(inter64)}
            BARRIER();
{commit_a64}
{commit_b64}
            BARRIER();
        }}
        {{
{epi64}
        }}
    }}
{chr(10).join(stores_64)}"""
        if wt == "tq2_0":
            out.append(emit_kernel(f"k_wmma_64_{wt}", wmma_params, body_w64,
                                   "amdgpu_flat_work_group_size(128, 128)"))

    # Universal M=1 GEMV for all rare GGML quant types via flash_type_info_ / flash_dq_type_ (0 spills, bx=128)
    body_mv1_allquant = r"""    (void)kfd_slc;
    const u32 lane = LID_X() & 31u;
    const u32 wid  = uni_u32_(LID_X() >> 5);
    const u32 row  = uni_u32_(WG_X() * 4u + wid);
    if (row >= n) return;
    u32 BLK, BLKB, BSH;
    flash_type_info_(atype, &BLK, &BLKB, &BSH);
    const u8 * arow = a + (u64)row * a_nb1;
    const float * bf = (const float *)b;
    const u32 nblocks = (k + BLK - 1u) >> BSH;
    float acc = 0.0f;
    if (BLK >= 32u) {
        #pragma clang loop unroll(disable)
        for (u32 bi = 0u; bi < nblocks; ++bi) {
            const u8 * blkptr = arow + (u64)bi * BLKB;
            const u32 kbase = bi << BSH;
            for (u32 e = 0u; e < BLK; e += 32u) {
                u32 j = e + lane;
                u32 kk = kbase + j;
                if (kk < k) acc += flash_dq_type_(atype, blkptr, j) * bf[kk];
            }
        }
    } else {
        #pragma clang loop unroll(disable)
        for (u32 bi = lane; bi < nblocks; bi += 32u) {
            const u8 * blkptr = arow + (u64)bi * BLKB;
            const u32 kbase = bi << BSH;
            for (u32 j = 0u; j < BLK; ++j) {
                u32 kk = kbase + j;
                if (kk < k) acc += flash_dq_type_(atype, blkptr, j) * bf[kk];
            }
        }
    }
    float res = mv_warp_sum_dpp_(acc);
    if (lane == 0u) *(float *)(c + (u64)row * c_nb0) = add_p ? (res + add_p[row]) : res;"""
    out.append(emit_kernel("k_mv1_allquant", mv_params + ["u32 kfd_slc", "u32 atype"], body_mv1_allquant, occ_128))

    # =========================================================================
    # 5) Two-Stage Screened lm_head v2: R=4 rows/warp 2-bit screen + exact rescore
    # =========================================================================
    # 5A) k_lmhead_2bit_screen (bx=128, 4 warps x 4 rows/warp = 16 rows/WG, gx=(n+15)/16, 0 LDS, 0 spills):
    #     Per-row split layout (nblocks = (k+127)>>7, row_stride = align16(nblocks*34)):
    #       qs[0..nblocks*32-1]: each u32 packs 16 2-bit codes interleaved across 4 bytes:
    #         byte b (0..3) = e[b] | (e[b+4]<<2) | (e[b+8]<<4) | (e[b+12]<<6)
    #       d[nblocks*32..nblocks*34-1]: FP16 scale per 128-elem block, w_i ~= d * (2*c_i - 3).
    #     Supports any k % 64 == 0 (incl. GPT-OSS k=2880); 4x b-reuse cuts VMEM b-loads by 4x!
    def _mk_lmhead_2bit_loop(ld):
        def _ld4(pfx, bvar):
            return (
                f"u32 _oq_{pfx} = ({bvar}) * 32u + q_half_off;\n"
                f"            u32x4 q0_{pfx} = {ld}_b128_(rw0, _oq_{pfx}), q1_{pfx} = {ld}_b128_(rw1, _oq_{pfx});\n"
                f"            u32x4 q2_{pfx} = {ld}_b128_(rw2, _oq_{pfx}), q3_{pfx} = {ld}_b128_(rw3, _oq_{pfx});\n"
                f"            u32 d0_{pfx} = 0u, d1_{pfx} = 0u, d2_{pfx} = 0u, d3_{pfx} = 0u;\n"
                f"            if (half == 0u) {{\n"
                f"                u32 _od_{pfx} = d_base + ({bvar}) * 2u;\n"
                f"                d0_{pfx} = (u32){ld}_b16_(rw0, _od_{pfx}); d1_{pfx} = (u32){ld}_b16_(rw1, _od_{pfx});\n"
                f"                d2_{pfx} = (u32){ld}_b16_(rw2, _od_{pfx}); d3_{pfx} = (u32){ld}_b16_(rw3, _od_{pfx});\n"
                f"            }}"
            )
        return f"""    if (nsteps > 0u) {{
        u32 bi_c = bi_l;
        {_ld4('c', 'bi_c')}
        #pragma clang loop unroll(disable)
        for (u32 s = 1u; s < nsteps; ++s) {{
            const float * bp_ = bf + (u64)bi_c * 128u + b_half_off;
            u32 bi_n = (s << 4) + bi_l;
            {_ld4('n', 'bi_n')}
            __builtin_amdgcn_sched_barrier(0);
            LM2B_ACC4_(d0_c, d1_c, d2_c, d3_c, q0_c, q1_c, q2_c, q3_c, bp_);
            bi_c = bi_n;
            q0_c = q0_n; q1_c = q1_n; q2_c = q2_n; q3_c = q3_n;
            d0_c = d0_n; d1_c = d1_n; d2_c = d2_n; d3_c = d3_n;
        }}
        {{
            const float * bp_ = bf + (u64)bi_c * 128u + b_half_off;
            u32x4 q0_t = {{0u,0u,0u,0u}}, q1_t = {{0u,0u,0u,0u}}, q2_t = {{0u,0u,0u,0u}}, q3_t = {{0u,0u,0u,0u}};
            u32 d0_t = 0u, d1_t = 0u, d2_t = 0u, d3_t = 0u;
            if (has_t) {{
                u32 _oq_t = b_t * 32u + q_half_off;
                q0_t = {ld}_b128_(rw0, _oq_t); q1_t = {ld}_b128_(rw1, _oq_t);
                q2_t = {ld}_b128_(rw2, _oq_t); q3_t = {ld}_b128_(rw3, _oq_t);
                if (half == 0u) {{
                    u32 _od_t = d_base + b_t * 2u;
                    d0_t = (u32){ld}_b16_(rw0, _od_t); d1_t = (u32){ld}_b16_(rw1, _od_t);
                    d2_t = (u32){ld}_b16_(rw2, _od_t); d3_t = (u32){ld}_b16_(rw3, _od_t);
                }}
            }}
            __builtin_amdgcn_sched_barrier(0);
            LM2B_ACC4_(d0_c, d1_c, d2_c, d3_c, q0_c, q1_c, q2_c, q3_c, bp_);
            if (has_t_b) {{
                LM2B_ACC4_(d0_t, d1_t, d2_t, d3_t, q0_t, q1_t, q2_t, q3_t, bf + (u64)b_t * 128u + b_half_off);
            }}
        }}
    }} else if (has_t) {{
        {_ld4('t', 'b_t')}
        __builtin_amdgcn_sched_barrier(0);
        if (has_t_b) {{
            LM2B_ACC4_(d0_t, d1_t, d2_t, d3_t, q0_t, q1_t, q2_t, q3_t, bf + (u64)b_t * 128u + b_half_off);
        }}
    }}"""

    def _mk_lmhead_2bit_loop_m4():
        return """        const bool use_slc = (uni_u32_(kfd_slc & 1u) != 0u);
        const u32 niter_m4 = uni_u32_(nsteps + ((nblocks > (nsteps << 4)) ? 1u : 0u));
        #pragma clang loop unroll(disable)
        for (u32 s = 0u; s < niter_m4; ++s) {
            const bool is_tail = (s == nsteps);
            const u32 bi_ = (s << 4) + bi_l;
            const bool do_ld = !is_tail || has_t;
            const bool do_acc = !is_tail || has_t_b;
            const u32 _oq_ = bi_ * 32u + q_half_off;
            u32x4 q0_ = {0u,0u,0u,0u}, q1_ = {0u,0u,0u,0u}, q2_ = {0u,0u,0u,0u}, q3_ = {0u,0u,0u,0u};
            u32 d0_ = 0u, d1_ = 0u, d2_ = 0u, d3_ = 0u;
            if (do_ld) {
                if (__builtin_expect(use_slc, 1)) {
                    q0_ = w14d_ld_slc_b128_(rw0, _oq_); q1_ = w14d_ld_slc_b128_(rw1, _oq_);
                    q2_ = w14d_ld_slc_b128_(rw2, _oq_); q3_ = w14d_ld_slc_b128_(rw3, _oq_);
                    if (half == 0u) {
                        const u32 _od_ = d_base + bi_ * 2u;
                        d0_ = (u32)w14d_ld_slc_b16_(rw0, _od_); d1_ = (u32)w14d_ld_slc_b16_(rw1, _od_);
                        d2_ = (u32)w14d_ld_slc_b16_(rw2, _od_); d3_ = (u32)w14d_ld_slc_b16_(rw3, _od_);
                    }
                } else {
                    q0_ = w14d_ld_c_b128_(rw0, _oq_); q1_ = w14d_ld_c_b128_(rw1, _oq_);
                    q2_ = w14d_ld_c_b128_(rw2, _oq_); q3_ = w14d_ld_c_b128_(rw3, _oq_);
                    if (half == 0u) {
                        const u32 _od_ = d_base + bi_ * 2u;
                        d0_ = (u32)w14d_ld_c_b16_(rw0, _od_); d1_ = (u32)w14d_ld_c_b16_(rw1, _od_);
                        d2_ = (u32)w14d_ld_c_b16_(rw2, _od_); d3_ = (u32)w14d_ld_c_b16_(rw3, _od_);
                    }
                }
            }
            const float fd0_ = fp16_to_f32((u16)LM2B_DPP_EVEN_(d0_));
            const float fd1_ = fp16_to_f32((u16)LM2B_DPP_EVEN_(d1_));
            const float fd2_ = fp16_to_f32((u16)LM2B_DPP_EVEN_(d2_));
            const float fd3_ = fp16_to_f32((u16)LM2B_DPP_EVEN_(d3_));
            const u64 b_off_ = (u64)bi_ * 128u + b_half_off;
            __builtin_amdgcn_sched_barrier(0);
            if (do_acc) {
                const float f20 = 2.0f * fd0_, f21 = 2.0f * fd1_, f22 = 2.0f * fd2_, f23 = 2.0f * fd3_;
                float bs0 = 0.0f, bs1 = 0.0f, bs2 = 0.0f, bs3 = 0.0f;
                #define LM2B_GRP4_(OFF_, QW0_, QW1_, QW2_, QW3_, SH_) do { \\
                    const u32 m0_ = ((QW0_) >> (SH_)) & 0x03030303u; \\
                    const u32 m1_ = ((QW1_) >> (SH_)) & 0x03030303u; \\
                    const u32 m2_ = ((QW2_) >> (SH_)) & 0x03030303u; \\
                    const u32 m3_ = ((QW3_) >> (SH_)) & 0x03030303u; \\
                    { f32x4 b_ = *(const f32x4 *)(bf0 + b_off_ + (OFF_)); bs0 += (b_[0]+b_[1])+(b_[2]+b_[3]); \\
                      a00 += f20 * w14d_dot4_u8_(m0_, b_); a10 += f21 * w14d_dot4_u8_(m1_, b_); \\
                      a20 += f22 * w14d_dot4_u8_(m2_, b_); a30 += f23 * w14d_dot4_u8_(m3_, b_); } \\
                    { f32x4 b_ = *(const f32x4 *)(bf1 + b_off_ + (OFF_)); bs1 += (b_[0]+b_[1])+(b_[2]+b_[3]); \\
                      a01 += f20 * w14d_dot4_u8_(m0_, b_); a11 += f21 * w14d_dot4_u8_(m1_, b_); \\
                      a21 += f22 * w14d_dot4_u8_(m2_, b_); a31 += f23 * w14d_dot4_u8_(m3_, b_); } \\
                    { f32x4 b_ = *(const f32x4 *)(bf2 + b_off_ + (OFF_)); bs2 += (b_[0]+b_[1])+(b_[2]+b_[3]); \\
                      a02 += f20 * w14d_dot4_u8_(m0_, b_); a12 += f21 * w14d_dot4_u8_(m1_, b_); \\
                      a22 += f22 * w14d_dot4_u8_(m2_, b_); a32 += f23 * w14d_dot4_u8_(m3_, b_); } \\
                    { f32x4 b_ = *(const f32x4 *)(bf3 + b_off_ + (OFF_)); bs3 += (b_[0]+b_[1])+(b_[2]+b_[3]); \\
                      a03 += f20 * w14d_dot4_u8_(m0_, b_); a13 += f21 * w14d_dot4_u8_(m1_, b_); \\
                      a23 += f22 * w14d_dot4_u8_(m2_, b_); a33 += f23 * w14d_dot4_u8_(m3_, b_); } \\
                    __builtin_amdgcn_sched_barrier(0); \\
                } while (0)
                #pragma unroll
                for (u32 w_ = 0u; w_ < 4u; ++w_) {
                    const u32 o_ = w_ * 16u;
                    const u32 qw0_ = q0_[w_], qw1_ = q1_[w_], qw2_ = q2_[w_], qw3_ = q3_[w_];
                    LM2B_GRP4_(o_ + 0u,  qw0_, qw1_, qw2_, qw3_, 0u);
                    LM2B_GRP4_(o_ + 4u,  qw0_, qw1_, qw2_, qw3_, 2u);
                    LM2B_GRP4_(o_ + 8u,  qw0_, qw1_, qw2_, qw3_, 4u);
                    LM2B_GRP4_(o_ + 12u, qw0_, qw1_, qw2_, qw3_, 6u);
                }
                #undef LM2B_GRP4_
                const float b30 = 3.0f * bs0, b31 = 3.0f * bs1, b32 = 3.0f * bs2, b33 = 3.0f * bs3;
                a00 -= fd0_ * b30; a01 -= fd0_ * b31; a02 -= fd0_ * b32; a03 -= fd0_ * b33;
                a10 -= fd1_ * b30; a11 -= fd1_ * b31; a12 -= fd1_ * b32; a13 -= fd1_ * b33;
                a20 -= fd2_ * b30; a21 -= fd2_ * b31; a22 -= fd2_ * b32; a23 -= fd2_ * b33;
                a30 -= fd3_ * b30; a31 -= fd3_ * b31; a32 -= fd3_ * b32; a33 -= fd3_ * b33;
            }
        }"""

    body_lmhead_2bit = f"""    const u32 lane = LID_X() & 31u;
    const u32 wid  = uni_u32_(LID_X() >> 5);
    const u32 r0   = uni_u32_((WG_X() * 4u + wid) * 4u);
    if (r0 >= n) return;
    const u32 m_u  = uni_u32_(m);
    const bool has1      = (r0 + 1u < n);
    const bool has2      = (r0 + 2u < n);
    const bool has3      = (r0 + 3u < n);
    const u32 nblocks    = (k + 127u) >> 7;
    const u32 nsteps     = (k >> 7) >> 4;
    const u32 bi_l       = lane >> 1;
    const u32 half       = lane & 1u;
    const u32 q_half_off = half * 16u;
    const u32 b_half_off = half * 64u;
    const u32 d_base     = nblocks * 32u;
    const u32 b_t        = (nsteps << 4) + bi_l;
    const bool has_t     = (b_t < nblocks);
    const bool has_t_b   = has_t && ((b_t * 128u + b_half_off) < k);
    const u8 * p0 = w2 + (u64)r0 * row_stride;
    __amdgpu_buffer_rsrc_t rw0 = w14d_buf_rsrc_(p0, (u32)row_stride);
    __amdgpu_buffer_rsrc_t rw1 = w14d_buf_rsrc_(has1 ? (p0 + row_stride)      : p0, (u32)row_stride);
    __amdgpu_buffer_rsrc_t rw2 = w14d_buf_rsrc_(has2 ? (p0 + row_stride * 2u) : p0, (u32)row_stride);
    __amdgpu_buffer_rsrc_t rw3 = w14d_buf_rsrc_(has3 ? (p0 + row_stride * 3u) : p0, (u32)row_stride);
    #define LM2B_DPP_EVEN_(V_) ((u32)__builtin_amdgcn_mov_dpp((int)(V_), 0xa0, 0xf, 0xf, true))
    if (__builtin_expect(m_u <= 1u, 1)) {{
        const float * bf = (const float *)b;
        float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
        #define LM2B_ACC4_(D0_, D1_, D2_, D3_, Q0_, Q1_, Q2_, Q3_, BP_) do {{ \\
            float s0_ = 0.0f, s1_ = 0.0f, s2_ = 0.0f, s3_ = 0.0f, bs_ = 0.0f; \\
            _Pragma("unroll") \\
            for (u32 w_ = 0u; w_ < 4u; ++w_) {{ \\
                const float * p_ = (BP_) + w_ * 16u; \\
                f32x4 v0_ = *(const f32x4 *)(p_ + 0u),  v1_ = *(const f32x4 *)(p_ + 4u); \\
                f32x4 v2_ = *(const f32x4 *)(p_ + 8u),  v3_ = *(const f32x4 *)(p_ + 12u); \\
                bs_ += (((v0_[0]+v0_[1])+(v0_[2]+v0_[3])) + ((v1_[0]+v1_[1])+(v1_[2]+v1_[3]))) \\
                     + (((v2_[0]+v2_[1])+(v2_[2]+v2_[3])) + ((v3_[0]+v3_[1])+(v3_[2]+v3_[3]))); \\
                u32 qw0_ = (Q0_)[w_], qw1_ = (Q1_)[w_], qw2_ = (Q2_)[w_], qw3_ = (Q3_)[w_]; \\
                s0_ += (w14d_dot4_u8_(qw0_ & 0x03030303u, v0_) + w14d_dot4_u8_((qw0_ >> 2) & 0x03030303u, v1_)) \\
                     + (w14d_dot4_u8_((qw0_ >> 4) & 0x03030303u, v2_) + w14d_dot4_u8_((qw0_ >> 6) & 0x03030303u, v3_)); \\
                s1_ += (w14d_dot4_u8_(qw1_ & 0x03030303u, v0_) + w14d_dot4_u8_((qw1_ >> 2) & 0x03030303u, v1_)) \\
                     + (w14d_dot4_u8_((qw1_ >> 4) & 0x03030303u, v2_) + w14d_dot4_u8_((qw1_ >> 6) & 0x03030303u, v3_)); \\
                s2_ += (w14d_dot4_u8_(qw2_ & 0x03030303u, v0_) + w14d_dot4_u8_((qw2_ >> 2) & 0x03030303u, v1_)) \\
                     + (w14d_dot4_u8_((qw2_ >> 4) & 0x03030303u, v2_) + w14d_dot4_u8_((qw2_ >> 6) & 0x03030303u, v3_)); \\
                s3_ += (w14d_dot4_u8_(qw3_ & 0x03030303u, v0_) + w14d_dot4_u8_((qw3_ >> 2) & 0x03030303u, v1_)) \\
                     + (w14d_dot4_u8_((qw3_ >> 4) & 0x03030303u, v2_) + w14d_dot4_u8_((qw3_ >> 6) & 0x03030303u, v3_)); \\
                __builtin_amdgcn_sched_barrier(0); \\
            }} \\
            float b3_ = 3.0f * bs_; \\
            acc0 += fp16_to_f32((u16)LM2B_DPP_EVEN_(D0_)) * (2.0f * s0_ - b3_); \\
            acc1 += fp16_to_f32((u16)LM2B_DPP_EVEN_(D1_)) * (2.0f * s1_ - b3_); \\
            acc2 += fp16_to_f32((u16)LM2B_DPP_EVEN_(D2_)) * (2.0f * s2_ - b3_); \\
            acc3 += fp16_to_f32((u16)LM2B_DPP_EVEN_(D3_)) * (2.0f * s3_ - b3_); \\
        }} while (0)
        if (__builtin_expect(uni_u32_(kfd_slc & 1u) != 0u, 1)) {{
{_mk_lmhead_2bit_loop("w14d_ld_slc")}
        }} else {{
{_mk_lmhead_2bit_loop("w14d_ld_c")}
        }}
        #undef LM2B_ACC4_
        float o0, o1, o2, o3;
        w14d_warp_sum4_dpp_(&o0, &o1, &o2, &o3, acc0, acc1, acc2, acc3);
        if (lane == 0u) {{
            dst[r0 + 0u] = add_p ? (o0 + add_p[r0 + 0u]) : o0;
            if (has1) dst[r0 + 1u] = add_p ? (o1 + add_p[r0 + 1u]) : o1;
            if (has2) dst[r0 + 2u] = add_p ? (o2 + add_p[r0 + 2u]) : o2;
            if (has3) dst[r0 + 3u] = add_p ? (o3 + add_p[r0 + 3u]) : o3;
        }}
    }} else {{
        const u32 m_off = uni_u32_(WG_Y() * 4u);
        if (m_off >= m_u) return;
        const u32 m_rem = uni_u32_(m_u - m_off);
        const u8 * b_base = b + (u64)m_off * b_nb1;
        const float * bf0 = (const float *)(b_base);
        const float * bf1 = (const float *)(b_base + (u64)(m_rem > 1u ? 1u : 0u) * b_nb1);
        const float * bf2 = (const float *)(b_base + (u64)(m_rem > 2u ? 2u : 0u) * b_nb1);
        const float * bf3 = (const float *)(b_base + (u64)(m_rem > 3u ? 3u : 0u) * b_nb1);
        float a00 = 0.0f, a01 = 0.0f, a02 = 0.0f, a03 = 0.0f;
        float a10 = 0.0f, a11 = 0.0f, a12 = 0.0f, a13 = 0.0f;
        float a20 = 0.0f, a21 = 0.0f, a22 = 0.0f, a23 = 0.0f;
        float a30 = 0.0f, a31 = 0.0f, a32 = 0.0f, a33 = 0.0f;
{_mk_lmhead_2bit_loop_m4()}
        float o00, o01, o02, o03, o10, o11, o12, o13, o20, o21, o22, o23, o30, o31, o32, o33;
        w14d_warp_sum4_dpp_(&o00, &o01, &o02, &o03, a00, a01, a02, a03);
        w14d_warp_sum4_dpp_(&o10, &o11, &o12, &o13, a10, a11, a12, a13);
        w14d_warp_sum4_dpp_(&o20, &o21, &o22, &o23, a20, a21, a22, a23);
        w14d_warp_sum4_dpp_(&o30, &o31, &o32, &o33, a30, a31, a32, a33);
        if (lane == 0u) {{
            u8 * d_b = (u8 *)dst + (u64)m_off * d_nb1;
            #define LM2B_ST4_(RR_, COND_, V0_, V1_, V2_, V3_) do {{ \\
                if (COND_) {{ \\
                    float b_ = add_p ? add_p[(RR_)] : 0.0f; \\
                    ((float *)(d_b))[(RR_)] = (V0_) + b_; \\
                    if (1u < m_rem) ((float *)(d_b + d_nb1))[(RR_)]      = (V1_) + b_; \\
                    if (2u < m_rem) ((float *)(d_b + d_nb1 * 2u))[(RR_)] = (V2_) + b_; \\
                    if (3u < m_rem) ((float *)(d_b + d_nb1 * 3u))[(RR_)] = (V3_) + b_; \\
                }} \\
            }} while (0)
            LM2B_ST4_(r0 + 0u, true, o00, o01, o02, o03);
            LM2B_ST4_(r0 + 1u, has1, o10, o11, o12, o13);
            LM2B_ST4_(r0 + 2u, has2, o20, o21, o22, o23);
            LM2B_ST4_(r0 + 3u, has3, o30, o31, o32, o33);
            #undef LM2B_ST4_
        }}
    }}
    #undef LM2B_DPP_EVEN_"""
    out.append(emit_kernel(
        "k_lmhead_2bit_screen",
        ["const u8 * w2", "const u8 * b", "float * dst", "const float * add_p",
         "u32 n", "u32 k", "u64 row_stride", "u32 kfd_slc",
         "u32 m", "u64 b_nb1", "u64 d_nb1"],
        body_lmhead_2bit,
        "amdgpu_flat_work_group_size(128, 128), amdgpu_waves_per_eu(8, 16)"))

    # =========================================================================
    # 5A2) 40-CU Parallel Exact Top-K (3 tiny kernels: hist -> emit -> finish)
    #      Workspace ws[36868]: ghist[0..4095], meta[4096..4099], tie_k[4100..20483], tie_i[20484..36867]
    # =========================================================================
    out.append(r"""
static inline __attribute__((always_inline)) u32 w14d_f32_ord_key_(float v) {
    union { float f; u32 u; } fu;
    fu.f = v;
    u32 u = fu.u;
    if ((u & 0x7f800000u) == 0x7f800000u && (u & 0x007fffffu) != 0u) return 0u;
    return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}
static inline __attribute__((always_inline)) u32 w14d_warp_scan_incl_u32_(u32 v, u32 lane) {
    v += (u32)__builtin_amdgcn_update_dpp(0, (int)v, 0x111, 0xf, 0xf, 1);
    v += (u32)__builtin_amdgcn_update_dpp(0, (int)v, 0x112, 0xf, 0xf, 1);
    v += (u32)__builtin_amdgcn_update_dpp(0, (int)v, 0x114, 0xf, 0xf, 1);
    v += (u32)__builtin_amdgcn_update_dpp(0, (int)v, 0x118, 0xf, 0xf, 1);
    u32 lo = (u32)__builtin_amdgcn_readlane((int)v, 15);
    return (lane >= 16u) ? (v + lo) : v;
}
""")

    body_topk_40cu_hist = r"""    __attribute__((address_space(3), aligned(16))) static u32 lhist[4096];
    const u32 tid = LID_X();
    const u32 tok = uni_u32_(WG_Y());
    src = (const float *)((const u8 *)src + (u64)tok * src_nb1);
    ws  = ws + (u64)tok * 40960u;
    for (u32 b = tid; b < 4096u; b += 256u) lhist[b] = 0u;
    BARRIER();
    const u32 nwg   = uni_u32_(n_wg);
    const u32 chunk = (n + nwg - 1u) / nwg;
    const u32 start = WG_X() * chunk;
    const u32 end   = (start + chunk < n) ? (start + chunk) : n;
    for (u32 i = start + tid; i < end; i += 256u) {
        u32 bin = w14d_f32_ord_key_(src[i]) >> 20;
        __atomic_fetch_add(&lhist[bin], 1u, __ATOMIC_RELAXED);
    }
    BARRIER();
    for (u32 b = tid; b < 4096u; b += 256u) {
        u32 c = lhist[b];
        if (c != 0u) __atomic_fetch_add(&ws[b], c, __ATOMIC_RELAXED);
    }"""
    out.append(emit_kernel(
        "k_topk_40cu_hist",
        ["const float * src", "u32 * ws", "u32 n", "u64 src_nb1", "u32 n_wg"],
        body_topk_40cu_hist,
        "amdgpu_flat_work_group_size(256, 256), amdgpu_waves_per_eu(8, 16)"))

    body_topk_40cu_emit = r"""    __attribute__((address_space(3), aligned(16))) static u32 wsum[8];
    __attribute__((address_space(3), aligned(16))) static u32 s_thr;
    const u32 tid  = LID_X();
    const u32 lane = tid & 31u;
    const u32 wid  = uni_u32_(tid >> 5);
    const u32 tok  = uni_u32_(WG_Y());
    src      = (const float *)((const u8 *)src + (u64)tok * src_nb1);
    cand_out = (i32 *)((u8 *)cand_out + (u64)tok * dst_nb1);
    ws       = ws + (u64)tok * 40960u;
    const u32 bin_lo = (255u - tid) * 16u;
    u32 my_sum = 0u;
    #pragma unroll
    for (u32 j = 0u; j < 16u; ++j) my_sum += ws[bin_lo + j];
    u32 v = w14d_warp_scan_incl_u32_(my_sum, lane);
    if (lane == 31u) wsum[wid] = v;
    if (tid == 0u) s_thr = 0u;
    BARRIER();
    u32 wbase = 0u;
    for (u32 w = 0u; w < wid; ++w) wbase += wsum[w];
    u32 t_incl = wbase + v;
    u32 t_excl = t_incl - my_sum;
    if (t_excl < n_cand && t_incl >= n_cand) {
        u32 acc = t_excl;
        for (i32 j = 15; j >= 0; --j) {
            u32 b = bin_lo + (u32)j;
            u32 c = ws[b];
            if (acc < n_cand && acc + c >= n_cand) { s_thr = b; break; }
            acc += c;
        }
    }
    BARRIER();
    const u32 thr_bin = s_thr;
    if (WG_X() == 0u && tid == 0u) ws[4098u] = thr_bin;
    const u32 nwg   = uni_u32_(n_wg);
    const u32 chunk = (n + nwg - 1u) / nwg;
    const u32 start = WG_X() * chunk;
    const u32 end   = (start + chunk < n) ? (start + chunk) : n;
    for (u32 i = start + tid; i < end; i += 256u) {
        u32 ok  = w14d_f32_ord_key_(src[i]);
        u32 bin = ok >> 20;
        if (bin > thr_bin) {
            u32 pos = __atomic_fetch_add(&ws[4096u], 1u, __ATOMIC_RELAXED);
            if (pos < n_cand) {
                cand_out[pos] = (i32)i;
                if (pos < 2048u) ws[36868u + pos] = ok;
            }
        } else if (bin == thr_bin) {
            u32 tpos = __atomic_fetch_add(&ws[4097u], 1u, __ATOMIC_RELAXED);
            if (tpos < 2048u) {
                ws[4100u + tpos]  = ok;
                ws[20484u + tpos] = i;
            }
        }
    }"""
    out.append(emit_kernel(
        "k_topk_40cu_emit",
        ["const float * src", "i32 * cand_out", "u32 * ws", "u32 n", "u32 n_cand", "u64 src_nb1", "u64 dst_nb1", "u32 n_wg"],
        body_topk_40cu_emit,
        "amdgpu_flat_work_group_size(256, 256), amdgpu_waves_per_eu(8, 16)"))

    body_topk_40cu_finish = r"""    __attribute__((address_space(3), aligned(16))) static u32 lhist[1024];
    __attribute__((address_space(3), aligned(16))) static u32 wsum[8];
    __attribute__((address_space(3), aligned(16))) static u32 s_meta[4];
    __attribute__((address_space(3), aligned(16))) static u32 lsort_k[2048];
    __attribute__((address_space(3), aligned(16))) static u32 lsort_i[2048];
    const u32 tid  = LID_X();
    const u32 lane = tid & 31u;
    const u32 wid  = uni_u32_(tid >> 5);
    const u32 tok  = uni_u32_(WG_Y());
    src      = (const float *)((const u8 *)src + (u64)tok * src_nb1);
    cand_out = (i32 *)((u8 *)cand_out + (u64)tok * dst_nb1);
    ws       = ws + (u64)tok * 40960u;
    const u32 cnt_gt = ws[4096u];
    const u32 cnt_eq_raw = ws[4097u];
    u32 filled = (cnt_gt < n_cand) ? cnt_gt : n_cand;
    if (filled < n_cand && cnt_eq_raw > 0u) {
        if (__builtin_expect(cnt_eq_raw <= 2048u, 1)) {
            const u32 cnt_eq = cnt_eq_raw;
            u32 p2 = 2u;
            while (p2 < cnt_eq) p2 <<= 1;
            for (u32 p = tid; p < p2; p += 256u) {
                if (p < cnt_eq) {
                    lsort_k[p] = ws[4100u + p];
                    lsort_i[p] = ws[20484u + p];
                } else {
                    lsort_k[p] = 0u;
                    lsort_i[p] = 0xffffffffu;
                }
            }
            BARRIER();
            const u32 half_p2 = p2 >> 1;
            for (u32 sz = 2u; sz <= p2; sz <<= 1) {
                for (u32 st = sz >> 1; st > 0u; st >>= 1) {
                    for (u32 pair = tid; pair < half_p2; pair += 256u) {
                        u32 lo = pair & (st - 1u);
                        u32 i  = ((pair - lo) << 1) | lo;
                        u32 j  = i | st;
                        u32 ka = lsort_k[i], ia = lsort_i[i];
                        u32 kb = lsort_k[j], ib = lsort_i[j];
                        bool desc = ((i & sz) == 0u);
                        bool a_gt = (ka > kb) || (ka == kb && ia < ib);
                        if (desc ? !a_gt : a_gt) {
                            lsort_k[i] = kb; lsort_i[i] = ib;
                            lsort_k[j] = ka; lsort_i[j] = ia;
                        }
                    }
                    BARRIER();
                }
            }
            const u32 take = ((n_cand - filled) < cnt_eq) ? (n_cand - filled) : cnt_eq;
            for (u32 p = tid; p < take; p += 256u) {
                u32 pos = filled + p;
                cand_out[pos] = (i32)lsort_i[p];
                if (pos < 2048u) ws[36868u + pos] = lsort_k[p];
            }
            filled += take;
            BARRIER();
        } else {
            const u32 thr_bin = ws[4098u];
            if (tid == 0u) { s_meta[0] = 0u; s_meta[1] = filled; s_meta[2] = 0u; }
            for (u32 b = tid; b < 1024u; b += 256u) lhist[b] = 0u;
            BARRIER();
            const u32 rem1 = n_cand - filled;
            for (u32 i = tid; i < n; i += 256u) {
                u32 ok = w14d_f32_ord_key_(src[i]);
                if ((ok >> 20) == thr_bin) {
                    __atomic_fetch_add(&lhist[(ok >> 10) & 1023u], 1u, __ATOMIC_RELAXED);
                }
            }
            BARRIER();
            const u32 b1_lo = (255u - tid) * 4u;
            u32 s1 = (lhist[b1_lo] + lhist[b1_lo + 1u]) + (lhist[b1_lo + 2u] + lhist[b1_lo + 3u]);
            u32 v1 = w14d_warp_scan_incl_u32_(s1, lane);
            if (lane == 31u) wsum[wid] = v1;
            BARRIER();
            u32 wb1 = 0u;
            for (u32 w = 0u; w < wid; ++w) wb1 += wsum[w];
            u32 t1_in = wb1 + v1, t1_ex = t1_in - s1;
            if (t1_ex < rem1 && t1_in >= rem1) {
                u32 acc = t1_ex;
                for (i32 j = 3; j >= 0; --j) {
                    u32 b = b1_lo + (u32)j, c = lhist[b];
                    if (acc < rem1 && acc + c >= rem1) { s_meta[0] = b; break; }
                    acc += c;
                }
            }
            BARRIER();
            const u32 thr1 = s_meta[0];
            for (u32 i = tid; i < n; i += 256u) {
                u32 ok = w14d_f32_ord_key_(src[i]);
                if ((ok >> 20) == thr_bin && ((ok >> 10) & 1023u) > thr1) {
                    u32 pos = __atomic_fetch_add(&s_meta[1], 1u, __ATOMIC_RELAXED);
                    if (pos < n_cand) {
                        cand_out[pos] = (i32)i;
                        if (pos < 2048u) ws[36868u + pos] = ok;
                    }
                }
            }
            BARRIER();
            if (s_meta[1] < n_cand) {
                const u32 rem2 = n_cand - s_meta[1];
                for (u32 b = tid; b < 1024u; b += 256u) lhist[b] = 0u;
                BARRIER();
                for (u32 i = tid; i < n; i += 256u) {
                    u32 ok = w14d_f32_ord_key_(src[i]);
                    if ((ok >> 20) == thr_bin && ((ok >> 10) & 1023u) == thr1) {
                        __atomic_fetch_add(&lhist[ok & 1023u], 1u, __ATOMIC_RELAXED);
                    }
                }
                BARRIER();
                u32 s2 = (lhist[b1_lo] + lhist[b1_lo + 1u]) + (lhist[b1_lo + 2u] + lhist[b1_lo + 3u]);
                u32 v2 = w14d_warp_scan_incl_u32_(s2, lane);
                if (lane == 31u) wsum[wid] = v2;
                BARRIER();
                u32 wb2 = 0u;
                for (u32 w = 0u; w < wid; ++w) wb2 += wsum[w];
                u32 t2_in = wb2 + v2, t2_ex = t2_in - s2;
                if (t2_ex < rem2 && t2_in >= rem2) {
                    u32 acc = t2_ex;
                    for (i32 j = 3; j >= 0; --j) {
                        u32 b = b1_lo + (u32)j, c = lhist[b];
                        if (acc < rem2 && acc + c >= rem2) { s_meta[2] = b; break; }
                        acc += c;
                    }
                }
                BARRIER();
                const u32 thr2 = s_meta[2];
                const u32 thr_key = (thr_bin << 20) | (thr1 << 10) | thr2;
                for (u32 i = tid; i < n; i += 256u) {
                    u32 ok = w14d_f32_ord_key_(src[i]);
                    if ((ok >> 10) == ((thr_bin << 10) | thr1) && (ok & 1023u) > thr2) {
                        u32 pos = __atomic_fetch_add(&s_meta[1], 1u, __ATOMIC_RELAXED);
                        if (pos < n_cand) {
                            cand_out[pos] = (i32)i;
                            if (pos < 2048u) ws[36868u + pos] = ok;
                        }
                    }
                }
                BARRIER();
                for (u32 base = 0u; base < n && s_meta[1] < n_cand; base += 256u) {
                    u32 i = base + tid;
                    u32 hit = (i < n && w14d_f32_ord_key_(src[i]) == thr_key) ? 1u : 0u;
                    u32 wv = w14d_warp_scan_incl_u32_(hit, lane);
                    if (lane == 31u) wsum[wid] = wv;
                    BARRIER();
                    u32 wb = 0u;
                    for (u32 w = 0u; w < wid; ++w) wb += wsum[w];
                    u32 my_pos = s_meta[1] + wb + wv - hit;
                    if (hit != 0u && my_pos < n_cand) {
                        cand_out[my_pos] = (i32)i;
                        if (my_pos < 2048u) ws[36868u + my_pos] = thr_key;
                    }
                    BARRIER();
                    if (tid == 0u) {
                        u32 tot = 0u;
                        for (u32 w = 0u; w < 8u; ++w) tot += wsum[w];
                        s_meta[1] += tot;
                    }
                    BARRIER();
                }
            }
            filled = (s_meta[1] < n_cand) ? s_meta[1] : n_cand;
        }
    }
    for (u32 p = filled + tid; p < n_cand; p += 256u) {
        cand_out[p] = (i32)((p < n) ? p : 0u);
        if (p < 2048u) ws[36868u + p] = 0u;
    }
    BARRIER();
    if (n_cand > 1u && n_cand <= 2048u) {
        u32 p2 = 2u;
        while (p2 < n_cand) p2 <<= 1;
        for (u32 p = tid; p < p2; p += 256u) {
            if (p < n_cand) {
                lsort_k[p] = ws[36868u + p];
                lsort_i[p] = (u32)cand_out[p];
            } else {
                lsort_k[p] = 0u;
                lsort_i[p] = 0xffffffffu;
            }
        }
        BARRIER();
        const u32 half_p2 = p2 >> 1;
        for (u32 sz = 2u; sz <= p2; sz <<= 1) {
            for (u32 st = sz >> 1; st > 0u; st >>= 1) {
                for (u32 pair = tid; pair < half_p2; pair += 256u) {
                    u32 lo = pair & (st - 1u);
                    u32 i  = ((pair - lo) << 1) | lo;
                    u32 j  = i | st;
                    u32 ka = lsort_k[i], ia = lsort_i[i];
                    u32 kb = lsort_k[j], ib = lsort_i[j];
                    bool desc = ((i & sz) == 0u);
                    bool a_gt = (ka > kb) || (ka == kb && ia < ib);
                    if (desc ? !a_gt : a_gt) {
                        lsort_k[i] = kb; lsort_i[i] = ib;
                        lsort_k[j] = ka; lsort_i[j] = ia;
                    }
                }
                BARRIER();
            }
        }
        for (u32 p = tid; p < n_cand; p += 256u) {
            cand_out[p] = (i32)lsort_i[p];
        }
        BARRIER();
    }
    for (u32 z = tid; z < 4100u; z += 256u) ws[z] = 0u;"""
    out.append(emit_kernel(
        "k_topk_40cu_finish",
        ["const float * src", "i32 * cand_out", "u32 * ws", "u32 n", "u32 n_cand", "u64 src_nb1", "u64 dst_nb1"],
        body_topk_40cu_finish,
        "amdgpu_flat_work_group_size(256, 256), amdgpu_waves_per_eu(8, 16)"))

    # 5B) k_lmhead_exact_rescore (bx=256, 8-warp Split-K/row, gx=n_cand, 0 spills):
    #     Fast exact rescore for BF16 (2), Q8_0 (7), Q4_K (10), Q6_K (12) + flash_dq_type_ fallback.
    body_lmhead_rescore = r"""    __attribute__((address_space(3), aligned(16))) static float lds_red[8];
    const u32 lane = LID_X() & 31u;
    const u32 wid  = uni_u32_(LID_X() >> 5);
    const u32 wg   = uni_u32_(WG_X());
    if (wg >= n_cand) return;
    const u32 tok  = uni_u32_(WG_Y());
    const i32 r_i  = cand_idx[(u64)tok * cand_stride + wg];
    if (r_i < 0) return;
    const u32 row  = uni_u32_((u32)r_i);
    const float * bf = (const float *)(b + (u64)tok * b_nb1);
    const u32 at = uni_u32_(atype);
    const bool is_soa = (uni_u32_(kfd_slc & 2u) != 0u);
    float acc = 0.0f;
    if (at == 2u) {
        // BF16: 8-warp Split-K, u32x4 (8 elems/lane) + scalar tail for k & 255u (e.g. GPT-OSS k=2880)
        const u8 * arow = a + (u64)row * a_nb1;
        const u32x4_u * av = (const u32x4_u *)arow;
        const f32x4 * bv = (const f32x4 *)bf;
        const u32 nsteps = k >> 8;
        #pragma clang loop unroll(disable)
        for (u32 s = wid; s < nsteps; s += 8u) {
            u32 i0 = s * 32u + lane;
            u32x4 w0 = av[i0];
            f32x4 ba = bv[i0 * 2u], bb = bv[i0 * 2u + 1u];
            acc += bf16_to_f32((u16)w0[0]) * ba[0] + bf16_to_f32((u16)(w0[0] >> 16)) * ba[1]
                 + bf16_to_f32((u16)w0[1]) * ba[2] + bf16_to_f32((u16)(w0[1] >> 16)) * ba[3]
                 + bf16_to_f32((u16)w0[2]) * bb[0] + bf16_to_f32((u16)(w0[2] >> 16)) * bb[1]
                 + bf16_to_f32((u16)w0[3]) * bb[2] + bf16_to_f32((u16)(w0[3] >> 16)) * bb[3];
        }
        if (wid == 0u) {
            for (u32 kk = (nsteps << 8) + lane; kk < k; kk += 32u) {
                acc += bf16_to_f32(((const u16 *)arow)[kk]) * bf[kk];
            }
        }
    } else if (at == 7u) {
        // Q8_0: 8-warp Split-K, 2 lanes/block, b128 qs + b16 d (AoS or R=16 AoSoA 1088B)
        const u32 nblocks = k >> 5;
        const u32 bi_l    = lane >> 1;
        const u32 g2      = lane & 1u;
        const u32 b_off   = g2 * 16u;
        const u32 b_per_w = (nblocks + 7u) >> 3;
        const u32 b_start = wid * b_per_w;
        const u32 b_end   = (b_start + b_per_w < nblocks) ? (b_start + b_per_w) : nblocks;
        if (is_soa) {
            const u32 rt = uni_u32_(row >> 4), rl = uni_u32_(row & 15u);
            const u32 rt_bytes = (k >> 6) * 1088u;
            const u8 * rt_base = a + (u64)rt * (u64)rt_bytes;
            const u32 rl_q = rl * 64u + g2 * 16u, rl_d = 1024u + rl * 4u;
            #pragma clang loop unroll(disable)
            for (u32 bi = b_start + bi_l; bi < b_end; bi += 16u) {
                u32 t_ = (bi >> 1) * 1088u, s_ = bi & 1u;
                u32x4 q_ = *(const u32x4 *)(rt_base + t_ + rl_q + s_ * 32u);
                u16   d_ = *(const u16 *)(rt_base + t_ + rl_d + s_ * 2u);
                const float * bp_ = bf + (u64)bi * 32u + b_off;
                f32x4 v0 = *(const f32x4 *)(bp_ + 0u), v1 = *(const f32x4 *)(bp_ + 4u);
                f32x4 v2 = *(const f32x4 *)(bp_ + 8u), v3 = *(const f32x4 *)(bp_ + 12u);
                float bs_ = 128.0f * ((((v0[0]+v0[1])+(v0[2]+v0[3])) + ((v1[0]+v1[1])+(v1[2]+v1[3])))
                                    + (((v2[0]+v2[1])+(v2[2]+v2[3])) + ((v3[0]+v3[1])+(v3[2]+v3[3]))));
                float s0_ = (w14d_dot4_u8_(q_[0] ^ 0x80808080u, v0) + w14d_dot4_u8_(q_[1] ^ 0x80808080u, v1))
                          + (w14d_dot4_u8_(q_[2] ^ 0x80808080u, v2) + w14d_dot4_u8_(q_[3] ^ 0x80808080u, v3));
                acc += fp16_to_f32(d_) * (s0_ - bs_);
            }
        } else {
            const u8 * arow = a + (u64)row * a_nb1;
            const u32 q_add = 2u + g2 * 16u;
            #pragma clang loop unroll(disable)
            for (u32 bi = b_start + bi_l; bi < b_end; bi += 16u) {
                const u8 * p_ = arow + (u64)bi * 34u;
                u32x4 q_ = *(const u32x4_u *)(p_ + q_add);
                u16   d_ = *(const u16_u *)p_;
                const float * bp_ = bf + (u64)bi * 32u + b_off;
                f32x4 v0 = *(const f32x4 *)(bp_ + 0u), v1 = *(const f32x4 *)(bp_ + 4u);
                f32x4 v2 = *(const f32x4 *)(bp_ + 8u), v3 = *(const f32x4 *)(bp_ + 12u);
                float bs_ = 128.0f * ((((v0[0]+v0[1])+(v0[2]+v0[3])) + ((v1[0]+v1[1])+(v1[2]+v1[3])))
                                    + (((v2[0]+v2[1])+(v2[2]+v2[3])) + ((v3[0]+v3[1])+(v3[2]+v3[3]))));
                float s0_ = (w14d_dot4_u8_(q_[0] ^ 0x80808080u, v0) + w14d_dot4_u8_(q_[1] ^ 0x80808080u, v1))
                          + (w14d_dot4_u8_(q_[2] ^ 0x80808080u, v2) + w14d_dot4_u8_(q_[3] ^ 0x80808080u, v3));
                acc += fp16_to_f32(d_) * (s0_ - bs_);
            }
        }
    } else if (at == 10u) {
        // Q4_K: 8-warp Split-K, 32 lanes/256-elem super-block (AoS 144B or R=16 AoSoA 2304B)
        const u32 nblocks = k >> 8;
        const u32 rt = uni_u32_(row >> 4), rl = uni_u32_(row & 15u);
        const u8 * a_base = is_soa ? (a + (u64)rt * (u64)(nblocks * 2304u)) : (a + (u64)row * a_nb1);
        #pragma clang loop unroll(disable)
        for (u32 bi = wid; bi < nblocks; bi += 8u) {
            const u8 * hdr_p, * qs_p;
            if (is_soa) {
                const u8 * tb = a_base + (u64)bi * 2304u;
                qs_p  = tb + rl * 128u;
                hdr_p = tb + 2048u + rl * 16u;
            } else {
                const u8 * bp = a_base + (u64)bi * 144u;
                hdr_p = bp;
                qs_p  = bp + 16u;
            }
            const float df   = fp16_to_f32(*(const u16_u *)(hdr_p));
            const float dmin = fp16_to_f32(*(const u16_u *)(hdr_p + 2u));
            const u8 * sc_p  = hdr_p + 4u;
            const u32 kbase  = bi << 8;
            #pragma unroll
            for (u32 c_ = 0u; c_ < 4u; ++c_) {
                u32 sc0, m0, sc1, m1;
                get_scale_min_k4((i32)(c_ * 2u), sc_p, &sc0, &m0);
                get_scale_min_k4((i32)(c_ * 2u + 1u), sc_p, &sc1, &m1);
                u8 qb = qs_p[c_ * 32u + lane];
                float w_lo = df * (float)sc0 * (float)(qb & 15u) - dmin * (float)m0;
                float w_hi = df * (float)sc1 * (float)(qb >> 4)  - dmin * (float)m1;
                acc += w_lo * bf[kbase + c_ * 64u + lane] + w_hi * bf[kbase + c_ * 64u + 32u + lane];
            }
        }
    } else if (at == 12u) {
        // Q6_K: 8-warp Split-K, 32 lanes/256-elem super-block (AoS 210B or R=16 AoSoA 3360B)
        const u32 nblocks = k >> 8;
        const u32 rt = uni_u32_(row >> 4), rl = uni_u32_(row & 15u);
        const u8 * a_base = is_soa ? (a + (u64)rt * (u64)(nblocks * 3360u)) : (a + (u64)row * a_nb1);
        #pragma clang loop unroll(disable)
        for (u32 bi = wid; bi < nblocks; bi += 8u) {
            const u8 * ql_p, * qh_p, * sc_p;
            u16 d_h;
            if (is_soa) {
                const u8 * tb = a_base + (u64)bi * 3360u;
                ql_p = tb + rl * 128u;
                qh_p = tb + 2048u + rl * 64u;
                sc_p = tb + 3072u + rl * 16u;
                d_h  = *(const u16 *)(tb + 3328u + rl * 2u);
            } else {
                const u8 * bp = a_base + (u64)bi * 210u;
                ql_p = bp;
                qh_p = bp + 128u;
                sc_p = bp + 192u;
                d_h  = *(const u16_u *)(bp + 208u);
            }
            const float df = fp16_to_f32(d_h);
            const u32 kbase = bi << 8;
            float bsum = 0.0f;
            #pragma unroll
            for (u32 e = 0u; e < 256u; e += 32u) {
                const u32 j     = e + lane;
                const u32 h     = j >> 7;
                const u32 jl    = j & 127u;
                const u32 q_idx = jl >> 5;
                const u32 l     = jl & 31u;
                const u32 ql4   = ((u32)ql_p[h * 64u + (q_idx & 1u) * 32u + l] >> ((q_idx >> 1) * 4u)) & 15u;
                const u32 qh2   = (((u32)qh_p[h * 32u + l] >> (q_idx * 2u)) & 3u) << 4;
                const float qv  = (float)((i32)(ql4 | qh2) - 32);
                const float scv = (float)(i8)sc_p[h * 8u + q_idx * 2u + (l >> 4)];
                bsum += (scv * qv) * bf[kbase + j];
            }
            acc += df * bsum;
        }
    } else {
        u32 BLK, BLKB, BSH;
        flash_type_info_(at, &BLK, &BLKB, &BSH);
        const u8 * arow = a + (u64)row * a_nb1;
        const u32 nblocks = (k + BLK - 1u) >> BSH;
        if (BLK >= 32u) {
            #pragma clang loop unroll(disable)
            for (u32 bi = wid; bi < nblocks; bi += 8u) {
                const u8 * blkptr = arow + (u64)bi * BLKB;
                const u32 kbase = bi << BSH;
                for (u32 e = 0u; e < BLK; e += 32u) {
                    u32 j = e + lane, kk = kbase + j;
                    if (kk < k) acc += flash_dq_type_(at, blkptr, j) * bf[kk];
                }
            }
        } else {
            #pragma clang loop unroll(disable)
            for (u32 bi = wid * 32u + lane; bi < nblocks; bi += 256u) {
                const u8 * blkptr = arow + (u64)bi * BLKB;
                const u32 kbase = bi << BSH;
                for (u32 j = 0u; j < BLK; ++j) {
                    u32 kk = kbase + j;
                    if (kk < k) acc += flash_dq_type_(at, blkptr, j) * bf[kk];
                }
            }
        }
    }
    float wsum = mv_warp_sum_dpp_(acc);
    if (lane == 0u) lds_red[wid] = wsum;
    BARRIER();
    if (LID_X() == 0u) {
        float res = ((lds_red[0] + lds_red[1]) + (lds_red[2] + lds_red[3]))
                  + ((lds_red[4] + lds_red[5]) + (lds_red[6] + lds_red[7]));
        float * dst_t = (float *)((u8 *)dst + (u64)tok * d_nb1);
        dst_t[row] = add_p ? (res + add_p[row]) : res;
    }"""
    out.append(emit_kernel(
        "k_lmhead_exact_rescore",
        ["const u8 * a", "const u8 * b", "float * dst", "const float * add_p",
         "const i32 * cand_idx", "u32 n_cand", "u32 k", "u64 a_nb1", "u32 atype", "u32 kfd_slc",
         "u64 b_nb1", "u64 d_nb1", "u64 cand_stride"],
        body_lmhead_rescore,
        "amdgpu_flat_work_group_size(256, 256), amdgpu_waves_per_eu(8, 16)"))

    # 5C) k_mm_smallk_f32 (bx=256, gx=(m+255)/256, gy=batch2*batch3, gz=1):
    #     Fast small-K, small-N F32 x F32 MUL_MAT with optional residual ADD (add_p) and dual-output sharing b (a2/dst2).
    body_mm_smallk_f32 = r"""    const u32 mi = WG_X() * 256u + LID_X();
    if (mi >= m) return;
    const u32 bz  = uni_u32_(WG_Y());
    const u32 i3  = uni_u32_(bz / batch2);
    const u32 i2  = uni_u32_(bz - i3 * batch2);
    const u32 ia2 = uni_u32_(i2 / r2);
    const u32 ia3 = uni_u32_(i3 / r3);
    const u8 * ap    = a   + (u64)ia2 * a_nb2 + (u64)ia3 * a_nb3;
    const float * bp = (const float *)(b   + (u64)i2 * b_nb2 + (u64)i3 * b_nb3 + (u64)mi * b_nb1);
    float * dp       = (float *)(dst + (u64)i2 * d_nb2 + (u64)i3 * d_nb3 + (u64)mi * d_nb1);
    const u32 ku = uni_u32_(k);
    const u32 nu = uni_u32_(n);
    const bool has_add  = (add_p != (const u8 *)0);
    const bool has_dst2 = (dst2  != (u8 *)0);
    if (!has_add && !has_dst2) {
        if (ku == 3u) {
            const float b0 = bp[0], b1 = bp[1], b2 = bp[2];
            if (nu == 1u) {
                const float * a0 = (const float *)ap;
                dp[0] = (a0[0] * b0 + a0[1] * b1) + a0[2] * b2;
            } else if (nu == 3u) {
                const float * a0 = (const float *)ap;
                const float * a1 = (const float *)(ap + a_nb1);
                const float * a2r = (const float *)(ap + 2u * a_nb1);
                dp[0] = (a0[0] * b0 + a0[1] * b1) + a0[2] * b2;
                dp[1] = (a1[0] * b0 + a1[1] * b1) + a1[2] * b2;
                dp[2] = (a2r[0] * b0 + a2r[1] * b1) + a2r[2] * b2;
            } else {
                for (u32 ni = 0u; ni < nu; ++ni) {
                    const float * ar = (const float *)(ap + (u64)ni * a_nb1);
                    dp[ni] = (ar[0] * b0 + ar[1] * b1) + ar[2] * b2;
                }
            }
        } else {
            for (u32 ni = 0u; ni < nu; ++ni) {
                const float * ar = (const float *)(ap + (u64)ni * a_nb1);
                float acc = 0.0f;
                for (u32 ki = 0u; ki < ku; ++ki) acc += ar[ki] * bp[ki];
                dp[ni] = acc;
            }
        }
        return;
    }
    const float * rp = has_add ? (const float *)(add_p + (u64)i2 * add_nb2 + (u64)i3 * add_nb3 + (u64)mi * add_nb1) : (const float *)0;
    if (ku == 3u) {
        const float b0 = bp[0], b1 = bp[1], b2 = bp[2];
        for (u32 ni = 0u; ni < nu; ++ni) {
            const float * ar = (const float *)(ap + (u64)ni * a_nb1);
            float acc = (ar[0] * b0 + ar[1] * b1) + ar[2] * b2;
            dp[ni] = has_add ? (acc + rp[ni]) : acc;
        }
        if (has_dst2) {
            const u8 * ap2 = a2 + (u64)ia2 * a2_nb2 + (u64)ia3 * a2_nb3;
            float * dp2    = (float *)(dst2 + (u64)i2 * d2_nb2 + (u64)i3 * d2_nb3 + (u64)mi * d2_nb1);
            const u32 n2u  = uni_u32_(n2);
            for (u32 ni = 0u; ni < n2u; ++ni) {
                const float * ar = (const float *)(ap2 + (u64)ni * a2_nb1);
                dp2[ni] = (ar[0] * b0 + ar[1] * b1) + ar[2] * b2;
            }
        }
    } else {
        for (u32 ni = 0u; ni < nu; ++ni) {
            const float * ar = (const float *)(ap + (u64)ni * a_nb1);
            float acc = 0.0f;
            for (u32 ki = 0u; ki < ku; ++ki) acc += ar[ki] * bp[ki];
            dp[ni] = has_add ? (acc + rp[ni]) : acc;
        }
        if (has_dst2) {
            const u8 * ap2 = a2 + (u64)ia2 * a2_nb2 + (u64)ia3 * a2_nb3;
            float * dp2    = (float *)(dst2 + (u64)i2 * d2_nb2 + (u64)i3 * d2_nb3 + (u64)mi * d2_nb1);
            const u32 n2u  = uni_u32_(n2);
            for (u32 ni = 0u; ni < n2u; ++ni) {
                const float * ar = (const float *)(ap2 + (u64)ni * a2_nb1);
                float acc = 0.0f;
                for (u32 ki = 0u; ki < ku; ++ki) acc += ar[ki] * bp[ki];
                dp2[ni] = acc;
            }
        }
    }"""
    out.append(emit_kernel(
        "k_mm_smallk_f32",
        ["const u8 * a", "const u8 * b", "u8 * dst",
         "u32 n", "u32 m", "u32 k", "u32 batch2", "u32 r2", "u32 r3",
         "u64 a_nb1", "u64 a_nb2", "u64 a_nb3",
         "u64 b_nb1", "u64 b_nb2", "u64 b_nb3",
         "u64 d_nb1", "u64 d_nb2", "u64 d_nb3",
         "const u8 * add_p", "u64 add_nb1", "u64 add_nb2", "u64 add_nb3",
         "const u8 * a2", "u8 * dst2", "u32 n2",
         "u64 a2_nb1", "u64 a2_nb2", "u64 a2_nb3",
         "u64 d2_nb1", "u64 d2_nb2", "u64 d2_nb3"],
        body_mm_smallk_f32,
        "amdgpu_flat_work_group_size(256, 256), amdgpu_waves_per_eu(8, 16)"))

    return out
